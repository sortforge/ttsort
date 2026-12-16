/*
 * In-place SIMD key-value sorts, streaming top-k KV, fused argtopk, and argsort.
 *
 * - In-place KV sorts (up / down): O(1) stack, zero malloc
 *     (i32/u32/f32 x u32, i64/u64/f32/f64 x u64).
 * - Streaming topk_kv & fused argtopk (synthesizing 0..n-1 in registers):
 *     * 32+32 packed (f32_u32, i32_u32, and 32-bit argtopk for n <= 2^32)
 *     * paired-register 64-bit (u64_u64, f32_u64, f64_u64, and 64-bit argtopk)
 *   Zero O(N) copy, zero malloc for k <= 32, caller scratch support for k > 32.
 * - Constant-time read-only argsort (i32/u32/f32/i64/u64/f64) with scratch support.
 *
 * Required macros before #include:
 *   KV_PFX         - symbol prefix (avx512, avx2, neon, sse42, wasm128, portable)
 *   KV_BACKEND     - 1 (portable), 2 (avx2), 3 (avx512), 4 (neon), 5 (sse42), 6 (wasm128)
 *   KV_SORT_INT64  - backend's ttsort_<B>_int64 function
 */

#define KV_CAT2(a, b) a##_##b
#define KV_CAT(a, b)  KV_CAT2(a, b)
#define KV_FN(name)   KV_CAT(ttsort, KV_CAT(KV_PFX, name))

#if defined(__GNUC__) || defined(__clang__)
#define KV_AINLINE      static inline __attribute__((always_inline))
#define KV_NO_PBLEND(v) __asm__("" : "+x"(v))
#define KV_REG_ZMM(v)   __asm__("" : "+v"(v))
#define KV_HIDE_COND(c) __asm__("" : "+r"(c))
#else
#define KV_AINLINE      static inline
#define KV_NO_PBLEND(v) ((void)(v))
#define KV_REG_ZMM(v)   ((void)(v))
#define KV_HIDE_COND(c) ((void)(c))
#endif

#if TTSORT_MAX_STACK_BYTES >= 4096
#define KV_PK32_STACK       256
#define KV_U64_STACK        128
#elif TTSORT_MAX_STACK_BYTES >= 2048
#define KV_PK32_STACK       128
#define KV_U64_STACK        64
#elif TTSORT_MAX_STACK_BYTES >= 1024
#define KV_PK32_STACK       64
#define KV_U64_STACK        32
#else
#define KV_PK32_STACK       32
#define KV_U64_STACK        16
#endif

#if TTSORT_MAX_STACK_BYTES >= 2048
#define KV_ARGSORT32_STACK  256
#define KV_ARGSORT64_STACK  128
#else
#define KV_ARGSORT32_STACK  64
#define KV_ARGSORT64_STACK  32
#endif

/* Shared buffer acquisition and power-of-two block helpers. */

KV_AINLINE long long KV_FN(kv_pow2_block)(long long k, uint64_t *bu_out) {
    uint64_t bu = 8ULL;
    while (bu < (uint64_t)k) {
        if (bu > (UINT64_MAX >> 3)) { *bu_out = 0ULL; return 0; }
        bu <<= 1;
    }
    *bu_out = bu;
    return (long long)bu;
}

KV_AINLINE void *KV_FN(kv_acquire_buf)(void *scratch, size_t scratch_bytes,
                                       void *stack_buf, size_t stack_bytes,
                                       size_t need, long long alloc_n,
                                       size_t alloc_elem, int *heap_owned) {
    *heap_owned = 0;
    if (need == 0u) return NULL;
    size_t avail = 0u;
    void *sc = ttsort_align8_scratch(scratch, scratch_bytes, &avail);
    if (sc != NULL && avail >= need) return sc;
    if (need <= stack_bytes) return stack_buf;
    void *mem = ttsort_alloc(alloc_n, alloc_elem);
    *heap_owned = (mem != NULL);
    return mem;
}

#ifndef KV_PK32_ONLY
/* SIMD domain transforms (sign flip, descending inversion, and IEEE-754 total-order flip). */

TTSORT_NOINLINE static void KV_FN(kv_xor_u32)(uint32_t *x, long long n, uint32_t mask) {
    long long i = 0;
#if KV_BACKEND == 3
    __m512i s = _mm512_set1_epi32((int32_t)mask);
    for (; i + 16 <= n; i += 16)
        _mm512_storeu_si512((void *)(x + i), _mm512_xor_si512(_mm512_loadu_si512((const void *)(x + i)), s));
#elif KV_BACKEND == 2
    __m256i s = _mm256_set1_epi32((int32_t)mask);
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_si256((__m256i *)(x + i), _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(x + i)), s));
#elif KV_BACKEND == 4
    uint32x4_t s = vdupq_n_u32(mask);
    for (; i + 4 <= n; i += 4) vst1q_u32(x + i, veorq_u32(vld1q_u32(x + i), s));
#elif KV_BACKEND == 5
    __m128i s = _mm_set1_epi32((int32_t)mask);
    for (; i + 4 <= n; i += 4)
        _mm_storeu_si128((__m128i *)(x + i), _mm_xor_si128(_mm_loadu_si128((const __m128i *)(x + i)), s));
#elif KV_BACKEND == 6
    v128_t s = wasm_u32x4_splat(mask);
    for (; i + 4 <= n; i += 4) wasm_v128_store(x + i, wasm_v128_xor(wasm_v128_load(x + i), s));
#endif
    TTSORT_NOVEC
    for (; i < n; i++) x[i] ^= mask;
}

TTSORT_NOINLINE static void KV_FN(kv_xor_u64)(uint64_t *x, long long n, uint64_t mask) {
    long long i = 0;
#if KV_BACKEND == 3
    __m512i s = _mm512_set1_epi64((int64_t)mask);
    for (; i + 8 <= n; i += 8)
        _mm512_storeu_si512((void *)(x + i), _mm512_xor_si512(_mm512_loadu_si512((const void *)(x + i)), s));
#elif KV_BACKEND == 2
    __m256i s = _mm256_set1_epi64x((int64_t)mask);
    for (; i + 4 <= n; i += 4)
        _mm256_storeu_si256((__m256i *)(x + i), _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(x + i)), s));
#elif KV_BACKEND == 4
    uint64x2_t s = vdupq_n_u64(mask);
    for (; i + 2 <= n; i += 2) vst1q_u64(x + i, veorq_u64(vld1q_u64(x + i), s));
#elif KV_BACKEND == 5
    __m128i s = _mm_set1_epi64x((int64_t)mask);
    for (; i + 2 <= n; i += 2)
        _mm_storeu_si128((__m128i *)(x + i), _mm_xor_si128(_mm_loadu_si128((const __m128i *)(x + i)), s));
#elif KV_BACKEND == 6
    v128_t s = wasm_u64x2_splat(mask);
    for (; i + 2 <= n; i += 2) wasm_v128_store(x + i, wasm_v128_xor(wasm_v128_load(x + i), s));
#endif
    TTSORT_NOVEC
    for (; i < n; i++) x[i] ^= mask;
}

KV_AINLINE void KV_FN(kv_flip_f32_impl)(float *x, long long n, int pre_inv, int post_inv) {
    long long i = 0;
#if KV_BACKEND == 3
    __m512i ones = _mm512_set1_epi32(-1);
    for (; i + 16 <= n; i += 16) {
        __m512i v = _mm512_loadu_si512((const void *)(x + i));
        if (pre_inv) v = _mm512_xor_si512(v, ones);
        v = _mm512_xor_si512(v, _mm512_srli_epi32(_mm512_srai_epi32(v, 31), 1));
        if (post_inv) v = _mm512_xor_si512(v, ones);
        _mm512_storeu_si512((void *)(x + i), v);
    }
#elif KV_BACKEND == 2
    __m256i ones = _mm256_set1_epi32(-1);
    for (; i + 8 <= n; i += 8) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(x + i));
        if (pre_inv) v = _mm256_xor_si256(v, ones);
        v = _mm256_xor_si256(v, _mm256_srli_epi32(_mm256_srai_epi32(v, 31), 1));
        if (post_inv) v = _mm256_xor_si256(v, ones);
        _mm256_storeu_si256((__m256i *)(x + i), v);
    }
#elif KV_BACKEND == 4
    uint32x4_t ones = vdupq_n_u32(0xFFFFFFFFu);
    for (; i + 4 <= n; i += 4) {
        uint32x4_t u = vld1q_u32((const uint32_t *)(x + i));
        if (pre_inv) u = veorq_u32(u, ones);
        u = veorq_u32(u, vshrq_n_u32(vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_u32(u), 31)), 1));
        if (post_inv) u = veorq_u32(u, ones);
        vst1q_u32((uint32_t *)(x + i), u);
    }
#elif KV_BACKEND == 5
    __m128i ones = _mm_set1_epi32(-1);
    for (; i + 4 <= n; i += 4) {
        __m128i v = _mm_loadu_si128((const __m128i *)(x + i));
        if (pre_inv) v = _mm_xor_si128(v, ones);
        v = _mm_xor_si128(v, _mm_srli_epi32(_mm_srai_epi32(v, 31), 1));
        if (post_inv) v = _mm_xor_si128(v, ones);
        _mm_storeu_si128((__m128i *)(x + i), v);
    }
#elif KV_BACKEND == 6
    v128_t ones = wasm_i32x4_splat(-1);
    for (; i + 4 <= n; i += 4) {
        v128_t v = wasm_v128_load(x + i);
        if (pre_inv) v = wasm_v128_xor(v, ones);
        v = wasm_v128_xor(v, wasm_u32x4_shr(wasm_i32x4_shr(v, 31), 1));
        if (post_inv) v = wasm_v128_xor(v, ones);
        wasm_v128_store(x + i, v);
    }
#endif
    TTSORT_NOVEC
    for (; i < n; i++) {
        uint32_t u;
        memcpy(&u, &x[i], sizeof u);
        if (pre_inv) u ^= 0xFFFFFFFFu;
        u = ttsort_flip_f32_u32(u);
        if (post_inv) u ^= 0xFFFFFFFFu;
        memcpy(&x[i], &u, sizeof u);
    }
}

KV_AINLINE void KV_FN(kv_flip_f64_impl)(double *x, long long n, int pre_inv, int post_inv) {
    long long i = 0;
#if KV_BACKEND == 3
    __m512i ones = _mm512_set1_epi64(-1LL);
    for (; i + 8 <= n; i += 8) {
        __m512i v = _mm512_loadu_si512((const void *)(x + i));
        if (pre_inv) v = _mm512_xor_si512(v, ones);
        v = _mm512_xor_si512(v, _mm512_srli_epi64(_mm512_srai_epi64(v, 63), 1));
        if (post_inv) v = _mm512_xor_si512(v, ones);
        _mm512_storeu_si512((void *)(x + i), v);
    }
#elif KV_BACKEND == 2
    __m256i zero = _mm256_setzero_si256(), ones = _mm256_set1_epi64x(-1LL);
    for (; i + 4 <= n; i += 4) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(x + i));
        if (pre_inv) v = _mm256_xor_si256(v, ones);
        v = _mm256_xor_si256(v, _mm256_srli_epi64(_mm256_cmpgt_epi64(zero, v), 1));
        if (post_inv) v = _mm256_xor_si256(v, ones);
        _mm256_storeu_si256((__m256i *)(x + i), v);
    }
#elif KV_BACKEND == 4
    uint64x2_t ones = vdupq_n_u64(0xFFFFFFFFFFFFFFFFULL);
    for (; i + 2 <= n; i += 2) {
        uint64x2_t u = vld1q_u64((const uint64_t *)(x + i));
        if (pre_inv) u = veorq_u64(u, ones);
        u = veorq_u64(u, vshrq_n_u64(vreinterpretq_u64_s64(vshrq_n_s64(vreinterpretq_s64_u64(u), 63)), 1));
        if (post_inv) u = veorq_u64(u, ones);
        vst1q_u64((uint64_t *)(x + i), u);
    }
#elif KV_BACKEND == 5
    __m128i zero = _mm_setzero_si128(), ones = _mm_set1_epi64x(-1LL);
    for (; i + 2 <= n; i += 2) {
        __m128i v = _mm_loadu_si128((const __m128i *)(x + i));
        if (pre_inv) v = _mm_xor_si128(v, ones);
        v = _mm_xor_si128(v, _mm_srli_epi64(_mm_cmpgt_epi64(zero, v), 1));
        if (post_inv) v = _mm_xor_si128(v, ones);
        _mm_storeu_si128((__m128i *)(x + i), v);
    }
#elif KV_BACKEND == 6
    v128_t ones = wasm_i64x2_splat(-1LL);
    for (; i + 2 <= n; i += 2) {
        v128_t v = wasm_v128_load(x + i);
        if (pre_inv) v = wasm_v128_xor(v, ones);
        v = wasm_v128_xor(v, wasm_u64x2_shr(wasm_i64x2_shr(v, 63), 1));
        if (post_inv) v = wasm_v128_xor(v, ones);
        wasm_v128_store(x + i, v);
    }
#endif
    TTSORT_NOVEC
    for (; i < n; i++) {
        uint64_t u;
        memcpy(&u, &x[i], sizeof u);
        if (pre_inv) u ^= 0xFFFFFFFFFFFFFFFFULL;
        u = ttsort_flip_f64_u64(u);
        if (post_inv) u ^= 0xFFFFFFFFFFFFFFFFULL;
        memcpy(&x[i], &u, sizeof u);
    }
}

#define KV_DEF_FLIP_WRAPPERS(TAG, TY) \
TTSORT_NOINLINE static void KV_FN(kv_flip_##TAG)(TY *x, long long n) { KV_FN(kv_flip_##TAG##_impl)(x, n, 0, 0); } \
TTSORT_NOINLINE static void KV_FN(kv_flip_##TAG##_down_in)(TY *x, long long n) { KV_FN(kv_flip_##TAG##_impl)(x, n, 0, 1); } \
TTSORT_NOINLINE static void KV_FN(kv_flip_##TAG##_down_out)(TY *x, long long n) { KV_FN(kv_flip_##TAG##_impl)(x, n, 1, 0); }

KV_DEF_FLIP_WRAPPERS(f32, float)
KV_DEF_FLIP_WRAPPERS(f64, double)

/* Shared in-place SIMD KV bitonic sort template. */

#if KV_BACKEND == 1
#define KV_DEF_SORT_SIMD(TAG, KTY, VTY, SCALAR_MM, LANES, KVEC, VVEC, KLD, KST, VLD, VST) \
TTSORT_NOINLINE static void KV_FN(TAG##_v_pow2)(KTY *k, VTY *v, long long n, int down) { \
    KV_FN(TAG##_v_pow2_scalar)(k, v, n, down); \
} \
TTSORT_NOINLINE static void KV_FN(TAG##_sort_pow2)(KTY *k, VTY *v, long long n, int down) { \
    for (long long len = 2; len <= n; len <<= 1) { \
        long long bi = 0; \
        for (long long b = 0; b < n; b += len, bi++) \
            KV_FN(TAG##_v_pow2)(k + b, v + b, len, (len == n) ? down : (int)(bi & 1LL)); \
    } \
} \
TTSORT_NOINLINE static void KV_FN(TAG##_v_any)(KTY *k, VTY *v, long long q, long long n) { \
    while (n > 1) { \
        if (n == (q << 1)) { KV_FN(TAG##_v_pow2)(k, v, n, 0); return; } \
        long long d = n - q; \
        for (long long i = 0; i < d; i++) SCALAR_MM(&k[i], &v[i], &k[q + i], &v[q + i]); \
        KV_FN(TAG##_v_pow2)(k, v, q, 0); \
        k += q; v += q; n = d; \
        while (q >= n && q > 1) q >>= 1; \
    } \
}
#else
#define KV_DEF_SORT_SIMD(TAG, KTY, VTY, SCALAR_MM, LANES, KVEC, VVEC, KLD, KST, VLD, VST) \
TTSORT_NOINLINE static void KV_FN(TAG##_v_pow2)(KTY *k, VTY *v, long long n, int down) { \
    if (n <= 1) return; \
    if (n < (LANES)) { KV_FN(TAG##_v_pow2_scalar)(k, v, n, down); return; } \
    long long len = n; \
    while (len >= 4 * (LANES)) { \
        long long p = len >> 2; \
        for (long long b = 0; b < n; b += len) { \
            for (long long i = 0; i < p; i += (LANES)) { \
                KVEC k0 = KLD(k+b+i), k1 = KLD(k+b+p+i), k2 = KLD(k+b+2*p+i), k3 = KLD(k+b+3*p+i); \
                VVEC v0 = VLD(v+b+i), v1 = VLD(v+b+p+i), v2 = VLD(v+b+2*p+i), v3 = VLD(v+b+3*p+i); \
                int dn = down; KV_HIDE_COND(dn); \
                if (!dn) { \
                    KV_FN(TAG##_mm)(&k0, &v0, &k2, &v2); KV_FN(TAG##_mm)(&k1, &v1, &k3, &v3); \
                    KV_FN(TAG##_mm)(&k0, &v0, &k1, &v1); KV_FN(TAG##_mm)(&k2, &v2, &k3, &v3); \
                } else { \
                    KV_FN(TAG##_mm)(&k2, &v2, &k0, &v0); KV_FN(TAG##_mm)(&k3, &v3, &k1, &v1); \
                    KV_FN(TAG##_mm)(&k1, &v1, &k0, &v0); KV_FN(TAG##_mm)(&k3, &v3, &k2, &v2); \
                } \
                KST(k+b+i, k0); KST(k+b+p+i, k1); KST(k+b+2*p+i, k2); KST(k+b+3*p+i, k3); \
                VST(v+b+i, v0); VST(v+b+p+i, v1); VST(v+b+2*p+i, v2); VST(v+b+3*p+i, v3); \
            } \
        } \
        len >>= 2; \
    } \
    if (len == 2 * (LANES)) { \
        for (long long b = 0; b < n; b += 2 * (LANES)) { \
            KVEC k0 = KLD(k + b), k1 = KLD(k + b + (LANES)); \
            VVEC v0 = VLD(v + b), v1 = VLD(v + b + (LANES)); \
            int dn = down; KV_HIDE_COND(dn); \
            if (!dn) KV_FN(TAG##_mm)(&k0, &v0, &k1, &v1); \
            else     KV_FN(TAG##_mm)(&k1, &v1, &k0, &v0); \
            KST(k + b, k0); KST(k + b + (LANES), k1); \
            VST(v + b, v0); VST(v + b + (LANES), v1); \
        } \
    } \
    for (long long b = 0; b < n; b += (LANES)) { \
        KVEC k0 = KLD(k + b); VVEC v0 = VLD(v + b); \
        KV_FN(TAG##_v_lane)(&k0, &v0, down); \
        KST(k + b, k0); VST(v + b, v0); \
    } \
} \
TTSORT_NOINLINE static void KV_FN(TAG##_sort_pow2)(KTY *k, VTY *v, long long n, int down) { \
    if (n <= 1) return; \
    if (n < (LANES)) { \
        for (long long len = 2; len <= n; len <<= 1) { \
            long long bi = 0; \
            for (long long b = 0; b < n; b += len, bi++) \
                KV_FN(TAG##_v_pow2_scalar)(k + b, v + b, len, (len == n) ? down : (int)(bi & 1LL)); \
        } \
        return; \
    } \
    long long bi = 0; \
    for (long long b = 0; b < n; b += (LANES), bi++) { \
        KVEC vk = KLD(k + b); VVEC vv = VLD(v + b); \
        KV_FN(TAG##_sort_lane)(&vk, &vv, (n == (LANES)) ? down : (int)(bi & 1LL)); \
        KST(k + b, vk); VST(v + b, vv); \
    } \
    for (long long len = 2 * (LANES); len <= n; len <<= 1) { \
        long long bi2 = 0; \
        for (long long b = 0; b < n; b += len, bi2++) \
            KV_FN(TAG##_v_pow2)(k + b, v + b, len, (len == n) ? down : (int)(bi2 & 1LL)); \
    } \
} \
TTSORT_NOINLINE static void KV_FN(TAG##_v_any)(KTY *k, VTY *v, long long q, long long n) { \
    while (n > 1) { \
        if (n == (q << 1)) { KV_FN(TAG##_v_pow2)(k, v, n, 0); return; } \
        long long d = n - q, i = 0; \
        for (; i + (LANES) <= d; i += (LANES)) { \
            KVEC ka = KLD(k + i), kb = KLD(k + q + i); \
            VVEC va = VLD(v + i), vb = VLD(v + q + i); \
            KV_FN(TAG##_mm)(&ka, &va, &kb, &vb); \
            KST(k + i, ka); KST(k + q + i, kb); \
            VST(v + i, va); VST(v + q + i, vb); \
        } \
        for (; i < d; i++) { KV_HIDE_COND(i); SCALAR_MM(&k[i], &v[i], &k[q + i], &v[q + i]); } \
        KV_FN(TAG##_v_pow2)(k, v, q, 0); \
        k += q; v += q; n = d; \
        while (q >= n && q > 1) q >>= 1; \
    } \
}
#endif

#define KV_DEF_SORT_CORE(TAG, KTY, VTY, SCALAR_MM, LANES, KVEC, VVEC, KLD, KST, VLD, VST) \
TTSORT_NOINLINE static void KV_FN(TAG##_v_pow2_scalar)(KTY *k, VTY *v, long long n, int down) { \
    for (long long d = n >> 1; d > 0; d >>= 1) \
        for (long long b = 0; b < n; b += d << 1) \
            for (long long i = 0; i < d; i++) { \
                if (!down) SCALAR_MM(&k[b + i], &v[b + i], &k[b + d + i], &v[b + d + i]); \
                else       SCALAR_MM(&k[b + d + i], &v[b + d + i], &k[b + i], &v[b + i]); \
            } \
} \
KV_DEF_SORT_SIMD(TAG, KTY, VTY, SCALAR_MM, LANES, KVEC, VVEC, KLD, KST, VLD, VST) \
static void KV_FN(TAG##_sort_any)(KTY *keys, VTY *vals, long long n) { \
    if (n <= 1) return; \
    uint64_t rem = (uint64_t)n; \
    long long suffix = 0; \
    while (rem > 0) { \
        long long size = (long long)(rem & (0ULL - rem)); \
        long long off = n - suffix - size; \
        if (suffix == 0) { \
            KV_FN(TAG##_sort_pow2)(keys + off, vals + off, size, 0); \
        } else { \
            KV_FN(TAG##_sort_pow2)(keys + off, vals + off, size, 1); \
            KV_FN(TAG##_v_any)(keys + off, vals + off, size, size + suffix); \
        } \
        suffix += size; \
        rem &= rem - 1ULL; \
    } \
}

/* Vector load/store, compare-exchange, and 64-bit streaming primitives per backend. */

#if KV_BACKEND == 3
#define KV32_L 16
#define KV64_L 8
#define KV_LD512(p)     _mm512_loadu_si512((const void *)(p))
#define KV_ST512(p, x)  _mm512_storeu_si512((void *)(p), (x))
#define KV_LD256(p)     _mm256_loadu_si256((const __m256i *)(p))
#define KV_ST256(p, x)  _mm256_storeu_si256((__m256i *)(p), (x))
#define KV64_VEC        __m512i
#define KV64_VVEC       __m512i
#define KV64_FMVEC      __m256i
#define KV64_FMSET1(m)  _mm256_set1_epi32((int32_t)(m))
#define KV64_SET1(x)    _mm512_set1_epi64((int64_t)(x))
#define KV64_LD(p)      _mm512_loadu_si512((const void *)(p))
#define KV64_ST(p, v)   _mm512_storeu_si512((void *)(p), (v))
#define KV64_VLD(p)     _mm512_loadu_si512((const void *)(p))
#define KV64_VST(p, v)  _mm512_storeu_si512((void *)(p), (v))
#define KV64_XOR(a, b)  _mm512_xor_si512((a), (b))
#define PK64_MM(a, b) do { \
    __m512i kv_lo = _mm512_min_epi64((a), (b)); \
    (b) = _mm512_max_epi64((a), (b)); (a) = kv_lo; \
} while (0)
#define PK64_VMIN(a, b) do { (a) = _mm512_min_epi64((a), (b)); } while (0)

/* Use mask_blend + register barriers so compilers cannot fold loads into
 * fault-suppressing secret-masked EVEX memory operands. */
#define KV_DEF_AVX512_MM(TAG, KVEC, VVEC, MTY, CMP, KBLEND, VBLEND) \
KV_AINLINE void KV_FN(TAG##_mm)(KVEC *ka, VVEC *va, KVEC *kb, VVEC *vb) { \
    KVEC ka0 = *ka, kb0 = *kb; \
    VVEC va0 = *va, vb0 = *vb; \
    KV_REG_ZMM(ka0); KV_REG_ZMM(kb0); KV_REG_ZMM(va0); KV_REG_ZMM(vb0); \
    MTY m = CMP(ka0, kb0); \
    KVEC nka = KBLEND(m, ka0, kb0), nkb = KBLEND(m, kb0, ka0); \
    VVEC nva = VBLEND(m, va0, vb0), nvb = VBLEND(m, vb0, va0); \
    KV_REG_ZMM(nka); KV_REG_ZMM(nkb); KV_REG_ZMM(nva); KV_REG_ZMM(nvb); \
    *ka = nka; *kb = nkb; *va = nva; *vb = nvb; \
} \
KV_AINLINE void KV_FN(TAG##_lane_step)(KVEC *k, VVEC *v, KVEC pk, VVEC pv, MTY hi) { \
    KVEC k0 = *k; VVEC v0 = *v; \
    KV_REG_ZMM(k0); KV_REG_ZMM(pk); KV_REG_ZMM(v0); KV_REG_ZMM(pv); \
    MTY sw = (MTY)((CMP(k0, pk) & ~hi) | (CMP(pk, k0) & hi)); \
    KVEC nk = KBLEND(sw, k0, pk); VVEC nv = VBLEND(sw, v0, pv); \
    KV_REG_ZMM(nk); KV_REG_ZMM(nv); \
    *k = nk; *v = nv; \
}

KV_DEF_AVX512_MM(kv32,   __m512i, __m512i, __mmask16, _mm512_cmpgt_epi32_mask, _mm512_mask_blend_epi32, _mm512_mask_blend_epi32)
KV_DEF_AVX512_MM(kv64,   __m512i, __m512i, __mmask8,  _mm512_cmpgt_epi64_mask, _mm512_mask_blend_epi64, _mm512_mask_blend_epi64)
KV_DEF_AVX512_MM(kv3264, __m256i, __m512i, __mmask8,  _mm256_cmpgt_epi32_mask, _mm256_mask_blend_epi32, _mm512_mask_blend_epi64)

KV_AINLINE void KV_FN(kv64_vmin)(__m512i *ka, __m512i *va, __m512i kb, __m512i vb) {
    __m512i ka0 = *ka, va0 = *va;
    KV_REG_ZMM(ka0); KV_REG_ZMM(kb); KV_REG_ZMM(va0); KV_REG_ZMM(vb);
    __mmask8 m = _mm512_cmpgt_epi64_mask(ka0, kb);
    __m512i nka = _mm512_mask_blend_epi64(m, ka0, kb);
    __m512i nva = _mm512_mask_blend_epi64(m, va0, vb);
    KV_REG_ZMM(nka); KV_REG_ZMM(nva);
    *ka = nka; *va = nva;
}
KV_AINLINE void KV_FN(kv32_v_lane)(__m512i *k, __m512i *v, int down) {
    __mmask16 f = down ? 0xFFFFu : 0x0000u;
    KV_FN(kv32_lane_step)(k, v, _mm512_shuffle_i32x4(*k, *k, 0x4E), _mm512_shuffle_i32x4(*v, *v, 0x4E), (__mmask16)(0xFF00u ^ f));
    KV_FN(kv32_lane_step)(k, v, _mm512_shuffle_i32x4(*k, *k, 0xB1), _mm512_shuffle_i32x4(*v, *v, 0xB1), (__mmask16)(0xF0F0u ^ f));
    KV_FN(kv32_lane_step)(k, v, _mm512_shuffle_epi32(*k, (_MM_PERM_ENUM)0x4E), _mm512_shuffle_epi32(*v, (_MM_PERM_ENUM)0x4E), (__mmask16)(0xCCCCu ^ f));
    KV_FN(kv32_lane_step)(k, v, _mm512_shuffle_epi32(*k, (_MM_PERM_ENUM)0xB1), _mm512_shuffle_epi32(*v, (_MM_PERM_ENUM)0xB1), (__mmask16)(0xAAAAu ^ f));
}
KV_AINLINE void KV_FN(kv32_sort_lane)(__m512i *k, __m512i *v, int down) {
    KV_FN(kv32_lane_step)(k, v, _mm512_shuffle_epi32(*k, (_MM_PERM_ENUM)0xB1), _mm512_shuffle_epi32(*v, (_MM_PERM_ENUM)0xB1), 0x6666u);
    KV_FN(kv32_lane_step)(k, v, _mm512_shuffle_epi32(*k, (_MM_PERM_ENUM)0x4E), _mm512_shuffle_epi32(*v, (_MM_PERM_ENUM)0x4E), 0x3C3Cu);
    KV_FN(kv32_lane_step)(k, v, _mm512_shuffle_epi32(*k, (_MM_PERM_ENUM)0xB1), _mm512_shuffle_epi32(*v, (_MM_PERM_ENUM)0xB1), 0x5A5Au);
    KV_FN(kv32_lane_step)(k, v, _mm512_shuffle_i32x4(*k, *k, 0xB1), _mm512_shuffle_i32x4(*v, *v, 0xB1), 0x0FF0u);
    KV_FN(kv32_lane_step)(k, v, _mm512_shuffle_epi32(*k, (_MM_PERM_ENUM)0x4E), _mm512_shuffle_epi32(*v, (_MM_PERM_ENUM)0x4E), 0x33CCu);
    KV_FN(kv32_lane_step)(k, v, _mm512_shuffle_epi32(*k, (_MM_PERM_ENUM)0xB1), _mm512_shuffle_epi32(*v, (_MM_PERM_ENUM)0xB1), 0x55AAu);
    KV_FN(kv32_v_lane)(k, v, down);
}
KV_AINLINE void KV_FN(kv64_v_lane)(__m512i *k, __m512i *v, int down) {
    __mmask8 f = down ? 0xFFu : 0x00u;
    KV_FN(kv64_lane_step)(k, v, _mm512_shuffle_i64x2(*k, *k, 0x4E), _mm512_shuffle_i64x2(*v, *v, 0x4E), (__mmask8)(0xF0u ^ f));
    KV_FN(kv64_lane_step)(k, v, _mm512_permutex_epi64(*k, 0x4E), _mm512_permutex_epi64(*v, 0x4E), (__mmask8)(0xCCu ^ f));
    KV_FN(kv64_lane_step)(k, v, _mm512_permutex_epi64(*k, 0xB1), _mm512_permutex_epi64(*v, 0xB1), (__mmask8)(0xAAu ^ f));
}
KV_AINLINE void KV_FN(kv64_sort_lane)(__m512i *k, __m512i *v, int down) {
    KV_FN(kv64_lane_step)(k, v, _mm512_permutex_epi64(*k, 0xB1), _mm512_permutex_epi64(*v, 0xB1), 0x66u);
    KV_FN(kv64_lane_step)(k, v, _mm512_permutex_epi64(*k, 0x4E), _mm512_permutex_epi64(*v, 0x4E), 0x3Cu);
    KV_FN(kv64_lane_step)(k, v, _mm512_permutex_epi64(*k, 0xB1), _mm512_permutex_epi64(*v, 0xB1), 0x5Au);
    KV_FN(kv64_v_lane)(k, v, down);
}
KV_AINLINE void KV_FN(kv3264_v_lane)(__m256i *k, __m512i *v, int down) {
    __mmask8 f = down ? 0xFFu : 0x00u;
    KV_FN(kv3264_lane_step)(k, v, _mm256_permute2x128_si256(*k, *k, 0x01), _mm512_shuffle_i64x2(*v, *v, 0x4E), (__mmask8)(0xF0u ^ f));
    KV_FN(kv3264_lane_step)(k, v, _mm256_shuffle_epi32(*k, 0x4E), _mm512_permutex_epi64(*v, 0x4E), (__mmask8)(0xCCu ^ f));
    KV_FN(kv3264_lane_step)(k, v, _mm256_shuffle_epi32(*k, 0xB1), _mm512_permutex_epi64(*v, 0xB1), (__mmask8)(0xAAu ^ f));
}
KV_AINLINE void KV_FN(kv3264_sort_lane)(__m256i *k, __m512i *v, int down) {
    KV_FN(kv3264_lane_step)(k, v, _mm256_shuffle_epi32(*k, 0xB1), _mm512_permutex_epi64(*v, 0xB1), 0x66u);
    KV_FN(kv3264_lane_step)(k, v, _mm256_shuffle_epi32(*k, 0x4E), _mm512_permutex_epi64(*v, 0x4E), 0x3Cu);
    KV_FN(kv3264_lane_step)(k, v, _mm256_shuffle_epi32(*k, 0xB1), _mm512_permutex_epi64(*v, 0xB1), 0x5Au);
    KV_FN(kv3264_v_lane)(k, v, down);
}
KV_AINLINE __m512i KV_FN(pack32_vload)(const uint32_t *keys, const uint32_t *vals,
                                       long long off, __m256i vfm, __m512i vxor) {
    __m256i k8 = KV_LD256(keys + off);
    k8 = _mm256_xor_si256(k8, _mm256_and_si256(_mm256_srli_epi32(_mm256_srai_epi32(k8, 31), 1), vfm));
    __m256i v8 = vals ? KV_LD256(vals + off)
        : _mm256_add_epi32(_mm256_set1_epi32((int32_t)off), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    __m512i p = _mm512_or_si512(_mm512_slli_epi64(_mm512_cvtepu32_epi64(k8), 32), _mm512_cvtepu32_epi64(v8));
    return _mm512_xor_si512(p, vxor);
}
KV_AINLINE __m512i KV_FN(f32_vload_u64)(const float *p, __m512i vx) {
    __m256i v = KV_LD256(p);
    v = _mm256_xor_si256(v, _mm256_or_si256(_mm256_srai_epi32(v, 31), _mm256_set1_epi32((int32_t)0x80000000u)));
    return _mm512_xor_si512(_mm512_cvtepu32_epi64(v), vx);
}
KV_AINLINE __m512i KV_FN(f64_vload_u64)(const double *p, __m512i vx) {
    __m512i v = KV_LD512(p);
    return _mm512_xor_si512(_mm512_xor_si512(v, _mm512_srli_epi64(_mm512_srai_epi64(v, 63), 1)), vx);
}
KV_AINLINE __m512i KV_FN(i32_vload_u64)(const int32_t *p, __m512i vx) {
    return _mm512_xor_si512(_mm512_cvtepi32_epi64(KV_LD256(p)), vx);
}
KV_AINLINE __m512i KV_FN(u32_vload_u64)(const uint32_t *p, __m512i vx) {
    return _mm512_xor_si512(_mm512_cvtepu32_epi64(KV_LD256(p)), vx);
}
KV_AINLINE __m512i KV_FN(u64_vload_val)(const uint64_t *vals, long long off) {
    return vals ? KV_LD512(vals + off)
        : _mm512_add_epi64(_mm512_set1_epi64((int64_t)off), _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7));
}

KV_DEF_SORT_CORE(kv32,   int32_t, uint32_t, ttsort_ct_minmax_kv32,    KV32_L, __m512i, __m512i, KV_LD512, KV_ST512, KV_LD512, KV_ST512)
KV_DEF_SORT_CORE(kv64,   int64_t, uint64_t, ttsort_ct_minmax_kv64,    KV64_L, __m512i, __m512i, KV_LD512, KV_ST512, KV_LD512, KV_ST512)
KV_DEF_SORT_CORE(kv3264, int32_t, uint64_t, ttsort_ct_minmax_kv32_64, KV64_L, __m256i, __m512i, KV_LD256, KV_ST256, KV_LD512, KV_ST512)
#undef KV_DEF_AVX512_MM
#undef KV_LD512
#undef KV_ST512
#undef KV_LD256
#undef KV_ST256

#elif KV_BACKEND == 2
#define KV32_L 8
#define KV64_L 4
#define KV_LD256(p)     _mm256_loadu_si256((const __m256i *)(p))
#define KV_ST256(p, x)  _mm256_storeu_si256((__m256i *)(p), (x))
#define KV_LD128(p)     _mm_loadu_si128((const __m128i *)(p))
#define KV_ST128(p, x)  _mm_storeu_si128((__m128i *)(p), (x))
#define KV64_VEC        __m256i
#define KV64_VVEC       __m256i
#define KV64_FMVEC      __m128i
#define KV64_FMSET1(m)  _mm_set1_epi32((int32_t)(m))
#define KV64_SET1(x)    _mm256_set1_epi64x((int64_t)(x))
#define KV64_LD(p)      _mm256_loadu_si256((const __m256i *)(p))
#define KV64_ST(p, v)   _mm256_storeu_si256((__m256i *)(p), (v))
#define KV64_VLD(p)     _mm256_loadu_si256((const __m256i *)(p))
#define KV64_VST(p, v)  _mm256_storeu_si256((__m256i *)(p), (v))
#define KV64_XOR(a, b)  _mm256_xor_si256((a), (b))
#define PK64_MM(a, b) do { \
    __m256i kv_m = _mm256_cmpgt_epi64((a), (b)); \
    __m256i kv_d = _mm256_and_si256(_mm256_xor_si256((a), (b)), kv_m); KV_NO_PBLEND(kv_d); \
    (a) = _mm256_xor_si256((a), kv_d); (b) = _mm256_xor_si256((b), kv_d); \
} while (0)
#define PK64_VMIN(a, b) do { \
    __m256i kv_m = _mm256_cmpgt_epi64((a), (b)); \
    __m256i kv_d = _mm256_and_si256(_mm256_xor_si256((a), (b)), kv_m); KV_NO_PBLEND(kv_d); \
    (a) = _mm256_xor_si256((a), kv_d); \
} while (0)

#define KV_DEF_AVX2_MM(TAG, CMP) \
KV_AINLINE void KV_FN(TAG##_mm)(__m256i *ka, __m256i *va, __m256i *kb, __m256i *vb) { \
    __m256i m  = CMP(*ka, *kb); \
    __m256i dk = _mm256_and_si256(_mm256_xor_si256(*ka, *kb), m); KV_NO_PBLEND(dk); \
    __m256i dv = _mm256_and_si256(_mm256_xor_si256(*va, *vb), m); KV_NO_PBLEND(dv); \
    *ka = _mm256_xor_si256(*ka, dk); *kb = _mm256_xor_si256(*kb, dk); \
    *va = _mm256_xor_si256(*va, dv); *vb = _mm256_xor_si256(*vb, dv); \
} \
KV_AINLINE void KV_FN(TAG##_lane_step)(__m256i *k, __m256i *v, __m256i pk, __m256i pv, __m256i hi) { \
    __m256i sw = _mm256_or_si256(_mm256_andnot_si256(hi, CMP(*k, pk)), \
                                 _mm256_and_si256(hi, CMP(pk, *k))); \
    __m256i dk = _mm256_and_si256(_mm256_xor_si256(*k, pk), sw); KV_NO_PBLEND(dk); \
    __m256i dv = _mm256_and_si256(_mm256_xor_si256(*v, pv), sw); KV_NO_PBLEND(dv); \
    *k = _mm256_xor_si256(*k, dk); *v = _mm256_xor_si256(*v, dv); \
}

KV_DEF_AVX2_MM(kv32, _mm256_cmpgt_epi32)
KV_DEF_AVX2_MM(kv64, _mm256_cmpgt_epi64)

KV_AINLINE void KV_FN(kv64_vmin)(__m256i *ka, __m256i *va, __m256i kb, __m256i vb) {
    __m256i m  = _mm256_cmpgt_epi64(*ka, kb);
    __m256i dk = _mm256_and_si256(_mm256_xor_si256(*ka, kb), m); KV_NO_PBLEND(dk);
    __m256i dv = _mm256_and_si256(_mm256_xor_si256(*va, vb), m); KV_NO_PBLEND(dv);
    *ka = _mm256_xor_si256(*ka, dk); *va = _mm256_xor_si256(*va, dv);
}
KV_AINLINE void KV_FN(kv32_v_lane)(__m256i *k, __m256i *v, int down) {
    __m256i f = _mm256_set1_epi32(down ? -1 : 0);
    KV_FN(kv32_lane_step)(k, v, _mm256_permute2x128_si256(*k, *k, 0x01), _mm256_permute2x128_si256(*v, *v, 0x01),
                          _mm256_xor_si256(_mm256_setr_epi32(0, 0, 0, 0, -1, -1, -1, -1), f));
    KV_FN(kv32_lane_step)(k, v, _mm256_shuffle_epi32(*k, 0x4E), _mm256_shuffle_epi32(*v, 0x4E),
                          _mm256_xor_si256(_mm256_setr_epi32(0, 0, -1, -1, 0, 0, -1, -1), f));
    KV_FN(kv32_lane_step)(k, v, _mm256_shuffle_epi32(*k, 0xB1), _mm256_shuffle_epi32(*v, 0xB1),
                          _mm256_xor_si256(_mm256_setr_epi32(0, -1, 0, -1, 0, -1, 0, -1), f));
}
KV_AINLINE void KV_FN(kv32_sort_lane)(__m256i *k, __m256i *v, int down) {
    KV_FN(kv32_lane_step)(k, v, _mm256_shuffle_epi32(*k, 0xB1), _mm256_shuffle_epi32(*v, 0xB1), _mm256_setr_epi32(0, -1, -1, 0, 0, -1, -1, 0));
    KV_FN(kv32_lane_step)(k, v, _mm256_shuffle_epi32(*k, 0x4E), _mm256_shuffle_epi32(*v, 0x4E), _mm256_setr_epi32(0, 0, -1, -1, -1, -1, 0, 0));
    KV_FN(kv32_lane_step)(k, v, _mm256_shuffle_epi32(*k, 0xB1), _mm256_shuffle_epi32(*v, 0xB1), _mm256_setr_epi32(0, -1, 0, -1, -1, 0, -1, 0));
    KV_FN(kv32_v_lane)(k, v, down);
}
KV_AINLINE void KV_FN(kv64_v_lane)(__m256i *k, __m256i *v, int down) {
    __m256i f = _mm256_set1_epi64x(down ? -1LL : 0LL);
    KV_FN(kv64_lane_step)(k, v, _mm256_permute4x64_epi64(*k, 0x4E), _mm256_permute4x64_epi64(*v, 0x4E),
                          _mm256_xor_si256(_mm256_setr_epi64x(0, 0, -1, -1), f));
    KV_FN(kv64_lane_step)(k, v, _mm256_shuffle_epi32(*k, 0x4E), _mm256_shuffle_epi32(*v, 0x4E),
                          _mm256_xor_si256(_mm256_setr_epi64x(0, -1, 0, -1), f));
}
KV_AINLINE void KV_FN(kv64_sort_lane)(__m256i *k, __m256i *v, int down) {
    KV_FN(kv64_lane_step)(k, v, _mm256_shuffle_epi32(*k, 0x4E), _mm256_shuffle_epi32(*v, 0x4E), _mm256_setr_epi64x(0, -1, -1, 0));
    KV_FN(kv64_v_lane)(k, v, down);
}
KV_AINLINE void KV_FN(kv3264_mm)(__m128i *ka, __m256i *va, __m128i *kb, __m256i *vb) {
    __m128i mk = _mm_cmpgt_epi32(*ka, *kb);
    __m256i mv = _mm256_cvtepi32_epi64(mk);
    __m128i dk = _mm_and_si128(_mm_xor_si128(*ka, *kb), mk); KV_NO_PBLEND(dk);
    __m256i dv = _mm256_and_si256(_mm256_xor_si256(*va, *vb), mv); KV_NO_PBLEND(dv);
    *ka = _mm_xor_si128(*ka, dk); *kb = _mm_xor_si128(*kb, dk);
    *va = _mm256_xor_si256(*va, dv); *vb = _mm256_xor_si256(*vb, dv);
}
KV_AINLINE void KV_FN(kv3264_lane_step)(__m128i *k, __m256i *v, __m128i pk, __m256i pv, __m128i hi) {
    __m128i swk = _mm_or_si128(_mm_andnot_si128(hi, _mm_cmpgt_epi32(*k, pk)),
                               _mm_and_si128(hi, _mm_cmpgt_epi32(pk, *k)));
    __m256i swv = _mm256_cvtepi32_epi64(swk);
    __m128i dk = _mm_and_si128(_mm_xor_si128(*k, pk), swk); KV_NO_PBLEND(dk);
    __m256i dv = _mm256_and_si256(_mm256_xor_si256(*v, pv), swv); KV_NO_PBLEND(dv);
    *k = _mm_xor_si128(*k, dk); *v = _mm256_xor_si256(*v, dv);
}
KV_AINLINE void KV_FN(kv3264_v_lane)(__m128i *k, __m256i *v, int down) {
    __m128i f = _mm_set1_epi32(down ? -1 : 0);
    KV_FN(kv3264_lane_step)(k, v, _mm_shuffle_epi32(*k, 0x4E), _mm256_permute4x64_epi64(*v, 0x4E),
                            _mm_xor_si128(_mm_setr_epi32(0, 0, -1, -1), f));
    KV_FN(kv3264_lane_step)(k, v, _mm_shuffle_epi32(*k, 0xB1), _mm256_shuffle_epi32(*v, 0x4E),
                            _mm_xor_si128(_mm_setr_epi32(0, -1, 0, -1), f));
}
KV_AINLINE void KV_FN(kv3264_sort_lane)(__m128i *k, __m256i *v, int down) {
    KV_FN(kv3264_lane_step)(k, v, _mm_shuffle_epi32(*k, 0xB1), _mm256_shuffle_epi32(*v, 0x4E), _mm_setr_epi32(0, -1, -1, 0));
    KV_FN(kv3264_v_lane)(k, v, down);
}
KV_AINLINE __m256i KV_FN(pack32_vload)(const uint32_t *keys, const uint32_t *vals,
                                       long long off, __m128i vfm, __m256i vxor) {
    __m128i k4 = KV_LD128(keys + off);
    k4 = _mm_xor_si128(k4, _mm_and_si128(_mm_srli_epi32(_mm_srai_epi32(k4, 31), 1), vfm));
    __m128i v4 = vals ? KV_LD128(vals + off)
        : _mm_add_epi32(_mm_set1_epi32((int32_t)off), _mm_setr_epi32(0, 1, 2, 3));
    __m256i p = _mm256_or_si256(_mm256_slli_epi64(_mm256_cvtepu32_epi64(k4), 32), _mm256_cvtepu32_epi64(v4));
    return _mm256_xor_si256(p, vxor);
}
KV_AINLINE __m256i KV_FN(f32_vload_u64)(const float *p, __m256i vx) {
    __m128i v = KV_LD128(p);
    v = _mm_xor_si128(v, _mm_or_si128(_mm_srai_epi32(v, 31), _mm_set1_epi32((int32_t)0x80000000u)));
    return _mm256_xor_si256(_mm256_cvtepu32_epi64(v), vx);
}
KV_AINLINE __m256i KV_FN(f64_vload_u64)(const double *p, __m256i vx) {
    __m256i v = KV_LD256(p);
    return _mm256_xor_si256(_mm256_xor_si256(v, _mm256_srli_epi64(_mm256_cmpgt_epi64(_mm256_setzero_si256(), v), 1)), vx);
}
KV_AINLINE __m256i KV_FN(i32_vload_u64)(const int32_t *p, __m256i vx) {
    return _mm256_xor_si256(_mm256_cvtepi32_epi64(KV_LD128(p)), vx);
}
KV_AINLINE __m256i KV_FN(u32_vload_u64)(const uint32_t *p, __m256i vx) {
    return _mm256_xor_si256(_mm256_cvtepu32_epi64(KV_LD128(p)), vx);
}
KV_AINLINE __m256i KV_FN(u64_vload_val)(const uint64_t *vals, long long off) {
    return vals ? KV_LD256(vals + off)
        : _mm256_add_epi64(_mm256_set1_epi64x((int64_t)off), _mm256_setr_epi64x(0, 1, 2, 3));
}

KV_DEF_SORT_CORE(kv32,   int32_t, uint32_t, ttsort_ct_minmax_kv32,    KV32_L, __m256i, __m256i, KV_LD256, KV_ST256, KV_LD256, KV_ST256)
KV_DEF_SORT_CORE(kv64,   int64_t, uint64_t, ttsort_ct_minmax_kv64,    KV64_L, __m256i, __m256i, KV_LD256, KV_ST256, KV_LD256, KV_ST256)
KV_DEF_SORT_CORE(kv3264, int32_t, uint64_t, ttsort_ct_minmax_kv32_64, KV64_L, __m128i, __m256i, KV_LD128, KV_ST128, KV_LD256, KV_ST256)
#undef KV_DEF_AVX2_MM
#undef KV_LD256
#undef KV_ST256
#undef KV_LD128
#undef KV_ST128

#elif KV_BACKEND == 4
#define KV32_L 4
#define KV64_L 2
#define KV64_VEC        int64x2_t
#define KV64_VVEC       uint64x2_t
#define KV64_FMVEC      uint32x2_t
#define KV64_FMSET1(m)  vdup_n_u32((m))
#define KV64_SET1(x)    vdupq_n_s64((int64_t)(x))
#define KV64_LD(p)      vld1q_s64((const int64_t *)(p))
#define KV64_ST(p, v)   vst1q_s64((int64_t *)(p), (v))
#define KV64_VLD(p)     vld1q_u64((p))
#define KV64_VST(p, v)  vst1q_u64((p), (v))
#define KV64_XOR(a, b)  veorq_s64((a), (b))
#define PK64_MM(a, b) do { \
    uint64x2_t kv_m = vcgtq_s64((a), (b)); \
    int64x2_t kv_lo = vbslq_s64(kv_m, (b), (a)); \
    (b) = vbslq_s64(kv_m, (a), (b)); (a) = kv_lo; \
} while (0)
#define PK64_VMIN(a, b) do { (a) = vbslq_s64(vcgtq_s64((a), (b)), (b), (a)); } while (0)

#define KV_DEF_NEON_MM(TAG, KVEC, VVEC, CMP, KBSL, VBSL) \
KV_AINLINE void KV_FN(TAG##_mm)(KVEC *ka, VVEC *va, KVEC *kb, VVEC *vb) { \
    VVEC m = CMP(*ka, *kb); \
    KVEC nka = KBSL(m, *kb, *ka), nkb = KBSL(m, *ka, *kb); \
    VVEC nva = VBSL(m, *vb, *va), nvb = VBSL(m, *va, *vb); \
    *ka = nka; *kb = nkb; *va = nva; *vb = nvb; \
}

KV_DEF_NEON_MM(kv32, int32x4_t, uint32x4_t, vcgtq_s32, vbslq_s32, vbslq_u32)
KV_DEF_NEON_MM(kv64, int64x2_t, uint64x2_t, vcgtq_s64, vbslq_s64, vbslq_u64)

KV_AINLINE void KV_FN(kv64_vmin)(int64x2_t *ka, uint64x2_t *va, int64x2_t kb, uint64x2_t vb) {
    uint64x2_t m = vcgtq_s64(*ka, kb);
    *ka = vbslq_s64(m, kb, *ka); *va = vbslq_u64(m, vb, *va);
}
KV_AINLINE void KV_FN(kv32_lane_step)(int32x4_t *k, uint32x4_t *v, int32x4_t pk, uint32x4_t pv, uint32x4_t hi) {
    uint32x4_t sw = vbslq_u32(hi, vcgtq_s32(pk, *k), vcgtq_s32(*k, pk));
    *k = vbslq_s32(sw, pk, *k); *v = vbslq_u32(sw, pv, *v);
}
KV_AINLINE void KV_FN(kv32_v_lane)(int32x4_t *k, uint32x4_t *v, int down) {
    static const uint32_t m2[4] = {0u, 0u, 0xFFFFFFFFu, 0xFFFFFFFFu};
    static const uint32_t m1[4] = {0u, 0xFFFFFFFFu, 0u, 0xFFFFFFFFu};
    uint32x4_t f = vdupq_n_u32(down ? 0xFFFFFFFFu : 0u);
    KV_FN(kv32_lane_step)(k, v, vextq_s32(*k, *k, 2), vextq_u32(*v, *v, 2), veorq_u32(vld1q_u32(m2), f));
    KV_FN(kv32_lane_step)(k, v, vrev64q_s32(*k), vrev64q_u32(*v), veorq_u32(vld1q_u32(m1), f));
}
KV_AINLINE void KV_FN(kv32_sort_lane)(int32x4_t *k, uint32x4_t *v, int down) {
    static const uint32_t m0[4] = {0u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u};
    KV_FN(kv32_lane_step)(k, v, vrev64q_s32(*k), vrev64q_u32(*v), vld1q_u32(m0));
    KV_FN(kv32_v_lane)(k, v, down);
}
KV_AINLINE void KV_FN(kv64_v_lane)(int64x2_t *k, uint64x2_t *v, int down) {
    static const uint64_t m1[2] = {0ULL, 0xFFFFFFFFFFFFFFFFULL};
    uint64x2_t hi = veorq_u64(vld1q_u64(m1), vdupq_n_u64(down ? 0xFFFFFFFFFFFFFFFFULL : 0ULL));
    int64x2_t pk = vextq_s64(*k, *k, 1); uint64x2_t pv = vextq_u64(*v, *v, 1);
    uint64x2_t sw = vbslq_u64(hi, vcgtq_s64(pk, *k), vcgtq_s64(*k, pk));
    *k = vbslq_s64(sw, pk, *k); *v = vbslq_u64(sw, pv, *v);
}
KV_AINLINE void KV_FN(kv64_sort_lane)(int64x2_t *k, uint64x2_t *v, int down) { KV_FN(kv64_v_lane)(k, v, down); }
KV_AINLINE void KV_FN(kv3264_mm)(int32x2_t *ka, uint64x2_t *va, int32x2_t *kb, uint64x2_t *vb) {
    uint32x2_t mk = vcgt_s32(*ka, *kb);
    uint64x2_t mv = vreinterpretq_u64_s64(vmovl_s32(vreinterpret_s32_u32(mk)));
    int32x2_t  nka = vbsl_s32(mk, *kb, *ka), nkb = vbsl_s32(mk, *ka, *kb);
    uint64x2_t nva = vbslq_u64(mv, *vb, *va), nvb = vbslq_u64(mv, *va, *vb);
    *ka = nka; *kb = nkb; *va = nva; *vb = nvb;
}
KV_AINLINE void KV_FN(kv3264_v_lane)(int32x2_t *k, uint64x2_t *v, int down) {
    static const uint32_t m1[2] = {0u, 0xFFFFFFFFu};
    uint32x2_t hi = veor_u32(vld1_u32(m1), vdup_n_u32(down ? 0xFFFFFFFFu : 0u));
    int32x2_t pk = vrev64_s32(*k); uint64x2_t pv = vextq_u64(*v, *v, 1);
    uint32x2_t swk = vbsl_u32(hi, vcgt_s32(pk, *k), vcgt_s32(*k, pk));
    uint64x2_t swv = vreinterpretq_u64_s64(vmovl_s32(vreinterpret_s32_u32(swk)));
    *k = vbsl_s32(swk, pk, *k); *v = vbslq_u64(swv, pv, *v);
}
KV_AINLINE void KV_FN(kv3264_sort_lane)(int32x2_t *k, uint64x2_t *v, int down) { KV_FN(kv3264_v_lane)(k, v, down); }
KV_AINLINE int64x2_t KV_FN(pack32_vload)(const uint32_t *keys, const uint32_t *vals,
                                         long long off, uint32x2_t vfm, int64x2_t vxor) {
    static const uint32_t idx2[2] = {0u, 1u};
    uint32x2_t k2 = vld1_u32(keys + off);
    k2 = veor_u32(k2, vand_u32(vshr_n_u32(vreinterpret_u32_s32(vshr_n_s32(vreinterpret_s32_u32(k2), 31)), 1), vfm));
    uint32x2_t v2 = vals ? vld1_u32(vals + off) : vadd_u32(vdup_n_u32((uint32_t)off), vld1_u32(idx2));
    uint64x2_t p = vorrq_u64(vshlq_n_u64(vmovl_u32(k2), 32), vmovl_u32(v2));
    return veorq_s64(vreinterpretq_s64_u64(p), vxor);
}
KV_AINLINE int64x2_t KV_FN(f32_vload_u64)(const float *p, int64x2_t vx) {
    uint32x2_t v = vld1_u32((const uint32_t *)p);
    uint32x2_t m = vorr_u32(vreinterpret_u32_s32(vshr_n_s32(vreinterpret_s32_u32(v), 31)), vdup_n_u32(0x80000000u));
    return veorq_s64(vreinterpretq_s64_u64(vmovl_u32(veor_u32(v, m))), vx);
}
KV_AINLINE int64x2_t KV_FN(f64_vload_u64)(const double *p, int64x2_t vx) {
    int64x2_t v = vld1q_s64((const int64_t *)p);
    uint64x2_t m = vshrq_n_u64(vreinterpretq_u64_s64(vshrq_n_s64(v, 63)), 1);
    return veorq_s64(vreinterpretq_s64_u64(veorq_u64(vreinterpretq_u64_s64(v), m)), vx);
}
KV_AINLINE int64x2_t KV_FN(i32_vload_u64)(const int32_t *p, int64x2_t vx) {
    return veorq_s64(vmovl_s32(vld1_s32(p)), vx);
}
KV_AINLINE int64x2_t KV_FN(u32_vload_u64)(const uint32_t *p, int64x2_t vx) {
    return veorq_s64(vreinterpretq_s64_u64(vmovl_u32(vld1_u32(p))), vx);
}
KV_AINLINE uint64x2_t KV_FN(u64_vload_val)(const uint64_t *vals, long long off) {
    static const uint64_t idx2[2] = {0ULL, 1ULL};
    return vals ? vld1q_u64(vals + off) : vaddq_u64(vdupq_n_u64((uint64_t)off), vld1q_u64(idx2));
}

KV_DEF_SORT_CORE(kv32,   int32_t, uint32_t, ttsort_ct_minmax_kv32,    KV32_L, int32x4_t, uint32x4_t, vld1q_s32, vst1q_s32, vld1q_u32, vst1q_u32)
KV_DEF_SORT_CORE(kv64,   int64_t, uint64_t, ttsort_ct_minmax_kv64,    KV64_L, int64x2_t, uint64x2_t, vld1q_s64, vst1q_s64, vld1q_u64, vst1q_u64)
KV_DEF_SORT_CORE(kv3264, int32_t, uint64_t, ttsort_ct_minmax_kv32_64, KV64_L, int32x2_t, uint64x2_t, vld1_s32,  vst1_s32,  vld1q_u64, vst1q_u64)
#undef KV_DEF_NEON_MM

#elif KV_BACKEND == 5
#define KV32_L 4
#define KV64_L 2
#define KV64_VEC        __m128i
#define KV64_VVEC       __m128i
#define KV64_FMVEC      __m128i
#define KV64_FMSET1(m)  _mm_set1_epi32((int32_t)(m))
#define KV64_SET1(x)    _mm_set1_epi64x((int64_t)(x))
#define KV64_LD(p)      _mm_loadu_si128((const __m128i *)(p))
#define KV64_ST(p, v)   _mm_storeu_si128((__m128i *)(p), (v))
#define KV64_VLD(p)     _mm_loadu_si128((const __m128i *)(p))
#define KV64_VST(p, v)  _mm_storeu_si128((__m128i *)(p), (v))
#define KV64_XOR(a, b)  _mm_xor_si128((a), (b))
#define PK64_MM(a, b) do { \
    __m128i kv_m = _mm_cmpgt_epi64((a), (b)); \
    __m128i kv_d = _mm_and_si128(_mm_xor_si128((a), (b)), kv_m); \
    KV_NO_PBLEND(kv_d); \
    (a) = _mm_xor_si128((a), kv_d); (b) = _mm_xor_si128((b), kv_d); \
} while (0)
#define PK64_VMIN(a, b) do { \
    __m128i kv_m = _mm_cmpgt_epi64((a), (b)); \
    __m128i kv_d = _mm_and_si128(_mm_xor_si128((a), (b)), kv_m); \
    KV_NO_PBLEND(kv_d); \
    (a) = _mm_xor_si128((a), kv_d); \
} while (0)

#define KV_LD128(p)     _mm_loadu_si128((const __m128i *)(p))
#define KV_ST128(p, v)  _mm_storeu_si128((__m128i *)(p), (v))
#define KV_LD64_128(p)  _mm_loadl_epi64((const __m128i *)(p))
#define KV_ST64_128(p, v) _mm_storel_epi64((__m128i *)(p), (v))

KV_AINLINE void KV_FN(kv32_mm)(__m128i *ka, __m128i *va, __m128i *kb, __m128i *vb) {
    __m128i m = _mm_cmpgt_epi32(*ka, *kb);
    __m128i dk = _mm_and_si128(_mm_xor_si128(*ka, *kb), m);
    __m128i dv = _mm_and_si128(_mm_xor_si128(*va, *vb), m);
    KV_NO_PBLEND(dk); KV_NO_PBLEND(dv);
    *ka = _mm_xor_si128(*ka, dk); *kb = _mm_xor_si128(*kb, dk);
    *va = _mm_xor_si128(*va, dv); *vb = _mm_xor_si128(*vb, dv);
}
KV_AINLINE void KV_FN(kv64_mm)(__m128i *ka, __m128i *va, __m128i *kb, __m128i *vb) {
    __m128i m = _mm_cmpgt_epi64(*ka, *kb);
    __m128i dk = _mm_and_si128(_mm_xor_si128(*ka, *kb), m);
    __m128i dv = _mm_and_si128(_mm_xor_si128(*va, *vb), m);
    KV_NO_PBLEND(dk); KV_NO_PBLEND(dv);
    *ka = _mm_xor_si128(*ka, dk); *kb = _mm_xor_si128(*kb, dk);
    *va = _mm_xor_si128(*va, dv); *vb = _mm_xor_si128(*vb, dv);
}
KV_AINLINE void KV_FN(kv64_vmin)(__m128i *ka, __m128i *va, __m128i kb, __m128i vb) {
    __m128i m = _mm_cmpgt_epi64(*ka, kb);
    __m128i dk = _mm_and_si128(_mm_xor_si128(*ka, kb), m);
    __m128i dv = _mm_and_si128(_mm_xor_si128(*va, vb), m);
    KV_NO_PBLEND(dk); KV_NO_PBLEND(dv);
    *ka = _mm_xor_si128(*ka, dk); *va = _mm_xor_si128(*va, dv);
}
KV_AINLINE void KV_FN(kv32_lane_step)(__m128i *k, __m128i *v, __m128i pk, __m128i pv, __m128i hi) {
    __m128i sw = _mm_or_si128(_mm_andnot_si128(hi, _mm_cmpgt_epi32(*k, pk)),
                              _mm_and_si128(hi, _mm_cmpgt_epi32(pk, *k)));
    __m128i dk = _mm_and_si128(_mm_xor_si128(*k, pk), sw);
    __m128i dv = _mm_and_si128(_mm_xor_si128(*v, pv), sw);
    KV_NO_PBLEND(dk); KV_NO_PBLEND(dv);
    *k = _mm_xor_si128(*k, dk); *v = _mm_xor_si128(*v, dv);
}
KV_AINLINE void KV_FN(kv32_v_lane)(__m128i *k, __m128i *v, int down) {
    __m128i f = _mm_set1_epi32(down ? -1 : 0);
    KV_FN(kv32_lane_step)(k, v, _mm_shuffle_epi32(*k, 0x4E), _mm_shuffle_epi32(*v, 0x4E),
                          _mm_xor_si128(_mm_setr_epi32(0, 0, -1, -1), f));
    KV_FN(kv32_lane_step)(k, v, _mm_shuffle_epi32(*k, 0xB1), _mm_shuffle_epi32(*v, 0xB1),
                          _mm_xor_si128(_mm_setr_epi32(0, -1, 0, -1), f));
}
KV_AINLINE void KV_FN(kv32_sort_lane)(__m128i *k, __m128i *v, int down) {
    KV_FN(kv32_lane_step)(k, v, _mm_shuffle_epi32(*k, 0xB1), _mm_shuffle_epi32(*v, 0xB1),
                          _mm_setr_epi32(0, -1, -1, 0));
    KV_FN(kv32_v_lane)(k, v, down);
}
KV_AINLINE void KV_FN(kv64_v_lane)(__m128i *k, __m128i *v, int down) {
    __m128i hi = _mm_xor_si128(_mm_set_epi64x(-1LL, 0LL), _mm_set1_epi64x(down ? -1LL : 0LL));
    __m128i pk = _mm_shuffle_epi32(*k, 0x4E), pv = _mm_shuffle_epi32(*v, 0x4E);
    __m128i sw = _mm_or_si128(_mm_andnot_si128(hi, _mm_cmpgt_epi64(*k, pk)),
                              _mm_and_si128(hi, _mm_cmpgt_epi64(pk, *k)));
    __m128i dk = _mm_and_si128(_mm_xor_si128(*k, pk), sw);
    __m128i dv = _mm_and_si128(_mm_xor_si128(*v, pv), sw);
    KV_NO_PBLEND(dk); KV_NO_PBLEND(dv);
    *k = _mm_xor_si128(*k, dk); *v = _mm_xor_si128(*v, dv);
}
KV_AINLINE void KV_FN(kv64_sort_lane)(__m128i *k, __m128i *v, int down) { KV_FN(kv64_v_lane)(k, v, down); }
KV_AINLINE void KV_FN(kv3264_mm)(__m128i *ka, __m128i *va, __m128i *kb, __m128i *vb) {
    __m128i mk = _mm_cmpgt_epi32(*ka, *kb);
    __m128i mv = _mm_cvtepi32_epi64(mk);
    __m128i dk = _mm_and_si128(_mm_xor_si128(*ka, *kb), mk);
    __m128i dv = _mm_and_si128(_mm_xor_si128(*va, *vb), mv);
    KV_NO_PBLEND(dk); KV_NO_PBLEND(dv);
    *ka = _mm_xor_si128(*ka, dk); *kb = _mm_xor_si128(*kb, dk);
    *va = _mm_xor_si128(*va, dv); *vb = _mm_xor_si128(*vb, dv);
}
KV_AINLINE void KV_FN(kv3264_v_lane)(__m128i *k, __m128i *v, int down) {
    __m128i hi = _mm_xor_si128(_mm_setr_epi32(0, -1, 0, 0), _mm_set1_epi32(down ? -1 : 0));
    __m128i pk = _mm_shuffle_epi32(*k, 0xB1), pv = _mm_shuffle_epi32(*v, 0x4E);
    __m128i swk = _mm_or_si128(_mm_andnot_si128(hi, _mm_cmpgt_epi32(*k, pk)),
                               _mm_and_si128(hi, _mm_cmpgt_epi32(pk, *k)));
    __m128i swv = _mm_cvtepi32_epi64(swk);
    __m128i dk = _mm_and_si128(_mm_xor_si128(*k, pk), swk);
    __m128i dv = _mm_and_si128(_mm_xor_si128(*v, pv), swv);
    KV_NO_PBLEND(dk); KV_NO_PBLEND(dv);
    *k = _mm_xor_si128(*k, dk); *v = _mm_xor_si128(*v, dv);
}
KV_AINLINE void KV_FN(kv3264_sort_lane)(__m128i *k, __m128i *v, int down) { KV_FN(kv3264_v_lane)(k, v, down); }
KV_AINLINE __m128i KV_FN(pack32_vload)(const uint32_t *keys, const uint32_t *vals,
                                       long long off, __m128i vfm, __m128i vxor) {
    __m128i k2 = _mm_loadl_epi64((const __m128i *)(keys + off));
    k2 = _mm_xor_si128(k2, _mm_and_si128(_mm_srli_epi32(_mm_srai_epi32(k2, 31), 1), vfm));
    __m128i v2 = vals ? _mm_loadl_epi64((const __m128i *)(vals + off))
                      : _mm_add_epi32(_mm_set1_epi32((int32_t)(uint32_t)off), _mm_setr_epi32(0, 1, 0, 0));
    return _mm_xor_si128(_mm_unpacklo_epi32(v2, k2), vxor);
}
KV_AINLINE __m128i KV_FN(f32_vload_u64)(const float *p, __m128i vx) {
    __m128i v = _mm_loadl_epi64((const __m128i *)p);
    __m128i m = _mm_or_si128(_mm_srai_epi32(v, 31), _mm_set1_epi32((int32_t)0x80000000u));
    return _mm_xor_si128(_mm_cvtepu32_epi64(_mm_xor_si128(v, m)), vx);
}
KV_AINLINE __m128i KV_FN(f64_vload_u64)(const double *p, __m128i vx) {
    __m128i v = _mm_loadu_si128((const __m128i *)p);
    __m128i m = _mm_srli_epi64(_mm_cmpgt_epi64(_mm_setzero_si128(), v), 1);
    return _mm_xor_si128(_mm_xor_si128(v, m), vx);
}
KV_AINLINE __m128i KV_FN(i32_vload_u64)(const int32_t *p, __m128i vx) {
    return _mm_xor_si128(_mm_cvtepi32_epi64(_mm_loadl_epi64((const __m128i *)p)), vx);
}
KV_AINLINE __m128i KV_FN(u32_vload_u64)(const uint32_t *p, __m128i vx) {
    return _mm_xor_si128(_mm_cvtepu32_epi64(_mm_loadl_epi64((const __m128i *)p)), vx);
}
KV_AINLINE __m128i KV_FN(u64_vload_val)(const uint64_t *vals, long long off) {
    return vals ? _mm_loadu_si128((const __m128i *)(vals + off))
                : _mm_add_epi64(_mm_set1_epi64x((int64_t)off), _mm_set_epi64x(1LL, 0LL));
}

KV_DEF_SORT_CORE(kv32,   int32_t, uint32_t, ttsort_ct_minmax_kv32,    KV32_L, __m128i, __m128i, KV_LD128,    KV_ST128,    KV_LD128, KV_ST128)
KV_DEF_SORT_CORE(kv64,   int64_t, uint64_t, ttsort_ct_minmax_kv64,    KV64_L, __m128i, __m128i, KV_LD128,    KV_ST128,    KV_LD128, KV_ST128)
KV_DEF_SORT_CORE(kv3264, int32_t, uint64_t, ttsort_ct_minmax_kv32_64, KV64_L, __m128i, __m128i, KV_LD64_128, KV_ST64_128, KV_LD128, KV_ST128)
#undef KV_LD128
#undef KV_ST128
#undef KV_LD64_128
#undef KV_ST64_128

#elif KV_BACKEND == 6
#define KV32_L 4
#define KV64_L 2
#define KV64_VEC        v128_t
#define KV64_VVEC       v128_t
#define KV64_FMVEC      v128_t
#define KV64_FMSET1(m)  wasm_u32x4_splat((m))
#define KV64_SET1(x)    wasm_i64x2_splat((int64_t)(x))
#define KV64_LD(p)      wasm_v128_load((p))
#define KV64_ST(p, v)   wasm_v128_store((p), (v))
#define KV64_VLD(p)     wasm_v128_load((p))
#define KV64_VST(p, v)  wasm_v128_store((p), (v))
#define KV64_XOR(a, b)  wasm_v128_xor((a), (b))
#define PK64_MM(a, b) do { \
    v128_t kv_m = wasm_i64x2_gt((a), (b)); \
    v128_t kv_lo = wasm_v128_bitselect((b), (a), kv_m); \
    (b) = wasm_v128_bitselect((a), (b), kv_m); (a) = kv_lo; \
} while (0)
#define PK64_VMIN(a, b) do { (a) = wasm_v128_bitselect((b), (a), wasm_i64x2_gt((a), (b))); } while (0)

#define KV_LDW(p)     wasm_v128_load((p))
#define KV_STW(p, v)  wasm_v128_store((p), (v))
#define KV_LD64W(p)   wasm_v128_load64_zero((p))
#define KV_ST64W(p, v) wasm_v128_store64_lane((p), (v), 0)

KV_AINLINE void KV_FN(kv32_mm)(v128_t *ka, v128_t *va, v128_t *kb, v128_t *vb) {
    v128_t m = wasm_i32x4_gt(*ka, *kb);
    v128_t nka = wasm_v128_bitselect(*kb, *ka, m), nkb = wasm_v128_bitselect(*ka, *kb, m);
    v128_t nva = wasm_v128_bitselect(*vb, *va, m), nvb = wasm_v128_bitselect(*va, *vb, m);
    *ka = nka; *kb = nkb; *va = nva; *vb = nvb;
}
KV_AINLINE void KV_FN(kv64_mm)(v128_t *ka, v128_t *va, v128_t *kb, v128_t *vb) {
    v128_t m = wasm_i64x2_gt(*ka, *kb);
    v128_t nka = wasm_v128_bitselect(*kb, *ka, m), nkb = wasm_v128_bitselect(*ka, *kb, m);
    v128_t nva = wasm_v128_bitselect(*vb, *va, m), nvb = wasm_v128_bitselect(*va, *vb, m);
    *ka = nka; *kb = nkb; *va = nva; *vb = nvb;
}
KV_AINLINE void KV_FN(kv64_vmin)(v128_t *ka, v128_t *va, v128_t kb, v128_t vb) {
    v128_t m = wasm_i64x2_gt(*ka, kb);
    *ka = wasm_v128_bitselect(kb, *ka, m); *va = wasm_v128_bitselect(vb, *va, m);
}
KV_AINLINE void KV_FN(kv32_lane_step)(v128_t *k, v128_t *v, v128_t pk, v128_t pv, v128_t hi) {
    v128_t sw = wasm_v128_bitselect(wasm_i32x4_gt(pk, *k), wasm_i32x4_gt(*k, pk), hi);
    *k = wasm_v128_bitselect(pk, *k, sw); *v = wasm_v128_bitselect(pv, *v, sw);
}
KV_AINLINE void KV_FN(kv32_v_lane)(v128_t *k, v128_t *v, int down) {
    v128_t f = wasm_i32x4_splat(down ? -1 : 0);
    KV_FN(kv32_lane_step)(k, v, wasm_i32x4_shuffle(*k, *k, 2, 3, 0, 1), wasm_i32x4_shuffle(*v, *v, 2, 3, 0, 1),
                          wasm_v128_xor(wasm_i32x4_make(0, 0, -1, -1), f));
    KV_FN(kv32_lane_step)(k, v, wasm_i32x4_shuffle(*k, *k, 1, 0, 3, 2), wasm_i32x4_shuffle(*v, *v, 1, 0, 3, 2),
                          wasm_v128_xor(wasm_i32x4_make(0, -1, 0, -1), f));
}
KV_AINLINE void KV_FN(kv32_sort_lane)(v128_t *k, v128_t *v, int down) {
    KV_FN(kv32_lane_step)(k, v, wasm_i32x4_shuffle(*k, *k, 1, 0, 3, 2), wasm_i32x4_shuffle(*v, *v, 1, 0, 3, 2),
                          wasm_i32x4_make(0, -1, -1, 0));
    KV_FN(kv32_v_lane)(k, v, down);
}
KV_AINLINE void KV_FN(kv64_v_lane)(v128_t *k, v128_t *v, int down) {
    v128_t hi = wasm_v128_xor(wasm_i64x2_make(0LL, -1LL), wasm_i64x2_splat(down ? -1LL : 0LL));
    v128_t pk = wasm_i64x2_shuffle(*k, *k, 1, 0), pv = wasm_i64x2_shuffle(*v, *v, 1, 0);
    v128_t sw = wasm_v128_bitselect(wasm_i64x2_gt(pk, *k), wasm_i64x2_gt(*k, pk), hi);
    *k = wasm_v128_bitselect(pk, *k, sw); *v = wasm_v128_bitselect(pv, *v, sw);
}
KV_AINLINE void KV_FN(kv64_sort_lane)(v128_t *k, v128_t *v, int down) { KV_FN(kv64_v_lane)(k, v, down); }
KV_AINLINE void KV_FN(kv3264_mm)(v128_t *ka, v128_t *va, v128_t *kb, v128_t *vb) {
    v128_t mk = wasm_i32x4_gt(*ka, *kb);
    v128_t mv = wasm_i64x2_extend_low_i32x4(mk);
    v128_t nka = wasm_v128_bitselect(*kb, *ka, mk), nkb = wasm_v128_bitselect(*ka, *kb, mk);
    v128_t nva = wasm_v128_bitselect(*vb, *va, mv), nvb = wasm_v128_bitselect(*va, *vb, mv);
    *ka = nka; *kb = nkb; *va = nva; *vb = nvb;
}
KV_AINLINE void KV_FN(kv3264_v_lane)(v128_t *k, v128_t *v, int down) {
    v128_t hi = wasm_v128_xor(wasm_i32x4_make(0, -1, 0, 0), wasm_i32x4_splat(down ? -1 : 0));
    v128_t pk = wasm_i32x4_shuffle(*k, *k, 1, 0, 2, 3), pv = wasm_i64x2_shuffle(*v, *v, 1, 0);
    v128_t swk = wasm_v128_bitselect(wasm_i32x4_gt(pk, *k), wasm_i32x4_gt(*k, pk), hi);
    v128_t swv = wasm_i64x2_extend_low_i32x4(swk);
    *k = wasm_v128_bitselect(pk, *k, swk); *v = wasm_v128_bitselect(pv, *v, swv);
}
KV_AINLINE void KV_FN(kv3264_sort_lane)(v128_t *k, v128_t *v, int down) { KV_FN(kv3264_v_lane)(k, v, down); }
KV_AINLINE v128_t KV_FN(pack32_vload)(const uint32_t *keys, const uint32_t *vals,
                                      long long off, v128_t vfm, v128_t vxor) {
    v128_t k2 = wasm_v128_load64_zero(keys + off);
    k2 = wasm_v128_xor(k2, wasm_v128_and(wasm_u32x4_shr(wasm_i32x4_shr(k2, 31), 1), vfm));
    v128_t v2 = vals ? wasm_v128_load64_zero(vals + off)
                     : wasm_i32x4_add(wasm_u32x4_splat((uint32_t)off), wasm_u32x4_make(0u, 1u, 0u, 0u));
    return wasm_v128_xor(wasm_i32x4_shuffle(v2, k2, 0, 4, 1, 5), vxor);
}
KV_AINLINE v128_t KV_FN(f32_vload_u64)(const float *p, v128_t vx) {
    v128_t v = wasm_v128_load64_zero(p);
    v128_t m = wasm_v128_or(wasm_i32x4_shr(v, 31), wasm_u32x4_splat(0x80000000u));
    return wasm_v128_xor(wasm_u64x2_extend_low_u32x4(wasm_v128_xor(v, m)), vx);
}
KV_AINLINE v128_t KV_FN(f64_vload_u64)(const double *p, v128_t vx) {
    v128_t v = wasm_v128_load(p);
    v128_t m = wasm_u64x2_shr(wasm_i64x2_shr(v, 63), 1);
    return wasm_v128_xor(wasm_v128_xor(v, m), vx);
}
KV_AINLINE v128_t KV_FN(i32_vload_u64)(const int32_t *p, v128_t vx) {
    return wasm_v128_xor(wasm_i64x2_extend_low_i32x4(wasm_v128_load64_zero(p)), vx);
}
KV_AINLINE v128_t KV_FN(u32_vload_u64)(const uint32_t *p, v128_t vx) {
    return wasm_v128_xor(wasm_u64x2_extend_low_u32x4(wasm_v128_load64_zero(p)), vx);
}
KV_AINLINE v128_t KV_FN(u64_vload_val)(const uint64_t *vals, long long off) {
    return vals ? wasm_v128_load(vals + off)
                : wasm_i64x2_add(wasm_u64x2_splat((uint64_t)off), wasm_u64x2_make(0ULL, 1ULL));
}

KV_DEF_SORT_CORE(kv32,   int32_t, uint32_t, ttsort_ct_minmax_kv32,    KV32_L, v128_t, v128_t, KV_LDW,   KV_STW,   KV_LDW, KV_STW)
KV_DEF_SORT_CORE(kv64,   int64_t, uint64_t, ttsort_ct_minmax_kv64,    KV64_L, v128_t, v128_t, KV_LDW,   KV_STW,   KV_LDW, KV_STW)
KV_DEF_SORT_CORE(kv3264, int32_t, uint64_t, ttsort_ct_minmax_kv32_64, KV64_L, v128_t, v128_t, KV_LD64W, KV_ST64W, KV_LDW, KV_STW)
#undef KV_LDW
#undef KV_STW
#undef KV_LD64W
#undef KV_ST64W

#else
#define KV32_L 1
#define KV64_L 1
KV_DEF_SORT_CORE(kv32,   int32_t, uint32_t, ttsort_ct_minmax_kv32,    1, int32_t, uint32_t, 0, 0, 0, 0)
KV_DEF_SORT_CORE(kv64,   int64_t, uint64_t, ttsort_ct_minmax_kv64,    1, int64_t, uint64_t, 0, 0, 0, 0)
KV_DEF_SORT_CORE(kv3264, int32_t, uint64_t, ttsort_ct_minmax_kv32_64, 1, int32_t, uint64_t, 0, 0, 0, 0)
#endif

/* Public in-place KV sort wrappers. */

#define KV_DEF_WRAP_XOR(NAME, KTY, VTY, CTY, XFN, XTY, MASK, CORE) \
void KV_FN(NAME)(KTY *keys, VTY *vals, long long n) { \
    if (n <= 1) return; \
    KV_FN(XFN)((XTY *)keys, n, (MASK)); \
    KV_FN(CORE##_sort_any)((CTY *)keys, vals, n); \
    KV_FN(XFN)((XTY *)keys, n, (MASK)); \
}
#define KV_DEF_WRAP_FLIP(NAME, KTY, VTY, CTY, PRE, POST, CORE) \
void KV_FN(NAME)(KTY *keys, VTY *vals, long long n) { \
    if (n <= 1) return; \
    KV_FN(PRE)(keys, n); \
    KV_FN(CORE##_sort_any)((CTY *)keys, vals, n); \
    KV_FN(POST)(keys, n); \
}

void KV_FN(kv_i32_u32)(int32_t *keys, uint32_t *vals, long long n) { KV_FN(kv32_sort_any)(keys, vals, n); }
KV_DEF_WRAP_XOR (kv_i32_u32_down, int32_t,  uint32_t, int32_t, kv_xor_u32, uint32_t, 0xFFFFFFFFu, kv32)
KV_DEF_WRAP_XOR (kv_u32_u32,      uint32_t, uint32_t, int32_t, kv_xor_u32, uint32_t, 0x80000000u, kv32)
KV_DEF_WRAP_XOR (kv_u32_u32_down, uint32_t, uint32_t, int32_t, kv_xor_u32, uint32_t, 0x7FFFFFFFu, kv32)
KV_DEF_WRAP_FLIP(kv_f32_u32,      float,    uint32_t, int32_t, kv_flip_f32,         kv_flip_f32,          kv32)
KV_DEF_WRAP_FLIP(kv_f32_u32_down, float,    uint32_t, int32_t, kv_flip_f32_down_in, kv_flip_f32_down_out, kv32)
void KV_FN(kv_i64_u64)(int64_t *keys, uint64_t *vals, long long n) { KV_FN(kv64_sort_any)(keys, vals, n); }
KV_DEF_WRAP_XOR (kv_i64_u64_down, int64_t,  uint64_t, int64_t, kv_xor_u64, uint64_t, 0xFFFFFFFFFFFFFFFFULL, kv64)
KV_DEF_WRAP_XOR (kv_u64_u64,      uint64_t, uint64_t, int64_t, kv_xor_u64, uint64_t, 0x8000000000000000ULL, kv64)
KV_DEF_WRAP_XOR (kv_u64_u64_down, uint64_t, uint64_t, int64_t, kv_xor_u64, uint64_t, 0x7FFFFFFFFFFFFFFFULL, kv64)
KV_DEF_WRAP_FLIP(kv_f32_u64,      float,    uint64_t, int32_t, kv_flip_f32,         kv_flip_f32,          kv3264)
KV_DEF_WRAP_FLIP(kv_f32_u64_down, float,    uint64_t, int32_t, kv_flip_f32_down_in, kv_flip_f32_down_out, kv3264)
KV_DEF_WRAP_FLIP(kv_f64_u64,      double,   uint64_t, int64_t, kv_flip_f64,         kv_flip_f64,          kv64)
KV_DEF_WRAP_FLIP(kv_f64_u64_down, double,   uint64_t, int64_t, kv_flip_f64_down_in, kv_flip_f64_down_out, kv64)
#endif /* !KV_PK32_ONLY */

/* Shared 4- and 8-vector sorting/merge network macros (used by pk32 and u64 streaming top-k). */

#if KV_BACKEND != 1
#define KV_NET_SORT4(MM2, p) do { \
    MM2(p,0,p,1); MM2(p,2,p,3); MM2(p,0,p,2); MM2(p,1,p,3); MM2(p,1,p,2); \
} while (0)
#define KV_NET_K4_STEP(MM2, VMIN2, a, b) do { \
    MM2(b,0,b,2); MM2(b,1,b,3); \
    MM2(a,0,b,2); MM2(a,1,b,1); VMIN2(a,2,b,3); VMIN2(a,3,b,0); \
    MM2(a,0,a,1); MM2(a,2,a,3); VMIN2(b,1,b,2); \
    MM2(a,1,a,2); VMIN2(a,3,b,1); \
    MM2(a,0,a,1); MM2(a,2,a,3); \
} while (0)
#define KV_NET_SORT8(MM2, p) do { \
    MM2(p,0,p,2); MM2(p,1,p,3); MM2(p,4,p,6); MM2(p,5,p,7); \
    MM2(p,0,p,4); MM2(p,1,p,5); MM2(p,2,p,6); MM2(p,3,p,7); \
    MM2(p,0,p,1); MM2(p,2,p,3); MM2(p,4,p,5); MM2(p,6,p,7); \
    MM2(p,2,p,4); MM2(p,3,p,5); MM2(p,1,p,4); MM2(p,3,p,6); \
    MM2(p,1,p,2); MM2(p,3,p,4); MM2(p,5,p,6); \
} while (0)
#define KV_NET_V8(MM2, p) do { \
    MM2(p,0,p,4); MM2(p,1,p,5); MM2(p,2,p,6); MM2(p,3,p,7); \
    MM2(p,0,p,2); MM2(p,1,p,3); MM2(p,4,p,6); MM2(p,5,p,7); \
    MM2(p,0,p,1); MM2(p,2,p,3); MM2(p,4,p,5); MM2(p,6,p,7); \
} while (0)
#define KV_NET_V8_DESC(MM2, p) do { \
    MM2(p,4,p,0); MM2(p,5,p,1); MM2(p,6,p,2); MM2(p,7,p,3); \
    MM2(p,2,p,0); MM2(p,3,p,1); MM2(p,6,p,4); MM2(p,7,p,5); \
    MM2(p,1,p,0); MM2(p,3,p,2); MM2(p,5,p,4); MM2(p,7,p,6); \
} while (0)
#define KV_NET_VMIN8_REV(VMIN2, a, b) do { \
    VMIN2(a,0,b,7); VMIN2(a,1,b,6); VMIN2(a,2,b,5); VMIN2(a,3,b,4); \
    VMIN2(a,4,b,3); VMIN2(a,5,b,2); VMIN2(a,6,b,1); VMIN2(a,7,b,0); \
} while (0)

#define PK64_MM2(p, i, q, j)   PK64_MM(p##i, q##j)
#define PK64_VMIN2(p, i, q, j) PK64_VMIN(p##i, q##j)
#define U64_MM2(p, i, q, j)    KV_FN(kv64_mm)(&p##k##i, &p##v##i, &q##k##j, &q##v##j)
#define U64_VMIN2(p, i, q, j)  KV_FN(kv64_vmin)(&p##k##i, &p##v##i, q##k##j, q##v##j)

#define PK64_LOAD4(k, v, off, fm, vx, r) \
    KV64_VEC r##0 = KV_FN(pack32_vload)((k),(v),(off)+0*KV64_L,(fm),(vx)), \
             r##1 = KV_FN(pack32_vload)((k),(v),(off)+1*KV64_L,(fm),(vx)), \
             r##2 = KV_FN(pack32_vload)((k),(v),(off)+2*KV64_L,(fm),(vx)), \
             r##3 = KV_FN(pack32_vload)((k),(v),(off)+3*KV64_L,(fm),(vx))
#define PK64_LOAD8(k, v, off, fm, vx, r) \
    PK64_LOAD4((k),(v),(off),(fm),(vx),r); \
    KV64_VEC r##4 = KV_FN(pack32_vload)((k),(v),(off)+4*KV64_L,(fm),(vx)), \
             r##5 = KV_FN(pack32_vload)((k),(v),(off)+5*KV64_L,(fm),(vx)), \
             r##6 = KV_FN(pack32_vload)((k),(v),(off)+6*KV64_L,(fm),(vx)), \
             r##7 = KV_FN(pack32_vload)((k),(v),(off)+7*KV64_L,(fm),(vx))
#define KV64_LD8(LD, VTY, p, r) \
    VTY r##0 = LD((p)+0*KV64_L), r##1 = LD((p)+1*KV64_L), r##2 = LD((p)+2*KV64_L), r##3 = LD((p)+3*KV64_L), \
        r##4 = LD((p)+4*KV64_L), r##5 = LD((p)+5*KV64_L), r##6 = LD((p)+6*KV64_L), r##7 = LD((p)+7*KV64_L)
#define KV64_ST8(ST, p, r) do { \
    ST((p)+0*KV64_L, r##0); ST((p)+1*KV64_L, r##1); ST((p)+2*KV64_L, r##2); ST((p)+3*KV64_L, r##3); \
    ST((p)+4*KV64_L, r##4); ST((p)+5*KV64_L, r##5); ST((p)+6*KV64_L, r##6); ST((p)+7*KV64_L, r##7); \
} while (0)
#endif

/* Fused zero-copy top-k KV & argtopk (32+32 packed: f32/i32/u32). */

KV_AINLINE int64_t KV_FN(pack32_scalar)(const uint32_t *keys, const uint32_t *vals,
                                        long long idx, uint32_t fmask, uint64_t xormask) {
    uint32_t ku = keys[idx];
    uint32_t m = ((0u - (ku >> 31)) ^ ttsort_optblocker_32) >> 1;
    ku ^= m & fmask;
    uint32_t vu = vals ? vals[idx] : (uint32_t)idx;
    return (int64_t)((((uint64_t)ku << 32) | (uint64_t)vu) ^ xormask);
}

TTSORT_NOINLINE static void KV_FN(unpack32_out)(const int64_t *src, long long k,
                                                uint32_t *ok, uint32_t *ov32, uint64_t *ov64,
                                                uint32_t fmask, uint64_t xormask) {
    if (ok && ov32) {
        for (long long i = 0; i < k; i++) {
            uint64_t p = (uint64_t)src[i] ^ xormask;
            uint32_t ku = (uint32_t)(p >> 32);
            uint32_t m = ((0u - (ku >> 31)) ^ ttsort_optblocker_32) >> 1;
            ok[i] = ku ^ (m & fmask);
            ov32[i] = (uint32_t)(p & 0xFFFFFFFFULL);
        }
    } else if (ov64) {
        for (long long i = 0; i < k; i++)
            ov64[i] = (uint64_t)(uint32_t)(((uint64_t)src[i] ^ xormask) & 0xFFFFFFFFULL);
    }
}

TTSORT_NOINLINE static void KV_FN(pk32_pack_range)(const uint32_t *keys, const uint32_t *vals,
                                                   long long off, long long len,
                                                   uint32_t fmask, uint64_t xormask, int64_t *dst) {
    long long i = 0;
#if KV_BACKEND != 1
    KV64_FMVEC vfm = KV64_FMSET1(fmask);
    KV64_VEC vx = KV64_SET1(xormask);
    for (; i + KV64_L <= len; i += KV64_L)
        KV64_ST(dst + i, KV_FN(pack32_vload)(keys, vals, off + i, vfm, vx));
#endif
    for (; i < len; i++) {
        uint32_t fm = fmask; KV_HIDE_COND(fm);
        dst[i] = KV_FN(pack32_scalar)(keys, vals, off + i, fm, xormask);
    }
}

TTSORT_NOINLINE static void KV_FN(pk32_finish)(int64_t *buf, long long cnt,
                                               const uint32_t *keys, const uint32_t *vals,
                                               long long off, long long n, long long k,
                                               uint32_t *ok, uint32_t *ov32, uint64_t *ov64,
                                               uint32_t fmask, uint64_t xormask) {
    if (off < n) {
        KV_FN(pk32_pack_range)(keys, vals, off, n - off, fmask, xormask, buf + cnt);
        cnt += n - off;
    }
    KV_SORT_INT64(buf, cnt);
    KV_FN(unpack32_out)(buf, k, ok, ov32, ov64, fmask, xormask);
}

#if KV_BACKEND != 1
TTSORT_NOINLINE static void KV_FN(pk64_v8_mem)(int64_t *p, int desc) {
    KV64_LD8(KV64_LD, KV64_VEC, p, v);
    if (!desc) KV_NET_V8(PK64_MM2, v);
    else       KV_NET_V8_DESC(PK64_MM2, v);
    KV64_ST8(KV64_ST, p, v);
}

TTSORT_NOINLINE static void KV_FN(pk64_pack8_sort)(const uint32_t *keys, const uint32_t *vals,
                                                   long long off, KV64_FMVEC vfm, KV64_VEC vx,
                                                   int64_t *dst) {
    PK64_LOAD8(keys, vals, off, vfm, vx, v);
    KV_NET_SORT8(PK64_MM2, v);
    KV64_ST8(KV64_ST, dst, v);
}

TTSORT_NOINLINE static void KV_FN(pk64_merge16)(int64_t *buf, int rev) {
    for (int j = 0; j < 8; j++) {
        int hi = rev ? (15 - j) : (8 + j);
        KV64_VEC a = KV64_LD(buf + j * KV64_L), b = KV64_LD(buf + hi * KV64_L);
        PK64_MM(a, b);
        KV64_ST(buf + j * KV64_L, a); KV64_ST(buf + hi * KV64_L, b);
    }
    KV_FN(pk64_v8_mem)(buf, 0);
    KV_FN(pk64_v8_mem)(buf + 8 * KV64_L, 0);
}

TTSORT_NOINLINE static void KV_FN(topk_pk32_k1)(const uint32_t *keys, const uint32_t *vals,
                                                long long n, uint32_t *ok, uint32_t *ov32,
                                                uint64_t *ov64, uint32_t fmask, uint64_t xormask) {
    TTSORT_ALIGN64 int64_t buf[2 * KV64_L];
    if (n <= KV64_L) {
        KV_FN(pk32_finish)(buf, 0, keys, vals, 0, n, 1, ok, ov32, ov64, fmask, xormask);
        ttsort_secure_zero(buf, (size_t)n * sizeof *buf);
        return;
    }
    KV64_FMVEC vfm = KV64_FMSET1(fmask);
    KV64_VEC vx = KV64_SET1(xormask);
    KV64_VEC a0 = KV_FN(pack32_vload)(keys, vals, 0, vfm, vx);
    long long i = KV64_L;
    if (i + 4 * KV64_L <= n) {
        KV64_VEC a1 = KV_FN(pack32_vload)(keys, vals, 1 * KV64_L, vfm, vx);
        KV64_VEC a2 = KV_FN(pack32_vload)(keys, vals, 2 * KV64_L, vfm, vx);
        KV64_VEC a3 = KV_FN(pack32_vload)(keys, vals, 3 * KV64_L, vfm, vx);
        i = 4 * KV64_L;
        for (; i + 4 * KV64_L <= n; i += 4 * KV64_L) {
            PK64_VMIN(a0, KV_FN(pack32_vload)(keys, vals, i + 0*KV64_L, vfm, vx));
            PK64_VMIN(a1, KV_FN(pack32_vload)(keys, vals, i + 1*KV64_L, vfm, vx));
            PK64_VMIN(a2, KV_FN(pack32_vload)(keys, vals, i + 2*KV64_L, vfm, vx));
            PK64_VMIN(a3, KV_FN(pack32_vload)(keys, vals, i + 3*KV64_L, vfm, vx));
        }
        PK64_VMIN(a0, a1); PK64_VMIN(a2, a3); PK64_VMIN(a0, a2);
    }
    for (; i + KV64_L <= n; i += KV64_L) PK64_VMIN(a0, KV_FN(pack32_vload)(keys, vals, i, vfm, vx));
    KV64_ST(buf, a0);
    KV_FN(pk32_finish)(buf, KV64_L, keys, vals, i, n, 1, ok, ov32, ov64, fmask, xormask);
    ttsort_secure_zero(buf, sizeof buf);
}

TTSORT_NOINLINE static void KV_FN(topk_pk32_k4)(const uint32_t *keys, const uint32_t *vals,
                                                long long n, long long k, uint32_t *ok,
                                                uint32_t *ov32, uint64_t *ov64,
                                                uint32_t fmask, uint64_t xormask) {
    TTSORT_ALIGN64 int64_t buf[8 * KV64_L];
    if (n <= 8 * KV64_L) {
        KV_FN(pk32_finish)(buf, 0, keys, vals, 0, n, k, ok, ov32, ov64, fmask, xormask);
        ttsort_secure_zero(buf, (size_t)n * sizeof *buf);
        return;
    }
    KV64_FMVEC vfm = KV64_FMSET1(fmask);
    KV64_VEC vx = KV64_SET1(xormask);
    PK64_LOAD4(keys, vals, 0, vfm, vx, a);
    KV_NET_SORT4(PK64_MM2, a);
    long long i = 4 * KV64_L;
    for (; i + 4 * KV64_L <= n; i += 4 * KV64_L) {
        PK64_LOAD4(keys, vals, i, vfm, vx, b);
        KV_NET_K4_STEP(PK64_MM2, PK64_VMIN2, a, b);
    }
    KV64_ST(buf + 0*KV64_L, a0); KV64_ST(buf + 1*KV64_L, a1);
    KV64_ST(buf + 2*KV64_L, a2); KV64_ST(buf + 3*KV64_L, a3);
    KV_FN(pk32_finish)(buf, 4 * KV64_L, keys, vals, i, n, k, ok, ov32, ov64, fmask, xormask);
    ttsort_secure_zero(buf, sizeof buf);
}

KV_AINLINE void KV_FN(pk64_vmin8_rev_mem)(int64_t *dst, const int64_t *blk) {
    for (int j = 0; j < 8; j++) {
        KV64_VEC a = KV64_LD(dst + j * KV64_L);
        PK64_VMIN(a, KV64_LD(blk + (7 - j) * KV64_L));
        KV64_ST(dst + j * KV64_L, a);
    }
}

TTSORT_NOINLINE static void KV_FN(topk_pk32_k8)(const uint32_t *keys, const uint32_t *vals,
                                                long long n, long long k, uint32_t *ok,
                                                uint32_t *ov32, uint64_t *ov64,
                                                uint32_t fmask, uint64_t xormask) {
    TTSORT_ALIGN64 int64_t buf[16 * KV64_L];
    if (n <= 16 * KV64_L) {
        KV_FN(pk32_finish)(buf, 0, keys, vals, 0, n, k, ok, ov32, ov64, fmask, xormask);
        ttsort_secure_zero(buf, (size_t)n * sizeof *buf);
        return;
    }
    KV64_FMVEC vfm = KV64_FMSET1(fmask);
    KV64_VEC vx = KV64_SET1(xormask);
    KV_FN(pk64_pack8_sort)(keys, vals, 0, vfm, vx, buf);
    long long i = 8 * KV64_L;
#if KV_BACKEND == 3
    KV64_LD8(KV64_LD, KV64_VEC, buf, a);
    for (; i + 8 * KV64_L <= n; i += 8 * KV64_L) {
        PK64_LOAD8(keys, vals, i, vfm, vx, b);
        KV_NET_SORT8(PK64_MM2, b);
        KV_NET_VMIN8_REV(PK64_VMIN2, a, b);
        KV_NET_V8(PK64_MM2, a);
    }
    KV64_ST8(KV64_ST, buf, a);
#else
    for (; i + 8 * KV64_L <= n; i += 8 * KV64_L) {
        int64_t *blk = buf + 8 * KV64_L;
        KV_FN(pk64_pack8_sort)(keys, vals, i, vfm, vx, blk);
        KV_FN(pk64_vmin8_rev_mem)(buf, blk);
        KV_FN(pk64_v8_mem)(buf, 0);
    }
#endif
    KV_FN(pk32_finish)(buf, 8 * KV64_L, keys, vals, i, n, k, ok, ov32, ov64, fmask, xormask);
    ttsort_secure_zero(buf, sizeof buf);
}

TTSORT_NOINLINE static void KV_FN(topk_pk32_k16)(const uint32_t *keys, const uint32_t *vals,
                                                 long long n, long long k, uint32_t *ok,
                                                 uint32_t *ov32, uint64_t *ov64,
                                                 uint32_t fmask, uint64_t xormask) {
    TTSORT_ALIGN64 int64_t buf[24 * KV64_L];
    if (n <= 24 * KV64_L) {
        KV_FN(pk32_finish)(buf, 0, keys, vals, 0, n, k, ok, ov32, ov64, fmask, xormask);
        ttsort_secure_zero(buf, (size_t)n * sizeof *buf);
        return;
    }
    KV64_FMVEC vfm = KV64_FMSET1(fmask);
    KV64_VEC vx = KV64_SET1(xormask);
    KV_FN(pk64_pack8_sort)(keys, vals, 0, vfm, vx, buf);
    KV_FN(pk64_pack8_sort)(keys, vals, 8 * KV64_L, vfm, vx, buf + 8 * KV64_L);
    KV_FN(pk64_merge16)(buf, 1);
    long long i = 16 * KV64_L;
    for (; i + 8 * KV64_L <= n; i += 8 * KV64_L) {
        int64_t *blk = buf + 16 * KV64_L;
        KV_FN(pk64_pack8_sort)(keys, vals, i, vfm, vx, blk);
        KV_FN(pk64_vmin8_rev_mem)(buf + 8 * KV64_L, blk);
        KV_FN(pk64_v8_mem)(buf + 8 * KV64_L, 1);
        KV_FN(pk64_merge16)(buf, 0);
    }
    KV_FN(pk32_finish)(buf, 16 * KV64_L, keys, vals, i, n, k, ok, ov32, ov64, fmask, xormask);
    ttsort_secure_zero(buf, sizeof buf);
}
#endif

TTSORT_NOINLINE static void KV_FN(argtopk_inplace_pk32)(const uint32_t *keys, long long n, long long k,
                                                        uint64_t *out_idx, uint32_t fmask,
                                                        uint64_t xormask) {
    uint64_t prev = 0ULL;
    for (long long j = 0; j < k; j++) {
        uint64_t best = 0xFFFFFFFFFFFFFFFFULL, has = 0ULL;
        for (long long i = 0; i < n; i++) {
            uint64_t cur = (uint64_t)KV_FN(pack32_scalar)(keys, NULL, i, fmask, xormask) ^ 0x8000000000000000ULL;
            uint64_t gt_prev = (j == 0) ? 1ULL : ttsort_ct_lt_u64(prev, cur);
            uint64_t lt_best = (1ULL ^ has) | ttsort_ct_lt_u64(cur, best);
            uint64_t take = gt_prev & lt_best;
            uint64_t m = (0ULL - take) ^ ttsort_optblocker_64;
            best ^= (best ^ cur) & m;
            has |= take;
        }
        prev = best;
        out_idx[j] = (uint64_t)(uint32_t)(((best ^ 0x8000000000000000ULL) ^ xormask) & 0xFFFFFFFFULL);
    }
}

TTSORT_NOINLINE static void KV_FN(topk_pk32_general)(const uint32_t *keys, const uint32_t *vals,
                                                     long long n, long long k, uint32_t *ok,
                                                     uint32_t *ov32, uint64_t *ov64,
                                                     uint32_t fmask, uint64_t xormask,
                                                     void *scratch, size_t scratch_bytes) {
    uint64_t bu = 0ULL;
    long long B = KV_FN(kv_pow2_block)(k, &bu);
    TTSORT_ALIGN64 int64_t stack_buf[KV_PK32_STACK];
    size_t need = B ? ttsort_checked_mul_size(bu << 1, (uint64_t)sizeof(int64_t)) : 0u;
    int heap_owned = 0;
    int64_t *buf = (int64_t *)KV_FN(kv_acquire_buf)(scratch, scratch_bytes, stack_buf, sizeof stack_buf,
                                                    need, 2 * B, sizeof(int64_t), &heap_owned);
    if (!buf) {
        if (!ok) { KV_FN(argtopk_inplace_pk32)(keys, n, k, ov64, fmask, xormask); return; }
        for (long long i = 0; i < n; i++) {
            int64_t cur = KV_FN(pack32_scalar)(keys, vals, i, fmask, xormask);
            long long lim = (i < k) ? i : k;
            for (long long j = 0; j < lim; j++) {
                int64_t oj = KV_FN(pack32_scalar)(ok, ov32, j, fmask, xormask);
                ttsort_ct_minmax64(&oj, &cur);
                KV_FN(unpack32_out)(&oj, 1, &ok[j], &ov32[j], NULL, fmask, xormask);
            }
            if (i < k) KV_FN(unpack32_out)(&cur, 1, &ok[i], &ov32[i], NULL, fmask, xormask);
        }
        return;
    }
    if (n <= 2 * B) {
        KV_FN(pk32_finish)(buf, 0, keys, vals, 0, n, k, ok, ov32, ov64, fmask, xormask);
        if (heap_owned) ttsort_free_zero(buf, need);
        else ttsort_secure_zero(buf, (size_t)n * sizeof(int64_t));
        return;
    }
    int64_t *acc = buf, *blk = buf + B;
    KV_FN(pk32_pack_range)(keys, vals, 0, B, fmask, xormask, acc);
    KV_SORT_INT64(acc, B);
    long long pos = B;
    for (; pos + B <= n; pos += B) {
        KV_FN(pk32_pack_range)(keys, vals, pos, B, fmask, xormask, blk);
        KV_SORT_INT64(blk, B);
        for (long long j = 0; j < B; j++) { KV_HIDE_COND(j); ttsort_ct_minmax64(&acc[j], &blk[B - 1 - j]); }
        KV_SORT_INT64(acc, B);
    }
    KV_FN(pk32_finish)(acc, B, keys, vals, pos, n, k, ok, ov32, ov64, fmask, xormask);
    if (heap_owned) ttsort_free_zero(buf, need);
    else ttsort_secure_zero(buf, need);
}

static void KV_FN(topk_pk32_dispatch)(const uint32_t *keys, const uint32_t *vals,
                                      long long n, long long k, uint32_t *ok,
                                      uint32_t *ov32, uint64_t *ov64,
                                      uint32_t fmask, uint64_t xormask,
                                      void *scratch, size_t scratch_bytes) {
    if (n <= 0 || k <= 0) return;
    if (k > n) k = n;
#if KV_BACKEND != 1
    if (k == 1)  { KV_FN(topk_pk32_k1)(keys, vals, n, ok, ov32, ov64, fmask, xormask); return; }
    if (k <= 4)  { KV_FN(topk_pk32_k4)(keys, vals, n, k, ok, ov32, ov64, fmask, xormask); return; }
    if (k <= 8)  { KV_FN(topk_pk32_k8)(keys, vals, n, k, ok, ov32, ov64, fmask, xormask); return; }
    if (k <= 16) { KV_FN(topk_pk32_k16)(keys, vals, n, k, ok, ov32, ov64, fmask, xormask); return; }
#endif
    KV_FN(topk_pk32_general)(keys, vals, n, k, ok, ov32, ov64, fmask, xormask, scratch, scratch_bytes);
}

#ifndef KV_PK32_ONLY
/* Paired-register streaming top-k KV & argtopk (u64/i64/f64/f32/i32/u32 with u64 vals/idx). */

#define KV_KM_RAW64 0
#define KV_KM_F32   1
#define KV_KM_F64   2
#define KV_KM_I32   3
#define KV_KM_U32   4

KV_AINLINE int64_t KV_FN(u64_load_scalar)(const void *keys, long long idx,
                                          int key_mode, uint64_t xormask) {
    uint64_t u;
    if (key_mode == KV_KM_F32) {
        float f;
        memcpy(&f, ((const float *)keys) + idx, sizeof f);
        u = (uint64_t)ttsort_f32_to_ord_u32(f);
    } else if (key_mode == KV_KM_F64) {
        uint64_t raw;
        memcpy(&raw, ((const double *)keys) + idx, sizeof raw);
        u = ttsort_flip_f64_u64(raw);
    } else if (key_mode == KV_KM_I32) {
        u = (uint64_t)(int64_t)((const int32_t *)keys)[idx];
    } else if (key_mode == KV_KM_U32) {
        u = (uint64_t)((const uint32_t *)keys)[idx];
    } else {
        u = ((const uint64_t *)keys)[idx];
    }
    return (int64_t)(u ^ xormask);
}

KV_AINLINE void KV_FN(u64_store_scalar)(void *ok, long long idx, int64_t key,
                                        int key_mode, uint64_t xormask) {
    uint64_t raw = (uint64_t)key ^ xormask;
    if (key_mode == KV_KM_F32) {
        ((float *)ok)[idx] = ttsort_ord_u32_to_f32((uint32_t)raw);
    } else if (key_mode == KV_KM_F64) {
        uint64_t u = ttsort_flip_f64_u64(raw);
        double d;
        memcpy(&d, &u, sizeof d);
        ((double *)ok)[idx] = d;
    } else {
        ((uint64_t *)ok)[idx] = raw;
    }
}

TTSORT_NOINLINE static void KV_FN(u64_store_out)(const int64_t *bk, const uint64_t *bv,
                                                 long long k, void *ok, uint64_t *ov,
                                                 int key_mode, uint64_t xormask) {
    if (ok) {
        for (long long j = 0; j < k; j++) {
            int km = key_mode; KV_HIDE_COND(km);
            KV_FN(u64_store_scalar)(ok, j, bk[j], km, xormask);
            ov[j] = bv[j];
        }
    } else {
        for (long long j = 0; j < k; j++) ov[j] = bv[j];
    }
}

#if KV_BACKEND != 1
KV_AINLINE KV64_VEC KV_FN(u64_vload_key)(const void *keys, long long off,
                                         int key_mode, KV64_VEC vx) {
    if (key_mode == KV_KM_F32) return KV_FN(f32_vload_u64)((const float *)keys + off, vx);
    if (key_mode == KV_KM_F64) return KV_FN(f64_vload_u64)((const double *)keys + off, vx);
    if (key_mode == KV_KM_I32) return KV_FN(i32_vload_u64)((const int32_t *)keys + off, vx);
    if (key_mode == KV_KM_U32) return KV_FN(u32_vload_u64)((const uint32_t *)keys + off, vx);
    return KV64_XOR(KV64_LD((const uint64_t *)keys + off), vx);
}

#define U64_LOAD4_KV(keys, vals, off, km, vx, p) \
    KV64_VEC  p##k0 = KV_FN(u64_vload_key)((keys),(off)+0*KV64_L,(km),(vx)), \
              p##k1 = KV_FN(u64_vload_key)((keys),(off)+1*KV64_L,(km),(vx)), \
              p##k2 = KV_FN(u64_vload_key)((keys),(off)+2*KV64_L,(km),(vx)), \
              p##k3 = KV_FN(u64_vload_key)((keys),(off)+3*KV64_L,(km),(vx)); \
    KV64_VVEC p##v0 = KV_FN(u64_vload_val)((vals),(off)+0*KV64_L), \
              p##v1 = KV_FN(u64_vload_val)((vals),(off)+1*KV64_L), \
              p##v2 = KV_FN(u64_vload_val)((vals),(off)+2*KV64_L), \
              p##v3 = KV_FN(u64_vload_val)((vals),(off)+3*KV64_L)
#define U64_LOAD8_KV(keys, vals, off, km, vx, p) \
    U64_LOAD4_KV((keys),(vals),(off),(km),(vx),p); \
    KV64_VEC  p##k4 = KV_FN(u64_vload_key)((keys),(off)+4*KV64_L,(km),(vx)), \
              p##k5 = KV_FN(u64_vload_key)((keys),(off)+5*KV64_L,(km),(vx)), \
              p##k6 = KV_FN(u64_vload_key)((keys),(off)+6*KV64_L,(km),(vx)), \
              p##k7 = KV_FN(u64_vload_key)((keys),(off)+7*KV64_L,(km),(vx)); \
    KV64_VVEC p##v4 = KV_FN(u64_vload_val)((vals),(off)+4*KV64_L), \
              p##v5 = KV_FN(u64_vload_val)((vals),(off)+5*KV64_L), \
              p##v6 = KV_FN(u64_vload_val)((vals),(off)+6*KV64_L), \
              p##v7 = KV_FN(u64_vload_val)((vals),(off)+7*KV64_L)
#define U64_LD8_KV(pk, pv, p) \
    KV64_LD8(KV64_LD, KV64_VEC, (pk), p##k); KV64_LD8(KV64_VLD, KV64_VVEC, (pv), p##v)
#define U64_ST8_KV(pk, pv, p) do { \
    KV64_ST8(KV64_ST, (pk), p##k); KV64_ST8(KV64_VST, (pv), p##v); \
} while (0)
#endif

TTSORT_NOINLINE static void KV_FN(u64_load_range)(const void *keys, const uint64_t *vals,
                                                  long long off, long long len,
                                                  int key_mode, uint64_t xormask,
                                                  int64_t *dk, uint64_t *dv) {
    long long i = 0;
#if KV_BACKEND != 1
    KV64_VEC vx = KV64_SET1(xormask);
    for (; i + KV64_L <= len; i += KV64_L) {
        int km = key_mode; KV_HIDE_COND(km);
        KV64_ST(dk + i, KV_FN(u64_vload_key)(keys, off + i, km, vx));
        KV64_VST(dv + i, KV_FN(u64_vload_val)(vals, off + i));
    }
#endif
    for (; i < len; i++) {
        int km = key_mode; KV_HIDE_COND(km);
        dk[i] = KV_FN(u64_load_scalar)(keys, off + i, km, xormask);
        dv[i] = vals ? vals[off + i] : (uint64_t)(off + i);
    }
}

TTSORT_NOINLINE static void KV_FN(u64_finish)(int64_t *bk, uint64_t *bv, long long cnt,
                                              const void *keys, const uint64_t *vals,
                                              long long off, long long n, long long k,
                                              void *ok, uint64_t *ov,
                                              int key_mode, uint64_t xormask) {
    if (off < n) {
        KV_FN(u64_load_range)(keys, vals, off, n - off, key_mode, xormask, bk + cnt, bv + cnt);
        cnt += n - off;
    }
    KV_FN(kv_i64_u64)(bk, bv, cnt);
    KV_FN(u64_store_out)(bk, bv, k, ok, ov, key_mode, xormask);
}

#if KV_BACKEND != 1
#if KV_BACKEND != 3 || TTSORT_MAX_STACK_BYTES >= 2048
TTSORT_NOINLINE static void KV_FN(u64_load8_sort)(const void *keys, const uint64_t *vals,
                                                  long long off, int key_mode, KV64_VEC vx,
                                                  int64_t *dk, uint64_t *dv) {
    U64_LOAD8_KV(keys, vals, off, key_mode, vx, b);
    KV_NET_SORT8(U64_MM2, b);
    U64_ST8_KV(dk, dv, b);
}
#endif

#if KV_BACKEND != 3 || TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void KV_FN(u64_v8_mem)(int64_t *pk, uint64_t *pv, int desc) {
    U64_LD8_KV(pk, pv, b);
    if (!desc) KV_NET_V8(U64_MM2, b);
    else       KV_NET_V8_DESC(U64_MM2, b);
    U64_ST8_KV(pk, pv, b);
}
#endif

TTSORT_NOINLINE static void KV_FN(topk_u64_k1)(const void *keys, const uint64_t *vals,
                                               long long n, void *ok, uint64_t *ov,
                                               int key_mode, uint64_t xormask) {
    TTSORT_ALIGN64 int64_t bk[2 * KV64_L];
    TTSORT_ALIGN64 uint64_t bv[2 * KV64_L];
    if (n <= KV64_L) {
        KV_FN(u64_finish)(bk, bv, 0, keys, vals, 0, n, 1, ok, ov, key_mode, xormask);
        ttsort_secure_zero(bk, (size_t)n * sizeof *bk);
        ttsort_secure_zero(bv, (size_t)n * sizeof *bv);
        return;
    }
    KV64_VEC vx = KV64_SET1(xormask);
    KV64_VEC ak0 = KV_FN(u64_vload_key)(keys, 0, key_mode, vx);
    KV64_VVEC av0 = KV_FN(u64_vload_val)(vals, 0);
    long long i = KV64_L;
    if (i + 4 * KV64_L <= n) {
        KV64_VEC ak1 = KV_FN(u64_vload_key)(keys, 1*KV64_L, key_mode, vx),
                 ak2 = KV_FN(u64_vload_key)(keys, 2*KV64_L, key_mode, vx),
                 ak3 = KV_FN(u64_vload_key)(keys, 3*KV64_L, key_mode, vx);
        KV64_VVEC av1 = KV_FN(u64_vload_val)(vals, 1*KV64_L),
                  av2 = KV_FN(u64_vload_val)(vals, 2*KV64_L),
                  av3 = KV_FN(u64_vload_val)(vals, 3*KV64_L);
        i = 4 * KV64_L;
        for (; i + 4 * KV64_L <= n; i += 4 * KV64_L) {
            int km = key_mode; KV_HIDE_COND(km);
            KV_FN(kv64_vmin)(&ak0, &av0, KV_FN(u64_vload_key)(keys, i + 0 * KV64_L, km, vx), KV_FN(u64_vload_val)(vals, i + 0 * KV64_L));
            KV_FN(kv64_vmin)(&ak1, &av1, KV_FN(u64_vload_key)(keys, i + 1 * KV64_L, km, vx), KV_FN(u64_vload_val)(vals, i + 1 * KV64_L));
            KV_FN(kv64_vmin)(&ak2, &av2, KV_FN(u64_vload_key)(keys, i + 2 * KV64_L, km, vx), KV_FN(u64_vload_val)(vals, i + 2 * KV64_L));
            KV_FN(kv64_vmin)(&ak3, &av3, KV_FN(u64_vload_key)(keys, i + 3 * KV64_L, km, vx), KV_FN(u64_vload_val)(vals, i + 3 * KV64_L));
        }
        KV_FN(kv64_vmin)(&ak0, &av0, ak1, av1); KV_FN(kv64_vmin)(&ak2, &av2, ak3, av3);
        KV_FN(kv64_vmin)(&ak0, &av0, ak2, av2);
    }
    for (; i + KV64_L <= n; i += KV64_L) {
        int km = key_mode; KV_HIDE_COND(km);
        KV_FN(kv64_vmin)(&ak0, &av0, KV_FN(u64_vload_key)(keys, i, km, vx), KV_FN(u64_vload_val)(vals, i));
    }
    KV64_ST(bk, ak0); KV64_VST(bv, av0);
    KV_FN(u64_finish)(bk, bv, KV64_L, keys, vals, i, n, 1, ok, ov, key_mode, xormask);
    ttsort_secure_zero(bk, sizeof bk);
    ttsort_secure_zero(bv, sizeof bv);
}

TTSORT_NOINLINE static void KV_FN(topk_u64_k4)(const void *keys, const uint64_t *vals,
                                               long long n, long long k, void *ok, uint64_t *ov,
                                               int key_mode, uint64_t xormask) {
    TTSORT_ALIGN64 int64_t bk[8 * KV64_L];
    TTSORT_ALIGN64 uint64_t bv[8 * KV64_L];
    if (n <= 8 * KV64_L) {
        KV_FN(u64_finish)(bk, bv, 0, keys, vals, 0, n, k, ok, ov, key_mode, xormask);
        ttsort_secure_zero(bk, (size_t)n * sizeof *bk);
        ttsort_secure_zero(bv, (size_t)n * sizeof *bv);
        return;
    }
    KV64_VEC vx = KV64_SET1(xormask);
    U64_LOAD4_KV(keys, vals, 0, key_mode, vx, a);
    KV_NET_SORT4(U64_MM2, a);
    long long i = 4 * KV64_L;
    for (; i + 4 * KV64_L <= n; i += 4 * KV64_L) {
        int km = key_mode; KV_HIDE_COND(km);
        U64_LOAD4_KV(keys, vals, i, km, vx, b);
        KV_NET_K4_STEP(U64_MM2, U64_VMIN2, a, b);
    }
    KV64_ST(bk+0*KV64_L, ak0); KV64_ST(bk+1*KV64_L, ak1); KV64_ST(bk+2*KV64_L, ak2); KV64_ST(bk+3*KV64_L, ak3);
    KV64_VST(bv+0*KV64_L, av0); KV64_VST(bv+1*KV64_L, av1); KV64_VST(bv+2*KV64_L, av2); KV64_VST(bv+3*KV64_L, av3);
    KV_FN(u64_finish)(bk, bv, 4 * KV64_L, keys, vals, i, n, k, ok, ov, key_mode, xormask);
    ttsort_secure_zero(bk, sizeof bk);
    ttsort_secure_zero(bv, sizeof bv);
}

KV_AINLINE void KV_FN(u64_vmin8_rev_mem)(int64_t *dk, uint64_t *dv,
                                         const int64_t *ek, const uint64_t *ev) {
    for (int j = 0; j < 8; j++) {
        KV64_VEC ak = KV64_LD(dk + j * KV64_L);
        KV64_VVEC av = KV64_VLD(dv + j * KV64_L);
        KV_FN(kv64_vmin)(&ak, &av, KV64_LD(ek + (7 - j) * KV64_L), KV64_VLD(ev + (7 - j) * KV64_L));
        KV64_ST(dk + j * KV64_L, ak); KV64_VST(dv + j * KV64_L, av);
    }
}

#if KV_BACKEND != 3 || TTSORT_MAX_STACK_BYTES >= 2048
TTSORT_NOINLINE static void KV_FN(topk_u64_k8)(const void *keys, const uint64_t *vals,
                                               long long n, long long k, void *ok, uint64_t *ov,
                                               int key_mode, uint64_t xormask) {
    TTSORT_ALIGN64 int64_t bk[16 * KV64_L];
    TTSORT_ALIGN64 uint64_t bv[16 * KV64_L];
    if (n <= 16 * KV64_L) {
        KV_FN(u64_finish)(bk, bv, 0, keys, vals, 0, n, k, ok, ov, key_mode, xormask);
        ttsort_secure_zero(bk, (size_t)n * sizeof *bk);
        ttsort_secure_zero(bv, (size_t)n * sizeof *bv);
        return;
    }
    KV64_VEC vx = KV64_SET1(xormask);
    KV_FN(u64_load8_sort)(keys, vals, 0, key_mode, vx, bk, bv);
    long long i = 8 * KV64_L;
#if KV_BACKEND == 3
    U64_LD8_KV(bk, bv, a);
    for (; i + 8 * KV64_L <= n; i += 8 * KV64_L) {
        int km = key_mode; KV_HIDE_COND(km);
        U64_LOAD8_KV(keys, vals, i, km, vx, c);
        KV_NET_SORT8(U64_MM2, c);
        KV_NET_VMIN8_REV(U64_VMIN2, a, c);
        KV_NET_V8(U64_MM2, a);
    }
    U64_ST8_KV(bk, bv, a);
#else
    for (; i + 8 * KV64_L <= n; i += 8 * KV64_L) {
        int64_t *ek = bk + 8 * KV64_L;
        uint64_t *ev = bv + 8 * KV64_L;
        KV_FN(u64_load8_sort)(keys, vals, i, key_mode, vx, ek, ev);
        KV_FN(u64_vmin8_rev_mem)(bk, bv, ek, ev);
        KV_FN(u64_v8_mem)(bk, bv, 0);
    }
#endif
    KV_FN(u64_finish)(bk, bv, 8 * KV64_L, keys, vals, i, n, k, ok, ov, key_mode, xormask);
    ttsort_secure_zero(bk, sizeof bk);
    ttsort_secure_zero(bv, sizeof bv);
}
#endif

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void KV_FN(u64_merge16)(int64_t *bk, uint64_t *bv, int rev) {
    for (int j = 0; j < 8; j++) {
        int hi = rev ? (15 - j) : (8 + j);
        KV64_VEC ak = KV64_LD(bk + j * KV64_L), ck = KV64_LD(bk + hi * KV64_L);
        KV64_VVEC av = KV64_VLD(bv + j * KV64_L), cv = KV64_VLD(bv + hi * KV64_L);
        KV_FN(kv64_mm)(&ak, &av, &ck, &cv);
        KV64_ST(bk + j * KV64_L, ak); KV64_ST(bk + hi * KV64_L, ck);
        KV64_VST(bv + j * KV64_L, av); KV64_VST(bv + hi * KV64_L, cv);
    }
    KV_FN(u64_v8_mem)(bk, bv, 0);
    KV_FN(u64_v8_mem)(bk + 8 * KV64_L, bv + 8 * KV64_L, 0);
}

TTSORT_NOINLINE static void KV_FN(topk_u64_k16)(const void *keys, const uint64_t *vals,
                                                long long n, long long k, void *ok, uint64_t *ov,
                                                int key_mode, uint64_t xormask) {
    TTSORT_ALIGN64 int64_t bk[24 * KV64_L];
    TTSORT_ALIGN64 uint64_t bv[24 * KV64_L];
    if (n <= 24 * KV64_L) {
        KV_FN(u64_finish)(bk, bv, 0, keys, vals, 0, n, k, ok, ov, key_mode, xormask);
        ttsort_secure_zero(bk, (size_t)n * sizeof *bk);
        ttsort_secure_zero(bv, (size_t)n * sizeof *bv);
        return;
    }
    KV64_VEC vx = KV64_SET1(xormask);
    KV_FN(u64_load8_sort)(keys, vals, 0, key_mode, vx, bk, bv);
    KV_FN(u64_load8_sort)(keys, vals, 8 * KV64_L, key_mode, vx, bk + 8 * KV64_L, bv + 8 * KV64_L);
    KV_FN(u64_merge16)(bk, bv, 1);
    long long i = 16 * KV64_L;
    for (; i + 8 * KV64_L <= n; i += 8 * KV64_L) {
        int64_t *ek = bk + 16 * KV64_L;
        uint64_t *ev = bv + 16 * KV64_L;
        KV_FN(u64_load8_sort)(keys, vals, i, key_mode, vx, ek, ev);
        KV_FN(u64_vmin8_rev_mem)(bk + 8 * KV64_L, bv + 8 * KV64_L, ek, ev);
        KV_FN(u64_v8_mem)(bk + 8 * KV64_L, bv + 8 * KV64_L, 1);
        KV_FN(u64_merge16)(bk, bv, 0);
    }
    KV_FN(u64_finish)(bk, bv, 16 * KV64_L, keys, vals, i, n, k, ok, ov, key_mode, xormask);
    ttsort_secure_zero(bk, sizeof bk);
    ttsort_secure_zero(bv, sizeof bv);
}
#endif
#endif

TTSORT_NOINLINE static void KV_FN(argtopk_inplace_u64)(const void *keys, long long n, long long k,
                                                       uint64_t *out_idx, int key_mode,
                                                       uint64_t xormask) {
    uint64_t prev_k = 0ULL, prev_i = 0ULL;
    for (long long j = 0; j < k; j++) {
        uint64_t best_k = 0xFFFFFFFFFFFFFFFFULL, best_i = 0xFFFFFFFFFFFFFFFFULL, has = 0ULL;
        for (long long i = 0; i < n; i++) {
            int km = key_mode; KV_HIDE_COND(km);
            uint64_t ck = (uint64_t)KV_FN(u64_load_scalar)(keys, i, km, xormask) ^ 0x8000000000000000ULL;
            uint64_t ci = (uint64_t)i, gt_prev = 1ULL;
            if (j > 0) {
                uint64_t pk_lt = ttsort_ct_lt_u64(prev_k, ck);
                uint64_t pk_eq = 1ULL ^ pk_lt ^ ttsort_ct_lt_u64(ck, prev_k);
                gt_prev = pk_lt | (pk_eq & ttsort_ct_lt_u64(prev_i, ci));
            }
            uint64_t bk_lt = ttsort_ct_lt_u64(ck, best_k);
            uint64_t bk_eq = 1ULL ^ bk_lt ^ ttsort_ct_lt_u64(best_k, ck);
            uint64_t lt_best = (1ULL ^ has) | bk_lt | (bk_eq & ttsort_ct_lt_u64(ci, best_i));
            uint64_t take = gt_prev & lt_best;
            uint64_t m = (0ULL - take) ^ ttsort_optblocker_64;
            best_k ^= (best_k ^ ck) & m;
            best_i ^= (best_i ^ ci) & m;
            has |= take;
        }
        prev_k = best_k; prev_i = best_i;
        out_idx[j] = best_i;
    }
}

TTSORT_NOINLINE static void KV_FN(topk_u64_general)(const void *keys, const uint64_t *vals,
                                                    long long n, long long k, void *ok, uint64_t *ov,
                                                    int key_mode, uint64_t xormask,
                                                    void *scratch, size_t scratch_bytes) {
    uint64_t bu = 0ULL;
    long long B = KV_FN(kv_pow2_block)(k, &bu);
    TTSORT_ALIGN64 int64_t stack_buf[2 * KV_U64_STACK];
    size_t elem_sz = sizeof(int64_t) + sizeof(uint64_t);
    size_t need = B ? ttsort_checked_mul_size(bu << 1, (uint64_t)elem_sz) : 0u;
    int heap_owned = 0;
    int64_t *bk = (int64_t *)KV_FN(kv_acquire_buf)(scratch, scratch_bytes, stack_buf, sizeof stack_buf,
                                                   need, 2 * B, elem_sz, &heap_owned);
    if (!bk) {
        if (!ok) { KV_FN(argtopk_inplace_u64)(keys, n, k, ov, key_mode, xormask); return; }
        for (long long i = 0; i < n; i++) {
            int km = key_mode; KV_HIDE_COND(km);
            int64_t ck = KV_FN(u64_load_scalar)(keys, i, km, xormask);
            uint64_t cv = vals ? vals[i] : (uint64_t)i;
            long long lim = (i < k) ? i : k;
            for (long long j = 0; j < lim; j++) {
                int kmj = key_mode; KV_HIDE_COND(kmj);
                int64_t okj = KV_FN(u64_load_scalar)(ok, j, kmj, xormask);
                ttsort_ct_minmax_kv64(&okj, &ov[j], &ck, &cv);
                KV_FN(u64_store_scalar)(ok, j, okj, kmj, xormask);
            }
            if (i < k) { KV_FN(u64_store_scalar)(ok, i, ck, km, xormask); ov[i] = cv; }
        }
        return;
    }
    uint64_t *bv = (uint64_t *)(bk + 2 * B);
    if (n <= 2 * B) {
        KV_FN(u64_finish)(bk, bv, 0, keys, vals, 0, n, k, ok, ov, key_mode, xormask);
        if (heap_owned) ttsort_free_zero(bk, need);
        else { ttsort_secure_zero(bk, (size_t)n * sizeof(int64_t)); ttsort_secure_zero(bv, (size_t)n * sizeof(uint64_t)); }
        return;
    }
    int64_t *ak = bk, *ck = bk + B;
    uint64_t *av = bv, *cv = bv + B;
    KV_FN(u64_load_range)(keys, vals, 0, B, key_mode, xormask, ak, av);
    KV_FN(kv64_sort_pow2)(ak, av, B, 0);
    long long pos = B;
    for (; pos + B <= n; pos += B) {
        KV_FN(u64_load_range)(keys, vals, pos, B, key_mode, xormask, ck, cv);
        KV_FN(kv64_sort_pow2)(ck, cv, B, 1);
#if KV_BACKEND != 1
        for (long long j = 0; j < B; j += KV64_L) {
            KV64_VEC k0 = KV64_LD(ak + j); KV64_VVEC v0 = KV64_VLD(av + j);
            KV_FN(kv64_vmin)(&k0, &v0, KV64_LD(ck + j), KV64_VLD(cv + j));
            KV64_ST(ak + j, k0); KV64_VST(av + j, v0);
        }
#else
        for (long long j = 0; j < B; j++) ttsort_ct_minmax_kv64(&ak[j], &av[j], &ck[j], &cv[j]);
#endif
        KV_FN(kv64_v_pow2)(ak, av, B, 0);
    }
    KV_FN(u64_finish)(ak, av, B, keys, vals, pos, n, k, ok, ov, key_mode, xormask);
    if (heap_owned) ttsort_free_zero(bk, need);
    else ttsort_secure_zero(bk, need);
}

static void KV_FN(topk_u64_dispatch)(const void *keys, const uint64_t *vals,
                                     long long n, long long k, void *ok, uint64_t *ov,
                                     int key_mode, uint64_t xormask,
                                     void *scratch, size_t scratch_bytes) {
    if (n <= 0 || k <= 0) return;
    if (k > n) k = n;
#if KV_BACKEND != 1
    if (k == 1)  { KV_FN(topk_u64_k1)(keys, vals, n, ok, ov, key_mode, xormask); return; }
    if (k <= 4)  { KV_FN(topk_u64_k4)(keys, vals, n, k, ok, ov, key_mode, xormask); return; }
#if KV_BACKEND != 3 || TTSORT_MAX_STACK_BYTES >= 2048
    if (k <= 8)  { KV_FN(topk_u64_k8)(keys, vals, n, k, ok, ov, key_mode, xormask); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (k <= 16) { KV_FN(topk_u64_k16)(keys, vals, n, k, ok, ov, key_mode, xormask); return; }
#endif
#endif
    KV_FN(topk_u64_general)(keys, vals, n, k, ok, ov, key_mode, xormask, scratch, scratch_bytes);
}
#endif /* !KV_PK32_ONLY */

/* Public topk_kv and argtopk wrappers. */

#define KV_DEF_TOPK_PK32(NAME, KTY, FMASK) \
void KV_FN(NAME)(const KTY *keys, const uint32_t *vals, long long n, long long k, \
                 KTY *out_keys, uint32_t *out_vals, int largest, \
                 void *scratch, size_t scratch_bytes) { \
    KV_FN(topk_pk32_dispatch)((const uint32_t *)keys, vals, n, k, \
                              (uint32_t *)out_keys, out_vals, NULL, (FMASK), \
                              largest ? 0xFFFFFFFFFFFFFFFFULL : 0ULL, scratch, scratch_bytes); \
}
#ifndef KV_PK32_ONLY
#define KV_DEF_TOPK_U64(NAME, KTY, KM, XOR_LG, XOR_SM) \
void KV_FN(NAME)(const KTY *keys, const uint64_t *vals, long long n, long long k, \
                 KTY *out_keys, uint64_t *out_vals, int largest, \
                 void *scratch, size_t scratch_bytes) { \
    KV_FN(topk_u64_dispatch)(keys, vals, n, k, out_keys, out_vals, (KM), \
                             largest ? (XOR_LG) : (XOR_SM), scratch, scratch_bytes); \
}
#define KV_DEF_ARGTOPK32(NAME, KTY, FMASK, PK_LG, PK_SM, U64_KM) \
void KV_FN(NAME)(const KTY *keys, long long n, long long k, uint64_t *out_idx, \
                 int largest, void *scratch, size_t scratch_bytes) { \
    if ((uint64_t)n <= 0x100000000ULL) { \
        KV_FN(topk_pk32_dispatch)((const uint32_t *)keys, NULL, n, k, NULL, NULL, out_idx, \
                                  (FMASK), largest ? (PK_LG) : (PK_SM), scratch, scratch_bytes); \
    } else { \
        KV_FN(topk_u64_dispatch)(keys, NULL, n, k, NULL, out_idx, (U64_KM), \
                                 largest ? 0xFFFFFFFFFFFFFFFFULL : 0ULL, scratch, scratch_bytes); \
    } \
}
#define KV_DEF_ARGTOPK64(NAME, KTY, KM, XOR_LG, XOR_SM) \
void KV_FN(NAME)(const KTY *keys, long long n, long long k, uint64_t *out_idx, \
                 int largest, void *scratch, size_t scratch_bytes) { \
    KV_FN(topk_u64_dispatch)(keys, NULL, n, k, NULL, out_idx, (KM), \
                             largest ? (XOR_LG) : (XOR_SM), scratch, scratch_bytes); \
}
#else
#define KV_DEF_ARGTOPK32(NAME, KTY, FMASK, PK_LG, PK_SM, U64_KM) \
void KV_FN(NAME)(const KTY *keys, long long n, long long k, uint64_t *out_idx, \
                 int largest, void *scratch, size_t scratch_bytes) { \
    if ((uint64_t)n <= 0x100000000ULL) { \
        KV_FN(topk_pk32_dispatch)((const uint32_t *)keys, NULL, n, k, NULL, NULL, out_idx, \
                                  (FMASK), largest ? (PK_LG) : (PK_SM), scratch, scratch_bytes); \
    } else { \
        ttsort_portable_##NAME(keys, n, k, out_idx, largest, scratch, scratch_bytes); \
    } \
}
#endif

KV_DEF_TOPK_PK32(topk_kv_f32_u32, float,    0xFFFFFFFFu)
KV_DEF_TOPK_PK32(topk_kv_i32_u32, int32_t,  0u)
KV_DEF_ARGTOPK32(argtopk_i32, int32_t,  0u,          0xFFFFFFFFFFFFFFFFULL, 0ULL,                  KV_KM_I32)
KV_DEF_ARGTOPK32(argtopk_u32, uint32_t, 0u,          0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL, KV_KM_U32)
KV_DEF_ARGTOPK32(argtopk_f32, float,    0xFFFFFFFFu, 0xFFFFFFFFFFFFFFFFULL, 0ULL,                  KV_KM_F32)

#ifndef KV_PK32_ONLY
KV_DEF_TOPK_U64 (topk_kv_u64_u64, uint64_t, KV_KM_RAW64, 0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL)
KV_DEF_TOPK_U64 (topk_kv_f32_u64, float,    KV_KM_F32,   0xFFFFFFFFFFFFFFFFULL, 0ULL)
KV_DEF_TOPK_U64 (topk_kv_f64_u64, double,   KV_KM_F64,   0xFFFFFFFFFFFFFFFFULL, 0ULL)
KV_DEF_ARGTOPK64(argtopk_i64, int64_t,  KV_KM_RAW64, 0xFFFFFFFFFFFFFFFFULL, 0ULL)
KV_DEF_ARGTOPK64(argtopk_u64, uint64_t, KV_KM_RAW64, 0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL)
KV_DEF_ARGTOPK64(argtopk_f64, double,   KV_KM_F64,   0xFFFFFFFFFFFFFFFFULL, 0ULL)

/* Constant-time argsort (read-only keys, writes permutation indices 0..n-1). */

TTSORT_NOINLINE static void KV_FN(init_idx_u64)(uint64_t *out_idx, long long n) {
    long long i = 0;
#if KV_BACKEND == 3
    __m512i step = _mm512_set1_epi64(8), cur = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    for (; i + 8 <= n; i += 8) { _mm512_storeu_si512((void *)(out_idx + i), cur); cur = _mm512_add_epi64(cur, step); }
#elif KV_BACKEND == 2
    __m256i step = _mm256_set1_epi64x(4), cur = _mm256_setr_epi64x(0, 1, 2, 3);
    for (; i + 4 <= n; i += 4) { _mm256_storeu_si256((__m256i *)(out_idx + i), cur); cur = _mm256_add_epi64(cur, step); }
#elif KV_BACKEND == 4
    static const uint64_t idx2[2] = {0ULL, 1ULL};
    uint64x2_t step = vdupq_n_u64(2ULL), cur = vld1q_u64(idx2);
    for (; i + 2 <= n; i += 2) { vst1q_u64(out_idx + i, cur); cur = vaddq_u64(cur, step); }
#elif KV_BACKEND == 5
    __m128i step = _mm_set1_epi64x(2LL), cur = _mm_set_epi64x(1LL, 0LL);
    for (; i + 2 <= n; i += 2) { _mm_storeu_si128((__m128i *)(out_idx + i), cur); cur = _mm_add_epi64(cur, step); }
#elif KV_BACKEND == 6
    v128_t step = wasm_u64x2_splat(2ULL), cur = wasm_u64x2_make(0ULL, 1ULL);
    for (; i + 2 <= n; i += 2) { wasm_v128_store(out_idx + i, cur); cur = wasm_i64x2_add(cur, step); }
#endif
    TTSORT_NOVEC
    for (; i < n; i++) out_idx[i] = (uint64_t)i;
}

#define KV_DEF_ARGSORT_IMPL(TAG, KTY, UTY, FTY, STACK_N, XOR_FN, FLIP_FN, FLIP_DN_FN, SORT_FN, ALL1, U_DN, U_UP, FB_KM, FB_XOR) \
TTSORT_NOINLINE static void KV_FN(TAG)(const void *keys, long long n, uint64_t *out_idx, \
                                       int mode, int descending, void *scratch, size_t scratch_bytes) { \
    if (n <= 0) return; \
    if (n == 1) { out_idx[0] = 0ULL; return; } \
    TTSORT_ALIGN64 KTY stack_k[STACK_N]; \
    size_t need = ttsort_checked_mul_size((uint64_t)n, (uint64_t)sizeof(KTY)); \
    int heap_owned = 0; \
    KTY *buf = (KTY *)KV_FN(kv_acquire_buf)(scratch, scratch_bytes, stack_k, sizeof stack_k, \
                                            need, n, sizeof(KTY), &heap_owned); \
    if (!buf) { \
        KV_FN(argtopk_inplace_u64)(keys, n, n, out_idx, (FB_KM), (FB_XOR)); \
        return; \
    } \
    KV_FN(init_idx_u64)(out_idx, n); \
    memcpy(buf, keys, need); \
    if (mode == 0) { \
        if (descending) KV_FN(XOR_FN)((UTY *)buf, n, (ALL1)); \
    } else if (mode == 1) { \
        KV_FN(XOR_FN)((UTY *)buf, n, descending ? (U_DN) : (U_UP)); \
    } else { \
        if (descending) KV_FN(FLIP_DN_FN)((FTY *)buf, n); \
        else            KV_FN(FLIP_FN)((FTY *)buf, n); \
    } \
    KV_FN(SORT_FN)(buf, out_idx, n); \
    if (heap_owned) ttsort_free_zero(buf, need); \
    else ttsort_secure_zero(buf, need); \
}

KV_DEF_ARGSORT_IMPL(argsort32_impl, int32_t, uint32_t, float, KV_ARGSORT32_STACK,
                    kv_xor_u32, kv_flip_f32, kv_flip_f32_down_in, kv3264_sort_any,
                    0xFFFFFFFFu, 0x7FFFFFFFu, 0x80000000u,
                    (mode == 2) ? KV_KM_F32 : ((mode == 1) ? KV_KM_U32 : KV_KM_I32),
                    descending ? 0xFFFFFFFFFFFFFFFFULL : 0ULL)

KV_DEF_ARGSORT_IMPL(argsort64_impl, int64_t, uint64_t, double, KV_ARGSORT64_STACK,
                    kv_xor_u64, kv_flip_f64, kv_flip_f64_down_in, kv64_sort_any,
                    0xFFFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL,
                    (mode == 2) ? KV_KM_F64 : KV_KM_RAW64,
                    (mode == 1) ? (descending ? 0x7FFFFFFFFFFFFFFFULL : 0x8000000000000000ULL)
                                : (descending ? 0xFFFFFFFFFFFFFFFFULL : 0ULL))

#define KV_DEF_ARGSORT(NAME, KTY, IMPL, MODE) \
void KV_FN(NAME)(const KTY *keys, long long n, uint64_t *out_idx, \
                 int descending, void *scratch, size_t scratch_bytes) { \
    KV_FN(IMPL)(keys, n, out_idx, (MODE), descending, scratch, scratch_bytes); \
}

KV_DEF_ARGSORT(argsort_i32, int32_t,  argsort32_impl, 0)
KV_DEF_ARGSORT(argsort_u32, uint32_t, argsort32_impl, 1)
KV_DEF_ARGSORT(argsort_f32, float,    argsort32_impl, 2)
KV_DEF_ARGSORT(argsort_i64, int64_t,  argsort64_impl, 0)
KV_DEF_ARGSORT(argsort_u64, uint64_t, argsort64_impl, 1)
KV_DEF_ARGSORT(argsort_f64, double,   argsort64_impl, 2)
#endif /* !KV_PK32_ONLY */

#undef KV_PK32_ONLY

#undef KV_CAT2
#undef KV_CAT
#undef KV_FN
#undef KV_AINLINE
#undef KV_NO_PBLEND
#undef KV_REG_ZMM
#undef KV_HIDE_COND
#undef KV_PK32_STACK
#undef KV_U64_STACK
#undef KV_ARGSORT32_STACK
#undef KV_ARGSORT64_STACK
#undef KV_DEF_FLIP_WRAPPERS
#undef KV_DEF_SORT_SIMD
#undef KV_DEF_SORT_CORE
#undef KV32_L
#undef KV64_L
#undef KV64_VEC
#undef KV64_VVEC
#undef KV64_FMVEC
#undef KV64_FMSET1
#undef KV64_SET1
#undef KV64_LD
#undef KV64_ST
#undef KV64_VLD
#undef KV64_VST
#undef KV64_XOR
#undef PK64_MM
#undef PK64_VMIN
#undef KV_DEF_WRAP_XOR
#undef KV_DEF_WRAP_FLIP
#undef KV_NET_SORT4
#undef KV_NET_K4_STEP
#undef KV_NET_SORT8
#undef KV_NET_V8
#undef KV_NET_V8_DESC
#undef KV_NET_VMIN8_REV
#undef PK64_MM2
#undef PK64_VMIN2
#undef U64_MM2
#undef U64_VMIN2
#undef PK64_LOAD4
#undef PK64_LOAD8
#undef KV64_LD8
#undef KV64_ST8
#undef KV_KM_RAW64
#undef KV_KM_F32
#undef KV_KM_F64
#undef KV_KM_I32
#undef KV_KM_U32
#undef U64_LOAD4_KV
#undef U64_LOAD8_KV
#undef U64_LD8_KV
#undef U64_ST8_KV
#undef KV_DEF_TOPK_PK32
#undef KV_DEF_TOPK_U64
#undef KV_DEF_ARGTOPK32
#undef KV_DEF_ARGTOPK64
#undef KV_DEF_ARGSORT_IMPL
#undef KV_DEF_ARGSORT
#undef KV_PFX
#undef KV_BACKEND
#undef KV_SORT_INT64
