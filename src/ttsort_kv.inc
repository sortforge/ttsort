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

/* Shared in-place SIMD KV sort template. Power-of-two blocks up to KV_VSORT_BYTES bytes of keys
 * and values are sorted by the vertical core. Bitonic merges handle larger and arbitrary n. */
#if KV_BACKEND == 3
#define KV_VSORT_BYTES(K, V) 32768
#else
#define KV_VSORT_BYTES(K, V) (sizeof(K) + sizeof(V) == 8 ? 32768 : 16384)
#endif

/* Partial last rows. On AVX-512 the pairs with 64-bit values treat the n % 8 pairs at the end
 * as one row filled up with INT_MAX keys, unless there is just one. Every compare-exchange that reaches the row
 * moves the smaller key down and swaps on strictly greater keys only, so the fill never moves,
 * even against a real pair with the same key, and is never stored. Lengths are public. */
#if KV_BACKEND == 3
#define KV_HAS_VTAIL 1
#define KV_DECL_VTAIL(TAG, KTY) \
TTSORT_NOINLINE static void KV_FN(TAG##_vtail_masked_mm)(KTY *ka, uint64_t *va, KTY *kb, uint64_t *vb, long long c); \
TTSORT_NOINLINE static void KV_FN(TAG##_vtail_masked_merge)(KTY *k, uint64_t *v, long long c); \
TTSORT_NOINLINE static void KV_FN(TAG##_vtail_masked_sort)(KTY *k, uint64_t *v, long long c);
KV_DECL_VTAIL(kv64, int64_t)
KV_DECL_VTAIL(kv3264, int32_t)
#undef KV_DECL_VTAIL
#define KV_VT_MM(TAG, k, v, q, i, d, w) \
    if ((q) >= (w) && (i) + 1 < (d)) { KV_FN(TAG##_vtail_masked_mm)((k) + (i), (v) + (i), (k) + (q) + (i), (v) + (q) + (i), (d) - (i)); (i) = (d); }
#define KV_VT_MERGE(TAG, k, v, n, q, w) \
    if ((q) >= (w) && (n) > 1 && (n) < (w)) { KV_FN(TAG##_vtail_masked_merge)((k), (v), (n)); return; }
#define KV_VT_SORT(TAG, k, v, n, suffix, rem, w) \
    if ((n) > 2 && ((n) & ((w) - 1)) > 1) { \
        (suffix) = (n) & ((w) - 1); \
        (rem) -= (uint64_t)(suffix); \
        KV_FN(TAG##_vtail_masked_sort)((k) + (n) - (suffix), (v) + (n) - (suffix), (suffix)); \
    }
#define KV_VT_MM_kv64(k, v, q, i, d, w)               KV_VT_MM(kv64, k, v, q, i, d, w)
#define KV_VT_MM_kv3264(k, v, q, i, d, w)             KV_VT_MM(kv3264, k, v, q, i, d, w)
#define KV_VT_MERGE_kv64(k, v, n, q, w)               KV_VT_MERGE(kv64, k, v, n, q, w)
#define KV_VT_MERGE_kv3264(k, v, n, q, w)             KV_VT_MERGE(kv3264, k, v, n, q, w)
#define KV_VT_SORT_kv64(k, v, n, suffix, rem, w)   KV_VT_SORT(kv64, k, v, n, suffix, rem, w)
#define KV_VT_SORT_kv3264(k, v, n, suffix, rem, w) KV_VT_SORT(kv3264, k, v, n, suffix, rem, w)
#else
#define KV_VT_MM_kv64(k, v, q, i, d, w)
#define KV_VT_MM_kv3264(k, v, q, i, d, w)
#define KV_VT_MERGE_kv64(k, v, n, q, w)
#define KV_VT_MERGE_kv3264(k, v, n, q, w)
#define KV_VT_SORT_kv64(k, v, n, suffix, rem, w)
#define KV_VT_SORT_kv3264(k, v, n, suffix, rem, w)
#endif
#define KV_VT_MM_kv32(k, v, q, i, d, w)
#define KV_VT_MERGE_kv32(k, v, n, q, w)
#define KV_VT_SORT_kv32(k, v, n, suffix, rem, w)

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
TTSORT_NOINLINE static void KV_FN(TAG##_vsort_pow2)(KTY *k, VTY *v, long long n, int down); \
static void KV_FN(TAG##_v_pow2)(KTY *k, VTY *v, long long n, int down); \
TTSORT_NOINLINE static void KV_FN(TAG##_sort_pow2)(KTY *k, VTY *v, long long n, int down) { \
    if (n <= 1) return; \
    if (n >= 8 * (LANES) && n >= (LANES) * (LANES)) { \
        if (n <= (long long)(KV_VSORT_BYTES(KTY, VTY) / (sizeof(KTY) + sizeof(VTY)))) { KV_FN(TAG##_vsort_pow2)(k, v, n, down); return; } \
        const long long q = n >> 1; \
        KV_FN(TAG##_sort_pow2)(k, v, q, 0); \
        KV_FN(TAG##_sort_pow2)(k + q, v + q, q, 1); \
        KV_FN(TAG##_v_pow2)(k, v, n, down); \
        return; \
    } \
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
        KV_VT_MM_##TAG(k, v, q, i, d, (LANES)) \
        for (; i < d; i++) { KV_HIDE_COND(i); SCALAR_MM(&k[i], &v[i], &k[q + i], &v[q + i]); } \
        KV_FN(TAG##_v_pow2)(k, v, q, 0); \
        k += q; v += q; n = d; \
        KV_VT_MERGE_##TAG(k, v, n, q, (LANES)) \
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
TTSORT_UNUSED static void KV_FN(TAG##_sort_any)(KTY *keys, VTY *vals, long long n) { \
    if (n <= 1) return; \
    uint64_t rem = (uint64_t)n; \
    long long suffix = 0; \
    KV_VT_SORT_##TAG(keys, vals, n, suffix, rem, (LANES)) \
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
    if (KV_BACKEND != 1 && n >= 8 * (LANES)) { \
        if (n >= 2048)     ttsort_wipe_spills_4096(); \
        else if (n >= 256) ttsort_wipe_spills_2048(); \
        else               ttsort_wipe_spills_1024(); \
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
    (b) = TTSORT_HI512(kv_lo, (a), (b)); (a) = kv_lo; \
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
}
#define KV_DEF_AVX512_STEP(TAG, KVEC, VVEC, MTY, CMP, KBLEND, VBLEND) \
KV_AINLINE void KV_FN(TAG##_lane_step)(KVEC *k, VVEC *v, KVEC pk, VVEC pv, MTY hi) { \
    KVEC k0 = *k; VVEC v0 = *v; \
    KV_REG_ZMM(k0); KV_REG_ZMM(pk); KV_REG_ZMM(v0); KV_REG_ZMM(pv); \
    MTY sw = (MTY)((CMP(k0, pk) & ~hi) | (CMP(pk, k0) & hi)); \
    KVEC nk = KBLEND(sw, k0, pk); VVEC nv = VBLEND(sw, v0, pv); \
    KV_REG_ZMM(nk); KV_REG_ZMM(nv); \
    *k = nk; *v = nv; \
}

/* 32-bit keys take native min / max, so only the value blends wait for the mask. */
#define KV_DEF_AVX512_MM32(TAG, KVEC, MTY, CMP, KMIN, KMAX, VBLEND) \
KV_AINLINE void KV_FN(TAG##_mm)(KVEC *ka, __m512i *va, KVEC *kb, __m512i *vb) { \
    KVEC ka0 = *ka, kb0 = *kb; \
    __m512i va0 = *va, vb0 = *vb; \
    KV_REG_ZMM(ka0); KV_REG_ZMM(kb0); KV_REG_ZMM(va0); KV_REG_ZMM(vb0); \
    MTY m = CMP(ka0, kb0); \
    __m512i nva = VBLEND(m, va0, vb0), nvb = VBLEND(m, vb0, va0); \
    KV_REG_ZMM(nva); KV_REG_ZMM(nvb); \
    *ka = KMIN(ka0, kb0); *kb = KMAX(ka0, kb0); *va = nva; *vb = nvb; \
}

KV_DEF_AVX512_MM32(kv32,   __m512i, __mmask16, _mm512_cmpgt_epi32_mask, _mm512_min_epi32, _mm512_max_epi32, _mm512_mask_blend_epi32)
KV_DEF_AVX512_MM32(kv3264, __m256i, __mmask8,  _mm256_cmpgt_epi32_mask, _mm256_min_epi32, _mm256_max_epi32, _mm512_mask_blend_epi64)
KV_DEF_AVX512_MM(kv64,   __m512i, __m512i, __mmask8,  _mm512_cmpgt_epi64_mask, _mm512_mask_blend_epi64, _mm512_mask_blend_epi64)
KV_DEF_AVX512_STEP(kv32,   __m512i, __m512i, __mmask16, _mm512_cmpgt_epi32_mask, _mm512_mask_blend_epi32, _mm512_mask_blend_epi32)
KV_DEF_AVX512_STEP(kv64,   __m512i, __m512i, __mmask8,  _mm512_cmpgt_epi64_mask, _mm512_mask_blend_epi64, _mm512_mask_blend_epi64)
KV_DEF_AVX512_STEP(kv3264, __m256i, __m512i, __mmask8,  _mm256_cmpgt_epi32_mask, _mm256_mask_blend_epi32, _mm512_mask_blend_epi64)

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
#undef KV_DEF_AVX512_MM32
#undef KV_DEF_AVX512_STEP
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

/* 32-bit keys take native min / max. A pair is swapped where the minimum differs from a. */
KV_AINLINE void KV_FN(kv32_mm)(__m256i *ka, __m256i *va, __m256i *kb, __m256i *vb) {
    __m256i lo = _mm256_min_epi32(*ka, *kb), hi = _mm256_max_epi32(*ka, *kb);
    __m256i dv = _mm256_andnot_si256(_mm256_cmpeq_epi32(lo, *ka), _mm256_xor_si256(*va, *vb)); KV_NO_PBLEND(dv);
    *ka = lo; *kb = hi;
    *va = _mm256_xor_si256(*va, dv); *vb = _mm256_xor_si256(*vb, dv);
}
KV_AINLINE void KV_FN(kv64_mm)(__m256i *ka, __m256i *va, __m256i *kb, __m256i *vb) {
    __m256i m  = _mm256_cmpgt_epi64(*ka, *kb);
    __m256i dk = _mm256_and_si256(_mm256_xor_si256(*ka, *kb), m); KV_NO_PBLEND(dk);
    __m256i dv = _mm256_and_si256(_mm256_xor_si256(*va, *vb), m); KV_NO_PBLEND(dv);
    *ka = _mm256_xor_si256(*ka, dk); *kb = _mm256_xor_si256(*kb, dk);
    *va = _mm256_xor_si256(*va, dv); *vb = _mm256_xor_si256(*vb, dv);
}
#define KV_DEF_AVX2_STEP(TAG, CMP) \
KV_AINLINE void KV_FN(TAG##_lane_step)(__m256i *k, __m256i *v, __m256i pk, __m256i pv, __m256i hi) { \
    __m256i sw = _mm256_or_si256(_mm256_andnot_si256(hi, CMP(*k, pk)), \
                                 _mm256_and_si256(hi, CMP(pk, *k))); \
    __m256i dk = _mm256_and_si256(_mm256_xor_si256(*k, pk), sw); KV_NO_PBLEND(dk); \
    __m256i dv = _mm256_and_si256(_mm256_xor_si256(*v, pv), sw); KV_NO_PBLEND(dv); \
    *k = _mm256_xor_si256(*k, dk); *v = _mm256_xor_si256(*v, dv); \
}

KV_DEF_AVX2_STEP(kv32, _mm256_cmpgt_epi32)
KV_DEF_AVX2_STEP(kv64, _mm256_cmpgt_epi64)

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
    __m128i lo = _mm_min_epi32(*ka, *kb), hi = _mm_max_epi32(*ka, *kb);
    __m256i mv = _mm256_cvtepi32_epi64(_mm_cmpeq_epi32(lo, *ka));
    __m256i dv = _mm256_andnot_si256(mv, _mm256_xor_si256(*va, *vb)); KV_NO_PBLEND(dv);
    *ka = lo; *kb = hi;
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
#undef KV_DEF_AVX2_STEP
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

KV_AINLINE void KV_FN(kv32_mm)(int32x4_t *ka, uint32x4_t *va, int32x4_t *kb, uint32x4_t *vb) {
    uint32x4_t m = vcgtq_s32(*ka, *kb);
    int32x4_t  nka = vminq_s32(*ka, *kb), nkb = vmaxq_s32(*ka, *kb);
    uint32x4_t nva = vbslq_u32(m, *vb, *va), nvb = vbslq_u32(m, *va, *vb);
    *ka = nka; *kb = nkb; *va = nva; *vb = nvb;
}
KV_AINLINE void KV_FN(kv64_mm)(int64x2_t *ka, uint64x2_t *va, int64x2_t *kb, uint64x2_t *vb) {
    uint64x2_t m = vcgtq_s64(*ka, *kb);
    int64x2_t  nka = vbslq_s64(m, *kb, *ka), nkb = vbslq_s64(m, *ka, *kb);
    uint64x2_t nva = vbslq_u64(m, *vb, *va), nvb = vbslq_u64(m, *va, *vb);
    *ka = nka; *kb = nkb; *va = nva; *vb = nvb;
}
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
    int32x2_t  nka = vmin_s32(*ka, *kb), nkb = vmax_s32(*ka, *kb);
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
    __m128i lo = _mm_min_epi32(*ka, *kb), hi = _mm_max_epi32(*ka, *kb);
    __m128i dv = _mm_andnot_si128(_mm_cmpeq_epi32(lo, *ka), _mm_xor_si128(*va, *vb));
    KV_NO_PBLEND(dv);
    *ka = lo; *kb = hi;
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
    __m128i lo = _mm_min_epi32(*ka, *kb), hi = _mm_max_epi32(*ka, *kb);
    __m128i mv = _mm_cvtepi32_epi64(_mm_cmpeq_epi32(lo, *ka));
    __m128i dv = _mm_andnot_si128(mv, _mm_xor_si128(*va, *vb));
    KV_NO_PBLEND(dv);
    *ka = lo; *kb = hi;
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
    v128_t nka = wasm_i32x4_min(*ka, *kb), nkb = wasm_i32x4_max(*ka, *kb);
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
    v128_t nka = wasm_i32x4_min(*ka, *kb), nkb = wasm_i32x4_max(*ka, *kb);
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

#ifdef KV_HAS_VTAIL
#define KV_VTC_LDF(p)         _mm256_loadu_si256((const __m256i *)(const void *)(p))
#define KV_VTC_STF(p, x)      _mm256_storeu_si256((__m256i *)(void *)(p), (x))
#define KV_VTB_LD(p, c, fill) _mm512_mask_loadu_epi64(_mm512_set1_epi64(fill), (__mmask8)((1u << (c)) - 1u), (p))
#define KV_VTB_ST(p, c, x)    _mm512_mask_storeu_epi64((p), (__mmask8)((1u << (c)) - 1u), (x))
#define KV_VTC_LD(p, c, fill) _mm256_mask_loadu_epi32(_mm256_set1_epi32(fill), (__mmask8)((1u << (c)) - 1u), (p))
#define KV_VTC_ST(p, c, x)    _mm256_mask_storeu_epi32((p), (__mmask8)((1u << (c)) - 1u), (x))

/* An ascending in-row sort in which every step puts the smaller key in the lower lane. */
#define KV_VT_HI1 0xAAu
#define KV_VT_HI2 0xCCu
#define KV_VT_SORT_ROW(TAG, P1, P3, V1, V3, k, v) do { \
    KV_FN(TAG##_lane_step)(&k, &v, P1(k), V1(v), KV_VT_HI1); \
    KV_FN(TAG##_lane_step)(&k, &v, P3(k), V3(v), KV_VT_HI2); \
    KV_FN(TAG##_lane_step)(&k, &v, P1(k), V1(v), KV_VT_HI1); \
    KV_FN(TAG##_lane_step)(&k, &v, KV_VT_REV_##TAG(k), KV_VT_REV_kv64(v), 0xF0u); \
    KV_FN(TAG##_lane_step)(&k, &v, KV_VT_P2_##TAG(k), KV_VT_P2_kv64(v), KV_VT_HI2); \
    KV_FN(TAG##_lane_step)(&k, &v, P1(k), V1(v), KV_VT_HI1); \
} while (0)
#define KV_VT_P1_kv64(x)    _mm512_permutex_epi64((x), 0xB1)
#define KV_VT_P2_kv64(x)    _mm512_permutex_epi64((x), 0x4E)
#define KV_VT_P3_kv64(x)    _mm512_permutex_epi64((x), 0x1B)
#define KV_VT_REV_kv64(x)   _mm512_permutexvar_epi64(_mm512_setr_epi64(7, 6, 5, 4, 3, 2, 1, 0), (x))
#define KV_VT_P1_kv3264(x)  _mm256_shuffle_epi32((x), 0xB1)
#define KV_VT_P2_kv3264(x)  _mm256_shuffle_epi32((x), 0x4E)
#define KV_VT_P3_kv3264(x)  _mm256_shuffle_epi32((x), 0x1B)
#define KV_VT_REV_kv3264(x) _mm256_permutevar8x32_epi32((x), _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0))

#define KV_DEF_VTAIL(TAG, KTY, KVEC, KLD, KST, KTLD, KTST, KMAX) \
TTSORT_NOINLINE static void KV_FN(TAG##_vtail_masked_mm)(KTY *ka, uint64_t *va, KTY *kb, uint64_t *vb, long long c) { \
    KVEC ak = KLD(ka), bk = KTLD(kb, c, KMAX); \
    KV64_VVEC av = KV64_VLD(va), bv = KV_VTB_LD(vb, c, 0); \
    KV_FN(TAG##_mm)(&ak, &av, &bk, &bv); \
    KST(ka, ak); KV64_VST(va, av); \
    KTST(kb, c, bk); KV_VTB_ST(vb, c, bv); \
} \
TTSORT_NOINLINE static void KV_FN(TAG##_vtail_masked_merge)(KTY *k, uint64_t *v, long long c) { \
    KVEC rk = KTLD(k, c, KMAX); \
    KV64_VVEC rv = KV_VTB_LD(v, c, 0); \
    KV_FN(TAG##_v_lane)(&rk, &rv, 0); \
    KTST(k, c, rk); KV_VTB_ST(v, c, rv); \
} \
TTSORT_NOINLINE static void KV_FN(TAG##_vtail_masked_sort)(KTY *k, uint64_t *v, long long c) { \
    KVEC rk = KTLD(k, c, KMAX); \
    KV64_VVEC rv = KV_VTB_LD(v, c, 0); \
    KV_VT_SORT_ROW(TAG, KV_VT_P1_##TAG, KV_VT_P3_##TAG, KV_VT_P1_kv64, KV_VT_P3_kv64, rk, rv); \
    KTST(k, c, rk); KV_VTB_ST(v, c, rv); \
}
KV_DEF_VTAIL(kv64,   int64_t, __m512i, KV64_LD, KV64_ST, KV_VTB_LD, KV_VTB_ST, INT64_MAX)
KV_DEF_VTAIL(kv3264, int32_t, __m256i, KV_VTC_LDF, KV_VTC_STF, KV_VTC_LD, KV_VTC_ST, INT32_MAX)
#undef KV_DEF_VTAIL
#undef KV_VTB_LD
#undef KV_VTB_ST
#undef KV_VTC_LD
#undef KV_VTC_LDF
#undef KV_VTC_STF
#undef KV_VTC_ST
#undef KV_VT_HI1
#undef KV_VT_HI2
#undef KV_VT_P1_kv3264
#undef KV_VT_P1_kv64
#undef KV_VT_P2_kv3264
#undef KV_VT_P2_kv64
#undef KV_VT_P3_kv3264
#undef KV_VT_P3_kv64
#undef KV_VT_REV_kv3264
#undef KV_VT_REV_kv64
#undef KV_VT_SORT_ROW
#endif

#if KV_BACKEND != 1
/* Vertical sort of power-of-two blocks. A block of n elements is n / W rows of W lanes, with
 * the keys and the values in separate arrays. The shared VPM core sorts every lane, a few
 * rounds merge the sorted lanes, and both arrays are transposed back in place.
 *
 * Shuffle sets: KVA is a kv32 row, KVB a kv64 row or a 64-bit value row, and KVC the 32-bit
 * key row of kv3264. PXm(v) moves lane j ^ m to lane j. BLg(a, b) takes the lanes that have
 * bit g set from b and the others from a. The V suffix marks the value type. */

#if KV_BACKEND == 3
#define KVA_LOG_W      4
#define KVB_LOG_W      3
#define KVA_T          __m512i
#define KVB_T          __m512i
#define KVC_T          __m256i
#define KVA_LD(p)      _mm512_loadu_si512((const void *)(p))
#define KVA_ST(p, v)   _mm512_storeu_si512((void *)(p), (v))
#define KVC_LD(p)      _mm256_loadu_si256((const __m256i *)(p))
#define KVC_ST(p, v)   _mm256_storeu_si256((__m256i *)(p), (v))
#define KVA_PX1(v)     _mm512_shuffle_epi32((v), (_MM_PERM_ENUM)0xB1)
#define KVA_PX2(v)     _mm512_shuffle_epi32((v), (_MM_PERM_ENUM)0x4E)
#define KVA_PX3(v)     _mm512_shuffle_epi32((v), (_MM_PERM_ENUM)0x1B)
#define KVA_PX4(v)     _mm512_shuffle_i32x4((v), (v), 0xB1)
#define KVA_PX7(v)     _mm512_permutexvar_epi32(_mm512_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0, \
                                                                  15, 14, 13, 12, 11, 10, 9, 8), (v))
#define KVA_PX8(v)     _mm512_shuffle_i32x4((v), (v), 0x4E)
#define KVA_PX15(v)    _mm512_permutexvar_epi32(_mm512_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8, \
                                                                  7, 6, 5, 4, 3, 2, 1, 0), (v))
#define KVA_BL1(a, b)  _mm512_mask_mov_epi32((a), 0xAAAAu, (b))
#define KVA_BL2(a, b)  _mm512_mask_mov_epi32((a), 0xCCCCu, (b))
#define KVA_BL4(a, b)  _mm512_mask_mov_epi32((a), 0xF0F0u, (b))
#define KVA_BL8(a, b)  _mm512_mask_mov_epi32((a), 0xFF00u, (b))
#define KVB_PX1(v)     _mm512_shuffle_epi32((v), (_MM_PERM_ENUM)0x4E)
#define KVB_PX2(v)     _mm512_permutex_epi64((v), 0x4E)
#define KVB_PX3(v)     _mm512_permutex_epi64((v), 0x1B)
#define KVB_PX7(v)     _mm512_permutexvar_epi64(_mm512_setr_epi64(7, 6, 5, 4, 3, 2, 1, 0), (v))
#define KVB_BL1(a, b)  _mm512_mask_mov_epi64((a), 0xAAu, (b))
#define KVB_BL2(a, b)  _mm512_mask_mov_epi64((a), 0xCCu, (b))
#define KVB_BL4(a, b)  _mm512_mask_mov_epi64((a), 0xF0u, (b))
#define KVA_HI1        0xAAAAu
#define KVA_HI2        0xCCCCu
#define KVA_HI4        0xF0F0u
#define KVB_HI1        0xAAu
#define KVB_HI2        0xCCu
#define KVC_HI1        0xAAu
#define KVC_HI2        0xCCu
/* Regroup 128-bit lanes a.i, b.i of two rows: X keeps the lower partner, Y the upper.
 * The first step leaves the upper lane pair, taken from b, swapped, and the next undoes it. */
#define KVA_R8X(a, b)  _mm512_shuffle_i32x4((a), (b), 0x14)
#define KVA_R8Y(a, b)  _mm512_shuffle_i32x4((a), (b), 0xBE)
#define KVA_R4X(a, b)  _mm512_shuffle_i32x4((a), (b), 0xCC)
#define KVA_R4Y(a, b)  _mm512_shuffle_i32x4((a), (b), 0x99)
#define KVA_R2X(a, b)  _mm512_unpacklo_epi64((a), (b))
#define KVA_R2Y(a, b)  _mm512_unpackhi_epi64((a), (b))
#define KVA_R1X(a, b)  _mm512_castps_si512(_mm512_shuffle_ps(_mm512_castsi512_ps(a), _mm512_castsi512_ps(b), 0x88))
#define KVA_R1Y(a, b)  _mm512_castps_si512(_mm512_shuffle_ps(_mm512_castsi512_ps(a), _mm512_castsi512_ps(b), 0xDD))
#define KVA_FA(x, y)   _mm512_permutex2var_epi32((x), _mm512_setr_epi32(0, 16, 2, 18, 1, 17, 3, 19, \
                                                                        8, 24, 10, 26, 9, 25, 11, 27), (y))
#define KVA_FB(x, y)   _mm512_permutex2var_epi32((x), _mm512_setr_epi32(4, 20, 6, 22, 5, 21, 7, 23, \
                                                                        12, 28, 14, 30, 13, 29, 15, 31), (y))
#define KVB_R4X        KVA_R8X
#define KVB_R4Y        KVA_R8Y
#define KVB_R2X        KVA_R4X
#define KVB_R2Y        KVA_R4Y
#define KVB_R1X        KVA_R2X
#define KVB_R1Y        KVA_R2Y
#define KVB_FA(x, y)   _mm512_permutex2var_epi64((x), _mm512_setr_epi64(0, 8, 1, 9, 4, 12, 5, 13), (y))
#define KVB_FB(x, y)   _mm512_permutex2var_epi64((x), _mm512_setr_epi64(2, 10, 3, 11, 6, 14, 7, 15), (y))
#define KVC_R4X(a, b)  _mm256_permutex2var_epi32((a), _mm256_setr_epi32(0, 1, 2, 3, 10, 11, 8, 9), (b))
#define KVC_R4Y(a, b)  _mm256_permutex2var_epi32((a), _mm256_setr_epi32(4, 5, 6, 7, 14, 15, 12, 13), (b))
#define KVC_R2X(a, b)  _mm256_permutex2var_epi32((a), _mm256_setr_epi32(0, 1, 6, 7, 8, 9, 14, 15), (b))
#define KVC_R2Y(a, b)  _mm256_permutex2var_epi32((a), _mm256_setr_epi32(2, 3, 4, 5, 10, 11, 12, 13), (b))
#define KVC_R1X(a, b)  _mm256_permutex2var_epi32((a), _mm256_setr_epi32(0, 8, 2, 10, 4, 12, 6, 14), (b))
#define KVC_R1Y(a, b)  _mm256_permutex2var_epi32((a), _mm256_setr_epi32(1, 9, 3, 11, 5, 13, 7, 15), (b))
#define KVC_FA(x, y)   _mm256_permutex2var_epi32((x), _mm256_setr_epi32(0, 8, 1, 9, 4, 12, 5, 13), (y))
#define KVC_FB(x, y)   _mm256_permutex2var_epi32((x), _mm256_setr_epi32(2, 10, 3, 11, 6, 14, 7, 15), (y))
#define KVC_PX1(v)     _mm256_shuffle_epi32((v), 0xB1)
#define KVC_PX2(v)     _mm256_shuffle_epi32((v), 0x4E)
#define KVC_PX3(v)     _mm256_shuffle_epi32((v), 0x1B)
#define KVC_PX7(v)     _mm256_permutevar8x32_epi32((v), _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0))
#define KVC_BL1(a, b)  _mm256_blend_epi32((a), (b), 0xAA)
#define KVC_BL2(a, b)  _mm256_blend_epi32((a), (b), 0xCC)
#define KVC_BL4(a, b)  _mm256_blend_epi32((a), (b), 0xF0)
#elif KV_BACKEND == 2
#define KVA_LOG_W      3
#define KVB_LOG_W      2
#define KVA_T          __m256i
#define KVB_T          __m256i
#define KVC_T          __m128i
#define KVA_LD(p)      _mm256_loadu_si256((const __m256i *)(p))
#define KVA_ST(p, v)   _mm256_storeu_si256((__m256i *)(p), (v))
#define KVC_LD(p)      _mm_loadu_si128((const __m128i *)(p))
#define KVC_ST(p, v)   _mm_storeu_si128((__m128i *)(p), (v))
#define KVA_PX1(v)     _mm256_shuffle_epi32((v), 0xB1)
#define KVA_PX2(v)     _mm256_shuffle_epi32((v), 0x4E)
#define KVA_PX3(v)     _mm256_shuffle_epi32((v), 0x1B)
#define KVA_PX7(v)     _mm256_permutevar8x32_epi32((v), _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0))
#define KVA_BL1(a, b)  _mm256_blend_epi32((a), (b), 0xAA)
#define KVA_BL2(a, b)  _mm256_blend_epi32((a), (b), 0xCC)
#define KVA_BL4(a, b)  _mm256_blend_epi32((a), (b), 0xF0)
#define KVB_PX1(v)     _mm256_shuffle_epi32((v), 0x4E)
#define KVB_PX3(v)     _mm256_permute4x64_epi64((v), 0x1B)
#define KVB_BL1(a, b)  _mm256_blend_epi32((a), (b), 0xCC)
#define KVB_BL2(a, b)  _mm256_blend_epi32((a), (b), 0xF0)
#define KVA_HI1        _mm256_setr_epi32(0, -1, 0, -1, 0, -1, 0, -1)
#define KVA_HI2        _mm256_setr_epi32(0, 0, -1, -1, 0, 0, -1, -1)
#define KVB_HI1        _mm256_setr_epi32(0, 0, -1, -1, 0, 0, -1, -1)
#define KVC_HI1        _mm_setr_epi32(0, -1, 0, -1)
/* Regroup two rows for a stage: X keeps the lower partners, Y the upper ones. */
#define KVA_R4X(a, b)  _mm256_permute2x128_si256((a), (b), 0x20)
#define KVA_R4Y(a, b)  _mm256_permute2x128_si256((a), (b), 0x31)
#define KVA_R2X(a, b)  _mm256_unpacklo_epi64((a), (b))
#define KVA_R2Y(a, b)  _mm256_unpackhi_epi64((a), (b))
#define KVA_R1X(a, b)  _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), 0x88))
#define KVA_R1Y(a, b)  _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), 0xDD))
#define KVA_F1(x, y)   _mm256_unpacklo_epi32((x), (y))
#define KVA_F2(x, y)   _mm256_unpackhi_epi32((x), (y))
#define KVA_FA(x, y)   KVA_R4X(KVA_R2X(KVA_F1(x, y), KVA_F2(x, y)), KVA_R2Y(KVA_F1(x, y), KVA_F2(x, y)))
#define KVA_FB(x, y)   KVA_R4Y(KVA_R2X(KVA_F1(x, y), KVA_F2(x, y)), KVA_R2Y(KVA_F1(x, y), KVA_F2(x, y)))
#define KVB_R2X        KVA_R4X
#define KVB_R2Y        KVA_R4Y
#define KVB_R1X        KVA_R2X
#define KVB_R1Y        KVA_R2Y
#define KVB_FA(x, y)   KVA_R4X(KVA_R2X(x, y), KVA_R2Y(x, y))
#define KVB_FB(x, y)   KVA_R4Y(KVA_R2X(x, y), KVA_R2Y(x, y))
#define KVC_R2X(a, b)  _mm_unpacklo_epi64((a), (b))
#define KVC_R2Y(a, b)  _mm_unpackhi_epi64((a), (b))
#define KVC_R1X(a, b)  _mm_unpacklo_epi64(_mm_unpacklo_epi32((a), (b)), _mm_unpackhi_epi32((a), (b)))
#define KVC_R1Y(a, b)  _mm_unpackhi_epi64(_mm_unpacklo_epi32((a), (b)), _mm_unpackhi_epi32((a), (b)))
#define KVC_FA(x, y)   _mm_unpacklo_epi32((x), (y))
#define KVC_FB(x, y)   _mm_unpackhi_epi32((x), (y))
#define KVC_PX1(v)     _mm_shuffle_epi32((v), 0xB1)
#define KVC_PX3(v)     _mm_shuffle_epi32((v), 0x1B)
#define KVC_BL1(a, b)  _mm_blend_epi16((a), (b), 0xCC)
#define KVC_BL2(a, b)  _mm_blend_epi16((a), (b), 0xF0)
#elif KV_BACKEND == 4
#define KVA_LOG_W      2
#define KVB_LOG_W      1
#define KVA_T          int32x4_t
#define KVAV_T         uint32x4_t
#define KVB_T          int64x2_t
#define KVBV_T         uint64x2_t
#define KVC_T          int32x2_t
#define KVA_LD         vld1q_s32
#define KVA_ST         vst1q_s32
#define KVAV_LD        vld1q_u32
#define KVAV_ST        vst1q_u32
#define KVB_LD         vld1q_s64
#define KVB_ST         vst1q_s64
#define KVBV_LD        vld1q_u64
#define KVBV_ST        vst1q_u64
#define KVC_LD         vld1_s32
#define KVC_ST         vst1_s32
#define KVA_PX1(v)     vrev64q_s32((v))
#define KVA_PX3(v)     vrev64q_s32(vextq_s32((v), (v), 2))
#define KVA_BL1(a, b)  vtrn1q_s32((a), vrev64q_s32((b)))
#define KVA_BL2(a, b)  vcombine_s32(vget_low_s32((a)), vget_high_s32((b)))
#define KVAV_PX1(v)    vrev64q_u32((v))
#define KVAV_PX3(v)    vrev64q_u32(vextq_u32((v), (v), 2))
#define KVAV_BL1(a, b) vtrn1q_u32((a), vrev64q_u32((b)))
#define KVAV_BL2(a, b) vcombine_u32(vget_low_u32((a)), vget_high_u32((b)))
#define KVB_PX1(v)     vextq_s64((v), (v), 1)
#define KVB_BL1(a, b)  vcombine_s64(vget_low_s64((a)), vget_high_s64((b)))
#define KVBV_PX1(v)    vextq_u64((v), (v), 1)
#define KVBV_BL1(a, b) vcombine_u64(vget_low_u64((a)), vget_high_u64((b)))
#define KVA_HI1        vreinterpretq_u32_u64(vdupq_n_u64(0xFFFFFFFF00000000ULL))
/* Regroup two rows for a stage: X keeps the lower partners, Y the upper ones. */
#define KVA_R2X(a, b)  vcombine_s32(vget_low_s32((a)), vget_low_s32((b)))
#define KVA_R2Y(a, b)  vcombine_s32(vget_high_s32((a)), vget_high_s32((b)))
#define KVA_R1X        vuzp1q_s32
#define KVA_R1Y        vuzp2q_s32
#define KVA_FA(x, y)   KVA_R2X(vzip1q_s32((x), (y)), vzip2q_s32((x), (y)))
#define KVA_FB(x, y)   KVA_R2Y(vzip1q_s32((x), (y)), vzip2q_s32((x), (y)))
#define KVAV_R2X(a, b) vcombine_u32(vget_low_u32((a)), vget_low_u32((b)))
#define KVAV_R2Y(a, b) vcombine_u32(vget_high_u32((a)), vget_high_u32((b)))
#define KVAV_R1X       vuzp1q_u32
#define KVAV_R1Y       vuzp2q_u32
#define KVAV_FA(x, y)  KVAV_R2X(vzip1q_u32((x), (y)), vzip2q_u32((x), (y)))
#define KVAV_FB(x, y)  KVAV_R2Y(vzip1q_u32((x), (y)), vzip2q_u32((x), (y)))
#define KVB_R1X        vzip1q_s64
#define KVB_R1Y        vzip2q_s64
#define KVB_FA         vzip1q_s64
#define KVB_FB         vzip2q_s64
#define KVBV_R1X       vzip1q_u64
#define KVBV_R1Y       vzip2q_u64
#define KVBV_FA        vzip1q_u64
#define KVBV_FB        vzip2q_u64
#define KVC_R1X        vzip1_s32
#define KVC_R1Y        vzip2_s32
#define KVC_FA         vzip1_s32
#define KVC_FB         vzip2_s32
#define KVC_PX1(v)     vrev64_s32((v))
#define KVC_BL1(a, b)  vtrn1_s32((a), vrev64_s32((b)))
#elif KV_BACKEND == 5
#define KVA_LOG_W      2
#define KVB_LOG_W      1
#define KVA_T          __m128i
#define KVB_T          __m128i
#define KVC_T          __m128i
#define KVA_LD(p)      _mm_loadu_si128((const __m128i *)(p))
#define KVA_ST(p, v)   _mm_storeu_si128((__m128i *)(p), (v))
#define KVC_LD(p)      _mm_loadl_epi64((const __m128i *)(p))
#define KVC_ST(p, v)   _mm_storel_epi64((__m128i *)(p), (v))
#define KVA_PX1(v)     _mm_shuffle_epi32((v), 0xB1)
#define KVA_PX3(v)     _mm_shuffle_epi32((v), 0x1B)
#define KVA_BL1(a, b)  _mm_blend_epi16((a), (b), 0xCC)
#define KVA_BL2(a, b)  _mm_blend_epi16((a), (b), 0xF0)
#define KVB_PX1(v)     _mm_shuffle_epi32((v), 0x4E)
#define KVB_BL1(a, b)  _mm_blend_epi16((a), (b), 0xF0)
#define KVA_HI1        _mm_setr_epi32(0, -1, 0, -1)
/* Regroup two rows for a stage: X keeps the lower partners, Y the upper ones. */
#define KVA_R2X(a, b)  _mm_unpacklo_epi64((a), (b))
#define KVA_R2Y(a, b)  _mm_unpackhi_epi64((a), (b))
#define KVA_R1X(a, b)  _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b), 0x88))
#define KVA_R1Y(a, b)  _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b), 0xDD))
#define KVA_FA(x, y)   KVA_R2X(_mm_unpacklo_epi32((x), (y)), _mm_unpackhi_epi32((x), (y)))
#define KVA_FB(x, y)   KVA_R2Y(_mm_unpacklo_epi32((x), (y)), _mm_unpackhi_epi32((x), (y)))
#define KVB_R1X        KVA_R2X
#define KVB_R1Y        KVA_R2Y
#define KVB_FA         KVA_R2X
#define KVB_FB         KVA_R2Y
#define KVC_R1X(a, b)  _mm_unpacklo_epi32((a), (b))
#define KVC_R1Y(a, b)  _mm_shuffle_epi32(_mm_unpacklo_epi32((a), (b)), 0x4E)
#define KVC_FA         KVC_R1X
#define KVC_FB         KVC_R1Y
#define KVC_PX1        KVA_PX1
#define KVC_BL1        KVA_BL1
#else
#define KVA_LOG_W      2
#define KVB_LOG_W      1
#define KVA_T          v128_t
#define KVB_T          v128_t
#define KVC_T          v128_t
#define KVA_LD(p)      wasm_v128_load((p))
#define KVA_ST(p, v)   wasm_v128_store((p), (v))
#define KVC_LD(p)      wasm_v128_load64_zero((p))
#define KVC_ST(p, v)   wasm_v128_store64_lane((p), (v), 0)
#define KVA_PX1(v)     wasm_i32x4_shuffle((v), (v), 1, 0, 3, 2)
#define KVA_PX3(v)     wasm_i32x4_shuffle((v), (v), 3, 2, 1, 0)
#define KVA_BL1(a, b)  wasm_i32x4_shuffle((a), (b), 0, 5, 2, 7)
#define KVA_BL2(a, b)  wasm_i32x4_shuffle((a), (b), 0, 1, 6, 7)
#define KVB_PX1(v)     wasm_i64x2_shuffle((v), (v), 1, 0)
#define KVB_BL1(a, b)  wasm_i64x2_shuffle((a), (b), 0, 3)
#define KVA_HI1        wasm_i32x4_make(0, -1, 0, -1)
/* Regroup two rows for a stage: X keeps the lower partners, Y the upper ones. */
#define KVA_R2X(a, b)  wasm_i64x2_shuffle((a), (b), 0, 2)
#define KVA_R2Y(a, b)  wasm_i64x2_shuffle((a), (b), 1, 3)
#define KVA_R1X(a, b)  wasm_i32x4_shuffle((a), (b), 0, 2, 4, 6)
#define KVA_R1Y(a, b)  wasm_i32x4_shuffle((a), (b), 1, 3, 5, 7)
#define KVA_FA(x, y)   wasm_i32x4_shuffle((x), (y), 0, 4, 2, 6)
#define KVA_FB(x, y)   wasm_i32x4_shuffle((x), (y), 1, 5, 3, 7)
#define KVB_R1X        KVA_R2X
#define KVB_R1Y        KVA_R2Y
#define KVB_FA         KVA_R2X
#define KVB_FB         KVA_R2Y
#define KVC_R1X(a, b)  wasm_i32x4_shuffle((a), (b), 0, 4, 1, 5)
#define KVC_R1Y(a, b)  wasm_i32x4_shuffle((a), (b), 1, 5, 0, 4)
#define KVC_FA         KVC_R1X
#define KVC_FB         KVC_R1Y
#define KVC_PX1        KVA_PX1
#define KVC_BL1        KVA_BL1
#endif

#if KV_BACKEND != 4
#define KVB_LD         KVA_LD
#define KVB_ST         KVA_ST
#define KVAV_T         KVA_T
#define KVAV_LD        KVA_LD
#define KVAV_ST        KVA_ST
#define KVAV_PX1       KVA_PX1
#define KVAV_PX2       KVA_PX2
#define KVAV_R8X       KVA_R8X
#define KVAV_R8Y       KVA_R8Y
#define KVAV_R4X       KVA_R4X
#define KVAV_R4Y       KVA_R4Y
#define KVAV_R2X       KVA_R2X
#define KVAV_R2Y       KVA_R2Y
#define KVAV_R1X       KVA_R1X
#define KVAV_R1Y       KVA_R1Y
#define KVAV_FA        KVA_FA
#define KVAV_FB        KVA_FB
#define KVBV_R4X       KVB_R4X
#define KVBV_R4Y       KVB_R4Y
#define KVBV_R2X       KVB_R2X
#define KVBV_R2Y       KVB_R2Y
#define KVBV_R1X       KVB_R1X
#define KVBV_R1Y       KVB_R1Y
#define KVBV_FA        KVB_FA
#define KVBV_FB        KVB_FB
#define KVAV_PX3       KVA_PX3
#define KVAV_PX4       KVA_PX4
#define KVAV_PX7       KVA_PX7
#define KVAV_PX15      KVA_PX15
#define KVAV_BL1       KVA_BL1
#define KVAV_BL2       KVA_BL2
#define KVAV_BL4       KVA_BL4
#define KVAV_BL8       KVA_BL8
#define KVBV_T         KVB_T
#define KVBV_LD        KVB_LD
#define KVBV_ST        KVB_ST
#define KVBV_PX1       KVB_PX1
#define KVBV_PX2       KVB_PX2
#define KVBV_PX3       KVB_PX3
#define KVBV_PX7       KVB_PX7
#define KVBV_BL1       KVB_BL1
#define KVBV_BL2       KVB_BL2
#define KVBV_BL4       KVB_BL4
#endif

/* In-place transposes of W x W tiles. The mask is applied on the way out. */
#if KV_BACKEND == 3
/* 16 x 16 words of 32 bits. Halves of rows i and i + 4 are paired on load. */
TTSORT_NOINLINE static void KV_FN(kv_tiles_a)(uint32_t *x, long long n, uint32_t mask) {
    const __m512i xm = _mm512_set1_epi32((int32_t)mask);
    for (long long b = 0; b < n; b += 256) {
        __m512i w[2][2][4];
        for (int h = 0; h < 2; h++) {
            for (int g = 0; g < 2; g++) {
                __m512i u[4];
                for (int i = 0; i < 4; i++) {
                    const uint32_t *q = x + b + 128 * g + 16 * i + 8 * h;
                    u[i] = _mm512_inserti64x4(_mm512_castsi256_si512(KVC_LD(q)), KVC_LD(q + 64), 1);
                    u[i] = _mm512_xor_si512(u[i], xm);
                }
                __m512i t0 = _mm512_unpacklo_epi32(u[0], u[1]), t1 = _mm512_unpackhi_epi32(u[0], u[1]);
                __m512i t2 = _mm512_unpacklo_epi32(u[2], u[3]), t3 = _mm512_unpackhi_epi32(u[2], u[3]);
                w[h][g][0] = _mm512_unpacklo_epi64(t0, t2); w[h][g][1] = _mm512_unpackhi_epi64(t0, t2);
                w[h][g][2] = _mm512_unpacklo_epi64(t1, t3); w[h][g][3] = _mm512_unpackhi_epi64(t1, t3);
            }
        }
        for (int h = 0; h < 2; h++) {
            for (int i = 0; i < 4; i++) {
                uint32_t *q = x + b + 128 * h + 16 * i;
                KVA_ST(q,      _mm512_shuffle_i32x4(w[h][0][i], w[h][1][i], 0x88));
                KVA_ST(q + 64, _mm512_shuffle_i32x4(w[h][0][i], w[h][1][i], 0xDD));
            }
        }
    }
}
/* 8 x 8 words of 64 bits. Halves of rows i and i + 2 are paired on load. */
TTSORT_NOINLINE static void KV_FN(kv_tiles_b)(uint64_t *x, long long n, uint64_t mask) {
    const __m512i xm = _mm512_set1_epi64((int64_t)mask);
    for (long long b = 0; b < n; b += 64) {
        __m512i w[2][2][2];
        for (int h = 0; h < 2; h++) {
            for (int g = 0; g < 2; g++) {
                const uint64_t *q = x + b + 32 * g + 4 * h;
                __m512i u0 = _mm512_inserti64x4(_mm512_castsi256_si512(KVC_LD(q)),     KVC_LD(q + 16), 1);
                __m512i u1 = _mm512_inserti64x4(_mm512_castsi256_si512(KVC_LD(q + 8)), KVC_LD(q + 24), 1);
                w[h][g][0] = _mm512_xor_si512(_mm512_unpacklo_epi64(u0, u1), xm);
                w[h][g][1] = _mm512_xor_si512(_mm512_unpackhi_epi64(u0, u1), xm);
            }
        }
        for (int h = 0; h < 2; h++) {
            for (int i = 0; i < 2; i++) {
                uint64_t *q = x + b + 32 * h + 8 * i;
                KVA_ST(q,      _mm512_shuffle_i64x2(w[h][0][i], w[h][1][i], 0x88));
                KVA_ST(q + 16, _mm512_shuffle_i64x2(w[h][0][i], w[h][1][i], 0xDD));
            }
        }
    }
}
#endif
#if KV_BACKEND == 3 || KV_BACKEND == 2
#if KV_BACKEND == 3
#define KV_TILES_8X32 kv_tiles_c
#else
#define KV_TILES_8X32 kv_tiles_a
#endif
/* 8 x 8 words of 32 bits. Halves of rows i and i + 4 are paired on load. */
TTSORT_NOINLINE static void KV_FN(KV_TILES_8X32)(uint32_t *x, long long n, uint32_t mask) {
    const __m256i xm = _mm256_set1_epi32((int32_t)mask);
    for (long long b = 0; b < n; b += 64) {
        __m256i u[2][4];
        for (int h = 0; h < 2; h++) {
            for (int i = 0; i < 4; i++) {
                const uint32_t *q = x + b + 8 * i + 4 * h;
                __m256i r = _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(const void *)q));
                r = _mm256_inserti128_si256(r, _mm_loadu_si128((const __m128i *)(const void *)(q + 32)), 1);
                u[h][i] = _mm256_xor_si256(r, xm);
            }
        }
        for (int h = 0; h < 2; h++) {
            __m256i *q = (__m256i *)(void *)(x + b + 32 * h);
            __m256i t0 = _mm256_unpacklo_epi32(u[h][0], u[h][1]), t1 = _mm256_unpackhi_epi32(u[h][0], u[h][1]);
            __m256i t2 = _mm256_unpacklo_epi32(u[h][2], u[h][3]), t3 = _mm256_unpackhi_epi32(u[h][2], u[h][3]);
            _mm256_storeu_si256(q,     _mm256_unpacklo_epi64(t0, t2));
            _mm256_storeu_si256(q + 1, _mm256_unpackhi_epi64(t0, t2));
            _mm256_storeu_si256(q + 2, _mm256_unpacklo_epi64(t1, t3));
            _mm256_storeu_si256(q + 3, _mm256_unpackhi_epi64(t1, t3));
        }
    }
}
#undef KV_TILES_8X32
#endif
#if KV_BACKEND == 2
/* 4 x 4 words of 64 bits. Halves of rows i and i + 2 are paired on load. */
TTSORT_NOINLINE static void KV_FN(kv_tiles_b)(uint64_t *x, long long n, uint64_t mask) {
    const __m256i xm = _mm256_set1_epi64x((int64_t)mask);
    for (long long b = 0; b < n; b += 16) {
        __m256i u[2][2];
        for (int h = 0; h < 2; h++) {
            for (int i = 0; i < 2; i++) {
                const uint64_t *q = x + b + 4 * i + 2 * h;
                __m256i r = _mm256_inserti128_si256(_mm256_castsi128_si256(KVC_LD(q)), KVC_LD(q + 8), 1);
                u[h][i] = _mm256_xor_si256(r, xm);
            }
        }
        for (int h = 0; h < 2; h++) {
            KVA_ST(x + b + 8 * h,     _mm256_unpacklo_epi64(u[h][0], u[h][1]));
            KVA_ST(x + b + 8 * h + 4, _mm256_unpackhi_epi64(u[h][0], u[h][1]));
        }
    }
}
#endif
#if KV_BACKEND == 2 || KV_BACKEND == 5
#if KV_BACKEND == 2
#define KV_TILES_4X32 kv_tiles_c
#else
#define KV_TILES_4X32 kv_tiles_a
#endif
/* 4 x 4 words of 32 bits. */
TTSORT_NOINLINE static void KV_FN(KV_TILES_4X32)(uint32_t *x, long long n, uint32_t mask) {
    const __m128i xm = _mm_set1_epi32((int32_t)mask);
    for (long long b = 0; b < n; b += 16) {
        __m128i *p = (__m128i *)(void *)(x + b);
        __m128i r0 = _mm_xor_si128(_mm_loadu_si128(p), xm),     r1 = _mm_xor_si128(_mm_loadu_si128(p + 1), xm);
        __m128i r2 = _mm_xor_si128(_mm_loadu_si128(p + 2), xm), r3 = _mm_xor_si128(_mm_loadu_si128(p + 3), xm);
        __m128i t0 = _mm_unpacklo_epi32(r0, r1), t1 = _mm_unpackhi_epi32(r0, r1);
        __m128i t2 = _mm_unpacklo_epi32(r2, r3), t3 = _mm_unpackhi_epi32(r2, r3);
        _mm_storeu_si128(p,     _mm_unpacklo_epi64(t0, t2)); _mm_storeu_si128(p + 1, _mm_unpackhi_epi64(t0, t2));
        _mm_storeu_si128(p + 2, _mm_unpacklo_epi64(t1, t3)); _mm_storeu_si128(p + 3, _mm_unpackhi_epi64(t1, t3));
    }
}
#undef KV_TILES_4X32
#endif
#if KV_BACKEND == 5
/* 2 x 2 words of 64 bits, and 2 x 2 words of 32 bits in one vector. */
TTSORT_NOINLINE static void KV_FN(kv_tiles_b)(uint64_t *x, long long n, uint64_t mask) {
    const __m128i xm = _mm_set1_epi64x((int64_t)mask);
    for (long long b = 0; b < n; b += 4) {
        __m128i r0 = _mm_xor_si128(KVA_LD(x + b), xm), r1 = _mm_xor_si128(KVA_LD(x + b + 2), xm);
        KVA_ST(x + b, _mm_unpacklo_epi64(r0, r1)); KVA_ST(x + b + 2, _mm_unpackhi_epi64(r0, r1));
    }
}
TTSORT_NOINLINE static void KV_FN(kv_tiles_c)(uint32_t *x, long long n, uint32_t mask) {
    const __m128i xm = _mm_set1_epi32((int32_t)mask);
    for (long long b = 0; b < n; b += 4) KVA_ST(x + b, _mm_xor_si128(_mm_shuffle_epi32(KVA_LD(x + b), 0xD8), xm));
}
#elif KV_BACKEND == 4
/* 4 x 4 and 2 x 2 words of 32 bits, and 2 x 2 words of 64 bits. */
TTSORT_NOINLINE static void KV_FN(kv_tiles_a)(uint32_t *x, long long n, uint32_t mask) {
    const uint32x4_t xm = vdupq_n_u32(mask);
    for (long long b = 0; b < n; b += 16) {
        uint32_t *p = x + b;
        uint32x4_t r0 = veorq_u32(vld1q_u32(p), xm),     r1 = veorq_u32(vld1q_u32(p + 4), xm);
        uint32x4_t r2 = veorq_u32(vld1q_u32(p + 8), xm), r3 = veorq_u32(vld1q_u32(p + 12), xm);
        uint32x4_t t0 = vzip1q_u32(r0, r2), t1 = vzip2q_u32(r0, r2), t2 = vzip1q_u32(r1, r3), t3 = vzip2q_u32(r1, r3);
        vst1q_u32(p,     vzip1q_u32(t0, t2)); vst1q_u32(p + 4,  vzip2q_u32(t0, t2));
        vst1q_u32(p + 8, vzip1q_u32(t1, t3)); vst1q_u32(p + 12, vzip2q_u32(t1, t3));
    }
}
TTSORT_NOINLINE static void KV_FN(kv_tiles_b)(uint64_t *x, long long n, uint64_t mask) {
    const uint64x2_t xm = vdupq_n_u64(mask);
    for (long long b = 0; b < n; b += 4) {
        uint64x2_t r0 = veorq_u64(vld1q_u64(x + b), xm), r1 = veorq_u64(vld1q_u64(x + b + 2), xm);
        vst1q_u64(x + b, vzip1q_u64(r0, r1)); vst1q_u64(x + b + 2, vzip2q_u64(r0, r1));
    }
}
TTSORT_NOINLINE static void KV_FN(kv_tiles_c)(uint32_t *x, long long n, uint32_t mask) {
    const uint32x4_t xm = vdupq_n_u32(mask);
    for (long long b = 0; b < n; b += 4) {
        uint32x4_t r = veorq_u32(vld1q_u32(x + b), xm);
        vst1q_u32(x + b, vzip1q_u32(r, vextq_u32(r, r, 2)));
    }
}
#elif KV_BACKEND == 6
/* 4 x 4 and 2 x 2 words of 32 bits, and 2 x 2 words of 64 bits. */
TTSORT_NOINLINE static void KV_FN(kv_tiles_a)(uint32_t *x, long long n, uint32_t mask) {
    const v128_t xm = wasm_u32x4_splat(mask);
    for (long long b = 0; b < n; b += 16) {
        uint32_t *p = x + b;
        v128_t r0 = wasm_v128_xor(KVA_LD(p), xm),     r1 = wasm_v128_xor(KVA_LD(p + 4), xm);
        v128_t r2 = wasm_v128_xor(KVA_LD(p + 8), xm), r3 = wasm_v128_xor(KVA_LD(p + 12), xm);
        v128_t t0 = wasm_i32x4_shuffle(r0, r2, 0, 4, 1, 5), t1 = wasm_i32x4_shuffle(r0, r2, 2, 6, 3, 7);
        v128_t t2 = wasm_i32x4_shuffle(r1, r3, 0, 4, 1, 5), t3 = wasm_i32x4_shuffle(r1, r3, 2, 6, 3, 7);
        KVA_ST(p,     wasm_i32x4_shuffle(t0, t2, 0, 4, 1, 5)); KVA_ST(p + 4,  wasm_i32x4_shuffle(t0, t2, 2, 6, 3, 7));
        KVA_ST(p + 8, wasm_i32x4_shuffle(t1, t3, 0, 4, 1, 5)); KVA_ST(p + 12, wasm_i32x4_shuffle(t1, t3, 2, 6, 3, 7));
    }
}
TTSORT_NOINLINE static void KV_FN(kv_tiles_b)(uint64_t *x, long long n, uint64_t mask) {
    const v128_t xm = wasm_u64x2_splat(mask);
    for (long long b = 0; b < n; b += 4) {
        v128_t r0 = wasm_v128_xor(KVA_LD(x + b), xm), r1 = wasm_v128_xor(KVA_LD(x + b + 2), xm);
        KVA_ST(x + b, wasm_i64x2_shuffle(r0, r1, 0, 2)); KVA_ST(x + b + 2, wasm_i64x2_shuffle(r0, r1, 1, 3));
    }
}
TTSORT_NOINLINE static void KV_FN(kv_tiles_c)(uint32_t *x, long long n, uint32_t mask) {
    const v128_t xm = wasm_u32x4_splat(mask);
    for (long long b = 0; b < n; b += 4) {
        v128_t r = KVA_LD(x + b);
        KVA_ST(x + b, wasm_v128_xor(wasm_i32x4_shuffle(r, r, 0, 2, 1, 3), xm));
    }
}
#endif

/* Move row (t, j) to (j, t) in place. The index map is a bit rotation, so each cycle is
 * walked once from its smallest index and no bitmap is needed. */
#define KV_DEF_BLOCKS(NAME, TY, LOGW, VEC, LD, ST) \
TTSORT_NOINLINE static void KV_FN(NAME)(TY *x, long long M) { \
    const long long W = 1LL << (LOGW), T = M >> (LOGW); \
    for (long long i = 1; i < M - 1; i++) { \
        long long j = (i & (W - 1)) * T + (i >> (LOGW)); \
        while (j > i) j = (j & (W - 1)) * T + (j >> (LOGW)); \
        if (j < i) continue; \
        VEC v = LD(x + i * W); \
        for (j = (i & (W - 1)) * T + (i >> (LOGW)); j != i; j = (j & (W - 1)) * T + (j >> (LOGW))) { \
            VEC w = LD(x + j * W); \
            ST(x + j * W, v); \
            v = w; \
        } \
        ST(x + i * W, v); \
    } \
}
KV_DEF_BLOCKS(kv_blocks_a, int32_t, KVA_LOG_W, KVA_T, KVA_LD, KVA_ST)
KV_DEF_BLOCKS(kv_blocks_b, int64_t, KVB_LOG_W, KVB_T, KVB_LD, KVB_ST)
KV_DEF_BLOCKS(kv_blocks_c, int32_t, KVB_LOG_W, KVC_T, KVC_LD, KVC_ST)
#undef KV_DEF_BLOCKS

/* Row type, loads, and stores. The value row sits at a fixed byte offset vd from the key
 * row, scaled by the value-to-key width ratio, so kernels carry one pointer and one offset. */
#define KV_DEF_ROW(TAG, KTY, VTY, RATIO, KP, VP) \
typedef struct { KP##_T k; VP##_T v; } KV_FN(TAG##_row); \
KV_AINLINE KV_FN(TAG##_row) KV_FN(TAG##_ld)(const KTY *p, uintptr_t vd) { \
    KV_FN(TAG##_row) r; \
    r.k = KP##_LD(p); \
    r.v = VP##_LD((const VTY *)((uintptr_t)p * (RATIO) + vd)); \
    return r; \
} \
KV_AINLINE void KV_FN(TAG##_st)(KTY *p, uintptr_t vd, KV_FN(TAG##_row) r) { \
    KP##_ST(p, r.k); \
    VP##_ST((VTY *)((uintptr_t)p * (RATIO) + vd), r.v); \
}
KV_DEF_ROW(kv32,   int32_t, uint32_t, 1u, KVA, KVAV)
KV_DEF_ROW(kv64,   int64_t, uint64_t, 1u, KVB, KVBV)
KV_DEF_ROW(kv3264, int32_t, uint64_t, 2u, KVC, KVBV)
#undef KV_DEF_ROW

#define VPM_PFX      KV_FN(kv32)
#define VPM_TY       int32_t
#define VPM_VEC      KV_FN(kv32_row)
#define VPM_LOAD(p)  KV_FN(kv32_ld)((p), vd)
#define VPM_STORE(p, r) KV_FN(kv32_st)((p), vd, (r))
#define VPM_MM(a, b) KV_FN(kv32_mm)(&(a).k, &(a).v, &(b).k, &(b).v)
#define VPM_LANES    KV32_L
#define VPM_XDECL    , uintptr_t vd
#define VPM_XARG     , vd
#define VPM_NO_REVERSE 1
#include "ttsort_vpm.inc"

#define VPM_PFX      KV_FN(kv64)
#define VPM_TY       int64_t
#define VPM_VEC      KV_FN(kv64_row)
#define VPM_LOAD(p)  KV_FN(kv64_ld)((p), vd)
#define VPM_STORE(p, r) KV_FN(kv64_st)((p), vd, (r))
#define VPM_MM(a, b) KV_FN(kv64_mm)(&(a).k, &(a).v, &(b).k, &(b).v)
#define VPM_LANES    KV64_L
#define VPM_XDECL    , uintptr_t vd
#define VPM_XARG     , vd
#define VPM_NO_REVERSE 1
#include "ttsort_vpm.inc"

#define VPM_PFX      KV_FN(kv3264)
#define VPM_TY       int32_t
#define VPM_VEC      KV_FN(kv3264_row)
#define VPM_LOAD(p)  KV_FN(kv3264_ld)((p), vd)
#define VPM_STORE(p, r) KV_FN(kv3264_st)((p), vd, (r))
#define VPM_MM(a, b) KV_FN(kv3264_mm)(&(a).k, &(a).v, &(b).k, &(b).v)
#define VPM_LANES    KV64_L
#define VPM_XDECL    , uintptr_t vd
#define VPM_XARG     , vd
#define VPM_NO_REVERSE 1
#include "ttsort_vpm.inc"

/* In-row compare-exchange of lanes d apart, min to the lower lane. Both lanes of a pair
 * keep their own value on equal keys. */
#define KV_STEP(TAG, KP, VP, r, d) \
    KV_FN(TAG##_lane_step)(&(r).k, &(r).v, KP##_PX##d((r).k), VP##_PX##d((r).v), KP##_HI##d)
/* Cross-row flip step: lane j of row a against lane j ^ x of the mirrored row b, where
 * x = 2g - 1. Lanes with bit g clear belong to the lower column block. */
#define KV_FLIP(TAG, KP, VP, a, b, g, x) do { \
    KV_FN(TAG##_row) fl_a = (a), fl_b; \
    fl_b.k = KP##_PX##x((b).k); fl_b.v = VP##_PX##x((b).v); \
    KV_FN(TAG##_mm)(&fl_a.k, &fl_a.v, &fl_b.k, &fl_b.v); \
    (a).k = KP##_BL##g(fl_a.k, fl_b.k); (a).v = VP##_BL##g(fl_a.v, fl_b.v); \
    (b).k = KP##_PX##x(KP##_BL##g(fl_b.k, fl_a.k)); (b).v = VP##_PX##x(VP##_BL##g(fl_b.v, fl_a.v)); \
} while (0)
#define KV_STEPS_1(TAG, KP, VP, r) ((void)0)
#define KV_STEPS_2(TAG, KP, VP, r) KV_STEP(TAG, KP, VP, r, 1)
#define KV_STEPS_4(TAG, KP, VP, r) do { KV_STEP(TAG, KP, VP, r, 2); KV_STEP(TAG, KP, VP, r, 1); } while (0)
#define KV_STEPS_8(TAG, KP, VP, r) do { KV_STEP(TAG, KP, VP, r, 4); KV_STEPS_4(TAG, KP, VP, r); } while (0)

/* Merge pairs of blocks of g sorted lanes: flip, in-row steps, vertical merge. */
#define KV_DEF_ROUND(TAG, KTY, W, KP, VP, g, x) \
TTSORT_NOINLINE static void KV_FN(TAG##_round##g)(KTY *k, uintptr_t vd, long long M) { \
    for (long long i = 0, j = (M - 1) * (W); i < j; i += (W), j -= (W)) { \
        KV_FN(TAG##_row) a = KV_FN(TAG##_ld)(k + i, vd), b = KV_FN(TAG##_ld)(k + j, vd); \
        KV_FLIP(TAG, KP, VP, a, b, g, x); \
        KV_STEPS_##g(TAG, KP, VP, a); KV_STEPS_##g(TAG, KP, VP, b); \
        KV_FN(TAG##_st)(k + i, vd, a); KV_FN(TAG##_st)(k + j, vd, b); \
    } \
    KV_FN(TAG##_vmerge_up)(k, vd, M); \
}
KV_DEF_ROUND(kv32,   int32_t, KV32_L, KVA, KVAV, 1, 1)
KV_DEF_ROUND(kv32,   int32_t, KV32_L, KVA, KVAV, 2, 3)
KV_DEF_ROUND(kv64,   int64_t, KV64_L, KVB, KVBV, 1, 1)
KV_DEF_ROUND(kv3264, int32_t, KV64_L, KVC, KVBV, 1, 1)
#if KVB_LOG_W >= 2
KV_DEF_ROUND(kv32,   int32_t, KV32_L, KVA, KVAV, 4, 7)
KV_DEF_ROUND(kv64,   int64_t, KV64_L, KVB, KVBV, 2, 3)
KV_DEF_ROUND(kv3264, int32_t, KV64_L, KVC, KVBV, 2, 3)
#endif
#if KVB_LOG_W >= 3
KV_DEF_ROUND(kv32,   int32_t, KV32_L, KVA, KVAV, 8, 15)
KV_DEF_ROUND(kv64,   int64_t, KV64_L, KVB, KVBV, 4, 7)
KV_DEF_ROUND(kv3264, int32_t, KV64_L, KVC, KVBV, 4, 7)
#endif
#undef KV_DEF_ROUND
#undef KV_STEPS_1
#undef KV_STEPS_2
#undef KV_STEPS_4
#undef KV_STEPS_8
#undef KV_FLIP
#undef KV_STEP

/* Compare-exchange of two rows, min to a, or to b when dn is set. dn is a constant. */
#define KV_CX(TAG, dn, a, b) do { \
    if (dn) KV_FN(TAG##_mm)(&(b).k, &(b).v, &(a).k, &(a).v); \
    else    KV_FN(TAG##_mm)(&(a).k, &(a).v, &(b).k, &(b).v); \
} while (0)
/* One in-row stage of two rows at lane distance d. Regrouping puts the lower partners in x
 * and the upper partners in y, so each pair is compared once. */
#define KV_STAGE(TAG, KP, VP, dn, x, y, d) do { \
    KV_FN(TAG##_row) sg_t; \
    sg_t.k = KP##_R##d##X((x).k, (y).k); sg_t.v = VP##_R##d##X((x).v, (y).v); \
    (y).k = KP##_R##d##Y((x).k, (y).k);  (y).v = VP##_R##d##Y((x).v, (y).v); \
    (x) = sg_t; \
    KV_CX(TAG, dn, x, y); \
} while (0)
#define KV_STAGES_1(TAG, KP, VP, dn, x, y) KV_STAGE(TAG, KP, VP, dn, x, y, 1)
#define KV_STAGES_2(TAG, KP, VP, dn, x, y) KV_STAGE(TAG, KP, VP, dn, x, y, 2); KV_STAGES_1(TAG, KP, VP, dn, x, y)
#define KV_STAGES_4(TAG, KP, VP, dn, x, y) KV_STAGE(TAG, KP, VP, dn, x, y, 4); KV_STAGES_2(TAG, KP, VP, dn, x, y)
#define KV_STAGES_8(TAG, KP, VP, dn, x, y) KV_STAGE(TAG, KP, VP, dn, x, y, 8); KV_STAGES_4(TAG, KP, VP, dn, x, y)
#if KVB_LOG_W == 3
#define KV_STAGES_A KV_STAGES_8
#define KV_STAGES_B KV_STAGES_4
#elif KVB_LOG_W == 2
#define KV_STAGES_A KV_STAGES_4
#define KV_STAGES_B KV_STAGES_2
#else
#define KV_STAGES_A KV_STAGES_2
#define KV_STAGES_B KV_STAGES_1
#endif

/* Bitonic merge of n elements, a power of two. Blocks above KV_MERGE_BLOCK elements are
 * split depth first, and the last two row stages run fused with the in-row stages. */
#define KV_MERGE_BLOCK 1024
#define KV_DEF_MERGE(TAG, KTY, VTY, RATIO, W, KP, VP, STAGES) \
KV_AINLINE void KV_FN(TAG##_rows4)(KTY *k, uintptr_t vd, long long q, const int dn) { \
    for (long long i = 0; i < q; i += (W)) { \
        KV_FN(TAG##_row) a = KV_FN(TAG##_ld)(k + i, vd),         b = KV_FN(TAG##_ld)(k + q + i, vd); \
        KV_FN(TAG##_row) c = KV_FN(TAG##_ld)(k + 2 * q + i, vd), d = KV_FN(TAG##_ld)(k + 3 * q + i, vd); \
        KV_CX(TAG, dn, a, c); KV_CX(TAG, dn, b, d); \
        KV_CX(TAG, dn, a, b); KV_CX(TAG, dn, c, d); \
        KV_FN(TAG##_st)(k + i, vd, a);         KV_FN(TAG##_st)(k + q + i, vd, b); \
        KV_FN(TAG##_st)(k + 2 * q + i, vd, c); KV_FN(TAG##_st)(k + 3 * q + i, vd, d); \
    } \
} \
KV_AINLINE void KV_FN(TAG##_lanes2)(KTY *k, uintptr_t vd, KV_FN(TAG##_row) a, KV_FN(TAG##_row) b, const int dn) { \
    STAGES(TAG, KP, VP, dn, a, b); \
    KP##_ST(k,       KP##_FA(a.k, b.k)); \
    KP##_ST(k + (W), KP##_FB(a.k, b.k)); \
    VTY *v = (VTY *)((uintptr_t)k * (RATIO) + vd); \
    VP##_ST(v,       VP##_FA(a.v, b.v)); \
    VP##_ST(v + (W), VP##_FB(a.v, b.v)); \
} \
KV_AINLINE void KV_FN(TAG##_merge_block)(KTY *k, uintptr_t vd, long long n, const int dn) { \
    long long len = n; \
    for (; len >= 8 * (W); len >>= 2) \
        for (long long b = 0; b < n; b += len) KV_FN(TAG##_rows4)(k + b, vd, len >> 2, dn); \
    if (len == 4 * (W)) { \
        for (long long i = 0; i < n; i += 4 * (W)) { \
            KV_FN(TAG##_row) a = KV_FN(TAG##_ld)(k + i, vd),             b = KV_FN(TAG##_ld)(k + i + (W), vd); \
            KV_FN(TAG##_row) c = KV_FN(TAG##_ld)(k + i + 2 * (W), vd),   d = KV_FN(TAG##_ld)(k + i + 3 * (W), vd); \
            KV_CX(TAG, dn, a, c); KV_CX(TAG, dn, b, d); \
            KV_CX(TAG, dn, a, b); KV_CX(TAG, dn, c, d); \
            KV_FN(TAG##_lanes2)(k + i, vd, a, b, dn); \
            KV_FN(TAG##_lanes2)(k + i + 2 * (W), vd, c, d, dn); \
        } \
    } else { \
        for (long long i = 0; i < n; i += 2 * (W)) { \
            KV_FN(TAG##_row) a = KV_FN(TAG##_ld)(k + i, vd), b = KV_FN(TAG##_ld)(k + i + (W), vd); \
            if (len == 2 * (W)) KV_CX(TAG, dn, a, b); \
            KV_FN(TAG##_lanes2)(k + i, vd, a, b, dn); \
        } \
    } \
} \
TTSORT_NOINLINE static void KV_FN(TAG##_merge_up)(KTY *k, uintptr_t vd, long long n) { \
    if (n > KV_MERGE_BLOCK) { \
        KV_FN(TAG##_rows4)(k, vd, n >> 2, 0); \
        for (int i = 0; i < 4; i++) KV_FN(TAG##_merge_up)(k + (n >> 2) * i, vd, n >> 2); \
        return; \
    } \
    KV_FN(TAG##_merge_block)(k, vd, n, 0); \
} \
TTSORT_NOINLINE static void KV_FN(TAG##_merge_down)(KTY *k, uintptr_t vd, long long n) { \
    if (n > KV_MERGE_BLOCK) { \
        KV_FN(TAG##_rows4)(k, vd, n >> 2, 1); \
        for (int i = 0; i < 4; i++) KV_FN(TAG##_merge_down)(k + (n >> 2) * i, vd, n >> 2); \
        return; \
    } \
    KV_FN(TAG##_merge_block)(k, vd, n, 1); \
} \
static void KV_FN(TAG##_v_pow2)(KTY *k, VTY *v, long long n, int down) { \
    if (n <= 1) return; \
    if (n < (W)) { KV_FN(TAG##_v_pow2_scalar)(k, v, n, down); return; } \
    const uintptr_t vd = (uintptr_t)v - (uintptr_t)k * (RATIO); \
    if (n == (W)) { \
        KV_FN(TAG##_row) r = KV_FN(TAG##_ld)(k, vd); \
        KV_FN(TAG##_v_lane)(&r.k, &r.v, down); \
        KV_FN(TAG##_st)(k, vd, r); \
        return; \
    } \
    if (down) KV_FN(TAG##_merge_down)(k, vd, n); \
    else      KV_FN(TAG##_merge_up)(k, vd, n); \
}
KV_DEF_MERGE(kv32,   int32_t, uint32_t, 1u, KV32_L, KVA, KVAV, KV_STAGES_A)
KV_DEF_MERGE(kv64,   int64_t, uint64_t, 1u, KV64_L, KVB, KVBV, KV_STAGES_B)
KV_DEF_MERGE(kv3264, int32_t, uint64_t, 2u, KV64_L, KVC, KVBV, KV_STAGES_B)
#undef KV_DEF_MERGE
#undef KV_MERGE_BLOCK
#undef KV_CX
#undef KV_STAGE
#undef KV_STAGES_1
#undef KV_STAGES_2
#undef KV_STAGES_4
#undef KV_STAGES_8
#undef KV_STAGES_A
#undef KV_STAGES_B

/* Sort n elements, a power of two with n >= 8 * W and n >= W * W. */
#define KV_DEF_VSORT(TAG, KTY, VTY, RATIO, LOGW, KU, KXOR, KT, VU, VT, ROUNDS) \
TTSORT_NOINLINE static void KV_FN(TAG##_vsort_pow2)(KTY *k, VTY *v, long long n, int down) { \
    const long long M = n >> (LOGW); \
    const uintptr_t vd = (uintptr_t)v - (uintptr_t)k * (RATIO); \
    const KU mask = (KU)0 - (KU)(down != 0); \
    if (down) KV_FN(KXOR)((KU *)k, n, mask); \
    KV_FN(TAG##_vpm_vsort)(k, vd, M); \
    ROUNDS(TAG) \
    KV_FN(kv_tiles_##KT)((KU *)k, n, mask); \
    KV_FN(kv_blocks_##KT)(k, M); \
    KV_FN(kv_tiles_##VT)(v, n, 0); \
    KV_FN(kv_blocks_##VT)((VU *)v, M); \
}
#define KV_ROUNDS_1(TAG) KV_FN(TAG##_round1)(k, vd, M);
#define KV_ROUNDS_2(TAG) KV_ROUNDS_1(TAG) KV_FN(TAG##_round2)(k, vd, M);
#define KV_ROUNDS_3(TAG) KV_ROUNDS_2(TAG) KV_FN(TAG##_round4)(k, vd, M);
#define KV_ROUNDS_4(TAG) KV_ROUNDS_3(TAG) KV_FN(TAG##_round8)(k, vd, M);
#if KVB_LOG_W == 3
#define KV_ROUNDS_A KV_ROUNDS_4
#define KV_ROUNDS_B KV_ROUNDS_3
#elif KVB_LOG_W == 2
#define KV_ROUNDS_A KV_ROUNDS_3
#define KV_ROUNDS_B KV_ROUNDS_2
#else
#define KV_ROUNDS_A KV_ROUNDS_2
#define KV_ROUNDS_B KV_ROUNDS_1
#endif
KV_DEF_VSORT(kv32,   int32_t, uint32_t, 1u, KVA_LOG_W, uint32_t, kv_xor_u32, a, int32_t, a, KV_ROUNDS_A)
KV_DEF_VSORT(kv64,   int64_t, uint64_t, 1u, KVB_LOG_W, uint64_t, kv_xor_u64, b, int64_t, b, KV_ROUNDS_B)
KV_DEF_VSORT(kv3264, int32_t, uint64_t, 2u, KVB_LOG_W, uint32_t, kv_xor_u32, c, int64_t, b, KV_ROUNDS_B)
#undef KV_DEF_VSORT
#undef KV_ROUNDS_1
#undef KV_ROUNDS_2
#undef KV_ROUNDS_3
#undef KV_ROUNDS_4
#undef KV_ROUNDS_A
#undef KV_ROUNDS_B
#undef KVA_LOG_W
#undef KVB_LOG_W
#undef KVA_T
#undef KVB_T
#undef KVC_T
#undef KVA_LD
#undef KVA_ST
#undef KVC_LD
#undef KVC_ST
#undef KVA_PX1
#undef KVA_PX2
#undef KVA_PX3
#undef KVA_PX4
#undef KVA_PX7
#undef KVA_PX8
#undef KVA_PX15
#undef KVA_BL1
#undef KVA_BL2
#undef KVA_BL4
#undef KVA_BL8
#undef KVB_PX1
#undef KVB_PX2
#undef KVB_PX3
#undef KVB_PX7
#undef KVB_BL1
#undef KVB_BL2
#undef KVB_BL4
#undef KVA_HI1
#undef KVA_HI2
#undef KVA_HI4
#undef KVB_HI1
#undef KVB_HI2
#undef KVC_HI1
#undef KVC_HI2
#undef KVA_R8X
#undef KVA_R8Y
#undef KVA_R4X
#undef KVA_R4Y
#undef KVA_R2X
#undef KVA_R2Y
#undef KVA_R1X
#undef KVA_R1Y
#undef KVA_FA
#undef KVA_FB
#undef KVB_R4X
#undef KVB_R4Y
#undef KVB_R2X
#undef KVB_R2Y
#undef KVB_R1X
#undef KVB_R1Y
#undef KVB_FA
#undef KVB_FB
#undef KVC_R4X
#undef KVC_R4Y
#undef KVC_R2X
#undef KVC_R2Y
#undef KVC_R1X
#undef KVC_R1Y
#undef KVC_FA
#undef KVC_FB
#undef KVC_PX1
#undef KVC_PX2
#undef KVC_PX3
#undef KVC_PX7
#undef KVC_BL1
#undef KVC_BL2
#undef KVC_BL4
#undef KVA_F1
#undef KVA_F2
#undef KVAV_T
#undef KVBV_T
#undef KVAV_LD
#undef KVAV_ST
#undef KVB_LD
#undef KVB_ST
#undef KVBV_LD
#undef KVBV_ST
#undef KVAV_PX1
#undef KVAV_PX3
#undef KVAV_BL1
#undef KVAV_BL2
#undef KVBV_PX1
#undef KVBV_BL1
#undef KVAV_R2X
#undef KVAV_R2Y
#undef KVAV_R1X
#undef KVAV_R1Y
#undef KVAV_FA
#undef KVAV_FB
#undef KVBV_R1X
#undef KVBV_R1Y
#undef KVBV_FA
#undef KVBV_FB
#undef KVAV_PX2
#undef KVAV_R8X
#undef KVAV_R8Y
#undef KVAV_R4X
#undef KVAV_R4Y
#undef KVBV_R4X
#undef KVBV_R4Y
#undef KVBV_R2X
#undef KVBV_R2Y
#undef KVAV_PX4
#undef KVAV_PX7
#undef KVAV_PX15
#undef KVAV_BL4
#undef KVAV_BL8
#undef KVBV_PX2
#undef KVBV_PX3
#undef KVBV_PX7
#undef KVBV_BL2
#undef KVBV_BL4
#endif /* KV_BACKEND != 1 */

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

#if (KV_BACKEND == 2 || KV_BACKEND == 3) && TTSORT_MAX_STACK_BYTES >= 4096
/* Pairs of 32-bit words sort as 64-bit words with the key in the high half. Up to KV_PACK_MAX
 * pairs go through a stack buffer and the backend's int64 sort, then back, and the buffer is
 * wiped. The order pairs enter the buffer in does not matter, so packing is one interleave.
 * Packed words are totally ordered and the int64 sort may pad with INT64_MAX: a pad and a real
 * pair with that value are the same word. Keys map to signed order by k ^= sign(k) & flt,
 * k ^= xm on the way in, and by the inverse on the way out. */
/* At -Os GCC spills registers deep inside the longer int64 sorts, out of reach of the wipes, so
 * the packed blocks are shorter there. */
#if KV_BACKEND == 3 && defined(__OPTIMIZE_SIZE__)
#define KV_PACK_MAX   256
#elif KV_BACKEND == 3 && TTSORT_MAX_STACK_BYTES >= 32768
#define KV_PACK_MAX   2048
#elif TTSORT_MAX_STACK_BYTES >= 32768 && !defined(__OPTIMIZE_SIZE__)
#define KV_PACK_MAX   4096
#elif TTSORT_MAX_STACK_BYTES >= 8192
#define KV_PACK_MAX   512
#else
#define KV_PACK_MAX   256
#endif
#if KV_PACK_MAX > 512
#define KV_PACK_MID   512
#else
#define KV_PACK_MID   KV_PACK_MAX
#endif
#define KV_PACK_SMALL 128

KV_AINLINE void KV_FN(kv32_pack)(int64_t *buf, const uint32_t *k, const uint32_t *v, long long n,
                                 uint32_t flt, uint32_t xm) {
    long long i = 0;
    const __m256i vf = _mm256_set1_epi32((int32_t)(flt >> 1)), vx = _mm256_set1_epi32((int32_t)xm);
    const __m128i xf = _mm256_castsi256_si128(vf), xx = _mm256_castsi256_si128(vx);
#if KV_BACKEND == 3
    const __m512i zf = _mm512_broadcastd_epi32(xf), zx = _mm512_broadcastd_epi32(xx);
    for (; i + 16 <= n; i += 16) {
        __m512i a = _mm512_loadu_si512((const void *)(k + i)), b = _mm512_loadu_si512((const void *)(v + i));
        a = _mm512_xor_si512(a, _mm512_and_si512(_mm512_srai_epi32(a, 31), zf));
        a = _mm512_xor_si512(a, zx);
        _mm512_storeu_si512((void *)(buf + i), _mm512_unpacklo_epi32(b, a));
        _mm512_storeu_si512((void *)(buf + i + 8), _mm512_unpackhi_epi32(b, a));
    }
#endif
    for (; i + 8 <= n; i += 8) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(const void *)(k + i));
        __m256i b = _mm256_loadu_si256((const __m256i *)(const void *)(v + i));
        a = _mm256_xor_si256(a, _mm256_and_si256(_mm256_srai_epi32(a, 31), vf));
        a = _mm256_xor_si256(a, vx);
        _mm256_storeu_si256((__m256i *)(void *)(buf + i), _mm256_unpacklo_epi32(b, a));
        _mm256_storeu_si256((__m256i *)(void *)(buf + i + 4), _mm256_unpackhi_epi32(b, a));
    }
    if (i + 4 <= n) {
        __m128i a = _mm_loadu_si128((const __m128i *)(const void *)(k + i));
        __m128i b = _mm_loadu_si128((const __m128i *)(const void *)(v + i));
        a = _mm_xor_si128(a, _mm_and_si128(_mm_srai_epi32(a, 31), xf));
        a = _mm_xor_si128(a, xx);
        _mm_storeu_si128((__m128i *)(void *)(buf + i), _mm_unpacklo_epi32(b, a));
        _mm_storeu_si128((__m128i *)(void *)(buf + i + 2), _mm_unpackhi_epi32(b, a));
        i += 4;
    }
    TTSORT_NOVEC
    for (; i < n; i++) {
        uint32_t a = k[i], s = (0u - (a >> 31)) ^ ttsort_optblocker_32;
        a ^= (s & (flt >> 1)) ^ xm;
        buf[i] = (int64_t)(((uint64_t)a << 32) | v[i]);
    }
}

KV_AINLINE void KV_FN(kv32_unpack)(const int64_t *buf, uint32_t *k, uint32_t *v, long long n,
                                   uint32_t flt, uint32_t xm) {
    long long i = 0;
    const __m256i vf = _mm256_set1_epi32((int32_t)(flt >> 1)), vx = _mm256_set1_epi32((int32_t)xm);
    const __m128i xf = _mm256_castsi256_si128(vf), xx = _mm256_castsi256_si128(vx);
    const __m256i lo = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7), hi = _mm256_setr_epi32(1, 3, 5, 7, 0, 2, 4, 6);
#if KV_BACKEND == 3
    const __m512i zf = _mm512_broadcastd_epi32(xf), zx = _mm512_broadcastd_epi32(xx);
    const __m512i ev = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i od = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    for (; i + 16 <= n; i += 16) {
        __m512i p = _mm512_loadu_si512((const void *)(buf + i)), q = _mm512_loadu_si512((const void *)(buf + i + 8));
        __m512i a = _mm512_xor_si512(_mm512_permutex2var_epi32(p, od, q), zx);
        a = _mm512_xor_si512(a, _mm512_and_si512(_mm512_srai_epi32(a, 31), zf));
        _mm512_storeu_si512((void *)(k + i), a);
        _mm512_storeu_si512((void *)(v + i), _mm512_permutex2var_epi32(p, ev, q));
    }
#endif
    for (; i + 8 <= n; i += 8) {
        __m256i p = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i));
        __m256i q = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i + 4));
        p = _mm256_permutevar8x32_epi32(p, lo);
        q = _mm256_permutevar8x32_epi32(q, hi);
        __m256i a = _mm256_xor_si256(_mm256_permute2x128_si256(p, q, 0x21), vx);
        a = _mm256_xor_si256(a, _mm256_and_si256(_mm256_srai_epi32(a, 31), vf));
        _mm256_storeu_si256((__m256i *)(void *)(k + i), a);
        _mm256_storeu_si256((__m256i *)(void *)(v + i), _mm256_blend_epi32(p, q, 0xF0));
    }
    if (i + 4 <= n) {
        __m128i p = _mm_shuffle_epi32(_mm_loadu_si128((const __m128i *)(const void *)(buf + i)), 0xD8);
        __m128i q = _mm_shuffle_epi32(_mm_loadu_si128((const __m128i *)(const void *)(buf + i + 2)), 0xD8);
        __m128i a = _mm_xor_si128(_mm_unpackhi_epi64(p, q), xx);
        a = _mm_xor_si128(a, _mm_and_si128(_mm_srai_epi32(a, 31), xf));
        _mm_storeu_si128((__m128i *)(void *)(k + i), a);
        _mm_storeu_si128((__m128i *)(void *)(v + i), _mm_unpacklo_epi64(p, q));
        i += 4;
    }
    TTSORT_NOVEC
    for (; i < n; i++) {
        uint64_t p = (uint64_t)buf[i];
        uint32_t a = (uint32_t)(p >> 32) ^ xm, s = (0u - (a >> 31)) ^ ttsort_optblocker_32;
        k[i] = a ^ (s & (flt >> 1));
        v[i] = (uint32_t)p;
    }
}

/* Zero a fixed span below the caller's frame, where the int64 kernels spill. SKIP leaves the
 * bytes nearest the caller alone: above 128 words the int64 sort runs its kernels below a buffer
 * of its own, which it wipes. */
#define KV_DEF_PACK_WIPE(NAME, SPAN, SKIP) \
TTSORT_NOINLINE static void KV_FN(NAME)(void) { \
    unsigned char below[(SPAN) + (SKIP)]; \
    ttsort_secure_zero(below, (SPAN)); \
}
KV_DEF_PACK_WIPE(kv32_wipe_near, 1024, 0)
#if KV_BACKEND == 2 && TTSORT_MAX_STACK_BYTES >= 8192
KV_DEF_PACK_WIPE(kv32_wipe_mid, 2048, 2048)
KV_DEF_PACK_WIPE(kv32_wipe_deep, 1536, 4096)
KV_DEF_PACK_WIPE(kv32_wipe_padded, 3328, 4096)
/* After an int64 sort of n words with room for cap. Its last run of up to 255 words may be
 * padded to 64, 128, 192, or 256 in a second buffer, which moves the spills further down. */
KV_AINLINE void KV_FN(kv32_wipe_below)(long long n, long long cap) {
    const long long r = n & 255;
    if ((r > 48 && r < 64) || (r > 112 && r < 128) || r > 176) KV_FN(kv32_wipe_mid)();
#ifndef __OPTIMIZE_SIZE__
    if (cap <= 128) return;
#else
    (void)cap;
#endif
    if (r > 176) KV_FN(kv32_wipe_padded)();
    else         KV_FN(kv32_wipe_deep)();
}
#define KV_PACK_WIPE_DEEP(n, cap) KV_FN(kv32_wipe_below)((n), (cap))
#else
#define KV_PACK_WIPE_DEEP(n, cap) ((void)0)
#endif
#undef KV_DEF_PACK_WIPE

/* The int64 sort is fastest at 2^k and 3 * 2^k words. From about 7/8 of such a length up, or 3712
 * for 4096, it is cheaper to pad to it. */
KV_AINLINE long long KV_FN(kv32_pad)(int64_t *buf, long long n, long long cap) {
    long long p = 512, i;
    if (n < 440 || cap < 512) return n;
    if (n > 512) {
        while (p < n) p <<= 1;
        if (n <= p - (p >> 2)) p -= p >> 2;
        if (n < p - (p >= 4096 ? 384 : p >> 3)) return n;
    }
    for (i = p; i - 4 >= n; i -= 4)
        _mm256_storeu_si256((__m256i *)(void *)(buf + i - 4), _mm256_set1_epi64x(INT64_MAX));
    TTSORT_NOVEC
    for (; i > n; i--) buf[i - 1] = INT64_MAX;
    return p;
}

#define KV_DEF_PACKED(NAME, CAP) \
TTSORT_NOINLINE static void KV_FN(NAME)(uint32_t *k, uint32_t *v, long long n, uint32_t flt, uint32_t xm) { \
    TTSORT_ALIGN64 int64_t buf[CAP]; \
    KV_FN(kv32_pack)(buf, k, v, n, flt, xm); \
    const long long p = KV_FN(kv32_pad)(buf, n, (CAP)); \
    KV_SORT_INT64(buf, p); \
    KV_FN(kv32_unpack)(buf, k, v, n, flt, xm); \
    ttsort_secure_zero(buf, (size_t)p * sizeof *buf); \
    if (n > 32) KV_FN(kv32_wipe_near)(); \
    KV_PACK_WIPE_DEEP(n, CAP); \
}
KV_DEF_PACKED(kv32_packed_small, KV_PACK_SMALL)
KV_DEF_PACKED(kv32_packed_mid, KV_PACK_MID)
#if KV_PACK_MAX > KV_PACK_MID
KV_DEF_PACKED(kv32_packed_large, KV_PACK_MAX)
#endif
#undef KV_DEF_PACKED

/* 2 <= n <= KV_PACK_MAX. */
KV_AINLINE void KV_FN(kv32_packed)(uint32_t *k, uint32_t *v, long long n, uint32_t flt, uint32_t xm) {
    if (n <= KV_PACK_SMALL) { KV_FN(kv32_packed_small)(k, v, n, flt, xm); return; }
#if KV_PACK_MAX > KV_PACK_MID
    if (n > KV_PACK_MID) { KV_FN(kv32_packed_large)(k, v, n, flt, xm); return; }
#endif
    KV_FN(kv32_packed_mid)(k, v, n, flt, xm);
}

/* Descending when down is set. n is a power of two. */
static void KV_FN(kv32_big_pow2)(int32_t *k, uint32_t *v, long long n, int down) {
    if (n <= KV_PACK_MAX) {
        if (n > 1) KV_FN(kv32_packed)((uint32_t *)k, v, n, 0u, down ? 0xFFFFFFFFu : 0u);
        return;
    }
#if KV_BACKEND == 2
    if (n <= 4096) { KV_FN(kv32_sort_pow2)(k, v, n, down); return; }
#endif
    const long long q = n >> 1;
    KV_FN(kv32_big_pow2)(k, v, q, 0);
    KV_FN(kv32_big_pow2)(k + q, v + q, q, 1);
    KV_FN(kv32_v_pow2)(k, v, n, down);
}

static void KV_FN(kv32_big_any)(int32_t *k, uint32_t *v, long long n) {
    if (n <= KV_PACK_MAX) {
        if (n > 1) KV_FN(kv32_packed)((uint32_t *)k, v, n, 0u, 0u);
        return;
    }
    if (!(n & (n - 1))) { KV_FN(kv32_big_pow2)(k, v, n, 0); return; }
    long long q = KV_PACK_MAX >> 1;
    while (q < n - q) q <<= 1;
    KV_FN(kv32_big_pow2)(k, v, q, 1);
    KV_FN(kv32_big_any)(k + q, v + q, n - q);
    KV_FN(kv32_v_any)(k, v, q, n);
}

#define KV_DEF_WRAP32(NAME, KTY, PRE, POST, FLT, XM) \
void KV_FN(NAME)(KTY *keys, uint32_t *vals, long long n) { \
    if (n <= 1) return; \
    if (n <= KV_PACK_MAX) { KV_FN(kv32_packed)((uint32_t *)(void *)keys, vals, n, (FLT), (XM)); return; } \
    PRE; \
    KV_FN(kv32_big_any)((int32_t *)(void *)keys, vals, n); \
    ttsort_wipe_spills_4096(); \
    POST; \
}
#define KV_XOR32(m) KV_FN(kv_xor_u32)((uint32_t *)(void *)keys, n, (m))
KV_DEF_WRAP32(kv_i32_u32,      int32_t,  (void)0, (void)0, 0u, 0u)
KV_DEF_WRAP32(kv_i32_u32_down, int32_t,  KV_XOR32(0xFFFFFFFFu), KV_XOR32(0xFFFFFFFFu), 0u, 0xFFFFFFFFu)
KV_DEF_WRAP32(kv_u32_u32,      uint32_t, KV_XOR32(0x80000000u), KV_XOR32(0x80000000u), 0u, 0x80000000u)
KV_DEF_WRAP32(kv_u32_u32_down, uint32_t, KV_XOR32(0x7FFFFFFFu), KV_XOR32(0x7FFFFFFFu), 0u, 0x7FFFFFFFu)
KV_DEF_WRAP32(kv_f32_u32,      float,    KV_FN(kv_flip_f32)(keys, n), KV_FN(kv_flip_f32)(keys, n), 0xFFFFFFFFu, 0u)
KV_DEF_WRAP32(kv_f32_u32_down, float,    KV_FN(kv_flip_f32_down_in)(keys, n), KV_FN(kv_flip_f32_down_out)(keys, n), 0xFFFFFFFFu, 0xFFFFFFFFu)
#undef KV_XOR32
#undef KV_DEF_WRAP32
#undef KV_PACK_MAX
#undef KV_PACK_SMALL
#undef KV_PACK_MID
#else
void KV_FN(kv_i32_u32)(int32_t *keys, uint32_t *vals, long long n) { KV_FN(kv32_sort_any)(keys, vals, n); }
KV_DEF_WRAP_XOR (kv_i32_u32_down, int32_t,  uint32_t, int32_t, kv_xor_u32, uint32_t, 0xFFFFFFFFu, kv32)
KV_DEF_WRAP_XOR (kv_u32_u32,      uint32_t, uint32_t, int32_t, kv_xor_u32, uint32_t, 0x80000000u, kv32)
KV_DEF_WRAP_XOR (kv_u32_u32_down, uint32_t, uint32_t, int32_t, kv_xor_u32, uint32_t, 0x7FFFFFFFu, kv32)
KV_DEF_WRAP_FLIP(kv_f32_u32,      float,    uint32_t, int32_t, kv_flip_f32,         kv_flip_f32,          kv32)
KV_DEF_WRAP_FLIP(kv_f32_u32_down, float,    uint32_t, int32_t, kv_flip_f32_down_in, kv_flip_f32_down_out, kv32)
#endif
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

/* Pack 2 * KV64_L pairs into two vectors. Element order within the pair is unspecified. */
KV_AINLINE void KV_FN(pack32_vload2)(const uint32_t *keys, const uint32_t *vals, long long off,
                                     KV64_FMVEC vfm, KV64_VEC vx, KV64_VEC *r0, KV64_VEC *r1) {
#if KV_BACKEND == 3
    const __m512i f = _mm512_broadcast_i64x4(vfm);
    __m512i k = _mm512_loadu_si512((const void *)(keys + off));
    k = _mm512_xor_si512(k, _mm512_and_si512(_mm512_srli_epi32(_mm512_srai_epi32(k, 31), 1), f));
    __m512i v = vals ? _mm512_loadu_si512((const void *)(vals + off))
        : _mm512_add_epi32(_mm512_set1_epi32((int32_t)off),
                           _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
    *r0 = _mm512_xor_si512(_mm512_unpacklo_epi32(v, k), vx);
    *r1 = _mm512_xor_si512(_mm512_unpackhi_epi32(v, k), vx);
#elif KV_BACKEND == 2
    const __m256i f = _mm256_broadcastsi128_si256(vfm);
    __m256i k = _mm256_loadu_si256((const __m256i *)(const void *)(keys + off));
    k = _mm256_xor_si256(k, _mm256_and_si256(_mm256_srli_epi32(_mm256_srai_epi32(k, 31), 1), f));
    __m256i v = vals ? _mm256_loadu_si256((const __m256i *)(const void *)(vals + off))
        : _mm256_add_epi32(_mm256_set1_epi32((int32_t)off), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    *r0 = _mm256_xor_si256(_mm256_unpacklo_epi32(v, k), vx);
    *r1 = _mm256_xor_si256(_mm256_unpackhi_epi32(v, k), vx);
#else
    *r0 = KV_FN(pack32_vload)(keys, vals, off, vfm, vx);
    *r1 = KV_FN(pack32_vload)(keys, vals, off + KV64_L, vfm, vx);
#endif
}
#define PK64_LOAD4(k, v, off, fm, vx, r) \
    KV64_VEC r##0, r##1, r##2, r##3; \
    KV_FN(pack32_vload2)((k), (v), (off) + 0 * KV64_L, (fm), (vx), &r##0, &r##1); \
    KV_FN(pack32_vload2)((k), (v), (off) + 2 * KV64_L, (fm), (vx), &r##2, &r##3)
#define PK64_LOAD8(k, v, off, fm, vx, r) \
    PK64_LOAD4((k), (v), (off), (fm), (vx), r); \
    KV64_VEC r##4, r##5, r##6, r##7; \
    KV_FN(pack32_vload2)((k), (v), (off) + 4 * KV64_L, (fm), (vx), &r##4, &r##5); \
    KV_FN(pack32_vload2)((k), (v), (off) + 6 * KV64_L, (fm), (vx), &r##6, &r##7)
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
    for (; i + 2 * KV64_L <= len; i += 2 * KV64_L) {
        KV64_VEC a, b;
        KV_FN(pack32_vload2)(keys, vals, off + i, vfm, vx, &a, &b);
        KV64_ST(dst + i, a); KV64_ST(dst + i + KV64_L, b);
    }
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
#if KV_BACKEND != 3 || TTSORT_MAX_STACK_BYTES < 4096
TTSORT_NOINLINE static void KV_FN(pk64_v8_mem)(int64_t *p, int desc) {
    KV64_LD8(KV64_LD, KV64_VEC, p, v);
    if (!desc) KV_NET_V8(PK64_MM2, v);
    else       KV_NET_V8_DESC(PK64_MM2, v);
    KV64_ST8(KV64_ST, p, v);
}
#endif

TTSORT_NOINLINE static void KV_FN(pk64_pack8_sort)(const uint32_t *keys, const uint32_t *vals,
                                                   long long off, KV64_FMVEC vfm, KV64_VEC vx,
                                                   int64_t *dst) {
    PK64_LOAD8(keys, vals, off, vfm, vx, v);
    KV_NET_SORT8(PK64_MM2, v);
    KV64_ST8(KV64_ST, dst, v);
}

#if TTSORT_MAX_STACK_BYTES < 4096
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
#endif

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
            PK64_LOAD4(keys, vals, i, vfm, vx, b);
            PK64_VMIN(a0, b0); PK64_VMIN(a1, b1); PK64_VMIN(a2, b2); PK64_VMIN(a3, b3);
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
#if KV_BACKEND == 2
    if (n >= 64 * KV64_L) {
        TTSORT_ALIGN64 int64_t blk[20 * KV64_L];
        for (; i + 16 * KV64_L <= n; i += 16 * KV64_L) {
            KV_FN(pk32_pack_range)(keys, vals, i, 16 * KV64_L, fmask, xormask, blk);
            KV_FN(int64_topk_rows8_fold16)(buf, blk, blk + 16 * KV64_L);
        }
        ttsort_secure_zero(blk, sizeof blk);
    }
#endif
    for (; i + 8 * KV64_L <= n; i += 8 * KV64_L) {
        int64_t *blk = buf + 8 * KV64_L;
        KV_FN(pk64_pack8_sort)(keys, vals, i, vfm, vx, blk);
        KV_FN(pk64_vmin8_rev_mem)(buf, blk);
        KV_FN(pk64_v8_mem)(buf, 0);
    }
#endif
    KV_FN(pk32_finish)(buf, 8 * KV64_L, keys, vals, i, n, k, ok, ov32, ov64, fmask, xormask);
    ttsort_secure_zero(buf, sizeof buf);
#if KV_BACKEND == 2 && TTSORT_MAX_STACK_BYTES >= 4096
    KV_FN(kv32_wipe_near)();
#elif KV_BACKEND == 2
    ttsort_wipe_spills_1024();
#endif
}

#if TTSORT_MAX_STACK_BYTES < 4096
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
#else
/* Row count of the column-wise streams. Each column keeps its own k smallest elements. */
#if KV_BACKEND == 2 && TTSORT_MAX_STACK_BYTES >= 32768
#define KV_PK32_ROWS 256
#elif (KV_BACKEND == 2 && TTSORT_MAX_STACK_BYTES >= 16384) || (KV_BACKEND == 3 && TTSORT_MAX_STACK_BYTES >= 32768)
#define KV_PK32_ROWS 128
#elif (KV_BACKEND == 2 && TTSORT_MAX_STACK_BYTES >= 8192) || (KV_BACKEND == 3 && TTSORT_MAX_STACK_BYTES >= 16384)
#define KV_PK32_ROWS 64
#elif TTSORT_MAX_STACK_BYTES >= 8192
#define KV_PK32_ROWS 32
#else
#define KV_PK32_ROWS 16
#endif
/* k <= rows: fold blocks of rows * W packed elements into a sorted-column accumulator. */
TTSORT_NOINLINE static void KV_FN(topk_pk32_rows)(const uint32_t *keys, const uint32_t *vals,
                                                  long long n, long long k, uint32_t *ok,
                                                  uint32_t *ov32, uint64_t *ov64,
                                                  uint32_t fmask, uint64_t xormask, int rows) {
    TTSORT_ALIGN64 int64_t buf[2 * KV_PK32_ROWS * KV64_L];
    const long long B = (long long)rows * KV64_L;
    if (n <= B) {
        KV_FN(pk32_finish)(buf, 0, keys, vals, 0, n, k, ok, ov32, ov64, fmask, xormask);
        ttsort_secure_zero(buf, (size_t)n * sizeof *buf);
        return;
    }
    int64_t *acc = buf, *blk = buf + B;
    KV_FN(pk32_pack_range)(keys, vals, 0, B, fmask, xormask, acc);
    KV_FN(int64_topk_rows_init)(acc, rows);
    long long pos = B;
    for (; pos + B <= n; pos += B) {
        KV_FN(pk32_pack_range)(keys, vals, pos, B, fmask, xormask, blk);
        KV_FN(int64_topk_rows_fold)(acc, blk, rows);
    }
    if (pos < n) {
        KV_FN(pk32_pack_range)(keys, vals, pos, n - pos, fmask, xormask, blk);
        TTSORT_NOVEC
        for (long long i = n - pos; i < B; i++) blk[i] = INT64_MAX;
        KV_FN(int64_topk_rows_fold)(acc, blk, rows);
    }
    KV_SORT_INT64(acc, B);
    KV_FN(unpack32_out)(acc, k, ok, ov32, ov64, fmask, xormask);
    ttsort_secure_zero(buf, (size_t)(2 * B) * sizeof *buf);
    ttsort_wipe_spills_2048();
#ifdef KV_PACK_WIPE_DEEP
    KV_PACK_WIPE_DEEP(B, B);
#endif
}
#endif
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
#if KV_BACKEND != 1
    if (B >= 64) {
        for (; pos + B <= n; pos += B) {
            KV_FN(pk32_pack_range)(keys, vals, pos, B, fmask, xormask, blk);
            KV_FN(int64_topk_block_fold)(acc, blk, B);
        }
    }
#endif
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

#if KV_BACKEND != 1 && TTSORT_MAX_STACK_BYTES >= 8192
/* The row-wise paths keep their work on the stack. They still clear the scratch a caller passes
 * for k above 32, as ttsort.h promises. need excludes the 7 bytes of alignment headroom. */
KV_AINLINE void KV_FN(topk_clear_scratch)(void *scratch, size_t scratch_bytes, size_t need) {
    ttsort_secure_zero(scratch, scratch_bytes < need + 7u ? scratch_bytes : need + 7u);
}
#endif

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
#if TTSORT_MAX_STACK_BYTES < 4096
    if (k <= 16) { KV_FN(topk_pk32_k16)(keys, vals, n, k, ok, ov32, ov64, fmask, xormask); return; }
#else
    if (k <= 16) { KV_FN(topk_pk32_rows)(keys, vals, n, k, ok, ov32, ov64, fmask, xormask, 16); return; }
#if KV_PK32_ROWS >= 32
    if (k <= 32) { KV_FN(topk_pk32_rows)(keys, vals, n, k, ok, ov32, ov64, fmask, xormask, 32); return; }
#endif
#if KV_PK32_ROWS >= 64
    for (int rows = 64; rows <= KV_PK32_ROWS; rows <<= 1) {
        if (k > rows) continue;
        if (n <= (KV_BACKEND == 3 && rows == 64 ? 64 * KV64_L : 4 * rows * KV64_L - 1)) break;
        KV_FN(topk_pk32_rows)(keys, vals, n, k, ok, ov32, ov64, fmask, xormask, rows);
        KV_FN(topk_clear_scratch)(scratch, scratch_bytes, (size_t)(rows << 1) * sizeof(int64_t));
        return;
    }
#endif
#endif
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

#if KV_BACKEND != 1 && TTSORT_MAX_STACK_BYTES >= (KV_BACKEND == 3 ? 16384 : 8192)
/* The accumulator holds up to KV_U64_ROWS rows and an incoming block up to KV_U64_BLK_ROWS. */
#if TTSORT_MAX_STACK_BYTES < 16384
#define KV_U64_ROWS     32
#define KV_U64_BLK_ROWS 32
#elif KV_BACKEND == 2 && TTSORT_MAX_STACK_BYTES >= 32768
#define KV_U64_ROWS     256
#define KV_U64_BLK_ROWS 128
#elif KV_BACKEND == 3 && TTSORT_MAX_STACK_BYTES >= 32768
#define KV_U64_ROWS     128
#define KV_U64_BLK_ROWS 64
#else
#define KV_U64_ROWS     64
#define KV_U64_BLK_ROWS 64
#endif
/* Accumulators a stream must span before the column-wise path pays for its larger final sort. */
#define KV_U64_ROWS_MIN(rows) ((rows) > KV_U64_BLK_ROWS ? 4 : 2)
/* k <= rows: every column keeps its own k smallest pairs. Blocks are sorted by column with
 * the vertical core and folded into the accumulator with one bitonic column merge. */
TTSORT_NOINLINE static void KV_FN(topk_u64_rows)(const void *keys, const uint64_t *vals,
                                                 long long n, long long k, void *ok, uint64_t *ov,
                                                 int key_mode, uint64_t xormask, long long rows) {
    TTSORT_ALIGN64 int64_t bk[(KV_U64_ROWS + KV_U64_BLK_ROWS) * KV64_L];
    TTSORT_ALIGN64 uint64_t bv[(KV_U64_ROWS + KV_U64_BLK_ROWS) * KV64_L];
    const long long blk_rows = rows < KV_U64_BLK_ROWS ? rows : KV_U64_BLK_ROWS;
    const long long B = rows * KV64_L, C = blk_rows * KV64_L;
    const uintptr_t vd = (uintptr_t)bv - (uintptr_t)bk;
    KV_FN(u64_load_range)(keys, vals, 0, B, key_mode, xormask, bk, bv);
    KV_FN(kv64_vpm_vsort)(bk, vd, rows);
    long long pos = B;
    for (; pos + C <= n; pos += C) {
        KV_FN(u64_load_range)(keys, vals, pos, C, key_mode, xormask, bk + B, bv + B);
        KV_FN(kv64_vpm_vsort)(bk + B, vd, blk_rows);
        for (long long i = B - C, j = B + C - KV64_L; i < B; i += KV64_L, j -= KV64_L) {
            KV64_VEC k0 = KV64_LD(bk + i); KV64_VVEC v0 = KV64_VLD(bv + i);
            KV_FN(kv64_vmin)(&k0, &v0, KV64_LD(bk + j), KV64_VLD(bv + j));
            KV64_ST(bk + i, k0); KV64_VST(bv + i, v0);
        }
        KV_FN(kv64_vmerge_up)(bk, vd, rows);
    }
    KV_FN(u64_finish)(bk, bv, B, keys, vals, pos, n, k, ok, ov, key_mode, xormask);
    ttsort_secure_zero(bk, (size_t)(B + C) * sizeof *bk);
    ttsort_secure_zero(bv, (size_t)(B + C) * sizeof *bv);
    ttsort_wipe_spills_2048();
}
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
    ttsort_wipe_spills_2048();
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
#ifdef KV_U64_ROWS
    if (k <= 16 && n >= 32 * KV64_L) { KV_FN(topk_u64_rows)(keys, vals, n, k, ok, ov, key_mode, xormask, 16); return; }
#endif
    if (k <= 16) { KV_FN(topk_u64_k16)(keys, vals, n, k, ok, ov, key_mode, xormask); return; }
#endif
#endif
#ifdef KV_U64_ROWS
    for (long long rows = 32; rows <= KV_U64_ROWS; rows <<= 1) {
        if (k <= rows && n >= KV_U64_ROWS_MIN(rows) * rows * KV64_L) {
            KV_FN(topk_u64_rows)(keys, vals, n, k, ok, ov, key_mode, xormask, rows);
            if (k > 32) KV_FN(topk_clear_scratch)(scratch, scratch_bytes, (size_t)(rows << 1) * 2u * sizeof(int64_t));
            return;
        }
    }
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

/* 32-bit keys with n <= 2^32 pack (key << 32) | index into out_idx, sort the packed
 * int64 values in place, and mask the keys back off. No key copy or scratch is needed,
 * and packed values are distinct, so the order is total. A 32-bit arithmetic shift of a
 * packed key yields the float sign mask in the high half only. */
#if KV_BACKEND == 3
#define KV_AP_LANES      8
#define KV_AP_VEC        __m512i
#define KV_AP_SET1(c)    _mm512_set1_epi64((int64_t)(c))
#define KV_AP_IOTA()     _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7)
#define KV_AP_KEYS(p)    _mm512_slli_epi64(_mm512_cvtepu32_epi64(_mm256_loadu_si256((const __m256i *)(p))), 32)
#define KV_AP_LD(p)      _mm512_loadu_si512((const void *)(p))
#define KV_AP_ST(p, v)   _mm512_storeu_si512((void *)(p), (v))
#define KV_AP_SIGN(v)    _mm512_srai_epi32((v), 31)
#define KV_AP_AND        _mm512_and_si512
#define KV_AP_XOR        _mm512_xor_si512
#define KV_AP_ADD        _mm512_add_epi64
#elif KV_BACKEND == 2
#define KV_AP_LANES      4
#define KV_AP_VEC        __m256i
#define KV_AP_SET1(c)    _mm256_set1_epi64x((int64_t)(c))
#define KV_AP_IOTA()     _mm256_setr_epi64x(0, 1, 2, 3)
#define KV_AP_KEYS(p)    _mm256_slli_epi64(_mm256_cvtepu32_epi64(_mm_loadu_si128((const __m128i *)(p))), 32)
#define KV_AP_LD(p)      _mm256_loadu_si256((const __m256i *)(p))
#define KV_AP_ST(p, v)   _mm256_storeu_si256((__m256i *)(p), (v))
#define KV_AP_SIGN(v)    _mm256_srai_epi32((v), 31)
#define KV_AP_AND        _mm256_and_si256
#define KV_AP_XOR        _mm256_xor_si256
#define KV_AP_ADD        _mm256_add_epi64
#elif KV_BACKEND == 5
#define KV_AP_LANES      2
#define KV_AP_VEC        __m128i
#define KV_AP_SET1(c)    _mm_set1_epi64x((int64_t)(c))
#define KV_AP_IOTA()     _mm_set_epi64x(1LL, 0LL)
#define KV_AP_KEYS(p)    _mm_unpacklo_epi32(_mm_setzero_si128(), _mm_loadl_epi64((const __m128i *)(p)))
#define KV_AP_LD(p)      _mm_loadu_si128((const __m128i *)(p))
#define KV_AP_ST(p, v)   _mm_storeu_si128((__m128i *)(p), (v))
#define KV_AP_SIGN(v)    _mm_srai_epi32((v), 31)
#define KV_AP_AND        _mm_and_si128
#define KV_AP_XOR        _mm_xor_si128
#define KV_AP_ADD        _mm_add_epi64
#elif KV_BACKEND == 4
#define KV_AP_LANES      2
#define KV_AP_VEC        uint64x2_t
#define KV_AP_SET1(c)    vdupq_n_u64((uint64_t)(c))
#define KV_AP_IOTA()     vcombine_u64(vcreate_u64(0ULL), vcreate_u64(1ULL))
#define KV_AP_KEYS(p)    vshlq_n_u64(vmovl_u32(vld1_u32(p)), 32)
#define KV_AP_LD(p)      vld1q_u64(p)
#define KV_AP_ST(p, v)   vst1q_u64((p), (v))
#define KV_AP_SIGN(v)    vreinterpretq_u64_s32(vshrq_n_s32(vreinterpretq_s32_u64(v), 31))
#define KV_AP_AND        vandq_u64
#define KV_AP_XOR        veorq_u64
#define KV_AP_ADD        vaddq_u64
#elif KV_BACKEND == 6
#define KV_AP_LANES      2
#define KV_AP_VEC        v128_t
#define KV_AP_SET1(c)    wasm_u64x2_splat((uint64_t)(c))
#define KV_AP_IOTA()     wasm_u64x2_make(0ULL, 1ULL)
#define KV_AP_KEYS(p)    wasm_i64x2_shl(wasm_u64x2_load32x2(p), 32)
#define KV_AP_LD(p)      wasm_v128_load(p)
#define KV_AP_ST(p, v)   wasm_v128_store((p), (v))
#define KV_AP_SIGN(v)    wasm_i32x4_shr((v), 31)
#define KV_AP_AND        wasm_v128_and
#define KV_AP_XOR        wasm_v128_xor
#define KV_AP_ADD        wasm_i64x2_add
#endif

TTSORT_NOINLINE static void KV_FN(argsort32_packed)(const uint32_t *keys, long long n, uint64_t *out_idx,
                                                    uint64_t sign_mask, uint64_t xor_mask) {
    long long i = 0;
#ifdef KV_AP_LANES
    const KV_AP_VEC vs = KV_AP_SET1(sign_mask), vx = KV_AP_SET1(xor_mask);
    const KV_AP_VEC step = KV_AP_SET1(KV_AP_LANES);
    KV_AP_VEC cur = KV_AP_IOTA();
    for (; i + KV_AP_LANES <= n; i += KV_AP_LANES) {
        KV_AP_VEC v = KV_AP_KEYS(keys + i);
        v = KV_AP_XOR(v, KV_AP_AND(KV_AP_SIGN(v), vs));
        KV_AP_ST(out_idx + i, KV_AP_XOR(KV_AP_XOR(v, vx), cur));
        cur = KV_AP_ADD(cur, step);
    }
#endif
    TTSORT_NOVEC
    for (; i < n; i++) {
        uint64_t v = (uint64_t)keys[i] << 32;
        uint64_t neg = (0ULL - (v >> 63)) ^ ttsort_optblocker_64;
        out_idx[i] = v ^ (neg & sign_mask) ^ xor_mask ^ (uint64_t)i;
    }
    KV_SORT_INT64((int64_t *)out_idx, n);
    i = 0;
#ifdef KV_AP_LANES
    KV_AP_VEC lo32 = KV_AP_SET1(0xFFFFFFFFULL);
#if KV_BACKEND == 3 && (defined(__GNUC__) || defined(__clang__))
    __asm__("" : "+v"(lo32)); /* Keep the AND: Clang otherwise emits a masked load. */
#endif
    for (; i + KV_AP_LANES <= n; i += KV_AP_LANES)
        KV_AP_ST(out_idx + i, KV_AP_AND(KV_AP_LD(out_idx + i), lo32));
#endif
    TTSORT_NOVEC
    for (; i < n; i++) out_idx[i] &= 0xFFFFFFFFULL;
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

#define KV_DEF_ARGSORT32(NAME, KTY, MODE, SIGN_MASK, XOR_UP) \
void KV_FN(NAME)(const KTY *keys, long long n, uint64_t *out_idx, \
                 int descending, void *scratch, size_t scratch_bytes) { \
    if ((uint64_t)n <= TTSORT_ARGSORT_PACK_MAX) { \
        /* The keys never reach scratch; wipe the span the two-array path would use. */ \
        size_t used = (size_t)n * sizeof(KTY) + ((0u - (size_t)(uintptr_t)scratch) & 7u); \
        KV_FN(argsort32_packed)((const uint32_t *)keys, n, out_idx, (SIGN_MASK), \
                                (XOR_UP) ^ (descending ? 0xFFFFFFFF00000000ULL : 0ULL)); \
        ttsort_secure_zero(scratch, scratch_bytes < used ? scratch_bytes : used); \
    } else { \
        KV_FN(argsort32_impl)(keys, n, out_idx, (MODE), descending, scratch, scratch_bytes); \
    } \
}

KV_DEF_ARGSORT32(argsort_i32, int32_t,  0, 0ULL, 0ULL)
KV_DEF_ARGSORT32(argsort_u32, uint32_t, 1, 0ULL, 0x8000000000000000ULL)
KV_DEF_ARGSORT32(argsort_f32, float,    2, 0x7FFFFFFF00000000ULL, 0ULL)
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
#undef KV_PACK_WIPE_DEEP
#undef KV_PK32_STACK
#undef KV_U64_STACK
#undef KV_ARGSORT32_STACK
#undef KV_ARGSORT64_STACK
#undef KV_DEF_FLIP_WRAPPERS
#undef KV_DEF_SORT_SIMD
#undef KV_DEF_SORT_CORE
#undef KV_HAS_VTAIL
#undef KV_VT_MM
#undef KV_VT_MERGE
#undef KV_VT_SORT
#undef KV_VT_MM_kv32
#undef KV_VT_MM_kv64
#undef KV_VT_MM_kv3264
#undef KV_VT_MERGE_kv32
#undef KV_VT_MERGE_kv64
#undef KV_VT_MERGE_kv3264
#undef KV_VT_SORT_kv32
#undef KV_VT_SORT_kv64
#undef KV_VT_SORT_kv3264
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
#undef KV_DEF_ARGSORT32
#undef KV_AP_LANES
#undef KV_AP_VEC
#undef KV_AP_SET1
#undef KV_AP_IOTA
#undef KV_AP_KEYS
#undef KV_AP_LD
#undef KV_AP_ST
#undef KV_AP_SIGN
#undef KV_AP_AND
#undef KV_AP_XOR
#undef KV_AP_ADD
#undef KV_PFX
#undef KV_BACKEND
#undef KV_SORT_INT64
#undef KV_VSORT_BYTES
#ifdef KV_PK32_ROWS
#undef KV_PK32_ROWS
#endif
#ifdef KV_U64_ROWS
#undef KV_U64_ROWS
#undef KV_U64_BLK_ROWS
#undef KV_U64_ROWS_MIN
#endif
