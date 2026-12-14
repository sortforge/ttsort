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
 *   KV_PFX         - symbol prefix (avx512, avx2, neon, portable)
 *   KV_BACKEND     - 1 (portable), 2 (avx2), 3 (avx512), 4 (neon)
 *   KV_SORT_INT64  - backend's ttsort_<B>_int64 function
 */

#define KV_CAT2(a, b) a##_##b
#define KV_CAT(a, b)  KV_CAT2(a, b)
#define KV_FN(name)   KV_CAT(ttsort, KV_CAT(KV_PFX, name))

#if defined(__GNUC__) || defined(__clang__)
#define KV_AINLINE      static inline __attribute__((always_inline))
#define KV_NO_PBLEND(v) __asm__("" : "+x"(v))
#define KV_HIDE_COND(c) __asm__("" : "+r"(c))
#else
#define KV_AINLINE      static inline
#define KV_NO_PBLEND(v) ((void)(v))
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
        __m512i m = _mm512_srli_epi32(_mm512_srai_epi32(v, 31), 1);
        v = _mm512_xor_si512(v, m);
        if (post_inv) v = _mm512_xor_si512(v, ones);
        _mm512_storeu_si512((void *)(x + i), v);
    }
#elif KV_BACKEND == 2
    __m256i ones = _mm256_set1_epi32(-1);
    for (; i + 8 <= n; i += 8) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(x + i));
        if (pre_inv) v = _mm256_xor_si256(v, ones);
        __m256i m = _mm256_srli_epi32(_mm256_srai_epi32(v, 31), 1);
        v = _mm256_xor_si256(v, m);
        if (post_inv) v = _mm256_xor_si256(v, ones);
        _mm256_storeu_si256((__m256i *)(x + i), v);
    }
#elif KV_BACKEND == 4
    uint32x4_t ones = vdupq_n_u32(0xFFFFFFFFu);
    for (; i + 4 <= n; i += 4) {
        uint32x4_t u = vld1q_u32((const uint32_t *)(x + i));
        if (pre_inv) u = veorq_u32(u, ones);
        uint32x4_t m = vshrq_n_u32(vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_u32(u), 31)), 1);
        u = veorq_u32(u, m);
        if (post_inv) u = veorq_u32(u, ones);
        vst1q_u32((uint32_t *)(x + i), u);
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

TTSORT_NOINLINE static void KV_FN(kv_flip_f32)(float *x, long long n) {
    KV_FN(kv_flip_f32_impl)(x, n, 0, 0);
}
TTSORT_NOINLINE static void KV_FN(kv_flip_f32_down_in)(float *x, long long n) {
    KV_FN(kv_flip_f32_impl)(x, n, 0, 1);
}
TTSORT_NOINLINE static void KV_FN(kv_flip_f32_down_out)(float *x, long long n) {
    KV_FN(kv_flip_f32_impl)(x, n, 1, 0);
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
#endif
    TTSORT_NOVEC
    for (; i < n; i++) x[i] ^= mask;
}

KV_AINLINE void KV_FN(kv_flip_f64_impl)(double *x, long long n, int pre_inv, int post_inv) {
    long long i = 0;
#if KV_BACKEND == 3
    __m512i ones = _mm512_set1_epi64(-1LL);
    for (; i + 8 <= n; i += 8) {
        __m512i v = _mm512_loadu_si512((const void *)(x + i));
        if (pre_inv) v = _mm512_xor_si512(v, ones);
        __m512i m = _mm512_srli_epi64(_mm512_srai_epi64(v, 63), 1);
        v = _mm512_xor_si512(v, m);
        if (post_inv) v = _mm512_xor_si512(v, ones);
        _mm512_storeu_si512((void *)(x + i), v);
    }
#elif KV_BACKEND == 2
    __m256i zero = _mm256_setzero_si256();
    __m256i ones = _mm256_set1_epi64x(-1LL);
    for (; i + 4 <= n; i += 4) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(x + i));
        if (pre_inv) v = _mm256_xor_si256(v, ones);
        __m256i m = _mm256_srli_epi64(_mm256_cmpgt_epi64(zero, v), 1);
        v = _mm256_xor_si256(v, m);
        if (post_inv) v = _mm256_xor_si256(v, ones);
        _mm256_storeu_si256((__m256i *)(x + i), v);
    }
#elif KV_BACKEND == 4
    uint64x2_t ones = vdupq_n_u64(0xFFFFFFFFFFFFFFFFULL);
    for (; i + 2 <= n; i += 2) {
        uint64x2_t u = vld1q_u64((const uint64_t *)(x + i));
        if (pre_inv) u = veorq_u64(u, ones);
        uint64x2_t m = vshrq_n_u64(vreinterpretq_u64_s64(vshrq_n_s64(vreinterpretq_s64_u64(u), 63)), 1);
        u = veorq_u64(u, m);
        if (post_inv) u = veorq_u64(u, ones);
        vst1q_u64((uint64_t *)(x + i), u);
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

TTSORT_NOINLINE static void KV_FN(kv_flip_f64)(double *x, long long n) {
    KV_FN(kv_flip_f64_impl)(x, n, 0, 0);
}
TTSORT_NOINLINE static void KV_FN(kv_flip_f64_down_in)(double *x, long long n) {
    KV_FN(kv_flip_f64_impl)(x, n, 0, 1);
}
TTSORT_NOINLINE static void KV_FN(kv_flip_f64_down_out)(double *x, long long n) {
    KV_FN(kv_flip_f64_impl)(x, n, 1, 0);
}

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

/* Vector load/store and compare-exchange primitives per backend. */

#if KV_BACKEND == 3
#define KV32_L 16
#define KV64_L 8
#define KV_LD512(p)    _mm512_loadu_si512((const void *)(p))
#define KV_ST512(p, x) _mm512_storeu_si512((void *)(p), (x))
#define KV_LD256(p)    _mm256_loadu_si256((const __m256i *)(p))
#define KV_ST256(p, x) _mm256_storeu_si256((__m256i *)(p), (x))

#if defined(__GNUC__) || defined(__clang__)
#define KV_BARRIER_V512(v) __asm__("" : "+v"(v))
#else
#define KV_BARRIER_V512(v) ((void)(v))
#endif

/* Core 1: (i32, u32). Use mask_blend + register barrier so compilers cannot fold loads
 * into fault-suppressing secret-masked vmovdqu/vmovdqa instructions. */
KV_AINLINE void KV_FN(kv32_mm)(__m512i *ka, __m512i *va, __m512i *kb, __m512i *vb) {
    __m512i a_k = *ka, a_v = *va, b_k = *kb, b_v = *vb;
    KV_BARRIER_V512(a_k); KV_BARRIER_V512(a_v); KV_BARRIER_V512(b_k); KV_BARRIER_V512(b_v);
    __mmask16 m = _mm512_cmpgt_epi32_mask(a_k, b_k);
    *ka = _mm512_mask_blend_epi32(m, a_k, b_k); *kb = _mm512_mask_blend_epi32(m, b_k, a_k);
    *va = _mm512_mask_blend_epi32(m, a_v, b_v); *vb = _mm512_mask_blend_epi32(m, b_v, a_v);
}
KV_AINLINE void KV_FN(kv32_lane_step)(__m512i *k, __m512i *v, __m512i pk, __m512i pv, __mmask16 hi) {
    __mmask16 sw = (__mmask16)((_mm512_cmpgt_epi32_mask(*k, pk) & ~hi) | (_mm512_cmpgt_epi32_mask(pk, *k) & hi));
    *k = _mm512_mask_blend_epi32(sw, *k, pk);
    *v = _mm512_mask_blend_epi32(sw, *v, pv);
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

/* Core 2: (i64, u64) */
KV_AINLINE void KV_FN(kv64_mm)(__m512i *ka, __m512i *va, __m512i *kb, __m512i *vb) {
    __m512i a_k = *ka, a_v = *va, b_k = *kb, b_v = *vb;
    KV_BARRIER_V512(a_k); KV_BARRIER_V512(a_v); KV_BARRIER_V512(b_k); KV_BARRIER_V512(b_v);
    __mmask8 m = _mm512_cmpgt_epi64_mask(a_k, b_k);
    *ka = _mm512_mask_blend_epi64(m, a_k, b_k); *kb = _mm512_mask_blend_epi64(m, b_k, a_k);
    *va = _mm512_mask_blend_epi64(m, a_v, b_v); *vb = _mm512_mask_blend_epi64(m, b_v, a_v);
}
KV_AINLINE void KV_FN(kv64_vmin)(__m512i *ka, __m512i *va, __m512i kb, __m512i vb) {
    __m512i a_k = *ka, a_v = *va;
    KV_BARRIER_V512(a_k); KV_BARRIER_V512(a_v); KV_BARRIER_V512(kb); KV_BARRIER_V512(vb);
    __mmask8 m = _mm512_cmpgt_epi64_mask(a_k, kb);
    __m512i rk = _mm512_mask_blend_epi64(m, a_k, kb);
    __m512i rv = _mm512_mask_blend_epi64(m, a_v, vb);
    KV_BARRIER_V512(rk); KV_BARRIER_V512(rv);
    *ka = rk; *va = rv;
}
KV_AINLINE void KV_FN(kv64_lane_step)(__m512i *k, __m512i *v, __m512i pk, __m512i pv, __mmask8 hi) {
    __mmask8 sw = (__mmask8)((_mm512_cmpgt_epi64_mask(*k, pk) & ~hi) | (_mm512_cmpgt_epi64_mask(pk, *k) & hi));
    *k = _mm512_mask_blend_epi64(sw, *k, pk);
    *v = _mm512_mask_blend_epi64(sw, *v, pv);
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

/* Core 3: (i32, u64) */
KV_AINLINE void KV_FN(kv3264_mm)(__m256i *ka, __m512i *va, __m256i *kb, __m512i *vb) {
    __mmask8 m = _mm256_cmpgt_epi32_mask(*ka, *kb);
    __m256i nka = _mm256_mask_blend_epi32(m, *ka, *kb), nkb = _mm256_mask_blend_epi32(m, *kb, *ka);
    __m512i nva = _mm512_mask_blend_epi64(m, *va, *vb), nvb = _mm512_mask_blend_epi64(m, *vb, *va);
    *ka = nka; *kb = nkb; *va = nva; *vb = nvb;
}
KV_AINLINE void KV_FN(kv3264_lane_step)(__m256i *k, __m512i *v, __m256i pk, __m512i pv, __mmask8 hi) {
    __mmask8 sw = (__mmask8)((_mm256_cmpgt_epi32_mask(*k, pk) & ~hi) | (_mm256_cmpgt_epi32_mask(pk, *k) & hi));
    *k = _mm256_mask_blend_epi32(sw, *k, pk);
    *v = _mm512_mask_blend_epi64(sw, *v, pv);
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

KV_DEF_SORT_CORE(kv32,   int32_t, uint32_t, ttsort_ct_minmax_kv32,    KV32_L, __m512i, __m512i, KV_LD512, KV_ST512, KV_LD512, KV_ST512)
KV_DEF_SORT_CORE(kv64,   int64_t, uint64_t, ttsort_ct_minmax_kv64,    KV64_L, __m512i, __m512i, KV_LD512, KV_ST512, KV_LD512, KV_ST512)
KV_DEF_SORT_CORE(kv3264, int32_t, uint64_t, ttsort_ct_minmax_kv32_64, KV64_L, __m256i, __m512i, KV_LD256, KV_ST256, KV_LD512, KV_ST512)
#undef KV_LD512
#undef KV_ST512
#undef KV_LD256
#undef KV_ST256

#elif KV_BACKEND == 2
#define KV32_L 8
#define KV64_L 4
#define KV_LD256(p)    _mm256_loadu_si256((const __m256i *)(p))
#define KV_ST256(p, x) _mm256_storeu_si256((__m256i *)(p), (x))
#define KV_LD128(p)    _mm_loadu_si128((const __m128i *)(p))
#define KV_ST128(p, x) _mm_storeu_si128((__m128i *)(p), (x))

/* Core 1: (i32, u32) */
KV_AINLINE void KV_FN(kv32_mm)(__m256i *ka, __m256i *va, __m256i *kb, __m256i *vb) {
    __m256i m  = _mm256_cmpgt_epi32(*ka, *kb);
    __m256i dk = _mm256_and_si256(_mm256_xor_si256(*ka, *kb), m); KV_NO_PBLEND(dk);
    __m256i dv = _mm256_and_si256(_mm256_xor_si256(*va, *vb), m); KV_NO_PBLEND(dv);
    *ka = _mm256_xor_si256(*ka, dk); *kb = _mm256_xor_si256(*kb, dk);
    *va = _mm256_xor_si256(*va, dv); *vb = _mm256_xor_si256(*vb, dv);
}
KV_AINLINE void KV_FN(kv32_lane_step)(__m256i *k, __m256i *v, __m256i pk, __m256i pv, __m256i hi) {
    __m256i sw = _mm256_or_si256(_mm256_andnot_si256(hi, _mm256_cmpgt_epi32(*k, pk)),
                                 _mm256_and_si256(hi, _mm256_cmpgt_epi32(pk, *k)));
    __m256i dk = _mm256_and_si256(_mm256_xor_si256(*k, pk), sw); KV_NO_PBLEND(dk);
    __m256i dv = _mm256_and_si256(_mm256_xor_si256(*v, pv), sw); KV_NO_PBLEND(dv);
    *k = _mm256_xor_si256(*k, dk); *v = _mm256_xor_si256(*v, dv);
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

/* Core 2: (i64, u64) */
KV_AINLINE void KV_FN(kv64_mm)(__m256i *ka, __m256i *va, __m256i *kb, __m256i *vb) {
    __m256i m  = _mm256_cmpgt_epi64(*ka, *kb);
    __m256i dk = _mm256_and_si256(_mm256_xor_si256(*ka, *kb), m); KV_NO_PBLEND(dk);
    __m256i dv = _mm256_and_si256(_mm256_xor_si256(*va, *vb), m); KV_NO_PBLEND(dv);
    *ka = _mm256_xor_si256(*ka, dk); *kb = _mm256_xor_si256(*kb, dk);
    *va = _mm256_xor_si256(*va, dv); *vb = _mm256_xor_si256(*vb, dv);
}
KV_AINLINE void KV_FN(kv64_vmin)(__m256i *ka, __m256i *va, __m256i kb, __m256i vb) {
    __m256i m  = _mm256_cmpgt_epi64(*ka, kb);
    __m256i dk = _mm256_and_si256(_mm256_xor_si256(*ka, kb), m); KV_NO_PBLEND(dk);
    __m256i dv = _mm256_and_si256(_mm256_xor_si256(*va, vb), m); KV_NO_PBLEND(dv);
    *ka = _mm256_xor_si256(*ka, dk); *va = _mm256_xor_si256(*va, dv);
}
KV_AINLINE void KV_FN(kv64_lane_step)(__m256i *k, __m256i *v, __m256i pk, __m256i pv, __m256i hi) {
    __m256i sw = _mm256_or_si256(_mm256_andnot_si256(hi, _mm256_cmpgt_epi64(*k, pk)),
                                 _mm256_and_si256(hi, _mm256_cmpgt_epi64(pk, *k)));
    __m256i dk = _mm256_and_si256(_mm256_xor_si256(*k, pk), sw); KV_NO_PBLEND(dk);
    __m256i dv = _mm256_and_si256(_mm256_xor_si256(*v, pv), sw); KV_NO_PBLEND(dv);
    *k = _mm256_xor_si256(*k, dk); *v = _mm256_xor_si256(*v, dv);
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

/* Core 3: (i32, u64) */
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

KV_DEF_SORT_CORE(kv32,   int32_t, uint32_t, ttsort_ct_minmax_kv32,    KV32_L, __m256i, __m256i, KV_LD256, KV_ST256, KV_LD256, KV_ST256)
KV_DEF_SORT_CORE(kv64,   int64_t, uint64_t, ttsort_ct_minmax_kv64,    KV64_L, __m256i, __m256i, KV_LD256, KV_ST256, KV_LD256, KV_ST256)
KV_DEF_SORT_CORE(kv3264, int32_t, uint64_t, ttsort_ct_minmax_kv32_64, KV64_L, __m128i, __m256i, KV_LD128, KV_ST128, KV_LD256, KV_ST256)
#undef KV_LD256
#undef KV_ST256
#undef KV_LD128
#undef KV_ST128

#elif KV_BACKEND == 4
#define KV32_L 4
#define KV64_L 2

/* Core 1: (i32, u32) */
KV_AINLINE void KV_FN(kv32_mm)(int32x4_t *ka, uint32x4_t *va, int32x4_t *kb, uint32x4_t *vb) {
    uint32x4_t m = vcgtq_s32(*ka, *kb);
    int32x4_t  nka = vbslq_s32(m, *kb, *ka), nkb = vbslq_s32(m, *ka, *kb);
    uint32x4_t nva = vbslq_u32(m, *vb, *va), nvb = vbslq_u32(m, *va, *vb);
    *ka = nka; *kb = nkb; *va = nva; *vb = nvb;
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

/* Core 2: (i64, u64) */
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
KV_AINLINE void KV_FN(kv64_v_lane)(int64x2_t *k, uint64x2_t *v, int down) {
    static const uint64_t m1[2] = {0ULL, 0xFFFFFFFFFFFFFFFFULL};
    uint64x2_t hi = veorq_u64(vld1q_u64(m1), vdupq_n_u64(down ? 0xFFFFFFFFFFFFFFFFULL : 0ULL));
    int64x2_t pk = vextq_s64(*k, *k, 1); uint64x2_t pv = vextq_u64(*v, *v, 1);
    uint64x2_t sw = vbslq_u64(hi, vcgtq_s64(pk, *k), vcgtq_s64(*k, pk));
    *k = vbslq_s64(sw, pk, *k); *v = vbslq_u64(sw, pv, *v);
}
KV_AINLINE void KV_FN(kv64_sort_lane)(int64x2_t *k, uint64x2_t *v, int down) {
    KV_FN(kv64_v_lane)(k, v, down);
}

/* Core 3: (i32, u64) */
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
KV_AINLINE void KV_FN(kv3264_sort_lane)(int32x2_t *k, uint64x2_t *v, int down) {
    KV_FN(kv3264_v_lane)(k, v, down);
}

KV_DEF_SORT_CORE(kv32,   int32_t, uint32_t, ttsort_ct_minmax_kv32,    KV32_L, int32x4_t, uint32x4_t, vld1q_s32, vst1q_s32, vld1q_u32, vst1q_u32)
KV_DEF_SORT_CORE(kv64,   int64_t, uint64_t, ttsort_ct_minmax_kv64,    KV64_L, int64x2_t, uint64x2_t, vld1q_s64, vst1q_s64, vld1q_u64, vst1q_u64)
KV_DEF_SORT_CORE(kv3264, int32_t, uint64_t, ttsort_ct_minmax_kv32_64, KV64_L, int32x2_t, uint64x2_t, vld1_s32,  vst1_s32,  vld1q_u64, vst1q_u64)

#else
#define KV32_L 1
#define KV64_L 1
KV_DEF_SORT_CORE(kv32,   int32_t, uint32_t, ttsort_ct_minmax_kv32,    1, int32_t, uint32_t, 0, 0, 0, 0)
KV_DEF_SORT_CORE(kv64,   int64_t, uint64_t, ttsort_ct_minmax_kv64,    1, int64_t, uint64_t, 0, 0, 0, 0)
KV_DEF_SORT_CORE(kv3264, int32_t, uint64_t, ttsort_ct_minmax_kv32_64, 1, int32_t, uint64_t, 0, 0, 0, 0)
#endif

void KV_FN(kv_i32_u32)(int32_t *keys, uint32_t *vals, long long n) {
    KV_FN(kv32_sort_any)(keys, vals, n);
}
void KV_FN(kv_i32_u32_down)(int32_t *keys, uint32_t *vals, long long n) {
    if (n <= 1) return;
    KV_FN(kv_xor_u32)((uint32_t *)keys, n, 0xFFFFFFFFu);
    KV_FN(kv32_sort_any)(keys, vals, n);
    KV_FN(kv_xor_u32)((uint32_t *)keys, n, 0xFFFFFFFFu);
}
void KV_FN(kv_u32_u32)(uint32_t *keys, uint32_t *vals, long long n) {
    if (n <= 1) return;
    KV_FN(kv_xor_u32)(keys, n, 0x80000000u);
    KV_FN(kv32_sort_any)((int32_t *)keys, vals, n);
    KV_FN(kv_xor_u32)(keys, n, 0x80000000u);
}
void KV_FN(kv_u32_u32_down)(uint32_t *keys, uint32_t *vals, long long n) {
    if (n <= 1) return;
    KV_FN(kv_xor_u32)(keys, n, 0x7FFFFFFFu);
    KV_FN(kv32_sort_any)((int32_t *)keys, vals, n);
    KV_FN(kv_xor_u32)(keys, n, 0x7FFFFFFFu);
}
void KV_FN(kv_f32_u32)(float *keys, uint32_t *vals, long long n) {
    if (n <= 1) return;
    KV_FN(kv_flip_f32)(keys, n);
    KV_FN(kv32_sort_any)((int32_t *)keys, vals, n);
    KV_FN(kv_flip_f32)(keys, n);
}
void KV_FN(kv_f32_u32_down)(float *keys, uint32_t *vals, long long n) {
    if (n <= 1) return;
    KV_FN(kv_flip_f32_down_in)(keys, n);
    KV_FN(kv32_sort_any)((int32_t *)keys, vals, n);
    KV_FN(kv_flip_f32_down_out)(keys, n);
}
void KV_FN(kv_i64_u64)(int64_t *keys, uint64_t *vals, long long n) {
    KV_FN(kv64_sort_any)(keys, vals, n);
}
void KV_FN(kv_i64_u64_down)(int64_t *keys, uint64_t *vals, long long n) {
    if (n <= 1) return;
    KV_FN(kv_xor_u64)((uint64_t *)keys, n, 0xFFFFFFFFFFFFFFFFULL);
    KV_FN(kv64_sort_any)(keys, vals, n);
    KV_FN(kv_xor_u64)((uint64_t *)keys, n, 0xFFFFFFFFFFFFFFFFULL);
}
void KV_FN(kv_u64_u64)(uint64_t *keys, uint64_t *vals, long long n) {
    if (n <= 1) return;
    KV_FN(kv_xor_u64)(keys, n, 0x8000000000000000ULL);
    KV_FN(kv64_sort_any)((int64_t *)keys, vals, n);
    KV_FN(kv_xor_u64)(keys, n, 0x8000000000000000ULL);
}
void KV_FN(kv_u64_u64_down)(uint64_t *keys, uint64_t *vals, long long n) {
    if (n <= 1) return;
    KV_FN(kv_xor_u64)(keys, n, 0x7FFFFFFFFFFFFFFFULL);
    KV_FN(kv64_sort_any)((int64_t *)keys, vals, n);
    KV_FN(kv_xor_u64)(keys, n, 0x7FFFFFFFFFFFFFFFULL);
}
void KV_FN(kv_f32_u64)(float *keys, uint64_t *vals, long long n) {
    if (n <= 1) return;
    KV_FN(kv_flip_f32)(keys, n);
    KV_FN(kv3264_sort_any)((int32_t *)keys, vals, n);
    KV_FN(kv_flip_f32)(keys, n);
}
void KV_FN(kv_f32_u64_down)(float *keys, uint64_t *vals, long long n) {
    if (n <= 1) return;
    KV_FN(kv_flip_f32_down_in)(keys, n);
    KV_FN(kv3264_sort_any)((int32_t *)keys, vals, n);
    KV_FN(kv_flip_f32_down_out)(keys, n);
}
void KV_FN(kv_f64_u64)(double *keys, uint64_t *vals, long long n) {
    if (n <= 1) return;
    KV_FN(kv_flip_f64)(keys, n);
    KV_FN(kv64_sort_any)((int64_t *)keys, vals, n);
    KV_FN(kv_flip_f64)(keys, n);
}
void KV_FN(kv_f64_u64_down)(double *keys, uint64_t *vals, long long n) {
    if (n <= 1) return;
    KV_FN(kv_flip_f64_down_in)(keys, n);
    KV_FN(kv64_sort_any)((int64_t *)keys, vals, n);
    KV_FN(kv_flip_f64_down_out)(keys, n);
}

/* Fused zero-copy top-k KV & argtopk (32+32 packed: f32/i32/u32). */

KV_AINLINE int64_t KV_FN(pack32_scalar)(const uint32_t *keys, const uint32_t *vals,
                                        long long idx, uint32_t fmask, uint64_t xormask) {
    uint32_t ku = keys[idx];
    uint32_t m = ((0u - (ku >> 31)) ^ ttsort_optblocker_32) >> 1;
    ku ^= m & fmask;
    uint32_t vu = vals ? vals[idx] : (uint32_t)idx;
    uint64_t p = ((uint64_t)ku << 32) | (uint64_t)vu;
    return (int64_t)(p ^ xormask);
}

TTSORT_NOINLINE static void KV_FN(unpack32_out)(const int64_t *src, long long k,
                                                uint32_t *out_keys, uint32_t *out_vals32,
                                                uint64_t *out_vals64,
                                                uint32_t fmask, uint64_t xormask) {
    if (out_keys && out_vals32) {
        for (long long i = 0; i < k; i++) {
            uint64_t p = (uint64_t)src[i] ^ xormask;
            uint32_t ku = (uint32_t)(p >> 32);
            uint32_t m = ((0u - (ku >> 31)) ^ ttsort_optblocker_32) >> 1;
            ku ^= m & fmask;
            out_keys[i] = ku;
            out_vals32[i] = (uint32_t)(p & 0xFFFFFFFFULL);
        }
        return;
    }
    if (out_vals64) {
        for (long long i = 0; i < k; i++) {
            uint64_t p = (uint64_t)src[i] ^ xormask;
            out_vals64[i] = (uint64_t)(uint32_t)(p & 0xFFFFFFFFULL);
        }
    }
}

#if KV_BACKEND == 3
#define PK64_VEC        __m512i
#define PK64_FMVEC      __m256i
#define PK64_FMSET1(m)  _mm256_set1_epi32((int32_t)(m))
#define PK64_SET1(x)    _mm512_set1_epi64((int64_t)(x))
#define PK64_LD64(p)    _mm512_loadu_si512((const void *)(p))
#define PK64_ST64(p, v) _mm512_storeu_si512((void *)(p), (v))
#define PK64_MM(a, b) do { \
    __m512i kv_lo = _mm512_min_epi64((a), (b)); \
    (b) = _mm512_max_epi64((a), (b)); (a) = kv_lo; \
} while (0)
#define PK64_VMIN(a, b) do { (a) = _mm512_min_epi64((a), (b)); } while (0)
KV_AINLINE __m512i KV_FN(pack32_vload)(const uint32_t *keys, const uint32_t *vals,
                                       long long off, __m256i vfm, __m512i vxor) {
    __m256i k8 = _mm256_loadu_si256((const __m256i *)(keys + off));
    k8 = _mm256_xor_si256(k8, _mm256_and_si256(_mm256_srli_epi32(_mm256_srai_epi32(k8, 31), 1), vfm));
    __m256i v8 = vals
        ? _mm256_loadu_si256((const __m256i *)(vals + off))
        : _mm256_add_epi32(_mm256_set1_epi32((int32_t)off), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    __m512i p = _mm512_or_si512(_mm512_slli_epi64(_mm512_cvtepu32_epi64(k8), 32),
                                _mm512_cvtepu32_epi64(v8));
    return _mm512_xor_si512(p, vxor);
}
#elif KV_BACKEND == 2
#define PK64_VEC        __m256i
#define PK64_FMVEC      __m128i
#define PK64_FMSET1(m)  _mm_set1_epi32((int32_t)(m))
#define PK64_SET1(x)    _mm256_set1_epi64x((int64_t)(x))
#define PK64_LD64(p)    _mm256_loadu_si256((const __m256i *)(p))
#define PK64_ST64(p, v) _mm256_storeu_si256((__m256i *)(p), (v))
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
KV_AINLINE __m256i KV_FN(pack32_vload)(const uint32_t *keys, const uint32_t *vals,
                                       long long off, __m128i vfm, __m256i vxor) {
    __m128i k4 = _mm_loadu_si128((const __m128i *)(keys + off));
    k4 = _mm_xor_si128(k4, _mm_and_si128(_mm_srli_epi32(_mm_srai_epi32(k4, 31), 1), vfm));
    __m128i v4 = vals
        ? _mm_loadu_si128((const __m128i *)(vals + off))
        : _mm_add_epi32(_mm_set1_epi32((int32_t)off), _mm_setr_epi32(0, 1, 2, 3));
    __m256i p = _mm256_or_si256(_mm256_slli_epi64(_mm256_cvtepu32_epi64(k4), 32),
                                _mm256_cvtepu32_epi64(v4));
    return _mm256_xor_si256(p, vxor);
}
#elif KV_BACKEND == 4
#define PK64_VEC        int64x2_t
#define PK64_FMVEC      uint32x2_t
#define PK64_FMSET1(m)  vdup_n_u32((m))
#define PK64_SET1(x)    vdupq_n_s64((int64_t)(x))
#define PK64_LD64(p)    vld1q_s64((p))
#define PK64_ST64(p, v) vst1q_s64((p), (v))
#define PK64_MM(a, b) do { \
    uint64x2_t kv_m = vcgtq_s64((a), (b)); \
    int64x2_t kv_lo = vbslq_s64(kv_m, (b), (a)); \
    (b) = vbslq_s64(kv_m, (a), (b)); (a) = kv_lo; \
} while (0)
#define PK64_VMIN(a, b) do { (a) = vbslq_s64(vcgtq_s64((a), (b)), (b), (a)); } while (0)
KV_AINLINE int64x2_t KV_FN(pack32_vload)(const uint32_t *keys, const uint32_t *vals,
                                         long long off, uint32x2_t vfm, int64x2_t vxor) {
    static const uint32_t idx2[2] = {0u, 1u};
    uint32x2_t k2 = vld1_u32(keys + off);
    uint32x2_t fm = vand_u32(vshr_n_u32(vreinterpret_u32_s32(vshr_n_s32(vreinterpret_s32_u32(k2), 31)), 1), vfm);
    k2 = veor_u32(k2, fm);
    uint32x2_t v2 = vals ? vld1_u32(vals + off) : vadd_u32(vdup_n_u32((uint32_t)off), vld1_u32(idx2));
    uint64x2_t p = vorrq_u64(vshlq_n_u64(vmovl_u32(k2), 32), vmovl_u32(v2));
    return veorq_s64(vreinterpretq_s64_u64(p), vxor);
}
#endif

TTSORT_NOINLINE static void KV_FN(pk32_pack_range)(const uint32_t *keys, const uint32_t *vals,
                                                   long long off, long long len,
                                                   uint32_t fmask, uint64_t xormask, int64_t *dst) {
    long long i = 0;
#if KV_BACKEND != 1
    PK64_FMVEC vfm = PK64_FMSET1(fmask);
    PK64_VEC vx = PK64_SET1(xormask);
    for (; i + KV64_L <= len; i += KV64_L)
        PK64_ST64(dst + i, KV_FN(pack32_vload)(keys, vals, off + i, vfm, vx));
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
KV_AINLINE void KV_FN(pk64_sort8_reg)(PK64_VEC *v0, PK64_VEC *v1, PK64_VEC *v2, PK64_VEC *v3,
                                      PK64_VEC *v4, PK64_VEC *v5, PK64_VEC *v6, PK64_VEC *v7) {
    PK64_MM(*v0, *v2); PK64_MM(*v1, *v3); PK64_MM(*v4, *v6); PK64_MM(*v5, *v7);
    PK64_MM(*v0, *v4); PK64_MM(*v1, *v5); PK64_MM(*v2, *v6); PK64_MM(*v3, *v7);
    PK64_MM(*v0, *v1); PK64_MM(*v2, *v3); PK64_MM(*v4, *v5); PK64_MM(*v6, *v7);
    PK64_MM(*v2, *v4); PK64_MM(*v3, *v5); PK64_MM(*v1, *v4); PK64_MM(*v3, *v6);
    PK64_MM(*v1, *v2); PK64_MM(*v3, *v4); PK64_MM(*v5, *v6);
}
KV_AINLINE void KV_FN(pk64_v8_reg)(PK64_VEC *v0, PK64_VEC *v1, PK64_VEC *v2, PK64_VEC *v3,
                                   PK64_VEC *v4, PK64_VEC *v5, PK64_VEC *v6, PK64_VEC *v7) {
    PK64_MM(*v0, *v4); PK64_MM(*v1, *v5); PK64_MM(*v2, *v6); PK64_MM(*v3, *v7);
    PK64_MM(*v0, *v2); PK64_MM(*v1, *v3); PK64_MM(*v4, *v6); PK64_MM(*v5, *v7);
    PK64_MM(*v0, *v1); PK64_MM(*v2, *v3); PK64_MM(*v4, *v5); PK64_MM(*v6, *v7);
}

#define PK64_LOAD8(k, v, off, fm, vx, r) \
    PK64_VEC r##0 = KV_FN(pack32_vload)((k),(v),(off)+0*KV64_L,(fm),(vx)), \
             r##1 = KV_FN(pack32_vload)((k),(v),(off)+1*KV64_L,(fm),(vx)), \
             r##2 = KV_FN(pack32_vload)((k),(v),(off)+2*KV64_L,(fm),(vx)), \
             r##3 = KV_FN(pack32_vload)((k),(v),(off)+3*KV64_L,(fm),(vx)), \
             r##4 = KV_FN(pack32_vload)((k),(v),(off)+4*KV64_L,(fm),(vx)), \
             r##5 = KV_FN(pack32_vload)((k),(v),(off)+5*KV64_L,(fm),(vx)), \
             r##6 = KV_FN(pack32_vload)((k),(v),(off)+6*KV64_L,(fm),(vx)), \
             r##7 = KV_FN(pack32_vload)((k),(v),(off)+7*KV64_L,(fm),(vx))
#define PK64_LD8_MEM(p, r) \
    PK64_VEC r##0 = PK64_LD64((p)+0*KV64_L), r##1 = PK64_LD64((p)+1*KV64_L), \
             r##2 = PK64_LD64((p)+2*KV64_L), r##3 = PK64_LD64((p)+3*KV64_L), \
             r##4 = PK64_LD64((p)+4*KV64_L), r##5 = PK64_LD64((p)+5*KV64_L), \
             r##6 = PK64_LD64((p)+6*KV64_L), r##7 = PK64_LD64((p)+7*KV64_L)
#define PK64_ST8_MEM(p, r) do { \
    PK64_ST64((p)+0*KV64_L, r##0); PK64_ST64((p)+1*KV64_L, r##1); \
    PK64_ST64((p)+2*KV64_L, r##2); PK64_ST64((p)+3*KV64_L, r##3); \
    PK64_ST64((p)+4*KV64_L, r##4); PK64_ST64((p)+5*KV64_L, r##5); \
    PK64_ST64((p)+6*KV64_L, r##6); PK64_ST64((p)+7*KV64_L, r##7); \
} while (0)

TTSORT_NOINLINE static void KV_FN(pk64_v8_mem)(int64_t *p, int desc) {
    PK64_LD8_MEM(p, v);
    if (!desc) {
        KV_FN(pk64_v8_reg)(&v0, &v1, &v2, &v3, &v4, &v5, &v6, &v7);
    } else {
        PK64_MM(v4, v0); PK64_MM(v5, v1); PK64_MM(v6, v2); PK64_MM(v7, v3);
        PK64_MM(v2, v0); PK64_MM(v3, v1); PK64_MM(v6, v4); PK64_MM(v7, v5);
        PK64_MM(v1, v0); PK64_MM(v3, v2); PK64_MM(v5, v4); PK64_MM(v7, v6);
    }
    PK64_ST8_MEM(p, v);
}

TTSORT_NOINLINE static void KV_FN(pk64_pack8_sort)(const uint32_t *keys, const uint32_t *vals,
                                                   long long off, PK64_FMVEC vfm, PK64_VEC vx,
                                                   int64_t *dst) {
    PK64_LOAD8(keys, vals, off, vfm, vx, v);
    KV_FN(pk64_sort8_reg)(&v0, &v1, &v2, &v3, &v4, &v5, &v6, &v7);
    PK64_ST8_MEM(dst, v);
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
    PK64_FMVEC vfm = PK64_FMSET1(fmask);
    PK64_VEC vx = PK64_SET1(xormask);
    PK64_VEC a0 = KV_FN(pack32_vload)(keys, vals, 0, vfm, vx);
    long long i = KV64_L;
    if (i + 4 * KV64_L <= n) {
        PK64_VEC a1 = KV_FN(pack32_vload)(keys, vals, KV64_L, vfm, vx);
        PK64_VEC a2 = KV_FN(pack32_vload)(keys, vals, 2 * KV64_L, vfm, vx);
        PK64_VEC a3 = KV_FN(pack32_vload)(keys, vals, 3 * KV64_L, vfm, vx);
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
    PK64_ST64(buf, a0);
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
    PK64_FMVEC vfm = PK64_FMSET1(fmask);
    PK64_VEC vx = PK64_SET1(xormask);
    PK64_VEC a0 = KV_FN(pack32_vload)(keys, vals, 0 * KV64_L, vfm, vx);
    PK64_VEC a1 = KV_FN(pack32_vload)(keys, vals, 1 * KV64_L, vfm, vx);
    PK64_VEC a2 = KV_FN(pack32_vload)(keys, vals, 2 * KV64_L, vfm, vx);
    PK64_VEC a3 = KV_FN(pack32_vload)(keys, vals, 3 * KV64_L, vfm, vx);
    PK64_MM(a0, a1); PK64_MM(a2, a3); PK64_MM(a0, a2); PK64_MM(a1, a3); PK64_MM(a1, a2);
    long long i = 4 * KV64_L;
    for (; i + 4 * KV64_L <= n; i += 4 * KV64_L) {
        PK64_VEC v4 = KV_FN(pack32_vload)(keys, vals, i + 0*KV64_L, vfm, vx);
        PK64_VEC v5 = KV_FN(pack32_vload)(keys, vals, i + 1*KV64_L, vfm, vx);
        PK64_VEC v6 = KV_FN(pack32_vload)(keys, vals, i + 2*KV64_L, vfm, vx);
        PK64_VEC v7 = KV_FN(pack32_vload)(keys, vals, i + 3*KV64_L, vfm, vx);
        PK64_MM(v4, v6); PK64_MM(v5, v7);
        PK64_MM(a0, v6); PK64_MM(a1, v5); PK64_VMIN(a2, v7); PK64_VMIN(a3, v4);
        PK64_MM(a0, a1); PK64_MM(a2, a3); PK64_VMIN(v5, v6);
        PK64_MM(a1, a2); PK64_VMIN(a3, v5);
        PK64_MM(a0, a1); PK64_MM(a2, a3);
    }
    PK64_ST64(buf + 0*KV64_L, a0); PK64_ST64(buf + 1*KV64_L, a1);
    PK64_ST64(buf + 2*KV64_L, a2); PK64_ST64(buf + 3*KV64_L, a3);
    KV_FN(pk32_finish)(buf, 4 * KV64_L, keys, vals, i, n, k, ok, ov32, ov64, fmask, xormask);
    ttsort_secure_zero(buf, sizeof buf);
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
    PK64_FMVEC vfm = PK64_FMSET1(fmask);
    PK64_VEC vx = PK64_SET1(xormask);
    KV_FN(pk64_pack8_sort)(keys, vals, 0, vfm, vx, buf);
    long long i = 8 * KV64_L;
#if KV_BACKEND == 3
    PK64_LD8_MEM(buf, a);
    for (; i + 8 * KV64_L <= n; i += 8 * KV64_L) {
        PK64_LOAD8(keys, vals, i, vfm, vx, b);
        KV_FN(pk64_sort8_reg)(&b0, &b1, &b2, &b3, &b4, &b5, &b6, &b7);
        PK64_VMIN(a0, b7); PK64_VMIN(a1, b6); PK64_VMIN(a2, b5); PK64_VMIN(a3, b4);
        PK64_VMIN(a4, b3); PK64_VMIN(a5, b2); PK64_VMIN(a6, b1); PK64_VMIN(a7, b0);
        KV_FN(pk64_v8_reg)(&a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7);
    }
    PK64_ST8_MEM(buf, a);
#else
    for (; i + 8 * KV64_L <= n; i += 8 * KV64_L) {
        int64_t *blk = buf + 8 * KV64_L;
        KV_FN(pk64_pack8_sort)(keys, vals, i, vfm, vx, blk);
        for (int j = 0; j < 8; j++) {
            PK64_VEC a = PK64_LD64(buf + j * KV64_L);
            PK64_VMIN(a, PK64_LD64(blk + (7 - j) * KV64_L));
            PK64_ST64(buf + j * KV64_L, a);
        }
        KV_FN(pk64_v8_mem)(buf, 0);
    }
#endif
    KV_FN(pk32_finish)(buf, 8 * KV64_L, keys, vals, i, n, k, ok, ov32, ov64, fmask, xormask);
    ttsort_secure_zero(buf, sizeof buf);
}

TTSORT_NOINLINE static void KV_FN(pk64_merge16)(int64_t *buf, int rev) {
    for (int j = 0; j < 8; j++) {
        int hi = rev ? (15 - j) : (8 + j);
        PK64_VEC a = PK64_LD64(buf + j * KV64_L), b = PK64_LD64(buf + hi * KV64_L);
        PK64_MM(a, b);
        PK64_ST64(buf + j * KV64_L, a); PK64_ST64(buf + hi * KV64_L, b);
    }
    KV_FN(pk64_v8_mem)(buf, 0);
    KV_FN(pk64_v8_mem)(buf + 8 * KV64_L, 0);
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
    PK64_FMVEC vfm = PK64_FMSET1(fmask);
    PK64_VEC vx = PK64_SET1(xormask);
    KV_FN(pk64_pack8_sort)(keys, vals, 0, vfm, vx, buf);
    KV_FN(pk64_pack8_sort)(keys, vals, 8 * KV64_L, vfm, vx, buf + 8 * KV64_L);
    KV_FN(pk64_merge16)(buf, 1);

    long long i = 16 * KV64_L;
    for (; i + 8 * KV64_L <= n; i += 8 * KV64_L) {
        int64_t *blk = buf + 16 * KV64_L;
        KV_FN(pk64_pack8_sort)(keys, vals, i, vfm, vx, blk);
        for (int j = 0; j < 8; j++) {
            PK64_VEC a = PK64_LD64(buf + (8 + j) * KV64_L);
            PK64_VMIN(a, PK64_LD64(blk + (7 - j) * KV64_L));
            PK64_ST64(buf + (8 + j) * KV64_L, a);
        }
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
        uint64_t best = 0xFFFFFFFFFFFFFFFFULL;
        uint64_t has = 0ULL;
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
        uint64_t raw = (best ^ 0x8000000000000000ULL) ^ xormask;
        out_idx[j] = (uint64_t)(uint32_t)(raw & 0xFFFFFFFFULL);
    }
}

TTSORT_NOINLINE static void KV_FN(topk_pk32_general)(const uint32_t *keys, const uint32_t *vals,
                                                     long long n, long long k, uint32_t *ok,
                                                     uint32_t *ov32, uint64_t *ov64,
                                                     uint32_t fmask, uint64_t xormask,
                                                     void *scratch, size_t scratch_bytes) {
    uint64_t Bu = 8ULL;
    int ov_b = 0;
    while (Bu < (uint64_t)k) {
        if (Bu > (UINT64_MAX >> 3)) { ov_b = 1; break; }
        Bu <<= 1;
    }
    long long B = ov_b ? 0 : (long long)Bu;
    TTSORT_ALIGN64 int64_t stack_buf[KV_PK32_STACK];
    int64_t *buf = NULL;
    int heap_owned = 0;
    size_t need = ov_b ? 0u : ttsort_checked_mul_size(Bu << 1, (uint64_t)sizeof(int64_t));
    size_t avail = 0u;
    void *sc = ttsort_align8_scratch(scratch, scratch_bytes, &avail);

    if (need != 0u && sc != NULL && avail >= need) {
        buf = (int64_t *)sc;
    } else if (!ov_b && 2 * B <= KV_PK32_STACK) {
        buf = stack_buf;
    } else if (need != 0u) {
        buf = (int64_t *)ttsort_alloc(2 * B, sizeof(int64_t));
        heap_owned = (buf != NULL);
    }

    if (!buf) {
        if (!ok) {
            KV_FN(argtopk_inplace_pk32)(keys, n, k, ov64, fmask, xormask);
            return;
        }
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

void KV_FN(topk_kv_f32_u32)(const float *keys, const uint32_t *vals, long long n, long long k,
                            float *out_keys, uint32_t *out_vals, int largest,
                            void *scratch, size_t scratch_bytes) {
    uint64_t xormask = largest ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
    KV_FN(topk_pk32_dispatch)((const uint32_t *)keys, vals, n, k,
                              (uint32_t *)out_keys, out_vals, NULL, 0xFFFFFFFFu, xormask,
                              scratch, scratch_bytes);
}

void KV_FN(topk_kv_i32_u32)(const int32_t *keys, const uint32_t *vals, long long n, long long k,
                            int32_t *out_keys, uint32_t *out_vals, int largest,
                            void *scratch, size_t scratch_bytes) {
    uint64_t xormask = largest ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
    KV_FN(topk_pk32_dispatch)((const uint32_t *)keys, vals, n, k,
                              (uint32_t *)out_keys, out_vals, NULL, 0u, xormask,
                              scratch, scratch_bytes);
}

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
#if KV_BACKEND == 3
#define U64_VEC       __m512i
#define U64_LD(p)     _mm512_loadu_si512((const void *)(p))
#define U64_ST(p, x)  _mm512_storeu_si512((void *)(p), (x))
#define U64_XOR(a, b) _mm512_xor_si512((a), (b))
#define U64_SET1(x)   _mm512_set1_epi64((int64_t)(x))
KV_AINLINE __m512i KV_FN(f32_vload_u64)(const float *p, __m512i vx) {
    __m256i v = _mm256_loadu_si256((const __m256i *)p);
    __m256i s = _mm256_set1_epi32((int32_t)0x80000000u);
    v = _mm256_xor_si256(v, _mm256_or_si256(_mm256_srai_epi32(v, 31), s));
    return _mm512_xor_si512(_mm512_cvtepu32_epi64(v), vx);
}
KV_AINLINE __m512i KV_FN(f64_vload_u64)(const double *p, __m512i vx) {
    __m512i v = _mm512_loadu_si512((const void *)p);
    __m512i m = _mm512_srli_epi64(_mm512_srai_epi64(v, 63), 1);
    return _mm512_xor_si512(_mm512_xor_si512(v, m), vx);
}
KV_AINLINE __m512i KV_FN(i32_vload_u64)(const int32_t *p, __m512i vx) {
    return _mm512_xor_si512(_mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)p)), vx);
}
KV_AINLINE __m512i KV_FN(u32_vload_u64)(const uint32_t *p, __m512i vx) {
    return _mm512_xor_si512(_mm512_cvtepu32_epi64(_mm256_loadu_si256((const __m256i *)p)), vx);
}
KV_AINLINE __m512i KV_FN(u64_vload_val)(const uint64_t *vals, long long off) {
    return vals
        ? _mm512_loadu_si512((const void *)(vals + off))
        : _mm512_add_epi64(_mm512_set1_epi64((int64_t)off), _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7));
}
#elif KV_BACKEND == 2
#define U64_VEC       __m256i
#define U64_LD(p)     _mm256_loadu_si256((const __m256i *)(p))
#define U64_ST(p, x)  _mm256_storeu_si256((__m256i *)(p), (x))
#define U64_XOR(a, b) _mm256_xor_si256((a), (b))
#define U64_SET1(x)   _mm256_set1_epi64x((int64_t)(x))
KV_AINLINE __m256i KV_FN(f32_vload_u64)(const float *p, __m256i vx) {
    __m128i v = _mm_loadu_si128((const __m128i *)p);
    __m128i s = _mm_set1_epi32((int32_t)0x80000000u);
    v = _mm_xor_si128(v, _mm_or_si128(_mm_srai_epi32(v, 31), s));
    return _mm256_xor_si256(_mm256_cvtepu32_epi64(v), vx);
}
KV_AINLINE __m256i KV_FN(f64_vload_u64)(const double *p, __m256i vx) {
    __m256i v = _mm256_loadu_si256((const __m256i *)p);
    __m256i m = _mm256_srli_epi64(_mm256_cmpgt_epi64(_mm256_setzero_si256(), v), 1);
    return _mm256_xor_si256(_mm256_xor_si256(v, m), vx);
}
KV_AINLINE __m256i KV_FN(i32_vload_u64)(const int32_t *p, __m256i vx) {
    return _mm256_xor_si256(_mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)p)), vx);
}
KV_AINLINE __m256i KV_FN(u32_vload_u64)(const uint32_t *p, __m256i vx) {
    return _mm256_xor_si256(_mm256_cvtepu32_epi64(_mm_loadu_si128((const __m128i *)p)), vx);
}
KV_AINLINE __m256i KV_FN(u64_vload_val)(const uint64_t *vals, long long off) {
    return vals
        ? _mm256_loadu_si256((const __m256i *)(vals + off))
        : _mm256_add_epi64(_mm256_set1_epi64x((int64_t)off), _mm256_setr_epi64x(0, 1, 2, 3));
}
#else
#define U64_VEC       int64x2_t
#define U64_LD(p)     vld1q_s64((const int64_t *)(p))
#define U64_ST(p, x)  vst1q_s64((int64_t *)(p), (x))
#define U64_XOR(a, b) veorq_s64((a), (b))
#define U64_SET1(x)   vdupq_n_s64((int64_t)(x))
KV_AINLINE int64x2_t KV_FN(f32_vload_u64)(const float *p, int64x2_t vx) {
    uint32x2_t v = vld1_u32((const uint32_t *)p);
    uint32x2_t m = vorr_u32(vreinterpret_u32_s32(vshr_n_s32(vreinterpret_s32_u32(v), 31)),
                            vdup_n_u32(0x80000000u));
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
#endif

#if KV_BACKEND == 4
#define U64_VVEC      uint64x2_t
#define U64_VLD(p)    vld1q_u64((p))
#define U64_VST(p, x) vst1q_u64((p), (x))
#else
#define U64_VVEC      U64_VEC
#define U64_VLD(p)    U64_LD(p)
#define U64_VST(p, x) U64_ST(p, x)
#endif

KV_AINLINE U64_VEC KV_FN(u64_vload_key)(const void *keys, long long off,
                                        int key_mode, U64_VEC vx) {
    if (key_mode == KV_KM_F32) return KV_FN(f32_vload_u64)((const float *)keys + off, vx);
    if (key_mode == KV_KM_F64) return KV_FN(f64_vload_u64)((const double *)keys + off, vx);
    if (key_mode == KV_KM_I32) return KV_FN(i32_vload_u64)((const int32_t *)keys + off, vx);
    if (key_mode == KV_KM_U32) return KV_FN(u32_vload_u64)((const uint32_t *)keys + off, vx);
    return U64_XOR(U64_LD((const uint64_t *)keys + off), vx);
}
#endif

TTSORT_NOINLINE static void KV_FN(u64_load_range)(const void *keys, const uint64_t *vals,
                                                  long long off, long long len,
                                                  int key_mode, uint64_t xormask,
                                                  int64_t *dk, uint64_t *dv) {
    long long i = 0;
#if KV_BACKEND != 1
    U64_VEC vx = U64_SET1(xormask);
    for (; i + KV64_L <= len; i += KV64_L) {
        int km = key_mode;
        KV_HIDE_COND(km);
        U64_ST(dk + i, KV_FN(u64_vload_key)(keys, off + i, km, vx));
        U64_VST(dv + i, KV_FN(u64_vload_val)(vals, off + i));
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
KV_AINLINE void KV_FN(u64_sort8_reg)(U64_VEC *k0, U64_VVEC *v0, U64_VEC *k1, U64_VVEC *v1,
                                     U64_VEC *k2, U64_VVEC *v2, U64_VEC *k3, U64_VVEC *v3,
                                     U64_VEC *k4, U64_VVEC *v4, U64_VEC *k5, U64_VVEC *v5,
                                     U64_VEC *k6, U64_VVEC *v6, U64_VEC *k7, U64_VVEC *v7) {
    KV_FN(kv64_mm)(k0, v0, k2, v2); KV_FN(kv64_mm)(k1, v1, k3, v3);
    KV_FN(kv64_mm)(k4, v4, k6, v6); KV_FN(kv64_mm)(k5, v5, k7, v7);
    KV_FN(kv64_mm)(k0, v0, k4, v4); KV_FN(kv64_mm)(k1, v1, k5, v5);
    KV_FN(kv64_mm)(k2, v2, k6, v6); KV_FN(kv64_mm)(k3, v3, k7, v7);
    KV_FN(kv64_mm)(k0, v0, k1, v1); KV_FN(kv64_mm)(k2, v2, k3, v3);
    KV_FN(kv64_mm)(k4, v4, k5, v5); KV_FN(kv64_mm)(k6, v6, k7, v7);
    KV_FN(kv64_mm)(k2, v2, k4, v4); KV_FN(kv64_mm)(k3, v3, k5, v5);
    KV_FN(kv64_mm)(k1, v1, k4, v4); KV_FN(kv64_mm)(k3, v3, k6, v6);
    KV_FN(kv64_mm)(k1, v1, k2, v2); KV_FN(kv64_mm)(k3, v3, k4, v4);
    KV_FN(kv64_mm)(k5, v5, k6, v6);
}

KV_AINLINE void KV_FN(u64_v8_reg)(U64_VEC *k0, U64_VVEC *v0, U64_VEC *k1, U64_VVEC *v1,
                                  U64_VEC *k2, U64_VVEC *v2, U64_VEC *k3, U64_VVEC *v3,
                                  U64_VEC *k4, U64_VVEC *v4, U64_VEC *k5, U64_VVEC *v5,
                                  U64_VEC *k6, U64_VVEC *v6, U64_VEC *k7, U64_VVEC *v7) {
    KV_FN(kv64_mm)(k0, v0, k4, v4); KV_FN(kv64_mm)(k1, v1, k5, v5);
    KV_FN(kv64_mm)(k2, v2, k6, v6); KV_FN(kv64_mm)(k3, v3, k7, v7);
    KV_FN(kv64_mm)(k0, v0, k2, v2); KV_FN(kv64_mm)(k1, v1, k3, v3);
    KV_FN(kv64_mm)(k4, v4, k6, v6); KV_FN(kv64_mm)(k5, v5, k7, v7);
    KV_FN(kv64_mm)(k0, v0, k1, v1); KV_FN(kv64_mm)(k2, v2, k3, v3);
    KV_FN(kv64_mm)(k4, v4, k5, v5); KV_FN(kv64_mm)(k6, v6, k7, v7);
}

#define U64_LOAD4_KEYS(keys, off, km, vx, r0, r1, r2, r3) \
    U64_VEC r0 = KV_FN(u64_vload_key)((keys), (off) + 0 * KV64_L, (km), (vx)), \
            r1 = KV_FN(u64_vload_key)((keys), (off) + 1 * KV64_L, (km), (vx)), \
            r2 = KV_FN(u64_vload_key)((keys), (off) + 2 * KV64_L, (km), (vx)), \
            r3 = KV_FN(u64_vload_key)((keys), (off) + 3 * KV64_L, (km), (vx))
#define U64_LOAD8_KEYS(keys, off, km, vx, r) \
    U64_LOAD4_KEYS(keys, (off), km, vx, r##0, r##1, r##2, r##3); \
    U64_LOAD4_KEYS(keys, (off) + 4 * KV64_L, km, vx, r##4, r##5, r##6, r##7)
#define U64_LOAD8_VALS(vals, off, r) \
    U64_VVEC r##0 = KV_FN(u64_vload_val)((vals), (off) + 0 * KV64_L), \
             r##1 = KV_FN(u64_vload_val)((vals), (off) + 1 * KV64_L), \
             r##2 = KV_FN(u64_vload_val)((vals), (off) + 2 * KV64_L), \
             r##3 = KV_FN(u64_vload_val)((vals), (off) + 3 * KV64_L), \
             r##4 = KV_FN(u64_vload_val)((vals), (off) + 4 * KV64_L), \
             r##5 = KV_FN(u64_vload_val)((vals), (off) + 5 * KV64_L), \
             r##6 = KV_FN(u64_vload_val)((vals), (off) + 6 * KV64_L), \
             r##7 = KV_FN(u64_vload_val)((vals), (off) + 7 * KV64_L)
#define U64_LD8_V(p, r) \
    U64_VVEC r##0 = U64_VLD((p)+0*KV64_L), r##1 = U64_VLD((p)+1*KV64_L), \
             r##2 = U64_VLD((p)+2*KV64_L), r##3 = U64_VLD((p)+3*KV64_L), \
             r##4 = U64_VLD((p)+4*KV64_L), r##5 = U64_VLD((p)+5*KV64_L), \
             r##6 = U64_VLD((p)+6*KV64_L), r##7 = U64_VLD((p)+7*KV64_L)
#define U64_LD8_KV(pk, pv, kr, vr) \
    U64_VEC  kr##0 = U64_LD((pk)+0*KV64_L), kr##1 = U64_LD((pk)+1*KV64_L), \
             kr##2 = U64_LD((pk)+2*KV64_L), kr##3 = U64_LD((pk)+3*KV64_L), \
             kr##4 = U64_LD((pk)+4*KV64_L), kr##5 = U64_LD((pk)+5*KV64_L), \
             kr##6 = U64_LD((pk)+6*KV64_L), kr##7 = U64_LD((pk)+7*KV64_L); \
    U64_LD8_V((pv), vr)
#define U64_ST8_KV(pk, pv, kr, vr) do { \
    U64_ST((pk)+0*KV64_L, kr##0); U64_ST((pk)+1*KV64_L, kr##1); U64_ST((pk)+2*KV64_L, kr##2); U64_ST((pk)+3*KV64_L, kr##3); \
    U64_ST((pk)+4*KV64_L, kr##4); U64_ST((pk)+5*KV64_L, kr##5); U64_ST((pk)+6*KV64_L, kr##6); U64_ST((pk)+7*KV64_L, kr##7); \
    U64_VST((pv)+0*KV64_L, vr##0); U64_VST((pv)+1*KV64_L, vr##1); U64_VST((pv)+2*KV64_L, vr##2); U64_VST((pv)+3*KV64_L, vr##3); \
    U64_VST((pv)+4*KV64_L, vr##4); U64_VST((pv)+5*KV64_L, vr##5); U64_VST((pv)+6*KV64_L, vr##6); U64_VST((pv)+7*KV64_L, vr##7); \
} while (0)

TTSORT_NOINLINE static void KV_FN(u64_load8_sort)(const void *keys, const uint64_t *vals,
                                                  long long off, int key_mode, U64_VEC vx,
                                                  int64_t *dk, uint64_t *dv) {
    U64_LOAD8_KEYS(keys, off, key_mode, vx, k);
    U64_LOAD8_VALS(vals, off, v);
    KV_FN(u64_sort8_reg)(&k0,&v0,&k1,&v1,&k2,&v2,&k3,&v3,&k4,&v4,&k5,&v5,&k6,&v6,&k7,&v7);
    U64_ST8_KV(dk, dv, k, v);
}

TTSORT_NOINLINE static void KV_FN(u64_v8_mem)(int64_t *pk, uint64_t *pv, int desc) {
    U64_LD8_KV(pk, pv, k, v);
    if (!desc) {
        KV_FN(u64_v8_reg)(&k0,&v0,&k1,&v1,&k2,&v2,&k3,&v3,&k4,&v4,&k5,&v5,&k6,&v6,&k7,&v7);
    } else {
        KV_FN(kv64_mm)(&k4,&v4,&k0,&v0); KV_FN(kv64_mm)(&k5,&v5,&k1,&v1);
        KV_FN(kv64_mm)(&k6,&v6,&k2,&v2); KV_FN(kv64_mm)(&k7,&v7,&k3,&v3);
        KV_FN(kv64_mm)(&k2,&v2,&k0,&v0); KV_FN(kv64_mm)(&k3,&v3,&k1,&v1);
        KV_FN(kv64_mm)(&k6,&v6,&k4,&v4); KV_FN(kv64_mm)(&k7,&v7,&k5,&v5);
        KV_FN(kv64_mm)(&k1,&v1,&k0,&v0); KV_FN(kv64_mm)(&k3,&v3,&k2,&v2);
        KV_FN(kv64_mm)(&k5,&v5,&k4,&v4); KV_FN(kv64_mm)(&k7,&v7,&k6,&v6);
    }
    U64_ST8_KV(pk, pv, k, v);
}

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
    U64_VEC vx = U64_SET1(xormask);
    U64_VEC ak0 = KV_FN(u64_vload_key)(keys, 0, key_mode, vx);
    U64_VVEC av0 = KV_FN(u64_vload_val)(vals, 0);
    long long i = KV64_L;
    if (i + 4 * KV64_L <= n) {
        U64_VEC ak1 = KV_FN(u64_vload_key)(keys, 1*KV64_L, key_mode, vx);
        U64_VEC ak2 = KV_FN(u64_vload_key)(keys, 2*KV64_L, key_mode, vx);
        U64_VEC ak3 = KV_FN(u64_vload_key)(keys, 3*KV64_L, key_mode, vx);
        U64_VVEC av1 = KV_FN(u64_vload_val)(vals, 1*KV64_L);
        U64_VVEC av2 = KV_FN(u64_vload_val)(vals, 2*KV64_L);
        U64_VVEC av3 = KV_FN(u64_vload_val)(vals, 3*KV64_L);
        i = 4 * KV64_L;
        for (; i + 4 * KV64_L <= n; i += 4 * KV64_L) {
            int km = key_mode; KV_HIDE_COND(km);
            U64_LOAD4_KEYS(keys, i, km, vx, b0, b1, b2, b3);
            KV_FN(kv64_vmin)(&ak0, &av0, b0, KV_FN(u64_vload_val)(vals, i + 0*KV64_L));
            KV_FN(kv64_vmin)(&ak1, &av1, b1, KV_FN(u64_vload_val)(vals, i + 1*KV64_L));
            KV_FN(kv64_vmin)(&ak2, &av2, b2, KV_FN(u64_vload_val)(vals, i + 2*KV64_L));
            KV_FN(kv64_vmin)(&ak3, &av3, b3, KV_FN(u64_vload_val)(vals, i + 3*KV64_L));
        }
        KV_FN(kv64_vmin)(&ak0, &av0, ak1, av1); KV_FN(kv64_vmin)(&ak2, &av2, ak3, av3);
        KV_FN(kv64_vmin)(&ak0, &av0, ak2, av2);
    }
    for (; i + KV64_L <= n; i += KV64_L) {
        int km = key_mode; KV_HIDE_COND(km);
        KV_FN(kv64_vmin)(&ak0, &av0, KV_FN(u64_vload_key)(keys, i, km, vx), KV_FN(u64_vload_val)(vals, i));
    }
    U64_ST(bk, ak0); U64_VST(bv, av0);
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
    U64_VEC vx = U64_SET1(xormask);
    U64_LOAD4_KEYS(keys, 0, key_mode, vx, ak0, ak1, ak2, ak3);
    U64_VVEC av0 = KV_FN(u64_vload_val)(vals, 0*KV64_L), av1 = KV_FN(u64_vload_val)(vals, 1*KV64_L);
    U64_VVEC av2 = KV_FN(u64_vload_val)(vals, 2*KV64_L), av3 = KV_FN(u64_vload_val)(vals, 3*KV64_L);
    KV_FN(kv64_mm)(&ak0,&av0,&ak1,&av1); KV_FN(kv64_mm)(&ak2,&av2,&ak3,&av3);
    KV_FN(kv64_mm)(&ak0,&av0,&ak2,&av2); KV_FN(kv64_mm)(&ak1,&av1,&ak3,&av3);
    KV_FN(kv64_mm)(&ak1,&av1,&ak2,&av2);
    long long i = 4 * KV64_L;
    for (; i + 4 * KV64_L <= n; i += 4 * KV64_L) {
        int km = key_mode; KV_HIDE_COND(km);
        U64_LOAD4_KEYS(keys, i, km, vx, bk4, bk5, bk6, bk7);
        U64_VVEC bv4 = KV_FN(u64_vload_val)(vals, i+0*KV64_L), bv5 = KV_FN(u64_vload_val)(vals, i+1*KV64_L);
        U64_VVEC bv6 = KV_FN(u64_vload_val)(vals, i+2*KV64_L), bv7 = KV_FN(u64_vload_val)(vals, i+3*KV64_L);
        KV_FN(kv64_mm)(&bk4,&bv4,&bk6,&bv6); KV_FN(kv64_mm)(&bk5,&bv5,&bk7,&bv7);
        KV_FN(kv64_mm)(&ak0,&av0,&bk6,&bv6); KV_FN(kv64_mm)(&ak1,&av1,&bk5,&bv5);
        KV_FN(kv64_vmin)(&ak2,&av2,bk7,bv7); KV_FN(kv64_vmin)(&ak3,&av3,bk4,bv4);
        KV_FN(kv64_mm)(&ak0,&av0,&ak1,&av1); KV_FN(kv64_mm)(&ak2,&av2,&ak3,&av3);
        KV_FN(kv64_vmin)(&bk5,&bv5,bk6,bv6);
        KV_FN(kv64_mm)(&ak1,&av1,&ak2,&av2); KV_FN(kv64_vmin)(&ak3,&av3,bk5,bv5);
        KV_FN(kv64_mm)(&ak0,&av0,&ak1,&av1); KV_FN(kv64_mm)(&ak2,&av2,&ak3,&av3);
    }
    U64_ST(bk+0*KV64_L, ak0); U64_ST(bk+1*KV64_L, ak1); U64_ST(bk+2*KV64_L, ak2); U64_ST(bk+3*KV64_L, ak3);
    U64_VST(bv+0*KV64_L, av0); U64_VST(bv+1*KV64_L, av1); U64_VST(bv+2*KV64_L, av2); U64_VST(bv+3*KV64_L, av3);
    KV_FN(u64_finish)(bk, bv, 4 * KV64_L, keys, vals, i, n, k, ok, ov, key_mode, xormask);
    ttsort_secure_zero(bk, sizeof bk);
    ttsort_secure_zero(bv, sizeof bv);
}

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
    U64_VEC vx = U64_SET1(xormask);
    KV_FN(u64_load8_sort)(keys, vals, 0, key_mode, vx, bk, bv);
    long long i = 8 * KV64_L;
#if KV_BACKEND == 3
    U64_LD8_KV(bk, bv, ak, av);
    for (; i + 8 * KV64_L <= n; i += 8 * KV64_L) {
        int km = key_mode; KV_HIDE_COND(km);
        U64_LOAD8_KEYS(keys, i, km, vx, ck);
        U64_LOAD8_VALS(vals, i, cv);
        KV_FN(u64_sort8_reg)(&ck0,&cv0,&ck1,&cv1,&ck2,&cv2,&ck3,&cv3,&ck4,&cv4,&ck5,&cv5,&ck6,&cv6,&ck7,&cv7);
        KV_FN(kv64_vmin)(&ak0,&av0,ck7,cv7); KV_FN(kv64_vmin)(&ak1,&av1,ck6,cv6);
        KV_FN(kv64_vmin)(&ak2,&av2,ck5,cv5); KV_FN(kv64_vmin)(&ak3,&av3,ck4,cv4);
        KV_FN(kv64_vmin)(&ak4,&av4,ck3,cv3); KV_FN(kv64_vmin)(&ak5,&av5,ck2,cv2);
        KV_FN(kv64_vmin)(&ak6,&av6,ck1,cv1); KV_FN(kv64_vmin)(&ak7,&av7,ck0,cv0);
        KV_FN(u64_v8_reg)(&ak0,&av0,&ak1,&av1,&ak2,&av2,&ak3,&av3,&ak4,&av4,&ak5,&av5,&ak6,&av6,&ak7,&av7);
    }
    U64_ST8_KV(bk, bv, ak, av);
#else
    for (; i + 8 * KV64_L <= n; i += 8 * KV64_L) {
        int64_t *ek = bk + 8 * KV64_L;
        uint64_t *ev = bv + 8 * KV64_L;
        KV_FN(u64_load8_sort)(keys, vals, i, key_mode, vx, ek, ev);
        for (int j = 0; j < 8; j++) {
            U64_VEC ak = U64_LD(bk + j * KV64_L);
            U64_VVEC av = U64_VLD(bv + j * KV64_L);
            KV_FN(kv64_vmin)(&ak, &av, U64_LD(ek + (7 - j) * KV64_L), U64_VLD(ev + (7 - j) * KV64_L));
            U64_ST(bk + j * KV64_L, ak); U64_VST(bv + j * KV64_L, av);
        }
        KV_FN(u64_v8_mem)(bk, bv, 0);
    }
#endif
    KV_FN(u64_finish)(bk, bv, 8 * KV64_L, keys, vals, i, n, k, ok, ov, key_mode, xormask);
    ttsort_secure_zero(bk, sizeof bk);
    ttsort_secure_zero(bv, sizeof bv);
}

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void KV_FN(u64_merge16)(int64_t *bk, uint64_t *bv, int rev) {
    for (int j = 0; j < 8; j++) {
        int hi = rev ? (15 - j) : (8 + j);
        U64_VEC ak = U64_LD(bk + j * KV64_L), ck = U64_LD(bk + hi * KV64_L);
        U64_VVEC av = U64_VLD(bv + j * KV64_L), cv = U64_VLD(bv + hi * KV64_L);
        KV_FN(kv64_mm)(&ak, &av, &ck, &cv);
        U64_ST(bk + j * KV64_L, ak); U64_ST(bk + hi * KV64_L, ck);
        U64_VST(bv + j * KV64_L, av); U64_VST(bv + hi * KV64_L, cv);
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
    U64_VEC vx = U64_SET1(xormask);
    KV_FN(u64_load8_sort)(keys, vals, 0, key_mode, vx, bk, bv);
    KV_FN(u64_load8_sort)(keys, vals, 8 * KV64_L, key_mode, vx, bk + 8 * KV64_L, bv + 8 * KV64_L);
    KV_FN(u64_merge16)(bk, bv, 1);

    long long i = 16 * KV64_L;
    for (; i + 8 * KV64_L <= n; i += 8 * KV64_L) {
        int64_t *ek = bk + 16 * KV64_L;
        uint64_t *ev = bv + 16 * KV64_L;
        KV_FN(u64_load8_sort)(keys, vals, i, key_mode, vx, ek, ev);
        for (int j = 0; j < 8; j++) {
            U64_VEC ck = U64_LD(bk + (8 + j) * KV64_L);
            U64_VVEC cv = U64_VLD(bv + (8 + j) * KV64_L);
            KV_FN(kv64_vmin)(&ck, &cv, U64_LD(ek + (7 - j) * KV64_L), U64_VLD(ev + (7 - j) * KV64_L));
            U64_ST(bk + (8 + j) * KV64_L, ck); U64_VST(bv + (8 + j) * KV64_L, cv);
        }
        KV_FN(u64_v8_mem)(bk + 8 * KV64_L, bv + 8 * KV64_L, 1);
        KV_FN(u64_merge16)(bk, bv, 0);
    }
    KV_FN(u64_finish)(bk, bv, 16 * KV64_L, keys, vals, i, n, k, ok, ov, key_mode, xormask);
    ttsort_secure_zero(bk, sizeof bk);
    ttsort_secure_zero(bv, sizeof bv);
}
#endif /* TTSORT_MAX_STACK_BYTES >= 4096 */
#endif

TTSORT_NOINLINE static void KV_FN(argtopk_inplace_u64)(const void *keys, long long n, long long k,
                                                       uint64_t *out_idx, int key_mode,
                                                       uint64_t xormask) {
    uint64_t prev_k = 0ULL, prev_i = 0ULL;
    for (long long j = 0; j < k; j++) {
        uint64_t best_k = 0xFFFFFFFFFFFFFFFFULL;
        uint64_t best_i = 0xFFFFFFFFFFFFFFFFULL;
        uint64_t has = 0ULL;
        for (long long i = 0; i < n; i++) {
            int km = key_mode; KV_HIDE_COND(km);
            uint64_t ck = (uint64_t)KV_FN(u64_load_scalar)(keys, i, km, xormask) ^ 0x8000000000000000ULL;
            uint64_t ci = (uint64_t)i;
            uint64_t gt_prev = 1ULL;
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
        prev_k = best_k;
        prev_i = best_i;
        out_idx[j] = best_i;
    }
}

TTSORT_NOINLINE static void KV_FN(topk_u64_general)(const void *keys, const uint64_t *vals,
                                                    long long n, long long k, void *ok, uint64_t *ov,
                                                    int key_mode, uint64_t xormask,
                                                    void *scratch, size_t scratch_bytes) {
    uint64_t Bu = 8ULL;
    int ov_b = 0;
    while (Bu < (uint64_t)k) {
        if (Bu > (UINT64_MAX >> 3)) { ov_b = 1; break; }
        Bu <<= 1;
    }
    long long B = ov_b ? 0 : (long long)Bu;
    TTSORT_ALIGN64 int64_t stack_k[KV_U64_STACK];
    TTSORT_ALIGN64 uint64_t stack_v[KV_U64_STACK];
    int64_t *bk = NULL;
    uint64_t *bv = NULL;
    int heap_owned = 0;
    size_t need = ov_b ? 0u : ttsort_checked_mul_size(Bu << 1, (uint64_t)(sizeof(int64_t) + sizeof(uint64_t)));
    size_t avail = 0u;
    void *sc = ttsort_align8_scratch(scratch, scratch_bytes, &avail);

    if (need != 0u && sc != NULL && avail >= need) {
        bk = (int64_t *)sc;
        bv = (uint64_t *)(bk + 2 * B);
    } else if (!ov_b && 2 * B <= KV_U64_STACK) {
        bk = stack_k;
        bv = stack_v;
    } else if (need != 0u) {
        void *mem = ttsort_alloc(2 * B, sizeof(int64_t) + sizeof(uint64_t));
        if (mem) {
            bk = (int64_t *)mem;
            bv = (uint64_t *)(bk + 2 * B);
            heap_owned = 1;
        }
    }

    if (!bk) {
        if (!ok) {
            KV_FN(argtopk_inplace_u64)(keys, n, k, ov, key_mode, xormask);
            return;
        }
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
            if (i < k) {
                KV_FN(u64_store_scalar)(ok, i, ck, km, xormask);
                ov[i] = cv;
            }
        }
        return;
    }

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
            U64_VEC k0 = U64_LD(ak + j); U64_VVEC v0 = U64_VLD(av + j);
            KV_FN(kv64_vmin)(&k0, &v0, U64_LD(ck + j), U64_VLD(cv + j));
            U64_ST(ak + j, k0); U64_VST(av + j, v0);
        }
#else
        for (long long j = 0; j < B; j++) ttsort_ct_minmax_kv64(&ak[j], &av[j], &ck[j], &cv[j]);
#endif
        KV_FN(kv64_v_pow2)(ak, av, B, 0);
    }
    KV_FN(u64_finish)(ak, av, B, keys, vals, pos, n, k, ok, ov, key_mode, xormask);
    if (heap_owned) ttsort_free_zero(bk, need);
    else if (bk == stack_k) {
        ttsort_secure_zero(stack_k, (size_t)(2 * B) * sizeof(int64_t));
        ttsort_secure_zero(stack_v, (size_t)(2 * B) * sizeof(uint64_t));
    } else {
        ttsort_secure_zero(bk, need);
    }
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
    if (k <= 8)  { KV_FN(topk_u64_k8)(keys, vals, n, k, ok, ov, key_mode, xormask); return; }
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (k <= 16) { KV_FN(topk_u64_k16)(keys, vals, n, k, ok, ov, key_mode, xormask); return; }
#endif
#endif
    KV_FN(topk_u64_general)(keys, vals, n, k, ok, ov, key_mode, xormask, scratch, scratch_bytes);
}

void KV_FN(topk_kv_u64_u64)(const uint64_t *keys, const uint64_t *vals, long long n, long long k,
                            uint64_t *out_keys, uint64_t *out_vals, int largest,
                            void *scratch, size_t scratch_bytes) {
    uint64_t xormask = largest ? 0x7FFFFFFFFFFFFFFFULL : 0x8000000000000000ULL;
    KV_FN(topk_u64_dispatch)(keys, vals, n, k, out_keys, out_vals, KV_KM_RAW64, xormask, scratch, scratch_bytes);
}

void KV_FN(topk_kv_f32_u64)(const float *keys, const uint64_t *vals, long long n, long long k,
                            float *out_keys, uint64_t *out_vals, int largest,
                            void *scratch, size_t scratch_bytes) {
    uint64_t xormask = largest ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
    KV_FN(topk_u64_dispatch)(keys, vals, n, k, out_keys, out_vals, KV_KM_F32, xormask, scratch, scratch_bytes);
}

void KV_FN(topk_kv_f64_u64)(const double *keys, const uint64_t *vals, long long n, long long k,
                            double *out_keys, uint64_t *out_vals, int largest,
                            void *scratch, size_t scratch_bytes) {
    uint64_t xormask = largest ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
    KV_FN(topk_u64_dispatch)(keys, vals, n, k, out_keys, out_vals, KV_KM_F64, xormask, scratch, scratch_bytes);
}

/* Fused streaming argtopk (0..n-1 synthesized in registers). */

void KV_FN(argtopk_i32)(const int32_t *keys, long long n, long long k, uint64_t *out_idx,
                        int largest, void *scratch, size_t scratch_bytes) {
    uint64_t xormask = largest ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
    if ((uint64_t)n <= 0x100000000ULL) {
        KV_FN(topk_pk32_dispatch)((const uint32_t *)keys, NULL, n, k, NULL, NULL, out_idx,
                                  0u, xormask, scratch, scratch_bytes);
    } else {
        KV_FN(topk_u64_dispatch)(keys, NULL, n, k, NULL, out_idx, KV_KM_I32, xormask,
                                 scratch, scratch_bytes);
    }
}

void KV_FN(argtopk_u32)(const uint32_t *keys, long long n, long long k, uint64_t *out_idx,
                        int largest, void *scratch, size_t scratch_bytes) {
    if ((uint64_t)n <= 0x100000000ULL) {
        uint64_t xormask = largest ? 0x7FFFFFFFFFFFFFFFULL : 0x8000000000000000ULL;
        KV_FN(topk_pk32_dispatch)(keys, NULL, n, k, NULL, NULL, out_idx,
                                  0u, xormask, scratch, scratch_bytes);
    } else {
        uint64_t xormask = largest ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
        KV_FN(topk_u64_dispatch)(keys, NULL, n, k, NULL, out_idx, KV_KM_U32, xormask,
                                 scratch, scratch_bytes);
    }
}

void KV_FN(argtopk_f32)(const float *keys, long long n, long long k, uint64_t *out_idx,
                        int largest, void *scratch, size_t scratch_bytes) {
    uint64_t xormask = largest ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
    if ((uint64_t)n <= 0x100000000ULL) {
        KV_FN(topk_pk32_dispatch)((const uint32_t *)keys, NULL, n, k, NULL, NULL, out_idx,
                                  0xFFFFFFFFu, xormask, scratch, scratch_bytes);
    } else {
        KV_FN(topk_u64_dispatch)(keys, NULL, n, k, NULL, out_idx, KV_KM_F32, xormask,
                                 scratch, scratch_bytes);
    }
}

void KV_FN(argtopk_i64)(const int64_t *keys, long long n, long long k, uint64_t *out_idx,
                        int largest, void *scratch, size_t scratch_bytes) {
    uint64_t xormask = largest ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
    KV_FN(topk_u64_dispatch)(keys, NULL, n, k, NULL, out_idx, KV_KM_RAW64, xormask,
                             scratch, scratch_bytes);
}

void KV_FN(argtopk_u64)(const uint64_t *keys, long long n, long long k, uint64_t *out_idx,
                        int largest, void *scratch, size_t scratch_bytes) {
    uint64_t xormask = largest ? 0x7FFFFFFFFFFFFFFFULL : 0x8000000000000000ULL;
    KV_FN(topk_u64_dispatch)(keys, NULL, n, k, NULL, out_idx, KV_KM_RAW64, xormask,
                             scratch, scratch_bytes);
}

void KV_FN(argtopk_f64)(const double *keys, long long n, long long k, uint64_t *out_idx,
                        int largest, void *scratch, size_t scratch_bytes) {
    uint64_t xormask = largest ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
    KV_FN(topk_u64_dispatch)(keys, NULL, n, k, NULL, out_idx, KV_KM_F64, xormask,
                             scratch, scratch_bytes);
}

/* Constant-time argsort (read-only keys, writes permutation indices 0..n-1). */

TTSORT_NOINLINE static void KV_FN(init_idx_u64)(uint64_t *out_idx, long long n) {
    long long i = 0;
#if KV_BACKEND == 3
    __m512i step = _mm512_set1_epi64(8);
    __m512i cur = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    for (; i + 8 <= n; i += 8) {
        _mm512_storeu_si512((void *)(out_idx + i), cur);
        cur = _mm512_add_epi64(cur, step);
    }
#elif KV_BACKEND == 2
    __m256i step = _mm256_set1_epi64x(4);
    __m256i cur = _mm256_setr_epi64x(0, 1, 2, 3);
    for (; i + 4 <= n; i += 4) {
        _mm256_storeu_si256((__m256i *)(out_idx + i), cur);
        cur = _mm256_add_epi64(cur, step);
    }
#elif KV_BACKEND == 4
    static const uint64_t idx2[2] = {0ULL, 1ULL};
    uint64x2_t step = vdupq_n_u64(2ULL);
    uint64x2_t cur = vld1q_u64(idx2);
    for (; i + 2 <= n; i += 2) {
        vst1q_u64(out_idx + i, cur);
        cur = vaddq_u64(cur, step);
    }
#endif
    TTSORT_NOVEC
    for (; i < n; i++) out_idx[i] = (uint64_t)i;
}

TTSORT_NOINLINE static void KV_FN(argsort32_impl)(const void *keys, long long n,
                                                  uint64_t *out_idx, int mode, int descending,
                                                  void *scratch, size_t scratch_bytes) {
    if (n <= 0) return;
    if (n == 1) { out_idx[0] = 0ULL; return; }
    TTSORT_ALIGN64 int32_t stack_k[KV_ARGSORT32_STACK];
    int32_t *buf = NULL;
    int heap_owned = 0;
    size_t need = ttsort_checked_mul_size((uint64_t)n, (uint64_t)sizeof(int32_t));
    size_t avail = 0u;
    void *sc = ttsort_align8_scratch(scratch, scratch_bytes, &avail);

    if (need != 0u && sc != NULL && avail >= need) {
        buf = (int32_t *)sc;
    } else if (n <= KV_ARGSORT32_STACK) {
        buf = stack_k;
    } else if (need != 0u) {
        buf = (int32_t *)ttsort_alloc(n, sizeof(int32_t));
        heap_owned = (buf != NULL);
    }

    if (!buf) {
        int km = (mode == 2) ? KV_KM_F32 : ((mode == 1) ? KV_KM_U32 : KV_KM_I32);
        uint64_t xormask = descending ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
        KV_FN(argtopk_inplace_u64)(keys, n, n, out_idx, km, xormask);
        return;
    }

    KV_FN(init_idx_u64)(out_idx, n);
    memcpy(buf, keys, need);
    if (mode == 0) {
        if (descending) KV_FN(kv_xor_u32)((uint32_t *)buf, n, 0xFFFFFFFFu);
    } else if (mode == 1) {
        KV_FN(kv_xor_u32)((uint32_t *)buf, n, descending ? 0x7FFFFFFFu : 0x80000000u);
    } else {
        if (descending) KV_FN(kv_flip_f32_down_in)((float *)buf, n);
        else            KV_FN(kv_flip_f32)((float *)buf, n);
    }
    KV_FN(kv3264_sort_any)(buf, out_idx, n);
    if (heap_owned) ttsort_free_zero(buf, need);
    else ttsort_secure_zero(buf, need);
}

TTSORT_NOINLINE static void KV_FN(argsort64_impl)(const void *keys, long long n,
                                                  uint64_t *out_idx, int mode, int descending,
                                                  void *scratch, size_t scratch_bytes) {
    if (n <= 0) return;
    if (n == 1) { out_idx[0] = 0ULL; return; }
    TTSORT_ALIGN64 int64_t stack_k[KV_ARGSORT64_STACK];
    int64_t *buf = NULL;
    int heap_owned = 0;
    size_t need = ttsort_checked_mul_size((uint64_t)n, (uint64_t)sizeof(int64_t));
    size_t avail = 0u;
    void *sc = ttsort_align8_scratch(scratch, scratch_bytes, &avail);

    if (need != 0u && sc != NULL && avail >= need) {
        buf = (int64_t *)sc;
    } else if (n <= KV_ARGSORT64_STACK) {
        buf = stack_k;
    } else if (need != 0u) {
        buf = (int64_t *)ttsort_alloc(n, sizeof(int64_t));
        heap_owned = (buf != NULL);
    }

    if (!buf) {
        int km = (mode == 2) ? KV_KM_F64 : KV_KM_RAW64;
        uint64_t xormask = (mode == 1)
            ? (descending ? 0x7FFFFFFFFFFFFFFFULL : 0x8000000000000000ULL)
            : (descending ? 0xFFFFFFFFFFFFFFFFULL : 0ULL);
        KV_FN(argtopk_inplace_u64)(keys, n, n, out_idx, km, xormask);
        return;
    }

    KV_FN(init_idx_u64)(out_idx, n);
    memcpy(buf, keys, need);
    if (mode == 0) {
        if (descending) KV_FN(kv_xor_u64)((uint64_t *)buf, n, 0xFFFFFFFFFFFFFFFFULL);
    } else if (mode == 1) {
        KV_FN(kv_xor_u64)((uint64_t *)buf, n, descending ? 0x7FFFFFFFFFFFFFFFULL : 0x8000000000000000ULL);
    } else {
        if (descending) KV_FN(kv_flip_f64_down_in)((double *)buf, n);
        else            KV_FN(kv_flip_f64)((double *)buf, n);
    }
    KV_FN(kv64_sort_any)(buf, out_idx, n);
    if (heap_owned) ttsort_free_zero(buf, need);
    else ttsort_secure_zero(buf, need);
}

void KV_FN(argsort_i32)(const int32_t *keys, long long n, uint64_t *out_idx,
                        int descending, void *scratch, size_t scratch_bytes) {
    KV_FN(argsort32_impl)(keys, n, out_idx, 0, descending, scratch, scratch_bytes);
}
void KV_FN(argsort_u32)(const uint32_t *keys, long long n, uint64_t *out_idx,
                        int descending, void *scratch, size_t scratch_bytes) {
    KV_FN(argsort32_impl)(keys, n, out_idx, 1, descending, scratch, scratch_bytes);
}
void KV_FN(argsort_f32)(const float *keys, long long n, uint64_t *out_idx,
                        int descending, void *scratch, size_t scratch_bytes) {
    KV_FN(argsort32_impl)(keys, n, out_idx, 2, descending, scratch, scratch_bytes);
}
void KV_FN(argsort_i64)(const int64_t *keys, long long n, uint64_t *out_idx,
                        int descending, void *scratch, size_t scratch_bytes) {
    KV_FN(argsort64_impl)(keys, n, out_idx, 0, descending, scratch, scratch_bytes);
}
void KV_FN(argsort_u64)(const uint64_t *keys, long long n, uint64_t *out_idx,
                        int descending, void *scratch, size_t scratch_bytes) {
    KV_FN(argsort64_impl)(keys, n, out_idx, 1, descending, scratch, scratch_bytes);
}
void KV_FN(argsort_f64)(const double *keys, long long n, uint64_t *out_idx,
                        int descending, void *scratch, size_t scratch_bytes) {
    KV_FN(argsort64_impl)(keys, n, out_idx, 2, descending, scratch, scratch_bytes);
}

#undef KV_PK32_STACK
#undef KV_U64_STACK
#undef KV_ARGSORT32_STACK
#undef KV_ARGSORT64_STACK
#undef KV_KM_RAW64
#undef KV_KM_F32
#undef KV_KM_F64
#undef KV_KM_I32
#undef KV_KM_U32
#undef KV_CAT2
#undef KV_CAT
#undef KV_FN
#undef KV_AINLINE
#undef KV_NO_PBLEND
#undef KV_BARRIER_V512
#undef KV_HIDE_COND
#undef KV_DEF_SORT_SIMD
#undef KV_DEF_SORT_CORE
#undef KV32_L
#undef KV64_L
#undef PK64_VEC
#undef PK64_FMVEC
#undef PK64_FMSET1
#undef PK64_SET1
#undef PK64_LD64
#undef PK64_ST64
#undef PK64_MM
#undef PK64_VMIN
#undef PK64_LOAD8
#undef PK64_LD8_MEM
#undef PK64_ST8_MEM
#undef U64_VEC
#undef U64_LD
#undef U64_ST
#undef U64_XOR
#undef U64_SET1
#undef U64_VVEC
#undef U64_VLD
#undef U64_VST
#undef U64_LOAD4_KEYS
#undef U64_LOAD8_KEYS
#undef U64_LOAD8_VALS
#undef U64_LD8_V
#undef U64_LD8_KV
#undef U64_ST8_KV
#undef KV_PFX
#undef KV_BACKEND
#undef KV_SORT_INT64
