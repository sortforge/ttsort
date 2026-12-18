/*
 * Parameterized AVX-512 64-bit sorting engine (int64x8 or native uint64x8).
 *
 * Included by ttsort_avx512.c for signed int64_t and native unsigned uint64_t.
 */

#define A564_CAT2(a, b) a##_##b
#define A564_CAT(a, b)  A564_CAT2(a, b)
#define A564_FN(name)   A564_CAT(A512_64_PFX, name)
#ifdef A512_64_NATIVE_UINT
#define A564_PUB_SORT   ttsort_avx512_uint64
#else
#define A564_PUB_SORT   ttsort_avx512_int64
#endif
#define A564_SMM(a, b)  A512_64_SCALAR_MM(&(a), &(b))

static inline __m512i A564_FN(tail_load)(const A512_64_TY *ptr, long long rem) {
    return _mm512_mask_loadu_epi64(_mm512_set1_epi64(A512_64_INF), tt512_mask8(rem), ptr);
}

static inline void A564_FN(tail_store)(A512_64_TY *ptr, long long rem, __m512i v) {
    _mm512_mask_storeu_epi64(ptr, tt512_mask8(rem), v);
}

static inline __m512i A564_FN(V_8_reg)(__m512i v) {
    __m512i p = _mm512_shuffle_i64x2(v, v, 0x4E);
    v = A512_64_MMAX(A512_64_MIN(v, p), 0xF0u, v, p);
    p = _mm512_permutex_epi64(v, 0x4E);
    v = A512_64_MMAX(A512_64_MIN(v, p), 0xCCu, v, p);
    p = _mm512_permutex_epi64(v, 0xB1);
    return A512_64_MMAX(A512_64_MIN(v, p), 0xAAu, v, p);
}

static inline __m512i A564_FN(sort_8_reg)(__m512i v) {
    __m512i p = _mm512_permutex_epi64(v, 0xB1);
    v = A512_64_MMAX(A512_64_MIN(v, p), 0xAAu, v, p);
    p = _mm512_permutex_epi64(v, 0x1B);
    v = A512_64_MMAX(A512_64_MIN(v, p), 0xCCu, v, p);
    p = _mm512_permutex_epi64(v, 0xB1);
    v = A512_64_MMAX(A512_64_MIN(v, p), 0xAAu, v, p);
    p = tt512_rev8_i64(v);
    v = A512_64_MMAX(A512_64_MIN(v, p), 0xF0u, v, p);
    p = _mm512_permutex_epi64(v, 0x4E);
    v = A512_64_MMAX(A512_64_MIN(v, p), 0xCCu, v, p);
    p = _mm512_permutex_epi64(v, 0xB1);
    return A512_64_MMAX(A512_64_MIN(v, p), 0xAAu, v, p);
}

#define VPM_PFX               A512_64_PFX
#define VPM_TY                A512_64_TY
#define VPM_VEC               __m512i
#define VPM_LOAD              LOAD512
#define VPM_STORE             STORE512
#define VPM_MM                A512_64_MM
#define VPM_REV               tt512_rev8_i64
#define VPM_LANES             8
#define VPM_EMIT_3X           1
#define VPM_REGS_32           1
#define VPM_ENABLE_BLOCKED_F4 1
#include "ttsort_vpm.inc"

#define LM_PFX           A512_64_PFX
#define LM_TY            A512_64_TY
#define LM_VEC           __m512i
#define LM_LOAD          LOAD512
#define LM_STORE         STORE512
#define LM_MM            A512_64_MM
#define LM_SCALAR_MM     A512_64_SCALAR_MM
#define LM_TAIL_LOAD     A564_FN(tail_load)
#define LM_TAIL_STORE    A564_FN(tail_store)
#define LM_LANES         8
#define LM_MIN_Q         64
#define LM_EMIT_1STAGE_2 1
#define LM_SMALL_V_DECLS static void A564_FN(vtail_masked)(A512_64_TY *x, long long n);
#define LM_SMALL_V_HOOK  if (n <= 128) { A564_FN(vtail_masked)(x, n); return; }
#include "ttsort_merge.inc"

static inline void A564_FN(lane_r1)(__m512i *vk, __m512i *vm) {
    __m512i a = *vk, vp = _mm512_permutex_epi64(*vm, 0xB1);
    __m512i lo = A512_64_MIN(a, vp), hi = A512_64_MAX(a, vp);
    *vk = _mm512_mask_mov_epi64(lo, 0xAAu, hi);
    *vm = _mm512_permutex_epi64(_mm512_mask_mov_epi64(hi, 0xAAu, lo), 0xB1);
}

static inline void A564_FN(lane_r2)(__m512i *vk, __m512i *vm) {
    __m512i a = *vk, vp = _mm512_permutex_epi64(*vm, 0x1B);
    __m512i lo = A512_64_MIN(a, vp), hi = A512_64_MAX(a, vp);
    __m512i nk = _mm512_mask_mov_epi64(lo, 0xCCu, hi);
    __m512i nm = _mm512_permutex_epi64(_mm512_mask_mov_epi64(hi, 0xCCu, lo), 0x1B);
    __m512i pk = _mm512_permutex_epi64(nk, 0xB1);
    __m512i pm = _mm512_permutex_epi64(nm, 0xB1);
    *vk = A512_64_MMAX(A512_64_MIN(nk, pk), 0xAAu, nk, pk);
    *vm = A512_64_MMAX(A512_64_MIN(nm, pm), 0xAAu, nm, pm);
}

static inline void A564_FN(lane_r4)(__m512i *vk, __m512i *vm, __m512i p4) {
    __m512i a = *vk, vp = _mm512_permutexvar_epi64(p4, *vm);
    __m512i lo = A512_64_MIN(a, vp), hi = A512_64_MAX(a, vp);
    __m512i nk = _mm512_mask_mov_epi64(lo, 0xF0u, hi);
    __m512i nm = _mm512_permutexvar_epi64(p4, _mm512_mask_mov_epi64(hi, 0xF0u, lo));
    __m512i pk = _mm512_permutex_epi64(nk, 0x4E);
    nk = A512_64_MMAX(A512_64_MIN(nk, pk), 0xCCu, nk, pk);
    __m512i pm = _mm512_permutex_epi64(nm, 0x4E);
    nm = A512_64_MMAX(A512_64_MIN(nm, pm), 0xCCu, nm, pm);
    pk = _mm512_permutex_epi64(nk, 0xB1);
    nk = A512_64_MMAX(A512_64_MIN(nk, pk), 0xAAu, nk, pk);
    pm = _mm512_permutex_epi64(nm, 0xB1);
    nm = A512_64_MMAX(A512_64_MIN(nm, pm), 0xAAu, nm, pm);
    *vk = nk; *vm = nm;
}

/* 8-XMM AVX-512VL 128-bit sort_16: 4-way ILP, 13-cycle critical path, 0 cross-lane
 * vperms, and 0 ZMM instructions (eliminates Xeon License-2 frequency downclocking). */
#define A564_MM128(a, b) do { \
    __m128i tt_lo = A512_64_MIN128((a), (b)); \
    (b) = A512_64_MAX128((a), (b)); \
    (a) = tt_lo; \
} while (0)

#define A564_R1_128(vk, vm) do { \
    __m128i tt_a = _mm_unpacklo_epi64((vk), (vm)); \
    __m128i tt_b = _mm_unpackhi_epi64((vm), (vk)); \
    A564_MM128(tt_a, tt_b); \
    (vk) = _mm_unpacklo_epi64(tt_a, tt_b); \
    (vm) = _mm_unpackhi_epi64(tt_a, tt_b); \
} while (0)

#define A564_SORT16_CORE(v0,v1,v2,v3,v4,v5,v6,v7) do { \
    A564_MM128(v0, v2); A564_MM128(v1, v3); A564_MM128(v4, v6); A564_MM128(v5, v7); \
    A564_MM128(v0, v4); A564_MM128(v1, v5); A564_MM128(v2, v6); A564_MM128(v3, v7); \
    A564_MM128(v0, v1); A564_MM128(v2, v3); A564_MM128(v4, v5); A564_MM128(v6, v7); \
    A564_MM128(v2, v4); A564_MM128(v3, v5); A564_MM128(v1, v4); A564_MM128(v3, v6); \
    A564_MM128(v1, v2); A564_MM128(v3, v4); A564_MM128(v5, v6); \
    A564_R1_128(v0, v7); A564_R1_128(v1, v6); A564_R1_128(v2, v5); A564_R1_128(v3, v4); \
    A564_MM128(v0, v4); A564_MM128(v1, v5); A564_MM128(v2, v6); A564_MM128(v3, v7); \
    A564_MM128(v0, v2); A564_MM128(v1, v3); A564_MM128(v4, v6); A564_MM128(v5, v7); \
    A564_MM128(v0, v1); A564_MM128(v2, v3); A564_MM128(v4, v5); A564_MM128(v6, v7); \
} while (0)

TTSORT_NOINLINE static void A564_FN(sort_16)(A512_64_TY *x, int down) {
    __m128i v0 = _mm_loadu_si128((const __m128i *)(x + 0));
    __m128i v1 = _mm_loadu_si128((const __m128i *)(x + 2));
    __m128i v2 = _mm_loadu_si128((const __m128i *)(x + 4));
    __m128i v3 = _mm_loadu_si128((const __m128i *)(x + 6));
    __m128i v4 = _mm_loadu_si128((const __m128i *)(x + 8));
    __m128i v5 = _mm_loadu_si128((const __m128i *)(x + 10));
    __m128i v6 = _mm_loadu_si128((const __m128i *)(x + 12));
    __m128i v7 = _mm_loadu_si128((const __m128i *)(x + 14));
    A564_SORT16_CORE(v0, v1, v2, v3, v4, v5, v6, v7);
    if (!down) {
        _mm_storeu_si128((__m128i *)(x + 0),  _mm_unpacklo_epi64(v0, v1));
        _mm_storeu_si128((__m128i *)(x + 2),  _mm_unpacklo_epi64(v2, v3));
        _mm_storeu_si128((__m128i *)(x + 4),  _mm_unpacklo_epi64(v4, v5));
        _mm_storeu_si128((__m128i *)(x + 6),  _mm_unpacklo_epi64(v6, v7));
        _mm_storeu_si128((__m128i *)(x + 8),  _mm_unpackhi_epi64(v0, v1));
        _mm_storeu_si128((__m128i *)(x + 10), _mm_unpackhi_epi64(v2, v3));
        _mm_storeu_si128((__m128i *)(x + 12), _mm_unpackhi_epi64(v4, v5));
        _mm_storeu_si128((__m128i *)(x + 14), _mm_unpackhi_epi64(v6, v7));
    } else {
        _mm_storeu_si128((__m128i *)(x + 14), _mm_unpacklo_epi64(v1, v0));
        _mm_storeu_si128((__m128i *)(x + 12), _mm_unpacklo_epi64(v3, v2));
        _mm_storeu_si128((__m128i *)(x + 10), _mm_unpacklo_epi64(v5, v4));
        _mm_storeu_si128((__m128i *)(x + 8),  _mm_unpacklo_epi64(v7, v6));
        _mm_storeu_si128((__m128i *)(x + 6),  _mm_unpackhi_epi64(v1, v0));
        _mm_storeu_si128((__m128i *)(x + 4),  _mm_unpackhi_epi64(v3, v2));
        _mm_storeu_si128((__m128i *)(x + 2),  _mm_unpackhi_epi64(v5, v4));
        _mm_storeu_si128((__m128i *)(x + 0),  _mm_unpackhi_epi64(v7, v6));
    }
}

TTSORT_NOINLINE static void A564_FN(sort_8to16)(A512_64_TY *x, long long n) {
    __m128i inf = _mm_set1_epi64x(A512_64_INF);
    __mmask8 m = tt512_mask8(n - 8);
    __mmask8 m4 = m & 3u, m5 = (m >> 2) & 3u, m6 = (m >> 4) & 3u, m7 = (m >> 6) & 3u;
    __m128i v0 = _mm_loadu_si128((const __m128i *)(x + 0));
    __m128i v1 = _mm_loadu_si128((const __m128i *)(x + 2));
    __m128i v2 = _mm_loadu_si128((const __m128i *)(x + 4));
    __m128i v3 = _mm_loadu_si128((const __m128i *)(x + 6));
    __m128i v4 = _mm_mask_loadu_epi64(inf, m4, x + 8);
    __m128i v5 = _mm_mask_loadu_epi64(inf, m5, TT512_MPTR(x, 10, m5));
    __m128i v6 = _mm_mask_loadu_epi64(inf, m6, TT512_MPTR(x, 12, m6));
    __m128i v7 = _mm_mask_loadu_epi64(inf, m7, TT512_MPTR(x, 14, m7));
    A564_SORT16_CORE(v0, v1, v2, v3, v4, v5, v6, v7);
    _mm_storeu_si128((__m128i *)(x + 0), _mm_unpacklo_epi64(v0, v1));
    _mm_storeu_si128((__m128i *)(x + 2), _mm_unpacklo_epi64(v2, v3));
    _mm_storeu_si128((__m128i *)(x + 4), _mm_unpacklo_epi64(v4, v5));
    _mm_storeu_si128((__m128i *)(x + 6), _mm_unpacklo_epi64(v6, v7));
    _mm_mask_storeu_epi64(x + 8,                m4, _mm_unpackhi_epi64(v0, v1));
    _mm_mask_storeu_epi64(TT512_MPTR(x, 10, m5), m5, _mm_unpackhi_epi64(v2, v3));
    _mm_mask_storeu_epi64(TT512_MPTR(x, 12, m6), m6, _mm_unpackhi_epi64(v4, v5));
    _mm_mask_storeu_epi64(TT512_MPTR(x, 14, m7), m7, _mm_unpackhi_epi64(v6, v7));
}

#define A564_SORT32_CORE(v0,v1,v2,v3) do { \
    A512_64_MM(v0, v1); A512_64_MM(v2, v3); A512_64_MM(v0, v2); A512_64_MM(v1, v3); \
    A512_64_MM(v1, v2); \
    v3 = _mm512_permutex_epi64(v3, 0xB1); A512_64_MM(v0, v3); v1 = _mm512_permutex_epi64(v1, 0xB1); A512_64_MM(v2, v1); \
    A512_64_MM(v0, v2); A512_64_MM(v1, v3); SPLIT512_U64(v0, v2); SPLIT512_U64(v1, v3); \
    A512_64_MM(v0, v2); A512_64_MM(v1, v3); v3 = _mm512_permutex_epi64(v3, 0x1B); A512_64_MM(v0, v3); \
    v2 = _mm512_permutex_epi64(v2, 0x1B); A512_64_MM(v1, v2); A512_64_MM(v0, v1); A512_64_MM(v2, v3); \
    SPLIT512_U64(v0, v1); SPLIT512_U64(v2, v3); A512_64_MM(v0, v1); A512_64_MM(v2, v3); \
    SPLIT512_Q128_64(v0, v1); SPLIT512_Q128_64(v2, v3); A512_64_MM(v0, v1); A512_64_MM(v2, v3); \
    v3 = tt512_rev8_i64(v3); A512_64_MM(v0, v3); v1 = tt512_rev8_i64(v1); A512_64_MM(v2, v1); \
    A512_64_MM(v0, v2); A512_64_MM(v1, v3); SPLIT512_U64(v0, v2); SPLIT512_U64(v1, v3); \
    A512_64_MM(v0, v2); A512_64_MM(v1, v3); SPLIT512_H256_64(v0, v2); SPLIT512_H256_64(v1, v3); \
    A512_64_MM(v0, v2); A512_64_MM(v1, v3); SPLIT512_Q128_64(v0, v2); SPLIT512_Q128_64(v1, v3); \
    A512_64_MM(v0, v2); A512_64_MM(v1, v3); SPLIT512_U64(v0, v2); SPLIT512_U64(v1, v3); \
} while (0)

TTSORT_NOINLINE static void A564_FN(sort_32)(A512_64_TY *x, int down) {
    const __m512i tt_fidx_dn = _mm512_setr_epi64(7,6,3,2,5,4,1,0);
    __m512i v0 = LOAD512(x + 0); __m512i v1 = LOAD512(x + 8); __m512i v2 = LOAD512(x + 16); __m512i v3 = LOAD512(x + 24);
    A564_SORT32_CORE(v0, v1, v2, v3);
    if (!down) {
        STORE512(x + 0, _mm512_shuffle_i64x2(v0, v0, 0xD8)); STORE512(x + 8, _mm512_shuffle_i64x2(v2, v2, 0xD8));
        STORE512(x + 16, _mm512_shuffle_i64x2(v1, v1, 0xD8)); STORE512(x + 24, _mm512_shuffle_i64x2(v3, v3, 0xD8));
    } else {
        STORE512(x + 0, _mm512_permutexvar_epi64(tt_fidx_dn, v3)); STORE512(x + 8, _mm512_permutexvar_epi64(tt_fidx_dn, v1));
        STORE512(x + 16, _mm512_permutexvar_epi64(tt_fidx_dn, v2)); STORE512(x + 24, _mm512_permutexvar_epi64(tt_fidx_dn, v0));
    }
}

TTSORT_NOINLINE static void A564_FN(sort_16to32)(A512_64_TY *x, long long n) {
    __m512i inf = _mm512_set1_epi64(A512_64_INF);
    __mmask8 m2 = tt512_mask8(n - 16), m3 = tt512_mask8(n - 24);
    __m512i v0=LOAD512(x), v1=LOAD512(x+8);
    __m512i v2=_mm512_mask_loadu_epi64(inf, m2, x+16), v3=_mm512_mask_loadu_epi64(inf, m3, TT512_MPTR(x, 24, m3));
    A564_SORT32_CORE(v0, v1, v2, v3);
    STORE512(x, _mm512_shuffle_i64x2(v0, v0, 0xD8)); STORE512(x+8, _mm512_shuffle_i64x2(v2, v2, 0xD8));
    _mm512_mask_storeu_epi64(x+16, m2, _mm512_shuffle_i64x2(v1, v1, 0xD8)); _mm512_mask_storeu_epi64(TT512_MPTR(x, 24, m3), m3, _mm512_shuffle_i64x2(v3, v3, 0xD8));
}

#define A564_VMERGE8_REG(v0,v1,v2,v3,v4,v5,v6,v7) do { \
    A512_64_MM(v0,v4); A512_64_MM(v1,v5); A512_64_MM(v2,v6); A512_64_MM(v3,v7); \
    A512_64_MM(v0,v2); A512_64_MM(v1,v3); A512_64_MM(v4,v6); A512_64_MM(v5,v7); \
    A512_64_MM(v0,v1); A512_64_MM(v2,v3); A512_64_MM(v4,v5); A512_64_MM(v6,v7); \
} while (0)

#define A564_SORT64_CORE(v0,v1,v2,v3,v4,v5,v6,v7) do { \
    A512_64_MM(v0, v2); A512_64_MM(v1, v3); A512_64_MM(v4, v6); A512_64_MM(v5, v7); \
    A512_64_MM(v0, v4); A512_64_MM(v1, v5); A512_64_MM(v2, v6); A512_64_MM(v3, v7); \
    A512_64_MM(v0, v1); A512_64_MM(v2, v3); A512_64_MM(v4, v5); A512_64_MM(v6, v7); \
    A512_64_MM(v2, v4); A512_64_MM(v3, v5); A512_64_MM(v1, v4); A512_64_MM(v3, v6); \
    A512_64_MM(v1, v2); A512_64_MM(v3, v4); A512_64_MM(v5, v6); \
    v7 = _mm512_permutex_epi64(v7, 0xB1); A512_64_MM(v0, v7); v5 = _mm512_permutex_epi64(v5, 0xB1); A512_64_MM(v2, v5); \
    v3 = _mm512_permutex_epi64(v3, 0xB1); A512_64_MM(v4, v3); v1 = _mm512_permutex_epi64(v1, 0xB1); A512_64_MM(v6, v1); \
    A512_64_MM(v0, v4); A512_64_MM(v1, v5); A512_64_MM(v2, v6); A512_64_MM(v3, v7); \
    A512_64_MM(v0, v2); A512_64_MM(v1, v3); A512_64_MM(v4, v6); A512_64_MM(v5, v7); \
    SPLIT512_U64(v0, v2); SPLIT512_U64(v1, v3); SPLIT512_U64(v4, v6); SPLIT512_U64(v5, v7); \
    A512_64_MM(v0, v2); A512_64_MM(v1, v3); A512_64_MM(v4, v6); A512_64_MM(v5, v7); \
    v7 = _mm512_permutex_epi64(v7, 0x1B); A512_64_MM(v0, v7); v6 = _mm512_permutex_epi64(v6, 0x1B); A512_64_MM(v1, v6); \
    v3 = _mm512_permutex_epi64(v3, 0x1B); A512_64_MM(v4, v3); v2 = _mm512_permutex_epi64(v2, 0x1B); A512_64_MM(v5, v2); \
    A512_64_MM(v0, v1); A512_64_MM(v2, v3); A512_64_MM(v4, v5); A512_64_MM(v6, v7); \
    A512_64_MM(v0, v4); A512_64_MM(v1, v5); A512_64_MM(v2, v6); A512_64_MM(v3, v7); \
    SPLIT512_U64(v0, v4); SPLIT512_U64(v1, v5); SPLIT512_U64(v2, v6); SPLIT512_U64(v3, v7); \
    A512_64_MM(v0, v4); A512_64_MM(v1, v5); A512_64_MM(v2, v6); A512_64_MM(v3, v7); \
    SPLIT512_Q128_64(v0, v4); SPLIT512_Q128_64(v1, v5); SPLIT512_Q128_64(v2, v6); SPLIT512_Q128_64(v3, v7); \
    A512_64_MM(v0, v4); A512_64_MM(v1, v5); A512_64_MM(v2, v6); A512_64_MM(v3, v7); \
    v7 = tt512_rev8_i64(v7); A512_64_MM(v0, v7); v6 = tt512_rev8_i64(v6); A512_64_MM(v1, v6); \
    v5 = tt512_rev8_i64(v5); A512_64_MM(v2, v5); v4 = tt512_rev8_i64(v4); A512_64_MM(v3, v4); \
    A512_64_MM(v0, v2); A512_64_MM(v1, v3); A512_64_MM(v4, v6); A512_64_MM(v5, v7); \
    A512_64_MM(v0, v1); A512_64_MM(v2, v3); A512_64_MM(v4, v5); A512_64_MM(v6, v7); \
    SPLIT512_U64(v0, v1); SPLIT512_U64(v2, v3); SPLIT512_U64(v4, v5); SPLIT512_U64(v6, v7); \
    A512_64_MM(v0, v1); A512_64_MM(v2, v3); A512_64_MM(v4, v5); A512_64_MM(v6, v7); \
    SPLIT512_H256_64(v0, v1); SPLIT512_H256_64(v2, v3); SPLIT512_H256_64(v4, v5); SPLIT512_H256_64(v6, v7); \
    A512_64_MM(v0, v1); A512_64_MM(v2, v3); A512_64_MM(v4, v5); A512_64_MM(v6, v7); \
    SPLIT512_Q128_64(v0, v1); SPLIT512_Q128_64(v2, v3); SPLIT512_Q128_64(v4, v5); SPLIT512_Q128_64(v6, v7); \
    A512_64_MM(v0, v1); A512_64_MM(v2, v3); A512_64_MM(v4, v5); A512_64_MM(v6, v7); \
    SPLIT512_U64(v0, v1); SPLIT512_U64(v2, v3); SPLIT512_U64(v4, v5); SPLIT512_U64(v6, v7); \
} while (0)

TTSORT_NOINLINE static void A564_FN(sort_64)(A512_64_TY *x, int down) {
    const __m512i tt_fidx_dn = _mm512_setr_epi64(7,6,3,2,5,4,1,0);
    __m512i v0 = LOAD512(x + 0); __m512i v1 = LOAD512(x + 8); __m512i v2 = LOAD512(x + 16); __m512i v3 = LOAD512(x + 24);
    __m512i v4 = LOAD512(x + 32); __m512i v5 = LOAD512(x + 40); __m512i v6 = LOAD512(x + 48); __m512i v7 = LOAD512(x + 56);
    A564_SORT64_CORE(v0, v1, v2, v3, v4, v5, v6, v7);
    if (!down) {
        STORE512(x + 0, _mm512_shuffle_i64x2(v0, v0, 0xD8)); STORE512(x + 8, _mm512_shuffle_i64x2(v1, v1, 0xD8));
        STORE512(x + 16, _mm512_shuffle_i64x2(v2, v2, 0xD8)); STORE512(x + 24, _mm512_shuffle_i64x2(v3, v3, 0xD8));
        STORE512(x + 32, _mm512_shuffle_i64x2(v4, v4, 0xD8)); STORE512(x + 40, _mm512_shuffle_i64x2(v5, v5, 0xD8));
        STORE512(x + 48, _mm512_shuffle_i64x2(v6, v6, 0xD8)); STORE512(x + 56, _mm512_shuffle_i64x2(v7, v7, 0xD8));
    } else {
        STORE512(x + 0, _mm512_permutexvar_epi64(tt_fidx_dn, v7)); STORE512(x + 8, _mm512_permutexvar_epi64(tt_fidx_dn, v6));
        STORE512(x + 16, _mm512_permutexvar_epi64(tt_fidx_dn, v5)); STORE512(x + 24, _mm512_permutexvar_epi64(tt_fidx_dn, v4));
        STORE512(x + 32, _mm512_permutexvar_epi64(tt_fidx_dn, v3)); STORE512(x + 40, _mm512_permutexvar_epi64(tt_fidx_dn, v2));
        STORE512(x + 48, _mm512_permutexvar_epi64(tt_fidx_dn, v1)); STORE512(x + 56, _mm512_permutexvar_epi64(tt_fidx_dn, v0));
    }
}

TTSORT_NOINLINE static void A564_FN(sort_32to64)(A512_64_TY *x, long long n) {
    __m512i inf = _mm512_set1_epi64(A512_64_INF);
    __mmask8 m4 = tt512_mask8(n - 32), m5 = tt512_mask8(n - 40);
    __mmask8 m6 = tt512_mask8(n - 48), m7 = tt512_mask8(n - 56);
    __m512i v0=LOAD512(x), v1=LOAD512(x+8), v2=LOAD512(x+16), v3=LOAD512(x+24);
    __m512i v4=_mm512_mask_loadu_epi64(inf, m4, x+32), v5=_mm512_mask_loadu_epi64(inf, m5, TT512_MPTR(x, 40, m5));
    __m512i v6=_mm512_mask_loadu_epi64(inf, m6, TT512_MPTR(x, 48, m6)), v7=_mm512_mask_loadu_epi64(inf, m7, TT512_MPTR(x, 56, m7));
    A564_SORT64_CORE(v0, v1, v2, v3, v4, v5, v6, v7);
    STORE512(x, _mm512_shuffle_i64x2(v0, v0, 0xD8)); STORE512(x+8, _mm512_shuffle_i64x2(v1, v1, 0xD8));
    STORE512(x+16, _mm512_shuffle_i64x2(v2, v2, 0xD8)); STORE512(x+24, _mm512_shuffle_i64x2(v3, v3, 0xD8));
    _mm512_mask_storeu_epi64(x+32, m4, _mm512_shuffle_i64x2(v4, v4, 0xD8)); _mm512_mask_storeu_epi64(TT512_MPTR(x, 40, m5), m5, _mm512_shuffle_i64x2(v5, v5, 0xD8));
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 48, m6), m6, _mm512_shuffle_i64x2(v6, v6, 0xD8)); _mm512_mask_storeu_epi64(TT512_MPTR(x, 56, m7), m7, _mm512_shuffle_i64x2(v7, v7, 0xD8));
}

TTSORT_NOINLINE static void A564_FN(sort_128)(A512_64_TY *x, int down) {
    const __m512i tt_fidx_dn = _mm512_setr_epi64(7,6,3,2,5,4,1,0);
    __m512i v0 = LOAD512(x + 0); __m512i v1 = LOAD512(x + 8); __m512i v2 = LOAD512(x + 16); __m512i v3 = LOAD512(x + 24);
    __m512i v4 = LOAD512(x + 32); __m512i v5 = LOAD512(x + 40); __m512i v6 = LOAD512(x + 48); __m512i v7 = LOAD512(x + 56);
    __m512i v8 = LOAD512(x + 64); __m512i v9 = LOAD512(x + 72); __m512i v10 = LOAD512(x + 80); __m512i v11 = LOAD512(x + 88);
    __m512i v12 = LOAD512(x + 96); __m512i v13 = LOAD512(x + 104); __m512i v14 = LOAD512(x + 112); __m512i v15 = LOAD512(x + 120);
    A512_64_MM(v0, v13); A512_64_MM(v1, v12); A512_64_MM(v2, v15); A512_64_MM(v3, v14);
    A512_64_MM(v4, v8); A512_64_MM(v5, v6); A512_64_MM(v7, v11); A512_64_MM(v9, v10);
    A512_64_MM(v0, v5); A512_64_MM(v1, v7); A512_64_MM(v2, v9); A512_64_MM(v3, v4);
    A512_64_MM(v6, v13); A512_64_MM(v8, v14); A512_64_MM(v10, v15); A512_64_MM(v11, v12);
    A512_64_MM(v0, v1); A512_64_MM(v2, v3); A512_64_MM(v4, v5); A512_64_MM(v6, v8);
    A512_64_MM(v7, v9); A512_64_MM(v10, v11); A512_64_MM(v12, v13); A512_64_MM(v14, v15);
    A512_64_MM(v0, v2); A512_64_MM(v1, v3); A512_64_MM(v4, v10); A512_64_MM(v5, v11);
    A512_64_MM(v6, v7); A512_64_MM(v8, v9); A512_64_MM(v12, v14); A512_64_MM(v13, v15);
    A512_64_MM(v1, v2); A512_64_MM(v3, v12); A512_64_MM(v4, v6); A512_64_MM(v5, v7);
    A512_64_MM(v8, v10); A512_64_MM(v9, v11); A512_64_MM(v13, v14); A512_64_MM(v1, v4);
    A512_64_MM(v2, v6); A512_64_MM(v5, v8); A512_64_MM(v7, v10); A512_64_MM(v9, v13);
    A512_64_MM(v11, v14); A512_64_MM(v2, v4); A512_64_MM(v3, v6); A512_64_MM(v9, v12);
    A512_64_MM(v11, v13); A512_64_MM(v3, v5); A512_64_MM(v6, v8); A512_64_MM(v7, v9);
    A512_64_MM(v10, v12); A512_64_MM(v3, v4); A512_64_MM(v5, v6); A512_64_MM(v7, v8);
    A512_64_MM(v9, v10); A512_64_MM(v11, v12); A512_64_MM(v6, v7); A512_64_MM(v8, v9);
    v15 = _mm512_permutex_epi64(v15, 0xB1); A512_64_MM(v0, v15); v13 = _mm512_permutex_epi64(v13, 0xB1); A512_64_MM(v2, v13);
    v11 = _mm512_permutex_epi64(v11, 0xB1); A512_64_MM(v4, v11); v9 = _mm512_permutex_epi64(v9, 0xB1); A512_64_MM(v6, v9);
    v7 = _mm512_permutex_epi64(v7, 0xB1); A512_64_MM(v8, v7); v5 = _mm512_permutex_epi64(v5, 0xB1); A512_64_MM(v10, v5);
    v3 = _mm512_permutex_epi64(v3, 0xB1); A512_64_MM(v12, v3); v1 = _mm512_permutex_epi64(v1, 0xB1); A512_64_MM(v14, v1);
    A512_64_MM(v0, v8); A512_64_MM(v1, v9); A512_64_MM(v2, v10); A512_64_MM(v3, v11);
    A512_64_MM(v4, v12); A512_64_MM(v5, v13); A512_64_MM(v6, v14); A512_64_MM(v7, v15);
    A512_64_MM(v0, v4); A512_64_MM(v1, v5); A512_64_MM(v2, v6); A512_64_MM(v3, v7);
    A512_64_MM(v8, v12); A512_64_MM(v9, v13); A512_64_MM(v10, v14); A512_64_MM(v11, v15);
    A512_64_MM(v0, v2); A512_64_MM(v1, v3); A512_64_MM(v4, v6); A512_64_MM(v5, v7);
    A512_64_MM(v8, v10); A512_64_MM(v9, v11); A512_64_MM(v12, v14); A512_64_MM(v13, v15);
    SPLIT512_U64(v0, v8); SPLIT512_U64(v1, v9); SPLIT512_U64(v2, v10); SPLIT512_U64(v3, v11);
    SPLIT512_U64(v4, v12); SPLIT512_U64(v5, v13); SPLIT512_U64(v6, v14); SPLIT512_U64(v7, v15);
    A512_64_MM(v0, v8); A512_64_MM(v1, v9); A512_64_MM(v2, v10); A512_64_MM(v3, v11);
    A512_64_MM(v4, v12); A512_64_MM(v5, v13); A512_64_MM(v6, v14); A512_64_MM(v7, v15);
    v15 = _mm512_permutex_epi64(v15, 0x1B); A512_64_MM(v0, v15); v14 = _mm512_permutex_epi64(v14, 0x1B); A512_64_MM(v1, v14);
    v13 = _mm512_permutex_epi64(v13, 0x1B); A512_64_MM(v2, v13); v12 = _mm512_permutex_epi64(v12, 0x1B); A512_64_MM(v3, v12);
    v11 = _mm512_permutex_epi64(v11, 0x1B); A512_64_MM(v4, v11); v10 = _mm512_permutex_epi64(v10, 0x1B); A512_64_MM(v5, v10);
    v9 = _mm512_permutex_epi64(v9, 0x1B); A512_64_MM(v6, v9); v8 = _mm512_permutex_epi64(v8, 0x1B); A512_64_MM(v7, v8);
    A512_64_MM(v0, v1); A512_64_MM(v2, v3); A512_64_MM(v4, v5); A512_64_MM(v6, v7);
    A512_64_MM(v8, v9); A512_64_MM(v10, v11); A512_64_MM(v12, v13); A512_64_MM(v14, v15);
    SPLIT512_U64(v0, v1); SPLIT512_U64(v2, v3); SPLIT512_U64(v4, v5); SPLIT512_U64(v6, v7);
    SPLIT512_U64(v8, v9); SPLIT512_U64(v10, v11); SPLIT512_U64(v12, v13); SPLIT512_U64(v14, v15);
    A512_64_MM(v0, v1); A512_64_MM(v2, v3); A512_64_MM(v4, v5); A512_64_MM(v6, v7);
    A512_64_MM(v8, v9); A512_64_MM(v10, v11); A512_64_MM(v12, v13); A512_64_MM(v14, v15);
    A512_64_MM(v0, v4); A512_64_MM(v1, v5); A512_64_MM(v2, v6); A512_64_MM(v3, v7);
    A512_64_MM(v8, v12); A512_64_MM(v9, v13); A512_64_MM(v10, v14); A512_64_MM(v11, v15);
    A512_64_MM(v0, v2); A512_64_MM(v1, v3); A512_64_MM(v4, v6); A512_64_MM(v5, v7);
    A512_64_MM(v8, v10); A512_64_MM(v9, v11); A512_64_MM(v12, v14); A512_64_MM(v13, v15);
    SPLIT512_Q128_64(v0, v2); SPLIT512_Q128_64(v1, v3); SPLIT512_Q128_64(v4, v6); SPLIT512_Q128_64(v5, v7);
    SPLIT512_Q128_64(v8, v10); SPLIT512_Q128_64(v9, v11); SPLIT512_Q128_64(v12, v14); SPLIT512_Q128_64(v13, v15);
    A512_64_MM(v0, v2); A512_64_MM(v1, v3); A512_64_MM(v4, v6); A512_64_MM(v5, v7);
    A512_64_MM(v8, v10); A512_64_MM(v9, v11); A512_64_MM(v12, v14); A512_64_MM(v13, v15);
    v15 = tt512_rev8_i64(v15); A512_64_MM(v0, v15); v14 = tt512_rev8_i64(v14); A512_64_MM(v1, v14);
    v11 = tt512_rev8_i64(v11); A512_64_MM(v4, v11); v10 = tt512_rev8_i64(v10); A512_64_MM(v5, v10);
    v7 = tt512_rev8_i64(v7); A512_64_MM(v8, v7); v6 = tt512_rev8_i64(v6); A512_64_MM(v9, v6);
    v3 = tt512_rev8_i64(v3); A512_64_MM(v12, v3); v2 = tt512_rev8_i64(v2); A512_64_MM(v13, v2);
    A512_64_MM(v0, v8); A512_64_MM(v1, v9); A512_64_MM(v2, v10); A512_64_MM(v3, v11);
    A512_64_MM(v4, v12); A512_64_MM(v5, v13); A512_64_MM(v6, v14); A512_64_MM(v7, v15);
    SPLIT512_U64(v0, v2); SPLIT512_U64(v1, v3); SPLIT512_U64(v4, v6); SPLIT512_U64(v5, v7);
    SPLIT512_U64(v8, v10); SPLIT512_U64(v9, v11); SPLIT512_U64(v12, v14); SPLIT512_U64(v13, v15);
    A512_64_MM(v0, v2); A512_64_MM(v1, v3); A512_64_MM(v4, v6); A512_64_MM(v5, v7);
    A512_64_MM(v8, v10); A512_64_MM(v9, v11); A512_64_MM(v12, v14); A512_64_MM(v13, v15);
    A512_64_MM(v0, v1); A512_64_MM(v2, v3); A512_64_MM(v4, v5); A512_64_MM(v6, v7);
    A512_64_MM(v8, v9); A512_64_MM(v10, v11); A512_64_MM(v12, v13); A512_64_MM(v14, v15);
    A512_64_MM(v0, v4); A512_64_MM(v1, v5); A512_64_MM(v2, v6); A512_64_MM(v3, v7);
    A512_64_MM(v8, v12); A512_64_MM(v9, v13); A512_64_MM(v10, v14); A512_64_MM(v11, v15);
    SPLIT512_H256_64(v0, v4); SPLIT512_H256_64(v1, v5); SPLIT512_H256_64(v2, v6); SPLIT512_H256_64(v3, v7);
    SPLIT512_H256_64(v8, v12); SPLIT512_H256_64(v9, v13); SPLIT512_H256_64(v10, v14); SPLIT512_H256_64(v11, v15);
    A512_64_MM(v0, v4); A512_64_MM(v1, v5); A512_64_MM(v2, v6); A512_64_MM(v3, v7);
    A512_64_MM(v8, v12); A512_64_MM(v9, v13); A512_64_MM(v10, v14); A512_64_MM(v11, v15);
    SPLIT512_Q128_64(v0, v4); SPLIT512_Q128_64(v1, v5); SPLIT512_Q128_64(v2, v6); SPLIT512_Q128_64(v3, v7);
    SPLIT512_Q128_64(v8, v12); SPLIT512_Q128_64(v9, v13); SPLIT512_Q128_64(v10, v14); SPLIT512_Q128_64(v11, v15);
    A512_64_MM(v0, v4); A512_64_MM(v1, v5); A512_64_MM(v2, v6); A512_64_MM(v3, v7);
    A512_64_MM(v8, v12); A512_64_MM(v9, v13); A512_64_MM(v10, v14); A512_64_MM(v11, v15);
    SPLIT512_U64(v0, v4); SPLIT512_U64(v1, v5); SPLIT512_U64(v2, v6); SPLIT512_U64(v3, v7);
    SPLIT512_U64(v8, v12); SPLIT512_U64(v9, v13); SPLIT512_U64(v10, v14); SPLIT512_U64(v11, v15);
    if (!down) {
        STORE512(x + 0, _mm512_shuffle_i64x2(v0, v0, 0xD8)); STORE512(x + 8, _mm512_shuffle_i64x2(v1, v1, 0xD8));
        STORE512(x + 16, _mm512_shuffle_i64x2(v2, v2, 0xD8)); STORE512(x + 24, _mm512_shuffle_i64x2(v3, v3, 0xD8));
        STORE512(x + 32, _mm512_shuffle_i64x2(v8, v8, 0xD8)); STORE512(x + 40, _mm512_shuffle_i64x2(v9, v9, 0xD8));
        STORE512(x + 48, _mm512_shuffle_i64x2(v10, v10, 0xD8)); STORE512(x + 56, _mm512_shuffle_i64x2(v11, v11, 0xD8));
        STORE512(x + 64, _mm512_shuffle_i64x2(v4, v4, 0xD8)); STORE512(x + 72, _mm512_shuffle_i64x2(v5, v5, 0xD8));
        STORE512(x + 80, _mm512_shuffle_i64x2(v6, v6, 0xD8)); STORE512(x + 88, _mm512_shuffle_i64x2(v7, v7, 0xD8));
        STORE512(x + 96, _mm512_shuffle_i64x2(v12, v12, 0xD8)); STORE512(x + 104, _mm512_shuffle_i64x2(v13, v13, 0xD8));
        STORE512(x + 112, _mm512_shuffle_i64x2(v14, v14, 0xD8)); STORE512(x + 120, _mm512_shuffle_i64x2(v15, v15, 0xD8));
    } else {
        STORE512(x + 0, _mm512_permutexvar_epi64(tt_fidx_dn, v15)); STORE512(x + 8, _mm512_permutexvar_epi64(tt_fidx_dn, v14));
        STORE512(x + 16, _mm512_permutexvar_epi64(tt_fidx_dn, v13)); STORE512(x + 24, _mm512_permutexvar_epi64(tt_fidx_dn, v12));
        STORE512(x + 32, _mm512_permutexvar_epi64(tt_fidx_dn, v7)); STORE512(x + 40, _mm512_permutexvar_epi64(tt_fidx_dn, v6));
        STORE512(x + 48, _mm512_permutexvar_epi64(tt_fidx_dn, v5)); STORE512(x + 56, _mm512_permutexvar_epi64(tt_fidx_dn, v4));
        STORE512(x + 64, _mm512_permutexvar_epi64(tt_fidx_dn, v11)); STORE512(x + 72, _mm512_permutexvar_epi64(tt_fidx_dn, v10));
        STORE512(x + 80, _mm512_permutexvar_epi64(tt_fidx_dn, v9)); STORE512(x + 88, _mm512_permutexvar_epi64(tt_fidx_dn, v8));
        STORE512(x + 96, _mm512_permutexvar_epi64(tt_fidx_dn, v3)); STORE512(x + 104, _mm512_permutexvar_epi64(tt_fidx_dn, v2));
        STORE512(x + 112, _mm512_permutexvar_epi64(tt_fidx_dn, v1)); STORE512(x + 120, _mm512_permutexvar_epi64(tt_fidx_dn, v0));
    }
}

TTSORT_NOINLINE static void A564_FN(vtail_masked)(A512_64_TY *x, long long n) {
    __m512i inf = _mm512_set1_epi64(A512_64_INF);
    if (n <= 8) {
        __mmask8 m0 = tt512_mask8(n);
        __m512i v0 = _mm512_mask_loadu_epi64(inf, m0, x);
        _mm512_mask_storeu_epi64(x, m0, A564_FN(V_8_reg)(v0));
        return;
    }
    if (n <= 16) {
        __mmask8 m1 = tt512_mask8(n - 8);
        __m512i v0 = LOAD512(x), v1 = _mm512_mask_loadu_epi64(inf, m1, x + 8);
        A512_64_MM(v0, v1);
        STORE512(x, A564_FN(V_8_reg)(v0));
        _mm512_mask_storeu_epi64(x + 8, m1, A564_FN(V_8_reg)(v1));
        return;
    }
    if (n <= 32) {
        __mmask8 m2 = tt512_mask8(n - 16), m3 = tt512_mask8(n - 24);
        __m512i v0 = LOAD512(x), v1 = LOAD512(x + 8);
        __m512i v2 = _mm512_mask_loadu_epi64(inf, m2, x + 16);
        __m512i v3 = _mm512_mask_loadu_epi64(inf, m3, TT512_MPTR(x, 24, m3));
        A512_64_MM(v0, v2); A512_64_MM(v1, v3);
        A512_64_MM(v0, v1); A512_64_MM(v2, v3);
        STORE512(x, A564_FN(V_8_reg)(v0)); STORE512(x + 8, A564_FN(V_8_reg)(v1));
        _mm512_mask_storeu_epi64(x + 16, m2, A564_FN(V_8_reg)(v2));
        _mm512_mask_storeu_epi64(TT512_MPTR(x, 24, m3), m3, A564_FN(V_8_reg)(v3));
        return;
    }
    if (n <= 64) {
        __mmask8 m4 = tt512_mask8(n - 32), m5 = tt512_mask8(n - 40);
        __mmask8 m6 = tt512_mask8(n - 48), m7 = tt512_mask8(n - 56);
        __m512i v0 = LOAD512(x),      v1 = LOAD512(x + 8);
        __m512i v2 = LOAD512(x + 16), v3 = LOAD512(x + 24);
        __m512i v4 = _mm512_mask_loadu_epi64(inf, m4, x + 32);
        __m512i v5 = _mm512_mask_loadu_epi64(inf, m5, TT512_MPTR(x, 40, m5));
        __m512i v6 = _mm512_mask_loadu_epi64(inf, m6, TT512_MPTR(x, 48, m6));
        __m512i v7 = _mm512_mask_loadu_epi64(inf, m7, TT512_MPTR(x, 56, m7));
        A564_VMERGE8_REG(v0, v1, v2, v3, v4, v5, v6, v7);
        STORE512(x,      A564_FN(V_8_reg)(v0)); STORE512(x + 8,  A564_FN(V_8_reg)(v1));
        STORE512(x + 16, A564_FN(V_8_reg)(v2)); STORE512(x + 24, A564_FN(V_8_reg)(v3));
        _mm512_mask_storeu_epi64(x + 32,                m4, A564_FN(V_8_reg)(v4));
        _mm512_mask_storeu_epi64(TT512_MPTR(x, 40, m5), m5, A564_FN(V_8_reg)(v5));
        _mm512_mask_storeu_epi64(TT512_MPTR(x, 48, m6), m6, A564_FN(V_8_reg)(v6));
        _mm512_mask_storeu_epi64(TT512_MPTR(x, 56, m7), m7, A564_FN(V_8_reg)(v7));
        return;
    }
    __mmask8 m8  = tt512_mask8(n - 64),  m9  = tt512_mask8(n - 72);
    __mmask8 m10 = tt512_mask8(n - 80),  m11 = tt512_mask8(n - 88);
    __mmask8 m12 = tt512_mask8(n - 96),  m13 = tt512_mask8(n - 104);
    __mmask8 m14 = tt512_mask8(n - 112), m15 = tt512_mask8(n - 120);
    __m512i a0 = LOAD512(x + 0),  a1 = LOAD512(x + 8),  a2 = LOAD512(x + 16), a3 = LOAD512(x + 24);
    __m512i a4 = LOAD512(x + 32), a5 = LOAD512(x + 40), a6 = LOAD512(x + 48), a7 = LOAD512(x + 56);
    __m512i b0 = _mm512_mask_loadu_epi64(inf, m8,  x + 64);
    __m512i b1 = _mm512_mask_loadu_epi64(inf, m9,  TT512_MPTR(x, 72, m9));
    __m512i b2 = _mm512_mask_loadu_epi64(inf, m10, TT512_MPTR(x, 80, m10));
    __m512i b3 = _mm512_mask_loadu_epi64(inf, m11, TT512_MPTR(x, 88, m11));
    __m512i b4 = _mm512_mask_loadu_epi64(inf, m12, TT512_MPTR(x, 96, m12));
    __m512i b5 = _mm512_mask_loadu_epi64(inf, m13, TT512_MPTR(x, 104, m13));
    __m512i b6 = _mm512_mask_loadu_epi64(inf, m14, TT512_MPTR(x, 112, m14));
    __m512i b7 = _mm512_mask_loadu_epi64(inf, m15, TT512_MPTR(x, 120, m15));
    A512_64_MM(a0, b0); A512_64_MM(a1, b1); A512_64_MM(a2, b2); A512_64_MM(a3, b3);
    A512_64_MM(a4, b4); A512_64_MM(a5, b5); A512_64_MM(a6, b6); A512_64_MM(a7, b7);
    A564_VMERGE8_REG(a0, a1, a2, a3, a4, a5, a6, a7);
    STORE512(x + 0,  A564_FN(V_8_reg)(a0)); STORE512(x + 8,  A564_FN(V_8_reg)(a1));
    STORE512(x + 16, A564_FN(V_8_reg)(a2)); STORE512(x + 24, A564_FN(V_8_reg)(a3));
    STORE512(x + 32, A564_FN(V_8_reg)(a4)); STORE512(x + 40, A564_FN(V_8_reg)(a5));
    STORE512(x + 48, A564_FN(V_8_reg)(a6)); STORE512(x + 56, A564_FN(V_8_reg)(a7));
    A564_VMERGE8_REG(b0, b1, b2, b3, b4, b5, b6, b7);
    _mm512_mask_storeu_epi64(x + 64,                  m8,  A564_FN(V_8_reg)(b0));
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 72, m9),   m9,  A564_FN(V_8_reg)(b1));
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 80, m10),  m10, A564_FN(V_8_reg)(b2));
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 88, m11),  m11, A564_FN(V_8_reg)(b3));
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 96, m12),  m12, A564_FN(V_8_reg)(b4));
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 104, m13), m13, A564_FN(V_8_reg)(b5));
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 112, m14), m14, A564_FN(V_8_reg)(b6));
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 120, m15), m15, A564_FN(V_8_reg)(b7));
}

TTSORT_NOINLINE static void A564_FN(merge_64to128)(A512_64_TY *x, long long n) {
    A564_FN(sort_64)(x, 1);
    long long r = n - 64;
    if (r >= 32)      A564_FN(sort_32to64)(x + 64, r);
    else if (r >= 16) A564_FN(sort_16to32)(x + 64, r);
    else if (r >= 8)  A564_FN(sort_8to16)(x + 64, r);
    else              A512_64_SORT_SMALL(x + 64, r);
    A564_FN(vtail_masked)(x, n);
}

TTSORT_NOINLINE static void A564_FN(vmerge8_transpose_ip)(A512_64_TY *x, int down) {
    __m512i r0=LOAD512(x+0),  r1=LOAD512(x+8),  r2=LOAD512(x+16), r3=LOAD512(x+24);
    __m512i r4=LOAD512(x+32), r5=LOAD512(x+40), r6=LOAD512(x+48), r7=LOAD512(x+56);
    A564_VMERGE8_REG(r0, r1, r2, r3, r4, r5, r6, r7);
    TT512_64_TRANSPOSE_8X8_STORE_IP(x, r0, r1, r2, r3, r4, r5, r6, r7, down);
}

TTSORT_NOINLINE static void A564_FN(vmerge16_transpose_ip)(A512_64_TY *x, int down) {
    __m512i a0=LOAD512(x+0),   a1=LOAD512(x+8),   a2=LOAD512(x+16),  a3=LOAD512(x+24);
    __m512i a4=LOAD512(x+32),  a5=LOAD512(x+40),  a6=LOAD512(x+48),  a7=LOAD512(x+56);
    __m512i b0=LOAD512(x+64),  b1=LOAD512(x+72),  b2=LOAD512(x+80),  b3=LOAD512(x+88);
    __m512i b4=LOAD512(x+96),  b5=LOAD512(x+104), b6=LOAD512(x+112), b7=LOAD512(x+120);
    A512_64_MM(a0, b0); A512_64_MM(a1, b1); A512_64_MM(a2, b2); A512_64_MM(a3, b3);
    A512_64_MM(a4, b4); A512_64_MM(a5, b5); A512_64_MM(a6, b6); A512_64_MM(a7, b7);
    A564_VMERGE8_REG(a0, a1, a2, a3, a4, a5, a6, a7);
    TT512_64_TRANSPOSE_8X8_STORE_IP(x, a0, a1, a2, a3, a4, a5, a6, a7, down);
    A564_VMERGE8_REG(b0, b1, b2, b3, b4, b5, b6, b7);
    TT512_64_TRANSPOSE_8X8_STORE_IP(x + 64, b0, b1, b2, b3, b4, b5, b6, b7, down);
}

static void A564_FN(vmerge_transpose_ip)(A512_64_TY *x, long long M, int down) {
    if (M == 8)  { A564_FN(vmerge8_transpose_ip)(x, down); return; }
    if (M == 16) { A564_FN(vmerge16_transpose_ip)(x, down); return; }
    if (M == 32) {
        for (int i = 0; i < 128; i += 8) {
            __m512i a = LOAD512(x + i), b = LOAD512(x + 128 + i);
            A512_64_MM(a, b);
            STORE512(x + i, a); STORE512(x + 128 + i, b);
        }
        A564_FN(vmerge16_transpose_ip)(x, down);
        A564_FN(vmerge16_transpose_ip)(x + 128, down);
        return;
    }
    if (M == 64) {
        for (int i = 0; i < 128; i += 8) {
            __m512i a0 = LOAD512(x + i),       a1 = LOAD512(x + 128 + i);
            __m512i a2 = LOAD512(x + 256 + i), a3 = LOAD512(x + 384 + i);
            A512_64_MM(a0, a2); A512_64_MM(a1, a3); A512_64_MM(a0, a1); A512_64_MM(a2, a3);
            STORE512(x + i, a0);       STORE512(x + 128 + i, a1);
            STORE512(x + 256 + i, a2); STORE512(x + 384 + i, a3);
        }
        for (int i = 0; i < 4; i++) A564_FN(vmerge16_transpose_ip)(x + 128 * i, down);
        return;
    }
    if (M == 256) {
        for (int i = 0; i < 128; i += 8) {
            __m512i v0 = LOAD512(x + i),          v1 = LOAD512(x + 128 + i);
            __m512i v2 = LOAD512(x + 256 + i),    v3 = LOAD512(x + 384 + i);
            __m512i v4 = LOAD512(x + 512 + i),    v5 = LOAD512(x + 640 + i);
            __m512i v6 = LOAD512(x + 768 + i),    v7 = LOAD512(x + 896 + i);
            __m512i v8 = LOAD512(x + 1024 + i),   v9 = LOAD512(x + 1152 + i);
            __m512i v10 = LOAD512(x + 1280 + i),  v11 = LOAD512(x + 1408 + i);
            __m512i v12 = LOAD512(x + 1536 + i),  v13 = LOAD512(x + 1664 + i);
            __m512i v14 = LOAD512(x + 1792 + i),  v15 = LOAD512(x + 1920 + i);
            A512_64_MM(v0, v8);  A512_64_MM(v1, v9);  A512_64_MM(v2, v10); A512_64_MM(v3, v11);
            A512_64_MM(v4, v12); A512_64_MM(v5, v13); A512_64_MM(v6, v14); A512_64_MM(v7, v15);
            A512_64_MM(v0, v4);  A512_64_MM(v1, v5);  A512_64_MM(v2, v6);  A512_64_MM(v3, v7);
            A512_64_MM(v8, v12); A512_64_MM(v9, v13); A512_64_MM(v10, v14); A512_64_MM(v11, v15);
            A512_64_MM(v0, v2);  A512_64_MM(v1, v3);  A512_64_MM(v4, v6);  A512_64_MM(v5, v7);
            A512_64_MM(v8, v10); A512_64_MM(v9, v11); A512_64_MM(v12, v14); A512_64_MM(v13, v15);
            A512_64_MM(v0, v1);  A512_64_MM(v2, v3);  A512_64_MM(v4, v5);  A512_64_MM(v6, v7);
            A512_64_MM(v8, v9);  A512_64_MM(v10, v11); A512_64_MM(v12, v13); A512_64_MM(v14, v15);
            STORE512(x + i, v0);         STORE512(x + 128 + i, v1);
            STORE512(x + 256 + i, v2);   STORE512(x + 384 + i, v3);
            STORE512(x + 512 + i, v4);   STORE512(x + 640 + i, v5);
            STORE512(x + 768 + i, v6);   STORE512(x + 896 + i, v7);
            STORE512(x + 1024 + i, v8);  STORE512(x + 1152 + i, v9);
            STORE512(x + 1280 + i, v10); STORE512(x + 1408 + i, v11);
            STORE512(x + 1536 + i, v12); STORE512(x + 1664 + i, v13);
            STORE512(x + 1792 + i, v14); STORE512(x + 1920 + i, v15);
        }
        for (int i = 0; i < 16; i++) A564_FN(vmerge16_transpose_ip)(x + 128 * i, down);
        return;
    }
    if (M >= 1024) {
        long long Q = M >> 2, q = Q * 8;
        for (long long i = 0; i < q; i += 8) {
            __m512i a0 = LOAD512(x + i),         a1 = LOAD512(x + q + i);
            __m512i a2 = LOAD512(x + 2 * q + i), a3 = LOAD512(x + 3 * q + i);
            A512_64_MM(a0, a2); A512_64_MM(a1, a3); A512_64_MM(a0, a1); A512_64_MM(a2, a3);
            STORE512(x + i, a0);         STORE512(x + q + i, a1);
            STORE512(x + 2 * q + i, a2); STORE512(x + 3 * q + i, a3);
        }
        for (int i = 0; i < 4; i++) A564_FN(vmerge_transpose_ip)(x + q * i, Q, down);
        return;
    }
    long long P = M >> 3, p = P * 8;
    for (long long i = 0; i < p; i += 8) {
        __m512i x0 = LOAD512(x + i),         x1 = LOAD512(x + p + i);
        __m512i x2 = LOAD512(x + 2 * p + i), x3 = LOAD512(x + 3 * p + i);
        __m512i x4 = LOAD512(x + 4 * p + i), x5 = LOAD512(x + 5 * p + i);
        __m512i x6 = LOAD512(x + 6 * p + i), x7 = LOAD512(x + 7 * p + i);
        A564_VMERGE8_REG(x0, x1, x2, x3, x4, x5, x6, x7);
        STORE512(x + i, x0);         STORE512(x + p + i, x1);
        STORE512(x + 2 * p + i, x2); STORE512(x + 3 * p + i, x3);
        STORE512(x + 4 * p + i, x4); STORE512(x + 5 * p + i, x5);
        STORE512(x + 6 * p + i, x6); STORE512(x + 7 * p + i, x7);
    }
    for (int i = 0; i < 8; i++) A564_FN(vmerge_transpose_ip)(x + p * i, P, down);
}

TTSORT_NOINLINE static void A564_FN(vmerge16_transpose_out)(const A512_64_TY *src, A512_64_TY *out,
                                                            long long M_tot, long long rb, int down) {
    __m512i a0=LOAD512(src+0),   a1=LOAD512(src+8),   a2=LOAD512(src+16),  a3=LOAD512(src+24);
    __m512i a4=LOAD512(src+32),  a5=LOAD512(src+40),  a6=LOAD512(src+48),  a7=LOAD512(src+56);
    __m512i b0=LOAD512(src+64),  b1=LOAD512(src+72),  b2=LOAD512(src+80),  b3=LOAD512(src+88);
    __m512i b4=LOAD512(src+96),  b5=LOAD512(src+104), b6=LOAD512(src+112), b7=LOAD512(src+120);
    A512_64_MM(a0, b0); A512_64_MM(a1, b1); A512_64_MM(a2, b2); A512_64_MM(a3, b3);
    A512_64_MM(a4, b4); A512_64_MM(a5, b5); A512_64_MM(a6, b6); A512_64_MM(a7, b7);
    A564_VMERGE8_REG(a0, a1, a2, a3, a4, a5, a6, a7);
    TT512_64_TRANSPOSE_8X8_STORE_OUT(out, M_tot, rb, a0, a1, a2, a3, a4, a5, a6, a7, down);
    A564_VMERGE8_REG(b0, b1, b2, b3, b4, b5, b6, b7);
    TT512_64_TRANSPOSE_8X8_STORE_OUT(out, M_tot, rb + 8, b0, b1, b2, b3, b4, b5, b6, b7, down);
}

static void A564_FN(vmerge_transpose_out)(A512_64_TY *tmp, A512_64_TY *out, long long M,
                                          long long M_tot, long long rb, int down) {
    if (M == 16) { A564_FN(vmerge16_transpose_out)(tmp, out, M_tot, rb, down); return; }
    if (M == 32) {
        for (int i = 0; i < 128; i += 8) {
            __m512i a = LOAD512(tmp + i), b = LOAD512(tmp + 128 + i);
            A512_64_MM(a, b);
            STORE512(tmp + i, a); STORE512(tmp + 128 + i, b);
        }
        A564_FN(vmerge16_transpose_out)(tmp, out, M_tot, rb, down);
        A564_FN(vmerge16_transpose_out)(tmp + 128, out, M_tot, rb + 16, down);
        return;
    }
    if (M == 64) {
        for (int i = 0; i < 128; i += 8) {
            __m512i a0 = LOAD512(tmp + i),       a1 = LOAD512(tmp + 128 + i);
            __m512i a2 = LOAD512(tmp + 256 + i), a3 = LOAD512(tmp + 384 + i);
            A512_64_MM(a0, a2); A512_64_MM(a1, a3); A512_64_MM(a0, a1); A512_64_MM(a2, a3);
            STORE512(tmp + i, a0);       STORE512(tmp + 128 + i, a1);
            STORE512(tmp + 256 + i, a2); STORE512(tmp + 384 + i, a3);
        }
        for (int i = 0; i < 4; i++)
            A564_FN(vmerge16_transpose_out)(tmp + 128 * i, out, M_tot, rb + 16 * i, down);
        return;
    }
    if (M == 256) {
        for (int i = 0; i < 128; i += 8) {
            __m512i v0 = LOAD512(tmp + i),          v1 = LOAD512(tmp + 128 + i);
            __m512i v2 = LOAD512(tmp + 256 + i),    v3 = LOAD512(tmp + 384 + i);
            __m512i v4 = LOAD512(tmp + 512 + i),    v5 = LOAD512(tmp + 640 + i);
            __m512i v6 = LOAD512(tmp + 768 + i),    v7 = LOAD512(tmp + 896 + i);
            __m512i v8 = LOAD512(tmp + 1024 + i),   v9 = LOAD512(tmp + 1152 + i);
            __m512i v10 = LOAD512(tmp + 1280 + i),  v11 = LOAD512(tmp + 1408 + i);
            __m512i v12 = LOAD512(tmp + 1536 + i),  v13 = LOAD512(tmp + 1664 + i);
            __m512i v14 = LOAD512(tmp + 1792 + i),  v15 = LOAD512(tmp + 1920 + i);
            A512_64_MM(v0, v8);  A512_64_MM(v1, v9);  A512_64_MM(v2, v10); A512_64_MM(v3, v11);
            A512_64_MM(v4, v12); A512_64_MM(v5, v13); A512_64_MM(v6, v14); A512_64_MM(v7, v15);
            A512_64_MM(v0, v4);  A512_64_MM(v1, v5);  A512_64_MM(v2, v6);  A512_64_MM(v3, v7);
            A512_64_MM(v8, v12); A512_64_MM(v9, v13); A512_64_MM(v10, v14); A512_64_MM(v11, v15);
            A512_64_MM(v0, v2);  A512_64_MM(v1, v3);  A512_64_MM(v4, v6);  A512_64_MM(v5, v7);
            A512_64_MM(v8, v10); A512_64_MM(v9, v11); A512_64_MM(v12, v14); A512_64_MM(v13, v15);
            A512_64_MM(v0, v1);  A512_64_MM(v2, v3);  A512_64_MM(v4, v5);  A512_64_MM(v6, v7);
            A512_64_MM(v8, v9);  A512_64_MM(v10, v11); A512_64_MM(v12, v13); A512_64_MM(v14, v15);
            STORE512(tmp + i, v0);         STORE512(tmp + 128 + i, v1);
            STORE512(tmp + 256 + i, v2);   STORE512(tmp + 384 + i, v3);
            STORE512(tmp + 512 + i, v4);   STORE512(tmp + 640 + i, v5);
            STORE512(tmp + 768 + i, v6);   STORE512(tmp + 896 + i, v7);
            STORE512(tmp + 1024 + i, v8);  STORE512(tmp + 1152 + i, v9);
            STORE512(tmp + 1280 + i, v10); STORE512(tmp + 1408 + i, v11);
            STORE512(tmp + 1536 + i, v12); STORE512(tmp + 1664 + i, v13);
            STORE512(tmp + 1792 + i, v14); STORE512(tmp + 1920 + i, v15);
        }
        for (int i = 0; i < 16; i++)
            A564_FN(vmerge16_transpose_out)(tmp + 128 * i, out, M_tot, rb + 16 * i, down);
        return;
    }
    long long P = M >> 3, p = P * 8;
    for (long long i = 0; i < p; i += 8) {
        __m512i x0 = LOAD512(tmp + i),         x1 = LOAD512(tmp + p + i);
        __m512i x2 = LOAD512(tmp + 2 * p + i), x3 = LOAD512(tmp + 3 * p + i);
        __m512i x4 = LOAD512(tmp + 4 * p + i), x5 = LOAD512(tmp + 5 * p + i);
        __m512i x6 = LOAD512(tmp + 6 * p + i), x7 = LOAD512(tmp + 7 * p + i);
        A564_VMERGE8_REG(x0, x1, x2, x3, x4, x5, x6, x7);
        STORE512(tmp + i, x0);         STORE512(tmp + p + i, x1);
        STORE512(tmp + 2 * p + i, x2); STORE512(tmp + 3 * p + i, x3);
        STORE512(tmp + 4 * p + i, x4); STORE512(tmp + 5 * p + i, x5);
        STORE512(tmp + 6 * p + i, x6); STORE512(tmp + 7 * p + i, x7);
    }
    for (int i = 0; i < 8; i++)
        A564_FN(vmerge_transpose_out)(tmp + p * i, out, P, M_tot, rb + P * i, down);
}

TTSORT_NOINLINE static void A564_FN(r_1st2)(A512_64_TY *src, A512_64_TY *dst, long long M, int round) {
    const __m512i tt_p4 = _mm512_setr_epi64(7,6,5,4,3,2,1,0);
    long long H = M >> 1, h = H * 8;
    for (long long i = 0; i < (H >> 1); i++) {
        long long o1 = i * 8, o2 = (H - 1 - i) * 8;
        __m512i a0 = LOAD512(src + o1), b1 = LOAD512(src + h + o2);
        __m512i b0 = LOAD512(src + o2), a1 = LOAD512(src + h + o1);
        int r = round; TT512_HIDE(r);
        if (r == 1)      { A564_FN(lane_r1)(&a0, &b1); A564_FN(lane_r1)(&b0, &a1); }
        else if (r == 2) { A564_FN(lane_r2)(&a0, &b1); A564_FN(lane_r2)(&b0, &a1); }
        else             { A564_FN(lane_r4)(&a0, &b1, tt_p4); A564_FN(lane_r4)(&b0, &a1, tt_p4); }
        A512_64_MM(a0, a1); A512_64_MM(b0, b1);
        STORE512(dst + o1, a0); STORE512(dst + h + o1, a1);
        STORE512(dst + o2, b0); STORE512(dst + h + o2, b1);
    }
}

TTSORT_NOINLINE static void A564_FN(r_2st4)(A512_64_TY *src, A512_64_TY *dst, long long M, int round) {
    const __m512i tt_p4 = _mm512_setr_epi64(7,6,5,4,3,2,1,0);
    long long Q = M >> 2, q = Q * 8;
    for (long long i = 0; i < (Q >> 1); i++) {
        long long o1 = i * 8, o2 = (Q - 1 - i) * 8;
        __m512i a0 = LOAD512(src + 0*q + o1), b3 = LOAD512(src + 3*q + o2);
        __m512i a1 = LOAD512(src + 1*q + o1), b2 = LOAD512(src + 2*q + o2);
        __m512i b0 = LOAD512(src + 0*q + o2), a3 = LOAD512(src + 3*q + o1);
        __m512i b1 = LOAD512(src + 1*q + o2), a2 = LOAD512(src + 2*q + o1);
        int r = round; TT512_HIDE(r);
        if (r == 1)      { A564_FN(lane_r1)(&a0,&b3); A564_FN(lane_r1)(&a1,&b2); A564_FN(lane_r1)(&b0,&a3); A564_FN(lane_r1)(&b1,&a2); }
        else if (r == 2) { A564_FN(lane_r2)(&a0,&b3); A564_FN(lane_r2)(&a1,&b2); A564_FN(lane_r2)(&b0,&a3); A564_FN(lane_r2)(&b1,&a2); }
        else             { A564_FN(lane_r4)(&a0,&b3,tt_p4); A564_FN(lane_r4)(&a1,&b2,tt_p4); A564_FN(lane_r4)(&b0,&a3,tt_p4); A564_FN(lane_r4)(&b1,&a2,tt_p4); }
        A512_64_MM(a0, a2); A512_64_MM(a1, a3); A512_64_MM(a0, a1); A512_64_MM(a2, a3);
        STORE512(dst + 0*q + o1, a0); STORE512(dst + 1*q + o1, a1);
        STORE512(dst + 2*q + o1, a2); STORE512(dst + 3*q + o1, a3);
        A512_64_MM(b0, b2); A512_64_MM(b1, b3); A512_64_MM(b0, b1); A512_64_MM(b2, b3);
        STORE512(dst + 0*q + o2, b0); STORE512(dst + 1*q + o2, b1);
        STORE512(dst + 2*q + o2, b2); STORE512(dst + 3*q + o2, b3);
    }
}

TTSORT_NOINLINE static void A564_FN(r_3st8)(A512_64_TY *src, A512_64_TY *dst, long long M, int round) {
    const __m512i tt_p4 = _mm512_setr_epi64(7,6,5,4,3,2,1,0);
    long long P = M >> 3, p = P * 8;
    for (long long i = 0; i < (P >> 1); i++) {
        long long o1 = i * 8, o2 = (P - 1 - i) * 8;
        __m512i a0 = LOAD512(src + 0*p + o1), b7 = LOAD512(src + 7*p + o2);
        __m512i a1 = LOAD512(src + 1*p + o1), b6 = LOAD512(src + 6*p + o2);
        __m512i a2 = LOAD512(src + 2*p + o1), b5 = LOAD512(src + 5*p + o2);
        __m512i a3 = LOAD512(src + 3*p + o1), b4 = LOAD512(src + 4*p + o2);
        __m512i b0 = LOAD512(src + 0*p + o2), a7 = LOAD512(src + 7*p + o1);
        __m512i b1 = LOAD512(src + 1*p + o2), a6 = LOAD512(src + 6*p + o1);
        __m512i b2 = LOAD512(src + 2*p + o2), a5 = LOAD512(src + 5*p + o1);
        __m512i b3 = LOAD512(src + 3*p + o2), a4 = LOAD512(src + 4*p + o1);
        int r = round; TT512_HIDE(r);
        if (r == 1)      { A564_FN(lane_r1)(&a0,&b7); A564_FN(lane_r1)(&a1,&b6); A564_FN(lane_r1)(&a2,&b5); A564_FN(lane_r1)(&a3,&b4);
                           A564_FN(lane_r1)(&b0,&a7); A564_FN(lane_r1)(&b1,&a6); A564_FN(lane_r1)(&b2,&a5); A564_FN(lane_r1)(&b3,&a4); }
        else if (r == 2) { A564_FN(lane_r2)(&a0,&b7); A564_FN(lane_r2)(&a1,&b6); A564_FN(lane_r2)(&a2,&b5); A564_FN(lane_r2)(&a3,&b4);
                           A564_FN(lane_r2)(&b0,&a7); A564_FN(lane_r2)(&b1,&a6); A564_FN(lane_r2)(&b2,&a5); A564_FN(lane_r2)(&b3,&a4); }
        else             { A564_FN(lane_r4)(&a0,&b7,tt_p4); A564_FN(lane_r4)(&a1,&b6,tt_p4); A564_FN(lane_r4)(&a2,&b5,tt_p4); A564_FN(lane_r4)(&a3,&b4,tt_p4);
                           A564_FN(lane_r4)(&b0,&a7,tt_p4); A564_FN(lane_r4)(&b1,&a6,tt_p4); A564_FN(lane_r4)(&b2,&a5,tt_p4); A564_FN(lane_r4)(&b3,&a4,tt_p4); }
        A564_VMERGE8_REG(a0, a1, a2, a3, a4, a5, a6, a7);
        STORE512(dst + 0*p + o1, a0); STORE512(dst + 1*p + o1, a1);
        STORE512(dst + 2*p + o1, a2); STORE512(dst + 3*p + o1, a3);
        STORE512(dst + 4*p + o1, a4); STORE512(dst + 5*p + o1, a5);
        STORE512(dst + 6*p + o1, a6); STORE512(dst + 7*p + o1, a7);
        A564_VMERGE8_REG(b0, b1, b2, b3, b4, b5, b6, b7);
        STORE512(dst + 0*p + o2, b0); STORE512(dst + 1*p + o2, b1);
        STORE512(dst + 2*p + o2, b2); STORE512(dst + 3*p + o2, b3);
        STORE512(dst + 4*p + o2, b4); STORE512(dst + 5*p + o2, b5);
        STORE512(dst + 6*p + o2, b6); STORE512(dst + 7*p + o2, b7);
    }
}

TTSORT_NOINLINE static void A564_FN(vpm_finish)(A512_64_TY *x, A512_64_TY *tmp, long long M, int down) {
    A512_64_TY *dst = tmp ? tmp : x;
    A564_FN(vpm_vsort)(x, M);
    if (M == 16) {
        const __m512i p4 = _mm512_setr_epi64(7,6,5,4,3,2,1,0);
        for (int k = 0; k < 8; k++) {
            __m512i vk = LOAD512(x + 8*k), vm = LOAD512(x + 8*(15 - k));
            A564_FN(lane_r1)(&vk, &vm);
            STORE512(x + 8*k, vk); STORE512(x + 8*(15 - k), vm);
        }
        A564_FN(vmerge_16)(x);
        for (int k = 0; k < 8; k++) {
            __m512i vk = LOAD512(x + 8*k), vm = LOAD512(x + 8*(15 - k));
            A564_FN(lane_r2)(&vk, &vm);
            STORE512(x + 8*k, vk); STORE512(x + 8*(15 - k), vm);
        }
        A564_FN(vmerge_16)(x);
        for (int k = 0; k < 8; k++) {
            __m512i vk = LOAD512(x + 8*k), vm = LOAD512(x + 8*(15 - k));
            A564_FN(lane_r4)(&vk, &vm, p4);
            STORE512(dst + 8*k, vk); STORE512(dst + 8*(15 - k), vm);
        }
        if (tmp) A564_FN(vmerge16_transpose_out)(tmp, x, 16, 0, down);
        else     A564_FN(vmerge16_transpose_ip)(x, down);
    } else if (M == 32 || M == 512) {
        long long H = M >> 1, h = H * 8;
        A564_FN(r_1st2)(x, x, M, 1); A564_FN(vmerge_up)(x, H); A564_FN(vmerge_up)(x + h, H);
        A564_FN(r_1st2)(x, x, M, 2); A564_FN(vmerge_up)(x, H); A564_FN(vmerge_up)(x + h, H);
        A564_FN(r_1st2)(x, dst, M, 4);
        if (tmp) {
            A564_FN(vmerge_transpose_out)(tmp, x, H, M, 0, down);
            A564_FN(vmerge_transpose_out)(tmp + h, x, H, M, H, down);
        } else {
            A564_FN(vmerge_transpose_ip)(x, H, down);
            A564_FN(vmerge_transpose_ip)(x + h, H, down);
        }
    } else if (M == 128 || M == 2048) {
        long long P = M >> 3, p = P * 8;
        A564_FN(r_3st8)(x, x, M, 1); for (int i = 0; i < 8; i++) A564_FN(vmerge_up)(x + p * i, P);
        A564_FN(r_3st8)(x, x, M, 2); for (int i = 0; i < 8; i++) A564_FN(vmerge_up)(x + p * i, P);
        A564_FN(r_3st8)(x, dst, M, 4);
        if (tmp) { for (int i = 0; i < 8; i++) A564_FN(vmerge_transpose_out)(tmp + p * i, x, P, M, P * i, down); }
        else     { for (int i = 0; i < 8; i++) A564_FN(vmerge_transpose_ip)(x + p * i, P, down); }
    } else {
        long long Q = M >> 2, q = Q * 8;
        A564_FN(r_2st4)(x, x, M, 1); for (int i = 0; i < 4; i++) A564_FN(vmerge_up)(x + q * i, Q);
        A564_FN(r_2st4)(x, x, M, 2); for (int i = 0; i < 4; i++) A564_FN(vmerge_up)(x + q * i, Q);
        A564_FN(r_2st4)(x, dst, M, 4);
        if (tmp) { for (int i = 0; i < 4; i++) A564_FN(vmerge_transpose_out)(tmp + q * i, x, Q, M, Q * i, down); }
        else     { for (int i = 0; i < 4; i++) A564_FN(vmerge_transpose_ip)(x + q * i, Q, down); }
    }
    if (!tmp) tt512_permute_64B_inplace((unsigned char *)x, M, 3, down);
}

#define A564_R_ST3_LOOP(OP) do { \
    for (long long i = 0; i < (R >> 1); i++) { \
        long long o1 = i * 8, o2 = (R - 1 - i) * 8; \
        __m512i a0 = LOAD512(src + 0*r + o1), b2 = LOAD512(src + 2*r + o2); \
        __m512i a1 = LOAD512(src + 1*r + o1), b1 = LOAD512(src + 1*r + o2); \
        __m512i b0 = LOAD512(src + 0*r + o2), a2 = LOAD512(src + 2*r + o1); \
        OP(a0, b2); OP(a1, b1); OP(b0, a2); \
        A512_64_MM(a0, a2); A512_64_MM(a0, a1); A512_64_MM(a1, a2); \
        STORE512(dst + 0*r + o1, a0); STORE512(dst + 1*r + o1, a1); STORE512(dst + 2*r + o1, a2); \
        A512_64_MM(b0, b2); A512_64_MM(b0, b1); A512_64_MM(b1, b2); \
        STORE512(dst + 0*r + o2, b0); STORE512(dst + 1*r + o2, b1); STORE512(dst + 2*r + o2, b2); \
    } \
} while (0)

#define A564_R_ST6_LOOP(OP) do { \
    for (long long i = 0; i < (R >> 1); i++, s1 += 64, s2 -= 64, d1 += 64, d2 -= 64) { \
        uint8_t *s1h = s1 + b3, *s2h = s2 + b3; \
        __m512i a0 = LOAD512(s1),      b5 = LOAD512(s2h + b2); \
        __m512i a1 = LOAD512(s1 + b),  b4 = LOAD512(s2h + b); \
        __m512i a2 = LOAD512(s1 + b2), b3v = LOAD512(s2h); \
        __m512i b0 = LOAD512(s2),      a5 = LOAD512(s1h + b2); \
        __m512i b1 = LOAD512(s2 + b),  a4 = LOAD512(s1h + b); \
        __m512i b2v = LOAD512(s2 + b2), a3 = LOAD512(s1h); \
        OP(a0, b5); OP(a1, b4); OP(a2, b3v); \
        OP(b0, a5); OP(b1, a4); OP(b2v, a3); \
        A512_64_MM(a0, a3); A512_64_MM(a1, a4); A512_64_MM(a2, a5); \
        A512_64_MM(a0, a2); A512_64_MM(a0, a1); A512_64_MM(a1, a2); \
        A512_64_MM(a3, a5); A512_64_MM(a3, a4); A512_64_MM(a4, a5); \
        uint8_t *d1h = d1 + b3; \
        STORE512(d1, a0); STORE512(d1 + b, a1); STORE512(d1 + b2, a2); \
        STORE512(d1h, a3); STORE512(d1h + b, a4); STORE512(d1h + b2, a5); \
        A512_64_MM(b0, b3v); A512_64_MM(b1, b4); A512_64_MM(b2v, b5); \
        A512_64_MM(b0, b2v); A512_64_MM(b0, b1); A512_64_MM(b1, b2v); \
        A512_64_MM(b3v, b5); A512_64_MM(b3v, b4); A512_64_MM(b4, b5); \
        uint8_t *d2h = d2 + b3; \
        STORE512(d2, b0); STORE512(d2 + b, b1); STORE512(d2 + b2, b2v); \
        STORE512(d2h, b3v); STORE512(d2h + b, b4); STORE512(d2h + b2, b5); \
    } \
} while (0)

#if TTSORT_MAX_STACK_BYTES >= 4096 || !defined(TTSORT_NO_MALLOC)
TTSORT_NOINLINE static void A564_FN(r_st3)(A512_64_TY *src, A512_64_TY *dst, long long R, int round) {
    const __m512i tt_p4 = _mm512_setr_epi64(7,6,5,4,3,2,1,0);
    long long r = R * 8;
    #define A564_OP1(x, y) A564_FN(lane_r1)(&(x), &(y))
    #define A564_OP2(x, y) A564_FN(lane_r2)(&(x), &(y))
    #define A564_OP4(x, y) A564_FN(lane_r4)(&(x), &(y), tt_p4)
    if (round == 1)      A564_R_ST3_LOOP(A564_OP1);
    else if (round == 2) A564_R_ST3_LOOP(A564_OP2);
    else                 A564_R_ST3_LOOP(A564_OP4);
    #undef A564_OP1
    #undef A564_OP2
    #undef A564_OP4
}

TTSORT_NOINLINE static void A564_FN(r_st6)(A512_64_TY *src, A512_64_TY *dst, long long R, int round) {
    const __m512i tt_p4 = _mm512_setr_epi64(7,6,5,4,3,2,1,0);
    size_t b = (size_t)R * 64u, b2 = b * 2u, b3 = b * 3u;
    uint8_t *s1 = (uint8_t *)src, *s2 = (uint8_t *)src + (size_t)(R - 1) * 64u;
    uint8_t *d1 = (uint8_t *)dst, *d2 = (uint8_t *)dst + (size_t)(R - 1) * 64u;
    #define A564_OP1(x, y) A564_FN(lane_r1)(&(x), &(y))
    #define A564_OP2(x, y) A564_FN(lane_r2)(&(x), &(y))
    #define A564_OP4(x, y) A564_FN(lane_r4)(&(x), &(y), tt_p4)
    if (round == 1)      A564_R_ST6_LOOP(A564_OP1);
    else if (round == 2) A564_R_ST6_LOOP(A564_OP2);
    else                 A564_R_ST6_LOOP(A564_OP4);
    #undef A564_OP1
    #undef A564_OP2
    #undef A564_OP4
}

TTSORT_NOINLINE static void A564_FN(vpm_finish_3x)(A512_64_TY *x, A512_64_TY *tmp, long long M, int down) {
    A564_FN(vpm_vsort)(x, M);
    int ctz = ttsort_ctz64((uint64_t)M);
    int mod3 = ctz - 3 * ((ctz * 43) >> 7);
    if (mod3 == 2 && ctz >= 5) {
        long long R = 1LL << (ctz - 1), r = R * 8;
        A564_FN(r_st6)(x, x, R, 1); for (int i = 0; i < 6; i++) A564_FN(vmerge_up)(x + i * r, R);
        A564_FN(r_st6)(x, x, R, 2); for (int i = 0; i < 6; i++) A564_FN(vmerge_up)(x + i * r, R);
        A564_FN(r_st6)(x, tmp, R, 4);
        for (int i = 0; i < 6; i++) A564_FN(vmerge_transpose_out)(tmp + i * r, x, R, M, i * R, down);
        return;
    }
    long long R = 1LL << ctz, r = R * 8;
    A564_FN(r_st3)(x, x, R, 1); for (int i = 0; i < 3; i++) A564_FN(vmerge_up)(x + i * r, R);
    A564_FN(r_st3)(x, x, R, 2); for (int i = 0; i < 3; i++) A564_FN(vmerge_up)(x + i * r, R);
    A564_FN(r_st3)(x, tmp, R, 4);
    for (int i = 0; i < 3; i++) A564_FN(vmerge_transpose_out)(tmp + i * r, x, R, M, i * R, down);
}
#endif
#undef A564_R_ST3_LOOP
#undef A564_R_ST6_LOOP

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void A564_FN(vpm_leaf_small)(A512_64_TY *x, long long n, int down) {
    TTSORT_ALIGN64 A512_64_TY tmp[512];
    A564_FN(vpm_finish)(x, tmp, n >> 3, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
TTSORT_NOINLINE static void A564_FN(vpm_leaf_small_3x)(A512_64_TY *x, long long n, int down) {
    TTSORT_ALIGN64 A512_64_TY tmp[384];
    A564_FN(vpm_finish_3x)(x, tmp, n >> 3, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void A564_FN(vpm_leaf_l1)(A512_64_TY *x, long long n, int down) {
    TTSORT_ALIGN64 A512_64_TY tmp[4096];
    A564_FN(vpm_finish)(x, tmp, n >> 3, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
TTSORT_NOINLINE static void A564_FN(vpm_leaf_l1_3x)(A512_64_TY *x, long long n, int down) {
    TTSORT_ALIGN64 A512_64_TY tmp[3072];
    A564_FN(vpm_finish_3x)(x, tmp, n >> 3, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#ifndef TTSORT_NO_MALLOC
TTSORT_NOINLINE static int A564_FN(vpm_leaf_l2_3x)(A512_64_TY *x, long long n, int down) {
    A512_64_TY *tmp = (A512_64_TY *)ttsort_alloc(n, sizeof(A512_64_TY));
    if (!tmp) return 0;
    A564_FN(vpm_finish_3x)(x, tmp, n >> 3, down);
    ttsort_free_zero(tmp, (size_t)n * sizeof(A512_64_TY));
    return 1;
}
#endif

static int A564_FN(vpm_sort_3pow2)(A512_64_TY *x, long long n, int down) {
    if (n < 384) return 0;
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n <= 384) { A564_FN(vpm_leaf_small_3x)(x, n, down); return 1; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 3072) { A564_FN(vpm_leaf_l1_3x)(x, n, down); return 1; }
#endif
#ifndef TTSORT_NO_MALLOC
    if (n <= 98304) return A564_FN(vpm_leaf_l2_3x)(x, n, down);
#endif
    (void)x; (void)down;
    return 0;
}

TTSORT_NOINLINE static void A564_FN(V_16)(A512_64_TY *x, int down) {
    __m512i v0 = LOAD512(x), v1 = LOAD512(x + 8);
    if (!down) {
        A512_64_MM(v0, v1);
        STORE512(x, A564_FN(V_8_reg)(v0)); STORE512(x + 8, A564_FN(V_8_reg)(v1));
    } else {
        A512_64_MM(v1, v0);
        STORE512(x, tt512_rev8_i64(A564_FN(V_8_reg)(v0)));
        STORE512(x + 8, tt512_rev8_i64(A564_FN(V_8_reg)(v1)));
    }
}

TTSORT_NOINLINE static void A564_FN(V_32)(A512_64_TY *x, int down) {
    __m512i v0=LOAD512(x), v1=LOAD512(x+8), v2=LOAD512(x+16), v3=LOAD512(x+24);
    if (!down) {
        A512_64_MM(v0, v2); A512_64_MM(v1, v3); A512_64_MM(v0, v1); A512_64_MM(v2, v3);
        STORE512(x, A564_FN(V_8_reg)(v0)); STORE512(x+8, A564_FN(V_8_reg)(v1));
        STORE512(x+16, A564_FN(V_8_reg)(v2)); STORE512(x+24, A564_FN(V_8_reg)(v3));
    } else {
        A512_64_MM(v2, v0); A512_64_MM(v3, v1); A512_64_MM(v1, v0); A512_64_MM(v3, v2);
        STORE512(x, tt512_rev8_i64(A564_FN(V_8_reg)(v0))); STORE512(x+8, tt512_rev8_i64(A564_FN(V_8_reg)(v1)));
        STORE512(x+16, tt512_rev8_i64(A564_FN(V_8_reg)(v2))); STORE512(x+24, tt512_rev8_i64(A564_FN(V_8_reg)(v3)));
    }
}

TTSORT_NOINLINE static void A564_FN(V_64)(A512_64_TY *x, int down) {
    __m512i v0=LOAD512(x), v1=LOAD512(x+8), v2=LOAD512(x+16), v3=LOAD512(x+24);
    __m512i v4=LOAD512(x+32), v5=LOAD512(x+40), v6=LOAD512(x+48), v7=LOAD512(x+56);
    if (!down) {
        A564_VMERGE8_REG(v0,v1,v2,v3,v4,v5,v6,v7);
        STORE512(x, A564_FN(V_8_reg)(v0)); STORE512(x+8, A564_FN(V_8_reg)(v1));
        STORE512(x+16, A564_FN(V_8_reg)(v2)); STORE512(x+24, A564_FN(V_8_reg)(v3));
        STORE512(x+32, A564_FN(V_8_reg)(v4)); STORE512(x+40, A564_FN(V_8_reg)(v5));
        STORE512(x+48, A564_FN(V_8_reg)(v6)); STORE512(x+56, A564_FN(V_8_reg)(v7));
    } else {
        A512_64_MM(v4,v0); A512_64_MM(v5,v1); A512_64_MM(v6,v2); A512_64_MM(v7,v3);
        A512_64_MM(v2,v0); A512_64_MM(v3,v1); A512_64_MM(v6,v4); A512_64_MM(v7,v5);
        A512_64_MM(v1,v0); A512_64_MM(v3,v2); A512_64_MM(v5,v4); A512_64_MM(v7,v6);
        STORE512(x, tt512_rev8_i64(A564_FN(V_8_reg)(v0))); STORE512(x+8, tt512_rev8_i64(A564_FN(V_8_reg)(v1)));
        STORE512(x+16, tt512_rev8_i64(A564_FN(V_8_reg)(v2))); STORE512(x+24, tt512_rev8_i64(A564_FN(V_8_reg)(v3)));
        STORE512(x+32, tt512_rev8_i64(A564_FN(V_8_reg)(v4))); STORE512(x+40, tt512_rev8_i64(A564_FN(V_8_reg)(v5)));
        STORE512(x+48, tt512_rev8_i64(A564_FN(V_8_reg)(v6))); STORE512(x+56, tt512_rev8_i64(A564_FN(V_8_reg)(v7)));
    }
}

TTSORT_NOINLINE static void A564_FN(V_pow2)(A512_64_TY *x, long long n, int down) {
    if (n <= 1) return;
    if (n == 2) { if (!down) A564_SMM(x[0], x[1]); else A564_SMM(x[1], x[0]); return; }
    if (n == 4) {
        A512_64_TY a=x[0], b=x[1], c=x[2], d=x[3];
        if (!down) { A564_SMM(a,c); A564_SMM(b,d); A564_SMM(a,b); A564_SMM(c,d); }
        else       { A564_SMM(c,a); A564_SMM(d,b); A564_SMM(b,a); A564_SMM(d,c); }
        x[0]=a; x[1]=b; x[2]=c; x[3]=d; return;
    }
    if (n == 8)   { __m512i v = A564_FN(V_8_reg)(LOAD512(x)); if (down) v = tt512_rev8_i64(v); STORE512(x, v); return; }
    if (n == 16)  { A564_FN(V_16)(x, down); return; }
    if (n == 32)  { A564_FN(V_32)(x, down); return; }
    if (n == 64)  { A564_FN(V_64)(x, down); return; }
    if (n == 128) { A564_FN(1stage_2)(x, 64, down); A564_FN(V_64)(x, down); A564_FN(V_64)(x + 64, down); return; }
    if (n == 256) { A564_FN(2stage_4)(x, 64, down); for (int i = 0; i < 4; i++) A564_FN(V_64)(x + 64*i, down); return; }
    if (n >= 8192) {
        long long p = n >> 2;
        A564_FN(2stage_4)(x, p, down);
        for (int i = 0; i < 4; i++) A564_FN(V_pow2)(x + p*i, p, down);
        return;
    }
    long long p = n >> 3;
    if (!down) A564_FN(3stage_8_up)(x, p, p); else A564_FN(3stage_8_down)(x, p);
    for (int i = 0; i < 8; i++) A564_FN(V_pow2)(x + p*i, p, down);
}

TTSORT_NOINLINE static void A564_FN(sort_pow2)(A512_64_TY *x, long long n, int down) {
    if (n <= 1) return;
    if (n == 2)   { if (!down) A564_SMM(x[0], x[1]); else A564_SMM(x[1], x[0]); return; }
    if (n == 4)   { A512_64_SORT_SMALL(x, 4); if (down) A564_FN(reverse)(x, 4); return; }
    if (n == 8)   { __m512i v = A564_FN(sort_8_reg)(LOAD512(x)); if (down) v = tt512_rev8_i64(v); STORE512(x, v); return; }
    if (n == 16)  { A564_FN(sort_16)(x, down); return; }
    if (n == 32)  { A564_FN(sort_32)(x, down); return; }
    if (n == 64)  { A564_FN(sort_64)(x, down); return; }
    if (n == 128) { A564_FN(sort_128)(x, down); return; }
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n <= 512) { A564_FN(vpm_leaf_small)(x, n, down); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 4096) { A564_FN(vpm_leaf_l1)(x, n, down); return; }
#endif
    if (n <= (TT512_INPLACE_MAX_M * 8LL)) { A564_FN(vpm_finish)(x, NULL, n >> 3, down); return; }
    long long h = n >> 1;
    A564_FN(sort_pow2)(x, h, !down);
    A564_FN(sort_pow2)(x + h, h, down);
    A564_FN(V_pow2)(x, n, down);
}

#if TTSORT_MAX_STACK_BYTES >= 4096
static inline void A564_FN(sort_pad_in)(A512_64_TY *buf, const A512_64_TY *x, long long n, long long cap) {
    __m512i inf = _mm512_set1_epi64(A512_64_INF);
    long long k = n & ~7LL;
    for (long long i = 0; i < k; i += 8) STORE512(buf + i, LOAD512(x + i));
    STORE512(buf + k, _mm512_mask_loadu_epi64(inf, tt512_mask8(n - k), x + k));
    for (long long i = k + 8; i < cap; i += 8) STORE512(buf + i, inf);
}

static inline void A564_FN(sort_pad_out)(A512_64_TY *x, const A512_64_TY *buf, long long n) {
    long long k = n & ~7LL;
    for (long long i = 0; i < k; i += 8) STORE512(x + i, LOAD512(buf + i));
    _mm512_mask_storeu_epi64(x + k, tt512_mask8(n - k), LOAD512(buf + k));
}

TTSORT_NOINLINE static void A564_FN(sort_pad)(A512_64_TY *x, long long n, long long cap) {
#if TTSORT_MAX_STACK_BYTES >= 8192
    TTSORT_ALIGN64 A512_64_TY buf[1024];
#else
    TTSORT_ALIGN64 A512_64_TY buf[512];
#endif
    A564_FN(sort_pad_in)(buf, x, n, cap);
    if (ttsort_is_3pow2(cap)) (void)A564_FN(vpm_sort_3pow2)(buf, cap, 0);
    else                      A564_FN(sort_pow2)(buf, cap, 0);
    A564_FN(sort_pad_out)(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif

#define PUB_PFX           A512_64_PFX
#define PUB_B             avx512
#define PUB_BITS          64
#define PUB_VEC           __m512i
#define PUB_LANES         8
#define PUB_LOAD          LOAD512
#define PUB_STORE         STORE512
#define PUB_SET1          _mm512_set1_epi64
#define PUB_XOR           _mm512_xor_si512
#ifdef A512_64_NATIVE_UINT
#define PUB_NATIVE_UINT   1
#else
#define PUB_SKIP_UINT     1
#ifdef TTSORT_SUPERCOP_ONLY
#define PUB_SKIP_FLOAT    1
#else
#define PUB_FLOAT_FLIP    tt512_64_float_flip_vec
#endif
#endif
#define PUB_DOWN_POW2_MIN 8
#define PUB_Q_INIT        64
#define PUB_3Q4_MIN_N     512
#define PUB_SORT_POW2     A564_FN(sort_pow2)
#define PUB_SORT_3POW2    A564_FN(vpm_sort_3pow2)
#define PUB_V_POW2        A564_FN(V_pow2)
#define PUB_3STAGE_6_UP   A564_FN(3stage_6_up)
#define PUB_3STAGE_6_DOWN A564_FN(3stage_6_down)
#define PUB_V_SORT        A564_FN(V_sort)
#define PUB_REVERSE       A564_FN(reverse)
#include "ttsort_pub_sort.inc"

void A564_PUB_SORT(A512_64_TY *x, long long n) {
    if (n <= 1) return;
    if (!(n & (n - 1))) {
        switch (n) {
            case 2: case 4: A512_64_SORT_SMALL(x, n); return;
            case 8:   STORE512(x, A564_FN(sort_8_reg)(LOAD512(x))); return;
            case 16:  A564_FN(sort_16)(x, 0); return;
            case 32:  A564_FN(sort_32)(x, 0); return;
            case 64:  A564_FN(sort_64)(x, 0); return;
            case 128: A564_FN(sort_128)(x, 0); return;
            default:  A564_FN(sort_pow2)(x, n, 0); return;
        }
    }
    if (n <= 7)   { A512_64_SORT_SMALL(x, n); return; }
    if (n < 16)   { A564_FN(sort_8to16)(x, n); return; }
    if (n < 32)   { A564_FN(sort_16to32)(x, n); return; }
    if (n < 64)   { A564_FN(sort_32to64)(x, n); return; }
    if (n >= 97 && n < 128)  { A564_FN(merge_64to128)(x, n); return; }
    if (n >= 193 && n < 256) {
        A564_FN(sort_pow2)(x, 128, 1);
        A564_FN(merge_64to128)(x + 128, n - 128);
        __m512i inf = _mm512_set1_epi64(A512_64_INF);
        long long d = n - 128;
        for (long long i = 0; i < 128; i += 8) {
            __mmask8 mk = tt512_mask8(d - i);
            A512_64_TY *bp = TT512_MPTR(x, 128 + i, mk);
            __m512i a = LOAD512(x + i), b = _mm512_mask_loadu_epi64(inf, mk, bp);
            A512_64_MM(a, b);
            STORE512(x + i, a);
            _mm512_mask_storeu_epi64(bp, mk, b);
        }
        A564_FN(V_pow2)(x, 128, 0);
        A564_FN(vtail_masked)(x + 128, d);
        return;
    }
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n >= 385 && n < 512) { A564_FN(sort_pad)(x, n, 512); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n >= 721 && n < 768) { A564_FN(sort_pad)(x, n, 768); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 8192
    if (n >= 769 && n < 1024){ A564_FN(sort_pad)(x, n, 1024); return; }
#endif
    A564_FN(sort_tail)(x, n);
}

#undef A564_CAT2
#undef A564_CAT
#undef A564_FN
#undef A564_PUB_SORT
#undef A564_SMM
#undef A564_MM128
#undef A564_R1_128
#undef A564_SORT16_CORE
#undef A564_SORT32_CORE
#undef A564_VMERGE8_REG
#undef A564_SORT64_CORE
#undef A512_64_PFX
#undef A512_64_TY
#undef A512_64_MIN
#undef A512_64_MAX
#undef A512_64_MIN128
#undef A512_64_MAX128
#undef A512_64_MMAX
#undef A512_64_MM
#undef A512_64_INF
#undef A512_64_SCALAR_MM
#undef A512_64_SORT_SMALL
#ifdef A512_64_NATIVE_UINT
#undef A512_64_NATIVE_UINT
#endif
