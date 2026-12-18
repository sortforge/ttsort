/*
 * Parameterized AVX-512 32-bit sorting engine (int32x16 or native uint32x16).
 *
 * Included by ttsort_avx512.c for signed int32_t and native unsigned uint32_t.
 */

#define A532_CAT2(a, b) a##_##b
#define A532_CAT(a, b)  A532_CAT2(a, b)
#define A532_FN(name)   A532_CAT(A512_32_PFX, name)
#ifdef A512_32_NATIVE_UINT
#define A532_PUB_SORT   ttsort_avx512_uint32
#else
#define A532_PUB_SORT   ttsort_avx512_int32
#endif
#define A532_SMM(a, b)  A512_32_SCALAR_MM(&(a), &(b))

static inline __m512i A532_FN(tail_load)(const A512_32_TY *ptr, long long rem) {
    return _mm512_mask_loadu_epi32(_mm512_set1_epi32(A512_32_INF), tt512_mask16(rem), ptr);
}

static inline void A532_FN(tail_store)(A512_32_TY *ptr, long long rem, __m512i v) {
    _mm512_mask_storeu_epi32(ptr, tt512_mask16(rem), v);
}

#if !defined(TTSORT_ENABLE_AVX2) || !defined(A512_32_NATIVE_UINT)
static inline __m256i A532_FN(V_8_reg)(__m256i v) {
    __m256i p = _mm256_permute2x128_si256(v, v, 0x01);
    v = A512_32_MMAX256(A512_32_MIN256(v, p), 0xF0u, v, p);
    p = _mm256_shuffle_epi32(v, 0x4E);
    v = A512_32_MMAX256(A512_32_MIN256(v, p), 0xCCu, v, p);
    p = _mm256_shuffle_epi32(v, 0xB1);
    return A512_32_MMAX256(A512_32_MIN256(v, p), 0xAAu, v, p);
}

static inline __m256i A532_FN(sort_8_reg)(__m256i v) {
    const __m256i rev8 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    __m256i p = _mm256_shuffle_epi32(v, 0xB1);
    v = A512_32_MMAX256(A512_32_MIN256(v, p), 0xAAu, v, p);
    p = _mm256_shuffle_epi32(v, 0x1B);
    v = A512_32_MMAX256(A512_32_MIN256(v, p), 0xCCu, v, p);
    p = _mm256_shuffle_epi32(v, 0xB1);
    v = A512_32_MMAX256(A512_32_MIN256(v, p), 0xAAu, v, p);
    p = _mm256_permutexvar_epi32(rev8, v);
    v = A512_32_MMAX256(A512_32_MIN256(v, p), 0xF0u, v, p);
    p = _mm256_shuffle_epi32(v, 0x4E);
    v = A512_32_MMAX256(A512_32_MIN256(v, p), 0xCCu, v, p);
    p = _mm256_shuffle_epi32(v, 0xB1);
    return A512_32_MMAX256(A512_32_MIN256(v, p), 0xAAu, v, p);
}
#endif

static inline __m512i A532_FN(V_16_reg)(__m512i v) {
    __m512i p = _mm512_shuffle_i32x4(v, v, 0x4E);
    v = A512_32_MMAX(A512_32_MIN(v, p), 0xFF00u, v, p);
    p = _mm512_shuffle_i32x4(v, v, 0xB1);
    v = A512_32_MMAX(A512_32_MIN(v, p), 0xF0F0u, v, p);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0x4E);
    v = A512_32_MMAX(A512_32_MIN(v, p), 0xCCCCu, v, p);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xB1);
    return A512_32_MMAX(A512_32_MIN(v, p), 0xAAAAu, v, p);
}

#if !defined(TTSORT_ENABLE_AVX2) || !defined(A512_32_NATIVE_UINT)
static inline __m512i A532_FN(sort_16_reg)(__m512i v) {
    const __m512i p3 = _mm512_setr_epi32(7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8);
    __m512i p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0x4E);
    v = A512_32_MMAX(A512_32_MIN(v, p), 0xCCCCu, v, p);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xB1);
    v = A512_32_MMAX(A512_32_MIN(v, p), 0xAAAAu, v, p);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xD8);
    v = A512_32_MMAX(A512_32_MIN(v, p), 0x4444u, v, p);
    p = _mm512_permutexvar_epi32(p3, v);
    v = A512_32_MMAX(A512_32_MIN(v, p), 0x0FF0u, v, p);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0x4E);
    v = A512_32_MMAX(A512_32_MIN(v, p), 0x33CCu, v, p);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xB1);
    v = A512_32_MMAX(A512_32_MIN(v, p), 0x55AAu, v, p);
    p = _mm512_shuffle_i32x4(v, v, 0x4E);
    v = A512_32_MMAX(A512_32_MIN(v, p), 0xFF00u, v, p);
    p = _mm512_shuffle_i32x4(v, v, 0xB1);
    v = A512_32_MMAX(A512_32_MIN(v, p), 0xF0F0u, v, p);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0x4E);
    v = A512_32_MMAX(A512_32_MIN(v, p), 0xCCCCu, v, p);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xB1);
    return A512_32_MMAX(A512_32_MIN(v, p), 0xAAAAu, v, p);
}
#endif

#define VPM_PFX               A512_32_PFX
#define VPM_TY                A512_32_TY
#define VPM_VEC               __m512i
#define VPM_LOAD              LOAD512
#define VPM_STORE             STORE512
#define VPM_MM                A512_32_MM
#define VPM_REV               tt512_rev16_i32
#define VPM_LANES             16
#define VPM_EMIT_3X           1
#define VPM_NO_VM2_12         1
#define VPM_REGS_32           1
#define VPM_ENABLE_BLOCKED_F4 1
#include "ttsort_vpm.inc"

#define LM_PFX           A512_32_PFX
#define LM_TY            A512_32_TY
#define LM_VEC           __m512i
#define LM_LOAD          LOAD512
#define LM_STORE         STORE512
#define LM_MM            A512_32_MM
#define LM_SCALAR_MM     A512_32_SCALAR_MM
#define LM_TAIL_LOAD     A532_FN(tail_load)
#define LM_TAIL_STORE    A532_FN(tail_store)
#define LM_LANES         16
#define LM_MIN_Q         128
#define LM_EMIT_1STAGE_2 1
#define LM_SMALL_V_DECLS static void A532_FN(vtail_masked)(A512_32_TY *x, long long n);
#define LM_SMALL_V_HOOK  if (n <= 128) { A532_FN(vtail_masked)(x, n); return; }
#include "ttsort_merge.inc"

static inline void A532_FN(lane_r1)(__m512i *vk, __m512i *vm) {
    __m512i a = *vk, vp = _mm512_shuffle_epi32(*vm, (_MM_PERM_ENUM)0xB1);
    __m512i lo = A512_32_MIN(a, vp), hi = A512_32_MAX(a, vp);
    *vk = _mm512_mask_mov_epi32(lo, 0xAAAAu, hi);
    *vm = _mm512_shuffle_epi32(_mm512_mask_mov_epi32(hi, 0xAAAAu, lo), (_MM_PERM_ENUM)0xB1);
}

static inline void A532_FN(lane_r2)(__m512i *vk, __m512i *vm) {
    __m512i a = *vk, vp = _mm512_shuffle_epi32(*vm, (_MM_PERM_ENUM)0x1B);
    __m512i lo = A512_32_MIN(a, vp), hi = A512_32_MAX(a, vp);
    __m512i nk = _mm512_mask_mov_epi32(lo, 0xCCCCu, hi);
    __m512i nm = _mm512_shuffle_epi32(_mm512_mask_mov_epi32(hi, 0xCCCCu, lo), (_MM_PERM_ENUM)0x1B);
    __m512i pk = _mm512_shuffle_epi32(nk, (_MM_PERM_ENUM)0xB1);
    __m512i pm = _mm512_shuffle_epi32(nm, (_MM_PERM_ENUM)0xB1);
    *vk = A512_32_MMAX(A512_32_MIN(nk, pk), 0xAAAAu, nk, pk);
    *vm = A512_32_MMAX(A512_32_MIN(nm, pm), 0xAAAAu, nm, pm);
}

static inline void A532_FN(lane_perm)(__m512i *vk, __m512i *vm, __m512i perm, __mmask16 mask, int sub_stages) {
    __m512i a = *vk, vp = _mm512_permutexvar_epi32(perm, *vm);
    __m512i lo = A512_32_MIN(a, vp), hi = A512_32_MAX(a, vp);
    __m512i nk = _mm512_mask_mov_epi32(lo, mask, hi);
    __m512i nm = _mm512_permutexvar_epi32(perm, _mm512_mask_mov_epi32(hi, mask, lo));
    if (sub_stages >= 3) {
        __m512i pk = _mm512_shuffle_i32x4(nk, nk, 0xB1);
        nk = A512_32_MMAX(A512_32_MIN(nk, pk), 0xF0F0u, nk, pk);
        __m512i pm = _mm512_shuffle_i32x4(nm, nm, 0xB1);
        nm = A512_32_MMAX(A512_32_MIN(nm, pm), 0xF0F0u, nm, pm);
    }
    if (sub_stages >= 2) {
        __m512i pk = _mm512_shuffle_epi32(nk, (_MM_PERM_ENUM)0x4E);
        nk = A512_32_MMAX(A512_32_MIN(nk, pk), 0xCCCCu, nk, pk);
        __m512i pm = _mm512_shuffle_epi32(nm, (_MM_PERM_ENUM)0x4E);
        nm = A512_32_MMAX(A512_32_MIN(nm, pm), 0xCCCCu, nm, pm);
    }
    __m512i pk = _mm512_shuffle_epi32(nk, (_MM_PERM_ENUM)0xB1);
    nk = A512_32_MMAX(A512_32_MIN(nk, pk), 0xAAAAu, nk, pk);
    __m512i pm = _mm512_shuffle_epi32(nm, (_MM_PERM_ENUM)0xB1);
    nm = A512_32_MMAX(A512_32_MIN(nm, pm), 0xAAAAu, nm, pm);
    *vk = nk; *vm = nm;
}

#if !defined(TTSORT_ENABLE_AVX2) || !defined(A512_32_NATIVE_UINT)
TTSORT_NOINLINE static void A532_FN(sort_8to16)(A512_32_TY *x, long long n) {
    const __m256i rev8 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    __mmask8 m1 = tt512_mask8(n - 8);
    __m256i v0 = A532_FN(sort_8_reg)(_mm256_loadu_si256((const __m256i *)x));
    __m256i v1 = A532_FN(sort_8_reg)(_mm256_mask_loadu_epi32(_mm256_set1_epi32(A512_32_INF), m1, x + 8));
    v1 = _mm256_permutexvar_epi32(rev8, v1);
    __m256i lo = A512_32_MIN256(v0, v1);
    __m256i hi = A512_32_MAX256(v0, v1);
    _mm256_storeu_si256((__m256i *)x, A532_FN(V_8_reg)(lo));
    _mm256_mask_storeu_epi32(x + 8, m1, A532_FN(V_8_reg)(hi));
}

#define A532_SORT32_CORE(v0,v1) do { \
    const __m512i tt_fp_7 = _mm512_setr_epi32(7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8); \
    const __m512i tt_fp_15 = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0); \
    A512_32_MM(v0, v1); \
    v1 = _mm512_shuffle_epi32(v1, (_MM_PERM_ENUM)0xB1); A512_32_MM(v0, v1); SPLIT512_EO(v0, v1); A512_32_MM(v0, v1); \
    v1 = _mm512_shuffle_epi32(v1, (_MM_PERM_ENUM)0x1B); A512_32_MM(v0, v1); SPLIT512_U64(v0, v1); A512_32_MM(v0, v1); \
    SPLIT512_EO(v0, v1); A512_32_MM(v0, v1); v1 = _mm512_permutexvar_epi32(tt_fp_7, v1); A512_32_MM(v0, v1); \
    SPLIT512_EO(v0, v1); A512_32_MM(v0, v1); SPLIT512_EO(v0, v1); A512_32_MM(v0, v1); \
    SPLIT512_Q128(v0, v1); A512_32_MM(v0, v1); v1 = _mm512_permutexvar_epi32(tt_fp_15, v1); A512_32_MM(v0, v1); \
    SPLIT512_EO(v0, v1); A512_32_MM(v0, v1); SPLIT512_EO(v0, v1); A512_32_MM(v0, v1); \
    SPLIT512_H256(v0, v1); A512_32_MM(v0, v1); SPLIT512_Q128(v0, v1); A512_32_MM(v0, v1); \
    SPLIT512_EO(v0, v1); \
} while (0)

TTSORT_NOINLINE static void A532_FN(sort_32)(A512_32_TY *x, int down) {
    const __m512i tt_fidx_up = _mm512_setr_epi32(0,2,8,10,4,6,12,14,1,3,9,11,5,7,13,15);
    const __m512i tt_fidx_dn = _mm512_setr_epi32(15,13,7,5,11,9,3,1,14,12,6,4,10,8,2,0);
    __m512i v0 = LOAD512(x + 0); __m512i v1 = LOAD512(x + 16);
    A532_SORT32_CORE(v0, v1);
    if (!down) {
        STORE512(x + 0, _mm512_permutexvar_epi32(tt_fidx_up, v0)); STORE512(x + 16, _mm512_permutexvar_epi32(tt_fidx_up, v1));
    } else {
        STORE512(x + 0, _mm512_permutexvar_epi32(tt_fidx_dn, v1)); STORE512(x + 16, _mm512_permutexvar_epi32(tt_fidx_dn, v0));
    }
}
#endif

#if !defined(TTSORT_ENABLE_AVX2)
TTSORT_NOINLINE static void A532_FN(sort_16to32)(A512_32_TY *x, long long n) {
    const __m512i fidx_up = _mm512_setr_epi32(0,2,8,10,4,6,12,14,1,3,9,11,5,7,13,15);
    __mmask16 m1 = tt512_mask16(n - 16);
    __m512i v0 = LOAD512(x);
    __m512i v1 = _mm512_mask_loadu_epi32(_mm512_set1_epi32(A512_32_INF), m1, x + 16);
    A532_SORT32_CORE(v0, v1);
    STORE512(x, _mm512_permutexvar_epi32(fidx_up, v0));
    _mm512_mask_storeu_epi32(x + 16, m1, _mm512_permutexvar_epi32(fidx_up, v1));
}
#endif

#define A532_SORT64_CORE(v0,v1,v2,v3) do { \
    const __m512i tt_fp_7 = _mm512_setr_epi32(7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8); \
    const __m512i tt_fp_15 = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0); \
    A512_32_MM(v0, v1); A512_32_MM(v2, v3); A512_32_MM(v0, v2); A512_32_MM(v1, v3); \
    A512_32_MM(v1, v2); \
    v3 = _mm512_shuffle_epi32(v3, (_MM_PERM_ENUM)0xB1); A512_32_MM(v0, v3); v1 = _mm512_shuffle_epi32(v1, (_MM_PERM_ENUM)0xB1); A512_32_MM(v2, v1); \
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); \
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); v3 = _mm512_shuffle_epi32(v3, (_MM_PERM_ENUM)0x1B); A512_32_MM(v0, v3); \
    v2 = _mm512_shuffle_epi32(v2, (_MM_PERM_ENUM)0x1B); A512_32_MM(v1, v2); A512_32_MM(v0, v1); A512_32_MM(v2, v3); \
    SPLIT512_U64(v0, v1); SPLIT512_U64(v2, v3); A512_32_MM(v0, v1); A512_32_MM(v2, v3); \
    SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); A512_32_MM(v0, v1); A512_32_MM(v2, v3); \
    v3 = _mm512_permutexvar_epi32(tt_fp_7, v3); A512_32_MM(v0, v3); v1 = _mm512_permutexvar_epi32(tt_fp_7, v1); A512_32_MM(v2, v1); \
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); \
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); \
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); SPLIT512_Q128(v0, v2); SPLIT512_Q128(v1, v3); \
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); v3 = _mm512_permutexvar_epi32(tt_fp_15, v3); A512_32_MM(v0, v3); \
    v2 = _mm512_permutexvar_epi32(tt_fp_15, v2); A512_32_MM(v1, v2); A512_32_MM(v0, v1); A512_32_MM(v2, v3); \
    SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); A512_32_MM(v0, v2); A512_32_MM(v1, v3); \
    SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); A512_32_MM(v0, v1); A512_32_MM(v2, v3); \
    SPLIT512_H256(v0, v1); SPLIT512_H256(v2, v3); A512_32_MM(v0, v1); A512_32_MM(v2, v3); \
    SPLIT512_Q128(v0, v2); SPLIT512_Q128(v1, v3); A512_32_MM(v0, v2); A512_32_MM(v1, v3); \
    SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); \
} while (0)

TTSORT_NOINLINE static void A532_FN(sort_64)(A512_32_TY *x, int down) {
    __m512i v0 = LOAD512(x + 0); __m512i v1 = LOAD512(x + 16); __m512i v2 = LOAD512(x + 32); __m512i v3 = LOAD512(x + 48);
    A532_SORT64_CORE(v0, v1, v2, v3);
    if (!down) {
        STORE512(x + 0, v0); STORE512(x + 16, v1);
        STORE512(x + 32, v2); STORE512(x + 48, v3);
    } else {
        STORE512(x + 0, tt512_rev16_i32(v3)); STORE512(x + 16, tt512_rev16_i32(v2));
        STORE512(x + 32, tt512_rev16_i32(v1)); STORE512(x + 48, tt512_rev16_i32(v0));
    }
}

#if !defined(TTSORT_ENABLE_AVX2)
TTSORT_NOINLINE static void A532_FN(sort_32to64)(A512_32_TY *x, long long n) {
    __m512i inf = _mm512_set1_epi32(A512_32_INF);
    __mmask16 m2 = tt512_mask16(n - 32), m3 = tt512_mask16(n - 48);
    __m512i v0 = LOAD512(x), v1 = LOAD512(x + 16);
    __m512i v2 = _mm512_mask_loadu_epi32(inf, m2, x + 32);
    __m512i v3 = _mm512_mask_loadu_epi32(inf, m3, TT512_MPTR(x, 48, m3));
    A532_SORT64_CORE(v0, v1, v2, v3);
    STORE512(x, v0); STORE512(x + 16, v1);
    _mm512_mask_storeu_epi32(x + 32, m2, v2);
    _mm512_mask_storeu_epi32(TT512_MPTR(x, 48, m3), m3, v3);
}
#endif

#define A532_VMERGE8_REG(v0,v1,v2,v3,v4,v5,v6,v7) do { \
    A512_32_MM(v0,v4); A512_32_MM(v1,v5); A512_32_MM(v2,v6); A512_32_MM(v3,v7); \
    A512_32_MM(v0,v2); A512_32_MM(v1,v3); A512_32_MM(v4,v6); A512_32_MM(v5,v7); \
    A512_32_MM(v0,v1); A512_32_MM(v2,v3); A512_32_MM(v4,v5); A512_32_MM(v6,v7); \
} while (0)

#define A532_SORT128_CORE(v0,v1,v2,v3,v4,v5,v6,v7) do { \
    const __m512i tt_fp_7 = _mm512_setr_epi32(7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8); \
    const __m512i tt_fp_15 = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0); \
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); A512_32_MM(v4, v6); A512_32_MM(v5, v7); \
    A512_32_MM(v0, v4); A512_32_MM(v1, v5); A512_32_MM(v2, v6); A512_32_MM(v3, v7); \
    A512_32_MM(v0, v1); A512_32_MM(v2, v3); A512_32_MM(v4, v5); A512_32_MM(v6, v7); \
    A512_32_MM(v2, v4); A512_32_MM(v3, v5); A512_32_MM(v1, v4); A512_32_MM(v3, v6); \
    A512_32_MM(v1, v2); A512_32_MM(v3, v4); A512_32_MM(v5, v6); \
    v7 = _mm512_shuffle_epi32(v7, (_MM_PERM_ENUM)0xB1); A512_32_MM(v0, v7); v5 = _mm512_shuffle_epi32(v5, (_MM_PERM_ENUM)0xB1); A512_32_MM(v2, v5); \
    v3 = _mm512_shuffle_epi32(v3, (_MM_PERM_ENUM)0xB1); A512_32_MM(v4, v3); v1 = _mm512_shuffle_epi32(v1, (_MM_PERM_ENUM)0xB1); A512_32_MM(v6, v1); \
    A512_32_MM(v0, v4); A512_32_MM(v1, v5); A512_32_MM(v2, v6); A512_32_MM(v3, v7); \
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); A512_32_MM(v4, v6); A512_32_MM(v5, v7); \
    SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); SPLIT512_EO(v4, v6); SPLIT512_EO(v5, v7); \
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); A512_32_MM(v4, v6); A512_32_MM(v5, v7); \
    v7 = _mm512_shuffle_epi32(v7, (_MM_PERM_ENUM)0x1B); A512_32_MM(v0, v7); v6 = _mm512_shuffle_epi32(v6, (_MM_PERM_ENUM)0x1B); A512_32_MM(v1, v6); \
    v3 = _mm512_shuffle_epi32(v3, (_MM_PERM_ENUM)0x1B); A512_32_MM(v4, v3); v2 = _mm512_shuffle_epi32(v2, (_MM_PERM_ENUM)0x1B); A512_32_MM(v5, v2); \
    A512_32_MM(v0, v1); A512_32_MM(v2, v3); A512_32_MM(v4, v5); A512_32_MM(v6, v7); \
    A512_32_MM(v0, v4); A512_32_MM(v1, v5); A512_32_MM(v2, v6); A512_32_MM(v3, v7); \
    SPLIT512_U64(v0, v1); SPLIT512_U64(v2, v3); SPLIT512_U64(v4, v5); SPLIT512_U64(v6, v7); \
    A512_32_MM(v0, v1); A512_32_MM(v2, v3); A512_32_MM(v4, v5); A512_32_MM(v6, v7); \
    SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); SPLIT512_EO(v4, v5); SPLIT512_EO(v6, v7); \
    A512_32_MM(v0, v1); A512_32_MM(v2, v3); A512_32_MM(v4, v5); A512_32_MM(v6, v7); \
    v7 = _mm512_permutexvar_epi32(tt_fp_7, v7); A512_32_MM(v0, v7); v5 = _mm512_permutexvar_epi32(tt_fp_7, v5); A512_32_MM(v2, v5); \
    v3 = _mm512_permutexvar_epi32(tt_fp_7, v3); A512_32_MM(v4, v3); v1 = _mm512_permutexvar_epi32(tt_fp_7, v1); A512_32_MM(v6, v1); \
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); A512_32_MM(v4, v6); A512_32_MM(v5, v7); \
    SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); SPLIT512_EO(v4, v6); SPLIT512_EO(v5, v7); \
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); A512_32_MM(v4, v6); A512_32_MM(v5, v7); \
    A512_32_MM(v0, v4); A512_32_MM(v1, v5); A512_32_MM(v2, v6); A512_32_MM(v3, v7); \
    SPLIT512_EO(v0, v4); SPLIT512_EO(v1, v5); SPLIT512_EO(v2, v6); SPLIT512_EO(v3, v7); \
    A512_32_MM(v0, v4); A512_32_MM(v1, v5); A512_32_MM(v2, v6); A512_32_MM(v3, v7); \
    SPLIT512_Q128(v0, v4); SPLIT512_Q128(v1, v5); SPLIT512_Q128(v2, v6); SPLIT512_Q128(v3, v7); \
    A512_32_MM(v0, v4); A512_32_MM(v1, v5); A512_32_MM(v2, v6); A512_32_MM(v3, v7); \
    v7 = _mm512_permutexvar_epi32(tt_fp_15, v7); A512_32_MM(v0, v7); v6 = _mm512_permutexvar_epi32(tt_fp_15, v6); A512_32_MM(v1, v6); \
    v5 = _mm512_permutexvar_epi32(tt_fp_15, v5); A512_32_MM(v2, v5); v4 = _mm512_permutexvar_epi32(tt_fp_15, v4); A512_32_MM(v3, v4); \
    A512_32_MM(v0, v1); A512_32_MM(v2, v3); A512_32_MM(v4, v5); A512_32_MM(v6, v7); \
    SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); SPLIT512_EO(v4, v5); SPLIT512_EO(v6, v7); \
    A512_32_MM(v0, v1); A512_32_MM(v2, v3); A512_32_MM(v4, v5); A512_32_MM(v6, v7); \
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); A512_32_MM(v4, v6); A512_32_MM(v5, v7); \
    SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); SPLIT512_EO(v4, v5); SPLIT512_EO(v6, v7); \
    A512_32_MM(v0, v1); A512_32_MM(v2, v3); A512_32_MM(v4, v5); A512_32_MM(v6, v7); \
    SPLIT512_H256(v0, v1); SPLIT512_H256(v2, v3); SPLIT512_H256(v4, v5); SPLIT512_H256(v6, v7); \
    A512_32_MM(v0, v1); A512_32_MM(v2, v3); A512_32_MM(v4, v5); A512_32_MM(v6, v7); \
    SPLIT512_Q128(v0, v2); SPLIT512_Q128(v1, v3); SPLIT512_Q128(v4, v6); SPLIT512_Q128(v5, v7); \
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); A512_32_MM(v4, v6); A512_32_MM(v5, v7); \
    SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); SPLIT512_EO(v4, v6); SPLIT512_EO(v5, v7); \
    SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); SPLIT512_EO(v4, v5); SPLIT512_EO(v6, v7); \
} while (0)

TTSORT_NOINLINE static void A532_FN(sort_128)(A512_32_TY *x, int down) {
    __m512i v0 = LOAD512(x + 0); __m512i v1 = LOAD512(x + 16); __m512i v2 = LOAD512(x + 32); __m512i v3 = LOAD512(x + 48);
    __m512i v4 = LOAD512(x + 64); __m512i v5 = LOAD512(x + 80); __m512i v6 = LOAD512(x + 96); __m512i v7 = LOAD512(x + 112);
    A532_SORT128_CORE(v0, v1, v2, v3, v4, v5, v6, v7);
    if (!down) {
        STORE512(x + 0, v0); STORE512(x + 16, v1);
        STORE512(x + 32, v2); STORE512(x + 48, v3);
        STORE512(x + 64, v4); STORE512(x + 80, v5);
        STORE512(x + 96, v6); STORE512(x + 112, v7);
    } else {
        STORE512(x + 0, tt512_rev16_i32(v7)); STORE512(x + 16, tt512_rev16_i32(v6));
        STORE512(x + 32, tt512_rev16_i32(v5)); STORE512(x + 48, tt512_rev16_i32(v4));
        STORE512(x + 64, tt512_rev16_i32(v3)); STORE512(x + 80, tt512_rev16_i32(v2));
        STORE512(x + 96, tt512_rev16_i32(v1)); STORE512(x + 112, tt512_rev16_i32(v0));
    }
}

TTSORT_NOINLINE static void A532_FN(sort_64to128)(A512_32_TY *x, long long n) {
    __m512i inf = _mm512_set1_epi32(A512_32_INF);
    __mmask16 m4 = tt512_mask16(n - 64), m5 = tt512_mask16(n - 80);
    __mmask16 m6 = tt512_mask16(n - 96), m7 = tt512_mask16(n - 112);
    __m512i v0=LOAD512(x), v1=LOAD512(x+16), v2=LOAD512(x+32), v3=LOAD512(x+48);
    __m512i v4=_mm512_mask_loadu_epi32(inf, m4, x+64), v5=_mm512_mask_loadu_epi32(inf, m5, TT512_MPTR(x, 80, m5));
    __m512i v6=_mm512_mask_loadu_epi32(inf, m6, TT512_MPTR(x, 96, m6)), v7=_mm512_mask_loadu_epi32(inf, m7, TT512_MPTR(x, 112, m7));
    A532_SORT128_CORE(v0, v1, v2, v3, v4, v5, v6, v7);
    STORE512(x, v0); STORE512(x+16, v1); STORE512(x+32, v2); STORE512(x+48, v3);
    _mm512_mask_storeu_epi32(x+64, m4, v4); _mm512_mask_storeu_epi32(TT512_MPTR(x, 80, m5), m5, v5);
    _mm512_mask_storeu_epi32(TT512_MPTR(x, 96, m6), m6, v6); _mm512_mask_storeu_epi32(TT512_MPTR(x, 112, m7), m7, v7);
}

TTSORT_NOINLINE static void A532_FN(sort_256)(A512_32_TY *x, int down) {
    const __m512i tt_fp_7 = _mm512_setr_epi32(7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8);
    const __m512i tt_fp_15 = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    __m512i v0 = LOAD512(x + 0); __m512i v1 = LOAD512(x + 16); __m512i v2 = LOAD512(x + 32); __m512i v3 = LOAD512(x + 48);
    __m512i v4 = LOAD512(x + 64); __m512i v5 = LOAD512(x + 80); __m512i v6 = LOAD512(x + 96); __m512i v7 = LOAD512(x + 112);
    __m512i v8 = LOAD512(x + 128); __m512i v9 = LOAD512(x + 144); __m512i v10 = LOAD512(x + 160); __m512i v11 = LOAD512(x + 176);
    __m512i v12 = LOAD512(x + 192); __m512i v13 = LOAD512(x + 208); __m512i v14 = LOAD512(x + 224); __m512i v15 = LOAD512(x + 240);
    A512_32_MM(v0, v13); A512_32_MM(v1, v12); A512_32_MM(v2, v15); A512_32_MM(v3, v14);
    A512_32_MM(v4, v8); A512_32_MM(v5, v6); A512_32_MM(v7, v11); A512_32_MM(v9, v10);
    A512_32_MM(v0, v5); A512_32_MM(v1, v7); A512_32_MM(v2, v9); A512_32_MM(v3, v4);
    A512_32_MM(v6, v13); A512_32_MM(v8, v14); A512_32_MM(v10, v15); A512_32_MM(v11, v12);
    A512_32_MM(v0, v1); A512_32_MM(v2, v3); A512_32_MM(v4, v5); A512_32_MM(v6, v8);
    A512_32_MM(v7, v9); A512_32_MM(v10, v11); A512_32_MM(v12, v13); A512_32_MM(v14, v15);
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); A512_32_MM(v4, v10); A512_32_MM(v5, v11);
    A512_32_MM(v6, v7); A512_32_MM(v8, v9); A512_32_MM(v12, v14); A512_32_MM(v13, v15);
    A512_32_MM(v1, v2); A512_32_MM(v3, v12); A512_32_MM(v4, v6); A512_32_MM(v5, v7);
    A512_32_MM(v8, v10); A512_32_MM(v9, v11); A512_32_MM(v13, v14); A512_32_MM(v1, v4);
    A512_32_MM(v2, v6); A512_32_MM(v5, v8); A512_32_MM(v7, v10); A512_32_MM(v9, v13);
    A512_32_MM(v11, v14); A512_32_MM(v2, v4); A512_32_MM(v3, v6); A512_32_MM(v9, v12);
    A512_32_MM(v11, v13); A512_32_MM(v3, v5); A512_32_MM(v6, v8); A512_32_MM(v7, v9);
    A512_32_MM(v10, v12); A512_32_MM(v3, v4); A512_32_MM(v5, v6); A512_32_MM(v7, v8);
    A512_32_MM(v9, v10); A512_32_MM(v11, v12); A512_32_MM(v6, v7); A512_32_MM(v8, v9);
    v15 = _mm512_shuffle_epi32(v15, (_MM_PERM_ENUM)0xB1); A512_32_MM(v0, v15); v13 = _mm512_shuffle_epi32(v13, (_MM_PERM_ENUM)0xB1); A512_32_MM(v2, v13);
    v11 = _mm512_shuffle_epi32(v11, (_MM_PERM_ENUM)0xB1); A512_32_MM(v4, v11); v9 = _mm512_shuffle_epi32(v9, (_MM_PERM_ENUM)0xB1); A512_32_MM(v6, v9);
    v7 = _mm512_shuffle_epi32(v7, (_MM_PERM_ENUM)0xB1); A512_32_MM(v8, v7); v5 = _mm512_shuffle_epi32(v5, (_MM_PERM_ENUM)0xB1); A512_32_MM(v10, v5);
    v3 = _mm512_shuffle_epi32(v3, (_MM_PERM_ENUM)0xB1); A512_32_MM(v12, v3); v1 = _mm512_shuffle_epi32(v1, (_MM_PERM_ENUM)0xB1); A512_32_MM(v14, v1);
    A512_32_MM(v0, v8); A512_32_MM(v1, v9); A512_32_MM(v2, v10); A512_32_MM(v3, v11);
    A512_32_MM(v4, v12); A512_32_MM(v5, v13); A512_32_MM(v6, v14); A512_32_MM(v7, v15);
    A512_32_MM(v0, v4); A512_32_MM(v1, v5); A512_32_MM(v2, v6); A512_32_MM(v3, v7);
    A512_32_MM(v8, v12); A512_32_MM(v9, v13); A512_32_MM(v10, v14); A512_32_MM(v11, v15);
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); A512_32_MM(v4, v6); A512_32_MM(v5, v7);
    A512_32_MM(v8, v10); A512_32_MM(v9, v11); A512_32_MM(v12, v14); A512_32_MM(v13, v15);
    SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); SPLIT512_EO(v4, v6); SPLIT512_EO(v5, v7);
    SPLIT512_EO(v8, v10); SPLIT512_EO(v9, v11); SPLIT512_EO(v12, v14); SPLIT512_EO(v13, v15);
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); A512_32_MM(v4, v6); A512_32_MM(v5, v7);
    A512_32_MM(v8, v10); A512_32_MM(v9, v11); A512_32_MM(v12, v14); A512_32_MM(v13, v15);
    v15 = _mm512_shuffle_epi32(v15, (_MM_PERM_ENUM)0x1B); A512_32_MM(v0, v15); v14 = _mm512_shuffle_epi32(v14, (_MM_PERM_ENUM)0x1B); A512_32_MM(v1, v14);
    v11 = _mm512_shuffle_epi32(v11, (_MM_PERM_ENUM)0x1B); A512_32_MM(v4, v11); v10 = _mm512_shuffle_epi32(v10, (_MM_PERM_ENUM)0x1B); A512_32_MM(v5, v10);
    v7 = _mm512_shuffle_epi32(v7, (_MM_PERM_ENUM)0x1B); A512_32_MM(v8, v7); v6 = _mm512_shuffle_epi32(v6, (_MM_PERM_ENUM)0x1B); A512_32_MM(v9, v6);
    v3 = _mm512_shuffle_epi32(v3, (_MM_PERM_ENUM)0x1B); A512_32_MM(v12, v3); v2 = _mm512_shuffle_epi32(v2, (_MM_PERM_ENUM)0x1B); A512_32_MM(v13, v2);
    A512_32_MM(v0, v1); A512_32_MM(v2, v3); A512_32_MM(v4, v5); A512_32_MM(v6, v7);
    A512_32_MM(v8, v9); A512_32_MM(v10, v11); A512_32_MM(v12, v13); A512_32_MM(v14, v15);
    A512_32_MM(v0, v8); A512_32_MM(v1, v9); A512_32_MM(v2, v10); A512_32_MM(v3, v11);
    A512_32_MM(v4, v12); A512_32_MM(v5, v13); A512_32_MM(v6, v14); A512_32_MM(v7, v15);
    A512_32_MM(v0, v4); A512_32_MM(v1, v5); A512_32_MM(v2, v6); A512_32_MM(v3, v7);
    A512_32_MM(v8, v12); A512_32_MM(v9, v13); A512_32_MM(v10, v14); A512_32_MM(v11, v15);
    SPLIT512_U64(v0, v4); SPLIT512_U64(v1, v5); SPLIT512_U64(v2, v6); SPLIT512_U64(v3, v7);
    SPLIT512_U64(v8, v12); SPLIT512_U64(v9, v13); SPLIT512_U64(v10, v14); SPLIT512_U64(v11, v15);
    A512_32_MM(v0, v4); A512_32_MM(v1, v5); A512_32_MM(v2, v6); A512_32_MM(v3, v7);
    A512_32_MM(v8, v12); A512_32_MM(v9, v13); A512_32_MM(v10, v14); A512_32_MM(v11, v15);
    SPLIT512_EO(v0, v4); SPLIT512_EO(v1, v5); SPLIT512_EO(v2, v6); SPLIT512_EO(v3, v7);
    SPLIT512_EO(v8, v12); SPLIT512_EO(v9, v13); SPLIT512_EO(v10, v14); SPLIT512_EO(v11, v15);
    A512_32_MM(v0, v4); A512_32_MM(v1, v5); A512_32_MM(v2, v6); A512_32_MM(v3, v7);
    A512_32_MM(v8, v12); A512_32_MM(v9, v13); A512_32_MM(v10, v14); A512_32_MM(v11, v15);
    v15 = _mm512_permutexvar_epi32(tt_fp_7, v15); A512_32_MM(v0, v15); v14 = _mm512_permutexvar_epi32(tt_fp_7, v14); A512_32_MM(v1, v14);
    v13 = _mm512_permutexvar_epi32(tt_fp_7, v13); A512_32_MM(v2, v13); v12 = _mm512_permutexvar_epi32(tt_fp_7, v12); A512_32_MM(v3, v12);
    v7 = _mm512_permutexvar_epi32(tt_fp_7, v7); A512_32_MM(v8, v7); v6 = _mm512_permutexvar_epi32(tt_fp_7, v6); A512_32_MM(v9, v6);
    v5 = _mm512_permutexvar_epi32(tt_fp_7, v5); A512_32_MM(v10, v5); v4 = _mm512_permutexvar_epi32(tt_fp_7, v4); A512_32_MM(v11, v4);
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); A512_32_MM(v4, v6); A512_32_MM(v5, v7);
    A512_32_MM(v8, v10); A512_32_MM(v9, v11); A512_32_MM(v12, v14); A512_32_MM(v13, v15);
    A512_32_MM(v0, v1); A512_32_MM(v2, v3); A512_32_MM(v4, v5); A512_32_MM(v6, v7);
    A512_32_MM(v8, v9); A512_32_MM(v10, v11); A512_32_MM(v12, v13); A512_32_MM(v14, v15);
    A512_32_MM(v0, v8); A512_32_MM(v1, v9); A512_32_MM(v2, v10); A512_32_MM(v3, v11);
    A512_32_MM(v4, v12); A512_32_MM(v5, v13); A512_32_MM(v6, v14); A512_32_MM(v7, v15);
    SPLIT512_EO(v0, v8); SPLIT512_EO(v1, v9); SPLIT512_EO(v2, v10); SPLIT512_EO(v3, v11);
    SPLIT512_EO(v4, v12); SPLIT512_EO(v5, v13); SPLIT512_EO(v6, v14); SPLIT512_EO(v7, v15);
    A512_32_MM(v0, v8); A512_32_MM(v1, v9); A512_32_MM(v2, v10); A512_32_MM(v3, v11);
    A512_32_MM(v4, v12); A512_32_MM(v5, v13); A512_32_MM(v6, v14); A512_32_MM(v7, v15);
    SPLIT512_EO(v0, v8); SPLIT512_EO(v1, v9); SPLIT512_EO(v2, v10); SPLIT512_EO(v3, v11);
    SPLIT512_EO(v4, v12); SPLIT512_EO(v5, v13); SPLIT512_EO(v6, v14); SPLIT512_EO(v7, v15);
    A512_32_MM(v0, v8); A512_32_MM(v1, v9); A512_32_MM(v2, v10); A512_32_MM(v3, v11);
    A512_32_MM(v4, v12); A512_32_MM(v5, v13); A512_32_MM(v6, v14); A512_32_MM(v7, v15);
    SPLIT512_Q128(v0, v8); SPLIT512_Q128(v1, v9); SPLIT512_Q128(v2, v10); SPLIT512_Q128(v3, v11);
    SPLIT512_Q128(v4, v12); SPLIT512_Q128(v5, v13); SPLIT512_Q128(v6, v14); SPLIT512_Q128(v7, v15);
    A512_32_MM(v0, v8); A512_32_MM(v1, v9); A512_32_MM(v2, v10); A512_32_MM(v3, v11);
    A512_32_MM(v4, v12); A512_32_MM(v5, v13); A512_32_MM(v6, v14); A512_32_MM(v7, v15);
    v15 = _mm512_permutexvar_epi32(tt_fp_15, v15); A512_32_MM(v0, v15); v14 = _mm512_permutexvar_epi32(tt_fp_15, v14); A512_32_MM(v1, v14);
    v13 = _mm512_permutexvar_epi32(tt_fp_15, v13); A512_32_MM(v2, v13); v12 = _mm512_permutexvar_epi32(tt_fp_15, v12); A512_32_MM(v3, v12);
    v11 = _mm512_permutexvar_epi32(tt_fp_15, v11); A512_32_MM(v4, v11); v10 = _mm512_permutexvar_epi32(tt_fp_15, v10); A512_32_MM(v5, v10);
    v9 = _mm512_permutexvar_epi32(tt_fp_15, v9); A512_32_MM(v6, v9); v8 = _mm512_permutexvar_epi32(tt_fp_15, v8); A512_32_MM(v7, v8);
    A512_32_MM(v0, v4); A512_32_MM(v1, v5); A512_32_MM(v2, v6); A512_32_MM(v3, v7);
    A512_32_MM(v8, v12); A512_32_MM(v9, v13); A512_32_MM(v10, v14); A512_32_MM(v11, v15);
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); A512_32_MM(v4, v6); A512_32_MM(v5, v7);
    A512_32_MM(v8, v10); A512_32_MM(v9, v11); A512_32_MM(v12, v14); A512_32_MM(v13, v15);
    A512_32_MM(v0, v1); A512_32_MM(v2, v3); A512_32_MM(v4, v5); A512_32_MM(v6, v7);
    A512_32_MM(v8, v9); A512_32_MM(v10, v11); A512_32_MM(v12, v13); A512_32_MM(v14, v15);
    SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); SPLIT512_EO(v4, v6); SPLIT512_EO(v5, v7);
    SPLIT512_EO(v8, v10); SPLIT512_EO(v9, v11); SPLIT512_EO(v12, v14); SPLIT512_EO(v13, v15);
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); A512_32_MM(v4, v6); A512_32_MM(v5, v7);
    A512_32_MM(v8, v10); A512_32_MM(v9, v11); A512_32_MM(v12, v14); A512_32_MM(v13, v15);
    SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); SPLIT512_EO(v4, v5); SPLIT512_EO(v6, v7);
    SPLIT512_EO(v8, v9); SPLIT512_EO(v10, v11); SPLIT512_EO(v12, v13); SPLIT512_EO(v14, v15);
    A512_32_MM(v0, v1); A512_32_MM(v2, v3); A512_32_MM(v4, v5); A512_32_MM(v6, v7);
    A512_32_MM(v8, v9); A512_32_MM(v10, v11); A512_32_MM(v12, v13); A512_32_MM(v14, v15);
    SPLIT512_H256(v0, v1); SPLIT512_H256(v2, v3); SPLIT512_H256(v4, v5); SPLIT512_H256(v6, v7);
    SPLIT512_H256(v8, v9); SPLIT512_H256(v10, v11); SPLIT512_H256(v12, v13); SPLIT512_H256(v14, v15);
    A512_32_MM(v0, v1); A512_32_MM(v2, v3); A512_32_MM(v4, v5); A512_32_MM(v6, v7);
    A512_32_MM(v8, v9); A512_32_MM(v10, v11); A512_32_MM(v12, v13); A512_32_MM(v14, v15);
    SPLIT512_Q128(v0, v2); SPLIT512_Q128(v1, v3); SPLIT512_Q128(v4, v6); SPLIT512_Q128(v5, v7);
    SPLIT512_Q128(v8, v10); SPLIT512_Q128(v9, v11); SPLIT512_Q128(v12, v14); SPLIT512_Q128(v13, v15);
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); A512_32_MM(v4, v6); A512_32_MM(v5, v7);
    A512_32_MM(v8, v10); A512_32_MM(v9, v11); A512_32_MM(v12, v14); A512_32_MM(v13, v15);
    SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); SPLIT512_EO(v4, v6); SPLIT512_EO(v5, v7);
    SPLIT512_EO(v8, v10); SPLIT512_EO(v9, v11); SPLIT512_EO(v12, v14); SPLIT512_EO(v13, v15);
    SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); SPLIT512_EO(v4, v5); SPLIT512_EO(v6, v7);
    SPLIT512_EO(v8, v9); SPLIT512_EO(v10, v11); SPLIT512_EO(v12, v13); SPLIT512_EO(v14, v15);
    if (!down) {
        STORE512(x + 0, v0); STORE512(x + 16, v1);
        STORE512(x + 32, v2); STORE512(x + 48, v3);
        STORE512(x + 64, v4); STORE512(x + 80, v5);
        STORE512(x + 96, v6); STORE512(x + 112, v7);
        STORE512(x + 128, v8); STORE512(x + 144, v9);
        STORE512(x + 160, v10); STORE512(x + 176, v11);
        STORE512(x + 192, v12); STORE512(x + 208, v13);
        STORE512(x + 224, v14); STORE512(x + 240, v15);
    } else {
        STORE512(x + 0, tt512_rev16_i32(v15)); STORE512(x + 16, tt512_rev16_i32(v14));
        STORE512(x + 32, tt512_rev16_i32(v13)); STORE512(x + 48, tt512_rev16_i32(v12));
        STORE512(x + 64, tt512_rev16_i32(v11)); STORE512(x + 80, tt512_rev16_i32(v10));
        STORE512(x + 96, tt512_rev16_i32(v9)); STORE512(x + 112, tt512_rev16_i32(v8));
        STORE512(x + 128, tt512_rev16_i32(v7)); STORE512(x + 144, tt512_rev16_i32(v6));
        STORE512(x + 160, tt512_rev16_i32(v5)); STORE512(x + 176, tt512_rev16_i32(v4));
        STORE512(x + 192, tt512_rev16_i32(v3)); STORE512(x + 208, tt512_rev16_i32(v2));
        STORE512(x + 224, tt512_rev16_i32(v1)); STORE512(x + 240, tt512_rev16_i32(v0));
    }
}

TTSORT_NOINLINE static void A532_FN(vtail_masked)(A512_32_TY *x, long long n) {
    __m512i inf = _mm512_set1_epi32(A512_32_INF);
    if (n <= 16) {
        __mmask16 m0 = tt512_mask16(n);
        __m512i v0 = _mm512_mask_loadu_epi32(inf, m0, x);
        _mm512_mask_storeu_epi32(x, m0, A532_FN(V_16_reg)(v0));
        return;
    }
    if (n <= 32) {
        __mmask16 m1 = tt512_mask16(n - 16);
        __m512i v0 = LOAD512(x), v1 = _mm512_mask_loadu_epi32(inf, m1, x + 16);
        A512_32_MM(v0, v1);
        STORE512(x, A532_FN(V_16_reg)(v0));
        _mm512_mask_storeu_epi32(x + 16, m1, A532_FN(V_16_reg)(v1));
        return;
    }
    if (n <= 64) {
        __mmask16 m2 = tt512_mask16(n - 32), m3 = tt512_mask16(n - 48);
        __m512i v0 = LOAD512(x), v1 = LOAD512(x + 16);
        __m512i v2 = _mm512_mask_loadu_epi32(inf, m2, x + 32);
        __m512i v3 = _mm512_mask_loadu_epi32(inf, m3, TT512_MPTR(x, 48, m3));
        A512_32_MM(v0, v2); A512_32_MM(v1, v3);
        A512_32_MM(v0, v1); A512_32_MM(v2, v3);
        STORE512(x, A532_FN(V_16_reg)(v0)); STORE512(x + 16, A532_FN(V_16_reg)(v1));
        _mm512_mask_storeu_epi32(x + 32, m2, A532_FN(V_16_reg)(v2));
        _mm512_mask_storeu_epi32(TT512_MPTR(x, 48, m3), m3, A532_FN(V_16_reg)(v3));
        return;
    }
    __mmask16 m4 = tt512_mask16(n - 64), m5 = tt512_mask16(n - 80);
    __mmask16 m6 = tt512_mask16(n - 96), m7 = tt512_mask16(n - 112);
    __m512i v0 = LOAD512(x),      v1 = LOAD512(x + 16);
    __m512i v2 = LOAD512(x + 32), v3 = LOAD512(x + 48);
    __m512i v4 = _mm512_mask_loadu_epi32(inf, m4, x + 64);
    __m512i v5 = _mm512_mask_loadu_epi32(inf, m5, TT512_MPTR(x, 80, m5));
    __m512i v6 = _mm512_mask_loadu_epi32(inf, m6, TT512_MPTR(x, 96, m6));
    __m512i v7 = _mm512_mask_loadu_epi32(inf, m7, TT512_MPTR(x, 112, m7));
    A532_VMERGE8_REG(v0, v1, v2, v3, v4, v5, v6, v7);
    STORE512(x,      A532_FN(V_16_reg)(v0)); STORE512(x + 16, A532_FN(V_16_reg)(v1));
    STORE512(x + 32, A532_FN(V_16_reg)(v2)); STORE512(x + 48, A532_FN(V_16_reg)(v3));
    _mm512_mask_storeu_epi32(x + 64,                 m4, A532_FN(V_16_reg)(v4));
    _mm512_mask_storeu_epi32(TT512_MPTR(x, 80, m5),  m5, A532_FN(V_16_reg)(v5));
    _mm512_mask_storeu_epi32(TT512_MPTR(x, 96, m6),  m6, A532_FN(V_16_reg)(v6));
    _mm512_mask_storeu_epi32(TT512_MPTR(x, 112, m7), m7, A532_FN(V_16_reg)(v7));
}

TTSORT_NOINLINE static void A532_FN(merge_128to256)(A512_32_TY *x, long long n) {
    A532_FN(sort_128)(x, 1);
    A532_FN(sort_64to128)(x + 128, n - 128);
    __m512i inf = _mm512_set1_epi32(A512_32_INF);
    long long d = n - 128;
    __mmask16 m4 = tt512_mask16(d - 64), m5 = tt512_mask16(d - 80);
    __mmask16 m6 = tt512_mask16(d - 96), m7 = tt512_mask16(d - 112);
    __m512i a0 = LOAD512(x + 0),   a1 = LOAD512(x + 16),  a2 = LOAD512(x + 32),  a3 = LOAD512(x + 48);
    __m512i a4 = LOAD512(x + 64),  a5 = LOAD512(x + 80),  a6 = LOAD512(x + 96),  a7 = LOAD512(x + 112);
    __m512i b0 = LOAD512(x + 128), b1 = LOAD512(x + 144), b2 = LOAD512(x + 160), b3 = LOAD512(x + 176);
    __m512i b4 = _mm512_mask_loadu_epi32(inf, m4, x + 192);
    __m512i b5 = _mm512_mask_loadu_epi32(inf, m5, TT512_MPTR(x, 208, m5));
    __m512i b6 = _mm512_mask_loadu_epi32(inf, m6, TT512_MPTR(x, 224, m6));
    __m512i b7 = _mm512_mask_loadu_epi32(inf, m7, TT512_MPTR(x, 240, m7));
    A512_32_MM(a0, b0); A512_32_MM(a1, b1); A512_32_MM(a2, b2); A512_32_MM(a3, b3);
    A512_32_MM(a4, b4); A512_32_MM(a5, b5); A512_32_MM(a6, b6); A512_32_MM(a7, b7);
    A532_VMERGE8_REG(a0, a1, a2, a3, a4, a5, a6, a7);
    STORE512(x + 0,  A532_FN(V_16_reg)(a0)); STORE512(x + 16,  A532_FN(V_16_reg)(a1));
    STORE512(x + 32, A532_FN(V_16_reg)(a2)); STORE512(x + 48,  A532_FN(V_16_reg)(a3));
    STORE512(x + 64, A532_FN(V_16_reg)(a4)); STORE512(x + 80,  A532_FN(V_16_reg)(a5));
    STORE512(x + 96, A532_FN(V_16_reg)(a6)); STORE512(x + 112, A532_FN(V_16_reg)(a7));
    A532_VMERGE8_REG(b0, b1, b2, b3, b4, b5, b6, b7);
    STORE512(x + 128, A532_FN(V_16_reg)(b0)); STORE512(x + 144, A532_FN(V_16_reg)(b1));
    STORE512(x + 160, A532_FN(V_16_reg)(b2)); STORE512(x + 176, A532_FN(V_16_reg)(b3));
    _mm512_mask_storeu_epi32(x + 192,                 m4, A532_FN(V_16_reg)(b4));
    _mm512_mask_storeu_epi32(TT512_MPTR(x, 208, m5),  m5, A532_FN(V_16_reg)(b5));
    _mm512_mask_storeu_epi32(TT512_MPTR(x, 224, m6),  m6, A532_FN(V_16_reg)(b6));
    _mm512_mask_storeu_epi32(TT512_MPTR(x, 240, m7),  m7, A532_FN(V_16_reg)(b7));
}

TTSORT_NOINLINE static void A532_FN(vmerge16_transpose_ip)(A512_32_TY *x, int down) {
    TT512_32_VMERGE16_TRANSPOSE_CORE(A512_32_MM, x);
    if (!down) {
        TT512_ST_IP_UP(x, 0, v0, v8);  TT512_ST_IP_UP(x, 1, v1, v9);
        TT512_ST_IP_UP(x, 2, v2, v10); TT512_ST_IP_UP(x, 3, v3, v11);
        TT512_ST_IP_UP(x, 4, v4, v12); TT512_ST_IP_UP(x, 5, v5, v13);
        TT512_ST_IP_UP(x, 6, v6, v14); TT512_ST_IP_UP(x, 7, v7, v15);
    } else {
        TT512_ST_IP_DN(x, 0, v0, v8);  TT512_ST_IP_DN(x, 1, v1, v9);
        TT512_ST_IP_DN(x, 2, v2, v10); TT512_ST_IP_DN(x, 3, v3, v11);
        TT512_ST_IP_DN(x, 4, v4, v12); TT512_ST_IP_DN(x, 5, v5, v13);
        TT512_ST_IP_DN(x, 6, v6, v14); TT512_ST_IP_DN(x, 7, v7, v15);
    }
}

TTSORT_NOINLINE static void A532_FN(vmerge16_transpose_out)(const A512_32_TY *src, A512_32_TY *out,
                                                            long long M_tot, long long rb, int down) {
    TT512_32_VMERGE16_TRANSPOSE_CORE(A512_32_MM, src);
    if (!down) {
        TT512_ST_OUT_UP(out, M_tot, rb, 0, v0, v8);  TT512_ST_OUT_UP(out, M_tot, rb, 1, v1, v9);
        TT512_ST_OUT_UP(out, M_tot, rb, 2, v2, v10); TT512_ST_OUT_UP(out, M_tot, rb, 3, v3, v11);
        TT512_ST_OUT_UP(out, M_tot, rb, 4, v4, v12); TT512_ST_OUT_UP(out, M_tot, rb, 5, v5, v13);
        TT512_ST_OUT_UP(out, M_tot, rb, 6, v6, v14); TT512_ST_OUT_UP(out, M_tot, rb, 7, v7, v15);
    } else {
        long long dr = M_tot - 16 - rb;
        TT512_ST_OUT_DN(out, M_tot, dr, 0, v0, v8);  TT512_ST_OUT_DN(out, M_tot, dr, 1, v1, v9);
        TT512_ST_OUT_DN(out, M_tot, dr, 2, v2, v10); TT512_ST_OUT_DN(out, M_tot, dr, 3, v3, v11);
        TT512_ST_OUT_DN(out, M_tot, dr, 4, v4, v12); TT512_ST_OUT_DN(out, M_tot, dr, 5, v5, v13);
        TT512_ST_OUT_DN(out, M_tot, dr, 6, v6, v14); TT512_ST_OUT_DN(out, M_tot, dr, 7, v7, v15);
    }
}

static void A532_FN(vmerge_transpose_out)(A512_32_TY *tmp, A512_32_TY *out, long long M,
                                          long long M_tot, long long rb, int down) {
    if (M == 16) { A532_FN(vmerge16_transpose_out)(tmp, out, M_tot, rb, down); return; }
    if (M == 32) {
        for (int i = 0; i < 256; i += 16) {
            __m512i a = LOAD512(tmp + i), b = LOAD512(tmp + 256 + i);
            A512_32_MM(a, b);
            STORE512(tmp + i, a); STORE512(tmp + 256 + i, b);
        }
        A532_FN(vmerge16_transpose_out)(tmp, out, M_tot, rb, down);
        A532_FN(vmerge16_transpose_out)(tmp + 256, out, M_tot, rb + 16, down);
        return;
    }
    if (M == 64) {
        for (int i = 0; i < 256; i += 16) {
            __m512i a0 = LOAD512(tmp + i),       a1 = LOAD512(tmp + 256 + i);
            __m512i a2 = LOAD512(tmp + 512 + i), a3 = LOAD512(tmp + 768 + i);
            A512_32_MM(a0, a2); A512_32_MM(a1, a3); A512_32_MM(a0, a1); A512_32_MM(a2, a3);
            STORE512(tmp + i, a0);       STORE512(tmp + 256 + i, a1);
            STORE512(tmp + 512 + i, a2); STORE512(tmp + 768 + i, a3);
        }
        for (int i = 0; i < 4; i++)
            A532_FN(vmerge16_transpose_out)(tmp + 256 * i, out, M_tot, rb + 16 * i, down);
        return;
    }
    if (M == 256) {
        for (int i = 0; i < 256; i += 16) {
            __m512i v0 = LOAD512(tmp + i),          v1 = LOAD512(tmp + 256 + i);
            __m512i v2 = LOAD512(tmp + 512 + i),    v3 = LOAD512(tmp + 768 + i);
            __m512i v4 = LOAD512(tmp + 1024 + i),   v5 = LOAD512(tmp + 1280 + i);
            __m512i v6 = LOAD512(tmp + 1536 + i),   v7 = LOAD512(tmp + 1792 + i);
            __m512i v8 = LOAD512(tmp + 2048 + i),   v9 = LOAD512(tmp + 2304 + i);
            __m512i v10 = LOAD512(tmp + 2560 + i),  v11 = LOAD512(tmp + 2816 + i);
            __m512i v12 = LOAD512(tmp + 3072 + i),  v13 = LOAD512(tmp + 3328 + i);
            __m512i v14 = LOAD512(tmp + 3584 + i),  v15 = LOAD512(tmp + 3840 + i);
            A512_32_MM(v0, v8);  A512_32_MM(v1, v9);  A512_32_MM(v2, v10); A512_32_MM(v3, v11);
            A512_32_MM(v4, v12); A512_32_MM(v5, v13); A512_32_MM(v6, v14); A512_32_MM(v7, v15);
            A512_32_MM(v0, v4);  A512_32_MM(v1, v5);  A512_32_MM(v2, v6);  A512_32_MM(v3, v7);
            A512_32_MM(v8, v12); A512_32_MM(v9, v13); A512_32_MM(v10, v14); A512_32_MM(v11, v15);
            A512_32_MM(v0, v2);  A512_32_MM(v1, v3);  A512_32_MM(v4, v6);  A512_32_MM(v5, v7);
            A512_32_MM(v8, v10); A512_32_MM(v9, v11); A512_32_MM(v12, v14); A512_32_MM(v13, v15);
            A512_32_MM(v0, v1);  A512_32_MM(v2, v3);  A512_32_MM(v4, v5);  A512_32_MM(v6, v7);
            A512_32_MM(v8, v9);  A512_32_MM(v10, v11); A512_32_MM(v12, v13); A512_32_MM(v14, v15);
            STORE512(tmp + i, v0);          STORE512(tmp + 256 + i, v1);
            STORE512(tmp + 512 + i, v2);    STORE512(tmp + 768 + i, v3);
            STORE512(tmp + 1024 + i, v4);   STORE512(tmp + 1280 + i, v5);
            STORE512(tmp + 1536 + i, v6);   STORE512(tmp + 1792 + i, v7);
            STORE512(tmp + 2048 + i, v8);   STORE512(tmp + 2304 + i, v9);
            STORE512(tmp + 2560 + i, v10);  STORE512(tmp + 2816 + i, v11);
            STORE512(tmp + 3072 + i, v12);  STORE512(tmp + 3328 + i, v13);
            STORE512(tmp + 3584 + i, v14);  STORE512(tmp + 3840 + i, v15);
        }
        for (int i = 0; i < 16; i++)
            A532_FN(vmerge16_transpose_out)(tmp + 256 * i, out, M_tot, rb + 16 * i, down);
        return;
    }
    if (M >= 1024) {
        long long Q = M >> 2, q = Q * 16;
        for (long long i = 0; i < q; i += 16) {
            __m512i a0 = LOAD512(tmp + i),         a1 = LOAD512(tmp + q + i);
            __m512i a2 = LOAD512(tmp + 2 * q + i), a3 = LOAD512(tmp + 3 * q + i);
            A512_32_MM(a0, a2); A512_32_MM(a1, a3); A512_32_MM(a0, a1); A512_32_MM(a2, a3);
            STORE512(tmp + i, a0);         STORE512(tmp + q + i, a1);
            STORE512(tmp + 2 * q + i, a2); STORE512(tmp + 3 * q + i, a3);
        }
        for (int i = 0; i < 4; i++)
            A532_FN(vmerge_transpose_out)(tmp + q * i, out, Q, M_tot, rb + Q * i, down);
        return;
    }
    long long P = M >> 3, p = P * 16;
    for (long long i = 0; i < p; i += 16) {
        __m512i x0 = LOAD512(tmp + i),         x1 = LOAD512(tmp + p + i);
        __m512i x2 = LOAD512(tmp + 2 * p + i), x3 = LOAD512(tmp + 3 * p + i);
        __m512i x4 = LOAD512(tmp + 4 * p + i), x5 = LOAD512(tmp + 5 * p + i);
        __m512i x6 = LOAD512(tmp + 6 * p + i), x7 = LOAD512(tmp + 7 * p + i);
        A532_VMERGE8_REG(x0, x1, x2, x3, x4, x5, x6, x7);
        STORE512(tmp + i, x0);         STORE512(tmp + p + i, x1);
        STORE512(tmp + 2 * p + i, x2); STORE512(tmp + 3 * p + i, x3);
        STORE512(tmp + 4 * p + i, x4); STORE512(tmp + 5 * p + i, x5);
        STORE512(tmp + 6 * p + i, x6); STORE512(tmp + 7 * p + i, x7);
    }
    for (int i = 0; i < 8; i++)
        A532_FN(vmerge_transpose_out)(tmp + p * i, out, P, M_tot, rb + P * i, down);
}

static void A532_FN(vmerge_transpose_ip)(A512_32_TY *x, long long M, int down) {
    if (M == 16) { A532_FN(vmerge16_transpose_ip)(x, down); return; }
    if (M == 32) {
        for (int i = 0; i < 256; i += 16) {
            __m512i a = LOAD512(x + i), b = LOAD512(x + 256 + i);
            A512_32_MM(a, b);
            STORE512(x + i, a); STORE512(x + 256 + i, b);
        }
        A532_FN(vmerge16_transpose_ip)(x, down);
        A532_FN(vmerge16_transpose_ip)(x + 256, down);
        return;
    }
    if (M == 64) {
        for (int i = 0; i < 256; i += 16) {
            __m512i a0 = LOAD512(x + i),       a1 = LOAD512(x + 256 + i);
            __m512i a2 = LOAD512(x + 512 + i), a3 = LOAD512(x + 768 + i);
            A512_32_MM(a0, a2); A512_32_MM(a1, a3); A512_32_MM(a0, a1); A512_32_MM(a2, a3);
            STORE512(x + i, a0);       STORE512(x + 256 + i, a1);
            STORE512(x + 512 + i, a2); STORE512(x + 768 + i, a3);
        }
        for (int i = 0; i < 4; i++) A532_FN(vmerge16_transpose_ip)(x + 256 * i, down);
        return;
    }
    if (M == 256) {
        for (int i = 0; i < 256; i += 16) {
            __m512i v0 = LOAD512(x + i),          v1 = LOAD512(x + 256 + i);
            __m512i v2 = LOAD512(x + 512 + i),    v3 = LOAD512(x + 768 + i);
            __m512i v4 = LOAD512(x + 1024 + i),   v5 = LOAD512(x + 1280 + i);
            __m512i v6 = LOAD512(x + 1536 + i),   v7 = LOAD512(x + 1792 + i);
            __m512i v8 = LOAD512(x + 2048 + i),   v9 = LOAD512(x + 2304 + i);
            __m512i v10 = LOAD512(x + 2560 + i),  v11 = LOAD512(x + 2816 + i);
            __m512i v12 = LOAD512(x + 3072 + i),  v13 = LOAD512(x + 3328 + i);
            __m512i v14 = LOAD512(x + 3584 + i),  v15 = LOAD512(x + 3840 + i);
            A512_32_MM(v0, v8);  A512_32_MM(v1, v9);  A512_32_MM(v2, v10); A512_32_MM(v3, v11);
            A512_32_MM(v4, v12); A512_32_MM(v5, v13); A512_32_MM(v6, v14); A512_32_MM(v7, v15);
            A512_32_MM(v0, v4);  A512_32_MM(v1, v5);  A512_32_MM(v2, v6);  A512_32_MM(v3, v7);
            A512_32_MM(v8, v12); A512_32_MM(v9, v13); A512_32_MM(v10, v14); A512_32_MM(v11, v15);
            A512_32_MM(v0, v2);  A512_32_MM(v1, v3);  A512_32_MM(v4, v6);  A512_32_MM(v5, v7);
            A512_32_MM(v8, v10); A512_32_MM(v9, v11); A512_32_MM(v12, v14); A512_32_MM(v13, v15);
            A512_32_MM(v0, v1);  A512_32_MM(v2, v3);  A512_32_MM(v4, v5);  A512_32_MM(v6, v7);
            A512_32_MM(v8, v9);  A512_32_MM(v10, v11); A512_32_MM(v12, v13); A512_32_MM(v14, v15);
            STORE512(x + i, v0);          STORE512(x + 256 + i, v1);
            STORE512(x + 512 + i, v2);    STORE512(x + 768 + i, v3);
            STORE512(x + 1024 + i, v4);   STORE512(x + 1280 + i, v5);
            STORE512(x + 1536 + i, v6);   STORE512(x + 1792 + i, v7);
            STORE512(x + 2048 + i, v8);   STORE512(x + 2304 + i, v9);
            STORE512(x + 2560 + i, v10);  STORE512(x + 2816 + i, v11);
            STORE512(x + 3072 + i, v12);  STORE512(x + 3328 + i, v13);
            STORE512(x + 3584 + i, v14);  STORE512(x + 3840 + i, v15);
        }
        for (int i = 0; i < 16; i++) A532_FN(vmerge16_transpose_ip)(x + 256 * i, down);
        return;
    }
    if (M >= 1024) {
        long long Q = M >> 2, q = Q * 16;
        for (long long i = 0; i < q; i += 16) {
            __m512i a0 = LOAD512(x + i),         a1 = LOAD512(x + q + i);
            __m512i a2 = LOAD512(x + 2 * q + i), a3 = LOAD512(x + 3 * q + i);
            A512_32_MM(a0, a2); A512_32_MM(a1, a3); A512_32_MM(a0, a1); A512_32_MM(a2, a3);
            STORE512(x + i, a0);         STORE512(x + q + i, a1);
            STORE512(x + 2 * q + i, a2); STORE512(x + 3 * q + i, a3);
        }
        for (int i = 0; i < 4; i++) A532_FN(vmerge_transpose_ip)(x + q * i, Q, down);
        return;
    }
    long long P = M >> 3, p = P * 16;
    for (long long i = 0; i < p; i += 16) {
        __m512i x0 = LOAD512(x + i),         x1 = LOAD512(x + p + i);
        __m512i x2 = LOAD512(x + 2 * p + i), x3 = LOAD512(x + 3 * p + i);
        __m512i x4 = LOAD512(x + 4 * p + i), x5 = LOAD512(x + 5 * p + i);
        __m512i x6 = LOAD512(x + 6 * p + i), x7 = LOAD512(x + 7 * p + i);
        A532_VMERGE8_REG(x0, x1, x2, x3, x4, x5, x6, x7);
        STORE512(x + i, x0);         STORE512(x + p + i, x1);
        STORE512(x + 2 * p + i, x2); STORE512(x + 3 * p + i, x3);
        STORE512(x + 4 * p + i, x4); STORE512(x + 5 * p + i, x5);
        STORE512(x + 6 * p + i, x6); STORE512(x + 7 * p + i, x7);
    }
    for (int i = 0; i < 8; i++) A532_FN(vmerge_transpose_ip)(x + p * i, P, down);
}

TTSORT_NOINLINE static void A532_FN(r_1st2)(A512_32_TY *src, A512_32_TY *dst, long long M, int round) {
    const __m512i tt_p4 = _mm512_setr_epi32(7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8);
    const __m512i tt_p8 = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    long long H = M >> 1, h = H * 16;
    for (long long i = 0; i < (H >> 1); i++) {
        long long o1 = i * 16, o2 = (H - 1 - i) * 16;
        __m512i a0 = LOAD512(src + o1), b1 = LOAD512(src + h + o2);
        __m512i b0 = LOAD512(src + o2), a1 = LOAD512(src + h + o1);
        int r = round; TT512_HIDE(r);
        if (r == 1)      { A532_FN(lane_r1)(&a0, &b1); A532_FN(lane_r1)(&b0, &a1); }
        else if (r == 2) { A532_FN(lane_r2)(&a0, &b1); A532_FN(lane_r2)(&b0, &a1); }
        else if (r == 4) { A532_FN(lane_perm)(&a0, &b1, tt_p4, 0xF0F0u, 2); A532_FN(lane_perm)(&b0, &a1, tt_p4, 0xF0F0u, 2); }
        else             { A532_FN(lane_perm)(&a0, &b1, tt_p8, 0xFF00u, 3); A532_FN(lane_perm)(&b0, &a1, tt_p8, 0xFF00u, 3); }
        A512_32_MM(a0, a1); A512_32_MM(b0, b1);
        STORE512(dst + o1, a0); STORE512(dst + h + o1, a1);
        STORE512(dst + o2, b0); STORE512(dst + h + o2, b1);
    }
}

TTSORT_NOINLINE static void A532_FN(r_2st4)(A512_32_TY *src, A512_32_TY *dst, long long M, int round) {
    const __m512i tt_p4 = _mm512_setr_epi32(7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8);
    const __m512i tt_p8 = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    long long Q = M >> 2, q = Q * 16;
    for (long long i = 0; i < (Q >> 1); i++) {
        long long o1 = i * 16, o2 = (Q - 1 - i) * 16;
        __m512i a0 = LOAD512(src + 0*q + o1), b3 = LOAD512(src + 3*q + o2);
        __m512i a1 = LOAD512(src + 1*q + o1), b2 = LOAD512(src + 2*q + o2);
        __m512i b0 = LOAD512(src + 0*q + o2), a3 = LOAD512(src + 3*q + o1);
        __m512i b1 = LOAD512(src + 1*q + o2), a2 = LOAD512(src + 2*q + o1);
        int r = round; TT512_HIDE(r);
        if (r == 1)      { A532_FN(lane_r1)(&a0,&b3); A532_FN(lane_r1)(&a1,&b2); A532_FN(lane_r1)(&b0,&a3); A532_FN(lane_r1)(&b1,&a2); }
        else if (r == 2) { A532_FN(lane_r2)(&a0,&b3); A532_FN(lane_r2)(&a1,&b2); A532_FN(lane_r2)(&b0,&a3); A532_FN(lane_r2)(&b1,&a2); }
        else if (r == 4) { A532_FN(lane_perm)(&a0,&b3,tt_p4,0xF0F0u,2); A532_FN(lane_perm)(&a1,&b2,tt_p4,0xF0F0u,2);
                           A532_FN(lane_perm)(&b0,&a3,tt_p4,0xF0F0u,2); A532_FN(lane_perm)(&b1,&a2,tt_p4,0xF0F0u,2); }
        else             { A532_FN(lane_perm)(&a0,&b3,tt_p8,0xFF00u,3); A532_FN(lane_perm)(&a1,&b2,tt_p8,0xFF00u,3);
                           A532_FN(lane_perm)(&b0,&a3,tt_p8,0xFF00u,3); A532_FN(lane_perm)(&b1,&a2,tt_p8,0xFF00u,3); }
        A512_32_MM(a0, a2); A512_32_MM(a1, a3); A512_32_MM(a0, a1); A512_32_MM(a2, a3);
        STORE512(dst + 0*q + o1, a0); STORE512(dst + 1*q + o1, a1);
        STORE512(dst + 2*q + o1, a2); STORE512(dst + 3*q + o1, a3);
        A512_32_MM(b0, b2); A512_32_MM(b1, b3); A512_32_MM(b0, b1); A512_32_MM(b2, b3);
        STORE512(dst + 0*q + o2, b0); STORE512(dst + 1*q + o2, b1);
        STORE512(dst + 2*q + o2, b2); STORE512(dst + 3*q + o2, b3);
    }
}

TTSORT_NOINLINE static void A532_FN(r_3st8)(A512_32_TY *src, A512_32_TY *dst, long long M, int round) {
    const __m512i tt_p4 = _mm512_setr_epi32(7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8);
    const __m512i tt_p8 = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    long long P = M >> 3, p = P * 16;
    for (long long i = 0; i < (P >> 1); i++) {
        long long o1 = i * 16, o2 = (P - 1 - i) * 16;
        __m512i a0 = LOAD512(src + 0*p + o1), b7 = LOAD512(src + 7*p + o2);
        __m512i a1 = LOAD512(src + 1*p + o1), b6 = LOAD512(src + 6*p + o2);
        __m512i a2 = LOAD512(src + 2*p + o1), b5 = LOAD512(src + 5*p + o2);
        __m512i a3 = LOAD512(src + 3*p + o1), b4 = LOAD512(src + 4*p + o2);
        __m512i b0 = LOAD512(src + 0*p + o2), a7 = LOAD512(src + 7*p + o1);
        __m512i b1 = LOAD512(src + 1*p + o2), a6 = LOAD512(src + 6*p + o1);
        __m512i b2 = LOAD512(src + 2*p + o2), a5 = LOAD512(src + 5*p + o1);
        __m512i b3 = LOAD512(src + 3*p + o2), a4 = LOAD512(src + 4*p + o1);
        int r = round; TT512_HIDE(r);
        if (r == 1)      { A532_FN(lane_r1)(&a0,&b7); A532_FN(lane_r1)(&a1,&b6); A532_FN(lane_r1)(&a2,&b5); A532_FN(lane_r1)(&a3,&b4);
                           A532_FN(lane_r1)(&b0,&a7); A532_FN(lane_r1)(&b1,&a6); A532_FN(lane_r1)(&b2,&a5); A532_FN(lane_r1)(&b3,&a4); }
        else if (r == 2) { A532_FN(lane_r2)(&a0,&b7); A532_FN(lane_r2)(&a1,&b6); A532_FN(lane_r2)(&a2,&b5); A532_FN(lane_r2)(&a3,&b4);
                           A532_FN(lane_r2)(&b0,&a7); A532_FN(lane_r2)(&b1,&a6); A532_FN(lane_r2)(&b2,&a5); A532_FN(lane_r2)(&b3,&a4); }
        else if (r == 4) { A532_FN(lane_perm)(&a0,&b7,tt_p4,0xF0F0u,2); A532_FN(lane_perm)(&a1,&b6,tt_p4,0xF0F0u,2);
                           A532_FN(lane_perm)(&a2,&b5,tt_p4,0xF0F0u,2); A532_FN(lane_perm)(&a3,&b4,tt_p4,0xF0F0u,2);
                           A532_FN(lane_perm)(&b0,&a7,tt_p4,0xF0F0u,2); A532_FN(lane_perm)(&b1,&a6,tt_p4,0xF0F0u,2);
                           A532_FN(lane_perm)(&b2,&a5,tt_p4,0xF0F0u,2); A532_FN(lane_perm)(&b3,&a4,tt_p4,0xF0F0u,2); }
        else             { A532_FN(lane_perm)(&a0,&b7,tt_p8,0xFF00u,3); A532_FN(lane_perm)(&a1,&b6,tt_p8,0xFF00u,3);
                           A532_FN(lane_perm)(&a2,&b5,tt_p8,0xFF00u,3); A532_FN(lane_perm)(&a3,&b4,tt_p8,0xFF00u,3);
                           A532_FN(lane_perm)(&b0,&a7,tt_p8,0xFF00u,3); A532_FN(lane_perm)(&b1,&a6,tt_p8,0xFF00u,3);
                           A532_FN(lane_perm)(&b2,&a5,tt_p8,0xFF00u,3); A532_FN(lane_perm)(&b3,&a4,tt_p8,0xFF00u,3); }
        A532_VMERGE8_REG(a0, a1, a2, a3, a4, a5, a6, a7);
        STORE512(dst + 0*p + o1, a0); STORE512(dst + 1*p + o1, a1);
        STORE512(dst + 2*p + o1, a2); STORE512(dst + 3*p + o1, a3);
        STORE512(dst + 4*p + o1, a4); STORE512(dst + 5*p + o1, a5);
        STORE512(dst + 6*p + o1, a6); STORE512(dst + 7*p + o1, a7);
        A532_VMERGE8_REG(b0, b1, b2, b3, b4, b5, b6, b7);
        STORE512(dst + 0*p + o2, b0); STORE512(dst + 1*p + o2, b1);
        STORE512(dst + 2*p + o2, b2); STORE512(dst + 3*p + o2, b3);
        STORE512(dst + 4*p + o2, b4); STORE512(dst + 5*p + o2, b5);
        STORE512(dst + 6*p + o2, b6); STORE512(dst + 7*p + o2, b7);
    }
}

TTSORT_NOINLINE static void A532_FN(vpm_finish)(A512_32_TY *x, A512_32_TY *tmp, long long M, int down) {
    A512_32_TY *dst = tmp ? tmp : x;
    A532_FN(vpm_vsort)(x, M);
    if (M == 32 || M == 512) {
        long long H = M >> 1, h = H * 16;
        A532_FN(r_1st2)(x, x, M, 1); A532_FN(vmerge_up)(x, H); A532_FN(vmerge_up)(x + h, H);
        A532_FN(r_1st2)(x, x, M, 2); A532_FN(vmerge_up)(x, H); A532_FN(vmerge_up)(x + h, H);
        A532_FN(r_1st2)(x, x, M, 4); A532_FN(vmerge_up)(x, H); A532_FN(vmerge_up)(x + h, H);
        A532_FN(r_1st2)(x, dst, M, 8);
        if (tmp) {
            A532_FN(vmerge_transpose_out)(tmp, x, H, M, 0, down);
            A532_FN(vmerge_transpose_out)(tmp + h, x, H, M, H, down);
        } else {
            A532_FN(vmerge_transpose_ip)(x, H, down);
            A532_FN(vmerge_transpose_ip)(x + h, H, down);
        }
    } else if (M == 128 || M == 2048) {
        long long P = M >> 3, p = P * 16;
        A532_FN(r_3st8)(x, x, M, 1); for (int i = 0; i < 8; i++) A532_FN(vmerge_up)(x + p * i, P);
        A532_FN(r_3st8)(x, x, M, 2); for (int i = 0; i < 8; i++) A532_FN(vmerge_up)(x + p * i, P);
        A532_FN(r_3st8)(x, x, M, 4); for (int i = 0; i < 8; i++) A532_FN(vmerge_up)(x + p * i, P);
        A532_FN(r_3st8)(x, dst, M, 8);
        if (tmp) { for (int i = 0; i < 8; i++) A532_FN(vmerge_transpose_out)(tmp + p * i, x, P, M, P * i, down); }
        else     { for (int i = 0; i < 8; i++) A532_FN(vmerge_transpose_ip)(x + p * i, P, down); }
    } else {
        long long Q = M >> 2, q = Q * 16;
        A532_FN(r_2st4)(x, x, M, 1); for (int i = 0; i < 4; i++) A532_FN(vmerge_up)(x + q * i, Q);
        A532_FN(r_2st4)(x, x, M, 2); for (int i = 0; i < 4; i++) A532_FN(vmerge_up)(x + q * i, Q);
        A532_FN(r_2st4)(x, x, M, 4); for (int i = 0; i < 4; i++) A532_FN(vmerge_up)(x + q * i, Q);
        A532_FN(r_2st4)(x, dst, M, 8);
        if (tmp) { for (int i = 0; i < 4; i++) A532_FN(vmerge_transpose_out)(tmp + q * i, x, Q, M, Q * i, down); }
        else     { for (int i = 0; i < 4; i++) A532_FN(vmerge_transpose_ip)(x + q * i, Q, down); }
    }
    if (!tmp) tt512_permute_64B_inplace((unsigned char *)x, M, 4, down);
}

#define A532_R_ST3_LOOP(OP) do { \
    for (long long i = 0; i < (R >> 1); i++) { \
        long long o1 = i * 16, o2 = (R - 1 - i) * 16; \
        __m512i a0 = LOAD512(src + 0*r + o1), b2 = LOAD512(src + 2*r + o2); \
        __m512i a1 = LOAD512(src + 1*r + o1), b1 = LOAD512(src + 1*r + o2); \
        __m512i b0 = LOAD512(src + 0*r + o2), a2 = LOAD512(src + 2*r + o1); \
        OP(a0, b2); OP(a1, b1); OP(b0, a2); \
        A512_32_MM(a0, a2); A512_32_MM(a0, a1); A512_32_MM(a1, a2); \
        STORE512(dst + 0*r + o1, a0); STORE512(dst + 1*r + o1, a1); STORE512(dst + 2*r + o1, a2); \
        A512_32_MM(b0, b2); A512_32_MM(b0, b1); A512_32_MM(b1, b2); \
        STORE512(dst + 0*r + o2, b0); STORE512(dst + 1*r + o2, b1); STORE512(dst + 2*r + o2, b2); \
    } \
} while (0)

#define A532_R_ST6_LOOP(OP) do { \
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
        A512_32_MM(a0, a3); A512_32_MM(a1, a4); A512_32_MM(a2, a5); \
        A512_32_MM(a0, a2); A512_32_MM(a0, a1); A512_32_MM(a1, a2); \
        A512_32_MM(a3, a5); A512_32_MM(a3, a4); A512_32_MM(a4, a5); \
        uint8_t *d1h = d1 + b3; \
        STORE512(d1, a0); STORE512(d1 + b, a1); STORE512(d1 + b2, a2); \
        STORE512(d1h, a3); STORE512(d1h + b, a4); STORE512(d1h + b2, a5); \
        A512_32_MM(b0, b3v); A512_32_MM(b1, b4); A512_32_MM(b2v, b5); \
        A512_32_MM(b0, b2v); A512_32_MM(b0, b1); A512_32_MM(b1, b2v); \
        A512_32_MM(b3v, b5); A512_32_MM(b3v, b4); A512_32_MM(b4, b5); \
        uint8_t *d2h = d2 + b3; \
        STORE512(d2, b0); STORE512(d2 + b, b1); STORE512(d2 + b2, b2v); \
        STORE512(d2h, b3v); STORE512(d2h + b, b4); STORE512(d2h + b2, b5); \
    } \
} while (0)

#if TTSORT_MAX_STACK_BYTES >= 32768 || !defined(TTSORT_NO_MALLOC)
TTSORT_NOINLINE static void A532_FN(r_st3)(A512_32_TY *src, A512_32_TY *dst, long long R, int round) {
    const __m512i tt_p4 = _mm512_setr_epi32(7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8);
    const __m512i tt_p8 = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    long long r = R * 16;
    #define A532_OP1(x, y) A532_FN(lane_r1)(&(x), &(y))
    #define A532_OP2(x, y) A532_FN(lane_r2)(&(x), &(y))
    #define A532_OP4(x, y) A532_FN(lane_perm)(&(x), &(y), tt_p4, 0xF0F0u, 2)
    #define A532_OP8(x, y) A532_FN(lane_perm)(&(x), &(y), tt_p8, 0xFF00u, 3)
    if (round == 1)      A532_R_ST3_LOOP(A532_OP1);
    else if (round == 2) A532_R_ST3_LOOP(A532_OP2);
    else if (round == 4) A532_R_ST3_LOOP(A532_OP4);
    else                 A532_R_ST3_LOOP(A532_OP8);
    #undef A532_OP1
    #undef A532_OP2
    #undef A532_OP4
    #undef A532_OP8
}

TTSORT_NOINLINE static void A532_FN(r_st6)(A512_32_TY *src, A512_32_TY *dst, long long R, int round) {
    const __m512i tt_p4 = _mm512_setr_epi32(7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8);
    const __m512i tt_p8 = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    size_t b = (size_t)R * 64u, b2 = b * 2u, b3 = b * 3u;
    uint8_t *s1 = (uint8_t *)src, *s2 = (uint8_t *)src + (size_t)(R - 1) * 64u;
    uint8_t *d1 = (uint8_t *)dst, *d2 = (uint8_t *)dst + (size_t)(R - 1) * 64u;
    #define A532_OP1(x, y) A532_FN(lane_r1)(&(x), &(y))
    #define A532_OP2(x, y) A532_FN(lane_r2)(&(x), &(y))
    #define A532_OP4(x, y) A532_FN(lane_perm)(&(x), &(y), tt_p4, 0xF0F0u, 2)
    #define A532_OP8(x, y) A532_FN(lane_perm)(&(x), &(y), tt_p8, 0xFF00u, 3)
    if (round == 1)      A532_R_ST6_LOOP(A532_OP1);
    else if (round == 2) A532_R_ST6_LOOP(A532_OP2);
    else if (round == 4) A532_R_ST6_LOOP(A532_OP4);
    else                 A532_R_ST6_LOOP(A532_OP8);
    #undef A532_OP1
    #undef A532_OP2
    #undef A532_OP4
    #undef A532_OP8
}

TTSORT_NOINLINE static void A532_FN(vpm_finish_3x)(A512_32_TY *x, A512_32_TY *tmp, long long M, int down) {
    A532_FN(vpm_vsort)(x, M);
    int ctz = ttsort_ctz64((uint64_t)M);
    int mod3 = ctz - 3 * ((ctz * 43) >> 7);
    if (mod3 == 2 && ctz >= 5) {
        long long R = 1LL << (ctz - 1), r = R * 16;
        A532_FN(r_st6)(x, x, R, 1); for (int i = 0; i < 6; i++) A532_FN(vmerge_up)(x + i * r, R);
        A532_FN(r_st6)(x, x, R, 2); for (int i = 0; i < 6; i++) A532_FN(vmerge_up)(x + i * r, R);
        A532_FN(r_st6)(x, x, R, 4); for (int i = 0; i < 6; i++) A532_FN(vmerge_up)(x + i * r, R);
        A532_FN(r_st6)(x, tmp, R, 8);
        for (int i = 0; i < 6; i++) A532_FN(vmerge_transpose_out)(tmp + i * r, x, R, M, i * R, down);
        return;
    }
    long long R = 1LL << ctz, r = R * 16;
    A532_FN(r_st3)(x, x, R, 1); for (int i = 0; i < 3; i++) A532_FN(vmerge_up)(x + i * r, R);
    A532_FN(r_st3)(x, x, R, 2); for (int i = 0; i < 3; i++) A532_FN(vmerge_up)(x + i * r, R);
    A532_FN(r_st3)(x, x, R, 4); for (int i = 0; i < 3; i++) A532_FN(vmerge_up)(x + i * r, R);
    A532_FN(r_st3)(x, tmp, R, 8);
    for (int i = 0; i < 3; i++) A532_FN(vmerge_transpose_out)(tmp + i * r, x, R, M, i * R, down);
}
#endif
#undef A532_R_ST3_LOOP
#undef A532_R_ST6_LOOP

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void A532_FN(vpm_leaf_small)(A512_32_TY *x, long long n, int down) {
    TTSORT_ALIGN64 A512_32_TY tmp[1024];
    A532_FN(vpm_finish)(x, tmp, n >> 4, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void A532_FN(vpm_leaf_l1)(A512_32_TY *x, long long n, int down) {
    TTSORT_ALIGN64 A512_32_TY tmp[8192];
    A532_FN(vpm_finish)(x, tmp, n >> 4, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
TTSORT_NOINLINE static void A532_FN(vpm_leaf_l1_3x)(A512_32_TY *x, long long n, int down) {
    TTSORT_ALIGN64 A512_32_TY tmp[6144];
    A532_FN(vpm_finish_3x)(x, tmp, n >> 4, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#ifndef TTSORT_NO_MALLOC
TTSORT_NOINLINE static int A532_FN(vpm_leaf_l2)(A512_32_TY *x, long long n, int down) {
    A512_32_TY *tmp = (A512_32_TY *)ttsort_alloc(n, sizeof(A512_32_TY));
    if (!tmp) {
#if TT512_INPLACE_MAX_M < 16384
        if (n > (TT512_INPLACE_MAX_M * 16LL)) return 0;
#endif
        A532_FN(vpm_finish)(x, NULL, n >> 4, down);
        return 1;
    }
    A532_FN(vpm_finish)(x, tmp, n >> 4, down);
    ttsort_free_zero(tmp, (size_t)n * sizeof(A512_32_TY));
    return 1;
}
TTSORT_NOINLINE static int A532_FN(vpm_leaf_l2_3x)(A512_32_TY *x, long long n, int down) {
    A512_32_TY *tmp = (A512_32_TY *)ttsort_alloc(n, sizeof(A512_32_TY));
    if (!tmp) return 0;
    A532_FN(vpm_finish_3x)(x, tmp, n >> 4, down);
    ttsort_free_zero(tmp, (size_t)n * sizeof(A512_32_TY));
    return 1;
}
#endif

static int A532_FN(vpm_sort_3pow2)(A512_32_TY *x, long long n, int down) {
    /* On AVX-512, sort_3q2 with in-register sort_256 beats 48-vec VPM at N=768; VPM wins >= 1536. */
    if (n < 1536) return 0;
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 6144) { A532_FN(vpm_leaf_l1_3x)(x, n, down); return 1; }
#endif
#ifndef TTSORT_NO_MALLOC
    if (n <= 196608) return A532_FN(vpm_leaf_l2_3x)(x, n, down);
#endif
    (void)x; (void)down;
    return 0;
}

TTSORT_NOINLINE static void A532_FN(V_32)(A512_32_TY *x, int down) {
    __m512i v0 = LOAD512(x), v1 = LOAD512(x + 16);
    if (!down) {
        A512_32_MM(v0, v1);
        STORE512(x, A532_FN(V_16_reg)(v0)); STORE512(x + 16, A532_FN(V_16_reg)(v1));
    } else {
        A512_32_MM(v1, v0);
        STORE512(x, tt512_rev16_i32(A532_FN(V_16_reg)(v0)));
        STORE512(x + 16, tt512_rev16_i32(A532_FN(V_16_reg)(v1)));
    }
}

TTSORT_NOINLINE static void A532_FN(V_64)(A512_32_TY *x, int down) {
    __m512i v0 = LOAD512(x), v1 = LOAD512(x + 16), v2 = LOAD512(x + 32), v3 = LOAD512(x + 48);
    if (!down) {
        A512_32_MM(v0, v2); A512_32_MM(v1, v3); A512_32_MM(v0, v1); A512_32_MM(v2, v3);
        STORE512(x, A532_FN(V_16_reg)(v0)); STORE512(x + 16, A532_FN(V_16_reg)(v1));
        STORE512(x + 32, A532_FN(V_16_reg)(v2)); STORE512(x + 48, A532_FN(V_16_reg)(v3));
    } else {
        A512_32_MM(v2, v0); A512_32_MM(v3, v1); A512_32_MM(v1, v0); A512_32_MM(v3, v2);
        STORE512(x, tt512_rev16_i32(A532_FN(V_16_reg)(v0))); STORE512(x + 16, tt512_rev16_i32(A532_FN(V_16_reg)(v1)));
        STORE512(x + 32, tt512_rev16_i32(A532_FN(V_16_reg)(v2))); STORE512(x + 48, tt512_rev16_i32(A532_FN(V_16_reg)(v3)));
    }
}

TTSORT_NOINLINE static void A532_FN(V_128)(A512_32_TY *x, int down) {
    __m512i v0=LOAD512(x), v1=LOAD512(x+16), v2=LOAD512(x+32), v3=LOAD512(x+48);
    __m512i v4=LOAD512(x+64), v5=LOAD512(x+80), v6=LOAD512(x+96), v7=LOAD512(x+112);
    if (!down) {
        A532_VMERGE8_REG(v0,v1,v2,v3,v4,v5,v6,v7);
        STORE512(x, A532_FN(V_16_reg)(v0)); STORE512(x+16, A532_FN(V_16_reg)(v1));
        STORE512(x+32, A532_FN(V_16_reg)(v2)); STORE512(x+48, A532_FN(V_16_reg)(v3));
        STORE512(x+64, A532_FN(V_16_reg)(v4)); STORE512(x+80, A532_FN(V_16_reg)(v5));
        STORE512(x+96, A532_FN(V_16_reg)(v6)); STORE512(x+112, A532_FN(V_16_reg)(v7));
    } else {
        A512_32_MM(v4,v0); A512_32_MM(v5,v1); A512_32_MM(v6,v2); A512_32_MM(v7,v3);
        A512_32_MM(v2,v0); A512_32_MM(v3,v1); A512_32_MM(v6,v4); A512_32_MM(v7,v5);
        A512_32_MM(v1,v0); A512_32_MM(v3,v2); A512_32_MM(v5,v4); A512_32_MM(v7,v6);
        STORE512(x, tt512_rev16_i32(A532_FN(V_16_reg)(v0))); STORE512(x+16, tt512_rev16_i32(A532_FN(V_16_reg)(v1)));
        STORE512(x+32, tt512_rev16_i32(A532_FN(V_16_reg)(v2))); STORE512(x+48, tt512_rev16_i32(A532_FN(V_16_reg)(v3)));
        STORE512(x+64, tt512_rev16_i32(A532_FN(V_16_reg)(v4))); STORE512(x+80, tt512_rev16_i32(A532_FN(V_16_reg)(v5)));
        STORE512(x+96, tt512_rev16_i32(A532_FN(V_16_reg)(v6))); STORE512(x+112, tt512_rev16_i32(A532_FN(V_16_reg)(v7)));
    }
}

TTSORT_NOINLINE static void A532_FN(V_pow2)(A512_32_TY *x, long long n, int down) {
    if (n <= 1) return;
    if (n == 2) { if (!down) A532_SMM(x[0], x[1]); else A532_SMM(x[1], x[0]); return; }
    if (n == 4) {
        A512_32_TY a=x[0], b=x[1], c=x[2], d=x[3];
        if (!down) { A532_SMM(a,c); A532_SMM(b,d); A532_SMM(a,b); A532_SMM(c,d); }
        else       { A532_SMM(c,a); A532_SMM(d,b); A532_SMM(b,a); A532_SMM(d,c); }
        x[0]=a; x[1]=b; x[2]=c; x[3]=d; return;
    }
    if (n == 8) {
        __m256i v = _mm256_loadu_si256((const __m256i *)x);
        __m256i p = _mm256_permute2x128_si256(v, v, 0x01);
        v = _mm256_blend_epi32(A512_32_MIN256(v, p), A512_32_MAX256(v, p), 0xF0);
        p = _mm256_shuffle_epi32(v, 0x4E);
        v = _mm256_blend_epi32(A512_32_MIN256(v, p), A512_32_MAX256(v, p), 0xCC);
        p = _mm256_shuffle_epi32(v, 0xB1);
        v = _mm256_blend_epi32(A512_32_MIN256(v, p), A512_32_MAX256(v, p), 0xAA);
        if (down) v = _mm256_shuffle_epi32(_mm256_permute2x128_si256(v, v, 0x01), 0x1B);
        _mm256_storeu_si256((__m256i *)x, v); return;
    }
    if (n == 16)  { __m512i v = A532_FN(V_16_reg)(LOAD512(x)); if (down) v = tt512_rev16_i32(v); STORE512(x, v); return; }
    if (n == 32)  { A532_FN(V_32)(x, down); return; }
    if (n == 64)  { A532_FN(V_64)(x, down); return; }
    if (n == 128) { A532_FN(V_128)(x, down); return; }
    if (n == 256) { A532_FN(1stage_2)(x, 128, down); A532_FN(V_128)(x, down); A532_FN(V_128)(x + 128, down); return; }
    if (n == 512) { A532_FN(2stage_4)(x, 128, down); for (int i = 0; i < 4; i++) A532_FN(V_128)(x + 128*i, down); return; }
    if (n >= 16384) {
        long long p = n >> 2;
        A532_FN(2stage_4)(x, p, down);
        for (int i = 0; i < 4; i++) A532_FN(V_pow2)(x + p*i, p, down);
        return;
    }
    long long p = n >> 3;
    if (!down) A532_FN(3stage_8_up)(x, p, p); else A532_FN(3stage_8_down)(x, p);
    for (int i = 0; i < 8; i++) A532_FN(V_pow2)(x + p*i, p, down);
}

TTSORT_NOINLINE static void A532_FN(sort_pow2)(A512_32_TY *x, long long n, int down) {
    if (n <= 1) return;
#if !defined(TTSORT_ENABLE_AVX2) || !defined(A512_32_NATIVE_UINT)
    if (n == 2)   { if (!down) A532_SMM(x[0], x[1]); else A532_SMM(x[1], x[0]); return; }
    if (n == 4)   { A512_32_SORT_SMALL(x, 4); if (down) A532_FN(reverse)(x, 4); return; }
    if (n == 8)   { A532_FN(sort_8to16)(x, 8); if (down) A532_FN(reverse)(x, 8); return; }
    if (n == 16)  { __m512i v = A532_FN(sort_16_reg)(LOAD512(x)); if (down) v = tt512_rev16_i32(v); STORE512(x, v); return; }
    if (n == 32)  { A532_FN(sort_32)(x, down); return; }
#endif
    if (n == 64)  { A532_FN(sort_64)(x, down); return; }
    if (n == 128) { A532_FN(sort_128)(x, down); return; }
    if (n == 256) { A532_FN(sort_256)(x, down); return; }
    if (n == 512) {
        A532_FN(sort_256)(x, !down);
        A532_FN(sort_256)(x + 256, down);
        A532_FN(2stage_4)(x, 128, down);
        for (int i = 0; i < 4; i++) A532_FN(V_128)(x + 128 * i, down);
        return;
    }
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n <= 1024) { A532_FN(vpm_leaf_small)(x, n, down); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 8192) { A532_FN(vpm_leaf_l1)(x, n, down); return; }
#endif
#ifndef TTSORT_NO_MALLOC
    if (n <= 262144 && A532_FN(vpm_leaf_l2)(x, n, down)) return;
#else
    if (n <= (TT512_INPLACE_MAX_M * 16LL)) { A532_FN(vpm_finish)(x, NULL, n >> 4, down); return; }
#endif
    long long h = n >> 1;
    A532_FN(sort_pow2)(x, h, !down);
    A532_FN(sort_pow2)(x + h, h, down);
    A532_FN(V_pow2)(x, n, down);
}

#if TTSORT_MAX_STACK_BYTES >= 4096
static inline void A532_FN(sort_pad_in)(A512_32_TY *buf, const A512_32_TY *x, long long n, long long cap) {
    __m512i inf = _mm512_set1_epi32(A512_32_INF);
    long long k = n & ~15LL;
    for (long long i = 0; i < k; i += 16) STORE512(buf + i, LOAD512(x + i));
    STORE512(buf + k, _mm512_mask_loadu_epi32(inf, tt512_mask16(n - k), x + k));
    for (long long i = k + 16; i < cap; i += 16) STORE512(buf + i, inf);
}

static inline void A532_FN(sort_pad_out)(A512_32_TY *x, const A512_32_TY *buf, long long n) {
    long long k = n & ~15LL;
    for (long long i = 0; i < k; i += 16) STORE512(x + i, LOAD512(buf + i));
    _mm512_mask_storeu_epi32(x + k, tt512_mask16(n - k), LOAD512(buf + k));
}

TTSORT_NOINLINE static void A532_FN(sort_pad)(A512_32_TY *x, long long n, long long cap) {
#if TTSORT_MAX_STACK_BYTES >= 8192
    TTSORT_ALIGN64 A512_32_TY buf[2048];
#else
    TTSORT_ALIGN64 A512_32_TY buf[1024];
#endif
    A532_FN(sort_pad_in)(buf, x, n, cap);
    if (ttsort_is_3pow2(cap)) (void)A532_FN(vpm_sort_3pow2)(buf, cap, 0);
    else                      A532_FN(sort_pow2)(buf, cap, 0);
    A532_FN(sort_pad_out)(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif

#define PUB_PFX           A512_32_PFX
#define PUB_B             avx512
#define PUB_BITS          32
#define PUB_VEC           __m512i
#define PUB_LANES         16
#define PUB_LOAD          LOAD512
#define PUB_STORE         STORE512
#define PUB_SET1          _mm512_set1_epi32
#define PUB_XOR           _mm512_xor_si512
#ifdef A512_32_NATIVE_UINT
#define PUB_NATIVE_UINT   1
#else
#define PUB_SKIP_UINT     1
#ifdef TTSORT_SUPERCOP_ONLY
#define PUB_SKIP_FLOAT    1
#else
#define PUB_FLOAT_FLIP    tt512_32_float_flip_vec
#endif
#endif
#define PUB_DOWN_POW2_MIN 16
#define PUB_Q_INIT        128
#define PUB_3Q4_MIN_N     1024
#define PUB_SORT_POW2     A532_FN(sort_pow2)
#define PUB_SORT_3POW2    A532_FN(vpm_sort_3pow2)
#define PUB_V_POW2        A532_FN(V_pow2)
#define PUB_3STAGE_6_UP   A532_FN(3stage_6_up)
#define PUB_3STAGE_6_DOWN A532_FN(3stage_6_down)
#define PUB_V_SORT        A532_FN(V_sort)
#define PUB_REVERSE       A532_FN(reverse)
#if defined(TTSORT_ENABLE_AVX2)
#define PUB_INT_DN_HOOK(x, n) do { \
    if ((n) <= 32 || ((n) < 128 && ((n) & ((n) - 1)))) { A512_32_AVX2_SORT_DN((x), (n)); return; } \
} while (0)
#if !defined(A512_32_NATIVE_UINT) && !defined(TTSORT_SUPERCOP_ONLY)
#define PUB_FLT_HOOK(x, n, dn) do { \
    if ((n) <= 128) { if (!(dn)) ttsort_avx2_float32((x), (n)); else ttsort_avx2_float32_down((x), (n)); return; } \
} while (0)
#endif
#endif
#include "ttsort_pub_sort.inc"

void A532_PUB_SORT(A512_32_TY *x, long long n) {
    if (n <= 1) return;
#if defined(TTSORT_ENABLE_AVX2)
    if (n <= 32 || (n < 128 && (n & (n - 1)))) { A512_32_AVX2_SORT(x, n); return; }
#endif
    if (!(n & (n - 1))) {
        switch (n) {
#if !defined(TTSORT_ENABLE_AVX2)
            case 2: case 4: A512_32_SORT_SMALL(x, n); return;
            case 8:   _mm256_storeu_si256((__m256i *)x, A532_FN(sort_8_reg)(_mm256_loadu_si256((const __m256i *)x))); return;
            case 16:  STORE512(x, A532_FN(sort_16_reg)(LOAD512(x))); return;
            case 32:  A532_FN(sort_32)(x, 0); return;
#endif
            case 64:  A532_FN(sort_64)(x, 0); return;
            case 128: A532_FN(sort_128)(x, 0); return;
            case 256: A532_FN(sort_256)(x, 0); return;
            default:  A532_FN(sort_pow2)(x, n, 0); return;
        }
    }
#if !defined(TTSORT_ENABLE_AVX2)
    if (n <= 7)   { A512_32_SORT_SMALL(x, n); return; }
    if (n < 16)   { A532_FN(sort_8to16)(x, n); return; }
    if (n < 32)   { A532_FN(sort_16to32)(x, n); return; }
    if (n < 64)   { A532_FN(sort_32to64)(x, n); return; }
    if (n < 128)  { A532_FN(sort_64to128)(x, n); return; }
#endif
    if (n >= 193 && n < 256)  { A532_FN(merge_128to256)(x, n); return; }
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n >= 385 && n < 512)  { A532_FN(sort_pad)(x, n, 512); return; }
    if (n >= 769 && n < 1024) { A532_FN(sort_pad)(x, n, 1024); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n >= 1473 && n < 1536){ A532_FN(sort_pad)(x, n, 1536); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 8192
    if (n >= 1601 && n < 2048){ A532_FN(sort_pad)(x, n, 2048); return; }
#endif
    A532_FN(sort_tail)(x, n);
}

#undef A532_CAT2
#undef A532_CAT
#undef A532_FN
#undef A532_PUB_SORT
#undef A532_SMM
#ifdef A532_SORT32_CORE
#undef A532_SORT32_CORE
#endif
#undef A532_SORT64_CORE
#undef A532_VMERGE8_REG
#undef A532_SORT128_CORE
#undef A512_32_PFX
#undef A512_32_TY
#undef A512_32_MIN
#undef A512_32_MAX
#undef A512_32_MMAX
#undef A512_32_MIN256
#undef A512_32_MAX256
#undef A512_32_MMAX256
#undef A512_32_MM
#undef A512_32_INF
#undef A512_32_SCALAR_MM
#undef A512_32_SORT_SMALL
#ifdef A512_32_AVX2_SORT
#undef A512_32_AVX2_SORT
#endif
#ifdef A512_32_AVX2_SORT_DN
#undef A512_32_AVX2_SORT_DN
#endif
#ifdef A512_32_NATIVE_UINT
#undef A512_32_NATIVE_UINT
#endif
