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
    v = A512_32_STEP(v, p, 0xFF00u);
    p = _mm512_shuffle_i32x4(v, v, 0xB1);
    v = A512_32_STEP(v, p, 0xF0F0u);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0x4E);
    v = A512_32_STEP(v, p, 0xCCCCu);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xB1);
    return A512_32_STEP(v, p, 0xAAAAu);
}

#if !defined(TTSORT_ENABLE_AVX2) || !defined(A512_32_NATIVE_UINT)
static inline __m512i A532_FN(sort_16_reg)(__m512i v) {
    const __m512i p3 = _mm512_setr_epi32(7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8);
    __m512i p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0x4E);
    v = A512_32_STEP(v, p, 0xCCCCu);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xB1);
    v = A512_32_STEP(v, p, 0xAAAAu);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xD8);
    v = A512_32_STEP(v, p, 0x4444u);
    p = _mm512_permutexvar_epi32(p3, v);
    v = A512_32_STEP(v, p, 0x0FF0u);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0x4E);
    v = A512_32_STEP(v, p, 0x33CCu);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xB1);
    v = A512_32_STEP(v, p, 0x55AAu);
    p = _mm512_shuffle_i32x4(v, v, 0x4E);
    v = A512_32_STEP(v, p, 0xFF00u);
    p = _mm512_shuffle_i32x4(v, v, 0xB1);
    v = A512_32_STEP(v, p, 0xF0F0u);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0x4E);
    v = A512_32_STEP(v, p, 0xCCCCu);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xB1);
    return A512_32_STEP(v, p, 0xAAAAu);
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
#define VPM_NO_VMERGE         1
#define VPM_VSORT_2WAY        32
#define VPM_UNIT_F2_8         1
#define VPM_NO_F2_4           1  /* needs 512 rows; the largest pass here has 256 */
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

/* Split a register pair on one lane index bit, then compare across it. */
#define A532_XE(a, b) do { SPLIT512_EO(a, b);   A512_32_MM(a, b); } while (0)
#define A532_XU(a, b) do { SPLIT512_U64(a, b);  A512_32_MM(a, b); } while (0)
#define A532_XQ(a, b) do { SPLIT512_Q128(a, b); A512_32_MM(a, b); } while (0)
#define A532_XH(a, b) do { SPLIT512_H256(a, b); A512_32_MM(a, b); } while (0)
/* Two-source permute of a pair: a gets ix0, b gets ix1. */
#define A532_PERM2(a, b, ix0, ix1) do { \
    __m512i tt_t = _mm512_permutex2var_epi32((a), (ix0), (b)); \
    (b) = _mm512_permutex2var_epi32((a), (ix1), (b)); (a) = tt_t; \
} while (0)
/* Bitonic merge inside each of two registers; with down set, each result is reversed. The
 * index vectors permute the bits of the output position, so reversal is an XOR of lanes. */
#define A532_VIDX(down) \
    __m512i tt_v0 = _mm512_setr_epi32(0,16,2,18,1,17,3,19,8,24,10,26,9,25,11,27); \
    __m512i tt_v1 = _mm512_setr_epi32(4,20,6,22,5,21,7,23,12,28,14,30,13,29,15,31); \
    const __m512i tt_dv = _mm512_set1_epi32(-!!(down) & 27); \
    tt_v0 = _mm512_xor_si512(tt_v0, tt_dv); tt_v1 = _mm512_xor_si512(tt_v1, tt_dv)
#define A532_VPAIR(a, b) do { \
    A532_XH(a, b); A532_XQ(a, b); A532_XU(a, b); A532_XE(a, b); A532_PERM2(a, b, tt_v0, tt_v1); \
} while (0)

#if !defined(TTSORT_ENABLE_AVX2) || !defined(A512_32_NATIVE_UINT)
#define A532_SORT32_CORE(v0,v1) do { \
    const __m512i tt_fp_7 = _mm512_setr_epi32(7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8); \
    const __m512i tt_fp_15 = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0); \
    A512_32_MM(v0, v1); \
    v1 = _mm512_shuffle_epi32(v1, (_MM_PERM_ENUM)0xB1); A512_32_MM(v0, v1); SPLIT512_EO(v0, v1); A512_32_MX(v0, v1); \
    v1 = _mm512_shuffle_epi32(v1, (_MM_PERM_ENUM)0x1B); A512_32_MM(v0, v1); SPLIT512_U64(v0, v1); A512_32_MX(v0, v1); \
    SPLIT512_EO(v0, v1); A512_32_MX(v0, v1); v1 = _mm512_permutexvar_epi32(tt_fp_7, v1); A512_32_MM(v0, v1); \
    SPLIT512_EO(v0, v1); A512_32_MX(v0, v1); SPLIT512_EO(v0, v1); A512_32_MX(v0, v1); \
    SPLIT512_Q128(v0, v1); A512_32_MX(v0, v1); v1 = _mm512_permutexvar_epi32(tt_fp_15, v1); A512_32_MM(v0, v1); \
    SPLIT512_EO(v0, v1); A512_32_MX(v0, v1); SPLIT512_EO(v0, v1); A512_32_MX(v0, v1); \
    SPLIT512_H256(v0, v1); A512_32_MX(v0, v1); SPLIT512_Q128(v0, v1); A512_32_MX(v0, v1); \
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


/* 256-bit networks for 8 to 32 values. Both min and max have two ports at this width. The masks
 * depend on n only. */
#define A532_YMM(a, b) do { \
    __m256i tt_lo = A512_32_MIN256((a), (b)); (b) = A512_32_MAX256((a), (b)); (a) = tt_lo; \
} while (0)
#define A532_YSPLIT_EO(a, b) do { \
    __m256 tt_a = _mm256_castsi256_ps(a), tt_b = _mm256_castsi256_ps(b); \
    (a) = _mm256_castps_si256(_mm256_shuffle_ps(tt_a, tt_b, 0x88)); \
    (b) = _mm256_castps_si256(_mm256_shuffle_ps(tt_a, tt_b, 0xDD)); \
} while (0)
#define A532_YSPLIT_U64(a, b) do { \
    __m256i tt_a = _mm256_blend_epi32((a), (b), 0xCC); (b) = _mm256_alignr_epi8((b), (a), 8); (a) = tt_a; \
} while (0)
#define A532_YSW(v, i) (v) = _mm256_shuffle_epi32((v), (i))
#define A532_YREV(v)   (v) = _mm256_permutevar8x32_epi32((v), tt_rev8)
#define A532_YE(a, b)  do { A532_YSPLIT_EO(a, b); A532_YMM(a, b); } while (0)
#define A532_YU(a, b)  do { A532_YSPLIT_U64(a, b); A532_YMM(a, b); } while (0)
#define A532_YOUT(a, b) do { \
    __m256i tt_a = _mm256_permutex2var_epi32((a), tt_y0, (b)); \
    (b) = _mm256_permutex2var_epi32((a), tt_y1, (b)); (a) = tt_a; A532_YMM(a, b); \
    tt_a = _mm256_unpacklo_epi32((a), (b)); (b) = _mm256_unpackhi_epi32((a), (b)); (a) = tt_a; \
} while (0)
#define A532_YIDX() \
    const __m256i tt_rev8 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0); \
    const __m256i tt_y0 = _mm256_setr_epi32(0, 8, 1, 9, 6, 14, 7, 15); \
    const __m256i tt_y1 = _mm256_setr_epi32(4, 12, 5, 13, 2, 10, 3, 11)
#define A532_YLOAD(p)     _mm256_loadu_si256((const __m256i *)(const void *)(p))

#define A532_Y16_CORE(v0, v1) do { \
    A532_YIDX(); \
    A532_YMM(v0, v1); \
    A532_YSW(v1, 0xB1); A532_YMM(v0, v1); A532_YE(v0, v1); \
    A532_YSW(v1, 0x1B); A532_YMM(v0, v1); A532_YU(v0, v1); A532_YE(v0, v1); \
    A532_YREV(v1); A532_YMM(v0, v1); A532_YE(v0, v1); A532_YE(v0, v1); \
    A532_YOUT(v0, v1); \
} while (0)
/* The sorted rows are v0, v2, v1, v3. */
#define A532_Y32_CORE(v0, v1, v2, v3) do { \
    A532_YIDX(); \
    A532_YMM(v0, v1); A532_YMM(v2, v3); A532_YMM(v0, v2); A532_YMM(v1, v3); A532_YMM(v1, v2); \
    A532_YSW(v3, 0xB1); A532_YMM(v0, v3); A532_YSW(v1, 0xB1); A532_YMM(v2, v1); \
    A532_YMM(v0, v2); A532_YMM(v1, v3); A532_YE(v0, v2); A532_YE(v1, v3); \
    A532_YSW(v3, 0x1B); A532_YMM(v0, v3); A532_YSW(v2, 0x1B); A532_YMM(v1, v2); \
    A532_YMM(v0, v1); A532_YMM(v2, v3); A532_YU(v0, v1); A532_YU(v2, v3); A532_YE(v0, v1); A532_YE(v2, v3); \
    A532_YREV(v3); A532_YMM(v0, v3); A532_YREV(v1); A532_YMM(v2, v1); \
    A532_YMM(v0, v2); A532_YMM(v1, v3); \
    A532_YE(v0, v2); A532_YE(v1, v3); A532_YE(v0, v2); A532_YE(v1, v3); \
    A532_YOUT(v0, v2); A532_YOUT(v1, v3); \
} while (0)
TTSORT_NOINLINE static void A532_FN(sort_16_y)(A512_32_TY *x) {
    __m256i v0 = A532_YLOAD(x), v1 = A532_YLOAD(x + 8);
    A532_Y16_CORE(v0, v1);
    STORE256Y(x, v0); STORE256Y(x + 8, v1);
}
TTSORT_NOINLINE static void A532_FN(sort_8to16)(A512_32_TY *x, long long n) {
    const __mmask8 m1 = (__mmask8)(((1u << n) - 1) >> 8);
    __m256i v0 = A532_YLOAD(x), v1 = _mm256_mask_loadu_epi32(_mm256_set1_epi32(A512_32_INF), m1, x + 8);
    A532_Y16_CORE(v0, v1);
    STORE256Y(x, v0); _mm256_mask_storeu_epi32(x + 8, m1, v1);
}
TTSORT_NOINLINE static void A532_FN(sort_32_y)(A512_32_TY *x) {
    __m256i v0 = A532_YLOAD(x), v1 = A532_YLOAD(x + 8), v2 = A532_YLOAD(x + 16), v3 = A532_YLOAD(x + 24);
    A532_Y32_CORE(v0, v1, v2, v3);
    STORE256Y(x, v0); STORE256Y(x + 8, v2); STORE256Y(x + 16, v1); STORE256Y(x + 24, v3);
}
TTSORT_NOINLINE static void A532_FN(sort_16to32)(A512_32_TY *x, long long n) {
    const uint32_t m = (1u << n) - 1;
    const __mmask8 m2 = (__mmask8)(m >> 16), m3 = (__mmask8)(m >> 24);
    A512_32_TY *const x3 = TT512_MPTR(x, 24, m3);
    const __m256i inf = _mm256_set1_epi32(A512_32_INF);
    __m256i v0 = A532_YLOAD(x), v1 = A532_YLOAD(x + 8);
    __m256i v2 = _mm256_mask_loadu_epi32(inf, m2, x + 16), v3 = _mm256_mask_loadu_epi32(inf, m3, x3);
    A532_Y32_CORE(v0, v1, v2, v3);
    STORE256Y(x, v0); STORE256Y(x + 8, v2);
    _mm256_mask_storeu_epi32(x + 16, m2, v1); _mm256_mask_storeu_epi32(x3, m3, v3);
}
#undef A532_Y16_CORE
#undef A532_Y32_CORE
#undef A532_YMM
#undef A532_YSPLIT_EO
#undef A532_YSPLIT_U64
#undef A532_YSW
#undef A532_YREV
#undef A532_YE
#undef A532_YU
#undef A532_YOUT
#undef A532_YIDX
#undef A532_YLOAD

/* Compare k (lo) with its mirrored partner (hi). FLIPn reverses the lane bits that hold part
 * of the position in round n. */
#define A532_FLIP(P, lo, hi) do { (hi) = (P); A512_32_MM(lo, hi); } while (0)
#define A532_FLIP1(lo, hi) A532_FLIP(_mm512_shuffle_epi32((hi), (_MM_PERM_ENUM)0x4E), lo, hi)
#define A532_FLIP2(lo, hi) A532_FLIP(_mm512_shuffle_epi32((hi), (_MM_PERM_ENUM)0x1B), lo, hi)
#define A532_FLIP3(lo, hi) A532_FLIP(_mm512_permutexvar_epi32(tt_sw3, (hi)), lo, hi)
#define A532_FLIP4(lo, hi) A532_FLIP(_mm512_permutexvar_epi32(tt_sw4, (hi)), lo, hi)
/* Constants of the in-register sorts. The final permute of a register pair gathers position
 * bits 0 to 3 in the lanes; its index vectors permute the bits of the output position, so
 * reversing the result is an XOR of the indices. */
#define A532_SORT_IDX(down) \
    const __m512i tt_sw3 = _mm512_setr_epi32(11,10,9,8,15,14,13,12,3,2,1,0,7,6,5,4); \
    const __m512i tt_sw4 = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0); \
    __m512i tt_ix0 = _mm512_setr_epi32(0,16,8,24,4,20,12,28,2,18,10,26,6,22,14,30); \
    __m512i tt_ix1 = _mm512_setr_epi32(1,17,9,25,5,21,13,29,3,19,11,27,7,23,15,31); \
    const __m512i tt_dx = _mm512_set1_epi32(-!!(down) & 30); \
    tt_ix0 = _mm512_xor_si512(tt_ix0, tt_dx); tt_ix1 = _mm512_xor_si512(tt_ix1, tt_dx)
#define A532_PX(a, b) A532_PERM2(a, b, tt_ix0, tt_ix1)
/* One operation over all pairs (k, k + d) of the registers v0 to v3, v7 or v15. */
#define A532_4D2(OP) do { OP(v0, v2); OP(v1, v3); } while (0)
#define A532_4D1(OP) do { OP(v0, v1); OP(v2, v3); } while (0)
#define A532_8D4(OP) do { OP(v0, v4); OP(v1, v5); OP(v2, v6); OP(v3, v7); } while (0)
#define A532_8D2(OP) do { A532_4D2(OP); OP(v4, v6); OP(v5, v7); } while (0)
#define A532_8D1(OP) do { A532_4D1(OP); OP(v4, v5); OP(v6, v7); } while (0)
#define A532_16D8(OP) do { \
    OP(v0, v8); OP(v1, v9); OP(v2, v10); OP(v3, v11); OP(v4, v12); OP(v5, v13); OP(v6, v14); OP(v7, v15); \
} while (0)
#define A532_16D4(OP) do { A532_8D4(OP); OP(v8, v12); OP(v9, v13); OP(v10, v14); OP(v11, v15); } while (0)
#define A532_16D2(OP) do { A532_8D2(OP); OP(v8, v10); OP(v9, v11); OP(v12, v14); OP(v13, v15); } while (0)
#define A532_16D1(OP) do { A532_8D1(OP); OP(v8, v9); OP(v10, v11); OP(v12, v13); OP(v14, v15); } while (0)

#define A532_SORT64_CORE(v0,v1,v2,v3) do { \
    const __m512i tt_fp_7 = _mm512_setr_epi32(7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8); \
    const __m512i tt_fp_15 = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0); \
    A512_32_MM(v0, v1); A512_32_MM(v2, v3); A512_32_MM(v0, v2); A512_32_MM(v1, v3); \
    A512_32_MM(v1, v2); \
    v3 = _mm512_shuffle_epi32(v3, (_MM_PERM_ENUM)0xB1); A512_32_MM(v0, v3); v1 = _mm512_shuffle_epi32(v1, (_MM_PERM_ENUM)0xB1); A512_32_MM(v2, v1); \
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); \
    A512_32_MX(v0, v2); A512_32_MX(v1, v3); v3 = _mm512_shuffle_epi32(v3, (_MM_PERM_ENUM)0x1B); A512_32_MM(v0, v3); \
    v2 = _mm512_shuffle_epi32(v2, (_MM_PERM_ENUM)0x1B); A512_32_MM(v1, v2); A512_32_MM(v0, v1); A512_32_MM(v2, v3); \
    SPLIT512_U64(v0, v1); SPLIT512_U64(v2, v3); A512_32_MX(v0, v1); A512_32_MX(v2, v3); \
    SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); A512_32_MX(v0, v1); A512_32_MX(v2, v3); \
    v3 = _mm512_permutexvar_epi32(tt_fp_7, v3); A512_32_MM(v0, v3); v1 = _mm512_permutexvar_epi32(tt_fp_7, v1); A512_32_MM(v2, v1); \
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); \
    A512_32_MX(v0, v2); A512_32_MX(v1, v3); SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); \
    A512_32_MX(v0, v2); A512_32_MX(v1, v3); SPLIT512_Q128(v0, v2); SPLIT512_Q128(v1, v3); \
    A512_32_MX(v0, v2); A512_32_MX(v1, v3); v3 = _mm512_permutexvar_epi32(tt_fp_15, v3); A512_32_MM(v0, v3); \
    v2 = _mm512_permutexvar_epi32(tt_fp_15, v2); A512_32_MM(v1, v2); A512_32_MM(v0, v1); A512_32_MM(v2, v3); \
    SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); A512_32_MX(v0, v2); A512_32_MX(v1, v3); \
    SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); A512_32_MX(v0, v1); A512_32_MX(v2, v3); \
    SPLIT512_H256(v0, v1); SPLIT512_H256(v2, v3); A512_32_MX(v0, v1); A512_32_MX(v2, v3); \
    SPLIT512_Q128(v0, v2); SPLIT512_Q128(v1, v3); A512_32_MX(v0, v2); A512_32_MX(v1, v3); \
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

TTSORT_NOINLINE static void A532_FN(sort_32to64)(A512_32_TY *x, long long n) {
    __m512i inf = _mm512_set1_epi32(A512_32_INF);
    const uint64_t m = (1ull << n) - 1;
    const __mmask16 m2 = (__mmask16)(m >> 32), m3 = (__mmask16)(m >> 48);
    __m512i v0 = LOAD512(x), v1 = LOAD512(x + 16);
    __m512i v2 = _mm512_mask_loadu_epi32(inf, m2, x + 32);
    __m512i v3 = _mm512_mask_loadu_epi32(inf, m3, TT512_MPTR(x, 48, m3));
    A532_SORT64_CORE(v0, v1, v2, v3);
    STORE512(x, v0); STORE512(x + 16, v1);
    _mm512_mask_storeu_epi32(x + 32, m2, v2);
    _mm512_mask_storeu_epi32(TT512_MPTR(x, 48, m3), m3, v3);
}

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
    A512_32_MX(v0, v2); A512_32_MX(v1, v3); A512_32_MX(v4, v6); A512_32_MX(v5, v7); \
    v7 = _mm512_shuffle_epi32(v7, (_MM_PERM_ENUM)0x1B); A512_32_MM(v0, v7); v6 = _mm512_shuffle_epi32(v6, (_MM_PERM_ENUM)0x1B); A512_32_MM(v1, v6); \
    v3 = _mm512_shuffle_epi32(v3, (_MM_PERM_ENUM)0x1B); A512_32_MM(v4, v3); v2 = _mm512_shuffle_epi32(v2, (_MM_PERM_ENUM)0x1B); A512_32_MM(v5, v2); \
    A512_32_MM(v0, v1); A512_32_MM(v2, v3); A512_32_MM(v4, v5); A512_32_MM(v6, v7); \
    A512_32_MM(v0, v4); A512_32_MM(v1, v5); A512_32_MM(v2, v6); A512_32_MM(v3, v7); \
    SPLIT512_U64(v0, v1); SPLIT512_U64(v2, v3); SPLIT512_U64(v4, v5); SPLIT512_U64(v6, v7); \
    A512_32_MX(v0, v1); A512_32_MX(v2, v3); A512_32_MX(v4, v5); A512_32_MX(v6, v7); \
    SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); SPLIT512_EO(v4, v5); SPLIT512_EO(v6, v7); \
    A512_32_MX(v0, v1); A512_32_MX(v2, v3); A512_32_MX(v4, v5); A512_32_MX(v6, v7); \
    v7 = _mm512_permutexvar_epi32(tt_fp_7, v7); A512_32_MM(v0, v7); v5 = _mm512_permutexvar_epi32(tt_fp_7, v5); A512_32_MM(v2, v5); \
    v3 = _mm512_permutexvar_epi32(tt_fp_7, v3); A512_32_MM(v4, v3); v1 = _mm512_permutexvar_epi32(tt_fp_7, v1); A512_32_MM(v6, v1); \
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); A512_32_MM(v4, v6); A512_32_MM(v5, v7); \
    SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); SPLIT512_EO(v4, v6); SPLIT512_EO(v5, v7); \
    A512_32_MX(v0, v2); A512_32_MX(v1, v3); A512_32_MX(v4, v6); A512_32_MX(v5, v7); \
    A512_32_MM(v0, v4); A512_32_MM(v1, v5); A512_32_MM(v2, v6); A512_32_MM(v3, v7); \
    SPLIT512_EO(v0, v4); SPLIT512_EO(v1, v5); SPLIT512_EO(v2, v6); SPLIT512_EO(v3, v7); \
    A512_32_MX(v0, v4); A512_32_MX(v1, v5); A512_32_MX(v2, v6); A512_32_MX(v3, v7); \
    SPLIT512_Q128(v0, v4); SPLIT512_Q128(v1, v5); SPLIT512_Q128(v2, v6); SPLIT512_Q128(v3, v7); \
    A512_32_MX(v0, v4); A512_32_MX(v1, v5); A512_32_MX(v2, v6); A512_32_MX(v3, v7); \
    v7 = _mm512_permutexvar_epi32(tt_fp_15, v7); A512_32_MM(v0, v7); v6 = _mm512_permutexvar_epi32(tt_fp_15, v6); A512_32_MM(v1, v6); \
    v5 = _mm512_permutexvar_epi32(tt_fp_15, v5); A512_32_MM(v2, v5); v4 = _mm512_permutexvar_epi32(tt_fp_15, v4); A512_32_MM(v3, v4); \
    A512_32_MM(v0, v1); A512_32_MM(v2, v3); A512_32_MM(v4, v5); A512_32_MM(v6, v7); \
    SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); SPLIT512_EO(v4, v5); SPLIT512_EO(v6, v7); \
    A512_32_MX(v0, v1); A512_32_MX(v2, v3); A512_32_MX(v4, v5); A512_32_MX(v6, v7); \
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); A512_32_MM(v4, v6); A512_32_MM(v5, v7); \
    SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); SPLIT512_EO(v4, v5); SPLIT512_EO(v6, v7); \
    A512_32_MX(v0, v1); A512_32_MX(v2, v3); A512_32_MX(v4, v5); A512_32_MX(v6, v7); \
    SPLIT512_H256(v0, v1); SPLIT512_H256(v2, v3); SPLIT512_H256(v4, v5); SPLIT512_H256(v6, v7); \
    A512_32_MX(v0, v1); A512_32_MX(v2, v3); A512_32_MX(v4, v5); A512_32_MX(v6, v7); \
    SPLIT512_Q128(v0, v2); SPLIT512_Q128(v1, v3); SPLIT512_Q128(v4, v6); SPLIT512_Q128(v5, v7); \
    A512_32_MX(v0, v2); A512_32_MX(v1, v3); A512_32_MX(v4, v6); A512_32_MX(v5, v7); \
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
    const uint64_t m = (1ull << (n - 64)) - 1;
    const __mmask16 m4 = (__mmask16)m, m5 = (__mmask16)(m >> 16), m6 = (__mmask16)(m >> 32), m7 = (__mmask16)(m >> 48);
    __m512i v0=LOAD512(x), v1=LOAD512(x+16), v2=LOAD512(x+32), v3=LOAD512(x+48);
    __m512i v4=_mm512_mask_loadu_epi32(inf, m4, x+64), v5=_mm512_mask_loadu_epi32(inf, m5, TT512_MPTR(x, 80, m5));
    __m512i v6=_mm512_mask_loadu_epi32(inf, m6, TT512_MPTR(x, 96, m6)), v7=_mm512_mask_loadu_epi32(inf, m7, TT512_MPTR(x, 112, m7));
    A532_SORT128_CORE(v0, v1, v2, v3, v4, v5, v6, v7);
    STORE512(x, v0); STORE512(x+16, v1); STORE512(x+32, v2); STORE512(x+48, v3);
    _mm512_mask_storeu_epi32(x+64, m4, v4); _mm512_mask_storeu_epi32(TT512_MPTR(x, 80, m5), m5, v5);
    _mm512_mask_storeu_epi32(TT512_MPTR(x, 96, m6), m6, v6); _mm512_mask_storeu_epi32(TT512_MPTR(x, 112, m7), m7, v7);
}

/* In-register sort of 16 rows: a column sort, then four rounds of column merges as described at
 * the column merge kernels below. */
#define A532_SORT256_CORE() do { \
    A512_32_MM(v0, v13); A512_32_MM(v1, v12); A512_32_MM(v2, v15); A512_32_MM(v3, v14); \
    A512_32_MM(v4, v8); A512_32_MM(v5, v6); A512_32_MM(v7, v11); A512_32_MM(v9, v10); \
    A512_32_MM(v0, v5); A512_32_MM(v1, v7); A512_32_MM(v2, v9); A512_32_MM(v3, v4); \
    A512_32_MM(v6, v13); A512_32_MM(v8, v14); A512_32_MM(v10, v15); A512_32_MM(v11, v12); \
    A512_32_MM(v0, v1); A512_32_MM(v2, v3); A512_32_MM(v4, v5); A512_32_MM(v6, v8); \
    A512_32_MM(v7, v9); A512_32_MM(v10, v11); A512_32_MM(v12, v13); A512_32_MM(v14, v15); \
    A512_32_MM(v0, v2); A512_32_MM(v1, v3); A512_32_MM(v4, v10); A512_32_MM(v5, v11); \
    A512_32_MM(v6, v7); A512_32_MM(v8, v9); A512_32_MM(v12, v14); A512_32_MM(v13, v15); \
    A512_32_MM(v1, v2); A512_32_MM(v3, v12); A512_32_MM(v4, v6); A512_32_MM(v5, v7); \
    A512_32_MM(v8, v10); A512_32_MM(v9, v11); A512_32_MM(v13, v14); A512_32_MM(v1, v4); \
    A512_32_MM(v2, v6); A512_32_MM(v5, v8); A512_32_MM(v7, v10); A512_32_MM(v9, v13); \
    A512_32_MM(v11, v14); A512_32_MM(v2, v4); A512_32_MM(v3, v6); A512_32_MM(v9, v12); \
    A512_32_MM(v11, v13); A512_32_MM(v3, v5); A512_32_MM(v6, v8); A512_32_MM(v7, v9); \
    A512_32_MM(v10, v12); A512_32_MM(v3, v4); A512_32_MM(v5, v6); A512_32_MM(v7, v8); \
    A512_32_MM(v9, v10); A512_32_MM(v11, v12); A512_32_MM(v6, v7); A512_32_MM(v8, v9); \
    A532_FLIP1(v0, v15); A532_FLIP1(v2, v13); A532_FLIP1(v4, v11); A532_FLIP1(v6, v9); \
    A532_FLIP1(v8, v7); A532_FLIP1(v10, v5); A532_FLIP1(v12, v3); A532_FLIP1(v14, v1); \
    A532_16D8(A512_32_MM); A532_16D4(A512_32_MM); A532_16D2(A512_32_MM); A532_16D2(A532_XU); \
    A532_FLIP2(v0, v15); A532_FLIP2(v1, v14); A532_FLIP2(v4, v11); A532_FLIP2(v5, v10); \
    A532_FLIP2(v8, v7); A532_FLIP2(v9, v6); A532_FLIP2(v12, v3); A532_FLIP2(v13, v2); \
    A532_16D1(A512_32_MM); A532_16D8(A512_32_MM); A532_16D4(A512_32_MM); \
    A532_16D4(A532_XU); A532_16D4(A532_XE); \
    A532_FLIP3(v0, v15); A532_FLIP3(v1, v14); A532_FLIP3(v2, v13); A532_FLIP3(v3, v12); \
    A532_FLIP3(v8, v7); A532_FLIP3(v9, v6); A532_FLIP3(v10, v5); A532_FLIP3(v11, v4); \
    A532_16D2(A512_32_MM); A532_16D1(A512_32_MM); A532_16D8(A512_32_MM); \
    A532_16D8(A532_XE); A532_16D8(A532_XE); A532_16D8(A532_XH); \
    A532_FLIP4(v0, v15); A532_FLIP4(v1, v14); A532_FLIP4(v2, v13); A532_FLIP4(v3, v12); \
    A532_FLIP4(v4, v11); A532_FLIP4(v5, v10); A532_FLIP4(v6, v9); A532_FLIP4(v7, v8); \
    A532_16D4(A512_32_MM); A532_16D2(A512_32_MM); A532_16D1(A512_32_MM); \
    A532_16D8(A532_XE); A532_16D8(A532_XE); A532_16D8(A532_XH); A532_16D8(A532_XQ); \
} while (0)
/* Final permute of a pair, stored as rows i and j counted from o in steps of s. Pairing each
 * permute with its stores keeps the results out of stack slots. */
#define A532_OUT(a, b, i, j) do { A532_PX(a, b); STORE512(o + s * (i), a); STORE512(o + s * (j), b); } while (0)

TTSORT_NOINLINE static void A532_FN(sort_256)(A512_32_TY *x, int down) {
    A532_SORT_IDX(down);
    __m512i v0 = LOAD512(x + 0); __m512i v1 = LOAD512(x + 16); __m512i v2 = LOAD512(x + 32); __m512i v3 = LOAD512(x + 48);
    __m512i v4 = LOAD512(x + 64); __m512i v5 = LOAD512(x + 80); __m512i v6 = LOAD512(x + 96); __m512i v7 = LOAD512(x + 112);
    __m512i v8 = LOAD512(x + 128); __m512i v9 = LOAD512(x + 144); __m512i v10 = LOAD512(x + 160); __m512i v11 = LOAD512(x + 176);
    __m512i v12 = LOAD512(x + 192); __m512i v13 = LOAD512(x + 208); __m512i v14 = LOAD512(x + 224); __m512i v15 = LOAD512(x + 240);
    A532_SORT256_CORE();
    A512_32_TY *const o = down ? x + 240 : x;
    const long long s = down ? -16 : 16;
    A532_OUT(v0, v8, 0, 8); A532_OUT(v1, v9, 1, 9);
    A532_OUT(v2, v10, 2, 10); A532_OUT(v3, v11, 3, 11);
    A532_OUT(v4, v12, 4, 12); A532_OUT(v5, v13, 5, 13);
    A532_OUT(v6, v14, 6, 14); A532_OUT(v7, v15, 7, 15);
}

/* In-register sorts of 12 and 6 rows: a column sort, then four rounds of column merges in which
 * the leading row digit is ternary. The final permute places the ranks of each output in the
 * right lanes, and blends collect them. */
#define A532_T3(a, b, c) do { A512_32_MM(a, c); A512_32_MM(a, b); A512_32_MM(b, c); } while (0)
#define A532_12T() do { A532_T3(v0, v4, v8); A532_T3(v1, v5, v9); A532_T3(v2, v6, v10); A532_T3(v3, v7, v11); } while (0)
#define A532_12D1(OP) do { OP(v0, v1); OP(v2, v3); OP(v4, v5); OP(v6, v7); OP(v8, v9); OP(v10, v11); } while (0)
#define A532_12D2(OP) do { OP(v0, v2); OP(v1, v3); OP(v4, v6); OP(v5, v7); OP(v8, v10); OP(v9, v11); } while (0)
#define A532_12FA(F) do { F(v0, v11); F(v2, v9); F(v4, v7); F(v6, v5); F(v8, v3); F(v10, v1); } while (0)
#define A532_12FB(F) do { F(v0, v11); F(v1, v10); F(v4, v7); F(v5, v6); F(v8, v3); F(v9, v2); } while (0)
#define A532_SE(a, b) do { SPLIT512_EO(a, b);   A512_32_MX(a, b); } while (0)
#define A532_SU(a, b) do { SPLIT512_U64(a, b);  A512_32_MX(a, b); } while (0)
#define A532_SQ(a, b) do { SPLIT512_Q128(a, b); A512_32_MX(a, b); } while (0)
#define A532_SH(a, b) do { SPLIT512_H256(a, b); A512_32_MX(a, b); } while (0)
#define A532_SORT192_CORE() do { \
    A512_32_MM(v0, v8); A512_32_MM(v1, v7); A512_32_MM(v2, v6); A512_32_MM(v3, v11); \
    A512_32_MM(v4, v10); A512_32_MM(v5, v9); A512_32_MM(v0, v1); A512_32_MM(v2, v5); \
    A512_32_MM(v3, v4); A512_32_MM(v6, v9); A512_32_MM(v7, v8); A512_32_MM(v10, v11); \
    A512_32_MM(v0, v2); A512_32_MM(v1, v6); A512_32_MM(v5, v10); A512_32_MM(v9, v11); \
    A512_32_MM(v0, v3); A512_32_MM(v1, v2); A512_32_MM(v4, v6); A512_32_MM(v5, v7); \
    A512_32_MM(v8, v11); A512_32_MM(v9, v10); A512_32_MM(v1, v4); A512_32_MM(v3, v5); \
    A512_32_MM(v6, v8); A512_32_MM(v7, v10); A512_32_MM(v1, v3); A512_32_MM(v2, v5); \
    A512_32_MM(v6, v9); A512_32_MM(v8, v10); A512_32_MM(v2, v3); A512_32_MM(v4, v5); \
    A512_32_MM(v6, v7); A512_32_MM(v8, v9); A512_32_MM(v4, v6); A512_32_MM(v5, v7); \
    A512_32_MM(v3, v4); A512_32_MM(v5, v6); A512_32_MM(v7, v8); \
    A532_12FA(A532_FLIP1); A532_12T(); A532_12D2(A512_32_MM); A532_12D2(A532_SU); \
    A532_12FB(A532_FLIP2); A532_12D1(A512_32_MM); A532_12T(); A532_12D1(A532_SU); A532_12D1(A532_SE); \
    A532_12FA(A532_FLIP3); A532_12D2(A512_32_MM); A532_12D2(A532_SE); A532_12T(); \
    A532_12D2(A532_SE); A532_12D2(A532_SH); \
    A532_12FB(A532_FLIP4); A532_12D1(A512_32_MM); A532_12D1(A532_SE); A532_12D1(A532_SE); A532_12T(); \
    A532_12D1(A532_SH); A532_12D1(A532_SQ); \
} while (0)
#define A532_SORT96_CORE() do { \
    A512_32_MM(v0, v5); A512_32_MM(v1, v3); A512_32_MM(v2, v4); A512_32_MM(v1, v2); \
    A512_32_MM(v3, v4); A512_32_MM(v0, v3); A512_32_MM(v2, v5); A512_32_MM(v0, v1); \
    A512_32_MM(v2, v3); A512_32_MM(v4, v5); A512_32_MM(v1, v2); A512_32_MM(v3, v4); \
    A532_6F(A532_FLIP1); A532_6T(); A532_6D1(A532_SU); \
    A532_6F(A532_FLIP2); A532_6D1(A532_SU); A532_6T(); A532_6D1(A532_SE); \
    A532_6F(A532_FLIP3); A532_6D1(A532_SE); A532_6D1(A532_SE); A532_6T(); A532_6D1(A532_SH); \
    A532_6F(A532_FLIP4); A532_6D1(A532_SE); A532_6D1(A532_SE); A532_6D1(A532_SH); A532_6T(); A532_6D1(A532_SQ); \
} while (0)
#define A532_6T() do { A532_T3(v0, v2, v4); A532_T3(v1, v3, v5); } while (0)
#define A532_6D1(OP) do { OP(v0, v1); OP(v2, v3); OP(v4, v5); } while (0)
#define A532_6F(F) do { F(v0, v5); F(v2, v3); F(v4, v1); } while (0)
#define A532_IDX3(i, ...) \
    const __m512i i##0 = _mm512_setr_epi32(__VA_ARGS__), i##1 = _mm512_or_si512(i##0, _mm512_set1_epi32(1))

/* n from 129 to 192, padded with the largest value in registers. */
TTSORT_NOINLINE static void A532_FN(sort_pad192)(A512_32_TY *x, long long n) {
    const __m512i tt_sw3 = _mm512_setr_epi32(11,10,9,8,15,14,13,12,3,2,1,0,7,6,5,4);
    const __m512i tt_sw4 = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    const __m512i inf = _mm512_set1_epi32(A512_32_INF);
    const uint64_t m = ~0ull >> (192 - n);
    const __mmask16 m8 = (__mmask16)m, m9 = (__mmask16)(m >> 16), m10 = (__mmask16)(m >> 32), m11 = (__mmask16)(m >> 48);
    A512_32_TY *const x9 = TT512_MPTR(x, 144, m9), *const x10 = TT512_MPTR(x, 160, m10), *const x11 = TT512_MPTR(x, 176, m11);
    __m512i v0 = LOAD512(x), v1 = LOAD512(x + 16), v2 = LOAD512(x + 32), v3 = LOAD512(x + 48);
    __m512i v4 = LOAD512(x + 64), v5 = LOAD512(x + 80), v6 = LOAD512(x + 96), v7 = LOAD512(x + 112);
    __m512i v8 = _mm512_mask_loadu_epi32(inf, m8, x + 128), v9 = _mm512_mask_loadu_epi32(inf, m9, x9);
    __m512i v10 = _mm512_mask_loadu_epi32(inf, m10, x10), v11 = _mm512_mask_loadu_epi32(inf, m11, x11), o0, o1, o2;
    A532_SORT192_CORE();
    A532_IDX3(a, 0,16,8,24,6,22,14,30,2,18,10,26,4,20,12,28);
    A532_IDX3(b, 4,20,12,28,0,16,8,24,6,22,14,30,2,18,10,26);
    A532_IDX3(c, 2,18,10,26,4,20,12,28,0,16,8,24,6,22,14,30);
    A532_PERM2(v0, v1, a0, a1); A532_PERM2(v4, v5, b0, b1); A532_PERM2(v8, v9, c0, c1);
    TT512_BLEND3(o0, v0, v4, v8, 0x0C, 0x30); TT512_BLEND3(o1, v4, v8, v0, 0x0C, 0x30); TT512_BLEND3(o2, v8, v0, v4, 0x0C, 0x30);
    STORE512(x, o0); STORE512(x + 16, o1); STORE512(x + 32, o2);
    TT512_BLEND3(o0, v1, v5, v9, 0x0C, 0x30); TT512_BLEND3(o1, v5, v9, v1, 0x0C, 0x30); TT512_BLEND3(o2, v9, v1, v5, 0x0C, 0x30);
    STORE512(x + 48, o0); STORE512(x + 64, o1); STORE512(x + 80, o2);
    A532_PERM2(v2, v3, a0, a1); A532_PERM2(v6, v7, b0, b1); A532_PERM2(v10, v11, c0, c1);
    TT512_BLEND3(o0, v2, v6, v10, 0x0C, 0x30); TT512_BLEND3(o1, v6, v10, v2, 0x0C, 0x30); TT512_BLEND3(o2, v10, v2, v6, 0x0C, 0x30);
    STORE512(x + 96, o0); STORE512(x + 112, o1); _mm512_mask_storeu_epi32(x + 128, m8, o2);
    TT512_BLEND3(o0, v3, v7, v11, 0x0C, 0x30); TT512_BLEND3(o1, v7, v11, v3, 0x0C, 0x30); TT512_BLEND3(o2, v11, v3, v7, 0x0C, 0x30);
    _mm512_mask_storeu_epi32(x9, m9, o0); _mm512_mask_storeu_epi32(x10, m10, o1); _mm512_mask_storeu_epi32(x11, m11, o2);
}

/* n from 65 to 96, padded with the largest value in registers. */
TTSORT_NOINLINE static void A532_FN(sort_pad96)(A512_32_TY *x, long long n) {
    const __m512i tt_sw3 = _mm512_setr_epi32(11,10,9,8,15,14,13,12,3,2,1,0,7,6,5,4);
    const __m512i tt_sw4 = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    const __m512i inf = _mm512_set1_epi32(A512_32_INF);
    const uint32_t m = ~0u >> (96 - n);
    const __mmask16 m4 = (__mmask16)m, m5 = (__mmask16)(m >> 16);
    A512_32_TY *const x5 = TT512_MPTR(x, 80, m5);
    __m512i v0 = LOAD512(x), v1 = LOAD512(x + 16), v2 = LOAD512(x + 32), v3 = LOAD512(x + 48);
    __m512i v4 = _mm512_mask_loadu_epi32(inf, m4, x + 64), v5 = _mm512_mask_loadu_epi32(inf, m5, x5), o0, o1, o2;
    A532_SORT96_CORE();
    A532_IDX3(a, 0,16,12,28,6,22,8,24,2,18,14,30,4,20,10,26);
    A532_IDX3(b, 10,26,0,16,12,28,6,22,8,24,2,18,14,30,4,20);
    A532_IDX3(c, 4,20,10,26,0,16,12,28,6,22,8,24,2,18,14,30);
    A532_PERM2(v0, v1, a0, a1); A532_PERM2(v2, v3, b0, b1); A532_PERM2(v4, v5, c0, c1);
    TT512_BLEND3(o0, v0, v2, v4, 0x92, 0x24); TT512_BLEND3(o1, v4, v0, v2, 0x92, 0x24); TT512_BLEND3(o2, v2, v4, v0, 0x92, 0x24);
    STORE512(x, o0); STORE512(x + 16, o1); STORE512(x + 32, o2);
    TT512_BLEND3(o0, v1, v3, v5, 0x92, 0x24); TT512_BLEND3(o1, v5, v1, v3, 0x92, 0x24); TT512_BLEND3(o2, v3, v5, v1, 0x92, 0x24);
    STORE512(x + 48, o0); _mm512_mask_storeu_epi32(x + 64, m4, o1); _mm512_mask_storeu_epi32(x5, m5, o2);
}
#undef A532_T3
#undef A532_12T
#undef A532_12D1
#undef A532_12D2
#undef A532_12FA
#undef A532_12FB
#undef A532_SE
#undef A532_SU
#undef A532_SQ
#undef A532_SH
#undef A532_SORT192_CORE
#undef A532_SORT96_CORE
#undef A532_6T
#undef A532_6D1
#undef A532_6F
#undef A532_IDX3

/* n from 193 to 255, padded with the largest value in registers. */
TTSORT_NOINLINE static void A532_FN(sort_pad256)(A512_32_TY *x, long long n) {
    A532_SORT_IDX(0);
    const __m512i inf = _mm512_set1_epi32(A512_32_INF);
    const __mmask16 m8 = tt512_mask16(n - 128), m9 = tt512_mask16(n - 144), m10 = tt512_mask16(n - 160), m11 = tt512_mask16(n - 176);
    const __mmask16 m12 = tt512_mask16(n - 192), m13 = tt512_mask16(n - 208), m14 = tt512_mask16(n - 224), m15 = tt512_mask16(n - 240);
    __m512i v0 = LOAD512(x + 0), v1 = LOAD512(x + 16), v2 = LOAD512(x + 32), v3 = LOAD512(x + 48);
    __m512i v4 = LOAD512(x + 64), v5 = LOAD512(x + 80), v6 = LOAD512(x + 96), v7 = LOAD512(x + 112);
    __m512i v8 = _mm512_mask_loadu_epi32(inf, m8, x + 128);
    __m512i v9 = _mm512_mask_loadu_epi32(inf, m9, TT512_MPTR(x, 144, m9));
    __m512i v10 = _mm512_mask_loadu_epi32(inf, m10, TT512_MPTR(x, 160, m10));
    __m512i v11 = _mm512_mask_loadu_epi32(inf, m11, TT512_MPTR(x, 176, m11));
    __m512i v12 = _mm512_mask_loadu_epi32(inf, m12, TT512_MPTR(x, 192, m12));
    __m512i v13 = _mm512_mask_loadu_epi32(inf, m13, TT512_MPTR(x, 208, m13));
    __m512i v14 = _mm512_mask_loadu_epi32(inf, m14, TT512_MPTR(x, 224, m14));
    __m512i v15 = _mm512_mask_loadu_epi32(inf, m15, TT512_MPTR(x, 240, m15));
    A532_SORT256_CORE();
    A532_16D8(A532_PX);
    STORE512(x + 0, v0); STORE512(x + 16, v1); STORE512(x + 32, v2); STORE512(x + 48, v3);
    STORE512(x + 64, v4); STORE512(x + 80, v5); STORE512(x + 96, v6); STORE512(x + 112, v7);
    _mm512_mask_storeu_epi32(x + 128, m8, v8);
    _mm512_mask_storeu_epi32(TT512_MPTR(x, 144, m9), m9, v9);
    _mm512_mask_storeu_epi32(TT512_MPTR(x, 160, m10), m10, v10);
    _mm512_mask_storeu_epi32(TT512_MPTR(x, 176, m11), m11, v11);
    _mm512_mask_storeu_epi32(TT512_MPTR(x, 192, m12), m12, v12);
    _mm512_mask_storeu_epi32(TT512_MPTR(x, 208, m13), m13, v13);
    _mm512_mask_storeu_epi32(TT512_MPTR(x, 224, m14), m14, v14);
    _mm512_mask_storeu_epi32(TT512_MPTR(x, 240, m15), m15, v15);
}

TTSORT_NOINLINE static void A532_FN(vtail_masked)(A512_32_TY *x, long long n) {
    A532_VIDX(0);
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
        A532_VPAIR(v0, v1);
        STORE512(x, v0);
        _mm512_mask_storeu_epi32(x + 16, m1, v1);
        return;
    }
    if (n <= 64) {
        __mmask16 m2 = tt512_mask16(n - 32), m3 = tt512_mask16(n - 48);
        __m512i v0 = LOAD512(x), v1 = LOAD512(x + 16);
        __m512i v2 = _mm512_mask_loadu_epi32(inf, m2, x + 32);
        __m512i v3 = _mm512_mask_loadu_epi32(inf, m3, TT512_MPTR(x, 48, m3));
        A512_32_MM(v0, v2); A512_32_MM(v1, v3);
        A512_32_MM(v0, v1); A512_32_MM(v2, v3);
        A532_VPAIR(v0, v1); A532_VPAIR(v2, v3);
        STORE512(x, v0); STORE512(x + 16, v1);
        _mm512_mask_storeu_epi32(x + 32, m2, v2);
        _mm512_mask_storeu_epi32(TT512_MPTR(x, 48, m3), m3, v3);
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
    A532_VPAIR(v0, v1); A532_VPAIR(v2, v3);
    A532_VPAIR(v4, v5); A532_VPAIR(v6, v7);
    STORE512(x,      v0); STORE512(x + 16, v1);
    STORE512(x + 32, v2); STORE512(x + 48, v3);
    _mm512_mask_storeu_epi32(x + 64,                 m4, v4);
    _mm512_mask_storeu_epi32(TT512_MPTR(x, 80, m5),  m5, v5);
    _mm512_mask_storeu_epi32(TT512_MPTR(x, 96, m6),  m6, v6);
    _mm512_mask_storeu_epi32(TT512_MPTR(x, 112, m7), m7, v7);
}

/* Column merges with registers kept in split form.
 *
 * After the vertical sort each of the 16 lanes holds a sorted column of M rows. Rounds 1
 * to 4 merge columns pairwise into runs of 2M, 4M, 8M and 16M with bitonic merges. A
 * stage compares elements whose positions differ in one index bit. It is vertical when
 * that bit selects the register and needs shuffles when it selects the lane.
 *
 * Each round opens by comparing row k with row M-1-k, lanes mirrored. The minima go to
 * whichever row of the pair has row bit (round - 1) clear. That trades the column bit
 * being merged for one row bit and costs one shuffle per two registers. The traded row
 * bits are the last to be compared, so the closing stages of a round bring them back out
 * with one register-pair split each. Every compare-exchange works on two registers, and
 * the last permute of round 4 also transposes.
 *
 * Lane index bits are merged in the order 1, 0, 3, 2, which keeps the splits of the first
 * two rounds and most of the later ones inside 128-bit lanes. */
#define A532_CLOSE1(a, b) A532_XU(a, b)
#define A532_CLOSE2(a, b) do { A532_XU(a, b); A532_XE(a, b); } while (0)
#define A532_CLOSE3(a, b) do { A532_XE(a, b); A532_XE(a, b); A532_XH(a, b); } while (0)
#define A532_CLOSE4(a, b) do { \
    A512_32_MM(a, b); A532_XE(a, b); A532_XE(a, b); A532_XH(a, b); A532_XQ(a, b); \
    A532_PERM2(a, b, tt_ix0, tt_ix1); \
} while (0)

/* Round 1 opening: mirror, then row bits m-1 to m-3. */
TTSORT_NOINLINE static void A532_FN(fin_open1)(const A512_32_TY *x, A512_32_TY *dst, long long M) {
    const long long P = M >> 3, s = 16 * P;
    for (long long i = 0; i < P; i += 2) {
        const A512_32_TY *p = x + 16 * i, *q = x + 16 * (P - 1 - i);
        A512_32_TY *dp = dst + 16 * i, *dq = dst + 16 * (P - 1 - i);
        __m512i a0 = LOAD512(p), a1 = LOAD512(p + s), a2 = LOAD512(p + 2 * s), a3 = LOAD512(p + 3 * s);
        __m512i a4 = LOAD512(p + 4 * s), a5 = LOAD512(p + 5 * s), a6 = LOAD512(p + 6 * s), a7 = LOAD512(p + 7 * s);
        __m512i b0 = LOAD512(q), b1 = LOAD512(q + s), b2 = LOAD512(q + 2 * s), b3 = LOAD512(q + 3 * s);
        __m512i b4 = LOAD512(q + 4 * s), b5 = LOAD512(q + 5 * s), b6 = LOAD512(q + 6 * s), b7 = LOAD512(q + 7 * s);
        A532_FLIP1(a0, b7); A532_FLIP1(a1, b6); A532_FLIP1(a2, b5); A532_FLIP1(a3, b4);
        A532_FLIP1(a4, b3); A532_FLIP1(a5, b2); A532_FLIP1(a6, b1); A532_FLIP1(a7, b0);
        A512_32_MM(a0, a4); A512_32_MM(a1, a5); A512_32_MM(a2, a6); A512_32_MM(a3, a7);
        A512_32_MM(a0, a2); A512_32_MM(a1, a3); A512_32_MM(a4, a6); A512_32_MM(a5, a7);
        A512_32_MM(a0, a1); A512_32_MM(a2, a3); A512_32_MM(a4, a5); A512_32_MM(a6, a7);
        STORE512(dp, a0); STORE512(dp + s, a1); STORE512(dp + 2 * s, a2); STORE512(dp + 3 * s, a3);
        STORE512(dp + 4 * s, a4); STORE512(dp + 5 * s, a5); STORE512(dp + 6 * s, a6); STORE512(dp + 7 * s, a7);
        A512_32_MM(b0, b4); A512_32_MM(b1, b5); A512_32_MM(b2, b6); A512_32_MM(b3, b7);
        A512_32_MM(b0, b2); A512_32_MM(b1, b3); A512_32_MM(b4, b6); A512_32_MM(b5, b7);
        A512_32_MM(b0, b1); A512_32_MM(b2, b3); A512_32_MM(b4, b5); A512_32_MM(b6, b7);
        STORE512(dq, b0); STORE512(dq + s, b1); STORE512(dq + 2 * s, b2); STORE512(dq + 3 * s, b3);
        STORE512(dq + 4 * s, b4); STORE512(dq + 5 * s, b5); STORE512(dq + 6 * s, b6); STORE512(dq + 7 * s, b7);
    }
}

/* Round 2 opening: mirror, column bit 0, then row bits m-1 and m-2. */
TTSORT_NOINLINE static void A532_FN(fin_open2)(const A512_32_TY *x, A512_32_TY *dst, long long M) {
    const long long P = M >> 2, s = 16 * P;
    for (long long i = 0; i < P; i += 4) {
        const A512_32_TY *p = x + 16 * i, *q = x + 16 * (P - 2 - i);
        A512_32_TY *dp = dst + 16 * i, *dq = dst + 16 * (P - 2 - i);
        __m512i a0 = LOAD512(p), a1 = LOAD512(p + 16), a2 = LOAD512(p + s), a3 = LOAD512(p + s + 16);
        __m512i a4 = LOAD512(p + 2 * s), a5 = LOAD512(p + 2 * s + 16), a6 = LOAD512(p + 3 * s), a7 = LOAD512(p + 3 * s + 16);
        __m512i b0 = LOAD512(q), b1 = LOAD512(q + 16), b2 = LOAD512(q + s), b3 = LOAD512(q + s + 16);
        __m512i b4 = LOAD512(q + 2 * s), b5 = LOAD512(q + 2 * s + 16), b6 = LOAD512(q + 3 * s), b7 = LOAD512(q + 3 * s + 16);
        A532_FLIP2(a0, b7); A532_FLIP2(a1, b6); A532_FLIP2(a2, b5); A532_FLIP2(a3, b4);
        A532_FLIP2(a4, b3); A532_FLIP2(a5, b2); A532_FLIP2(a6, b1); A532_FLIP2(a7, b0);
        A512_32_MM(a0, a1); A512_32_MM(a2, a3); A512_32_MM(a4, a5); A512_32_MM(a6, a7);
        A512_32_MM(a0, a4); A512_32_MM(a1, a5); A512_32_MM(a2, a6); A512_32_MM(a3, a7);
        A512_32_MM(a0, a2); A512_32_MM(a1, a3); A512_32_MM(a4, a6); A512_32_MM(a5, a7);
        STORE512(dp, a0); STORE512(dp + 16, a1); STORE512(dp + s, a2); STORE512(dp + s + 16, a3);
        STORE512(dp + 2 * s, a4); STORE512(dp + 2 * s + 16, a5); STORE512(dp + 3 * s, a6); STORE512(dp + 3 * s + 16, a7);
        A512_32_MM(b0, b1); A512_32_MM(b2, b3); A512_32_MM(b4, b5); A512_32_MM(b6, b7);
        A512_32_MM(b0, b4); A512_32_MM(b1, b5); A512_32_MM(b2, b6); A512_32_MM(b3, b7);
        A512_32_MM(b0, b2); A512_32_MM(b1, b3); A512_32_MM(b4, b6); A512_32_MM(b5, b7);
        STORE512(dq, b0); STORE512(dq + 16, b1); STORE512(dq + s, b2); STORE512(dq + s + 16, b3);
        STORE512(dq + 2 * s, b4); STORE512(dq + 2 * s + 16, b5); STORE512(dq + 3 * s, b6); STORE512(dq + 3 * s + 16, b7);
    }
}

/* Round 3 opening: mirror, column bits 1 and 0, then row bit m-1. */
TTSORT_NOINLINE static void A532_FN(fin_open3)(const A512_32_TY *x, A512_32_TY *dst, long long M) {
    const long long P = M >> 1, s = 16 * P;
    const __m512i tt_sw3 = _mm512_setr_epi32(11,10,9,8,15,14,13,12,3,2,1,0,7,6,5,4);
    for (long long i = 0; i < P; i += 8) {
        const A512_32_TY *p = x + 16 * i, *q = x + 16 * (P - 4 - i);
        A512_32_TY *dp = dst + 16 * i, *dq = dst + 16 * (P - 4 - i);
        __m512i a0 = LOAD512(p), a1 = LOAD512(p + 16), a2 = LOAD512(p + 32), a3 = LOAD512(p + 48);
        __m512i a4 = LOAD512(p + s), a5 = LOAD512(p + s + 16), a6 = LOAD512(p + s + 32), a7 = LOAD512(p + s + 48);
        __m512i b0 = LOAD512(q), b1 = LOAD512(q + 16), b2 = LOAD512(q + 32), b3 = LOAD512(q + 48);
        __m512i b4 = LOAD512(q + s), b5 = LOAD512(q + s + 16), b6 = LOAD512(q + s + 32), b7 = LOAD512(q + s + 48);
        A532_FLIP3(a0, b7); A532_FLIP3(a1, b6); A532_FLIP3(a2, b5); A532_FLIP3(a3, b4);
        A532_FLIP3(a4, b3); A532_FLIP3(a5, b2); A532_FLIP3(a6, b1); A532_FLIP3(a7, b0);
        A512_32_MM(a0, a2); A512_32_MM(a1, a3); A512_32_MM(a4, a6); A512_32_MM(a5, a7);
        A512_32_MM(a0, a1); A512_32_MM(a2, a3); A512_32_MM(a4, a5); A512_32_MM(a6, a7);
        A512_32_MM(a0, a4); A512_32_MM(a1, a5); A512_32_MM(a2, a6); A512_32_MM(a3, a7);
        STORE512(dp, a0); STORE512(dp + 16, a1); STORE512(dp + 32, a2); STORE512(dp + 48, a3);
        STORE512(dp + s, a4); STORE512(dp + s + 16, a5); STORE512(dp + s + 32, a6); STORE512(dp + s + 48, a7);
        A512_32_MM(b0, b2); A512_32_MM(b1, b3); A512_32_MM(b4, b6); A512_32_MM(b5, b7);
        A512_32_MM(b0, b1); A512_32_MM(b2, b3); A512_32_MM(b4, b5); A512_32_MM(b6, b7);
        A512_32_MM(b0, b4); A512_32_MM(b1, b5); A512_32_MM(b2, b6); A512_32_MM(b3, b7);
        STORE512(dq, b0); STORE512(dq + 16, b1); STORE512(dq + 32, b2); STORE512(dq + 48, b3);
        STORE512(dq + s, b4); STORE512(dq + s + 16, b5); STORE512(dq + s + 32, b6); STORE512(dq + s + 48, b7);
    }
}

/* Round 4 opening: mirror, then column bits 2, 1 and 0. */
TTSORT_NOINLINE static void A532_FN(fin_open4)(const A512_32_TY *x, A512_32_TY *dst, long long M) {
    const long long P = M;
    const __m512i tt_sw4 = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    for (long long i = 0; i < P; i += 16) {
        const A512_32_TY *p = x + 16 * i, *q = x + 16 * (P - 8 - i);
        A512_32_TY *dp = dst + 16 * i, *dq = dst + 16 * (P - 8 - i);
        __m512i a0 = LOAD512(p), a1 = LOAD512(p + 16), a2 = LOAD512(p + 32), a3 = LOAD512(p + 48);
        __m512i a4 = LOAD512(p + 64), a5 = LOAD512(p + 80), a6 = LOAD512(p + 96), a7 = LOAD512(p + 112);
        __m512i b0 = LOAD512(q), b1 = LOAD512(q + 16), b2 = LOAD512(q + 32), b3 = LOAD512(q + 48);
        __m512i b4 = LOAD512(q + 64), b5 = LOAD512(q + 80), b6 = LOAD512(q + 96), b7 = LOAD512(q + 112);
        A532_FLIP4(a0, b7); A532_FLIP4(a1, b6); A532_FLIP4(a2, b5); A532_FLIP4(a3, b4);
        A532_FLIP4(a4, b3); A532_FLIP4(a5, b2); A532_FLIP4(a6, b1); A532_FLIP4(a7, b0);
        A512_32_MM(a0, a4); A512_32_MM(a1, a5); A512_32_MM(a2, a6); A512_32_MM(a3, a7);
        A512_32_MM(a0, a2); A512_32_MM(a1, a3); A512_32_MM(a4, a6); A512_32_MM(a5, a7);
        A512_32_MM(a0, a1); A512_32_MM(a2, a3); A512_32_MM(a4, a5); A512_32_MM(a6, a7);
        STORE512(dp, a0); STORE512(dp + 16, a1); STORE512(dp + 32, a2); STORE512(dp + 48, a3);
        STORE512(dp + 64, a4); STORE512(dp + 80, a5); STORE512(dp + 96, a6); STORE512(dp + 112, a7);
        A512_32_MM(b0, b4); A512_32_MM(b1, b5); A512_32_MM(b2, b6); A512_32_MM(b3, b7);
        A512_32_MM(b0, b2); A512_32_MM(b1, b3); A512_32_MM(b4, b6); A512_32_MM(b5, b7);
        A512_32_MM(b0, b1); A512_32_MM(b2, b3); A512_32_MM(b4, b5); A512_32_MM(b6, b7);
        STORE512(dq, b0); STORE512(dq + 16, b1); STORE512(dq + 32, b2); STORE512(dq + 48, b3);
        STORE512(dq + 64, b4); STORE512(dq + 80, b5); STORE512(dq + 96, b6); STORE512(dq + 112, b7);
    }
}

/* Rounds 1 to 3: finish groups of g = B >> LS registers that lie 1 << LS rows apart. */
#define A532_DEF_CLOSE(NAME, CL, LS) \
TTSORT_NOINLINE static void A532_FN(NAME)(A512_32_TY *x, long long B) { \
    const long long s = 16LL << (LS), g = B >> (LS); \
    for (long long e = 0; e < s; e += 16) { \
        A512_32_TY *p = x + e; \
        if (g == 4) { \
            __m512i a0 = LOAD512(p), a1 = LOAD512(p + s), a2 = LOAD512(p + 2 * s), a3 = LOAD512(p + 3 * s); \
            A512_32_MM(a0, a2); A512_32_MM(a1, a3); \
            A512_32_MM(a0, a1); A512_32_MM(a2, a3); \
            CL(a0, a1); CL(a2, a3); \
            STORE512(p, a0); STORE512(p + s, a1); STORE512(p + 2 * s, a2); STORE512(p + 3 * s, a3); \
        } else if (g == 8) { \
            __m512i a0 = LOAD512(p), a1 = LOAD512(p + s), a2 = LOAD512(p + 2 * s), a3 = LOAD512(p + 3 * s); \
            __m512i a4 = LOAD512(p + 4 * s), a5 = LOAD512(p + 5 * s), a6 = LOAD512(p + 6 * s), a7 = LOAD512(p + 7 * s); \
            A512_32_MM(a0, a4); A512_32_MM(a1, a5); A512_32_MM(a2, a6); A512_32_MM(a3, a7); \
            A512_32_MM(a0, a2); A512_32_MM(a1, a3); A512_32_MM(a4, a6); A512_32_MM(a5, a7); \
            A512_32_MM(a0, a1); A512_32_MM(a2, a3); A512_32_MM(a4, a5); A512_32_MM(a6, a7); \
            CL(a0, a1); CL(a2, a3); CL(a4, a5); CL(a6, a7); \
            STORE512(p, a0); STORE512(p + s, a1); STORE512(p + 2 * s, a2); STORE512(p + 3 * s, a3); \
            STORE512(p + 4 * s, a4); STORE512(p + 5 * s, a5); STORE512(p + 6 * s, a6); STORE512(p + 7 * s, a7); \
        } else { \
            __m512i a0 = LOAD512(p), a1 = LOAD512(p + s), a2 = LOAD512(p + 2 * s), a3 = LOAD512(p + 3 * s); \
            __m512i a4 = LOAD512(p + 4 * s), a5 = LOAD512(p + 5 * s), a6 = LOAD512(p + 6 * s), a7 = LOAD512(p + 7 * s); \
            __m512i a8 = LOAD512(p + 8 * s), a9 = LOAD512(p + 9 * s), a10 = LOAD512(p + 10 * s), a11 = LOAD512(p + 11 * s); \
            __m512i a12 = LOAD512(p + 12 * s), a13 = LOAD512(p + 13 * s), a14 = LOAD512(p + 14 * s), a15 = LOAD512(p + 15 * s); \
            A512_32_MM(a0, a8); A512_32_MM(a1, a9); A512_32_MM(a2, a10); A512_32_MM(a3, a11); \
            A512_32_MM(a4, a12); A512_32_MM(a5, a13); A512_32_MM(a6, a14); A512_32_MM(a7, a15); \
            A512_32_MM(a0, a4); A512_32_MM(a1, a5); A512_32_MM(a2, a6); A512_32_MM(a3, a7); \
            A512_32_MM(a0, a2); A512_32_MM(a1, a3); A512_32_MM(a4, a6); A512_32_MM(a5, a7); \
            A512_32_MM(a0, a1); A512_32_MM(a2, a3); A512_32_MM(a4, a5); A512_32_MM(a6, a7); \
            CL(a0, a1); CL(a2, a3); CL(a4, a5); CL(a6, a7); \
            STORE512(p, a0); STORE512(p + s, a1); STORE512(p + 2 * s, a2); STORE512(p + 3 * s, a3); \
            STORE512(p + 4 * s, a4); STORE512(p + 5 * s, a5); STORE512(p + 6 * s, a6); STORE512(p + 7 * s, a7); \
            A512_32_MM(a8, a12); A512_32_MM(a9, a13); A512_32_MM(a10, a14); A512_32_MM(a11, a15); \
            A512_32_MM(a8, a10); A512_32_MM(a9, a11); A512_32_MM(a12, a14); A512_32_MM(a13, a15); \
            A512_32_MM(a8, a9); A512_32_MM(a10, a11); A512_32_MM(a12, a13); A512_32_MM(a14, a15); \
            CL(a8, a9); CL(a10, a11); CL(a12, a13); CL(a14, a15); \
            STORE512(p + 8 * s, a8); STORE512(p + 9 * s, a9); STORE512(p + 10 * s, a10); STORE512(p + 11 * s, a11); \
            STORE512(p + 12 * s, a12); STORE512(p + 13 * s, a13); STORE512(p + 14 * s, a14); STORE512(p + 15 * s, a15); \
        } \
    } \
}
A532_DEF_CLOSE(fin_close1, A532_CLOSE1, 1)
A532_DEF_CLOSE(fin_close2, A532_CLOSE2, 2)
A532_DEF_CLOSE(fin_close3, A532_CLOSE3, 3)

/* Round 4: finish groups of g = B / 16 registers and write sorted 16-element segments.
 * Row 16*j + c holds segment j of column c. With out set, the segment goes to its sorted
 * place in out (M rows in total); otherwise rows stay put for tt512_permute_64B_inplace. */
TTSORT_NOINLINE static void A532_FN(fin_close4)(A512_32_TY *x, A512_32_TY *out, long long B,
                                                long long M, long long row, int down) {
    __m512i tt_ix0 = _mm512_setr_epi32(0,16,8,24,4,20,12,28,2,18,10,26,6,22,14,30);
    __m512i tt_ix1 = _mm512_setr_epi32(1,17,9,25,5,21,13,29,3,19,11,27,7,23,15,31);
    const __m512i tt_dx = _mm512_set1_epi32(-!!down & 30);
    tt_ix0 = _mm512_xor_si512(tt_ix0, tt_dx); tt_ix1 = _mm512_xor_si512(tt_ix1, tt_dx);
    const long long s = 256, g = B >> 4;
    long long step = s, col = 16;
    A512_32_TY *o = x;
    if (out) {
        step = 16; col = M; o = out + row;
        if (down) { step = -16; col = -M; o = out + 16 * M - 16 - row; }
    }
    /* Close a pair and store its two segments. */
    #define A532_PUT(j, a, b) do { \
        A532_CLOSE4(a, b); STORE512(o + (j) * step, a); STORE512(o + ((j) + 1) * step, b); \
    } while (0)
    /* Scratch rows are zeroed as soon as they are read. */
    #define A532_EAT(k) do { \
        if (out) for (long long tt_r = 0; tt_r < (k); tt_r++) STORE512(p + tt_r * s, _mm512_setzero_si512()); \
    } while (0)
    for (long long e = 0; e < s; e += 16, o += col) {
        A512_32_TY *p = x + e;
        if (g == 2) {
            __m512i a0 = LOAD512(p), a1 = LOAD512(p + s);
            A532_EAT(2);
            A532_PUT(0, a0, a1);
        } else if (g == 4) {
            __m512i a0 = LOAD512(p + 0 * s), a1 = LOAD512(p + 1 * s), a2 = LOAD512(p + 2 * s), a3 = LOAD512(p + 3 * s);
            A532_EAT(4);
            A512_32_MM(a0, a2); A512_32_MM(a1, a3);
            A532_PUT(0, a0, a1); A532_PUT(2, a2, a3);
        } else if (g == 8) {
            __m512i a0 = LOAD512(p + 0 * s), a1 = LOAD512(p + 1 * s), a2 = LOAD512(p + 2 * s), a3 = LOAD512(p + 3 * s);
            __m512i a4 = LOAD512(p + 4 * s), a5 = LOAD512(p + 5 * s), a6 = LOAD512(p + 6 * s), a7 = LOAD512(p + 7 * s);
            A532_EAT(8);
            A512_32_MM(a0, a4); A512_32_MM(a1, a5); A512_32_MM(a2, a6); A512_32_MM(a3, a7);
            A512_32_MM(a0, a2); A512_32_MM(a1, a3); A512_32_MM(a4, a6); A512_32_MM(a5, a7);
            A532_PUT(0, a0, a1); A532_PUT(2, a2, a3);
            A532_PUT(4, a4, a5); A532_PUT(6, a6, a7);
        } else {
            __m512i a0 = LOAD512(p + 0 * s), a1 = LOAD512(p + 1 * s), a2 = LOAD512(p + 2 * s), a3 = LOAD512(p + 3 * s);
            __m512i a4 = LOAD512(p + 4 * s), a5 = LOAD512(p + 5 * s), a6 = LOAD512(p + 6 * s), a7 = LOAD512(p + 7 * s);
            __m512i a8 = LOAD512(p + 8 * s), a9 = LOAD512(p + 9 * s), a10 = LOAD512(p + 10 * s), a11 = LOAD512(p + 11 * s);
            __m512i a12 = LOAD512(p + 12 * s), a13 = LOAD512(p + 13 * s), a14 = LOAD512(p + 14 * s), a15 = LOAD512(p + 15 * s);
            A532_EAT(16);
            A512_32_MM(a0, a8); A512_32_MM(a1, a9); A512_32_MM(a2, a10); A512_32_MM(a3, a11);
            A512_32_MM(a4, a12); A512_32_MM(a5, a13); A512_32_MM(a6, a14); A512_32_MM(a7, a15);
            A512_32_MM(a0, a4); A512_32_MM(a1, a5); A512_32_MM(a2, a6); A512_32_MM(a3, a7);
            A512_32_MM(a0, a2); A512_32_MM(a1, a3); A512_32_MM(a4, a6); A512_32_MM(a5, a7);
            A532_PUT(0, a0, a1); A532_PUT(2, a2, a3);
            A532_PUT(4, a4, a5); A532_PUT(6, a6, a7);
            A512_32_MM(a8, a12); A512_32_MM(a9, a13); A512_32_MM(a10, a14); A512_32_MM(a11, a15);
            A512_32_MM(a8, a10); A512_32_MM(a9, a11); A512_32_MM(a12, a14); A512_32_MM(a13, a15);
            A532_PUT(8, a8, a9); A532_PUT(10, a10, a11);
            A532_PUT(12, a12, a13); A532_PUT(14, a14, a15);
        }
    }
    #undef A532_PUT
    #undef A532_EAT
}

/* Vertical stages from row bit log2(B)-1 down to the closing kernel of the round. */
static void A532_FN(fin_rest)(A512_32_TY *x, A512_32_TY *out, long long B, int round,
                              long long M, long long row, int down) {
    long long g = B >> round;
    if (g <= 16) {
        if (round == 1)      A532_FN(fin_close1)(x, B);
        else if (round == 2) A532_FN(fin_close2)(x, B);
        else if (round == 3) A532_FN(fin_close3)(x, B);
        else                 A532_FN(fin_close4)(x, out, B, M, row, down);
        return;
    }
    int r = (g <= 64 || B >= 1024) ? 4 : 8;
    long long P = B >> ((r == 4) ? 2 : 3);
    if (r == 4) A532_FN(2stage_4)(x, 16 * P, 0);
    else        A532_FN(3stage_8_up)(x, 16 * P, 16 * P);
    for (int i = 0; i < r; i++) A532_FN(fin_rest)(x + 16 * P * i, out, P, round, M, row + P * i, down);
}

TTSORT_NOINLINE static void A532_FN(vpm_finish)(A512_32_TY *x, A512_32_TY *tmp, long long M, int down) {
    A512_32_TY *dst = tmp ? tmp : x, *out = tmp ? x : NULL;
    A532_FN(vpm_vsort)(x, M);
    A532_FN(fin_open1)(x, x, M);
    for (int i = 0; i < 8; i++) A532_FN(fin_rest)(x + 2 * M * i, NULL, M >> 3, 1, M, 0, 0);
    A532_FN(fin_open2)(x, x, M);
    for (int i = 0; i < 4; i++) A532_FN(fin_rest)(x + 4 * M * i, NULL, M >> 2, 2, M, 0, 0);
    A532_FN(fin_open3)(x, x, M);
    for (int i = 0; i < 2; i++) A532_FN(fin_rest)(x + 8 * M * i, NULL, M >> 1, 3, M, 0, 0);
    A532_FN(fin_open4)(x, dst, M);
    A532_FN(fin_rest)(dst, out, M, 4, M, 0, down);
#if TTSORT_MAX_STACK_BYTES < 32768
    if (!tmp) tt512_permute_64B_inplace((unsigned char *)x, M, 4, down);
#endif
}

#if TTSORT_MAX_STACK_BYTES >= 32768
/* Openings for M = 3R rows: the leading row digit is ternary and is resolved by a full
 * three-element sort; mirroring maps digit t to 2 - t and flips every lower bit. */
#define A532_S3(v0, v1, v2) do { A512_32_MM(v0, v2); A512_32_MM(v0, v1); A512_32_MM(v1, v2); } while (0)
/* Round 1: mirror, ternary digit, then row bit log2(R)-1. */
TTSORT_NOINLINE static void A532_FN(fin_open1_3x)(const A512_32_TY *x, A512_32_TY *dst, long long R) {
    const long long P = R >> 1, s = 16 * P;
    for (long long i = 0; i < P; i += 2) {
        const A512_32_TY *p = x + 16 * i, *q = x + 16 * (P - 1 - i);
        A512_32_TY *dp = dst + 16 * i, *dq = dst + 16 * (P - 1 - i);
        __m512i a0 = LOAD512(p), a1 = LOAD512(p + s), a2 = LOAD512(p + 2 * s), a3 = LOAD512(p + 3 * s);
        __m512i a4 = LOAD512(p + 4 * s), a5 = LOAD512(p + 5 * s);
        __m512i b0 = LOAD512(q), b1 = LOAD512(q + s), b2 = LOAD512(q + 2 * s), b3 = LOAD512(q + 3 * s);
        __m512i b4 = LOAD512(q + 4 * s), b5 = LOAD512(q + 5 * s);
        A532_FLIP1(a0, b5); A532_FLIP1(a1, b4); A532_FLIP1(a2, b3); A532_FLIP1(a3, b2);
        A532_FLIP1(a4, b1); A532_FLIP1(a5, b0);
        A532_S3(a0, a2, a4); A532_S3(a1, a3, a5);
        A512_32_MM(a0, a1); A512_32_MM(a2, a3); A512_32_MM(a4, a5);
        STORE512(dp, a0); STORE512(dp + s, a1); STORE512(dp + 2 * s, a2); STORE512(dp + 3 * s, a3);
        STORE512(dp + 4 * s, a4); STORE512(dp + 5 * s, a5);
        A532_S3(b0, b2, b4); A532_S3(b1, b3, b5);
        A512_32_MM(b0, b1); A512_32_MM(b2, b3); A512_32_MM(b4, b5);
        STORE512(dq, b0); STORE512(dq + s, b1); STORE512(dq + 2 * s, b2); STORE512(dq + 3 * s, b3);
        STORE512(dq + 4 * s, b4); STORE512(dq + 5 * s, b5);
    }
}

/* Round 2: mirror, column bit 0, then the ternary digit. */
TTSORT_NOINLINE static void A532_FN(fin_open2_3x)(const A512_32_TY *x, A512_32_TY *dst, long long R) {
    const long long P = R, s = 16 * P;
    for (long long i = 0; i < P; i += 4) {
        const A512_32_TY *p = x + 16 * i, *q = x + 16 * (P - 2 - i);
        A512_32_TY *dp = dst + 16 * i, *dq = dst + 16 * (P - 2 - i);
        __m512i a0 = LOAD512(p), a1 = LOAD512(p + 16), a2 = LOAD512(p + s), a3 = LOAD512(p + s + 16);
        __m512i a4 = LOAD512(p + 2 * s), a5 = LOAD512(p + 2 * s + 16);
        __m512i b0 = LOAD512(q), b1 = LOAD512(q + 16), b2 = LOAD512(q + s), b3 = LOAD512(q + s + 16);
        __m512i b4 = LOAD512(q + 2 * s), b5 = LOAD512(q + 2 * s + 16);
        A532_FLIP2(a0, b5); A532_FLIP2(a1, b4); A532_FLIP2(a2, b3); A532_FLIP2(a3, b2);
        A532_FLIP2(a4, b1); A532_FLIP2(a5, b0);
        A512_32_MM(a0, a1); A512_32_MM(a2, a3); A512_32_MM(a4, a5);
        A532_S3(a0, a2, a4);
        A532_S3(a1, a3, a5);
        STORE512(dp, a0); STORE512(dp + 16, a1); STORE512(dp + s, a2); STORE512(dp + s + 16, a3);
        STORE512(dp + 2 * s, a4); STORE512(dp + 2 * s + 16, a5);
        A512_32_MM(b0, b1); A512_32_MM(b2, b3); A512_32_MM(b4, b5);
        A532_S3(b0, b2, b4);
        A532_S3(b1, b3, b5);
        STORE512(dq, b0); STORE512(dq + 16, b1); STORE512(dq + s, b2); STORE512(dq + s + 16, b3);
        STORE512(dq + 2 * s, b4); STORE512(dq + 2 * s + 16, b5);
    }
}

/* Round 3: mirror, column bits 1 and 0, then the ternary digit. */
TTSORT_NOINLINE static void A532_FN(fin_open3_3x)(const A512_32_TY *x, A512_32_TY *dst, long long R) {
    const long long P = R, s = 16 * P;
    const __m512i tt_sw3 = _mm512_setr_epi32(11,10,9,8,15,14,13,12,3,2,1,0,7,6,5,4);
    for (long long i = 0; i < P; i += 8) {
        const A512_32_TY *p = x + 16 * i, *q = x + 16 * (P - 4 - i);
        A512_32_TY *dp = dst + 16 * i, *dq = dst + 16 * (P - 4 - i);
        __m512i a0 = LOAD512(p), a1 = LOAD512(p + 16), a2 = LOAD512(p + 32), a3 = LOAD512(p + 48);
        __m512i a4 = LOAD512(p + s), a5 = LOAD512(p + s + 16), a6 = LOAD512(p + s + 32), a7 = LOAD512(p + s + 48);
        __m512i a8 = LOAD512(p + 2 * s), a9 = LOAD512(p + 2 * s + 16), a10 = LOAD512(p + 2 * s + 32), a11 = LOAD512(p + 2 * s + 48);
        __m512i b0 = LOAD512(q), b1 = LOAD512(q + 16), b2 = LOAD512(q + 32), b3 = LOAD512(q + 48);
        __m512i b4 = LOAD512(q + s), b5 = LOAD512(q + s + 16), b6 = LOAD512(q + s + 32), b7 = LOAD512(q + s + 48);
        __m512i b8 = LOAD512(q + 2 * s), b9 = LOAD512(q + 2 * s + 16), b10 = LOAD512(q + 2 * s + 32), b11 = LOAD512(q + 2 * s + 48);
        A532_FLIP3(a0, b11); A532_FLIP3(a1, b10); A532_FLIP3(a2, b9); A532_FLIP3(a3, b8);
        A532_FLIP3(a4, b7); A532_FLIP3(a5, b6); A532_FLIP3(a6, b5); A532_FLIP3(a7, b4);
        A532_FLIP3(a8, b3); A532_FLIP3(a9, b2); A532_FLIP3(a10, b1); A532_FLIP3(a11, b0);
        A512_32_MM(a0, a2); A512_32_MM(a1, a3); A512_32_MM(a4, a6); A512_32_MM(a5, a7);
        A512_32_MM(a8, a10); A512_32_MM(a9, a11);
        A512_32_MM(a0, a1); A512_32_MM(a2, a3); A512_32_MM(a4, a5); A512_32_MM(a6, a7);
        A512_32_MM(a8, a9); A512_32_MM(a10, a11);
        A532_S3(a0, a4, a8);
        A532_S3(a1, a5, a9);
        A532_S3(a2, a6, a10);
        A532_S3(a3, a7, a11);
        STORE512(dp, a0); STORE512(dp + 16, a1); STORE512(dp + 32, a2); STORE512(dp + 48, a3);
        STORE512(dp + s, a4); STORE512(dp + s + 16, a5); STORE512(dp + s + 32, a6); STORE512(dp + s + 48, a7);
        STORE512(dp + 2 * s, a8); STORE512(dp + 2 * s + 16, a9); STORE512(dp + 2 * s + 32, a10); STORE512(dp + 2 * s + 48, a11);
        A512_32_MM(b0, b2); A512_32_MM(b1, b3); A512_32_MM(b4, b6); A512_32_MM(b5, b7);
        A512_32_MM(b8, b10); A512_32_MM(b9, b11);
        A512_32_MM(b0, b1); A512_32_MM(b2, b3); A512_32_MM(b4, b5); A512_32_MM(b6, b7);
        A512_32_MM(b8, b9); A512_32_MM(b10, b11);
        A532_S3(b0, b4, b8);
        A532_S3(b1, b5, b9);
        A532_S3(b2, b6, b10);
        A532_S3(b3, b7, b11);
        STORE512(dq, b0); STORE512(dq + 16, b1); STORE512(dq + 32, b2); STORE512(dq + 48, b3);
        STORE512(dq + s, b4); STORE512(dq + s + 16, b5); STORE512(dq + s + 32, b6); STORE512(dq + s + 48, b7);
        STORE512(dq + 2 * s, b8); STORE512(dq + 2 * s + 16, b9); STORE512(dq + 2 * s + 32, b10); STORE512(dq + 2 * s + 48, b11);
    }
}

TTSORT_NOINLINE static void A532_FN(vpm_finish_3x)(A512_32_TY *x, A512_32_TY *tmp, long long M, int down) {
    const long long R = 1LL << ttsort_ctz64((uint64_t)M), r = 16 * R;
    A532_FN(vpm_vsort)(x, M);
    A532_FN(fin_open1_3x)(x, x, R);
    for (int i = 0; i < 6; i++) A532_FN(fin_rest)(x + (r >> 1) * i, NULL, R >> 1, 1, M, 0, 0);
    A532_FN(fin_open2_3x)(x, x, R);
    for (int i = 0; i < 3; i++) A532_FN(fin_rest)(x + r * i, NULL, R, 2, M, 0, 0);
    A532_FN(fin_open3_3x)(x, x, R);
    for (int i = 0; i < 3; i++) A532_FN(fin_rest)(x + r * i, NULL, R, 3, M, 0, 0);
    A532_FN(fin_open4)(x, tmp, M);
    for (long long i = 0; i < r; i += 16) {
        __m512i a0 = LOAD512(tmp + i), a1 = LOAD512(tmp + r + i), a2 = LOAD512(tmp + 2 * r + i);
        A532_S3(a0, a1, a2);
        STORE512(tmp + i, a0); STORE512(tmp + r + i, a1); STORE512(tmp + 2 * r + i, a2);
    }
    for (int i = 0; i < 3; i++) A532_FN(fin_rest)(tmp + r * i, x, R, 4, M, R * i, down);
}
#undef A532_S3
#endif

#undef A532_CLOSE1
#undef A532_CLOSE2
#undef A532_CLOSE3
#undef A532_CLOSE4
#undef A532_DEF_CLOSE

#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void A532_FN(vpm_leaf_l1)(A512_32_TY *x, long long n, int down) {
    TTSORT_ALIGN64 A512_32_TY tmp[4096];
    A532_FN(vpm_finish)(x, tmp, n >> 4, down);
    TT512_WIPED(tmp, (size_t)n * sizeof *tmp);
    TTSORT_WIPE_OS();
}
TTSORT_NOINLINE static void A532_FN(vpm_leaf_l1_3x)(A512_32_TY *x, long long n, int down) {
    TTSORT_ALIGN64 A512_32_TY tmp[6144];
    A532_FN(vpm_finish_3x)(x, tmp, n >> 4, down);
    TT512_WIPED(tmp, (size_t)n * sizeof *tmp);
    TTSORT_WIPE_OS();
}
#endif

static int A532_FN(vpm_sort_3pow2)(A512_32_TY *x, long long n, int down) {
    /* On AVX-512, sort_3q2 with in-register sort_256 beats 48-vec VPM at N=768; VPM wins >= 1536. */
    if (n < 1536) return 0;
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 6144) { A532_FN(vpm_leaf_l1_3x)(x, n, down); return 1; }
#endif
    (void)x; (void)down;
    return 0;
}

TTSORT_NOINLINE static void A532_FN(V_32)(A512_32_TY *x, int down) {
    A532_VIDX(down);
    __m512i v0 = LOAD512(x), v1 = LOAD512(x + 16);
    if (!down) {
        A512_32_MM(v0, v1);
        A532_VPAIR(v0, v1);
        STORE512(x, v0); STORE512(x + 16, v1);
    } else {
        A512_32_MM(v1, v0);
        A532_VPAIR(v0, v1);
        STORE512(x, v0);
        STORE512(x + 16, v1);
    }
}

TTSORT_NOINLINE static void A532_FN(V_64)(A512_32_TY *x, int down) {
    A532_VIDX(down);
    __m512i v0 = LOAD512(x), v1 = LOAD512(x + 16), v2 = LOAD512(x + 32), v3 = LOAD512(x + 48);
    if (!down) {
        A512_32_MM(v0, v2); A512_32_MM(v1, v3); A512_32_MM(v0, v1); A512_32_MM(v2, v3);
        A532_VPAIR(v0, v1); A532_VPAIR(v2, v3);
        STORE512(x, v0); STORE512(x + 16, v1);
        STORE512(x + 32, v2); STORE512(x + 48, v3);
    } else {
        A512_32_MM(v2, v0); A512_32_MM(v3, v1); A512_32_MM(v1, v0); A512_32_MM(v3, v2);
        A532_VPAIR(v0, v1); A532_VPAIR(v2, v3);
        STORE512(x, v0); STORE512(x + 16, v1);
        STORE512(x + 32, v2); STORE512(x + 48, v3);
    }
}

TTSORT_NOINLINE static void A532_FN(V_128)(A512_32_TY *x, int down) {
    A532_VIDX(down);
    __m512i v0=LOAD512(x), v1=LOAD512(x+16), v2=LOAD512(x+32), v3=LOAD512(x+48);
    __m512i v4=LOAD512(x+64), v5=LOAD512(x+80), v6=LOAD512(x+96), v7=LOAD512(x+112);
    if (!down) {
        A532_VMERGE8_REG(v0,v1,v2,v3,v4,v5,v6,v7);
        A532_VPAIR(v0, v1); A532_VPAIR(v2, v3);
        A532_VPAIR(v4, v5); A532_VPAIR(v6, v7);
        STORE512(x, v0); STORE512(x+16, v1);
        STORE512(x+32, v2); STORE512(x+48, v3);
        STORE512(x+64, v4); STORE512(x+80, v5);
        STORE512(x+96, v6); STORE512(x+112, v7);
    } else {
        A512_32_MM(v4,v0); A512_32_MM(v5,v1); A512_32_MM(v6,v2); A512_32_MM(v7,v3);
        A512_32_MM(v2,v0); A512_32_MM(v3,v1); A512_32_MM(v6,v4); A512_32_MM(v7,v5);
        A512_32_MM(v1,v0); A512_32_MM(v3,v2); A512_32_MM(v5,v4); A512_32_MM(v7,v6);
        A532_VPAIR(v0, v1); A532_VPAIR(v2, v3);
        A532_VPAIR(v4, v5); A532_VPAIR(v6, v7);
        STORE512(x, v0); STORE512(x+16, v1);
        STORE512(x+32, v2); STORE512(x+48, v3);
        STORE512(x+64, v4); STORE512(x+80, v5);
        STORE512(x+96, v6); STORE512(x+112, v7);
    }
}

/* Vertical bitonic stages over the registers v0 to v15. */
#define A532_MM_DN(a, b) A512_32_MM(b, a)
#define A532_V16_TOP(OP) do { A532_16D8(OP); A532_16D4(OP); A532_16D2(OP); } while (0)

TTSORT_NOINLINE static void A532_FN(V_256)(A512_32_TY *x, int down) {
    A532_VIDX(down);
    __m512i v0 = LOAD512(x + 0), v1 = LOAD512(x + 16), v2 = LOAD512(x + 32), v3 = LOAD512(x + 48);
    __m512i v4 = LOAD512(x + 64), v5 = LOAD512(x + 80), v6 = LOAD512(x + 96), v7 = LOAD512(x + 112);
    __m512i v8 = LOAD512(x + 128), v9 = LOAD512(x + 144), v10 = LOAD512(x + 160), v11 = LOAD512(x + 176);
    __m512i v12 = LOAD512(x + 192), v13 = LOAD512(x + 208), v14 = LOAD512(x + 224), v15 = LOAD512(x + 240);
    if (!down) { A532_V16_TOP(A512_32_MM); A532_16D1(A512_32_MM); }
    else       { A532_V16_TOP(A532_MM_DN); A532_16D1(A532_MM_DN); }
    A532_16D1(A532_VPAIR);
    STORE512(x + 0, v0); STORE512(x + 16, v1); STORE512(x + 32, v2); STORE512(x + 48, v3);
    STORE512(x + 64, v4); STORE512(x + 80, v5); STORE512(x + 96, v6); STORE512(x + 112, v7);
    STORE512(x + 128, v8); STORE512(x + 144, v9); STORE512(x + 160, v10); STORE512(x + 176, v11);
    STORE512(x + 192, v12); STORE512(x + 208, v13); STORE512(x + 224, v14); STORE512(x + 240, v15);
}

/* Four vertical stages in one pass over 16 streams p apart. */
TTSORT_NOINLINE static void A532_FN(4stage_16)(A512_32_TY *x, long long p, int down) {
    for (long long i = 0; i < p; i += 16) {
        A512_32_TY *q = x + i;
        __m512i v0 = LOAD512(q + 0 * p), v1 = LOAD512(q + 1 * p), v2 = LOAD512(q + 2 * p), v3 = LOAD512(q + 3 * p);
        __m512i v4 = LOAD512(q + 4 * p), v5 = LOAD512(q + 5 * p), v6 = LOAD512(q + 6 * p), v7 = LOAD512(q + 7 * p);
        __m512i v8 = LOAD512(q + 8 * p), v9 = LOAD512(q + 9 * p), v10 = LOAD512(q + 10 * p), v11 = LOAD512(q + 11 * p);
        __m512i v12 = LOAD512(q + 12 * p), v13 = LOAD512(q + 13 * p), v14 = LOAD512(q + 14 * p), v15 = LOAD512(q + 15 * p);
        if (!down) { A532_V16_TOP(A512_32_MM); A532_16D1(A512_32_MM); }
        else       { A532_V16_TOP(A532_MM_DN); A532_16D1(A532_MM_DN); }
        STORE512(q + 0 * p, v0); STORE512(q + 1 * p, v1); STORE512(q + 2 * p, v2); STORE512(q + 3 * p, v3);
        STORE512(q + 4 * p, v4); STORE512(q + 5 * p, v5); STORE512(q + 6 * p, v6); STORE512(q + 7 * p, v7);
        STORE512(q + 8 * p, v8); STORE512(q + 9 * p, v9); STORE512(q + 10 * p, v10); STORE512(q + 11 * p, v11);
        STORE512(q + 12 * p, v12); STORE512(q + 13 * p, v13); STORE512(q + 14 * p, v14); STORE512(q + 15 * p, v15);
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
    if (n == 256) { A532_FN(V_256)(x, down); return; }
    if (n == 512) {
        A532_FN(2stage_4)(x, 128, down);
        for (int i = 0; i < 4; i++) A532_FN(V_128)(x + 128 * i, down);
        return;
    }
    /* Stages of the next pass by log2(n / 256); three each above the table. A pass outside the
     * L1 cache costs about the same for one to three stages. */
    static const unsigned char tt_plan[8] = {0, 2, 2, 3, 4, 1, 2, 3};
    const int lg = ttsort_ctz64((uint64_t)n / 256), st = (lg < 8) ? tt_plan[lg] : 3, r = 1 << st;
    const long long p = n >> st;
    if (st == 1)      A532_FN(1stage_2)(x, p, down);
    else if (st == 2) A532_FN(2stage_4)(x, p, down);
    else if (st == 4) A532_FN(4stage_16)(x, p, down);
    else if (!down)   A532_FN(3stage_8_up)(x, p, p);
    else              A532_FN(3stage_8_down)(x, p);
    for (int i = 0; i < r; i++) A532_FN(V_pow2)(x + p * i, p, down);
}

/* One operation over the pairs (k, k + d) of the registers v0 to v7. */
#define A532_GD4(OP, v) do { OP(v##0, v##4); OP(v##1, v##5); OP(v##2, v##6); OP(v##3, v##7); } while (0)
#define A532_GD2(OP, v) do { OP(v##0, v##2); OP(v##1, v##3); OP(v##4, v##6); OP(v##5, v##7); } while (0)
#define A532_GD1(OP, v) do { OP(v##0, v##1); OP(v##2, v##3); OP(v##4, v##5); OP(v##6, v##7); } while (0)
/* Load or store rows r + (0 or s2) + (0 or s1) + (0 or s0) as v0 to v7. */
#define A532_LDG(v, p, r, s2, s1, s0) do { \
    v##0 = LOAD512((p) + 16 * (r)); v##1 = LOAD512((p) + 16 * ((r) + (s0))); \
    v##2 = LOAD512((p) + 16 * ((r) + (s1))); v##3 = LOAD512((p) + 16 * ((r) + (s1) + (s0))); \
    v##4 = LOAD512((p) + 16 * ((r) + (s2))); v##5 = LOAD512((p) + 16 * ((r) + (s2) + (s0))); \
    v##6 = LOAD512((p) + 16 * ((r) + (s2) + (s1))); v##7 = LOAD512((p) + 16 * ((r) + (s2) + (s1) + (s0))); \
} while (0)
#define A532_STG(v, p, r, s2, s1, s0) do { \
    STORE512((p) + 16 * (r), v##0); STORE512((p) + 16 * ((r) + (s0)), v##1); \
    STORE512((p) + 16 * ((r) + (s1)), v##2); STORE512((p) + 16 * ((r) + (s1) + (s0)), v##3); \
    STORE512((p) + 16 * ((r) + (s2)), v##4); STORE512((p) + 16 * ((r) + (s2) + (s0)), v##5); \
    STORE512((p) + 16 * ((r) + (s2) + (s1)), v##6); STORE512((p) + 16 * ((r) + (s2) + (s1) + (s0)), v##7); \
} while (0)

/* Column merges for M = 32 rows. The rounds are those of the kernels above, cut into passes so
 * that each one covers four index bits with 16 registers, mirroring included: a pass runs from
 * the middle of one round into the next. a and b hold rows that mirror onto each other. */
/* Round 1: mirror, row bits 4 to 2. */
TTSORT_NOINLINE static void A532_FN(m32_a)(A512_32_TY *x) {
    __m512i a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
    for (int g = 0; g < 2; g++) {
        A532_LDG(a, x, 2 * g, 16, 8, 4); A532_LDG(b, x, 3 - 2 * g, 16, 8, 4);
        A532_FLIP1(a0, b7); A532_FLIP1(a1, b6); A532_FLIP1(a2, b5); A532_FLIP1(a3, b4);
        A532_FLIP1(a4, b3); A532_FLIP1(a5, b2); A532_FLIP1(a6, b1); A532_FLIP1(a7, b0);
        A532_GD4(A512_32_MM, a); A532_GD4(A512_32_MM, b);
        A532_GD2(A512_32_MM, a); A532_GD2(A512_32_MM, b);
        A532_GD1(A512_32_MM, a); A532_GD1(A512_32_MM, b);
        A532_STG(a, x, 2 * g, 16, 8, 4); A532_STG(b, x, 3 - 2 * g, 16, 8, 4);
    }
}

/* Round 1: row bits 1 and 0. Round 2: mirror, column bit 0, row bit 4. */
TTSORT_NOINLINE static void A532_FN(m32_b)(A512_32_TY *x) {
    __m512i a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
    for (int g = 0; g < 2; g++) {
        A532_LDG(a, x, 4 * g, 16, 2, 1); A532_LDG(b, x, 12 - 4 * g, 16, 2, 1);
        A532_GD2(A512_32_MM, a); A532_GD2(A512_32_MM, b);
        A532_GD2(A532_XU, a); A532_GD2(A532_XU, b);
        A532_FLIP2(a0, b7); A532_FLIP2(a1, b6); A532_FLIP2(a4, b3); A532_FLIP2(a5, b2);
        A532_FLIP2(b0, a7); A532_FLIP2(b1, a6); A532_FLIP2(b4, a3); A532_FLIP2(b5, a2);
        A532_GD1(A512_32_MM, a); A532_GD1(A512_32_MM, b);
        A532_GD4(A512_32_MM, a); A532_GD4(A512_32_MM, b);
        A532_STG(a, x, 4 * g, 16, 2, 1); A532_STG(b, x, 12 - 4 * g, 16, 2, 1);
    }
}

/* Round 2: row bits 3 to 0. Round 3: mirror, column bit 1. */
TTSORT_NOINLINE static void A532_FN(m32_c)(A512_32_TY *x) {
    const __m512i tt_sw3 = _mm512_setr_epi32(11,10,9,8,15,14,13,12,3,2,1,0,7,6,5,4);
    __m512i a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
    for (int g = 0; g < 2; g++) {
        A532_LDG(a, x, g, 8, 4, 2); A532_LDG(b, x, 17 - g, 8, 4, 2);
        A532_GD4(A512_32_MM, a); A532_GD4(A512_32_MM, b);
        A532_GD2(A512_32_MM, a); A532_GD2(A512_32_MM, b);
        A532_GD2(A532_XU, a); A532_GD2(A532_XU, b);
        A532_GD2(A532_XE, a); A532_GD2(A532_XE, b);
        A532_FLIP3(a0, b7); A532_FLIP3(a1, b6); A532_FLIP3(a4, b3); A532_FLIP3(a5, b2);
        A532_FLIP3(b0, a7); A532_FLIP3(b1, a6); A532_FLIP3(b4, a3); A532_FLIP3(b5, a2);
        A532_GD1(A512_32_MM, a); A532_GD1(A512_32_MM, b);
        A532_STG(a, x, g, 8, 4, 2); A532_STG(b, x, 17 - g, 8, 4, 2);
    }
}

/* Round 3: column bit 0, row bits 4 to 0. Round 4: mirror. The stores exchange row bits 4 and 3,
 * so that the last pass reads and writes whole blocks of 16 rows in place. With down set they
 * also reverse the order of the two blocks. */
TTSORT_NOINLINE static void A532_FN(m32_d)(A512_32_TY *x, int down) {
    const long long h = down ? -16 : 16, r = down ? 16 : 0;
    const __m512i tt_sw4 = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    __m512i a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
    for (int g = 0; g < 2; g++) {
        A532_LDG(a, x, 2 * g, 16, 8, 1); A532_LDG(b, x, 6 - 2 * g, 16, 8, 1);
        A532_GD1(A512_32_MM, a); A532_GD1(A512_32_MM, b);
        A532_GD4(A512_32_MM, a); A532_GD4(A512_32_MM, b);
        A532_GD2(A512_32_MM, a); A532_GD2(A512_32_MM, b);
        A532_GD2(A532_XE, a); A532_GD2(A532_XE, b);
        A532_GD2(A532_XE, a); A532_GD2(A532_XE, b);
        A532_GD2(A532_XH, a); A532_GD2(A532_XH, b);
        A532_FLIP4(a0, b7); A532_FLIP4(a1, b6); A532_FLIP4(a4, b3); A532_FLIP4(a5, b2);
        A532_FLIP4(b0, a7); A532_FLIP4(b1, a6); A532_FLIP4(b4, a3); A532_FLIP4(b5, a2);
        A532_STG(a, x, r + 2 * g, 8, h, 1); A532_STG(b, x, r + 6 - 2 * g, 8, h, 1);
    }
}

#define A532_GAB(OP, a, b) do { \
    OP(a##0, b##0); OP(a##1, b##1); OP(a##2, b##2); OP(a##3, b##3); \
    OP(a##4, b##4); OP(a##5, b##5); OP(a##6, b##6); OP(a##7, b##7); \
} while (0)
/* Round 4: column bits 2 to 0, row bits 4 to 0, and the final permute. Each block of 16 rows
 * becomes sixteen sorted runs of 16 in a row. */
TTSORT_NOINLINE static void A532_FN(m32_e)(A512_32_TY *x, int down) {
    __m512i a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
    A532_SORT_IDX(down);
    (void)tt_sw3; (void)tt_sw4;
    const long long s = down ? -16 : 16;
    for (int g = 0; g < 2; g++) {
        A512_32_TY *const p = x + 256 * g;
        A512_32_TY *const o = down ? p + 240 : p;
        A532_LDG(a, p, 0, 4, 2, 1); A532_LDG(b, p, 8, 4, 2, 1);
        A532_GD4(A512_32_MM, a); A532_GD4(A512_32_MM, b); A532_GD2(A512_32_MM, a); A532_GD2(A512_32_MM, b);
        A532_GD1(A512_32_MM, a); A532_GD1(A512_32_MM, b); A532_GAB(A512_32_MM, a, b);
        A532_GAB(A532_XE, a, b); A532_GAB(A532_XE, a, b); A532_GAB(A532_XH, a, b); A532_GAB(A532_XQ, a, b);
        A532_OUT(a0, b0, 0, 1); A532_OUT(a1, b1, 2, 3); A532_OUT(a2, b2, 4, 5); A532_OUT(a3, b3, 6, 7);
        A532_OUT(a4, b4, 8, 9); A532_OUT(a5, b5, 10, 11); A532_OUT(a6, b6, 12, 13); A532_OUT(a7, b7, 14, 15);
    }
}

TTSORT_NOINLINE static void A532_FN(sort_m32)(A512_32_TY *x, int down) {
    A532_FN(vpm_vsort)(x, 32);
    A532_FN(m32_a)(x); A532_FN(m32_b)(x); A532_FN(m32_c)(x); A532_FN(m32_d)(x, down);
    A532_FN(m32_e)(x, down);
}
/* The same for M = 64 rows, in six passes. The third pass exchanges row bits 5 and 4 with bits 3
 * and 2, so that the last one reads and writes whole blocks of 16 rows in place. With down set
 * it also reverses the order of those blocks. Row bits below are named by their old place. */
/* Round 1: mirror, row bits 5 to 3. */
TTSORT_NOINLINE static void A532_FN(m64_a)(A512_32_TY *x) {
    __m512i a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
    for (int g = 0; g < 4; g++) {
        A532_LDG(a, x, 2 * g, 32, 16, 8); A532_LDG(b, x, 7 - 2 * g, 32, 16, 8);
        A532_FLIP1(a0, b7); A532_FLIP1(a1, b6); A532_FLIP1(a2, b5); A532_FLIP1(a3, b4);
        A532_FLIP1(a4, b3); A532_FLIP1(a5, b2); A532_FLIP1(a6, b1); A532_FLIP1(a7, b0);
        A532_GD4(A512_32_MM, a); A532_GD4(A512_32_MM, b);
        A532_GD2(A512_32_MM, a); A532_GD2(A512_32_MM, b);
        A532_GD1(A512_32_MM, a); A532_GD1(A512_32_MM, b);
        A532_STG(a, x, 2 * g, 32, 16, 8); A532_STG(b, x, 7 - 2 * g, 32, 16, 8);
    }
}

/* Round 1: row bits 2 to 0. Round 2: mirror, column bit 0. */
TTSORT_NOINLINE static void A532_FN(m64_b)(A512_32_TY *x) {
    __m512i a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
    for (int g = 0; g < 4; g++) {
        A532_LDG(a, x, 8 * g, 4, 2, 1); A532_LDG(b, x, 56 - 8 * g, 4, 2, 1);
        A532_GD4(A512_32_MM, a); A532_GD4(A512_32_MM, b);
        A532_GD2(A512_32_MM, a); A532_GD2(A512_32_MM, b);
        A532_GD2(A532_XU, a); A532_GD2(A532_XU, b);
        A532_FLIP2(a0, b7); A532_FLIP2(a1, b6); A532_FLIP2(a4, b3); A532_FLIP2(a5, b2);
        A532_FLIP2(b0, a7); A532_FLIP2(b1, a6); A532_FLIP2(b4, a3); A532_FLIP2(b5, a2);
        A532_GD1(A512_32_MM, a); A532_GD1(A512_32_MM, b);
        A532_STG(a, x, 8 * g, 4, 2, 1); A532_STG(b, x, 56 - 8 * g, 4, 2, 1);
    }
}

/* Round 2: row bits 5 to 0, then the exchange of row bits. */
TTSORT_NOINLINE static void A532_FN(m64_c)(A512_32_TY *x, int down) {
    const int e = down ? 48 : 0, s = down ? -16 : 16;
    __m512i a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
    for (int g = 0; g < 4; g++) {
        A532_LDG(a, x, g, 32, 16, 8); A532_LDG(b, x, g + 4, 32, 16, 8);
        A532_GD4(A512_32_MM, a); A532_GD4(A512_32_MM, b);
        A532_GD2(A512_32_MM, a); A532_GD2(A512_32_MM, b);
        A532_GD1(A512_32_MM, a); A532_GD1(A512_32_MM, b);
        A532_GAB(A512_32_MM, a, b);
        A532_GAB(A532_XU, a, b);
        A532_GAB(A532_XE, a, b);
        A532_STG(a, x, g + e, 8, 4, 2 * s); A532_STG(b, x, g + e + s, 8, 4, 2 * s);
    }
}

/* Round 3: mirror, column bits 1 and 0, row bit 5. */
TTSORT_NOINLINE static void A532_FN(m64_d)(A512_32_TY *x, int down) {
    const __m512i tt_sw3 = _mm512_setr_epi32(11,10,9,8,15,14,13,12,3,2,1,0,7,6,5,4);
    __m512i a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
    for (int g = 0; g < 4; g++) {
        const int r = (4 * (g & 1) + 16 * (g & 2)) ^ (down ? 48 : 0);
        A532_LDG(a, x, r, 8, 2, 1); A532_LDG(b, x, 52 - r, 8, 2, 1);
        A532_FLIP3(a0, b7); A532_FLIP3(a1, b6); A532_FLIP3(a2, b5); A532_FLIP3(a3, b4);
        A532_FLIP3(a4, b3); A532_FLIP3(a5, b2); A532_FLIP3(a6, b1); A532_FLIP3(a7, b0);
        A532_GD2(A512_32_MM, a); A532_GD2(A512_32_MM, b);
        A532_GD1(A512_32_MM, a); A532_GD1(A512_32_MM, b);
        A532_GD4(A512_32_MM, a); A532_GD4(A512_32_MM, b);
        A532_STG(a, x, r, 8, 2, 1); A532_STG(b, x, 52 - r, 8, 2, 1);
    }
}

/* Round 3: row bits 4 to 0. Round 4: mirror, column bit 2. The two base pointers and the
 * order of the stores keep all values in registers. */
#define A532_M64_PUT(a, b, p, r) do { \
    A512_32_MM(a, b); STORE512((p) + 16 * (r), a); STORE512((p) + 16 * ((r) + s), b); \
} while (0)
TTSORT_NOINLINE static void A532_FN(m64_e)(A512_32_TY *x, int down) {
    const long long s = down ? -16 : 16;
    const __m512i tt_sw4 = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    __m512i a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
    if (down) x += 768;
    for (int g = 0; g < 4; g++) {
        A512_32_TY *p = x + 16 * g, *q = x + 176 - 16 * g;
        TT512_HIDE(p); TT512_HIDE(q);
        A532_LDG(a, p, 0, 4, 2 * s, s); A532_LDG(b, q, 0, 4, 2 * s, s);
        A532_GD4(A512_32_MM, a); A532_GD4(A512_32_MM, b);
        A532_GD2(A512_32_MM, a); A532_GD2(A512_32_MM, b);
        A532_GD2(A532_XE, a); A532_GD2(A532_XE, b);
        A532_GD2(A532_XE, a); A532_GD2(A532_XE, b);
        A532_GD2(A532_XH, a); A532_GD2(A532_XH, b);
        A532_FLIP4(a0, b7); A532_FLIP4(a1, b6); A532_FLIP4(a4, b3); A532_FLIP4(a5, b2);
        A532_M64_PUT(a0, a1, p, 0);
        A532_M64_PUT(a4, a5, p, 4);
        A532_M64_PUT(b2, b3, q, 2 * s);
        A532_M64_PUT(b6, b7, q, 4 + 2 * s);
        A532_FLIP4(b0, a7); A532_FLIP4(b1, a6); A532_FLIP4(b4, a3); A532_FLIP4(b5, a2);
        A532_M64_PUT(b0, b1, q, 0);
        A532_M64_PUT(b4, b5, q, 4);
        A532_M64_PUT(a2, a3, p, 2 * s);
        A532_M64_PUT(a6, a7, p, 4 + 2 * s);
    }
}
#undef A532_M64_PUT

/* Round 4: column bits 1 and 0, row bits 5 to 0, and the final permute. */
TTSORT_NOINLINE static void A532_FN(m64_f)(A512_32_TY *x, int down) {
    __m512i a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
    A532_SORT_IDX(down);
    (void)tt_sw3; (void)tt_sw4;
    const long long s = down ? -16 : 16;
    for (int g = 0; g < 4; g++, x += 256) {
        A512_32_TY *const o = down ? x + 240 : x;
        A532_LDG(a, x, 0, 8, 2, 1); A532_LDG(b, x, 4, 8, 2, 1);
        A532_GD2(A512_32_MM, a); A532_GD2(A512_32_MM, b); A532_GD1(A512_32_MM, a); A532_GD1(A512_32_MM, b);
        A532_GD4(A512_32_MM, a); A532_GD4(A512_32_MM, b); A532_GAB(A512_32_MM, a, b);
        A532_GAB(A532_XE, a, b); A532_GAB(A532_XE, a, b); A532_GAB(A532_XH, a, b); A532_GAB(A532_XQ, a, b);
        A532_OUT(a0, b0, 0, 1); A532_OUT(a4, b4, 2, 3);
        A532_OUT(a1, b1, 4, 5); A532_OUT(a5, b5, 6, 7);
        A532_OUT(a2, b2, 8, 9); A532_OUT(a6, b6, 10, 11);
        A532_OUT(a3, b3, 12, 13); A532_OUT(a7, b7, 14, 15);
    }
}

TTSORT_NOINLINE static void A532_FN(sort_m64)(A512_32_TY *x, int down) {
    A532_FN(vpm_vsort)(x, 64);
    A532_FN(m64_a)(x); A532_FN(m64_b)(x); A532_FN(m64_c)(x, down); A532_FN(m64_d)(x, down);
    A532_FN(m64_e)(x, down); A532_FN(m64_f)(x, down);
}
#undef A532_GAB
#undef A532_GD4
#undef A532_GD2
#undef A532_GD1
#undef A532_LDG
#undef A532_STG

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
    if (n == 512) { A532_FN(sort_m32)(x, down); return; }
    if (n == 1024) { A532_FN(sort_m64)(x, down); return; }
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 4096) { A532_FN(vpm_leaf_l1)(x, n, down); return; }
#endif
#if TTSORT_MAX_STACK_BYTES < 32768
    if (n <= TT512_INPLACE_MAX_N) { A532_FN(vpm_finish)(x, NULL, n >> 4, down); return; }
#endif
    long long h = n >> 1;
    A532_FN(sort_pow2)(x, h, !down);
    A532_FN(sort_pow2)(x + h, h, down);
    A532_FN(V_pow2)(x, n, down);
    TTSORT_WIPE_OS();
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
    TT512_BARRIER();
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
    TTSORT_WIPE_OS();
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
    if ((n) <= 32) { A512_32_AVX2_SORT_DN((x), (n)); return; } \
} while (0)
#if !defined(A512_32_NATIVE_UINT) && !defined(TTSORT_SUPERCOP_ONLY)
#define PUB_FLT_HOOK(x, n, dn) do { \
    if ((n) < 64) { if (!(dn)) ttsort_avx2_float32((x), (n)); else ttsort_avx2_float32_down((x), (n)); return; } \
} while (0)
#endif
#endif
#include "ttsort_pub_sort.inc"

void A532_PUB_SORT(A512_32_TY *x, long long n) {
    if (n <= 1) return;
#if defined(TTSORT_ENABLE_AVX2)
    if (n <= 32) {
        if (n <= 8) A512_32_AVX2_SORT(x, n);
        else if (n == 32) A532_FN(sort_32_y)(x);
        else if (n > 16) A532_FN(sort_16to32)(x, n);
        else if (n == 16) A532_FN(sort_16_y)(x);
        else A532_FN(sort_8to16)(x, n);
        return;
    }
#endif
    if (!(n & (n - 1))) {
        switch (n) {
#if !defined(TTSORT_ENABLE_AVX2)
            case 2: case 4: A512_32_SORT_SMALL(x, n); return;
            case 8:   _mm256_storeu_si256((__m256i *)x, A532_FN(sort_8_reg)(_mm256_loadu_si256((const __m256i *)x))); return;
            case 16:  A532_FN(sort_16_y)(x); return;
            case 32:  A532_FN(sort_32_y)(x); return;
#endif
            case 64:  A532_FN(sort_64)(x, 0); TTSORT_WIPE_OS(); return;
            case 128: A532_FN(sort_128)(x, 0); TTSORT_WIPE_OS(); return;
            case 256: A532_FN(sort_256)(x, 0); TTSORT_WIPE_OS(); return;
            default:  A532_FN(sort_pow2)(x, n, 0); TTSORT_WIPE_OS(); return;
        }
    }
#if !defined(TTSORT_ENABLE_AVX2)
    if (n <= 7)   { A512_32_SORT_SMALL(x, n); return; }
    if (n < 16)   { A532_FN(sort_8to16)(x, n); return; }
    if (n < 32)   { A532_FN(sort_16to32)(x, n); return; }
#endif
    if (n < 64)   { A532_FN(sort_32to64)(x, n); TTSORT_WIPE_OS(); return; }
    if (n <= 96)  { A532_FN(sort_pad96)(x, n); TTSORT_WIPE_OS(); return; }
    if (n < 128)  { A532_FN(sort_64to128)(x, n); TTSORT_WIPE_OS(); return; }
    if (n <= 192) { A532_FN(sort_pad192)(x, n); TTSORT_WIPE_OS(); return; }
    if (n < 256)  { A532_FN(sort_pad256)(x, n); TTSORT_WIPE_OS(); return; }
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n >= 481 && n < 512)  { A532_FN(sort_pad)(x, n, 512); TTSORT_WIPE_OS(); return; }
    if (n >= 961 && n < 1024) { A532_FN(sort_pad)(x, n, 1024); TTSORT_WIPE_OS(); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n >= 1473 && n < 1536){ A532_FN(sort_pad)(x, n, 1536); TTSORT_WIPE_OS(); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 8192
    if (n >= 1801 && n < 2048){ A532_FN(sort_pad)(x, n, 2048); TTSORT_WIPE_OS(); return; }
#endif
    A532_FN(sort_tail)(x, n);
    TTSORT_WIPE_OS();
}

#undef A532_CAT2
#undef A532_MM_DN
#undef A532_FLIP
#undef A532_FLIP1
#undef A532_FLIP2
#undef A532_FLIP3
#undef A532_FLIP4
#undef A532_V16_TOP
#undef A532_CAT
#undef A532_FN
#undef A532_SORT256_CORE
#undef A532_PUB_SORT
#undef A532_SMM
#undef A532_XE
#undef A532_XU
#undef A532_XQ
#undef A532_XH
#undef A532_PERM2
#undef A532_VIDX
#undef A532_VPAIR
#ifdef A532_SORT32_CORE
#undef A532_SORT32_CORE
#endif
#undef A532_SORT64_CORE
#undef A532_PX
#undef A532_OUT
#undef A532_SORT_IDX
#undef A532_4D2
#undef A532_4D1
#undef A532_8D4
#undef A532_8D2
#undef A532_8D1
#undef A532_16D8
#undef A532_16D4
#undef A532_16D2
#undef A532_16D1
#undef A532_VMERGE8_REG
#undef A532_SORT128_CORE
#undef A512_32_PFX
#undef A512_32_TY
#undef A512_32_MIN
#undef A512_32_STEP
#undef A512_32_MIN256
#undef A512_32_MAX256
#undef A512_32_MMAX256
#undef A512_32_MM
#undef A512_32_MX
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
