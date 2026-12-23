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
    v = A512_64_STEP(v, p, 0xF0u);
    p = _mm512_permutex_epi64(v, 0x4E);
    v = A512_64_STEP(v, p, 0xCCu);
    p = _mm512_permutex_epi64(v, 0xB1);
    return A512_64_STEP(v, p, 0xAAu);
}

static inline __m512i A564_FN(sort_8_reg)(__m512i v) {
    __m512i p = _mm512_permutex_epi64(v, 0xB1);
    v = A512_64_STEP(v, p, 0xAAu);
    p = _mm512_permutex_epi64(v, 0x1B);
    v = A512_64_STEP(v, p, 0xCCu);
    p = _mm512_permutex_epi64(v, 0xB1);
    v = A512_64_STEP(v, p, 0xAAu);
    p = tt512_rev8_i64(v);
    v = A512_64_STEP(v, p, 0xF0u);
    p = _mm512_permutex_epi64(v, 0x4E);
    v = A512_64_STEP(v, p, 0xCCu);
    p = _mm512_permutex_epi64(v, 0xB1);
    return A512_64_STEP(v, p, 0xAAu);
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
#define VPM_NO_VM2_12         1
#define VPM_REGS_32           1
#define VPM_ENABLE_BLOCKED_F4 1
#define VPM_NO_VMERGE         1
#define VPM_VSORT_2WAY        32
#define VPM_UNIT_F2_8         1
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

/* Exchange-and-compare. A register pair trades one lane index bit for the bit that tells the
 * two registers apart, then compares across it. On Intel the 512-bit 64-bit min shares port 5
 * with every shuffle, so the exchange uses one shuffle and a blend: with k the lanes whose
 * index bit is set, a keeps its lanes outside k and takes b's in k, b gets the rest and has
 * the index bit flipped. Lanes in k then compare in swapped order, which is the same gate.
 *
 * CXn starts with a compare of the pair and folds the blend into it: the compare leaves the
 * maximum in the lanes of k, and the other register is a ^ b ^ a'. */
#define A564_CEMIX(k, a, b) do { \
    __m512i tt_m = A512_64_STEP((a), (b), (k)); \
    (b) = TTSORT_HI512(tt_m, (a), (b)); (a) = tt_m; \
} while (0)
#define A564_CX1(a, b) do { A564_CEMIX(0xAAu, a, b); (b) = A564_SW1(b); } while (0)
#define A564_CX2(a, b) do { A564_CEMIX(0xCCu, a, b); (b) = _mm512_permutex_epi64((b), 0x4E); } while (0)
#define A564_CX4(a, b) do { A564_CEMIX(0xF0u, a, b); (b) = _mm512_shuffle_i64x2((b), (b), 0x4E); } while (0)
#define A564_X1(a, b) do { SPLIT512_U64(a, b); A512_64_MM(a, b); } while (0)
#define A564_X2(a, b) do { SPLIT512_Q128_64(a, b); A512_64_MM(a, b); } while (0)
#define A564_X4(a, b) do { SPLIT512_H256_64(a, b); A512_64_MM(a, b); } while (0)
#define A564_SW1(v)   _mm512_shuffle_epi32((v), (_MM_PERM_ENUM)0x4E)
#define A564_SW3(v)   _mm512_permutex_epi64((v), 0x1B)
#define A564_SW7(v)   tt512_rev8_i64(v)
/* Two-source permute of a pair: a gets ix0, b gets ix1. */
#define A564_PERM2(a, b, ix0, ix1) do { \
    __m512i tt_t = _mm512_permutex2var_epi64((a), (ix0), (b)); \
    (b) = _mm512_permutex2var_epi64((a), (ix1), (b)); (a) = tt_t; \
} while (0)
/* Undo the lane exchanges of the last round while writing sorted runs. These index vectors
 * permute the bits of the output position, so reversing a vector is an XOR of its lanes. */
#define A564_XINDEX(down) \
    __m512i tt_ix0 = _mm512_setr_epi64(0, 8, 4, 12, 2, 10, 6, 14); \
    __m512i tt_ix1 = _mm512_setr_epi64(1, 9, 5, 13, 3, 11, 7, 15); \
    const __m512i tt_dx = _mm512_set1_epi64(-(long long)!!(down) & 14); \
    tt_ix0 = _mm512_xor_si512(tt_ix0, tt_dx); tt_ix1 = _mm512_xor_si512(tt_ix1, tt_dx); \
    TT512_HIDE_V(tt_ix0); TT512_HIDE_V(tt_ix1)
/* Compare k (lo) with its mirrored partner (hi). */
#define A564_FLIP(SW, lo, hi) do { (hi) = SW(hi); A512_64_MM(lo, hi); } while (0)

/* Compare two registers, then a bitonic merge inside each; with down set, each result is reversed. */
#define A564_VIDX(down) \
    __m512i tt_v0 = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11); \
    __m512i tt_v1 = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15); \
    const __m512i tt_dv = _mm512_set1_epi64(-(long long)!!(down) & 11); \
    tt_v0 = _mm512_xor_si512(tt_v0, tt_dv); tt_v1 = _mm512_xor_si512(tt_v1, tt_dv)
#define A564_VPAIR_DN(a, b) A564_VPAIR(b, a)
#define A564_VPAIR(a, b) do { \
    A564_CX4(a, b); A564_CX2(a, b); A564_CX1(a, b); A512_64_MM(a, b); A564_PERM2(a, b, tt_v0, tt_v1); \
} while (0)

#define A564_SORT16_CORE(v0, v1) do { \
    A512_64_MM(v0, v1); \
    A564_FLIP(A564_SW1, v0, v1); SPLIT512_U64(v0, v1); A512_64_MM(v0, v1); \
    A564_FLIP(A564_SW3, v0, v1); SPLIT512_U64(v0, v1); A512_64_MM(v0, v1); \
    SPLIT512_Q128_64(v0, v1); A512_64_MM(v0, v1); \
    A564_FLIP(A564_SW7, v0, v1); SPLIT512_U64(v0, v1); A512_64_MM(v0, v1); \
    SPLIT512_H256_64(v0, v1); A512_64_MM(v0, v1); SPLIT512_Q128_64(v0, v1); A512_64_MM(v0, v1); \
    A564_PERM2(v0, v1, tt_ix0, tt_ix1); \
} while (0)

/* Sort of 16 on 256-bit registers. This size is bound by latency, and four lanes need two merge
 * rounds where eight lanes need three. */
#define A564_YFLIP1(lo, hi) do { \
    (hi) = _mm256_shuffle_epi32((hi), 0x4E); A512_64_MM256(lo, hi); \
} while (0)
#define A564_YFLIP3(lo, hi) do { \
    (hi) = _mm256_permute4x64_epi64((hi), 0x1B); A512_64_MM256(lo, hi); \
} while (0)
#define A564_YSPLIT1(a, b) do { \
    __m256i tt_t = _mm256_unpacklo_epi64((a), (b)); \
    (b) = _mm256_unpackhi_epi64((a), (b)); (a) = tt_t; \
} while (0)
#define A564_YX1(a, b) do { A564_YSPLIT1(a, b); A512_64_MM256(a, b); } while (0)
#define A564_YX2(a, b) do { \
    __m256i tt_t = _mm256_permute2x128_si256((a), (b), 0x20); \
    (b) = _mm256_permute2x128_si256((a), (b), 0x31); (a) = tt_t; \
    A512_64_MM256(a, b); \
} while (0)
#define A564_YREV(v) _mm256_permute4x64_epi64((v), 0x1B)

#define A564_YSORT16(y0, y1, y2, y3) do { \
    A512_64_MM256(y0, y1); A512_64_MM256(y2, y3); A512_64_MM256(y0, y2); A512_64_MM256(y1, y3); \
    A512_64_MM256(y1, y2); \
    A564_YFLIP1(y0, y3); A564_YFLIP1(y2, y1); \
    A512_64_MM256(y0, y2); A512_64_MM256(y1, y3); \
    A564_YX1(y0, y2); A564_YX1(y1, y3); \
    A564_YFLIP3(y0, y3); A564_YFLIP3(y1, y2); \
    A512_64_MM256(y0, y1); A512_64_MM256(y2, y3); \
    A564_YX1(y0, y1); A564_YX1(y2, y3); \
    A564_YX2(y0, y1); A564_YX2(y2, y3); \
    A564_YSPLIT1(y0, y1); A564_YSPLIT1(y2, y3); \
} while (0)

TTSORT_NOINLINE static void A564_FN(sort_16)(A512_64_TY *x, int down) {
    __m256i y0 = LOAD256Y(x + 0), y1 = LOAD256Y(x + 4), y2 = LOAD256Y(x + 8), y3 = LOAD256Y(x + 12);
    A564_YSORT16(y0, y1, y2, y3);
    if (!down) {
        STORE256Y(x + 0, y0); STORE256Y(x + 4, y1); STORE256Y(x + 8, y2); STORE256Y(x + 12, y3);
    } else {
        STORE256Y(x + 0, A564_YREV(y3)); STORE256Y(x + 4, A564_YREV(y2));
        STORE256Y(x + 8, A564_YREV(y1)); STORE256Y(x + 12, A564_YREV(y0));
    }
}

TTSORT_NOINLINE static void A564_FN(sort_8to16)(A512_64_TY *x, long long n) {
    A564_XINDEX(0);
    __mmask8 m1 = tt512_mask8(n - 8);
    __m512i v0 = LOAD512(x);
    __m512i v1 = _mm512_mask_loadu_epi64(_mm512_set1_epi64(A512_64_INF), m1, x + 8);
    A564_SORT16_CORE(v0, v1);
    STORE512(x, v0);
    _mm512_mask_storeu_epi64(x + 8, m1, v1);
}

#define A564_SORT32_CORE(v0,v1,v2,v3) do { \
    A512_64_MM(v0, v1); A512_64_MM(v2, v3); A512_64_MM(v0, v2); A512_64_MM(v1, v3); \
    A512_64_MM(v1, v2); \
    A564_FLIP(A564_SW1, v0, v3); A564_FLIP(A564_SW1, v2, v1); \
    A564_CX1(v0, v2); A564_CX1(v1, v3); A512_64_MM(v0, v2); A512_64_MM(v1, v3); \
    A564_FLIP(A564_SW3, v0, v3); A564_FLIP(A564_SW3, v1, v2); \
    A564_CX1(v0, v1); A564_CX1(v2, v3); A564_CX2(v0, v1); A564_CX2(v2, v3); \
    A512_64_MM(v0, v1); A512_64_MM(v2, v3); \
    A564_FLIP(A564_SW7, v0, v3); A564_FLIP(A564_SW7, v2, v1); \
    A564_CX1(v0, v2); A564_CX1(v1, v3); A564_CX2(v0, v2); A564_CX2(v1, v3); \
    A564_CX4(v0, v2); A564_CX4(v1, v3); A512_64_MM(v0, v2); A512_64_MM(v1, v3); \
    A564_PERM2(v0, v2, tt_ix0, tt_ix1); A564_PERM2(v1, v3, tt_ix0, tt_ix1); \
} while (0)

TTSORT_NOINLINE static void A564_FN(sort_32)(A512_64_TY *x, int down) {
    A564_XINDEX(down);
    __m512i v0 = LOAD512(x + 0); __m512i v1 = LOAD512(x + 8); __m512i v2 = LOAD512(x + 16); __m512i v3 = LOAD512(x + 24);
    A564_SORT32_CORE(v0, v1, v2, v3);
    if (!down) {
        STORE512(x + 0, v0); STORE512(x + 8, v2);
        STORE512(x + 16, v1); STORE512(x + 24, v3);
    } else {
        STORE512(x + 0, v3); STORE512(x + 8, v1);
        STORE512(x + 16, v2); STORE512(x + 24, v0);
    }
}

TTSORT_NOINLINE static void A564_FN(sort_16to32)(A512_64_TY *x, long long n) {
    A564_XINDEX(0);
    __m512i inf = _mm512_set1_epi64(A512_64_INF);
    __mmask8 m2 = tt512_mask8(n - 16), m3 = tt512_mask8(n - 24);
    __m512i v0=LOAD512(x), v1=LOAD512(x+8);
    __m512i v2=_mm512_mask_loadu_epi64(inf, m2, x+16), v3=_mm512_mask_loadu_epi64(inf, m3, TT512_MPTR(x, 24, m3));
    A564_SORT32_CORE(v0, v1, v2, v3);
    STORE512(x, v0); STORE512(x+8, v2);
    _mm512_mask_storeu_epi64(x+16, m2, v1); _mm512_mask_storeu_epi64(TT512_MPTR(x, 24, m3), m3, v3);
}

#define A564_VMERGE8_TOP(v0,v1,v2,v3,v4,v5,v6,v7) do { \
    A512_64_MM(v0,v4); A512_64_MM(v1,v5); A512_64_MM(v2,v6); A512_64_MM(v3,v7); \
    A512_64_MM(v0,v2); A512_64_MM(v1,v3); A512_64_MM(v4,v6); A512_64_MM(v5,v7); \
} while (0)
#define A564_VMERGE8_REG(v0,v1,v2,v3,v4,v5,v6,v7) do { \
    A564_VMERGE8_TOP(v0,v1,v2,v3,v4,v5,v6,v7); \
    A512_64_MM(v0,v1); A512_64_MM(v2,v3); A512_64_MM(v4,v5); A512_64_MM(v6,v7); \
} while (0)

/* Vertical stage over the pairs (k, k + d) of 8 registers. */
#define A564_D4(OP, v0,v1,v2,v3,v4,v5,v6,v7) do { OP(v0,v4); OP(v1,v5); OP(v2,v6); OP(v3,v7); } while (0)
#define A564_D2(OP, v0,v1,v2,v3,v4,v5,v6,v7) do { OP(v0,v2); OP(v1,v3); OP(v4,v6); OP(v5,v7); } while (0)
#define A564_D1(OP, v0,v1,v2,v3,v4,v5,v6,v7) do { OP(v0,v1); OP(v2,v3); OP(v4,v5); OP(v6,v7); } while (0)
#define A564_PX(a, b) A564_PERM2(a, b, tt_ix0, tt_ix1)

#define A564_SORT64_CORE(v0,v1,v2,v3,v4,v5,v6,v7) do { \
    A512_64_MM(v0, v2); A512_64_MM(v1, v3); A512_64_MM(v4, v6); A512_64_MM(v5, v7); \
    A512_64_MM(v0, v4); A512_64_MM(v1, v5); A512_64_MM(v2, v6); A512_64_MM(v3, v7); \
    A512_64_MM(v0, v1); A512_64_MM(v2, v3); A512_64_MM(v4, v5); A512_64_MM(v6, v7); \
    A512_64_MM(v2, v4); A512_64_MM(v3, v5); A512_64_MM(v1, v4); A512_64_MM(v3, v6); \
    A512_64_MM(v1, v2); A512_64_MM(v3, v4); A512_64_MM(v5, v6); \
    A564_FLIP(A564_SW1, v0, v7); A564_FLIP(A564_SW1, v2, v5); A564_FLIP(A564_SW1, v4, v3); A564_FLIP(A564_SW1, v6, v1); \
    A564_D4(A512_64_MM, v0,v1,v2,v3,v4,v5,v6,v7); A564_D2(A512_64_MM, v0,v1,v2,v3,v4,v5,v6,v7); \
    A564_D2(A564_X1, v0,v1,v2,v3,v4,v5,v6,v7); \
    A564_FLIP(A564_SW3, v0, v7); A564_FLIP(A564_SW3, v1, v6); A564_FLIP(A564_SW3, v4, v3); A564_FLIP(A564_SW3, v5, v2); \
    A564_D1(A512_64_MM, v0,v1,v2,v3,v4,v5,v6,v7); A564_D4(A512_64_MM, v0,v1,v2,v3,v4,v5,v6,v7); \
    A564_D4(A564_X1, v0,v1,v2,v3,v4,v5,v6,v7); A564_D4(A564_X2, v0,v1,v2,v3,v4,v5,v6,v7); \
    A564_FLIP(A564_SW7, v0, v7); A564_FLIP(A564_SW7, v1, v6); A564_FLIP(A564_SW7, v2, v5); A564_FLIP(A564_SW7, v3, v4); \
    A564_D2(A512_64_MM, v0,v1,v2,v3,v4,v5,v6,v7); A564_D1(A512_64_MM, v0,v1,v2,v3,v4,v5,v6,v7); \
    A564_D4(A564_X1, v0,v1,v2,v3,v4,v5,v6,v7); A564_D4(A564_X4, v0,v1,v2,v3,v4,v5,v6,v7); \
    A564_D4(A564_X2, v0,v1,v2,v3,v4,v5,v6,v7); A564_D4(A564_PX, v0,v1,v2,v3,v4,v5,v6,v7); \
} while (0)

TTSORT_NOINLINE static void A564_FN(sort_64)(A512_64_TY *x, int down) {
    A564_XINDEX(down);
    __m512i v0 = LOAD512(x + 0); __m512i v1 = LOAD512(x + 8); __m512i v2 = LOAD512(x + 16); __m512i v3 = LOAD512(x + 24);
    __m512i v4 = LOAD512(x + 32); __m512i v5 = LOAD512(x + 40); __m512i v6 = LOAD512(x + 48); __m512i v7 = LOAD512(x + 56);
    A564_SORT64_CORE(v0, v1, v2, v3, v4, v5, v6, v7);
    if (!down) {
        STORE512(x + 0, v0);  STORE512(x + 8, v1);  STORE512(x + 16, v2); STORE512(x + 24, v3);
        STORE512(x + 32, v4); STORE512(x + 40, v5); STORE512(x + 48, v6); STORE512(x + 56, v7);
    } else {
        STORE512(x + 0, v7);  STORE512(x + 8, v6);  STORE512(x + 16, v5); STORE512(x + 24, v4);
        STORE512(x + 32, v3); STORE512(x + 40, v2); STORE512(x + 48, v1); STORE512(x + 56, v0);
    }
}

TTSORT_NOINLINE static void A564_FN(sort_32to64)(A512_64_TY *x, long long n) {
    A564_XINDEX(0);
    __m512i inf = _mm512_set1_epi64(A512_64_INF);
    __mmask8 m4 = tt512_mask8(n - 32), m5 = tt512_mask8(n - 40);
    __mmask8 m6 = tt512_mask8(n - 48), m7 = tt512_mask8(n - 56);
    __m512i v0=LOAD512(x), v1=LOAD512(x+8), v2=LOAD512(x+16), v3=LOAD512(x+24);
    __m512i v4=_mm512_mask_loadu_epi64(inf, m4, x+32), v5=_mm512_mask_loadu_epi64(inf, m5, TT512_MPTR(x, 40, m5));
    __m512i v6=_mm512_mask_loadu_epi64(inf, m6, TT512_MPTR(x, 48, m6)), v7=_mm512_mask_loadu_epi64(inf, m7, TT512_MPTR(x, 56, m7));
    A564_SORT64_CORE(v0, v1, v2, v3, v4, v5, v6, v7);
    STORE512(x, v0); STORE512(x+8, v1); STORE512(x+16, v2); STORE512(x+24, v3);
    _mm512_mask_storeu_epi64(x+32, m4, v4); _mm512_mask_storeu_epi64(TT512_MPTR(x, 40, m5), m5, v5);
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 48, m6), m6, v6); _mm512_mask_storeu_epi64(TT512_MPTR(x, 56, m7), m7, v7);
}

/* The same over the registers v0 to v15. */
#define A564_16D8(OP) do { \
    OP(v0,v8); OP(v1,v9); OP(v2,v10); OP(v3,v11); OP(v4,v12); OP(v5,v13); OP(v6,v14); OP(v7,v15); \
} while (0)
#define A564_16D4(OP) do { \
    A564_D4(OP, v0,v1,v2,v3,v4,v5,v6,v7); A564_D4(OP, v8,v9,v10,v11,v12,v13,v14,v15); \
} while (0)
#define A564_16D2(OP) do { \
    A564_D2(OP, v0,v1,v2,v3,v4,v5,v6,v7); A564_D2(OP, v8,v9,v10,v11,v12,v13,v14,v15); \
} while (0)
#define A564_16D1(OP) do { \
    A564_D1(OP, v0,v1,v2,v3,v4,v5,v6,v7); A564_D1(OP, v8,v9,v10,v11,v12,v13,v14,v15); \
} while (0)

#define A564_SORT128_CORE(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15) do { \
    A512_64_MM(v0, v13); A512_64_MM(v1, v12); A512_64_MM(v2, v15); A512_64_MM(v3, v14); \
    A512_64_MM(v4, v8); A512_64_MM(v5, v6); A512_64_MM(v7, v11); A512_64_MM(v9, v10); \
    A512_64_MM(v0, v5); A512_64_MM(v1, v7); A512_64_MM(v2, v9); A512_64_MM(v3, v4); \
    A512_64_MM(v6, v13); A512_64_MM(v8, v14); A512_64_MM(v10, v15); A512_64_MM(v11, v12); \
    A512_64_MM(v0, v1); A512_64_MM(v2, v3); A512_64_MM(v4, v5); A512_64_MM(v6, v8); \
    A512_64_MM(v7, v9); A512_64_MM(v10, v11); A512_64_MM(v12, v13); A512_64_MM(v14, v15); \
    A512_64_MM(v0, v2); A512_64_MM(v1, v3); A512_64_MM(v4, v10); A512_64_MM(v5, v11); \
    A512_64_MM(v6, v7); A512_64_MM(v8, v9); A512_64_MM(v12, v14); A512_64_MM(v13, v15); \
    A512_64_MM(v1, v2); A512_64_MM(v3, v12); A512_64_MM(v4, v6); A512_64_MM(v5, v7); \
    A512_64_MM(v8, v10); A512_64_MM(v9, v11); A512_64_MM(v13, v14); A512_64_MM(v1, v4); \
    A512_64_MM(v2, v6); A512_64_MM(v5, v8); A512_64_MM(v7, v10); A512_64_MM(v9, v13); \
    A512_64_MM(v11, v14); A512_64_MM(v2, v4); A512_64_MM(v3, v6); A512_64_MM(v9, v12); \
    A512_64_MM(v11, v13); A512_64_MM(v3, v5); A512_64_MM(v6, v8); A512_64_MM(v7, v9); \
    A512_64_MM(v10, v12); A512_64_MM(v3, v4); A512_64_MM(v5, v6); A512_64_MM(v7, v8); \
    A512_64_MM(v9, v10); A512_64_MM(v11, v12); A512_64_MM(v6, v7); A512_64_MM(v8, v9); \
    A564_FLIP(A564_SW1, v0, v15); A564_FLIP(A564_SW1, v2, v13); A564_FLIP(A564_SW1, v4, v11); A564_FLIP(A564_SW1, v6, v9); \
    A564_FLIP(A564_SW1, v8, v7); A564_FLIP(A564_SW1, v10, v5); A564_FLIP(A564_SW1, v12, v3); A564_FLIP(A564_SW1, v14, v1); \
    A564_16D8(A512_64_MM); A564_16D4(A512_64_MM); A564_16D2(A564_CX1); A564_16D2(A512_64_MM); \
    A564_FLIP(A564_SW3, v0, v15); A564_FLIP(A564_SW3, v1, v14); A564_FLIP(A564_SW3, v4, v11); A564_FLIP(A564_SW3, v5, v10); \
    A564_FLIP(A564_SW3, v8, v7); A564_FLIP(A564_SW3, v9, v6); A564_FLIP(A564_SW3, v12, v3); A564_FLIP(A564_SW3, v13, v2); \
    A564_16D1(A512_64_MM); A564_16D8(A512_64_MM); \
    A564_16D4(A564_CX1); A564_16D4(A564_CX2); A564_16D4(A512_64_MM); \
    A564_FLIP(A564_SW7, v0, v15); A564_FLIP(A564_SW7, v1, v14); A564_FLIP(A564_SW7, v2, v13); A564_FLIP(A564_SW7, v3, v12); \
    A564_FLIP(A564_SW7, v8, v7); A564_FLIP(A564_SW7, v9, v6); A564_FLIP(A564_SW7, v10, v5); A564_FLIP(A564_SW7, v11, v4); \
    A564_16D2(A512_64_MM); A564_16D1(A512_64_MM); \
    A564_16D8(A564_CX1); A564_16D8(A564_CX2); A564_16D8(A564_CX4); A564_16D8(A512_64_MM); \
} while (0)
/* Final permute of a pair, stored as rows i and j counted from o in steps of s. Pairing each
 * permute with its stores keeps the results out of stack slots. */
#define A564_OUT(a, b, i, j) do { A564_PX(a, b); STORE512(o + s * (i), a); STORE512(o + s * (j), b); } while (0)

TTSORT_NOINLINE static void A564_FN(sort_128)(A512_64_TY *x, int down) {
    A564_XINDEX(down);
    __m512i v0 = LOAD512(x + 0); __m512i v1 = LOAD512(x + 8); __m512i v2 = LOAD512(x + 16); __m512i v3 = LOAD512(x + 24);
    __m512i v4 = LOAD512(x + 32); __m512i v5 = LOAD512(x + 40); __m512i v6 = LOAD512(x + 48); __m512i v7 = LOAD512(x + 56);
    __m512i v8 = LOAD512(x + 64); __m512i v9 = LOAD512(x + 72); __m512i v10 = LOAD512(x + 80); __m512i v11 = LOAD512(x + 88);
    __m512i v12 = LOAD512(x + 96); __m512i v13 = LOAD512(x + 104); __m512i v14 = LOAD512(x + 112); __m512i v15 = LOAD512(x + 120);
    A564_SORT128_CORE(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15);
    /* Register 8*j + c holds segment j of column c. */
    A512_64_TY *const o = down ? x + 120 : x;
    const long long s = down ? -8 : 8;
    A564_OUT(v0, v8, 0, 1); A564_OUT(v1, v9, 2, 3);
    A564_OUT(v2, v10, 4, 5); A564_OUT(v3, v11, 6, 7);
    A564_OUT(v4, v12, 8, 9); A564_OUT(v5, v13, 10, 11);
    A564_OUT(v6, v14, 12, 13); A564_OUT(v7, v15, 14, 15);
}

/* n from 65 to 127, padded with the largest value in registers. */
TTSORT_NOINLINE static void A564_FN(sort_64to128)(A512_64_TY *x, long long n) {
    A564_XINDEX(0);
    const __m512i inf = _mm512_set1_epi64(A512_64_INF);
    const __mmask8 m8 = tt512_mask8(n - 64), m9 = tt512_mask8(n - 72), m10 = tt512_mask8(n - 80), m11 = tt512_mask8(n - 88);
    const __mmask8 m12 = tt512_mask8(n - 96), m13 = tt512_mask8(n - 104), m14 = tt512_mask8(n - 112), m15 = tt512_mask8(n - 120);
    __m512i v0 = LOAD512(x + 0), v1 = LOAD512(x + 8), v2 = LOAD512(x + 16), v3 = LOAD512(x + 24);
    __m512i v4 = LOAD512(x + 32), v5 = LOAD512(x + 40), v6 = LOAD512(x + 48), v7 = LOAD512(x + 56);
    __m512i v8 = _mm512_mask_loadu_epi64(inf, m8, x + 64);
    __m512i v9 = _mm512_mask_loadu_epi64(inf, m9, TT512_MPTR(x, 72, m9));
    __m512i v10 = _mm512_mask_loadu_epi64(inf, m10, TT512_MPTR(x, 80, m10));
    __m512i v11 = _mm512_mask_loadu_epi64(inf, m11, TT512_MPTR(x, 88, m11));
    __m512i v12 = _mm512_mask_loadu_epi64(inf, m12, TT512_MPTR(x, 96, m12));
    __m512i v13 = _mm512_mask_loadu_epi64(inf, m13, TT512_MPTR(x, 104, m13));
    __m512i v14 = _mm512_mask_loadu_epi64(inf, m14, TT512_MPTR(x, 112, m14));
    __m512i v15 = _mm512_mask_loadu_epi64(inf, m15, TT512_MPTR(x, 120, m15));
    A564_SORT128_CORE(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15);
    A564_16D8(A564_PX);
    STORE512(x + 0, v0); STORE512(x + 8, v8); STORE512(x + 16, v1); STORE512(x + 24, v9);
    STORE512(x + 32, v2); STORE512(x + 40, v10); STORE512(x + 48, v3); STORE512(x + 56, v11);
    _mm512_mask_storeu_epi64(x + 64, m8, v4);
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 72, m9), m9, v12);
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 80, m10), m10, v5);
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 88, m11), m11, v13);
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 96, m12), m12, v6);
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 104, m13), m13, v14);
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 112, m14), m14, v7);
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 120, m15), m15, v15);
}

/* In-register sort of 12 rows: a column sort, then three rounds of column merges in which the
 * leading row digit is ternary. n from 65 to 96, padded with the largest value. */
#define A564_T3(a, b, c) do { A512_64_MM(a, c); A512_64_MM(a, b); A512_64_MM(b, c); } while (0)
#define A564_12T() do { A564_T3(v0, v4, v8); A564_T3(v1, v5, v9); A564_T3(v2, v6, v10); A564_T3(v3, v7, v11); } while (0)
#define A564_12D1(OP) do { OP(v0, v1); OP(v2, v3); OP(v4, v5); OP(v6, v7); OP(v8, v9); OP(v10, v11); } while (0)
#define A564_12D2(OP) do { OP(v0, v2); OP(v1, v3); OP(v4, v6); OP(v5, v7); OP(v8, v10); OP(v9, v11); } while (0)
#define A564_FLIP2(lo, hi) A564_FLIP(A564_SW2, lo, hi)
#define A564_FLIP5(lo, hi) A564_FLIP(A564_SW5, lo, hi)
#define A564_FLIP7(lo, hi) A564_FLIP(A564_SW7, lo, hi)
#define A564_SW2(v) _mm512_permutex_epi64((v), 0x4E)
#define A564_SW5(v) _mm512_permutexvar_epi64(tt_sw5, (v))
#define A564_12FA(F) do { F(v0, v11); F(v2, v9); F(v4, v7); F(v6, v5); F(v8, v3); F(v10, v1); } while (0)
#define A564_12FB(F) do { F(v0, v11); F(v1, v10); F(v4, v7); F(v5, v6); F(v8, v3); F(v9, v2); } while (0)
#define A564_IDX3(i, ...) \
    const __m512i i##0 = _mm512_setr_epi64(__VA_ARGS__), i##1 = _mm512_or_si512(i##0, _mm512_set1_epi64(2))
TTSORT_NOINLINE static void A564_FN(sort_pad96)(A512_64_TY *x, long long n) {
    const __m512i tt_sw5 = _mm512_setr_epi64(5, 4, 7, 6, 1, 0, 3, 2);
    const __m512i inf = _mm512_set1_epi64(A512_64_INF);
    const uint32_t m = ~0u >> (96 - n);
    const __mmask8 m8 = (__mmask8)m, m9 = (__mmask8)(m >> 8), m10 = (__mmask8)(m >> 16), m11 = (__mmask8)(m >> 24);
    A512_64_TY *const x9 = TT512_MPTR(x, 72, m9), *const x10 = TT512_MPTR(x, 80, m10), *const x11 = TT512_MPTR(x, 88, m11);
    __m512i v0 = LOAD512(x), v1 = LOAD512(x + 8), v2 = LOAD512(x + 16), v3 = LOAD512(x + 24);
    __m512i v4 = LOAD512(x + 32), v5 = LOAD512(x + 40), v6 = LOAD512(x + 48), v7 = LOAD512(x + 56);
    __m512i v8 = _mm512_mask_loadu_epi64(inf, m8, x + 64), v9 = _mm512_mask_loadu_epi64(inf, m9, x9);
    __m512i v10 = _mm512_mask_loadu_epi64(inf, m10, x10), v11 = _mm512_mask_loadu_epi64(inf, m11, x11);
    A512_64_MM(v0, v8); A512_64_MM(v1, v7); A512_64_MM(v2, v6); A512_64_MM(v3, v11);
    A512_64_MM(v4, v10); A512_64_MM(v5, v9); A512_64_MM(v0, v1); A512_64_MM(v2, v5);
    A512_64_MM(v3, v4); A512_64_MM(v6, v9); A512_64_MM(v7, v8); A512_64_MM(v10, v11);
    A512_64_MM(v0, v2); A512_64_MM(v1, v6); A512_64_MM(v5, v10); A512_64_MM(v9, v11);
    A512_64_MM(v0, v3); A512_64_MM(v1, v2); A512_64_MM(v4, v6); A512_64_MM(v5, v7);
    A512_64_MM(v8, v11); A512_64_MM(v9, v10); A512_64_MM(v1, v4); A512_64_MM(v3, v5);
    A512_64_MM(v6, v8); A512_64_MM(v7, v10); A512_64_MM(v1, v3); A512_64_MM(v2, v5);
    A512_64_MM(v6, v9); A512_64_MM(v8, v10); A512_64_MM(v2, v3); A512_64_MM(v4, v5);
    A512_64_MM(v6, v7); A512_64_MM(v8, v9); A512_64_MM(v4, v6); A512_64_MM(v5, v7);
    A512_64_MM(v3, v4); A512_64_MM(v5, v6); A512_64_MM(v7, v8);
    A564_12FA(A564_FLIP2); A564_12T(); A564_12D2(A512_64_MM); A564_12D1(A564_X2);
    A564_12FA(A564_FLIP5); A564_12D1(A564_X4); A564_12T(); A564_12D2(A512_64_MM); A564_12D2(A564_X1);
    A564_12FB(A564_FLIP7); A564_12D2(A564_X4); A564_12D1(A512_64_MM); A564_12T(); A564_12D1(A564_X1); A564_12D1(A564_X2);
    A564_IDX3(a, 0, 8, 4, 12, 1, 9, 5, 13);
    A564_IDX3(b, 1, 9, 5, 13, 0, 8, 4, 12);
    A564_PERM2(v0, v1, a0, a1); A564_PERM2(v4, v5, b0, b1); A564_PERM2(v8, v9, a0, a1);
    A564_PERM2(v2, v3, a0, a1); A564_PERM2(v6, v7, b0, b1); A564_PERM2(v10, v11, a0, a1);
    STORE512(x, _mm512_mask_blend_epi64(0xF0, v0, v4)); STORE512(x + 8, _mm512_mask_blend_epi64(0xF0, v8, v0));
    STORE512(x + 16, _mm512_mask_blend_epi64(0xF0, v4, v8)); STORE512(x + 24, _mm512_mask_blend_epi64(0xF0, v2, v6));
    STORE512(x + 32, _mm512_mask_blend_epi64(0xF0, v10, v2)); STORE512(x + 40, _mm512_mask_blend_epi64(0xF0, v6, v10));
    STORE512(x + 48, _mm512_mask_blend_epi64(0xF0, v1, v5)); STORE512(x + 56, _mm512_mask_blend_epi64(0xF0, v9, v1));
    _mm512_mask_storeu_epi64(x + 64, m8, _mm512_mask_blend_epi64(0xF0, v5, v9));
    _mm512_mask_storeu_epi64(x9, m9, _mm512_mask_blend_epi64(0xF0, v3, v7));
    _mm512_mask_storeu_epi64(x10, m10, _mm512_mask_blend_epi64(0xF0, v11, v3));
    _mm512_mask_storeu_epi64(x11, m11, _mm512_mask_blend_epi64(0xF0, v7, v11));
}
#undef A564_T3
#undef A564_12T
#undef A564_12D1
#undef A564_12D2
#undef A564_FLIP2
#undef A564_FLIP5
#undef A564_FLIP7
#undef A564_SW2
#undef A564_SW5
#undef A564_12FA
#undef A564_12FB
#undef A564_IDX3

TTSORT_NOINLINE static void A564_FN(vtail_masked)(A512_64_TY *x, long long n) {
    A564_VIDX(0);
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
        A564_VPAIR(v0, v1);
        STORE512(x, v0);
        _mm512_mask_storeu_epi64(x + 8, m1, v1);
        return;
    }
    if (n <= 32) {
        __mmask8 m2 = tt512_mask8(n - 16), m3 = tt512_mask8(n - 24);
        __m512i v0 = LOAD512(x), v1 = LOAD512(x + 8);
        __m512i v2 = _mm512_mask_loadu_epi64(inf, m2, x + 16);
        __m512i v3 = _mm512_mask_loadu_epi64(inf, m3, TT512_MPTR(x, 24, m3));
        A512_64_MM(v0, v2); A512_64_MM(v1, v3);
        A564_VPAIR(v0, v1); A564_VPAIR(v2, v3);
        STORE512(x, v0); STORE512(x + 8, v1);
        _mm512_mask_storeu_epi64(x + 16, m2, v2);
        _mm512_mask_storeu_epi64(TT512_MPTR(x, 24, m3), m3, v3);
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
        A564_VMERGE8_TOP(v0, v1, v2, v3, v4, v5, v6, v7);
        A564_D1(A564_VPAIR, v0, v1, v2, v3, v4, v5, v6, v7);
        STORE512(x,      v0); STORE512(x + 8,  v1);
        STORE512(x + 16, v2); STORE512(x + 24, v3);
        _mm512_mask_storeu_epi64(x + 32,                m4, v4);
        _mm512_mask_storeu_epi64(TT512_MPTR(x, 40, m5), m5, v5);
        _mm512_mask_storeu_epi64(TT512_MPTR(x, 48, m6), m6, v6);
        _mm512_mask_storeu_epi64(TT512_MPTR(x, 56, m7), m7, v7);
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
    A564_VMERGE8_TOP(a0, a1, a2, a3, a4, a5, a6, a7);
    A564_VPAIR(a0, a1); STORE512(x + 0, a0); STORE512(x + 8, a1);
    A564_VPAIR(a2, a3); STORE512(x + 16, a2); STORE512(x + 24, a3);
    A564_VPAIR(a4, a5); STORE512(x + 32, a4); STORE512(x + 40, a5);
    A564_VPAIR(a6, a7); STORE512(x + 48, a6); STORE512(x + 56, a7);
    A564_VMERGE8_TOP(b0, b1, b2, b3, b4, b5, b6, b7);
    A564_VPAIR(b0, b1);
    _mm512_mask_storeu_epi64(x + 64,                  m8,  b0);
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 72, m9),   m9,  b1);
    A564_VPAIR(b2, b3);
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 80, m10),  m10, b2);
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 88, m11),  m11, b3);
    A564_VPAIR(b4, b5);
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 96, m12),  m12, b4);
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 104, m13), m13, b5);
    A564_VPAIR(b6, b7);
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 112, m14), m14, b6);
    _mm512_mask_storeu_epi64(TT512_MPTR(x, 120, m15), m15, b7);
}

/* Column merges with registers that never leave split form.
 *
 * After the vertical sort each of the 8 lanes holds a sorted column of M rows. Rounds
 * 1, 2 and 3 merge columns pairwise into runs of 2M, 4M and 8M with bitonic merges. A
 * stage compares elements whose positions differ in one index bit. It is vertical when
 * that bit selects the register and needs shuffles when it selects the lane.
 *
 * Each round opens by comparing row k with row M-1-k, lanes mirrored. The minima go to
 * whichever row of the pair has row bit (round - 1) clear. That trades the column bit
 * being merged for one row bit and costs one shuffle per two registers. The traded row
 * bits are the last to be compared, so the closing stages of a round bring them back out
 * with one exchange per register pair each. Every compare-exchange works on two registers,
 * and the last permute of round 3 also transposes. */
#define A564_ROW(p, r) ((p) + 8 * (r))

#define A564_V4(v0,v1,v2,v3) do { \
    A512_64_MM(v0,v2); A512_64_MM(v1,v3); A512_64_MM(v0,v1); A512_64_MM(v2,v3); \
} while (0)
#define A564_S3(v0,v1,v2) do { A512_64_MM(v0,v2); A512_64_MM(v0,v1); A512_64_MM(v1,v2); } while (0)

/* Round 1 opening: mirror, then row bits m-1..m-3. */
TTSORT_NOINLINE static void A564_FN(fin_open1)(A512_64_TY *x, long long M) {
    long long P = M >> 3;
    for (long long i = 0; i < P; i += 2) {
        A512_64_TY *p = A564_ROW(x, i), *q = A564_ROW(x, P - 1 - i);
        long long s = 8 * P;
        __m512i a0 = LOAD512(p),         a1 = LOAD512(p + s),     a2 = LOAD512(p + 2 * s), a3 = LOAD512(p + 3 * s);
        __m512i a4 = LOAD512(p + 4 * s), a5 = LOAD512(p + 5 * s), a6 = LOAD512(p + 6 * s), a7 = LOAD512(p + 7 * s);
        __m512i b0 = LOAD512(q),         b1 = LOAD512(q + s),     b2 = LOAD512(q + 2 * s), b3 = LOAD512(q + 3 * s);
        __m512i b4 = LOAD512(q + 4 * s), b5 = LOAD512(q + 5 * s), b6 = LOAD512(q + 6 * s), b7 = LOAD512(q + 7 * s);
        A564_FLIP(A564_SW1, a0, b7); A564_FLIP(A564_SW1, a1, b6); A564_FLIP(A564_SW1, a2, b5); A564_FLIP(A564_SW1, a3, b4);
        A564_FLIP(A564_SW1, a4, b3); A564_FLIP(A564_SW1, a5, b2); A564_FLIP(A564_SW1, a6, b1); A564_FLIP(A564_SW1, a7, b0);
        A564_VMERGE8_REG(a0, a1, a2, a3, a4, a5, a6, a7);
        STORE512(p, a0);         STORE512(p + s, a1);     STORE512(p + 2 * s, a2); STORE512(p + 3 * s, a3);
        STORE512(p + 4 * s, a4); STORE512(p + 5 * s, a5); STORE512(p + 6 * s, a6); STORE512(p + 7 * s, a7);
        A564_VMERGE8_REG(b0, b1, b2, b3, b4, b5, b6, b7);
        STORE512(q, b0);         STORE512(q + s, b1);     STORE512(q + 2 * s, b2); STORE512(q + 3 * s, b3);
        STORE512(q + 4 * s, b4); STORE512(q + 5 * s, b5); STORE512(q + 6 * s, b6); STORE512(q + 7 * s, b7);
    }
}

/* Round 2 opening: mirror, column bit 0, then row bits m-1 and m-2. */
TTSORT_NOINLINE static void A564_FN(fin_open2)(A512_64_TY *x, long long M) {
    long long Q = M >> 2, s = 8 * Q;
    for (long long i = 0; i < Q; i += 4) {
        A512_64_TY *p = A564_ROW(x, i), *q = A564_ROW(x, Q - 2 - i);
        __m512i a0 = LOAD512(p),             a1 = LOAD512(p + s),     a2 = LOAD512(p + 2 * s),     a3 = LOAD512(p + 3 * s);
        __m512i c0 = LOAD512(p + 8),         c1 = LOAD512(p + s + 8), c2 = LOAD512(p + 2 * s + 8), c3 = LOAD512(p + 3 * s + 8);
        __m512i b0 = LOAD512(q),             b1 = LOAD512(q + s),     b2 = LOAD512(q + 2 * s),     b3 = LOAD512(q + 3 * s);
        __m512i d0 = LOAD512(q + 8),         d1 = LOAD512(q + s + 8), d2 = LOAD512(q + 2 * s + 8), d3 = LOAD512(q + 3 * s + 8);
        A564_FLIP(A564_SW3, a0, d3); A564_FLIP(A564_SW3, a1, d2); A564_FLIP(A564_SW3, a2, d1); A564_FLIP(A564_SW3, a3, d0);
        A564_FLIP(A564_SW3, c0, b3); A564_FLIP(A564_SW3, c1, b2); A564_FLIP(A564_SW3, c2, b1); A564_FLIP(A564_SW3, c3, b0);
        A512_64_MM(a0, c0); A512_64_MM(a1, c1); A512_64_MM(a2, c2); A512_64_MM(a3, c3);
        A564_V4(a0, a1, a2, a3); A564_V4(c0, c1, c2, c3);
        STORE512(p, a0);     STORE512(p + s, a1);     STORE512(p + 2 * s, a2);     STORE512(p + 3 * s, a3);
        STORE512(p + 8, c0); STORE512(p + s + 8, c1); STORE512(p + 2 * s + 8, c2); STORE512(p + 3 * s + 8, c3);
        A512_64_MM(b0, d0); A512_64_MM(b1, d1); A512_64_MM(b2, d2); A512_64_MM(b3, d3);
        A564_V4(b0, b1, b2, b3); A564_V4(d0, d1, d2, d3);
        STORE512(q, b0);     STORE512(q + s, b1);     STORE512(q + 2 * s, b2);     STORE512(q + 3 * s, b3);
        STORE512(q + 8, d0); STORE512(q + s + 8, d1); STORE512(q + 2 * s + 8, d2); STORE512(q + 3 * s + 8, d3);
    }
}

/* Round 3 opening: mirror, column bits 1 and 0, then row bit m-1. */
TTSORT_NOINLINE static void A564_FN(fin_open3)(const A512_64_TY *x, A512_64_TY *dst, long long M) {
    long long H = M >> 1, s = 8 * H;
    for (long long i = 0; i < H; i += 8) {
        const A512_64_TY *p = A564_ROW(x, i), *q = A564_ROW(x, H - 4 - i);
        A512_64_TY *dp = A564_ROW(dst, i), *dq = A564_ROW(dst, H - 4 - i);
        __m512i a0 = LOAD512(p),     a1 = LOAD512(p + 8),     a2 = LOAD512(p + 16),     a3 = LOAD512(p + 24);
        __m512i c0 = LOAD512(p + s), c1 = LOAD512(p + s + 8), c2 = LOAD512(p + s + 16), c3 = LOAD512(p + s + 24);
        __m512i b0 = LOAD512(q),     b1 = LOAD512(q + 8),     b2 = LOAD512(q + 16),     b3 = LOAD512(q + 24);
        __m512i d0 = LOAD512(q + s), d1 = LOAD512(q + s + 8), d2 = LOAD512(q + s + 16), d3 = LOAD512(q + s + 24);
        A564_FLIP(A564_SW7, a0, d3); A564_FLIP(A564_SW7, a1, d2); A564_FLIP(A564_SW7, a2, d1); A564_FLIP(A564_SW7, a3, d0);
        A564_FLIP(A564_SW7, c0, b3); A564_FLIP(A564_SW7, c1, b2); A564_FLIP(A564_SW7, c2, b1); A564_FLIP(A564_SW7, c3, b0);
        A564_V4(a0, a1, a2, a3); A564_V4(c0, c1, c2, c3);
        A512_64_MM(a0, c0); A512_64_MM(a1, c1); A512_64_MM(a2, c2); A512_64_MM(a3, c3);
        STORE512(dp, a0);     STORE512(dp + 8, a1);     STORE512(dp + 16, a2);     STORE512(dp + 24, a3);
        STORE512(dp + s, c0); STORE512(dp + s + 8, c1); STORE512(dp + s + 16, c2); STORE512(dp + s + 24, c3);
        A564_V4(b0, b1, b2, b3); A564_V4(d0, d1, d2, d3);
        A512_64_MM(b0, d0); A512_64_MM(b1, d1); A512_64_MM(b2, d2); A512_64_MM(b3, d3);
        STORE512(dq, b0);     STORE512(dq + 8, b1);     STORE512(dq + 16, b2);     STORE512(dq + 24, b3);
        STORE512(dq + s, d0); STORE512(dq + s + 8, d1); STORE512(dq + s + 16, d2); STORE512(dq + s + 24, d3);
    }
}

/* Last compare on row bits and the closing stages of each round, on a register pair. */
#define A564_CLOSE1(a, b) do { A564_CX1(a, b); A512_64_MM(a, b); } while (0)
#define A564_CLOSE2(a, b) do { A564_CX1(a, b); A564_CX2(a, b); A512_64_MM(a, b); } while (0)
#define A564_CLOSE3(a, b) do { \
    A564_CX1(a, b); A564_CX2(a, b); A564_CX4(a, b); A512_64_MM(a, b); A564_PERM2(a, b, tt_ix0, tt_ix1); \
} while (0)

#define A564_LD8(v, p, s) \
    __m512i v##0 = LOAD512(p),             v##1 = LOAD512((p) + (s)); \
    __m512i v##2 = LOAD512((p) + 2 * (s)), v##3 = LOAD512((p) + 3 * (s)); \
    __m512i v##4 = LOAD512((p) + 4 * (s)), v##5 = LOAD512((p) + 5 * (s)); \
    __m512i v##6 = LOAD512((p) + 6 * (s)), v##7 = LOAD512((p) + 7 * (s))
#define A564_ST8(v, p, s) do { \
    STORE512(p, v##0);             STORE512((p) + (s), v##1); \
    STORE512((p) + 2 * (s), v##2); STORE512((p) + 3 * (s), v##3); \
    STORE512((p) + 4 * (s), v##4); STORE512((p) + 5 * (s), v##5); \
    STORE512((p) + 6 * (s), v##6); STORE512((p) + 7 * (s), v##7); \
} while (0)

/* Rounds 1 and 2: finish g = B >> LS registers per group, 1 << LS rows apart. */
#define A564_DEF_CLOSE(NAME, CL, LS) \
TTSORT_NOINLINE static void A564_FN(NAME)(A512_64_TY *x, long long B) { \
    const long long s = 8LL << (LS), g = B >> (LS); \
    for (long long e = 0; e < s; e += 8) { \
        A512_64_TY *p = x + e; \
        if (g == 8) { \
            A564_LD8(a, p, s); \
            A564_VMERGE8_TOP(a0, a1, a2, a3, a4, a5, a6, a7); \
            CL(a0, a1); CL(a2, a3); CL(a4, a5); CL(a6, a7); \
            A564_ST8(a, p, s); \
        } else { \
            A564_LD8(a, p, s); A564_LD8(b, p + 8 * s, s); \
            A512_64_MM(a0, b0); A512_64_MM(a1, b1); A512_64_MM(a2, b2); A512_64_MM(a3, b3); \
            A512_64_MM(a4, b4); A512_64_MM(a5, b5); A512_64_MM(a6, b6); A512_64_MM(a7, b7); \
            A564_VMERGE8_TOP(a0, a1, a2, a3, a4, a5, a6, a7); \
            CL(a0, a1); CL(a2, a3); CL(a4, a5); CL(a6, a7); \
            A564_ST8(a, p, s); \
            A564_VMERGE8_TOP(b0, b1, b2, b3, b4, b5, b6, b7); \
            CL(b0, b1); CL(b2, b3); CL(b4, b5); CL(b6, b7); \
            A564_ST8(b, p + 8 * s, s); \
        } \
    } \
}
A564_DEF_CLOSE(fin_close1, A564_CLOSE1, 1)
A564_DEF_CLOSE(fin_close2, A564_CLOSE2, 2)

/* Round 3: finish groups of g = B / 8 registers and write sorted 8-element segments.
 * Row 8*j + c holds segment j of column c. With out set, the segment goes to its sorted
 * place in out (M rows in total); otherwise rows stay put for tt512_permute_64B_inplace. */
TTSORT_NOINLINE static void A564_FN(fin_close3)(A512_64_TY *x, A512_64_TY *out, long long B,
                                                long long M, long long row, int down) {
    A564_XINDEX(down);
    const long long s = 64, g = B >> 3;
    long long step = s, col = 8;
    A512_64_TY *o = x;
    if (out) {
        step = 8; col = M; o = out + row;
        if (down) { step = -8; col = -M; o = out + 8 * M - 8 - row; }
    }
    /* Close a pair and store its two segments. */
    #define A564_PUT(j, a, b) do { \
        A564_CLOSE3(a, b); STORE512(o + (j) * step, a); STORE512(o + ((j) + 1) * step, b); \
    } while (0)
    /* Scratch rows are zeroed as soon as they are read. */
    #define A564_EAT(k) do { \
        if (out) for (long long tt_r = 0; tt_r < (k); tt_r++) STORE512(p + tt_r * s, _mm512_setzero_si512()); \
    } while (0)
    for (long long e = 0; e < s; e += 8, o += col) {
        A512_64_TY *p = x + e;
        if (g == 4) {
            __m512i a0 = LOAD512(p + 0 * s), a1 = LOAD512(p + 1 * s), a2 = LOAD512(p + 2 * s), a3 = LOAD512(p + 3 * s);
            A564_EAT(4);
            A512_64_MM(a0, a2); A512_64_MM(a1, a3);
            A564_PUT(0, a0, a1); A564_PUT(2, a2, a3);
        } else if (g == 8) {
            __m512i a0 = LOAD512(p + 0 * s), a1 = LOAD512(p + 1 * s), a2 = LOAD512(p + 2 * s), a3 = LOAD512(p + 3 * s);
            __m512i a4 = LOAD512(p + 4 * s), a5 = LOAD512(p + 5 * s), a6 = LOAD512(p + 6 * s), a7 = LOAD512(p + 7 * s);
            A564_EAT(8);
            A512_64_MM(a0, a4); A512_64_MM(a1, a5); A512_64_MM(a2, a6); A512_64_MM(a3, a7);
            A512_64_MM(a0, a2); A512_64_MM(a1, a3); A512_64_MM(a4, a6); A512_64_MM(a5, a7);
            A564_PUT(0, a0, a1); A564_PUT(2, a2, a3);
            A564_PUT(4, a4, a5); A564_PUT(6, a6, a7);
        } else {
            __m512i a0 = LOAD512(p + 0 * s), a1 = LOAD512(p + 1 * s), a2 = LOAD512(p + 2 * s), a3 = LOAD512(p + 3 * s);
            __m512i a4 = LOAD512(p + 4 * s), a5 = LOAD512(p + 5 * s), a6 = LOAD512(p + 6 * s), a7 = LOAD512(p + 7 * s);
            __m512i a8 = LOAD512(p + 8 * s), a9 = LOAD512(p + 9 * s), a10 = LOAD512(p + 10 * s), a11 = LOAD512(p + 11 * s);
            __m512i a12 = LOAD512(p + 12 * s), a13 = LOAD512(p + 13 * s), a14 = LOAD512(p + 14 * s), a15 = LOAD512(p + 15 * s);
            A564_EAT(16);
            A512_64_MM(a0, a8); A512_64_MM(a1, a9); A512_64_MM(a2, a10); A512_64_MM(a3, a11);
            A512_64_MM(a4, a12); A512_64_MM(a5, a13); A512_64_MM(a6, a14); A512_64_MM(a7, a15);
            A512_64_MM(a0, a4); A512_64_MM(a1, a5); A512_64_MM(a2, a6); A512_64_MM(a3, a7);
            A512_64_MM(a0, a2); A512_64_MM(a1, a3); A512_64_MM(a4, a6); A512_64_MM(a5, a7);
            A564_PUT(0, a0, a1); A564_PUT(2, a2, a3);
            A564_PUT(4, a4, a5); A564_PUT(6, a6, a7);
            A512_64_MM(a8, a12); A512_64_MM(a9, a13); A512_64_MM(a10, a14); A512_64_MM(a11, a15);
            A512_64_MM(a8, a10); A512_64_MM(a9, a11); A512_64_MM(a12, a14); A512_64_MM(a13, a15);
            A564_PUT(8, a8, a9); A564_PUT(10, a10, a11);
            A564_PUT(12, a12, a13); A564_PUT(14, a14, a15);
        }
    }
    #undef A564_PUT
    #undef A564_EAT
}

/* Vertical stages from row bit log2(B)-1 down to the closing kernel of the round. */
static void A564_FN(fin_rest)(A512_64_TY *x, A512_64_TY *out, long long B, int round,
                              long long M, long long row, int down) {
    long long g = B >> round;
    if (g <= 16) {
        if (round == 1)      A564_FN(fin_close1)(x, B);
        else if (round == 2) A564_FN(fin_close2)(x, B);
        else                 A564_FN(fin_close3)(x, out, B, M, row, down);
        return;
    }
    int r = (g <= 64 || B >= 1024) ? 4 : 8;
    long long P = B >> ((r == 4) ? 2 : 3);
    if (r == 4) A564_FN(2stage_4)(x, 8 * P, 0);
    else        A564_FN(3stage_8_up)(x, 8 * P, 8 * P);
    for (int i = 0; i < r; i++) A564_FN(fin_rest)(A564_ROW(x, P * i), out, P, round, M, row + P * i, down);
}

TTSORT_NOINLINE static void A564_FN(vpm_finish)(A512_64_TY *x, A512_64_TY *tmp, long long M, int down) {
    A512_64_TY *dst = tmp ? tmp : x, *out = tmp ? x : NULL;
    A564_FN(vpm_vsort)(x, M);
    A564_FN(fin_open1)(x, M);
    for (int i = 0; i < 8; i++) A564_FN(fin_rest)(A564_ROW(x, (M >> 3) * i), NULL, M >> 3, 1, M, 0, 0);
    A564_FN(fin_open2)(x, M);
    for (int i = 0; i < 4; i++) A564_FN(fin_rest)(A564_ROW(x, (M >> 2) * i), NULL, M >> 2, 2, M, 0, 0);
    A564_FN(fin_open3)(x, dst, M);
    for (int i = 0; i < 2; i++) A564_FN(fin_rest)(A564_ROW(dst, (M >> 1) * i), out, M >> 1, 3, M, (M >> 1) * i, down);
#if TTSORT_MAX_STACK_BYTES < 32768
    if (!tmp) tt512_permute_64B_inplace((unsigned char *)x, M, 3, down);
#endif
}

#if TTSORT_MAX_STACK_BYTES >= 32768
/* Openings for M = 3R rows: the leading row digit is ternary and is resolved by a full
 * three-element sort; mirroring maps digit t to 2 - t and flips every lower bit. */
TTSORT_NOINLINE static void A564_FN(fin_open1_3x)(A512_64_TY *x, long long R) {
    long long P = R >> 1, s = 8 * P;
    for (long long i = 0; i < P; i += 2) {
        A512_64_TY *p = A564_ROW(x, i), *q = A564_ROW(x, P - 1 - i);
        __m512i a0 = LOAD512(p),         a1 = LOAD512(p + s),     a2 = LOAD512(p + 2 * s);
        __m512i a3 = LOAD512(p + 3 * s), a4 = LOAD512(p + 4 * s), a5 = LOAD512(p + 5 * s);
        __m512i b0 = LOAD512(q),         b1 = LOAD512(q + s),     b2 = LOAD512(q + 2 * s);
        __m512i b3 = LOAD512(q + 3 * s), b4 = LOAD512(q + 4 * s), b5 = LOAD512(q + 5 * s);
        A564_FLIP(A564_SW1, a0, b5); A564_FLIP(A564_SW1, a1, b4); A564_FLIP(A564_SW1, a2, b3);
        A564_FLIP(A564_SW1, a3, b2); A564_FLIP(A564_SW1, a4, b1); A564_FLIP(A564_SW1, a5, b0);
        A564_S3(a0, a2, a4); A564_S3(a1, a3, a5);
        A512_64_MM(a0, a1); A512_64_MM(a2, a3); A512_64_MM(a4, a5);
        STORE512(p, a0);         STORE512(p + s, a1);     STORE512(p + 2 * s, a2);
        STORE512(p + 3 * s, a3); STORE512(p + 4 * s, a4); STORE512(p + 5 * s, a5);
        A564_S3(b0, b2, b4); A564_S3(b1, b3, b5);
        A512_64_MM(b0, b1); A512_64_MM(b2, b3); A512_64_MM(b4, b5);
        STORE512(q, b0);         STORE512(q + s, b1);     STORE512(q + 2 * s, b2);
        STORE512(q + 3 * s, b3); STORE512(q + 4 * s, b4); STORE512(q + 5 * s, b5);
    }
}

TTSORT_NOINLINE static void A564_FN(fin_open2_3x)(A512_64_TY *x, long long R) {
    long long s = 8 * R;
    for (long long i = 0; i < R; i += 4) {
        A512_64_TY *p = A564_ROW(x, i), *q = A564_ROW(x, R - 2 - i);
        __m512i a0 = LOAD512(p),     a1 = LOAD512(p + s),     a2 = LOAD512(p + 2 * s);
        __m512i c0 = LOAD512(p + 8), c1 = LOAD512(p + s + 8), c2 = LOAD512(p + 2 * s + 8);
        __m512i b0 = LOAD512(q),     b1 = LOAD512(q + s),     b2 = LOAD512(q + 2 * s);
        __m512i d0 = LOAD512(q + 8), d1 = LOAD512(q + s + 8), d2 = LOAD512(q + 2 * s + 8);
        A564_FLIP(A564_SW3, a0, d2); A564_FLIP(A564_SW3, a1, d1); A564_FLIP(A564_SW3, a2, d0);
        A564_FLIP(A564_SW3, c0, b2); A564_FLIP(A564_SW3, c1, b1); A564_FLIP(A564_SW3, c2, b0);
        A512_64_MM(a0, c0); A512_64_MM(a1, c1); A512_64_MM(a2, c2);
        A564_S3(a0, a1, a2); A564_S3(c0, c1, c2);
        STORE512(p, a0);     STORE512(p + s, a1);     STORE512(p + 2 * s, a2);
        STORE512(p + 8, c0); STORE512(p + s + 8, c1); STORE512(p + 2 * s + 8, c2);
        A512_64_MM(b0, d0); A512_64_MM(b1, d1); A512_64_MM(b2, d2);
        A564_S3(b0, b1, b2); A564_S3(d0, d1, d2);
        STORE512(q, b0);     STORE512(q + s, b1);     STORE512(q + 2 * s, b2);
        STORE512(q + 8, d0); STORE512(q + s + 8, d1); STORE512(q + 2 * s + 8, d2);
    }
}

TTSORT_NOINLINE static void A564_FN(fin_open3_3x)(const A512_64_TY *x, A512_64_TY *dst, long long R) {
    long long s = 8 * R;
    for (long long i = 0; i < R; i += 8) {
        for (long long t = 0; t < 3; t++) {
            /* Mirror and column bits 1 and 0; the ternary digit follows below. */
            const A512_64_TY *p = A564_ROW(x, t * R + i), *q = A564_ROW(x, (2 - t) * R + R - 4 - i);
            A512_64_TY *dp = A564_ROW(dst, t * R + i), *dq = A564_ROW(dst, (2 - t) * R + R - 4 - i);
            __m512i a0 = LOAD512(p), a1 = LOAD512(p + 8), a2 = LOAD512(p + 16), a3 = LOAD512(p + 24);
            __m512i b0 = LOAD512(q), b1 = LOAD512(q + 8), b2 = LOAD512(q + 16), b3 = LOAD512(q + 24);
            A564_FLIP(A564_SW7, a0, b3); A564_FLIP(A564_SW7, a1, b2);
            A564_FLIP(A564_SW7, a2, b1); A564_FLIP(A564_SW7, a3, b0);
            A564_V4(a0, a1, a2, a3); A564_V4(b0, b1, b2, b3);
            STORE512(dp, a0); STORE512(dp + 8, a1); STORE512(dp + 16, a2); STORE512(dp + 24, a3);
            STORE512(dq, b0); STORE512(dq + 8, b1); STORE512(dq + 16, b2); STORE512(dq + 24, b3);
        }
    }
    for (long long i = 0; i < s; i += 8) {
        __m512i a0 = LOAD512(dst + i), a1 = LOAD512(dst + s + i), a2 = LOAD512(dst + 2 * s + i);
        A564_S3(a0, a1, a2);
        STORE512(dst + i, a0); STORE512(dst + s + i, a1); STORE512(dst + 2 * s + i, a2);
    }
}

TTSORT_NOINLINE static void A564_FN(vpm_finish_3x)(A512_64_TY *x, A512_64_TY *tmp, long long M, int down) {
    long long R = 1LL << ttsort_ctz64((uint64_t)M);
    A564_FN(vpm_vsort)(x, M);
    A564_FN(fin_open1_3x)(x, R);
    for (int i = 0; i < 6; i++) A564_FN(fin_rest)(A564_ROW(x, (R >> 1) * i), NULL, R >> 1, 1, M, 0, 0);
    A564_FN(fin_open2_3x)(x, R);
    for (int i = 0; i < 3; i++) A564_FN(fin_rest)(A564_ROW(x, R * i), NULL, R, 2, M, 0, 0);
    A564_FN(fin_open3_3x)(x, tmp, R);
    for (int i = 0; i < 3; i++) A564_FN(fin_rest)(A564_ROW(tmp, R * i), x, R, 3, M, R * i, down);
}
#endif

#undef A564_ROW
#undef A564_V4
#undef A564_S3
#undef A564_CLOSE1
#undef A564_CLOSE2
#undef A564_CLOSE3
#undef A564_LD8
#undef A564_ST8
#undef A564_DEF_CLOSE

#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void A564_FN(vpm_leaf_l1)(A512_64_TY *x, long long n, int down) {
    TTSORT_ALIGN64 A512_64_TY tmp[4096];
    A564_FN(vpm_finish)(x, tmp, n >> 3, down);
    TT512_WIPED(tmp, (size_t)n * sizeof *tmp);
    TTSORT_WIPE_OS();
}
TTSORT_NOINLINE static void A564_FN(vpm_leaf_l1_3x)(A512_64_TY *x, long long n, int down) {
    TTSORT_ALIGN64 A512_64_TY tmp[3072];
    A564_FN(vpm_finish_3x)(x, tmp, n >> 3, down);
    TT512_WIPED(tmp, (size_t)n * sizeof *tmp);
    TTSORT_WIPE_OS();
}
#endif

static int A564_FN(vpm_sort_3pow2)(A512_64_TY *x, long long n, int down) {
    /* At 384, sort_3q2 on the in-place 256 kernel beats 48 rows. */
    if (n < 768) return 0;
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 3072) { A564_FN(vpm_leaf_l1_3x)(x, n, down); return 1; }
#endif
    (void)x; (void)down;
    return 0;
}

TTSORT_NOINLINE static void A564_FN(V_16)(A512_64_TY *x, int down) {
    A564_VIDX(down);
    __m512i v0 = LOAD512(x), v1 = LOAD512(x + 8);
    if (!down) {
        A564_VPAIR(v0, v1);
        STORE512(x, v0); STORE512(x + 8, v1);
    } else {
        A564_VPAIR_DN(v0, v1);
        STORE512(x, v0);
        STORE512(x + 8, v1);
    }
}

TTSORT_NOINLINE static void A564_FN(V_32)(A512_64_TY *x, int down) {
    A564_VIDX(down);
    __m512i v0=LOAD512(x), v1=LOAD512(x+8), v2=LOAD512(x+16), v3=LOAD512(x+24);
    if (!down) {
        A512_64_MM(v0, v2); A512_64_MM(v1, v3); A564_VPAIR(v0, v1); A564_VPAIR(v2, v3);
        STORE512(x, v0); STORE512(x+8, v1);
        STORE512(x+16, v2); STORE512(x+24, v3);
    } else {
        A512_64_MM(v2, v0); A512_64_MM(v3, v1);
        A564_VPAIR_DN(v0, v1); A564_VPAIR_DN(v2, v3);
        STORE512(x, v0); STORE512(x+8, v1);
        STORE512(x+16, v2); STORE512(x+24, v3);
    }
}

TTSORT_NOINLINE static void A564_FN(V_64)(A512_64_TY *x, int down) {
    A564_VIDX(down);
    __m512i v0=LOAD512(x), v1=LOAD512(x+8), v2=LOAD512(x+16), v3=LOAD512(x+24);
    __m512i v4=LOAD512(x+32), v5=LOAD512(x+40), v6=LOAD512(x+48), v7=LOAD512(x+56);
    if (!down) {
        A564_VMERGE8_TOP(v0,v1,v2,v3,v4,v5,v6,v7);
        A564_D1(A564_VPAIR, v0, v1, v2, v3, v4, v5, v6, v7);
        STORE512(x, v0); STORE512(x+8, v1);
        STORE512(x+16, v2); STORE512(x+24, v3);
        STORE512(x+32, v4); STORE512(x+40, v5);
        STORE512(x+48, v6); STORE512(x+56, v7);
    } else {
        A512_64_MM(v4,v0); A512_64_MM(v5,v1); A512_64_MM(v6,v2); A512_64_MM(v7,v3);
        A512_64_MM(v2,v0); A512_64_MM(v3,v1); A512_64_MM(v6,v4); A512_64_MM(v7,v5);
        A564_D1(A564_VPAIR_DN, v0, v1, v2, v3, v4, v5, v6, v7);
        STORE512(x, v0); STORE512(x+8, v1);
        STORE512(x+16, v2); STORE512(x+24, v3);
        STORE512(x+32, v4); STORE512(x+40, v5);
        STORE512(x+48, v6); STORE512(x+56, v7);
    }
}

/* Vertical bitonic stages over the registers v0 to v15. */
#define A564_MM_DN(a, b) A512_64_MM(b, a)
#define A564_V16_TOP(OP) do { A564_16D8(OP); A564_16D4(OP); A564_16D2(OP); } while (0)

TTSORT_NOINLINE static void A564_FN(V_128)(A512_64_TY *x, int down) {
    A564_VIDX(down);
    __m512i v0 = LOAD512(x + 0), v1 = LOAD512(x + 8), v2 = LOAD512(x + 16), v3 = LOAD512(x + 24);
    __m512i v4 = LOAD512(x + 32), v5 = LOAD512(x + 40), v6 = LOAD512(x + 48), v7 = LOAD512(x + 56);
    __m512i v8 = LOAD512(x + 64), v9 = LOAD512(x + 72), v10 = LOAD512(x + 80), v11 = LOAD512(x + 88);
    __m512i v12 = LOAD512(x + 96), v13 = LOAD512(x + 104), v14 = LOAD512(x + 112), v15 = LOAD512(x + 120);
    if (!down) { A564_V16_TOP(A512_64_MM); A564_16D1(A564_VPAIR); }
    else       { A564_V16_TOP(A564_MM_DN); A564_16D1(A564_VPAIR_DN); }
    STORE512(x + 0, v0); STORE512(x + 8, v1); STORE512(x + 16, v2); STORE512(x + 24, v3);
    STORE512(x + 32, v4); STORE512(x + 40, v5); STORE512(x + 48, v6); STORE512(x + 56, v7);
    STORE512(x + 64, v8); STORE512(x + 72, v9); STORE512(x + 80, v10); STORE512(x + 88, v11);
    STORE512(x + 96, v12); STORE512(x + 104, v13); STORE512(x + 112, v14); STORE512(x + 120, v15);
}

/* Four vertical stages in one pass over 16 streams p apart. */
TTSORT_NOINLINE static void A564_FN(4stage_16)(A512_64_TY *x, long long p, int down) {
    for (long long i = 0; i < p; i += 8) {
        A512_64_TY *q = x + i;
        __m512i v0 = LOAD512(q + 0 * p), v1 = LOAD512(q + 1 * p), v2 = LOAD512(q + 2 * p), v3 = LOAD512(q + 3 * p);
        __m512i v4 = LOAD512(q + 4 * p), v5 = LOAD512(q + 5 * p), v6 = LOAD512(q + 6 * p), v7 = LOAD512(q + 7 * p);
        __m512i v8 = LOAD512(q + 8 * p), v9 = LOAD512(q + 9 * p), v10 = LOAD512(q + 10 * p), v11 = LOAD512(q + 11 * p);
        __m512i v12 = LOAD512(q + 12 * p), v13 = LOAD512(q + 13 * p), v14 = LOAD512(q + 14 * p), v15 = LOAD512(q + 15 * p);
        if (!down) { A564_V16_TOP(A512_64_MM); A564_16D1(A512_64_MM); }
        else       { A564_V16_TOP(A564_MM_DN); A564_16D1(A564_MM_DN); }
        STORE512(q + 0 * p, v0); STORE512(q + 1 * p, v1); STORE512(q + 2 * p, v2); STORE512(q + 3 * p, v3);
        STORE512(q + 4 * p, v4); STORE512(q + 5 * p, v5); STORE512(q + 6 * p, v6); STORE512(q + 7 * p, v7);
        STORE512(q + 8 * p, v8); STORE512(q + 9 * p, v9); STORE512(q + 10 * p, v10); STORE512(q + 11 * p, v11);
        STORE512(q + 12 * p, v12); STORE512(q + 13 * p, v13); STORE512(q + 14 * p, v14); STORE512(q + 15 * p, v15);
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
    if (n == 128) { A564_FN(V_128)(x, down); return; }
    if (n == 256) {
        A564_FN(2stage_4)(x, 64, down);
        for (int i = 0; i < 4; i++) A564_FN(V_64)(x + 64 * i, down);
        return;
    }
    /* Stages of the next pass by log2(n / 128); three each above the table. A pass outside the
     * L1 cache costs about the same for one to three stages. */
    static const unsigned char tt_plan[8] = {0, 2, 2, 3, 4, 1, 2, 3};
    const int lg = ttsort_ctz64((uint64_t)n / 128), st = (lg < 8) ? tt_plan[lg] : 3, r = 1 << st;
    const long long p = n >> st;
    if (st == 1)      A564_FN(1stage_2)(x, p, down);
    else if (st == 2) A564_FN(2stage_4)(x, p, down);
    else if (st == 4) A564_FN(4stage_16)(x, p, down);
    else if (!down)   A564_FN(3stage_8_up)(x, p, p);
    else              A564_FN(3stage_8_down)(x, p);
    for (int i = 0; i < r; i++) A564_FN(V_pow2)(x + p * i, p, down);
}

/* One operation over the pairs (k, k + d) of the registers v0 to v7. */
#define A564_GD4(OP, v) do { OP(v##0, v##4); OP(v##1, v##5); OP(v##2, v##6); OP(v##3, v##7); } while (0)
#define A564_GD2(OP, v) do { OP(v##0, v##2); OP(v##1, v##3); OP(v##4, v##6); OP(v##5, v##7); } while (0)
#define A564_GD1(OP, v) do { OP(v##0, v##1); OP(v##2, v##3); OP(v##4, v##5); OP(v##6, v##7); } while (0)
/* Load or store rows r + (0 or s2) + (0 or s1) + (0 or s0) as v0 to v7. */
#define A564_LDG(v, p, r, s2, s1, s0) do { \
    v##0 = LOAD512((p) + 8 * (r)); v##1 = LOAD512((p) + 8 * ((r) + (s0))); \
    v##2 = LOAD512((p) + 8 * ((r) + (s1))); v##3 = LOAD512((p) + 8 * ((r) + (s1) + (s0))); \
    v##4 = LOAD512((p) + 8 * ((r) + (s2))); v##5 = LOAD512((p) + 8 * ((r) + (s2) + (s0))); \
    v##6 = LOAD512((p) + 8 * ((r) + (s2) + (s1))); v##7 = LOAD512((p) + 8 * ((r) + (s2) + (s1) + (s0))); \
} while (0)
#define A564_STG(v, p, r, s2, s1, s0) do { \
    STORE512((p) + 8 * (r), v##0); STORE512((p) + 8 * ((r) + (s0)), v##1); \
    STORE512((p) + 8 * ((r) + (s1)), v##2); STORE512((p) + 8 * ((r) + (s1) + (s0)), v##3); \
    STORE512((p) + 8 * ((r) + (s2)), v##4); STORE512((p) + 8 * ((r) + (s2) + (s0)), v##5); \
    STORE512((p) + 8 * ((r) + (s2) + (s1)), v##6); STORE512((p) + 8 * ((r) + (s2) + (s1) + (s0)), v##7); \
} while (0)

/* Column merges for M = 32 rows. The rounds are those of the kernels above, cut into passes so
 * that each one covers four index bits with 16 registers, mirroring included: a pass runs from
 * the middle of one round into the next. a and b hold rows that mirror onto each other. */
/* Round 1: mirror, row bits 4 to 2. */
TTSORT_NOINLINE static void A564_FN(m32_a)(A512_64_TY *x) {
    __m512i a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
    for (int g = 0; g < 2; g++) {
        A564_LDG(a, x, 2 * g, 16, 8, 4); A564_LDG(b, x, 3 - 2 * g, 16, 8, 4);
        A564_FLIP(A564_SW1, a0, b7); A564_FLIP(A564_SW1, a1, b6); A564_FLIP(A564_SW1, a2, b5); A564_FLIP(A564_SW1, a3, b4);
        A564_FLIP(A564_SW1, a4, b3); A564_FLIP(A564_SW1, a5, b2); A564_FLIP(A564_SW1, a6, b1); A564_FLIP(A564_SW1, a7, b0);
        A564_GD4(A512_64_MM, a); A564_GD4(A512_64_MM, b);
        A564_GD2(A512_64_MM, a); A564_GD2(A512_64_MM, b);
        A564_GD1(A512_64_MM, a); A564_GD1(A512_64_MM, b);
        A564_STG(a, x, 2 * g, 16, 8, 4); A564_STG(b, x, 3 - 2 * g, 16, 8, 4);
    }
}

/* Round 1: row bits 1 and 0. Round 2: mirror, column bit 0, row bit 4. */
TTSORT_NOINLINE static void A564_FN(m32_b)(A512_64_TY *x) {
    __m512i a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
    for (int g = 0; g < 2; g++) {
        A564_LDG(a, x, 4 * g, 16, 2, 1); A564_LDG(b, x, 12 - 4 * g, 16, 2, 1);
        A564_GD2(A564_CX1, a); A564_GD2(A564_CX1, b);
        A564_GD2(A512_64_MM, a); A564_GD2(A512_64_MM, b);
        A564_FLIP(A564_SW3, a0, b7); A564_FLIP(A564_SW3, a1, b6); A564_FLIP(A564_SW3, a4, b3); A564_FLIP(A564_SW3, a5, b2);
        A564_FLIP(A564_SW3, b0, a7); A564_FLIP(A564_SW3, b1, a6); A564_FLIP(A564_SW3, b4, a3); A564_FLIP(A564_SW3, b5, a2);
        A564_GD1(A512_64_MM, a); A564_GD1(A512_64_MM, b);
        A564_GD4(A512_64_MM, a); A564_GD4(A512_64_MM, b);
        A564_STG(a, x, 4 * g, 16, 2, 1); A564_STG(b, x, 12 - 4 * g, 16, 2, 1);
    }
}

/* Round 2: row bits 3 to 0. Round 3: mirror, column bit 1. */
TTSORT_NOINLINE static void A564_FN(m32_c)(A512_64_TY *x) {
    __m512i a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
    for (int g = 0; g < 2; g++) {
        A564_LDG(a, x, g, 8, 4, 2); A564_LDG(b, x, 17 - g, 8, 4, 2);
        A564_GD4(A512_64_MM, a); A564_GD4(A512_64_MM, b);
        A564_GD2(A564_CX1, a); A564_GD2(A564_CX1, b);
        A564_GD2(A564_CX2, a); A564_GD2(A564_CX2, b);
        A564_GD2(A512_64_MM, a); A564_GD2(A512_64_MM, b);
        A564_FLIP(A564_SW7, a0, b7); A564_FLIP(A564_SW7, a1, b6); A564_FLIP(A564_SW7, a4, b3); A564_FLIP(A564_SW7, a5, b2);
        A564_FLIP(A564_SW7, b0, a7); A564_FLIP(A564_SW7, b1, a6); A564_FLIP(A564_SW7, b4, a3); A564_FLIP(A564_SW7, b5, a2);
        A564_GD1(A512_64_MM, a); A564_GD1(A512_64_MM, b);
        A564_STG(a, x, g, 8, 4, 2); A564_STG(b, x, 17 - g, 8, 4, 2);
    }
}

/* Round 3: column bit 0, row bits 4 to 0, and the final permute. Group g is rows 4 * g + k (a) and
 * the same two rows up (b); it produces sixteen sorted runs of 8 in a row. The half of the
 * second group that those overwrite is read first. */
#define A564_SWAP(a, b) do { const __m512i tt_t = (a); (a) = (b); (b) = tt_t; } while (0)
#define A564_M32_LAST(a) do { \
    A564_GD1(A512_64_MM, a); A564_GD4(A512_64_MM, a); A564_GD2(A564_CX1, a); A564_GD2(A564_CX2, a); \
    A564_GD2(A564_CX4, a); A564_GD2(A512_64_MM, a); \
} while (0)
#define A564_LDQ(v, w, r) do { \
    v##0 = LOAD512(x + 8 * (r)); v##1 = LOAD512(x + 8 * ((r) + 1)); \
    v##2 = LOAD512(x + 8 * ((r) + 8)); v##3 = LOAD512(x + 8 * ((r) + 9)); \
    w##0 = LOAD512(x + 8 * ((r) + 2)); w##1 = LOAD512(x + 8 * ((r) + 3)); \
    w##2 = LOAD512(x + 8 * ((r) + 10)); w##3 = LOAD512(x + 8 * ((r) + 11)); \
} while (0)
#define A564_LDH(v, w, r) do { \
    v##4 = LOAD512(x + 8 * (r)); v##5 = LOAD512(x + 8 * ((r) + 1)); \
    v##6 = LOAD512(x + 8 * ((r) + 8)); v##7 = LOAD512(x + 8 * ((r) + 9)); \
    w##4 = LOAD512(x + 8 * ((r) + 2)); w##5 = LOAD512(x + 8 * ((r) + 3)); \
    w##6 = LOAD512(x + 8 * ((r) + 10)); w##7 = LOAD512(x + 8 * ((r) + 11)); \
} while (0)
TTSORT_NOINLINE static void A564_FN(m32_d)(A512_64_TY *x, int down) {
    __m512i a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
    __m512i c0, c1, c2, c3, c4, c5, c6, c7, d0, d1, d2, d3, d4, d5, d6, d7;
    A564_XINDEX(down);
    A564_LDQ(a, b, 0); A564_LDH(a, b, 16);
    A512_64_TY *const o = down ? x + 248 : x;
    const long long s = down ? -8 : 8;
    A564_M32_LAST(a); A564_M32_LAST(b);
    TT512_BARRIER();
    A564_LDQ(c, d, down ? 20 : 4);
    A564_OUT(a0, a2, 0, 1); A564_OUT(a4, a6, 2, 3);
    A564_OUT(a1, a3, 4, 5); A564_OUT(a5, a7, 6, 7);
    A564_OUT(b0, b2, 8, 9); A564_OUT(b4, b6, 10, 11);
    A564_OUT(b1, b3, 12, 13); A564_OUT(b5, b7, 14, 15);
    TT512_BARRIER();
    A564_LDH(c, d, down ? 4 : 20);
    if (down) { A564_GD4(A564_SWAP, c); A564_GD4(A564_SWAP, d); }
    A564_M32_LAST(c); A564_M32_LAST(d);
    A564_OUT(c0, c2, 16, 17); A564_OUT(c4, c6, 18, 19);
    A564_OUT(c1, c3, 20, 21); A564_OUT(c5, c7, 22, 23);
    A564_OUT(d0, d2, 24, 25); A564_OUT(d4, d6, 26, 27);
    A564_OUT(d1, d3, 28, 29); A564_OUT(d5, d7, 30, 31);
}
#undef A564_M32_LAST
#undef A564_LDQ
#undef A564_LDH
#undef A564_SWAP

TTSORT_NOINLINE static void A564_FN(sort_m32)(A512_64_TY *x, int down) {
    A564_FN(vpm_vsort)(x, 32);
    A564_FN(m32_a)(x); A564_FN(m32_b)(x); A564_FN(m32_c)(x);
    A564_FN(m32_d)(x, down);
}
/* The same for M = 64 rows, in five passes. The third and fourth pass exchange row bits so that
 * the last one reads and writes whole blocks of 16 rows in place. With down set they also
 * reverse the order of those blocks. Row bits below are named by their old place. */
#define A564_GAB(OP, a, b) do { \
    OP(a##0, b##0); OP(a##1, b##1); OP(a##2, b##2); OP(a##3, b##3); \
    OP(a##4, b##4); OP(a##5, b##5); OP(a##6, b##6); OP(a##7, b##7); \
} while (0)
/* Round 1: mirror, row bits 5 to 3. */
TTSORT_NOINLINE static void A564_FN(m64_a)(A512_64_TY *x) {
    __m512i a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
    for (int g = 0; g < 4; g++) {
        A564_LDG(a, x, 2 * g, 32, 16, 8); A564_LDG(b, x, 7 - 2 * g, 32, 16, 8);
        A564_FLIP(A564_SW1, a0, b7); A564_FLIP(A564_SW1, a1, b6); A564_FLIP(A564_SW1, a2, b5); A564_FLIP(A564_SW1, a3, b4);
        A564_FLIP(A564_SW1, a4, b3); A564_FLIP(A564_SW1, a5, b2); A564_FLIP(A564_SW1, a6, b1); A564_FLIP(A564_SW1, a7, b0);
        A564_GD4(A512_64_MM, a); A564_GD4(A512_64_MM, b);
        A564_GD2(A512_64_MM, a); A564_GD2(A512_64_MM, b);
        A564_GD1(A512_64_MM, a); A564_GD1(A512_64_MM, b);
        A564_STG(a, x, 2 * g, 32, 16, 8); A564_STG(b, x, 7 - 2 * g, 32, 16, 8);
    }
}

/* Round 1: row bits 2 to 0. Round 2: mirror, column bit 0. */
TTSORT_NOINLINE static void A564_FN(m64_b)(A512_64_TY *x) {
    __m512i a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
    for (int g = 0; g < 4; g++) {
        A564_LDG(a, x, 8 * g, 4, 2, 1); A564_LDG(b, x, 56 - 8 * g, 4, 2, 1);
        A564_GD4(A512_64_MM, a); A564_GD4(A512_64_MM, b);
        A564_GD2(A564_CX1, a); A564_GD2(A564_CX1, b);
        A564_GD2(A512_64_MM, a); A564_GD2(A512_64_MM, b);
        A564_FLIP(A564_SW3, a0, b7); A564_FLIP(A564_SW3, a1, b6); A564_FLIP(A564_SW3, a4, b3); A564_FLIP(A564_SW3, a5, b2);
        A564_FLIP(A564_SW3, b0, a7); A564_FLIP(A564_SW3, b1, a6); A564_FLIP(A564_SW3, b4, a3); A564_FLIP(A564_SW3, b5, a2);
        A564_GD1(A512_64_MM, a); A564_GD1(A512_64_MM, b);
        A564_STG(a, x, 8 * g, 4, 2, 1); A564_STG(b, x, 56 - 8 * g, 4, 2, 1);
    }
}

/* Round 2: row bits 5 to 0. Row bits 5, 4 and 2 move to 4, 2 and 5. */
TTSORT_NOINLINE static void A564_FN(m64_c)(A512_64_TY *x, int down) {
    const int e = down ? 32 : 0;
    __m512i a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
    for (int g = 0; g < 4; g++) {
        A564_LDG(a, x, g, 32, 16, 8); A564_LDG(b, x, g + 4, 32, 16, 8);
        A564_GD4(A512_64_MM, a); A564_GD4(A512_64_MM, b);
        A564_GD2(A512_64_MM, a); A564_GD2(A512_64_MM, b);
        A564_GD1(A512_64_MM, a); A564_GD1(A512_64_MM, b);
        A564_GAB(A564_CX1, a, b);
        A564_GAB(A564_CX2, a, b);
        A564_GAB(A512_64_MM, a, b);
        A564_STG(a, x, g + e, 16, 4, 8); A564_STG(b, x, g + 32 - e, 16, 4, 8);
    }
}

/* Round 3: mirror, column bits 1 and 0, row bit 5. Row bits 5 and 1 trade places. */
TTSORT_NOINLINE static void A564_FN(m64_d)(A512_64_TY *x, int down) {
    const int e = down ? 16 : 0, s = down ? -16 : 16;
    __m512i a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
    for (int g = 0; g < 4; g++) {
        const int r = 4 * g + (down ? 32 : 0);
        A564_LDG(a, x, r, 16, 2, 1); A564_LDG(b, x, 44 - r, 16, 2, 1);
        A564_FLIP(A564_SW7, a0, b7); A564_FLIP(A564_SW7, a1, b6); A564_FLIP(A564_SW7, a2, b5); A564_FLIP(A564_SW7, a3, b4);
        A564_FLIP(A564_SW7, a4, b3); A564_FLIP(A564_SW7, a5, b2); A564_FLIP(A564_SW7, a6, b1); A564_FLIP(A564_SW7, a7, b0);
        A564_GD2(A512_64_MM, a); A564_GD2(A512_64_MM, b);
        A564_GD1(A512_64_MM, a); A564_GD1(A512_64_MM, b);
        A564_GD4(A512_64_MM, a); A564_GD4(A512_64_MM, b);
        A564_STG(a, x, r + e, 2, s, 1); A564_STG(b, x, 44 - r + e, 2, s, 1);
    }
}

/* Round 3: row bits 4 to 0, and the final permute. */
TTSORT_NOINLINE static void A564_FN(m64_e)(A512_64_TY *x, int down) {
    __m512i a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
    A564_XINDEX(down);
    const long long s = down ? -8 : 8;
    for (int g = 0; g < 4; g++, x += 128) {
        A512_64_TY *const o = down ? x + 120 : x;
        A564_LDG(a, x, 0, 4, 8, 2); A564_LDG(b, x, 1, 4, 8, 2);
        A564_GD4(A512_64_MM, a); A564_GD2(A564_CX1, a); A564_GD2(A564_CX2, a); A564_GD2(A564_CX4, a); A564_GD2(A512_64_MM, a);
        A564_GD4(A512_64_MM, b); A564_GD2(A564_CX1, b); A564_GD2(A564_CX2, b); A564_GD2(A564_CX4, b); A564_GD2(A512_64_MM, b);
        A564_OUT(a0, a2, 0, 1); A564_OUT(a4, a6, 2, 3);
        A564_OUT(a1, a3, 4, 5); A564_OUT(a5, a7, 6, 7);
        A564_OUT(b0, b2, 8, 9); A564_OUT(b4, b6, 10, 11);
        A564_OUT(b1, b3, 12, 13); A564_OUT(b5, b7, 14, 15);
    }
}

TTSORT_NOINLINE static void A564_FN(sort_m64)(A512_64_TY *x, int down) {
    A564_FN(vpm_vsort)(x, 64);
    A564_FN(m64_a)(x); A564_FN(m64_b)(x); A564_FN(m64_c)(x, down); A564_FN(m64_d)(x, down);
    A564_FN(m64_e)(x, down);
}
#undef A564_GAB
#undef A564_GD4
#undef A564_GD2
#undef A564_GD1
#undef A564_LDG
#undef A564_STG

TTSORT_NOINLINE static void A564_FN(sort_pow2)(A512_64_TY *x, long long n, int down) {
    if (n <= 1) return;
    if (n == 2)   { if (!down) A564_SMM(x[0], x[1]); else A564_SMM(x[1], x[0]); return; }
    if (n == 4)   { A512_64_SORT_SMALL(x, 4); if (down) A564_FN(reverse)(x, 4); return; }
    if (n == 8)   { __m512i v = A564_FN(sort_8_reg)(LOAD512(x)); if (down) v = tt512_rev8_i64(v); STORE512(x, v); return; }
    if (n == 16)  { A564_FN(sort_16)(x, down); return; }
    if (n == 32)  { A564_FN(sort_32)(x, down); return; }
    if (n == 64)  { A564_FN(sort_64)(x, down); return; }
    if (n == 128) { A564_FN(sort_128)(x, down); return; }
    if (n == 256) { A564_FN(sort_m32)(x, down); return; }
    if (n == 512) { A564_FN(sort_m64)(x, down); return; }
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 4096) { A564_FN(vpm_leaf_l1)(x, n, down); return; }
#endif
#if TTSORT_MAX_STACK_BYTES < 32768
    if (n <= TT512_INPLACE_MAX_N) { A564_FN(vpm_finish)(x, NULL, n >> 3, down); return; }
#endif
    long long h = n >> 1;
    A564_FN(sort_pow2)(x, h, !down);
    A564_FN(sort_pow2)(x + h, h, down);
    A564_FN(V_pow2)(x, n, down);
    TTSORT_WIPE_OS();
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
    TT512_BARRIER();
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
    TTSORT_WIPE_OS();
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
            case 64:  A564_FN(sort_64)(x, 0); TTSORT_WIPE_OS(); return;
            case 128: A564_FN(sort_128)(x, 0); TTSORT_WIPE_OS(); return;
            default:  A564_FN(sort_pow2)(x, n, 0); TTSORT_WIPE_OS(); return;
        }
    }
    if (n <= 7)   { A512_64_SORT_SMALL(x, n); return; }
    if (n < 16)   { A564_FN(sort_8to16)(x, n); return; }
    if (n < 32)   { A564_FN(sort_16to32)(x, n); return; }
    if (n < 64)   { A564_FN(sort_32to64)(x, n); TTSORT_WIPE_OS(); return; }
    if (n <= 96)  { A564_FN(sort_pad96)(x, n); TTSORT_WIPE_OS(); return; }
    if (n < 128)  { A564_FN(sort_64to128)(x, n); TTSORT_WIPE_OS(); return; }
    if (n >= 217 && n < 256) {
        A564_FN(sort_pow2)(x, 128, 1);
        A564_FN(sort_64to128)(x + 128, n - 128);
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
        TTSORT_WIPE_OS();
        return;
    }
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n >= 449 && n < 512) { A564_FN(sort_pad)(x, n, 512); TTSORT_WIPE_OS(); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n >= 721 && n < 768) { A564_FN(sort_pad)(x, n, 768); TTSORT_WIPE_OS(); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 8192
    if (n >= 881 && n < 1024){ A564_FN(sort_pad)(x, n, 1024); TTSORT_WIPE_OS(); return; }
#endif
    A564_FN(sort_tail)(x, n);
    TTSORT_WIPE_OS();
}

#undef A564_CAT2
#undef A564_MM_DN
#undef A564_V16_TOP
#undef A564_CAT
#undef A564_FN
#undef A564_SORT128_CORE
#undef A564_PUB_SORT
#undef A564_SMM
#undef A564_X1
#undef A564_X2
#undef A564_X4
#undef A564_SW1
#undef A564_SW3
#undef A564_SW7
#undef A564_CEMIX
#undef A564_CX1
#undef A564_CX2
#undef A564_CX4
#undef A564_VMERGE8_TOP
#undef A564_VPAIR_DN
#undef A564_16D8
#undef A564_16D4
#undef A564_16D2
#undef A564_16D1
#undef A564_PERM2
#undef A564_XINDEX
#undef A564_FLIP
#undef A564_VIDX
#undef A564_VPAIR
#undef A564_D4
#undef A564_D2
#undef A564_D1
#undef A564_PX
#undef A564_OUT
#undef A564_SORT16_CORE
#undef A564_YSORT16
#undef A564_YFLIP1
#undef A564_YFLIP3
#undef A564_YSPLIT1
#undef A564_YX1
#undef A564_YX2
#undef A564_YREV
#undef A564_SORT32_CORE
#undef A564_VMERGE8_REG
#undef A564_SORT64_CORE
#undef A512_64_PFX
#undef A512_64_TY
#undef A512_64_MIN
#undef A512_64_STEP
#undef A512_64_MM
#undef A512_64_MM256
#undef A512_64_INF
#undef A512_64_SCALAR_MM
#undef A512_64_SORT_SMALL
#ifdef A512_64_NATIVE_UINT
#undef A512_64_NATIVE_UINT
#endif
