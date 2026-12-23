/* AVX-512 backend for int32x16, uint32x16, int64x8, and uint64x8. */
#include "ttsort_internal.h"
#include <immintrin.h>

/* 512-bit vector max given the matching min. On Intel every 512-bit integer min and
 * max of one width issues on a single port (port 0 for 32-bit, port 5 for 64-bit),
 * so a min/max pair costs two cycles. max(a, b) == a ^ b ^ min(a, b) is one vpternlog,
 * which issues on either port, so the pair sustains one per cycle. */
#define TTSORT_HI512(lo, a, b)             _mm512_ternarylogic_epi64((a), (b), (lo), 0x96)

#define LOAD512(p)     _mm512_loadu_si512((const void *)(p))
#define STORE512(p, v) _mm512_storeu_si512((void *)(p), (v))

#if defined(__GNUC__) || defined(__clang__)
#define TT512_HIDE(v) __asm__("" : "+r"(v))
#else
#define TT512_HIDE(v) ((void)(v))
#endif

#define MINMAX32_512(a, b) do { \
    __m512i tt_lo = _mm512_min_epi32((a), (b)); \
    (b) = _mm512_max_epi32((a), (b)); \
    (a) = tt_lo; \
} while (0)

#define MINMAX32U_512(a, b) do { \
    __m512i tt_lo = _mm512_min_epu32((a), (b)); \
    (b) = _mm512_max_epu32((a), (b)); \
    (a) = tt_lo; \
} while (0)

#define MINMAX64_512(a, b) do { \
    __m512i tt_lo = _mm512_min_epi64((a), (b)); \
    (b) = _mm512_max_epi64((a), (b)); \
    (a) = tt_lo; \
} while (0)

#define MINMAX64U_512(a, b) do { \
    __m512i tt_lo = _mm512_min_epu64((a), (b)); \
    (b) = _mm512_max_epu64((a), (b)); \
    (a) = tt_lo; \
} while (0)

#define SPLIT512_EO(a, b) do { \
    __m512 tt_fa = _mm512_castsi512_ps(a), tt_fb = _mm512_castsi512_ps(b); \
    (a) = _mm512_castps_si512(_mm512_shuffle_ps(tt_fa, tt_fb, 0x88)); \
    (b) = _mm512_castps_si512(_mm512_shuffle_ps(tt_fa, tt_fb, 0xDD)); \
} while (0)
#define SPLIT512_U64(a, b) do { \
    __m512i tt_t = _mm512_unpacklo_epi64((a), (b)); \
    (b) = _mm512_unpackhi_epi64((a), (b)); (a) = tt_t; \
} while (0)
#define SPLIT512_Q128(a, b) do { \
    __m512i tt_t = _mm512_shuffle_i32x4((a), (b), 0x88); \
    (b) = _mm512_shuffle_i32x4((a), (b), 0xDD); (a) = tt_t; \
} while (0)
#define SPLIT512_H256(a, b) do { \
    __m512i tt_t = _mm512_shuffle_i32x4((a), (b), 0x44); \
    (b) = _mm512_shuffle_i32x4((a), (b), 0xEE); (a) = tt_t; \
} while (0)
#define SPLIT512_Q128_64(a, b) do { \
    __m512i tt_t = _mm512_shuffle_i64x2((a), (b), 0x88); \
    (b) = _mm512_shuffle_i64x2((a), (b), 0xDD); (a) = tt_t; \
} while (0)
#define SPLIT512_H256_64(a, b) do { \
    __m512i tt_t = _mm512_shuffle_i64x2((a), (b), 0x44); \
    (b) = _mm512_shuffle_i64x2((a), (b), 0xEE); (a) = tt_t; \
} while (0)

TTSORT_UNUSED static inline __mmask16 tt512_mask16(long long rem) {
    long long c = (rem < 0) ? 0 : ((rem > 16) ? 16 : rem);
    return (__mmask16)((1u << c) - 1u);
}

TTSORT_UNUSED static inline __mmask8 tt512_mask8(long long rem) {
    long long c = (rem < 0) ? 0 : ((rem > 8) ? 8 : rem);
    return (__mmask8)((1u << c) - 1u);
}

TTSORT_UNUSED static inline __m512i tt512_rev16_i32(__m512i v) {
    const __m512i idx = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    return _mm512_permutexvar_epi32(idx, v);
}

TTSORT_UNUSED static inline __m512i tt512_rev8_i64(__m512i v) {
    const __m512i idx = _mm512_setr_epi64(7,6,5,4,3,2,1,0);
    return _mm512_permutexvar_epi64(idx, v);
}

TTSORT_UNUSED static inline __m512i tt512_32_float_flip_vec(__m512i v) {
    return _mm512_xor_si512(v, _mm512_srli_epi32(_mm512_srai_epi32(v, 31), 1));
}

TTSORT_UNUSED static inline __m512i tt512_64_float_flip_vec(__m512i v) {
    return _mm512_xor_si512(v, _mm512_srli_epi64(_mm512_srai_epi64(v, 63), 1));
}

/* In-place multi-cycle 64-byte ZMM vector transpose: pi(b*W + c) = c*B + b (M = B*W). */
#define TT512_MPTR(base, off, m) ((base) + ((m) ? (off) : 0))

#if TTSORT_MAX_STACK_BYTES >= 2048
#define TT512_VIS_WORDS      256
#define TT512_INPLACE_MAX_M  16384LL
#else
#define TT512_VIS_WORDS      16
#define TT512_INPLACE_MAX_M  1024LL
#endif

TTSORT_NOINLINE static void tt512_permute_64B_inplace(unsigned char *buf, long long M, int logW, int down) {
    long long W = 1LL << logW;
    long long B = M >> logW;
    if (B == W) {
        /* Square B == W: disjoint 2-cycles (swaps), zero bitmap. */
        for (long long b = 0; b < W; b++) {
            for (long long c = b + 1; c < W; c++) {
                long long i0 = (b << logW) | c;
                long long i1 = (c << logW) | b;
                __m512i v0 = LOAD512(buf + (i0 << 6));
                __m512i v1 = LOAD512(buf + (i1 << 6));
                STORE512(buf + (i0 << 6), v1);
                STORE512(buf + (i1 << 6), v0);
            }
        }
    } else if (B == (W << logW)) {
        /* Cube B == W^2 (e.g. M=4096 i32, M=512 i64): disjoint 3-cycles, zero bitmap. */
        int logW2 = logW << 1;
        for (long long x = 0; x < W; x++) {
            for (long long y = 0; y < W; y++) {
                for (long long z = 0; z < W; z++) {
                    long long i0 = (x << logW2) | (y << logW) | z;
                    long long i1 = (z << logW2) | (x << logW) | y;
                    long long i2 = (y << logW2) | (z << logW) | x;
                    if (i0 < i1 && i0 < i2) {
                        __m512i v0 = LOAD512(buf + (i0 << 6));
                        __m512i v1 = LOAD512(buf + (i1 << 6));
                        __m512i v2 = LOAD512(buf + (i2 << 6));
                        STORE512(buf + (i1 << 6), v0);
                        STORE512(buf + (i2 << 6), v1);
                        STORE512(buf + (i0 << 6), v2);
                    }
                }
            }
        }
    } else if (B == (W << (logW << 1))) {
        /* 4th-power B == W^3 (e.g. M=4096 i64): disjoint 4-cycles, zero bitmap. */
        int lw2 = logW << 1, lw3 = logW * 3;
        for (long long a = 0; a < W; a++) {
            for (long long b = 0; b < W; b++) {
                for (long long c = 0; c < W; c++) {
                    for (long long d = 0; d < W; d++) {
                        long long i0 = (a << lw3) | (b << lw2) | (c << logW) | d;
                        long long i1 = (d << lw3) | (a << lw2) | (b << logW) | c;
                        long long i2 = (c << lw3) | (d << lw2) | (a << logW) | b;
                        long long i3 = (b << lw3) | (c << lw2) | (d << logW) | a;
                        if (i0 < i1 && i0 < i2 && i0 < i3) {
                            __m512i v0 = LOAD512(buf + (i0 << 6));
                            __m512i v1 = LOAD512(buf + (i1 << 6));
                            __m512i v2 = LOAD512(buf + (i2 << 6));
                            __m512i v3 = LOAD512(buf + (i3 << 6));
                            STORE512(buf + (i1 << 6), v0);
                            STORE512(buf + (i2 << 6), v1);
                            STORE512(buf + (i3 << 6), v2);
                            STORE512(buf + (i0 << 6), v3);
                        } else if (i0 == i2 && i0 < i1) {
                            __m512i v0 = LOAD512(buf + (i0 << 6));
                            __m512i v1 = LOAD512(buf + (i1 << 6));
                            STORE512(buf + (i1 << 6), v0);
                            STORE512(buf + (i0 << 6), v1);
                        }
                    }
                }
            }
        }
    } else {
        uint64_t vis[TT512_VIS_WORDS];
        size_t words = (size_t)((M + 63) >> 6);
        memset(vis, 0, words * sizeof(uint64_t));
        int logB = ttsort_ctz64((uint64_t)B);
        long long wmask = W - 1;
        for (long long start = 1; start < M - 1; start++) {
            if ((vis[start >> 6] >> (start & 63)) & 1ULL) continue;
            long long nxt = ((start & wmask) << logB) | (start >> logW);
            vis[start >> 6] |= 1ULL << (start & 63);
            if (nxt == start) continue;
            __m512i cur = LOAD512(buf + (start << 6));
            long long idx = nxt;
            while (idx != start) {
                __m512i tmp = LOAD512(buf + (idx << 6));
                STORE512(buf + (idx << 6), cur);
                cur = tmp;
                vis[idx >> 6] |= 1ULL << (idx & 63);
                idx = ((idx & wmask) << logB) | (idx >> logW);
            }
            STORE512(buf + (start << 6), cur);
        }
    }
    if (down) {
        for (long long i = 0, j = M - 1; i < j; i++, j--) {
            __m512i a = LOAD512(buf + (i << 6));
            __m512i b = LOAD512(buf + (j << 6));
            STORE512(buf + (i << 6), b);
            STORE512(buf + (j << 6), a);
        }
    }
}

#if !defined(TTSORT_SUPERCOP_INT64_ONLY) && !defined(TTSORT_SUPERCOP_UINT64_ONLY)
/* Zero-spill in-register V_16 + 16x16 transpose macros for 32-bit AVX-512 VPM-Sort. */
#define TT512_UNPK32(a, b) do { \
    __m512i tt_a = (a), tt_b = (b); \
    (a) = _mm512_unpacklo_epi32(tt_a, tt_b); \
    (b) = _mm512_unpackhi_epi32(tt_a, tt_b); \
} while (0)
#define TT512_UNPK64(a0, a1, a2, a3) do { \
    __m512i t0 = (a0), t1 = (a1), t2 = (a2), t3 = (a3); \
    (a0) = _mm512_unpacklo_epi64(t0, t2); (a1) = _mm512_unpackhi_epi64(t0, t2); \
    (a2) = _mm512_unpacklo_epi64(t1, t3); (a3) = _mm512_unpackhi_epi64(t1, t3); \
} while (0)
#define TT512_SHUF128(a, b) do { \
    __m512i tt_a = (a), tt_b = (b); \
    (a) = _mm512_shuffle_i32x4(tt_a, tt_b, 0x88); \
    (b) = _mm512_shuffle_i32x4(tt_a, tt_b, 0xDD); \
} while (0)

#define TT512_32_VMERGE16_TRANSPOSE_CORE(MM, src) \
    __m512i v0  = LOAD512((src) + 0),   v1  = LOAD512((src) + 16);  \
    __m512i v2  = LOAD512((src) + 32),  v3  = LOAD512((src) + 48);  \
    __m512i v4  = LOAD512((src) + 64),  v5  = LOAD512((src) + 80);  \
    __m512i v6  = LOAD512((src) + 96),  v7  = LOAD512((src) + 112); \
    __m512i v8  = LOAD512((src) + 128), v9  = LOAD512((src) + 144); \
    __m512i v10 = LOAD512((src) + 160), v11 = LOAD512((src) + 176); \
    __m512i v12 = LOAD512((src) + 192), v13 = LOAD512((src) + 208); \
    __m512i v14 = LOAD512((src) + 224), v15 = LOAD512((src) + 240); \
    MM(v0,v8);  MM(v1,v9);  MM(v2,v10); MM(v3,v11); \
    MM(v4,v12); MM(v5,v13); MM(v6,v14); MM(v7,v15); \
    MM(v0,v4);  MM(v8,v12); MM(v1,v5);  MM(v9,v13); \
    MM(v2,v6);  MM(v10,v14); MM(v3,v7); MM(v11,v15); \
    MM(v0,v2);  MM(v1,v3);  MM(v4,v6);  MM(v5,v7);  \
    MM(v8,v10); MM(v9,v11); MM(v12,v14); MM(v13,v15); \
    MM(v0,v1);  MM(v2,v3);  MM(v4,v5);  MM(v6,v7);  \
    MM(v8,v9);  MM(v10,v11); MM(v12,v13); MM(v14,v15); \
    TT512_UNPK32(v0,v1);   TT512_UNPK32(v2,v3);   TT512_UNPK32(v4,v5);   TT512_UNPK32(v6,v7); \
    TT512_UNPK32(v8,v9);   TT512_UNPK32(v10,v11); TT512_UNPK32(v12,v13); TT512_UNPK32(v14,v15); \
    TT512_UNPK64(v0,v1,v2,v3);   TT512_UNPK64(v4,v5,v6,v7); \
    TT512_UNPK64(v8,v9,v10,v11); TT512_UNPK64(v12,v13,v14,v15); \
    TT512_SHUF128(v0,v4);  TT512_SHUF128(v1,v5);  TT512_SHUF128(v2,v6);  TT512_SHUF128(v3,v7); \
    TT512_SHUF128(v8,v12); TT512_SHUF128(v9,v13); TT512_SHUF128(v10,v14); TT512_SHUF128(v11,v15)

#define TT512_ST_IP_UP(x, j, a, b) do { \
    STORE512((x) + 16 * (j),       _mm512_shuffle_i32x4((a), (b), 0x88)); \
    STORE512((x) + 16 * (8 + (j)), _mm512_shuffle_i32x4((a), (b), 0xDD)); \
} while (0)
#define TT512_ST_IP_DN(x, j, a, b) do { \
    STORE512((x) + 16 * (j),       tt512_rev16_i32(_mm512_shuffle_i32x4((a), (b), 0x88))); \
    STORE512((x) + 16 * (8 + (j)), tt512_rev16_i32(_mm512_shuffle_i32x4((a), (b), 0xDD))); \
} while (0)
#define TT512_ST_OUT_UP(out, M_tot, rb, j, a, b) do { \
    STORE512((out) + (j) * (M_tot) + (rb),       _mm512_shuffle_i32x4((a), (b), 0x88)); \
    STORE512((out) + (8 + (j)) * (M_tot) + (rb), _mm512_shuffle_i32x4((a), (b), 0xDD)); \
} while (0)
#define TT512_ST_OUT_DN(out, M_tot, dr, j, a, b) do { \
    STORE512((out) + (15 - (j)) * (M_tot) + (dr), tt512_rev16_i32(_mm512_shuffle_i32x4((a), (b), 0x88))); \
    STORE512((out) + (7 - (j)) * (M_tot) + (dr),  tt512_rev16_i32(_mm512_shuffle_i32x4((a), (b), 0xDD))); \
} while (0)

#ifndef TTSORT_SUPERCOP_UINT32_ONLY
/* ==================== Signed int32x16 engine ==================== */
#define A512_32_PFX          tt512_32
#define A512_32_TY           int32_t
#define A512_32_MIN          _mm512_min_epi32
#define A512_32_MAX          _mm512_max_epi32
#define A512_32_MMAX         _mm512_mask_max_epi32
#define A512_32_MIN256       _mm256_min_epi32
#define A512_32_MAX256       _mm256_max_epi32
#define A512_32_MMAX256      _mm256_mask_max_epi32
#define A512_32_MM           MINMAX32_512
#define A512_32_INF          INT32_MAX
#define A512_32_SCALAR_MM    ttsort_ct_minmax32
#define A512_32_SORT_SMALL   ttsort_sort_small32
#define A512_32_AVX2_SORT    ttsort_avx2_int32
#define A512_32_AVX2_SORT_DN ttsort_avx2_int32_down
#include "ttsort_avx512_32.inc"
#endif

#ifndef TTSORT_SUPERCOP_INT32_ONLY
/* ==================== Native unsigned uint32x16 engine ==================== */
#define A512_32_PFX          tt512_u32
#define A512_32_TY           uint32_t
#define A512_32_MIN          _mm512_min_epu32
#define A512_32_MAX          _mm512_max_epu32
#define A512_32_MMAX         _mm512_mask_max_epu32
#define A512_32_MIN256       _mm256_min_epu32
#define A512_32_MAX256       _mm256_max_epu32
#define A512_32_MMAX256      _mm256_mask_max_epu32
#define A512_32_MM           MINMAX32U_512
#define A512_32_INF          (-1)
#define A512_32_SCALAR_MM    ttsort_ct_minmax_u32
#define A512_32_SORT_SMALL   ttsort_sort_small_u32
#define A512_32_AVX2_SORT    ttsort_avx2_uint32
#define A512_32_AVX2_SORT_DN ttsort_avx2_uint32_down
#define A512_32_NATIVE_UINT  1
#include "ttsort_avx512_32.inc"
#endif

#undef TT512_32_VMERGE16_TRANSPOSE_CORE
#undef TT512_UNPK32
#undef TT512_UNPK64
#undef TT512_SHUF128
#undef TT512_ST_IP_UP
#undef TT512_ST_IP_DN
#undef TT512_ST_OUT_UP
#undef TT512_ST_OUT_DN
#endif /* 32-bit */

#if !defined(TTSORT_SUPERCOP_INT32_ONLY) && !defined(TTSORT_SUPERCOP_UINT32_ONLY)
/* 8x8 64-bit transpose store helpers shared by signed int64 and native uint64. */
#define TT512_64_TRANSPOSE_8X8_STORE_IP(dst, r0, r1, r2, r3, r4, r5, r6, r7, down) do { \
    __m512i tt_t0=_mm512_unpacklo_epi64(r0,r1), tt_t1=_mm512_unpackhi_epi64(r0,r1); \
    __m512i tt_t2=_mm512_unpacklo_epi64(r2,r3), tt_t3=_mm512_unpackhi_epi64(r2,r3); \
    __m512i tt_t4=_mm512_unpacklo_epi64(r4,r5), tt_t5=_mm512_unpackhi_epi64(r4,r5); \
    __m512i tt_t6=_mm512_unpacklo_epi64(r6,r7), tt_t7=_mm512_unpackhi_epi64(r6,r7); \
    __m512i tt_u0=_mm512_shuffle_i64x2(tt_t0,tt_t2,0x88), tt_u1=_mm512_shuffle_i64x2(tt_t1,tt_t3,0x88); \
    __m512i tt_u2=_mm512_shuffle_i64x2(tt_t0,tt_t2,0xDD), tt_u3=_mm512_shuffle_i64x2(tt_t1,tt_t3,0xDD); \
    __m512i tt_u4=_mm512_shuffle_i64x2(tt_t4,tt_t6,0x88), tt_u5=_mm512_shuffle_i64x2(tt_t5,tt_t7,0x88); \
    __m512i tt_u6=_mm512_shuffle_i64x2(tt_t4,tt_t6,0xDD), tt_u7=_mm512_shuffle_i64x2(tt_t5,tt_t7,0xDD); \
    r0=_mm512_shuffle_i64x2(tt_u0,tt_u4,0x88); r1=_mm512_shuffle_i64x2(tt_u1,tt_u5,0x88); \
    r2=_mm512_shuffle_i64x2(tt_u2,tt_u6,0x88); r3=_mm512_shuffle_i64x2(tt_u3,tt_u7,0x88); \
    r4=_mm512_shuffle_i64x2(tt_u0,tt_u4,0xDD); r5=_mm512_shuffle_i64x2(tt_u1,tt_u5,0xDD); \
    r6=_mm512_shuffle_i64x2(tt_u2,tt_u6,0xDD); r7=_mm512_shuffle_i64x2(tt_u3,tt_u7,0xDD); \
    if (!(down)) { \
        STORE512((dst)+0, r0);  STORE512((dst)+8, r1);  STORE512((dst)+16, r2); STORE512((dst)+24, r3); \
        STORE512((dst)+32, r4); STORE512((dst)+40, r5); STORE512((dst)+48, r6); STORE512((dst)+56, r7); \
    } else { \
        STORE512((dst)+0, tt512_rev8_i64(r0));  STORE512((dst)+8, tt512_rev8_i64(r1)); \
        STORE512((dst)+16, tt512_rev8_i64(r2)); STORE512((dst)+24, tt512_rev8_i64(r3)); \
        STORE512((dst)+32, tt512_rev8_i64(r4)); STORE512((dst)+40, tt512_rev8_i64(r5)); \
        STORE512((dst)+48, tt512_rev8_i64(r6)); STORE512((dst)+56, tt512_rev8_i64(r7)); \
    } \
} while (0)

#define TT512_64_TRANSPOSE_8X8_STORE_OUT(out, M_tot, rb, r0, r1, r2, r3, r4, r5, r6, r7, down) do { \
    __m512i tt_t0=_mm512_unpacklo_epi64(r0,r1), tt_t1=_mm512_unpackhi_epi64(r0,r1); \
    __m512i tt_t2=_mm512_unpacklo_epi64(r2,r3), tt_t3=_mm512_unpackhi_epi64(r2,r3); \
    __m512i tt_t4=_mm512_unpacklo_epi64(r4,r5), tt_t5=_mm512_unpackhi_epi64(r4,r5); \
    __m512i tt_t6=_mm512_unpacklo_epi64(r6,r7), tt_t7=_mm512_unpackhi_epi64(r6,r7); \
    __m512i tt_u0=_mm512_shuffle_i64x2(tt_t0,tt_t2,0x88), tt_u1=_mm512_shuffle_i64x2(tt_t1,tt_t3,0x88); \
    __m512i tt_u2=_mm512_shuffle_i64x2(tt_t0,tt_t2,0xDD), tt_u3=_mm512_shuffle_i64x2(tt_t1,tt_t3,0xDD); \
    __m512i tt_u4=_mm512_shuffle_i64x2(tt_t4,tt_t6,0x88), tt_u5=_mm512_shuffle_i64x2(tt_t5,tt_t7,0x88); \
    __m512i tt_u6=_mm512_shuffle_i64x2(tt_t4,tt_t6,0xDD), tt_u7=_mm512_shuffle_i64x2(tt_t5,tt_t7,0xDD); \
    r0=_mm512_shuffle_i64x2(tt_u0,tt_u4,0x88); r1=_mm512_shuffle_i64x2(tt_u1,tt_u5,0x88); \
    r2=_mm512_shuffle_i64x2(tt_u2,tt_u6,0x88); r3=_mm512_shuffle_i64x2(tt_u3,tt_u7,0x88); \
    r4=_mm512_shuffle_i64x2(tt_u0,tt_u4,0xDD); r5=_mm512_shuffle_i64x2(tt_u1,tt_u5,0xDD); \
    r6=_mm512_shuffle_i64x2(tt_u2,tt_u6,0xDD); r7=_mm512_shuffle_i64x2(tt_u3,tt_u7,0xDD); \
    if (!(down)) { \
        STORE512((out)+0*(M_tot)+(rb), r0); STORE512((out)+1*(M_tot)+(rb), r1); \
        STORE512((out)+2*(M_tot)+(rb), r2); STORE512((out)+3*(M_tot)+(rb), r3); \
        STORE512((out)+4*(M_tot)+(rb), r4); STORE512((out)+5*(M_tot)+(rb), r5); \
        STORE512((out)+6*(M_tot)+(rb), r6); STORE512((out)+7*(M_tot)+(rb), r7); \
    } else { \
        long long tt_dr = (M_tot) - 8 - (rb); \
        STORE512((out)+7*(M_tot)+tt_dr, tt512_rev8_i64(r0)); STORE512((out)+6*(M_tot)+tt_dr, tt512_rev8_i64(r1)); \
        STORE512((out)+5*(M_tot)+tt_dr, tt512_rev8_i64(r2)); STORE512((out)+4*(M_tot)+tt_dr, tt512_rev8_i64(r3)); \
        STORE512((out)+3*(M_tot)+tt_dr, tt512_rev8_i64(r4)); STORE512((out)+2*(M_tot)+tt_dr, tt512_rev8_i64(r5)); \
        STORE512((out)+1*(M_tot)+tt_dr, tt512_rev8_i64(r6)); STORE512((out)+0*(M_tot)+tt_dr, tt512_rev8_i64(r7)); \
    } \
} while (0)

#ifndef TTSORT_SUPERCOP_UINT64_ONLY
/* ==================== Signed int64x8 engine ==================== */
#define A512_64_PFX        tt512_64
#define A512_64_TY         int64_t
#define A512_64_MIN        _mm512_min_epi64
#define A512_64_MAX        _mm512_max_epi64
#define A512_64_MMAX       _mm512_mask_max_epi64
#define A512_64_MM         MINMAX64_512
#define A512_64_INF        INT64_MAX
#define A512_64_SCALAR_MM  ttsort_ct_minmax64
#define A512_64_SORT_SMALL ttsort_sort_small64
#include "ttsort_avx512_64.inc"
#endif

#ifndef TTSORT_SUPERCOP_INT64_ONLY
/* ==================== Native unsigned uint64x8 engine ==================== */
#define A512_64_PFX         tt512_u64
#define A512_64_TY          uint64_t
#define A512_64_MIN         _mm512_min_epu64
#define A512_64_MAX         _mm512_max_epu64
#define A512_64_MMAX        _mm512_mask_max_epu64
#define A512_64_MM          MINMAX64U_512
#define A512_64_INF         (-1LL)
#define A512_64_SCALAR_MM   ttsort_ct_minmax_u64
#define A512_64_SORT_SMALL  ttsort_sort_small_u64
#define A512_64_NATIVE_UINT 1
#include "ttsort_avx512_64.inc"
#endif

#undef TT512_64_TRANSPOSE_8X8_STORE_IP
#undef TT512_64_TRANSPOSE_8X8_STORE_OUT
#endif /* 64-bit */

#ifndef TTSORT_SUPERCOP_ONLY
/* Vertical streaming top-k selection (32-register AVX-512). */
#define MIN32_512(a, b) do { (a) = _mm512_min_epi32((a), (b)); } while (0)
#define MIN64_512(a, b) do { (a) = _mm512_min_epi64((a), (b)); } while (0)

static inline void tt512_32_sort_pow2_asc_tk(int32_t *p, long long n)  { tt512_32_sort_pow2(p, n, 0); }
static inline void tt512_32_sort_pow2_desc_tk(int32_t *p, long long n) { tt512_32_sort_pow2(p, n, 1); }
static inline void tt512_32_merge_pow2_asc_tk(int32_t *p, long long n) { tt512_32_V_pow2(p, n, 0); }

static inline __m512i tt512_f32_flip_v(__m512i v) {
    return _mm512_xor_si512(v, _mm512_srli_epi32(_mm512_srai_epi32(v, 31), 1));
}
#define TOPK_PFX            tt512_32
#define TOPK_TY             int32_t
#define TOPK_UTY            uint32_t
#define TOPK_FLOAT_TY       float
#define TOPK_FLOAT_FLIP     tt512_f32_flip_v
#define TOPK_SCALAR_FLIP    ttsort_flip_f32_u32
#define TOPK_VEC            __m512i
#define TOPK_LANES          16
#define TOPK_MAX            INT32_MAX
#define TOPK_LOAD           LOAD512
#define TOPK_STORE          STORE512
#define TOPK_SET1           _mm512_set1_epi32
#define TOPK_XOR            _mm512_xor_si512
#define TOPK_MM             MINMAX32_512
#define TOPK_VMIN           MIN32_512
#define TOPK_SCALAR_MM      ttsort_ct_minmax32
#define TOPK_SORT_FULL      ttsort_avx512_int32
#define TOPK_SORT_POW2_ASC  tt512_32_sort_pow2_asc_tk
#define TOPK_SORT_POW2_DESC tt512_32_sort_pow2_desc_tk
#define TOPK_MERGE_POW2_ASC tt512_32_merge_pow2_asc_tk
#define TOPK_MERGE_MIN(acc, blk, B) \
    for (long long tt_i = 0; tt_i < (B); tt_i += 16) \
        STORE512((acc) + tt_i, _mm512_min_epi32(LOAD512((acc) + tt_i), LOAD512((blk) + tt_i)))
#if TTSORT_MAX_STACK_BYTES >= 8192
#define TOPK_STACK_MAX_B    1024
#elif TTSORT_MAX_STACK_BYTES >= 4096
#define TOPK_STACK_MAX_B    256
#else
#define TOPK_STACK_MAX_B    64
#endif
#define TOPK_PUB_SMALL      ttsort_avx512_int32_topk
#define TOPK_PUB_LARGE      ttsort_avx512_int32_topk_largest
#define TOPK_PUB_U_SMALL    ttsort_avx512_uint32_topk
#define TOPK_PUB_U_LARGE    ttsort_avx512_uint32_topk_largest
#define TOPK_PUB_F_SMALL    ttsort_avx512_float32_topk
#define TOPK_PUB_F_LARGE    ttsort_avx512_float32_topk_largest
#define TOPK_MASK_ZERO      0u
#define TOPK_MASK_ONES      0xFFFFFFFFu
#define TOPK_MASK_SIGN      0x80000000u
#define TOPK_MASK_SIGN_INV  0x7FFFFFFFu
#define TOPK_REGS_32
#include "ttsort_topk_vec.inc"

static inline void tt512_64_sort_pow2_asc_tk(int64_t *p, long long n)  { tt512_64_sort_pow2(p, n, 0); }
static inline void tt512_64_sort_pow2_desc_tk(int64_t *p, long long n) { tt512_64_sort_pow2(p, n, 1); }
static inline void tt512_64_merge_pow2_asc_tk(int64_t *p, long long n) { tt512_64_V_pow2(p, n, 0); }

static inline __m512i tt512_f64_flip_v(__m512i v) {
    return _mm512_xor_si512(v, _mm512_srli_epi64(_mm512_srai_epi64(v, 63), 1));
}
#define TOPK_PFX            tt512_64
#define TOPK_TY             int64_t
#define TOPK_UTY            uint64_t
#define TOPK_FLOAT_TY       double
#define TOPK_FLOAT_FLIP     tt512_f64_flip_v
#define TOPK_SCALAR_FLIP    ttsort_flip_f64_u64
#define TOPK_VEC            __m512i
#define TOPK_LANES          8
#define TOPK_MAX            INT64_MAX
#define TOPK_LOAD           LOAD512
#define TOPK_STORE          STORE512
#define TOPK_SET1           _mm512_set1_epi64
#define TOPK_XOR            _mm512_xor_si512
#define TOPK_MM             MINMAX64_512
#define TOPK_VMIN           MIN64_512
#define TOPK_SCALAR_MM      ttsort_ct_minmax64
#define TOPK_SORT_FULL      ttsort_avx512_int64
#define TOPK_SORT_POW2_ASC  tt512_64_sort_pow2_asc_tk
#define TOPK_SORT_POW2_DESC tt512_64_sort_pow2_desc_tk
#define TOPK_MERGE_POW2_ASC tt512_64_merge_pow2_asc_tk
#define TOPK_MERGE_MIN(acc, blk, B) \
    for (long long tt_i = 0; tt_i < (B); tt_i += 8) \
        STORE512((acc) + tt_i, _mm512_min_epi64(LOAD512((acc) + tt_i), LOAD512((blk) + tt_i)))
#if TTSORT_MAX_STACK_BYTES >= 8192
#define TOPK_STACK_MAX_B    512
#elif TTSORT_MAX_STACK_BYTES >= 4096
#define TOPK_STACK_MAX_B    128
#else
#define TOPK_STACK_MAX_B    32
#endif
#define TOPK_PUB_SMALL      ttsort_avx512_int64_topk
#define TOPK_PUB_LARGE      ttsort_avx512_int64_topk_largest
#define TOPK_PUB_U_SMALL    ttsort_avx512_uint64_topk
#define TOPK_PUB_U_LARGE    ttsort_avx512_uint64_topk_largest
#define TOPK_PUB_F_SMALL    ttsort_avx512_float64_topk
#define TOPK_PUB_F_LARGE    ttsort_avx512_float64_topk_largest
#define TOPK_MASK_ZERO      0ULL
#define TOPK_MASK_ONES      0xFFFFFFFFFFFFFFFFULL
#define TOPK_MASK_SIGN      0x8000000000000000ULL
#define TOPK_MASK_SIGN_INV  0x7FFFFFFFFFFFFFFFULL
#define TOPK_REGS_32
#include "ttsort_topk_vec.inc"

/* Oblivious tight compaction, O(N) bit-sliced select, native SIMD kv, argtopk, argsort, 16b & 128b. */
#define CMP_PFX     avx512
#define CMP_BACKEND 3
#include "ttsort_compact.inc"

#define SEL_PFX     avx512
#define SEL_BACKEND 3
#include "ttsort_select.inc"

#define KV_PFX        avx512
#define KV_BACKEND    3
#define KV_SORT_INT64 ttsort_avx512_int64
#include "ttsort_kv.inc"

#include "ttsort_avx512_i16.inc"

#define S16_PFX     avx512
#define S16_BACKEND 3
#if TTSORT_MAX_STACK_BYTES >= 4096
#define S16_VPM_SORT_POW2_HOOK  tt512_16_vpm_sort_pow2
#define S16_VPM_SORT_3POW2_HOOK tt512_16_vpm_sort_3pow2
#define S16_VPM_SORT_PAD_HOOK   tt512_16_vpm_sort_pad
#endif
#include "ttsort_16.inc"

#define S128_PFX     avx512
#define S128_BACKEND 3
#include "ttsort_128.inc"
#endif /* TTSORT_SUPERCOP_ONLY */
