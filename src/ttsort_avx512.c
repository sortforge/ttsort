/* AVX-512 backend for int32x16, uint32x16, int64x8, and uint64x8. */
#include "ttsort_internal.h"
#include <immintrin.h>

/* 512-bit vector max given the matching min. On Intel every 512-bit integer min and
 * max of one width issues on a single port (port 0 for 32-bit, port 5 for 64-bit),
 * so a min/max pair costs two cycles. max(a, b) == a ^ b ^ min(a, b) is one vpternlog,
 * which issues on either port, so the pair sustains one per cycle. */
#define TTSORT_HI512(lo, a, b)             _mm512_ternarylogic_epi64((a), (b), (lo), 0x96)
/* In-register step: lanes set in the constant mask k take the max, others the min. Both
 * inputs are pinned to registers first, so a spilled value never becomes a masked load. */
#if defined(__GNUC__) || defined(__clang__)
static inline __attribute__((always_inline)) __m512i ttsort_reg512(__m512i v) {
    __asm__("" : "+v"(v));
    return v;
}
#else
#define ttsort_reg512(v) (v)
#endif
#define TTSORT_DEF_STEP512(NAME, MIN, W, MASK) \
static inline __m512i NAME(__m512i a, __m512i b, MASK k) { \
    a = ttsort_reg512(a); b = ttsort_reg512(b); \
    return _mm512_mask_ternarylogic_epi##W(MIN(a, b), k, a, b, 0x96); \
}
TTSORT_DEF_STEP512(tt512_step_i32, _mm512_min_epi32, 32, __mmask16)
TTSORT_DEF_STEP512(tt512_step_u32, _mm512_min_epu32, 32, __mmask16)
TTSORT_DEF_STEP512(tt512_step_i64, _mm512_min_epi64, 64, __mmask8)
TTSORT_DEF_STEP512(tt512_step_u64, _mm512_min_epu64, 64, __mmask8)
#define TTSORT_CE512(MIN, a, b) do { \
    __m512i tt_lo = MIN((a), (b)); \
    (b) = TTSORT_HI512(tt_lo, (a), (b)); \
    (a) = tt_lo; \
} while (0)

/* The same exchange with a plain max. At 512 bits max runs on port 0 only, so it leaves port 5 to
 * the shuffles of a layer that follows a register split. */
#define TTSORT_CX512(MIN, MAX, a, b) do { \
    __m512i tt_lo = MIN((a), (b)); \
    (b) = MAX((a), (b)); \
    (a) = tt_lo; \
} while (0)

/* 256-bit form; three vector ports can take the ternary operation. */
#define TTSORT_CE256(MIN, a, b) do { \
    __m256i tt_lo = MIN((a), (b)); \
    (b) = _mm256_ternarylogic_epi64((a), (b), tt_lo, 0x96); \
    (a) = tt_lo; \
} while (0)

/* Last step of the networks with three times a power of two rows: every lane of an output comes
 * from one of three registers, so constant blends finish the transpose. */
#define TT512_BLEND3(o, a, b, c, m1, m2) \
    (o) = _mm512_mask_blend_epi64((m2), _mm512_mask_blend_epi64((m1), (a), (b)), (c))

#define LOAD512(p)     _mm512_loadu_si512((const void *)(p))
#define STORE512(p, v) _mm512_storeu_si512((void *)(p), (v))
#define LOAD256Y(p)     _mm256_loadu_si256((const __m256i *)(const void *)(p))
#define STORE256Y(p, v) _mm256_storeu_si256((__m256i *)(void *)(p), (v))

#if defined(__GNUC__) || defined(__clang__)
#define TT512_HIDE(v) __asm__("" : "+r"(v))
#else
#define TT512_HIDE(v) ((void)(v))
#endif
/* Keeps an index vector in a register instead of a second load of the constant. */
#if defined(__GNUC__) || defined(__clang__)
#define TT512_HIDE_V(v) __asm__("" : "+v"(v))
#else
#define TT512_HIDE_V(v) ((void)(v))
#endif
/* Ends the life of a scratch buffer whose lines were zeroed as they were read. The empty asm
 * counts as a read of the buffer, so the compiler keeps those stores. */
#if defined(__GNUC__) || defined(__clang__)
#define TT512_WIPED(p, n) __asm__ volatile("" : : "r"(p) : "memory")
#else
#define TT512_WIPED(p, n) ttsort_secure_zero(p, n)
#endif
/* Keeps the compiler from moving loads across this point, which would raise register pressure. */
#if defined(__GNUC__) || defined(__clang__)
#define TT512_BARRIER() __asm__ volatile("" ::: "memory")
#else
#define TT512_BARRIER() ((void)0)
#endif

#define MINMAX32_512(a, b)  TTSORT_CE512(_mm512_min_epi32, a, b)
#define MINMAX32U_512(a, b) TTSORT_CE512(_mm512_min_epu32, a, b)
#define MINMAX64_512(a, b)  TTSORT_CE512(_mm512_min_epi64, a, b)
#define MINMAX64U_512(a, b) TTSORT_CE512(_mm512_min_epu64, a, b)
#define MINMAX64_256(a, b)  TTSORT_CE256(_mm256_min_epi64, a, b)
#define MINMAX64U_256(a, b) TTSORT_CE256(_mm256_min_epu64, a, b)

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

#define TT512_MPTR(base, off, m) ((base) + ((m) ? (off) : 0))

#if TTSORT_MAX_STACK_BYTES < 32768
/* Largest n sorted by one in-place VPM pass where the stack has no room for the out-of-place
 * leaf. Beyond it two half-size sorts and a merge are faster. */
#define TT512_INPLACE_MAX_N  4096

/* In-place multi-cycle 64-byte ZMM vector transpose: pi(b*W + c) = c*B + b (M = B*W <= 512). */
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
        /* Cube B == W^2 (M=512 i64): disjoint 3-cycles, zero bitmap. */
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
    } else {
        uint64_t vis[TT512_INPLACE_MAX_N / 8 / 64];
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
#endif

#if !defined(TTSORT_SUPERCOP_INT64_ONLY) && !defined(TTSORT_SUPERCOP_UINT64_ONLY)
#ifndef TTSORT_SUPERCOP_UINT32_ONLY
/* ==================== Signed int32x16 engine ==================== */
#define A512_32_PFX          tt512_32
#define A512_32_TY           int32_t
#define A512_32_MIN          _mm512_min_epi32
#define A512_32_STEP         tt512_step_i32
#define A512_32_MIN256       _mm256_min_epi32
#define A512_32_MAX256       _mm256_max_epi32
#define A512_32_MMAX256      _mm256_mask_max_epi32
#define A512_32_MM           MINMAX32_512
#define A512_32_MX(a, b)     TTSORT_CX512(_mm512_min_epi32, _mm512_max_epi32, a, b)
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
#define A512_32_STEP         tt512_step_u32
#define A512_32_MIN256       _mm256_min_epu32
#define A512_32_MAX256       _mm256_max_epu32
#define A512_32_MMAX256      _mm256_mask_max_epu32
#define A512_32_MM           MINMAX32U_512
#define A512_32_MX(a, b)     TTSORT_CX512(_mm512_min_epu32, _mm512_max_epu32, a, b)
#define A512_32_INF          (-1)
#define A512_32_SCALAR_MM    ttsort_ct_minmax_u32
#define A512_32_SORT_SMALL   ttsort_sort_small_u32
#define A512_32_AVX2_SORT    ttsort_avx2_uint32
#define A512_32_AVX2_SORT_DN ttsort_avx2_uint32_down
#define A512_32_NATIVE_UINT  1
#include "ttsort_avx512_32.inc"
#endif

#endif /* 32-bit */

#if !defined(TTSORT_SUPERCOP_INT32_ONLY) && !defined(TTSORT_SUPERCOP_UINT32_ONLY)
#ifndef TTSORT_SUPERCOP_UINT64_ONLY
/* ==================== Signed int64x8 engine ==================== */
#define A512_64_PFX        tt512_64
#define A512_64_TY         int64_t
#define A512_64_MIN        _mm512_min_epi64
#define A512_64_STEP         tt512_step_i64
#define A512_64_MM         MINMAX64_512
#define A512_64_MM256      MINMAX64_256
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
#define A512_64_STEP         tt512_step_u64
#define A512_64_MM          MINMAX64U_512
#define A512_64_MM256       MINMAX64U_256
#define A512_64_INF         (-1LL)
#define A512_64_SCALAR_MM   ttsort_ct_minmax_u64
#define A512_64_SORT_SMALL  ttsort_sort_small_u64
#define A512_64_NATIVE_UINT 1
#include "ttsort_avx512_64.inc"
#endif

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
