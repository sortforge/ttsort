/* AVX2 backend for int32x8, uint32x8, int64x4, and uint64x4. */
#include "ttsort_internal.h"
#include <immintrin.h>

#if !defined(TTSORT_SUPERCOP_UINT32_ONLY) && !defined(TTSORT_SUPERCOP_INT64_ONLY) && !defined(TTSORT_SUPERCOP_UINT64_ONLY)
#define TTSORT_WANT_AVX2_I32 1
#else
#define TTSORT_WANT_AVX2_I32 0
#endif

#if !defined(TTSORT_SUPERCOP_INT32_ONLY) && !defined(TTSORT_SUPERCOP_INT64_ONLY) && !defined(TTSORT_SUPERCOP_UINT64_ONLY)
#define TTSORT_WANT_AVX2_U32 1
#else
#define TTSORT_WANT_AVX2_U32 0
#endif

#if !defined(TTSORT_SUPERCOP_INT32_ONLY) && !defined(TTSORT_SUPERCOP_UINT32_ONLY)
#define TTSORT_WANT_AVX2_I64 1
#else
#define TTSORT_WANT_AVX2_I64 0
#endif

#define LOAD(p)     _mm256_loadu_si256((const __m256i *)(p))
#define STORE(p, v) _mm256_storeu_si256((__m256i *)(p), (v))

#define MINMAX32(a, b) do { \
    __m256i tt_lo = _mm256_min_epi32((a), (b)); \
    (b) = _mm256_max_epi32((a), (b)); \
    (a) = tt_lo; \
} while (0)

/* Integer-domain constant-time int64x4 minmax: eliminates FP-int domain-crossing
 * stalls and dispatches across all integer SIMD ports. The empty register asm
 * barrier prevents GCC 14+ from folding (a ^ b) & m into forbidden vpblendvb. */
#if defined(__GNUC__) || defined(__clang__)
#define TT64_NO_PBLEND(v) __asm__("" : "+x"(v))
#else
#define TT64_NO_PBLEND(v) ((void)(v))
#endif

#define MINMAX64(a, b) do { \
    __m256i tt_m = _mm256_cmpgt_epi64((a), (b)); \
    __m256i tt_d = _mm256_and_si256(_mm256_xor_si256((a), (b)), tt_m); \
    TT64_NO_PBLEND(tt_d); \
    (a) = _mm256_xor_si256((a), tt_d); \
    (b) = _mm256_xor_si256((b), tt_d); \
} while (0)

#define MINMAX64_2(a0, b0, a1, b1) do { \
    __m256i tt_m0 = _mm256_cmpgt_epi64((a0), (b0)); \
    __m256i tt_m1 = _mm256_cmpgt_epi64((a1), (b1)); \
    __m256i tt_x0 = _mm256_xor_si256((a0), (b0)); \
    __m256i tt_x1 = _mm256_xor_si256((a1), (b1)); \
    __m256i tt_d0 = _mm256_and_si256(tt_x0, tt_m0); \
    __m256i tt_d1 = _mm256_and_si256(tt_x1, tt_m1); \
    TT64_NO_PBLEND(tt_d0); \
    TT64_NO_PBLEND(tt_d1); \
    (a0) = _mm256_xor_si256((a0), tt_d0); (b0) = _mm256_xor_si256((b0), tt_d0); \
    (a1) = _mm256_xor_si256((a1), tt_d1); (b1) = _mm256_xor_si256((b1), tt_d1); \
} while (0)

#define MINMAX64_4(a0, b0, a1, b1, a2, b2, a3, b3) do { \
    __m256i tt_m0 = _mm256_cmpgt_epi64((a0), (b0)); \
    __m256i tt_m1 = _mm256_cmpgt_epi64((a1), (b1)); \
    __m256i tt_m2 = _mm256_cmpgt_epi64((a2), (b2)); \
    __m256i tt_m3 = _mm256_cmpgt_epi64((a3), (b3)); \
    __m256i tt_d0 = _mm256_and_si256(_mm256_xor_si256((a0), (b0)), tt_m0); \
    TT64_NO_PBLEND(tt_d0); \
    (a0) = _mm256_xor_si256((a0), tt_d0); (b0) = _mm256_xor_si256((b0), tt_d0); \
    __m256i tt_d1 = _mm256_and_si256(_mm256_xor_si256((a1), (b1)), tt_m1); \
    TT64_NO_PBLEND(tt_d1); \
    (a1) = _mm256_xor_si256((a1), tt_d1); (b1) = _mm256_xor_si256((b1), tt_d1); \
    __m256i tt_d2 = _mm256_and_si256(_mm256_xor_si256((a2), (b2)), tt_m2); \
    TT64_NO_PBLEND(tt_d2); \
    (a2) = _mm256_xor_si256((a2), tt_d2); (b2) = _mm256_xor_si256((b2), tt_d2); \
    __m256i tt_d3 = _mm256_and_si256(_mm256_xor_si256((a3), (b3)), tt_m3); \
    TT64_NO_PBLEND(tt_d3); \
    (a3) = _mm256_xor_si256((a3), tt_d3); (b3) = _mm256_xor_si256((b3), tt_d3); \
} while (0)

#if defined(__clang__)
#define TT64_NO_MASKMOV(v) __asm__("" : "+x"(v))
#else
#define TT64_NO_MASKMOV(v) ((void)(v))
#endif

/* AMD Zen AVX2 int64x4 minmax: 2x vblendvpd has 0.5-1c throughput and no bypass
 * penalty on Zen 2/3/4/5 (+15-25% vs XOR-AND-XOR; Intel stays on integer MINMAX64).
 * Clang needs a mask barrier so LLVM won't fold blendv_pd + store into vpmaskmovq;
 * GCC never emits vpmaskmovq here and loses vpcmpgtq sign-bit tracking across asm. */
#define MINMAX64_BLEND(a, b) do { \
    __m256d mm64_a = _mm256_castsi256_pd((a)); \
    __m256d mm64_b = _mm256_castsi256_pd((b)); \
    __m256d mm64_m = _mm256_castsi256_pd(_mm256_cmpgt_epi64((a), (b))); \
    TT64_NO_MASKMOV(mm64_m); \
    (a) = _mm256_castpd_si256(_mm256_blendv_pd(mm64_a, mm64_b, mm64_m)); \
    (b) = _mm256_castpd_si256(_mm256_blendv_pd(mm64_b, mm64_a, mm64_m)); \
} while (0)

#define MINMAX64_BLEND_2(a0, b0, a1, b1) do { \
    __m256d mm_m0 = _mm256_castsi256_pd(_mm256_cmpgt_epi64((a0), (b0))); \
    __m256d mm_m1 = _mm256_castsi256_pd(_mm256_cmpgt_epi64((a1), (b1))); \
    TT64_NO_MASKMOV(mm_m0); TT64_NO_MASKMOV(mm_m1); \
    __m256d mm_a0 = _mm256_castsi256_pd((a0)), mm_b0 = _mm256_castsi256_pd((b0)); \
    __m256d mm_a1 = _mm256_castsi256_pd((a1)), mm_b1 = _mm256_castsi256_pd((b1)); \
    (a0) = _mm256_castpd_si256(_mm256_blendv_pd(mm_a0, mm_b0, mm_m0)); \
    (b0) = _mm256_castpd_si256(_mm256_blendv_pd(mm_b0, mm_a0, mm_m0)); \
    (a1) = _mm256_castpd_si256(_mm256_blendv_pd(mm_a1, mm_b1, mm_m1)); \
    (b1) = _mm256_castpd_si256(_mm256_blendv_pd(mm_b1, mm_a1, mm_m1)); \
} while (0)

#define MINMAX64_BLEND_4(a0, b0, a1, b1, a2, b2, a3, b3) do { \
    __m256d mm_m0 = _mm256_castsi256_pd(_mm256_cmpgt_epi64((a0), (b0))); \
    __m256d mm_m1 = _mm256_castsi256_pd(_mm256_cmpgt_epi64((a1), (b1))); \
    __m256d mm_m2 = _mm256_castsi256_pd(_mm256_cmpgt_epi64((a2), (b2))); \
    __m256d mm_m3 = _mm256_castsi256_pd(_mm256_cmpgt_epi64((a3), (b3))); \
    TT64_NO_MASKMOV(mm_m0); \
    { __m256d mm_a = _mm256_castsi256_pd((a0)), mm_b = _mm256_castsi256_pd((b0)); \
      (a0) = _mm256_castpd_si256(_mm256_blendv_pd(mm_a, mm_b, mm_m0)); \
      (b0) = _mm256_castpd_si256(_mm256_blendv_pd(mm_b, mm_a, mm_m0)); } \
    TT64_NO_MASKMOV(mm_m1); \
    { __m256d mm_a = _mm256_castsi256_pd((a1)), mm_b = _mm256_castsi256_pd((b1)); \
      (a1) = _mm256_castpd_si256(_mm256_blendv_pd(mm_a, mm_b, mm_m1)); \
      (b1) = _mm256_castpd_si256(_mm256_blendv_pd(mm_b, mm_a, mm_m1)); } \
    TT64_NO_MASKMOV(mm_m2); \
    { __m256d mm_a = _mm256_castsi256_pd((a2)), mm_b = _mm256_castsi256_pd((b2)); \
      (a2) = _mm256_castpd_si256(_mm256_blendv_pd(mm_a, mm_b, mm_m2)); \
      (b2) = _mm256_castpd_si256(_mm256_blendv_pd(mm_b, mm_a, mm_m2)); } \
    TT64_NO_MASKMOV(mm_m3); \
    { __m256d mm_a = _mm256_castsi256_pd((a3)), mm_b = _mm256_castsi256_pd((b3)); \
      (a3) = _mm256_castpd_si256(_mm256_blendv_pd(mm_a, mm_b, mm_m3)); \
      (b3) = _mm256_castpd_si256(_mm256_blendv_pd(mm_b, mm_a, mm_m3)); } \
} while (0)

#define SCALAR_MINMAX32(a, b) ttsort_ct_minmax32(&(a), &(b))
#define SCALAR_MINMAX64(a, b) ttsort_ct_minmax64(&(a), &(b))

#define REV8_I32(v) _mm256_shuffle_epi32(_mm256_permute2x128_si256((v), (v), 0x01), 0x1B)
#define REV4_I64(v) _mm256_permute4x64_epi64((v), 0x1B)

#define SPLIT_EO(a, b) do { \
    __m256 tt_fa = _mm256_castsi256_ps(a), tt_fb = _mm256_castsi256_ps(b); \
    (a) = _mm256_castps_si256(_mm256_shuffle_ps(tt_fa, tt_fb, 0x88)); \
    (b) = _mm256_castps_si256(_mm256_shuffle_ps(tt_fa, tt_fb, 0xDD)); \
} while (0)
#define SPLIT_U64(a, b) do { \
    __m256i tt_t = _mm256_unpacklo_epi64((a), (b)); \
    (b) = _mm256_unpackhi_epi64((a), (b)); (a) = tt_t; \
} while (0)
#define SPLIT_P128(a, b) do { \
    __m256i tt_t = _mm256_permute2x128_si256((a), (b), 0x20); \
    (b) = _mm256_permute2x128_si256((a), (b), 0x31); (a) = tt_t; \
} while (0)

#define TRANSPOSE_8X8_I32(r0,r1,r2,r3,r4,r5,r6,r7) do { \
    __m256i tt_t0 = _mm256_unpacklo_epi32(r0, r1), tt_t1 = _mm256_unpackhi_epi32(r0, r1); \
    __m256i tt_t2 = _mm256_unpacklo_epi32(r2, r3), tt_t3 = _mm256_unpackhi_epi32(r2, r3); \
    __m256i tt_t4 = _mm256_unpacklo_epi32(r4, r5), tt_t5 = _mm256_unpackhi_epi32(r4, r5); \
    __m256i tt_t6 = _mm256_unpacklo_epi32(r6, r7), tt_t7 = _mm256_unpackhi_epi32(r6, r7); \
    __m256i tt_u0 = _mm256_unpacklo_epi64(tt_t0, tt_t2), tt_u1 = _mm256_unpackhi_epi64(tt_t0, tt_t2); \
    __m256i tt_u2 = _mm256_unpacklo_epi64(tt_t1, tt_t3), tt_u3 = _mm256_unpackhi_epi64(tt_t1, tt_t3); \
    __m256i tt_u4 = _mm256_unpacklo_epi64(tt_t4, tt_t6), tt_u5 = _mm256_unpackhi_epi64(tt_t4, tt_t6); \
    __m256i tt_u6 = _mm256_unpacklo_epi64(tt_t5, tt_t7), tt_u7 = _mm256_unpackhi_epi64(tt_t5, tt_t7); \
    r0 = _mm256_permute2x128_si256(tt_u0, tt_u4, 0x20); r1 = _mm256_permute2x128_si256(tt_u1, tt_u5, 0x20); \
    r2 = _mm256_permute2x128_si256(tt_u2, tt_u6, 0x20); r3 = _mm256_permute2x128_si256(tt_u3, tt_u7, 0x20); \
    r4 = _mm256_permute2x128_si256(tt_u0, tt_u4, 0x31); r5 = _mm256_permute2x128_si256(tt_u1, tt_u5, 0x31); \
    r6 = _mm256_permute2x128_si256(tt_u2, tt_u6, 0x31); r7 = _mm256_permute2x128_si256(tt_u3, tt_u7, 0x31); \
} while (0)

#define TRANSPOSE_4X4_I64(r0, r1, r2, r3) do { \
    __m256i tt_t0 = _mm256_unpacklo_epi64((r0), (r1)), tt_t1 = _mm256_unpackhi_epi64((r0), (r1)); \
    __m256i tt_t2 = _mm256_unpacklo_epi64((r2), (r3)), tt_t3 = _mm256_unpackhi_epi64((r2), (r3)); \
    (r0) = _mm256_permute2x128_si256(tt_t0, tt_t2, 0x20); \
    (r1) = _mm256_permute2x128_si256(tt_t1, tt_t3, 0x20); \
    (r2) = _mm256_permute2x128_si256(tt_t0, tt_t2, 0x31); \
    (r3) = _mm256_permute2x128_si256(tt_t1, tt_t3, 0x31); \
} while (0)

/* Branchless overlapping load/store for 1..lanes-1 tail elements (no VPMASKMOV, no OOB). */
#if TTSORT_WANT_AVX2_I32
TTSORT_UNUSED static inline __m256i tt32_float_flip_vec(__m256i v) {
    return _mm256_xor_si256(v, _mm256_srli_epi32(_mm256_srai_epi32(v, 31), 1));
}

#define A32_PFX        tt32
#define A32_TY         int32_t
#define A32_MIN        _mm256_min_epi32
#define A32_MAX        _mm256_max_epi32
#define A32_INF        INT32_MAX
#define A32_SCALAR_MM  ttsort_ct_minmax32
#define A32_SORT_SMALL ttsort_sort_small32
#include "ttsort_avx2_32.inc"
#endif

#if TTSORT_WANT_AVX2_U32
#define A32_PFX         ttu32
#define A32_TY          uint32_t
#define A32_MIN         _mm256_min_epu32
#define A32_MAX         _mm256_max_epu32
#define A32_INF         ((int32_t)UINT32_MAX)
#define A32_SCALAR_MM   ttsort_ct_minmax_u32
#define A32_SORT_SMALL  ttsort_sort_small_u32
#define A32_NATIVE_UINT 1
#include "ttsort_avx2_32.inc"
#endif

#if TTSORT_WANT_AVX2_I64
static inline __m256i tt64_tail_load(const int64_t *ptr, long long rem) {
    __m256i inf = _mm256_set1_epi64x(INT64_MAX);
    __m256i d = _mm256_sub_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                                 _mm256_set1_epi32((int)(2 * rem)));
    __m256i sh = _mm256_permutevar8x32_epi32(LOAD(ptr + rem - 4), d);
    return _mm256_castpd_si256(_mm256_blendv_pd(
        _mm256_castsi256_pd(inf), _mm256_castsi256_pd(sh), _mm256_castsi256_pd(d)));
}

static inline void tt64_tail_store(int64_t *ptr, long long rem, __m256i v) {
    __m256i s = _mm256_sub_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                                 _mm256_set1_epi32((int)(8 - 2 * rem)));
    __m256i vsh = _mm256_permutevar8x32_epi32(v, s);
    __m256i keep = LOAD(ptr + rem - 4);
    STORE(ptr + rem - 4, _mm256_castpd_si256(_mm256_blendv_pd(
        _mm256_castsi256_pd(vsh), _mm256_castsi256_pd(keep), _mm256_castsi256_pd(s))));
}

#if defined(TTSORT_NO_MALLOC) && TTSORT_MAX_STACK_BYTES < 32768
/* In-place multi-cycle 32-byte YMM vector transpose: pi(b*W + c) = c*B + b (M = B*W). */
TTSORT_NOINLINE static void tt256_permute_32B_inplace(unsigned char *buf, long long M, int logW, int down) {
    long long W = 1LL << logW;
    long long B = M >> logW;
    if (B == (W << logW)) {
        int logW2 = logW << 1;
        for (long long x = 0; x < W; x++) {
            for (long long y = 0; y < W; y++) {
                for (long long z = 0; z < W; z++) {
                    long long i0 = (x << logW2) | (y << logW) | z;
                    long long i1 = (z << logW2) | (x << logW) | y;
                    long long i2 = (y << logW2) | (z << logW) | x;
                    if (i0 < i1 && i0 < i2) {
                        __m256i v0 = LOAD(buf + (i0 << 5));
                        __m256i v1 = LOAD(buf + (i1 << 5));
                        __m256i v2 = LOAD(buf + (i2 << 5));
                        STORE(buf + (i1 << 5), v0);
                        STORE(buf + (i2 << 5), v1);
                        STORE(buf + (i0 << 5), v2);
                    }
                }
            }
        }
    } else if (B == (W << (logW << 1))) {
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
                            __m256i v0 = LOAD(buf + (i0 << 5));
                            __m256i v1 = LOAD(buf + (i1 << 5));
                            __m256i v2 = LOAD(buf + (i2 << 5));
                            __m256i v3 = LOAD(buf + (i3 << 5));
                            STORE(buf + (i1 << 5), v0);
                            STORE(buf + (i2 << 5), v1);
                            STORE(buf + (i3 << 5), v2);
                            STORE(buf + (i0 << 5), v3);
                        } else if (i0 == i2 && i0 < i1) {
                            __m256i v0 = LOAD(buf + (i0 << 5));
                            __m256i v1 = LOAD(buf + (i1 << 5));
                            STORE(buf + (i1 << 5), v0);
                            STORE(buf + (i0 << 5), v1);
                        }
                    }
                }
            }
        }
    } else {
        uint64_t vis[16];
        size_t words = (size_t)((M + 63) >> 6);
        memset(vis, 0, words * sizeof(uint64_t));
        int logB = ttsort_ctz64((uint64_t)B);
        long long wmask = W - 1;
        for (long long start = 1; start < M - 1; start++) {
            if ((vis[start >> 6] >> (start & 63)) & 1ULL) continue;
            long long nxt = ((start & wmask) << logB) | (start >> logW);
            vis[start >> 6] |= 1ULL << (start & 63);
            if (nxt == start) continue;
            __m256i cur = LOAD(buf + (start << 5));
            long long idx = nxt;
            while (idx != start) {
                __m256i tmp = LOAD(buf + (idx << 5));
                STORE(buf + (idx << 5), cur);
                cur = tmp;
                vis[idx >> 6] |= 1ULL << (idx & 63);
                idx = ((idx & wmask) << logB) | (idx >> logW);
            }
            STORE(buf + (start << 5), cur);
        }
    }
    if (down) {
        for (long long i = 0, j = M - 1; i < j; i++, j--) {
            __m256i a = LOAD(buf + (i << 5));
            __m256i b = LOAD(buf + (j << 5));
            STORE(buf + (i << 5), b);
            STORE(buf + (j << 5), a);
        }
    }
}
#endif

/* Shared AVX2 int64 helpers for Intel (XOR-AND-XOR) and AMD (vblendvpd) engines. */
TTSORT_UNUSED static inline __m256i tt64_load_clamped(const int64_t *x, long long base, long long n) {
    long long pos = n < base + 4 ? n : base + 4;
    return tt64_tail_load(x + base, pos - base);
}

TTSORT_UNUSED static inline void tt64_store_clamped(int64_t *x, long long base, long long n, __m256i v) {
    long long pos = n < base + 4 ? n : base + 4;
    __m256i idx = _mm256_add_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                                   _mm256_set1_epi32((int)(2 * pos)));
    STORE(x + pos - 4, _mm256_permutevar8x32_epi32(v, idx));
}

TTSORT_UNUSED static inline void tt64_pad_in(int64_t *buf, const int64_t *x, long long n, long long cap) {
    __m256i inf = _mm256_set1_epi64x(INT64_MAX);
    long long k = n & ~3LL;
    for (long long i = 0; i < k; i += 4) STORE(buf + i, LOAD(x + i));
    STORE(buf + k, tt64_tail_load(x + k, n - k));
    for (long long i = k + 4; i < cap; i += 4) STORE(buf + i, inf);
}

TTSORT_UNUSED static inline void tt64_pad_out(int64_t *x, const int64_t *buf, long long n) {
    for (long long i = 0; i + 4 < n; i += 4) STORE(x + i, LOAD(buf + i));
    STORE(x + n - 4, LOAD(buf + n - 4));
}

#ifndef TTSORT_SUPERCOP_INT64_ONLY
static inline __m256i tt64_tail_load_xor(const int64_t *ptr, long long rem) {
    __m256i sign = _mm256_set1_epi64x((int64_t)0x8000000000000000ULL);
    __m256i inf = _mm256_set1_epi64x(INT64_MAX);
    __m256i d = _mm256_sub_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                                 _mm256_set1_epi32((int)(2 * rem)));
    __m256i sh = _mm256_xor_si256(_mm256_permutevar8x32_epi32(LOAD(ptr + rem - 4), d), sign);
    return _mm256_castpd_si256(_mm256_blendv_pd(
        _mm256_castsi256_pd(inf), _mm256_castsi256_pd(sh), _mm256_castsi256_pd(d)));
}

static inline __m256i tt64_load_clamped_xor(const int64_t *x, long long base, long long n) {
    long long pos = n < base + 4 ? n : base + 4;
    return tt64_tail_load_xor(x + base, pos - base);
}

static inline void tt64_store_clamped_x(int64_t *x, long long base, long long n, __m256i v, __m256i xout) {
    long long pos = n < base + 4 ? n : base + 4;
    __m256i idx = _mm256_add_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                                   _mm256_set1_epi32((int)(2 * pos)));
    STORE(x + pos - 4, _mm256_permutevar8x32_epi32(_mm256_xor_si256(v, xout), idx));
}

TTSORT_UNUSED static inline void tt64_pad_in_xor(int64_t *buf, const int64_t *x, long long n, long long cap) {
    __m256i sign = _mm256_set1_epi64x((int64_t)0x8000000000000000ULL);
    __m256i inf = _mm256_set1_epi64x(INT64_MAX);
    long long k = n & ~3LL;
    for (long long i = 0; i < k; i += 4) STORE(buf + i, _mm256_xor_si256(LOAD(x + i), sign));
    STORE(buf + k, tt64_tail_load_xor(x + k, n - k));
    for (long long i = k + 4; i < cap; i += 4) STORE(buf + i, inf);
}

TTSORT_UNUSED static inline void tt64_pad_out_x(int64_t *x, const int64_t *buf, long long n, __m256i xout) {
    for (long long i = 0; i + 4 < n; i += 4) STORE(x + i, _mm256_xor_si256(LOAD(buf + i), xout));
    STORE(x + n - 4, _mm256_xor_si256(LOAD(buf + n - 4), xout));
}
#endif

TTSORT_UNUSED static inline __m256i tt64_float_flip_vec(__m256i v) {
    return _mm256_xor_si256(v, _mm256_srli_epi64(_mm256_cmpgt_epi64(_mm256_setzero_si256(), v), 1));
}

#define I64_PFX tt64
#define I64_PUB avx2
#define I64_MM  MINMAX64
#define I64_MM2 MINMAX64_2
#define I64_MM4 MINMAX64_4
#include "ttsort_avx2_i64.inc"

#define I64_PFX tt64a
#define I64_PUB avx2_amd
#define I64_MM  MINMAX64_BLEND
#define I64_MM2 MINMAX64_BLEND_2
#define I64_MM4 MINMAX64_BLEND_4
#include "ttsort_avx2_i64.inc"
#endif /* TTSORT_WANT_AVX2_I64 */

#ifndef TTSORT_SUPERCOP_ONLY
/* Vertical streaming top-k selection */

#define MIN32_AVX2(a, b) do { (a) = _mm256_min_epi32((a), (b)); } while (0)
#define MIN64_XOR(a, b) do { \
    __m256i tt_m = _mm256_cmpgt_epi64((a), (b)); \
    __m256i tt_d = _mm256_and_si256(_mm256_xor_si256((a), (b)), tt_m); \
    TT64_NO_PBLEND(tt_d); \
    (a) = _mm256_xor_si256((a), tt_d); \
} while (0)

static inline void tt32_sort_pow2_asc_tk(int32_t *p, long long n)  { tt32_sort_pow2(p, n, 0); }
static inline void tt32_sort_pow2_desc_tk(int32_t *p, long long n) { tt32_sort_pow2(p, n, 1); }
static inline void tt32_merge_pow2_asc_tk(int32_t *p, long long n) { tt32_V_pow2(p, n, 0); }

static inline __m256i tt32_f32_flip_v(__m256i v) {
    return _mm256_xor_si256(v, _mm256_srli_epi32(_mm256_srai_epi32(v, 31), 1));
}
#define TOPK_PFX            tt32
#define TOPK_TY             int32_t
#define TOPK_UTY            uint32_t
#define TOPK_FLOAT_TY       float
#define TOPK_FLOAT_FLIP     tt32_f32_flip_v
#define TOPK_SCALAR_FLIP    ttsort_flip_f32_u32
#define TOPK_VEC            __m256i
#define TOPK_LANES          8
#define TOPK_MAX            INT32_MAX
#define TOPK_LOAD           LOAD
#define TOPK_STORE          STORE
#define TOPK_SET1           _mm256_set1_epi32
#define TOPK_XOR            _mm256_xor_si256
#define TOPK_MM             MINMAX32
#define TOPK_VMIN           MIN32_AVX2
#define TOPK_SCALAR_MM      ttsort_ct_minmax32
#define TOPK_SORT_FULL      ttsort_avx2_int32
#define TOPK_SORT_POW2_ASC  tt32_sort_pow2_asc_tk
#define TOPK_SORT_POW2_DESC tt32_sort_pow2_desc_tk
#define TOPK_MERGE_POW2_ASC tt32_merge_pow2_asc_tk
#define TOPK_MERGE_MIN(acc, blk, B) \
    for (long long tt_i = 0; tt_i < (B); tt_i += 8) \
        STORE((acc) + tt_i, _mm256_min_epi32(LOAD((acc) + tt_i), LOAD((blk) + tt_i)))
#if TTSORT_MAX_STACK_BYTES >= 8192
#define TOPK_STACK_MAX_B    1024
#elif TTSORT_MAX_STACK_BYTES >= 4096
#define TOPK_STACK_MAX_B    256
#else
#define TOPK_STACK_MAX_B    64
#endif
#define TOPK_PUB_SMALL      ttsort_avx2_int32_topk
#define TOPK_PUB_LARGE      ttsort_avx2_int32_topk_largest
#define TOPK_PUB_U_SMALL    ttsort_avx2_uint32_topk
#define TOPK_PUB_U_LARGE    ttsort_avx2_uint32_topk_largest
#define TOPK_PUB_F_SMALL    ttsort_avx2_float32_topk
#define TOPK_PUB_F_LARGE    ttsort_avx2_float32_topk_largest
#define TOPK_MASK_ZERO      0u
#define TOPK_MASK_ONES      0xFFFFFFFFu
#define TOPK_MASK_SIGN      0x80000000u
#define TOPK_MASK_SIGN_INV  0x7FFFFFFFu
#include "ttsort_topk_vec.inc"

static inline void tt64_sort_pow2_asc_tk(int64_t *p, long long n)  { tt64_sort_pow2(p, n, 0); }
static inline void tt64_sort_pow2_desc_tk(int64_t *p, long long n) { tt64_sort_pow2(p, n, 1); }
static inline void tt64_merge_pow2_asc_tk(int64_t *p, long long n) { tt64_V_pow2(p, n, 0); }

static inline __m256i tt64_f64_flip_v(__m256i v) {
    return _mm256_xor_si256(v, _mm256_srli_epi64(_mm256_cmpgt_epi64(_mm256_setzero_si256(), v), 1));
}
#define TOPK_PFX            tt64
#define TOPK_TY             int64_t
#define TOPK_UTY            uint64_t
#define TOPK_FLOAT_TY       double
#define TOPK_FLOAT_FLIP     tt64_f64_flip_v
#define TOPK_SCALAR_FLIP    ttsort_flip_f64_u64
#define TOPK_VEC            __m256i
#define TOPK_LANES          4
#define TOPK_MAX            INT64_MAX
#define TOPK_LOAD           LOAD
#define TOPK_STORE          STORE
#define TOPK_SET1           _mm256_set1_epi64x
#define TOPK_XOR            _mm256_xor_si256
#define TOPK_MM             MINMAX64
#define TOPK_VMIN           MIN64_XOR
#define TOPK_SCALAR_MM      ttsort_ct_minmax64
#define TOPK_SORT_FULL      ttsort_avx2_int64
#define TOPK_SORT_POW2_ASC  tt64_sort_pow2_asc_tk
#define TOPK_SORT_POW2_DESC tt64_sort_pow2_desc_tk
#define TOPK_MERGE_POW2_ASC tt64_merge_pow2_asc_tk
#define TOPK_MERGE_MIN(acc, blk, B) \
    for (long long tt_i = 0; tt_i < (B); tt_i += 4) { \
        __m256i tt_a = LOAD((acc) + tt_i), tt_b = LOAD((blk) + tt_i); \
        MIN64_XOR(tt_a, tt_b); \
        STORE((acc) + tt_i, tt_a); \
    }
#if TTSORT_MAX_STACK_BYTES >= 8192
#define TOPK_STACK_MAX_B    512
#elif TTSORT_MAX_STACK_BYTES >= 4096
#define TOPK_STACK_MAX_B    128
#else
#define TOPK_STACK_MAX_B    32
#endif
#define TOPK_PUB_SMALL      ttsort_avx2_int64_topk
#define TOPK_PUB_LARGE      ttsort_avx2_int64_topk_largest
#define TOPK_PUB_U_SMALL    ttsort_avx2_uint64_topk
#define TOPK_PUB_U_LARGE    ttsort_avx2_uint64_topk_largest
#define TOPK_PUB_F_SMALL    ttsort_avx2_float64_topk
#define TOPK_PUB_F_LARGE    ttsort_avx2_float64_topk_largest
#define TOPK_MASK_ZERO      0ULL
#define TOPK_MASK_ONES      0xFFFFFFFFFFFFFFFFULL
#define TOPK_MASK_SIGN      0x8000000000000000ULL
#define TOPK_MASK_SIGN_INV  0x7FFFFFFFFFFFFFFFULL
#define TOPK_PREFER_2X_K4
#include "ttsort_topk_vec.inc"

/* Oblivious tight compaction, O(N) bit-sliced select, native SIMD kv, argtopk, argsort, 16b & 128b. */
#define CMP_PFX     avx2
#define CMP_BACKEND 2
#include "ttsort_compact.inc"

#define SEL_PFX     avx2
#define SEL_BACKEND 2
#include "ttsort_select.inc"

#define KV_PFX        avx2
#define KV_BACKEND    2
#define KV_SORT_INT64 ttsort_avx2_int64
#include "ttsort_kv.inc"

#include "ttsort_avx2_i16.inc"

#define S16_PFX     avx2
#define S16_BACKEND 2
#if TTSORT_MAX_STACK_BYTES >= 4096
#define S16_V_POW2_HOOK         tt16_V_pow2_hook
#define S16_VPM_SORT_POW2_HOOK  tt16_vpm_sort_pow2
#define S16_VPM_SORT_3POW2_HOOK tt16_vpm_sort_3pow2
#define S16_VPM_SORT_PAD_HOOK   tt16_vpm_sort_pad
#endif
#include "ttsort_16.inc"

#define S128_PFX     avx2
#define S128_BACKEND 2
#include "ttsort_128.inc"
#endif /* TTSORT_SUPERCOP_ONLY */

