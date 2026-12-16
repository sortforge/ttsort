/* AVX2 backend for int32x8 and int64x4. */
#include "ttsort_internal.h"
#include <immintrin.h>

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
static inline __m256i tt32_tail_load(const int32_t *ptr, long long rem) {
    __m256i inf = _mm256_set1_epi32(INT32_MAX);
    __m256i d = _mm256_sub_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                                 _mm256_set1_epi32((int)rem));
    __m256i sh = _mm256_permutevar8x32_epi32(LOAD(ptr + rem - 8), d);
    return _mm256_castps_si256(_mm256_blendv_ps(
        _mm256_castsi256_ps(inf), _mm256_castsi256_ps(sh), _mm256_castsi256_ps(d)));
}

static inline void tt32_tail_store(int32_t *ptr, long long rem, __m256i v) {
    __m256i s = _mm256_sub_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                                 _mm256_set1_epi32((int)(8 - rem)));
    __m256i vsh = _mm256_permutevar8x32_epi32(v, s);
    __m256i keep = LOAD(ptr + rem - 8);
    STORE(ptr + rem - 8, _mm256_castps_si256(_mm256_blendv_ps(
        _mm256_castsi256_ps(vsh), _mm256_castsi256_ps(keep), _mm256_castsi256_ps(s))));
}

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

#define VPM_PFX               tt32
#define VPM_TY                int32_t
#define VPM_VEC               __m256i
#define VPM_LOAD              LOAD
#define VPM_STORE             STORE
#define VPM_MM                MINMAX32
#define VPM_REV   REV8_I32
#define VPM_LANES 8
#if TTSORT_MAX_STACK_BYTES < 4096
#define VPM_REVERSE_ONLY 1
#else
#define VPM_ENABLE_SMOOTH3 1
#endif
#include "ttsort_vpm.inc"

TTSORT_NOINLINE static void tt32_sort_16_up(int32_t *x) {
    __m256i v0 = LOAD(x + 0), v1 = LOAD(x + 8);
    MINMAX32(v0, v1); v1 = _mm256_shuffle_epi32(v1, 0xB1); MINMAX32(v0, v1); SPLIT_EO(v0, v1);
    MINMAX32(v0, v1); v1 = _mm256_shuffle_epi32(v1, 0x1B); MINMAX32(v0, v1); SPLIT_U64(v0, v1);
    MINMAX32(v0, v1); SPLIT_EO(v0, v1); MINMAX32(v0, v1);
    v1 = _mm256_permute2x128_si256(v1, v1, 0x01); v1 = _mm256_shuffle_epi32(v1, 0x1B);
    MINMAX32(v0, v1); SPLIT_EO(v0, v1); MINMAX32(v0, v1); SPLIT_EO(v0, v1); MINMAX32(v0, v1);
    SPLIT_P128(v0, v1); MINMAX32(v0, v1); SPLIT_EO(v0, v1); v0 = _mm256_shuffle_epi32(v0, 0xD8);
    v0 = _mm256_permute4x64_epi64(v0, 0xD8); STORE(x + 0, v0); v1 = _mm256_shuffle_epi32(v1, 0xD8);
    v1 = _mm256_permute4x64_epi64(v1, 0xD8); STORE(x + 8, v1);
}

TTSORT_NOINLINE static void tt32_sort_32_up(int32_t *x) {
    __m256i v0 = LOAD(x + 0), v1 = LOAD(x + 8);
    __m256i v2 = LOAD(x + 16), v3 = LOAD(x + 24);
    MINMAX32(v0, v1); MINMAX32(v2, v3); MINMAX32(v0, v2); MINMAX32(v1, v3); MINMAX32(v1, v2);
    v3 = _mm256_shuffle_epi32(v3, 0xB1); MINMAX32(v0, v3); v1 = _mm256_shuffle_epi32(v1, 0xB1);
    MINMAX32(v2, v1); MINMAX32(v0, v2); MINMAX32(v1, v3); SPLIT_EO(v0, v2); MINMAX32(v0, v2);
    SPLIT_EO(v1, v3); MINMAX32(v1, v3); v3 = _mm256_shuffle_epi32(v3, 0x1B); MINMAX32(v0, v3);
    v2 = _mm256_shuffle_epi32(v2, 0x1B); MINMAX32(v1, v2); MINMAX32(v0, v1); MINMAX32(v2, v3);
    SPLIT_U64(v0, v1); MINMAX32(v0, v1); SPLIT_U64(v2, v3); MINMAX32(v2, v3); SPLIT_EO(v0, v1);
    MINMAX32(v0, v1); SPLIT_EO(v2, v3); MINMAX32(v2, v3);
    v3 = _mm256_permute2x128_si256(v3, v3, 0x01); v3 = _mm256_shuffle_epi32(v3, 0x1B);
    MINMAX32(v0, v3); v1 = _mm256_permute2x128_si256(v1, v1, 0x01);
    v1 = _mm256_shuffle_epi32(v1, 0x1B); MINMAX32(v2, v1); MINMAX32(v0, v2); MINMAX32(v1, v3);
    SPLIT_EO(v0, v2); MINMAX32(v0, v2); SPLIT_EO(v1, v3); MINMAX32(v1, v3); SPLIT_EO(v0, v2);
    MINMAX32(v0, v2); SPLIT_EO(v1, v3); MINMAX32(v1, v3); SPLIT_P128(v0, v2); MINMAX32(v0, v2);
    SPLIT_P128(v1, v3); MINMAX32(v1, v3); SPLIT_EO(v0, v2); SPLIT_EO(v1, v3);
    v0 = _mm256_shuffle_epi32(v0, 0xD8); v0 = _mm256_permute4x64_epi64(v0, 0xD8); STORE(x + 0, v0);
    v1 = _mm256_shuffle_epi32(v1, 0xD8); v1 = _mm256_permute4x64_epi64(v1, 0xD8); STORE(x + 16, v1);
    v2 = _mm256_shuffle_epi32(v2, 0xD8); v2 = _mm256_permute4x64_epi64(v2, 0xD8); STORE(x + 8, v2);
    v3 = _mm256_shuffle_epi32(v3, 0xD8); v3 = _mm256_permute4x64_epi64(v3, 0xD8); STORE(x + 24, v3);
}

TTSORT_NOINLINE static void tt32_sort_64_up(int32_t *x) {
    __m256i v0 = LOAD(x + 0), v1 = LOAD(x + 8);
    __m256i v2 = LOAD(x + 16), v3 = LOAD(x + 24);
    __m256i v4 = LOAD(x + 32), v5 = LOAD(x + 40);
    __m256i v6 = LOAD(x + 48), v7 = LOAD(x + 56);
    MINMAX32(v0, v2); MINMAX32(v1, v3); MINMAX32(v4, v6); MINMAX32(v5, v7); MINMAX32(v0, v4);
    MINMAX32(v1, v5); MINMAX32(v2, v6); MINMAX32(v3, v7); MINMAX32(v0, v1); MINMAX32(v2, v3);
    MINMAX32(v4, v5); MINMAX32(v6, v7); MINMAX32(v2, v4); MINMAX32(v3, v5); MINMAX32(v1, v4);
    MINMAX32(v3, v6); MINMAX32(v1, v2); MINMAX32(v3, v4); MINMAX32(v5, v6);
    v7 = _mm256_shuffle_epi32(v7, 0xB1); MINMAX32(v0, v7); v1 = _mm256_shuffle_epi32(v1, 0xB1);
    MINMAX32(v6, v1); v5 = _mm256_shuffle_epi32(v5, 0xB1); MINMAX32(v2, v5);
    v3 = _mm256_shuffle_epi32(v3, 0xB1); MINMAX32(v4, v3); MINMAX32(v0, v4); MINMAX32(v1, v5);
    MINMAX32(v2, v6); MINMAX32(v3, v7); MINMAX32(v0, v2); MINMAX32(v1, v3); MINMAX32(v4, v6);
    MINMAX32(v5, v7); SPLIT_EO(v0, v2); MINMAX32(v0, v2); SPLIT_EO(v4, v6); MINMAX32(v4, v6);
    SPLIT_EO(v1, v3); MINMAX32(v1, v3); SPLIT_EO(v5, v7); MINMAX32(v5, v7);
    v7 = _mm256_shuffle_epi32(v7, 0x1B); MINMAX32(v0, v7); v6 = _mm256_shuffle_epi32(v6, 0x1B);
    MINMAX32(v1, v6); v2 = _mm256_shuffle_epi32(v2, 0x1B); MINMAX32(v5, v2);
    v3 = _mm256_shuffle_epi32(v3, 0x1B); MINMAX32(v4, v3); MINMAX32(v0, v1); MINMAX32(v2, v3);
    MINMAX32(v4, v5); MINMAX32(v6, v7); MINMAX32(v0, v4); MINMAX32(v1, v5); MINMAX32(v2, v6);
    MINMAX32(v3, v7); SPLIT_U64(v0, v4); MINMAX32(v0, v4); SPLIT_U64(v1, v5); MINMAX32(v1, v5);
    SPLIT_U64(v2, v6); MINMAX32(v2, v6); SPLIT_U64(v3, v7); MINMAX32(v3, v7); SPLIT_EO(v0, v4);
    MINMAX32(v0, v4); SPLIT_EO(v1, v5); MINMAX32(v1, v5); SPLIT_EO(v2, v6); MINMAX32(v2, v6);
    SPLIT_EO(v3, v7); MINMAX32(v3, v7); v7 = _mm256_permute2x128_si256(v7, v7, 0x01);
    v7 = _mm256_shuffle_epi32(v7, 0x1B); MINMAX32(v0, v7);
    v6 = _mm256_permute2x128_si256(v6, v6, 0x01); v6 = _mm256_shuffle_epi32(v6, 0x1B);
    MINMAX32(v1, v6); v5 = _mm256_permute2x128_si256(v5, v5, 0x01);
    v5 = _mm256_shuffle_epi32(v5, 0x1B); MINMAX32(v2, v5);
    v4 = _mm256_permute2x128_si256(v4, v4, 0x01); v4 = _mm256_shuffle_epi32(v4, 0x1B);
    MINMAX32(v3, v4); MINMAX32(v0, v2); MINMAX32(v1, v3); MINMAX32(v4, v6); MINMAX32(v5, v7);
    MINMAX32(v0, v1); MINMAX32(v2, v3); MINMAX32(v4, v5); MINMAX32(v6, v7); SPLIT_EO(v0, v1);
    MINMAX32(v0, v1); SPLIT_EO(v2, v3); MINMAX32(v2, v3); SPLIT_EO(v4, v5); MINMAX32(v4, v5);
    SPLIT_EO(v6, v7); MINMAX32(v6, v7); SPLIT_EO(v0, v1); MINMAX32(v0, v1); SPLIT_EO(v2, v3);
    MINMAX32(v2, v3); SPLIT_EO(v4, v5); MINMAX32(v4, v5); SPLIT_EO(v6, v7); MINMAX32(v6, v7);
    SPLIT_P128(v0, v1); MINMAX32(v0, v1); SPLIT_P128(v2, v3); MINMAX32(v2, v3); SPLIT_P128(v4, v5);
    MINMAX32(v4, v5); SPLIT_P128(v6, v7); MINMAX32(v6, v7); SPLIT_EO(v0, v1); SPLIT_EO(v2, v3);
    SPLIT_EO(v4, v5); SPLIT_EO(v6, v7); v0 = _mm256_shuffle_epi32(v0, 0xD8);
    v0 = _mm256_permute4x64_epi64(v0, 0xD8); STORE(x + 0, v0); v1 = _mm256_shuffle_epi32(v1, 0xD8);
    v1 = _mm256_permute4x64_epi64(v1, 0xD8); STORE(x + 8, v1); v2 = _mm256_shuffle_epi32(v2, 0xD8);
    v2 = _mm256_permute4x64_epi64(v2, 0xD8); STORE(x + 16, v2); v3 = _mm256_shuffle_epi32(v3, 0xD8);
    v3 = _mm256_permute4x64_epi64(v3, 0xD8); STORE(x + 24, v3); v4 = _mm256_shuffle_epi32(v4, 0xD8);
    v4 = _mm256_permute4x64_epi64(v4, 0xD8); STORE(x + 32, v4); v5 = _mm256_shuffle_epi32(v5, 0xD8);
    v5 = _mm256_permute4x64_epi64(v5, 0xD8); STORE(x + 40, v5); v6 = _mm256_shuffle_epi32(v6, 0xD8);
    v6 = _mm256_permute4x64_epi64(v6, 0xD8); STORE(x + 48, v6); v7 = _mm256_shuffle_epi32(v7, 0xD8);
    v7 = _mm256_permute4x64_epi64(v7, 0xD8); STORE(x + 56, v7);
}

TTSORT_NOINLINE static void tt32_sort_128_up(int32_t *x) {
    __m256i v0 = LOAD(x + 0), v1 = LOAD(x + 8);
    __m256i v2 = LOAD(x + 16), v3 = LOAD(x + 24);
    __m256i v4 = LOAD(x + 32), v5 = LOAD(x + 40);
    __m256i v6 = LOAD(x + 48), v7 = LOAD(x + 56);
    __m256i v8 = LOAD(x + 64), v9 = LOAD(x + 72);
    __m256i v10 = LOAD(x + 80), v11 = LOAD(x + 88);
    __m256i v12 = LOAD(x + 96), v13 = LOAD(x + 104);
    __m256i v14 = LOAD(x + 112), v15 = LOAD(x + 120);
    MINMAX32(v0, v13); MINMAX32(v1, v12); MINMAX32(v2, v15); MINMAX32(v3, v14); MINMAX32(v4, v8);
    MINMAX32(v5, v6); MINMAX32(v7, v11); MINMAX32(v9, v10); MINMAX32(v0, v5); MINMAX32(v1, v7);
    MINMAX32(v2, v9); MINMAX32(v3, v4); MINMAX32(v6, v13); MINMAX32(v8, v14); MINMAX32(v10, v15);
    MINMAX32(v11, v12); MINMAX32(v0, v1); MINMAX32(v2, v3); MINMAX32(v4, v5); MINMAX32(v6, v8);
    MINMAX32(v7, v9); MINMAX32(v10, v11); MINMAX32(v12, v13); MINMAX32(v14, v15); MINMAX32(v0, v2);
    MINMAX32(v1, v3); MINMAX32(v4, v10); MINMAX32(v5, v11); MINMAX32(v6, v7); MINMAX32(v8, v9);
    MINMAX32(v12, v14); MINMAX32(v13, v15); MINMAX32(v1, v2); MINMAX32(v3, v12); MINMAX32(v4, v6);
    MINMAX32(v5, v7); MINMAX32(v8, v10); MINMAX32(v9, v11); MINMAX32(v13, v14); MINMAX32(v1, v4);
    MINMAX32(v2, v6); MINMAX32(v5, v8); MINMAX32(v7, v10); MINMAX32(v9, v13); MINMAX32(v11, v14);
    MINMAX32(v2, v4); MINMAX32(v3, v6); MINMAX32(v9, v12); MINMAX32(v11, v13); MINMAX32(v3, v5);
    MINMAX32(v6, v8); MINMAX32(v7, v9); MINMAX32(v10, v12); MINMAX32(v3, v4); MINMAX32(v5, v6);
    MINMAX32(v7, v8); MINMAX32(v9, v10); MINMAX32(v11, v12); MINMAX32(v6, v7); MINMAX32(v8, v9);
    v15 = _mm256_shuffle_epi32(v15, 0xB1); MINMAX32(v0, v15); v1 = _mm256_shuffle_epi32(v1, 0xB1);
    MINMAX32(v14, v1); v13 = _mm256_shuffle_epi32(v13, 0xB1); MINMAX32(v2, v13);
    v3 = _mm256_shuffle_epi32(v3, 0xB1); MINMAX32(v12, v3); v11 = _mm256_shuffle_epi32(v11, 0xB1);
    MINMAX32(v4, v11); v5 = _mm256_shuffle_epi32(v5, 0xB1); MINMAX32(v10, v5);
    v9 = _mm256_shuffle_epi32(v9, 0xB1); MINMAX32(v6, v9); v7 = _mm256_shuffle_epi32(v7, 0xB1);
    MINMAX32(v8, v7); MINMAX32(v0, v8); MINMAX32(v1, v9); MINMAX32(v2, v10); MINMAX32(v3, v11);
    MINMAX32(v4, v12); MINMAX32(v5, v13); MINMAX32(v6, v14); MINMAX32(v7, v15); MINMAX32(v0, v4);
    MINMAX32(v1, v5); MINMAX32(v2, v6); MINMAX32(v3, v7); MINMAX32(v8, v12); MINMAX32(v9, v13);
    MINMAX32(v10, v14); MINMAX32(v11, v15); MINMAX32(v0, v2); MINMAX32(v1, v3); MINMAX32(v4, v6);
    MINMAX32(v5, v7); MINMAX32(v8, v10); MINMAX32(v9, v11); MINMAX32(v12, v14); MINMAX32(v13, v15);
    SPLIT_EO(v0, v2); MINMAX32(v0, v2); SPLIT_EO(v4, v6); MINMAX32(v4, v6); SPLIT_EO(v8, v10);
    MINMAX32(v8, v10); SPLIT_EO(v12, v14); MINMAX32(v12, v14); SPLIT_EO(v1, v3); MINMAX32(v1, v3);
    SPLIT_EO(v5, v7); MINMAX32(v5, v7); SPLIT_EO(v9, v11); MINMAX32(v9, v11); SPLIT_EO(v13, v15);
    MINMAX32(v13, v15); v15 = _mm256_shuffle_epi32(v15, 0x1B); MINMAX32(v0, v15);
    v14 = _mm256_shuffle_epi32(v14, 0x1B); MINMAX32(v1, v14); v2 = _mm256_shuffle_epi32(v2, 0x1B);
    MINMAX32(v13, v2); v3 = _mm256_shuffle_epi32(v3, 0x1B); MINMAX32(v12, v3);
    v11 = _mm256_shuffle_epi32(v11, 0x1B); MINMAX32(v4, v11); v10 = _mm256_shuffle_epi32(v10, 0x1B);
    MINMAX32(v5, v10); v6 = _mm256_shuffle_epi32(v6, 0x1B); MINMAX32(v9, v6);
    v7 = _mm256_shuffle_epi32(v7, 0x1B); MINMAX32(v8, v7); MINMAX32(v0, v1); MINMAX32(v2, v3);
    MINMAX32(v4, v5); MINMAX32(v6, v7); MINMAX32(v8, v9); MINMAX32(v10, v11); MINMAX32(v12, v13);
    MINMAX32(v14, v15); MINMAX32(v0, v8); MINMAX32(v1, v9); MINMAX32(v2, v10); MINMAX32(v3, v11);
    MINMAX32(v4, v12); MINMAX32(v5, v13); MINMAX32(v6, v14); MINMAX32(v7, v15); MINMAX32(v0, v4);
    MINMAX32(v1, v5); MINMAX32(v2, v6); MINMAX32(v3, v7); MINMAX32(v8, v12); MINMAX32(v9, v13);
    MINMAX32(v10, v14); MINMAX32(v11, v15); SPLIT_U64(v0, v4); MINMAX32(v0, v4); SPLIT_U64(v8, v12);
    MINMAX32(v8, v12); SPLIT_U64(v1, v5); MINMAX32(v1, v5); SPLIT_U64(v9, v13); MINMAX32(v9, v13);
    SPLIT_U64(v2, v6); MINMAX32(v2, v6); SPLIT_U64(v10, v14); MINMAX32(v10, v14); SPLIT_U64(v3, v7);
    MINMAX32(v3, v7); SPLIT_U64(v11, v15); MINMAX32(v11, v15); SPLIT_EO(v0, v4); MINMAX32(v0, v4);
    SPLIT_EO(v8, v12); MINMAX32(v8, v12); SPLIT_EO(v1, v5); MINMAX32(v1, v5); SPLIT_EO(v9, v13);
    MINMAX32(v9, v13); SPLIT_EO(v2, v6); MINMAX32(v2, v6); SPLIT_EO(v10, v14); MINMAX32(v10, v14);
    SPLIT_EO(v3, v7); MINMAX32(v3, v7); SPLIT_EO(v11, v15); MINMAX32(v11, v15);
    v15 = _mm256_permute2x128_si256(v15, v15, 0x01); v15 = _mm256_shuffle_epi32(v15, 0x1B);
    MINMAX32(v0, v15); v14 = _mm256_permute2x128_si256(v14, v14, 0x01);
    v14 = _mm256_shuffle_epi32(v14, 0x1B); MINMAX32(v1, v14);
    v13 = _mm256_permute2x128_si256(v13, v13, 0x01); v13 = _mm256_shuffle_epi32(v13, 0x1B);
    MINMAX32(v2, v13); v12 = _mm256_permute2x128_si256(v12, v12, 0x01);
    v12 = _mm256_shuffle_epi32(v12, 0x1B); MINMAX32(v3, v12);
    v4 = _mm256_permute2x128_si256(v4, v4, 0x01); v4 = _mm256_shuffle_epi32(v4, 0x1B);
    MINMAX32(v11, v4); v5 = _mm256_permute2x128_si256(v5, v5, 0x01);
    v5 = _mm256_shuffle_epi32(v5, 0x1B); MINMAX32(v10, v5);
    v6 = _mm256_permute2x128_si256(v6, v6, 0x01); v6 = _mm256_shuffle_epi32(v6, 0x1B);
    MINMAX32(v9, v6); v7 = _mm256_permute2x128_si256(v7, v7, 0x01);
    v7 = _mm256_shuffle_epi32(v7, 0x1B); MINMAX32(v8, v7); MINMAX32(v0, v2); MINMAX32(v1, v3);
    MINMAX32(v4, v6); MINMAX32(v5, v7); MINMAX32(v8, v10); MINMAX32(v9, v11); MINMAX32(v12, v14);
    MINMAX32(v13, v15); MINMAX32(v0, v1); MINMAX32(v2, v3); MINMAX32(v4, v5); MINMAX32(v6, v7);
    MINMAX32(v8, v9); MINMAX32(v10, v11); MINMAX32(v12, v13); MINMAX32(v14, v15); MINMAX32(v0, v8);
    MINMAX32(v1, v9); MINMAX32(v2, v10); MINMAX32(v3, v11); MINMAX32(v4, v12); MINMAX32(v5, v13);
    MINMAX32(v6, v14); MINMAX32(v7, v15); SPLIT_EO(v0, v8); MINMAX32(v0, v8); SPLIT_EO(v1, v9);
    MINMAX32(v1, v9); SPLIT_EO(v2, v10); MINMAX32(v2, v10); SPLIT_EO(v3, v11); MINMAX32(v3, v11);
    SPLIT_EO(v4, v12); MINMAX32(v4, v12); SPLIT_EO(v5, v13); MINMAX32(v5, v13); SPLIT_EO(v6, v14);
    MINMAX32(v6, v14); SPLIT_EO(v7, v15); MINMAX32(v7, v15); SPLIT_EO(v0, v8); MINMAX32(v0, v8);
    SPLIT_EO(v1, v9); MINMAX32(v1, v9); SPLIT_EO(v2, v10); MINMAX32(v2, v10); SPLIT_EO(v3, v11);
    MINMAX32(v3, v11); SPLIT_EO(v4, v12); MINMAX32(v4, v12); SPLIT_EO(v5, v13); MINMAX32(v5, v13);
    SPLIT_EO(v6, v14); MINMAX32(v6, v14); SPLIT_EO(v7, v15); MINMAX32(v7, v15); SPLIT_P128(v0, v8);
    MINMAX32(v0, v8); SPLIT_P128(v1, v9); MINMAX32(v1, v9); SPLIT_P128(v2, v10); MINMAX32(v2, v10);
    SPLIT_P128(v3, v11); MINMAX32(v3, v11); SPLIT_P128(v4, v12); MINMAX32(v4, v12);
    SPLIT_P128(v5, v13); MINMAX32(v5, v13); SPLIT_P128(v6, v14); MINMAX32(v6, v14);
    SPLIT_P128(v7, v15); MINMAX32(v7, v15); SPLIT_EO(v0, v8); SPLIT_EO(v1, v9); SPLIT_EO(v2, v10);
    SPLIT_EO(v3, v11); SPLIT_EO(v4, v12); SPLIT_EO(v5, v13); SPLIT_EO(v6, v14); SPLIT_EO(v7, v15);
    v0 = _mm256_shuffle_epi32(v0, 0xD8); v0 = _mm256_permute4x64_epi64(v0, 0xD8); STORE(x + 0, v0);
    v1 = _mm256_shuffle_epi32(v1, 0xD8); v1 = _mm256_permute4x64_epi64(v1, 0xD8); STORE(x + 16, v1);
    v2 = _mm256_shuffle_epi32(v2, 0xD8); v2 = _mm256_permute4x64_epi64(v2, 0xD8); STORE(x + 32, v2);
    v3 = _mm256_shuffle_epi32(v3, 0xD8); v3 = _mm256_permute4x64_epi64(v3, 0xD8); STORE(x + 48, v3);
    v4 = _mm256_shuffle_epi32(v4, 0xD8); v4 = _mm256_permute4x64_epi64(v4, 0xD8); STORE(x + 64, v4);
    v5 = _mm256_shuffle_epi32(v5, 0xD8); v5 = _mm256_permute4x64_epi64(v5, 0xD8); STORE(x + 80, v5);
    v6 = _mm256_shuffle_epi32(v6, 0xD8); v6 = _mm256_permute4x64_epi64(v6, 0xD8); STORE(x + 96, v6);
    v7 = _mm256_shuffle_epi32(v7, 0xD8); v7 = _mm256_permute4x64_epi64(v7, 0xD8);
    STORE(x + 112, v7); v8 = _mm256_shuffle_epi32(v8, 0xD8);
    v8 = _mm256_permute4x64_epi64(v8, 0xD8); STORE(x + 8, v8); v9 = _mm256_shuffle_epi32(v9, 0xD8);
    v9 = _mm256_permute4x64_epi64(v9, 0xD8); STORE(x + 24, v9);
    v10 = _mm256_shuffle_epi32(v10, 0xD8); v10 = _mm256_permute4x64_epi64(v10, 0xD8);
    STORE(x + 40, v10); v11 = _mm256_shuffle_epi32(v11, 0xD8);
    v11 = _mm256_permute4x64_epi64(v11, 0xD8); STORE(x + 56, v11);
    v12 = _mm256_shuffle_epi32(v12, 0xD8); v12 = _mm256_permute4x64_epi64(v12, 0xD8);
    STORE(x + 72, v12); v13 = _mm256_shuffle_epi32(v13, 0xD8);
    v13 = _mm256_permute4x64_epi64(v13, 0xD8); STORE(x + 88, v13);
    v14 = _mm256_shuffle_epi32(v14, 0xD8); v14 = _mm256_permute4x64_epi64(v14, 0xD8);
    STORE(x + 104, v14); v15 = _mm256_shuffle_epi32(v15, 0xD8);
    v15 = _mm256_permute4x64_epi64(v15, 0xD8); STORE(x + 120, v15);
}

TTSORT_NOINLINE static void tt32_sort_8to16(int32_t *x, long long n) {
    __m256i v0 = LOAD(x + 0);
    __m256i tt_inf = _mm256_set1_epi32(INT32_MAX);
    long long p1 = (n < 16) ? n : 16; __m256i d1 = _mm256_sub_epi32(_mm256_setr_epi32(8,9,10,11,12,13,14,15), _mm256_set1_epi32((int)p1));
    __m256i v1 = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(tt_inf), _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(LOAD(x + p1 - 8), d1)), _mm256_castsi256_ps(d1)));
    MINMAX32(v0, v1); v1 = _mm256_shuffle_epi32(v1, 0xB1); MINMAX32(v0, v1); SPLIT_EO(v0, v1);
    MINMAX32(v0, v1); v1 = _mm256_shuffle_epi32(v1, 0x1B); MINMAX32(v0, v1); SPLIT_U64(v0, v1);
    MINMAX32(v0, v1); SPLIT_EO(v0, v1); MINMAX32(v0, v1);
    v1 = _mm256_permute2x128_si256(v1, v1, 0x01); v1 = _mm256_shuffle_epi32(v1, 0x1B);
    MINMAX32(v0, v1); SPLIT_EO(v0, v1); MINMAX32(v0, v1); SPLIT_EO(v0, v1); MINMAX32(v0, v1);
    SPLIT_P128(v0, v1); MINMAX32(v0, v1); SPLIT_EO(v0, v1); v0 = _mm256_shuffle_epi32(v0, 0xD8);
    v0 = _mm256_permute4x64_epi64(v0, 0xD8); v1 = _mm256_shuffle_epi32(v1, 0xD8);
    v1 = _mm256_permute4x64_epi64(v1, 0xD8);
    __m256i tt_r07 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    STORE(x + p1 - 8, _mm256_permutevar8x32_epi32(v1, _mm256_add_epi32(tt_r07, _mm256_set1_epi32((int)p1))));
    STORE(x + 0, v0);
}

TTSORT_NOINLINE static void tt32_sort_16to32(int32_t *x, long long n) {
    __m256i v0 = LOAD(x + 0);
    __m256i v1 = LOAD(x + 8);
    __m256i tt_inf = _mm256_set1_epi32(INT32_MAX);
    long long p2 = (n < 24) ? n : 24; __m256i d2 = _mm256_sub_epi32(_mm256_setr_epi32(16,17,18,19,20,21,22,23), _mm256_set1_epi32((int)p2));
    __m256i v2 = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(tt_inf), _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(LOAD(x + p2 - 8), d2)), _mm256_castsi256_ps(d2)));
    long long p3 = (n < 32) ? n : 32; __m256i d3 = _mm256_sub_epi32(_mm256_setr_epi32(24,25,26,27,28,29,30,31), _mm256_set1_epi32((int)p3));
    __m256i v3 = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(tt_inf), _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(LOAD(x + p3 - 8), d3)), _mm256_castsi256_ps(d3)));
    MINMAX32(v0, v1); MINMAX32(v2, v3); MINMAX32(v0, v2); MINMAX32(v1, v3); MINMAX32(v1, v2);
    v3 = _mm256_shuffle_epi32(v3, 0xB1); MINMAX32(v0, v3); v1 = _mm256_shuffle_epi32(v1, 0xB1);
    MINMAX32(v2, v1); MINMAX32(v0, v2); MINMAX32(v1, v3); SPLIT_EO(v0, v2); MINMAX32(v0, v2);
    SPLIT_EO(v1, v3); MINMAX32(v1, v3); v3 = _mm256_shuffle_epi32(v3, 0x1B); MINMAX32(v0, v3);
    v2 = _mm256_shuffle_epi32(v2, 0x1B); MINMAX32(v1, v2); MINMAX32(v0, v1); MINMAX32(v2, v3);
    SPLIT_U64(v0, v1); MINMAX32(v0, v1); SPLIT_U64(v2, v3); MINMAX32(v2, v3); SPLIT_EO(v0, v1);
    MINMAX32(v0, v1); SPLIT_EO(v2, v3); MINMAX32(v2, v3);
    v3 = _mm256_permute2x128_si256(v3, v3, 0x01); v3 = _mm256_shuffle_epi32(v3, 0x1B);
    MINMAX32(v0, v3); v1 = _mm256_permute2x128_si256(v1, v1, 0x01);
    v1 = _mm256_shuffle_epi32(v1, 0x1B); MINMAX32(v2, v1); MINMAX32(v0, v2); MINMAX32(v1, v3);
    SPLIT_EO(v0, v2); MINMAX32(v0, v2); SPLIT_EO(v1, v3); MINMAX32(v1, v3); SPLIT_EO(v0, v2);
    MINMAX32(v0, v2); SPLIT_EO(v1, v3); MINMAX32(v1, v3); SPLIT_P128(v0, v2); MINMAX32(v0, v2);
    SPLIT_P128(v1, v3); MINMAX32(v1, v3); SPLIT_EO(v0, v2); SPLIT_EO(v1, v3);
    v0 = _mm256_shuffle_epi32(v0, 0xD8); v0 = _mm256_permute4x64_epi64(v0, 0xD8);
    v1 = _mm256_shuffle_epi32(v1, 0xD8); v1 = _mm256_permute4x64_epi64(v1, 0xD8);
    v2 = _mm256_shuffle_epi32(v2, 0xD8); v2 = _mm256_permute4x64_epi64(v2, 0xD8);
    v3 = _mm256_shuffle_epi32(v3, 0xD8); v3 = _mm256_permute4x64_epi64(v3, 0xD8);
    __m256i tt_r07 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    STORE(x + p3 - 8, _mm256_permutevar8x32_epi32(v3, _mm256_add_epi32(tt_r07, _mm256_set1_epi32((int)p3))));
    STORE(x + p2 - 8, _mm256_permutevar8x32_epi32(v1, _mm256_add_epi32(tt_r07, _mm256_set1_epi32((int)p2))));
    STORE(x + 8, v2); STORE(x + 0, v0);
}

TTSORT_NOINLINE static void tt32_sort_32to64(int32_t *x, long long n) {
    __m256i v0 = LOAD(x + 0);
    __m256i v1 = LOAD(x + 8);
    __m256i v2 = LOAD(x + 16);
    __m256i v3 = LOAD(x + 24);
    __m256i tt_inf = _mm256_set1_epi32(INT32_MAX);
    long long p4 = (n < 40) ? n : 40; __m256i d4 = _mm256_sub_epi32(_mm256_setr_epi32(32,33,34,35,36,37,38,39), _mm256_set1_epi32((int)p4));
    __m256i v4 = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(tt_inf), _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(LOAD(x + p4 - 8), d4)), _mm256_castsi256_ps(d4)));
    long long p5 = (n < 48) ? n : 48; __m256i d5 = _mm256_sub_epi32(_mm256_setr_epi32(40,41,42,43,44,45,46,47), _mm256_set1_epi32((int)p5));
    __m256i v5 = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(tt_inf), _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(LOAD(x + p5 - 8), d5)), _mm256_castsi256_ps(d5)));
    long long p6 = (n < 56) ? n : 56; __m256i d6 = _mm256_sub_epi32(_mm256_setr_epi32(48,49,50,51,52,53,54,55), _mm256_set1_epi32((int)p6));
    __m256i v6 = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(tt_inf), _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(LOAD(x + p6 - 8), d6)), _mm256_castsi256_ps(d6)));
    long long p7 = (n < 64) ? n : 64; __m256i d7 = _mm256_sub_epi32(_mm256_setr_epi32(56,57,58,59,60,61,62,63), _mm256_set1_epi32((int)p7));
    __m256i v7 = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(tt_inf), _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(LOAD(x + p7 - 8), d7)), _mm256_castsi256_ps(d7)));
    MINMAX32(v0, v2); MINMAX32(v1, v3); MINMAX32(v4, v6); MINMAX32(v5, v7); MINMAX32(v0, v4);
    MINMAX32(v1, v5); MINMAX32(v2, v6); MINMAX32(v3, v7); MINMAX32(v0, v1); MINMAX32(v2, v3);
    MINMAX32(v4, v5); MINMAX32(v6, v7); MINMAX32(v2, v4); MINMAX32(v3, v5); MINMAX32(v1, v4);
    MINMAX32(v3, v6); MINMAX32(v1, v2); MINMAX32(v3, v4); MINMAX32(v5, v6);
    v7 = _mm256_shuffle_epi32(v7, 0xB1); MINMAX32(v0, v7); v1 = _mm256_shuffle_epi32(v1, 0xB1);
    MINMAX32(v6, v1); v5 = _mm256_shuffle_epi32(v5, 0xB1); MINMAX32(v2, v5);
    v3 = _mm256_shuffle_epi32(v3, 0xB1); MINMAX32(v4, v3); MINMAX32(v0, v4); MINMAX32(v1, v5);
    MINMAX32(v2, v6); MINMAX32(v3, v7); MINMAX32(v0, v2); MINMAX32(v1, v3); MINMAX32(v4, v6);
    MINMAX32(v5, v7); SPLIT_EO(v0, v2); MINMAX32(v0, v2); SPLIT_EO(v4, v6); MINMAX32(v4, v6);
    SPLIT_EO(v1, v3); MINMAX32(v1, v3); SPLIT_EO(v5, v7); MINMAX32(v5, v7);
    v7 = _mm256_shuffle_epi32(v7, 0x1B); MINMAX32(v0, v7); v6 = _mm256_shuffle_epi32(v6, 0x1B);
    MINMAX32(v1, v6); v2 = _mm256_shuffle_epi32(v2, 0x1B); MINMAX32(v5, v2);
    v3 = _mm256_shuffle_epi32(v3, 0x1B); MINMAX32(v4, v3); MINMAX32(v0, v1); MINMAX32(v2, v3);
    MINMAX32(v4, v5); MINMAX32(v6, v7); MINMAX32(v0, v4); MINMAX32(v1, v5); MINMAX32(v2, v6);
    MINMAX32(v3, v7); SPLIT_U64(v0, v4); MINMAX32(v0, v4); SPLIT_U64(v1, v5); MINMAX32(v1, v5);
    SPLIT_U64(v2, v6); MINMAX32(v2, v6); SPLIT_U64(v3, v7); MINMAX32(v3, v7); SPLIT_EO(v0, v4);
    MINMAX32(v0, v4); SPLIT_EO(v1, v5); MINMAX32(v1, v5); SPLIT_EO(v2, v6); MINMAX32(v2, v6);
    SPLIT_EO(v3, v7); MINMAX32(v3, v7); v7 = _mm256_permute2x128_si256(v7, v7, 0x01);
    v7 = _mm256_shuffle_epi32(v7, 0x1B); MINMAX32(v0, v7);
    v6 = _mm256_permute2x128_si256(v6, v6, 0x01); v6 = _mm256_shuffle_epi32(v6, 0x1B);
    MINMAX32(v1, v6); v5 = _mm256_permute2x128_si256(v5, v5, 0x01);
    v5 = _mm256_shuffle_epi32(v5, 0x1B); MINMAX32(v2, v5);
    v4 = _mm256_permute2x128_si256(v4, v4, 0x01); v4 = _mm256_shuffle_epi32(v4, 0x1B);
    MINMAX32(v3, v4); MINMAX32(v0, v2); MINMAX32(v1, v3); MINMAX32(v4, v6); MINMAX32(v5, v7);
    MINMAX32(v0, v1); MINMAX32(v2, v3); MINMAX32(v4, v5); MINMAX32(v6, v7); SPLIT_EO(v0, v1);
    MINMAX32(v0, v1); SPLIT_EO(v2, v3); MINMAX32(v2, v3); SPLIT_EO(v4, v5); MINMAX32(v4, v5);
    SPLIT_EO(v6, v7); MINMAX32(v6, v7); SPLIT_EO(v0, v1); MINMAX32(v0, v1); SPLIT_EO(v2, v3);
    MINMAX32(v2, v3); SPLIT_EO(v4, v5); MINMAX32(v4, v5); SPLIT_EO(v6, v7); MINMAX32(v6, v7);
    SPLIT_P128(v0, v1); MINMAX32(v0, v1); SPLIT_P128(v2, v3); MINMAX32(v2, v3); SPLIT_P128(v4, v5);
    MINMAX32(v4, v5); SPLIT_P128(v6, v7); MINMAX32(v6, v7); SPLIT_EO(v0, v1); SPLIT_EO(v2, v3);
    SPLIT_EO(v4, v5); SPLIT_EO(v6, v7); v0 = _mm256_shuffle_epi32(v0, 0xD8);
    v0 = _mm256_permute4x64_epi64(v0, 0xD8); v1 = _mm256_shuffle_epi32(v1, 0xD8);
    v1 = _mm256_permute4x64_epi64(v1, 0xD8); v2 = _mm256_shuffle_epi32(v2, 0xD8);
    v2 = _mm256_permute4x64_epi64(v2, 0xD8); v3 = _mm256_shuffle_epi32(v3, 0xD8);
    v3 = _mm256_permute4x64_epi64(v3, 0xD8); v4 = _mm256_shuffle_epi32(v4, 0xD8);
    v4 = _mm256_permute4x64_epi64(v4, 0xD8); v5 = _mm256_shuffle_epi32(v5, 0xD8);
    v5 = _mm256_permute4x64_epi64(v5, 0xD8); v6 = _mm256_shuffle_epi32(v6, 0xD8);
    v6 = _mm256_permute4x64_epi64(v6, 0xD8); v7 = _mm256_shuffle_epi32(v7, 0xD8);
    v7 = _mm256_permute4x64_epi64(v7, 0xD8);
    __m256i tt_r07 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    STORE(x + p7 - 8, _mm256_permutevar8x32_epi32(v7, _mm256_add_epi32(tt_r07, _mm256_set1_epi32((int)p7))));
    STORE(x + p6 - 8, _mm256_permutevar8x32_epi32(v6, _mm256_add_epi32(tt_r07, _mm256_set1_epi32((int)p6))));
    STORE(x + p5 - 8, _mm256_permutevar8x32_epi32(v5, _mm256_add_epi32(tt_r07, _mm256_set1_epi32((int)p5))));
    STORE(x + p4 - 8, _mm256_permutevar8x32_epi32(v4, _mm256_add_epi32(tt_r07, _mm256_set1_epi32((int)p4))));
    STORE(x + 24, v3); STORE(x + 16, v2); STORE(x + 8, v1); STORE(x + 0, v0);
}

#define LM_PFX        tt32
#define LM_TY         int32_t
#define LM_VEC        __m256i
#define LM_LOAD       LOAD
#define LM_STORE      STORE
#define LM_MM         MINMAX32
#define LM_SCALAR_MM  ttsort_ct_minmax32
#define LM_TAIL_LOAD  tt32_tail_load
#define LM_TAIL_STORE tt32_tail_store
#define LM_LANES      8
#define LM_MIN_Q      64
#include "ttsort_merge.inc"

/* int32 kernels and public entry points */

static inline __m256i tt32_sort_8_reg(__m256i v) {
    __m256i p = _mm256_shuffle_epi32(v, 0xB1);
    v = _mm256_blend_epi32(_mm256_min_epi32(v, p), _mm256_max_epi32(v, p), 0xAA);
    p = _mm256_shuffle_epi32(v, 0x1B);
    v = _mm256_blend_epi32(_mm256_min_epi32(v, p), _mm256_max_epi32(v, p), 0xCC);
    p = _mm256_shuffle_epi32(v, 0xB1);
    v = _mm256_blend_epi32(_mm256_min_epi32(v, p), _mm256_max_epi32(v, p), 0xAA);
    p = REV8_I32(v);
    v = _mm256_blend_epi32(_mm256_min_epi32(v, p), _mm256_max_epi32(v, p), 0xF0);
    p = _mm256_shuffle_epi32(v, 0x4E);
    v = _mm256_blend_epi32(_mm256_min_epi32(v, p), _mm256_max_epi32(v, p), 0xCC);
    p = _mm256_shuffle_epi32(v, 0xB1);
    return _mm256_blend_epi32(_mm256_min_epi32(v, p), _mm256_max_epi32(v, p), 0xAA);
}

static inline __m256i tt32_V_8_reg(__m256i v) {
    __m256i p = _mm256_permute2x128_si256(v, v, 0x01);
    v = _mm256_blend_epi32(_mm256_min_epi32(v, p), _mm256_max_epi32(v, p), 0xF0);
    p = _mm256_shuffle_epi32(v, 0x4E);
    v = _mm256_blend_epi32(_mm256_min_epi32(v, p), _mm256_max_epi32(v, p), 0xCC);
    p = _mm256_shuffle_epi32(v, 0xB1);
    return _mm256_blend_epi32(_mm256_min_epi32(v, p), _mm256_max_epi32(v, p), 0xAA);
}

#define TT32_R1(vk, vm) do { \
    __m256 _fk = _mm256_castsi256_ps(vk), _fm = _mm256_castsi256_ps(vm); \
    __m256i _a = _mm256_castps_si256(_mm256_shuffle_ps(_fk, _fm, 0x88)); \
    __m256i _b = _mm256_castps_si256(_mm256_shuffle_ps(_fm, _fk, 0xDD)); \
    MINMAX32(_a, _b); \
    vk = _mm256_unpacklo_epi32(_a, _b); \
    vm = _mm256_unpackhi_epi32(_a, _b); \
} while (0)

#define TT32_R2(vk, vm) do { \
    __m256i _a = _mm256_unpacklo_epi64(vk, vm); \
    __m256i _b = _mm256_shuffle_epi32(_mm256_unpackhi_epi64(vm, vk), 0xB1); \
    MINMAX32(_a, _b); \
    __m256 _fa = _mm256_castsi256_ps(_a), _fb = _mm256_castsi256_ps(_b); \
    __m256i _p0 = _mm256_castps_si256(_mm256_shuffle_ps(_fa, _fb, 0x88)); \
    __m256i _p1 = _mm256_castps_si256(_mm256_shuffle_ps(_fa, _fb, 0xDD)); \
    MINMAX32(_p0, _p1); \
    __m256i _u = _mm256_unpacklo_epi32(_p0, _p1), _w = _mm256_unpackhi_epi32(_p0, _p1); \
    vk = _mm256_unpacklo_epi64(_u, _w); \
    vm = _mm256_unpackhi_epi64(_u, _w); \
} while (0)

#define TT32_R3(vk, vm) do { \
    __m256i _a = _mm256_permute2x128_si256(vk, vm, 0x20); \
    __m256i _b = _mm256_shuffle_epi32(_mm256_permute2x128_si256(vm, vk, 0x31), 0x1B); \
    MINMAX32(_a, _b); \
    __m256i _u = _mm256_unpacklo_epi64(_a, _b), _w = _mm256_unpackhi_epi64(_a, _b); \
    MINMAX32(_u, _w); \
    __m256 _fu = _mm256_castsi256_ps(_u), _fw = _mm256_castsi256_ps(_w); \
    _a = _mm256_castps_si256(_mm256_shuffle_ps(_fu, _fw, 0x88)); \
    _b = _mm256_castps_si256(_mm256_shuffle_ps(_fu, _fw, 0xDD)); \
    MINMAX32(_a, _b); \
    __m256i _t0 = _mm256_unpacklo_epi32(_a, _b), _t1 = _mm256_unpackhi_epi32(_a, _b); \
    _u = _mm256_unpacklo_epi64(_t0, _t1); _w = _mm256_unpackhi_epi64(_t0, _t1); \
    vk = _mm256_permute2x128_si256(_u, _w, 0x20); \
    vm = _mm256_permute2x128_si256(_u, _w, 0x31); \
} while (0)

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
        uint64_t vis[512];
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

#if TTSORT_MAX_STACK_BYTES >= 4096
static void tt32_vmerge_transpose(int32_t *tmp, int32_t *out, long long M, long long M_tot, long long rb, int down) {
    if (M == 8) {
        __m256i r0 = LOAD(tmp + 0),  r1 = LOAD(tmp + 8),  r2 = LOAD(tmp + 16), r3 = LOAD(tmp + 24);
        __m256i r4 = LOAD(tmp + 32), r5 = LOAD(tmp + 40), r6 = LOAD(tmp + 48), r7 = LOAD(tmp + 56);
        MINMAX32(r0, r4); MINMAX32(r1, r5); MINMAX32(r2, r6); MINMAX32(r3, r7);
        MINMAX32(r0, r2); MINMAX32(r1, r3); MINMAX32(r4, r6); MINMAX32(r5, r7);
        MINMAX32(r0, r1); MINMAX32(r2, r3); MINMAX32(r4, r5); MINMAX32(r6, r7);
        TRANSPOSE_8X8_I32(r0, r1, r2, r3, r4, r5, r6, r7);
        if (!down) {
            STORE(out + 0 * M_tot + rb, r0); STORE(out + 1 * M_tot + rb, r1);
            STORE(out + 2 * M_tot + rb, r2); STORE(out + 3 * M_tot + rb, r3);
            STORE(out + 4 * M_tot + rb, r4); STORE(out + 5 * M_tot + rb, r5);
            STORE(out + 6 * M_tot + rb, r6); STORE(out + 7 * M_tot + rb, r7);
        } else {
            long long dr = M_tot - 8 - rb;
            STORE(out + 7 * M_tot + dr, REV8_I32(r0)); STORE(out + 6 * M_tot + dr, REV8_I32(r1));
            STORE(out + 5 * M_tot + dr, REV8_I32(r2)); STORE(out + 4 * M_tot + dr, REV8_I32(r3));
            STORE(out + 3 * M_tot + dr, REV8_I32(r4)); STORE(out + 2 * M_tot + dr, REV8_I32(r5));
            STORE(out + 1 * M_tot + dr, REV8_I32(r6)); STORE(out + 0 * M_tot + dr, REV8_I32(r7));
        }
        return;
    }
    if (M == 32) {
        for (int i = 0; i < 64; i += 8) {
            __m256i a0 = LOAD(tmp + i),       a1 = LOAD(tmp + 64 + i);
            __m256i a2 = LOAD(tmp + 128 + i), a3 = LOAD(tmp + 192 + i);
            MINMAX32(a0, a2); MINMAX32(a1, a3); MINMAX32(a0, a1); MINMAX32(a2, a3);
            STORE(tmp + i, a0);       STORE(tmp + 64 + i, a1);
            STORE(tmp + 128 + i, a2); STORE(tmp + 192 + i, a3);
        }
        for (int i = 0; i < 4; i++) tt32_vmerge_transpose(tmp + 64 * i, out, 8, M_tot, rb + 8 * i, down);
        return;
    }
    long long P = M >> 3, p = P * 8;
    for (long long i = 0; i < p; i += 8) {
        __m256i x0 = LOAD(tmp + i),         x1 = LOAD(tmp + p + i);
        __m256i x2 = LOAD(tmp + 2 * p + i), x3 = LOAD(tmp + 3 * p + i);
        __m256i x4 = LOAD(tmp + 4 * p + i), x5 = LOAD(tmp + 5 * p + i);
        __m256i x6 = LOAD(tmp + 6 * p + i), x7 = LOAD(tmp + 7 * p + i);
        MINMAX32(x0, x4); MINMAX32(x1, x5); MINMAX32(x2, x6); MINMAX32(x3, x7);
        MINMAX32(x0, x2); MINMAX32(x1, x3); MINMAX32(x4, x6); MINMAX32(x5, x7);
        MINMAX32(x0, x1); MINMAX32(x2, x3); MINMAX32(x4, x5); MINMAX32(x6, x7);
        STORE(tmp + i, x0);         STORE(tmp + p + i, x1);
        STORE(tmp + 2 * p + i, x2); STORE(tmp + 3 * p + i, x3);
        STORE(tmp + 4 * p + i, x4); STORE(tmp + 5 * p + i, x5);
        STORE(tmp + 6 * p + i, x6); STORE(tmp + 7 * p + i, x7);
    }
    for (int i = 0; i < 8; i++) tt32_vmerge_transpose(tmp + p * i, out, P, M_tot, rb + P * i, down);
}

#define DEF_TT32_R_1ST2(NAME, R_MACRO) \
TTSORT_NOINLINE static void NAME(int32_t *src, int32_t *dst, long long M) { \
    long long H = M >> 1, h = H * 8; \
    for (long long i = 0; i < (H >> 1); i++) { \
        long long o1 = i * 8, o2 = (H - 1 - i) * 8; \
        __m256i a0 = LOAD(src + o1), b1 = LOAD(src + h + o2); R_MACRO(a0, b1); \
        __m256i b0 = LOAD(src + o2), a1 = LOAD(src + h + o1); R_MACRO(b0, a1); \
        MINMAX32(a0, a1); MINMAX32(b0, b1); \
        STORE(dst + o1, a0); STORE(dst + h + o1, a1); \
        STORE(dst + o2, b0); STORE(dst + h + o2, b1); \
    } \
}

#define DEF_TT32_R_2ST4(NAME, R_MACRO) \
TTSORT_NOINLINE static void NAME(int32_t *src, int32_t *dst, long long M) { \
    long long Q = M >> 2, q = Q * 8; \
    for (long long i = 0; i < (Q >> 1); i++) { \
        long long o1 = i * 8, o2 = (Q - 1 - i) * 8; \
        __m256i a0 = LOAD(src + 0*q + o1), b3 = LOAD(src + 3*q + o2); R_MACRO(a0, b3); \
        __m256i a1 = LOAD(src + 1*q + o1), b2 = LOAD(src + 2*q + o2); R_MACRO(a1, b2); \
        __m256i b0 = LOAD(src + 0*q + o2), a3 = LOAD(src + 3*q + o1); R_MACRO(b0, a3); \
        __m256i b1 = LOAD(src + 1*q + o2), a2 = LOAD(src + 2*q + o1); R_MACRO(b1, a2); \
        MINMAX32(a0, a2); MINMAX32(a1, a3); MINMAX32(a0, a1); MINMAX32(a2, a3); \
        STORE(dst + 0*q + o1, a0); STORE(dst + 1*q + o1, a1); STORE(dst + 2*q + o1, a2); STORE(dst + 3*q + o1, a3); \
        MINMAX32(b0, b2); MINMAX32(b1, b3); MINMAX32(b0, b1); MINMAX32(b2, b3); \
        STORE(dst + 0*q + o2, b0); STORE(dst + 1*q + o2, b1); STORE(dst + 2*q + o2, b2); STORE(dst + 3*q + o2, b3); \
    } \
}

#define DEF_TT32_R_3W32(NAME, R_MACRO) \
TTSORT_NOINLINE static void NAME(int32_t *src, int32_t *dst) { \
    for (int i = 0; i < 16; i++) { \
        long long o1 = i * 8, o2 = (31 - i) * 8; \
        __m256i a0 = LOAD(src + o1),       b2 = LOAD(src + 512 + o2); R_MACRO(a0, b2); \
        __m256i b0 = LOAD(src + o2),       a2 = LOAD(src + 512 + o1); R_MACRO(b0, a2); \
        __m256i a1 = LOAD(src + 256 + o1), b1 = LOAD(src + 256 + o2); R_MACRO(a1, b1); \
        MINMAX32(a0, a1); MINMAX32(a1, a2); MINMAX32(a0, a1); \
        STORE(dst + o1, a0); STORE(dst + 256 + o1, a1); STORE(dst + 512 + o1, a2); \
        MINMAX32(b0, b1); MINMAX32(b1, b2); MINMAX32(b0, b1); \
        STORE(dst + o2, b0); STORE(dst + 256 + o2, b1); STORE(dst + 512 + o2, b2); \
    } \
}

DEF_TT32_R_1ST2(tt32_r1_1st2, TT32_R1)
DEF_TT32_R_1ST2(tt32_r2_1st2, TT32_R2)
DEF_TT32_R_1ST2(tt32_r3_1st2, TT32_R3)
DEF_TT32_R_2ST4(tt32_r1_2st4, TT32_R1)
DEF_TT32_R_2ST4(tt32_r2_2st4, TT32_R2)
DEF_TT32_R_2ST4(tt32_r3_2st4, TT32_R3)
DEF_TT32_R_3W32(tt32_r1_3w32, TT32_R1)
DEF_TT32_R_3W32(tt32_r2_3w32, TT32_R2)
DEF_TT32_R_3W32(tt32_r3_3w32, TT32_R3)
#undef DEF_TT32_R_1ST2
#undef DEF_TT32_R_2ST4
#undef DEF_TT32_R_3W32

TTSORT_NOINLINE static void tt32_vpm_finish_96(int32_t *x) {
    TTSORT_ALIGN64 int32_t tmp[768];
    tt32_vpm_vsort_48(x);
    for (int i = 0; i < 24; i++) {
        __m256i a = LOAD(x + 8 * i), b = LOAD(x + 8 * (47 - i));
        STORE(x + 8 * i, b); STORE(x + 8 * (47 - i), a);
    }
    tt32_vpm_vsort_48(x + 384);
    for (int i = 0; i < 256; i += 8) {
        __m256i a = LOAD(x + i), b = LOAD(x + 256 + i), c = LOAD(x + 512 + i);
        MINMAX32(a, b); MINMAX32(b, c); MINMAX32(a, b);
        STORE(x + i, a); STORE(x + 256 + i, b); STORE(x + 512 + i, c);
    }
    tt32_vmerge_up(x, 32); tt32_vmerge_up(x + 256, 32); tt32_vmerge_up(x + 512, 32);
    tt32_r1_3w32(x, x);
    tt32_vmerge_up(x, 32); tt32_vmerge_up(x + 256, 32); tt32_vmerge_up(x + 512, 32);
    tt32_r2_3w32(x, x);
    tt32_vmerge_up(x, 32); tt32_vmerge_up(x + 256, 32); tt32_vmerge_up(x + 512, 32);
    tt32_r3_3w32(x, tmp);
    tt32_vmerge_transpose(tmp,       x, 32, 96,  0, 0);
    tt32_vmerge_transpose(tmp + 256, x, 32, 96, 32, 0);
    tt32_vmerge_transpose(tmp + 512, x, 32, 96, 64, 0);
    ttsort_secure_zero(tmp, sizeof tmp);
}

TTSORT_NOINLINE static void tt32_vpm_finish_buf(int32_t *x, int32_t *tmp, long long M, int down) {
    tt32_vpm_vsort(x, M);
    int ctz = ttsort_ctz64((uint64_t)M);
    int mod3 = ctz - 3 * ((ctz * 43) >> 7);
    if (M >= 16 && mod3 == 1) {
        long long H = M >> 1, h = H * 8;
        tt32_r1_1st2(x, x, M); tt32_vmerge_up(x, H); tt32_vmerge_up(x + h, H);
        tt32_r2_1st2(x, x, M); tt32_vmerge_up(x, H); tt32_vmerge_up(x + h, H);
        tt32_r3_1st2(x, tmp, M);
        tt32_vmerge_transpose(tmp, x, H, M, 0, down);
        tt32_vmerge_transpose(tmp + h, x, H, M, H, down);
        return;
    }
    if (M >= 32 && mod3 == 2) {
        long long Q = M >> 2, q = Q * 8;
        tt32_r1_2st4(x, x, M); for (int i = 0; i < 4; i++) tt32_vmerge_up(x + i * q, Q);
        tt32_r2_2st4(x, x, M); for (int i = 0; i < 4; i++) tt32_vmerge_up(x + i * q, Q);
        tt32_r3_2st4(x, tmp, M);
        for (int i = 0; i < 4; i++) tt32_vmerge_transpose(tmp + i * q, x, Q, M, i * Q, down);
        return;
    }
    for (long long k = 0; k < (M >> 1); k++) {
        __m256i vk = LOAD(x + 8*k), vm = LOAD(x + 8*(M - 1 - k));
        TT32_R1(vk, vm);
        STORE(x + 8*k, vk); STORE(x + 8*(M - 1 - k), vm);
    }
    tt32_vmerge_up(x, M);
    for (long long k = 0; k < (M >> 1); k++) {
        __m256i vk = LOAD(x + 8*k), vm = LOAD(x + 8*(M - 1 - k));
        TT32_R2(vk, vm);
        STORE(x + 8*k, vk); STORE(x + 8*(M - 1 - k), vm);
    }
    tt32_vmerge_up(x, M);
    for (long long k = 0; k < (M >> 1); k++) {
        __m256i vk = LOAD(x + 8*k), vm = LOAD(x + 8*(M - 1 - k));
        TT32_R3(vk, vm);
        STORE(tmp + 8*k, vk); STORE(tmp + 8*(M - 1 - k), vm);
    }
    tt32_vmerge_transpose(tmp, x, M, M, 0, down);
}
#endif

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void tt32_vpm_leaf_small(int32_t *x, long long n, int down) {
    TTSORT_ALIGN64 int32_t tmp[1024];
    tt32_vpm_finish_buf(x, tmp, n >> 3, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void tt32_vpm_leaf_l1(int32_t *x, long long n, int down) {
    TTSORT_ALIGN64 int32_t tmp[8192];
    tt32_vpm_finish_buf(x, tmp, n >> 3, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif

TTSORT_NOINLINE static void tt32_V_16(int32_t *x, int down) {
    __m256i h0 = LOAD(x), h1 = LOAD(x + 8), a, b, u, v;
    if (!down) {
        MINMAX32(h0, h1);
        a = _mm256_permute2x128_si256(h0, h1, 0x20); b = _mm256_permute2x128_si256(h0, h1, 0x31);
        MINMAX32(a, b);
        u = _mm256_unpacklo_epi64(a, b); v = _mm256_unpackhi_epi64(a, b);
        MINMAX32(u, v);
        a = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u), _mm256_castsi256_ps(v), 0x88));
        b = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u), _mm256_castsi256_ps(v), 0xDD));
        MINMAX32(a, b);
    } else {
        MINMAX32(h1, h0);
        a = _mm256_permute2x128_si256(h0, h1, 0x20); b = _mm256_permute2x128_si256(h0, h1, 0x31);
        MINMAX32(b, a);
        u = _mm256_unpacklo_epi64(a, b); v = _mm256_unpackhi_epi64(a, b);
        MINMAX32(v, u);
        a = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u), _mm256_castsi256_ps(v), 0x88));
        b = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u), _mm256_castsi256_ps(v), 0xDD));
        MINMAX32(b, a);
    }
    __m256i t_lo = _mm256_unpacklo_epi32(a, b), t_hi = _mm256_unpackhi_epi32(a, b);
    a = _mm256_unpacklo_epi64(t_lo, t_hi); b = _mm256_unpackhi_epi64(t_lo, t_hi);
    STORE(x,     _mm256_permute2x128_si256(a, b, 0x20));
    STORE(x + 8, _mm256_permute2x128_si256(a, b, 0x31));
}

TTSORT_NOINLINE static void tt32_V_32(int32_t *x, int down) {
    __m256i v0 = LOAD(x), v1 = LOAD(x+8), v2 = LOAD(x+16), v3 = LOAD(x+24);
    __m256i a0, b0, a1, b1, u0, w0, u1, w1;
    if (!down) {
        MINMAX32(v0, v2); MINMAX32(v1, v3); MINMAX32(v0, v1); MINMAX32(v2, v3);
        a0 = _mm256_permute2x128_si256(v0, v1, 0x20); b0 = _mm256_permute2x128_si256(v0, v1, 0x31);
        a1 = _mm256_permute2x128_si256(v2, v3, 0x20); b1 = _mm256_permute2x128_si256(v2, v3, 0x31);
        MINMAX32(a0, b0); MINMAX32(a1, b1);
        u0 = _mm256_unpacklo_epi64(a0, b0); w0 = _mm256_unpackhi_epi64(a0, b0);
        u1 = _mm256_unpacklo_epi64(a1, b1); w1 = _mm256_unpackhi_epi64(a1, b1);
        MINMAX32(u0, w0); MINMAX32(u1, w1);
        a0 = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u0), _mm256_castsi256_ps(w0), 0x88));
        b0 = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u0), _mm256_castsi256_ps(w0), 0xDD));
        a1 = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u1), _mm256_castsi256_ps(w1), 0x88));
        b1 = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u1), _mm256_castsi256_ps(w1), 0xDD));
        MINMAX32(a0, b0); MINMAX32(a1, b1);
    } else {
        MINMAX32(v2, v0); MINMAX32(v3, v1); MINMAX32(v1, v0); MINMAX32(v3, v2);
        a0 = _mm256_permute2x128_si256(v0, v1, 0x20); b0 = _mm256_permute2x128_si256(v0, v1, 0x31);
        a1 = _mm256_permute2x128_si256(v2, v3, 0x20); b1 = _mm256_permute2x128_si256(v2, v3, 0x31);
        MINMAX32(b0, a0); MINMAX32(b1, a1);
        u0 = _mm256_unpacklo_epi64(a0, b0); w0 = _mm256_unpackhi_epi64(a0, b0);
        u1 = _mm256_unpacklo_epi64(a1, b1); w1 = _mm256_unpackhi_epi64(a1, b1);
        MINMAX32(w0, u0); MINMAX32(w1, u1);
        a0 = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u0), _mm256_castsi256_ps(w0), 0x88));
        b0 = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u0), _mm256_castsi256_ps(w0), 0xDD));
        a1 = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u1), _mm256_castsi256_ps(w1), 0x88));
        b1 = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u1), _mm256_castsi256_ps(w1), 0xDD));
        MINMAX32(b0, a0); MINMAX32(b1, a1);
    }
    u0 = _mm256_unpacklo_epi32(a0, b0); w0 = _mm256_unpackhi_epi32(a0, b0);
    u1 = _mm256_unpacklo_epi32(a1, b1); w1 = _mm256_unpackhi_epi32(a1, b1);
    a0 = _mm256_unpacklo_epi64(u0, w0); b0 = _mm256_unpackhi_epi64(u0, w0);
    a1 = _mm256_unpacklo_epi64(u1, w1); b1 = _mm256_unpackhi_epi64(u1, w1);
    STORE(x,    _mm256_permute2x128_si256(a0, b0, 0x20));
    STORE(x+8,  _mm256_permute2x128_si256(a0, b0, 0x31));
    STORE(x+16, _mm256_permute2x128_si256(a1, b1, 0x20));
    STORE(x+24, _mm256_permute2x128_si256(a1, b1, 0x31));
}

TTSORT_NOINLINE static void tt32_V_64(int32_t *x, int down) {
    __m256i v0 = LOAD(x),    v1 = LOAD(x+8),  v2 = LOAD(x+16), v3 = LOAD(x+24);
    __m256i v4 = LOAD(x+32), v5 = LOAD(x+40), v6 = LOAD(x+48), v7 = LOAD(x+56);
    if (!down) {
        MINMAX32(v0,v4); MINMAX32(v1,v5); MINMAX32(v2,v6); MINMAX32(v3,v7);
        MINMAX32(v0,v2); MINMAX32(v1,v3); MINMAX32(v4,v6); MINMAX32(v5,v7);
        MINMAX32(v0,v1); MINMAX32(v2,v3); MINMAX32(v4,v5); MINMAX32(v6,v7);
        TRANSPOSE_8X8_I32(v0,v1,v2,v3,v4,v5,v6,v7);
        MINMAX32(v0,v4); MINMAX32(v1,v5); MINMAX32(v2,v6); MINMAX32(v3,v7);
        MINMAX32(v0,v2); MINMAX32(v1,v3); MINMAX32(v4,v6); MINMAX32(v5,v7);
        MINMAX32(v0,v1); MINMAX32(v2,v3); MINMAX32(v4,v5); MINMAX32(v6,v7);
        TRANSPOSE_8X8_I32(v0,v1,v2,v3,v4,v5,v6,v7);
    } else {
        MINMAX32(v4,v0); MINMAX32(v5,v1); MINMAX32(v6,v2); MINMAX32(v7,v3);
        MINMAX32(v2,v0); MINMAX32(v3,v1); MINMAX32(v6,v4); MINMAX32(v7,v5);
        MINMAX32(v1,v0); MINMAX32(v3,v2); MINMAX32(v5,v4); MINMAX32(v7,v6);
        TRANSPOSE_8X8_I32(v0,v1,v2,v3,v4,v5,v6,v7);
        MINMAX32(v4,v0); MINMAX32(v5,v1); MINMAX32(v6,v2); MINMAX32(v7,v3);
        MINMAX32(v2,v0); MINMAX32(v3,v1); MINMAX32(v6,v4); MINMAX32(v7,v5);
        MINMAX32(v1,v0); MINMAX32(v3,v2); MINMAX32(v5,v4); MINMAX32(v7,v6);
        TRANSPOSE_8X8_I32(v0,v1,v2,v3,v4,v5,v6,v7);
    }
    STORE(x,v0);    STORE(x+8,v1);  STORE(x+16,v2); STORE(x+24,v3);
    STORE(x+32,v4); STORE(x+40,v5); STORE(x+48,v6); STORE(x+56,v7);
}

TTSORT_NOINLINE static void tt32_V_128(int32_t *x, int down) {
    __m256i a0, a1, a2, a3, a4, a5, a6, a7, b;
    if (!down) {
        a0 = LOAD(x+0);  b = LOAD(x+64);  MINMAX32(a0, b); STORE(x+64, b);
        a1 = LOAD(x+8);  b = LOAD(x+72);  MINMAX32(a1, b); STORE(x+72, b);
        a2 = LOAD(x+16); b = LOAD(x+80);  MINMAX32(a2, b); STORE(x+80, b);
        a3 = LOAD(x+24); b = LOAD(x+88);  MINMAX32(a3, b); STORE(x+88, b);
        a4 = LOAD(x+32); b = LOAD(x+96);  MINMAX32(a4, b); STORE(x+96, b);
        a5 = LOAD(x+40); b = LOAD(x+104); MINMAX32(a5, b); STORE(x+104, b);
        a6 = LOAD(x+48); b = LOAD(x+112); MINMAX32(a6, b); STORE(x+112, b);
        a7 = LOAD(x+56); b = LOAD(x+120); MINMAX32(a7, b); STORE(x+120, b);
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" ::: "memory");
#endif
        MINMAX32(a0,a4); MINMAX32(a1,a5); MINMAX32(a2,a6); MINMAX32(a3,a7);
        MINMAX32(a0,a2); MINMAX32(a1,a3); MINMAX32(a4,a6); MINMAX32(a5,a7);
        MINMAX32(a0,a1); MINMAX32(a2,a3); MINMAX32(a4,a5); MINMAX32(a6,a7);
        TRANSPOSE_8X8_I32(a0,a1,a2,a3,a4,a5,a6,a7);
        MINMAX32(a0,a4); MINMAX32(a1,a5); MINMAX32(a2,a6); MINMAX32(a3,a7);
        MINMAX32(a0,a2); MINMAX32(a1,a3); MINMAX32(a4,a6); MINMAX32(a5,a7);
        MINMAX32(a0,a1); MINMAX32(a2,a3); MINMAX32(a4,a5); MINMAX32(a6,a7);
        TRANSPOSE_8X8_I32(a0,a1,a2,a3,a4,a5,a6,a7);
        STORE(x+0,a0); STORE(x+8,a1); STORE(x+16,a2); STORE(x+24,a3);
        STORE(x+32,a4); STORE(x+40,a5); STORE(x+48,a6); STORE(x+56,a7);
        tt32_V_64(x + 64, 0);
    } else {
        a0 = LOAD(x+0);  b = LOAD(x+64);  MINMAX32(b, a0); STORE(x+64, b);
        a1 = LOAD(x+8);  b = LOAD(x+72);  MINMAX32(b, a1); STORE(x+72, b);
        a2 = LOAD(x+16); b = LOAD(x+80);  MINMAX32(b, a2); STORE(x+80, b);
        a3 = LOAD(x+24); b = LOAD(x+88);  MINMAX32(b, a3); STORE(x+88, b);
        a4 = LOAD(x+32); b = LOAD(x+96);  MINMAX32(b, a4); STORE(x+96, b);
        a5 = LOAD(x+40); b = LOAD(x+104); MINMAX32(b, a5); STORE(x+104, b);
        a6 = LOAD(x+48); b = LOAD(x+112); MINMAX32(b, a6); STORE(x+112, b);
        a7 = LOAD(x+56); b = LOAD(x+120); MINMAX32(b, a7); STORE(x+120, b);
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" ::: "memory");
#endif
        MINMAX32(a4,a0); MINMAX32(a5,a1); MINMAX32(a6,a2); MINMAX32(a7,a3);
        MINMAX32(a2,a0); MINMAX32(a3,a1); MINMAX32(a6,a4); MINMAX32(a7,a5);
        MINMAX32(a1,a0); MINMAX32(a3,a2); MINMAX32(a5,a4); MINMAX32(a7,a6);
        TRANSPOSE_8X8_I32(a0,a1,a2,a3,a4,a5,a6,a7);
        MINMAX32(a4,a0); MINMAX32(a5,a1); MINMAX32(a6,a2); MINMAX32(a7,a3);
        MINMAX32(a2,a0); MINMAX32(a3,a1); MINMAX32(a6,a4); MINMAX32(a7,a5);
        MINMAX32(a1,a0); MINMAX32(a3,a2); MINMAX32(a5,a4); MINMAX32(a7,a6);
        TRANSPOSE_8X8_I32(a0,a1,a2,a3,a4,a5,a6,a7);
        STORE(x+0,a0); STORE(x+8,a1); STORE(x+16,a2); STORE(x+24,a3);
        STORE(x+32,a4); STORE(x+40,a5); STORE(x+48,a6); STORE(x+56,a7);
        tt32_V_64(x + 64, 1);
    }
}

TTSORT_NOINLINE static void tt32_V_pow2(int32_t *x, long long n, int down) {
    if (n <= 1) return;
    if (n == 2) { if (!down) SCALAR_MINMAX32(x[0],x[1]); else SCALAR_MINMAX32(x[1],x[0]); return; }
    if (n == 4) {
        int32_t a=x[0], b=x[1], c=x[2], d=x[3];
        if (!down) { SCALAR_MINMAX32(a,c); SCALAR_MINMAX32(b,d); SCALAR_MINMAX32(a,b); SCALAR_MINMAX32(c,d); }
        else       { SCALAR_MINMAX32(c,a); SCALAR_MINMAX32(d,b); SCALAR_MINMAX32(b,a); SCALAR_MINMAX32(d,c); }
        x[0]=a; x[1]=b; x[2]=c; x[3]=d; return;
    }
    if (n == 8)   { __m256i v = tt32_V_8_reg(LOAD(x)); if (down) v = REV8_I32(v); STORE(x, v); return; }
    if (n == 16)  { tt32_V_16(x, down); return; }
    if (n == 32)  { tt32_V_32(x, down); return; }
    if (n == 64)  { tt32_V_64(x, down); return; }
    if (n == 128) { tt32_V_128(x, down); return; }
    if (n == 256) { tt32_2stage_4(x, 64, down); for (int i=0;i<4;i++) tt32_V_64(x+64*i, down); return; }
    long long p = n >> 3;
    if (!down) tt32_3stage_8_up(x, p, p); else tt32_3stage_8_down(x, p);
    for (int i = 0; i < 8; i++) tt32_V_pow2(x + p*i, p, down);
}

TTSORT_NOINLINE static void tt32_sort_pow2(int32_t *x, long long n, int down) {
    if (n <= 8)   { __m256i v = tt32_sort_8_reg(LOAD(x)); if (down) v = REV8_I32(v); STORE(x, v); return; }
    if (n == 16)  { tt32_sort_16_up(x); if (down) tt32_reverse(x, 16); return; }
    if (n == 32)  { tt32_sort_32_up(x); if (down) tt32_reverse(x, 32); return; }
    if (n == 64)  { tt32_sort_64_up(x); if (down) tt32_reverse(x, 64); return; }
    if (n == 128) { tt32_sort_128_up(x); if (down) tt32_reverse(x, 128); return; }
    if (n == 256) {
        tt32_sort_128_up(x); tt32_sort_128_up(x + 128);
        if (!down) tt32_reverse(x, 128); else tt32_reverse(x + 128, 128);
        tt32_V_pow2(x, 256, down);
        return;
    }
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n <= 1024) { tt32_vpm_leaf_small(x, n, down); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 8192) { tt32_vpm_leaf_l1(x, n, down); return; }
#endif
    long long h = n >> 1;
    tt32_sort_pow2(x, h, !down);
    tt32_sort_pow2(x + h, h, down);
    tt32_V_pow2(x, n, down);
}

static inline void tt32_pad_in(int32_t *buf, const int32_t *x, long long n, long long cap) {
    __m256i inf = _mm256_set1_epi32(INT32_MAX);
    long long k = n & ~7LL;
    for (long long i = 0; i < k; i += 8) STORE(buf + i, LOAD(x + i));
    STORE(buf + k, tt32_tail_load(x + k, n - k));
    for (long long i = k + 8; i < cap; i += 8) STORE(buf + i, inf);
}

static inline void tt32_pad_out(int32_t *x, const int32_t *buf, long long n) {
    for (long long i = 0; i + 8 < n; i += 8) STORE(x + i, LOAD(buf + i));
    STORE(x + n - 8, LOAD(buf + n - 8));
}

static inline __m256i tt32_float_flip_vec(__m256i v) {
    return _mm256_xor_si256(v, _mm256_srli_epi32(_mm256_srai_epi32(v, 31), 1));
}

#define PUB_PFX           tt32
#define PUB_B             avx2
#define PUB_BITS          32
#define PUB_VEC           __m256i
#define PUB_LANES         8
#define PUB_LOAD          LOAD
#define PUB_STORE         STORE
#define PUB_SET1          _mm256_set1_epi32
#define PUB_XOR           _mm256_xor_si256
#define PUB_FLOAT_FLIP    tt32_float_flip_vec
#define PUB_DOWN_POW2_MIN 8
#define PUB_Q_INIT        128
#define PUB_3Q4_MIN_N     1024
#define PUB_SORT_POW2     tt32_sort_pow2
#define PUB_V_POW2        tt32_V_pow2
#define PUB_3STAGE_6_UP   tt32_3stage_6_up
#define PUB_3STAGE_6_DOWN tt32_3stage_6_down
#define PUB_V_SORT        tt32_V_sort
#define PUB_REVERSE       tt32_reverse
#include "ttsort_pub_sort.inc"

TTSORT_NOINLINE static void tt32_sort_pad(int32_t *x, long long n, long long cap) {
    TTSORT_ALIGN64 int32_t buf[256];
    tt32_pad_in(buf, x, n, cap);
    if (cap == 192) tt32_sort_3q2(buf, 128);
    else            tt32_sort_pow2(buf, cap, 0);
    tt32_pad_out(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void tt32_sort_pad96(int32_t *x, long long n) {
    TTSORT_ALIGN64 int32_t buf[768];
    tt32_pad_in(buf, x, n, 768);
    tt32_vpm_finish_96(buf);
    tt32_pad_out(x, buf, n);
    ttsort_secure_zero(buf, sizeof buf);
}
#endif

void ttsort_avx2_int32(int32_t *x, long long n) {
    if (n <= 1) return;
    if (!(n & (n - 1))) {
        switch (n) {
            case 2: case 4: ttsort_sort_small32(x, n); return;
            case 8:   STORE(x, tt32_sort_8_reg(LOAD(x))); return;
            case 16:  tt32_sort_16_up(x); return;
            case 32:  tt32_sort_32_up(x); return;
            case 64:  tt32_sort_64_up(x); return;
            case 128: tt32_sort_128_up(x); return;
            default:  tt32_sort_pow2(x, n, 0); return;
        }
    }
    if (n <= 7)   { ttsort_sort_small32(x, n); return; }
    if (n < 16)   { tt32_sort_8to16(x, n); return; }
    if (n < 32)   { tt32_sort_16to32(x, n); return; }
    if (n < 64)   { tt32_sort_32to64(x, n); return; }
    if (n < 128)  { tt32_sort_pad(x, n, 128); return; }
    if (n >= 161 && n < 192)  { tt32_sort_pad(x, n, 192); return; }
    if (n >= 193 && n < 256)  { tt32_sort_pad(x, n, 256); return; }
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n == 768)             { tt32_vpm_finish_96(x); return; }
    if (n >= 705 && n < 768)  { tt32_sort_pad96(x, n); return; }
#endif
    tt32_sort_tail(x, n);
}

/* Shared AVX2 int64 helpers for Intel (XOR-AND-XOR) and AMD (vblendvpd) engines. */
static inline __m256i tt64_load_clamped(const int64_t *x, long long base, long long n) {
    long long pos = n < base + 4 ? n : base + 4;
    return tt64_tail_load(x + base, pos - base);
}

static inline void tt64_store_clamped(int64_t *x, long long base, long long n, __m256i v) {
    long long pos = n < base + 4 ? n : base + 4;
    __m256i idx = _mm256_add_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                                   _mm256_set1_epi32((int)(2 * pos)));
    STORE(x + pos - 4, _mm256_permutevar8x32_epi32(v, idx));
}

static inline void tt64_pad_in(int64_t *buf, const int64_t *x, long long n, long long cap) {
    __m256i inf = _mm256_set1_epi64x(INT64_MAX);
    long long k = n & ~3LL;
    for (long long i = 0; i < k; i += 4) STORE(buf + i, LOAD(x + i));
    STORE(buf + k, tt64_tail_load(x + k, n - k));
    for (long long i = k + 4; i < cap; i += 4) STORE(buf + i, inf);
}

static inline void tt64_pad_out(int64_t *x, const int64_t *buf, long long n) {
    for (long long i = 0; i + 4 < n; i += 4) STORE(x + i, LOAD(buf + i));
    STORE(x + n - 4, LOAD(buf + n - 4));
}

static inline __m256i tt64_float_flip_vec(__m256i v) {
    return _mm256_xor_si256(v, _mm256_srli_epi64(_mm256_cmpgt_epi64(_mm256_setzero_si256(), v), 1));
}

#define I64_PFX tt64
#define I64_PUB avx2
#define I64_MM  MINMAX64
#include "ttsort_avx2_i64.inc"

#define I64_PFX tt64a
#define I64_PUB avx2_amd
#define I64_MM  MINMAX64_BLEND
#include "ttsort_avx2_i64.inc"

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

#define MINMAX16(a, b) do { \
    __m256i tt_lo = _mm256_min_epi16((a), (b)); \
    (b) = _mm256_max_epi16((a), (b)); \
    (a) = tt_lo; \
} while (0)

#if !defined(TTSORT_NO_MALLOC) || TTSORT_MAX_STACK_BYTES >= 4096
#define VPM_PFX            tt16
#define VPM_TY             int16_t
#define VPM_VEC            __m256i
#define VPM_LOAD           LOAD
#define VPM_STORE          STORE
#define VPM_MM             MINMAX16
#define VPM_REV(v)         (v)
#define VPM_LANES          16
#define VPM_NO_REVERSE     1
#if TTSORT_MAX_STACK_BYTES >= 4096
#define VPM_ENABLE_SMOOTH3 1
#endif
#include "ttsort_vpm.inc"

static inline __m256i tt16_swap1(__m256i v) {
    return _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(v, 0xB1), 0xB1);
}
static inline __m256i tt16_rev4(__m256i v) {
    return _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(v, 0x1B), 0x1B);
}
static inline void tt16_lane_r1(__m256i *vk, __m256i *vm) {
    __m256i a = *vk, vp = tt16_swap1(*vm);
    __m256i lo = _mm256_min_epi16(a, vp), hi = _mm256_max_epi16(a, vp);
    *vk = _mm256_blend_epi16(lo, hi, 0xAA);
    *vm = tt16_swap1(_mm256_blend_epi16(hi, lo, 0xAA));
}
static inline void tt16_lane_r2(__m256i *vk, __m256i *vm) {
    __m256i a = *vk, vp = tt16_rev4(*vm);
    __m256i lo = _mm256_min_epi16(a, vp), hi = _mm256_max_epi16(a, vp);
    __m256i nk = _mm256_blend_epi16(lo, hi, 0xCC);
    __m256i nm = tt16_rev4(_mm256_blend_epi16(hi, lo, 0xCC));
    __m256i pk = tt16_swap1(nk), pm = tt16_swap1(nm);
    *vk = _mm256_blend_epi16(_mm256_min_epi16(nk, pk), _mm256_max_epi16(nk, pk), 0xAA);
    *vm = _mm256_blend_epi16(_mm256_min_epi16(nm, pm), _mm256_max_epi16(nm, pm), 0xAA);
}
static inline void tt16_lane_r4(__m256i *vk, __m256i *vm) {
    const __m256i rev8_b = _mm256_setr_epi8(
        14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1,
        14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1);
    __m256i a = *vk, vp = _mm256_shuffle_epi8(*vm, rev8_b);
    __m256i lo = _mm256_min_epi16(a, vp), hi = _mm256_max_epi16(a, vp);
    __m256i nk = _mm256_blend_epi16(lo, hi, 0xF0);
    __m256i nm = _mm256_shuffle_epi8(_mm256_blend_epi16(hi, lo, 0xF0), rev8_b);
    __m256i pk = _mm256_shuffle_epi32(nk, 0xB1), pm = _mm256_shuffle_epi32(nm, 0xB1);
    nk = _mm256_blend_epi16(_mm256_min_epi16(nk, pk), _mm256_max_epi16(nk, pk), 0xCC);
    nm = _mm256_blend_epi16(_mm256_min_epi16(nm, pm), _mm256_max_epi16(nm, pm), 0xCC);
    pk = tt16_swap1(nk); pm = tt16_swap1(nm);
    *vk = _mm256_blend_epi16(_mm256_min_epi16(nk, pk), _mm256_max_epi16(nk, pk), 0xAA);
    *vm = _mm256_blend_epi16(_mm256_min_epi16(nm, pm), _mm256_max_epi16(nm, pm), 0xAA);
}
static inline void tt16_lane_r8(__m256i *vk, __m256i *vm) {
    const __m256i rev8_b = _mm256_setr_epi8(
        14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1,
        14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1);
    __m256i a = *vk, vp = _mm256_shuffle_epi8(_mm256_permute2x128_si256(*vm, *vm, 0x01), rev8_b);
    __m256i lo = _mm256_min_epi16(a, vp), hi = _mm256_max_epi16(a, vp);
    __m256i nk = _mm256_permute2x128_si256(lo, hi, 0x30);
    __m256i nm_r = _mm256_permute2x128_si256(hi, lo, 0x30);
    __m256i nm = _mm256_shuffle_epi8(_mm256_permute2x128_si256(nm_r, nm_r, 0x01), rev8_b);
    __m256i pk = _mm256_shuffle_epi32(nk, 0x4E), pm = _mm256_shuffle_epi32(nm, 0x4E);
    nk = _mm256_blend_epi16(_mm256_min_epi16(nk, pk), _mm256_max_epi16(nk, pk), 0xF0);
    nm = _mm256_blend_epi16(_mm256_min_epi16(nm, pm), _mm256_max_epi16(nm, pm), 0xF0);
    pk = _mm256_shuffle_epi32(nk, 0xB1); pm = _mm256_shuffle_epi32(nm, 0xB1);
    nk = _mm256_blend_epi16(_mm256_min_epi16(nk, pk), _mm256_max_epi16(nk, pk), 0xCC);
    nm = _mm256_blend_epi16(_mm256_min_epi16(nm, pm), _mm256_max_epi16(nm, pm), 0xCC);
    pk = tt16_swap1(nk); pm = tt16_swap1(nm);
    *vk = _mm256_blend_epi16(_mm256_min_epi16(nk, pk), _mm256_max_epi16(nk, pk), 0xAA);
    *vm = _mm256_blend_epi16(_mm256_min_epi16(nm, pm), _mm256_max_epi16(nm, pm), 0xAA);
}

TTSORT_NOINLINE static void tt16_vmerge8_transpose_out(const int16_t *src, int16_t *out,
                                                       long long M_tot, long long rb, int down) {
    __m256i r0 = LOAD(src + 0),  r1 = LOAD(src + 16), r2 = LOAD(src + 32),  r3 = LOAD(src + 48);
    __m256i r4 = LOAD(src + 64), r5 = LOAD(src + 80), r6 = LOAD(src + 96),  r7 = LOAD(src + 112);
    MINMAX16(r0, r4); MINMAX16(r1, r5); MINMAX16(r2, r6); MINMAX16(r3, r7);
    MINMAX16(r0, r2); MINMAX16(r1, r3); MINMAX16(r4, r6); MINMAX16(r5, r7);
    MINMAX16(r0, r1); MINMAX16(r2, r3); MINMAX16(r4, r5); MINMAX16(r6, r7);
    __m256i t0 = _mm256_unpacklo_epi16(r0, r1), t1 = _mm256_unpackhi_epi16(r0, r1);
    __m256i t2 = _mm256_unpacklo_epi16(r2, r3), t3 = _mm256_unpackhi_epi16(r2, r3);
    __m256i t4 = _mm256_unpacklo_epi16(r4, r5), t5 = _mm256_unpackhi_epi16(r4, r5);
    __m256i t6 = _mm256_unpacklo_epi16(r6, r7), t7 = _mm256_unpackhi_epi16(r6, r7);
    __m256i u0 = _mm256_unpacklo_epi32(t0, t2), u1 = _mm256_unpackhi_epi32(t0, t2);
    __m256i u2 = _mm256_unpacklo_epi32(t1, t3), u3 = _mm256_unpackhi_epi32(t1, t3);
    __m256i u4 = _mm256_unpacklo_epi32(t4, t6), u5 = _mm256_unpackhi_epi32(t4, t6);
    __m256i u6 = _mm256_unpacklo_epi32(t5, t7), u7 = _mm256_unpackhi_epi32(t5, t7);
    r0 = _mm256_unpacklo_epi64(u0, u4); r1 = _mm256_unpackhi_epi64(u0, u4);
    r2 = _mm256_unpacklo_epi64(u1, u5); r3 = _mm256_unpackhi_epi64(u1, u5);
    r4 = _mm256_unpacklo_epi64(u2, u6); r5 = _mm256_unpackhi_epi64(u2, u6);
    r6 = _mm256_unpacklo_epi64(u3, u7); r7 = _mm256_unpackhi_epi64(u3, u7);
    if (!down) {
#define TT16_ST_UP(j, rv) do { \
    _mm_storeu_si128((__m128i *)(out + (j) * M_tot + rb),       _mm256_castsi256_si128(rv)); \
    _mm_storeu_si128((__m128i *)(out + (8 + (j)) * M_tot + rb), _mm256_extracti128_si256((rv), 1)); \
} while (0)
        TT16_ST_UP(0, r0); TT16_ST_UP(1, r1); TT16_ST_UP(2, r2); TT16_ST_UP(3, r3);
        TT16_ST_UP(4, r4); TT16_ST_UP(5, r5); TT16_ST_UP(6, r6); TT16_ST_UP(7, r7);
#undef TT16_ST_UP
    } else {
        const __m128i rev8 = _mm_setr_epi8(14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1);
        long long dr = M_tot - 8 - rb;
#define TT16_ST_DN(j, rv) do { \
    _mm_storeu_si128((__m128i *)(out + (15 - (j)) * M_tot + dr), _mm_shuffle_epi8(_mm256_castsi256_si128(rv), rev8)); \
    _mm_storeu_si128((__m128i *)(out + (7 - (j)) * M_tot + dr),  _mm_shuffle_epi8(_mm256_extracti128_si256((rv), 1), rev8)); \
} while (0)
        TT16_ST_DN(0, r0); TT16_ST_DN(1, r1); TT16_ST_DN(2, r2); TT16_ST_DN(3, r3);
        TT16_ST_DN(4, r4); TT16_ST_DN(5, r5); TT16_ST_DN(6, r6); TT16_ST_DN(7, r7);
#undef TT16_ST_DN
    }
}

static void tt16_vmerge_transpose(int16_t *tmp, int16_t *out, long long M, long long M_tot, long long rb, int down) {
    if (M == 8) { tt16_vmerge8_transpose_out(tmp, out, M_tot, rb, down); return; }
    if (M == 16) {
        for (int i = 0; i < 128; i += 16) {
            __m256i a = LOAD(tmp + i), b = LOAD(tmp + 128 + i);
            MINMAX16(a, b);
            STORE(tmp + i, a); STORE(tmp + 128 + i, b);
        }
        tt16_vmerge8_transpose_out(tmp, out, M_tot, rb, down);
        tt16_vmerge8_transpose_out(tmp + 128, out, M_tot, rb + 8, down);
        return;
    }
    if (M == 32) {
        for (int i = 0; i < 128; i += 16) {
            __m256i a0 = LOAD(tmp + i),       a1 = LOAD(tmp + 128 + i);
            __m256i a2 = LOAD(tmp + 256 + i), a3 = LOAD(tmp + 384 + i);
            MINMAX16(a0, a2); MINMAX16(a1, a3); MINMAX16(a0, a1); MINMAX16(a2, a3);
            STORE(tmp + i, a0);       STORE(tmp + 128 + i, a1);
            STORE(tmp + 256 + i, a2); STORE(tmp + 384 + i, a3);
        }
        for (int i = 0; i < 4; i++) tt16_vmerge8_transpose_out(tmp + 128 * i, out, M_tot, rb + 8 * i, down);
        return;
    }
    long long P = M >> 3, p = P * 16;
    for (long long i = 0; i < p; i += 16) {
        __m256i x0 = LOAD(tmp + i),         x1 = LOAD(tmp + p + i);
        __m256i x2 = LOAD(tmp + 2 * p + i), x3 = LOAD(tmp + 3 * p + i);
        __m256i x4 = LOAD(tmp + 4 * p + i), x5 = LOAD(tmp + 5 * p + i);
        __m256i x6 = LOAD(tmp + 6 * p + i), x7 = LOAD(tmp + 7 * p + i);
        MINMAX16(x0, x4); MINMAX16(x1, x5); MINMAX16(x2, x6); MINMAX16(x3, x7);
        MINMAX16(x0, x2); MINMAX16(x1, x3); MINMAX16(x4, x6); MINMAX16(x5, x7);
        MINMAX16(x0, x1); MINMAX16(x2, x3); MINMAX16(x4, x5); MINMAX16(x6, x7);
        STORE(tmp + i, x0);         STORE(tmp + p + i, x1);
        STORE(tmp + 2 * p + i, x2); STORE(tmp + 3 * p + i, x3);
        STORE(tmp + 4 * p + i, x4); STORE(tmp + 5 * p + i, x5);
        STORE(tmp + 6 * p + i, x6); STORE(tmp + 7 * p + i, x7);
    }
    for (int i = 0; i < 8; i++) tt16_vmerge_transpose(tmp + p * i, out, P, M_tot, rb + P * i, down);
}

#define DEF_TT16_R_1ST2(NAME, LFN) \
TTSORT_NOINLINE static void NAME(int16_t *src, int16_t *dst, long long M) { \
    long long H = M >> 1, h = H * 16; \
    for (long long i = 0; i < (H >> 1); i++) { \
        long long o1 = i * 16, o2 = (H - 1 - i) * 16; \
        __m256i a0 = LOAD(src + o1), b1 = LOAD(src + h + o2); LFN(&a0, &b1); \
        __m256i b0 = LOAD(src + o2), a1 = LOAD(src + h + o1); LFN(&b0, &a1); \
        MINMAX16(a0, a1); MINMAX16(b0, b1); \
        STORE(dst + o1, a0); STORE(dst + h + o1, a1); \
        STORE(dst + o2, b0); STORE(dst + h + o2, b1); \
    } \
}
#define DEF_TT16_R_2ST4(NAME, LFN) \
TTSORT_NOINLINE static void NAME(int16_t *src, int16_t *dst, long long M) { \
    long long Q = M >> 2, q = Q * 16; \
    for (long long i = 0; i < (Q >> 1); i++) { \
        long long o1 = i * 16, o2 = (Q - 1 - i) * 16; \
        __m256i a0 = LOAD(src + 0*q + o1), b3 = LOAD(src + 3*q + o2); LFN(&a0, &b3); \
        __m256i a1 = LOAD(src + 1*q + o1), b2 = LOAD(src + 2*q + o2); LFN(&a1, &b2); \
        __m256i b0 = LOAD(src + 0*q + o2), a3 = LOAD(src + 3*q + o1); LFN(&b0, &a3); \
        __m256i b1 = LOAD(src + 1*q + o2), a2 = LOAD(src + 2*q + o1); LFN(&b1, &a2); \
        MINMAX16(a0, a2); MINMAX16(a1, a3); MINMAX16(a0, a1); MINMAX16(a2, a3); \
        STORE(dst + 0*q + o1, a0); STORE(dst + 1*q + o1, a1); STORE(dst + 2*q + o1, a2); STORE(dst + 3*q + o1, a3); \
        MINMAX16(b0, b2); MINMAX16(b1, b3); MINMAX16(b0, b1); MINMAX16(b2, b3); \
        STORE(dst + 0*q + o2, b0); STORE(dst + 1*q + o2, b1); STORE(dst + 2*q + o2, b2); STORE(dst + 3*q + o2, b3); \
    } \
}
DEF_TT16_R_1ST2(tt16_r1_1st2, tt16_lane_r1)
DEF_TT16_R_1ST2(tt16_r2_1st2, tt16_lane_r2)
DEF_TT16_R_1ST2(tt16_r4_1st2, tt16_lane_r4)
DEF_TT16_R_1ST2(tt16_r8_1st2, tt16_lane_r8)
DEF_TT16_R_2ST4(tt16_r1_2st4, tt16_lane_r1)
DEF_TT16_R_2ST4(tt16_r2_2st4, tt16_lane_r2)
DEF_TT16_R_2ST4(tt16_r4_2st4, tt16_lane_r4)
DEF_TT16_R_2ST4(tt16_r8_2st4, tt16_lane_r8)
#undef DEF_TT16_R_1ST2
#undef DEF_TT16_R_2ST4

TTSORT_NOINLINE static void tt16_vpm_finish_buf(int16_t *x, int16_t *tmp, long long M, int down) {
    tt16_vpm_vsort(x, M);
    if (M == 16) {
        long long H = 8, h = 128;
        tt16_r1_1st2(x, x, 16); tt16_vmerge_8(x); tt16_vmerge_8(x + h);
        tt16_r2_1st2(x, x, 16); tt16_vmerge_8(x); tt16_vmerge_8(x + h);
        tt16_r4_1st2(x, x, 16); tt16_vmerge_8(x); tt16_vmerge_8(x + h);
        tt16_r8_1st2(x, tmp, 16);
        tt16_vmerge8_transpose_out(tmp, x, 16, 0, down);
        tt16_vmerge8_transpose_out(tmp + h, x, 16, H, down);
        return;
    }
    int ctz = ttsort_ctz64((uint64_t)M);
    int mod3 = ctz - 3 * ((ctz * 43) >> 7);
    if (mod3 == 1) {
        long long H = M >> 1, h = H * 16;
        tt16_r1_1st2(x, x, M); tt16_vmerge_up(x, H); tt16_vmerge_up(x + h, H);
        tt16_r2_1st2(x, x, M); tt16_vmerge_up(x, H); tt16_vmerge_up(x + h, H);
        tt16_r4_1st2(x, x, M); tt16_vmerge_up(x, H); tt16_vmerge_up(x + h, H);
        tt16_r8_1st2(x, tmp, M);
        tt16_vmerge_transpose(tmp, x, H, M, 0, down);
        tt16_vmerge_transpose(tmp + h, x, H, M, H, down);
        return;
    }
    if (mod3 == 2) {
        long long Q = M >> 2, q = Q * 16;
        tt16_r1_2st4(x, x, M); for (int i = 0; i < 4; i++) tt16_vmerge_up(x + i * q, Q);
        tt16_r2_2st4(x, x, M); for (int i = 0; i < 4; i++) tt16_vmerge_up(x + i * q, Q);
        tt16_r4_2st4(x, x, M); for (int i = 0; i < 4; i++) tt16_vmerge_up(x + i * q, Q);
        tt16_r8_2st4(x, tmp, M);
        for (int i = 0; i < 4; i++) tt16_vmerge_transpose(tmp + i * q, x, Q, M, i * Q, down);
        return;
    }
    for (long long k = 0; k < (M >> 1); k++) {
        __m256i vk = LOAD(x + 16*k), vm = LOAD(x + 16*(M - 1 - k));
        tt16_lane_r1(&vk, &vm);
        STORE(x + 16*k, vk); STORE(x + 16*(M - 1 - k), vm);
    }
    tt16_vmerge_up(x, M);
    for (long long k = 0; k < (M >> 1); k++) {
        __m256i vk = LOAD(x + 16*k), vm = LOAD(x + 16*(M - 1 - k));
        tt16_lane_r2(&vk, &vm);
        STORE(x + 16*k, vk); STORE(x + 16*(M - 1 - k), vm);
    }
    tt16_vmerge_up(x, M);
    for (long long k = 0; k < (M >> 1); k++) {
        __m256i vk = LOAD(x + 16*k), vm = LOAD(x + 16*(M - 1 - k));
        tt16_lane_r4(&vk, &vm);
        STORE(x + 16*k, vk); STORE(x + 16*(M - 1 - k), vm);
    }
    tt16_vmerge_up(x, M);
    for (long long k = 0; k < (M >> 1); k++) {
        __m256i vk = LOAD(x + 16*k), vm = LOAD(x + 16*(M - 1 - k));
        tt16_lane_r8(&vk, &vm);
        STORE(tmp + 16*k, vk); STORE(tmp + 16*(M - 1 - k), vm);
    }
    tt16_vmerge_transpose(tmp, x, M, M, 0, down);
}

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void tt16_vpm_leaf_small(int16_t *x, long long n, int down) {
    TTSORT_ALIGN64 int16_t tmp[2048];
    tt16_vpm_finish_buf(x, tmp, n >> 4, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void tt16_vpm_leaf_l1(int16_t *x, long long n, int down) {
    TTSORT_ALIGN64 int16_t tmp[16384];
    tt16_vpm_finish_buf(x, tmp, n >> 4, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#ifndef TTSORT_NO_MALLOC
TTSORT_NOINLINE static int tt16_vpm_leaf_l2(int16_t *x, long long n, int down) {
    int16_t *tmp = (int16_t *)ttsort_alloc(n, sizeof(int16_t));
    if (!tmp) return 0;
    tt16_vpm_finish_buf(x, tmp, n >> 4, down);
    ttsort_free_zero(tmp, (size_t)n * sizeof(int16_t));
    return 1;
}
#endif

static int tt16_vpm_sort_pow2(int16_t *x, long long n, int down) {
    if (n < 256) return 0;
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n <= 2048) { tt16_vpm_leaf_small(x, n, down); return 1; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 16384) { tt16_vpm_leaf_l1(x, n, down); return 1; }
#endif
#ifndef TTSORT_NO_MALLOC
    if (n <= 524288) return tt16_vpm_leaf_l2(x, n, down);
#endif
    return 0;
}

#if TTSORT_MAX_STACK_BYTES >= 4096
static inline void tt16_vclean_3x16(int16_t *x) {
    for (int i = 0; i < 256; i += 16) {
        __m256i a = LOAD(x + i), b = LOAD(x + 256 + i), c = LOAD(x + 512 + i);
        MINMAX16(a, b); MINMAX16(b, c); MINMAX16(a, b);
        STORE(x + i, a); STORE(x + 256 + i, b); STORE(x + 512 + i, c);
    }
    tt16_vmerge_up(x, 16);
    tt16_vmerge_up(x + 256, 16);
    tt16_vmerge_up(x + 512, 16);
}

TTSORT_NOINLINE static void tt16_vpm_sort_48(int16_t *x, long long n) {
    TTSORT_ALIGN64 int16_t buf[768];
    TTSORT_ALIGN64 int16_t tmp[768];
    long long i = 0;
    for (; i + 16 <= n; i += 16) STORE(buf + i, LOAD(x + i));
    for (; i < n; i++) buf[i] = x[i];
    for (; i < 768; i++) buf[i] = INT16_MAX;
    tt16_vpm_vsort_48(buf);
    for (int k = 0; k < 24; k++) {
        __m256i vk = LOAD(buf + 16*k), vm = LOAD(buf + 16*(47 - k));
        tt16_lane_r1(&vk, &vm);
        STORE(buf + 16*k, vk); STORE(buf + 16*(47 - k), vm);
    }
    tt16_vclean_3x16(buf);
    for (int k = 0; k < 24; k++) {
        __m256i vk = LOAD(buf + 16*k), vm = LOAD(buf + 16*(47 - k));
        tt16_lane_r2(&vk, &vm);
        STORE(buf + 16*k, vk); STORE(buf + 16*(47 - k), vm);
    }
    tt16_vclean_3x16(buf);
    for (int k = 0; k < 24; k++) {
        __m256i vk = LOAD(buf + 16*k), vm = LOAD(buf + 16*(47 - k));
        tt16_lane_r4(&vk, &vm);
        STORE(buf + 16*k, vk); STORE(buf + 16*(47 - k), vm);
    }
    tt16_vclean_3x16(buf);
    for (int k = 0; k < 24; k++) {
        __m256i vk = LOAD(buf + 16*k), vm = LOAD(buf + 16*(47 - k));
        tt16_lane_r8(&vk, &vm);
        STORE(tmp + 16*k, vk); STORE(tmp + 16*(47 - k), vm);
    }
    for (int j = 0; j < 256; j += 16) {
        __m256i a = LOAD(tmp + j), b = LOAD(tmp + 256 + j), c = LOAD(tmp + 512 + j);
        MINMAX16(a, b); MINMAX16(b, c); MINMAX16(a, b);
        STORE(tmp + j, a); STORE(tmp + 256 + j, b); STORE(tmp + 512 + j, c);
    }
    tt16_vmerge_transpose(tmp,       buf, 16, 48, 0,  0);
    tt16_vmerge_transpose(tmp + 256, buf, 16, 48, 16, 0);
    tt16_vmerge_transpose(tmp + 512, buf, 16, 48, 32, 0);
    for (i = 0; i + 16 <= n; i += 16) STORE(x + i, LOAD(buf + i));
    for (; i < n; i++) x[i] = buf[i];
    ttsort_secure_zero(buf, sizeof buf);
    ttsort_secure_zero(tmp, sizeof tmp);
}

TTSORT_NOINLINE static void tt16_vpm_sort_pad(int16_t *x, long long n, long long cap) {
#if TTSORT_MAX_STACK_BYTES >= 8192
    TTSORT_ALIGN64 int16_t buf[1024];
#else
    TTSORT_ALIGN64 int16_t buf[512];
#endif
    long long i = 0;
    for (; i + 16 <= n; i += 16) STORE(buf + i, LOAD(x + i));
    for (; i < n; i++) buf[i] = x[i];
    for (; i < cap; i++) buf[i] = INT16_MAX;
    tt16_vpm_leaf_small(buf, cap, 0);
    for (i = 0; i + 16 <= n; i += 16) STORE(x + i, LOAD(buf + i));
    for (; i < n; i++) x[i] = buf[i];
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
static int tt16_vpm_sort_any(int16_t *x, long long n) {
    if (n >= 577 && n <= 768) { tt16_vpm_sort_48(x, n); return 1; }
    if (n >= 385 && n < 512)  { tt16_vpm_sort_pad(x, n, 512); return 1; }
#if TTSORT_MAX_STACK_BYTES >= 8192
    if (n >= 769 && n < 1024) { tt16_vpm_sort_pad(x, n, 1024); return 1; }
#endif
    return 0;
}
#endif
#endif /* !TTSORT_NO_MALLOC || TTSORT_MAX_STACK_BYTES >= 4096 */

#define S16_PFX                avx2
#define S16_BACKEND            2
#if !defined(TTSORT_NO_MALLOC) || TTSORT_MAX_STACK_BYTES >= 4096
#define S16_VPM_SORT_POW2_HOOK tt16_vpm_sort_pow2
#endif
#if TTSORT_MAX_STACK_BYTES >= 4096
#define S16_VPM_SORT_ANY_HOOK  tt16_vpm_sort_any
#endif
#include "ttsort_16.inc"
#undef MINMAX16

#define S128_PFX     avx2
#define S128_BACKEND 2
#include "ttsort_128.inc"
#endif /* TTSORT_SUPERCOP_ONLY */

