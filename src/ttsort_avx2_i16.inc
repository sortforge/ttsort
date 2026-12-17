/* AVX2 16-lane int16 power-of-two VPM-Sort kernel.
 *
 * Shared between src/ttsort_avx2.c and SUPERCOP crypto_sort/int16/ttsortavx2.
 * Requires <immintrin.h> and "ttsort_internal.h" before inclusion.
 */
#if !defined(TTSORT_NO_MALLOC) || TTSORT_MAX_STACK_BYTES >= 4096

#define TT16_LOAD(p)     _mm256_loadu_si256((const __m256i *)(p))
#define TT16_STORE(p, v) _mm256_storeu_si256((__m256i *)(p), (v))
#define TT16_MINMAX(a, b) do { \
    __m256i tt_lo = _mm256_min_epi16((a), (b)); \
    (b) = _mm256_max_epi16((a), (b)); \
    (a) = tt_lo; \
} while (0)

#define VPM_PFX        tt16
#define VPM_TY         int16_t
#define VPM_VEC        __m256i
#define VPM_LOAD       TT16_LOAD
#define VPM_STORE      TT16_STORE
#define VPM_MM         TT16_MINMAX
#define VPM_REV(v)     (v)
#define VPM_LANES      16
#define VPM_NO_REVERSE 1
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
    __m256i r0 = TT16_LOAD(src + 0),  r1 = TT16_LOAD(src + 16), r2 = TT16_LOAD(src + 32),  r3 = TT16_LOAD(src + 48);
    __m256i r4 = TT16_LOAD(src + 64), r5 = TT16_LOAD(src + 80), r6 = TT16_LOAD(src + 96),  r7 = TT16_LOAD(src + 112);
    TT16_MINMAX(r0, r4); TT16_MINMAX(r1, r5); TT16_MINMAX(r2, r6); TT16_MINMAX(r3, r7);
    TT16_MINMAX(r0, r2); TT16_MINMAX(r1, r3); TT16_MINMAX(r4, r6); TT16_MINMAX(r5, r7);
    TT16_MINMAX(r0, r1); TT16_MINMAX(r2, r3); TT16_MINMAX(r4, r5); TT16_MINMAX(r6, r7);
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
            __m256i a = TT16_LOAD(tmp + i), b = TT16_LOAD(tmp + 128 + i);
            TT16_MINMAX(a, b);
            TT16_STORE(tmp + i, a); TT16_STORE(tmp + 128 + i, b);
        }
        tt16_vmerge8_transpose_out(tmp, out, M_tot, rb, down);
        tt16_vmerge8_transpose_out(tmp + 128, out, M_tot, rb + 8, down);
        return;
    }
    if (M == 32) {
        for (int i = 0; i < 128; i += 16) {
            __m256i a0 = TT16_LOAD(tmp + i),       a1 = TT16_LOAD(tmp + 128 + i);
            __m256i a2 = TT16_LOAD(tmp + 256 + i), a3 = TT16_LOAD(tmp + 384 + i);
            TT16_MINMAX(a0, a2); TT16_MINMAX(a1, a3); TT16_MINMAX(a0, a1); TT16_MINMAX(a2, a3);
            TT16_STORE(tmp + i, a0);       TT16_STORE(tmp + 128 + i, a1);
            TT16_STORE(tmp + 256 + i, a2); TT16_STORE(tmp + 384 + i, a3);
        }
        for (int i = 0; i < 4; i++) tt16_vmerge8_transpose_out(tmp + 128 * i, out, M_tot, rb + 8 * i, down);
        return;
    }
    long long P = M >> 3, p = P * 16;
    for (long long i = 0; i < p; i += 16) {
        __m256i x0 = TT16_LOAD(tmp + i),         x1 = TT16_LOAD(tmp + p + i);
        __m256i x2 = TT16_LOAD(tmp + 2 * p + i), x3 = TT16_LOAD(tmp + 3 * p + i);
        __m256i x4 = TT16_LOAD(tmp + 4 * p + i), x5 = TT16_LOAD(tmp + 5 * p + i);
        __m256i x6 = TT16_LOAD(tmp + 6 * p + i), x7 = TT16_LOAD(tmp + 7 * p + i);
        TT16_MINMAX(x0, x4); TT16_MINMAX(x1, x5); TT16_MINMAX(x2, x6); TT16_MINMAX(x3, x7);
        TT16_MINMAX(x0, x2); TT16_MINMAX(x1, x3); TT16_MINMAX(x4, x6); TT16_MINMAX(x5, x7);
        TT16_MINMAX(x0, x1); TT16_MINMAX(x2, x3); TT16_MINMAX(x4, x5); TT16_MINMAX(x6, x7);
        TT16_STORE(tmp + i, x0);         TT16_STORE(tmp + p + i, x1);
        TT16_STORE(tmp + 2 * p + i, x2); TT16_STORE(tmp + 3 * p + i, x3);
        TT16_STORE(tmp + 4 * p + i, x4); TT16_STORE(tmp + 5 * p + i, x5);
        TT16_STORE(tmp + 6 * p + i, x6); TT16_STORE(tmp + 7 * p + i, x7);
    }
    for (int i = 0; i < 8; i++) tt16_vmerge_transpose(tmp + p * i, out, P, M_tot, rb + P * i, down);
}

#define DEF_TT16_R_1ST2(NAME, LFN) \
TTSORT_NOINLINE static void NAME(int16_t *src, int16_t *dst, long long M) { \
    long long H = M >> 1, h = H * 16; \
    for (long long i = 0; i < (H >> 1); i++) { \
        long long o1 = i * 16, o2 = (H - 1 - i) * 16; \
        __m256i a0 = TT16_LOAD(src + o1), b1 = TT16_LOAD(src + h + o2); LFN(&a0, &b1); \
        __m256i b0 = TT16_LOAD(src + o2), a1 = TT16_LOAD(src + h + o1); LFN(&b0, &a1); \
        TT16_MINMAX(a0, a1); TT16_MINMAX(b0, b1); \
        TT16_STORE(dst + o1, a0); TT16_STORE(dst + h + o1, a1); \
        TT16_STORE(dst + o2, b0); TT16_STORE(dst + h + o2, b1); \
    } \
}
#define DEF_TT16_R_2ST4(NAME, LFN) \
TTSORT_NOINLINE static void NAME(int16_t *src, int16_t *dst, long long M) { \
    long long Q = M >> 2, q = Q * 16; \
    for (long long i = 0; i < (Q >> 1); i++) { \
        long long o1 = i * 16, o2 = (Q - 1 - i) * 16; \
        __m256i a0 = TT16_LOAD(src + 0*q + o1), b3 = TT16_LOAD(src + 3*q + o2); LFN(&a0, &b3); \
        __m256i a1 = TT16_LOAD(src + 1*q + o1), b2 = TT16_LOAD(src + 2*q + o2); LFN(&a1, &b2); \
        __m256i b0 = TT16_LOAD(src + 0*q + o2), a3 = TT16_LOAD(src + 3*q + o1); LFN(&b0, &a3); \
        __m256i b1 = TT16_LOAD(src + 1*q + o2), a2 = TT16_LOAD(src + 2*q + o1); LFN(&b1, &a2); \
        TT16_MINMAX(a0, a2); TT16_MINMAX(a1, a3); TT16_MINMAX(a0, a1); TT16_MINMAX(a2, a3); \
        TT16_STORE(dst + 0*q + o1, a0); TT16_STORE(dst + 1*q + o1, a1); TT16_STORE(dst + 2*q + o1, a2); TT16_STORE(dst + 3*q + o1, a3); \
        TT16_MINMAX(b0, b2); TT16_MINMAX(b1, b3); TT16_MINMAX(b0, b1); TT16_MINMAX(b2, b3); \
        TT16_STORE(dst + 0*q + o2, b0); TT16_STORE(dst + 1*q + o2, b1); TT16_STORE(dst + 2*q + o2, b2); TT16_STORE(dst + 3*q + o2, b3); \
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
        __m256i vk = TT16_LOAD(x + 16*k), vm = TT16_LOAD(x + 16*(M - 1 - k));
        tt16_lane_r1(&vk, &vm);
        TT16_STORE(x + 16*k, vk); TT16_STORE(x + 16*(M - 1 - k), vm);
    }
    tt16_vmerge_up(x, M);
    for (long long k = 0; k < (M >> 1); k++) {
        __m256i vk = TT16_LOAD(x + 16*k), vm = TT16_LOAD(x + 16*(M - 1 - k));
        tt16_lane_r2(&vk, &vm);
        TT16_STORE(x + 16*k, vk); TT16_STORE(x + 16*(M - 1 - k), vm);
    }
    tt16_vmerge_up(x, M);
    for (long long k = 0; k < (M >> 1); k++) {
        __m256i vk = TT16_LOAD(x + 16*k), vm = TT16_LOAD(x + 16*(M - 1 - k));
        tt16_lane_r4(&vk, &vm);
        TT16_STORE(x + 16*k, vk); TT16_STORE(x + 16*(M - 1 - k), vm);
    }
    tt16_vmerge_up(x, M);
    for (long long k = 0; k < (M >> 1); k++) {
        __m256i vk = TT16_LOAD(x + 16*k), vm = TT16_LOAD(x + 16*(M - 1 - k));
        tt16_lane_r8(&vk, &vm);
        TT16_STORE(tmp + 16*k, vk); TT16_STORE(tmp + 16*(M - 1 - k), vm);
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

#undef VPM_PFX
#undef VPM_TY
#undef VPM_VEC
#undef VPM_LOAD
#undef VPM_STORE
#undef VPM_MM
#undef VPM_REV
#undef VPM_LANES
#undef VPM_NO_REVERSE
#undef TT16_LOAD
#undef TT16_STORE
#undef TT16_MINMAX
#endif /* !TTSORT_NO_MALLOC || TTSORT_MAX_STACK_BYTES >= 4096 */
