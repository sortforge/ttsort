/* AVX2 16-lane int16 power-of-two VPM-Sort kernel.
 *
 * Shared between src/ttsort_avx2.c and SUPERCOP crypto_sort/int16/ttsortavx2.
 * Requires <immintrin.h> and "ttsort_internal.h" before inclusion.
 */
#if TTSORT_MAX_STACK_BYTES >= 4096

#define TT16_LOAD(p)     _mm256_loadu_si256((const __m256i *)(p))
#define TT16_STORE(p, v) _mm256_storeu_si256((__m256i *)(p), (v))
#define TT16_MINMAX(a, b) do { \
    __m256i tt_lo = _mm256_min_epi16((a), (b)); \
    (b) = _mm256_max_epi16((a), (b)); \
    (a) = tt_lo; \
} while (0)

#define VPM_PFX               tt16
#define VPM_TY                int16_t
#define VPM_VEC               __m256i
#define VPM_LOAD              TT16_LOAD
#define VPM_STORE             TT16_STORE
#define VPM_MM                TT16_MINMAX
#define VPM_REV(v)            (v)
#define VPM_LANES             16
#define VPM_EMIT_3X           1
#define VPM_EMIT_VS6          1
#define VPM_EMIT_VMERGE_16    1
#define VPM_NO_REVERSE        1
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
    __m256i nm = _mm256_shuffle_epi8(_mm256_permute2x128_si256(lo, hi, 0x21), rev8_b);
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

TTSORT_NOINLINE static void tt16_sort_64(int16_t *x, int down) {
    __m256i v0 = TT16_LOAD(x + 0),  v1 = TT16_LOAD(x + 16);
    __m256i v2 = TT16_LOAD(x + 32), v3 = TT16_LOAD(x + 48);
    TT16_MINMAX(v0, v1); TT16_MINMAX(v2, v3);
    TT16_MINMAX(v0, v2); TT16_MINMAX(v1, v3); TT16_MINMAX(v1, v2);
#define TT16_S64_R(LFN) do { \
    LFN(&v0, &v3); LFN(&v1, &v2); \
    TT16_MINMAX(v0, v2); TT16_MINMAX(v1, v3); \
    TT16_MINMAX(v0, v1); TT16_MINMAX(v2, v3); \
} while (0)
    TT16_S64_R(tt16_lane_r1);
    TT16_S64_R(tt16_lane_r2);
    TT16_S64_R(tt16_lane_r4);
    TT16_S64_R(tt16_lane_r8);
#undef TT16_S64_R
    __m256i t0 = _mm256_unpacklo_epi16(v0, v1), t1 = _mm256_unpackhi_epi16(v0, v1);
    __m256i t2 = _mm256_unpacklo_epi16(v2, v3), t3 = _mm256_unpackhi_epi16(v2, v3);
    __m256i u0 = _mm256_unpacklo_epi32(t0, t2), u1 = _mm256_unpackhi_epi32(t0, t2);
    __m256i u2 = _mm256_unpacklo_epi32(t1, t3), u3 = _mm256_unpackhi_epi32(t1, t3);
    __m256i o0 = _mm256_permute2x128_si256(u0, u1, 0x20);
    __m256i o1 = _mm256_permute2x128_si256(u2, u3, 0x20);
    __m256i o2 = _mm256_permute2x128_si256(u0, u1, 0x31);
    __m256i o3 = _mm256_permute2x128_si256(u2, u3, 0x31);
    if (!down) {
        TT16_STORE(x + 0, o0);  TT16_STORE(x + 16, o1);
        TT16_STORE(x + 32, o2); TT16_STORE(x + 48, o3);
    } else {
        const __m256i rev8 = _mm256_setr_epi8(
            14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1,
            14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1);
        TT16_STORE(x + 48, _mm256_shuffle_epi8(_mm256_permute2x128_si256(o0, o0, 0x01), rev8));
        TT16_STORE(x + 32, _mm256_shuffle_epi8(_mm256_permute2x128_si256(o1, o1, 0x01), rev8));
        TT16_STORE(x + 16, _mm256_shuffle_epi8(_mm256_permute2x128_si256(o2, o2, 0x01), rev8));
        TT16_STORE(x + 0,  _mm256_shuffle_epi8(_mm256_permute2x128_si256(o3, o3, 0x01), rev8));
    }
}

#define TT16_SORT128_CORE(x, v0, v1, v2, v3, v4, v5, v6, v7) do { \
    (v0) = TT16_LOAD((x) + 0);   (v1) = TT16_LOAD((x) + 16); \
    (v2) = TT16_LOAD((x) + 32);  (v3) = TT16_LOAD((x) + 48); \
    (v4) = TT16_LOAD((x) + 64);  (v5) = TT16_LOAD((x) + 80); \
    (v6) = TT16_LOAD((x) + 96);  (v7) = TT16_LOAD((x) + 112); \
    TT16_MINMAX(v0, v2); TT16_MINMAX(v1, v3); TT16_MINMAX(v4, v6); TT16_MINMAX(v5, v7); \
    TT16_MINMAX(v0, v4); TT16_MINMAX(v1, v5); TT16_MINMAX(v2, v6); TT16_MINMAX(v3, v7); \
    TT16_MINMAX(v0, v1); TT16_MINMAX(v2, v3); TT16_MINMAX(v4, v5); TT16_MINMAX(v6, v7); \
    TT16_MINMAX(v2, v4); TT16_MINMAX(v3, v5); TT16_MINMAX(v1, v4); TT16_MINMAX(v3, v6); \
    TT16_MINMAX(v1, v2); TT16_MINMAX(v3, v4); TT16_MINMAX(v5, v6); \
    tt16_lane_r1(&(v0), &(v7)); tt16_lane_r1(&(v1), &(v6)); tt16_lane_r1(&(v2), &(v5)); tt16_lane_r1(&(v3), &(v4)); \
    TT16_MINMAX(v0, v4); TT16_MINMAX(v1, v5); TT16_MINMAX(v2, v6); TT16_MINMAX(v3, v7); \
    TT16_MINMAX(v0, v2); TT16_MINMAX(v1, v3); TT16_MINMAX(v4, v6); TT16_MINMAX(v5, v7); \
    TT16_MINMAX(v0, v1); TT16_MINMAX(v2, v3); TT16_MINMAX(v4, v5); TT16_MINMAX(v6, v7); \
    tt16_lane_r2(&(v0), &(v7)); tt16_lane_r2(&(v1), &(v6)); tt16_lane_r2(&(v2), &(v5)); tt16_lane_r2(&(v3), &(v4)); \
    TT16_MINMAX(v0, v4); TT16_MINMAX(v1, v5); TT16_MINMAX(v2, v6); TT16_MINMAX(v3, v7); \
    TT16_MINMAX(v0, v2); TT16_MINMAX(v1, v3); TT16_MINMAX(v4, v6); TT16_MINMAX(v5, v7); \
    TT16_MINMAX(v0, v1); TT16_MINMAX(v2, v3); TT16_MINMAX(v4, v5); TT16_MINMAX(v6, v7); \
    tt16_lane_r4(&(v0), &(v7)); tt16_lane_r4(&(v1), &(v6)); tt16_lane_r4(&(v2), &(v5)); tt16_lane_r4(&(v3), &(v4)); \
    TT16_MINMAX(v0, v4); TT16_MINMAX(v1, v5); TT16_MINMAX(v2, v6); TT16_MINMAX(v3, v7); \
    TT16_MINMAX(v0, v2); TT16_MINMAX(v1, v3); TT16_MINMAX(v4, v6); TT16_MINMAX(v5, v7); \
    TT16_MINMAX(v0, v1); TT16_MINMAX(v2, v3); TT16_MINMAX(v4, v5); TT16_MINMAX(v6, v7); \
    tt16_lane_r8(&(v0), &(v7)); tt16_lane_r8(&(v1), &(v6)); tt16_lane_r8(&(v2), &(v5)); tt16_lane_r8(&(v3), &(v4)); \
    TT16_MINMAX(v0, v4); TT16_MINMAX(v1, v5); TT16_MINMAX(v2, v6); TT16_MINMAX(v3, v7); \
    TT16_MINMAX(v0, v2); TT16_MINMAX(v1, v3); TT16_MINMAX(v4, v6); TT16_MINMAX(v5, v7); \
    TT16_MINMAX(v0, v1); TT16_MINMAX(v2, v3); TT16_MINMAX(v4, v5); TT16_MINMAX(v6, v7); \
    __m256i s128_t0 = _mm256_unpacklo_epi16(v0, v1), s128_t1 = _mm256_unpackhi_epi16(v0, v1); \
    __m256i s128_t2 = _mm256_unpacklo_epi16(v2, v3), s128_t3 = _mm256_unpackhi_epi16(v2, v3); \
    __m256i s128_t4 = _mm256_unpacklo_epi16(v4, v5), s128_t5 = _mm256_unpackhi_epi16(v4, v5); \
    __m256i s128_t6 = _mm256_unpacklo_epi16(v6, v7), s128_t7 = _mm256_unpackhi_epi16(v6, v7); \
    __m256i s128_u0 = _mm256_unpacklo_epi32(s128_t0, s128_t2), s128_u1 = _mm256_unpackhi_epi32(s128_t0, s128_t2); \
    __m256i s128_u2 = _mm256_unpacklo_epi32(s128_t1, s128_t3), s128_u3 = _mm256_unpackhi_epi32(s128_t1, s128_t3); \
    __m256i s128_u4 = _mm256_unpacklo_epi32(s128_t4, s128_t6), s128_u5 = _mm256_unpackhi_epi32(s128_t4, s128_t6); \
    __m256i s128_u6 = _mm256_unpacklo_epi32(s128_t5, s128_t7), s128_u7 = _mm256_unpackhi_epi32(s128_t5, s128_t7); \
    (v0) = _mm256_unpacklo_epi64(s128_u0, s128_u4); (v1) = _mm256_unpackhi_epi64(s128_u0, s128_u4); \
    (v2) = _mm256_unpacklo_epi64(s128_u1, s128_u5); (v3) = _mm256_unpackhi_epi64(s128_u1, s128_u5); \
    (v4) = _mm256_unpacklo_epi64(s128_u2, s128_u6); (v5) = _mm256_unpackhi_epi64(s128_u2, s128_u6); \
    (v6) = _mm256_unpacklo_epi64(s128_u3, s128_u7); (v7) = _mm256_unpackhi_epi64(s128_u3, s128_u7); \
} while (0)

TTSORT_NOINLINE static void tt16_sort_128(int16_t *x, int down) {
    __m256i v0, v1, v2, v3, v4, v5, v6, v7;
    TT16_SORT128_CORE(x, v0, v1, v2, v3, v4, v5, v6, v7);
    if (!down) {
        TT16_STORE(x + 0,   _mm256_permute2x128_si256(v0, v1, 0x20));
        TT16_STORE(x + 16,  _mm256_permute2x128_si256(v2, v3, 0x20));
        TT16_STORE(x + 32,  _mm256_permute2x128_si256(v4, v5, 0x20));
        TT16_STORE(x + 48,  _mm256_permute2x128_si256(v6, v7, 0x20));
        TT16_STORE(x + 64,  _mm256_permute2x128_si256(v0, v1, 0x31));
        TT16_STORE(x + 80,  _mm256_permute2x128_si256(v2, v3, 0x31));
        TT16_STORE(x + 96,  _mm256_permute2x128_si256(v4, v5, 0x31));
        TT16_STORE(x + 112, _mm256_permute2x128_si256(v6, v7, 0x31));
    } else {
        const __m256i rev8 = _mm256_setr_epi8(
            14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1,
            14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1);
        TT16_STORE(x + 112, _mm256_shuffle_epi8(_mm256_permute2x128_si256(v1, v0, 0x20), rev8));
        TT16_STORE(x + 96,  _mm256_shuffle_epi8(_mm256_permute2x128_si256(v3, v2, 0x20), rev8));
        TT16_STORE(x + 80,  _mm256_shuffle_epi8(_mm256_permute2x128_si256(v5, v4, 0x20), rev8));
        TT16_STORE(x + 64,  _mm256_shuffle_epi8(_mm256_permute2x128_si256(v7, v6, 0x20), rev8));
        TT16_STORE(x + 48,  _mm256_shuffle_epi8(_mm256_permute2x128_si256(v1, v0, 0x31), rev8));
        TT16_STORE(x + 32,  _mm256_shuffle_epi8(_mm256_permute2x128_si256(v3, v2, 0x31), rev8));
        TT16_STORE(x + 16,  _mm256_shuffle_epi8(_mm256_permute2x128_si256(v5, v4, 0x31), rev8));
        TT16_STORE(x + 0,   _mm256_shuffle_epi8(_mm256_permute2x128_si256(v7, v6, 0x31), rev8));
    }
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
        __m256i r0 = TT16_LOAD(tmp + 0),   b = TT16_LOAD(tmp + 128); TT16_MINMAX(r0, b); TT16_STORE(tmp + 128, b);
        __m256i r1 = TT16_LOAD(tmp + 16);  b = TT16_LOAD(tmp + 144); TT16_MINMAX(r1, b); TT16_STORE(tmp + 144, b);
        __m256i r2 = TT16_LOAD(tmp + 32);  b = TT16_LOAD(tmp + 160); TT16_MINMAX(r2, b); TT16_STORE(tmp + 160, b);
        __m256i r3 = TT16_LOAD(tmp + 48);  b = TT16_LOAD(tmp + 176); TT16_MINMAX(r3, b); TT16_STORE(tmp + 176, b);
        __m256i r4 = TT16_LOAD(tmp + 64);  b = TT16_LOAD(tmp + 192); TT16_MINMAX(r4, b); TT16_STORE(tmp + 192, b);
        __m256i r5 = TT16_LOAD(tmp + 80);  b = TT16_LOAD(tmp + 208); TT16_MINMAX(r5, b); TT16_STORE(tmp + 208, b);
        __m256i r6 = TT16_LOAD(tmp + 96);  b = TT16_LOAD(tmp + 224); TT16_MINMAX(r6, b); TT16_STORE(tmp + 224, b);
        __m256i r7 = TT16_LOAD(tmp + 112); b = TT16_LOAD(tmp + 240); TT16_MINMAX(r7, b); TT16_STORE(tmp + 240, b);
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" ::: "memory");
#endif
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
#define TT16_ST_UP16(j, rv) do { \
    _mm_storeu_si128((__m128i *)(out + (j) * M_tot + rb),       _mm256_castsi256_si128(rv)); \
    _mm_storeu_si128((__m128i *)(out + (8 + (j)) * M_tot + rb), _mm256_extracti128_si256((rv), 1)); \
} while (0)
            TT16_ST_UP16(0, r0); TT16_ST_UP16(1, r1); TT16_ST_UP16(2, r2); TT16_ST_UP16(3, r3);
            TT16_ST_UP16(4, r4); TT16_ST_UP16(5, r5); TT16_ST_UP16(6, r6); TT16_ST_UP16(7, r7);
#undef TT16_ST_UP16
        } else {
            const __m128i rev8 = _mm_setr_epi8(14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1);
            long long dr = M_tot - 8 - rb;
#define TT16_ST_DN16(j, rv) do { \
    _mm_storeu_si128((__m128i *)(out + (15 - (j)) * M_tot + dr), _mm_shuffle_epi8(_mm256_castsi256_si128(rv), rev8)); \
    _mm_storeu_si128((__m128i *)(out + (7 - (j)) * M_tot + dr),  _mm_shuffle_epi8(_mm256_extracti128_si256((rv), 1), rev8)); \
} while (0)
            TT16_ST_DN16(0, r0); TT16_ST_DN16(1, r1); TT16_ST_DN16(2, r2); TT16_ST_DN16(3, r3);
            TT16_ST_DN16(4, r4); TT16_ST_DN16(5, r5); TT16_ST_DN16(6, r6); TT16_ST_DN16(7, r7);
#undef TT16_ST_DN16
        }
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

/* 8-register L1-staged fused 3-stage bitonic-R pass (0 YMM spills, byte-stride SIB). */
#define DEF_TT16_R_3ST8(NAME, LFN) \
TTSORT_NOINLINE static void NAME(int16_t *src, int16_t *dst, long long M) { \
    long long P = M >> 3; \
    size_t b = (size_t)P * 32u, b3 = b * 3u; \
    TTSORT_ALIGN64 int16_t tb[128]; \
    uint8_t *s1 = (uint8_t *)src, *s2 = (uint8_t *)src + (size_t)(P - 1) * 32u; \
    uint8_t *d1 = (uint8_t *)dst, *d2 = (uint8_t *)dst + (size_t)(P - 1) * 32u; \
    for (long long i = 0; i < (P >> 1); i++, s1 += 32, s2 -= 32, d1 += 32, d2 -= 32) { \
        uint8_t *s1h = s1 + 4u * b, *s2h = s2 + 4u * b; \
        __m256i a0 = TT16_LOAD(s1),          t0 = TT16_LOAD(s2h + b3);     LFN(&a0, &t0); TT16_STORE(tb + 112, t0); \
        __m256i a1 = TT16_LOAD(s1 + b),      t1 = TT16_LOAD(s2h + 2u * b); LFN(&a1, &t1); TT16_STORE(tb + 96,  t1); \
        __m256i a2 = TT16_LOAD(s1 + 2u * b), t2 = TT16_LOAD(s2h + b);      LFN(&a2, &t2); TT16_STORE(tb + 80,  t2); \
        __m256i a3 = TT16_LOAD(s1 + b3),     t3 = TT16_LOAD(s2h);          LFN(&a3, &t3); TT16_STORE(tb + 64,  t3); \
        __m256i a7 = TT16_LOAD(s1h + b3);     t0 = TT16_LOAD(s2);          LFN(&t0, &a7); TT16_STORE(tb + 0,   t0); \
        __m256i a6 = TT16_LOAD(s1h + 2u * b); t1 = TT16_LOAD(s2 + b);      LFN(&t1, &a6); TT16_STORE(tb + 16,  t1); \
        __m256i a5 = TT16_LOAD(s1h + b);      t2 = TT16_LOAD(s2 + 2u * b); LFN(&t2, &a5); TT16_STORE(tb + 32,  t2); \
        __m256i a4 = TT16_LOAD(s1h);          t3 = TT16_LOAD(s2 + b3);     LFN(&t3, &a4); TT16_STORE(tb + 48,  t3); \
        TT16_MINMAX(a0, a4); TT16_MINMAX(a1, a5); TT16_MINMAX(a2, a6); TT16_MINMAX(a3, a7); \
        TT16_MINMAX(a0, a2); TT16_MINMAX(a1, a3); TT16_MINMAX(a4, a6); TT16_MINMAX(a5, a7); \
        TT16_MINMAX(a0, a1); TT16_MINMAX(a2, a3); TT16_MINMAX(a4, a5); TT16_MINMAX(a6, a7); \
        uint8_t *d1h = d1 + 4u * b; \
        TT16_STORE(d1, a0); TT16_STORE(d1 + b, a1); TT16_STORE(d1 + 2u * b, a2); TT16_STORE(d1 + b3, a3); \
        TT16_STORE(d1h, a4); TT16_STORE(d1h + b, a5); TT16_STORE(d1h + 2u * b, a6); TT16_STORE(d1h + b3, a7); \
        a0 = TT16_LOAD(tb + 0);  a1 = TT16_LOAD(tb + 16); a2 = TT16_LOAD(tb + 32); a3 = TT16_LOAD(tb + 48); \
        a4 = TT16_LOAD(tb + 64); a5 = TT16_LOAD(tb + 80); a6 = TT16_LOAD(tb + 96); a7 = TT16_LOAD(tb + 112); \
        TT16_MINMAX(a0, a4); TT16_MINMAX(a1, a5); TT16_MINMAX(a2, a6); TT16_MINMAX(a3, a7); \
        TT16_MINMAX(a0, a2); TT16_MINMAX(a1, a3); TT16_MINMAX(a4, a6); TT16_MINMAX(a5, a7); \
        TT16_MINMAX(a0, a1); TT16_MINMAX(a2, a3); TT16_MINMAX(a4, a5); TT16_MINMAX(a6, a7); \
        uint8_t *d2h = d2 + 4u * b; \
        TT16_STORE(d2, a0); TT16_STORE(d2 + b, a1); TT16_STORE(d2 + 2u * b, a2); TT16_STORE(d2 + b3, a3); \
        TT16_STORE(d2h, a4); TT16_STORE(d2h + b, a5); TT16_STORE(d2h + 2u * b, a6); TT16_STORE(d2h + b3, a7); \
    } \
    ttsort_secure_zero(tb, sizeof tb); \
}
DEF_TT16_R_3ST8(tt16_r1_3st8, tt16_lane_r1)
DEF_TT16_R_3ST8(tt16_r2_3st8, tt16_lane_r2)
DEF_TT16_R_3ST8(tt16_r4_3st8, tt16_lane_r4)
DEF_TT16_R_3ST8(tt16_r8_3st8, tt16_lane_r8)
#undef DEF_TT16_R_3ST8

/* Fused cross-lane + 3-way cyclic bitonic split (M = 3*R, 6 regs, 0 spills). */
#define DEF_TT16_R_ST3(NAME, LFN) \
TTSORT_NOINLINE static void NAME(int16_t *src, int16_t *dst, long long R) { \
    long long r = R * 16; \
    for (long long i = 0; i < (R >> 1); i++) { \
        long long o1 = i * 16, o2 = (R - 1 - i) * 16; \
        __m256i a0 = TT16_LOAD(src + 0*r + o1), b2 = TT16_LOAD(src + 2*r + o2); LFN(&a0, &b2); \
        __m256i a1 = TT16_LOAD(src + 1*r + o1), b1 = TT16_LOAD(src + 1*r + o2); LFN(&a1, &b1); \
        __m256i b0 = TT16_LOAD(src + 0*r + o2), a2 = TT16_LOAD(src + 2*r + o1); LFN(&b0, &a2); \
        TT16_MINMAX(a0, a2); TT16_MINMAX(a0, a1); TT16_MINMAX(a1, a2); \
        TT16_STORE(dst + 0*r + o1, a0); TT16_STORE(dst + 1*r + o1, a1); TT16_STORE(dst + 2*r + o1, a2); \
        TT16_MINMAX(b0, b2); TT16_MINMAX(b0, b1); TT16_MINMAX(b1, b2); \
        TT16_STORE(dst + 0*r + o2, b0); TT16_STORE(dst + 1*r + o2, b1); TT16_STORE(dst + 2*r + o2, b2); \
    } \
}

/* Fused cross-lane + 6-way cyclic bitonic split (M = 6*R, 12 regs, byte-stride SIB). */
#define DEF_TT16_R_ST6(NAME, LFN) \
TTSORT_NOINLINE static void NAME(int16_t *src, int16_t *dst, long long R) { \
    size_t b = (size_t)R * 32u, b2 = b * 2u, b3 = b * 3u; \
    uint8_t *s1 = (uint8_t *)src, *s2 = (uint8_t *)src + (size_t)(R - 1) * 32u; \
    uint8_t *d1 = (uint8_t *)dst, *d2 = (uint8_t *)dst + (size_t)(R - 1) * 32u; \
    for (long long i = 0; i < (R >> 1); i++, s1 += 32, s2 -= 32, d1 += 32, d2 -= 32) { \
        uint8_t *s1h = s1 + b3, *s2h = s2 + b3; \
        __m256i a0 = TT16_LOAD(s1),       b5 = TT16_LOAD(s2h + b2); LFN(&a0, &b5); \
        __m256i b2v = TT16_LOAD(s2 + b2), a3 = TT16_LOAD(s1h);      LFN(&b2v, &a3); \
        TT16_MINMAX(a0, a3); TT16_MINMAX(b2v, b5); \
        __m256i a1 = TT16_LOAD(s1 + b),   b4 = TT16_LOAD(s2h + b);  LFN(&a1, &b4); \
        __m256i b1 = TT16_LOAD(s2 + b),   a4 = TT16_LOAD(s1h + b);  LFN(&b1, &a4); \
        TT16_MINMAX(a1, a4); TT16_MINMAX(b1, b4); \
        __m256i a2 = TT16_LOAD(s1 + b2),  b3v = TT16_LOAD(s2h);     LFN(&a2, &b3v); \
        __m256i b0 = TT16_LOAD(s2),       a5 = TT16_LOAD(s1h + b2); LFN(&b0, &a5); \
        TT16_MINMAX(a2, a5); TT16_MINMAX(b0, b3v); \
        uint8_t *d1h = d1 + b3; \
        TT16_MINMAX(a0, a2); TT16_MINMAX(a0, a1); TT16_MINMAX(a1, a2); \
        TT16_STORE(d1, a0); TT16_STORE(d1 + b, a1); TT16_STORE(d1 + b2, a2); \
        TT16_MINMAX(a3, a5); TT16_MINMAX(a3, a4); TT16_MINMAX(a4, a5); \
        TT16_STORE(d1h, a3); TT16_STORE(d1h + b, a4); TT16_STORE(d1h + b2, a5); \
        uint8_t *d2h = d2 + b3; \
        TT16_MINMAX(b0, b2v); TT16_MINMAX(b0, b1); TT16_MINMAX(b1, b2v); \
        TT16_STORE(d2, b0); TT16_STORE(d2 + b, b1); TT16_STORE(d2 + b2, b2v); \
        TT16_MINMAX(b3v, b5); TT16_MINMAX(b3v, b4); TT16_MINMAX(b4, b5); \
        TT16_STORE(d2h, b3v); TT16_STORE(d2h + b, b4); TT16_STORE(d2h + b2, b5); \
    } \
}

DEF_TT16_R_ST3(tt16_r1_st3, tt16_lane_r1)
DEF_TT16_R_ST3(tt16_r2_st3, tt16_lane_r2)
DEF_TT16_R_ST3(tt16_r4_st3, tt16_lane_r4)
DEF_TT16_R_ST3(tt16_r8_st3, tt16_lane_r8)
DEF_TT16_R_ST6(tt16_r1_st6, tt16_lane_r1)
DEF_TT16_R_ST6(tt16_r2_st6, tt16_lane_r2)
DEF_TT16_R_ST6(tt16_r4_st6, tt16_lane_r4)
DEF_TT16_R_ST6(tt16_r8_st6, tt16_lane_r8)
#undef DEF_TT16_R_ST3
#undef DEF_TT16_R_ST6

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
    if (M >= 512) {
        long long P = M >> 3, p = P * 16;
        tt16_r1_3st8(x, x, M); for (int i = 0; i < 8; i++) tt16_vmerge_up(x + i * p, P);
        tt16_r2_3st8(x, x, M); for (int i = 0; i < 8; i++) tt16_vmerge_up(x + i * p, P);
        tt16_r4_3st8(x, x, M); for (int i = 0; i < 8; i++) tt16_vmerge_up(x + i * p, P);
        tt16_r8_3st8(x, tmp, M);
        for (int i = 0; i < 8; i++) tt16_vmerge_transpose(tmp + i * p, x, P, M, i * P, down);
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

TTSORT_NOINLINE static void tt16_vpm_finish_buf_3x(int16_t *x, int16_t *tmp, long long M, int down) {
    tt16_vpm_vsort(x, M);
    int ctz = ttsort_ctz64((uint64_t)M);
    int mod3 = ctz - 3 * ((ctz * 43) >> 7);
    if ((mod3 == 1 && ctz >= 4) || M == 96) {
        long long R = 1LL << (ctz - 1), r = R * 16;
        tt16_r1_st6(x, x, R); for (int i = 0; i < 6; i++) tt16_vmerge_up(x + i * r, R);
        tt16_r2_st6(x, x, R); for (int i = 0; i < 6; i++) tt16_vmerge_up(x + i * r, R);
        tt16_r4_st6(x, x, R); for (int i = 0; i < 6; i++) tt16_vmerge_up(x + i * r, R);
        tt16_r8_st6(x, tmp, R);
        for (int i = 0; i < 6; i++) tt16_vmerge_transpose(tmp + i * r, x, R, M, i * R, down);
        return;
    }
    long long R = 1LL << ctz, r = R * 16;
    tt16_r1_st3(x, x, R); for (int i = 0; i < 3; i++) tt16_vmerge_up(x + i * r, R);
    tt16_r2_st3(x, x, R); for (int i = 0; i < 3; i++) tt16_vmerge_up(x + i * r, R);
    tt16_r4_st3(x, x, R); for (int i = 0; i < 3; i++) tt16_vmerge_up(x + i * r, R);
    tt16_r8_st3(x, tmp, R);
    for (int i = 0; i < 3; i++) tt16_vmerge_transpose(tmp + i * r, x, R, M, i * R, down);
}

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void tt16_vpm_leaf_small_3x(int16_t *x, long long n, int down) {
    TTSORT_ALIGN64 int16_t tmp[1536];
    tt16_vpm_finish_buf_3x(x, tmp, n >> 4, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void tt16_vpm_leaf_l1_3x(int16_t *x, long long n, int down) {
    TTSORT_ALIGN64 int16_t tmp[12288];
    tt16_vpm_finish_buf_3x(x, tmp, n >> 4, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#define TT16_V_FINISH_PAIR(a, b, down) do { \
    const __m256i fp_shuf = _mm256_setr_epi8( \
        0,1,8,9,4,5,12,13, 2,3,10,11,6,7,14,15, \
        0,1,8,9,4,5,12,13, 2,3,10,11,6,7,14,15); \
    __m256i fp_lo = _mm256_permute2x128_si256((a), (b), 0x20); \
    __m256i fp_hi = _mm256_permute2x128_si256((a), (b), 0x31); \
    if (!(down)) { TT16_MINMAX(fp_lo, fp_hi); } else { TT16_MINMAX(fp_hi, fp_lo); } \
    __m256i fp_u0 = _mm256_unpacklo_epi64(fp_lo, fp_hi); \
    __m256i fp_u1 = _mm256_unpackhi_epi64(fp_lo, fp_hi); \
    if (!(down)) { TT16_MINMAX(fp_u0, fp_u1); } else { TT16_MINMAX(fp_u1, fp_u0); } \
    __m256i fp_t0 = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(fp_u0), _mm256_castsi256_ps(fp_u1), 0x88)); \
    __m256i fp_t1 = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(fp_u0), _mm256_castsi256_ps(fp_u1), 0xDD)); \
    if (!(down)) { TT16_MINMAX(fp_t0, fp_t1); } else { TT16_MINMAX(fp_t1, fp_t0); } \
    __m256i fp_s0 = _mm256_shuffle_epi8(fp_t0, fp_shuf); \
    __m256i fp_s1 = _mm256_shuffle_epi8(fp_t1, fp_shuf); \
    __m256i fp_e = _mm256_unpacklo_epi64(fp_s0, fp_s1); \
    __m256i fp_o = _mm256_unpackhi_epi64(fp_s0, fp_s1); \
    if (!(down)) { TT16_MINMAX(fp_e, fp_o); } else { TT16_MINMAX(fp_o, fp_e); } \
    __m256i fp_w0 = _mm256_unpacklo_epi16(fp_e, fp_o); \
    __m256i fp_w1 = _mm256_unpackhi_epi16(fp_e, fp_o); \
    __m256i fp_z0 = _mm256_unpacklo_epi32(fp_w0, fp_w1); \
    __m256i fp_z1 = _mm256_unpackhi_epi32(fp_w0, fp_w1); \
    (a) = _mm256_permute2x128_si256(fp_z0, fp_z1, 0x20); \
    (b) = _mm256_permute2x128_si256(fp_z0, fp_z1, 0x31); \
} while (0)

TTSORT_NOINLINE static void tt16_V_32(int16_t *x, int down) {
    __m256i v0 = TT16_LOAD(x + 0), v1 = TT16_LOAD(x + 16);
    if (!down) { TT16_MINMAX(v0, v1); TT16_V_FINISH_PAIR(v0, v1, 0); }
    else       { TT16_MINMAX(v1, v0); TT16_V_FINISH_PAIR(v0, v1, 1); }
    TT16_STORE(x + 0, v0); TT16_STORE(x + 16, v1);
}

TTSORT_NOINLINE static void tt16_V_64(int16_t *x, int down) {
    __m256i v0 = TT16_LOAD(x + 0),  v1 = TT16_LOAD(x + 16);
    __m256i v2 = TT16_LOAD(x + 32), v3 = TT16_LOAD(x + 48);
    if (!down) {
        TT16_MINMAX(v0, v2); TT16_MINMAX(v1, v3);
        TT16_MINMAX(v0, v1); TT16_MINMAX(v2, v3);
        TT16_V_FINISH_PAIR(v0, v1, 0); TT16_V_FINISH_PAIR(v2, v3, 0);
    } else {
        TT16_MINMAX(v2, v0); TT16_MINMAX(v3, v1);
        TT16_MINMAX(v1, v0); TT16_MINMAX(v3, v2);
        TT16_V_FINISH_PAIR(v0, v1, 1); TT16_V_FINISH_PAIR(v2, v3, 1);
    }
    TT16_STORE(x + 0, v0);  TT16_STORE(x + 16, v1);
    TT16_STORE(x + 32, v2); TT16_STORE(x + 48, v3);
}

TTSORT_NOINLINE static void tt16_V_128(int16_t *x, int down) {
    __m256i v0 = TT16_LOAD(x + 0),  v1 = TT16_LOAD(x + 16);
    __m256i v2 = TT16_LOAD(x + 32), v3 = TT16_LOAD(x + 48);
    __m256i v4 = TT16_LOAD(x + 64), v5 = TT16_LOAD(x + 80);
    __m256i v6 = TT16_LOAD(x + 96), v7 = TT16_LOAD(x + 112);
    if (!down) {
        TT16_MINMAX(v0, v4); TT16_MINMAX(v1, v5); TT16_MINMAX(v2, v6); TT16_MINMAX(v3, v7);
        TT16_MINMAX(v0, v2); TT16_MINMAX(v1, v3); TT16_MINMAX(v4, v6); TT16_MINMAX(v5, v7);
        TT16_MINMAX(v0, v1); TT16_MINMAX(v2, v3); TT16_MINMAX(v4, v5); TT16_MINMAX(v6, v7);
        TT16_V_FINISH_PAIR(v0, v1, 0); TT16_V_FINISH_PAIR(v2, v3, 0);
        TT16_V_FINISH_PAIR(v4, v5, 0); TT16_V_FINISH_PAIR(v6, v7, 0);
    } else {
        TT16_MINMAX(v4, v0); TT16_MINMAX(v5, v1); TT16_MINMAX(v6, v2); TT16_MINMAX(v7, v3);
        TT16_MINMAX(v2, v0); TT16_MINMAX(v3, v1); TT16_MINMAX(v6, v4); TT16_MINMAX(v7, v5);
        TT16_MINMAX(v1, v0); TT16_MINMAX(v3, v2); TT16_MINMAX(v5, v4); TT16_MINMAX(v7, v6);
        TT16_V_FINISH_PAIR(v0, v1, 1); TT16_V_FINISH_PAIR(v2, v3, 1);
        TT16_V_FINISH_PAIR(v4, v5, 1); TT16_V_FINISH_PAIR(v6, v7, 1);
    }
    TT16_STORE(x + 0, v0);  TT16_STORE(x + 16, v1);
    TT16_STORE(x + 32, v2); TT16_STORE(x + 48, v3);
    TT16_STORE(x + 64, v4); TT16_STORE(x + 80, v5);
    TT16_STORE(x + 96, v6); TT16_STORE(x + 112, v7);
}

TTSORT_NOINLINE static void tt16_2stage_4(int16_t *x, long long p, int down) {
    if (!down) {
        for (long long i = 0; i < p; i += 16) {
            __m256i a0 = TT16_LOAD(x + i),         a1 = TT16_LOAD(x + p + i);
            __m256i a2 = TT16_LOAD(x + 2 * p + i), a3 = TT16_LOAD(x + 3 * p + i);
            TT16_MINMAX(a0, a2); TT16_MINMAX(a1, a3);
            TT16_MINMAX(a0, a1); TT16_MINMAX(a2, a3);
            TT16_STORE(x + i, a0);         TT16_STORE(x + p + i, a1);
            TT16_STORE(x + 2 * p + i, a2); TT16_STORE(x + 3 * p + i, a3);
        }
    } else {
        for (long long i = 0; i < p; i += 16) {
            __m256i a0 = TT16_LOAD(x + i),         a1 = TT16_LOAD(x + p + i);
            __m256i a2 = TT16_LOAD(x + 2 * p + i), a3 = TT16_LOAD(x + 3 * p + i);
            TT16_MINMAX(a2, a0); TT16_MINMAX(a3, a1);
            TT16_MINMAX(a1, a0); TT16_MINMAX(a3, a2);
            TT16_STORE(x + i, a0);         TT16_STORE(x + p + i, a1);
            TT16_STORE(x + 2 * p + i, a2); TT16_STORE(x + 3 * p + i, a3);
        }
    }
}

TTSORT_NOINLINE static void tt16_3stage_8(int16_t *x, long long p, int down) {
    if (!down) {
        for (long long i = 0; i < p; i += 16) {
            __m256i x0 = TT16_LOAD(x + i),         x1 = TT16_LOAD(x + p + i);
            __m256i x2 = TT16_LOAD(x + 2 * p + i), x3 = TT16_LOAD(x + 3 * p + i);
            __m256i x4 = TT16_LOAD(x + 4 * p + i), x5 = TT16_LOAD(x + 5 * p + i);
            __m256i x6 = TT16_LOAD(x + 6 * p + i), x7 = TT16_LOAD(x + 7 * p + i);
            TT16_MINMAX(x0, x4); TT16_MINMAX(x1, x5); TT16_MINMAX(x2, x6); TT16_MINMAX(x3, x7);
            TT16_MINMAX(x0, x2); TT16_MINMAX(x1, x3); TT16_MINMAX(x4, x6); TT16_MINMAX(x5, x7);
            TT16_MINMAX(x0, x1); TT16_MINMAX(x2, x3); TT16_MINMAX(x4, x5); TT16_MINMAX(x6, x7);
            TT16_STORE(x + i, x0);         TT16_STORE(x + p + i, x1);
            TT16_STORE(x + 2 * p + i, x2); TT16_STORE(x + 3 * p + i, x3);
            TT16_STORE(x + 4 * p + i, x4); TT16_STORE(x + 5 * p + i, x5);
            TT16_STORE(x + 6 * p + i, x6); TT16_STORE(x + 7 * p + i, x7);
        }
    } else {
        for (long long i = 0; i < p; i += 16) {
            __m256i x0 = TT16_LOAD(x + i),         x1 = TT16_LOAD(x + p + i);
            __m256i x2 = TT16_LOAD(x + 2 * p + i), x3 = TT16_LOAD(x + 3 * p + i);
            __m256i x4 = TT16_LOAD(x + 4 * p + i), x5 = TT16_LOAD(x + 5 * p + i);
            __m256i x6 = TT16_LOAD(x + 6 * p + i), x7 = TT16_LOAD(x + 7 * p + i);
            TT16_MINMAX(x4, x0); TT16_MINMAX(x5, x1); TT16_MINMAX(x6, x2); TT16_MINMAX(x7, x3);
            TT16_MINMAX(x2, x0); TT16_MINMAX(x3, x1); TT16_MINMAX(x6, x4); TT16_MINMAX(x7, x5);
            TT16_MINMAX(x1, x0); TT16_MINMAX(x3, x2); TT16_MINMAX(x5, x4); TT16_MINMAX(x7, x6);
            TT16_STORE(x + i, x0);         TT16_STORE(x + p + i, x1);
            TT16_STORE(x + 2 * p + i, x2); TT16_STORE(x + 3 * p + i, x3);
            TT16_STORE(x + 4 * p + i, x4); TT16_STORE(x + 5 * p + i, x5);
            TT16_STORE(x + 6 * p + i, x6); TT16_STORE(x + 7 * p + i, x7);
        }
    }
}

TTSORT_NOINLINE static int tt16_V_pow2_hook(int16_t *x, long long n, int down) {
    if (n < 32) return 0;
    if (n == 32)  { tt16_V_32(x, down); return 1; }
    if (n == 64)  { tt16_V_64(x, down); return 1; }
    if (n == 128) { tt16_V_128(x, down); return 1; }
    if (n == 256) { tt16_2stage_4(x, 64, down); for (int i = 0; i < 4; i++) tt16_V_64(x + 64 * i, down); return 1; }
    if (n == 512) { tt16_2stage_4(x, 128, down); for (int i = 0; i < 4; i++) tt16_V_128(x + 128 * i, down); return 1; }
    if (n >= 32768) {
        long long p = n >> 2;
        tt16_2stage_4(x, p, down);
        for (int i = 0; i < 4; i++) (void)tt16_V_pow2_hook(x + p * i, p, down);
        return 1;
    }
    long long p = n >> 3;
    tt16_3stage_8(x, p, down);
    for (int i = 0; i < 8; i++) (void)tt16_V_pow2_hook(x + p * i, p, down);
    return 1;
}

static int tt16_vpm_sort_3pow2(int16_t *x, long long n, int down) {
    if (n < 384) return 0;
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n <= 1536) { tt16_vpm_leaf_small_3x(x, n, down); return 1; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 12288) { tt16_vpm_leaf_l1_3x(x, n, down); return 1; }
#endif
    (void)x; (void)down;
    return 0;
}

static inline void tt16_pad_in(int16_t *buf, const int16_t *x, long long n, long long cap) {
    __m256i inf = _mm256_set1_epi16(INT16_MAX);
    long long k = n & ~15LL;
    for (long long i = 0; i < k; i += 16) TT16_STORE(buf + i, TT16_LOAD(x + i));
    for (long long i = k; i < cap; i += 16) TT16_STORE(buf + i, inf);
    TTSORT_NOVEC
    for (long long i = k; i < n; i++) buf[i] = x[i];
}

static inline void tt16_pad_out(int16_t *x, const int16_t *buf, long long n) {
    for (long long i = 0; i + 16 < n; i += 16) TT16_STORE(x + i, TT16_LOAD(buf + i));
    TT16_STORE(x + n - 16, TT16_LOAD(buf + n - 16));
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
static int tt16_vpm_sort_pow2(int16_t *x, long long n, int down) {
    if (n < 64) return 0;
    if (n == 64)  { tt16_sort_64(x, down); return 1; }
    if (n == 128) { tt16_sort_128(x, down); return 1; }
    if (n <= 2048) { tt16_vpm_leaf_small(x, n, down); return 1; }
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 16384) { tt16_vpm_leaf_l1(x, n, down); return 1; }
#endif
    long long h = n >> 1;
    (void)tt16_vpm_sort_pow2(x, h, !down);
    (void)tt16_vpm_sort_pow2(x + h, h, down);
    (void)tt16_V_pow2_hook(x, n, down);
    return 1;
}

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void tt16_vpm_pad_small(int16_t *x, long long n, long long cap, int is3) {
    TTSORT_ALIGN64 int16_t buf[1536];
    tt16_pad_in(buf, x, n, cap);
    if (is3) tt16_vpm_leaf_small_3x(buf, cap, 0);
    else     (void)tt16_vpm_sort_pow2(buf, cap, 0);
    tt16_pad_out(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void tt16_vpm_pad_l1(int16_t *x, long long n, long long cap, int is3) {
    TTSORT_ALIGN64 int16_t buf[6144];
    tt16_pad_in(buf, x, n, cap);
    if (is3) tt16_vpm_leaf_l1_3x(buf, cap, 0);
    else     tt16_vpm_leaf_l1(buf, cap, 0);
    tt16_pad_out(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif

static int tt16_vpm_sort_pad(int16_t *x, long long n) {
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n >= 193 && n < 256)  { tt16_vpm_pad_small(x, n, 256, 0); return 1; }
    if (n >= 321 && n < 384)  { tt16_vpm_pad_small(x, n, 384, 1); return 1; }
    if (n >= 449 && n < 512)  { tt16_vpm_pad_small(x, n, 512, 0); return 1; }
    if (n >= 641 && n < 768)  { tt16_vpm_pad_small(x, n, 768, 1); return 1; }
    if (n >= 897 && n < 1024) { tt16_vpm_pad_small(x, n, 1024, 0); return 1; }
    if (n >= 1345 && n < 1536){ tt16_vpm_pad_small(x, n, 1536, 1); return 1; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n >= 1793 && n < 2048){ tt16_vpm_pad_l1(x, n, 2048, 0); return 1; }
    if (n >= 2689 && n < 3072){ tt16_vpm_pad_l1(x, n, 3072, 1); return 1; }
    if (n >= 3585 && n < 4096){ tt16_vpm_pad_l1(x, n, 4096, 0); return 1; }
    if (n >= 5377 && n < 6144){ tt16_vpm_pad_l1(x, n, 6144, 1); return 1; }
#endif
    (void)x; (void)n;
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
#undef TT16_SORT128_CORE
#undef TT16_V_FINISH_PAIR
#undef TT16_LOAD
#undef TT16_STORE
#undef TT16_MINMAX
#endif /* TTSORT_MAX_STACK_BYTES >= 4096 */
