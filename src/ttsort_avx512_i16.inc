/* AVX-512BW 32-lane int16 power-of-two VPM-Sort kernel.
 *
 * Shared between src/ttsort_avx512.c and SUPERCOP crypto_sort/int16/ttsortavx512.
 * Requires AVX-512F + AVX-512BW, <immintrin.h>, and "ttsort_internal.h".
 */
#if !defined(TTSORT_NO_MALLOC) || TTSORT_MAX_STACK_BYTES >= 4096

#define TT512_16_LOAD(p)     _mm512_loadu_si512((const void *)(p))
#define TT512_16_STORE(p, v) _mm512_storeu_si512((void *)(p), (v))
#define TT512_16_MINMAX(a, b) do { \
    __m512i tt_lo = _mm512_min_epi16((a), (b)); \
    (b) = _mm512_max_epi16((a), (b)); \
    (a) = tt_lo; \
} while (0)

#define VPM_PFX               tt512_16
#define VPM_TY                int16_t
#define VPM_VEC               __m512i
#define VPM_LOAD              TT512_16_LOAD
#define VPM_STORE             TT512_16_STORE
#define VPM_MM                TT512_16_MINMAX
#define VPM_REV(v)            (v)
#define VPM_LANES             32
#define VPM_REGS_32           1
#define VPM_ENABLE_BLOCKED_F4 1
#define VPM_NO_REVERSE        1
#include "ttsort_vpm.inc"

static inline __m512i tt512_16_rev4(__m512i v) {
    return _mm512_shufflelo_epi16(_mm512_shufflehi_epi16(v, 0x1B), 0x1B);
}
static inline void tt512_16_lane_r1(__m512i *vk, __m512i *vm) {
    __m512i a = *vk, vp = _mm512_rol_epi32(*vm, 16);
    __m512i lo = _mm512_min_epi16(a, vp), hi = _mm512_max_epi16(a, vp);
    *vk = _mm512_mask_mov_epi16(lo, 0xAAAAAAAAu, hi);
    *vm = _mm512_rol_epi32(_mm512_mask_mov_epi16(hi, 0xAAAAAAAAu, lo), 16);
}
static inline void tt512_16_lane_r2(__m512i *vk, __m512i *vm) {
    __m512i a = *vk, vp = tt512_16_rev4(*vm);
    __m512i lo = _mm512_min_epi16(a, vp), hi = _mm512_max_epi16(a, vp);
    __m512i nk = _mm512_mask_mov_epi16(lo, 0xCCCCCCCCu, hi);
    __m512i nm = tt512_16_rev4(_mm512_mask_mov_epi16(hi, 0xCCCCCCCCu, lo));
    __m512i pk = _mm512_rol_epi32(nk, 16), pm = _mm512_rol_epi32(nm, 16);
    *vk = _mm512_mask_max_epi16(_mm512_min_epi16(nk, pk), 0xAAAAAAAAu, nk, pk);
    *vm = _mm512_mask_max_epi16(_mm512_min_epi16(nm, pm), 0xAAAAAAAAu, nm, pm);
}
static inline void tt512_16_lane_r4(__m512i *vk, __m512i *vm) {
    const __m512i rev8_b = _mm512_broadcast_i32x4(_mm_setr_epi8(14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1));
    __m512i a = *vk, vp = _mm512_shuffle_epi8(*vm, rev8_b);
    __m512i lo = _mm512_min_epi16(a, vp), hi = _mm512_max_epi16(a, vp);
    __m512i nk = _mm512_mask_mov_epi16(lo, 0xF0F0F0F0u, hi);
    __m512i nm = _mm512_shuffle_epi8(_mm512_mask_mov_epi16(hi, 0xF0F0F0F0u, lo), rev8_b);
    __m512i pk = _mm512_shuffle_epi32(nk, (_MM_PERM_ENUM)0xB1);
    __m512i pm = _mm512_shuffle_epi32(nm, (_MM_PERM_ENUM)0xB1);
    nk = _mm512_mask_max_epi16(_mm512_min_epi16(nk, pk), 0xCCCCCCCCu, nk, pk);
    nm = _mm512_mask_max_epi16(_mm512_min_epi16(nm, pm), 0xCCCCCCCCu, nm, pm);
    pk = _mm512_rol_epi32(nk, 16); pm = _mm512_rol_epi32(nm, 16);
    *vk = _mm512_mask_max_epi16(_mm512_min_epi16(nk, pk), 0xAAAAAAAAu, nk, pk);
    *vm = _mm512_mask_max_epi16(_mm512_min_epi16(nm, pm), 0xAAAAAAAAu, nm, pm);
}
static inline void tt512_16_lane_r8(__m512i *vk, __m512i *vm) {
    const __m512i p8 = _mm512_setr_epi32(
        0x000e000f, 0x000c000d, 0x000a000b, 0x00080009,
        0x00060007, 0x00040005, 0x00020003, 0x00000001,
        0x001e001f, 0x001c001d, 0x001a001b, 0x00180019,
        0x00160017, 0x00140015, 0x00120013, 0x00100011);
    __m512i a = *vk, vp = _mm512_permutexvar_epi16(p8, *vm);
    __m512i lo = _mm512_min_epi16(a, vp), hi = _mm512_max_epi16(a, vp);
    __m512i nk = _mm512_mask_mov_epi16(lo, 0xFF00FF00u, hi);
    __m512i nm = _mm512_permutexvar_epi16(p8, _mm512_mask_mov_epi16(hi, 0xFF00FF00u, lo));
    __m512i pk = _mm512_shuffle_epi32(nk, (_MM_PERM_ENUM)0x4E);
    __m512i pm = _mm512_shuffle_epi32(nm, (_MM_PERM_ENUM)0x4E);
    nk = _mm512_mask_max_epi16(_mm512_min_epi16(nk, pk), 0xF0F0F0F0u, nk, pk);
    nm = _mm512_mask_max_epi16(_mm512_min_epi16(nm, pm), 0xF0F0F0F0u, nm, pm);
    pk = _mm512_shuffle_epi32(nk, (_MM_PERM_ENUM)0xB1);
    pm = _mm512_shuffle_epi32(nm, (_MM_PERM_ENUM)0xB1);
    nk = _mm512_mask_max_epi16(_mm512_min_epi16(nk, pk), 0xCCCCCCCCu, nk, pk);
    nm = _mm512_mask_max_epi16(_mm512_min_epi16(nm, pm), 0xCCCCCCCCu, nm, pm);
    pk = _mm512_rol_epi32(nk, 16); pm = _mm512_rol_epi32(nm, 16);
    *vk = _mm512_mask_max_epi16(_mm512_min_epi16(nk, pk), 0xAAAAAAAAu, nk, pk);
    *vm = _mm512_mask_max_epi16(_mm512_min_epi16(nm, pm), 0xAAAAAAAAu, nm, pm);
}
static inline void tt512_16_lane_r16(__m512i *vk, __m512i *vm) {
    const __m512i p16 = _mm512_setr_epi32(
        0x001e001f, 0x001c001d, 0x001a001b, 0x00180019,
        0x00160017, 0x00140015, 0x00120013, 0x00100011,
        0x000e000f, 0x000c000d, 0x000a000b, 0x00080009,
        0x00060007, 0x00040005, 0x00020003, 0x00000001);
    __m512i a = *vk, vp = _mm512_permutexvar_epi16(p16, *vm);
    __m512i lo = _mm512_min_epi16(a, vp), hi = _mm512_max_epi16(a, vp);
    __m512i nk = _mm512_mask_mov_epi16(lo, 0xFFFF0000u, hi);
    __m512i nm = _mm512_permutexvar_epi16(p16, _mm512_mask_mov_epi16(hi, 0xFFFF0000u, lo));
    __m512i pk = _mm512_shuffle_i64x2(nk, nk, 0xB1);
    __m512i pm = _mm512_shuffle_i64x2(nm, nm, 0xB1);
    nk = _mm512_mask_max_epi16(_mm512_min_epi16(nk, pk), 0xFF00FF00u, nk, pk);
    nm = _mm512_mask_max_epi16(_mm512_min_epi16(nm, pm), 0xFF00FF00u, nm, pm);
    pk = _mm512_shuffle_epi32(nk, (_MM_PERM_ENUM)0x4E);
    pm = _mm512_shuffle_epi32(nm, (_MM_PERM_ENUM)0x4E);
    nk = _mm512_mask_max_epi16(_mm512_min_epi16(nk, pk), 0xF0F0F0F0u, nk, pk);
    nm = _mm512_mask_max_epi16(_mm512_min_epi16(nm, pm), 0xF0F0F0F0u, nm, pm);
    pk = _mm512_shuffle_epi32(nk, (_MM_PERM_ENUM)0xB1);
    pm = _mm512_shuffle_epi32(nm, (_MM_PERM_ENUM)0xB1);
    nk = _mm512_mask_max_epi16(_mm512_min_epi16(nk, pk), 0xCCCCCCCCu, nk, pk);
    nm = _mm512_mask_max_epi16(_mm512_min_epi16(nm, pm), 0xCCCCCCCCu, nm, pm);
    pk = _mm512_rol_epi32(nk, 16); pm = _mm512_rol_epi32(nm, 16);
    *vk = _mm512_mask_max_epi16(_mm512_min_epi16(nk, pk), 0xAAAAAAAAu, nk, pk);
    *vm = _mm512_mask_max_epi16(_mm512_min_epi16(nm, pm), 0xAAAAAAAAu, nm, pm);
}

TTSORT_NOINLINE static void tt512_16_vmerge8_transpose_out(const int16_t *src, int16_t *out,
                                                           long long M_tot, long long rb, int down) {
    __m512i r0 = TT512_16_LOAD(src + 0),   r1 = TT512_16_LOAD(src + 32),  r2 = TT512_16_LOAD(src + 64),  r3 = TT512_16_LOAD(src + 96);
    __m512i r4 = TT512_16_LOAD(src + 128), r5 = TT512_16_LOAD(src + 160), r6 = TT512_16_LOAD(src + 192), r7 = TT512_16_LOAD(src + 224);
    TT512_16_MINMAX(r0, r4); TT512_16_MINMAX(r1, r5); TT512_16_MINMAX(r2, r6); TT512_16_MINMAX(r3, r7);
    TT512_16_MINMAX(r0, r2); TT512_16_MINMAX(r1, r3); TT512_16_MINMAX(r4, r6); TT512_16_MINMAX(r5, r7);
    TT512_16_MINMAX(r0, r1); TT512_16_MINMAX(r2, r3); TT512_16_MINMAX(r4, r5); TT512_16_MINMAX(r6, r7);
    __m512i t0 = _mm512_unpacklo_epi16(r0, r1), t1 = _mm512_unpackhi_epi16(r0, r1);
    __m512i t2 = _mm512_unpacklo_epi16(r2, r3), t3 = _mm512_unpackhi_epi16(r2, r3);
    __m512i t4 = _mm512_unpacklo_epi16(r4, r5), t5 = _mm512_unpackhi_epi16(r4, r5);
    __m512i t6 = _mm512_unpacklo_epi16(r6, r7), t7 = _mm512_unpackhi_epi16(r6, r7);
    __m512i u0 = _mm512_unpacklo_epi32(t0, t2), u1 = _mm512_unpackhi_epi32(t0, t2);
    __m512i u2 = _mm512_unpacklo_epi32(t1, t3), u3 = _mm512_unpackhi_epi32(t1, t3);
    __m512i u4 = _mm512_unpacklo_epi32(t4, t6), u5 = _mm512_unpackhi_epi32(t4, t6);
    __m512i u6 = _mm512_unpacklo_epi32(t5, t7), u7 = _mm512_unpackhi_epi32(t5, t7);
    r0 = _mm512_unpacklo_epi64(u0, u4); r1 = _mm512_unpackhi_epi64(u0, u4);
    r2 = _mm512_unpacklo_epi64(u1, u5); r3 = _mm512_unpackhi_epi64(u1, u5);
    r4 = _mm512_unpacklo_epi64(u2, u6); r5 = _mm512_unpackhi_epi64(u2, u6);
    r6 = _mm512_unpacklo_epi64(u3, u7); r7 = _mm512_unpackhi_epi64(u3, u7);
    if (!down) {
#define TT512_16_ST_UP(j, rv) do { \
    _mm_storeu_si128((__m128i *)(out + (0 + (j)) * M_tot + rb),  _mm512_castsi512_si128(rv)); \
    _mm_storeu_si128((__m128i *)(out + (8 + (j)) * M_tot + rb),  _mm512_extracti32x4_epi32((rv), 1)); \
    _mm_storeu_si128((__m128i *)(out + (16 + (j)) * M_tot + rb), _mm512_extracti32x4_epi32((rv), 2)); \
    _mm_storeu_si128((__m128i *)(out + (24 + (j)) * M_tot + rb), _mm512_extracti32x4_epi32((rv), 3)); \
} while (0)
        TT512_16_ST_UP(0, r0); TT512_16_ST_UP(1, r1); TT512_16_ST_UP(2, r2); TT512_16_ST_UP(3, r3);
        TT512_16_ST_UP(4, r4); TT512_16_ST_UP(5, r5); TT512_16_ST_UP(6, r6); TT512_16_ST_UP(7, r7);
#undef TT512_16_ST_UP
    } else {
        const __m128i rev8 = _mm_setr_epi8(14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1);
        long long dr = M_tot - 8 - rb;
#define TT512_16_ST_DN(j, rv) do { \
    _mm_storeu_si128((__m128i *)(out + (31 - (j)) * M_tot + dr), _mm_shuffle_epi8(_mm512_castsi512_si128(rv), rev8)); \
    _mm_storeu_si128((__m128i *)(out + (23 - (j)) * M_tot + dr), _mm_shuffle_epi8(_mm512_extracti32x4_epi32((rv), 1), rev8)); \
    _mm_storeu_si128((__m128i *)(out + (15 - (j)) * M_tot + dr), _mm_shuffle_epi8(_mm512_extracti32x4_epi32((rv), 2), rev8)); \
    _mm_storeu_si128((__m128i *)(out + (7 - (j)) * M_tot + dr),  _mm_shuffle_epi8(_mm512_extracti32x4_epi32((rv), 3), rev8)); \
} while (0)
        TT512_16_ST_DN(0, r0); TT512_16_ST_DN(1, r1); TT512_16_ST_DN(2, r2); TT512_16_ST_DN(3, r3);
        TT512_16_ST_DN(4, r4); TT512_16_ST_DN(5, r5); TT512_16_ST_DN(6, r6); TT512_16_ST_DN(7, r7);
#undef TT512_16_ST_DN
    }
}

static void tt512_16_vmerge_transpose_out(int16_t *tmp, int16_t *out, long long M,
                                          long long M_tot, long long rb, int down) {
    if (M == 8) { tt512_16_vmerge8_transpose_out(tmp, out, M_tot, rb, down); return; }
    if (M == 16) {
        for (int i = 0; i < 256; i += 32) {
            __m512i a = TT512_16_LOAD(tmp + i), b = TT512_16_LOAD(tmp + 256 + i);
            TT512_16_MINMAX(a, b);
            TT512_16_STORE(tmp + i, a); TT512_16_STORE(tmp + 256 + i, b);
        }
        tt512_16_vmerge8_transpose_out(tmp, out, M_tot, rb, down);
        tt512_16_vmerge8_transpose_out(tmp + 256, out, M_tot, rb + 8, down);
        return;
    }
    if (M == 32) {
        for (int i = 0; i < 256; i += 32) {
            __m512i a0 = TT512_16_LOAD(tmp + i),       a1 = TT512_16_LOAD(tmp + 256 + i);
            __m512i a2 = TT512_16_LOAD(tmp + 512 + i), a3 = TT512_16_LOAD(tmp + 768 + i);
            TT512_16_MINMAX(a0, a2); TT512_16_MINMAX(a1, a3); TT512_16_MINMAX(a0, a1); TT512_16_MINMAX(a2, a3);
            TT512_16_STORE(tmp + i, a0);       TT512_16_STORE(tmp + 256 + i, a1);
            TT512_16_STORE(tmp + 512 + i, a2); TT512_16_STORE(tmp + 768 + i, a3);
        }
        for (int i = 0; i < 4; i++) tt512_16_vmerge8_transpose_out(tmp + 256 * i, out, M_tot, rb + 8 * i, down);
        return;
    }
    long long P = M >> 3, p = P * 32;
    for (long long i = 0; i < p; i += 32) {
        __m512i x0 = TT512_16_LOAD(tmp + i),         x1 = TT512_16_LOAD(tmp + p + i);
        __m512i x2 = TT512_16_LOAD(tmp + 2 * p + i), x3 = TT512_16_LOAD(tmp + 3 * p + i);
        __m512i x4 = TT512_16_LOAD(tmp + 4 * p + i), x5 = TT512_16_LOAD(tmp + 5 * p + i);
        __m512i x6 = TT512_16_LOAD(tmp + 6 * p + i), x7 = TT512_16_LOAD(tmp + 7 * p + i);
        TT512_16_MINMAX(x0, x4); TT512_16_MINMAX(x1, x5); TT512_16_MINMAX(x2, x6); TT512_16_MINMAX(x3, x7);
        TT512_16_MINMAX(x0, x2); TT512_16_MINMAX(x1, x3); TT512_16_MINMAX(x4, x6); TT512_16_MINMAX(x5, x7);
        TT512_16_MINMAX(x0, x1); TT512_16_MINMAX(x2, x3); TT512_16_MINMAX(x4, x5); TT512_16_MINMAX(x6, x7);
        TT512_16_STORE(tmp + i, x0);         TT512_16_STORE(tmp + p + i, x1);
        TT512_16_STORE(tmp + 2 * p + i, x2); TT512_16_STORE(tmp + 3 * p + i, x3);
        TT512_16_STORE(tmp + 4 * p + i, x4); TT512_16_STORE(tmp + 5 * p + i, x5);
        TT512_16_STORE(tmp + 6 * p + i, x6); TT512_16_STORE(tmp + 7 * p + i, x7);
    }
    for (int i = 0; i < 8; i++) tt512_16_vmerge_transpose_out(tmp + p * i, out, P, M_tot, rb + P * i, down);
}

#define DEF_TT512_16_R_1ST2(NAME, LFN) \
TTSORT_NOINLINE static void NAME(int16_t *src, int16_t *dst, long long M) { \
    long long H = M >> 1, h = H * 32; \
    for (long long i = 0; i < (H >> 1); i++) { \
        long long o1 = i * 32, o2 = (H - 1 - i) * 32; \
        __m512i a0 = TT512_16_LOAD(src + o1), b1 = TT512_16_LOAD(src + h + o2); LFN(&a0, &b1); \
        __m512i b0 = TT512_16_LOAD(src + o2), a1 = TT512_16_LOAD(src + h + o1); LFN(&b0, &a1); \
        TT512_16_MINMAX(a0, a1); TT512_16_MINMAX(b0, b1); \
        TT512_16_STORE(dst + o1, a0); TT512_16_STORE(dst + h + o1, a1); \
        TT512_16_STORE(dst + o2, b0); TT512_16_STORE(dst + h + o2, b1); \
    } \
}
#define DEF_TT512_16_R_2ST4(NAME, LFN) \
TTSORT_NOINLINE static void NAME(int16_t *src, int16_t *dst, long long M) { \
    long long Q = M >> 2, q = Q * 32; \
    for (long long i = 0; i < (Q >> 1); i++) { \
        long long o1 = i * 32, o2 = (Q - 1 - i) * 32; \
        __m512i a0 = TT512_16_LOAD(src + 0*q + o1), b3 = TT512_16_LOAD(src + 3*q + o2); LFN(&a0, &b3); \
        __m512i a1 = TT512_16_LOAD(src + 1*q + o1), b2 = TT512_16_LOAD(src + 2*q + o2); LFN(&a1, &b2); \
        __m512i b0 = TT512_16_LOAD(src + 0*q + o2), a3 = TT512_16_LOAD(src + 3*q + o1); LFN(&b0, &a3); \
        __m512i b1 = TT512_16_LOAD(src + 1*q + o2), a2 = TT512_16_LOAD(src + 2*q + o1); LFN(&b1, &a2); \
        TT512_16_MINMAX(a0, a2); TT512_16_MINMAX(a1, a3); TT512_16_MINMAX(a0, a1); TT512_16_MINMAX(a2, a3); \
        TT512_16_STORE(dst + 0*q + o1, a0); TT512_16_STORE(dst + 1*q + o1, a1); TT512_16_STORE(dst + 2*q + o1, a2); TT512_16_STORE(dst + 3*q + o1, a3); \
        TT512_16_MINMAX(b0, b2); TT512_16_MINMAX(b1, b3); TT512_16_MINMAX(b0, b1); TT512_16_MINMAX(b2, b3); \
        TT512_16_STORE(dst + 0*q + o2, b0); TT512_16_STORE(dst + 1*q + o2, b1); TT512_16_STORE(dst + 2*q + o2, b2); TT512_16_STORE(dst + 3*q + o2, b3); \
    } \
}
DEF_TT512_16_R_1ST2(tt512_16_r1_1st2,  tt512_16_lane_r1)
DEF_TT512_16_R_1ST2(tt512_16_r2_1st2,  tt512_16_lane_r2)
DEF_TT512_16_R_1ST2(tt512_16_r4_1st2,  tt512_16_lane_r4)
DEF_TT512_16_R_1ST2(tt512_16_r8_1st2,  tt512_16_lane_r8)
DEF_TT512_16_R_1ST2(tt512_16_r16_1st2, tt512_16_lane_r16)
DEF_TT512_16_R_2ST4(tt512_16_r1_2st4,  tt512_16_lane_r1)
DEF_TT512_16_R_2ST4(tt512_16_r2_2st4,  tt512_16_lane_r2)
DEF_TT512_16_R_2ST4(tt512_16_r4_2st4,  tt512_16_lane_r4)
DEF_TT512_16_R_2ST4(tt512_16_r8_2st4,  tt512_16_lane_r8)
DEF_TT512_16_R_2ST4(tt512_16_r16_2st4, tt512_16_lane_r16)
#undef DEF_TT512_16_R_1ST2
#undef DEF_TT512_16_R_2ST4

TTSORT_NOINLINE static void tt512_16_vpm_finish_buf(int16_t *x, int16_t *tmp, long long M, int down) {
    tt512_16_vpm_vsort(x, M);
    if (M == 8) {
        for (int k = 0; k < 4; k++) {
            __m512i vk = TT512_16_LOAD(x + 32*k), vm = TT512_16_LOAD(x + 32*(7 - k));
            tt512_16_lane_r1(&vk, &vm);
            TT512_16_STORE(x + 32*k, vk); TT512_16_STORE(x + 32*(7 - k), vm);
        }
        tt512_16_vmerge_8(x);
        for (int k = 0; k < 4; k++) {
            __m512i vk = TT512_16_LOAD(x + 32*k), vm = TT512_16_LOAD(x + 32*(7 - k));
            tt512_16_lane_r2(&vk, &vm);
            TT512_16_STORE(x + 32*k, vk); TT512_16_STORE(x + 32*(7 - k), vm);
        }
        tt512_16_vmerge_8(x);
        for (int k = 0; k < 4; k++) {
            __m512i vk = TT512_16_LOAD(x + 32*k), vm = TT512_16_LOAD(x + 32*(7 - k));
            tt512_16_lane_r4(&vk, &vm);
            TT512_16_STORE(x + 32*k, vk); TT512_16_STORE(x + 32*(7 - k), vm);
        }
        tt512_16_vmerge_8(x);
        for (int k = 0; k < 4; k++) {
            __m512i vk = TT512_16_LOAD(x + 32*k), vm = TT512_16_LOAD(x + 32*(7 - k));
            tt512_16_lane_r8(&vk, &vm);
            TT512_16_STORE(x + 32*k, vk); TT512_16_STORE(x + 32*(7 - k), vm);
        }
        tt512_16_vmerge_8(x);
        for (int k = 0; k < 4; k++) {
            __m512i vk = TT512_16_LOAD(x + 32*k), vm = TT512_16_LOAD(x + 32*(7 - k));
            tt512_16_lane_r16(&vk, &vm);
            TT512_16_STORE(tmp + 32*k, vk); TT512_16_STORE(tmp + 32*(7 - k), vm);
        }
        tt512_16_vmerge8_transpose_out(tmp, x, 8, 0, down);
        return;
    }
    if (M == 16) {
        long long H = 8, h = 256;
        tt512_16_r1_1st2(x, x, 16);  tt512_16_vmerge_8(x); tt512_16_vmerge_8(x + h);
        tt512_16_r2_1st2(x, x, 16);  tt512_16_vmerge_8(x); tt512_16_vmerge_8(x + h);
        tt512_16_r4_1st2(x, x, 16);  tt512_16_vmerge_8(x); tt512_16_vmerge_8(x + h);
        tt512_16_r8_1st2(x, x, 16);  tt512_16_vmerge_8(x); tt512_16_vmerge_8(x + h);
        tt512_16_r16_1st2(x, tmp, 16);
        tt512_16_vmerge8_transpose_out(tmp,     x, 16, 0, down);
        tt512_16_vmerge8_transpose_out(tmp + h, x, 16, H, down);
        return;
    }
    long long Q = M >> 2, q = Q * 32;
    tt512_16_r1_2st4(x, x, M);  for (int i = 0; i < 4; i++) tt512_16_vmerge_up(x + i * q, Q);
    tt512_16_r2_2st4(x, x, M);  for (int i = 0; i < 4; i++) tt512_16_vmerge_up(x + i * q, Q);
    tt512_16_r4_2st4(x, x, M);  for (int i = 0; i < 4; i++) tt512_16_vmerge_up(x + i * q, Q);
    tt512_16_r8_2st4(x, x, M);  for (int i = 0; i < 4; i++) tt512_16_vmerge_up(x + i * q, Q);
    tt512_16_r16_2st4(x, tmp, M);
    for (int i = 0; i < 4; i++) tt512_16_vmerge_transpose_out(tmp + i * q, x, Q, M, i * Q, down);
}

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void tt512_16_vpm_leaf_small(int16_t *x, long long n, int down) {
    TTSORT_ALIGN64 int16_t tmp[2048];
    tt512_16_vpm_finish_buf(x, tmp, n >> 5, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void tt512_16_vpm_leaf_l1(int16_t *x, long long n, int down) {
    TTSORT_ALIGN64 int16_t tmp[16384];
    tt512_16_vpm_finish_buf(x, tmp, n >> 5, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#ifndef TTSORT_NO_MALLOC
TTSORT_NOINLINE static int tt512_16_vpm_leaf_l2(int16_t *x, long long n, int down) {
    int16_t *tmp = (int16_t *)ttsort_alloc(n, sizeof(int16_t));
    if (!tmp) return 0;
    tt512_16_vpm_finish_buf(x, tmp, n >> 5, down);
    ttsort_free_zero(tmp, (size_t)n * sizeof(int16_t));
    return 1;
}
#endif

static int tt512_16_vpm_sort_pow2(int16_t *x, long long n, int down) {
    if (n < 256) return 0;
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n <= 2048) { tt512_16_vpm_leaf_small(x, n, down); return 1; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 16384) { tt512_16_vpm_leaf_l1(x, n, down); return 1; }
#endif
#ifndef TTSORT_NO_MALLOC
    if (n <= 524288) return tt512_16_vpm_leaf_l2(x, n, down);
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
#undef VPM_REGS_32
#undef VPM_ENABLE_BLOCKED_F4
#undef VPM_NO_REVERSE
#undef TT512_16_LOAD
#undef TT512_16_STORE
#undef TT512_16_MINMAX
#endif /* !TTSORT_NO_MALLOC || TTSORT_MAX_STACK_BYTES >= 4096 */
