/* AVX-512BW 32-lane int16 power-of-two VPM-Sort kernel.
 *
 * Shared between src/ttsort_avx512.c and SUPERCOP crypto_sort/int16/ttsortavx512.
 * Requires AVX-512F + AVX-512BW, <immintrin.h>, and "ttsort_internal.h".
 */
#if TTSORT_MAX_STACK_BYTES >= 4096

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
#define VPM_EMIT_3X           1
#define VPM_REGS_32           1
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

#define TT512_16_VMERGE8_MM(r0, r1, r2, r3, r4, r5, r6, r7) do { \
    TT512_16_MINMAX((r0), (r4)); TT512_16_MINMAX((r1), (r5)); TT512_16_MINMAX((r2), (r6)); TT512_16_MINMAX((r3), (r7)); \
    TT512_16_MINMAX((r0), (r2)); TT512_16_MINMAX((r1), (r3)); TT512_16_MINMAX((r4), (r6)); TT512_16_MINMAX((r5), (r7)); \
    TT512_16_MINMAX((r0), (r1)); TT512_16_MINMAX((r2), (r3)); TT512_16_MINMAX((r4), (r5)); TT512_16_MINMAX((r6), (r7)); \
} while (0)

#define TT512_16_UNPACK8(r0, r1, r2, r3, r4, r5, r6, r7) do { \
    __m512i t0 = _mm512_unpacklo_epi16((r0), (r1)), t1 = _mm512_unpackhi_epi16((r0), (r1)); \
    __m512i t2 = _mm512_unpacklo_epi16((r2), (r3)), t3 = _mm512_unpackhi_epi16((r2), (r3)); \
    __m512i t4 = _mm512_unpacklo_epi16((r4), (r5)), t5 = _mm512_unpackhi_epi16((r4), (r5)); \
    __m512i t6 = _mm512_unpacklo_epi16((r6), (r7)), t7 = _mm512_unpackhi_epi16((r6), (r7)); \
    __m512i u0 = _mm512_unpacklo_epi32(t0, t2), u1 = _mm512_unpackhi_epi32(t0, t2); \
    __m512i u2 = _mm512_unpacklo_epi32(t1, t3), u3 = _mm512_unpackhi_epi32(t1, t3); \
    __m512i u4 = _mm512_unpacklo_epi32(t4, t6), u5 = _mm512_unpackhi_epi32(t4, t6); \
    __m512i u6 = _mm512_unpacklo_epi32(t5, t7), u7 = _mm512_unpackhi_epi32(t5, t7); \
    (r0) = _mm512_unpacklo_epi64(u0, u4); (r1) = _mm512_unpackhi_epi64(u0, u4); \
    (r2) = _mm512_unpacklo_epi64(u1, u5); (r3) = _mm512_unpackhi_epi64(u1, u5); \
    (r4) = _mm512_unpacklo_epi64(u2, u6); (r5) = _mm512_unpackhi_epi64(u2, u6); \
    (r6) = _mm512_unpacklo_epi64(u3, u7); (r7) = _mm512_unpackhi_epi64(u3, u7); \
} while (0)

#define TT512_16_TRANSPOSE4X128(a0, a1, a2, a3) do { \
    __m512i w0 = _mm512_shuffle_i64x2((a0), (a1), 0x88); \
    __m512i w1 = _mm512_shuffle_i64x2((a0), (a1), 0xDD); \
    __m512i w2 = _mm512_shuffle_i64x2((a2), (a3), 0x88); \
    __m512i w3 = _mm512_shuffle_i64x2((a2), (a3), 0xDD); \
    (a0) = _mm512_shuffle_i64x2(w0, w2, 0x88); \
    (a1) = _mm512_shuffle_i64x2(w1, w3, 0x88); \
    (a2) = _mm512_shuffle_i64x2(w0, w2, 0xDD); \
    (a3) = _mm512_shuffle_i64x2(w1, w3, 0xDD); \
} while (0)

TTSORT_NOINLINE static void tt512_16_sort_128(int16_t *x, int down) {
    __m512i v0 = TT512_16_LOAD(x + 0),  v1 = TT512_16_LOAD(x + 32);
    __m512i v2 = TT512_16_LOAD(x + 64), v3 = TT512_16_LOAD(x + 96);
    TT512_16_MINMAX(v0, v1); TT512_16_MINMAX(v2, v3);
    TT512_16_MINMAX(v0, v2); TT512_16_MINMAX(v1, v3); TT512_16_MINMAX(v1, v2);
    #define TT512_16_S128_R(LFN) do { \
        LFN(&v0, &v3); LFN(&v1, &v2); \
        TT512_16_MINMAX(v0, v2); TT512_16_MINMAX(v1, v3); \
        TT512_16_MINMAX(v0, v1); TT512_16_MINMAX(v2, v3); \
    } while (0)
    TT512_16_S128_R(tt512_16_lane_r1);
    TT512_16_S128_R(tt512_16_lane_r2);
    TT512_16_S128_R(tt512_16_lane_r4);
    TT512_16_S128_R(tt512_16_lane_r8);
    TT512_16_S128_R(tt512_16_lane_r16);
    #undef TT512_16_S128_R
    __m512i t0 = _mm512_unpacklo_epi16(v0, v1), t1 = _mm512_unpackhi_epi16(v0, v1);
    __m512i t2 = _mm512_unpacklo_epi16(v2, v3), t3 = _mm512_unpackhi_epi16(v2, v3);
    v0 = _mm512_unpacklo_epi32(t0, t2); v1 = _mm512_unpackhi_epi32(t0, t2);
    v2 = _mm512_unpacklo_epi32(t1, t3); v3 = _mm512_unpackhi_epi32(t1, t3);
    TT512_16_TRANSPOSE4X128(v0, v1, v2, v3);
    if (!down) {
        TT512_16_STORE(x + 0, v0);  TT512_16_STORE(x + 32, v1);
        TT512_16_STORE(x + 64, v2); TT512_16_STORE(x + 96, v3);
    } else {
        const __m512i rev32 = _mm512_setr_epi32(
            0x001e001f, 0x001c001d, 0x001a001b, 0x00180019,
            0x00160017, 0x00140015, 0x00120013, 0x00100011,
            0x000e000f, 0x000c000d, 0x000a000b, 0x00080009,
            0x00060007, 0x00040005, 0x00020003, 0x00000001);
        TT512_16_STORE(x + 96, _mm512_permutexvar_epi16(rev32, v0));
        TT512_16_STORE(x + 64, _mm512_permutexvar_epi16(rev32, v1));
        TT512_16_STORE(x + 32, _mm512_permutexvar_epi16(rev32, v2));
        TT512_16_STORE(x + 0,  _mm512_permutexvar_epi16(rev32, v3));
    }
}

TTSORT_NOINLINE static void tt512_16_sort_256(int16_t *x, int down) {
    __m512i v0 = TT512_16_LOAD(x + 0),   v1 = TT512_16_LOAD(x + 32);
    __m512i v2 = TT512_16_LOAD(x + 64),  v3 = TT512_16_LOAD(x + 96);
    __m512i v4 = TT512_16_LOAD(x + 128), v5 = TT512_16_LOAD(x + 160);
    __m512i v6 = TT512_16_LOAD(x + 192), v7 = TT512_16_LOAD(x + 224);
    TT512_16_MINMAX(v0, v2); TT512_16_MINMAX(v1, v3); TT512_16_MINMAX(v4, v6); TT512_16_MINMAX(v5, v7);
    TT512_16_MINMAX(v0, v4); TT512_16_MINMAX(v1, v5); TT512_16_MINMAX(v2, v6); TT512_16_MINMAX(v3, v7);
    TT512_16_MINMAX(v0, v1); TT512_16_MINMAX(v2, v3); TT512_16_MINMAX(v4, v5); TT512_16_MINMAX(v6, v7);
    TT512_16_MINMAX(v2, v4); TT512_16_MINMAX(v3, v5); TT512_16_MINMAX(v1, v4); TT512_16_MINMAX(v3, v6);
    TT512_16_MINMAX(v1, v2); TT512_16_MINMAX(v3, v4); TT512_16_MINMAX(v5, v6);
    #define TT512_16_S256_R(LFN) do { \
        LFN(&v0, &v7); LFN(&v1, &v6); LFN(&v2, &v5); LFN(&v3, &v4); \
        TT512_16_VMERGE8_MM(v0, v1, v2, v3, v4, v5, v6, v7); \
    } while (0)
    TT512_16_S256_R(tt512_16_lane_r1);
    TT512_16_S256_R(tt512_16_lane_r2);
    TT512_16_S256_R(tt512_16_lane_r4);
    TT512_16_S256_R(tt512_16_lane_r8);
    TT512_16_S256_R(tt512_16_lane_r16);
    #undef TT512_16_S256_R
    TT512_16_UNPACK8(v0, v1, v2, v3, v4, v5, v6, v7);
    TT512_16_TRANSPOSE4X128(v0, v1, v2, v3);
    TT512_16_TRANSPOSE4X128(v4, v5, v6, v7);
    if (!down) {
        TT512_16_STORE(x + 0,   v0); TT512_16_STORE(x + 32,  v4);
        TT512_16_STORE(x + 64,  v1); TT512_16_STORE(x + 96,  v5);
        TT512_16_STORE(x + 128, v2); TT512_16_STORE(x + 160, v6);
        TT512_16_STORE(x + 192, v3); TT512_16_STORE(x + 224, v7);
    } else {
        const __m512i rev32 = _mm512_setr_epi32(
            0x001e001f, 0x001c001d, 0x001a001b, 0x00180019,
            0x00160017, 0x00140015, 0x00120013, 0x00100011,
            0x000e000f, 0x000c000d, 0x000a000b, 0x00080009,
            0x00060007, 0x00040005, 0x00020003, 0x00000001);
        TT512_16_STORE(x + 224, _mm512_permutexvar_epi16(rev32, v0));
        TT512_16_STORE(x + 192, _mm512_permutexvar_epi16(rev32, v4));
        TT512_16_STORE(x + 160, _mm512_permutexvar_epi16(rev32, v1));
        TT512_16_STORE(x + 128, _mm512_permutexvar_epi16(rev32, v5));
        TT512_16_STORE(x + 96,  _mm512_permutexvar_epi16(rev32, v2));
        TT512_16_STORE(x + 64,  _mm512_permutexvar_epi16(rev32, v6));
        TT512_16_STORE(x + 32,  _mm512_permutexvar_epi16(rev32, v3));
        TT512_16_STORE(x + 0,   _mm512_permutexvar_epi16(rev32, v7));
    }
}

TTSORT_NOINLINE static void tt512_16_sort_512(int16_t *x, int down) {
    __m512i v0  = TT512_16_LOAD(x + 0),   v1  = TT512_16_LOAD(x + 32);
    __m512i v2  = TT512_16_LOAD(x + 64),  v3  = TT512_16_LOAD(x + 96);
    __m512i v4  = TT512_16_LOAD(x + 128), v5  = TT512_16_LOAD(x + 160);
    __m512i v6  = TT512_16_LOAD(x + 192), v7  = TT512_16_LOAD(x + 224);
    __m512i v8  = TT512_16_LOAD(x + 256), v9  = TT512_16_LOAD(x + 288);
    __m512i v10 = TT512_16_LOAD(x + 320), v11 = TT512_16_LOAD(x + 352);
    __m512i v12 = TT512_16_LOAD(x + 384), v13 = TT512_16_LOAD(x + 416);
    __m512i v14 = TT512_16_LOAD(x + 448), v15 = TT512_16_LOAD(x + 480);
    TT512_16_MINMAX(v0, v13); TT512_16_MINMAX(v1, v12); TT512_16_MINMAX(v2, v15); TT512_16_MINMAX(v3, v14);
    TT512_16_MINMAX(v4, v8);  TT512_16_MINMAX(v5, v6);  TT512_16_MINMAX(v7, v11); TT512_16_MINMAX(v9, v10);
    TT512_16_MINMAX(v0, v5);  TT512_16_MINMAX(v1, v7);  TT512_16_MINMAX(v2, v9);  TT512_16_MINMAX(v3, v4);
    TT512_16_MINMAX(v6, v13); TT512_16_MINMAX(v8, v14); TT512_16_MINMAX(v10, v15); TT512_16_MINMAX(v11, v12);
    TT512_16_MINMAX(v0, v1);  TT512_16_MINMAX(v2, v3);  TT512_16_MINMAX(v4, v5);  TT512_16_MINMAX(v6, v8);
    TT512_16_MINMAX(v7, v9);  TT512_16_MINMAX(v10, v11); TT512_16_MINMAX(v12, v13); TT512_16_MINMAX(v14, v15);
    TT512_16_MINMAX(v0, v2);  TT512_16_MINMAX(v1, v3);  TT512_16_MINMAX(v4, v10); TT512_16_MINMAX(v5, v11);
    TT512_16_MINMAX(v6, v7);  TT512_16_MINMAX(v8, v9);  TT512_16_MINMAX(v12, v14); TT512_16_MINMAX(v13, v15);
    TT512_16_MINMAX(v1, v2);  TT512_16_MINMAX(v3, v12); TT512_16_MINMAX(v4, v6);  TT512_16_MINMAX(v5, v7);
    TT512_16_MINMAX(v8, v10); TT512_16_MINMAX(v9, v11); TT512_16_MINMAX(v13, v14); TT512_16_MINMAX(v1, v4);
    TT512_16_MINMAX(v2, v6);  TT512_16_MINMAX(v5, v8);  TT512_16_MINMAX(v7, v10); TT512_16_MINMAX(v9, v13);
    TT512_16_MINMAX(v11, v14); TT512_16_MINMAX(v2, v4); TT512_16_MINMAX(v3, v6);  TT512_16_MINMAX(v9, v12);
    TT512_16_MINMAX(v11, v13); TT512_16_MINMAX(v3, v5); TT512_16_MINMAX(v6, v8);  TT512_16_MINMAX(v7, v9);
    TT512_16_MINMAX(v10, v12); TT512_16_MINMAX(v3, v4); TT512_16_MINMAX(v5, v6);  TT512_16_MINMAX(v7, v8);
    TT512_16_MINMAX(v9, v10); TT512_16_MINMAX(v11, v12); TT512_16_MINMAX(v6, v7); TT512_16_MINMAX(v8, v9);
    #define TT512_16_S512_R(LFN) do { \
        LFN(&v0, &v15); LFN(&v1, &v14); LFN(&v2, &v13); LFN(&v3, &v12); \
        LFN(&v4, &v11); LFN(&v5, &v10); LFN(&v6, &v9);  LFN(&v7, &v8); \
        TT512_16_MINMAX(v0, v8);  TT512_16_MINMAX(v1, v9);  TT512_16_MINMAX(v2, v10); TT512_16_MINMAX(v3, v11); \
        TT512_16_MINMAX(v4, v12); TT512_16_MINMAX(v5, v13); TT512_16_MINMAX(v6, v14); TT512_16_MINMAX(v7, v15); \
        TT512_16_VMERGE8_MM(v0, v1, v2, v3, v4, v5, v6, v7); \
        TT512_16_VMERGE8_MM(v8, v9, v10, v11, v12, v13, v14, v15); \
    } while (0)
    TT512_16_S512_R(tt512_16_lane_r1);
    TT512_16_S512_R(tt512_16_lane_r2);
    TT512_16_S512_R(tt512_16_lane_r4);
    TT512_16_S512_R(tt512_16_lane_r8);
    TT512_16_S512_R(tt512_16_lane_r16);
    #undef TT512_16_S512_R
    TT512_16_UNPACK8(v0, v1, v2, v3, v4, v5, v6, v7);
    TT512_16_UNPACK8(v8, v9, v10, v11, v12, v13, v14, v15);
    if (!down) {
        #define TT512_16_S512_UP(j, lo0, hi0, lo1, hi1) do { \
            __m512i a0 = _mm512_shuffle_i64x2((lo0), (hi0), 0x88); \
            __m512i a1 = _mm512_shuffle_i64x2((lo0), (hi0), 0xDD); \
            __m512i b0 = _mm512_shuffle_i64x2((lo1), (hi1), 0x88); \
            __m512i b1 = _mm512_shuffle_i64x2((lo1), (hi1), 0xDD); \
            TT512_16_STORE(x + (0 + (j)) * 16,  _mm512_shuffle_i64x2(a0, b0, 0x88)); \
            TT512_16_STORE(x + (16 + (j)) * 16, _mm512_shuffle_i64x2(a0, b0, 0xDD)); \
            TT512_16_STORE(x + (8 + (j)) * 16,  _mm512_shuffle_i64x2(a1, b1, 0x88)); \
            TT512_16_STORE(x + (24 + (j)) * 16, _mm512_shuffle_i64x2(a1, b1, 0xDD)); \
        } while (0)
        TT512_16_S512_UP(0, v0, v8,  v1, v9);
        TT512_16_S512_UP(2, v2, v10, v3, v11);
        TT512_16_S512_UP(4, v4, v12, v5, v13);
        TT512_16_S512_UP(6, v6, v14, v7, v15);
        #undef TT512_16_S512_UP
    } else {
        const __m512i rev32 = _mm512_setr_epi32(
            0x001e001f, 0x001c001d, 0x001a001b, 0x00180019,
            0x00160017, 0x00140015, 0x00120013, 0x00100011,
            0x000e000f, 0x000c000d, 0x000a000b, 0x00080009,
            0x00060007, 0x00040005, 0x00020003, 0x00000001);
        #define TT512_16_S512_DN(j, lo0, hi0, lo1, hi1) do { \
            __m512i a0 = _mm512_shuffle_i64x2((lo0), (hi0), 0x88); \
            __m512i a1 = _mm512_shuffle_i64x2((lo0), (hi0), 0xDD); \
            __m512i b0 = _mm512_shuffle_i64x2((lo1), (hi1), 0x88); \
            __m512i b1 = _mm512_shuffle_i64x2((lo1), (hi1), 0xDD); \
            TT512_16_STORE(x + (30 - (j)) * 16, _mm512_permutexvar_epi16(rev32, _mm512_shuffle_i64x2(a0, b0, 0x88))); \
            TT512_16_STORE(x + (14 - (j)) * 16, _mm512_permutexvar_epi16(rev32, _mm512_shuffle_i64x2(a0, b0, 0xDD))); \
            TT512_16_STORE(x + (22 - (j)) * 16, _mm512_permutexvar_epi16(rev32, _mm512_shuffle_i64x2(a1, b1, 0x88))); \
            TT512_16_STORE(x + (6 - (j)) * 16,  _mm512_permutexvar_epi16(rev32, _mm512_shuffle_i64x2(a1, b1, 0xDD))); \
        } while (0)
        TT512_16_S512_DN(0, v0, v8,  v1, v9);
        TT512_16_S512_DN(2, v2, v10, v3, v11);
        TT512_16_S512_DN(4, v4, v12, v5, v13);
        TT512_16_S512_DN(6, v6, v14, v7, v15);
        #undef TT512_16_S512_DN
    }
}

TTSORT_NOINLINE static void tt512_16_vmerge8_transpose_out(const int16_t *src, int16_t *out,
                                                           long long M_tot, long long rb, int down) {
    __m512i r0 = TT512_16_LOAD(src + 0),   r1 = TT512_16_LOAD(src + 32),  r2 = TT512_16_LOAD(src + 64),  r3 = TT512_16_LOAD(src + 96);
    __m512i r4 = TT512_16_LOAD(src + 128), r5 = TT512_16_LOAD(src + 160), r6 = TT512_16_LOAD(src + 192), r7 = TT512_16_LOAD(src + 224);
    TT512_16_VMERGE8_MM(r0, r1, r2, r3, r4, r5, r6, r7);
    TT512_16_UNPACK8(r0, r1, r2, r3, r4, r5, r6, r7);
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
    if (M >= 1024) {
        long long Q = M >> 2, q = Q * 32;
        for (long long i = 0; i < q; i += 32) {
            __m512i a0 = TT512_16_LOAD(tmp + i),         a1 = TT512_16_LOAD(tmp + q + i);
            __m512i a2 = TT512_16_LOAD(tmp + 2 * q + i), a3 = TT512_16_LOAD(tmp + 3 * q + i);
            TT512_16_MINMAX(a0, a2); TT512_16_MINMAX(a1, a3); TT512_16_MINMAX(a0, a1); TT512_16_MINMAX(a2, a3);
            TT512_16_STORE(tmp + i, a0);         TT512_16_STORE(tmp + q + i, a1);
            TT512_16_STORE(tmp + 2 * q + i, a2); TT512_16_STORE(tmp + 3 * q + i, a3);
        }
        for (int i = 0; i < 4; i++) tt512_16_vmerge_transpose_out(tmp + q * i, out, Q, M_tot, rb + Q * i, down);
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

/* Fused cross-lane + 3-way cyclic bitonic split (M = 3*R, 6 ZMMs, 0 spills). */
#define DEF_TT512_16_R_ST3(NAME, LFN) \
TTSORT_NOINLINE static void NAME(int16_t *src, int16_t *dst, long long R) { \
    long long r = R * 32; \
    for (long long i = 0; i < (R >> 1); i++) { \
        long long o1 = i * 32, o2 = (R - 1 - i) * 32; \
        __m512i a0 = TT512_16_LOAD(src + 0*r + o1), b2 = TT512_16_LOAD(src + 2*r + o2); LFN(&a0, &b2); \
        __m512i a1 = TT512_16_LOAD(src + 1*r + o1), b1 = TT512_16_LOAD(src + 1*r + o2); LFN(&a1, &b1); \
        __m512i b0 = TT512_16_LOAD(src + 0*r + o2), a2 = TT512_16_LOAD(src + 2*r + o1); LFN(&b0, &a2); \
        TT512_16_MINMAX(a0, a2); TT512_16_MINMAX(a0, a1); TT512_16_MINMAX(a1, a2); \
        TT512_16_STORE(dst + 0*r + o1, a0); TT512_16_STORE(dst + 1*r + o1, a1); TT512_16_STORE(dst + 2*r + o1, a2); \
        TT512_16_MINMAX(b0, b2); TT512_16_MINMAX(b0, b1); TT512_16_MINMAX(b1, b2); \
        TT512_16_STORE(dst + 0*r + o2, b0); TT512_16_STORE(dst + 1*r + o2, b1); TT512_16_STORE(dst + 2*r + o2, b2); \
    } \
}

/* Fused cross-lane + 6-way cyclic bitonic split (M = 6*R, 12 ZMMs, 0 spills). */
#define DEF_TT512_16_R_ST6(NAME, LFN) \
TTSORT_NOINLINE static void NAME(int16_t *src, int16_t *dst, long long R) { \
    size_t b = (size_t)R * 64u, b2 = b * 2u, b3 = b * 3u; \
    uint8_t *s1 = (uint8_t *)src, *s2 = (uint8_t *)src + (size_t)(R - 1) * 64u; \
    uint8_t *d1 = (uint8_t *)dst, *d2 = (uint8_t *)dst + (size_t)(R - 1) * 64u; \
    for (long long i = 0; i < (R >> 1); i++, s1 += 64, s2 -= 64, d1 += 64, d2 -= 64) { \
        uint8_t *s1h = s1 + b3, *s2h = s2 + b3; \
        __m512i a0 = TT512_16_LOAD(s1),      b5 = TT512_16_LOAD(s2h + b2); LFN(&a0, &b5); \
        __m512i a1 = TT512_16_LOAD(s1 + b),  b4 = TT512_16_LOAD(s2h + b);  LFN(&a1, &b4); \
        __m512i a2 = TT512_16_LOAD(s1 + b2), b3v = TT512_16_LOAD(s2h);     LFN(&a2, &b3v); \
        __m512i b0 = TT512_16_LOAD(s2),      a5 = TT512_16_LOAD(s1h + b2); LFN(&b0, &a5); \
        __m512i b1 = TT512_16_LOAD(s2 + b),  a4 = TT512_16_LOAD(s1h + b);  LFN(&b1, &a4); \
        __m512i b2v = TT512_16_LOAD(s2 + b2), a3 = TT512_16_LOAD(s1h);     LFN(&b2v, &a3); \
        TT512_16_MINMAX(a0, a3); TT512_16_MINMAX(a1, a4); TT512_16_MINMAX(a2, a5); \
        TT512_16_MINMAX(a0, a2); TT512_16_MINMAX(a0, a1); TT512_16_MINMAX(a1, a2); \
        TT512_16_MINMAX(a3, a5); TT512_16_MINMAX(a3, a4); TT512_16_MINMAX(a4, a5); \
        uint8_t *d1h = d1 + b3; \
        TT512_16_STORE(d1, a0); TT512_16_STORE(d1 + b, a1); TT512_16_STORE(d1 + b2, a2); \
        TT512_16_STORE(d1h, a3); TT512_16_STORE(d1h + b, a4); TT512_16_STORE(d1h + b2, a5); \
        TT512_16_MINMAX(b0, b3v); TT512_16_MINMAX(b1, b4); TT512_16_MINMAX(b2v, b5); \
        TT512_16_MINMAX(b0, b2v); TT512_16_MINMAX(b0, b1); TT512_16_MINMAX(b1, b2v); \
        TT512_16_MINMAX(b3v, b5); TT512_16_MINMAX(b3v, b4); TT512_16_MINMAX(b4, b5); \
        uint8_t *d2h = d2 + b3; \
        TT512_16_STORE(d2, b0); TT512_16_STORE(d2 + b, b1); TT512_16_STORE(d2 + b2, b2v); \
        TT512_16_STORE(d2h, b3v); TT512_16_STORE(d2h + b, b4); TT512_16_STORE(d2h + b2, b5); \
    } \
}

DEF_TT512_16_R_ST3(tt512_16_r1_st3,  tt512_16_lane_r1)
DEF_TT512_16_R_ST3(tt512_16_r2_st3,  tt512_16_lane_r2)
DEF_TT512_16_R_ST3(tt512_16_r4_st3,  tt512_16_lane_r4)
DEF_TT512_16_R_ST3(tt512_16_r8_st3,  tt512_16_lane_r8)
DEF_TT512_16_R_ST3(tt512_16_r16_st3, tt512_16_lane_r16)
DEF_TT512_16_R_ST6(tt512_16_r1_st6,  tt512_16_lane_r1)
DEF_TT512_16_R_ST6(tt512_16_r2_st6,  tt512_16_lane_r2)
DEF_TT512_16_R_ST6(tt512_16_r4_st6,  tt512_16_lane_r4)
DEF_TT512_16_R_ST6(tt512_16_r8_st6,  tt512_16_lane_r8)
DEF_TT512_16_R_ST6(tt512_16_r16_st6, tt512_16_lane_r16)
#undef DEF_TT512_16_R_ST3
#undef DEF_TT512_16_R_ST6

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

TTSORT_NOINLINE static void tt512_16_vpm_finish_buf_3x(int16_t *x, int16_t *tmp, long long M, int down) {
    tt512_16_vpm_vsort(x, M);
    int ctz = ttsort_ctz64((uint64_t)M);
    if (ctz == 4 || ctz == 5 || ctz == 7 || ctz == 9) {
        long long R = 1LL << (ctz - 1), r = R * 32;
        tt512_16_r1_st6(x, x, R);  for (int i = 0; i < 6; i++) tt512_16_vmerge_up(x + i * r, R);
        tt512_16_r2_st6(x, x, R);  for (int i = 0; i < 6; i++) tt512_16_vmerge_up(x + i * r, R);
        tt512_16_r4_st6(x, x, R);  for (int i = 0; i < 6; i++) tt512_16_vmerge_up(x + i * r, R);
        tt512_16_r8_st6(x, x, R);  for (int i = 0; i < 6; i++) tt512_16_vmerge_up(x + i * r, R);
        tt512_16_r16_st6(x, tmp, R);
        for (int i = 0; i < 6; i++) tt512_16_vmerge_transpose_out(tmp + i * r, x, R, M, i * R, down);
        return;
    }
    long long R = 1LL << ctz, r = R * 32;
    tt512_16_r1_st3(x, x, R);  for (int i = 0; i < 3; i++) tt512_16_vmerge_up(x + i * r, R);
    tt512_16_r2_st3(x, x, R);  for (int i = 0; i < 3; i++) tt512_16_vmerge_up(x + i * r, R);
    tt512_16_r4_st3(x, x, R);  for (int i = 0; i < 3; i++) tt512_16_vmerge_up(x + i * r, R);
    tt512_16_r8_st3(x, x, R);  for (int i = 0; i < 3; i++) tt512_16_vmerge_up(x + i * r, R);
    tt512_16_r16_st3(x, tmp, R);
    for (int i = 0; i < 3; i++) tt512_16_vmerge_transpose_out(tmp + i * r, x, R, M, i * R, down);
}

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void tt512_16_vpm_leaf_small_3x(int16_t *x, long long n, int down) {
    TTSORT_ALIGN64 int16_t tmp[1536];
    tt512_16_vpm_finish_buf_3x(x, tmp, n >> 5, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void tt512_16_vpm_leaf_l1_3x(int16_t *x, long long n, int down) {
    TTSORT_ALIGN64 int16_t tmp[12288];
    tt512_16_vpm_finish_buf_3x(x, tmp, n >> 5, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#ifndef TTSORT_NO_MALLOC
TTSORT_NOINLINE static int tt512_16_vpm_leaf_l2_3x(int16_t *x, long long n, int down) {
    int16_t *tmp = (int16_t *)ttsort_alloc(n, sizeof(int16_t));
    if (!tmp) return 0;
    tt512_16_vpm_finish_buf_3x(x, tmp, n >> 5, down);
    ttsort_free_zero(tmp, (size_t)n * sizeof(int16_t));
    return 1;
}
#endif

static int tt512_16_vpm_sort_3pow2(int16_t *x, long long n, int down) {
    if (n < 768) return 0;
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n <= 1536) { tt512_16_vpm_leaf_small_3x(x, n, down); return 1; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 12288) { tt512_16_vpm_leaf_l1_3x(x, n, down); return 1; }
#endif
#ifndef TTSORT_NO_MALLOC
    if (n <= 393216) return tt512_16_vpm_leaf_l2_3x(x, n, down);
#endif
    return 0;
}

static inline void tt512_16_pad_in(int16_t *buf, const int16_t *x, long long n, long long cap) {
    __m512i inf = _mm512_set1_epi16(INT16_MAX);
    long long k = n & ~31LL;
    for (long long i = 0; i < k; i += 32) TT512_16_STORE(buf + i, TT512_16_LOAD(x + i));
    for (long long i = k; i < cap; i += 32) TT512_16_STORE(buf + i, inf);
    TTSORT_NOVEC
    for (long long i = k; i < n; i++) buf[i] = x[i];
}

static inline void tt512_16_pad_out(int16_t *x, const int16_t *buf, long long n) {
    for (long long i = 0; i + 32 < n; i += 32) TT512_16_STORE(x + i, TT512_16_LOAD(buf + i));
    TT512_16_STORE(x + n - 32, TT512_16_LOAD(buf + n - 32));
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
    if (n < 128) return 0;
    if (n == 128) { tt512_16_sort_128(x, down); return 1; }
    if (n == 256) { tt512_16_sort_256(x, down); return 1; }
    if (n == 512) { tt512_16_sort_512(x, down); return 1; }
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

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void tt512_16_vpm_pad_small(int16_t *x, long long n, long long cap, int is3) {
    TTSORT_ALIGN64 int16_t buf[1536];
    tt512_16_pad_in(buf, x, n, cap);
    if (is3)               tt512_16_vpm_leaf_small_3x(buf, cap, 0);
    else if (cap == 256)   tt512_16_sort_256(buf, 0);
    else if (cap == 512)   tt512_16_sort_512(buf, 0);
    else                   tt512_16_vpm_leaf_small(buf, cap, 0);
    tt512_16_pad_out(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void tt512_16_vpm_pad_l1(int16_t *x, long long n, long long cap, int is3) {
    TTSORT_ALIGN64 int16_t buf[6144];
    tt512_16_pad_in(buf, x, n, cap);
    if (is3) tt512_16_vpm_leaf_l1_3x(buf, cap, 0);
    else     tt512_16_vpm_leaf_l1(buf, cap, 0);
    tt512_16_pad_out(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif

static int tt512_16_vpm_sort_pad(int16_t *x, long long n) {
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n >= 193 && n < 256)  { tt512_16_vpm_pad_small(x, n, 256, 0); return 1; }
    if (n >= 449 && n < 512)  { tt512_16_vpm_pad_small(x, n, 512, 0); return 1; }
    if (n >= 641 && n < 768)  { tt512_16_vpm_pad_small(x, n, 768, 1); return 1; }
    if (n >= 897 && n < 1024) { tt512_16_vpm_pad_small(x, n, 1024, 0); return 1; }
    if (n >= 1345 && n < 1536){ tt512_16_vpm_pad_small(x, n, 1536, 1); return 1; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n >= 1793 && n < 2048){ tt512_16_vpm_pad_l1(x, n, 2048, 0); return 1; }
    if (n >= 2689 && n < 3072){ tt512_16_vpm_pad_l1(x, n, 3072, 1); return 1; }
    if (n >= 3585 && n < 4096){ tt512_16_vpm_pad_l1(x, n, 4096, 0); return 1; }
    if (n >= 5377 && n < 6144){ tt512_16_vpm_pad_l1(x, n, 6144, 1); return 1; }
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
#undef VPM_REGS_32
#undef VPM_NO_REVERSE
#undef TT512_16_TRANSPOSE4X128
#undef TT512_16_UNPACK8
#undef TT512_16_VMERGE8_MM
#undef TT512_16_LOAD
#undef TT512_16_STORE
#undef TT512_16_MINMAX
#endif /* TTSORT_MAX_STACK_BYTES >= 4096 */
