/* 128-bit 8-lane int16 power-of-two VPM-Sort kernel (ARM64 NEON & x86 SSE4.2).
 *
 * Shared between src/ttsort_neon.c, src/ttsort_sse42.c, and SUPERCOP
 * crypto_sort/int16/{ttsortneon,ttsortsse42,ttsortsve}.
 *
 * Required macros before #include:
 *   V128_I16_BACKEND - 4 (NEON) or 5 (SSE4.2)
 * Requires <arm_neon.h> (NEON) or <nmmintrin.h> (SSE4.2) and "ttsort_internal.h".
 */
#if TTSORT_MAX_STACK_BYTES >= 2048

#if V128_I16_BACKEND == 4
#define V16_PFX         ttn16
#define V16_VEC         int16x8_t
#define V16_LOAD(p)     vld1q_s16((const int16_t *)(p))
#define V16_STORE(p, v) vst1q_s16((int16_t *)(p), (v))
#define V16_SET1(x)     vdupq_n_s16(x)
#define V16_MM(a, b) do { \
    int16x8_t v16_lo = vminq_s16((a), (b)); \
    (b) = vmaxq_s16((a), (b)); \
    (a) = v16_lo; \
} while (0)
#define V16_REGS_32     1
#elif V128_I16_BACKEND == 5
#define V16_PFX         tts16
#define V16_VEC         __m128i
#define V16_LOAD(p)     _mm_loadu_si128((const __m128i *)(p))
#define V16_STORE(p, v) _mm_storeu_si128((__m128i *)(p), (v))
#define V16_SET1(x)     _mm_set1_epi16(x)
#define V16_MM(a, b) do { \
    __m128i v16_lo = _mm_min_epi16((a), (b)); \
    (b) = _mm_max_epi16((a), (b)); \
    (a) = v16_lo; \
} while (0)
#else
#error "V128_I16_BACKEND must be 4 (NEON) or 5 (SSE4.2)"
#endif

#define V16_CAT2(a, b) a##_##b
#define V16_CAT(a, b)  V16_CAT2(a, b)
#define V16_FN(name)   V16_CAT(V16_PFX, name)
#if defined(__GNUC__) || defined(__clang__)
#define V16_BARRIER() __asm__ volatile("" ::: "memory")
#else
#define V16_BARRIER() ((void)0)
#endif

#if defined(__GNUC__) || defined(__clang__)
#define V16_AINLINE static inline __attribute__((always_inline))
#else
#define V16_AINLINE static inline
#endif

#define VPM_PFX               V16_PFX
#define VPM_TY                int16_t
#define VPM_VEC               V16_VEC
#define VPM_LOAD              V16_LOAD
#define VPM_STORE             V16_STORE
#define VPM_MM                V16_MM
#define VPM_REV(v)            (v)
#define VPM_LANES             8
#define VPM_EMIT_3X           1
#define VPM_NO_REVERSE        1
#ifdef V16_REGS_32
#define VPM_REGS_32           1
#else
#define VPM_EMIT_VS6          1
#define VPM_EMIT_VMERGE_16    1
#endif
#include "ttsort_vpm.inc"

#if V128_I16_BACKEND == 4

V16_AINLINE int16x8_t V16_FN(rev8)(int16x8_t v) {
    int16x8_t s = vrev64q_s16(v);
    return vextq_s16(s, s, 4);
}

V16_AINLINE void V16_FN(lane_r1)(int16x8_t *vk, int16x8_t *vm) {
    int16x8_t a = *vk, vp = vrev32q_s16(*vm);
    int16x8_t lo = vminq_s16(a, vp), hi = vrev32q_s16(vmaxq_s16(a, vp));
    *vk = vtrn1q_s16(lo, hi);
    *vm = vtrn2q_s16(lo, hi);
}

V16_AINLINE void V16_FN(lane_r2)(int16x8_t *vk, int16x8_t *vm) {
    int16x8_t a = *vk, vp = vrev64q_s16(*vm);
    int16x8_t lo = vminq_s16(a, vp), hi = vmaxq_s16(a, vp);
    int32x4_t lo32 = vreinterpretq_s32_s16(lo);
    int32x4_t hi32 = vrev64q_s32(vreinterpretq_s32_s16(hi));
    int16x8_t nk = vreinterpretq_s16_s32(vtrn1q_s32(lo32, hi32));
    int16x8_t nm = vrev32q_s16(vreinterpretq_s16_s32(vtrn2q_s32(lo32, hi32)));
    int16x8_t pk = vrev32q_s16(nk), pm = vrev32q_s16(nm);
    *vk = vtrn1q_s16(vminq_s16(nk, pk), vmaxq_s16(nk, pk));
    *vm = vtrn1q_s16(vminq_s16(nm, pm), vmaxq_s16(nm, pm));
}

V16_AINLINE void V16_FN(lane_r4)(int16x8_t *vk, int16x8_t *vm) {
    int16x8_t a = *vk, vp = V16_FN(rev8)(*vm);
    int16x8_t lo = vminq_s16(a, vp), hi = vmaxq_s16(a, vp);
    int16x8_t nk = vcombine_s16(vget_low_s16(lo), vget_high_s16(hi));
    int16x8_t nm = vrev64q_s16(vextq_s16(lo, hi, 4));
    int16x8_t pk = vreinterpretq_s16_s32(vrev64q_s32(vreinterpretq_s32_s16(nk)));
    int16x8_t pm = vreinterpretq_s16_s32(vrev64q_s32(vreinterpretq_s32_s16(nm)));
    nk = vreinterpretq_s16_s32(vtrn1q_s32(vreinterpretq_s32_s16(vminq_s16(nk, pk)),
                                          vreinterpretq_s32_s16(vmaxq_s16(nk, pk))));
    nm = vreinterpretq_s16_s32(vtrn1q_s32(vreinterpretq_s32_s16(vminq_s16(nm, pm)),
                                          vreinterpretq_s32_s16(vmaxq_s16(nm, pm))));
    pk = vrev32q_s16(nk); pm = vrev32q_s16(nm);
    *vk = vtrn1q_s16(vminq_s16(nk, pk), vmaxq_s16(nk, pk));
    *vm = vtrn1q_s16(vminq_s16(nm, pm), vmaxq_s16(nm, pm));
}

#define V16_TRANSPOSE8(r0, r1, r2, r3, r4, r5, r6, r7) do { \
    int16x8_t v16_t0 = vzip1q_s16((r0), (r1)), v16_t1 = vzip2q_s16((r0), (r1)); \
    int16x8_t v16_t2 = vzip1q_s16((r2), (r3)), v16_t3 = vzip2q_s16((r2), (r3)); \
    int16x8_t v16_t4 = vzip1q_s16((r4), (r5)), v16_t5 = vzip2q_s16((r4), (r5)); \
    int16x8_t v16_t6 = vzip1q_s16((r6), (r7)), v16_t7 = vzip2q_s16((r6), (r7)); \
    int32x4_t v16_u0 = vzip1q_s32(vreinterpretq_s32_s16(v16_t0), vreinterpretq_s32_s16(v16_t2)); \
    int32x4_t v16_u1 = vzip2q_s32(vreinterpretq_s32_s16(v16_t0), vreinterpretq_s32_s16(v16_t2)); \
    int32x4_t v16_u2 = vzip1q_s32(vreinterpretq_s32_s16(v16_t1), vreinterpretq_s32_s16(v16_t3)); \
    int32x4_t v16_u3 = vzip2q_s32(vreinterpretq_s32_s16(v16_t1), vreinterpretq_s32_s16(v16_t3)); \
    int32x4_t v16_u4 = vzip1q_s32(vreinterpretq_s32_s16(v16_t4), vreinterpretq_s32_s16(v16_t6)); \
    int32x4_t v16_u5 = vzip2q_s32(vreinterpretq_s32_s16(v16_t4), vreinterpretq_s32_s16(v16_t6)); \
    int32x4_t v16_u6 = vzip1q_s32(vreinterpretq_s32_s16(v16_t5), vreinterpretq_s32_s16(v16_t7)); \
    int32x4_t v16_u7 = vzip2q_s32(vreinterpretq_s32_s16(v16_t5), vreinterpretq_s32_s16(v16_t7)); \
    (r0) = vreinterpretq_s16_s64(vzip1q_s64(vreinterpretq_s64_s32(v16_u0), vreinterpretq_s64_s32(v16_u4))); \
    (r1) = vreinterpretq_s16_s64(vzip2q_s64(vreinterpretq_s64_s32(v16_u0), vreinterpretq_s64_s32(v16_u4))); \
    (r2) = vreinterpretq_s16_s64(vzip1q_s64(vreinterpretq_s64_s32(v16_u1), vreinterpretq_s64_s32(v16_u5))); \
    (r3) = vreinterpretq_s16_s64(vzip2q_s64(vreinterpretq_s64_s32(v16_u1), vreinterpretq_s64_s32(v16_u5))); \
    (r4) = vreinterpretq_s16_s64(vzip1q_s64(vreinterpretq_s64_s32(v16_u2), vreinterpretq_s64_s32(v16_u6))); \
    (r5) = vreinterpretq_s16_s64(vzip2q_s64(vreinterpretq_s64_s32(v16_u2), vreinterpretq_s64_s32(v16_u6))); \
    (r6) = vreinterpretq_s16_s64(vzip1q_s64(vreinterpretq_s64_s32(v16_u3), vreinterpretq_s64_s32(v16_u7))); \
    (r7) = vreinterpretq_s16_s64(vzip2q_s64(vreinterpretq_s64_s32(v16_u3), vreinterpretq_s64_s32(v16_u7))); \
} while (0)

#define V16_FINISH_PAIR_STORE(p, a, b, down) do { \
    int16x8_t v16_u0 = vreinterpretq_s16_s64(vzip1q_s64(vreinterpretq_s64_s16(a), vreinterpretq_s64_s16(b))); \
    int16x8_t v16_u1 = vreinterpretq_s16_s64(vzip2q_s64(vreinterpretq_s64_s16(a), vreinterpretq_s64_s16(b))); \
    if (!(down)) { V16_MM(v16_u0, v16_u1); } else { V16_MM(v16_u1, v16_u0); } \
    int16x8_t v16_t0 = vreinterpretq_s16_s32(vuzp1q_s32(vreinterpretq_s32_s16(v16_u0), vreinterpretq_s32_s16(v16_u1))); \
    int16x8_t v16_t1 = vreinterpretq_s16_s32(vuzp2q_s32(vreinterpretq_s32_s16(v16_u0), vreinterpretq_s32_s16(v16_u1))); \
    if (!(down)) { V16_MM(v16_t0, v16_t1); } else { V16_MM(v16_t1, v16_t0); } \
    int16x8_t v16_e = vuzp1q_s16(v16_t0, v16_t1), v16_o = vuzp2q_s16(v16_t0, v16_t1); \
    if (!(down)) { V16_MM(v16_e, v16_o); } else { V16_MM(v16_o, v16_e); } \
    int16x8_t v16_w0 = vzip1q_s16(v16_e, v16_o), v16_w1 = vzip2q_s16(v16_e, v16_o); \
    int64x2_t v16_z0 = vreinterpretq_s64_s32(vzip1q_s32(vreinterpretq_s32_s16(v16_w0), vreinterpretq_s32_s16(v16_w1))); \
    int64x2_t v16_z1 = vreinterpretq_s64_s32(vzip2q_s32(vreinterpretq_s32_s16(v16_w0), vreinterpretq_s32_s16(v16_w1))); \
    int64x2x2_t v16_st = { { v16_z0, v16_z1 } }; \
    vst2q_s64((int64_t *)(p), v16_st); \
} while (0)

#define V16_V_FINISH_PAIR(a, b, down) do { \
    int16x8_t v16_u0 = vreinterpretq_s16_s64(vzip1q_s64(vreinterpretq_s64_s16(a), vreinterpretq_s64_s16(b))); \
    int16x8_t v16_u1 = vreinterpretq_s16_s64(vzip2q_s64(vreinterpretq_s64_s16(a), vreinterpretq_s64_s16(b))); \
    if (!(down)) { V16_MM(v16_u0, v16_u1); } else { V16_MM(v16_u1, v16_u0); } \
    int16x8_t v16_t0 = vreinterpretq_s16_s32(vuzp1q_s32(vreinterpretq_s32_s16(v16_u0), vreinterpretq_s32_s16(v16_u1))); \
    int16x8_t v16_t1 = vreinterpretq_s16_s32(vuzp2q_s32(vreinterpretq_s32_s16(v16_u0), vreinterpretq_s32_s16(v16_u1))); \
    if (!(down)) { V16_MM(v16_t0, v16_t1); } else { V16_MM(v16_t1, v16_t0); } \
    int16x8_t v16_e = vuzp1q_s16(v16_t0, v16_t1), v16_o = vuzp2q_s16(v16_t0, v16_t1); \
    if (!(down)) { V16_MM(v16_e, v16_o); } else { V16_MM(v16_o, v16_e); } \
    int16x8_t v16_w0 = vzip1q_s16(v16_e, v16_o), v16_w1 = vzip2q_s16(v16_e, v16_o); \
    int16x8_t v16_z0 = vreinterpretq_s16_s32(vzip1q_s32(vreinterpretq_s32_s16(v16_w0), vreinterpretq_s32_s16(v16_w1))); \
    int16x8_t v16_z1 = vreinterpretq_s16_s32(vzip2q_s32(vreinterpretq_s32_s16(v16_w0), vreinterpretq_s32_s16(v16_w1))); \
    (a) = vreinterpretq_s16_s64(vzip1q_s64(vreinterpretq_s64_s16(v16_z0), vreinterpretq_s64_s16(v16_z1))); \
    (b) = vreinterpretq_s16_s64(vzip2q_s64(vreinterpretq_s64_s16(v16_z0), vreinterpretq_s64_s16(v16_z1))); \
} while (0)

#else /* V128_I16_BACKEND == 5 (SSE4.2) */

V16_AINLINE __m128i V16_FN(swap1)(__m128i v) {
    return _mm_shufflelo_epi16(_mm_shufflehi_epi16(v, 0xB1), 0xB1);
}

V16_AINLINE __m128i V16_FN(rev4)(__m128i v) {
    return _mm_shufflelo_epi16(_mm_shufflehi_epi16(v, 0x1B), 0x1B);
}

V16_AINLINE __m128i V16_FN(rev8)(__m128i v) {
    const __m128i rev8_b = _mm_setr_epi8(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    return _mm_shuffle_epi8(v, rev8_b);
}

V16_AINLINE void V16_FN(lane_r1)(__m128i *vk, __m128i *vm) {
    __m128i a = *vk, vp = V16_FN(swap1)(*vm);
    __m128i lo = _mm_min_epi16(a, vp), hi = _mm_max_epi16(a, vp);
    *vk = _mm_blend_epi16(lo, hi, 0xAA);
    *vm = V16_FN(swap1)(_mm_blend_epi16(hi, lo, 0xAA));
}

V16_AINLINE void V16_FN(lane_r2)(__m128i *vk, __m128i *vm) {
    __m128i a = *vk, vp = V16_FN(rev4)(*vm);
    __m128i lo = _mm_min_epi16(a, vp), hi = _mm_max_epi16(a, vp);
    __m128i nk = _mm_blend_epi16(lo, hi, 0xCC);
    __m128i nm = V16_FN(rev4)(_mm_blend_epi16(hi, lo, 0xCC));
    __m128i pk = V16_FN(swap1)(nk), pm = V16_FN(swap1)(nm);
    *vk = _mm_blend_epi16(_mm_min_epi16(nk, pk), _mm_max_epi16(nk, pk), 0xAA);
    *vm = _mm_blend_epi16(_mm_min_epi16(nm, pm), _mm_max_epi16(nm, pm), 0xAA);
}

V16_AINLINE void V16_FN(lane_r4)(__m128i *vk, __m128i *vm) {
    const __m128i rev8_b = _mm_setr_epi8(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    __m128i a = *vk, vp = _mm_shuffle_epi8(*vm, rev8_b);
    __m128i lo = _mm_min_epi16(a, vp), hi = _mm_max_epi16(a, vp);
    __m128i nk = _mm_blend_epi16(lo, hi, 0xF0);
    __m128i nm = _mm_shuffle_epi8(_mm_blend_epi16(hi, lo, 0xF0), rev8_b);
    __m128i pk = _mm_shuffle_epi32(nk, 0xB1), pm = _mm_shuffle_epi32(nm, 0xB1);
    nk = _mm_blend_epi16(_mm_min_epi16(nk, pk), _mm_max_epi16(nk, pk), 0xCC);
    nm = _mm_blend_epi16(_mm_min_epi16(nm, pm), _mm_max_epi16(nm, pm), 0xCC);
    pk = V16_FN(swap1)(nk); pm = V16_FN(swap1)(nm);
    *vk = _mm_blend_epi16(_mm_min_epi16(nk, pk), _mm_max_epi16(nk, pk), 0xAA);
    *vm = _mm_blend_epi16(_mm_min_epi16(nm, pm), _mm_max_epi16(nm, pm), 0xAA);
}

#define V16_TRANSPOSE8(r0, r1, r2, r3, r4, r5, r6, r7) do { \
    __m128i v16_t0 = _mm_unpacklo_epi16((r0), (r1)), v16_t1 = _mm_unpackhi_epi16((r0), (r1)); \
    __m128i v16_t2 = _mm_unpacklo_epi16((r2), (r3)), v16_t3 = _mm_unpackhi_epi16((r2), (r3)); \
    __m128i v16_t4 = _mm_unpacklo_epi16((r4), (r5)), v16_t5 = _mm_unpackhi_epi16((r4), (r5)); \
    __m128i v16_t6 = _mm_unpacklo_epi16((r6), (r7)), v16_t7 = _mm_unpackhi_epi16((r6), (r7)); \
    __m128i v16_u0 = _mm_unpacklo_epi32(v16_t0, v16_t2), v16_u1 = _mm_unpackhi_epi32(v16_t0, v16_t2); \
    __m128i v16_u2 = _mm_unpacklo_epi32(v16_t1, v16_t3), v16_u3 = _mm_unpackhi_epi32(v16_t1, v16_t3); \
    __m128i v16_u4 = _mm_unpacklo_epi32(v16_t4, v16_t6), v16_u5 = _mm_unpackhi_epi32(v16_t4, v16_t6); \
    __m128i v16_u6 = _mm_unpacklo_epi32(v16_t5, v16_t7), v16_u7 = _mm_unpackhi_epi32(v16_t5, v16_t7); \
    (r0) = _mm_unpacklo_epi64(v16_u0, v16_u4); (r1) = _mm_unpackhi_epi64(v16_u0, v16_u4); \
    (r2) = _mm_unpacklo_epi64(v16_u1, v16_u5); (r3) = _mm_unpackhi_epi64(v16_u1, v16_u5); \
    (r4) = _mm_unpacklo_epi64(v16_u2, v16_u6); (r5) = _mm_unpackhi_epi64(v16_u2, v16_u6); \
    (r6) = _mm_unpacklo_epi64(v16_u3, v16_u7); (r7) = _mm_unpackhi_epi64(v16_u3, v16_u7); \
} while (0)

#define V16_V_FINISH_PAIR(a, b, down) do { \
    const __m128i v16_shuf = _mm_setr_epi8(0,1,4,5,8,9,12,13, 2,3,6,7,10,11,14,15); \
    __m128i v16_u0 = _mm_unpacklo_epi64((a), (b)), v16_u1 = _mm_unpackhi_epi64((a), (b)); \
    if (!(down)) { V16_MM(v16_u0, v16_u1); } else { V16_MM(v16_u1, v16_u0); } \
    __m128i v16_t0 = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(v16_u0), _mm_castsi128_ps(v16_u1), 0x88)); \
    __m128i v16_t1 = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(v16_u0), _mm_castsi128_ps(v16_u1), 0xDD)); \
    if (!(down)) { V16_MM(v16_t0, v16_t1); } else { V16_MM(v16_t1, v16_t0); } \
    __m128i v16_s0 = _mm_shuffle_epi8(v16_t0, v16_shuf), v16_s1 = _mm_shuffle_epi8(v16_t1, v16_shuf); \
    __m128i v16_e = _mm_unpacklo_epi64(v16_s0, v16_s1), v16_o = _mm_unpackhi_epi64(v16_s0, v16_s1); \
    if (!(down)) { V16_MM(v16_e, v16_o); } else { V16_MM(v16_o, v16_e); } \
    __m128i v16_w0 = _mm_unpacklo_epi16(v16_e, v16_o), v16_w1 = _mm_unpackhi_epi16(v16_e, v16_o); \
    __m128i v16_z0 = _mm_unpacklo_epi32(v16_w0, v16_w1), v16_z1 = _mm_unpackhi_epi32(v16_w0, v16_w1); \
    (a) = _mm_unpacklo_epi64(v16_z0, v16_z1); \
    (b) = _mm_unpackhi_epi64(v16_z0, v16_z1); \
} while (0)

#define V16_FINISH_PAIR_STORE(p, a, b, down) do { \
    V16_V_FINISH_PAIR((a), (b), (down)); \
    V16_STORE((p) + 0, (a)); V16_STORE((p) + 8, (b)); \
} while (0)

#endif /* V128_I16_BACKEND */

#define V16_VMERGE8_MM(r0, r1, r2, r3, r4, r5, r6, r7) do { \
    V16_MM((r0), (r4)); V16_MM((r1), (r5)); V16_MM((r2), (r6)); V16_MM((r3), (r7)); \
    V16_MM((r0), (r2)); V16_MM((r1), (r3)); V16_MM((r4), (r6)); V16_MM((r5), (r7)); \
    V16_MM((r0), (r1)); V16_MM((r2), (r3)); V16_MM((r4), (r5)); V16_MM((r6), (r7)); \
} while (0)

#define V16_SORT64_CORE(x, v0, v1, v2, v3, v4, v5, v6, v7) do { \
    (v0) = V16_LOAD((x) + 0);  (v1) = V16_LOAD((x) + 8); \
    (v2) = V16_LOAD((x) + 16); (v3) = V16_LOAD((x) + 24); \
    (v4) = V16_LOAD((x) + 32); (v5) = V16_LOAD((x) + 40); \
    (v6) = V16_LOAD((x) + 48); (v7) = V16_LOAD((x) + 56); \
    V16_MM(v0, v2); V16_MM(v1, v3); V16_MM(v4, v6); V16_MM(v5, v7); \
    V16_MM(v0, v4); V16_MM(v1, v5); V16_MM(v2, v6); V16_MM(v3, v7); \
    V16_MM(v0, v1); V16_MM(v2, v3); V16_MM(v4, v5); V16_MM(v6, v7); \
    V16_MM(v2, v4); V16_MM(v3, v5); V16_MM(v1, v4); V16_MM(v3, v6); \
    V16_MM(v1, v2); V16_MM(v3, v4); V16_MM(v5, v6); \
    V16_FN(lane_r1)(&(v0), &(v7)); V16_FN(lane_r1)(&(v1), &(v6)); \
    V16_FN(lane_r1)(&(v2), &(v5)); V16_FN(lane_r1)(&(v3), &(v4)); \
    V16_VMERGE8_MM(v0, v1, v2, v3, v4, v5, v6, v7); \
    V16_FN(lane_r2)(&(v0), &(v7)); V16_FN(lane_r2)(&(v1), &(v6)); \
    V16_FN(lane_r2)(&(v2), &(v5)); V16_FN(lane_r2)(&(v3), &(v4)); \
    V16_VMERGE8_MM(v0, v1, v2, v3, v4, v5, v6, v7); \
    V16_FN(lane_r4)(&(v0), &(v7)); V16_FN(lane_r4)(&(v1), &(v6)); \
    V16_FN(lane_r4)(&(v2), &(v5)); V16_FN(lane_r4)(&(v3), &(v4)); \
    V16_VMERGE8_MM(v0, v1, v2, v3, v4, v5, v6, v7); \
    V16_TRANSPOSE8(v0, v1, v2, v3, v4, v5, v6, v7); \
} while (0)

/* Zero-stack, 8-register in-register N=64 int16 VPM-Sort (M=8). */
TTSORT_NOINLINE static void V16_FN(sort_64)(int16_t *x, int down) {
    V16_VEC v0, v1, v2, v3, v4, v5, v6, v7;
    V16_SORT64_CORE(x, v0, v1, v2, v3, v4, v5, v6, v7);
    if (!down) {
        V16_STORE(x + 0,  v0); V16_STORE(x + 8,  v1);
        V16_STORE(x + 16, v2); V16_STORE(x + 24, v3);
        V16_STORE(x + 32, v4); V16_STORE(x + 40, v5);
        V16_STORE(x + 48, v6); V16_STORE(x + 56, v7);
    } else {
        V16_STORE(x + 56, V16_FN(rev8)(v0)); V16_STORE(x + 48, V16_FN(rev8)(v1));
        V16_STORE(x + 40, V16_FN(rev8)(v2)); V16_STORE(x + 32, V16_FN(rev8)(v3));
        V16_STORE(x + 24, V16_FN(rev8)(v4)); V16_STORE(x + 16, V16_FN(rev8)(v5));
        V16_STORE(x + 8,  V16_FN(rev8)(v6)); V16_STORE(x + 0,  V16_FN(rev8)(v7));
    }
}

#ifdef V16_REGS_32
/* Zero-stack, 16-register in-register N=128 int16 VPM-Sort (M=16) for 32-reg NEON. */
TTSORT_UNUSED TTSORT_NOINLINE static void V16_FN(sort_128)(int16_t *x, int down) {
    V16_VEC v0  = V16_LOAD(x + 0),   v1  = V16_LOAD(x + 8);
    V16_VEC v2  = V16_LOAD(x + 16),  v3  = V16_LOAD(x + 24);
    V16_VEC v4  = V16_LOAD(x + 32),  v5  = V16_LOAD(x + 40);
    V16_VEC v6  = V16_LOAD(x + 48),  v7  = V16_LOAD(x + 56);
    V16_VEC v8  = V16_LOAD(x + 64),  v9  = V16_LOAD(x + 72);
    V16_VEC v10 = V16_LOAD(x + 80),  v11 = V16_LOAD(x + 88);
    V16_VEC v12 = V16_LOAD(x + 96),  v13 = V16_LOAD(x + 104);
    V16_VEC v14 = V16_LOAD(x + 112), v15 = V16_LOAD(x + 120);
    /* Vertical Sort_16 across 8 lanes (60 MMs). */
    V16_MM(v0, v13); V16_MM(v1, v12); V16_MM(v2, v15); V16_MM(v3, v14);
    V16_MM(v4, v8);  V16_MM(v5, v6);  V16_MM(v7, v11); V16_MM(v9, v10);
    V16_MM(v0, v5);  V16_MM(v1, v7);  V16_MM(v2, v9);  V16_MM(v3, v4);
    V16_MM(v6, v13); V16_MM(v8, v14); V16_MM(v10, v15); V16_MM(v11, v12);
    V16_MM(v0, v1);  V16_MM(v2, v3);  V16_MM(v4, v5);  V16_MM(v6, v8);
    V16_MM(v7, v9);  V16_MM(v10, v11); V16_MM(v12, v13); V16_MM(v14, v15);
    V16_MM(v0, v2);  V16_MM(v1, v3);  V16_MM(v4, v10); V16_MM(v5, v11);
    V16_MM(v6, v7);  V16_MM(v8, v9);  V16_MM(v12, v14); V16_MM(v13, v15);
    V16_MM(v1, v2);  V16_MM(v3, v12); V16_MM(v4, v6);  V16_MM(v5, v7);
    V16_MM(v8, v10); V16_MM(v9, v11); V16_MM(v13, v14); V16_MM(v1, v4);
    V16_MM(v2, v6);  V16_MM(v5, v8);  V16_MM(v7, v10); V16_MM(v9, v13);
    V16_MM(v11, v14); V16_MM(v2, v4); V16_MM(v3, v6);  V16_MM(v9, v12);
    V16_MM(v11, v13); V16_MM(v3, v5); V16_MM(v6, v8);  V16_MM(v7, v9);
    V16_MM(v10, v12); V16_MM(v3, v4); V16_MM(v5, v6);  V16_MM(v7, v8);
    V16_MM(v9, v10); V16_MM(v11, v12); V16_MM(v6, v7); V16_MM(v8, v9);
    #define V16_S128_ROUND(LFN) do { \
        LFN(&v0, &v15); LFN(&v1, &v14); LFN(&v2, &v13); LFN(&v3, &v12); V16_BARRIER(); \
        LFN(&v4, &v11); LFN(&v5, &v10); LFN(&v6, &v9);  LFN(&v7, &v8);  V16_BARRIER(); \
        V16_MM(v0, v8);  V16_MM(v1, v9);  V16_MM(v2, v10); V16_MM(v3, v11); \
        V16_MM(v4, v12); V16_MM(v5, v13); V16_MM(v6, v14); V16_MM(v7, v15); \
        V16_VMERGE8_MM(v0, v1, v2, v3, v4, v5, v6, v7); \
        V16_VMERGE8_MM(v8, v9, v10, v11, v12, v13, v14, v15); \
    } while (0)
    V16_S128_ROUND(V16_FN(lane_r1));
    V16_BARRIER();
    V16_S128_ROUND(V16_FN(lane_r2));
    V16_BARRIER();
    V16_S128_ROUND(V16_FN(lane_r4));
    V16_BARRIER();
    #undef V16_S128_ROUND
    V16_TRANSPOSE8(v0, v1, v2, v3, v4, v5, v6, v7);
    if (!down) {
        V16_STORE(x + 0,   v0); V16_STORE(x + 16,  v1);
        V16_STORE(x + 32,  v2); V16_STORE(x + 48,  v3);
        V16_STORE(x + 64,  v4); V16_STORE(x + 80,  v5);
        V16_STORE(x + 96,  v6); V16_STORE(x + 112, v7);
        V16_BARRIER();
        V16_TRANSPOSE8(v8, v9, v10, v11, v12, v13, v14, v15);
        V16_STORE(x + 8,   v8);  V16_STORE(x + 24,  v9);
        V16_STORE(x + 40,  v10); V16_STORE(x + 56,  v11);
        V16_STORE(x + 72,  v12); V16_STORE(x + 88,  v13);
        V16_STORE(x + 104, v14); V16_STORE(x + 120, v15);
    } else {
        V16_STORE(x + 120, V16_FN(rev8)(v0)); V16_STORE(x + 104, V16_FN(rev8)(v1));
        V16_STORE(x + 88,  V16_FN(rev8)(v2)); V16_STORE(x + 72,  V16_FN(rev8)(v3));
        V16_STORE(x + 56,  V16_FN(rev8)(v4)); V16_STORE(x + 40,  V16_FN(rev8)(v5));
        V16_STORE(x + 24,  V16_FN(rev8)(v6)); V16_STORE(x + 8,   V16_FN(rev8)(v7));
        V16_BARRIER();
        V16_TRANSPOSE8(v8, v9, v10, v11, v12, v13, v14, v15);
        V16_STORE(x + 112, V16_FN(rev8)(v8));  V16_STORE(x + 96,  V16_FN(rev8)(v9));
        V16_STORE(x + 80,  V16_FN(rev8)(v10)); V16_STORE(x + 64,  V16_FN(rev8)(v11));
        V16_STORE(x + 48,  V16_FN(rev8)(v12)); V16_STORE(x + 32,  V16_FN(rev8)(v13));
        V16_STORE(x + 16,  V16_FN(rev8)(v14)); V16_STORE(x + 0,   V16_FN(rev8)(v15));
    }
}
#endif /* V16_REGS_32 */

TTSORT_NOINLINE static void V16_FN(vmerge8_transpose_out)(const int16_t *src, int16_t *out,
                                                          long long M_tot, long long rb, int down) {
    V16_VEC r0 = V16_LOAD(src + 0),  r1 = V16_LOAD(src + 8);
    V16_VEC r2 = V16_LOAD(src + 16), r3 = V16_LOAD(src + 24);
    V16_VEC r4 = V16_LOAD(src + 32), r5 = V16_LOAD(src + 40);
    V16_VEC r6 = V16_LOAD(src + 48), r7 = V16_LOAD(src + 56);
    V16_VMERGE8_MM(r0, r1, r2, r3, r4, r5, r6, r7);
    V16_TRANSPOSE8(r0, r1, r2, r3, r4, r5, r6, r7);
    if (!down) {
        V16_STORE(out + 0 * M_tot + rb, r0); V16_STORE(out + 1 * M_tot + rb, r1);
        V16_STORE(out + 2 * M_tot + rb, r2); V16_STORE(out + 3 * M_tot + rb, r3);
        V16_STORE(out + 4 * M_tot + rb, r4); V16_STORE(out + 5 * M_tot + rb, r5);
        V16_STORE(out + 6 * M_tot + rb, r6); V16_STORE(out + 7 * M_tot + rb, r7);
    } else {
        long long dr = M_tot - 8 - rb;
        V16_STORE(out + 7 * M_tot + dr, V16_FN(rev8)(r0));
        V16_STORE(out + 6 * M_tot + dr, V16_FN(rev8)(r1));
        V16_STORE(out + 5 * M_tot + dr, V16_FN(rev8)(r2));
        V16_STORE(out + 4 * M_tot + dr, V16_FN(rev8)(r3));
        V16_STORE(out + 3 * M_tot + dr, V16_FN(rev8)(r4));
        V16_STORE(out + 2 * M_tot + dr, V16_FN(rev8)(r5));
        V16_STORE(out + 1 * M_tot + dr, V16_FN(rev8)(r6));
        V16_STORE(out + 0 * M_tot + dr, V16_FN(rev8)(r7));
    }
}

#ifdef V16_REGS_32
/* Single-pass 16-register M=16 vertical merge + 2x 8x8 transpose-out for 32-reg NEON. */
TTSORT_NOINLINE static void V16_FN(vmerge16_transpose_out)(const int16_t *src, int16_t *out,
                                                           long long M_tot, long long rb, int down) {
    V16_VEC r0  = V16_LOAD(src + 0),   r1  = V16_LOAD(src + 8);
    V16_VEC r2  = V16_LOAD(src + 16),  r3  = V16_LOAD(src + 24);
    V16_VEC r4  = V16_LOAD(src + 32),  r5  = V16_LOAD(src + 40);
    V16_VEC r6  = V16_LOAD(src + 48),  r7  = V16_LOAD(src + 56);
    V16_VEC r8  = V16_LOAD(src + 64),  r9  = V16_LOAD(src + 72);
    V16_VEC r10 = V16_LOAD(src + 80),  r11 = V16_LOAD(src + 88);
    V16_VEC r12 = V16_LOAD(src + 96),  r13 = V16_LOAD(src + 104);
    V16_VEC r14 = V16_LOAD(src + 112), r15 = V16_LOAD(src + 120);
    V16_MM(r0, r8);  V16_MM(r1, r9);  V16_MM(r2, r10); V16_MM(r3, r11);
    V16_MM(r4, r12); V16_MM(r5, r13); V16_MM(r6, r14); V16_MM(r7, r15);
    V16_VMERGE8_MM(r0, r1, r2, r3, r4, r5, r6, r7);
    V16_VMERGE8_MM(r8, r9, r10, r11, r12, r13, r14, r15);
    V16_BARRIER();
    V16_TRANSPOSE8(r0, r1, r2, r3, r4, r5, r6, r7);
    if (!down) {
        V16_STORE(out + 0 * M_tot + rb, r0); V16_STORE(out + 1 * M_tot + rb, r1);
        V16_STORE(out + 2 * M_tot + rb, r2); V16_STORE(out + 3 * M_tot + rb, r3);
        V16_STORE(out + 4 * M_tot + rb, r4); V16_STORE(out + 5 * M_tot + rb, r5);
        V16_STORE(out + 6 * M_tot + rb, r6); V16_STORE(out + 7 * M_tot + rb, r7);
    } else {
        long long dr = M_tot - 8 - rb;
        V16_STORE(out + 7 * M_tot + dr, V16_FN(rev8)(r0));
        V16_STORE(out + 6 * M_tot + dr, V16_FN(rev8)(r1));
        V16_STORE(out + 5 * M_tot + dr, V16_FN(rev8)(r2));
        V16_STORE(out + 4 * M_tot + dr, V16_FN(rev8)(r3));
        V16_STORE(out + 3 * M_tot + dr, V16_FN(rev8)(r4));
        V16_STORE(out + 2 * M_tot + dr, V16_FN(rev8)(r5));
        V16_STORE(out + 1 * M_tot + dr, V16_FN(rev8)(r6));
        V16_STORE(out + 0 * M_tot + dr, V16_FN(rev8)(r7));
    }
    V16_BARRIER();
    V16_TRANSPOSE8(r8, r9, r10, r11, r12, r13, r14, r15);
    if (!down) {
        V16_STORE(out + 0 * M_tot + rb + 8, r8);  V16_STORE(out + 1 * M_tot + rb + 8, r9);
        V16_STORE(out + 2 * M_tot + rb + 8, r10); V16_STORE(out + 3 * M_tot + rb + 8, r11);
        V16_STORE(out + 4 * M_tot + rb + 8, r12); V16_STORE(out + 5 * M_tot + rb + 8, r13);
        V16_STORE(out + 6 * M_tot + rb + 8, r14); V16_STORE(out + 7 * M_tot + rb + 8, r15);
    } else {
        long long dr = M_tot - 16 - rb;
        V16_STORE(out + 7 * M_tot + dr, V16_FN(rev8)(r8));
        V16_STORE(out + 6 * M_tot + dr, V16_FN(rev8)(r9));
        V16_STORE(out + 5 * M_tot + dr, V16_FN(rev8)(r10));
        V16_STORE(out + 4 * M_tot + dr, V16_FN(rev8)(r11));
        V16_STORE(out + 3 * M_tot + dr, V16_FN(rev8)(r12));
        V16_STORE(out + 2 * M_tot + dr, V16_FN(rev8)(r13));
        V16_STORE(out + 1 * M_tot + dr, V16_FN(rev8)(r14));
        V16_STORE(out + 0 * M_tot + dr, V16_FN(rev8)(r15));
    }
}
#endif

static void V16_FN(vmerge_transpose)(int16_t *tmp, int16_t *out, long long M,
                                     long long M_tot, long long rb, int down) {
    if (M == 8) { V16_FN(vmerge8_transpose_out)(tmp, out, M_tot, rb, down); return; }
#ifdef V16_REGS_32
    if (M == 16) { V16_FN(vmerge16_transpose_out)(tmp, out, M_tot, rb, down); return; }
    if (M == 32) {
        for (int i = 0; i < 128; i += 8) {
            V16_VEC a = V16_LOAD(tmp + i), b = V16_LOAD(tmp + 128 + i);
            V16_MM(a, b);
            V16_STORE(tmp + i, a); V16_STORE(tmp + 128 + i, b);
        }
        V16_FN(vmerge16_transpose_out)(tmp, out, M_tot, rb, down);
        V16_FN(vmerge16_transpose_out)(tmp + 128, out, M_tot, rb + 16, down);
        return;
    }
    if (M == 64) {
        for (int i = 0; i < 128; i += 8) {
            V16_VEC a0 = V16_LOAD(tmp + i),       a1 = V16_LOAD(tmp + 128 + i);
            V16_VEC a2 = V16_LOAD(tmp + 256 + i), a3 = V16_LOAD(tmp + 384 + i);
            V16_MM(a0, a2); V16_MM(a1, a3); V16_MM(a0, a1); V16_MM(a2, a3);
            V16_STORE(tmp + i, a0);       V16_STORE(tmp + 128 + i, a1);
            V16_STORE(tmp + 256 + i, a2); V16_STORE(tmp + 384 + i, a3);
        }
        for (int i = 0; i < 4; i++)
            V16_FN(vmerge16_transpose_out)(tmp + 128 * i, out, M_tot, rb + 16 * i, down);
        return;
    }
#else
    if (M == 16) {
        for (int i = 0; i < 64; i += 8) {
            V16_VEC a = V16_LOAD(tmp + i), b = V16_LOAD(tmp + 64 + i);
            V16_MM(a, b);
            V16_STORE(tmp + i, a); V16_STORE(tmp + 64 + i, b);
        }
        V16_FN(vmerge8_transpose_out)(tmp, out, M_tot, rb, down);
        V16_FN(vmerge8_transpose_out)(tmp + 64, out, M_tot, rb + 8, down);
        return;
    }
    if (M == 32) {
        for (int i = 0; i < 64; i += 8) {
            V16_VEC a0 = V16_LOAD(tmp + i),       a1 = V16_LOAD(tmp + 64 + i);
            V16_VEC a2 = V16_LOAD(tmp + 128 + i), a3 = V16_LOAD(tmp + 192 + i);
            V16_MM(a0, a2); V16_MM(a1, a3); V16_MM(a0, a1); V16_MM(a2, a3);
            V16_STORE(tmp + i, a0);       V16_STORE(tmp + 64 + i, a1);
            V16_STORE(tmp + 128 + i, a2); V16_STORE(tmp + 192 + i, a3);
        }
        for (int i = 0; i < 4; i++)
            V16_FN(vmerge8_transpose_out)(tmp + 64 * i, out, M_tot, rb + 8 * i, down);
        return;
    }
#endif
    if (M >= 2048) {
        long long Q = M >> 2, q = Q * 8;
        for (long long i = 0; i < q; i += 8) {
            V16_VEC a0 = V16_LOAD(tmp + i),         a1 = V16_LOAD(tmp + q + i);
            V16_VEC a2 = V16_LOAD(tmp + 2 * q + i), a3 = V16_LOAD(tmp + 3 * q + i);
            V16_MM(a0, a2); V16_MM(a1, a3); V16_MM(a0, a1); V16_MM(a2, a3);
            V16_STORE(tmp + i, a0);         V16_STORE(tmp + q + i, a1);
            V16_STORE(tmp + 2 * q + i, a2); V16_STORE(tmp + 3 * q + i, a3);
        }
        for (int i = 0; i < 4; i++)
            V16_FN(vmerge_transpose)(tmp + q * i, out, Q, M_tot, rb + Q * i, down);
        return;
    }
    long long P = M >> 3, p = P * 8;
    for (long long i = 0; i < p; i += 8) {
        V16_VEC x0 = V16_LOAD(tmp + i),         x1 = V16_LOAD(tmp + p + i);
        V16_VEC x2 = V16_LOAD(tmp + 2 * p + i), x3 = V16_LOAD(tmp + 3 * p + i);
        V16_VEC x4 = V16_LOAD(tmp + 4 * p + i), x5 = V16_LOAD(tmp + 5 * p + i);
        V16_VEC x6 = V16_LOAD(tmp + 6 * p + i), x7 = V16_LOAD(tmp + 7 * p + i);
        V16_VMERGE8_MM(x0, x1, x2, x3, x4, x5, x6, x7);
        V16_STORE(tmp + i, x0);         V16_STORE(tmp + p + i, x1);
        V16_STORE(tmp + 2 * p + i, x2); V16_STORE(tmp + 3 * p + i, x3);
        V16_STORE(tmp + 4 * p + i, x4); V16_STORE(tmp + 5 * p + i, x5);
        V16_STORE(tmp + 6 * p + i, x6); V16_STORE(tmp + 7 * p + i, x7);
    }
    for (int i = 0; i < 8; i++)
        V16_FN(vmerge_transpose)(tmp + p * i, out, P, M_tot, rb + P * i, down);
}

#define DEF_V16_R_1ST2(NAME, LFN) \
TTSORT_NOINLINE static void NAME(int16_t *src, int16_t *dst, long long M) { \
    long long H = M >> 1, h = H * 8; \
    for (long long i = 0; i < (H >> 1); i++) { \
        long long o1 = i * 8, o2 = (H - 1 - i) * 8; \
        V16_VEC a0 = V16_LOAD(src + o1), b1 = V16_LOAD(src + h + o2); LFN(&a0, &b1); \
        V16_VEC b0 = V16_LOAD(src + o2), a1 = V16_LOAD(src + h + o1); LFN(&b0, &a1); \
        V16_MM(a0, a1); V16_MM(b0, b1); \
        V16_STORE(dst + o1, a0); V16_STORE(dst + h + o1, a1); \
        V16_STORE(dst + o2, b0); V16_STORE(dst + h + o2, b1); \
    } \
}
#define DEF_V16_R_2ST4(NAME, LFN) \
TTSORT_NOINLINE static void NAME(int16_t *src, int16_t *dst, long long M) { \
    long long Q = M >> 2, q = Q * 8; \
    for (long long i = 0; i < (Q >> 1); i++) { \
        long long o1 = i * 8, o2 = (Q - 1 - i) * 8; \
        V16_VEC a0 = V16_LOAD(src + 0 * q + o1), b3 = V16_LOAD(src + 3 * q + o2); LFN(&a0, &b3); \
        V16_VEC a1 = V16_LOAD(src + 1 * q + o1), b2 = V16_LOAD(src + 2 * q + o2); LFN(&a1, &b2); \
        V16_VEC b0 = V16_LOAD(src + 0 * q + o2), a3 = V16_LOAD(src + 3 * q + o1); LFN(&b0, &a3); \
        V16_VEC b1 = V16_LOAD(src + 1 * q + o2), a2 = V16_LOAD(src + 2 * q + o1); LFN(&b1, &a2); \
        V16_MM(a0, a2); V16_MM(a1, a3); V16_MM(a0, a1); V16_MM(a2, a3); \
        V16_STORE(dst + 0 * q + o1, a0); V16_STORE(dst + 1 * q + o1, a1); \
        V16_STORE(dst + 2 * q + o1, a2); V16_STORE(dst + 3 * q + o1, a3); \
        V16_MM(b0, b2); V16_MM(b1, b3); V16_MM(b0, b1); V16_MM(b2, b3); \
        V16_STORE(dst + 0 * q + o2, b0); V16_STORE(dst + 1 * q + o2, b1); \
        V16_STORE(dst + 2 * q + o2, b2); V16_STORE(dst + 3 * q + o2, b3); \
    } \
}
DEF_V16_R_1ST2(V16_FN(r1_1st2), V16_FN(lane_r1))
DEF_V16_R_1ST2(V16_FN(r2_1st2), V16_FN(lane_r2))
DEF_V16_R_1ST2(V16_FN(r4_1st2), V16_FN(lane_r4))
DEF_V16_R_2ST4(V16_FN(r1_2st4), V16_FN(lane_r1))
DEF_V16_R_2ST4(V16_FN(r2_2st4), V16_FN(lane_r2))
DEF_V16_R_2ST4(V16_FN(r4_2st4), V16_FN(lane_r4))
#define DEF_V16_R_ST3(NAME, LFN) \
TTSORT_NOINLINE static void NAME(int16_t *src, int16_t *dst, long long Q) { \
    long long q = Q * 8; \
    for (long long i = 0; i < (Q >> 1); i++) { \
        long long o1 = i * 8, o2 = (Q - 1 - i) * 8; \
        V16_VEC a0 = V16_LOAD(src + 0 * q + o1), b2 = V16_LOAD(src + 2 * q + o2); LFN(&a0, &b2); \
        V16_VEC a1 = V16_LOAD(src + 1 * q + o1), b1 = V16_LOAD(src + 1 * q + o2); LFN(&a1, &b1); \
        V16_VEC b0 = V16_LOAD(src + 0 * q + o2), a2 = V16_LOAD(src + 2 * q + o1); LFN(&b0, &a2); \
        V16_MM(a0, a2); V16_MM(a0, a1); V16_MM(a1, a2); \
        V16_STORE(dst + 0 * q + o1, a0); V16_STORE(dst + 1 * q + o1, a1); V16_STORE(dst + 2 * q + o1, a2); \
        V16_MM(b0, b2); V16_MM(b0, b1); V16_MM(b1, b2); \
        V16_STORE(dst + 0 * q + o2, b0); V16_STORE(dst + 1 * q + o2, b1); V16_STORE(dst + 2 * q + o2, b2); \
    } \
}
DEF_V16_R_ST3(V16_FN(r1_st3), V16_FN(lane_r1))
DEF_V16_R_ST3(V16_FN(r2_st3), V16_FN(lane_r2))
DEF_V16_R_ST3(V16_FN(r4_st3), V16_FN(lane_r4))
#ifdef V16_REGS_32
#define DEF_V16_R_3ST8(NAME, LFN) \
TTSORT_NOINLINE static void NAME(int16_t *src, int16_t *dst, long long M) { \
    long long P = M >> 3, p = P * 8; \
    for (long long i = 0; i < (P >> 1); i++) { \
        long long o1 = i * 8, o2 = (P - 1 - i) * 8; \
        V16_VEC a0 = V16_LOAD(src + 0 * p + o1), b7 = V16_LOAD(src + 7 * p + o2); LFN(&a0, &b7); \
        V16_VEC a1 = V16_LOAD(src + 1 * p + o1), b6 = V16_LOAD(src + 6 * p + o2); LFN(&a1, &b6); \
        V16_VEC a2 = V16_LOAD(src + 2 * p + o1), b5 = V16_LOAD(src + 5 * p + o2); LFN(&a2, &b5); \
        V16_VEC a3 = V16_LOAD(src + 3 * p + o1), b4 = V16_LOAD(src + 4 * p + o2); LFN(&a3, &b4); \
        V16_STORE(dst + 7 * p + o2, b7); V16_STORE(dst + 6 * p + o2, b6); \
        V16_STORE(dst + 5 * p + o2, b5); V16_STORE(dst + 4 * p + o2, b4); \
        V16_BARRIER(); \
        V16_VEC b0 = V16_LOAD(src + 0 * p + o2), a7 = V16_LOAD(src + 7 * p + o1); LFN(&b0, &a7); \
        V16_VEC b1 = V16_LOAD(src + 1 * p + o2), a6 = V16_LOAD(src + 6 * p + o1); LFN(&b1, &a6); \
        V16_VEC b2 = V16_LOAD(src + 2 * p + o2), a5 = V16_LOAD(src + 5 * p + o1); LFN(&b2, &a5); \
        V16_VEC b3 = V16_LOAD(src + 3 * p + o2), a4 = V16_LOAD(src + 4 * p + o1); LFN(&b3, &a4); \
        V16_STORE(dst + 0 * p + o2, b0); V16_STORE(dst + 1 * p + o2, b1); \
        V16_STORE(dst + 2 * p + o2, b2); V16_STORE(dst + 3 * p + o2, b3); \
        V16_BARRIER(); \
        V16_VMERGE8_MM(a0, a1, a2, a3, a4, a5, a6, a7); \
        V16_STORE(dst + 0 * p + o1, a0); V16_STORE(dst + 1 * p + o1, a1); \
        V16_STORE(dst + 2 * p + o1, a2); V16_STORE(dst + 3 * p + o1, a3); \
        V16_STORE(dst + 4 * p + o1, a4); V16_STORE(dst + 5 * p + o1, a5); \
        V16_STORE(dst + 6 * p + o1, a6); V16_STORE(dst + 7 * p + o1, a7); \
        V16_BARRIER(); \
        b0 = V16_LOAD(dst + 0 * p + o2); b1 = V16_LOAD(dst + 1 * p + o2); \
        b2 = V16_LOAD(dst + 2 * p + o2); b3 = V16_LOAD(dst + 3 * p + o2); \
        b4 = V16_LOAD(dst + 4 * p + o2); b5 = V16_LOAD(dst + 5 * p + o2); \
        b6 = V16_LOAD(dst + 6 * p + o2); b7 = V16_LOAD(dst + 7 * p + o2); \
        V16_VMERGE8_MM(b0, b1, b2, b3, b4, b5, b6, b7); \
        V16_STORE(dst + 0 * p + o2, b0); V16_STORE(dst + 1 * p + o2, b1); \
        V16_STORE(dst + 2 * p + o2, b2); V16_STORE(dst + 3 * p + o2, b3); \
        V16_STORE(dst + 4 * p + o2, b4); V16_STORE(dst + 5 * p + o2, b5); \
        V16_STORE(dst + 6 * p + o2, b6); V16_STORE(dst + 7 * p + o2, b7); \
    } \
}

#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#define V16_PIN_PTRS(a, b, c, d) __asm__("" : "+r"(a), "+r"(b), "+r"(c), "+r"(d))
#define V16_PIN_VEC(v)           __asm__("" : "+w"(v))
#else
#define V16_PIN_PTRS(a, b, c, d) ((void)0)
#define V16_PIN_VEC(v)           ((void)0)
#endif

#define DEF_V16_R_4ST16(NAME, LFN) \
TTSORT_NOINLINE static void NAME(int16_t *src, int16_t *dst, long long M) { \
    long long P = M >> 4, p = P * 8; \
    for (long long i = 0; i < (P >> 1); i++) { \
        long long o1 = i * 8, o2 = (P - 1 - i) * 8; \
        const int16_t *s1 = src + o1, *s2 = src + o2; \
        int16_t *d1 = dst + o1, *d2 = dst + o2; \
        V16_PIN_PTRS(s1, s2, d1, d2); \
        V16_VEC a0  = V16_LOAD(s1 + 0 * p),  t = V16_LOAD(s2 + 15 * p); LFN(&a0,  &t); V16_PIN_VEC(a0);  V16_STORE(d2 + 15 * p, t); \
        V16_VEC a1  = V16_LOAD(s1 + 1 * p);  t = V16_LOAD(s2 + 14 * p); LFN(&a1,  &t); V16_PIN_VEC(a1);  V16_STORE(d2 + 14 * p, t); \
        V16_VEC a2  = V16_LOAD(s1 + 2 * p);  t = V16_LOAD(s2 + 13 * p); LFN(&a2,  &t); V16_PIN_VEC(a2);  V16_STORE(d2 + 13 * p, t); \
        V16_VEC a3  = V16_LOAD(s1 + 3 * p);  t = V16_LOAD(s2 + 12 * p); LFN(&a3,  &t); V16_PIN_VEC(a3);  V16_STORE(d2 + 12 * p, t); V16_BARRIER(); \
        V16_VEC a4  = V16_LOAD(s1 + 4 * p);  t = V16_LOAD(s2 + 11 * p); LFN(&a4,  &t); V16_PIN_VEC(a4);  V16_STORE(d2 + 11 * p, t); \
        V16_VEC a5  = V16_LOAD(s1 + 5 * p);  t = V16_LOAD(s2 + 10 * p); LFN(&a5,  &t); V16_PIN_VEC(a5);  V16_STORE(d2 + 10 * p, t); \
        V16_VEC a6  = V16_LOAD(s1 + 6 * p);  t = V16_LOAD(s2 + 9 * p);  LFN(&a6,  &t); V16_PIN_VEC(a6);  V16_STORE(d2 + 9 * p,  t); \
        V16_VEC a7  = V16_LOAD(s1 + 7 * p);  t = V16_LOAD(s2 + 8 * p);  LFN(&a7,  &t); V16_PIN_VEC(a7);  V16_STORE(d2 + 8 * p,  t); V16_BARRIER(); \
        V16_VEC a15 = V16_LOAD(s1 + 15 * p); t = V16_LOAD(s2 + 0 * p);  LFN(&t, &a15); V16_PIN_VEC(a15); V16_STORE(d2 + 0 * p,  t); \
        V16_VEC a14 = V16_LOAD(s1 + 14 * p); t = V16_LOAD(s2 + 1 * p);  LFN(&t, &a14); V16_PIN_VEC(a14); V16_STORE(d2 + 1 * p,  t); \
        V16_VEC a13 = V16_LOAD(s1 + 13 * p); t = V16_LOAD(s2 + 2 * p);  LFN(&t, &a13); V16_PIN_VEC(a13); V16_STORE(d2 + 2 * p,  t); \
        V16_VEC a12 = V16_LOAD(s1 + 12 * p); t = V16_LOAD(s2 + 3 * p);  LFN(&t, &a12); V16_PIN_VEC(a12); V16_STORE(d2 + 3 * p,  t); V16_BARRIER(); \
        V16_VEC a11 = V16_LOAD(s1 + 11 * p); t = V16_LOAD(s2 + 4 * p);  LFN(&t, &a11); V16_PIN_VEC(a11); V16_STORE(d2 + 4 * p,  t); \
        V16_VEC a10 = V16_LOAD(s1 + 10 * p); t = V16_LOAD(s2 + 5 * p);  LFN(&t, &a10); V16_PIN_VEC(a10); V16_STORE(d2 + 5 * p,  t); \
        V16_VEC a9  = V16_LOAD(s1 + 9 * p);  t = V16_LOAD(s2 + 6 * p);  LFN(&t, &a9);  V16_PIN_VEC(a9);  V16_STORE(d2 + 6 * p,  t); \
        V16_VEC a8  = V16_LOAD(s1 + 8 * p);  t = V16_LOAD(s2 + 7 * p);  LFN(&t, &a8);  V16_PIN_VEC(a8);  V16_STORE(d2 + 7 * p,  t); \
        V16_BARRIER(); \
        V16_MM(a0, a8);  V16_MM(a1, a9);  V16_MM(a2, a10); V16_MM(a3, a11); \
        V16_MM(a4, a12); V16_MM(a5, a13); V16_MM(a6, a14); V16_MM(a7, a15); \
        V16_VMERGE8_MM(a0, a1, a2, a3, a4, a5, a6, a7); \
        V16_VMERGE8_MM(a8, a9, a10, a11, a12, a13, a14, a15); \
        V16_STORE(d1 + 0 * p, a0);   V16_STORE(d1 + 1 * p, a1); \
        V16_STORE(d1 + 2 * p, a2);   V16_STORE(d1 + 3 * p, a3); \
        V16_STORE(d1 + 4 * p, a4);   V16_STORE(d1 + 5 * p, a5); \
        V16_STORE(d1 + 6 * p, a6);   V16_STORE(d1 + 7 * p, a7); \
        V16_STORE(d1 + 8 * p, a8);   V16_STORE(d1 + 9 * p, a9); \
        V16_STORE(d1 + 10 * p, a10); V16_STORE(d1 + 11 * p, a11); \
        V16_STORE(d1 + 12 * p, a12); V16_STORE(d1 + 13 * p, a13); \
        V16_STORE(d1 + 14 * p, a14); V16_STORE(d1 + 15 * p, a15); \
        V16_BARRIER(); \
        a0  = V16_LOAD(d2 + 0 * p);  a1  = V16_LOAD(d2 + 1 * p); \
        a2  = V16_LOAD(d2 + 2 * p);  a3  = V16_LOAD(d2 + 3 * p); \
        a4  = V16_LOAD(d2 + 4 * p);  a5  = V16_LOAD(d2 + 5 * p); \
        a6  = V16_LOAD(d2 + 6 * p);  a7  = V16_LOAD(d2 + 7 * p); \
        a8  = V16_LOAD(d2 + 8 * p);  a9  = V16_LOAD(d2 + 9 * p); \
        a10 = V16_LOAD(d2 + 10 * p); a11 = V16_LOAD(d2 + 11 * p); \
        a12 = V16_LOAD(d2 + 12 * p); a13 = V16_LOAD(d2 + 13 * p); \
        a14 = V16_LOAD(d2 + 14 * p); a15 = V16_LOAD(d2 + 15 * p); \
        V16_MM(a0, a8);  V16_MM(a1, a9);  V16_MM(a2, a10); V16_MM(a3, a11); \
        V16_MM(a4, a12); V16_MM(a5, a13); V16_MM(a6, a14); V16_MM(a7, a15); \
        V16_VMERGE8_MM(a0, a1, a2, a3, a4, a5, a6, a7); \
        V16_VMERGE8_MM(a8, a9, a10, a11, a12, a13, a14, a15); \
        V16_STORE(d2 + 0 * p, a0);   V16_STORE(d2 + 1 * p, a1); \
        V16_STORE(d2 + 2 * p, a2);   V16_STORE(d2 + 3 * p, a3); \
        V16_STORE(d2 + 4 * p, a4);   V16_STORE(d2 + 5 * p, a5); \
        V16_STORE(d2 + 6 * p, a6);   V16_STORE(d2 + 7 * p, a7); \
        V16_STORE(d2 + 8 * p, a8);   V16_STORE(d2 + 9 * p, a9); \
        V16_STORE(d2 + 10 * p, a10); V16_STORE(d2 + 11 * p, a11); \
        V16_STORE(d2 + 12 * p, a12); V16_STORE(d2 + 13 * p, a13); \
        V16_STORE(d2 + 14 * p, a14); V16_STORE(d2 + 15 * p, a15); \
    } \
}

#define DEF_V16_R_ST6(NAME, LFN) \
TTSORT_NOINLINE static void NAME(int16_t *src, int16_t *dst, long long R) { \
    long long r = R * 8; \
    for (long long i = 0; i < (R >> 1); i++) { \
        long long o1 = i * 8, o2 = (R - 1 - i) * 8; \
        V16_VEC a0 = V16_LOAD(src + 0 * r + o1), b5 = V16_LOAD(src + 5 * r + o2); LFN(&a0, &b5); \
        V16_VEC a1 = V16_LOAD(src + 1 * r + o1), b4 = V16_LOAD(src + 4 * r + o2); LFN(&a1, &b4); \
        V16_VEC a2 = V16_LOAD(src + 2 * r + o1), b3 = V16_LOAD(src + 3 * r + o2); LFN(&a2, &b3); \
        V16_VEC b0 = V16_LOAD(src + 0 * r + o2), a5 = V16_LOAD(src + 5 * r + o1); LFN(&b0, &a5); \
        V16_VEC b1 = V16_LOAD(src + 1 * r + o2), a4 = V16_LOAD(src + 4 * r + o1); LFN(&b1, &a4); \
        V16_VEC b2 = V16_LOAD(src + 2 * r + o2), a3 = V16_LOAD(src + 3 * r + o1); LFN(&b2, &a3); \
        V16_MM(a0, a3); V16_MM(a1, a4); V16_MM(a2, a5); \
        V16_MM(a0, a2); V16_MM(a0, a1); V16_MM(a1, a2); \
        V16_MM(a3, a5); V16_MM(a3, a4); V16_MM(a4, a5); \
        V16_STORE(dst + 0 * r + o1, a0); V16_STORE(dst + 1 * r + o1, a1); V16_STORE(dst + 2 * r + o1, a2); \
        V16_STORE(dst + 3 * r + o1, a3); V16_STORE(dst + 4 * r + o1, a4); V16_STORE(dst + 5 * r + o1, a5); \
        V16_MM(b0, b3); V16_MM(b1, b4); V16_MM(b2, b5); \
        V16_MM(b0, b2); V16_MM(b0, b1); V16_MM(b1, b2); \
        V16_MM(b3, b5); V16_MM(b3, b4); V16_MM(b4, b5); \
        V16_STORE(dst + 0 * r + o2, b0); V16_STORE(dst + 1 * r + o2, b1); V16_STORE(dst + 2 * r + o2, b2); \
        V16_STORE(dst + 3 * r + o2, b3); V16_STORE(dst + 4 * r + o2, b4); V16_STORE(dst + 5 * r + o2, b5); \
    } \
}

#define DEF_V16_R_ST12(NAME, LFN) \
TTSORT_NOINLINE static void NAME(int16_t *src, int16_t *dst, long long S) { \
    long long s = S * 8; \
    for (long long i = 0; i < (S >> 1); i++) { \
        long long o1 = i * 8, o2 = (S - 1 - i) * 8; \
        V16_VEC a0  = V16_LOAD(src + 0 * s + o1),  t = V16_LOAD(src + 11 * s + o2); LFN(&a0,  &t); V16_STORE(dst + 11 * s + o2, t); \
        V16_VEC a1  = V16_LOAD(src + 1 * s + o1);  t = V16_LOAD(src + 10 * s + o2); LFN(&a1,  &t); V16_STORE(dst + 10 * s + o2, t); \
        V16_VEC a2  = V16_LOAD(src + 2 * s + o1);  t = V16_LOAD(src + 9 * s + o2);  LFN(&a2,  &t); V16_STORE(dst + 9 * s + o2,  t); \
        V16_VEC a3  = V16_LOAD(src + 3 * s + o1);  t = V16_LOAD(src + 8 * s + o2);  LFN(&a3,  &t); V16_STORE(dst + 8 * s + o2,  t); \
        V16_VEC a4  = V16_LOAD(src + 4 * s + o1);  t = V16_LOAD(src + 7 * s + o2);  LFN(&a4,  &t); V16_STORE(dst + 7 * s + o2,  t); \
        V16_VEC a5  = V16_LOAD(src + 5 * s + o1);  t = V16_LOAD(src + 6 * s + o2);  LFN(&a5,  &t); V16_STORE(dst + 6 * s + o2,  t); \
        V16_VEC a11 = V16_LOAD(src + 11 * s + o1); t = V16_LOAD(src + 0 * s + o2);  LFN(&t, &a11); V16_STORE(dst + 0 * s + o2,  t); \
        V16_VEC a10 = V16_LOAD(src + 10 * s + o1); t = V16_LOAD(src + 1 * s + o2);  LFN(&t, &a10); V16_STORE(dst + 1 * s + o2,  t); \
        V16_VEC a9  = V16_LOAD(src + 9 * s + o1);  t = V16_LOAD(src + 2 * s + o2);  LFN(&t, &a9);  V16_STORE(dst + 2 * s + o2,  t); \
        V16_VEC a8  = V16_LOAD(src + 8 * s + o1);  t = V16_LOAD(src + 3 * s + o2);  LFN(&t, &a8);  V16_STORE(dst + 3 * s + o2,  t); \
        V16_VEC a7  = V16_LOAD(src + 7 * s + o1);  t = V16_LOAD(src + 4 * s + o2);  LFN(&t, &a7);  V16_STORE(dst + 4 * s + o2,  t); \
        V16_VEC a6  = V16_LOAD(src + 6 * s + o1);  t = V16_LOAD(src + 5 * s + o2);  LFN(&t, &a6);  V16_STORE(dst + 5 * s + o2,  t); \
        V16_BARRIER(); \
        V16_MM(a0, a8); V16_MM(a1, a9); V16_MM(a2, a10); V16_MM(a3, a11); \
        V16_MM(a0, a4); V16_MM(a1, a5); V16_MM(a2, a6);  V16_MM(a3, a7); \
        V16_MM(a4, a8); V16_MM(a5, a9); V16_MM(a6, a10); V16_MM(a7, a11); \
        V16_MM(a0, a2); V16_MM(a1, a3); V16_MM(a0, a1);  V16_MM(a2, a3); \
        V16_MM(a4, a6); V16_MM(a5, a7); V16_MM(a4, a5);  V16_MM(a6, a7); \
        V16_MM(a8, a10); V16_MM(a9, a11); V16_MM(a8, a9); V16_MM(a10, a11); \
        V16_STORE(dst + 0 * s + o1, a0);   V16_STORE(dst + 1 * s + o1, a1); \
        V16_STORE(dst + 2 * s + o1, a2);   V16_STORE(dst + 3 * s + o1, a3); \
        V16_STORE(dst + 4 * s + o1, a4);   V16_STORE(dst + 5 * s + o1, a5); \
        V16_STORE(dst + 6 * s + o1, a6);   V16_STORE(dst + 7 * s + o1, a7); \
        V16_STORE(dst + 8 * s + o1, a8);   V16_STORE(dst + 9 * s + o1, a9); \
        V16_STORE(dst + 10 * s + o1, a10); V16_STORE(dst + 11 * s + o1, a11); \
        V16_BARRIER(); \
        a0  = V16_LOAD(dst + 0 * s + o2);  a1  = V16_LOAD(dst + 1 * s + o2); \
        a2  = V16_LOAD(dst + 2 * s + o2);  a3  = V16_LOAD(dst + 3 * s + o2); \
        a4  = V16_LOAD(dst + 4 * s + o2);  a5  = V16_LOAD(dst + 5 * s + o2); \
        a6  = V16_LOAD(dst + 6 * s + o2);  a7  = V16_LOAD(dst + 7 * s + o2); \
        a8  = V16_LOAD(dst + 8 * s + o2);  a9  = V16_LOAD(dst + 9 * s + o2); \
        a10 = V16_LOAD(dst + 10 * s + o2); a11 = V16_LOAD(dst + 11 * s + o2); \
        V16_MM(a0, a8); V16_MM(a1, a9); V16_MM(a2, a10); V16_MM(a3, a11); \
        V16_MM(a0, a4); V16_MM(a1, a5); V16_MM(a2, a6);  V16_MM(a3, a7); \
        V16_MM(a4, a8); V16_MM(a5, a9); V16_MM(a6, a10); V16_MM(a7, a11); \
        V16_MM(a0, a2); V16_MM(a1, a3); V16_MM(a0, a1);  V16_MM(a2, a3); \
        V16_MM(a4, a6); V16_MM(a5, a7); V16_MM(a4, a5);  V16_MM(a6, a7); \
        V16_MM(a8, a10); V16_MM(a9, a11); V16_MM(a8, a9); V16_MM(a10, a11); \
        V16_STORE(dst + 0 * s + o2, a0);   V16_STORE(dst + 1 * s + o2, a1); \
        V16_STORE(dst + 2 * s + o2, a2);   V16_STORE(dst + 3 * s + o2, a3); \
        V16_STORE(dst + 4 * s + o2, a4);   V16_STORE(dst + 5 * s + o2, a5); \
        V16_STORE(dst + 6 * s + o2, a6);   V16_STORE(dst + 7 * s + o2, a7); \
        V16_STORE(dst + 8 * s + o2, a8);   V16_STORE(dst + 9 * s + o2, a9); \
        V16_STORE(dst + 10 * s + o2, a10); V16_STORE(dst + 11 * s + o2, a11); \
    } \
}

DEF_V16_R_3ST8(V16_FN(r1_3st8), V16_FN(lane_r1))
DEF_V16_R_3ST8(V16_FN(r2_3st8), V16_FN(lane_r2))
DEF_V16_R_3ST8(V16_FN(r4_3st8), V16_FN(lane_r4))
DEF_V16_R_4ST16(V16_FN(r1_4st16), V16_FN(lane_r1))
DEF_V16_R_4ST16(V16_FN(r2_4st16), V16_FN(lane_r2))
DEF_V16_R_4ST16(V16_FN(r4_4st16), V16_FN(lane_r4))
DEF_V16_R_ST6(V16_FN(r1_st6), V16_FN(lane_r1))
DEF_V16_R_ST6(V16_FN(r2_st6), V16_FN(lane_r2))
DEF_V16_R_ST6(V16_FN(r4_st6), V16_FN(lane_r4))
DEF_V16_R_ST12(V16_FN(r1_st12), V16_FN(lane_r1))
DEF_V16_R_ST12(V16_FN(r2_st12), V16_FN(lane_r2))
DEF_V16_R_ST12(V16_FN(r4_st12), V16_FN(lane_r4))
#undef DEF_V16_R_3ST8
#undef DEF_V16_R_4ST16
#undef V16_PIN_PTRS
#undef V16_PIN_VEC
#undef DEF_V16_R_ST6
#undef DEF_V16_R_ST12
#endif
#undef DEF_V16_R_1ST2
#undef DEF_V16_R_2ST4
#undef DEF_V16_R_ST3

TTSORT_NOINLINE static void V16_FN(vpm_finish_buf)(int16_t *x, int16_t *tmp, long long M, int down) {
    V16_FN(vpm_vsort)(x, M);
    if (M == 16) {
        long long H = 8, h = 64;
        V16_FN(r1_1st2)(x, x, 16); V16_FN(vmerge_8)(x); V16_FN(vmerge_8)(x + h);
        V16_FN(r2_1st2)(x, x, 16); V16_FN(vmerge_8)(x); V16_FN(vmerge_8)(x + h);
        V16_FN(r4_1st2)(x, tmp, 16);
        V16_FN(vmerge8_transpose_out)(tmp,     x, 16, 0, down);
        V16_FN(vmerge8_transpose_out)(tmp + h, x, 16, H, down);
        return;
    }
    int ctz = ttsort_ctz64((uint64_t)M);
    int mod3 = ctz - 3 * ((ctz * 43) >> 7);
#ifdef V16_REGS_32
    if (M >= 128 && (M == 128 || M == 256 || mod3 == 1)) {
        long long P = M >> 4, p = P * 8;
        V16_FN(r1_4st16)(x, x, M); for (int i = 0; i < 16; i++) V16_FN(vmerge_up)(x + i * p, P);
        V16_FN(r2_4st16)(x, x, M); for (int i = 0; i < 16; i++) V16_FN(vmerge_up)(x + i * p, P);
        V16_FN(r4_4st16)(x, tmp, M);
        for (int i = 0; i < 16; i++) V16_FN(vmerge_transpose)(tmp + i * p, x, P, M, i * P, down);
        return;
    }
    if (mod3 == 0 && M >= 64) {
        long long P = M >> 3, p = P * 8;
        V16_FN(r1_3st8)(x, x, M); for (int i = 0; i < 8; i++) V16_FN(vmerge_up)(x + i * p, P);
        V16_FN(r2_3st8)(x, x, M); for (int i = 0; i < 8; i++) V16_FN(vmerge_up)(x + i * p, P);
        V16_FN(r4_3st8)(x, tmp, M);
        for (int i = 0; i < 8; i++) V16_FN(vmerge_transpose)(tmp + i * p, x, P, M, i * P, down);
        return;
    }
#endif
    if (mod3 == 1) {
        long long H = M >> 1, h = H * 8;
        V16_FN(r1_1st2)(x, x, M); V16_FN(vmerge_up)(x, H); V16_FN(vmerge_up)(x + h, H);
        V16_FN(r2_1st2)(x, x, M); V16_FN(vmerge_up)(x, H); V16_FN(vmerge_up)(x + h, H);
        V16_FN(r4_1st2)(x, tmp, M);
        V16_FN(vmerge_transpose)(tmp,     x, H, M, 0, down);
        V16_FN(vmerge_transpose)(tmp + h, x, H, M, H, down);
        return;
    }
    if (mod3 == 2) {
        long long Q = M >> 2, q = Q * 8;
        V16_FN(r1_2st4)(x, x, M); for (int i = 0; i < 4; i++) V16_FN(vmerge_up)(x + i * q, Q);
        V16_FN(r2_2st4)(x, x, M); for (int i = 0; i < 4; i++) V16_FN(vmerge_up)(x + i * q, Q);
        V16_FN(r4_2st4)(x, tmp, M);
        for (int i = 0; i < 4; i++) V16_FN(vmerge_transpose)(tmp + i * q, x, Q, M, i * Q, down);
        return;
    }
    for (long long k = 0; k < (M >> 1); k++) {
        V16_VEC vk = V16_LOAD(x + 8 * k), vm = V16_LOAD(x + 8 * (M - 1 - k));
        V16_FN(lane_r1)(&vk, &vm);
        V16_STORE(x + 8 * k, vk); V16_STORE(x + 8 * (M - 1 - k), vm);
    }
    V16_FN(vmerge_up)(x, M);
    for (long long k = 0; k < (M >> 1); k++) {
        V16_VEC vk = V16_LOAD(x + 8 * k), vm = V16_LOAD(x + 8 * (M - 1 - k));
        V16_FN(lane_r2)(&vk, &vm);
        V16_STORE(x + 8 * k, vk); V16_STORE(x + 8 * (M - 1 - k), vm);
    }
    V16_FN(vmerge_up)(x, M);
    for (long long k = 0; k < (M >> 1); k++) {
        V16_VEC vk = V16_LOAD(x + 8 * k), vm = V16_LOAD(x + 8 * (M - 1 - k));
        V16_FN(lane_r4)(&vk, &vm);
        V16_STORE(tmp + 8 * k, vk); V16_STORE(tmp + 8 * (M - 1 - k), vm);
    }
    V16_FN(vmerge_transpose)(tmp, x, M, M, 0, down);
}

#if TTSORT_MAX_STACK_BYTES >= 2048
TTSORT_NOINLINE static void V16_FN(vpm_leaf_small)(int16_t *x, long long n, int down) {
    TTSORT_ALIGN64 int16_t tmp[1024];
    V16_FN(vpm_finish_buf)(x, tmp, n >> 3, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void V16_FN(vpm_leaf_l1)(int16_t *x, long long n, int down) {
    TTSORT_ALIGN64 int16_t tmp[16384];
    V16_FN(vpm_finish_buf)(x, tmp, n >> 3, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
TTSORT_NOINLINE static void V16_FN(V_16)(int16_t *x, int down) {
    V16_VEC v0 = V16_LOAD(x + 0), v1 = V16_LOAD(x + 8);
    if (!down) { V16_MM(v0, v1); V16_FINISH_PAIR_STORE(x, v0, v1, 0); }
    else       { V16_MM(v1, v0); V16_FINISH_PAIR_STORE(x, v0, v1, 1); }
}

TTSORT_NOINLINE static void V16_FN(V_32)(int16_t *x, int down) {
    V16_VEC v0 = V16_LOAD(x + 0),  v1 = V16_LOAD(x + 8);
    V16_VEC v2 = V16_LOAD(x + 16), v3 = V16_LOAD(x + 24);
    if (!down) {
        V16_MM(v0, v2); V16_MM(v1, v3);
        V16_MM(v0, v1); V16_MM(v2, v3);
        V16_FINISH_PAIR_STORE(x + 0, v0, v1, 0); V16_FINISH_PAIR_STORE(x + 16, v2, v3, 0);
    } else {
        V16_MM(v2, v0); V16_MM(v3, v1);
        V16_MM(v1, v0); V16_MM(v3, v2);
        V16_FINISH_PAIR_STORE(x + 0, v0, v1, 1); V16_FINISH_PAIR_STORE(x + 16, v2, v3, 1);
    }
}

TTSORT_NOINLINE static void V16_FN(V_64)(int16_t *x, int down) {
    V16_VEC v0 = V16_LOAD(x + 0),  v1 = V16_LOAD(x + 8);
    V16_VEC v2 = V16_LOAD(x + 16), v3 = V16_LOAD(x + 24);
    V16_VEC v4 = V16_LOAD(x + 32), v5 = V16_LOAD(x + 40);
    V16_VEC v6 = V16_LOAD(x + 48), v7 = V16_LOAD(x + 56);
    if (!down) {
        V16_VMERGE8_MM(v0, v1, v2, v3, v4, v5, v6, v7);
        V16_FINISH_PAIR_STORE(x + 0,  v0, v1, 0); V16_FINISH_PAIR_STORE(x + 16, v2, v3, 0);
        V16_FINISH_PAIR_STORE(x + 32, v4, v5, 0); V16_FINISH_PAIR_STORE(x + 48, v6, v7, 0);
    } else {
        V16_MM(v4, v0); V16_MM(v5, v1); V16_MM(v6, v2); V16_MM(v7, v3);
        V16_MM(v2, v0); V16_MM(v3, v1); V16_MM(v6, v4); V16_MM(v7, v5);
        V16_MM(v1, v0); V16_MM(v3, v2); V16_MM(v5, v4); V16_MM(v7, v6);
        V16_FINISH_PAIR_STORE(x + 0,  v0, v1, 1); V16_FINISH_PAIR_STORE(x + 16, v2, v3, 1);
        V16_FINISH_PAIR_STORE(x + 32, v4, v5, 1); V16_FINISH_PAIR_STORE(x + 48, v6, v7, 1);
    }
}

#ifdef V16_REGS_32
#define V16_V128_BODY(p, v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15, down) do { \
    if (!(down)) { \
        V16_MM(v0, v8);  V16_MM(v1, v9);  V16_MM(v2, v10); V16_MM(v3, v11); \
        V16_MM(v4, v12); V16_MM(v5, v13); V16_MM(v6, v14); V16_MM(v7, v15); \
        V16_VMERGE8_MM(v0, v1, v2, v3, v4, v5, v6, v7); \
        V16_VMERGE8_MM(v8, v9, v10, v11, v12, v13, v14, v15); \
        V16_FINISH_PAIR_STORE((p) + 0,   v0,  v1,  0); V16_FINISH_PAIR_STORE((p) + 16,  v2,  v3,  0); \
        V16_FINISH_PAIR_STORE((p) + 32,  v4,  v5,  0); V16_FINISH_PAIR_STORE((p) + 48,  v6,  v7,  0); V16_BARRIER(); \
        V16_FINISH_PAIR_STORE((p) + 64,  v8,  v9,  0); V16_FINISH_PAIR_STORE((p) + 80,  v10, v11, 0); \
        V16_FINISH_PAIR_STORE((p) + 96,  v12, v13, 0); V16_FINISH_PAIR_STORE((p) + 112, v14, v15, 0); \
    } else { \
        V16_MM(v8, v0);  V16_MM(v9, v1);  V16_MM(v10, v2); V16_MM(v11, v3); \
        V16_MM(v12, v4); V16_MM(v13, v5); V16_MM(v14, v6); V16_MM(v15, v7); \
        V16_MM(v4, v0);  V16_MM(v5, v1);  V16_MM(v6, v2);  V16_MM(v7, v3); \
        V16_MM(v12, v8); V16_MM(v13, v9); V16_MM(v14, v10); V16_MM(v15, v11); \
        V16_MM(v2, v0);  V16_MM(v3, v1);  V16_MM(v6, v4);  V16_MM(v7, v5); \
        V16_MM(v10, v8); V16_MM(v11, v9); V16_MM(v14, v12); V16_MM(v15, v13); \
        V16_MM(v1, v0);  V16_MM(v3, v2);  V16_MM(v5, v4);  V16_MM(v7, v6); \
        V16_MM(v9, v8);  V16_MM(v11, v10); V16_MM(v13, v12); V16_MM(v15, v14); \
        V16_FINISH_PAIR_STORE((p) + 0,   v0,  v1,  1); V16_FINISH_PAIR_STORE((p) + 16,  v2,  v3,  1); \
        V16_FINISH_PAIR_STORE((p) + 32,  v4,  v5,  1); V16_FINISH_PAIR_STORE((p) + 48,  v6,  v7,  1); V16_BARRIER(); \
        V16_FINISH_PAIR_STORE((p) + 64,  v8,  v9,  1); V16_FINISH_PAIR_STORE((p) + 80,  v10, v11, 1); \
        V16_FINISH_PAIR_STORE((p) + 96,  v12, v13, 1); V16_FINISH_PAIR_STORE((p) + 112, v14, v15, 1); \
    } \
} while (0)

TTSORT_NOINLINE static void V16_FN(V_128)(int16_t *x, int down) {
    V16_VEC v0  = V16_LOAD(x + 0),   v1  = V16_LOAD(x + 8);
    V16_VEC v2  = V16_LOAD(x + 16),  v3  = V16_LOAD(x + 24);
    V16_VEC v4  = V16_LOAD(x + 32),  v5  = V16_LOAD(x + 40);
    V16_VEC v6  = V16_LOAD(x + 48),  v7  = V16_LOAD(x + 56);
    V16_VEC v8  = V16_LOAD(x + 64),  v9  = V16_LOAD(x + 72);
    V16_VEC v10 = V16_LOAD(x + 80),  v11 = V16_LOAD(x + 88);
    V16_VEC v12 = V16_LOAD(x + 96),  v13 = V16_LOAD(x + 104);
    V16_VEC v14 = V16_LOAD(x + 112), v15 = V16_LOAD(x + 120);
    if (!down) { V16_V128_BODY(x, v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15, 0); }
    else       { V16_V128_BODY(x, v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15, 1); }
}

#define V16_V256_PHASE(x, down) do { \
    V16_VEC v0  = V16_LOAD((x) + 0),   t = V16_LOAD((x) + 128); \
    if (!(down)) V16_MM(v0, t); else V16_MM(t, v0); V16_STORE((x) + 128, t); V16_BARRIER(); \
    V16_VEC v1  = V16_LOAD((x) + 8);   t = V16_LOAD((x) + 136); \
    if (!(down)) V16_MM(v1, t); else V16_MM(t, v1); V16_STORE((x) + 136, t); V16_BARRIER(); \
    V16_VEC v2  = V16_LOAD((x) + 16);  t = V16_LOAD((x) + 144); \
    if (!(down)) V16_MM(v2, t); else V16_MM(t, v2); V16_STORE((x) + 144, t); V16_BARRIER(); \
    V16_VEC v3  = V16_LOAD((x) + 24);  t = V16_LOAD((x) + 152); \
    if (!(down)) V16_MM(v3, t); else V16_MM(t, v3); V16_STORE((x) + 152, t); V16_BARRIER(); \
    V16_VEC v4  = V16_LOAD((x) + 32);  t = V16_LOAD((x) + 160); \
    if (!(down)) V16_MM(v4, t); else V16_MM(t, v4); V16_STORE((x) + 160, t); V16_BARRIER(); \
    V16_VEC v5  = V16_LOAD((x) + 40);  t = V16_LOAD((x) + 168); \
    if (!(down)) V16_MM(v5, t); else V16_MM(t, v5); V16_STORE((x) + 168, t); V16_BARRIER(); \
    V16_VEC v6  = V16_LOAD((x) + 48);  t = V16_LOAD((x) + 176); \
    if (!(down)) V16_MM(v6, t); else V16_MM(t, v6); V16_STORE((x) + 176, t); V16_BARRIER(); \
    V16_VEC v7  = V16_LOAD((x) + 56);  t = V16_LOAD((x) + 184); \
    if (!(down)) V16_MM(v7, t); else V16_MM(t, v7); V16_STORE((x) + 184, t); V16_BARRIER(); \
    V16_VEC v8  = V16_LOAD((x) + 64);  t = V16_LOAD((x) + 192); \
    if (!(down)) V16_MM(v8, t); else V16_MM(t, v8); V16_STORE((x) + 192, t); V16_BARRIER(); \
    V16_VEC v9  = V16_LOAD((x) + 72);  t = V16_LOAD((x) + 200); \
    if (!(down)) V16_MM(v9, t); else V16_MM(t, v9); V16_STORE((x) + 200, t); V16_BARRIER(); \
    V16_VEC v10 = V16_LOAD((x) + 80);  t = V16_LOAD((x) + 208); \
    if (!(down)) V16_MM(v10, t); else V16_MM(t, v10); V16_STORE((x) + 208, t); V16_BARRIER(); \
    V16_VEC v11 = V16_LOAD((x) + 88);  t = V16_LOAD((x) + 216); \
    if (!(down)) V16_MM(v11, t); else V16_MM(t, v11); V16_STORE((x) + 216, t); V16_BARRIER(); \
    V16_VEC v12 = V16_LOAD((x) + 96);  t = V16_LOAD((x) + 224); \
    if (!(down)) V16_MM(v12, t); else V16_MM(t, v12); V16_STORE((x) + 224, t); V16_BARRIER(); \
    V16_VEC v13 = V16_LOAD((x) + 104); t = V16_LOAD((x) + 232); \
    if (!(down)) V16_MM(v13, t); else V16_MM(t, v13); V16_STORE((x) + 232, t); V16_BARRIER(); \
    V16_VEC v14 = V16_LOAD((x) + 112); t = V16_LOAD((x) + 240); \
    if (!(down)) V16_MM(v14, t); else V16_MM(t, v14); V16_STORE((x) + 240, t); V16_BARRIER(); \
    V16_VEC v15 = V16_LOAD((x) + 120); t = V16_LOAD((x) + 248); \
    if (!(down)) V16_MM(v15, t); else V16_MM(t, v15); V16_STORE((x) + 248, t); V16_BARRIER(); \
    V16_V128_BODY((x), v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15, (down)); \
} while (0)

/* Fused 17-register zero-spill V_256 for 32-reg NEON (1.5 passes vs 2.0 + 5 calls). */
TTSORT_NOINLINE static void V16_FN(V_256)(int16_t *x, int down) {
    if (!down) { V16_V256_PHASE(x, 0); }
    else       { V16_V256_PHASE(x, 1); }
    V16_FN(V_128)(x + 128, down);
}
#undef V16_V256_PHASE

#define V16_M192_PHASE(x, down) do { \
    V16_VEC a0 = V16_LOAD((x) + 0),  b0 = V16_LOAD((x) + 128); \
    V16_VEC a1 = V16_LOAD((x) + 8),  b1 = V16_LOAD((x) + 136); \
    V16_VEC a2 = V16_LOAD((x) + 16), b2 = V16_LOAD((x) + 144); \
    V16_VEC a3 = V16_LOAD((x) + 24), b3 = V16_LOAD((x) + 152); \
    V16_VEC a4 = V16_LOAD((x) + 32), b4 = V16_LOAD((x) + 160); \
    V16_VEC a5 = V16_LOAD((x) + 40), b5 = V16_LOAD((x) + 168); \
    V16_VEC a6 = V16_LOAD((x) + 48), b6 = V16_LOAD((x) + 176); \
    V16_VEC a7 = V16_LOAD((x) + 56), b7 = V16_LOAD((x) + 184); \
    if (!(down)) { \
        V16_MM(a0, b0); V16_MM(a1, b1); V16_MM(a2, b2); V16_MM(a3, b3); \
        V16_MM(a4, b4); V16_MM(a5, b5); V16_MM(a6, b6); V16_MM(a7, b7); \
        V16_VMERGE8_MM(b0, b1, b2, b3, b4, b5, b6, b7); \
        V16_FINISH_PAIR_STORE((x) + 128, b0, b1, 0); V16_FINISH_PAIR_STORE((x) + 144, b2, b3, 0); \
        V16_FINISH_PAIR_STORE((x) + 160, b4, b5, 0); V16_FINISH_PAIR_STORE((x) + 176, b6, b7, 0); \
    } else { \
        V16_MM(b0, a0); V16_MM(b1, a1); V16_MM(b2, a2); V16_MM(b3, a3); \
        V16_MM(b4, a4); V16_MM(b5, a5); V16_MM(b6, a6); V16_MM(b7, a7); \
        V16_MM(b4, b0); V16_MM(b5, b1); V16_MM(b6, b2); V16_MM(b7, b3); \
        V16_MM(b2, b0); V16_MM(b3, b1); V16_MM(b6, b4); V16_MM(b7, b5); \
        V16_MM(b1, b0); V16_MM(b3, b2); V16_MM(b5, b4); V16_MM(b7, b6); \
        V16_FINISH_PAIR_STORE((x) + 128, b0, b1, 1); V16_FINISH_PAIR_STORE((x) + 144, b2, b3, 1); \
        V16_FINISH_PAIR_STORE((x) + 160, b4, b5, 1); V16_FINISH_PAIR_STORE((x) + 176, b6, b7, 1); \
    } \
    V16_BARRIER(); \
    b0 = V16_LOAD((x) + 64);  b1 = V16_LOAD((x) + 72); \
    b2 = V16_LOAD((x) + 80);  b3 = V16_LOAD((x) + 88); \
    b4 = V16_LOAD((x) + 96);  b5 = V16_LOAD((x) + 104); \
    b6 = V16_LOAD((x) + 112); b7 = V16_LOAD((x) + 120); \
    V16_V128_BODY((x), a0,a1,a2,a3,a4,a5,a6,a7,b0,b1,b2,b3,b4,b5,b6,b7, (down)); \
} while (0)

/* Zero-stack 16-register N=192 (3*64) sort for 32-reg NEON (1-pass fused merge). */
TTSORT_NOINLINE static void V16_FN(sort_192)(int16_t *x, int down) {
    V16_FN(sort_128)(x, !down);
    V16_FN(sort_64)(x + 128, down);
    if (!down) { V16_M192_PHASE(x, 0); }
    else       { V16_M192_PHASE(x, 1); }
}
#undef V16_M192_PHASE
#undef V16_V128_BODY

/* Zero-stack fused N=256 sort for 32-reg NEON (eliminates tmp[1024] + secure_zero). */
TTSORT_NOINLINE static void V16_FN(sort_256)(int16_t *x, int down) {
    V16_FN(sort_128)(x, !down);
    V16_FN(sort_128)(x + 128, down);
    V16_FN(V_256)(x, down);
}
#endif

TTSORT_NOINLINE static void V16_FN(2stage_4)(int16_t *x, long long p, int down) {
    if (!down) {
        for (long long i = 0; i < p; i += 8) {
            V16_VEC a0 = V16_LOAD(x + i),         a1 = V16_LOAD(x + p + i);
            V16_VEC a2 = V16_LOAD(x + 2 * p + i), a3 = V16_LOAD(x + 3 * p + i);
            V16_MM(a0, a2); V16_MM(a1, a3);
            V16_MM(a0, a1); V16_MM(a2, a3);
            V16_STORE(x + i, a0);         V16_STORE(x + p + i, a1);
            V16_STORE(x + 2 * p + i, a2); V16_STORE(x + 3 * p + i, a3);
        }
    } else {
        for (long long i = 0; i < p; i += 8) {
            V16_VEC a0 = V16_LOAD(x + i),         a1 = V16_LOAD(x + p + i);
            V16_VEC a2 = V16_LOAD(x + 2 * p + i), a3 = V16_LOAD(x + 3 * p + i);
            V16_MM(a2, a0); V16_MM(a3, a1);
            V16_MM(a1, a0); V16_MM(a3, a2);
            V16_STORE(x + i, a0);         V16_STORE(x + p + i, a1);
            V16_STORE(x + 2 * p + i, a2); V16_STORE(x + 3 * p + i, a3);
        }
    }
}

TTSORT_NOINLINE static void V16_FN(3stage_8)(int16_t *x, long long p, int down) {
    if (!down) {
        for (long long i = 0; i < p; i += 8) {
            V16_VEC x0 = V16_LOAD(x + i),         x1 = V16_LOAD(x + p + i);
            V16_VEC x2 = V16_LOAD(x + 2 * p + i), x3 = V16_LOAD(x + 3 * p + i);
            V16_VEC x4 = V16_LOAD(x + 4 * p + i), x5 = V16_LOAD(x + 5 * p + i);
            V16_VEC x6 = V16_LOAD(x + 6 * p + i), x7 = V16_LOAD(x + 7 * p + i);
            V16_VMERGE8_MM(x0, x1, x2, x3, x4, x5, x6, x7);
            V16_STORE(x + i, x0);         V16_STORE(x + p + i, x1);
            V16_STORE(x + 2 * p + i, x2); V16_STORE(x + 3 * p + i, x3);
            V16_STORE(x + 4 * p + i, x4); V16_STORE(x + 5 * p + i, x5);
            V16_STORE(x + 6 * p + i, x6); V16_STORE(x + 7 * p + i, x7);
        }
    } else {
        for (long long i = 0; i < p; i += 8) {
            V16_VEC x0 = V16_LOAD(x + i),         x1 = V16_LOAD(x + p + i);
            V16_VEC x2 = V16_LOAD(x + 2 * p + i), x3 = V16_LOAD(x + 3 * p + i);
            V16_VEC x4 = V16_LOAD(x + 4 * p + i), x5 = V16_LOAD(x + 5 * p + i);
            V16_VEC x6 = V16_LOAD(x + 6 * p + i), x7 = V16_LOAD(x + 7 * p + i);
            V16_MM(x4, x0); V16_MM(x5, x1); V16_MM(x6, x2); V16_MM(x7, x3);
            V16_MM(x2, x0); V16_MM(x3, x1); V16_MM(x6, x4); V16_MM(x7, x5);
            V16_MM(x1, x0); V16_MM(x3, x2); V16_MM(x5, x4); V16_MM(x7, x6);
            V16_STORE(x + i, x0);         V16_STORE(x + p + i, x1);
            V16_STORE(x + 2 * p + i, x2); V16_STORE(x + 3 * p + i, x3);
            V16_STORE(x + 4 * p + i, x4); V16_STORE(x + 5 * p + i, x5);
            V16_STORE(x + 6 * p + i, x6); V16_STORE(x + 7 * p + i, x7);
        }
    }
}

#ifndef V16_REGS_32
#define V16_V128_PHASE(x, down) do { \
    V16_VEC v0 = V16_LOAD((x) + 0),  t = V16_LOAD((x) + 64); \
    if (!(down)) { V16_MM(v0, t); } else { V16_MM(t, v0); } V16_STORE((x) + 64, t); \
    V16_VEC v1 = V16_LOAD((x) + 8);  t = V16_LOAD((x) + 72); \
    if (!(down)) { V16_MM(v1, t); } else { V16_MM(t, v1); } V16_STORE((x) + 72, t); \
    V16_VEC v2 = V16_LOAD((x) + 16); t = V16_LOAD((x) + 80); \
    if (!(down)) { V16_MM(v2, t); } else { V16_MM(t, v2); } V16_STORE((x) + 80, t); \
    V16_VEC v3 = V16_LOAD((x) + 24); t = V16_LOAD((x) + 88); \
    if (!(down)) { V16_MM(v3, t); } else { V16_MM(t, v3); } V16_STORE((x) + 88, t); \
    V16_VEC v4 = V16_LOAD((x) + 32); t = V16_LOAD((x) + 96); \
    if (!(down)) { V16_MM(v4, t); } else { V16_MM(t, v4); } V16_STORE((x) + 96, t); \
    V16_VEC v5 = V16_LOAD((x) + 40); t = V16_LOAD((x) + 104); \
    if (!(down)) { V16_MM(v5, t); } else { V16_MM(t, v5); } V16_STORE((x) + 104, t); \
    V16_VEC v6 = V16_LOAD((x) + 48); t = V16_LOAD((x) + 112); \
    if (!(down)) { V16_MM(v6, t); } else { V16_MM(t, v6); } V16_STORE((x) + 112, t); \
    V16_VEC v7 = V16_LOAD((x) + 56); t = V16_LOAD((x) + 120); \
    if (!(down)) { V16_MM(v7, t); } else { V16_MM(t, v7); } V16_STORE((x) + 120, t); \
    V16_BARRIER(); \
    if (!(down)) { \
        V16_VMERGE8_MM(v0, v1, v2, v3, v4, v5, v6, v7); \
        V16_V_FINISH_PAIR(v0, v1, 0); V16_V_FINISH_PAIR(v2, v3, 0); \
        V16_V_FINISH_PAIR(v4, v5, 0); V16_V_FINISH_PAIR(v6, v7, 0); \
    } else { \
        V16_MM(v4, v0); V16_MM(v5, v1); V16_MM(v6, v2); V16_MM(v7, v3); \
        V16_MM(v2, v0); V16_MM(v3, v1); V16_MM(v6, v4); V16_MM(v7, v5); \
        V16_MM(v1, v0); V16_MM(v3, v2); V16_MM(v5, v4); V16_MM(v7, v6); \
        V16_V_FINISH_PAIR(v0, v1, 1); V16_V_FINISH_PAIR(v2, v3, 1); \
        V16_V_FINISH_PAIR(v4, v5, 1); V16_V_FINISH_PAIR(v6, v7, 1); \
    } \
    V16_STORE((x) + 0, v0);  V16_STORE((x) + 8, v1); \
    V16_STORE((x) + 16, v2); V16_STORE((x) + 24, v3); \
    V16_STORE((x) + 32, v4); V16_STORE((x) + 40, v5); \
    V16_STORE((x) + 48, v6); V16_STORE((x) + 56, v7); \
} while (0)

TTSORT_NOINLINE static void V16_FN(V_128)(int16_t *x, int down) {
    if (!down) { V16_V128_PHASE(x, 0); }
    else       { V16_V128_PHASE(x, 1); }
    V16_FN(V_64)(x + 64, down);
}
#undef V16_V128_PHASE

TTSORT_UNUSED TTSORT_NOINLINE static void V16_FN(sort_128)(int16_t *x, int down) {
    V16_FN(sort_64)(x + 64, down);
    V16_VEC o0, o1, o2, o3, o4, o5, o6, o7, t;
    V16_SORT64_CORE(x, o0, o1, o2, o3, o4, o5, o6, o7);
    if (!down) {
        V16_VEC v0 = V16_FN(rev8)(o7), v1 = V16_FN(rev8)(o6);
        V16_VEC v2 = V16_FN(rev8)(o5), v3 = V16_FN(rev8)(o4);
        V16_VEC v4 = V16_FN(rev8)(o3), v5 = V16_FN(rev8)(o2);
        V16_VEC v6 = V16_FN(rev8)(o1), v7 = V16_FN(rev8)(o0);
        t = V16_LOAD(x + 64);  V16_MM(v0, t); V16_STORE(x + 64, t);
        t = V16_LOAD(x + 72);  V16_MM(v1, t); V16_STORE(x + 72, t);
        t = V16_LOAD(x + 80);  V16_MM(v2, t); V16_STORE(x + 80, t);
        t = V16_LOAD(x + 88);  V16_MM(v3, t); V16_STORE(x + 88, t);
        t = V16_LOAD(x + 96);  V16_MM(v4, t); V16_STORE(x + 96, t);
        t = V16_LOAD(x + 104); V16_MM(v5, t); V16_STORE(x + 104, t);
        t = V16_LOAD(x + 112); V16_MM(v6, t); V16_STORE(x + 112, t);
        t = V16_LOAD(x + 120); V16_MM(v7, t); V16_STORE(x + 120, t);
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" ::: "memory");
#endif
        V16_VMERGE8_MM(v0, v1, v2, v3, v4, v5, v6, v7);
        V16_V_FINISH_PAIR(v0, v1, 0); V16_V_FINISH_PAIR(v2, v3, 0);
        V16_V_FINISH_PAIR(v4, v5, 0); V16_V_FINISH_PAIR(v6, v7, 0);
        V16_STORE(x + 0, v0);  V16_STORE(x + 8, v1);
        V16_STORE(x + 16, v2); V16_STORE(x + 24, v3);
        V16_STORE(x + 32, v4); V16_STORE(x + 40, v5);
        V16_STORE(x + 48, v6); V16_STORE(x + 56, v7);
    } else {
        t = V16_LOAD(x + 64);  V16_MM(t, o0); V16_STORE(x + 64, t);
        t = V16_LOAD(x + 72);  V16_MM(t, o1); V16_STORE(x + 72, t);
        t = V16_LOAD(x + 80);  V16_MM(t, o2); V16_STORE(x + 80, t);
        t = V16_LOAD(x + 88);  V16_MM(t, o3); V16_STORE(x + 88, t);
        t = V16_LOAD(x + 96);  V16_MM(t, o4); V16_STORE(x + 96, t);
        t = V16_LOAD(x + 104); V16_MM(t, o5); V16_STORE(x + 104, t);
        t = V16_LOAD(x + 112); V16_MM(t, o6); V16_STORE(x + 112, t);
        t = V16_LOAD(x + 120); V16_MM(t, o7); V16_STORE(x + 120, t);
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" ::: "memory");
#endif
        V16_MM(o4, o0); V16_MM(o5, o1); V16_MM(o6, o2); V16_MM(o7, o3);
        V16_MM(o2, o0); V16_MM(o3, o1); V16_MM(o6, o4); V16_MM(o7, o5);
        V16_MM(o1, o0); V16_MM(o3, o2); V16_MM(o5, o4); V16_MM(o7, o6);
        V16_V_FINISH_PAIR(o0, o1, 1); V16_V_FINISH_PAIR(o2, o3, 1);
        V16_V_FINISH_PAIR(o4, o5, 1); V16_V_FINISH_PAIR(o6, o7, 1);
        V16_STORE(x + 0, o0);  V16_STORE(x + 8, o1);
        V16_STORE(x + 16, o2); V16_STORE(x + 24, o3);
        V16_STORE(x + 32, o4); V16_STORE(x + 40, o5);
        V16_STORE(x + 48, o6); V16_STORE(x + 56, o7);
    }
    V16_FN(V_64)(x + 64, down);
}
#endif

TTSORT_NOINLINE static int V16_FN(V_pow2_hook)(int16_t *x, long long n, int down) {
    if (n < 16) return 0;
    if (n == 16)  { V16_FN(V_16)(x, down); return 1; }
    if (n == 32)  { V16_FN(V_32)(x, down); return 1; }
    if (n == 64)  { V16_FN(V_64)(x, down); return 1; }
    if (n == 128) { V16_FN(V_128)(x, down); return 1; }
#ifdef V16_REGS_32
    if (n == 256) { V16_FN(V_256)(x, down); return 1; }
    if (n == 512) { V16_FN(2stage_4)(x, 128, down); for (int i = 0; i < 4; i++) V16_FN(V_128)(x + 128 * i, down); return 1; }
#else
    if (n == 256) { V16_FN(2stage_4)(x, 64, down); for (int i = 0; i < 4; i++) V16_FN(V_64)(x + 64 * i, down); return 1; }
#endif
    if (n >= 131072) {
        long long p = n >> 2;
        V16_FN(2stage_4)(x, p, down);
        for (int i = 0; i < 4; i++) (void)V16_FN(V_pow2_hook)(x + p * i, p, down);
        return 1;
    }
    long long p = n >> 3;
    V16_FN(3stage_8)(x, p, down);
    for (int i = 0; i < 8; i++) (void)V16_FN(V_pow2_hook)(x + p * i, p, down);
    return 1;
}

static int V16_FN(vpm_sort_pow2)(int16_t *x, long long n, int down) {
    if (n < 64) return 0;
    if (n == 64)  { V16_FN(sort_64)(x, down); return 1; }
#ifdef V16_REGS_32
    if (n == 128) { V16_FN(sort_128)(x, down); return 1; }
    if (n == 256) { V16_FN(sort_256)(x, down); return 1; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 2048
    if (n <= 1024) { V16_FN(vpm_leaf_small)(x, n, down); return 1; }
#elif !defined(V16_REGS_32)
    if (n == 128) { V16_FN(sort_128)(x, down); return 1; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 16384) { V16_FN(vpm_leaf_l1)(x, n, down); return 1; }
#endif
    long long h = n >> 1;
    (void)V16_FN(vpm_sort_pow2)(x, h, !down);
    (void)V16_FN(vpm_sort_pow2)(x + h, h, down);
    (void)V16_FN(V_pow2_hook)(x, n, down);
    return 1;
}

TTSORT_NOINLINE static void V16_FN(vpm_finish_buf_3x)(int16_t *x, int16_t *tmp, long long M, int down) {
    V16_FN(vpm_vsort)(x, M);
#ifdef V16_REGS_32
    int ctz = ttsort_ctz64((uint64_t)M);
    if (ctz >= 5) {
        long long S = 1LL << (ctz - 2), s = S * 8;
        V16_FN(r1_st12)(x, x, S);
        for (int i = 0; i < 12; i++) V16_FN(vmerge_up)(x + i * s, S);
        V16_FN(r2_st12)(x, x, S);
        for (int i = 0; i < 12; i++) V16_FN(vmerge_up)(x + i * s, S);
        V16_FN(r4_st12)(x, tmp, S);
        for (int i = 0; i < 12; i++) V16_FN(vmerge_transpose)(tmp + i * s, x, S, M, i * S, down);
        return;
    }
    if (ctz == 4) {
        long long R = 8, r = 64;
        V16_FN(r1_st6)(x, x, R);
        for (int i = 0; i < 6; i++) V16_FN(vmerge_up)(x + i * r, R);
        V16_FN(r2_st6)(x, x, R);
        for (int i = 0; i < 6; i++) V16_FN(vmerge_up)(x + i * r, R);
        V16_FN(r4_st6)(x, tmp, R);
        for (int i = 0; i < 6; i++) V16_FN(vmerge_transpose)(tmp + i * r, x, R, M, i * R, down);
        return;
    }
#endif
    long long Q = (long long)((uint64_t)M & (0ULL - (uint64_t)M)), q = Q * 8;
    V16_FN(r1_st3)(x, x, Q);
    for (int i = 0; i < 3; i++) V16_FN(vmerge_up)(x + i * q, Q);
    V16_FN(r2_st3)(x, x, Q);
    for (int i = 0; i < 3; i++) V16_FN(vmerge_up)(x + i * q, Q);
    V16_FN(r4_st3)(x, tmp, Q);
    for (int i = 0; i < 3; i++) V16_FN(vmerge_transpose)(tmp + i * q, x, Q, M, i * Q, down);
}

#if TTSORT_MAX_STACK_BYTES >= 2048
TTSORT_NOINLINE static void V16_FN(vpm_leaf_small_3x)(int16_t *x, long long n, int down) {
    TTSORT_ALIGN64 int16_t tmp[768];
    V16_FN(vpm_finish_buf_3x)(x, tmp, n >> 3, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void V16_FN(vpm_leaf_l1_3x)(int16_t *x, long long n, int down) {
    TTSORT_ALIGN64 int16_t tmp[12288];
    V16_FN(vpm_finish_buf_3x)(x, tmp, n >> 3, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
static int V16_FN(vpm_sort_3pow2)(int16_t *x, long long n, int down) {
#ifdef V16_REGS_32
    if (n == 192) { V16_FN(sort_192)(x, down); return 1; }
#endif
    if (n < 192) return 0;
#if TTSORT_MAX_STACK_BYTES >= 2048
    if (n <= 768) { V16_FN(vpm_leaf_small_3x)(x, n, down); return 1; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 12288) { V16_FN(vpm_leaf_l1_3x)(x, n, down); return 1; }
#endif
    (void)x; (void)down;
    return 0;
}

static inline void V16_FN(pad_in)(int16_t *buf, const int16_t *x, long long n, long long cap) {
    V16_VEC inf = V16_SET1(INT16_MAX);
    long long k = n & ~7LL;
    for (long long i = 0; i < k; i += 8) V16_STORE(buf + i, V16_LOAD(x + i));
    for (long long i = k; i < cap; i += 8) V16_STORE(buf + i, inf);
    TTSORT_NOVEC
    for (long long i = k; i < n; i++) buf[i] = x[i];
}

static inline void V16_FN(pad_out)(int16_t *x, const int16_t *buf, long long n) {
    for (long long i = 0; i + 8 < n; i += 8) V16_STORE(x + i, V16_LOAD(buf + i));
    V16_STORE(x + n - 8, V16_LOAD(buf + n - 8));
}

#if TTSORT_MAX_STACK_BYTES >= 2048
TTSORT_NOINLINE static void V16_FN(vpm_pad_small)(int16_t *x, long long n, long long cap, int is3) {
    TTSORT_ALIGN64 int16_t buf[1024];
    V16_FN(pad_in)(buf, x, n, cap);
    if (is3) V16_FN(vpm_leaf_small_3x)(buf, cap, 0);
    else     V16_FN(vpm_leaf_small)(buf, cap, 0);
    V16_FN(pad_out)(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void V16_FN(vpm_pad_l1)(int16_t *x, long long n, long long cap, int is3) {
    TTSORT_ALIGN64 int16_t buf[6144];
    V16_FN(pad_in)(buf, x, n, cap);
    if (is3) V16_FN(vpm_leaf_l1_3x)(buf, cap, 0);
    else     V16_FN(vpm_leaf_l1)(buf, cap, 0);
    V16_FN(pad_out)(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif

static int V16_FN(vpm_sort_pad)(int16_t *x, long long n) {
#if TTSORT_MAX_STACK_BYTES >= 2048
    if (n >= 161 && n < 192)  { V16_FN(vpm_pad_small)(x, n, 192, 1); return 1; }
    if (n >= 225 && n < 256)  { V16_FN(vpm_pad_small)(x, n, 256, 0); return 1; }
    if (n >= 321 && n < 384)  { V16_FN(vpm_pad_small)(x, n, 384, 1); return 1; }
    if (n >= 449 && n < 512)  { V16_FN(vpm_pad_small)(x, n, 512, 0); return 1; }
    if (n >= 641 && n < 768)  { V16_FN(vpm_pad_small)(x, n, 768, 1); return 1; }
    if (n >= 897 && n < 1024) { V16_FN(vpm_pad_small)(x, n, 1024, 0); return 1; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n >= 1345 && n < 1536){ V16_FN(vpm_pad_l1)(x, n, 1536, 1); return 1; }
    if (n >= 1793 && n < 2048){ V16_FN(vpm_pad_l1)(x, n, 2048, 0); return 1; }
    if (n >= 2689 && n < 3072){ V16_FN(vpm_pad_l1)(x, n, 3072, 1); return 1; }
    if (n >= 3585 && n < 4096){ V16_FN(vpm_pad_l1)(x, n, 4096, 0); return 1; }
    if (n >= 5377 && n < 6144){ V16_FN(vpm_pad_l1)(x, n, 6144, 1); return 1; }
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
#ifdef VPM_REGS_32
#undef VPM_REGS_32
#endif
#undef V16_VMERGE8_MM
#undef V16_SORT64_CORE
#undef V16_V_FINISH_PAIR
#undef V16_FINISH_PAIR_STORE
#undef V16_BARRIER
#undef V16_TRANSPOSE8
#undef V16_AINLINE
#undef V16_FN
#undef V16_CAT
#undef V16_CAT2
#undef V16_PFX
#undef V16_VEC
#undef V16_LOAD
#undef V16_STORE
#undef V16_SET1
#undef V16_MM
#ifdef V16_REGS_32
#undef V16_REGS_32
#endif
#endif /* TTSORT_MAX_STACK_BYTES >= 2048 */
#undef V128_I16_BACKEND
