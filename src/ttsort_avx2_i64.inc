/* AVX2 int64x4 / fused-XOR uint64x4 sorting engine template.
 *
 * Instantiated twice in ttsort_avx2.c:
 *   - Intel (XOR-AND-XOR MINMAX64): I64_PFX=tt64,  I64_PUB=avx2
 *   - AMD   (vblendvpd   MINMAX64): I64_PFX=tt64a, I64_PUB=avx2_amd
 *
 * Required macros before #include:
 *   I64_PFX - internal symbol prefix (tt64 or tt64a)
 *   I64_PUB - public symbol backend tag (avx2 or avx2_amd)
 *   I64_MM  - 4-lane int64 minmax macro (MINMAX64 or MINMAX64_BLEND)
 */
#define I64_CAT2(a, b)    a##_##b
#define I64_CAT(a, b)     I64_CAT2(a, b)
#define I64_FN(name)      I64_CAT(I64_PFX, name)
#define I64_PUB_FN(name)  I64_CAT(ttsort, I64_CAT(I64_PUB, name))

#define I64_SIGN_U64      0x8000000000000000ULL
#define I64_SIGN_VEC()    _mm256_set1_epi64x((int64_t)I64_SIGN_U64)

#if TTSORT_MAX_STACK_BYTES >= 4096 || defined(TTSORT_NO_MALLOC)
#define I64_HAS_VPM 1
#else
#define I64_HAS_VPM 0
#endif

#define VPM_PFX               I64_PFX
#define VPM_TY                int64_t
#define VPM_VEC               __m256i
#define VPM_LOAD              LOAD
#define VPM_STORE             STORE
#define VPM_MM                I64_MM
#define VPM_MM2               I64_MM2
#define VPM_MM4               I64_MM4
#define VPM_REV               REV4_I64
#define VPM_LANES             4
#define VPM_EMIT_3X           1
#define VPM_EMIT_VS6          1
#if !I64_HAS_VPM
#define VPM_VS16_ONLY         1
#endif
#ifndef TTSORT_SUPERCOP_INT64_ONLY
#define VPM_EMIT_XOR_IN       1
#define VPM_EMIT_REVERSE_XOR  1
#define VPM_XOR               _mm256_xor_si256
#define VPM_SIGN_VEC          I64_SIGN_VEC()
#define VPM_SIGN_SCALAR       I64_SIGN_U64
#endif
#include "ttsort_vpm.inc"

#define LM_PFX               I64_PFX
#define LM_TY                int64_t
#define LM_VEC               __m256i
#define LM_LOAD              LOAD
#define LM_STORE             STORE
#define LM_MM                I64_MM
#define LM_MM2               I64_MM2
#define LM_MM4               I64_MM4
#define LM_SCALAR_MM         ttsort_ct_minmax64
#define LM_TAIL_LOAD         tt64_tail_load
#define LM_TAIL_STORE        tt64_tail_store
#define LM_LANES             4
#define LM_MIN_Q             32
#define LM_GUARD_SCALAR_TAIL 1
#ifndef TTSORT_SUPERCOP_INT64_ONLY
#define LM_EMIT_XOR_OUT      1
#define LM_SIGN_SCALAR       I64_SIGN_U64
#endif
#include "ttsort_merge.inc"

static inline __m256i I64_FN(V_4_reg)(__m256i v) {
    __m256i p = _mm256_permute4x64_epi64(v, 0x4E);
    __m256i lo = v, hi = p;
    I64_MM(lo, hi);
    v = _mm256_permute2x128_si256(lo, hi, 0x30);
    p = _mm256_shuffle_epi32(v, 0x4E);
    lo = v; hi = p;
    I64_MM(lo, hi);
    return _mm256_blend_epi32(lo, hi, 0xCC);
}

#define I64_SORT8_CORE(a, b, down) do { \
    I64_MM((a), (b)); \
    __m256i bs = _mm256_shuffle_epi32((b), 0x4E); \
    I64_MM((a), bs); \
    __m256i u = _mm256_unpacklo_epi64((a), bs); \
    __m256i v = _mm256_unpackhi_epi64((a), bs); \
    I64_MM(u, v); \
    (a) = _mm256_unpacklo_epi64(u, v); \
    (b) = _mm256_unpackhi_epi64(u, v); \
    __m256i h0 = _mm256_permute2x128_si256((a), (b), 0x20); \
    __m256i h1 = REV4_I64(_mm256_permute2x128_si256((a), (b), 0x31)); \
    if (!(down)) { \
        I64_MM(h0, h1); \
        (a) = _mm256_permute2x128_si256(h0, h1, 0x20); (b) = _mm256_permute2x128_si256(h0, h1, 0x31); \
        I64_MM((a), (b)); \
        u = _mm256_unpacklo_epi64((a), (b)); \
        v = _mm256_unpackhi_epi64((a), (b)); \
        I64_MM(u, v); \
    } else { \
        I64_MM(h1, h0); \
        (a) = _mm256_permute2x128_si256(h0, h1, 0x20); (b) = _mm256_permute2x128_si256(h0, h1, 0x31); \
        I64_MM((b), (a)); \
        u = _mm256_unpacklo_epi64((a), (b)); \
        v = _mm256_unpackhi_epi64((a), (b)); \
        I64_MM(v, u); \
    } \
    (a) = _mm256_unpacklo_epi64(u, v); \
    (b) = _mm256_unpackhi_epi64(u, v); \
    h0 = _mm256_permute2x128_si256((a), (b), 0x20); \
    h1 = _mm256_permute2x128_si256((a), (b), 0x31); \
    (a) = h0; (b) = h1; \
} while (0)

#if !defined(TTSORT_SUPERCOP_UINT64_ONLY) || TTSORT_MAX_STACK_BYTES >= 2048
TTSORT_NOINLINE static void I64_FN(sort_8)(int64_t *x, int down) {
    __m256i a = LOAD(x), b = LOAD(x + 4);
    I64_SORT8_CORE(a, b, down);
    STORE(x, a);
    STORE(x + 4, b);
}
#endif

#ifndef TTSORT_SUPERCOP_INT64_ONLY
TTSORT_NOINLINE static void I64_FN(sort_8_x)(int64_t *x, int down, uint64_t xout_mask) {
    __m256i sign = I64_SIGN_VEC();
    __m256i a = _mm256_xor_si256(LOAD(x), sign), b = _mm256_xor_si256(LOAD(x + 4), sign);
    I64_SORT8_CORE(a, b, down);
    __m256i xout = _mm256_set1_epi64x((int64_t)xout_mask);
    STORE(x, _mm256_xor_si256(a, xout));
    STORE(x + 4, _mm256_xor_si256(b, xout));
}
#endif

#define I64_R1(vk, vm) do { \
    __m256i tt_a = _mm256_unpacklo_epi64((vk), (vm)); \
    __m256i tt_b = _mm256_unpackhi_epi64((vm), (vk)); \
    I64_MM(tt_a, tt_b); \
    (vk) = _mm256_unpacklo_epi64(tt_a, tt_b); \
    (vm) = _mm256_unpackhi_epi64(tt_a, tt_b); \
} while (0)

#define I64_R1_2(vk0, vm0, vk1, vm1) do { \
    __m256i tt_a0 = _mm256_unpacklo_epi64((vk0), (vm0)); \
    __m256i tt_b0 = _mm256_unpackhi_epi64((vm0), (vk0)); \
    __m256i tt_a1 = _mm256_unpacklo_epi64((vk1), (vm1)); \
    __m256i tt_b1 = _mm256_unpackhi_epi64((vm1), (vk1)); \
    I64_MM2(tt_a0, tt_b0, tt_a1, tt_b1); \
    (vk0) = _mm256_unpacklo_epi64(tt_a0, tt_b0); \
    (vm0) = _mm256_unpackhi_epi64(tt_a0, tt_b0); \
    (vk1) = _mm256_unpacklo_epi64(tt_a1, tt_b1); \
    (vm1) = _mm256_unpackhi_epi64(tt_a1, tt_b1); \
} while (0)

#define I64_R2(vk, vm) do { \
    __m256i tt_a = (vk); \
    __m256i tt_b = REV4_I64(vm); \
    I64_MM(tt_a, tt_b); \
    __m256i tt_u = _mm256_unpacklo_epi64(tt_a, tt_b); \
    __m256i tt_w = _mm256_unpackhi_epi64(tt_a, tt_b); \
    I64_MM(tt_u, tt_w); \
    __m256i tt_t0 = _mm256_unpacklo_epi64(tt_u, tt_w); \
    __m256i tt_t1 = _mm256_unpackhi_epi64(tt_u, tt_w); \
    (vk) = _mm256_permute2x128_si256(tt_t0, tt_t1, 0x20); \
    (vm) = _mm256_permute2x128_si256(tt_t0, tt_t1, 0x31); \
} while (0)

#define I64_R2_2(vk0, vm0, vk1, vm1) do { \
    __m256i tt_a0 = (vk0), tt_b0 = REV4_I64(vm0); \
    __m256i tt_a1 = (vk1), tt_b1 = REV4_I64(vm1); \
    I64_MM2(tt_a0, tt_b0, tt_a1, tt_b1); \
    __m256i tt_u0 = _mm256_unpacklo_epi64(tt_a0, tt_b0); \
    __m256i tt_w0 = _mm256_unpackhi_epi64(tt_a0, tt_b0); \
    __m256i tt_u1 = _mm256_unpacklo_epi64(tt_a1, tt_b1); \
    __m256i tt_w1 = _mm256_unpackhi_epi64(tt_a1, tt_b1); \
    I64_MM2(tt_u0, tt_w0, tt_u1, tt_w1); \
    __m256i tt_t00 = _mm256_unpacklo_epi64(tt_u0, tt_w0); \
    __m256i tt_t01 = _mm256_unpackhi_epi64(tt_u0, tt_w0); \
    (vk0) = _mm256_permute2x128_si256(tt_t00, tt_t01, 0x20); \
    (vm0) = _mm256_permute2x128_si256(tt_t00, tt_t01, 0x31); \
    __m256i tt_t10 = _mm256_unpacklo_epi64(tt_u1, tt_w1); \
    __m256i tt_t11 = _mm256_unpackhi_epi64(tt_u1, tt_w1); \
    (vk1) = _mm256_permute2x128_si256(tt_t10, tt_t11, 0x20); \
    (vm1) = _mm256_permute2x128_si256(tt_t10, tt_t11, 0x31); \
} while (0)

#define I64_SORT16_CORE(v0, v1, v2, v3) do { \
    I64_MM2(v0, v1, v2, v3); I64_MM2(v0, v2, v1, v3); I64_MM(v1, v2); \
    I64_R1_2(v0, v3, v1, v2); \
    I64_MM2(v0, v2, v1, v3); I64_MM2(v0, v1, v2, v3); \
    I64_R2_2(v0, v3, v1, v2); \
    I64_MM2(v0, v2, v1, v3); I64_MM2(v0, v1, v2, v3); \
    TRANSPOSE_4X4_I64(v0, v1, v2, v3); \
} while (0)

#define I64_SORT32_CORE(v0, v1, v2, v3, v4, v5, v6, v7) do { \
    I64_MM4(v0, v2, v1, v3, v4, v6, v5, v7); \
    I64_MM4(v0, v4, v1, v5, v2, v6, v3, v7); \
    I64_MM4(v0, v1, v2, v3, v4, v5, v6, v7); \
    I64_MM2(v2, v4, v3, v5); I64_MM2(v1, v4, v3, v6); \
    I64_MM2(v1, v2, v3, v4); I64_MM(v5, v6); \
    I64_R1_2(v0, v7, v1, v6); I64_R1_2(v2, v5, v3, v4); \
    I64_MM4(v0, v4, v1, v5, v2, v6, v3, v7); \
    I64_MM4(v0, v2, v1, v3, v4, v6, v5, v7); \
    I64_MM4(v0, v1, v2, v3, v4, v5, v6, v7); \
    I64_R2_2(v0, v7, v1, v6); I64_R2_2(v2, v5, v3, v4); \
    I64_MM4(v0, v4, v1, v5, v2, v6, v3, v7); \
    I64_MM4(v0, v2, v1, v3, v4, v6, v5, v7); \
    I64_MM4(v0, v1, v2, v3, v4, v5, v6, v7); \
    TRANSPOSE_4X4_I64(v0, v1, v2, v3); \
    TRANSPOSE_4X4_I64(v4, v5, v6, v7); \
} while (0)

#define I64_SORT16_BODY(LD, XO) do { \
    __m256i v0 = LD(x + 0), v1 = LD(x + 4), v2 = LD(x + 8), v3 = LD(x + 12); \
    I64_SORT16_CORE(v0, v1, v2, v3); \
    if (!down) { \
        STORE(x + 0, XO(v0)); STORE(x + 4, XO(v1)); STORE(x + 8, XO(v2)); STORE(x + 12, XO(v3)); \
    } else { \
        STORE(x + 0, XO(REV4_I64(v3))); STORE(x + 4, XO(REV4_I64(v2))); \
        STORE(x + 8, XO(REV4_I64(v1))); STORE(x + 12, XO(REV4_I64(v0))); \
    } \
} while (0)

#define I64_SORT32_BODY(LD, XO) do { \
    __m256i v0 = LD(x + 0),  v1 = LD(x + 4),  v2 = LD(x + 8),  v3 = LD(x + 12); \
    __m256i v4 = LD(x + 16), v5 = LD(x + 20), v6 = LD(x + 24), v7 = LD(x + 28); \
    I64_SORT32_CORE(v0, v1, v2, v3, v4, v5, v6, v7); \
    if (!down) { \
        STORE(x + 0,  XO(v0)); STORE(x + 4,  XO(v4)); STORE(x + 8,  XO(v1)); STORE(x + 12, XO(v5)); \
        STORE(x + 16, XO(v2)); STORE(x + 20, XO(v6)); STORE(x + 24, XO(v3)); STORE(x + 28, XO(v7)); \
    } else { \
        STORE(x + 28, XO(REV4_I64(v0))); STORE(x + 24, XO(REV4_I64(v4))); \
        STORE(x + 20, XO(REV4_I64(v1))); STORE(x + 16, XO(REV4_I64(v5))); \
        STORE(x + 12, XO(REV4_I64(v2))); STORE(x + 8,  XO(REV4_I64(v6))); \
        STORE(x + 4,  XO(REV4_I64(v3))); STORE(x + 0,  XO(REV4_I64(v7))); \
    } \
} while (0)

#define I64_ID(v) (v)

#if !defined(TTSORT_SUPERCOP_UINT64_ONLY) || TTSORT_MAX_STACK_BYTES >= 2048
TTSORT_NOINLINE static void I64_FN(sort_16)(int64_t *x, int down) {
    I64_SORT16_BODY(LOAD, I64_ID);
}
#endif

#ifndef TTSORT_SUPERCOP_UINT64_ONLY
TTSORT_NOINLINE static void I64_FN(sort_8to16)(int64_t *x, long long n) {
    __m256i v0 = LOAD(x + 0), v1 = LOAD(x + 4);
    __m256i v2 = tt64_load_clamped(x, 8, n), v3 = tt64_load_clamped(x, 12, n);
    I64_SORT16_CORE(v0, v1, v2, v3);
    tt64_store_clamped(x, 12, n, v3);
    tt64_store_clamped(x, 8, n, v2);
    STORE(x + 4, v1); STORE(x + 0, v0);
}
#endif

#if !defined(TTSORT_SUPERCOP_UINT64_ONLY) || TTSORT_MAX_STACK_BYTES >= 2048
TTSORT_NOINLINE static void I64_FN(sort_32)(int64_t *x, int down) {
    I64_SORT32_BODY(LOAD, I64_ID);
}
#endif

#ifndef TTSORT_SUPERCOP_UINT64_ONLY
TTSORT_NOINLINE static void I64_FN(sort_16to32)(int64_t *x, long long n) {
    __m256i v0 = LOAD(x + 0), v1 = LOAD(x + 4), v2 = LOAD(x + 8), v3 = LOAD(x + 12);
    __m256i v4 = tt64_load_clamped(x, 16, n), v5 = tt64_load_clamped(x, 20, n);
    __m256i v6 = tt64_load_clamped(x, 24, n), v7 = tt64_load_clamped(x, 28, n);
    I64_SORT32_CORE(v0, v1, v2, v3, v4, v5, v6, v7);
    tt64_store_clamped(x, 28, n, v7); tt64_store_clamped(x, 24, n, v3);
    tt64_store_clamped(x, 20, n, v6); tt64_store_clamped(x, 16, n, v2);
    STORE(x + 12, v5); STORE(x + 8, v1); STORE(x + 4, v4); STORE(x + 0, v0);
}
#endif

#ifndef TTSORT_SUPERCOP_INT64_ONLY
#define I64_LDX(p) _mm256_xor_si256(LOAD(p), sign)
#define I64_XOV(v) _mm256_xor_si256((v), xout)

TTSORT_NOINLINE static void I64_FN(sort_16_x)(int64_t *x, int down, uint64_t xout_mask) {
    __m256i sign = I64_SIGN_VEC(), xout = _mm256_set1_epi64x((int64_t)xout_mask);
    I64_SORT16_BODY(I64_LDX, I64_XOV);
}

TTSORT_NOINLINE static void I64_FN(sort_8to16_x)(int64_t *x, long long n, uint64_t xout_mask) {
    __m256i sign = I64_SIGN_VEC(), xout = _mm256_set1_epi64x((int64_t)xout_mask);
    __m256i v0 = I64_LDX(x + 0), v1 = I64_LDX(x + 4);
    __m256i v2 = tt64_load_clamped_xor(x, 8, n), v3 = tt64_load_clamped_xor(x, 12, n);
    I64_SORT16_CORE(v0, v1, v2, v3);
    tt64_store_clamped_x(x, 12, n, v3, xout);
    tt64_store_clamped_x(x, 8, n, v2, xout);
    STORE(x + 4, I64_XOV(v1)); STORE(x + 0, I64_XOV(v0));
}

TTSORT_NOINLINE static void I64_FN(sort_32_x)(int64_t *x, int down, uint64_t xout_mask) {
    __m256i sign = I64_SIGN_VEC(), xout = _mm256_set1_epi64x((int64_t)xout_mask);
    I64_SORT32_BODY(I64_LDX, I64_XOV);
}

TTSORT_NOINLINE static void I64_FN(sort_16to32_x)(int64_t *x, long long n, uint64_t xout_mask) {
    __m256i sign = I64_SIGN_VEC(), xout = _mm256_set1_epi64x((int64_t)xout_mask);
    __m256i v0 = I64_LDX(x + 0), v1 = I64_LDX(x + 4), v2 = I64_LDX(x + 8), v3 = I64_LDX(x + 12);
    __m256i v4 = tt64_load_clamped_xor(x, 16, n), v5 = tt64_load_clamped_xor(x, 20, n);
    __m256i v6 = tt64_load_clamped_xor(x, 24, n), v7 = tt64_load_clamped_xor(x, 28, n);
    I64_SORT32_CORE(v0, v1, v2, v3, v4, v5, v6, v7);
    tt64_store_clamped_x(x, 28, n, v7, xout); tt64_store_clamped_x(x, 24, n, v3, xout);
    tt64_store_clamped_x(x, 20, n, v6, xout); tt64_store_clamped_x(x, 16, n, v2, xout);
    STORE(x + 12, I64_XOV(v5)); STORE(x + 8, I64_XOV(v1));
    STORE(x + 4,  I64_XOV(v4)); STORE(x + 0, I64_XOV(v0));
}

#undef I64_XOV
#undef I64_LDX
#endif
#undef I64_ID
#undef I64_SORT32_BODY
#undef I64_SORT16_BODY

#define I64_VMERGE8_MM(x0, x1, x2, x3, x4, x5, x6, x7) do { \
    I64_MM4((x0), (x4), (x1), (x5), (x2), (x6), (x3), (x7)); \
    I64_MM4((x0), (x2), (x1), (x3), (x4), (x6), (x5), (x7)); \
    I64_MM4((x0), (x1), (x2), (x3), (x4), (x5), (x6), (x7)); \
} while (0)

#define I64_L64_R1(i) do { \
    int o1 = 4 * (i), o2 = 4 * (7 - (i)); \
    __m256i a0 = LOAD(x + o1), b1 = LOAD(x + 32 + o2); \
    __m256i b0 = LOAD(x + o2), a1 = LOAD(x + 32 + o1); \
    I64_R1_2(a0, b1, b0, a1); \
    I64_MM2(a0, a1, b0, b1); \
    STORE(x + o1, a0); STORE(x + 32 + o1, a1); \
    STORE(x + o2, b0); STORE(x + 32 + o2, b1); \
} while (0)

#define I64_L64_V8(b) do { \
    __m256i x0=LOAD(x+(b)+0),  x1=LOAD(x+(b)+4),  x2=LOAD(x+(b)+8),  x3=LOAD(x+(b)+12); \
    __m256i x4=LOAD(x+(b)+16), x5=LOAD(x+(b)+20), x6=LOAD(x+(b)+24), x7=LOAD(x+(b)+28); \
    I64_VMERGE8_MM(x0, x1, x2, x3, x4, x5, x6, x7); \
    STORE(x+(b)+0,x0);  STORE(x+(b)+4,x1);  STORE(x+(b)+8,x2);  STORE(x+(b)+12,x3); \
    STORE(x+(b)+16,x4); STORE(x+(b)+20,x5); STORE(x+(b)+24,x6); STORE(x+(b)+28,x7); \
} while (0)

#define I64_L64_R2(i) do { \
    int o1 = 4 * (i), o2 = 4 * (7 - (i)); \
    __m256i a0 = LOAD(x + o1), b1 = LOAD(x + 32 + o2); \
    __m256i b0 = LOAD(x + o2), a1 = LOAD(x + 32 + o1); \
    I64_R2_2(a0, b1, b0, a1); \
    I64_MM2(a0, a1, b0, b1); \
    STORE(tmp + o1, a0); STORE(tmp + 32 + o1, a1); \
    STORE(tmp + o2, b0); STORE(tmp + 32 + o2, b1); \
} while (0)

#if defined(__GNUC__) || defined(__clang__)
#define I64_BARRIER() __asm__ volatile("" ::: "memory")
#else
#define I64_BARRIER() ((void)0)
#endif

#define I64_L64_UP(b, HAS_XOUT) do { \
    int off = (b) * 32, r = (b) * 8; \
    __m256i x0=LOAD(tmp+off+0),  x1=LOAD(tmp+off+4),  x2=LOAD(tmp+off+8),  x3=LOAD(tmp+off+12); \
    __m256i x4=LOAD(tmp+off+16), x5=LOAD(tmp+off+20), x6=LOAD(tmp+off+24), x7=LOAD(tmp+off+28); \
    I64_VMERGE8_MM(x0, x1, x2, x3, x4, x5, x6, x7); \
    TRANSPOSE_4X4_I64(x0, x1, x2, x3); \
    TRANSPOSE_4X4_I64(x4, x5, x6, x7); \
    if (HAS_XOUT) { \
        __m256i xout = _mm256_set1_epi64x((int64_t)xout_mask); \
        x0 = _mm256_xor_si256(x0, xout); x4 = _mm256_xor_si256(x4, xout); \
        x1 = _mm256_xor_si256(x1, xout); x5 = _mm256_xor_si256(x5, xout); \
        x2 = _mm256_xor_si256(x2, xout); x6 = _mm256_xor_si256(x6, xout); \
        x3 = _mm256_xor_si256(x3, xout); x7 = _mm256_xor_si256(x7, xout); \
    } \
    STORE(x + 0*16 + r, x0); STORE(x + 0*16 + r + 4, x4); \
    STORE(x + 1*16 + r, x1); STORE(x + 1*16 + r + 4, x5); \
    STORE(x + 2*16 + r, x2); STORE(x + 2*16 + r + 4, x6); \
    STORE(x + 3*16 + r, x3); STORE(x + 3*16 + r + 4, x7); \
} while (0)

#define I64_L64_DN(b, HAS_XOUT) do { \
    int off = (b) * 32, dr = 12 - (b) * 8; \
    __m256i x0=LOAD(tmp+off+0),  x1=LOAD(tmp+off+4),  x2=LOAD(tmp+off+8),  x3=LOAD(tmp+off+12); \
    __m256i x4=LOAD(tmp+off+16), x5=LOAD(tmp+off+20), x6=LOAD(tmp+off+24), x7=LOAD(tmp+off+28); \
    I64_VMERGE8_MM(x0, x1, x2, x3, x4, x5, x6, x7); \
    TRANSPOSE_4X4_I64(x0, x1, x2, x3); \
    TRANSPOSE_4X4_I64(x4, x5, x6, x7); \
    if (HAS_XOUT) { \
        __m256i xout = _mm256_set1_epi64x((int64_t)xout_mask); \
        x0 = _mm256_xor_si256(x0, xout); x4 = _mm256_xor_si256(x4, xout); \
        x1 = _mm256_xor_si256(x1, xout); x5 = _mm256_xor_si256(x5, xout); \
        x2 = _mm256_xor_si256(x2, xout); x6 = _mm256_xor_si256(x6, xout); \
        x3 = _mm256_xor_si256(x3, xout); x7 = _mm256_xor_si256(x7, xout); \
    } \
    STORE(x + 3*16 + dr, REV4_I64(x0)); STORE(x + 3*16 + dr - 4, REV4_I64(x4)); \
    STORE(x + 2*16 + dr, REV4_I64(x1)); STORE(x + 2*16 + dr - 4, REV4_I64(x5)); \
    STORE(x + 1*16 + dr, REV4_I64(x2)); STORE(x + 1*16 + dr - 4, REV4_I64(x6)); \
    STORE(x + 0*16 + dr, REV4_I64(x3)); STORE(x + 0*16 + dr - 4, REV4_I64(x7)); \
} while (0)

#define I64_LEAF64_BODY(VS16_FN, HAS_XOUT) do { \
    TTSORT_ALIGN64 int64_t tmp[64]; \
    VS16_FN(x); \
    I64_L64_R1(0); I64_BARRIER(); I64_L64_R1(1); I64_BARRIER(); \
    I64_L64_R1(2); I64_BARRIER(); I64_L64_R1(3); I64_BARRIER(); \
    I64_L64_V8(0); I64_BARRIER(); I64_L64_V8(32); I64_BARRIER(); \
    I64_L64_R2(0); I64_BARRIER(); I64_L64_R2(1); I64_BARRIER(); \
    I64_L64_R2(2); I64_BARRIER(); I64_L64_R2(3); I64_BARRIER(); \
    if (!down) { \
        I64_L64_UP(0, HAS_XOUT); I64_BARRIER(); I64_L64_UP(1, HAS_XOUT); \
    } else { \
        I64_L64_DN(0, HAS_XOUT); I64_BARRIER(); I64_L64_DN(1, HAS_XOUT); \
    } \
    ttsort_secure_zero(tmp, sizeof tmp); \
} while (0)

#if !defined(TTSORT_SUPERCOP_UINT64_ONLY) || TTSORT_MAX_STACK_BYTES >= 2048
TTSORT_NOINLINE static void I64_FN(leaf_64)(int64_t *x, int down) {
    uint64_t xout_mask = 0; (void)xout_mask;
    I64_LEAF64_BODY(I64_FN(vs16), 0);
}
#endif

#ifndef TTSORT_SUPERCOP_INT64_ONLY
TTSORT_NOINLINE static void I64_FN(leaf_64_x)(int64_t *x, int down, uint64_t xout_mask) {
    I64_LEAF64_BODY(I64_FN(vs16_xor), 1);
}
#endif
#undef I64_BARRIER
#undef I64_LEAF64_BODY
#undef I64_L64_DN
#undef I64_L64_UP
#undef I64_L64_R2
#undef I64_L64_V8
#undef I64_L64_R1

#if I64_HAS_VPM
/* 8-register L1-staged 3-stage bitonic-R pass: byte-stride SIB addressing keeps
 * all 8 row offsets in 2 GPRs (b, 3*b) for near-zero GPR and YMM stack traffic. */
#define DEF_I64_R_3ST8(NAME, R2_MACRO) \
TTSORT_NOINLINE static void NAME(int64_t *src, int64_t *dst, long long M) { \
    long long P = M >> 3; \
    size_t b = (size_t)P * 32u, b3 = b * 3u; \
    TTSORT_ALIGN64 int64_t tb[32]; \
    uint8_t *s1 = (uint8_t *)src, *s2 = (uint8_t *)src + (size_t)(P - 1) * 32u; \
    uint8_t *d1 = (uint8_t *)dst, *d2 = (uint8_t *)dst + (size_t)(P - 1) * 32u; \
    for (long long i = 0; i < (P >> 1); i++, s1 += 32, s2 -= 32, d1 += 32, d2 -= 32) { \
        uint8_t *s1h = s1 + 4u * b, *s2h = s2 + 4u * b; \
        __m256i a0 = LOAD(s1),          t0 = LOAD(s2h + b3); \
        __m256i a1 = LOAD(s1 + b),      t1 = LOAD(s2h + 2u * b); \
        R2_MACRO(a0, t0, a1, t1); STORE(tb + 28, t0); STORE(tb + 24, t1); \
        __m256i a2 = LOAD(s1 + 2u * b), t2 = LOAD(s2h + b); \
        __m256i a3 = LOAD(s1 + b3),     t3 = LOAD(s2h); \
        R2_MACRO(a2, t2, a3, t3); STORE(tb + 20, t2); STORE(tb + 16, t3); \
        __m256i a7 = LOAD(s1h + b3);     t0 = LOAD(s2); \
        __m256i a6 = LOAD(s1h + 2u * b); t1 = LOAD(s2 + b); \
        R2_MACRO(t0, a7, t1, a6); STORE(tb + 0,  t0); STORE(tb + 4,  t1); \
        __m256i a5 = LOAD(s1h + b);      t2 = LOAD(s2 + 2u * b); \
        __m256i a4 = LOAD(s1h);          t3 = LOAD(s2 + b3); \
        R2_MACRO(t2, a5, t3, a4); STORE(tb + 8,  t2); STORE(tb + 12, t3); \
        I64_VMERGE8_MM(a0, a1, a2, a3, a4, a5, a6, a7); \
        uint8_t *d1h = d1 + 4u * b; \
        STORE(d1, a0); STORE(d1 + b, a1); STORE(d1 + 2u * b, a2); STORE(d1 + b3, a3); \
        STORE(d1h, a4); STORE(d1h + b, a5); STORE(d1h + 2u * b, a6); STORE(d1h + b3, a7); \
        a0 = LOAD(tb + 0);  a1 = LOAD(tb + 4);  a2 = LOAD(tb + 8);  a3 = LOAD(tb + 12); \
        a4 = LOAD(tb + 16); a5 = LOAD(tb + 20); a6 = LOAD(tb + 24); a7 = LOAD(tb + 28); \
        I64_VMERGE8_MM(a0, a1, a2, a3, a4, a5, a6, a7); \
        uint8_t *d2h = d2 + 4u * b; \
        STORE(d2, a0); STORE(d2 + b, a1); STORE(d2 + 2u * b, a2); STORE(d2 + b3, a3); \
        STORE(d2h, a4); STORE(d2h + b, a5); STORE(d2h + 2u * b, a6); STORE(d2h + b3, a7); \
    } \
    ttsort_secure_zero(tb, sizeof tb); \
}
DEF_I64_R_3ST8(I64_FN(r1_3st8), I64_R1_2)
DEF_I64_R_3ST8(I64_FN(r2_3st8), I64_R2_2)
#undef DEF_I64_R_3ST8

#if defined(TTSORT_NO_MALLOC) && TTSORT_MAX_STACK_BYTES < 32768
#define DEF_I64_VMERGE_TRANSPOSE_IP(NAME, XOR_OUT) \
static void NAME(int64_t *x, long long M, int down) { \
    if (M == 8) { \
        __m256i x0 = LOAD(x + 0),  x1 = LOAD(x + 4),  x2 = LOAD(x + 8),  x3 = LOAD(x + 12); \
        __m256i x4 = LOAD(x + 16), x5 = LOAD(x + 20), x6 = LOAD(x + 24), x7 = LOAD(x + 28); \
        I64_VMERGE8_MM(x0, x1, x2, x3, x4, x5, x6, x7); \
        TRANSPOSE_4X4_I64(x0, x1, x2, x3); \
        TRANSPOSE_4X4_I64(x4, x5, x6, x7); \
        if (XOR_OUT) { \
            __m256i sign = I64_SIGN_VEC(); \
            x0 = _mm256_xor_si256(x0, sign); x1 = _mm256_xor_si256(x1, sign); \
            x2 = _mm256_xor_si256(x2, sign); x3 = _mm256_xor_si256(x3, sign); \
            x4 = _mm256_xor_si256(x4, sign); x5 = _mm256_xor_si256(x5, sign); \
            x6 = _mm256_xor_si256(x6, sign); x7 = _mm256_xor_si256(x7, sign); \
        } \
        if (!down) { \
            STORE(x + 0, x0);  STORE(x + 4, x1);  STORE(x + 8, x2);  STORE(x + 12, x3); \
            STORE(x + 16, x4); STORE(x + 20, x5); STORE(x + 24, x6); STORE(x + 28, x7); \
        } else { \
            STORE(x + 0, REV4_I64(x0));  STORE(x + 4, REV4_I64(x1)); \
            STORE(x + 8, REV4_I64(x2));  STORE(x + 12, REV4_I64(x3)); \
            STORE(x + 16, REV4_I64(x4)); STORE(x + 20, REV4_I64(x5)); \
            STORE(x + 24, REV4_I64(x6)); STORE(x + 28, REV4_I64(x7)); \
        } \
        return; \
    } \
    if (M == 16) { \
        for (int i = 0; i < 32; i += 4) { \
            __m256i a = LOAD(x + i), b = LOAD(x + 32 + i); \
            I64_MM(a, b); \
            STORE(x + i, a); STORE(x + 32 + i, b); \
        } \
        NAME(x, 8, down); \
        NAME(x + 32, 8, down); \
        return; \
    } \
    if (M == 32) { \
        for (int i = 0; i < 32; i += 4) { \
            __m256i a0 = LOAD(x + i),      a1 = LOAD(x + 32 + i); \
            __m256i a2 = LOAD(x + 64 + i), a3 = LOAD(x + 96 + i); \
            I64_MM2(a0, a2, a1, a3); I64_MM2(a0, a1, a2, a3); \
            STORE(x + i, a0);      STORE(x + 32 + i, a1); \
            STORE(x + 64 + i, a2); STORE(x + 96 + i, a3); \
        } \
        for (int i = 0; i < 4; i++) NAME(x + 32 * i, 8, down); \
        return; \
    } \
    long long P = M >> 3, p = P * 4; \
    for (long long i = 0; i < p; i += 4) { \
        __m256i x0 = LOAD(x + i),         x1 = LOAD(x + p + i); \
        __m256i x2 = LOAD(x + 2 * p + i), x3 = LOAD(x + 3 * p + i); \
        __m256i x4 = LOAD(x + 4 * p + i), x5 = LOAD(x + 5 * p + i); \
        __m256i x6 = LOAD(x + 6 * p + i), x7 = LOAD(x + 7 * p + i); \
        I64_VMERGE8_MM(x0, x1, x2, x3, x4, x5, x6, x7); \
        STORE(x + i, x0);         STORE(x + p + i, x1); \
        STORE(x + 2 * p + i, x2); STORE(x + 3 * p + i, x3); \
        STORE(x + 4 * p + i, x4); STORE(x + 5 * p + i, x5); \
        STORE(x + 6 * p + i, x6); STORE(x + 7 * p + i, x7); \
    } \
    for (int i = 0; i < 8; i++) NAME(x + p * i, P, down); \
}
DEF_I64_VMERGE_TRANSPOSE_IP(I64_FN(vmerge_transpose_ip), 0)
#ifndef TTSORT_SUPERCOP_INT64_ONLY
DEF_I64_VMERGE_TRANSPOSE_IP(I64_FN(vmerge_transpose_ip_xor), 1)
#endif
#undef DEF_I64_VMERGE_TRANSPOSE_IP
#endif

#if TTSORT_MAX_STACK_BYTES >= 4096
#define DEF_I64_VMERGE_TRANSPOSE(NAME, XOR_OUT) \
static void NAME(int64_t *tmp, int64_t *out, long long M, long long M_tot, long long rb, int down) { \
    if (M == 8) { \
        __m256i x0 = LOAD(tmp + 0),  x1 = LOAD(tmp + 4),  x2 = LOAD(tmp + 8),  x3 = LOAD(tmp + 12); \
        __m256i x4 = LOAD(tmp + 16), x5 = LOAD(tmp + 20), x6 = LOAD(tmp + 24), x7 = LOAD(tmp + 28); \
        I64_VMERGE8_MM(x0, x1, x2, x3, x4, x5, x6, x7); \
        TRANSPOSE_4X4_I64(x0, x1, x2, x3); \
        TRANSPOSE_4X4_I64(x4, x5, x6, x7); \
        if (XOR_OUT) { \
            __m256i sign = I64_SIGN_VEC(); \
            x0 = _mm256_xor_si256(x0, sign); x1 = _mm256_xor_si256(x1, sign); \
            x2 = _mm256_xor_si256(x2, sign); x3 = _mm256_xor_si256(x3, sign); \
            x4 = _mm256_xor_si256(x4, sign); x5 = _mm256_xor_si256(x5, sign); \
            x6 = _mm256_xor_si256(x6, sign); x7 = _mm256_xor_si256(x7, sign); \
        } \
        if (!down) { \
            STORE(out + 0 * M_tot + rb, x0); STORE(out + 0 * M_tot + rb + 4, x4); \
            STORE(out + 1 * M_tot + rb, x1); STORE(out + 1 * M_tot + rb + 4, x5); \
            STORE(out + 2 * M_tot + rb, x2); STORE(out + 2 * M_tot + rb + 4, x6); \
            STORE(out + 3 * M_tot + rb, x3); STORE(out + 3 * M_tot + rb + 4, x7); \
        } else { \
            long long dr = M_tot - 4 - rb; \
            STORE(out + 3 * M_tot + dr, REV4_I64(x0)); STORE(out + 3 * M_tot + dr - 4, REV4_I64(x4)); \
            STORE(out + 2 * M_tot + dr, REV4_I64(x1)); STORE(out + 2 * M_tot + dr - 4, REV4_I64(x5)); \
            STORE(out + 1 * M_tot + dr, REV4_I64(x2)); STORE(out + 1 * M_tot + dr - 4, REV4_I64(x6)); \
            STORE(out + 0 * M_tot + dr, REV4_I64(x3)); STORE(out + 0 * M_tot + dr - 4, REV4_I64(x7)); \
        } \
        return; \
    } \
    if (M == 16) { \
        for (int i = 0; i < 32; i += 4) { \
            __m256i a = LOAD(tmp + i), b = LOAD(tmp + 32 + i); \
            I64_MM(a, b); \
            STORE(tmp + i, a); STORE(tmp + 32 + i, b); \
        } \
        NAME(tmp, out, 8, M_tot, rb, down); \
        NAME(tmp + 32, out, 8, M_tot, rb + 8, down); \
        return; \
    } \
    if (M == 32) { \
        for (int i = 0; i < 32; i += 4) { \
            __m256i a0 = LOAD(tmp + i),      a1 = LOAD(tmp + 32 + i); \
            __m256i a2 = LOAD(tmp + 64 + i), a3 = LOAD(tmp + 96 + i); \
            I64_MM2(a0, a2, a1, a3); I64_MM2(a0, a1, a2, a3); \
            STORE(tmp + i, a0);      STORE(tmp + 32 + i, a1); \
            STORE(tmp + 64 + i, a2); STORE(tmp + 96 + i, a3); \
        } \
        for (int i = 0; i < 4; i++) NAME(tmp + 32 * i, out, 8, M_tot, rb + 8 * i, down); \
        return; \
    } \
    long long P = M >> 3, p = P * 4; \
    for (long long i = 0; i < p; i += 4) { \
        __m256i x0 = LOAD(tmp + i),         x1 = LOAD(tmp + p + i); \
        __m256i x2 = LOAD(tmp + 2 * p + i), x3 = LOAD(tmp + 3 * p + i); \
        __m256i x4 = LOAD(tmp + 4 * p + i), x5 = LOAD(tmp + 5 * p + i); \
        __m256i x6 = LOAD(tmp + 6 * p + i), x7 = LOAD(tmp + 7 * p + i); \
        I64_VMERGE8_MM(x0, x1, x2, x3, x4, x5, x6, x7); \
        STORE(tmp + i, x0);         STORE(tmp + p + i, x1); \
        STORE(tmp + 2 * p + i, x2); STORE(tmp + 3 * p + i, x3); \
        STORE(tmp + 4 * p + i, x4); STORE(tmp + 5 * p + i, x5); \
        STORE(tmp + 6 * p + i, x6); STORE(tmp + 7 * p + i, x7); \
    } \
    for (int i = 0; i < 8; i++) NAME(tmp + p * i, out, P, M_tot, rb + P * i, down); \
}
DEF_I64_VMERGE_TRANSPOSE(I64_FN(vmerge_transpose), 0)
#ifndef TTSORT_SUPERCOP_INT64_ONLY
DEF_I64_VMERGE_TRANSPOSE(I64_FN(vmerge_transpose_xor), 1)
#endif
#undef DEF_I64_VMERGE_TRANSPOSE
#endif

#define DEF_I64_R_1ST2(NAME, R2_MACRO) \
TTSORT_NOINLINE static void NAME(int64_t *src, int64_t *dst, long long M) { \
    long long H = M >> 1, h = H * 4; \
    for (long long i = 0; i < (H >> 1); i++) { \
        long long o1 = i * 4, o2 = (H - 1 - i) * 4; \
        __m256i a0 = LOAD(src + o1), b1 = LOAD(src + h + o2); \
        __m256i b0 = LOAD(src + o2), a1 = LOAD(src + h + o1); \
        R2_MACRO(a0, b1, b0, a1); \
        I64_MM2(a0, a1, b0, b1); \
        STORE(dst + o1, a0); STORE(dst + h + o1, a1); \
        STORE(dst + o2, b0); STORE(dst + h + o2, b1); \
    } \
}

#define DEF_I64_R_2ST4(NAME, R2_MACRO) \
TTSORT_NOINLINE static void NAME(int64_t *src, int64_t *dst, long long M) { \
    long long Q = M >> 2, q = Q * 4; \
    for (long long i = 0; i < (Q >> 1); i++) { \
        long long o1 = i * 4, o2 = (Q - 1 - i) * 4; \
        __m256i a0 = LOAD(src + 0*q + o1), b3 = LOAD(src + 3*q + o2); \
        __m256i a1 = LOAD(src + 1*q + o1), b2 = LOAD(src + 2*q + o2); \
        R2_MACRO(a0, b3, a1, b2); \
        __m256i b0 = LOAD(src + 0*q + o2), a3 = LOAD(src + 3*q + o1); \
        __m256i b1 = LOAD(src + 1*q + o2), a2 = LOAD(src + 2*q + o1); \
        R2_MACRO(b0, a3, b1, a2); \
        I64_MM4(a0, a2, a1, a3, b0, b2, b1, b3); \
        I64_MM4(a0, a1, a2, a3, b0, b1, b2, b3); \
        STORE(dst + 0*q + o1, a0); STORE(dst + 1*q + o1, a1); STORE(dst + 2*q + o1, a2); STORE(dst + 3*q + o1, a3); \
        STORE(dst + 0*q + o2, b0); STORE(dst + 1*q + o2, b1); STORE(dst + 2*q + o2, b2); STORE(dst + 3*q + o2, b3); \
    } \
}

DEF_I64_R_1ST2(I64_FN(r1_1st2), I64_R1_2)
DEF_I64_R_1ST2(I64_FN(r2_1st2), I64_R2_2)
DEF_I64_R_2ST4(I64_FN(r1_2st4), I64_R1_2)
DEF_I64_R_2ST4(I64_FN(r2_2st4), I64_R2_2)
#undef DEF_I64_R_1ST2
#undef DEF_I64_R_2ST4

#if TTSORT_MAX_STACK_BYTES >= 4096
#define DEF_I64_R_ST3(NAME, R_MACRO, R2_MACRO) \
TTSORT_NOINLINE static void NAME(int64_t *src, int64_t *dst, long long R) { \
    long long r = R * 4; \
    for (long long i = 0; i < (R >> 1); i++) { \
        long long o1 = i * 4, o2 = (R - 1 - i) * 4; \
        __m256i a0 = LOAD(src + 0*r + o1), b2 = LOAD(src + 2*r + o2); \
        __m256i a1 = LOAD(src + 1*r + o1), b1 = LOAD(src + 1*r + o2); \
        R2_MACRO(a0, b2, a1, b1); \
        __m256i b0 = LOAD(src + 0*r + o2), a2 = LOAD(src + 2*r + o1); R_MACRO(b0, a2); \
        I64_MM2(a0, a2, b0, b2); I64_MM2(a0, a1, b0, b1); I64_MM2(a1, a2, b1, b2); \
        STORE(dst + 0*r + o1, a0); STORE(dst + 1*r + o1, a1); STORE(dst + 2*r + o1, a2); \
        STORE(dst + 0*r + o2, b0); STORE(dst + 1*r + o2, b1); STORE(dst + 2*r + o2, b2); \
    } \
}

/* 6-register L1-staged 6-way cyclic bitonic-R pass (0 YMM spills on Intel & AMD). */
#define DEF_I64_R_ST6(NAME, R_MACRO, R2_MACRO) \
TTSORT_NOINLINE static void NAME(int64_t *src, int64_t *dst, long long R) { \
    size_t b = (size_t)R * 32u, b2 = b * 2u, b3 = b * 3u; \
    TTSORT_ALIGN64 int64_t tb[24]; \
    uint8_t *s1 = (uint8_t *)src, *s2 = (uint8_t *)src + (size_t)(R - 1) * 32u; \
    uint8_t *d1 = (uint8_t *)dst, *d2 = (uint8_t *)dst + (size_t)(R - 1) * 32u; \
    for (long long i = 0; i < (R >> 1); i++, s1 += 32, s2 -= 32, d1 += 32, d2 -= 32) { \
        uint8_t *s1h = s1 + b3, *s2h = s2 + b3; \
        __m256i a0 = LOAD(s1),      t0 = LOAD(s2h + b2); \
        __m256i a1 = LOAD(s1 + b),  t1 = LOAD(s2h + b); \
        R2_MACRO(a0, t0, a1, t1); STORE(tb + 20, t0); STORE(tb + 16, t1); \
        __m256i a2 = LOAD(s1 + b2), t2 = LOAD(s2h);      R_MACRO(a2, t2); STORE(tb + 12, t2); \
        __m256i a5 = LOAD(s1h + b2); t0 = LOAD(s2); \
        __m256i a4 = LOAD(s1h + b);  t1 = LOAD(s2 + b); \
        R2_MACRO(t0, a5, t1, a4); STORE(tb + 0,  t0); STORE(tb + 4,  t1); \
        __m256i a3 = LOAD(s1h);      t2 = LOAD(s2 + b2); R_MACRO(t2, a3); STORE(tb + 8,  t2); \
        I64_MM2(a0, a3, a1, a4); I64_MM(a2, a5); \
        I64_MM2(a0, a2, a3, a5); \
        I64_MM2(a0, a1, a3, a4); \
        I64_MM2(a1, a2, a4, a5); \
        uint8_t *d1h = d1 + b3; \
        STORE(d1, a0); STORE(d1 + b, a1); STORE(d1 + b2, a2); \
        STORE(d1h, a3); STORE(d1h + b, a4); STORE(d1h + b2, a5); \
        a0 = LOAD(tb + 0);  a1 = LOAD(tb + 4);  a2 = LOAD(tb + 8); \
        a3 = LOAD(tb + 12); a4 = LOAD(tb + 16); a5 = LOAD(tb + 20); \
        I64_MM2(a0, a3, a1, a4); I64_MM(a2, a5); \
        I64_MM2(a0, a2, a3, a5); \
        I64_MM2(a0, a1, a3, a4); \
        I64_MM2(a1, a2, a4, a5); \
        uint8_t *d2h = d2 + b3; \
        STORE(d2, a0); STORE(d2 + b, a1); STORE(d2 + b2, a2); \
        STORE(d2h, a3); STORE(d2h + b, a4); STORE(d2h + b2, a5); \
    } \
    ttsort_secure_zero(tb, sizeof tb); \
}

DEF_I64_R_ST3(I64_FN(r1_st3), I64_R1, I64_R1_2)
DEF_I64_R_ST3(I64_FN(r2_st3), I64_R2, I64_R2_2)
DEF_I64_R_ST6(I64_FN(r1_st6), I64_R1, I64_R1_2)
DEF_I64_R_ST6(I64_FN(r2_st6), I64_R2, I64_R2_2)
#undef DEF_I64_R_ST3
#undef DEF_I64_R_ST6
#endif /* TTSORT_MAX_STACK_BYTES >= 4096 */
#endif /* I64_HAS_VPM */

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void I64_FN(vpm_finish_buf_ex)(int64_t *x, int64_t *tmp, long long M,
                                                      int down, int xor_in, int xor_out) {
#ifndef TTSORT_SUPERCOP_INT64_ONLY
    if (xor_in) I64_FN(vpm_vsort_xor)(x, M);
    else
#else
    (void)xor_in; (void)xor_out;
#endif
    I64_FN(vpm_vsort)(x, M);
    int ctz = ttsort_ctz64((uint64_t)M);
    int mod3 = ctz - 3 * ((ctz * 43) >> 7);
    if (M >= 16 && mod3 == 1) {
        long long H = M >> 1, h = H * 4;
        I64_FN(r1_1st2)(x, x, M); I64_FN(vmerge_up)(x, H); I64_FN(vmerge_up)(x + h, H);
        I64_FN(r2_1st2)(x, tmp, M);
#ifndef TTSORT_SUPERCOP_INT64_ONLY
        if (xor_out) {
            I64_FN(vmerge_transpose_xor)(tmp, x, H, M, 0, down);
            I64_FN(vmerge_transpose_xor)(tmp + h, x, H, M, H, down);
            return;
        }
#endif
        I64_FN(vmerge_transpose)(tmp, x, H, M, 0, down);
        I64_FN(vmerge_transpose)(tmp + h, x, H, M, H, down);
        return;
    }
    if (M >= 32 && mod3 == 2) {
        long long Q = M >> 2, q = Q * 4;
        I64_FN(r1_2st4)(x, x, M); for (int i = 0; i < 4; i++) I64_FN(vmerge_up)(x + i * q, Q);
        I64_FN(r2_2st4)(x, tmp, M);
#ifndef TTSORT_SUPERCOP_INT64_ONLY
        if (xor_out) {
            for (int i = 0; i < 4; i++) I64_FN(vmerge_transpose_xor)(tmp + i * q, x, Q, M, i * Q, down);
            return;
        }
#endif
        for (int i = 0; i < 4; i++) I64_FN(vmerge_transpose)(tmp + i * q, x, Q, M, i * Q, down);
        return;
    }
    long long P = M >> 3, p = P * 4;
    I64_FN(r1_3st8)(x, x, M);
    for (int i = 0; i < 8; i++) I64_FN(vmerge_up)(x + p * i, P);
    I64_FN(r2_3st8)(x, tmp, M);
#ifndef TTSORT_SUPERCOP_INT64_ONLY
    if (xor_out) {
        for (int i = 0; i < 8; i++) I64_FN(vmerge_transpose_xor)(tmp + p * i, x, P, M, P * i, down);
        return;
    }
#endif
    for (int i = 0; i < 8; i++) I64_FN(vmerge_transpose)(tmp + p * i, x, P, M, P * i, down);
}

TTSORT_NOINLINE static void I64_FN(vpm_finish_buf_3x_ex)(int64_t *x, int64_t *tmp, long long M,
                                                         int down, int xor_in, int xor_out) {
#ifndef TTSORT_SUPERCOP_INT64_ONLY
    if (xor_in) I64_FN(vpm_vsort_xor)(x, M);
    else
#else
    (void)xor_in; (void)xor_out;
#endif
    I64_FN(vpm_vsort)(x, M);
    int ctz = ttsort_ctz64((uint64_t)M);
    int mod3 = ctz - 3 * ((ctz * 43) >> 7);
    if (mod3 == 1 && ctz >= 4) {
        long long R = 1LL << (ctz - 1), r = R * 4;
        I64_FN(r1_st6)(x, x, R); for (int i = 0; i < 6; i++) I64_FN(vmerge_up)(x + i * r, R);
        I64_FN(r2_st6)(x, tmp, R);
#ifndef TTSORT_SUPERCOP_INT64_ONLY
        if (xor_out) {
            for (int i = 0; i < 6; i++) I64_FN(vmerge_transpose_xor)(tmp + i * r, x, R, M, i * R, down);
            return;
        }
#endif
        for (int i = 0; i < 6; i++) I64_FN(vmerge_transpose)(tmp + i * r, x, R, M, i * R, down);
        return;
    }
    long long R = 1LL << ctz, r = R * 4;
    I64_FN(r1_st3)(x, x, R); for (int i = 0; i < 3; i++) I64_FN(vmerge_up)(x + i * r, R);
    I64_FN(r2_st3)(x, tmp, R);
#ifndef TTSORT_SUPERCOP_INT64_ONLY
    if (xor_out) {
        for (int i = 0; i < 3; i++) I64_FN(vmerge_transpose_xor)(tmp + i * r, x, R, M, i * R, down);
        return;
    }
#endif
    for (int i = 0; i < 3; i++) I64_FN(vmerge_transpose)(tmp + i * r, x, R, M, i * R, down);
}
#endif

#if defined(TTSORT_NO_MALLOC) && TTSORT_MAX_STACK_BYTES < 32768
TTSORT_NOINLINE static void I64_FN(vpm_finish_ip_ex)(int64_t *x, long long M, int down,
                                                     int xor_in, int xor_out) {
#ifndef TTSORT_SUPERCOP_INT64_ONLY
    if (xor_in) I64_FN(vpm_vsort_xor)(x, M);
    else
#else
    (void)xor_in; (void)xor_out;
#endif
    I64_FN(vpm_vsort)(x, M);
    int ctz = ttsort_ctz64((uint64_t)M);
    int mod3 = ctz - 3 * ((ctz * 43) >> 7);
    if (M >= 16 && mod3 == 1) {
        long long H = M >> 1, h = H * 4;
        I64_FN(r1_1st2)(x, x, M); I64_FN(vmerge_up)(x, H); I64_FN(vmerge_up)(x + h, H);
        I64_FN(r2_1st2)(x, x, M);
#ifndef TTSORT_SUPERCOP_INT64_ONLY
        if (xor_out) {
            I64_FN(vmerge_transpose_ip_xor)(x, H, down);
            I64_FN(vmerge_transpose_ip_xor)(x + h, H, down);
        } else
#endif
        {
            I64_FN(vmerge_transpose_ip)(x, H, down);
            I64_FN(vmerge_transpose_ip)(x + h, H, down);
        }
    } else if (M >= 32 && mod3 == 2) {
        long long Q = M >> 2, q = Q * 4;
        I64_FN(r1_2st4)(x, x, M); for (int i = 0; i < 4; i++) I64_FN(vmerge_up)(x + i * q, Q);
        I64_FN(r2_2st4)(x, x, M);
#ifndef TTSORT_SUPERCOP_INT64_ONLY
        if (xor_out) { for (int i = 0; i < 4; i++) I64_FN(vmerge_transpose_ip_xor)(x + i * q, Q, down); }
        else
#endif
        { for (int i = 0; i < 4; i++) I64_FN(vmerge_transpose_ip)(x + i * q, Q, down); }
    } else {
        long long P = M >> 3, p = P * 4;
        I64_FN(r1_3st8)(x, x, M);
        for (int i = 0; i < 8; i++) I64_FN(vmerge_up)(x + p * i, P);
        I64_FN(r2_3st8)(x, x, M);
#ifndef TTSORT_SUPERCOP_INT64_ONLY
        if (xor_out) { for (int i = 0; i < 8; i++) I64_FN(vmerge_transpose_ip_xor)(x + p * i, P, down); }
        else
#endif
        { for (int i = 0; i < 8; i++) I64_FN(vmerge_transpose_ip)(x + p * i, P, down); }
    }
    tt256_permute_32B_inplace((unsigned char *)x, M, 2, down);
}
#endif

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void I64_FN(vpm_leaf_small)(int64_t *x, long long n, int down, int xor_in, int xor_out) {
    TTSORT_ALIGN64 int64_t tmp[512];
    I64_FN(vpm_finish_buf_ex)(x, tmp, n >> 2, down, xor_in, xor_out);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
TTSORT_NOINLINE static void I64_FN(vpm_leaf_small_3x)(int64_t *x, long long n, int down, int xor_in, int xor_out) {
    TTSORT_ALIGN64 int64_t tmp[384];
    I64_FN(vpm_finish_buf_3x_ex)(x, tmp, n >> 2, down, xor_in, xor_out);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void I64_FN(vpm_leaf_l1)(int64_t *x, long long n, int down, int xor_in, int xor_out) {
    TTSORT_ALIGN64 int64_t tmp[4096];
    I64_FN(vpm_finish_buf_ex)(x, tmp, n >> 2, down, xor_in, xor_out);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
TTSORT_NOINLINE static void I64_FN(vpm_leaf_l1_3x)(int64_t *x, long long n, int down, int xor_in, int xor_out) {
    TTSORT_ALIGN64 int64_t tmp[3072];
    I64_FN(vpm_finish_buf_3x_ex)(x, tmp, n >> 2, down, xor_in, xor_out);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif

static int I64_FN(vpm_sort_3pow2_ex)(int64_t *x, long long n, int down, int xor_in, int xor_out) {
    if (n < 96) return 0;
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n <= 384) { I64_FN(vpm_leaf_small_3x)(x, n, down, xor_in, xor_out); return 1; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 3072) { I64_FN(vpm_leaf_l1_3x)(x, n, down, xor_in, xor_out); return 1; }
#endif
    (void)x; (void)down; (void)xor_in; (void)xor_out;
    return 0;
}

#ifndef TTSORT_SUPERCOP_UINT64_ONLY
static int I64_FN(vpm_sort_3pow2)(int64_t *x, long long n, int down) {
    return I64_FN(vpm_sort_3pow2_ex)(x, n, down, 0, 0);
}
#endif

#define I64_V32_CORE(v0, v1, v2, v3, v4, v5, v6, v7, down) do { \
    if (!(down)) { \
        I64_MM4(v0, v4, v1, v5, v2, v6, v3, v7); \
        I64_MM4(v0, v2, v1, v3, v4, v6, v5, v7); \
        I64_MM4(v0, v1, v2, v3, v4, v5, v6, v7); \
        TRANSPOSE_4X4_I64(v0, v1, v2, v3); TRANSPOSE_4X4_I64(v4, v5, v6, v7); \
        I64_MM4(v0, v2, v1, v3, v4, v6, v5, v7); \
        I64_MM4(v0, v1, v2, v3, v4, v5, v6, v7); \
        TRANSPOSE_4X4_I64(v0, v1, v2, v3); TRANSPOSE_4X4_I64(v4, v5, v6, v7); \
    } else { \
        I64_MM4(v4, v0, v5, v1, v6, v2, v7, v3); \
        I64_MM4(v2, v0, v3, v1, v6, v4, v7, v5); \
        I64_MM4(v1, v0, v3, v2, v5, v4, v7, v6); \
        TRANSPOSE_4X4_I64(v0, v1, v2, v3); TRANSPOSE_4X4_I64(v4, v5, v6, v7); \
        I64_MM4(v2, v0, v3, v1, v6, v4, v7, v5); \
        I64_MM4(v1, v0, v3, v2, v5, v4, v7, v6); \
        TRANSPOSE_4X4_I64(v0, v1, v2, v3); TRANSPOSE_4X4_I64(v4, v5, v6, v7); \
    } \
} while (0)

#if defined(__GNUC__) || defined(__clang__)
#define I64_BARRIER() __asm__ volatile("" ::: "memory")
#else
#define I64_BARRIER() ((void)0)
#endif

#define I64_V64_PHASE(x, down, XOR_OUT) do { \
    __m256i v0 = LOAD((x)+0),  b0 = LOAD((x)+32); \
    __m256i v1 = LOAD((x)+4),  b1 = LOAD((x)+36); \
    if (!(down)) I64_MM2(v0, b0, v1, b1); else I64_MM2(b0, v0, b1, v1); \
    STORE((x)+32, b0); STORE((x)+36, b1); I64_BARRIER(); \
    __m256i v2 = LOAD((x)+8);  b0 = LOAD((x)+40); \
    __m256i v3 = LOAD((x)+12); b1 = LOAD((x)+44); \
    if (!(down)) I64_MM2(v2, b0, v3, b1); else I64_MM2(b0, v2, b1, v3); \
    STORE((x)+40, b0); STORE((x)+44, b1); I64_BARRIER(); \
    __m256i v4 = LOAD((x)+16); b0 = LOAD((x)+48); \
    __m256i v5 = LOAD((x)+20); b1 = LOAD((x)+52); \
    if (!(down)) I64_MM2(v4, b0, v5, b1); else I64_MM2(b0, v4, b1, v5); \
    STORE((x)+48, b0); STORE((x)+52, b1); I64_BARRIER(); \
    __m256i v6 = LOAD((x)+24); b0 = LOAD((x)+56); \
    if (!(down)) I64_MM(v6, b0); else I64_MM(b0, v6); \
    STORE((x)+56, b0); I64_BARRIER(); \
    __m256i v7 = LOAD((x)+28); b0 = LOAD((x)+60); \
    if (!(down)) I64_MM(v7, b0); else I64_MM(b0, v7); \
    STORE((x)+60, b0); I64_BARRIER(); \
    I64_V32_CORE(v0, v1, v2, v3, v4, v5, v6, v7, (down)); \
    if (XOR_OUT) { \
        __m256i s = I64_SIGN_VEC(); \
        v0 = _mm256_xor_si256(v0, s); v1 = _mm256_xor_si256(v1, s); \
        v2 = _mm256_xor_si256(v2, s); v3 = _mm256_xor_si256(v3, s); \
        v4 = _mm256_xor_si256(v4, s); v5 = _mm256_xor_si256(v5, s); \
        v6 = _mm256_xor_si256(v6, s); v7 = _mm256_xor_si256(v7, s); \
    } \
    STORE((x)+0, v0);  STORE((x)+4, v1);  STORE((x)+8, v2);  STORE((x)+12, v3); \
    STORE((x)+16, v4); STORE((x)+20, v5); STORE((x)+24, v6); STORE((x)+28, v7); \
    I64_BARRIER(); \
    v0 = LOAD((x)+32); v1 = LOAD((x)+36); v2 = LOAD((x)+40); v3 = LOAD((x)+44); \
    v4 = LOAD((x)+48); v5 = LOAD((x)+52); v6 = LOAD((x)+56); v7 = LOAD((x)+60); \
    I64_V32_CORE(v0, v1, v2, v3, v4, v5, v6, v7, (down)); \
    if (XOR_OUT) { \
        __m256i s = I64_SIGN_VEC(); \
        v0 = _mm256_xor_si256(v0, s); v1 = _mm256_xor_si256(v1, s); \
        v2 = _mm256_xor_si256(v2, s); v3 = _mm256_xor_si256(v3, s); \
        v4 = _mm256_xor_si256(v4, s); v5 = _mm256_xor_si256(v5, s); \
        v6 = _mm256_xor_si256(v6, s); v7 = _mm256_xor_si256(v7, s); \
    } \
    STORE((x)+32, v0); STORE((x)+36, v1); STORE((x)+40, v2); STORE((x)+44, v3); \
    STORE((x)+48, v4); STORE((x)+52, v5); STORE((x)+56, v6); STORE((x)+60, v7); \
} while (0)

#define DEF_I64_V_LEAVES(V8, V16, V32, V64, XOR_OUT) \
TTSORT_NOINLINE static void I64_FN(V8)(int64_t *x, int down) { \
    __m256i h0 = LOAD(x), h1 = LOAD(x + 4), a, b, u, v; \
    if (!down) { \
        I64_MM(h0, h1); \
        a = _mm256_permute2x128_si256(h0, h1, 0x20); b = _mm256_permute2x128_si256(h0, h1, 0x31); \
        I64_MM(a, b); \
        u = _mm256_unpacklo_epi64(a, b); \
        v = _mm256_unpackhi_epi64(a, b); \
        I64_MM(u, v); \
    } else { \
        I64_MM(h1, h0); \
        a = _mm256_permute2x128_si256(h0, h1, 0x20); b = _mm256_permute2x128_si256(h0, h1, 0x31); \
        I64_MM(b, a); \
        u = _mm256_unpacklo_epi64(a, b); \
        v = _mm256_unpackhi_epi64(a, b); \
        I64_MM(v, u); \
    } \
    a = _mm256_unpacklo_epi64(u, v); \
    b = _mm256_unpackhi_epi64(u, v); \
    __m256i o0 = _mm256_permute2x128_si256(a, b, 0x20); \
    __m256i o1 = _mm256_permute2x128_si256(a, b, 0x31); \
    if (XOR_OUT) { __m256i s = I64_SIGN_VEC(); o0 = _mm256_xor_si256(o0, s); o1 = _mm256_xor_si256(o1, s); } \
    STORE(x, o0); STORE(x + 4, o1); \
} \
TTSORT_NOINLINE static void I64_FN(V16)(int64_t *x, int down) { \
    __m256i v0 = LOAD(x), v1 = LOAD(x+4), v2 = LOAD(x+8), v3 = LOAD(x+12); \
    if (!down) { \
        I64_MM2(v0, v2, v1, v3); I64_MM2(v0, v1, v2, v3); \
        TRANSPOSE_4X4_I64(v0, v1, v2, v3); \
        I64_MM2(v0, v2, v1, v3); I64_MM2(v0, v1, v2, v3); \
        TRANSPOSE_4X4_I64(v0, v1, v2, v3); \
    } else { \
        I64_MM2(v2, v0, v3, v1); I64_MM2(v1, v0, v3, v2); \
        TRANSPOSE_4X4_I64(v0, v1, v2, v3); \
        I64_MM2(v2, v0, v3, v1); I64_MM2(v1, v0, v3, v2); \
        TRANSPOSE_4X4_I64(v0, v1, v2, v3); \
    } \
    if (XOR_OUT) { \
        __m256i s = I64_SIGN_VEC(); \
        v0 = _mm256_xor_si256(v0, s); v1 = _mm256_xor_si256(v1, s); \
        v2 = _mm256_xor_si256(v2, s); v3 = _mm256_xor_si256(v3, s); \
    } \
    STORE(x, v0); STORE(x+4, v1); STORE(x+8, v2); STORE(x+12, v3); \
} \
TTSORT_NOINLINE static void I64_FN(V32)(int64_t *x, int down) { \
    __m256i v0 = LOAD(x),    v1 = LOAD(x+4),  v2 = LOAD(x+8),  v3 = LOAD(x+12); \
    __m256i v4 = LOAD(x+16), v5 = LOAD(x+20), v6 = LOAD(x+24), v7 = LOAD(x+28); \
    I64_V32_CORE(v0, v1, v2, v3, v4, v5, v6, v7, down); \
    if (XOR_OUT) { \
        __m256i s = I64_SIGN_VEC(); \
        v0 = _mm256_xor_si256(v0, s); v1 = _mm256_xor_si256(v1, s); \
        v2 = _mm256_xor_si256(v2, s); v3 = _mm256_xor_si256(v3, s); \
        v4 = _mm256_xor_si256(v4, s); v5 = _mm256_xor_si256(v5, s); \
        v6 = _mm256_xor_si256(v6, s); v7 = _mm256_xor_si256(v7, s); \
    } \
    STORE(x, v0);    STORE(x+4, v1);  STORE(x+8, v2);  STORE(x+12, v3); \
    STORE(x+16, v4); STORE(x+20, v5); STORE(x+24, v6); STORE(x+28, v7); \
} \
TTSORT_NOINLINE static void I64_FN(V64)(int64_t *x, int down) { \
    if (!down) { I64_V64_PHASE(x, 0, XOR_OUT); } \
    else       { I64_V64_PHASE(x, 1, XOR_OUT); } \
}

DEF_I64_V_LEAVES(V_8, V_16, V_32, V_64, 0)
#ifndef TTSORT_SUPERCOP_INT64_ONLY
DEF_I64_V_LEAVES(V_8_xout, V_16_xout, V_32_xout, V_64_xout, 1)
#endif
#undef DEF_I64_V_LEAVES

#define DEF_I64_V_POW2(NAME, V8, V16, V32, V64, XOR_OUT) \
TTSORT_NOINLINE static void I64_FN(NAME)(int64_t *x, long long n, int down) { \
    if (n <= 1) { if ((XOR_OUT) && n == 1) x[0] = (int64_t)((uint64_t)x[0] ^ I64_SIGN_U64); return; } \
    if (n == 2) { \
        if (!down) SCALAR_MINMAX64(x[0], x[1]); else SCALAR_MINMAX64(x[1], x[0]); \
        if (XOR_OUT) { \
            x[0] = (int64_t)((uint64_t)x[0] ^ I64_SIGN_U64); \
            x[1] = (int64_t)((uint64_t)x[1] ^ I64_SIGN_U64); \
        } \
        return; \
    } \
    if (n == 4) { \
        __m256i v = I64_FN(V_4_reg)(LOAD(x)); \
        if (down) v = REV4_I64(v); \
        if (XOR_OUT) v = _mm256_xor_si256(v, I64_SIGN_VEC()); \
        STORE(x, v); \
        return; \
    } \
    if (n == 8)   { I64_FN(V8)(x, down); return; } \
    if (n == 16)  { I64_FN(V16)(x, down); return; } \
    if (n == 32)  { I64_FN(V32)(x, down); return; } \
    if (n == 64)  { I64_FN(V64)(x, down); return; } \
    if (n == 128) { I64_FN(2stage_4)(x, 32, down); for (int i = 0; i < 4; i++) I64_FN(V32)(x + 32 * i, down); return; } \
    if (n >= 32768) { \
        long long p = n >> 2; \
        I64_FN(2stage_4)(x, p, down); \
        for (int i = 0; i < 4; i++) I64_FN(NAME)(x + p * i, p, down); \
        return; \
    } \
    long long p = n >> 3; \
    if (!down) I64_FN(3stage_8_up)(x, p, p); else I64_FN(3stage_8_down)(x, p); \
    for (int i = 0; i < 8; i++) I64_FN(NAME)(x + p * i, p, down); \
}

DEF_I64_V_POW2(V_pow2, V_8, V_16, V_32, V_64, 0)
#ifndef TTSORT_SUPERCOP_INT64_ONLY
DEF_I64_V_POW2(V_pow2_xout, V_8_xout, V_16_xout, V_32_xout, V_64_xout, 1)
#endif
#undef DEF_I64_V_POW2

#if !defined(TTSORT_SUPERCOP_UINT64_ONLY) || TTSORT_MAX_STACK_BYTES >= 2048
TTSORT_NOINLINE static void I64_FN(sort_pow2)(int64_t *x, long long n, int down) {
    if (n <= 4)   { ttsort_sort_small64(x, 4); if (down) I64_FN(reverse)(x, 4); return; }
    if (n == 8)   { I64_FN(sort_8)(x, down); return; }
    if (n == 16)  { I64_FN(sort_16)(x, down); return; }
    if (n == 32)  { I64_FN(sort_32)(x, down); return; }
    if (n == 64)  { I64_FN(leaf_64)(x, down); return; }
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n <= 512) { I64_FN(vpm_leaf_small)(x, n, down, 0, 0); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 4096) { I64_FN(vpm_leaf_l1)(x, n, down, 0, 0); return; }
#elif defined(TTSORT_NO_MALLOC)
    if (n <= 4096) { I64_FN(vpm_finish_ip_ex)(x, n >> 2, down, 0, 0); return; }
#endif
    long long h = n >> 1;
    I64_FN(sort_pow2)(x, h, !down);
    I64_FN(sort_pow2)(x + h, h, down);
    I64_FN(V_pow2)(x, n, down);
}
#endif

#ifndef TTSORT_SUPERCOP_UINT64_ONLY
#if TTSORT_MAX_STACK_BYTES >= 2048
TTSORT_NOINLINE static void I64_FN(sort_pad)(int64_t *x, long long n, long long cap) {
    TTSORT_ALIGN64 int64_t buf[256];
    tt64_pad_in(buf, x, n, cap);
    I64_FN(sort_pow2)(buf, cap, 0);
    tt64_pad_out(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void I64_FN(sort_pad_3x_small)(int64_t *x, long long n, long long cap) {
    TTSORT_ALIGN64 int64_t buf[384];
    tt64_pad_in(buf, x, n, cap);
    I64_FN(vpm_leaf_small_3x)(buf, cap, 0, 0, 0);
    tt64_pad_out(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void I64_FN(sort_pad_3x_l1)(int64_t *x, long long n, long long cap) {
    TTSORT_ALIGN64 int64_t buf[1536];
    tt64_pad_in(buf, x, n, cap);
    I64_FN(vpm_leaf_l1_3x)(buf, cap, 0, 0, 0);
    tt64_pad_out(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif

#define PUB_PFX           I64_PFX
#define PUB_B             I64_PUB
#define PUB_BITS          64
#define PUB_VEC           __m256i
#define PUB_LANES         4
#define PUB_LOAD          LOAD
#define PUB_STORE         STORE
#define PUB_SET1          _mm256_set1_epi64x
#define PUB_XOR           _mm256_xor_si256
#define PUB_FLOAT_FLIP    tt64_float_flip_vec
#define PUB_SKIP_UINT     1
#ifdef TTSORT_SUPERCOP_INT64_ONLY
#define PUB_SKIP_FLOAT    1
#endif
#define PUB_DOWN_POW2_MIN 8
#define PUB_Q_INIT        32
#define PUB_3Q4_MIN_N     512
#define PUB_SORT_POW2     I64_FN(sort_pow2)
#define PUB_SORT_3POW2    I64_FN(vpm_sort_3pow2)
#define PUB_V_POW2        I64_FN(V_pow2)
#define PUB_3STAGE_6_UP   I64_FN(3stage_6_up)
#define PUB_3STAGE_6_DOWN I64_FN(3stage_6_down)
#define PUB_V_SORT        I64_FN(V_sort)
#define PUB_REVERSE       I64_FN(reverse)
#include "ttsort_pub_sort.inc"

void I64_PUB_FN(int64)(int64_t *x, long long n) {
    if (n <= 1) return;
    if (!(n & (n - 1))) {
        switch (n) {
            case 2: case 4: ttsort_sort_small64(x, n); return;
            case 8:  I64_FN(sort_8)(x, 0); return;
            case 16: I64_FN(sort_16)(x, 0); return;
            case 32: I64_FN(sort_32)(x, 0); return;
            case 64: I64_FN(leaf_64)(x, 0); return;
            default: I64_FN(sort_pow2)(x, n, 0); return;
        }
    }
    if (n <= 7)   { ttsort_sort_small64(x, n); return; }
    if (n < 16)   { I64_FN(sort_8to16)(x, n); return; }
    if (n < 32)   { I64_FN(sort_16to32)(x, n); return; }
#if TTSORT_MAX_STACK_BYTES >= 2048
    if (n < 64)   { I64_FN(sort_pad)(x, n, 64); return; }
    if (n >= 97 && n < 128)  { I64_FN(sort_pad)(x, n, 128); return; }
    if (n >= 193 && n < 256) { I64_FN(sort_pad)(x, n, 256); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n >= 353 && n < 384) { I64_FN(sort_pad_3x_small)(x, n, 384); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n >= 689 && n < 768) { I64_FN(sort_pad_3x_l1)(x, n, 768); return; }
    if (n >= 1409 && n < 1536){ I64_FN(sort_pad_3x_l1)(x, n, 1536); return; }
#endif
    I64_FN(sort_tail)(x, n);
}
#endif /* !TTSORT_SUPERCOP_UINT64_ONLY */

#ifndef TTSORT_SUPERCOP_INT64_ONLY
TTSORT_NOINLINE static void I64_FN(sort_pow2_x)(int64_t *x, long long n, int down, int xor_out) {
    uint64_t xout_mask = xor_out ? I64_SIGN_U64 : 0ULL;
    if (n <= 4) {
        if (xor_out) {
            ttsort_sort_small_u64((uint64_t *)x, 4);
            if (down) I64_FN(reverse)(x, 4);
        } else {
            STORE(x, _mm256_xor_si256(LOAD(x), I64_SIGN_VEC()));
            ttsort_sort_small64(x, 4);
            if (down) I64_FN(reverse)(x, 4);
        }
        return;
    }
    if (n == 8)   { I64_FN(sort_8_x)(x, down, xout_mask); return; }
    if (n == 16)  { I64_FN(sort_16_x)(x, down, xout_mask); return; }
    if (n == 32)  { I64_FN(sort_32_x)(x, down, xout_mask); return; }
    if (n == 64)  { I64_FN(leaf_64_x)(x, down, xout_mask); return; }
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n <= 512) { I64_FN(vpm_leaf_small)(x, n, down, 1, xor_out); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 4096) { I64_FN(vpm_leaf_l1)(x, n, down, 1, xor_out); return; }
#elif defined(TTSORT_NO_MALLOC)
    if (n <= 4096) { I64_FN(vpm_finish_ip_ex)(x, n >> 2, down, 1, xor_out); return; }
#endif
    long long h = n >> 1;
    I64_FN(sort_pow2_x)(x, h, !down, 0);
    I64_FN(sort_pow2_x)(x + h, h, down, 0);
    if (xor_out) I64_FN(V_pow2_xout)(x, n, down);
    else         I64_FN(V_pow2)(x, n, down);
}

#if TTSORT_MAX_STACK_BYTES >= 2048
TTSORT_NOINLINE static void I64_FN(sort_pad_x)(int64_t *x, long long n, long long cap, uint64_t xout_mask) {
    TTSORT_ALIGN64 int64_t buf[256];
    tt64_pad_in_xor(buf, x, n, cap);
    I64_FN(sort_pow2)(buf, cap, 0);
    tt64_pad_out_x(x, buf, n, _mm256_set1_epi64x((int64_t)xout_mask));
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void I64_FN(sort_pad_3x_small_x)(int64_t *x, long long n, long long cap, uint64_t xout_mask) {
    TTSORT_ALIGN64 int64_t buf[384];
    tt64_pad_in_xor(buf, x, n, cap);
    I64_FN(vpm_leaf_small_3x)(buf, cap, 0, 0, 0);
    tt64_pad_out_x(x, buf, n, _mm256_set1_epi64x((int64_t)xout_mask));
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void I64_FN(sort_pad_3x_l1_x)(int64_t *x, long long n, long long cap, uint64_t xout_mask) {
    TTSORT_ALIGN64 int64_t buf[1536];
    tt64_pad_in_xor(buf, x, n, cap);
    I64_FN(vpm_leaf_l1_3x)(buf, cap, 0, 0, 0);
    tt64_pad_out_x(x, buf, n, _mm256_set1_epi64x((int64_t)xout_mask));
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif

static void I64_FN(sort_u64_ex)(int64_t *x, long long n, int xor_out);

static void I64_FN(sort_3q2_u64)(int64_t *x, long long q, int xor_out) {
    if (I64_FN(vpm_sort_3pow2_ex)(x, q + (q >> 1), 0, 1, xor_out)) return;
    long long r = q >> 2;
    I64_FN(sort_pow2_x)(x, 4 * r, 1, 0);
    I64_FN(sort_pow2_x)(x + 4 * r, 2 * r, 0, 0);
    I64_FN(3stage_6_up)(x, r, r);
    if (xor_out) {
        for (int i = 0; i < 6; i++) I64_FN(V_pow2_xout)(x + i * r, r, 0);
    } else {
        for (int i = 0; i < 6; i++) I64_FN(V_pow2)(x + i * r, r, 0);
    }
}

static inline void I64_FN(sort_tail_u64)(int64_t *x, long long n, int xor_out) {
    long long q = 32;
    while (q < n - q) q <<= 1;
    if (n == q + (q >> 1)) {
        I64_FN(sort_3q2_u64)(x, q, xor_out);
        return;
    }
    if (n >= 512 && n <= q + (q >> 1) + (q >> 2)) {
        long long m = (q >> 1) + (q >> 2);
        if (!I64_FN(vpm_sort_3pow2_ex)(x, m, 1, 1, 0)) {
            long long r = q >> 3;
            I64_FN(sort_pow2_x)(x, 4 * r, 0, 0);
            I64_FN(sort_pow2_x)(x + 4 * r, 2 * r, 1, 0);
            I64_FN(3stage_6_down)(x, r);
            for (int i = 0; i < 6; i++) I64_FN(V_pow2)(x + i * r, r, 1);
        }
        I64_FN(sort_u64_ex)(x + m, n - m, 0);
    } else {
        I64_FN(sort_pow2_x)(x, q, 1, 0);
        I64_FN(sort_u64_ex)(x + q, n - q, 0);
    }
    if (xor_out) I64_FN(V_sort_xout)(x, q, n);
    else         I64_FN(V_sort)(x, q, n);
}

static void I64_FN(sort_u64_ex)(int64_t *x, long long n, int xor_out) {
    if (n <= 0) return;
    if (n == 1) {
        if (!xor_out) x[0] = (int64_t)((uint64_t)x[0] ^ I64_SIGN_U64);
        return;
    }
    uint64_t xout_mask = xor_out ? I64_SIGN_U64 : 0ULL;
    if (!(n & (n - 1))) {
        switch (n) {
            case 2: case 4:
                if (xor_out) {
                    ttsort_sort_small_u64((uint64_t *)x, n);
                } else {
                    TTSORT_NOVEC
                    for (long long i = 0; i < n; i++) x[i] = (int64_t)((uint64_t)x[i] ^ I64_SIGN_U64);
                    ttsort_sort_small64(x, n);
                }
                return;
            case 8:  I64_FN(sort_8_x)(x, 0, xout_mask); return;
            case 16: I64_FN(sort_16_x)(x, 0, xout_mask); return;
            case 32: I64_FN(sort_32_x)(x, 0, xout_mask); return;
            case 64: I64_FN(leaf_64_x)(x, 0, xout_mask); return;
            default: I64_FN(sort_pow2_x)(x, n, 0, xor_out); return;
        }
    }
    if (n <= 7) {
        if (xor_out) {
            ttsort_sort_small_u64((uint64_t *)x, n);
        } else {
            TTSORT_NOVEC
            for (long long i = 0; i < n; i++) x[i] = (int64_t)((uint64_t)x[i] ^ I64_SIGN_U64);
            ttsort_sort_small64(x, n);
        }
        return;
    }
    if (n < 16)   { I64_FN(sort_8to16_x)(x, n, xout_mask); return; }
    if (n < 32)   { I64_FN(sort_16to32_x)(x, n, xout_mask); return; }
#if TTSORT_MAX_STACK_BYTES >= 2048
    if (n < 64)   { I64_FN(sort_pad_x)(x, n, 64, xout_mask); return; }
    if (n >= 97 && n < 128)  { I64_FN(sort_pad_x)(x, n, 128, xout_mask); return; }
    if (n >= 193 && n < 256) { I64_FN(sort_pad_x)(x, n, 256, xout_mask); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n >= 353 && n < 384) { I64_FN(sort_pad_3x_small_x)(x, n, 384, xout_mask); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n >= 689 && n < 768) { I64_FN(sort_pad_3x_l1_x)(x, n, 768, xout_mask); return; }
    if (n >= 1409 && n < 1536){ I64_FN(sort_pad_3x_l1_x)(x, n, 1536, xout_mask); return; }
#endif
    I64_FN(sort_tail_u64)(x, n, xor_out);
}

void I64_PUB_FN(uint64)(uint64_t *x, long long n) {
    if (n <= 1) return;
    I64_FN(sort_u64_ex)((int64_t *)x, n, 1);
}

void I64_PUB_FN(uint64_down)(uint64_t *x, long long n) {
    if (n <= 1) return;
    if (!(n & (n - 1)) && n >= 8) {
        I64_FN(sort_pow2_x)((int64_t *)x, n, 1, 1);
        return;
    }
    if (ttsort_is_3pow2(n) && I64_FN(vpm_sort_3pow2_ex)((int64_t *)x, n, 1, 1, 1)) return;
    I64_FN(sort_u64_ex)((int64_t *)x, n, 0);
    I64_FN(reverse_xor)((int64_t *)x, n);
}
#endif /* !TTSORT_SUPERCOP_INT64_ONLY */

#undef I64_V64_PHASE
#undef I64_V32_CORE
#undef I64_BARRIER
#undef I64_HAS_VPM
#undef I64_SIGN_U64
#undef I64_SIGN_VEC
#undef I64_SORT8_CORE
#undef I64_VMERGE8_MM
#undef I64_SORT32_CORE
#undef I64_SORT16_CORE
#undef I64_R2_2
#undef I64_R2
#undef I64_R1_2
#undef I64_R1
#undef I64_PUB_FN
#undef I64_FN
#undef I64_CAT
#undef I64_CAT2
#undef I64_PFX
#undef I64_PUB
#undef I64_MM
#undef I64_MM2
#undef I64_MM4
