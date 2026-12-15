/* AVX2 int64x4 sorting engine template.
 *
 * Instantiated twice in ttsort_avx2.c:
 *   - Intel (XOR-AND-XOR MINMAX64): I64_PFX=tt64,  I64_PUB=avx2
 *   - AMD   (vblendvpd   MINMAX64): I64_PFX=tt64a, I64_PUB=avx2_amd
 *
 * Required macros before #include:
 *   I64_PFX - internal symbol prefix (tt64 or tt64a)
 *   I64_PUB - public symbol backend tag (avx2 or avx2_amd)
 *   I64_MM  - 4-lane int64 minmax macro (MINMAX64_XOR or MINMAX64_BLEND)
 */
#define I64_CAT2(a, b)    a##_##b
#define I64_CAT(a, b)     I64_CAT2(a, b)
#define I64_FN(name)      I64_CAT(I64_PFX, name)
#define I64_PUB_FN(name)  I64_CAT(ttsort, I64_CAT(I64_PUB, name))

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
#define VPM_REV               REV4_I64
#define VPM_LANES             4
#if !I64_HAS_VPM
#define VPM_VS16_ONLY         1
#endif
#include "ttsort_vpm.inc"

#define LM_PFX               I64_PFX
#define LM_TY                int64_t
#define LM_VEC               __m256i
#define LM_LOAD              LOAD
#define LM_STORE             STORE
#define LM_MM                I64_MM
#define LM_SCALAR_MM         ttsort_ct_minmax64
#define LM_TAIL_LOAD         tt64_tail_load
#define LM_TAIL_STORE        tt64_tail_store
#define LM_LANES             4
#define LM_MIN_Q             32
#define LM_EMIT_1STAGE_2     1
#define LM_GUARD_SCALAR_TAIL 1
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

TTSORT_NOINLINE static void I64_FN(sort_8)(int64_t *x, int down) {
    __m256i a = LOAD(x), b = LOAD(x + 4);
    I64_MM(a, b);
    __m256i bs = _mm256_shuffle_epi32(b, 0x4E);
    I64_MM(a, bs);
    __m256i u = _mm256_unpacklo_epi64(a, bs);
    __m256i v = _mm256_unpackhi_epi64(a, bs);
    I64_MM(u, v);
    a = _mm256_unpacklo_epi64(u, v);
    b = _mm256_unpackhi_epi64(u, v);
    __m256i h0 = _mm256_permute2x128_si256(a, b, 0x20);
    __m256i h1 = REV4_I64(_mm256_permute2x128_si256(a, b, 0x31));
    if (!down) {
        I64_MM(h0, h1);
        a = _mm256_permute2x128_si256(h0, h1, 0x20); b = _mm256_permute2x128_si256(h0, h1, 0x31);
        I64_MM(a, b);
        u = _mm256_unpacklo_epi64(a, b);
        v = _mm256_unpackhi_epi64(a, b);
        I64_MM(u, v);
    } else {
        I64_MM(h1, h0);
        a = _mm256_permute2x128_si256(h0, h1, 0x20); b = _mm256_permute2x128_si256(h0, h1, 0x31);
        I64_MM(b, a);
        u = _mm256_unpacklo_epi64(a, b);
        v = _mm256_unpackhi_epi64(a, b);
        I64_MM(v, u);
    }
    a = _mm256_unpacklo_epi64(u, v);
    b = _mm256_unpackhi_epi64(u, v);
    STORE(x,     _mm256_permute2x128_si256(a, b, 0x20));
    STORE(x + 4, _mm256_permute2x128_si256(a, b, 0x31));
}

#define I64_R1(vk, vm) do { \
    __m256i tt_a = _mm256_unpacklo_epi64((vk), (vm)); \
    __m256i tt_b = _mm256_unpackhi_epi64((vm), (vk)); \
    I64_MM(tt_a, tt_b); \
    (vk) = _mm256_unpacklo_epi64(tt_a, tt_b); \
    (vm) = _mm256_unpackhi_epi64(tt_a, tt_b); \
} while (0)

#define I64_R2(vk, vm) do { \
    __m256i tt_a = _mm256_permute2x128_si256((vk), (vm), 0x20); \
    __m256i tt_b = _mm256_shuffle_epi32(_mm256_permute2x128_si256((vm), (vk), 0x31), 0x4E); \
    I64_MM(tt_a, tt_b); \
    __m256i tt_u = _mm256_unpacklo_epi64(tt_a, tt_b); \
    __m256i tt_w = _mm256_unpackhi_epi64(tt_a, tt_b); \
    I64_MM(tt_u, tt_w); \
    __m256i tt_t0 = _mm256_unpacklo_epi64(tt_u, tt_w); \
    __m256i tt_t1 = _mm256_unpackhi_epi64(tt_u, tt_w); \
    (vk) = _mm256_permute2x128_si256(tt_t0, tt_t1, 0x20); \
    (vm) = _mm256_permute2x128_si256(tt_t0, tt_t1, 0x31); \
} while (0)

#define I64_SORT16_CORE(v0, v1, v2, v3) do { \
    I64_MM(v0, v1); I64_MM(v2, v3); I64_MM(v0, v2); I64_MM(v1, v3); I64_MM(v1, v2); \
    I64_R1(v0, v3); I64_R1(v1, v2); \
    I64_MM(v0, v2); I64_MM(v1, v3); I64_MM(v0, v1); I64_MM(v2, v3); \
    I64_R2(v0, v3); I64_R2(v1, v2); \
    I64_MM(v0, v2); I64_MM(v1, v3); I64_MM(v0, v1); I64_MM(v2, v3); \
    TRANSPOSE_4X4_I64(v0, v1, v2, v3); \
} while (0)

#define I64_SORT32_CORE(v0, v1, v2, v3, v4, v5, v6, v7) do { \
    I64_MM(v0,v2); I64_MM(v1,v3); I64_MM(v4,v6); I64_MM(v5,v7); \
    I64_MM(v0,v4); I64_MM(v1,v5); I64_MM(v2,v6); I64_MM(v3,v7); \
    I64_MM(v0,v1); I64_MM(v2,v3); I64_MM(v4,v5); I64_MM(v6,v7); \
    I64_MM(v2,v4); I64_MM(v3,v5); I64_MM(v1,v4); I64_MM(v3,v6); \
    I64_MM(v1,v2); I64_MM(v3,v4); I64_MM(v5,v6); \
    I64_R1(v0,v7); I64_R1(v1,v6); I64_R1(v2,v5); I64_R1(v3,v4); \
    I64_MM(v0,v4); I64_MM(v1,v5); I64_MM(v2,v6); I64_MM(v3,v7); \
    I64_MM(v0,v2); I64_MM(v1,v3); I64_MM(v4,v6); I64_MM(v5,v7); \
    I64_MM(v0,v1); I64_MM(v2,v3); I64_MM(v4,v5); I64_MM(v6,v7); \
    I64_R2(v0,v7); I64_R2(v1,v6); I64_R2(v2,v5); I64_R2(v3,v4); \
    I64_MM(v0,v4); I64_MM(v1,v5); I64_MM(v2,v6); I64_MM(v3,v7); \
    I64_MM(v0,v2); I64_MM(v1,v3); I64_MM(v4,v6); I64_MM(v5,v7); \
    I64_MM(v0,v1); I64_MM(v2,v3); I64_MM(v4,v5); I64_MM(v6,v7); \
    TRANSPOSE_4X4_I64(v0, v1, v2, v3); \
    TRANSPOSE_4X4_I64(v4, v5, v6, v7); \
} while (0)

TTSORT_NOINLINE static void I64_FN(sort_16)(int64_t *x, int down) {
    __m256i v0 = LOAD(x + 0), v1 = LOAD(x + 4), v2 = LOAD(x + 8), v3 = LOAD(x + 12);
    I64_SORT16_CORE(v0, v1, v2, v3);
    if (!down) {
        STORE(x + 0, v0); STORE(x + 4, v1); STORE(x + 8, v2); STORE(x + 12, v3);
    } else {
        STORE(x + 0, REV4_I64(v3)); STORE(x + 4, REV4_I64(v2));
        STORE(x + 8, REV4_I64(v1)); STORE(x + 12, REV4_I64(v0));
    }
}

TTSORT_NOINLINE static void I64_FN(sort_8to16)(int64_t *x, long long n) {
    __m256i v0 = LOAD(x + 0), v1 = LOAD(x + 4);
    __m256i v2 = tt64_load_clamped(x, 8, n), v3 = tt64_load_clamped(x, 12, n);
    I64_SORT16_CORE(v0, v1, v2, v3);
    tt64_store_clamped(x, 12, n, v3);
    tt64_store_clamped(x, 8, n, v2);
    STORE(x + 4, v1); STORE(x + 0, v0);
}

TTSORT_NOINLINE static void I64_FN(sort_32)(int64_t *x, int down) {
    __m256i v0=LOAD(x+0),  v1=LOAD(x+4),  v2=LOAD(x+8),  v3=LOAD(x+12);
    __m256i v4=LOAD(x+16), v5=LOAD(x+20), v6=LOAD(x+24), v7=LOAD(x+28);
    I64_SORT32_CORE(v0, v1, v2, v3, v4, v5, v6, v7);
    if (!down) {
        STORE(x+0,v0);  STORE(x+4,v4);  STORE(x+8,v1);  STORE(x+12,v5);
        STORE(x+16,v2); STORE(x+20,v6); STORE(x+24,v3); STORE(x+28,v7);
    } else {
        STORE(x+28,REV4_I64(v0)); STORE(x+24,REV4_I64(v4));
        STORE(x+20,REV4_I64(v1)); STORE(x+16,REV4_I64(v5));
        STORE(x+12,REV4_I64(v2)); STORE(x+8,REV4_I64(v6));
        STORE(x+4,REV4_I64(v3));  STORE(x+0,REV4_I64(v7));
    }
}

TTSORT_NOINLINE static void I64_FN(sort_16to32)(int64_t *x, long long n) {
    __m256i v0=LOAD(x+0),  v1=LOAD(x+4),  v2=LOAD(x+8),  v3=LOAD(x+12);
    __m256i v4=tt64_load_clamped(x,16,n), v5=tt64_load_clamped(x,20,n);
    __m256i v6=tt64_load_clamped(x,24,n), v7=tt64_load_clamped(x,28,n);
    I64_SORT32_CORE(v0, v1, v2, v3, v4, v5, v6, v7);
    tt64_store_clamped(x, 28, n, v7); tt64_store_clamped(x, 24, n, v3);
    tt64_store_clamped(x, 20, n, v6); tt64_store_clamped(x, 16, n, v2);
    STORE(x+12,v5); STORE(x+8,v1); STORE(x+4,v4); STORE(x+0,v0);
}

#define I64_VMERGE8_MM(x0, x1, x2, x3, x4, x5, x6, x7) do { \
    I64_MM((x0), (x4)); I64_MM((x1), (x5)); I64_MM((x2), (x6)); I64_MM((x3), (x7)); \
    I64_MM((x0), (x2)); I64_MM((x1), (x3)); I64_MM((x4), (x6)); I64_MM((x5), (x7)); \
    I64_MM((x0), (x1)); I64_MM((x2), (x3)); I64_MM((x4), (x5)); I64_MM((x6), (x7)); \
} while (0)

TTSORT_NOINLINE static void I64_FN(leaf_64)(int64_t *x, int down) {
    TTSORT_ALIGN64 int64_t tmp[64];
    I64_FN(vs16)(x);
    #define I64_L64_R1(i) do { \
        int o1 = 4 * (i), o2 = 4 * (7 - (i)); \
        __m256i a0 = LOAD(x + o1), b1 = LOAD(x + 32 + o2); I64_R1(a0, b1); \
        __m256i b0 = LOAD(x + o2), a1 = LOAD(x + 32 + o1); I64_R1(b0, a1); \
        I64_MM(a0, a1); I64_MM(b0, b1); \
        STORE(x + o1, a0); STORE(x + 32 + o1, a1); \
        STORE(x + o2, b0); STORE(x + 32 + o2, b1); \
    } while (0)
    I64_L64_R1(0); I64_L64_R1(1); I64_L64_R1(2); I64_L64_R1(3);
    #undef I64_L64_R1
    #define I64_L64_V8(b) do { \
        __m256i x0=LOAD(x+(b)+0),  x1=LOAD(x+(b)+4),  x2=LOAD(x+(b)+8),  x3=LOAD(x+(b)+12); \
        __m256i x4=LOAD(x+(b)+16), x5=LOAD(x+(b)+20), x6=LOAD(x+(b)+24), x7=LOAD(x+(b)+28); \
        I64_VMERGE8_MM(x0, x1, x2, x3, x4, x5, x6, x7); \
        STORE(x+(b)+0,x0);  STORE(x+(b)+4,x1);  STORE(x+(b)+8,x2);  STORE(x+(b)+12,x3); \
        STORE(x+(b)+16,x4); STORE(x+(b)+20,x5); STORE(x+(b)+24,x6); STORE(x+(b)+28,x7); \
    } while (0)
    I64_L64_V8(0); I64_L64_V8(32);
    #undef I64_L64_V8
    #define I64_L64_R2(i) do { \
        int o1 = 4 * (i), o2 = 4 * (7 - (i)); \
        __m256i a0 = LOAD(x + o1), b1 = LOAD(x + 32 + o2); I64_R2(a0, b1); \
        __m256i b0 = LOAD(x + o2), a1 = LOAD(x + 32 + o1); I64_R2(b0, a1); \
        I64_MM(a0, a1); I64_MM(b0, b1); \
        STORE(tmp + o1, a0); STORE(tmp + 32 + o1, a1); \
        STORE(tmp + o2, b0); STORE(tmp + 32 + o2, b1); \
    } while (0)
    I64_L64_R2(0); I64_L64_R2(1); I64_L64_R2(2); I64_L64_R2(3);
    #undef I64_L64_R2
    if (!down) {
        #define I64_L64_UP(b) do { \
            int off = (b) * 32, r = (b) * 8; \
            __m256i x0=LOAD(tmp+off+0),  x1=LOAD(tmp+off+4),  x2=LOAD(tmp+off+8),  x3=LOAD(tmp+off+12); \
            __m256i x4=LOAD(tmp+off+16), x5=LOAD(tmp+off+20), x6=LOAD(tmp+off+24), x7=LOAD(tmp+off+28); \
            I64_VMERGE8_MM(x0, x1, x2, x3, x4, x5, x6, x7); \
            TRANSPOSE_4X4_I64(x0, x1, x2, x3); \
            TRANSPOSE_4X4_I64(x4, x5, x6, x7); \
            STORE(x + 0*16 + r, x0); STORE(x + 0*16 + r + 4, x4); \
            STORE(x + 1*16 + r, x1); STORE(x + 1*16 + r + 4, x5); \
            STORE(x + 2*16 + r, x2); STORE(x + 2*16 + r + 4, x6); \
            STORE(x + 3*16 + r, x3); STORE(x + 3*16 + r + 4, x7); \
        } while (0)
        I64_L64_UP(0); I64_L64_UP(1);
        #undef I64_L64_UP
    } else {
        #define I64_L64_DN(b) do { \
            int off = (b) * 32, dr = 12 - (b) * 8; \
            __m256i x0=LOAD(tmp+off+0),  x1=LOAD(tmp+off+4),  x2=LOAD(tmp+off+8),  x3=LOAD(tmp+off+12); \
            __m256i x4=LOAD(tmp+off+16), x5=LOAD(tmp+off+20), x6=LOAD(tmp+off+24), x7=LOAD(tmp+off+28); \
            I64_VMERGE8_MM(x0, x1, x2, x3, x4, x5, x6, x7); \
            TRANSPOSE_4X4_I64(x0, x1, x2, x3); \
            TRANSPOSE_4X4_I64(x4, x5, x6, x7); \
            STORE(x + 3*16 + dr, REV4_I64(x0)); STORE(x + 3*16 + dr - 4, REV4_I64(x4)); \
            STORE(x + 2*16 + dr, REV4_I64(x1)); STORE(x + 2*16 + dr - 4, REV4_I64(x5)); \
            STORE(x + 1*16 + dr, REV4_I64(x2)); STORE(x + 1*16 + dr - 4, REV4_I64(x6)); \
            STORE(x + 0*16 + dr, REV4_I64(x3)); STORE(x + 0*16 + dr - 4, REV4_I64(x7)); \
        } while (0)
        I64_L64_DN(0); I64_L64_DN(1);
        #undef I64_L64_DN
    }
    ttsort_secure_zero(tmp, sizeof tmp);
}

#if I64_HAS_VPM
/* 8-register L1-staged 3-stage bitonic-R pass: byte-stride SIB addressing keeps
 * all 8 row offsets in 2 GPRs (b, 3*b) for near-zero GPR and YMM stack traffic. */
#define DEF_I64_R_3ST8(NAME, R_MACRO) \
TTSORT_NOINLINE static void NAME(int64_t *src, int64_t *dst, long long M) { \
    long long P = M >> 3; \
    size_t b = (size_t)P * 32u, b3 = b * 3u; \
    TTSORT_ALIGN64 int64_t tb[32]; \
    uint8_t *s1 = (uint8_t *)src, *s2 = (uint8_t *)src + (size_t)(P - 1) * 32u; \
    uint8_t *d1 = (uint8_t *)dst, *d2 = (uint8_t *)dst + (size_t)(P - 1) * 32u; \
    for (long long i = 0; i < (P >> 1); i++, s1 += 32, s2 -= 32, d1 += 32, d2 -= 32) { \
        uint8_t *s1h = s1 + 4u * b, *s2h = s2 + 4u * b; \
        __m256i a0 = LOAD(s1),          t0 = LOAD(s2h + b3);    R_MACRO(a0, t0); STORE(tb + 28, t0); \
        __m256i a1 = LOAD(s1 + b),      t1 = LOAD(s2h + 2u * b); R_MACRO(a1, t1); STORE(tb + 24, t1); \
        __m256i a2 = LOAD(s1 + 2u * b), t2 = LOAD(s2h + b);     R_MACRO(a2, t2); STORE(tb + 20, t2); \
        __m256i a3 = LOAD(s1 + b3),     t3 = LOAD(s2h);         R_MACRO(a3, t3); STORE(tb + 16, t3); \
        __m256i a7 = LOAD(s1h + b3);     t0 = LOAD(s2);          R_MACRO(t0, a7); STORE(tb + 0,  t0); \
        __m256i a6 = LOAD(s1h + 2u * b); t1 = LOAD(s2 + b);      R_MACRO(t1, a6); STORE(tb + 4,  t1); \
        __m256i a5 = LOAD(s1h + b);      t2 = LOAD(s2 + 2u * b); R_MACRO(t2, a5); STORE(tb + 8,  t2); \
        __m256i a4 = LOAD(s1h);          t3 = LOAD(s2 + b3);     R_MACRO(t3, a4); STORE(tb + 12, t3); \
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
DEF_I64_R_3ST8(I64_FN(r1_3st8), I64_R1)
DEF_I64_R_3ST8(I64_FN(r2_3st8), I64_R2)
#undef DEF_I64_R_3ST8

#if defined(TTSORT_NO_MALLOC) && TTSORT_MAX_STACK_BYTES < 32768
static void I64_FN(vmerge_transpose_ip)(int64_t *x, long long M, int down) {
    if (M == 8) {
        __m256i x0 = LOAD(x + 0),  x1 = LOAD(x + 4),  x2 = LOAD(x + 8),  x3 = LOAD(x + 12);
        __m256i x4 = LOAD(x + 16), x5 = LOAD(x + 20), x6 = LOAD(x + 24), x7 = LOAD(x + 28);
        I64_VMERGE8_MM(x0, x1, x2, x3, x4, x5, x6, x7);
        TRANSPOSE_4X4_I64(x0, x1, x2, x3);
        TRANSPOSE_4X4_I64(x4, x5, x6, x7);
        if (!down) {
            STORE(x + 0, x0);  STORE(x + 4, x1);  STORE(x + 8, x2);  STORE(x + 12, x3);
            STORE(x + 16, x4); STORE(x + 20, x5); STORE(x + 24, x6); STORE(x + 28, x7);
        } else {
            STORE(x + 0, REV4_I64(x0));  STORE(x + 4, REV4_I64(x1));
            STORE(x + 8, REV4_I64(x2));  STORE(x + 12, REV4_I64(x3));
            STORE(x + 16, REV4_I64(x4)); STORE(x + 20, REV4_I64(x5));
            STORE(x + 24, REV4_I64(x6)); STORE(x + 28, REV4_I64(x7));
        }
        return;
    }
    long long P = M >> 3, p = P * 4;
    for (long long i = 0; i < p; i += 4) {
        __m256i x0 = LOAD(x + i),         x1 = LOAD(x + p + i);
        __m256i x2 = LOAD(x + 2 * p + i), x3 = LOAD(x + 3 * p + i);
        __m256i x4 = LOAD(x + 4 * p + i), x5 = LOAD(x + 5 * p + i);
        __m256i x6 = LOAD(x + 6 * p + i), x7 = LOAD(x + 7 * p + i);
        I64_VMERGE8_MM(x0, x1, x2, x3, x4, x5, x6, x7);
        STORE(x + i, x0);         STORE(x + p + i, x1);
        STORE(x + 2 * p + i, x2); STORE(x + 3 * p + i, x3);
        STORE(x + 4 * p + i, x4); STORE(x + 5 * p + i, x5);
        STORE(x + 6 * p + i, x6); STORE(x + 7 * p + i, x7);
    }
    for (int i = 0; i < 8; i++) I64_FN(vmerge_transpose_ip)(x + p * i, P, down);
}
#endif

#if TTSORT_MAX_STACK_BYTES >= 4096
static void I64_FN(vmerge_transpose)(int64_t *tmp, int64_t *out, long long M, long long M_tot, long long rb, int down) {
    if (M == 8) {
        __m256i x0 = LOAD(tmp + 0),  x1 = LOAD(tmp + 4),  x2 = LOAD(tmp + 8),  x3 = LOAD(tmp + 12);
        __m256i x4 = LOAD(tmp + 16), x5 = LOAD(tmp + 20), x6 = LOAD(tmp + 24), x7 = LOAD(tmp + 28);
        I64_VMERGE8_MM(x0, x1, x2, x3, x4, x5, x6, x7);
        TRANSPOSE_4X4_I64(x0, x1, x2, x3);
        TRANSPOSE_4X4_I64(x4, x5, x6, x7);
        if (!down) {
            STORE(out + 0 * M_tot + rb, x0); STORE(out + 0 * M_tot + rb + 4, x4);
            STORE(out + 1 * M_tot + rb, x1); STORE(out + 1 * M_tot + rb + 4, x5);
            STORE(out + 2 * M_tot + rb, x2); STORE(out + 2 * M_tot + rb + 4, x6);
            STORE(out + 3 * M_tot + rb, x3); STORE(out + 3 * M_tot + rb + 4, x7);
        } else {
            long long dr = M_tot - 4 - rb;
            STORE(out + 3 * M_tot + dr, REV4_I64(x0)); STORE(out + 3 * M_tot + dr - 4, REV4_I64(x4));
            STORE(out + 2 * M_tot + dr, REV4_I64(x1)); STORE(out + 2 * M_tot + dr - 4, REV4_I64(x5));
            STORE(out + 1 * M_tot + dr, REV4_I64(x2)); STORE(out + 1 * M_tot + dr - 4, REV4_I64(x6));
            STORE(out + 0 * M_tot + dr, REV4_I64(x3)); STORE(out + 0 * M_tot + dr - 4, REV4_I64(x7));
        }
        return;
    }
    long long P = M >> 3, p = P * 4;
    for (long long i = 0; i < p; i += 4) {
        __m256i x0 = LOAD(tmp + i),         x1 = LOAD(tmp + p + i);
        __m256i x2 = LOAD(tmp + 2 * p + i), x3 = LOAD(tmp + 3 * p + i);
        __m256i x4 = LOAD(tmp + 4 * p + i), x5 = LOAD(tmp + 5 * p + i);
        __m256i x6 = LOAD(tmp + 6 * p + i), x7 = LOAD(tmp + 7 * p + i);
        I64_VMERGE8_MM(x0, x1, x2, x3, x4, x5, x6, x7);
        STORE(tmp + i, x0);         STORE(tmp + p + i, x1);
        STORE(tmp + 2 * p + i, x2); STORE(tmp + 3 * p + i, x3);
        STORE(tmp + 4 * p + i, x4); STORE(tmp + 5 * p + i, x5);
        STORE(tmp + 6 * p + i, x6); STORE(tmp + 7 * p + i, x7);
    }
    for (int i = 0; i < 8; i++) I64_FN(vmerge_transpose)(tmp + p * i, out, P, M_tot, rb + P * i, down);
}
#endif

#define DEF_I64_R_1ST2(NAME, R_MACRO) \
TTSORT_NOINLINE static void NAME(int64_t *src, int64_t *dst, long long M) { \
    long long H = M >> 1, h = H * 4; \
    for (long long i = 0; i < (H >> 1); i++) { \
        long long o1 = i * 4, o2 = (H - 1 - i) * 4; \
        __m256i a0 = LOAD(src + o1), b1 = LOAD(src + h + o2); R_MACRO(a0, b1); \
        __m256i b0 = LOAD(src + o2), a1 = LOAD(src + h + o1); R_MACRO(b0, a1); \
        I64_MM(a0, a1); I64_MM(b0, b1); \
        STORE(dst + o1, a0); STORE(dst + h + o1, a1); \
        STORE(dst + o2, b0); STORE(dst + h + o2, b1); \
    } \
}

#define DEF_I64_R_2ST4(NAME, R_MACRO) \
TTSORT_NOINLINE static void NAME(int64_t *src, int64_t *dst, long long M) { \
    long long Q = M >> 2, q = Q * 4; \
    for (long long i = 0; i < (Q >> 1); i++) { \
        long long o1 = i * 4, o2 = (Q - 1 - i) * 4; \
        __m256i a0 = LOAD(src + 0*q + o1), b3 = LOAD(src + 3*q + o2); R_MACRO(a0, b3); \
        __m256i a1 = LOAD(src + 1*q + o1), b2 = LOAD(src + 2*q + o2); R_MACRO(a1, b2); \
        __m256i b0 = LOAD(src + 0*q + o2), a3 = LOAD(src + 3*q + o1); R_MACRO(b0, a3); \
        __m256i b1 = LOAD(src + 1*q + o2), a2 = LOAD(src + 2*q + o1); R_MACRO(b1, a2); \
        I64_MM(a0, a2); I64_MM(a1, a3); I64_MM(a0, a1); I64_MM(a2, a3); \
        STORE(dst + 0*q + o1, a0); STORE(dst + 1*q + o1, a1); STORE(dst + 2*q + o1, a2); STORE(dst + 3*q + o1, a3); \
        I64_MM(b0, b2); I64_MM(b1, b3); I64_MM(b0, b1); I64_MM(b2, b3); \
        STORE(dst + 0*q + o2, b0); STORE(dst + 1*q + o2, b1); STORE(dst + 2*q + o2, b2); STORE(dst + 3*q + o2, b3); \
    } \
}

DEF_I64_R_1ST2(I64_FN(r1_1st2), I64_R1)
DEF_I64_R_1ST2(I64_FN(r2_1st2), I64_R2)
DEF_I64_R_2ST4(I64_FN(r1_2st4), I64_R1)
DEF_I64_R_2ST4(I64_FN(r2_2st4), I64_R2)
#undef DEF_I64_R_1ST2
#undef DEF_I64_R_2ST4
#endif /* I64_HAS_VPM */

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void I64_FN(vpm_finish_buf)(int64_t *x, int64_t *tmp, long long M, int down) {
    I64_FN(vpm_vsort)(x, M);
    int ctz = ttsort_ctz64((uint64_t)M);
    int mod3 = ctz - 3 * ((ctz * 43) >> 7);
    if (M >= 16 && mod3 == 1) {
        long long H = M >> 1, h = H * 4;
        I64_FN(r1_1st2)(x, x, M); I64_FN(vmerge_up)(x, H); I64_FN(vmerge_up)(x + h, H);
        I64_FN(r2_1st2)(x, tmp, M);
        I64_FN(vmerge_transpose)(tmp, x, H, M, 0, down);
        I64_FN(vmerge_transpose)(tmp + h, x, H, M, H, down);
        return;
    }
    if (M >= 32 && mod3 == 2) {
        long long Q = M >> 2, q = Q * 4;
        I64_FN(r1_2st4)(x, x, M); for (int i = 0; i < 4; i++) I64_FN(vmerge_up)(x + i * q, Q);
        I64_FN(r2_2st4)(x, tmp, M);
        for (int i = 0; i < 4; i++) I64_FN(vmerge_transpose)(tmp + i * q, x, Q, M, i * Q, down);
        return;
    }
    long long P = M >> 3, p = P * 4;
    I64_FN(r1_3st8)(x, x, M);
    for (int i = 0; i < 8; i++) I64_FN(vmerge_up)(x + p * i, P);
    I64_FN(r2_3st8)(x, tmp, M);
    for (int i = 0; i < 8; i++) I64_FN(vmerge_transpose)(tmp + p * i, x, P, M, P * i, down);
}
#endif

#if defined(TTSORT_NO_MALLOC) && TTSORT_MAX_STACK_BYTES < 32768
TTSORT_NOINLINE static void I64_FN(vpm_finish_ip)(int64_t *x, long long M, int down) {
    I64_FN(vpm_vsort)(x, M);
    int ctz = ttsort_ctz64((uint64_t)M);
    int mod3 = ctz - 3 * ((ctz * 43) >> 7);
    if (M >= 16 && mod3 == 1) {
        long long H = M >> 1, h = H * 4;
        I64_FN(r1_1st2)(x, x, M); I64_FN(vmerge_up)(x, H); I64_FN(vmerge_up)(x + h, H);
        I64_FN(r2_1st2)(x, x, M);
        I64_FN(vmerge_transpose_ip)(x, H, down);
        I64_FN(vmerge_transpose_ip)(x + h, H, down);
    } else if (M >= 32 && mod3 == 2) {
        long long Q = M >> 2, q = Q * 4;
        I64_FN(r1_2st4)(x, x, M); for (int i = 0; i < 4; i++) I64_FN(vmerge_up)(x + i * q, Q);
        I64_FN(r2_2st4)(x, x, M);
        for (int i = 0; i < 4; i++) I64_FN(vmerge_transpose_ip)(x + i * q, Q, down);
    } else {
        long long P = M >> 3, p = P * 4;
        I64_FN(r1_3st8)(x, x, M);
        for (int i = 0; i < 8; i++) I64_FN(vmerge_up)(x + p * i, P);
        I64_FN(r2_3st8)(x, x, M);
        for (int i = 0; i < 8; i++) I64_FN(vmerge_transpose_ip)(x + p * i, P, down);
    }
    tt256_permute_32B_inplace((unsigned char *)x, M, 2, down);
}
#endif

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void I64_FN(vpm_leaf_small)(int64_t *x, long long n, int down) {
    TTSORT_ALIGN64 int64_t tmp[512];
    I64_FN(vpm_finish_buf)(x, tmp, n >> 2, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void I64_FN(vpm_leaf_l1)(int64_t *x, long long n, int down) {
    TTSORT_ALIGN64 int64_t tmp[4096];
    I64_FN(vpm_finish_buf)(x, tmp, n >> 2, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif

TTSORT_NOINLINE static void I64_FN(V_8)(int64_t *x, int down) {
    __m256i h0 = LOAD(x), h1 = LOAD(x + 4), a, b, u, v;
    if (!down) {
        I64_MM(h0, h1);
        a = _mm256_permute2x128_si256(h0, h1, 0x20); b = _mm256_permute2x128_si256(h0, h1, 0x31);
        I64_MM(a, b);
        u = _mm256_unpacklo_epi64(a, b);
        v = _mm256_unpackhi_epi64(a, b);
        I64_MM(u, v);
    } else {
        I64_MM(h1, h0);
        a = _mm256_permute2x128_si256(h0, h1, 0x20); b = _mm256_permute2x128_si256(h0, h1, 0x31);
        I64_MM(b, a);
        u = _mm256_unpacklo_epi64(a, b);
        v = _mm256_unpackhi_epi64(a, b);
        I64_MM(v, u);
    }
    a = _mm256_unpacklo_epi64(u, v);
    b = _mm256_unpackhi_epi64(u, v);
    STORE(x,     _mm256_permute2x128_si256(a, b, 0x20));
    STORE(x + 4, _mm256_permute2x128_si256(a, b, 0x31));
}

TTSORT_NOINLINE static void I64_FN(V_16)(int64_t *x, int down) {
    __m256i v0 = LOAD(x), v1 = LOAD(x+4), v2 = LOAD(x+8), v3 = LOAD(x+12);
    if (!down) {
        I64_MM(v0,v2); I64_MM(v1,v3); I64_MM(v0,v1); I64_MM(v2,v3);
        TRANSPOSE_4X4_I64(v0,v1,v2,v3);
        I64_MM(v0,v2); I64_MM(v1,v3); I64_MM(v0,v1); I64_MM(v2,v3);
        TRANSPOSE_4X4_I64(v0,v1,v2,v3);
    } else {
        I64_MM(v2,v0); I64_MM(v3,v1); I64_MM(v1,v0); I64_MM(v3,v2);
        TRANSPOSE_4X4_I64(v0,v1,v2,v3);
        I64_MM(v2,v0); I64_MM(v3,v1); I64_MM(v1,v0); I64_MM(v3,v2);
        TRANSPOSE_4X4_I64(v0,v1,v2,v3);
    }
    STORE(x,v0); STORE(x+4,v1); STORE(x+8,v2); STORE(x+12,v3);
}

TTSORT_NOINLINE static void I64_FN(V_32)(int64_t *x, int down) {
    __m256i v0 = LOAD(x),    v1 = LOAD(x+4),  v2 = LOAD(x+8),  v3 = LOAD(x+12);
    __m256i v4 = LOAD(x+16), v5 = LOAD(x+20), v6 = LOAD(x+24), v7 = LOAD(x+28);
    if (!down) {
        I64_MM(v0,v4); I64_MM(v1,v5); I64_MM(v2,v6); I64_MM(v3,v7);
        I64_MM(v0,v2); I64_MM(v1,v3); I64_MM(v4,v6); I64_MM(v5,v7);
        I64_MM(v0,v1); I64_MM(v2,v3); I64_MM(v4,v5); I64_MM(v6,v7);
        TRANSPOSE_4X4_I64(v0,v1,v2,v3); TRANSPOSE_4X4_I64(v4,v5,v6,v7);
        I64_MM(v0,v2); I64_MM(v1,v3); I64_MM(v4,v6); I64_MM(v5,v7);
        I64_MM(v0,v1); I64_MM(v2,v3); I64_MM(v4,v5); I64_MM(v6,v7);
        TRANSPOSE_4X4_I64(v0,v1,v2,v3); TRANSPOSE_4X4_I64(v4,v5,v6,v7);
    } else {
        I64_MM(v4,v0); I64_MM(v5,v1); I64_MM(v6,v2); I64_MM(v7,v3);
        I64_MM(v2,v0); I64_MM(v3,v1); I64_MM(v6,v4); I64_MM(v7,v5);
        I64_MM(v1,v0); I64_MM(v3,v2); I64_MM(v5,v4); I64_MM(v7,v6);
        TRANSPOSE_4X4_I64(v0,v1,v2,v3); TRANSPOSE_4X4_I64(v4,v5,v6,v7);
        I64_MM(v2,v0); I64_MM(v3,v1); I64_MM(v6,v4); I64_MM(v7,v5);
        I64_MM(v1,v0); I64_MM(v3,v2); I64_MM(v5,v4); I64_MM(v7,v6);
        TRANSPOSE_4X4_I64(v0,v1,v2,v3); TRANSPOSE_4X4_I64(v4,v5,v6,v7);
    }
    STORE(x,v0); STORE(x+4,v1); STORE(x+8,v2); STORE(x+12,v3);
    STORE(x+16,v4); STORE(x+20,v5); STORE(x+24,v6); STORE(x+28,v7);
}

TTSORT_NOINLINE static void I64_FN(V_pow2)(int64_t *x, long long n, int down) {
    if (n <= 1) return;
    if (n == 2) { if (!down) SCALAR_MINMAX64(x[0],x[1]); else SCALAR_MINMAX64(x[1],x[0]); return; }
    if (n == 4) { __m256i v = I64_FN(V_4_reg)(LOAD(x)); if (down) v = REV4_I64(v); STORE(x, v); return; }
    if (n == 8)   { I64_FN(V_8)(x, down); return; }
    if (n == 16)  { I64_FN(V_16)(x, down); return; }
    if (n == 32)  { I64_FN(V_32)(x, down); return; }
    if (n == 64)  { I64_FN(1stage_2)(x, 32, down); I64_FN(V_32)(x, down); I64_FN(V_32)(x+32, down); return; }
    if (n == 128) { I64_FN(2stage_4)(x, 32, down); for (int i=0;i<4;i++) I64_FN(V_32)(x+32*i, down); return; }
    long long p = n >> 3;
    if (!down) I64_FN(3stage_8_up)(x, p, p); else I64_FN(3stage_8_down)(x, p);
    for (int i = 0; i < 8; i++) I64_FN(V_pow2)(x + p*i, p, down);
}

TTSORT_NOINLINE static void I64_FN(sort_pow2)(int64_t *x, long long n, int down) {
    if (n <= 4)   { ttsort_sort_small64(x, 4); if (down) I64_FN(reverse)(x, 4); return; }
    if (n == 8)   { I64_FN(sort_8)(x, down); return; }
    if (n == 16)  { I64_FN(sort_16)(x, down); return; }
    if (n == 32)  { I64_FN(sort_32)(x, down); return; }
    if (n == 64)  { I64_FN(leaf_64)(x, down); return; }
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n <= 512) { I64_FN(vpm_leaf_small)(x, n, down); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 4096) { I64_FN(vpm_leaf_l1)(x, n, down); return; }
#elif defined(TTSORT_NO_MALLOC)
    if (n <= 4096) { I64_FN(vpm_finish_ip)(x, n >> 2, down); return; }
#endif
    long long h = n >> 1;
    I64_FN(sort_pow2)(x, h, !down);
    I64_FN(sort_pow2)(x + h, h, down);
    I64_FN(V_pow2)(x, n, down);
}

TTSORT_NOINLINE static void I64_FN(sort_pad)(int64_t *x, long long n, long long cap) {
    TTSORT_ALIGN64 int64_t buf[256];
    tt64_pad_in(buf, x, n, cap);
    I64_FN(sort_pow2)(buf, cap, 0);
    tt64_pad_out(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}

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
#define PUB_DOWN_POW2_MIN 8
#define PUB_Q_INIT        64
#define PUB_3Q4_MIN_N     512
#define PUB_SORT_POW2     I64_FN(sort_pow2)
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
    if (n < 64)   { I64_FN(sort_pad)(x, n, 64); return; }
    if (n >= 97 && n < 128)  { I64_FN(sort_pad)(x, n, 128); return; }
    if (n >= 193 && n < 256) { I64_FN(sort_pad)(x, n, 256); return; }
    I64_FN(sort_tail)(x, n);
}

#undef I64_HAS_VPM
#undef VPM_VS16_ONLY
#undef VPM_PFX
#undef VPM_TY
#undef VPM_VEC
#undef VPM_LOAD
#undef VPM_STORE
#undef VPM_MM
#undef VPM_REV
#undef VPM_LANES
#undef LM_PFX
#undef LM_TY
#undef LM_VEC
#undef LM_LOAD
#undef LM_STORE
#undef LM_MM
#undef LM_SCALAR_MM
#undef LM_TAIL_LOAD
#undef LM_TAIL_STORE
#undef LM_LANES
#undef LM_MIN_Q
#undef LM_EMIT_1STAGE_2
#undef LM_GUARD_SCALAR_TAIL
#undef PUB_PFX
#undef PUB_B
#undef PUB_BITS
#undef PUB_VEC
#undef PUB_LANES
#undef PUB_LOAD
#undef PUB_STORE
#undef PUB_SET1
#undef PUB_XOR
#undef PUB_FLOAT_FLIP
#undef PUB_DOWN_POW2_MIN
#undef PUB_Q_INIT
#undef PUB_3Q4_MIN_N
#undef PUB_SORT_POW2
#undef PUB_V_POW2
#undef PUB_3STAGE_6_UP
#undef PUB_3STAGE_6_DOWN
#undef PUB_V_SORT
#undef PUB_REVERSE
#undef I64_VMERGE8_MM
#undef I64_SORT32_CORE
#undef I64_SORT16_CORE
#undef I64_R2
#undef I64_R1
#undef I64_PUB_FN
#undef I64_FN
#undef I64_CAT
#undef I64_CAT2
#undef I64_PFX
#undef I64_PUB
#undef I64_MM
