/* ARM64 SVE vector-length-agnostic backend for int32/int64/float32/float64. */
#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE)
#include "ttsort_internal.h"
#include <arm_sve.h>

static inline svint32_t ttsve32_tail_load(const int32_t *p, long long rem) {
    svbool_t pg = svwhilelt_b32_s64((int64_t)0, (int64_t)rem);
    return svsel_s32(pg, svld1_s32(pg, p), svdup_n_s32(INT32_MAX));
}

static inline void ttsve32_tail_store(int32_t *p, long long rem, svint32_t v) {
    svst1_s32(svwhilelt_b32_s64((int64_t)0, (int64_t)rem), p, v);
}

static inline svint64_t ttsve64_tail_load(const int64_t *p, long long rem) {
    svbool_t pg = svwhilelt_b64_s64((int64_t)0, (int64_t)rem);
    return svsel_s64(pg, svld1_s64(pg, p), svdup_n_s64(INT64_MAX));
}

static inline void ttsve64_tail_store(int64_t *p, long long rem, svint64_t v) {
    svst1_s64(svwhilelt_b64_s64((int64_t)0, (int64_t)rem), p, v);
}

static inline svint32_t ttsve32_bitonic_stage(svint32_t v, uint32_t d,
                                              uint32_t block_mask, int down) {
    svbool_t pg = svptrue_b32();
    svuint32_t idx = svindex_u32(0u, 1u);
    svint32_t partner = svtbl_s32(v, sveor_n_u32_x(pg, idx, d));
    svint32_t lo = svmin_s32_x(pg, v, partner);
    svint32_t hi = svmax_s32_x(pg, v, partner);
    svbool_t hi_lane = svcmpne_n_u32(pg, svand_n_u32_x(pg, idx, d), 0u);
    if (block_mask) {
        svbool_t blk_rev = svcmpne_n_u32(pg, svand_n_u32_x(pg, idx, block_mask), 0u);
        hi_lane = sveor_b_z(pg, hi_lane, blk_rev);
    }
    if (down) {
        hi_lane = sveor_b_z(pg, hi_lane, pg);
    }
    return svsel_s32(hi_lane, hi, lo);
}

static inline svint64_t ttsve64_bitonic_stage(svint64_t v, uint32_t d,
                                              uint32_t block_mask, int down) {
    svbool_t pg = svptrue_b64();
    svuint64_t idx = svindex_u64(0ULL, 1ULL);
    svint64_t partner = svtbl_s64(v, sveor_n_u64_x(pg, idx, (uint64_t)d));
    svint64_t lo = svmin_s64_x(pg, v, partner);
    svint64_t hi = svmax_s64_x(pg, v, partner);
    svbool_t hi_lane = svcmpne_n_u64(pg, svand_n_u64_x(pg, idx, (uint64_t)d), 0ULL);
    if (block_mask) {
        svbool_t blk_rev = svcmpne_n_u64(pg, svand_n_u64_x(pg, idx, (uint64_t)block_mask), 0ULL);
        hi_lane = sveor_b_z(pg, hi_lane, blk_rev);
    }
    if (down) {
        hi_lane = sveor_b_z(pg, hi_lane, pg);
    }
    return svsel_s64(hi_lane, hi, lo);
}

static inline void ttsve32_vpm_round(svint32_t *vk, svint32_t *vm, uint32_t g) {
    svbool_t pg = svptrue_b32();
    svuint32_t idx = svindex_u32(0u, 1u);
    svuint32_t perm = sveor_n_u32_x(pg, idx, (g << 1) - 1u);
    svint32_t a = *vk;
    svint32_t vp = svtbl_s32(*vm, perm);
    svint32_t lo = svmin_s32_x(pg, a, vp);
    svint32_t hi = svmax_s32_x(pg, a, vp);
    svbool_t hi_half = svcmpne_n_u32(pg, svand_n_u32_x(pg, idx, g), 0u);
    svint32_t nk = svsel_s32(hi_half, hi, lo);
    svint32_t nm = svtbl_s32(svsel_s32(hi_half, lo, hi), perm);
    for (uint32_t d = g >> 1; d > 0u; d >>= 1) {
        nk = ttsve32_bitonic_stage(nk, d, 0u, 0);
        nm = ttsve32_bitonic_stage(nm, d, 0u, 0);
    }
    *vk = nk;
    *vm = nm;
}

static inline void ttsve64_vpm_round(svint64_t *vk, svint64_t *vm, uint32_t g) {
    svbool_t pg = svptrue_b64();
    svuint64_t idx = svindex_u64(0ULL, 1ULL);
    svuint64_t perm = sveor_n_u64_x(pg, idx, (uint64_t)((g << 1) - 1u));
    svint64_t a = *vk;
    svint64_t vp = svtbl_s64(*vm, perm);
    svint64_t lo = svmin_s64_x(pg, a, vp);
    svint64_t hi = svmax_s64_x(pg, a, vp);
    svbool_t hi_half = svcmpne_n_u64(pg, svand_n_u64_x(pg, idx, (uint64_t)g), 0ULL);
    svint64_t nk = svsel_s64(hi_half, hi, lo);
    svint64_t nm = svtbl_s64(svsel_s64(hi_half, lo, hi), perm);
    for (uint32_t d = g >> 1; d > 0u; d >>= 1) {
        nk = ttsve64_bitonic_stage(nk, d, 0u, 0);
        nm = ttsve64_bitonic_stage(nm, d, 0u, 0);
    }
    *vk = nk;
    *vm = nm;
}

static inline svint32_t ttsve32_float_flip(svint32_t v) {
    svbool_t pg = svptrue_b32();
    svuint32_t mask = svlsr_n_u32_x(pg, svreinterpret_u32_s32(svasr_n_s32_x(pg, v, 31u)), 1u);
    return svreinterpret_s32_u32(sveor_u32_x(pg, svreinterpret_u32_s32(v), mask));
}

static inline svint64_t ttsve64_float_flip(svint64_t v) {
    svbool_t pg = svptrue_b64();
    svuint64_t mask = svlsr_n_u64_x(pg, svreinterpret_u64_s64(svasr_n_s64_x(pg, v, 63u)), 1u);
    return svreinterpret_s64_u64(sveor_u64_x(pg, svreinterpret_u64_s64(v), mask));
}

#define VLA_B               sve
#define VLA_PFX32           ttsve32
#define VLA_PFX32F          ttsve32f
#define VLA_PFX64           ttsve64
#define VLA_PFX64F          ttsve64f
#define VLA_VEC32           svint32_t
#define VLA_VEC64           svint64_t
#define VLA_LANES32         ((long long)svcntw())
#define VLA_LANES64         ((long long)svcntd())
#define VLA_LOAD32(p)       svld1_s32(svptrue_b32(), (const int32_t *)(p))
#define VLA_STORE32(p, v)   svst1_s32(svptrue_b32(), (int32_t *)(p), (v))
#define VLA_LOAD64(p)       svld1_s64(svptrue_b64(), (const int64_t *)(p))
#define VLA_STORE64(p, v)   svst1_s64(svptrue_b64(), (int64_t *)(p), (v))
#define VLA_TAIL_LOAD32(p, rem)     ttsve32_tail_load((const int32_t *)(p), (rem))
#define VLA_TAIL_STORE32(p, rem, v) ttsve32_tail_store((int32_t *)(p), (rem), (v))
#define VLA_TAIL_LOAD64(p, rem)     ttsve64_tail_load((const int64_t *)(p), (rem))
#define VLA_TAIL_STORE64(p, rem, v) ttsve64_tail_store((int64_t *)(p), (rem), (v))
#define VLA_SET1_32(x)      svdup_n_s32((int32_t)(x))
#define VLA_SET1_64(x)      svdup_n_s64((int64_t)(x))
#define VLA_XOR32(a, b)     sveor_s32_x(svptrue_b32(), (a), (b))
#define VLA_XOR64(a, b)     sveor_s64_x(svptrue_b64(), (a), (b))
#define VLA_MM32(a, b) do { \
    svbool_t ttsve_pg = svptrue_b32(); \
    svint32_t ttsve_lo = svmin_s32_x(ttsve_pg, (a), (b)); \
    (b) = svmax_s32_x(ttsve_pg, (a), (b)); \
    (a) = ttsve_lo; \
} while (0)
#define VLA_MM64(a, b) do { \
    svbool_t ttsve_pg = svptrue_b64(); \
    svint64_t ttsve_lo = svmin_s64_x(ttsve_pg, (a), (b)); \
    (b) = svmax_s64_x(ttsve_pg, (a), (b)); \
    (a) = ttsve_lo; \
} while (0)
#define VLA_MIN32(a, b) do { (a) = svmin_s32_x(svptrue_b32(), (a), (b)); } while (0)
#define VLA_MIN64(a, b) do { (a) = svmin_s64_x(svptrue_b64(), (a), (b)); } while (0)
#define VLA_REV32(v)        svrev_s32((v))
#define VLA_REV64(v)        svrev_s64((v))
#define VLA_BITONIC_STAGE32(v, d, block_mask, down) \
    ttsve32_bitonic_stage((v), (d), (block_mask), (down))
#define VLA_BITONIC_STAGE64(v, d, block_mask, down) \
    ttsve64_bitonic_stage((v), (d), (block_mask), (down))
#define VLA_VPM_ROUND32(vk_ptr, vm_ptr, g) ttsve32_vpm_round((vk_ptr), (vm_ptr), (g))
#define VLA_VPM_ROUND64(vk_ptr, vm_ptr, g) ttsve64_vpm_round((vk_ptr), (vm_ptr), (g))
#define VLA_ZIP1_32(a, b)   svzip1_s32((a), (b))
#define VLA_ZIP2_32(a, b)   svzip2_s32((a), (b))
#define VLA_ZIP1_64(a, b)   svzip1_s64((a), (b))
#define VLA_ZIP2_64(a, b)   svzip2_s64((a), (b))
#define VLA_FLOAT_FLIP32(v) ttsve32_float_flip((v))
#define VLA_FLOAT_FLIP64(v) ttsve64_float_flip((v))
#define VLA_S16_BACKEND     7
#define VLA_SEL_BACKEND     7

#include "ttsort_vla.inc"

int ttsort_sve_is_pow2_vl(void) {
    uint64_t w = svcntw();
    return (w >= 4u) && (w <= 16u) && ((w & (w - 1u)) == 0u);
}

int ttsort_sve_vl_words(void) {
    return (int)svcntw();
}
#else
typedef int ttsort_sve_unused_tu;
#endif /* __aarch64__ && __ARM_FEATURE_SVE */
