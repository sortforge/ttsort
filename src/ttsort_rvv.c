/* RISC-V Vector (RVV 1.0, RV64GCV) VLA backend via ttsort_vla.inc. */
#if defined(__riscv) && (__riscv_xlen == 64) && defined(__riscv_v)

#include "ttsort_internal.h"
#include <riscv_vector.h>

static inline vint32m1_t ttrvv32_tail_load(const int32_t *p, long long rem) {
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t inf = __riscv_vmv_v_x_i32m1(INT32_MAX, vlmax);
    size_t vl = __riscv_vsetvl_e32m1((rem <= 0) ? 0u : (size_t)rem);
    return __riscv_vle32_v_i32m1_tu(inf, p, vl);
}

static inline void ttrvv32_tail_store(int32_t *p, long long rem, vint32m1_t v) {
    size_t vl = __riscv_vsetvl_e32m1((rem <= 0) ? 0u : (size_t)rem);
    __riscv_vse32_v_i32m1(p, v, vl);
}

static inline vint64m1_t ttrvv64_tail_load(const int64_t *p, long long rem) {
    size_t vlmax = __riscv_vsetvlmax_e64m1();
    vint64m1_t inf = __riscv_vmv_v_x_i64m1(INT64_MAX, vlmax);
    size_t vl = __riscv_vsetvl_e64m1((rem <= 0) ? 0u : (size_t)rem);
    return __riscv_vle64_v_i64m1_tu(inf, p, vl);
}

static inline void ttrvv64_tail_store(int64_t *p, long long rem, vint64m1_t v) {
    size_t vl = __riscv_vsetvl_e64m1((rem <= 0) ? 0u : (size_t)rem);
    __riscv_vse64_v_i64m1(p, v, vl);
}

static inline void ttrvv32_mm(vint32m1_t *a, vint32m1_t *b) {
    size_t vl = __riscv_vsetvlmax_e32m1();
    vint32m1_t lo = __riscv_vmin_vv_i32m1(*a, *b, vl);
    *b = __riscv_vmax_vv_i32m1(*a, *b, vl);
    *a = lo;
}

static inline void ttrvv64_mm(vint64m1_t *a, vint64m1_t *b) {
    size_t vl = __riscv_vsetvlmax_e64m1();
    vint64m1_t lo = __riscv_vmin_vv_i64m1(*a, *b, vl);
    *b = __riscv_vmax_vv_i64m1(*a, *b, vl);
    *a = lo;
}

static inline vint32m1_t ttrvv32_rev(vint32m1_t v) {
    size_t vl = __riscv_vsetvlmax_e32m1();
    vuint32m1_t idx = __riscv_vrsub_vx_u32m1(__riscv_vid_v_u32m1(vl), (uint32_t)(vl - 1u), vl);
    return __riscv_vrgather_vv_i32m1(v, idx, vl);
}

static inline vint64m1_t ttrvv64_rev(vint64m1_t v) {
    size_t vl = __riscv_vsetvlmax_e64m1();
    vuint64m1_t idx = __riscv_vrsub_vx_u64m1(__riscv_vid_v_u64m1(vl), (uint64_t)(vl - 1u), vl);
    return __riscv_vrgather_vv_i64m1(v, idx, vl);
}

static inline vint32m1_t ttrvv32_bitonic_stage(vint32m1_t v, uint32_t d,
                                               uint32_t block_mask, int down) {
    size_t vl = __riscv_vsetvlmax_e32m1();
    vuint32m1_t idx = __riscv_vid_v_u32m1(vl);
    vint32m1_t partner = __riscv_vrgather_vv_i32m1(v, __riscv_vxor_vx_u32m1(idx, d, vl), vl);
    vint32m1_t lo = __riscv_vmin_vv_i32m1(v, partner, vl);
    vint32m1_t hi = __riscv_vmax_vv_i32m1(v, partner, vl);
    vbool32_t hi_mask = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(idx, d, vl), 0u, vl);
    if (block_mask != 0u) {
        vbool32_t dir = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(idx, block_mask, vl), 0u, vl);
        hi_mask = __riscv_vmxor_mm_b32(hi_mask, dir, vl);
    }
    if (down) {
        hi_mask = __riscv_vmnot_m_b32(hi_mask, vl);
    }
    return __riscv_vmerge_vvm_i32m1(lo, hi, hi_mask, vl);
}

static inline vint64m1_t ttrvv64_bitonic_stage(vint64m1_t v, uint32_t d,
                                               uint32_t block_mask, int down) {
    size_t vl = __riscv_vsetvlmax_e64m1();
    vuint64m1_t idx = __riscv_vid_v_u64m1(vl);
    vint64m1_t partner = __riscv_vrgather_vv_i64m1(v, __riscv_vxor_vx_u64m1(idx, (uint64_t)d, vl), vl);
    vint64m1_t lo = __riscv_vmin_vv_i64m1(v, partner, vl);
    vint64m1_t hi = __riscv_vmax_vv_i64m1(v, partner, vl);
    vbool64_t hi_mask = __riscv_vmsne_vx_u64m1_b64(__riscv_vand_vx_u64m1(idx, (uint64_t)d, vl), 0ULL, vl);
    if (block_mask != 0u) {
        vbool64_t dir = __riscv_vmsne_vx_u64m1_b64(__riscv_vand_vx_u64m1(idx, (uint64_t)block_mask, vl), 0ULL, vl);
        hi_mask = __riscv_vmxor_mm_b64(hi_mask, dir, vl);
    }
    if (down) {
        hi_mask = __riscv_vmnot_m_b64(hi_mask, vl);
    }
    return __riscv_vmerge_vvm_i64m1(lo, hi, hi_mask, vl);
}

static inline void ttrvv32_vpm_round(vint32m1_t *vk, vint32m1_t *vm, uint32_t g) {
    size_t vl = __riscv_vsetvlmax_e32m1();
    vuint32m1_t idx = __riscv_vid_v_u32m1(vl);
    vuint32m1_t rev = __riscv_vxor_vx_u32m1(idx, (2u * g) - 1u, vl);
    vint32m1_t a = *vk;
    vint32m1_t vp = __riscv_vrgather_vv_i32m1(*vm, rev, vl);
    vint32m1_t lo = __riscv_vmin_vv_i32m1(a, vp, vl);
    vint32m1_t hi = __riscv_vmax_vv_i32m1(a, vp, vl);
    vbool32_t hi_mask = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(idx, g, vl), 0u, vl);
    vint32m1_t nk = __riscv_vmerge_vvm_i32m1(lo, hi, hi_mask, vl);
    vint32m1_t nm = __riscv_vrgather_vv_i32m1(__riscv_vmerge_vvm_i32m1(hi, lo, hi_mask, vl), rev, vl);
    for (uint32_t d = g >> 1; d > 0u; d >>= 1) {
        nk = ttrvv32_bitonic_stage(nk, d, 0u, 0);
        nm = ttrvv32_bitonic_stage(nm, d, 0u, 0);
    }
    *vk = nk;
    *vm = nm;
}

static inline void ttrvv64_vpm_round(vint64m1_t *vk, vint64m1_t *vm, uint32_t g) {
    size_t vl = __riscv_vsetvlmax_e64m1();
    vuint64m1_t idx = __riscv_vid_v_u64m1(vl);
    vuint64m1_t rev = __riscv_vxor_vx_u64m1(idx, (uint64_t)((2u * g) - 1u), vl);
    vint64m1_t a = *vk;
    vint64m1_t vp = __riscv_vrgather_vv_i64m1(*vm, rev, vl);
    vint64m1_t lo = __riscv_vmin_vv_i64m1(a, vp, vl);
    vint64m1_t hi = __riscv_vmax_vv_i64m1(a, vp, vl);
    vbool64_t hi_mask = __riscv_vmsne_vx_u64m1_b64(__riscv_vand_vx_u64m1(idx, (uint64_t)g, vl), 0ULL, vl);
    vint64m1_t nk = __riscv_vmerge_vvm_i64m1(lo, hi, hi_mask, vl);
    vint64m1_t nm = __riscv_vrgather_vv_i64m1(__riscv_vmerge_vvm_i64m1(hi, lo, hi_mask, vl), rev, vl);
    for (uint32_t d = g >> 1; d > 0u; d >>= 1) {
        nk = ttrvv64_bitonic_stage(nk, d, 0u, 0);
        nm = ttrvv64_bitonic_stage(nm, d, 0u, 0);
    }
    *vk = nk;
    *vm = nm;
}

static inline vint32m1_t ttrvv32_zip1(vint32m1_t a, vint32m1_t b) {
    size_t vl = __riscv_vsetvlmax_e32m1();
    vuint32m1_t idx = __riscv_vid_v_u32m1(vl);
    vuint32m1_t half = __riscv_vsrl_vx_u32m1(idx, 1u, vl);
    vint32m1_t ga = __riscv_vrgather_vv_i32m1(a, half, vl);
    vint32m1_t gb = __riscv_vrgather_vv_i32m1(b, half, vl);
    vbool32_t odd = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(idx, 1u, vl), 0u, vl);
    return __riscv_vmerge_vvm_i32m1(ga, gb, odd, vl);
}

static inline vint32m1_t ttrvv32_zip2(vint32m1_t a, vint32m1_t b) {
    size_t vl = __riscv_vsetvlmax_e32m1();
    vuint32m1_t idx = __riscv_vid_v_u32m1(vl);
    vuint32m1_t half = __riscv_vadd_vx_u32m1(__riscv_vsrl_vx_u32m1(idx, 1u, vl), (uint32_t)(vl >> 1), vl);
    vint32m1_t ga = __riscv_vrgather_vv_i32m1(a, half, vl);
    vint32m1_t gb = __riscv_vrgather_vv_i32m1(b, half, vl);
    vbool32_t odd = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(idx, 1u, vl), 0u, vl);
    return __riscv_vmerge_vvm_i32m1(ga, gb, odd, vl);
}

static inline vint64m1_t ttrvv64_zip1(vint64m1_t a, vint64m1_t b) {
    size_t vl = __riscv_vsetvlmax_e64m1();
    vuint64m1_t idx = __riscv_vid_v_u64m1(vl);
    vuint64m1_t half = __riscv_vsrl_vx_u64m1(idx, 1u, vl);
    vint64m1_t ga = __riscv_vrgather_vv_i64m1(a, half, vl);
    vint64m1_t gb = __riscv_vrgather_vv_i64m1(b, half, vl);
    vbool64_t odd = __riscv_vmsne_vx_u64m1_b64(__riscv_vand_vx_u64m1(idx, 1ULL, vl), 0ULL, vl);
    return __riscv_vmerge_vvm_i64m1(ga, gb, odd, vl);
}

static inline vint64m1_t ttrvv64_zip2(vint64m1_t a, vint64m1_t b) {
    size_t vl = __riscv_vsetvlmax_e64m1();
    vuint64m1_t idx = __riscv_vid_v_u64m1(vl);
    vuint64m1_t half = __riscv_vadd_vx_u64m1(__riscv_vsrl_vx_u64m1(idx, 1u, vl), (uint64_t)(vl >> 1), vl);
    vint64m1_t ga = __riscv_vrgather_vv_i64m1(a, half, vl);
    vint64m1_t gb = __riscv_vrgather_vv_i64m1(b, half, vl);
    vbool64_t odd = __riscv_vmsne_vx_u64m1_b64(__riscv_vand_vx_u64m1(idx, 1ULL, vl), 0ULL, vl);
    return __riscv_vmerge_vvm_i64m1(ga, gb, odd, vl);
}

static inline vint32m1_t ttrvv32_float_flip(vint32m1_t v) {
    size_t vl = __riscv_vsetvlmax_e32m1();
    vint32m1_t sgn = __riscv_vsra_vx_i32m1(v, 31u, vl);
    vint32m1_t mask = __riscv_vreinterpret_v_u32m1_i32m1(
        __riscv_vsrl_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(sgn), 1u, vl));
    return __riscv_vxor_vv_i32m1(v, mask, vl);
}

static inline vint64m1_t ttrvv64_float_flip(vint64m1_t v) {
    size_t vl = __riscv_vsetvlmax_e64m1();
    vint64m1_t sgn = __riscv_vsra_vx_i64m1(v, 63u, vl);
    vint64m1_t mask = __riscv_vreinterpret_v_u64m1_i64m1(
        __riscv_vsrl_vx_u64m1(__riscv_vreinterpret_v_i64m1_u64m1(sgn), 1u, vl));
    return __riscv_vxor_vv_i64m1(v, mask, vl);
}

#define VLA_B       rvv
#define VLA_PFX32   ttrvv32
#define VLA_PFX32F  ttrvv32f
#define VLA_PFX64   ttrvv64
#define VLA_PFX64F  ttrvv64f
#define VLA_VEC32   vint32m1_t
#define VLA_VEC64   vint64m1_t
#define VLA_LANES32 ((long long)__riscv_vsetvlmax_e32m1())
#define VLA_LANES64 ((long long)__riscv_vsetvlmax_e64m1())

#define VLA_LOAD32(p)     __riscv_vle32_v_i32m1((const int32_t *)(const void *)(p), __riscv_vsetvlmax_e32m1())
#define VLA_STORE32(p, v) __riscv_vse32_v_i32m1((int32_t *)(void *)(p), (v), __riscv_vsetvlmax_e32m1())
#define VLA_LOAD64(p)     __riscv_vle64_v_i64m1((const int64_t *)(const void *)(p), __riscv_vsetvlmax_e64m1())
#define VLA_STORE64(p, v) __riscv_vse64_v_i64m1((int64_t *)(void *)(p), (v), __riscv_vsetvlmax_e64m1())

#define VLA_TAIL_LOAD32(p, rem)     ttrvv32_tail_load((const int32_t *)(const void *)(p), (rem))
#define VLA_TAIL_STORE32(p, rem, v) ttrvv32_tail_store((int32_t *)(void *)(p), (rem), (v))
#define VLA_TAIL_LOAD64(p, rem)     ttrvv64_tail_load((const int64_t *)(const void *)(p), (rem))
#define VLA_TAIL_STORE64(p, rem, v) ttrvv64_tail_store((int64_t *)(void *)(p), (rem), (v))

#define VLA_SET1_32(x) __riscv_vmv_v_x_i32m1((int32_t)(x), __riscv_vsetvlmax_e32m1())
#define VLA_SET1_64(x) __riscv_vmv_v_x_i64m1((int64_t)(x), __riscv_vsetvlmax_e64m1())
#define VLA_XOR32(a, b) __riscv_vxor_vv_i32m1((a), (b), __riscv_vsetvlmax_e32m1())
#define VLA_XOR64(a, b) __riscv_vxor_vv_i64m1((a), (b), __riscv_vsetvlmax_e64m1())

#define VLA_MM32(a, b)  ttrvv32_mm(&(a), &(b))
#define VLA_MM64(a, b)  ttrvv64_mm(&(a), &(b))
#define VLA_MIN32(a, b) do { (a) = __riscv_vmin_vv_i32m1((a), (b), __riscv_vsetvlmax_e32m1()); } while (0)
#define VLA_MIN64(a, b) do { (a) = __riscv_vmin_vv_i64m1((a), (b), __riscv_vsetvlmax_e64m1()); } while (0)

#define VLA_REV32(v) ttrvv32_rev(v)
#define VLA_REV64(v) ttrvv64_rev(v)

#define VLA_BITONIC_STAGE32(v, d, block_mask, down) ttrvv32_bitonic_stage((v), (d), (block_mask), (down))
#define VLA_BITONIC_STAGE64(v, d, block_mask, down) ttrvv64_bitonic_stage((v), (d), (block_mask), (down))
#define VLA_VPM_ROUND32(vk_ptr, vm_ptr, g)          ttrvv32_vpm_round((vk_ptr), (vm_ptr), (g))
#define VLA_VPM_ROUND64(vk_ptr, vm_ptr, g)          ttrvv64_vpm_round((vk_ptr), (vm_ptr), (g))

#define VLA_ZIP1_32(a, b) ttrvv32_zip1((a), (b))
#define VLA_ZIP2_32(a, b) ttrvv32_zip2((a), (b))
#define VLA_ZIP1_64(a, b) ttrvv64_zip1((a), (b))
#define VLA_ZIP2_64(a, b) ttrvv64_zip2((a), (b))

#define VLA_FLOAT_FLIP32(v) ttrvv32_float_flip(v)
#define VLA_FLOAT_FLIP64(v) ttrvv64_float_flip(v)
#define VLA_S16_BACKEND     8
#define VLA_SEL_BACKEND     8
#define VLA_CMP_BACKEND     8

#include "ttsort_vla.inc"

int ttsort_rvv_is_pow2_vl(void) {
    size_t w = __riscv_vsetvlmax_e32m1();
    return (w >= 4u) && (w <= 16u) && ((w & (w - 1u)) == 0u);
}

#else
typedef int ttsort_rvv_unused_t;
#endif
