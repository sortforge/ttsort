/*
 * Shared vector-length-agnostic (VLA) SIMD backend template for ARM SVE and RISC-V RVV 1.0.
 *
 * Works across arbitrary power-of-2 hardware vector lengths (VLEN = 128, 256, 512, 1024, 2048)
 * with 32 vector registers, native 1-instruction 64-bit min/max, and predicated PROT_NONE-safe tails.
 *
 * Required macros before #include:
 *   VLA_B              - backend name (sve, rvv)
 *   VLA_PFX32          - internal 32-bit symbol prefix (ttsve32, ttrvv32)
 *   VLA_PFX32F         - internal f32 topk prefix (ttsve32f, ttrvv32f)
 *   VLA_PFX64          - internal 64-bit symbol prefix (ttsve64, ttrvv64)
 *   VLA_PFX64F         - internal f64 topk prefix (ttsve64f, ttrvv64f)
 *   VLA_VEC32, VLA_VEC64
 *   VLA_LANES32, VLA_LANES64
 *   VLA_LOAD32(p), VLA_STORE32(p, v)
 *   VLA_LOAD64(p), VLA_STORE64(p, v)
 *   VLA_TAIL_LOAD32(p, rem), VLA_TAIL_STORE32(p, rem, v)
 *   VLA_TAIL_LOAD64(p, rem), VLA_TAIL_STORE64(p, rem, v)
 *   VLA_SET1_32(x), VLA_SET1_64(x)
 *   VLA_XOR32(a, b), VLA_XOR64(a, b)
 *   VLA_MM32(a, b), VLA_MM64(a, b)
 *   VLA_MIN32(a, b), VLA_MIN64(a, b)
 *   VLA_REV32(v), VLA_REV64(v)
 *   VLA_BITONIC_STAGE32(v, d, block_mask, down)
 *   VLA_BITONIC_STAGE64(v, d, block_mask, down)
 *   VLA_VPM_ROUND32(vk_ptr, vm_ptr, g)
 *   VLA_VPM_ROUND64(vk_ptr, vm_ptr, g)
 *   VLA_ZIP1_32(a, b), VLA_ZIP2_32(a, b)
 *   VLA_ZIP1_64(a, b), VLA_ZIP2_64(a, b)
 *   VLA_FLOAT_FLIP32(v), VLA_FLOAT_FLIP64(v)
 */

#define VLA_CAT2(a, b) a##_##b
#define VLA_CAT(a, b)  VLA_CAT2(a, b)
#define VLA_FN32(name) VLA_CAT(VLA_PFX32, name)
#define VLA_FN64(name) VLA_CAT(VLA_PFX64, name)
#define VLA_PUB(name)  VLA_CAT(ttsort, VLA_CAT(VLA_B, name))

#define VLA_SCALAR_MM32(a, b) ttsort_ct_minmax32(&(a), &(b))
#define VLA_SCALAR_MM64(a, b) ttsort_ct_minmax64(&(a), &(b))

#define VPM_PFX     VLA_PFX32
#define VPM_TY      int32_t
#define VPM_VEC     VLA_VEC32
#define VPM_LOAD    VLA_LOAD32
#define VPM_STORE   VLA_STORE32
#define VPM_MM      VLA_MM32
#define VPM_REV     VLA_REV32
#define VPM_LANES   VLA_LANES32
#define VPM_REGS_32 1
#define VPM_ENABLE_BLOCKED_F4 1
#if TTSORT_MAX_STACK_BYTES < 2048
#define VPM_REVERSE_ONLY 1
#endif
#include "ttsort_vpm.inc"

#define VPM_PFX     VLA_PFX64
#define VPM_TY      int64_t
#define VPM_VEC     VLA_VEC64
#define VPM_LOAD    VLA_LOAD64
#define VPM_STORE   VLA_STORE64
#define VPM_MM      VLA_MM64
#define VPM_REV     VLA_REV64
#define VPM_LANES   VLA_LANES64
#define VPM_REGS_32 1
#define VPM_ENABLE_BLOCKED_F4 1
#if TTSORT_MAX_STACK_BYTES < 2048
#define VPM_REVERSE_ONLY 1
#endif
#include "ttsort_vpm.inc"

#define VC_PFX           VLA_PFX32
#define VC_B             VLA_B
#define VC_BITS          32
#define VC_VEC           VLA_VEC32
#define VC_LANES         VLA_LANES32
#define VC_LOAD          VLA_LOAD32
#define VC_STORE         VLA_STORE32
#define VC_TAIL_LOAD     VLA_TAIL_LOAD32
#define VC_TAIL_STORE    VLA_TAIL_STORE32
#define VC_SET1          VLA_SET1_32
#define VC_XOR           VLA_XOR32
#define VC_MM            VLA_MM32
#define VC_REV           VLA_REV32
#define VC_BITONIC_STAGE VLA_BITONIC_STAGE32
#define VC_VPM_ROUND     VLA_VPM_ROUND32
#define VC_ZIP1          VLA_ZIP1_32
#define VC_ZIP2          VLA_ZIP2_32
#define VC_FLOAT_FLIP    VLA_FLOAT_FLIP32
#include "ttsort_vla_core.inc"

#define VC_PFX           VLA_PFX64
#define VC_B             VLA_B
#define VC_BITS          64
#define VC_VEC           VLA_VEC64
#define VC_LANES         VLA_LANES64
#define VC_LOAD          VLA_LOAD64
#define VC_STORE         VLA_STORE64
#define VC_TAIL_LOAD     VLA_TAIL_LOAD64
#define VC_TAIL_STORE    VLA_TAIL_STORE64
#define VC_SET1          VLA_SET1_64
#define VC_XOR           VLA_XOR64
#define VC_MM            VLA_MM64
#define VC_REV           VLA_REV64
#define VC_BITONIC_STAGE VLA_BITONIC_STAGE64
#define VC_VPM_ROUND     VLA_VPM_ROUND64
#define VC_ZIP1          VLA_ZIP1_64
#define VC_ZIP2          VLA_ZIP2_64
#define VC_FLOAT_FLIP    VLA_FLOAT_FLIP64
#include "ttsort_vla_core.inc"

#ifndef TTSORT_SUPERCOP_ONLY

/* ==================== Vertical streaming top-k (32-register VLA) ==================== */

static inline void VLA_FN32(sort_pow2_asc_tk)(int32_t *p, long long n)  { VLA_FN32(sort_pow2)(p, n, 0); }
static inline void VLA_FN32(sort_pow2_desc_tk)(int32_t *p, long long n) { VLA_FN32(sort_pow2)(p, n, 1); }
static inline void VLA_FN32(merge_pow2_asc_tk)(int32_t *p, long long n) { VLA_FN32(V_pow2)(p, n, 0); }

#define TOPK_PFX            VLA_PFX32
#define TOPK_TY             int32_t
#define TOPK_UTY            uint32_t
#define TOPK_VEC            VLA_VEC32
#define TOPK_LANES          VLA_LANES32
#define TOPK_MAX_LANES      16
#define TOPK_MAX            INT32_MAX
#define TOPK_LOAD           VLA_LOAD32
#define TOPK_STORE          VLA_STORE32
#define TOPK_SET1           VLA_SET1_32
#define TOPK_XOR            VLA_XOR32
#define TOPK_MM             VLA_MM32
#define TOPK_VMIN           VLA_MIN32
#define TOPK_SCALAR_MM      ttsort_ct_minmax32
#define TOPK_SORT_FULL      VLA_PUB(int32)
#define TOPK_SORT_POW2_ASC  VLA_FN32(sort_pow2_asc_tk)
#define TOPK_SORT_POW2_DESC VLA_FN32(sort_pow2_desc_tk)
#define TOPK_MERGE_POW2_ASC VLA_FN32(merge_pow2_asc_tk)
#define TOPK_MERGE_MIN(acc, blk, B) do { \
    long long tt_w = VLA_LANES32, tt_i = 0; \
    for (; tt_i + tt_w <= (B); tt_i += tt_w) { \
        VLA_VEC32 tt_a = VLA_LOAD32((acc) + tt_i), tt_b = VLA_LOAD32((blk) + tt_i); \
        VLA_MIN32(tt_a, tt_b); \
        VLA_STORE32((acc) + tt_i, tt_a); \
    } \
    if (tt_i < (B)) { \
        long long tt_rem = (B) - tt_i; \
        VLA_VEC32 tt_a = VLA_TAIL_LOAD32((acc) + tt_i, tt_rem); \
        VLA_VEC32 tt_b = VLA_TAIL_LOAD32((blk) + tt_i, tt_rem); \
        VLA_MIN32(tt_a, tt_b); \
        VLA_TAIL_STORE32((acc) + tt_i, tt_rem, tt_a); \
    } \
} while (0)
#if TTSORT_MAX_STACK_BYTES >= 8192
#define TOPK_STACK_MAX_B    512
#elif TTSORT_MAX_STACK_BYTES >= 4096
#define TOPK_STACK_MAX_B    256
#else
#define TOPK_STACK_MAX_B    64
#endif
#define TOPK_PUB_SMALL      VLA_PUB(int32_topk)
#define TOPK_PUB_LARGE      VLA_PUB(int32_topk_largest)
#define TOPK_PUB_U_SMALL    VLA_PUB(uint32_topk)
#define TOPK_PUB_U_LARGE    VLA_PUB(uint32_topk_largest)
#define TOPK_PUB_F_SMALL    VLA_PUB(float32_topk)
#define TOPK_PUB_F_LARGE    VLA_PUB(float32_topk_largest)
#define TOPK_FLOAT_TY       float
#define TOPK_FLOAT_FLIP     VLA_FLOAT_FLIP32
#define TOPK_SCALAR_FLIP    ttsort_flip_f32_u32
#define TOPK_MASK_ZERO      0u
#define TOPK_MASK_ONES      0xFFFFFFFFu
#define TOPK_MASK_SIGN      0x80000000u
#define TOPK_MASK_SIGN_INV  0x7FFFFFFFu
#define TOPK_REGS_32
#include "ttsort_topk_vec.inc"

static inline void VLA_FN64(sort_pow2_asc_tk)(int64_t *p, long long n)  { VLA_FN64(sort_pow2)(p, n, 0); }
static inline void VLA_FN64(sort_pow2_desc_tk)(int64_t *p, long long n) { VLA_FN64(sort_pow2)(p, n, 1); }
static inline void VLA_FN64(merge_pow2_asc_tk)(int64_t *p, long long n) { VLA_FN64(V_pow2)(p, n, 0); }

#define TOPK_PFX            VLA_PFX64
#define TOPK_TY             int64_t
#define TOPK_UTY            uint64_t
#define TOPK_VEC            VLA_VEC64
#define TOPK_LANES          VLA_LANES64
#define TOPK_MAX_LANES      8
#define TOPK_MAX            INT64_MAX
#define TOPK_LOAD           VLA_LOAD64
#define TOPK_STORE          VLA_STORE64
#define TOPK_SET1           VLA_SET1_64
#define TOPK_XOR            VLA_XOR64
#define TOPK_MM             VLA_MM64
#define TOPK_VMIN           VLA_MIN64
#define TOPK_SCALAR_MM      ttsort_ct_minmax64
#define TOPK_SORT_FULL      VLA_PUB(int64)
#define TOPK_SORT_POW2_ASC  VLA_FN64(sort_pow2_asc_tk)
#define TOPK_SORT_POW2_DESC VLA_FN64(sort_pow2_desc_tk)
#define TOPK_MERGE_POW2_ASC VLA_FN64(merge_pow2_asc_tk)
#define TOPK_MERGE_MIN(acc, blk, B) do { \
    long long tt_w = VLA_LANES64, tt_i = 0; \
    for (; tt_i + tt_w <= (B); tt_i += tt_w) { \
        VLA_VEC64 tt_a = VLA_LOAD64((acc) + tt_i), tt_b = VLA_LOAD64((blk) + tt_i); \
        VLA_MIN64(tt_a, tt_b); \
        VLA_STORE64((acc) + tt_i, tt_a); \
    } \
    if (tt_i < (B)) { \
        long long tt_rem = (B) - tt_i; \
        VLA_VEC64 tt_a = VLA_TAIL_LOAD64((acc) + tt_i, tt_rem); \
        VLA_VEC64 tt_b = VLA_TAIL_LOAD64((blk) + tt_i, tt_rem); \
        VLA_MIN64(tt_a, tt_b); \
        VLA_TAIL_STORE64((acc) + tt_i, tt_rem, tt_a); \
    } \
} while (0)
#if TTSORT_MAX_STACK_BYTES >= 8192
#define TOPK_STACK_MAX_B    256
#elif TTSORT_MAX_STACK_BYTES >= 4096
#define TOPK_STACK_MAX_B    128
#else
#define TOPK_STACK_MAX_B    32
#endif
#define TOPK_PUB_SMALL      VLA_PUB(int64_topk)
#define TOPK_PUB_LARGE      VLA_PUB(int64_topk_largest)
#define TOPK_PUB_U_SMALL    VLA_PUB(uint64_topk)
#define TOPK_PUB_U_LARGE    VLA_PUB(uint64_topk_largest)
#define TOPK_PUB_F_SMALL    VLA_PUB(float64_topk)
#define TOPK_PUB_F_LARGE    VLA_PUB(float64_topk_largest)
#define TOPK_FLOAT_TY       double
#define TOPK_FLOAT_FLIP     VLA_FLOAT_FLIP64
#define TOPK_SCALAR_FLIP    ttsort_flip_f64_u64
#define TOPK_MASK_ZERO      0ULL
#define TOPK_MASK_ONES      0xFFFFFFFFFFFFFFFFULL
#define TOPK_MASK_SIGN      0x8000000000000000ULL
#define TOPK_MASK_SIGN_INV  0x7FFFFFFFFFFFFFFFULL
#define TOPK_REGS_32
#include "ttsort_topk_vec.inc"

/* Native VLA aux modules (16-bit, select, compact) + packed 32+32 topk_kv/argtopk. */
#ifdef VLA_S16_BACKEND
#define S16_PFX       VLA_B
#define S16_BACKEND   VLA_S16_BACKEND
#include "ttsort_16.inc"
#endif

#ifdef VLA_SEL_BACKEND
#define SEL_PFX       VLA_B
#define SEL_BACKEND   VLA_SEL_BACKEND
#include "ttsort_select.inc"
#endif

#ifdef VLA_CMP_BACKEND
#define CMP_PFX       VLA_B
#define CMP_BACKEND   VLA_CMP_BACKEND
#include "ttsort_compact.inc"
#endif

#define KV_PFX        VLA_B
#define KV_BACKEND    1
#define KV_PK32_ONLY  1
#define KV_SORT_INT64 VLA_PUB(int64)
#include "ttsort_kv.inc"

#endif /* TTSORT_SUPERCOP_ONLY */

#undef VLA_CAT2
#undef VLA_CAT
#undef VLA_FN32
#undef VLA_FN64
#undef VLA_PUB
#undef VLA_SCALAR_MM32
#undef VLA_SCALAR_MM64
#undef VLA_B
#undef VLA_PFX32
#undef VLA_PFX32F
#undef VLA_PFX64
#undef VLA_PFX64F
#undef VLA_VEC32
#undef VLA_VEC64
#undef VLA_LANES32
#undef VLA_LANES64
#undef VLA_LOAD32
#undef VLA_STORE32
#undef VLA_LOAD64
#undef VLA_STORE64
#undef VLA_TAIL_LOAD32
#undef VLA_TAIL_STORE32
#undef VLA_TAIL_LOAD64
#undef VLA_TAIL_STORE64
#undef VLA_SET1_32
#undef VLA_SET1_64
#undef VLA_XOR32
#undef VLA_XOR64
#undef VLA_MM32
#undef VLA_MM64
#undef VLA_MIN32
#undef VLA_MIN64
#undef VLA_REV32
#undef VLA_REV64
#undef VLA_BITONIC_STAGE32
#undef VLA_BITONIC_STAGE64
#undef VLA_VPM_ROUND32
#undef VLA_VPM_ROUND64
#undef VLA_ZIP1_32
#undef VLA_ZIP2_32
#undef VLA_ZIP1_64
#undef VLA_ZIP2_64
#undef VLA_FLOAT_FLIP32
#undef VLA_FLOAT_FLIP64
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
#undef VPM_REVERSE_ONLY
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
#undef TOPK_PFX
#undef TOPK_TY
#undef TOPK_UTY
#undef TOPK_VEC
#undef TOPK_LANES
#undef TOPK_MAX_LANES
#undef TOPK_MAX
#undef TOPK_LOAD
#undef TOPK_STORE
#undef TOPK_SET1
#undef TOPK_XOR
#undef TOPK_MM
#undef TOPK_VMIN
#undef TOPK_SCALAR_MM
#undef TOPK_SORT_FULL
#undef TOPK_SORT_POW2_ASC
#undef TOPK_SORT_POW2_DESC
#undef TOPK_MERGE_POW2_ASC
#undef TOPK_MERGE_MIN
#undef TOPK_STACK_MAX_B
#undef TOPK_PUB_SMALL
#undef TOPK_PUB_LARGE
#undef TOPK_PUB_U_SMALL
#undef TOPK_PUB_U_LARGE
#undef TOPK_PUB_F_SMALL
#undef TOPK_PUB_F_LARGE
#undef TOPK_MASK_ZERO
#undef TOPK_MASK_ONES
#undef TOPK_MASK_SIGN
#undef TOPK_MASK_SIGN_INV
#undef TOPK_FLOAT_TY
#undef TOPK_FLOAT_FLIP
#undef TOPK_SCALAR_FLIP
#undef TOPK_REGS_32
#undef KV_PFX
#undef KV_BACKEND
#undef KV_PK32_ONLY
#undef KV_SORT_INT64
#undef VLA_S16_BACKEND
#undef VLA_SEL_BACKEND
#undef VLA_CMP_BACKEND
#undef S16_PFX
#undef S16_BACKEND
#undef SEL_PFX
#undef SEL_BACKEND
#undef CMP_PFX
#undef CMP_BACKEND
#undef VC_PFX
#undef VC_B
#undef VC_BITS
#undef VC_VEC
#undef VC_LANES
#undef VC_LOAD
#undef VC_STORE
#undef VC_TAIL_LOAD
#undef VC_TAIL_STORE
#undef VC_SET1
#undef VC_XOR
#undef VC_MM
#undef VC_REV
#undef VC_BITONIC_STAGE
#undef VC_VPM_ROUND
#undef VC_ZIP1
#undef VC_ZIP2
#undef VC_FLOAT_FLIP
