/* ARM64 NEON backend for int32x4 and int64x2 (shared 128-bit template). */
#if defined(__aarch64__) || defined(_M_ARM64)
#include "ttsort_internal.h"
#include <arm_neon.h>

static inline int32x4_t ttn32_tail_load(const int32_t *ptr, long long rem) {
    static const uint8_t ramp[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    static const int32_t off[4] = {0, 1, 2, 3};
    uint8_t sh_bytes = (uint8_t)(4u * (uint32_t)(4 - rem));
    uint8x16_t idx = vaddq_u8(vld1q_u8(ramp), vdupq_n_u8(sh_bytes));
    int32x4_t sh = vreinterpretq_s32_s8(
        vqtbl1q_s8(vreinterpretq_s8_s32(vld1q_s32(ptr + rem - 4)), idx));
    uint32x4_t mask = vcltq_s32(vld1q_s32(off), vdupq_n_s32((int32_t)rem));
    return vbslq_s32(mask, sh, vdupq_n_s32(INT32_MAX));
}

static inline void ttn32_tail_store(int32_t *ptr, long long rem, int32x4_t v) {
    static const uint8_t ramp[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    static const int32_t off[4] = {0, 1, 2, 3};
    long long sh = 4 - rem;
    uint8x16_t idx = vsubq_u8(vld1q_u8(ramp), vdupq_n_u8((uint8_t)(4u * (uint32_t)sh)));
    int32x4_t vsh = vreinterpretq_s32_s8(vqtbl1q_s8(vreinterpretq_s8_s32(v), idx));
    int32x4_t keep = vld1q_s32(ptr + rem - 4);
    uint32x4_t mask = vcltq_s32(vld1q_s32(off), vdupq_n_s32((int32_t)sh));
    vst1q_s32(ptr + rem - 4, vbslq_s32(mask, keep, vsh));
}

static inline int64x2_t ttn64_tail_load(const int64_t *ptr, long long rem) {
    (void)rem;
    return vextq_s64(vld1q_s64(ptr - 1), vdupq_n_s64(INT64_MAX), 1);
}

static inline void ttn64_tail_store(int64_t *ptr, long long rem, int64x2_t v) {
    (void)rem;
    vst1q_s64(ptr - 1, vzip1q_s64(vld1q_s64(ptr - 1), v));
}

static inline int32x4_t ttn32_load_tail(const int32_t *x, long long base, long long n) {
    static const uint8_t ramp[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    static const int32_t off[4] = {0, 1, 2, 3};
    long long pos = n < base + 4 ? n : base + 4;
    uint8_t sh_bytes = (uint8_t)(4u * ((4u - ((uint32_t)pos & 3u)) & 3u));
    int32x4_t raw = vld1q_s32(x + pos - 4);
    uint8x16_t idx = vaddq_u8(vld1q_u8(ramp), vdupq_n_u8(sh_bytes));
    int32x4_t sh = vreinterpretq_s32_s8(vqtbl1q_s8(vreinterpretq_s8_s32(raw), idx));
    uint32x4_t mask = vcltq_s32(vaddq_s32(vdupq_n_s32((int32_t)base), vld1q_s32(off)),
                                vdupq_n_s32((int32_t)pos));
    return vbslq_s32(mask, sh, vdupq_n_s32(INT32_MAX));
}

static inline void ttn32_store_tail(int32_t *x, long long base, long long n, int32x4_t v) {
    static const uint8_t ramp[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    long long pos = n < base + 4 ? n : base + 4;
    uint8_t sh_bytes = (uint8_t)(4u * ((4u - ((uint32_t)pos & 3u)) & 3u));
    uint8x16_t idx = vsubq_u8(vld1q_u8(ramp), vdupq_n_u8(sh_bytes));
    int32x4_t sh = vreinterpretq_s32_s8(vqtbl1q_s8(vreinterpretq_s8_s32(v), idx));
    vst1q_s32(x + pos - 4, sh);
}

static inline int32x4_t ttn32_rev4(int32x4_t v) {
    int32x4_t s = vrev64q_s32(v);
    return vextq_s32(s, s, 2);
}

static inline int64x2_t ttn64_rev2(int64x2_t v) {
    return vextq_s64(v, v, 1);
}

static inline int32x4_t ttn32_swap_halves(int32x4_t v) {
    return vextq_s32(v, v, 2);
}

static inline int32x4_t ttn32_float_flip(int32x4_t v) {
    uint32x4_t m = vshrq_n_u32(vreinterpretq_u32_s32(vshrq_n_s32(v, 31)), 1);
    return vreinterpretq_s32_u32(veorq_u32(vreinterpretq_u32_s32(v), m));
}

static inline int64x2_t ttn64_float_flip(int64x2_t v) {
    uint64x2_t m = vshrq_n_u64(vreinterpretq_u64_s64(vshrq_n_s64(v, 63)), 1);
    return vreinterpretq_s64_u64(veorq_u64(vreinterpretq_u64_s64(v), m));
}

#define V128_B            neon
#define V128_PFX32        ttn32
#define V128_PFX32F       ttn32f
#define V128_PFX64        ttn64
#define V128_PFX64F       ttn64f
#define V128_VEC32        int32x4_t
#define V128_VEC64        int64x2_t
#define V128_REGS_32      1
#define V128_AUX_BACKEND  4

#define V128_LOAD32(p)     vld1q_s32((const int32_t *)(p))
#define V128_STORE32(p, v) vst1q_s32((int32_t *)(p), (v))
#define V128_LOAD64(p)     vld1q_s64((const int64_t *)(p))
#define V128_STORE64(p, v) vst1q_s64((int64_t *)(p), (v))
#define V128_SET1_32(x)    vdupq_n_s32(x)
#define V128_SET1_64(x)    vdupq_n_s64(x)
#define V128_XOR32(a, b)   veorq_s32((a), (b))
#define V128_XOR64(a, b)   veorq_s64((a), (b))
#define V128_NOT32(v)      vmvnq_s32(v)

#define V128_MM32(a, b) do { \
    int32x4_t tt_lo = vminq_s32((a), (b)); \
    (b) = vmaxq_s32((a), (b)); \
    (a) = tt_lo; \
} while (0)

#define V128_MIN32(a, b) do { \
    (a) = vminq_s32((a), (b)); \
} while (0)

#define V128_MM64(a, b) do { \
    uint64x2_t tt_m = vcgtq_s64((a), (b)); \
    int64x2_t tt_lo = vbslq_s64(tt_m, (b), (a)); \
    (b) = vbslq_s64(tt_m, (a), (b)); \
    (a) = tt_lo; \
} while (0)

#define V128_MIN64(a, b) do { \
    (a) = vbslq_s64(vcgtq_s64((a), (b)), (b), (a)); \
} while (0)

#define V128_REV4_32(v)       ttn32_rev4(v)
#define V128_REV2_64(v)       ttn64_rev2(v)
#define V128_SWAP_PAIRS32(v)  vrev64q_s32(v)
#define V128_SWAP_HALVES32(v) ttn32_swap_halves(v)
#define V128_TRN1_32(a, b)    vtrn1q_s32((a), (b))
#define V128_TRN2_32(a, b)    vtrn2q_s32((a), (b))
#define V128_ZIP1_32(a, b)    vzip1q_s32((a), (b))
#define V128_ZIP2_32(a, b)    vzip2q_s32((a), (b))
#define V128_ZIP1_64(a, b)    vtrn1q_s64((a), (b))
#define V128_ZIP2_64(a, b)    vtrn2q_s64((a), (b))
#define V128_ZIP1_64_32(a, b) \
    vreinterpretq_s32_s64(vzip1q_s64(vreinterpretq_s64_s32(a), vreinterpretq_s64_s32(b)))
#define V128_ZIP2_64_32(a, b) \
    vreinterpretq_s32_s64(vzip2q_s64(vreinterpretq_s64_s32(a), vreinterpretq_s64_s32(b)))
#define V128_EXT32(a, b, imm)        vextq_s32((a), (b), (imm))
#define V128_GET_LANE32(v, imm)      vgetq_lane_s32((v), (imm))
#define V128_SET_LANE32(val, v, imm) vsetq_lane_s32((val), (v), (imm))

#define V128_TAIL_LOAD32(p, rem)        ttn32_tail_load((p), (rem))
#define V128_TAIL_STORE32(p, rem, v)    ttn32_tail_store((p), (rem), (v))
#define V128_TAIL_LOAD64(p, rem)        ttn64_tail_load((p), (rem))
#define V128_TAIL_STORE64(p, rem, v)    ttn64_tail_store((p), (rem), (v))
#define V128_LOAD_TAIL32(x, base, n)    ttn32_load_tail((x), (base), (n))
#define V128_STORE_TAIL32(x, base, n, v) ttn32_store_tail((x), (base), (n), (v))

#define V128_FLOAT_FLIP32(v) ttn32_float_flip(v)
#define V128_FLOAT_FLIP64(v) ttn64_float_flip(v)

#include "ttsort_vec128.inc"
#endif /* __aarch64__ || _M_ARM64 */
