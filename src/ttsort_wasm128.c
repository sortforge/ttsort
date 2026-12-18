/* WebAssembly SIMD128 backend for int32x4 and int64x2. */
#if defined(__wasm_simd128__)
#include "ttsort_internal.h"
#include <wasm_simd128.h>

TTSORT_UNUSED static inline v128_t ttw32_rev4(v128_t v) {
    return wasm_i32x4_shuffle(v, v, 3, 2, 1, 0);
}

TTSORT_UNUSED static inline v128_t ttw64_rev2(v128_t v) {
    return wasm_i64x2_shuffle(v, v, 1, 0);
}

TTSORT_UNUSED static inline v128_t ttw32_swap_pairs(v128_t v) {
    return wasm_i32x4_shuffle(v, v, 1, 0, 3, 2);
}

TTSORT_UNUSED static inline v128_t ttw32_swap_halves(v128_t v) {
    return wasm_i32x4_shuffle(v, v, 2, 3, 0, 1);
}

TTSORT_UNUSED static inline v128_t ttw32_tail_load(const int32_t *ptr, long long rem) {
    v128_t ramp = wasm_i8x16_const(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    v128_t off = wasm_i32x4_const(0, 1, 2, 3);
    int8_t sh_bytes = (int8_t)(4u * (uint32_t)(4 - rem));
    v128_t idx = wasm_i8x16_add(ramp, wasm_i8x16_splat(sh_bytes));
    v128_t sh = wasm_i8x16_swizzle(wasm_v128_load(ptr + rem - 4), idx);
    v128_t mask = wasm_i32x4_lt(off, wasm_i32x4_splat((int32_t)rem));
    return wasm_v128_bitselect(sh, wasm_i32x4_splat(INT32_MAX), mask);
}

TTSORT_UNUSED static inline void ttw32_tail_store(int32_t *ptr, long long rem, v128_t v) {
    v128_t ramp = wasm_i8x16_const(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    v128_t off = wasm_i32x4_const(0, 1, 2, 3);
    long long sh = 4 - rem;
    int8_t sh_bytes = (int8_t)(4u * (uint32_t)sh);
    v128_t idx = wasm_i8x16_sub(ramp, wasm_i8x16_splat(sh_bytes));
    v128_t vsh = wasm_i8x16_swizzle(v, idx);
    v128_t keep = wasm_v128_load(ptr + rem - 4);
    v128_t mask = wasm_i32x4_lt(off, wasm_i32x4_splat((int32_t)sh));
    wasm_v128_store(ptr + rem - 4, wasm_v128_bitselect(keep, vsh, mask));
}

TTSORT_UNUSED static inline v128_t ttw32_load_tail(const int32_t *x, long long base, long long n) {
    v128_t ramp = wasm_i8x16_const(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    v128_t off = wasm_i32x4_const(0, 1, 2, 3);
    long long pos = n < base + 4 ? n : base + 4;
    int8_t sh_bytes = (int8_t)(4u * ((4u - ((uint32_t)pos & 3u)) & 3u));
    v128_t raw = wasm_v128_load(x + pos - 4);
    v128_t idx = wasm_i8x16_add(ramp, wasm_i8x16_splat(sh_bytes));
    v128_t sh = wasm_i8x16_swizzle(raw, idx);
    v128_t mask = wasm_i32x4_lt(wasm_i32x4_add(wasm_i32x4_splat((int32_t)base), off),
                                wasm_i32x4_splat((int32_t)pos));
    return wasm_v128_bitselect(sh, wasm_i32x4_splat(INT32_MAX), mask);
}

TTSORT_UNUSED static inline void ttw32_store_tail(int32_t *x, long long base, long long n, v128_t v) {
    v128_t ramp = wasm_i8x16_const(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    long long pos = n < base + 4 ? n : base + 4;
    int8_t sh_bytes = (int8_t)(4u * ((4u - ((uint32_t)pos & 3u)) & 3u));
    v128_t idx = wasm_i8x16_sub(ramp, wasm_i8x16_splat(sh_bytes));
    wasm_v128_store(x + pos - 4, wasm_i8x16_swizzle(v, idx));
}

TTSORT_UNUSED static inline v128_t ttw_u32_tail_load(const uint32_t *ptr, long long rem) {
    v128_t ramp = wasm_i8x16_const(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    v128_t off = wasm_i32x4_const(0, 1, 2, 3);
    int8_t sh_bytes = (int8_t)(4u * (uint32_t)(4 - rem));
    v128_t idx = wasm_i8x16_add(ramp, wasm_i8x16_splat(sh_bytes));
    v128_t sh = wasm_i8x16_swizzle(wasm_v128_load(ptr + rem - 4), idx);
    v128_t mask = wasm_i32x4_lt(off, wasm_i32x4_splat((int32_t)rem));
    return wasm_v128_bitselect(sh, wasm_u32x4_splat(UINT32_MAX), mask);
}

TTSORT_UNUSED static inline void ttw_u32_tail_store(uint32_t *ptr, long long rem, v128_t v) {
    ttw32_tail_store((int32_t *)ptr, rem, v);
}

TTSORT_UNUSED static inline v128_t ttw_u32_load_tail(const uint32_t *x, long long base, long long n) {
    v128_t ramp = wasm_i8x16_const(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    v128_t off = wasm_i32x4_const(0, 1, 2, 3);
    long long pos = n < base + 4 ? n : base + 4;
    int8_t sh_bytes = (int8_t)(4u * ((4u - ((uint32_t)pos & 3u)) & 3u));
    v128_t raw = wasm_v128_load(x + pos - 4);
    v128_t idx = wasm_i8x16_add(ramp, wasm_i8x16_splat(sh_bytes));
    v128_t sh = wasm_i8x16_swizzle(raw, idx);
    v128_t mask = wasm_i32x4_lt(wasm_i32x4_add(wasm_i32x4_splat((int32_t)base), off),
                                wasm_i32x4_splat((int32_t)pos));
    return wasm_v128_bitselect(sh, wasm_u32x4_splat(UINT32_MAX), mask);
}

TTSORT_UNUSED static inline void ttw_u32_store_tail(uint32_t *x, long long base, long long n, v128_t v) {
    ttw32_store_tail((int32_t *)x, base, n, v);
}

TTSORT_UNUSED static inline v128_t ttw64_tail_load(const int64_t *ptr, long long rem) {
    (void)rem;
    return wasm_i64x2_make(*ptr, INT64_MAX);
}

TTSORT_UNUSED static inline v128_t ttw64_tail_load_xor(const int64_t *ptr, long long rem) {
    (void)rem;
    return wasm_i64x2_make((int64_t)((uint64_t)*ptr ^ 0x8000000000000000ULL), INT64_MAX);
}

TTSORT_UNUSED static inline void ttw64_tail_store(int64_t *ptr, long long rem, v128_t v) {
    (void)rem;
    *ptr = wasm_i64x2_extract_lane(v, 0);
}

TTSORT_UNUSED static inline v128_t ttw32_float_flip(v128_t v) {
    return wasm_v128_xor(v, wasm_u32x4_shr(wasm_i32x4_shr(v, 31), 1));
}

TTSORT_UNUSED static inline v128_t ttw64_float_flip(v128_t v) {
    return wasm_v128_xor(v, wasm_u64x2_shr(wasm_i64x2_shr(v, 63), 1));
}

#define V128_B              wasm128
#define V128_PFX32          ttw32
#define V128_PFX32U         ttw32_u
#define V128_PFX32F         ttw32f
#define V128_PFX64          ttw64
#define V128_PFX64F         ttw64f
#define V128_VEC            v128_t
#define V128_REGS_32        1

#define V128_LOAD32(p)      wasm_v128_load(p)
#define V128_STORE32(p, v)  wasm_v128_store((p), (v))
#define V128_LOAD64(p)      wasm_v128_load(p)
#define V128_STORE64(p, v)  wasm_v128_store((p), (v))
#define V128_SET1_32(x)     wasm_i32x4_splat(x)
#define V128_SET1_64(x)     wasm_i64x2_splat(x)
#define V128_XOR(a, b)      wasm_v128_xor((a), (b))
#define V128_NOT32(v)       wasm_v128_not(v)

#define V128_MM32(a, b) do { \
    v128_t tt_lo = wasm_i32x4_min((a), (b)); \
    (b) = wasm_i32x4_max((a), (b)); \
    (a) = tt_lo; \
} while (0)

#define V128_MM32U(a, b) do { \
    v128_t tt_lo = wasm_u32x4_min((a), (b)); \
    (b) = wasm_u32x4_max((a), (b)); \
    (a) = tt_lo; \
} while (0)

#define V128_MIN32(a, b) ((a) = wasm_i32x4_min((a), (b)))

#define V128_MM64(a, b) do { \
    v128_t tt_m = wasm_i64x2_gt((a), (b)); \
    v128_t tt_lo = wasm_v128_bitselect((b), (a), tt_m); \
    (b) = wasm_v128_bitselect((a), (b), tt_m); \
    (a) = tt_lo; \
} while (0)

#define V128_MIN64(a, b) ((a) = wasm_v128_bitselect((b), (a), wasm_i64x2_gt((a), (b))))

#define V128_REV4_32(v)        ttw32_rev4(v)
#define V128_REV2_64(v)        ttw64_rev2(v)
#define V128_SWAP_PAIRS32(v)   ttw32_swap_pairs(v)
#define V128_SWAP_HALVES32(v)  ttw32_swap_halves(v)
#define V128_TRN1_32(a, b)     wasm_i32x4_shuffle((a), (b), 0, 4, 2, 6)
#define V128_TRN2_32(a, b)     wasm_i32x4_shuffle((a), (b), 1, 5, 3, 7)
#define V128_ZIP1_32(a, b)     wasm_i32x4_shuffle((a), (b), 0, 4, 1, 5)
#define V128_ZIP2_32(a, b)     wasm_i32x4_shuffle((a), (b), 2, 6, 3, 7)
#define V128_ZIP1_64(a, b)           wasm_i64x2_shuffle((a), (b), 0, 2)
#define V128_ZIP2_64(a, b)           wasm_i64x2_shuffle((a), (b), 1, 3)
#define V128_EXT32(a, b, imm)        wasm_i32x4_shuffle((a), (b), (imm), (imm) + 1, (imm) + 2, (imm) + 3)
#define V128_GET_LANE32(v, imm)      wasm_i32x4_extract_lane((v), (imm))
#define V128_SET_LANE32(val, v, imm) wasm_i32x4_replace_lane((v), (imm), (val))

#define V128_TAIL_LOAD32(p, rem)          ttw32_tail_load((p), (rem))
#define V128_TAIL_STORE32(p, rem, v)      ttw32_tail_store((p), (rem), (v))
#define V128_TAIL_LOAD32U(p, rem)         ttw_u32_tail_load((p), (rem))
#define V128_TAIL_STORE32U(p, rem, v)     ttw_u32_tail_store((p), (rem), (v))
#define V128_TAIL_LOAD64(p, rem)          ttw64_tail_load((p), (rem))
#define V128_TAIL_LOAD64_XOR(p, rem)      ttw64_tail_load_xor((p), (rem))
#define V128_TAIL_STORE64(p, rem, v)      ttw64_tail_store((p), (rem), (v))
#define V128_LOAD_TAIL32(x, base, n)      ttw32_load_tail((x), (base), (n))
#define V128_STORE_TAIL32(x, base, n, v)  ttw32_store_tail((x), (base), (n), (v))
#define V128_LOAD_TAIL32U(x, base, n)     ttw_u32_load_tail((x), (base), (n))
#define V128_STORE_TAIL32U(x, base, n, v) ttw_u32_store_tail((x), (base), (n), (v))

#define V128_FLOAT_FLIP32(v)   ttw32_float_flip(v)
#define V128_FLOAT_FLIP64(v)   ttw64_float_flip(v)
#define V128_AUX_BACKEND       6

#include "ttsort_vec128.inc"

#endif /* __wasm_simd128__ */
