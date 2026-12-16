/*
 * Shared 128-bit SIMD backend template (int32x4 + int64x2) for SSE4.2, NEON, and WASM SIMD128.
 *
 * Required macros before #include:
 *   V128_B              - backend name (sse42, neon, wasm128)
 *   V128_PFX32          - internal 32-bit symbol prefix (e.g. tts32, ttn32, ttw32)
 *   V128_PFX32F         - internal f32 topk prefix (e.g. tts32f, ttn32f, ttw32f)
 *   V128_PFX64          - internal 64-bit symbol prefix (e.g. tts64, ttn64, ttw64)
 *   V128_PFX64F         - internal f64 topk prefix (e.g. tts64f, ttn64f, ttw64f)
 *   V128_VEC            - 128-bit vector type (__m128i, v128_t), OR V128_VEC32 + V128_VEC64
 *   V128_LOAD32(p), V128_STORE32(p, v)
 *   V128_LOAD64(p), V128_STORE64(p, v)
 *   V128_SET1_32(x), V128_SET1_64(x)
 *   V128_XOR(a, b)      - OR V128_XOR32(a, b) + V128_XOR64(a, b)
 *   V128_MM32(a, b), V128_MM64(a, b), V128_MIN32(a, b), V128_MIN64(a, b)
 *   V128_REV4_32(v), V128_REV2_64(v)
 *   V128_SWAP_PAIRS32(v), V128_SWAP_HALVES32(v)
 *   V128_TRN1_32(a, b), V128_TRN2_32(a, b)
 *   V128_ZIP1_32(a, b), V128_ZIP2_32(a, b)
 *   V128_ZIP1_64(a, b), V128_ZIP2_64(a, b)
 *   V128_TAIL_LOAD32(p, rem), V128_TAIL_STORE32(p, rem, v)
 *   V128_TAIL_LOAD64(p, rem), V128_TAIL_STORE64(p, rem, v)
 *   V128_LOAD_TAIL32(x, base, n), V128_STORE_TAIL32(x, base, n, v)
 *   V128_FLOAT_FLIP32(v), V128_FLOAT_FLIP64(v)
 * Optional:
 *   V128_VEC32, V128_VEC64           - distinct 32/64-bit vector types (default: V128_VEC)
 *   V128_XOR32, V128_XOR64           - distinct 32/64-bit bitwise XOR (default: V128_XOR)
 *   V128_ZIP1_64_32, V128_ZIP2_64_32 - 64-bit zip on V128_VEC32 (default: V128_ZIP1_64/ZIP2_64)
 *   V128_NOT32(v)                    - bitwise NOT on V128_VEC32 (default: XOR with -1)
 *   V128_AUX_BACKEND                 - backend ID for compact/select/kv/16/128 (default: 1)
 *   V128_REGS_32                     - define on 32-register targets (requires V128_EXT32,
 *                                      V128_GET_LANE32, V128_SET_LANE32)
 *   V128_PREFER_2X_K4_64             - define for 2x-parallel 64-bit k=4 top-k
 */

#ifndef V128_VEC32
#define V128_VEC32 V128_VEC
#endif
#ifndef V128_VEC64
#define V128_VEC64 V128_VEC
#endif
#ifndef V128_XOR32
#define V128_XOR32 V128_XOR
#endif
#ifndef V128_XOR64
#define V128_XOR64 V128_XOR
#endif
#ifndef V128_ZIP1_64_32
#define V128_ZIP1_64_32 V128_ZIP1_64
#endif
#ifndef V128_ZIP2_64_32
#define V128_ZIP2_64_32 V128_ZIP2_64
#endif
#ifndef V128_NOT32
#define V128_NOT32(v) V128_XOR32((v), V128_SET1_32(-1))
#endif
#ifndef V128_AUX_BACKEND
#define V128_AUX_BACKEND 1
#endif

#define V128_CAT2(a, b) a##_##b
#define V128_CAT(a, b)  V128_CAT2(a, b)
#define V128_FN32(name) V128_CAT(V128_PFX32, name)
#define V128_FN64(name) V128_CAT(V128_PFX64, name)
#define V128_PUB(name)  V128_CAT(ttsort, V128_CAT(V128_B, name))
#if defined(__GNUC__) || defined(__clang__)
#define V128_AINLINE    static inline __attribute__((always_inline))
#else
#define V128_AINLINE    static inline
#endif

#define V128_SCALAR_MM32(a, b) ttsort_ct_minmax32(&(a), &(b))
#define V128_SCALAR_MM64(a, b) ttsort_ct_minmax64(&(a), &(b))

#define VPM_PFX     V128_PFX32
#define VPM_TY      int32_t
#define VPM_VEC     V128_VEC32
#define VPM_LOAD    V128_LOAD32
#define VPM_STORE   V128_STORE32
#define VPM_MM      V128_MM32
#define VPM_REV     V128_REV4_32
#define VPM_LANES   4
#define VPM_ENABLE_BLOCKED_F4 1
#ifdef V128_REGS_32
#define VPM_REGS_32 1
#endif
#if TTSORT_MAX_STACK_BYTES < 2048
#define VPM_REVERSE_ONLY 1
#endif
#include "ttsort_vpm.inc"

#define VPM_PFX     V128_PFX64
#define VPM_TY      int64_t
#define VPM_VEC     V128_VEC64
#define VPM_LOAD    V128_LOAD64
#define VPM_STORE   V128_STORE64
#define VPM_MM      V128_MM64
#define VPM_REV     V128_REV2_64
#define VPM_LANES   2
#define VPM_ENABLE_BLOCKED_F4 1
#define VPM_BLK_MIN_STRIDE    8
#define VPM_NO_VMERGE         1
#ifdef V128_REGS_32
#define VPM_REGS_32 1
#endif
#if TTSORT_MAX_STACK_BYTES < 2048
#define VPM_REVERSE_ONLY 1
#endif
#include "ttsort_vpm.inc"

#define LM_PFX           V128_PFX32
#define LM_TY            int32_t
#define LM_VEC           V128_VEC32
#define LM_LOAD          V128_LOAD32
#define LM_STORE         V128_STORE32
#define LM_MM            V128_MM32
#define LM_SCALAR_MM     ttsort_ct_minmax32
#define LM_TAIL_LOAD     V128_TAIL_LOAD32
#define LM_TAIL_STORE    V128_TAIL_STORE32
#define LM_LANES         4
#ifdef V128_REGS_32
#define LM_MIN_Q         64
#define LM_SMALL_V_DECLS static void V128_FN32(V_8to16)(int32_t *x, long long n); \
    static void V128_FN32(V_16to32)(int32_t *x, long long n); \
    static void V128_FN32(V_32to64)(int32_t *x, long long n);
#define LM_SMALL_V_HOOK  if (q == 8)  { V128_FN32(V_8to16)(x, n); return; } \
    if (q == 16) { V128_FN32(V_16to32)(x, n); return; } \
    if (q == 32) { V128_FN32(V_32to64)(x, n); return; }
#else
#define LM_MIN_Q         32
#define LM_SMALL_V_DECLS static void V128_FN32(V_8to16)(int32_t *x, long long n); \
    static void V128_FN32(V_16to32)(int32_t *x, long long n);
#define LM_SMALL_V_HOOK  if (q == 8)  { V128_FN32(V_8to16)(x, n); return; } \
    if (q == 16) { V128_FN32(V_16to32)(x, n); return; }
#endif
#include "ttsort_merge.inc"

/* ==================== int32x4 leaves, VPM-Sort, and driver ==================== */

V128_AINLINE V128_VEC32 V128_FN32(V_4_reg)(V128_VEC32 v) {
    V128_VEC32 lo = v, hi = V128_SWAP_HALVES32(v);
    V128_MM32(lo, hi);
    v = V128_ZIP1_64_32(lo, hi);
    lo = v; hi = V128_SWAP_PAIRS32(v);
    V128_MM32(lo, hi);
    return V128_TRN1_32(lo, hi);
}

V128_AINLINE V128_VEC32 V128_FN32(sort_4_reg)(V128_VEC32 v) {
    V128_VEC32 lo = v, hi = V128_SWAP_PAIRS32(v);
    V128_MM32(lo, hi);
    V128_VEC32 a = V128_TRN1_32(lo, hi);
    V128_VEC32 b = V128_TRN1_32(hi, lo);
    return V128_FN32(V_4_reg)(V128_ZIP1_64_32(a, V128_SWAP_HALVES32(b)));
}

V128_AINLINE void V128_FN32(r1)(V128_VEC32 *vk, V128_VEC32 *vm) {
#ifdef V128_R1_32
    V128_R1_32(vk, vm);
#else
    V128_VEC32 lo = *vk, hi = V128_SWAP_PAIRS32(*vm);
    V128_MM32(lo, hi);
    *vk = V128_TRN1_32(lo, V128_SWAP_PAIRS32(hi));
    *vm = V128_SWAP_PAIRS32(V128_TRN1_32(hi, V128_SWAP_PAIRS32(lo)));
#endif
}

V128_AINLINE void V128_FN32(r2)(V128_VEC32 *vk, V128_VEC32 *vm) {
    V128_VEC32 lo = *vk, hi = V128_REV4_32(*vm);
    V128_MM32(lo, hi);
    V128_VEC32 nk = V128_ZIP1_64_32(lo, V128_SWAP_HALVES32(hi));
    V128_VEC32 nm = V128_REV4_32(V128_ZIP1_64_32(hi, V128_SWAP_HALVES32(lo)));
    V128_VEC32 klo = nk, khi = V128_SWAP_PAIRS32(nk);
    V128_MM32(klo, khi);
    *vk = V128_TRN1_32(klo, khi);
    V128_VEC32 mlo = nm, mhi = V128_SWAP_PAIRS32(nm);
    V128_MM32(mlo, mhi);
    *vm = V128_TRN1_32(mlo, mhi);
}

#define V128_V_FINISH_PAIR(a, b, down) do { \
    V128_VEC32 v128_t0 = V128_ZIP1_64_32((a), (b)), v128_t1 = V128_ZIP2_64_32((a), (b)); \
    if (!(down)) { V128_MM32(v128_t0, v128_t1); } else { V128_MM32(v128_t1, v128_t0); } \
    V128_VEC32 v128_u0 = V128_TRN1_32(v128_t0, v128_t1), v128_u1 = V128_TRN2_32(v128_t0, v128_t1); \
    if (!(down)) { V128_MM32(v128_u0, v128_u1); } else { V128_MM32(v128_u1, v128_u0); } \
    (a) = V128_ZIP1_32(v128_u0, v128_u1); (b) = V128_ZIP2_32(v128_u0, v128_u1); \
} while (0)

#define V128_TRANSPOSE4(r0, r1, r2, r3) do { \
    V128_VEC32 v128_t0 = V128_TRN1_32((r0), (r1)), v128_t1 = V128_TRN2_32((r0), (r1)); \
    V128_VEC32 v128_t2 = V128_TRN1_32((r2), (r3)), v128_t3 = V128_TRN2_32((r2), (r3)); \
    (r0) = V128_ZIP1_64_32(v128_t0, v128_t2); \
    (r1) = V128_ZIP1_64_32(v128_t1, v128_t3); \
    (r2) = V128_ZIP2_64_32(v128_t0, v128_t2); \
    (r3) = V128_ZIP2_64_32(v128_t1, v128_t3); \
} while (0)

TTSORT_NOINLINE static void V128_FN32(sort_8)(int32_t *x, int down) {
    V128_VEC32 v0 = V128_LOAD32(x), v1 = V128_LOAD32(x + 4);
    V128_MM32(v0, v1);
    V128_FN32(r1)(&v0, &v1); V128_MM32(v0, v1);
    V128_FN32(r2)(&v0, &v1); V128_MM32(v0, v1);
    V128_VEC32 o0 = V128_ZIP1_32(v0, v1), o1 = V128_ZIP2_32(v0, v1);
    if (!down) { V128_STORE32(x, o0); V128_STORE32(x + 4, o1); }
    else       { V128_STORE32(x, V128_REV4_32(o1)); V128_STORE32(x + 4, V128_REV4_32(o0)); }
}

#if defined(V128_SPLIT_EO32) && !defined(V128_REGS_32)
#define V128_UNMIX32(a, b, o0, o1) do { \
    V128_VEC32 v128_u0 = V128_ZIP1_32((a), (b)), v128_u1 = V128_ZIP2_32((a), (b)); \
    (o0) = V128_ZIP1_64_32(v128_u0, v128_u1); \
    (o1) = V128_ZIP2_64_32(v128_u0, v128_u1); \
} while (0)

TTSORT_NOINLINE static void V128_FN32(sort_16)(int32_t *x, int down) {
    V128_VEC32 v0 = V128_LOAD32(x + 0), v1 = V128_LOAD32(x + 4);
    V128_VEC32 v2 = V128_LOAD32(x + 8), v3 = V128_LOAD32(x + 12);
    V128_MM32(v0, v1); V128_MM32(v2, v3); V128_MM32(v0, v2); V128_MM32(v1, v3); V128_MM32(v1, v2);
    v3 = V128_SWAP_PAIRS32(v3); V128_MM32(v0, v3);
    v1 = V128_SWAP_PAIRS32(v1); V128_MM32(v2, v1);
    V128_MM32(v0, v2); V128_MM32(v1, v3);
    V128_SPLIT_EO32(v0, v2); V128_MM32(v0, v2);
    V128_SPLIT_EO32(v1, v3); V128_MM32(v1, v3);
    v3 = V128_REV4_32(v3); V128_MM32(v0, v3);
    v2 = V128_REV4_32(v2); V128_MM32(v1, v2);
    V128_MM32(v0, v1); V128_MM32(v2, v3);
    { V128_VEC32 t = V128_ZIP1_64_32(v0, v1); v1 = V128_ZIP2_64_32(v0, v1); v0 = t; V128_MM32(v0, v1); }
    { V128_VEC32 t = V128_ZIP1_64_32(v2, v3); v3 = V128_ZIP2_64_32(v2, v3); v2 = t; V128_MM32(v2, v3); }
    V128_SPLIT_EO32(v0, v1); V128_MM32(v0, v1);
    V128_SPLIT_EO32(v2, v3); V128_MM32(v2, v3);
    V128_VEC32 o0, o1, o2, o3;
    V128_UNMIX32(v0, v1, o0, o1);
    V128_UNMIX32(v2, v3, o2, o3);
    if (!down) {
        V128_STORE32(x + 0, o0); V128_STORE32(x + 4, o1);
        V128_STORE32(x + 8, o2); V128_STORE32(x + 12, o3);
    } else {
        V128_STORE32(x + 0, V128_REV4_32(o3)); V128_STORE32(x + 4, V128_REV4_32(o2));
        V128_STORE32(x + 8, V128_REV4_32(o1)); V128_STORE32(x + 12, V128_REV4_32(o0));
    }
}

TTSORT_NOINLINE static void V128_FN32(sort_8to16)(int32_t *x, long long n) {
    V128_VEC32 v0 = V128_LOAD32(x + 0), v1 = V128_LOAD32(x + 4);
    V128_VEC32 v2 = V128_LOAD_TAIL32(x, 8, n), v3 = V128_LOAD_TAIL32(x, 12, n);
    V128_MM32(v0, v1); V128_MM32(v2, v3); V128_MM32(v0, v2); V128_MM32(v1, v3); V128_MM32(v1, v2);
    v3 = V128_SWAP_PAIRS32(v3); V128_MM32(v0, v3);
    v1 = V128_SWAP_PAIRS32(v1); V128_MM32(v2, v1);
    V128_MM32(v0, v2); V128_MM32(v1, v3);
    V128_SPLIT_EO32(v0, v2); V128_MM32(v0, v2);
    V128_SPLIT_EO32(v1, v3); V128_MM32(v1, v3);
    v3 = V128_REV4_32(v3); V128_MM32(v0, v3);
    v2 = V128_REV4_32(v2); V128_MM32(v1, v2);
    V128_MM32(v0, v1); V128_MM32(v2, v3);
    { V128_VEC32 t = V128_ZIP1_64_32(v0, v1); v1 = V128_ZIP2_64_32(v0, v1); v0 = t; V128_MM32(v0, v1); }
    { V128_VEC32 t = V128_ZIP1_64_32(v2, v3); v3 = V128_ZIP2_64_32(v2, v3); v2 = t; V128_MM32(v2, v3); }
    V128_SPLIT_EO32(v0, v1); V128_MM32(v0, v1);
    V128_SPLIT_EO32(v2, v3); V128_MM32(v2, v3);
    V128_VEC32 o0, o1, o2, o3;
    V128_UNMIX32(v0, v1, o0, o1);
    V128_UNMIX32(v2, v3, o2, o3);
    V128_STORE_TAIL32(x, 12, n, o3); V128_STORE_TAIL32(x, 8, n, o2);
    V128_STORE32(x + 4, o1); V128_STORE32(x + 0, o0);
}

TTSORT_NOINLINE static void V128_FN32(sort_32)(int32_t *x, int down) {
    V128_VEC32 v0 = V128_LOAD32(x + 0),  v1 = V128_LOAD32(x + 4);
    V128_VEC32 v2 = V128_LOAD32(x + 8),  v3 = V128_LOAD32(x + 12);
    V128_VEC32 v4 = V128_LOAD32(x + 16), v5 = V128_LOAD32(x + 20);
    V128_VEC32 v6 = V128_LOAD32(x + 24), v7 = V128_LOAD32(x + 28);
    V128_MM32(v0, v2); V128_MM32(v1, v3); V128_MM32(v4, v6); V128_MM32(v5, v7);
    V128_MM32(v0, v4); V128_MM32(v1, v5); V128_MM32(v2, v6); V128_MM32(v3, v7);
    V128_MM32(v0, v1); V128_MM32(v2, v3); V128_MM32(v4, v5); V128_MM32(v6, v7);
    V128_MM32(v2, v4); V128_MM32(v3, v5); V128_MM32(v1, v4); V128_MM32(v3, v6);
    V128_MM32(v1, v2); V128_MM32(v3, v4); V128_MM32(v5, v6);
    v7 = V128_SWAP_PAIRS32(v7); V128_MM32(v0, v7);
    v1 = V128_SWAP_PAIRS32(v1); V128_MM32(v6, v1);
    v5 = V128_SWAP_PAIRS32(v5); V128_MM32(v2, v5);
    v3 = V128_SWAP_PAIRS32(v3); V128_MM32(v4, v3);
    V128_MM32(v0, v4); V128_MM32(v1, v5); V128_MM32(v2, v6); V128_MM32(v3, v7);
    V128_MM32(v0, v2); V128_MM32(v1, v3); V128_MM32(v4, v6); V128_MM32(v5, v7);
    V128_SPLIT_EO32(v0, v2); V128_MM32(v0, v2);
    V128_SPLIT_EO32(v4, v6); V128_MM32(v4, v6);
    V128_SPLIT_EO32(v1, v3); V128_MM32(v1, v3);
    V128_SPLIT_EO32(v5, v7); V128_MM32(v5, v7);
    v7 = V128_REV4_32(v7); V128_MM32(v0, v7);
    v6 = V128_REV4_32(v6); V128_MM32(v1, v6);
    v2 = V128_REV4_32(v2); V128_MM32(v5, v2);
    v3 = V128_REV4_32(v3); V128_MM32(v4, v3);
    V128_MM32(v0, v1); V128_MM32(v2, v3); V128_MM32(v4, v5); V128_MM32(v6, v7);
    V128_MM32(v0, v4); V128_MM32(v1, v5); V128_MM32(v2, v6); V128_MM32(v3, v7);
    { V128_VEC32 t = V128_ZIP1_64_32(v0, v4); v4 = V128_ZIP2_64_32(v0, v4); v0 = t; V128_MM32(v0, v4); }
    { V128_VEC32 t = V128_ZIP1_64_32(v1, v5); v5 = V128_ZIP2_64_32(v1, v5); v1 = t; V128_MM32(v1, v5); }
    { V128_VEC32 t = V128_ZIP1_64_32(v2, v6); v6 = V128_ZIP2_64_32(v2, v6); v2 = t; V128_MM32(v2, v6); }
    { V128_VEC32 t = V128_ZIP1_64_32(v3, v7); v7 = V128_ZIP2_64_32(v3, v7); v3 = t; V128_MM32(v3, v7); }
    V128_SPLIT_EO32(v0, v4); V128_MM32(v0, v4);
    V128_SPLIT_EO32(v1, v5); V128_MM32(v1, v5);
    V128_SPLIT_EO32(v2, v6); V128_MM32(v2, v6);
    V128_SPLIT_EO32(v3, v7); V128_MM32(v3, v7);
    V128_VEC32 o0, o1, o2, o3, o4, o5, o6, o7;
    V128_UNMIX32(v0, v4, o0, o1);
    V128_UNMIX32(v1, v5, o2, o3);
    V128_UNMIX32(v2, v6, o4, o5);
    V128_UNMIX32(v3, v7, o6, o7);
    if (!down) {
        V128_STORE32(x + 0,  o0); V128_STORE32(x + 4,  o1);
        V128_STORE32(x + 8,  o2); V128_STORE32(x + 12, o3);
        V128_STORE32(x + 16, o4); V128_STORE32(x + 20, o5);
        V128_STORE32(x + 24, o6); V128_STORE32(x + 28, o7);
    } else {
        V128_STORE32(x + 0,  V128_REV4_32(o7)); V128_STORE32(x + 4,  V128_REV4_32(o6));
        V128_STORE32(x + 8,  V128_REV4_32(o5)); V128_STORE32(x + 12, V128_REV4_32(o4));
        V128_STORE32(x + 16, V128_REV4_32(o3)); V128_STORE32(x + 20, V128_REV4_32(o2));
        V128_STORE32(x + 24, V128_REV4_32(o1)); V128_STORE32(x + 28, V128_REV4_32(o0));
    }
}
#undef V128_UNMIX32
#else
TTSORT_NOINLINE static void V128_FN32(sort_16)(int32_t *x, int down) {
    V128_VEC32 v0 = V128_LOAD32(x + 0), v1 = V128_LOAD32(x + 4);
    V128_VEC32 v2 = V128_LOAD32(x + 8), v3 = V128_LOAD32(x + 12);
    if (down) {
        v0 = V128_NOT32(v0); v1 = V128_NOT32(v1);
        v2 = V128_NOT32(v2); v3 = V128_NOT32(v3);
    }
    V128_MM32(v0, v1); V128_MM32(v2, v3); V128_MM32(v0, v2); V128_MM32(v1, v3); V128_MM32(v1, v2);
    v2 = V128_SWAP_PAIRS32(v2); v3 = V128_SWAP_PAIRS32(v3);
    V128_MM32(v1, v2); V128_MM32(v0, v3);
    v0 = V128_SWAP_PAIRS32(v0); v3 = V128_SWAP_PAIRS32(v3);
    V128_MM32(v1, v0); V128_MM32(v2, v3);
    V128_VEC32 a0 = V128_TRN1_32(v1, v0), a1 = V128_TRN2_32(v1, v0);
    V128_VEC32 a2 = V128_TRN1_32(v2, v3), a3 = V128_TRN2_32(v2, v3);
    V128_MM32(a0, a1); V128_MM32(a2, a3);
    a3 = V128_REV4_32(a3); a1 = V128_REV4_32(a1);
    V128_MM32(a0, a3); V128_MM32(a2, a1);
    V128_MM32(a0, a2); V128_MM32(a3, a1);
    V128_VEC32 b0 = V128_TRN1_32(a0, a2), b1 = V128_TRN2_32(a0, a2);
    V128_VEC32 b2 = V128_TRN1_32(a3, a1), b3 = V128_TRN2_32(a3, a1);
    V128_MM32(b0, b1); V128_MM32(b2, b3);
    V128_VEC32 c0 = V128_ZIP1_64_32(b0, b1), c1 = V128_ZIP2_64_32(b0, b1);
    V128_VEC32 c2 = V128_ZIP1_64_32(b2, b3), c3 = V128_ZIP2_64_32(b2, b3);
    V128_MM32(c0, c1); V128_MM32(c2, c3);
    v0 = V128_TRN1_32(c0, c1); v1 = V128_TRN2_32(c0, c1);
    v2 = V128_TRN1_32(c2, c3); v3 = V128_TRN2_32(c2, c3);
    if (down) {
        v0 = V128_NOT32(v0); v1 = V128_NOT32(v1);
        v2 = V128_NOT32(v2); v3 = V128_NOT32(v3);
    }
    V128_STORE32(x + 0, v0); V128_STORE32(x + 4, v1);
    V128_STORE32(x + 8, v2); V128_STORE32(x + 12, v3);
}

TTSORT_NOINLINE static void V128_FN32(sort_8to16)(int32_t *x, long long n) {
    V128_VEC32 v0 = V128_LOAD32(x + 0), v1 = V128_LOAD32(x + 4);
    V128_VEC32 v2 = V128_LOAD_TAIL32(x, 8, n), v3 = V128_LOAD_TAIL32(x, 12, n);
    V128_MM32(v0, v1); V128_MM32(v2, v3); V128_MM32(v0, v2); V128_MM32(v1, v3); V128_MM32(v1, v2);
    v2 = V128_SWAP_PAIRS32(v2); v3 = V128_SWAP_PAIRS32(v3);
    V128_MM32(v1, v2); V128_MM32(v0, v3);
    v0 = V128_SWAP_PAIRS32(v0); v3 = V128_SWAP_PAIRS32(v3);
    V128_MM32(v1, v0); V128_MM32(v2, v3);
    V128_VEC32 a0 = V128_TRN1_32(v1, v0), a1 = V128_TRN2_32(v1, v0);
    V128_VEC32 a2 = V128_TRN1_32(v2, v3), a3 = V128_TRN2_32(v2, v3);
    V128_MM32(a0, a1); V128_MM32(a2, a3);
    a3 = V128_REV4_32(a3); a1 = V128_REV4_32(a1);
    V128_MM32(a0, a3); V128_MM32(a2, a1);
    V128_MM32(a0, a2); V128_MM32(a3, a1);
    V128_VEC32 b0 = V128_TRN1_32(a0, a2), b1 = V128_TRN2_32(a0, a2);
    V128_VEC32 b2 = V128_TRN1_32(a3, a1), b3 = V128_TRN2_32(a3, a1);
    V128_MM32(b0, b1); V128_MM32(b2, b3);
    V128_VEC32 c0 = V128_ZIP1_64_32(b0, b1), c1 = V128_ZIP2_64_32(b0, b1);
    V128_VEC32 c2 = V128_ZIP1_64_32(b2, b3), c3 = V128_ZIP2_64_32(b2, b3);
    V128_MM32(c0, c1); V128_MM32(c2, c3);
    v0 = V128_TRN1_32(c0, c1); v1 = V128_TRN2_32(c0, c1);
    v2 = V128_TRN1_32(c2, c3); v3 = V128_TRN2_32(c2, c3);
    V128_STORE_TAIL32(x, 12, n, v3); V128_STORE_TAIL32(x, 8, n, v2);
    V128_STORE32(x + 4, v1); V128_STORE32(x + 0, v0);
}
#endif

#ifdef V128_REGS_32
TTSORT_NOINLINE static void V128_FN32(sort_32)(int32_t *x, int down) {
    V128_VEC32 v0 = V128_LOAD32(x + 0),  v1 = V128_LOAD32(x + 4);
    V128_VEC32 v2 = V128_LOAD32(x + 8),  v3 = V128_LOAD32(x + 12);
    V128_VEC32 v4 = V128_LOAD32(x + 16), v5 = V128_LOAD32(x + 20);
    V128_VEC32 v6 = V128_LOAD32(x + 24), v7 = V128_LOAD32(x + 28);
    if (down) {
        v0 = V128_NOT32(v0); v1 = V128_NOT32(v1); v2 = V128_NOT32(v2); v3 = V128_NOT32(v3);
        v4 = V128_NOT32(v4); v5 = V128_NOT32(v5); v6 = V128_NOT32(v6); v7 = V128_NOT32(v7);
    }
    V128_MM32(v0, v2); V128_MM32(v1, v3); V128_MM32(v4, v6); V128_MM32(v5, v7);
    V128_MM32(v0, v4); V128_MM32(v1, v5); V128_MM32(v2, v6); V128_MM32(v3, v7);
    V128_MM32(v0, v1); V128_MM32(v2, v3); V128_MM32(v4, v5); V128_MM32(v6, v7);
    V128_MM32(v2, v4); V128_MM32(v3, v5); V128_MM32(v1, v4); V128_MM32(v3, v6);
    V128_MM32(v1, v2); V128_MM32(v3, v4); V128_MM32(v5, v6);
    V128_TRANSPOSE4(v0, v1, v2, v3);
    V128_TRANSPOSE4(v4, v5, v6, v7);
    V128_MM32(v0, v1); V128_MM32(v2, v3); V128_MM32(v0, v2); V128_MM32(v1, v3);
    V128_MM32(v1, v2); V128_MM32(v4, v5); V128_MM32(v6, v7); V128_MM32(v4, v6);
    V128_MM32(v5, v7); V128_MM32(v5, v6); V128_MM32(v2, v4); V128_MM32(v3, v5);
    V128_MM32(v1, v2); V128_MM32(v3, v4); V128_MM32(v5, v6);
    V128_VEC32 eh0 = V128_ZIP1_64_32(v0, v1), oh0 = V128_ZIP2_64_32(v0, v1);
    V128_VEC32 eh1 = V128_ZIP1_64_32(v2, v3), oh1 = V128_ZIP2_64_32(v2, v3);
    V128_VEC32 eh2 = V128_ZIP1_64_32(v4, v5), oh2 = V128_ZIP2_64_32(v4, v5);
    V128_VEC32 eh3 = V128_ZIP1_64_32(v6, v7), oh3 = V128_ZIP2_64_32(v6, v7);
    V128_MM32(oh0, eh1); V128_MM32(oh1, eh2); V128_MM32(oh2, eh3);
    V128_VEC32 es0 = V128_EXT32(eh0, eh1, 2); V128_MM32(oh0, es0);
    V128_VEC32 es1 = V128_EXT32(eh1, eh2, 2); V128_MM32(oh1, es1);
    V128_VEC32 es2 = V128_EXT32(eh2, eh3, 2); V128_MM32(oh2, es2);
    V128_VEC32 es3 = V128_ZIP2_64_32(eh3, oh3); V128_MM32(oh3, es3);
    V128_VEC32 ev0 = V128_TRN1_32(oh0, es0), od0 = V128_TRN2_32(oh0, es0);
    V128_VEC32 ev1 = V128_TRN1_32(oh1, es1), od1 = V128_TRN2_32(oh1, es1);
    V128_VEC32 ev2 = V128_TRN1_32(oh2, es2), od2 = V128_TRN2_32(oh2, es2);
    V128_VEC32 ev3 = V128_TRN1_32(oh3, es3), od3 = V128_TRN2_32(oh3, es3);
    od3 = V128_SET_LANE32(V128_GET_LANE32(eh0, 1), od3, 3);
    V128_VEC32 e3_0 = V128_EXT32(ev0, ev1, 2); V128_MM32(od0, e3_0);
    V128_VEC32 e3_1 = V128_EXT32(ev1, ev2, 2); V128_MM32(od1, e3_1);
    V128_VEC32 e3_2 = V128_EXT32(ev2, ev3, 2); V128_MM32(od2, e3_2);
    V128_VEC32 e3_3 = V128_SET_LANE32(V128_GET_LANE32(ev3, 2), od3, 0);
    e3_3 = V128_SET_LANE32(V128_GET_LANE32(ev0, 1), e3_3, 3);
    V128_MM32(od3, e3_3);
    V128_VEC32 e1_0 = V128_EXT32(e3_3, e3_0, 3); V128_MM32(od0, e1_0);
    V128_VEC32 e1_1 = V128_EXT32(e3_0, e3_1, 3); V128_MM32(od1, e1_1);
    V128_VEC32 e1_2 = V128_EXT32(e3_1, e3_2, 3); V128_MM32(od2, e1_2);
    V128_VEC32 e1_3 = V128_EXT32(e3_2, e3_3, 3);
    e1_3 = V128_SET_LANE32(V128_GET_LANE32(od3, 2), e1_3, 2);
    e1_3 = V128_SET_LANE32(V128_GET_LANE32(ev0, 0), e1_3, 3);
    V128_MM32(od3, e1_3);
    if (!down) {
        x[0] = V128_GET_LANE32(eh0, 0);
        x[1] = V128_GET_LANE32(od3, 3);
        x[2] = V128_GET_LANE32(e1_3, 3);
        V128_STORE32(x + 3,  V128_ZIP1_32(od0, e1_0)); V128_STORE32(x + 7,  V128_ZIP2_32(od0, e1_0));
        V128_STORE32(x + 11, V128_ZIP1_32(od1, e1_1)); V128_STORE32(x + 15, V128_ZIP2_32(od1, e1_1));
        V128_STORE32(x + 19, V128_ZIP1_32(od2, e1_2)); V128_STORE32(x + 23, V128_ZIP2_32(od2, e1_2));
        V128_STORE32(x + 27, V128_ZIP1_32(od3, e1_3)); x[31] = V128_GET_LANE32(od3, 2);
    } else {
        x[0] = (int32_t)~(uint32_t)V128_GET_LANE32(eh0, 0);
        x[1] = (int32_t)~(uint32_t)V128_GET_LANE32(od3, 3);
        x[2] = (int32_t)~(uint32_t)V128_GET_LANE32(e1_3, 3);
        V128_STORE32(x + 3,  V128_NOT32(V128_ZIP1_32(od0, e1_0))); V128_STORE32(x + 7,  V128_NOT32(V128_ZIP2_32(od0, e1_0)));
        V128_STORE32(x + 11, V128_NOT32(V128_ZIP1_32(od1, e1_1))); V128_STORE32(x + 15, V128_NOT32(V128_ZIP2_32(od1, e1_1)));
        V128_STORE32(x + 19, V128_NOT32(V128_ZIP1_32(od2, e1_2))); V128_STORE32(x + 23, V128_NOT32(V128_ZIP2_32(od2, e1_2)));
        V128_STORE32(x + 27, V128_NOT32(V128_ZIP1_32(od3, e1_3))); x[31] = (int32_t)~(uint32_t)V128_GET_LANE32(od3, 2);
    }
}

TTSORT_NOINLINE static void V128_FN32(sort_16to32)(int32_t *x, long long n) {
    V128_VEC32 v0 = V128_LOAD32(x + 0),  v1 = V128_LOAD32(x + 4);
    V128_VEC32 v2 = V128_LOAD32(x + 8),  v3 = V128_LOAD32(x + 12);
    V128_VEC32 v4 = V128_LOAD_TAIL32(x, 16, n), v5 = V128_LOAD_TAIL32(x, 20, n);
    V128_VEC32 v6 = V128_LOAD_TAIL32(x, 24, n), v7 = V128_LOAD_TAIL32(x, 28, n);
    V128_MM32(v0, v2); V128_MM32(v1, v3); V128_MM32(v4, v6); V128_MM32(v5, v7);
    V128_MM32(v0, v4); V128_MM32(v1, v5); V128_MM32(v2, v6); V128_MM32(v3, v7);
    V128_MM32(v0, v1); V128_MM32(v2, v3); V128_MM32(v4, v5); V128_MM32(v6, v7);
    V128_MM32(v2, v4); V128_MM32(v3, v5); V128_MM32(v1, v4); V128_MM32(v3, v6);
    V128_MM32(v1, v2); V128_MM32(v3, v4); V128_MM32(v5, v6);
    V128_TRANSPOSE4(v0, v1, v2, v3);
    V128_TRANSPOSE4(v4, v5, v6, v7);
    V128_MM32(v0, v1); V128_MM32(v2, v3); V128_MM32(v0, v2); V128_MM32(v1, v3);
    V128_MM32(v1, v2); V128_MM32(v4, v5); V128_MM32(v6, v7); V128_MM32(v4, v6);
    V128_MM32(v5, v7); V128_MM32(v5, v6); V128_MM32(v2, v4); V128_MM32(v3, v5);
    V128_MM32(v1, v2); V128_MM32(v3, v4); V128_MM32(v5, v6);
    V128_VEC32 eh0 = V128_ZIP1_64_32(v0, v1), oh0 = V128_ZIP2_64_32(v0, v1);
    V128_VEC32 eh1 = V128_ZIP1_64_32(v2, v3), oh1 = V128_ZIP2_64_32(v2, v3);
    V128_VEC32 eh2 = V128_ZIP1_64_32(v4, v5), oh2 = V128_ZIP2_64_32(v4, v5);
    V128_VEC32 eh3 = V128_ZIP1_64_32(v6, v7), oh3 = V128_ZIP2_64_32(v6, v7);
    V128_MM32(oh0, eh1); V128_MM32(oh1, eh2); V128_MM32(oh2, eh3);
    V128_VEC32 es0 = V128_EXT32(eh0, eh1, 2); V128_MM32(oh0, es0);
    V128_VEC32 es1 = V128_EXT32(eh1, eh2, 2); V128_MM32(oh1, es1);
    V128_VEC32 es2 = V128_EXT32(eh2, eh3, 2); V128_MM32(oh2, es2);
    V128_VEC32 es3 = V128_ZIP2_64_32(eh3, oh3); V128_MM32(oh3, es3);
    V128_VEC32 ev0 = V128_TRN1_32(oh0, es0), od0 = V128_TRN2_32(oh0, es0);
    V128_VEC32 ev1 = V128_TRN1_32(oh1, es1), od1 = V128_TRN2_32(oh1, es1);
    V128_VEC32 ev2 = V128_TRN1_32(oh2, es2), od2 = V128_TRN2_32(oh2, es2);
    V128_VEC32 ev3 = V128_TRN1_32(oh3, es3), od3 = V128_TRN2_32(oh3, es3);
    od3 = V128_SET_LANE32(V128_GET_LANE32(eh0, 1), od3, 3);
    V128_VEC32 e3_0 = V128_EXT32(ev0, ev1, 2); V128_MM32(od0, e3_0);
    V128_VEC32 e3_1 = V128_EXT32(ev1, ev2, 2); V128_MM32(od1, e3_1);
    V128_VEC32 e3_2 = V128_EXT32(ev2, ev3, 2); V128_MM32(od2, e3_2);
    V128_VEC32 e3_3 = V128_SET_LANE32(V128_GET_LANE32(ev3, 2), od3, 0);
    e3_3 = V128_SET_LANE32(V128_GET_LANE32(ev0, 1), e3_3, 3);
    V128_MM32(od3, e3_3);
    V128_VEC32 e1_0 = V128_EXT32(e3_3, e3_0, 3); V128_MM32(od0, e1_0);
    V128_VEC32 e1_1 = V128_EXT32(e3_0, e3_1, 3); V128_MM32(od1, e1_1);
    V128_VEC32 e1_2 = V128_EXT32(e3_1, e3_2, 3); V128_MM32(od2, e1_2);
    V128_VEC32 e1_3 = V128_EXT32(e3_2, e3_3, 3);
    e1_3 = V128_SET_LANE32(V128_GET_LANE32(od3, 2), e1_3, 2);
    e1_3 = V128_SET_LANE32(V128_GET_LANE32(ev0, 0), e1_3, 3);
    V128_MM32(od3, e1_3);
    V128_VEC32 s0 = V128_ZIP1_32(od0, e1_0), s1 = V128_ZIP2_32(od0, e1_0);
    V128_VEC32 s2 = V128_ZIP1_32(od1, e1_1), s3 = V128_ZIP2_32(od1, e1_1);
    V128_VEC32 s4 = V128_ZIP1_32(od2, e1_2), s5 = V128_ZIP2_32(od2, e1_2);
    V128_VEC32 s6 = V128_ZIP1_32(od3, e1_3);
    V128_VEC32 o0 = V128_SET_LANE32(V128_GET_LANE32(od3, 3), eh0, 1);
    o0 = V128_SET_LANE32(V128_GET_LANE32(e1_3, 3), o0, 2);
    o0 = V128_SET_LANE32(V128_GET_LANE32(s0, 0), o0, 3);
    V128_VEC32 o1 = V128_EXT32(s0, s1, 1);
    V128_VEC32 o2 = V128_EXT32(s1, s2, 1);
    V128_VEC32 o3 = V128_EXT32(s2, s3, 1);
    V128_VEC32 o4 = V128_EXT32(s3, s4, 1);
    V128_VEC32 o5 = V128_EXT32(s4, s5, 1);
    V128_VEC32 o6 = V128_EXT32(s5, s6, 1);
    V128_VEC32 o7 = V128_EXT32(s6, V128_EXT32(od3, od3, 2), 1);
    V128_STORE_TAIL32(x, 28, n, o7);
    V128_STORE_TAIL32(x, 24, n, o6);
    V128_STORE_TAIL32(x, 20, n, o5);
    V128_STORE_TAIL32(x, 16, n, o4);
    V128_STORE32(x + 12, o3);
    V128_STORE32(x + 8,  o2);
    V128_STORE32(x + 4,  o1);
    V128_STORE32(x + 0,  o0);
}

TTSORT_NOINLINE static void V128_FN32(sort_64)(int32_t *x, int down) {
    V128_VEC32 v0  = V128_LOAD32(x + 0),  v1  = V128_LOAD32(x + 4);
    V128_VEC32 v2  = V128_LOAD32(x + 8),  v3  = V128_LOAD32(x + 12);
    V128_VEC32 v4  = V128_LOAD32(x + 16), v5  = V128_LOAD32(x + 20);
    V128_VEC32 v6  = V128_LOAD32(x + 24), v7  = V128_LOAD32(x + 28);
    V128_VEC32 v8  = V128_LOAD32(x + 32), v9  = V128_LOAD32(x + 36);
    V128_VEC32 v10 = V128_LOAD32(x + 40), v11 = V128_LOAD32(x + 44);
    V128_VEC32 v12 = V128_LOAD32(x + 48), v13 = V128_LOAD32(x + 52);
    V128_VEC32 v14 = V128_LOAD32(x + 56), v15 = V128_LOAD32(x + 60);
    if (down) {
        v0  = V128_NOT32(v0);  v1  = V128_NOT32(v1);  v2  = V128_NOT32(v2);  v3  = V128_NOT32(v3);
        v4  = V128_NOT32(v4);  v5  = V128_NOT32(v5);  v6  = V128_NOT32(v6);  v7  = V128_NOT32(v7);
        v8  = V128_NOT32(v8);  v9  = V128_NOT32(v9);  v10 = V128_NOT32(v10); v11 = V128_NOT32(v11);
        v12 = V128_NOT32(v12); v13 = V128_NOT32(v13); v14 = V128_NOT32(v14); v15 = V128_NOT32(v15);
    }
    V128_MM32(v0, v13); V128_MM32(v1, v12); V128_MM32(v2, v15); V128_MM32(v3, v14);
    V128_MM32(v4, v8);  V128_MM32(v5, v6);  V128_MM32(v7, v11); V128_MM32(v9, v10);
    V128_MM32(v0, v5);  V128_MM32(v1, v7);  V128_MM32(v2, v9);  V128_MM32(v3, v4);
    V128_MM32(v6, v13); V128_MM32(v8, v14); V128_MM32(v10, v15); V128_MM32(v11, v12);
    V128_MM32(v0, v1);  V128_MM32(v2, v3);  V128_MM32(v4, v5);  V128_MM32(v6, v8);
    V128_MM32(v7, v9);  V128_MM32(v10, v11); V128_MM32(v12, v13); V128_MM32(v14, v15);
    V128_MM32(v0, v2);  V128_MM32(v1, v3);  V128_MM32(v4, v10); V128_MM32(v5, v11);
    V128_MM32(v6, v7);  V128_MM32(v8, v9);  V128_MM32(v12, v14); V128_MM32(v13, v15);
    V128_MM32(v1, v2);  V128_MM32(v3, v12); V128_MM32(v4, v6);  V128_MM32(v5, v7);
    V128_MM32(v8, v10); V128_MM32(v9, v11); V128_MM32(v13, v14); V128_MM32(v1, v4);
    V128_MM32(v2, v6);  V128_MM32(v5, v8);  V128_MM32(v7, v10); V128_MM32(v9, v13);
    V128_MM32(v11, v14); V128_MM32(v2, v4); V128_MM32(v3, v6);  V128_MM32(v9, v12);
    V128_MM32(v11, v13); V128_MM32(v3, v5); V128_MM32(v6, v8);  V128_MM32(v7, v9);
    V128_MM32(v10, v12); V128_MM32(v3, v4); V128_MM32(v5, v6);  V128_MM32(v7, v8);
    V128_MM32(v9, v10); V128_MM32(v11, v12); V128_MM32(v6, v7); V128_MM32(v8, v9);
    V128_TRANSPOSE4(v0, v1, v2, v3);
    V128_TRANSPOSE4(v4, v5, v6, v7);
    V128_TRANSPOSE4(v8, v9, v10, v11);
    V128_TRANSPOSE4(v12, v13, v14, v15);
    V128_MM32(v0, v1);  V128_MM32(v2, v3);  V128_MM32(v0, v2);  V128_MM32(v1, v3);
    V128_MM32(v4, v5);  V128_MM32(v6, v7);  V128_MM32(v4, v6);  V128_MM32(v5, v7);
    V128_MM32(v8, v9);  V128_MM32(v10, v11); V128_MM32(v8, v10); V128_MM32(v9, v11);
    V128_MM32(v12, v13); V128_MM32(v14, v15); V128_MM32(v12, v14); V128_MM32(v13, v15);
    V128_MM32(v9, v10); V128_MM32(v1, v2);  V128_MM32(v13, v14); V128_MM32(v3, v12);
    V128_MM32(v11, v14); V128_MM32(v7, v13); V128_MM32(v1, v4); V128_MM32(v2, v8);
    V128_MM32(v5, v6);  V128_MM32(v6, v9);  V128_MM32(v2, v4);  V128_MM32(v3, v8);
    V128_MM32(v5, v12); V128_MM32(v7, v12); V128_MM32(v6, v8);  V128_MM32(v8, v10);
    V128_MM32(v3, v5);  V128_MM32(v7, v9);  V128_MM32(v11, v13); V128_MM32(v10, v12);
    V128_MM32(v3, v4);  V128_MM32(v5, v6);  V128_MM32(v9, v10); V128_MM32(v11, v12);
    V128_MM32(v7, v8);
    V128_VEC32 eh0 = V128_ZIP1_64_32(v0, v1),   oh0 = V128_ZIP2_64_32(v0, v1);
    V128_VEC32 eh1 = V128_ZIP1_64_32(v2, v3),   oh1 = V128_ZIP2_64_32(v2, v3);
    V128_VEC32 eh2 = V128_ZIP1_64_32(v4, v5),   oh2 = V128_ZIP2_64_32(v4, v5);
    V128_VEC32 eh3 = V128_ZIP1_64_32(v6, v7),   oh3 = V128_ZIP2_64_32(v6, v7);
    V128_VEC32 eh4 = V128_ZIP1_64_32(v8, v9),   oh4 = V128_ZIP2_64_32(v8, v9);
    V128_VEC32 eh5 = V128_ZIP1_64_32(v10, v11), oh5 = V128_ZIP2_64_32(v10, v11);
    V128_VEC32 eh6 = V128_ZIP1_64_32(v12, v13), oh6 = V128_ZIP2_64_32(v12, v13);
    V128_VEC32 eh7 = V128_ZIP1_64_32(v14, v15), oh7 = V128_ZIP2_64_32(v14, v15);
    V128_MM32(oh0, eh1); V128_MM32(oh1, eh2); V128_MM32(oh2, eh3); V128_MM32(oh3, eh4);
    V128_MM32(oh4, eh5); V128_MM32(oh5, eh6); V128_MM32(oh6, eh7);
    V128_VEC32 es0 = V128_EXT32(eh0, eh1, 2); V128_MM32(oh0, es0);
    V128_VEC32 es1 = V128_EXT32(eh1, eh2, 2); V128_MM32(oh1, es1);
    V128_VEC32 es2 = V128_EXT32(eh2, eh3, 2); V128_MM32(oh2, es2);
    V128_VEC32 es3 = V128_EXT32(eh3, eh4, 2); V128_MM32(oh3, es3);
    V128_VEC32 es4 = V128_EXT32(eh4, eh5, 2); V128_MM32(oh4, es4);
    V128_VEC32 es5 = V128_EXT32(eh5, eh6, 2); V128_MM32(oh5, es5);
    V128_VEC32 es6 = V128_EXT32(eh6, eh7, 2); V128_MM32(oh6, es6);
    V128_VEC32 es7 = V128_ZIP2_64_32(eh7, oh7); V128_MM32(oh7, es7);
    V128_VEC32 ev0 = V128_TRN1_32(oh0, es0), od0 = V128_TRN2_32(oh0, es0);
    V128_VEC32 ev1 = V128_TRN1_32(oh1, es1), od1 = V128_TRN2_32(oh1, es1);
    V128_VEC32 ev2 = V128_TRN1_32(oh2, es2), od2 = V128_TRN2_32(oh2, es2);
    V128_VEC32 ev3 = V128_TRN1_32(oh3, es3), od3 = V128_TRN2_32(oh3, es3);
    V128_VEC32 ev4 = V128_TRN1_32(oh4, es4), od4 = V128_TRN2_32(oh4, es4);
    V128_VEC32 ev5 = V128_TRN1_32(oh5, es5), od5 = V128_TRN2_32(oh5, es5);
    V128_VEC32 ev6 = V128_TRN1_32(oh6, es6), od6 = V128_TRN2_32(oh6, es6);
    V128_VEC32 ev7 = V128_TRN1_32(oh7, es7), od7 = V128_TRN2_32(oh7, es7);
    od7 = V128_SET_LANE32(V128_GET_LANE32(eh0, 1), od7, 3);
    V128_VEC32 e3_0 = V128_EXT32(ev0, ev1, 2); V128_MM32(od0, e3_0);
    V128_VEC32 e3_1 = V128_EXT32(ev1, ev2, 2); V128_MM32(od1, e3_1);
    V128_VEC32 e3_2 = V128_EXT32(ev2, ev3, 2); V128_MM32(od2, e3_2);
    V128_VEC32 e3_3 = V128_EXT32(ev3, ev4, 2); V128_MM32(od3, e3_3);
    V128_VEC32 e3_4 = V128_EXT32(ev4, ev5, 2); V128_MM32(od4, e3_4);
    V128_VEC32 e3_5 = V128_EXT32(ev5, ev6, 2); V128_MM32(od5, e3_5);
    V128_VEC32 e3_6 = V128_EXT32(ev6, ev7, 2); V128_MM32(od6, e3_6);
    V128_VEC32 e3_7 = V128_SET_LANE32(V128_GET_LANE32(ev7, 2), od7, 0);
    e3_7 = V128_SET_LANE32(V128_GET_LANE32(ev0, 1), e3_7, 3);
    V128_MM32(od7, e3_7);
    V128_VEC32 e1_0 = V128_EXT32(e3_7, e3_0, 3); V128_MM32(od0, e1_0);
    V128_VEC32 e1_1 = V128_EXT32(e3_0, e3_1, 3); V128_MM32(od1, e1_1);
    V128_VEC32 e1_2 = V128_EXT32(e3_1, e3_2, 3); V128_MM32(od2, e1_2);
    V128_VEC32 e1_3 = V128_EXT32(e3_2, e3_3, 3); V128_MM32(od3, e1_3);
    V128_VEC32 e1_4 = V128_EXT32(e3_3, e3_4, 3); V128_MM32(od4, e1_4);
    V128_VEC32 e1_5 = V128_EXT32(e3_4, e3_5, 3); V128_MM32(od5, e1_5);
    V128_VEC32 e1_6 = V128_EXT32(e3_5, e3_6, 3); V128_MM32(od6, e1_6);
    V128_VEC32 e1_7 = V128_EXT32(e3_6, e3_7, 3);
    e1_7 = V128_SET_LANE32(V128_GET_LANE32(od7, 2), e1_7, 2);
    e1_7 = V128_SET_LANE32(V128_GET_LANE32(ev0, 0), e1_7, 3);
    V128_MM32(od7, e1_7);
    if (!down) {
        x[0] = V128_GET_LANE32(eh0, 0);
        x[1] = V128_GET_LANE32(od7, 3);
        x[2] = V128_GET_LANE32(e1_7, 3);
        V128_STORE32(x + 3,  V128_ZIP1_32(od0, e1_0)); V128_STORE32(x + 7,  V128_ZIP2_32(od0, e1_0));
        V128_STORE32(x + 11, V128_ZIP1_32(od1, e1_1)); V128_STORE32(x + 15, V128_ZIP2_32(od1, e1_1));
        V128_STORE32(x + 19, V128_ZIP1_32(od2, e1_2)); V128_STORE32(x + 23, V128_ZIP2_32(od2, e1_2));
        V128_STORE32(x + 27, V128_ZIP1_32(od3, e1_3)); V128_STORE32(x + 31, V128_ZIP2_32(od3, e1_3));
        V128_STORE32(x + 35, V128_ZIP1_32(od4, e1_4)); V128_STORE32(x + 39, V128_ZIP2_32(od4, e1_4));
        V128_STORE32(x + 43, V128_ZIP1_32(od5, e1_5)); V128_STORE32(x + 47, V128_ZIP2_32(od5, e1_5));
        V128_STORE32(x + 51, V128_ZIP1_32(od6, e1_6)); V128_STORE32(x + 55, V128_ZIP2_32(od6, e1_6));
        V128_STORE32(x + 59, V128_ZIP1_32(od7, e1_7)); x[63] = V128_GET_LANE32(od7, 2);
    } else {
        x[0] = (int32_t)~(uint32_t)V128_GET_LANE32(eh0, 0);
        x[1] = (int32_t)~(uint32_t)V128_GET_LANE32(od7, 3);
        x[2] = (int32_t)~(uint32_t)V128_GET_LANE32(e1_7, 3);
        V128_STORE32(x + 3,  V128_NOT32(V128_ZIP1_32(od0, e1_0))); V128_STORE32(x + 7,  V128_NOT32(V128_ZIP2_32(od0, e1_0)));
        V128_STORE32(x + 11, V128_NOT32(V128_ZIP1_32(od1, e1_1))); V128_STORE32(x + 15, V128_NOT32(V128_ZIP2_32(od1, e1_1)));
        V128_STORE32(x + 19, V128_NOT32(V128_ZIP1_32(od2, e1_2))); V128_STORE32(x + 23, V128_NOT32(V128_ZIP2_32(od2, e1_2)));
        V128_STORE32(x + 27, V128_NOT32(V128_ZIP1_32(od3, e1_3))); V128_STORE32(x + 31, V128_NOT32(V128_ZIP2_32(od3, e1_3)));
        V128_STORE32(x + 35, V128_NOT32(V128_ZIP1_32(od4, e1_4))); V128_STORE32(x + 39, V128_NOT32(V128_ZIP2_32(od4, e1_4)));
        V128_STORE32(x + 43, V128_NOT32(V128_ZIP1_32(od5, e1_5))); V128_STORE32(x + 47, V128_NOT32(V128_ZIP2_32(od5, e1_5)));
        V128_STORE32(x + 51, V128_NOT32(V128_ZIP1_32(od6, e1_6))); V128_STORE32(x + 55, V128_NOT32(V128_ZIP2_32(od6, e1_6)));
        V128_STORE32(x + 59, V128_NOT32(V128_ZIP1_32(od7, e1_7))); x[63] = (int32_t)~(uint32_t)V128_GET_LANE32(od7, 2);
    }
}

TTSORT_NOINLINE static void V128_FN32(sort_32to64)(int32_t *x, long long n) {
    V128_VEC32 v0  = V128_LOAD32(x + 0),  v1  = V128_LOAD32(x + 4);
    V128_VEC32 v2  = V128_LOAD32(x + 8),  v3  = V128_LOAD32(x + 12);
    V128_VEC32 v4  = V128_LOAD32(x + 16), v5  = V128_LOAD32(x + 20);
    V128_VEC32 v6  = V128_LOAD32(x + 24), v7  = V128_LOAD32(x + 28);
    V128_VEC32 v8  = V128_LOAD_TAIL32(x, 32, n), v9  = V128_LOAD_TAIL32(x, 36, n);
    V128_VEC32 v10 = V128_LOAD_TAIL32(x, 40, n), v11 = V128_LOAD_TAIL32(x, 44, n);
    V128_VEC32 v12 = V128_LOAD_TAIL32(x, 48, n), v13 = V128_LOAD_TAIL32(x, 52, n);
    V128_VEC32 v14 = V128_LOAD_TAIL32(x, 56, n), v15 = V128_LOAD_TAIL32(x, 60, n);
    V128_MM32(v0, v13); V128_MM32(v1, v12); V128_MM32(v2, v15); V128_MM32(v3, v14);
    V128_MM32(v4, v8);  V128_MM32(v5, v6);  V128_MM32(v7, v11); V128_MM32(v9, v10);
    V128_MM32(v0, v5);  V128_MM32(v1, v7);  V128_MM32(v2, v9);  V128_MM32(v3, v4);
    V128_MM32(v6, v13); V128_MM32(v8, v14); V128_MM32(v10, v15); V128_MM32(v11, v12);
    V128_MM32(v0, v1);  V128_MM32(v2, v3);  V128_MM32(v4, v5);  V128_MM32(v6, v8);
    V128_MM32(v7, v9);  V128_MM32(v10, v11); V128_MM32(v12, v13); V128_MM32(v14, v15);
    V128_MM32(v0, v2);  V128_MM32(v1, v3);  V128_MM32(v4, v10); V128_MM32(v5, v11);
    V128_MM32(v6, v7);  V128_MM32(v8, v9);  V128_MM32(v12, v14); V128_MM32(v13, v15);
    V128_MM32(v1, v2);  V128_MM32(v3, v12); V128_MM32(v4, v6);  V128_MM32(v5, v7);
    V128_MM32(v8, v10); V128_MM32(v9, v11); V128_MM32(v13, v14); V128_MM32(v1, v4);
    V128_MM32(v2, v6);  V128_MM32(v5, v8);  V128_MM32(v7, v10); V128_MM32(v9, v13);
    V128_MM32(v11, v14); V128_MM32(v2, v4); V128_MM32(v3, v6);  V128_MM32(v9, v12);
    V128_MM32(v11, v13); V128_MM32(v3, v5); V128_MM32(v6, v8);  V128_MM32(v7, v9);
    V128_MM32(v10, v12); V128_MM32(v3, v4); V128_MM32(v5, v6);  V128_MM32(v7, v8);
    V128_MM32(v9, v10); V128_MM32(v11, v12); V128_MM32(v6, v7); V128_MM32(v8, v9);
    V128_TRANSPOSE4(v0, v1, v2, v3);
    V128_TRANSPOSE4(v4, v5, v6, v7);
    V128_TRANSPOSE4(v8, v9, v10, v11);
    V128_TRANSPOSE4(v12, v13, v14, v15);
    V128_MM32(v0, v1);  V128_MM32(v2, v3);  V128_MM32(v0, v2);  V128_MM32(v1, v3);
    V128_MM32(v4, v5);  V128_MM32(v6, v7);  V128_MM32(v4, v6);  V128_MM32(v5, v7);
    V128_MM32(v8, v9);  V128_MM32(v10, v11); V128_MM32(v8, v10); V128_MM32(v9, v11);
    V128_MM32(v12, v13); V128_MM32(v14, v15); V128_MM32(v12, v14); V128_MM32(v13, v15);
    V128_MM32(v9, v10); V128_MM32(v1, v2);  V128_MM32(v13, v14); V128_MM32(v3, v12);
    V128_MM32(v11, v14); V128_MM32(v7, v13); V128_MM32(v1, v4); V128_MM32(v2, v8);
    V128_MM32(v5, v6);  V128_MM32(v6, v9);  V128_MM32(v2, v4);  V128_MM32(v3, v8);
    V128_MM32(v5, v12); V128_MM32(v7, v12); V128_MM32(v6, v8);  V128_MM32(v8, v10);
    V128_MM32(v3, v5);  V128_MM32(v7, v9);  V128_MM32(v11, v13); V128_MM32(v10, v12);
    V128_MM32(v3, v4);  V128_MM32(v5, v6);  V128_MM32(v9, v10); V128_MM32(v11, v12);
    V128_MM32(v7, v8);
    V128_VEC32 eh0 = V128_ZIP1_64_32(v0, v1),   oh0 = V128_ZIP2_64_32(v0, v1);
    V128_VEC32 eh1 = V128_ZIP1_64_32(v2, v3),   oh1 = V128_ZIP2_64_32(v2, v3);
    V128_VEC32 eh2 = V128_ZIP1_64_32(v4, v5),   oh2 = V128_ZIP2_64_32(v4, v5);
    V128_VEC32 eh3 = V128_ZIP1_64_32(v6, v7),   oh3 = V128_ZIP2_64_32(v6, v7);
    V128_VEC32 eh4 = V128_ZIP1_64_32(v8, v9),   oh4 = V128_ZIP2_64_32(v8, v9);
    V128_VEC32 eh5 = V128_ZIP1_64_32(v10, v11), oh5 = V128_ZIP2_64_32(v10, v11);
    V128_VEC32 eh6 = V128_ZIP1_64_32(v12, v13), oh6 = V128_ZIP2_64_32(v12, v13);
    V128_VEC32 eh7 = V128_ZIP1_64_32(v14, v15), oh7 = V128_ZIP2_64_32(v14, v15);
    V128_MM32(oh0, eh1); V128_MM32(oh1, eh2); V128_MM32(oh2, eh3); V128_MM32(oh3, eh4);
    V128_MM32(oh4, eh5); V128_MM32(oh5, eh6); V128_MM32(oh6, eh7);
    V128_VEC32 es0 = V128_EXT32(eh0, eh1, 2); V128_MM32(oh0, es0);
    V128_VEC32 es1 = V128_EXT32(eh1, eh2, 2); V128_MM32(oh1, es1);
    V128_VEC32 es2 = V128_EXT32(eh2, eh3, 2); V128_MM32(oh2, es2);
    V128_VEC32 es3 = V128_EXT32(eh3, eh4, 2); V128_MM32(oh3, es3);
    V128_VEC32 es4 = V128_EXT32(eh4, eh5, 2); V128_MM32(oh4, es4);
    V128_VEC32 es5 = V128_EXT32(eh5, eh6, 2); V128_MM32(oh5, es5);
    V128_VEC32 es6 = V128_EXT32(eh6, eh7, 2); V128_MM32(oh6, es6);
    V128_VEC32 es7 = V128_ZIP2_64_32(eh7, oh7); V128_MM32(oh7, es7);
    V128_VEC32 ev0 = V128_TRN1_32(oh0, es0), od0 = V128_TRN2_32(oh0, es0);
    V128_VEC32 ev1 = V128_TRN1_32(oh1, es1), od1 = V128_TRN2_32(oh1, es1);
    V128_VEC32 ev2 = V128_TRN1_32(oh2, es2), od2 = V128_TRN2_32(oh2, es2);
    V128_VEC32 ev3 = V128_TRN1_32(oh3, es3), od3 = V128_TRN2_32(oh3, es3);
    V128_VEC32 ev4 = V128_TRN1_32(oh4, es4), od4 = V128_TRN2_32(oh4, es4);
    V128_VEC32 ev5 = V128_TRN1_32(oh5, es5), od5 = V128_TRN2_32(oh5, es5);
    V128_VEC32 ev6 = V128_TRN1_32(oh6, es6), od6 = V128_TRN2_32(oh6, es6);
    V128_VEC32 ev7 = V128_TRN1_32(oh7, es7), od7 = V128_TRN2_32(oh7, es7);
    od7 = V128_SET_LANE32(V128_GET_LANE32(eh0, 1), od7, 3);
    V128_VEC32 e3_0 = V128_EXT32(ev0, ev1, 2); V128_MM32(od0, e3_0);
    V128_VEC32 e3_1 = V128_EXT32(ev1, ev2, 2); V128_MM32(od1, e3_1);
    V128_VEC32 e3_2 = V128_EXT32(ev2, ev3, 2); V128_MM32(od2, e3_2);
    V128_VEC32 e3_3 = V128_EXT32(ev3, ev4, 2); V128_MM32(od3, e3_3);
    V128_VEC32 e3_4 = V128_EXT32(ev4, ev5, 2); V128_MM32(od4, e3_4);
    V128_VEC32 e3_5 = V128_EXT32(ev5, ev6, 2); V128_MM32(od5, e3_5);
    V128_VEC32 e3_6 = V128_EXT32(ev6, ev7, 2); V128_MM32(od6, e3_6);
    V128_VEC32 e3_7 = V128_SET_LANE32(V128_GET_LANE32(ev7, 2), od7, 0);
    e3_7 = V128_SET_LANE32(V128_GET_LANE32(ev0, 1), e3_7, 3);
    V128_MM32(od7, e3_7);
    V128_VEC32 e1_0 = V128_EXT32(e3_7, e3_0, 3); V128_MM32(od0, e1_0);
    V128_VEC32 e1_1 = V128_EXT32(e3_0, e3_1, 3); V128_MM32(od1, e1_1);
    V128_VEC32 e1_2 = V128_EXT32(e3_1, e3_2, 3); V128_MM32(od2, e1_2);
    V128_VEC32 e1_3 = V128_EXT32(e3_2, e3_3, 3); V128_MM32(od3, e1_3);
    V128_VEC32 e1_4 = V128_EXT32(e3_3, e3_4, 3); V128_MM32(od4, e1_4);
    V128_VEC32 e1_5 = V128_EXT32(e3_4, e3_5, 3); V128_MM32(od5, e1_5);
    V128_VEC32 e1_6 = V128_EXT32(e3_5, e3_6, 3); V128_MM32(od6, e1_6);
    V128_VEC32 e1_7 = V128_EXT32(e3_6, e3_7, 3);
    e1_7 = V128_SET_LANE32(V128_GET_LANE32(od7, 2), e1_7, 2);
    e1_7 = V128_SET_LANE32(V128_GET_LANE32(ev0, 0), e1_7, 3);
    V128_MM32(od7, e1_7);
    V128_VEC32 s0  = V128_ZIP1_32(od0, e1_0), s1  = V128_ZIP2_32(od0, e1_0);
    V128_VEC32 s2  = V128_ZIP1_32(od1, e1_1), s3  = V128_ZIP2_32(od1, e1_1);
    V128_VEC32 s4  = V128_ZIP1_32(od2, e1_2), s5  = V128_ZIP2_32(od2, e1_2);
    V128_VEC32 s6  = V128_ZIP1_32(od3, e1_3), s7  = V128_ZIP2_32(od3, e1_3);
    V128_VEC32 s8  = V128_ZIP1_32(od4, e1_4), s9  = V128_ZIP2_32(od4, e1_4);
    V128_VEC32 s10 = V128_ZIP1_32(od5, e1_5), s11 = V128_ZIP2_32(od5, e1_5);
    V128_VEC32 s12 = V128_ZIP1_32(od6, e1_6), s13 = V128_ZIP2_32(od6, e1_6);
    V128_VEC32 s14 = V128_ZIP1_32(od7, e1_7);
    V128_VEC32 o0 = V128_SET_LANE32(V128_GET_LANE32(od7, 3), eh0, 1);
    o0 = V128_SET_LANE32(V128_GET_LANE32(e1_7, 3), o0, 2);
    o0 = V128_SET_LANE32(V128_GET_LANE32(s0, 0), o0, 3);
    V128_VEC32 o1  = V128_EXT32(s0,  s1,  1);
    V128_VEC32 o2  = V128_EXT32(s1,  s2,  1);
    V128_VEC32 o3  = V128_EXT32(s2,  s3,  1);
    V128_VEC32 o4  = V128_EXT32(s3,  s4,  1);
    V128_VEC32 o5  = V128_EXT32(s4,  s5,  1);
    V128_VEC32 o6  = V128_EXT32(s5,  s6,  1);
    V128_VEC32 o7  = V128_EXT32(s6,  s7,  1);
    V128_VEC32 o8  = V128_EXT32(s7,  s8,  1);
    V128_VEC32 o9  = V128_EXT32(s8,  s9,  1);
    V128_VEC32 o10 = V128_EXT32(s9,  s10, 1);
    V128_VEC32 o11 = V128_EXT32(s10, s11, 1);
    V128_VEC32 o12 = V128_EXT32(s11, s12, 1);
    V128_VEC32 o13 = V128_EXT32(s12, s13, 1);
    V128_VEC32 o14 = V128_EXT32(s13, s14, 1);
    V128_VEC32 o15 = V128_EXT32(s14, V128_EXT32(od7, od7, 2), 1);
    V128_STORE_TAIL32(x, 60, n, o15);
    V128_STORE_TAIL32(x, 56, n, o14);
    V128_STORE_TAIL32(x, 52, n, o13);
    V128_STORE_TAIL32(x, 48, n, o12);
    V128_STORE_TAIL32(x, 44, n, o11);
    V128_STORE_TAIL32(x, 40, n, o10);
    V128_STORE_TAIL32(x, 36, n, o9);
    V128_STORE_TAIL32(x, 32, n, o8);
    V128_STORE32(x + 28, o7);
    V128_STORE32(x + 24, o6);
    V128_STORE32(x + 20, o5);
    V128_STORE32(x + 16, o4);
    V128_STORE32(x + 12, o3);
    V128_STORE32(x + 8,  o2);
    V128_STORE32(x + 4,  o1);
    V128_STORE32(x + 0,  o0);
}
#endif /* V128_REGS_32 */

TTSORT_NOINLINE static void V128_FN32(V_8)(int32_t *x, int down) {
    V128_VEC32 v0 = V128_LOAD32(x), v1 = V128_LOAD32(x + 4);
    if (!down) { V128_MM32(v0, v1); V128_V_FINISH_PAIR(v0, v1, 0); }
    else       { V128_MM32(v1, v0); V128_V_FINISH_PAIR(v0, v1, 1); }
    V128_STORE32(x, v0); V128_STORE32(x + 4, v1);
}

TTSORT_NOINLINE static void V128_FN32(V_16)(int32_t *x, int down) {
    V128_VEC32 v0 = V128_LOAD32(x + 0), v1 = V128_LOAD32(x + 4);
    V128_VEC32 v2 = V128_LOAD32(x + 8), v3 = V128_LOAD32(x + 12);
    if (!down) {
        V128_MM32(v0, v2); V128_MM32(v1, v3);
        V128_MM32(v0, v1); V128_MM32(v2, v3);
        V128_V_FINISH_PAIR(v0, v1, 0);
        V128_V_FINISH_PAIR(v2, v3, 0);
    } else {
        V128_MM32(v2, v0); V128_MM32(v3, v1);
        V128_MM32(v1, v0); V128_MM32(v3, v2);
        V128_V_FINISH_PAIR(v0, v1, 1);
        V128_V_FINISH_PAIR(v2, v3, 1);
    }
    V128_STORE32(x + 0, v0); V128_STORE32(x + 4, v1);
    V128_STORE32(x + 8, v2); V128_STORE32(x + 12, v3);
}

TTSORT_NOINLINE static void V128_FN32(V_8to16)(int32_t *x, long long n) {
    V128_VEC32 v0 = V128_LOAD32(x + 0), v1 = V128_LOAD32(x + 4);
    V128_VEC32 v2 = V128_LOAD_TAIL32(x, 8, n), v3 = V128_LOAD_TAIL32(x, 12, n);
    V128_MM32(v0, v2); V128_MM32(v1, v3);
    V128_MM32(v0, v1); V128_MM32(v2, v3);
    V128_V_FINISH_PAIR(v0, v1, 0);
    V128_V_FINISH_PAIR(v2, v3, 0);
    V128_STORE_TAIL32(x, 12, n, v3);
    V128_STORE_TAIL32(x, 8,  n, v2);
    V128_STORE32(x + 4, v1);
    V128_STORE32(x + 0, v0);
}

TTSORT_NOINLINE static void V128_FN32(V_32)(int32_t *x, int down) {
    V128_VEC32 v0 = V128_LOAD32(x + 0),  v1 = V128_LOAD32(x + 4);
    V128_VEC32 v2 = V128_LOAD32(x + 8),  v3 = V128_LOAD32(x + 12);
    V128_VEC32 v4 = V128_LOAD32(x + 16), v5 = V128_LOAD32(x + 20);
    V128_VEC32 v6 = V128_LOAD32(x + 24), v7 = V128_LOAD32(x + 28);
    if (!down) {
        V128_MM32(v0, v4); V128_MM32(v1, v5); V128_MM32(v2, v6); V128_MM32(v3, v7);
        V128_MM32(v0, v2); V128_MM32(v1, v3); V128_MM32(v4, v6); V128_MM32(v5, v7);
        V128_MM32(v0, v1); V128_MM32(v2, v3); V128_MM32(v4, v5); V128_MM32(v6, v7);
        V128_V_FINISH_PAIR(v0, v1, 0); V128_V_FINISH_PAIR(v2, v3, 0);
        V128_V_FINISH_PAIR(v4, v5, 0); V128_V_FINISH_PAIR(v6, v7, 0);
    } else {
        V128_MM32(v4, v0); V128_MM32(v5, v1); V128_MM32(v6, v2); V128_MM32(v7, v3);
        V128_MM32(v2, v0); V128_MM32(v3, v1); V128_MM32(v6, v4); V128_MM32(v7, v5);
        V128_MM32(v1, v0); V128_MM32(v3, v2); V128_MM32(v5, v4); V128_MM32(v7, v6);
        V128_V_FINISH_PAIR(v0, v1, 1); V128_V_FINISH_PAIR(v2, v3, 1);
        V128_V_FINISH_PAIR(v4, v5, 1); V128_V_FINISH_PAIR(v6, v7, 1);
    }
    V128_STORE32(x + 0, v0);  V128_STORE32(x + 4, v1);
    V128_STORE32(x + 8, v2);  V128_STORE32(x + 12, v3);
    V128_STORE32(x + 16, v4); V128_STORE32(x + 20, v5);
    V128_STORE32(x + 24, v6); V128_STORE32(x + 28, v7);
}

TTSORT_NOINLINE static void V128_FN32(V_16to32)(int32_t *x, long long n) {
    V128_VEC32 v0 = V128_LOAD32(x + 0),  v1 = V128_LOAD32(x + 4);
    V128_VEC32 v2 = V128_LOAD32(x + 8),  v3 = V128_LOAD32(x + 12);
    V128_VEC32 v4 = V128_LOAD_TAIL32(x, 16, n), v5 = V128_LOAD_TAIL32(x, 20, n);
    V128_VEC32 v6 = V128_LOAD_TAIL32(x, 24, n), v7 = V128_LOAD_TAIL32(x, 28, n);
    V128_MM32(v0, v4); V128_MM32(v1, v5); V128_MM32(v2, v6); V128_MM32(v3, v7);
    V128_MM32(v0, v2); V128_MM32(v1, v3); V128_MM32(v4, v6); V128_MM32(v5, v7);
    V128_MM32(v0, v1); V128_MM32(v2, v3); V128_MM32(v4, v5); V128_MM32(v6, v7);
    V128_V_FINISH_PAIR(v0, v1, 0); V128_V_FINISH_PAIR(v2, v3, 0);
    V128_V_FINISH_PAIR(v4, v5, 0); V128_V_FINISH_PAIR(v6, v7, 0);
    V128_STORE_TAIL32(x, 28, n, v7);
    V128_STORE_TAIL32(x, 24, n, v6);
    V128_STORE_TAIL32(x, 20, n, v5);
    V128_STORE_TAIL32(x, 16, n, v4);
    V128_STORE32(x + 12, v3);
    V128_STORE32(x + 8,  v2);
    V128_STORE32(x + 4,  v1);
    V128_STORE32(x + 0,  v0);
}

#ifdef V128_REGS_32
TTSORT_NOINLINE static void V128_FN32(V_64)(int32_t *x, int down) {
    V128_VEC32 v0  = V128_LOAD32(x + 0),  v1  = V128_LOAD32(x + 4);
    V128_VEC32 v2  = V128_LOAD32(x + 8),  v3  = V128_LOAD32(x + 12);
    V128_VEC32 v4  = V128_LOAD32(x + 16), v5  = V128_LOAD32(x + 20);
    V128_VEC32 v6  = V128_LOAD32(x + 24), v7  = V128_LOAD32(x + 28);
    V128_VEC32 v8  = V128_LOAD32(x + 32), v9  = V128_LOAD32(x + 36);
    V128_VEC32 v10 = V128_LOAD32(x + 40), v11 = V128_LOAD32(x + 44);
    V128_VEC32 v12 = V128_LOAD32(x + 48), v13 = V128_LOAD32(x + 52);
    V128_VEC32 v14 = V128_LOAD32(x + 56), v15 = V128_LOAD32(x + 60);
    if (!down) {
        V128_MM32(v0, v8);  V128_MM32(v1, v9);  V128_MM32(v2, v10); V128_MM32(v3, v11);
        V128_MM32(v4, v12); V128_MM32(v5, v13); V128_MM32(v6, v14); V128_MM32(v7, v15);
        V128_MM32(v0, v4);  V128_MM32(v1, v5);  V128_MM32(v2, v6);  V128_MM32(v3, v7);
        V128_MM32(v8, v12); V128_MM32(v9, v13); V128_MM32(v10, v14); V128_MM32(v11, v15);
        V128_MM32(v0, v2);  V128_MM32(v1, v3);  V128_MM32(v4, v6);  V128_MM32(v5, v7);
        V128_MM32(v8, v10); V128_MM32(v9, v11); V128_MM32(v12, v14); V128_MM32(v13, v15);
        V128_MM32(v0, v1);  V128_MM32(v2, v3);  V128_MM32(v4, v5);  V128_MM32(v6, v7);
        V128_MM32(v8, v9);  V128_MM32(v10, v11); V128_MM32(v12, v13); V128_MM32(v14, v15);
        V128_V_FINISH_PAIR(v0, v1, 0);   V128_V_FINISH_PAIR(v2, v3, 0);
        V128_V_FINISH_PAIR(v4, v5, 0);   V128_V_FINISH_PAIR(v6, v7, 0);
        V128_V_FINISH_PAIR(v8, v9, 0);   V128_V_FINISH_PAIR(v10, v11, 0);
        V128_V_FINISH_PAIR(v12, v13, 0); V128_V_FINISH_PAIR(v14, v15, 0);
    } else {
        V128_MM32(v8, v0);  V128_MM32(v9, v1);  V128_MM32(v10, v2); V128_MM32(v11, v3);
        V128_MM32(v12, v4); V128_MM32(v13, v5); V128_MM32(v14, v6); V128_MM32(v15, v7);
        V128_MM32(v4, v0);  V128_MM32(v5, v1);  V128_MM32(v6, v2);  V128_MM32(v7, v3);
        V128_MM32(v12, v8); V128_MM32(v13, v9); V128_MM32(v14, v10); V128_MM32(v15, v11);
        V128_MM32(v2, v0);  V128_MM32(v3, v1);  V128_MM32(v6, v4);  V128_MM32(v7, v5);
        V128_MM32(v10, v8); V128_MM32(v11, v9); V128_MM32(v14, v12); V128_MM32(v15, v13);
        V128_MM32(v1, v0);  V128_MM32(v3, v2);  V128_MM32(v5, v4);  V128_MM32(v7, v6);
        V128_MM32(v9, v8);  V128_MM32(v11, v10); V128_MM32(v13, v12); V128_MM32(v15, v14);
        V128_V_FINISH_PAIR(v0, v1, 1);   V128_V_FINISH_PAIR(v2, v3, 1);
        V128_V_FINISH_PAIR(v4, v5, 1);   V128_V_FINISH_PAIR(v6, v7, 1);
        V128_V_FINISH_PAIR(v8, v9, 1);   V128_V_FINISH_PAIR(v10, v11, 1);
        V128_V_FINISH_PAIR(v12, v13, 1); V128_V_FINISH_PAIR(v14, v15, 1);
    }
    V128_STORE32(x + 0,  v0);  V128_STORE32(x + 4,  v1);
    V128_STORE32(x + 8,  v2);  V128_STORE32(x + 12, v3);
    V128_STORE32(x + 16, v4);  V128_STORE32(x + 20, v5);
    V128_STORE32(x + 24, v6);  V128_STORE32(x + 28, v7);
    V128_STORE32(x + 32, v8);  V128_STORE32(x + 36, v9);
    V128_STORE32(x + 40, v10); V128_STORE32(x + 44, v11);
    V128_STORE32(x + 48, v12); V128_STORE32(x + 52, v13);
    V128_STORE32(x + 56, v14); V128_STORE32(x + 60, v15);
}

TTSORT_NOINLINE static void V128_FN32(V_32to64)(int32_t *x, long long n) {
    V128_VEC32 v0  = V128_LOAD32(x + 0),  v1  = V128_LOAD32(x + 4);
    V128_VEC32 v2  = V128_LOAD32(x + 8),  v3  = V128_LOAD32(x + 12);
    V128_VEC32 v4  = V128_LOAD32(x + 16), v5  = V128_LOAD32(x + 20);
    V128_VEC32 v6  = V128_LOAD32(x + 24), v7  = V128_LOAD32(x + 28);
    V128_VEC32 v8  = V128_LOAD_TAIL32(x, 32, n), v9  = V128_LOAD_TAIL32(x, 36, n);
    V128_VEC32 v10 = V128_LOAD_TAIL32(x, 40, n), v11 = V128_LOAD_TAIL32(x, 44, n);
    V128_VEC32 v12 = V128_LOAD_TAIL32(x, 48, n), v13 = V128_LOAD_TAIL32(x, 52, n);
    V128_VEC32 v14 = V128_LOAD_TAIL32(x, 56, n), v15 = V128_LOAD_TAIL32(x, 60, n);
    V128_MM32(v0, v8);  V128_MM32(v1, v9);  V128_MM32(v2, v10); V128_MM32(v3, v11);
    V128_MM32(v4, v12); V128_MM32(v5, v13); V128_MM32(v6, v14); V128_MM32(v7, v15);
    V128_MM32(v0, v4);  V128_MM32(v1, v5);  V128_MM32(v2, v6);  V128_MM32(v3, v7);
    V128_MM32(v8, v12); V128_MM32(v9, v13); V128_MM32(v10, v14); V128_MM32(v11, v15);
    V128_MM32(v0, v2);  V128_MM32(v1, v3);  V128_MM32(v4, v6);  V128_MM32(v5, v7);
    V128_MM32(v8, v10); V128_MM32(v9, v11); V128_MM32(v12, v14); V128_MM32(v13, v15);
    V128_MM32(v0, v1);  V128_MM32(v2, v3);  V128_MM32(v4, v5);  V128_MM32(v6, v7);
    V128_MM32(v8, v9);  V128_MM32(v10, v11); V128_MM32(v12, v13); V128_MM32(v14, v15);
    V128_V_FINISH_PAIR(v0, v1, 0);   V128_V_FINISH_PAIR(v2, v3, 0);
    V128_V_FINISH_PAIR(v4, v5, 0);   V128_V_FINISH_PAIR(v6, v7, 0);
    V128_V_FINISH_PAIR(v8, v9, 0);   V128_V_FINISH_PAIR(v10, v11, 0);
    V128_V_FINISH_PAIR(v12, v13, 0); V128_V_FINISH_PAIR(v14, v15, 0);
    V128_STORE_TAIL32(x, 60, n, v15);
    V128_STORE_TAIL32(x, 56, n, v14);
    V128_STORE_TAIL32(x, 52, n, v13);
    V128_STORE_TAIL32(x, 48, n, v12);
    V128_STORE_TAIL32(x, 44, n, v11);
    V128_STORE_TAIL32(x, 40, n, v10);
    V128_STORE_TAIL32(x, 36, n, v9);
    V128_STORE_TAIL32(x, 32, n, v8);
    V128_STORE32(x + 28, v7);
    V128_STORE32(x + 24, v6);
    V128_STORE32(x + 20, v5);
    V128_STORE32(x + 16, v4);
    V128_STORE32(x + 12, v3);
    V128_STORE32(x + 8,  v2);
    V128_STORE32(x + 4,  v1);
    V128_STORE32(x + 0,  v0);
}
#endif /* V128_REGS_32 */

#if TTSORT_MAX_STACK_BYTES >= 2048
static void V128_FN32(vpm_finish_buf)(int32_t *x, int32_t *tmp, long long M, int down) {
    V128_FN32(vpm_vsort)(x, M);
    for (long long k = 0; k < (M >> 1); k++) {
        V128_VEC32 vk = V128_LOAD32(x + 4 * k), vm = V128_LOAD32(x + 4 * (M - 1 - k));
        V128_FN32(r1)(&vk, &vm);
        V128_STORE32(x + 4 * k, vk); V128_STORE32(x + 4 * (M - 1 - k), vm);
    }
    V128_FN32(vmerge_up)(x, M);
    for (long long k = 0; k < (M >> 1); k++) {
        V128_VEC32 vk = V128_LOAD32(x + 4 * k), vm = V128_LOAD32(x + 4 * (M - 1 - k));
        V128_FN32(r2)(&vk, &vm);
        V128_STORE32(tmp + 4 * k, vk); V128_STORE32(tmp + 4 * (M - 1 - k), vm);
    }
    V128_FN32(vmerge_up)(tmp, M);
    for (long long r = 0; r < M; r += 4) {
        V128_VEC32 r0 = V128_LOAD32(tmp + 4 * (r + 0)), r1 = V128_LOAD32(tmp + 4 * (r + 1));
        V128_VEC32 r2 = V128_LOAD32(tmp + 4 * (r + 2)), r3 = V128_LOAD32(tmp + 4 * (r + 3));
        V128_TRANSPOSE4(r0, r1, r2, r3);
        if (!down) {
            V128_STORE32(x + 0 * M + r, r0); V128_STORE32(x + 1 * M + r, r1);
            V128_STORE32(x + 2 * M + r, r2); V128_STORE32(x + 3 * M + r, r3);
        } else {
            long long dr = M - 4 - r;
            V128_STORE32(x + 3 * M + dr, V128_REV4_32(r0));
            V128_STORE32(x + 2 * M + dr, V128_REV4_32(r1));
            V128_STORE32(x + 1 * M + dr, V128_REV4_32(r2));
            V128_STORE32(x + 0 * M + dr, V128_REV4_32(r3));
        }
    }
}

TTSORT_NOINLINE static void V128_FN32(vpm_leaf_small)(int32_t *x, long long n, int down) {
    TTSORT_ALIGN64 int32_t tmp[512];
    V128_FN32(vpm_finish_buf)(x, tmp, n >> 2, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 16384
TTSORT_NOINLINE static void V128_FN32(vpm_leaf_l1)(int32_t *x, long long n, int down) {
    TTSORT_ALIGN64 int32_t tmp[4096];
    V128_FN32(vpm_finish_buf)(x, tmp, n >> 2, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif

static void V128_FN32(V_pow2)(int32_t *x, long long n, int down) {
    if (n <= 1) return;
    if (n == 2)  { if (!down) V128_SCALAR_MM32(x[0], x[1]); else V128_SCALAR_MM32(x[1], x[0]); return; }
    if (n == 4)  { V128_VEC32 v = V128_FN32(V_4_reg)(V128_LOAD32(x)); if (down) v = V128_REV4_32(v); V128_STORE32(x, v); return; }
    if (n == 8)  { V128_FN32(V_8)(x, down); return; }
    if (n == 16) { V128_FN32(V_16)(x, down); return; }
    if (n == 32) { V128_FN32(V_32)(x, down); return; }
#ifdef V128_REGS_32
    if (n == 64) { V128_FN32(V_64)(x, down); return; }
    if (n == 128) {
        if (!down) V128_FN32(3stage_8_up)(x, 16, 16); else V128_FN32(3stage_8_down)(x, 16);
        for (int i = 0; i < 8; i++) V128_FN32(V_16)(x + 16 * i, down);
        return;
    }
    if (n == 256) {
        V128_FN32(2stage_4)(x, 64, down);
        for (int i = 0; i < 4; i++) V128_FN32(V_64)(x + 64 * i, down);
        return;
    }
#else
    if (n == 64) {
        V128_VEC32 v0 = V128_LOAD32(x + 0),  t = V128_LOAD32(x + 32);
        if (!down) { V128_MM32(v0, t); } else { V128_MM32(t, v0); } V128_STORE32(x + 32, t);
        V128_VEC32 v1 = V128_LOAD32(x + 4);  t = V128_LOAD32(x + 36);
        if (!down) { V128_MM32(v1, t); } else { V128_MM32(t, v1); } V128_STORE32(x + 36, t);
        V128_VEC32 v2 = V128_LOAD32(x + 8);  t = V128_LOAD32(x + 40);
        if (!down) { V128_MM32(v2, t); } else { V128_MM32(t, v2); } V128_STORE32(x + 40, t);
        V128_VEC32 v3 = V128_LOAD32(x + 12); t = V128_LOAD32(x + 44);
        if (!down) { V128_MM32(v3, t); } else { V128_MM32(t, v3); } V128_STORE32(x + 44, t);
        V128_VEC32 v4 = V128_LOAD32(x + 16); t = V128_LOAD32(x + 48);
        if (!down) { V128_MM32(v4, t); } else { V128_MM32(t, v4); } V128_STORE32(x + 48, t);
        V128_VEC32 v5 = V128_LOAD32(x + 20); t = V128_LOAD32(x + 52);
        if (!down) { V128_MM32(v5, t); } else { V128_MM32(t, v5); } V128_STORE32(x + 52, t);
        V128_VEC32 v6 = V128_LOAD32(x + 24); t = V128_LOAD32(x + 56);
        if (!down) { V128_MM32(v6, t); } else { V128_MM32(t, v6); } V128_STORE32(x + 56, t);
        V128_VEC32 v7 = V128_LOAD32(x + 28); t = V128_LOAD32(x + 60);
        if (!down) { V128_MM32(v7, t); } else { V128_MM32(t, v7); } V128_STORE32(x + 60, t);
        if (!down) {
            V128_MM32(v0, v4); V128_MM32(v1, v5); V128_MM32(v2, v6); V128_MM32(v3, v7);
            V128_MM32(v0, v2); V128_MM32(v1, v3); V128_MM32(v4, v6); V128_MM32(v5, v7);
            V128_MM32(v0, v1); V128_MM32(v2, v3); V128_MM32(v4, v5); V128_MM32(v6, v7);
            V128_V_FINISH_PAIR(v0, v1, 0); V128_V_FINISH_PAIR(v2, v3, 0);
            V128_V_FINISH_PAIR(v4, v5, 0); V128_V_FINISH_PAIR(v6, v7, 0);
        } else {
            V128_MM32(v4, v0); V128_MM32(v5, v1); V128_MM32(v6, v2); V128_MM32(v7, v3);
            V128_MM32(v2, v0); V128_MM32(v3, v1); V128_MM32(v6, v4); V128_MM32(v7, v5);
            V128_MM32(v1, v0); V128_MM32(v3, v2); V128_MM32(v5, v4); V128_MM32(v7, v6);
            V128_V_FINISH_PAIR(v0, v1, 1); V128_V_FINISH_PAIR(v2, v3, 1);
            V128_V_FINISH_PAIR(v4, v5, 1); V128_V_FINISH_PAIR(v6, v7, 1);
        }
        V128_STORE32(x + 0,  v0); V128_STORE32(x + 4,  v1);
        V128_STORE32(x + 8,  v2); V128_STORE32(x + 12, v3);
        V128_STORE32(x + 16, v4); V128_STORE32(x + 20, v5);
        V128_STORE32(x + 24, v6); V128_STORE32(x + 28, v7);
        V128_FN32(V_32)(x + 32, down);
        return;
    }
    if (n == 128) {
        V128_FN32(2stage_4)(x, 32, down);
        for (int i = 0; i < 4; i++) V128_FN32(V_32)(x + 32 * i, down);
        return;
    }
#endif
    if (n >= 32768) {
        long long p = n >> 2;
        V128_FN32(2stage_4)(x, p, down);
        for (int i = 0; i < 4; i++) V128_FN32(V_pow2)(x + p * i, p, down);
        return;
    }
    long long p = n >> 3;
    if (!down) V128_FN32(3stage_8_up)(x, p, p); else V128_FN32(3stage_8_down)(x, p);
    for (int i = 0; i < 8; i++) V128_FN32(V_pow2)(x + p * i, p, down);
}

static void V128_FN32(sort_pow2)(int32_t *x, long long n, int down) {
    if (n <= 1) return;
    if (n == 2)  { if (!down) V128_SCALAR_MM32(x[0], x[1]); else V128_SCALAR_MM32(x[1], x[0]); return; }
    if (n == 4)  { V128_VEC32 v = V128_FN32(sort_4_reg)(V128_LOAD32(x)); if (down) v = V128_REV4_32(v); V128_STORE32(x, v); return; }
    if (n == 8)  { V128_FN32(sort_8)(x, down); return; }
    if (n == 16) { V128_FN32(sort_16)(x, down); return; }
#ifdef V128_REGS_32
    if (n == 32) { V128_FN32(sort_32)(x, down); return; }
    if (n == 64) { V128_FN32(sort_64)(x, down); return; }
    if (n == 128) {
        V128_FN32(sort_64)(x, !down);
        V128_FN32(sort_64)(x + 64, down);
        V128_FN32(V_pow2)(x, 128, down);
        return;
    }
#elif defined(V128_SPLIT_EO32)
    if (n == 32) { V128_FN32(sort_32)(x, down); return; }
    if (n == 64) {
        V128_FN32(sort_32)(x, !down);
        V128_FN32(sort_32)(x + 32, down);
        V128_FN32(V_pow2)(x, 64, down);
        return;
    }
#else
    if (n == 32) {
        V128_FN32(sort_16)(x, !down);
        V128_FN32(sort_16)(x + 16, down);
        V128_FN32(V_32)(x, down);
        return;
    }
#endif
#if TTSORT_MAX_STACK_BYTES >= 2048
    if (n <= 512) { V128_FN32(vpm_leaf_small)(x, n, down); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 16384
    if (n <= 4096) { V128_FN32(vpm_leaf_l1)(x, n, down); return; }
#endif
    long long h = n >> 1;
    V128_FN32(sort_pow2)(x, h, !down);
    V128_FN32(sort_pow2)(x + h, h, down);
    V128_FN32(V_pow2)(x, n, down);
}

#if TTSORT_MAX_STACK_BYTES >= 4096
static inline void V128_FN32(pad_in)(int32_t *buf, const int32_t *x, long long n, long long cap) {
    V128_VEC32 inf = V128_SET1_32(INT32_MAX);
    long long k = n & ~3LL;
    for (long long i = 0; i < k; i += 4) V128_STORE32(buf + i, V128_LOAD32(x + i));
    if (k < n) {
        V128_STORE32(buf + k, V128_TAIL_LOAD32(x + k, n - k));
        k += 4;
    }
    for (long long i = k; i < cap; i += 4) V128_STORE32(buf + i, inf);
}

static inline void V128_FN32(pad_out)(int32_t *x, const int32_t *buf, long long n) {
    for (long long i = 0; i + 4 < n; i += 4) V128_STORE32(x + i, V128_LOAD32(buf + i));
    V128_STORE32(x + n - 4, V128_LOAD32(buf + n - 4));
}

TTSORT_NOINLINE static void V128_FN32(sort_pad)(int32_t *x, long long n, long long cap) {
    TTSORT_ALIGN64 int32_t buf[1024];
    V128_FN32(pad_in)(buf, x, n, cap);
    V128_FN32(sort_pow2)(buf, cap, 0);
    V128_FN32(pad_out)(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif

#define PUB_PFX           V128_PFX32
#define PUB_B             V128_B
#define PUB_BITS          32
#define PUB_VEC           V128_VEC32
#define PUB_LANES         4
#define PUB_LOAD          V128_LOAD32
#define PUB_STORE         V128_STORE32
#define PUB_SET1          V128_SET1_32
#define PUB_XOR           V128_XOR32
#define PUB_FLOAT_FLIP    V128_FLOAT_FLIP32
#define PUB_DOWN_POW2_MIN 4
#define PUB_Q_INIT        4
#define PUB_3Q2_MIN_Q     16
#define PUB_3Q4_MIN_N     512
#define PUB_SORT_POW2     V128_FN32(sort_pow2)
#define PUB_V_POW2        V128_FN32(V_pow2)
#define PUB_3STAGE_6_UP   V128_FN32(3stage_6_up)
#define PUB_3STAGE_6_DOWN V128_FN32(3stage_6_down)
#define PUB_V_SORT        V128_FN32(V_sort)
#define PUB_REVERSE       V128_FN32(reverse)
#include "ttsort_pub_sort.inc"

void V128_PUB(int32)(int32_t *x, long long n) {
    if (n <= 1) return;
    if (!(n & (n - 1))) {
        switch (n) {
            case 2: ttsort_sort_small32(x, 2); return;
            case 4: V128_STORE32(x, V128_FN32(sort_4_reg)(V128_LOAD32(x))); return;
            case 8: V128_FN32(sort_8)(x, 0); return;
            case 16: V128_FN32(sort_16)(x, 0); return;
#ifdef V128_REGS_32
            case 32: V128_FN32(sort_32)(x, 0); return;
            case 64: V128_FN32(sort_64)(x, 0); return;
#elif defined(V128_SPLIT_EO32)
            case 32: V128_FN32(sort_32)(x, 0); return;
#endif
            default: V128_FN32(sort_pow2)(x, n, 0); return;
        }
    }
    if (n <= 7) { ttsort_sort_small32(x, n); return; }
    if (n < 16) { V128_FN32(sort_8to16)(x, n); return; }
#ifdef V128_REGS_32
    if (n < 32) { V128_FN32(sort_16to32)(x, n); return; }
    if (n >= 48 && n < 64) { V128_FN32(sort_32to64)(x, n); return; }
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n >= 193 && n < 256) { V128_FN32(sort_pad)(x, n, 256); return; }
    if (n >= 385 && n < 512) { V128_FN32(sort_pad)(x, n, 512); return; }
    if (n >= 769 && n < 1024){ V128_FN32(sort_pad)(x, n, 1024); return; }
#endif
#else
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n < 32)              { V128_FN32(sort_pad)(x, n, 32); return; }
    if (n >= 48 && n < 64)   { V128_FN32(sort_pad)(x, n, 64); return; }
    if (n >= 97 && n < 128)  { V128_FN32(sort_pad)(x, n, 128); return; }
    if (n >= 193 && n < 256) { V128_FN32(sort_pad)(x, n, 256); return; }
    if (n >= 385 && n < 512) { V128_FN32(sort_pad)(x, n, 512); return; }
    if (n >= 769 && n < 1024){ V128_FN32(sort_pad)(x, n, 1024); return; }
#endif
#endif
    V128_FN32(sort_tail)(x, n);
}

/* ==================== int64x2 leaves, VPM-Sort, and driver ==================== */

#define LM_PFX           V128_PFX64
#define LM_TY            int64_t
#define LM_VEC           V128_VEC64
#define LM_LOAD          V128_LOAD64
#define LM_STORE         V128_STORE64
#define LM_MM            V128_MM64
#define LM_SCALAR_MM     ttsort_ct_minmax64
#define LM_TAIL_LOAD     V128_TAIL_LOAD64
#define LM_TAIL_STORE    V128_TAIL_STORE64
#define LM_LANES         2
#ifdef V128_REGS_32
#define LM_MIN_Q         16
#else
#define LM_MIN_Q         8
#endif
#define LM_EMIT_1STAGE_2 1
#include "ttsort_merge.inc"

V128_AINLINE V128_VEC64 V128_FN64(V_2_reg)(V128_VEC64 v) {
    V128_VEC64 lo = v, hi = V128_REV2_64(v);
    V128_MM64(lo, hi);
    return V128_ZIP1_64(lo, V128_REV2_64(hi));
}

V128_AINLINE void V128_FN64(r1)(V128_VEC64 *vk, V128_VEC64 *vm) {
#ifdef V128_R1_64
    V128_R1_64(vk, vm);
#else
    V128_VEC64 lo = *vk, hi = V128_REV2_64(*vm);
    V128_MM64(lo, hi);
    *vk = V128_ZIP1_64(lo, V128_REV2_64(hi));
    *vm = V128_REV2_64(V128_ZIP1_64(hi, V128_REV2_64(lo)));
#endif
}

TTSORT_NOINLINE static void V128_FN64(sort_4)(int64_t *x, int down) {
    V128_VEC64 v0 = V128_LOAD64(x), v1 = V128_LOAD64(x + 2);
    V128_MM64(v0, v1);
    V128_FN64(r1)(&v0, &v1); V128_MM64(v0, v1);
    V128_VEC64 o0 = V128_ZIP1_64(v0, v1), o1 = V128_ZIP2_64(v0, v1);
    if (!down) { V128_STORE64(x, o0); V128_STORE64(x + 2, o1); }
    else       { V128_STORE64(x, V128_REV2_64(o1)); V128_STORE64(x + 2, V128_REV2_64(o0)); }
}

TTSORT_NOINLINE static void V128_FN64(sort_8)(int64_t *x, int down) {
    V128_VEC64 v0 = V128_LOAD64(x + 0), v1 = V128_LOAD64(x + 2);
    V128_VEC64 v2 = V128_LOAD64(x + 4), v3 = V128_LOAD64(x + 6);
    V128_MM64(v0, v1); V128_MM64(v2, v3); V128_MM64(v0, v2); V128_MM64(v1, v3); V128_MM64(v1, v2);
    V128_FN64(r1)(&v0, &v3); V128_FN64(r1)(&v1, &v2);
    V128_MM64(v0, v2); V128_MM64(v1, v3); V128_MM64(v0, v1); V128_MM64(v2, v3);
    V128_VEC64 a0 = V128_ZIP1_64(v0, v1), a1 = V128_ZIP2_64(v0, v1);
    V128_VEC64 b0 = V128_ZIP1_64(v2, v3), b1 = V128_ZIP2_64(v2, v3);
    if (!down) {
        V128_STORE64(x + 0, a0); V128_STORE64(x + 2, b0);
        V128_STORE64(x + 4, a1); V128_STORE64(x + 6, b1);
    } else {
        V128_STORE64(x + 0, V128_REV2_64(b1)); V128_STORE64(x + 2, V128_REV2_64(a1));
        V128_STORE64(x + 4, V128_REV2_64(b0)); V128_STORE64(x + 6, V128_REV2_64(a0));
    }
}

TTSORT_NOINLINE static void V128_FN64(sort_16)(int64_t *x, int down) {
    V128_VEC64 v0 = V128_LOAD64(x + 0),  v1 = V128_LOAD64(x + 2);
    V128_VEC64 v2 = V128_LOAD64(x + 4),  v3 = V128_LOAD64(x + 6);
    V128_VEC64 v4 = V128_LOAD64(x + 8),  v5 = V128_LOAD64(x + 10);
    V128_VEC64 v6 = V128_LOAD64(x + 12), v7 = V128_LOAD64(x + 14);
    V128_MM64(v0, v2); V128_MM64(v1, v3); V128_MM64(v4, v6); V128_MM64(v5, v7);
    V128_MM64(v0, v4); V128_MM64(v1, v5); V128_MM64(v2, v6); V128_MM64(v3, v7);
    V128_MM64(v0, v1); V128_MM64(v2, v3); V128_MM64(v4, v5); V128_MM64(v6, v7);
    V128_MM64(v2, v4); V128_MM64(v3, v5); V128_MM64(v1, v4); V128_MM64(v3, v6);
    V128_MM64(v1, v2); V128_MM64(v3, v4); V128_MM64(v5, v6);
    V128_FN64(r1)(&v0, &v7); V128_FN64(r1)(&v1, &v6);
    V128_FN64(r1)(&v2, &v5); V128_FN64(r1)(&v3, &v4);
    V128_MM64(v0, v4); V128_MM64(v1, v5); V128_MM64(v2, v6); V128_MM64(v3, v7);
    V128_MM64(v0, v2); V128_MM64(v1, v3); V128_MM64(v4, v6); V128_MM64(v5, v7);
    V128_MM64(v0, v1); V128_MM64(v2, v3); V128_MM64(v4, v5); V128_MM64(v6, v7);
    V128_VEC64 a0 = V128_ZIP1_64(v0, v1), a1 = V128_ZIP2_64(v0, v1);
    V128_VEC64 b0 = V128_ZIP1_64(v2, v3), b1 = V128_ZIP2_64(v2, v3);
    V128_VEC64 c0 = V128_ZIP1_64(v4, v5), c1 = V128_ZIP2_64(v4, v5);
    V128_VEC64 d0 = V128_ZIP1_64(v6, v7), d1 = V128_ZIP2_64(v6, v7);
    if (!down) {
        V128_STORE64(x + 0, a0);  V128_STORE64(x + 2, b0);
        V128_STORE64(x + 4, c0);  V128_STORE64(x + 6, d0);
        V128_STORE64(x + 8, a1);  V128_STORE64(x + 10, b1);
        V128_STORE64(x + 12, c1); V128_STORE64(x + 14, d1);
    } else {
        V128_STORE64(x + 14, V128_REV2_64(a0)); V128_STORE64(x + 12, V128_REV2_64(b0));
        V128_STORE64(x + 10, V128_REV2_64(c0)); V128_STORE64(x + 8, V128_REV2_64(d0));
        V128_STORE64(x + 6, V128_REV2_64(a1));  V128_STORE64(x + 4, V128_REV2_64(b1));
        V128_STORE64(x + 2, V128_REV2_64(c1));  V128_STORE64(x + 0, V128_REV2_64(d1));
    }
}

#ifdef V128_REGS_32
TTSORT_NOINLINE static void V128_FN64(sort_32)(int64_t *x, int down) {
    V128_VEC64 v0  = V128_LOAD64(x + 0),  v1  = V128_LOAD64(x + 2);
    V128_VEC64 v2  = V128_LOAD64(x + 4),  v3  = V128_LOAD64(x + 6);
    V128_VEC64 v4  = V128_LOAD64(x + 8),  v5  = V128_LOAD64(x + 10);
    V128_VEC64 v6  = V128_LOAD64(x + 12), v7  = V128_LOAD64(x + 14);
    V128_VEC64 v8  = V128_LOAD64(x + 16), v9  = V128_LOAD64(x + 18);
    V128_VEC64 v10 = V128_LOAD64(x + 20), v11 = V128_LOAD64(x + 22);
    V128_VEC64 v12 = V128_LOAD64(x + 24), v13 = V128_LOAD64(x + 26);
    V128_VEC64 v14 = V128_LOAD64(x + 28), v15 = V128_LOAD64(x + 30);
    V128_MM64(v0, v13); V128_MM64(v1, v12); V128_MM64(v2, v15); V128_MM64(v3, v14);
    V128_MM64(v4, v8);  V128_MM64(v5, v6);  V128_MM64(v7, v11); V128_MM64(v9, v10);
    V128_MM64(v0, v5);  V128_MM64(v1, v7);  V128_MM64(v2, v9);  V128_MM64(v3, v4);
    V128_MM64(v6, v13); V128_MM64(v8, v14); V128_MM64(v10, v15); V128_MM64(v11, v12);
    V128_MM64(v0, v1);  V128_MM64(v2, v3);  V128_MM64(v4, v5);  V128_MM64(v6, v8);
    V128_MM64(v7, v9);  V128_MM64(v10, v11); V128_MM64(v12, v13); V128_MM64(v14, v15);
    V128_MM64(v0, v2);  V128_MM64(v1, v3);  V128_MM64(v4, v10); V128_MM64(v5, v11);
    V128_MM64(v6, v7);  V128_MM64(v8, v9);  V128_MM64(v12, v14); V128_MM64(v13, v15);
    V128_MM64(v1, v2);  V128_MM64(v3, v12); V128_MM64(v4, v6);  V128_MM64(v5, v7);
    V128_MM64(v8, v10); V128_MM64(v9, v11); V128_MM64(v13, v14); V128_MM64(v1, v4);
    V128_MM64(v2, v6);  V128_MM64(v5, v8);  V128_MM64(v7, v10); V128_MM64(v9, v13);
    V128_MM64(v11, v14); V128_MM64(v2, v4); V128_MM64(v3, v6);  V128_MM64(v9, v12);
    V128_MM64(v11, v13); V128_MM64(v3, v5); V128_MM64(v6, v8);  V128_MM64(v7, v9);
    V128_MM64(v10, v12); V128_MM64(v3, v4); V128_MM64(v5, v6);  V128_MM64(v7, v8);
    V128_MM64(v9, v10); V128_MM64(v11, v12); V128_MM64(v6, v7); V128_MM64(v8, v9);
    V128_FN64(r1)(&v0, &v15); V128_FN64(r1)(&v1, &v14);
    V128_FN64(r1)(&v2, &v13); V128_FN64(r1)(&v3, &v12);
    V128_FN64(r1)(&v4, &v11); V128_FN64(r1)(&v5, &v10);
    V128_FN64(r1)(&v6, &v9);  V128_FN64(r1)(&v7, &v8);
    V128_MM64(v0, v8);  V128_MM64(v1, v9);  V128_MM64(v2, v10); V128_MM64(v3, v11);
    V128_MM64(v4, v12); V128_MM64(v5, v13); V128_MM64(v6, v14); V128_MM64(v7, v15);
    V128_MM64(v0, v4);  V128_MM64(v1, v5);  V128_MM64(v2, v6);  V128_MM64(v3, v7);
    V128_MM64(v8, v12); V128_MM64(v9, v13); V128_MM64(v10, v14); V128_MM64(v11, v15);
    V128_MM64(v0, v2);  V128_MM64(v1, v3);  V128_MM64(v4, v6);  V128_MM64(v5, v7);
    V128_MM64(v8, v10); V128_MM64(v9, v11); V128_MM64(v12, v14); V128_MM64(v13, v15);
    V128_MM64(v0, v1);  V128_MM64(v2, v3);  V128_MM64(v4, v5);  V128_MM64(v6, v7);
    V128_MM64(v8, v9);  V128_MM64(v10, v11); V128_MM64(v12, v13); V128_MM64(v14, v15);
    if (!down) {
        V128_STORE64(x + 0,  V128_ZIP1_64(v0,  v1));  V128_STORE64(x + 16, V128_ZIP2_64(v0,  v1));
        V128_STORE64(x + 2,  V128_ZIP1_64(v2,  v3));  V128_STORE64(x + 18, V128_ZIP2_64(v2,  v3));
        V128_STORE64(x + 4,  V128_ZIP1_64(v4,  v5));  V128_STORE64(x + 20, V128_ZIP2_64(v4,  v5));
        V128_STORE64(x + 6,  V128_ZIP1_64(v6,  v7));  V128_STORE64(x + 22, V128_ZIP2_64(v6,  v7));
        V128_STORE64(x + 8,  V128_ZIP1_64(v8,  v9));  V128_STORE64(x + 24, V128_ZIP2_64(v8,  v9));
        V128_STORE64(x + 10, V128_ZIP1_64(v10, v11)); V128_STORE64(x + 26, V128_ZIP2_64(v10, v11));
        V128_STORE64(x + 12, V128_ZIP1_64(v12, v13)); V128_STORE64(x + 28, V128_ZIP2_64(v12, v13));
        V128_STORE64(x + 14, V128_ZIP1_64(v14, v15)); V128_STORE64(x + 30, V128_ZIP2_64(v14, v15));
    } else {
        V128_STORE64(x + 30, V128_REV2_64(V128_ZIP1_64(v0,  v1)));  V128_STORE64(x + 14, V128_REV2_64(V128_ZIP2_64(v0,  v1)));
        V128_STORE64(x + 28, V128_REV2_64(V128_ZIP1_64(v2,  v3)));  V128_STORE64(x + 12, V128_REV2_64(V128_ZIP2_64(v2,  v3)));
        V128_STORE64(x + 26, V128_REV2_64(V128_ZIP1_64(v4,  v5)));  V128_STORE64(x + 10, V128_REV2_64(V128_ZIP2_64(v4,  v5)));
        V128_STORE64(x + 24, V128_REV2_64(V128_ZIP1_64(v6,  v7)));  V128_STORE64(x + 8,  V128_REV2_64(V128_ZIP2_64(v6,  v7)));
        V128_STORE64(x + 22, V128_REV2_64(V128_ZIP1_64(v8,  v9)));  V128_STORE64(x + 6,  V128_REV2_64(V128_ZIP2_64(v8,  v9)));
        V128_STORE64(x + 20, V128_REV2_64(V128_ZIP1_64(v10, v11))); V128_STORE64(x + 4,  V128_REV2_64(V128_ZIP2_64(v10, v11)));
        V128_STORE64(x + 18, V128_REV2_64(V128_ZIP1_64(v12, v13))); V128_STORE64(x + 2,  V128_REV2_64(V128_ZIP2_64(v12, v13)));
        V128_STORE64(x + 16, V128_REV2_64(V128_ZIP1_64(v14, v15))); V128_STORE64(x + 0,  V128_REV2_64(V128_ZIP2_64(v14, v15)));
    }
}
#endif /* V128_REGS_32 */

#if !defined(V128_REGS_32) && TTSORT_MAX_STACK_BYTES >= 2048
/* Zero-stack, <=12-register 32-element int64 sort (100 MM64s, no spills on 16-reg x86-64). */
TTSORT_NOINLINE static void V128_FN64(sort_32)(int64_t *x, int down) {
    V128_FN64(vs16)(x);
    /* In-place fused r1 + 1stage_2 across 16 vectors (unrolled, 0 loop branches). */
#define V128_S32_STEP(o1, o2) do { \
        V128_VEC64 a0 = V128_LOAD64(x + (o1)), b1 = V128_LOAD64(x + 16 + (o2)); \
        V128_FN64(r1)(&a0, &b1); \
        V128_VEC64 b0 = V128_LOAD64(x + (o2)), a1 = V128_LOAD64(x + 16 + (o1)); \
        V128_FN64(r1)(&b0, &a1); \
        V128_MM64(a0, a1); V128_MM64(b0, b1); \
        V128_STORE64(x + (o1), a0); V128_STORE64(x + 16 + (o1), a1); \
        V128_STORE64(x + (o2), b0); V128_STORE64(x + 16 + (o2), b1); \
    } while (0)
    V128_S32_STEP(0, 14);
    V128_S32_STEP(2, 12);
    V128_S32_STEP(4, 10);
    V128_S32_STEP(6, 8);
#undef V128_S32_STEP
    /* First half vmerge_8 + 2-row transpose; park high half in x[8..15]. */
    {
        V128_VEC64 v0 = V128_LOAD64(x + 0),  v1 = V128_LOAD64(x + 2);
        V128_VEC64 v2 = V128_LOAD64(x + 4),  v3 = V128_LOAD64(x + 6);
        V128_VEC64 v4 = V128_LOAD64(x + 8),  v5 = V128_LOAD64(x + 10);
        V128_VEC64 v6 = V128_LOAD64(x + 12), v7 = V128_LOAD64(x + 14);
        V128_MM64(v0, v4); V128_MM64(v1, v5); V128_MM64(v2, v6); V128_MM64(v3, v7);
        V128_MM64(v0, v2); V128_MM64(v1, v3); V128_MM64(v4, v6); V128_MM64(v5, v7);
        V128_MM64(v0, v1); V128_MM64(v2, v3); V128_MM64(v4, v5); V128_MM64(v6, v7);
        V128_STORE64(x + 0,  V128_ZIP1_64(v0, v1)); V128_STORE64(x + 8,  V128_ZIP2_64(v0, v1));
        V128_STORE64(x + 2,  V128_ZIP1_64(v2, v3)); V128_STORE64(x + 10, V128_ZIP2_64(v2, v3));
        V128_STORE64(x + 4,  V128_ZIP1_64(v4, v5)); V128_STORE64(x + 12, V128_ZIP2_64(v4, v5));
        V128_STORE64(x + 6,  V128_ZIP1_64(v6, v7)); V128_STORE64(x + 14, V128_ZIP2_64(v6, v7));
    }
    /* Second half vmerge_8 + 2-row transpose + swap parked x[8..15] into x[16..23]. */
    {
        V128_VEC64 v0 = V128_LOAD64(x + 16), v1 = V128_LOAD64(x + 18);
        V128_VEC64 v2 = V128_LOAD64(x + 20), v3 = V128_LOAD64(x + 22);
        V128_VEC64 v4 = V128_LOAD64(x + 24), v5 = V128_LOAD64(x + 26);
        V128_VEC64 v6 = V128_LOAD64(x + 28), v7 = V128_LOAD64(x + 30);
        V128_MM64(v0, v4); V128_MM64(v1, v5); V128_MM64(v2, v6); V128_MM64(v3, v7);
        V128_MM64(v0, v2); V128_MM64(v1, v3); V128_MM64(v4, v6); V128_MM64(v5, v7);
        V128_MM64(v0, v1); V128_MM64(v2, v3); V128_MM64(v4, v5); V128_MM64(v6, v7);
        V128_VEC64 b0 = V128_ZIP1_64(v0, v1), h0 = V128_ZIP2_64(v0, v1);
        V128_VEC64 b1 = V128_ZIP1_64(v2, v3), h1 = V128_ZIP2_64(v2, v3);
        V128_VEC64 b2 = V128_ZIP1_64(v4, v5), h2 = V128_ZIP2_64(v4, v5);
        V128_VEC64 b3 = V128_ZIP1_64(v6, v7), h3 = V128_ZIP2_64(v6, v7);
        if (!down) {
            V128_STORE64(x + 24, h0); V128_STORE64(x + 26, h1);
            V128_STORE64(x + 28, h2); V128_STORE64(x + 30, h3);
            V128_VEC64 p;
            p = V128_LOAD64(x + 8);  V128_STORE64(x + 8,  b0); V128_STORE64(x + 16, p);
            p = V128_LOAD64(x + 10); V128_STORE64(x + 10, b1); V128_STORE64(x + 18, p);
            p = V128_LOAD64(x + 12); V128_STORE64(x + 12, b2); V128_STORE64(x + 20, p);
            p = V128_LOAD64(x + 14); V128_STORE64(x + 14, b3); V128_STORE64(x + 22, p);
        } else {
            V128_STORE64(x + 16, V128_REV2_64(b3)); V128_STORE64(x + 18, V128_REV2_64(b2));
            V128_STORE64(x + 20, V128_REV2_64(b1)); V128_STORE64(x + 22, V128_REV2_64(b0));
            V128_VEC64 t;
            t = V128_LOAD64(x + 0); V128_STORE64(x + 0, V128_REV2_64(h3)); V128_STORE64(x + 30, V128_REV2_64(t));
            t = V128_LOAD64(x + 2); V128_STORE64(x + 2, V128_REV2_64(h2)); V128_STORE64(x + 28, V128_REV2_64(t));
            t = V128_LOAD64(x + 4); V128_STORE64(x + 4, V128_REV2_64(h1)); V128_STORE64(x + 26, V128_REV2_64(t));
            t = V128_LOAD64(x + 6); V128_STORE64(x + 6, V128_REV2_64(h0)); V128_STORE64(x + 24, V128_REV2_64(t));
            V128_VEC64 p0 = V128_LOAD64(x + 8),  p1 = V128_LOAD64(x + 10);
            V128_VEC64 p2 = V128_LOAD64(x + 12), p3 = V128_LOAD64(x + 14);
            V128_STORE64(x + 8,  V128_REV2_64(p3)); V128_STORE64(x + 10, V128_REV2_64(p2));
            V128_STORE64(x + 12, V128_REV2_64(p1)); V128_STORE64(x + 14, V128_REV2_64(p0));
        }
    }
}
#endif

#if TTSORT_MAX_STACK_BYTES >= 2048
static void V128_FN64(vmerge_transpose)(int64_t *tmp, int64_t *out, long long M, long long M_tot,
                                        long long rb, int down) {
    if (M == 8) {
        V128_VEC64 x0 = V128_LOAD64(tmp + 0),  x1 = V128_LOAD64(tmp + 2);
        V128_VEC64 x2 = V128_LOAD64(tmp + 4),  x3 = V128_LOAD64(tmp + 6);
        V128_VEC64 x4 = V128_LOAD64(tmp + 8),  x5 = V128_LOAD64(tmp + 10);
        V128_VEC64 x6 = V128_LOAD64(tmp + 12), x7 = V128_LOAD64(tmp + 14);
        V128_MM64(x0, x4); V128_MM64(x1, x5); V128_MM64(x2, x6); V128_MM64(x3, x7);
        V128_MM64(x0, x2); V128_MM64(x1, x3); V128_MM64(x4, x6); V128_MM64(x5, x7);
        V128_MM64(x0, x1); V128_MM64(x2, x3); V128_MM64(x4, x5); V128_MM64(x6, x7);
        if (!down) {
            V128_STORE64(out + 0 * M_tot + rb + 0, V128_ZIP1_64(x0, x1));
            V128_STORE64(out + 1 * M_tot + rb + 0, V128_ZIP2_64(x0, x1));
            V128_STORE64(out + 0 * M_tot + rb + 2, V128_ZIP1_64(x2, x3));
            V128_STORE64(out + 1 * M_tot + rb + 2, V128_ZIP2_64(x2, x3));
            V128_STORE64(out + 0 * M_tot + rb + 4, V128_ZIP1_64(x4, x5));
            V128_STORE64(out + 1 * M_tot + rb + 4, V128_ZIP2_64(x4, x5));
            V128_STORE64(out + 0 * M_tot + rb + 6, V128_ZIP1_64(x6, x7));
            V128_STORE64(out + 1 * M_tot + rb + 6, V128_ZIP2_64(x6, x7));
        } else {
            long long dr = M_tot - 2 - rb;
            V128_STORE64(out + 1 * M_tot + dr - 0, V128_REV2_64(V128_ZIP1_64(x0, x1)));
            V128_STORE64(out + 0 * M_tot + dr - 0, V128_REV2_64(V128_ZIP2_64(x0, x1)));
            V128_STORE64(out + 1 * M_tot + dr - 2, V128_REV2_64(V128_ZIP1_64(x2, x3)));
            V128_STORE64(out + 0 * M_tot + dr - 2, V128_REV2_64(V128_ZIP2_64(x2, x3)));
            V128_STORE64(out + 1 * M_tot + dr - 4, V128_REV2_64(V128_ZIP1_64(x4, x5)));
            V128_STORE64(out + 0 * M_tot + dr - 4, V128_REV2_64(V128_ZIP2_64(x4, x5)));
            V128_STORE64(out + 1 * M_tot + dr - 6, V128_REV2_64(V128_ZIP1_64(x6, x7)));
            V128_STORE64(out + 0 * M_tot + dr - 6, V128_REV2_64(V128_ZIP2_64(x6, x7)));
        }
        return;
    }
    if (M == 16) {
        V128_FN64(1stage_2)(tmp, 16, 0);
        V128_FN64(vmerge_transpose)(tmp, out, 8, M_tot, rb, down);
        V128_FN64(vmerge_transpose)(tmp + 16, out, 8, M_tot, rb + 8, down);
        return;
    }
    if (M == 32) {
        V128_FN64(2stage_4)(tmp, 16, 0);
        for (int i = 0; i < 4; i++)
            V128_FN64(vmerge_transpose)(tmp + 16 * i, out, 8, M_tot, rb + 8 * i, down);
        return;
    }
    long long P = M >> 3, p = P * 2;
    V128_FN64(3stage_8_up)(tmp, p, p);
    for (int i = 0; i < 8; i++)
        V128_FN64(vmerge_transpose)(tmp + p * i, out, P, M_tot, rb + P * i, down);
}

TTSORT_NOINLINE static void V128_FN64(r1_1st2)(const int64_t *src, int64_t *dst, long long M) {
    long long H = M >> 1, h = H * 2;
    for (long long i = 0; i < (H >> 1); i++) {
        long long o1 = i * 2, o2 = (H - 1 - i) * 2;
        V128_VEC64 a0 = V128_LOAD64(src + o1), b1 = V128_LOAD64(src + h + o2);
        V128_FN64(r1)(&a0, &b1);
        V128_VEC64 b0 = V128_LOAD64(src + o2), a1 = V128_LOAD64(src + h + o1);
        V128_FN64(r1)(&b0, &a1);
        V128_MM64(a0, a1); V128_MM64(b0, b1);
        V128_STORE64(dst + o1, a0); V128_STORE64(dst + h + o1, a1);
        V128_STORE64(dst + o2, b0); V128_STORE64(dst + h + o2, b1);
    }
}

TTSORT_NOINLINE static void V128_FN64(r1_2st4)(const int64_t *src, int64_t *dst, long long M) {
    long long Q = M >> 2, q = Q * 2;
    for (long long i = 0; i < (Q >> 1); i++) {
        long long o1 = i * 2, o2 = (Q - 1 - i) * 2;
        V128_VEC64 a0 = V128_LOAD64(src + 0 * q + o1), b3 = V128_LOAD64(src + 3 * q + o2);
        V128_FN64(r1)(&a0, &b3);
        V128_VEC64 a1 = V128_LOAD64(src + 1 * q + o1), b2 = V128_LOAD64(src + 2 * q + o2);
        V128_FN64(r1)(&a1, &b2);
        V128_VEC64 b0 = V128_LOAD64(src + 0 * q + o2), a3 = V128_LOAD64(src + 3 * q + o1);
        V128_FN64(r1)(&b0, &a3);
        V128_VEC64 b1 = V128_LOAD64(src + 1 * q + o2), a2 = V128_LOAD64(src + 2 * q + o1);
        V128_FN64(r1)(&b1, &a2);
        V128_MM64(a0, a2); V128_MM64(a1, a3); V128_MM64(a0, a1); V128_MM64(a2, a3);
        V128_STORE64(dst + 0 * q + o1, a0); V128_STORE64(dst + 1 * q + o1, a1);
        V128_STORE64(dst + 2 * q + o1, a2); V128_STORE64(dst + 3 * q + o1, a3);
        V128_MM64(b0, b2); V128_MM64(b1, b3); V128_MM64(b0, b1); V128_MM64(b2, b3);
        V128_STORE64(dst + 0 * q + o2, b0); V128_STORE64(dst + 1 * q + o2, b1);
        V128_STORE64(dst + 2 * q + o2, b2); V128_STORE64(dst + 3 * q + o2, b3);
    }
}

TTSORT_NOINLINE static void V128_FN64(r1_3st8)(const int64_t *src, int64_t *dst, long long M) {
    long long P = M >> 3, p = P * 2;
    for (long long i = 0; i < (P >> 1); i++) {
        long long o1 = i * 2, o2 = (P - 1 - i) * 2;
        V128_VEC64 a0 = V128_LOAD64(src + 0 * p + o1), b7 = V128_LOAD64(src + 7 * p + o2);
        V128_FN64(r1)(&a0, &b7); V128_STORE64(dst + 7 * p + o2, b7);
        V128_VEC64 a1 = V128_LOAD64(src + 1 * p + o1), b6 = V128_LOAD64(src + 6 * p + o2);
        V128_FN64(r1)(&a1, &b6); V128_STORE64(dst + 6 * p + o2, b6);
        V128_VEC64 a2 = V128_LOAD64(src + 2 * p + o1), b5 = V128_LOAD64(src + 5 * p + o2);
        V128_FN64(r1)(&a2, &b5); V128_STORE64(dst + 5 * p + o2, b5);
        V128_VEC64 a3 = V128_LOAD64(src + 3 * p + o1), b4 = V128_LOAD64(src + 4 * p + o2);
        V128_FN64(r1)(&a3, &b4); V128_STORE64(dst + 4 * p + o2, b4);
        V128_VEC64 b0 = V128_LOAD64(src + 0 * p + o2), a7 = V128_LOAD64(src + 7 * p + o1);
        V128_FN64(r1)(&b0, &a7); V128_STORE64(dst + 0 * p + o2, b0);
        V128_VEC64 b1 = V128_LOAD64(src + 1 * p + o2), a6 = V128_LOAD64(src + 6 * p + o1);
        V128_FN64(r1)(&b1, &a6); V128_STORE64(dst + 1 * p + o2, b1);
        V128_VEC64 b2 = V128_LOAD64(src + 2 * p + o2), a5 = V128_LOAD64(src + 5 * p + o1);
        V128_FN64(r1)(&b2, &a5); V128_STORE64(dst + 2 * p + o2, b2);
        V128_VEC64 b3 = V128_LOAD64(src + 3 * p + o2), a4 = V128_LOAD64(src + 4 * p + o1);
        V128_FN64(r1)(&b3, &a4); V128_STORE64(dst + 3 * p + o2, b3);
        V128_MM64(a0, a4); V128_MM64(a1, a5); V128_MM64(a2, a6); V128_MM64(a3, a7);
        V128_MM64(a0, a2); V128_MM64(a1, a3); V128_MM64(a4, a6); V128_MM64(a5, a7);
        V128_MM64(a0, a1); V128_MM64(a2, a3); V128_MM64(a4, a5); V128_MM64(a6, a7);
        V128_STORE64(dst + 0 * p + o1, a0); V128_STORE64(dst + 1 * p + o1, a1);
        V128_STORE64(dst + 2 * p + o1, a2); V128_STORE64(dst + 3 * p + o1, a3);
        V128_STORE64(dst + 4 * p + o1, a4); V128_STORE64(dst + 5 * p + o1, a5);
        V128_STORE64(dst + 6 * p + o1, a6); V128_STORE64(dst + 7 * p + o1, a7);
        b0 = V128_LOAD64(dst + 0 * p + o2); b1 = V128_LOAD64(dst + 1 * p + o2);
        b2 = V128_LOAD64(dst + 2 * p + o2); b3 = V128_LOAD64(dst + 3 * p + o2);
        b4 = V128_LOAD64(dst + 4 * p + o2); b5 = V128_LOAD64(dst + 5 * p + o2);
        b6 = V128_LOAD64(dst + 6 * p + o2); b7 = V128_LOAD64(dst + 7 * p + o2);
        V128_MM64(b0, b4); V128_MM64(b1, b5); V128_MM64(b2, b6); V128_MM64(b3, b7);
        V128_MM64(b0, b2); V128_MM64(b1, b3); V128_MM64(b4, b6); V128_MM64(b5, b7);
        V128_MM64(b0, b1); V128_MM64(b2, b3); V128_MM64(b4, b5); V128_MM64(b6, b7);
        V128_STORE64(dst + 0 * p + o2, b0); V128_STORE64(dst + 1 * p + o2, b1);
        V128_STORE64(dst + 2 * p + o2, b2); V128_STORE64(dst + 3 * p + o2, b3);
        V128_STORE64(dst + 4 * p + o2, b4); V128_STORE64(dst + 5 * p + o2, b5);
        V128_STORE64(dst + 6 * p + o2, b6); V128_STORE64(dst + 7 * p + o2, b7);
    }
}

static void V128_FN64(vpm_finish_buf)(int64_t *x, int64_t *tmp, long long M, int down) {
    V128_FN64(vpm_vsort)(x, M);
    int ctz = ttsort_ctz64((uint64_t)M);
    int mod3 = ctz - 3 * ((ctz * 43) >> 7);
    if (M >= 16 && mod3 == 1) {
        long long H = M >> 1, h = H * 2;
        V128_FN64(r1_1st2)(x, tmp, M);
        V128_FN64(vmerge_transpose)(tmp, x, H, M, 0, down);
        V128_FN64(vmerge_transpose)(tmp + h, x, H, M, H, down);
        return;
    }
    if (M >= 32 && mod3 == 2) {
        long long Q = M >> 2, q = Q * 2;
        V128_FN64(r1_2st4)(x, tmp, M);
        for (int i = 0; i < 4; i++)
            V128_FN64(vmerge_transpose)(tmp + q * i, x, Q, M, Q * i, down);
        return;
    }
    if (M >= 64) {
        long long P = M >> 3, p = P * 2;
        V128_FN64(r1_3st8)(x, tmp, M);
        for (int i = 0; i < 8; i++)
            V128_FN64(vmerge_transpose)(tmp + p * i, x, P, M, P * i, down);
        return;
    }
    for (long long k = 0; k < (M >> 1); k++) {
        V128_VEC64 vk = V128_LOAD64(x + 2 * k), vm = V128_LOAD64(x + 2 * (M - 1 - k));
        V128_FN64(r1)(&vk, &vm);
        V128_STORE64(tmp + 2 * k, vk); V128_STORE64(tmp + 2 * (M - 1 - k), vm);
    }
    V128_FN64(vmerge_transpose)(tmp, x, M, M, 0, down);
}

TTSORT_NOINLINE static void V128_FN64(vpm_leaf_small)(int64_t *x, long long n, int down) {
    TTSORT_ALIGN64 int64_t tmp[256];
    V128_FN64(vpm_finish_buf)(x, tmp, n >> 1, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 16384
TTSORT_NOINLINE static void V128_FN64(vpm_leaf_l1)(int64_t *x, long long n, int down) {
    TTSORT_ALIGN64 int64_t tmp[2048];
    V128_FN64(vpm_finish_buf)(x, tmp, n >> 1, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#if !defined(TTSORT_NO_MALLOC) && TTSORT_MAX_STACK_BYTES >= 2048
TTSORT_NOINLINE static int V128_FN64(vpm_leaf_l2)(int64_t *x, long long n, int down) {
    int64_t *tmp = (int64_t *)ttsort_alloc(n, sizeof(int64_t));
    if (!tmp) return 0;
    V128_FN64(vpm_finish_buf)(x, tmp, n >> 1, down);
    ttsort_free_zero(tmp, (size_t)n * sizeof(int64_t));
    return 1;
}
#endif

#define V128_V_FINISH_PAIR64(a, b, down) do { \
    V128_VEC64 v128_u0 = V128_ZIP1_64((a), (b)), v128_u1 = V128_ZIP2_64((a), (b)); \
    if (!(down)) { V128_MM64(v128_u0, v128_u1); } else { V128_MM64(v128_u1, v128_u0); } \
    (a) = V128_ZIP1_64(v128_u0, v128_u1); \
    (b) = V128_ZIP2_64(v128_u0, v128_u1); \
} while (0)

TTSORT_NOINLINE static void V128_FN64(V_4)(int64_t *x, int down) {
    V128_VEC64 v0 = V128_LOAD64(x), v1 = V128_LOAD64(x + 2);
    if (!down) { V128_MM64(v0, v1); V128_V_FINISH_PAIR64(v0, v1, 0); }
    else       { V128_MM64(v1, v0); V128_V_FINISH_PAIR64(v0, v1, 1); }
    V128_STORE64(x, v0); V128_STORE64(x + 2, v1);
}

TTSORT_NOINLINE static void V128_FN64(V_8)(int64_t *x, int down) {
    V128_VEC64 v0 = V128_LOAD64(x + 0), v1 = V128_LOAD64(x + 2);
    V128_VEC64 v2 = V128_LOAD64(x + 4), v3 = V128_LOAD64(x + 6);
    if (!down) {
        V128_MM64(v0, v2); V128_MM64(v1, v3); V128_MM64(v0, v1); V128_MM64(v2, v3);
        V128_V_FINISH_PAIR64(v0, v1, 0); V128_V_FINISH_PAIR64(v2, v3, 0);
    } else {
        V128_MM64(v2, v0); V128_MM64(v3, v1); V128_MM64(v1, v0); V128_MM64(v3, v2);
        V128_V_FINISH_PAIR64(v0, v1, 1); V128_V_FINISH_PAIR64(v2, v3, 1);
    }
    V128_STORE64(x + 0, v0); V128_STORE64(x + 2, v1);
    V128_STORE64(x + 4, v2); V128_STORE64(x + 6, v3);
}

TTSORT_NOINLINE static void V128_FN64(V_16)(int64_t *x, int down) {
    V128_VEC64 v0 = V128_LOAD64(x + 0),  v1 = V128_LOAD64(x + 2);
    V128_VEC64 v2 = V128_LOAD64(x + 4),  v3 = V128_LOAD64(x + 6);
    V128_VEC64 v4 = V128_LOAD64(x + 8),  v5 = V128_LOAD64(x + 10);
    V128_VEC64 v6 = V128_LOAD64(x + 12), v7 = V128_LOAD64(x + 14);
    if (!down) {
        V128_MM64(v0, v4); V128_MM64(v1, v5); V128_MM64(v2, v6); V128_MM64(v3, v7);
        V128_MM64(v0, v2); V128_MM64(v1, v3); V128_MM64(v4, v6); V128_MM64(v5, v7);
        V128_MM64(v0, v1); V128_MM64(v2, v3); V128_MM64(v4, v5); V128_MM64(v6, v7);
        V128_V_FINISH_PAIR64(v0, v1, 0); V128_V_FINISH_PAIR64(v2, v3, 0);
        V128_V_FINISH_PAIR64(v4, v5, 0); V128_V_FINISH_PAIR64(v6, v7, 0);
    } else {
        V128_MM64(v4, v0); V128_MM64(v5, v1); V128_MM64(v6, v2); V128_MM64(v7, v3);
        V128_MM64(v2, v0); V128_MM64(v3, v1); V128_MM64(v6, v4); V128_MM64(v7, v5);
        V128_MM64(v1, v0); V128_MM64(v3, v2); V128_MM64(v5, v4); V128_MM64(v7, v6);
        V128_V_FINISH_PAIR64(v0, v1, 1); V128_V_FINISH_PAIR64(v2, v3, 1);
        V128_V_FINISH_PAIR64(v4, v5, 1); V128_V_FINISH_PAIR64(v6, v7, 1);
    }
    V128_STORE64(x + 0,  v0); V128_STORE64(x + 2,  v1);
    V128_STORE64(x + 4,  v2); V128_STORE64(x + 6,  v3);
    V128_STORE64(x + 8,  v4); V128_STORE64(x + 10, v5);
    V128_STORE64(x + 12, v6); V128_STORE64(x + 14, v7);
}
#undef V128_V_FINISH_PAIR64

static void V128_FN64(V_pow2)(int64_t *x, long long n, int down) {
    if (n <= 1) return;
    if (n == 2)  { if (!down) V128_SCALAR_MM64(x[0], x[1]); else V128_SCALAR_MM64(x[1], x[0]); return; }
    if (n == 4)  { V128_FN64(V_4)(x, down); return; }
    if (n == 8)  { V128_FN64(V_8)(x, down); return; }
    if (n == 16) { V128_FN64(V_16)(x, down); return; }
    if (n == 32) { V128_FN64(1stage_2)(x, 16, down); V128_FN64(V_16)(x, down); V128_FN64(V_16)(x + 16, down); return; }
    if (n == 64) { V128_FN64(2stage_4)(x, 16, down); for (int i = 0; i < 4; i++) V128_FN64(V_16)(x + 16 * i, down); return; }
    if (n >= 16384) {
        long long p = n >> 2;
        V128_FN64(2stage_4)(x, p, down);
        for (int i = 0; i < 4; i++) V128_FN64(V_pow2)(x + p * i, p, down);
        return;
    }
    long long p = n >> 3;
    if (!down) V128_FN64(3stage_8_up)(x, p, p); else V128_FN64(3stage_8_down)(x, p);
    for (int i = 0; i < 8; i++) V128_FN64(V_pow2)(x + p * i, p, down);
}

static void V128_FN64(sort_pow2)(int64_t *x, long long n, int down) {
    if (n <= 1) return;
    if (n == 2)  { if (!down) V128_SCALAR_MM64(x[0], x[1]); else V128_SCALAR_MM64(x[1], x[0]); return; }
    if (n == 4)  { V128_FN64(sort_4)(x, down); return; }
    if (n == 8)  { V128_FN64(sort_8)(x, down); return; }
    if (n == 16) { V128_FN64(sort_16)(x, down); return; }
#ifdef V128_REGS_32
    if (n == 32) { V128_FN64(sort_32)(x, down); return; }
#elif TTSORT_MAX_STACK_BYTES >= 2048
    if (n == 32) { V128_FN64(sort_32)(x, down); return; }
#else
    if (n == 32) {
        V128_FN64(sort_16)(x, !down);
        V128_FN64(sort_16)(x + 16, down);
        V128_FN64(V_pow2)(x, 32, down);
        return;
    }
#endif
#if TTSORT_MAX_STACK_BYTES >= 2048
    if (n <= 256) { V128_FN64(vpm_leaf_small)(x, n, down); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 16384
    if (n <= 2048) { V128_FN64(vpm_leaf_l1)(x, n, down); return; }
#endif
#if !defined(TTSORT_NO_MALLOC) && TTSORT_MAX_STACK_BYTES >= 2048
    if (n <= 131072 && V128_FN64(vpm_leaf_l2)(x, n, down)) return;
#endif
    long long h = n >> 1;
    V128_FN64(sort_pow2)(x, h, !down);
    V128_FN64(sort_pow2)(x + h, h, down);
    V128_FN64(V_pow2)(x, n, down);
}

#if TTSORT_MAX_STACK_BYTES >= 4096
static inline void V128_FN64(pad_in)(int64_t *buf, const int64_t *x, long long n, long long cap) {
    V128_VEC64 inf = V128_SET1_64(INT64_MAX);
    long long k = n & ~1LL;
    for (long long i = 0; i < k; i += 2) V128_STORE64(buf + i, V128_LOAD64(x + i));
    if (k < n) {
        V128_STORE64(buf + k, V128_TAIL_LOAD64(x + k, 1));
        k += 2;
    }
    for (long long i = k; i < cap; i += 2) V128_STORE64(buf + i, inf);
}

static inline void V128_FN64(pad_out)(int64_t *x, const int64_t *buf, long long n) {
    for (long long i = 0; i + 2 < n; i += 2) V128_STORE64(x + i, V128_LOAD64(buf + i));
    V128_STORE64(x + n - 2, V128_LOAD64(buf + n - 2));
}

TTSORT_NOINLINE static void V128_FN64(sort_pad)(int64_t *x, long long n, long long cap) {
    TTSORT_ALIGN64 int64_t buf[512];
    V128_FN64(pad_in)(buf, x, n, cap);
    V128_FN64(sort_pow2)(buf, cap, 0);
    V128_FN64(pad_out)(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif

#define PUB_PFX           V128_PFX64
#define PUB_B             V128_B
#define PUB_BITS          64
#define PUB_VEC           V128_VEC64
#define PUB_LANES         2
#define PUB_LOAD          V128_LOAD64
#define PUB_STORE         V128_STORE64
#define PUB_SET1          V128_SET1_64
#define PUB_XOR           V128_XOR64
#define PUB_FLOAT_FLIP    V128_FLOAT_FLIP64
#define PUB_DOWN_POW2_MIN 2
#define PUB_Q_INIT        4
#define PUB_3Q2_MIN_Q     8
#define PUB_3Q4_MIN_N     256
#define PUB_SORT_POW2     V128_FN64(sort_pow2)
#define PUB_V_POW2        V128_FN64(V_pow2)
#define PUB_3STAGE_6_UP   V128_FN64(3stage_6_up)
#define PUB_3STAGE_6_DOWN V128_FN64(3stage_6_down)
#define PUB_V_SORT        V128_FN64(V_sort)
#define PUB_REVERSE       V128_FN64(reverse)
#include "ttsort_pub_sort.inc"

void V128_PUB(int64)(int64_t *x, long long n) {
    if (n <= 1) return;
    if (!(n & (n - 1))) {
        switch (n) {
            case 2: ttsort_sort_small64(x, 2); return;
            case 4: V128_FN64(sort_4)(x, 0); return;
            case 8: V128_FN64(sort_8)(x, 0); return;
            case 16: V128_FN64(sort_16)(x, 0); return;
#if defined(V128_REGS_32) || TTSORT_MAX_STACK_BYTES >= 2048
            case 32: V128_FN64(sort_32)(x, 0); return;
#endif
            default: V128_FN64(sort_pow2)(x, n, 0); return;
        }
    }
    if (n <= 7) { ttsort_sort_small64(x, n); return; }
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n < 16)              { V128_FN64(sort_pad)(x, n, 16); return; }
    if (n < 32)              { V128_FN64(sort_pad)(x, n, 32); return; }
    if (n >= 49 && n < 64)   { V128_FN64(sort_pad)(x, n, 64); return; }
    if (n >= 97 && n < 128)  { V128_FN64(sort_pad)(x, n, 128); return; }
    if (n >= 193 && n < 256) { V128_FN64(sort_pad)(x, n, 256); return; }
    if (n >= 385 && n < 512) { V128_FN64(sort_pad)(x, n, 512); return; }
#endif
    V128_FN64(sort_tail)(x, n);
}

#ifndef TTSORT_SUPERCOP_ONLY

/* ==================== Vertical streaming top-k ==================== */

static inline void V128_FN32(sort_pow2_asc_tk)(int32_t *p, long long n)  { V128_FN32(sort_pow2)(p, n, 0); }
static inline void V128_FN32(sort_pow2_desc_tk)(int32_t *p, long long n) { V128_FN32(sort_pow2)(p, n, 1); }
static inline void V128_FN32(merge_pow2_asc_tk)(int32_t *p, long long n) { V128_FN32(V_pow2)(p, n, 0); }

#define TOPK_PFX            V128_PFX32
#define TOPK_TY             int32_t
#define TOPK_UTY            uint32_t
#define TOPK_FLOAT_TY       float
#define TOPK_FLOAT_FLIP     V128_FLOAT_FLIP32
#define TOPK_SCALAR_FLIP    ttsort_flip_f32_u32
#define TOPK_VEC            V128_VEC32
#define TOPK_LANES          4
#define TOPK_MAX            INT32_MAX
#define TOPK_LOAD           V128_LOAD32
#define TOPK_STORE          V128_STORE32
#define TOPK_SET1           V128_SET1_32
#define TOPK_XOR            V128_XOR32
#define TOPK_MM             V128_MM32
#define TOPK_VMIN           V128_MIN32
#define TOPK_SCALAR_MM      ttsort_ct_minmax32
#define TOPK_SORT_FULL      V128_PUB(int32)
#define TOPK_SORT_POW2_ASC  V128_FN32(sort_pow2_asc_tk)
#define TOPK_SORT_POW2_DESC V128_FN32(sort_pow2_desc_tk)
#define TOPK_MERGE_POW2_ASC V128_FN32(merge_pow2_asc_tk)
#define TOPK_MERGE_MIN(acc, blk, B) \
    for (long long tt_i = 0; tt_i < (B); tt_i += 4) { \
        V128_VEC32 tt_a = V128_LOAD32((acc) + tt_i), tt_b = V128_LOAD32((blk) + tt_i); \
        V128_MIN32(tt_a, tt_b); \
        V128_STORE32((acc) + tt_i, tt_a); \
    }
#if TTSORT_MAX_STACK_BYTES >= 8192
#define TOPK_STACK_MAX_B    512
#elif TTSORT_MAX_STACK_BYTES >= 4096
#define TOPK_STACK_MAX_B    256
#else
#define TOPK_STACK_MAX_B    64
#endif
#define TOPK_PUB_SMALL      V128_PUB(int32_topk)
#define TOPK_PUB_LARGE      V128_PUB(int32_topk_largest)
#define TOPK_PUB_U_SMALL    V128_PUB(uint32_topk)
#define TOPK_PUB_U_LARGE    V128_PUB(uint32_topk_largest)
#define TOPK_PUB_F_SMALL    V128_PUB(float32_topk)
#define TOPK_PUB_F_LARGE    V128_PUB(float32_topk_largest)
#define TOPK_MASK_ZERO      0u
#define TOPK_MASK_ONES      0xFFFFFFFFu
#define TOPK_MASK_SIGN      0x80000000u
#define TOPK_MASK_SIGN_INV  0x7FFFFFFFu
#ifdef V128_REGS_32
#define TOPK_REGS_32
#endif
#include "ttsort_topk_vec.inc"

static inline void V128_FN64(sort_pow2_asc_tk)(int64_t *p, long long n)  { V128_FN64(sort_pow2)(p, n, 0); }
static inline void V128_FN64(sort_pow2_desc_tk)(int64_t *p, long long n) { V128_FN64(sort_pow2)(p, n, 1); }
static inline void V128_FN64(merge_pow2_asc_tk)(int64_t *p, long long n) { V128_FN64(V_pow2)(p, n, 0); }

#define TOPK_PFX            V128_PFX64
#define TOPK_TY             int64_t
#define TOPK_UTY            uint64_t
#define TOPK_FLOAT_TY       double
#define TOPK_FLOAT_FLIP     V128_FLOAT_FLIP64
#define TOPK_SCALAR_FLIP    ttsort_flip_f64_u64
#define TOPK_VEC            V128_VEC64
#define TOPK_LANES          2
#define TOPK_MAX            INT64_MAX
#define TOPK_LOAD           V128_LOAD64
#define TOPK_STORE          V128_STORE64
#define TOPK_SET1           V128_SET1_64
#define TOPK_XOR            V128_XOR64
#define TOPK_MM             V128_MM64
#define TOPK_VMIN           V128_MIN64
#define TOPK_SCALAR_MM      ttsort_ct_minmax64
#define TOPK_SORT_FULL      V128_PUB(int64)
#define TOPK_SORT_POW2_ASC  V128_FN64(sort_pow2_asc_tk)
#define TOPK_SORT_POW2_DESC V128_FN64(sort_pow2_desc_tk)
#define TOPK_MERGE_POW2_ASC V128_FN64(merge_pow2_asc_tk)
#define TOPK_MERGE_MIN(acc, blk, B) \
    for (long long tt_i = 0; tt_i < (B); tt_i += 2) { \
        V128_VEC64 tt_a = V128_LOAD64((acc) + tt_i), tt_b = V128_LOAD64((blk) + tt_i); \
        V128_MIN64(tt_a, tt_b); \
        V128_STORE64((acc) + tt_i, tt_a); \
    }
#if TTSORT_MAX_STACK_BYTES >= 8192
#define TOPK_STACK_MAX_B    256
#elif TTSORT_MAX_STACK_BYTES >= 4096
#define TOPK_STACK_MAX_B    128
#else
#define TOPK_STACK_MAX_B    32
#endif
#define TOPK_PUB_SMALL      V128_PUB(int64_topk)
#define TOPK_PUB_LARGE      V128_PUB(int64_topk_largest)
#define TOPK_PUB_U_SMALL    V128_PUB(uint64_topk)
#define TOPK_PUB_U_LARGE    V128_PUB(uint64_topk_largest)
#define TOPK_PUB_F_SMALL    V128_PUB(float64_topk)
#define TOPK_PUB_F_LARGE    V128_PUB(float64_topk_largest)
#define TOPK_MASK_ZERO      0ULL
#define TOPK_MASK_ONES      0xFFFFFFFFFFFFFFFFULL
#define TOPK_MASK_SIGN      0x8000000000000000ULL
#define TOPK_MASK_SIGN_INV  0x7FFFFFFFFFFFFFFFULL
#ifdef V128_REGS_32
#define TOPK_REGS_32
#endif
#ifdef V128_PREFER_2X_K4_64
#define TOPK_PREFER_2X_K4
#endif
#include "ttsort_topk_vec.inc"

#if !defined(TTSORT_NO_MALLOC) && TTSORT_MAX_STACK_BYTES >= 2048
#if TTSORT_MAX_STACK_BYTES >= 16384
#define V128_NOALLOC_MAX_N 2048
#else
#define V128_NOALLOC_MAX_N 256
#endif

static void V128_FN64(sort_pow2_noalloc)(int64_t *x, long long n, int down) {
    if (n <= V128_NOALLOC_MAX_N) { V128_FN64(sort_pow2)(x, n, down); return; }
    long long h = n >> 1;
    V128_FN64(sort_pow2_noalloc)(x, h, !down);
    V128_FN64(sort_pow2_noalloc)(x + h, h, down);
    V128_FN64(V_pow2)(x, n, down);
}

static void V128_FN64(sort_int64_noalloc)(int64_t *x, long long n) {
    if (n <= V128_NOALLOC_MAX_N) { V128_PUB(int64)(x, n); return; }
    if (!(n & (n - 1))) { V128_FN64(sort_pow2_noalloc)(x, n, 0); return; }
    long long q = 4;
    while (q < n - q) q <<= 1;
    V128_FN64(sort_pow2_noalloc)(x, q, 1);
    V128_FN64(sort_int64_noalloc)(x + q, n - q);
    V128_FN64(V_sort)(x, q, n);
}

#define V128_KV_SORT_INT64 V128_FN64(sort_int64_noalloc)
#else
#define V128_KV_SORT_INT64 V128_PUB(int64)
#endif

/* Native SIMD aux templates (e.g. NEON); pure-scalar backends share portable slots in dispatch. */
#if V128_AUX_BACKEND != 1
#define CMP_PFX       V128_B
#define CMP_BACKEND   V128_AUX_BACKEND
#include "ttsort_compact.inc"

#define SEL_PFX       V128_B
#define SEL_BACKEND   V128_AUX_BACKEND
#include "ttsort_select.inc"

#define KV_PFX        V128_B
#define KV_BACKEND    V128_AUX_BACKEND
#define KV_SORT_INT64 V128_KV_SORT_INT64
#include "ttsort_kv.inc"

#define S16_PFX       V128_B
#define S16_BACKEND   V128_AUX_BACKEND
#include "ttsort_16.inc"

#define S128_PFX      V128_B
#define S128_BACKEND  V128_AUX_BACKEND
#include "ttsort_128.inc"
#else
/* Only emit 32+32 packed topk_kv/argtopk (uses this backend's SIMD int64 sort). */
#define KV_PFX        V128_B
#define KV_BACKEND    1
#define KV_SORT_INT64 V128_KV_SORT_INT64
#define KV_PK32_ONLY  1
#include "ttsort_kv.inc"
#endif

#endif /* TTSORT_SUPERCOP_ONLY */

#undef V128_CAT2
#undef V128_CAT
#undef V128_FN32
#undef V128_FN64
#undef V128_PUB
#undef V128_SCALAR_MM32
#undef V128_SCALAR_MM64
#undef V128_V_FINISH_PAIR
#undef V128_TRANSPOSE4
#undef V128_B
#undef V128_PFX32
#undef V128_PFX32F
#undef V128_PFX64
#undef V128_PFX64F
#undef V128_VEC
#undef V128_VEC32
#undef V128_VEC64
#undef V128_LOAD32
#undef V128_STORE32
#undef V128_LOAD64
#undef V128_STORE64
#undef V128_SET1_32
#undef V128_SET1_64
#undef V128_XOR
#undef V128_XOR32
#undef V128_XOR64
#undef V128_NOT32
#undef V128_MM32
#undef V128_MM64
#undef V128_MIN32
#undef V128_MIN64
#undef V128_REV4_32
#undef V128_REV2_64
#undef V128_SWAP_PAIRS32
#undef V128_SWAP_HALVES32
#undef V128_TRN1_32
#undef V128_TRN2_32
#undef V128_ZIP1_32
#undef V128_ZIP2_32
#undef V128_ZIP1_64
#undef V128_ZIP2_64
#undef V128_ZIP1_64_32
#undef V128_ZIP2_64_32
#undef V128_EXT32
#undef V128_GET_LANE32
#undef V128_SET_LANE32
#undef V128_TAIL_LOAD32
#undef V128_TAIL_STORE32
#undef V128_TAIL_LOAD64
#undef V128_TAIL_STORE64
#undef V128_LOAD_TAIL32
#undef V128_STORE_TAIL32
#undef V128_FLOAT_FLIP32
#undef V128_FLOAT_FLIP64
#undef V128_AUX_BACKEND
#undef V128_REGS_32
#undef V128_PREFER_2X_K4_64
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
#undef VPM_BLK_MIN_STRIDE
#undef VPM_NO_VMERGE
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
#undef LM_SMALL_V_DECLS
#undef LM_SMALL_V_HOOK
#undef TOPK_PFX
#undef TOPK_TY
#undef TOPK_UTY
#undef TOPK_VEC
#undef V128_AINLINE
#undef TOPK_LANES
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
#undef KV_PK32_ONLY
#undef TOPK_MASK_ZERO
#undef TOPK_MASK_ONES
#undef TOPK_MASK_SIGN
#undef TOPK_MASK_SIGN_INV
#undef TOPK_FLOAT_TY
#undef TOPK_FLOAT_FLIP
#undef TOPK_SCALAR_FLIP
#undef TOPK_REGS_32
#undef TOPK_PREFER_2X_K4
#undef CMP_PFX
#undef CMP_BACKEND
#undef SEL_PFX
#undef SEL_BACKEND
#undef KV_PFX
#undef KV_BACKEND
#undef KV_SORT_INT64
#undef V128_NOALLOC_MAX_N
#undef V128_KV_SORT_INT64
#undef S16_PFX
#undef S16_BACKEND
#undef S128_PFX
#undef S128_BACKEND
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
#undef PUB_3Q2_MIN_Q
#undef PUB_3Q4_MIN_N
#undef PUB_SORT_POW2
#undef PUB_V_POW2
#undef PUB_3STAGE_6_UP
#undef PUB_3STAGE_6_DOWN
#undef PUB_V_SORT
#undef PUB_REVERSE
#undef V128_SPLIT_EO32
#undef V128_R1_32
#undef V128_R1_64
