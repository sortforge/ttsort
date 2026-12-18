/*
 * Parameterized 128-bit SIMD 64-bit sorting engine (int64x2, native uint64x2,
 * or fused sign-bit XOR uint64x2).
 *
 * Included by ttsort_vec128.inc.
 */

#define V64_CAT2(a, b) a##_##b
#define V64_CAT(a, b)  V64_CAT2(a, b)
#define V64_FN(name)   V64_CAT(V64_PFX, name)
#define V64_PUB(name)  V64_CAT(ttsort, V64_CAT(V64_B, name))
#ifdef V64_NATIVE_UINT
#define V64_PUB_SORT   V64_PUB(uint64)
#else
#define V64_PUB_SORT   V64_PUB(int64)
#endif
#define V64_SIGN_U64   0x8000000000000000ULL
#define V64_SMM(a, b)  V64_SCALAR_MM(&(a), &(b))
#if defined(__GNUC__) || defined(__clang__)
#define V64_BARRIER() __asm__ volatile("" ::: "memory")
#else
#define V64_BARRIER() ((void)0)
#endif

#define VPM_PFX     V64_PFX
#define VPM_TY      V64_TY
#define VPM_VEC     V64_VEC
#define VPM_LOAD    V64_LOAD
#define VPM_STORE   V64_STORE
#define VPM_MM      V64_MM
#define VPM_REV     V64_REV2
#define VPM_LANES   2
#define VPM_EMIT_3X 1
#define VPM_NO_VMERGE         1
#ifdef V64_REGS_32
#define VPM_REGS_32 1
#endif
#if TTSORT_MAX_STACK_BYTES < 2048
#define VPM_REVERSE_ONLY 1
#endif
#ifdef V64_EMIT_FUSED_U64
#define VPM_EMIT_XOR_IN      1
#define VPM_XOR              V64_XOR
#define VPM_SIGN_VEC         V64_SET1((int64_t)0x8000000000000000ULL)
#define VPM_EMIT_REVERSE_XOR 1
#define VPM_SIGN_SCALAR      0x8000000000000000ULL
#endif
#ifdef V64_SKIP_SIGNED_PUB
#define VPM_NO_REVERSE       1
#endif
#include "ttsort_vpm.inc"

#define LM_PFX           V64_PFX
#define LM_TY            V64_TY
#define LM_VEC           V64_VEC
#define LM_LOAD          V64_LOAD
#define LM_STORE         V64_STORE
#define LM_MM            V64_MM
#define LM_SCALAR_MM     V64_SCALAR_MM
#define LM_TAIL_LOAD     V64_TAIL_LOAD
#define LM_TAIL_STORE    V64_TAIL_STORE
#define LM_LANES         2
#ifdef V64_REGS_32
#define LM_MIN_Q         16
#else
#define LM_MIN_Q         8
#endif
#if TTSORT_MAX_STACK_BYTES >= 2048
#define LM_EMIT_1STAGE_2 1
#endif
#ifdef V64_EMIT_FUSED_U64
#define LM_EMIT_XOR_OUT  1
#define LM_SIGN_SCALAR   0x8000000000000000ULL
#endif
#include "ttsort_merge.inc"

V128_AINLINE V64_VEC V64_FN(V_2_reg)(V64_VEC v) {
    V64_VEC lo = v, hi = V64_REV2(v);
    V64_MM(lo, hi);
    return V64_ZIP1(lo, V64_REV2(hi));
}

V128_AINLINE void V64_FN(r1)(V64_VEC *vk, V64_VEC *vm) {
#ifdef V64_R1
    V64_R1(vk, vm);
#else
    V64_VEC lo = *vk, hi = V64_REV2(*vm);
    V64_MM(lo, hi);
    *vk = V64_ZIP1(lo, V64_REV2(hi));
    *vm = V64_REV2(V64_ZIP1(hi, V64_REV2(lo)));
#endif
}

#define V64_SORT4_BODY(LD, XO) do { \
    V64_VEC v0 = LD(x), v1 = LD(x + 2); \
    V64_MM(v0, v1); \
    V64_FN(r1)(&v0, &v1); V64_MM(v0, v1); \
    V64_VEC o0 = XO(V64_ZIP1(v0, v1)), o1 = XO(V64_ZIP2(v0, v1)); \
    if (!down) { V64_STORE(x, o0); V64_STORE(x + 2, o1); } \
    else       { V64_STORE(x, V64_REV2(o1)); V64_STORE(x + 2, V64_REV2(o0)); } \
} while (0)

#define V64_SORT8_BODY(LD, XO) do { \
    V64_VEC v0 = LD(x + 0), v1 = LD(x + 2); \
    V64_VEC v2 = LD(x + 4), v3 = LD(x + 6); \
    V64_MM(v0, v1); V64_MM(v2, v3); V64_MM(v0, v2); V64_MM(v1, v3); V64_MM(v1, v2); \
    V64_FN(r1)(&v0, &v3); V64_FN(r1)(&v1, &v2); \
    V64_MM(v0, v2); V64_MM(v1, v3); V64_MM(v0, v1); V64_MM(v2, v3); \
    V64_VEC a0 = XO(V64_ZIP1(v0, v1)), a1 = XO(V64_ZIP2(v0, v1)); \
    V64_VEC b0 = XO(V64_ZIP1(v2, v3)), b1 = XO(V64_ZIP2(v2, v3)); \
    if (!down) { \
        V64_STORE(x + 0, a0); V64_STORE(x + 2, b0); \
        V64_STORE(x + 4, a1); V64_STORE(x + 6, b1); \
    } else { \
        V64_STORE(x + 0, V64_REV2(b1)); V64_STORE(x + 2, V64_REV2(a1)); \
        V64_STORE(x + 4, V64_REV2(b0)); V64_STORE(x + 6, V64_REV2(a0)); \
    } \
} while (0)

#define V64_SORT16_BODY(LD, XO) do { \
    V64_VEC v0 = LD(x + 0),  v1 = LD(x + 2); \
    V64_VEC v2 = LD(x + 4),  v3 = LD(x + 6); \
    V64_VEC v4 = LD(x + 8),  v5 = LD(x + 10); \
    V64_VEC v6 = LD(x + 12), v7 = LD(x + 14); \
    V64_MM(v0, v2); V64_MM(v1, v3); V64_MM(v4, v6); V64_MM(v5, v7); \
    V64_MM(v0, v4); V64_MM(v1, v5); V64_MM(v2, v6); V64_MM(v3, v7); \
    V64_MM(v0, v1); V64_MM(v2, v3); V64_MM(v4, v5); V64_MM(v6, v7); \
    V64_MM(v2, v4); V64_MM(v3, v5); V64_MM(v1, v4); V64_MM(v3, v6); \
    V64_MM(v1, v2); V64_MM(v3, v4); V64_MM(v5, v6); \
    V64_FN(r1)(&v0, &v7); V64_FN(r1)(&v1, &v6); \
    V64_FN(r1)(&v2, &v5); V64_FN(r1)(&v3, &v4); \
    V64_MM(v0, v4); V64_MM(v1, v5); V64_MM(v2, v6); V64_MM(v3, v7); \
    V64_MM(v0, v2); V64_MM(v1, v3); V64_MM(v4, v6); V64_MM(v5, v7); \
    V64_MM(v0, v1); V64_MM(v2, v3); V64_MM(v4, v5); V64_MM(v6, v7); \
    V64_VEC a0 = XO(V64_ZIP1(v0, v1)), a1 = XO(V64_ZIP2(v0, v1)); \
    V64_VEC b0 = XO(V64_ZIP1(v2, v3)), b1 = XO(V64_ZIP2(v2, v3)); \
    V64_VEC c0 = XO(V64_ZIP1(v4, v5)), c1 = XO(V64_ZIP2(v4, v5)); \
    V64_VEC d0 = XO(V64_ZIP1(v6, v7)), d1 = XO(V64_ZIP2(v6, v7)); \
    if (!down) { \
        V64_STORE(x + 0, a0);  V64_STORE(x + 2, b0); \
        V64_STORE(x + 4, c0);  V64_STORE(x + 6, d0); \
        V64_STORE(x + 8, a1);  V64_STORE(x + 10, b1); \
        V64_STORE(x + 12, c1); V64_STORE(x + 14, d1); \
    } else { \
        V64_STORE(x + 14, V64_REV2(a0)); V64_STORE(x + 12, V64_REV2(b0)); \
        V64_STORE(x + 10, V64_REV2(c0)); V64_STORE(x + 8, V64_REV2(d0)); \
        V64_STORE(x + 6, V64_REV2(a1));  V64_STORE(x + 4, V64_REV2(b1)); \
        V64_STORE(x + 2, V64_REV2(c1));  V64_STORE(x + 0, V64_REV2(d1)); \
    } \
} while (0)

#define V64_ID(v) (v)

#if !defined(V64_SKIP_SIGNED_PUB) || TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void V64_FN(sort_4)(V64_TY *x, int down) {
#ifdef V64_STORE2
    V64_VEC v0 = V64_LOAD(x), v1 = V64_LOAD(x + 2);
    V64_MM(v0, v1);
    V64_FN(r1)(&v0, &v1); V64_MM(v0, v1);
    if (!down) { V64_STORE2(x, v0, v1); }
    else       { V64_STORE2(x, V64_REV2(v1), V64_REV2(v0)); }
#else
    V64_SORT4_BODY(V64_LOAD, V64_ID);
#endif
}

TTSORT_NOINLINE static void V64_FN(sort_8)(V64_TY *x, int down) {
    V64_SORT8_BODY(V64_LOAD, V64_ID);
}

TTSORT_NOINLINE static void V64_FN(sort_16)(V64_TY *x, int down) {
    V64_SORT16_BODY(V64_LOAD, V64_ID);
}
#endif

#ifdef V64_REGS_32
#define V64_SORT32_32REG_BODY(LD, XO) do { \
    V64_VEC v0  = LD(x + 0),  v1  = LD(x + 2); \
    V64_VEC v2  = LD(x + 4),  v3  = LD(x + 6); \
    V64_VEC v4  = LD(x + 8),  v5  = LD(x + 10); \
    V64_VEC v6  = LD(x + 12), v7  = LD(x + 14); \
    V64_VEC v8  = LD(x + 16), v9  = LD(x + 18); \
    V64_VEC v10 = LD(x + 20), v11 = LD(x + 22); \
    V64_VEC v12 = LD(x + 24), v13 = LD(x + 26); \
    V64_VEC v14 = LD(x + 28), v15 = LD(x + 30); \
    V64_MM(v0, v13); V64_MM(v1, v12); V64_MM(v2, v15); V64_MM(v3, v14); \
    V64_MM(v4, v8);  V64_MM(v5, v6);  V64_MM(v7, v11); V64_MM(v9, v10); \
    V64_MM(v0, v5);  V64_MM(v1, v7);  V64_MM(v2, v9);  V64_MM(v3, v4); \
    V64_MM(v6, v13); V64_MM(v8, v14); V64_MM(v10, v15); V64_MM(v11, v12); \
    V64_MM(v0, v1);  V64_MM(v2, v3);  V64_MM(v4, v5);  V64_MM(v6, v8); \
    V64_MM(v7, v9);  V64_MM(v10, v11); V64_MM(v12, v13); V64_MM(v14, v15); \
    V64_MM(v0, v2);  V64_MM(v1, v3);  V64_MM(v4, v10); V64_MM(v5, v11); \
    V64_MM(v6, v7);  V64_MM(v8, v9);  V64_MM(v12, v14); V64_MM(v13, v15); \
    V64_MM(v1, v2);  V64_MM(v3, v12); V64_MM(v4, v6);  V64_MM(v5, v7); \
    V64_MM(v8, v10); V64_MM(v9, v11); V64_MM(v13, v14); V64_MM(v1, v4); \
    V64_MM(v2, v6);  V64_MM(v5, v8);  V64_MM(v7, v10); V64_MM(v9, v13); \
    V64_MM(v11, v14); V64_MM(v2, v4); V64_MM(v3, v6);  V64_MM(v9, v12); \
    V64_MM(v11, v13); V64_MM(v3, v5); V64_MM(v6, v8);  V64_MM(v7, v9); \
    V64_MM(v10, v12); V64_MM(v3, v4); V64_MM(v5, v6);  V64_MM(v7, v8); \
    V64_MM(v9, v10); V64_MM(v11, v12); V64_MM(v6, v7); V64_MM(v8, v9); \
    V64_BARRIER(); \
    V64_FN(r1)(&v0, &v15); V64_FN(r1)(&v1, &v14); \
    V64_FN(r1)(&v2, &v13); V64_FN(r1)(&v3, &v12); V64_BARRIER(); \
    V64_FN(r1)(&v4, &v11); V64_FN(r1)(&v5, &v10); \
    V64_FN(r1)(&v6, &v9);  V64_FN(r1)(&v7, &v8); V64_BARRIER(); \
    V64_MM(v0, v8);  V64_MM(v1, v9);  V64_MM(v2, v10); V64_MM(v3, v11); V64_BARRIER(); \
    V64_MM(v4, v12); V64_MM(v5, v13); V64_MM(v6, v14); V64_MM(v7, v15); V64_BARRIER(); \
    V64_MM(v0, v4);  V64_MM(v1, v5);  V64_MM(v2, v6);  V64_MM(v3, v7); V64_BARRIER(); \
    V64_MM(v8, v12); V64_MM(v9, v13); V64_MM(v10, v14); V64_MM(v11, v15); V64_BARRIER(); \
    V64_MM(v0, v2);  V64_MM(v1, v3);  V64_MM(v4, v6);  V64_MM(v5, v7); V64_BARRIER(); \
    V64_MM(v8, v10); V64_MM(v9, v11); V64_MM(v12, v14); V64_MM(v13, v15); V64_BARRIER(); \
    V64_MM(v0, v1);  V64_MM(v2, v3);  V64_MM(v4, v5);  V64_MM(v6, v7); V64_BARRIER(); \
    V64_MM(v8, v9);  V64_MM(v10, v11); V64_MM(v12, v13); V64_MM(v14, v15); V64_BARRIER(); \
    if (!down) { \
        V64_STORE(x + 0,  XO(V64_ZIP1(v0,  v1)));  V64_STORE(x + 16, XO(V64_ZIP2(v0,  v1))); \
        V64_STORE(x + 2,  XO(V64_ZIP1(v2,  v3)));  V64_STORE(x + 18, XO(V64_ZIP2(v2,  v3))); \
        V64_STORE(x + 4,  XO(V64_ZIP1(v4,  v5)));  V64_STORE(x + 20, XO(V64_ZIP2(v4,  v5))); \
        V64_STORE(x + 6,  XO(V64_ZIP1(v6,  v7)));  V64_STORE(x + 22, XO(V64_ZIP2(v6,  v7))); \
        V64_STORE(x + 8,  XO(V64_ZIP1(v8,  v9)));  V64_STORE(x + 24, XO(V64_ZIP2(v8,  v9))); \
        V64_STORE(x + 10, XO(V64_ZIP1(v10, v11))); V64_STORE(x + 26, XO(V64_ZIP2(v10, v11))); \
        V64_STORE(x + 12, XO(V64_ZIP1(v12, v13))); V64_STORE(x + 28, XO(V64_ZIP2(v12, v13))); \
        V64_STORE(x + 14, XO(V64_ZIP1(v14, v15))); V64_STORE(x + 30, XO(V64_ZIP2(v14, v15))); \
    } else { \
        V64_STORE(x + 30, V64_REV2(XO(V64_ZIP1(v0,  v1))));  V64_STORE(x + 14, V64_REV2(XO(V64_ZIP2(v0,  v1)))); \
        V64_STORE(x + 28, V64_REV2(XO(V64_ZIP1(v2,  v3))));  V64_STORE(x + 12, V64_REV2(XO(V64_ZIP2(v2,  v3)))); \
        V64_STORE(x + 26, V64_REV2(XO(V64_ZIP1(v4,  v5))));  V64_STORE(x + 10, V64_REV2(XO(V64_ZIP2(v4,  v5)))); \
        V64_STORE(x + 24, V64_REV2(XO(V64_ZIP1(v6,  v7))));  V64_STORE(x + 8,  V64_REV2(XO(V64_ZIP2(v6,  v7)))); \
        V64_STORE(x + 22, V64_REV2(XO(V64_ZIP1(v8,  v9))));  V64_STORE(x + 6,  V64_REV2(XO(V64_ZIP2(v8,  v9)))); \
        V64_STORE(x + 20, V64_REV2(XO(V64_ZIP1(v10, v11)))); V64_STORE(x + 4,  V64_REV2(XO(V64_ZIP2(v10, v11)))); \
        V64_STORE(x + 18, V64_REV2(XO(V64_ZIP1(v12, v13)))); V64_STORE(x + 2,  V64_REV2(XO(V64_ZIP2(v12, v13)))); \
        V64_STORE(x + 16, V64_REV2(XO(V64_ZIP1(v14, v15)))); V64_STORE(x + 0,  V64_REV2(XO(V64_ZIP2(v14, v15)))); \
    } \
} while (0)

TTSORT_NOINLINE static void V64_FN(sort_32)(V64_TY *x, int down) {
    V64_SORT32_32REG_BODY(V64_LOAD, V64_ID);
}
#endif /* V64_REGS_32 */

#if !defined(V64_REGS_32) && TTSORT_MAX_STACK_BYTES >= 2048
#define V64_S32_STEP(o1, o2) do { \
    V64_VEC a0 = V64_LOAD(x + (o1)), b1 = V64_LOAD(x + 16 + (o2)); \
    V64_FN(r1)(&a0, &b1); \
    V64_VEC b0 = V64_LOAD(x + (o2)), a1 = V64_LOAD(x + 16 + (o1)); \
    V64_FN(r1)(&b0, &a1); \
    V64_MM(a0, a1); V64_MM(b0, b1); \
    V64_STORE(x + (o1), a0); V64_STORE(x + 16 + (o1), a1); \
    V64_STORE(x + (o2), b0); V64_STORE(x + 16 + (o2), b1); \
} while (0)

#define V64_SORT32_16REG_BODY(VS16_CALL, XO) do { \
    VS16_CALL; \
    V64_S32_STEP(0, 14); \
    V64_S32_STEP(2, 12); \
    V64_S32_STEP(4, 10); \
    V64_S32_STEP(6, 8); \
    { \
        V64_VEC v0 = V64_LOAD(x + 0),  v1 = V64_LOAD(x + 2); \
        V64_VEC v2 = V64_LOAD(x + 4),  v3 = V64_LOAD(x + 6); \
        V64_VEC v4 = V64_LOAD(x + 8),  v5 = V64_LOAD(x + 10); \
        V64_VEC v6 = V64_LOAD(x + 12), v7 = V64_LOAD(x + 14); \
        V64_MM(v0, v4); V64_MM(v1, v5); V64_MM(v2, v6); V64_MM(v3, v7); \
        V64_MM(v0, v2); V64_MM(v1, v3); V64_MM(v4, v6); V64_MM(v5, v7); \
        V64_MM(v0, v1); V64_MM(v2, v3); V64_MM(v4, v5); V64_MM(v6, v7); \
        V64_STORE(x + 0,  XO(V64_ZIP1(v0, v1))); V64_STORE(x + 8,  XO(V64_ZIP2(v0, v1))); \
        V64_STORE(x + 2,  XO(V64_ZIP1(v2, v3))); V64_STORE(x + 10, XO(V64_ZIP2(v2, v3))); \
        V64_STORE(x + 4,  XO(V64_ZIP1(v4, v5))); V64_STORE(x + 12, XO(V64_ZIP2(v4, v5))); \
        V64_STORE(x + 6,  XO(V64_ZIP1(v6, v7))); V64_STORE(x + 14, XO(V64_ZIP2(v6, v7))); \
    } \
    { \
        V64_VEC v0 = V64_LOAD(x + 16), v1 = V64_LOAD(x + 18); \
        V64_VEC v2 = V64_LOAD(x + 20), v3 = V64_LOAD(x + 22); \
        V64_VEC v4 = V64_LOAD(x + 24), v5 = V64_LOAD(x + 26); \
        V64_VEC v6 = V64_LOAD(x + 28), v7 = V64_LOAD(x + 30); \
        V64_MM(v0, v4); V64_MM(v1, v5); V64_MM(v2, v6); V64_MM(v3, v7); \
        V64_MM(v0, v2); V64_MM(v1, v3); V64_MM(v4, v6); V64_MM(v5, v7); \
        V64_MM(v0, v1); V64_MM(v2, v3); V64_MM(v4, v5); V64_MM(v6, v7); \
        V64_VEC b0 = XO(V64_ZIP1(v0, v1)), h0 = XO(V64_ZIP2(v0, v1)); \
        V64_VEC b1 = XO(V64_ZIP1(v2, v3)), h1 = XO(V64_ZIP2(v2, v3)); \
        V64_VEC b2 = XO(V64_ZIP1(v4, v5)), h2 = XO(V64_ZIP2(v4, v5)); \
        V64_VEC b3 = XO(V64_ZIP1(v6, v7)), h3 = XO(V64_ZIP2(v6, v7)); \
        if (!down) { \
            V64_STORE(x + 24, h0); V64_STORE(x + 26, h1); \
            V64_STORE(x + 28, h2); V64_STORE(x + 30, h3); \
            V64_VEC p; \
            p = V64_LOAD(x + 8);  V64_STORE(x + 8,  b0); V64_STORE(x + 16, p); \
            p = V64_LOAD(x + 10); V64_STORE(x + 10, b1); V64_STORE(x + 18, p); \
            p = V64_LOAD(x + 12); V64_STORE(x + 12, b2); V64_STORE(x + 20, p); \
            p = V64_LOAD(x + 14); V64_STORE(x + 14, b3); V64_STORE(x + 22, p); \
        } else { \
            V64_STORE(x + 16, V64_REV2(b3)); V64_STORE(x + 18, V64_REV2(b2)); \
            V64_STORE(x + 20, V64_REV2(b1)); V64_STORE(x + 22, V64_REV2(b0)); \
            V64_VEC t; \
            t = V64_LOAD(x + 0); V64_STORE(x + 0, V64_REV2(h3)); V64_STORE(x + 30, V64_REV2(t)); \
            t = V64_LOAD(x + 2); V64_STORE(x + 2, V64_REV2(h2)); V64_STORE(x + 28, V64_REV2(t)); \
            t = V64_LOAD(x + 4); V64_STORE(x + 4, V64_REV2(h1)); V64_STORE(x + 26, V64_REV2(t)); \
            t = V64_LOAD(x + 6); V64_STORE(x + 6, V64_REV2(h0)); V64_STORE(x + 24, V64_REV2(t)); \
            V64_VEC p0 = V64_LOAD(x + 8),  p1 = V64_LOAD(x + 10); \
            V64_VEC p2 = V64_LOAD(x + 12), p3 = V64_LOAD(x + 14); \
            V64_STORE(x + 8,  V64_REV2(p3)); V64_STORE(x + 10, V64_REV2(p2)); \
            V64_STORE(x + 12, V64_REV2(p1)); V64_STORE(x + 14, V64_REV2(p0)); \
        } \
    } \
} while (0)

#if !defined(V64_SKIP_SIGNED_PUB) || TTSORT_MAX_STACK_BYTES >= 4096
/* Zero-stack, <=12-register 32-element 64-bit sort (100 MM64s, no spills on 16-reg x86-64). */
TTSORT_NOINLINE static void V64_FN(sort_32)(V64_TY *x, int down) {
    V64_SORT32_16REG_BODY(V64_FN(vs16)(x), V64_ID);
}
#endif
#endif

#if TTSORT_MAX_STACK_BYTES >= 2048
#ifdef V64_REGS_32
/* Single-pass 16-register M=16 vertical merge + 2x2 zip transpose-out for 32-reg NEON. */
TTSORT_NOINLINE static void V64_FN(vmerge16_transpose_out)(const V64_TY *tmp, V64_TY *out,
                                                           long long M_tot, long long rb, int down) {
    V64_VEC x0  = V64_LOAD(tmp + 0),  x1  = V64_LOAD(tmp + 2);
    V64_VEC x2  = V64_LOAD(tmp + 4),  x3  = V64_LOAD(tmp + 6);
    V64_VEC x4  = V64_LOAD(tmp + 8),  x5  = V64_LOAD(tmp + 10);
    V64_VEC x6  = V64_LOAD(tmp + 12), x7  = V64_LOAD(tmp + 14);
    V64_VEC x8  = V64_LOAD(tmp + 16), x9  = V64_LOAD(tmp + 18);
    V64_VEC x10 = V64_LOAD(tmp + 20), x11 = V64_LOAD(tmp + 22);
    V64_VEC x12 = V64_LOAD(tmp + 24), x13 = V64_LOAD(tmp + 26);
    V64_VEC x14 = V64_LOAD(tmp + 28), x15 = V64_LOAD(tmp + 30);
    V64_MM(x0, x8);  V64_MM(x1, x9);  V64_MM(x2, x10); V64_MM(x3, x11);
    V64_MM(x4, x12); V64_MM(x5, x13); V64_MM(x6, x14); V64_MM(x7, x15);
    V64_MM(x0, x4);  V64_MM(x1, x5);  V64_MM(x2, x6);  V64_MM(x3, x7);
    V64_MM(x8, x12); V64_MM(x9, x13); V64_MM(x10, x14); V64_MM(x11, x15);
    V64_MM(x0, x2);  V64_MM(x1, x3);  V64_MM(x4, x6);  V64_MM(x5, x7);
    V64_MM(x8, x10); V64_MM(x9, x11); V64_MM(x12, x14); V64_MM(x13, x15);
    V64_MM(x0, x1);  V64_MM(x2, x3);  V64_MM(x4, x5);  V64_MM(x6, x7);
    V64_MM(x8, x9);  V64_MM(x10, x11); V64_MM(x12, x13); V64_MM(x14, x15);
    if (!down) {
        V64_STORE(out + 0 * M_tot + rb + 0,  V64_ZIP1(x0,  x1));  V64_STORE(out + 1 * M_tot + rb + 0,  V64_ZIP2(x0,  x1));
        V64_STORE(out + 0 * M_tot + rb + 2,  V64_ZIP1(x2,  x3));  V64_STORE(out + 1 * M_tot + rb + 2,  V64_ZIP2(x2,  x3));
        V64_STORE(out + 0 * M_tot + rb + 4,  V64_ZIP1(x4,  x5));  V64_STORE(out + 1 * M_tot + rb + 4,  V64_ZIP2(x4,  x5));
        V64_STORE(out + 0 * M_tot + rb + 6,  V64_ZIP1(x6,  x7));  V64_STORE(out + 1 * M_tot + rb + 6,  V64_ZIP2(x6,  x7));
        V64_STORE(out + 0 * M_tot + rb + 8,  V64_ZIP1(x8,  x9));  V64_STORE(out + 1 * M_tot + rb + 8,  V64_ZIP2(x8,  x9));
        V64_STORE(out + 0 * M_tot + rb + 10, V64_ZIP1(x10, x11)); V64_STORE(out + 1 * M_tot + rb + 10, V64_ZIP2(x10, x11));
        V64_STORE(out + 0 * M_tot + rb + 12, V64_ZIP1(x12, x13)); V64_STORE(out + 1 * M_tot + rb + 12, V64_ZIP2(x12, x13));
        V64_STORE(out + 0 * M_tot + rb + 14, V64_ZIP1(x14, x15)); V64_STORE(out + 1 * M_tot + rb + 14, V64_ZIP2(x14, x15));
    } else {
        long long dr = M_tot - 2 - rb;
        V64_STORE(out + 1 * M_tot + dr - 0,  V64_REV2(V64_ZIP1(x0,  x1)));  V64_STORE(out + 0 * M_tot + dr - 0,  V64_REV2(V64_ZIP2(x0,  x1)));
        V64_STORE(out + 1 * M_tot + dr - 2,  V64_REV2(V64_ZIP1(x2,  x3)));  V64_STORE(out + 0 * M_tot + dr - 2,  V64_REV2(V64_ZIP2(x2,  x3)));
        V64_STORE(out + 1 * M_tot + dr - 4,  V64_REV2(V64_ZIP1(x4,  x5)));  V64_STORE(out + 0 * M_tot + dr - 4,  V64_REV2(V64_ZIP2(x4,  x5)));
        V64_STORE(out + 1 * M_tot + dr - 6,  V64_REV2(V64_ZIP1(x6,  x7)));  V64_STORE(out + 0 * M_tot + dr - 6,  V64_REV2(V64_ZIP2(x6,  x7)));
        V64_STORE(out + 1 * M_tot + dr - 8,  V64_REV2(V64_ZIP1(x8,  x9)));  V64_STORE(out + 0 * M_tot + dr - 8,  V64_REV2(V64_ZIP2(x8,  x9)));
        V64_STORE(out + 1 * M_tot + dr - 10, V64_REV2(V64_ZIP1(x10, x11))); V64_STORE(out + 0 * M_tot + dr - 10, V64_REV2(V64_ZIP2(x10, x11)));
        V64_STORE(out + 1 * M_tot + dr - 12, V64_REV2(V64_ZIP1(x12, x13))); V64_STORE(out + 0 * M_tot + dr - 12, V64_REV2(V64_ZIP2(x12, x13)));
        V64_STORE(out + 1 * M_tot + dr - 14, V64_REV2(V64_ZIP1(x14, x15))); V64_STORE(out + 0 * M_tot + dr - 14, V64_REV2(V64_ZIP2(x14, x15)));
    }
}
#endif

#ifdef V64_REGS_32
#define V64_VMERGE_TRANSPOSE_MID(NAME) \
    if (M == 16) { \
        V64_FN(vmerge16_transpose_out)(tmp, out, M_tot, rb, down); \
        return; \
    } \
    if (M == 32) { \
        V64_FN(1stage_2)(tmp, 32, 0); \
        V64_FN(vmerge16_transpose_out)(tmp, out, M_tot, rb, down); \
        V64_FN(vmerge16_transpose_out)(tmp + 32, out, M_tot, rb + 16, down); \
        return; \
    } \
    if (M == 64) { \
        V64_FN(2stage_4)(tmp, 32, 0); \
        for (int i = 0; i < 4; i++) \
            V64_FN(vmerge16_transpose_out)(tmp + 32 * i, out, M_tot, rb + 16 * i, down); \
        return; \
    }
#else
#define V64_VMERGE_TRANSPOSE_MID(NAME) \
    if (M == 16) { \
        V64_FN(1stage_2)(tmp, 16, 0); \
        NAME(tmp, out, 8, M_tot, rb, down); \
        NAME(tmp + 16, out, 8, M_tot, rb + 8, down); \
        return; \
    } \
    if (M == 32) { \
        V64_FN(2stage_4)(tmp, 16, 0); \
        for (int i = 0; i < 4; i++) \
            NAME(tmp + 16 * i, out, 8, M_tot, rb + 8 * i, down); \
        return; \
    }
#endif

#define DEF_V64_VMERGE_TRANSPOSE(NAME, XOR_OUT) \
static void NAME(V64_TY *tmp, V64_TY *out, long long M, long long M_tot, \
                 long long rb, int down) { \
    if (M == 8) { \
        V64_VEC x0 = V64_LOAD(tmp + 0),  x1 = V64_LOAD(tmp + 2); \
        V64_VEC x2 = V64_LOAD(tmp + 4),  x3 = V64_LOAD(tmp + 6); \
        V64_VEC x4 = V64_LOAD(tmp + 8),  x5 = V64_LOAD(tmp + 10); \
        V64_VEC x6 = V64_LOAD(tmp + 12), x7 = V64_LOAD(tmp + 14); \
        V64_MM(x0, x4); V64_MM(x1, x5); V64_MM(x2, x6); V64_MM(x3, x7); \
        V64_MM(x0, x2); V64_MM(x1, x3); V64_MM(x4, x6); V64_MM(x5, x7); \
        V64_MM(x0, x1); V64_MM(x2, x3); V64_MM(x4, x5); V64_MM(x6, x7); \
        V64_VEC z0 = V64_ZIP1(x0, x1), z1 = V64_ZIP2(x0, x1); \
        V64_VEC z2 = V64_ZIP1(x2, x3), z3 = V64_ZIP2(x2, x3); \
        V64_VEC z4 = V64_ZIP1(x4, x5), z5 = V64_ZIP2(x4, x5); \
        V64_VEC z6 = V64_ZIP1(x6, x7), z7 = V64_ZIP2(x6, x7); \
        if (XOR_OUT) { \
            V64_VEC sm = V64_SET1((V64_TY)V64_SIGN_U64); \
            z0 = V64_XOR(z0, sm); z1 = V64_XOR(z1, sm); \
            z2 = V64_XOR(z2, sm); z3 = V64_XOR(z3, sm); \
            z4 = V64_XOR(z4, sm); z5 = V64_XOR(z5, sm); \
            z6 = V64_XOR(z6, sm); z7 = V64_XOR(z7, sm); \
        } \
        if (!down) { \
            V64_STORE(out + 0 * M_tot + rb + 0, z0); V64_STORE(out + 1 * M_tot + rb + 0, z1); \
            V64_STORE(out + 0 * M_tot + rb + 2, z2); V64_STORE(out + 1 * M_tot + rb + 2, z3); \
            V64_STORE(out + 0 * M_tot + rb + 4, z4); V64_STORE(out + 1 * M_tot + rb + 4, z5); \
            V64_STORE(out + 0 * M_tot + rb + 6, z6); V64_STORE(out + 1 * M_tot + rb + 6, z7); \
        } else { \
            long long dr = M_tot - 2 - rb; \
            V64_STORE(out + 1 * M_tot + dr - 0, V64_REV2(z0)); V64_STORE(out + 0 * M_tot + dr - 0, V64_REV2(z1)); \
            V64_STORE(out + 1 * M_tot + dr - 2, V64_REV2(z2)); V64_STORE(out + 0 * M_tot + dr - 2, V64_REV2(z3)); \
            V64_STORE(out + 1 * M_tot + dr - 4, V64_REV2(z4)); V64_STORE(out + 0 * M_tot + dr - 4, V64_REV2(z5)); \
            V64_STORE(out + 1 * M_tot + dr - 6, V64_REV2(z6)); V64_STORE(out + 0 * M_tot + dr - 6, V64_REV2(z7)); \
        } \
        return; \
    } \
    V64_VMERGE_TRANSPOSE_MID(NAME) \
    long long P = M >> 3, p = P * 2; \
    V64_FN(3stage_8_up)(tmp, p, p); \
    for (int i = 0; i < 8; i++) \
        NAME(tmp + p * i, out, P, M_tot, rb + P * i, down); \
}

DEF_V64_VMERGE_TRANSPOSE(V64_FN(vmerge_transpose), 0)
#ifdef V64_EMIT_FUSED_U64
DEF_V64_VMERGE_TRANSPOSE(V64_FN(vmerge_transpose_xor), 1)
#endif
#undef DEF_V64_VMERGE_TRANSPOSE
#undef V64_VMERGE_TRANSPOSE_MID

TTSORT_NOINLINE static void V64_FN(r1_2st4)(const V64_TY *src, V64_TY *dst, long long M) {
    long long Q = M >> 2, q = Q * 2;
    for (long long i = 0; i < (Q >> 1); i++) {
        long long o1 = i * 2, o2 = (Q - 1 - i) * 2;
        V64_VEC a0 = V64_LOAD(src + 0 * q + o1), b3 = V64_LOAD(src + 3 * q + o2);
        V64_FN(r1)(&a0, &b3);
        V64_VEC a1 = V64_LOAD(src + 1 * q + o1), b2 = V64_LOAD(src + 2 * q + o2);
        V64_FN(r1)(&a1, &b2);
        V64_VEC b0 = V64_LOAD(src + 0 * q + o2), a3 = V64_LOAD(src + 3 * q + o1);
        V64_FN(r1)(&b0, &a3);
        V64_VEC b1 = V64_LOAD(src + 1 * q + o2), a2 = V64_LOAD(src + 2 * q + o1);
        V64_FN(r1)(&b1, &a2);
        V64_MM(a0, a2); V64_MM(a1, a3); V64_MM(a0, a1); V64_MM(a2, a3);
        V64_STORE(dst + 0 * q + o1, a0); V64_STORE(dst + 1 * q + o1, a1);
        V64_STORE(dst + 2 * q + o1, a2); V64_STORE(dst + 3 * q + o1, a3);
        V64_MM(b0, b2); V64_MM(b1, b3); V64_MM(b0, b1); V64_MM(b2, b3);
        V64_STORE(dst + 0 * q + o2, b0); V64_STORE(dst + 1 * q + o2, b1);
        V64_STORE(dst + 2 * q + o2, b2); V64_STORE(dst + 3 * q + o2, b3);
    }
}

TTSORT_NOINLINE static void V64_FN(r1_3st8)(const V64_TY *src, V64_TY *dst, long long M) {
    long long P = M >> 3, p = P * 2;
    for (long long i = 0; i < (P >> 1); i++) {
        long long o1 = i * 2, o2 = (P - 1 - i) * 2;
#ifdef V64_REGS_32
        V64_VEC a0 = V64_LOAD(src + 0 * p + o1), b7 = V64_LOAD(src + 7 * p + o2); V64_FN(r1)(&a0, &b7);
        V64_VEC a1 = V64_LOAD(src + 1 * p + o1), b6 = V64_LOAD(src + 6 * p + o2); V64_FN(r1)(&a1, &b6);
        V64_VEC a2 = V64_LOAD(src + 2 * p + o1), b5 = V64_LOAD(src + 5 * p + o2); V64_FN(r1)(&a2, &b5);
        V64_VEC a3 = V64_LOAD(src + 3 * p + o1), b4 = V64_LOAD(src + 4 * p + o2); V64_FN(r1)(&a3, &b4);
        V64_STORE(dst + 7 * p + o2, b7); V64_STORE(dst + 6 * p + o2, b6);
        V64_STORE(dst + 5 * p + o2, b5); V64_STORE(dst + 4 * p + o2, b4);
        V64_BARRIER();
        V64_VEC b0 = V64_LOAD(src + 0 * p + o2), a7 = V64_LOAD(src + 7 * p + o1); V64_FN(r1)(&b0, &a7);
        V64_VEC b1 = V64_LOAD(src + 1 * p + o2), a6 = V64_LOAD(src + 6 * p + o1); V64_FN(r1)(&b1, &a6);
        V64_VEC b2 = V64_LOAD(src + 2 * p + o2), a5 = V64_LOAD(src + 5 * p + o1); V64_FN(r1)(&b2, &a5);
        V64_VEC b3 = V64_LOAD(src + 3 * p + o2), a4 = V64_LOAD(src + 4 * p + o1); V64_FN(r1)(&b3, &a4);
        V64_STORE(dst + 0 * p + o2, b0); V64_STORE(dst + 1 * p + o2, b1);
        V64_STORE(dst + 2 * p + o2, b2); V64_STORE(dst + 3 * p + o2, b3);
        V64_BARRIER();
        V64_MM(a0, a4); V64_MM(a1, a5); V64_MM(a2, a6); V64_MM(a3, a7);
        V64_MM(a0, a2); V64_MM(a1, a3); V64_MM(a4, a6); V64_MM(a5, a7);
        V64_MM(a0, a1); V64_MM(a2, a3); V64_MM(a4, a5); V64_MM(a6, a7);
        V64_STORE(dst + 0 * p + o1, a0); V64_STORE(dst + 1 * p + o1, a1);
        V64_STORE(dst + 2 * p + o1, a2); V64_STORE(dst + 3 * p + o1, a3);
        V64_STORE(dst + 4 * p + o1, a4); V64_STORE(dst + 5 * p + o1, a5);
        V64_STORE(dst + 6 * p + o1, a6); V64_STORE(dst + 7 * p + o1, a7);
        V64_BARRIER();
        b0 = V64_LOAD(dst + 0 * p + o2); b1 = V64_LOAD(dst + 1 * p + o2);
        b2 = V64_LOAD(dst + 2 * p + o2); b3 = V64_LOAD(dst + 3 * p + o2);
        b4 = V64_LOAD(dst + 4 * p + o2); b5 = V64_LOAD(dst + 5 * p + o2);
        b6 = V64_LOAD(dst + 6 * p + o2); b7 = V64_LOAD(dst + 7 * p + o2);
        V64_MM(b0, b4); V64_MM(b1, b5); V64_MM(b2, b6); V64_MM(b3, b7);
        V64_MM(b0, b2); V64_MM(b1, b3); V64_MM(b4, b6); V64_MM(b5, b7);
        V64_MM(b0, b1); V64_MM(b2, b3); V64_MM(b4, b5); V64_MM(b6, b7);
        V64_STORE(dst + 0 * p + o2, b0); V64_STORE(dst + 1 * p + o2, b1);
        V64_STORE(dst + 2 * p + o2, b2); V64_STORE(dst + 3 * p + o2, b3);
        V64_STORE(dst + 4 * p + o2, b4); V64_STORE(dst + 5 * p + o2, b5);
        V64_STORE(dst + 6 * p + o2, b6); V64_STORE(dst + 7 * p + o2, b7);
#else
        V64_VEC a0 = V64_LOAD(src + 0 * p + o1), b7 = V64_LOAD(src + 7 * p + o2);
        V64_FN(r1)(&a0, &b7); V64_STORE(dst + 7 * p + o2, b7);
        V64_VEC a1 = V64_LOAD(src + 1 * p + o1), b6 = V64_LOAD(src + 6 * p + o2);
        V64_FN(r1)(&a1, &b6); V64_STORE(dst + 6 * p + o2, b6);
        V64_VEC a2 = V64_LOAD(src + 2 * p + o1), b5 = V64_LOAD(src + 5 * p + o2);
        V64_FN(r1)(&a2, &b5); V64_STORE(dst + 5 * p + o2, b5);
        V64_VEC a3 = V64_LOAD(src + 3 * p + o1), b4 = V64_LOAD(src + 4 * p + o2);
        V64_FN(r1)(&a3, &b4); V64_STORE(dst + 4 * p + o2, b4);
        V64_VEC b0 = V64_LOAD(src + 0 * p + o2), a7 = V64_LOAD(src + 7 * p + o1);
        V64_FN(r1)(&b0, &a7); V64_STORE(dst + 0 * p + o2, b0);
        V64_VEC b1 = V64_LOAD(src + 1 * p + o2), a6 = V64_LOAD(src + 6 * p + o1);
        V64_FN(r1)(&b1, &a6); V64_STORE(dst + 1 * p + o2, b1);
        V64_VEC b2 = V64_LOAD(src + 2 * p + o2), a5 = V64_LOAD(src + 5 * p + o1);
        V64_FN(r1)(&b2, &a5); V64_STORE(dst + 2 * p + o2, b2);
        V64_VEC b3 = V64_LOAD(src + 3 * p + o2), a4 = V64_LOAD(src + 4 * p + o1);
        V64_FN(r1)(&b3, &a4); V64_STORE(dst + 3 * p + o2, b3);
        V64_MM(a0, a4); V64_MM(a1, a5); V64_MM(a2, a6); V64_MM(a3, a7);
        V64_MM(a0, a2); V64_MM(a1, a3); V64_MM(a4, a6); V64_MM(a5, a7);
        V64_MM(a0, a1); V64_MM(a2, a3); V64_MM(a4, a5); V64_MM(a6, a7);
        V64_STORE(dst + 0 * p + o1, a0); V64_STORE(dst + 1 * p + o1, a1);
        V64_STORE(dst + 2 * p + o1, a2); V64_STORE(dst + 3 * p + o1, a3);
        V64_STORE(dst + 4 * p + o1, a4); V64_STORE(dst + 5 * p + o1, a5);
        V64_STORE(dst + 6 * p + o1, a6); V64_STORE(dst + 7 * p + o1, a7);
        b0 = V64_LOAD(dst + 0 * p + o2); b1 = V64_LOAD(dst + 1 * p + o2);
        b2 = V64_LOAD(dst + 2 * p + o2); b3 = V64_LOAD(dst + 3 * p + o2);
        b4 = V64_LOAD(dst + 4 * p + o2); b5 = V64_LOAD(dst + 5 * p + o2);
        b6 = V64_LOAD(dst + 6 * p + o2); b7 = V64_LOAD(dst + 7 * p + o2);
        V64_MM(b0, b4); V64_MM(b1, b5); V64_MM(b2, b6); V64_MM(b3, b7);
        V64_MM(b0, b2); V64_MM(b1, b3); V64_MM(b4, b6); V64_MM(b5, b7);
        V64_MM(b0, b1); V64_MM(b2, b3); V64_MM(b4, b5); V64_MM(b6, b7);
        V64_STORE(dst + 0 * p + o2, b0); V64_STORE(dst + 1 * p + o2, b1);
        V64_STORE(dst + 2 * p + o2, b2); V64_STORE(dst + 3 * p + o2, b3);
        V64_STORE(dst + 4 * p + o2, b4); V64_STORE(dst + 5 * p + o2, b5);
        V64_STORE(dst + 6 * p + o2, b6); V64_STORE(dst + 7 * p + o2, b7);
#endif
    }
}

TTSORT_NOINLINE static void V64_FN(r1_st3)(const V64_TY *src, V64_TY *dst, long long R) {
    long long r = R * 2;
    for (long long i = 0; i < (R >> 1); i++) {
        long long o1 = i * 2, o2 = (R - 1 - i) * 2;
        V64_VEC a0 = V64_LOAD(src + 0 * r + o1), b2 = V64_LOAD(src + 2 * r + o2); V64_FN(r1)(&a0, &b2);
        V64_VEC a1 = V64_LOAD(src + 1 * r + o1), b1 = V64_LOAD(src + 1 * r + o2); V64_FN(r1)(&a1, &b1);
        V64_VEC b0 = V64_LOAD(src + 0 * r + o2), a2 = V64_LOAD(src + 2 * r + o1); V64_FN(r1)(&b0, &a2);
        V64_MM(a0, a2); V64_MM(a0, a1); V64_MM(a1, a2);
        V64_STORE(dst + 0 * r + o1, a0); V64_STORE(dst + 1 * r + o1, a1); V64_STORE(dst + 2 * r + o1, a2);
        V64_MM(b0, b2); V64_MM(b0, b1); V64_MM(b1, b2);
        V64_STORE(dst + 0 * r + o2, b0); V64_STORE(dst + 1 * r + o2, b1); V64_STORE(dst + 2 * r + o2, b2);
    }
}

TTSORT_NOINLINE static void V64_FN(r1_st6)(const V64_TY *src, V64_TY *dst, long long R) {
    long long r = R * 2;
#ifdef V64_REGS_32
    for (long long i = 0; i < (R >> 1); i++) {
        long long o1 = i * 2, o2 = (R - 1 - i) * 2;
        V64_VEC a0 = V64_LOAD(src + 0 * r + o1), b5 = V64_LOAD(src + 5 * r + o2); V64_FN(r1)(&a0, &b5);
        V64_VEC a1 = V64_LOAD(src + 1 * r + o1), b4 = V64_LOAD(src + 4 * r + o2); V64_FN(r1)(&a1, &b4);
        V64_VEC a2 = V64_LOAD(src + 2 * r + o1), b3 = V64_LOAD(src + 3 * r + o2); V64_FN(r1)(&a2, &b3);
        V64_VEC b0 = V64_LOAD(src + 0 * r + o2), a5 = V64_LOAD(src + 5 * r + o1); V64_FN(r1)(&b0, &a5);
        V64_VEC b1 = V64_LOAD(src + 1 * r + o2), a4 = V64_LOAD(src + 4 * r + o1); V64_FN(r1)(&b1, &a4);
        V64_VEC b2 = V64_LOAD(src + 2 * r + o2), a3 = V64_LOAD(src + 3 * r + o1); V64_FN(r1)(&b2, &a3);
        V64_MM(a0, a3); V64_MM(a1, a4); V64_MM(a2, a5);
        V64_MM(a0, a2); V64_MM(a0, a1); V64_MM(a1, a2);
        V64_MM(a3, a5); V64_MM(a3, a4); V64_MM(a4, a5);
        V64_STORE(dst + 0 * r + o1, a0); V64_STORE(dst + 1 * r + o1, a1); V64_STORE(dst + 2 * r + o1, a2);
        V64_STORE(dst + 3 * r + o1, a3); V64_STORE(dst + 4 * r + o1, a4); V64_STORE(dst + 5 * r + o1, a5);
        V64_MM(b0, b3); V64_MM(b1, b4); V64_MM(b2, b5);
        V64_MM(b0, b2); V64_MM(b0, b1); V64_MM(b1, b2);
        V64_MM(b3, b5); V64_MM(b3, b4); V64_MM(b4, b5);
        V64_STORE(dst + 0 * r + o2, b0); V64_STORE(dst + 1 * r + o2, b1); V64_STORE(dst + 2 * r + o2, b2);
        V64_STORE(dst + 3 * r + o2, b3); V64_STORE(dst + 4 * r + o2, b4); V64_STORE(dst + 5 * r + o2, b5);
    }
#else
    long long r2 = r * 2, r3 = r * 3;
    TTSORT_ALIGN64 V64_TY tb[12];
    const V64_TY *s1 = src, *s2 = src + (R - 1) * 2;
    V64_TY *d1 = dst, *d2 = dst + (R - 1) * 2;
    for (long long i = 0; i < (R >> 1); i++, s1 += 2, s2 -= 2, d1 += 2, d2 -= 2) {
        const V64_TY *s1h = s1 + r3, *s2h = s2 + r3;
        V64_VEC a0 = V64_LOAD(s1),      t0 = V64_LOAD(s2h + r2); V64_FN(r1)(&a0, &t0); V64_STORE(tb + 10, t0);
        V64_VEC a1 = V64_LOAD(s1 + r),  t1 = V64_LOAD(s2h + r);  V64_FN(r1)(&a1, &t1); V64_STORE(tb + 8,  t1);
        V64_VEC a2 = V64_LOAD(s1 + r2), t2 = V64_LOAD(s2h);      V64_FN(r1)(&a2, &t2); V64_STORE(tb + 6,  t2);
        V64_VEC a5 = V64_LOAD(s1h + r2); t0 = V64_LOAD(s2);      V64_FN(r1)(&t0, &a5); V64_STORE(tb + 0,  t0);
        V64_VEC a4 = V64_LOAD(s1h + r);  t1 = V64_LOAD(s2 + r);  V64_FN(r1)(&t1, &a4); V64_STORE(tb + 2,  t1);
        V64_VEC a3 = V64_LOAD(s1h);      t2 = V64_LOAD(s2 + r2); V64_FN(r1)(&t2, &a3); V64_STORE(tb + 4,  t2);
        V64_MM(a0, a3); V64_MM(a1, a4); V64_MM(a2, a5);
        V64_MM(a0, a2); V64_MM(a0, a1); V64_MM(a1, a2);
        V64_MM(a3, a5); V64_MM(a3, a4); V64_MM(a4, a5);
        V64_TY *d1h = d1 + r3;
        V64_STORE(d1, a0); V64_STORE(d1 + r, a1); V64_STORE(d1 + r2, a2);
        V64_STORE(d1h, a3); V64_STORE(d1h + r, a4); V64_STORE(d1h + r2, a5);
        a0 = V64_LOAD(tb + 0); a1 = V64_LOAD(tb + 2); a2 = V64_LOAD(tb + 4);
        a3 = V64_LOAD(tb + 6); a4 = V64_LOAD(tb + 8); a5 = V64_LOAD(tb + 10);
        V64_MM(a0, a3); V64_MM(a1, a4); V64_MM(a2, a5);
        V64_MM(a0, a2); V64_MM(a0, a1); V64_MM(a1, a2);
        V64_MM(a3, a5); V64_MM(a3, a4); V64_MM(a4, a5);
        V64_TY *d2h = d2 + r3;
        V64_STORE(d2, a0); V64_STORE(d2 + r, a1); V64_STORE(d2 + r2, a2);
        V64_STORE(d2h, a3); V64_STORE(d2h + r, a4); V64_STORE(d2h + r2, a5);
    }
    ttsort_secure_zero(tb, sizeof tb);
#endif
}

#ifdef V64_REGS_32
/* Zero-stack 16-register 4-stage 16-way fused bitonic-R pass for 32-reg NEON. */
TTSORT_NOINLINE static void V64_FN(r1_4st16)(const V64_TY *src, V64_TY *dst, long long M) {
    long long P = M >> 4, p = P * 2;
    for (long long i = 0; i < (P >> 1); i++) {
        long long o1 = i * 2, o2 = (P - 1 - i) * 2;
        const V64_TY *s1 = src + o1, *s2 = src + o2;
        V64_TY *d1 = dst + o1, *d2 = dst + o2;
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
        __asm__("" : "+r"(s1), "+r"(s2), "+r"(d1), "+r"(d2));
#endif
        V64_VEC a0  = V64_LOAD(s1 + 0 * p),  t = V64_LOAD(s2 + 15 * p); V64_FN(r1)(&a0,  &t); V64_STORE(d2 + 15 * p, t);
        V64_VEC a1  = V64_LOAD(s1 + 1 * p);  t = V64_LOAD(s2 + 14 * p); V64_FN(r1)(&a1,  &t); V64_STORE(d2 + 14 * p, t); V64_BARRIER();
        V64_VEC a2  = V64_LOAD(s1 + 2 * p);  t = V64_LOAD(s2 + 13 * p); V64_FN(r1)(&a2,  &t); V64_STORE(d2 + 13 * p, t);
        V64_VEC a3  = V64_LOAD(s1 + 3 * p);  t = V64_LOAD(s2 + 12 * p); V64_FN(r1)(&a3,  &t); V64_STORE(d2 + 12 * p, t); V64_BARRIER();
        V64_VEC a4  = V64_LOAD(s1 + 4 * p);  t = V64_LOAD(s2 + 11 * p); V64_FN(r1)(&a4,  &t); V64_STORE(d2 + 11 * p, t);
        V64_VEC a5  = V64_LOAD(s1 + 5 * p);  t = V64_LOAD(s2 + 10 * p); V64_FN(r1)(&a5,  &t); V64_STORE(d2 + 10 * p, t); V64_BARRIER();
        V64_VEC a6  = V64_LOAD(s1 + 6 * p);  t = V64_LOAD(s2 + 9 * p);  V64_FN(r1)(&a6,  &t); V64_STORE(d2 + 9 * p,  t);
        V64_VEC a7  = V64_LOAD(s1 + 7 * p);  t = V64_LOAD(s2 + 8 * p);  V64_FN(r1)(&a7,  &t); V64_STORE(d2 + 8 * p,  t); V64_BARRIER();
        V64_VEC a15 = V64_LOAD(s1 + 15 * p); t = V64_LOAD(s2 + 0 * p);  V64_FN(r1)(&t, &a15); V64_STORE(d2 + 0 * p,  t);
        V64_VEC a14 = V64_LOAD(s1 + 14 * p); t = V64_LOAD(s2 + 1 * p);  V64_FN(r1)(&t, &a14); V64_STORE(d2 + 1 * p,  t); V64_BARRIER();
        V64_VEC a13 = V64_LOAD(s1 + 13 * p); t = V64_LOAD(s2 + 2 * p);  V64_FN(r1)(&t, &a13); V64_STORE(d2 + 2 * p,  t);
        V64_VEC a12 = V64_LOAD(s1 + 12 * p); t = V64_LOAD(s2 + 3 * p);  V64_FN(r1)(&t, &a12); V64_STORE(d2 + 3 * p,  t); V64_BARRIER();
        V64_VEC a11 = V64_LOAD(s1 + 11 * p); t = V64_LOAD(s2 + 4 * p);  V64_FN(r1)(&t, &a11); V64_STORE(d2 + 4 * p,  t);
        V64_VEC a10 = V64_LOAD(s1 + 10 * p); t = V64_LOAD(s2 + 5 * p);  V64_FN(r1)(&t, &a10); V64_STORE(d2 + 5 * p,  t); V64_BARRIER();
        V64_VEC a9  = V64_LOAD(s1 + 9 * p);  t = V64_LOAD(s2 + 6 * p);  V64_FN(r1)(&t, &a9);  V64_STORE(d2 + 6 * p,  t);
        V64_VEC a8  = V64_LOAD(s1 + 8 * p);  t = V64_LOAD(s2 + 7 * p);  V64_FN(r1)(&t, &a8);  V64_STORE(d2 + 7 * p,  t);
        V64_BARRIER();
        V64_MM(a0, a8);  V64_MM(a1, a9);  V64_MM(a2, a10); V64_MM(a3, a11); V64_BARRIER();
        V64_MM(a4, a12); V64_MM(a5, a13); V64_MM(a6, a14); V64_MM(a7, a15); V64_BARRIER();
        V64_MM(a0, a4);  V64_MM(a1, a5);  V64_MM(a2, a6);  V64_MM(a3, a7); V64_BARRIER();
        V64_MM(a8, a12); V64_MM(a9, a13); V64_MM(a10, a14); V64_MM(a11, a15); V64_BARRIER();
        V64_MM(a0, a2);  V64_MM(a1, a3);  V64_MM(a4, a6);  V64_MM(a5, a7); V64_BARRIER();
        V64_MM(a8, a10); V64_MM(a9, a11); V64_MM(a12, a14); V64_MM(a13, a15); V64_BARRIER();
        V64_MM(a0, a1);  V64_MM(a2, a3);  V64_MM(a4, a5);  V64_MM(a6, a7); V64_BARRIER();
        V64_MM(a8, a9);  V64_MM(a10, a11); V64_MM(a12, a13); V64_MM(a14, a15); V64_BARRIER();
        V64_STORE(d1 + 0 * p, a0);   V64_STORE(d1 + 1 * p, a1);
        V64_STORE(d1 + 2 * p, a2);   V64_STORE(d1 + 3 * p, a3);
        V64_STORE(d1 + 4 * p, a4);   V64_STORE(d1 + 5 * p, a5);
        V64_STORE(d1 + 6 * p, a6);   V64_STORE(d1 + 7 * p, a7);
        V64_STORE(d1 + 8 * p, a8);   V64_STORE(d1 + 9 * p, a9);
        V64_STORE(d1 + 10 * p, a10); V64_STORE(d1 + 11 * p, a11);
        V64_STORE(d1 + 12 * p, a12); V64_STORE(d1 + 13 * p, a13);
        V64_STORE(d1 + 14 * p, a14); V64_STORE(d1 + 15 * p, a15);
        V64_BARRIER();
        a0  = V64_LOAD(d2 + 0 * p);  a1  = V64_LOAD(d2 + 1 * p);
        a2  = V64_LOAD(d2 + 2 * p);  a3  = V64_LOAD(d2 + 3 * p);
        a4  = V64_LOAD(d2 + 4 * p);  a5  = V64_LOAD(d2 + 5 * p);
        a6  = V64_LOAD(d2 + 6 * p);  a7  = V64_LOAD(d2 + 7 * p);
        a8  = V64_LOAD(d2 + 8 * p);  a9  = V64_LOAD(d2 + 9 * p);
        a10 = V64_LOAD(d2 + 10 * p); a11 = V64_LOAD(d2 + 11 * p);
        a12 = V64_LOAD(d2 + 12 * p); a13 = V64_LOAD(d2 + 13 * p);
        a14 = V64_LOAD(d2 + 14 * p); a15 = V64_LOAD(d2 + 15 * p);
        V64_MM(a0, a8);  V64_MM(a1, a9);  V64_MM(a2, a10); V64_MM(a3, a11); V64_BARRIER();
        V64_MM(a4, a12); V64_MM(a5, a13); V64_MM(a6, a14); V64_MM(a7, a15); V64_BARRIER();
        V64_MM(a0, a4);  V64_MM(a1, a5);  V64_MM(a2, a6);  V64_MM(a3, a7); V64_BARRIER();
        V64_MM(a8, a12); V64_MM(a9, a13); V64_MM(a10, a14); V64_MM(a11, a15); V64_BARRIER();
        V64_MM(a0, a2);  V64_MM(a1, a3);  V64_MM(a4, a6);  V64_MM(a5, a7); V64_BARRIER();
        V64_MM(a8, a10); V64_MM(a9, a11); V64_MM(a12, a14); V64_MM(a13, a15); V64_BARRIER();
        V64_MM(a0, a1);  V64_MM(a2, a3);  V64_MM(a4, a5);  V64_MM(a6, a7); V64_BARRIER();
        V64_MM(a8, a9);  V64_MM(a10, a11); V64_MM(a12, a13); V64_MM(a14, a15); V64_BARRIER();
        V64_STORE(d2 + 0 * p, a0);   V64_STORE(d2 + 1 * p, a1);
        V64_STORE(d2 + 2 * p, a2);   V64_STORE(d2 + 3 * p, a3);
        V64_STORE(d2 + 4 * p, a4);   V64_STORE(d2 + 5 * p, a5);
        V64_STORE(d2 + 6 * p, a6);   V64_STORE(d2 + 7 * p, a7);
        V64_STORE(d2 + 8 * p, a8);   V64_STORE(d2 + 9 * p, a9);
        V64_STORE(d2 + 10 * p, a10); V64_STORE(d2 + 11 * p, a11);
        V64_STORE(d2 + 12 * p, a12); V64_STORE(d2 + 13 * p, a13);
        V64_STORE(d2 + 14 * p, a14); V64_STORE(d2 + 15 * p, a15);
    }
}

/* Zero-stack 12-register 12-way cyclic (st3 + 2-stage) bitonic-R pass for 32-reg NEON. */
TTSORT_NOINLINE static void V64_FN(r1_st12)(const V64_TY *src, V64_TY *dst, long long S) {
    long long s = S * 2;
    for (long long i = 0; i < (S >> 1); i++) {
        long long o1 = i * 2, o2 = (S - 1 - i) * 2;
        V64_VEC a0  = V64_LOAD(src + 0 * s + o1),  t = V64_LOAD(src + 11 * s + o2); V64_FN(r1)(&a0,  &t); V64_STORE(dst + 11 * s + o2, t);
        V64_VEC a1  = V64_LOAD(src + 1 * s + o1);  t = V64_LOAD(src + 10 * s + o2); V64_FN(r1)(&a1,  &t); V64_STORE(dst + 10 * s + o2, t);
        V64_VEC a2  = V64_LOAD(src + 2 * s + o1);  t = V64_LOAD(src + 9 * s + o2);  V64_FN(r1)(&a2,  &t); V64_STORE(dst + 9 * s + o2,  t);
        V64_VEC a3  = V64_LOAD(src + 3 * s + o1);  t = V64_LOAD(src + 8 * s + o2);  V64_FN(r1)(&a3,  &t); V64_STORE(dst + 8 * s + o2,  t);
        V64_VEC a4  = V64_LOAD(src + 4 * s + o1);  t = V64_LOAD(src + 7 * s + o2);  V64_FN(r1)(&a4,  &t); V64_STORE(dst + 7 * s + o2,  t);
        V64_VEC a5  = V64_LOAD(src + 5 * s + o1);  t = V64_LOAD(src + 6 * s + o2);  V64_FN(r1)(&a5,  &t); V64_STORE(dst + 6 * s + o2,  t);
        V64_VEC a11 = V64_LOAD(src + 11 * s + o1); t = V64_LOAD(src + 0 * s + o2);  V64_FN(r1)(&t, &a11); V64_STORE(dst + 0 * s + o2,  t);
        V64_VEC a10 = V64_LOAD(src + 10 * s + o1); t = V64_LOAD(src + 1 * s + o2);  V64_FN(r1)(&t, &a10); V64_STORE(dst + 1 * s + o2,  t);
        V64_VEC a9  = V64_LOAD(src + 9 * s + o1);  t = V64_LOAD(src + 2 * s + o2);  V64_FN(r1)(&t, &a9);  V64_STORE(dst + 2 * s + o2,  t);
        V64_VEC a8  = V64_LOAD(src + 8 * s + o1);  t = V64_LOAD(src + 3 * s + o2);  V64_FN(r1)(&t, &a8);  V64_STORE(dst + 3 * s + o2,  t);
        V64_VEC a7  = V64_LOAD(src + 7 * s + o1);  t = V64_LOAD(src + 4 * s + o2);  V64_FN(r1)(&t, &a7);  V64_STORE(dst + 4 * s + o2,  t);
        V64_VEC a6  = V64_LOAD(src + 6 * s + o1);  t = V64_LOAD(src + 5 * s + o2);  V64_FN(r1)(&t, &a6);  V64_STORE(dst + 5 * s + o2,  t);
        V64_BARRIER();
        V64_MM(a0, a8); V64_MM(a1, a9); V64_MM(a2, a10); V64_MM(a3, a11);
        V64_MM(a0, a4); V64_MM(a1, a5); V64_MM(a2, a6);  V64_MM(a3, a7);
        V64_MM(a4, a8); V64_MM(a5, a9); V64_MM(a6, a10); V64_MM(a7, a11);
        V64_MM(a0, a2); V64_MM(a1, a3); V64_MM(a0, a1);  V64_MM(a2, a3);
        V64_MM(a4, a6); V64_MM(a5, a7); V64_MM(a4, a5);  V64_MM(a6, a7);
        V64_MM(a8, a10); V64_MM(a9, a11); V64_MM(a8, a9); V64_MM(a10, a11);
        V64_STORE(dst + 0 * s + o1, a0);   V64_STORE(dst + 1 * s + o1, a1);
        V64_STORE(dst + 2 * s + o1, a2);   V64_STORE(dst + 3 * s + o1, a3);
        V64_STORE(dst + 4 * s + o1, a4);   V64_STORE(dst + 5 * s + o1, a5);
        V64_STORE(dst + 6 * s + o1, a6);   V64_STORE(dst + 7 * s + o1, a7);
        V64_STORE(dst + 8 * s + o1, a8);   V64_STORE(dst + 9 * s + o1, a9);
        V64_STORE(dst + 10 * s + o1, a10); V64_STORE(dst + 11 * s + o1, a11);
        V64_BARRIER();
        a0  = V64_LOAD(dst + 0 * s + o2);  a1  = V64_LOAD(dst + 1 * s + o2);
        a2  = V64_LOAD(dst + 2 * s + o2);  a3  = V64_LOAD(dst + 3 * s + o2);
        a4  = V64_LOAD(dst + 4 * s + o2);  a5  = V64_LOAD(dst + 5 * s + o2);
        a6  = V64_LOAD(dst + 6 * s + o2);  a7  = V64_LOAD(dst + 7 * s + o2);
        a8  = V64_LOAD(dst + 8 * s + o2);  a9  = V64_LOAD(dst + 9 * s + o2);
        a10 = V64_LOAD(dst + 10 * s + o2); a11 = V64_LOAD(dst + 11 * s + o2);
        V64_MM(a0, a8); V64_MM(a1, a9); V64_MM(a2, a10); V64_MM(a3, a11);
        V64_MM(a0, a4); V64_MM(a1, a5); V64_MM(a2, a6);  V64_MM(a3, a7);
        V64_MM(a4, a8); V64_MM(a5, a9); V64_MM(a6, a10); V64_MM(a7, a11);
        V64_MM(a0, a2); V64_MM(a1, a3); V64_MM(a0, a1);  V64_MM(a2, a3);
        V64_MM(a4, a6); V64_MM(a5, a7); V64_MM(a4, a5);  V64_MM(a6, a7);
        V64_MM(a8, a10); V64_MM(a9, a11); V64_MM(a8, a9); V64_MM(a10, a11);
        V64_STORE(dst + 0 * s + o2, a0);   V64_STORE(dst + 1 * s + o2, a1);
        V64_STORE(dst + 2 * s + o2, a2);   V64_STORE(dst + 3 * s + o2, a3);
        V64_STORE(dst + 4 * s + o2, a4);   V64_STORE(dst + 5 * s + o2, a5);
        V64_STORE(dst + 6 * s + o2, a6);   V64_STORE(dst + 7 * s + o2, a7);
        V64_STORE(dst + 8 * s + o2, a8);   V64_STORE(dst + 9 * s + o2, a9);
        V64_STORE(dst + 10 * s + o2, a10); V64_STORE(dst + 11 * s + o2, a11);
    }
}
#endif

static void V64_FN(vpm_finish_buf_3x_ex)(V64_TY *x, V64_TY *tmp, long long M, int down,
                                         int xor_in, int xor_out) {
#ifdef V64_EMIT_FUSED_U64
    if (xor_in) V64_FN(vpm_vsort_xor)(x, M);
    else
#else
    (void)xor_in; (void)xor_out;
#endif
    V64_FN(vpm_vsort)(x, M);
    int ctz = ttsort_ctz64((uint64_t)M);
#ifdef V64_REGS_32
    if (ctz >= 5) {
        long long S = 1LL << (ctz - 2), s = S * 2;
        V64_FN(r1_st12)(x, tmp, S);
        for (int i = 0; i < 12; i++)
            V64_FN(vmerge_transpose)(tmp + s * i, x, S, M, S * i, down);
        return;
    }
    if (ctz == 4) {
        long long R = 8, r = 16;
        V64_FN(r1_st6)(x, tmp, R);
        for (int i = 0; i < 6; i++)
            V64_FN(vmerge_transpose)(tmp + r * i, x, R, M, R * i, down);
        return;
    }
#else
    int mod3 = ctz - 3 * ((ctz * 43) >> 7);
    if (mod3 == 1 && ctz >= 4) {
        long long R = 1LL << (ctz - 1), r = R * 2;
        V64_FN(r1_st6)(x, tmp, R);
#ifdef V64_EMIT_FUSED_U64
        if (xor_out) {
            for (int i = 0; i < 6; i++)
                V64_FN(vmerge_transpose_xor)(tmp + r * i, x, R, M, R * i, down);
            return;
        }
#endif
        for (int i = 0; i < 6; i++)
            V64_FN(vmerge_transpose)(tmp + r * i, x, R, M, R * i, down);
        return;
    }
#endif
    long long R = 1LL << ctz, r = R * 2;
    V64_FN(r1_st3)(x, tmp, R);
#ifdef V64_EMIT_FUSED_U64
    if (xor_out) {
        for (int i = 0; i < 3; i++)
            V64_FN(vmerge_transpose_xor)(tmp + r * i, x, R, M, R * i, down);
        return;
    }
#endif
    for (int i = 0; i < 3; i++)
        V64_FN(vmerge_transpose)(tmp + r * i, x, R, M, R * i, down);
}

static void V64_FN(vpm_finish_buf_ex)(V64_TY *x, V64_TY *tmp, long long M, int down,
                                      int xor_in, int xor_out) {
#ifdef V64_EMIT_FUSED_U64
    if (xor_in) V64_FN(vpm_vsort_xor)(x, M);
    else
#else
    (void)xor_in; (void)xor_out;
#endif
    V64_FN(vpm_vsort)(x, M);
    if (M == 32) {
        long long Q = M >> 2, q = Q * 2;
        V64_FN(r1_2st4)(x, tmp, M);
#ifdef V64_EMIT_FUSED_U64
        if (xor_out) {
            for (int i = 0; i < 4; i++)
                V64_FN(vmerge_transpose_xor)(tmp + q * i, x, Q, M, Q * i, down);
            return;
        }
#endif
        for (int i = 0; i < 4; i++)
            V64_FN(vmerge_transpose)(tmp + q * i, x, Q, M, Q * i, down);
        return;
    }
#ifdef V64_REGS_32
    if (M >= 128) {
        long long P = M >> 4, p = P * 2;
        V64_FN(r1_4st16)(x, tmp, M);
        for (int i = 0; i < 16; i++)
            V64_FN(vmerge_transpose)(tmp + p * i, x, P, M, P * i, down);
        return;
    }
#endif
    if (M >= 64) {
        long long P = M >> 3, p = P * 2;
        V64_FN(r1_3st8)(x, tmp, M);
#ifdef V64_EMIT_FUSED_U64
        if (xor_out) {
            for (int i = 0; i < 8; i++)
                V64_FN(vmerge_transpose_xor)(tmp + p * i, x, P, M, P * i, down);
            return;
        }
#endif
        for (int i = 0; i < 8; i++)
            V64_FN(vmerge_transpose)(tmp + p * i, x, P, M, P * i, down);
        return;
    }
    for (long long k = 0; k < (M >> 1); k++) {
        V64_VEC vk = V64_LOAD(x + 2 * k), vm = V64_LOAD(x + 2 * (M - 1 - k));
        V64_FN(r1)(&vk, &vm);
        V64_STORE(tmp + 2 * k, vk); V64_STORE(tmp + 2 * (M - 1 - k), vm);
    }
#ifdef V64_EMIT_FUSED_U64
    if (xor_out) { V64_FN(vmerge_transpose_xor)(tmp, x, M, M, 0, down); return; }
#endif
    V64_FN(vmerge_transpose)(tmp, x, M, M, 0, down);
}

#define DEF_V64_VPM_LEAF(NAME, FINISH_FN, BUF_N) \
TTSORT_NOINLINE static void V64_FN(NAME)(V64_TY *x, long long n, int down, int xor_in, int xor_out) { \
    TTSORT_ALIGN64 V64_TY tmp[BUF_N]; \
    V64_FN(FINISH_FN)(x, tmp, n >> 1, down, xor_in, xor_out); \
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp); \
}

DEF_V64_VPM_LEAF(vpm_leaf_small,    vpm_finish_buf_ex,    256)
DEF_V64_VPM_LEAF(vpm_leaf_small_3x, vpm_finish_buf_3x_ex, 192)
#endif
#if TTSORT_MAX_STACK_BYTES >= 4096
DEF_V64_VPM_LEAF(vpm_leaf_med_3x,   vpm_finish_buf_3x_ex, 384)
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
DEF_V64_VPM_LEAF(vpm_leaf_l1,       vpm_finish_buf_ex,    4096)
DEF_V64_VPM_LEAF(vpm_leaf_l1_3x,    vpm_finish_buf_3x_ex, 3072)
#elif TTSORT_MAX_STACK_BYTES >= 16384
DEF_V64_VPM_LEAF(vpm_leaf_l1,       vpm_finish_buf_ex,    2048)
DEF_V64_VPM_LEAF(vpm_leaf_l1_3x,    vpm_finish_buf_3x_ex, 1536)
#endif
#if TTSORT_MAX_STACK_BYTES >= 2048
#undef DEF_V64_VPM_LEAF
#endif

static int V64_FN(vpm_sort_3pow2_ex)(V64_TY *x, long long n, int down, int xor_in, int xor_out) {
    if (n < 96) return 0;
#if TTSORT_MAX_STACK_BYTES >= 2048
    if (n <= 192) { V64_FN(vpm_leaf_small_3x)(x, n, down, xor_in, xor_out); return 1; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n <= 384) { V64_FN(vpm_leaf_med_3x)(x, n, down, xor_in, xor_out); return 1; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 3072) { V64_FN(vpm_leaf_l1_3x)(x, n, down, xor_in, xor_out); return 1; }
#elif TTSORT_MAX_STACK_BYTES >= 16384
    if (n <= 1536) { V64_FN(vpm_leaf_l1_3x)(x, n, down, xor_in, xor_out); return 1; }
#endif
    (void)x; (void)down; (void)xor_in; (void)xor_out;
    return 0;
}

#ifndef V64_SKIP_SIGNED_PUB
static int V64_FN(vpm_sort_3pow2)(V64_TY *x, long long n, int down) {
    return V64_FN(vpm_sort_3pow2_ex)(x, n, down, 0, 0);
}
#endif

#define V64_V_FINISH_PAIR(a, b, down) do { \
    V64_VEC v64_u0 = V64_ZIP1((a), (b)), v64_u1 = V64_ZIP2((a), (b)); \
    if (!(down)) { V64_MM(v64_u0, v64_u1); } else { V64_MM(v64_u1, v64_u0); } \
    (a) = V64_ZIP1(v64_u0, v64_u1); \
    (b) = V64_ZIP2(v64_u0, v64_u1); \
} while (0)

#define V64_FINISH_PAIR_STORE_X(p, a, b, down, XOR_OUT) do { \
    V64_V_FINISH_PAIR((a), (b), (down)); \
    if (XOR_OUT) { \
        V64_VEC v64_sm = V64_SET1((V64_TY)V64_SIGN_U64); \
        (a) = V64_XOR((a), v64_sm); (b) = V64_XOR((b), v64_sm); \
    } \
    V64_STORE((p) + 0, (a)); V64_STORE((p) + 2, (b)); \
} while (0)

#define V64_FINISH_PAIR_STORE(p, a, b, down) V64_FINISH_PAIR_STORE_X(p, a, b, down, 0)

#define DEF_V64_V_SMALL(V4, V8, V16, XOR_OUT) \
TTSORT_NOINLINE static void V64_FN(V4)(V64_TY *x, int down) { \
    V64_VEC v0 = V64_LOAD(x), v1 = V64_LOAD(x + 2); \
    if (!down) { V64_MM(v0, v1); V64_FINISH_PAIR_STORE_X(x, v0, v1, 0, XOR_OUT); } \
    else       { V64_MM(v1, v0); V64_FINISH_PAIR_STORE_X(x, v0, v1, 1, XOR_OUT); } \
} \
TTSORT_NOINLINE static void V64_FN(V8)(V64_TY *x, int down) { \
    V64_VEC v0 = V64_LOAD(x + 0), v1 = V64_LOAD(x + 2); \
    V64_VEC v2 = V64_LOAD(x + 4), v3 = V64_LOAD(x + 6); \
    if (!down) { \
        V64_MM(v0, v2); V64_MM(v1, v3); V64_MM(v0, v1); V64_MM(v2, v3); \
        V64_FINISH_PAIR_STORE_X(x + 0, v0, v1, 0, XOR_OUT); \
        V64_FINISH_PAIR_STORE_X(x + 4, v2, v3, 0, XOR_OUT); \
    } else { \
        V64_MM(v2, v0); V64_MM(v3, v1); V64_MM(v1, v0); V64_MM(v3, v2); \
        V64_FINISH_PAIR_STORE_X(x + 0, v0, v1, 1, XOR_OUT); \
        V64_FINISH_PAIR_STORE_X(x + 4, v2, v3, 1, XOR_OUT); \
    } \
} \
TTSORT_NOINLINE static void V64_FN(V16)(V64_TY *x, int down) { \
    V64_VEC v0 = V64_LOAD(x + 0),  v1 = V64_LOAD(x + 2); \
    V64_VEC v2 = V64_LOAD(x + 4),  v3 = V64_LOAD(x + 6); \
    V64_VEC v4 = V64_LOAD(x + 8),  v5 = V64_LOAD(x + 10); \
    V64_VEC v6 = V64_LOAD(x + 12), v7 = V64_LOAD(x + 14); \
    if (!down) { \
        V64_MM(v0, v4); V64_MM(v1, v5); V64_MM(v2, v6); V64_MM(v3, v7); \
        V64_MM(v0, v2); V64_MM(v1, v3); V64_MM(v4, v6); V64_MM(v5, v7); \
        V64_MM(v0, v1); V64_MM(v2, v3); V64_MM(v4, v5); V64_MM(v6, v7); \
        V64_FINISH_PAIR_STORE_X(x + 0,  v0, v1, 0, XOR_OUT); \
        V64_FINISH_PAIR_STORE_X(x + 4,  v2, v3, 0, XOR_OUT); \
        V64_FINISH_PAIR_STORE_X(x + 8,  v4, v5, 0, XOR_OUT); \
        V64_FINISH_PAIR_STORE_X(x + 12, v6, v7, 0, XOR_OUT); \
    } else { \
        V64_MM(v4, v0); V64_MM(v5, v1); V64_MM(v6, v2); V64_MM(v7, v3); \
        V64_MM(v2, v0); V64_MM(v3, v1); V64_MM(v6, v4); V64_MM(v7, v5); \
        V64_MM(v1, v0); V64_MM(v3, v2); V64_MM(v5, v4); V64_MM(v7, v6); \
        V64_FINISH_PAIR_STORE_X(x + 0,  v0, v1, 1, XOR_OUT); \
        V64_FINISH_PAIR_STORE_X(x + 4,  v2, v3, 1, XOR_OUT); \
        V64_FINISH_PAIR_STORE_X(x + 8,  v4, v5, 1, XOR_OUT); \
        V64_FINISH_PAIR_STORE_X(x + 12, v6, v7, 1, XOR_OUT); \
    } \
}

DEF_V64_V_SMALL(V_4, V_8, V_16, 0)
#ifdef V64_EMIT_FUSED_U64
DEF_V64_V_SMALL(V_4_xout, V_8_xout, V_16_xout, 1)
#endif
#undef DEF_V64_V_SMALL
#ifdef V64_REGS_32
#define V64_V32_BODY(p, v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15, down) do { \
    if (!(down)) { \
        V64_MM(v0, v8);  V64_MM(v1, v9);  V64_MM(v2, v10); V64_MM(v3, v11); \
        V64_MM(v4, v12); V64_MM(v5, v13); V64_MM(v6, v14); V64_MM(v7, v15); \
        V64_MM(v0, v4);  V64_MM(v1, v5);  V64_MM(v2, v6);  V64_MM(v3, v7); \
        V64_MM(v8, v12); V64_MM(v9, v13); V64_MM(v10, v14); V64_MM(v11, v15); \
        V64_MM(v0, v2);  V64_MM(v1, v3);  V64_MM(v4, v6);  V64_MM(v5, v7); \
        V64_MM(v8, v10); V64_MM(v9, v11); V64_MM(v12, v14); V64_MM(v13, v15); \
        V64_MM(v0, v1);  V64_MM(v2, v3);  V64_MM(v4, v5);  V64_MM(v6, v7); \
        V64_MM(v8, v9);  V64_MM(v10, v11); V64_MM(v12, v13); V64_MM(v14, v15); \
        V64_FINISH_PAIR_STORE((p) + 0,  v0,  v1,  0); V64_FINISH_PAIR_STORE((p) + 4,  v2,  v3,  0); \
        V64_FINISH_PAIR_STORE((p) + 8,  v4,  v5,  0); V64_FINISH_PAIR_STORE((p) + 12, v6,  v7,  0); \
        V64_FINISH_PAIR_STORE((p) + 16, v8,  v9,  0); V64_FINISH_PAIR_STORE((p) + 20, v10, v11, 0); \
        V64_FINISH_PAIR_STORE((p) + 24, v12, v13, 0); V64_FINISH_PAIR_STORE((p) + 28, v14, v15, 0); \
    } else { \
        V64_MM(v8, v0);  V64_MM(v9, v1);  V64_MM(v10, v2); V64_MM(v11, v3); \
        V64_MM(v12, v4); V64_MM(v13, v5); V64_MM(v14, v6); V64_MM(v15, v7); \
        V64_MM(v4, v0);  V64_MM(v5, v1);  V64_MM(v6, v2);  V64_MM(v7, v3); \
        V64_MM(v12, v8); V64_MM(v13, v9); V64_MM(v14, v10); V64_MM(v15, v11); \
        V64_MM(v2, v0);  V64_MM(v3, v1);  V64_MM(v6, v4);  V64_MM(v7, v5); \
        V64_MM(v10, v8); V64_MM(v11, v9); V64_MM(v14, v12); V64_MM(v15, v13); \
        V64_MM(v1, v0);  V64_MM(v3, v2);  V64_MM(v5, v4);  V64_MM(v7, v6); \
        V64_MM(v9, v8);  V64_MM(v11, v10); V64_MM(v13, v12); V64_MM(v15, v14); \
        V64_FINISH_PAIR_STORE((p) + 0,  v0,  v1,  1); V64_FINISH_PAIR_STORE((p) + 4,  v2,  v3,  1); \
        V64_FINISH_PAIR_STORE((p) + 8,  v4,  v5,  1); V64_FINISH_PAIR_STORE((p) + 12, v6,  v7,  1); \
        V64_FINISH_PAIR_STORE((p) + 16, v8,  v9,  1); V64_FINISH_PAIR_STORE((p) + 20, v10, v11, 1); \
        V64_FINISH_PAIR_STORE((p) + 24, v12, v13, 1); V64_FINISH_PAIR_STORE((p) + 28, v14, v15, 1); \
    } \
} while (0)

TTSORT_NOINLINE static void V64_FN(V_32)(V64_TY *x, int down) {
    V64_VEC v0  = V64_LOAD(x + 0),  v1  = V64_LOAD(x + 2);
    V64_VEC v2  = V64_LOAD(x + 4),  v3  = V64_LOAD(x + 6);
    V64_VEC v4  = V64_LOAD(x + 8),  v5  = V64_LOAD(x + 10);
    V64_VEC v6  = V64_LOAD(x + 12), v7  = V64_LOAD(x + 14);
    V64_VEC v8  = V64_LOAD(x + 16), v9  = V64_LOAD(x + 18);
    V64_VEC v10 = V64_LOAD(x + 20), v11 = V64_LOAD(x + 22);
    V64_VEC v12 = V64_LOAD(x + 24), v13 = V64_LOAD(x + 26);
    V64_VEC v14 = V64_LOAD(x + 28), v15 = V64_LOAD(x + 30);
    if (!down) { V64_V32_BODY(x, v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15, 0); }
    else       { V64_V32_BODY(x, v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15, 1); }
}

#define V64_V64_PHASE(x, down) do { \
    V64_VEC v0  = V64_LOAD((x) + 0),  t = V64_LOAD((x) + 32); \
    if (!(down)) V64_MM(v0, t); else V64_MM(t, v0); V64_STORE((x) + 32, t); V64_BARRIER(); \
    V64_VEC v1  = V64_LOAD((x) + 2);  t = V64_LOAD((x) + 34); \
    if (!(down)) V64_MM(v1, t); else V64_MM(t, v1); V64_STORE((x) + 34, t); V64_BARRIER(); \
    V64_VEC v2  = V64_LOAD((x) + 4);  t = V64_LOAD((x) + 36); \
    if (!(down)) V64_MM(v2, t); else V64_MM(t, v2); V64_STORE((x) + 36, t); V64_BARRIER(); \
    V64_VEC v3  = V64_LOAD((x) + 6);  t = V64_LOAD((x) + 38); \
    if (!(down)) V64_MM(v3, t); else V64_MM(t, v3); V64_STORE((x) + 38, t); V64_BARRIER(); \
    V64_VEC v4  = V64_LOAD((x) + 8);  t = V64_LOAD((x) + 40); \
    if (!(down)) V64_MM(v4, t); else V64_MM(t, v4); V64_STORE((x) + 40, t); V64_BARRIER(); \
    V64_VEC v5  = V64_LOAD((x) + 10); t = V64_LOAD((x) + 42); \
    if (!(down)) V64_MM(v5, t); else V64_MM(t, v5); V64_STORE((x) + 42, t); V64_BARRIER(); \
    V64_VEC v6  = V64_LOAD((x) + 12); t = V64_LOAD((x) + 44); \
    if (!(down)) V64_MM(v6, t); else V64_MM(t, v6); V64_STORE((x) + 44, t); V64_BARRIER(); \
    V64_VEC v7  = V64_LOAD((x) + 14); t = V64_LOAD((x) + 46); \
    if (!(down)) V64_MM(v7, t); else V64_MM(t, v7); V64_STORE((x) + 46, t); V64_BARRIER(); \
    V64_VEC v8  = V64_LOAD((x) + 16); t = V64_LOAD((x) + 48); \
    if (!(down)) V64_MM(v8, t); else V64_MM(t, v8); V64_STORE((x) + 48, t); V64_BARRIER(); \
    V64_VEC v9  = V64_LOAD((x) + 18); t = V64_LOAD((x) + 50); \
    if (!(down)) V64_MM(v9, t); else V64_MM(t, v9); V64_STORE((x) + 50, t); V64_BARRIER(); \
    V64_VEC v10 = V64_LOAD((x) + 20); t = V64_LOAD((x) + 52); \
    if (!(down)) V64_MM(v10, t); else V64_MM(t, v10); V64_STORE((x) + 52, t); V64_BARRIER(); \
    V64_VEC v11 = V64_LOAD((x) + 22); t = V64_LOAD((x) + 54); \
    if (!(down)) V64_MM(v11, t); else V64_MM(t, v11); V64_STORE((x) + 54, t); V64_BARRIER(); \
    V64_VEC v12 = V64_LOAD((x) + 24); t = V64_LOAD((x) + 56); \
    if (!(down)) V64_MM(v12, t); else V64_MM(t, v12); V64_STORE((x) + 56, t); V64_BARRIER(); \
    V64_VEC v13 = V64_LOAD((x) + 26); t = V64_LOAD((x) + 58); \
    if (!(down)) V64_MM(v13, t); else V64_MM(t, v13); V64_STORE((x) + 58, t); V64_BARRIER(); \
    V64_VEC v14 = V64_LOAD((x) + 28); t = V64_LOAD((x) + 60); \
    if (!(down)) V64_MM(v14, t); else V64_MM(t, v14); V64_STORE((x) + 60, t); V64_BARRIER(); \
    V64_VEC v15 = V64_LOAD((x) + 30); t = V64_LOAD((x) + 62); \
    if (!(down)) V64_MM(v15, t); else V64_MM(t, v15); V64_STORE((x) + 62, t); V64_BARRIER(); \
    V64_V32_BODY((x), v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15, (down)); \
} while (0)

/* Fused 17-register zero-spill V_64 for 32-reg NEON (1.5 passes vs 2.0 + 3 calls). */
TTSORT_NOINLINE static void V64_FN(V_64)(V64_TY *x, int down) {
    if (!down) { V64_V64_PHASE(x, 0); }
    else       { V64_V64_PHASE(x, 1); }
    V64_FN(V_32)(x + 32, down);
}
#undef V64_V64_PHASE
#undef V64_V32_BODY

/* Zero-stack fused N=64 sort for 32-reg NEON (eliminates tmp[64] + secure_zero). */
TTSORT_NOINLINE static void V64_FN(sort_64)(V64_TY *x, int down) {
    V64_FN(sort_32)(x, !down);
    V64_FN(sort_32)(x + 32, down);
    V64_FN(V_64)(x, down);
}
#else
#define V64_V32_PHASE(x, down, XOR_OUT) do { \
    V64_VEC v0 = V64_LOAD((x) + 0),  b = V64_LOAD((x) + 16); \
    if (!(down)) V64_MM(v0, b); else V64_MM(b, v0); \
    V64_STORE((x) + 16, b); \
    V64_VEC v1 = V64_LOAD((x) + 2);  b = V64_LOAD((x) + 18); \
    if (!(down)) V64_MM(v1, b); else V64_MM(b, v1); \
    V64_STORE((x) + 18, b); \
    V64_VEC v2 = V64_LOAD((x) + 4);  b = V64_LOAD((x) + 20); \
    if (!(down)) V64_MM(v2, b); else V64_MM(b, v2); \
    V64_STORE((x) + 20, b); \
    V64_VEC v3 = V64_LOAD((x) + 6);  b = V64_LOAD((x) + 22); \
    if (!(down)) V64_MM(v3, b); else V64_MM(b, v3); \
    V64_STORE((x) + 22, b); \
    V64_VEC v4 = V64_LOAD((x) + 8);  b = V64_LOAD((x) + 24); \
    if (!(down)) V64_MM(v4, b); else V64_MM(b, v4); \
    V64_STORE((x) + 24, b); \
    V64_VEC v5 = V64_LOAD((x) + 10); b = V64_LOAD((x) + 26); \
    if (!(down)) V64_MM(v5, b); else V64_MM(b, v5); \
    V64_STORE((x) + 26, b); \
    V64_VEC v6 = V64_LOAD((x) + 12); b = V64_LOAD((x) + 28); \
    if (!(down)) V64_MM(v6, b); else V64_MM(b, v6); \
    V64_STORE((x) + 28, b); \
    V64_VEC v7 = V64_LOAD((x) + 14); b = V64_LOAD((x) + 30); \
    if (!(down)) V64_MM(v7, b); else V64_MM(b, v7); \
    V64_STORE((x) + 30, b); \
    V64_BARRIER(); \
    if (!(down)) { \
        V64_MM(v0, v4); V64_MM(v1, v5); V64_MM(v2, v6); V64_MM(v3, v7); \
        V64_MM(v0, v2); V64_MM(v1, v3); V64_MM(v4, v6); V64_MM(v5, v7); \
        V64_MM(v0, v1); V64_MM(v2, v3); V64_MM(v4, v5); V64_MM(v6, v7); \
        V64_FINISH_PAIR_STORE_X((x) + 0,  v0, v1, 0, XOR_OUT); \
        V64_FINISH_PAIR_STORE_X((x) + 4,  v2, v3, 0, XOR_OUT); \
        V64_FINISH_PAIR_STORE_X((x) + 8,  v4, v5, 0, XOR_OUT); \
        V64_FINISH_PAIR_STORE_X((x) + 12, v6, v7, 0, XOR_OUT); \
    } else { \
        V64_MM(v4, v0); V64_MM(v5, v1); V64_MM(v6, v2); V64_MM(v7, v3); \
        V64_MM(v2, v0); V64_MM(v3, v1); V64_MM(v6, v4); V64_MM(v7, v5); \
        V64_MM(v1, v0); V64_MM(v3, v2); V64_MM(v5, v4); V64_MM(v7, v6); \
        V64_FINISH_PAIR_STORE_X((x) + 0,  v0, v1, 1, XOR_OUT); \
        V64_FINISH_PAIR_STORE_X((x) + 4,  v2, v3, 1, XOR_OUT); \
        V64_FINISH_PAIR_STORE_X((x) + 8,  v4, v5, 1, XOR_OUT); \
        V64_FINISH_PAIR_STORE_X((x) + 12, v6, v7, 1, XOR_OUT); \
    } \
} while (0)

#define DEF_V64_V32_16REG(V32, V16, XOR_OUT) \
TTSORT_NOINLINE static void V64_FN(V32)(V64_TY *x, int down) { \
    if (!down) { V64_V32_PHASE(x, 0, XOR_OUT); } \
    else       { V64_V32_PHASE(x, 1, XOR_OUT); } \
    V64_FN(V16)(x + 16, down); \
}

/* Fused 9-register zero-spill V_32 on 16-register SSE4.2 (keeps v0..v7 live). */
DEF_V64_V32_16REG(V_32, V_16, 0)
#ifdef V64_EMIT_FUSED_U64
DEF_V64_V32_16REG(V_32_xout, V_16_xout, 1)
#endif
#undef DEF_V64_V32_16REG
#undef V64_V32_PHASE
#endif

#ifdef V64_REGS_32
#define V64_VPOW2_MID(V16, V32) \
    if (n == 32)  { V64_FN(V32)(x, down); return; } \
    if (n == 64)  { V64_FN(V_64)(x, down); return; } \
    if (n == 128) { V64_FN(2stage_4)(x, 32, down); for (int i = 0; i < 4; i++) V64_FN(V32)(x + 32 * i, down); return; }
#else
#define V64_VPOW2_MID(V16, V32) \
    if (n == 32) { V64_FN(V32)(x, down); return; } \
    if (n == 64) { V64_FN(2stage_4)(x, 16, down); for (int i = 0; i < 4; i++) V64_FN(V16)(x + 16 * i, down); return; }
#endif

#define DEF_V64_V_POW2(NAME, V4, V8, V16, V32, XOR_OUT) \
static void V64_FN(NAME)(V64_TY *x, long long n, int down) { \
    if (n <= 1) { if ((XOR_OUT) && n == 1) x[0] = (V64_TY)((uint64_t)x[0] ^ V64_SIGN_U64); return; } \
    if (n == 2) { \
        if (!down) V64_SMM(x[0], x[1]); else V64_SMM(x[1], x[0]); \
        if (XOR_OUT) { \
            x[0] = (V64_TY)((uint64_t)x[0] ^ V64_SIGN_U64); \
            x[1] = (V64_TY)((uint64_t)x[1] ^ V64_SIGN_U64); \
        } \
        return; \
    } \
    if (n == 4)  { V64_FN(V4)(x, down); return; } \
    if (n == 8)  { V64_FN(V8)(x, down); return; } \
    if (n == 16) { V64_FN(V16)(x, down); return; } \
    V64_VPOW2_MID(V16, V32) \
    if (n >= 32768) { \
        long long p = n >> 2; \
        V64_FN(2stage_4)(x, p, down); \
        for (int i = 0; i < 4; i++) V64_FN(NAME)(x + p * i, p, down); \
        return; \
    } \
    long long p = n >> 3; \
    if (!down) V64_FN(3stage_8_up)(x, p, p); else V64_FN(3stage_8_down)(x, p); \
    for (int i = 0; i < 8; i++) V64_FN(NAME)(x + p * i, p, down); \
}

DEF_V64_V_POW2(V_pow2, V_4, V_8, V_16, V_32, 0)
#ifdef V64_EMIT_FUSED_U64
DEF_V64_V_POW2(V_pow2_xout, V_4_xout, V_8_xout, V_16_xout, V_32_xout, 1)
#endif
#undef DEF_V64_V_POW2
#undef V64_VPOW2_MID

#if !defined(V64_SKIP_SIGNED_PUB) || TTSORT_MAX_STACK_BYTES >= 4096
static void V64_FN(sort_pow2)(V64_TY *x, long long n, int down) {
    if (n <= 1) return;
    if (n == 2)  { if (!down) V64_SMM(x[0], x[1]); else V64_SMM(x[1], x[0]); return; }
    if (n == 4)  { V64_FN(sort_4)(x, down); return; }
    if (n == 8)  { V64_FN(sort_8)(x, down); return; }
    if (n == 16) { V64_FN(sort_16)(x, down); return; }
#if defined(V64_REGS_32) || TTSORT_MAX_STACK_BYTES >= 2048
    if (n == 32) { V64_FN(sort_32)(x, down); return; }
#else
    if (n == 32) {
        V64_FN(sort_16)(x, !down);
        V64_FN(sort_16)(x + 16, down);
        V64_FN(V_pow2)(x, 32, down);
        return;
    }
#endif
#ifdef V64_REGS_32
    if (n == 64) { V64_FN(sort_64)(x, down); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 2048
    if (n <= 256) { V64_FN(vpm_leaf_small)(x, n, down, 0, 0); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 4096) { V64_FN(vpm_leaf_l1)(x, n, down, 0, 0); return; }
#elif TTSORT_MAX_STACK_BYTES >= 16384
    if (n <= 2048) { V64_FN(vpm_leaf_l1)(x, n, down, 0, 0); return; }
#endif
    long long h = n >> 1;
    V64_FN(sort_pow2)(x, h, !down);
    V64_FN(sort_pow2)(x + h, h, down);
    V64_FN(V_pow2)(x, n, down);
}
#endif

#ifndef V64_SKIP_SIGNED_PUB
#if TTSORT_MAX_STACK_BYTES >= 4096
static inline void V64_FN(pad_in)(V64_TY *buf, const V64_TY *x, long long n, long long cap) {
    V64_VEC inf = V64_SET1(V64_INF);
    long long k = n & ~1LL;
    for (long long i = 0; i < k; i += 2) V64_STORE(buf + i, V64_LOAD(x + i));
    if (k < n) {
        V64_STORE(buf + k, V64_TAIL_LOAD(x + k, 1));
        k += 2;
    }
    for (long long i = k; i < cap; i += 2) V64_STORE(buf + i, inf);
}

static inline void V64_FN(pad_out)(V64_TY *x, const V64_TY *buf, long long n) {
    for (long long i = 0; i + 2 < n; i += 2) V64_STORE(x + i, V64_LOAD(buf + i));
    V64_STORE(x + n - 2, V64_LOAD(buf + n - 2));
}

TTSORT_NOINLINE static void V64_FN(sort_pad)(V64_TY *x, long long n, long long cap) {
#if TTSORT_MAX_STACK_BYTES >= 16384
    TTSORT_ALIGN64 V64_TY buf[768];
#else
    TTSORT_ALIGN64 V64_TY buf[512];
#endif
    V64_FN(pad_in)(buf, x, n, cap);
    if (ttsort_is_3pow2(cap)) (void)V64_FN(vpm_sort_3pow2)(buf, cap, 0);
    else                      V64_FN(sort_pow2)(buf, cap, 0);
    V64_FN(pad_out)(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif

#define PUB_PFX           V64_PFX
#define PUB_B             V64_B
#define PUB_BITS          64
#define PUB_VEC           V64_VEC
#define PUB_LANES         2
#define PUB_LOAD          V64_LOAD
#define PUB_STORE         V64_STORE
#define PUB_SET1          V64_SET1
#define PUB_XOR           V64_XOR
#ifdef V64_NATIVE_UINT
#define PUB_NATIVE_UINT   1
#else
#define PUB_SKIP_UINT     1
#ifdef TTSORT_SUPERCOP_ONLY
#define PUB_SKIP_FLOAT    1
#else
#define PUB_FLOAT_FLIP    V64_FLOAT_FLIP
#endif
#endif
#define PUB_DOWN_POW2_MIN 2
#define PUB_Q_INIT        4
#define PUB_3Q2_MIN_Q     8
#define PUB_3Q4_MIN_N     256
#define PUB_SORT_POW2     V64_FN(sort_pow2)
#define PUB_SORT_3POW2    V64_FN(vpm_sort_3pow2)
#define PUB_V_POW2        V64_FN(V_pow2)
#define PUB_3STAGE_6_UP   V64_FN(3stage_6_up)
#define PUB_3STAGE_6_DOWN V64_FN(3stage_6_down)
#define PUB_V_SORT        V64_FN(V_sort)
#define PUB_REVERSE       V64_FN(reverse)
#include "ttsort_pub_sort.inc"

void V64_PUB_SORT(V64_TY *x, long long n) {
    if (n <= 1) return;
    if (!(n & (n - 1))) {
        switch (n) {
            case 2: V64_SORT_SMALL(x, 2); return;
            case 4: V64_FN(sort_4)(x, 0); return;
            case 8: V64_FN(sort_8)(x, 0); return;
            case 16: V64_FN(sort_16)(x, 0); return;
#if defined(V64_REGS_32) || TTSORT_MAX_STACK_BYTES >= 2048
            case 32: V64_FN(sort_32)(x, 0); return;
#endif
            default: V64_FN(sort_pow2)(x, n, 0); return;
        }
    }
    if (n <= 7) { V64_SORT_SMALL(x, n); return; }
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n < 16)              { V64_FN(sort_pad)(x, n, 16); return; }
    if (n < 32)              { V64_FN(sort_pad)(x, n, 32); return; }
    if (n >= 49 && n < 64)   { V64_FN(sort_pad)(x, n, 64); return; }
    if (n >= 97 && n < 128)  { V64_FN(sort_pad)(x, n, 128); return; }
    if (n >= 193 && n < 256) { V64_FN(sort_pad)(x, n, 256); return; }
    if (n >= 353 && n < 384) { V64_FN(sort_pad)(x, n, 384); return; }
    if (n >= 385 && n < 512) { V64_FN(sort_pad)(x, n, 512); return; }
#if TTSORT_MAX_STACK_BYTES >= 16384
    if (n >= 689 && n < 768) { V64_FN(sort_pad)(x, n, 768); return; }
#endif
#endif
    V64_FN(sort_tail)(x, n);
}
#endif /* !V64_SKIP_SIGNED_PUB */

#ifdef V64_EMIT_FUSED_U64
/* ==================== Fused sign-bit XOR uint64 (zero extra passes) ==================== */

#define V64_LDX(p) V64_XOR(V64_LOAD(p), sm_in)
#define V64_XOV(v) V64_XOR((v), sm_out)

TTSORT_NOINLINE static void V64_FN(sort_4_x)(int64_t *x, int down, int xor_in, int xor_out) {
    V64_VEC sm_in  = V64_SET1((int64_t)((uint64_t)(unsigned)(xor_in & 1) << 63));
    V64_VEC sm_out = V64_SET1((int64_t)((uint64_t)(unsigned)(xor_out & 1) << 63));
    V64_SORT4_BODY(V64_LDX, V64_XOV);
}

TTSORT_NOINLINE static void V64_FN(sort_8_x)(int64_t *x, int down, int xor_in, int xor_out) {
    V64_VEC sm_in  = V64_SET1((int64_t)((uint64_t)(unsigned)(xor_in & 1) << 63));
    V64_VEC sm_out = V64_SET1((int64_t)((uint64_t)(unsigned)(xor_out & 1) << 63));
    V64_SORT8_BODY(V64_LDX, V64_XOV);
}

TTSORT_NOINLINE static void V64_FN(sort_16_x)(int64_t *x, int down, int xor_in, int xor_out) {
    V64_VEC sm_in  = V64_SET1((int64_t)((uint64_t)(unsigned)(xor_in & 1) << 63));
    V64_VEC sm_out = V64_SET1((int64_t)((uint64_t)(unsigned)(xor_out & 1) << 63));
    V64_SORT16_BODY(V64_LDX, V64_XOV);
}

#ifdef V64_REGS_32
TTSORT_NOINLINE static void V64_FN(sort_32_x)(int64_t *x, int down, int xor_in, int xor_out) {
    V64_VEC sm_in  = V64_SET1((int64_t)((uint64_t)(unsigned)(xor_in & 1) << 63));
    V64_VEC sm_out = V64_SET1((int64_t)((uint64_t)(unsigned)(xor_out & 1) << 63));
    V64_SORT32_32REG_BODY(V64_LDX, V64_XOV);
}
#elif TTSORT_MAX_STACK_BYTES >= 2048
TTSORT_NOINLINE static void V64_FN(sort_32_x)(int64_t *x, int down, int xor_in, int xor_out) {
    V64_VEC sm_out = V64_SET1((int64_t)((uint64_t)(unsigned)(xor_out & 1) << 63));
    V64_SORT32_16REG_BODY(if (xor_in) V64_FN(vs16_xor)(x); else V64_FN(vs16)(x), V64_XOV);
}
#endif

#undef V64_XOV
#undef V64_LDX

static void V64_FN(sort_pow2_x)(int64_t *x, long long n, int down, int xor_in, int xor_out) {
    if (n <= 1) {
        if (n == 1 && (xor_in ^ xor_out)) x[0] = (int64_t)((uint64_t)x[0] ^ V64_SIGN_U64);
        return;
    }
    if (n == 2) {
        if (xor_in) {
            x[0] = (int64_t)((uint64_t)x[0] ^ V64_SIGN_U64);
            x[1] = (int64_t)((uint64_t)x[1] ^ V64_SIGN_U64);
        }
        if (!down) V64_SMM(x[0], x[1]); else V64_SMM(x[1], x[0]);
        if (xor_out) {
            x[0] = (int64_t)((uint64_t)x[0] ^ V64_SIGN_U64);
            x[1] = (int64_t)((uint64_t)x[1] ^ V64_SIGN_U64);
        }
        return;
    }
    if (n == 4)  { V64_FN(sort_4_x)(x, down, xor_in, xor_out); return; }
    if (n == 8)  { V64_FN(sort_8_x)(x, down, xor_in, xor_out); return; }
    if (n == 16) { V64_FN(sort_16_x)(x, down, xor_in, xor_out); return; }
#if defined(V64_REGS_32) || TTSORT_MAX_STACK_BYTES >= 2048
    if (n == 32) { V64_FN(sort_32_x)(x, down, xor_in, xor_out); return; }
#else
    if (n == 32) {
        V64_FN(sort_16_x)(x, !down, xor_in, 0);
        V64_FN(sort_16_x)(x + 16, down, xor_in, 0);
        if (xor_out) V64_FN(V_pow2_xout)(x, 32, down);
        else         V64_FN(V_pow2)(x, 32, down);
        return;
    }
#endif
#if TTSORT_MAX_STACK_BYTES >= 2048
    if (n <= 256) { V64_FN(vpm_leaf_small)(x, n, down, xor_in, xor_out); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 4096) { V64_FN(vpm_leaf_l1)(x, n, down, xor_in, xor_out); return; }
#elif TTSORT_MAX_STACK_BYTES >= 16384
    if (n <= 2048) { V64_FN(vpm_leaf_l1)(x, n, down, xor_in, xor_out); return; }
#endif
    long long h = n >> 1;
    V64_FN(sort_pow2_x)(x, h, !down, xor_in, 0);
    V64_FN(sort_pow2_x)(x + h, h, down, xor_in, 0);
    if (xor_out) V64_FN(V_pow2_xout)(x, n, down);
    else         V64_FN(V_pow2)(x, n, down);
}

#if TTSORT_MAX_STACK_BYTES >= 4096
static inline void V64_FN(pad_in_xor)(int64_t *buf, const int64_t *x, long long n, long long cap) {
    V64_VEC inf = V64_SET1(INT64_MAX);
    V64_VEC sm = V64_SET1((int64_t)V64_SIGN_U64);
    long long k = n & ~1LL;
    for (long long i = 0; i < k; i += 2) V64_STORE(buf + i, V64_XOR(V64_LOAD(x + i), sm));
    if (k < n) {
        V64_STORE(buf + k, V64_TAIL_LOAD_XOR(x + k, 1));
        k += 2;
    }
    for (long long i = k; i < cap; i += 2) V64_STORE(buf + i, inf);
}

static inline void V64_FN(pad_out_x)(int64_t *x, const int64_t *buf, long long n, int xor_out) {
    V64_VEC sm = V64_SET1((int64_t)((uint64_t)(unsigned)(xor_out & 1) << 63));
    for (long long i = 0; i + 2 < n; i += 2) V64_STORE(x + i, V64_XOR(V64_LOAD(buf + i), sm));
    V64_STORE(x + n - 2, V64_XOR(V64_LOAD(buf + n - 2), sm));
}

TTSORT_NOINLINE static void V64_FN(sort_pad_x)(int64_t *x, long long n, long long cap, int xor_out) {
#if TTSORT_MAX_STACK_BYTES >= 16384
    TTSORT_ALIGN64 int64_t buf[768];
#else
    TTSORT_ALIGN64 int64_t buf[512];
#endif
    V64_FN(pad_in_xor)(buf, x, n, cap);
    if (ttsort_is_3pow2(cap)) (void)V64_FN(vpm_sort_3pow2_ex)(buf, cap, 0, 0, 0);
    else                      V64_FN(sort_pow2)(buf, cap, 0);
    V64_FN(pad_out_x)(x, buf, n, xor_out);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif

static void V64_FN(sort_u64_ex)(int64_t *x, long long n, int xor_out);

static void V64_FN(sort_3q2_u64)(int64_t *x, long long q, int xor_out) {
    if (V64_FN(vpm_sort_3pow2_ex)(x, q + (q >> 1), 0, 1, xor_out)) return;
    long long r = q >> 2;
    V64_FN(sort_pow2_x)(x, 4 * r, 1, 1, 0);
    V64_FN(sort_pow2_x)(x + 4 * r, 2 * r, 0, 1, 0);
    V64_FN(3stage_6_up)(x, r, r);
    if (xor_out) {
        for (int i = 0; i < 6; i++) V64_FN(V_pow2_xout)(x + i * r, r, 0);
    } else {
        for (int i = 0; i < 6; i++) V64_FN(V_pow2)(x + i * r, r, 0);
    }
}

static inline void V64_FN(sort_tail_u64)(int64_t *x, long long n, int xor_out) {
    long long q = 4;
    while (q < n - q) q <<= 1;
    if (n == q + (q >> 1) && q >= 8) {
        V64_FN(sort_3q2_u64)(x, q, xor_out);
        return;
    }
    if (n >= 256 && n <= q + (q >> 1) + (q >> 2)) {
        long long m = (q >> 1) + (q >> 2);
        if (!V64_FN(vpm_sort_3pow2_ex)(x, m, 1, 1, 0)) {
            long long r = q >> 3;
            V64_FN(sort_pow2_x)(x, 4 * r, 0, 1, 0);
            V64_FN(sort_pow2_x)(x + 4 * r, 2 * r, 1, 1, 0);
            V64_FN(3stage_6_down)(x, r);
            for (int i = 0; i < 6; i++) V64_FN(V_pow2)(x + i * r, r, 1);
        }
        V64_FN(sort_u64_ex)(x + m, n - m, 0);
    } else {
        V64_FN(sort_pow2_x)(x, q, 1, 1, 0);
        V64_FN(sort_u64_ex)(x + q, n - q, 0);
    }
    if (xor_out) V64_FN(V_sort_xout)(x, q, n);
    else         V64_FN(V_sort)(x, q, n);
}

static void V64_FN(sort_u64_ex)(int64_t *x, long long n, int xor_out) {
    if (n <= 1) {
        if (n == 1 && !xor_out) x[0] = (int64_t)((uint64_t)x[0] ^ V64_SIGN_U64);
        return;
    }
    if (!(n & (n - 1))) {
        switch (n) {
            case 2:
                if (xor_out) { ttsort_sort_small_u64((uint64_t *)x, 2); return; }
                x[0] = (int64_t)((uint64_t)x[0] ^ V64_SIGN_U64);
                x[1] = (int64_t)((uint64_t)x[1] ^ V64_SIGN_U64);
                ttsort_sort_small64(x, 2);
                return;
            case 4:  V64_FN(sort_4_x)(x, 0, 1, xor_out); return;
            case 8:  V64_FN(sort_8_x)(x, 0, 1, xor_out); return;
            case 16: V64_FN(sort_16_x)(x, 0, 1, xor_out); return;
#if defined(V64_REGS_32) || TTSORT_MAX_STACK_BYTES >= 2048
            case 32: V64_FN(sort_32_x)(x, 0, 1, xor_out); return;
#endif
            default: V64_FN(sort_pow2_x)(x, n, 0, 1, xor_out); return;
        }
    }
    if (n <= 7) {
        if (xor_out) { ttsort_sort_small_u64((uint64_t *)x, n); return; }
        for (long long i = 0; i < n; i++) x[i] = (int64_t)((uint64_t)x[i] ^ V64_SIGN_U64);
        ttsort_sort_small64(x, n);
        return;
    }
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n < 16)              { V64_FN(sort_pad_x)(x, n, 16, xor_out); return; }
    if (n < 32)              { V64_FN(sort_pad_x)(x, n, 32, xor_out); return; }
    if (n >= 49 && n < 64)   { V64_FN(sort_pad_x)(x, n, 64, xor_out); return; }
    if (n >= 97 && n < 128)  { V64_FN(sort_pad_x)(x, n, 128, xor_out); return; }
    if (n >= 193 && n < 256) { V64_FN(sort_pad_x)(x, n, 256, xor_out); return; }
    if (n >= 353 && n < 384) { V64_FN(sort_pad_x)(x, n, 384, xor_out); return; }
    if (n >= 385 && n < 512) { V64_FN(sort_pad_x)(x, n, 512, xor_out); return; }
#if TTSORT_MAX_STACK_BYTES >= 16384
    if (n >= 689 && n < 768) { V64_FN(sort_pad_x)(x, n, 768, xor_out); return; }
#endif
#endif
    V64_FN(sort_tail_u64)(x, n, xor_out);
}

void V64_PUB(uint64)(uint64_t *x, long long n) {
    if (n <= 1) return;
    V64_FN(sort_u64_ex)((int64_t *)x, n, 1);
}

void V64_PUB(uint64_down)(uint64_t *x, long long n) {
    if (n <= 1) return;
    if (!(n & (n - 1))) {
        V64_FN(sort_pow2_x)((int64_t *)x, n, 1, 1, 1);
        return;
    }
    if (ttsort_is_3pow2(n) && V64_FN(vpm_sort_3pow2_ex)((int64_t *)x, n, 1, 1, 1)) return;
    V64_FN(sort_u64_ex)((int64_t *)x, n, 0);
    V64_FN(reverse_xor)((int64_t *)x, n);
}
#endif /* V64_EMIT_FUSED_U64 */

#undef V64_SORT4_BODY
#undef V64_SORT8_BODY
#undef V64_SORT16_BODY
#ifdef V64_SORT32_32REG_BODY
#undef V64_SORT32_32REG_BODY
#endif
#ifdef V64_SORT32_16REG_BODY
#undef V64_SORT32_16REG_BODY
#endif
#undef V64_ID
#undef V64_SIGN_U64
#undef V64_FINISH_PAIR_STORE_X

#undef V64_CAT2
#undef V64_CAT
#undef V64_FN
#undef V64_PUB
#undef V64_PUB_SORT
#undef V64_SMM
#undef V64_BARRIER
#undef V64_V_FINISH_PAIR
#undef V64_FINISH_PAIR_STORE
#ifdef V64_STORE2
#undef V64_STORE2
#endif
#ifdef V64_S32_STEP
#undef V64_S32_STEP
#endif
#undef V64_PFX
#undef V64_B
#undef V64_TY
#undef V64_VEC
#undef V64_LOAD
#undef V64_STORE
#undef V64_SET1
#undef V64_XOR
#undef V64_MM
#undef V64_INF
#undef V64_SCALAR_MM
#undef V64_SORT_SMALL
#undef V64_REV2
#undef V64_ZIP1
#undef V64_ZIP2
#undef V64_TAIL_LOAD
#undef V64_TAIL_STORE
#ifdef V64_TAIL_LOAD_XOR
#undef V64_TAIL_LOAD_XOR
#endif
#ifdef V64_R1
#undef V64_R1
#endif
#ifdef V64_REGS_32
#undef V64_REGS_32
#endif
#ifdef V64_NATIVE_UINT
#undef V64_NATIVE_UINT
#endif
#ifdef V64_EMIT_FUSED_U64
#undef V64_EMIT_FUSED_U64
#endif
#ifdef V64_SKIP_SIGNED_PUB
#undef V64_SKIP_SIGNED_PUB
#endif
#ifdef V64_FLOAT_FLIP
#undef V64_FLOAT_FLIP
#endif
#undef VPM_PFX
#undef VPM_TY
#undef VPM_VEC
#undef VPM_LOAD
#undef VPM_STORE
#undef VPM_MM
#undef VPM_REV
#undef VPM_LANES
#ifdef VPM_REGS_32
#undef VPM_REGS_32
#endif
#undef VPM_NO_VMERGE
#ifdef VPM_REVERSE_ONLY
#undef VPM_REVERSE_ONLY
#endif
#ifdef VPM_EMIT_XOR_IN
#undef VPM_EMIT_XOR_IN
#endif
#ifdef VPM_XOR
#undef VPM_XOR
#endif
#ifdef VPM_SIGN_VEC
#undef VPM_SIGN_VEC
#endif
#ifdef VPM_EMIT_REVERSE_XOR
#undef VPM_EMIT_REVERSE_XOR
#endif
#ifdef VPM_SIGN_SCALAR
#undef VPM_SIGN_SCALAR
#endif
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
#ifdef LM_EMIT_1STAGE_2
#undef LM_EMIT_1STAGE_2
#endif
#ifdef LM_EMIT_XOR_OUT
#undef LM_EMIT_XOR_OUT
#endif
#ifdef LM_SIGN_SCALAR
#undef LM_SIGN_SCALAR
#endif
