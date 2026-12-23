/*
 * Shared constant-time vertical streaming top-k template.
 *
 * Smallest-k (xormask = 0) and largest-k (xormask = ~0) share one kernel set
 * via two's-complement bitwise inversion (~a < ~b iff a > b).
 * When TOPK_PUB_F_SMALL / TOPK_PUB_F_LARGE are defined, float32 / float64 top-k
 * shares all drivers, m32/v32/v16/v8/fold8/fold64/general/tail/finish engines
 * with the integer instantiation and emits only the fused-load hot step cores.
 *
 * Required macros:
 *   TOPK_PFX, TOPK_TY, TOPK_UTY, TOPK_VEC, TOPK_LANES, TOPK_MAX,
 *   TOPK_LOAD(p), TOPK_STORE(p, v), TOPK_SET1(x), TOPK_XOR(a, b),
 *   TOPK_MM(a, b), TOPK_VMIN(a, b), TOPK_SCALAR_MM(pa, pb),
 *   TOPK_SORT_FULL(p, n), TOPK_SORT_POW2_ASC(p, n), TOPK_SORT_POW2_DESC(p, n),
 *   TOPK_MERGE_POW2_ASC(p, n), TOPK_MERGE_MIN(acc, blk, B),
 *   TOPK_STACK_MAX_B, TOPK_PUB_SMALL, TOPK_PUB_LARGE, TOPK_MASK_ZERO, TOPK_MASK_ONES
 * Optional:
 *   TOPK_PUB_U_SMALL, TOPK_PUB_U_LARGE, TOPK_MASK_SIGN, TOPK_MASK_SIGN_INV
 *   TOPK_PUB_F_SMALL, TOPK_PUB_F_LARGE, TOPK_FLOAT_TY, TOPK_FLOAT_FLIP, TOPK_SCALAR_FLIP
 *   TOPK_MAX_LANES    compile-time upper bound on VLA TOPK_LANES
 *   TOPK_REGS_32      32-register targets (in-register S_8(16) and Sort_16)
 *   TOPK_PREFER_2X_K4 2x-parallel stream:4+4 for high-latency 64-bit minmax
 */

#define TK_CAT2(a, b) a##_##b
#define TK_CAT(a, b)  TK_CAT2(a, b)
#define TK_FN(name)   TK_CAT(TOPK_PFX, name)

#if defined(__GNUC__) || defined(__clang__)
#define TK_AINLINE static inline __attribute__((always_inline))
#define TK_BARRIER() __asm__ volatile("" ::: "memory")
#define TK_HIDE_I(v) __asm__("" : "+r"(v))
#else
#define TK_AINLINE static inline
#define TK_BARRIER() ((void)0)
#define TK_HIDE_I(v) ((void)(v))
#endif

#define TK_NO_AUTOVEC TTSORT_NOVEC

#define TK_W                      (TOPK_LANES)
#ifdef TOPK_MAX_LANES
#define TK_MAX_W                  (TOPK_MAX_LANES)
#else
#define TK_MAX_W                  (TOPK_LANES)
#endif

#define TK_LOADX(p, vmask)        TOPK_XOR(TOPK_LOAD(p), (vmask))
#define TK_LOADC(p, vmask, use_x) ((use_x) ? TOPK_XOR(TOPK_LOAD(p), (vmask)) : TOPK_LOAD(p))

#ifdef TOPK_PUB_F_SMALL
#define TK_LOADX_F(p, vmask)        TOPK_XOR(TOPK_FLOAT_FLIP(TOPK_LOAD(p)), (vmask))
#define TK_LOADC_F(p, vmask, use_x) ((use_x) ? TOPK_XOR(TOPK_FLOAT_FLIP(TOPK_LOAD(p)), (vmask)) : TOPK_FLOAT_FLIP(TOPK_LOAD(p)))
#define TK_LOADX_M(p, vmask, flt)        ((flt) ? TK_LOADX_F((p), (vmask)) : TK_LOADX((p), (vmask)))
#define TK_LOADC_M(p, vmask, use_x, flt) ((flt) ? TK_LOADC_F((p), (vmask), (use_x)) : TK_LOADC((p), (vmask), (use_x)))
#else
#define TK_LOADX_M(p, vmask, flt)        TK_LOADX((p), (vmask))
#define TK_LOADC_M(p, vmask, use_x, flt) TK_LOADC((p), (vmask), (use_x))
#endif

TTSORT_NOINLINE static void TK_FN(tk_in_copy)(TOPK_TY *dst, const TOPK_TY *src,
                                              long long n, TOPK_UTY xormask, int is_float) {
    (void)is_float;
    TOPK_VEC vm = TOPK_SET1((TOPK_TY)xormask);
    long long j = 0;
#ifdef TOPK_PUB_F_SMALL
    if (is_float) {
        for (; j + TK_W <= n; j += TK_W)
            TOPK_STORE(dst + j, TOPK_XOR(TOPK_FLOAT_FLIP(TOPK_LOAD(src + j)), vm));
        TK_NO_AUTOVEC
        for (; j < n; j++)
            dst[j] = (TOPK_TY)(TOPK_SCALAR_FLIP((TOPK_UTY)src[j]) ^ xormask);
    } else {
        for (; j + TK_W <= n; j += TK_W)
            TOPK_STORE(dst + j, TOPK_XOR(TOPK_LOAD(src + j), vm));
        TK_NO_AUTOVEC
        for (; j < n; j++)
            dst[j] = (TOPK_TY)((TOPK_UTY)src[j] ^ xormask);
    }
#else
    for (; j + TK_W <= n; j += TK_W)
        TOPK_STORE(dst + j, TOPK_XOR(TOPK_LOAD(src + j), vm));
    TK_NO_AUTOVEC
    for (; j < n; j++)
        dst[j] = (TOPK_TY)((TOPK_UTY)src[j] ^ xormask);
#endif
}

TTSORT_NOINLINE static void TK_FN(tk_out_copy)(TOPK_TY *dst, const TOPK_TY *src,
                                               long long n, TOPK_UTY xormask, int is_float) {
    (void)is_float;
    TOPK_VEC vm = TOPK_SET1((TOPK_TY)xormask);
    long long j = 0;
#ifdef TOPK_PUB_F_SMALL
    if (is_float) {
        for (; j + TK_W <= n; j += TK_W)
            TOPK_STORE(dst + j, TOPK_FLOAT_FLIP(TOPK_XOR(TOPK_LOAD(src + j), vm)));
        TK_NO_AUTOVEC
        for (; j < n; j++)
            dst[j] = (TOPK_TY)TOPK_SCALAR_FLIP((TOPK_UTY)src[j] ^ xormask);
    } else {
        for (; j + TK_W <= n; j += TK_W)
            TOPK_STORE(dst + j, TOPK_XOR(TOPK_LOAD(src + j), vm));
        TK_NO_AUTOVEC
        for (; j < n; j++)
            dst[j] = (TOPK_TY)((TOPK_UTY)src[j] ^ xormask);
    }
#else
    for (; j + TK_W <= n; j += TK_W)
        TOPK_STORE(dst + j, TOPK_XOR(TOPK_LOAD(src + j), vm));
    TK_NO_AUTOVEC
    for (; j < n; j++)
        dst[j] = (TOPK_TY)((TOPK_UTY)src[j] ^ xormask);
#endif
}

TTSORT_NOINLINE static void TK_FN(tk_small_fallback)(const TOPK_TY *x, long long n, long long k,
                                                     TOPK_TY *out, TOPK_UTY xormask, int is_float) {
    TTSORT_ALIGN64 TOPK_TY tk_tmp[32 * TK_MAX_W];
    TK_FN(tk_in_copy)(tk_tmp, x, n, xormask, is_float);
    TOPK_SORT_FULL(tk_tmp, n);
    TK_FN(tk_out_copy)(out, tk_tmp, k, xormask, is_float);
    ttsort_secure_zero(tk_tmp, (size_t)n * sizeof *tk_tmp);
    TTSORT_WIPE_OS();
}

/* Pad tail into pre-flipped, xormask-applied integer space (TOPK_MAX sentinel). */
TTSORT_NOINLINE static void TK_FN(tk_pad_tail)(TOPK_TY *dst, const TOPK_TY *x,
                                               long long off, long long n, long long cap,
                                               TOPK_UTY xormask, int is_float) {
    long long rem = n - off;
    TK_FN(tk_in_copy)(dst, x + off, rem, xormask, is_float);
    TK_NO_AUTOVEC
    for (long long j = rem; j < cap; j++) dst[j] = TOPK_MAX;
}

TTSORT_NOINLINE static void TK_FN(tk_finish_out)(TOPK_TY *acc, long long acc_n, long long k,
                                                 TOPK_TY *out, TOPK_UTY xormask, int is_float) {
    TOPK_SORT_POW2_ASC(acc, acc_n);
    TK_FN(tk_out_copy)(out, acc, k, xormask, is_float);
    ttsort_secure_zero(acc, (size_t)acc_n * sizeof *acc);
    TTSORT_WIPE_OS();
}

#ifdef TOPK_PUB_F_SMALL
TTSORT_NOINLINE static void TK_FN(tk_flip_blk)(TOPK_TY *dst, const TOPK_TY *src,
                                               long long n, TOPK_UTY xormask) {
    TOPK_VEC vm = TOPK_SET1((TOPK_TY)xormask);
    for (long long i = 0; i < n; i += TK_W)
        TOPK_STORE(dst + i, TOPK_XOR(TOPK_FLOAT_FLIP(TOPK_LOAD(src + i)), vm));
}
#endif

#define TK_MIN_ACC(acc_ptr, slot, val) do { \
    TOPK_VEC tk_t = TOPK_LOAD((acc_ptr) + (slot) * TK_W); \
    TOPK_VMIN(tk_t, (val)); \
    TOPK_STORE((acc_ptr) + (slot) * TK_W, tk_t); \
} while (0)

TK_AINLINE void TK_FN(tk_sort3)(TOPK_VEC *a, TOPK_VEC *b, TOPK_VEC *c) {
    TOPK_MM(*b, *c); TOPK_MM(*a, *c); TOPK_MM(*a, *b);
}

TK_AINLINE void TK_FN(tk_sort4)(TOPK_VEC *a, TOPK_VEC *b, TOPK_VEC *c, TOPK_VEC *d) {
    TOPK_MM(*a, *b); TOPK_MM(*c, *d); TOPK_MM(*a, *c); TOPK_MM(*b, *d); TOPK_MM(*b, *c);
}

TK_AINLINE void TK_FN(tk_sort8)(TOPK_VEC *v0, TOPK_VEC *v1, TOPK_VEC *v2, TOPK_VEC *v3,
                                TOPK_VEC *v4, TOPK_VEC *v5, TOPK_VEC *v6, TOPK_VEC *v7) {
    TOPK_MM(*v0, *v2); TOPK_MM(*v1, *v3); TOPK_MM(*v4, *v6); TOPK_MM(*v5, *v7);
    TOPK_MM(*v0, *v4); TOPK_MM(*v1, *v5); TOPK_MM(*v2, *v6); TOPK_MM(*v3, *v7);
    TOPK_MM(*v0, *v1); TOPK_MM(*v2, *v3); TOPK_MM(*v4, *v5); TOPK_MM(*v6, *v7);
    TOPK_MM(*v2, *v4); TOPK_MM(*v3, *v5); TOPK_MM(*v1, *v4); TOPK_MM(*v3, *v6);
    TOPK_MM(*v1, *v2); TOPK_MM(*v3, *v4); TOPK_MM(*v5, *v6);
}

TK_AINLINE void TK_FN(tk_v8)(TOPK_VEC *v0, TOPK_VEC *v1, TOPK_VEC *v2, TOPK_VEC *v3,
                             TOPK_VEC *v4, TOPK_VEC *v5, TOPK_VEC *v6, TOPK_VEC *v7) {
    TOPK_MM(*v0, *v4); TOPK_MM(*v1, *v5); TOPK_MM(*v2, *v6); TOPK_MM(*v3, *v7);
    TOPK_MM(*v0, *v2); TOPK_MM(*v1, *v3); TOPK_MM(*v4, *v6); TOPK_MM(*v5, *v7);
    TOPK_MM(*v0, *v1); TOPK_MM(*v2, *v3); TOPK_MM(*v4, *v5); TOPK_MM(*v6, *v7);
}

/* ==================== k == 1: 4x-unrolled vertical min reduction ==================== */

#define TK_DEF_K1_SCAN(NAME, FLT) \
TTSORT_NOINLINE static long long TK_FN(NAME)(TOPK_TY *buf, const TOPK_TY *x, long long n, TOPK_UTY xormask) { \
    TOPK_VEC vm = TOPK_SET1((TOPK_TY)xormask); \
    TOPK_VEC a0; \
    long long i = TK_W; \
    if (!xormask) { \
        a0 = TK_LOADC_M(x, vm, 0, FLT); \
        if (i + 4 * TK_W <= n) { \
            TOPK_VEC a1 = TK_LOADC_M(x + TK_W, vm, 0, FLT); \
            TOPK_VEC a2 = TK_LOADC_M(x + 2 * TK_W, vm, 0, FLT); \
            TOPK_VEC a3 = TK_LOADC_M(x + 3 * TK_W, vm, 0, FLT); \
            i = 4 * TK_W; \
            for (; i + 4 * TK_W <= n; i += 4 * TK_W) { \
                TOPK_VMIN(a0, TK_LOADC_M(x + i, vm, 0, FLT)); \
                TOPK_VMIN(a1, TK_LOADC_M(x + i + TK_W, vm, 0, FLT)); \
                TOPK_VMIN(a2, TK_LOADC_M(x + i + 2 * TK_W, vm, 0, FLT)); \
                TOPK_VMIN(a3, TK_LOADC_M(x + i + 3 * TK_W, vm, 0, FLT)); \
            } \
            TOPK_VMIN(a0, a1); TOPK_VMIN(a2, a3); TOPK_VMIN(a0, a2); \
        } \
        for (; i + TK_W <= n; i += TK_W) TOPK_VMIN(a0, TK_LOADC_M(x + i, vm, 0, FLT)); \
    } else { \
        a0 = TK_LOADC_M(x, vm, 1, FLT); \
        if (i + 4 * TK_W <= n) { \
            TOPK_VEC a1 = TK_LOADC_M(x + TK_W, vm, 1, FLT); \
            TOPK_VEC a2 = TK_LOADC_M(x + 2 * TK_W, vm, 1, FLT); \
            TOPK_VEC a3 = TK_LOADC_M(x + 3 * TK_W, vm, 1, FLT); \
            i = 4 * TK_W; \
            for (; i + 4 * TK_W <= n; i += 4 * TK_W) { \
                TOPK_VMIN(a0, TK_LOADC_M(x + i, vm, 1, FLT)); \
                TOPK_VMIN(a1, TK_LOADC_M(x + i + TK_W, vm, 1, FLT)); \
                TOPK_VMIN(a2, TK_LOADC_M(x + i + 2 * TK_W, vm, 1, FLT)); \
                TOPK_VMIN(a3, TK_LOADC_M(x + i + 3 * TK_W, vm, 1, FLT)); \
            } \
            TOPK_VMIN(a0, a1); TOPK_VMIN(a2, a3); TOPK_VMIN(a0, a2); \
        } \
        for (; i + TK_W <= n; i += TK_W) TOPK_VMIN(a0, TK_LOADC_M(x + i, vm, 1, FLT)); \
    } \
    TOPK_STORE(buf, a0); \
    return i; \
}

TK_DEF_K1_SCAN(tk_k1_scan, 0)
#ifdef TOPK_PUB_F_SMALL
TK_DEF_K1_SCAN(tk_k1_scan_f, 1)
#endif

TTSORT_NOINLINE static void TK_FN(tk_k1)(const TOPK_TY *x, long long n, TOPK_TY *out,
                                         TOPK_UTY xormask, int is_float) {
    if (n <= TK_W) { TK_FN(tk_small_fallback)(x, n, 1, out, xormask, is_float); return; }
    TTSORT_ALIGN64 TOPK_TY buf[TK_MAX_W];
#ifdef TOPK_PUB_F_SMALL
    long long i = is_float ? TK_FN(tk_k1_scan_f)(buf, x, n, xormask)
                           : TK_FN(tk_k1_scan)(buf, x, n, xormask);
#else
    long long i = TK_FN(tk_k1_scan)(buf, x, n, xormask);
#endif
    if (i < n) {
        TTSORT_ALIGN64 TOPK_TY tail[TK_MAX_W];
        TK_FN(tk_pad_tail)(tail, x, i, n, TK_W, xormask, is_float);
        TOPK_VEC a0 = TOPK_LOAD(buf);
        TOPK_VMIN(a0, TOPK_LOAD(tail));
        TOPK_STORE(buf, a0);
        ttsort_secure_zero(tail, sizeof tail);
    }
    TOPK_SORT_POW2_ASC(buf, TK_W);
    TOPK_UTY r = (TOPK_UTY)buf[0] ^ xormask;
#ifdef TOPK_PUB_F_SMALL
    out[0] = (TOPK_TY)(is_float ? TOPK_SCALAR_FLIP(r) : r);
#else
    (void)is_float;
    out[0] = (TOPK_TY)r;
#endif
    ttsort_secure_zero(buf, sizeof buf);
}

/* ==================== k == 2: 8-vector streaming filter ==================== */

#define TK_S2X1P8_BODY(a0, a1, p, vm, use_xor, FLT) do { \
    TOPK_VEC v2 = TK_LOADC_M((p) + 0 * TK_W, (vm), (use_xor), FLT); \
    TOPK_VEC v3 = TK_LOADC_M((p) + 1 * TK_W, (vm), (use_xor), FLT); \
    TOPK_VEC v4 = TK_LOADC_M((p) + 2 * TK_W, (vm), (use_xor), FLT); \
    TOPK_VEC v5 = TK_LOADC_M((p) + 3 * TK_W, (vm), (use_xor), FLT); \
    TOPK_VEC v6 = TK_LOADC_M((p) + 4 * TK_W, (vm), (use_xor), FLT); \
    TOPK_VEC v7 = TK_LOADC_M((p) + 5 * TK_W, (vm), (use_xor), FLT); \
    TOPK_VEC v8 = TK_LOADC_M((p) + 6 * TK_W, (vm), (use_xor), FLT); \
    TOPK_VEC v9 = TK_LOADC_M((p) + 7 * TK_W, (vm), (use_xor), FLT); \
    TOPK_MM((a1), v5); TOPK_MM(v2, v6); TOPK_MM(v3, v7); TOPK_MM(v4, v8); \
    TOPK_MM((a0), v4); TOPK_MM((a1), v3); TOPK_MM(v2, v9); TOPK_VMIN(v5, v7); \
    TOPK_MM((a1), v2); TOPK_VMIN(v3, v6); TOPK_VMIN(v4, v8); TOPK_VMIN(v5, v9); \
    TOPK_VMIN((a0), v5); TOPK_VMIN((a1), v4); TOPK_VMIN(v2, v3); \
    TOPK_VMIN((a0), v2); \
} while (0)

#define TK_DEF_K2_CORE(NAME, FLT) \
TTSORT_NOINLINE static long long TK_FN(NAME)(TOPK_TY *acc, const TOPK_TY *x, long long n, \
                                             TOPK_UTY xormask) { \
    TOPK_VEC vm = TOPK_SET1((TOPK_TY)xormask); \
    TOPK_VEC a0, a1; \
    long long i = 2 * TK_W; \
    if (!xormask) { \
        a0 = TK_LOADC_M(x, vm, 0, FLT); a1 = TK_LOADC_M(x + TK_W, vm, 0, FLT); \
        for (; i + 8 * TK_W <= n; i += 8 * TK_W) TK_S2X1P8_BODY(a0, a1, x + i, vm, 0, FLT); \
    } else { \
        a0 = TK_LOADC_M(x, vm, 1, FLT); a1 = TK_LOADC_M(x + TK_W, vm, 1, FLT); \
        for (; i + 8 * TK_W <= n; i += 8 * TK_W) TK_S2X1P8_BODY(a0, a1, x + i, vm, 1, FLT); \
    } \
    TOPK_STORE(acc + 0 * TK_W, a0); TOPK_STORE(acc + 1 * TK_W, a1); \
    return i; \
}

TK_DEF_K2_CORE(tk_k2_core, 0)
#ifdef TOPK_PUB_F_SMALL
TK_DEF_K2_CORE(tk_k2_core_f, 1)
#endif

TTSORT_NOINLINE static void TK_FN(tk_k2_tail)(TOPK_TY *acc, const TOPK_TY *tail) {
    TOPK_VEC a0 = TOPK_LOAD(acc + 0 * TK_W), a1 = TOPK_LOAD(acc + 1 * TK_W);
    TOPK_VEC zvm = TOPK_SET1((TOPK_TY)TOPK_MASK_ZERO);
    TK_S2X1P8_BODY(a0, a1, tail, zvm, 0, 0);
    TOPK_STORE(acc + 0 * TK_W, a0); TOPK_STORE(acc + 1 * TK_W, a1);
}

TTSORT_NOINLINE static void TK_FN(tk_k2)(const TOPK_TY *x, long long n, TOPK_TY *out,
                                         TOPK_UTY xormask, int is_float) {
    if (n <= 2 * TK_W) { TK_FN(tk_small_fallback)(x, n, 2, out, xormask, is_float); return; }
    TTSORT_ALIGN64 TOPK_TY buf[2 * TK_MAX_W];
#ifdef TOPK_PUB_F_SMALL
    long long i = is_float ? TK_FN(tk_k2_core_f)(buf, x, n, xormask)
                           : TK_FN(tk_k2_core)(buf, x, n, xormask);
#else
    long long i = TK_FN(tk_k2_core)(buf, x, n, xormask);
#endif
    if (i < n) {
        TTSORT_ALIGN64 TOPK_TY tail[8 * TK_MAX_W];
        TK_FN(tk_pad_tail)(tail, x, i, n, 8 * TK_W, xormask, is_float);
        TK_FN(tk_k2_tail)(buf, tail);
        ttsort_secure_zero(tail, sizeof tail);
    }
    TK_FN(tk_finish_out)(buf, 2 * TK_W, 2, out, xormask, is_float);
}

/* ==================== k == 3: 5-vector streaming filter ==================== */

#define TK_S3P5_BODY(a0, a1, a2, p, vm, FLT) do { \
    TOPK_VEC v3 = TK_LOADX_M((p) + 0 * TK_W, (vm), FLT); \
    TOPK_VEC v4 = TK_LOADX_M((p) + 1 * TK_W, (vm), FLT); \
    TOPK_VEC v5 = TK_LOADX_M((p) + 2 * TK_W, (vm), FLT); \
    TOPK_VEC v6 = TK_LOADX_M((p) + 3 * TK_W, (vm), FLT); \
    TOPK_VEC v7 = TK_LOADX_M((p) + 4 * TK_W, (vm), FLT); \
    TOPK_MM(v3, v4); TOPK_MM(v5, v6); \
    TOPK_MM((a0), v7); TOPK_MM(v3, v5); \
    TOPK_MM((a0), v3); TOPK_VMIN((a1), v5); TOPK_VMIN(v6, v7); \
    TOPK_MM((a1), v3); TOPK_VMIN(v4, v6); \
    TOPK_MM((a1), v4); TOPK_VMIN((a2), v3); \
    TOPK_VMIN((a2), v4); \
} while (0)

#define TK_DEF_K3_CORE(NAME, FLT) \
TTSORT_NOINLINE static long long TK_FN(NAME)(TOPK_TY *acc, const TOPK_TY *x, long long n, \
                                             TOPK_UTY xormask) { \
    TOPK_VEC vm = TOPK_SET1((TOPK_TY)xormask); \
    TOPK_VEC a0 = TK_LOADX_M(x, vm, FLT), a1 = TK_LOADX_M(x + TK_W, vm, FLT); \
    TOPK_VEC a2 = TK_LOADX_M(x + 2 * TK_W, vm, FLT); \
    TK_FN(tk_sort3)(&a0, &a1, &a2); \
    long long i = 3 * TK_W; \
    for (; i + 5 * TK_W <= n; i += 5 * TK_W) { \
        TK_S3P5_BODY(a0, a1, a2, x + i, vm, FLT); \
        TK_HIDE_I(i); \
    } \
    TOPK_STORE(acc + 0 * TK_W, a0); TOPK_STORE(acc + 1 * TK_W, a1); \
    TOPK_STORE(acc + 2 * TK_W, a2); \
    return i; \
}

TK_DEF_K3_CORE(tk_k3_core, 0)
#ifdef TOPK_PUB_F_SMALL
TK_DEF_K3_CORE(tk_k3_core_f, 1)
#endif

TTSORT_NOINLINE static void TK_FN(tk_k3_tail)(TOPK_TY *acc, const TOPK_TY *tail) {
    TOPK_VEC a0 = TOPK_LOAD(acc + 0 * TK_W), a1 = TOPK_LOAD(acc + 1 * TK_W);
    TOPK_VEC a2 = TOPK_LOAD(acc + 2 * TK_W);
    TOPK_VEC zvm = TOPK_SET1((TOPK_TY)TOPK_MASK_ZERO);
    TK_S3P5_BODY(a0, a1, a2, tail, zvm, 0);
    TOPK_STORE(acc + 0 * TK_W, a0); TOPK_STORE(acc + 1 * TK_W, a1);
    TOPK_STORE(acc + 2 * TK_W, a2);
}

TTSORT_NOINLINE static void TK_FN(tk_k3)(const TOPK_TY *x, long long n, TOPK_TY *out,
                                         TOPK_UTY xormask, int is_float) {
    if (n <= 4 * TK_W) { TK_FN(tk_small_fallback)(x, n, 3, out, xormask, is_float); return; }
    TTSORT_ALIGN64 TOPK_TY buf[4 * TK_MAX_W];
#ifdef TOPK_PUB_F_SMALL
    long long i = is_float ? TK_FN(tk_k3_core_f)(buf, x, n, xormask)
                           : TK_FN(tk_k3_core)(buf, x, n, xormask);
#else
    long long i = TK_FN(tk_k3_core)(buf, x, n, xormask);
#endif
    if (i < n) {
        TTSORT_ALIGN64 TOPK_TY tail[5 * TK_MAX_W];
        TK_FN(tk_pad_tail)(tail, x, i, n, 5 * TK_W, xormask, is_float);
        TK_FN(tk_k3_tail)(buf, tail);
        ttsort_secure_zero(tail, sizeof tail);
    }
    TOPK_STORE(buf + 3 * TK_W, TOPK_SET1(TOPK_MAX));
    TK_FN(tk_finish_out)(buf, 4 * TK_W, 3, out, xormask, is_float);
}

/* ==================== k == 4: 8-vector streaming filter ==================== */

#define TK_S4P4_BODY(a0, a1, a2, a3, p, vm, use_xor, FLT) do { \
    TOPK_VEC v4 = TK_LOADC_M((p) + 0 * TK_W, (vm), (use_xor), FLT); \
    TOPK_VEC v5 = TK_LOADC_M((p) + 1 * TK_W, (vm), (use_xor), FLT); \
    TOPK_VEC v6 = TK_LOADC_M((p) + 2 * TK_W, (vm), (use_xor), FLT); \
    TOPK_VEC v7 = TK_LOADC_M((p) + 3 * TK_W, (vm), (use_xor), FLT); \
    TOPK_MM(v4, v6); TOPK_MM(v5, v7); \
    TOPK_MM((a0), v6); TOPK_MM((a1), v5); TOPK_VMIN((a2), v7); TOPK_VMIN((a3), v4); \
    TOPK_MM((a0), (a1)); TOPK_MM((a2), (a3)); TOPK_VMIN(v5, v6); \
    TOPK_MM((a1), (a2)); TOPK_VMIN((a3), v5); \
    TOPK_MM((a0), (a1)); TOPK_MM((a2), (a3)); \
} while (0)

#ifndef TOPK_PREFER_2X_K4
#define TK_M3X4_BODY(a0, a1, a2, a3, p, vm, use_xor, FLT) do { \
    TOPK_VEC v4 = TK_LOADC_M((p) + 0 * TK_W, (vm), (use_xor), FLT); \
    TOPK_VEC v5 = TK_LOADC_M((p) + 1 * TK_W, (vm), (use_xor), FLT); \
    TOPK_VEC v6 = TK_LOADC_M((p) + 2 * TK_W, (vm), (use_xor), FLT); \
    TOPK_VEC v7 = TK_LOADC_M((p) + 3 * TK_W, (vm), (use_xor), FLT); \
    TK_FN(tk_sort4)(&v4, &v5, &v6, &v7); \
    TOPK_VMIN((a2), v6); TOPK_VMIN((a3), v7); \
    TOPK_VEC v8 = TK_LOADC_M((p) + 4 * TK_W, (vm), (use_xor), FLT); \
    TOPK_VEC v9 = TK_LOADC_M((p) + 5 * TK_W, (vm), (use_xor), FLT); \
    TOPK_VEC v10 = TK_LOADC_M((p) + 6 * TK_W, (vm), (use_xor), FLT); \
    TOPK_VEC v11 = TK_LOADC_M((p) + 7 * TK_W, (vm), (use_xor), FLT); \
    TK_FN(tk_sort4)(&v8, &v9, &v10, &v11); \
    TOPK_VMIN((a0), v11); TOPK_VMIN((a1), v10); TOPK_MM(v5, v8); \
    TOPK_MM((a0), v5); TOPK_MM((a1), v4); TOPK_VMIN((a2), v9); TOPK_VMIN((a3), v8); \
    TOPK_MM((a2), v5); TOPK_VMIN((a3), v4); \
    TOPK_MM((a1), (a2)); TOPK_VMIN((a3), v5); \
    TOPK_MM((a0), (a1)); TOPK_MM((a2), (a3)); \
} while (0)
#endif

#ifdef TOPK_PREFER_2X_K4
#define TK_DEF_K4_CORE(NAME, FLT) \
TTSORT_NOINLINE static long long TK_FN(NAME)(TOPK_TY *acc, const TOPK_TY *x, long long n, \
                                             TOPK_UTY xormask) { \
    TOPK_VEC vm = TOPK_SET1((TOPK_TY)xormask); \
    TOPK_VEC a0 = TK_LOADX_M(x + 0 * TK_W, vm, FLT), a1 = TK_LOADX_M(x + 1 * TK_W, vm, FLT); \
    TOPK_VEC a2 = TK_LOADX_M(x + 2 * TK_W, vm, FLT), a3 = TK_LOADX_M(x + 3 * TK_W, vm, FLT); \
    TK_FN(tk_sort4)(&a0, &a1, &a2, &a3); \
    long long i = 4 * TK_W; \
    if (i + 12 * TK_W <= n) { \
        TOPK_VEC b0 = TK_LOADX_M(x + i + 0 * TK_W, vm, FLT), b1 = TK_LOADX_M(x + i + 1 * TK_W, vm, FLT); \
        TOPK_VEC b2 = TK_LOADX_M(x + i + 2 * TK_W, vm, FLT), b3 = TK_LOADX_M(x + i + 3 * TK_W, vm, FLT); \
        TK_FN(tk_sort4)(&b0, &b1, &b2, &b3); \
        i += 4 * TK_W; \
        if (!xormask) { \
            for (; i + 8 * TK_W <= n; i += 8 * TK_W) { \
                TK_S4P4_BODY(a0, a1, a2, a3, x + i, vm, 0, FLT); \
                TK_S4P4_BODY(b0, b1, b2, b3, x + i + 4 * TK_W, vm, 0, FLT); \
            } \
        } else { \
            for (; i + 8 * TK_W <= n; i += 8 * TK_W) { \
                TK_S4P4_BODY(a0, a1, a2, a3, x + i, vm, 1, FLT); \
                TK_S4P4_BODY(b0, b1, b2, b3, x + i + 4 * TK_W, vm, 1, FLT); \
            } \
        } \
        TOPK_VMIN(a0, b3); TOPK_VMIN(a1, b2); TOPK_VMIN(a2, b1); TOPK_VMIN(a3, b0); \
        TOPK_MM(a0, a2); TOPK_MM(a1, a3); TOPK_MM(a0, a1); TOPK_MM(a2, a3); \
    } \
    TOPK_STORE(acc + 0 * TK_W, a0); TOPK_STORE(acc + 1 * TK_W, a1); \
    TOPK_STORE(acc + 2 * TK_W, a2); TOPK_STORE(acc + 3 * TK_W, a3); \
    return i; \
}
#else
#define TK_DEF_K4_CORE(NAME, FLT) \
TTSORT_NOINLINE static long long TK_FN(NAME)(TOPK_TY *acc, const TOPK_TY *x, long long n, \
                                             TOPK_UTY xormask) { \
    TOPK_VEC vm = TOPK_SET1((TOPK_TY)xormask); \
    TOPK_VEC a0 = TK_LOADX_M(x + 0 * TK_W, vm, FLT), a1 = TK_LOADX_M(x + 1 * TK_W, vm, FLT); \
    TOPK_VEC a2 = TK_LOADX_M(x + 2 * TK_W, vm, FLT), a3 = TK_LOADX_M(x + 3 * TK_W, vm, FLT); \
    TK_FN(tk_sort4)(&a0, &a1, &a2, &a3); \
    long long i = 4 * TK_W; \
    if (!xormask) { \
        for (; i + 8 * TK_W <= n; i += 8 * TK_W) TK_M3X4_BODY(a0, a1, a2, a3, x + i, vm, 0, FLT); \
    } else { \
        for (; i + 8 * TK_W <= n; i += 8 * TK_W) TK_M3X4_BODY(a0, a1, a2, a3, x + i, vm, 1, FLT); \
    } \
    TOPK_STORE(acc + 0 * TK_W, a0); TOPK_STORE(acc + 1 * TK_W, a1); \
    TOPK_STORE(acc + 2 * TK_W, a2); TOPK_STORE(acc + 3 * TK_W, a3); \
    return i; \
}
#endif

TK_DEF_K4_CORE(tk_k4_core, 0)
#ifdef TOPK_PUB_F_SMALL
TK_DEF_K4_CORE(tk_k4_core_f, 1)
#endif

TTSORT_NOINLINE static void TK_FN(tk_k4_tail)(TOPK_TY *acc, const TOPK_TY *p, TOPK_UTY xormask) {
    TOPK_VEC vm = TOPK_SET1((TOPK_TY)xormask);
    TOPK_VEC a0 = TOPK_LOAD(acc + 0 * TK_W), a1 = TOPK_LOAD(acc + 1 * TK_W);
    TOPK_VEC a2 = TOPK_LOAD(acc + 2 * TK_W), a3 = TOPK_LOAD(acc + 3 * TK_W);
    TK_S4P4_BODY(a0, a1, a2, a3, p, vm, 1, 0);
    TOPK_STORE(acc + 0 * TK_W, a0); TOPK_STORE(acc + 1 * TK_W, a1);
    TOPK_STORE(acc + 2 * TK_W, a2); TOPK_STORE(acc + 3 * TK_W, a3);
}

TTSORT_NOINLINE static void TK_FN(tk_k4)(const TOPK_TY *x, long long n, TOPK_TY *out,
                                         TOPK_UTY xormask, int is_float) {
    if (n <= 4 * TK_W) { TK_FN(tk_small_fallback)(x, n, 4, out, xormask, is_float); return; }
    TTSORT_ALIGN64 TOPK_TY buf[4 * TK_MAX_W];
#ifdef TOPK_PUB_F_SMALL
    long long i = is_float ? TK_FN(tk_k4_core_f)(buf, x, n, xormask)
                           : TK_FN(tk_k4_core)(buf, x, n, xormask);
#else
    long long i = TK_FN(tk_k4_core)(buf, x, n, xormask);
#endif
    if (i + 4 * TK_W <= n) {
#ifdef TOPK_PUB_F_SMALL
        if (is_float) {
            TTSORT_ALIGN64 TOPK_TY f4[4 * TK_MAX_W];
            for (; i + 4 * TK_W <= n; i += 4 * TK_W) {
                TK_FN(tk_flip_blk)(f4, x + i, 4 * TK_W, xormask);
                TK_FN(tk_k4_tail)(buf, f4, TOPK_MASK_ZERO);
            }
            ttsort_secure_zero(f4, sizeof f4);
        } else
#endif
        {
            for (; i + 4 * TK_W <= n; i += 4 * TK_W)
                TK_FN(tk_k4_tail)(buf, x + i, xormask);
        }
    }
    if (i < n) {
        TTSORT_ALIGN64 TOPK_TY tail[4 * TK_MAX_W];
        TK_FN(tk_pad_tail)(tail, x, i, n, 4 * TK_W, xormask, is_float);
        TK_FN(tk_k4_tail)(buf, tail, TOPK_MASK_ZERO);
        ttsort_secure_zero(tail, sizeof tail);
    }
    TK_FN(tk_finish_out)(buf, 4 * TK_W, 4, out, xormask, is_float);
}

/* ==================== S_8(16) and Sort_16 register-tier cores ==================== */

#ifdef TOPK_REGS_32

#define TK_S8_16_REG_STEP(a0, a1, a2, a3, a4, a5, a6, a7, src, vm, FLT) do { \
    TOPK_VEC v0 = TK_LOADX_M((src) + 0 * TK_W, (vm), FLT),   v1 = TK_LOADX_M((src) + 1 * TK_W, (vm), FLT); \
    TOPK_VEC v2 = TK_LOADX_M((src) + 2 * TK_W, (vm), FLT),   v3 = TK_LOADX_M((src) + 3 * TK_W, (vm), FLT); \
    TOPK_VEC v4 = TK_LOADX_M((src) + 4 * TK_W, (vm), FLT),   v5 = TK_LOADX_M((src) + 5 * TK_W, (vm), FLT); \
    TOPK_VEC v6 = TK_LOADX_M((src) + 6 * TK_W, (vm), FLT),   v7 = TK_LOADX_M((src) + 7 * TK_W, (vm), FLT); \
    TOPK_VEC v8 = TK_LOADX_M((src) + 8 * TK_W, (vm), FLT),   v9 = TK_LOADX_M((src) + 9 * TK_W, (vm), FLT); \
    TOPK_VEC v10 = TK_LOADX_M((src) + 10 * TK_W, (vm), FLT), v11 = TK_LOADX_M((src) + 11 * TK_W, (vm), FLT); \
    TOPK_VEC v12 = TK_LOADX_M((src) + 12 * TK_W, (vm), FLT), v13 = TK_LOADX_M((src) + 13 * TK_W, (vm), FLT); \
    TOPK_VEC v14 = TK_LOADX_M((src) + 14 * TK_W, (vm), FLT), v15 = TK_LOADX_M((src) + 15 * TK_W, (vm), FLT); \
    TOPK_MM(v0, v1); TOPK_MM(v2, v3); TOPK_MM(v4, v5); TOPK_MM(v6, v7); TOPK_MM(v8, v9); TOPK_MM(v10, v11); \
    TOPK_MM(v12, v13); TOPK_MM(v14, v15); TOPK_MM(v0, v2); TOPK_MM(v1, v3); TOPK_MM(v4, v6); TOPK_MM(v5, v7); \
    TOPK_MM(v8, v10); TOPK_MM(v9, v11); TOPK_MM(v12, v14); TOPK_MM(v13, v15); TOPK_MM(v0, v4); TOPK_MM(v1, v5); \
    TOPK_MM(v2, v6); TOPK_MM(v3, v7); TOPK_MM(v8, v12); TOPK_MM(v9, v13); TOPK_MM(v10, v14); TOPK_MM(v11, v15); \
    TOPK_MM(v0, v8); TOPK_MM(v1, v9); TOPK_MM(v2, v10); TOPK_MM(v3, v11); TOPK_MM(v4, v12); TOPK_MM(v5, v13); \
    TOPK_MM(v6, v14); TOPK_VMIN(v7, v15); TOPK_MM(v5, v10); TOPK_MM(v6, v9); TOPK_MM(v3, v12); TOPK_VMIN(v13, v14); \
    TOPK_VMIN(v7, v11); TOPK_MM(v1, v2); TOPK_MM(v4, v8); TOPK_MM(v1, v4); TOPK_VMIN(v7, v13); TOPK_MM(v2, v8); \
    TOPK_MM(v2, v4); TOPK_MM(v5, v6); TOPK_VMIN(v9, v10); TOPK_MM(v3, v8); TOPK_VMIN(v7, v12); TOPK_MM(v6, v8); \
    TOPK_MM(v3, v5); TOPK_VMIN(v7, v9); TOPK_MM(v3, v4); TOPK_MM(v5, v6); TOPK_VMIN(v7, v8); TOPK_MM(v6, v7); \
    TOPK_VMIN((a7), v0); TOPK_VMIN((a6), v1); TOPK_VMIN((a5), v2); TOPK_VMIN((a4), v3); \
    TOPK_VMIN((a3), v4); TOPK_VMIN((a2), v5); TOPK_VMIN((a1), v6); TOPK_VMIN((a0), v7); \
    TK_FN(tk_v8)(&(a0), &(a1), &(a2), &(a3), &(a4), &(a5), &(a6), &(a7)); \
} while (0)

#define TK_VS16_CORE_32(src, vm, FLT) \
    TOPK_VEC v0 = TK_LOADX_M((src) + 0 * TK_W, (vm), FLT),   v1 = TK_LOADX_M((src) + 1 * TK_W, (vm), FLT); \
    TOPK_VEC v2 = TK_LOADX_M((src) + 2 * TK_W, (vm), FLT),   v3 = TK_LOADX_M((src) + 3 * TK_W, (vm), FLT); \
    TOPK_VEC v4 = TK_LOADX_M((src) + 4 * TK_W, (vm), FLT),   v5 = TK_LOADX_M((src) + 5 * TK_W, (vm), FLT); \
    TOPK_VEC v6 = TK_LOADX_M((src) + 6 * TK_W, (vm), FLT),   v7 = TK_LOADX_M((src) + 7 * TK_W, (vm), FLT); \
    TOPK_VEC v8 = TK_LOADX_M((src) + 8 * TK_W, (vm), FLT),   v9 = TK_LOADX_M((src) + 9 * TK_W, (vm), FLT); \
    TOPK_VEC v10 = TK_LOADX_M((src) + 10 * TK_W, (vm), FLT), v11 = TK_LOADX_M((src) + 11 * TK_W, (vm), FLT); \
    TOPK_VEC v12 = TK_LOADX_M((src) + 12 * TK_W, (vm), FLT), v13 = TK_LOADX_M((src) + 13 * TK_W, (vm), FLT); \
    TOPK_VEC v14 = TK_LOADX_M((src) + 14 * TK_W, (vm), FLT), v15 = TK_LOADX_M((src) + 15 * TK_W, (vm), FLT); \
    TOPK_MM(v0, v13); TOPK_MM(v1, v12); TOPK_MM(v2, v15); TOPK_MM(v3, v14); \
    TOPK_MM(v4, v8);  TOPK_MM(v5, v6);  TOPK_MM(v7, v11); TOPK_MM(v9, v10); \
    TOPK_MM(v0, v5);  TOPK_MM(v1, v7);  TOPK_MM(v2, v9);  TOPK_MM(v3, v4); \
    TOPK_MM(v6, v13); TOPK_MM(v8, v14); TOPK_MM(v10, v15); TOPK_MM(v11, v12); \
    TOPK_MM(v0, v1);  TOPK_MM(v2, v3);  TOPK_MM(v4, v5);  TOPK_MM(v6, v8); \
    TOPK_MM(v7, v9);  TOPK_MM(v10, v11); TOPK_MM(v12, v13); TOPK_MM(v14, v15); \
    TOPK_MM(v0, v2);  TOPK_MM(v1, v3);  TOPK_MM(v4, v10); TOPK_MM(v5, v11); \
    TOPK_MM(v6, v7);  TOPK_MM(v8, v9);  TOPK_MM(v12, v14); TOPK_MM(v13, v15); \
    TOPK_MM(v1, v2);  TOPK_MM(v3, v12); TOPK_MM(v4, v6);  TOPK_MM(v5, v7); \
    TOPK_MM(v8, v10); TOPK_MM(v9, v11); TOPK_MM(v13, v14); TOPK_MM(v1, v4); \
    TOPK_MM(v2, v6);  TOPK_MM(v5, v8);  TOPK_MM(v7, v10); TOPK_MM(v9, v13); \
    TOPK_MM(v11, v14); TOPK_MM(v2, v4); TOPK_MM(v3, v6);  TOPK_MM(v9, v12); \
    TOPK_MM(v11, v13); TOPK_MM(v3, v5); TOPK_MM(v6, v8);  TOPK_MM(v7, v9); \
    TOPK_MM(v10, v12); TOPK_MM(v3, v4); TOPK_MM(v5, v6);  TOPK_MM(v7, v8); \
    TOPK_MM(v9, v10); TOPK_MM(v11, v12); TOPK_MM(v6, v7); TOPK_MM(v8, v9);

#define TK_DEF_VS16_COPY_32(NAME, FLT) \
TTSORT_NOINLINE static void TK_FN(NAME)(const TOPK_TY *src, TOPK_TY *dst, TOPK_UTY xormask) { \
    TOPK_VEC vm = TOPK_SET1((TOPK_TY)xormask); \
    TK_VS16_CORE_32(src, vm, FLT) \
    TOPK_STORE(dst + 0 * TK_W, v0);   TOPK_STORE(dst + 1 * TK_W, v1); \
    TOPK_STORE(dst + 2 * TK_W, v2);   TOPK_STORE(dst + 3 * TK_W, v3); \
    TOPK_STORE(dst + 4 * TK_W, v4);   TOPK_STORE(dst + 5 * TK_W, v5); \
    TOPK_STORE(dst + 6 * TK_W, v6);   TOPK_STORE(dst + 7 * TK_W, v7); \
    TOPK_STORE(dst + 8 * TK_W, v8);   TOPK_STORE(dst + 9 * TK_W, v9); \
    TOPK_STORE(dst + 10 * TK_W, v10); TOPK_STORE(dst + 11 * TK_W, v11); \
    TOPK_STORE(dst + 12 * TK_W, v12); TOPK_STORE(dst + 13 * TK_W, v13); \
    TOPK_STORE(dst + 14 * TK_W, v14); TOPK_STORE(dst + 15 * TK_W, v15); \
}

#define TK_DEF_VS16_FOLD_32(NAME, FLT) \
TTSORT_NOINLINE static void TK_FN(NAME)(const TOPK_TY *src, TOPK_TY *acc, TOPK_UTY xormask) { \
    TOPK_VEC vm = TOPK_SET1((TOPK_TY)xormask); \
    TK_VS16_CORE_32(src, vm, FLT) \
    TOPK_VMIN(v0, TOPK_LOAD(acc + 15 * TK_W));  TOPK_VMIN(v1, TOPK_LOAD(acc + 14 * TK_W)); \
    TOPK_VMIN(v2, TOPK_LOAD(acc + 13 * TK_W));  TOPK_VMIN(v3, TOPK_LOAD(acc + 12 * TK_W)); \
    TOPK_VMIN(v4, TOPK_LOAD(acc + 11 * TK_W));  TOPK_VMIN(v5, TOPK_LOAD(acc + 10 * TK_W)); \
    TOPK_VMIN(v6, TOPK_LOAD(acc + 9 * TK_W));   TOPK_VMIN(v7, TOPK_LOAD(acc + 8 * TK_W)); \
    TOPK_VMIN(v8, TOPK_LOAD(acc + 7 * TK_W));   TOPK_VMIN(v9, TOPK_LOAD(acc + 6 * TK_W)); \
    TOPK_VMIN(v10, TOPK_LOAD(acc + 5 * TK_W));  TOPK_VMIN(v11, TOPK_LOAD(acc + 4 * TK_W)); \
    TOPK_VMIN(v12, TOPK_LOAD(acc + 3 * TK_W));  TOPK_VMIN(v13, TOPK_LOAD(acc + 2 * TK_W)); \
    TOPK_VMIN(v14, TOPK_LOAD(acc + 1 * TK_W));  TOPK_VMIN(v15, TOPK_LOAD(acc + 0 * TK_W)); \
    TOPK_MM(v15, v7); TOPK_MM(v14, v6); TOPK_MM(v13, v5); TOPK_MM(v12, v4); \
    TOPK_MM(v11, v3); TOPK_MM(v10, v2); TOPK_MM(v9, v1);  TOPK_MM(v8, v0); \
    TK_FN(tk_v8)(&v15, &v14, &v13, &v12, &v11, &v10, &v9, &v8); \
    TK_FN(tk_v8)(&v7,  &v6,  &v5,  &v4,  &v3,  &v2,  &v1, &v0); \
    TOPK_STORE(acc + 0 * TK_W, v15);  TOPK_STORE(acc + 1 * TK_W, v14); \
    TOPK_STORE(acc + 2 * TK_W, v13);  TOPK_STORE(acc + 3 * TK_W, v12); \
    TOPK_STORE(acc + 4 * TK_W, v11);  TOPK_STORE(acc + 5 * TK_W, v10); \
    TOPK_STORE(acc + 6 * TK_W, v9);   TOPK_STORE(acc + 7 * TK_W, v8); \
    TOPK_STORE(acc + 8 * TK_W, v7);   TOPK_STORE(acc + 9 * TK_W, v6); \
    TOPK_STORE(acc + 10 * TK_W, v5);  TOPK_STORE(acc + 11 * TK_W, v4); \
    TOPK_STORE(acc + 12 * TK_W, v3);  TOPK_STORE(acc + 13 * TK_W, v2); \
    TOPK_STORE(acc + 14 * TK_W, v1);  TOPK_STORE(acc + 15 * TK_W, v0); \
}

#if TTSORT_MAX_STACK_BYTES >= 2048
TK_DEF_VS16_COPY_32(tk_vs16_copy, 0)
TK_DEF_VS16_FOLD_32(tk_vs16_fold_v16, 0)
#ifdef TOPK_PUB_F_SMALL
#if TTSORT_MAX_STACK_BYTES >= 8192
TK_DEF_VS16_COPY_32(tk_vs16_copy_f, 1)
#endif
TK_DEF_VS16_FOLD_32(tk_vs16_fold_v16_f, 1)
#endif
#endif

#else /* 16-register 12-pebble S_8(16) and Sort_16. */

#define TK_DEF_S8_16_MIN_ACC(NAME, FLT) \
TTSORT_NOINLINE static void TK_FN(NAME)(const TOPK_TY *src, TOPK_TY *acc, \
                                        TOPK_TY *ev, TOPK_UTY xormask) { \
    TOPK_VEC vm = TOPK_SET1((TOPK_TY)xormask); \
    TOPK_VEC r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11; \
    r0 = TK_LOADX_M(src + 0 * TK_W, vm, FLT); r1 = TK_LOADX_M(src + 1 * TK_W, vm, FLT); TOPK_MM(r0, r1); \
    r2 = TK_LOADX_M(src + 2 * TK_W, vm, FLT); r3 = TK_LOADX_M(src + 3 * TK_W, vm, FLT); TOPK_MM(r2, r3); \
    TOPK_MM(r0, r2); TOPK_MM(r1, r3); \
    r4 = TK_LOADX_M(src + 4 * TK_W, vm, FLT); r5 = TK_LOADX_M(src + 5 * TK_W, vm, FLT); TOPK_MM(r4, r5); \
    r6 = TK_LOADX_M(src + 6 * TK_W, vm, FLT); r7 = TK_LOADX_M(src + 7 * TK_W, vm, FLT); TOPK_MM(r6, r7); \
    TOPK_MM(r4, r6); TOPK_MM(r5, r7); \
    TOPK_MM(r0, r4); TOPK_MM(r1, r5); TOPK_MM(r2, r6); TOPK_MM(r3, r7); \
    r8 = TK_LOADX_M(src + 8 * TK_W, vm, FLT); r9 = TK_LOADX_M(src + 9 * TK_W, vm, FLT); TOPK_MM(r8, r9); \
    r10 = TK_LOADX_M(src + 10 * TK_W, vm, FLT); r11 = TK_LOADX_M(src + 11 * TK_W, vm, FLT); TOPK_MM(r10, r11); \
    TOPK_MM(r8, r10); TOPK_MM(r9, r11); \
    TOPK_STORE(ev + 0 * TK_W, r7); TOPK_STORE(ev + 1 * TK_W, r6); \
    TOPK_STORE(ev + 2 * TK_W, r5); TOPK_STORE(ev + 3 * TK_W, r4); TK_BARRIER(); \
    r7 = TK_LOADX_M(src + 12 * TK_W, vm, FLT); r6 = TK_LOADX_M(src + 13 * TK_W, vm, FLT); TOPK_MM(r7, r6); \
    r5 = TK_LOADX_M(src + 14 * TK_W, vm, FLT); r4 = TK_LOADX_M(src + 15 * TK_W, vm, FLT); TOPK_MM(r5, r4); \
    TOPK_MM(r7, r5); TOPK_MM(r6, r4); \
    TOPK_MM(r8, r7); TOPK_MM(r0, r8); \
    TK_MIN_ACC(acc, 7, r0); \
    TOPK_MM(r9, r6); TOPK_MM(r10, r5); TOPK_MM(r11, r4); TOPK_MM(r1, r9); TOPK_MM(r2, r10); \
    TOPK_MM(r3, r11); TOPK_MM(r1, r2); r0 = TOPK_LOAD(ev + 0 * TK_W); TOPK_VMIN(r0, r4); \
    TOPK_VMIN(r0, r11); r4 = TOPK_LOAD(ev + 3 * TK_W); TOPK_MM(r4, r7); TOPK_MM(r3, r7); \
    TOPK_MM(r4, r8); TOPK_MM(r1, r4); \
    TK_MIN_ACC(acc, 6, r1); \
    TOPK_MM(r2, r8); TOPK_MM(r2, r4); \
    TK_MIN_ACC(acc, 5, r2); \
    TOPK_MM(r3, r8); r11 = TOPK_LOAD(ev + 2 * TK_W); TOPK_MM(r11, r6); TOPK_MM(r11, r10); \
    r1 = TOPK_LOAD(ev + 1 * TK_W); TOPK_MM(r1, r5); TOPK_VMIN(r6, r5); TOPK_VMIN(r0, r6); TOPK_VMIN(r0, r7); \
    TOPK_MM(r1, r9); TOPK_VMIN(r9, r10); TOPK_VMIN(r0, r9); TOPK_MM(r11, r1); TOPK_MM(r1, r8); \
    TOPK_VMIN(r0, r8); TOPK_MM(r3, r11); TOPK_MM(r3, r4); \
    TK_MIN_ACC(acc, 4, r3); \
    TK_MIN_ACC(acc, 3, r4); \
    TOPK_MM(r11, r1); \
    TK_MIN_ACC(acc, 2, r11); \
    TOPK_MM(r1, r0); \
    TK_MIN_ACC(acc, 0, r0); \
    TK_MIN_ACC(acc, 1, r1); \
}

TK_DEF_S8_16_MIN_ACC(tk_s8_16_min_acc, 0)
#ifdef TOPK_PUB_F_SMALL
TK_DEF_S8_16_MIN_ACC(tk_s8_16_min_acc_f, 1)
#endif

/* Unified pebble-12 Sort_16 core parameterized by eviction buffer, output sink, and load mode. */
#define TK_VS16_PEBBLE12(src, vm, ev_buf, EMIT_STORE, EMIT_LOAD, EMIT_OUT, FLT) \
    TOPK_VEC r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11; \
    r0 = TK_LOADX_M((src) + 5 * TK_W, (vm), FLT);  r1 = TK_LOADX_M((src) + 6 * TK_W, (vm), FLT);  TOPK_MM(r0, r1); \
    r2 = TK_LOADX_M((src) + 9 * TK_W, (vm), FLT);  r3 = TK_LOADX_M((src) + 10 * TK_W, (vm), FLT); TOPK_MM(r2, r3); \
    r4 = TK_LOADX_M((src) + 1 * TK_W, (vm), FLT);  r5 = TK_LOADX_M((src) + 12 * TK_W, (vm), FLT); TOPK_MM(r4, r5); \
    r6 = TK_LOADX_M((src) + 3 * TK_W, (vm), FLT);  r7 = TK_LOADX_M((src) + 14 * TK_W, (vm), FLT); TOPK_MM(r6, r7); \
    r8 = TK_LOADX_M((src) + 7 * TK_W, (vm), FLT);  r9 = TK_LOADX_M((src) + 11 * TK_W, (vm), FLT); TOPK_MM(r8, r9); \
    TOPK_MM(r4, r8); TOPK_MM(r9, r5); \
    r10 = TK_LOADX_M((src) + 2 * TK_W, (vm), FLT); r11 = TK_LOADX_M((src) + 15 * TK_W, (vm), FLT); TOPK_MM(r10, r11); \
    TOPK_MM(r3, r11); TOPK_MM(r3, r9); TOPK_MM(r10, r2); TOPK_MM(r8, r2); \
    EMIT_STORE(ev_buf, 0, 12, r5); EMIT_STORE(ev_buf, 1, 7, r8); TK_BARRIER(); \
    r5 = TK_LOADX_M((src) + 4 * TK_W, (vm), FLT); r8 = TK_LOADX_M((src) + 8 * TK_W, (vm), FLT); \
    TOPK_MM(r5, r8); TOPK_MM(r6, r5); TOPK_MM(r8, r7); TOPK_MM(r7, r11); TOPK_MM(r10, r6); \
    EMIT_STORE(ev_buf, 2, 14, r7); EMIT_STORE(ev_buf, 3, 15, r11); TK_BARRIER(); \
    r7 = TK_LOADX_M((src) + 0 * TK_W, (vm), FLT); r11 = TK_LOADX_M((src) + 13 * TK_W, (vm), FLT); \
    TOPK_MM(r7, r11); TOPK_MM(r1, r11); TOPK_MM(r7, r0); TOPK_MM(r5, r0); TOPK_MM(r0, r9); \
    TOPK_MM(r1, r8); TOPK_MM(r8, r2); TOPK_MM(r7, r4); TOPK_MM(r7, r10); \
    EMIT_OUT(0, r7); TK_BARRIER(); \
    TOPK_MM(r5, r3); TOPK_MM(r2, r9); r7 = EMIT_LOAD(ev_buf, 1, 7); TOPK_MM(r1, r7); TOPK_MM(r5, r1); \
    TOPK_MM(r0, r7); TOPK_MM(r4, r6); TOPK_MM(r4, r10); TOPK_MM(r4, r5); \
    EMIT_OUT(1, r4); TOPK_MM(r10, r1); TOPK_MM(r10, r5); EMIT_OUT(2, r10); TK_BARRIER(); \
    r4 = EMIT_LOAD(ev_buf, 0, 12); TOPK_MM(r4, r11); r10 = EMIT_LOAD(ev_buf, 3, 15); TOPK_MM(r11, r10); \
    EMIT_OUT(15, r10); TK_BARRIER(); \
    r10 = EMIT_LOAD(ev_buf, 2, 14); TOPK_MM(r4, r10); TOPK_MM(r11, r10); TOPK_MM(r9, r10); EMIT_OUT(14, r10); \
    TOPK_MM(r2, r11); TOPK_MM(r9, r11); EMIT_OUT(13, r11); \
    TOPK_MM(r8, r3); TOPK_MM(r7, r3); TOPK_MM(r6, r4); TOPK_MM(r6, r1); TOPK_MM(r2, r4); TOPK_MM(r7, r2); TOPK_MM(r3, r4); TOPK_MM(r9, r4); \
    EMIT_OUT(11, r9); EMIT_OUT(12, r4); TOPK_MM(r2, r3); EMIT_OUT(10, r3); \
    TOPK_MM(r0, r8); TOPK_MM(r1, r8); TOPK_MM(r6, r0); TOPK_MM(r6, r5); EMIT_OUT(3, r6); EMIT_OUT(4, r5); \
    TOPK_MM(r0, r1); EMIT_OUT(5, r0); TOPK_MM(r7, r8); TOPK_MM(r8, r2); EMIT_OUT(8, r8); EMIT_OUT(9, r2); \
    TOPK_MM(r1, r7); EMIT_OUT(6, r1); EMIT_OUT(7, r7);

#define TK_EV_DST_STORE(buf, ev_i, dst_i, reg) TOPK_STORE((buf) + (dst_i) * TK_W, (reg))
#define TK_EV_DST_LOAD(buf, ev_i, dst_i)       TOPK_LOAD((buf) + (dst_i) * TK_W)
#define TK_EV_TMP_STORE(buf, ev_i, dst_i, reg) TOPK_STORE((buf) + (ev_i) * TK_W, (reg))
#define TK_EV_TMP_LOAD(buf, ev_i, dst_i)       TOPK_LOAD((buf) + (ev_i) * TK_W)
#define TK_OUT_DST(idx, reg)                   TOPK_STORE(dst + (idx) * TK_W, (reg))
#define TK_OUT_ACC(idx, reg)                   TK_MIN_ACC(acc, 15 - (idx), (reg))

#if TTSORT_MAX_STACK_BYTES >= 2048
TTSORT_NOINLINE static void TK_FN(tk_vs16_copy)(const TOPK_TY *src, TOPK_TY *dst, TOPK_UTY xormask) {
    TOPK_VEC vm = TOPK_SET1((TOPK_TY)xormask);
    TK_VS16_PEBBLE12(src, vm, dst, TK_EV_DST_STORE, TK_EV_DST_LOAD, TK_OUT_DST, 0)
}

TTSORT_NOINLINE static void TK_FN(tk_vs16_min_acc)(const TOPK_TY *src, TOPK_TY *acc,
                                                   TOPK_TY *tk_ev, TOPK_UTY xormask) {
    TOPK_VEC vm = TOPK_SET1((TOPK_TY)xormask);
    TK_VS16_PEBBLE12(src, vm, tk_ev, TK_EV_TMP_STORE, TK_EV_TMP_LOAD, TK_OUT_ACC, 0)
}

#ifdef TOPK_PUB_F_SMALL
#if TTSORT_MAX_STACK_BYTES >= 8192
TTSORT_NOINLINE static void TK_FN(tk_vs16_copy_f)(const TOPK_TY *src, TOPK_TY *dst, TOPK_UTY xormask) {
    TOPK_VEC vm = TOPK_SET1((TOPK_TY)xormask);
    TK_VS16_PEBBLE12(src, vm, dst, TK_EV_DST_STORE, TK_EV_DST_LOAD, TK_OUT_DST, 1)
}
#endif

TTSORT_NOINLINE static void TK_FN(tk_vs16_min_acc_f)(const TOPK_TY *src, TOPK_TY *acc,
                                                     TOPK_TY *tk_ev, TOPK_UTY xormask) {
    TOPK_VEC vm = TOPK_SET1((TOPK_TY)xormask);
    TK_VS16_PEBBLE12(src, vm, tk_ev, TK_EV_TMP_STORE, TK_EV_TMP_LOAD, TK_OUT_ACC, 1)
}
#endif
#endif

#endif /* TOPK_REGS_32 */

/* ==================== k = 5..8: S_8(16) + bitonic merge ==================== */

/* Shared tail/remainder fold8 (always operates on pre-flipped integer block with zvm or vm). */
TTSORT_NOINLINE static void TK_FN(tk_fold8)(const TOPK_TY *src, TOPK_TY *acc, TOPK_UTY xormask) {
    TOPK_VEC vm = TOPK_SET1((TOPK_TY)xormask);
    TOPK_VEC v0 = TK_LOADX(src + 0 * TK_W, vm), v1 = TK_LOADX(src + 1 * TK_W, vm);
    TOPK_VEC v2 = TK_LOADX(src + 2 * TK_W, vm), v3 = TK_LOADX(src + 3 * TK_W, vm);
    TOPK_VEC v4 = TK_LOADX(src + 4 * TK_W, vm), v5 = TK_LOADX(src + 5 * TK_W, vm);
    TOPK_VEC v6 = TK_LOADX(src + 6 * TK_W, vm), v7 = TK_LOADX(src + 7 * TK_W, vm);
    TK_FN(tk_sort8)(&v0, &v1, &v2, &v3, &v4, &v5, &v6, &v7);
    TOPK_VEC m0 = TOPK_LOAD(acc + 0 * TK_W); TOPK_VMIN(m0, v7);
    TOPK_VEC m1 = TOPK_LOAD(acc + 1 * TK_W); TOPK_VMIN(m1, v6);
    TOPK_VEC m2 = TOPK_LOAD(acc + 2 * TK_W); TOPK_VMIN(m2, v5);
    TOPK_VEC m3 = TOPK_LOAD(acc + 3 * TK_W); TOPK_VMIN(m3, v4);
    TOPK_VEC m4 = TOPK_LOAD(acc + 4 * TK_W); TOPK_VMIN(m4, v3);
    TOPK_VEC m5 = TOPK_LOAD(acc + 5 * TK_W); TOPK_VMIN(m5, v2);
    TOPK_VEC m6 = TOPK_LOAD(acc + 6 * TK_W); TOPK_VMIN(m6, v1);
    TOPK_VEC m7 = TOPK_LOAD(acc + 7 * TK_W); TOPK_VMIN(m7, v0);
    TK_FN(tk_v8)(&m0, &m1, &m2, &m3, &m4, &m5, &m6, &m7);
    TOPK_STORE(acc + 0 * TK_W, m0); TOPK_STORE(acc + 1 * TK_W, m1);
    TOPK_STORE(acc + 2 * TK_W, m2); TOPK_STORE(acc + 3 * TK_W, m3);
    TOPK_STORE(acc + 4 * TK_W, m4); TOPK_STORE(acc + 5 * TK_W, m5);
    TOPK_STORE(acc + 6 * TK_W, m6); TOPK_STORE(acc + 7 * TK_W, m7);
}

#ifdef TOPK_REGS_32
#define TK_DEF_K8_CORE_32(NAME, FLT) \
TTSORT_NOINLINE static long long TK_FN(NAME)(TOPK_TY *acc, const TOPK_TY *x, long long n, \
                                             TOPK_UTY xormask) { \
    TOPK_VEC vm = TOPK_SET1((TOPK_TY)xormask); \
    TOPK_VEC a0 = TK_LOADX_M(x + 0 * TK_W, vm, FLT), a1 = TK_LOADX_M(x + 1 * TK_W, vm, FLT); \
    TOPK_VEC a2 = TK_LOADX_M(x + 2 * TK_W, vm, FLT), a3 = TK_LOADX_M(x + 3 * TK_W, vm, FLT); \
    TOPK_VEC a4 = TK_LOADX_M(x + 4 * TK_W, vm, FLT), a5 = TK_LOADX_M(x + 5 * TK_W, vm, FLT); \
    TOPK_VEC a6 = TK_LOADX_M(x + 6 * TK_W, vm, FLT), a7 = TK_LOADX_M(x + 7 * TK_W, vm, FLT); \
    TK_FN(tk_sort8)(&a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7); \
    long long i = 8 * TK_W; \
    for (; i + 16 * TK_W <= n; i += 16 * TK_W) \
        TK_S8_16_REG_STEP(a0, a1, a2, a3, a4, a5, a6, a7, x + i, vm, FLT); \
    TOPK_STORE(acc + 0 * TK_W, a0); TOPK_STORE(acc + 1 * TK_W, a1); \
    TOPK_STORE(acc + 2 * TK_W, a2); TOPK_STORE(acc + 3 * TK_W, a3); \
    TOPK_STORE(acc + 4 * TK_W, a4); TOPK_STORE(acc + 5 * TK_W, a5); \
    TOPK_STORE(acc + 6 * TK_W, a6); TOPK_STORE(acc + 7 * TK_W, a7); \
    return i; \
}

TK_DEF_K8_CORE_32(tk_k8_core, 0)
#ifdef TOPK_PUB_F_SMALL
TK_DEF_K8_CORE_32(tk_k8_core_f, 1)
#endif

TTSORT_NOINLINE static void TK_FN(tk_k8)(const TOPK_TY *x, long long n, long long k,
                                         TOPK_TY *out, TOPK_UTY xormask, int is_float) {
    if (n <= 8 * TK_W) { TK_FN(tk_small_fallback)(x, n, k, out, xormask, is_float); return; }
    TTSORT_ALIGN64 TOPK_TY acc[8 * TK_MAX_W];
#ifdef TOPK_PUB_F_SMALL
    long long i = is_float ? TK_FN(tk_k8_core_f)(acc, x, n, xormask)
                           : TK_FN(tk_k8_core)(acc, x, n, xormask);
#else
    long long i = TK_FN(tk_k8_core)(acc, x, n, xormask);
#endif
    if (i + 8 * TK_W <= n) {
#ifdef TOPK_PUB_F_SMALL
        if (is_float) {
            TTSORT_ALIGN64 TOPK_TY f8[8 * TK_MAX_W];
            TK_FN(tk_flip_blk)(f8, x + i, 8 * TK_W, xormask);
            TK_FN(tk_fold8)(f8, acc, TOPK_MASK_ZERO);
            ttsort_secure_zero(f8, sizeof f8);
        } else {
            TK_FN(tk_fold8)(x + i, acc, xormask);
        }
#else
        TK_FN(tk_fold8)(x + i, acc, xormask);
#endif
        i += 8 * TK_W;
    }
    if (i < n) {
        TTSORT_ALIGN64 TOPK_TY tail[8 * TK_MAX_W];
        TK_FN(tk_pad_tail)(tail, x, i, n, 8 * TK_W, xormask, is_float);
        TK_FN(tk_fold8)(tail, acc, TOPK_MASK_ZERO);
        ttsort_secure_zero(tail, sizeof tail);
    }
    TK_FN(tk_finish_out)(acc, 8 * TK_W, k, out, xormask, is_float);
}

#if TTSORT_MAX_STACK_BYTES >= 2048
/* k = 9..16: fused Sort_16 + acc min + in-register V_16. */
TTSORT_NOINLINE static void TK_FN(tk_k16)(const TOPK_TY *x, long long n, long long k,
                                          TOPK_TY *out, TOPK_UTY xormask, int is_float) {
    if (n <= 16 * TK_W) { TK_FN(tk_small_fallback)(x, n, k, out, xormask, is_float); return; }
    TTSORT_ALIGN64 TOPK_TY acc[16 * TK_MAX_W];
    long long i = 16 * TK_W;
#ifdef TOPK_PUB_F_SMALL
    if (is_float) {
#if TTSORT_MAX_STACK_BYTES >= 8192
        TK_FN(tk_vs16_copy_f)(x, acc, xormask);
#else
        TK_FN(tk_flip_blk)(acc, x, 16 * TK_W, xormask);
        TK_FN(tk_vs16_copy)(acc, acc, TOPK_MASK_ZERO);
#endif
        for (; i + 16 * TK_W <= n; i += 16 * TK_W)
            TK_FN(tk_vs16_fold_v16_f)(x + i, acc, xormask);
    } else
#endif
    {
        TK_FN(tk_vs16_copy)(x, acc, xormask);
        for (; i + 16 * TK_W <= n; i += 16 * TK_W)
            TK_FN(tk_vs16_fold_v16)(x + i, acc, xormask);
    }
    if (i < n) {
        TTSORT_ALIGN64 TOPK_TY tail[16 * TK_MAX_W];
        TK_FN(tk_pad_tail)(tail, x, i, n, 16 * TK_W, xormask, is_float);
        TK_FN(tk_vs16_fold_v16)(tail, acc, TOPK_MASK_ZERO);
        ttsort_secure_zero(tail, sizeof tail);
    }
    TK_FN(tk_finish_out)(acc, 16 * TK_W, k, out, xormask, is_float);
    if (TTSORT_MAX_STACK_BYTES < 4096 || n >= 4096) ttsort_wipe_spills_1024();
}
#endif
#else
TTSORT_NOINLINE static void TK_FN(tk_v8_mem)(TOPK_TY *a) {
    TOPK_VEC m0 = TOPK_LOAD(a + 0 * TK_W), m1 = TOPK_LOAD(a + 1 * TK_W);
    TOPK_VEC m2 = TOPK_LOAD(a + 2 * TK_W), m3 = TOPK_LOAD(a + 3 * TK_W);
    TOPK_VEC m4 = TOPK_LOAD(a + 4 * TK_W), m5 = TOPK_LOAD(a + 5 * TK_W);
    TOPK_VEC m6 = TOPK_LOAD(a + 6 * TK_W), m7 = TOPK_LOAD(a + 7 * TK_W);
    TK_FN(tk_v8)(&m0, &m1, &m2, &m3, &m4, &m5, &m6, &m7);
    TOPK_STORE(a + 0 * TK_W, m0); TOPK_STORE(a + 1 * TK_W, m1);
    TOPK_STORE(a + 2 * TK_W, m2); TOPK_STORE(a + 3 * TK_W, m3);
    TOPK_STORE(a + 4 * TK_W, m4); TOPK_STORE(a + 5 * TK_W, m5);
    TOPK_STORE(a + 6 * TK_W, m6); TOPK_STORE(a + 7 * TK_W, m7);
}

TTSORT_NOINLINE static void TK_FN(tk_k8)(const TOPK_TY *x, long long n, long long k,
                                         TOPK_TY *out, TOPK_UTY xormask, int is_float) {
    if (n <= 8 * TK_W) { TK_FN(tk_small_fallback)(x, n, k, out, xormask, is_float); return; }
    TTSORT_ALIGN64 TOPK_TY acc[8 * TK_MAX_W];
#ifdef TOPK_PUB_F_SMALL
    if (is_float) TK_FN(tk_flip_blk)(acc, x, 8 * TK_W, xormask);
    else {
        TOPK_VEC vm = TOPK_SET1((TOPK_TY)xormask);
        for (int j = 0; j < 8; j++) TOPK_STORE(acc + j * TK_W, TK_LOADX(x + j * TK_W, vm));
    }
#else
    {
        TOPK_VEC vm = TOPK_SET1((TOPK_TY)xormask);
        for (int j = 0; j < 8; j++) TOPK_STORE(acc + j * TK_W, TK_LOADX(x + j * TK_W, vm));
    }
#endif
    {
        TOPK_VEC v0 = TOPK_LOAD(acc + 0 * TK_W), v1 = TOPK_LOAD(acc + 1 * TK_W);
        TOPK_VEC v2 = TOPK_LOAD(acc + 2 * TK_W), v3 = TOPK_LOAD(acc + 3 * TK_W);
        TOPK_VEC v4 = TOPK_LOAD(acc + 4 * TK_W), v5 = TOPK_LOAD(acc + 5 * TK_W);
        TOPK_VEC v6 = TOPK_LOAD(acc + 6 * TK_W), v7 = TOPK_LOAD(acc + 7 * TK_W);
        TK_FN(tk_sort8)(&v0, &v1, &v2, &v3, &v4, &v5, &v6, &v7);
        TOPK_STORE(acc + 0 * TK_W, v0); TOPK_STORE(acc + 1 * TK_W, v1);
        TOPK_STORE(acc + 2 * TK_W, v2); TOPK_STORE(acc + 3 * TK_W, v3);
        TOPK_STORE(acc + 4 * TK_W, v4); TOPK_STORE(acc + 5 * TK_W, v5);
        TOPK_STORE(acc + 6 * TK_W, v6); TOPK_STORE(acc + 7 * TK_W, v7);
    }
    TTSORT_ALIGN64 TOPK_TY ev[4 * TK_MAX_W];
    long long i = 8 * TK_W;
#ifdef TOPK_PUB_F_SMALL
    if (is_float) {
        for (; i + 16 * TK_W <= n; i += 16 * TK_W) {
            TK_FN(tk_s8_16_min_acc_f)(x + i, acc, ev, xormask);
            TK_FN(tk_v8_mem)(acc);
        }
    } else
#endif
    {
        for (; i + 16 * TK_W <= n; i += 16 * TK_W) {
            TK_FN(tk_s8_16_min_acc)(x + i, acc, ev, xormask);
            TK_FN(tk_v8_mem)(acc);
        }
    }
    if (i + 8 * TK_W <= n) {
#ifdef TOPK_PUB_F_SMALL
        if (is_float) {
            TTSORT_ALIGN64 TOPK_TY f8[8 * TK_MAX_W];
            TK_FN(tk_flip_blk)(f8, x + i, 8 * TK_W, xormask);
            TK_FN(tk_fold8)(f8, acc, TOPK_MASK_ZERO);
            ttsort_secure_zero(f8, sizeof f8);
        } else {
            TK_FN(tk_fold8)(x + i, acc, xormask);
        }
#else
        TK_FN(tk_fold8)(x + i, acc, xormask);
#endif
        i += 8 * TK_W;
    }
    if (i < n) {
        TTSORT_ALIGN64 TOPK_TY tail[8 * TK_MAX_W];
        TK_FN(tk_pad_tail)(tail, x, i, n, 8 * TK_W, xormask, is_float);
        TK_FN(tk_fold8)(tail, acc, TOPK_MASK_ZERO);
        ttsort_secure_zero(tail, sizeof tail);
    }
    ttsort_secure_zero(ev, sizeof ev);
    TK_FN(tk_finish_out)(acc, 8 * TK_W, k, out, xormask, is_float);
}

#if TTSORT_MAX_STACK_BYTES >= 2048
/* k = 9..16: Sort_16 fused with acc min + V_16. */
TTSORT_NOINLINE static void TK_FN(tk_v16_inplace)(TOPK_TY *a) {
    TOPK_VEC l0 = TOPK_LOAD(a + 0 * TK_W), h0 = TOPK_LOAD(a + 8 * TK_W);  TOPK_MM(l0, h0); TOPK_STORE(a + 8 * TK_W, h0);
    TOPK_VEC l1 = TOPK_LOAD(a + 1 * TK_W), h1 = TOPK_LOAD(a + 9 * TK_W);  TOPK_MM(l1, h1); TOPK_STORE(a + 9 * TK_W, h1);
    TOPK_VEC l2 = TOPK_LOAD(a + 2 * TK_W), h2 = TOPK_LOAD(a + 10 * TK_W); TOPK_MM(l2, h2); TOPK_STORE(a + 10 * TK_W, h2);
    TOPK_VEC l3 = TOPK_LOAD(a + 3 * TK_W), h3 = TOPK_LOAD(a + 11 * TK_W); TOPK_MM(l3, h3); TOPK_STORE(a + 11 * TK_W, h3);
    TOPK_VEC l4 = TOPK_LOAD(a + 4 * TK_W), h4 = TOPK_LOAD(a + 12 * TK_W); TOPK_MM(l4, h4); TOPK_STORE(a + 12 * TK_W, h4);
    TOPK_VEC l5 = TOPK_LOAD(a + 5 * TK_W), h5 = TOPK_LOAD(a + 13 * TK_W); TOPK_MM(l5, h5); TOPK_STORE(a + 13 * TK_W, h5);
    TOPK_VEC l6 = TOPK_LOAD(a + 6 * TK_W), h6 = TOPK_LOAD(a + 14 * TK_W); TOPK_MM(l6, h6); TOPK_STORE(a + 14 * TK_W, h6);
    TOPK_VEC l7 = TOPK_LOAD(a + 7 * TK_W), h7 = TOPK_LOAD(a + 15 * TK_W); TOPK_MM(l7, h7); TOPK_STORE(a + 15 * TK_W, h7);
    TK_FN(tk_v8)(&l0, &l1, &l2, &l3, &l4, &l5, &l6, &l7);
    TOPK_STORE(a + 0 * TK_W, l0); TOPK_STORE(a + 1 * TK_W, l1); TOPK_STORE(a + 2 * TK_W, l2); TOPK_STORE(a + 3 * TK_W, l3);
    TOPK_STORE(a + 4 * TK_W, l4); TOPK_STORE(a + 5 * TK_W, l5); TOPK_STORE(a + 6 * TK_W, l6); TOPK_STORE(a + 7 * TK_W, l7);
    TK_FN(tk_v8_mem)(a + 8 * TK_W);
}

TTSORT_NOINLINE static void TK_FN(tk_k16)(const TOPK_TY *x, long long n, long long k,
                                          TOPK_TY *out, TOPK_UTY xormask, int is_float) {
    if (n <= 16 * TK_W) { TK_FN(tk_small_fallback)(x, n, k, out, xormask, is_float); return; }
    TTSORT_ALIGN64 TOPK_TY acc[16 * TK_MAX_W];
    TTSORT_ALIGN64 TOPK_TY ev[4 * TK_MAX_W];
    long long i = 16 * TK_W;
#ifdef TOPK_PUB_F_SMALL
    if (is_float) {
#if TTSORT_MAX_STACK_BYTES >= 8192
        TK_FN(tk_vs16_copy_f)(x, acc, xormask);
#else
        TK_FN(tk_flip_blk)(acc, x, 16 * TK_W, xormask);
        TK_FN(tk_vs16_copy)(acc, acc, TOPK_MASK_ZERO);
#endif
        for (; i + 16 * TK_W <= n; i += 16 * TK_W) {
            TK_FN(tk_vs16_min_acc_f)(x + i, acc, ev, xormask);
            TK_FN(tk_v16_inplace)(acc);
        }
    } else
#endif
    {
        TK_FN(tk_vs16_copy)(x, acc, xormask);
        for (; i + 16 * TK_W <= n; i += 16 * TK_W) {
            TK_FN(tk_vs16_min_acc)(x + i, acc, ev, xormask);
            TK_FN(tk_v16_inplace)(acc);
        }
    }
    if (i < n) {
        TTSORT_ALIGN64 TOPK_TY tail[16 * TK_MAX_W];
        TK_FN(tk_pad_tail)(tail, x, i, n, 16 * TK_W, xormask, is_float);
        TK_FN(tk_vs16_min_acc)(tail, acc, ev, TOPK_MASK_ZERO);
        TK_FN(tk_v16_inplace)(acc);
        ttsort_secure_zero(tail, sizeof tail);
    }
    ttsort_secure_zero(ev, sizeof ev);
    TK_FN(tk_finish_out)(acc, 16 * TK_W, k, out, xormask, is_float);
    if (TTSORT_MAX_STACK_BYTES < 4096 || n >= 4096) ttsort_wipe_spills_1024();
}
#endif
#endif

#if TTSORT_MAX_STACK_BYTES >= 8192
/* ==================== k = 17..32: 2*Sort_16 + 2-pass M_32 + V_32 ==================== */

TK_AINLINE void TK_FN(tk_m32_pass1)(TOPK_TY *blk) {
    for (int j = 0; j < 8; j++) {
        TOPK_VEC a0 = TOPK_LOAD(blk + j * TK_W), b0 = TOPK_LOAD(blk + (j + 16) * TK_W); TOPK_MM(a0, b0);
        TOPK_VEC a1 = TOPK_LOAD(blk + (j + 8) * TK_W), b1 = TOPK_LOAD(blk + (j + 24) * TK_W); TOPK_MM(a1, b1);
        TOPK_MM(a1, b0);
        TOPK_STORE(blk + j * TK_W, a0); TOPK_STORE(blk + (j + 8) * TK_W, a1);
        TOPK_STORE(blk + (j + 16) * TK_W, b0); TOPK_STORE(blk + (j + 24) * TK_W, b1);
    }
}

TTSORT_NOINLINE static void TK_FN(tk_m32_inplace)(TOPK_TY *blk) {
    TK_FN(tk_m32_pass1)(blk);
    TOPK_VEC p1 = TOPK_LOAD(blk + 1 * TK_W), p2 = TOPK_LOAD(blk + 2 * TK_W), p3 = TOPK_LOAD(blk + 3 * TK_W);
    for (int base = 4; base <= 20; base += 8) {
        TOPK_VEC a0 = TOPK_LOAD(blk + (base + 0) * TK_W), a1 = TOPK_LOAD(blk + (base + 1) * TK_W);
        TOPK_VEC a2 = TOPK_LOAD(blk + (base + 2) * TK_W), a3 = TOPK_LOAD(blk + (base + 3) * TK_W);
        TOPK_VEC b0 = TOPK_LOAD(blk + (base + 4) * TK_W), b1 = TOPK_LOAD(blk + (base + 5) * TK_W);
        TOPK_VEC b2 = TOPK_LOAD(blk + (base + 6) * TK_W), b3 = TOPK_LOAD(blk + (base + 7) * TK_W);
        TOPK_MM(a0, b0); TOPK_MM(a1, b1); TOPK_MM(a2, b2); TOPK_MM(a3, b3);
        TOPK_MM(p2, a0); TOPK_MM(p3, a1); TOPK_MM(a2, b0); TOPK_MM(a3, b1);
        TOPK_MM(p1, p2); TOPK_MM(p3, a0); TOPK_MM(a1, a2); TOPK_MM(a3, b0);
        TOPK_STORE(blk + (base - 3) * TK_W, p1); TOPK_STORE(blk + (base - 2) * TK_W, p2);
        TOPK_STORE(blk + (base - 1) * TK_W, p3); TOPK_STORE(blk + (base + 0) * TK_W, a0);
        TOPK_STORE(blk + (base + 1) * TK_W, a1); TOPK_STORE(blk + (base + 2) * TK_W, a2);
        TOPK_STORE(blk + (base + 3) * TK_W, a3); TOPK_STORE(blk + (base + 4) * TK_W, b0);
        p1 = b1; p2 = b2; p3 = b3;
    }
    {
        TOPK_VEC a0 = TOPK_LOAD(blk + 28 * TK_W), a1 = TOPK_LOAD(blk + 29 * TK_W);
        TOPK_VEC a2 = TOPK_LOAD(blk + 30 * TK_W), a3 = TOPK_LOAD(blk + 31 * TK_W);
        TOPK_MM(p2, a0); TOPK_MM(p3, a1); TOPK_MM(p1, p2); TOPK_MM(p3, a0); TOPK_MM(a1, a2);
        TOPK_STORE(blk + 25 * TK_W, p1); TOPK_STORE(blk + 26 * TK_W, p2); TOPK_STORE(blk + 27 * TK_W, p3);
        TOPK_STORE(blk + 28 * TK_W, a0); TOPK_STORE(blk + 29 * TK_W, a1); TOPK_STORE(blk + 30 * TK_W, a2);
        TOPK_STORE(blk + 31 * TK_W, a3);
    }
}

#ifdef TOPK_REGS_32
TTSORT_NOINLINE static void TK_FN(tk_v32_inplace)(TOPK_TY *acc) {
    TOPK_VEC a0 = TOPK_LOAD(acc + 0 * TK_W),   b0 = TOPK_LOAD(acc + 16 * TK_W); TOPK_MM(a0, b0);
    TOPK_VEC a1 = TOPK_LOAD(acc + 1 * TK_W),   b1 = TOPK_LOAD(acc + 17 * TK_W); TOPK_MM(a1, b1);
    TOPK_VEC a2 = TOPK_LOAD(acc + 2 * TK_W),   b2 = TOPK_LOAD(acc + 18 * TK_W); TOPK_MM(a2, b2);
    TOPK_VEC a3 = TOPK_LOAD(acc + 3 * TK_W),   b3 = TOPK_LOAD(acc + 19 * TK_W); TOPK_MM(a3, b3);
    TOPK_VEC a4 = TOPK_LOAD(acc + 4 * TK_W),   b4 = TOPK_LOAD(acc + 20 * TK_W); TOPK_MM(a4, b4);
    TOPK_VEC a5 = TOPK_LOAD(acc + 5 * TK_W),   b5 = TOPK_LOAD(acc + 21 * TK_W); TOPK_MM(a5, b5);
    TOPK_VEC a6 = TOPK_LOAD(acc + 6 * TK_W),   b6 = TOPK_LOAD(acc + 22 * TK_W); TOPK_MM(a6, b6);
    TOPK_VEC a7 = TOPK_LOAD(acc + 7 * TK_W),   b7 = TOPK_LOAD(acc + 23 * TK_W); TOPK_MM(a7, b7);
    TOPK_STORE(acc + 16 * TK_W, b0); TOPK_STORE(acc + 17 * TK_W, b1);
    TOPK_STORE(acc + 18 * TK_W, b2); TOPK_STORE(acc + 19 * TK_W, b3);
    TOPK_STORE(acc + 20 * TK_W, b4); TOPK_STORE(acc + 21 * TK_W, b5);
    TOPK_STORE(acc + 22 * TK_W, b6); TOPK_STORE(acc + 23 * TK_W, b7);
    TOPK_VEC a8  = TOPK_LOAD(acc + 8 * TK_W),  b8  = TOPK_LOAD(acc + 24 * TK_W); TOPK_MM(a8, b8);
    TOPK_VEC a9  = TOPK_LOAD(acc + 9 * TK_W),  b9  = TOPK_LOAD(acc + 25 * TK_W); TOPK_MM(a9, b9);
    TOPK_VEC a10 = TOPK_LOAD(acc + 10 * TK_W), b10 = TOPK_LOAD(acc + 26 * TK_W); TOPK_MM(a10, b10);
    TOPK_VEC a11 = TOPK_LOAD(acc + 11 * TK_W), b11 = TOPK_LOAD(acc + 27 * TK_W); TOPK_MM(a11, b11);
    TOPK_VEC a12 = TOPK_LOAD(acc + 12 * TK_W), b12 = TOPK_LOAD(acc + 28 * TK_W); TOPK_MM(a12, b12);
    TOPK_VEC a13 = TOPK_LOAD(acc + 13 * TK_W), b13 = TOPK_LOAD(acc + 29 * TK_W); TOPK_MM(a13, b13);
    TOPK_VEC a14 = TOPK_LOAD(acc + 14 * TK_W), b14 = TOPK_LOAD(acc + 30 * TK_W); TOPK_MM(a14, b14);
    TOPK_VEC a15 = TOPK_LOAD(acc + 15 * TK_W), b15 = TOPK_LOAD(acc + 31 * TK_W); TOPK_MM(a15, b15);
    TOPK_MM(a0, a8);  TOPK_MM(a1, a9);  TOPK_MM(a2, a10); TOPK_MM(a3, a11);
    TOPK_MM(a4, a12); TOPK_MM(a5, a13); TOPK_MM(a6, a14); TOPK_MM(a7, a15);
    TK_FN(tk_v8)(&a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7);
    TK_FN(tk_v8)(&a8, &a9, &a10, &a11, &a12, &a13, &a14, &a15);
    TOPK_STORE(acc + 0 * TK_W, a0);   TOPK_STORE(acc + 1 * TK_W, a1);
    TOPK_STORE(acc + 2 * TK_W, a2);   TOPK_STORE(acc + 3 * TK_W, a3);
    TOPK_STORE(acc + 4 * TK_W, a4);   TOPK_STORE(acc + 5 * TK_W, a5);
    TOPK_STORE(acc + 6 * TK_W, a6);   TOPK_STORE(acc + 7 * TK_W, a7);
    TOPK_STORE(acc + 8 * TK_W, a8);   TOPK_STORE(acc + 9 * TK_W, a9);
    TOPK_STORE(acc + 10 * TK_W, a10); TOPK_STORE(acc + 11 * TK_W, a11);
    TOPK_STORE(acc + 12 * TK_W, a12); TOPK_STORE(acc + 13 * TK_W, a13);
    TOPK_STORE(acc + 14 * TK_W, a14); TOPK_STORE(acc + 15 * TK_W, a15);
    b0 = TOPK_LOAD(acc + 16 * TK_W); b1 = TOPK_LOAD(acc + 17 * TK_W);
    b2 = TOPK_LOAD(acc + 18 * TK_W); b3 = TOPK_LOAD(acc + 19 * TK_W);
    b4 = TOPK_LOAD(acc + 20 * TK_W); b5 = TOPK_LOAD(acc + 21 * TK_W);
    b6 = TOPK_LOAD(acc + 22 * TK_W); b7 = TOPK_LOAD(acc + 23 * TK_W);
    TOPK_MM(b0, b8);  TOPK_MM(b1, b9);  TOPK_MM(b2, b10); TOPK_MM(b3, b11);
    TOPK_MM(b4, b12); TOPK_MM(b5, b13); TOPK_MM(b6, b14); TOPK_MM(b7, b15);
    TK_FN(tk_v8)(&b0, &b1, &b2, &b3, &b4, &b5, &b6, &b7);
    TK_FN(tk_v8)(&b8, &b9, &b10, &b11, &b12, &b13, &b14, &b15);
    TOPK_STORE(acc + 16 * TK_W, b0);  TOPK_STORE(acc + 17 * TK_W, b1);
    TOPK_STORE(acc + 18 * TK_W, b2);  TOPK_STORE(acc + 19 * TK_W, b3);
    TOPK_STORE(acc + 20 * TK_W, b4);  TOPK_STORE(acc + 21 * TK_W, b5);
    TOPK_STORE(acc + 22 * TK_W, b6);  TOPK_STORE(acc + 23 * TK_W, b7);
    TOPK_STORE(acc + 24 * TK_W, b8);  TOPK_STORE(acc + 25 * TK_W, b9);
    TOPK_STORE(acc + 26 * TK_W, b10); TOPK_STORE(acc + 27 * TK_W, b11);
    TOPK_STORE(acc + 28 * TK_W, b12); TOPK_STORE(acc + 29 * TK_W, b13);
    TOPK_STORE(acc + 30 * TK_W, b14); TOPK_STORE(acc + 31 * TK_W, b15);
}
#endif

TTSORT_NOINLINE static void TK_FN(tk_m32_min_acc_v32)(TOPK_TY *blk, TOPK_TY *acc) {
    TK_FN(tk_m32_pass1)(blk);
    TK_MIN_ACC(acc, 31, TOPK_LOAD(blk + 0 * TK_W));
    TOPK_VEC p1 = TOPK_LOAD(blk + 1 * TK_W), p2 = TOPK_LOAD(blk + 2 * TK_W), p3 = TOPK_LOAD(blk + 3 * TK_W);
    for (int base = 4; base <= 20; base += 8) {
        TOPK_VEC a0 = TOPK_LOAD(blk + (base + 0) * TK_W), a1 = TOPK_LOAD(blk + (base + 1) * TK_W);
        TOPK_VEC a2 = TOPK_LOAD(blk + (base + 2) * TK_W), a3 = TOPK_LOAD(blk + (base + 3) * TK_W);
        TOPK_VEC b0 = TOPK_LOAD(blk + (base + 4) * TK_W), b1 = TOPK_LOAD(blk + (base + 5) * TK_W);
        TOPK_VEC b2 = TOPK_LOAD(blk + (base + 6) * TK_W), b3 = TOPK_LOAD(blk + (base + 7) * TK_W);
        TOPK_MM(a0, b0); TOPK_MM(a1, b1); TOPK_MM(a2, b2); TOPK_MM(a3, b3);
        TOPK_MM(p2, a0); TOPK_MM(p3, a1); TOPK_MM(a2, b0); TOPK_MM(a3, b1);
        TOPK_MM(p1, p2); TOPK_MM(p3, a0); TOPK_MM(a1, a2); TOPK_MM(a3, b0);
        TK_MIN_ACC(acc, 31 - (base - 3), p1); TK_MIN_ACC(acc, 31 - (base - 2), p2);
        TK_MIN_ACC(acc, 31 - (base - 1), p3); TK_MIN_ACC(acc, 31 - (base + 0), a0);
        TK_MIN_ACC(acc, 31 - (base + 1), a1); TK_MIN_ACC(acc, 31 - (base + 2), a2);
        TK_MIN_ACC(acc, 31 - (base + 3), a3); TK_MIN_ACC(acc, 31 - (base + 4), b0);
        p1 = b1; p2 = b2; p3 = b3;
    }
    {
        TOPK_VEC a0 = TOPK_LOAD(blk + 28 * TK_W), a1 = TOPK_LOAD(blk + 29 * TK_W);
        TOPK_VEC a2 = TOPK_LOAD(blk + 30 * TK_W), a3 = TOPK_LOAD(blk + 31 * TK_W);
        TOPK_MM(p2, a0); TOPK_MM(p3, a1); TOPK_MM(p1, p2); TOPK_MM(p3, a0); TOPK_MM(a1, a2);
        TK_MIN_ACC(acc, 6, p1); TK_MIN_ACC(acc, 5, p2); TK_MIN_ACC(acc, 4, p3);
        TK_MIN_ACC(acc, 3, a0); TK_MIN_ACC(acc, 2, a1); TK_MIN_ACC(acc, 1, a2);
        TK_MIN_ACC(acc, 0, a3);
    }
#ifdef TOPK_REGS_32
    TK_FN(tk_v32_inplace)(acc);
#else
    for (int j = 0; j < 8; j++) {
        TOPK_VEC a0 = TOPK_LOAD(acc + j * TK_W), a1 = TOPK_LOAD(acc + (j + 8) * TK_W);
        TOPK_VEC a2 = TOPK_LOAD(acc + (j + 16) * TK_W), a3 = TOPK_LOAD(acc + (j + 24) * TK_W);
        TOPK_MM(a0, a2); TOPK_MM(a1, a3); TOPK_MM(a0, a1); TOPK_MM(a2, a3);
        TOPK_STORE(acc + j * TK_W, a0); TOPK_STORE(acc + (j + 8) * TK_W, a1);
        TOPK_STORE(acc + (j + 16) * TK_W, a2); TOPK_STORE(acc + (j + 24) * TK_W, a3);
    }
    for (int b = 0; b < 32; b += 8) TK_FN(tk_v8_mem)(acc + b * TK_W);
#endif
}

TTSORT_NOINLINE static void TK_FN(tk_k32_tail)(const TOPK_TY *x, long long i, long long n,
                                               TOPK_TY *blk, TOPK_TY *acc,
                                               TOPK_UTY xormask, int is_float) {
    TTSORT_ALIGN64 TOPK_TY tail[32 * TK_MAX_W];
    TK_FN(tk_pad_tail)(tail, x, i, n, 32 * TK_W, xormask, is_float);
    TK_FN(tk_vs16_copy)(tail, blk, TOPK_MASK_ZERO);
    TK_FN(tk_vs16_copy)(tail + 16 * TK_W, blk + 16 * TK_W, TOPK_MASK_ZERO);
    TK_FN(tk_m32_min_acc_v32)(blk, acc);
    ttsort_secure_zero(tail, sizeof tail);
    TTSORT_WIPE_OS();
}

#ifdef TOPK_REGS_32
/* With 32 registers the folds spill little, just below the caller's frame. The final sort spills
 * below a wiped 2 KiB buffer of its own. */
TTSORT_NOINLINE static void TK_FN(tk_k32_wipe)(void) {
    unsigned char below[2688];
    ttsort_secure_zero(below, 640);
    ttsort_secure_zero(below + 2176, 512);
}
#endif

#if defined(__AVX2__) && !defined(TOPK_REGS_32) && !defined(__OPTIMIZE_SIZE__)
/* What a sort of up to 256 elements spills with 16 registers, when it keeps no buffer. */
#define TK_NEAR_WIPE
TTSORT_NOINLINE static void TK_FN(tk_near_wipe)(void) {
    unsigned char below[sizeof(TOPK_TY) == 4 ? 640 : 768];
    ttsort_secure_zero(below, sizeof below);
}
#endif

TTSORT_NOINLINE static void TK_FN(tk_k32)(const TOPK_TY *x, long long n, long long k,
                                          TOPK_TY *out, TOPK_UTY xormask, int is_float) {
    if (n <= 32 * TK_W) { TK_FN(tk_small_fallback)(x, n, k, out, xormask, is_float); return; }
    TTSORT_ALIGN64 TOPK_TY acc[32 * TK_MAX_W];
    TTSORT_ALIGN64 TOPK_TY blk[32 * TK_MAX_W];
    long long i = 32 * TK_W;
#ifdef TOPK_PUB_F_SMALL
    if (is_float) {
        TK_FN(tk_vs16_copy_f)(x, acc, xormask);
        TK_FN(tk_vs16_copy_f)(x + 16 * TK_W, acc + 16 * TK_W, xormask);
        TK_FN(tk_m32_inplace)(acc);
        for (; i + 32 * TK_W <= n; i += 32 * TK_W) {
            TK_FN(tk_vs16_copy_f)(x + i, blk, xormask);
            TK_FN(tk_vs16_copy_f)(x + i + 16 * TK_W, blk + 16 * TK_W, xormask);
            TK_FN(tk_m32_min_acc_v32)(blk, acc);
        }
    } else
#endif
    {
        TK_FN(tk_vs16_copy)(x, acc, xormask);
        TK_FN(tk_vs16_copy)(x + 16 * TK_W, acc + 16 * TK_W, xormask);
        TK_FN(tk_m32_inplace)(acc);
        for (; i + 32 * TK_W <= n; i += 32 * TK_W) {
            TK_FN(tk_vs16_copy)(x + i, blk, xormask);
            TK_FN(tk_vs16_copy)(x + i + 16 * TK_W, blk + 16 * TK_W, xormask);
            TK_FN(tk_m32_min_acc_v32)(blk, acc);
        }
    }
    if (i < n) {
        TK_FN(tk_k32_tail)(x, i, n, blk, acc, xormask, is_float);
    }
    ttsort_secure_zero(blk, sizeof blk);
    TK_FN(tk_finish_out)(acc, 32 * TK_W, k, out, xormask, is_float);
#ifdef TOPK_REGS_32
    TK_FN(tk_k32_wipe)();
#else
#ifdef TK_NEAR_WIPE
    if (!(n & (32 * TK_W - 1))) { TK_FN(tk_near_wipe)(); return; }
#endif
    ttsort_wipe_spills_2048(); /* a partial last block has a buffer and spills below it */
#endif
}
#endif /* TTSORT_MAX_STACK_BYTES >= 8192 */

#if defined(TOPK_REGS_32) && TTSORT_MAX_STACK_BYTES >= 16384
/* k = 33..64: 64-vector vertical streaming top-k on 32-register targets. */
TTSORT_NOINLINE static void TK_FN(tk_sort64_blk)(const TOPK_TY *src, TOPK_TY *dst,
                                                 TOPK_UTY xormask, int is_float) {
    (void)is_float;
#ifdef TOPK_PUB_F_SMALL
    if (is_float) {
        TK_FN(tk_vs16_copy_f)(src + 0 * TK_W,  dst + 0 * TK_W,  xormask);
        TK_FN(tk_vs16_copy_f)(src + 16 * TK_W, dst + 16 * TK_W, xormask);
        TK_FN(tk_m32_inplace)(dst);
        TK_FN(tk_vs16_copy_f)(src + 32 * TK_W, dst + 32 * TK_W, xormask);
        TK_FN(tk_vs16_copy_f)(src + 48 * TK_W, dst + 48 * TK_W, xormask);
        TK_FN(tk_m32_inplace)(dst + 32 * TK_W);
    } else
#endif
    {
        TK_FN(tk_vs16_copy)(src + 0 * TK_W,  dst + 0 * TK_W,  xormask);
        TK_FN(tk_vs16_copy)(src + 16 * TK_W, dst + 16 * TK_W, xormask);
        TK_FN(tk_m32_inplace)(dst);
        TK_FN(tk_vs16_copy)(src + 32 * TK_W, dst + 32 * TK_W, xormask);
        TK_FN(tk_vs16_copy)(src + 48 * TK_W, dst + 48 * TK_W, xormask);
        TK_FN(tk_m32_inplace)(dst + 32 * TK_W);
    }
    for (int j = 0; j < 32; j++) {
        TOPK_VEC a = TOPK_LOAD(dst + j * TK_W), b = TOPK_LOAD(dst + (63 - j) * TK_W);
        TOPK_MM(a, b);
        TOPK_STORE(dst + j * TK_W, a); TOPK_STORE(dst + (63 - j) * TK_W, b);
    }
    TK_FN(tk_v32_inplace)(dst);
    TK_FN(tk_v32_inplace)(dst + 32 * TK_W);
}

TTSORT_NOINLINE static void TK_FN(tk_fold64)(const TOPK_TY *blk, TOPK_TY *acc) {
    for (int j = 0; j < 32; j++) {
        TOPK_VEC a = TOPK_LOAD(acc + j * TK_W), b = TOPK_LOAD(acc + (j + 32) * TK_W);
        TOPK_VMIN(a, TOPK_LOAD(blk + (63 - j) * TK_W));
        TOPK_VMIN(b, TOPK_LOAD(blk + (31 - j) * TK_W));
        TOPK_MM(a, b);
        TOPK_STORE(acc + j * TK_W, a); TOPK_STORE(acc + (j + 32) * TK_W, b);
    }
    TK_FN(tk_v32_inplace)(acc);
    TK_FN(tk_v32_inplace)(acc + 32 * TK_W);
}

TTSORT_NOINLINE static void TK_FN(tk_k64_tail)(const TOPK_TY *x, long long i, long long n,
                                               TOPK_TY *blk, TOPK_TY *acc,
                                               TOPK_UTY xormask, int is_float) {
    TTSORT_ALIGN64 TOPK_TY tail[64 * TK_MAX_W];
    TK_FN(tk_pad_tail)(tail, x, i, n, 64 * TK_W, xormask, is_float);
    TK_FN(tk_sort64_blk)(tail, blk, TOPK_MASK_ZERO, 0);
    TK_FN(tk_fold64)(blk, acc);
    ttsort_secure_zero(tail, sizeof tail);
    ttsort_wipe_spills_1024(); /* below tail, where the caller's wipe does not reach */
}

TTSORT_NOINLINE static void TK_FN(tk_k64)(const TOPK_TY *x, long long n, long long k,
                                          TOPK_TY *out, TOPK_UTY xormask, int is_float) {
    TTSORT_ALIGN64 TOPK_TY acc[64 * TK_MAX_W];
    TTSORT_ALIGN64 TOPK_TY blk[64 * TK_MAX_W];
    long long i = 64 * TK_W;
    TK_FN(tk_sort64_blk)(x, acc, xormask, is_float);
    for (; i + 64 * TK_W <= n; i += 64 * TK_W) {
        TK_FN(tk_sort64_blk)(x + i, blk, xormask, is_float);
        TK_FN(tk_fold64)(blk, acc);
    }
    if (i < n) TK_FN(tk_k64_tail)(x, i, n, blk, acc, xormask, is_float);
    ttsort_secure_zero(blk, sizeof blk);
    TK_FN(tk_finish_out)(acc, 64 * TK_W, k, out, xormask, is_float);
}
#endif

TTSORT_NOINLINE static void TK_FN(tk_inplace)(const TOPK_TY *x, long long n, long long k,
                                              TOPK_TY *out, TOPK_UTY xormask, int is_float) {
    (void)is_float;
    TK_NO_AUTOVEC
    for (long long j = 0; j < k; j++) { out[j] = TOPK_MAX; TK_BARRIER(); }
    for (long long i = 0; i < n; i++) {
#ifdef TOPK_PUB_F_SMALL
        TOPK_TY cur = is_float
            ? (TOPK_TY)(TOPK_SCALAR_FLIP((TOPK_UTY)x[i]) ^ xormask)
            : (TOPK_TY)((TOPK_UTY)x[i] ^ xormask);
#else
        TOPK_TY cur = (TOPK_TY)((TOPK_UTY)x[i] ^ xormask);
#endif
        TK_NO_AUTOVEC
        for (long long j = 0; j < k; j++) TOPK_SCALAR_MM(&out[j], &cur);
    }
    TK_NO_AUTOVEC
    for (long long j = 0; j < k; j++) {
#ifdef TOPK_PUB_F_SMALL
        out[j] = is_float
            ? (TOPK_TY)TOPK_SCALAR_FLIP((TOPK_UTY)out[j] ^ xormask)
            : (TOPK_TY)((TOPK_UTY)out[j] ^ xormask);
#else
        out[j] = (TOPK_TY)((TOPK_UTY)out[j] ^ xormask);
#endif
        TK_BARRIER();
    }
}

/* Wipe what the last sort of n elements spilled below the caller's frame. From 65 to 256 elements
 * the sort may keep a buffer in its own frame, so its spills sit further down. On AVX2 it does so
 * only for lengths padded to 192 or 256. */
TK_AINLINE void TK_FN(tk_sort_wipe)(long long n) {
#ifdef TK_NEAR_WIPE
    if (n > 64 && (n <= 176 || n == 192 || n == 256)) { TK_FN(tk_near_wipe)(); return; }
#endif
    if (n > 256)     ttsort_wipe_spills_1024();
    else if (n > 64) ttsort_wipe_spills_2048();
}

/* General fallback for k > 32 (shared by int and float). */
TTSORT_NOINLINE static void TK_FN(tk_general)(const TOPK_TY *x, long long n, long long k,
                                              TOPK_TY *out, TOPK_UTY xormask, int is_float) {
    TOPK_TY stack_buf[2 * TOPK_STACK_MAX_B];
    uint64_t Bu = 64ULL;
    int ov = 0;
    while (Bu < (uint64_t)k) {
        if (Bu > (UINT64_MAX >> 3)) { ov = 1; break; }
        Bu <<= 1;
    }
    long long B = ov ? 0 : (long long)Bu;
    if (!ov && n <= 2 * B) {
        TOPK_TY *tmp = (n <= 2 * TOPK_STACK_MAX_B)
            ? stack_buf
            : (TOPK_TY *)ttsort_alloc(n, sizeof *tmp);
        if (!tmp) { TK_FN(tk_inplace)(x, n, k, out, xormask, is_float); return; }
        TK_FN(tk_in_copy)(tmp, x, n, xormask, is_float);
        TOPK_SORT_FULL(tmp, n);
        TK_FN(tk_out_copy)(out, tmp, k, xormask, is_float);
        if (tmp != stack_buf) ttsort_free_zero(tmp, (size_t)n * sizeof *tmp);
        else ttsort_secure_zero(stack_buf, (size_t)n * sizeof *tmp);
        TK_FN(tk_sort_wipe)(n);
        return;
    }
    TOPK_TY *acc = (!ov && B <= TOPK_STACK_MAX_B)
        ? stack_buf
        : (ov ? NULL : (TOPK_TY *)ttsort_alloc(2 * B, sizeof *acc));
    if (!acc) { TK_FN(tk_inplace)(x, n, k, out, xormask, is_float); return; }
    TOPK_TY *blk = acc + B;
    TK_FN(tk_in_copy)(acc, x, B, xormask, is_float);
    TOPK_SORT_POW2_ASC(acc, B);
    long long pos = B;
    for (; pos + B <= n; pos += B) {
        TK_FN(tk_in_copy)(blk, x + pos, B, xormask, is_float);
        TOPK_SORT_POW2_DESC(blk, B);
        TOPK_MERGE_MIN(acc, blk, B);
        TOPK_MERGE_POW2_ASC(acc, B);
    }
    if (pos < n) {
        long long rem = n - pos;
        TK_FN(tk_in_copy)(blk, x + pos, rem, xormask, is_float);
        TK_NO_AUTOVEC
        for (long long i = rem; i < B; i++) blk[i] = TOPK_MAX;
        TOPK_SORT_POW2_DESC(blk, B);
        TOPK_MERGE_MIN(acc, blk, B);
        TOPK_MERGE_POW2_ASC(acc, B);
    }
    TK_FN(tk_out_copy)(out, acc, k, xormask, is_float);
    if (acc != stack_buf) ttsort_free_zero(acc, (size_t)(2 * B) * sizeof *acc);
    else ttsort_secure_zero(stack_buf, (size_t)(2 * B) * sizeof *acc);
    TK_FN(tk_sort_wipe)(n);
}

/* k > 32 with x86 vectors: every column of a rows * TK_W accumulator keeps its own k smallest
 * elements. The accumulator holds up to TK_COL_ROWS rows and an incoming block up to
 * TK_COL_BLK_ROWS, which together stay within three quarters of the stack bound. */
#if defined(__AVX2__) && TTSORT_MAX_STACK_BYTES >= 32768
#define TK_COL_BLK_ROWS (8192 / (TOPK_LANES * (int)sizeof(TOPK_TY)))
#define TK_COL_ROWS (2 * TK_COL_BLK_ROWS)
#elif defined(__AVX2__) && !defined(TOPK_REGS_32) && TTSORT_MAX_STACK_BYTES >= 16384
#define TK_COL_ROWS 128
#define TK_COL_BLK_ROWS 128
#elif defined(__AVX2__) && !defined(TOPK_REGS_32) && TTSORT_MAX_STACK_BYTES >= 8192
#define TK_COL_ROWS 64
#define TK_COL_BLK_ROWS 64
#endif
#ifdef TK_COL_ROWS
/* Fold a block with sorted columns into acc, whose columns are sorted, and sort acc again.
 * The block has rows rows, or half as many when half is set. */
TTSORT_NOINLINE static void TK_FN(tk_cols_fold)(TOPK_TY *acc, const TOPK_TY *blk, long long rows, int half) {
    long long q = (rows >> 2) * TK_W;
    const TOPK_TY *r = blk + (rows - 1) * TK_W;
    for (long long i = 0; i < q; i += TK_W) {
        TOPK_VEC a = TOPK_LOAD(acc + i), b = TOPK_LOAD(acc + q + i);
        TOPK_VEC c = TOPK_LOAD(acc + 2 * q + i), d = TOPK_LOAD(acc + 3 * q + i);
        if (!half) { TOPK_VMIN(a, TOPK_LOAD(r - i)); TOPK_VMIN(b, TOPK_LOAD(r - q - i)); }
        TOPK_VMIN(c, TOPK_LOAD(r - 2 * q - i)); TOPK_VMIN(d, TOPK_LOAD(r - 3 * q - i));
        TOPK_MM(a, c); TOPK_MM(b, d); TOPK_MM(a, b); TOPK_MM(c, d);
        TOPK_STORE(acc + i, a); TOPK_STORE(acc + q + i, b);
        TOPK_STORE(acc + 2 * q + i, c); TOPK_STORE(acc + 3 * q + i, d);
    }
    long long s = rows >> 2;
#ifndef TOPK_REGS_32
    while (s >= 32) {
        q = (s >> 2) * TK_W;
        for (long long t = 0; t < rows; t += s) {
            TOPK_TY *p = acc + t * TK_W;
            for (long long i = 0; i < q; i += TK_W) {
                TOPK_VEC a = TOPK_LOAD(p + i), b = TOPK_LOAD(p + q + i);
                TOPK_VEC c = TOPK_LOAD(p + 2 * q + i), d = TOPK_LOAD(p + 3 * q + i);
                TOPK_MM(a, c); TOPK_MM(b, d); TOPK_MM(a, b); TOPK_MM(c, d);
                TOPK_STORE(p + i, a); TOPK_STORE(p + q + i, b);
                TOPK_STORE(p + 2 * q + i, c); TOPK_STORE(p + 3 * q + i, d);
            }
        }
        s >>= 2;
    }
    if (s == 8) { for (long long t = 0; t < rows; t += 8) TK_FN(tk_v8_mem)(acc + t * TK_W); return; }
    for (long long t = 0; t < rows; t += 16) TK_FN(tk_v16_inplace)(acc + t * TK_W);
#else
    if (s == 64) {
        for (long long t = 0; t < rows; t += 64) {
            TOPK_TY *p = acc + t * TK_W;
            for (long long i = 0; i < 32 * TK_W; i += TK_W) {
                TOPK_VEC a = TOPK_LOAD(p + i), b = TOPK_LOAD(p + 32 * TK_W + i);
                TOPK_MM(a, b);
                TOPK_STORE(p + i, a); TOPK_STORE(p + 32 * TK_W + i, b);
            }
        }
    }
    for (long long t = 0; t < rows; t += 32) TK_FN(tk_v32_inplace)(acc + t * TK_W);
#endif
}

/* The final sort keeps a wiped 4 KiB buffer in its frame and spills registers below it. */
TTSORT_NOINLINE static void TK_FN(tk_cols_wipe)(void) {
    unsigned char below[4096 + 1536];
    unsigned char *p = below;
    TK_HIDE_I(p);
    ttsort_secure_zero(p, 1536);
}

TTSORT_UNUSED TTSORT_NOINLINE static void TK_FN(tk_cols)(const TOPK_TY *x, long long n, long long k, TOPK_TY *out,
                                           TOPK_UTY xormask, int is_float, long long rows) {
    TTSORT_ALIGN64 TOPK_TY buf[(TK_COL_ROWS + TK_COL_BLK_ROWS) * TOPK_LANES];
    const long long blk_rows = rows < TK_COL_BLK_ROWS ? rows : TK_COL_BLK_ROWS;
    const long long B = rows * TK_W, C = blk_rows * TK_W;
    TOPK_TY *blk = buf + B;
    TK_FN(tk_in_copy)(buf, x, B, xormask, is_float);
    TK_FN(vpm_vsort)(buf, rows);
    for (long long pos = B; pos < n; pos += C) {
        const long long len = n - pos < C ? n - pos : C;
        TK_FN(tk_in_copy)(blk, x + pos, len, xormask, is_float);
        TK_NO_AUTOVEC
        for (long long i = len; i < C; i++) blk[i] = TOPK_MAX;
        TK_FN(vpm_vsort)(blk, blk_rows);
        TK_FN(tk_cols_fold)(buf, blk, rows, blk_rows < rows);
    }
    TOPK_SORT_FULL(buf, B);
    TK_FN(tk_out_copy)(out, buf, k, xormask, is_float);
    ttsort_secure_zero(buf, (size_t)(B + C) * sizeof *buf);
    ttsort_wipe_spills_2048();
    TK_FN(tk_cols_wipe)();
}
#endif

/* Block steps for the packed key-value top-k in ttsort_kv.inc, named after the public symbol.
 * acc and blk hold rows * TK_W elements in ascending signed order. */
#define TK_STEP_FN(name) TK_CAT(TOPK_PUB_SMALL, name)

/* Sort every column of a block of 16 to 256 rows, a power of two, and fold one block into acc so that each
 * column of acc keeps its smallest elements in order. blk is clobbered. */
#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_UNUSED static void TK_STEP_FN(rows_init)(TOPK_TY *acc, int rows) {
#if defined(TOPK_REGS_32) && TTSORT_MAX_STACK_BYTES >= 16384
    if (rows == 64) { TK_FN(tk_sort64_blk)(acc, acc, TOPK_MASK_ZERO, 0); return; }
#endif
#ifdef TK_COL_ROWS
    if (rows >= 64) { TK_FN(vpm_vsort)(acc, rows); return; }
#endif
    TK_FN(tk_vs16_copy)(acc, acc, TOPK_MASK_ZERO);
#if TTSORT_MAX_STACK_BYTES >= 8192
    if (rows == 32) {
        TK_FN(tk_vs16_copy)(acc + 16 * TK_W, acc + 16 * TK_W, TOPK_MASK_ZERO);
        TK_FN(tk_m32_inplace)(acc);
    }
#endif
    (void)rows;
}
TTSORT_UNUSED static void TK_STEP_FN(rows_fold)(TOPK_TY *acc, TOPK_TY *blk, int rows) {
#if defined(TOPK_REGS_32) && TTSORT_MAX_STACK_BYTES >= 16384
    if (rows == 64) {
        TK_FN(tk_sort64_blk)(blk, blk, TOPK_MASK_ZERO, 0);
        TK_FN(tk_fold64)(blk, acc);
        return;
    }
#endif
#ifdef TK_COL_ROWS
    if (rows >= 64) {
        TK_FN(vpm_vsort)(blk, rows);
        TK_FN(tk_cols_fold)(acc, blk, rows, 0);
        return;
    }
#endif
#if TTSORT_MAX_STACK_BYTES >= 8192
    if (rows == 32) {
        TK_FN(tk_vs16_copy)(blk, blk, TOPK_MASK_ZERO);
        TK_FN(tk_vs16_copy)(blk + 16 * TK_W, blk + 16 * TK_W, TOPK_MASK_ZERO);
        TK_FN(tk_m32_min_acc_v32)(blk, acc);
        return;
    }
#endif
    (void)rows;
#ifdef TOPK_REGS_32
    TK_FN(tk_vs16_fold_v16)(blk, acc, TOPK_MASK_ZERO);
#else
    TTSORT_ALIGN64 TOPK_TY ev[4 * TK_MAX_W];
    TK_FN(tk_vs16_min_acc)(blk, acc, ev, TOPK_MASK_ZERO);
    TK_FN(tk_v16_inplace)(acc);
    ttsort_secure_zero(ev, sizeof ev);
#endif
}
#endif

#ifndef TOPK_REGS_32
/* Fold 16 rows of blk into 8 sorted rows of acc. ev is 4 rows of scratch the caller wipes. */
TTSORT_UNUSED static void TK_STEP_FN(rows8_fold16)(TOPK_TY *acc, const TOPK_TY *blk, TOPK_TY *ev) {
    TK_FN(tk_s8_16_min_acc)(blk, acc, ev, TOPK_MASK_ZERO);
    TK_FN(tk_v8_mem)(acc);
}
#endif

/* Keep the B smallest elements of acc and blk in acc, sorted. acc is sorted on entry, and B
 * is a power of two of at least 64. blk is clobbered. */
TTSORT_UNUSED static void TK_STEP_FN(block_fold)(TOPK_TY *acc, TOPK_TY *blk, long long B) {
    TOPK_SORT_POW2_DESC(blk, B);
    TOPK_MERGE_MIN(acc, blk, B);
    TOPK_MERGE_POW2_ASC(acc, B);
}

static void TK_FN(tk_dispatch)(const TOPK_TY *x, long long n, long long k,
                               TOPK_TY *out, TOPK_UTY xormask, int is_float) {
    if (k <= 0 || n <= 0) return;
    if (k > n) k = n;
#ifdef TOPK_MAX_LANES
    if (TK_W > TK_MAX_W) { TK_FN(tk_general)(x, n, k, out, xormask, is_float); return; }
#endif
    if (k == 1)  { TK_FN(tk_k1)(x, n, out, xormask, is_float); return; }
    if (k == 2)  { TK_FN(tk_k2)(x, n, out, xormask, is_float); return; }
    if (k == 3)  { TK_FN(tk_k3)(x, n, out, xormask, is_float); return; }
    if (k == 4)  { TK_FN(tk_k4)(x, n, out, xormask, is_float); return; }
    if (k <= 8)  { TK_FN(tk_k8)(x, n, k, out, xormask, is_float); return; }
#if TTSORT_MAX_STACK_BYTES >= 2048
    if (k <= 16) { TK_FN(tk_k16)(x, n, k, out, xormask, is_float); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 8192
    if (k <= 32) { TK_FN(tk_k32)(x, n, k, out, xormask, is_float); return; }
#endif
#if defined(TOPK_REGS_32) && TTSORT_MAX_STACK_BYTES >= 16384
    if (k <= 64 && n > 64 * TK_W) { TK_FN(tk_k64)(x, n, k, out, xormask, is_float); return; }
#endif
#if defined(TK_COL_ROWS) && !(defined(TOPK_REGS_32) && defined(__OPTIMIZE_SIZE__))
    /* Not at -Os with 32 registers: the final sort of a long accumulator spills too deep to wipe. */
    for (long long rows = 64; rows <= TK_COL_ROWS; rows <<= 1) {
        if (k > rows) continue;
        /* With 32-bit elements, 128 rows of 8 lanes lose to the block sort on Intel below 8 accumulators. */
        const long long accs = (sizeof(TOPK_TY) == 4 && TK_W == 8 && rows == 128) ? 8 : 4;
        if (n >= accs * rows * TK_W) { TK_FN(tk_cols)(x, n, k, out, xormask, is_float, rows); return; }
        break;
    }
#endif
    TK_FN(tk_general)(x, n, k, out, xormask, is_float);
}

void TOPK_PUB_SMALL(const TOPK_TY *x, long long n, long long k, TOPK_TY *out) {
    TK_FN(tk_dispatch)(x, n, k, out, TOPK_MASK_ZERO, 0);
}

void TOPK_PUB_LARGE(const TOPK_TY *x, long long n, long long k, TOPK_TY *out) {
    TK_FN(tk_dispatch)(x, n, k, out, TOPK_MASK_ONES, 0);
}
#ifdef TOPK_PUB_U_SMALL
void TOPK_PUB_U_SMALL(const TOPK_UTY *x, long long n, long long k, TOPK_UTY *out) {
    TK_FN(tk_dispatch)((const TOPK_TY *)x, n, k, (TOPK_TY *)out, TOPK_MASK_SIGN, 0);
}

void TOPK_PUB_U_LARGE(const TOPK_UTY *x, long long n, long long k, TOPK_UTY *out) {
    TK_FN(tk_dispatch)((const TOPK_TY *)x, n, k, (TOPK_TY *)out, TOPK_MASK_SIGN_INV, 0);
}
#endif
#ifdef TOPK_PUB_F_SMALL
void TOPK_PUB_F_SMALL(const TOPK_FLOAT_TY *x, long long n, long long k, TOPK_FLOAT_TY *out) {
    TK_FN(tk_dispatch)((const TOPK_TY *)x, n, k, (TOPK_TY *)out, TOPK_MASK_ZERO, 1);
}

void TOPK_PUB_F_LARGE(const TOPK_FLOAT_TY *x, long long n, long long k, TOPK_FLOAT_TY *out) {
    TK_FN(tk_dispatch)((const TOPK_TY *)x, n, k, (TOPK_TY *)out, TOPK_MASK_ONES, 1);
}
#endif

#undef TK_CAT2
#undef TK_CAT
#undef TK_FN
#undef TK_AINLINE
#undef TK_BARRIER
#undef TK_HIDE_I
#undef TK_NO_AUTOVEC
#undef TK_W
#undef TK_MAX_W
#undef TK_LOADX
#undef TK_LOADC
#undef TK_LOADX_F
#undef TK_LOADC_F
#undef TK_LOADX_M
#undef TK_LOADC_M
#undef TK_MIN_ACC
#undef TK_DEF_K1_SCAN
#undef TK_S2X1P8_BODY
#undef TK_DEF_K2_CORE
#undef TK_S3P5_BODY
#undef TK_DEF_K3_CORE
#undef TK_S4P4_BODY
#undef TK_M3X4_BODY
#undef TK_DEF_K4_CORE
#undef TK_S8_16_REG_STEP
#undef TK_VS16_CORE_32
#undef TK_DEF_VS16_COPY_32
#undef TK_DEF_VS16_FOLD_32
#undef TK_DEF_S8_16_MIN_ACC
#undef TK_VS16_PEBBLE12
#undef TK_EV_DST_STORE
#undef TK_EV_DST_LOAD
#undef TK_EV_TMP_STORE
#undef TK_EV_TMP_LOAD
#undef TK_OUT_DST
#undef TK_OUT_ACC
#undef TK_DEF_K8_CORE_32
#undef TK_STEP_FN
#undef TK_COL_ROWS
#undef TK_COL_BLK_ROWS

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
#undef TK_NEAR_WIPE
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
#undef TOPK_PREFER_2X_K4
