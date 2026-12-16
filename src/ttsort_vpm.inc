/*
 * Shared VPM-Sort vertical core, column merger, and vector reversal template.
 * Define VPM_PFX, VPM_TY, VPM_VEC, VPM_LOAD, VPM_STORE, VPM_MM, VPM_REV, VPM_LANES
 * before including this file. Optionally define:
 * - VPM_CUSTOM_VS16 to supply a custom vs16
 * - VPM_REGS_32 on 32-register targets (AVX-512, NEON) for 16-register in-reg vs16
 * - VPM_ENABLE_BLOCKED_F4 to enable s-outer L1-blocked vf4_4_blk for large strides
 */
#define VPM_CAT2(a, b) a##_##b
#define VPM_CAT(a, b)  VPM_CAT2(a, b)
#define VPM_FN(name)   VPM_CAT(VPM_PFX, name)
#if defined(__GNUC__) || defined(__clang__)
#define VPM_BARRIER() __asm__ volatile("" ::: "memory")
#else
#define VPM_BARRIER() ((void)0)
#endif

#ifndef VPM_REVERSE_ONLY
#ifndef VPM_VS16_ONLY
/* Depth-4, 7-register streaming 4-way periodic merge (lags [0,1,0,1,0,1,0,1]). */
TTSORT_NOINLINE static void VPM_FN(vf4_4_reg)(VPM_TY *x, long long R, long long stride) {
    long long S = stride * VPM_LANES;
    for (long long t = 0; t < S; t += VPM_LANES) {
        VPM_TY *p = x + t;
        VPM_VEC r1 = VPM_LOAD(p + 1 * S);
        VPM_VEC r2 = VPM_LOAD(p + 2 * S), r4 = VPM_LOAD(p + 4 * S);
        VPM_VEC r5 = VPM_LOAD(p + 5 * S), r8 = VPM_LOAD(p + 8 * S);
        /* Prologue (s = 0): row 0 is untouched. */
        VPM_MM(r2, r8);
        VPM_MM(r1, r4);
        VPM_MM(r2, r4);
        VPM_MM(r1, r2);
        VPM_STORE(p + 1 * S, r1);
        VPM_STORE(p + 2 * S, r2);
        /* Carry state into s = 1: r0=[4], r4=[8], r1=[5]. */
        VPM_VEC r0 = r4; r4 = r8; r1 = r5;
        for (long long s = 1; s <= R - 3; s++) {
            VPM_TY *q = p + (4 * s) * S;
            VPM_VEC w8  = VPM_LOAD(q + 8 * S);
            VPM_VEC w5  = VPM_LOAD(q + 5 * S);
            VPM_VEC w2  = VPM_LOAD(q + 2 * S);
            VPM_VEC wm1 = VPM_LOAD(q - 1 * S);
            VPM_MM(w2, w8);  VPM_MM(wm1, w5);
            VPM_MM(r1, r4);  VPM_MM(wm1, w2);
            VPM_MM(w2, r4);  VPM_MM(wm1, r1);
            VPM_MM(r1, w2);  VPM_MM(wm1, r0);
            VPM_STORE(q - 1 * S, wm1);
            VPM_STORE(q + 0 * S, r0);
            VPM_STORE(q + 1 * S, r1);
            VPM_STORE(q + 2 * S, w2);
            r0 = r4; r4 = w8; r1 = w5;
        }
        /* Epilogue (s = R - 2). */
        {
            VPM_TY *q = p + (4 * (R - 2)) * S;
            VPM_VEC w5  = VPM_LOAD(q + 5 * S);
            VPM_VEC w2  = VPM_LOAD(q + 2 * S);
            VPM_VEC wm1 = VPM_LOAD(q - 1 * S);
            VPM_MM(wm1, w5);
            VPM_MM(r1, r4);  VPM_MM(wm1, w2);
            VPM_MM(w2, r4);  VPM_MM(wm1, r1);
            VPM_MM(r1, w2);  VPM_MM(wm1, r0);
            VPM_STORE(q - 1 * S, wm1);
            VPM_STORE(q + 0 * S, r0);
            VPM_STORE(q + 1 * S, r1);
            VPM_STORE(q + 2 * S, w2);
            r0 = r4; r1 = w5;
        }
        /* Epilogue (s = R - 1). */
        {
            VPM_TY *q = p + (4 * (R - 1)) * S;
            VPM_VEC w2  = VPM_LOAD(q + 2 * S);
            VPM_VEC wm1 = VPM_LOAD(q - 1 * S);
            VPM_MM(wm1, w2);
            VPM_MM(wm1, r1);
            VPM_MM(r1, w2);  VPM_MM(wm1, r0);
            VPM_STORE(q - 1 * S, wm1);
            VPM_STORE(q + 0 * S, r0);
            VPM_STORE(q + 1 * S, r1);
            VPM_STORE(q + 2 * S, w2);
        }
    }
}

#ifdef VPM_REGS_32
/*
 * Two-stage systolic wavefront-fused Van Voorhis [4,4] periodic merger.
 * Executes the exact comparator DAG of vf4_4_reg(x, R, 4*stride) followed by
 * vf4_4_reg(x, 4*R, stride) in one streaming pass (21 steady-state carries,
 * peak 25 live vector registers, 0 spills on 32-reg ISAs, -50% memory traffic).
 */
#define VPM_VF4_BODY(wm1, r0, r1, w2, r4, w5, w8) do { \
    VPM_MM(w2, w8);  VPM_MM(wm1, w5); \
    VPM_MM(r1, r4);  VPM_MM(wm1, w2); \
    VPM_MM(w2, r4);  VPM_MM(wm1, r1); \
    VPM_MM(r1, w2);  VPM_MM(wm1, r0); \
} while (0)
#define VPM_VF4_EPI1(wm1, r0, r1, w2, r4, w5) do { \
    VPM_MM(wm1, w5); \
    VPM_MM(r1, r4);  VPM_MM(wm1, w2); \
    VPM_MM(w2, r4);  VPM_MM(wm1, r1); \
    VPM_MM(r1, w2);  VPM_MM(wm1, r0); \
} while (0)
#define VPM_VF4_EPI2(wm1, r0, r1, w2) do { \
    VPM_MM(wm1, w2); VPM_MM(wm1, r1); \
    VPM_MM(r1, w2);  VPM_MM(wm1, r0); \
} while (0)

TTSORT_NOINLINE static void VPM_FN(vf4x4_wave_reg)(VPM_TY *x, long long R) {
    const long long S = (long long)(VPM_LANES);
    VPM_VEC d0, d1, d2, d3, d4, d5, d6, d7, d8;
    VPM_VEC p00, p01, p02, p03, p10, p11, p12, p13, p40, p41, p42, p43;
    /* Prologue s1 = 0: Pass 1 on sub-lanes u = 0..3. */
    {
        VPM_VEC r1 = VPM_LOAD(x + 4 * S),  r2 = VPM_LOAD(x + 8 * S);
        VPM_VEC r4 = VPM_LOAD(x + 16 * S), r8 = VPM_LOAD(x + 32 * S);
        VPM_MM(r2, r8); VPM_MM(r1, r4); VPM_MM(r2, r4); VPM_MM(r1, r2);
        d1 = r1; d5 = r2; p00 = r4; p40 = r8;
    }
    {
        VPM_VEC r1 = VPM_LOAD(x + 5 * S),  r2 = VPM_LOAD(x + 9 * S);
        VPM_VEC r4 = VPM_LOAD(x + 17 * S), r8 = VPM_LOAD(x + 33 * S);
        VPM_MM(r2, r8); VPM_MM(r1, r4); VPM_MM(r2, r4); VPM_MM(r1, r2);
        d2 = r1; d6 = r2; p01 = r4; p41 = r8;
    }
    {
        VPM_VEC r1 = VPM_LOAD(x + 6 * S),  r2 = VPM_LOAD(x + 10 * S);
        VPM_VEC r4 = VPM_LOAD(x + 18 * S), r8 = VPM_LOAD(x + 34 * S);
        VPM_MM(r2, r8); VPM_MM(r1, r4); VPM_MM(r2, r4); VPM_MM(r1, r2);
        d3 = r1; d7 = r2; p02 = r4; p42 = r8;
    }
    {
        VPM_VEC r1 = VPM_LOAD(x + 7 * S),  r2 = VPM_LOAD(x + 11 * S);
        VPM_VEC r4 = VPM_LOAD(x + 19 * S), r8 = VPM_LOAD(x + 35 * S);
        VPM_MM(r2, r8); VPM_MM(r1, r4); VPM_MM(r2, r4); VPM_MM(r1, r2);
        d4 = r1; d8 = r2; p03 = r4; p43 = r8;
    }
    /* Pass 2 prologue s2 = 0. */
    {
        VPM_VEC t1 = VPM_LOAD(x + 1 * S), t2 = VPM_LOAD(x + 2 * S);
        VPM_MM(t2, d5); VPM_MM(t1, d1); VPM_MM(t2, d1); VPM_MM(t1, t2);
        VPM_STORE(x + 1 * S, t1); VPM_STORE(x + 2 * S, t2);
    }
    d0  = VPM_LOAD(x + 3 * S);
    p10 = VPM_LOAD(x + 20 * S); p11 = VPM_LOAD(x + 21 * S);
    p12 = VPM_LOAD(x + 22 * S); p13 = VPM_LOAD(x + 23 * S);
    VPM_BARRIER();
    /* Steady-state wavefront: s1 = 1 .. R - 3.
     * In-place register reuse across sub-steps u = 0..3 keeps live set <= 25. */
    VPM_TY *q = x + 16 * S;
    for (long long s1 = 1; s1 <= R - 3; s1++, q += 16 * S) {
        VPM_VEC u0m = VPM_LOAD(q - 4 * S), u1m, u2m;
        {
            VPM_VEC w2 = VPM_LOAD(q + 8 * S), w5 = VPM_LOAD(q + 20 * S), w8 = VPM_LOAD(q + 32 * S);
            VPM_VF4_BODY(u0m, p00, p10, w2, p40, w5, w8);
            VPM_VF4_BODY(d0, d1, d2, d3, d5, d6, u0m);
            VPM_STORE(q - 13 * S, d0); VPM_STORE(q - 12 * S, d1);
            VPM_STORE(q - 11 * S, d2); VPM_STORE(q - 10 * S, d3);
            d0 = p00; d1 = p10; d2 = w2;
            p00 = p40; p10 = w5; p40 = w8;
        }
        VPM_BARRIER();
        u1m = VPM_LOAD(q - 3 * S);
        {
            VPM_VEC w2 = VPM_LOAD(q + 9 * S), w5 = VPM_LOAD(q + 21 * S), w8 = VPM_LOAD(q + 33 * S);
            VPM_VF4_BODY(u1m, p01, p11, w2, p41, w5, w8);
            VPM_VF4_BODY(d4, d5, d6, d7, u0m, u1m, d0);
            VPM_STORE(q - 9 * S, d4); VPM_STORE(q - 8 * S, d5);
            VPM_STORE(q - 7 * S, d6); VPM_STORE(q - 6 * S, d7);
            d3 = p01; d4 = p11; d5 = w2;
            p01 = p41; p11 = w5; p41 = w8;
        }
        VPM_BARRIER();
        u2m = VPM_LOAD(q - 2 * S);
        {
            VPM_VEC w2 = VPM_LOAD(q + 10 * S), w5 = VPM_LOAD(q + 22 * S), w8 = VPM_LOAD(q + 34 * S);
            VPM_VF4_BODY(u2m, p02, p12, w2, p42, w5, w8);
            VPM_VF4_BODY(d8, u0m, u1m, u2m, d0, d3, d1);
            VPM_STORE(q - 5 * S, d8);  VPM_STORE(q - 4 * S, u0m);
            VPM_STORE(q - 3 * S, u1m); VPM_STORE(q - 2 * S, u2m);
            d6 = p02; d7 = p12; d8 = w2;
            p02 = p42; p12 = w5; p42 = w8;
        }
        VPM_BARRIER();
        {
            VPM_VEC u3m = VPM_LOAD(q - 1 * S), w2 = VPM_LOAD(q + 11 * S);
            VPM_VEC w5 = VPM_LOAD(q + 23 * S), w8 = VPM_LOAD(q + 35 * S);
            VPM_VF4_BODY(u3m, p03, p13, w2, p43, w5, w8);
            VPM_VF4_BODY(u3m, d0, d3, d6, d1, d4, d2);
            VPM_STORE(q - 1 * S, u3m); VPM_STORE(q + 0 * S, d0);
            VPM_STORE(q + 1 * S, d3);  VPM_STORE(q + 2 * S, d6);
            /* Next d0..d8 = [f3, f4, f5, f6, f7, f8, f9, f10, f11]
             * currently in  [p03, d1, d4, d7, p13, d2, d5, d8, w2]. */
            d0 = p03; d3 = d7; d6 = d5; d5 = d2; d2 = d4; d4 = p13; d7 = d8; d8 = w2;
            p03 = p43; p13 = w5; p43 = w8;
        }
        VPM_BARRIER();
    }
    /* Epilogue s1 = R - 2 (Pass 1 drops w8). */
    {
        VPM_VEC u0m = VPM_LOAD(q - 4 * S), u1m, u2m;
        {
            VPM_VEC w2 = VPM_LOAD(q + 8 * S), w5 = VPM_LOAD(q + 20 * S);
            VPM_VF4_EPI1(u0m, p00, p10, w2, p40, w5);
            VPM_VF4_BODY(d0, d1, d2, d3, d5, d6, u0m);
            VPM_STORE(q - 13 * S, d0); VPM_STORE(q - 12 * S, d1);
            VPM_STORE(q - 11 * S, d2); VPM_STORE(q - 10 * S, d3);
            d0 = p00; d1 = p10; d2 = w2;
            p00 = p40; p10 = w5;
        }
        VPM_BARRIER();
        u1m = VPM_LOAD(q - 3 * S);
        {
            VPM_VEC w2 = VPM_LOAD(q + 9 * S), w5 = VPM_LOAD(q + 21 * S);
            VPM_VF4_EPI1(u1m, p01, p11, w2, p41, w5);
            VPM_VF4_BODY(d4, d5, d6, d7, u0m, u1m, d0);
            VPM_STORE(q - 9 * S, d4); VPM_STORE(q - 8 * S, d5);
            VPM_STORE(q - 7 * S, d6); VPM_STORE(q - 6 * S, d7);
            d3 = p01; d4 = p11; d5 = w2;
            p01 = p41; p11 = w5;
        }
        VPM_BARRIER();
        u2m = VPM_LOAD(q - 2 * S);
        {
            VPM_VEC w2 = VPM_LOAD(q + 10 * S), w5 = VPM_LOAD(q + 22 * S);
            VPM_VF4_EPI1(u2m, p02, p12, w2, p42, w5);
            VPM_VF4_BODY(d8, u0m, u1m, u2m, d0, d3, d1);
            VPM_STORE(q - 5 * S, d8);  VPM_STORE(q - 4 * S, u0m);
            VPM_STORE(q - 3 * S, u1m); VPM_STORE(q - 2 * S, u2m);
            d6 = p02; d7 = p12; d8 = w2;
            p02 = p42; p12 = w5;
        }
        VPM_BARRIER();
        {
            VPM_VEC u3m = VPM_LOAD(q - 1 * S), w2 = VPM_LOAD(q + 11 * S), w5 = VPM_LOAD(q + 23 * S);
            VPM_VF4_EPI1(u3m, p03, p13, w2, p43, w5);
            VPM_VF4_BODY(u3m, d0, d3, d6, d1, d4, d2);
            VPM_STORE(q - 1 * S, u3m); VPM_STORE(q + 0 * S, d0);
            VPM_STORE(q + 1 * S, d3);  VPM_STORE(q + 2 * S, d6);
            d0 = p03; d3 = d7; d6 = d5; d5 = d2; d2 = d4; d4 = p13; d7 = d8; d8 = w2;
            p03 = p43; p13 = w5;
        }
        VPM_BARRIER();
    }
    /* Epilogue s1 = R - 1 + final 3 Pass-2 drain steps. */
    q += 16 * S;
    {
        VPM_VEC u0m = VPM_LOAD(q - 4 * S), u1m, u2m;
        {
            VPM_VEC w2 = VPM_LOAD(q + 8 * S);
            VPM_VF4_EPI2(u0m, p00, p10, w2);
            VPM_VF4_BODY(d0, d1, d2, d3, d5, d6, u0m);
            VPM_STORE(q - 13 * S, d0); VPM_STORE(q - 12 * S, d1);
            VPM_STORE(q - 11 * S, d2); VPM_STORE(q - 10 * S, d3);
            d0 = p00; d1 = p10; d2 = w2;
        }
        VPM_BARRIER();
        u1m = VPM_LOAD(q - 3 * S);
        {
            VPM_VEC w2 = VPM_LOAD(q + 9 * S);
            VPM_VF4_EPI2(u1m, p01, p11, w2);
            VPM_VF4_BODY(d4, d5, d6, d7, u0m, u1m, d0);
            VPM_STORE(q - 9 * S, d4); VPM_STORE(q - 8 * S, d5);
            VPM_STORE(q - 7 * S, d6); VPM_STORE(q - 6 * S, d7);
            d3 = p01; d4 = p11; d5 = w2;
        }
        VPM_BARRIER();
        u2m = VPM_LOAD(q - 2 * S);
        {
            VPM_VEC w2 = VPM_LOAD(q + 10 * S);
            VPM_VF4_EPI2(u2m, p02, p12, w2);
            VPM_VF4_BODY(d8, u0m, u1m, u2m, d0, d3, d1);
            VPM_STORE(q - 5 * S, d8);  VPM_STORE(q - 4 * S, u0m);
            VPM_STORE(q - 3 * S, u1m); VPM_STORE(q - 2 * S, u2m);
            d6 = p02; d7 = p12; d8 = w2;
        }
        VPM_BARRIER();
        {
            VPM_VEC u3m = VPM_LOAD(q - 1 * S), w2 = VPM_LOAD(q + 11 * S);
            VPM_VF4_EPI2(u3m, p03, p13, w2);
            VPM_VF4_BODY(u3m, d0, d3, d6, d1, d4, d2);
            VPM_STORE(q - 1 * S, u3m); VPM_STORE(q + 0 * S, d0);
            VPM_STORE(q + 1 * S, d3);  VPM_STORE(q + 2 * S, d6);
            VPM_BARRIER();
            VPM_VEC e12 = VPM_LOAD(q + 12 * S), e13 = VPM_LOAD(q + 13 * S), e14 = VPM_LOAD(q + 14 * S);
            VPM_VF4_BODY(p03, d1, d4, d7, d2, d5, e12);
            VPM_STORE(q + 3 * S, p03); VPM_STORE(q + 4 * S, d1);
            VPM_STORE(q + 5 * S, d4);  VPM_STORE(q + 6 * S, d7);
            VPM_VF4_EPI1(p13, d2, d5, d8, e12, e13);
            VPM_STORE(q + 7 * S, p13); VPM_STORE(q + 8 * S, d2);
            VPM_STORE(q + 9 * S, d5);  VPM_STORE(q + 10 * S, d8);
            VPM_VF4_EPI2(w2, e12, e13, e14);
            VPM_STORE(q + 11 * S, w2);  VPM_STORE(q + 12 * S, e12);
            VPM_STORE(q + 13 * S, e13); VPM_STORE(q + 14 * S, e14);
        }
    }
}
#undef VPM_VF4_BODY
#undef VPM_VF4_EPI1
#undef VPM_VF4_EPI2
#endif

/* L1-tiled (s-outer, t-inner) streaming 4-way merge when stride is large and
 * working set exceeds L1D (> 32 KiB); uses register-carried vf4_4_reg inside L1. */
#ifdef VPM_ENABLE_BLOCKED_F4
#ifndef VPM_BLK_MIN_STRIDE
#define VPM_BLK_MIN_STRIDE 16
#endif
TTSORT_NOINLINE static void VPM_FN(vf4_4_blk)(VPM_TY *x, long long R, long long stride) {
    long long W = (long long)(VPM_LANES);
    long long B = stride * W;
    if (stride < (VPM_BLK_MIN_STRIDE) || R * B <= (long long)(8192 / sizeof(VPM_TY))) {
        VPM_FN(vf4_4_reg)(x, R, stride);
        return;
    }
    long long max_tile = (long long)(2048 / sizeof(VPM_TY));
    long long tile = (B > max_tile) ? max_tile : B;
    for (long long t0 = 0; t0 < B; t0 += tile) {
        {
            VPM_TY *p = x + t0;
            for (long long t = 0; t < tile; t += W) {
                VPM_VEC r1 = VPM_LOAD(p + 1 * B + t), r2 = VPM_LOAD(p + 2 * B + t);
                VPM_VEC r4 = VPM_LOAD(p + 4 * B + t), r8 = VPM_LOAD(p + 8 * B + t);
                VPM_MM(r2, r8); VPM_MM(r1, r4); VPM_MM(r2, r4); VPM_MM(r1, r2);
                VPM_STORE(p + 1 * B + t, r1); VPM_STORE(p + 2 * B + t, r2);
                VPM_STORE(p + 4 * B + t, r4); VPM_STORE(p + 8 * B + t, r8);
            }
        }
        for (long long s = 1; s <= R - 3; s++) {
            VPM_TY *q = x + (4 * s) * B + t0;
            for (long long t = 0; t < tile; t += W) {
                VPM_VEC wm1 = VPM_LOAD(q - 1 * B + t), r0 = VPM_LOAD(q + 0 * B + t);
                VPM_VEC r1  = VPM_LOAD(q + 1 * B + t), w2 = VPM_LOAD(q + 2 * B + t);
                VPM_VEC r4  = VPM_LOAD(q + 4 * B + t), w5 = VPM_LOAD(q + 5 * B + t);
                VPM_VEC w8  = VPM_LOAD(q + 8 * B + t);
                VPM_MM(w2, w8);  VPM_MM(wm1, w5);
                VPM_MM(r1, r4);  VPM_MM(wm1, w2);
                VPM_MM(w2, r4);  VPM_MM(wm1, r1);
                VPM_MM(r1, w2);  VPM_MM(wm1, r0);
                VPM_STORE(q - 1 * B + t, wm1); VPM_STORE(q + 0 * B + t, r0);
                VPM_STORE(q + 1 * B + t, r1);  VPM_STORE(q + 2 * B + t, w2);
                VPM_STORE(q + 4 * B + t, r4);  VPM_STORE(q + 5 * B + t, w5);
                VPM_STORE(q + 8 * B + t, w8);
            }
        }
        {
            VPM_TY *q = x + (4 * (R - 2)) * B + t0;
            for (long long t = 0; t < tile; t += W) {
                VPM_VEC wm1 = VPM_LOAD(q - 1 * B + t), r0 = VPM_LOAD(q + 0 * B + t);
                VPM_VEC r1  = VPM_LOAD(q + 1 * B + t), w2 = VPM_LOAD(q + 2 * B + t);
                VPM_VEC r4  = VPM_LOAD(q + 4 * B + t), w5 = VPM_LOAD(q + 5 * B + t);
                VPM_MM(wm1, w5); VPM_MM(r1, r4); VPM_MM(wm1, w2);
                VPM_MM(w2, r4);  VPM_MM(wm1, r1); VPM_MM(r1, w2); VPM_MM(wm1, r0);
                VPM_STORE(q - 1 * B + t, wm1); VPM_STORE(q + 0 * B + t, r0);
                VPM_STORE(q + 1 * B + t, r1);  VPM_STORE(q + 2 * B + t, w2);
                VPM_STORE(q + 4 * B + t, r4);  VPM_STORE(q + 5 * B + t, w5);
            }
        }
        {
            VPM_TY *q = x + (4 * (R - 1)) * B + t0;
            for (long long t = 0; t < tile; t += W) {
                VPM_VEC wm1 = VPM_LOAD(q - 1 * B + t), r0 = VPM_LOAD(q + 0 * B + t);
                VPM_VEC r1  = VPM_LOAD(q + 1 * B + t), w2 = VPM_LOAD(q + 2 * B + t);
                VPM_MM(wm1, w2); VPM_MM(wm1, r1); VPM_MM(r1, w2); VPM_MM(wm1, r0);
                VPM_STORE(q - 1 * B + t, wm1); VPM_STORE(q + 0 * B + t, r0);
                VPM_STORE(q + 1 * B + t, r1);  VPM_STORE(q + 2 * B + t, w2);
            }
        }
    }
}
#endif

TTSORT_NOINLINE static void VPM_FN(vm4_2)(VPM_TY *x, long long stride) {
    long long S = stride * VPM_LANES;
    for (long long t = 0; t < S; t += VPM_LANES) {
        VPM_TY *p = x + t;
        VPM_VEC v0 = VPM_LOAD(p + 0 * S), v1 = VPM_LOAD(p + 2 * S);
        VPM_VEC v2 = VPM_LOAD(p + 4 * S), v3 = VPM_LOAD(p + 6 * S);
        VPM_VEC v4 = VPM_LOAD(p + 1 * S), v5 = VPM_LOAD(p + 3 * S);
        VPM_VEC v6 = VPM_LOAD(p + 5 * S), v7 = VPM_LOAD(p + 7 * S);
        VPM_MM(v0, v1); VPM_MM(v2, v3); VPM_MM(v0, v2); VPM_MM(v1, v3);
        VPM_MM(v1, v2); VPM_MM(v4, v5); VPM_MM(v6, v7); VPM_MM(v4, v6);
        VPM_MM(v5, v7); VPM_MM(v5, v6); VPM_MM(v2, v4); VPM_MM(v3, v5);
        VPM_MM(v1, v2); VPM_MM(v3, v4); VPM_MM(v5, v6);
        VPM_STORE(p + 0 * S, v0); VPM_STORE(p + 1 * S, v1);
        VPM_STORE(p + 2 * S, v2); VPM_STORE(p + 3 * S, v3);
        VPM_STORE(p + 4 * S, v4); VPM_STORE(p + 5 * S, v5);
        VPM_STORE(p + 6 * S, v6); VPM_STORE(p + 7 * S, v7);
    }
}

/* In-place 13-register M_4(4) column merge (41 compare-exchanges). */
TTSORT_NOINLINE static void VPM_FN(vm4_4)(VPM_TY *x, long long stride) {
    long long S = stride * VPM_LANES;
    for (long long t = 0; t < S; t += VPM_LANES) {
        VPM_TY *p = x + t;
        VPM_VEC r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12;
        r0 = VPM_LOAD(p + 0 * S); r1 = VPM_LOAD(p + 4 * S); VPM_MM(r0, r1);
        r2 = VPM_LOAD(p + 8 * S); r3 = VPM_LOAD(p + 12 * S); VPM_MM(r2, r3);
        VPM_MM(r0, r2); VPM_STORE(p + 0 * S, r0); VPM_MM(r1, r3); VPM_MM(r1, r2);
        r4 = VPM_LOAD(p + 1 * S); r5 = VPM_LOAD(p + 5 * S); VPM_MM(r4, r5);
        r6 = VPM_LOAD(p + 9 * S); r7 = VPM_LOAD(p + 13 * S); VPM_MM(r6, r7);
        VPM_MM(r4, r6); VPM_MM(r1, r4); VPM_STORE(p + 1 * S, r1);
        VPM_MM(r5, r7); VPM_MM(r5, r6);
        r8 = VPM_LOAD(p + 2 * S); r9 = VPM_LOAD(p + 6 * S); VPM_MM(r8, r9);
        r10 = VPM_LOAD(p + 10 * S); r11 = VPM_LOAD(p + 14 * S); VPM_MM(r10, r11);
        VPM_MM(r8, r10); VPM_MM(r9, r11); VPM_MM(r9, r10);
        VPM_MM(r2, r8); VPM_MM(r2, r4); VPM_STORE(p + 2 * S, r2); VPM_MM(r6, r9);
        r12 = VPM_LOAD(p + 3 * S); r0 = VPM_LOAD(p + 7 * S); VPM_MM(r12, r0);
        r1 = VPM_LOAD(p + 11 * S); r2 = VPM_LOAD(p + 15 * S); VPM_MM(r1, r2);
        VPM_MM(r0, r2); VPM_STORE(p + 15 * S, r2); VPM_MM(r12, r1);
        VPM_MM(r0, r1); VPM_MM(r11, r1); VPM_STORE(p + 14 * S, r1);
        VPM_MM(r3, r12); VPM_MM(r7, r0); VPM_MM(r11, r0); VPM_STORE(p + 13 * S, r0);
        VPM_MM(r3, r8); VPM_MM(r5, r12); VPM_MM(r7, r12); VPM_MM(r6, r8);
        VPM_MM(r8, r10); VPM_MM(r3, r5); VPM_MM(r3, r4);
        VPM_STORE(p + 3 * S, r3); VPM_STORE(p + 4 * S, r4);
        VPM_MM(r5, r6); VPM_STORE(p + 5 * S, r5); VPM_STORE(p + 6 * S, r6);
        VPM_MM(r7, r9); VPM_MM(r7, r8); VPM_STORE(p + 7 * S, r7); VPM_STORE(p + 8 * S, r8);
        VPM_MM(r10, r12); VPM_MM(r9, r10); VPM_STORE(p + 9 * S, r9); VPM_STORE(p + 10 * S, r10);
        VPM_MM(r11, r12); VPM_STORE(p + 11 * S, r11); VPM_STORE(p + 12 * S, r12);
    }
}

TTSORT_NOINLINE static void VPM_FN(vs8)(VPM_TY *x) {
    VPM_VEC v0 = VPM_LOAD(x + 0 * VPM_LANES), v1 = VPM_LOAD(x + 1 * VPM_LANES);
    VPM_VEC v2 = VPM_LOAD(x + 2 * VPM_LANES), v3 = VPM_LOAD(x + 3 * VPM_LANES);
    VPM_VEC v4 = VPM_LOAD(x + 4 * VPM_LANES), v5 = VPM_LOAD(x + 5 * VPM_LANES);
    VPM_VEC v6 = VPM_LOAD(x + 6 * VPM_LANES), v7 = VPM_LOAD(x + 7 * VPM_LANES);
    VPM_MM(v0, v2); VPM_MM(v1, v3); VPM_MM(v4, v6); VPM_MM(v5, v7);
    VPM_MM(v0, v4); VPM_MM(v1, v5); VPM_MM(v2, v6); VPM_MM(v3, v7);
    VPM_MM(v0, v1); VPM_MM(v2, v3); VPM_MM(v4, v5); VPM_MM(v6, v7);
    VPM_MM(v2, v4); VPM_MM(v3, v5); VPM_MM(v1, v4); VPM_MM(v3, v6);
    VPM_MM(v1, v2); VPM_MM(v3, v4); VPM_MM(v5, v6);
    VPM_STORE(x + 0 * VPM_LANES, v0); VPM_STORE(x + 1 * VPM_LANES, v1);
    VPM_STORE(x + 2 * VPM_LANES, v2); VPM_STORE(x + 3 * VPM_LANES, v3);
    VPM_STORE(x + 4 * VPM_LANES, v4); VPM_STORE(x + 5 * VPM_LANES, v5);
    VPM_STORE(x + 6 * VPM_LANES, v6); VPM_STORE(x + 7 * VPM_LANES, v7);
}

#ifdef VPM_ENABLE_SMOOTH3
/* 12-register optimal-depth Sort_12 (40 compare-exchanges, 0 spills on 16/32-reg ISAs). */
TTSORT_NOINLINE static void VPM_FN(vs12)(VPM_TY *x) {
    VPM_VEC v0  = VPM_LOAD(x + 0 * VPM_LANES),  v1  = VPM_LOAD(x + 1 * VPM_LANES);
    VPM_VEC v2  = VPM_LOAD(x + 2 * VPM_LANES),  v3  = VPM_LOAD(x + 3 * VPM_LANES);
    VPM_VEC v4  = VPM_LOAD(x + 4 * VPM_LANES),  v5  = VPM_LOAD(x + 5 * VPM_LANES);
    VPM_VEC v6  = VPM_LOAD(x + 6 * VPM_LANES),  v7  = VPM_LOAD(x + 7 * VPM_LANES);
    VPM_VEC v8  = VPM_LOAD(x + 8 * VPM_LANES),  v9  = VPM_LOAD(x + 9 * VPM_LANES);
    VPM_VEC v10 = VPM_LOAD(x + 10 * VPM_LANES), v11 = VPM_LOAD(x + 11 * VPM_LANES);
    VPM_MM(v4, v8);   VPM_MM(v5, v6);   VPM_MM(v7, v11);  VPM_MM(v9, v10);
    VPM_MM(v0, v5);   VPM_MM(v1, v7);   VPM_MM(v2, v9);   VPM_MM(v3, v4);
    VPM_MM(v0, v1);   VPM_MM(v2, v3);   VPM_MM(v4, v5);   VPM_MM(v6, v8);
    VPM_MM(v7, v9);   VPM_MM(v10, v11); VPM_MM(v0, v2);   VPM_MM(v1, v3);
    VPM_MM(v4, v10);  VPM_MM(v5, v11);  VPM_MM(v6, v7);   VPM_MM(v8, v9);
    VPM_MM(v1, v2);   VPM_MM(v4, v6);   VPM_MM(v5, v7);   VPM_MM(v8, v10);
    VPM_MM(v9, v11);  VPM_MM(v1, v4);   VPM_MM(v2, v6);   VPM_MM(v5, v8);
    VPM_MM(v7, v10);  VPM_MM(v2, v4);   VPM_MM(v3, v6);   VPM_MM(v3, v5);
    VPM_MM(v6, v8);   VPM_MM(v7, v9);   VPM_MM(v3, v4);   VPM_MM(v5, v6);
    VPM_MM(v7, v8);   VPM_MM(v9, v10);  VPM_MM(v6, v7);   VPM_MM(v8, v9);
    VPM_STORE(x + 0 * VPM_LANES, v0);   VPM_STORE(x + 1 * VPM_LANES, v1);
    VPM_STORE(x + 2 * VPM_LANES, v2);   VPM_STORE(x + 3 * VPM_LANES, v3);
    VPM_STORE(x + 4 * VPM_LANES, v4);   VPM_STORE(x + 5 * VPM_LANES, v5);
    VPM_STORE(x + 6 * VPM_LANES, v6);   VPM_STORE(x + 7 * VPM_LANES, v7);
    VPM_STORE(x + 8 * VPM_LANES, v8);   VPM_STORE(x + 9 * VPM_LANES, v9);
    VPM_STORE(x + 10 * VPM_LANES, v10); VPM_STORE(x + 11 * VPM_LANES, v11);
}

/* 12-register exact M_4(3) 4-way column merge (29 compare-exchanges, 0 spills). */
TTSORT_NOINLINE static void VPM_FN(vm4_3)(VPM_TY *x, long long stride) {
    long long S = stride * (long long)(VPM_LANES);
    for (long long t = 0; t < S; t += (long long)(VPM_LANES)) {
        VPM_TY *p = x + t;
        VPM_VEC v0  = VPM_LOAD(p + 0 * S),  v1  = VPM_LOAD(p + 1 * S),  v2  = VPM_LOAD(p + 2 * S);
        VPM_VEC v3  = VPM_LOAD(p + 3 * S),  v4  = VPM_LOAD(p + 4 * S),  v5  = VPM_LOAD(p + 5 * S);
        VPM_VEC v6  = VPM_LOAD(p + 6 * S),  v7  = VPM_LOAD(p + 7 * S),  v8  = VPM_LOAD(p + 8 * S);
        VPM_VEC v9  = VPM_LOAD(p + 9 * S),  v10 = VPM_LOAD(p + 10 * S), v11 = VPM_LOAD(p + 11 * S);
        /* M(3,3) on [0..2] + [3..5] -> sorted order [0, 1, 2, 4, 3, 5] */
        VPM_MM(v0, v3);   VPM_MM(v2, v5);   VPM_MM(v2, v3);
        VPM_MM(v1, v4);   VPM_MM(v1, v2);   VPM_MM(v4, v3);
        /* M(3,3) on [6..8] + [9..11] -> sorted order [6, 7, 8, 10, 9, 11] */
        VPM_MM(v6, v9);   VPM_MM(v8, v11);  VPM_MM(v8, v9);
        VPM_MM(v7, v10);  VPM_MM(v7, v8);   VPM_MM(v10, v9);
        /* M(6,6) on [0,1,2,4,3,5] + [6,7,8,10,9,11] */
        VPM_MM(v0, v6);   VPM_MM(v3, v9);   VPM_MM(v3, v6);
        VPM_MM(v2, v8);   VPM_MM(v2, v3);   VPM_MM(v8, v6);
        VPM_MM(v1, v7);   VPM_MM(v5, v11);  VPM_MM(v5, v7);
        VPM_MM(v4, v10);  VPM_MM(v4, v5);   VPM_MM(v10, v7);
        VPM_MM(v1, v2);   VPM_MM(v4, v3);   VPM_MM(v5, v8);
        VPM_MM(v10, v6);  VPM_MM(v7, v9);
        VPM_STORE(p + 0 * S, v0);   VPM_STORE(p + 1 * S, v1);   VPM_STORE(p + 2 * S, v2);
        VPM_STORE(p + 3 * S, v4);   VPM_STORE(p + 4 * S, v3);   VPM_STORE(p + 5 * S, v5);
        VPM_STORE(p + 6 * S, v8);   VPM_STORE(p + 7 * S, v10);  VPM_STORE(p + 8 * S, v6);
        VPM_STORE(p + 9 * S, v7);   VPM_STORE(p + 10 * S, v9);  VPM_STORE(p + 11 * S, v11);
    }
}

static void VPM_FN(vpm_vsort_48)(VPM_TY *x) {
    VPM_FN(vs12)(x);
    VPM_FN(vs12)(x + 12 * (long long)(VPM_LANES));
    VPM_FN(vs12)(x + 24 * (long long)(VPM_LANES));
    VPM_FN(vs12)(x + 36 * (long long)(VPM_LANES));
    VPM_FN(vm4_3)(x, 4);
    VPM_FN(vf4_4_reg)(x, 12, 1);
}
#endif
#endif /* !VPM_VS16_ONLY */

#ifndef VPM_CUSTOM_VS16
#ifdef VPM_REGS_32
/* 16-register full-resident Sort_16 for 32-register targets. */
TTSORT_NOINLINE static void VPM_FN(vs16)(VPM_TY *x) {
    VPM_VEC v0 = VPM_LOAD(x + 0 * VPM_LANES), v1 = VPM_LOAD(x + 1 * VPM_LANES);
    VPM_VEC v2 = VPM_LOAD(x + 2 * VPM_LANES), v3 = VPM_LOAD(x + 3 * VPM_LANES);
    VPM_VEC v4 = VPM_LOAD(x + 4 * VPM_LANES), v5 = VPM_LOAD(x + 5 * VPM_LANES);
    VPM_VEC v6 = VPM_LOAD(x + 6 * VPM_LANES), v7 = VPM_LOAD(x + 7 * VPM_LANES);
    VPM_VEC v8 = VPM_LOAD(x + 8 * VPM_LANES), v9 = VPM_LOAD(x + 9 * VPM_LANES);
    VPM_VEC v10 = VPM_LOAD(x + 10 * VPM_LANES), v11 = VPM_LOAD(x + 11 * VPM_LANES);
    VPM_VEC v12 = VPM_LOAD(x + 12 * VPM_LANES), v13 = VPM_LOAD(x + 13 * VPM_LANES);
    VPM_VEC v14 = VPM_LOAD(x + 14 * VPM_LANES), v15 = VPM_LOAD(x + 15 * VPM_LANES);
    VPM_MM(v0, v13); VPM_MM(v1, v12); VPM_MM(v2, v15); VPM_MM(v3, v14);
    VPM_MM(v4, v8); VPM_MM(v5, v6); VPM_MM(v7, v11); VPM_MM(v9, v10);
    VPM_MM(v0, v5); VPM_MM(v1, v7); VPM_MM(v2, v9); VPM_MM(v3, v4);
    VPM_MM(v6, v13); VPM_MM(v8, v14); VPM_MM(v10, v15); VPM_MM(v11, v12);
    VPM_MM(v0, v1); VPM_MM(v2, v3); VPM_MM(v4, v5); VPM_MM(v6, v8);
    VPM_MM(v7, v9); VPM_MM(v10, v11); VPM_MM(v12, v13); VPM_MM(v14, v15);
    VPM_MM(v0, v2); VPM_MM(v1, v3); VPM_MM(v4, v10); VPM_MM(v5, v11);
    VPM_MM(v6, v7); VPM_MM(v8, v9); VPM_MM(v12, v14); VPM_MM(v13, v15);
    VPM_MM(v1, v2); VPM_MM(v3, v12); VPM_MM(v4, v6); VPM_MM(v5, v7);
    VPM_MM(v8, v10); VPM_MM(v9, v11); VPM_MM(v13, v14); VPM_MM(v1, v4);
    VPM_MM(v2, v6); VPM_MM(v5, v8); VPM_MM(v7, v10); VPM_MM(v9, v13);
    VPM_MM(v11, v14); VPM_MM(v2, v4); VPM_MM(v3, v6); VPM_MM(v9, v12);
    VPM_MM(v11, v13); VPM_MM(v3, v5); VPM_MM(v6, v8); VPM_MM(v7, v9);
    VPM_MM(v10, v12); VPM_MM(v3, v4); VPM_MM(v5, v6); VPM_MM(v7, v8);
    VPM_MM(v9, v10); VPM_MM(v11, v12); VPM_MM(v6, v7); VPM_MM(v8, v9);
    VPM_STORE(x + 0 * VPM_LANES, v0); VPM_STORE(x + 1 * VPM_LANES, v1);
    VPM_STORE(x + 2 * VPM_LANES, v2); VPM_STORE(x + 3 * VPM_LANES, v3);
    VPM_STORE(x + 4 * VPM_LANES, v4); VPM_STORE(x + 5 * VPM_LANES, v5);
    VPM_STORE(x + 6 * VPM_LANES, v6); VPM_STORE(x + 7 * VPM_LANES, v7);
    VPM_STORE(x + 8 * VPM_LANES, v8); VPM_STORE(x + 9 * VPM_LANES, v9);
    VPM_STORE(x + 10 * VPM_LANES, v10); VPM_STORE(x + 11 * VPM_LANES, v11);
    VPM_STORE(x + 12 * VPM_LANES, v12); VPM_STORE(x + 13 * VPM_LANES, v13);
    VPM_STORE(x + 14 * VPM_LANES, v14); VPM_STORE(x + 15 * VPM_LANES, v15);
}
#else
/* 12-register Sort_16 (60 compare-exchanges, 4 array-slot reloads). */
TTSORT_NOINLINE static void VPM_FN(vs16)(VPM_TY *x) {
    VPM_VEC r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11;
    r0 = VPM_LOAD(x + 5 * VPM_LANES); r1 = VPM_LOAD(x + 6 * VPM_LANES); VPM_MM(r0, r1); r2 = VPM_LOAD(x + 9 * VPM_LANES);
    r3 = VPM_LOAD(x + 10 * VPM_LANES); VPM_MM(r2, r3); r4 = VPM_LOAD(x + 1 * VPM_LANES); r5 = VPM_LOAD(x + 12 * VPM_LANES);
    VPM_MM(r4, r5); r6 = VPM_LOAD(x + 3 * VPM_LANES); r7 = VPM_LOAD(x + 14 * VPM_LANES); VPM_MM(r6, r7);
    r8 = VPM_LOAD(x + 7 * VPM_LANES); r9 = VPM_LOAD(x + 11 * VPM_LANES); VPM_MM(r8, r9); VPM_MM(r4, r8);
    VPM_MM(r9, r5); r10 = VPM_LOAD(x + 2 * VPM_LANES); r11 = VPM_LOAD(x + 15 * VPM_LANES); VPM_MM(r10, r11);
    VPM_MM(r3, r11); VPM_MM(r3, r9); VPM_MM(r10, r2); VPM_MM(r8, r2);
    VPM_STORE(x + 12 * VPM_LANES, r5); VPM_STORE(x + 7 * VPM_LANES, r8); VPM_BARRIER();
    r5 = VPM_LOAD(x + 4 * VPM_LANES); r8 = VPM_LOAD(x + 8 * VPM_LANES);
    VPM_MM(r5, r8); VPM_MM(r6, r5); VPM_MM(r8, r7); VPM_MM(r7, r11);
    VPM_MM(r10, r6); VPM_STORE(x + 14 * VPM_LANES, r7); VPM_STORE(x + 15 * VPM_LANES, r11); VPM_BARRIER();
    r7 = VPM_LOAD(x + 0 * VPM_LANES); r11 = VPM_LOAD(x + 13 * VPM_LANES);
    VPM_MM(r7, r11); VPM_MM(r1, r11); VPM_MM(r7, r0);
    VPM_MM(r5, r0); VPM_MM(r0, r9); VPM_MM(r1, r8); VPM_MM(r8, r2);
    VPM_MM(r7, r4); VPM_MM(r7, r10); VPM_STORE(x + 0 * VPM_LANES, r7); VPM_BARRIER();
    VPM_MM(r5, r3); VPM_MM(r2, r9); r7 = VPM_LOAD(x + 7 * VPM_LANES); VPM_MM(r1, r7); VPM_MM(r5, r1);
    VPM_MM(r0, r7); VPM_MM(r4, r6); VPM_MM(r4, r10); VPM_MM(r4, r5);
    VPM_STORE(x + 1 * VPM_LANES, r4); VPM_MM(r10, r1); VPM_MM(r10, r5); VPM_STORE(x + 2 * VPM_LANES, r10); VPM_BARRIER();
    r4 = VPM_LOAD(x + 12 * VPM_LANES); VPM_MM(r4, r11); r10 = VPM_LOAD(x + 15 * VPM_LANES); VPM_MM(r11, r10);
    VPM_STORE(x + 15 * VPM_LANES, r10); VPM_BARRIER();
    r10 = VPM_LOAD(x + 14 * VPM_LANES); VPM_MM(r4, r10); VPM_MM(r11, r10);
    VPM_MM(r9, r10); VPM_STORE(x + 14 * VPM_LANES, r10); VPM_MM(r2, r11); VPM_MM(r9, r11);
    VPM_STORE(x + 13 * VPM_LANES, r11); VPM_MM(r8, r3); VPM_MM(r7, r3); VPM_MM(r6, r4);
    VPM_MM(r6, r1); VPM_MM(r2, r4); VPM_MM(r7, r2); VPM_MM(r3, r4);
    VPM_MM(r9, r4); VPM_STORE(x + 11 * VPM_LANES, r9); VPM_STORE(x + 12 * VPM_LANES, r4); VPM_MM(r2, r3);
    VPM_STORE(x + 10 * VPM_LANES, r3); VPM_MM(r0, r8); VPM_MM(r1, r8); VPM_MM(r6, r0);
    VPM_MM(r6, r5); VPM_STORE(x + 3 * VPM_LANES, r6); VPM_STORE(x + 4 * VPM_LANES, r5); VPM_MM(r0, r1);
    VPM_STORE(x + 5 * VPM_LANES, r0); VPM_MM(r7, r8); VPM_MM(r8, r2); VPM_STORE(x + 8 * VPM_LANES, r8);
    VPM_STORE(x + 9 * VPM_LANES, r2); VPM_MM(r1, r7); VPM_STORE(x + 6 * VPM_LANES, r1); VPM_STORE(x + 7 * VPM_LANES, r7);
}
#endif
#endif

#ifndef VPM_VS16_ONLY
static void VPM_FN(vpm_merge4)(VPM_TY *x, long long m, long long stride) {
    if (m == 2) { VPM_FN(vm4_2)(x, stride); return; }
    if (m == 4) { VPM_FN(vm4_4)(x, stride); return; }
#ifdef VPM_REGS_32
    if (m >= 32 && stride == 1) {
        VPM_FN(vpm_merge4)(x, m >> 4, 16);
        VPM_FN(vf4x4_wave_reg)(x, m >> 2);
        return;
    }
#endif
    VPM_FN(vpm_merge4)(x, m >> 2, stride << 2);
#ifdef VPM_ENABLE_BLOCKED_F4
    VPM_FN(vf4_4_blk)(x, m, stride);
#else
    VPM_FN(vf4_4_reg)(x, m, stride);
#endif
}

static void VPM_FN(vpm_vsort)(VPM_TY *x, long long M) {
    if (M == 8)  { VPM_FN(vs8)(x); return; }
    if (M == 16) { VPM_FN(vs16)(x); return; }
    long long m = M >> 2;
    VPM_FN(vpm_vsort)(x, m);
    VPM_FN(vpm_vsort)(x + VPM_LANES * m, m);
    VPM_FN(vpm_vsort)(x + 2 * VPM_LANES * m, m);
    VPM_FN(vpm_vsort)(x + 3 * VPM_LANES * m, m);
    VPM_FN(vpm_merge4)(x, m, 1);
}

#ifndef VPM_NO_VMERGE
TTSORT_NOINLINE static void VPM_FN(vmerge_8)(VPM_TY *x) {
    VPM_VEC x0 = VPM_LOAD(x + 0 * VPM_LANES), x1 = VPM_LOAD(x + 1 * VPM_LANES);
    VPM_VEC x2 = VPM_LOAD(x + 2 * VPM_LANES), x3 = VPM_LOAD(x + 3 * VPM_LANES);
    VPM_VEC x4 = VPM_LOAD(x + 4 * VPM_LANES), x5 = VPM_LOAD(x + 5 * VPM_LANES);
    VPM_VEC x6 = VPM_LOAD(x + 6 * VPM_LANES), x7 = VPM_LOAD(x + 7 * VPM_LANES);
    VPM_MM(x0, x4); VPM_MM(x1, x5); VPM_MM(x2, x6); VPM_MM(x3, x7);
    VPM_MM(x0, x2); VPM_MM(x1, x3); VPM_MM(x4, x6); VPM_MM(x5, x7);
    VPM_MM(x0, x1); VPM_MM(x2, x3); VPM_MM(x4, x5); VPM_MM(x6, x7);
    VPM_STORE(x + 0 * VPM_LANES, x0); VPM_STORE(x + 1 * VPM_LANES, x1);
    VPM_STORE(x + 2 * VPM_LANES, x2); VPM_STORE(x + 3 * VPM_LANES, x3);
    VPM_STORE(x + 4 * VPM_LANES, x4); VPM_STORE(x + 5 * VPM_LANES, x5);
    VPM_STORE(x + 6 * VPM_LANES, x6); VPM_STORE(x + 7 * VPM_LANES, x7);
}

#ifdef VPM_REGS_32
/* 16-register full-resident V_16 vertical bitonic merge. */
TTSORT_NOINLINE static void VPM_FN(vmerge_16)(VPM_TY *x) {
    VPM_VEC x0 = VPM_LOAD(x + 0 * VPM_LANES),   x1 = VPM_LOAD(x + 1 * VPM_LANES);
    VPM_VEC x2 = VPM_LOAD(x + 2 * VPM_LANES),   x3 = VPM_LOAD(x + 3 * VPM_LANES);
    VPM_VEC x4 = VPM_LOAD(x + 4 * VPM_LANES),   x5 = VPM_LOAD(x + 5 * VPM_LANES);
    VPM_VEC x6 = VPM_LOAD(x + 6 * VPM_LANES),   x7 = VPM_LOAD(x + 7 * VPM_LANES);
    VPM_VEC x8 = VPM_LOAD(x + 8 * VPM_LANES),   x9 = VPM_LOAD(x + 9 * VPM_LANES);
    VPM_VEC x10 = VPM_LOAD(x + 10 * VPM_LANES), x11 = VPM_LOAD(x + 11 * VPM_LANES);
    VPM_VEC x12 = VPM_LOAD(x + 12 * VPM_LANES), x13 = VPM_LOAD(x + 13 * VPM_LANES);
    VPM_VEC x14 = VPM_LOAD(x + 14 * VPM_LANES), x15 = VPM_LOAD(x + 15 * VPM_LANES);
    VPM_MM(x0, x8);  VPM_MM(x1, x9);  VPM_MM(x2, x10); VPM_MM(x3, x11);
    VPM_MM(x4, x12); VPM_MM(x5, x13); VPM_MM(x6, x14); VPM_MM(x7, x15);
    VPM_MM(x0, x4);  VPM_MM(x1, x5);  VPM_MM(x2, x6);  VPM_MM(x3, x7);
    VPM_MM(x8, x12); VPM_MM(x9, x13); VPM_MM(x10, x14); VPM_MM(x11, x15);
    VPM_MM(x0, x2);  VPM_MM(x1, x3);  VPM_MM(x4, x6);  VPM_MM(x5, x7);
    VPM_MM(x8, x10); VPM_MM(x9, x11); VPM_MM(x12, x14); VPM_MM(x13, x15);
    VPM_MM(x0, x1);  VPM_MM(x2, x3);  VPM_MM(x4, x5);  VPM_MM(x6, x7);
    VPM_MM(x8, x9);  VPM_MM(x10, x11); VPM_MM(x12, x13); VPM_MM(x14, x15);
    VPM_STORE(x + 0 * VPM_LANES, x0);   VPM_STORE(x + 1 * VPM_LANES, x1);
    VPM_STORE(x + 2 * VPM_LANES, x2);   VPM_STORE(x + 3 * VPM_LANES, x3);
    VPM_STORE(x + 4 * VPM_LANES, x4);   VPM_STORE(x + 5 * VPM_LANES, x5);
    VPM_STORE(x + 6 * VPM_LANES, x6);   VPM_STORE(x + 7 * VPM_LANES, x7);
    VPM_STORE(x + 8 * VPM_LANES, x8);   VPM_STORE(x + 9 * VPM_LANES, x9);
    VPM_STORE(x + 10 * VPM_LANES, x10); VPM_STORE(x + 11 * VPM_LANES, x11);
    VPM_STORE(x + 12 * VPM_LANES, x12); VPM_STORE(x + 13 * VPM_LANES, x13);
    VPM_STORE(x + 14 * VPM_LANES, x14); VPM_STORE(x + 15 * VPM_LANES, x15);
}
#endif

static void VPM_FN(vmerge_up)(VPM_TY *x, long long M) {
    if (M == 8) { VPM_FN(vmerge_8)(x); return; }
#ifdef VPM_REGS_32
    if (M == 16) { VPM_FN(vmerge_16)(x); return; }
    if (M == 32) {
        long long S16 = 16 * (long long)(VPM_LANES);
        for (long long i = 0; i < S16; i += VPM_LANES) {
            VPM_VEC a = VPM_LOAD(x + i), b = VPM_LOAD(x + S16 + i);
            VPM_MM(a, b);
            VPM_STORE(x + i, a); VPM_STORE(x + S16 + i, b);
        }
        VPM_FN(vmerge_16)(x); VPM_FN(vmerge_16)(x + S16);
        return;
    }
    if (M == 64) {
        long long S16 = 16 * (long long)(VPM_LANES);
        for (long long i = 0; i < S16; i += VPM_LANES) {
            VPM_VEC a0 = VPM_LOAD(x + i),           a1 = VPM_LOAD(x + S16 + i);
            VPM_VEC a2 = VPM_LOAD(x + 2 * S16 + i), a3 = VPM_LOAD(x + 3 * S16 + i);
            VPM_MM(a0, a2); VPM_MM(a1, a3); VPM_MM(a0, a1); VPM_MM(a2, a3);
            VPM_STORE(x + i, a0);           VPM_STORE(x + S16 + i, a1);
            VPM_STORE(x + 2 * S16 + i, a2); VPM_STORE(x + 3 * S16 + i, a3);
        }
        for (int i = 0; i < 4; i++) VPM_FN(vmerge_16)(x + S16 * i);
        return;
    }
    if (M == 256) {
        /* 4-stage 16-way depth-first bitonic merge (16 KiB L1-resident, 16 ZMMs). */
        long long S16 = 16 * (long long)(VPM_LANES);
        for (long long i = 0; i < S16; i += VPM_LANES) {
            VPM_VEC x0 = VPM_LOAD(x + i),            x1 = VPM_LOAD(x + S16 + i);
            VPM_VEC x2 = VPM_LOAD(x + 2 * S16 + i),  x3 = VPM_LOAD(x + 3 * S16 + i);
            VPM_VEC x4 = VPM_LOAD(x + 4 * S16 + i),  x5 = VPM_LOAD(x + 5 * S16 + i);
            VPM_VEC x6 = VPM_LOAD(x + 6 * S16 + i),  x7 = VPM_LOAD(x + 7 * S16 + i);
            VPM_VEC x8 = VPM_LOAD(x + 8 * S16 + i),  x9 = VPM_LOAD(x + 9 * S16 + i);
            VPM_VEC x10 = VPM_LOAD(x + 10 * S16 + i), x11 = VPM_LOAD(x + 11 * S16 + i);
            VPM_VEC x12 = VPM_LOAD(x + 12 * S16 + i), x13 = VPM_LOAD(x + 13 * S16 + i);
            VPM_VEC x14 = VPM_LOAD(x + 14 * S16 + i), x15 = VPM_LOAD(x + 15 * S16 + i);
            VPM_MM(x0, x8);  VPM_MM(x1, x9);  VPM_MM(x2, x10); VPM_MM(x3, x11);
            VPM_MM(x4, x12); VPM_MM(x5, x13); VPM_MM(x6, x14); VPM_MM(x7, x15);
            VPM_MM(x0, x4);  VPM_MM(x1, x5);  VPM_MM(x2, x6);  VPM_MM(x3, x7);
            VPM_MM(x8, x12); VPM_MM(x9, x13); VPM_MM(x10, x14); VPM_MM(x11, x15);
            VPM_MM(x0, x2);  VPM_MM(x1, x3);  VPM_MM(x4, x6);  VPM_MM(x5, x7);
            VPM_MM(x8, x10); VPM_MM(x9, x11); VPM_MM(x12, x14); VPM_MM(x13, x15);
            VPM_MM(x0, x1);  VPM_MM(x2, x3);  VPM_MM(x4, x5);  VPM_MM(x6, x7);
            VPM_MM(x8, x9);  VPM_MM(x10, x11); VPM_MM(x12, x13); VPM_MM(x14, x15);
            VPM_STORE(x + i, x0);            VPM_STORE(x + S16 + i, x1);
            VPM_STORE(x + 2 * S16 + i, x2);  VPM_STORE(x + 3 * S16 + i, x3);
            VPM_STORE(x + 4 * S16 + i, x4);  VPM_STORE(x + 5 * S16 + i, x5);
            VPM_STORE(x + 6 * S16 + i, x6);  VPM_STORE(x + 7 * S16 + i, x7);
            VPM_STORE(x + 8 * S16 + i, x8);  VPM_STORE(x + 9 * S16 + i, x9);
            VPM_STORE(x + 10 * S16 + i, x10); VPM_STORE(x + 11 * S16 + i, x11);
            VPM_STORE(x + 12 * S16 + i, x12); VPM_STORE(x + 13 * S16 + i, x13);
            VPM_STORE(x + 14 * S16 + i, x14); VPM_STORE(x + 15 * S16 + i, x15);
        }
        for (int i = 0; i < 16; i++) VPM_FN(vmerge_16)(x + S16 * i);
        return;
    }
    if (M >= 1024) {
        /* 4-stream merge avoids 8-way L1d set aliasing when M*64B >= 64 KiB. */
        long long Q = M >> 2, q = Q * VPM_LANES;
        for (long long i = 0; i < q; i += VPM_LANES) {
            VPM_VEC a0 = VPM_LOAD(x + i),         a1 = VPM_LOAD(x + q + i);
            VPM_VEC a2 = VPM_LOAD(x + 2 * q + i), a3 = VPM_LOAD(x + 3 * q + i);
            VPM_MM(a0, a2); VPM_MM(a1, a3); VPM_MM(a0, a1); VPM_MM(a2, a3);
            VPM_STORE(x + i, a0);         VPM_STORE(x + q + i, a1);
            VPM_STORE(x + 2 * q + i, a2); VPM_STORE(x + 3 * q + i, a3);
        }
        for (int i = 0; i < 4; i++) VPM_FN(vmerge_up)(x + q * i, Q);
        return;
    }
#else
    if (M == 16) {
        long long S8 = 8 * (long long)(VPM_LANES);
        for (long long i = 0; i < S8; i += VPM_LANES) {
            VPM_VEC a = VPM_LOAD(x + i), b = VPM_LOAD(x + S8 + i);
            VPM_MM(a, b);
            VPM_STORE(x + i, a); VPM_STORE(x + S8 + i, b);
        }
        VPM_FN(vmerge_8)(x); VPM_FN(vmerge_8)(x + S8);
        return;
    }
    if (M == 32) {
        long long S8 = 8 * (long long)(VPM_LANES);
        for (long long i = 0; i < S8; i += VPM_LANES) {
            VPM_VEC a0 = VPM_LOAD(x + i),          a1 = VPM_LOAD(x + S8 + i);
            VPM_VEC a2 = VPM_LOAD(x + 2 * S8 + i), a3 = VPM_LOAD(x + 3 * S8 + i);
            VPM_MM(a0, a2); VPM_MM(a1, a3); VPM_MM(a0, a1); VPM_MM(a2, a3);
            VPM_STORE(x + i, a0);          VPM_STORE(x + S8 + i, a1);
            VPM_STORE(x + 2 * S8 + i, a2); VPM_STORE(x + 3 * S8 + i, a3);
        }
        for (int i = 0; i < 4; i++) VPM_FN(vmerge_8)(x + S8 * i);
        return;
    }
#endif
    long long P = M >> 3, p = P * VPM_LANES;
    for (long long i = 0; i < p; i += VPM_LANES) {
        VPM_VEC x0 = VPM_LOAD(x + i),         x1 = VPM_LOAD(x + p + i);
        VPM_VEC x2 = VPM_LOAD(x + 2 * p + i), x3 = VPM_LOAD(x + 3 * p + i);
        VPM_VEC x4 = VPM_LOAD(x + 4 * p + i), x5 = VPM_LOAD(x + 5 * p + i);
        VPM_VEC x6 = VPM_LOAD(x + 6 * p + i), x7 = VPM_LOAD(x + 7 * p + i);
        VPM_MM(x0, x4); VPM_MM(x1, x5); VPM_MM(x2, x6); VPM_MM(x3, x7);
        VPM_MM(x0, x2); VPM_MM(x1, x3); VPM_MM(x4, x6); VPM_MM(x5, x7);
        VPM_MM(x0, x1); VPM_MM(x2, x3); VPM_MM(x4, x5); VPM_MM(x6, x7);
        VPM_STORE(x + i, x0);         VPM_STORE(x + p + i, x1);
        VPM_STORE(x + 2 * p + i, x2); VPM_STORE(x + 3 * p + i, x3);
        VPM_STORE(x + 4 * p + i, x4); VPM_STORE(x + 5 * p + i, x5);
        VPM_STORE(x + 6 * p + i, x6); VPM_STORE(x + 7 * p + i, x7);
    }
    for (int i = 0; i < 8; i++) VPM_FN(vmerge_up)(x + p * i, P);
}
#endif /* !VPM_NO_VMERGE */
#endif /* !VPM_VS16_ONLY */
#endif /* !VPM_REVERSE_ONLY */

#ifndef VPM_NO_REVERSE
TTSORT_NOINLINE static void VPM_FN(reverse)(VPM_TY *x, long long n) {
    long long i = 0, j = n;
    while (j - i >= 2 * VPM_LANES) {
        VPM_VEC a = VPM_LOAD(x + i), b = VPM_LOAD(x + j - VPM_LANES);
        VPM_STORE(x + i, VPM_REV(b));
        VPM_STORE(x + j - VPM_LANES, VPM_REV(a));
        i += VPM_LANES; j -= VPM_LANES;
    }
    for (long long r = j - 1; i < r; i++, r--) {
        VPM_TY t = x[i]; x[i] = x[r]; x[r] = t;
    }
}
#endif

#undef VPM_FN
#undef VPM_CAT
#undef VPM_CAT2
#undef VPM_PFX
#undef VPM_TY
#undef VPM_VEC
#undef VPM_LOAD
#undef VPM_STORE
#undef VPM_MM
#undef VPM_REV
#undef VPM_LANES
#undef VPM_CUSTOM_VS16
#undef VPM_REGS_32
#undef VPM_ENABLE_BLOCKED_F4
#undef VPM_BLK_MIN_STRIDE
#undef VPM_REVERSE_ONLY
#undef VPM_VS16_ONLY
#undef VPM_NO_REVERSE
#undef VPM_NO_VMERGE
#ifdef VPM_ENABLE_SMOOTH3
#undef VPM_ENABLE_SMOOTH3
#endif
#undef VPM_BARRIER
