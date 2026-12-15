/*
 * Shared per-width VLA sort core template (32-bit or 64-bit), included twice by ttsort_vla.inc.
 *
 * Required macros before #include:
 *   VC_PFX, VC_B, VC_BITS (32 or 64), VC_VEC, VC_LANES, VC_LOAD, VC_STORE,
 *   VC_TAIL_LOAD, VC_TAIL_STORE, VC_SET1, VC_XOR, VC_MM, VC_REV,
 *   VC_BITONIC_STAGE, VC_VPM_ROUND, VC_ZIP1, VC_ZIP2, VC_FLOAT_FLIP
 */

#define VC_CAT2(a, b) a##_##b
#define VC_CAT(a, b)  VC_CAT2(a, b)
#define VC_FN(name)   VC_CAT(VC_PFX, name)
#define VC_PUB(name)  VC_CAT(ttsort, VC_CAT(VC_B, name))

#if VC_BITS == 32
#define VC_TY          int32_t
#define VC_MAX_VAL     INT32_MAX
#define VC_SCALAR_MM   ttsort_ct_minmax32
#define VC_SORT_SMALL  ttsort_sort_small32
#define VC_TILE_MAX    256
#define VC_MAX_W       16
#define VC_2ST4_MIN    32768
#define VC_PAD_BUF     1024
#define VC_PAD_48_LO   48
#define VC_3Q4_MIN_N   512
#define VC_INT_SYM     VC_PUB(int32)
#elif VC_BITS == 64
#define VC_TY          int64_t
#define VC_MAX_VAL     INT64_MAX
#define VC_SCALAR_MM   ttsort_ct_minmax64
#define VC_SORT_SMALL  ttsort_sort_small64
#define VC_TILE_MAX    64
#define VC_MAX_W       8
#define VC_2ST4_MIN    16384
#define VC_PAD_BUF     512
#define VC_PAD_48_LO   49
#define VC_3Q4_MIN_N   256
#define VC_INT_SYM     VC_PUB(int64)
#else
#error "VC_BITS must be 32 or 64"
#endif

#define LM_PFX           VC_PFX
#define LM_TY            VC_TY
#define LM_VEC           VC_VEC
#define LM_LOAD          VC_LOAD
#define LM_STORE         VC_STORE
#define LM_MM            VC_MM
#define LM_SCALAR_MM     VC_SCALAR_MM
#define LM_TAIL_LOAD     VC_TAIL_LOAD
#define LM_TAIL_STORE    VC_TAIL_STORE
#define LM_LANES         VC_LANES
#define LM_MIN_Q         (4 * (long long)(VC_LANES))
#include "ttsort_merge.inc"

static inline VC_VEC VC_FN(V_1vec_reg)(VC_VEC v, uint32_t n, int down) {
    for (uint32_t d = n >> 1; d > 0u; d >>= 1) {
        v = VC_BITONIC_STAGE(v, d, 0u, down);
    }
    return v;
}

static inline VC_VEC VC_FN(sort_1vec_reg)(VC_VEC v, uint32_t n, int down) {
    for (uint32_t sz = 2u; sz <= n; sz <<= 1) {
        for (uint32_t d = sz >> 1; d > 0u; d >>= 1) {
            v = VC_BITONIC_STAGE(v, d, sz, down);
        }
    }
    return v;
}

static inline void VC_FN(V_1vec)(VC_TY *x, long long n, int down) {
    VC_TAIL_STORE(x, n, VC_FN(V_1vec_reg)(VC_TAIL_LOAD(x, n), (uint32_t)n, down));
}

static inline void VC_FN(sort_1vec)(VC_TY *x, long long n, int down) {
    VC_TAIL_STORE(x, n, VC_FN(sort_1vec_reg)(VC_TAIL_LOAD(x, n), (uint32_t)n, down));
}

TTSORT_NOINLINE static void VC_FN(V_2vec)(VC_TY *x, int down) {
    long long W = VC_LANES;
    VC_VEC v0 = VC_LOAD(x);
    VC_VEC v1 = VC_LOAD(x + W);
    if (!down) { VC_MM(v0, v1); } else { VC_MM(v1, v0); }
    v0 = VC_FN(V_1vec_reg)(v0, (uint32_t)W, down);
    v1 = VC_FN(V_1vec_reg)(v1, (uint32_t)W, down);
    VC_STORE(x, v0);
    VC_STORE(x + W, v1);
}

TTSORT_NOINLINE static void VC_FN(V_4vec)(VC_TY *x, int down) {
    long long W = VC_LANES;
    VC_VEC v0 = VC_LOAD(x);
    VC_VEC v1 = VC_LOAD(x + W);
    VC_VEC v2 = VC_LOAD(x + 2 * W);
    VC_VEC v3 = VC_LOAD(x + 3 * W);
    if (!down) {
        VC_MM(v0, v2); VC_MM(v1, v3);
        VC_MM(v0, v1); VC_MM(v2, v3);
    } else {
        VC_MM(v2, v0); VC_MM(v3, v1);
        VC_MM(v1, v0); VC_MM(v3, v2);
    }
    v0 = VC_FN(V_1vec_reg)(v0, (uint32_t)W, down);
    v1 = VC_FN(V_1vec_reg)(v1, (uint32_t)W, down);
    v2 = VC_FN(V_1vec_reg)(v2, (uint32_t)W, down);
    v3 = VC_FN(V_1vec_reg)(v3, (uint32_t)W, down);
    VC_STORE(x, v0);
    VC_STORE(x + W, v1);
    VC_STORE(x + 2 * W, v2);
    VC_STORE(x + 3 * W, v3);
}

TTSORT_NOINLINE static void VC_FN(sort_2vec)(VC_TY *x, int down) {
    long long W = VC_LANES;
    VC_VEC v0 = VC_FN(sort_1vec_reg)(VC_LOAD(x), (uint32_t)W, !down);
    VC_VEC v1 = VC_FN(sort_1vec_reg)(VC_LOAD(x + W), (uint32_t)W, down);
    if (!down) { VC_MM(v0, v1); } else { VC_MM(v1, v0); }
    v0 = VC_FN(V_1vec_reg)(v0, (uint32_t)W, down);
    v1 = VC_FN(V_1vec_reg)(v1, (uint32_t)W, down);
    VC_STORE(x, v0);
    VC_STORE(x + W, v1);
}

TTSORT_NOINLINE static void VC_FN(sort_4vec)(VC_TY *x, int down) {
    long long W = VC_LANES;
    VC_VEC v0 = VC_FN(sort_1vec_reg)(VC_LOAD(x), (uint32_t)W, down);
    VC_VEC v1 = VC_FN(sort_1vec_reg)(VC_LOAD(x + W), (uint32_t)W, !down);
    VC_VEC v2 = VC_FN(sort_1vec_reg)(VC_LOAD(x + 2 * W), (uint32_t)W, !down);
    VC_VEC v3 = VC_FN(sort_1vec_reg)(VC_LOAD(x + 3 * W), (uint32_t)W, down);
    if (!down) {
        VC_MM(v1, v0); VC_MM(v2, v3);
    } else {
        VC_MM(v0, v1); VC_MM(v3, v2);
    }
    v0 = VC_FN(V_1vec_reg)(v0, (uint32_t)W, !down);
    v1 = VC_FN(V_1vec_reg)(v1, (uint32_t)W, !down);
    v2 = VC_FN(V_1vec_reg)(v2, (uint32_t)W, down);
    v3 = VC_FN(V_1vec_reg)(v3, (uint32_t)W, down);
    if (!down) {
        VC_MM(v0, v2); VC_MM(v1, v3);
        VC_MM(v0, v1); VC_MM(v2, v3);
    } else {
        VC_MM(v2, v0); VC_MM(v3, v1);
        VC_MM(v1, v0); VC_MM(v3, v2);
    }
    v0 = VC_FN(V_1vec_reg)(v0, (uint32_t)W, down);
    v1 = VC_FN(V_1vec_reg)(v1, (uint32_t)W, down);
    v2 = VC_FN(V_1vec_reg)(v2, (uint32_t)W, down);
    v3 = VC_FN(V_1vec_reg)(v3, (uint32_t)W, down);
    VC_STORE(x, v0);
    VC_STORE(x + W, v1);
    VC_STORE(x + 2 * W, v2);
    VC_STORE(x + 3 * W, v3);
}

#if TTSORT_MAX_STACK_BYTES >= 2048
TTSORT_NOINLINE static void VC_FN(vpm_leaf)(VC_TY *x, long long n, int down) {
    TTSORT_ALIGN64 VC_TY tile[VC_TILE_MAX];
    uint64_t vis[64];
    long long W = VC_LANES;
    int log2_W = ttsort_ctz64((uint64_t)W);
    long long M = n >> log2_W;
    long long B = M >> log2_W;

    VC_FN(vpm_vsort)(x, M);
    for (long long g = 1; g < W; g <<= 1) {
        for (long long k = 0; k < (M >> 1); k++) {
            VC_VEC vk = VC_LOAD(x + k * W);
            VC_VEC vm = VC_LOAD(x + (M - 1 - k) * W);
            VC_VPM_ROUND(&vk, &vm, (uint32_t)g);
            VC_STORE(x + k * W, vk);
            VC_STORE(x + (M - 1 - k) * W, vm);
        }
        VC_FN(vmerge_up)(x, M);
    }

    long long half_W = W >> 1;
    long long tile_elems = W * W;
    for (long long b = 0; b < B; b++) {
        VC_TY *base = x + b * tile_elems;
        for (int s = 0; s < log2_W; s++) {
            const VC_TY *src = (s & 1) ? tile : base;
            VC_TY *dst = (s & 1) ? base : tile;
            for (long long r = 0; r < half_W; r++) {
                VC_VEC a = VC_LOAD(src + r * W);
                VC_VEC c = VC_LOAD(src + (r + half_W) * W);
                VC_STORE(dst + (2 * r) * W, VC_ZIP1(a, c));
                VC_STORE(dst + (2 * r + 1) * W, VC_ZIP2(a, c));
            }
        }
        if (log2_W & 1) {
            for (long long r = 0; r < W; r++) {
                VC_STORE(base + r * W, VC_LOAD(tile + r * W));
            }
        }
    }

    if (B == W) {
        for (long long b = 0; b < W; b++) {
            for (long long c = b + 1; c < W; c++) {
                long long i0 = b * W + c;
                long long i1 = c * W + b;
                VC_VEC v0 = VC_LOAD(x + i0 * W);
                VC_VEC v1 = VC_LOAD(x + i1 * W);
                VC_STORE(x + i0 * W, v1);
                VC_STORE(x + i1 * W, v0);
            }
        }
    } else if (B > 1) {
        long long vis_words = (M + 63) >> 6;
        for (long long i = 0; i < vis_words; i++) vis[i] = 0ULL;
        for (long long start = 0; start < M; start++) {
            if ((vis[start >> 6] >> (start & 63)) & 1ULL) continue;
            long long next = (start & (W - 1)) * B + (start >> log2_W);
            vis[start >> 6] |= 1ULL << (start & 63);
            if (next == start) continue;
            VC_VEC val = VC_LOAD(x + start * W);
            while (next != start) {
                VC_VEC tmp_v = VC_LOAD(x + next * W);
                VC_STORE(x + next * W, val);
                val = tmp_v;
                vis[next >> 6] |= 1ULL << (next & 63);
                next = (next & (W - 1)) * B + (next >> log2_W);
            }
            VC_STORE(x + start * W, val);
        }
    }

    if (down) {
        for (long long i = 0; i < (M >> 1); i++) {
            VC_VEC a = VC_LOAD(x + i * W);
            VC_VEC b = VC_LOAD(x + (M - 1 - i) * W);
            VC_STORE(x + i * W, VC_REV(b));
            VC_STORE(x + (M - 1 - i) * W, VC_REV(a));
        }
    }

    ttsort_secure_zero(tile, (size_t)tile_elems * sizeof *tile);
}
#endif

static void VC_FN(V_pow2)(VC_TY *x, long long n, int down) {
    if (n <= 1) return;
    if (n == 2) { if (!down) VC_SCALAR_MM(&x[0], &x[1]); else VC_SCALAR_MM(&x[1], &x[0]); return; }
    long long W = VC_LANES;
    if (n <= W) { VC_FN(V_1vec)(x, n, down); return; }
    if (n == 2 * W) { VC_FN(V_2vec)(x, down); return; }
    if (n == 4 * W) { VC_FN(V_4vec)(x, down); return; }
    if (n >= VC_2ST4_MIN) {
        long long p = n >> 2;
        VC_FN(2stage_4)(x, p, down);
        for (int i = 0; i < 4; i++) VC_FN(V_pow2)(x + p * i, p, down);
        return;
    }
    long long p = n >> 3;
    if (!down) VC_FN(3stage_8_up)(x, p, p); else VC_FN(3stage_8_down)(x, p);
    for (int i = 0; i < 8; i++) VC_FN(V_pow2)(x + p * i, p, down);
}

static void VC_FN(sort_pow2)(VC_TY *x, long long n, int down) {
    if (n <= 1) return;
    if (n == 2) { if (!down) VC_SCALAR_MM(&x[0], &x[1]); else VC_SCALAR_MM(&x[1], &x[0]); return; }
    long long W = VC_LANES;
    if (n <= W) { VC_FN(sort_1vec)(x, n, down); return; }
    if (n == 2 * W) { VC_FN(sort_2vec)(x, down); return; }
    if (n == 4 * W) { VC_FN(sort_4vec)(x, down); return; }
#if TTSORT_MAX_STACK_BYTES >= 2048
    if (W >= 2 && W <= VC_MAX_W && n >= 8 * W && n >= W * W && n <= 4096 * W) {
        VC_FN(vpm_leaf)(x, n, down);
        return;
    }
#endif
    long long h = n >> 1;
    VC_FN(sort_pow2)(x, h, !down);
    VC_FN(sort_pow2)(x + h, h, down);
    VC_FN(V_pow2)(x, n, down);
}

static inline void VC_FN(pad_in)(VC_TY *buf, const VC_TY *x, long long n, long long cap) {
    VC_VEC inf = VC_SET1(VC_MAX_VAL);
    long long W = VC_LANES;
    long long i = 0;
    for (; i + W <= n; i += W) VC_STORE(buf + i, VC_LOAD(x + i));
    if (i < n) {
        long long rem = n - i;
        VC_VEC v = VC_TAIL_LOAD(x + i, rem);
        if (i + W <= cap) {
            VC_STORE(buf + i, v);
            i += W;
        } else {
            VC_TAIL_STORE(buf + i, cap - i, v);
            return;
        }
    }
    for (; i + W <= cap; i += W) VC_STORE(buf + i, inf);
    if (i < cap) VC_TAIL_STORE(buf + i, cap - i, inf);
}

static inline void VC_FN(pad_out)(VC_TY *x, const VC_TY *buf, long long n) {
    long long W = VC_LANES;
    long long i = 0;
    for (; i + W <= n; i += W) VC_STORE(x + i, VC_LOAD(buf + i));
    if (i < n) VC_TAIL_STORE(x + i, n - i, VC_TAIL_LOAD(buf + i, n - i));
}

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void VC_FN(sort_pad)(VC_TY *x, long long n, long long cap) {
    TTSORT_ALIGN64 VC_TY buf[VC_PAD_BUF];
    VC_FN(pad_in)(buf, x, n, cap);
    VC_FN(sort_pow2)(buf, cap, 0);
    VC_FN(pad_out)(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif

#define PUB_PFX           VC_PFX
#define PUB_B             VC_B
#define PUB_BITS          VC_BITS
#define PUB_VEC           VC_VEC
#define PUB_LANES         VC_LANES
#define PUB_LOAD          VC_LOAD
#define PUB_STORE         VC_STORE
#define PUB_SET1          VC_SET1
#define PUB_XOR           VC_XOR
#define PUB_FLOAT_FLIP    VC_FLOAT_FLIP
#define PUB_DOWN_POW2_MIN 2
#define PUB_Q_INIT        4
#define PUB_3Q2_MIN_Q     (4 * (long long)(VC_LANES))
#define PUB_3Q4_MIN_N     VC_3Q4_MIN_N
#define PUB_3Q4_MIN_Q     (8 * (long long)(VC_LANES))
#define PUB_SORT_POW2     VC_FN(sort_pow2)
#define PUB_V_POW2        VC_FN(V_pow2)
#define PUB_3STAGE_6_UP   VC_FN(3stage_6_up)
#define PUB_3STAGE_6_DOWN VC_FN(3stage_6_down)
#define PUB_V_SORT        VC_FN(V_sort)
#define PUB_REVERSE       VC_FN(reverse)
#include "ttsort_pub_sort.inc"

void VC_INT_SYM(VC_TY *x, long long n) {
    if (n <= 1) return;
    if (!(n & (n - 1))) { VC_FN(sort_pow2)(x, n, 0); return; }
    if (n <= 7) { VC_SORT_SMALL(x, n); return; }
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n < 16)                        { VC_FN(sort_pad)(x, n, 16); return; }
    if (n < 32)                        { VC_FN(sort_pad)(x, n, 32); return; }
    if (n >= VC_PAD_48_LO && n < 64)   { VC_FN(sort_pad)(x, n, 64); return; }
    if (n >= 97 && n < 128)            { VC_FN(sort_pad)(x, n, 128); return; }
    if (n >= 193 && n < 256)           { VC_FN(sort_pad)(x, n, 256); return; }
    if (n >= 385 && n < 512)           { VC_FN(sort_pad)(x, n, 512); return; }
#if VC_BITS == 32
    if (n >= 769 && n < 1024)          { VC_FN(sort_pad)(x, n, 1024); return; }
#endif
#endif
    VC_FN(sort_tail)(x, n);
}

#undef VC_CAT2
#undef VC_CAT
#undef VC_FN
#undef VC_PUB
#undef VC_TY
#undef VC_MAX_VAL
#undef VC_SCALAR_MM
#undef VC_SORT_SMALL
#undef VC_TILE_MAX
#undef VC_MAX_W
#undef VC_2ST4_MIN
#undef VC_PAD_BUF
#undef VC_PAD_48_LO
#undef VC_3Q4_MIN_N
#undef VC_INT_SYM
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
#undef PUB_3Q4_MIN_Q
#undef PUB_SORT_POW2
#undef PUB_V_POW2
#undef PUB_3STAGE_6_UP
#undef PUB_3STAGE_6_DOWN
#undef PUB_V_SORT
#undef PUB_REVERSE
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
