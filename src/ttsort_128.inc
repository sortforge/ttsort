/*
 * In-Place Constant-Time SIMD 128-bit Sort Template (uint128 / int128, up / down).
 *
 * Uses a single signed-signed (int64_t lo, int64_t hi) lexicographical sorting
 * core with vectorized involutive pre/post XOR masks. O(1) stack, zero malloc,
 * 100% SIMD for all N across AVX-512 (4 lanes), AVX2 (2 lanes), ARM64 NEON
 * (2 lanes), and portable C99.
 *
 * Required macros before #include:
 *   S128_PFX      - symbol prefix (avx512, avx2, neon, portable)
 *   S128_BACKEND  - 1 (portable), 2 (avx2), 3 (avx512), 4 (neon)
 */

#define S128_CAT2(a, b) a##_##b
#define S128_CAT(a, b)  S128_CAT2(a, b)
#define S128_FN(name)   S128_CAT(ttsort, S128_CAT(S128_PFX, name))

#if defined(__GNUC__) || defined(__clang__)
#define S128_AINLINE      static inline __attribute__((always_inline))
#define S128_NO_PBLEND(v) __asm__("" : "+x"(v))
#define S128_HIDE_COND(c) __asm__("" : "+r"(c))
#else
#define S128_AINLINE      static inline
#define S128_NO_PBLEND(v) ((void)(v))
#define S128_HIDE_COND(c) ((void)(c))
#endif

/* Vectorized involutive (lo_mask, hi_mask) XOR transform on n 128-bit elements. */
TTSORT_NOINLINE static void S128_FN(s128_xor)(int64_t *x, long long n,
                                              uint64_t lo_mask, uint64_t hi_mask) {
    long long i = 0;
#if S128_BACKEND == 3
    __m512i m = _mm512_set_epi64((int64_t)hi_mask, (int64_t)lo_mask,
                                 (int64_t)hi_mask, (int64_t)lo_mask,
                                 (int64_t)hi_mask, (int64_t)lo_mask,
                                 (int64_t)hi_mask, (int64_t)lo_mask);
    for (; i + 4 <= n; i += 4) {
        __m512i v = _mm512_loadu_si512((const void *)(x + 2 * i));
        _mm512_storeu_si512((void *)(x + 2 * i), _mm512_xor_si512(v, m));
    }
#elif S128_BACKEND == 2
    __m256i m = _mm256_set_epi64x((int64_t)hi_mask, (int64_t)lo_mask,
                                  (int64_t)hi_mask, (int64_t)lo_mask);
    for (; i + 2 <= n; i += 2) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(x + 2 * i));
        _mm256_storeu_si256((__m256i *)(x + 2 * i), _mm256_xor_si256(v, m));
    }
#elif S128_BACKEND == 4
    uint64x2_t m = vcombine_u64(vdup_n_u64(lo_mask), vdup_n_u64(hi_mask));
    for (; i < n; i++) {
        uint64_t *dst = (uint64_t *)(x + 2 * i);
        vst1q_u64(dst, veorq_u64(vld1q_u64(dst), m));
    }
#endif
    TTSORT_NOVEC
    for (; i < n; i++) {
        x[2 * i]     = (int64_t)((uint64_t)x[2 * i] ^ lo_mask);
        x[2 * i + 1] = (int64_t)((uint64_t)x[2 * i + 1] ^ hi_mask);
    }
}

/* Scalar power-of-2 bitonic merge on signed-signed (lo, hi) pairs. */
TTSORT_NOINLINE static void S128_FN(s128_v_pow2_scalar)(int64_t *x, long long n, int down) {
    for (long long d = n >> 1; d > 0; d >>= 1) {
        for (long long b = 0; b < n; b += d << 1) {
            for (long long i = 0; i < d; i++) {
                long long ia = 2 * (b + i);
                long long ib = 2 * (b + d + i);
                if (!down) ttsort_ct_minmax128_s(&x[ia], &x[ia + 1], &x[ib], &x[ib + 1]);
                else       ttsort_ct_minmax128_s(&x[ib], &x[ib + 1], &x[ia], &x[ia + 1]);
            }
        }
    }
}

/* Backend-specific 128-bit SIMD vector primitives and in-register bitonic networks. */

#if S128_BACKEND == 3
#define S128_LANES 4
#define S128_VEC   __m512i
#define S128_LD(p)    _mm512_loadu_si512((const void *)(p))
#define S128_ST(p, v) _mm512_storeu_si512((void *)(p), (v))

S128_AINLINE __mmask8 S128_FN(s128_gt_mask)(__m512i a, __m512i b) {
    __mmask8 gt = _mm512_cmpgt_epi64_mask(a, b);
    __mmask8 eq = _mm512_cmpeq_epi64_mask(a, b);
    __mmask8 hi_gt = (__mmask8)((gt >> 1) & 0x55u);
    __mmask8 hi_eq = (__mmask8)((eq >> 1) & 0x55u);
    __mmask8 lo_gt = (__mmask8)(gt & 0x55u);
    __mmask8 sw0 = (__mmask8)(hi_gt | (hi_eq & lo_gt));
    return (__mmask8)(sw0 | (sw0 << 1));
}

S128_AINLINE void S128_FN(s128_mm)(__m512i *a, __m512i *b) {
    __mmask8 sw = S128_FN(s128_gt_mask)(*a, *b);
    __m512i na = _mm512_mask_mov_epi64(*a, sw, *b);
    __m512i nb = _mm512_mask_mov_epi64(*b, sw, *a);
    *a = na;
    *b = nb;
}

S128_AINLINE void S128_FN(s128_lane_step)(__m512i *v, __m512i p, __mmask8 hi) {
    __mmask8 sw = (__mmask8)((S128_FN(s128_gt_mask)(*v, p) & ~hi) |
                             (S128_FN(s128_gt_mask)(p, *v) & hi));
    *v = _mm512_mask_mov_epi64(*v, sw, p);
}

/* 4-lane bitonic merge (2 stages: d = 2, 1). */
S128_AINLINE void S128_FN(s128_v_lane)(__m512i *v, int down) {
    __mmask8 f = down ? 0xFFu : 0x00u;
    S128_FN(s128_lane_step)(v, _mm512_shuffle_i64x2(*v, *v, 0x4E), (__mmask8)(0xF0u ^ f));
    S128_FN(s128_lane_step)(v, _mm512_shuffle_i64x2(*v, *v, 0xB1), (__mmask8)(0xCCu ^ f));
}

/* 4-lane bitonic sort (1 pre-merge stage + 2 v_lane stages = 3 stages). */
S128_AINLINE void S128_FN(s128_sort_lane)(__m512i *v, int down) {
    S128_FN(s128_lane_step)(v, _mm512_shuffle_i64x2(*v, *v, 0xB1), 0x3Cu);
    S128_FN(s128_v_lane)(v, down);
}

#elif S128_BACKEND == 2
#define S128_LANES 2
#define S128_VEC   __m256i
#define S128_LD(p)    _mm256_loadu_si256((const __m256i *)(p))
#define S128_ST(p, v) _mm256_storeu_si256((__m256i *)(p), (v))

S128_AINLINE __m256i S128_FN(s128_gt_mask)(__m256i a, __m256i b) {
    __m256i gt = _mm256_cmpgt_epi64(a, b);
    __m256i eq = _mm256_cmpeq_epi64(a, b);
    __m256i hi_gt = _mm256_shuffle_epi32(gt, 0xEE);
    __m256i hi_eq = _mm256_shuffle_epi32(eq, 0xEE);
    __m256i lo_gt = _mm256_shuffle_epi32(gt, 0x44);
    return _mm256_or_si256(hi_gt, _mm256_and_si256(hi_eq, lo_gt));
}

S128_AINLINE void S128_FN(s128_mm)(__m256i *a, __m256i *b) {
    __m256i m = S128_FN(s128_gt_mask)(*a, *b);
    __m256i d = _mm256_and_si256(_mm256_xor_si256(*a, *b), m);
    S128_NO_PBLEND(d);
    *a = _mm256_xor_si256(*a, d);
    *b = _mm256_xor_si256(*b, d);
}

/* 2-lane bitonic merge & sort (1 stage: d = 1), zero vpblendvb. */
S128_AINLINE void S128_FN(s128_v_lane)(__m256i *v, int down) {
    __m256i p = _mm256_permute2x128_si256(*v, *v, 0x01);
    __m256i hi = _mm256_xor_si256(_mm256_setr_epi64x(0, 0, -1, -1),
                                  _mm256_set1_epi64x(down ? -1LL : 0LL));
    __m256i sw = _mm256_or_si256(_mm256_andnot_si256(hi, S128_FN(s128_gt_mask)(*v, p)),
                                 _mm256_and_si256(hi, S128_FN(s128_gt_mask)(p, *v)));
    __m256i d = _mm256_and_si256(_mm256_xor_si256(*v, p), sw);
    S128_NO_PBLEND(d);
    *v = _mm256_xor_si256(*v, d);
}

S128_AINLINE void S128_FN(s128_sort_lane)(__m256i *v, int down) {
    S128_FN(s128_v_lane)(v, down);
}

#elif S128_BACKEND == 4
#define S128_LANES 2
#define S128_VEC   int64x2x2_t
#define S128_LD(p)    vld2q_s64((p))
#define S128_ST(p, v) vst2q_s64((p), (v))

S128_AINLINE uint64x2_t S128_FN(s128_gt_mask)(int64x2x2_t a, int64x2x2_t b) {
    uint64x2_t hi_gt = vcgtq_s64(a.val[1], b.val[1]);
    uint64x2_t hi_eq = vceqq_s64(a.val[1], b.val[1]);
    uint64x2_t lo_gt = vcgtq_s64(a.val[0], b.val[0]);
    return vorrq_u64(hi_gt, vandq_u64(hi_eq, lo_gt));
}

S128_AINLINE void S128_FN(s128_mm)(int64x2x2_t *a, int64x2x2_t *b) {
    uint64x2_t m = S128_FN(s128_gt_mask)(*a, *b);
    int64x2_t na0 = vbslq_s64(m, b->val[0], a->val[0]);
    int64x2_t nb0 = vbslq_s64(m, a->val[0], b->val[0]);
    int64x2_t na1 = vbslq_s64(m, b->val[1], a->val[1]);
    int64x2_t nb1 = vbslq_s64(m, a->val[1], b->val[1]);
    a->val[0] = na0; b->val[0] = nb0;
    a->val[1] = na1; b->val[1] = nb1;
}

/* 2-lane bitonic merge & sort (1 stage: d = 1). */
S128_AINLINE void S128_FN(s128_v_lane)(int64x2x2_t *v, int down) {
    static const uint64_t m1[2] = {0ULL, 0xFFFFFFFFFFFFFFFFULL};
    uint64x2_t hi = veorq_u64(vld1q_u64(m1),
                              vdupq_n_u64(down ? 0xFFFFFFFFFFFFFFFFULL : 0ULL));
    int64x2x2_t p;
    p.val[0] = vextq_s64(v->val[0], v->val[0], 1);
    p.val[1] = vextq_s64(v->val[1], v->val[1], 1);
    uint64x2_t sw = vbslq_u64(hi, S128_FN(s128_gt_mask)(p, *v),
                                  S128_FN(s128_gt_mask)(*v, p));
    v->val[0] = vbslq_s64(sw, p.val[0], v->val[0]);
    v->val[1] = vbslq_s64(sw, p.val[1], v->val[1]);
}

S128_AINLINE void S128_FN(s128_sort_lane)(int64x2x2_t *v, int down) {
    S128_FN(s128_v_lane)(v, down);
}

#else
#define S128_LANES 1
#endif

/* Power-of-2 bitonic merge, power-of-2 sort, and arbitrary-N merge/sort. */

#if S128_BACKEND == 1
TTSORT_NOINLINE static void S128_FN(s128_v_pow2)(int64_t *x, long long n, int down) {
    S128_FN(s128_v_pow2_scalar)(x, n, down);
}

TTSORT_NOINLINE static void S128_FN(s128_sort_pow2)(int64_t *x, long long n, int down) {
    for (long long len = 2; len <= n; len <<= 1) {
        long long bi = 0;
        for (long long b = 0; b < n; b += len, bi++) {
            S128_FN(s128_v_pow2)(x + 2 * b, len, (len == n) ? down : (int)(bi & 1LL));
        }
    }
}

TTSORT_NOINLINE static void S128_FN(s128_v_any)(int64_t *x, long long q, long long n) {
    while (n > 1) {
        if (n == (q << 1)) {
            S128_FN(s128_v_pow2)(x, n, 0);
            return;
        }
        long long d = n - q;
        for (long long i = 0; i < d; i++) {
            long long ia = 2 * i;
            long long ib = 2 * (q + i);
            ttsort_ct_minmax128_s(&x[ia], &x[ia + 1], &x[ib], &x[ib + 1]);
        }
        S128_FN(s128_v_pow2)(x, q, 0);
        x += 2 * q;
        n = d;
        while (q >= n && q > 1) q >>= 1;
    }
}
#else
TTSORT_NOINLINE static void S128_FN(s128_v_pow2)(int64_t *x, long long n, int down) {
    if (n <= 1) return;
    if (n < S128_LANES) {
        S128_FN(s128_v_pow2_scalar)(x, n, down);
        return;
    }
    long long len = n;
    while (len >= 4 * S128_LANES) {
        long long step = len >> 2;
        for (long long b = 0; b < n; b += len) {
            for (long long i = 0; i < step; i += S128_LANES) {
                S128_VEC v0 = S128_LD(x + 2 * (b + i));
                S128_VEC v1 = S128_LD(x + 2 * (b + step + i));
                S128_VEC v2 = S128_LD(x + 2 * (b + 2 * step + i));
                S128_VEC v3 = S128_LD(x + 2 * (b + 3 * step + i));
                int dn = down;
                S128_HIDE_COND(dn);
                if (!dn) {
                    S128_FN(s128_mm)(&v0, &v2); S128_FN(s128_mm)(&v1, &v3);
                    S128_FN(s128_mm)(&v0, &v1); S128_FN(s128_mm)(&v2, &v3);
                } else {
                    S128_FN(s128_mm)(&v2, &v0); S128_FN(s128_mm)(&v3, &v1);
                    S128_FN(s128_mm)(&v1, &v0); S128_FN(s128_mm)(&v3, &v2);
                }
                S128_ST(x + 2 * (b + i), v0);
                S128_ST(x + 2 * (b + step + i), v1);
                S128_ST(x + 2 * (b + 2 * step + i), v2);
                S128_ST(x + 2 * (b + 3 * step + i), v3);
            }
        }
        len >>= 2;
    }
    if (len == 2 * S128_LANES) {
        for (long long b = 0; b < n; b += 2 * S128_LANES) {
            S128_VEC v0 = S128_LD(x + 2 * b);
            S128_VEC v1 = S128_LD(x + 2 * (b + S128_LANES));
            int dn = down;
            S128_HIDE_COND(dn);
            if (!dn) S128_FN(s128_mm)(&v0, &v1);
            else     S128_FN(s128_mm)(&v1, &v0);
            S128_ST(x + 2 * b, v0);
            S128_ST(x + 2 * (b + S128_LANES), v1);
        }
    }
    for (long long b = 0; b < n; b += S128_LANES) {
        S128_VEC v0 = S128_LD(x + 2 * b);
        S128_FN(s128_v_lane)(&v0, down);
        S128_ST(x + 2 * b, v0);
    }
}

TTSORT_NOINLINE static void S128_FN(s128_sort_pow2)(int64_t *x, long long n, int down) {
    if (n <= 1) return;
    if (n < S128_LANES) {
        for (long long len = 2; len <= n; len <<= 1) {
            long long bi = 0;
            for (long long b = 0; b < n; b += len, bi++) {
                S128_FN(s128_v_pow2_scalar)(x + 2 * b, len, (len == n) ? down : (int)(bi & 1LL));
            }
        }
        return;
    }
    long long bi = 0;
    for (long long b = 0; b < n; b += S128_LANES, bi++) {
        S128_VEC v0 = S128_LD(x + 2 * b);
        S128_FN(s128_sort_lane)(&v0, (n == S128_LANES) ? down : (int)(bi & 1LL));
        S128_ST(x + 2 * b, v0);
    }
    for (long long len = 2 * S128_LANES; len <= n; len <<= 1) {
        long long bi2 = 0;
        for (long long b = 0; b < n; b += len, bi2++) {
            S128_FN(s128_v_pow2)(x + 2 * b, len, (len == n) ? down : (int)(bi2 & 1LL));
        }
    }
}

TTSORT_NOINLINE static void S128_FN(s128_v_any)(int64_t *x, long long q, long long n) {
    while (n > 1) {
        if (n == (q << 1)) {
            S128_FN(s128_v_pow2)(x, n, 0);
            return;
        }
        long long d = n - q;
        long long i = 0;
        for (; i + S128_LANES <= d; i += S128_LANES) {
            S128_VEC va = S128_LD(x + 2 * i);
            S128_VEC vb = S128_LD(x + 2 * (q + i));
            S128_FN(s128_mm)(&va, &vb);
            S128_ST(x + 2 * i, va);
            S128_ST(x + 2 * (q + i), vb);
        }
        for (; i < d; i++) {
            S128_HIDE_COND(i);
            long long ia = 2 * i;
            long long ib = 2 * (q + i);
            ttsort_ct_minmax128_s(&x[ia], &x[ia + 1], &x[ib], &x[ib + 1]);
        }
        S128_FN(s128_v_pow2)(x, q, 0);
        x += 2 * q;
        n = d;
        while (q >= n && q > 1) q >>= 1;
    }
}
#endif

static void S128_FN(s128_sort_any)(int64_t *x, long long n) {
    if (n <= 1) return;
    uint64_t rem = (uint64_t)n;
    long long suffix = 0;
    while (rem > 0) {
        long long size = (long long)(rem & (0ULL - rem));
        long long off = n - suffix - size;
        if (suffix == 0) {
            S128_FN(s128_sort_pow2)(x + 2 * off, size, 0);
        } else {
            S128_FN(s128_sort_pow2)(x + 2 * off, size, 1);
            S128_FN(s128_v_any)(x + 2 * off, size, size + suffix);
        }
        suffix += size;
        rem &= rem - 1ULL;
    }
}

/* Public backend entry points. */

void S128_FN(uint128)(ttsort_u128_t *x, long long n) {
    if (n <= 1) return;
    int64_t *p = (int64_t *)(void *)x;
    S128_FN(s128_xor)(p, n, 0x8000000000000000ULL, 0x8000000000000000ULL);
    S128_FN(s128_sort_any)(p, n);
    S128_FN(s128_xor)(p, n, 0x8000000000000000ULL, 0x8000000000000000ULL);
}

void S128_FN(uint128_down)(ttsort_u128_t *x, long long n) {
    if (n <= 1) return;
    int64_t *p = (int64_t *)(void *)x;
    S128_FN(s128_xor)(p, n, 0x7FFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL);
    S128_FN(s128_sort_any)(p, n);
    S128_FN(s128_xor)(p, n, 0x7FFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL);
}

void S128_FN(int128)(ttsort_i128_t *x, long long n) {
    if (n <= 1) return;
    int64_t *p = (int64_t *)(void *)x;
    S128_FN(s128_xor)(p, n, 0x8000000000000000ULL, 0ULL);
    S128_FN(s128_sort_any)(p, n);
    S128_FN(s128_xor)(p, n, 0x8000000000000000ULL, 0ULL);
}

void S128_FN(int128_down)(ttsort_i128_t *x, long long n) {
    if (n <= 1) return;
    int64_t *p = (int64_t *)(void *)x;
    S128_FN(s128_xor)(p, n, 0x7FFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    S128_FN(s128_sort_any)(p, n);
    S128_FN(s128_xor)(p, n, 0x7FFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
}

#undef S128_CAT2
#undef S128_CAT
#undef S128_FN
#undef S128_AINLINE
#undef S128_NO_PBLEND
#undef S128_HIDE_COND
#undef S128_LANES
#ifdef S128_VEC
#undef S128_VEC
#endif
#ifdef S128_LD
#undef S128_LD
#endif
#ifdef S128_ST
#undef S128_ST
#endif
#undef S128_PFX
#undef S128_BACKEND
