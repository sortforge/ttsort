/*
 * In-Place Constant-Time SIMD 16-bit Sort Template (int16 / uint16, up / down).
 *
 * O(1) stack, zero malloc, 100% SIMD for all N across AVX-512BW (32 lanes),
 * AVX2 (16 lanes), NEON / SSE4.2 / WASM128 (8 lanes), SVE / RVV (VLA), and portable C99.
 *
 * Required macros before #include:
 *   S16_PFX      - symbol prefix (avx512, avx2, neon, sse42, wasm128, sve, rvv, portable)
 *   S16_BACKEND  - 1 (portable), 2 (avx2), 3 (avx512), 4 (neon), 5 (sse42),
 *                  6 (wasm128), 7 (sve), 8 (rvv)
 */

#define S16_CAT2(a, b) a##_##b
#define S16_CAT(a, b)  S16_CAT2(a, b)
#define S16_FN(name)   S16_CAT(ttsort, S16_CAT(S16_PFX, name))

#if defined(__GNUC__) || defined(__clang__)
#define S16_AINLINE      static inline __attribute__((always_inline))
#define S16_NO_PBLEND(v) __asm__("" : "+x"(v))
#define S16_HIDE_COND(c) __asm__("" : "+r"(c))
#else
#define S16_AINLINE      static inline
#define S16_NO_PBLEND(v) ((void)(v))
#define S16_HIDE_COND(c) ((void)(c))
#endif

/* Vectorized involutive 16-bit XOR transform for domain/direction mapping. */
TTSORT_NOINLINE static void S16_FN(s16_xor_u16)(uint16_t *x, long long n, uint16_t mask) {
    long long i = 0;
#if S16_BACKEND == 3
    __m512i m = _mm512_set1_epi16((short)mask);
    for (; i + 32 <= n; i += 32) {
        __m512i v = _mm512_loadu_si512((const void *)(x + i));
        _mm512_storeu_si512((void *)(x + i), _mm512_xor_si512(v, m));
    }
#elif S16_BACKEND == 2
    __m256i m = _mm256_set1_epi16((short)mask);
    for (; i + 16 <= n; i += 16) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(x + i));
        _mm256_storeu_si256((__m256i *)(x + i), _mm256_xor_si256(v, m));
    }
#elif S16_BACKEND == 4
    uint16x8_t m = vdupq_n_u16(mask);
    for (; i + 8 <= n; i += 8) {
        vst1q_u16(x + i, veorq_u16(vld1q_u16(x + i), m));
    }
#elif S16_BACKEND == 5
    __m128i m = _mm_set1_epi16((short)mask);
    for (; i + 8 <= n; i += 8) {
        __m128i v = _mm_loadu_si128((const __m128i *)(x + i));
        _mm_storeu_si128((__m128i *)(x + i), _mm_xor_si128(v, m));
    }
#elif S16_BACKEND == 6
    v128_t m = wasm_i16x8_splat((int16_t)mask);
    for (; i + 8 <= n; i += 8) {
        wasm_v128_store(x + i, wasm_v128_xor(wasm_v128_load(x + i), m));
    }
#elif S16_BACKEND == 7
    svbool_t pg = svptrue_b16();
    long long w = (long long)svcnth();
    svuint16_t vm = svdup_n_u16(mask);
    for (; i + w <= n; i += w) {
        svst1_u16(pg, x + i, sveor_u16_x(pg, svld1_u16(pg, x + i), vm));
    }
#elif S16_BACKEND == 8
    size_t vl = __riscv_vsetvlmax_e16m1();
    long long w = (long long)vl;
    for (; i + w <= n; i += w) {
        vuint16m1_t v = __riscv_vle16_v_u16m1(x + i, vl);
        __riscv_vse16_v_u16m1(x + i, __riscv_vxor_vx_u16m1(v, mask, vl), vl);
    }
#endif
    TTSORT_NOVEC
    for (; i < n; i++) {
        x[i] = (uint16_t)(x[i] ^ mask);
    }
}

/* Scalar power-of-2 bitonic merge (used for portable backend and n < LANES). */
TTSORT_NOINLINE static void S16_FN(s16_v_pow2_scalar)(int16_t *x, long long n, int down) {
    for (long long d = n >> 1; d > 0; d >>= 1) {
        for (long long b = 0; b < n; b += d << 1) {
            for (long long i = 0; i < d; i++) {
                if (!down) ttsort_ct_minmax16(&x[b + i], &x[b + d + i]);
                else       ttsort_ct_minmax16(&x[b + d + i], &x[b + i]);
            }
        }
    }
}

/* Backend-specific SIMD vector primitives and in-register bitonic networks. */

#if S16_BACKEND == 3 || S16_BACKEND == 2
#if defined(__AVX2__)
S16_AINLINE __m256i S16_FN(s16_swap1_256)(__m256i v) {
    return _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(v, 0xB1), 0xB1);
}

/* 16-lane AVX2 bitonic merge (4 stages: d = 8, 4, 2, 1), zero vpblendvb. */
S16_AINLINE void S16_FN(s16_v_lane_256)(__m256i *v, int down) {
    __m256i x = *v;
    int dn = down;
    S16_HIDE_COND(dn);
    if (!dn) {
        __m256i p = _mm256_permute2x128_si256(x, x, 0x01);
        x = _mm256_blend_epi32(_mm256_min_epi16(x, p), _mm256_max_epi16(x, p), 0xF0);
        p = _mm256_shuffle_epi32(x, 0x4E);
        x = _mm256_blend_epi16(_mm256_min_epi16(x, p), _mm256_max_epi16(x, p), 0xF0);
        p = _mm256_shuffle_epi32(x, 0xB1);
        x = _mm256_blend_epi16(_mm256_min_epi16(x, p), _mm256_max_epi16(x, p), 0xCC);
        p = S16_FN(s16_swap1_256)(x);
        x = _mm256_blend_epi16(_mm256_min_epi16(x, p), _mm256_max_epi16(x, p), 0xAA);
    } else {
        __m256i p = _mm256_permute2x128_si256(x, x, 0x01);
        x = _mm256_blend_epi32(_mm256_max_epi16(x, p), _mm256_min_epi16(x, p), 0xF0);
        p = _mm256_shuffle_epi32(x, 0x4E);
        x = _mm256_blend_epi16(_mm256_max_epi16(x, p), _mm256_min_epi16(x, p), 0xF0);
        p = _mm256_shuffle_epi32(x, 0xB1);
        x = _mm256_blend_epi16(_mm256_max_epi16(x, p), _mm256_min_epi16(x, p), 0xCC);
        p = S16_FN(s16_swap1_256)(x);
        x = _mm256_blend_epi16(_mm256_max_epi16(x, p), _mm256_min_epi16(x, p), 0xAA);
    }
    *v = x;
}

/* 16-lane AVX2 bitonic sort (6 pre-merge stages + 4 v_lane stages = 10 stages), zero vpblendvb. */
S16_AINLINE void S16_FN(s16_sort_lane_256)(__m256i *v, int down) {
    __m256i x = *v;
    __m256i p, lo, mx, m, diff;
    p = S16_FN(s16_swap1_256)(x);
    x = _mm256_blend_epi16(_mm256_min_epi16(x, p), _mm256_max_epi16(x, p), 0x66);
    p = _mm256_shuffle_epi32(x, 0xB1);
    x = _mm256_blend_epi16(_mm256_min_epi16(x, p), _mm256_max_epi16(x, p), 0x3C);
    p = S16_FN(s16_swap1_256)(x);
    x = _mm256_blend_epi16(_mm256_min_epi16(x, p), _mm256_max_epi16(x, p), 0x5A);
    p = _mm256_shuffle_epi32(x, 0x4E);
    x = _mm256_blend_epi32(_mm256_min_epi16(x, p), _mm256_max_epi16(x, p), 0x3C);
    p = _mm256_shuffle_epi32(x, 0xB1);
    x = _mm256_blend_epi32(_mm256_min_epi16(x, p), _mm256_max_epi16(x, p), 0x5A);
    p = S16_FN(s16_swap1_256)(x);
    lo = _mm256_min_epi16(x, p);
    mx = _mm256_max_epi16(x, p);
    m = _mm256_setr_epi16(0, -1, 0, -1, 0, -1, 0, -1,
                          -1, 0, -1, 0, -1, 0, -1, 0);
    diff = _mm256_and_si256(_mm256_xor_si256(lo, mx), m);
    S16_NO_PBLEND(diff);
    x = _mm256_xor_si256(lo, diff);
    *v = x;
    S16_FN(s16_v_lane_256)(v, down);
}
#endif
#endif

#if S16_BACKEND == 3
#define S16_LANES 32
#define S16_VEC   __m512i
#define S16_LD(p)    _mm512_loadu_si512((const void *)(p))
#define S16_ST(p, v) _mm512_storeu_si512((void *)(p), (v))

S16_AINLINE void S16_FN(s16_mm)(__m512i *a, __m512i *b) {
    __m512i lo = _mm512_min_epi16(*a, *b);
    *b = _mm512_max_epi16(*a, *b);
    *a = lo;
}

S16_AINLINE void S16_FN(s16_lane_step)(__m512i *v, __m512i p, __mmask32 hi) {
    __m512i lo = _mm512_min_epi16(*v, p);
    __m512i mx = _mm512_max_epi16(*v, p);
    *v = _mm512_mask_mov_epi16(lo, hi, mx);
}

/* 32-lane bitonic merge (5 stages: d = 16, 8, 4, 2, 1). */
S16_AINLINE void S16_FN(s16_v_lane)(__m512i *v, int down) {
    __mmask32 f = down ? 0xFFFFFFFFu : 0x00000000u;
    S16_FN(s16_lane_step)(v, _mm512_shuffle_i64x2(*v, *v, 0x4E), (__mmask32)(0xFFFF0000u ^ f));
    S16_FN(s16_lane_step)(v, _mm512_shuffle_i64x2(*v, *v, 0xB1), (__mmask32)(0xFF00FF00u ^ f));
    S16_FN(s16_lane_step)(v, _mm512_shuffle_epi32(*v, (_MM_PERM_ENUM)0x4E), (__mmask32)(0xF0F0F0F0u ^ f));
    S16_FN(s16_lane_step)(v, _mm512_shuffle_epi32(*v, (_MM_PERM_ENUM)0xB1), (__mmask32)(0xCCCCCCCCu ^ f));
    S16_FN(s16_lane_step)(v, _mm512_rol_epi32(*v, 16), (__mmask32)(0xAAAAAAAAu ^ f));
}

/* 32-lane bitonic sort (10 pre-merge stages + 5 v_lane stages = 15 stages). */
S16_AINLINE void S16_FN(s16_sort_lane)(__m512i *v, int down) {
    /* s = 2: d = 1 */
    S16_FN(s16_lane_step)(v, _mm512_rol_epi32(*v, 16), 0x66666666u);
    /* s = 4: d = 2, 1 */
    S16_FN(s16_lane_step)(v, _mm512_shuffle_epi32(*v, (_MM_PERM_ENUM)0xB1), 0x3C3C3C3Cu);
    S16_FN(s16_lane_step)(v, _mm512_rol_epi32(*v, 16), 0x5A5A5A5Au);
    /* s = 8: d = 4, 2, 1 */
    S16_FN(s16_lane_step)(v, _mm512_shuffle_epi32(*v, (_MM_PERM_ENUM)0x4E), 0x0FF00FF0u);
    S16_FN(s16_lane_step)(v, _mm512_shuffle_epi32(*v, (_MM_PERM_ENUM)0xB1), 0x33CC33CCu);
    S16_FN(s16_lane_step)(v, _mm512_rol_epi32(*v, 16), 0x55AA55AAu);
    /* s = 16: d = 8, 4, 2, 1 */
    S16_FN(s16_lane_step)(v, _mm512_shuffle_i64x2(*v, *v, 0xB1), 0x00FFFF00u);
    S16_FN(s16_lane_step)(v, _mm512_shuffle_epi32(*v, (_MM_PERM_ENUM)0x4E), 0x0F0FF0F0u);
    S16_FN(s16_lane_step)(v, _mm512_shuffle_epi32(*v, (_MM_PERM_ENUM)0xB1), 0x3333CCCCu);
    S16_FN(s16_lane_step)(v, _mm512_rol_epi32(*v, 16), 0x5555AAAAu);
    /* s = 32: d = 16, 8, 4, 2, 1 */
    S16_FN(s16_v_lane)(v, down);
}

#elif S16_BACKEND == 2
#define S16_LANES 16
#define S16_VEC   __m256i
#define S16_LD(p)    _mm256_loadu_si256((const __m256i *)(p))
#define S16_ST(p, v) _mm256_storeu_si256((__m256i *)(p), (v))

S16_AINLINE void S16_FN(s16_mm)(__m256i *a, __m256i *b) {
    __m256i lo = _mm256_min_epi16(*a, *b);
    *b = _mm256_max_epi16(*a, *b);
    *a = lo;
}

S16_AINLINE void S16_FN(s16_v_lane)(__m256i *v, int down) {
    S16_FN(s16_v_lane_256)(v, down);
}

S16_AINLINE void S16_FN(s16_sort_lane)(__m256i *v, int down) {
    S16_FN(s16_sort_lane_256)(v, down);
}

#elif S16_BACKEND == 4
#define S16_LANES 8
#define S16_VEC   int16x8_t
#define S16_LD(p)    vld1q_s16((p))
#define S16_ST(p, v) vst1q_s16((p), (v))

S16_AINLINE void S16_FN(s16_mm)(int16x8_t *a, int16x8_t *b) {
    int16x8_t lo = vminq_s16(*a, *b);
    *b = vmaxq_s16(*a, *b);
    *a = lo;
}

S16_AINLINE void S16_FN(s16_lane_step)(int16x8_t *v, int16x8_t p, uint16x8_t hi) {
    int16x8_t lo = vminq_s16(*v, p);
    int16x8_t mx = vmaxq_s16(*v, p);
    *v = vbslq_s16(hi, mx, lo);
}

S16_AINLINE int16x8_t S16_FN(s16_swap2)(int16x8_t v) {
    return vreinterpretq_s16_s32(vrev64q_s32(vreinterpretq_s32_s16(v)));
}

/* 8-lane bitonic merge (3 stages: d = 4, 2, 1). */
S16_AINLINE void S16_FN(s16_v_lane)(int16x8_t *v, int down) {
    static const uint16_t m4[8] = {0u, 0u, 0u, 0u, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu};
    static const uint16_t m2[8] = {0u, 0u, 0xFFFFu, 0xFFFFu, 0u, 0u, 0xFFFFu, 0xFFFFu};
    static const uint16_t m1[8] = {0u, 0xFFFFu, 0u, 0xFFFFu, 0u, 0xFFFFu, 0u, 0xFFFFu};
    uint16x8_t f = vdupq_n_u16(down ? 0xFFFFu : 0u);
    S16_FN(s16_lane_step)(v, vextq_s16(*v, *v, 4), veorq_u16(vld1q_u16(m4), f));
    S16_FN(s16_lane_step)(v, S16_FN(s16_swap2)(*v), veorq_u16(vld1q_u16(m2), f));
    S16_FN(s16_lane_step)(v, vrev32q_s16(*v), veorq_u16(vld1q_u16(m1), f));
}

/* 8-lane bitonic sort (3 pre-merge stages + 3 v_lane stages = 6 stages). */
S16_AINLINE void S16_FN(s16_sort_lane)(int16x8_t *v, int down) {
    static const uint16_t m_s2_d1[8] = {0u, 0xFFFFu, 0xFFFFu, 0u, 0u, 0xFFFFu, 0xFFFFu, 0u};
    static const uint16_t m_s4_d2[8] = {0u, 0u, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0u, 0u};
    static const uint16_t m_s4_d1[8] = {0u, 0xFFFFu, 0u, 0xFFFFu, 0xFFFFu, 0u, 0xFFFFu, 0u};
    S16_FN(s16_lane_step)(v, vrev32q_s16(*v), vld1q_u16(m_s2_d1));
    S16_FN(s16_lane_step)(v, S16_FN(s16_swap2)(*v), vld1q_u16(m_s4_d2));
    S16_FN(s16_lane_step)(v, vrev32q_s16(*v), vld1q_u16(m_s4_d1));
    S16_FN(s16_v_lane)(v, down);
}

#elif S16_BACKEND == 5
#define S16_LANES 8
#define S16_VEC   __m128i
#define S16_LD(p)    _mm_loadu_si128((const __m128i *)(p))
#define S16_ST(p, v) _mm_storeu_si128((__m128i *)(p), (v))

S16_AINLINE void S16_FN(s16_mm)(__m128i *a, __m128i *b) {
    __m128i lo = _mm_min_epi16(*a, *b);
    *b = _mm_max_epi16(*a, *b);
    *a = lo;
}

S16_AINLINE __m128i S16_FN(s16_swap1)(__m128i v) {
    return _mm_shufflelo_epi16(_mm_shufflehi_epi16(v, 0xB1), 0xB1);
}

/* 8-lane bitonic merge (3 stages: d = 4, 2, 1), immediate pblendw only (zero pblendvb). */
S16_AINLINE void S16_FN(s16_v_lane)(__m128i *v, int down) {
    __m128i x = *v;
    int dn = down;
    S16_HIDE_COND(dn);
    if (!dn) {
        __m128i p = _mm_shuffle_epi32(x, 0x4E);
        x = _mm_blend_epi16(_mm_min_epi16(x, p), _mm_max_epi16(x, p), 0xF0);
        p = _mm_shuffle_epi32(x, 0xB1);
        x = _mm_blend_epi16(_mm_min_epi16(x, p), _mm_max_epi16(x, p), 0xCC);
        p = S16_FN(s16_swap1)(x);
        x = _mm_blend_epi16(_mm_min_epi16(x, p), _mm_max_epi16(x, p), 0xAA);
    } else {
        __m128i p = _mm_shuffle_epi32(x, 0x4E);
        x = _mm_blend_epi16(_mm_max_epi16(x, p), _mm_min_epi16(x, p), 0xF0);
        p = _mm_shuffle_epi32(x, 0xB1);
        x = _mm_blend_epi16(_mm_max_epi16(x, p), _mm_min_epi16(x, p), 0xCC);
        p = S16_FN(s16_swap1)(x);
        x = _mm_blend_epi16(_mm_max_epi16(x, p), _mm_min_epi16(x, p), 0xAA);
    }
    *v = x;
}

/* 8-lane bitonic sort (3 pre-merge stages + 3 v_lane stages = 6 stages), zero pblendvb. */
S16_AINLINE void S16_FN(s16_sort_lane)(__m128i *v, int down) {
    __m128i x = *v, p;
    p = S16_FN(s16_swap1)(x);
    x = _mm_blend_epi16(_mm_min_epi16(x, p), _mm_max_epi16(x, p), 0x66);
    p = _mm_shuffle_epi32(x, 0xB1);
    x = _mm_blend_epi16(_mm_min_epi16(x, p), _mm_max_epi16(x, p), 0x3C);
    p = S16_FN(s16_swap1)(x);
    x = _mm_blend_epi16(_mm_min_epi16(x, p), _mm_max_epi16(x, p), 0x5A);
    *v = x;
    S16_FN(s16_v_lane)(v, down);
}

#elif S16_BACKEND == 6
#define S16_LANES 8
#define S16_VEC   v128_t
#define S16_LD(p)    wasm_v128_load((p))
#define S16_ST(p, v) wasm_v128_store((p), (v))

S16_AINLINE void S16_FN(s16_mm)(v128_t *a, v128_t *b) {
    v128_t lo = wasm_i16x8_min(*a, *b);
    *b = wasm_i16x8_max(*a, *b);
    *a = lo;
}

/* 8-lane bitonic merge (3 stages: d = 4, 2, 1). */
S16_AINLINE void S16_FN(s16_v_lane)(v128_t *v, int down) {
    v128_t x = *v, p, lo, mx;
    if (!down) {
        p = wasm_i16x8_shuffle(x, x, 4, 5, 6, 7, 0, 1, 2, 3);
        lo = wasm_i16x8_min(x, p); mx = wasm_i16x8_max(x, p);
        x = wasm_i16x8_shuffle(lo, mx, 0, 1, 2, 3, 12, 13, 14, 15);
        p = wasm_i16x8_shuffle(x, x, 2, 3, 0, 1, 6, 7, 4, 5);
        lo = wasm_i16x8_min(x, p); mx = wasm_i16x8_max(x, p);
        x = wasm_i16x8_shuffle(lo, mx, 0, 1, 10, 11, 4, 5, 14, 15);
        p = wasm_i16x8_shuffle(x, x, 1, 0, 3, 2, 5, 4, 7, 6);
        lo = wasm_i16x8_min(x, p); mx = wasm_i16x8_max(x, p);
        x = wasm_i16x8_shuffle(lo, mx, 0, 9, 2, 11, 4, 13, 6, 15);
    } else {
        p = wasm_i16x8_shuffle(x, x, 4, 5, 6, 7, 0, 1, 2, 3);
        lo = wasm_i16x8_min(x, p); mx = wasm_i16x8_max(x, p);
        x = wasm_i16x8_shuffle(mx, lo, 0, 1, 2, 3, 12, 13, 14, 15);
        p = wasm_i16x8_shuffle(x, x, 2, 3, 0, 1, 6, 7, 4, 5);
        lo = wasm_i16x8_min(x, p); mx = wasm_i16x8_max(x, p);
        x = wasm_i16x8_shuffle(mx, lo, 0, 1, 10, 11, 4, 5, 14, 15);
        p = wasm_i16x8_shuffle(x, x, 1, 0, 3, 2, 5, 4, 7, 6);
        lo = wasm_i16x8_min(x, p); mx = wasm_i16x8_max(x, p);
        x = wasm_i16x8_shuffle(mx, lo, 0, 9, 2, 11, 4, 13, 6, 15);
    }
    *v = x;
}

/* 8-lane bitonic sort (3 pre-merge stages + 3 v_lane stages = 6 stages). */
S16_AINLINE void S16_FN(s16_sort_lane)(v128_t *v, int down) {
    v128_t x = *v, p, lo, mx;
    p = wasm_i16x8_shuffle(x, x, 1, 0, 3, 2, 5, 4, 7, 6);
    lo = wasm_i16x8_min(x, p); mx = wasm_i16x8_max(x, p);
    x = wasm_i16x8_shuffle(lo, mx, 0, 9, 10, 3, 4, 13, 14, 7);
    p = wasm_i16x8_shuffle(x, x, 2, 3, 0, 1, 6, 7, 4, 5);
    lo = wasm_i16x8_min(x, p); mx = wasm_i16x8_max(x, p);
    x = wasm_i16x8_shuffle(lo, mx, 0, 1, 10, 11, 12, 13, 6, 7);
    p = wasm_i16x8_shuffle(x, x, 1, 0, 3, 2, 5, 4, 7, 6);
    lo = wasm_i16x8_min(x, p); mx = wasm_i16x8_max(x, p);
    x = wasm_i16x8_shuffle(lo, mx, 0, 9, 2, 11, 12, 5, 14, 7);
    *v = x;
    S16_FN(s16_v_lane)(v, down);
}

#elif S16_BACKEND == 7
#define S16_LANES    ((long long)svcnth())
#define S16_VEC      svint16_t
#define S16_LD(p)    svld1_s16(svptrue_b16(), (p))
#define S16_ST(p, v) svst1_s16(svptrue_b16(), (p), (v))

S16_AINLINE void S16_FN(s16_mm)(svint16_t *a, svint16_t *b) {
    svbool_t pg = svptrue_b16();
    svint16_t lo = svmin_s16_x(pg, *a, *b);
    *b = svmax_s16_x(pg, *a, *b);
    *a = lo;
}

S16_AINLINE svint16_t S16_FN(s16_vla_stage)(svint16_t v, uint16_t d, uint16_t sz, int down) {
    svbool_t pg = svptrue_b16();
    svuint16_t idx = svindex_u16(0u, 1u);
    svint16_t p = svtbl_s16(v, sveor_n_u16_x(pg, idx, d));
    svint16_t lo = svmin_s16_x(pg, v, p);
    svint16_t hi = svmax_s16_x(pg, v, p);
    svbool_t is_hi = svcmpne_n_u16(pg, svand_n_u16_x(pg, idx, d), 0u);
    svbool_t dir = sz ? svcmpne_n_u16(pg, svand_n_u16_x(pg, idx, sz), 0u) : svpfalse_b();
    svbool_t take_hi = sveor_b_z(pg, is_hi, dir);
    if (down) take_hi = svnot_b_z(pg, take_hi);
    return svsel_s16(take_hi, hi, lo);
}

S16_AINLINE void S16_FN(s16_v_lane)(svint16_t *v, int down) {
    uint16_t w = (uint16_t)svcnth();
    svint16_t x = *v;
    for (uint16_t d = (uint16_t)(w >> 1); d > 0u; d >>= 1) {
        x = S16_FN(s16_vla_stage)(x, d, 0u, down);
    }
    *v = x;
}

S16_AINLINE void S16_FN(s16_sort_lane)(svint16_t *v, int down) {
    uint16_t w = (uint16_t)svcnth();
    svint16_t x = *v;
    for (uint16_t sz = 2u; sz < w; sz <<= 1) {
        for (uint16_t d = (uint16_t)(sz >> 1); d > 0u; d >>= 1) {
            x = S16_FN(s16_vla_stage)(x, d, sz, 0);
        }
    }
    *v = x;
    S16_FN(s16_v_lane)(v, down);
}

#elif S16_BACKEND == 8
#define S16_LANES    ((long long)__riscv_vsetvlmax_e16m1())
#define S16_VEC      vint16m1_t
#define S16_LD(p)    __riscv_vle16_v_i16m1((p), __riscv_vsetvlmax_e16m1())
#define S16_ST(p, v) __riscv_vse16_v_i16m1((p), (v), __riscv_vsetvlmax_e16m1())

S16_AINLINE void S16_FN(s16_mm)(vint16m1_t *a, vint16m1_t *b) {
    size_t vl = __riscv_vsetvlmax_e16m1();
    vint16m1_t lo = __riscv_vmin_vv_i16m1(*a, *b, vl);
    *b = __riscv_vmax_vv_i16m1(*a, *b, vl);
    *a = lo;
}

S16_AINLINE vint16m1_t S16_FN(s16_vla_stage)(vint16m1_t v, uint16_t d, uint16_t sz, int down) {
    size_t vl = __riscv_vsetvlmax_e16m1();
    vuint16m1_t idx = __riscv_vid_v_u16m1(vl);
    vint16m1_t p = __riscv_vrgather_vv_i16m1(v, __riscv_vxor_vx_u16m1(idx, d, vl), vl);
    vint16m1_t lo = __riscv_vmin_vv_i16m1(v, p, vl);
    vint16m1_t hi = __riscv_vmax_vv_i16m1(v, p, vl);
    vbool16_t is_hi = __riscv_vmsne_vx_u16m1_b16(__riscv_vand_vx_u16m1(idx, d, vl), 0u, vl);
    vbool16_t take_hi = sz
        ? __riscv_vmxor_mm_b16(is_hi,
            __riscv_vmsne_vx_u16m1_b16(__riscv_vand_vx_u16m1(idx, sz, vl), 0u, vl), vl)
        : is_hi;
    if (down) take_hi = __riscv_vmnot_m_b16(take_hi, vl);
    return __riscv_vmerge_vvm_i16m1(lo, hi, take_hi, vl);
}

S16_AINLINE void S16_FN(s16_v_lane)(vint16m1_t *v, int down) {
    uint16_t w = (uint16_t)__riscv_vsetvlmax_e16m1();
    vint16m1_t x = *v;
    for (uint16_t d = (uint16_t)(w >> 1); d > 0u; d >>= 1) {
        x = S16_FN(s16_vla_stage)(x, d, 0u, down);
    }
    *v = x;
}

S16_AINLINE void S16_FN(s16_sort_lane)(vint16m1_t *v, int down) {
    uint16_t w = (uint16_t)__riscv_vsetvlmax_e16m1();
    vint16m1_t x = *v;
    for (uint16_t sz = 2u; sz < w; sz <<= 1) {
        for (uint16_t d = (uint16_t)(sz >> 1); d > 0u; d >>= 1) {
            x = S16_FN(s16_vla_stage)(x, d, sz, 0);
        }
    }
    *v = x;
    S16_FN(s16_v_lane)(v, down);
}

#else
#define S16_LANES 1
#endif

/* Power-of-2 bitonic merge, power-of-2 sort, and arbitrary-N merge/sort. */

#if S16_BACKEND == 1
TTSORT_NOINLINE static void S16_FN(s16_v_pow2)(int16_t *x, long long n, int down) {
    S16_FN(s16_v_pow2_scalar)(x, n, down);
}

TTSORT_NOINLINE static void S16_FN(s16_sort_pow2)(int16_t *x, long long n, int down) {
    for (long long len = 2; len <= n; len <<= 1) {
        long long bi = 0;
        for (long long b = 0; b < n; b += len, bi++) {
            S16_FN(s16_v_pow2)(x + b, len, (len == n) ? down : (int)(bi & 1LL));
        }
    }
}

TTSORT_NOINLINE static void S16_FN(s16_v_any)(int16_t *x, long long q, long long n) {
    while (n > 1) {
        if (n == (q << 1)) {
            S16_FN(s16_v_pow2)(x, n, 0);
            return;
        }
        long long d = n - q;
        for (long long i = 0; i < d; i++) {
            ttsort_ct_minmax16(&x[i], &x[q + i]);
        }
        S16_FN(s16_v_pow2)(x, q, 0);
        x += q;
        n = d;
        while (q >= n && q > 1) q >>= 1;
    }
}
#else
TTSORT_NOINLINE static void S16_FN(s16_v_pow2)(int16_t *x, long long n, int down) {
    long long W = S16_LANES;
    if (n <= 1) return;
    if (n < W) {
        S16_FN(s16_v_pow2_scalar)(x, n, down);
        return;
    }
    long long len = n;
    while (len >= 4 * W) {
        long long p = len >> 2;
        for (long long b = 0; b < n; b += len) {
            for (long long i = 0; i < p; i += W) {
                S16_VEC v0 = S16_LD(x + b + i);
                S16_VEC v1 = S16_LD(x + b + p + i);
                S16_VEC v2 = S16_LD(x + b + 2 * p + i);
                S16_VEC v3 = S16_LD(x + b + 3 * p + i);
                int dn = down;
                S16_HIDE_COND(dn);
                if (!dn) {
                    S16_FN(s16_mm)(&v0, &v2); S16_FN(s16_mm)(&v1, &v3);
                    S16_FN(s16_mm)(&v0, &v1); S16_FN(s16_mm)(&v2, &v3);
                } else {
                    S16_FN(s16_mm)(&v2, &v0); S16_FN(s16_mm)(&v3, &v1);
                    S16_FN(s16_mm)(&v1, &v0); S16_FN(s16_mm)(&v3, &v2);
                }
                S16_ST(x + b + i, v0);
                S16_ST(x + b + p + i, v1);
                S16_ST(x + b + 2 * p + i, v2);
                S16_ST(x + b + 3 * p + i, v3);
            }
        }
        len >>= 2;
    }
    if (len == 2 * W) {
        for (long long b = 0; b < n; b += 2 * W) {
            S16_VEC v0 = S16_LD(x + b);
            S16_VEC v1 = S16_LD(x + b + W);
            int dn = down;
            S16_HIDE_COND(dn);
            if (!dn) S16_FN(s16_mm)(&v0, &v1);
            else     S16_FN(s16_mm)(&v1, &v0);
            S16_ST(x + b, v0);
            S16_ST(x + b + W, v1);
        }
    }
    for (long long b = 0; b < n; b += W) {
        S16_VEC v0 = S16_LD(x + b);
        S16_FN(s16_v_lane)(&v0, down);
        S16_ST(x + b, v0);
    }
}

#if (S16_BACKEND == 2 || S16_BACKEND == 3) && (!defined(TTSORT_NO_MALLOC) || TTSORT_MAX_STACK_BYTES >= 4096)
#define S16_HAS_VPM    1
#define S16_VPM_MM(a, b) S16_FN(s16_mm)(&(a), &(b))
#define VPM_PFX        S16_FN(vpm)
#define VPM_TY         int16_t
#define VPM_VEC        S16_VEC
#define VPM_LOAD       S16_LD
#define VPM_STORE      S16_ST
#define VPM_MM         S16_VPM_MM
#define VPM_REV(v)     (v)
#define VPM_LANES      S16_LANES
#define VPM_NO_REVERSE 1
#if S16_BACKEND == 3
#define VPM_REGS_32           1
#define VPM_ENABLE_BLOCKED_F4 1
#define S16_LOG2_LANES        5
#else
#define S16_LOG2_LANES        4
#endif
#include "ttsort_vpm.inc"

#if S16_BACKEND == 2
S16_AINLINE __m256i S16_FN(s16_rev4_256)(__m256i v) {
    return _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(v, 0x1B), 0x1B);
}
S16_AINLINE __m256i S16_FN(s16_bstep256_1)(__m256i v) {
    __m256i p = S16_FN(s16_swap1_256)(v);
    return _mm256_blend_epi16(_mm256_min_epi16(v, p), _mm256_max_epi16(v, p), 0xAA);
}
S16_AINLINE __m256i S16_FN(s16_bstep256_2)(__m256i v) {
    __m256i p = _mm256_shuffle_epi32(v, 0xB1);
    return S16_FN(s16_bstep256_1)(_mm256_blend_epi16(_mm256_min_epi16(v, p), _mm256_max_epi16(v, p), 0xCC));
}
S16_AINLINE __m256i S16_FN(s16_bstep256_4)(__m256i v) {
    __m256i p = _mm256_shuffle_epi32(v, 0x4E);
    return S16_FN(s16_bstep256_2)(_mm256_blend_epi16(_mm256_min_epi16(v, p), _mm256_max_epi16(v, p), 0xF0));
}
S16_AINLINE void S16_FN(s16_lane_r1)(__m256i *vk, __m256i *vm) {
    __m256i a = *vk, vp = S16_FN(s16_swap1_256)(*vm);
    __m256i lo = _mm256_min_epi16(a, vp), hi = _mm256_max_epi16(a, vp);
    *vk = _mm256_blend_epi16(lo, hi, 0xAA);
    *vm = S16_FN(s16_swap1_256)(_mm256_blend_epi16(hi, lo, 0xAA));
}
S16_AINLINE void S16_FN(s16_lane_r2)(__m256i *vk, __m256i *vm) {
    __m256i a = *vk, vp = S16_FN(s16_rev4_256)(*vm);
    __m256i lo = _mm256_min_epi16(a, vp), hi = _mm256_max_epi16(a, vp);
    *vk = S16_FN(s16_bstep256_1)(_mm256_blend_epi16(lo, hi, 0xCC));
    *vm = S16_FN(s16_bstep256_1)(S16_FN(s16_rev4_256)(_mm256_blend_epi16(hi, lo, 0xCC)));
}
S16_AINLINE void S16_FN(s16_lane_r4)(__m256i *vk, __m256i *vm) {
    const __m256i rev8_b = _mm256_setr_epi8(
        14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1, 14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1);
    __m256i a = *vk, vp = _mm256_shuffle_epi8(*vm, rev8_b);
    __m256i lo = _mm256_min_epi16(a, vp), hi = _mm256_max_epi16(a, vp);
    *vk = S16_FN(s16_bstep256_2)(_mm256_blend_epi16(lo, hi, 0xF0));
    *vm = S16_FN(s16_bstep256_2)(_mm256_shuffle_epi8(_mm256_blend_epi16(hi, lo, 0xF0), rev8_b));
}
S16_AINLINE void S16_FN(s16_lane_r8)(__m256i *vk, __m256i *vm) {
    const __m256i rev8_b = _mm256_setr_epi8(
        14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1, 14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1);
    __m256i a = *vk, vp = _mm256_shuffle_epi8(_mm256_permute2x128_si256(*vm, *vm, 0x01), rev8_b);
    __m256i lo = _mm256_min_epi16(a, vp), hi = _mm256_max_epi16(a, vp);
    __m256i nm_r = _mm256_permute2x128_si256(hi, lo, 0x30);
    *vk = S16_FN(s16_bstep256_4)(_mm256_permute2x128_si256(lo, hi, 0x30));
    *vm = S16_FN(s16_bstep256_4)(_mm256_shuffle_epi8(_mm256_permute2x128_si256(nm_r, nm_r, 0x01), rev8_b));
}
TTSORT_NOINLINE static void S16_FN(s16_vmerge8_transpose_out)(const int16_t *src, int16_t *out,
                                                              long long M_tot, long long rb, int down) {
    __m256i r0 = S16_LD(src + 0),  r1 = S16_LD(src + 16), r2 = S16_LD(src + 32),  r3 = S16_LD(src + 48);
    __m256i r4 = S16_LD(src + 64), r5 = S16_LD(src + 80), r6 = S16_LD(src + 96),  r7 = S16_LD(src + 112);
    TTSORT_VPM_MM8(S16_VPM_MM, r0, r1, r2, r3, r4, r5, r6, r7);
    __m256i t0 = _mm256_unpacklo_epi16(r0, r1), t1 = _mm256_unpackhi_epi16(r0, r1);
    __m256i t2 = _mm256_unpacklo_epi16(r2, r3), t3 = _mm256_unpackhi_epi16(r2, r3);
    __m256i t4 = _mm256_unpacklo_epi16(r4, r5), t5 = _mm256_unpackhi_epi16(r4, r5);
    __m256i t6 = _mm256_unpacklo_epi16(r6, r7), t7 = _mm256_unpackhi_epi16(r6, r7);
    __m256i u0 = _mm256_unpacklo_epi32(t0, t2), u1 = _mm256_unpackhi_epi32(t0, t2);
    __m256i u2 = _mm256_unpacklo_epi32(t1, t3), u3 = _mm256_unpackhi_epi32(t1, t3);
    __m256i u4 = _mm256_unpacklo_epi32(t4, t6), u5 = _mm256_unpackhi_epi32(t4, t6);
    __m256i u6 = _mm256_unpacklo_epi32(t5, t7), u7 = _mm256_unpackhi_epi32(t5, t7);
    r0 = _mm256_unpacklo_epi64(u0, u4); r1 = _mm256_unpackhi_epi64(u0, u4);
    r2 = _mm256_unpacklo_epi64(u1, u5); r3 = _mm256_unpackhi_epi64(u1, u5);
    r4 = _mm256_unpacklo_epi64(u2, u6); r5 = _mm256_unpackhi_epi64(u2, u6);
    r6 = _mm256_unpacklo_epi64(u3, u7); r7 = _mm256_unpackhi_epi64(u3, u7);
    if (!down) {
#define S16_ST_UP(j, rv) do { \
    _mm_storeu_si128((__m128i *)(out + (j) * M_tot + rb),       _mm256_castsi256_si128(rv)); \
    _mm_storeu_si128((__m128i *)(out + (8 + (j)) * M_tot + rb), _mm256_extracti128_si256((rv), 1)); \
} while (0)
        S16_ST_UP(0, r0); S16_ST_UP(1, r1); S16_ST_UP(2, r2); S16_ST_UP(3, r3);
        S16_ST_UP(4, r4); S16_ST_UP(5, r5); S16_ST_UP(6, r6); S16_ST_UP(7, r7);
#undef S16_ST_UP
    } else {
        const __m128i rev8 = _mm_setr_epi8(14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1);
        long long dr = M_tot - 8 - rb;
#define S16_ST_DN(j, rv) do { \
    _mm_storeu_si128((__m128i *)(out + (15 - (j)) * M_tot + dr), _mm_shuffle_epi8(_mm256_castsi256_si128(rv), rev8)); \
    _mm_storeu_si128((__m128i *)(out + (7 - (j)) * M_tot + dr),  _mm_shuffle_epi8(_mm256_extracti128_si256((rv), 1), rev8)); \
} while (0)
        S16_ST_DN(0, r0); S16_ST_DN(1, r1); S16_ST_DN(2, r2); S16_ST_DN(3, r3);
        S16_ST_DN(4, r4); S16_ST_DN(5, r5); S16_ST_DN(6, r6); S16_ST_DN(7, r7);
#undef S16_ST_DN
    }
}
#else /* S16_BACKEND == 3 */
S16_AINLINE __m512i S16_FN(s16_rev4_512)(__m512i v) {
    return _mm512_shufflelo_epi16(_mm512_shufflehi_epi16(v, 0x1B), 0x1B);
}
S16_AINLINE __m512i S16_FN(s16_bstep512_1)(__m512i v) {
    S16_FN(s16_lane_step)(&v, _mm512_rol_epi32(v, 16), 0xAAAAAAAAu);
    return v;
}
S16_AINLINE __m512i S16_FN(s16_bstep512_2)(__m512i v) {
    S16_FN(s16_lane_step)(&v, _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xB1), 0xCCCCCCCCu);
    return S16_FN(s16_bstep512_1)(v);
}
S16_AINLINE __m512i S16_FN(s16_bstep512_4)(__m512i v) {
    S16_FN(s16_lane_step)(&v, _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0x4E), 0xF0F0F0F0u);
    return S16_FN(s16_bstep512_2)(v);
}
S16_AINLINE __m512i S16_FN(s16_bstep512_8)(__m512i v) {
    S16_FN(s16_lane_step)(&v, _mm512_shuffle_i64x2(v, v, 0xB1), 0xFF00FF00u);
    return S16_FN(s16_bstep512_4)(v);
}
S16_AINLINE void S16_FN(s16_lane_r1)(__m512i *vk, __m512i *vm) {
    __m512i a = *vk, vp = _mm512_rol_epi32(*vm, 16);
    __m512i lo = _mm512_min_epi16(a, vp), hi = _mm512_max_epi16(a, vp);
    *vk = _mm512_mask_mov_epi16(lo, 0xAAAAAAAAu, hi);
    *vm = _mm512_rol_epi32(_mm512_mask_mov_epi16(hi, 0xAAAAAAAAu, lo), 16);
}
S16_AINLINE void S16_FN(s16_lane_r2)(__m512i *vk, __m512i *vm) {
    __m512i a = *vk, vp = S16_FN(s16_rev4_512)(*vm);
    __m512i lo = _mm512_min_epi16(a, vp), hi = _mm512_max_epi16(a, vp);
    *vk = S16_FN(s16_bstep512_1)(_mm512_mask_mov_epi16(lo, 0xCCCCCCCCu, hi));
    *vm = S16_FN(s16_bstep512_1)(S16_FN(s16_rev4_512)(_mm512_mask_mov_epi16(hi, 0xCCCCCCCCu, lo)));
}
S16_AINLINE void S16_FN(s16_lane_r4)(__m512i *vk, __m512i *vm) {
    const __m512i rev8_b = _mm512_broadcast_i32x4(_mm_setr_epi8(14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1));
    __m512i a = *vk, vp = _mm512_shuffle_epi8(*vm, rev8_b);
    __m512i lo = _mm512_min_epi16(a, vp), hi = _mm512_max_epi16(a, vp);
    *vk = S16_FN(s16_bstep512_2)(_mm512_mask_mov_epi16(lo, 0xF0F0F0F0u, hi));
    *vm = S16_FN(s16_bstep512_2)(_mm512_shuffle_epi8(_mm512_mask_mov_epi16(hi, 0xF0F0F0F0u, lo), rev8_b));
}
S16_AINLINE void S16_FN(s16_lane_r8)(__m512i *vk, __m512i *vm) {
    const __m512i p8 = _mm512_setr_epi32(
        0x000e000f, 0x000c000d, 0x000a000b, 0x00080009, 0x00060007, 0x00040005, 0x00020003, 0x00000001,
        0x001e001f, 0x001c001d, 0x001a001b, 0x00180019, 0x00160017, 0x00140015, 0x00120013, 0x00100011);
    __m512i a = *vk, vp = _mm512_permutexvar_epi16(p8, *vm);
    __m512i lo = _mm512_min_epi16(a, vp), hi = _mm512_max_epi16(a, vp);
    *vk = S16_FN(s16_bstep512_4)(_mm512_mask_mov_epi16(lo, 0xFF00FF00u, hi));
    *vm = S16_FN(s16_bstep512_4)(_mm512_permutexvar_epi16(p8, _mm512_mask_mov_epi16(hi, 0xFF00FF00u, lo)));
}
S16_AINLINE void S16_FN(s16_lane_r16)(__m512i *vk, __m512i *vm) {
    const __m512i p16 = _mm512_setr_epi32(
        0x001e001f, 0x001c001d, 0x001a001b, 0x00180019, 0x00160017, 0x00140015, 0x00120013, 0x00100011,
        0x000e000f, 0x000c000d, 0x000a000b, 0x00080009, 0x00060007, 0x00040005, 0x00020003, 0x00000001);
    __m512i a = *vk, vp = _mm512_permutexvar_epi16(p16, *vm);
    __m512i lo = _mm512_min_epi16(a, vp), hi = _mm512_max_epi16(a, vp);
    *vk = S16_FN(s16_bstep512_8)(_mm512_mask_mov_epi16(lo, 0xFFFF0000u, hi));
    *vm = S16_FN(s16_bstep512_8)(_mm512_permutexvar_epi16(p16, _mm512_mask_mov_epi16(hi, 0xFFFF0000u, lo)));
}
TTSORT_NOINLINE static void S16_FN(s16_vmerge8_transpose_out)(const int16_t *src, int16_t *out,
                                                              long long M_tot, long long rb, int down) {
    __m512i r0 = S16_LD(src + 0),   r1 = S16_LD(src + 32),  r2 = S16_LD(src + 64),  r3 = S16_LD(src + 96);
    __m512i r4 = S16_LD(src + 128), r5 = S16_LD(src + 160), r6 = S16_LD(src + 192), r7 = S16_LD(src + 224);
    TTSORT_VPM_MM8(S16_VPM_MM, r0, r1, r2, r3, r4, r5, r6, r7);
    __m512i t0 = _mm512_unpacklo_epi16(r0, r1), t1 = _mm512_unpackhi_epi16(r0, r1);
    __m512i t2 = _mm512_unpacklo_epi16(r2, r3), t3 = _mm512_unpackhi_epi16(r2, r3);
    __m512i t4 = _mm512_unpacklo_epi16(r4, r5), t5 = _mm512_unpackhi_epi16(r4, r5);
    __m512i t6 = _mm512_unpacklo_epi16(r6, r7), t7 = _mm512_unpackhi_epi16(r6, r7);
    __m512i u0 = _mm512_unpacklo_epi32(t0, t2), u1 = _mm512_unpackhi_epi32(t0, t2);
    __m512i u2 = _mm512_unpacklo_epi32(t1, t3), u3 = _mm512_unpackhi_epi32(t1, t3);
    __m512i u4 = _mm512_unpacklo_epi32(t4, t6), u5 = _mm512_unpackhi_epi32(t4, t6);
    __m512i u6 = _mm512_unpacklo_epi32(t5, t7), u7 = _mm512_unpackhi_epi32(t5, t7);
    r0 = _mm512_unpacklo_epi64(u0, u4); r1 = _mm512_unpackhi_epi64(u0, u4);
    r2 = _mm512_unpacklo_epi64(u1, u5); r3 = _mm512_unpackhi_epi64(u1, u5);
    r4 = _mm512_unpacklo_epi64(u2, u6); r5 = _mm512_unpackhi_epi64(u2, u6);
    r6 = _mm512_unpacklo_epi64(u3, u7); r7 = _mm512_unpackhi_epi64(u3, u7);
    if (!down) {
#define S16_ST_UP(j, rv) do { \
    _mm_storeu_si128((__m128i *)(out + (0 + (j)) * M_tot + rb),  _mm512_castsi512_si128(rv)); \
    _mm_storeu_si128((__m128i *)(out + (8 + (j)) * M_tot + rb),  _mm512_extracti32x4_epi32((rv), 1)); \
    _mm_storeu_si128((__m128i *)(out + (16 + (j)) * M_tot + rb), _mm512_extracti32x4_epi32((rv), 2)); \
    _mm_storeu_si128((__m128i *)(out + (24 + (j)) * M_tot + rb), _mm512_extracti32x4_epi32((rv), 3)); \
} while (0)
        S16_ST_UP(0, r0); S16_ST_UP(1, r1); S16_ST_UP(2, r2); S16_ST_UP(3, r3);
        S16_ST_UP(4, r4); S16_ST_UP(5, r5); S16_ST_UP(6, r6); S16_ST_UP(7, r7);
#undef S16_ST_UP
    } else {
        const __m128i rev8 = _mm_setr_epi8(14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1);
        long long dr = M_tot - 8 - rb;
#define S16_ST_DN(j, rv) do { \
    _mm_storeu_si128((__m128i *)(out + (31 - (j)) * M_tot + dr), _mm_shuffle_epi8(_mm512_castsi512_si128(rv), rev8)); \
    _mm_storeu_si128((__m128i *)(out + (23 - (j)) * M_tot + dr), _mm_shuffle_epi8(_mm512_extracti32x4_epi32((rv), 1), rev8)); \
    _mm_storeu_si128((__m128i *)(out + (15 - (j)) * M_tot + dr), _mm_shuffle_epi8(_mm512_extracti32x4_epi32((rv), 2), rev8)); \
    _mm_storeu_si128((__m128i *)(out + (7 - (j)) * M_tot + dr),  _mm_shuffle_epi8(_mm512_extracti32x4_epi32((rv), 3), rev8)); \
} while (0)
        S16_ST_DN(0, r0); S16_ST_DN(1, r1); S16_ST_DN(2, r2); S16_ST_DN(3, r3);
        S16_ST_DN(4, r4); S16_ST_DN(5, r5); S16_ST_DN(6, r6); S16_ST_DN(7, r7);
#undef S16_ST_DN
    }
}
#endif

static void S16_FN(s16_vmerge_transpose)(int16_t *tmp, int16_t *out, long long M,
                                         long long M_tot, long long rb, int down) {
    if (M == 8) { S16_FN(s16_vmerge8_transpose_out)(tmp, out, M_tot, rb, down); return; }
    long long s8 = 8 * (long long)(S16_LANES);
    if (M == 16) {
        for (long long i = 0; i < s8; i += S16_LANES) {
            S16_VEC a = S16_LD(tmp + i), b = S16_LD(tmp + s8 + i);
            S16_VPM_MM(a, b);
            S16_ST(tmp + i, a); S16_ST(tmp + s8 + i, b);
        }
        S16_FN(s16_vmerge8_transpose_out)(tmp, out, M_tot, rb, down);
        S16_FN(s16_vmerge8_transpose_out)(tmp + s8, out, M_tot, rb + 8, down);
        return;
    }
    if (M == 32) {
        for (long long i = 0; i < s8; i += S16_LANES) {
            S16_VEC a0 = S16_LD(tmp + i),          a1 = S16_LD(tmp + s8 + i);
            S16_VEC a2 = S16_LD(tmp + 2 * s8 + i), a3 = S16_LD(tmp + 3 * s8 + i);
            TTSORT_VPM_MM4(S16_VPM_MM, a0, a1, a2, a3);
            S16_ST(tmp + i, a0);          S16_ST(tmp + s8 + i, a1);
            S16_ST(tmp + 2 * s8 + i, a2); S16_ST(tmp + 3 * s8 + i, a3);
        }
        for (int i = 0; i < 4; i++) S16_FN(s16_vmerge8_transpose_out)(tmp + s8 * i, out, M_tot, rb + 8 * i, down);
        return;
    }
    long long P = M >> 3, p = P * S16_LANES;
    for (long long i = 0; i < p; i += S16_LANES) {
        S16_VEC x0 = S16_LD(tmp + i),         x1 = S16_LD(tmp + p + i);
        S16_VEC x2 = S16_LD(tmp + 2 * p + i), x3 = S16_LD(tmp + 3 * p + i);
        S16_VEC x4 = S16_LD(tmp + 4 * p + i), x5 = S16_LD(tmp + 5 * p + i);
        S16_VEC x6 = S16_LD(tmp + 6 * p + i), x7 = S16_LD(tmp + 7 * p + i);
        TTSORT_VPM_MM8(S16_VPM_MM, x0, x1, x2, x3, x4, x5, x6, x7);
        S16_ST(tmp + i, x0);         S16_ST(tmp + p + i, x1);
        S16_ST(tmp + 2 * p + i, x2); S16_ST(tmp + 3 * p + i, x3);
        S16_ST(tmp + 4 * p + i, x4); S16_ST(tmp + 5 * p + i, x5);
        S16_ST(tmp + 6 * p + i, x6); S16_ST(tmp + 7 * p + i, x7);
    }
    for (int i = 0; i < 8; i++) S16_FN(s16_vmerge_transpose)(tmp + p * i, out, P, M_tot, rb + P * i, down);
}

#define S16_R1(a, b) S16_FN(s16_lane_r1)(&(a), &(b))
#define S16_R2(a, b) S16_FN(s16_lane_r2)(&(a), &(b))
#define S16_R4(a, b) S16_FN(s16_lane_r4)(&(a), &(b))
#define S16_R8(a, b) S16_FN(s16_lane_r8)(&(a), &(b))
TTSORT_DEF_VPM_R_1ST2(S16_FN(s16_r1_1st2), int16_t, S16_VEC, S16_LANES, S16_LD, S16_ST, S16_VPM_MM, S16_R1)
TTSORT_DEF_VPM_R_1ST2(S16_FN(s16_r2_1st2), int16_t, S16_VEC, S16_LANES, S16_LD, S16_ST, S16_VPM_MM, S16_R2)
TTSORT_DEF_VPM_R_1ST2(S16_FN(s16_r4_1st2), int16_t, S16_VEC, S16_LANES, S16_LD, S16_ST, S16_VPM_MM, S16_R4)
TTSORT_DEF_VPM_R_1ST2(S16_FN(s16_r8_1st2), int16_t, S16_VEC, S16_LANES, S16_LD, S16_ST, S16_VPM_MM, S16_R8)
TTSORT_DEF_VPM_R_2ST4(S16_FN(s16_r1_2st4), int16_t, S16_VEC, S16_LANES, S16_LD, S16_ST, S16_VPM_MM, S16_R1)
TTSORT_DEF_VPM_R_2ST4(S16_FN(s16_r2_2st4), int16_t, S16_VEC, S16_LANES, S16_LD, S16_ST, S16_VPM_MM, S16_R2)
TTSORT_DEF_VPM_R_2ST4(S16_FN(s16_r4_2st4), int16_t, S16_VEC, S16_LANES, S16_LD, S16_ST, S16_VPM_MM, S16_R4)
TTSORT_DEF_VPM_R_2ST4(S16_FN(s16_r8_2st4), int16_t, S16_VEC, S16_LANES, S16_LD, S16_ST, S16_VPM_MM, S16_R8)
#if S16_BACKEND == 3
#define S16_R16(a, b) S16_FN(s16_lane_r16)(&(a), &(b))
TTSORT_DEF_VPM_R_1ST2(S16_FN(s16_r16_1st2), int16_t, S16_VEC, S16_LANES, S16_LD, S16_ST, S16_VPM_MM, S16_R16)
TTSORT_DEF_VPM_R_2ST4(S16_FN(s16_r16_2st4), int16_t, S16_VEC, S16_LANES, S16_LD, S16_ST, S16_VPM_MM, S16_R16)
#endif

TTSORT_NOINLINE static void S16_FN(s16_vpm_finish_buf)(int16_t *x, int16_t *tmp, long long M, int down) {
    S16_FN(vpm_vpm_vsort)(x, M);
#if S16_BACKEND == 3
    if (M == 8) {
#define S16_R8_LOOP(dst, LFN) do { \
    for (int k = 0; k < 4; k++) { \
        S16_VEC vk = S16_LD(x + S16_LANES * k), vm = S16_LD(x + S16_LANES * (7 - k)); \
        LFN(&vk, &vm); \
        S16_ST((dst) + S16_LANES * k, vk); S16_ST((dst) + S16_LANES * (7 - k), vm); \
    } \
} while (0)
        S16_R8_LOOP(x,   S16_FN(s16_lane_r1));  S16_FN(vpm_vmerge_8)(x);
        S16_R8_LOOP(x,   S16_FN(s16_lane_r2));  S16_FN(vpm_vmerge_8)(x);
        S16_R8_LOOP(x,   S16_FN(s16_lane_r4));  S16_FN(vpm_vmerge_8)(x);
        S16_R8_LOOP(x,   S16_FN(s16_lane_r8));  S16_FN(vpm_vmerge_8)(x);
        S16_R8_LOOP(tmp, S16_FN(s16_lane_r16));
#undef S16_R8_LOOP
        S16_FN(s16_vmerge8_transpose_out)(tmp, x, 8, 0, down);
        return;
    }
#endif
    if (M == 16) {
        long long h = 8 * (long long)(S16_LANES);
        S16_FN(s16_r1_1st2)(x, x, 16); S16_FN(vpm_vmerge_8)(x); S16_FN(vpm_vmerge_8)(x + h);
        S16_FN(s16_r2_1st2)(x, x, 16); S16_FN(vpm_vmerge_8)(x); S16_FN(vpm_vmerge_8)(x + h);
        S16_FN(s16_r4_1st2)(x, x, 16); S16_FN(vpm_vmerge_8)(x); S16_FN(vpm_vmerge_8)(x + h);
#if S16_BACKEND == 3
        S16_FN(s16_r8_1st2)(x, x, 16); S16_FN(vpm_vmerge_8)(x); S16_FN(vpm_vmerge_8)(x + h);
        S16_FN(s16_r16_1st2)(x, tmp, 16);
#else
        S16_FN(s16_r8_1st2)(x, tmp, 16);
#endif
        S16_FN(s16_vmerge8_transpose_out)(tmp,     x, 16, 0, down);
        S16_FN(s16_vmerge8_transpose_out)(tmp + h, x, 16, 8, down);
        return;
    }
    long long Q = M >> 2, q = Q * (long long)(S16_LANES);
    S16_FN(s16_r1_2st4)(x, x, M); for (int i = 0; i < 4; i++) S16_FN(vpm_vmerge_up)(x + i * q, Q);
    S16_FN(s16_r2_2st4)(x, x, M); for (int i = 0; i < 4; i++) S16_FN(vpm_vmerge_up)(x + i * q, Q);
    S16_FN(s16_r4_2st4)(x, x, M); for (int i = 0; i < 4; i++) S16_FN(vpm_vmerge_up)(x + i * q, Q);
#if S16_BACKEND == 3
    S16_FN(s16_r8_2st4)(x, x, M); for (int i = 0; i < 4; i++) S16_FN(vpm_vmerge_up)(x + i * q, Q);
    S16_FN(s16_r16_2st4)(x, tmp, M);
#else
    S16_FN(s16_r8_2st4)(x, tmp, M);
#endif
    for (int i = 0; i < 4; i++) S16_FN(s16_vmerge_transpose)(tmp + i * q, x, Q, M, i * Q, down);
}

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void S16_FN(s16_vpm_leaf_small)(int16_t *x, long long n, int down) {
    TTSORT_ALIGN64 int16_t tmp[2048];
    S16_FN(s16_vpm_finish_buf)(x, tmp, n >> S16_LOG2_LANES, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void S16_FN(s16_vpm_leaf_l1)(int16_t *x, long long n, int down) {
    TTSORT_ALIGN64 int16_t tmp[16384];
    S16_FN(s16_vpm_finish_buf)(x, tmp, n >> S16_LOG2_LANES, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#ifndef TTSORT_NO_MALLOC
TTSORT_NOINLINE static int S16_FN(s16_vpm_leaf_l2)(int16_t *x, long long n, int down) {
    int16_t *tmp = (int16_t *)ttsort_alloc(n, sizeof(int16_t));
    if (!tmp) return 0;
    S16_FN(s16_vpm_finish_buf)(x, tmp, n >> S16_LOG2_LANES, down);
    ttsort_free_zero(tmp, (size_t)n * sizeof(int16_t));
    return 1;
}
#endif

static int S16_FN(s16_vpm_sort_pow2)(int16_t *x, long long n, int down) {
    if (n < 256) return 0;
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n <= 2048) { S16_FN(s16_vpm_leaf_small)(x, n, down); return 1; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 16384) { S16_FN(s16_vpm_leaf_l1)(x, n, down); return 1; }
#endif
#ifndef TTSORT_NO_MALLOC
    if (n <= 524288) return S16_FN(s16_vpm_leaf_l2)(x, n, down);
#endif
    return 0;
}
#endif /* (AVX2 || AVX-512) && (!NO_MALLOC || MAX_STACK >= 4096) */

TTSORT_NOINLINE static void S16_FN(s16_sort_pow2)(int16_t *x, long long n, int down) {
    long long W = S16_LANES;
    if (n <= 1) return;
#ifdef S16_HAS_VPM
    if (S16_FN(s16_vpm_sort_pow2)(x, n, down)) return;
#endif
    if (n < W) {
#if S16_BACKEND == 3 && defined(__AVX2__)
        if (n == 16) {
            __m256i v0 = _mm256_loadu_si256((const __m256i *)x);
            S16_FN(s16_sort_lane_256)(&v0, down);
            _mm256_storeu_si256((__m256i *)x, v0);
            return;
        }
#endif
        for (long long len = 2; len <= n; len <<= 1) {
            long long bi = 0;
            for (long long b = 0; b < n; b += len, bi++) {
                S16_FN(s16_v_pow2_scalar)(x + b, len, (len == n) ? down : (int)(bi & 1LL));
            }
        }
        return;
    }
    long long bi = 0;
    for (long long b = 0; b < n; b += W, bi++) {
        S16_VEC v0 = S16_LD(x + b);
        S16_FN(s16_sort_lane)(&v0, (n == W) ? down : (int)(bi & 1LL));
        S16_ST(x + b, v0);
    }
    for (long long len = 2 * W; len <= n; len <<= 1) {
        long long bi2 = 0;
        for (long long b = 0; b < n; b += len, bi2++) {
            S16_FN(s16_v_pow2)(x + b, len, (len == n) ? down : (int)(bi2 & 1LL));
        }
    }
}

TTSORT_NOINLINE static void S16_FN(s16_v_any)(int16_t *x, long long q, long long n) {
    long long W = S16_LANES;
    while (n > 1) {
        if (n == (q << 1)) {
            S16_FN(s16_v_pow2)(x, n, 0);
            return;
        }
        long long d = n - q;
        long long i = 0;
        for (; i + W <= d; i += W) {
            S16_VEC va = S16_LD(x + i);
            S16_VEC vb = S16_LD(x + q + i);
            S16_FN(s16_mm)(&va, &vb);
            S16_ST(x + i, va);
            S16_ST(x + q + i, vb);
        }
        for (; i < d; i++) {
            S16_HIDE_COND(i);
            ttsort_ct_minmax16(&x[i], &x[q + i]);
        }
        S16_FN(s16_v_pow2)(x, q, 0);
        x += q;
        n = d;
        while (q >= n && q > 1) q >>= 1;
    }
}
#endif

static void S16_FN(s16_sort_any)(int16_t *x, long long n) {
    if (n <= 1) return;
    uint64_t rem = (uint64_t)n;
    long long suffix = 0;
    while (rem > 0) {
        long long size = (long long)(rem & (0ULL - rem));
        long long off = n - suffix - size;
        if (suffix == 0) {
            S16_FN(s16_sort_pow2)(x + off, size, 0);
        } else {
            S16_FN(s16_sort_pow2)(x + off, size, 1);
            S16_FN(s16_v_any)(x + off, size, size + suffix);
        }
        suffix += size;
        rem &= rem - 1ULL;
    }
}

/* Public backend entry points. */

void S16_FN(int16)(int16_t *x, long long n) {
    S16_FN(s16_sort_any)(x, n);
}

void S16_FN(int16_down)(int16_t *x, long long n) {
    if (n <= 1) return;
    S16_FN(s16_xor_u16)((uint16_t *)x, n, 0xFFFFu);
    S16_FN(s16_sort_any)(x, n);
    S16_FN(s16_xor_u16)((uint16_t *)x, n, 0xFFFFu);
}

void S16_FN(uint16)(uint16_t *x, long long n) {
    if (n <= 1) return;
    S16_FN(s16_xor_u16)(x, n, 0x8000u);
    S16_FN(s16_sort_any)((int16_t *)x, n);
    S16_FN(s16_xor_u16)(x, n, 0x8000u);
}

void S16_FN(uint16_down)(uint16_t *x, long long n) {
    if (n <= 1) return;
    S16_FN(s16_xor_u16)(x, n, 0x7FFFu);
    S16_FN(s16_sort_any)((int16_t *)x, n);
    S16_FN(s16_xor_u16)(x, n, 0x7FFFu);
}

#undef S16_CAT2
#undef S16_CAT
#undef S16_FN
#undef S16_AINLINE
#undef S16_NO_PBLEND
#undef S16_HIDE_COND
#undef S16_LANES
#ifdef S16_VEC
#undef S16_VEC
#endif
#ifdef S16_LD
#undef S16_LD
#endif
#ifdef S16_ST
#undef S16_ST
#endif
#ifdef S16_HAS_VPM
#undef S16_HAS_VPM
#undef S16_VPM_MM
#undef S16_LOG2_LANES
#undef S16_R1
#undef S16_R2
#undef S16_R4
#undef S16_R8
#ifdef S16_R16
#undef S16_R16
#endif
#undef VPM_PFX
#undef VPM_TY
#undef VPM_VEC
#undef VPM_LOAD
#undef VPM_STORE
#undef VPM_MM
#undef VPM_REV
#undef VPM_LANES
#undef VPM_NO_REVERSE
#undef VPM_REGS_32
#undef VPM_ENABLE_BLOCKED_F4
#endif
#undef S16_PFX
#undef S16_BACKEND
