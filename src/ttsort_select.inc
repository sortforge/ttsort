/* SIMD bit-sliced constant-time selection (select / median) for 16/32/64-bit types.
 *
 * Two pass schedules (no input copy, no malloc, PROT_NONE-safe tails):
 *   - 2-bit (4-way) vector compare (8 passes 16b / 16 passes 32b / 32 passes 64b)
 *   - 4-bit (16-way) bit-sliced 64-element popcnt (8 passes 32b / 16 passes 64b)
 *
 * Required macros before #include:
 *   SEL_PFX     - symbol prefix (avx512, avx2, neon, portable)
 *   SEL_BACKEND - 1 (portable), 2 (avx2), 3 (avx512), 4 (neon)
 */

#define SEL_CAT2(a, b) a##_##b
#define SEL_CAT(a, b)  SEL_CAT2(a, b)
#define SEL_FN(name)   SEL_CAT(ttsort, SEL_CAT(SEL_PFX, name))

#if defined(__GNUC__) || defined(__clang__)
#define SEL_AINLINE static inline __attribute__((always_inline))
#else
#define SEL_AINLINE static inline
#endif

/* Empirical crossover N where 4-bit bit-sliced beats 2-bit accumulator. */
#if SEL_BACKEND == 3
#define SEL_4B_MIN_N_32 262144LL
#define SEL_4B_MIN_N_64 65536LL
#elif SEL_BACKEND == 2
#define SEL_4B_MIN_N_32 (1LL << 22)
#define SEL_4B_MIN_N_64 (1LL << 22)
#elif SEL_BACKEND == 4
#define SEL_4B_MIN_N_32 65536LL
#define SEL_4B_MIN_N_64 32768LL
#else
#define SEL_4B_MIN_N_32 0x7FFFFFFFFFFFFFFFLL
#define SEL_4B_MIN_N_64 0x7FFFFFFFFFFFFFFFLL
#endif

#if SEL_BACKEND != 1
SEL_AINLINE uint64_t SEL_FN(popcnt64)(uint64_t x) {
#if (defined(__POPCNT__) || defined(__aarch64__)) && (defined(__GNUC__) || defined(__clang__))
    return (uint64_t)__builtin_popcountll(x);
#else
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (x * 0x0101010101010101ULL) >> 56;
#endif
}

SEL_AINLINE uint64_t SEL_FN(ct_eq_u64)(uint64_t a, uint64_t b) {
    uint64_t d = (a ^ b) | ttsort_optblocker_64;
    return 1ULL ^ (((d | (0ULL - d)) >> 63) & 1ULL);
}

/* Accumulate 64-element bit-sliced 4-bit minterms into cnt[0..15] with zero secret indexing. */
SEL_AINLINE void SEL_FN(minterm_accum)(uint64_t eq, uint64_t b0, uint64_t b1,
                                       uint64_t b2, uint64_t b3, uint64_t cnt[16]) {
    uint64_t e0 = eq & ~b3, e1 = eq & b3;
    uint64_t q0 = e0 & ~b2, q1 = e0 & b2, q2 = e1 & ~b2, q3 = e1 & b2;
    uint64_t o0 = q0 & ~b1, o1 = q0 & b1, o2 = q1 & ~b1, o3 = q1 & b1;
    uint64_t o4 = q2 & ~b1, o5 = q2 & b1, o6 = q3 & ~b1, o7 = q3 & b1;
    cnt[0]  += SEL_FN(popcnt64)(o0 & ~b0); cnt[1]  += SEL_FN(popcnt64)(o0 & b0);
    cnt[2]  += SEL_FN(popcnt64)(o1 & ~b0); cnt[3]  += SEL_FN(popcnt64)(o1 & b0);
    cnt[4]  += SEL_FN(popcnt64)(o2 & ~b0); cnt[5]  += SEL_FN(popcnt64)(o2 & b0);
    cnt[6]  += SEL_FN(popcnt64)(o3 & ~b0); cnt[7]  += SEL_FN(popcnt64)(o3 & b0);
    cnt[8]  += SEL_FN(popcnt64)(o4 & ~b0); cnt[9]  += SEL_FN(popcnt64)(o4 & b0);
    cnt[10] += SEL_FN(popcnt64)(o5 & ~b0); cnt[11] += SEL_FN(popcnt64)(o5 & b0);
    cnt[12] += SEL_FN(popcnt64)(o6 & ~b0); cnt[13] += SEL_FN(popcnt64)(o6 & b0);
    cnt[14] += SEL_FN(popcnt64)(o7 & ~b0); cnt[15] += SEL_FN(popcnt64)(o7 & b0);
}

TTSORT_NOINLINE static void SEL_FN(minterm_accum_tail)(uint64_t eq, uint64_t b0, uint64_t b1,
                                                       uint64_t b2, uint64_t b3, uint64_t cnt[16]) {
    SEL_FN(minterm_accum)(eq, b0, b1, b2, b3, cnt);
}

/* Constant-time winning nibble selection from cnt[0..15] for remaining rank rem_k. */
TTSORT_NOINLINE static uint64_t SEL_FN(pick_nibble)(const uint64_t cnt[16], uint64_t *rem_k) {
    uint64_t rk = *rem_k;
    uint64_t cum = 0;
    uint64_t win_d = 0;
    uint64_t win_cum = 0;
    for (uint64_t d = 0; d < 16ULL; d++) {
        uint64_t next_cum = cum + cnt[d];
        uint64_t hit = ttsort_ct_ge_u64(rk, cum) & ttsort_ct_lt_u64(rk, next_cum);
        uint64_t mask = (0ULL - hit) ^ ttsort_optblocker_64;
        win_d   |= d & mask;
        win_cum |= cum & mask;
        cum = next_cum;
    }
    *rem_k = rk - win_cum;
    return win_d;
}
#endif

/* 32-bit key transforms (mode: 0=i32, 1=u32, 2=f32). */

SEL_AINLINE uint32_t SEL_FN(xform_u32_scalar)(uint32_t v, uint32_t xmask, uint32_t fmask) {
    return v ^ ((((0u - (v >> 31)) ^ ttsort_optblocker_32) & fmask) | xmask);
}

#if SEL_BACKEND == 3
SEL_AINLINE __m512i SEL_FN(load_u32_v512_m)(const uint32_t *p, __m512i vx, __m512i vf) {
    __m512i v = _mm512_loadu_si512((const void *)p);
    return _mm512_xor_si512(v, _mm512_or_si512(_mm512_and_si512(_mm512_srai_epi32(v, 31), vf), vx));
}
SEL_AINLINE __m512i SEL_FN(load_u32_v512_int)(const uint32_t *p, __m512i vx) {
    return _mm512_xor_si512(_mm512_loadu_si512((const void *)p), vx);
}
SEL_AINLINE __m512i SEL_FN(load_u32_v512_flt)(const uint32_t *p, __m512i vsign) {
    __m512i v = _mm512_loadu_si512((const void *)p);
    return _mm512_xor_si512(v, _mm512_or_si512(_mm512_srai_epi32(v, 31), vsign));
}
#elif SEL_BACKEND == 2
SEL_AINLINE __m256i SEL_FN(load_s32_v256_int)(const uint32_t *p, __m256i vx) {
    return _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)p), vx);
}
SEL_AINLINE __m256i SEL_FN(load_s32_v256_flt)(const uint32_t *p) {
    __m256i v = _mm256_loadu_si256((const __m256i *)p);
    return _mm256_xor_si256(v, _mm256_srli_epi32(_mm256_srai_epi32(v, 31), 1));
}
SEL_AINLINE __m256i SEL_FN(load_u32_v256_m)(const uint32_t *p, __m256i vx, __m256i vf) {
    __m256i v = _mm256_loadu_si256((const __m256i *)p);
    return _mm256_xor_si256(v, _mm256_or_si256(_mm256_and_si256(_mm256_srai_epi32(v, 31), vf), vx));
}
SEL_AINLINE uint64_t SEL_FN(hsum_u32_v256)(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i z  = _mm_setzero_si128();
    __m128i s0 = _mm_add_epi64(_mm_unpacklo_epi32(lo, z), _mm_unpackhi_epi32(lo, z));
    __m128i s1 = _mm_add_epi64(_mm_unpacklo_epi32(hi, z), _mm_unpackhi_epi32(hi, z));
    __m128i s  = _mm_add_epi64(s0, s1);
    s = _mm_add_epi64(s, _mm_unpackhi_epi64(s, s));
    return (uint64_t)_mm_cvtsi128_si64(s);
}
#elif SEL_BACKEND == 4
SEL_AINLINE uint32x4_t SEL_FN(load_u32_neon_m)(const uint32_t *p, uint32x4_t vx, uint32x4_t vf) {
    uint32x4_t v = vld1q_u32(p);
    uint32x4_t s = vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_u32(v), 31));
    return veorq_u32(v, vorrq_u32(vandq_u32(s, vf), vx));
}
#endif

#if SEL_BACKEND == 3
#define SEL_V512_LOOP(W, VTYPE, CMP_OP, ADD_OP, LOAD_EXPR0, LOAD_EXPR1, LIM) do { \
    for (; i + (2 * (W)) <= (LIM); i += (2 * (W))) {                              \
        VTYPE v0 = (LOAD_EXPR0), v2 = (LOAD_EXPR1);                               \
        a1 = ADD_OP(a1, CMP_OP(v0, vt1), a1, v1);                                 \
        a2 = ADD_OP(a2, CMP_OP(v0, vt2), a2, v1);                                 \
        a3 = ADD_OP(a3, CMP_OP(v0, vt3), a3, v1);                                 \
        a1 = ADD_OP(a1, CMP_OP(v2, vt1), a1, v1);                                 \
        a2 = ADD_OP(a2, CMP_OP(v2, vt2), a2, v1);                                 \
        a3 = ADD_OP(a3, CMP_OP(v2, vt3), a3, v1);                                 \
    }                                                                             \
    for (; i + (W) <= (LIM); i += (W)) {                                          \
        VTYPE v0 = (LOAD_EXPR0);                                                  \
        a1 = ADD_OP(a1, CMP_OP(v0, vt1), a1, v1);                                 \
        a2 = ADD_OP(a2, CMP_OP(v0, vt2), a2, v1);                                 \
        a3 = ADD_OP(a3, CMP_OP(v0, vt3), a3, v1);                                 \
    }                                                                             \
} while (0)
#elif SEL_BACKEND == 2
#define SEL_V256_LOOP(W, CMP_OP, SUB_OP, LOAD_EXPR0, LOAD_EXPR1, LIM) do {        \
    for (; i + (2 * (W)) <= (LIM); i += (2 * (W))) {                              \
        __m256i v0 = (LOAD_EXPR0), v1 = (LOAD_EXPR1);                             \
        a1 = SUB_OP(a1, CMP_OP(vt1, v0));                                         \
        a2 = SUB_OP(a2, CMP_OP(vt2, v0));                                         \
        a3 = SUB_OP(a3, CMP_OP(vt3, v0));                                         \
        a1 = SUB_OP(a1, CMP_OP(vt1, v1));                                         \
        a2 = SUB_OP(a2, CMP_OP(vt2, v1));                                         \
        a3 = SUB_OP(a3, CMP_OP(vt3, v1));                                         \
    }                                                                             \
    for (; i + (W) <= (LIM); i += (W)) {                                          \
        __m256i v0 = (LOAD_EXPR0);                                                \
        a1 = SUB_OP(a1, CMP_OP(vt1, v0));                                         \
        a2 = SUB_OP(a2, CMP_OP(vt2, v0));                                         \
        a3 = SUB_OP(a3, CMP_OP(vt3, v0));                                         \
    }                                                                             \
} while (0)
#endif

/* 2-bit (4-way) vector-accumulator 32-bit selection (16 passes). */
TTSORT_NOINLINE static uint32_t SEL_FN(select32_4a)(const uint32_t *x, long long n, uint64_t target, int mode) {
    uint32_t xmask = (mode == 1) ? 0u : 0x80000000u;
    uint32_t fmask = (mode == 2) ? 0xFFFFFFFFu : 0u;
    uint32_t prefix = 0;
    for (int shift = 30; shift >= 0; shift -= 2) {
        uint32_t t1 = prefix | (1u << shift);
        uint32_t t2 = prefix | (2u << shift);
        uint32_t t3 = prefix | (3u << shift);
        uint64_t c1 = 0, c2 = 0, c3 = 0;
        long long i = 0;
#if SEL_BACKEND == 3
        __m512i vt1 = _mm512_set1_epi32((int32_t)t1);
        __m512i vt2 = _mm512_set1_epi32((int32_t)t2);
        __m512i vt3 = _mm512_set1_epi32((int32_t)t3);
        __m512i v1  = _mm512_set1_epi32(1);
        __m512i vx  = _mm512_set1_epi32((int32_t)xmask);
        while (i + 16 <= n) {
            long long end = i + (1LL << 20);
            if (end > n) end = n;
            __m512i a1 = _mm512_setzero_si512();
            __m512i a2 = _mm512_setzero_si512();
            __m512i a3 = _mm512_setzero_si512();
            if (mode == 2) {
                SEL_V512_LOOP(16, __m512i, _mm512_cmplt_epu32_mask, _mm512_mask_add_epi32,
                              SEL_FN(load_u32_v512_flt)(x + i, vx),
                              SEL_FN(load_u32_v512_flt)(x + i + 16, vx), end);
            } else {
                SEL_V512_LOOP(16, __m512i, _mm512_cmplt_epu32_mask, _mm512_mask_add_epi32,
                              SEL_FN(load_u32_v512_int)(x + i, vx),
                              SEL_FN(load_u32_v512_int)(x + i + 16, vx), end);
            }
            c1 += (uint64_t)(uint32_t)_mm512_reduce_add_epi32(a1);
            c2 += (uint64_t)(uint32_t)_mm512_reduce_add_epi32(a2);
            c3 += (uint64_t)(uint32_t)_mm512_reduce_add_epi32(a3);
        }
#elif SEL_BACKEND == 2
        __m256i vt1 = _mm256_set1_epi32((int32_t)(t1 ^ 0x80000000u));
        __m256i vt2 = _mm256_set1_epi32((int32_t)(t2 ^ 0x80000000u));
        __m256i vt3 = _mm256_set1_epi32((int32_t)(t3 ^ 0x80000000u));
        __m256i vsx = _mm256_set1_epi32((int32_t)((mode == 1) ? 0x80000000u : 0u));
        while (i + 8 <= n) {
            long long end = i + (1LL << 20);
            if (end > n) end = n;
            __m256i a1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256();
            __m256i a3 = _mm256_setzero_si256();
            if (mode == 2) {
                SEL_V256_LOOP(8, _mm256_cmpgt_epi32, _mm256_sub_epi32,
                              SEL_FN(load_s32_v256_flt)(x + i),
                              SEL_FN(load_s32_v256_flt)(x + i + 8), end);
            } else {
                SEL_V256_LOOP(8, _mm256_cmpgt_epi32, _mm256_sub_epi32,
                              SEL_FN(load_s32_v256_int)(x + i, vsx),
                              SEL_FN(load_s32_v256_int)(x + i + 8, vsx), end);
            }
            c1 += SEL_FN(hsum_u32_v256)(a1);
            c2 += SEL_FN(hsum_u32_v256)(a2);
            c3 += SEL_FN(hsum_u32_v256)(a3);
        }
#elif SEL_BACKEND == 4
        uint32x4_t vt1 = vdupq_n_u32(t1), vt2 = vdupq_n_u32(t2), vt3 = vdupq_n_u32(t3);
        uint32x4_t vx = vdupq_n_u32(xmask), vf = vdupq_n_u32(fmask);
        while (i + 4 <= n) {
            long long end = i + (1LL << 20);
            if (end > n) end = n;
            uint32x4_t a1 = vdupq_n_u32(0), a2 = vdupq_n_u32(0), a3 = vdupq_n_u32(0);
            for (; i + 4 <= end; i += 4) {
                uint32x4_t v0 = SEL_FN(load_u32_neon_m)(x + i, vx, vf);
                a1 = vsubq_u32(a1, vcltq_u32(v0, vt1));
                a2 = vsubq_u32(a2, vcltq_u32(v0, vt2));
                a3 = vsubq_u32(a3, vcltq_u32(v0, vt3));
            }
            c1 += (uint64_t)vaddvq_u32(a1);
            c2 += (uint64_t)vaddvq_u32(a2);
            c3 += (uint64_t)vaddvq_u32(a3);
        }
#endif
        for (; i < n; i++) {
            uint64_t u = (uint64_t)SEL_FN(xform_u32_scalar)(x[i], xmask, fmask);
            c1 += ttsort_ct_lt_u64(u, (uint64_t)t1);
            c2 += ttsort_ct_lt_u64(u, (uint64_t)t2);
            c3 += ttsort_ct_lt_u64(u, (uint64_t)t3);
        }
        uint64_t digit = ttsort_ct_ge_u64(target, c1)
                       + ttsort_ct_ge_u64(target, c2)
                       + ttsort_ct_ge_u64(target, c3);
        prefix |= (uint32_t)(digit << shift);
    }
    return prefix;
}

/* 4-bit (16-way) bit-sliced 32-bit selection (8 passes). */
#if SEL_BACKEND != 1
TTSORT_NOINLINE static uint32_t SEL_FN(select32_4b)(const uint32_t *x, long long n, uint64_t target, int mode) {
    uint32_t xmask = (mode == 1) ? 0u : 0x80000000u;
    uint32_t fmask = (mode == 2) ? 0xFFFFFFFFu : 0u;
    uint32_t prefix = 0;
    uint64_t rem_k = target;
    uint64_t cnt[16];
    for (int shift = 28; shift >= 0; shift -= 4) {
        uint32_t pmask = (shift == 28) ? 0u : (~0u << (shift + 4));
        memset(cnt, 0, sizeof cnt);
        long long i = 0;

#if SEL_BACKEND == 3
        __m512i vx = _mm512_set1_epi32((int32_t)xmask);
        __m512i vf = _mm512_set1_epi32((int32_t)fmask);
        __m512i v_pmask  = _mm512_set1_epi32((int32_t)pmask);
        __m512i v_prefix = _mm512_set1_epi32((int32_t)prefix);
        __m512i v_b0 = _mm512_set1_epi32((int32_t)(1u << shift));
        __m512i v_b1 = _mm512_set1_epi32((int32_t)(2u << shift));
        __m512i v_b2 = _mm512_set1_epi32((int32_t)(4u << shift));
        __m512i v_b3 = _mm512_set1_epi32((int32_t)(8u << shift));
        for (; i + 64 <= n; i += 64) {
            uint64_t eq = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            for (int g = 0; g < 4; g++) {
                __m512i v = SEL_FN(load_u32_v512_m)(x + i + g * 16, vx, vf);
                uint64_t me = (shift == 28)
                    ? 0xFFFFULL
                    : (uint64_t)_mm512_cmpeq_epi32_mask(_mm512_and_si512(v, v_pmask), v_prefix);
                int sh = g * 16;
                eq |= me << sh;
                b0 |= (uint64_t)_mm512_test_epi32_mask(v, v_b0) << sh;
                b1 |= (uint64_t)_mm512_test_epi32_mask(v, v_b1) << sh;
                b2 |= (uint64_t)_mm512_test_epi32_mask(v, v_b2) << sh;
                b3 |= (uint64_t)_mm512_test_epi32_mask(v, v_b3) << sh;
            }
            SEL_FN(minterm_accum)(eq, b0, b1, b2, b3, cnt);
        }
#elif SEL_BACKEND == 2
        __m256i vx = _mm256_set1_epi32((int32_t)xmask);
        __m256i vf = _mm256_set1_epi32((int32_t)fmask);
        __m256i v_pmask  = _mm256_set1_epi32((int32_t)pmask);
        __m256i v_prefix = _mm256_set1_epi32((int32_t)prefix);
        int lsh = 28 - shift;
        for (; i + 64 <= n; i += 64) {
            uint64_t eq = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            for (int g = 0; g < 8; g++) {
                __m256i v = SEL_FN(load_u32_v256_m)(x + i + g * 8, vx, vf);
                uint64_t me = (shift == 28)
                    ? 0xFFULL
                    : (uint64_t)(uint32_t)_mm256_movemask_ps(
                          _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(v, v_pmask), v_prefix)));
                __m256i vs = _mm256_slli_epi32(v, lsh);
                uint64_t m3 = (uint64_t)(uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(vs));
                vs = _mm256_add_epi32(vs, vs);
                uint64_t m2 = (uint64_t)(uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(vs));
                vs = _mm256_add_epi32(vs, vs);
                uint64_t m1 = (uint64_t)(uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(vs));
                vs = _mm256_add_epi32(vs, vs);
                uint64_t m0 = (uint64_t)(uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(vs));
                int sh = g * 8;
                eq |= me << sh; b0 |= m0 << sh; b1 |= m1 << sh; b2 |= m2 << sh; b3 |= m3 << sh;
            }
            SEL_FN(minterm_accum)(eq, b0, b1, b2, b3, cnt);
        }
#elif SEL_BACKEND == 4
        static const uint32_t bitw4[4] = {1u, 2u, 4u, 8u};
        uint32x4_t v_bw = vld1q_u32(bitw4);
        uint32x4_t vx = vdupq_n_u32(xmask), vf = vdupq_n_u32(fmask);
        uint32x4_t v_pmask  = vdupq_n_u32(pmask), v_prefix = vdupq_n_u32(prefix);
        uint32x4_t v_b0 = vdupq_n_u32(1u << shift), v_b1 = vdupq_n_u32(2u << shift);
        uint32x4_t v_b2 = vdupq_n_u32(4u << shift), v_b3 = vdupq_n_u32(8u << shift);
        for (; i + 64 <= n; i += 64) {
            uint64_t eq = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            for (int g = 0; g < 16; g++) {
                uint32x4_t v = SEL_FN(load_u32_neon_m)(x + i + g * 4, vx, vf);
                uint64_t me = (shift == 28)
                    ? 0xFULL
                    : (uint64_t)vaddvq_u32(vandq_u32(vceqq_u32(vandq_u32(v, v_pmask), v_prefix), v_bw));
                int sh = g * 4;
                eq |= me << sh;
                b0 |= (uint64_t)vaddvq_u32(vandq_u32(vtstq_u32(v, v_b0), v_bw)) << sh;
                b1 |= (uint64_t)vaddvq_u32(vandq_u32(vtstq_u32(v, v_b1), v_bw)) << sh;
                b2 |= (uint64_t)vaddvq_u32(vandq_u32(vtstq_u32(v, v_b2), v_bw)) << sh;
                b3 |= (uint64_t)vaddvq_u32(vandq_u32(vtstq_u32(v, v_b3), v_bw)) << sh;
            }
            SEL_FN(minterm_accum)(eq, b0, b1, b2, b3, cnt);
        }
#endif

        /* PROT_NONE-safe tail (< 64 elements). */
        if (i < n) {
            uint64_t eq = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            int bit = 0;
            for (; i < n; i++, bit++) {
                uint32_t u = SEL_FN(xform_u32_scalar)(x[i], xmask, fmask);
                uint64_t m = SEL_FN(ct_eq_u64)((uint64_t)(u & pmask), (uint64_t)prefix);
                uint32_t nib = u >> shift;
                eq |= m << bit;
                b0 |= (uint64_t)(nib & 1u) << bit;
                b1 |= (uint64_t)((nib >> 1) & 1u) << bit;
                b2 |= (uint64_t)((nib >> 2) & 1u) << bit;
                b3 |= (uint64_t)((nib >> 3) & 1u) << bit;
            }
            SEL_FN(minterm_accum_tail)(eq, b0, b1, b2, b3, cnt);
        }

        uint64_t win_d = SEL_FN(pick_nibble)(cnt, &rem_k);
        prefix |= (uint32_t)(win_d << shift);
    }
    ttsort_secure_zero(cnt, sizeof cnt);
    return prefix;
}
#endif

static uint32_t SEL_FN(select32_dispatch)(const uint32_t *x, long long n, long long k, int mode) {
    if (n <= 0) return 0u;
    if (k < 0) k = 0;
    if (k >= n) k = n - 1;
#if SEL_BACKEND != 1
    if (n >= SEL_4B_MIN_N_32) return SEL_FN(select32_4b)(x, n, (uint64_t)k, mode);
#endif
    return SEL_FN(select32_4a)(x, n, (uint64_t)k, mode);
}

int32_t SEL_FN(int32_select)(const int32_t *x, long long n, long long k) {
    if (n <= 0) return 0;
    uint32_t u = SEL_FN(select32_dispatch)((const uint32_t *)x, n, k, 0);
    return (int32_t)(u ^ 0x80000000u);
}

uint32_t SEL_FN(uint32_select)(const uint32_t *x, long long n, long long k) {
    if (n <= 0) return 0u;
    return SEL_FN(select32_dispatch)(x, n, k, 1);
}

float SEL_FN(float32_select)(const float *x, long long n, long long k) {
    if (n <= 0) return 0.0f;
    uint32_t o = SEL_FN(select32_dispatch)((const uint32_t *)x, n, k, 2);
    return ttsort_ord_u32_to_f32(o);
}

/* 64-bit key transforms (mode: 0=i64, 1=u64, 2=f64). */

SEL_AINLINE uint64_t SEL_FN(xform_u64_scalar)(uint64_t v, uint64_t xmask, uint64_t fmask) {
    return v ^ ((((0ULL - (v >> 63)) ^ ttsort_optblocker_64) & fmask) | xmask);
}

#if SEL_BACKEND == 3
SEL_AINLINE __m512i SEL_FN(load_u64_v512_m)(const uint64_t *p, __m512i vx, __m512i vf) {
    __m512i v = _mm512_loadu_si512((const void *)p);
    return _mm512_xor_si512(v, _mm512_or_si512(_mm512_and_si512(_mm512_srai_epi64(v, 63), vf), vx));
}
SEL_AINLINE __m512i SEL_FN(load_u64_v512_int)(const uint64_t *p, __m512i vx) {
    return _mm512_xor_si512(_mm512_loadu_si512((const void *)p), vx);
}
SEL_AINLINE __m512i SEL_FN(load_u64_v512_flt)(const uint64_t *p, __m512i vsign) {
    __m512i v = _mm512_loadu_si512((const void *)p);
    return _mm512_xor_si512(v, _mm512_or_si512(_mm512_srai_epi64(v, 63), vsign));
}
#elif SEL_BACKEND == 2
SEL_AINLINE __m256i SEL_FN(load_s64_v256_int)(const uint64_t *p, __m256i vx) {
    return _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)p), vx);
}
SEL_AINLINE __m256i SEL_FN(load_s64_v256_flt)(const uint64_t *p) {
    __m256i v = _mm256_loadu_si256((const __m256i *)p);
    __m256i m = _mm256_srli_epi64(_mm256_cmpgt_epi64(_mm256_setzero_si256(), v), 1);
    return _mm256_xor_si256(v, m);
}
SEL_AINLINE __m256i SEL_FN(load_u64_v256_m)(const uint64_t *p, __m256i vx, __m256i vf) {
    __m256i v = _mm256_loadu_si256((const __m256i *)p);
    __m256i neg = _mm256_cmpgt_epi64(_mm256_setzero_si256(), v);
    return _mm256_xor_si256(v, _mm256_or_si256(_mm256_and_si256(neg, vf), vx));
}
SEL_AINLINE uint64_t SEL_FN(hsum_u64_v256)(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi64(lo, hi);
    s = _mm_add_epi64(s, _mm_unpackhi_epi64(s, s));
    return (uint64_t)_mm_cvtsi128_si64(s);
}
#elif SEL_BACKEND == 4
SEL_AINLINE uint64x2_t SEL_FN(load_u64_neon_m)(const uint64_t *p, uint64x2_t vx, uint64x2_t vf) {
    uint64x2_t v = vld1q_u64(p);
    uint64x2_t s = vreinterpretq_u64_s64(vshrq_n_s64(vreinterpretq_s64_u64(v), 63));
    return veorq_u64(v, vorrq_u64(vandq_u64(s, vf), vx));
}
#endif

/* 2-bit (4-way) vector-accumulator 64-bit selection (32 passes). */
TTSORT_NOINLINE static uint64_t SEL_FN(select64_4a)(const uint64_t *x, long long n, uint64_t target, int mode) {
    uint64_t xmask = (mode == 1) ? 0ULL : 0x8000000000000000ULL;
    uint64_t fmask = (mode == 2) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
    uint64_t prefix = 0;
    for (int shift = 62; shift >= 0; shift -= 2) {
        uint64_t t1 = prefix | (1ULL << shift);
        uint64_t t2 = prefix | (2ULL << shift);
        uint64_t t3 = prefix | (3ULL << shift);
        uint64_t c1 = 0, c2 = 0, c3 = 0;
        long long i = 0;
#if SEL_BACKEND == 3
        __m512i vt1 = _mm512_set1_epi64((int64_t)t1);
        __m512i vt2 = _mm512_set1_epi64((int64_t)t2);
        __m512i vt3 = _mm512_set1_epi64((int64_t)t3);
        __m512i v1  = _mm512_set1_epi64(1);
        __m512i vx  = _mm512_set1_epi64((int64_t)xmask);
        __m512i a1  = _mm512_setzero_si512();
        __m512i a2  = _mm512_setzero_si512();
        __m512i a3  = _mm512_setzero_si512();
        if (mode == 2) {
            SEL_V512_LOOP(8, __m512i, _mm512_cmplt_epu64_mask, _mm512_mask_add_epi64,
                          SEL_FN(load_u64_v512_flt)(x + i, vx),
                          SEL_FN(load_u64_v512_flt)(x + i + 8, vx), n);
        } else {
            SEL_V512_LOOP(8, __m512i, _mm512_cmplt_epu64_mask, _mm512_mask_add_epi64,
                          SEL_FN(load_u64_v512_int)(x + i, vx),
                          SEL_FN(load_u64_v512_int)(x + i + 8, vx), n);
        }
        c1 = (uint64_t)_mm512_reduce_add_epi64(a1);
        c2 = (uint64_t)_mm512_reduce_add_epi64(a2);
        c3 = (uint64_t)_mm512_reduce_add_epi64(a3);
#elif SEL_BACKEND == 2
        __m256i vt1 = _mm256_set1_epi64x((int64_t)(t1 ^ 0x8000000000000000ULL));
        __m256i vt2 = _mm256_set1_epi64x((int64_t)(t2 ^ 0x8000000000000000ULL));
        __m256i vt3 = _mm256_set1_epi64x((int64_t)(t3 ^ 0x8000000000000000ULL));
        __m256i vsx = _mm256_set1_epi64x((int64_t)((mode == 1) ? 0x8000000000000000ULL : 0ULL));
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();
        if (mode == 2) {
            SEL_V256_LOOP(4, _mm256_cmpgt_epi64, _mm256_sub_epi64,
                          SEL_FN(load_s64_v256_flt)(x + i),
                          SEL_FN(load_s64_v256_flt)(x + i + 4), n);
        } else {
            SEL_V256_LOOP(4, _mm256_cmpgt_epi64, _mm256_sub_epi64,
                          SEL_FN(load_s64_v256_int)(x + i, vsx),
                          SEL_FN(load_s64_v256_int)(x + i + 4, vsx), n);
        }
        c1 = SEL_FN(hsum_u64_v256)(a1);
        c2 = SEL_FN(hsum_u64_v256)(a2);
        c3 = SEL_FN(hsum_u64_v256)(a3);
#elif SEL_BACKEND == 4
        uint64x2_t vt1 = vdupq_n_u64(t1), vt2 = vdupq_n_u64(t2), vt3 = vdupq_n_u64(t3);
        uint64x2_t vx = vdupq_n_u64(xmask), vf = vdupq_n_u64(fmask);
        uint64x2_t a1 = vdupq_n_u64(0), a2 = vdupq_n_u64(0), a3 = vdupq_n_u64(0);
        for (; i + 2 <= n; i += 2) {
            uint64x2_t v0 = SEL_FN(load_u64_neon_m)(x + i, vx, vf);
            a1 = vsubq_u64(a1, vcltq_u64(v0, vt1));
            a2 = vsubq_u64(a2, vcltq_u64(v0, vt2));
            a3 = vsubq_u64(a3, vcltq_u64(v0, vt3));
        }
        c1 = vaddvq_u64(a1); c2 = vaddvq_u64(a2); c3 = vaddvq_u64(a3);
#endif
        for (; i < n; i++) {
            uint64_t u = SEL_FN(xform_u64_scalar)(x[i], xmask, fmask);
            c1 += ttsort_ct_lt_u64(u, t1);
            c2 += ttsort_ct_lt_u64(u, t2);
            c3 += ttsort_ct_lt_u64(u, t3);
        }
        uint64_t digit = ttsort_ct_ge_u64(target, c1)
                       + ttsort_ct_ge_u64(target, c2)
                       + ttsort_ct_ge_u64(target, c3);
        prefix |= (digit << shift);
    }
    return prefix;
}

/* 4-bit (16-way) bit-sliced 64-bit selection (16 passes). */
#if SEL_BACKEND != 1
TTSORT_NOINLINE static uint64_t SEL_FN(select64_4b)(const uint64_t *x, long long n, uint64_t target, int mode) {
    uint64_t xmask = (mode == 1) ? 0ULL : 0x8000000000000000ULL;
    uint64_t fmask = (mode == 2) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
    uint64_t prefix = 0;
    uint64_t rem_k = target;
    uint64_t cnt[16];
    for (int shift = 60; shift >= 0; shift -= 4) {
        uint64_t pmask = (shift == 60) ? 0ULL : (~0ULL << (shift + 4));
        memset(cnt, 0, sizeof cnt);
        long long i = 0;

#if SEL_BACKEND == 3
        __m512i vx = _mm512_set1_epi64((int64_t)xmask);
        __m512i vf = _mm512_set1_epi64((int64_t)fmask);
        __m512i v_pmask  = _mm512_set1_epi64((int64_t)pmask);
        __m512i v_prefix = _mm512_set1_epi64((int64_t)prefix);
        __m512i v_b0 = _mm512_set1_epi64((int64_t)(1ULL << shift));
        __m512i v_b1 = _mm512_set1_epi64((int64_t)(2ULL << shift));
        __m512i v_b2 = _mm512_set1_epi64((int64_t)(4ULL << shift));
        __m512i v_b3 = _mm512_set1_epi64((int64_t)(8ULL << shift));
        for (; i + 64 <= n; i += 64) {
            uint64_t eq = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            for (int g = 0; g < 8; g++) {
                __m512i v = SEL_FN(load_u64_v512_m)(x + i + g * 8, vx, vf);
                uint64_t me = (shift == 60)
                    ? 0xFFULL
                    : (uint64_t)_mm512_cmpeq_epi64_mask(_mm512_and_si512(v, v_pmask), v_prefix);
                int sh = g * 8;
                eq |= me << sh;
                b0 |= (uint64_t)_mm512_test_epi64_mask(v, v_b0) << sh;
                b1 |= (uint64_t)_mm512_test_epi64_mask(v, v_b1) << sh;
                b2 |= (uint64_t)_mm512_test_epi64_mask(v, v_b2) << sh;
                b3 |= (uint64_t)_mm512_test_epi64_mask(v, v_b3) << sh;
            }
            SEL_FN(minterm_accum)(eq, b0, b1, b2, b3, cnt);
        }
#elif SEL_BACKEND == 2
        __m256i vx = _mm256_set1_epi64x((int64_t)xmask);
        __m256i vf = _mm256_set1_epi64x((int64_t)fmask);
        __m256i v_pmask  = _mm256_set1_epi64x((int64_t)pmask);
        __m256i v_prefix = _mm256_set1_epi64x((int64_t)prefix);
        int lsh = 60 - shift;
        for (; i + 64 <= n; i += 64) {
            uint64_t eq = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            for (int g = 0; g < 16; g++) {
                __m256i v = SEL_FN(load_u64_v256_m)(x + i + g * 4, vx, vf);
                uint64_t me = (shift == 60)
                    ? 0xFULL
                    : (uint64_t)(uint32_t)_mm256_movemask_pd(
                          _mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(v, v_pmask), v_prefix)));
                __m256i vs = _mm256_slli_epi64(v, lsh);
                uint64_t m3 = (uint64_t)(uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(vs));
                vs = _mm256_add_epi64(vs, vs);
                uint64_t m2 = (uint64_t)(uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(vs));
                vs = _mm256_add_epi64(vs, vs);
                uint64_t m1 = (uint64_t)(uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(vs));
                vs = _mm256_add_epi64(vs, vs);
                uint64_t m0 = (uint64_t)(uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(vs));
                int sh = g * 4;
                eq |= me << sh; b0 |= m0 << sh; b1 |= m1 << sh; b2 |= m2 << sh; b3 |= m3 << sh;
            }
            SEL_FN(minterm_accum)(eq, b0, b1, b2, b3, cnt);
        }
#elif SEL_BACKEND == 4
        static const uint64_t bitw2[2] = {1ULL, 2ULL};
        uint64x2_t v_bw = vld1q_u64(bitw2);
        uint64x2_t vx = vdupq_n_u64(xmask), vf = vdupq_n_u64(fmask);
        uint64x2_t v_pmask  = vdupq_n_u64(pmask), v_prefix = vdupq_n_u64(prefix);
        uint64x2_t v_b0 = vdupq_n_u64(1ULL << shift), v_b1 = vdupq_n_u64(2ULL << shift);
        uint64x2_t v_b2 = vdupq_n_u64(4ULL << shift), v_b3 = vdupq_n_u64(8ULL << shift);
        for (; i + 64 <= n; i += 64) {
            uint64_t eq = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            for (int g = 0; g < 32; g++) {
                uint64x2_t v = SEL_FN(load_u64_neon_m)(x + i + g * 2, vx, vf);
                uint64_t me = (shift == 60)
                    ? 0x3ULL
                    : vaddvq_u64(vandq_u64(vceqq_u64(vandq_u64(v, v_pmask), v_prefix), v_bw));
                int sh = g * 2;
                eq |= me << sh;
                b0 |= vaddvq_u64(vandq_u64(vtstq_u64(v, v_b0), v_bw)) << sh;
                b1 |= vaddvq_u64(vandq_u64(vtstq_u64(v, v_b1), v_bw)) << sh;
                b2 |= vaddvq_u64(vandq_u64(vtstq_u64(v, v_b2), v_bw)) << sh;
                b3 |= vaddvq_u64(vandq_u64(vtstq_u64(v, v_b3), v_bw)) << sh;
            }
            SEL_FN(minterm_accum)(eq, b0, b1, b2, b3, cnt);
        }
#endif

        /* PROT_NONE-safe tail (< 64 elements). */
        if (i < n) {
            uint64_t eq = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            int bit = 0;
            for (; i < n; i++, bit++) {
                uint64_t u = SEL_FN(xform_u64_scalar)(x[i], xmask, fmask);
                uint64_t m = SEL_FN(ct_eq_u64)(u & pmask, prefix);
                uint64_t nib = u >> shift;
                eq |= m << bit;
                b0 |= (nib & 1ULL) << bit;
                b1 |= ((nib >> 1) & 1ULL) << bit;
                b2 |= ((nib >> 2) & 1ULL) << bit;
                b3 |= ((nib >> 3) & 1ULL) << bit;
            }
            SEL_FN(minterm_accum_tail)(eq, b0, b1, b2, b3, cnt);
        }

        uint64_t win_d = SEL_FN(pick_nibble)(cnt, &rem_k);
        prefix |= (win_d << shift);
    }
    ttsort_secure_zero(cnt, sizeof cnt);
    return prefix;
}
#endif

static uint64_t SEL_FN(select64_dispatch)(const uint64_t *x, long long n, long long k, int mode) {
    if (n <= 0) return 0ULL;
    if (k < 0) k = 0;
    if (k >= n) k = n - 1;
#if SEL_BACKEND != 1
    if (n >= SEL_4B_MIN_N_64) return SEL_FN(select64_4b)(x, n, (uint64_t)k, mode);
#endif
    return SEL_FN(select64_4a)(x, n, (uint64_t)k, mode);
}

int64_t SEL_FN(int64_select)(const int64_t *x, long long n, long long k) {
    if (n <= 0) return 0;
    uint64_t u = SEL_FN(select64_dispatch)((const uint64_t *)x, n, k, 0);
    return (int64_t)(u ^ 0x8000000000000000ULL);
}

uint64_t SEL_FN(uint64_select)(const uint64_t *x, long long n, long long k) {
    if (n <= 0) return 0ULL;
    return SEL_FN(select64_dispatch)(x, n, k, 1);
}

double SEL_FN(float64_select)(const double *x, long long n, long long k) {
    if (n <= 0) return 0.0;
    uint64_t o = SEL_FN(select64_dispatch)((const uint64_t *)x, n, k, 2);
    return ttsort_ord_u64_to_f64(o);
}

/* 2-bit (4-way) constant-time 16-bit selection (8 passes, zero overflow). */
TTSORT_NOINLINE static uint16_t SEL_FN(select16_4a)(const uint16_t *x, long long n,
                                                    long long k, int is_signed) {
    if (n <= 0) return 0u;
    if (k < 0) k = 0;
    if (k >= n) k = n - 1;
    uint64_t target = (uint64_t)k;
    uint32_t xmask = is_signed ? 0x8000u : 0u;
    uint32_t prefix = 0u;
    for (int shift = 14; shift >= 0; shift -= 2) {
        uint32_t t1 = prefix | (1u << shift);
        uint32_t t2 = prefix | (2u << shift);
        uint32_t t3 = prefix | (3u << shift);
        uint64_t c1 = 0, c2 = 0, c3 = 0;
        long long i = 0;
#if SEL_BACKEND == 3
        __m512i vt1 = _mm512_set1_epi16((int16_t)t1);
        __m512i vt2 = _mm512_set1_epi16((int16_t)t2);
        __m512i vt3 = _mm512_set1_epi16((int16_t)t3);
        __m512i vx  = _mm512_set1_epi16((int16_t)xmask);
        for (; i + 32 <= n; i += 32) {
            __m512i v = _mm512_xor_si512(_mm512_loadu_si512((const void *)(x + i)), vx);
            c1 += SEL_FN(popcnt64)((uint64_t)_mm512_cmplt_epu16_mask(v, vt1));
            c2 += SEL_FN(popcnt64)((uint64_t)_mm512_cmplt_epu16_mask(v, vt2));
            c3 += SEL_FN(popcnt64)((uint64_t)_mm512_cmplt_epu16_mask(v, vt3));
        }
#elif SEL_BACKEND == 2
        __m256i vt1 = _mm256_set1_epi16((int16_t)(t1 ^ 0x8000u));
        __m256i vt2 = _mm256_set1_epi16((int16_t)(t2 ^ 0x8000u));
        __m256i vt3 = _mm256_set1_epi16((int16_t)(t3 ^ 0x8000u));
        __m256i vsx = _mm256_set1_epi16((int16_t)(is_signed ? 0u : 0x8000u));
        for (; i + 16 <= n; i += 16) {
            __m256i v = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(x + i)), vsx);
            uint32_t m1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi16(vt1, v));
            uint32_t m2 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi16(vt2, v));
            uint32_t m3 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi16(vt3, v));
            c1 += SEL_FN(popcnt64)((uint64_t)m1) >> 1;
            c2 += SEL_FN(popcnt64)((uint64_t)m2) >> 1;
            c3 += SEL_FN(popcnt64)((uint64_t)m3) >> 1;
        }
#elif SEL_BACKEND == 4
        uint16x8_t vt1 = vdupq_n_u16((uint16_t)t1);
        uint16x8_t vt2 = vdupq_n_u16((uint16_t)t2);
        uint16x8_t vt3 = vdupq_n_u16((uint16_t)t3);
        uint16x8_t vx  = vdupq_n_u16((uint16_t)xmask);
        while (i + 8 <= n) {
            long long lim = n - 8;
            if (lim > i + 32768) lim = i + 32768;
            uint16x8_t a1 = vdupq_n_u16(0), a2 = vdupq_n_u16(0), a3 = vdupq_n_u16(0);
            for (; i <= lim; i += 8) {
                uint16x8_t v = veorq_u16(vld1q_u16(x + i), vx);
                a1 = vsubq_u16(a1, vcltq_u16(v, vt1));
                a2 = vsubq_u16(a2, vcltq_u16(v, vt2));
                a3 = vsubq_u16(a3, vcltq_u16(v, vt3));
            }
            c1 += (uint64_t)vaddlvq_u16(a1);
            c2 += (uint64_t)vaddlvq_u16(a2);
            c3 += (uint64_t)vaddlvq_u16(a3);
        }
#endif
        for (; i < n; i++) {
            uint64_t u = (uint64_t)((uint32_t)x[i] ^ xmask);
            c1 += ttsort_ct_lt_u64(u, (uint64_t)t1);
            c2 += ttsort_ct_lt_u64(u, (uint64_t)t2);
            c3 += ttsort_ct_lt_u64(u, (uint64_t)t3);
        }
        uint32_t digit = (uint32_t)(ttsort_ct_ge_u64(target, c1)
                                  + ttsort_ct_ge_u64(target, c2)
                                  + ttsort_ct_ge_u64(target, c3));
        prefix |= (digit << shift);
    }
    return (uint16_t)prefix;
}

int16_t SEL_FN(int16_select)(const int16_t *x, long long n, long long k) {
    if (n <= 0) return 0;
    uint16_t u = SEL_FN(select16_4a)((const uint16_t *)x, n, k, 1);
    return (int16_t)(uint16_t)(u ^ 0x8000u);
}

uint16_t SEL_FN(uint16_select)(const uint16_t *x, long long n, long long k) {
    if (n <= 0) return 0u;
    return SEL_FN(select16_4a)(x, n, k, 0);
}

#ifdef SEL_V512_LOOP
#undef SEL_V512_LOOP
#endif
#ifdef SEL_V256_LOOP
#undef SEL_V256_LOOP
#endif
#undef SEL_CAT2
#undef SEL_CAT
#undef SEL_FN
#undef SEL_AINLINE
#undef SEL_4B_MIN_N_32
#undef SEL_4B_MIN_N_64
#undef SEL_PFX
#undef SEL_BACKEND
