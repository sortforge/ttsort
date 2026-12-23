/* Vertical SIMD oblivious tight compaction (ORCompact).
 *
 * Butterfly threshold rule:
 *   swap(B, s, i) = (i >= (p_M & (d - 1))) ^ ((p_M >> s) & 1)
 * Ascending set-bit decomposition handles arbitrary N with zero padding, zero
 * heap allocation, zero division, and stable marked order. Power-of-2 blocks
 * split recursively into L1-resident leaves (O(log N) call depth, <= 2 KiB
 * fixed stack prefix table) to avoid L2/L3 cache thrashing at large N.
 *
 * Required macros before #include:
 *   CMP_PFX     - symbol prefix (avx512, avx2, neon, sse42, wasm128, rvv, portable)
 *   CMP_BACKEND - 1 (portable), 2 (avx2), 3 (avx512), 4 (neon), 5 (sse42),
 *                 6 (wasm128), 8 (rvv)
 */

#define CMP_CAT2(a, b) a##_##b
#define CMP_CAT(a, b)  CMP_CAT2(a, b)
#define CMP_FN(name)   CMP_CAT(ttsort, CMP_CAT(CMP_PFX, name))

#if defined(__GNUC__) || defined(__clang__)
#define CMP_AINLINE static inline __attribute__((always_inline))
#define CMP_NO_PBLEND(v) __asm__("" : "+x"(v))
#else
#define CMP_AINLINE static inline
#define CMP_NO_PBLEND(v) ((void)(v))
#endif

#if CMP_BACKEND == 3
/* Register barriers keep AVX-512 blends strictly reg-to-reg so LLVM cannot fold
 * load/store + mask_mov into secret-masked memory ops (vpblendm mem / vmovdqu{k}). */
CMP_AINLINE void CMP_FN(cswap_v512_u32)(void *pa, void *pb, __mmask16 m) {
    __m512i va = _mm512_loadu_si512(pa);
    __m512i vb = _mm512_loadu_si512(pb);
    CMP_NO_PBLEND(va);
    CMP_NO_PBLEND(vb);
    __m512i oa = _mm512_mask_mov_epi32(va, m, vb);
    __m512i ob = _mm512_mask_mov_epi32(vb, m, va);
    CMP_NO_PBLEND(oa);
    CMP_NO_PBLEND(ob);
    _mm512_storeu_si512(pa, oa);
    _mm512_storeu_si512(pb, ob);
}

CMP_AINLINE void CMP_FN(cswap_v512_u64)(void *pa, void *pb, __mmask8 m) {
    __m512i va = _mm512_loadu_si512(pa);
    __m512i vb = _mm512_loadu_si512(pb);
    CMP_NO_PBLEND(va);
    CMP_NO_PBLEND(vb);
    __m512i oa = _mm512_mask_mov_epi64(va, m, vb);
    __m512i ob = _mm512_mask_mov_epi64(vb, m, va);
    CMP_NO_PBLEND(oa);
    CMP_NO_PBLEND(ob);
    _mm512_storeu_si512(pa, oa);
    _mm512_storeu_si512(pb, ob);
}
#endif

/* Streaming constant-time sum of normalized marks in marks[0..n-1]. */
TTSORT_NOINLINE static uint64_t CMP_FN(cmp_sum_marks)(const uint8_t *marks, long long n) {
    uint64_t total = 0;
    long long i = 0;
#if (CMP_BACKEND == 2) || (CMP_BACKEND == 3)
    __m256i zero = _mm256_setzero_si256();
    __m256i ones = _mm256_set1_epi8(1);
    __m256i acc  = zero;
    for (; i + 32 <= n; i += 32) {
        __m256i m = _mm256_loadu_si256((const __m256i *)(marks + i));
        __m256i norm = _mm256_andnot_si256(_mm256_cmpeq_epi8(m, zero), ones);
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(norm, zero));
    }
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i s2 = _mm_add_epi64(lo, hi);
    __m128i s1 = _mm_add_epi64(s2, _mm_unpackhi_epi64(s2, s2));
    total = (uint64_t)_mm_cvtsi128_si64(s1);
#elif CMP_BACKEND == 4
    uint8x16_t ones = vdupq_n_u8(1);
    uint8x16_t mask_ff = vdupq_n_u8(0xFFu);
    for (; i + 16 <= n; i += 16) {
        uint8x16_t m = vld1q_u8(marks + i);
        uint8x16_t norm = vandq_u8(vtstq_u8(m, mask_ff), ones);
        total += (uint64_t)vaddlvq_u8(norm);
    }
#elif CMP_BACKEND == 5
    __m128i zero = _mm_setzero_si128();
    __m128i ones = _mm_set1_epi8(1);
    __m128i acc  = zero;
    for (; i + 16 <= n; i += 16) {
        __m128i m = _mm_loadu_si128((const __m128i *)(marks + i));
        __m128i norm = _mm_andnot_si128(_mm_cmpeq_epi8(m, zero), ones);
        acc = _mm_add_epi64(acc, _mm_sad_epu8(norm, zero));
    }
    __m128i s1 = _mm_add_epi64(acc, _mm_unpackhi_epi64(acc, acc));
    total = (uint64_t)_mm_cvtsi128_si64(s1);
#elif CMP_BACKEND == 6
    v128_t zero = wasm_i8x16_splat(0);
    for (; i + 16 <= n; i += 16) {
        v128_t m = wasm_v128_load(marks + i);
        uint32_t bits = (uint32_t)wasm_i8x16_bitmask(wasm_i8x16_ne(m, zero));
        total += (uint64_t)__builtin_popcount(bits);
    }
#elif CMP_BACKEND == 8
    size_t vl = __riscv_vsetvlmax_e8m1();
    long long w = (long long)vl;
    for (; i + w <= n; i += w) {
        vuint8m1_t m = __riscv_vle8_v_u8m1(marks + i, vl);
        total += (uint64_t)__riscv_vcpop_m_b8(__riscv_vmsne_vx_u8m1_b8(m, 0u, vl), vl);
    }
#endif
    for (; i < n; i++) {
        total += (uint64_t)ttsort_ct_norm_mark(marks[i]);
    }
    return total;
}

CMP_AINLINE void CMP_FN(cswap_u32)(uint32_t *a, uint32_t *b, uint32_t sw) {
    uint32_t mask = (0u - sw) ^ ttsort_optblocker_32;
    uint32_t d = (*a ^ *b) & mask;
    *a ^= d;
    *b ^= d;
}

CMP_AINLINE void CMP_FN(cswap_u64)(uint64_t *a, uint64_t *b, uint64_t sw) {
    uint64_t mask = (0ULL - sw) ^ ttsort_optblocker_64;
    uint64_t d = (*a ^ *b) & mask;
    *a ^= d;
    *b ^= d;
}

#define CMP_POW2_SMALL_SCALAR(T, CSWAP_FN, x, marks, size, z) do {                \
    uint64_t P[17];                                                               \
    P[0] = (z);                                                                   \
    for (long long i = 0; i < (size); i++)                                        \
        P[i + 1] = P[i] + (uint64_t)ttsort_ct_norm_mark((marks)[i]);              \
    int s = 0;                                                                    \
    for (long long d = 1; d < (size); d <<= 1, s++) {                             \
        long long step = d << 1;                                                  \
        for (long long b = 0; b < (size); b += step) {                            \
            uint64_t pM = P[b + d];                                               \
            uint64_t thr = pM & (uint64_t)(d - 1);                                \
            T flip = (T)((pM >> s) & 1ULL);                                       \
            for (long long i = 0; i < d; i++) {                                   \
                T sw = (T)ttsort_ct_ge_u64((uint64_t)i, thr) ^ flip;              \
                CSWAP_FN(&(x)[b + i], &(x)[b + d + i], sw);                       \
            }                                                                     \
        }                                                                         \
    }                                                                             \
    uint64_t marked = P[size] - (z);                                              \
    ttsort_secure_zero(P, sizeof P);                                              \
    return marked;                                                                \
} while (0)

#define CMP_OUTER_STAGES(start_s, start_d, shift_l, OUTER_CALL) do {              \
    int s = (start_s);                                                            \
    for (long long d = (start_d); d < size; d <<= 1, s++) {                       \
        long long step = d << 1;                                                  \
        for (long long b = 0; b < size; b += step) {                              \
            uint64_t pM = (uint64_t)P_vec[((b + d) >> (shift_l)) - 1];            \
            uint64_t thr = pM & (uint64_t)(d - 1);                                \
            uint32_t flip = (uint32_t)((pM >> s) & 1ULL);                         \
            OUTER_CALL;                                                           \
        }                                                                         \
    }                                                                             \
    ttsort_secure_zero(P_vec, (size_t)(size >> (shift_l)) * sizeof P_vec[0]);     \
} while (0)

/* Same stages, taken two at a time. An odd stage count starts with one single stage. */
#define CMP_OUTER_QUADS(start_s, start_d, shift_l, OUTER_CALL, QUAD_CALL) do {    \
    int s = (start_s);                                                            \
    long long d = (start_d);                                                      \
    if (((ttsort_ctz64((uint64_t)size) - s) & 1) && d < size) {                   \
        for (long long b = 0; b < size; b += d << 1) {                            \
            uint64_t pM = (uint64_t)P_vec[((b + d) >> (shift_l)) - 1];            \
            uint64_t thr = pM & (uint64_t)(d - 1);                                \
            uint32_t flip = (uint32_t)((pM >> s) & 1ULL);                         \
            OUTER_CALL;                                                           \
        }                                                                         \
        d <<= 1; s++;                                                             \
    }                                                                             \
    for (; d < size; d <<= 2, s += 2) {                                           \
        for (long long b = 0; b < size; b += d << 2) {                            \
            uint64_t pA = (uint64_t)P_vec[((b + d) >> (shift_l)) - 1];            \
            uint64_t pC = (uint64_t)P_vec[((b + 2 * d) >> (shift_l)) - 1];        \
            uint64_t pB = (uint64_t)P_vec[((b + 3 * d) >> (shift_l)) - 1];        \
            QUAD_CALL;                                                            \
        }                                                                         \
    }                                                                             \
    ttsort_secure_zero(P_vec, (size_t)(size >> (shift_l)) * sizeof P_vec[0]);     \
} while (0)

#define CMP_ASC_DECOMP(POW2_EXPR, OUTER_CALL) do {                                \
    uint64_t rem = (uint64_t)n;                                                   \
    long long l = 0;                                                              \
    uint64_t mL = 0;                                                              \
    while (rem > 0) {                                                             \
        long long size = (long long)(rem & (0ULL - rem));                         \
        uint64_t z = (mL - (uint64_t)l) & (uint64_t)(size - 1);                   \
        uint64_t mR = (POW2_EXPR);                                                \
        if (l > 0) { OUTER_CALL; }                                                \
        l += size;                                                                \
        mL += mR;                                                                 \
        rem &= rem - 1ULL;                                                        \
    }                                                                             \
    return (long long)mL;                                                         \
} while (0)

/* Two butterfly stages at once, distances d and 2 * d, over the four rows of a block of
 * 4 * d elements. Every element is loaded and stored once instead of twice. pA, pC, and pB are
 * the prefix counts at offsets d, 2 * d, and 3 * d, and d is 1 << s. */
#if (CMP_BACKEND == 2) || (CMP_BACKEND == 3) || (CMP_BACKEND == 5)
#define CMP_HAS_QUAD 1
#if CMP_BACKEND == 3
#define CMP_QV __m512i
#define CMP_QV_BYTES 64
#define CMP_QLD(p) _mm512_loadu_si512((const void *)(p))
#define CMP_QST(p, v) _mm512_storeu_si512((void *)(p), (v))
#define CMP_QSET64(v) _mm512_set1_epi64((int64_t)(v))
#define CMP_QSET32(v) _mm512_set1_epi32((int32_t)(v))
#define CMP_QADD64(a, b) _mm512_add_epi64((a), (b))
#define CMP_QADD32(a, b) _mm512_add_epi32((a), (b))
#define CMP_QM64 __mmask8
#define CMP_QM32 __mmask16
#define CMP_QF64 __mmask8
#define CMP_QF32 __mmask16
#define CMP_QFLIP64(f) ((__mmask8)(((0u - (uint32_t)(f)) ^ ttsort_optblocker_32) & 0xFFu))
#define CMP_QFLIP32(f) ((__mmask16)(((0u - (uint32_t)(f)) ^ ttsort_optblocker_32) & 0xFFFFu))
#define CMP_QGE64(vi, vt, f) ((__mmask8)(_mm512_cmpge_epi64_mask((vi), (vt)) ^ (f)))
#define CMP_QGE32(vi, vt, f) ((__mmask16)(_mm512_cmpge_epi32_mask((vi), (vt)) ^ (f)))
#define CMP_DEF_QSWAP(NAME, V, M, MOV) \
CMP_AINLINE void CMP_FN(NAME)(V *a, V *b, M m) { \
    V va = *a, vb = *b; \
    CMP_NO_PBLEND(va); \
    CMP_NO_PBLEND(vb); \
    *a = MOV(va, m, vb); \
    *b = MOV(vb, m, va); \
    CMP_NO_PBLEND(*a); \
    CMP_NO_PBLEND(*b); \
}
CMP_DEF_QSWAP(qswap64, __m512i, __mmask8, _mm512_mask_mov_epi64)
CMP_DEF_QSWAP(qswap32, __m512i, __mmask16, _mm512_mask_mov_epi32)
CMP_DEF_QSWAP(qswap_y, __m256i, __mmask8, _mm256_mask_mov_epi64)
CMP_DEF_QSWAP(qswap_x, __m128i, __mmask8, _mm_mask_mov_epi64)
#undef CMP_DEF_QSWAP
#define CMP_QSWAP32 qswap32
#define CMP_QMASK(b) CMP_QFLIP64(b)
#define CMP_QM_Y(m) (m)
#define CMP_QM_X(m) (m)
#define CMP_QM_G(m) ((uint8_t)(m))
#else
#if CMP_BACKEND == 2
#define CMP_QV __m256i
#define CMP_QV_BYTES 32
#define CMP_QLD(p) _mm256_loadu_si256((const __m256i *)(const void *)(p))
#define CMP_QST(p, v) _mm256_storeu_si256((__m256i *)(void *)(p), (v))
#define CMP_QSET64(v) _mm256_set1_epi64x((int64_t)(v))
#define CMP_QSET32(v) _mm256_set1_epi32((int32_t)(v))
#define CMP_QADD64(a, b) _mm256_add_epi64((a), (b))
#define CMP_QADD32(a, b) _mm256_add_epi32((a), (b))
#define CMP_QGE64(vi, vt, f) _mm256_xor_si256(_mm256_cmpgt_epi64((vt), (vi)), (f))
#define CMP_QGE32(vi, vt, f) _mm256_xor_si256(_mm256_cmpgt_epi32((vt), (vi)), (f))
#define CMP_QM_X(m) _mm256_castsi256_si128(m)
#else
#define CMP_QV __m128i
#define CMP_QV_BYTES 16
#define CMP_QLD(p) _mm_loadu_si128((const __m128i *)(const void *)(p))
#define CMP_QST(p, v) _mm_storeu_si128((__m128i *)(void *)(p), (v))
#define CMP_QSET64(v) _mm_set1_epi64x((int64_t)(v))
#define CMP_QSET32(v) _mm_set1_epi32((int32_t)(v))
#define CMP_QADD64(a, b) _mm_add_epi64((a), (b))
#define CMP_QADD32(a, b) _mm_add_epi32((a), (b))
#define CMP_QGE64(vi, vt, f) _mm_xor_si128(_mm_cmpgt_epi64((vt), (vi)), (f))
#define CMP_QGE32(vi, vt, f) _mm_xor_si128(_mm_cmpgt_epi32((vt), (vi)), (f))
#define CMP_QM_X(m) (m)
#endif
#define CMP_QM64 CMP_QV
#define CMP_QM32 CMP_QV
#define CMP_QF64 CMP_QV
#define CMP_QF32 CMP_QV
/* The compare below is thr > idx, the complement of idx >= thr, so the flip is inverted. */
#define CMP_QFLIP64(f) CMP_QSET64(((uint64_t)(f) - 1ULL) ^ ttsort_optblocker_64)
#define CMP_QFLIP32(f) CMP_QFLIP64(f)
#define CMP_QMASK(b) CMP_QSET64((0ULL - (uint64_t)(b)) ^ ttsort_optblocker_64)
#define CMP_QM_G(m) ((uint8_t)_mm_cvtsi128_si32(CMP_QM_X(m)))
CMP_AINLINE void CMP_FN(qswap64)(CMP_QV *a, CMP_QV *b, CMP_QV m) {
#if CMP_BACKEND == 2
    CMP_QV d = _mm256_and_si256(_mm256_xor_si256(*a, *b), m);
    CMP_NO_PBLEND(d);
    *a = _mm256_xor_si256(*a, d);
    *b = _mm256_xor_si256(*b, d);
#else
    CMP_QV d = _mm_and_si128(_mm_xor_si128(*a, *b), m);
    CMP_NO_PBLEND(d);
    *a = _mm_xor_si128(*a, d);
    *b = _mm_xor_si128(*b, d);
#endif
}
#define CMP_QSWAP32 qswap64
CMP_AINLINE void CMP_FN(qswap_x)(__m128i *a, __m128i *b, __m128i m) {
    __m128i d = _mm_and_si128(_mm_xor_si128(*a, *b), m);
    CMP_NO_PBLEND(d);
    *a = _mm_xor_si128(*a, d);
    *b = _mm_xor_si128(*b, d);
}
#endif

/* One chunk of all four rows: load, two stages of two swaps, store. */
#define CMP_QUAD_CHUNK(V, LD, ST, SWAP, M, off) do { \
    V q0 = LD(r0 + (off)), q1 = LD(r1 + (off)), q2 = LD(r2 + (off)), q3 = LD(r3 + (off)); \
    CMP_FN(SWAP)(&q0, &q1, M(mA)); CMP_FN(SWAP)(&q2, &q3, M(mB)); \
    CMP_FN(SWAP)(&q0, &q2, M(mC)); CMP_FN(SWAP)(&q1, &q3, M(mD)); \
    ST(r0 + (off), q0); ST(r1 + (off), q1); ST(r2 + (off), q2); ST(r3 + (off), q3); \
} while (0)
#define CMP_QUAD_SETUP(BITS) \
    const uint64_t lowmask = (uint64_t)d - 1ULL; \
    const uint64_t tC = pC & (2ULL * (uint64_t)d - 1ULL); \
    const CMP_QV vA = CMP_QSET##BITS(pA & lowmask), vB = CMP_QSET##BITS(pB & lowmask); \
    const CMP_QV vC = CMP_QSET##BITS(tC), vD = CMP_QSET##BITS(tC - (uint64_t)d); \
    const CMP_QF##BITS fA = CMP_QFLIP##BITS((pA >> s) & 1ULL), fB = CMP_QFLIP##BITS((pB >> s) & 1ULL); \
    const CMP_QF##BITS fC = CMP_QFLIP##BITS((pC >> (s + 1)) & 1ULL)
#define CMP_QUAD_MASKS(BITS) \
    const CMP_QM##BITS mA = CMP_QGE##BITS(vi, vA, fA), mB = CMP_QGE##BITS(vi, vB, fB); \
    const CMP_QM##BITS mC = CMP_QGE##BITS(vi, vC, fC), mD = CMP_QGE##BITS(vi, vD, fC)
#define CMP_QID(m) (m)
#define CMP_QLD_Y(p) _mm256_loadu_si256((const __m256i *)(const void *)(p))
#define CMP_QST_Y(p, v) _mm256_storeu_si256((__m256i *)(void *)(p), (v))
#define CMP_QLD_X(p) _mm_loadu_si128((const __m128i *)(const void *)(p))
#define CMP_QST_X(p, v) _mm_storeu_si128((__m128i *)(void *)(p), (v))
#define CMP_QLD_D(p) _mm_loadl_epi64((const __m128i *)(const void *)(p))
#define CMP_QST_D(p, v) _mm_storel_epi64((__m128i *)(void *)(p), (v))

/* Two stages on one element per row. The masks have equal lanes. */
CMP_AINLINE void CMP_FN(cmp_quad_elem)(uint8_t *r0, uint8_t *r1, uint8_t *r2, uint8_t *r3, size_t es,
                                       CMP_QM64 mA, CMP_QM64 mB, CMP_QM64 mC, CMP_QM64 mD) {
    size_t off = 0;
    for (; off + CMP_QV_BYTES <= es; off += CMP_QV_BYTES)
        CMP_QUAD_CHUNK(CMP_QV, CMP_QLD, CMP_QST, qswap64, CMP_QID, off);
#if CMP_BACKEND == 3
    if (off + 32u <= es) {
        CMP_QUAD_CHUNK(__m256i, CMP_QLD_Y, CMP_QST_Y, qswap_y, CMP_QM_Y, off);
        off += 32u;
    }
#endif
#if CMP_BACKEND != 5
    if (off + 16u <= es) {
        CMP_QUAD_CHUNK(__m128i, CMP_QLD_X, CMP_QST_X, qswap_x, CMP_QM_X, off);
        off += 16u;
    }
#endif
    if (off + 8u <= es) {
        CMP_QUAD_CHUNK(__m128i, CMP_QLD_D, CMP_QST_D, qswap_x, CMP_QM_X, off);
        off += 8u;
    }
    if (off < es) {
        const uint8_t gA = CMP_QM_G(mA), gB = CMP_QM_G(mB), gC = CMP_QM_G(mC), gD = CMP_QM_G(mD);
        TTSORT_NOVEC
        for (; off < es; off++) {
            uint8_t b0 = r0[off], b1 = r1[off], b2 = r2[off], b3 = r3[off], t;
            t = (uint8_t)((b0 ^ b1) & gA); b0 ^= t; b1 ^= t;
            t = (uint8_t)((b2 ^ b3) & gB); b2 ^= t; b3 ^= t;
            t = (uint8_t)((b0 ^ b2) & gC); b0 ^= t; b2 ^= t;
            t = (uint8_t)((b1 ^ b3) & gD); b1 ^= t; b3 ^= t;
            r0[off] = b0; r1[off] = b1; r2[off] = b2; r3[off] = b3;
        }
    }
}

/* Rows of whole vectors of 8, 16, 32, or 64-byte elements; the masks are per 64-bit lane. */
CMP_AINLINE void CMP_FN(cmp_quad_rows)(uint8_t *r0, long long d, int es_log, int s,
                                       uint64_t pA, uint64_t pC, uint64_t pB) {
    static const int64_t ramps[4][8] = {
        {0, 1, 2, 3, 4, 5, 6, 7}, {0, 0, 1, 1, 2, 2, 3, 3}, {0, 0, 0, 0, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0, 0, 0}
    };
    const size_t row = (size_t)d << es_log;
    uint8_t *r1 = r0 + row, *r2 = r1 + row, *r3 = r2 + row;
    CMP_QUAD_SETUP(64);
    CMP_QV vi = CMP_QLD(ramps[es_log - 3]);
    const CMP_QV vstep = CMP_QSET64(CMP_QV_BYTES >> es_log);
    for (size_t off = 0; off < row; off += CMP_QV_BYTES) {
        CMP_QUAD_MASKS(64);
        CMP_QUAD_CHUNK(CMP_QV, CMP_QLD, CMP_QST, qswap64, CMP_QID, off);
        vi = CMP_QADD64(vi, vstep);
    }
}
/* 64-bit elements, d >= vector lanes. */
TTSORT_NOINLINE static void CMP_FN(cmp_quad_u64)(uint64_t *x, long long d, int s,
                                                 uint64_t pA, uint64_t pC, uint64_t pB) {
    CMP_FN(cmp_quad_rows)((uint8_t *)x, d, 3, s, pA, pC, pB);
}

/* Elements of any width. */
TTSORT_NOINLINE static void CMP_FN(cmp_quad_bytes)(uint8_t *r0, long long d, size_t es, int s,
                                                   uint64_t pA, uint64_t pC, uint64_t pB) {
    const size_t row = (size_t)d * es;
    uint8_t *r1 = r0 + row, *r2 = r1 + row, *r3 = r2 + row;
    if (d == 1) {
        /* thr is 0 at distance 1, so both of those swaps are the inverted flip bit. */
        const uint64_t c0 = pC & 1ULL, c1 = 1ULL ^ ((pC >> 1) & 1ULL);
        CMP_FN(cmp_quad_elem)(r0, r1, r2, r3, es, CMP_QMASK(1ULL ^ (pA & 1ULL)), CMP_QMASK(1ULL ^ (pB & 1ULL)),
                              CMP_QMASK(c0 ^ c1), CMP_QMASK(c1));
        return;
    }
    if (row >= CMP_QV_BYTES && (es == 16u || es == 32u || es == 64u) && es <= CMP_QV_BYTES) {
        CMP_FN(cmp_quad_rows)(r0, d, es == 16u ? 4 : (es == 32u ? 5 : 6), s, pA, pC, pB);
        return;
    }
    CMP_QUAD_SETUP(64);
    CMP_QV vi = CMP_QSET64(0);
    const CMP_QV vone = CMP_QSET64(1);
    for (long long i = 0; i < d; i++) {
        CMP_QUAD_MASKS(64);
        CMP_FN(cmp_quad_elem)(r0, r1, r2, r3, es, mA, mB, mC, mD);
        r0 += es; r1 += es; r2 += es; r3 += es;
        vi = CMP_QADD64(vi, vone);
    }
}

/* 32-bit elements, d >= vector lanes and 2 * d below 2^31. */
TTSORT_NOINLINE static void CMP_FN(cmp_quad_u32)(uint32_t *x, long long d, int s,
                                                 uint64_t pA, uint64_t pC, uint64_t pB) {
    static const int32_t ramp[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    uint32_t *r0 = x, *r1 = x + d, *r2 = r1 + d, *r3 = r2 + d;
    CMP_QUAD_SETUP(32);
    CMP_QV vi = CMP_QLD(ramp);
    const CMP_QV vstep = CMP_QSET32(CMP_QV_BYTES / 4);
    for (long long i = 0; i < d; i += CMP_QV_BYTES / 4) {
        CMP_QUAD_MASKS(32);
        CMP_QUAD_CHUNK(CMP_QV, CMP_QLD, CMP_QST, CMP_QSWAP32, CMP_QID, i);
        vi = CMP_QADD32(vi, vstep);
    }
}
#else
#define CMP_HAS_QUAD 0
#endif

/* Innermost stages of the 32- and 64-bit leaves on AVX2 and AVX-512, one batch of marks at a
 * time. Bytes hold everything until the end: a multiply-free prefix sum gives the count q after
 * each mark, every stage becomes a source-position vector, the vectors are composed by in-lane
 * byte shuffles, and one register permute per element vector applies the result.
 *
 * In a block at offset b with half length d = 1 << s and pM = q[b + d - 1], offset i swaps when
 * bit s of pM + (d - 1 - i) is clear, which equals (i >= pM mod d) ^ bit_s(pM). The source of
 * position j is therefore (j ^ d) ^ ((pM + d - 1 - i) & d). */
#if CMP_BACKEND == 2 || CMP_BACKEND == 3
#define CMP_BI16(f) f(0), f(1), f(2), f(3), f(4), f(5), f(6), f(7), \
                    f(8), f(9), f(10), f(11), f(12), f(13), f(14), f(15)
#define CMP_BI_SEL(j, d) (char)(((j) & ~(2 * (d) - 1)) + (d) - 1)
#define CMP_BI_ADD(j, d) (char)((d) - 1 - ((j) & ((d) - 1)))
#define CMP_BI_ALT(j, d) (char)((j) ^ (d))
#define CMP_BI_SEL1(j) CMP_BI_SEL(j, 1)
#define CMP_BI_ALT1(j) CMP_BI_ALT(j, 1)
#define CMP_BI_SEL2(j) CMP_BI_SEL(j, 2)
#define CMP_BI_ADD2(j) CMP_BI_ADD(j, 2)
#define CMP_BI_ALT2(j) CMP_BI_ALT(j, 2)
#define CMP_BI_SEL4(j) CMP_BI_SEL(j, 4)
#define CMP_BI_ADD4(j) CMP_BI_ADD(j, 4)
#define CMP_BI_ALT4(j) CMP_BI_ALT(j, 4)
#define CMP_BI_SEL8(j) CMP_BI_SEL(j, 8)
#define CMP_BI_ADD8(j) CMP_BI_ADD(j, 8)
#define CMP_BI_ALT8(j) CMP_BI_ALT(j, 8)
#define CMP_BI_QW(j)   (char)((j) & 8)
#if CMP_BACKEND == 3
#define CMP_BV            __m512i
#define CMP_BV_BYTES      64
#define CMP_BV_C16(f)     _mm512_broadcast_i32x4(_mm_setr_epi8(CMP_BI16(f)))
#define CMP_BV_LD(p)      _mm512_loadu_si512((const void *)(p))
#define CMP_BV_SET8(c)    _mm512_set1_epi8((char)(c))
#define CMP_BV_SET64(c)   _mm512_set1_epi64((int64_t)(c))
#define CMP_BV_MIN8       _mm512_min_epu8
#define CMP_BV_ADD8       _mm512_add_epi8
#define CMP_BV_ADD64      _mm512_add_epi64
#define CMP_BV_SUB64      _mm512_sub_epi64
#define CMP_BV_SLL64      _mm512_slli_epi64
#define CMP_BV_SRL64      _mm512_srli_epi64
#define CMP_BV_SHUF8      _mm512_shuffle_epi8
#define CMP_BV_XORAND(a, b, c) _mm512_ternarylogic_epi64((a), (b), (c), 0x78)
#else
#define CMP_BV            __m256i
#define CMP_BV_BYTES      32
#define CMP_BV_C16(f)     _mm256_broadcastsi128_si256(_mm_setr_epi8(CMP_BI16(f)))
#define CMP_BV_LD(p)      _mm256_loadu_si256((const __m256i *)(const void *)(p))
#define CMP_BV_SET8(c)    _mm256_set1_epi8((char)(c))
#define CMP_BV_SET64(c)   _mm256_set1_epi64x((int64_t)(c))
#define CMP_BV_MIN8       _mm256_min_epu8
#define CMP_BV_ADD8       _mm256_add_epi8
#define CMP_BV_ADD64      _mm256_add_epi64
#define CMP_BV_SUB64      _mm256_sub_epi64
#define CMP_BV_SLL64      _mm256_slli_epi64
#define CMP_BV_SRL64      _mm256_srli_epi64
#define CMP_BV_SHUF8      _mm256_shuffle_epi8
#define CMP_BV_XORAND(a, b, c) _mm256_xor_si256((a), _mm256_and_si256((b), (c)))
#endif

/* Prefix counts of one batch. *part holds them within each 8-byte group, *excl and *incl hold
 * the running count before and after each group, and *run advances past the batch. Returns the
 * full counts modulo 256. */
CMP_AINLINE CMP_BV CMP_FN(cmp_batch_prefix)(CMP_BV marks, CMP_BV *run, CMP_BV *part,
                                            CMP_BV *excl, CMP_BV *incl) {
    CMP_BV one = CMP_BV_SET8(1);
#if CMP_BACKEND == 3
    CMP_NO_PBLEND(one); /* Clang turns min(m, 1) into a masked load of ones. */
#endif
    CMP_BV p = CMP_BV_MIN8(marks, one);
    p = CMP_BV_ADD8(p, CMP_BV_SLL64(p, 8));
    p = CMP_BV_ADD8(p, CMP_BV_SLL64(p, 16));
    p = CMP_BV_ADD8(p, CMP_BV_SLL64(p, 32));
    const CMP_BV t = CMP_BV_SRL64(p, 56);
#if CMP_BACKEND == 3
    CMP_BV a = _mm512_add_epi64(t, _mm512_bslli_epi128(t, 8));
    a = _mm512_add_epi64(a, _mm512_maskz_permutexvar_epi64(0xFC, _mm512_setr_epi64(0, 0, 1, 1, 3, 3, 5, 5), a));
    a = _mm512_add_epi64(a, _mm512_maskz_permutexvar_epi64(0xF0, _mm512_setr_epi64(0, 0, 0, 0, 1, 1, 3, 3), a));
    a = _mm512_add_epi64(a, *run);
    *run = _mm512_permutexvar_epi64(_mm512_set1_epi64(7), a);
#else
    CMP_BV a = _mm256_add_epi64(t, _mm256_slli_si256(t, 8));
    a = _mm256_add_epi64(a, _mm256_blend_epi32(_mm256_setzero_si256(), _mm256_permute4x64_epi64(a, 0x55), 0xF0));
    a = _mm256_add_epi64(a, *run);
    *run = _mm256_permute4x64_epi64(a, 0xFF);
#endif
    *part = p;
    *incl = a;
    *excl = CMP_BV_SUB64(a, t);
    return CMP_BV_ADD8(p, CMP_BV_SHUF8(*excl, CMP_BV_C16(CMP_BI_QW)));
}

/* Source positions, within 16-byte lanes, after the first stages stages. */
CMP_AINLINE CMP_BV CMP_FN(cmp_batch_index)(CMP_BV q, int stages) {
    CMP_BV w = CMP_BV_SHUF8(q, CMP_BV_C16(CMP_BI_SEL1));
    CMP_BV ix = CMP_BV_XORAND(CMP_BV_C16(CMP_BI_ALT1), w, CMP_BV_SET8(1));
    w = CMP_BV_ADD8(CMP_BV_SHUF8(q, CMP_BV_C16(CMP_BI_SEL2)), CMP_BV_C16(CMP_BI_ADD2));
    ix = CMP_BV_SHUF8(ix, CMP_BV_XORAND(CMP_BV_C16(CMP_BI_ALT2), w, CMP_BV_SET8(2)));
    if (stages >= 3) {
        w = CMP_BV_ADD8(CMP_BV_SHUF8(q, CMP_BV_C16(CMP_BI_SEL4)), CMP_BV_C16(CMP_BI_ADD4));
        ix = CMP_BV_SHUF8(ix, CMP_BV_XORAND(CMP_BV_C16(CMP_BI_ALT4), w, CMP_BV_SET8(4)));
    }
    if (stages >= 4) {
        w = CMP_BV_ADD8(CMP_BV_SHUF8(q, CMP_BV_C16(CMP_BI_SEL8)), CMP_BV_C16(CMP_BI_ADD8));
        ix = CMP_BV_SHUF8(ix, CMP_BV_XORAND(CMP_BV_C16(CMP_BI_ALT8), w, CMP_BV_SET8(8)));
    }
    return ix;
}

/* One batch of 32-bit elements in blocks of one vector; len is at most the batch and stores
 * len / lanes vectors. The running count after each block goes to P. */
CMP_AINLINE void CMP_FN(cmp_batch_u32)(uint32_t *x, CMP_BV marks, long long len,
                                       CMP_BV *run, uint32_t *P, uint8_t *ib) {
    CMP_BV part, excl, incl;
    const CMP_BV q = CMP_FN(cmp_batch_prefix)(marks, run, &part, &excl, &incl);
#if CMP_BACKEND == 3
    _mm512_store_si512((void *)ib, CMP_FN(cmp_batch_index)(q, 4));
    _mm_storeu_si128((__m128i *)(void *)P, _mm512_castsi512_si128(
        _mm512_permutexvar_epi32(_mm512_castsi128_si512(_mm_setr_epi32(2, 6, 10, 14)), incl)));
    for (long long i = 0; i < len; i += 16) {
        const __m512i ix = _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i *)(const void *)(ib + i)));
        const __m512i v = _mm512_loadu_si512((const void *)(x + i));
        _mm512_storeu_si512((void *)(x + i), _mm512_permutexvar_epi32(ix, v));
    }
#else
    _mm256_store_si256((__m256i *)(void *)ib, CMP_FN(cmp_batch_index)(q, 3));
    _mm_storeu_si128((__m128i *)(void *)P, _mm256_castsi256_si128(
        _mm256_permutevar8x32_epi32(incl, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6))));
    for (long long i = 0; i < len; i += 8) {
        const __m256i ix = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(const void *)(ib + i)));
        const __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(x + i));
        _mm256_storeu_si256((__m256i *)(void *)(x + i), _mm256_permutevar8x32_epi32(v, ix));
    }
#endif
}

/* The same for 64-bit elements. */
CMP_AINLINE void CMP_FN(cmp_batch_u64)(uint64_t *x, CMP_BV marks, long long len,
                                       CMP_BV *run, uint32_t *P, uint8_t *ib) {
    CMP_BV part, excl, incl;
    const CMP_BV q = CMP_FN(cmp_batch_prefix)(marks, run, &part, &excl, &incl);
#if CMP_BACKEND == 3
    _mm512_store_si512((void *)ib, CMP_FN(cmp_batch_index)(q, 3));
    _mm256_storeu_si256((__m256i *)(void *)P, _mm512_cvtepi64_epi32(incl));
    for (long long i = 0; i < len; i += 8) {
        const __m512i ix = _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(const void *)(ib + i)));
        const __m512i v = _mm512_loadu_si512((const void *)(x + i));
        _mm512_storeu_si512((void *)(x + i), _mm512_permutexvar_epi64(ix, v));
    }
#else
    /* A block is four elements: P takes the count after bytes 3 and 7 of every group, and each
     * position turns into the positions of its two 32-bit halves. */
    const __m256i pick = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(3, -1, -1, -1, 7, -1, -1, -1, 11, -1, -1, -1, 15, -1, -1, -1));
    _mm256_storeu_si256((__m256i *)(void *)P,
        _mm256_add_epi32(_mm256_shuffle_epi8(part, pick), _mm256_shuffle_epi32(excl, 0xA0)));
    __m256i ix2 = CMP_FN(cmp_batch_index)(q, 2);
    ix2 = _mm256_add_epi8(ix2, ix2);
    const __m256i ix3 = _mm256_or_si256(ix2, _mm256_set1_epi8(1));
    const __m256i lo = _mm256_unpacklo_epi8(ix2, ix3), hi = _mm256_unpackhi_epi8(ix2, ix3);
    _mm256_store_si256((__m256i *)(void *)ib, _mm256_permute2x128_si256(lo, hi, 0x20));
    _mm256_store_si256((__m256i *)(void *)(ib + 32), _mm256_permute2x128_si256(lo, hi, 0x31));
    for (long long i = 0; i < len; i += 4) {
        const __m256i ix = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(const void *)(ib + 2 * i)));
        const __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(x + i));
        _mm256_storeu_si256((__m256i *)(void *)(x + i), _mm256_permutevar8x32_epi32(v, ix));
    }
#endif
}

/* 4, 8, 16, or, for AVX-512, 32 marks, zero-extended to a batch. */
CMP_AINLINE CMP_BV CMP_FN(cmp_marks_short)(const uint8_t *marks, long long size) {
    __m128i m;
#if CMP_BACKEND == 3
    if (size == 32) return _mm512_zextsi256_si512(_mm256_loadu_si256((const __m256i *)(const void *)marks));
#endif
    if (size == 16) {
        m = _mm_loadu_si128((const __m128i *)(const void *)marks);
    } else if (size == 8) {
        m = _mm_loadl_epi64((const __m128i *)(const void *)marks);
    } else {
        int32_t w;
        memcpy(&w, marks, 4);
        m = _mm_cvtsi32_si128(w);
    }
#if CMP_BACKEND == 3
    return _mm512_zextsi128_si512(m);
#else
    return _mm256_inserti128_si256(_mm256_setzero_si256(), m, 0);
#endif
}

/* All batches of a leaf. Sizes stay below 2^31, so the 32-bit difference of the first and last
 * count is the number of marks. */
#define CMP_DEF_LEAF_INNER(NAME, TY, BATCH, LANES) \
CMP_AINLINE uint64_t CMP_FN(NAME)(TY *x, const uint8_t *marks, long long size, uint64_t z, uint32_t *P) { \
    TTSORT_ALIGN64 uint8_t ib[64]; \
    CMP_BV run = CMP_BV_SET64(z); \
    if (size < CMP_BV_BYTES) { \
        CMP_FN(BATCH)(x, CMP_FN(cmp_marks_short)(marks, size), size, &run, P, ib); \
    } else { \
        for (long long c = 0; c < size; c += CMP_BV_BYTES) \
            CMP_FN(BATCH)(x + c, CMP_BV_LD(marks + c), CMP_BV_BYTES, &run, P + c / (LANES), ib); \
    } \
    ttsort_secure_zero(ib, sizeof ib); \
    return (uint64_t)(uint32_t)(P[size / (LANES) - 1] - (uint32_t)z); \
}
CMP_DEF_LEAF_INNER(cmp_leaf_inner_u32, uint32_t, cmp_batch_u32, CMP_BV_BYTES / 4)
CMP_DEF_LEAF_INNER(cmp_leaf_inner_u64, uint64_t, cmp_batch_u64, CMP_BV_BYTES / 8)
#undef CMP_DEF_LEAF_INNER
#endif

/* u32 compaction. */

/* Vertical SIMD outer swap pass: for i in [0, len), cswap(a[i], b[i], (i >= thr) ^ flip). */
TTSORT_NOINLINE static void CMP_FN(cmp_outer_u32)(uint32_t *a, uint32_t *b, long long len,
                                  uint64_t thr, uint32_t flip) {
    long long i = 0;
#if CMP_BACKEND == 3
    /* AVX-512F: 16 u32 pairs per iteration (128 bytes/iter). */
    __mmask16 fmask = (__mmask16)((0u - (flip & 1u)) ^ ttsort_optblocker_32);
    if (len <= 0x40000000LL) {
        __m512i v_idx  = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
        __m512i v_step = _mm512_set1_epi32(16);
        __m512i v_thr  = _mm512_set1_epi32((int32_t)(uint32_t)thr);
        for (; i + 16 <= len; i += 16) {
            __mmask16 m = _mm512_cmpge_epu32_mask(v_idx, v_thr) ^ fmask;
            CMP_FN(cswap_v512_u32)(a + i, b + i, m);
            v_idx = _mm512_add_epi32(v_idx, v_step);
        }
    }
#elif CMP_BACKEND == 2
    /* AVX2: 8 u32 pairs per iteration (64 bytes/iter), zero vpblendvb. */
    if (len <= 0x40000000LL) {
        __m256i v_idx  = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        __m256i v_step = _mm256_set1_epi32(8);
        __m256i v_thr  = _mm256_set1_epi32((int32_t)(uint32_t)thr);
        /* (idx >= thr) ^ flip == !(thr > idx) ^ flip == (thr > idx) ^ (!flip ? -1 : 0) */
        uint32_t finv = (0u - ((flip & 1u) ^ 1u)) ^ ttsort_optblocker_32;
        __m256i v_finv = _mm256_set1_epi32((int32_t)finv);
        for (; i + 8 <= len; i += 8) {
            __m256i m  = _mm256_xor_si256(_mm256_cmpgt_epi32(v_thr, v_idx), v_finv);
            __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
            __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
            __m256i d  = _mm256_and_si256(_mm256_xor_si256(va, vb), m);
            CMP_NO_PBLEND(d);
            _mm256_storeu_si256((__m256i *)(a + i), _mm256_xor_si256(va, d));
            _mm256_storeu_si256((__m256i *)(b + i), _mm256_xor_si256(vb, d));
            v_idx = _mm256_add_epi32(v_idx, v_step);
        }
    }
#elif CMP_BACKEND == 4
    /* NEON: 4 u32 pairs per iteration. */
    if (len <= 0x40000000LL) {
        static const uint32_t ramp4[4] = {0u, 1u, 2u, 3u};
        uint32x4_t v_idx  = vld1q_u32(ramp4);
        uint32x4_t v_step = vdupq_n_u32(4u);
        uint32x4_t v_thr  = vdupq_n_u32((uint32_t)thr);
        uint32x4_t v_flip = vdupq_n_u32((0u - (flip & 1u)) ^ ttsort_optblocker_32);
        for (; i + 4 <= len; i += 4) {
            uint32x4_t m  = veorq_u32(vcgeq_u32(v_idx, v_thr), v_flip);
            uint32x4_t va = vld1q_u32(a + i);
            uint32x4_t vb = vld1q_u32(b + i);
            vst1q_u32(a + i, vbslq_u32(m, vb, va));
            vst1q_u32(b + i, vbslq_u32(m, va, vb));
            v_idx = vaddq_u32(v_idx, v_step);
        }
    }
#elif CMP_BACKEND == 5
    /* SSE4.2: 4 u32 pairs per iteration, zero pblendvb. */
    if (len <= 0x40000000LL) {
        __m128i v_idx  = _mm_setr_epi32(0, 1, 2, 3);
        __m128i v_step = _mm_set1_epi32(4);
        __m128i v_thr  = _mm_set1_epi32((int32_t)(uint32_t)thr);
        uint32_t finv  = (0u - ((flip & 1u) ^ 1u)) ^ ttsort_optblocker_32;
        __m128i v_finv = _mm_set1_epi32((int32_t)finv);
        for (; i + 4 <= len; i += 4) {
            __m128i m  = _mm_xor_si128(_mm_cmpgt_epi32(v_thr, v_idx), v_finv);
            __m128i va = _mm_loadu_si128((const __m128i *)(a + i));
            __m128i vb = _mm_loadu_si128((const __m128i *)(b + i));
            __m128i d  = _mm_and_si128(_mm_xor_si128(va, vb), m);
            CMP_NO_PBLEND(d);
            _mm_storeu_si128((__m128i *)(a + i), _mm_xor_si128(va, d));
            _mm_storeu_si128((__m128i *)(b + i), _mm_xor_si128(vb, d));
            v_idx = _mm_add_epi32(v_idx, v_step);
        }
    }
#elif CMP_BACKEND == 6
    /* WASM128: 4 u32 pairs per iteration. */
    if (len <= 0x40000000LL) {
        v128_t v_idx  = wasm_u32x4_make(0u, 1u, 2u, 3u);
        v128_t v_step = wasm_u32x4_splat(4u);
        v128_t v_thr  = wasm_u32x4_splat((uint32_t)thr);
        v128_t v_flip = wasm_u32x4_splat((0u - (flip & 1u)) ^ ttsort_optblocker_32);
        for (; i + 4 <= len; i += 4) {
            v128_t m  = wasm_v128_xor(wasm_u32x4_ge(v_idx, v_thr), v_flip);
            v128_t va = wasm_v128_load(a + i);
            v128_t vb = wasm_v128_load(b + i);
            wasm_v128_store(a + i, wasm_v128_bitselect(vb, va, m));
            wasm_v128_store(b + i, wasm_v128_bitselect(va, vb, m));
            v_idx = wasm_i32x4_add(v_idx, v_step);
        }
    }
#elif CMP_BACKEND == 8
    /* RVV: native wide u32 pairs per iteration. */
    if (len <= 0x40000000LL) {
        size_t vl = __riscv_vsetvlmax_e32m1();
        long long w = (long long)vl;
        vuint32m1_t v_idx = __riscv_vid_v_u32m1(vl);
        vbool32_t v_fl = __riscv_vmsne_vx_u32m1_b32(
            __riscv_vmv_v_x_u32m1((flip & 1u) ^ ttsort_optblocker_32, vl), 0u, vl);
        for (; i + w <= len; i += w) {
            vbool32_t m = __riscv_vmxor_mm_b32(__riscv_vmsgeu_vx_u32m1_b32(v_idx, (uint32_t)thr, vl), v_fl, vl);
            vuint32m1_t va = __riscv_vle32_v_u32m1(a + i, vl);
            vuint32m1_t vb = __riscv_vle32_v_u32m1(b + i, vl);
            __riscv_vse32_v_u32m1(a + i, __riscv_vmerge_vvm_u32m1(va, vb, m, vl), vl);
            __riscv_vse32_v_u32m1(b + i, __riscv_vmerge_vvm_u32m1(vb, va, m, vl), vl);
            v_idx = __riscv_vadd_vx_u32m1(v_idx, (uint32_t)vl, vl);
        }
    }
#endif
    for (; i < len; i++) {
        uint32_t sw = (uint32_t)ttsort_ct_ge_u64((uint64_t)i, thr) ^ (flip & 1u);
        CMP_FN(cswap_u32)(&a[i], &b[i], sw);
    }
}

/* Scalar power-of-2 ORCompact for small sizes (size <= 16). */
TTSORT_NOINLINE static uint64_t CMP_FN(cmp_pow2_small_u32)(uint32_t *x, const uint8_t *marks,
                                           long long size, uint64_t z) {
    CMP_POW2_SMALL_SCALAR(uint32_t, CMP_FN(cswap_u32), x, marks, size, z);
}

/* L1-resident power-of-2 ORCompact leaf for u32 with fused inner butterfly. */
TTSORT_NOINLINE static uint64_t CMP_FN(cmp_pow2_u32_leaf)(uint32_t *x, const uint8_t *marks,
                                                          long long size, uint64_t z) {
#if CMP_BACKEND == 3 || CMP_BACKEND == 2
#if CMP_BACKEND == 3
    const int start_s = 4, shift_l = 4;
    uint32_t P_vec[256];
#else
    const int start_s = 3, shift_l = 3;
    uint32_t P_vec[512];
#endif
    const long long start_d = 1LL << start_s;
    if (size < start_d) return CMP_FN(cmp_pow2_small_u32)(x, marks, size, z);
    const uint64_t running = z + CMP_FN(cmp_leaf_inner_u32)(x, marks, size, z, P_vec);
    if (size == start_d) { ttsort_secure_zero(P_vec, 32); return running - z; }
    /* A short batch writes counts past the ones the stages below wipe. */
    if (size < CMP_BV_BYTES) ttsort_secure_zero(P_vec + (size >> shift_l), 32);
#elif CMP_BACKEND == 4
    if (size < 4) return CMP_FN(cmp_pow2_small_u32)(x, marks, size, z);
    uint32_t P_vec[512];
    uint64_t running = z;
    static const uint32_t bits4[4] = {1u, 2u, 4u, 8u};
    const uint32x4_t v_bits = vld1q_u32(bits4);
    for (long long c = 0; c < size; c += 4) {
        uint64_t q1 = running + (uint64_t)ttsort_ct_norm_mark(marks[c + 0]);
        uint64_t q2 = q1 + (uint64_t)ttsort_ct_norm_mark(marks[c + 1]);
        uint64_t q3 = q2 + (uint64_t)ttsort_ct_norm_mark(marks[c + 2]);
        uint64_t q4 = q3 + (uint64_t)ttsort_ct_norm_mark(marks[c + 3]);
        running = q4;
        P_vec[c >> 2] = (uint32_t)running;

        uint32x4_t v = vld1q_u32(x + c);
        uint32_t t0 = (1u ^ ((uint32_t)q1 & 1u)) | ((1u ^ ((uint32_t)q3 & 1u)) << 2);
        uint32_t bm0 = (t0 | (t0 << 1)) ^ ttsort_optblocker_32;
        v = vbslq_u32(vtstq_u32(vdupq_n_u32(bm0), v_bits), vrev64q_u32(v), v);
        uint32_t t1 = (1u ^ ((uint32_t)q2 & 1u) ^ (((uint32_t)q2 >> 1) & 1u))
                    | ((1u ^ (((uint32_t)q2 >> 1) & 1u)) << 1);
        uint32_t bm1 = (t1 | (t1 << 2)) ^ ttsort_optblocker_32;
        v = vbslq_u32(vtstq_u32(vdupq_n_u32(bm1), v_bits), vextq_u32(v, v, 2), v);
        vst1q_u32(x + c, v);
    }
    const int start_s = 2;
    const long long start_d = 4;
    const int shift_l = 2;
#elif CMP_BACKEND == 5
    if (size < 4) return CMP_FN(cmp_pow2_small_u32)(x, marks, size, z);
    uint32_t P_vec[512];
    const uint32_t ob = ttsort_optblocker_32;
    uint64_t running = z;
    const __m128i v_bits = _mm_setr_epi32(1, 2, 4, 8);
    for (long long c = 0; c < size; c += 4) {
        uint64_t q1 = running + (uint64_t)ttsort_ct_norm_mark(marks[c + 0]);
        uint64_t q2 = q1 + (uint64_t)ttsort_ct_norm_mark(marks[c + 1]);
        uint64_t q3 = q2 + (uint64_t)ttsort_ct_norm_mark(marks[c + 2]);
        uint64_t q4 = q3 + (uint64_t)ttsort_ct_norm_mark(marks[c + 3]);
        running = q4;
        P_vec[c >> 2] = (uint32_t)running;

        __m128i v = _mm_loadu_si128((const __m128i *)(x + c));
        uint32_t t0 = (1u ^ ((uint32_t)q1 & 1u)) | ((1u ^ ((uint32_t)q3 & 1u)) << 2);
        uint32_t bm0 = (t0 | (t0 << 1)) ^ ob;
        __m128i m0 = _mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi32((int32_t)bm0), v_bits), v_bits);
        __m128i p0 = _mm_shuffle_epi32(v, 0xB1);
        __m128i d0 = _mm_and_si128(_mm_xor_si128(v, p0), m0);
        CMP_NO_PBLEND(d0);
        v = _mm_xor_si128(v, d0);

        uint32_t t1 = (1u ^ ((uint32_t)q2 & 1u) ^ (((uint32_t)q2 >> 1) & 1u))
                    | ((1u ^ (((uint32_t)q2 >> 1) & 1u)) << 1);
        uint32_t bm1 = (t1 | (t1 << 2)) ^ ob;
        __m128i m1 = _mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi32((int32_t)bm1), v_bits), v_bits);
        __m128i p1 = _mm_shuffle_epi32(v, 0x4E);
        __m128i d1 = _mm_and_si128(_mm_xor_si128(v, p1), m1);
        CMP_NO_PBLEND(d1);
        v = _mm_xor_si128(v, d1);

        _mm_storeu_si128((__m128i *)(x + c), v);
    }
    const int start_s = 2;
    const long long start_d = 4;
    const int shift_l = 2;
#elif CMP_BACKEND == 6
    if (size < 4) return CMP_FN(cmp_pow2_small_u32)(x, marks, size, z);
    uint32_t P_vec[512];
    uint64_t running = z;
    const v128_t v_bits = wasm_u32x4_make(1u, 2u, 4u, 8u);
    for (long long c = 0; c < size; c += 4) {
        uint64_t q1 = running + (uint64_t)ttsort_ct_norm_mark(marks[c + 0]);
        uint64_t q2 = q1 + (uint64_t)ttsort_ct_norm_mark(marks[c + 1]);
        uint64_t q3 = q2 + (uint64_t)ttsort_ct_norm_mark(marks[c + 2]);
        uint64_t q4 = q3 + (uint64_t)ttsort_ct_norm_mark(marks[c + 3]);
        running = q4;
        P_vec[c >> 2] = (uint32_t)running;

        v128_t v = wasm_v128_load(x + c);
        uint32_t t0 = (1u ^ ((uint32_t)q1 & 1u)) | ((1u ^ ((uint32_t)q3 & 1u)) << 2);
        uint32_t bm0 = (t0 | (t0 << 1)) ^ ttsort_optblocker_32;
        v128_t m0 = wasm_i32x4_eq(wasm_v128_and(wasm_u32x4_splat(bm0), v_bits), v_bits);
        v = wasm_v128_bitselect(wasm_i32x4_shuffle(v, v, 1, 0, 3, 2), v, m0);

        uint32_t t1 = (1u ^ ((uint32_t)q2 & 1u) ^ (((uint32_t)q2 >> 1) & 1u))
                    | ((1u ^ (((uint32_t)q2 >> 1) & 1u)) << 1);
        uint32_t bm1 = (t1 | (t1 << 2)) ^ ttsort_optblocker_32;
        v128_t m1 = wasm_i32x4_eq(wasm_v128_and(wasm_u32x4_splat(bm1), v_bits), v_bits);
        v = wasm_v128_bitselect(wasm_i32x4_shuffle(v, v, 2, 3, 0, 1), v, m1);

        wasm_v128_store(x + c, v);
    }
    const int start_s = 2;
    const long long start_d = 4;
    const int shift_l = 2;
#else
    if (size <= 16) return CMP_FN(cmp_pow2_small_u32)(x, marks, size, z);
    uint32_t P_vec[256];
    uint64_t running = z;
    for (long long c = 0; c < size; c += 16) {
        uint64_t m_c = CMP_FN(cmp_pow2_small_u32)(x + c, marks + c, 16, running);
        running += m_c;
        P_vec[c >> 4] = (uint32_t)running;
    }
    const int start_s = 4;
    const long long start_d = 16;
    const int shift_l = 4;
#endif

#if CMP_HAS_QUAD
    /* A single outer stage has nothing to pair with and keeps the plain loop. */
    if (size >= 4 * start_d) {
        CMP_OUTER_QUADS(start_s, start_d, shift_l,
                        CMP_FN(cmp_outer_u32)(x + b, x + b + d, d, thr, flip),
                        CMP_FN(cmp_quad_u32)(x + b, d, s, pA, pC, pB));
        return running - z;
    }
#endif
    CMP_OUTER_STAGES(start_s, start_d, shift_l,
                     CMP_FN(cmp_outer_u32)(x + b, x + b + d, d, thr, flip));
    return running - z;
}

#if (CMP_BACKEND == 4) || (CMP_BACKEND == 5) || (CMP_BACKEND == 6)
#define CMP_U32_LEAF_MAX 2048LL
#else
#define CMP_U32_LEAF_MAX 4096LL
#endif

/* Largest block the four-way pass takes: its 32-bit compares need offsets below 2^31. Larger
 * blocks halve first. Tests lower it to reach that path without gigabytes of input. */
#ifndef TTSORT_COMPACT_QUAD_MAX
#define TTSORT_COMPACT_QUAD_MAX 0x40000000LL
#endif

/* Cache-oblivious recursive ORCompact for power-of-2 u32 blocks. */
static uint64_t CMP_FN(cmp_pow2_u32)(uint32_t *x, const uint8_t *marks,
                                     long long size, uint64_t z) {
    if (size <= CMP_U32_LEAF_MAX) {
        return CMP_FN(cmp_pow2_u32_leaf)(x, marks, size, z);
    }
#if CMP_HAS_QUAD
    if (size <= TTSORT_COMPACT_QUAD_MAX) {
        const long long quarter = size >> 2;
        uint64_t pA = z + CMP_FN(cmp_pow2_u32)(x, marks, quarter, z);
        uint64_t pC = pA + CMP_FN(cmp_pow2_u32)(x + quarter, marks + quarter, quarter, pA);
        uint64_t pB = pC + CMP_FN(cmp_pow2_u32)(x + 2 * quarter, marks + 2 * quarter, quarter, pC);
        uint64_t end = pB + CMP_FN(cmp_pow2_u32)(x + 3 * quarter, marks + 3 * quarter, quarter, pB);
        CMP_FN(cmp_quad_u32)(x, quarter, ttsort_ctz64((uint64_t)quarter), pA, pC, pB);
        return end - z;
    }
#endif
    long long half = size >> 1;
    uint64_t mL = CMP_FN(cmp_pow2_u32)(x, marks, half, z);
    uint64_t pM = z + mL;
    uint64_t mR = CMP_FN(cmp_pow2_u32)(x + half, marks + half, half, pM);
    uint64_t thr = pM & (uint64_t)(half - 1);
    uint32_t flip = (uint32_t)((pM >> ttsort_ctz64((uint64_t)half)) & 1ULL);
    CMP_FN(cmp_outer_u32)(x, x + half, half, thr, flip);
    return mL + mR;
}

long long CMP_FN(compact_u32)(uint32_t *x, const uint8_t *marks, long long n) {
    if (n <= 0) return 0;
    CMP_ASC_DECOMP(CMP_FN(cmp_pow2_u32)(x + l, marks + l, size, z),
                   CMP_FN(cmp_outer_u32)(x, x + size, l, mL, 0u));
}

/* u64 compaction. */

TTSORT_NOINLINE static void CMP_FN(cmp_outer_u64)(uint64_t *a, uint64_t *b, long long len,
                                  uint64_t thr, uint32_t flip) {
    long long i = 0;
#if CMP_BACKEND == 3
    __mmask8 fmask = (__mmask8)((0u - (flip & 1u)) ^ ttsort_optblocker_32);
    __m512i v_idx  = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    __m512i v_step = _mm512_set1_epi64(8);
    __m512i v_thr  = _mm512_set1_epi64((int64_t)thr);
    for (; i + 8 <= len; i += 8) {
        __mmask8 m = _mm512_cmpge_epu64_mask(v_idx, v_thr) ^ fmask;
        CMP_FN(cswap_v512_u64)(a + i, b + i, m);
        v_idx = _mm512_add_epi64(v_idx, v_step);
    }
#elif CMP_BACKEND == 2
    __m256i v_idx  = _mm256_setr_epi64x(0, 1, 2, 3);
    __m256i v_step = _mm256_set1_epi64x(4);
    __m256i v_thr  = _mm256_set1_epi64x((int64_t)thr);
    uint64_t finv64 = (0ULL - (uint64_t)((flip & 1u) ^ 1u)) ^ ttsort_optblocker_64;
    __m256i v_finv = _mm256_set1_epi64x((int64_t)finv64);
    for (; i + 4 <= len; i += 4) {
        __m256i m  = _mm256_xor_si256(_mm256_cmpgt_epi64(v_thr, v_idx), v_finv);
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i d  = _mm256_and_si256(_mm256_xor_si256(va, vb), m);
        CMP_NO_PBLEND(d);
        _mm256_storeu_si256((__m256i *)(a + i), _mm256_xor_si256(va, d));
        _mm256_storeu_si256((__m256i *)(b + i), _mm256_xor_si256(vb, d));
        v_idx = _mm256_add_epi64(v_idx, v_step);
    }
#elif CMP_BACKEND == 4
    static const uint64_t ramp2[2] = {0ULL, 1ULL};
    uint64x2_t v_idx  = vld1q_u64(ramp2);
    uint64x2_t v_step = vdupq_n_u64(2ULL);
    uint64x2_t v_thr  = vdupq_n_u64(thr);
    uint64x2_t v_flip = vdupq_n_u64((0ULL - (uint64_t)(flip & 1u)) ^ ttsort_optblocker_64);
    for (; i + 2 <= len; i += 2) {
        uint64x2_t m  = veorq_u64(vcgeq_u64(v_idx, v_thr), v_flip);
        uint64x2_t va = vld1q_u64(a + i);
        uint64x2_t vb = vld1q_u64(b + i);
        vst1q_u64(a + i, vbslq_u64(m, vb, va));
        vst1q_u64(b + i, vbslq_u64(m, va, vb));
        v_idx = vaddq_u64(v_idx, v_step);
    }
#elif CMP_BACKEND == 5
    __m128i v_idx  = _mm_set_epi64x(1, 0);
    __m128i v_step = _mm_set1_epi64x(2);
    __m128i v_thr  = _mm_set1_epi64x((int64_t)thr);
    uint64_t finv64 = (0ULL - (uint64_t)((flip & 1u) ^ 1u)) ^ ttsort_optblocker_64;
    __m128i v_finv = _mm_set1_epi64x((int64_t)finv64);
    for (; i + 2 <= len; i += 2) {
        __m128i m  = _mm_xor_si128(_mm_cmpgt_epi64(v_thr, v_idx), v_finv);
        __m128i va = _mm_loadu_si128((const __m128i *)(a + i));
        __m128i vb = _mm_loadu_si128((const __m128i *)(b + i));
        __m128i d  = _mm_and_si128(_mm_xor_si128(va, vb), m);
        CMP_NO_PBLEND(d);
        _mm_storeu_si128((__m128i *)(a + i), _mm_xor_si128(va, d));
        _mm_storeu_si128((__m128i *)(b + i), _mm_xor_si128(vb, d));
        v_idx = _mm_add_epi64(v_idx, v_step);
    }
#elif CMP_BACKEND == 6
    v128_t v_idx  = wasm_i64x2_make(0LL, 1LL);
    v128_t v_step = wasm_i64x2_splat(2LL);
    v128_t v_thr  = wasm_i64x2_splat((int64_t)thr);
    uint64_t finv64 = (0ULL - (uint64_t)((flip & 1u) ^ 1u)) ^ ttsort_optblocker_64;
    v128_t v_finv = wasm_u64x2_splat(finv64);
    for (; i + 2 <= len; i += 2) {
        v128_t m  = wasm_v128_xor(wasm_i64x2_gt(v_thr, v_idx), v_finv);
        v128_t va = wasm_v128_load(a + i);
        v128_t vb = wasm_v128_load(b + i);
        wasm_v128_store(a + i, wasm_v128_bitselect(vb, va, m));
        wasm_v128_store(b + i, wasm_v128_bitselect(va, vb, m));
        v_idx = wasm_i64x2_add(v_idx, v_step);
    }
#elif CMP_BACKEND == 8
    size_t vl = __riscv_vsetvlmax_e64m1();
    long long w = (long long)vl;
    vuint64m1_t v_idx = __riscv_vid_v_u64m1(vl);
    vbool64_t v_fl = __riscv_vmsne_vx_u64m1_b64(
        __riscv_vmv_v_x_u64m1((uint64_t)(flip & 1u) ^ ttsort_optblocker_64, vl), 0ULL, vl);
    for (; i + w <= len; i += w) {
        vbool64_t m = __riscv_vmxor_mm_b64(__riscv_vmsgeu_vx_u64m1_b64(v_idx, thr, vl), v_fl, vl);
        vuint64m1_t va = __riscv_vle64_v_u64m1(a + i, vl);
        vuint64m1_t vb = __riscv_vle64_v_u64m1(b + i, vl);
        __riscv_vse64_v_u64m1(a + i, __riscv_vmerge_vvm_u64m1(va, vb, m, vl), vl);
        __riscv_vse64_v_u64m1(b + i, __riscv_vmerge_vvm_u64m1(vb, va, m, vl), vl);
        v_idx = __riscv_vadd_vx_u64m1(v_idx, (uint64_t)vl, vl);
    }
#endif
    for (; i < len; i++) {
        uint64_t sw = ttsort_ct_ge_u64((uint64_t)i, thr) ^ (uint64_t)(flip & 1u);
        CMP_FN(cswap_u64)(&a[i], &b[i], sw);
    }
}

TTSORT_NOINLINE static uint64_t CMP_FN(cmp_pow2_small_u64)(uint64_t *x, const uint8_t *marks,
                                           long long size, uint64_t z) {
    CMP_POW2_SMALL_SCALAR(uint64_t, CMP_FN(cswap_u64), x, marks, size, z);
}

TTSORT_NOINLINE static uint64_t CMP_FN(cmp_pow2_u64_leaf)(uint64_t *x, const uint8_t *marks,
                                                          long long size, uint64_t z) {
#if CMP_BACKEND == 3 || CMP_BACKEND == 2
#if CMP_BACKEND == 3
    const int start_s = 3, shift_l = 3;
    uint32_t P_vec[256];
#else
    const int start_s = 2, shift_l = 2;
    uint32_t P_vec[512];
#endif
    const long long start_d = 1LL << start_s;
    if (size < start_d) return CMP_FN(cmp_pow2_small_u64)(x, marks, size, z);
    const uint64_t running = z + CMP_FN(cmp_leaf_inner_u64)(x, marks, size, z, P_vec);
    if (size == start_d) { ttsort_secure_zero(P_vec, 32); return running - z; }
    /* A short batch writes counts past the ones the stages below wipe. */
    if (size < CMP_BV_BYTES) ttsort_secure_zero(P_vec + (size >> shift_l), 32);
#elif CMP_BACKEND == 4
    if (size < 2) return CMP_FN(cmp_pow2_small_u64)(x, marks, size, z);
    uint32_t P_vec[512];
    uint64_t running = z;
    for (long long c = 0; c < size; c += 2) {
        uint64_t q1 = running + (uint64_t)ttsort_ct_norm_mark(marks[c + 0]);
        uint64_t q2 = q1 + (uint64_t)ttsort_ct_norm_mark(marks[c + 1]);
        running = q2;
        P_vec[c >> 1] = (uint32_t)running;

        uint64x2_t v = vld1q_u64(x + c);
        uint64_t sw0 = 1ULL ^ (q1 & 1ULL);
        v = vbslq_u64(vdupq_n_u64((0ULL - sw0) ^ ttsort_optblocker_64), vextq_u64(v, v, 1), v);
        vst1q_u64(x + c, v);
    }
    const int start_s = 1;
    const long long start_d = 2;
    const int shift_l = 1;
#elif CMP_BACKEND == 5
    if (size < 2) return CMP_FN(cmp_pow2_small_u64)(x, marks, size, z);
    uint32_t P_vec[512];
    uint64_t running = z;
    for (long long c = 0; c < size; c += 2) {
        uint64_t q1 = running + (uint64_t)ttsort_ct_norm_mark(marks[c + 0]);
        uint64_t q2 = q1 + (uint64_t)ttsort_ct_norm_mark(marks[c + 1]);
        running = q2;
        P_vec[c >> 1] = (uint32_t)running;

        __m128i v = _mm_loadu_si128((const __m128i *)(x + c));
        uint64_t sw0 = 1ULL ^ (q1 & 1ULL);
        __m128i m = _mm_set1_epi64x((int64_t)((0ULL - sw0) ^ ttsort_optblocker_64));
        __m128i p = _mm_shuffle_epi32(v, 0x4E);
        __m128i d = _mm_and_si128(_mm_xor_si128(v, p), m);
        CMP_NO_PBLEND(d);
        _mm_storeu_si128((__m128i *)(x + c), _mm_xor_si128(v, d));
    }
    const int start_s = 1;
    const long long start_d = 2;
    const int shift_l = 1;
#elif CMP_BACKEND == 6
    if (size < 2) return CMP_FN(cmp_pow2_small_u64)(x, marks, size, z);
    uint32_t P_vec[512];
    uint64_t running = z;
    for (long long c = 0; c < size; c += 2) {
        uint64_t q1 = running + (uint64_t)ttsort_ct_norm_mark(marks[c + 0]);
        uint64_t q2 = q1 + (uint64_t)ttsort_ct_norm_mark(marks[c + 1]);
        running = q2;
        P_vec[c >> 1] = (uint32_t)running;

        v128_t v = wasm_v128_load(x + c);
        uint64_t sw0 = 1ULL ^ (q1 & 1ULL);
        v128_t m = wasm_u64x2_splat((0ULL - sw0) ^ ttsort_optblocker_64);
        wasm_v128_store(x + c, wasm_v128_bitselect(wasm_i64x2_shuffle(v, v, 1, 0), v, m));
    }
    const int start_s = 1;
    const long long start_d = 2;
    const int shift_l = 1;
#else
    if (size <= 16) return CMP_FN(cmp_pow2_small_u64)(x, marks, size, z);
    uint32_t P_vec[128];
    uint64_t running = z;
    for (long long c = 0; c < size; c += 16) {
        uint64_t m_c = CMP_FN(cmp_pow2_small_u64)(x + c, marks + c, 16, running);
        running += m_c;
        P_vec[c >> 4] = (uint32_t)running;
    }
    const int start_s = 4;
    const long long start_d = 16;
    const int shift_l = 4;
#endif

#if CMP_HAS_QUAD
    /* A single outer stage has nothing to pair with and keeps the plain loop. */
    if (size >= 4 * start_d) {
        CMP_OUTER_QUADS(start_s, start_d, shift_l,
                        CMP_FN(cmp_outer_u64)(x + b, x + b + d, d, thr, flip),
                        CMP_FN(cmp_quad_u64)(x + b, d, s, pA, pC, pB));
        return running - z;
    }
#endif
    CMP_OUTER_STAGES(start_s, start_d, shift_l,
                     CMP_FN(cmp_outer_u64)(x + b, x + b + d, d, thr, flip));
    return running - z;
}

#if (CMP_BACKEND == 4) || (CMP_BACKEND == 5) || (CMP_BACKEND == 6)
#define CMP_U64_LEAF_MAX 1024LL
#else
#define CMP_U64_LEAF_MAX 2048LL
#endif

/* Cache-oblivious recursive ORCompact for power-of-2 u64 blocks. */
static uint64_t CMP_FN(cmp_pow2_u64)(uint64_t *x, const uint8_t *marks,
                                     long long size, uint64_t z) {
    if (size <= CMP_U64_LEAF_MAX) {
        return CMP_FN(cmp_pow2_u64_leaf)(x, marks, size, z);
    }
#if CMP_HAS_QUAD
    const long long quarter = size >> 2;
    uint64_t pA = z + CMP_FN(cmp_pow2_u64)(x, marks, quarter, z);
    uint64_t pC = pA + CMP_FN(cmp_pow2_u64)(x + quarter, marks + quarter, quarter, pA);
    uint64_t pB = pC + CMP_FN(cmp_pow2_u64)(x + 2 * quarter, marks + 2 * quarter, quarter, pC);
    uint64_t end = pB + CMP_FN(cmp_pow2_u64)(x + 3 * quarter, marks + 3 * quarter, quarter, pB);
    CMP_FN(cmp_quad_u64)(x, quarter, ttsort_ctz64((uint64_t)quarter), pA, pC, pB);
    return end - z;
#else
    long long half = size >> 1;
    uint64_t mL = CMP_FN(cmp_pow2_u64)(x, marks, half, z);
    uint64_t pM = z + mL;
    uint64_t mR = CMP_FN(cmp_pow2_u64)(x + half, marks + half, half, pM);
    uint64_t thr = pM & (uint64_t)(half - 1);
    uint32_t flip = (uint32_t)((pM >> ttsort_ctz64((uint64_t)half)) & 1ULL);
    CMP_FN(cmp_outer_u64)(x, x + half, half, thr, flip);
    return mL + mR;
#endif
}

long long CMP_FN(compact_u64)(uint64_t *x, const uint8_t *marks, long long n) {
    if (n <= 0) return 0;
    CMP_ASC_DECOMP(CMP_FN(cmp_pow2_u64)(x + l, marks + l, size, z),
                   CMP_FN(cmp_outer_u64)(x, x + size, l, mL, 0u));
}

/* Arbitrary-width compaction (16B/32B/64B specialized + generic SIMD-chunked). */

CMP_AINLINE void CMP_FN(cswap_16b_ob)(uint8_t *a, uint8_t *b, uint64_t sw, uint64_t ob) {
    uint64_t mask = (0ULL - sw) ^ ob;
#if (CMP_BACKEND == 2) || (CMP_BACKEND == 3) || (CMP_BACKEND == 5)
    __m128i m  = _mm_set1_epi64x((int64_t)mask);
    __m128i va = _mm_loadu_si128((const __m128i *)a);
    __m128i vb = _mm_loadu_si128((const __m128i *)b);
    __m128i d  = _mm_and_si128(_mm_xor_si128(va, vb), m);
    CMP_NO_PBLEND(d);
    _mm_storeu_si128((__m128i *)a, _mm_xor_si128(va, d));
    _mm_storeu_si128((__m128i *)b, _mm_xor_si128(vb, d));
#elif CMP_BACKEND == 4
    uint64x2_t m  = vdupq_n_u64(mask);
    uint64x2_t va = vreinterpretq_u64_u8(vld1q_u8(a));
    uint64x2_t vb = vreinterpretq_u64_u8(vld1q_u8(b));
    vst1q_u8(a, vreinterpretq_u8_u64(vbslq_u64(m, vb, va)));
    vst1q_u8(b, vreinterpretq_u8_u64(vbslq_u64(m, va, vb)));
#elif CMP_BACKEND == 6
    v128_t m  = wasm_u64x2_splat(mask);
    v128_t va = wasm_v128_load(a);
    v128_t vb = wasm_v128_load(b);
    wasm_v128_store(a, wasm_v128_bitselect(vb, va, m));
    wasm_v128_store(b, wasm_v128_bitselect(va, vb, m));
#else
    uint64_t a0, a1, b0, b1;
    memcpy(&a0, a, 8); memcpy(&a1, a + 8, 8);
    memcpy(&b0, b, 8); memcpy(&b1, b + 8, 8);
    uint64_t d0 = (a0 ^ b0) & mask, d1 = (a1 ^ b1) & mask;
    a0 ^= d0; b0 ^= d0; a1 ^= d1; b1 ^= d1;
    memcpy(a, &a0, 8); memcpy(a + 8, &a1, 8);
    memcpy(b, &b0, 8); memcpy(b + 8, &b1, 8);
#endif
}

CMP_AINLINE void CMP_FN(cswap_32b_ob)(uint8_t *a, uint8_t *b, uint64_t sw, uint64_t ob) {
#if (CMP_BACKEND == 2) || (CMP_BACKEND == 3)
    uint64_t mask = (0ULL - sw) ^ ob;
    __m256i m  = _mm256_set1_epi64x((int64_t)mask);
    __m256i va = _mm256_loadu_si256((const __m256i *)a);
    __m256i vb = _mm256_loadu_si256((const __m256i *)b);
    __m256i d  = _mm256_and_si256(_mm256_xor_si256(va, vb), m);
    CMP_NO_PBLEND(d);
    _mm256_storeu_si256((__m256i *)a, _mm256_xor_si256(va, d));
    _mm256_storeu_si256((__m256i *)b, _mm256_xor_si256(vb, d));
#else
    CMP_FN(cswap_16b_ob)(a, b, sw, ob);
    CMP_FN(cswap_16b_ob)(a + 16, b + 16, sw, ob);
#endif
}

CMP_AINLINE void CMP_FN(cswap_64b_ob)(uint8_t *a, uint8_t *b, uint64_t sw, uint64_t ob) {
#if CMP_BACKEND == 3
    __mmask8 m = (__mmask8)(((0ULL - sw) ^ ob) & 0xFFULL);
    CMP_FN(cswap_v512_u64)(a, b, m);
#elif CMP_BACKEND == 2
    uint64_t mask = (0ULL - sw) ^ ob;
    __m256i m  = _mm256_set1_epi64x((int64_t)mask);
    __m256i va0 = _mm256_loadu_si256((const __m256i *)a);
    __m256i vb0 = _mm256_loadu_si256((const __m256i *)b);
    __m256i va1 = _mm256_loadu_si256((const __m256i *)(a + 32));
    __m256i vb1 = _mm256_loadu_si256((const __m256i *)(b + 32));
    __m256i d0  = _mm256_and_si256(_mm256_xor_si256(va0, vb0), m);
    __m256i d1  = _mm256_and_si256(_mm256_xor_si256(va1, vb1), m);
    CMP_NO_PBLEND(d0);
    CMP_NO_PBLEND(d1);
    _mm256_storeu_si256((__m256i *)a, _mm256_xor_si256(va0, d0));
    _mm256_storeu_si256((__m256i *)b, _mm256_xor_si256(vb0, d0));
    _mm256_storeu_si256((__m256i *)(a + 32), _mm256_xor_si256(va1, d1));
    _mm256_storeu_si256((__m256i *)(b + 32), _mm256_xor_si256(vb1, d1));
#else
    CMP_FN(cswap_32b_ob)(a, b, sw, ob);
    CMP_FN(cswap_32b_ob)(a + 32, b + 32, sw, ob);
#endif
}

static void CMP_FN(cswap_generic_ob)(uint8_t *a, uint8_t *b, size_t elem_bytes, uint64_t sw, uint64_t ob) {
    size_t off = 0;
    uint64_t mask64 = (0ULL - sw) ^ ob;
#if CMP_BACKEND == 3
    __mmask8 m64 = (__mmask8)(mask64 & 0xFFULL);
    for (; off + 64u <= elem_bytes; off += 64u) {
        CMP_FN(cswap_v512_u64)(a + off, b + off, m64);
    }
#endif
#if (CMP_BACKEND == 2) || (CMP_BACKEND == 3)
    __m256i m32 = _mm256_set1_epi64x((int64_t)mask64);
    for (; off + 32u <= elem_bytes; off += 32u) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + off));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + off));
        __m256i d  = _mm256_and_si256(_mm256_xor_si256(va, vb), m32);
        CMP_NO_PBLEND(d);
        _mm256_storeu_si256((__m256i *)(a + off), _mm256_xor_si256(va, d));
        _mm256_storeu_si256((__m256i *)(b + off), _mm256_xor_si256(vb, d));
    }
#elif CMP_BACKEND == 4
    uint64x2_t m16 = vdupq_n_u64(mask64);
    for (; off + 16u <= elem_bytes; off += 16u) {
        uint64x2_t va = vreinterpretq_u64_u8(vld1q_u8(a + off));
        uint64x2_t vb = vreinterpretq_u64_u8(vld1q_u8(b + off));
        vst1q_u8(a + off, vreinterpretq_u8_u64(vbslq_u64(m16, vb, va)));
        vst1q_u8(b + off, vreinterpretq_u8_u64(vbslq_u64(m16, va, vb)));
    }
#elif CMP_BACKEND == 5
    __m128i m16 = _mm_set1_epi64x((int64_t)mask64);
    for (; off + 16u <= elem_bytes; off += 16u) {
        __m128i va = _mm_loadu_si128((const __m128i *)(a + off));
        __m128i vb = _mm_loadu_si128((const __m128i *)(b + off));
        __m128i d  = _mm_and_si128(_mm_xor_si128(va, vb), m16);
        CMP_NO_PBLEND(d);
        _mm_storeu_si128((__m128i *)(a + off), _mm_xor_si128(va, d));
        _mm_storeu_si128((__m128i *)(b + off), _mm_xor_si128(vb, d));
    }
#elif CMP_BACKEND == 6
    v128_t m16 = wasm_u64x2_splat(mask64);
    for (; off + 16u <= elem_bytes; off += 16u) {
        v128_t va = wasm_v128_load(a + off);
        v128_t vb = wasm_v128_load(b + off);
        wasm_v128_store(a + off, wasm_v128_bitselect(vb, va, m16));
        wasm_v128_store(b + off, wasm_v128_bitselect(va, vb, m16));
    }
#elif CMP_BACKEND == 8
    size_t vl = __riscv_vsetvlmax_e8m1();
    vuint8m1_t vm = __riscv_vmv_v_x_u8m1((uint8_t)mask64, vl);
    for (; off + vl <= elem_bytes; off += vl) {
        vuint8m1_t va = __riscv_vle8_v_u8m1(a + off, vl);
        vuint8m1_t vb = __riscv_vle8_v_u8m1(b + off, vl);
        vuint8m1_t d  = __riscv_vand_vv_u8m1(__riscv_vxor_vv_u8m1(va, vb, vl), vm, vl);
        __riscv_vse8_v_u8m1(a + off, __riscv_vxor_vv_u8m1(va, d, vl), vl);
        __riscv_vse8_v_u8m1(b + off, __riscv_vxor_vv_u8m1(vb, d, vl), vl);
    }
#endif
    for (; off + 8u <= elem_bytes; off += 8u) {
        uint64_t va, vb;
        memcpy(&va, a + off, 8);
        memcpy(&vb, b + off, 8);
        uint64_t d = (va ^ vb) & mask64;
        va ^= d; vb ^= d;
        memcpy(a + off, &va, 8);
        memcpy(b + off, &vb, 8);
    }
    uint8_t mask8 = (uint8_t)mask64;
    for (; off < elem_bytes; off++) {
        uint8_t d = (uint8_t)((a[off] ^ b[off]) & mask8);
        a[off] ^= d;
        b[off] ^= d;
    }
}

#if CMP_BACKEND == 2
#define CMP_CSWAP32_AVX2_M(pa, pb, vm) do {                                       \
    __m256i cmp_va = _mm256_loadu_si256((const __m256i *)(pa));                   \
    __m256i cmp_vb = _mm256_loadu_si256((const __m256i *)(pb));                   \
    __m256i cmp_d  = _mm256_and_si256(_mm256_xor_si256(cmp_va, cmp_vb), (vm));    \
    CMP_NO_PBLEND(cmp_d);                                                         \
    _mm256_storeu_si256((__m256i *)(pa), _mm256_xor_si256(cmp_va, cmp_d));        \
    _mm256_storeu_si256((__m256i *)(pb), _mm256_xor_si256(cmp_vb, cmp_d));        \
} while (0)
#define CMP_CSWAP64_AVX2_M(pa, pb, vm) do {                                       \
    CMP_CSWAP32_AVX2_M((pa), (pb), (vm));                                         \
    CMP_CSWAP32_AVX2_M((pa) + 32, (pb) + 32, (vm));                               \
} while (0)
/* Signed 64-bit compare is exact because 0 <= idx, thr < len <= INT64_MAX. */
#define CMP_OUTER_AVX2_4X(ELEM_B, SWAP_MACRO) do {                                \
    __m256i cmp_idx  = _mm256_setr_epi64x(0, 1, 2, 3);                            \
    __m256i cmp_step = _mm256_set1_epi64x(4);                                     \
    __m256i cmp_thr  = _mm256_set1_epi64x((int64_t)thr);                          \
    __m256i cmp_finv = _mm256_set1_epi64x((int64_t)((0ULL - (fl ^ 1ULL)) ^ ob));  \
    for (; i + 4 <= len; i += 4) {                                                \
        __m256i cmp_m4 = _mm256_xor_si256(_mm256_cmpgt_epi64(cmp_thr, cmp_idx), cmp_finv); \
        cmp_idx = _mm256_add_epi64(cmp_idx, cmp_step);                            \
        SWAP_MACRO(a + (size_t)(i + 0) * (ELEM_B), b + (size_t)(i + 0) * (ELEM_B), \
                   _mm256_permute4x64_epi64(cmp_m4, 0x00));                       \
        SWAP_MACRO(a + (size_t)(i + 1) * (ELEM_B), b + (size_t)(i + 1) * (ELEM_B), \
                   _mm256_permute4x64_epi64(cmp_m4, 0x55));                       \
        SWAP_MACRO(a + (size_t)(i + 2) * (ELEM_B), b + (size_t)(i + 2) * (ELEM_B), \
                   _mm256_permute4x64_epi64(cmp_m4, 0xAA));                       \
        SWAP_MACRO(a + (size_t)(i + 3) * (ELEM_B), b + (size_t)(i + 3) * (ELEM_B), \
                   _mm256_permute4x64_epi64(cmp_m4, 0xFF));                       \
    }                                                                             \
} while (0)
#elif CMP_BACKEND == 5
CMP_AINLINE void CMP_FN(cswap_16b_v128)(uint8_t *pa, uint8_t *pb, __m128i m) {
    __m128i va = _mm_loadu_si128((const __m128i *)pa);
    __m128i vb = _mm_loadu_si128((const __m128i *)pb);
    __m128i d  = _mm_and_si128(_mm_xor_si128(va, vb), m);
    CMP_NO_PBLEND(d);
    _mm_storeu_si128((__m128i *)pa, _mm_xor_si128(va, d));
    _mm_storeu_si128((__m128i *)pb, _mm_xor_si128(vb, d));
}
#elif CMP_BACKEND == 4
CMP_AINLINE void CMP_FN(cswap_16b_neon)(uint8_t *pa, uint8_t *pb, uint64x2_t m) {
    uint64x2_t va = vreinterpretq_u64_u8(vld1q_u8(pa));
    uint64x2_t vb = vreinterpretq_u64_u8(vld1q_u8(pb));
    vst1q_u8(pa, vreinterpretq_u8_u64(vbslq_u64(m, vb, va)));
    vst1q_u8(pb, vreinterpretq_u8_u64(vbslq_u64(m, va, vb)));
}
#endif

TTSORT_NOINLINE static void CMP_FN(cmp_outer_bytes)(uint8_t *a, uint8_t *b, long long len,
                                    size_t elem_bytes, uint64_t thr, uint32_t flip) {
    uint64_t ob = ttsort_optblocker_64;
    uint64_t fl = (uint64_t)(flip & 1u);
    if (elem_bytes == 64u) {
        long long i = 0;
#if CMP_BACKEND == 3
        __mmask8 fmask = (__mmask8)((0u - (flip & 1u)) ^ ttsort_optblocker_32);
        __m512i v_idx  = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
        __m512i v_step = _mm512_set1_epi64(8);
        __m512i v_thr  = _mm512_set1_epi64((int64_t)thr);
        uint32_t ob32  = ttsort_optblocker_32;
        for (; i + 8 <= len; i += 8) {
            uint32_t mm = (uint32_t)(_mm512_cmpge_epu64_mask(v_idx, v_thr) ^ fmask);
            v_idx = _mm512_add_epi64(v_idx, v_step);
            for (long long k = 0; k < 8; k++) {
                __mmask8 m = (__mmask8)(((0u - ((mm >> k) & 1u)) ^ ob32) & 0xFFu);
                CMP_FN(cswap_v512_u64)(a + (size_t)(i + k) * 64u, b + (size_t)(i + k) * 64u, m);
            }
        }
#elif CMP_BACKEND == 2
        CMP_OUTER_AVX2_4X(64u, CMP_CSWAP64_AVX2_M);
#endif
        for (; i < len; i++) {
            uint64_t sw = ttsort_ct_ge_u64((uint64_t)i, thr) ^ fl;
            CMP_FN(cswap_64b_ob)(a + (size_t)i * 64u, b + (size_t)i * 64u, sw, ob);
        }
        return;
    }
    if (elem_bytes == 32u) {
        long long i = 0;
#if CMP_BACKEND == 3
        __mmask8 fmask = (__mmask8)((0u - (flip & 1u)) ^ ttsort_optblocker_32);
        __m512i v_idx  = _mm512_setr_epi64(0, 0, 0, 0, 1, 1, 1, 1);
        __m512i v_step = _mm512_set1_epi64(2);
        __m512i v_thr  = _mm512_set1_epi64((int64_t)thr);
        for (; i + 2 <= len; i += 2) {
            __mmask8 m = _mm512_cmpge_epu64_mask(v_idx, v_thr) ^ fmask;
            v_idx = _mm512_add_epi64(v_idx, v_step);
            CMP_FN(cswap_v512_u64)(a + (size_t)i * 32u, b + (size_t)i * 32u, m);
        }
#elif CMP_BACKEND == 2
        CMP_OUTER_AVX2_4X(32u, CMP_CSWAP32_AVX2_M);
#endif
        for (; i < len; i++) {
            uint64_t sw = ttsort_ct_ge_u64((uint64_t)i, thr) ^ fl;
            CMP_FN(cswap_32b_ob)(a + (size_t)i * 32u, b + (size_t)i * 32u, sw, ob);
        }
        return;
    }
    if (elem_bytes == 16u) {
        long long i = 0;
#if CMP_BACKEND == 3
        __mmask8 fmask = (__mmask8)((0u - (flip & 1u)) ^ ttsort_optblocker_32);
        __m512i v_idx  = _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3);
        __m512i v_step = _mm512_set1_epi64(4);
        __m512i v_thr  = _mm512_set1_epi64((int64_t)thr);
        for (; i + 4 <= len; i += 4) {
            __mmask8 m = _mm512_cmpge_epu64_mask(v_idx, v_thr) ^ fmask;
            v_idx = _mm512_add_epi64(v_idx, v_step);
            CMP_FN(cswap_v512_u64)(a + (size_t)i * 16u, b + (size_t)i * 16u, m);
        }
#elif CMP_BACKEND == 2
        __m256i v_idx  = _mm256_setr_epi64x(0, 0, 1, 1);
        __m256i v_step = _mm256_set1_epi64x(2);
        __m256i v_thr  = _mm256_set1_epi64x((int64_t)thr);
        __m256i v_finv = _mm256_set1_epi64x((int64_t)((0ULL - (fl ^ 1ULL)) ^ ob));
        for (; i + 2 <= len; i += 2) {
            __m256i m = _mm256_xor_si256(_mm256_cmpgt_epi64(v_thr, v_idx), v_finv);
            v_idx = _mm256_add_epi64(v_idx, v_step);
            CMP_CSWAP32_AVX2_M(a + (size_t)i * 16u, b + (size_t)i * 16u, m);
        }
#elif CMP_BACKEND == 5
        __m128i v_idx  = _mm_set_epi64x(1, 0);
        __m128i v_step = _mm_set1_epi64x(2);
        __m128i v_thr  = _mm_set1_epi64x((int64_t)thr);
        __m128i v_finv = _mm_set1_epi64x((int64_t)((0ULL - (fl ^ 1ULL)) ^ ob));
        for (; i + 2 <= len; i += 2) {
            __m128i m2 = _mm_xor_si128(_mm_cmpgt_epi64(v_thr, v_idx), v_finv);
            v_idx = _mm_add_epi64(v_idx, v_step);
            CMP_FN(cswap_16b_v128)(a + (size_t)i * 16u, b + (size_t)i * 16u,
                                   _mm_unpacklo_epi64(m2, m2));
            CMP_FN(cswap_16b_v128)(a + (size_t)(i + 1) * 16u, b + (size_t)(i + 1) * 16u,
                                   _mm_unpackhi_epi64(m2, m2));
        }
#elif CMP_BACKEND == 4
        static const uint64_t ramp2[2] = {0ULL, 1ULL};
        uint64x2_t v_idx  = vld1q_u64(ramp2);
        uint64x2_t v_step = vdupq_n_u64(2ULL);
        uint64x2_t v_thr  = vdupq_n_u64(thr);
        uint64x2_t v_flip = vdupq_n_u64((0ULL - fl) ^ ob);
        for (; i + 2 <= len; i += 2) {
            uint64x2_t m2 = veorq_u64(vcgeq_u64(v_idx, v_thr), v_flip);
            v_idx = vaddq_u64(v_idx, v_step);
            CMP_FN(cswap_16b_neon)(a + (size_t)i * 16u, b + (size_t)i * 16u,
                                   vdupq_laneq_u64(m2, 0));
            CMP_FN(cswap_16b_neon)(a + (size_t)(i + 1) * 16u, b + (size_t)(i + 1) * 16u,
                                   vdupq_laneq_u64(m2, 1));
        }
#endif
        for (; i < len; i++) {
            uint64_t sw = ttsort_ct_ge_u64((uint64_t)i, thr) ^ fl;
            CMP_FN(cswap_16b_ob)(a + (size_t)i * 16u, b + (size_t)i * 16u, sw, ob);
        }
        return;
    }
    for (long long i = 0; i < len; i++) {
        uint64_t sw = ttsort_ct_ge_u64((uint64_t)i, thr) ^ fl;
        CMP_FN(cswap_generic_ob)(a + (size_t)i * elem_bytes, b + (size_t)i * elem_bytes,
                                 elem_bytes, sw, ob);
    }
}

#if CMP_HAS_QUAD
/* Swap two adjacent elements when sw is 1. */
CMP_AINLINE void CMP_FN(cmp_swap_pair)(uint8_t *a, size_t es, uint64_t sw) {
    const uint64_t ob = ttsort_optblocker_64;
    if (es == 16u)      CMP_FN(cswap_16b_ob)(a, a + 16, sw, ob);
    else if (es == 32u) CMP_FN(cswap_32b_ob)(a, a + 32, sw, ob);
    else                CMP_FN(cswap_generic_ob)(a, a + es, es, sw, ob);
}

/* Blocks of 1, 2, 4, or 8 elements. */
TTSORT_NOINLINE static uint64_t CMP_FN(cmp_pow2_small_bytes)(uint8_t *buf, const uint8_t *marks,
                                                             long long size, size_t elem_bytes, uint64_t z) {
    uint64_t P[9];
    P[0] = z;
    for (long long i = 0; i < size; i++) P[i + 1] = P[i] + (uint64_t)ttsort_ct_norm_mark(marks[i]);
    if (size == 2 || size == 8) {
        for (long long i = 0; i < size; i += 2)
            CMP_FN(cmp_swap_pair)(buf + (size_t)i * elem_bytes, elem_bytes, 1ULL ^ (P[i + 1] & 1ULL));
    }
    if (size >= 4) {
        const long long d = size >> 2;
        CMP_FN(cmp_quad_bytes)(buf, d, elem_bytes, (int)(d >> 1), P[d], P[2 * d], P[3 * d]);
    }
    const uint64_t marked = P[size] - z;
    ttsort_secure_zero(P, sizeof P);
    return marked;
}

/* Recursive ORCompact for power-of-2 byte-element blocks, two stages per level. */
static uint64_t CMP_FN(cmp_pow2_bytes)(uint8_t *buf, const uint8_t *marks,
                                       long long size, size_t elem_bytes,
                                       uint64_t z) {
    if (size <= 8) return CMP_FN(cmp_pow2_small_bytes)(buf, marks, size, elem_bytes, z);
    const long long q = size >> 2;
    const size_t qb = (size_t)q * elem_bytes;
    uint64_t pA  = z  + CMP_FN(cmp_pow2_bytes)(buf, marks, q, elem_bytes, z);
    uint64_t pC  = pA + CMP_FN(cmp_pow2_bytes)(buf + qb, marks + q, q, elem_bytes, pA);
    uint64_t pB  = pC + CMP_FN(cmp_pow2_bytes)(buf + 2 * qb, marks + 2 * q, q, elem_bytes, pC);
    uint64_t end = pB + CMP_FN(cmp_pow2_bytes)(buf + 3 * qb, marks + 3 * q, q, elem_bytes, pB);
    CMP_FN(cmp_quad_bytes)(buf, q, elem_bytes, ttsort_ctz64((uint64_t)q), pA, pC, pB);
    return end - z;
}
#else
#define CMP_POW2_SMALL_BYTES_LOOP(ELEM_B, CSWAP_EXPR) do {                        \
    int cmp_s = 0;                                                                \
    for (long long cmp_d = 1; cmp_d < size; cmp_d <<= 1, cmp_s++) {               \
        long long cmp_step = cmp_d << 1;                                          \
        for (long long cmp_b = 0; cmp_b < size; cmp_b += cmp_step) {              \
            uint64_t cmp_pM = P[cmp_b + cmp_d];                                   \
            uint64_t cmp_thr = cmp_pM & (uint64_t)(cmp_d - 1);                    \
            uint64_t cmp_fl = (cmp_pM >> cmp_s) & 1ULL;                           \
            uint8_t *cmp_pa = buf + (size_t)cmp_b * (ELEM_B);                     \
            uint8_t *cmp_pb = buf + (size_t)(cmp_b + cmp_d) * (ELEM_B);           \
            for (long long cmp_i = 0; cmp_i < cmp_d; cmp_i++) {                   \
                uint64_t cmp_sw = ttsort_ct_ge_u64((uint64_t)cmp_i, cmp_thr) ^ cmp_fl; \
                CSWAP_EXPR;                                                       \
            }                                                                     \
        }                                                                         \
    }                                                                             \
} while (0)

TTSORT_NOINLINE static uint64_t CMP_FN(cmp_pow2_small_bytes)(uint8_t *buf, const uint8_t *marks,
                                             long long size, size_t elem_bytes, uint64_t z) {
    uint64_t P[17];
    P[0] = z;
    for (long long i = 0; i < size; i++) {
        P[i + 1] = P[i] + (uint64_t)ttsort_ct_norm_mark(marks[i]);
    }
    uint64_t ob = ttsort_optblocker_64;
    if (elem_bytes == 64u) {
        CMP_POW2_SMALL_BYTES_LOOP(64u,
            CMP_FN(cswap_64b_ob)(cmp_pa + (size_t)cmp_i * 64u, cmp_pb + (size_t)cmp_i * 64u, cmp_sw, ob));
    } else if (elem_bytes == 32u) {
        CMP_POW2_SMALL_BYTES_LOOP(32u,
            CMP_FN(cswap_32b_ob)(cmp_pa + (size_t)cmp_i * 32u, cmp_pb + (size_t)cmp_i * 32u, cmp_sw, ob));
    } else if (elem_bytes == 16u) {
        CMP_POW2_SMALL_BYTES_LOOP(16u,
            CMP_FN(cswap_16b_ob)(cmp_pa + (size_t)cmp_i * 16u, cmp_pb + (size_t)cmp_i * 16u, cmp_sw, ob));
    } else {
        CMP_POW2_SMALL_BYTES_LOOP(elem_bytes,
            CMP_FN(cswap_generic_ob)(cmp_pa + (size_t)cmp_i * elem_bytes,
                                     cmp_pb + (size_t)cmp_i * elem_bytes,
                                     elem_bytes, cmp_sw, ob));
    }
    uint64_t marked = P[size] - z;
    ttsort_secure_zero(P, sizeof P);
    return marked;
}

/* L1-resident power-of-2 ORCompact leaf for bytes (size <= 512). */
TTSORT_NOINLINE static uint64_t CMP_FN(cmp_pow2_bytes_leaf)(uint8_t *buf, const uint8_t *marks,
                                                            long long size, size_t elem_bytes,
                                                            uint64_t z) {
    if (size <= 16) return CMP_FN(cmp_pow2_small_bytes)(buf, marks, size, elem_bytes, z);
    uint32_t P_vec[32];
    uint64_t running = z;
    for (long long c = 0; c < size; c += 16) {
        uint64_t m_c = CMP_FN(cmp_pow2_small_bytes)(buf + (size_t)c * elem_bytes,
                                                    marks + c, 16, elem_bytes, running);
        running += m_c;
        P_vec[c >> 4] = (uint32_t)running;
    }
    CMP_OUTER_STAGES(4, 16, 4,
                     CMP_FN(cmp_outer_bytes)(buf + (size_t)b * elem_bytes,
                                             buf + (size_t)(b + d) * elem_bytes,
                                             d, elem_bytes, thr, flip));
    return running - z;
}

/* Cache-oblivious recursive ORCompact for power-of-2 byte-element blocks. */
static uint64_t CMP_FN(cmp_pow2_bytes_rec)(uint8_t *buf, const uint8_t *marks,
                                           long long size, size_t elem_bytes,
                                           uint64_t z, long long leaf_max) {
    if (size <= leaf_max) {
        return CMP_FN(cmp_pow2_bytes_leaf)(buf, marks, size, elem_bytes, z);
    }
    long long half = size >> 1;
    uint64_t mL = CMP_FN(cmp_pow2_bytes_rec)(buf, marks, half, elem_bytes, z, leaf_max);
    uint64_t pM = z + mL;
    uint64_t mR = CMP_FN(cmp_pow2_bytes_rec)(buf + (size_t)half * elem_bytes,
                                             marks + half, half, elem_bytes, pM, leaf_max);
    uint64_t thr = pM & (uint64_t)(half - 1);
    uint32_t flip = (uint32_t)((pM >> ttsort_ctz64((uint64_t)half)) & 1ULL);
    CMP_FN(cmp_outer_bytes)(buf, buf + (size_t)half * elem_bytes, half, elem_bytes, thr, flip);
    return mL + mR;
}

static uint64_t CMP_FN(cmp_pow2_bytes)(uint8_t *buf, const uint8_t *marks,
                                       long long size, size_t elem_bytes,
                                       uint64_t z) {
    long long leaf_max = 16;
    if (elem_bytes <= 32u) leaf_max = 512;
    else if (elem_bytes <= 64u) leaf_max = 256;
    else if (elem_bytes <= 128u) leaf_max = 128;
    else if (elem_bytes <= 256u) leaf_max = 64;
    else if (elem_bytes <= 512u) leaf_max = 32;
    return CMP_FN(cmp_pow2_bytes_rec)(buf, marks, size, elem_bytes, z, leaf_max);
}
#endif

long long CMP_FN(compact_bytes)(void *buf, const uint8_t *marks, long long n, size_t elem_bytes) {
    if (n <= 0) return 0;
    if (elem_bytes == 0u) return (long long)CMP_FN(cmp_sum_marks)(marks, n);
    if (elem_bytes == 4u && (((uintptr_t)buf) & 3u) == 0u) {
        return CMP_FN(compact_u32)((uint32_t *)buf, marks, n);
    }
    if (elem_bytes == 8u && (((uintptr_t)buf) & 7u) == 0u) {
        return CMP_FN(compact_u64)((uint64_t *)buf, marks, n);
    }
    uint8_t *p = (uint8_t *)buf;
    CMP_ASC_DECOMP(CMP_FN(cmp_pow2_bytes)(p + (size_t)l * elem_bytes, marks + l, size, elem_bytes, z),
                   CMP_FN(cmp_outer_bytes)(p, p + (size_t)size * elem_bytes, l, elem_bytes, mL, 0u));
}

#undef CMP_POW2_SMALL_SCALAR
#undef CMP_BI16
#undef CMP_BI_ADD
#undef CMP_BI_ADD2
#undef CMP_BI_ADD4
#undef CMP_BI_ADD8
#undef CMP_BI_ALT
#undef CMP_BI_ALT1
#undef CMP_BI_ALT2
#undef CMP_BI_ALT4
#undef CMP_BI_ALT8
#undef CMP_BI_QW
#undef CMP_BI_SEL
#undef CMP_BI_SEL1
#undef CMP_BI_SEL2
#undef CMP_BI_SEL4
#undef CMP_BI_SEL8
#undef CMP_BV
#undef CMP_BV_ADD64
#undef CMP_BV_ADD8
#undef CMP_BV_BYTES
#undef CMP_BV_C16
#undef CMP_BV_LD
#undef CMP_BV_MIN8
#undef CMP_BV_SET64
#undef CMP_BV_SET8
#undef CMP_BV_SHUF8
#undef CMP_BV_SLL64
#undef CMP_BV_SRL64
#undef CMP_BV_SUB64
#undef CMP_BV_XORAND
#if CMP_HAS_QUAD
#undef CMP_QADD32
#undef CMP_QADD64
#undef CMP_QF32
#undef CMP_QF64
#undef CMP_QFLIP32
#undef CMP_QFLIP64
#undef CMP_QGE32
#undef CMP_QGE64
#undef CMP_QID
#undef CMP_QLD
#undef CMP_QLD_D
#undef CMP_QLD_X
#undef CMP_QLD_Y
#undef CMP_QM32
#undef CMP_QM64
#undef CMP_QM_G
#undef CMP_QMASK
#undef CMP_QM_X
#if CMP_BACKEND == 3
#undef CMP_QM_Y
#endif
#undef CMP_QSET32
#undef CMP_QSET64
#undef CMP_QST
#undef CMP_QST_D
#undef CMP_QST_X
#undef CMP_QST_Y
#undef CMP_QSWAP32
#undef CMP_QUAD_CHUNK
#undef CMP_QUAD_MASKS
#undef CMP_QUAD_SETUP
#undef CMP_QV
#undef CMP_QV_BYTES
#else
#undef CMP_POW2_SMALL_BYTES_LOOP
#endif
#undef CMP_HAS_QUAD
#undef CMP_OUTER_QUADS
#undef CMP_OUTER_STAGES
#undef CMP_ASC_DECOMP
#undef CMP_U32_LEAF_MAX
#undef CMP_U64_LEAF_MAX
#ifdef CMP_CSWAP32_AVX2_M
#undef CMP_CSWAP32_AVX2_M
#undef CMP_CSWAP64_AVX2_M
#undef CMP_OUTER_AVX2_4X
#endif
#undef CMP_CAT2
#undef CMP_CAT
#undef CMP_FN
#undef CMP_AINLINE
#undef CMP_NO_PBLEND
#undef CMP_PFX
#undef CMP_BACKEND
