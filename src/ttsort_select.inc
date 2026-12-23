/* SIMD bit-sliced constant-time selection (select / median) for 16/32/64-bit types.
 *
 * Short 32- and 64-bit inputs are copied to a stack buffer, sorted, and wiped. Longer ones
 * use these pass schedules (no input copy, no malloc, PROT_NONE-safe tails):
 *   - 2-bit (4-way) vector compare (8 passes 16b / 16 passes 32b / 32 passes 64b)
 *   - 4-bit (16-way) bit-sliced 64-element popcnt (8 passes 32b / 16 passes 64b)
 *   - one-hot digits summed by carry-save adders on AVX2 and AVX-512
 *     (7 passes 32b / 11 passes 64b, and 4 passes 16b on AVX-512)
 *
 * Required macros before #include:
 *   SEL_PFX     - symbol prefix (avx512, avx2, neon, sse42, wasm128, sve, rvv, portable)
 *   SEL_BACKEND - 1 (portable), 2 (avx2), 3 (avx512), 4 (neon), 5 (sse42),
 *                 6 (wasm128), 7 (sve), 8 (rvv)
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
#if SEL_BACKEND == 5
#define SEL_HAS_4B 1
#define SEL_4B_MIN_N_32 (1LL << 22)
#define SEL_4B_MIN_N_64 (1LL << 22)
#elif SEL_BACKEND == 4 || SEL_BACKEND == 6
#define SEL_HAS_4B 1
#define SEL_4B_MIN_N_32 65536LL
#define SEL_4B_MIN_N_64 32768LL
#else
#define SEL_HAS_4B 0
#define SEL_4B_MIN_N_32 0x7FFFFFFFFFFFFFFFLL
#define SEL_4B_MIN_N_64 0x7FFFFFFFFFFFFFFFLL
#endif

/* Below this size, sorting a stack copy with the backend's SIMD network needs fewer
 * cycles than the fixed number of counting passes. The copy is wiped before return. */
#if ((SEL_BACKEND >= 2 && SEL_BACKEND <= 6) || (SEL_BACKEND == 1 && TTSORT_PORTABLE_VEC)) && \
    TTSORT_MAX_STACK_BYTES >= 1024
#if TTSORT_MAX_STACK_BYTES >= 16384
#define SEL_SORT_BYTES 8192
#else
#define SEL_SORT_BYTES (TTSORT_MAX_STACK_BYTES / 2)
#endif
#if SEL_BACKEND == 1 || SEL_BACKEND == 3
#define SEL_SORT_MAX_N 2048
#else
#define SEL_SORT_MAX_N 1024
#endif
#define SEL_SORT_N(TY) \
    (SEL_SORT_BYTES / sizeof(TY) < SEL_SORT_MAX_N ? SEL_SORT_BYTES / sizeof(TY) : SEL_SORT_MAX_N)
/* Hides the buffer size: GCC otherwise reports array-bounds on paths that n never reaches. */
#if defined(__GNUC__) || defined(__clang__)
#define SEL_HIDE_PTR(p) __asm__("" : "+r"(p))
#else
#define SEL_HIDE_PTR(p) ((void)(p))
#endif
#define SEL_DEF_SORTED(TY, TAG) \
TTSORT_NOINLINE static TY SEL_FN(TAG##_select_sorted)(const TY *x, long long n, long long k) { \
    TTSORT_ALIGN64 TY store[SEL_SORT_N(TY)]; \
    TY *buf = store; \
    SEL_HIDE_PTR(buf); \
    memcpy(buf, x, (size_t)n * sizeof(TY)); \
    SEL_FN(TAG)(buf, n); \
    TY r = buf[k < 0 ? 0 : (k >= n ? n - 1 : k)]; \
    ttsort_secure_zero(buf, (size_t)n * sizeof(TY)); \
    if (n >= 64) ttsort_wipe_spills_2048(); \
    return r; \
}
#define SEL_TRY_SORTED(TY, TAG) \
    if (n <= (long long)SEL_SORT_N(TY)) return SEL_FN(TAG##_select_sorted)(x, n, k)
SEL_DEF_SORTED(int32_t, int32)
SEL_DEF_SORTED(uint32_t, uint32)
SEL_DEF_SORTED(float, float32)
SEL_DEF_SORTED(int64_t, int64)
SEL_DEF_SORTED(uint64_t, uint64)
SEL_DEF_SORTED(double, float64)
#else
#define SEL_TRY_SORTED(TY, TAG) ((void)0)
#endif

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

#if SEL_HAS_4B
SEL_AINLINE uint64_t SEL_FN(ct_eq_u64)(uint64_t a, uint64_t b) {
    uint64_t d = (a ^ b) | ttsort_optblocker_64;
    return 1ULL ^ (((d | (0ULL - d)) >> 63) & 1ULL);
}

/* Accumulate 64-element bit-sliced 4-bit minterms into cnt[0..15] with zero secret indexing.
 * Depth-first tree expansion plus opaque cnt base prevents scalar-replacement of cnt[0..15]
 * into GPRs across the outer SIMD loop (cutting 130-197 GPR spills down to ~35-55). */
SEL_AINLINE void SEL_FN(minterm_accum)(uint64_t eq, uint64_t b0, uint64_t b1,
                                       uint64_t b2, uint64_t b3, uint64_t cnt[16]) {
    uint64_t *cp = cnt;
#if defined(__GNUC__) || defined(__clang__)
    __asm__("" : "+r"(cp));
#endif
    uint64_t nb0 = ~b0, nb1 = ~b1;
    uint64_t e, q, o;

    e = eq & ~b3;
    q = e & ~b2;
    o = q & nb1; cp[0]  += SEL_FN(popcnt64)(o & nb0); cp[1]  += SEL_FN(popcnt64)(o & b0);
    o = q &  b1; cp[2]  += SEL_FN(popcnt64)(o & nb0); cp[3]  += SEL_FN(popcnt64)(o & b0);
    q = e &  b2;
    o = q & nb1; cp[4]  += SEL_FN(popcnt64)(o & nb0); cp[5]  += SEL_FN(popcnt64)(o & b0);
    o = q &  b1; cp[6]  += SEL_FN(popcnt64)(o & nb0); cp[7]  += SEL_FN(popcnt64)(o & b0);

    e = eq & b3;
    q = e & ~b2;
    o = q & nb1; cp[8]  += SEL_FN(popcnt64)(o & nb0); cp[9]  += SEL_FN(popcnt64)(o & b0);
    o = q &  b1; cp[10] += SEL_FN(popcnt64)(o & nb0); cp[11] += SEL_FN(popcnt64)(o & b0);
    q = e &  b2;
    o = q & nb1; cp[12] += SEL_FN(popcnt64)(o & nb0); cp[13] += SEL_FN(popcnt64)(o & b0);
    o = q &  b1; cp[14] += SEL_FN(popcnt64)(o & nb0); cp[15] += SEL_FN(popcnt64)(o & b0);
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

/* One-hot digit counting for AVX2 and AVX-512: 5-bit digits for 32-bit keys (7 passes) and
 * 6-bit digits for 64-bit keys (11 passes).
 *
 * After the prefix found so far is XORed out, a logical right shift leaves a value below the
 * lane width exactly when the key matches the prefix, and that value is the digit. A variable
 * left shift of 1 by it sets one bit per matching key and yields zero for every other key.
 * Carry-save adders sum those vectors into bit planes, and a 16x16 bit transpose turns the
 * planes into 16-bit counters. Every load, shift count bound, and branch depends on n only. */
#if SEL_BACKEND == 2 || SEL_BACKEND == 3
#define SEL_HAS_OH 1
#define SEL_OH_MIN_N 512
/* Set when the sorted copy already serves every 32-bit n below SEL_OH_MIN_N. */
#define SEL_OH_ALL32 (TTSORT_MAX_STACK_BYTES >= 4096)
#if SEL_BACKEND == 3
#define SEL_OH_MIN_N_16 2048
#endif
#if SEL_BACKEND == 3
#define SEL_OV __m512i
#define SEL_OV_BYTES 64
#define SEL_OV_LD(p) _mm512_loadu_si512((const void *)(p))
#define SEL_OV_ZERO() _mm512_setzero_si512()
#define SEL_OV_XOR(a, b) _mm512_xor_si512((a), (b))
#define SEL_OV_AND(a, b) _mm512_and_si512((a), (b))
#define SEL_OV_SRL(a, s) _mm512_srlv_epi64((a), _mm512_set1_epi64(s))
#define SEL_OV_SLL(a, s) _mm512_sllv_epi64((a), _mm512_set1_epi64(s))
#define SEL_OV_SET16(x) _mm512_set1_epi32((int32_t)((uint32_t)(x) * 0x10001u))
SEL_AINLINE void SEL_FN(oh_csa)(SEL_OV *h, SEL_OV *l, SEL_OV a, SEL_OV b, SEL_OV c) {
    *h = _mm512_ternarylogic_epi64(a, b, c, 0xE8);
    *l = _mm512_ternarylogic_epi64(a, b, c, 0x96);
}
SEL_AINLINE SEL_OV SEL_FN(oh32_load)(const uint32_t *p, SEL_OV vc, SEL_OV vsh, int flt) {
    SEL_OV v = SEL_OV_LD(p);
    if (flt) v = _mm512_ternarylogic_epi32(v, _mm512_srli_epi32(_mm512_srai_epi32(v, 31), 1), vc, 0x96);
    else     v = SEL_OV_XOR(v, vc);
    return _mm512_sllv_epi32(_mm512_set1_epi32(1), _mm512_srlv_epi32(v, vsh));
}
SEL_AINLINE SEL_OV SEL_FN(oh64_load)(const uint64_t *p, SEL_OV vc, SEL_OV vsh, int flt) {
    SEL_OV v = SEL_OV_LD(p);
    if (flt) v = _mm512_ternarylogic_epi64(v, _mm512_srli_epi64(_mm512_srai_epi64(v, 63), 1), vc, 0x96);
    else     v = SEL_OV_XOR(v, vc);
    return _mm512_sllv_epi64(_mm512_set1_epi64(1), _mm512_srlv_epi64(v, vsh));
}
/* Sum the 16-bit counters of a vector over its 64-bit lanes. */
SEL_AINLINE uint64_t SEL_FN(oh_hsum16)(SEL_OV v) {
    __m256i a = _mm256_add_epi16(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
    __m128i b = _mm_add_epi16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
    return (uint64_t)_mm_cvtsi128_si64(_mm_add_epi16(b, _mm_unpackhi_epi64(b, b)));
}
#else
#define SEL_OV __m256i
#define SEL_OV_BYTES 32
#define SEL_OV_LD(p) _mm256_loadu_si256((const __m256i *)(const void *)(p))
#define SEL_OV_ZERO() _mm256_setzero_si256()
#define SEL_OV_XOR(a, b) _mm256_xor_si256((a), (b))
#define SEL_OV_AND(a, b) _mm256_and_si256((a), (b))
#define SEL_OV_SRL(a, s) _mm256_srlv_epi64((a), _mm256_set1_epi64x(s))
#define SEL_OV_SLL(a, s) _mm256_sllv_epi64((a), _mm256_set1_epi64x(s))
#define SEL_OV_SET16(x) _mm256_set1_epi16((int16_t)(x))
SEL_AINLINE void SEL_FN(oh_csa)(SEL_OV *h, SEL_OV *l, SEL_OV a, SEL_OV b, SEL_OV c) {
    SEL_OV u = _mm256_xor_si256(a, b);
    *h = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(u, c));
    *l = _mm256_xor_si256(u, c);
}
SEL_AINLINE SEL_OV SEL_FN(oh32_load)(const uint32_t *p, SEL_OV vc, SEL_OV vsh, int flt) {
    SEL_OV v = SEL_OV_LD(p);
    if (flt) v = SEL_OV_XOR(v, _mm256_srli_epi32(_mm256_srai_epi32(v, 31), 1));
    return _mm256_sllv_epi32(_mm256_set1_epi32(1), _mm256_srlv_epi32(SEL_OV_XOR(v, vc), vsh));
}
SEL_AINLINE SEL_OV SEL_FN(oh64_load)(const uint64_t *p, SEL_OV vc, SEL_OV vsh, int flt) {
    SEL_OV v = SEL_OV_LD(p);
    if (flt) v = SEL_OV_XOR(v, _mm256_srli_epi64(_mm256_cmpgt_epi64(_mm256_setzero_si256(), v), 1));
    return _mm256_sllv_epi64(_mm256_set1_epi64x(1), _mm256_srlv_epi64(SEL_OV_XOR(v, vc), vsh));
}
SEL_AINLINE uint64_t SEL_FN(oh_hsum16)(SEL_OV v) {
    __m128i b = _mm_add_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    return (uint64_t)_mm_cvtsi128_si64(_mm_add_epi16(b, _mm_unpackhi_epi64(b, b)));
}
#endif

/* Bit planes for one chunk of at most 128 blocks of 16 one-hot vectors, so no 16-bit counter
 * passes 2048 per lane. low has weights 1, 2, 4, 8. sum[l] and pend[l] have weight 16 << l,
 * and pend[l] is live when bit l of the block count is set. */
#define SEL_OH_BLOCKS 128
#define SEL_OH_LEVELS 8
typedef struct {
    SEL_OV row[16];
    SEL_OV low[4];
    SEL_OV sum[SEL_OH_LEVELS];
    SEL_OV pend[SEL_OH_LEVELS];
} SEL_FN(oh_planes);

/* Add 16 one-hot vectors V(0..15) to the low planes; the carry of weight 16 goes to c16. */
#define SEL_OH_CSA16(V, o1, o2, o4, o8, c16) do { \
    SEL_OV ta, tb, fa, fb, ea, eb; \
    SEL_FN(oh_csa)(&ta, &o1, o1, V(0), V(1));   SEL_FN(oh_csa)(&tb, &o1, o1, V(2), V(3)); \
    SEL_FN(oh_csa)(&fa, &o2, o2, ta, tb); \
    SEL_FN(oh_csa)(&ta, &o1, o1, V(4), V(5));   SEL_FN(oh_csa)(&tb, &o1, o1, V(6), V(7)); \
    SEL_FN(oh_csa)(&fb, &o2, o2, ta, tb); \
    SEL_FN(oh_csa)(&ea, &o4, o4, fa, fb); \
    SEL_FN(oh_csa)(&ta, &o1, o1, V(8), V(9));   SEL_FN(oh_csa)(&tb, &o1, o1, V(10), V(11)); \
    SEL_FN(oh_csa)(&fa, &o2, o2, ta, tb); \
    SEL_FN(oh_csa)(&ta, &o1, o1, V(12), V(13)); SEL_FN(oh_csa)(&tb, &o1, o1, V(14), V(15)); \
    SEL_FN(oh_csa)(&fb, &o2, o2, ta, tb); \
    SEL_FN(oh_csa)(&eb, &o4, o4, fa, fb); \
    SEL_FN(oh_csa)(&c16, &o8, o8, ea, eb); \
} while (0)

/* Add the carry of block number t to the upper planes. */
SEL_AINLINE void SEL_FN(oh_carry)(SEL_FN(oh_planes) *pl, SEL_OV c, unsigned t) {
    int l = 0;
    for (; (t >> l) & 1u; l++) SEL_FN(oh_csa)(&c, &pl->sum[l], pl->sum[l], pl->pend[l], c);
    pl->pend[l] = c;
}

/* Turn the planes of t blocks into counts. cnt has one entry per bit of a lane. */
TTSORT_NOINLINE static void SEL_FN(oh_flush)(SEL_FN(oh_planes) *pl, unsigned t, int bits,
                                             uint64_t cnt[64]) {
    SEL_OV *r = pl->row, c = SEL_OV_ZERO();
    for (int i = 0; i < 4; i++) r[i] = pl->low[i];
    for (int l = 0; l < SEL_OH_LEVELS; l++) {
        SEL_OV pd = ((t >> l) & 1u) ? pl->pend[l] : SEL_OV_ZERO();
        SEL_FN(oh_csa)(&c, &r[4 + l], pl->sum[l], pd, c);
    }
    for (int i = 4 + SEL_OH_LEVELS; i < 16; i++) r[i] = SEL_OV_ZERO();
    uint32_t m = 0x00FFu;
    for (int s = 8; s > 0; s >>= 1, m ^= m << s) {
        const SEL_OV vm = SEL_OV_SET16(m & 0xFFFFu);
        for (int i = 0; i < 16; i = (i + s + 1) & ~s) {
            SEL_OV d = SEL_OV_AND(SEL_OV_XOR(SEL_OV_SRL(r[i], s), r[i + s]), vm);
            r[i + s] = SEL_OV_XOR(r[i + s], d);
            r[i] = SEL_OV_XOR(r[i], SEL_OV_SLL(d, s));
        }
    }
    for (int j = 0; j < 16; j++) {
        uint64_t h = SEL_FN(oh_hsum16)(r[j]);
        for (int g = 0; g < 4; g++) cnt[(g * 16 + j) & (bits - 1)] += (h >> (16 * g)) & 0xFFFFu;
    }
}

/* Find the digit whose cumulative count covers *rem_k, and make *rem_k relative to it. */
TTSORT_NOINLINE static uint64_t SEL_FN(oh_pick_digit)(const uint64_t *cnt, int digits, uint64_t *rem_k) {
    uint64_t rk = *rem_k, cum = 0, base = 0, d = 0;
    for (int i = 0; i < digits; i++) {
        cum += cnt[i];
        uint64_t past = (((rk - cum) >> 63) - 1ULL) ^ ttsort_optblocker_64;
        d    += past & 1ULL;
        base += cnt[i] & past;
    }
    *rem_k = rk - base;
    return d;
}

#define SEL_DEF_ONEHOT(BITS, DIGIT, SET1) \
SEL_AINLINE void SEL_FN(oh##BITS##_count)(const uint##BITS##_t *x, long long n, SEL_OV vc, \
                                          SEL_OV vsh, int flt, SEL_FN(oh_planes) *pl, \
                                          uint64_t cnt[64]) { \
    const long long W = SEL_OV_BYTES * 8 / BITS; \
    long long i = 0; \
    while (i < n) { \
        SEL_OV o1 = SEL_OV_ZERO(), o2 = o1, o4 = o1, o8 = o1, c16; \
        unsigned t = 0; \
        for (int l = 0; l < SEL_OH_LEVELS; l++) pl->sum[l] = SEL_OV_ZERO(); \
        for (; t < SEL_OH_BLOCKS && i + 16 * W <= n; t++, i += 16 * W) { \
            SEL_OH_CSA16(SEL_OH_LD##BITS, o1, o2, o4, o8, c16); \
            SEL_FN(oh_carry)(pl, c16, t); \
        } \
        if (t < SEL_OH_BLOCKS && i < n) { \
            /* Last partial block: absent vectors and lanes count as zero. */ \
            SEL_OV *oh = pl->row; \
            int j = 0; \
            for (; i + W <= n; i += W) oh[j++] = SEL_FN(oh##BITS##_load)(x + i, vc, vsh, flt); \
            if (i < n) { \
                uint##BITS##_t pad[SEL_OV_BYTES * 8 / BITS], live[SEL_OV_BYTES * 8 / BITS]; \
                for (int g = 0; g < (int)W; g++) { pad[g] = 0; live[g] = 0; } \
                for (int g = 0; g < (int)(n - i); g++) { pad[g] = x[i + g]; live[g] = ~(uint##BITS##_t)0; } \
                oh[j++] = SEL_OV_AND(SEL_FN(oh##BITS##_load)(pad, vc, vsh, flt), SEL_OV_LD(live)); \
                ttsort_secure_zero(pad, sizeof pad); \
                i = n; \
            } \
            while (j < 16) oh[j++] = SEL_OV_ZERO(); \
            SEL_OH_CSA16(SEL_OH_ROW, o1, o2, o4, o8, c16); \
            SEL_FN(oh_carry)(pl, c16, t); \
            t++; \
        } \
        pl->low[0] = o1; pl->low[1] = o2; pl->low[2] = o4; pl->low[3] = o8; \
        SEL_FN(oh_flush)(pl, t, BITS, cnt); \
    } \
} \
TTSORT_NOINLINE static uint##BITS##_t SEL_FN(select##BITS##_onehot)(const uint##BITS##_t *x, \
                                                                    long long n, uint64_t rem_k, int mode) { \
    const uint##BITS##_t sign = (uint##BITS##_t)(mode == 1 ? 0 : 1) << (BITS - 1); \
    uint##BITS##_t prefix = 0; \
    uint64_t cnt[64]; \
    SEL_FN(oh_planes) pl; \
    for (int shift = (BITS - 1) / DIGIT * DIGIT; shift >= 0; shift -= DIGIT) { \
        const SEL_OV vc = SET1(prefix ^ sign), vsh = SET1(shift); \
        for (int j = 0; j < 64; j++) cnt[j] = 0; \
        if (mode == 2) SEL_FN(oh##BITS##_count)(x, n, vc, vsh, 1, &pl, cnt); \
        else           SEL_FN(oh##BITS##_count)(x, n, vc, vsh, 0, &pl, cnt); \
        prefix |= (uint##BITS##_t)SEL_FN(oh_pick_digit)(cnt, 1 << DIGIT, &rem_k) << shift; \
    } \
    ttsort_secure_zero(&pl, sizeof pl); \
    ttsort_secure_zero(cnt, sizeof cnt); \
    return prefix; \
}
#define SEL_OH_LD32(j) SEL_FN(oh32_load)(x + i + (j) * W, vc, vsh, flt)
#define SEL_OH_LD64(j) SEL_FN(oh64_load)(x + i + (j) * W, vc, vsh, flt)
#define SEL_OH_LD16(j) SEL_FN(oh16_load)(x + i + (j) * W, vc, vsh, flt)
#define SEL_OH_ROW(j) oh[j]
#if SEL_BACKEND == 3
#define SEL_OH_SET16(v) _mm512_set1_epi16((int16_t)(v))
#define SEL_OH_SET32(v) _mm512_set1_epi32((int32_t)(v))
#define SEL_OH_SET64(v) _mm512_set1_epi64((int64_t)(v))
#else
#define SEL_OH_SET32(v) _mm256_set1_epi32((int32_t)(v))
#define SEL_OH_SET64(v) _mm256_set1_epi64x((int64_t)(v))
#endif
SEL_DEF_ONEHOT(32, 5, SEL_OH_SET32)
SEL_DEF_ONEHOT(64, 6, SEL_OH_SET64)
#if SEL_BACKEND == 3
/* 16-bit lanes need AVX-512BW variable shifts, so AVX2 keeps the 2-bit passes. */
SEL_AINLINE SEL_OV SEL_FN(oh16_load)(const uint16_t *p, SEL_OV vc, SEL_OV vsh, int flt) {
    (void)flt;
    return _mm512_sllv_epi16(_mm512_set1_epi16(1), _mm512_srlv_epi16(SEL_OV_XOR(SEL_OV_LD(p), vc), vsh));
}
SEL_DEF_ONEHOT(16, 4, SEL_OH_SET16)
#endif
#else
#define SEL_HAS_OH 0
#define SEL_OH_ALL32 0
#endif

/* 32-bit key transforms (mode: 0=i32, 1=u32, 2=f32). */

SEL_AINLINE uint32_t SEL_FN(xform_u32_scalar)(uint32_t v, uint32_t xmask, uint32_t fmask) {
    return v ^ ((((0u - (v >> 31)) ^ ttsort_optblocker_32) & fmask) | xmask);
}

#if SEL_BACKEND == 3
SEL_AINLINE __m512i SEL_FN(load_u32_v512_int)(const uint32_t *p, __m512i vx) {
    return _mm512_xor_si512(_mm512_loadu_si512((const void *)p), vx);
}
SEL_AINLINE __m512i SEL_FN(load_u32_v512_flt)(const uint32_t *p, __m512i vsign) {
    __m512i v = _mm512_loadu_si512((const void *)p);
    return _mm512_xor_si512(v, _mm512_or_si512(_mm512_srai_epi32(v, 31), vsign));
}
#elif SEL_BACKEND == 2
SEL_AINLINE __m256i SEL_FN(load_v256_xor)(const void *p, __m256i vx) {
    return _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)p), vx);
}
SEL_AINLINE __m256i SEL_FN(load_s32_v256_flt)(const uint32_t *p) {
    __m256i v = _mm256_loadu_si256((const __m256i *)p);
    return _mm256_xor_si256(v, _mm256_srli_epi32(_mm256_srai_epi32(v, 31), 1));
}
SEL_AINLINE __m256i SEL_FN(load_u32_v256_flt)(const uint32_t *p, __m256i vsign) {
    __m256i v = _mm256_loadu_si256((const __m256i *)p);
    return _mm256_xor_si256(v, _mm256_or_si256(_mm256_srai_epi32(v, 31), vsign));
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
#elif SEL_BACKEND == 5
SEL_AINLINE __m128i SEL_FN(load_u32_v128_m)(const uint32_t *p, __m128i vx, __m128i vf) {
    __m128i v = _mm_loadu_si128((const __m128i *)p);
    return _mm_xor_si128(v, _mm_or_si128(_mm_and_si128(_mm_srai_epi32(v, 31), vf), vx));
}
SEL_AINLINE uint64_t SEL_FN(hsum_u32_v128)(__m128i v) {
    __m128i z = _mm_setzero_si128();
    __m128i s = _mm_add_epi64(_mm_unpacklo_epi32(v, z), _mm_unpackhi_epi32(v, z));
    s = _mm_add_epi64(s, _mm_unpackhi_epi64(s, s));
    return (uint64_t)_mm_cvtsi128_si64(s);
}
#elif SEL_BACKEND == 6
SEL_AINLINE v128_t SEL_FN(load_u32_w128_m)(const uint32_t *p, v128_t vx, v128_t vf) {
    v128_t v = wasm_v128_load(p);
    v128_t s = wasm_i32x4_shr(v, 31);
    return wasm_v128_xor(v, wasm_v128_or(wasm_v128_and(s, vf), vx));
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

#if !SEL_OH_ALL32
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
                              SEL_FN(load_v256_xor)(x + i, vsx),
                              SEL_FN(load_v256_xor)(x + i + 8, vsx), end);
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
#elif SEL_BACKEND == 5
        __m128i vt1 = _mm_set1_epi32((int32_t)(t1 ^ 0x80000000u));
        __m128i vt2 = _mm_set1_epi32((int32_t)(t2 ^ 0x80000000u));
        __m128i vt3 = _mm_set1_epi32((int32_t)(t3 ^ 0x80000000u));
        __m128i vsx = _mm_set1_epi32((int32_t)(xmask ^ 0x80000000u));
        __m128i vf  = _mm_set1_epi32((int32_t)(mode == 2 ? 0x7FFFFFFFu : 0u));
        __m128i a1 = _mm_setzero_si128(), a2 = _mm_setzero_si128(), a3 = _mm_setzero_si128();
        for (; i + 4 <= n; i += 4) {
            __m128i v0 = SEL_FN(load_u32_v128_m)(x + i, vsx, vf);
            a1 = _mm_sub_epi32(a1, _mm_cmpgt_epi32(vt1, v0));
            a2 = _mm_sub_epi32(a2, _mm_cmpgt_epi32(vt2, v0));
            a3 = _mm_sub_epi32(a3, _mm_cmpgt_epi32(vt3, v0));
        }
        c1 = SEL_FN(hsum_u32_v128)(a1);
        c2 = SEL_FN(hsum_u32_v128)(a2);
        c3 = SEL_FN(hsum_u32_v128)(a3);
#elif SEL_BACKEND == 6
        v128_t vt1 = wasm_u32x4_splat(t1), vt2 = wasm_u32x4_splat(t2), vt3 = wasm_u32x4_splat(t3);
        v128_t vx = wasm_u32x4_splat(xmask), vf = wasm_u32x4_splat(fmask);
        v128_t a1 = wasm_u32x4_splat(0u), a2 = wasm_u32x4_splat(0u), a3 = wasm_u32x4_splat(0u);
        for (; i + 4 <= n; i += 4) {
            v128_t v0 = SEL_FN(load_u32_w128_m)(x + i, vx, vf);
            a1 = wasm_i32x4_sub(a1, wasm_u32x4_lt(v0, vt1));
            a2 = wasm_i32x4_sub(a2, wasm_u32x4_lt(v0, vt2));
            a3 = wasm_i32x4_sub(a3, wasm_u32x4_lt(v0, vt3));
        }
        c1 = (uint64_t)wasm_u32x4_extract_lane(a1, 0) + (uint64_t)wasm_u32x4_extract_lane(a1, 1)
           + (uint64_t)wasm_u32x4_extract_lane(a1, 2) + (uint64_t)wasm_u32x4_extract_lane(a1, 3);
        c2 = (uint64_t)wasm_u32x4_extract_lane(a2, 0) + (uint64_t)wasm_u32x4_extract_lane(a2, 1)
           + (uint64_t)wasm_u32x4_extract_lane(a2, 2) + (uint64_t)wasm_u32x4_extract_lane(a2, 3);
        c3 = (uint64_t)wasm_u32x4_extract_lane(a3, 0) + (uint64_t)wasm_u32x4_extract_lane(a3, 1)
           + (uint64_t)wasm_u32x4_extract_lane(a3, 2) + (uint64_t)wasm_u32x4_extract_lane(a3, 3);
#elif SEL_BACKEND == 7
        svbool_t pg = svptrue_b32();
        long long w = (long long)svcntw();
        svuint32_t vt1 = svdup_n_u32(t1), vt2 = svdup_n_u32(t2), vt3 = svdup_n_u32(t3);
        svuint32_t vx = svdup_n_u32(xmask), vf = svdup_n_u32(fmask);
        for (; i + w <= n; i += w) {
            svuint32_t v = svld1_u32(pg, x + i);
            svuint32_t s = svreinterpret_u32_s32(svasr_n_s32_x(pg, svreinterpret_s32_u32(v), 31));
            v = sveor_u32_x(pg, v, svorr_u32_x(pg, svand_u32_x(pg, s, vf), vx));
            c1 += svcntp_b32(pg, svcmplt_u32(pg, v, vt1));
            c2 += svcntp_b32(pg, svcmplt_u32(pg, v, vt2));
            c3 += svcntp_b32(pg, svcmplt_u32(pg, v, vt3));
        }
#elif SEL_BACKEND == 8
        size_t vl = __riscv_vsetvlmax_e32m1();
        long long w = (long long)vl;
        for (; i + w <= n; i += w) {
            vuint32m1_t v = __riscv_vle32_v_u32m1(x + i, vl);
            vuint32m1_t s = __riscv_vreinterpret_v_i32m1_u32m1(
                __riscv_vsra_vx_i32m1(__riscv_vreinterpret_v_u32m1_i32m1(v), 31, vl));
            v = __riscv_vxor_vv_u32m1(v,
                __riscv_vor_vx_u32m1(__riscv_vand_vx_u32m1(s, fmask, vl), xmask, vl), vl);
            c1 += (uint64_t)__riscv_vcpop_m_b32(__riscv_vmsltu_vx_u32m1_b32(v, t1, vl), vl);
            c2 += (uint64_t)__riscv_vcpop_m_b32(__riscv_vmsltu_vx_u32m1_b32(v, t2, vl), vl);
            c3 += (uint64_t)__riscv_vcpop_m_b32(__riscv_vmsltu_vx_u32m1_b32(v, t3, vl), vl);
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
#endif

/* 4-bit (16-way) bit-sliced 32-bit selection (8 passes). */
#if SEL_HAS_4B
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

#if SEL_BACKEND == 4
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
#elif SEL_BACKEND == 5
        __m128i vx = _mm_set1_epi32((int32_t)xmask);
        __m128i vf = _mm_set1_epi32((int32_t)fmask);
        __m128i v_pmask  = _mm_set1_epi32((int32_t)pmask);
        __m128i v_prefix = _mm_set1_epi32((int32_t)prefix);
        int lsh = 28 - shift;
        for (; i + 64 <= n; i += 64) {
            uint64_t eq = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            for (int g = 0; g < 16; g++) {
                __m128i v = SEL_FN(load_u32_v128_m)(x + i + g * 4, vx, vf);
                uint64_t me = (shift == 28)
                    ? 0xFULL
                    : (uint64_t)(uint32_t)_mm_movemask_ps(
                          _mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(v, v_pmask), v_prefix)));
                __m128i vs = _mm_slli_epi32(v, lsh);
                uint64_t m3 = (uint64_t)(uint32_t)_mm_movemask_ps(_mm_castsi128_ps(vs));
                vs = _mm_add_epi32(vs, vs);
                uint64_t m2 = (uint64_t)(uint32_t)_mm_movemask_ps(_mm_castsi128_ps(vs));
                vs = _mm_add_epi32(vs, vs);
                uint64_t m1 = (uint64_t)(uint32_t)_mm_movemask_ps(_mm_castsi128_ps(vs));
                vs = _mm_add_epi32(vs, vs);
                uint64_t m0 = (uint64_t)(uint32_t)_mm_movemask_ps(_mm_castsi128_ps(vs));
                int sh = g * 4;
                eq |= me << sh; b0 |= m0 << sh; b1 |= m1 << sh; b2 |= m2 << sh; b3 |= m3 << sh;
            }
            SEL_FN(minterm_accum)(eq, b0, b1, b2, b3, cnt);
        }
#elif SEL_BACKEND == 6
        v128_t vx = wasm_u32x4_splat(xmask), vf = wasm_u32x4_splat(fmask);
        v128_t v_pmask = wasm_u32x4_splat(pmask), v_prefix = wasm_u32x4_splat(prefix);
        uint32_t lsh = (uint32_t)(28 - shift);
        for (; i + 64 <= n; i += 64) {
            uint64_t eq = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            for (int g = 0; g < 16; g++) {
                v128_t v = SEL_FN(load_u32_w128_m)(x + i + g * 4, vx, vf);
                uint64_t me = (shift == 28)
                    ? 0xFULL
                    : (uint64_t)(uint32_t)wasm_i32x4_bitmask(wasm_i32x4_eq(wasm_v128_and(v, v_pmask), v_prefix));
                v128_t vs = wasm_i32x4_shl(v, lsh);
                uint64_t m3 = (uint64_t)(uint32_t)wasm_i32x4_bitmask(vs);
                vs = wasm_i32x4_add(vs, vs);
                uint64_t m2 = (uint64_t)(uint32_t)wasm_i32x4_bitmask(vs);
                vs = wasm_i32x4_add(vs, vs);
                uint64_t m1 = (uint64_t)(uint32_t)wasm_i32x4_bitmask(vs);
                vs = wasm_i32x4_add(vs, vs);
                uint64_t m0 = (uint64_t)(uint32_t)wasm_i32x4_bitmask(vs);
                int sh = g * 4;
                eq |= me << sh; b0 |= m0 << sh; b1 |= m1 << sh; b2 |= m2 << sh; b3 |= m3 << sh;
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
#if SEL_OH_ALL32
    uint32_t r = SEL_FN(select32_onehot)(x, n, (uint64_t)k, mode);
    ttsort_wipe_spills_4096();
    return r;
#else
#if SEL_HAS_OH
    if (n >= SEL_OH_MIN_N) {
        uint32_t r = SEL_FN(select32_onehot)(x, n, (uint64_t)k, mode);
        ttsort_wipe_spills_4096();
        return r;
    }
#endif
#if SEL_HAS_4B
    if (n >= SEL_4B_MIN_N_32) return SEL_FN(select32_4b)(x, n, (uint64_t)k, mode);
#endif
    return SEL_FN(select32_4a)(x, n, (uint64_t)k, mode);
#endif
}

int32_t SEL_FN(int32_select)(const int32_t *x, long long n, long long k) {
    if (n <= 0) return 0;
    SEL_TRY_SORTED(int32_t, int32);
    uint32_t u = SEL_FN(select32_dispatch)((const uint32_t *)x, n, k, 0);
    return (int32_t)(u ^ 0x80000000u);
}

uint32_t SEL_FN(uint32_select)(const uint32_t *x, long long n, long long k) {
    if (n <= 0) return 0u;
    SEL_TRY_SORTED(uint32_t, uint32);
    return SEL_FN(select32_dispatch)(x, n, k, 1);
}

float SEL_FN(float32_select)(const float *x, long long n, long long k) {
    if (n <= 0) return 0.0f;
    SEL_TRY_SORTED(float, float32);
    uint32_t o = SEL_FN(select32_dispatch)((const uint32_t *)x, n, k, 2);
    return ttsort_ord_u32_to_f32(o);
}

/* 64-bit key transforms (mode: 0=i64, 1=u64, 2=f64). */

SEL_AINLINE uint64_t SEL_FN(xform_u64_scalar)(uint64_t v, uint64_t xmask, uint64_t fmask) {
    return v ^ ((((0ULL - (v >> 63)) ^ ttsort_optblocker_64) & fmask) | xmask);
}

#if SEL_BACKEND == 3
SEL_AINLINE __m512i SEL_FN(load_u64_v512_int)(const uint64_t *p, __m512i vx) {
    return _mm512_xor_si512(_mm512_loadu_si512((const void *)p), vx);
}
SEL_AINLINE __m512i SEL_FN(load_u64_v512_flt)(const uint64_t *p, __m512i vsign) {
    __m512i v = _mm512_loadu_si512((const void *)p);
    return _mm512_xor_si512(v, _mm512_or_si512(_mm512_srai_epi64(v, 63), vsign));
}
#elif SEL_BACKEND == 2
SEL_AINLINE __m256i SEL_FN(load_s64_v256_flt)(const uint64_t *p) {
    __m256i v = _mm256_loadu_si256((const __m256i *)p);
    __m256i m = _mm256_srli_epi64(_mm256_cmpgt_epi64(_mm256_setzero_si256(), v), 1);
    return _mm256_xor_si256(v, m);
}
SEL_AINLINE __m256i SEL_FN(load_u64_v256_flt)(const uint64_t *p, __m256i vsign) {
    __m256i v = _mm256_loadu_si256((const __m256i *)p);
    __m256i neg = _mm256_cmpgt_epi64(_mm256_setzero_si256(), v);
    return _mm256_xor_si256(v, _mm256_or_si256(neg, vsign));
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
#elif SEL_BACKEND == 5
SEL_AINLINE __m128i SEL_FN(load_u64_v128_m)(const uint64_t *p, __m128i vx, __m128i vf) {
    __m128i v = _mm_loadu_si128((const __m128i *)p);
    __m128i neg = _mm_cmpgt_epi64(_mm_setzero_si128(), v);
    return _mm_xor_si128(v, _mm_or_si128(_mm_and_si128(neg, vf), vx));
}
SEL_AINLINE uint64_t SEL_FN(hsum_u64_v128)(__m128i v) {
    __m128i s = _mm_add_epi64(v, _mm_unpackhi_epi64(v, v));
    return (uint64_t)_mm_cvtsi128_si64(s);
}
#elif SEL_BACKEND == 6
SEL_AINLINE v128_t SEL_FN(load_u64_w128_m)(const uint64_t *p, v128_t vx, v128_t vf) {
    v128_t v = wasm_v128_load(p);
    v128_t s = wasm_i64x2_shr(v, 63);
    return wasm_v128_xor(v, wasm_v128_or(wasm_v128_and(s, vf), vx));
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
                          SEL_FN(load_v256_xor)(x + i, vsx),
                          SEL_FN(load_v256_xor)(x + i + 4, vsx), n);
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
#elif SEL_BACKEND == 5
        __m128i vt1 = _mm_set1_epi64x((int64_t)(t1 ^ 0x8000000000000000ULL));
        __m128i vt2 = _mm_set1_epi64x((int64_t)(t2 ^ 0x8000000000000000ULL));
        __m128i vt3 = _mm_set1_epi64x((int64_t)(t3 ^ 0x8000000000000000ULL));
        __m128i vsx = _mm_set1_epi64x((int64_t)(xmask ^ 0x8000000000000000ULL));
        __m128i vf  = _mm_set1_epi64x((int64_t)(mode == 2 ? 0x7FFFFFFFFFFFFFFFULL : 0ULL));
        __m128i a1 = _mm_setzero_si128(), a2 = _mm_setzero_si128(), a3 = _mm_setzero_si128();
        for (; i + 2 <= n; i += 2) {
            __m128i v0 = SEL_FN(load_u64_v128_m)(x + i, vsx, vf);
            a1 = _mm_sub_epi64(a1, _mm_cmpgt_epi64(vt1, v0));
            a2 = _mm_sub_epi64(a2, _mm_cmpgt_epi64(vt2, v0));
            a3 = _mm_sub_epi64(a3, _mm_cmpgt_epi64(vt3, v0));
        }
        c1 = SEL_FN(hsum_u64_v128)(a1);
        c2 = SEL_FN(hsum_u64_v128)(a2);
        c3 = SEL_FN(hsum_u64_v128)(a3);
#elif SEL_BACKEND == 6
        v128_t vt1 = wasm_i64x2_splat((int64_t)(t1 ^ 0x8000000000000000ULL));
        v128_t vt2 = wasm_i64x2_splat((int64_t)(t2 ^ 0x8000000000000000ULL));
        v128_t vt3 = wasm_i64x2_splat((int64_t)(t3 ^ 0x8000000000000000ULL));
        v128_t vsx = wasm_u64x2_splat(xmask ^ 0x8000000000000000ULL);
        v128_t vf  = wasm_u64x2_splat(mode == 2 ? 0x7FFFFFFFFFFFFFFFULL : 0ULL);
        v128_t a1 = wasm_u64x2_splat(0ULL), a2 = wasm_u64x2_splat(0ULL), a3 = wasm_u64x2_splat(0ULL);
        for (; i + 2 <= n; i += 2) {
            v128_t v0 = SEL_FN(load_u64_w128_m)(x + i, vsx, vf);
            a1 = wasm_i64x2_sub(a1, wasm_i64x2_gt(vt1, v0));
            a2 = wasm_i64x2_sub(a2, wasm_i64x2_gt(vt2, v0));
            a3 = wasm_i64x2_sub(a3, wasm_i64x2_gt(vt3, v0));
        }
        c1 = wasm_u64x2_extract_lane(a1, 0) + wasm_u64x2_extract_lane(a1, 1);
        c2 = wasm_u64x2_extract_lane(a2, 0) + wasm_u64x2_extract_lane(a2, 1);
        c3 = wasm_u64x2_extract_lane(a3, 0) + wasm_u64x2_extract_lane(a3, 1);
#elif SEL_BACKEND == 7
        svbool_t pg = svptrue_b64();
        long long w = (long long)svcntd();
        svuint64_t vt1 = svdup_n_u64(t1), vt2 = svdup_n_u64(t2), vt3 = svdup_n_u64(t3);
        svuint64_t vx = svdup_n_u64(xmask), vf = svdup_n_u64(fmask);
        for (; i + w <= n; i += w) {
            svuint64_t v = svld1_u64(pg, x + i);
            svuint64_t s = svreinterpret_u64_s64(svasr_n_s64_x(pg, svreinterpret_s64_u64(v), 63));
            v = sveor_u64_x(pg, v, svorr_u64_x(pg, svand_u64_x(pg, s, vf), vx));
            c1 += svcntp_b64(pg, svcmplt_u64(pg, v, vt1));
            c2 += svcntp_b64(pg, svcmplt_u64(pg, v, vt2));
            c3 += svcntp_b64(pg, svcmplt_u64(pg, v, vt3));
        }
#elif SEL_BACKEND == 8
        size_t vl = __riscv_vsetvlmax_e64m1();
        long long w = (long long)vl;
        for (; i + w <= n; i += w) {
            vuint64m1_t v = __riscv_vle64_v_u64m1(x + i, vl);
            vuint64m1_t s = __riscv_vreinterpret_v_i64m1_u64m1(
                __riscv_vsra_vx_i64m1(__riscv_vreinterpret_v_u64m1_i64m1(v), 63, vl));
            v = __riscv_vxor_vv_u64m1(v,
                __riscv_vor_vx_u64m1(__riscv_vand_vx_u64m1(s, fmask, vl), xmask, vl), vl);
            c1 += (uint64_t)__riscv_vcpop_m_b64(__riscv_vmsltu_vx_u64m1_b64(v, t1, vl), vl);
            c2 += (uint64_t)__riscv_vcpop_m_b64(__riscv_vmsltu_vx_u64m1_b64(v, t2, vl), vl);
            c3 += (uint64_t)__riscv_vcpop_m_b64(__riscv_vmsltu_vx_u64m1_b64(v, t3, vl), vl);
        }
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
#if SEL_HAS_4B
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

#if SEL_BACKEND == 4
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
#elif SEL_BACKEND == 5
        __m128i vx = _mm_set1_epi64x((int64_t)xmask);
        __m128i vf = _mm_set1_epi64x((int64_t)fmask);
        __m128i v_pmask  = _mm_set1_epi64x((int64_t)pmask);
        __m128i v_prefix = _mm_set1_epi64x((int64_t)prefix);
        int lsh = 60 - shift;
        for (; i + 64 <= n; i += 64) {
            uint64_t eq = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            for (int g = 0; g < 32; g++) {
                __m128i v = SEL_FN(load_u64_v128_m)(x + i + g * 2, vx, vf);
                uint64_t me = (shift == 60)
                    ? 0x3ULL
                    : (uint64_t)(uint32_t)_mm_movemask_pd(
                          _mm_castsi128_pd(_mm_cmpeq_epi64(_mm_and_si128(v, v_pmask), v_prefix)));
                __m128i vs = _mm_slli_epi64(v, lsh);
                uint64_t m3 = (uint64_t)(uint32_t)_mm_movemask_pd(_mm_castsi128_pd(vs));
                vs = _mm_add_epi64(vs, vs);
                uint64_t m2 = (uint64_t)(uint32_t)_mm_movemask_pd(_mm_castsi128_pd(vs));
                vs = _mm_add_epi64(vs, vs);
                uint64_t m1 = (uint64_t)(uint32_t)_mm_movemask_pd(_mm_castsi128_pd(vs));
                vs = _mm_add_epi64(vs, vs);
                uint64_t m0 = (uint64_t)(uint32_t)_mm_movemask_pd(_mm_castsi128_pd(vs));
                int sh = g * 2;
                eq |= me << sh; b0 |= m0 << sh; b1 |= m1 << sh; b2 |= m2 << sh; b3 |= m3 << sh;
            }
            SEL_FN(minterm_accum)(eq, b0, b1, b2, b3, cnt);
        }
#elif SEL_BACKEND == 6
        v128_t vx = wasm_u64x2_splat(xmask), vf = wasm_u64x2_splat(fmask);
        v128_t v_pmask = wasm_u64x2_splat(pmask), v_prefix = wasm_u64x2_splat(prefix);
        uint32_t lsh = (uint32_t)(60 - shift);
        for (; i + 64 <= n; i += 64) {
            uint64_t eq = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            for (int g = 0; g < 32; g++) {
                v128_t v = SEL_FN(load_u64_w128_m)(x + i + g * 2, vx, vf);
                uint64_t me = (shift == 60)
                    ? 0x3ULL
                    : (uint64_t)(uint32_t)wasm_i64x2_bitmask(wasm_i64x2_eq(wasm_v128_and(v, v_pmask), v_prefix));
                v128_t vs = wasm_i64x2_shl(v, lsh);
                uint64_t m3 = (uint64_t)(uint32_t)wasm_i64x2_bitmask(vs);
                vs = wasm_i64x2_add(vs, vs);
                uint64_t m2 = (uint64_t)(uint32_t)wasm_i64x2_bitmask(vs);
                vs = wasm_i64x2_add(vs, vs);
                uint64_t m1 = (uint64_t)(uint32_t)wasm_i64x2_bitmask(vs);
                vs = wasm_i64x2_add(vs, vs);
                uint64_t m0 = (uint64_t)(uint32_t)wasm_i64x2_bitmask(vs);
                int sh = g * 2;
                eq |= me << sh; b0 |= m0 << sh; b1 |= m1 << sh; b2 |= m2 << sh; b3 |= m3 << sh;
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
#if SEL_HAS_OH
    if (n >= SEL_OH_MIN_N) {
        uint64_t r = SEL_FN(select64_onehot)(x, n, (uint64_t)k, mode);
        ttsort_wipe_spills_4096();
        return r;
    }
#endif
#if SEL_HAS_4B
    if (n >= SEL_4B_MIN_N_64) return SEL_FN(select64_4b)(x, n, (uint64_t)k, mode);
#endif
    return SEL_FN(select64_4a)(x, n, (uint64_t)k, mode);
}

int64_t SEL_FN(int64_select)(const int64_t *x, long long n, long long k) {
    if (n <= 0) return 0;
    SEL_TRY_SORTED(int64_t, int64);
    uint64_t u = SEL_FN(select64_dispatch)((const uint64_t *)x, n, k, 0);
    return (int64_t)(u ^ 0x8000000000000000ULL);
}

uint64_t SEL_FN(uint64_select)(const uint64_t *x, long long n, long long k) {
    if (n <= 0) return 0ULL;
    SEL_TRY_SORTED(uint64_t, uint64);
    return SEL_FN(select64_dispatch)(x, n, k, 1);
}

double SEL_FN(float64_select)(const double *x, long long n, long long k) {
    if (n <= 0) return 0.0;
    SEL_TRY_SORTED(double, float64);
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
#elif SEL_BACKEND == 5
        __m128i vt1 = _mm_set1_epi16((int16_t)(t1 ^ 0x8000u));
        __m128i vt2 = _mm_set1_epi16((int16_t)(t2 ^ 0x8000u));
        __m128i vt3 = _mm_set1_epi16((int16_t)(t3 ^ 0x8000u));
        __m128i vsx = _mm_set1_epi16((int16_t)(is_signed ? 0u : 0x8000u));
        for (; i + 8 <= n; i += 8) {
            __m128i v = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(x + i)), vsx);
            uint32_t m1 = (uint32_t)_mm_movemask_epi8(_mm_cmpgt_epi16(vt1, v));
            uint32_t m2 = (uint32_t)_mm_movemask_epi8(_mm_cmpgt_epi16(vt2, v));
            uint32_t m3 = (uint32_t)_mm_movemask_epi8(_mm_cmpgt_epi16(vt3, v));
            c1 += SEL_FN(popcnt64)((uint64_t)m1) >> 1;
            c2 += SEL_FN(popcnt64)((uint64_t)m2) >> 1;
            c3 += SEL_FN(popcnt64)((uint64_t)m3) >> 1;
        }
#elif SEL_BACKEND == 6
        v128_t vt1 = wasm_u16x8_splat((uint16_t)t1);
        v128_t vt2 = wasm_u16x8_splat((uint16_t)t2);
        v128_t vt3 = wasm_u16x8_splat((uint16_t)t3);
        v128_t vx  = wasm_u16x8_splat((uint16_t)xmask);
        while (i + 8 <= n) {
            long long lim = n - 8;
            if (lim > i + 32768) lim = i + 32768;
            v128_t a1 = wasm_u16x8_splat(0u), a2 = wasm_u16x8_splat(0u), a3 = wasm_u16x8_splat(0u);
            for (; i <= lim; i += 8) {
                v128_t v = wasm_v128_xor(wasm_v128_load(x + i), vx);
                a1 = wasm_i16x8_sub(a1, wasm_u16x8_lt(v, vt1));
                a2 = wasm_i16x8_sub(a2, wasm_u16x8_lt(v, vt2));
                a3 = wasm_i16x8_sub(a3, wasm_u16x8_lt(v, vt3));
            }
            v128_t p1 = wasm_u32x4_extadd_pairwise_u16x8(a1);
            v128_t p2 = wasm_u32x4_extadd_pairwise_u16x8(a2);
            v128_t p3 = wasm_u32x4_extadd_pairwise_u16x8(a3);
            c1 += (uint64_t)wasm_u32x4_extract_lane(p1, 0) + (uint64_t)wasm_u32x4_extract_lane(p1, 1)
                + (uint64_t)wasm_u32x4_extract_lane(p1, 2) + (uint64_t)wasm_u32x4_extract_lane(p1, 3);
            c2 += (uint64_t)wasm_u32x4_extract_lane(p2, 0) + (uint64_t)wasm_u32x4_extract_lane(p2, 1)
                + (uint64_t)wasm_u32x4_extract_lane(p2, 2) + (uint64_t)wasm_u32x4_extract_lane(p2, 3);
            c3 += (uint64_t)wasm_u32x4_extract_lane(p3, 0) + (uint64_t)wasm_u32x4_extract_lane(p3, 1)
                + (uint64_t)wasm_u32x4_extract_lane(p3, 2) + (uint64_t)wasm_u32x4_extract_lane(p3, 3);
        }
#elif SEL_BACKEND == 7
        svbool_t pg = svptrue_b16();
        long long w = (long long)svcnth();
        svuint16_t vt1 = svdup_n_u16((uint16_t)t1), vt2 = svdup_n_u16((uint16_t)t2), vt3 = svdup_n_u16((uint16_t)t3);
        svuint16_t vx = svdup_n_u16((uint16_t)xmask);
        for (; i + w <= n; i += w) {
            svuint16_t v = sveor_u16_x(pg, svld1_u16(pg, x + i), vx);
            c1 += svcntp_b16(pg, svcmplt_u16(pg, v, vt1));
            c2 += svcntp_b16(pg, svcmplt_u16(pg, v, vt2));
            c3 += svcntp_b16(pg, svcmplt_u16(pg, v, vt3));
        }
#elif SEL_BACKEND == 8
        size_t vl = __riscv_vsetvlmax_e16m1();
        long long w = (long long)vl;
        for (; i + w <= n; i += w) {
            vuint16m1_t v = __riscv_vxor_vx_u16m1(__riscv_vle16_v_u16m1(x + i, vl), (uint16_t)xmask, vl);
            c1 += (uint64_t)__riscv_vcpop_m_b16(__riscv_vmsltu_vx_u16m1_b16(v, (uint16_t)t1, vl), vl);
            c2 += (uint64_t)__riscv_vcpop_m_b16(__riscv_vmsltu_vx_u16m1_b16(v, (uint16_t)t2, vl), vl);
            c3 += (uint64_t)__riscv_vcpop_m_b16(__riscv_vmsltu_vx_u16m1_b16(v, (uint16_t)t3, vl), vl);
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

static uint16_t SEL_FN(select16_dispatch)(const uint16_t *x, long long n, long long k, int is_signed) {
#if SEL_BACKEND == 3
    if (n >= SEL_OH_MIN_N_16) {
        uint16_t r = SEL_FN(select16_onehot)(x, n, (uint64_t)(k < 0 ? 0 : (k >= n ? n - 1 : k)), is_signed ? 0 : 1);
        ttsort_wipe_spills_4096();
        return r;
    }
#endif
    return SEL_FN(select16_4a)(x, n, k, is_signed);
}

int16_t SEL_FN(int16_select)(const int16_t *x, long long n, long long k) {
    if (n <= 0) return 0;
    uint16_t u = SEL_FN(select16_dispatch)((const uint16_t *)x, n, k, 1);
    return (int16_t)(uint16_t)(u ^ 0x8000u);
}

uint16_t SEL_FN(uint16_select)(const uint16_t *x, long long n, long long k) {
    if (n <= 0) return 0u;
    return SEL_FN(select16_dispatch)(x, n, k, 0);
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
#undef SEL_HAS_4B
#undef SEL_TRY_SORTED
#ifdef SEL_SORT_BYTES
#undef SEL_SORT_BYTES
#undef SEL_SORT_MAX_N
#undef SEL_SORT_N
#undef SEL_DEF_SORTED
#undef SEL_HIDE_PTR
#endif
#undef SEL_OH_ALL32
#undef SEL_4B_MIN_N_32
#undef SEL_4B_MIN_N_64
#undef SEL_PFX
#undef SEL_BACKEND
#if SEL_HAS_OH
#undef SEL_OH_MIN_N
#undef SEL_OH_MIN_N_16
#undef SEL_OV
#undef SEL_OV_BYTES
#undef SEL_OV_LD
#undef SEL_OV_ZERO
#undef SEL_OV_XOR
#undef SEL_OV_AND
#undef SEL_OV_SRL
#undef SEL_OV_SLL
#undef SEL_OV_SET16
#undef SEL_OH_BLOCKS
#undef SEL_OH_LEVELS
#undef SEL_OH_CSA16
#undef SEL_DEF_ONEHOT
#undef SEL_OH_LD16
#undef SEL_OH_LD32
#undef SEL_OH_LD64
#undef SEL_OH_ROW
#undef SEL_OH_SET16
#undef SEL_OH_SET32
#undef SEL_OH_SET64
#endif
#undef SEL_HAS_OH
