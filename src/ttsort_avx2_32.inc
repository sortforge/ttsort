/* AVX2 32-bit sorting engine template (int32x8 signed and uint32x8 native unsigned).
 *
 * Required macros before #include:
 *   A32_PFX        - internal symbol prefix (tt32 or ttu32)
 *   A32_TY         - element type (int32_t or uint32_t)
 *   A32_MIN        - 8-lane 32-bit min intrinsic (_mm256_min_epi32 or _mm256_min_epu32)
 *   A32_MAX        - 8-lane 32-bit max intrinsic (_mm256_max_epi32 or _mm256_max_epu32)
 *   A32_INF        - sentinel max constant (INT32_MAX or (int32_t)UINT32_MAX)
 *   A32_SCALAR_MM  - scalar CT minmax function (ttsort_ct_minmax32 or ttsort_ct_minmax_u32)
 *   A32_SORT_SMALL - small-N scalar sort (ttsort_sort_small32 or ttsort_sort_small_u32)
 * Optional:
 *   A32_NATIVE_UINT - define for native unsigned uint32 instantiation
 */
#define A32_CAT2(a, b) a##_##b
#define A32_CAT(a, b)  A32_CAT2(a, b)
#define A32_FN(name)   A32_CAT(A32_PFX, name)

#define A32_MM(a, b) do { \
    __m256i tt_lo = A32_MIN((a), (b)); \
    (b) = A32_MAX((a), (b)); \
    (a) = tt_lo; \
} while (0)

/* Fused final compare + unmix: 2x unpack32 + 2x perm2x128 + MM + 2x unpack32
 * (saves 2 vperm + 2 shuffles + FP/int domain crossing per pair vs SPLIT_P128+SPLIT_EO+vpermq). */
#define A32_FINISH_PAIR_256(u0, u1) do { \
    __m256i fp_t0 = _mm256_unpacklo_epi32((u0), (u1)); \
    __m256i fp_t1 = _mm256_unpackhi_epi32((u0), (u1)); \
    __m256i fp_lo = _mm256_permute2x128_si256(fp_t0, fp_t1, 0x20); \
    __m256i fp_hi = _mm256_permute2x128_si256(fp_t0, fp_t1, 0x31); \
    A32_MM(fp_lo, fp_hi); \
    (u0) = _mm256_unpacklo_epi32(fp_lo, fp_hi); \
    (u1) = _mm256_unpackhi_epi32(fp_lo, fp_hi); \
} while (0)

#define A32_SCALAR(a, b) A32_SCALAR_MM(&(a), &(b))

static inline __m256i A32_FN(tail_load)(const A32_TY *ptr, long long rem) {
    __m256i inf = _mm256_set1_epi32((int)(A32_INF));
    __m256i d = _mm256_sub_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                                 _mm256_set1_epi32((int)rem));
    __m256i sh = _mm256_permutevar8x32_epi32(LOAD(ptr + rem - 8), d);
    return _mm256_castps_si256(_mm256_blendv_ps(
        _mm256_castsi256_ps(inf), _mm256_castsi256_ps(sh), _mm256_castsi256_ps(d)));
}

static inline void A32_FN(tail_store)(A32_TY *ptr, long long rem, __m256i v) {
    __m256i s = _mm256_sub_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                                 _mm256_set1_epi32((int)(8 - rem)));
    __m256i vsh = _mm256_permutevar8x32_epi32(v, s);
    __m256i keep = LOAD(ptr + rem - 8);
    STORE(ptr + rem - 8, _mm256_castps_si256(_mm256_blendv_ps(
        _mm256_castsi256_ps(vsh), _mm256_castsi256_ps(keep), _mm256_castsi256_ps(s))));
}

#define VPM_PFX               A32_PFX
#define VPM_TY                A32_TY
#define VPM_VEC               __m256i
#define VPM_LOAD              LOAD
#define VPM_STORE             STORE
#define VPM_MM                A32_MM
#define VPM_REV               REV8_I32
#define VPM_LANES             8
#define VPM_EMIT_3X           1
#define VPM_EMIT_VMERGE_16    1
#if TTSORT_MAX_STACK_BYTES < 4096
#define VPM_REVERSE_ONLY      1
#endif
#include "ttsort_vpm.inc"

TTSORT_NOINLINE static void A32_FN(sort_16_up)(A32_TY *x) {
    const __m256i rev8 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    __m256i v0 = LOAD(x + 0), v1 = LOAD(x + 8);
    A32_MM(v0, v1); v1 = _mm256_shuffle_epi32(v1, 0xB1); A32_MM(v0, v1); SPLIT_EO(v0, v1);
    A32_MM(v0, v1); v1 = _mm256_shuffle_epi32(v1, 0x1B); A32_MM(v0, v1); SPLIT_U64(v0, v1);
    A32_MM(v0, v1); SPLIT_EO(v0, v1); A32_MM(v0, v1);
    v1 = _mm256_permutevar8x32_epi32(v1, rev8);
    A32_MM(v0, v1); SPLIT_EO(v0, v1); A32_MM(v0, v1); SPLIT_EO(v0, v1); A32_MM(v0, v1);
    A32_FINISH_PAIR_256(v0, v1);
    STORE(x + 0, v0); STORE(x + 8, v1);
}

TTSORT_NOINLINE static void A32_FN(sort_32_up)(A32_TY *x) {
    const __m256i rev8 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    __m256i v0 = LOAD(x + 0), v1 = LOAD(x + 8);
    __m256i v2 = LOAD(x + 16), v3 = LOAD(x + 24);
    A32_MM(v0, v1); A32_MM(v2, v3); A32_MM(v0, v2); A32_MM(v1, v3); A32_MM(v1, v2);
    v3 = _mm256_shuffle_epi32(v3, 0xB1); A32_MM(v0, v3); v1 = _mm256_shuffle_epi32(v1, 0xB1);
    A32_MM(v2, v1); A32_MM(v0, v2); A32_MM(v1, v3); SPLIT_EO(v0, v2); A32_MM(v0, v2);
    SPLIT_EO(v1, v3); A32_MM(v1, v3); v3 = _mm256_shuffle_epi32(v3, 0x1B); A32_MM(v0, v3);
    v2 = _mm256_shuffle_epi32(v2, 0x1B); A32_MM(v1, v2); A32_MM(v0, v1); A32_MM(v2, v3);
    SPLIT_U64(v0, v1); A32_MM(v0, v1); SPLIT_U64(v2, v3); A32_MM(v2, v3); SPLIT_EO(v0, v1);
    A32_MM(v0, v1); SPLIT_EO(v2, v3); A32_MM(v2, v3);
    v3 = _mm256_permutevar8x32_epi32(v3, rev8); A32_MM(v0, v3);
    v1 = _mm256_permutevar8x32_epi32(v1, rev8); A32_MM(v2, v1);
    A32_MM(v0, v2); A32_MM(v1, v3);
    SPLIT_EO(v0, v2); A32_MM(v0, v2); SPLIT_EO(v1, v3); A32_MM(v1, v3);
    SPLIT_EO(v0, v2); A32_MM(v0, v2); SPLIT_EO(v1, v3); A32_MM(v1, v3);
    A32_FINISH_PAIR_256(v0, v2);
    A32_FINISH_PAIR_256(v1, v3);
    STORE(x + 0, v0); STORE(x + 8, v2); STORE(x + 16, v1); STORE(x + 24, v3);
}

TTSORT_NOINLINE static void A32_FN(sort_64_up)(A32_TY *x) {
    const __m256i rev8 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    __m256i v0 = LOAD(x + 0), v1 = LOAD(x + 8);
    __m256i v2 = LOAD(x + 16), v3 = LOAD(x + 24);
    __m256i v4 = LOAD(x + 32), v5 = LOAD(x + 40);
    __m256i v6 = LOAD(x + 48), v7 = LOAD(x + 56);
    A32_MM(v0, v2); A32_MM(v1, v3); A32_MM(v4, v6); A32_MM(v5, v7); A32_MM(v0, v4);
    A32_MM(v1, v5); A32_MM(v2, v6); A32_MM(v3, v7); A32_MM(v0, v1); A32_MM(v2, v3);
    A32_MM(v4, v5); A32_MM(v6, v7); A32_MM(v2, v4); A32_MM(v3, v5); A32_MM(v1, v4);
    A32_MM(v3, v6); A32_MM(v1, v2); A32_MM(v3, v4); A32_MM(v5, v6);
    v7 = _mm256_shuffle_epi32(v7, 0xB1); A32_MM(v0, v7); v1 = _mm256_shuffle_epi32(v1, 0xB1);
    A32_MM(v6, v1); v5 = _mm256_shuffle_epi32(v5, 0xB1); A32_MM(v2, v5);
    v3 = _mm256_shuffle_epi32(v3, 0xB1); A32_MM(v4, v3); A32_MM(v0, v4); A32_MM(v1, v5);
    A32_MM(v2, v6); A32_MM(v3, v7); A32_MM(v0, v2); A32_MM(v1, v3); A32_MM(v4, v6);
    A32_MM(v5, v7); SPLIT_EO(v0, v2); A32_MM(v0, v2); SPLIT_EO(v4, v6); A32_MM(v4, v6);
    SPLIT_EO(v1, v3); A32_MM(v1, v3); SPLIT_EO(v5, v7); A32_MM(v5, v7);
    v7 = _mm256_shuffle_epi32(v7, 0x1B); A32_MM(v0, v7); v6 = _mm256_shuffle_epi32(v6, 0x1B);
    A32_MM(v1, v6); v2 = _mm256_shuffle_epi32(v2, 0x1B); A32_MM(v5, v2);
    v3 = _mm256_shuffle_epi32(v3, 0x1B); A32_MM(v4, v3); A32_MM(v0, v1); A32_MM(v2, v3);
    A32_MM(v4, v5); A32_MM(v6, v7); A32_MM(v0, v4); A32_MM(v1, v5); A32_MM(v2, v6);
    A32_MM(v3, v7); SPLIT_U64(v0, v4); A32_MM(v0, v4); SPLIT_U64(v1, v5); A32_MM(v1, v5);
    SPLIT_U64(v2, v6); A32_MM(v2, v6); SPLIT_U64(v3, v7); A32_MM(v3, v7); SPLIT_EO(v0, v4);
    A32_MM(v0, v4); SPLIT_EO(v1, v5); A32_MM(v1, v5); SPLIT_EO(v2, v6); A32_MM(v2, v6);
    SPLIT_EO(v3, v7); A32_MM(v3, v7);
    v7 = _mm256_permutevar8x32_epi32(v7, rev8); A32_MM(v0, v7);
    v6 = _mm256_permutevar8x32_epi32(v6, rev8); A32_MM(v1, v6);
    v5 = _mm256_permutevar8x32_epi32(v5, rev8); A32_MM(v2, v5);
    v4 = _mm256_permutevar8x32_epi32(v4, rev8); A32_MM(v3, v4);
    A32_MM(v0, v2); A32_MM(v1, v3); A32_MM(v4, v6); A32_MM(v5, v7);
    A32_MM(v0, v1); A32_MM(v2, v3); A32_MM(v4, v5); A32_MM(v6, v7);
    SPLIT_EO(v0, v1); A32_MM(v0, v1); SPLIT_EO(v2, v3); A32_MM(v2, v3);
    SPLIT_EO(v4, v5); A32_MM(v4, v5); SPLIT_EO(v6, v7); A32_MM(v6, v7);
    SPLIT_EO(v0, v1); A32_MM(v0, v1); SPLIT_EO(v2, v3); A32_MM(v2, v3);
    SPLIT_EO(v4, v5); A32_MM(v4, v5); SPLIT_EO(v6, v7); A32_MM(v6, v7);
    A32_FINISH_PAIR_256(v0, v1); A32_FINISH_PAIR_256(v2, v3);
    A32_FINISH_PAIR_256(v4, v5); A32_FINISH_PAIR_256(v6, v7);
    STORE(x + 0, v0); STORE(x + 8, v1); STORE(x + 16, v2); STORE(x + 24, v3);
    STORE(x + 32, v4); STORE(x + 40, v5); STORE(x + 48, v6); STORE(x + 56, v7);
}

TTSORT_NOINLINE static void A32_FN(sort_128)(A32_TY *x, int down) {
    __m256i v0 = LOAD(x + 0), v1 = LOAD(x + 8);
    __m256i v2 = LOAD(x + 16), v3 = LOAD(x + 24);
    __m256i v4 = LOAD(x + 32), v5 = LOAD(x + 40);
    __m256i v6 = LOAD(x + 48), v7 = LOAD(x + 56);
    __m256i v8 = LOAD(x + 64), v9 = LOAD(x + 72);
    __m256i v10 = LOAD(x + 80), v11 = LOAD(x + 88);
    __m256i v12 = LOAD(x + 96), v13 = LOAD(x + 104);
    __m256i v14 = LOAD(x + 112), v15 = LOAD(x + 120);
    A32_MM(v0, v13); A32_MM(v1, v12); A32_MM(v2, v15); A32_MM(v3, v14); A32_MM(v4, v8);
    A32_MM(v5, v6); A32_MM(v7, v11); A32_MM(v9, v10); A32_MM(v0, v5); A32_MM(v1, v7);
    A32_MM(v2, v9); A32_MM(v3, v4); A32_MM(v6, v13); A32_MM(v8, v14); A32_MM(v10, v15);
    A32_MM(v11, v12); A32_MM(v0, v1); A32_MM(v2, v3); A32_MM(v4, v5); A32_MM(v6, v8);
    A32_MM(v7, v9); A32_MM(v10, v11); A32_MM(v12, v13); A32_MM(v14, v15); A32_MM(v0, v2);
    A32_MM(v1, v3); A32_MM(v4, v10); A32_MM(v5, v11); A32_MM(v6, v7); A32_MM(v8, v9);
    A32_MM(v12, v14); A32_MM(v13, v15); A32_MM(v1, v2); A32_MM(v3, v12); A32_MM(v4, v6);
    A32_MM(v5, v7); A32_MM(v8, v10); A32_MM(v9, v11); A32_MM(v13, v14); A32_MM(v1, v4);
    A32_MM(v2, v6); A32_MM(v5, v8); A32_MM(v7, v10); A32_MM(v9, v13); A32_MM(v11, v14);
    A32_MM(v2, v4); A32_MM(v3, v6); A32_MM(v9, v12); A32_MM(v11, v13); A32_MM(v3, v5);
    A32_MM(v6, v8); A32_MM(v7, v9); A32_MM(v10, v12); A32_MM(v3, v4); A32_MM(v5, v6);
    A32_MM(v7, v8); A32_MM(v9, v10); A32_MM(v11, v12); A32_MM(v6, v7); A32_MM(v8, v9);
    v15 = _mm256_shuffle_epi32(v15, 0xB1); A32_MM(v0, v15); v1 = _mm256_shuffle_epi32(v1, 0xB1);
    A32_MM(v14, v1); v13 = _mm256_shuffle_epi32(v13, 0xB1); A32_MM(v2, v13);
    v3 = _mm256_shuffle_epi32(v3, 0xB1); A32_MM(v12, v3); v11 = _mm256_shuffle_epi32(v11, 0xB1);
    A32_MM(v4, v11); v5 = _mm256_shuffle_epi32(v5, 0xB1); A32_MM(v10, v5);
    v9 = _mm256_shuffle_epi32(v9, 0xB1); A32_MM(v6, v9); v7 = _mm256_shuffle_epi32(v7, 0xB1);
    A32_MM(v8, v7); A32_MM(v0, v8); A32_MM(v1, v9); A32_MM(v2, v10); A32_MM(v3, v11);
    A32_MM(v4, v12); A32_MM(v5, v13); A32_MM(v6, v14); A32_MM(v7, v15); A32_MM(v0, v4);
    A32_MM(v1, v5); A32_MM(v2, v6); A32_MM(v3, v7); A32_MM(v8, v12); A32_MM(v9, v13);
    A32_MM(v10, v14); A32_MM(v11, v15); A32_MM(v0, v2); A32_MM(v1, v3); A32_MM(v4, v6);
    A32_MM(v5, v7); A32_MM(v8, v10); A32_MM(v9, v11); A32_MM(v12, v14); A32_MM(v13, v15);
    SPLIT_EO(v0, v2); A32_MM(v0, v2); SPLIT_EO(v4, v6); A32_MM(v4, v6); SPLIT_EO(v8, v10);
    A32_MM(v8, v10); SPLIT_EO(v12, v14); A32_MM(v12, v14); SPLIT_EO(v1, v3); A32_MM(v1, v3);
    SPLIT_EO(v5, v7); A32_MM(v5, v7); SPLIT_EO(v9, v11); A32_MM(v9, v11); SPLIT_EO(v13, v15);
    A32_MM(v13, v15); v15 = _mm256_shuffle_epi32(v15, 0x1B); A32_MM(v0, v15);
    v14 = _mm256_shuffle_epi32(v14, 0x1B); A32_MM(v1, v14); v2 = _mm256_shuffle_epi32(v2, 0x1B);
    A32_MM(v13, v2); v3 = _mm256_shuffle_epi32(v3, 0x1B); A32_MM(v12, v3);
    v11 = _mm256_shuffle_epi32(v11, 0x1B); A32_MM(v4, v11); v10 = _mm256_shuffle_epi32(v10, 0x1B);
    A32_MM(v5, v10); v6 = _mm256_shuffle_epi32(v6, 0x1B); A32_MM(v9, v6);
    v7 = _mm256_shuffle_epi32(v7, 0x1B); A32_MM(v8, v7); A32_MM(v0, v1); A32_MM(v2, v3);
    A32_MM(v4, v5); A32_MM(v6, v7); A32_MM(v8, v9); A32_MM(v10, v11); A32_MM(v12, v13);
    A32_MM(v14, v15); A32_MM(v0, v8); A32_MM(v1, v9); A32_MM(v2, v10); A32_MM(v3, v11);
    A32_MM(v4, v12); A32_MM(v5, v13); A32_MM(v6, v14); A32_MM(v7, v15); A32_MM(v0, v4);
    A32_MM(v1, v5); A32_MM(v2, v6); A32_MM(v3, v7); A32_MM(v8, v12); A32_MM(v9, v13);
    A32_MM(v10, v14); A32_MM(v11, v15); SPLIT_U64(v0, v4); A32_MM(v0, v4); SPLIT_U64(v8, v12);
    A32_MM(v8, v12); SPLIT_U64(v1, v5); A32_MM(v1, v5); SPLIT_U64(v9, v13); A32_MM(v9, v13);
    SPLIT_U64(v2, v6); A32_MM(v2, v6); SPLIT_U64(v10, v14); A32_MM(v10, v14); SPLIT_U64(v3, v7);
    A32_MM(v3, v7); SPLIT_U64(v11, v15); A32_MM(v11, v15); SPLIT_EO(v0, v4); A32_MM(v0, v4);
    SPLIT_EO(v8, v12); A32_MM(v8, v12); SPLIT_EO(v1, v5); A32_MM(v1, v5); SPLIT_EO(v9, v13);
    A32_MM(v9, v13); SPLIT_EO(v2, v6); A32_MM(v2, v6); SPLIT_EO(v10, v14); A32_MM(v10, v14);
    SPLIT_EO(v3, v7); A32_MM(v3, v7); SPLIT_EO(v11, v15); A32_MM(v11, v15);
    {
        const __m256i rev8 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        v15 = _mm256_permutevar8x32_epi32(v15, rev8); A32_MM(v0, v15);
        v14 = _mm256_permutevar8x32_epi32(v14, rev8); A32_MM(v1, v14);
        v13 = _mm256_permutevar8x32_epi32(v13, rev8); A32_MM(v2, v13);
        v12 = _mm256_permutevar8x32_epi32(v12, rev8); A32_MM(v3, v12);
        v4  = _mm256_permutevar8x32_epi32(v4,  rev8); A32_MM(v11, v4);
        v5  = _mm256_permutevar8x32_epi32(v5,  rev8); A32_MM(v10, v5);
        v6  = _mm256_permutevar8x32_epi32(v6,  rev8); A32_MM(v9, v6);
        v7  = _mm256_permutevar8x32_epi32(v7,  rev8); A32_MM(v8, v7);
    }
    A32_MM(v0, v2); A32_MM(v1, v3);
    A32_MM(v4, v6); A32_MM(v5, v7); A32_MM(v8, v10); A32_MM(v9, v11); A32_MM(v12, v14);
    A32_MM(v13, v15); A32_MM(v0, v1); A32_MM(v2, v3); A32_MM(v4, v5); A32_MM(v6, v7);
    A32_MM(v8, v9); A32_MM(v10, v11); A32_MM(v12, v13); A32_MM(v14, v15); A32_MM(v0, v8);
    A32_MM(v1, v9); A32_MM(v2, v10); A32_MM(v3, v11); A32_MM(v4, v12); A32_MM(v5, v13);
    A32_MM(v6, v14); A32_MM(v7, v15); SPLIT_EO(v0, v8); A32_MM(v0, v8); SPLIT_EO(v1, v9);
    A32_MM(v1, v9); SPLIT_EO(v2, v10); A32_MM(v2, v10); SPLIT_EO(v3, v11); A32_MM(v3, v11);
    SPLIT_EO(v4, v12); A32_MM(v4, v12); SPLIT_EO(v5, v13); A32_MM(v5, v13); SPLIT_EO(v6, v14);
    A32_MM(v6, v14); SPLIT_EO(v7, v15); A32_MM(v7, v15); SPLIT_EO(v0, v8); A32_MM(v0, v8);
    SPLIT_EO(v1, v9); A32_MM(v1, v9); SPLIT_EO(v2, v10); A32_MM(v2, v10); SPLIT_EO(v3, v11);
    A32_MM(v3, v11); SPLIT_EO(v4, v12); A32_MM(v4, v12); SPLIT_EO(v5, v13); A32_MM(v5, v13);
    SPLIT_EO(v6, v14); A32_MM(v6, v14); SPLIT_EO(v7, v15); A32_MM(v7, v15);
    if (!down) {
        A32_FINISH_PAIR_256(v0, v8);  STORE(x + 0,   v0); STORE(x + 8,   v8);
        A32_FINISH_PAIR_256(v1, v9);  STORE(x + 16,  v1); STORE(x + 24,  v9);
        A32_FINISH_PAIR_256(v2, v10); STORE(x + 32,  v2); STORE(x + 40,  v10);
        A32_FINISH_PAIR_256(v3, v11); STORE(x + 48,  v3); STORE(x + 56,  v11);
        A32_FINISH_PAIR_256(v4, v12); STORE(x + 64,  v4); STORE(x + 72,  v12);
        A32_FINISH_PAIR_256(v5, v13); STORE(x + 80,  v5); STORE(x + 88,  v13);
        A32_FINISH_PAIR_256(v6, v14); STORE(x + 96,  v6); STORE(x + 104, v14);
        A32_FINISH_PAIR_256(v7, v15); STORE(x + 112, v7); STORE(x + 120, v15);
    } else {
        const __m256i rev8 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        A32_FINISH_PAIR_256(v0, v8);  STORE(x + 120, _mm256_permutevar8x32_epi32(v0,  rev8)); STORE(x + 112, _mm256_permutevar8x32_epi32(v8,  rev8));
        A32_FINISH_PAIR_256(v1, v9);  STORE(x + 104, _mm256_permutevar8x32_epi32(v1,  rev8)); STORE(x + 96,  _mm256_permutevar8x32_epi32(v9,  rev8));
        A32_FINISH_PAIR_256(v2, v10); STORE(x + 88,  _mm256_permutevar8x32_epi32(v2,  rev8)); STORE(x + 80,  _mm256_permutevar8x32_epi32(v10, rev8));
        A32_FINISH_PAIR_256(v3, v11); STORE(x + 72,  _mm256_permutevar8x32_epi32(v3,  rev8)); STORE(x + 64,  _mm256_permutevar8x32_epi32(v11, rev8));
        A32_FINISH_PAIR_256(v4, v12); STORE(x + 56,  _mm256_permutevar8x32_epi32(v4,  rev8)); STORE(x + 48,  _mm256_permutevar8x32_epi32(v12, rev8));
        A32_FINISH_PAIR_256(v5, v13); STORE(x + 40,  _mm256_permutevar8x32_epi32(v5,  rev8)); STORE(x + 32,  _mm256_permutevar8x32_epi32(v13, rev8));
        A32_FINISH_PAIR_256(v6, v14); STORE(x + 24,  _mm256_permutevar8x32_epi32(v6,  rev8)); STORE(x + 16,  _mm256_permutevar8x32_epi32(v14, rev8));
        A32_FINISH_PAIR_256(v7, v15); STORE(x + 8,   _mm256_permutevar8x32_epi32(v7,  rev8)); STORE(x + 0,   _mm256_permutevar8x32_epi32(v15, rev8));
    }
}

TTSORT_NOINLINE static void A32_FN(sort_8to16)(A32_TY *x, long long n) {
    const __m256i rev8 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    __m256i v0 = LOAD(x + 0);
    __m256i tt_inf = _mm256_set1_epi32((int)(A32_INF));
    long long p1 = (n < 16) ? n : 16; __m256i d1 = _mm256_sub_epi32(_mm256_setr_epi32(8,9,10,11,12,13,14,15), _mm256_set1_epi32((int)p1));
    __m256i v1 = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(tt_inf), _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(LOAD(x + p1 - 8), d1)), _mm256_castsi256_ps(d1)));
    A32_MM(v0, v1); v1 = _mm256_shuffle_epi32(v1, 0xB1); A32_MM(v0, v1); SPLIT_EO(v0, v1);
    A32_MM(v0, v1); v1 = _mm256_shuffle_epi32(v1, 0x1B); A32_MM(v0, v1); SPLIT_U64(v0, v1);
    A32_MM(v0, v1); SPLIT_EO(v0, v1); A32_MM(v0, v1);
    v1 = _mm256_permutevar8x32_epi32(v1, rev8);
    A32_MM(v0, v1); SPLIT_EO(v0, v1); A32_MM(v0, v1); SPLIT_EO(v0, v1); A32_MM(v0, v1);
    A32_FINISH_PAIR_256(v0, v1);
    __m256i tt_r07 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    STORE(x + p1 - 8, _mm256_permutevar8x32_epi32(v1, _mm256_add_epi32(tt_r07, _mm256_set1_epi32((int)p1))));
    STORE(x + 0, v0);
}

TTSORT_NOINLINE static void A32_FN(sort_16to32)(A32_TY *x, long long n) {
    const __m256i rev8 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    __m256i v0 = LOAD(x + 0);
    __m256i v1 = LOAD(x + 8);
    __m256i tt_inf = _mm256_set1_epi32((int)(A32_INF));
    long long p2 = (n < 24) ? n : 24; __m256i d2 = _mm256_sub_epi32(_mm256_setr_epi32(16,17,18,19,20,21,22,23), _mm256_set1_epi32((int)p2));
    __m256i v2 = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(tt_inf), _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(LOAD(x + p2 - 8), d2)), _mm256_castsi256_ps(d2)));
    long long p3 = (n < 32) ? n : 32; __m256i d3 = _mm256_sub_epi32(_mm256_setr_epi32(24,25,26,27,28,29,30,31), _mm256_set1_epi32((int)p3));
    __m256i v3 = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(tt_inf), _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(LOAD(x + p3 - 8), d3)), _mm256_castsi256_ps(d3)));
    A32_MM(v0, v1); A32_MM(v2, v3); A32_MM(v0, v2); A32_MM(v1, v3); A32_MM(v1, v2);
    v3 = _mm256_shuffle_epi32(v3, 0xB1); A32_MM(v0, v3); v1 = _mm256_shuffle_epi32(v1, 0xB1);
    A32_MM(v2, v1); A32_MM(v0, v2); A32_MM(v1, v3); SPLIT_EO(v0, v2); A32_MM(v0, v2);
    SPLIT_EO(v1, v3); A32_MM(v1, v3); v3 = _mm256_shuffle_epi32(v3, 0x1B); A32_MM(v0, v3);
    v2 = _mm256_shuffle_epi32(v2, 0x1B); A32_MM(v1, v2); A32_MM(v0, v1); A32_MM(v2, v3);
    SPLIT_U64(v0, v1); A32_MM(v0, v1); SPLIT_U64(v2, v3); A32_MM(v2, v3); SPLIT_EO(v0, v1);
    A32_MM(v0, v1); SPLIT_EO(v2, v3); A32_MM(v2, v3);
    v3 = _mm256_permutevar8x32_epi32(v3, rev8); A32_MM(v0, v3);
    v1 = _mm256_permutevar8x32_epi32(v1, rev8); A32_MM(v2, v1);
    A32_MM(v0, v2); A32_MM(v1, v3);
    SPLIT_EO(v0, v2); A32_MM(v0, v2); SPLIT_EO(v1, v3); A32_MM(v1, v3);
    SPLIT_EO(v0, v2); A32_MM(v0, v2); SPLIT_EO(v1, v3); A32_MM(v1, v3);
    A32_FINISH_PAIR_256(v0, v2); A32_FINISH_PAIR_256(v1, v3);
    __m256i tt_r07 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    STORE(x + p3 - 8, _mm256_permutevar8x32_epi32(v3, _mm256_add_epi32(tt_r07, _mm256_set1_epi32((int)p3))));
    STORE(x + p2 - 8, _mm256_permutevar8x32_epi32(v1, _mm256_add_epi32(tt_r07, _mm256_set1_epi32((int)p2))));
    STORE(x + 8, v2); STORE(x + 0, v0);
}

TTSORT_NOINLINE static void A32_FN(sort_32to64)(A32_TY *x, long long n) {
    const __m256i rev8 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    __m256i v0 = LOAD(x + 0);
    __m256i v1 = LOAD(x + 8);
    __m256i v2 = LOAD(x + 16);
    __m256i v3 = LOAD(x + 24);
    __m256i tt_inf = _mm256_set1_epi32((int)(A32_INF));
    long long p4 = (n < 40) ? n : 40; __m256i d4 = _mm256_sub_epi32(_mm256_setr_epi32(32,33,34,35,36,37,38,39), _mm256_set1_epi32((int)p4));
    __m256i v4 = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(tt_inf), _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(LOAD(x + p4 - 8), d4)), _mm256_castsi256_ps(d4)));
    long long p5 = (n < 48) ? n : 48; __m256i d5 = _mm256_sub_epi32(_mm256_setr_epi32(40,41,42,43,44,45,46,47), _mm256_set1_epi32((int)p5));
    __m256i v5 = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(tt_inf), _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(LOAD(x + p5 - 8), d5)), _mm256_castsi256_ps(d5)));
    long long p6 = (n < 56) ? n : 56; __m256i d6 = _mm256_sub_epi32(_mm256_setr_epi32(48,49,50,51,52,53,54,55), _mm256_set1_epi32((int)p6));
    __m256i v6 = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(tt_inf), _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(LOAD(x + p6 - 8), d6)), _mm256_castsi256_ps(d6)));
    long long p7 = (n < 64) ? n : 64; __m256i d7 = _mm256_sub_epi32(_mm256_setr_epi32(56,57,58,59,60,61,62,63), _mm256_set1_epi32((int)p7));
    __m256i v7 = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(tt_inf), _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(LOAD(x + p7 - 8), d7)), _mm256_castsi256_ps(d7)));
    A32_MM(v0, v2); A32_MM(v1, v3); A32_MM(v4, v6); A32_MM(v5, v7); A32_MM(v0, v4);
    A32_MM(v1, v5); A32_MM(v2, v6); A32_MM(v3, v7); A32_MM(v0, v1); A32_MM(v2, v3);
    A32_MM(v4, v5); A32_MM(v6, v7); A32_MM(v2, v4); A32_MM(v3, v5); A32_MM(v1, v4);
    A32_MM(v3, v6); A32_MM(v1, v2); A32_MM(v3, v4); A32_MM(v5, v6);
    v7 = _mm256_shuffle_epi32(v7, 0xB1); A32_MM(v0, v7); v1 = _mm256_shuffle_epi32(v1, 0xB1);
    A32_MM(v6, v1); v5 = _mm256_shuffle_epi32(v5, 0xB1); A32_MM(v2, v5);
    v3 = _mm256_shuffle_epi32(v3, 0xB1); A32_MM(v4, v3); A32_MM(v0, v4); A32_MM(v1, v5);
    A32_MM(v2, v6); A32_MM(v3, v7); A32_MM(v0, v2); A32_MM(v1, v3); A32_MM(v4, v6);
    A32_MM(v5, v7); SPLIT_EO(v0, v2); A32_MM(v0, v2); SPLIT_EO(v4, v6); A32_MM(v4, v6);
    SPLIT_EO(v1, v3); A32_MM(v1, v3); SPLIT_EO(v5, v7); A32_MM(v5, v7);
    v7 = _mm256_shuffle_epi32(v7, 0x1B); A32_MM(v0, v7); v6 = _mm256_shuffle_epi32(v6, 0x1B);
    A32_MM(v1, v6); v2 = _mm256_shuffle_epi32(v2, 0x1B); A32_MM(v5, v2);
    v3 = _mm256_shuffle_epi32(v3, 0x1B); A32_MM(v4, v3); A32_MM(v0, v1); A32_MM(v2, v3);
    A32_MM(v4, v5); A32_MM(v6, v7); A32_MM(v0, v4); A32_MM(v1, v5); A32_MM(v2, v6);
    A32_MM(v3, v7); SPLIT_U64(v0, v4); A32_MM(v0, v4); SPLIT_U64(v1, v5); A32_MM(v1, v5);
    SPLIT_U64(v2, v6); A32_MM(v2, v6); SPLIT_U64(v3, v7); A32_MM(v3, v7); SPLIT_EO(v0, v4);
    A32_MM(v0, v4); SPLIT_EO(v1, v5); A32_MM(v1, v5); SPLIT_EO(v2, v6); A32_MM(v2, v6);
    SPLIT_EO(v3, v7); A32_MM(v3, v7);
    v7 = _mm256_permutevar8x32_epi32(v7, rev8); A32_MM(v0, v7);
    v6 = _mm256_permutevar8x32_epi32(v6, rev8); A32_MM(v1, v6);
    v5 = _mm256_permutevar8x32_epi32(v5, rev8); A32_MM(v2, v5);
    v4 = _mm256_permutevar8x32_epi32(v4, rev8); A32_MM(v3, v4);
    A32_MM(v0, v2); A32_MM(v1, v3); A32_MM(v4, v6); A32_MM(v5, v7);
    A32_MM(v0, v1); A32_MM(v2, v3); A32_MM(v4, v5); A32_MM(v6, v7);
    SPLIT_EO(v0, v1); A32_MM(v0, v1); SPLIT_EO(v2, v3); A32_MM(v2, v3);
    SPLIT_EO(v4, v5); A32_MM(v4, v5); SPLIT_EO(v6, v7); A32_MM(v6, v7);
    SPLIT_EO(v0, v1); A32_MM(v0, v1); SPLIT_EO(v2, v3); A32_MM(v2, v3);
    SPLIT_EO(v4, v5); A32_MM(v4, v5); SPLIT_EO(v6, v7); A32_MM(v6, v7);
    A32_FINISH_PAIR_256(v0, v1); A32_FINISH_PAIR_256(v2, v3);
    A32_FINISH_PAIR_256(v4, v5); A32_FINISH_PAIR_256(v6, v7);
    __m256i tt_r07 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    STORE(x + p7 - 8, _mm256_permutevar8x32_epi32(v7, _mm256_add_epi32(tt_r07, _mm256_set1_epi32((int)p7))));
    STORE(x + p6 - 8, _mm256_permutevar8x32_epi32(v6, _mm256_add_epi32(tt_r07, _mm256_set1_epi32((int)p6))));
    STORE(x + p5 - 8, _mm256_permutevar8x32_epi32(v5, _mm256_add_epi32(tt_r07, _mm256_set1_epi32((int)p5))));
    STORE(x + p4 - 8, _mm256_permutevar8x32_epi32(v4, _mm256_add_epi32(tt_r07, _mm256_set1_epi32((int)p4))));
    STORE(x + 24, v3); STORE(x + 16, v2); STORE(x + 8, v1); STORE(x + 0, v0);
}

#define LM_PFX        A32_PFX
#define LM_TY         A32_TY
#define LM_VEC        __m256i
#define LM_LOAD       LOAD
#define LM_STORE      STORE
#define LM_MM         A32_MM
#define LM_SCALAR_MM  A32_SCALAR_MM
#define LM_TAIL_LOAD  A32_FN(tail_load)
#define LM_TAIL_STORE A32_FN(tail_store)
#define LM_LANES      8
#define LM_MIN_Q      64
#include "ttsort_merge.inc"

static inline __m256i A32_FN(sort_8_reg)(__m256i v) {
    __m256i p = _mm256_shuffle_epi32(v, 0xB1);
    v = _mm256_blend_epi32(A32_MIN(v, p), A32_MAX(v, p), 0xAA);
    p = _mm256_shuffle_epi32(v, 0x1B);
    v = _mm256_blend_epi32(A32_MIN(v, p), A32_MAX(v, p), 0xCC);
    p = _mm256_shuffle_epi32(v, 0xB1);
    v = _mm256_blend_epi32(A32_MIN(v, p), A32_MAX(v, p), 0xAA);
    p = REV8_I32(v);
    v = _mm256_blend_epi32(A32_MIN(v, p), A32_MAX(v, p), 0xF0);
    p = _mm256_shuffle_epi32(v, 0x4E);
    v = _mm256_blend_epi32(A32_MIN(v, p), A32_MAX(v, p), 0xCC);
    p = _mm256_shuffle_epi32(v, 0xB1);
    return _mm256_blend_epi32(A32_MIN(v, p), A32_MAX(v, p), 0xAA);
}

static inline __m256i A32_FN(V_8_reg)(__m256i v) {
    __m256i p = _mm256_permute2x128_si256(v, v, 0x01);
    v = _mm256_blend_epi32(A32_MIN(v, p), A32_MAX(v, p), 0xF0);
    p = _mm256_shuffle_epi32(v, 0x4E);
    v = _mm256_blend_epi32(A32_MIN(v, p), A32_MAX(v, p), 0xCC);
    p = _mm256_shuffle_epi32(v, 0xB1);
    return _mm256_blend_epi32(A32_MIN(v, p), A32_MAX(v, p), 0xAA);
}

#define A32_R1(vk, vm) do { \
    __m256i r1_a = (vk), r1_vp = _mm256_shuffle_epi32((vm), 0xB1); \
    __m256i r1_lo = A32_MIN(r1_a, r1_vp), r1_hi = A32_MAX(r1_a, r1_vp); \
    (vk) = _mm256_blend_epi32(r1_lo, r1_hi, 0xAA); \
    (vm) = _mm256_shuffle_epi32(_mm256_blend_epi32(r1_hi, r1_lo, 0xAA), 0xB1); \
} while (0)

#define A32_R2(vk, vm) do { \
    __m256i _a = _mm256_unpacklo_epi64(vk, vm); \
    __m256i _b = _mm256_shuffle_epi32(_mm256_unpackhi_epi64(vm, vk), 0xB1); \
    A32_MM(_a, _b); \
    __m256 _fa = _mm256_castsi256_ps(_a), _fb = _mm256_castsi256_ps(_b); \
    __m256i _p0 = _mm256_castps_si256(_mm256_shuffle_ps(_fa, _fb, 0x88)); \
    __m256i _p1 = _mm256_castps_si256(_mm256_shuffle_ps(_fa, _fb, 0xDD)); \
    A32_MM(_p0, _p1); \
    __m256i _u = _mm256_unpacklo_epi32(_p0, _p1), _w = _mm256_unpackhi_epi32(_p0, _p1); \
    vk = _mm256_unpacklo_epi64(_u, _w); \
    vm = _mm256_unpackhi_epi64(_u, _w); \
} while (0)

#define A32_R3(vk, vm) do { \
    __m256i _a = _mm256_permute2x128_si256(vk, vm, 0x20); \
    __m256i _b = _mm256_shuffle_epi32(_mm256_permute2x128_si256(vm, vk, 0x31), 0x1B); \
    A32_MM(_a, _b); \
    __m256i _u = _mm256_unpacklo_epi64(_a, _b), _w = _mm256_unpackhi_epi64(_a, _b); \
    A32_MM(_u, _w); \
    __m256 _fu = _mm256_castsi256_ps(_u), _fw = _mm256_castsi256_ps(_w); \
    _a = _mm256_castps_si256(_mm256_shuffle_ps(_fu, _fw, 0x88)); \
    _b = _mm256_castps_si256(_mm256_shuffle_ps(_fu, _fw, 0xDD)); \
    A32_MM(_a, _b); \
    __m256i _t0 = _mm256_unpacklo_epi32(_a, _b), _t1 = _mm256_unpackhi_epi32(_a, _b); \
    _u = _mm256_unpacklo_epi64(_t0, _t1); _w = _mm256_unpackhi_epi64(_t0, _t1); \
    vk = _mm256_permute2x128_si256(_u, _w, 0x20); \
    vm = _mm256_permute2x128_si256(_u, _w, 0x31); \
} while (0)

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void A32_FN(vmerge8_transpose_out)(const A32_TY *tmp, A32_TY *out, long long M_tot, long long rb, int down) {
    __m256i r0 = LOAD(tmp + 0),  r1 = LOAD(tmp + 8),  r2 = LOAD(tmp + 16), r3 = LOAD(tmp + 24);
    __m256i r4 = LOAD(tmp + 32), r5 = LOAD(tmp + 40), r6 = LOAD(tmp + 48), r7 = LOAD(tmp + 56);
    A32_MM(r0, r4); A32_MM(r1, r5); A32_MM(r2, r6); A32_MM(r3, r7);
    A32_MM(r0, r2); A32_MM(r1, r3); A32_MM(r4, r6); A32_MM(r5, r7);
    A32_MM(r0, r1); A32_MM(r2, r3); A32_MM(r4, r5); A32_MM(r6, r7);
    TRANSPOSE_8X8_I32(r0, r1, r2, r3, r4, r5, r6, r7);
    if (!down) {
        STORE(out + 0 * M_tot + rb, r0); STORE(out + 1 * M_tot + rb, r1);
        STORE(out + 2 * M_tot + rb, r2); STORE(out + 3 * M_tot + rb, r3);
        STORE(out + 4 * M_tot + rb, r4); STORE(out + 5 * M_tot + rb, r5);
        STORE(out + 6 * M_tot + rb, r6); STORE(out + 7 * M_tot + rb, r7);
    } else {
        long long dr = M_tot - 8 - rb;
        STORE(out + 7 * M_tot + dr, REV8_I32(r0)); STORE(out + 6 * M_tot + dr, REV8_I32(r1));
        STORE(out + 5 * M_tot + dr, REV8_I32(r2)); STORE(out + 4 * M_tot + dr, REV8_I32(r3));
        STORE(out + 3 * M_tot + dr, REV8_I32(r4)); STORE(out + 2 * M_tot + dr, REV8_I32(r5));
        STORE(out + 1 * M_tot + dr, REV8_I32(r6)); STORE(out + 0 * M_tot + dr, REV8_I32(r7));
    }
}

static void A32_FN(vmerge_transpose)(A32_TY *tmp, A32_TY *out, long long M, long long M_tot, long long rb, int down) {
    if (M == 8) { A32_FN(vmerge8_transpose_out)(tmp, out, M_tot, rb, down); return; }
    if (M == 16) {
        __m256i r0 = LOAD(tmp + 0),  b = LOAD(tmp + 64);  A32_MM(r0, b); STORE(tmp + 64, b);
        __m256i r1 = LOAD(tmp + 8);  b = LOAD(tmp + 72);  A32_MM(r1, b); STORE(tmp + 72, b);
        __m256i r2 = LOAD(tmp + 16); b = LOAD(tmp + 80);  A32_MM(r2, b); STORE(tmp + 80, b);
        __m256i r3 = LOAD(tmp + 24); b = LOAD(tmp + 88);  A32_MM(r3, b); STORE(tmp + 88, b);
        __m256i r4 = LOAD(tmp + 32); b = LOAD(tmp + 96);  A32_MM(r4, b); STORE(tmp + 96, b);
        __m256i r5 = LOAD(tmp + 40); b = LOAD(tmp + 104); A32_MM(r5, b); STORE(tmp + 104, b);
        __m256i r6 = LOAD(tmp + 48); b = LOAD(tmp + 112); A32_MM(r6, b); STORE(tmp + 112, b);
        __m256i r7 = LOAD(tmp + 56); b = LOAD(tmp + 120); A32_MM(r7, b); STORE(tmp + 120, b);
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" ::: "memory");
#endif
        A32_MM(r0, r4); A32_MM(r1, r5); A32_MM(r2, r6); A32_MM(r3, r7);
        A32_MM(r0, r2); A32_MM(r1, r3); A32_MM(r4, r6); A32_MM(r5, r7);
        A32_MM(r0, r1); A32_MM(r2, r3); A32_MM(r4, r5); A32_MM(r6, r7);
        TRANSPOSE_8X8_I32(r0, r1, r2, r3, r4, r5, r6, r7);
        if (!down) {
            STORE(out + 0 * M_tot + rb, r0); STORE(out + 1 * M_tot + rb, r1);
            STORE(out + 2 * M_tot + rb, r2); STORE(out + 3 * M_tot + rb, r3);
            STORE(out + 4 * M_tot + rb, r4); STORE(out + 5 * M_tot + rb, r5);
            STORE(out + 6 * M_tot + rb, r6); STORE(out + 7 * M_tot + rb, r7);
        } else {
            long long dr = M_tot - 8 - rb;
            STORE(out + 7 * M_tot + dr, REV8_I32(r0)); STORE(out + 6 * M_tot + dr, REV8_I32(r1));
            STORE(out + 5 * M_tot + dr, REV8_I32(r2)); STORE(out + 4 * M_tot + dr, REV8_I32(r3));
            STORE(out + 3 * M_tot + dr, REV8_I32(r4)); STORE(out + 2 * M_tot + dr, REV8_I32(r5));
            STORE(out + 1 * M_tot + dr, REV8_I32(r6)); STORE(out + 0 * M_tot + dr, REV8_I32(r7));
        }
        A32_FN(vmerge8_transpose_out)(tmp + 64, out, M_tot, rb + 8, down);
        return;
    }
    if (M == 32) {
        for (int i = 0; i < 64; i += 8) {
            __m256i a0 = LOAD(tmp + i),       a1 = LOAD(tmp + 64 + i);
            __m256i a2 = LOAD(tmp + 128 + i), a3 = LOAD(tmp + 192 + i);
            A32_MM(a0, a2); A32_MM(a1, a3); A32_MM(a0, a1); A32_MM(a2, a3);
            STORE(tmp + i, a0);       STORE(tmp + 64 + i, a1);
            STORE(tmp + 128 + i, a2); STORE(tmp + 192 + i, a3);
        }
        for (int i = 0; i < 4; i++) A32_FN(vmerge8_transpose_out)(tmp + 64 * i, out, M_tot, rb + 8 * i, down);
        return;
    }
    long long P = M >> 3, p = P * 8;
    for (long long i = 0; i < p; i += 8) {
        __m256i x0 = LOAD(tmp + i),         x1 = LOAD(tmp + p + i);
        __m256i x2 = LOAD(tmp + 2 * p + i), x3 = LOAD(tmp + 3 * p + i);
        __m256i x4 = LOAD(tmp + 4 * p + i), x5 = LOAD(tmp + 5 * p + i);
        __m256i x6 = LOAD(tmp + 6 * p + i), x7 = LOAD(tmp + 7 * p + i);
        A32_MM(x0, x4); A32_MM(x1, x5); A32_MM(x2, x6); A32_MM(x3, x7);
        A32_MM(x0, x2); A32_MM(x1, x3); A32_MM(x4, x6); A32_MM(x5, x7);
        A32_MM(x0, x1); A32_MM(x2, x3); A32_MM(x4, x5); A32_MM(x6, x7);
        STORE(tmp + i, x0);         STORE(tmp + p + i, x1);
        STORE(tmp + 2 * p + i, x2); STORE(tmp + 3 * p + i, x3);
        STORE(tmp + 4 * p + i, x4); STORE(tmp + 5 * p + i, x5);
        STORE(tmp + 6 * p + i, x6); STORE(tmp + 7 * p + i, x7);
    }
    for (int i = 0; i < 8; i++) A32_FN(vmerge_transpose)(tmp + p * i, out, P, M_tot, rb + P * i, down);
}

#define DEF_A32_R_1ST2(NAME, R_MACRO) \
TTSORT_NOINLINE static void NAME(A32_TY *src, A32_TY *dst, long long M) { \
    long long H = M >> 1, h = H * 8; \
    for (long long i = 0; i < (H >> 1); i++) { \
        long long o1 = i * 8, o2 = (H - 1 - i) * 8; \
        __m256i a0 = LOAD(src + o1), b1 = LOAD(src + h + o2); R_MACRO(a0, b1); \
        __m256i b0 = LOAD(src + o2), a1 = LOAD(src + h + o1); R_MACRO(b0, a1); \
        A32_MM(a0, a1); A32_MM(b0, b1); \
        STORE(dst + o1, a0); STORE(dst + h + o1, a1); \
        STORE(dst + o2, b0); STORE(dst + h + o2, b1); \
    } \
}

#define DEF_A32_R_2ST4(NAME, R_MACRO) \
TTSORT_NOINLINE static void NAME(A32_TY *src, A32_TY *dst, long long M) { \
    long long Q = M >> 2, q = Q * 8; \
    for (long long i = 0; i < (Q >> 1); i++) { \
        long long o1 = i * 8, o2 = (Q - 1 - i) * 8; \
        __m256i a0 = LOAD(src + 0*q + o1), b3 = LOAD(src + 3*q + o2); R_MACRO(a0, b3); \
        __m256i a1 = LOAD(src + 1*q + o1), b2 = LOAD(src + 2*q + o2); R_MACRO(a1, b2); \
        __m256i b0 = LOAD(src + 0*q + o2), a3 = LOAD(src + 3*q + o1); R_MACRO(b0, a3); \
        __m256i b1 = LOAD(src + 1*q + o2), a2 = LOAD(src + 2*q + o1); R_MACRO(b1, a2); \
        A32_MM(a0, a2); A32_MM(a1, a3); A32_MM(a0, a1); A32_MM(a2, a3); \
        STORE(dst + 0*q + o1, a0); STORE(dst + 1*q + o1, a1); STORE(dst + 2*q + o1, a2); STORE(dst + 3*q + o1, a3); \
        A32_MM(b0, b2); A32_MM(b1, b3); A32_MM(b0, b1); A32_MM(b2, b3); \
        STORE(dst + 0*q + o2, b0); STORE(dst + 1*q + o2, b1); STORE(dst + 2*q + o2, b2); STORE(dst + 3*q + o2, b3); \
    } \
}

DEF_A32_R_1ST2(A32_FN(r1_1st2), A32_R1)
DEF_A32_R_1ST2(A32_FN(r2_1st2), A32_R2)
DEF_A32_R_1ST2(A32_FN(r3_1st2), A32_R3)
DEF_A32_R_2ST4(A32_FN(r1_2st4), A32_R1)
DEF_A32_R_2ST4(A32_FN(r2_2st4), A32_R2)
DEF_A32_R_2ST4(A32_FN(r3_2st4), A32_R3)
#undef DEF_A32_R_1ST2
#undef DEF_A32_R_2ST4

#define DEF_A32_R_ST3(NAME, R_MACRO) \
TTSORT_NOINLINE static void NAME(A32_TY *src, A32_TY *dst, long long R) { \
    long long r = R * 8; \
    for (long long i = 0; i < (R >> 1); i++) { \
        long long o1 = i * 8, o2 = (R - 1 - i) * 8; \
        __m256i a0 = LOAD(src + 0*r + o1), b2 = LOAD(src + 2*r + o2); R_MACRO(a0, b2); \
        __m256i a1 = LOAD(src + 1*r + o1), b1 = LOAD(src + 1*r + o2); R_MACRO(a1, b1); \
        __m256i b0 = LOAD(src + 0*r + o2), a2 = LOAD(src + 2*r + o1); R_MACRO(b0, a2); \
        A32_MM(a0, a2); A32_MM(a0, a1); A32_MM(a1, a2); \
        STORE(dst + 0*r + o1, a0); STORE(dst + 1*r + o1, a1); STORE(dst + 2*r + o1, a2); \
        A32_MM(b0, b2); A32_MM(b0, b1); A32_MM(b1, b2); \
        STORE(dst + 0*r + o2, b0); STORE(dst + 1*r + o2, b1); STORE(dst + 2*r + o2, b2); \
    } \
}

#define DEF_A32_R_ST6(NAME, R_MACRO) \
TTSORT_NOINLINE static void NAME(A32_TY *src, A32_TY *dst, long long R) { \
    size_t b = (size_t)R * 32u, b2 = b * 2u, b3 = b * 3u; \
    uint8_t *s1 = (uint8_t *)src, *s2 = (uint8_t *)src + (size_t)(R - 1) * 32u; \
    uint8_t *d1 = (uint8_t *)dst, *d2 = (uint8_t *)dst + (size_t)(R - 1) * 32u; \
    for (long long i = 0; i < (R >> 1); i++, s1 += 32, s2 -= 32, d1 += 32, d2 -= 32) { \
        uint8_t *s1h = s1 + b3, *s2h = s2 + b3; \
        __m256i a0 = LOAD(s1),       b5 = LOAD(s2h + b2); R_MACRO(a0, b5); \
        __m256i b2v = LOAD(s2 + b2), a3 = LOAD(s1h);      R_MACRO(b2v, a3); \
        A32_MM(a0, a3); A32_MM(b2v, b5); \
        __m256i a1 = LOAD(s1 + b),   b4 = LOAD(s2h + b);  R_MACRO(a1, b4); \
        __m256i b1 = LOAD(s2 + b),   a4 = LOAD(s1h + b);  R_MACRO(b1, a4); \
        A32_MM(a1, a4); A32_MM(b1, b4); \
        __m256i a2 = LOAD(s1 + b2),  b3v = LOAD(s2h);     R_MACRO(a2, b3v); \
        __m256i b0 = LOAD(s2),       a5 = LOAD(s1h + b2); R_MACRO(b0, a5); \
        A32_MM(a2, a5); A32_MM(b0, b3v); \
        uint8_t *d1h = d1 + b3; \
        A32_MM(a0, a2); A32_MM(a0, a1); A32_MM(a1, a2); \
        STORE(d1, a0); STORE(d1 + b, a1); STORE(d1 + b2, a2); \
        A32_MM(a3, a5); A32_MM(a3, a4); A32_MM(a4, a5); \
        STORE(d1h, a3); STORE(d1h + b, a4); STORE(d1h + b2, a5); \
        uint8_t *d2h = d2 + b3; \
        A32_MM(b0, b2v); A32_MM(b0, b1); A32_MM(b1, b2v); \
        STORE(d2, b0); STORE(d2 + b, b1); STORE(d2 + b2, b2v); \
        A32_MM(b3v, b5); A32_MM(b3v, b4); A32_MM(b4, b5); \
        STORE(d2h, b3v); STORE(d2h + b, b4); STORE(d2h + b2, b5); \
    } \
}

DEF_A32_R_ST3(A32_FN(r1_st3), A32_R1)
DEF_A32_R_ST3(A32_FN(r2_st3), A32_R2)
DEF_A32_R_ST3(A32_FN(r3_st3), A32_R3)
DEF_A32_R_ST6(A32_FN(r1_st6), A32_R1)
DEF_A32_R_ST6(A32_FN(r2_st6), A32_R2)
DEF_A32_R_ST6(A32_FN(r3_st6), A32_R3)
#undef DEF_A32_R_ST3
#undef DEF_A32_R_ST6

TTSORT_NOINLINE static void A32_FN(vpm_finish_buf)(A32_TY *x, A32_TY *tmp, long long M, int down) {
    A32_FN(vpm_vsort)(x, M);
    int ctz = ttsort_ctz64((uint64_t)M);
    int mod3 = ctz - 3 * ((ctz * 43) >> 7);
    if (M >= 16 && mod3 == 1) {
        long long H = M >> 1, h = H * 8;
        A32_FN(r1_1st2)(x, x, M); A32_FN(vmerge_up)(x, H); A32_FN(vmerge_up)(x + h, H);
        A32_FN(r2_1st2)(x, x, M); A32_FN(vmerge_up)(x, H); A32_FN(vmerge_up)(x + h, H);
        A32_FN(r3_1st2)(x, tmp, M);
        A32_FN(vmerge_transpose)(tmp, x, H, M, 0, down);
        A32_FN(vmerge_transpose)(tmp + h, x, H, M, H, down);
        return;
    }
    if (M >= 32 && mod3 == 2) {
        long long Q = M >> 2, q = Q * 8;
        A32_FN(r1_2st4)(x, x, M); for (int i = 0; i < 4; i++) A32_FN(vmerge_up)(x + i * q, Q);
        A32_FN(r2_2st4)(x, x, M); for (int i = 0; i < 4; i++) A32_FN(vmerge_up)(x + i * q, Q);
        A32_FN(r3_2st4)(x, tmp, M);
        for (int i = 0; i < 4; i++) A32_FN(vmerge_transpose)(tmp + i * q, x, Q, M, i * Q, down);
        return;
    }
    for (long long k = 0; k < (M >> 1); k++) {
        __m256i vk = LOAD(x + 8*k), vm = LOAD(x + 8*(M - 1 - k));
        A32_R1(vk, vm);
        STORE(x + 8*k, vk); STORE(x + 8*(M - 1 - k), vm);
    }
    A32_FN(vmerge_up)(x, M);
    for (long long k = 0; k < (M >> 1); k++) {
        __m256i vk = LOAD(x + 8*k), vm = LOAD(x + 8*(M - 1 - k));
        A32_R2(vk, vm);
        STORE(x + 8*k, vk); STORE(x + 8*(M - 1 - k), vm);
    }
    A32_FN(vmerge_up)(x, M);
    for (long long k = 0; k < (M >> 1); k++) {
        __m256i vk = LOAD(x + 8*k), vm = LOAD(x + 8*(M - 1 - k));
        A32_R3(vk, vm);
        STORE(tmp + 8*k, vk); STORE(tmp + 8*(M - 1 - k), vm);
    }
    A32_FN(vmerge_transpose)(tmp, x, M, M, 0, down);
}

TTSORT_NOINLINE static void A32_FN(vpm_finish_buf_3x)(A32_TY *x, A32_TY *tmp, long long M, int down) {
    A32_FN(vpm_vsort)(x, M);
    int ctz = ttsort_ctz64((uint64_t)M);
    int mod3 = ctz - 3 * ((ctz * 43) >> 7);
    if (M == 96) {
        A32_FN(r1_st6)(x, x, 16); for (int i = 0; i < 6; i++) A32_FN(vmerge_16)(x + i * 128);
        A32_FN(r2_st6)(x, x, 16); for (int i = 0; i < 6; i++) A32_FN(vmerge_16)(x + i * 128);
        A32_FN(r3_st6)(x, tmp, 16);
        for (int i = 0; i < 6; i++) A32_FN(vmerge_transpose)(tmp + i * 128, x, 16, 96, i * 16, down);
        return;
    }
    if (mod3 == 1 && ctz >= 4) {
        long long R = 1LL << (ctz - 1), r = R * 8;
        A32_FN(r1_st6)(x, x, R); for (int i = 0; i < 6; i++) A32_FN(vmerge_up)(x + i * r, R);
        A32_FN(r2_st6)(x, x, R); for (int i = 0; i < 6; i++) A32_FN(vmerge_up)(x + i * r, R);
        A32_FN(r3_st6)(x, tmp, R);
        for (int i = 0; i < 6; i++) A32_FN(vmerge_transpose)(tmp + i * r, x, R, M, i * R, down);
        return;
    }
    long long R = 1LL << ctz, r = R * 8;
    A32_FN(r1_st3)(x, x, R); for (int i = 0; i < 3; i++) A32_FN(vmerge_up)(x + i * r, R);
    A32_FN(r2_st3)(x, x, R); for (int i = 0; i < 3; i++) A32_FN(vmerge_up)(x + i * r, R);
    A32_FN(r3_st3)(x, tmp, R);
    for (int i = 0; i < 3; i++) A32_FN(vmerge_transpose)(tmp + i * r, x, R, M, i * R, down);
}
#endif

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void A32_FN(vpm_leaf_small)(A32_TY *x, long long n, int down) {
    TTSORT_ALIGN64 A32_TY tmp[1024];
    A32_FN(vpm_finish_buf)(x, tmp, n >> 3, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
TTSORT_NOINLINE static void A32_FN(vpm_leaf_small_3x)(A32_TY *x, long long n, int down) {
    TTSORT_ALIGN64 A32_TY tmp[768];
    A32_FN(vpm_finish_buf_3x)(x, tmp, n >> 3, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void A32_FN(vpm_leaf_l1)(A32_TY *x, long long n, int down) {
    TTSORT_ALIGN64 A32_TY tmp[8192];
    A32_FN(vpm_finish_buf)(x, tmp, n >> 3, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
TTSORT_NOINLINE static void A32_FN(vpm_leaf_l1_3x)(A32_TY *x, long long n, int down) {
    TTSORT_ALIGN64 A32_TY tmp[6144];
    A32_FN(vpm_finish_buf_3x)(x, tmp, n >> 3, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
static int A32_FN(vpm_sort_3pow2)(A32_TY *x, long long n, int down) {
    if (n < 384) return 0;
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n <= 768) { A32_FN(vpm_leaf_small_3x)(x, n, down); return 1; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 6144) { A32_FN(vpm_leaf_l1_3x)(x, n, down); return 1; }
#endif
    (void)x; (void)down;
    return 0;
}

TTSORT_NOINLINE static void A32_FN(V_16)(A32_TY *x, int down) {
    __m256i h0 = LOAD(x), h1 = LOAD(x + 8), a, b, u, v;
    if (!down) {
        A32_MM(h0, h1);
        a = _mm256_permute2x128_si256(h0, h1, 0x20); b = _mm256_permute2x128_si256(h0, h1, 0x31);
        A32_MM(a, b);
        u = _mm256_unpacklo_epi64(a, b); v = _mm256_unpackhi_epi64(a, b);
        A32_MM(u, v);
        a = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u), _mm256_castsi256_ps(v), 0x88));
        b = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u), _mm256_castsi256_ps(v), 0xDD));
        A32_MM(a, b);
    } else {
        A32_MM(h1, h0);
        a = _mm256_permute2x128_si256(h0, h1, 0x20); b = _mm256_permute2x128_si256(h0, h1, 0x31);
        A32_MM(b, a);
        u = _mm256_unpacklo_epi64(a, b); v = _mm256_unpackhi_epi64(a, b);
        A32_MM(v, u);
        a = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u), _mm256_castsi256_ps(v), 0x88));
        b = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u), _mm256_castsi256_ps(v), 0xDD));
        A32_MM(b, a);
    }
    __m256i t_lo = _mm256_unpacklo_epi32(a, b), t_hi = _mm256_unpackhi_epi32(a, b);
    a = _mm256_unpacklo_epi64(t_lo, t_hi); b = _mm256_unpackhi_epi64(t_lo, t_hi);
    STORE(x,     _mm256_permute2x128_si256(a, b, 0x20));
    STORE(x + 8, _mm256_permute2x128_si256(a, b, 0x31));
}

TTSORT_NOINLINE static void A32_FN(V_32)(A32_TY *x, int down) {
    __m256i v0 = LOAD(x), v1 = LOAD(x+8), v2 = LOAD(x+16), v3 = LOAD(x+24);
    __m256i a0, b0, a1, b1, u0, w0, u1, w1;
    if (!down) {
        A32_MM(v0, v2); A32_MM(v1, v3); A32_MM(v0, v1); A32_MM(v2, v3);
        a0 = _mm256_permute2x128_si256(v0, v1, 0x20); b0 = _mm256_permute2x128_si256(v0, v1, 0x31);
        a1 = _mm256_permute2x128_si256(v2, v3, 0x20); b1 = _mm256_permute2x128_si256(v2, v3, 0x31);
        A32_MM(a0, b0); A32_MM(a1, b1);
        u0 = _mm256_unpacklo_epi64(a0, b0); w0 = _mm256_unpackhi_epi64(a0, b0);
        u1 = _mm256_unpacklo_epi64(a1, b1); w1 = _mm256_unpackhi_epi64(a1, b1);
        A32_MM(u0, w0); A32_MM(u1, w1);
        a0 = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u0), _mm256_castsi256_ps(w0), 0x88));
        b0 = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u0), _mm256_castsi256_ps(w0), 0xDD));
        a1 = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u1), _mm256_castsi256_ps(w1), 0x88));
        b1 = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u1), _mm256_castsi256_ps(w1), 0xDD));
        A32_MM(a0, b0); A32_MM(a1, b1);
    } else {
        A32_MM(v2, v0); A32_MM(v3, v1); A32_MM(v1, v0); A32_MM(v3, v2);
        a0 = _mm256_permute2x128_si256(v0, v1, 0x20); b0 = _mm256_permute2x128_si256(v0, v1, 0x31);
        a1 = _mm256_permute2x128_si256(v2, v3, 0x20); b1 = _mm256_permute2x128_si256(v2, v3, 0x31);
        A32_MM(b0, a0); A32_MM(b1, a1);
        u0 = _mm256_unpacklo_epi64(a0, b0); w0 = _mm256_unpackhi_epi64(a0, b0);
        u1 = _mm256_unpacklo_epi64(a1, b1); w1 = _mm256_unpackhi_epi64(a1, b1);
        A32_MM(w0, u0); A32_MM(w1, u1);
        a0 = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u0), _mm256_castsi256_ps(w0), 0x88));
        b0 = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u0), _mm256_castsi256_ps(w0), 0xDD));
        a1 = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u1), _mm256_castsi256_ps(w1), 0x88));
        b1 = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u1), _mm256_castsi256_ps(w1), 0xDD));
        A32_MM(b0, a0); A32_MM(b1, a1);
    }
    u0 = _mm256_unpacklo_epi32(a0, b0); w0 = _mm256_unpackhi_epi32(a0, b0);
    u1 = _mm256_unpacklo_epi32(a1, b1); w1 = _mm256_unpackhi_epi32(a1, b1);
    a0 = _mm256_unpacklo_epi64(u0, w0); b0 = _mm256_unpackhi_epi64(u0, w0);
    a1 = _mm256_unpacklo_epi64(u1, w1); b1 = _mm256_unpackhi_epi64(u1, w1);
    STORE(x,    _mm256_permute2x128_si256(a0, b0, 0x20));
    STORE(x+8,  _mm256_permute2x128_si256(a0, b0, 0x31));
    STORE(x+16, _mm256_permute2x128_si256(a1, b1, 0x20));
    STORE(x+24, _mm256_permute2x128_si256(a1, b1, 0x31));
}

TTSORT_NOINLINE static void A32_FN(V_64)(A32_TY *x, int down) {
    __m256i v0 = LOAD(x),    v1 = LOAD(x+8),  v2 = LOAD(x+16), v3 = LOAD(x+24);
    __m256i v4 = LOAD(x+32), v5 = LOAD(x+40), v6 = LOAD(x+48), v7 = LOAD(x+56);
    if (!down) {
        A32_MM(v0,v4); A32_MM(v1,v5); A32_MM(v2,v6); A32_MM(v3,v7);
        A32_MM(v0,v2); A32_MM(v1,v3); A32_MM(v4,v6); A32_MM(v5,v7);
        A32_MM(v0,v1); A32_MM(v2,v3); A32_MM(v4,v5); A32_MM(v6,v7);
        TRANSPOSE_8X8_I32(v0,v1,v2,v3,v4,v5,v6,v7);
        A32_MM(v0,v4); A32_MM(v1,v5); A32_MM(v2,v6); A32_MM(v3,v7);
        A32_MM(v0,v2); A32_MM(v1,v3); A32_MM(v4,v6); A32_MM(v5,v7);
        A32_MM(v0,v1); A32_MM(v2,v3); A32_MM(v4,v5); A32_MM(v6,v7);
        TRANSPOSE_8X8_I32(v0,v1,v2,v3,v4,v5,v6,v7);
    } else {
        A32_MM(v4,v0); A32_MM(v5,v1); A32_MM(v6,v2); A32_MM(v7,v3);
        A32_MM(v2,v0); A32_MM(v3,v1); A32_MM(v6,v4); A32_MM(v7,v5);
        A32_MM(v1,v0); A32_MM(v3,v2); A32_MM(v5,v4); A32_MM(v7,v6);
        TRANSPOSE_8X8_I32(v0,v1,v2,v3,v4,v5,v6,v7);
        A32_MM(v4,v0); A32_MM(v5,v1); A32_MM(v6,v2); A32_MM(v7,v3);
        A32_MM(v2,v0); A32_MM(v3,v1); A32_MM(v6,v4); A32_MM(v7,v5);
        A32_MM(v1,v0); A32_MM(v3,v2); A32_MM(v5,v4); A32_MM(v7,v6);
        TRANSPOSE_8X8_I32(v0,v1,v2,v3,v4,v5,v6,v7);
    }
    STORE(x,v0);    STORE(x+8,v1);  STORE(x+16,v2); STORE(x+24,v3);
    STORE(x+32,v4); STORE(x+40,v5); STORE(x+48,v6); STORE(x+56,v7);
}

TTSORT_NOINLINE static void A32_FN(V_128)(A32_TY *x, int down) {
    __m256i a0, a1, a2, a3, a4, a5, a6, a7, b;
    if (!down) {
        a0 = LOAD(x+0);  b = LOAD(x+64);  A32_MM(a0, b); STORE(x+64, b);
        a1 = LOAD(x+8);  b = LOAD(x+72);  A32_MM(a1, b); STORE(x+72, b);
        a2 = LOAD(x+16); b = LOAD(x+80);  A32_MM(a2, b); STORE(x+80, b);
        a3 = LOAD(x+24); b = LOAD(x+88);  A32_MM(a3, b); STORE(x+88, b);
        a4 = LOAD(x+32); b = LOAD(x+96);  A32_MM(a4, b); STORE(x+96, b);
        a5 = LOAD(x+40); b = LOAD(x+104); A32_MM(a5, b); STORE(x+104, b);
        a6 = LOAD(x+48); b = LOAD(x+112); A32_MM(a6, b); STORE(x+112, b);
        a7 = LOAD(x+56); b = LOAD(x+120); A32_MM(a7, b); STORE(x+120, b);
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" ::: "memory");
#endif
        A32_MM(a0,a4); A32_MM(a1,a5); A32_MM(a2,a6); A32_MM(a3,a7);
        A32_MM(a0,a2); A32_MM(a1,a3); A32_MM(a4,a6); A32_MM(a5,a7);
        A32_MM(a0,a1); A32_MM(a2,a3); A32_MM(a4,a5); A32_MM(a6,a7);
        TRANSPOSE_8X8_I32(a0,a1,a2,a3,a4,a5,a6,a7);
        A32_MM(a0,a4); A32_MM(a1,a5); A32_MM(a2,a6); A32_MM(a3,a7);
        A32_MM(a0,a2); A32_MM(a1,a3); A32_MM(a4,a6); A32_MM(a5,a7);
        A32_MM(a0,a1); A32_MM(a2,a3); A32_MM(a4,a5); A32_MM(a6,a7);
        TRANSPOSE_8X8_I32(a0,a1,a2,a3,a4,a5,a6,a7);
        STORE(x+0,a0); STORE(x+8,a1); STORE(x+16,a2); STORE(x+24,a3);
        STORE(x+32,a4); STORE(x+40,a5); STORE(x+48,a6); STORE(x+56,a7);
        A32_FN(V_64)(x + 64, 0);
    } else {
        a0 = LOAD(x+0);  b = LOAD(x+64);  A32_MM(b, a0); STORE(x+64, b);
        a1 = LOAD(x+8);  b = LOAD(x+72);  A32_MM(b, a1); STORE(x+72, b);
        a2 = LOAD(x+16); b = LOAD(x+80);  A32_MM(b, a2); STORE(x+80, b);
        a3 = LOAD(x+24); b = LOAD(x+88);  A32_MM(b, a3); STORE(x+88, b);
        a4 = LOAD(x+32); b = LOAD(x+96);  A32_MM(b, a4); STORE(x+96, b);
        a5 = LOAD(x+40); b = LOAD(x+104); A32_MM(b, a5); STORE(x+104, b);
        a6 = LOAD(x+48); b = LOAD(x+112); A32_MM(b, a6); STORE(x+112, b);
        a7 = LOAD(x+56); b = LOAD(x+120); A32_MM(b, a7); STORE(x+120, b);
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" ::: "memory");
#endif
        A32_MM(a4,a0); A32_MM(a5,a1); A32_MM(a6,a2); A32_MM(a7,a3);
        A32_MM(a2,a0); A32_MM(a3,a1); A32_MM(a6,a4); A32_MM(a7,a5);
        A32_MM(a1,a0); A32_MM(a3,a2); A32_MM(a5,a4); A32_MM(a7,a6);
        TRANSPOSE_8X8_I32(a0,a1,a2,a3,a4,a5,a6,a7);
        A32_MM(a4,a0); A32_MM(a5,a1); A32_MM(a6,a2); A32_MM(a7,a3);
        A32_MM(a2,a0); A32_MM(a3,a1); A32_MM(a6,a4); A32_MM(a7,a5);
        A32_MM(a1,a0); A32_MM(a3,a2); A32_MM(a5,a4); A32_MM(a7,a6);
        TRANSPOSE_8X8_I32(a0,a1,a2,a3,a4,a5,a6,a7);
        STORE(x+0,a0); STORE(x+8,a1); STORE(x+16,a2); STORE(x+24,a3);
        STORE(x+32,a4); STORE(x+40,a5); STORE(x+48,a6); STORE(x+56,a7);
        A32_FN(V_64)(x + 64, 1);
    }
}

TTSORT_NOINLINE static void A32_FN(V_pow2)(A32_TY *x, long long n, int down) {
    if (n <= 1) return;
    if (n == 2) { if (!down) A32_SCALAR(x[0],x[1]); else A32_SCALAR(x[1],x[0]); return; }
    if (n == 4) {
        A32_TY a=x[0], b=x[1], c=x[2], d=x[3];
        if (!down) { A32_SCALAR(a,c); A32_SCALAR(b,d); A32_SCALAR(a,b); A32_SCALAR(c,d); }
        else       { A32_SCALAR(c,a); A32_SCALAR(d,b); A32_SCALAR(b,a); A32_SCALAR(d,c); }
        x[0]=a; x[1]=b; x[2]=c; x[3]=d; return;
    }
    if (n == 8)   { __m256i v = A32_FN(V_8_reg)(LOAD(x)); if (down) v = REV8_I32(v); STORE(x, v); return; }
    if (n == 16)  { A32_FN(V_16)(x, down); return; }
    if (n == 32)  { A32_FN(V_32)(x, down); return; }
    if (n == 64)  { A32_FN(V_64)(x, down); return; }
    if (n == 128) { A32_FN(V_128)(x, down); return; }
    if (n == 256) { A32_FN(2stage_4)(x, 64, down); for (int i=0;i<4;i++) A32_FN(V_64)(x+64*i, down); return; }
    long long p = n >> 3;
    if (!down) A32_FN(3stage_8_up)(x, p, p); else A32_FN(3stage_8_down)(x, p);
    for (int i = 0; i < 8; i++) A32_FN(V_pow2)(x + p*i, p, down);
}

TTSORT_NOINLINE static void A32_FN(sort_pow2)(A32_TY *x, long long n, int down) {
    if (n <= 8)   { __m256i v = A32_FN(sort_8_reg)(LOAD(x)); if (down) v = REV8_I32(v); STORE(x, v); return; }
    if (n == 16)  { A32_FN(sort_16_up)(x); if (down) A32_FN(reverse)(x, 16); return; }
    if (n == 32)  { A32_FN(sort_32_up)(x); if (down) A32_FN(reverse)(x, 32); return; }
    if (n == 64)  { A32_FN(sort_64_up)(x); if (down) A32_FN(reverse)(x, 64); return; }
    if (n == 128) { A32_FN(sort_128)(x, down); return; }
    if (n == 256) {
        A32_FN(sort_128)(x, !down);
        A32_FN(sort_128)(x + 128, down);
        A32_FN(V_pow2)(x, 256, down);
        return;
    }
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n <= 1024) { A32_FN(vpm_leaf_small)(x, n, down); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 8192) { A32_FN(vpm_leaf_l1)(x, n, down); return; }
#endif
    long long h = n >> 1;
    A32_FN(sort_pow2)(x, h, !down);
    A32_FN(sort_pow2)(x + h, h, down);
    A32_FN(V_pow2)(x, n, down);
}

static inline void A32_FN(pad_in)(A32_TY *buf, const A32_TY *x, long long n, long long cap) {
    __m256i inf = _mm256_set1_epi32((int)(A32_INF));
    long long k = n & ~7LL;
    for (long long i = 0; i < k; i += 8) STORE(buf + i, LOAD(x + i));
    STORE(buf + k, A32_FN(tail_load)(x + k, n - k));
    for (long long i = k + 8; i < cap; i += 8) STORE(buf + i, inf);
}

static inline void A32_FN(pad_out)(A32_TY *x, const A32_TY *buf, long long n) {
    for (long long i = 0; i + 8 < n; i += 8) STORE(x + i, LOAD(buf + i));
    STORE(x + n - 8, LOAD(buf + n - 8));
}

#define PUB_PFX           A32_PFX
#define PUB_B             avx2
#define PUB_BITS          32
#define PUB_VEC           __m256i
#define PUB_LANES         8
#define PUB_LOAD          LOAD
#define PUB_STORE         STORE
#define PUB_SET1          _mm256_set1_epi32
#define PUB_XOR           _mm256_xor_si256
#ifdef A32_NATIVE_UINT
#define PUB_NATIVE_UINT   1
#else
#define PUB_FLOAT_FLIP    tt32_float_flip_vec
#define PUB_SKIP_UINT     1
#ifdef TTSORT_SUPERCOP_INT32_ONLY
#define PUB_SKIP_FLOAT    1
#endif
#endif
#define PUB_DOWN_POW2_MIN 8
#define PUB_Q_INIT        64
#define PUB_3Q4_MIN_N     1024
#define PUB_SORT_POW2     A32_FN(sort_pow2)
#define PUB_SORT_3POW2    A32_FN(vpm_sort_3pow2)
#define PUB_V_POW2        A32_FN(V_pow2)
#define PUB_3STAGE_6_UP   A32_FN(3stage_6_up)
#define PUB_3STAGE_6_DOWN A32_FN(3stage_6_down)
#define PUB_V_SORT        A32_FN(V_sort)
#define PUB_REVERSE       A32_FN(reverse)
#include "ttsort_pub_sort.inc"

#if TTSORT_MAX_STACK_BYTES >= 1024
TTSORT_NOINLINE static void A32_FN(sort_pad)(A32_TY *x, long long n, long long cap) {
    TTSORT_ALIGN64 A32_TY buf[256];
    A32_FN(pad_in)(buf, x, n, cap);
    if (cap == 192) A32_FN(sort_3q2)(buf, 128);
    else            A32_FN(sort_pow2)(buf, cap, 0);
    A32_FN(pad_out)(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void A32_FN(sort_pad_3x_small)(A32_TY *x, long long n, long long cap) {
    TTSORT_ALIGN64 A32_TY buf[768];
    A32_FN(pad_in)(buf, x, n, cap);
    A32_FN(vpm_leaf_small_3x)(buf, cap, 0);
    A32_FN(pad_out)(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void A32_FN(sort_pad_3x_l1)(A32_TY *x, long long n, long long cap) {
    TTSORT_ALIGN64 A32_TY buf[1536];
    A32_FN(pad_in)(buf, x, n, cap);
    A32_FN(vpm_leaf_l1_3x)(buf, cap, 0);
    A32_FN(pad_out)(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif

#ifdef A32_NATIVE_UINT
void ttsort_avx2_uint32(uint32_t *x, long long n)
#else
void ttsort_avx2_int32(int32_t *x, long long n)
#endif
{
    if (n <= 1) return;
    if (!(n & (n - 1))) {
        switch (n) {
            case 2: case 4: A32_SORT_SMALL(x, n); return;
            case 8:   STORE(x, A32_FN(sort_8_reg)(LOAD(x))); return;
            case 16:  A32_FN(sort_16_up)(x); return;
            case 32:  A32_FN(sort_32_up)(x); return;
            case 64:  A32_FN(sort_64_up)(x); return;
            case 128: A32_FN(sort_128)(x, 0); return;
            default:  A32_FN(sort_pow2)(x, n, 0); return;
        }
    }
    if (n <= 7)   { A32_SORT_SMALL(x, n); return; }
    if (n < 16)   { A32_FN(sort_8to16)(x, n); return; }
    if (n < 32)   { A32_FN(sort_16to32)(x, n); return; }
    if (n < 64)   { A32_FN(sort_32to64)(x, n); return; }
#if TTSORT_MAX_STACK_BYTES >= 1024
    if (n < 128)  { A32_FN(sort_pad)(x, n, 128); return; }
    if (n >= 161 && n < 192)  { A32_FN(sort_pad)(x, n, 192); return; }
    if (n >= 193 && n < 256)  { A32_FN(sort_pad)(x, n, 256); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n >= 353 && n < 384)  { A32_FN(sort_pad_3x_small)(x, n, 384); return; }
    if (n >= 689 && n < 768)  { A32_FN(sort_pad_3x_small)(x, n, 768); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n >= 1345 && n < 1536){ A32_FN(sort_pad_3x_l1)(x, n, 1536); return; }
#endif
    A32_FN(sort_tail)(x, n);
}

#undef A32_CAT2
#undef A32_CAT
#undef A32_FN
#undef A32_MM
#undef A32_FINISH_PAIR_256
#undef A32_SCALAR
#undef A32_R1
#undef A32_R2
#undef A32_R3
#undef A32_PFX
#undef A32_TY
#undef A32_MIN
#undef A32_MAX
#undef A32_INF
#undef A32_SCALAR_MM
#undef A32_SORT_SMALL
#ifdef A32_NATIVE_UINT
#undef A32_NATIVE_UINT
#endif
