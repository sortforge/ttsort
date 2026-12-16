/* AVX-512 backend for int32x16 and int64x8. */
#include "ttsort_internal.h"
#include <immintrin.h>

#define LOAD512(p)     _mm512_loadu_si512((const void *)(p))
#define STORE512(p, v) _mm512_storeu_si512((void *)(p), (v))

#if defined(__GNUC__) || defined(__clang__)
#define TT512_HIDE(v) __asm__("" : "+r"(v))
#else
#define TT512_HIDE(v) ((void)(v))
#endif

#define MINMAX32_512(a, b) do { \
    __m512i tt_lo = _mm512_min_epi32((a), (b)); \
    (b) = _mm512_max_epi32((a), (b)); \
    (a) = tt_lo; \
} while (0)

#define MINMAX64_512(a, b) do { \
    __m512i tt_lo = _mm512_min_epi64((a), (b)); \
    (b) = _mm512_max_epi64((a), (b)); \
    (a) = tt_lo; \
} while (0)

#define MINMAX64U_512(a, b) do { \
    __m512i tt_lo = _mm512_min_epu64((a), (b)); \
    (b) = _mm512_max_epu64((a), (b)); \
    (a) = tt_lo; \
} while (0)

#define SCALAR_MINMAX32(a, b) ttsort_ct_minmax32(&(a), &(b))
#define SCALAR_MINMAX64(a, b) ttsort_ct_minmax64(&(a), &(b))

#define SPLIT512_EO(a, b) do { \
    __m512 tt_fa = _mm512_castsi512_ps(a), tt_fb = _mm512_castsi512_ps(b); \
    (a) = _mm512_castps_si512(_mm512_shuffle_ps(tt_fa, tt_fb, 0x88)); \
    (b) = _mm512_castps_si512(_mm512_shuffle_ps(tt_fa, tt_fb, 0xDD)); \
} while (0)
#define SPLIT512_U64(a, b) do { \
    __m512i tt_t = _mm512_unpacklo_epi64((a), (b)); \
    (b) = _mm512_unpackhi_epi64((a), (b)); (a) = tt_t; \
} while (0)
#define SPLIT512_Q128(a, b) do { \
    __m512i tt_t = _mm512_shuffle_i32x4((a), (b), 0x88); \
    (b) = _mm512_shuffle_i32x4((a), (b), 0xDD); (a) = tt_t; \
} while (0)
#define SPLIT512_H256(a, b) do { \
    __m512i tt_t = _mm512_shuffle_i32x4((a), (b), 0x44); \
    (b) = _mm512_shuffle_i32x4((a), (b), 0xEE); (a) = tt_t; \
} while (0)
#define SPLIT512_Q128_64(a, b) do { \
    __m512i tt_t = _mm512_shuffle_i64x2((a), (b), 0x88); \
    (b) = _mm512_shuffle_i64x2((a), (b), 0xDD); (a) = tt_t; \
} while (0)
#define SPLIT512_H256_64(a, b) do { \
    __m512i tt_t = _mm512_shuffle_i64x2((a), (b), 0x44); \
    (b) = _mm512_shuffle_i64x2((a), (b), 0xEE); (a) = tt_t; \
} while (0)

static inline __mmask16 tt512_mask16(long long rem) {
    long long c = (rem < 0) ? 0 : ((rem > 16) ? 16 : rem);
    return (__mmask16)((1u << c) - 1u);
}

static inline __mmask8 tt512_mask8(long long rem) {
    long long c = (rem < 0) ? 0 : ((rem > 8) ? 8 : rem);
    return (__mmask8)((1u << c) - 1u);
}

static inline __m512i tt512_32_tail_load(const int32_t *ptr, long long rem) {
    return _mm512_mask_loadu_epi32(_mm512_set1_epi32(INT32_MAX), tt512_mask16(rem), ptr);
}

static inline void tt512_32_tail_store(int32_t *ptr, long long rem, __m512i v) {
    _mm512_mask_storeu_epi32(ptr, tt512_mask16(rem), v);
}

static inline __m512i tt512_64_tail_load(const int64_t *ptr, long long rem) {
    return _mm512_mask_loadu_epi64(_mm512_set1_epi64(INT64_MAX), tt512_mask8(rem), ptr);
}

static inline void tt512_64_tail_store(int64_t *ptr, long long rem, __m512i v) {
    _mm512_mask_storeu_epi64(ptr, tt512_mask8(rem), v);
}

static inline __m256i tt256_V_8_reg(__m256i v) {
    __m256i p = _mm256_permute2x128_si256(v, v, 0x01);
    v = _mm256_mask_max_epi32(_mm256_min_epi32(v, p), 0xF0u, v, p);
    p = _mm256_shuffle_epi32(v, 0x4E);
    v = _mm256_mask_max_epi32(_mm256_min_epi32(v, p), 0xCCu, v, p);
    p = _mm256_shuffle_epi32(v, 0xB1);
    return _mm256_mask_max_epi32(_mm256_min_epi32(v, p), 0xAAu, v, p);
}

static inline __m256i tt256_sort_8_reg(__m256i v) {
    const __m256i rev8 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    __m256i p = _mm256_shuffle_epi32(v, 0xB1);
    v = _mm256_mask_max_epi32(_mm256_min_epi32(v, p), 0xAAu, v, p);
    p = _mm256_shuffle_epi32(v, 0x1B);
    v = _mm256_mask_max_epi32(_mm256_min_epi32(v, p), 0xCCu, v, p);
    p = _mm256_shuffle_epi32(v, 0xB1);
    v = _mm256_mask_max_epi32(_mm256_min_epi32(v, p), 0xAAu, v, p);
    p = _mm256_permutexvar_epi32(rev8, v);
    v = _mm256_mask_max_epi32(_mm256_min_epi32(v, p), 0xF0u, v, p);
    p = _mm256_shuffle_epi32(v, 0x4E);
    v = _mm256_mask_max_epi32(_mm256_min_epi32(v, p), 0xCCu, v, p);
    p = _mm256_shuffle_epi32(v, 0xB1);
    return _mm256_mask_max_epi32(_mm256_min_epi32(v, p), 0xAAu, v, p);
}

static inline __m512i tt512_rev16_i32(__m512i v) {
    const __m512i idx = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    return _mm512_permutexvar_epi32(idx, v);
}

static inline __m512i tt512_rev8_i64(__m512i v) {
    const __m512i idx = _mm512_setr_epi64(7,6,5,4,3,2,1,0);
    return _mm512_permutexvar_epi64(idx, v);
}

static inline __m512i tt512_V_16_reg(__m512i v) {
    __m512i p = _mm512_shuffle_i32x4(v, v, 0x4E);
    v = _mm512_mask_max_epi32(_mm512_min_epi32(v, p), 0xFF00u, v, p);
    p = _mm512_shuffle_i32x4(v, v, 0xB1);
    v = _mm512_mask_max_epi32(_mm512_min_epi32(v, p), 0xF0F0u, v, p);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0x4E);
    v = _mm512_mask_max_epi32(_mm512_min_epi32(v, p), 0xCCCCu, v, p);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xB1);
    return _mm512_mask_max_epi32(_mm512_min_epi32(v, p), 0xAAAAu, v, p);
}

static inline __m512i tt512_sort_16_reg(__m512i v) {
    const __m512i p3 = _mm512_setr_epi32(7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8);
    __m512i p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0x4E);
    v = _mm512_mask_max_epi32(_mm512_min_epi32(v, p), 0xCCCCu, v, p);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xB1);
    v = _mm512_mask_max_epi32(_mm512_min_epi32(v, p), 0xAAAAu, v, p);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xD8);
    v = _mm512_mask_max_epi32(_mm512_min_epi32(v, p), 0x4444u, v, p);
    p = _mm512_permutexvar_epi32(p3, v);
    v = _mm512_mask_max_epi32(_mm512_min_epi32(v, p), 0x0FF0u, v, p);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0x4E);
    v = _mm512_mask_max_epi32(_mm512_min_epi32(v, p), 0x33CCu, v, p);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xB1);
    v = _mm512_mask_max_epi32(_mm512_min_epi32(v, p), 0x55AAu, v, p);
    p = _mm512_shuffle_i32x4(v, v, 0x4E);
    v = _mm512_mask_max_epi32(_mm512_min_epi32(v, p), 0xFF00u, v, p);
    p = _mm512_shuffle_i32x4(v, v, 0xB1);
    v = _mm512_mask_max_epi32(_mm512_min_epi32(v, p), 0xF0F0u, v, p);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0x4E);
    v = _mm512_mask_max_epi32(_mm512_min_epi32(v, p), 0xCCCCu, v, p);
    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xB1);
    return _mm512_mask_max_epi32(_mm512_min_epi32(v, p), 0xAAAAu, v, p);
}

static inline __m512i tt512_V_8_i64_reg(__m512i v) {
    __m512i p = _mm512_shuffle_i64x2(v, v, 0x4E);
    v = _mm512_mask_max_epi64(_mm512_min_epi64(v, p), 0xF0u, v, p);
    p = _mm512_permutex_epi64(v, 0x4E);
    v = _mm512_mask_max_epi64(_mm512_min_epi64(v, p), 0xCCu, v, p);
    p = _mm512_permutex_epi64(v, 0xB1);
    return _mm512_mask_max_epi64(_mm512_min_epi64(v, p), 0xAAu, v, p);
}

static inline __m512i tt512_sort_8_i64_reg(__m512i v) {
    __m512i p = _mm512_permutex_epi64(v, 0xB1);
    v = _mm512_mask_max_epi64(_mm512_min_epi64(v, p), 0xAAu, v, p);
    p = _mm512_permutex_epi64(v, 0x1B);
    v = _mm512_mask_max_epi64(_mm512_min_epi64(v, p), 0xCCu, v, p);
    p = _mm512_permutex_epi64(v, 0xB1);
    v = _mm512_mask_max_epi64(_mm512_min_epi64(v, p), 0xAAu, v, p);
    p = tt512_rev8_i64(v);
    v = _mm512_mask_max_epi64(_mm512_min_epi64(v, p), 0xF0u, v, p);
    p = _mm512_permutex_epi64(v, 0x4E);
    v = _mm512_mask_max_epi64(_mm512_min_epi64(v, p), 0xCCu, v, p);
    p = _mm512_permutex_epi64(v, 0xB1);
    return _mm512_mask_max_epi64(_mm512_min_epi64(v, p), 0xAAu, v, p);
}

#if defined(__GNUC__) && !defined(__clang__)
typedef int32_t tt512_i32x16 __attribute__((vector_size(64), __may_alias__));
typedef int32_t tt512_i32x16_u __attribute__((vector_size(64), aligned(1), __may_alias__));
static inline tt512_i32x16 tt512_rev16_v16si(tt512_i32x16 v) {
    return (tt512_i32x16)tt512_rev16_i32((__m512i)v);
}
#define TT512_32_VPM_VEC         tt512_i32x16
#define TT512_32_VPM_LOAD(p)     (*(const tt512_i32x16_u *)(const void *)(p))
#define TT512_32_VPM_STORE(p, v) (*(tt512_i32x16_u *)(void *)(p) = (v))
#define TT512_32_VPM_REV         tt512_rev16_v16si
#define TT512_32_VPM_MM(a, b) do { \
    tt512_i32x16 tt_lo = (tt512_i32x16)_mm512_min_epi32((__m512i)(a), (__m512i)(b)); \
    (b) = (tt512_i32x16)_mm512_max_epi32((__m512i)(a), (__m512i)(b)); \
    (a) = tt_lo; \
} while (0)
#else
#define TT512_32_VPM_VEC         __m512i
#define TT512_32_VPM_LOAD        LOAD512
#define TT512_32_VPM_STORE       STORE512
#define TT512_32_VPM_REV         tt512_rev16_i32
#define TT512_32_VPM_MM          MINMAX32_512
#endif

#define VPM_PFX               tt512_32
#define VPM_TY                int32_t
#define VPM_VEC               TT512_32_VPM_VEC
#define VPM_LOAD              TT512_32_VPM_LOAD
#define VPM_STORE             TT512_32_VPM_STORE
#define VPM_MM                TT512_32_VPM_MM
#define VPM_REV               TT512_32_VPM_REV
#define VPM_LANES             16
#define VPM_REGS_32           1
#define VPM_ENABLE_BLOCKED_F4 1
#include "ttsort_vpm.inc"
#undef TT512_32_VPM_VEC
#undef TT512_32_VPM_LOAD
#undef TT512_32_VPM_STORE
#undef TT512_32_VPM_REV
#undef TT512_32_VPM_MM

#define VPM_PFX               tt512_64
#define VPM_TY                int64_t
#define VPM_VEC               __m512i
#define VPM_LOAD              LOAD512
#define VPM_STORE             STORE512
#define VPM_MM                MINMAX64_512
#define VPM_REV               tt512_rev8_i64
#define VPM_LANES             8
#define VPM_REGS_32           1
#define VPM_ENABLE_BLOCKED_F4 1
#if TTSORT_MAX_STACK_BYTES >= 8192
#define VPM_ENABLE_SMOOTH3    1
#endif
#include "ttsort_vpm.inc"

#define VPM_PFX               tt512_u64
#define VPM_TY                uint64_t
#define VPM_VEC               __m512i
#define VPM_LOAD              LOAD512
#define VPM_STORE             STORE512
#define VPM_MM                MINMAX64U_512
#define VPM_REV               tt512_rev8_i64
#define VPM_LANES             8
#define VPM_REGS_32           1
#define VPM_ENABLE_BLOCKED_F4 1
#define VPM_NO_REVERSE        1
#include "ttsort_vpm.inc"

#define LM_PFX        tt512_32
#define LM_TY         int32_t
#define LM_VEC        __m512i
#define LM_LOAD       LOAD512
#define LM_STORE      STORE512
#define LM_MM         MINMAX32_512
#define LM_SCALAR_MM  ttsort_ct_minmax32
#define LM_TAIL_LOAD  tt512_32_tail_load
#define LM_TAIL_STORE tt512_32_tail_store
#define LM_LANES         16
#define LM_MIN_Q         128
#define LM_EMIT_1STAGE_2 1
#define LM_SMALL_V_DECLS static void tt512_32_vtail_masked(int32_t *x, long long n);
#define LM_SMALL_V_HOOK  if (n <= 128) { tt512_32_vtail_masked(x, n); return; }
#include "ttsort_merge.inc"

/* int32x16 / uint32x16 horizontal lane rounds, in-register leaves, and VPM-Sort */

#define DEF_TT512_32_LANES(PFX, VMIN, VMAX, VMMAX) \
static inline void PFX##_lane_r1(__m512i *vk, __m512i *vm) { \
    __m512i a = *vk, vp = _mm512_shuffle_epi32(*vm, (_MM_PERM_ENUM)0xB1); \
    __m512i lo = VMIN(a, vp), hi = VMAX(a, vp); \
    *vk = _mm512_mask_mov_epi32(lo, 0xAAAAu, hi); \
    *vm = _mm512_shuffle_epi32(_mm512_mask_mov_epi32(hi, 0xAAAAu, lo), (_MM_PERM_ENUM)0xB1); \
} \
static inline void PFX##_lane_r2(__m512i *vk, __m512i *vm) { \
    __m512i a = *vk, vp = _mm512_shuffle_epi32(*vm, (_MM_PERM_ENUM)0x1B); \
    __m512i lo = VMIN(a, vp), hi = VMAX(a, vp); \
    __m512i nk = _mm512_mask_mov_epi32(lo, 0xCCCCu, hi); \
    __m512i nm = _mm512_shuffle_epi32(_mm512_mask_mov_epi32(hi, 0xCCCCu, lo), (_MM_PERM_ENUM)0x1B); \
    __m512i pk = _mm512_shuffle_epi32(nk, (_MM_PERM_ENUM)0xB1); \
    __m512i pm = _mm512_shuffle_epi32(nm, (_MM_PERM_ENUM)0xB1); \
    *vk = VMMAX(VMIN(nk, pk), 0xAAAAu, nk, pk); \
    *vm = VMMAX(VMIN(nm, pm), 0xAAAAu, nm, pm); \
} \
static inline void PFX##_lane_r4(__m512i *vk, __m512i *vm) { \
    const __m512i perm = _mm512_setr_epi32(7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8); \
    __m512i a = *vk, vp = _mm512_permutexvar_epi32(perm, *vm); \
    __m512i lo = VMIN(a, vp), hi = VMAX(a, vp); \
    __m512i nk = _mm512_mask_mov_epi32(lo, 0xF0F0u, hi); \
    __m512i nm = _mm512_permutexvar_epi32(perm, _mm512_mask_mov_epi32(hi, 0xF0F0u, lo)); \
    __m512i pk = _mm512_shuffle_epi32(nk, (_MM_PERM_ENUM)0x4E); \
    nk = VMMAX(VMIN(nk, pk), 0xCCCCu, nk, pk); \
    __m512i pm = _mm512_shuffle_epi32(nm, (_MM_PERM_ENUM)0x4E); \
    nm = VMMAX(VMIN(nm, pm), 0xCCCCu, nm, pm); \
    pk = _mm512_shuffle_epi32(nk, (_MM_PERM_ENUM)0xB1); \
    nk = VMMAX(VMIN(nk, pk), 0xAAAAu, nk, pk); \
    pm = _mm512_shuffle_epi32(nm, (_MM_PERM_ENUM)0xB1); \
    nm = VMMAX(VMIN(nm, pm), 0xAAAAu, nm, pm); \
    *vk = nk; *vm = nm; \
} \
static inline void PFX##_lane_r8(__m512i *vk, __m512i *vm) { \
    const __m512i perm = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0); \
    __m512i a = *vk, vp = _mm512_permutexvar_epi32(perm, *vm); \
    __m512i lo = VMIN(a, vp), hi = VMAX(a, vp); \
    __m512i nk = _mm512_mask_mov_epi32(lo, 0xFF00u, hi); \
    __m512i nm = _mm512_permutexvar_epi32(perm, _mm512_mask_mov_epi32(hi, 0xFF00u, lo)); \
    __m512i pk = _mm512_shuffle_i32x4(nk, nk, 0xB1); \
    nk = VMMAX(VMIN(nk, pk), 0xF0F0u, nk, pk); \
    __m512i pm = _mm512_shuffle_i32x4(nm, nm, 0xB1); \
    nm = VMMAX(VMIN(nm, pm), 0xF0F0u, nm, pm); \
    pk = _mm512_shuffle_epi32(nk, (_MM_PERM_ENUM)0x4E); \
    nk = VMMAX(VMIN(nk, pk), 0xCCCCu, nk, pk); \
    pm = _mm512_shuffle_epi32(nm, (_MM_PERM_ENUM)0x4E); \
    nm = VMMAX(VMIN(nm, pm), 0xCCCCu, nm, pm); \
    pk = _mm512_shuffle_epi32(nk, (_MM_PERM_ENUM)0xB1); \
    nk = VMMAX(VMIN(nk, pk), 0xAAAAu, nk, pk); \
    pm = _mm512_shuffle_epi32(nm, (_MM_PERM_ENUM)0xB1); \
    nm = VMMAX(VMIN(nm, pm), 0xAAAAu, nm, pm); \
    *vk = nk; *vm = nm; \
}

DEF_TT512_32_LANES(tt512_32,  _mm512_min_epi32, _mm512_max_epi32, _mm512_mask_max_epi32)
#undef DEF_TT512_32_LANES

TTSORT_NOINLINE static void tt512_32_sort_8to16(int32_t *x, long long n) {
    const __m256i rev8 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    __mmask8 m1 = tt512_mask8(n - 8);
    __m256i v0 = tt256_sort_8_reg(_mm256_loadu_si256((const __m256i *)x));
    __m256i v1 = tt256_sort_8_reg(_mm256_mask_loadu_epi32(_mm256_set1_epi32(INT32_MAX), m1, x + 8));
    v1 = _mm256_permutexvar_epi32(rev8, v1);
    __m256i lo = _mm256_min_epi32(v0, v1);
    __m256i hi = _mm256_max_epi32(v0, v1);
    _mm256_storeu_si256((__m256i *)x, tt256_V_8_reg(lo));
    _mm256_mask_storeu_epi32(x + 8, m1, tt256_V_8_reg(hi));
}

#define TT512_32_SORT32_CORE(v0,v1) do { \
    const __m512i tt_fp_7 = _mm512_setr_epi32(7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8); \
    const __m512i tt_fp_15 = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0); \
    MINMAX32_512(v0, v1); \
    v1 = _mm512_shuffle_epi32(v1, (_MM_PERM_ENUM)0xB1); MINMAX32_512(v0, v1); SPLIT512_EO(v0, v1); MINMAX32_512(v0, v1); \
    v1 = _mm512_shuffle_epi32(v1, (_MM_PERM_ENUM)0x1B); MINMAX32_512(v0, v1); SPLIT512_U64(v0, v1); MINMAX32_512(v0, v1); \
    SPLIT512_EO(v0, v1); MINMAX32_512(v0, v1); v1 = _mm512_permutexvar_epi32(tt_fp_7, v1); MINMAX32_512(v0, v1); \
    SPLIT512_EO(v0, v1); MINMAX32_512(v0, v1); SPLIT512_EO(v0, v1); MINMAX32_512(v0, v1); \
    SPLIT512_Q128(v0, v1); MINMAX32_512(v0, v1); v1 = _mm512_permutexvar_epi32(tt_fp_15, v1); MINMAX32_512(v0, v1); \
    SPLIT512_EO(v0, v1); MINMAX32_512(v0, v1); SPLIT512_EO(v0, v1); MINMAX32_512(v0, v1); \
    SPLIT512_H256(v0, v1); MINMAX32_512(v0, v1); SPLIT512_Q128(v0, v1); MINMAX32_512(v0, v1); \
    SPLIT512_EO(v0, v1); \
} while (0)

TTSORT_NOINLINE static void tt512_32_sort_32(int32_t *x, int down) {
    const __m512i tt_fidx_up = _mm512_setr_epi32(0,2,8,10,4,6,12,14,1,3,9,11,5,7,13,15);
    const __m512i tt_fidx_dn = _mm512_setr_epi32(15,13,7,5,11,9,3,1,14,12,6,4,10,8,2,0);
    __m512i v0 = LOAD512(x + 0); __m512i v1 = LOAD512(x + 16);
    TT512_32_SORT32_CORE(v0, v1);
    if (!down) {
        STORE512(x + 0, _mm512_permutexvar_epi32(tt_fidx_up, v0)); STORE512(x + 16, _mm512_permutexvar_epi32(tt_fidx_up, v1));
    } else {
        STORE512(x + 0, _mm512_permutexvar_epi32(tt_fidx_dn, v1)); STORE512(x + 16, _mm512_permutexvar_epi32(tt_fidx_dn, v0));
    }
}

#if !defined(TTSORT_ENABLE_AVX2)
TTSORT_NOINLINE static void tt512_32_sort_16to32(int32_t *x, long long n) {
    const __m512i fidx_up = _mm512_setr_epi32(0,2,8,10,4,6,12,14,1,3,9,11,5,7,13,15);
    __mmask16 m1 = tt512_mask16(n - 16);
    __m512i v0 = LOAD512(x);
    __m512i v1 = _mm512_mask_loadu_epi32(_mm512_set1_epi32(INT32_MAX), m1, x + 16);
    TT512_32_SORT32_CORE(v0, v1);
    STORE512(x, _mm512_permutexvar_epi32(fidx_up, v0));
    _mm512_mask_storeu_epi32(x + 16, m1, _mm512_permutexvar_epi32(fidx_up, v1));
}
#endif

#define TT512_32_SORT64_CORE(v0,v1,v2,v3) do { \
    const __m512i tt_fp_7 = _mm512_setr_epi32(7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8); \
    const __m512i tt_fp_15 = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0); \
    MINMAX32_512(v0, v1); MINMAX32_512(v2, v3); MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); \
    MINMAX32_512(v1, v2); \
    v3 = _mm512_shuffle_epi32(v3, (_MM_PERM_ENUM)0xB1); MINMAX32_512(v0, v3); v1 = _mm512_shuffle_epi32(v1, (_MM_PERM_ENUM)0xB1); MINMAX32_512(v2, v1); \
    MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); \
    MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); v3 = _mm512_shuffle_epi32(v3, (_MM_PERM_ENUM)0x1B); MINMAX32_512(v0, v3); \
    v2 = _mm512_shuffle_epi32(v2, (_MM_PERM_ENUM)0x1B); MINMAX32_512(v1, v2); MINMAX32_512(v0, v1); MINMAX32_512(v2, v3); \
    SPLIT512_U64(v0, v1); SPLIT512_U64(v2, v3); MINMAX32_512(v0, v1); MINMAX32_512(v2, v3); \
    SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); MINMAX32_512(v0, v1); MINMAX32_512(v2, v3); \
    v3 = _mm512_permutexvar_epi32(tt_fp_7, v3); MINMAX32_512(v0, v3); v1 = _mm512_permutexvar_epi32(tt_fp_7, v1); MINMAX32_512(v2, v1); \
    MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); \
    MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); \
    MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); SPLIT512_Q128(v0, v2); SPLIT512_Q128(v1, v3); \
    MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); v3 = _mm512_permutexvar_epi32(tt_fp_15, v3); MINMAX32_512(v0, v3); \
    v2 = _mm512_permutexvar_epi32(tt_fp_15, v2); MINMAX32_512(v1, v2); MINMAX32_512(v0, v1); MINMAX32_512(v2, v3); \
    SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); \
    SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); MINMAX32_512(v0, v1); MINMAX32_512(v2, v3); \
    SPLIT512_H256(v0, v1); SPLIT512_H256(v2, v3); MINMAX32_512(v0, v1); MINMAX32_512(v2, v3); \
    SPLIT512_Q128(v0, v2); SPLIT512_Q128(v1, v3); MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); \
    SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); \
} while (0)

TTSORT_NOINLINE static void tt512_32_sort_64(int32_t *x, int down) {
    __m512i v0 = LOAD512(x + 0); __m512i v1 = LOAD512(x + 16); __m512i v2 = LOAD512(x + 32); __m512i v3 = LOAD512(x + 48);
    TT512_32_SORT64_CORE(v0, v1, v2, v3);
    if (!down) {
        STORE512(x + 0, v0); STORE512(x + 16, v1);
        STORE512(x + 32, v2); STORE512(x + 48, v3);
    } else {
        STORE512(x + 0, tt512_rev16_i32(v3)); STORE512(x + 16, tt512_rev16_i32(v2));
        STORE512(x + 32, tt512_rev16_i32(v1)); STORE512(x + 48, tt512_rev16_i32(v0));
    }
}

#if !defined(TTSORT_ENABLE_AVX2)
TTSORT_NOINLINE static void tt512_32_sort_32to64(int32_t *x, long long n) {
    __m512i inf = _mm512_set1_epi32(INT32_MAX);
    __mmask16 m2 = tt512_mask16(n - 32), m3 = tt512_mask16(n - 48);
    __m512i v0 = LOAD512(x), v1 = LOAD512(x + 16);
    __m512i v2 = _mm512_mask_loadu_epi32(inf, m2, x + 32);
    __m512i v3 = _mm512_mask_loadu_epi32(inf, m3, x + 48);
    TT512_32_SORT64_CORE(v0, v1, v2, v3);
    STORE512(x, v0); STORE512(x + 16, v1);
    _mm512_mask_storeu_epi32(x + 32, m2, v2);
    _mm512_mask_storeu_epi32(x + 48, m3, v3);
}
#endif

#define TT512_32_VMERGE8_REG(v0,v1,v2,v3,v4,v5,v6,v7) do { \
    MINMAX32_512(v0,v4); MINMAX32_512(v1,v5); MINMAX32_512(v2,v6); MINMAX32_512(v3,v7); \
    MINMAX32_512(v0,v2); MINMAX32_512(v1,v3); MINMAX32_512(v4,v6); MINMAX32_512(v5,v7); \
    MINMAX32_512(v0,v1); MINMAX32_512(v2,v3); MINMAX32_512(v4,v5); MINMAX32_512(v6,v7); \
} while (0)

#define TT512_32_SORT128_CORE(v0,v1,v2,v3,v4,v5,v6,v7) do { \
    const __m512i tt_fp_7 = _mm512_setr_epi32(7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8); \
    const __m512i tt_fp_15 = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0); \
    MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); MINMAX32_512(v4, v6); MINMAX32_512(v5, v7); \
    MINMAX32_512(v0, v4); MINMAX32_512(v1, v5); MINMAX32_512(v2, v6); MINMAX32_512(v3, v7); \
    MINMAX32_512(v0, v1); MINMAX32_512(v2, v3); MINMAX32_512(v4, v5); MINMAX32_512(v6, v7); \
    MINMAX32_512(v2, v4); MINMAX32_512(v3, v5); MINMAX32_512(v1, v4); MINMAX32_512(v3, v6); \
    MINMAX32_512(v1, v2); MINMAX32_512(v3, v4); MINMAX32_512(v5, v6); \
    v7 = _mm512_shuffle_epi32(v7, (_MM_PERM_ENUM)0xB1); MINMAX32_512(v0, v7); v5 = _mm512_shuffle_epi32(v5, (_MM_PERM_ENUM)0xB1); MINMAX32_512(v2, v5); \
    v3 = _mm512_shuffle_epi32(v3, (_MM_PERM_ENUM)0xB1); MINMAX32_512(v4, v3); v1 = _mm512_shuffle_epi32(v1, (_MM_PERM_ENUM)0xB1); MINMAX32_512(v6, v1); \
    MINMAX32_512(v0, v4); MINMAX32_512(v1, v5); MINMAX32_512(v2, v6); MINMAX32_512(v3, v7); \
    MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); MINMAX32_512(v4, v6); MINMAX32_512(v5, v7); \
    SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); SPLIT512_EO(v4, v6); SPLIT512_EO(v5, v7); \
    MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); MINMAX32_512(v4, v6); MINMAX32_512(v5, v7); \
    v7 = _mm512_shuffle_epi32(v7, (_MM_PERM_ENUM)0x1B); MINMAX32_512(v0, v7); v6 = _mm512_shuffle_epi32(v6, (_MM_PERM_ENUM)0x1B); MINMAX32_512(v1, v6); \
    v3 = _mm512_shuffle_epi32(v3, (_MM_PERM_ENUM)0x1B); MINMAX32_512(v4, v3); v2 = _mm512_shuffle_epi32(v2, (_MM_PERM_ENUM)0x1B); MINMAX32_512(v5, v2); \
    MINMAX32_512(v0, v1); MINMAX32_512(v2, v3); MINMAX32_512(v4, v5); MINMAX32_512(v6, v7); \
    MINMAX32_512(v0, v4); MINMAX32_512(v1, v5); MINMAX32_512(v2, v6); MINMAX32_512(v3, v7); \
    SPLIT512_U64(v0, v1); SPLIT512_U64(v2, v3); SPLIT512_U64(v4, v5); SPLIT512_U64(v6, v7); \
    MINMAX32_512(v0, v1); MINMAX32_512(v2, v3); MINMAX32_512(v4, v5); MINMAX32_512(v6, v7); \
    SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); SPLIT512_EO(v4, v5); SPLIT512_EO(v6, v7); \
    MINMAX32_512(v0, v1); MINMAX32_512(v2, v3); MINMAX32_512(v4, v5); MINMAX32_512(v6, v7); \
    v7 = _mm512_permutexvar_epi32(tt_fp_7, v7); MINMAX32_512(v0, v7); v5 = _mm512_permutexvar_epi32(tt_fp_7, v5); MINMAX32_512(v2, v5); \
    v3 = _mm512_permutexvar_epi32(tt_fp_7, v3); MINMAX32_512(v4, v3); v1 = _mm512_permutexvar_epi32(tt_fp_7, v1); MINMAX32_512(v6, v1); \
    MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); MINMAX32_512(v4, v6); MINMAX32_512(v5, v7); \
    SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); SPLIT512_EO(v4, v6); SPLIT512_EO(v5, v7); \
    MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); MINMAX32_512(v4, v6); MINMAX32_512(v5, v7); \
    MINMAX32_512(v0, v4); MINMAX32_512(v1, v5); MINMAX32_512(v2, v6); MINMAX32_512(v3, v7); \
    SPLIT512_EO(v0, v4); SPLIT512_EO(v1, v5); SPLIT512_EO(v2, v6); SPLIT512_EO(v3, v7); \
    MINMAX32_512(v0, v4); MINMAX32_512(v1, v5); MINMAX32_512(v2, v6); MINMAX32_512(v3, v7); \
    SPLIT512_Q128(v0, v4); SPLIT512_Q128(v1, v5); SPLIT512_Q128(v2, v6); SPLIT512_Q128(v3, v7); \
    MINMAX32_512(v0, v4); MINMAX32_512(v1, v5); MINMAX32_512(v2, v6); MINMAX32_512(v3, v7); \
    v7 = _mm512_permutexvar_epi32(tt_fp_15, v7); MINMAX32_512(v0, v7); v6 = _mm512_permutexvar_epi32(tt_fp_15, v6); MINMAX32_512(v1, v6); \
    v5 = _mm512_permutexvar_epi32(tt_fp_15, v5); MINMAX32_512(v2, v5); v4 = _mm512_permutexvar_epi32(tt_fp_15, v4); MINMAX32_512(v3, v4); \
    MINMAX32_512(v0, v1); MINMAX32_512(v2, v3); MINMAX32_512(v4, v5); MINMAX32_512(v6, v7); \
    SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); SPLIT512_EO(v4, v5); SPLIT512_EO(v6, v7); \
    MINMAX32_512(v0, v1); MINMAX32_512(v2, v3); MINMAX32_512(v4, v5); MINMAX32_512(v6, v7); \
    MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); MINMAX32_512(v4, v6); MINMAX32_512(v5, v7); \
    SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); SPLIT512_EO(v4, v5); SPLIT512_EO(v6, v7); \
    MINMAX32_512(v0, v1); MINMAX32_512(v2, v3); MINMAX32_512(v4, v5); MINMAX32_512(v6, v7); \
    SPLIT512_H256(v0, v1); SPLIT512_H256(v2, v3); SPLIT512_H256(v4, v5); SPLIT512_H256(v6, v7); \
    MINMAX32_512(v0, v1); MINMAX32_512(v2, v3); MINMAX32_512(v4, v5); MINMAX32_512(v6, v7); \
    SPLIT512_Q128(v0, v2); SPLIT512_Q128(v1, v3); SPLIT512_Q128(v4, v6); SPLIT512_Q128(v5, v7); \
    MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); MINMAX32_512(v4, v6); MINMAX32_512(v5, v7); \
    SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); SPLIT512_EO(v4, v6); SPLIT512_EO(v5, v7); \
    SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); SPLIT512_EO(v4, v5); SPLIT512_EO(v6, v7); \
} while (0)

TTSORT_NOINLINE static void tt512_32_sort_128(int32_t *x, int down) {
    __m512i v0 = LOAD512(x + 0); __m512i v1 = LOAD512(x + 16); __m512i v2 = LOAD512(x + 32); __m512i v3 = LOAD512(x + 48);
    __m512i v4 = LOAD512(x + 64); __m512i v5 = LOAD512(x + 80); __m512i v6 = LOAD512(x + 96); __m512i v7 = LOAD512(x + 112);
    TT512_32_SORT128_CORE(v0, v1, v2, v3, v4, v5, v6, v7);
    if (!down) {
        STORE512(x + 0, v0); STORE512(x + 16, v1);
        STORE512(x + 32, v2); STORE512(x + 48, v3);
        STORE512(x + 64, v4); STORE512(x + 80, v5);
        STORE512(x + 96, v6); STORE512(x + 112, v7);
    } else {
        STORE512(x + 0, tt512_rev16_i32(v7)); STORE512(x + 16, tt512_rev16_i32(v6));
        STORE512(x + 32, tt512_rev16_i32(v5)); STORE512(x + 48, tt512_rev16_i32(v4));
        STORE512(x + 64, tt512_rev16_i32(v3)); STORE512(x + 80, tt512_rev16_i32(v2));
        STORE512(x + 96, tt512_rev16_i32(v1)); STORE512(x + 112, tt512_rev16_i32(v0));
    }
}

TTSORT_NOINLINE static void tt512_32_sort_64to128(int32_t *x, long long n) {
    __m512i inf = _mm512_set1_epi32(INT32_MAX);
    __mmask16 m4 = tt512_mask16(n - 64), m5 = tt512_mask16(n - 80);
    __mmask16 m6 = tt512_mask16(n - 96), m7 = tt512_mask16(n - 112);
    __m512i v0=LOAD512(x), v1=LOAD512(x+16), v2=LOAD512(x+32), v3=LOAD512(x+48);
    __m512i v4=_mm512_mask_loadu_epi32(inf, m4, x+64), v5=_mm512_mask_loadu_epi32(inf, m5, x+80);
    __m512i v6=_mm512_mask_loadu_epi32(inf, m6, x+96), v7=_mm512_mask_loadu_epi32(inf, m7, x+112);
    TT512_32_SORT128_CORE(v0, v1, v2, v3, v4, v5, v6, v7);
    STORE512(x, v0); STORE512(x+16, v1); STORE512(x+32, v2); STORE512(x+48, v3);
    _mm512_mask_storeu_epi32(x+64, m4, v4); _mm512_mask_storeu_epi32(x+80, m5, v5);
    _mm512_mask_storeu_epi32(x+96, m6, v6); _mm512_mask_storeu_epi32(x+112, m7, v7);
}

TTSORT_NOINLINE static void tt512_32_sort_256(int32_t *x, int down) {
    const __m512i tt_fp_7 = _mm512_setr_epi32(7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8);
    const __m512i tt_fp_15 = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    __m512i v0 = LOAD512(x + 0); __m512i v1 = LOAD512(x + 16); __m512i v2 = LOAD512(x + 32); __m512i v3 = LOAD512(x + 48);
    __m512i v4 = LOAD512(x + 64); __m512i v5 = LOAD512(x + 80); __m512i v6 = LOAD512(x + 96); __m512i v7 = LOAD512(x + 112);
    __m512i v8 = LOAD512(x + 128); __m512i v9 = LOAD512(x + 144); __m512i v10 = LOAD512(x + 160); __m512i v11 = LOAD512(x + 176);
    __m512i v12 = LOAD512(x + 192); __m512i v13 = LOAD512(x + 208); __m512i v14 = LOAD512(x + 224); __m512i v15 = LOAD512(x + 240);
    MINMAX32_512(v0, v13); MINMAX32_512(v1, v12); MINMAX32_512(v2, v15); MINMAX32_512(v3, v14);
    MINMAX32_512(v4, v8); MINMAX32_512(v5, v6); MINMAX32_512(v7, v11); MINMAX32_512(v9, v10);
    MINMAX32_512(v0, v5); MINMAX32_512(v1, v7); MINMAX32_512(v2, v9); MINMAX32_512(v3, v4);
    MINMAX32_512(v6, v13); MINMAX32_512(v8, v14); MINMAX32_512(v10, v15); MINMAX32_512(v11, v12);
    MINMAX32_512(v0, v1); MINMAX32_512(v2, v3); MINMAX32_512(v4, v5); MINMAX32_512(v6, v8);
    MINMAX32_512(v7, v9); MINMAX32_512(v10, v11); MINMAX32_512(v12, v13); MINMAX32_512(v14, v15);
    MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); MINMAX32_512(v4, v10); MINMAX32_512(v5, v11);
    MINMAX32_512(v6, v7); MINMAX32_512(v8, v9); MINMAX32_512(v12, v14); MINMAX32_512(v13, v15);
    MINMAX32_512(v1, v2); MINMAX32_512(v3, v12); MINMAX32_512(v4, v6); MINMAX32_512(v5, v7);
    MINMAX32_512(v8, v10); MINMAX32_512(v9, v11); MINMAX32_512(v13, v14); MINMAX32_512(v1, v4);
    MINMAX32_512(v2, v6); MINMAX32_512(v5, v8); MINMAX32_512(v7, v10); MINMAX32_512(v9, v13);
    MINMAX32_512(v11, v14); MINMAX32_512(v2, v4); MINMAX32_512(v3, v6); MINMAX32_512(v9, v12);
    MINMAX32_512(v11, v13); MINMAX32_512(v3, v5); MINMAX32_512(v6, v8); MINMAX32_512(v7, v9);
    MINMAX32_512(v10, v12); MINMAX32_512(v3, v4); MINMAX32_512(v5, v6); MINMAX32_512(v7, v8);
    MINMAX32_512(v9, v10); MINMAX32_512(v11, v12); MINMAX32_512(v6, v7); MINMAX32_512(v8, v9);
    v15 = _mm512_shuffle_epi32(v15, (_MM_PERM_ENUM)0xB1); MINMAX32_512(v0, v15); v13 = _mm512_shuffle_epi32(v13, (_MM_PERM_ENUM)0xB1); MINMAX32_512(v2, v13);
    v11 = _mm512_shuffle_epi32(v11, (_MM_PERM_ENUM)0xB1); MINMAX32_512(v4, v11); v9 = _mm512_shuffle_epi32(v9, (_MM_PERM_ENUM)0xB1); MINMAX32_512(v6, v9);
    v7 = _mm512_shuffle_epi32(v7, (_MM_PERM_ENUM)0xB1); MINMAX32_512(v8, v7); v5 = _mm512_shuffle_epi32(v5, (_MM_PERM_ENUM)0xB1); MINMAX32_512(v10, v5);
    v3 = _mm512_shuffle_epi32(v3, (_MM_PERM_ENUM)0xB1); MINMAX32_512(v12, v3); v1 = _mm512_shuffle_epi32(v1, (_MM_PERM_ENUM)0xB1); MINMAX32_512(v14, v1);
    MINMAX32_512(v0, v8); MINMAX32_512(v1, v9); MINMAX32_512(v2, v10); MINMAX32_512(v3, v11);
    MINMAX32_512(v4, v12); MINMAX32_512(v5, v13); MINMAX32_512(v6, v14); MINMAX32_512(v7, v15);
    MINMAX32_512(v0, v4); MINMAX32_512(v1, v5); MINMAX32_512(v2, v6); MINMAX32_512(v3, v7);
    MINMAX32_512(v8, v12); MINMAX32_512(v9, v13); MINMAX32_512(v10, v14); MINMAX32_512(v11, v15);
    MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); MINMAX32_512(v4, v6); MINMAX32_512(v5, v7);
    MINMAX32_512(v8, v10); MINMAX32_512(v9, v11); MINMAX32_512(v12, v14); MINMAX32_512(v13, v15);
    SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); SPLIT512_EO(v4, v6); SPLIT512_EO(v5, v7);
    SPLIT512_EO(v8, v10); SPLIT512_EO(v9, v11); SPLIT512_EO(v12, v14); SPLIT512_EO(v13, v15);
    MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); MINMAX32_512(v4, v6); MINMAX32_512(v5, v7);
    MINMAX32_512(v8, v10); MINMAX32_512(v9, v11); MINMAX32_512(v12, v14); MINMAX32_512(v13, v15);
    v15 = _mm512_shuffle_epi32(v15, (_MM_PERM_ENUM)0x1B); MINMAX32_512(v0, v15); v14 = _mm512_shuffle_epi32(v14, (_MM_PERM_ENUM)0x1B); MINMAX32_512(v1, v14);
    v11 = _mm512_shuffle_epi32(v11, (_MM_PERM_ENUM)0x1B); MINMAX32_512(v4, v11); v10 = _mm512_shuffle_epi32(v10, (_MM_PERM_ENUM)0x1B); MINMAX32_512(v5, v10);
    v7 = _mm512_shuffle_epi32(v7, (_MM_PERM_ENUM)0x1B); MINMAX32_512(v8, v7); v6 = _mm512_shuffle_epi32(v6, (_MM_PERM_ENUM)0x1B); MINMAX32_512(v9, v6);
    v3 = _mm512_shuffle_epi32(v3, (_MM_PERM_ENUM)0x1B); MINMAX32_512(v12, v3); v2 = _mm512_shuffle_epi32(v2, (_MM_PERM_ENUM)0x1B); MINMAX32_512(v13, v2);
    MINMAX32_512(v0, v1); MINMAX32_512(v2, v3); MINMAX32_512(v4, v5); MINMAX32_512(v6, v7);
    MINMAX32_512(v8, v9); MINMAX32_512(v10, v11); MINMAX32_512(v12, v13); MINMAX32_512(v14, v15);
    MINMAX32_512(v0, v8); MINMAX32_512(v1, v9); MINMAX32_512(v2, v10); MINMAX32_512(v3, v11);
    MINMAX32_512(v4, v12); MINMAX32_512(v5, v13); MINMAX32_512(v6, v14); MINMAX32_512(v7, v15);
    MINMAX32_512(v0, v4); MINMAX32_512(v1, v5); MINMAX32_512(v2, v6); MINMAX32_512(v3, v7);
    MINMAX32_512(v8, v12); MINMAX32_512(v9, v13); MINMAX32_512(v10, v14); MINMAX32_512(v11, v15);
    SPLIT512_U64(v0, v4); SPLIT512_U64(v1, v5); SPLIT512_U64(v2, v6); SPLIT512_U64(v3, v7);
    SPLIT512_U64(v8, v12); SPLIT512_U64(v9, v13); SPLIT512_U64(v10, v14); SPLIT512_U64(v11, v15);
    MINMAX32_512(v0, v4); MINMAX32_512(v1, v5); MINMAX32_512(v2, v6); MINMAX32_512(v3, v7);
    MINMAX32_512(v8, v12); MINMAX32_512(v9, v13); MINMAX32_512(v10, v14); MINMAX32_512(v11, v15);
    SPLIT512_EO(v0, v4); SPLIT512_EO(v1, v5); SPLIT512_EO(v2, v6); SPLIT512_EO(v3, v7);
    SPLIT512_EO(v8, v12); SPLIT512_EO(v9, v13); SPLIT512_EO(v10, v14); SPLIT512_EO(v11, v15);
    MINMAX32_512(v0, v4); MINMAX32_512(v1, v5); MINMAX32_512(v2, v6); MINMAX32_512(v3, v7);
    MINMAX32_512(v8, v12); MINMAX32_512(v9, v13); MINMAX32_512(v10, v14); MINMAX32_512(v11, v15);
    v15 = _mm512_permutexvar_epi32(tt_fp_7, v15); MINMAX32_512(v0, v15); v14 = _mm512_permutexvar_epi32(tt_fp_7, v14); MINMAX32_512(v1, v14);
    v13 = _mm512_permutexvar_epi32(tt_fp_7, v13); MINMAX32_512(v2, v13); v12 = _mm512_permutexvar_epi32(tt_fp_7, v12); MINMAX32_512(v3, v12);
    v7 = _mm512_permutexvar_epi32(tt_fp_7, v7); MINMAX32_512(v8, v7); v6 = _mm512_permutexvar_epi32(tt_fp_7, v6); MINMAX32_512(v9, v6);
    v5 = _mm512_permutexvar_epi32(tt_fp_7, v5); MINMAX32_512(v10, v5); v4 = _mm512_permutexvar_epi32(tt_fp_7, v4); MINMAX32_512(v11, v4);
    MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); MINMAX32_512(v4, v6); MINMAX32_512(v5, v7);
    MINMAX32_512(v8, v10); MINMAX32_512(v9, v11); MINMAX32_512(v12, v14); MINMAX32_512(v13, v15);
    MINMAX32_512(v0, v1); MINMAX32_512(v2, v3); MINMAX32_512(v4, v5); MINMAX32_512(v6, v7);
    MINMAX32_512(v8, v9); MINMAX32_512(v10, v11); MINMAX32_512(v12, v13); MINMAX32_512(v14, v15);
    MINMAX32_512(v0, v8); MINMAX32_512(v1, v9); MINMAX32_512(v2, v10); MINMAX32_512(v3, v11);
    MINMAX32_512(v4, v12); MINMAX32_512(v5, v13); MINMAX32_512(v6, v14); MINMAX32_512(v7, v15);
    SPLIT512_EO(v0, v8); SPLIT512_EO(v1, v9); SPLIT512_EO(v2, v10); SPLIT512_EO(v3, v11);
    SPLIT512_EO(v4, v12); SPLIT512_EO(v5, v13); SPLIT512_EO(v6, v14); SPLIT512_EO(v7, v15);
    MINMAX32_512(v0, v8); MINMAX32_512(v1, v9); MINMAX32_512(v2, v10); MINMAX32_512(v3, v11);
    MINMAX32_512(v4, v12); MINMAX32_512(v5, v13); MINMAX32_512(v6, v14); MINMAX32_512(v7, v15);
    SPLIT512_EO(v0, v8); SPLIT512_EO(v1, v9); SPLIT512_EO(v2, v10); SPLIT512_EO(v3, v11);
    SPLIT512_EO(v4, v12); SPLIT512_EO(v5, v13); SPLIT512_EO(v6, v14); SPLIT512_EO(v7, v15);
    MINMAX32_512(v0, v8); MINMAX32_512(v1, v9); MINMAX32_512(v2, v10); MINMAX32_512(v3, v11);
    MINMAX32_512(v4, v12); MINMAX32_512(v5, v13); MINMAX32_512(v6, v14); MINMAX32_512(v7, v15);
    SPLIT512_Q128(v0, v8); SPLIT512_Q128(v1, v9); SPLIT512_Q128(v2, v10); SPLIT512_Q128(v3, v11);
    SPLIT512_Q128(v4, v12); SPLIT512_Q128(v5, v13); SPLIT512_Q128(v6, v14); SPLIT512_Q128(v7, v15);
    MINMAX32_512(v0, v8); MINMAX32_512(v1, v9); MINMAX32_512(v2, v10); MINMAX32_512(v3, v11);
    MINMAX32_512(v4, v12); MINMAX32_512(v5, v13); MINMAX32_512(v6, v14); MINMAX32_512(v7, v15);
    v15 = _mm512_permutexvar_epi32(tt_fp_15, v15); MINMAX32_512(v0, v15); v14 = _mm512_permutexvar_epi32(tt_fp_15, v14); MINMAX32_512(v1, v14);
    v13 = _mm512_permutexvar_epi32(tt_fp_15, v13); MINMAX32_512(v2, v13); v12 = _mm512_permutexvar_epi32(tt_fp_15, v12); MINMAX32_512(v3, v12);
    v11 = _mm512_permutexvar_epi32(tt_fp_15, v11); MINMAX32_512(v4, v11); v10 = _mm512_permutexvar_epi32(tt_fp_15, v10); MINMAX32_512(v5, v10);
    v9 = _mm512_permutexvar_epi32(tt_fp_15, v9); MINMAX32_512(v6, v9); v8 = _mm512_permutexvar_epi32(tt_fp_15, v8); MINMAX32_512(v7, v8);
    MINMAX32_512(v0, v4); MINMAX32_512(v1, v5); MINMAX32_512(v2, v6); MINMAX32_512(v3, v7);
    MINMAX32_512(v8, v12); MINMAX32_512(v9, v13); MINMAX32_512(v10, v14); MINMAX32_512(v11, v15);
    MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); MINMAX32_512(v4, v6); MINMAX32_512(v5, v7);
    MINMAX32_512(v8, v10); MINMAX32_512(v9, v11); MINMAX32_512(v12, v14); MINMAX32_512(v13, v15);
    MINMAX32_512(v0, v1); MINMAX32_512(v2, v3); MINMAX32_512(v4, v5); MINMAX32_512(v6, v7);
    MINMAX32_512(v8, v9); MINMAX32_512(v10, v11); MINMAX32_512(v12, v13); MINMAX32_512(v14, v15);
    SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); SPLIT512_EO(v4, v6); SPLIT512_EO(v5, v7);
    SPLIT512_EO(v8, v10); SPLIT512_EO(v9, v11); SPLIT512_EO(v12, v14); SPLIT512_EO(v13, v15);
    MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); MINMAX32_512(v4, v6); MINMAX32_512(v5, v7);
    MINMAX32_512(v8, v10); MINMAX32_512(v9, v11); MINMAX32_512(v12, v14); MINMAX32_512(v13, v15);
    SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); SPLIT512_EO(v4, v5); SPLIT512_EO(v6, v7);
    SPLIT512_EO(v8, v9); SPLIT512_EO(v10, v11); SPLIT512_EO(v12, v13); SPLIT512_EO(v14, v15);
    MINMAX32_512(v0, v1); MINMAX32_512(v2, v3); MINMAX32_512(v4, v5); MINMAX32_512(v6, v7);
    MINMAX32_512(v8, v9); MINMAX32_512(v10, v11); MINMAX32_512(v12, v13); MINMAX32_512(v14, v15);
    SPLIT512_H256(v0, v1); SPLIT512_H256(v2, v3); SPLIT512_H256(v4, v5); SPLIT512_H256(v6, v7);
    SPLIT512_H256(v8, v9); SPLIT512_H256(v10, v11); SPLIT512_H256(v12, v13); SPLIT512_H256(v14, v15);
    MINMAX32_512(v0, v1); MINMAX32_512(v2, v3); MINMAX32_512(v4, v5); MINMAX32_512(v6, v7);
    MINMAX32_512(v8, v9); MINMAX32_512(v10, v11); MINMAX32_512(v12, v13); MINMAX32_512(v14, v15);
    SPLIT512_Q128(v0, v2); SPLIT512_Q128(v1, v3); SPLIT512_Q128(v4, v6); SPLIT512_Q128(v5, v7);
    SPLIT512_Q128(v8, v10); SPLIT512_Q128(v9, v11); SPLIT512_Q128(v12, v14); SPLIT512_Q128(v13, v15);
    MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); MINMAX32_512(v4, v6); MINMAX32_512(v5, v7);
    MINMAX32_512(v8, v10); MINMAX32_512(v9, v11); MINMAX32_512(v12, v14); MINMAX32_512(v13, v15);
    SPLIT512_EO(v0, v2); SPLIT512_EO(v1, v3); SPLIT512_EO(v4, v6); SPLIT512_EO(v5, v7);
    SPLIT512_EO(v8, v10); SPLIT512_EO(v9, v11); SPLIT512_EO(v12, v14); SPLIT512_EO(v13, v15);
    SPLIT512_EO(v0, v1); SPLIT512_EO(v2, v3); SPLIT512_EO(v4, v5); SPLIT512_EO(v6, v7);
    SPLIT512_EO(v8, v9); SPLIT512_EO(v10, v11); SPLIT512_EO(v12, v13); SPLIT512_EO(v14, v15);
    if (!down) {
        STORE512(x + 0, v0); STORE512(x + 16, v1);
        STORE512(x + 32, v2); STORE512(x + 48, v3);
        STORE512(x + 64, v4); STORE512(x + 80, v5);
        STORE512(x + 96, v6); STORE512(x + 112, v7);
        STORE512(x + 128, v8); STORE512(x + 144, v9);
        STORE512(x + 160, v10); STORE512(x + 176, v11);
        STORE512(x + 192, v12); STORE512(x + 208, v13);
        STORE512(x + 224, v14); STORE512(x + 240, v15);
    } else {
        STORE512(x + 0, tt512_rev16_i32(v15)); STORE512(x + 16, tt512_rev16_i32(v14));
        STORE512(x + 32, tt512_rev16_i32(v13)); STORE512(x + 48, tt512_rev16_i32(v12));
        STORE512(x + 64, tt512_rev16_i32(v11)); STORE512(x + 80, tt512_rev16_i32(v10));
        STORE512(x + 96, tt512_rev16_i32(v9)); STORE512(x + 112, tt512_rev16_i32(v8));
        STORE512(x + 128, tt512_rev16_i32(v7)); STORE512(x + 144, tt512_rev16_i32(v6));
        STORE512(x + 160, tt512_rev16_i32(v5)); STORE512(x + 176, tt512_rev16_i32(v4));
        STORE512(x + 192, tt512_rev16_i32(v3)); STORE512(x + 208, tt512_rev16_i32(v2));
        STORE512(x + 224, tt512_rev16_i32(v1)); STORE512(x + 240, tt512_rev16_i32(v0));
    }
}

TTSORT_NOINLINE static void tt512_32_vtail_masked(int32_t *x, long long n) {
    __m512i inf = _mm512_set1_epi32(INT32_MAX);
    if (n <= 16) {
        __mmask16 m0 = tt512_mask16(n);
        __m512i v0 = _mm512_mask_loadu_epi32(inf, m0, x);
        _mm512_mask_storeu_epi32(x, m0, tt512_V_16_reg(v0));
        return;
    }
    if (n <= 32) {
        __mmask16 m1 = tt512_mask16(n - 16);
        __m512i v0 = LOAD512(x), v1 = _mm512_mask_loadu_epi32(inf, m1, x + 16);
        MINMAX32_512(v0, v1);
        STORE512(x, tt512_V_16_reg(v0));
        _mm512_mask_storeu_epi32(x + 16, m1, tt512_V_16_reg(v1));
        return;
    }
    if (n <= 64) {
        __mmask16 m2 = tt512_mask16(n - 32), m3 = tt512_mask16(n - 48);
        __m512i v0 = LOAD512(x), v1 = LOAD512(x + 16);
        __m512i v2 = _mm512_mask_loadu_epi32(inf, m2, x + 32);
        __m512i v3 = _mm512_mask_loadu_epi32(inf, m3, x + 48);
        MINMAX32_512(v0, v2); MINMAX32_512(v1, v3);
        MINMAX32_512(v0, v1); MINMAX32_512(v2, v3);
        STORE512(x, tt512_V_16_reg(v0)); STORE512(x + 16, tt512_V_16_reg(v1));
        _mm512_mask_storeu_epi32(x + 32, m2, tt512_V_16_reg(v2));
        _mm512_mask_storeu_epi32(x + 48, m3, tt512_V_16_reg(v3));
        return;
    }
    __mmask16 m4 = tt512_mask16(n - 64), m5 = tt512_mask16(n - 80);
    __mmask16 m6 = tt512_mask16(n - 96), m7 = tt512_mask16(n - 112);
    __m512i v0 = LOAD512(x),      v1 = LOAD512(x + 16);
    __m512i v2 = LOAD512(x + 32), v3 = LOAD512(x + 48);
    __m512i v4 = _mm512_mask_loadu_epi32(inf, m4, x + 64);
    __m512i v5 = _mm512_mask_loadu_epi32(inf, m5, x + 80);
    __m512i v6 = _mm512_mask_loadu_epi32(inf, m6, x + 96);
    __m512i v7 = _mm512_mask_loadu_epi32(inf, m7, x + 112);
    TT512_32_VMERGE8_REG(v0, v1, v2, v3, v4, v5, v6, v7);
    STORE512(x,      tt512_V_16_reg(v0)); STORE512(x + 16, tt512_V_16_reg(v1));
    STORE512(x + 32, tt512_V_16_reg(v2)); STORE512(x + 48, tt512_V_16_reg(v3));
    _mm512_mask_storeu_epi32(x + 64,  m4, tt512_V_16_reg(v4));
    _mm512_mask_storeu_epi32(x + 80,  m5, tt512_V_16_reg(v5));
    _mm512_mask_storeu_epi32(x + 96,  m6, tt512_V_16_reg(v6));
    _mm512_mask_storeu_epi32(x + 112, m7, tt512_V_16_reg(v7));
}

TTSORT_NOINLINE static void tt512_32_merge_128to256(int32_t *x, long long n) {
    tt512_32_sort_128(x, 1);
    tt512_32_sort_64to128(x + 128, n - 128);
    __m512i inf = _mm512_set1_epi32(INT32_MAX);
    long long d = n - 128;
    __mmask16 m4 = tt512_mask16(d - 64), m5 = tt512_mask16(d - 80);
    __mmask16 m6 = tt512_mask16(d - 96), m7 = tt512_mask16(d - 112);
    __m512i a0 = LOAD512(x + 0),   a1 = LOAD512(x + 16),  a2 = LOAD512(x + 32),  a3 = LOAD512(x + 48);
    __m512i a4 = LOAD512(x + 64),  a5 = LOAD512(x + 80),  a6 = LOAD512(x + 96),  a7 = LOAD512(x + 112);
    __m512i b0 = LOAD512(x + 128), b1 = LOAD512(x + 144), b2 = LOAD512(x + 160), b3 = LOAD512(x + 176);
    __m512i b4 = _mm512_mask_loadu_epi32(inf, m4, x + 192);
    __m512i b5 = _mm512_mask_loadu_epi32(inf, m5, x + 208);
    __m512i b6 = _mm512_mask_loadu_epi32(inf, m6, x + 224);
    __m512i b7 = _mm512_mask_loadu_epi32(inf, m7, x + 240);
    MINMAX32_512(a0, b0); MINMAX32_512(a1, b1); MINMAX32_512(a2, b2); MINMAX32_512(a3, b3);
    MINMAX32_512(a4, b4); MINMAX32_512(a5, b5); MINMAX32_512(a6, b6); MINMAX32_512(a7, b7);
    TT512_32_VMERGE8_REG(a0, a1, a2, a3, a4, a5, a6, a7);
    STORE512(x + 0,  tt512_V_16_reg(a0)); STORE512(x + 16,  tt512_V_16_reg(a1));
    STORE512(x + 32, tt512_V_16_reg(a2)); STORE512(x + 48,  tt512_V_16_reg(a3));
    STORE512(x + 64, tt512_V_16_reg(a4)); STORE512(x + 80,  tt512_V_16_reg(a5));
    STORE512(x + 96, tt512_V_16_reg(a6)); STORE512(x + 112, tt512_V_16_reg(a7));
    TT512_32_VMERGE8_REG(b0, b1, b2, b3, b4, b5, b6, b7);
    STORE512(x + 128, tt512_V_16_reg(b0)); STORE512(x + 144, tt512_V_16_reg(b1));
    STORE512(x + 160, tt512_V_16_reg(b2)); STORE512(x + 176, tt512_V_16_reg(b3));
    _mm512_mask_storeu_epi32(x + 192, m4, tt512_V_16_reg(b4));
    _mm512_mask_storeu_epi32(x + 208, m5, tt512_V_16_reg(b5));
    _mm512_mask_storeu_epi32(x + 224, m6, tt512_V_16_reg(b6));
    _mm512_mask_storeu_epi32(x + 240, m7, tt512_V_16_reg(b7));
}

/* In-place multi-cycle 64-byte ZMM vector transpose: pi(b*W + c) = c*B + b (M = B*W). */
TTSORT_NOINLINE static void tt512_permute_64B_inplace(unsigned char *buf, long long M, int logW, int down) {
    long long W = 1LL << logW;
    long long B = M >> logW;
    if (B == W) {
        /* Square B == W: disjoint 2-cycles (swaps), zero bitmap. */
        for (long long b = 0; b < W; b++) {
            for (long long c = b + 1; c < W; c++) {
                long long i0 = (b << logW) | c;
                long long i1 = (c << logW) | b;
                __m512i v0 = LOAD512(buf + (i0 << 6));
                __m512i v1 = LOAD512(buf + (i1 << 6));
                STORE512(buf + (i0 << 6), v1);
                STORE512(buf + (i1 << 6), v0);
            }
        }
    } else if (B == (W << logW)) {
        /* Cube B == W^2 (e.g. M=4096 i32, M=512 i64): disjoint 3-cycles, zero bitmap. */
        int logW2 = logW << 1;
        for (long long x = 0; x < W; x++) {
            for (long long y = 0; y < W; y++) {
                for (long long z = 0; z < W; z++) {
                    long long i0 = (x << logW2) | (y << logW) | z;
                    long long i1 = (z << logW2) | (x << logW) | y;
                    long long i2 = (y << logW2) | (z << logW) | x;
                    if (i0 < i1 && i0 < i2) {
                        __m512i v0 = LOAD512(buf + (i0 << 6));
                        __m512i v1 = LOAD512(buf + (i1 << 6));
                        __m512i v2 = LOAD512(buf + (i2 << 6));
                        STORE512(buf + (i1 << 6), v0);
                        STORE512(buf + (i2 << 6), v1);
                        STORE512(buf + (i0 << 6), v2);
                    }
                }
            }
        }
    } else if (B == (W << (logW << 1))) {
        /* 4th-power B == W^3 (e.g. M=4096 i64): disjoint 4-cycles, zero bitmap. */
        int lw2 = logW << 1, lw3 = logW * 3;
        for (long long a = 0; a < W; a++) {
            for (long long b = 0; b < W; b++) {
                for (long long c = 0; c < W; c++) {
                    for (long long d = 0; d < W; d++) {
                        long long i0 = (a << lw3) | (b << lw2) | (c << logW) | d;
                        long long i1 = (d << lw3) | (a << lw2) | (b << logW) | c;
                        long long i2 = (c << lw3) | (d << lw2) | (a << logW) | b;
                        long long i3 = (b << lw3) | (c << lw2) | (d << logW) | a;
                        if (i0 < i1 && i0 < i2 && i0 < i3) {
                            __m512i v0 = LOAD512(buf + (i0 << 6));
                            __m512i v1 = LOAD512(buf + (i1 << 6));
                            __m512i v2 = LOAD512(buf + (i2 << 6));
                            __m512i v3 = LOAD512(buf + (i3 << 6));
                            STORE512(buf + (i1 << 6), v0);
                            STORE512(buf + (i2 << 6), v1);
                            STORE512(buf + (i3 << 6), v2);
                            STORE512(buf + (i0 << 6), v3);
                        } else if (i0 == i2 && i0 < i1) {
                            __m512i v0 = LOAD512(buf + (i0 << 6));
                            __m512i v1 = LOAD512(buf + (i1 << 6));
                            STORE512(buf + (i1 << 6), v0);
                            STORE512(buf + (i0 << 6), v1);
                        }
                    }
                }
            }
        }
    } else {
        uint64_t vis[256];
        size_t words = (size_t)((M + 63) >> 6);
        memset(vis, 0, words * sizeof(uint64_t));
        int logB = ttsort_ctz64((uint64_t)B);
        long long wmask = W - 1;
        for (long long start = 1; start < M - 1; start++) {
            if ((vis[start >> 6] >> (start & 63)) & 1ULL) continue;
            long long nxt = ((start & wmask) << logB) | (start >> logW);
            vis[start >> 6] |= 1ULL << (start & 63);
            if (nxt == start) continue;
            __m512i cur = LOAD512(buf + (start << 6));
            long long idx = nxt;
            while (idx != start) {
                __m512i tmp = LOAD512(buf + (idx << 6));
                STORE512(buf + (idx << 6), cur);
                cur = tmp;
                vis[idx >> 6] |= 1ULL << (idx & 63);
                idx = ((idx & wmask) << logB) | (idx >> logW);
            }
            STORE512(buf + (start << 6), cur);
        }
    }
    if (down) {
        for (long long i = 0, j = M - 1; i < j; i++, j--) {
            __m512i a = LOAD512(buf + (i << 6));
            __m512i b = LOAD512(buf + (j << 6));
            STORE512(buf + (i << 6), b);
            STORE512(buf + (j << 6), a);
        }
    }
}

/* Zero-spill in-register V_16 + 16x16 transpose core (leaves transposed columns in v[0..15]). */
#define TT512_32_VMERGE8_MM(MM, v0,v1,v2,v3,v4,v5,v6,v7) do { \
    MM(v0,v4); MM(v1,v5); MM(v2,v6); MM(v3,v7); \
    MM(v0,v2); MM(v1,v3); MM(v4,v6); MM(v5,v7); \
    MM(v0,v1); MM(v2,v3); MM(v4,v5); MM(v6,v7); \
} while (0)

#define TT512_UNPK32(a, b) do { \
    __m512i tt_a = (a), tt_b = (b); \
    (a) = _mm512_unpacklo_epi32(tt_a, tt_b); \
    (b) = _mm512_unpackhi_epi32(tt_a, tt_b); \
} while (0)
#define TT512_UNPK64(a0, a1, a2, a3) do { \
    __m512i t0 = (a0), t1 = (a1), t2 = (a2), t3 = (a3); \
    (a0) = _mm512_unpacklo_epi64(t0, t2); (a1) = _mm512_unpackhi_epi64(t0, t2); \
    (a2) = _mm512_unpacklo_epi64(t1, t3); (a3) = _mm512_unpackhi_epi64(t1, t3); \
} while (0)
#define TT512_SHUF128(a, b) do { \
    __m512i tt_a = (a), tt_b = (b); \
    (a) = _mm512_shuffle_i32x4(tt_a, tt_b, 0x88); \
    (b) = _mm512_shuffle_i32x4(tt_a, tt_b, 0xDD); \
} while (0)

#define TT512_32_VMERGE16_TRANSPOSE_CORE(MM, src) \
    __m512i v0  = LOAD512((src) + 0),   v1  = LOAD512((src) + 16);  \
    __m512i v2  = LOAD512((src) + 32),  v3  = LOAD512((src) + 48);  \
    __m512i v4  = LOAD512((src) + 64),  v5  = LOAD512((src) + 80);  \
    __m512i v6  = LOAD512((src) + 96),  v7  = LOAD512((src) + 112); \
    __m512i v8  = LOAD512((src) + 128), v9  = LOAD512((src) + 144); \
    __m512i v10 = LOAD512((src) + 160), v11 = LOAD512((src) + 176); \
    __m512i v12 = LOAD512((src) + 192), v13 = LOAD512((src) + 208); \
    __m512i v14 = LOAD512((src) + 224), v15 = LOAD512((src) + 240); \
    MM(v0,v8);  MM(v1,v9);  MM(v2,v10); MM(v3,v11); \
    MM(v4,v12); MM(v5,v13); MM(v6,v14); MM(v7,v15); \
    MM(v0,v4);  MM(v8,v12); MM(v1,v5);  MM(v9,v13); \
    MM(v2,v6);  MM(v10,v14); MM(v3,v7); MM(v11,v15); \
    MM(v0,v2);  MM(v1,v3);  MM(v4,v6);  MM(v5,v7);  \
    MM(v8,v10); MM(v9,v11); MM(v12,v14); MM(v13,v15); \
    MM(v0,v1);  MM(v2,v3);  MM(v4,v5);  MM(v6,v7);  \
    MM(v8,v9);  MM(v10,v11); MM(v12,v13); MM(v14,v15); \
    TT512_UNPK32(v0,v1);   TT512_UNPK32(v2,v3);   TT512_UNPK32(v4,v5);   TT512_UNPK32(v6,v7); \
    TT512_UNPK32(v8,v9);   TT512_UNPK32(v10,v11); TT512_UNPK32(v12,v13); TT512_UNPK32(v14,v15); \
    TT512_UNPK64(v0,v1,v2,v3);   TT512_UNPK64(v4,v5,v6,v7); \
    TT512_UNPK64(v8,v9,v10,v11); TT512_UNPK64(v12,v13,v14,v15); \
    TT512_SHUF128(v0,v4);  TT512_SHUF128(v1,v5);  TT512_SHUF128(v2,v6);  TT512_SHUF128(v3,v7); \
    TT512_SHUF128(v8,v12); TT512_SHUF128(v9,v13); TT512_SHUF128(v10,v14); TT512_SHUF128(v11,v15)

#define TT512_ST_IP_UP(x, j, a, b) do { \
    STORE512((x) + 16 * (j),       _mm512_shuffle_i32x4((a), (b), 0x88)); \
    STORE512((x) + 16 * (8 + (j)), _mm512_shuffle_i32x4((a), (b), 0xDD)); \
} while (0)
#define TT512_ST_IP_DN(x, j, a, b) do { \
    STORE512((x) + 16 * (j),       tt512_rev16_i32(_mm512_shuffle_i32x4((a), (b), 0x88))); \
    STORE512((x) + 16 * (8 + (j)), tt512_rev16_i32(_mm512_shuffle_i32x4((a), (b), 0xDD))); \
} while (0)
#define TT512_ST_OUT_UP(out, M_tot, rb, j, a, b) do { \
    STORE512((out) + (j) * (M_tot) + (rb),       _mm512_shuffle_i32x4((a), (b), 0x88)); \
    STORE512((out) + (8 + (j)) * (M_tot) + (rb), _mm512_shuffle_i32x4((a), (b), 0xDD)); \
} while (0)
#define TT512_ST_OUT_DN(out, M_tot, dr, j, a, b) do { \
    STORE512((out) + (15 - (j)) * (M_tot) + (dr), tt512_rev16_i32(_mm512_shuffle_i32x4((a), (b), 0x88))); \
    STORE512((out) + (7 - (j)) * (M_tot) + (dr),  tt512_rev16_i32(_mm512_shuffle_i32x4((a), (b), 0xDD))); \
} while (0)

#define TT512_32_DEF_R_1ST2(PFX, TY, MM, RN, LFN) \
TTSORT_NOINLINE static void PFX##_##RN##_1st2(TY *src, TY *dst, long long M) { \
    long long H = M >> 1, h = H * 16; \
    for (long long i = 0; i < (H >> 1); i++) { \
        long long o1 = i * 16, o2 = (H - 1 - i) * 16; \
        __m512i a0 = LOAD512(src + o1), b1 = LOAD512(src + h + o2); LFN(&a0, &b1); \
        __m512i b0 = LOAD512(src + o2), a1 = LOAD512(src + h + o1); LFN(&b0, &a1); \
        MM(a0, a1); MM(b0, b1); \
        STORE512(dst + o1, a0); STORE512(dst + h + o1, a1); \
        STORE512(dst + o2, b0); STORE512(dst + h + o2, b1); \
    } \
}
#define TT512_32_DEF_R_2ST4(PFX, TY, MM, RN, LFN) \
TTSORT_NOINLINE static void PFX##_##RN##_2st4(TY *src, TY *dst, long long M) { \
    long long Q = M >> 2, q = Q * 16; \
    for (long long i = 0; i < (Q >> 1); i++) { \
        long long o1 = i * 16, o2 = (Q - 1 - i) * 16; \
        __m512i a0 = LOAD512(src + 0*q + o1), b3 = LOAD512(src + 3*q + o2); LFN(&a0, &b3); \
        __m512i a1 = LOAD512(src + 1*q + o1), b2 = LOAD512(src + 2*q + o2); LFN(&a1, &b2); \
        __m512i b0 = LOAD512(src + 0*q + o2), a3 = LOAD512(src + 3*q + o1); LFN(&b0, &a3); \
        __m512i b1 = LOAD512(src + 1*q + o2), a2 = LOAD512(src + 2*q + o1); LFN(&b1, &a2); \
        MM(a0, a2); MM(a1, a3); MM(a0, a1); MM(a2, a3); \
        STORE512(dst + 0*q + o1, a0); STORE512(dst + 1*q + o1, a1); \
        STORE512(dst + 2*q + o1, a2); STORE512(dst + 3*q + o1, a3); \
        MM(b0, b2); MM(b1, b3); MM(b0, b1); MM(b2, b3); \
        STORE512(dst + 0*q + o2, b0); STORE512(dst + 1*q + o2, b1); \
        STORE512(dst + 2*q + o2, b2); STORE512(dst + 3*q + o2, b3); \
    } \
}
#define TT512_32_DEF_R_3ST8(PFX, TY, MM, RN, LFN) \
TTSORT_NOINLINE static void PFX##_##RN##_3st8(TY *src, TY *dst, long long M) { \
    long long P = M >> 3, p = P * 16; \
    for (long long i = 0; i < (P >> 1); i++) { \
        long long o1 = i * 16, o2 = (P - 1 - i) * 16; \
        __m512i a0 = LOAD512(src + 0*p + o1), b7 = LOAD512(src + 7*p + o2); LFN(&a0, &b7); \
        __m512i a1 = LOAD512(src + 1*p + o1), b6 = LOAD512(src + 6*p + o2); LFN(&a1, &b6); \
        __m512i a2 = LOAD512(src + 2*p + o1), b5 = LOAD512(src + 5*p + o2); LFN(&a2, &b5); \
        __m512i a3 = LOAD512(src + 3*p + o1), b4 = LOAD512(src + 4*p + o2); LFN(&a3, &b4); \
        __m512i b0 = LOAD512(src + 0*p + o2), a7 = LOAD512(src + 7*p + o1); LFN(&b0, &a7); \
        __m512i b1 = LOAD512(src + 1*p + o2), a6 = LOAD512(src + 6*p + o1); LFN(&b1, &a6); \
        __m512i b2 = LOAD512(src + 2*p + o2), a5 = LOAD512(src + 5*p + o1); LFN(&b2, &a5); \
        __m512i b3 = LOAD512(src + 3*p + o2), a4 = LOAD512(src + 4*p + o1); LFN(&b3, &a4); \
        TT512_32_VMERGE8_MM(MM, a0, a1, a2, a3, a4, a5, a6, a7); \
        STORE512(dst + 0*p + o1, a0); STORE512(dst + 1*p + o1, a1); \
        STORE512(dst + 2*p + o1, a2); STORE512(dst + 3*p + o1, a3); \
        STORE512(dst + 4*p + o1, a4); STORE512(dst + 5*p + o1, a5); \
        STORE512(dst + 6*p + o1, a6); STORE512(dst + 7*p + o1, a7); \
        TT512_32_VMERGE8_MM(MM, b0, b1, b2, b3, b4, b5, b6, b7); \
        STORE512(dst + 0*p + o2, b0); STORE512(dst + 1*p + o2, b1); \
        STORE512(dst + 2*p + o2, b2); STORE512(dst + 3*p + o2, b3); \
        STORE512(dst + 4*p + o2, b4); STORE512(dst + 5*p + o2, b5); \
        STORE512(dst + 6*p + o2, b6); STORE512(dst + 7*p + o2, b7); \
    } \
}

#define DEF_TT512_32_VPM(PFX, TY, MM) \
TTSORT_NOINLINE static void PFX##_vmerge16_transpose_ip(TY *x, int down) { \
    TT512_32_VMERGE16_TRANSPOSE_CORE(MM, x); \
    if (!down) { \
        TT512_ST_IP_UP(x, 0, v0, v8);  TT512_ST_IP_UP(x, 1, v1, v9);  \
        TT512_ST_IP_UP(x, 2, v2, v10); TT512_ST_IP_UP(x, 3, v3, v11); \
        TT512_ST_IP_UP(x, 4, v4, v12); TT512_ST_IP_UP(x, 5, v5, v13); \
        TT512_ST_IP_UP(x, 6, v6, v14); TT512_ST_IP_UP(x, 7, v7, v15); \
    } else { \
        TT512_ST_IP_DN(x, 0, v0, v8);  TT512_ST_IP_DN(x, 1, v1, v9);  \
        TT512_ST_IP_DN(x, 2, v2, v10); TT512_ST_IP_DN(x, 3, v3, v11); \
        TT512_ST_IP_DN(x, 4, v4, v12); TT512_ST_IP_DN(x, 5, v5, v13); \
        TT512_ST_IP_DN(x, 6, v6, v14); TT512_ST_IP_DN(x, 7, v7, v15); \
    } \
} \
TTSORT_NOINLINE static void PFX##_vmerge16_transpose_out(const TY *src, TY *out, \
                                                         long long M_tot, long long rb, int down) { \
    TT512_32_VMERGE16_TRANSPOSE_CORE(MM, src); \
    if (!down) { \
        TT512_ST_OUT_UP(out, M_tot, rb, 0, v0, v8);  TT512_ST_OUT_UP(out, M_tot, rb, 1, v1, v9);  \
        TT512_ST_OUT_UP(out, M_tot, rb, 2, v2, v10); TT512_ST_OUT_UP(out, M_tot, rb, 3, v3, v11); \
        TT512_ST_OUT_UP(out, M_tot, rb, 4, v4, v12); TT512_ST_OUT_UP(out, M_tot, rb, 5, v5, v13); \
        TT512_ST_OUT_UP(out, M_tot, rb, 6, v6, v14); TT512_ST_OUT_UP(out, M_tot, rb, 7, v7, v15); \
    } else { \
        long long dr = M_tot - 16 - rb; \
        TT512_ST_OUT_DN(out, M_tot, dr, 0, v0, v8);  TT512_ST_OUT_DN(out, M_tot, dr, 1, v1, v9);  \
        TT512_ST_OUT_DN(out, M_tot, dr, 2, v2, v10); TT512_ST_OUT_DN(out, M_tot, dr, 3, v3, v11); \
        TT512_ST_OUT_DN(out, M_tot, dr, 4, v4, v12); TT512_ST_OUT_DN(out, M_tot, dr, 5, v5, v13); \
        TT512_ST_OUT_DN(out, M_tot, dr, 6, v6, v14); TT512_ST_OUT_DN(out, M_tot, dr, 7, v7, v15); \
    } \
} \
static void PFX##_vmerge_transpose_out(TY *tmp, TY *out, long long M, \
                                       long long M_tot, long long rb, int down) { \
    if (M == 16) { PFX##_vmerge16_transpose_out(tmp, out, M_tot, rb, down); return; } \
    if (M == 32) { \
        for (int i = 0; i < 256; i += 16) { \
            __m512i a = LOAD512(tmp + i), b = LOAD512(tmp + 256 + i); \
            MM(a, b); \
            STORE512(tmp + i, a); STORE512(tmp + 256 + i, b); \
        } \
        PFX##_vmerge16_transpose_out(tmp, out, M_tot, rb, down); \
        PFX##_vmerge16_transpose_out(tmp + 256, out, M_tot, rb + 16, down); \
        return; \
    } \
    if (M == 64) { \
        for (int i = 0; i < 256; i += 16) { \
            __m512i a0 = LOAD512(tmp + i),       a1 = LOAD512(tmp + 256 + i); \
            __m512i a2 = LOAD512(tmp + 512 + i), a3 = LOAD512(tmp + 768 + i); \
            MM(a0, a2); MM(a1, a3); MM(a0, a1); MM(a2, a3); \
            STORE512(tmp + i, a0);       STORE512(tmp + 256 + i, a1); \
            STORE512(tmp + 512 + i, a2); STORE512(tmp + 768 + i, a3); \
        } \
        for (int i = 0; i < 4; i++) \
            PFX##_vmerge16_transpose_out(tmp + 256 * i, out, M_tot, rb + 16 * i, down); \
        return; \
    } \
    if (M == 256) { \
        for (int i = 0; i < 256; i += 16) { \
            __m512i v0 = LOAD512(tmp + i),          v1 = LOAD512(tmp + 256 + i); \
            __m512i v2 = LOAD512(tmp + 512 + i),    v3 = LOAD512(tmp + 768 + i); \
            __m512i v4 = LOAD512(tmp + 1024 + i),   v5 = LOAD512(tmp + 1280 + i); \
            __m512i v6 = LOAD512(tmp + 1536 + i),   v7 = LOAD512(tmp + 1792 + i); \
            __m512i v8 = LOAD512(tmp + 2048 + i),   v9 = LOAD512(tmp + 2304 + i); \
            __m512i v10 = LOAD512(tmp + 2560 + i),  v11 = LOAD512(tmp + 2816 + i); \
            __m512i v12 = LOAD512(tmp + 3072 + i),  v13 = LOAD512(tmp + 3328 + i); \
            __m512i v14 = LOAD512(tmp + 3584 + i),  v15 = LOAD512(tmp + 3840 + i); \
            MM(v0, v8);  MM(v1, v9);  MM(v2, v10); MM(v3, v11); \
            MM(v4, v12); MM(v5, v13); MM(v6, v14); MM(v7, v15); \
            MM(v0, v4);  MM(v1, v5);  MM(v2, v6);  MM(v3, v7); \
            MM(v8, v12); MM(v9, v13); MM(v10, v14); MM(v11, v15); \
            MM(v0, v2);  MM(v1, v3);  MM(v4, v6);  MM(v5, v7); \
            MM(v8, v10); MM(v9, v11); MM(v12, v14); MM(v13, v15); \
            MM(v0, v1);  MM(v2, v3);  MM(v4, v5);  MM(v6, v7); \
            MM(v8, v9);  MM(v10, v11); MM(v12, v13); MM(v14, v15); \
            STORE512(tmp + i, v0);          STORE512(tmp + 256 + i, v1); \
            STORE512(tmp + 512 + i, v2);    STORE512(tmp + 768 + i, v3); \
            STORE512(tmp + 1024 + i, v4);   STORE512(tmp + 1280 + i, v5); \
            STORE512(tmp + 1536 + i, v6);   STORE512(tmp + 1792 + i, v7); \
            STORE512(tmp + 2048 + i, v8);   STORE512(tmp + 2304 + i, v9); \
            STORE512(tmp + 2560 + i, v10);  STORE512(tmp + 2816 + i, v11); \
            STORE512(tmp + 3072 + i, v12);  STORE512(tmp + 3328 + i, v13); \
            STORE512(tmp + 3584 + i, v14);  STORE512(tmp + 3840 + i, v15); \
        } \
        for (int i = 0; i < 16; i++) \
            PFX##_vmerge16_transpose_out(tmp + 256 * i, out, M_tot, rb + 16 * i, down); \
        return; \
    } \
    if (M >= 1024) { \
        long long Q = M >> 2, q = Q * 16; \
        for (long long i = 0; i < q; i += 16) { \
            __m512i a0 = LOAD512(tmp + i),         a1 = LOAD512(tmp + q + i); \
            __m512i a2 = LOAD512(tmp + 2 * q + i), a3 = LOAD512(tmp + 3 * q + i); \
            MM(a0, a2); MM(a1, a3); MM(a0, a1); MM(a2, a3); \
            STORE512(tmp + i, a0);         STORE512(tmp + q + i, a1); \
            STORE512(tmp + 2 * q + i, a2); STORE512(tmp + 3 * q + i, a3); \
        } \
        for (int i = 0; i < 4; i++) \
            PFX##_vmerge_transpose_out(tmp + q * i, out, Q, M_tot, rb + Q * i, down); \
        return; \
    } \
    long long P = M >> 3, p = P * 16; \
    for (long long i = 0; i < p; i += 16) { \
        __m512i x0 = LOAD512(tmp + i),         x1 = LOAD512(tmp + p + i); \
        __m512i x2 = LOAD512(tmp + 2 * p + i), x3 = LOAD512(tmp + 3 * p + i); \
        __m512i x4 = LOAD512(tmp + 4 * p + i), x5 = LOAD512(tmp + 5 * p + i); \
        __m512i x6 = LOAD512(tmp + 6 * p + i), x7 = LOAD512(tmp + 7 * p + i); \
        TT512_32_VMERGE8_MM(MM, x0, x1, x2, x3, x4, x5, x6, x7); \
        STORE512(tmp + i, x0);         STORE512(tmp + p + i, x1); \
        STORE512(tmp + 2 * p + i, x2); STORE512(tmp + 3 * p + i, x3); \
        STORE512(tmp + 4 * p + i, x4); STORE512(tmp + 5 * p + i, x5); \
        STORE512(tmp + 6 * p + i, x6); STORE512(tmp + 7 * p + i, x7); \
    } \
    for (int i = 0; i < 8; i++) \
        PFX##_vmerge_transpose_out(tmp + p * i, out, P, M_tot, rb + P * i, down); \
} \
static void PFX##_vmerge_transpose_ip(TY *x, long long M, int down) { \
    if (M == 16) { PFX##_vmerge16_transpose_ip(x, down); return; } \
    if (M == 32) { \
        for (int i = 0; i < 256; i += 16) { \
            __m512i a = LOAD512(x + i), b = LOAD512(x + 256 + i); \
            MM(a, b); \
            STORE512(x + i, a); STORE512(x + 256 + i, b); \
        } \
        PFX##_vmerge16_transpose_ip(x, down); \
        PFX##_vmerge16_transpose_ip(x + 256, down); \
        return; \
    } \
    if (M == 64) { \
        for (int i = 0; i < 256; i += 16) { \
            __m512i a0 = LOAD512(x + i),       a1 = LOAD512(x + 256 + i); \
            __m512i a2 = LOAD512(x + 512 + i), a3 = LOAD512(x + 768 + i); \
            MM(a0, a2); MM(a1, a3); MM(a0, a1); MM(a2, a3); \
            STORE512(x + i, a0);       STORE512(x + 256 + i, a1); \
            STORE512(x + 512 + i, a2); STORE512(x + 768 + i, a3); \
        } \
        for (int i = 0; i < 4; i++) PFX##_vmerge16_transpose_ip(x + 256 * i, down); \
        return; \
    } \
    if (M == 256) { \
        for (int i = 0; i < 256; i += 16) { \
            __m512i v0 = LOAD512(x + i),          v1 = LOAD512(x + 256 + i); \
            __m512i v2 = LOAD512(x + 512 + i),    v3 = LOAD512(x + 768 + i); \
            __m512i v4 = LOAD512(x + 1024 + i),   v5 = LOAD512(x + 1280 + i); \
            __m512i v6 = LOAD512(x + 1536 + i),   v7 = LOAD512(x + 1792 + i); \
            __m512i v8 = LOAD512(x + 2048 + i),   v9 = LOAD512(x + 2304 + i); \
            __m512i v10 = LOAD512(x + 2560 + i),  v11 = LOAD512(x + 2816 + i); \
            __m512i v12 = LOAD512(x + 3072 + i),  v13 = LOAD512(x + 3328 + i); \
            __m512i v14 = LOAD512(x + 3584 + i),  v15 = LOAD512(x + 3840 + i); \
            MM(v0, v8);  MM(v1, v9);  MM(v2, v10); MM(v3, v11); \
            MM(v4, v12); MM(v5, v13); MM(v6, v14); MM(v7, v15); \
            MM(v0, v4);  MM(v1, v5);  MM(v2, v6);  MM(v3, v7); \
            MM(v8, v12); MM(v9, v13); MM(v10, v14); MM(v11, v15); \
            MM(v0, v2);  MM(v1, v3);  MM(v4, v6);  MM(v5, v7); \
            MM(v8, v10); MM(v9, v11); MM(v12, v14); MM(v13, v15); \
            MM(v0, v1);  MM(v2, v3);  MM(v4, v5);  MM(v6, v7); \
            MM(v8, v9);  MM(v10, v11); MM(v12, v13); MM(v14, v15); \
            STORE512(x + i, v0);          STORE512(x + 256 + i, v1); \
            STORE512(x + 512 + i, v2);    STORE512(x + 768 + i, v3); \
            STORE512(x + 1024 + i, v4);   STORE512(x + 1280 + i, v5); \
            STORE512(x + 1536 + i, v6);   STORE512(x + 1792 + i, v7); \
            STORE512(x + 2048 + i, v8);   STORE512(x + 2304 + i, v9); \
            STORE512(x + 2560 + i, v10);  STORE512(x + 2816 + i, v11); \
            STORE512(x + 3072 + i, v12);  STORE512(x + 3328 + i, v13); \
            STORE512(x + 3584 + i, v14);  STORE512(x + 3840 + i, v15); \
        } \
        for (int i = 0; i < 16; i++) PFX##_vmerge16_transpose_ip(x + 256 * i, down); \
        return; \
    } \
    if (M >= 1024) { \
        long long Q = M >> 2, q = Q * 16; \
        for (long long i = 0; i < q; i += 16) { \
            __m512i a0 = LOAD512(x + i),         a1 = LOAD512(x + q + i); \
            __m512i a2 = LOAD512(x + 2 * q + i), a3 = LOAD512(x + 3 * q + i); \
            MM(a0, a2); MM(a1, a3); MM(a0, a1); MM(a2, a3); \
            STORE512(x + i, a0);         STORE512(x + q + i, a1); \
            STORE512(x + 2 * q + i, a2); STORE512(x + 3 * q + i, a3); \
        } \
        for (int i = 0; i < 4; i++) PFX##_vmerge_transpose_ip(x + q * i, Q, down); \
        return; \
    } \
    long long P = M >> 3, p = P * 16; \
    for (long long i = 0; i < p; i += 16) { \
        __m512i x0 = LOAD512(x + i),         x1 = LOAD512(x + p + i); \
        __m512i x2 = LOAD512(x + 2 * p + i), x3 = LOAD512(x + 3 * p + i); \
        __m512i x4 = LOAD512(x + 4 * p + i), x5 = LOAD512(x + 5 * p + i); \
        __m512i x6 = LOAD512(x + 6 * p + i), x7 = LOAD512(x + 7 * p + i); \
        TT512_32_VMERGE8_MM(MM, x0, x1, x2, x3, x4, x5, x6, x7); \
        STORE512(x + i, x0);         STORE512(x + p + i, x1); \
        STORE512(x + 2 * p + i, x2); STORE512(x + 3 * p + i, x3); \
        STORE512(x + 4 * p + i, x4); STORE512(x + 5 * p + i, x5); \
        STORE512(x + 6 * p + i, x6); STORE512(x + 7 * p + i, x7); \
    } \
    for (int i = 0; i < 8; i++) PFX##_vmerge_transpose_ip(x + p * i, P, down); \
} \
TTSORT_NOINLINE static void PFX##_vpm_finish(TY *x, TY *tmp, long long M, int down) { \
    TY *dst = tmp ? tmp : x; \
    PFX##_vpm_vsort(x, M); \
    if (M == 32 || M == 512) { \
        long long H = M >> 1, h = H * 16; \
        PFX##_r1_1st2(x, x, M); PFX##_vmerge_up(x, H); PFX##_vmerge_up(x + h, H); \
        PFX##_r2_1st2(x, x, M); PFX##_vmerge_up(x, H); PFX##_vmerge_up(x + h, H); \
        PFX##_r4_1st2(x, x, M); PFX##_vmerge_up(x, H); PFX##_vmerge_up(x + h, H); \
        PFX##_r8_1st2(x, dst, M); \
        if (tmp) { \
            PFX##_vmerge_transpose_out(tmp, x, H, M, 0, down); \
            PFX##_vmerge_transpose_out(tmp + h, x, H, M, H, down); \
        } else { \
            PFX##_vmerge_transpose_ip(x, H, down); \
            PFX##_vmerge_transpose_ip(x + h, H, down); \
        } \
    } else if (M == 128 || M == 2048) { \
        long long P = M >> 3, p = P * 16; \
        PFX##_r1_3st8(x, x, M); for (int i = 0; i < 8; i++) PFX##_vmerge_up(x + p * i, P); \
        PFX##_r2_3st8(x, x, M); for (int i = 0; i < 8; i++) PFX##_vmerge_up(x + p * i, P); \
        PFX##_r4_3st8(x, x, M); for (int i = 0; i < 8; i++) PFX##_vmerge_up(x + p * i, P); \
        PFX##_r8_3st8(x, dst, M); \
        if (tmp) { for (int i = 0; i < 8; i++) PFX##_vmerge_transpose_out(tmp + p * i, x, P, M, P * i, down); } \
        else     { for (int i = 0; i < 8; i++) PFX##_vmerge_transpose_ip(x + p * i, P, down); } \
    } else { \
        long long Q = M >> 2, q = Q * 16; \
        PFX##_r1_2st4(x, x, M); for (int i = 0; i < 4; i++) PFX##_vmerge_up(x + q * i, Q); \
        PFX##_r2_2st4(x, x, M); for (int i = 0; i < 4; i++) PFX##_vmerge_up(x + q * i, Q); \
        PFX##_r4_2st4(x, x, M); for (int i = 0; i < 4; i++) PFX##_vmerge_up(x + q * i, Q); \
        PFX##_r8_2st4(x, dst, M); \
        if (tmp) { for (int i = 0; i < 4; i++) PFX##_vmerge_transpose_out(tmp + q * i, x, Q, M, Q * i, down); } \
        else     { for (int i = 0; i < 4; i++) PFX##_vmerge_transpose_ip(x + q * i, Q, down); } \
    } \
    if (!tmp) tt512_permute_64B_inplace((unsigned char *)x, M, 4, down); \
}

TT512_32_DEF_R_1ST2(tt512_32, int32_t, MINMAX32_512, r1, tt512_32_lane_r1)
TT512_32_DEF_R_1ST2(tt512_32, int32_t, MINMAX32_512, r2, tt512_32_lane_r2)
TT512_32_DEF_R_1ST2(tt512_32, int32_t, MINMAX32_512, r4, tt512_32_lane_r4)
TT512_32_DEF_R_1ST2(tt512_32, int32_t, MINMAX32_512, r8, tt512_32_lane_r8)
TT512_32_DEF_R_2ST4(tt512_32, int32_t, MINMAX32_512, r1, tt512_32_lane_r1)
TT512_32_DEF_R_2ST4(tt512_32, int32_t, MINMAX32_512, r2, tt512_32_lane_r2)
TT512_32_DEF_R_2ST4(tt512_32, int32_t, MINMAX32_512, r4, tt512_32_lane_r4)
TT512_32_DEF_R_2ST4(tt512_32, int32_t, MINMAX32_512, r8, tt512_32_lane_r8)
TT512_32_DEF_R_3ST8(tt512_32, int32_t, MINMAX32_512, r1, tt512_32_lane_r1)
TT512_32_DEF_R_3ST8(tt512_32, int32_t, MINMAX32_512, r2, tt512_32_lane_r2)
TT512_32_DEF_R_3ST8(tt512_32, int32_t, MINMAX32_512, r4, tt512_32_lane_r4)
TT512_32_DEF_R_3ST8(tt512_32, int32_t, MINMAX32_512, r8, tt512_32_lane_r8)
DEF_TT512_32_VPM(tt512_32,  int32_t,  MINMAX32_512)
#undef TT512_32_DEF_R_1ST2
#undef TT512_32_DEF_R_2ST4
#undef TT512_32_DEF_R_3ST8
#undef DEF_TT512_32_VPM
#undef TT512_32_VMERGE16_TRANSPOSE_CORE
#undef TT512_32_VMERGE8_MM
#undef TT512_UNPK32
#undef TT512_UNPK64
#undef TT512_SHUF128
#undef TT512_ST_IP_UP
#undef TT512_ST_IP_DN
#undef TT512_ST_OUT_UP
#undef TT512_ST_OUT_DN

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void tt512_32_vpm_leaf_small(int32_t *x, long long n, int down) {
    TTSORT_ALIGN64 int32_t tmp[1024];
    tt512_32_vpm_finish(x, tmp, n >> 4, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void tt512_32_vpm_leaf_l1(int32_t *x, long long n, int down) {
    TTSORT_ALIGN64 int32_t tmp[8192];
    tt512_32_vpm_finish(x, tmp, n >> 4, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#ifndef TTSORT_NO_MALLOC
TTSORT_NOINLINE static void tt512_32_vpm_leaf_l2(int32_t *x, long long n, int down) {
    int32_t *tmp = (int32_t *)ttsort_alloc(n, sizeof(int32_t));
    if (!tmp) { tt512_32_vpm_finish(x, NULL, n >> 4, down); return; }
    tt512_32_vpm_finish(x, tmp, n >> 4, down);
    ttsort_free_zero(tmp, (size_t)n * sizeof(int32_t));
}
#endif

TTSORT_NOINLINE static void tt512_32_V_32(int32_t *x, int down) {
    __m512i v0 = LOAD512(x), v1 = LOAD512(x + 16);
    if (!down) {
        MINMAX32_512(v0, v1);
        STORE512(x, tt512_V_16_reg(v0)); STORE512(x + 16, tt512_V_16_reg(v1));
    } else {
        MINMAX32_512(v1, v0);
        STORE512(x, tt512_rev16_i32(tt512_V_16_reg(v0)));
        STORE512(x + 16, tt512_rev16_i32(tt512_V_16_reg(v1)));
    }
}

TTSORT_NOINLINE static void tt512_32_V_64(int32_t *x, int down) {
    __m512i v0 = LOAD512(x), v1 = LOAD512(x + 16), v2 = LOAD512(x + 32), v3 = LOAD512(x + 48);
    if (!down) {
        MINMAX32_512(v0, v2); MINMAX32_512(v1, v3); MINMAX32_512(v0, v1); MINMAX32_512(v2, v3);
        STORE512(x, tt512_V_16_reg(v0)); STORE512(x + 16, tt512_V_16_reg(v1));
        STORE512(x + 32, tt512_V_16_reg(v2)); STORE512(x + 48, tt512_V_16_reg(v3));
    } else {
        MINMAX32_512(v2, v0); MINMAX32_512(v3, v1); MINMAX32_512(v1, v0); MINMAX32_512(v3, v2);
        STORE512(x, tt512_rev16_i32(tt512_V_16_reg(v0))); STORE512(x + 16, tt512_rev16_i32(tt512_V_16_reg(v1)));
        STORE512(x + 32, tt512_rev16_i32(tt512_V_16_reg(v2))); STORE512(x + 48, tt512_rev16_i32(tt512_V_16_reg(v3)));
    }
}

TTSORT_NOINLINE static void tt512_32_V_128(int32_t *x, int down) {
    __m512i v0=LOAD512(x), v1=LOAD512(x+16), v2=LOAD512(x+32), v3=LOAD512(x+48);
    __m512i v4=LOAD512(x+64), v5=LOAD512(x+80), v6=LOAD512(x+96), v7=LOAD512(x+112);
    if (!down) {
        TT512_32_VMERGE8_REG(v0,v1,v2,v3,v4,v5,v6,v7);
        STORE512(x, tt512_V_16_reg(v0)); STORE512(x+16, tt512_V_16_reg(v1));
        STORE512(x+32, tt512_V_16_reg(v2)); STORE512(x+48, tt512_V_16_reg(v3));
        STORE512(x+64, tt512_V_16_reg(v4)); STORE512(x+80, tt512_V_16_reg(v5));
        STORE512(x+96, tt512_V_16_reg(v6)); STORE512(x+112, tt512_V_16_reg(v7));
    } else {
        MINMAX32_512(v4,v0); MINMAX32_512(v5,v1); MINMAX32_512(v6,v2); MINMAX32_512(v7,v3);
        MINMAX32_512(v2,v0); MINMAX32_512(v3,v1); MINMAX32_512(v6,v4); MINMAX32_512(v7,v5);
        MINMAX32_512(v1,v0); MINMAX32_512(v3,v2); MINMAX32_512(v5,v4); MINMAX32_512(v7,v6);
        STORE512(x, tt512_rev16_i32(tt512_V_16_reg(v0))); STORE512(x+16, tt512_rev16_i32(tt512_V_16_reg(v1)));
        STORE512(x+32, tt512_rev16_i32(tt512_V_16_reg(v2))); STORE512(x+48, tt512_rev16_i32(tt512_V_16_reg(v3)));
        STORE512(x+64, tt512_rev16_i32(tt512_V_16_reg(v4))); STORE512(x+80, tt512_rev16_i32(tt512_V_16_reg(v5)));
        STORE512(x+96, tt512_rev16_i32(tt512_V_16_reg(v6))); STORE512(x+112, tt512_rev16_i32(tt512_V_16_reg(v7)));
    }
}

TTSORT_NOINLINE static void tt512_32_V_pow2(int32_t *x, long long n, int down) {
    if (n <= 1) return;
    if (n == 2) { if (!down) SCALAR_MINMAX32(x[0], x[1]); else SCALAR_MINMAX32(x[1], x[0]); return; }
    if (n == 4) {
        int32_t a=x[0], b=x[1], c=x[2], d=x[3];
        if (!down) { SCALAR_MINMAX32(a,c); SCALAR_MINMAX32(b,d); SCALAR_MINMAX32(a,b); SCALAR_MINMAX32(c,d); }
        else       { SCALAR_MINMAX32(c,a); SCALAR_MINMAX32(d,b); SCALAR_MINMAX32(b,a); SCALAR_MINMAX32(d,c); }
        x[0]=a; x[1]=b; x[2]=c; x[3]=d; return;
    }
    if (n == 8) {
        __m256i v = _mm256_loadu_si256((const __m256i *)x);
        __m256i p = _mm256_permute2x128_si256(v, v, 0x01);
        v = _mm256_blend_epi32(_mm256_min_epi32(v, p), _mm256_max_epi32(v, p), 0xF0);
        p = _mm256_shuffle_epi32(v, 0x4E);
        v = _mm256_blend_epi32(_mm256_min_epi32(v, p), _mm256_max_epi32(v, p), 0xCC);
        p = _mm256_shuffle_epi32(v, 0xB1);
        v = _mm256_blend_epi32(_mm256_min_epi32(v, p), _mm256_max_epi32(v, p), 0xAA);
        if (down) v = _mm256_shuffle_epi32(_mm256_permute2x128_si256(v, v, 0x01), 0x1B);
        _mm256_storeu_si256((__m256i *)x, v); return;
    }
    if (n == 16)  { __m512i v = tt512_V_16_reg(LOAD512(x)); if (down) v = tt512_rev16_i32(v); STORE512(x, v); return; }
    if (n == 32)  { tt512_32_V_32(x, down); return; }
    if (n == 64)  { tt512_32_V_64(x, down); return; }
    if (n == 128) { tt512_32_V_128(x, down); return; }
    if (n == 256) { tt512_32_1stage_2(x, 128, down); tt512_32_V_128(x, down); tt512_32_V_128(x + 128, down); return; }
    if (n == 512) { tt512_32_2stage_4(x, 128, down); for (int i = 0; i < 4; i++) tt512_32_V_128(x + 128*i, down); return; }
    if (n >= 16384) {
        /* 4-stream merge avoids 8-way L1d set aliasing at 16 KB+ strides. */
        long long p = n >> 2;
        tt512_32_2stage_4(x, p, down);
        for (int i = 0; i < 4; i++) tt512_32_V_pow2(x + p*i, p, down);
        return;
    }
    long long p = n >> 3;
    if (!down) tt512_32_3stage_8_up(x, p, p); else tt512_32_3stage_8_down(x, p);
    for (int i = 0; i < 8; i++) tt512_32_V_pow2(x + p*i, p, down);
}

TTSORT_NOINLINE static void tt512_32_sort_pow2(int32_t *x, long long n, int down) {
    if (n <= 1) return;
    if (n == 2)   { if (!down) SCALAR_MINMAX32(x[0], x[1]); else SCALAR_MINMAX32(x[1], x[0]); return; }
    if (n == 4)   { ttsort_sort_small32(x, 4); if (down) tt512_32_reverse(x, 4); return; }
    if (n == 8)   { tt512_32_sort_8to16(x, 8); if (down) tt512_32_reverse(x, 8); return; }
    if (n == 16)  { __m512i v = tt512_sort_16_reg(LOAD512(x)); if (down) v = tt512_rev16_i32(v); STORE512(x, v); return; }
    if (n == 32)  { tt512_32_sort_32(x, down); return; }
    if (n == 64)  { tt512_32_sort_64(x, down); return; }
    if (n == 128) { tt512_32_sort_128(x, down); return; }
    if (n == 256) { tt512_32_sort_256(x, down); return; }
    if (n == 512) {
        tt512_32_sort_256(x, !down);
        tt512_32_sort_256(x + 256, down);
        tt512_32_2stage_4(x, 128, down);
        for (int i = 0; i < 4; i++) tt512_32_V_128(x + 128 * i, down);
        return;
    }
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n <= 1024) { tt512_32_vpm_leaf_small(x, n, down); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 8192) { tt512_32_vpm_leaf_l1(x, n, down); return; }
#endif
#ifndef TTSORT_NO_MALLOC
    if (n <= 262144) { tt512_32_vpm_leaf_l2(x, n, down); return; }
#else
    if (n <= 262144) { tt512_32_vpm_finish(x, NULL, n >> 4, down); return; }
#endif
    long long h = n >> 1;
    tt512_32_sort_pow2(x, h, !down);
    tt512_32_sort_pow2(x + h, h, down);
    tt512_32_V_pow2(x, n, down);
}

static inline void tt512_32_pad_in(int32_t *buf, const int32_t *x, long long n, long long cap) {
    __m512i inf = _mm512_set1_epi32(INT32_MAX);
    long long k = n & ~15LL;
    for (long long i = 0; i < k; i += 16) STORE512(buf + i, LOAD512(x + i));
    STORE512(buf + k, _mm512_mask_loadu_epi32(inf, tt512_mask16(n - k), x + k));
    for (long long i = k + 16; i < cap; i += 16) STORE512(buf + i, inf);
}

static inline void tt512_32_pad_out(int32_t *x, const int32_t *buf, long long n) {
    long long k = n & ~15LL;
    for (long long i = 0; i < k; i += 16) STORE512(x + i, LOAD512(buf + i));
    _mm512_mask_storeu_epi32(x + k, tt512_mask16(n - k), LOAD512(buf + k));
}

static inline __m512i tt512_32_float_flip_vec(__m512i v) {
    return _mm512_xor_si512(v, _mm512_srli_epi32(_mm512_srai_epi32(v, 31), 1));
}

TTSORT_NOINLINE static void tt512_32_sort_pad(int32_t *x, long long n, long long cap) {
#if TTSORT_MAX_STACK_BYTES >= 8192
    TTSORT_ALIGN64 int32_t buf[2048];
#else
    TTSORT_ALIGN64 int32_t buf[1024];
#endif
    tt512_32_pad_in(buf, x, n, cap);
    tt512_32_sort_pow2(buf, cap, 0);
    tt512_32_pad_out(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}

#define PUB_PFX           tt512_32
#define PUB_B             avx512
#define PUB_BITS          32
#define PUB_VEC           __m512i
#define PUB_LANES         16
#define PUB_LOAD          LOAD512
#define PUB_STORE         STORE512
#define PUB_SET1          _mm512_set1_epi32
#define PUB_XOR           _mm512_xor_si512
#define PUB_FLOAT_FLIP    tt512_32_float_flip_vec
#define PUB_DOWN_POW2_MIN 16
#define PUB_Q_INIT        128
#define PUB_3Q4_MIN_N     1024
#define PUB_SORT_POW2     tt512_32_sort_pow2
#define PUB_V_POW2        tt512_32_V_pow2
#define PUB_3STAGE_6_UP   tt512_32_3stage_6_up
#define PUB_3STAGE_6_DOWN tt512_32_3stage_6_down
#define PUB_V_SORT        tt512_32_V_sort
#define PUB_REVERSE       tt512_32_reverse
#if defined(TTSORT_ENABLE_AVX2)
#define PUB_INT_DN_HOOK(x, n) do { \
    if ((n) <= 32 || ((n) < 128 && ((n) & ((n) - 1)))) { ttsort_avx2_int32_down((x), (n)); return; } \
} while (0)
#define PUB_UINT_HOOK(x, n, dn) do { \
    if ((n) <= 128) { if (!(dn)) ttsort_avx2_uint32((x), (n)); else ttsort_avx2_uint32_down((x), (n)); return; } \
} while (0)
#define PUB_FLT_HOOK(x, n, dn) do { \
    if ((n) <= 128) { if (!(dn)) ttsort_avx2_float32((x), (n)); else ttsort_avx2_float32_down((x), (n)); return; } \
} while (0)
#endif
#include "ttsort_pub_sort.inc"

void ttsort_avx512_int32(int32_t *x, long long n) {
    if (n <= 1) return;
#if defined(TTSORT_ENABLE_AVX2)
    if (n <= 32 || (n < 128 && (n & (n - 1)))) { ttsort_avx2_int32(x, n); return; }
#endif
    if (!(n & (n - 1))) {
        switch (n) {
            case 2: case 4: ttsort_sort_small32(x, n); return;
            case 8:   _mm256_storeu_si256((__m256i *)x, tt256_sort_8_reg(_mm256_loadu_si256((const __m256i *)x))); return;
            case 16:  STORE512(x, tt512_sort_16_reg(LOAD512(x))); return;
            case 32:  tt512_32_sort_32(x, 0); return;
            case 64:  tt512_32_sort_64(x, 0); return;
            case 128: tt512_32_sort_128(x, 0); return;
            case 256: tt512_32_sort_256(x, 0); return;
            default:  tt512_32_sort_pow2(x, n, 0); return;
        }
    }
#if !defined(TTSORT_ENABLE_AVX2)
    if (n <= 7)   { ttsort_sort_small32(x, n); return; }
    if (n < 16)   { tt512_32_sort_8to16(x, n); return; }
    if (n < 32)   { tt512_32_sort_16to32(x, n); return; }
    if (n < 64)   { tt512_32_sort_32to64(x, n); return; }
    if (n < 128)  { tt512_32_sort_64to128(x, n); return; }
#endif
    if (n >= 193 && n < 256)  { tt512_32_merge_128to256(x, n); return; }
    if (n >= 385 && n < 512)  { tt512_32_sort_pad(x, n, 512); return; }
    if (n >= 769 && n < 1024) { tt512_32_sort_pad(x, n, 1024); return; }
#if TTSORT_MAX_STACK_BYTES >= 8192
    if (n >= 1601 && n < 2048){ tt512_32_sort_pad(x, n, 2048); return; }
#endif
    tt512_32_sort_tail(x, n);
}

#define LM_PFX        tt512_64
#define LM_TY         int64_t
#define LM_VEC        __m512i
#define LM_LOAD       LOAD512
#define LM_STORE      STORE512
#define LM_MM         MINMAX64_512
#define LM_SCALAR_MM  ttsort_ct_minmax64
#define LM_TAIL_LOAD  tt512_64_tail_load
#define LM_TAIL_STORE tt512_64_tail_store
#define LM_LANES         8
#define LM_MIN_Q         64
#define LM_EMIT_1STAGE_2 1
#define LM_SMALL_V_DECLS static void tt512_64_vtail_masked(int64_t *x, long long n);
#define LM_SMALL_V_HOOK  if (n <= 128) { tt512_64_vtail_masked(x, n); return; }
#include "ttsort_merge.inc"

/* int64x8 / uint64x8 kernels using native vpminsq/vpmaxsq and vpminuq/vpmaxuq */

#define DEF_TT512_64_LANES(PFX, VMIN, VMAX, VMMAX) \
static inline void PFX##_lane_r1(__m512i *vk, __m512i *vm) { \
    __m512i a = *vk, vp = _mm512_permutex_epi64(*vm, 0xB1); \
    __m512i lo = VMIN(a, vp), hi = VMAX(a, vp); \
    *vk = _mm512_mask_mov_epi64(lo, 0xAAu, hi); \
    *vm = _mm512_permutex_epi64(_mm512_mask_mov_epi64(hi, 0xAAu, lo), 0xB1); \
} \
static inline void PFX##_lane_r2(__m512i *vk, __m512i *vm) { \
    __m512i a = *vk, vp = _mm512_permutex_epi64(*vm, 0x1B); \
    __m512i lo = VMIN(a, vp), hi = VMAX(a, vp); \
    __m512i nk = _mm512_mask_mov_epi64(lo, 0xCCu, hi); \
    __m512i nm = _mm512_permutex_epi64(_mm512_mask_mov_epi64(hi, 0xCCu, lo), 0x1B); \
    __m512i pk = _mm512_permutex_epi64(nk, 0xB1); \
    __m512i pm = _mm512_permutex_epi64(nm, 0xB1); \
    *vk = VMMAX(VMIN(nk, pk), 0xAAu, nk, pk); \
    *vm = VMMAX(VMIN(nm, pm), 0xAAu, nm, pm); \
} \
static inline void PFX##_lane_r4(__m512i *vk, __m512i *vm) { \
    const __m512i p4 = _mm512_setr_epi64(7,6,5,4,3,2,1,0); \
    __m512i a = *vk, vp = _mm512_permutexvar_epi64(p4, *vm); \
    __m512i lo = VMIN(a, vp), hi = VMAX(a, vp); \
    __m512i nk = _mm512_mask_mov_epi64(lo, 0xF0u, hi); \
    __m512i nm = _mm512_permutexvar_epi64(p4, _mm512_mask_mov_epi64(hi, 0xF0u, lo)); \
    __m512i pk = _mm512_permutex_epi64(nk, 0x4E); \
    nk = VMMAX(VMIN(nk, pk), 0xCCu, nk, pk); \
    __m512i pm = _mm512_permutex_epi64(nm, 0x4E); \
    nm = VMMAX(VMIN(nm, pm), 0xCCu, nm, pm); \
    pk = _mm512_permutex_epi64(nk, 0xB1); \
    nk = VMMAX(VMIN(nk, pk), 0xAAu, nk, pk); \
    pm = _mm512_permutex_epi64(nm, 0xB1); \
    nm = VMMAX(VMIN(nm, pm), 0xAAu, nm, pm); \
    *vk = nk; *vm = nm; \
}

DEF_TT512_64_LANES(tt512_64,  _mm512_min_epi64, _mm512_max_epi64, _mm512_mask_max_epi64)
DEF_TT512_64_LANES(tt512_u64, _mm512_min_epu64, _mm512_max_epu64, _mm512_mask_max_epu64)
#undef DEF_TT512_64_LANES

#define TT512_64_SORT16_CORE(v0,v1) do { \
    MINMAX64_512(v0, v1); \
    v1 = _mm512_permutex_epi64(v1, 0xB1); MINMAX64_512(v0, v1); SPLIT512_U64(v0, v1); MINMAX64_512(v0, v1); \
    v1 = _mm512_permutex_epi64(v1, 0x1B); MINMAX64_512(v0, v1); SPLIT512_U64(v0, v1); MINMAX64_512(v0, v1); \
    SPLIT512_Q128_64(v0, v1); MINMAX64_512(v0, v1); v1 = tt512_rev8_i64(v1); MINMAX64_512(v0, v1); \
    SPLIT512_U64(v0, v1); MINMAX64_512(v0, v1); SPLIT512_H256_64(v0, v1); MINMAX64_512(v0, v1); \
    SPLIT512_Q128_64(v0, v1); MINMAX64_512(v0, v1); SPLIT512_U64(v0, v1); \
} while (0)

TTSORT_NOINLINE static void tt512_64_sort_16(int64_t *x, int down) {
    const __m512i tt_fidx_dn = _mm512_setr_epi64(7,6,3,2,5,4,1,0);
    __m512i v0 = LOAD512(x + 0); __m512i v1 = LOAD512(x + 8);
    TT512_64_SORT16_CORE(v0, v1);
    if (!down) {
        STORE512(x + 0, _mm512_shuffle_i64x2(v0, v0, 0xD8)); STORE512(x + 8, _mm512_shuffle_i64x2(v1, v1, 0xD8));
    } else {
        STORE512(x + 0, _mm512_permutexvar_epi64(tt_fidx_dn, v1)); STORE512(x + 8, _mm512_permutexvar_epi64(tt_fidx_dn, v0));
    }
}

TTSORT_NOINLINE static void tt512_64_sort_8to16(int64_t *x, long long n) {
    __mmask8 m1 = tt512_mask8(n - 8);
    __m512i v0 = LOAD512(x);
    __m512i v1 = _mm512_mask_loadu_epi64(_mm512_set1_epi64(INT64_MAX), m1, x + 8);
    TT512_64_SORT16_CORE(v0, v1);
    STORE512(x, _mm512_shuffle_i64x2(v0, v0, 0xD8));
    _mm512_mask_storeu_epi64(x + 8, m1, _mm512_shuffle_i64x2(v1, v1, 0xD8));
}

#define TT512_64_SORT32_CORE(v0,v1,v2,v3) do { \
    MINMAX64_512(v0, v1); MINMAX64_512(v2, v3); MINMAX64_512(v0, v2); MINMAX64_512(v1, v3); \
    MINMAX64_512(v1, v2); \
    v3 = _mm512_permutex_epi64(v3, 0xB1); MINMAX64_512(v0, v3); v1 = _mm512_permutex_epi64(v1, 0xB1); MINMAX64_512(v2, v1); \
    MINMAX64_512(v0, v2); MINMAX64_512(v1, v3); SPLIT512_U64(v0, v2); SPLIT512_U64(v1, v3); \
    MINMAX64_512(v0, v2); MINMAX64_512(v1, v3); v3 = _mm512_permutex_epi64(v3, 0x1B); MINMAX64_512(v0, v3); \
    v2 = _mm512_permutex_epi64(v2, 0x1B); MINMAX64_512(v1, v2); MINMAX64_512(v0, v1); MINMAX64_512(v2, v3); \
    SPLIT512_U64(v0, v1); SPLIT512_U64(v2, v3); MINMAX64_512(v0, v1); MINMAX64_512(v2, v3); \
    SPLIT512_Q128_64(v0, v1); SPLIT512_Q128_64(v2, v3); MINMAX64_512(v0, v1); MINMAX64_512(v2, v3); \
    v3 = tt512_rev8_i64(v3); MINMAX64_512(v0, v3); v1 = tt512_rev8_i64(v1); MINMAX64_512(v2, v1); \
    MINMAX64_512(v0, v2); MINMAX64_512(v1, v3); SPLIT512_U64(v0, v2); SPLIT512_U64(v1, v3); \
    MINMAX64_512(v0, v2); MINMAX64_512(v1, v3); SPLIT512_H256_64(v0, v2); SPLIT512_H256_64(v1, v3); \
    MINMAX64_512(v0, v2); MINMAX64_512(v1, v3); SPLIT512_Q128_64(v0, v2); SPLIT512_Q128_64(v1, v3); \
    MINMAX64_512(v0, v2); MINMAX64_512(v1, v3); SPLIT512_U64(v0, v2); SPLIT512_U64(v1, v3); \
} while (0)

TTSORT_NOINLINE static void tt512_64_sort_32(int64_t *x, int down) {
    const __m512i tt_fidx_dn = _mm512_setr_epi64(7,6,3,2,5,4,1,0);
    __m512i v0 = LOAD512(x + 0); __m512i v1 = LOAD512(x + 8); __m512i v2 = LOAD512(x + 16); __m512i v3 = LOAD512(x + 24);
    TT512_64_SORT32_CORE(v0, v1, v2, v3);
    if (!down) {
        STORE512(x + 0, _mm512_shuffle_i64x2(v0, v0, 0xD8)); STORE512(x + 8, _mm512_shuffle_i64x2(v2, v2, 0xD8));
        STORE512(x + 16, _mm512_shuffle_i64x2(v1, v1, 0xD8)); STORE512(x + 24, _mm512_shuffle_i64x2(v3, v3, 0xD8));
    } else {
        STORE512(x + 0, _mm512_permutexvar_epi64(tt_fidx_dn, v3)); STORE512(x + 8, _mm512_permutexvar_epi64(tt_fidx_dn, v1));
        STORE512(x + 16, _mm512_permutexvar_epi64(tt_fidx_dn, v2)); STORE512(x + 24, _mm512_permutexvar_epi64(tt_fidx_dn, v0));
    }
}

TTSORT_NOINLINE static void tt512_64_sort_16to32(int64_t *x, long long n) {
    __m512i inf = _mm512_set1_epi64(INT64_MAX);
    __mmask8 m2 = tt512_mask8(n - 16), m3 = tt512_mask8(n - 24);
    __m512i v0=LOAD512(x), v1=LOAD512(x+8);
    __m512i v2=_mm512_mask_loadu_epi64(inf, m2, x+16), v3=_mm512_mask_loadu_epi64(inf, m3, x+24);
    TT512_64_SORT32_CORE(v0, v1, v2, v3);
    STORE512(x, _mm512_shuffle_i64x2(v0, v0, 0xD8)); STORE512(x+8, _mm512_shuffle_i64x2(v2, v2, 0xD8));
    _mm512_mask_storeu_epi64(x+16, m2, _mm512_shuffle_i64x2(v1, v1, 0xD8)); _mm512_mask_storeu_epi64(x+24, m3, _mm512_shuffle_i64x2(v3, v3, 0xD8));
}

#define TT512_64_VMERGE8_REG(v0,v1,v2,v3,v4,v5,v6,v7) do { \
    MINMAX64_512(v0,v4); MINMAX64_512(v1,v5); MINMAX64_512(v2,v6); MINMAX64_512(v3,v7); \
    MINMAX64_512(v0,v2); MINMAX64_512(v1,v3); MINMAX64_512(v4,v6); MINMAX64_512(v5,v7); \
    MINMAX64_512(v0,v1); MINMAX64_512(v2,v3); MINMAX64_512(v4,v5); MINMAX64_512(v6,v7); \
} while (0)

#define TT512_64_SORT64_CORE(v0,v1,v2,v3,v4,v5,v6,v7) do { \
    MINMAX64_512(v0, v2); MINMAX64_512(v1, v3); MINMAX64_512(v4, v6); MINMAX64_512(v5, v7); \
    MINMAX64_512(v0, v4); MINMAX64_512(v1, v5); MINMAX64_512(v2, v6); MINMAX64_512(v3, v7); \
    MINMAX64_512(v0, v1); MINMAX64_512(v2, v3); MINMAX64_512(v4, v5); MINMAX64_512(v6, v7); \
    MINMAX64_512(v2, v4); MINMAX64_512(v3, v5); MINMAX64_512(v1, v4); MINMAX64_512(v3, v6); \
    MINMAX64_512(v1, v2); MINMAX64_512(v3, v4); MINMAX64_512(v5, v6); \
    v7 = _mm512_permutex_epi64(v7, 0xB1); MINMAX64_512(v0, v7); v5 = _mm512_permutex_epi64(v5, 0xB1); MINMAX64_512(v2, v5); \
    v3 = _mm512_permutex_epi64(v3, 0xB1); MINMAX64_512(v4, v3); v1 = _mm512_permutex_epi64(v1, 0xB1); MINMAX64_512(v6, v1); \
    MINMAX64_512(v0, v4); MINMAX64_512(v1, v5); MINMAX64_512(v2, v6); MINMAX64_512(v3, v7); \
    MINMAX64_512(v0, v2); MINMAX64_512(v1, v3); MINMAX64_512(v4, v6); MINMAX64_512(v5, v7); \
    SPLIT512_U64(v0, v2); SPLIT512_U64(v1, v3); SPLIT512_U64(v4, v6); SPLIT512_U64(v5, v7); \
    MINMAX64_512(v0, v2); MINMAX64_512(v1, v3); MINMAX64_512(v4, v6); MINMAX64_512(v5, v7); \
    v7 = _mm512_permutex_epi64(v7, 0x1B); MINMAX64_512(v0, v7); v6 = _mm512_permutex_epi64(v6, 0x1B); MINMAX64_512(v1, v6); \
    v3 = _mm512_permutex_epi64(v3, 0x1B); MINMAX64_512(v4, v3); v2 = _mm512_permutex_epi64(v2, 0x1B); MINMAX64_512(v5, v2); \
    MINMAX64_512(v0, v1); MINMAX64_512(v2, v3); MINMAX64_512(v4, v5); MINMAX64_512(v6, v7); \
    MINMAX64_512(v0, v4); MINMAX64_512(v1, v5); MINMAX64_512(v2, v6); MINMAX64_512(v3, v7); \
    SPLIT512_U64(v0, v4); SPLIT512_U64(v1, v5); SPLIT512_U64(v2, v6); SPLIT512_U64(v3, v7); \
    MINMAX64_512(v0, v4); MINMAX64_512(v1, v5); MINMAX64_512(v2, v6); MINMAX64_512(v3, v7); \
    SPLIT512_Q128_64(v0, v4); SPLIT512_Q128_64(v1, v5); SPLIT512_Q128_64(v2, v6); SPLIT512_Q128_64(v3, v7); \
    MINMAX64_512(v0, v4); MINMAX64_512(v1, v5); MINMAX64_512(v2, v6); MINMAX64_512(v3, v7); \
    v7 = tt512_rev8_i64(v7); MINMAX64_512(v0, v7); v6 = tt512_rev8_i64(v6); MINMAX64_512(v1, v6); \
    v5 = tt512_rev8_i64(v5); MINMAX64_512(v2, v5); v4 = tt512_rev8_i64(v4); MINMAX64_512(v3, v4); \
    MINMAX64_512(v0, v2); MINMAX64_512(v1, v3); MINMAX64_512(v4, v6); MINMAX64_512(v5, v7); \
    MINMAX64_512(v0, v1); MINMAX64_512(v2, v3); MINMAX64_512(v4, v5); MINMAX64_512(v6, v7); \
    SPLIT512_U64(v0, v1); SPLIT512_U64(v2, v3); SPLIT512_U64(v4, v5); SPLIT512_U64(v6, v7); \
    MINMAX64_512(v0, v1); MINMAX64_512(v2, v3); MINMAX64_512(v4, v5); MINMAX64_512(v6, v7); \
    SPLIT512_H256_64(v0, v1); SPLIT512_H256_64(v2, v3); SPLIT512_H256_64(v4, v5); SPLIT512_H256_64(v6, v7); \
    MINMAX64_512(v0, v1); MINMAX64_512(v2, v3); MINMAX64_512(v4, v5); MINMAX64_512(v6, v7); \
    SPLIT512_Q128_64(v0, v1); SPLIT512_Q128_64(v2, v3); SPLIT512_Q128_64(v4, v5); SPLIT512_Q128_64(v6, v7); \
    MINMAX64_512(v0, v1); MINMAX64_512(v2, v3); MINMAX64_512(v4, v5); MINMAX64_512(v6, v7); \
    SPLIT512_U64(v0, v1); SPLIT512_U64(v2, v3); SPLIT512_U64(v4, v5); SPLIT512_U64(v6, v7); \
} while (0)

TTSORT_NOINLINE static void tt512_64_sort_64(int64_t *x, int down) {
    const __m512i tt_fidx_dn = _mm512_setr_epi64(7,6,3,2,5,4,1,0);
    __m512i v0 = LOAD512(x + 0); __m512i v1 = LOAD512(x + 8); __m512i v2 = LOAD512(x + 16); __m512i v3 = LOAD512(x + 24);
    __m512i v4 = LOAD512(x + 32); __m512i v5 = LOAD512(x + 40); __m512i v6 = LOAD512(x + 48); __m512i v7 = LOAD512(x + 56);
    TT512_64_SORT64_CORE(v0, v1, v2, v3, v4, v5, v6, v7);
    if (!down) {
        STORE512(x + 0, _mm512_shuffle_i64x2(v0, v0, 0xD8)); STORE512(x + 8, _mm512_shuffle_i64x2(v1, v1, 0xD8));
        STORE512(x + 16, _mm512_shuffle_i64x2(v2, v2, 0xD8)); STORE512(x + 24, _mm512_shuffle_i64x2(v3, v3, 0xD8));
        STORE512(x + 32, _mm512_shuffle_i64x2(v4, v4, 0xD8)); STORE512(x + 40, _mm512_shuffle_i64x2(v5, v5, 0xD8));
        STORE512(x + 48, _mm512_shuffle_i64x2(v6, v6, 0xD8)); STORE512(x + 56, _mm512_shuffle_i64x2(v7, v7, 0xD8));
    } else {
        STORE512(x + 0, _mm512_permutexvar_epi64(tt_fidx_dn, v7)); STORE512(x + 8, _mm512_permutexvar_epi64(tt_fidx_dn, v6));
        STORE512(x + 16, _mm512_permutexvar_epi64(tt_fidx_dn, v5)); STORE512(x + 24, _mm512_permutexvar_epi64(tt_fidx_dn, v4));
        STORE512(x + 32, _mm512_permutexvar_epi64(tt_fidx_dn, v3)); STORE512(x + 40, _mm512_permutexvar_epi64(tt_fidx_dn, v2));
        STORE512(x + 48, _mm512_permutexvar_epi64(tt_fidx_dn, v1)); STORE512(x + 56, _mm512_permutexvar_epi64(tt_fidx_dn, v0));
    }
}

TTSORT_NOINLINE static void tt512_64_sort_32to64(int64_t *x, long long n) {
    __m512i inf = _mm512_set1_epi64(INT64_MAX);
    __mmask8 m4 = tt512_mask8(n - 32), m5 = tt512_mask8(n - 40);
    __mmask8 m6 = tt512_mask8(n - 48), m7 = tt512_mask8(n - 56);
    __m512i v0=LOAD512(x), v1=LOAD512(x+8), v2=LOAD512(x+16), v3=LOAD512(x+24);
    __m512i v4=_mm512_mask_loadu_epi64(inf, m4, x+32), v5=_mm512_mask_loadu_epi64(inf, m5, x+40);
    __m512i v6=_mm512_mask_loadu_epi64(inf, m6, x+48), v7=_mm512_mask_loadu_epi64(inf, m7, x+56);
    TT512_64_SORT64_CORE(v0, v1, v2, v3, v4, v5, v6, v7);
    STORE512(x, _mm512_shuffle_i64x2(v0, v0, 0xD8)); STORE512(x+8, _mm512_shuffle_i64x2(v1, v1, 0xD8));
    STORE512(x+16, _mm512_shuffle_i64x2(v2, v2, 0xD8)); STORE512(x+24, _mm512_shuffle_i64x2(v3, v3, 0xD8));
    _mm512_mask_storeu_epi64(x+32, m4, _mm512_shuffle_i64x2(v4, v4, 0xD8)); _mm512_mask_storeu_epi64(x+40, m5, _mm512_shuffle_i64x2(v5, v5, 0xD8));
    _mm512_mask_storeu_epi64(x+48, m6, _mm512_shuffle_i64x2(v6, v6, 0xD8)); _mm512_mask_storeu_epi64(x+56, m7, _mm512_shuffle_i64x2(v7, v7, 0xD8));
}

TTSORT_NOINLINE static void tt512_64_sort_128(int64_t *x, int down) {
    const __m512i tt_fidx_dn = _mm512_setr_epi64(7,6,3,2,5,4,1,0);
    __m512i v0 = LOAD512(x + 0); __m512i v1 = LOAD512(x + 8); __m512i v2 = LOAD512(x + 16); __m512i v3 = LOAD512(x + 24);
    __m512i v4 = LOAD512(x + 32); __m512i v5 = LOAD512(x + 40); __m512i v6 = LOAD512(x + 48); __m512i v7 = LOAD512(x + 56);
    __m512i v8 = LOAD512(x + 64); __m512i v9 = LOAD512(x + 72); __m512i v10 = LOAD512(x + 80); __m512i v11 = LOAD512(x + 88);
    __m512i v12 = LOAD512(x + 96); __m512i v13 = LOAD512(x + 104); __m512i v14 = LOAD512(x + 112); __m512i v15 = LOAD512(x + 120);
    MINMAX64_512(v0, v13); MINMAX64_512(v1, v12); MINMAX64_512(v2, v15); MINMAX64_512(v3, v14);
    MINMAX64_512(v4, v8); MINMAX64_512(v5, v6); MINMAX64_512(v7, v11); MINMAX64_512(v9, v10);
    MINMAX64_512(v0, v5); MINMAX64_512(v1, v7); MINMAX64_512(v2, v9); MINMAX64_512(v3, v4);
    MINMAX64_512(v6, v13); MINMAX64_512(v8, v14); MINMAX64_512(v10, v15); MINMAX64_512(v11, v12);
    MINMAX64_512(v0, v1); MINMAX64_512(v2, v3); MINMAX64_512(v4, v5); MINMAX64_512(v6, v8);
    MINMAX64_512(v7, v9); MINMAX64_512(v10, v11); MINMAX64_512(v12, v13); MINMAX64_512(v14, v15);
    MINMAX64_512(v0, v2); MINMAX64_512(v1, v3); MINMAX64_512(v4, v10); MINMAX64_512(v5, v11);
    MINMAX64_512(v6, v7); MINMAX64_512(v8, v9); MINMAX64_512(v12, v14); MINMAX64_512(v13, v15);
    MINMAX64_512(v1, v2); MINMAX64_512(v3, v12); MINMAX64_512(v4, v6); MINMAX64_512(v5, v7);
    MINMAX64_512(v8, v10); MINMAX64_512(v9, v11); MINMAX64_512(v13, v14); MINMAX64_512(v1, v4);
    MINMAX64_512(v2, v6); MINMAX64_512(v5, v8); MINMAX64_512(v7, v10); MINMAX64_512(v9, v13);
    MINMAX64_512(v11, v14); MINMAX64_512(v2, v4); MINMAX64_512(v3, v6); MINMAX64_512(v9, v12);
    MINMAX64_512(v11, v13); MINMAX64_512(v3, v5); MINMAX64_512(v6, v8); MINMAX64_512(v7, v9);
    MINMAX64_512(v10, v12); MINMAX64_512(v3, v4); MINMAX64_512(v5, v6); MINMAX64_512(v7, v8);
    MINMAX64_512(v9, v10); MINMAX64_512(v11, v12); MINMAX64_512(v6, v7); MINMAX64_512(v8, v9);
    v15 = _mm512_permutex_epi64(v15, 0xB1); MINMAX64_512(v0, v15); v13 = _mm512_permutex_epi64(v13, 0xB1); MINMAX64_512(v2, v13);
    v11 = _mm512_permutex_epi64(v11, 0xB1); MINMAX64_512(v4, v11); v9 = _mm512_permutex_epi64(v9, 0xB1); MINMAX64_512(v6, v9);
    v7 = _mm512_permutex_epi64(v7, 0xB1); MINMAX64_512(v8, v7); v5 = _mm512_permutex_epi64(v5, 0xB1); MINMAX64_512(v10, v5);
    v3 = _mm512_permutex_epi64(v3, 0xB1); MINMAX64_512(v12, v3); v1 = _mm512_permutex_epi64(v1, 0xB1); MINMAX64_512(v14, v1);
    MINMAX64_512(v0, v8); MINMAX64_512(v1, v9); MINMAX64_512(v2, v10); MINMAX64_512(v3, v11);
    MINMAX64_512(v4, v12); MINMAX64_512(v5, v13); MINMAX64_512(v6, v14); MINMAX64_512(v7, v15);
    MINMAX64_512(v0, v4); MINMAX64_512(v1, v5); MINMAX64_512(v2, v6); MINMAX64_512(v3, v7);
    MINMAX64_512(v8, v12); MINMAX64_512(v9, v13); MINMAX64_512(v10, v14); MINMAX64_512(v11, v15);
    MINMAX64_512(v0, v2); MINMAX64_512(v1, v3); MINMAX64_512(v4, v6); MINMAX64_512(v5, v7);
    MINMAX64_512(v8, v10); MINMAX64_512(v9, v11); MINMAX64_512(v12, v14); MINMAX64_512(v13, v15);
    SPLIT512_U64(v0, v8); SPLIT512_U64(v1, v9); SPLIT512_U64(v2, v10); SPLIT512_U64(v3, v11);
    SPLIT512_U64(v4, v12); SPLIT512_U64(v5, v13); SPLIT512_U64(v6, v14); SPLIT512_U64(v7, v15);
    MINMAX64_512(v0, v8); MINMAX64_512(v1, v9); MINMAX64_512(v2, v10); MINMAX64_512(v3, v11);
    MINMAX64_512(v4, v12); MINMAX64_512(v5, v13); MINMAX64_512(v6, v14); MINMAX64_512(v7, v15);
    v15 = _mm512_permutex_epi64(v15, 0x1B); MINMAX64_512(v0, v15); v14 = _mm512_permutex_epi64(v14, 0x1B); MINMAX64_512(v1, v14);
    v13 = _mm512_permutex_epi64(v13, 0x1B); MINMAX64_512(v2, v13); v12 = _mm512_permutex_epi64(v12, 0x1B); MINMAX64_512(v3, v12);
    v11 = _mm512_permutex_epi64(v11, 0x1B); MINMAX64_512(v4, v11); v10 = _mm512_permutex_epi64(v10, 0x1B); MINMAX64_512(v5, v10);
    v9 = _mm512_permutex_epi64(v9, 0x1B); MINMAX64_512(v6, v9); v8 = _mm512_permutex_epi64(v8, 0x1B); MINMAX64_512(v7, v8);
    MINMAX64_512(v0, v1); MINMAX64_512(v2, v3); MINMAX64_512(v4, v5); MINMAX64_512(v6, v7);
    MINMAX64_512(v8, v9); MINMAX64_512(v10, v11); MINMAX64_512(v12, v13); MINMAX64_512(v14, v15);
    SPLIT512_U64(v0, v1); SPLIT512_U64(v2, v3); SPLIT512_U64(v4, v5); SPLIT512_U64(v6, v7);
    SPLIT512_U64(v8, v9); SPLIT512_U64(v10, v11); SPLIT512_U64(v12, v13); SPLIT512_U64(v14, v15);
    MINMAX64_512(v0, v1); MINMAX64_512(v2, v3); MINMAX64_512(v4, v5); MINMAX64_512(v6, v7);
    MINMAX64_512(v8, v9); MINMAX64_512(v10, v11); MINMAX64_512(v12, v13); MINMAX64_512(v14, v15);
    MINMAX64_512(v0, v4); MINMAX64_512(v1, v5); MINMAX64_512(v2, v6); MINMAX64_512(v3, v7);
    MINMAX64_512(v8, v12); MINMAX64_512(v9, v13); MINMAX64_512(v10, v14); MINMAX64_512(v11, v15);
    MINMAX64_512(v0, v2); MINMAX64_512(v1, v3); MINMAX64_512(v4, v6); MINMAX64_512(v5, v7);
    MINMAX64_512(v8, v10); MINMAX64_512(v9, v11); MINMAX64_512(v12, v14); MINMAX64_512(v13, v15);
    SPLIT512_Q128_64(v0, v2); SPLIT512_Q128_64(v1, v3); SPLIT512_Q128_64(v4, v6); SPLIT512_Q128_64(v5, v7);
    SPLIT512_Q128_64(v8, v10); SPLIT512_Q128_64(v9, v11); SPLIT512_Q128_64(v12, v14); SPLIT512_Q128_64(v13, v15);
    MINMAX64_512(v0, v2); MINMAX64_512(v1, v3); MINMAX64_512(v4, v6); MINMAX64_512(v5, v7);
    MINMAX64_512(v8, v10); MINMAX64_512(v9, v11); MINMAX64_512(v12, v14); MINMAX64_512(v13, v15);
    v15 = tt512_rev8_i64(v15); MINMAX64_512(v0, v15); v14 = tt512_rev8_i64(v14); MINMAX64_512(v1, v14);
    v11 = tt512_rev8_i64(v11); MINMAX64_512(v4, v11); v10 = tt512_rev8_i64(v10); MINMAX64_512(v5, v10);
    v7 = tt512_rev8_i64(v7); MINMAX64_512(v8, v7); v6 = tt512_rev8_i64(v6); MINMAX64_512(v9, v6);
    v3 = tt512_rev8_i64(v3); MINMAX64_512(v12, v3); v2 = tt512_rev8_i64(v2); MINMAX64_512(v13, v2);
    MINMAX64_512(v0, v8); MINMAX64_512(v1, v9); MINMAX64_512(v2, v10); MINMAX64_512(v3, v11);
    MINMAX64_512(v4, v12); MINMAX64_512(v5, v13); MINMAX64_512(v6, v14); MINMAX64_512(v7, v15);
    SPLIT512_U64(v0, v2); SPLIT512_U64(v1, v3); SPLIT512_U64(v4, v6); SPLIT512_U64(v5, v7);
    SPLIT512_U64(v8, v10); SPLIT512_U64(v9, v11); SPLIT512_U64(v12, v14); SPLIT512_U64(v13, v15);
    MINMAX64_512(v0, v2); MINMAX64_512(v1, v3); MINMAX64_512(v4, v6); MINMAX64_512(v5, v7);
    MINMAX64_512(v8, v10); MINMAX64_512(v9, v11); MINMAX64_512(v12, v14); MINMAX64_512(v13, v15);
    MINMAX64_512(v0, v1); MINMAX64_512(v2, v3); MINMAX64_512(v4, v5); MINMAX64_512(v6, v7);
    MINMAX64_512(v8, v9); MINMAX64_512(v10, v11); MINMAX64_512(v12, v13); MINMAX64_512(v14, v15);
    MINMAX64_512(v0, v4); MINMAX64_512(v1, v5); MINMAX64_512(v2, v6); MINMAX64_512(v3, v7);
    MINMAX64_512(v8, v12); MINMAX64_512(v9, v13); MINMAX64_512(v10, v14); MINMAX64_512(v11, v15);
    SPLIT512_H256_64(v0, v4); SPLIT512_H256_64(v1, v5); SPLIT512_H256_64(v2, v6); SPLIT512_H256_64(v3, v7);
    SPLIT512_H256_64(v8, v12); SPLIT512_H256_64(v9, v13); SPLIT512_H256_64(v10, v14); SPLIT512_H256_64(v11, v15);
    MINMAX64_512(v0, v4); MINMAX64_512(v1, v5); MINMAX64_512(v2, v6); MINMAX64_512(v3, v7);
    MINMAX64_512(v8, v12); MINMAX64_512(v9, v13); MINMAX64_512(v10, v14); MINMAX64_512(v11, v15);
    SPLIT512_Q128_64(v0, v4); SPLIT512_Q128_64(v1, v5); SPLIT512_Q128_64(v2, v6); SPLIT512_Q128_64(v3, v7);
    SPLIT512_Q128_64(v8, v12); SPLIT512_Q128_64(v9, v13); SPLIT512_Q128_64(v10, v14); SPLIT512_Q128_64(v11, v15);
    MINMAX64_512(v0, v4); MINMAX64_512(v1, v5); MINMAX64_512(v2, v6); MINMAX64_512(v3, v7);
    MINMAX64_512(v8, v12); MINMAX64_512(v9, v13); MINMAX64_512(v10, v14); MINMAX64_512(v11, v15);
    SPLIT512_U64(v0, v4); SPLIT512_U64(v1, v5); SPLIT512_U64(v2, v6); SPLIT512_U64(v3, v7);
    SPLIT512_U64(v8, v12); SPLIT512_U64(v9, v13); SPLIT512_U64(v10, v14); SPLIT512_U64(v11, v15);
    if (!down) {
        STORE512(x + 0, _mm512_shuffle_i64x2(v0, v0, 0xD8)); STORE512(x + 8, _mm512_shuffle_i64x2(v1, v1, 0xD8));
        STORE512(x + 16, _mm512_shuffle_i64x2(v2, v2, 0xD8)); STORE512(x + 24, _mm512_shuffle_i64x2(v3, v3, 0xD8));
        STORE512(x + 32, _mm512_shuffle_i64x2(v8, v8, 0xD8)); STORE512(x + 40, _mm512_shuffle_i64x2(v9, v9, 0xD8));
        STORE512(x + 48, _mm512_shuffle_i64x2(v10, v10, 0xD8)); STORE512(x + 56, _mm512_shuffle_i64x2(v11, v11, 0xD8));
        STORE512(x + 64, _mm512_shuffle_i64x2(v4, v4, 0xD8)); STORE512(x + 72, _mm512_shuffle_i64x2(v5, v5, 0xD8));
        STORE512(x + 80, _mm512_shuffle_i64x2(v6, v6, 0xD8)); STORE512(x + 88, _mm512_shuffle_i64x2(v7, v7, 0xD8));
        STORE512(x + 96, _mm512_shuffle_i64x2(v12, v12, 0xD8)); STORE512(x + 104, _mm512_shuffle_i64x2(v13, v13, 0xD8));
        STORE512(x + 112, _mm512_shuffle_i64x2(v14, v14, 0xD8)); STORE512(x + 120, _mm512_shuffle_i64x2(v15, v15, 0xD8));
    } else {
        STORE512(x + 0, _mm512_permutexvar_epi64(tt_fidx_dn, v15)); STORE512(x + 8, _mm512_permutexvar_epi64(tt_fidx_dn, v14));
        STORE512(x + 16, _mm512_permutexvar_epi64(tt_fidx_dn, v13)); STORE512(x + 24, _mm512_permutexvar_epi64(tt_fidx_dn, v12));
        STORE512(x + 32, _mm512_permutexvar_epi64(tt_fidx_dn, v7)); STORE512(x + 40, _mm512_permutexvar_epi64(tt_fidx_dn, v6));
        STORE512(x + 48, _mm512_permutexvar_epi64(tt_fidx_dn, v5)); STORE512(x + 56, _mm512_permutexvar_epi64(tt_fidx_dn, v4));
        STORE512(x + 64, _mm512_permutexvar_epi64(tt_fidx_dn, v11)); STORE512(x + 72, _mm512_permutexvar_epi64(tt_fidx_dn, v10));
        STORE512(x + 80, _mm512_permutexvar_epi64(tt_fidx_dn, v9)); STORE512(x + 88, _mm512_permutexvar_epi64(tt_fidx_dn, v8));
        STORE512(x + 96, _mm512_permutexvar_epi64(tt_fidx_dn, v3)); STORE512(x + 104, _mm512_permutexvar_epi64(tt_fidx_dn, v2));
        STORE512(x + 112, _mm512_permutexvar_epi64(tt_fidx_dn, v1)); STORE512(x + 120, _mm512_permutexvar_epi64(tt_fidx_dn, v0));
    }
}

TTSORT_NOINLINE static void tt512_64_vtail_masked(int64_t *x, long long n) {
    __m512i inf = _mm512_set1_epi64(INT64_MAX);
    if (n <= 8) {
        __mmask8 m0 = tt512_mask8(n);
        __m512i v0 = _mm512_mask_loadu_epi64(inf, m0, x);
        _mm512_mask_storeu_epi64(x, m0, tt512_V_8_i64_reg(v0));
        return;
    }
    if (n <= 16) {
        __mmask8 m1 = tt512_mask8(n - 8);
        __m512i v0 = LOAD512(x), v1 = _mm512_mask_loadu_epi64(inf, m1, x + 8);
        MINMAX64_512(v0, v1);
        STORE512(x, tt512_V_8_i64_reg(v0));
        _mm512_mask_storeu_epi64(x + 8, m1, tt512_V_8_i64_reg(v1));
        return;
    }
    if (n <= 32) {
        __mmask8 m2 = tt512_mask8(n - 16), m3 = tt512_mask8(n - 24);
        __m512i v0 = LOAD512(x), v1 = LOAD512(x + 8);
        __m512i v2 = _mm512_mask_loadu_epi64(inf, m2, x + 16);
        __m512i v3 = _mm512_mask_loadu_epi64(inf, m3, x + 24);
        MINMAX64_512(v0, v2); MINMAX64_512(v1, v3);
        MINMAX64_512(v0, v1); MINMAX64_512(v2, v3);
        STORE512(x, tt512_V_8_i64_reg(v0)); STORE512(x + 8, tt512_V_8_i64_reg(v1));
        _mm512_mask_storeu_epi64(x + 16, m2, tt512_V_8_i64_reg(v2));
        _mm512_mask_storeu_epi64(x + 24, m3, tt512_V_8_i64_reg(v3));
        return;
    }
    if (n <= 64) {
        __mmask8 m4 = tt512_mask8(n - 32), m5 = tt512_mask8(n - 40);
        __mmask8 m6 = tt512_mask8(n - 48), m7 = tt512_mask8(n - 56);
        __m512i v0 = LOAD512(x),      v1 = LOAD512(x + 8);
        __m512i v2 = LOAD512(x + 16), v3 = LOAD512(x + 24);
        __m512i v4 = _mm512_mask_loadu_epi64(inf, m4, x + 32);
        __m512i v5 = _mm512_mask_loadu_epi64(inf, m5, x + 40);
        __m512i v6 = _mm512_mask_loadu_epi64(inf, m6, x + 48);
        __m512i v7 = _mm512_mask_loadu_epi64(inf, m7, x + 56);
        TT512_64_VMERGE8_REG(v0, v1, v2, v3, v4, v5, v6, v7);
        STORE512(x,      tt512_V_8_i64_reg(v0)); STORE512(x + 8,  tt512_V_8_i64_reg(v1));
        STORE512(x + 16, tt512_V_8_i64_reg(v2)); STORE512(x + 24, tt512_V_8_i64_reg(v3));
        _mm512_mask_storeu_epi64(x + 32, m4, tt512_V_8_i64_reg(v4));
        _mm512_mask_storeu_epi64(x + 40, m5, tt512_V_8_i64_reg(v5));
        _mm512_mask_storeu_epi64(x + 48, m6, tt512_V_8_i64_reg(v6));
        _mm512_mask_storeu_epi64(x + 56, m7, tt512_V_8_i64_reg(v7));
        return;
    }
    __mmask8 m8  = tt512_mask8(n - 64),  m9  = tt512_mask8(n - 72);
    __mmask8 m10 = tt512_mask8(n - 80),  m11 = tt512_mask8(n - 88);
    __mmask8 m12 = tt512_mask8(n - 96),  m13 = tt512_mask8(n - 104);
    __mmask8 m14 = tt512_mask8(n - 112), m15 = tt512_mask8(n - 120);
    __m512i a0 = LOAD512(x + 0),  a1 = LOAD512(x + 8),  a2 = LOAD512(x + 16), a3 = LOAD512(x + 24);
    __m512i a4 = LOAD512(x + 32), a5 = LOAD512(x + 40), a6 = LOAD512(x + 48), a7 = LOAD512(x + 56);
    __m512i b0 = _mm512_mask_loadu_epi64(inf, m8,  x + 64);
    __m512i b1 = _mm512_mask_loadu_epi64(inf, m9,  x + 72);
    __m512i b2 = _mm512_mask_loadu_epi64(inf, m10, x + 80);
    __m512i b3 = _mm512_mask_loadu_epi64(inf, m11, x + 88);
    __m512i b4 = _mm512_mask_loadu_epi64(inf, m12, x + 96);
    __m512i b5 = _mm512_mask_loadu_epi64(inf, m13, x + 104);
    __m512i b6 = _mm512_mask_loadu_epi64(inf, m14, x + 112);
    __m512i b7 = _mm512_mask_loadu_epi64(inf, m15, x + 120);
    MINMAX64_512(a0, b0); MINMAX64_512(a1, b1); MINMAX64_512(a2, b2); MINMAX64_512(a3, b3);
    MINMAX64_512(a4, b4); MINMAX64_512(a5, b5); MINMAX64_512(a6, b6); MINMAX64_512(a7, b7);
    TT512_64_VMERGE8_REG(a0, a1, a2, a3, a4, a5, a6, a7);
    STORE512(x + 0,  tt512_V_8_i64_reg(a0)); STORE512(x + 8,  tt512_V_8_i64_reg(a1));
    STORE512(x + 16, tt512_V_8_i64_reg(a2)); STORE512(x + 24, tt512_V_8_i64_reg(a3));
    STORE512(x + 32, tt512_V_8_i64_reg(a4)); STORE512(x + 40, tt512_V_8_i64_reg(a5));
    STORE512(x + 48, tt512_V_8_i64_reg(a6)); STORE512(x + 56, tt512_V_8_i64_reg(a7));
    TT512_64_VMERGE8_REG(b0, b1, b2, b3, b4, b5, b6, b7);
    _mm512_mask_storeu_epi64(x + 64,  m8,  tt512_V_8_i64_reg(b0));
    _mm512_mask_storeu_epi64(x + 72,  m9,  tt512_V_8_i64_reg(b1));
    _mm512_mask_storeu_epi64(x + 80,  m10, tt512_V_8_i64_reg(b2));
    _mm512_mask_storeu_epi64(x + 88,  m11, tt512_V_8_i64_reg(b3));
    _mm512_mask_storeu_epi64(x + 96,  m12, tt512_V_8_i64_reg(b4));
    _mm512_mask_storeu_epi64(x + 104, m13, tt512_V_8_i64_reg(b5));
    _mm512_mask_storeu_epi64(x + 112, m14, tt512_V_8_i64_reg(b6));
    _mm512_mask_storeu_epi64(x + 120, m15, tt512_V_8_i64_reg(b7));
}

TTSORT_NOINLINE static void tt512_64_merge_64to128(int64_t *x, long long n) {
    tt512_64_sort_64(x, 1);
    long long r = n - 64;
    if (r >= 32)      tt512_64_sort_32to64(x + 64, r);
    else if (r >= 16) tt512_64_sort_16to32(x + 64, r);
    else if (r >= 8)  tt512_64_sort_8to16(x + 64, r);
    else              ttsort_sort_small64(x + 64, r);
    tt512_64_vtail_masked(x, n);
}

#define TT512_64_TRANSPOSE_8X8_STORE_IP(dst, r0, r1, r2, r3, r4, r5, r6, r7, down) do { \
    __m512i tt_t0=_mm512_unpacklo_epi64(r0,r1), tt_t1=_mm512_unpackhi_epi64(r0,r1); \
    __m512i tt_t2=_mm512_unpacklo_epi64(r2,r3), tt_t3=_mm512_unpackhi_epi64(r2,r3); \
    __m512i tt_t4=_mm512_unpacklo_epi64(r4,r5), tt_t5=_mm512_unpackhi_epi64(r4,r5); \
    __m512i tt_t6=_mm512_unpacklo_epi64(r6,r7), tt_t7=_mm512_unpackhi_epi64(r6,r7); \
    __m512i tt_u0=_mm512_shuffle_i64x2(tt_t0,tt_t2,0x88), tt_u1=_mm512_shuffle_i64x2(tt_t1,tt_t3,0x88); \
    __m512i tt_u2=_mm512_shuffle_i64x2(tt_t0,tt_t2,0xDD), tt_u3=_mm512_shuffle_i64x2(tt_t1,tt_t3,0xDD); \
    __m512i tt_u4=_mm512_shuffle_i64x2(tt_t4,tt_t6,0x88), tt_u5=_mm512_shuffle_i64x2(tt_t5,tt_t7,0x88); \
    __m512i tt_u6=_mm512_shuffle_i64x2(tt_t4,tt_t6,0xDD), tt_u7=_mm512_shuffle_i64x2(tt_t5,tt_t7,0xDD); \
    r0=_mm512_shuffle_i64x2(tt_u0,tt_u4,0x88); r1=_mm512_shuffle_i64x2(tt_u1,tt_u5,0x88); \
    r2=_mm512_shuffle_i64x2(tt_u2,tt_u6,0x88); r3=_mm512_shuffle_i64x2(tt_u3,tt_u7,0x88); \
    r4=_mm512_shuffle_i64x2(tt_u0,tt_u4,0xDD); r5=_mm512_shuffle_i64x2(tt_u1,tt_u5,0xDD); \
    r6=_mm512_shuffle_i64x2(tt_u2,tt_u6,0xDD); r7=_mm512_shuffle_i64x2(tt_u3,tt_u7,0xDD); \
    if (!(down)) { \
        STORE512((dst)+0, r0);  STORE512((dst)+8, r1);  STORE512((dst)+16, r2); STORE512((dst)+24, r3); \
        STORE512((dst)+32, r4); STORE512((dst)+40, r5); STORE512((dst)+48, r6); STORE512((dst)+56, r7); \
    } else { \
        STORE512((dst)+0, tt512_rev8_i64(r0));  STORE512((dst)+8, tt512_rev8_i64(r1)); \
        STORE512((dst)+16, tt512_rev8_i64(r2)); STORE512((dst)+24, tt512_rev8_i64(r3)); \
        STORE512((dst)+32, tt512_rev8_i64(r4)); STORE512((dst)+40, tt512_rev8_i64(r5)); \
        STORE512((dst)+48, tt512_rev8_i64(r6)); STORE512((dst)+56, tt512_rev8_i64(r7)); \
    } \
} while (0)

#define TT512_64_TRANSPOSE_8X8_STORE_OUT(out, M_tot, rb, r0, r1, r2, r3, r4, r5, r6, r7, down) do { \
    __m512i tt_t0=_mm512_unpacklo_epi64(r0,r1), tt_t1=_mm512_unpackhi_epi64(r0,r1); \
    __m512i tt_t2=_mm512_unpacklo_epi64(r2,r3), tt_t3=_mm512_unpackhi_epi64(r2,r3); \
    __m512i tt_t4=_mm512_unpacklo_epi64(r4,r5), tt_t5=_mm512_unpackhi_epi64(r4,r5); \
    __m512i tt_t6=_mm512_unpacklo_epi64(r6,r7), tt_t7=_mm512_unpackhi_epi64(r6,r7); \
    __m512i tt_u0=_mm512_shuffle_i64x2(tt_t0,tt_t2,0x88), tt_u1=_mm512_shuffle_i64x2(tt_t1,tt_t3,0x88); \
    __m512i tt_u2=_mm512_shuffle_i64x2(tt_t0,tt_t2,0xDD), tt_u3=_mm512_shuffle_i64x2(tt_t1,tt_t3,0xDD); \
    __m512i tt_u4=_mm512_shuffle_i64x2(tt_t4,tt_t6,0x88), tt_u5=_mm512_shuffle_i64x2(tt_t5,tt_t7,0x88); \
    __m512i tt_u6=_mm512_shuffle_i64x2(tt_t4,tt_t6,0xDD), tt_u7=_mm512_shuffle_i64x2(tt_t5,tt_t7,0xDD); \
    r0=_mm512_shuffle_i64x2(tt_u0,tt_u4,0x88); r1=_mm512_shuffle_i64x2(tt_u1,tt_u5,0x88); \
    r2=_mm512_shuffle_i64x2(tt_u2,tt_u6,0x88); r3=_mm512_shuffle_i64x2(tt_u3,tt_u7,0x88); \
    r4=_mm512_shuffle_i64x2(tt_u0,tt_u4,0xDD); r5=_mm512_shuffle_i64x2(tt_u1,tt_u5,0xDD); \
    r6=_mm512_shuffle_i64x2(tt_u2,tt_u6,0xDD); r7=_mm512_shuffle_i64x2(tt_u3,tt_u7,0xDD); \
    if (!(down)) { \
        STORE512((out)+0*(M_tot)+(rb), r0); STORE512((out)+1*(M_tot)+(rb), r1); \
        STORE512((out)+2*(M_tot)+(rb), r2); STORE512((out)+3*(M_tot)+(rb), r3); \
        STORE512((out)+4*(M_tot)+(rb), r4); STORE512((out)+5*(M_tot)+(rb), r5); \
        STORE512((out)+6*(M_tot)+(rb), r6); STORE512((out)+7*(M_tot)+(rb), r7); \
    } else { \
        long long tt_dr = (M_tot) - 8 - (rb); \
        STORE512((out)+7*(M_tot)+tt_dr, tt512_rev8_i64(r0)); STORE512((out)+6*(M_tot)+tt_dr, tt512_rev8_i64(r1)); \
        STORE512((out)+5*(M_tot)+tt_dr, tt512_rev8_i64(r2)); STORE512((out)+4*(M_tot)+tt_dr, tt512_rev8_i64(r3)); \
        STORE512((out)+3*(M_tot)+tt_dr, tt512_rev8_i64(r4)); STORE512((out)+2*(M_tot)+tt_dr, tt512_rev8_i64(r5)); \
        STORE512((out)+1*(M_tot)+tt_dr, tt512_rev8_i64(r6)); STORE512((out)+0*(M_tot)+tt_dr, tt512_rev8_i64(r7)); \
    } \
} while (0)

#define TT512_64_VMERGE8_MM(MM, v0,v1,v2,v3,v4,v5,v6,v7) do { \
    MM(v0,v4); MM(v1,v5); MM(v2,v6); MM(v3,v7); \
    MM(v0,v2); MM(v1,v3); MM(v4,v6); MM(v5,v7); \
    MM(v0,v1); MM(v2,v3); MM(v4,v5); MM(v6,v7); \
} while (0)

#define TT512_64_DEF_R_1ST2(PFX, TY, MM, RN, LFN) \
TTSORT_NOINLINE static void PFX##_##RN##_1st2(TY *src, TY *dst, long long M) { \
    long long H = M >> 1, h = H * 8; \
    for (long long i = 0; i < (H >> 1); i++) { \
        long long o1 = i * 8, o2 = (H - 1 - i) * 8; \
        __m512i a0 = LOAD512(src + o1), b1 = LOAD512(src + h + o2); LFN(&a0, &b1); \
        __m512i b0 = LOAD512(src + o2), a1 = LOAD512(src + h + o1); LFN(&b0, &a1); \
        MM(a0, a1); MM(b0, b1); \
        STORE512(dst + o1, a0); STORE512(dst + h + o1, a1); \
        STORE512(dst + o2, b0); STORE512(dst + h + o2, b1); \
    } \
}
#define TT512_64_DEF_R_2ST4(PFX, TY, MM, RN, LFN) \
TTSORT_NOINLINE static void PFX##_##RN##_2st4(TY *src, TY *dst, long long M) { \
    long long Q = M >> 2, q = Q * 8; \
    for (long long i = 0; i < (Q >> 1); i++) { \
        long long o1 = i * 8, o2 = (Q - 1 - i) * 8; \
        __m512i a0 = LOAD512(src + 0*q + o1), b3 = LOAD512(src + 3*q + o2); LFN(&a0, &b3); \
        __m512i a1 = LOAD512(src + 1*q + o1), b2 = LOAD512(src + 2*q + o2); LFN(&a1, &b2); \
        __m512i b0 = LOAD512(src + 0*q + o2), a3 = LOAD512(src + 3*q + o1); LFN(&b0, &a3); \
        __m512i b1 = LOAD512(src + 1*q + o2), a2 = LOAD512(src + 2*q + o1); LFN(&b1, &a2); \
        MM(a0, a2); MM(a1, a3); MM(a0, a1); MM(a2, a3); \
        STORE512(dst + 0*q + o1, a0); STORE512(dst + 1*q + o1, a1); \
        STORE512(dst + 2*q + o1, a2); STORE512(dst + 3*q + o1, a3); \
        MM(b0, b2); MM(b1, b3); MM(b0, b1); MM(b2, b3); \
        STORE512(dst + 0*q + o2, b0); STORE512(dst + 1*q + o2, b1); \
        STORE512(dst + 2*q + o2, b2); STORE512(dst + 3*q + o2, b3); \
    } \
}
#define TT512_64_DEF_R_3ST8(PFX, TY, MM, RN, LFN) \
TTSORT_NOINLINE static void PFX##_##RN##_3st8(TY *src, TY *dst, long long M) { \
    long long P = M >> 3, p = P * 8; \
    for (long long i = 0; i < (P >> 1); i++) { \
        long long o1 = i * 8, o2 = (P - 1 - i) * 8; \
        __m512i a0 = LOAD512(src + 0*p + o1), b7 = LOAD512(src + 7*p + o2); LFN(&a0, &b7); \
        __m512i a1 = LOAD512(src + 1*p + o1), b6 = LOAD512(src + 6*p + o2); LFN(&a1, &b6); \
        __m512i a2 = LOAD512(src + 2*p + o1), b5 = LOAD512(src + 5*p + o2); LFN(&a2, &b5); \
        __m512i a3 = LOAD512(src + 3*p + o1), b4 = LOAD512(src + 4*p + o2); LFN(&a3, &b4); \
        __m512i b0 = LOAD512(src + 0*p + o2), a7 = LOAD512(src + 7*p + o1); LFN(&b0, &a7); \
        __m512i b1 = LOAD512(src + 1*p + o2), a6 = LOAD512(src + 6*p + o1); LFN(&b1, &a6); \
        __m512i b2 = LOAD512(src + 2*p + o2), a5 = LOAD512(src + 5*p + o1); LFN(&b2, &a5); \
        __m512i b3 = LOAD512(src + 3*p + o2), a4 = LOAD512(src + 4*p + o1); LFN(&b3, &a4); \
        TT512_64_VMERGE8_MM(MM, a0, a1, a2, a3, a4, a5, a6, a7); \
        STORE512(dst + 0*p + o1, a0); STORE512(dst + 1*p + o1, a1); \
        STORE512(dst + 2*p + o1, a2); STORE512(dst + 3*p + o1, a3); \
        STORE512(dst + 4*p + o1, a4); STORE512(dst + 5*p + o1, a5); \
        STORE512(dst + 6*p + o1, a6); STORE512(dst + 7*p + o1, a7); \
        TT512_64_VMERGE8_MM(MM, b0, b1, b2, b3, b4, b5, b6, b7); \
        STORE512(dst + 0*p + o2, b0); STORE512(dst + 1*p + o2, b1); \
        STORE512(dst + 2*p + o2, b2); STORE512(dst + 3*p + o2, b3); \
        STORE512(dst + 4*p + o2, b4); STORE512(dst + 5*p + o2, b5); \
        STORE512(dst + 6*p + o2, b6); STORE512(dst + 7*p + o2, b7); \
    } \
}

#define DEF_TT512_64_VPM(PFX, TY, MM) \
TTSORT_NOINLINE static void PFX##_vmerge8_transpose_ip(TY *x, int down) { \
    __m512i r0=LOAD512(x+0),  r1=LOAD512(x+8),  r2=LOAD512(x+16), r3=LOAD512(x+24); \
    __m512i r4=LOAD512(x+32), r5=LOAD512(x+40), r6=LOAD512(x+48), r7=LOAD512(x+56); \
    TT512_64_VMERGE8_MM(MM, r0, r1, r2, r3, r4, r5, r6, r7); \
    TT512_64_TRANSPOSE_8X8_STORE_IP(x, r0, r1, r2, r3, r4, r5, r6, r7, down); \
} \
TTSORT_NOINLINE static void PFX##_vmerge16_transpose_ip(TY *x, int down) { \
    __m512i a0=LOAD512(x+0),   a1=LOAD512(x+8),   a2=LOAD512(x+16),  a3=LOAD512(x+24); \
    __m512i a4=LOAD512(x+32),  a5=LOAD512(x+40),  a6=LOAD512(x+48),  a7=LOAD512(x+56); \
    __m512i b0=LOAD512(x+64),  b1=LOAD512(x+72),  b2=LOAD512(x+80),  b3=LOAD512(x+88); \
    __m512i b4=LOAD512(x+96),  b5=LOAD512(x+104), b6=LOAD512(x+112), b7=LOAD512(x+120); \
    MM(a0, b0); MM(a1, b1); MM(a2, b2); MM(a3, b3); \
    MM(a4, b4); MM(a5, b5); MM(a6, b6); MM(a7, b7); \
    TT512_64_VMERGE8_MM(MM, a0, a1, a2, a3, a4, a5, a6, a7); \
    TT512_64_TRANSPOSE_8X8_STORE_IP(x, a0, a1, a2, a3, a4, a5, a6, a7, down); \
    TT512_64_VMERGE8_MM(MM, b0, b1, b2, b3, b4, b5, b6, b7); \
    TT512_64_TRANSPOSE_8X8_STORE_IP(x + 64, b0, b1, b2, b3, b4, b5, b6, b7, down); \
} \
static void PFX##_vmerge_transpose_ip(TY *x, long long M, int down) { \
    if (M == 8)  { PFX##_vmerge8_transpose_ip(x, down); return; } \
    if (M == 16) { PFX##_vmerge16_transpose_ip(x, down); return; } \
    if (M == 32) { \
        for (int i = 0; i < 128; i += 8) { \
            __m512i a = LOAD512(x + i), b = LOAD512(x + 128 + i); \
            MM(a, b); \
            STORE512(x + i, a); STORE512(x + 128 + i, b); \
        } \
        PFX##_vmerge16_transpose_ip(x, down); \
        PFX##_vmerge16_transpose_ip(x + 128, down); \
        return; \
    } \
    if (M == 64) { \
        for (int i = 0; i < 128; i += 8) { \
            __m512i a0 = LOAD512(x + i),       a1 = LOAD512(x + 128 + i); \
            __m512i a2 = LOAD512(x + 256 + i), a3 = LOAD512(x + 384 + i); \
            MM(a0, a2); MM(a1, a3); MM(a0, a1); MM(a2, a3); \
            STORE512(x + i, a0);       STORE512(x + 128 + i, a1); \
            STORE512(x + 256 + i, a2); STORE512(x + 384 + i, a3); \
        } \
        for (int i = 0; i < 4; i++) PFX##_vmerge16_transpose_ip(x + 128 * i, down); \
        return; \
    } \
    if (M == 256) { \
        for (int i = 0; i < 128; i += 8) { \
            __m512i v0 = LOAD512(x + i),          v1 = LOAD512(x + 128 + i); \
            __m512i v2 = LOAD512(x + 256 + i),    v3 = LOAD512(x + 384 + i); \
            __m512i v4 = LOAD512(x + 512 + i),    v5 = LOAD512(x + 640 + i); \
            __m512i v6 = LOAD512(x + 768 + i),    v7 = LOAD512(x + 896 + i); \
            __m512i v8 = LOAD512(x + 1024 + i),   v9 = LOAD512(x + 1152 + i); \
            __m512i v10 = LOAD512(x + 1280 + i),  v11 = LOAD512(x + 1408 + i); \
            __m512i v12 = LOAD512(x + 1536 + i),  v13 = LOAD512(x + 1664 + i); \
            __m512i v14 = LOAD512(x + 1792 + i),  v15 = LOAD512(x + 1920 + i); \
            MM(v0, v8);  MM(v1, v9);  MM(v2, v10); MM(v3, v11); \
            MM(v4, v12); MM(v5, v13); MM(v6, v14); MM(v7, v15); \
            MM(v0, v4);  MM(v1, v5);  MM(v2, v6);  MM(v3, v7); \
            MM(v8, v12); MM(v9, v13); MM(v10, v14); MM(v11, v15); \
            MM(v0, v2);  MM(v1, v3);  MM(v4, v6);  MM(v5, v7); \
            MM(v8, v10); MM(v9, v11); MM(v12, v14); MM(v13, v15); \
            MM(v0, v1);  MM(v2, v3);  MM(v4, v5);  MM(v6, v7); \
            MM(v8, v9);  MM(v10, v11); MM(v12, v13); MM(v14, v15); \
            STORE512(x + i, v0);         STORE512(x + 128 + i, v1); \
            STORE512(x + 256 + i, v2);   STORE512(x + 384 + i, v3); \
            STORE512(x + 512 + i, v4);   STORE512(x + 640 + i, v5); \
            STORE512(x + 768 + i, v6);   STORE512(x + 896 + i, v7); \
            STORE512(x + 1024 + i, v8);  STORE512(x + 1152 + i, v9); \
            STORE512(x + 1280 + i, v10); STORE512(x + 1408 + i, v11); \
            STORE512(x + 1536 + i, v12); STORE512(x + 1664 + i, v13); \
            STORE512(x + 1792 + i, v14); STORE512(x + 1920 + i, v15); \
        } \
        for (int i = 0; i < 16; i++) PFX##_vmerge16_transpose_ip(x + 128 * i, down); \
        return; \
    } \
    if (M >= 1024) { \
        long long Q = M >> 2, q = Q * 8; \
        for (long long i = 0; i < q; i += 8) { \
            __m512i a0 = LOAD512(x + i),         a1 = LOAD512(x + q + i); \
            __m512i a2 = LOAD512(x + 2 * q + i), a3 = LOAD512(x + 3 * q + i); \
            MM(a0, a2); MM(a1, a3); MM(a0, a1); MM(a2, a3); \
            STORE512(x + i, a0);         STORE512(x + q + i, a1); \
            STORE512(x + 2 * q + i, a2); STORE512(x + 3 * q + i, a3); \
        } \
        for (int i = 0; i < 4; i++) PFX##_vmerge_transpose_ip(x + q * i, Q, down); \
        return; \
    } \
    long long P = M >> 3, p = P * 8; \
    for (long long i = 0; i < p; i += 8) { \
        __m512i x0 = LOAD512(x + i),         x1 = LOAD512(x + p + i); \
        __m512i x2 = LOAD512(x + 2 * p + i), x3 = LOAD512(x + 3 * p + i); \
        __m512i x4 = LOAD512(x + 4 * p + i), x5 = LOAD512(x + 5 * p + i); \
        __m512i x6 = LOAD512(x + 6 * p + i), x7 = LOAD512(x + 7 * p + i); \
        TT512_64_VMERGE8_MM(MM, x0, x1, x2, x3, x4, x5, x6, x7); \
        STORE512(x + i, x0);         STORE512(x + p + i, x1); \
        STORE512(x + 2 * p + i, x2); STORE512(x + 3 * p + i, x3); \
        STORE512(x + 4 * p + i, x4); STORE512(x + 5 * p + i, x5); \
        STORE512(x + 6 * p + i, x6); STORE512(x + 7 * p + i, x7); \
    } \
    for (int i = 0; i < 8; i++) PFX##_vmerge_transpose_ip(x + p * i, P, down); \
} \
TTSORT_NOINLINE static void PFX##_vmerge16_transpose_out(const TY *src, TY *out, \
                                                         long long M_tot, long long rb, int down) { \
    __m512i a0=LOAD512(src+0),   a1=LOAD512(src+8),   a2=LOAD512(src+16),  a3=LOAD512(src+24); \
    __m512i a4=LOAD512(src+32),  a5=LOAD512(src+40),  a6=LOAD512(src+48),  a7=LOAD512(src+56); \
    __m512i b0=LOAD512(src+64),  b1=LOAD512(src+72),  b2=LOAD512(src+80),  b3=LOAD512(src+88); \
    __m512i b4=LOAD512(src+96),  b5=LOAD512(src+104), b6=LOAD512(src+112), b7=LOAD512(src+120); \
    MM(a0, b0); MM(a1, b1); MM(a2, b2); MM(a3, b3); \
    MM(a4, b4); MM(a5, b5); MM(a6, b6); MM(a7, b7); \
    TT512_64_VMERGE8_MM(MM, a0, a1, a2, a3, a4, a5, a6, a7); \
    TT512_64_TRANSPOSE_8X8_STORE_OUT(out, M_tot, rb, a0, a1, a2, a3, a4, a5, a6, a7, down); \
    TT512_64_VMERGE8_MM(MM, b0, b1, b2, b3, b4, b5, b6, b7); \
    TT512_64_TRANSPOSE_8X8_STORE_OUT(out, M_tot, rb + 8, b0, b1, b2, b3, b4, b5, b6, b7, down); \
} \
static void PFX##_vmerge_transpose_out(TY *tmp, TY *out, long long M, \
                                       long long M_tot, long long rb, int down) { \
    if (M == 16) { PFX##_vmerge16_transpose_out(tmp, out, M_tot, rb, down); return; } \
    if (M == 32) { \
        for (int i = 0; i < 128; i += 8) { \
            __m512i a = LOAD512(tmp + i), b = LOAD512(tmp + 128 + i); \
            MM(a, b); \
            STORE512(tmp + i, a); STORE512(tmp + 128 + i, b); \
        } \
        PFX##_vmerge16_transpose_out(tmp, out, M_tot, rb, down); \
        PFX##_vmerge16_transpose_out(tmp + 128, out, M_tot, rb + 16, down); \
        return; \
    } \
    if (M == 64) { \
        for (int i = 0; i < 128; i += 8) { \
            __m512i a0 = LOAD512(tmp + i),       a1 = LOAD512(tmp + 128 + i); \
            __m512i a2 = LOAD512(tmp + 256 + i), a3 = LOAD512(tmp + 384 + i); \
            MM(a0, a2); MM(a1, a3); MM(a0, a1); MM(a2, a3); \
            STORE512(tmp + i, a0);       STORE512(tmp + 128 + i, a1); \
            STORE512(tmp + 256 + i, a2); STORE512(tmp + 384 + i, a3); \
        } \
        for (int i = 0; i < 4; i++) \
            PFX##_vmerge16_transpose_out(tmp + 128 * i, out, M_tot, rb + 16 * i, down); \
        return; \
    } \
    if (M == 256) { \
        for (int i = 0; i < 128; i += 8) { \
            __m512i v0 = LOAD512(tmp + i),          v1 = LOAD512(tmp + 128 + i); \
            __m512i v2 = LOAD512(tmp + 256 + i),    v3 = LOAD512(tmp + 384 + i); \
            __m512i v4 = LOAD512(tmp + 512 + i),    v5 = LOAD512(tmp + 640 + i); \
            __m512i v6 = LOAD512(tmp + 768 + i),    v7 = LOAD512(tmp + 896 + i); \
            __m512i v8 = LOAD512(tmp + 1024 + i),   v9 = LOAD512(tmp + 1152 + i); \
            __m512i v10 = LOAD512(tmp + 1280 + i),  v11 = LOAD512(tmp + 1408 + i); \
            __m512i v12 = LOAD512(tmp + 1536 + i),  v13 = LOAD512(tmp + 1664 + i); \
            __m512i v14 = LOAD512(tmp + 1792 + i),  v15 = LOAD512(tmp + 1920 + i); \
            MM(v0, v8);  MM(v1, v9);  MM(v2, v10); MM(v3, v11); \
            MM(v4, v12); MM(v5, v13); MM(v6, v14); MM(v7, v15); \
            MM(v0, v4);  MM(v1, v5);  MM(v2, v6);  MM(v3, v7); \
            MM(v8, v12); MM(v9, v13); MM(v10, v14); MM(v11, v15); \
            MM(v0, v2);  MM(v1, v3);  MM(v4, v6);  MM(v5, v7); \
            MM(v8, v10); MM(v9, v11); MM(v12, v14); MM(v13, v15); \
            MM(v0, v1);  MM(v2, v3);  MM(v4, v5);  MM(v6, v7); \
            MM(v8, v9);  MM(v10, v11); MM(v12, v13); MM(v14, v15); \
            STORE512(tmp + i, v0);         STORE512(tmp + 128 + i, v1); \
            STORE512(tmp + 256 + i, v2);   STORE512(tmp + 384 + i, v3); \
            STORE512(tmp + 512 + i, v4);   STORE512(tmp + 640 + i, v5); \
            STORE512(tmp + 768 + i, v6);   STORE512(tmp + 896 + i, v7); \
            STORE512(tmp + 1024 + i, v8);  STORE512(tmp + 1152 + i, v9); \
            STORE512(tmp + 1280 + i, v10); STORE512(tmp + 1408 + i, v11); \
            STORE512(tmp + 1536 + i, v12); STORE512(tmp + 1664 + i, v13); \
            STORE512(tmp + 1792 + i, v14); STORE512(tmp + 1920 + i, v15); \
        } \
        for (int i = 0; i < 16; i++) \
            PFX##_vmerge16_transpose_out(tmp + 128 * i, out, M_tot, rb + 16 * i, down); \
        return; \
    } \
    long long P = M >> 3, p = P * 8; \
    for (long long i = 0; i < p; i += 8) { \
        __m512i x0 = LOAD512(tmp + i),         x1 = LOAD512(tmp + p + i); \
        __m512i x2 = LOAD512(tmp + 2 * p + i), x3 = LOAD512(tmp + 3 * p + i); \
        __m512i x4 = LOAD512(tmp + 4 * p + i), x5 = LOAD512(tmp + 5 * p + i); \
        __m512i x6 = LOAD512(tmp + 6 * p + i), x7 = LOAD512(tmp + 7 * p + i); \
        TT512_64_VMERGE8_MM(MM, x0, x1, x2, x3, x4, x5, x6, x7); \
        STORE512(tmp + i, x0);         STORE512(tmp + p + i, x1); \
        STORE512(tmp + 2 * p + i, x2); STORE512(tmp + 3 * p + i, x3); \
        STORE512(tmp + 4 * p + i, x4); STORE512(tmp + 5 * p + i, x5); \
        STORE512(tmp + 6 * p + i, x6); STORE512(tmp + 7 * p + i, x7); \
    } \
    for (int i = 0; i < 8; i++) \
        PFX##_vmerge_transpose_out(tmp + p * i, out, P, M_tot, rb + P * i, down); \
} \
TTSORT_NOINLINE static void PFX##_vpm_finish(TY *x, TY *tmp, long long M, int down) { \
    TY *dst = tmp ? tmp : x; \
    PFX##_vpm_vsort(x, M); \
    if (M == 16) { \
        for (int k = 0; k < 8; k++) { \
            __m512i vk = LOAD512(x + 8*k), vm = LOAD512(x + 8*(15 - k)); \
            PFX##_lane_r1(&vk, &vm); \
            STORE512(x + 8*k, vk); STORE512(x + 8*(15 - k), vm); \
        } \
        PFX##_vmerge_16(x); \
        for (int k = 0; k < 8; k++) { \
            __m512i vk = LOAD512(x + 8*k), vm = LOAD512(x + 8*(15 - k)); \
            PFX##_lane_r2(&vk, &vm); \
            STORE512(x + 8*k, vk); STORE512(x + 8*(15 - k), vm); \
        } \
        PFX##_vmerge_16(x); \
        for (int k = 0; k < 8; k++) { \
            __m512i vk = LOAD512(x + 8*k), vm = LOAD512(x + 8*(15 - k)); \
            PFX##_lane_r4(&vk, &vm); \
            STORE512(dst + 8*k, vk); STORE512(dst + 8*(15 - k), vm); \
        } \
        if (tmp) PFX##_vmerge16_transpose_out(tmp, x, 16, 0, down); \
        else     PFX##_vmerge16_transpose_ip(x, down); \
    } else if (M == 32 || M == 512) { \
        long long H = M >> 1, h = H * 8; \
        PFX##_r1_1st2(x, x, M); PFX##_vmerge_up(x, H); PFX##_vmerge_up(x + h, H); \
        PFX##_r2_1st2(x, x, M); PFX##_vmerge_up(x, H); PFX##_vmerge_up(x + h, H); \
        PFX##_r4_1st2(x, dst, M); \
        if (tmp) { \
            PFX##_vmerge_transpose_out(tmp, x, H, M, 0, down); \
            PFX##_vmerge_transpose_out(tmp + h, x, H, M, H, down); \
        } else { \
            PFX##_vmerge_transpose_ip(x, H, down); \
            PFX##_vmerge_transpose_ip(x + h, H, down); \
        } \
    } else if (M == 128 || M == 2048) { \
        long long P = M >> 3, p = P * 8; \
        PFX##_r1_3st8(x, x, M); for (int i = 0; i < 8; i++) PFX##_vmerge_up(x + p * i, P); \
        PFX##_r2_3st8(x, x, M); for (int i = 0; i < 8; i++) PFX##_vmerge_up(x + p * i, P); \
        PFX##_r4_3st8(x, dst, M); \
        if (tmp) { for (int i = 0; i < 8; i++) PFX##_vmerge_transpose_out(tmp + p * i, x, P, M, P * i, down); } \
        else     { for (int i = 0; i < 8; i++) PFX##_vmerge_transpose_ip(x + p * i, P, down); } \
    } else { \
        long long Q = M >> 2, q = Q * 8; \
        PFX##_r1_2st4(x, x, M); for (int i = 0; i < 4; i++) PFX##_vmerge_up(x + q * i, Q); \
        PFX##_r2_2st4(x, x, M); for (int i = 0; i < 4; i++) PFX##_vmerge_up(x + q * i, Q); \
        PFX##_r4_2st4(x, dst, M); \
        if (tmp) { for (int i = 0; i < 4; i++) PFX##_vmerge_transpose_out(tmp + q * i, x, Q, M, Q * i, down); } \
        else     { for (int i = 0; i < 4; i++) PFX##_vmerge_transpose_ip(x + q * i, Q, down); } \
    } \
    if (!tmp) tt512_permute_64B_inplace((unsigned char *)x, M, 3, down); \
}

TT512_64_DEF_R_1ST2(tt512_64,  int64_t,  MINMAX64_512,  r1, tt512_64_lane_r1)
TT512_64_DEF_R_1ST2(tt512_64,  int64_t,  MINMAX64_512,  r2, tt512_64_lane_r2)
TT512_64_DEF_R_1ST2(tt512_64,  int64_t,  MINMAX64_512,  r4, tt512_64_lane_r4)
TT512_64_DEF_R_2ST4(tt512_64,  int64_t,  MINMAX64_512,  r1, tt512_64_lane_r1)
TT512_64_DEF_R_2ST4(tt512_64,  int64_t,  MINMAX64_512,  r2, tt512_64_lane_r2)
TT512_64_DEF_R_2ST4(tt512_64,  int64_t,  MINMAX64_512,  r4, tt512_64_lane_r4)
TT512_64_DEF_R_3ST8(tt512_64,  int64_t,  MINMAX64_512,  r1, tt512_64_lane_r1)
TT512_64_DEF_R_3ST8(tt512_64,  int64_t,  MINMAX64_512,  r2, tt512_64_lane_r2)
TT512_64_DEF_R_3ST8(tt512_64,  int64_t,  MINMAX64_512,  r4, tt512_64_lane_r4)
TT512_64_DEF_R_1ST2(tt512_u64, uint64_t, MINMAX64U_512, r1, tt512_u64_lane_r1)
TT512_64_DEF_R_1ST2(tt512_u64, uint64_t, MINMAX64U_512, r2, tt512_u64_lane_r2)
TT512_64_DEF_R_1ST2(tt512_u64, uint64_t, MINMAX64U_512, r4, tt512_u64_lane_r4)
TT512_64_DEF_R_2ST4(tt512_u64, uint64_t, MINMAX64U_512, r1, tt512_u64_lane_r1)
TT512_64_DEF_R_2ST4(tt512_u64, uint64_t, MINMAX64U_512, r2, tt512_u64_lane_r2)
TT512_64_DEF_R_2ST4(tt512_u64, uint64_t, MINMAX64U_512, r4, tt512_u64_lane_r4)
TT512_64_DEF_R_3ST8(tt512_u64, uint64_t, MINMAX64U_512, r1, tt512_u64_lane_r1)
TT512_64_DEF_R_3ST8(tt512_u64, uint64_t, MINMAX64U_512, r2, tt512_u64_lane_r2)
TT512_64_DEF_R_3ST8(tt512_u64, uint64_t, MINMAX64U_512, r4, tt512_u64_lane_r4)
DEF_TT512_64_VPM(tt512_64,  int64_t,  MINMAX64_512)
DEF_TT512_64_VPM(tt512_u64, uint64_t, MINMAX64U_512)
#undef TT512_64_DEF_R_1ST2
#undef TT512_64_DEF_R_2ST4
#undef TT512_64_DEF_R_3ST8
#undef DEF_TT512_64_VPM
#undef TT512_64_VMERGE8_MM

#if TTSORT_MAX_STACK_BYTES >= 8192
#define TT512_64_DEF_R_3W32(RN, LFN) \
TTSORT_NOINLINE static void tt512_64_##RN##_3w32(int64_t *src, int64_t *dst) { \
    for (int i = 0; i < 16; i++) { \
        long long o1 = i * 8, o2 = (31 - i) * 8; \
        __m512i a0 = LOAD512(src + o1),       b2 = LOAD512(src + 512 + o2); LFN(&a0, &b2); \
        __m512i b0 = LOAD512(src + o2),       a2 = LOAD512(src + 512 + o1); LFN(&b0, &a2); \
        __m512i a1 = LOAD512(src + 256 + o1), b1 = LOAD512(src + 256 + o2); LFN(&a1, &b1); \
        MINMAX64_512(a0, a1); MINMAX64_512(a1, a2); MINMAX64_512(a0, a1); \
        STORE512(dst + o1, a0); STORE512(dst + 256 + o1, a1); STORE512(dst + 512 + o1, a2); \
        MINMAX64_512(b0, b1); MINMAX64_512(b1, b2); MINMAX64_512(b0, b1); \
        STORE512(dst + o2, b0); STORE512(dst + 256 + o2, b1); STORE512(dst + 512 + o2, b2); \
    } \
}
TT512_64_DEF_R_3W32(r1, tt512_64_lane_r1)
TT512_64_DEF_R_3W32(r2, tt512_64_lane_r2)
TT512_64_DEF_R_3W32(r4, tt512_64_lane_r4)
#undef TT512_64_DEF_R_3W32

TTSORT_NOINLINE static void tt512_64_vpm_finish_96(int64_t *x) {
    TTSORT_ALIGN64 int64_t tmp[768];
    tt512_64_vpm_vsort_48(x);
    for (int i = 0; i < 24; i++) {
        __m512i a = LOAD512(x + 8 * i), b = LOAD512(x + 8 * (47 - i));
        STORE512(x + 8 * i, b); STORE512(x + 8 * (47 - i), a);
    }
    tt512_64_vpm_vsort_48(x + 384);
    for (int i = 0; i < 256; i += 8) {
        __m512i a = LOAD512(x + i), b = LOAD512(x + 256 + i), c = LOAD512(x + 512 + i);
        MINMAX64_512(a, b); MINMAX64_512(b, c); MINMAX64_512(a, b);
        STORE512(x + i, a); STORE512(x + 256 + i, b); STORE512(x + 512 + i, c);
    }
    tt512_64_vmerge_up(x, 32); tt512_64_vmerge_up(x + 256, 32); tt512_64_vmerge_up(x + 512, 32);
    tt512_64_r1_3w32(x, x);
    tt512_64_vmerge_up(x, 32); tt512_64_vmerge_up(x + 256, 32); tt512_64_vmerge_up(x + 512, 32);
    tt512_64_r2_3w32(x, x);
    tt512_64_vmerge_up(x, 32); tt512_64_vmerge_up(x + 256, 32); tt512_64_vmerge_up(x + 512, 32);
    tt512_64_r4_3w32(x, tmp);
    tt512_64_vmerge_transpose_out(tmp,       x, 32, 96,  0, 0);
    tt512_64_vmerge_transpose_out(tmp + 256, x, 32, 96, 32, 0);
    tt512_64_vmerge_transpose_out(tmp + 512, x, 32, 96, 64, 0);
    ttsort_secure_zero(tmp, sizeof tmp);
}
#endif

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void tt512_64_vpm_leaf_small(int64_t *x, long long n, int down) {
    TTSORT_ALIGN64 int64_t tmp[512];
    tt512_64_vpm_finish(x, tmp, n >> 3, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
TTSORT_NOINLINE static void tt512_u64_vpm_leaf_small(uint64_t *x, long long n, int down) {
    TTSORT_ALIGN64 uint64_t tmp[512];
    tt512_u64_vpm_finish(x, tmp, n >> 3, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void tt512_64_vpm_leaf_l1(int64_t *x, long long n, int down) {
    TTSORT_ALIGN64 int64_t tmp[4096];
    tt512_64_vpm_finish(x, tmp, n >> 3, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
TTSORT_NOINLINE static void tt512_u64_vpm_leaf_l1(uint64_t *x, long long n, int down) {
    TTSORT_ALIGN64 uint64_t tmp[4096];
    tt512_u64_vpm_finish(x, tmp, n >> 3, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif

static void tt512_u64_vpm_sort(uint64_t *x, long long n, int down) {
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n <= 512)  { tt512_u64_vpm_leaf_small(x, n, down); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 4096) { tt512_u64_vpm_leaf_l1(x, n, down); return; }
#endif
    tt512_u64_vpm_finish(x, NULL, n >> 3, down);
}

TTSORT_NOINLINE static void tt512_64_V_16(int64_t *x, int down) {
    __m512i v0 = LOAD512(x), v1 = LOAD512(x + 8);
    if (!down) {
        MINMAX64_512(v0, v1);
        STORE512(x, tt512_V_8_i64_reg(v0)); STORE512(x + 8, tt512_V_8_i64_reg(v1));
    } else {
        MINMAX64_512(v1, v0);
        STORE512(x, tt512_rev8_i64(tt512_V_8_i64_reg(v0)));
        STORE512(x + 8, tt512_rev8_i64(tt512_V_8_i64_reg(v1)));
    }
}

TTSORT_NOINLINE static void tt512_64_V_32(int64_t *x, int down) {
    __m512i v0=LOAD512(x), v1=LOAD512(x+8), v2=LOAD512(x+16), v3=LOAD512(x+24);
    if (!down) {
        MINMAX64_512(v0, v2); MINMAX64_512(v1, v3); MINMAX64_512(v0, v1); MINMAX64_512(v2, v3);
        STORE512(x, tt512_V_8_i64_reg(v0)); STORE512(x+8, tt512_V_8_i64_reg(v1));
        STORE512(x+16, tt512_V_8_i64_reg(v2)); STORE512(x+24, tt512_V_8_i64_reg(v3));
    } else {
        MINMAX64_512(v2, v0); MINMAX64_512(v3, v1); MINMAX64_512(v1, v0); MINMAX64_512(v3, v2);
        STORE512(x, tt512_rev8_i64(tt512_V_8_i64_reg(v0))); STORE512(x+8, tt512_rev8_i64(tt512_V_8_i64_reg(v1)));
        STORE512(x+16, tt512_rev8_i64(tt512_V_8_i64_reg(v2))); STORE512(x+24, tt512_rev8_i64(tt512_V_8_i64_reg(v3)));
    }
}

TTSORT_NOINLINE static void tt512_64_V_64(int64_t *x, int down) {
    __m512i v0=LOAD512(x), v1=LOAD512(x+8), v2=LOAD512(x+16), v3=LOAD512(x+24);
    __m512i v4=LOAD512(x+32), v5=LOAD512(x+40), v6=LOAD512(x+48), v7=LOAD512(x+56);
    if (!down) {
        TT512_64_VMERGE8_REG(v0,v1,v2,v3,v4,v5,v6,v7);
        STORE512(x, tt512_V_8_i64_reg(v0)); STORE512(x+8, tt512_V_8_i64_reg(v1));
        STORE512(x+16, tt512_V_8_i64_reg(v2)); STORE512(x+24, tt512_V_8_i64_reg(v3));
        STORE512(x+32, tt512_V_8_i64_reg(v4)); STORE512(x+40, tt512_V_8_i64_reg(v5));
        STORE512(x+48, tt512_V_8_i64_reg(v6)); STORE512(x+56, tt512_V_8_i64_reg(v7));
    } else {
        MINMAX64_512(v4,v0); MINMAX64_512(v5,v1); MINMAX64_512(v6,v2); MINMAX64_512(v7,v3);
        MINMAX64_512(v2,v0); MINMAX64_512(v3,v1); MINMAX64_512(v6,v4); MINMAX64_512(v7,v5);
        MINMAX64_512(v1,v0); MINMAX64_512(v3,v2); MINMAX64_512(v5,v4); MINMAX64_512(v7,v6);
        STORE512(x, tt512_rev8_i64(tt512_V_8_i64_reg(v0))); STORE512(x+8, tt512_rev8_i64(tt512_V_8_i64_reg(v1)));
        STORE512(x+16, tt512_rev8_i64(tt512_V_8_i64_reg(v2))); STORE512(x+24, tt512_rev8_i64(tt512_V_8_i64_reg(v3)));
        STORE512(x+32, tt512_rev8_i64(tt512_V_8_i64_reg(v4))); STORE512(x+40, tt512_rev8_i64(tt512_V_8_i64_reg(v5)));
        STORE512(x+48, tt512_rev8_i64(tt512_V_8_i64_reg(v6))); STORE512(x+56, tt512_rev8_i64(tt512_V_8_i64_reg(v7)));
    }
}

TTSORT_NOINLINE static void tt512_64_V_pow2(int64_t *x, long long n, int down) {
    if (n <= 1) return;
    if (n == 2) { if (!down) SCALAR_MINMAX64(x[0], x[1]); else SCALAR_MINMAX64(x[1], x[0]); return; }
    if (n == 4) {
        int64_t a=x[0], b=x[1], c=x[2], d=x[3];
        if (!down) { SCALAR_MINMAX64(a,c); SCALAR_MINMAX64(b,d); SCALAR_MINMAX64(a,b); SCALAR_MINMAX64(c,d); }
        else       { SCALAR_MINMAX64(c,a); SCALAR_MINMAX64(d,b); SCALAR_MINMAX64(b,a); SCALAR_MINMAX64(d,c); }
        x[0]=a; x[1]=b; x[2]=c; x[3]=d; return;
    }
    if (n == 8)   { __m512i v = tt512_V_8_i64_reg(LOAD512(x)); if (down) v = tt512_rev8_i64(v); STORE512(x, v); return; }
    if (n == 16)  { tt512_64_V_16(x, down); return; }
    if (n == 32)  { tt512_64_V_32(x, down); return; }
    if (n == 64)  { tt512_64_V_64(x, down); return; }
    if (n == 128) { tt512_64_1stage_2(x, 64, down); tt512_64_V_64(x, down); tt512_64_V_64(x + 64, down); return; }
    if (n == 256) { tt512_64_2stage_4(x, 64, down); for (int i = 0; i < 4; i++) tt512_64_V_64(x + 64*i, down); return; }
    if (n >= 8192) {
        /* 4-stream merge avoids 8-way L1d set aliasing at 16 KB+ strides. */
        long long p = n >> 2;
        tt512_64_2stage_4(x, p, down);
        for (int i = 0; i < 4; i++) tt512_64_V_pow2(x + p*i, p, down);
        return;
    }
    long long p = n >> 3;
    if (!down) tt512_64_3stage_8_up(x, p, p); else tt512_64_3stage_8_down(x, p);
    for (int i = 0; i < 8; i++) tt512_64_V_pow2(x + p*i, p, down);
}

TTSORT_NOINLINE static void tt512_64_sort_pow2(int64_t *x, long long n, int down) {
    if (n <= 1) return;
    if (n == 2)   { if (!down) SCALAR_MINMAX64(x[0], x[1]); else SCALAR_MINMAX64(x[1], x[0]); return; }
    if (n == 4)   { ttsort_sort_small64(x, 4); if (down) tt512_64_reverse(x, 4); return; }
    if (n == 8)   { __m512i v = tt512_sort_8_i64_reg(LOAD512(x)); if (down) v = tt512_rev8_i64(v); STORE512(x, v); return; }
    if (n == 16)  { tt512_64_sort_16(x, down); return; }
    if (n == 32)  { tt512_64_sort_32(x, down); return; }
    if (n == 64)  { tt512_64_sort_64(x, down); return; }
    if (n == 128) { tt512_64_sort_128(x, down); return; }
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n <= 512) { tt512_64_vpm_leaf_small(x, n, down); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 4096) { tt512_64_vpm_leaf_l1(x, n, down); return; }
#endif
    if (n <= 131072) { tt512_64_vpm_finish(x, NULL, n >> 3, down); return; }
    long long h = n >> 1;
    tt512_64_sort_pow2(x, h, !down);
    tt512_64_sort_pow2(x + h, h, down);
    tt512_64_V_pow2(x, n, down);
}

static inline void tt512_64_pad_in(int64_t *buf, const int64_t *x, long long n, long long cap) {
    __m512i inf = _mm512_set1_epi64(INT64_MAX);
    long long k = n & ~7LL;
    for (long long i = 0; i < k; i += 8) STORE512(buf + i, LOAD512(x + i));
    STORE512(buf + k, _mm512_mask_loadu_epi64(inf, tt512_mask8(n - k), x + k));
    for (long long i = k + 8; i < cap; i += 8) STORE512(buf + i, inf);
}

static inline void tt512_64_pad_out(int64_t *x, const int64_t *buf, long long n) {
    long long k = n & ~7LL;
    for (long long i = 0; i < k; i += 8) STORE512(x + i, LOAD512(buf + i));
    _mm512_mask_storeu_epi64(x + k, tt512_mask8(n - k), LOAD512(buf + k));
}

static inline __m512i tt512_64_float_flip_vec(__m512i v) {
    return _mm512_xor_si512(v, _mm512_srli_epi64(_mm512_srai_epi64(v, 63), 1));
}

TTSORT_NOINLINE static void tt512_64_sort_pad(int64_t *x, long long n, long long cap) {
#if TTSORT_MAX_STACK_BYTES >= 8192
    TTSORT_ALIGN64 int64_t buf[1024];
#else
    TTSORT_ALIGN64 int64_t buf[512];
#endif
    tt512_64_pad_in(buf, x, n, cap);
    tt512_64_sort_pow2(buf, cap, 0);
    tt512_64_pad_out(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}

#if TTSORT_MAX_STACK_BYTES >= 8192
TTSORT_NOINLINE static void tt512_64_sort_pad96(int64_t *x, long long n) {
    TTSORT_ALIGN64 int64_t buf[768];
    tt512_64_pad_in(buf, x, n, 768);
    tt512_64_vpm_finish_96(buf);
    tt512_64_pad_out(x, buf, n);
    ttsort_secure_zero(buf, sizeof buf);
}
#endif

#define PUB_PFX           tt512_64
#define PUB_B             avx512
#define PUB_BITS          64
#define PUB_VEC           __m512i
#define PUB_LANES         8
#define PUB_LOAD          LOAD512
#define PUB_STORE         STORE512
#define PUB_SET1          _mm512_set1_epi64
#define PUB_XOR           _mm512_xor_si512
#define PUB_FLOAT_FLIP    tt512_64_float_flip_vec
#define PUB_DOWN_POW2_MIN 8
#define PUB_Q_INIT        64
#define PUB_3Q4_MIN_N     512
#define PUB_SORT_POW2     tt512_64_sort_pow2
#define PUB_V_POW2        tt512_64_V_pow2
#define PUB_3STAGE_6_UP   tt512_64_3stage_6_up
#define PUB_3STAGE_6_DOWN tt512_64_3stage_6_down
#define PUB_V_SORT        tt512_64_V_sort
#define PUB_REVERSE       tt512_64_reverse
#define PUB_UINT_HOOK(x, n, dn) do { \
    if (!((n) & ((n) - 1)) && (n) >= 128 && (n) <= 131072) { tt512_u64_vpm_sort((x), (n), (dn)); return; } \
} while (0)
#include "ttsort_pub_sort.inc"

void ttsort_avx512_int64(int64_t *x, long long n) {
    if (n <= 1) return;
    if (!(n & (n - 1))) {
        switch (n) {
            case 2: case 4: ttsort_sort_small64(x, n); return;
            case 8:  STORE512(x, tt512_sort_8_i64_reg(LOAD512(x))); return;
            case 16:  tt512_64_sort_16(x, 0); return;
            case 32:  tt512_64_sort_32(x, 0); return;
            case 64:  tt512_64_sort_64(x, 0); return;
            case 128: tt512_64_sort_128(x, 0); return;
            default:  tt512_64_sort_pow2(x, n, 0); return;
        }
    }
    if (n <= 7)   { ttsort_sort_small64(x, n); return; }
    if (n < 16)   { tt512_64_sort_8to16(x, n); return; }
    if (n < 32)   { tt512_64_sort_16to32(x, n); return; }
    if (n < 64)   { tt512_64_sort_32to64(x, n); return; }
    if (n >= 97 && n < 128)  { tt512_64_merge_64to128(x, n); return; }
    if (n >= 193 && n < 256) {
        tt512_64_sort_pow2(x, 128, 1);
        tt512_64_merge_64to128(x + 128, n - 128);
        __m512i inf = _mm512_set1_epi64(INT64_MAX);
        long long d = n - 128;
        for (long long i = 0; i < 128; i += 8) {
            __mmask8 mk = tt512_mask8(d - i);
            __m512i a = LOAD512(x + i), b = _mm512_mask_loadu_epi64(inf, mk, x + 128 + i);
            MINMAX64_512(a, b);
            STORE512(x + i, a);
            _mm512_mask_storeu_epi64(x + 128 + i, mk, b);
        }
        tt512_64_V_pow2(x, 128, 0);
        tt512_64_vtail_masked(x + 128, d);
        return;
    }
    if (n >= 385 && n < 512) { tt512_64_sort_pad(x, n, 512); return; }
#if TTSORT_MAX_STACK_BYTES >= 8192
    if (n == 768)             { tt512_64_vpm_finish_96(x); return; }
    if (n >= 705 && n < 768)  { tt512_64_sort_pad96(x, n); return; }
    if (n >= 769 && n < 1024){ tt512_64_sort_pad(x, n, 1024); return; }
#endif
    tt512_64_sort_tail(x, n);
}

#ifndef TTSORT_SUPERCOP_ONLY
/* Vertical streaming top-k selection (32-register AVX-512). */
#define MIN32_512(a, b) do { (a) = _mm512_min_epi32((a), (b)); } while (0)
#define MIN64_512(a, b) do { (a) = _mm512_min_epi64((a), (b)); } while (0)

static inline void tt512_32_sort_pow2_asc_tk(int32_t *p, long long n)  { tt512_32_sort_pow2(p, n, 0); }
static inline void tt512_32_sort_pow2_desc_tk(int32_t *p, long long n) { tt512_32_sort_pow2(p, n, 1); }
static inline void tt512_32_merge_pow2_asc_tk(int32_t *p, long long n) { tt512_32_V_pow2(p, n, 0); }

static inline __m512i tt512_f32_flip_v(__m512i v) {
    return _mm512_xor_si512(v, _mm512_srli_epi32(_mm512_srai_epi32(v, 31), 1));
}
#define TOPK_PFX            tt512_32
#define TOPK_TY             int32_t
#define TOPK_UTY            uint32_t
#define TOPK_FLOAT_TY       float
#define TOPK_FLOAT_FLIP     tt512_f32_flip_v
#define TOPK_SCALAR_FLIP    ttsort_flip_f32_u32
#define TOPK_VEC            __m512i
#define TOPK_LANES          16
#define TOPK_MAX            INT32_MAX
#define TOPK_LOAD           LOAD512
#define TOPK_STORE          STORE512
#define TOPK_SET1           _mm512_set1_epi32
#define TOPK_XOR            _mm512_xor_si512
#define TOPK_MM             MINMAX32_512
#define TOPK_VMIN           MIN32_512
#define TOPK_SCALAR_MM      ttsort_ct_minmax32
#define TOPK_SORT_FULL      ttsort_avx512_int32
#define TOPK_SORT_POW2_ASC  tt512_32_sort_pow2_asc_tk
#define TOPK_SORT_POW2_DESC tt512_32_sort_pow2_desc_tk
#define TOPK_MERGE_POW2_ASC tt512_32_merge_pow2_asc_tk
#define TOPK_MERGE_MIN(acc, blk, B) \
    for (long long tt_i = 0; tt_i < (B); tt_i += 16) \
        STORE512((acc) + tt_i, _mm512_min_epi32(LOAD512((acc) + tt_i), LOAD512((blk) + tt_i)))
#if TTSORT_MAX_STACK_BYTES >= 8192
#define TOPK_STACK_MAX_B    1024
#elif TTSORT_MAX_STACK_BYTES >= 4096
#define TOPK_STACK_MAX_B    256
#else
#define TOPK_STACK_MAX_B    64
#endif
#define TOPK_PUB_SMALL      ttsort_avx512_int32_topk
#define TOPK_PUB_LARGE      ttsort_avx512_int32_topk_largest
#define TOPK_PUB_U_SMALL    ttsort_avx512_uint32_topk
#define TOPK_PUB_U_LARGE    ttsort_avx512_uint32_topk_largest
#define TOPK_PUB_F_SMALL    ttsort_avx512_float32_topk
#define TOPK_PUB_F_LARGE    ttsort_avx512_float32_topk_largest
#define TOPK_MASK_ZERO      0u
#define TOPK_MASK_ONES      0xFFFFFFFFu
#define TOPK_MASK_SIGN      0x80000000u
#define TOPK_MASK_SIGN_INV  0x7FFFFFFFu
#define TOPK_REGS_32
#include "ttsort_topk_vec.inc"

static inline void tt512_64_sort_pow2_asc_tk(int64_t *p, long long n)  { tt512_64_sort_pow2(p, n, 0); }
static inline void tt512_64_sort_pow2_desc_tk(int64_t *p, long long n) { tt512_64_sort_pow2(p, n, 1); }
static inline void tt512_64_merge_pow2_asc_tk(int64_t *p, long long n) { tt512_64_V_pow2(p, n, 0); }

static inline __m512i tt512_f64_flip_v(__m512i v) {
    return _mm512_xor_si512(v, _mm512_srli_epi64(_mm512_srai_epi64(v, 63), 1));
}
#define TOPK_PFX            tt512_64
#define TOPK_TY             int64_t
#define TOPK_UTY            uint64_t
#define TOPK_FLOAT_TY       double
#define TOPK_FLOAT_FLIP     tt512_f64_flip_v
#define TOPK_SCALAR_FLIP    ttsort_flip_f64_u64
#define TOPK_VEC            __m512i
#define TOPK_LANES          8
#define TOPK_MAX            INT64_MAX
#define TOPK_LOAD           LOAD512
#define TOPK_STORE          STORE512
#define TOPK_SET1           _mm512_set1_epi64
#define TOPK_XOR            _mm512_xor_si512
#define TOPK_MM             MINMAX64_512
#define TOPK_VMIN           MIN64_512
#define TOPK_SCALAR_MM      ttsort_ct_minmax64
#define TOPK_SORT_FULL      ttsort_avx512_int64
#define TOPK_SORT_POW2_ASC  tt512_64_sort_pow2_asc_tk
#define TOPK_SORT_POW2_DESC tt512_64_sort_pow2_desc_tk
#define TOPK_MERGE_POW2_ASC tt512_64_merge_pow2_asc_tk
#define TOPK_MERGE_MIN(acc, blk, B) \
    for (long long tt_i = 0; tt_i < (B); tt_i += 8) \
        STORE512((acc) + tt_i, _mm512_min_epi64(LOAD512((acc) + tt_i), LOAD512((blk) + tt_i)))
#if TTSORT_MAX_STACK_BYTES >= 8192
#define TOPK_STACK_MAX_B    512
#elif TTSORT_MAX_STACK_BYTES >= 4096
#define TOPK_STACK_MAX_B    128
#else
#define TOPK_STACK_MAX_B    32
#endif
#define TOPK_PUB_SMALL      ttsort_avx512_int64_topk
#define TOPK_PUB_LARGE      ttsort_avx512_int64_topk_largest
#define TOPK_PUB_U_SMALL    ttsort_avx512_uint64_topk
#define TOPK_PUB_U_LARGE    ttsort_avx512_uint64_topk_largest
#define TOPK_PUB_F_SMALL    ttsort_avx512_float64_topk
#define TOPK_PUB_F_LARGE    ttsort_avx512_float64_topk_largest
#define TOPK_MASK_ZERO      0ULL
#define TOPK_MASK_ONES      0xFFFFFFFFFFFFFFFFULL
#define TOPK_MASK_SIGN      0x8000000000000000ULL
#define TOPK_MASK_SIGN_INV  0x7FFFFFFFFFFFFFFFULL
#define TOPK_REGS_32
#include "ttsort_topk_vec.inc"

/* Oblivious tight compaction, O(N) bit-sliced select, native SIMD kv, argtopk, argsort, 16b & 128b. */
#define CMP_PFX     avx512
#define CMP_BACKEND 3
#include "ttsort_compact.inc"

#define SEL_PFX     avx512
#define SEL_BACKEND 3
#include "ttsort_select.inc"

#define KV_PFX        avx512
#define KV_BACKEND    3
#define KV_SORT_INT64 ttsort_avx512_int64
#include "ttsort_kv.inc"

#define MINMAX16_512(a, b) do { \
    __m512i tt_lo = _mm512_min_epi16((a), (b)); \
    (b) = _mm512_max_epi16((a), (b)); \
    (a) = tt_lo; \
} while (0)

#if !defined(TTSORT_NO_MALLOC) || TTSORT_MAX_STACK_BYTES >= 4096
#if defined(__GNUC__) && !defined(__clang__)
typedef int16_t tt512_i16x32 __attribute__((vector_size(64), __may_alias__));
typedef int16_t tt512_i16x32_u __attribute__((vector_size(64), aligned(1), __may_alias__));
#define TT512_16_VPM_VEC         tt512_i16x32
#define TT512_16_VPM_LOAD(p)     (*(const tt512_i16x32_u *)(const void *)(p))
#define TT512_16_VPM_STORE(p, v) (*(tt512_i16x32_u *)(void *)(p) = (v))
#define TT512_16_VPM_MM(a, b) do { \
    tt512_i16x32 tt_lo = (tt512_i16x32)_mm512_min_epi16((__m512i)(a), (__m512i)(b)); \
    (b) = (tt512_i16x32)_mm512_max_epi16((__m512i)(a), (__m512i)(b)); \
    (a) = tt_lo; \
} while (0)
#else
#define TT512_16_VPM_VEC         __m512i
#define TT512_16_VPM_LOAD        LOAD512
#define TT512_16_VPM_STORE       STORE512
#define TT512_16_VPM_MM          MINMAX16_512
#endif

#define VPM_PFX               tt512_16
#define VPM_TY                int16_t
#define VPM_VEC               TT512_16_VPM_VEC
#define VPM_LOAD              TT512_16_VPM_LOAD
#define VPM_STORE             TT512_16_VPM_STORE
#define VPM_MM                TT512_16_VPM_MM
#define VPM_REV(v)            (v)
#define VPM_LANES             32
#define VPM_REGS_32           1
#define VPM_ENABLE_BLOCKED_F4 1
#define VPM_NO_REVERSE        1
#include "ttsort_vpm.inc"
#undef TT512_16_VPM_VEC
#undef TT512_16_VPM_LOAD
#undef TT512_16_VPM_STORE
#undef TT512_16_VPM_MM

static inline __m512i tt512_16_rev4(__m512i v) {
    return _mm512_shufflelo_epi16(_mm512_shufflehi_epi16(v, 0x1B), 0x1B);
}
static inline void tt512_16_lane_r1(__m512i *vk, __m512i *vm) {
    __m512i a = *vk, vp = _mm512_rol_epi32(*vm, 16);
    __m512i lo = _mm512_min_epi16(a, vp), hi = _mm512_max_epi16(a, vp);
    *vk = _mm512_mask_mov_epi16(lo, 0xAAAAAAAAu, hi);
    *vm = _mm512_rol_epi32(_mm512_mask_mov_epi16(hi, 0xAAAAAAAAu, lo), 16);
}
static inline void tt512_16_lane_r2(__m512i *vk, __m512i *vm) {
    __m512i a = *vk, vp = tt512_16_rev4(*vm);
    __m512i lo = _mm512_min_epi16(a, vp), hi = _mm512_max_epi16(a, vp);
    __m512i nk = _mm512_mask_mov_epi16(lo, 0xCCCCCCCCu, hi);
    __m512i nm = tt512_16_rev4(_mm512_mask_mov_epi16(hi, 0xCCCCCCCCu, lo));
    __m512i pk = _mm512_rol_epi32(nk, 16), pm = _mm512_rol_epi32(nm, 16);
    *vk = _mm512_mask_max_epi16(_mm512_min_epi16(nk, pk), 0xAAAAAAAAu, nk, pk);
    *vm = _mm512_mask_max_epi16(_mm512_min_epi16(nm, pm), 0xAAAAAAAAu, nm, pm);
}
static inline void tt512_16_lane_r4(__m512i *vk, __m512i *vm) {
    const __m512i rev8_b = _mm512_broadcast_i32x4(_mm_setr_epi8(14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1));
    __m512i a = *vk, vp = _mm512_shuffle_epi8(*vm, rev8_b);
    __m512i lo = _mm512_min_epi16(a, vp), hi = _mm512_max_epi16(a, vp);
    __m512i nk = _mm512_mask_mov_epi16(lo, 0xF0F0F0F0u, hi);
    __m512i nm = _mm512_shuffle_epi8(_mm512_mask_mov_epi16(hi, 0xF0F0F0F0u, lo), rev8_b);
    __m512i pk = _mm512_shuffle_epi32(nk, (_MM_PERM_ENUM)0xB1);
    __m512i pm = _mm512_shuffle_epi32(nm, (_MM_PERM_ENUM)0xB1);
    nk = _mm512_mask_max_epi16(_mm512_min_epi16(nk, pk), 0xCCCCCCCCu, nk, pk);
    nm = _mm512_mask_max_epi16(_mm512_min_epi16(nm, pm), 0xCCCCCCCCu, nm, pm);
    pk = _mm512_rol_epi32(nk, 16); pm = _mm512_rol_epi32(nm, 16);
    *vk = _mm512_mask_max_epi16(_mm512_min_epi16(nk, pk), 0xAAAAAAAAu, nk, pk);
    *vm = _mm512_mask_max_epi16(_mm512_min_epi16(nm, pm), 0xAAAAAAAAu, nm, pm);
}
static inline void tt512_16_lane_r8(__m512i *vk, __m512i *vm) {
    const __m512i p8 = _mm512_setr_epi32(
        0x000e000f, 0x000c000d, 0x000a000b, 0x00080009,
        0x00060007, 0x00040005, 0x00020003, 0x00000001,
        0x001e001f, 0x001c001d, 0x001a001b, 0x00180019,
        0x00160017, 0x00140015, 0x00120013, 0x00100011);
    __m512i a = *vk, vp = _mm512_permutexvar_epi16(p8, *vm);
    __m512i lo = _mm512_min_epi16(a, vp), hi = _mm512_max_epi16(a, vp);
    __m512i nk = _mm512_mask_mov_epi16(lo, 0xFF00FF00u, hi);
    __m512i nm = _mm512_permutexvar_epi16(p8, _mm512_mask_mov_epi16(hi, 0xFF00FF00u, lo));
    __m512i pk = _mm512_shuffle_epi32(nk, (_MM_PERM_ENUM)0x4E);
    __m512i pm = _mm512_shuffle_epi32(nm, (_MM_PERM_ENUM)0x4E);
    nk = _mm512_mask_max_epi16(_mm512_min_epi16(nk, pk), 0xF0F0F0F0u, nk, pk);
    nm = _mm512_mask_max_epi16(_mm512_min_epi16(nm, pm), 0xF0F0F0F0u, nm, pm);
    pk = _mm512_shuffle_epi32(nk, (_MM_PERM_ENUM)0xB1);
    pm = _mm512_shuffle_epi32(nm, (_MM_PERM_ENUM)0xB1);
    nk = _mm512_mask_max_epi16(_mm512_min_epi16(nk, pk), 0xCCCCCCCCu, nk, pk);
    nm = _mm512_mask_max_epi16(_mm512_min_epi16(nm, pm), 0xCCCCCCCCu, nm, pm);
    pk = _mm512_rol_epi32(nk, 16); pm = _mm512_rol_epi32(nm, 16);
    *vk = _mm512_mask_max_epi16(_mm512_min_epi16(nk, pk), 0xAAAAAAAAu, nk, pk);
    *vm = _mm512_mask_max_epi16(_mm512_min_epi16(nm, pm), 0xAAAAAAAAu, nm, pm);
}
static inline void tt512_16_lane_r16(__m512i *vk, __m512i *vm) {
    const __m512i p16 = _mm512_setr_epi32(
        0x001e001f, 0x001c001d, 0x001a001b, 0x00180019,
        0x00160017, 0x00140015, 0x00120013, 0x00100011,
        0x000e000f, 0x000c000d, 0x000a000b, 0x00080009,
        0x00060007, 0x00040005, 0x00020003, 0x00000001);
    __m512i a = *vk, vp = _mm512_permutexvar_epi16(p16, *vm);
    __m512i lo = _mm512_min_epi16(a, vp), hi = _mm512_max_epi16(a, vp);
    __m512i nk = _mm512_mask_mov_epi16(lo, 0xFFFF0000u, hi);
    __m512i nm = _mm512_permutexvar_epi16(p16, _mm512_mask_mov_epi16(hi, 0xFFFF0000u, lo));
    __m512i pk = _mm512_shuffle_i64x2(nk, nk, 0xB1);
    __m512i pm = _mm512_shuffle_i64x2(nm, nm, 0xB1);
    nk = _mm512_mask_max_epi16(_mm512_min_epi16(nk, pk), 0xFF00FF00u, nk, pk);
    nm = _mm512_mask_max_epi16(_mm512_min_epi16(nm, pm), 0xFF00FF00u, nm, pm);
    pk = _mm512_shuffle_epi32(nk, (_MM_PERM_ENUM)0x4E);
    pm = _mm512_shuffle_epi32(nm, (_MM_PERM_ENUM)0x4E);
    nk = _mm512_mask_max_epi16(_mm512_min_epi16(nk, pk), 0xF0F0F0F0u, nk, pk);
    nm = _mm512_mask_max_epi16(_mm512_min_epi16(nm, pm), 0xF0F0F0F0u, nm, pm);
    pk = _mm512_shuffle_epi32(nk, (_MM_PERM_ENUM)0xB1);
    pm = _mm512_shuffle_epi32(nm, (_MM_PERM_ENUM)0xB1);
    nk = _mm512_mask_max_epi16(_mm512_min_epi16(nk, pk), 0xCCCCCCCCu, nk, pk);
    nm = _mm512_mask_max_epi16(_mm512_min_epi16(nm, pm), 0xCCCCCCCCu, nm, pm);
    pk = _mm512_rol_epi32(nk, 16); pm = _mm512_rol_epi32(nm, 16);
    *vk = _mm512_mask_max_epi16(_mm512_min_epi16(nk, pk), 0xAAAAAAAAu, nk, pk);
    *vm = _mm512_mask_max_epi16(_mm512_min_epi16(nm, pm), 0xAAAAAAAAu, nm, pm);
}

TTSORT_NOINLINE static void tt512_16_vmerge8_transpose_out(const int16_t *src, int16_t *out,
                                                           long long M_tot, long long rb, int down) {
    __m512i r0 = LOAD512(src + 0),   r1 = LOAD512(src + 32),  r2 = LOAD512(src + 64),  r3 = LOAD512(src + 96);
    __m512i r4 = LOAD512(src + 128), r5 = LOAD512(src + 160), r6 = LOAD512(src + 192), r7 = LOAD512(src + 224);
    MINMAX16_512(r0, r4); MINMAX16_512(r1, r5); MINMAX16_512(r2, r6); MINMAX16_512(r3, r7);
    MINMAX16_512(r0, r2); MINMAX16_512(r1, r3); MINMAX16_512(r4, r6); MINMAX16_512(r5, r7);
    MINMAX16_512(r0, r1); MINMAX16_512(r2, r3); MINMAX16_512(r4, r5); MINMAX16_512(r6, r7);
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
#define TT512_16_ST_UP(j, rv) do { \
    _mm_storeu_si128((__m128i *)(out + (0 + (j)) * M_tot + rb),  _mm512_castsi512_si128(rv)); \
    _mm_storeu_si128((__m128i *)(out + (8 + (j)) * M_tot + rb),  _mm512_extracti32x4_epi32((rv), 1)); \
    _mm_storeu_si128((__m128i *)(out + (16 + (j)) * M_tot + rb), _mm512_extracti32x4_epi32((rv), 2)); \
    _mm_storeu_si128((__m128i *)(out + (24 + (j)) * M_tot + rb), _mm512_extracti32x4_epi32((rv), 3)); \
} while (0)
        TT512_16_ST_UP(0, r0); TT512_16_ST_UP(1, r1); TT512_16_ST_UP(2, r2); TT512_16_ST_UP(3, r3);
        TT512_16_ST_UP(4, r4); TT512_16_ST_UP(5, r5); TT512_16_ST_UP(6, r6); TT512_16_ST_UP(7, r7);
#undef TT512_16_ST_UP
    } else {
        const __m128i rev8 = _mm_setr_epi8(14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1);
        long long dr = M_tot - 8 - rb;
#define TT512_16_ST_DN(j, rv) do { \
    _mm_storeu_si128((__m128i *)(out + (31 - (j)) * M_tot + dr), _mm_shuffle_epi8(_mm512_castsi512_si128(rv), rev8)); \
    _mm_storeu_si128((__m128i *)(out + (23 - (j)) * M_tot + dr), _mm_shuffle_epi8(_mm512_extracti32x4_epi32((rv), 1), rev8)); \
    _mm_storeu_si128((__m128i *)(out + (15 - (j)) * M_tot + dr), _mm_shuffle_epi8(_mm512_extracti32x4_epi32((rv), 2), rev8)); \
    _mm_storeu_si128((__m128i *)(out + (7 - (j)) * M_tot + dr),  _mm_shuffle_epi8(_mm512_extracti32x4_epi32((rv), 3), rev8)); \
} while (0)
        TT512_16_ST_DN(0, r0); TT512_16_ST_DN(1, r1); TT512_16_ST_DN(2, r2); TT512_16_ST_DN(3, r3);
        TT512_16_ST_DN(4, r4); TT512_16_ST_DN(5, r5); TT512_16_ST_DN(6, r6); TT512_16_ST_DN(7, r7);
#undef TT512_16_ST_DN
    }
}

static void tt512_16_vmerge_transpose_out(int16_t *tmp, int16_t *out, long long M,
                                          long long M_tot, long long rb, int down) {
    if (M == 8) { tt512_16_vmerge8_transpose_out(tmp, out, M_tot, rb, down); return; }
    if (M == 16) {
        for (int i = 0; i < 256; i += 32) {
            __m512i a = LOAD512(tmp + i), b = LOAD512(tmp + 256 + i);
            MINMAX16_512(a, b);
            STORE512(tmp + i, a); STORE512(tmp + 256 + i, b);
        }
        tt512_16_vmerge8_transpose_out(tmp, out, M_tot, rb, down);
        tt512_16_vmerge8_transpose_out(tmp + 256, out, M_tot, rb + 8, down);
        return;
    }
    if (M == 32) {
        for (int i = 0; i < 256; i += 32) {
            __m512i a0 = LOAD512(tmp + i),       a1 = LOAD512(tmp + 256 + i);
            __m512i a2 = LOAD512(tmp + 512 + i), a3 = LOAD512(tmp + 768 + i);
            MINMAX16_512(a0, a2); MINMAX16_512(a1, a3); MINMAX16_512(a0, a1); MINMAX16_512(a2, a3);
            STORE512(tmp + i, a0);       STORE512(tmp + 256 + i, a1);
            STORE512(tmp + 512 + i, a2); STORE512(tmp + 768 + i, a3);
        }
        for (int i = 0; i < 4; i++) tt512_16_vmerge8_transpose_out(tmp + 256 * i, out, M_tot, rb + 8 * i, down);
        return;
    }
    long long P = M >> 3, p = P * 32;
    for (long long i = 0; i < p; i += 32) {
        __m512i x0 = LOAD512(tmp + i),         x1 = LOAD512(tmp + p + i);
        __m512i x2 = LOAD512(tmp + 2 * p + i), x3 = LOAD512(tmp + 3 * p + i);
        __m512i x4 = LOAD512(tmp + 4 * p + i), x5 = LOAD512(tmp + 5 * p + i);
        __m512i x6 = LOAD512(tmp + 6 * p + i), x7 = LOAD512(tmp + 7 * p + i);
        MINMAX16_512(x0, x4); MINMAX16_512(x1, x5); MINMAX16_512(x2, x6); MINMAX16_512(x3, x7);
        MINMAX16_512(x0, x2); MINMAX16_512(x1, x3); MINMAX16_512(x4, x6); MINMAX16_512(x5, x7);
        MINMAX16_512(x0, x1); MINMAX16_512(x2, x3); MINMAX16_512(x4, x5); MINMAX16_512(x6, x7);
        STORE512(tmp + i, x0);         STORE512(tmp + p + i, x1);
        STORE512(tmp + 2 * p + i, x2); STORE512(tmp + 3 * p + i, x3);
        STORE512(tmp + 4 * p + i, x4); STORE512(tmp + 5 * p + i, x5);
        STORE512(tmp + 6 * p + i, x6); STORE512(tmp + 7 * p + i, x7);
    }
    for (int i = 0; i < 8; i++) tt512_16_vmerge_transpose_out(tmp + p * i, out, P, M_tot, rb + P * i, down);
}

#define DEF_TT512_16_R_1ST2(NAME, LFN) \
TTSORT_NOINLINE static void NAME(int16_t *src, int16_t *dst, long long M) { \
    long long H = M >> 1, h = H * 32; \
    for (long long i = 0; i < (H >> 1); i++) { \
        long long o1 = i * 32, o2 = (H - 1 - i) * 32; \
        __m512i a0 = LOAD512(src + o1), b1 = LOAD512(src + h + o2); LFN(&a0, &b1); \
        __m512i b0 = LOAD512(src + o2), a1 = LOAD512(src + h + o1); LFN(&b0, &a1); \
        MINMAX16_512(a0, a1); MINMAX16_512(b0, b1); \
        STORE512(dst + o1, a0); STORE512(dst + h + o1, a1); \
        STORE512(dst + o2, b0); STORE512(dst + h + o2, b1); \
    } \
}
#define DEF_TT512_16_R_2ST4(NAME, LFN) \
TTSORT_NOINLINE static void NAME(int16_t *src, int16_t *dst, long long M) { \
    long long Q = M >> 2, q = Q * 32; \
    for (long long i = 0; i < (Q >> 1); i++) { \
        long long o1 = i * 32, o2 = (Q - 1 - i) * 32; \
        __m512i a0 = LOAD512(src + 0*q + o1), b3 = LOAD512(src + 3*q + o2); LFN(&a0, &b3); \
        __m512i a1 = LOAD512(src + 1*q + o1), b2 = LOAD512(src + 2*q + o2); LFN(&a1, &b2); \
        __m512i b0 = LOAD512(src + 0*q + o2), a3 = LOAD512(src + 3*q + o1); LFN(&b0, &a3); \
        __m512i b1 = LOAD512(src + 1*q + o2), a2 = LOAD512(src + 2*q + o1); LFN(&b1, &a2); \
        MINMAX16_512(a0, a2); MINMAX16_512(a1, a3); MINMAX16_512(a0, a1); MINMAX16_512(a2, a3); \
        STORE512(dst + 0*q + o1, a0); STORE512(dst + 1*q + o1, a1); STORE512(dst + 2*q + o1, a2); STORE512(dst + 3*q + o1, a3); \
        MINMAX16_512(b0, b2); MINMAX16_512(b1, b3); MINMAX16_512(b0, b1); MINMAX16_512(b2, b3); \
        STORE512(dst + 0*q + o2, b0); STORE512(dst + 1*q + o2, b1); STORE512(dst + 2*q + o2, b2); STORE512(dst + 3*q + o2, b3); \
    } \
}
DEF_TT512_16_R_1ST2(tt512_16_r1_1st2,  tt512_16_lane_r1)
DEF_TT512_16_R_1ST2(tt512_16_r2_1st2,  tt512_16_lane_r2)
DEF_TT512_16_R_1ST2(tt512_16_r4_1st2,  tt512_16_lane_r4)
DEF_TT512_16_R_1ST2(tt512_16_r8_1st2,  tt512_16_lane_r8)
DEF_TT512_16_R_1ST2(tt512_16_r16_1st2, tt512_16_lane_r16)
DEF_TT512_16_R_2ST4(tt512_16_r1_2st4,  tt512_16_lane_r1)
DEF_TT512_16_R_2ST4(tt512_16_r2_2st4,  tt512_16_lane_r2)
DEF_TT512_16_R_2ST4(tt512_16_r4_2st4,  tt512_16_lane_r4)
DEF_TT512_16_R_2ST4(tt512_16_r8_2st4,  tt512_16_lane_r8)
DEF_TT512_16_R_2ST4(tt512_16_r16_2st4, tt512_16_lane_r16)
#undef DEF_TT512_16_R_1ST2
#undef DEF_TT512_16_R_2ST4

TTSORT_NOINLINE static void tt512_16_vpm_finish_buf(int16_t *x, int16_t *tmp, long long M, int down) {
    tt512_16_vpm_vsort(x, M);
    if (M == 8) {
        for (int k = 0; k < 4; k++) {
            __m512i vk = LOAD512(x + 32*k), vm = LOAD512(x + 32*(7 - k));
            tt512_16_lane_r1(&vk, &vm);
            STORE512(x + 32*k, vk); STORE512(x + 32*(7 - k), vm);
        }
        tt512_16_vmerge_8(x);
        for (int k = 0; k < 4; k++) {
            __m512i vk = LOAD512(x + 32*k), vm = LOAD512(x + 32*(7 - k));
            tt512_16_lane_r2(&vk, &vm);
            STORE512(x + 32*k, vk); STORE512(x + 32*(7 - k), vm);
        }
        tt512_16_vmerge_8(x);
        for (int k = 0; k < 4; k++) {
            __m512i vk = LOAD512(x + 32*k), vm = LOAD512(x + 32*(7 - k));
            tt512_16_lane_r4(&vk, &vm);
            STORE512(x + 32*k, vk); STORE512(x + 32*(7 - k), vm);
        }
        tt512_16_vmerge_8(x);
        for (int k = 0; k < 4; k++) {
            __m512i vk = LOAD512(x + 32*k), vm = LOAD512(x + 32*(7 - k));
            tt512_16_lane_r8(&vk, &vm);
            STORE512(x + 32*k, vk); STORE512(x + 32*(7 - k), vm);
        }
        tt512_16_vmerge_8(x);
        for (int k = 0; k < 4; k++) {
            __m512i vk = LOAD512(x + 32*k), vm = LOAD512(x + 32*(7 - k));
            tt512_16_lane_r16(&vk, &vm);
            STORE512(tmp + 32*k, vk); STORE512(tmp + 32*(7 - k), vm);
        }
        tt512_16_vmerge8_transpose_out(tmp, x, 8, 0, down);
        return;
    }
    if (M == 16) {
        long long H = 8, h = 256;
        tt512_16_r1_1st2(x, x, 16);  tt512_16_vmerge_8(x); tt512_16_vmerge_8(x + h);
        tt512_16_r2_1st2(x, x, 16);  tt512_16_vmerge_8(x); tt512_16_vmerge_8(x + h);
        tt512_16_r4_1st2(x, x, 16);  tt512_16_vmerge_8(x); tt512_16_vmerge_8(x + h);
        tt512_16_r8_1st2(x, x, 16);  tt512_16_vmerge_8(x); tt512_16_vmerge_8(x + h);
        tt512_16_r16_1st2(x, tmp, 16);
        tt512_16_vmerge8_transpose_out(tmp,     x, 16, 0, down);
        tt512_16_vmerge8_transpose_out(tmp + h, x, 16, H, down);
        return;
    }
    long long Q = M >> 2, q = Q * 32;
    tt512_16_r1_2st4(x, x, M);  for (int i = 0; i < 4; i++) tt512_16_vmerge_up(x + i * q, Q);
    tt512_16_r2_2st4(x, x, M);  for (int i = 0; i < 4; i++) tt512_16_vmerge_up(x + i * q, Q);
    tt512_16_r4_2st4(x, x, M);  for (int i = 0; i < 4; i++) tt512_16_vmerge_up(x + i * q, Q);
    tt512_16_r8_2st4(x, x, M);  for (int i = 0; i < 4; i++) tt512_16_vmerge_up(x + i * q, Q);
    tt512_16_r16_2st4(x, tmp, M);
    for (int i = 0; i < 4; i++) tt512_16_vmerge_transpose_out(tmp + i * q, x, Q, M, i * Q, down);
}

#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void tt512_16_vpm_leaf_small(int16_t *x, long long n, int down) {
    TTSORT_ALIGN64 int16_t tmp[2048];
    tt512_16_vpm_finish_buf(x, tmp, n >> 5, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
TTSORT_NOINLINE static void tt512_16_vpm_leaf_l1(int16_t *x, long long n, int down) {
    TTSORT_ALIGN64 int16_t tmp[16384];
    tt512_16_vpm_finish_buf(x, tmp, n >> 5, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#ifndef TTSORT_NO_MALLOC
TTSORT_NOINLINE static int tt512_16_vpm_leaf_l2(int16_t *x, long long n, int down) {
    int16_t *tmp = (int16_t *)ttsort_alloc(n, sizeof(int16_t));
    if (!tmp) return 0;
    tt512_16_vpm_finish_buf(x, tmp, n >> 5, down);
    ttsort_free_zero(tmp, (size_t)n * sizeof(int16_t));
    return 1;
}
#endif

static int tt512_16_vpm_sort_pow2(int16_t *x, long long n, int down) {
    if (n < 256) return 0;
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n <= 2048) { tt512_16_vpm_leaf_small(x, n, down); return 1; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 32768
    if (n <= 16384) { tt512_16_vpm_leaf_l1(x, n, down); return 1; }
#endif
#ifndef TTSORT_NO_MALLOC
    if (n <= 524288) return tt512_16_vpm_leaf_l2(x, n, down);
#endif
    return 0;
}

#if TTSORT_MAX_STACK_BYTES >= 4096
static inline void tt512_16_vclean_3x8(int16_t *x) {
    for (int i = 0; i < 256; i += 32) {
        __m512i a = LOAD512(x + i), b = LOAD512(x + 256 + i), c = LOAD512(x + 512 + i);
        MINMAX16_512(a, b); MINMAX16_512(b, c); MINMAX16_512(a, b);
        STORE512(x + i, a); STORE512(x + 256 + i, b); STORE512(x + 512 + i, c);
    }
    tt512_16_vmerge_8(x);
    tt512_16_vmerge_8(x + 256);
    tt512_16_vmerge_8(x + 512);
}

TTSORT_NOINLINE static void tt512_16_vpm_sort_24(int16_t *x, long long n) {
    TTSORT_ALIGN64 int16_t buf[768];
    TTSORT_ALIGN64 int16_t tmp[768];
    long long i = 0;
    for (; i + 32 <= n; i += 32) STORE512(buf + i, LOAD512(x + i));
    for (; i < n; i++) buf[i] = x[i];
    for (; i < 768; i++) buf[i] = INT16_MAX;
    /* Vertical sort of M = 24: vs16 (reversed descending) + vs8 (ascending) + bitonic merge(16,8). */
    tt512_16_vs16(buf);
    for (int k = 0; k < 8; k++) {
        __m512i a = LOAD512(buf + 32*k), b = LOAD512(buf + 32*(15 - k));
        STORE512(buf + 32*k, b); STORE512(buf + 32*(15 - k), a);
    }
    tt512_16_vs8(buf + 512);
    for (int k = 0; k < 256; k += 32) {
        __m512i a = LOAD512(buf + k), b = LOAD512(buf + 512 + k);
        MINMAX16_512(a, b);
        STORE512(buf + k, a); STORE512(buf + 512 + k, b);
    }
    tt512_16_vmerge_16(buf);
    tt512_16_vmerge_8(buf + 512);
    for (int k = 0; k < 12; k++) {
        __m512i vk = LOAD512(buf + 32*k), vm = LOAD512(buf + 32*(23 - k));
        tt512_16_lane_r1(&vk, &vm);
        STORE512(buf + 32*k, vk); STORE512(buf + 32*(23 - k), vm);
    }
    tt512_16_vclean_3x8(buf);
    for (int k = 0; k < 12; k++) {
        __m512i vk = LOAD512(buf + 32*k), vm = LOAD512(buf + 32*(23 - k));
        tt512_16_lane_r2(&vk, &vm);
        STORE512(buf + 32*k, vk); STORE512(buf + 32*(23 - k), vm);
    }
    tt512_16_vclean_3x8(buf);
    for (int k = 0; k < 12; k++) {
        __m512i vk = LOAD512(buf + 32*k), vm = LOAD512(buf + 32*(23 - k));
        tt512_16_lane_r4(&vk, &vm);
        STORE512(buf + 32*k, vk); STORE512(buf + 32*(23 - k), vm);
    }
    tt512_16_vclean_3x8(buf);
    for (int k = 0; k < 12; k++) {
        __m512i vk = LOAD512(buf + 32*k), vm = LOAD512(buf + 32*(23 - k));
        tt512_16_lane_r8(&vk, &vm);
        STORE512(buf + 32*k, vk); STORE512(buf + 32*(23 - k), vm);
    }
    tt512_16_vclean_3x8(buf);
    for (int k = 0; k < 12; k++) {
        __m512i vk = LOAD512(buf + 32*k), vm = LOAD512(buf + 32*(23 - k));
        tt512_16_lane_r16(&vk, &vm);
        STORE512(tmp + 32*k, vk); STORE512(tmp + 32*(23 - k), vm);
    }
    for (int j = 0; j < 256; j += 32) {
        __m512i a = LOAD512(tmp + j), b = LOAD512(tmp + 256 + j), c = LOAD512(tmp + 512 + j);
        MINMAX16_512(a, b); MINMAX16_512(b, c); MINMAX16_512(a, b);
        STORE512(tmp + j, a); STORE512(tmp + 256 + j, b); STORE512(tmp + 512 + j, c);
    }
    tt512_16_vmerge8_transpose_out(tmp,       buf, 24, 0,  0);
    tt512_16_vmerge8_transpose_out(tmp + 256, buf, 24, 8,  0);
    tt512_16_vmerge8_transpose_out(tmp + 512, buf, 24, 16, 0);
    for (i = 0; i + 32 <= n; i += 32) STORE512(x + i, LOAD512(buf + i));
    for (; i < n; i++) x[i] = buf[i];
    ttsort_secure_zero(buf, sizeof buf);
    ttsort_secure_zero(tmp, sizeof tmp);
}

TTSORT_NOINLINE static void tt512_16_vpm_sort_pad(int16_t *x, long long n, long long cap) {
#if TTSORT_MAX_STACK_BYTES >= 8192
    TTSORT_ALIGN64 int16_t buf[1024];
#else
    TTSORT_ALIGN64 int16_t buf[512];
#endif
    long long i = 0;
    for (; i + 32 <= n; i += 32) STORE512(buf + i, LOAD512(x + i));
    for (; i < n; i++) buf[i] = x[i];
    for (; i < cap; i++) buf[i] = INT16_MAX;
    tt512_16_vpm_leaf_small(buf, cap, 0);
    for (i = 0; i + 32 <= n; i += 32) STORE512(x + i, LOAD512(buf + i));
    for (; i < n; i++) x[i] = buf[i];
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
static int tt512_16_vpm_sort_any(int16_t *x, long long n) {
    if (n >= 577 && n <= 768) { tt512_16_vpm_sort_24(x, n); return 1; }
    if (n >= 385 && n < 512)  { tt512_16_vpm_sort_pad(x, n, 512); return 1; }
#if TTSORT_MAX_STACK_BYTES >= 8192
    if (n >= 769 && n < 1024) { tt512_16_vpm_sort_pad(x, n, 1024); return 1; }
#endif
    return 0;
}
#endif
#endif /* !TTSORT_NO_MALLOC || TTSORT_MAX_STACK_BYTES >= 4096 */

#define S16_PFX                avx512
#define S16_BACKEND            3
#if !defined(TTSORT_NO_MALLOC) || TTSORT_MAX_STACK_BYTES >= 4096
#define S16_VPM_SORT_POW2_HOOK tt512_16_vpm_sort_pow2
#endif
#if TTSORT_MAX_STACK_BYTES >= 4096
#define S16_VPM_SORT_ANY_HOOK  tt512_16_vpm_sort_any
#endif
#include "ttsort_16.inc"
#undef MINMAX16_512

#define S128_PFX     avx512
#define S128_BACKEND 3
#include "ttsort_128.inc"
#endif /* TTSORT_SUPERCOP_ONLY */

