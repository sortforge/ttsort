/* Runtime ISA dispatch across AVX-512, AVX2, SSE4.2, SVE, NEON, RVV, WASM SIMD128, and portable C99. */
#include "ttsort_internal.h"
#if (defined(__aarch64__) && defined(TTSORT_ENABLE_SVE)) || \
    (defined(__riscv) && (__riscv_xlen == 64) && defined(TTSORT_ENABLE_RVV))
#if defined(__linux__) || defined(__FreeBSD__)
#include <sys/auxv.h>
#ifndef AT_HWCAP
#define AT_HWCAP 16
#endif
#endif
#endif

struct ttsort_vtable {
    const char *name;
    void (*int16_sort)(int16_t *, long long);
    void (*int16_down)(int16_t *, long long);
    void (*uint16_sort)(uint16_t *, long long);
    void (*uint16_down)(uint16_t *, long long);
    void (*int32_sort)(int32_t *, long long);
    void (*int32_down)(int32_t *, long long);
    void (*uint32_sort)(uint32_t *, long long);
    void (*uint32_down)(uint32_t *, long long);
    void (*float32_sort)(float *, long long);
    void (*float32_down)(float *, long long);
    void (*int64_sort)(int64_t *, long long);
    void (*int64_down)(int64_t *, long long);
    void (*uint64_sort)(uint64_t *, long long);
    void (*uint64_down)(uint64_t *, long long);
    void (*float64_sort)(double *, long long);
    void (*float64_down)(double *, long long);
    void (*uint128_sort)(ttsort_u128_t *, long long);
    void (*uint128_down)(ttsort_u128_t *, long long);
    void (*int128_sort)(ttsort_i128_t *, long long);
    void (*int128_down)(ttsort_i128_t *, long long);
    void (*int32_topk)(const int32_t *, long long, long long, int32_t *);
    void (*int32_topk_largest)(const int32_t *, long long, long long, int32_t *);
    void (*uint32_topk)(const uint32_t *, long long, long long, uint32_t *);
    void (*uint32_topk_largest)(const uint32_t *, long long, long long, uint32_t *);
    void (*float32_topk)(const float *, long long, long long, float *);
    void (*float32_topk_largest)(const float *, long long, long long, float *);
    void (*int64_topk)(const int64_t *, long long, long long, int64_t *);
    void (*int64_topk_largest)(const int64_t *, long long, long long, int64_t *);
    void (*uint64_topk)(const uint64_t *, long long, long long, uint64_t *);
    void (*uint64_topk_largest)(const uint64_t *, long long, long long, uint64_t *);
    void (*float64_topk)(const double *, long long, long long, double *);
    void (*float64_topk_largest)(const double *, long long, long long, double *);
    long long (*compact_u32)(uint32_t *, const uint8_t *, long long);
    long long (*compact_u64)(uint64_t *, const uint8_t *, long long);
    long long (*compact_bytes)(void *, const uint8_t *, long long, size_t);
    int16_t  (*int16_select)(const int16_t *, long long, long long);
    uint16_t (*uint16_select)(const uint16_t *, long long, long long);
    int32_t  (*int32_select)(const int32_t *, long long, long long);
    uint32_t (*uint32_select)(const uint32_t *, long long, long long);
    float    (*float32_select)(const float *, long long, long long);
    int64_t  (*int64_select)(const int64_t *, long long, long long);
    uint64_t (*uint64_select)(const uint64_t *, long long, long long);
    double   (*float64_select)(const double *, long long, long long);
    void (*kv_i32_u32)(int32_t *, uint32_t *, long long);
    void (*kv_i32_u32_down)(int32_t *, uint32_t *, long long);
    void (*kv_u32_u32)(uint32_t *, uint32_t *, long long);
    void (*kv_u32_u32_down)(uint32_t *, uint32_t *, long long);
    void (*kv_f32_u32)(float *, uint32_t *, long long);
    void (*kv_f32_u32_down)(float *, uint32_t *, long long);
    void (*kv_i64_u64)(int64_t *, uint64_t *, long long);
    void (*kv_i64_u64_down)(int64_t *, uint64_t *, long long);
    void (*kv_u64_u64)(uint64_t *, uint64_t *, long long);
    void (*kv_u64_u64_down)(uint64_t *, uint64_t *, long long);
    void (*kv_f32_u64)(float *, uint64_t *, long long);
    void (*kv_f32_u64_down)(float *, uint64_t *, long long);
    void (*kv_f64_u64)(double *, uint64_t *, long long);
    void (*kv_f64_u64_down)(double *, uint64_t *, long long);
    void (*topk_kv_f32_u32)(const float *, const uint32_t *, long long, long long,
                            float *, uint32_t *, int, void *, size_t);
    void (*topk_kv_f32_u64)(const float *, const uint64_t *, long long, long long,
                            float *, uint64_t *, int, void *, size_t);
    void (*topk_kv_u64_u64)(const uint64_t *, const uint64_t *, long long, long long,
                            uint64_t *, uint64_t *, int, void *, size_t);
    void (*topk_kv_f64_u64)(const double *, const uint64_t *, long long, long long,
                            double *, uint64_t *, int, void *, size_t);
    void (*topk_kv_i32_u32)(const int32_t *, const uint32_t *, long long, long long,
                            int32_t *, uint32_t *, int, void *, size_t);
    void (*argtopk_i32)(const int32_t *, long long, long long, uint64_t *, int, void *, size_t);
    void (*argtopk_u32)(const uint32_t *, long long, long long, uint64_t *, int, void *, size_t);
    void (*argtopk_f32)(const float *, long long, long long, uint64_t *, int, void *, size_t);
    void (*argtopk_i64)(const int64_t *, long long, long long, uint64_t *, int, void *, size_t);
    void (*argtopk_u64)(const uint64_t *, long long, long long, uint64_t *, int, void *, size_t);
    void (*argtopk_f64)(const double *, long long, long long, uint64_t *, int, void *, size_t);
    void (*argsort_i32)(const int32_t *, long long, uint64_t *, int, void *, size_t);
    void (*argsort_u32)(const uint32_t *, long long, uint64_t *, int, void *, size_t);
    void (*argsort_f32)(const float *, long long, uint64_t *, int, void *, size_t);
    void (*argsort_i64)(const int64_t *, long long, uint64_t *, int, void *, size_t);
    void (*argsort_u64)(const uint64_t *, long long, uint64_t *, int, void *, size_t);
    void (*argsort_f64)(const double *, long long, uint64_t *, int, void *, size_t);
};

#define MAKE_VTABLE(NAME, CORE32, SORT64, TOPK64, S16, S128, CMP, SEL, KV, PK32) { \
    NAME, \
    ttsort_##S16##_int16, ttsort_##S16##_int16_down, \
    ttsort_##S16##_uint16, ttsort_##S16##_uint16_down, \
    ttsort_##CORE32##_int32, ttsort_##CORE32##_int32_down, \
    ttsort_##CORE32##_uint32, ttsort_##CORE32##_uint32_down, \
    ttsort_##CORE32##_float32, ttsort_##CORE32##_float32_down, \
    ttsort_##SORT64##_int64, ttsort_##SORT64##_int64_down, \
    ttsort_##SORT64##_uint64, ttsort_##SORT64##_uint64_down, \
    ttsort_##SORT64##_float64, ttsort_##SORT64##_float64_down, \
    ttsort_##S128##_uint128, ttsort_##S128##_uint128_down, \
    ttsort_##S128##_int128, ttsort_##S128##_int128_down, \
    ttsort_##CORE32##_int32_topk, ttsort_##CORE32##_int32_topk_largest, \
    ttsort_##CORE32##_uint32_topk, ttsort_##CORE32##_uint32_topk_largest, \
    ttsort_##CORE32##_float32_topk, ttsort_##CORE32##_float32_topk_largest, \
    ttsort_##TOPK64##_int64_topk, ttsort_##TOPK64##_int64_topk_largest, \
    ttsort_##TOPK64##_uint64_topk, ttsort_##TOPK64##_uint64_topk_largest, \
    ttsort_##TOPK64##_float64_topk, ttsort_##TOPK64##_float64_topk_largest, \
    ttsort_##CMP##_compact_u32, ttsort_##CMP##_compact_u64, ttsort_##CMP##_compact_bytes, \
    ttsort_##SEL##_int16_select, ttsort_##SEL##_uint16_select, \
    ttsort_##SEL##_int32_select, ttsort_##SEL##_uint32_select, ttsort_##SEL##_float32_select, \
    ttsort_##SEL##_int64_select, ttsort_##SEL##_uint64_select, ttsort_##SEL##_float64_select, \
    ttsort_##KV##_kv_i32_u32, ttsort_##KV##_kv_i32_u32_down, \
    ttsort_##KV##_kv_u32_u32, ttsort_##KV##_kv_u32_u32_down, \
    ttsort_##KV##_kv_f32_u32, ttsort_##KV##_kv_f32_u32_down, \
    ttsort_##KV##_kv_i64_u64, ttsort_##KV##_kv_i64_u64_down, \
    ttsort_##KV##_kv_u64_u64, ttsort_##KV##_kv_u64_u64_down, \
    ttsort_##KV##_kv_f32_u64, ttsort_##KV##_kv_f32_u64_down, \
    ttsort_##KV##_kv_f64_u64, ttsort_##KV##_kv_f64_u64_down, \
    ttsort_##PK32##_topk_kv_f32_u32, ttsort_##KV##_topk_kv_f32_u64, \
    ttsort_##KV##_topk_kv_u64_u64, ttsort_##KV##_topk_kv_f64_u64, \
    ttsort_##PK32##_topk_kv_i32_u32, \
    ttsort_##PK32##_argtopk_i32, ttsort_##PK32##_argtopk_u32, ttsort_##PK32##_argtopk_f32, \
    ttsort_##KV##_argtopk_i64, ttsort_##KV##_argtopk_u64, ttsort_##KV##_argtopk_f64, \
    ttsort_##KV##_argsort_i32, ttsort_##KV##_argsort_u32, ttsort_##KV##_argsort_f32, \
    ttsort_##KV##_argsort_i64, ttsort_##KV##_argsort_u64, ttsort_##KV##_argsort_f64 \
}

#define MAKE_VTABLE_FULL(NAME, B) MAKE_VTABLE(NAME, B, B, B, B, B, B, B, B, B)

static const struct ttsort_vtable vt_portable = MAKE_VTABLE_FULL("portable", portable);
#ifdef TTSORT_ENABLE_SSE42
static const struct ttsort_vtable vt_sse42 = MAKE_VTABLE_FULL("sse42", sse42);
#endif
#ifdef TTSORT_ENABLE_AVX2
static const struct ttsort_vtable vt_avx2 = MAKE_VTABLE_FULL("avx2", avx2);
static const struct ttsort_vtable vt_avx2_amd = MAKE_VTABLE("avx2", avx2, avx2_amd, avx2, avx2, avx2, avx2, avx2, avx2, avx2);
static const struct ttsort_vtable *const ttsort_avx2_vt[2] = { &vt_avx2, &vt_avx2_amd };
#endif
#ifdef TTSORT_ENABLE_AVX512
static const struct ttsort_vtable vt_avx512 = MAKE_VTABLE_FULL("avx512", avx512);
#endif
#ifdef TTSORT_ENABLE_NEON
static const struct ttsort_vtable vt_neon = MAKE_VTABLE_FULL("neon", neon);
#endif
#ifdef TTSORT_ENABLE_SVE
#ifdef TTSORT_ENABLE_NEON
/* 256/512-bit SVE uses full SVE; 128-bit SVE (svcntw()==4) pairs NEON 16/32-bit with SVE 64-bit/select. */
static const struct ttsort_vtable vt_sve    = MAKE_VTABLE("sve", sve,  sve, sve, sve,  neon, neon, sve, neon, sve);
static const struct ttsort_vtable vt_sve128 = MAKE_VTABLE("sve", neon, sve, sve, neon, neon, neon, sve, neon, neon);
#else
static const struct ttsort_vtable vt_sve = MAKE_VTABLE("sve", sve, sve, sve, sve, portable, portable, sve, portable, sve);
#endif
#endif
#ifdef TTSORT_ENABLE_RVV
static const struct ttsort_vtable vt_rvv = MAKE_VTABLE("rvv", rvv, rvv, rvv, rvv, portable, rvv, rvv, portable, rvv);
#endif
#ifdef TTSORT_ENABLE_WASM128
static const struct ttsort_vtable vt_wasm128 = MAKE_VTABLE_FULL("wasm128", wasm128);
#endif

static const struct ttsort_vtable *ttsort_active_vt;

static void ttsort_init_int32(int32_t *x, long long n);
static void ttsort_init_int64(int64_t *x, long long n);
static void (*ttsort_fn_int32)(int32_t *, long long) = ttsort_init_int32;
static void (*ttsort_fn_int64)(int64_t *, long long) = ttsort_init_int64;

#if defined(__riscv) && (__riscv_xlen == 64) && defined(TTSORT_ENABLE_RVV) && defined(__linux__)
struct ttsort_riscv_hwprobe {
    int64_t key;
    uint64_t value;
};

static inline long ttsort_riscv_hwprobe_call(struct ttsort_riscv_hwprobe *pairs, size_t count) {
    register long a0 __asm__("a0") = (long)(uintptr_t)pairs;
    register long a1 __asm__("a1") = (long)count;
    register long a2 __asm__("a2") = 0;
    register long a3 __asm__("a3") = 0;
    register long a4 __asm__("a4") = 0;
    register long a7 __asm__("a7") = 258; /* __NR_riscv_hwprobe */
    __asm__ volatile("ecall"
                     : "+r"(a0)
                     : "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a7)
                     : "memory");
    return a0;
}
#endif

#if (defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)) && \
    (defined(TTSORT_ENABLE_AVX512) || defined(TTSORT_ENABLE_AVX2) || defined(TTSORT_ENABLE_SSE42))
#if defined(__GNUC__) || defined(__clang__)
static inline void ttsort_x86_cpuid(uint32_t leaf, uint32_t subleaf,
                                    uint32_t *eax, uint32_t *ebx,
                                    uint32_t *ecx, uint32_t *edx) {
    __asm__("cpuid"
            : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
            : "a"(leaf), "c"(subleaf));
}
#if defined(TTSORT_ENABLE_AVX512) || defined(TTSORT_ENABLE_AVX2)
static inline uint64_t ttsort_x86_xgetbv0(void) {
    uint32_t lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0u));
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}
#endif
#elif defined(_MSC_VER)
static inline void ttsort_x86_cpuid(uint32_t leaf, uint32_t subleaf,
                                    uint32_t *eax, uint32_t *ebx,
                                    uint32_t *ecx, uint32_t *edx) {
    int info[4] = {0, 0, 0, 0};
    __cpuidex(info, (int)leaf, (int)subleaf);
    *eax = (uint32_t)info[0]; *ebx = (uint32_t)info[1];
    *ecx = (uint32_t)info[2]; *edx = (uint32_t)info[3];
}
#if defined(TTSORT_ENABLE_AVX512) || defined(TTSORT_ENABLE_AVX2)
static inline uint64_t ttsort_x86_xgetbv0(void) {
    return (uint64_t)_xgetbv(0);
}
#endif
#endif
#ifdef TTSORT_ENABLE_AVX2
/* Leaf-0 vendor string "AuthenticAMD": ebx="Auth", edx="enti", ecx="cAMD". */
static inline int ttsort_x86_is_amd(uint32_t ebx, uint32_t ecx, uint32_t edx) {
    return (((ebx ^ 0x68747541u) | (edx ^ 0x69746e65u) | (ecx ^ 0x444d4163u)) == 0u);
}
#endif
#endif

static const struct ttsort_vtable *ttsort_detect(void) {
#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
#if (defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER)) && \
    (defined(TTSORT_ENABLE_AVX512) || defined(TTSORT_ENABLE_AVX2) || defined(TTSORT_ENABLE_SSE42))
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    ttsort_x86_cpuid(0u, 0u, &eax, &ebx, &ecx, &edx);
    uint32_t max_leaf = eax;
#ifdef TTSORT_ENABLE_AVX2
    int is_amd = ttsort_x86_is_amd(ebx, ecx, edx);
#endif
    if (max_leaf >= 1u) {
        ttsort_x86_cpuid(1u, 0u, &eax, &ebx, &ecx, &edx);
#ifdef TTSORT_ENABLE_SSE42
        int has_sse42 = (ecx & (1u << 20)) != 0u;
#endif
#if defined(TTSORT_ENABLE_AVX512) || defined(TTSORT_ENABLE_AVX2)
        int has_osxsave = (ecx & (1u << 27)) != 0u;
        int has_avx = (ecx & (1u << 28)) != 0u;
        if ((max_leaf >= 7u) & has_osxsave & has_avx) {
            uint64_t xcr0 = ttsort_x86_xgetbv0();
            ttsort_x86_cpuid(7u, 0u, &eax, &ebx, &ecx, &edx);
#ifdef TTSORT_ENABLE_AVX512
            const uint32_t avx512_bits = (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);
            if (((xcr0 & 0xE6ULL) == 0xE6ULL) & ((ebx & avx512_bits) == avx512_bits)) return &vt_avx512;
#endif
#ifdef TTSORT_ENABLE_AVX2
            if (((xcr0 & 0x6ULL) == 0x6ULL) & ((ebx & (1u << 5)) != 0u)) return ttsort_avx2_vt[is_amd];
#endif
        }
#endif
#ifdef TTSORT_ENABLE_SSE42
        if (has_sse42) return &vt_sse42;
#endif
    }
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#ifdef TTSORT_ENABLE_SVE
#if defined(__linux__)
    /* Cache CPU SVE capability (&vt_sve); per-thread VL (128b vs >=256b vs non-pow2)
     * is resolved on every entry in ttsort_sve_check_vt(). */
    if (getauxval(AT_HWCAP) & (1UL << 22)) return &vt_sve; /* HWCAP_SVE */
#elif defined(__FreeBSD__)
    {
        unsigned long hwcap = 0;
        if (elf_aux_info(AT_HWCAP, &hwcap, sizeof hwcap) == 0 && (hwcap & (1UL << 22))) {
            return &vt_sve;
        }
    }
#elif defined(__ARM_FEATURE_SVE)
    return &vt_sve;
#endif
#endif
#ifdef TTSORT_ENABLE_NEON
    return &vt_neon;
#endif
#elif defined(__riscv) && (__riscv_xlen == 64)
#ifdef TTSORT_ENABLE_RVV
#if defined(__riscv_v)
    if (ttsort_rvv_is_pow2_vl()) {
        return &vt_rvv;
    }
#elif defined(__linux__)
    {
        struct ttsort_riscv_hwprobe pair = { 4, 0 }; /* RISCV_HWPROBE_KEY_IMA_EXT_0 */
        int has_v = 0;
        if (ttsort_riscv_hwprobe_call(&pair, 1u) == 0) {
            has_v = (pair.value & (1ULL << 2)) != 0ULL; /* RISCV_HWPROBE_IMA_V */
        } else {
            has_v = (getauxval(AT_HWCAP) & (1UL << ('v' - 'a'))) != 0UL;
        }
        if (has_v && ttsort_rvv_is_pow2_vl()) {
            return &vt_rvv;
        }
    }
#endif
#endif
#elif defined(__wasm_simd128__)
#ifdef TTSORT_ENABLE_WASM128
    return &vt_wasm128;
#endif
#endif
    return &vt_portable;
}

static const struct ttsort_vtable *ttsort_init_all(void) {
    const struct ttsort_vtable *vt = ttsort_detect();
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&ttsort_fn_int32, vt->int32_sort, __ATOMIC_RELAXED);
    __atomic_store_n(&ttsort_fn_int64, vt->int64_sort, __ATOMIC_RELAXED);
    __atomic_store_n(&ttsort_active_vt, vt, __ATOMIC_RELEASE);
#elif defined(_MSC_VER)
    *(void (*volatile *)(int32_t *, long long))&ttsort_fn_int32 = vt->int32_sort;
    *(void (*volatile *)(int64_t *, long long))&ttsort_fn_int64 = vt->int64_sort;
    _InterlockedExchangePointer((void *volatile *)&ttsort_active_vt, (void *)(uintptr_t)vt);
#else
    ttsort_fn_int32 = vt->int32_sort;
    ttsort_fn_int64 = vt->int64_sort;
    ttsort_active_vt = vt;
#endif
    return vt;
}

#if defined(__aarch64__) && defined(TTSORT_ENABLE_SVE)
static inline const struct ttsort_vtable *ttsort_sve_check_vt(const struct ttsort_vtable *vt) {
    /* SVE vector length is per-thread on Linux (prctl PR_SVE_SET_VL); resolve
     * vt_sve (>=256b), vt_sve128 (128b), or non-SVE fallback on every entry. */
    if (vt == &vt_sve) {
        if (!ttsort_sve_is_pow2_vl()) {
#ifdef TTSORT_ENABLE_NEON
            return &vt_neon;
#else
            return &vt_portable;
#endif
        }
#ifdef TTSORT_ENABLE_NEON
        if (ttsort_sve_vl_words() < 8) return &vt_sve128;
#endif
    }
    return vt;
}
#endif

static inline const struct ttsort_vtable *ttsort_get_vt(void) {
#if defined(__GNUC__) || defined(__clang__)
    const struct ttsort_vtable *vt = __atomic_load_n(&ttsort_active_vt, __ATOMIC_ACQUIRE);
    if (__builtin_expect(!vt, 0)) vt = ttsort_init_all();
#elif defined(_MSC_VER)
    const struct ttsort_vtable *vt =
        *(const struct ttsort_vtable *volatile *)&ttsort_active_vt;
    _ReadWriteBarrier();
    if (!vt) vt = ttsort_init_all();
#else
    const struct ttsort_vtable *vt = ttsort_active_vt;
    if (!vt) vt = ttsort_init_all();
#endif
#if defined(__aarch64__) && defined(TTSORT_ENABLE_SVE)
    vt = ttsort_sve_check_vt(vt);
#endif
    return vt;
}

static void ttsort_init_int32(int32_t *x, long long n) { ttsort_init_all()->int32_sort(x, n); }
static void ttsort_init_int64(int64_t *x, long long n) { ttsort_init_all()->int64_sort(x, n); }

const char *ttsort_backend_name(void) { return ttsort_get_vt()->name; }

#define DISP_SORT_PAIR(TAG, TY) \
    void ttsort_##TAG(TY *x, long long n)       { ttsort_get_vt()->TAG##_sort(x, n); } \
    void ttsort_##TAG##_down(TY *x, long long n){ ttsort_get_vt()->TAG##_down(x, n); }

DISP_SORT_PAIR(int16, int16_t)
DISP_SORT_PAIR(uint16, uint16_t)

void ttsort_int32(int32_t *x, long long n) {
#if defined(__aarch64__) && defined(TTSORT_ENABLE_SVE)
    ttsort_get_vt()->int32_sort(x, n);
#elif defined(__GNUC__) || defined(__clang__)
    __atomic_load_n(&ttsort_fn_int32, __ATOMIC_RELAXED)(x, n);
#elif defined(_MSC_VER)
    (*(void (*volatile *)(int32_t *, long long))&ttsort_fn_int32)(x, n);
#else
    ttsort_fn_int32(x, n);
#endif
}
void ttsort_int32_down(int32_t *x, long long n) { ttsort_get_vt()->int32_down(x, n); }
DISP_SORT_PAIR(uint32, uint32_t)
DISP_SORT_PAIR(float32, float)

void ttsort_int64(int64_t *x, long long n) {
#if defined(__aarch64__) && defined(TTSORT_ENABLE_SVE)
    ttsort_get_vt()->int64_sort(x, n);
#elif defined(__GNUC__) || defined(__clang__)
    __atomic_load_n(&ttsort_fn_int64, __ATOMIC_RELAXED)(x, n);
#elif defined(_MSC_VER)
    (*(void (*volatile *)(int64_t *, long long))&ttsort_fn_int64)(x, n);
#else
    ttsort_fn_int64(x, n);
#endif
}
void ttsort_int64_down(int64_t *x, long long n) { ttsort_get_vt()->int64_down(x, n); }
DISP_SORT_PAIR(uint64, uint64_t)
DISP_SORT_PAIR(float64, double)
DISP_SORT_PAIR(uint128, ttsort_u128_t)
DISP_SORT_PAIR(int128, ttsort_i128_t)

#define DISP_TOPK_PAIR(TAG, TY) \
    void ttsort_##TAG##_topk(const TY *TTSORT_RESTRICT x, long long n, \
                             long long k, TY *TTSORT_RESTRICT out) { \
        ttsort_get_vt()->TAG##_topk(x, n, k, out); \
    } \
    void ttsort_##TAG##_topk_largest(const TY *TTSORT_RESTRICT x, long long n, \
                                     long long k, TY *TTSORT_RESTRICT out) { \
        ttsort_get_vt()->TAG##_topk_largest(x, n, k, out); \
    }

DISP_TOPK_PAIR(int32, int32_t)
DISP_TOPK_PAIR(uint32, uint32_t)
DISP_TOPK_PAIR(float32, float)
DISP_TOPK_PAIR(int64, int64_t)
DISP_TOPK_PAIR(uint64, uint64_t)
DISP_TOPK_PAIR(float64, double)

long long ttsort_compact_u32(uint32_t *TTSORT_RESTRICT x,
                             const uint8_t *TTSORT_RESTRICT marks, long long n) {
    return ttsort_get_vt()->compact_u32(x, marks, n);
}
long long ttsort_compact_u64(uint64_t *TTSORT_RESTRICT x,
                             const uint8_t *TTSORT_RESTRICT marks, long long n) {
    return ttsort_get_vt()->compact_u64(x, marks, n);
}
long long ttsort_compact_bytes(void *TTSORT_RESTRICT buf,
                               const uint8_t *TTSORT_RESTRICT marks,
                               long long n, size_t elem_bytes) {
    return ttsort_get_vt()->compact_bytes(buf, marks, n, elem_bytes);
}

#define DISP_SEL_MED(TAG, TY, ZERO) \
    TY ttsort_##TAG##_select(const TY *x, long long n, long long k) { \
        return ttsort_get_vt()->TAG##_select(x, n, k); \
    } \
    TY ttsort_##TAG##_median(const TY *x, long long n) { \
        if (n <= 0) return (ZERO); \
        return ttsort_get_vt()->TAG##_select(x, n, (n - 1) / 2); \
    }

DISP_SEL_MED(int16, int16_t, 0)
DISP_SEL_MED(uint16, uint16_t, 0u)
DISP_SEL_MED(int32, int32_t, 0)
DISP_SEL_MED(uint32, uint32_t, 0u)
DISP_SEL_MED(float32, float, 0.0f)
DISP_SEL_MED(int64, int64_t, 0)
DISP_SEL_MED(uint64, uint64_t, 0ULL)
DISP_SEL_MED(float64, double, 0.0)

#define DISP_KV_PAIR(TAG, KTY, VTY) \
    void ttsort_##TAG(KTY *TTSORT_RESTRICT keys, VTY *TTSORT_RESTRICT vals, long long n) { \
        ttsort_get_vt()->TAG(keys, vals, n); \
    } \
    void ttsort_##TAG##_down(KTY *TTSORT_RESTRICT keys, VTY *TTSORT_RESTRICT vals, long long n) { \
        ttsort_get_vt()->TAG##_down(keys, vals, n); \
    }

DISP_KV_PAIR(kv_i32_u32, int32_t, uint32_t)
DISP_KV_PAIR(kv_u32_u32, uint32_t, uint32_t)
DISP_KV_PAIR(kv_f32_u32, float, uint32_t)
DISP_KV_PAIR(kv_i64_u64, int64_t, uint64_t)
DISP_KV_PAIR(kv_u64_u64, uint64_t, uint64_t)
DISP_KV_PAIR(kv_f32_u64, float, uint64_t)
DISP_KV_PAIR(kv_f64_u64, double, uint64_t)

size_t ttsort_topk_scratch_bytes(long long k, size_t elem_bytes) {
    if (k <= 32 || elem_bytes == 0u) return 0u;
    uint64_t B = 8ULL;
    while (B < (uint64_t)k) {
        if (B > (UINT64_MAX >> 2)) return 0u;
        B <<= 1;
    }
    size_t raw = ttsort_checked_mul_size(B << 1, (uint64_t)elem_bytes);
    if (raw == 0u || raw > SIZE_MAX - 7u) return 0u;
    return raw + 7u;
}

size_t ttsort_argsort_scratch_bytes(long long n, size_t elem_bytes) {
    if (n <= 1 || elem_bytes == 0u) return 0u;
    size_t raw = ttsort_checked_mul_size((uint64_t)n, (uint64_t)elem_bytes);
    if (raw == 0u || raw > SIZE_MAX - 7u) return 0u;
    return raw + 7u;
}

#define DISP_TOPK_KV(TAG, KTY, VTY) \
    void ttsort_##TAG(const KTY *TTSORT_RESTRICT keys, const VTY *TTSORT_RESTRICT vals, \
                      long long n, long long k, KTY *TTSORT_RESTRICT out_keys, \
                      VTY *TTSORT_RESTRICT out_vals, int largest, \
                      void *TTSORT_RESTRICT scratch, size_t scratch_bytes) { \
        ttsort_get_vt()->TAG(keys, vals, n, k, out_keys, out_vals, largest, scratch, scratch_bytes); \
    }

DISP_TOPK_KV(topk_kv_f32_u32, float, uint32_t)
DISP_TOPK_KV(topk_kv_f32_u64, float, uint64_t)
DISP_TOPK_KV(topk_kv_u64_u64, uint64_t, uint64_t)
DISP_TOPK_KV(topk_kv_f64_u64, double, uint64_t)
DISP_TOPK_KV(topk_kv_i32_u32, int32_t, uint32_t)

#define DISP_ARGTOPK(TAG, KTY) \
    void ttsort_##TAG(const KTY *TTSORT_RESTRICT keys, long long n, long long k, \
                      uint64_t *TTSORT_RESTRICT out_idx, int largest, \
                      void *TTSORT_RESTRICT scratch, size_t scratch_bytes) { \
        ttsort_get_vt()->TAG(keys, n, k, out_idx, largest, scratch, scratch_bytes); \
    }

DISP_ARGTOPK(argtopk_i32, int32_t)
DISP_ARGTOPK(argtopk_u32, uint32_t)
DISP_ARGTOPK(argtopk_f32, float)
DISP_ARGTOPK(argtopk_i64, int64_t)
DISP_ARGTOPK(argtopk_u64, uint64_t)
DISP_ARGTOPK(argtopk_f64, double)

#define DISP_ARGSORT(TAG, KTY) \
    void ttsort_##TAG(const KTY *TTSORT_RESTRICT keys, long long n, \
                      uint64_t *TTSORT_RESTRICT out_idx, int descending, \
                      void *TTSORT_RESTRICT scratch, size_t scratch_bytes) { \
        ttsort_get_vt()->TAG(keys, n, out_idx, descending, scratch, scratch_bytes); \
    }

DISP_ARGSORT(argsort_i32, int32_t)
DISP_ARGSORT(argsort_u32, uint32_t)
DISP_ARGSORT(argsort_f32, float)
DISP_ARGSORT(argsort_i64, int64_t)
DISP_ARGSORT(argsort_u64, uint64_t)
DISP_ARGSORT(argsort_f64, double)

#undef DISP_SORT_PAIR
#undef DISP_TOPK_PAIR
#undef DISP_SEL_MED
#undef DISP_KV_PAIR
#undef DISP_TOPK_KV
#undef DISP_ARGTOPK
#undef DISP_ARGSORT
