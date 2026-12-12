/* Runtime ISA dispatch across AVX-512, AVX2, NEON, and portable C99. */
#include "ttsort_internal.h"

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

#define MAKE_VTABLE(NAME, B) { \
    NAME, \
    ttsort_##B##_int16, ttsort_##B##_int16_down, \
    ttsort_##B##_uint16, ttsort_##B##_uint16_down, \
    ttsort_##B##_int32, ttsort_##B##_int32_down, \
    ttsort_##B##_uint32, ttsort_##B##_uint32_down, \
    ttsort_##B##_float32, ttsort_##B##_float32_down, \
    ttsort_##B##_int64, ttsort_##B##_int64_down, \
    ttsort_##B##_uint64, ttsort_##B##_uint64_down, \
    ttsort_##B##_float64, ttsort_##B##_float64_down, \
    ttsort_##B##_uint128, ttsort_##B##_uint128_down, \
    ttsort_##B##_int128, ttsort_##B##_int128_down, \
    ttsort_##B##_int32_topk, ttsort_##B##_int32_topk_largest, \
    ttsort_##B##_uint32_topk, ttsort_##B##_uint32_topk_largest, \
    ttsort_##B##_float32_topk, ttsort_##B##_float32_topk_largest, \
    ttsort_##B##_int64_topk, ttsort_##B##_int64_topk_largest, \
    ttsort_##B##_uint64_topk, ttsort_##B##_uint64_topk_largest, \
    ttsort_##B##_float64_topk, ttsort_##B##_float64_topk_largest, \
    ttsort_##B##_compact_u32, ttsort_##B##_compact_u64, ttsort_##B##_compact_bytes, \
    ttsort_##B##_int16_select, ttsort_##B##_uint16_select, \
    ttsort_##B##_int32_select, ttsort_##B##_uint32_select, ttsort_##B##_float32_select, \
    ttsort_##B##_int64_select, ttsort_##B##_uint64_select, ttsort_##B##_float64_select, \
    ttsort_##B##_kv_i32_u32, ttsort_##B##_kv_i32_u32_down, \
    ttsort_##B##_kv_u32_u32, ttsort_##B##_kv_u32_u32_down, \
    ttsort_##B##_kv_f32_u32, ttsort_##B##_kv_f32_u32_down, \
    ttsort_##B##_kv_i64_u64, ttsort_##B##_kv_i64_u64_down, \
    ttsort_##B##_kv_u64_u64, ttsort_##B##_kv_u64_u64_down, \
    ttsort_##B##_kv_f32_u64, ttsort_##B##_kv_f32_u64_down, \
    ttsort_##B##_kv_f64_u64, ttsort_##B##_kv_f64_u64_down, \
    ttsort_##B##_topk_kv_f32_u32, ttsort_##B##_topk_kv_f32_u64, \
    ttsort_##B##_topk_kv_u64_u64, ttsort_##B##_topk_kv_f64_u64, \
    ttsort_##B##_topk_kv_i32_u32, \
    ttsort_##B##_argtopk_i32, ttsort_##B##_argtopk_u32, ttsort_##B##_argtopk_f32, \
    ttsort_##B##_argtopk_i64, ttsort_##B##_argtopk_u64, ttsort_##B##_argtopk_f64, \
    ttsort_##B##_argsort_i32, ttsort_##B##_argsort_u32, ttsort_##B##_argsort_f32, \
    ttsort_##B##_argsort_i64, ttsort_##B##_argsort_u64, ttsort_##B##_argsort_f64 \
}

static const struct ttsort_vtable vt_portable = MAKE_VTABLE("portable", portable);
#ifdef TTSORT_ENABLE_AVX2
static const struct ttsort_vtable vt_avx2 = MAKE_VTABLE("avx2", avx2);
#endif
#ifdef TTSORT_ENABLE_AVX512
static const struct ttsort_vtable vt_avx512 = MAKE_VTABLE("avx512", avx512);
#endif
#ifdef TTSORT_ENABLE_NEON
static const struct ttsort_vtable vt_neon = MAKE_VTABLE("neon", neon);
#endif

static const struct ttsort_vtable *ttsort_active_vt;

static void ttsort_init_int32(int32_t *x, long long n);
static void ttsort_init_int64(int64_t *x, long long n);
static void (*ttsort_fn_int32)(int32_t *, long long) = ttsort_init_int32;
static void (*ttsort_fn_int64)(int64_t *, long long) = ttsort_init_int64;

static const struct ttsort_vtable *ttsort_detect(void) {
#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
#ifdef TTSORT_ENABLE_AVX512
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("avx512dq") &&
        __builtin_cpu_supports("avx512bw")) {
        return &vt_avx512;
    }
#endif
#ifdef TTSORT_ENABLE_AVX2
    if (__builtin_cpu_supports("avx2")) {
        return &vt_avx2;
    }
#endif
#elif defined(_MSC_VER)
    int cpu_info[4] = {0, 0, 0, 0};
    __cpuid(cpu_info, 0);
    if (cpu_info[0] >= 7) {
        __cpuid(cpu_info, 1);
        int has_osxsave = (cpu_info[2] & (1 << 27)) != 0;
        int has_avx = (cpu_info[2] & (1 << 28)) != 0;
        if (has_osxsave && has_avx) {
            unsigned __int64 xcr0 = _xgetbv(0);
            int ymm_os = (xcr0 & 0x6ULL) == 0x6ULL;
            int zmm_os = (xcr0 & 0xE6ULL) == 0xE6ULL;
            __cpuidex(cpu_info, 7, 0);
#ifdef TTSORT_ENABLE_AVX512
            if (zmm_os &&
                ((unsigned)cpu_info[1] & (1u << 16)) &&
                ((unsigned)cpu_info[1] & (1u << 17)) &&
                ((unsigned)cpu_info[1] & (1u << 30)) &&
                ((unsigned)cpu_info[1] & (1u << 31))) {
                return &vt_avx512;
            }
#endif
#ifdef TTSORT_ENABLE_AVX2
            if (ymm_os && ((unsigned)cpu_info[1] & (1u << 5))) {
                return &vt_avx2;
            }
#endif
        }
    }
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#ifdef TTSORT_ENABLE_NEON
    return &vt_neon;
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

static inline const struct ttsort_vtable *ttsort_get_vt(void) {
#if defined(__GNUC__) || defined(__clang__)
    const struct ttsort_vtable *vt = __atomic_load_n(&ttsort_active_vt, __ATOMIC_ACQUIRE);
    if (__builtin_expect(!vt, 0)) vt = ttsort_init_all();
    return vt;
#elif defined(_MSC_VER)
    const struct ttsort_vtable *vt =
        *(const struct ttsort_vtable *volatile *)&ttsort_active_vt;
    _ReadWriteBarrier();
    if (!vt) vt = ttsort_init_all();
    return vt;
#else
    if (!ttsort_active_vt) ttsort_init_all();
    return ttsort_active_vt;
#endif
}

static void ttsort_init_int32(int32_t *x, long long n) { ttsort_init_all()->int32_sort(x, n); }
static void ttsort_init_int64(int64_t *x, long long n) { ttsort_init_all()->int64_sort(x, n); }

const char *ttsort_backend_name(void) { return ttsort_get_vt()->name; }

void ttsort_int16(int16_t *x, long long n)       { ttsort_get_vt()->int16_sort(x, n); }
void ttsort_int16_down(int16_t *x, long long n)  { ttsort_get_vt()->int16_down(x, n); }
void ttsort_uint16(uint16_t *x, long long n)     { ttsort_get_vt()->uint16_sort(x, n); }
void ttsort_uint16_down(uint16_t *x, long long n){ ttsort_get_vt()->uint16_down(x, n); }

void ttsort_int32(int32_t *x, long long n) {
#if defined(__GNUC__) || defined(__clang__)
    __atomic_load_n(&ttsort_fn_int32, __ATOMIC_RELAXED)(x, n);
#elif defined(_MSC_VER)
    (*(void (*volatile *)(int32_t *, long long))&ttsort_fn_int32)(x, n);
#else
    ttsort_fn_int32(x, n);
#endif
}
void ttsort_int32_down(int32_t *x, long long n)  { ttsort_get_vt()->int32_down(x, n); }
void ttsort_uint32(uint32_t *x, long long n)     { ttsort_get_vt()->uint32_sort(x, n); }
void ttsort_uint32_down(uint32_t *x, long long n){ ttsort_get_vt()->uint32_down(x, n); }
void ttsort_float32(float *x, long long n)       { ttsort_get_vt()->float32_sort(x, n); }
void ttsort_float32_down(float *x, long long n)  { ttsort_get_vt()->float32_down(x, n); }

void ttsort_int64(int64_t *x, long long n) {
#if defined(__GNUC__) || defined(__clang__)
    __atomic_load_n(&ttsort_fn_int64, __ATOMIC_RELAXED)(x, n);
#elif defined(_MSC_VER)
    (*(void (*volatile *)(int64_t *, long long))&ttsort_fn_int64)(x, n);
#else
    ttsort_fn_int64(x, n);
#endif
}
void ttsort_int64_down(int64_t *x, long long n)  { ttsort_get_vt()->int64_down(x, n); }
void ttsort_uint64(uint64_t *x, long long n)     { ttsort_get_vt()->uint64_sort(x, n); }
void ttsort_uint64_down(uint64_t *x, long long n){ ttsort_get_vt()->uint64_down(x, n); }
void ttsort_float64(double *x, long long n)      { ttsort_get_vt()->float64_sort(x, n); }
void ttsort_float64_down(double *x, long long n) { ttsort_get_vt()->float64_down(x, n); }

void ttsort_uint128(ttsort_u128_t *x, long long n)      { ttsort_get_vt()->uint128_sort(x, n); }
void ttsort_uint128_down(ttsort_u128_t *x, long long n) { ttsort_get_vt()->uint128_down(x, n); }
void ttsort_int128(ttsort_i128_t *x, long long n)       { ttsort_get_vt()->int128_sort(x, n); }
void ttsort_int128_down(ttsort_i128_t *x, long long n)  { ttsort_get_vt()->int128_down(x, n); }

void ttsort_int32_topk(const int32_t *TTSORT_RESTRICT x, long long n,
                       long long k, int32_t *TTSORT_RESTRICT out) {
    ttsort_get_vt()->int32_topk(x, n, k, out);
}
void ttsort_int32_topk_largest(const int32_t *TTSORT_RESTRICT x, long long n,
                               long long k, int32_t *TTSORT_RESTRICT out) {
    ttsort_get_vt()->int32_topk_largest(x, n, k, out);
}
void ttsort_uint32_topk(const uint32_t *TTSORT_RESTRICT x, long long n,
                        long long k, uint32_t *TTSORT_RESTRICT out) {
    ttsort_get_vt()->uint32_topk(x, n, k, out);
}
void ttsort_uint32_topk_largest(const uint32_t *TTSORT_RESTRICT x, long long n,
                                long long k, uint32_t *TTSORT_RESTRICT out) {
    ttsort_get_vt()->uint32_topk_largest(x, n, k, out);
}
void ttsort_float32_topk(const float *TTSORT_RESTRICT x, long long n,
                         long long k, float *TTSORT_RESTRICT out) {
    ttsort_get_vt()->float32_topk(x, n, k, out);
}
void ttsort_float32_topk_largest(const float *TTSORT_RESTRICT x, long long n,
                                 long long k, float *TTSORT_RESTRICT out) {
    ttsort_get_vt()->float32_topk_largest(x, n, k, out);
}
void ttsort_int64_topk(const int64_t *TTSORT_RESTRICT x, long long n,
                       long long k, int64_t *TTSORT_RESTRICT out) {
    ttsort_get_vt()->int64_topk(x, n, k, out);
}
void ttsort_int64_topk_largest(const int64_t *TTSORT_RESTRICT x, long long n,
                               long long k, int64_t *TTSORT_RESTRICT out) {
    ttsort_get_vt()->int64_topk_largest(x, n, k, out);
}
void ttsort_uint64_topk(const uint64_t *TTSORT_RESTRICT x, long long n,
                        long long k, uint64_t *TTSORT_RESTRICT out) {
    ttsort_get_vt()->uint64_topk(x, n, k, out);
}
void ttsort_uint64_topk_largest(const uint64_t *TTSORT_RESTRICT x, long long n,
                                long long k, uint64_t *TTSORT_RESTRICT out) {
    ttsort_get_vt()->uint64_topk_largest(x, n, k, out);
}
void ttsort_float64_topk(const double *TTSORT_RESTRICT x, long long n,
                         long long k, double *TTSORT_RESTRICT out) {
    ttsort_get_vt()->float64_topk(x, n, k, out);
}
void ttsort_float64_topk_largest(const double *TTSORT_RESTRICT x, long long n,
                                 long long k, double *TTSORT_RESTRICT out) {
    ttsort_get_vt()->float64_topk_largest(x, n, k, out);
}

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

int16_t ttsort_int16_select(const int16_t *x, long long n, long long k) {
    return ttsort_get_vt()->int16_select(x, n, k);
}
uint16_t ttsort_uint16_select(const uint16_t *x, long long n, long long k) {
    return ttsort_get_vt()->uint16_select(x, n, k);
}
int32_t ttsort_int32_select(const int32_t *x, long long n, long long k) {
    return ttsort_get_vt()->int32_select(x, n, k);
}
uint32_t ttsort_uint32_select(const uint32_t *x, long long n, long long k) {
    return ttsort_get_vt()->uint32_select(x, n, k);
}
float ttsort_float32_select(const float *x, long long n, long long k) {
    return ttsort_get_vt()->float32_select(x, n, k);
}
int64_t ttsort_int64_select(const int64_t *x, long long n, long long k) {
    return ttsort_get_vt()->int64_select(x, n, k);
}
uint64_t ttsort_uint64_select(const uint64_t *x, long long n, long long k) {
    return ttsort_get_vt()->uint64_select(x, n, k);
}
double ttsort_float64_select(const double *x, long long n, long long k) {
    return ttsort_get_vt()->float64_select(x, n, k);
}

int16_t ttsort_int16_median(const int16_t *x, long long n) {
    if (n <= 0) return 0;
    return ttsort_get_vt()->int16_select(x, n, (n - 1) / 2);
}
uint16_t ttsort_uint16_median(const uint16_t *x, long long n) {
    if (n <= 0) return 0u;
    return ttsort_get_vt()->uint16_select(x, n, (n - 1) / 2);
}
int32_t ttsort_int32_median(const int32_t *x, long long n) {
    if (n <= 0) return 0;
    return ttsort_get_vt()->int32_select(x, n, (n - 1) / 2);
}
uint32_t ttsort_uint32_median(const uint32_t *x, long long n) {
    if (n <= 0) return 0u;
    return ttsort_get_vt()->uint32_select(x, n, (n - 1) / 2);
}
float ttsort_float32_median(const float *x, long long n) {
    if (n <= 0) return 0.0f;
    return ttsort_get_vt()->float32_select(x, n, (n - 1) / 2);
}
int64_t ttsort_int64_median(const int64_t *x, long long n) {
    if (n <= 0) return 0;
    return ttsort_get_vt()->int64_select(x, n, (n - 1) / 2);
}
uint64_t ttsort_uint64_median(const uint64_t *x, long long n) {
    if (n <= 0) return 0ULL;
    return ttsort_get_vt()->uint64_select(x, n, (n - 1) / 2);
}
double ttsort_float64_median(const double *x, long long n) {
    if (n <= 0) return 0.0;
    return ttsort_get_vt()->float64_select(x, n, (n - 1) / 2);
}

void ttsort_kv_i32_u32(int32_t *TTSORT_RESTRICT keys, uint32_t *TTSORT_RESTRICT vals, long long n) {
    ttsort_get_vt()->kv_i32_u32(keys, vals, n);
}
void ttsort_kv_i32_u32_down(int32_t *TTSORT_RESTRICT keys, uint32_t *TTSORT_RESTRICT vals, long long n) {
    ttsort_get_vt()->kv_i32_u32_down(keys, vals, n);
}
void ttsort_kv_u32_u32(uint32_t *TTSORT_RESTRICT keys, uint32_t *TTSORT_RESTRICT vals, long long n) {
    ttsort_get_vt()->kv_u32_u32(keys, vals, n);
}
void ttsort_kv_u32_u32_down(uint32_t *TTSORT_RESTRICT keys, uint32_t *TTSORT_RESTRICT vals, long long n) {
    ttsort_get_vt()->kv_u32_u32_down(keys, vals, n);
}
void ttsort_kv_f32_u32(float *TTSORT_RESTRICT keys, uint32_t *TTSORT_RESTRICT vals, long long n) {
    ttsort_get_vt()->kv_f32_u32(keys, vals, n);
}
void ttsort_kv_f32_u32_down(float *TTSORT_RESTRICT keys, uint32_t *TTSORT_RESTRICT vals, long long n) {
    ttsort_get_vt()->kv_f32_u32_down(keys, vals, n);
}
void ttsort_kv_i64_u64(int64_t *TTSORT_RESTRICT keys, uint64_t *TTSORT_RESTRICT vals, long long n) {
    ttsort_get_vt()->kv_i64_u64(keys, vals, n);
}
void ttsort_kv_i64_u64_down(int64_t *TTSORT_RESTRICT keys, uint64_t *TTSORT_RESTRICT vals, long long n) {
    ttsort_get_vt()->kv_i64_u64_down(keys, vals, n);
}
void ttsort_kv_u64_u64(uint64_t *TTSORT_RESTRICT keys, uint64_t *TTSORT_RESTRICT vals, long long n) {
    ttsort_get_vt()->kv_u64_u64(keys, vals, n);
}
void ttsort_kv_u64_u64_down(uint64_t *TTSORT_RESTRICT keys, uint64_t *TTSORT_RESTRICT vals, long long n) {
    ttsort_get_vt()->kv_u64_u64_down(keys, vals, n);
}
void ttsort_kv_f32_u64(float *TTSORT_RESTRICT keys, uint64_t *TTSORT_RESTRICT vals, long long n) {
    ttsort_get_vt()->kv_f32_u64(keys, vals, n);
}
void ttsort_kv_f32_u64_down(float *TTSORT_RESTRICT keys, uint64_t *TTSORT_RESTRICT vals, long long n) {
    ttsort_get_vt()->kv_f32_u64_down(keys, vals, n);
}
void ttsort_kv_f64_u64(double *TTSORT_RESTRICT keys, uint64_t *TTSORT_RESTRICT vals, long long n) {
    ttsort_get_vt()->kv_f64_u64(keys, vals, n);
}
void ttsort_kv_f64_u64_down(double *TTSORT_RESTRICT keys, uint64_t *TTSORT_RESTRICT vals, long long n) {
    ttsort_get_vt()->kv_f64_u64_down(keys, vals, n);
}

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

void ttsort_topk_kv_f32_u32(const float *TTSORT_RESTRICT keys,
                            const uint32_t *TTSORT_RESTRICT vals,
                            long long n, long long k,
                            float *TTSORT_RESTRICT out_keys,
                            uint32_t *TTSORT_RESTRICT out_vals,
                            int largest, void *TTSORT_RESTRICT scratch,
                            size_t scratch_bytes) {
    ttsort_get_vt()->topk_kv_f32_u32(keys, vals, n, k, out_keys, out_vals, largest, scratch, scratch_bytes);
}
void ttsort_topk_kv_f32_u64(const float *TTSORT_RESTRICT keys,
                            const uint64_t *TTSORT_RESTRICT vals,
                            long long n, long long k,
                            float *TTSORT_RESTRICT out_keys,
                            uint64_t *TTSORT_RESTRICT out_vals,
                            int largest, void *TTSORT_RESTRICT scratch,
                            size_t scratch_bytes) {
    ttsort_get_vt()->topk_kv_f32_u64(keys, vals, n, k, out_keys, out_vals, largest, scratch, scratch_bytes);
}
void ttsort_topk_kv_u64_u64(const uint64_t *TTSORT_RESTRICT keys,
                            const uint64_t *TTSORT_RESTRICT vals,
                            long long n, long long k,
                            uint64_t *TTSORT_RESTRICT out_keys,
                            uint64_t *TTSORT_RESTRICT out_vals,
                            int largest, void *TTSORT_RESTRICT scratch,
                            size_t scratch_bytes) {
    ttsort_get_vt()->topk_kv_u64_u64(keys, vals, n, k, out_keys, out_vals, largest, scratch, scratch_bytes);
}
void ttsort_topk_kv_f64_u64(const double *TTSORT_RESTRICT keys,
                            const uint64_t *TTSORT_RESTRICT vals,
                            long long n, long long k,
                            double *TTSORT_RESTRICT out_keys,
                            uint64_t *TTSORT_RESTRICT out_vals,
                            int largest, void *TTSORT_RESTRICT scratch,
                            size_t scratch_bytes) {
    ttsort_get_vt()->topk_kv_f64_u64(keys, vals, n, k, out_keys, out_vals, largest, scratch, scratch_bytes);
}
void ttsort_topk_kv_i32_u32(const int32_t *TTSORT_RESTRICT keys,
                            const uint32_t *TTSORT_RESTRICT vals,
                            long long n, long long k,
                            int32_t *TTSORT_RESTRICT out_keys,
                            uint32_t *TTSORT_RESTRICT out_vals,
                            int largest, void *TTSORT_RESTRICT scratch,
                            size_t scratch_bytes) {
    ttsort_get_vt()->topk_kv_i32_u32(keys, vals, n, k, out_keys, out_vals, largest, scratch, scratch_bytes);
}

void ttsort_argtopk_i32(const int32_t *TTSORT_RESTRICT keys, long long n, long long k,
                        uint64_t *TTSORT_RESTRICT out_idx, int largest,
                        void *TTSORT_RESTRICT scratch, size_t scratch_bytes) {
    ttsort_get_vt()->argtopk_i32(keys, n, k, out_idx, largest, scratch, scratch_bytes);
}
void ttsort_argtopk_u32(const uint32_t *TTSORT_RESTRICT keys, long long n, long long k,
                        uint64_t *TTSORT_RESTRICT out_idx, int largest,
                        void *TTSORT_RESTRICT scratch, size_t scratch_bytes) {
    ttsort_get_vt()->argtopk_u32(keys, n, k, out_idx, largest, scratch, scratch_bytes);
}
void ttsort_argtopk_f32(const float *TTSORT_RESTRICT keys, long long n, long long k,
                        uint64_t *TTSORT_RESTRICT out_idx, int largest,
                        void *TTSORT_RESTRICT scratch, size_t scratch_bytes) {
    ttsort_get_vt()->argtopk_f32(keys, n, k, out_idx, largest, scratch, scratch_bytes);
}
void ttsort_argtopk_i64(const int64_t *TTSORT_RESTRICT keys, long long n, long long k,
                        uint64_t *TTSORT_RESTRICT out_idx, int largest,
                        void *TTSORT_RESTRICT scratch, size_t scratch_bytes) {
    ttsort_get_vt()->argtopk_i64(keys, n, k, out_idx, largest, scratch, scratch_bytes);
}
void ttsort_argtopk_u64(const uint64_t *TTSORT_RESTRICT keys, long long n, long long k,
                        uint64_t *TTSORT_RESTRICT out_idx, int largest,
                        void *TTSORT_RESTRICT scratch, size_t scratch_bytes) {
    ttsort_get_vt()->argtopk_u64(keys, n, k, out_idx, largest, scratch, scratch_bytes);
}
void ttsort_argtopk_f64(const double *TTSORT_RESTRICT keys, long long n, long long k,
                        uint64_t *TTSORT_RESTRICT out_idx, int largest,
                        void *TTSORT_RESTRICT scratch, size_t scratch_bytes) {
    ttsort_get_vt()->argtopk_f64(keys, n, k, out_idx, largest, scratch, scratch_bytes);
}

void ttsort_argsort_i32(const int32_t *TTSORT_RESTRICT keys, long long n,
                        uint64_t *TTSORT_RESTRICT out_idx, int descending,
                        void *TTSORT_RESTRICT scratch, size_t scratch_bytes) {
    ttsort_get_vt()->argsort_i32(keys, n, out_idx, descending, scratch, scratch_bytes);
}
void ttsort_argsort_u32(const uint32_t *TTSORT_RESTRICT keys, long long n,
                        uint64_t *TTSORT_RESTRICT out_idx, int descending,
                        void *TTSORT_RESTRICT scratch, size_t scratch_bytes) {
    ttsort_get_vt()->argsort_u32(keys, n, out_idx, descending, scratch, scratch_bytes);
}
void ttsort_argsort_f32(const float *TTSORT_RESTRICT keys, long long n,
                        uint64_t *TTSORT_RESTRICT out_idx, int descending,
                        void *TTSORT_RESTRICT scratch, size_t scratch_bytes) {
    ttsort_get_vt()->argsort_f32(keys, n, out_idx, descending, scratch, scratch_bytes);
}
void ttsort_argsort_i64(const int64_t *TTSORT_RESTRICT keys, long long n,
                        uint64_t *TTSORT_RESTRICT out_idx, int descending,
                        void *TTSORT_RESTRICT scratch, size_t scratch_bytes) {
    ttsort_get_vt()->argsort_i64(keys, n, out_idx, descending, scratch, scratch_bytes);
}
void ttsort_argsort_u64(const uint64_t *TTSORT_RESTRICT keys, long long n,
                        uint64_t *TTSORT_RESTRICT out_idx, int descending,
                        void *TTSORT_RESTRICT scratch, size_t scratch_bytes) {
    ttsort_get_vt()->argsort_u64(keys, n, out_idx, descending, scratch, scratch_bytes);
}
void ttsort_argsort_f64(const double *TTSORT_RESTRICT keys, long long n,
                        uint64_t *TTSORT_RESTRICT out_idx, int descending,
                        void *TTSORT_RESTRICT scratch, size_t scratch_bytes) {
    ttsort_get_vt()->argsort_f64(keys, n, out_idx, descending, scratch, scratch_bytes);
}
