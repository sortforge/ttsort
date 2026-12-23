/* Correctness, IEEE-754, differential, and dudect timing tests for ttsort. */
#if !defined(_POSIX_C_SOURCE) && !defined(_WIN32) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 199309L
#endif
#include "ttsort.h"
#ifndef TTSORT_SHARED
#include "ttsort_internal.h"
#endif
#if defined(__aarch64__) && defined(__linux__) && defined(TTSORT_ENABLE_SVE)
#include <sys/prctl.h>
#ifndef PR_SVE_SET_VL
#define PR_SVE_SET_VL 50
#endif
#ifndef PR_SVE_GET_VL
#define PR_SVE_GET_VL 51
#endif
#ifndef PR_SVE_VL_LEN_MASK
#define PR_SVE_VL_LEN_MASK 0xffff
#endif
#endif
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <limits.h>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64))
#include <intrin.h>
static uint64_t ct_ticks(void) { unsigned int aux; _mm_lfence(); return __rdtscp(&aux); }
#elif defined(__x86_64__)
#include <x86intrin.h>
static uint64_t ct_ticks(void) { unsigned int aux; _mm_lfence(); return __rdtscp(&aux); }
#else
#include <time.h>
static uint64_t ct_ticks(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
#endif

static uint64_t rng_s = 0x243f6a8885a308d3ULL;
static uint64_t xorshift64(void) {
    uint64_t x = rng_s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return rng_s = x;
}

static int cmp_i32_asc(const void *a, const void *b) {
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return (x > y) - (x < y);
}
static int cmp_i32_desc(const void *a, const void *b) { return -cmp_i32_asc(a, b); }
static int cmp_u32_asc(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}
static int cmp_u32_desc(const void *a, const void *b) { return -cmp_u32_asc(a, b); }
static int cmp_i64_asc(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}
static int cmp_i64_desc(const void *a, const void *b) { return -cmp_i64_asc(a, b); }
static int cmp_u64_asc(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}
static int cmp_u64_desc(const void *a, const void *b) { return -cmp_u64_asc(a, b); }

static void fail(const char *msg, long long n) {
    fprintf(stderr, "FAIL: %s (n=%lld)\n", msg, n);
    exit(1);
}

static void check_i32_size(long long n, int diff_portable) {
    int32_t *a = (int32_t *)calloc((size_t)(n + 1), sizeof(int32_t));
    int32_t *b = (int32_t *)calloc((size_t)(n + 1), sizeof(int32_t));
    int32_t *c = (int32_t *)calloc((size_t)(n + 1), sizeof(int32_t));
    for (long long i = 0; i < n; i++) {
        uint64_t r = xorshift64();
        if (i == 0 && n > 2) a[i] = INT32_MIN;
        else if (i == 1 && n > 2) a[i] = INT32_MAX;
        else a[i] = (int32_t)r;
    }
    memcpy(b, a, (size_t)n * sizeof(int32_t));
    memcpy(c, a, (size_t)n * sizeof(int32_t));
    ttsort_int32(a, n);
    qsort(b, (size_t)n, sizeof(int32_t), cmp_i32_asc);
    if (n > 0 && memcmp(a, b, (size_t)n * sizeof(int32_t)) != 0) fail("ttsort_int32", n);
    if (diff_portable) {
#ifndef TTSORT_SHARED
        ttsort_portable_int32(c, n);
        if (n > 0 && memcmp(a, c, (size_t)n * sizeof(int32_t)) != 0) fail("portable diff i32", n);
#if defined(TTSORT_ENABLE_AVX2) && defined(TTSORT_ENABLE_AVX512)
        if (strcmp(ttsort_backend_name(), "avx512") == 0) {
            memcpy(c, b, (size_t)n * sizeof(int32_t));
            for (long long i = 0; i < n; i++) c[i] = (int32_t)xorshift64();
            memcpy(b, c, (size_t)n * sizeof(int32_t));
            ttsort_avx2_int32(c, n);
            qsort(b, (size_t)n, sizeof(int32_t), cmp_i32_asc);
            if (n > 0 && memcmp(c, b, (size_t)n * sizeof(int32_t)) != 0) fail("avx2 direct i32", n);
        }
#endif
#if defined(TTSORT_ENABLE_SSE42)
        if (strcmp(ttsort_backend_name(), "avx512") == 0 ||
            strcmp(ttsort_backend_name(), "avx2") == 0) {
            for (long long i = 0; i < n; i++) c[i] = (int32_t)xorshift64();
            memcpy(b, c, (size_t)n * sizeof(int32_t));
            ttsort_sse42_int32(c, n);
            qsort(b, (size_t)n, sizeof(int32_t), cmp_i32_asc);
            if (n > 0 && memcmp(c, b, (size_t)n * sizeof(int32_t)) != 0) fail("sse42 direct i32", n);
        }
#endif
#endif
    }

    for (long long i = 0; i < n; i++) a[i] = (int32_t)xorshift64();
    memcpy(b, a, (size_t)n * sizeof(int32_t));
    ttsort_int32_down(a, n);
    qsort(b, (size_t)n, sizeof(int32_t), cmp_i32_desc);
    if (n > 0 && memcmp(a, b, (size_t)n * sizeof(int32_t)) != 0) fail("ttsort_int32_down", n);

    uint32_t *ua = (uint32_t *)a, *ub = (uint32_t *)b, *uc = (uint32_t *)c;
    for (long long i = 0; i < n; i++) {
        uint64_t r = xorshift64();
        if (i == 0 && n > 4) ua[i] = 0u;
        else if (i == 1 && n > 4) ua[i] = 0x7FFFFFFFu;
        else if (i == 2 && n > 4) ua[i] = 0x80000000u;
        else if (i == 3 && n > 4) ua[i] = UINT32_MAX;
        else ua[i] = (uint32_t)r;
    }
    memcpy(ub, ua, (size_t)n * sizeof(uint32_t));
    memcpy(uc, ua, (size_t)n * sizeof(uint32_t));
    ttsort_uint32(ua, n);
    qsort(ub, (size_t)n, sizeof(uint32_t), cmp_u32_asc);
    if (n > 0 && memcmp(ua, ub, (size_t)n * sizeof(uint32_t)) != 0) fail("ttsort_uint32", n);
    if (diff_portable) {
#ifndef TTSORT_SHARED
        ttsort_portable_uint32(uc, n);
        if (n > 0 && memcmp(ua, uc, (size_t)n * sizeof(uint32_t)) != 0) fail("portable diff u32", n);
#if defined(TTSORT_ENABLE_AVX2) && defined(TTSORT_ENABLE_AVX512)
        if (strcmp(ttsort_backend_name(), "avx512") == 0) {
            for (long long i = 0; i < n; i++) uc[i] = (uint32_t)xorshift64();
            memcpy(ub, uc, (size_t)n * sizeof(uint32_t));
            ttsort_avx2_uint32(uc, n);
            qsort(ub, (size_t)n, sizeof(uint32_t), cmp_u32_asc);
            if (n > 0 && memcmp(uc, ub, (size_t)n * sizeof(uint32_t)) != 0) fail("avx2 direct u32", n);
        }
#endif
#if defined(TTSORT_ENABLE_SSE42)
        if (strcmp(ttsort_backend_name(), "avx512") == 0 ||
            strcmp(ttsort_backend_name(), "avx2") == 0) {
            for (long long i = 0; i < n; i++) uc[i] = (uint32_t)xorshift64();
            memcpy(ub, uc, (size_t)n * sizeof(uint32_t));
            ttsort_sse42_uint32(uc, n);
            qsort(ub, (size_t)n, sizeof(uint32_t), cmp_u32_asc);
            if (n > 0 && memcmp(uc, ub, (size_t)n * sizeof(uint32_t)) != 0) fail("sse42 direct u32", n);
        }
#endif
#endif
    }

    for (long long i = 0; i < n; i++) ua[i] = (uint32_t)xorshift64();
    if (n > 4) { ua[0] = 0u; ua[1] = 0x7FFFFFFFu; ua[2] = 0x80000000u; ua[3] = UINT32_MAX; }
    memcpy(ub, ua, (size_t)n * sizeof(uint32_t));
    ttsort_uint32_down(ua, n);
    qsort(ub, (size_t)n, sizeof(uint32_t), cmp_u32_desc);
    if (n > 0 && memcmp(ua, ub, (size_t)n * sizeof(uint32_t)) != 0) fail("ttsort_uint32_down", n);

    free(a); free(b); free(c);
}

static void check_i64_size(long long n, int diff_portable) {
    int64_t *a = (int64_t *)calloc((size_t)(n + 1), sizeof(int64_t));
    int64_t *b = (int64_t *)calloc((size_t)(n + 1), sizeof(int64_t));
    int64_t *c = (int64_t *)calloc((size_t)(n + 1), sizeof(int64_t));
    for (long long i = 0; i < n; i++) {
        uint64_t r = xorshift64();
        if (i == 0 && n > 2) a[i] = INT64_MIN;
        else if (i == 1 && n > 2) a[i] = INT64_MAX;
        else a[i] = (int64_t)r;
    }
    memcpy(b, a, (size_t)n * sizeof(int64_t));
    memcpy(c, a, (size_t)n * sizeof(int64_t));
    ttsort_int64(a, n);
    qsort(b, (size_t)n, sizeof(int64_t), cmp_i64_asc);
    if (n > 0 && memcmp(a, b, (size_t)n * sizeof(int64_t)) != 0) fail("ttsort_int64", n);
    if (diff_portable) {
#ifndef TTSORT_SHARED
        ttsort_portable_int64(c, n);
        if (n > 0 && memcmp(a, c, (size_t)n * sizeof(int64_t)) != 0) fail("portable diff i64", n);
#if defined(TTSORT_ENABLE_AVX2) && defined(TTSORT_ENABLE_AVX512)
        if (strcmp(ttsort_backend_name(), "avx512") == 0) {
            for (long long i = 0; i < n; i++) c[i] = (int64_t)xorshift64();
            memcpy(b, c, (size_t)n * sizeof(int64_t));
            ttsort_avx2_int64(c, n);
            qsort(b, (size_t)n, sizeof(int64_t), cmp_i64_asc);
            if (n > 0 && memcmp(c, b, (size_t)n * sizeof(int64_t)) != 0) fail("avx2 direct i64", n);
        }
#endif
#if defined(TTSORT_ENABLE_SSE42)
        if (strcmp(ttsort_backend_name(), "avx512") == 0 ||
            strcmp(ttsort_backend_name(), "avx2") == 0) {
            for (long long i = 0; i < n; i++) c[i] = (int64_t)xorshift64();
            memcpy(b, c, (size_t)n * sizeof(int64_t));
            ttsort_sse42_int64(c, n);
            qsort(b, (size_t)n, sizeof(int64_t), cmp_i64_asc);
            if (n > 0 && memcmp(c, b, (size_t)n * sizeof(int64_t)) != 0) fail("sse42 direct i64", n);
        }
#endif
#endif
    }

    for (long long i = 0; i < n; i++) a[i] = (int64_t)xorshift64();
    memcpy(b, a, (size_t)n * sizeof(int64_t));
    ttsort_int64_down(a, n);
    qsort(b, (size_t)n, sizeof(int64_t), cmp_i64_desc);
    if (n > 0 && memcmp(a, b, (size_t)n * sizeof(int64_t)) != 0) fail("ttsort_int64_down", n);

    uint64_t *ua = (uint64_t *)a, *ub = (uint64_t *)b, *uc = (uint64_t *)c;
    for (long long i = 0; i < n; i++) {
        uint64_t r = xorshift64();
        if (i == 0 && n > 4) ua[i] = 0ULL;
        else if (i == 1 && n > 4) ua[i] = 0x7FFFFFFFFFFFFFFFULL;
        else if (i == 2 && n > 4) ua[i] = 0x8000000000000000ULL;
        else if (i == 3 && n > 4) ua[i] = UINT64_MAX;
        else ua[i] = r;
    }
    memcpy(ub, ua, (size_t)n * sizeof(uint64_t));
    memcpy(uc, ua, (size_t)n * sizeof(uint64_t));
    ttsort_uint64(ua, n);
    qsort(ub, (size_t)n, sizeof(uint64_t), cmp_u64_asc);
    if (n > 0 && memcmp(ua, ub, (size_t)n * sizeof(uint64_t)) != 0) fail("ttsort_uint64", n);
    if (diff_portable) {
#ifndef TTSORT_SHARED
        ttsort_portable_uint64(uc, n);
        if (n > 0 && memcmp(ua, uc, (size_t)n * sizeof(uint64_t)) != 0) fail("portable diff u64", n);
#if defined(TTSORT_ENABLE_AVX2) && defined(TTSORT_ENABLE_AVX512)
        if (strcmp(ttsort_backend_name(), "avx512") == 0) {
            for (long long i = 0; i < n; i++) uc[i] = xorshift64();
            memcpy(ub, uc, (size_t)n * sizeof(uint64_t));
            ttsort_avx2_uint64(uc, n);
            qsort(ub, (size_t)n, sizeof(uint64_t), cmp_u64_asc);
            if (n > 0 && memcmp(uc, ub, (size_t)n * sizeof(uint64_t)) != 0) fail("avx2 direct u64", n);
        }
#endif
#if defined(TTSORT_ENABLE_SSE42)
        if (strcmp(ttsort_backend_name(), "avx512") == 0 ||
            strcmp(ttsort_backend_name(), "avx2") == 0) {
            for (long long i = 0; i < n; i++) uc[i] = xorshift64();
            memcpy(ub, uc, (size_t)n * sizeof(uint64_t));
            ttsort_sse42_uint64(uc, n);
            qsort(ub, (size_t)n, sizeof(uint64_t), cmp_u64_asc);
            if (n > 0 && memcmp(uc, ub, (size_t)n * sizeof(uint64_t)) != 0) fail("sse42 direct u64", n);
        }
#endif
#endif
    }

    for (long long i = 0; i < n; i++) ua[i] = xorshift64();
    if (n > 4) { ua[0] = 0ULL; ua[1] = 0x7FFFFFFFFFFFFFFFULL; ua[2] = 0x8000000000000000ULL; ua[3] = UINT64_MAX; }
    memcpy(ub, ua, (size_t)n * sizeof(uint64_t));
    ttsort_uint64_down(ua, n);
    qsort(ub, (size_t)n, sizeof(uint64_t), cmp_u64_desc);
    if (n > 0 && memcmp(ua, ub, (size_t)n * sizeof(uint64_t)) != 0) fail("ttsort_uint64_down", n);

    free(a); free(b); free(c);
}

static void check_floats(void) {
    float f[] = { 3.5f, -0.0f, 0.0f, -INFINITY, INFINITY, -1e20f, 1e-30f, -1e-30f, 1e20f, -3.5f, 0.0f };
    long long n = (long long)(sizeof(f) / sizeof(f[0]));
    ttsort_float32(f, n);
    for (long long i = 1; i < n; i++) {
        if (f[i - 1] > f[i]) fail("ttsort_float32 order", i);
    }
    uint32_t b_neg0, b_pos0;
    memcpy(&b_neg0, &f[4], 4);
    memcpy(&b_pos0, &f[5], 4);
    if (!(b_neg0 == 0x80000000u && b_pos0 == 0x00000000u)) fail("float32 -0.0 < +0.0", n);
    ttsort_float32_down(f, n);
    for (long long i = 1; i < n; i++) {
        if (f[i - 1] < f[i]) fail("ttsort_float32_down order", i);
    }

    double d[] = { 2.25, -0.0, 0.0, -INFINITY, INFINITY, -1e100, 1e-100, -1e-100, 1e100, -2.25 };
    long long nd = (long long)(sizeof(d) / sizeof(d[0]));
    ttsort_float64(d, nd);
    for (long long i = 1; i < nd; i++) {
        if (d[i - 1] > d[i]) fail("ttsort_float64 order", i);
    }
    ttsort_float64_down(d, nd);
    for (long long i = 1; i < nd; i++) {
        if (d[i - 1] < d[i]) fail("ttsort_float64_down order", i);
    }
}

static void check_topk_kv_median(void) {
    /* Edge cases for median & kv: duplicates, extremes, small n */
    int32_t dup32[2048];
    for (long long i = 0; i < 2048; i++) dup32[i] = (i & 1) ? INT32_MAX : INT32_MIN;
    if (ttsort_int32_median(dup32, 2048) != INT32_MIN) fail("median dup32 even", 2048);
    dup32[0] = INT32_MAX;
    if (ttsort_int32_median(dup32, 2047) != INT32_MAX) fail("median dup32 odd", 2047);

    int64_t dup64[1024];
    for (long long i = 0; i < 1024; i++) dup64[i] = (i < 512) ? INT64_MIN : INT64_MAX;
    if (ttsort_int64_median(dup64, 1024) != INT64_MIN) fail("median dup64 even", 1024);
    if (ttsort_int64_median(dup64 + 1, 1023) != INT64_MAX) fail("median dup64 odd", 1023);

    long long sizes[] = { 1, 7, 16, 63, 64, 127, 256, 761, 1024, 2048, 4096 };
    long long ks[] = { 1, 2, 3, 4, 8, 16, 32, 64, 100 };
    for (size_t si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++) {
        long long n = sizes[si];
        int32_t *x = (int32_t *)malloc((size_t)n * sizeof(int32_t));
        int32_t *ref = (int32_t *)malloc((size_t)n * sizeof(int32_t));
        for (long long i = 0; i < n; i++) x[i] = (int32_t)xorshift64();
        memcpy(ref, x, (size_t)n * sizeof(int32_t));
        qsort(ref, (size_t)n, sizeof(int32_t), cmp_i32_asc);

        if (ttsort_int32_median(x, n) != ref[(n - 1) / 2]) fail("ttsort_int32_median", n);

        for (size_t ki = 0; ki < sizeof(ks)/sizeof(ks[0]); ki++) {
            long long k = ks[ki] < n ? ks[ki] : n;
            int32_t *out = (int32_t *)malloc((size_t)k * sizeof(int32_t));
            ttsort_int32_topk(x, n, k, out);
            if (memcmp(out, ref, (size_t)k * sizeof(int32_t)) != 0) fail("ttsort_int32_topk", n);
            ttsort_int32_topk_largest(x, n, k, out);
            for (long long j = 0; j < k; j++) {
                if (out[j] != ref[n - 1 - j]) fail("ttsort_int32_topk_largest", n);
            }
            free(out);
        }

        int64_t *x64 = (int64_t *)malloc((size_t)n * sizeof(int64_t));
        int64_t *r64 = (int64_t *)malloc((size_t)n * sizeof(int64_t));
        for (long long i = 0; i < n; i++) x64[i] = (int64_t)xorshift64();
        memcpy(r64, x64, (size_t)n * sizeof(int64_t));
        qsort(r64, (size_t)n, sizeof(int64_t), cmp_i64_asc);
        if (ttsort_int64_median(x64, n) != r64[(n - 1) / 2]) fail("ttsort_int64_median", n);
        long long ks64[] = { 1, 4, 12, 32, 64 };
        for (size_t ki = 0; ki < sizeof(ks64)/sizeof(ks64[0]); ki++) {
            long long k64 = ks64[ki] < n ? ks64[ki] : n;
            int64_t *o64 = (int64_t *)malloc((size_t)k64 * sizeof(int64_t));
            ttsort_int64_topk(x64, n, k64, o64);
            if (memcmp(o64, r64, (size_t)k64 * sizeof(int64_t)) != 0) fail("ttsort_int64_topk", n);
            ttsort_int64_topk_largest(x64, n, k64, o64);
            for (long long j = 0; j < k64; j++) {
                if (o64[j] != r64[n - 1 - j]) fail("ttsort_int64_topk_largest", n);
            }
            free(o64);
        }
        free(x64); free(r64);

        uint32_t *vals = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        int32_t *keys = (int32_t *)malloc((size_t)n * sizeof(int32_t));
        for (long long i = 0; i < n; i++) { keys[i] = x[i]; vals[i] = (uint32_t)i; }
        ttsort_kv_i32_u32(keys, vals, n);
        for (long long i = 0; i < n; i++) {
            if (keys[i] != ref[i]) fail("kv keys order", n);
            if (x[vals[i]] != keys[i]) fail("kv val mapping", n);
        }
        free(vals); free(keys); free(x); free(ref);
    }
}

typedef struct {
    double m[2];
    double s[2];
    long long c[2];
} DudectStat;

static void dudect_add(DudectStat *st, int cls, double dt) {
    st->c[cls]++;
    double d = dt - st->m[cls];
    st->m[cls] += d / (double)st->c[cls];
    st->s[cls] += d * (dt - st->m[cls]);
}

static double dudect_t(const DudectStat *st) {
    double v0 = st->s[0] / (double)(st->c[0] - 1);
    double v1 = st->s[1] / (double)(st->c[1] - 1);
    return (st->m[0] - st->m[1]) / sqrt(v0 / (double)st->c[0] + v1 / (double)st->c[1] + 1e-12);
}

/* Volatile barrier prevents Clang/GCC from loop-unswitching cls == 0 into memset. */
static uint64_t dudect_class_mask(int cls) {
    volatile uint64_t m = cls ? ~0ULL : 0ULL;
    return m;
}

static double run_dudect_i32(long long n, int samples) {
    int32_t *buf = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    DudectStat st = {{0.0, 0.0}, {0.0, 0.0}, {0, 0}};
    for (int i = 0; i < samples; i++) {
        int cls = (int)(xorshift64() & 1ULL);
        uint64_t mask = dudect_class_mask(cls);
        for (long long j = 0; j < n; j++) buf[j] = (int32_t)(xorshift64() & mask);
        uint64_t t0 = ct_ticks();
        ttsort_int32(buf, n);
        double dt = (double)(ct_ticks() - t0);
        if (i >= 200) dudect_add(&st, cls, dt);
    }
    free(buf);
    return dudect_t(&st);
}

static double run_dudect_i64(long long n, int samples) {
    int64_t *buf = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    DudectStat st = {{0.0, 0.0}, {0.0, 0.0}, {0, 0}};
    for (int i = 0; i < samples; i++) {
        int cls = (int)(xorshift64() & 1ULL);
        uint64_t mask = dudect_class_mask(cls);
        for (long long j = 0; j < n; j++) buf[j] = (int64_t)(xorshift64() & mask);
        uint64_t t0 = ct_ticks();
        ttsort_int64(buf, n);
        double dt = (double)(ct_ticks() - t0);
        if (i >= 200) dudect_add(&st, cls, dt);
    }
    free(buf);
    return dudect_t(&st);
}

static double run_dudect_topk32(long long n, long long k, int samples) {
    int32_t *buf = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *out = (int32_t *)malloc((size_t)k * sizeof(int32_t));
    DudectStat st = {{0.0, 0.0}, {0.0, 0.0}, {0, 0}};
    for (int i = 0; i < samples; i++) {
        int cls = (int)(xorshift64() & 1ULL);
        uint64_t mask = dudect_class_mask(cls);
        for (long long j = 0; j < n; j++) buf[j] = (int32_t)(xorshift64() & mask);
        uint64_t t0 = ct_ticks();
        ttsort_int32_topk(buf, n, k, out);
        double dt = (double)(ct_ticks() - t0);
        if (i >= 200) dudect_add(&st, cls, dt);
    }
    free(buf);
    free(out);
    return dudect_t(&st);
}

static void assert_dudect(const char *label, double (*fn)(long long, int), long long n) {
    int sample_counts[] = { 4000, 8000, 16000 };
    double last_t = 0.0;
    for (int attempt = 0; attempt < 3; attempt++) {
        last_t = fabs(fn(n, sample_counts[attempt]));
        if (last_t < 4.5) {
            printf("dudect Welch |t| (%s): %.2f (< 4.5 PASS)\n", label, last_t);
            return;
        }
    }
    fprintf(stderr, "FAIL: dudect timing leak in %s (|t| = %.2f >= 4.5 after 3 attempts)\n",
            label, last_t);
    exit(1);
}

static double run_dudect_topk32_k8(long long n, int samples) {
    return run_dudect_topk32(n, 8, samples);
}

/* Oblivious compaction, selection, and key-value tests. */

static void check_compact(void) {
    long long sizes[144];
    size_t ns = 0;
    for (long long n = 0; n <= 128; n++) sizes[ns++] = n;
    long long extra[] = { 129, 255, 256, 257, 511, 512, 513, 761, 1024, 2048, 4096, 8192, 9000, 10000 };
    for (size_t i = 0; i < sizeof(extra) / sizeof(extra[0]); i++) sizes[ns++] = extra[i];

    for (size_t si = 0; si < ns; si++) {
        long long n = sizes[si];
        uint32_t *u32 = (uint32_t *)calloc((size_t)(n + 1), sizeof(uint32_t));
        uint32_t *u32_orig = (uint32_t *)calloc((size_t)(n + 1), sizeof(uint32_t));
        uint32_t *u32_exp = (uint32_t *)calloc((size_t)(n + 1), sizeof(uint32_t));
        uint64_t *u64 = (uint64_t *)calloc((size_t)(n + 1), sizeof(uint64_t));
        uint64_t *u64_orig = (uint64_t *)calloc((size_t)(n + 1), sizeof(uint64_t));
        uint64_t *u64_exp = (uint64_t *)calloc((size_t)(n + 1), sizeof(uint64_t));
        uint8_t  *marks = (uint8_t *)calloc((size_t)(n + 1), 1u);

        for (int pat = 0; pat < 5; pat++) {
            long long exp_m = 0;
            for (long long i = 0; i < n; i++) {
                uint8_t mv = 0;
                if (pat == 0) mv = 0;
                else if (pat == 1) mv = (i & 1) ? 0xFFu : 1u; /* non-binary truthy */
                else if (pat == 2) mv = (uint8_t)(i & 1);
                else if (pat == 3) mv = (uint8_t)((xorshift64() & 15ULL) == 0ULL);
                else mv = (uint8_t)(xorshift64() & 1ULL);
                marks[i] = mv;
                u32[i] = u32_orig[i] = (uint32_t)(i * 2654435761u + 17u);
                u64[i] = u64_orig[i] = ((uint64_t)i << 32) ^ 0xA5A5A5A5ULL;
                if (mv != 0) {
                    u32_exp[exp_m] = u32[i];
                    u64_exp[exp_m] = u64[i];
                    exp_m++;
                }
            }
            long long got32 = ttsort_compact_u32(u32, marks, n);
            if (got32 != exp_m) fail("compact_u32 count", n);
            if (exp_m > 0 && memcmp(u32, u32_exp, (size_t)exp_m * sizeof(uint32_t)) != 0)
                fail("compact_u32 stability", n);
            qsort(u32, (size_t)n, sizeof(uint32_t), cmp_u32_asc);
            qsort(u32_orig, (size_t)n, sizeof(uint32_t), cmp_u32_asc);
            if (n > 0 && memcmp(u32, u32_orig, (size_t)n * sizeof(uint32_t)) != 0)
                fail("compact_u32 bijection", n);

            long long got64 = ttsort_compact_u64(u64, marks, n);
            if (got64 != exp_m) fail("compact_u64 count", n);
            if (exp_m > 0 && memcmp(u64, u64_exp, (size_t)exp_m * sizeof(uint64_t)) != 0)
                fail("compact_u64 stability", n);
            qsort(u64, (size_t)n, sizeof(uint64_t), cmp_u64_asc);
            qsort(u64_orig, (size_t)n, sizeof(uint64_t), cmp_u64_asc);
            if (n > 0 && memcmp(u64, u64_orig, (size_t)n * sizeof(uint64_t)) != 0)
                fail("compact_u64 bijection", n);

#ifndef TTSORT_SHARED
            if (n <= 128 && pat == 4) {
                for (long long i = 0; i < n; i++) u32[i] = (uint32_t)i;
                long long pm = ttsort_portable_compact_u32(u32, marks, n);
                if (pm != exp_m) fail("portable compact_u32 count", n);
                long long idx = 0;
                for (long long i = 0; i < n; i++) {
                    if (marks[i] && u32[idx++] != (uint32_t)i) fail("portable compact_u32 stab", n);
                }
            }
#endif
        }
        free(u32); free(u32_orig); free(u32_exp);
        free(u64); free(u64_orig); free(u64_exp);
        free(marks);
    }

    /* Test compact_bytes across specialized and odd widths. */
    size_t widths[] = { 0, 1, 3, 4, 7, 8, 12, 16, 24, 32, 48, 64, 96 };
    long long bsizes[] = { 0, 1, 2, 7, 15, 16, 17, 33, 64, 127, 256, 761, 1024 };
    for (size_t wi = 0; wi < sizeof(widths) / sizeof(widths[0]); wi++) {
        size_t w = widths[wi];
        for (size_t bi = 0; bi < sizeof(bsizes) / sizeof(bsizes[0]); bi++) {
            long long n = bsizes[bi];
            uint8_t *buf = (uint8_t *)calloc((size_t)(n + 1) * (w + 1u), 1u);
            uint8_t *orig = (uint8_t *)calloc((size_t)(n + 1) * (w + 1u), 1u);
            uint8_t *marks = (uint8_t *)calloc((size_t)(n + 1), 1u);
            long long exp_m = 0;
            for (long long i = 0; i < n; i++) {
                marks[i] = (uint8_t)(xorshift64() & 1ULL);
                if (marks[i]) exp_m++;
                for (size_t b = 0; b < w; b++) {
                    buf[(size_t)i * w + b] = orig[(size_t)i * w + b] = (uint8_t)((i * 31 + (long long)b * 7) & 0xFF);
                }
            }
            long long got = ttsort_compact_bytes(buf, marks, n, w);
            if (got != exp_m) fail("compact_bytes count", n);
            if (w > 0) {
                long long pos = 0;
                for (long long i = 0; i < n; i++) {
                    if (marks[i]) {
                        if (memcmp(buf + (size_t)pos * w, orig + (size_t)i * w, w) != 0)
                            fail("compact_bytes stability", n);
                        pos++;
                    }
                }
            }
            free(buf); free(orig); free(marks);
        }
    }
}

static void check_select(void) {
    long long sizes[] = { 1, 2, 3, 7, 8, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129, 255, 256, 761, 1024, 2048 };
    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        long long n = sizes[si];
        int32_t  *i32 = (int32_t *)malloc((size_t)n * sizeof(int32_t));
        int32_t  *r_i32 = (int32_t *)malloc((size_t)n * sizeof(int32_t));
        uint32_t *u32 = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        uint32_t *r_u32 = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        float    *f32 = (float *)malloc((size_t)n * sizeof(float));
        float    *r_f32 = (float *)malloc((size_t)n * sizeof(float));
        int64_t  *i64 = (int64_t *)malloc((size_t)n * sizeof(int64_t));
        int64_t  *r_i64 = (int64_t *)malloc((size_t)n * sizeof(int64_t));
        uint64_t *u64 = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
        uint64_t *r_u64 = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
        double   *f64 = (double *)malloc((size_t)n * sizeof(double));
        double   *r_f64 = (double *)malloc((size_t)n * sizeof(double));

        for (long long i = 0; i < n; i++) {
            uint64_t r = xorshift64();
            i32[i] = (i == 0) ? INT32_MIN : ((i == 1 && n > 1) ? INT32_MAX : (int32_t)r);
            u32[i] = (i == 0) ? 0u : ((i == 1 && n > 1) ? UINT32_MAX : (uint32_t)r);
            f32[i] = (i == 0) ? -0.0f : ((i == 1 && n > 1) ? 0.0f : (float)((int32_t)r % 100000) * 0.125f);
            i64[i] = (i == 0) ? INT64_MIN : ((i == 1 && n > 1) ? INT64_MAX : (int64_t)r);
            u64[i] = (i == 0) ? 0ULL : ((i == 1 && n > 1) ? UINT64_MAX : r);
            f64[i] = (i == 0) ? -0.0 : ((i == 1 && n > 1) ? 0.0 : (double)((int64_t)r % 1000000) * 0.0625);
        }
        memcpy(r_i32, i32, (size_t)n * sizeof(int32_t)); ttsort_int32(r_i32, n);
        memcpy(r_u32, u32, (size_t)n * sizeof(uint32_t)); ttsort_uint32(r_u32, n);
        memcpy(r_f32, f32, (size_t)n * sizeof(float)); ttsort_float32(r_f32, n);
        memcpy(r_i64, i64, (size_t)n * sizeof(int64_t)); ttsort_int64(r_i64, n);
        memcpy(r_u64, u64, (size_t)n * sizeof(uint64_t)); ttsort_uint64(r_u64, n);
        memcpy(r_f64, f64, (size_t)n * sizeof(double)); ttsort_float64(r_f64, n);

        long long ks[] = { 0, 1, n / 4, (n - 1) / 2, n / 2, (3 * n) / 4, n - 1 };
        for (size_t ki = 0; ki < sizeof(ks) / sizeof(ks[0]); ki++) {
            long long k = ks[ki];
            if (k >= n) k = n - 1;
            if (ttsort_int32_select(i32, n, k) != r_i32[k]) fail("int32_select", n);
            if (ttsort_uint32_select(u32, n, k) != r_u32[k]) fail("uint32_select", n);
            float gf = ttsort_float32_select(f32, n, k);
            if (memcmp(&gf, &r_f32[k], sizeof gf) != 0) fail("float32_select", n);
            if (ttsort_int64_select(i64, n, k) != r_i64[k]) fail("int64_select", n);
            if (ttsort_uint64_select(u64, n, k) != r_u64[k]) fail("uint64_select", n);
            double gd = ttsort_float64_select(f64, n, k);
            if (memcmp(&gd, &r_f64[k], sizeof gd) != 0) fail("float64_select", n);
        }

        free(i32); free(r_i32); free(u32); free(r_u32); free(f32); free(r_f32);
        free(i64); free(r_i64); free(u64); free(r_u64); free(f64); free(r_f64);
    }
}

#define CHECK_KV_SORT(FN, KBUF, ORIG, VBUF, VT, EQ_EXPR, NAME) do {               \
    for (long long i = 0; i < n; i++) (VBUF)[i] = (VT)i;                          \
    FN((KBUF), (VBUF), n);                                                        \
    memset(seen, 0, (size_t)n);                                                   \
    for (long long i = 0; i < n; i++) {                                           \
        if (i > 0 && (KBUF)[i - 1] > (KBUF)[i]) fail(NAME " order", n);           \
        if ((VBUF)[i] >= (VT)n || seen[(VBUF)[i]] || !(EQ_EXPR))                  \
            fail(NAME " bij", n);                                                 \
        seen[(VBUF)[i]] = 1;                                                      \
    }                                                                             \
} while (0)

#define CHECK_TOPK_KV(FN, KT, ORIG, REF, VBUF, VT, OK, OV, EQ_K, EQ_V, NAME) do { \
    FN((ORIG), (VBUF), n, k, (OK), (OV), largest, sc, scb);                       \
    memset(seen, 0, (size_t)n);                                                   \
    for (long long j = 0; j < k; j++) {                                           \
        KT exp_k = largest ? (REF)[n - 1 - j] : (REF)[j];                         \
        if (!(EQ_K)) fail(NAME " key", n);                                        \
        if ((OV)[j] >= (VT)n || seen[(OV)[j]] || !(EQ_V)) fail(NAME " val", n);   \
        seen[(OV)[j]] = 1;                                                        \
    }                                                                             \
} while (0)

/* k above 100: column folds, padded blocks, and the heap or in-place fallbacks for wide blocks. */
static void check_topk_large_k(void) {
    const long long ns[] = { 66, 100, 130, 176, 177, 192, 200, 256, 300, 700, 1024, 3000, 10000 };
    const long long ks[] = { 65, 101, 128, 129, 200, 256, 500, 1000, 2000, 5000 };
    for (size_t ni = 0; ni < sizeof(ns) / sizeof(ns[0]); ni++) {
        long long n = ns[ni];
        int32_t *x = (int32_t *)malloc((size_t)n * sizeof *x), *r = (int32_t *)malloc((size_t)n * sizeof *r);
        int32_t *o = (int32_t *)malloc((size_t)n * sizeof *o);
        int64_t *x64 = (int64_t *)malloc((size_t)n * sizeof *x64), *r64 = (int64_t *)malloc((size_t)n * sizeof *r64);
        int64_t *o64 = (int64_t *)malloc((size_t)n * sizeof *o64);
        uint32_t *u = (uint32_t *)malloc((size_t)n * sizeof *u), *uo = (uint32_t *)malloc((size_t)n * sizeof *uo);
        float *f = (float *)malloc((size_t)n * sizeof *f), *fo = (float *)malloc((size_t)n * sizeof *fo);
        if (!x || !r || !o || !x64 || !r64 || !o64 || !u || !uo || !f || !fo) fail("topk large k oom", n);
        for (long long i = 0; i < n; i++) {
            uint64_t v = xorshift64();
            x[i] = r[i] = (i & 7) ? (int32_t)v : (int32_t)(v & 3u);
            x64[i] = r64[i] = (i & 7) ? (int64_t)v : (int64_t)(v & 3u);
        }
        qsort(r, (size_t)n, sizeof *r, cmp_i32_asc);
        qsort(r64, (size_t)n, sizeof *r64, cmp_i64_asc);
        for (size_t ki = 0; ki < sizeof(ks) / sizeof(ks[0]) && ks[ki] <= n; ki++) {
            long long k = ks[ki];
            ttsort_int32_topk(x, n, k, o);
            if (memcmp(o, r, (size_t)k * sizeof *o) != 0) fail("int32_topk large k", k);
            ttsort_int32_topk_largest(x, n, k, o);
            for (long long j = 0; j < k; j++) if (o[j] != r[n - 1 - j]) fail("int32_topk_largest large k", k);
            for (long long i = 0; i < n; i++) { u[i] = (uint32_t)x[i] ^ 0x80000000u; f[i] = (float)(x[i] >> 8); }
            ttsort_uint32_topk(u, n, k, uo);
            ttsort_float32_topk(f, n, k, fo);
            for (long long j = 0; j < k; j++) {
                if (uo[j] != ((uint32_t)r[j] ^ 0x80000000u)) fail("uint32_topk large k", k);
                if (fo[j] != (float)(r[j] >> 8)) fail("float32_topk large k", k);
            }
            ttsort_int64_topk(x64, n, k, o64);
            if (memcmp(o64, r64, (size_t)k * sizeof *o64) != 0) fail("int64_topk large k", k);
            ttsort_int64_topk_largest(x64, n, k, o64);
            for (long long j = 0; j < k; j++) if (o64[j] != r64[n - 1 - j]) fail("int64_topk_largest large k", k);
        }
        free(x); free(r); free(o); free(x64); free(r64); free(o64); free(u); free(uo); free(f); free(fo);
    }
}

/* Puts the k smallest keys in one column of a 4, 8 or 16-lane layout and splits them about evenly between
 * the first 2^j rows and the next, so a column sort or fold that misplaces a middle row drops one of them. */
static void check_topk_split_column(void) {
    enum { NMAX = 4 * 512 * 16 + 3 };
    int32_t *x = (int32_t *)malloc(NMAX * sizeof *x), *o = (int32_t *)malloc(512 * sizeof *o);
    int64_t *x64 = (int64_t *)malloc(NMAX * sizeof *x64), *o64 = (int64_t *)malloc(512 * sizeof *o64);
    if (!x || !o || !x64 || !o64) fail("topk split column oom", NMAX);
    for (int rows = 16; rows <= 512; rows *= 2) {
        for (int w = 4; w <= 16; w *= 2) {
            for (int c = rows / 2 - 3; c <= rows / 2 + 3; c++) {
                for (int k = rows - 2; k <= rows; k++) {
                    int n = 4 * rows * w + 3, row[1024];
                    for (int i = 0; i < n; i++) x[i] = 1000 + (int32_t)(xorshift64() >> 34);
                    for (int i = 0; i < 2 * rows; i++) row[i] = i;
                    for (int i = 0; i < 2 * rows; i++) {
                        int lo = i < rows ? 0 : rows, j = lo + (int)(xorshift64() % (uint64_t)rows), t = row[i];
                        row[i] = row[j]; row[j] = t;
                    }
                    for (int i = 0; i < k; i++) x[row[i < c ? i : rows + i - c] * w] = (i * 5) % k;
                    if (k % 5 == 0) for (int i = 0; i < k; i++) x[row[i < c ? i : rows + i - c] * w] = i;
                    for (int i = 0; i < n; i++) x64[i] = (int64_t)x[i] * 4294967297LL;
                    ttsort_int32_topk(x, n, k, o);
                    ttsort_int64_topk(x64, n, k, o64);
                    for (int i = 0; i < k; i++) {
                        if (o[i] != i) fail("int32_topk split column", k);
                        if (o64[i] != (int64_t)i * 4294967297LL) fail("int64_topk split column", k);
                    }
                    for (int i = 0; i < n; i++) { x[i] = -x[i]; x64[i] = -x64[i]; }
                    ttsort_int32_topk_largest(x, n, k, o);
                    ttsort_int64_topk_largest(x64, n, k, o64);
                    for (int i = 0; i < k; i++) {
                        if (o[i] != -i) fail("int32_topk_largest split column", k);
                        if (o64[i] != -(int64_t)i * 4294967297LL) fail("int64_topk_largest split column", k);
                    }
                }
            }
        }
    }
    free(x); free(o); free(x64); free(o64);
}

static void check_kv_and_topk_kv(void) {
    long long sizes[] = { 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 63, 64, 127, 128, 255, 256, 761, 1024, 2048, 3000, 4096, 10000,
                          5, 12, 20, 24, 40, 48, 55, 60, 80, 96, 100, 120, 160, 180, 192, 200, 240, 300, 384, 439,
                          440, 500, 512, 513, 671, 672, 700, 768, 900, 1000, 1400, 1500, 1536, 1800, 2047, 2049, 2600,
                          2700, 3072, 3711, 3712, 4000, 4097, 5000, 8193 };
    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        long long n = sizes[si];
        int32_t  *ki32 = (int32_t *)calloc((size_t)(n + 1), sizeof(int32_t));
        int32_t  *orig_i32 = (int32_t *)calloc((size_t)(n + 1), sizeof(int32_t));
        uint32_t *ku32 = (uint32_t *)calloc((size_t)(n + 1), sizeof(uint32_t));
        uint32_t *orig_u32 = (uint32_t *)calloc((size_t)(n + 1), sizeof(uint32_t));
        float    *kf32 = (float *)calloc((size_t)(n + 1), sizeof(float));
        float    *orig_f32 = (float *)calloc((size_t)(n + 1), sizeof(float));
        int64_t  *ki64 = (int64_t *)calloc((size_t)(n + 1), sizeof(int64_t));
        int64_t  *orig_i64 = (int64_t *)calloc((size_t)(n + 1), sizeof(int64_t));
        uint64_t *ku64 = (uint64_t *)calloc((size_t)(n + 1), sizeof(uint64_t));
        uint64_t *orig_u64 = (uint64_t *)calloc((size_t)(n + 1), sizeof(uint64_t));
        uint32_t *v32 = (uint32_t *)calloc((size_t)(n + 1), sizeof(uint32_t));
        uint64_t *v64 = (uint64_t *)calloc((size_t)(n + 1), sizeof(uint64_t));
        uint8_t  *seen = (uint8_t *)calloc((size_t)(n + 1), 1u);

        for (long long i = 0; i < n; i++) {
            uint64_t r = xorshift64();
            /* Mix duplicates and full range to stress tie bijection. */
            int32_t kv = (i & 3) == 0 ? (int32_t)(r & 7ULL) : (int32_t)r;
            ki32[i] = orig_i32[i] = kv;
            ku32[i] = orig_u32[i] = (uint32_t)kv;
            kf32[i] = orig_f32[i] = (i == 0) ? -0.0f : ((i == 1 && n > 1) ? 0.0f : (float)(kv % 10000) * 0.25f);
            ki64[i] = orig_i64[i] = (i & 3) == 0 ? (int64_t)(r & 7ULL) : (int64_t)r;
            ku64[i] = orig_u64[i] = (i & 3) == 0 ? (r & 7ULL) : r;
        }

        CHECK_KV_SORT(ttsort_kv_i32_u32, ki32, orig_i32, v32, uint32_t, orig_i32[v32[i]] == ki32[i], "kv_i32_u32");
        CHECK_KV_SORT(ttsort_kv_u32_u32, ku32, orig_u32, v32, uint32_t, orig_u32[v32[i]] == ku32[i], "kv_u32_u32");
        CHECK_KV_SORT(ttsort_kv_f32_u32, kf32, orig_f32, v32, uint32_t, memcmp(&orig_f32[v32[i]], &kf32[i], 4) == 0, "kv_f32_u32");
        CHECK_KV_SORT(ttsort_kv_i64_u64, ki64, orig_i64, v64, uint64_t, orig_i64[v64[i]] == ki64[i], "kv_i64_u64");
        CHECK_KV_SORT(ttsort_kv_u64_u64, ku64, orig_u64, v64, uint64_t, orig_u64[v64[i]] == ku64[i], "kv_u64_u64");
        memcpy(kf32, orig_f32, (size_t)n * sizeof(float));
        CHECK_KV_SORT(ttsort_kv_f32_u64, kf32, orig_f32, v64, uint64_t, memcmp(&orig_f32[v64[i]], &kf32[i], 4) == 0, "kv_f32_u64");

        /* topk_kv: 32+32 and 64-bit pairs x largest in {0,1} x k in {1..64}, including unaligned scratch. */
        if (n > 0 && si < 23) { /* the lengths after the first 23 are for the sorts */
            for (long long i = 0; i < n; i++) { v32[i] = (uint32_t)i; v64[i] = (uint64_t)i; }
            long long ks[] = { 1, 2, 3, 4, 8, 16, 32, 48, 64 };
            for (size_t ki = 0; ki < sizeof(ks) / sizeof(ks[0]); ki++) {
                long long k = ks[ki] < n ? ks[ki] : n;
                size_t sb = ttsort_topk_scratch_bytes(k, TTSORT_TOPK_KV_64_ELEM_BYTES);
                uint8_t *scratch = sb > 0 ? (uint8_t *)malloc(sb + 1u) : NULL;

                int32_t  ok_i32[64]; uint32_t ov_32[64];
                float    ok_f32[64]; uint64_t ov_64[64];
                uint64_t ok_u64[64];

                for (int largest = 0; largest <= 1; largest++) {
                    void *sc = ((ki & 1) && scratch) ? (void *)(scratch + 1) : NULL;
                    size_t scb = sc ? sb : 0u;

                    CHECK_TOPK_KV(ttsort_topk_kv_i32_u32, int32_t, orig_i32, ki32, v32, uint32_t,
                                  ok_i32, ov_32, ok_i32[j] == exp_k, orig_i32[ov_32[j]] == ok_i32[j], "topk_kv_i32_u32");
                    CHECK_TOPK_KV(ttsort_topk_kv_f32_u32, float, orig_f32, kf32, v32, uint32_t,
                                  ok_f32, ov_32, memcmp(&ok_f32[j], &exp_k, 4) == 0,
                                  memcmp(&orig_f32[ov_32[j]], &ok_f32[j], 4) == 0, "topk_kv_f32_u32");
                    CHECK_TOPK_KV(ttsort_topk_kv_f32_u64, float, orig_f32, kf32, v64, uint64_t,
                                  ok_f32, ov_64, memcmp(&ok_f32[j], &exp_k, 4) == 0,
                                  memcmp(&orig_f32[ov_64[j]], &ok_f32[j], 4) == 0, "topk_kv_f32_u64");
                    CHECK_TOPK_KV(ttsort_topk_kv_u64_u64, uint64_t, orig_u64, ku64, v64, uint64_t,
                                  ok_u64, ov_64, ok_u64[j] == exp_k, orig_u64[ov_64[j]] == ok_u64[j], "topk_kv_u64_u64");
                }
                free(scratch);
            }
        }

        free(ki32); free(orig_i32); free(ku32); free(orig_u32);
        free(kf32); free(orig_f32); free(ki64); free(orig_i64);
        free(ku64); free(orig_u64); free(v32); free(v64); free(seen);
    }

    /* Sentinel-collision stress test: all keys == UINT64_MAX / 0 with unique nonzero vals. */
    uint64_t all_max[100], all_v[100], ok[16], ov[16];
    for (int i = 0; i < 100; i++) { all_max[i] = UINT64_MAX; all_v[i] = (uint64_t)(i + 1); }
    ttsort_topk_kv_u64_u64(all_max, all_v, 100, 16, ok, ov, 0, NULL, 0);
    for (int i = 0; i < 16; i++) {
        if (ok[i] != UINT64_MAX || ov[i] < 1ULL || ov[i] > 100ULL) fail("topk_kv sentinel max", i);
    }
    for (int i = 0; i < 100; i++) all_max[i] = 0ULL;
    ttsort_topk_kv_u64_u64(all_max, all_v, 100, 16, ok, ov, 1, NULL, 0);
    for (int i = 0; i < 16; i++) {
        if (ok[i] != 0ULL || ov[i] < 1ULL || ov[i] > 100ULL) fail("topk_kv sentinel zero", i);
    }
}

static double run_dudect_compact_u32(long long n, int samples) {
    uint32_t *buf = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    uint8_t *marks = (uint8_t *)malloc((size_t)n);
    DudectStat st = {{0.0, 0.0}, {0.0, 0.0}, {0, 0}};
    for (int i = 0; i < samples; i++) {
        int cls = (int)(xorshift64() & 1ULL);
        uint64_t mask = dudect_class_mask(cls) & 1ULL;
        for (long long j = 0; j < n; j++) {
            buf[j] = (uint32_t)xorshift64();
            marks[j] = (uint8_t)(xorshift64() & mask);
        }
        uint64_t t0 = ct_ticks();
        (void)ttsort_compact_u32(buf, marks, n);
        double dt = (double)(ct_ticks() - t0);
        if (i >= 200) dudect_add(&st, cls, dt);
    }
    free(buf); free(marks);
    return dudect_t(&st);
}

static double run_dudect_select_i32(long long n, int samples) {
    int32_t *buf = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    DudectStat st = {{0.0, 0.0}, {0.0, 0.0}, {0, 0}};
    volatile int32_t sink = 0;
    for (int i = 0; i < samples; i++) {
        int cls = (int)(xorshift64() & 1ULL);
        uint64_t mask = dudect_class_mask(cls);
        for (long long j = 0; j < n; j++) buf[j] = (int32_t)(xorshift64() & mask);
        uint64_t t0 = ct_ticks();
        sink ^= ttsort_int32_select(buf, n, n / 2);
        double dt = (double)(ct_ticks() - t0);
        if (i >= 200) dudect_add(&st, cls, dt);
    }
    (void)sink;
    free(buf);
    return dudect_t(&st);
}

static double run_dudect_kv_i32_u32(long long n, int samples) {
    int32_t *keys = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    uint32_t *vals = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    DudectStat st = {{0.0, 0.0}, {0.0, 0.0}, {0, 0}};
    for (int i = 0; i < samples; i++) {
        int cls = (int)(xorshift64() & 1ULL);
        uint64_t mask = dudect_class_mask(cls);
        for (long long j = 0; j < n; j++) { keys[j] = (int32_t)(xorshift64() & mask); vals[j] = (uint32_t)j; }
        uint64_t t0 = ct_ticks();
        ttsort_kv_i32_u32(keys, vals, n);
        double dt = (double)(ct_ticks() - t0);
        if (i >= 200) dudect_add(&st, cls, dt);
    }
    free(keys); free(vals);
    return dudect_t(&st);
}

static double run_dudect_topk_kv_f32_u64(long long n, int samples) {
    float *keys = (float *)malloc((size_t)n * sizeof(float));
    uint64_t *vals = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    float ok[8]; uint64_t ov[8];
    DudectStat st = {{0.0, 0.0}, {0.0, 0.0}, {0, 0}};
    for (int i = 0; i < samples; i++) {
        int cls = (int)(xorshift64() & 1ULL);
        uint64_t mask = dudect_class_mask(cls);
        for (long long j = 0; j < n; j++) {
            keys[j] = (float)((int32_t)(xorshift64() & mask) % 10000) * 0.25f;
            vals[j] = (uint64_t)j;
        }
        uint64_t t0 = ct_ticks();
        ttsort_topk_kv_f32_u64(keys, vals, n, 8, ok, ov, 1, NULL, 0u);
        double dt = (double)(ct_ticks() - t0);
        if (i >= 200) dudect_add(&st, cls, dt);
    }
    free(keys); free(vals);
    return dudect_t(&st);
}

static int cmp_i16(const void *a, const void *b) {
    int x = *(const int16_t *)a, y = *(const int16_t *)b;
    return (x > y) - (x < y);
}
static int cmp_u16(const void *a, const void *b) {
    unsigned x = *(const uint16_t *)a, y = *(const uint16_t *)b;
    return (x > y) - (x < y);
}
static int cmp_u128(const void *a, const void *b) {
    const ttsort_u128_t *x = (const ttsort_u128_t *)a, *y = (const ttsort_u128_t *)b;
    if (x->hi != y->hi) return (x->hi > y->hi) - (x->hi < y->hi);
    return (x->lo > y->lo) - (x->lo < y->lo);
}
static int cmp_i128(const void *a, const void *b) {
    const ttsort_i128_t *x = (const ttsort_i128_t *)a, *y = (const ttsort_i128_t *)b;
    if (x->hi != y->hi) return (x->hi > y->hi) - (x->hi < y->hi);
    return (x->lo > y->lo) - (x->lo < y->lo);
}

static void check_int16_and_int128(void) {
    if (ttsort_int16_select(NULL, 0, 0) != 0 || ttsort_int16_median(NULL, 0) != 0)
        fail("int16 empty select/median", 0);
    if (ttsort_uint16_select(NULL, 0, 0) != 0u || ttsort_uint16_median(NULL, 0) != 0u)
        fail("uint16 empty select/median", 0);

    long long sizes16[] = { 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 192, 255, 256, 257, 384, 512, 513, 761, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768 };
    for (size_t si = 0; si < sizeof(sizes16) / sizeof(sizes16[0]); si++) {
        long long n = sizes16[si];
        size_t sz = (size_t)(n > 0 ? n : 1);
        int16_t *a16 = (int16_t *)malloc(sz * sizeof *a16);
        int16_t *r16 = (int16_t *)malloc(sz * sizeof *r16);
        uint16_t *u16 = (uint16_t *)malloc(sz * sizeof *u16);
        uint16_t *ru16 = (uint16_t *)malloc(sz * sizeof *ru16);
        for (long long i = 0; i < n; i++) {
            uint64_t r = xorshift64();
            a16[i] = r16[i] = (i == 0) ? INT16_MIN : ((i == 1) ? INT16_MAX : (int16_t)r);
            u16[i] = ru16[i] = (i == 0) ? 0u : ((i == 1) ? UINT16_MAX : (uint16_t)(r >> 16));
        }
        qsort(r16, (size_t)n, sizeof *r16, cmp_i16);
        qsort(ru16, (size_t)n, sizeof *ru16, cmp_u16);
        if (n > 0) {
            if (ttsort_int16_select(a16, n, 0) != r16[0] ||
                ttsort_int16_select(a16, n, n - 1) != r16[n - 1] ||
                ttsort_int16_median(a16, n) != r16[(n - 1) / 2]) fail("int16_select/median", n);
            if (ttsort_uint16_select(u16, n, 0) != ru16[0] ||
                ttsort_uint16_select(u16, n, n - 1) != ru16[n - 1] ||
                ttsort_uint16_median(u16, n) != ru16[(n - 1) / 2]) fail("uint16_select/median", n);
        }
        ttsort_int16(a16, n);
        if (n > 0 && memcmp(a16, r16, (size_t)n * sizeof *a16) != 0) fail("int16 asc", n);
        ttsort_int16_down(a16, n);
        for (long long i = 0; i < n; i++) if (a16[i] != r16[n - 1 - i]) fail("int16 down", n);
        ttsort_uint16(u16, n);
        if (n > 0 && memcmp(u16, ru16, (size_t)n * sizeof *u16) != 0) fail("uint16 asc", n);
        ttsort_uint16_down(u16, n);
        for (long long i = 0; i < n; i++) if (u16[i] != ru16[n - 1 - i]) fail("uint16 down", n);
        free(a16); free(r16); free(u16); free(ru16);
    }

    long long sizes128[] = { 0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 127, 128, 257, 512, 761 };
    for (size_t si = 0; si < sizeof(sizes128) / sizeof(sizes128[0]); si++) {
        long long n = sizes128[si];
        size_t sz = (size_t)(n > 0 ? n : 1);
        ttsort_u128_t *au = (ttsort_u128_t *)malloc(sz * sizeof *au);
        ttsort_u128_t *ru = (ttsort_u128_t *)malloc(sz * sizeof *ru);
        ttsort_i128_t *ai = (ttsort_i128_t *)malloc(sz * sizeof *ai);
        ttsort_i128_t *ri = (ttsort_i128_t *)malloc(sz * sizeof *ri);
        for (long long i = 0; i < n; i++) {
            uint64_t r0 = xorshift64(), r1 = xorshift64();
            /* Force frequent hi collisions to stress lo tie-breaking. */
            uint64_t hi_u = (i & 3) == 0 ? (r1 & 3ULL) : r1;
            int64_t  hi_i = (i & 3) == 0 ? ((int64_t)(r1 & 3ULL) - 2) : (int64_t)r1;
            if (i == 0) { hi_u = UINT64_MAX; r0 = UINT64_MAX; hi_i = INT64_MIN; }
            if (i == 1) { hi_u = 0ULL; r0 = 0ULL; hi_i = INT64_MAX; }
            au[i].lo = ru[i].lo = r0; au[i].hi = ru[i].hi = hi_u;
            ai[i].lo = ri[i].lo = r0; ai[i].hi = ri[i].hi = hi_i;
        }
        qsort(ru, (size_t)n, sizeof *ru, cmp_u128);
        qsort(ri, (size_t)n, sizeof *ri, cmp_i128);
        ttsort_uint128(au, n);
        if (n > 0 && memcmp(au, ru, (size_t)n * sizeof *au) != 0) fail("uint128 asc", n);
        ttsort_uint128_down(au, n);
        for (long long i = 0; i < n; i++)
            if (au[i].hi != ru[n - 1 - i].hi || au[i].lo != ru[n - 1 - i].lo) fail("uint128 down", n);
        ttsort_int128(ai, n);
        if (n > 0 && memcmp(ai, ri, (size_t)n * sizeof *ai) != 0) fail("int128 asc", n);
        ttsort_int128_down(ai, n);
        for (long long i = 0; i < n; i++)
            if (ai[i].hi != ri[n - 1 - i].hi || ai[i].lo != ri[n - 1 - i].lo) fail("int128 down", n);
        free(au); free(ru); free(ai); free(ri);
    }
}

static void check_api_symmetry_and_arg(void) {
    /* Empty medians. */
    if (ttsort_uint32_median(NULL, 0) != 0u || ttsort_uint64_median(NULL, 0) != 0ULL)
        fail("empty u32/u64 median", 0);
    if (ttsort_float32_median(NULL, 0) != 0.0f || ttsort_float64_median(NULL, 0) != 0.0)
        fail("empty f32/f64 median", 0);

    long long sizes[] = { 0, 1, 2, 7, 16, 33, 64, 129, 257, 300, 1100 };
    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        long long n = sizes[si];
        size_t sz = (size_t)(n > 0 ? n : 1);
        int32_t  *i32 = (int32_t *)malloc(sz * sizeof *i32), *si32 = (int32_t *)malloc(sz * sizeof *si32);
        uint32_t *u32 = (uint32_t *)malloc(sz * sizeof *u32), *su32 = (uint32_t *)malloc(sz * sizeof *su32);
        float    *f32 = (float *)malloc(sz * sizeof *f32),   *sf32 = (float *)malloc(sz * sizeof *sf32);
        int64_t  *i64 = (int64_t *)malloc(sz * sizeof *i64), *si64 = (int64_t *)malloc(sz * sizeof *si64);
        uint64_t *u64 = (uint64_t *)malloc(sz * sizeof *u64), *su64 = (uint64_t *)malloc(sz * sizeof *su64);
        double   *f64 = (double *)malloc(sz * sizeof *f64),  *sf64 = (double *)malloc(sz * sizeof *sf64);
        uint32_t *v32 = (uint32_t *)malloc(sz * sizeof *v32);
        uint64_t *v64 = (uint64_t *)malloc(sz * sizeof *v64);
        uint8_t  *seen = (uint8_t *)malloc(sz);

        for (long long i = 0; i < n; i++) {
            uint64_t r = xorshift64();
            i32[i] = si32[i] = (i & 3) == 0 ? (int32_t)(r & 7ULL) : (int32_t)r;
            u32[i] = su32[i] = (i & 3) == 0 ? (uint32_t)(r & 7ULL) : (uint32_t)(r >> 16);
            i64[i] = si64[i] = (i & 3) == 0 ? (int64_t)(r & 7ULL) : (int64_t)r;
            u64[i] = su64[i] = (i & 3) == 0 ? (r & 7ULL) : r;
            f32[i] = sf32[i] = (float)((int32_t)r % 10000) * 0.125f;
            f64[i] = sf64[i] = (double)((int64_t)r % 10000) * 0.125;
        }
        if (n >= 6) {
            uint32_t nn32 = 0xFFFFFFFFu, pn32 = 0x7FC00001u;
            uint64_t nn64 = 0xFFFFFFFFFFFFFFFFULL, pn64 = 0x7FF8000000000001ULL;
            memcpy(&f32[0], &nn32, 4); memcpy(&f32[1], &pn32, 4);
            f32[2] = -0.0f; f32[3] = 0.0f; f32[4] = -INFINITY; f32[5] = INFINITY;
            memcpy(&f64[0], &nn64, 8); memcpy(&f64[1], &pn64, 8);
            f64[2] = -0.0; f64[3] = 0.0; f64[4] = -INFINITY; f64[5] = INFINITY;
            memcpy(sf32, f32, (size_t)n * sizeof(float));
            memcpy(sf64, f64, (size_t)n * sizeof(double));
        }
        ttsort_int32(si32, n); ttsort_uint32(su32, n); ttsort_float32(sf32, n);
        ttsort_int64(si64, n); ttsort_uint64(su64, n); ttsort_float64(sf64, n);

        if (n > 0) {
            /* Unsigned and float medians. */
            if (ttsort_uint32_median(u32, n) != su32[(n - 1) / 2]) fail("uint32_median", n);
            if (ttsort_uint64_median(u64, n) != su64[(n - 1) / 2]) fail("uint64_median", n);
            float mf32 = ttsort_float32_median(f32, n);
            double mf64 = ttsort_float64_median(f64, n);
            if (memcmp(&mf32, &sf32[(n - 1) / 2], 4) != 0) fail("float32_median", n);
            if (memcmp(&mf64, &sf64[(n - 1) / 2], 8) != 0) fail("float64_median", n);

            /* Unsigned and float topk / topk_largest across k = 1..129. */
            long long ks[] = { 1, 2, 3, 4, 8, 16, 32, 33, 48, 64, 65, 129 };
            for (size_t ki = 0; ki < sizeof(ks) / sizeof(ks[0]); ki++) {
                if (ki > 0 && ks[ki - 1] >= n) break;
                long long k = ks[ki] < n ? ks[ki] : n;
                uint32_t ou32[129]; float of32[129]; uint64_t ou64[129]; double of64[129];
                ttsort_uint32_topk(u32, n, k, ou32);
                if (memcmp(ou32, su32, (size_t)k * sizeof *ou32) != 0) fail("uint32_topk", n);
                ttsort_uint32_topk_largest(u32, n, k, ou32);
                for (long long j = 0; j < k; j++) if (ou32[j] != su32[n - 1 - j]) fail("uint32_topk_largest", n);

                ttsort_float32_topk(f32, n, k, of32);
                if (memcmp(of32, sf32, (size_t)k * sizeof *of32) != 0) fail("float32_topk", n);
                ttsort_float32_topk_largest(f32, n, k, of32);
                for (long long j = 0; j < k; j++)
                    if (memcmp(&of32[j], &sf32[n - 1 - j], 4) != 0) fail("float32_topk_largest", n);

                ttsort_uint64_topk(u64, n, k, ou64);
                if (memcmp(ou64, su64, (size_t)k * sizeof *ou64) != 0) fail("uint64_topk", n);
                ttsort_uint64_topk_largest(u64, n, k, ou64);
                for (long long j = 0; j < k; j++) if (ou64[j] != su64[n - 1 - j]) fail("uint64_topk_largest", n);

                ttsort_float64_topk(f64, n, k, of64);
                if (memcmp(of64, sf64, (size_t)k * sizeof *of64) != 0) fail("float64_topk", n);
                ttsort_float64_topk_largest(f64, n, k, of64);
                for (long long j = 0; j < k; j++)
                    if (memcmp(&of64[j], &sf64[n - 1 - j], 8) != 0) fail("float64_topk_largest", n);

                /* topk_kv_f64_u64 + argtopk all 6 types (both unaligned scratch + wipe and NULL fallback). */
                uint64_t oidx[129];
                size_t sb = ttsort_topk_scratch_bytes(k, TTSORT_TOPK_KV_64_ELEM_BYTES);
                uint8_t *scbuf = sb > 0 ? (uint8_t *)malloc(sb + 1u) : NULL;
                for (long long j = 0; j < n; j++) v64[j] = (uint64_t)j;
                for (int use_sc = 0; use_sc <= (scbuf ? 1 : 0); use_sc++) {
                    void *sc = (use_sc && scbuf) ? (void *)(scbuf + 1) : NULL;
                    size_t scb = sc ? sb : 0u;
                    for (int largest = 0; largest <= 1; largest++) {
                        if (sc) memset(sc, 0xA5, scb);
                        ttsort_topk_kv_f64_u64(f64, v64, n, k, of64, oidx, largest, sc, scb);
                        if (sc && k > 32) {
                            size_t pad = (size_t)((0u - (uintptr_t)sc) & 7u);
                            const uint8_t *p = (const uint8_t *)sc + pad;
                            for (size_t b = 0; b < (size_t)k * sizeof(double); b++)
                                if (p[b] != 0u) fail("topk_kv_f64_u64 scratch not wiped", n);
                        }
                        memset(seen, 0, sz);
                        for (long long j = 0; j < k; j++) {
                            double exp = largest ? sf64[n - 1 - j] : sf64[j];
                            if (memcmp(&of64[j], &exp, 8) != 0 || oidx[j] >= (uint64_t)n ||
                                seen[oidx[j]] || memcmp(&f64[oidx[j]], &of64[j], 8) != 0)
                                fail("topk_kv_f64_u64", n);
                            seen[oidx[j]] = 1u;
                        }
                        #define CHECK_ARGTOPK(FN, ARR, REF, EQ) do { \
                            if (sc) memset(sc, 0xA5, scb); \
                            FN(ARR, n, k, oidx, largest, sc, scb); \
                            if (sc && k > 32) { \
                                size_t pad = (size_t)((0u - (uintptr_t)sc) & 7u); \
                                const uint8_t *p = (const uint8_t *)sc + pad; \
                                for (size_t b = 0; b < (size_t)k * sizeof(uint64_t); b++) \
                                    if (p[b] != 0u) fail(#FN " scratch not wiped", n); \
                            } \
                            memset(seen, 0, sz); \
                            for (long long j = 0; j < k; j++) { \
                                if (oidx[j] >= (uint64_t)n || seen[oidx[j]]) fail(#FN " idx", n); \
                                seen[oidx[j]] = 1u; \
                                long long rj = largest ? (n - 1 - j) : j; \
                                if (!(EQ)) fail(#FN " key", n); \
                            } \
                        } while (0)
                        CHECK_ARGTOPK(ttsort_argtopk_i32, i32, si32, i32[oidx[j]] == si32[rj]);
                        CHECK_ARGTOPK(ttsort_argtopk_u32, u32, su32, u32[oidx[j]] == su32[rj]);
                        CHECK_ARGTOPK(ttsort_argtopk_f32, f32, sf32, memcmp(&f32[oidx[j]], &sf32[rj], 4) == 0);
                        CHECK_ARGTOPK(ttsort_argtopk_i64, i64, si64, i64[oidx[j]] == si64[rj]);
                        CHECK_ARGTOPK(ttsort_argtopk_u64, u64, su64, u64[oidx[j]] == su64[rj]);
                        CHECK_ARGTOPK(ttsort_argtopk_f64, f64, sf64, memcmp(&f64[oidx[j]], &sf64[rj], 8) == 0);
                        #undef CHECK_ARGTOPK
                    }
                }
                free(scbuf);
            }
        }

        /* kv_f64_u64 asc + all 7 kv_*_down. */
        double *kf64_w = (double *)malloc(sz * sizeof *kf64_w);
        int32_t *ki32_w = (int32_t *)malloc(sz * sizeof *ki32_w);
        uint32_t *ku32_w = (uint32_t *)malloc(sz * sizeof *ku32_w);
        float *kf32_w = (float *)malloc(sz * sizeof *kf32_w);
        int64_t *ki64_w = (int64_t *)malloc(sz * sizeof *ki64_w);
        uint64_t *ku64_w = (uint64_t *)malloc(sz * sizeof *ku64_w);
        if (n > 0) {
            memcpy(kf64_w, f64, (size_t)n * sizeof(double));
            for (long long i = 0; i < n; i++) v64[i] = (uint64_t)i;
            ttsort_kv_f64_u64(kf64_w, v64, n);
            memset(seen, 0, sz);
            for (long long i = 0; i < n; i++) {
                if (v64[i] >= (uint64_t)n || seen[v64[i]] ||
                    memcmp(&kf64_w[i], &sf64[i], 8) != 0 ||
                    memcmp(&f64[v64[i]], &kf64_w[i], 8) != 0) fail("kv_f64_u64", n);
                seen[v64[i]] = 1u;
            }
            #define CHECK_KV_DOWN(FN, WRK, ORIG, REF, VALS, VTY, EQ_REF, EQ_PAIR) do { \
                memcpy(WRK, ORIG, (size_t)n * sizeof(*(ORIG))); \
                for (long long i = 0; i < n; i++) VALS[i] = (VTY)i; \
                FN(WRK, VALS, n); \
                memset(seen, 0, sz); \
                for (long long i = 0; i < n; i++) { \
                    if (VALS[i] >= (VTY)n || seen[VALS[i]] || !(EQ_REF) || !(EQ_PAIR)) fail(#FN, n); \
                    seen[VALS[i]] = 1u; \
                } \
            } while (0)
            CHECK_KV_DOWN(ttsort_kv_i32_u32_down, ki32_w, i32, si32, v32, uint32_t,
                          ki32_w[i] == si32[n - 1 - i], i32[v32[i]] == ki32_w[i]);
            CHECK_KV_DOWN(ttsort_kv_u32_u32_down, ku32_w, u32, su32, v32, uint32_t,
                          ku32_w[i] == su32[n - 1 - i], u32[v32[i]] == ku32_w[i]);
            CHECK_KV_DOWN(ttsort_kv_f32_u32_down, kf32_w, f32, sf32, v32, uint32_t,
                          memcmp(&kf32_w[i], &sf32[n - 1 - i], 4) == 0,
                          memcmp(&f32[v32[i]], &kf32_w[i], 4) == 0);
            CHECK_KV_DOWN(ttsort_kv_i64_u64_down, ki64_w, i64, si64, v64, uint64_t,
                          ki64_w[i] == si64[n - 1 - i], i64[v64[i]] == ki64_w[i]);
            CHECK_KV_DOWN(ttsort_kv_u64_u64_down, ku64_w, u64, su64, v64, uint64_t,
                          ku64_w[i] == su64[n - 1 - i], u64[v64[i]] == ku64_w[i]);
            CHECK_KV_DOWN(ttsort_kv_f32_u64_down, kf32_w, f32, sf32, v64, uint64_t,
                          memcmp(&kf32_w[i], &sf32[n - 1 - i], 4) == 0,
                          memcmp(&f32[v64[i]], &kf32_w[i], 4) == 0);
            CHECK_KV_DOWN(ttsort_kv_f64_u64_down, kf64_w, f64, sf64, v64, uint64_t,
                          memcmp(&kf64_w[i], &sf64[n - 1 - i], 8) == 0,
                          memcmp(&f64[v64[i]], &kf64_w[i], 8) == 0);
            #undef CHECK_KV_DOWN
        }

        /* argsort all 6 types (ascending + descending, with unaligned scratch + NULL fallback, verify wipe). */
        size_t sb8 = ttsort_argsort_scratch_bytes(n, sizeof(uint64_t));
        uint8_t *sc_as = sb8 > 0 ? (uint8_t *)malloc(sb8 + 1u) : NULL;
        for (int desc = 0; desc <= 1; desc++) {
            for (int use_sc = 0; use_sc <= 1; use_sc++) {
                void *sc = (use_sc && sc_as) ? (void *)(sc_as + 1) : NULL;
                size_t scb = sc ? sb8 : 0u;
                #define CHECK_ARGSORT(FN, ARR, REF, EBYTES, EQ) do { \
                    if (sc) memset(sc, 0xA5, scb); \
                    FN(ARR, n, v64, desc, sc, scb); \
                    if (sc && n > 1) { \
                        size_t pad = (size_t)((0u - (uintptr_t)sc) & 7u); \
                        const uint8_t *p = (const uint8_t *)sc + pad; \
                        size_t used = (size_t)n * (EBYTES); \
                        for (size_t b = 0; b < used; b++) \
                            if (p[b] != 0u) fail(#FN " scratch not wiped", n); \
                    } \
                    memset(seen, 0, sz); \
                    for (long long i = 0; i < n; i++) { \
                        if (v64[i] >= (uint64_t)n || seen[v64[i]]) fail(#FN " perm", n); \
                        seen[v64[i]] = 1u; \
                        long long ri = desc ? (n - 1 - i) : i; \
                        if (!(EQ)) fail(#FN " order", n); \
                    } \
                } while (0)
                CHECK_ARGSORT(ttsort_argsort_i32, i32, si32, sizeof(int32_t), i32[v64[i]] == si32[ri]);
                CHECK_ARGSORT(ttsort_argsort_u32, u32, su32, sizeof(uint32_t), u32[v64[i]] == su32[ri]);
                CHECK_ARGSORT(ttsort_argsort_f32, f32, sf32, sizeof(float), memcmp(&f32[v64[i]], &sf32[ri], 4) == 0);
                CHECK_ARGSORT(ttsort_argsort_i64, i64, si64, sizeof(int64_t), i64[v64[i]] == si64[ri]);
                CHECK_ARGSORT(ttsort_argsort_u64, u64, su64, sizeof(uint64_t), u64[v64[i]] == su64[ri]);
                CHECK_ARGSORT(ttsort_argsort_f64, f64, sf64, sizeof(double), memcmp(&f64[v64[i]], &sf64[ri], 8) == 0);
                #undef CHECK_ARGSORT
            }
        }
        free(sc_as);
        free(kf64_w); free(ki32_w); free(ku32_w); free(kf32_w); free(ki64_w); free(ku64_w);
        free(i32); free(si32); free(u32); free(su32); free(f32); free(sf32);
        free(i64); free(si64); free(u64); free(su64); free(f64); free(sf64);
        free(v32); free(v64); free(seen);
    }
}

static double run_dudect_int16(long long n, int samples) {
    int16_t *buf = (int16_t *)malloc((size_t)n * sizeof(int16_t));
    DudectStat st = {{0.0, 0.0}, {0.0, 0.0}, {0, 0}};
    for (int i = 0; i < samples; i++) {
        int cls = (int)(xorshift64() & 1ULL);
        uint64_t mask = dudect_class_mask(cls);
        for (long long j = 0; j < n; j++) buf[j] = (int16_t)(xorshift64() & mask);
        uint64_t t0 = ct_ticks();
        ttsort_int16(buf, n);
        double dt = (double)(ct_ticks() - t0);
        if (i >= 200) dudect_add(&st, cls, dt);
    }
    free(buf);
    return dudect_t(&st);
}

static double run_dudect_uint128(long long n, int samples) {
    ttsort_u128_t *buf = (ttsort_u128_t *)malloc((size_t)n * sizeof(ttsort_u128_t));
    DudectStat st = {{0.0, 0.0}, {0.0, 0.0}, {0, 0}};
    for (int i = 0; i < samples; i++) {
        int cls = (int)(xorshift64() & 1ULL);
        uint64_t mask = dudect_class_mask(cls);
        for (long long j = 0; j < n; j++) {
            buf[j].lo = xorshift64() & mask;
            buf[j].hi = xorshift64() & mask;
        }
        uint64_t t0 = ct_ticks();
        ttsort_uint128(buf, n);
        double dt = (double)(ct_ticks() - t0);
        if (i >= 200) dudect_add(&st, cls, dt);
    }
    free(buf);
    return dudect_t(&st);
}

static double run_dudect_f32_topk(long long n, int samples) {
    float *buf = (float *)malloc((size_t)n * sizeof(float));
    float out[8];
    DudectStat st = {{0.0, 0.0}, {0.0, 0.0}, {0, 0}};
    for (int i = 0; i < samples; i++) {
        int cls = (int)(xorshift64() & 1ULL);
        uint64_t mask = dudect_class_mask(cls);
        for (long long j = 0; j < n; j++)
            buf[j] = (float)((int32_t)(xorshift64() & mask) % 10000) * 0.25f;
        uint64_t t0 = ct_ticks();
        ttsort_float32_topk_largest(buf, n, 8, out);
        double dt = (double)(ct_ticks() - t0);
        if (i >= 200) dudect_add(&st, cls, dt);
    }
    free(buf);
    return dudect_t(&st);
}

static double run_dudect_argtopk_f32(long long n, int samples) {
    float *keys = (float *)malloc((size_t)n * sizeof(float));
    uint64_t out[8];
    DudectStat st = {{0.0, 0.0}, {0.0, 0.0}, {0, 0}};
    for (int i = 0; i < samples; i++) {
        int cls = (int)(xorshift64() & 1ULL);
        uint64_t mask = dudect_class_mask(cls);
        for (long long j = 0; j < n; j++)
            keys[j] = (float)((int32_t)(xorshift64() & mask) % 10000) * 0.25f;
        uint64_t t0 = ct_ticks();
        ttsort_argtopk_f32(keys, n, 8, out, 1, NULL, 0u);
        double dt = (double)(ct_ticks() - t0);
        if (i >= 200) dudect_add(&st, cls, dt);
    }
    free(keys);
    return dudect_t(&st);
}

static double run_dudect_argsort_f32(long long n, int samples) {
    float *keys = (float *)malloc((size_t)n * sizeof(float));
    uint64_t *idx = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    size_t sb = ttsort_argsort_scratch_bytes(n, sizeof(float));
    void *sc = malloc(sb);
    DudectStat st = {{0.0, 0.0}, {0.0, 0.0}, {0, 0}};
    for (int i = 0; i < samples; i++) {
        int cls = (int)(xorshift64() & 1ULL);
        uint64_t mask = dudect_class_mask(cls);
        for (long long j = 0; j < n; j++)
            keys[j] = (float)((int32_t)(xorshift64() & mask) % 10000) * 0.25f;
        uint64_t t0 = ct_ticks();
        ttsort_argsort_f32(keys, n, idx, 1, sc, sb);
        double dt = (double)(ct_ticks() - t0);
        if (i >= 200) dudect_add(&st, cls, dt);
    }
    free(keys); free(idx); free(sc);
    return dudect_t(&st);
}

static uint32_t f32_ord_key(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t m = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ m;
}

static uint64_t f64_ord_key(double d) {
    uint64_t u;
    memcpy(&u, &d, 8);
    uint64_t m = (u & 0x8000000000000000ULL) ? 0xFFFFFFFFFFFFFFFFULL : 0x8000000000000000ULL;
    return u ^ m;
}

static long long wrap_compact_u32(uint32_t *x, const uint8_t *m, long long n) { return ttsort_compact_u32(x, m, n); }
static long long wrap_compact_u64(uint64_t *x, const uint8_t *m, long long n) { return ttsort_compact_u64(x, m, n); }
static long long wrap_compact_bytes(void *x, const uint8_t *m, long long n, size_t eb) { return ttsort_compact_bytes(x, m, n, eb); }

static void check_compact_exact_u32(long long (*fn)(uint32_t *, const uint8_t *, long long),
                                    long long n, const uint8_t *marks, const char *ctx) {
    uint32_t *buf = (uint32_t *)malloc((size_t)n * sizeof *buf);
    uint32_t *exp = (uint32_t *)malloc((size_t)n * sizeof *exp);
    if (!buf || !exp) fail(ctx, n);
    long long m = 0;
    for (long long i = 0; i < n; i++) {
        uint32_t v = 0x9E3779B9u ^ ((uint32_t)i * 2654435761u);
        buf[i] = v;
        if (marks[i]) exp[m++] = v;
    }
    if (fn(buf, marks, n) != m) fail(ctx, n);
    if (m > 0 && memcmp(buf, exp, (size_t)m * sizeof *buf) != 0) fail(ctx, n);
    free(buf); free(exp);
}

static void check_compact_exact_u64(long long (*fn)(uint64_t *, const uint8_t *, long long),
                                    long long n, const uint8_t *marks, const char *ctx) {
    uint64_t *buf = (uint64_t *)malloc((size_t)n * sizeof *buf);
    uint64_t *exp = (uint64_t *)malloc((size_t)n * sizeof *exp);
    if (!buf || !exp) fail(ctx, n);
    long long m = 0;
    for (long long i = 0; i < n; i++) {
        uint64_t v = 0xD1B54A32D192ED03ULL ^ ((uint64_t)i * 0x9E3779B97F4A7C15ULL);
        buf[i] = v;
        if (marks[i]) exp[m++] = v;
    }
    if (fn(buf, marks, n) != m) fail(ctx, n);
    if (m > 0 && memcmp(buf, exp, (size_t)m * sizeof *buf) != 0) fail(ctx, n);
    free(buf); free(exp);
}

static void check_compact_exact_bytes(long long (*fn)(void *, const uint8_t *, long long, size_t),
                                      long long n, size_t eb, size_t off,
                                      const uint8_t *marks, const char *ctx) {
    uint8_t *raw = (uint8_t *)malloc((size_t)n * eb + off + 8u);
    uint8_t *exp = (uint8_t *)malloc((size_t)n * eb + 1u);
    if (!raw || !exp) fail(ctx, n);
    uint8_t *p = raw + off;
    long long m = 0;
    for (long long i = 0; i < n; i++) {
        uint64_t h = 0xBF58476D1CE4E5B9ULL ^ ((uint64_t)i * 0x94D049BB133111EBULL);
        for (size_t b = 0; b < eb; b++) {
            uint8_t byte = (uint8_t)((h >> ((b & 7u) * 8u)) ^ (uint64_t)(b * 31u + 7u));
            p[(size_t)i * eb + b] = byte;
            if (marks[i]) exp[(size_t)m * eb + b] = byte;
        }
        if (marks[i]) m++;
    }
    if (fn(p, marks, n, eb) != m) fail(ctx, n);
    if (m > 0 && memcmp(p, exp, (size_t)m * eb) != 0) fail(ctx, n);
    free(raw); free(exp);
}

static void check_large_thresholds(void) {
    /* 4-bit bit-sliced selection engine (crosses 4M AVX2 / 262k AVX-512 / 65k NEON + odd tail). */
    const long long sel_n = (1LL << 22) + 1LL;
    const long long sel_k = sel_n / 2;
    {
        int32_t *a32 = (int32_t *)malloc((size_t)sel_n * sizeof *a32);
        if (!a32) fail("oom sel32", sel_n);
        for (long long i = 0; i < sel_n; i++) {
            uint64_t r = xorshift64();
            a32[i] = (i == 0) ? INT32_MIN : ((i == 1) ? INT32_MAX : (int32_t)r);
        }
        int32_t gi = ttsort_int32_select(a32, sel_n, sel_k);
        long long lt = 0, eq = 0;
        for (long long i = 0; i < sel_n; i++) { lt += (a32[i] < gi); eq += (a32[i] == gi); }
        if (!(lt <= sel_k && sel_k < lt + eq)) fail("select32_4b i32", sel_n);

        uint32_t *u32 = (uint32_t *)a32;
        uint32_t gu = ttsort_uint32_select(u32, sel_n, sel_k);
        lt = 0; eq = 0;
        for (long long i = 0; i < sel_n; i++) { lt += (u32[i] < gu); eq += (u32[i] == gu); }
        if (!(lt <= sel_k && sel_k < lt + eq)) fail("select32_4b u32", sel_n);

        float *f32 = (float *)a32;
        f32[0] = -0.0f; f32[1] = 0.0f;
        float gf = ttsort_float32_select(f32, sel_n, sel_k);
        uint32_t gfk = f32_ord_key(gf);
        lt = 0; eq = 0;
        for (long long i = 0; i < sel_n; i++) {
            uint32_t k_i = f32_ord_key(f32[i]);
            lt += (k_i < gfk); eq += (k_i == gfk);
        }
        if (!(lt <= sel_k && sel_k < lt + eq)) fail("select32_4b f32", sel_n);
        /* Also test exact multiple of 64 (no tail) for select32_4b. */
        const long long sel_even = 1LL << 22;
        int32_t gie = ttsort_int32_select(a32, sel_even, sel_k);
        lt = 0; eq = 0;
        for (long long i = 0; i < sel_even; i++) { lt += (a32[i] < gie); eq += (a32[i] == gie); }
        if (!(lt <= sel_k && sel_k < lt + eq)) fail("select32_4b exact", sel_even);
        free(a32);
    }
    {
        int64_t *a64 = (int64_t *)malloc((size_t)sel_n * sizeof *a64);
        if (!a64) fail("oom sel64", sel_n);
        for (long long i = 0; i < sel_n; i++) {
            uint64_t r = xorshift64();
            a64[i] = (i == 0) ? INT64_MIN : ((i == 1) ? INT64_MAX : (int64_t)r);
        }
        int64_t gi = ttsort_int64_select(a64, sel_n, sel_k);
        long long lt = 0, eq = 0;
        for (long long i = 0; i < sel_n; i++) { lt += (a64[i] < gi); eq += (a64[i] == gi); }
        if (!(lt <= sel_k && sel_k < lt + eq)) fail("select64_4b i64", sel_n);

        uint64_t *u64 = (uint64_t *)a64;
        uint64_t gu = ttsort_uint64_select(u64, sel_n, sel_k);
        lt = 0; eq = 0;
        for (long long i = 0; i < sel_n; i++) { lt += (u64[i] < gu); eq += (u64[i] == gu); }
        if (!(lt <= sel_k && sel_k < lt + eq)) fail("select64_4b u64", sel_n);

        double *f64 = (double *)a64;
        f64[0] = -0.0; f64[1] = 0.0;
        double gd = ttsort_float64_select(f64, sel_n, sel_k);
        uint64_t gdk = f64_ord_key(gd);
        lt = 0; eq = 0;
        for (long long i = 0; i < sel_n; i++) {
            uint64_t k_i = f64_ord_key(f64[i]);
            lt += (k_i < gdk); eq += (k_i == gdk);
        }
        if (!(lt <= sel_k && sel_k < lt + eq)) fail("select64_4b f64", sel_n);

        /* Also test exact multiple of 64 (no tail) for select64_4b. */
        const long long sel_even = 1LL << 22;
        int64_t gie = ttsort_int64_select(a64, sel_even, sel_k);
        lt = 0; eq = 0;
        for (long long i = 0; i < sel_even; i++) { lt += (a64[i] < gie); eq += (a64[i] == gie); }
        if (!(lt <= sel_k && sel_k < lt + eq)) fail("select64_4b exact", sel_even);
        free(a64);
    }

    /* Select edge cases: n <= 0 and k >= n / k < 0 clamping across all 8 scalar types. */
    {
        int16_t s16[4] = { 30, -5, 10, 20 };
        uint16_t su16[4] = { 30u, 5u, 10u, 20u };
        int32_t s32[4] = { 30, -5, 10, 20 };
        uint32_t su32[4] = { 30u, 5u, 10u, 20u };
        float sf32[4] = { 3.0f, -0.0f, 0.0f, 1.0f };
        int64_t s64[4] = { 30, -5, 10, 20 };
        uint64_t su64[4] = { 30ULL, 5ULL, 10ULL, 20ULL };
        double sf64[4] = { 3.0, -0.0, 0.0, 1.0 };
        if (ttsort_int16_select(NULL, 0, 0) != 0 || ttsort_uint16_select(NULL, 0, 0) != 0u ||
            ttsort_int32_select(NULL, 0, 0) != 0 || ttsort_uint32_select(NULL, 0, 0) != 0u ||
            ttsort_float32_select(NULL, 0, 0) != 0.0f || ttsort_int64_select(NULL, 0, 0) != 0 ||
            ttsort_uint64_select(NULL, 0, 0) != 0ULL || ttsort_float64_select(NULL, 0, 0) != 0.0)
            fail("select empty", 0);
        if (ttsort_int16_select(s16, 4, 99) != 30 || ttsort_int16_select(s16, 4, -3) != -5 ||
            ttsort_uint16_select(su16, 4, 99) != 30u ||
            ttsort_int32_select(s32, 4, 99) != 30 || ttsort_int32_select(s32, 4, -3) != -5 ||
            ttsort_uint32_select(su32, 4, 99) != 30u || ttsort_float32_select(sf32, 4, 99) != 3.0f ||
            ttsort_int64_select(s64, 4, 99) != 30 || ttsort_int64_select(s64, 4, -3) != -5 ||
            ttsort_uint64_select(su64, 4, 99) != 30ULL || ttsort_float64_select(sf64, 4, 99) != 3.0)
            fail("select clamp", 4);
        /* Public descending no-op edge cases (n <= 1). */
        ttsort_uint32_down(NULL, 0); ttsort_uint32_down(su32, 1);
        ttsort_float32_down(NULL, 0); ttsort_float32_down(sf32, 1);
        ttsort_uint64_down(NULL, 0); ttsort_uint64_down(su64, 1);
        ttsort_float64_down(NULL, 0); ttsort_float64_down(sf64, 1);
    }

    /* Uncached compaction (size > 8192) + aligned/unaligned compact_bytes 4B/8B/12B exact payload oracle. */
    {
        const long long cn = 16385;
        uint8_t *marks = (uint8_t *)malloc((size_t)cn);
        if (!marks) fail("oom compact large", cn);
        for (long long i = 0; i < cn; i++)
            marks[i] = (uint8_t)((xorshift64() & 3ULL) == 0ULL ? ((i & 1) ? 0x80u : 1u) : 0u);
        check_compact_exact_u32(wrap_compact_u32, cn, marks, "compact_u32 uncached exact");
        check_compact_exact_u64(wrap_compact_u64, cn, marks, "compact_u64 uncached exact");

        size_t widths[3] = { 4u, 8u, 12u };
        for (int wi = 0; wi < 3; wi++) {
            size_t eb = widths[wi];
            long long n = (eb == 12u) ? cn : 129;
            for (size_t off = 0; off <= 1u; off++)
                check_compact_exact_bytes(wrap_compact_bytes, n, eb, off, marks, "compact_bytes large exact");
        }
        free(marks);
    }

    /* Large power-of-2 sorts (131072, 262144) asc + desc: hits in-place permute & blocked VPM. */
    {
        long long bigs[3] = { 131072, 262144, 524288 };
        for (int bi = 0; bi < 3; bi++) {
            long long n = bigs[bi];
            int32_t *a32 = (int32_t *)malloc((size_t)n * sizeof *a32);
            int64_t *a64 = (int64_t *)malloc((size_t)n * sizeof *a64);
            if (!a32 || !a64) fail("oom big sort", n);
            uint64_t x32 = 0, x64 = 0;
            for (long long i = 0; i < n; i++) {
                uint64_t r = xorshift64();
                a32[i] = (int32_t)r; x32 ^= (uint32_t)a32[i];
                a64[i] = (int64_t)r; x64 ^= (uint64_t)a64[i];
            }
            ttsort_int32(a32, n);
            uint64_t c32 = 0;
            for (long long i = 0; i < n; i++) {
                c32 ^= (uint32_t)a32[i];
                if (i > 0 && a32[i - 1] > a32[i]) fail("big i32 asc", n);
            }
            if (c32 != x32) fail("big i32 asc xor", n);
            ttsort_int32_down(a32, n);
            for (long long i = 1; i < n; i++)
                if (a32[i - 1] < a32[i]) fail("big i32 desc", n);

            uint32_t *u32 = (uint32_t *)a32;
            ttsort_uint32(u32, n);
            uint64_t cu32 = 0;
            for (long long i = 0; i < n; i++) {
                cu32 ^= u32[i];
                if (i > 0 && u32[i - 1] > u32[i]) fail("big u32 asc", n);
            }
            if (cu32 != x32) fail("big u32 asc xor", n);
            ttsort_uint32_down(u32, n);
            cu32 = 0;
            for (long long i = 0; i < n; i++) {
                cu32 ^= u32[i];
                if (i > 0 && u32[i - 1] < u32[i]) fail("big u32 desc", n);
            }
            if (cu32 != x32) fail("big u32 desc xor", n);

            ttsort_int64(a64, n);
            uint64_t c64 = 0;
            for (long long i = 0; i < n; i++) {
                c64 ^= (uint64_t)a64[i];
                if (i > 0 && a64[i - 1] > a64[i]) fail("big i64 asc", n);
            }
            if (c64 != x64) fail("big i64 asc xor", n);
            ttsort_int64_down(a64, n);
            for (long long i = 1; i < n; i++)
                if (a64[i - 1] < a64[i]) fail("big i64 desc", n);
            free(a32); free(a64);
        }
    }

    /* Large-k topk & topk_kv (hits stack/heap/noalloc in-place fallbacks & scratch edge cases). */
    {
        const long long n = 600, k = 513;
        int32_t *i32 = (int32_t *)malloc((size_t)n * sizeof *i32);
        int32_t *ri32 = (int32_t *)malloc((size_t)n * sizeof *ri32);
        int32_t *oi32 = (int32_t *)malloc((size_t)k * sizeof *oi32);
        float *f32 = (float *)malloc((size_t)n * sizeof *f32);
        float *rf32 = (float *)malloc((size_t)n * sizeof *rf32);
        float *of32 = (float *)malloc((size_t)k * sizeof *of32);
        int64_t *i64 = (int64_t *)malloc((size_t)n * sizeof *i64);
        int64_t *ri64 = (int64_t *)malloc((size_t)n * sizeof *ri64);
        int64_t *oi64 = (int64_t *)malloc((size_t)k * sizeof *oi64);
        uint32_t *v32 = (uint32_t *)malloc((size_t)n * sizeof *v32);
        uint32_t *ov32 = (uint32_t *)malloc((size_t)k * sizeof *ov32);
        if (!i32 || !ri32 || !oi32 || !f32 || !rf32 || !of32 || !i64 || !ri64 || !oi64 || !v32 || !ov32)
            fail("oom large k", n);
        for (long long i = 0; i < n; i++) {
            uint64_t r = xorshift64();
            i32[i] = ri32[i] = (int32_t)r;
            f32[i] = rf32[i] = (float)((int32_t)r % 10000) * 0.25f;
            i64[i] = ri64[i] = (int64_t)r;
            v32[i] = (uint32_t)i;
        }
        ttsort_int32(ri32, n);
        ttsort_float32(rf32, n);
        ttsort_int64(ri64, n);

        ttsort_int32_topk(i32, n, k, oi32);
        if (memcmp(oi32, ri32, (size_t)k * sizeof(int32_t)) != 0) fail("large-k i32 topk", k);
        ttsort_float32_topk(f32, n, k, of32);
        if (memcmp(of32, rf32, (size_t)k * sizeof(float)) != 0) fail("large-k f32 topk", k);
        ttsort_int64_topk(i64, n, k, oi64);
        if (memcmp(oi64, ri64, (size_t)k * sizeof(int64_t)) != 0) fail("large-k i64 topk", k);

        /* AVX-512 k32 (k<=32, n=600) & k64 (k<=64, n=2100 > 64*16) streaming tails + 3stage_8_down (N=10000). */
        {
            const long long tn = 2100;
            int32_t *ti32 = (int32_t *)malloc((size_t)tn * sizeof *ti32);
            int32_t *tri32 = (int32_t *)malloc((size_t)tn * sizeof *tri32);
            float *tf32 = (float *)malloc((size_t)tn * sizeof *tf32);
            float *trf32 = (float *)malloc((size_t)tn * sizeof *trf32);
            double *tf64 = (double *)malloc((size_t)tn * sizeof *tf64);
            double *trf64 = (double *)malloc((size_t)tn * sizeof *trf64);
            int32_t *toi32 = (int32_t *)malloc(64u * sizeof *toi32);
            float *tof32 = (float *)malloc(64u * sizeof *tof32);
            double *tof64 = (double *)malloc(64u * sizeof *tof64);
            int32_t *d10k = (int32_t *)malloc(10000u * sizeof *d10k);
            int32_t *r10k = (int32_t *)malloc(10000u * sizeof *r10k);
            if (!ti32 || !tri32 || !tf32 || !trf32 || !tf64 || !trf64 || !toi32 || !tof32 || !tof64 || !d10k || !r10k)
                fail("oom avx512 tk", tn);
            for (long long i = 0; i < tn; i++) {
                uint64_t r = xorshift64();
                ti32[i] = tri32[i] = (int32_t)r;
                tf32[i] = trf32[i] = (float)((int32_t)r % 10000) * 0.25f;
                tf64[i] = trf64[i] = (double)tf32[i];
            }
            ttsort_float32_topk(tf32, 600, 20, tof32);
            ttsort_float32(trf32, 600);
            if (memcmp(tof32, trf32, 20u * sizeof *tof32) != 0) fail("avx512 tk_k32_tail", 600);
            memcpy(trf32, tf32, (size_t)tn * sizeof *tf32);
            qsort(tri32, (size_t)tn, sizeof *tri32, cmp_i32_asc);
            ttsort_float32(trf32, tn);
            ttsort_float64(trf64, tn);
            ttsort_float32_topk(tf32, tn, 20, tof32);
            if (memcmp(tof32, trf32, 20u * sizeof *tof32) != 0) fail("avx512 tk_k32_f32", tn);
            ttsort_int32_topk(ti32, tn, 48, toi32);
            ttsort_float32_topk(tf32, tn, 48, tof32);
            ttsort_float64_topk(tf64, tn, 48, tof64);
            if (memcmp(toi32, tri32, 48u * sizeof *toi32) != 0) fail("avx512 tk_k64_i32", tn);
            if (memcmp(tof32, trf32, 48u * sizeof *tof32) != 0) fail("avx512 tk_k64_f32", tn);
            if (memcmp(tof64, trf64, 48u * sizeof *tof64) != 0) fail("avx512 tk_k64_f64", tn);
            for (long long i = 0; i < 10000; i++) d10k[i] = r10k[i] = (int32_t)xorshift64();
            ttsort_int32(d10k, 10000);
            qsort(r10k, 10000u, sizeof *r10k, cmp_i32_asc);
            if (memcmp(d10k, r10k, 10000u * sizeof *d10k) != 0) fail("int32 10000", 10000);
            free(ti32); free(tri32); free(tf32); free(trf32); free(tf64); free(trf64);
            free(toi32); free(tof32); free(tof64); free(d10k); free(r10k);
        }

        /* Also exercise n > 2*B streaming path with large k = 513 (B = 1024, n = 2100). */
        const long long n2 = 2100;
        int32_t *s32 = (int32_t *)malloc((size_t)n2 * sizeof *s32);
        int32_t *rs32 = (int32_t *)malloc((size_t)n2 * sizeof *rs32);
        float *sf32 = (float *)malloc((size_t)n2 * sizeof *sf32);
        float *rsf32 = (float *)malloc((size_t)n2 * sizeof *rsf32);
        if (!s32 || !rs32 || !sf32 || !rsf32) fail("oom stream k", n2);
        for (long long i = 0; i < n2; i++) {
            uint64_t r = xorshift64();
            s32[i] = rs32[i] = (int32_t)r;
            sf32[i] = rsf32[i] = (float)((int32_t)r % 10000) * 0.25f;
        }
        ttsort_int32(rs32, n2);
        ttsort_float32(rsf32, n2);
        ttsort_int32_topk(s32, n2, k, oi32);
        if (memcmp(oi32, rs32, (size_t)k * sizeof(int32_t)) != 0) fail("stream-k i32 topk", k);
        ttsort_float32_topk(sf32, n2, k, of32);
        if (memcmp(of32, rsf32, (size_t)k * sizeof(float)) != 0) fail("stream-k f32 topk", k);
        free(s32); free(rs32); free(sf32); free(rsf32);

        /* topk_kv pk32 with k = 257 (exceeds stack_buf[256]) + tiny unaligned scratch (pad >= scratch_bytes). */
        uint8_t tiny_sc[16];
        void *unaligned_tiny = (void *)(tiny_sc + 1);
        const long long kk = 257;
        ttsort_topk_kv_i32_u32(i32, v32, n, kk, oi32, ov32, 0, unaligned_tiny, 4u);
        if (memcmp(oi32, ri32, (size_t)kk * sizeof(int32_t)) != 0) fail("large-k topk_kv_i32_u32", kk);
        ttsort_topk_kv_f32_u32(f32, v32, n, kk, of32, ov32, 1, NULL, 0u);
        for (long long j = 0; j < kk; j++) {
            if (memcmp(&of32[j], &rf32[n - 1 - j], 4u) != 0) fail("large-k topk_kv_f32_u32", kk);
        }

        /* Scratch-sizing edge & overflow checks. */
        if (ttsort_topk_scratch_bytes(0, 8) != 0u || ttsort_topk_scratch_bytes(32, 8) != 0u ||
            ttsort_topk_scratch_bytes(64, 0) != 0u || ttsort_topk_scratch_bytes(LLONG_MAX, 16) != 0u ||
            ttsort_argsort_scratch_bytes(1, 8) != 0u || ttsort_argsort_scratch_bytes(64, 0) != 0u ||
            ttsort_argsort_scratch_bytes(LLONG_MAX, 16) != 0u)
            fail("scratch_bytes overflow/edge", 0);

        free(i32); free(ri32); free(oi32); free(f32); free(rf32); free(of32);
        free(i64); free(ri64); free(oi64); free(v32); free(ov32);
    }
}

#ifndef TTSORT_SHARED
#define CHECK_BACKEND_SUITE(B) do { \
    const long long bn = 135; \
    static int16_t a16[135], r16[135]; static uint16_t u16[135], ru16[135]; \
    static int32_t a32[135], r32[135], o32[135]; static uint32_t u32[135], ru32[135], ou32[135], v32[135], ov32[135]; \
    static float f32[135], rf32[135], of32[135]; \
    static int64_t a64[135], r64[135], o64[135]; static uint64_t u64[135], ru64[135], ou64[135], v64[135], ov64[135]; \
    static double f64[135], rf64[135], of64[135]; \
    static ttsort_i128_t i128[135], ri128[135]; static ttsort_u128_t u128[135], ru128[135]; \
    static uint8_t marks[135]; static uint8_t recs[135 * 16]; static uint8_t rrecs[135 * 16]; \
    for (long long i = 0; i < bn; i++) { \
        uint64_t r0 = xorshift64(), r1 = xorshift64(); \
        a16[i] = r16[i] = (int16_t)r0; u16[i] = ru16[i] = (uint16_t)r1; \
        a32[i] = r32[i] = (int32_t)r0; u32[i] = ru32[i] = (uint32_t)r1; \
        f32[i] = rf32[i] = (i == 0) ? -0.0f : ((i == 1) ? 0.0f : (float)((int32_t)r0 % 1000) * 0.25f); \
        a64[i] = r64[i] = (int64_t)r0; u64[i] = ru64[i] = r1; \
        f64[i] = rf64[i] = (i == 0) ? -0.0 : ((i == 1) ? 0.0 : (double)((int64_t)r0 % 1000) * 0.25); \
        i128[i].lo = ri128[i].lo = r0; i128[i].hi = ri128[i].hi = (int64_t)r1; \
        u128[i].lo = ru128[i].lo = r0; u128[i].hi = ru128[i].hi = r1; \
        v32[i] = (uint32_t)i; v64[i] = (uint64_t)i; \
        marks[i] = (uint8_t)((r0 & 3ULL) == 0ULL ? 0x80u : 0u); \
        for (size_t b = 0; b < 16u; b++) recs[(size_t)i * 16u + b] = rrecs[(size_t)i * 16u + b] = (uint8_t)(r0 + b); \
    } \
    /* Sorts asc & desc */ \
    ttsort_##B##_int16(a16, bn); ttsort_int16(r16, bn); \
    if (memcmp(a16, r16, sizeof a16) != 0) fail(#B " int16", bn); \
    ttsort_##B##_int16_down(a16, bn); ttsort_int16_down(r16, bn); \
    if (memcmp(a16, r16, sizeof a16) != 0) fail(#B " int16_down", bn); \
    ttsort_##B##_uint16(u16, bn); ttsort_uint16(ru16, bn); \
    if (memcmp(u16, ru16, sizeof u16) != 0) fail(#B " uint16", bn); \
    ttsort_##B##_uint16_down(u16, bn); ttsort_uint16_down(ru16, bn); \
    if (memcmp(u16, ru16, sizeof u16) != 0) fail(#B " uint16_down", bn); \
    ttsort_##B##_int32(a32, bn); ttsort_int32(r32, bn); \
    if (memcmp(a32, r32, sizeof a32) != 0) fail(#B " int32", bn); \
    ttsort_##B##_int32_down(a32, bn); ttsort_int32_down(r32, bn); \
    if (memcmp(a32, r32, sizeof a32) != 0) fail(#B " int32_down", bn); \
    ttsort_##B##_uint32(u32, bn); ttsort_uint32(ru32, bn); \
    if (memcmp(u32, ru32, sizeof u32) != 0) fail(#B " uint32", bn); \
    ttsort_##B##_uint32_down(u32, bn); ttsort_uint32_down(ru32, bn); \
    if (memcmp(u32, ru32, sizeof u32) != 0) fail(#B " uint32_down", bn); \
    ttsort_##B##_float32(f32, bn); ttsort_float32(rf32, bn); \
    if (memcmp(f32, rf32, sizeof f32) != 0) fail(#B " float32", bn); \
    ttsort_##B##_float32_down(f32, bn); ttsort_float32_down(rf32, bn); \
    if (memcmp(f32, rf32, sizeof f32) != 0) fail(#B " float32_down", bn); \
    ttsort_##B##_int64(a64, bn); ttsort_int64(r64, bn); \
    if (memcmp(a64, r64, sizeof a64) != 0) fail(#B " int64", bn); \
    ttsort_##B##_int64_down(a64, bn); ttsort_int64_down(r64, bn); \
    if (memcmp(a64, r64, sizeof a64) != 0) fail(#B " int64_down", bn); \
    ttsort_##B##_uint64(u64, bn); ttsort_uint64(ru64, bn); \
    if (memcmp(u64, ru64, sizeof u64) != 0) fail(#B " uint64", bn); \
    ttsort_##B##_uint64_down(u64, bn); ttsort_uint64_down(ru64, bn); \
    if (memcmp(u64, ru64, sizeof u64) != 0) fail(#B " uint64_down", bn); \
    ttsort_##B##_float64(f64, bn); ttsort_float64(rf64, bn); \
    if (memcmp(f64, rf64, sizeof f64) != 0) fail(#B " float64", bn); \
    ttsort_##B##_float64_down(f64, bn); ttsort_float64_down(rf64, bn); \
    if (memcmp(f64, rf64, sizeof f64) != 0) fail(#B " float64_down", bn); \
    ttsort_##B##_int128(i128, bn); ttsort_int128(ri128, bn); \
    if (memcmp(i128, ri128, sizeof i128) != 0) fail(#B " int128", bn); \
    ttsort_##B##_int128_down(i128, bn); ttsort_int128_down(ri128, bn); \
    if (memcmp(i128, ri128, sizeof i128) != 0) fail(#B " int128_down", bn); \
    ttsort_##B##_uint128(u128, bn); ttsort_uint128(ru128, bn); \
    if (memcmp(u128, ru128, sizeof u128) != 0) fail(#B " uint128", bn); \
    ttsort_##B##_uint128_down(u128, bn); ttsort_uint128_down(ru128, bn); \
    if (memcmp(u128, ru128, sizeof u128) != 0) fail(#B " uint128_down", bn); \
    /* Select (empty + normal + clamp) */ \
    if (ttsort_##B##_int16_select(a16, bn, 17) != ttsort_int16_select(a16, bn, 17) || \
        ttsort_##B##_uint16_select(u16, bn, 17) != ttsort_uint16_select(u16, bn, 17) || \
        ttsort_##B##_int32_select(a32, bn, 17) != ttsort_int32_select(a32, bn, 17) || \
        ttsort_##B##_uint32_select(u32, bn, 17) != ttsort_uint32_select(u32, bn, 17) || \
        ttsort_##B##_int64_select(a64, bn, 17) != ttsort_int64_select(a64, bn, 17) || \
        ttsort_##B##_uint64_select(u64, bn, 17) != ttsort_uint64_select(u64, bn, 17)) \
        fail(#B " select int", bn); \
    { float g1 = ttsort_##B##_float32_select(f32, bn, 17), g2 = ttsort_float32_select(f32, bn, 17); \
      double d1 = ttsort_##B##_float64_select(f64, bn, 17), d2 = ttsort_float64_select(f64, bn, 17); \
      if (memcmp(&g1, &g2, 4) != 0 || memcmp(&d1, &d2, 8) != 0) fail(#B " select float", bn); } \
    /* Top-k small + large */ \
    { long long bks[2] = { 8, 65 }; \
      for (int ki = 0; ki < 2; ki++) { long long k = bks[ki]; \
        ttsort_##B##_int32_topk(a32, bn, k, o32); ttsort_int32_topk(a32, bn, k, r32); \
        if (memcmp(o32, r32, (size_t)k * 4u) != 0) fail(#B " i32 topk", k); \
        ttsort_##B##_int32_topk_largest(a32, bn, k, o32); ttsort_int32_topk_largest(a32, bn, k, r32); \
        if (memcmp(o32, r32, (size_t)k * 4u) != 0) fail(#B " i32 topk_l", k); \
        ttsort_##B##_uint32_topk(u32, bn, k, ou32); ttsort_uint32_topk(u32, bn, k, ru32); \
        if (memcmp(ou32, ru32, (size_t)k * 4u) != 0) fail(#B " u32 topk", k); \
        ttsort_##B##_uint32_topk_largest(u32, bn, k, ou32); ttsort_uint32_topk_largest(u32, bn, k, ru32); \
        if (memcmp(ou32, ru32, (size_t)k * 4u) != 0) fail(#B " u32 topk_l", k); \
        ttsort_##B##_float32_topk(f32, bn, k, of32); ttsort_float32_topk(f32, bn, k, rf32); \
        if (memcmp(of32, rf32, (size_t)k * 4u) != 0) fail(#B " f32 topk", k); \
        ttsort_##B##_float32_topk_largest(f32, bn, k, of32); ttsort_float32_topk_largest(f32, bn, k, rf32); \
        if (memcmp(of32, rf32, (size_t)k * 4u) != 0) fail(#B " f32 topk_l", k); \
        ttsort_##B##_int64_topk(a64, bn, k, o64); ttsort_int64_topk(a64, bn, k, r64); \
        if (memcmp(o64, r64, (size_t)k * 8u) != 0) fail(#B " i64 topk", k); \
        ttsort_##B##_int64_topk_largest(a64, bn, k, o64); ttsort_int64_topk_largest(a64, bn, k, r64); \
        if (memcmp(o64, r64, (size_t)k * 8u) != 0) fail(#B " i64 topk_l", k); \
        ttsort_##B##_uint64_topk(u64, bn, k, ou64); ttsort_uint64_topk(u64, bn, k, ru64); \
        if (memcmp(ou64, ru64, (size_t)k * 8u) != 0) fail(#B " u64 topk", k); \
        ttsort_##B##_uint64_topk_largest(u64, bn, k, ou64); ttsort_uint64_topk_largest(u64, bn, k, ru64); \
        if (memcmp(ou64, ru64, (size_t)k * 8u) != 0) fail(#B " u64 topk_l", k); \
        ttsort_##B##_float64_topk(f64, bn, k, of64); ttsort_float64_topk(f64, bn, k, rf64); \
        if (memcmp(of64, rf64, (size_t)k * 8u) != 0) fail(#B " f64 topk", k); \
        ttsort_##B##_float64_topk_largest(f64, bn, k, of64); ttsort_float64_topk_largest(f64, bn, k, rf64); \
        if (memcmp(of64, rf64, (size_t)k * 8u) != 0) fail(#B " f64 topk_l", k); \
    } } \
    /* Compact u32, u64, bytes (including generic width, 32B/64B, uncached > 8192, n=0) */ \
    { memcpy(ru32, u32, sizeof u32); memcpy(ru64, u64, sizeof u64); \
      long long m1 = ttsort_##B##_compact_u32(u32, marks, bn), mr1 = ttsort_compact_u32(ru32, marks, bn); \
      long long m2 = ttsort_##B##_compact_u64(u64, marks, bn), mr2 = ttsort_compact_u64(ru64, marks, bn); \
      long long m3 = ttsort_##B##_compact_bytes(recs, marks, bn, 16u), mr3 = ttsort_compact_bytes(rrecs, marks, bn, 16u); \
      if (m1 != mr1 || memcmp(u32, ru32, (size_t)m1 * 4u) != 0 || \
          m2 != mr2 || memcmp(u64, ru64, (size_t)m2 * 8u) != 0 || \
          m3 != mr3 || memcmp(recs, rrecs, (size_t)m3 * 16u) != 0) fail(#B " compact", bn); \
      (void)ttsort_##B##_compact_u32(NULL, NULL, 0); \
      (void)ttsort_##B##_compact_u64(NULL, NULL, 0); \
      (void)ttsort_##B##_compact_bytes(recs, marks, 0, 16u); \
      (void)ttsort_##B##_compact_bytes(recs, marks, bn, 0u); \
      (void)ttsort_##B##_compact_bytes(recs, marks, 32, 13u); \
      (void)ttsort_##B##_compact_bytes(recs, marks, 32, 32u); \
      (void)ttsort_##B##_compact_bytes(recs, marks, 32, 64u); \
      (void)ttsort_##B##_compact_bytes(u32, marks, 32, 4u); \
      (void)ttsort_##B##_compact_bytes(recs + 1, marks, 32, 4u); \
      (void)ttsort_##B##_compact_bytes(u64, marks, 32, 8u); \
      (void)ttsort_##B##_compact_bytes(recs + 1, marks, 32, 8u); \
      const long long bcn = 16385; \
      uint8_t *bm = (uint8_t *)malloc((size_t)bcn); \
      if (!bm) fail(#B " oom compact", bcn); \
      for (long long i = 0; i < bcn; i++) bm[i] = (uint8_t)(((i & 3) == 0) ? ((i & 4) ? 0x80u : 1u) : 0u); \
      check_compact_exact_u32(ttsort_##B##_compact_u32, bcn, bm, #B " compact_u32 large exact"); \
      check_compact_exact_u64(ttsort_##B##_compact_u64, bcn, bm, #B " compact_u64 large exact"); \
      check_compact_exact_bytes(ttsort_##B##_compact_bytes, bcn, 12u, 0u, bm, #B " compact_bytes large exact"); \
      free(bm); } \
    /* Power-of-2 & small edge guards (hits pow2 16/128-bit & small64) */ \
    ttsort_##B##_int16(a16, 16); ttsort_##B##_int128(i128, 16); ttsort_##B##_int64(a64, 5); \
    ttsort_##B##_int16(a16, 0); ttsort_##B##_int16(a16, 1); ttsort_##B##_int16_down(a16, 1); \
    ttsort_##B##_uint16(u16, 1); ttsort_##B##_uint16_down(u16, 1); \
    ttsort_##B##_int32(a32, 0); ttsort_##B##_int32(a32, 1); ttsort_##B##_int32_down(a32, 1); \
    ttsort_##B##_uint32(u32, 1); ttsort_##B##_uint32_down(u32, 1); \
    ttsort_##B##_float32(f32, 1); ttsort_##B##_float32_down(f32, 1); \
    ttsort_##B##_int64(a64, 0); ttsort_##B##_int64(a64, 1); ttsort_##B##_int64_down(a64, 1); \
    ttsort_##B##_uint64(u64, 1); ttsort_##B##_uint64_down(u64, 1); \
    ttsort_##B##_float64(f64, 1); ttsort_##B##_float64_down(f64, 1); \
    ttsort_##B##_int128(i128, 0); ttsort_##B##_int128(i128, 1); ttsort_##B##_int128_down(i128, 1); \
    ttsort_##B##_uint128(u128, 1); ttsort_##B##_uint128_down(u128, 1); \
    ttsort_##B##_int32_topk(a32, bn, 0, o32); ttsort_##B##_int32_topk(a32, 5, 10, o32); \
    ttsort_##B##_int32_topk(a32, 64, 8, o32); ttsort_##B##_int64_topk(a64, 64, 8, o64); \
    ttsort_##B##_int64_topk(a64, bn, 0, o64); ttsort_##B##_int64_topk(a64, 5, 10, o64); \
    (void)ttsort_##B##_int16_select(NULL, 0, 0); (void)ttsort_##B##_uint16_select(NULL, 0, 0); \
    (void)ttsort_##B##_int16_select(a16, bn, 999); (void)ttsort_##B##_uint16_select(u16, bn, 999); \
    (void)ttsort_##B##_int32_select(NULL, 0, 0); (void)ttsort_##B##_uint32_select(NULL, 0, 0); \
    (void)ttsort_##B##_float32_select(NULL, 0, 0); (void)ttsort_##B##_int64_select(NULL, 0, 0); \
    (void)ttsort_##B##_uint64_select(NULL, 0, 0); (void)ttsort_##B##_float64_select(NULL, 0, 0); \
    (void)ttsort_##B##_int32_select(a32, bn, 999); (void)ttsort_##B##_int64_select(a64, bn, 999); \
    /* KV asc/desc + topk_kv + argtopk (including k=257 & scratch paths) + argsort */ \
    ttsort_##B##_kv_i32_u32(a32, v32, bn); ttsort_##B##_kv_i32_u32_down(a32, v32, bn); \
    ttsort_##B##_kv_u32_u32(u32, v32, bn); ttsort_##B##_kv_u32_u32_down(u32, v32, bn); \
    ttsort_##B##_kv_f32_u32(f32, v32, bn); ttsort_##B##_kv_f32_u32_down(f32, v32, bn); \
    ttsort_##B##_kv_i64_u64(a64, v64, bn); ttsort_##B##_kv_i64_u64_down(a64, v64, bn); \
    ttsort_##B##_kv_u64_u64(u64, v64, bn); ttsort_##B##_kv_u64_u64_down(u64, v64, bn); \
    ttsort_##B##_kv_f32_u64(f32, v64, bn); ttsort_##B##_kv_f32_u64_down(f32, v64, bn); \
    ttsort_##B##_kv_f64_u64(f64, v64, bn); ttsort_##B##_kv_f64_u64_down(f64, v64, bn); \
    for (long long i = 1; i < bn; i++) { \
        if (a32[i - 1] < a32[i] || u32[i - 1] < u32[i] || a64[i - 1] < a64[i] || u64[i - 1] < u64[i]) \
            fail(#B " kv order", bn); \
    } \
    { static uint8_t bsc[8192]; static uint8_t btiny[16]; \
      long long bks[2] = { 8, 65 }; \
      for (int ki = 0; ki < 2; ki++) { long long k = bks[ki]; \
        void *sp = (ki == 1) ? (void *)(bsc + 1) : NULL; size_t sb = (ki == 1) ? (sizeof(bsc) - 1u) : 0u; \
        for (int dir = 0; dir <= 1; dir++) { \
          ttsort_##B##_topk_kv_f32_u32(f32, v32, bn, k, of32, ov32, dir, sp, sb); \
          ttsort_##B##_topk_kv_f32_u64(f32, v64, bn, k, of32, ov64, dir, sp, sb); \
          ttsort_##B##_topk_kv_u64_u64(u64, v64, bn, k, ou64, ov64, dir, sp, sb); \
          ttsort_##B##_topk_kv_f64_u64(f64, v64, bn, k, of64, ov64, dir, sp, sb); \
          ttsort_##B##_topk_kv_i32_u32(a32, v32, bn, k, o32, ov32, dir, sp, sb); \
          ttsort_##B##_argtopk_i32(a32, bn, k, ov64, dir, sp, sb); \
          ttsort_##B##_argtopk_u32(u32, bn, k, ov64, dir, sp, sb); \
          ttsort_##B##_argtopk_f32(f32, bn, k, ov64, dir, sp, sb); \
          ttsort_##B##_argtopk_i64(a64, bn, k, ov64, dir, sp, sb); \
          ttsort_##B##_argtopk_u64(u64, bn, k, ov64, dir, sp, sb); \
          ttsort_##B##_argtopk_f64(f64, bn, k, ov64, dir, sp, sb); \
        } \
        for (long long j = 1; j < k; j++) { \
            if (o32[j - 1] < o32[j] || ou64[j - 1] < ou64[j]) fail(#B " topk_kv order", k); \
            if (ov64[j] >= (uint64_t)bn) fail(#B " argtopk bounds", k); \
        } \
      } \
      /* Empty/edge guards for kv, topk_kv, argtopk, argsort */ \
      ttsort_##B##_kv_i32_u32(a32, v32, 1); ttsort_##B##_kv_i32_u32_down(a32, v32, 1); \
      ttsort_##B##_kv_u32_u32(u32, v32, 1); ttsort_##B##_kv_u32_u32_down(u32, v32, 1); \
      ttsort_##B##_kv_f32_u32(f32, v32, 1); ttsort_##B##_kv_f32_u32_down(f32, v32, 1); \
      ttsort_##B##_kv_i64_u64(a64, v64, 1); ttsort_##B##_kv_i64_u64_down(a64, v64, 1); \
      ttsort_##B##_kv_u64_u64(u64, v64, 1); ttsort_##B##_kv_u64_u64_down(u64, v64, 1); \
      ttsort_##B##_kv_f32_u64(f32, v64, 1); ttsort_##B##_kv_f32_u64_down(f32, v64, 1); \
      ttsort_##B##_kv_f64_u64(f64, v64, 1); ttsort_##B##_kv_f64_u64_down(f64, v64, 1); \
      ttsort_##B##_topk_kv_i32_u32(a32, v32, bn, 0, o32, ov32, 0, NULL, 0u); \
      ttsort_##B##_topk_kv_u64_u64(u64, v64, bn, 0, ou64, ov64, 0, NULL, 0u); \
      ttsort_##B##_topk_kv_i32_u32(a32, v32, 5, 10, o32, ov32, 0, NULL, 0u); \
      ttsort_##B##_topk_kv_u64_u64(u64, v64, 5, 10, ou64, ov64, 0, NULL, 0u); \
      ttsort_##B##_topk_kv_i32_u32(a32, v32, 64, 8, o32, ov32, 0, NULL, 0u); \
      ttsort_##B##_topk_kv_u64_u64(u64, v64, 64, 8, ou64, ov64, 0, NULL, 0u); \
      ttsort_##B##_argtopk_i32(a32, bn, 0, ov64, 0, NULL, 0u); \
      ttsort_##B##_argtopk_u64(u64, bn, 0, ov64, 0, NULL, 0u); \
      ttsort_##B##_argsort_i32(a32, 0, ov64, 0, NULL, 0u); \
      ttsort_##B##_argsort_i32(a32, 1, ov64, 0, NULL, 0u); \
      ttsort_##B##_argsort_u64(u64, 0, ov64, 0, NULL, 0u); \
      ttsort_##B##_argsort_u64(u64, 1, ov64, 0, NULL, 0u); \
      /* Large k=257 on n=300 to hit pk32/u64 in-place fallback under noalloc + streaming scratch wipe */ \
      static int32_t bi32[300], bo32[257]; static uint32_t bv32[300], bov32[257]; \
      static uint64_t bu64[300], bou64[257], bv64[300], bov64[257], bas64[300]; \
      static double bf64[300], bof64[257]; \
      for (int i = 0; i < 300; i++) { \
        bi32[i] = (int32_t)(300 - i); bv32[i] = (uint32_t)i; \
        bu64[i] = (uint64_t)(300 - i); bv64[i] = (uint64_t)i; \
        bf64[i] = (double)(300 - i); \
      } \
      ttsort_##B##_argtopk_i32(bi32, 300, 257, bov64, 0, (void *)(btiny + 1), 4u); \
      ttsort_##B##_topk_kv_i32_u32(bi32, bv32, 300, 257, bo32, bov32, 0, NULL, 0u); \
      ttsort_##B##_topk_kv_u64_u64(bu64, bv64, 300, 65, bou64, bov64, 0, (void *)(bsc + 1), sizeof(bsc) - 1u); \
      ttsort_##B##_topk_kv_u64_u64(bu64, bv64, 300, 65, bou64, bov64, 0, NULL, 0u); \
      ttsort_##B##_topk_kv_f64_u64(bf64, bv64, 300, 65, bof64, bov64, 0, NULL, 0u); \
      ttsort_##B##_argtopk_u64(bu64, 300, 65, bov64, 0, NULL, 0u); \
      ttsort_##B##_argtopk_f64(bf64, 300, 65, bov64, 0, NULL, 0u); \
      ttsort_##B##_argsort_i32(bi32, 300, bas64, 0, NULL, 0u); \
      if (bi32[bas64[0]] != 1 || bi32[bas64[299]] != 300) fail(#B " large argsort_i32", 300); \
      ttsort_##B##_argsort_u64(bu64, 300, bas64, 1, NULL, 0u); \
      if (bu64[bas64[0]] != 300ULL || bu64[bas64[299]] != 1ULL) fail(#B " large argsort_u64", 300); \
      if (bo32[0] != 1 || bou64[0] != 1ULL || bu64[bov64[0]] != 1ULL) fail(#B " large-k kv", 257); \
      for (int dir = 0; dir <= 1; dir++) { \
        void *sp = dir ? (void *)bsc : NULL; size_t sb = dir ? sizeof(bsc) : 0u; \
        ttsort_##B##_argsort_i32(a32, bn, ov64, dir, sp, sb); \
        ttsort_##B##_argsort_u32(u32, bn, ov64, dir, sp, sb); \
        ttsort_##B##_argsort_f32(f32, bn, ov64, dir, sp, sb); \
        ttsort_##B##_argsort_i64(a64, bn, ov64, dir, sp, sb); \
        ttsort_##B##_argsort_u64(u64, bn, ov64, dir, sp, sb); \
        ttsort_##B##_argsort_f64(f64, bn, ov64, dir, sp, sb); \
      } \
    } \
    for (long long j = 0; j < bn; j++) if (ov64[j] >= (uint64_t)bn) fail(#B " argsort bounds", bn); \
} while (0)

static void check_all_backends_direct(void) {
    CHECK_BACKEND_SUITE(portable);
    /* Exercise cache-oblivious recursive ORCompact levels on portable + all elem_bytes buckets
     * with exact content & stability verification. */
    {
        uint32_t *pu32 = (uint32_t *)malloc(8192u * sizeof *pu32);
        uint32_t *eu32 = (uint32_t *)malloc(8192u * sizeof *eu32);
        uint64_t *pu64 = (uint64_t *)malloc(4096u * sizeof *pu64);
        uint64_t *eu64 = (uint64_t *)malloc(4096u * sizeof *eu64);
        uint8_t  *pmk  = (uint8_t *)malloc(8192u);
        if (!pu32 || !eu32 || !pu64 || !eu64 || !pmk) fail("portable compact oom", 8192);
        long long m32 = 0, m64 = 0;
        for (long long i = 0; i < 8192; i++) {
            pmk[i] = (uint8_t)((i * 37 + 1) & 1);
            pu32[i] = (uint32_t)(i * 2654435761u + 17u);
            if (pmk[i]) eu32[m32++] = pu32[i];
            if (i < 4096) {
                pu64[i] = (uint64_t)i * 0x9E3779B97F4A7C15ULL + 3ULL;
                if (pmk[i]) eu64[m64++] = pu64[i];
            }
        }
        if (ttsort_portable_compact_u32(pu32, pmk, 8192) != m32 ||
            memcmp(pu32, eu32, (size_t)m32 * sizeof *pu32) != 0) {
            fail("portable compact_u32 8K exact", 8192);
        }
        if (ttsort_portable_compact_u64(pu64, pmk, 4096) != m64 ||
            memcmp(pu64, eu64, (size_t)m64 * sizeof *pu64) != 0) {
            fail("portable compact_u64 4K exact", 4096);
        }
        const size_t ebs[] = { 16u, 32u, 64u, 128u, 256u, 512u, 600u };
        for (size_t ei = 0; ei < sizeof(ebs) / sizeof(ebs[0]); ei++) {
            long long cn = (ebs[ei] <= 32u) ? 1024 : (ebs[ei] <= 64u ? 512 : 256);
            check_compact_exact_bytes(ttsort_portable_compact_bytes, cn, ebs[ei], 0u, pmk,
                                      "portable compact_bytes rec exact");
        }
        free(pu32); free(eu32); free(pu64); free(eu64); free(pmk);
    }
#if defined(__aarch64__) && defined(__linux__) && defined(TTSORT_ENABLE_SVE)
    /* Same-process per-thread SVE VL transition test (128b <-> 256b <-> non-pow2 384b). */
    {
        int orig_vl = prctl(PR_SVE_GET_VL, 0, 0, 0, 0);
        if (orig_vl > 0) {
            const int vls[] = { 16, 32, 48, 16 };
            for (size_t vi = 0; vi < sizeof(vls) / sizeof(vls[0]); vi++) {
                int set = prctl(PR_SVE_SET_VL, vls[vi], 0, 0, 0);
                if (set < 0) continue;
                int cur = set & PR_SVE_VL_LEN_MASK;
                int is_pow2 = (cur >= 16) && ((cur & (cur - 1)) == 0);
                const char *bn = ttsort_backend_name();
                if (!is_pow2 && strcmp(bn, "sve") == 0) fail("sve non-pow2 VL leaked sve", cur);
                int32_t s32[130];
                int64_t s64[130], top64[8];
                for (int i = 0; i < 130; i++) {
                    s32[i] = (int32_t)(130 - i * 3);
                    s64[i] = (int64_t)(130 - i * 5);
                }
                ttsort_int32(s32, 130);
                ttsort_int64(s64, 130);
                ttsort_int64_topk(s64, 130, 8, top64);
                int64_t med64 = ttsort_int64_select(s64, 130, 64);
                for (int i = 1; i < 130; i++) {
                    if (s32[i - 1] > s32[i] || s64[i - 1] > s64[i]) fail("sve VL transition sort", cur);
                }
                if (med64 != s64[64] || memcmp(top64, s64, sizeof top64) != 0) {
                    fail("sve VL transition topk/select", cur);
                }
            }
            (void)prctl(PR_SVE_SET_VL, orig_vl & PR_SVE_VL_LEN_MASK, 0, 0, 0);
        }
    }
#endif
#if defined(TTSORT_ENABLE_AVX2) && defined(TTSORT_ENABLE_AVX512)
    if (strcmp(ttsort_backend_name(), "avx512") == 0) {
        CHECK_BACKEND_SUITE(avx2);
        /* Also exercise AVX2 4-bit select crossover (>= 4M) directly when public dispatch picks AVX-512. */
        const long long sel_n = (1LL << 22) + 1LL;
        const long long sel_k = sel_n / 2;
        int32_t *a32 = (int32_t *)malloc((size_t)sel_n * sizeof *a32);
        int64_t *a64 = (int64_t *)malloc((size_t)sel_n * sizeof *a64);
        if (!a32 || !a64) fail("avx2 direct select4b oom", sel_n);
        for (long long i = 0; i < sel_n; i++) {
            uint64_t r = xorshift64();
            a32[i] = (int32_t)r;
            a64[i] = (int64_t)r;
        }
        int32_t g32 = ttsort_avx2_int32_select(a32, sel_n, sel_k);
        int64_t g64 = ttsort_avx2_int64_select(a64, sel_n, sel_k);
        long long lt32 = 0, eq32 = 0, lt64 = 0, eq64 = 0;
        for (long long i = 0; i < sel_n; i++) {
            lt32 += (a32[i] < g32); eq32 += (a32[i] == g32);
            lt64 += (a64[i] < g64); eq64 += (a64[i] == g64);
        }
        if (!(lt32 <= sel_k && sel_k < lt32 + eq32)) fail("avx2 direct select32_4b", sel_n);
        if (!(lt64 <= sel_k && sel_k < lt64 + eq64)) fail("avx2 direct select64_4b", sel_n);
        free(a32); free(a64);
    }
#endif
#ifdef TTSORT_ENABLE_AVX2
    if (strcmp(ttsort_backend_name(), "avx2") == 0 || strcmp(ttsort_backend_name(), "avx512") == 0) {
        /* Exercise both Intel (XOR) and AMD (vblendvpd) AVX2 int64 engines on every AVX2 host. */
        const long long ns[] = { 0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65,
                                 96, 100, 128, 135, 192, 200, 256, 260, 263, 300, 360, 384, 512, 761, 768, 775,
                                 1024, 1450, 1536, 2048, 2500, 3072, 4096, 6144, 8192, 10000, 12288, 16384, 24576, 32768 };
        for (size_t si = 0; si < sizeof(ns) / sizeof(ns[0]); si++) {
            long long n = ns[si];
            size_t cnt = (size_t)(n > 0 ? n : 1);
            int64_t *a = (int64_t *)malloc(cnt * sizeof *a);
            int64_t *b = (int64_t *)malloc(cnt * sizeof *b);
            uint64_t *ua = (uint64_t *)malloc(cnt * sizeof *ua);
            uint64_t *ub = (uint64_t *)malloc(cnt * sizeof *ub);
            double *fa = (double *)malloc(cnt * sizeof *fa);
            double *fb = (double *)malloc(cnt * sizeof *fb);
            if (!a || !b || !ua || !ub || !fa || !fb) fail("avx2 i64 pair oom", n);
            for (long long i = 0; i < n; i++) {
                uint64_t r = xorshift64();
                a[i] = b[i] = (int64_t)r;
                ua[i] = ub[i] = r;
                fa[i] = fb[i] = (double)(int64_t)r * 1e-6;
            }
            ttsort_avx2_int64(a, n); ttsort_avx2_amd_int64(b, n);
            if (n > 0 && memcmp(a, b, (size_t)n * sizeof *a) != 0) fail("avx2 vs amd int64", n);
            ttsort_avx2_int64_down(a, n); ttsort_avx2_amd_int64_down(b, n);
            if (n > 0 && memcmp(a, b, (size_t)n * sizeof *a) != 0) fail("avx2 vs amd int64_down", n);
            ttsort_avx2_uint64(ua, n); ttsort_avx2_amd_uint64(ub, n);
            if (n > 0 && memcmp(ua, ub, (size_t)n * sizeof *ua) != 0) fail("avx2 vs amd uint64", n);
            ttsort_avx2_uint64_down(ua, n); ttsort_avx2_amd_uint64_down(ub, n);
            if (n > 0 && memcmp(ua, ub, (size_t)n * sizeof *ua) != 0) fail("avx2 vs amd uint64_down", n);
            ttsort_avx2_float64(fa, n); ttsort_avx2_amd_float64(fb, n);
            if (n > 0 && memcmp(fa, fb, (size_t)n * sizeof *fa) != 0) fail("avx2 vs amd float64", n);
            ttsort_avx2_float64_down(fa, n); ttsort_avx2_amd_float64_down(fb, n);
            if (n > 0 && memcmp(fa, fb, (size_t)n * sizeof *fa) != 0) fail("avx2 vs amd float64_down", n);
            free(a); free(b); free(ua); free(ub); free(fa); free(fb);
        }
    }
#endif
}
#undef CHECK_BACKEND_SUITE
#endif

static int cmp_f32_ord(const void *a, const void *b) {
    uint32_t x = f32_ord_key(*(const float *)a), y = f32_ord_key(*(const float *)b);
    return (x > y) - (x < y);
}
static int cmp_f64_ord(const void *a, const void *b) {
    uint64_t x = f64_ord_key(*(const double *)a), y = f64_ord_key(*(const double *)b);
    return (x > y) - (x < y);
}

static void check_sort_contracts(void) {
    /* Metamorphic + unaligned (+1 elem with pre/post canaries) + n<=0 contracts across all 10 types. */
    const long long ns[] = {
        0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65,
        127, 128, 192, 255, 256, 384, 512, 761, 768, 1024, 1536, 2048, 3072, 4096
    };
    const size_t max_n = 4096u;
    const size_t cap = max_n + 4u;

    /* Negative n must be a safe no-op without touching pointers. */
    ttsort_int16(NULL, -1);   ttsort_int16_down(NULL, -100);
    ttsort_uint16(NULL, -1);  ttsort_uint16_down(NULL, -100);
    ttsort_int32(NULL, -1);   ttsort_int32_down(NULL, -100);
    ttsort_uint32(NULL, -1);  ttsort_uint32_down(NULL, -100);
    ttsort_float32(NULL, -1); ttsort_float32_down(NULL, -100);
    ttsort_int64(NULL, -1);   ttsort_int64_down(NULL, -100);
    ttsort_uint64(NULL, -1);  ttsort_uint64_down(NULL, -100);
    ttsort_float64(NULL, -1); ttsort_float64_down(NULL, -100);
    ttsort_int128(NULL, -1);  ttsort_int128_down(NULL, -100);
    ttsort_uint128(NULL, -1); ttsort_uint128_down(NULL, -100);

#define CHECK_CONTRACT_TY(TY, FN_ASC, FN_DESC, CMP_FN, CANARY_LO, CANARY_HI, GEN_EXPR) do { \
        TY *raw = (TY *)malloc(cap * sizeof(TY)); \
        TY *ref = (TY *)malloc(cap * sizeof(TY)); \
        TY *orig = (TY *)malloc(cap * sizeof(TY)); \
        if (!raw || !ref || !orig) fail("contract oom", 0); \
        for (size_t si = 0; si < sizeof(ns) / sizeof(ns[0]); si++) { \
            long long n = ns[si]; \
            for (int pat = 0; pat < 4; pat++) { \
                /* Offset by +1 element to force misalignment (like SUPERCOP try.c unalign()). */ \
                TY *p = raw + 1; \
                raw[0] = (CANARY_LO); \
                raw[n + 1] = (CANARY_HI); \
                for (long long i = 0; i < n; i++) { \
                    uint64_t r = xorshift64(); \
                    if (pat == 1) r = 0x5555555555555555ULL; \
                    else if (pat == 2) r = (uint64_t)(n - i); \
                    else if (pat == 3) r = (i & 1LL) ? ~0ULL : 0ULL; \
                    orig[i] = p[i] = ref[i] = (GEN_EXPR); \
                } \
                FN_ASC(p, n); \
                if (n > 0) qsort(ref, (size_t)n, sizeof(TY), (CMP_FN)); \
                if (memcmp(&raw[0], &(TY){CANARY_LO}, sizeof(TY)) != 0 || \
                    memcmp(&raw[n + 1], &(TY){CANARY_HI}, sizeof(TY)) != 0) \
                    fail("unaligned canary clobber (" #FN_ASC ")", n); \
                if (n > 0 && memcmp(p, ref, (size_t)n * sizeof(TY)) != 0) \
                    fail("unaligned oracle mismatch (" #FN_ASC ")", n); \
                /* Idempotence: sort(sort(x)) == sort(x). */ \
                FN_ASC(p, n); \
                if (n > 0 && memcmp(p, ref, (size_t)n * sizeof(TY)) != 0) \
                    fail("idempotence failure (" #FN_ASC ")", n); \
                /* Reversal duality: sort_down(x) == rev(sort(x)). */ \
                if (n > 0) memcpy(p, orig, (size_t)n * sizeof(TY)); \
                FN_DESC(p, n); \
                if (memcmp(&raw[0], &(TY){CANARY_LO}, sizeof(TY)) != 0 || \
                    memcmp(&raw[n + 1], &(TY){CANARY_HI}, sizeof(TY)) != 0) \
                    fail("unaligned canary clobber (" #FN_DESC ")", n); \
                for (long long i = 0; i < n; i++) { \
                    if (memcmp(&p[i], &ref[n - 1 - i], sizeof(TY)) != 0) \
                        fail("reversal duality failure (" #FN_DESC ")", n); \
                } \
            } \
        } \
        free(orig); free(ref); free(raw); \
    } while (0)

    CHECK_CONTRACT_TY(int16_t, ttsort_int16, ttsort_int16_down, cmp_i16,
                      (int16_t)-23456, (int16_t)23456, (int16_t)r);
    CHECK_CONTRACT_TY(uint16_t, ttsort_uint16, ttsort_uint16_down, cmp_u16,
                      (uint16_t)0xBEEFu, (uint16_t)0xCAFEu, (uint16_t)r);
    CHECK_CONTRACT_TY(int32_t, ttsort_int32, ttsort_int32_down, cmp_i32_asc,
                      (int32_t)0x5A5AA5A5u, (int32_t)0x3C3CC3C3u, (int32_t)r);
    CHECK_CONTRACT_TY(uint32_t, ttsort_uint32, ttsort_uint32_down, cmp_u32_asc,
                      0xDEADBEEFu, 0xFEEDFACEu, (uint32_t)r);
    CHECK_CONTRACT_TY(float, ttsort_float32, ttsort_float32_down, cmp_f32_ord,
                      -12345.5f, 54321.25f, (float)((int32_t)r % 20000) * 0.25f);
    CHECK_CONTRACT_TY(int64_t, ttsort_int64, ttsort_int64_down, cmp_i64_asc,
                      (int64_t)0x5A5AA5A55A5AA5A5ULL, (int64_t)0x3C3CC3C33C3CC3C3ULL, (int64_t)r);
    CHECK_CONTRACT_TY(uint64_t, ttsort_uint64, ttsort_uint64_down, cmp_u64_asc,
                      0xDEADBEEFCAFEBABEULL, 0xFEEDFACEBADC0FFEULL, r);
    CHECK_CONTRACT_TY(double, ttsort_float64, ttsort_float64_down, cmp_f64_ord,
                      -98765.5, 56789.25, (double)((int32_t)r % 20000) * 0.25);
#undef CHECK_CONTRACT_TY

    /* 128-bit signed and unsigned unaligned canary + idempotence + reversal duality contracts. */
    {
        const long long ns128[] = { 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 255, 256, 512 };
        const size_t cap128 = 516u;
        ttsort_u128_t *raw_u = (ttsort_u128_t *)malloc(cap128 * sizeof *raw_u);
        ttsort_u128_t *ref_u = (ttsort_u128_t *)malloc(cap128 * sizeof *ref_u);
        ttsort_u128_t *orig_u = (ttsort_u128_t *)malloc(cap128 * sizeof *orig_u);
        ttsort_i128_t *raw_i = (ttsort_i128_t *)malloc(cap128 * sizeof *raw_i);
        ttsort_i128_t *ref_i = (ttsort_i128_t *)malloc(cap128 * sizeof *ref_i);
        ttsort_i128_t *orig_i = (ttsort_i128_t *)malloc(cap128 * sizeof *orig_i);
        if (!raw_u || !ref_u || !orig_u || !raw_i || !ref_i || !orig_i) fail("contract128 oom", 0);
        const ttsort_u128_t cu_lo = { 0x1122334455667788ULL, 0x99AABBCCDDEEFF00ULL };
        const ttsort_u128_t cu_hi = { 0xCAFEBABEDEADBEEFULL, 0xFEEDFACEBADC0FFEULL };
        const ttsort_i128_t ci_lo = { 0x1122334455667788ULL, (int64_t)0x99AABBCCDDEEFF00ULL };
        const ttsort_i128_t ci_hi = { 0xCAFEBABEDEADBEEFULL, (int64_t)0x7EEDFACEBADC0FFEULL };
        for (size_t si = 0; si < sizeof(ns128) / sizeof(ns128[0]); si++) {
            long long n = ns128[si];
            for (int pat = 0; pat < 4; pat++) {
                ttsort_u128_t *pu = raw_u + 1;
                ttsort_i128_t *pi = raw_i + 1;
                raw_u[0] = cu_lo; raw_u[n + 1] = cu_hi;
                raw_i[0] = ci_lo; raw_i[n + 1] = ci_hi;
                for (long long i = 0; i < n; i++) {
                    uint64_t lo = xorshift64(), hi = xorshift64();
                    if (pat == 1) { lo = 0x5555555555555555ULL; hi = 0xAAAAAAAAAAAAAAAAULL; }
                    else if (pat == 2) { lo = (uint64_t)(n - i); hi = (uint64_t)(n - i); }
                    else if (pat == 3) { lo = (i & 1LL) ? ~0ULL : 0ULL; hi = (i & 1LL) ? ~0ULL : 0ULL; }
                    orig_u[i] = pu[i] = ref_u[i] = (ttsort_u128_t){ lo, hi };
                    orig_i[i] = pi[i] = ref_i[i] = (ttsort_i128_t){ lo, (int64_t)hi };
                }
                ttsort_uint128(pu, n);
                ttsort_int128(pi, n);
                if (n > 0) {
                    qsort(ref_u, (size_t)n, sizeof *ref_u, cmp_u128);
                    qsort(ref_i, (size_t)n, sizeof *ref_i, cmp_i128);
                }
                if (memcmp(&raw_u[0], &cu_lo, sizeof cu_lo) != 0 || memcmp(&raw_u[n + 1], &cu_hi, sizeof cu_hi) != 0 ||
                    memcmp(&raw_i[0], &ci_lo, sizeof ci_lo) != 0 || memcmp(&raw_i[n + 1], &ci_hi, sizeof ci_hi) != 0)
                    fail("unaligned 128-bit canary clobber", n);
                if (n > 0 && (memcmp(pu, ref_u, (size_t)n * sizeof *pu) != 0 ||
                              memcmp(pi, ref_i, (size_t)n * sizeof *pi) != 0))
                    fail("unaligned 128-bit oracle mismatch", n);
                ttsort_uint128(pu, n); ttsort_int128(pi, n);
                if (n > 0 && (memcmp(pu, ref_u, (size_t)n * sizeof *pu) != 0 ||
                              memcmp(pi, ref_i, (size_t)n * sizeof *pi) != 0))
                    fail("128-bit idempotence failure", n);
                if (n > 0) {
                    memcpy(pu, orig_u, (size_t)n * sizeof *pu);
                    memcpy(pi, orig_i, (size_t)n * sizeof *pi);
                }
                ttsort_uint128_down(pu, n); ttsort_int128_down(pi, n);
                if (memcmp(&raw_u[0], &cu_lo, sizeof cu_lo) != 0 || memcmp(&raw_u[n + 1], &cu_hi, sizeof cu_hi) != 0 ||
                    memcmp(&raw_i[0], &ci_lo, sizeof ci_lo) != 0 || memcmp(&raw_i[n + 1], &ci_hi, sizeof ci_hi) != 0)
                    fail("unaligned 128-bit down canary clobber", n);
                for (long long i = 0; i < n; i++) {
                    if (memcmp(&pu[i], &ref_u[n - 1 - i], sizeof *pu) != 0 ||
                        memcmp(&pi[i], &ref_i[n - 1 - i], sizeof *pi) != 0)
                        fail("128-bit reversal duality failure", n);
                }
            }
        }
        free(orig_i); free(ref_i); free(raw_i);
        free(orig_u); free(ref_u); free(raw_u);
    }

    /* Large power-of-two sorts crossing in-place VPM ceiling into recursive bitonic merge (> 256K). */
    {
        const long long n32 = 524288;
        int32_t *a32 = (int32_t *)malloc((size_t)n32 * sizeof *a32);
        uint32_t *u32 = (uint32_t *)malloc((size_t)n32 * sizeof *u32);
        if (!a32 || !u32) fail("large sort32 oom", n32);
        uint64_t xor_i32 = 0, xor_u32 = 0;
        for (long long i = 0; i < n32; i++) {
            uint64_t r = xorshift64();
            a32[i] = (int32_t)r;
            u32[i] = (uint32_t)(r >> 32);
            xor_i32 ^= (uint32_t)a32[i];
            xor_u32 ^= u32[i];
        }
        ttsort_int32(a32, n32);
        ttsort_uint32(u32, n32);
        uint64_t chk_i32 = 0, chk_u32 = 0;
        for (long long i = 0; i < n32; i++) {
            chk_i32 ^= (uint32_t)a32[i];
            chk_u32 ^= u32[i];
            if (i > 0 && a32[i - 1] > a32[i]) fail("large int32 sort order", n32);
            if (i > 0 && u32[i - 1] > u32[i]) fail("large uint32 sort order", n32);
        }
        if (chk_i32 != xor_i32 || chk_u32 != xor_u32) fail("large 32b sort multiset", n32);
        ttsort_int32_down(a32, n32);
        ttsort_uint32_down(u32, n32);
        for (long long i = 1; i < n32; i++) {
            if (a32[i - 1] < a32[i]) fail("large int32_down order", n32);
            if (u32[i - 1] < u32[i]) fail("large uint32_down order", n32);
        }
        free(u32); free(a32);

        const long long n64 = 262144;
        int64_t *a64 = (int64_t *)malloc((size_t)n64 * sizeof *a64);
        uint64_t *u64 = (uint64_t *)malloc((size_t)n64 * sizeof *u64);
        if (!a64 || !u64) fail("large sort64 oom", n64);
        uint64_t xor_i64 = 0, xor_u64 = 0;
        for (long long i = 0; i < n64; i++) {
            uint64_t r = xorshift64();
            a64[i] = (int64_t)r;
            u64[i] = r ^ 0x9e3779b97f4a7c15ULL;
            xor_i64 ^= (uint64_t)a64[i];
            xor_u64 ^= u64[i];
        }
        ttsort_int64(a64, n64);
        ttsort_uint64(u64, n64);
        uint64_t chk_i64 = 0, chk_u64 = 0;
        for (long long i = 0; i < n64; i++) {
            chk_i64 ^= (uint64_t)a64[i];
            chk_u64 ^= u64[i];
            if (i > 0 && a64[i - 1] > a64[i]) fail("large int64 sort order", n64);
            if (i > 0 && u64[i - 1] > u64[i]) fail("large uint64 sort order", n64);
        }
        if (chk_i64 != xor_i64 || chk_u64 != xor_u64) fail("large 64b sort multiset", n64);
        ttsort_int64_down(a64, n64);
        ttsort_uint64_down(u64, n64);
        for (long long i = 1; i < n64; i++) {
            if (a64[i - 1] < a64[i]) fail("large int64_down order", n64);
            if (u64[i - 1] < u64[i]) fail("large uint64_down order", n64);
        }
        free(u64); free(a64);
    }
}

int main(void) {
    printf("ttsort v%d.%d.%d -- active backend: %s\n",
           TTSORT_VERSION_MAJOR, TTSORT_VERSION_MINOR, TTSORT_VERSION_PATCH,
           ttsort_backend_name());

    for (long long n = 0; n <= 512; n++) {
        check_i32_size(n, n <= 256);
        check_i64_size(n, n <= 128);
    }
    long long large[] = { 513, 761, 768, 821, 1000, 1024, 1536, 2048, 3072, 4096, 5000, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536 };
    for (size_t i = 0; i < sizeof(large)/sizeof(large[0]); i++) {
        check_i32_size(large[i], large[i] <= 1024);
        check_i64_size(large[i], large[i] <= 1024);
    }
    check_floats();
    check_topk_kv_median();
    check_compact();
    check_select();
    check_topk_large_k();
    check_topk_split_column();
    check_kv_and_topk_kv();
    check_int16_and_int128();
    check_api_symmetry_and_arg();
    check_sort_contracts();
    check_large_thresholds();
#ifndef TTSORT_SHARED
    check_all_backends_direct();
#endif

    if (!getenv("TTSORT_SKIP_DUDECT")) {
        assert_dudect("int32 N=761", run_dudect_i32, 761);
        assert_dudect("int32 N=1024", run_dudect_i32, 1024);
        assert_dudect("int64 N=512", run_dudect_i64, 512);
        assert_dudect("int16 N=1024", run_dudect_int16, 1024);
        assert_dudect("uint128 N=256", run_dudect_uint128, 256);
        assert_dudect("topk32 N=1024 k=8", run_dudect_topk32_k8, 1024);
        assert_dudect("f32_topk N=1024 k=8", run_dudect_f32_topk, 1024);
        assert_dudect("compact_u32 N=1024", run_dudect_compact_u32, 1024);
        assert_dudect("select_i32 N=1024", run_dudect_select_i32, 1024);
        assert_dudect("kv_i32_u32 N=512", run_dudect_kv_i32_u32, 512);
        assert_dudect("topk_kv_f32_u64 N=1024 k=8", run_dudect_topk_kv_f32_u64, 1024);
        assert_dudect("argtopk_f32 N=1024 k=8", run_dudect_argtopk_f32, 1024);
        assert_dudect("argsort_f32 N=512", run_dudect_argsort_f32, 512);
    }
    printf("ALL TESTS PASSED [%s]\n", ttsort_backend_name());
    return 0;
}
