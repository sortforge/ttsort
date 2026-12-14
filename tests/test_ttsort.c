/* Correctness, IEEE-754, differential, and dudect timing tests for ttsort. */
#include "ttsort.h"
#ifndef TTSORT_SHARED
#include "ttsort_internal.h"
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
static int cmp_i64_asc(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}
static int cmp_i64_desc(const void *a, const void *b) { return -cmp_i64_asc(a, b); }
static int cmp_u64_asc(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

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
#endif
    }

    for (long long i = 0; i < n; i++) a[i] = (int32_t)xorshift64();
    memcpy(b, a, (size_t)n * sizeof(int32_t));
    ttsort_int32_down(a, n);
    qsort(b, (size_t)n, sizeof(int32_t), cmp_i32_desc);
    if (n > 0 && memcmp(a, b, (size_t)n * sizeof(int32_t)) != 0) fail("ttsort_int32_down", n);

    uint32_t *ua = (uint32_t *)a, *ub = (uint32_t *)b;
    for (long long i = 0; i < n; i++) ua[i] = (uint32_t)xorshift64();
    memcpy(ub, ua, (size_t)n * sizeof(uint32_t));
    ttsort_uint32(ua, n);
    qsort(ub, (size_t)n, sizeof(uint32_t), cmp_u32_asc);
    if (n > 0 && memcmp(ua, ub, (size_t)n * sizeof(uint32_t)) != 0) fail("ttsort_uint32", n);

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
#endif
    }

    for (long long i = 0; i < n; i++) a[i] = (int64_t)xorshift64();
    memcpy(b, a, (size_t)n * sizeof(int64_t));
    ttsort_int64_down(a, n);
    qsort(b, (size_t)n, sizeof(int64_t), cmp_i64_desc);
    if (n > 0 && memcmp(a, b, (size_t)n * sizeof(int64_t)) != 0) fail("ttsort_int64_down", n);

    uint64_t *ua = (uint64_t *)a, *ub = (uint64_t *)b;
    for (long long i = 0; i < n; i++) ua[i] = xorshift64();
    memcpy(ub, ua, (size_t)n * sizeof(uint64_t));
    ttsort_uint64(ua, n);
    qsort(ub, (size_t)n, sizeof(uint64_t), cmp_u64_asc);
    if (n > 0 && memcmp(ua, ub, (size_t)n * sizeof(uint64_t)) != 0) fail("ttsort_uint64", n);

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

static void check_kv_and_topk_kv(void) {
    long long sizes[] = { 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 63, 64, 127, 128, 255, 256, 761, 1024, 2048 };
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
        if (n > 0) {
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

    long long sizes16[] = { 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 255, 257, 512, 761, 1024, 2048 };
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

    long long sizes[] = { 0, 1, 2, 7, 16, 33, 64, 129, 257, 300 };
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
            long long ks[] = { 1, 2, 3, 4, 8, 16, 32, 65, 129 };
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

int main(void) {
    printf("ttsort v%d.%d.%d -- active backend: %s\n",
           TTSORT_VERSION_MAJOR, TTSORT_VERSION_MINOR, TTSORT_VERSION_PATCH,
           ttsort_backend_name());

    for (long long n = 0; n <= 512; n++) {
        check_i32_size(n, n <= 256);
        check_i64_size(n, n <= 128);
    }
    long long large[] = { 513, 761, 768, 821, 1000, 1024, 1536, 2048, 4096, 5000, 8192, 16384, 32768, 65536 };
    for (size_t i = 0; i < sizeof(large)/sizeof(large[0]); i++) {
        check_i32_size(large[i], large[i] <= 1024);
        check_i64_size(large[i], large[i] <= 1024);
    }
    check_floats();
    check_topk_kv_median();
    check_compact();
    check_select();
    check_kv_and_topk_kv();
    check_int16_and_int128();
    check_api_symmetry_and_arg();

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
    printf("ALL TESTS PASSED [%s]\n", ttsort_backend_name());
    return 0;
}
