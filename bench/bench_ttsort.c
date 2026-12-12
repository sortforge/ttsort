/* Local throughput benchmark for ttsort. */
#include "ttsort.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#define UNIT "cyc"
static uint64_t ticks_now(void) { unsigned int aux; _mm_lfence(); return __rdtscp(&aux); }
#elif defined(__APPLE__)
#include <time.h>
#define UNIT "ns"
static uint64_t ticks_now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
#else
#include <time.h>
#define UNIT "ns"
static uint64_t ticks_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
#endif

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;

static uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return rng_state = x;
}

static void *xmalloc(size_t n) {
    void *p = malloc(n);
    if (!p) abort();
    return p;
}

static void bench_i32(long long n, int reps) {
    int32_t *src = (int32_t *)xmalloc((size_t)n * sizeof(int32_t));
    int32_t *buf = (int32_t *)xmalloc((size_t)n * sizeof(int32_t));
    uint64_t *ts = (uint64_t *)xmalloc((size_t)reps * sizeof(uint64_t));
    for (long long i = 0; i < n; i++) src[i] = (int32_t)xorshift64();
    for (int r = 0; r < 5; r++) {
        memcpy(buf, src, (size_t)n * sizeof(int32_t));
        ttsort_int32(buf, n);
    }
    for (int r = 0; r < reps; r++) {
        memcpy(buf, src, (size_t)n * sizeof(int32_t));
        uint64_t t0 = ticks_now();
        ttsort_int32(buf, n);
        ts[r] = ticks_now() - t0;
    }
    qsort(ts, (size_t)reps, sizeof(uint64_t), cmp_u64);
    double med = (double)ts[reps / 2];
    printf("i32  N=%6lld | %9.0f %s (%5.2f %s/el)\n", n, med, UNIT, med / (double)n, UNIT);
    free(src);
    free(buf);
    free(ts);
}

static void bench_i64(long long n, int reps) {
    int64_t *src = (int64_t *)xmalloc((size_t)n * sizeof(int64_t));
    int64_t *buf = (int64_t *)xmalloc((size_t)n * sizeof(int64_t));
    uint64_t *ts = (uint64_t *)xmalloc((size_t)reps * sizeof(uint64_t));
    for (long long i = 0; i < n; i++) src[i] = (int64_t)xorshift64();
    for (int r = 0; r < 5; r++) {
        memcpy(buf, src, (size_t)n * sizeof(int64_t));
        ttsort_int64(buf, n);
    }
    for (int r = 0; r < reps; r++) {
        memcpy(buf, src, (size_t)n * sizeof(int64_t));
        uint64_t t0 = ticks_now();
        ttsort_int64(buf, n);
        ts[r] = ticks_now() - t0;
    }
    qsort(ts, (size_t)reps, sizeof(uint64_t), cmp_u64);
    double med = (double)ts[reps / 2];
    printf("i64  N=%6lld | %9.0f %s (%5.2f %s/el)\n", n, med, UNIT, med / (double)n, UNIT);
    free(src);
    free(buf);
    free(ts);
}

static void bench_top8(long long n, int reps) {
    int32_t *src = (int32_t *)xmalloc((size_t)n * sizeof(int32_t));
    int32_t out[8];
    uint64_t *ts = (uint64_t *)xmalloc((size_t)reps * sizeof(uint64_t));
    for (long long i = 0; i < n; i++) src[i] = (int32_t)xorshift64();
    for (int r = 0; r < 5; r++) ttsort_int32_topk(src, n, 8, out);
    for (int r = 0; r < reps; r++) {
        uint64_t t0 = ticks_now();
        ttsort_int32_topk(src, n, 8, out);
        ts[r] = ticks_now() - t0;
    }
    qsort(ts, (size_t)reps, sizeof(uint64_t), cmp_u64);
    double med = (double)ts[reps / 2];
    printf("top8 N=%6lld | %9.0f %s (%5.3f %s/el)\n", n, med, UNIT, med / (double)n, UNIT);
    free(src);
    free(ts);
}

static void bench_i16(long long n, int reps) {
    int16_t *src = (int16_t *)xmalloc((size_t)n * sizeof(int16_t));
    int16_t *buf = (int16_t *)xmalloc((size_t)n * sizeof(int16_t));
    uint64_t *ts = (uint64_t *)xmalloc((size_t)reps * sizeof(uint64_t));
    for (long long i = 0; i < n; i++) src[i] = (int16_t)xorshift64();
    for (int r = 0; r < 5; r++) {
        memcpy(buf, src, (size_t)n * sizeof(int16_t));
        ttsort_int16(buf, n);
    }
    for (int r = 0; r < reps; r++) {
        memcpy(buf, src, (size_t)n * sizeof(int16_t));
        uint64_t t0 = ticks_now();
        ttsort_int16(buf, n);
        ts[r] = ticks_now() - t0;
    }
    qsort(ts, (size_t)reps, sizeof(uint64_t), cmp_u64);
    double med = (double)ts[reps / 2];
    printf("i16  N=%6lld | %9.0f %s (%5.2f %s/el)\n", n, med, UNIT, med / (double)n, UNIT);
    free(src);
    free(buf);
    free(ts);
}

static void bench_u128(long long n, int reps) {
    ttsort_u128_t *src = (ttsort_u128_t *)xmalloc((size_t)n * sizeof(ttsort_u128_t));
    ttsort_u128_t *buf = (ttsort_u128_t *)xmalloc((size_t)n * sizeof(ttsort_u128_t));
    uint64_t *ts = (uint64_t *)xmalloc((size_t)reps * sizeof(uint64_t));
    for (long long i = 0; i < n; i++) { src[i].lo = xorshift64(); src[i].hi = xorshift64(); }
    for (int r = 0; r < 5; r++) {
        memcpy(buf, src, (size_t)n * sizeof(ttsort_u128_t));
        ttsort_uint128(buf, n);
    }
    for (int r = 0; r < reps; r++) {
        memcpy(buf, src, (size_t)n * sizeof(ttsort_u128_t));
        uint64_t t0 = ticks_now();
        ttsort_uint128(buf, n);
        ts[r] = ticks_now() - t0;
    }
    qsort(ts, (size_t)reps, sizeof(uint64_t), cmp_u64);
    double med = (double)ts[reps / 2];
    printf("u128 N=%6lld | %9.0f %s (%5.2f %s/el)\n", n, med, UNIT, med / (double)n, UNIT);
    free(src);
    free(buf);
    free(ts);
}

static void bench_f32_top8(long long n, int reps) {
    float *src = (float *)xmalloc((size_t)n * sizeof(float));
    float out[8];
    uint64_t *ts = (uint64_t *)xmalloc((size_t)reps * sizeof(uint64_t));
    for (long long i = 0; i < n; i++) src[i] = (float)((int32_t)xorshift64() % 100000) * 0.125f;
    for (int r = 0; r < 5; r++) ttsort_float32_topk_largest(src, n, 8, out);
    for (int r = 0; r < reps; r++) {
        uint64_t t0 = ticks_now();
        ttsort_float32_topk_largest(src, n, 8, out);
        ts[r] = ticks_now() - t0;
    }
    qsort(ts, (size_t)reps, sizeof(uint64_t), cmp_u64);
    double med = (double)ts[reps / 2];
    printf("f32t8 N=%5lld | %9.0f %s (%5.3f %s/el)\n", n, med, UNIT, med / (double)n, UNIT);
    free(src);
    free(ts);
}

static void bench_argtop8_f32(long long n, int reps) {
    float *src = (float *)xmalloc((size_t)n * sizeof(float));
    uint64_t out[8];
    uint64_t *ts = (uint64_t *)xmalloc((size_t)reps * sizeof(uint64_t));
    for (long long i = 0; i < n; i++) src[i] = (float)((int32_t)xorshift64() % 100000) * 0.125f;
    for (int r = 0; r < 5; r++) ttsort_argtopk_f32(src, n, 8, out, 1, NULL, 0u);
    for (int r = 0; r < reps; r++) {
        uint64_t t0 = ticks_now();
        ttsort_argtopk_f32(src, n, 8, out, 1, NULL, 0u);
        ts[r] = ticks_now() - t0;
    }
    qsort(ts, (size_t)reps, sizeof(uint64_t), cmp_u64);
    double med = (double)ts[reps / 2];
    printf("arg8f N=%5lld | %9.0f %s (%5.3f %s/el)\n", n, med, UNIT, med / (double)n, UNIT);
    free(src);
    free(ts);
}

int main(void) {
    printf("ttsort v%d.%d.%d (backend=%s)\n\n",
           TTSORT_VERSION_MAJOR, TTSORT_VERSION_MINOR, TTSORT_VERSION_PATCH,
           ttsort_backend_name());

    const long long ns32[] = {
        8, 16, 32, 64, 128, 256, 512, 761, 1024, 2048, 4096, 8192, 16384, 32768, 65536
    };
    for (size_t i = 0; i < sizeof(ns32) / sizeof(ns32[0]); i++) {
        int reps = ns32[i] <= 256 ? 1000 : (ns32[i] <= 4096 ? 300 : (ns32[i] <= 16384 ? 100 : 40));
        bench_i32(ns32[i], reps);
    }

    printf("\n");
    const long long ns64[] = {
        8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384
    };
    for (size_t i = 0; i < sizeof(ns64) / sizeof(ns64[0]); i++) {
        int reps = ns64[i] <= 256 ? 1000 : (ns64[i] <= 2048 ? 300 : 80);
        bench_i64(ns64[i], reps);
    }

    printf("\n");
    const long long ntk[] = { 64, 256, 761, 1024, 4096, 16384, 65536 };
    for (size_t i = 0; i < sizeof(ntk) / sizeof(ntk[0]); i++) {
        bench_top8(ntk[i], ntk[i] <= 4096 ? 500 : 100);
    }

    printf("\n");
    const long long ns16[] = { 64, 256, 1024, 4096, 16384 };
    for (size_t i = 0; i < sizeof(ns16) / sizeof(ns16[0]); i++) {
        bench_i16(ns16[i], ns16[i] <= 4096 ? 300 : 80);
    }

    printf("\n");
    const long long ns128[] = { 64, 256, 1024, 4096 };
    for (size_t i = 0; i < sizeof(ns128) / sizeof(ns128[0]); i++) {
        bench_u128(ns128[i], ns128[i] <= 1024 ? 300 : 80);
    }

    printf("\n");
    const long long ntk_new[] = { 256, 1024, 4096, 16384, 65536 };
    for (size_t i = 0; i < sizeof(ntk_new) / sizeof(ntk_new[0]); i++) {
        int reps = ntk_new[i] <= 4096 ? 500 : 100;
        bench_f32_top8(ntk_new[i], reps);
        bench_argtop8_f32(ntk_new[i], reps);
    }
    return 0;
}
