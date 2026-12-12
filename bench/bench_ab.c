/* Single-process dlopen interleaved A/B benchmark between two libttsort builds. */
#if defined(__linux__)
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#define UNIT "cyc"
static inline uint64_t now_ticks(void) { unsigned a; return __rdtscp(&a); }
#elif defined(__APPLE__)
#define UNIT "ns"
static inline uint64_t now_ticks(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
#else
#define UNIT "ns"
static inline uint64_t now_ticks(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
#endif

typedef const char *(*fn_name)(void);
typedef void (*fn_i32)(int32_t *, long long);
typedef void (*fn_i64)(int64_t *, long long);
typedef void (*fn_tk32)(const int32_t *, long long, long long, int32_t *);
typedef void (*fn_tk64)(const int64_t *, long long, long long, int64_t *);

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void *alloc64(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 64, n) != 0) abort();
    return p;
}

static void *req_sym(void *h, const char *name) {
    void *p = dlsym(h, name);
    if (!p) {
        fprintf(stderr, "dlsym(%s): %s\n", name, dlerror());
        exit(1);
    }
    return p;
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    void *hb = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    void *hh = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    if (!hb || !hh) {
        fprintf(stderr, "dlopen: %s\n", dlerror());
        return 1;
    }

    fn_name nb = (fn_name)req_sym(hb, "ttsort_backend_name");
    fn_name nh = (fn_name)req_sym(hh, "ttsort_backend_name");
    printf("Interleaved A/B | base=%s vs head=%s (unit=%s)\n", nb(), nh(), UNIT);

    fn_i32 b32 = (fn_i32)req_sym(hb, "ttsort_int32");
    fn_i32 h32 = (fn_i32)req_sym(hh, "ttsort_int32");
    fn_i64 b64 = (fn_i64)req_sym(hb, "ttsort_int64");
    fn_i64 h64 = (fn_i64)req_sym(hh, "ttsort_int64");
    fn_tk32 btk32 = (fn_tk32)req_sym(hb, "ttsort_int32_topk");
    fn_tk32 htk32 = (fn_tk32)req_sym(hh, "ttsort_int32_topk");
    fn_tk64 btk64 = (fn_tk64)req_sym(hb, "ttsort_int64_topk");
    fn_tk64 htk64 = (fn_tk64)req_sym(hh, "ttsort_int64_topk");

    const long long sizes[] = {
        16, 32, 64, 128, 256, 512, 761, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072
    };
    const int ns = (int)(sizeof(sizes) / sizeof(sizes[0]));
    int32_t *s32 = alloc64(131072 * sizeof(int32_t));
    int32_t *a32 = alloc64(131072 * sizeof(int32_t));
    int32_t *c32 = alloc64(131072 * sizeof(int32_t));
    int64_t *s64 = alloc64(131072 * sizeof(int64_t));
    int64_t *a64 = alloc64(131072 * sizeof(int64_t));
    int64_t *c64 = alloc64(131072 * sizeof(int64_t));

    uint64_t rng = 0x123456789abcdef0ULL;
    for (int i = 0; i < 131072; i++) {
        s32[i] = (int32_t)splitmix64(&rng);
        s64[i] = (int64_t)splitmix64(&rng);
    }

    printf("\n=== int32 ===\n");
    for (int i = 0; i < ns; i++) {
        long long n = sizes[i];
        int trials = (n <= 1024) ? 51 : (n <= 16384) ? 21 : 9;
        uint64_t tb[64], th[64];
        memcpy(a32, s32, (size_t)n * 4);
        b32(a32, n);
        memcpy(c32, s32, (size_t)n * 4);
        h32(c32, n);
        if (memcmp(a32, c32, (size_t)n * 4) != 0) {
            fprintf(stderr, "MISMATCH i32 N=%lld\n", n);
            return 2;
        }
        for (int t = 0; t < trials; t++) {
            if (t & 1) {
                memcpy(a32, s32, (size_t)n * 4);
                uint64_t t0 = now_ticks(); b32(a32, n); tb[t] = now_ticks() - t0;
                memcpy(c32, s32, (size_t)n * 4);
                uint64_t t1 = now_ticks(); h32(c32, n); th[t] = now_ticks() - t1;
            } else {
                memcpy(c32, s32, (size_t)n * 4);
                uint64_t t1 = now_ticks(); h32(c32, n); th[t] = now_ticks() - t1;
                memcpy(a32, s32, (size_t)n * 4);
                uint64_t t0 = now_ticks(); b32(a32, n); tb[t] = now_ticks() - t0;
            }
        }
        qsort(tb, (size_t)trials, sizeof(uint64_t), cmp_u64);
        qsort(th, (size_t)trials, sizeof(uint64_t), cmp_u64);
        double mb = (double)tb[trials / 2], mh = (double)th[trials / 2];
        printf("i32 N=%6lld | base %9.0f | head %9.0f | %5.2fx\n",
               n, mb, mh, mh > 0 ? mb / mh : 0.0);
    }

    printf("\n=== int64 ===\n");
    for (int i = 0; i < ns; i++) {
        long long n = sizes[i];
        int trials = (n <= 1024) ? 51 : (n <= 16384) ? 21 : 9;
        uint64_t tb[64], th[64];
        memcpy(a64, s64, (size_t)n * 8);
        b64(a64, n);
        memcpy(c64, s64, (size_t)n * 8);
        h64(c64, n);
        if (memcmp(a64, c64, (size_t)n * 8) != 0) {
            fprintf(stderr, "MISMATCH i64 N=%lld\n", n);
            return 2;
        }
        for (int t = 0; t < trials; t++) {
            if (t & 1) {
                memcpy(a64, s64, (size_t)n * 8);
                uint64_t t0 = now_ticks(); b64(a64, n); tb[t] = now_ticks() - t0;
                memcpy(c64, s64, (size_t)n * 8);
                uint64_t t1 = now_ticks(); h64(c64, n); th[t] = now_ticks() - t1;
            } else {
                memcpy(c64, s64, (size_t)n * 8);
                uint64_t t1 = now_ticks(); h64(c64, n); th[t] = now_ticks() - t1;
                memcpy(a64, s64, (size_t)n * 8);
                uint64_t t0 = now_ticks(); b64(a64, n); tb[t] = now_ticks() - t0;
            }
        }
        qsort(tb, (size_t)trials, sizeof(uint64_t), cmp_u64);
        qsort(th, (size_t)trials, sizeof(uint64_t), cmp_u64);
        double mb = (double)tb[trials / 2], mh = (double)th[trials / 2];
        printf("i64 N=%6lld | base %9.0f | head %9.0f | %5.2fx\n",
               n, mb, mh, mh > 0 ? mb / mh : 0.0);
    }

    const long long ks[] = {1, 2, 4, 8, 16, 32};
    const long long tns[] = {1024, 16384, 65536};
    int32_t o32a[64], o32b[64];
    int64_t o64a[64], o64b[64];

    printf("\n=== tk32 ===\n");
    for (int ki = 0; ki < 6; ki++) {
        for (int ni = 0; ni < 3; ni++) {
            long long k = ks[ki], n = tns[ni];
            int trials = (n <= 4096) ? 41 : 15;
            uint64_t tb[64], th[64];
            btk32(s32, n, k, o32a);
            htk32(s32, n, k, o32b);
            if (memcmp(o32a, o32b, (size_t)k * 4) != 0) {
                fprintf(stderr, "MISMATCH tk32 k=%lld N=%lld\n", k, n);
                return 2;
            }
            for (int t = 0; t < trials; t++) {
                if (t & 1) {
                    uint64_t t0 = now_ticks(); btk32(s32, n, k, o32a); tb[t] = now_ticks() - t0;
                    uint64_t t1 = now_ticks(); htk32(s32, n, k, o32b); th[t] = now_ticks() - t1;
                } else {
                    uint64_t t1 = now_ticks(); htk32(s32, n, k, o32b); th[t] = now_ticks() - t1;
                    uint64_t t0 = now_ticks(); btk32(s32, n, k, o32a); tb[t] = now_ticks() - t0;
                }
            }
            qsort(tb, (size_t)trials, sizeof(uint64_t), cmp_u64);
            qsort(th, (size_t)trials, sizeof(uint64_t), cmp_u64);
            double mb = (double)tb[trials / 2], mh = (double)th[trials / 2];
            printf("tk32 k=%2lld N=%5lld | base %8.0f | head %8.0f | %5.2fx\n",
                   k, n, mb, mh, mh > 0 ? mb / mh : 0.0);
        }
    }

    printf("\n=== tk64 ===\n");
    for (int ki = 0; ki < 6; ki++) {
        for (int ni = 0; ni < 3; ni++) {
            long long k = ks[ki], n = tns[ni];
            int trials = (n <= 4096) ? 41 : 15;
            uint64_t tb[64], th[64];
            btk64(s64, n, k, o64a);
            htk64(s64, n, k, o64b);
            if (memcmp(o64a, o64b, (size_t)k * 8) != 0) {
                fprintf(stderr, "MISMATCH tk64 k=%lld N=%lld\n", k, n);
                return 2;
            }
            for (int t = 0; t < trials; t++) {
                if (t & 1) {
                    uint64_t t0 = now_ticks(); btk64(s64, n, k, o64a); tb[t] = now_ticks() - t0;
                    uint64_t t1 = now_ticks(); htk64(s64, n, k, o64b); th[t] = now_ticks() - t1;
                } else {
                    uint64_t t1 = now_ticks(); htk64(s64, n, k, o64b); th[t] = now_ticks() - t1;
                    uint64_t t0 = now_ticks(); btk64(s64, n, k, o64a); tb[t] = now_ticks() - t0;
                }
            }
            qsort(tb, (size_t)trials, sizeof(uint64_t), cmp_u64);
            qsort(th, (size_t)trials, sizeof(uint64_t), cmp_u64);
            double mb = (double)tb[trials / 2], mh = (double)th[trials / 2];
            printf("tk64 k=%2lld N=%5lld | base %8.0f | head %8.0f | %5.2fx\n",
                   k, n, mb, mh, mh > 0 ? mb / mh : 0.0);
        }
    }
    return 0;
}
