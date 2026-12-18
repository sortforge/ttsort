/* Single-process dlopen SUPERCOP crypto_sort harness with warmup-stabilized interleaved timing. */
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
#define UNIT "cyc/el"
static inline uint64_t now_start(void) { unsigned a; _mm_lfence(); return __rdtscp(&a); }
static inline uint64_t now_end(void)   { unsigned a; uint64_t t = __rdtscp(&a); _mm_lfence(); return t; }
#elif defined(__APPLE__)
#define UNIT "ns/el"
static inline uint64_t now_start(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static inline uint64_t now_end(void)   { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
#else
#define UNIT "ns/el"
static inline uint64_t now_ticks(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
static inline uint64_t now_start(void) { return now_ticks(); }
static inline uint64_t now_end(void)   { return now_ticks(); }
#endif

typedef void (*sort_fn)(void *, long long);

static int cmp_i16(const void *a, const void *b) {
    int16_t x = *(const int16_t *)a, y = *(const int16_t *)b;
    return (x > y) - (x < y);
}

static int cmp_i32(const void *a, const void *b) {
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return (x > y) - (x < y);
}

static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static int cmp_i64(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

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

#define MAX_IMPLS 24

typedef struct {
    const char *name;
    sort_fn fn;
    int is_ttsort;
    int is_djb;
} Impl;

/* Clear x86 AVX-512 frequency-license state via scalar busy-spin (avoids idle C-state downclock). */
static void cool_down_isa(int need) {
#if defined(__x86_64__) || defined(_M_X64)
    if (!need) return;
    uint64_t t0 = now_start();
    volatile uint64_t x = 0x9e3779b97f4a7c15ULL;
    while (now_end() - t0 < 8000000ULL) {
        x = (x ^ (x >> 13)) * 0xbf58476d1ce4e5b9ULL;
    }
#else
    (void)need;
#endif
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const char *prim = argv[1];
    size_t elem_sz = 8;
    int (*qcmp)(const void *, const void *) = cmp_u64;
    if (strcmp(prim, "int16") == 0) {
        elem_sz = 2;
        qcmp = cmp_i16;
    } else if (strcmp(prim, "int32") == 0) {
        elem_sz = 4;
        qcmp = cmp_i32;
    } else if (strcmp(prim, "uint32") == 0) {
        elem_sz = 4;
        qcmp = cmp_u32;
    } else if (strcmp(prim, "int64") == 0) {
        elem_sz = 8;
        qcmp = cmp_i64;
    }

    const char *json_path = getenv("TTSORT_JSON_OUT");
    FILE *jf = NULL;
    if (json_path && json_path[0]) {
        jf = fopen(json_path, "a");
        if (!jf) {
            perror("fopen TTSORT_JSON_OUT");
            return 1;
        }
    }

    Impl impls[MAX_IMPLS];
    int nimpl = 0;
    for (int i = 2; i < argc && nimpl < MAX_IMPLS; i++) {
        char *eq = strchr(argv[i], '=');
        if (!eq) continue;
        *eq = '\0';
        const char *name = argv[i];
        const char *path = eq + 1;
        void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!h) {
            fprintf(stderr, "skip %s: %s\n", name, dlerror());
            continue;
        }
        sort_fn fn = (sort_fn)dlsym(h, "crypto_sort");
        if (!fn) {
            fprintf(stderr, "skip %s: missing crypto_sort\n", name);
            continue;
        }
        impls[nimpl].name = name;
        impls[nimpl].fn = fn;
        impls[nimpl].is_ttsort = (strncmp(name, "ttsort", 6) == 0);
        impls[nimpl].is_djb = (strcmp(name, "2026avx2") == 0 ||
                               strcmp(name, "avx2") == 0 ||
                               strcmp(name, "sse42") == 0 ||
                               strstr(name, "useint32") != NULL ||
                               strstr(name, "useint64") != NULL ||
                               strcmp(name, "neon") == 0 ||
                               strcmp(name, "aarch64") == 0);
        nimpl++;
    }
    if (nimpl == 0) {
        if (jf) fclose(jf);
        return 1;
    }

    const long long sizes[] = {16, 32, 64, 128, 256, 512, 761, 768, 1024, 1536, 4096, 16384, 65536};
    const int ns = (int)(sizeof(sizes) / sizeof(sizes[0]));
    const long long maxn = 65536;
    uint8_t *src = alloc64((size_t)maxn * elem_sz);
    uint8_t *buf = alloc64((size_t)maxn * elem_sz);
    uint8_t *ref = alloc64((size_t)maxn * elem_sz);
    uint64_t rng = 0x243f6a8885a308d3ULL;
    for (long long i = 0; i < maxn; i++) {
        uint64_t v = splitmix64(&rng);
        if (elem_sz == 2) ((int16_t *)src)[i] = (int16_t)v;
        else if (elem_sz == 4) ((int32_t *)src)[i] = (int32_t)v;
        else ((uint64_t *)src)[i] = v;
    }

    printf("\n=== SUPERCOP %s (%s) ===\n", prim, UNIT);
    printf("%-7s", "N");
    for (int k = 0; k < nimpl; k++) printf(" | %13s", impls[k].name);
    printf(" | %10s\n", "vs djbsort");
    printf("-------");
    for (int k = 0; k < nimpl; k++) printf("-+--------------");
    printf("-+-----------\n");

    int has_512 = 0;
    for (int k = 0; k < nimpl; k++) {
        if (strstr(impls[k].name, "avx512") != NULL) has_512 = 1;
    }

    const int rounds = 5;
    uint64_t samples[MAX_IMPLS][128];

    for (int si = 0; si < ns; si++) {
        long long n = sizes[si];
        size_t bytes = (size_t)n * elem_sz;
        memcpy(ref, src, bytes);
        qsort(ref, (size_t)n, elem_sz, qcmp);

        for (int k = 0; k < nimpl; k++) {
            memcpy(buf, src, bytes);
            impls[k].fn(buf, n);
            if (memcmp(buf, ref, bytes) != 0) {
                fprintf(stderr, "MISMATCH %s/%s N=%lld\n", prim, impls[k].name, n);
                if (jf) fclose(jf);
                return 3;
            }
        }

        int iters = (n <= 1024) ? 15 : (n <= 16384) ? 7 : 5;
        int warm  = (n <= 512) ? 256 : (n <= 2048) ? 24 : 3;
        int cnt[MAX_IMPLS];
        memset(cnt, 0, sizeof(cnt));

        /* Blocked interleaved rounds with cooldown + warmup isolate AVX-512 frequency license state. */
        for (int r = 0; r < rounds; r++) {
            for (int j = 0; j < nimpl; j++) {
                int k = (j + r) % nimpl;
                cool_down_isa(has_512);
                for (int w = 0; w < warm; w++) {
                    memcpy(buf, src, bytes);
                    impls[k].fn(buf, n);
                }
                for (int it = 0; it < iters; it++) {
                    memcpy(buf, src, bytes);
                    uint64_t t0 = now_start();
                    impls[k].fn(buf, n);
                    samples[k][cnt[k]++] = now_end() - t0;
                }
            }
        }

        double med[MAX_IMPLS], p25[MAX_IMPLS], p75[MAX_IMPLS];
        double best_tt = 1e30, best_djb = 1e30;
        for (int k = 0; k < nimpl; k++) {
            qsort(samples[k], (size_t)cnt[k], sizeof(uint64_t), cmp_u64);
            med[k] = (double)samples[k][cnt[k] / 2] / (double)n;
            p25[k] = (double)samples[k][cnt[k] / 4] / (double)n;
            p75[k] = (double)samples[k][(3 * cnt[k]) / 4] / (double)n;
            if (impls[k].is_ttsort && med[k] < best_tt) best_tt = med[k];
            if (impls[k].is_djb && med[k] < best_djb) best_djb = med[k];
        }

        printf("%-7lld", n);
        for (int k = 0; k < nimpl; k++) printf(" | %13.2f", med[k]);
        if (best_tt < 1e29 && best_djb < 1e29) {
            printf(" | %9.2fx\n", best_djb / best_tt);
        } else {
            printf(" | %10s\n", "n/a");
        }

        if (jf) {
            fprintf(jf, "{\"suite\":\"supercop\",\"primitive\":\"%s\",\"unit\":\"%s\",\"n\":%lld,\"impls\":{",
                    prim, UNIT, n);
            for (int k = 0; k < nimpl; k++) {
                fprintf(jf, "%s\"%s\":{\"median\":%.4f,\"p25\":%.4f,\"p75\":%.4f,\"iqr\":%.4f}",
                        k ? "," : "", impls[k].name, med[k], p25[k], p75[k], p75[k] - p25[k]);
            }
            fprintf(jf, "}}\n");
        }
    }

    if (jf) fclose(jf);
    free(src);
    free(buf);
    free(ref);
    return 0;
}
