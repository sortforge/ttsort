/* Single-process dlopen interleaved benchmark for ttsort oblivious primitives across backends. */
#if defined(__linux__)
#define _GNU_SOURCE
#endif
#include "ttsort.h"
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
    if (posix_memalign(&p, 64, n ? n : 64) != 0) abort();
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

#define MAX_BACKENDS 8
#define MAX_SLOTS    12

typedef struct {
    const char *name;
    void (*int16_fn)(int16_t *, long long);
    void (*int32_fn)(int32_t *, long long);
    void (*float32_fn)(float *, long long);
    void (*uint128_fn)(ttsort_u128_t *, long long);
    long long (*compact_u32_fn)(uint32_t *, const uint8_t *, long long);
    long long (*compact_u64_fn)(uint64_t *, const uint8_t *, long long);
    long long (*compact_bytes_fn)(void *, const uint8_t *, long long, size_t);
    void (*kv_u64_u64_fn)(uint64_t *, uint64_t *, long long);
    void (*kv_f32_u32_fn)(float *, uint32_t *, long long);
    void (*kv_f32_u64_fn)(float *, uint64_t *, long long);
    void (*topk_i32_fn)(const int32_t *, long long, long long, int32_t *);
    void (*topk_kv_f32_u32_fn)(const float *, const uint32_t *, long long, long long,
                               float *, uint32_t *, int, void *, size_t);
    void (*topk_kv_f32_u64_fn)(const float *, const uint64_t *, long long, long long,
                               float *, uint64_t *, int, void *, size_t);
    void (*argtopk_f32_fn)(const float *, long long, long long, uint64_t *, int, void *, size_t);
    void (*argsort_f32_fn)(const float *, long long, uint64_t *, int, void *, size_t);
    int32_t (*select_i32_fn)(const int32_t *, long long, long long);
    float   (*select_f32_fn)(const float *, long long, long long);
    int64_t (*select_i64_fn)(const int64_t *, long long, long long);
    double  (*select_f64_fn)(const double *, long long, long long);
} Backend;

static volatile uint64_t g_sink = 0;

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

static void emit_row(FILE *jf, const char *op, long long n, int nslots,
                     const char **names, uint64_t samples[MAX_SLOTS][128], const int *cnt) {
    double med[MAX_SLOTS], p25[MAX_SLOTS], p75[MAX_SLOTS];
    for (int k = 0; k < nslots; k++) {
        qsort(samples[k], (size_t)cnt[k], sizeof(uint64_t), cmp_u64);
        med[k] = (double)samples[k][cnt[k] / 2] / (double)n;
        p25[k] = (double)samples[k][cnt[k] / 4] / (double)n;
        p75[k] = (double)samples[k][(3 * cnt[k]) / 4] / (double)n;
    }
    printf("%-7lld", n);
    for (int k = 0; k < nslots; k++) printf(" | %12.2f", med[k]);
    if (nslots >= 2 && med[0] > 0.0) {
        printf(" | %8.2fx\n", med[nslots - 1] / med[0]);
    } else {
        printf("\n");
    }
    if (jf) {
        fprintf(jf, "{\"suite\":\"primitives\",\"op\":\"%s\",\"unit\":\"%s\",\"n\":%lld,\"impls\":{",
                op, UNIT, n);
        for (int k = 0; k < nslots; k++) {
            fprintf(jf, "%s\"%s\":{\"median\":%.4f,\"p25\":%.4f,\"p75\":%.4f,\"iqr\":%.4f}",
                    k ? "," : "", names[k], med[k], p25[k], p75[k], p75[k] - p25[k]);
        }
        fprintf(jf, "}}\n");
    }
}

static void print_hdr(const char *op, int nslots, const char **names, const char *ratio_lbl) {
    printf("\n=== PRIMITIVE %s (%s) ===\n", op, UNIT);
    printf("%-7s", "N");
    for (int k = 0; k < nslots; k++) printf(" | %12s", names[k]);
    if (nslots >= 2) printf(" | %9s", ratio_lbl);
    printf("\n-------");
    for (int k = 0; k < nslots; k++) printf("-+-------------");
    if (nslots >= 2) printf("-+----------");
    printf("\n");
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s name=libpath.so [...]\n", argv[0]);
        return 2;
    }

    Backend bs[MAX_BACKENDS];
    int nb = 0;
    for (int i = 1; i < argc && nb < MAX_BACKENDS; i++) {
        char *eq = strchr(argv[i], '=');
        if (!eq) continue;
        *eq = '\0';
        void *h = dlopen(eq + 1, RTLD_NOW | RTLD_LOCAL);
        if (!h) {
            fprintf(stderr, "skip %s: %s\n", argv[i], dlerror());
            continue;
        }
        Backend *b = &bs[nb++];
        b->name = argv[i];
        b->int16_fn = (void (*)(int16_t *, long long))req_sym(h, "ttsort_int16");
        b->int32_fn = (void (*)(int32_t *, long long))req_sym(h, "ttsort_int32");
        b->float32_fn = (void (*)(float *, long long))req_sym(h, "ttsort_float32");
        b->uint128_fn = (void (*)(ttsort_u128_t *, long long))req_sym(h, "ttsort_uint128");
        b->compact_u32_fn = (long long (*)(uint32_t *, const uint8_t *, long long))req_sym(h, "ttsort_compact_u32");
        b->compact_u64_fn = (long long (*)(uint64_t *, const uint8_t *, long long))req_sym(h, "ttsort_compact_u64");
        b->compact_bytes_fn = (long long (*)(void *, const uint8_t *, long long, size_t))req_sym(h, "ttsort_compact_bytes");
        b->kv_u64_u64_fn = (void (*)(uint64_t *, uint64_t *, long long))req_sym(h, "ttsort_kv_u64_u64");
        b->kv_f32_u32_fn = (void (*)(float *, uint32_t *, long long))req_sym(h, "ttsort_kv_f32_u32");
        b->kv_f32_u64_fn = (void (*)(float *, uint64_t *, long long))req_sym(h, "ttsort_kv_f32_u64");
        b->topk_i32_fn = (void (*)(const int32_t *, long long, long long, int32_t *))req_sym(h, "ttsort_int32_topk");
        b->topk_kv_f32_u32_fn = (void (*)(const float *, const uint32_t *, long long, long long,
                                          float *, uint32_t *, int, void *, size_t))req_sym(h, "ttsort_topk_kv_f32_u32");
        b->topk_kv_f32_u64_fn = (void (*)(const float *, const uint64_t *, long long, long long,
                                          float *, uint64_t *, int, void *, size_t))req_sym(h, "ttsort_topk_kv_f32_u64");
        b->argtopk_f32_fn = (void (*)(const float *, long long, long long, uint64_t *, int, void *, size_t))req_sym(h, "ttsort_argtopk_f32");
        b->argsort_f32_fn = (void (*)(const float *, long long, uint64_t *, int, void *, size_t))req_sym(h, "ttsort_argsort_f32");
        b->select_i32_fn = (int32_t (*)(const int32_t *, long long, long long))req_sym(h, "ttsort_int32_select");
        b->select_f32_fn = (float (*)(const float *, long long, long long))req_sym(h, "ttsort_float32_select");
        b->select_i64_fn = (int64_t (*)(const int64_t *, long long, long long))req_sym(h, "ttsort_int64_select");
        b->select_f64_fn = (double (*)(const double *, long long, long long))req_sym(h, "ttsort_float64_select");
    }
    if (nb == 0) return 1;

    const char *json_path = getenv("TTSORT_JSON_OUT");
    FILE *jf = NULL;
    if (json_path && json_path[0]) {
        jf = fopen(json_path, "a");
        if (!jf) { perror("fopen TTSORT_JSON_OUT"); return 1; }
    }

    const long long MAXN = 65536;
    int16_t  *s16  = alloc64(MAXN * sizeof(int16_t));
    int16_t  *b16  = alloc64(MAXN * sizeof(int16_t));
    int16_t  *r16  = alloc64(MAXN * sizeof(int16_t));
    int32_t  *s32  = alloc64(MAXN * sizeof(int32_t));
    int32_t  *b32  = alloc64(MAXN * sizeof(int32_t));
    int32_t  *r32  = alloc64(MAXN * sizeof(int32_t));
    uint32_t *su32 = alloc64(MAXN * sizeof(uint32_t));
    uint32_t *sv32 = alloc64(MAXN * sizeof(uint32_t));
    uint32_t *bu32 = alloc64(MAXN * sizeof(uint32_t));
    uint32_t *ru32 = alloc64(MAXN * sizeof(uint32_t));
    uint64_t *su64 = alloc64(MAXN * sizeof(uint64_t));
    uint64_t *bu64 = alloc64(MAXN * sizeof(uint64_t));
    uint64_t *ru64 = alloc64(MAXN * sizeof(uint64_t));
    uint64_t *sv64 = alloc64(MAXN * sizeof(uint64_t));
    uint64_t *bv64 = alloc64(MAXN * sizeof(uint64_t));
    uint64_t *rv64 = alloc64(MAXN * sizeof(uint64_t));
    float    *sf32 = alloc64(MAXN * sizeof(float));
    float    *bf32 = alloc64(MAXN * sizeof(float));
    float    *rf32 = alloc64(MAXN * sizeof(float));
    ttsort_u128_t *s128 = alloc64(MAXN * sizeof(ttsort_u128_t));
    ttsort_u128_t *b128 = alloc64(MAXN * sizeof(ttsort_u128_t));
    ttsort_u128_t *r128 = alloc64(MAXN * sizeof(ttsort_u128_t));
    uint8_t  *marks = alloc64(MAXN);

    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    for (long long i = 0; i < MAXN; i++) {
        uint64_t v = splitmix64(&rng);
        s16[i] = (int16_t)v;
        s32[i] = (int32_t)v;
        su32[i] = (uint32_t)v;
        sv32[i] = (uint32_t)i;
        su64[i] = v;
        sv64[i] = (uint64_t)i;
        sf32[i] = (float)((int32_t)(v & 0x1fffffU) - 1048576) * 0.125f;
        s128[i].lo = v;
        s128[i].hi = splitmix64(&rng);
        marks[i] = (uint8_t)((v >> 63) & 1u);
    }

    const char *bnames[MAX_SLOTS];
    int has_512 = 0;
    for (int i = 0; i < nb; i++) {
        bnames[i] = bs[i].name;
        if (strstr(bs[i].name, "avx512") != NULL) has_512 = 1;
    }

    const int rounds = 5;
    uint64_t samples[MAX_SLOTS][128];
    int cnt[MAX_SLOTS];

    /* 1. int16 */
    {
        const long long ns[] = {64, 256, 1024, 4096, 16384};
        print_hdr("int16", nb, bnames, "vs last");
        for (size_t si = 0; si < sizeof(ns)/sizeof(ns[0]); si++) {
            long long n = ns[si];
            size_t bytes = (size_t)n * sizeof(int16_t);
            memcpy(r16, s16, bytes); bs[0].int16_fn(r16, n);
            for (int k = 1; k < nb; k++) {
                memcpy(b16, s16, bytes); bs[k].int16_fn(b16, n);
                if (memcmp(b16, r16, bytes) != 0) { fprintf(stderr, "MISMATCH int16\n"); return 3; }
            }
            int iters = n <= 1024 ? 15 : 7, warm = n <= 1024 ? 32 : 6;
            memset(cnt, 0, sizeof(cnt));
            for (int r = 0; r < rounds; r++)
                for (int j = 0; j < nb; j++) {
                    int k = (j + r) % nb;
                    cool_down_isa(has_512);
                    for (int w = 0; w < warm; w++) { memcpy(b16, s16, bytes); bs[k].int16_fn(b16, n); }
                    for (int it = 0; it < iters; it++) {
                        memcpy(b16, s16, bytes);
                        uint64_t t0 = now_start(); bs[k].int16_fn(b16, n);
                        samples[k][cnt[k]++] = now_end() - t0;
                    }
                }
            emit_row(jf, "int16", n, nb, bnames, samples, cnt);
        }
    }

    /* 2. float32 */
    {
        const long long ns[] = {64, 256, 1024, 4096, 16384};
        print_hdr("float32", nb, bnames, "vs last");
        for (size_t si = 0; si < sizeof(ns)/sizeof(ns[0]); si++) {
            long long n = ns[si];
            size_t bytes = (size_t)n * sizeof(float);
            memcpy(rf32, sf32, bytes); bs[0].float32_fn(rf32, n);
            for (int k = 1; k < nb; k++) {
                memcpy(bf32, sf32, bytes); bs[k].float32_fn(bf32, n);
                if (memcmp(bf32, rf32, bytes) != 0) { fprintf(stderr, "MISMATCH float32\n"); return 3; }
            }
            int iters = n <= 1024 ? 15 : 7, warm = n <= 1024 ? 32 : 6;
            memset(cnt, 0, sizeof(cnt));
            for (int r = 0; r < rounds; r++)
                for (int j = 0; j < nb; j++) {
                    int k = (j + r) % nb;
                    cool_down_isa(has_512);
                    for (int w = 0; w < warm; w++) { memcpy(bf32, sf32, bytes); bs[k].float32_fn(bf32, n); }
                    for (int it = 0; it < iters; it++) {
                        memcpy(bf32, sf32, bytes);
                        uint64_t t0 = now_start(); bs[k].float32_fn(bf32, n);
                        samples[k][cnt[k]++] = now_end() - t0;
                    }
                }
            emit_row(jf, "float32", n, nb, bnames, samples, cnt);
        }
    }

    /* 3. uint128 */
    {
        const long long ns[] = {64, 256, 1024, 4096};
        print_hdr("uint128", nb, bnames, "vs last");
        for (size_t si = 0; si < sizeof(ns)/sizeof(ns[0]); si++) {
            long long n = ns[si];
            size_t bytes = (size_t)n * sizeof(ttsort_u128_t);
            memcpy(r128, s128, bytes); bs[0].uint128_fn(r128, n);
            for (int k = 1; k < nb; k++) {
                memcpy(b128, s128, bytes); bs[k].uint128_fn(b128, n);
                if (memcmp(b128, r128, bytes) != 0) { fprintf(stderr, "MISMATCH uint128\n"); return 3; }
            }
            int iters = n <= 1024 ? 11 : 5, warm = n <= 1024 ? 16 : 4;
            memset(cnt, 0, sizeof(cnt));
            for (int r = 0; r < rounds; r++)
                for (int j = 0; j < nb; j++) {
                    int k = (j + r) % nb;
                    cool_down_isa(has_512);
                    for (int w = 0; w < warm; w++) { memcpy(b128, s128, bytes); bs[k].uint128_fn(b128, n); }
                    for (int it = 0; it < iters; it++) {
                        memcpy(b128, s128, bytes);
                        uint64_t t0 = now_start(); bs[k].uint128_fn(b128, n);
                        samples[k][cnt[k]++] = now_end() - t0;
                    }
                }
            emit_row(jf, "uint128", n, nb, bnames, samples, cnt);
        }
    }

    /* 4. compact_u32 */
    {
        const long long ns[] = {256, 1024, 4096, 16384, 65536};
        print_hdr("compact_u32", nb, bnames, "vs last");
        for (size_t si = 0; si < sizeof(ns)/sizeof(ns[0]); si++) {
            long long n = ns[si];
            size_t bytes = (size_t)n * sizeof(uint32_t);
            memcpy(ru32, su32, bytes);
            long long mref = bs[0].compact_u32_fn(ru32, marks, n);
            for (int k = 1; k < nb; k++) {
                memcpy(bu32, su32, bytes);
                long long m = bs[k].compact_u32_fn(bu32, marks, n);
                if (m != mref || memcmp(bu32, ru32, (size_t)m * sizeof(uint32_t)) != 0) {
                    fprintf(stderr, "MISMATCH compact_u32\n"); return 3;
                }
            }
            int iters = n <= 1024 ? 15 : 7, warm = n <= 1024 ? 24 : 6;
            memset(cnt, 0, sizeof(cnt));
            for (int r = 0; r < rounds; r++)
                for (int j = 0; j < nb; j++) {
                    int k = (j + r) % nb;
                    cool_down_isa(has_512);
                    for (int w = 0; w < warm; w++) { memcpy(bu32, su32, bytes); g_sink += (uint64_t)bs[k].compact_u32_fn(bu32, marks, n); }
                    for (int it = 0; it < iters; it++) {
                        memcpy(bu32, su32, bytes);
                        uint64_t t0 = now_start();
                        long long m = bs[k].compact_u32_fn(bu32, marks, n);
                        samples[k][cnt[k]++] = now_end() - t0;
                        g_sink += (uint64_t)m;
                    }
                }
            emit_row(jf, "compact_u32", n, nb, bnames, samples, cnt);
        }
    }

    /* 5. compact_u64 */
    {
        const long long ns[] = {256, 1024, 4096, 16384, 65536};
        print_hdr("compact_u64", nb, bnames, "vs last");
        for (size_t si = 0; si < sizeof(ns)/sizeof(ns[0]); si++) {
            long long n = ns[si];
            size_t bytes = (size_t)n * sizeof(uint64_t);
            memcpy(ru64, su64, bytes);
            long long mref = bs[0].compact_u64_fn(ru64, marks, n);
            for (int k = 1; k < nb; k++) {
                memcpy(bu64, su64, bytes);
                long long m = bs[k].compact_u64_fn(bu64, marks, n);
                if (m != mref || memcmp(bu64, ru64, (size_t)m * sizeof(uint64_t)) != 0) {
                    fprintf(stderr, "MISMATCH compact_u64\n"); return 3;
                }
            }
            int iters = n <= 1024 ? 15 : 7, warm = n <= 1024 ? 24 : 6;
            memset(cnt, 0, sizeof(cnt));
            for (int r = 0; r < rounds; r++)
                for (int j = 0; j < nb; j++) {
                    int k = (j + r) % nb;
                    cool_down_isa(has_512);
                    for (int w = 0; w < warm; w++) { memcpy(bu64, su64, bytes); g_sink += (uint64_t)bs[k].compact_u64_fn(bu64, marks, n); }
                    for (int it = 0; it < iters; it++) {
                        memcpy(bu64, su64, bytes);
                        uint64_t t0 = now_start();
                        long long m = bs[k].compact_u64_fn(bu64, marks, n);
                        samples[k][cnt[k]++] = now_end() - t0;
                        g_sink += (uint64_t)m;
                    }
                }
            emit_row(jf, "compact_u64", n, nb, bnames, samples, cnt);
        }
    }

    /* 5b. compact_bytes_64 (64-byte elements; exercises L1/L2 cache-oblivious scaling) */
    {
        uint8_t *s64b = alloc64((size_t)MAXN * 64u);
        uint8_t *b64b = alloc64((size_t)MAXN * 64u);
        uint8_t *r64b = alloc64((size_t)MAXN * 64u);
        for (long long i = 0; i < MAXN; i++) {
            uint64_t tag = (uint64_t)i ^ 0x5a5a5a5a5a5a5a5aULL;
            memcpy(s64b + (size_t)i * 64u, &tag, 8u);
            memset(s64b + (size_t)i * 64u + 8u, (int)(i & 0xFF), 56u);
        }
        const long long ns[] = {256, 1024, 4096, 16384, 65536};
        print_hdr("compact_bytes_64", nb, bnames, "vs last");
        for (size_t si = 0; si < sizeof(ns)/sizeof(ns[0]); si++) {
            long long n = ns[si];
            size_t bytes = (size_t)n * 64u;
            memcpy(r64b, s64b, bytes);
            long long mref = bs[0].compact_bytes_fn(r64b, marks, n, 64u);
            for (int k = 1; k < nb; k++) {
                memcpy(b64b, s64b, bytes);
                long long m = bs[k].compact_bytes_fn(b64b, marks, n, 64u);
                if (m != mref || memcmp(b64b, r64b, (size_t)m * 64u) != 0) {
                    fprintf(stderr, "MISMATCH compact_bytes_64\n"); return 3;
                }
            }
            int iters = n <= 1024 ? 15 : (n <= 16384 ? 7 : 5);
            int warm  = n <= 1024 ? 16 : (n <= 16384 ? 4 : 2);
            memset(cnt, 0, sizeof(cnt));
            for (int r = 0; r < rounds; r++)
                for (int j = 0; j < nb; j++) {
                    int k = (j + r) % nb;
                    cool_down_isa(has_512);
                    for (int w = 0; w < warm; w++) {
                        memcpy(b64b, s64b, bytes);
                        g_sink += (uint64_t)bs[k].compact_bytes_fn(b64b, marks, n, 64u);
                    }
                    for (int it = 0; it < iters; it++) {
                        memcpy(b64b, s64b, bytes);
                        uint64_t t0 = now_start();
                        long long m = bs[k].compact_bytes_fn(b64b, marks, n, 64u);
                        samples[k][cnt[k]++] = now_end() - t0;
                        g_sink += (uint64_t)m;
                    }
                }
            emit_row(jf, "compact_bytes_64", n, nb, bnames, samples, cnt);
        }
        free(s64b); free(b64b); free(r64b);
    }

    /* 6. kv_u64_u64 */
    {
        const long long ns[] = {256, 1024, 4096, 16384};
        print_hdr("kv_u64_u64", nb, bnames, "vs last");
        for (size_t si = 0; si < sizeof(ns)/sizeof(ns[0]); si++) {
            long long n = ns[si];
            size_t bytes = (size_t)n * sizeof(uint64_t);
            memcpy(ru64, su64, bytes); memcpy(rv64, sv64, bytes);
            bs[0].kv_u64_u64_fn(ru64, rv64, n);
            uint8_t *seen = (uint8_t *)calloc((size_t)n, 1u);
            if (!seen) abort();
            for (long long j = 0; j < n; j++) {
                if (rv64[j] >= (uint64_t)n || seen[rv64[j]] || su64[rv64[j]] != ru64[j]) {
                    fprintf(stderr, "MISMATCH kv_u64_u64 ref payload\n"); return 3;
                }
                seen[rv64[j]] = 1u;
            }
            for (int k = 1; k < nb; k++) {
                memcpy(bu64, su64, bytes); memcpy(bv64, sv64, bytes);
                bs[k].kv_u64_u64_fn(bu64, bv64, n);
                if (memcmp(bu64, ru64, bytes) != 0) { fprintf(stderr, "MISMATCH kv_u64_u64\n"); return 3; }
                memset(seen, 0, (size_t)n);
                for (long long j = 0; j < n; j++) {
                    if (bv64[j] >= (uint64_t)n || seen[bv64[j]] || su64[bv64[j]] != bu64[j]) {
                        fprintf(stderr, "MISMATCH kv_u64_u64 payload\n"); return 3;
                    }
                    seen[bv64[j]] = 1u;
                }
            }
            free(seen);
            int iters = n <= 1024 ? 11 : 5, warm = n <= 1024 ? 16 : 3;
            memset(cnt, 0, sizeof(cnt));
            for (int r = 0; r < rounds; r++)
                for (int j = 0; j < nb; j++) {
                    int k = (j + r) % nb;
                    cool_down_isa(has_512);
                    for (int w = 0; w < warm; w++) { memcpy(bu64, su64, bytes); memcpy(bv64, sv64, bytes); bs[k].kv_u64_u64_fn(bu64, bv64, n); }
                    for (int it = 0; it < iters; it++) {
                        memcpy(bu64, su64, bytes); memcpy(bv64, sv64, bytes);
                        uint64_t t0 = now_start(); bs[k].kv_u64_u64_fn(bu64, bv64, n);
                        samples[k][cnt[k]++] = now_end() - t0;
                    }
                }
            emit_row(jf, "kv_u64_u64", n, nb, bnames, samples, cnt);
        }
    }

    /* 7. topk_i32_k8 (+ full int32 sort baseline from bs[0]) */
    {
        const long long ns[] = {1024, 4096, 16384, 65536};
        const char *slots[MAX_SLOTS];
        for (int i = 0; i < nb; i++) slots[i] = bs[i].name;
        slots[nb] = "full_sort";
        int nslots = nb + 1;
        print_hdr("topk_i32_k8", nslots, slots, "vs full");
        int32_t oref[8], ocur[8];
        for (size_t si = 0; si < sizeof(ns)/sizeof(ns[0]); si++) {
            long long n = ns[si];
            size_t bytes = (size_t)n * sizeof(int32_t);
            bs[0].topk_i32_fn(s32, n, 8, oref);
            for (int k = 1; k < nb; k++) {
                bs[k].topk_i32_fn(s32, n, 8, ocur);
                if (memcmp(ocur, oref, sizeof(oref)) != 0) { fprintf(stderr, "MISMATCH topk_i32\n"); return 3; }
            }
            int iters = n <= 4096 ? 15 : 7, warm = n <= 4096 ? 24 : 5;
            memset(cnt, 0, sizeof(cnt));
            for (int r = 0; r < rounds; r++)
                for (int j = 0; j < nslots; j++) {
                    int k = (j + r) % nslots;
                    cool_down_isa(has_512);
                    for (int w = 0; w < warm; w++) {
                        if (k < nb) { bs[k].topk_i32_fn(s32, n, 8, ocur); g_sink += (uint64_t)(uint32_t)ocur[0]; }
                        else { memcpy(b32, s32, bytes); bs[0].int32_fn(b32, n); g_sink += (uint64_t)(uint32_t)b32[0]; }
                    }
                    for (int it = 0; it < iters; it++) {
                        uint64_t t0;
                        if (k < nb) {
                            t0 = now_start();
                            bs[k].topk_i32_fn(s32, n, 8, ocur);
                            samples[k][cnt[k]++] = now_end() - t0;
                            g_sink += (uint64_t)(uint32_t)ocur[0];
                        } else {
                            memcpy(b32, s32, bytes);
                            t0 = now_start();
                            bs[0].int32_fn(b32, n);
                            samples[k][cnt[k]++] = now_end() - t0;
                            g_sink += (uint64_t)(uint32_t)b32[0];
                        }
                    }
                }
            emit_row(jf, "topk_i32_k8", n, nslots, slots, samples, cnt);
        }
    }

    /* 8. topk_kv_f32_u32_k8 (+ full kv_f32_u32 baseline from bs[0]) */
    {
        const long long ns[] = {1024, 4096, 16384};
        const char *slots[MAX_SLOTS];
        for (int i = 0; i < nb; i++) slots[i] = bs[i].name;
        slots[nb] = "full_kv";
        int nslots = nb + 1;
        print_hdr("topk_kv_f32_u32_k8", nslots, slots, "vs full");
        float ok_ref[8], ok_cur[8];
        uint32_t ov_ref[8], ov_cur[8];
        for (size_t si = 0; si < sizeof(ns)/sizeof(ns[0]); si++) {
            long long n = ns[si];
            size_t kbytes = (size_t)n * sizeof(float);
            size_t vbytes = (size_t)n * sizeof(uint32_t);
            bs[0].topk_kv_f32_u32_fn(sf32, sv32, n, 8, ok_ref, ov_ref, 1, NULL, 0);
            for (int j = 0; j < 8; j++) {
                if (ov_ref[j] >= (uint32_t)n || sf32[ov_ref[j]] != ok_ref[j]) {
                    fprintf(stderr, "MISMATCH topk_kv_f32_u32 ref payload\n"); return 3;
                }
                for (int jj = 0; jj < j; jj++)
                    if (ov_ref[jj] == ov_ref[j]) { fprintf(stderr, "DUP topk_kv_f32_u32 ref\n"); return 3; }
            }
            for (int k = 1; k < nb; k++) {
                bs[k].topk_kv_f32_u32_fn(sf32, sv32, n, 8, ok_cur, ov_cur, 1, NULL, 0);
                if (memcmp(ok_cur, ok_ref, sizeof(ok_ref)) != 0) { fprintf(stderr, "MISMATCH topk_kv_f32_u32\n"); return 3; }
                for (int j = 0; j < 8; j++) {
                    if (ov_cur[j] >= (uint32_t)n || sf32[ov_cur[j]] != ok_cur[j]) {
                        fprintf(stderr, "MISMATCH topk_kv_f32_u32 payload\n"); return 3;
                    }
                    for (int jj = 0; jj < j; jj++)
                        if (ov_cur[jj] == ov_cur[j]) { fprintf(stderr, "DUP topk_kv_f32_u32\n"); return 3; }
                }
            }
            int iters = n <= 4096 ? 15 : 7, warm = n <= 4096 ? 20 : 5;
            memset(cnt, 0, sizeof(cnt));
            for (int r = 0; r < rounds; r++)
                for (int j = 0; j < nslots; j++) {
                    int k = (j + r) % nslots;
                    cool_down_isa(has_512);
                    for (int w = 0; w < warm; w++) {
                        if (k < nb) { bs[k].topk_kv_f32_u32_fn(sf32, su32, n, 8, ok_cur, ov_cur, 1, NULL, 0); g_sink += ov_cur[0]; }
                        else { memcpy(bf32, sf32, kbytes); memcpy(bu32, su32, vbytes); bs[0].kv_f32_u32_fn(bf32, bu32, n); g_sink += bu32[0]; }
                    }
                    for (int it = 0; it < iters; it++) {
                        uint64_t t0;
                        if (k < nb) {
                            t0 = now_start();
                            bs[k].topk_kv_f32_u32_fn(sf32, su32, n, 8, ok_cur, ov_cur, 1, NULL, 0);
                            samples[k][cnt[k]++] = now_end() - t0;
                            g_sink += ov_cur[0];
                        } else {
                            memcpy(bf32, sf32, kbytes); memcpy(bu32, su32, vbytes);
                            t0 = now_start();
                            bs[0].kv_f32_u32_fn(bf32, bu32, n);
                            samples[k][cnt[k]++] = now_end() - t0;
                            g_sink += bu32[0];
                        }
                    }
                }
            emit_row(jf, "topk_kv_f32_u32_k8", n, nslots, slots, samples, cnt);
        }
    }

    /* 9. topk_kv_f32_u64_k8 (+ full kv_f32_u64 baseline from bs[0]) */
    {
        const long long ns[] = {1024, 4096, 16384};
        const char *slots[MAX_SLOTS];
        for (int i = 0; i < nb; i++) slots[i] = bs[i].name;
        slots[nb] = "full_kv";
        int nslots = nb + 1;
        print_hdr("topk_kv_f32_u64_k8", nslots, slots, "vs full");
        float ok_ref[8], ok_cur[8];
        uint64_t ov_ref[8], ov_cur[8];
        for (size_t si = 0; si < sizeof(ns)/sizeof(ns[0]); si++) {
            long long n = ns[si];
            size_t kbytes = (size_t)n * sizeof(float);
            size_t vbytes = (size_t)n * sizeof(uint64_t);
            bs[0].topk_kv_f32_u64_fn(sf32, sv64, n, 8, ok_ref, ov_ref, 1, NULL, 0);
            for (int j = 0; j < 8; j++) {
                if (ov_ref[j] >= (uint64_t)n || sf32[ov_ref[j]] != ok_ref[j]) {
                    fprintf(stderr, "MISMATCH topk_kv_f32_u64 ref payload\n"); return 3;
                }
                for (int jj = 0; jj < j; jj++)
                    if (ov_ref[jj] == ov_ref[j]) { fprintf(stderr, "DUP topk_kv_f32_u64 ref\n"); return 3; }
            }
            for (int k = 1; k < nb; k++) {
                bs[k].topk_kv_f32_u64_fn(sf32, sv64, n, 8, ok_cur, ov_cur, 1, NULL, 0);
                if (memcmp(ok_cur, ok_ref, sizeof(ok_ref)) != 0) { fprintf(stderr, "MISMATCH topk_kv_f32_u64\n"); return 3; }
                for (int j = 0; j < 8; j++) {
                    if (ov_cur[j] >= (uint64_t)n || sf32[ov_cur[j]] != ok_cur[j]) {
                        fprintf(stderr, "MISMATCH topk_kv_f32_u64 payload\n"); return 3;
                    }
                    for (int jj = 0; jj < j; jj++)
                        if (ov_cur[jj] == ov_cur[j]) { fprintf(stderr, "DUP topk_kv_f32_u64\n"); return 3; }
                }
            }
            int iters = n <= 4096 ? 15 : 7, warm = n <= 4096 ? 20 : 5;
            memset(cnt, 0, sizeof(cnt));
            for (int r = 0; r < rounds; r++)
                for (int j = 0; j < nslots; j++) {
                    int k = (j + r) % nslots;
                    cool_down_isa(has_512);
                    for (int w = 0; w < warm; w++) {
                        if (k < nb) { bs[k].topk_kv_f32_u64_fn(sf32, sv64, n, 8, ok_cur, ov_cur, 1, NULL, 0); g_sink += ov_cur[0]; }
                        else { memcpy(bf32, sf32, kbytes); memcpy(bv64, sv64, vbytes); bs[0].kv_f32_u64_fn(bf32, bv64, n); g_sink += bv64[0]; }
                    }
                    for (int it = 0; it < iters; it++) {
                        uint64_t t0;
                        if (k < nb) {
                            t0 = now_start();
                            bs[k].topk_kv_f32_u64_fn(sf32, sv64, n, 8, ok_cur, ov_cur, 1, NULL, 0);
                            samples[k][cnt[k]++] = now_end() - t0;
                            g_sink += ov_cur[0];
                        } else {
                            memcpy(bf32, sf32, kbytes); memcpy(bv64, sv64, vbytes);
                            t0 = now_start();
                            bs[0].kv_f32_u64_fn(bf32, bv64, n);
                            samples[k][cnt[k]++] = now_end() - t0;
                            g_sink += bv64[0];
                        }
                    }
                }
            emit_row(jf, "topk_kv_f32_u64_k8", n, nslots, slots, samples, cnt);
        }
    }

    /* 10. argtopk_f32_k8 (+ full argsort_f32 baseline from bs[0]) */
    {
        const long long ns[] = {1024, 4096, 16384};
        const char *slots[MAX_SLOTS];
        for (int i = 0; i < nb; i++) slots[i] = bs[i].name;
        slots[nb] = "full_argsort";
        int nslots = nb + 1;
        print_hdr("argtopk_f32_k8", nslots, slots, "vs full");
        uint64_t oi_ref[8], oi_cur[8];
        void *scratch = alloc64(MAXN * sizeof(float) + 64);
        for (size_t si = 0; si < sizeof(ns)/sizeof(ns[0]); si++) {
            long long n = ns[si];
            size_t sc_sz = (size_t)n * sizeof(float) + 16;
            bs[0].argtopk_f32_fn(sf32, n, 8, oi_ref, 1, NULL, 0);
            for (int j = 0; j < 8; j++) {
                if (oi_ref[j] >= (uint64_t)n) { fprintf(stderr, "OOB argtopk_f32 ref\n"); return 3; }
                if (j > 0 && sf32[oi_ref[j - 1]] < sf32[oi_ref[j]]) { fprintf(stderr, "ORDER argtopk_f32 ref\n"); return 3; }
                for (int jj = 0; jj < j; jj++)
                    if (oi_ref[jj] == oi_ref[j]) { fprintf(stderr, "DUP argtopk_f32 ref\n"); return 3; }
            }
            for (int k = 1; k < nb; k++) {
                bs[k].argtopk_f32_fn(sf32, n, 8, oi_cur, 1, NULL, 0);
                for (int j = 0; j < 8; j++) {
                    if (oi_cur[j] >= (uint64_t)n || sf32[oi_cur[j]] != sf32[oi_ref[j]]) {
                        fprintf(stderr, "MISMATCH argtopk_f32\n"); return 3;
                    }
                    for (int jj = 0; jj < j; jj++)
                        if (oi_cur[jj] == oi_cur[j]) { fprintf(stderr, "DUP argtopk_f32\n"); return 3; }
                }
            }
            int iters = n <= 4096 ? 15 : 7, warm = n <= 4096 ? 20 : 5;
            memset(cnt, 0, sizeof(cnt));
            for (int r = 0; r < rounds; r++)
                for (int j = 0; j < nslots; j++) {
                    int k = (j + r) % nslots;
                    cool_down_isa(has_512);
                    for (int w = 0; w < warm; w++) {
                        if (k < nb) { bs[k].argtopk_f32_fn(sf32, n, 8, oi_cur, 1, NULL, 0); g_sink += oi_cur[0]; }
                        else { bs[0].argsort_f32_fn(sf32, n, bv64, 1, scratch, sc_sz); g_sink += bv64[0]; }
                    }
                    for (int it = 0; it < iters; it++) {
                        uint64_t t0;
                        if (k < nb) {
                            t0 = now_start();
                            bs[k].argtopk_f32_fn(sf32, n, 8, oi_cur, 1, NULL, 0);
                            samples[k][cnt[k]++] = now_end() - t0;
                            g_sink += oi_cur[0];
                        } else {
                            t0 = now_start();
                            bs[0].argsort_f32_fn(sf32, n, bv64, 1, scratch, sc_sz);
                            samples[k][cnt[k]++] = now_end() - t0;
                            g_sink += bv64[0];
                        }
                    }
                }
            emit_row(jf, "argtopk_f32_k8", n, nslots, slots, samples, cnt);
        }
        free(scratch);
    }

    /* 11. int32_select median (+ copy+sort baseline from bs[0]) */
    {
        const long long ns[] = {1024, 4096, 16384, 65536};
        const char *slots[MAX_SLOTS];
        for (int i = 0; i < nb; i++) slots[i] = bs[i].name;
        slots[nb] = "copy+sort";
        int nslots = nb + 1;
        print_hdr("int32_select", nslots, slots, "vs sort");
        for (size_t si = 0; si < sizeof(ns)/sizeof(ns[0]); si++) {
            long long n = ns[si], kmid = (n - 1) / 2;
            size_t bytes = (size_t)n * sizeof(int32_t);
            int32_t vref = bs[0].select_i32_fn(s32, n, kmid);
            for (int k = 1; k < nb; k++) {
                int32_t v = bs[k].select_i32_fn(s32, n, kmid);
                if (v != vref) { fprintf(stderr, "MISMATCH select_i32\n"); return 3; }
            }
            int iters = n <= 4096 ? 15 : 7, warm = n <= 4096 ? 20 : 4;
            memset(cnt, 0, sizeof(cnt));
            for (int r = 0; r < rounds; r++)
                for (int j = 0; j < nslots; j++) {
                    int k = (j + r) % nslots;
                    cool_down_isa(has_512);
                    for (int w = 0; w < warm; w++) {
                        if (k < nb) g_sink += (uint64_t)(uint32_t)bs[k].select_i32_fn(s32, n, kmid);
                        else { memcpy(b32, s32, bytes); bs[0].int32_fn(b32, n); g_sink += (uint64_t)(uint32_t)b32[kmid]; }
                    }
                    for (int it = 0; it < iters; it++) {
                        uint64_t t0;
                        if (k < nb) {
                            t0 = now_start();
                            int32_t v = bs[k].select_i32_fn(s32, n, kmid);
                            samples[k][cnt[k]++] = now_end() - t0;
                            g_sink += (uint64_t)(uint32_t)v;
                        } else {
                            t0 = now_start();
                            memcpy(b32, s32, bytes);
                            bs[0].int32_fn(b32, n);
                            int32_t v = b32[kmid];
                            samples[k][cnt[k]++] = now_end() - t0;
                            g_sink += (uint64_t)(uint32_t)v;
                        }
                    }
                }
            emit_row(jf, "int32_select", n, nslots, slots, samples, cnt);
        }
    }

    /* 12. 4-bit bit-sliced selection crossover (odd tails across 64K / 256K / 4M, SIMD backends) */
    {
        const long long BIG_N = 4194305LL;
        int simd_nb = 0;
        const char *simd_names[MAX_SLOTS];
        Backend simd_bs[MAX_BACKENDS];
        for (int i = 0; i < nb; i++) {
            if (strcmp(bs[i].name, "portable") != 0) {
                simd_bs[simd_nb] = bs[i];
                simd_names[simd_nb] = bs[i].name;
                simd_nb++;
            }
        }
        if (simd_nb > 0) {
            int32_t *big32 = alloc64((size_t)BIG_N * sizeof(int32_t));
            float   *bigf32 = alloc64((size_t)BIG_N * sizeof(float));
            int64_t *big64 = alloc64((size_t)BIG_N * sizeof(int64_t));
            double  *bigf64 = alloc64((size_t)BIG_N * sizeof(double));
            uint64_t brng = 0x517cc1b727220a95ULL;
            for (long long i = 0; i < BIG_N; i++) {
                uint64_t v = splitmix64(&brng);
                big32[i]  = (int32_t)v;
                bigf32[i] = (float)((int32_t)(v & 0x1fffffU) - 1048576) * 0.125f;
                big64[i]  = (int64_t)v;
                bigf64[i] = (double)((int64_t)(v & 0x3fffffffULL) - 536870912LL) * 0.125;
            }
            const long long sel_ns[] = { 65537LL, 262145LL, 4194305LL };
            const char *sel_ops[] = { "select_i32_4b", "select_f32_4b", "select_i64_4b", "select_f64_4b" };
            for (int oi = 0; oi < 4; oi++) {
                print_hdr(sel_ops[oi], simd_nb, simd_names, "vs last");
                for (size_t si = 0; si < sizeof(sel_ns) / sizeof(sel_ns[0]); si++) {
                    long long n = sel_ns[si], kmid = (n - 1) / 2;
                    /* Correctness agreement across SIMD backends */
                    if (oi == 0) {
                        int32_t r0 = simd_bs[0].select_i32_fn(big32, n, kmid);
                        for (int k = 1; k < simd_nb; k++)
                            if (simd_bs[k].select_i32_fn(big32, n, kmid) != r0) { fprintf(stderr, "MISMATCH select_i32_4b\n"); return 3; }
                    } else if (oi == 1) {
                        float r0 = simd_bs[0].select_f32_fn(bigf32, n, kmid);
                        for (int k = 1; k < simd_nb; k++) {
                            float rk = simd_bs[k].select_f32_fn(bigf32, n, kmid);
                            if (memcmp(&rk, &r0, sizeof r0) != 0) { fprintf(stderr, "MISMATCH select_f32_4b\n"); return 3; }
                        }
                    } else if (oi == 2) {
                        int64_t r0 = simd_bs[0].select_i64_fn(big64, n, kmid);
                        for (int k = 1; k < simd_nb; k++)
                            if (simd_bs[k].select_i64_fn(big64, n, kmid) != r0) { fprintf(stderr, "MISMATCH select_i64_4b\n"); return 3; }
                    } else {
                        double r0 = simd_bs[0].select_f64_fn(bigf64, n, kmid);
                        for (int k = 1; k < simd_nb; k++) {
                            double rk = simd_bs[k].select_f64_fn(bigf64, n, kmid);
                            if (memcmp(&rk, &r0, sizeof r0) != 0) { fprintf(stderr, "MISMATCH select_f64_4b\n"); return 3; }
                        }
                    }
                    int srounds = n >= 4194305LL ? 3 : 5;
                    int iters = n >= 262145LL ? 1 : 3;
                    int warm  = 1;
                    memset(cnt, 0, sizeof(cnt));
                    for (int r = 0; r < srounds; r++)
                        for (int j = 0; j < simd_nb; j++) {
                            int k = (j + r) % simd_nb;
                            cool_down_isa(has_512);
                            for (int w = 0; w < warm + iters; w++) {
                                uint64_t t0 = now_start();
                                if (oi == 0) g_sink += (uint64_t)(uint32_t)simd_bs[k].select_i32_fn(big32, n, kmid);
                                else if (oi == 1) { float v = simd_bs[k].select_f32_fn(bigf32, n, kmid); uint32_t u; memcpy(&u, &v, 4); g_sink += u; }
                                else if (oi == 2) g_sink += (uint64_t)simd_bs[k].select_i64_fn(big64, n, kmid);
                                else { double v = simd_bs[k].select_f64_fn(bigf64, n, kmid); uint64_t u; memcpy(&u, &v, 8); g_sink += u; }
                                uint64_t dt = now_end() - t0;
                                if (w >= warm) samples[k][cnt[k]++] = dt;
                            }
                        }
                    emit_row(jf, sel_ops[oi], n, simd_nb, simd_names, samples, cnt);
                }
            }
            free(big32); free(bigf32); free(big64); free(bigf64);
        }
    }

    if (jf) fclose(jf);
    free(s16); free(b16); free(r16);
    free(s32); free(b32); free(r32);
    free(su32); free(sv32); free(bu32); free(ru32);
    free(su64); free(bu64); free(ru64);
    free(sv64); free(bv64); free(rv64);
    free(sf32); free(bf32); free(rf32);
    free(s128); free(b128); free(r128);
    free(marks);
    return 0;
}
