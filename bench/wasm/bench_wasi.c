/* Single-process interleaved WASI benchmark for Wasmtime (Cranelift): WASM128 vs portable. */
#define _POSIX_C_SOURCE 200809L
#include "ttsort.h"
#include "ttsort_internal.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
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

static volatile uint64_t g_sink = 0;

static void emit(FILE *jf, const char *op, long long n,
                 uint64_t *s_simd, uint64_t *s_port, int cnt) {
    qsort(s_simd, (size_t)cnt, sizeof(uint64_t), cmp_u64);
    qsort(s_port, (size_t)cnt, sizeof(uint64_t), cmp_u64);
    double ms = (double)s_simd[cnt / 2] / (double)n;
    double mp = (double)s_port[cnt / 2] / (double)n;
    double ps25 = (double)s_simd[cnt / 4] / (double)n;
    double ps75 = (double)s_simd[(3 * cnt) / 4] / (double)n;
    double pp25 = (double)s_port[cnt / 4] / (double)n;
    double pp75 = (double)s_port[(3 * cnt) / 4] / (double)n;
    printf("%-7lld | %14.2f | %14.2f | %7.2fx\n", n, ms, mp, ms > 0 ? mp / ms : 0.0);
    if (jf) {
        fprintf(jf,
                "{\"suite\":\"wasm\",\"runtime\":\"wasmtime\",\"op\":\"%s\",\"unit\":\"ns/el\",\"n\":%lld,"
                "\"impls\":{\"ttsort_wasm128\":{\"median\":%.4f,\"p25\":%.4f,\"p75\":%.4f,\"iqr\":%.4f},"
                "\"ttsort_scalar\":{\"median\":%.4f,\"p25\":%.4f,\"p75\":%.4f,\"iqr\":%.4f}}}\n",
                op, n, ms, ps25, ps75, ps75 - ps25, mp, pp25, pp75, pp75 - pp25);
    }
}

int main(void) {
    const char *json_path = getenv("TTSORT_JSON_OUT");
    FILE *jf = (json_path && json_path[0]) ? fopen(json_path, "w") : NULL;

    const long long MAXN = 65536;
    int32_t *s32 = malloc((size_t)MAXN * sizeof(int32_t));
    int32_t *b32 = malloc((size_t)MAXN * sizeof(int32_t));
    int32_t *r32 = malloc((size_t)MAXN * sizeof(int32_t));
    int64_t *s64 = malloc((size_t)MAXN * sizeof(int64_t));
    int64_t *b64 = malloc((size_t)MAXN * sizeof(int64_t));
    int64_t *r64 = malloc((size_t)MAXN * sizeof(int64_t));
    float   *sf32 = malloc((size_t)MAXN * sizeof(float));
    float   *bf32 = malloc((size_t)MAXN * sizeof(float));
    float   *rf32 = malloc((size_t)MAXN * sizeof(float));
    uint32_t *su32 = malloc((size_t)MAXN * sizeof(uint32_t));
    uint32_t *bu32 = malloc((size_t)MAXN * sizeof(uint32_t));
    uint8_t  *marks = malloc((size_t)MAXN);

    uint64_t rng = 0x243f6a8885a308d3ULL;
    for (long long i = 0; i < MAXN; i++) {
        uint64_t v = splitmix64(&rng);
        s32[i] = (int32_t)v;
        s64[i] = (int64_t)v;
        su32[i] = (uint32_t)v;
        sf32[i] = (float)((int32_t)(v & 0x1fffffU) - 1048576) * 0.125f;
        marks[i] = (uint8_t)((v >> 63) & 1u);
    }

    const long long sizes[] = {16, 64, 256, 761, 1024, 4096, 16384, 65536};
    const int ns = (int)(sizeof(sizes) / sizeof(sizes[0]));
    const int rounds = 5;
    uint64_t ss[128], sp[128];

    printf("\n=== WASMTIME i32 (ns/el) ===\n%-7s | %14s | %14s | %8s\n",
           "N", "ttsort_wasm128", "ttsort_scalar", "speedup");
    for (int si = 0; si < ns; si++) {
        long long n = sizes[si];
        size_t bytes = (size_t)n * 4;
        memcpy(r32, s32, bytes); ttsort_wasm128_int32(r32, n);
        memcpy(b32, s32, bytes); ttsort_portable_int32(b32, n);
        if (memcmp(b32, r32, bytes) != 0) { fprintf(stderr, "MISMATCH i32\n"); return 3; }
        int iters = n <= 1024 ? 15 : (n <= 16384 ? 7 : 5);
        int warm = n <= 1024 ? 24 : 4;
        int cs = 0, cp = 0;
        for (int r = 0; r < rounds; r++) {
            for (int j = 0; j < 2; j++) {
                int k = (j + r) & 1;
                for (int w = 0; w < warm; w++) {
                    memcpy(b32, s32, bytes);
                    if (k == 0) ttsort_wasm128_int32(b32, n); else ttsort_portable_int32(b32, n);
                }
                for (int it = 0; it < iters; it++) {
                    memcpy(b32, s32, bytes);
                    uint64_t t0 = now_ns();
                    if (k == 0) { ttsort_wasm128_int32(b32, n); ss[cs++] = now_ns() - t0; }
                    else        { ttsort_portable_int32(b32, n); sp[cp++] = now_ns() - t0; }
                }
            }
        }
        emit(jf, "i32", n, ss, sp, cs);
    }

    printf("\n=== WASMTIME i64 (ns/el) ===\n%-7s | %14s | %14s | %8s\n",
           "N", "ttsort_wasm128", "ttsort_scalar", "speedup");
    for (int si = 0; si < ns; si++) {
        long long n = sizes[si];
        size_t bytes = (size_t)n * 8;
        memcpy(r64, s64, bytes); ttsort_wasm128_int64(r64, n);
        memcpy(b64, s64, bytes); ttsort_portable_int64(b64, n);
        if (memcmp(b64, r64, bytes) != 0) { fprintf(stderr, "MISMATCH i64\n"); return 3; }
        int iters = n <= 1024 ? 15 : (n <= 16384 ? 7 : 5);
        int warm = n <= 1024 ? 24 : 4;
        int cs = 0, cp = 0;
        for (int r = 0; r < rounds; r++) {
            for (int j = 0; j < 2; j++) {
                int k = (j + r) & 1;
                for (int w = 0; w < warm; w++) {
                    memcpy(b64, s64, bytes);
                    if (k == 0) ttsort_wasm128_int64(b64, n); else ttsort_portable_int64(b64, n);
                }
                for (int it = 0; it < iters; it++) {
                    memcpy(b64, s64, bytes);
                    uint64_t t0 = now_ns();
                    if (k == 0) { ttsort_wasm128_int64(b64, n); ss[cs++] = now_ns() - t0; }
                    else        { ttsort_portable_int64(b64, n); sp[cp++] = now_ns() - t0; }
                }
            }
        }
        emit(jf, "i64", n, ss, sp, cs);
    }

    printf("\n=== WASMTIME f32 (ns/el) ===\n%-7s | %14s | %14s | %8s\n",
           "N", "ttsort_wasm128", "ttsort_scalar", "speedup");
    for (int si = 0; si < ns; si++) {
        long long n = sizes[si];
        size_t bytes = (size_t)n * 4;
        memcpy(rf32, sf32, bytes); ttsort_wasm128_float32(rf32, n);
        memcpy(bf32, sf32, bytes); ttsort_portable_float32(bf32, n);
        if (memcmp(bf32, rf32, bytes) != 0) { fprintf(stderr, "MISMATCH f32\n"); return 3; }
        int iters = n <= 1024 ? 15 : (n <= 16384 ? 7 : 5);
        int warm = n <= 1024 ? 24 : 4;
        int cs = 0, cp = 0;
        for (int r = 0; r < rounds; r++) {
            for (int j = 0; j < 2; j++) {
                int k = (j + r) & 1;
                for (int w = 0; w < warm; w++) {
                    memcpy(bf32, sf32, bytes);
                    if (k == 0) ttsort_wasm128_float32(bf32, n); else ttsort_portable_float32(bf32, n);
                }
                for (int it = 0; it < iters; it++) {
                    memcpy(bf32, sf32, bytes);
                    uint64_t t0 = now_ns();
                    if (k == 0) { ttsort_wasm128_float32(bf32, n); ss[cs++] = now_ns() - t0; }
                    else        { ttsort_portable_float32(bf32, n); sp[cp++] = now_ns() - t0; }
                }
            }
        }
        emit(jf, "f32", n, ss, sp, cs);
    }

    printf("\n=== WASMTIME topk_i32_k8 (ns/el) ===\n%-7s | %14s | %14s | %8s\n",
           "N", "ttsort_wasm128", "ttsort_scalar", "speedup");
    const long long tns[] = {1024, 4096, 16384, 65536};
    int32_t o1[8], o2[8];
    for (int si = 0; si < 4; si++) {
        long long n = tns[si];
        ttsort_wasm128_int32_topk(s32, n, 8, o1);
        ttsort_portable_int32_topk(s32, n, 8, o2);
        if (memcmp(o1, o2, sizeof(o1)) != 0) { fprintf(stderr, "MISMATCH topk\n"); return 3; }
        int iters = n <= 4096 ? 15 : 7, warm = n <= 4096 ? 20 : 4;
        int cs = 0, cp = 0;
        for (int r = 0; r < rounds; r++) {
            for (int j = 0; j < 2; j++) {
                int k = (j + r) & 1;
                for (int w = 0; w < warm; w++) {
                    if (k == 0) { ttsort_wasm128_int32_topk(s32, n, 8, o1); g_sink += (uint32_t)o1[0]; }
                    else        { ttsort_portable_int32_topk(s32, n, 8, o2); g_sink += (uint32_t)o2[0]; }
                }
                for (int it = 0; it < iters; it++) {
                    uint64_t t0 = now_ns();
                    if (k == 0) { ttsort_wasm128_int32_topk(s32, n, 8, o1); ss[cs++] = now_ns() - t0; g_sink += (uint32_t)o1[0]; }
                    else        { ttsort_portable_int32_topk(s32, n, 8, o2); sp[cp++] = now_ns() - t0; g_sink += (uint32_t)o2[0]; }
                }
            }
        }
        emit(jf, "topk_i32_k8", n, ss, sp, cs);
    }

    printf("\n=== WASMTIME compact_u32 (ns/el) ===\n%-7s | %14s | %14s | %8s\n",
           "N", "ttsort_wasm128", "ttsort_scalar", "speedup");
    const long long cns[] = {256, 1024, 4096, 16384};
    for (int si = 0; si < 4; si++) {
        long long n = cns[si];
        size_t bytes = (size_t)n * 4;
        int iters = n <= 4096 ? 15 : 7, warm = n <= 4096 ? 20 : 4;
        int cs = 0, cp = 0;
        for (int r = 0; r < rounds; r++) {
            for (int j = 0; j < 2; j++) {
                int k = (j + r) & 1;
                for (int w = 0; w < warm; w++) {
                    memcpy(bu32, su32, bytes);
                    if (k == 0) g_sink += (uint64_t)ttsort_wasm128_compact_u32(bu32, marks, n);
                    else        g_sink += (uint64_t)ttsort_portable_compact_u32(bu32, marks, n);
                }
                for (int it = 0; it < iters; it++) {
                    memcpy(bu32, su32, bytes);
                    uint64_t t0 = now_ns();
                    if (k == 0) { long long m = ttsort_wasm128_compact_u32(bu32, marks, n); ss[cs++] = now_ns() - t0; g_sink += (uint64_t)m; }
                    else        { long long m = ttsort_portable_compact_u32(bu32, marks, n); sp[cp++] = now_ns() - t0; g_sink += (uint64_t)m; }
                }
            }
        }
        emit(jf, "compact_u32", n, ss, sp, cs);
    }

    if (jf) fclose(jf);
    return 0;
}
