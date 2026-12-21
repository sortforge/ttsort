/* Hardware guard-page (PROT_NONE) OOB verification for all ttsort entry points. */
#define _DEFAULT_SOURCE
#include "ttsort.h"
#ifndef TTSORT_SHARED
#include "ttsort_internal.h"
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static uint64_t rng_s = 0x9e3779b97f4a7c15ULL;
static uint64_t next_u64(void) {
    uint64_t x = rng_s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return rng_s = x;
}

typedef struct {
    unsigned char *base;
    size_t page;
    size_t rw_bytes;
    unsigned char *rw_start;
    unsigned char *rw_end;
} GuardArena;

static GuardArena arena_create(size_t max_bytes) {
    long ps = sysconf(_SC_PAGESIZE);
    size_t page = (ps > 0) ? (size_t)ps : 4096u;
    size_t rw_pages = (max_bytes + page - 1u) / page;
    size_t total = (rw_pages + 2u) * page;
    unsigned char *base = (unsigned char *)mmap(
        NULL, total, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (base == MAP_FAILED) {
        perror("mmap");
        exit(2);
    }
    if (mprotect(base + page, rw_pages * page, PROT_READ | PROT_WRITE) != 0) {
        perror("mprotect");
        exit(2);
    }
    GuardArena a;
    a.base = base;
    a.page = page;
    a.rw_bytes = rw_pages * page;
    a.rw_start = base + page;
    a.rw_end = a.rw_start + a.rw_bytes;
    return a;
}

static void arena_destroy(GuardArena *a) {
    munmap(a->base, a->rw_bytes + 2u * a->page);
}

static void check_size_i32(GuardArena *a, GuardArena *oa, long long n, int end_flush) {
    size_t bytes = (size_t)n * sizeof(int32_t);
    int32_t *buf = (int32_t *)(end_flush ? (a->rw_end - bytes) : a->rw_start);

    for (long long i = 0; i < n; i++) buf[i] = (int32_t)next_u64();
    ttsort_int32(buf, n);
    for (long long i = 1; i < n; i++) {
        if (buf[i - 1] > buf[i]) { fprintf(stderr, "FAIL oob i32 n=%lld\n", n); exit(1); }
    }

    for (long long i = 0; i < n; i++) buf[i] = (int32_t)next_u64();
    ttsort_int32_down(buf, n);
    for (long long i = 1; i < n; i++) {
        if (buf[i - 1] < buf[i]) { fprintf(stderr, "FAIL oob i32_down n=%lld\n", n); exit(1); }
    }

    uint32_t *ubuf = (uint32_t *)buf;
    for (long long i = 0; i < n; i++) ubuf[i] = (uint32_t)next_u64();
    ttsort_uint32(ubuf, n);
    for (long long i = 1; i < n; i++) {
        if (ubuf[i - 1] > ubuf[i]) { fprintf(stderr, "FAIL oob u32 n=%lld\n", n); exit(1); }
    }
    ttsort_uint32_down(ubuf, n);
    for (long long i = 1; i < n; i++) {
        if (ubuf[i - 1] < ubuf[i]) { fprintf(stderr, "FAIL oob u32_down n=%lld\n", n); exit(1); }
    }

    float *fbuf = (float *)buf;
    for (long long i = 0; i < n; i++) fbuf[i] = (float)((int32_t)next_u64() % 10000) * 0.25f;
    ttsort_float32(fbuf, n);
    for (long long i = 1; i < n; i++) {
        if (fbuf[i - 1] > fbuf[i]) { fprintf(stderr, "FAIL oob f32 n=%lld\n", n); exit(1); }
    }
    ttsort_float32_down(fbuf, n);
    for (long long i = 1; i < n; i++) {
        if (fbuf[i - 1] < fbuf[i]) { fprintf(stderr, "FAIL oob f32_down n=%lld\n", n); exit(1); }
    }

    if (n > 0) {
        long long ks[2] = { n < 16 ? n : 16, n < 65 ? n : 65 };
        for (int ki = 0; ki < 2; ki++) {
            long long k = ks[ki];
            size_t obytes = (size_t)k * sizeof(int32_t);
            int32_t *out = (int32_t *)(end_flush ? (oa->rw_end - obytes) : oa->rw_start);
            for (long long i = 0; i < n; i++) buf[i] = (int32_t)next_u64();
            ttsort_int32_topk(buf, n, k, out);
            ttsort_int32_topk_largest(buf, n, k, out);
        }
        (void)ttsort_int32_median(buf, n);
    }

#ifndef TTSORT_SHARED
    if (n <= 1024) {
        for (long long i = 0; i < n; i++) buf[i] = (int32_t)next_u64();
        ttsort_portable_int32(buf, n);
#if defined(TTSORT_ENABLE_AVX2) && defined(TTSORT_ENABLE_AVX512)
        if (strcmp(ttsort_backend_name(), "avx512") == 0) {
            for (long long i = 0; i < n; i++) buf[i] = (int32_t)next_u64();
            ttsort_avx2_int32(buf, n);
        }
#endif
    }
#endif
}

static void check_size_i64(GuardArena *a, GuardArena *oa, long long n, int end_flush) {
    size_t bytes = (size_t)n * sizeof(int64_t);
    int64_t *buf = (int64_t *)(end_flush ? (a->rw_end - bytes) : a->rw_start);

    for (long long i = 0; i < n; i++) buf[i] = (int64_t)next_u64();
    ttsort_int64(buf, n);
    for (long long i = 1; i < n; i++) {
        if (buf[i - 1] > buf[i]) { fprintf(stderr, "FAIL oob i64 n=%lld\n", n); exit(1); }
    }

    for (long long i = 0; i < n; i++) buf[i] = (int64_t)next_u64();
    ttsort_int64_down(buf, n);
    for (long long i = 1; i < n; i++) {
        if (buf[i - 1] < buf[i]) { fprintf(stderr, "FAIL oob i64_down n=%lld\n", n); exit(1); }
    }

    uint64_t *ubuf = (uint64_t *)buf;
    for (long long i = 0; i < n; i++) ubuf[i] = next_u64();
    ttsort_uint64(ubuf, n);
    for (long long i = 1; i < n; i++) {
        if (ubuf[i - 1] > ubuf[i]) { fprintf(stderr, "FAIL oob u64 n=%lld\n", n); exit(1); }
    }
    ttsort_uint64_down(ubuf, n);
    for (long long i = 1; i < n; i++) {
        if (ubuf[i - 1] < ubuf[i]) { fprintf(stderr, "FAIL oob u64_down n=%lld\n", n); exit(1); }
    }

    double *dbuf = (double *)buf;
    for (long long i = 0; i < n; i++) dbuf[i] = (double)((int32_t)next_u64() % 10000) * 0.25;
    ttsort_float64(dbuf, n);
    for (long long i = 1; i < n; i++) {
        if (dbuf[i - 1] > dbuf[i]) { fprintf(stderr, "FAIL oob f64 n=%lld\n", n); exit(1); }
    }
    ttsort_float64_down(dbuf, n);
    for (long long i = 1; i < n; i++) {
        if (dbuf[i - 1] < dbuf[i]) { fprintf(stderr, "FAIL oob f64_down n=%lld\n", n); exit(1); }
    }

    if (n > 0) {
        long long ks[2] = { n < 16 ? n : 16, n < 65 ? n : 65 };
        for (int ki = 0; ki < 2; ki++) {
            long long k = ks[ki];
            size_t obytes = (size_t)k * sizeof(int64_t);
            int64_t *out = (int64_t *)(end_flush ? (oa->rw_end - obytes) : oa->rw_start);
            for (long long i = 0; i < n; i++) buf[i] = (int64_t)next_u64();
            ttsort_int64_topk(buf, n, k, out);
            ttsort_int64_topk_largest(buf, n, k, out);
        }
        (void)ttsort_int64_median(buf, n);
    }

#ifndef TTSORT_SHARED
    if (n <= 1024) {
        for (long long i = 0; i < n; i++) buf[i] = (int64_t)next_u64();
        ttsort_portable_int64(buf, n);
#if defined(TTSORT_ENABLE_AVX2) && defined(TTSORT_ENABLE_AVX512)
        if (strcmp(ttsort_backend_name(), "avx512") == 0) {
            for (long long i = 0; i < n; i++) buf[i] = (int64_t)next_u64();
            ttsort_avx2_int64(buf, n);
        }
#endif
    }
#endif
}

static void check_kv(GuardArena *ka, GuardArena *va, GuardArena *sa, GuardArena *oa,
                     GuardArena *oa2, long long n, int end_flush) {
    size_t bytes = (size_t)n * sizeof(int32_t);
    int32_t *keys = (int32_t *)(end_flush ? (ka->rw_end - bytes) : ka->rw_start);
    uint32_t *vals = (uint32_t *)(end_flush ? (va->rw_end - bytes) : va->rw_start);
    for (long long i = 0; i < n; i++) {
        keys[i] = (int32_t)next_u64();
        vals[i] = (uint32_t)i;
    }
    ttsort_kv_i32_u32(keys, vals, n);
    for (long long i = 1; i < n; i++) {
        if (keys[i - 1] > keys[i]) { fprintf(stderr, "FAIL oob kv_i32_u32 n=%lld\n", n); exit(1); }
    }

    /* Compact, select, topk_kv, argtopk, argsort, 16-bit, and 128-bit guarded at both boundaries. */
    uint8_t *marks = (uint8_t *)(end_flush ? (va->rw_end - (size_t)n) : va->rw_start);
    uint32_t *u32 = (uint32_t *)(end_flush ? (ka->rw_end - bytes) : ka->rw_start);
    for (long long i = 0; i < n; i++) { u32[i] = (uint32_t)next_u64(); marks[i] = (uint8_t)(next_u64() & 1ULL); }
    (void)ttsort_compact_u32(u32, marks, n);

    size_t bytes64 = (size_t)n * sizeof(uint64_t);
    uint64_t *u64 = (uint64_t *)(end_flush ? (ka->rw_end - bytes64) : ka->rw_start);
    for (long long i = 0; i < n; i++) u64[i] = next_u64();
    (void)ttsort_compact_u64(u64, marks, n);

    if (n == 0) {
        /* Verify n <= 0 never dereferences any input/output/scratch pointer. */
        const long long nonpos[3] = { 0, -1, -100 };
        for (int zi = 0; zi < 3; zi++) {
            long long z = nonpos[zi];
            ttsort_int16(NULL, z); ttsort_int16_down(NULL, z);
            ttsort_uint16(NULL, z); ttsort_uint16_down(NULL, z);
            ttsort_int32(NULL, z); ttsort_int32_down(NULL, z);
            ttsort_uint32(NULL, z); ttsort_uint32_down(NULL, z);
            ttsort_float32(NULL, z); ttsort_float32_down(NULL, z);
            ttsort_int64(NULL, z); ttsort_int64_down(NULL, z);
            ttsort_uint64(NULL, z); ttsort_uint64_down(NULL, z);
            ttsort_float64(NULL, z); ttsort_float64_down(NULL, z);
            ttsort_uint128(NULL, z); ttsort_uint128_down(NULL, z);
            ttsort_int128(NULL, z); ttsort_int128_down(NULL, z);
            ttsort_uint32_topk(NULL, z, 8, NULL); ttsort_float32_topk(NULL, z, 8, NULL);
            ttsort_uint64_topk(NULL, z, 8, NULL); ttsort_float64_topk(NULL, z, 8, NULL);
            ttsort_topk_kv_f64_u64(NULL, NULL, z, 8, NULL, NULL, 0, NULL, 0u);
            ttsort_argtopk_i32(NULL, z, 8, NULL, 0, NULL, 0u);
            ttsort_argtopk_f64(NULL, z, 8, NULL, 1, NULL, 0u);
            ttsort_argsort_i32(NULL, z, NULL, 0, NULL, 0u);
            ttsort_argsort_f64(NULL, z, NULL, 1, NULL, 0u);
            (void)ttsort_int16_select(NULL, z, 0); (void)ttsort_uint16_median(NULL, z);
            (void)ttsort_compact_u32(NULL, NULL, z); (void)ttsort_compact_u64(NULL, NULL, z);
        }
        return;
    }

    (void)ttsort_int32_select((const int32_t *)u32, n, n / 2);
    (void)ttsort_uint32_select(u32, n, n / 2);
    (void)ttsort_float32_select((const float *)u32, n, n / 2);
    (void)ttsort_int64_select((const int64_t *)u64, n, n / 2);
    (void)ttsort_uint64_select(u64, n, n / 2);
    (void)ttsort_float64_select((const double *)u64, n, n / 2);

    uint64_t *v64 = (uint64_t *)(end_flush ? (va->rw_end - bytes64) : va->rw_start);
    for (long long i = 0; i < n; i++) { u64[i] = next_u64(); v64[i] = (uint64_t)i; }
    float *fk = (float *)(end_flush ? (ka->rw_end - bytes) : ka->rw_start);
    double *dk = (double *)(end_flush ? (ka->rw_end - bytes64) : ka->rw_start);

    /* Guarded streaming top-k, topk_kv, and argtopk across fast paths (k=1,4,8,16) and general (k=65). */
    const long long ks[5] = { 1, 4, 8, 16, 65 };
    for (int ki = 0; ki < 5; ki++) {
        if (ki > 0 && ks[ki - 1] >= n) break;
        long long k = ks[ki] < n ? ks[ki] : n;
        size_t ob32 = (size_t)k * sizeof(uint32_t);
        size_t ob64 = (size_t)k * sizeof(uint64_t);
        uint32_t *ou32 = (uint32_t *)(end_flush ? (oa->rw_end - ob32) : oa->rw_start);
        int32_t  *oki32 = (int32_t *)ou32;
        float    *okf   = (float *)ou32;
        uint64_t *oku64 = (uint64_t *)(end_flush ? (oa->rw_end - ob64) : oa->rw_start);
        double   *okd   = (double *)oku64;
        uint32_t *ov32  = (uint32_t *)(end_flush ? (oa2->rw_end - ob32) : oa2->rw_start);
        uint64_t *ov64  = (uint64_t *)(end_flush ? (oa2->rw_end - ob64) : oa2->rw_start);

        size_t sb32 = ttsort_topk_scratch_bytes(k, TTSORT_TOPK_KV_32_32_ELEM_BYTES);
        void *sc32 = (sb32 > 0 && sb32 <= sa->rw_bytes)
            ? (void *)(end_flush ? (sa->rw_end - sb32) : sa->rw_start) : NULL;
        size_t scb32 = sc32 ? sb32 : 0u;

        size_t sb64 = ttsort_topk_scratch_bytes(k, TTSORT_TOPK_KV_64_ELEM_BYTES);
        void *sc64 = (sb64 > 0 && sb64 <= sa->rw_bytes)
            ? (void *)(end_flush ? (sa->rw_end - sb64) : sa->rw_start) : NULL;
        size_t scb64 = sc64 ? sb64 : 0u;

        for (long long i = 0; i < n; i++) { u64[i] = next_u64(); v64[i] = (uint64_t)i; }
        ttsort_topk_kv_u64_u64(u64, v64, n, k, oku64, ov64, 1, sc64, scb64);
        ttsort_uint64_topk(u64, n, k, oku64);
        ttsort_uint64_topk_largest(u64, n, k, oku64);
        ttsort_argtopk_i64((const int64_t *)u64, n, k, ov64, 0, sc64, scb64);
        ttsort_argtopk_u64(u64, n, k, ov64, 1, sc64, scb64);

        for (long long i = 0; i < n; i++) dk[i] = (double)((int64_t)next_u64() % 1000) * 0.5;
        ttsort_float64_topk(dk, n, k, okd);
        ttsort_float64_topk_largest(dk, n, k, okd);
        ttsort_topk_kv_f64_u64(dk, v64, n, k, okd, ov64, 1, sc64, scb64);
        ttsort_argtopk_f64(dk, n, k, ov64, 1, sc64, scb64);

        for (long long i = 0; i < n; i++) { fk[i] = (float)((int32_t)next_u64() % 1000) * 0.5f; vals[i] = (uint32_t)i; }
        ttsort_uint32_topk(u32, n, k, ou32);
        ttsort_uint32_topk_largest(u32, n, k, ou32);
        ttsort_float32_topk(fk, n, k, okf);
        ttsort_float32_topk_largest(fk, n, k, okf);
        ttsort_topk_kv_f32_u64(fk, v64, n, k, okf, ov64, 1, sc64, scb64);
        ttsort_topk_kv_f32_u32(fk, vals, n, k, okf, ov32, 0, sc32, scb32);
        ttsort_topk_kv_i32_u32((const int32_t *)u32, vals, n, k, oki32, ov32, 0, sc32, scb32);
        ttsort_argtopk_i32((const int32_t *)u32, n, k, ov64, 0, sc64, scb64);
        ttsort_argtopk_u32(u32, n, k, ov64, 1, sc64, scb64);
        ttsort_argtopk_f32(fk, n, k, ov64, 1, sc64, scb64);
    }

    (void)ttsort_uint32_median(u32, n);
    (void)ttsort_float32_median(fk, n);
    (void)ttsort_uint64_median(u64, n);
    (void)ttsort_float64_median(dk, n);

    if (n <= 512) {
        size_t asb4 = ttsort_argsort_scratch_bytes(n, sizeof(int32_t));
        void *asc4 = (asb4 > 0 && asb4 <= sa->rw_bytes)
            ? (void *)(end_flush ? (sa->rw_end - asb4) : sa->rw_start) : NULL;
        size_t ascb4 = asc4 ? asb4 : 0u;
        ttsort_argsort_i32((const int32_t *)u32, n, v64, 0, asc4, ascb4);
        ttsort_argsort_u32(u32, n, v64, 1, asc4, ascb4);
        ttsort_argsort_f32(fk, n, v64, 1, asc4, ascb4);

        size_t asb8 = ttsort_argsort_scratch_bytes(n, sizeof(double));
        void *asc8 = (asb8 > 0 && asb8 <= sa->rw_bytes)
            ? (void *)(end_flush ? (sa->rw_end - asb8) : sa->rw_start) : NULL;
        size_t ascb8 = asc8 ? asb8 : 0u;
        ttsort_argsort_i64((const int64_t *)u64, n, v64, 0, asc8, ascb8);
        ttsort_argsort_u64(u64, n, v64, 1, asc8, ascb8);
        ttsort_argsort_f64(dk, n, v64, 1, asc8, ascb8);
        if (n <= 260) {
            ttsort_argsort_i32((const int32_t *)u32, n, v64, 1, NULL, 0u);
            ttsort_argsort_f64(dk, n, v64, 0, NULL, 0u);
        }
    }

    ttsort_kv_u64_u64(u64, v64, n);
    ttsort_kv_f32_u64(fk, v64, n);
    ttsort_kv_f64_u64(dk, v64, n);
    ttsort_kv_f64_u64_down(dk, v64, n);
    ttsort_kv_u64_u64_down(u64, v64, n);
    ttsort_kv_i64_u64_down((int64_t *)u64, v64, n);
    ttsort_kv_f32_u64_down(fk, v64, n);
    ttsort_kv_f32_u32_down(fk, vals, n);
    ttsort_kv_u32_u32_down(u32, vals, n);
    ttsort_kv_i32_u32_down((int32_t *)u32, vals, n);

    /* 16-bit and 128-bit guarded against PROT_NONE at both boundaries. */
    size_t bytes16 = (size_t)n * sizeof(int16_t);
    int16_t *p16 = (int16_t *)(end_flush ? (ka->rw_end - bytes16) : ka->rw_start);
    for (long long i = 0; i < n; i++) p16[i] = (int16_t)next_u64();
    (void)ttsort_int16_select(p16, n, n / 2);
    (void)ttsort_uint16_select((const uint16_t *)p16, n, n / 2);
    (void)ttsort_int16_median(p16, n);
    (void)ttsort_uint16_median((const uint16_t *)p16, n);
    ttsort_int16(p16, n);
    ttsort_int16_down(p16, n);
    ttsort_uint16((uint16_t *)p16, n);
    ttsort_uint16_down((uint16_t *)p16, n);

    size_t bytes128 = (size_t)n * sizeof(ttsort_u128_t);
    ttsort_u128_t *p128 = (ttsort_u128_t *)(end_flush ? (ka->rw_end - bytes128) : ka->rw_start);
    for (long long i = 0; i < n; i++) { p128[i].lo = next_u64(); p128[i].hi = next_u64(); }
    ttsort_uint128(p128, n);
    ttsort_uint128_down(p128, n);
    ttsort_int128((ttsort_i128_t *)p128, n);
    ttsort_int128_down((ttsort_i128_t *)p128, n);

    if (n <= 128) {
        size_t b24 = (size_t)n * 24u;
        uint8_t *r24 = (uint8_t *)(end_flush ? (ka->rw_end - b24) : ka->rw_start);
        (void)ttsort_compact_bytes(r24, marks, n, 24u);
    }
}

int main(void) {
    GuardArena a1 = arena_create(8192u * sizeof(ttsort_u128_t));
    GuardArena a2 = arena_create(8192u * sizeof(ttsort_u128_t));
    GuardArena a3 = arena_create(8192u * sizeof(ttsort_u128_t));
    GuardArena a4 = arena_create(4096u);
    GuardArena a5 = arena_create(4096u);
    size_t checked = 0;

    for (long long n = 0; n <= 256; n++) {
        for (int end_flush = 0; end_flush <= 1; end_flush++) {
            check_size_i32(&a1, &a3, n, end_flush);
            check_size_i64(&a1, &a3, n, end_flush);
            check_kv(&a1, &a2, &a3, &a4, &a5, n, end_flush);
            checked++;
        }
    }

    const long long bases[] = {512, 761, 768, 1024, 1536, 2048, 3072, 4096, 6144};
    const long long deltas[] = {-15, -7, -3, -2, -1, 0, 1, 2, 3, 7, 15};
    for (size_t bi = 0; bi < sizeof(bases) / sizeof(bases[0]); bi++) {
        for (size_t di = 0; di < sizeof(deltas) / sizeof(deltas[0]); di++) {
            long long n = bases[bi] + deltas[di];
            for (int end_flush = 0; end_flush <= 1; end_flush++) {
                check_size_i32(&a1, &a3, n, end_flush);
                check_size_i64(&a1, &a3, n, end_flush);
                check_kv(&a1, &a2, &a3, &a4, &a5, n, end_flush);
                checked++;
            }
        }
    }

    arena_destroy(&a1);
    arena_destroy(&a2);
    arena_destroy(&a3);
    arena_destroy(&a4);
    arena_destroy(&a5);
    printf("PASS PROT_NONE OOB [%s]: %zu guarded configurations verified\n",
           ttsort_backend_name(), checked);
    return 0;
}
