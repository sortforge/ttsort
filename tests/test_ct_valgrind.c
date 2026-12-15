/*
 * Valgrind dynamic constant-time taint verification for ttsort.
 *
 * Marks all input keys/values as undefined via VALGRIND_MAKE_MEM_UNDEFINED and
 * runs every public API across edge and large sizes. Under Valgrind memcheck,
 * any secret-dependent conditional branch or memory index triggers an error.
 */
#include "ttsort.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <valgrind/memcheck.h>

static uint64_t rng_s = 0x9e3779b97f4a7c15ULL;
static uint64_t next_u64(void) {
    uint64_t x = rng_s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return rng_s = x;
}

static volatile int64_t sink;

static void taint_and_run_sorts(long long n) {
    int32_t *a32 = (int32_t *)malloc((size_t)n * sizeof *a32);
    uint32_t *u32 = (uint32_t *)malloc((size_t)n * sizeof *u32);
    float *f32 = (float *)malloc((size_t)n * sizeof *f32);
    int64_t *a64 = (int64_t *)malloc((size_t)n * sizeof *a64);
    uint64_t *u64 = (uint64_t *)malloc((size_t)n * sizeof *u64);
    double *f64 = (double *)malloc((size_t)n * sizeof *f64);
    if (!a32 || !u32 || !f32 || !a64 || !u64 || !f64) exit(2);

    for (long long i = 0; i < n; i++) {
        uint64_t r = next_u64();
        a32[i] = (int32_t)r;
        u32[i] = (uint32_t)r;
        f32[i] = (float)((int32_t)r) * 0.001f;
        a64[i] = (int64_t)r;
        u64[i] = r;
        f64[i] = (double)((int64_t)r) * 1e-6;
    }

    VALGRIND_MAKE_MEM_UNDEFINED(a32, (size_t)n * sizeof *a32);
    ttsort_int32(a32, n);
    ttsort_int32_down(a32, n);
    VALGRIND_MAKE_MEM_DEFINED(a32, (size_t)n * sizeof *a32);
    sink ^= a32[0];

    VALGRIND_MAKE_MEM_UNDEFINED(u32, (size_t)n * sizeof *u32);
    ttsort_uint32(u32, n);
    ttsort_uint32_down(u32, n);
    VALGRIND_MAKE_MEM_DEFINED(u32, (size_t)n * sizeof *u32);
    sink ^= (int64_t)u32[0];

    VALGRIND_MAKE_MEM_UNDEFINED(f32, (size_t)n * sizeof *f32);
    ttsort_float32(f32, n);
    ttsort_float32_down(f32, n);
    VALGRIND_MAKE_MEM_DEFINED(f32, (size_t)n * sizeof *f32);
    sink ^= (int64_t)f32[0];

    VALGRIND_MAKE_MEM_UNDEFINED(a64, (size_t)n * sizeof *a64);
    ttsort_int64(a64, n);
    ttsort_int64_down(a64, n);
    VALGRIND_MAKE_MEM_DEFINED(a64, (size_t)n * sizeof *a64);
    sink ^= a64[0];

    VALGRIND_MAKE_MEM_UNDEFINED(u64, (size_t)n * sizeof *u64);
    ttsort_uint64(u64, n);
    ttsort_uint64_down(u64, n);
    VALGRIND_MAKE_MEM_DEFINED(u64, (size_t)n * sizeof *u64);
    sink ^= (int64_t)u64[0];

    VALGRIND_MAKE_MEM_UNDEFINED(f64, (size_t)n * sizeof *f64);
    ttsort_float64(f64, n);
    ttsort_float64_down(f64, n);
    VALGRIND_MAKE_MEM_DEFINED(f64, (size_t)n * sizeof *f64);
    sink ^= (int64_t)f64[0];

    /* 16-bit and 128-bit sorts. */
    int16_t *a16 = (int16_t *)malloc((size_t)n * sizeof *a16);
    uint16_t *u16 = (uint16_t *)malloc((size_t)n * sizeof *u16);
    ttsort_u128_t *u128 = (ttsort_u128_t *)malloc((size_t)n * sizeof *u128);
    ttsort_i128_t *i128 = (ttsort_i128_t *)malloc((size_t)n * sizeof *i128);
    if (!a16 || !u16 || !u128 || !i128) exit(2);
    for (long long i = 0; i < n; i++) {
        uint64_t r0 = next_u64(), r1 = next_u64();
        a16[i] = (int16_t)r0;
        u16[i] = (uint16_t)r1;
        u128[i].lo = r0; u128[i].hi = r1;
        i128[i].lo = r0; i128[i].hi = (int64_t)r1;
    }
    VALGRIND_MAKE_MEM_UNDEFINED(a16, (size_t)n * sizeof *a16);
    ttsort_int16(a16, n);
    ttsort_int16_down(a16, n);
    VALGRIND_MAKE_MEM_DEFINED(a16, (size_t)n * sizeof *a16);
    sink ^= (int64_t)a16[0];

    VALGRIND_MAKE_MEM_UNDEFINED(u16, (size_t)n * sizeof *u16);
    ttsort_uint16(u16, n);
    ttsort_uint16_down(u16, n);
    VALGRIND_MAKE_MEM_DEFINED(u16, (size_t)n * sizeof *u16);
    sink ^= (int64_t)u16[0];

    VALGRIND_MAKE_MEM_UNDEFINED(u128, (size_t)n * sizeof *u128);
    ttsort_uint128(u128, n);
    ttsort_uint128_down(u128, n);
    VALGRIND_MAKE_MEM_DEFINED(u128, (size_t)n * sizeof *u128);
    sink ^= (int64_t)u128[0].lo ^ (int64_t)u128[0].hi;

    VALGRIND_MAKE_MEM_UNDEFINED(i128, (size_t)n * sizeof *i128);
    ttsort_int128(i128, n);
    ttsort_int128_down(i128, n);
    VALGRIND_MAKE_MEM_DEFINED(i128, (size_t)n * sizeof *i128);
    sink ^= (int64_t)i128[0].lo ^ i128[0].hi;

    free(a16);
    free(u16);
    free(u128);
    free(i128);
    free(a32);
    free(u32);
    free(f32);
    free(a64);
    free(u64);
    free(f64);
}

static void taint_and_run_selection(long long n) {
    int32_t *x32 = (int32_t *)malloc((size_t)n * sizeof *x32);
    int64_t *x64 = (int64_t *)malloc((size_t)n * sizeof *x64);
    int32_t *keys = (int32_t *)malloc((size_t)n * sizeof *keys);
    uint32_t *vals = (uint32_t *)malloc((size_t)n * sizeof *vals);
    int32_t out32[64];
    int64_t out64[64];
    if (!x32 || !x64 || !keys || !vals) exit(2);

    for (long long i = 0; i < n; i++) {
        uint64_t r = next_u64();
        x32[i] = (int32_t)r;
        x64[i] = (int64_t)r;
        keys[i] = (int32_t)r;
        vals[i] = (uint32_t)i;
    }

    VALGRIND_MAKE_MEM_UNDEFINED(x32, (size_t)n * sizeof *x32);
    VALGRIND_MAKE_MEM_UNDEFINED(x64, (size_t)n * sizeof *x64);
    VALGRIND_MAKE_MEM_UNDEFINED(keys, (size_t)n * sizeof *keys);
    VALGRIND_MAKE_MEM_UNDEFINED(vals, (size_t)n * sizeof *vals);

    long long ks[] = { 1, 2, 3, 4, 8, 16, 32, 64 };
    for (size_t i = 0; i < sizeof(ks) / sizeof(ks[0]); i++) {
        long long k = ks[i] < n ? ks[i] : n;
        ttsort_int32_topk(x32, n, k, out32);
        ttsort_int32_topk_largest(x32, n, k, out32);
        ttsort_int64_topk(x64, n, k, out64);
        ttsort_int64_topk_largest(x64, n, k, out64);
    }

    int32_t m32 = ttsort_int32_median(x32, n);
    int64_t m64 = ttsort_int64_median(x64, n);
    ttsort_kv_i32_u32(keys, vals, n);

    VALGRIND_MAKE_MEM_DEFINED(&m32, sizeof m32);
    VALGRIND_MAKE_MEM_DEFINED(&m64, sizeof m64);
    VALGRIND_MAKE_MEM_DEFINED(out32, sizeof out32);
    VALGRIND_MAKE_MEM_DEFINED(out64, sizeof out64);
    VALGRIND_MAKE_MEM_DEFINED(keys, (size_t)n * sizeof *keys);
    VALGRIND_MAKE_MEM_DEFINED(vals, (size_t)n * sizeof *vals);
    sink ^= (int64_t)m32 ^ m64 ^ (int64_t)out32[0] ^ out64[0] ^ (int64_t)keys[0] ^ (int64_t)vals[0];

    free(x32);
    free(x64);
    free(keys);
    free(vals);
}

static void taint_and_run_oblivious(long long n) {
    uint32_t *u32 = (uint32_t *)malloc((size_t)n * sizeof *u32);
    uint64_t *u64 = (uint64_t *)malloc((size_t)n * sizeof *u64);
    float    *f32 = (float *)malloc((size_t)n * sizeof *f32);
    double   *f64 = (double *)malloc((size_t)n * sizeof *f64);
    uint8_t  *marks = (uint8_t *)malloc((size_t)n);
    uint8_t  *recs = (uint8_t *)malloc((size_t)n * 64u);
    uint64_t *v64 = (uint64_t *)malloc((size_t)n * sizeof *v64);
    uint32_t *v32 = (uint32_t *)malloc((size_t)n * sizeof *v32);
    if (!u32 || !u64 || !f32 || !f64 || !marks || !recs || !v64 || !v32) exit(2);

    static const uint8_t mark_vals[5] = { 0u, 1u, 2u, 0x80u, 0xFFu };
    for (long long i = 0; i < n; i++) {
        uint64_t r = next_u64();
        u32[i] = (uint32_t)r;
        u64[i] = r;
        f32[i] = (float)((int32_t)r % 10000) * 0.25f;
        f64[i] = (double)((int64_t)r % 10000) * 0.25;
        marks[i] = mark_vals[r % 5u];
        v32[i] = (uint32_t)i;
        v64[i] = (uint64_t)i;
        for (size_t b = 0; b < 64u; b++) recs[(size_t)i * 64u + b] = (uint8_t)(r >> (b & 56u));
    }

    VALGRIND_MAKE_MEM_UNDEFINED(u32, (size_t)n * sizeof *u32);
    VALGRIND_MAKE_MEM_UNDEFINED(u64, (size_t)n * sizeof *u64);
    VALGRIND_MAKE_MEM_UNDEFINED(f32, (size_t)n * sizeof *f32);
    VALGRIND_MAKE_MEM_UNDEFINED(f64, (size_t)n * sizeof *f64);
    VALGRIND_MAKE_MEM_UNDEFINED(marks, (size_t)n);
    VALGRIND_MAKE_MEM_UNDEFINED(recs, (size_t)n * 64u);
    VALGRIND_MAKE_MEM_UNDEFINED(v32, (size_t)n * sizeof *v32);
    VALGRIND_MAKE_MEM_UNDEFINED(v64, (size_t)n * sizeof *v64);

    /* Oblivious tight compaction (data and non-binary marks tainted). */
    long long m1 = ttsort_compact_u32(u32, marks, n);
    long long m2 = ttsort_compact_u64(u64, marks, n);
    long long m3 = ttsort_compact_bytes(recs, marks, n, 0u);
    m3 ^= ttsort_compact_bytes(recs, marks, n, 13u);
    m3 ^= ttsort_compact_bytes(recs, marks, n, 16u);
    m3 ^= ttsort_compact_bytes(recs, marks, n, 32u);
    m3 ^= ttsort_compact_bytes(recs, marks, n, 64u);

    /* Bit-sliced O(N) selection, medians, and all scalar top-k. */
    int16_t  s_i16 = ttsort_int16_select((const int16_t *)u32, n, n / 2);
    uint16_t s_u16 = ttsort_uint16_select((const uint16_t *)u32, n, n / 2);
    int16_t  m_i16 = ttsort_int16_median((const int16_t *)u32, n);
    uint16_t m_u16 = ttsort_uint16_median((const uint16_t *)u32, n);
    int32_t  s_i32 = ttsort_int32_select((const int32_t *)u32, n, n / 2);
    uint32_t s_u32 = ttsort_uint32_select(u32, n, n / 2);
    float    s_f32 = ttsort_float32_select(f32, n, n / 2);
    int64_t  s_i64 = ttsort_int64_select((const int64_t *)u64, n, n / 2);
    uint64_t s_u64 = ttsort_uint64_select(u64, n, n / 2);
    double   s_f64 = ttsort_float64_select(f64, n, n / 2);
    uint32_t m_u32 = ttsort_uint32_median(u32, n);
    float    m_f32 = ttsort_float32_median(f32, n);
    uint64_t m_u64 = ttsort_uint64_median(u64, n);
    double   m_f64 = ttsort_float64_median(f64, n);

    float okf[130]; double okd[130]; uint32_t ov32[130]; uint64_t ov64[130];
    uint64_t oku64[130]; int32_t oki32[130]; uint32_t oku32[130];
    long long tks[] = { 1, 2, 3, 4, 8, 16, 32, 64, 129 };
    for (size_t ti = 0; ti < sizeof(tks) / sizeof(tks[0]); ti++) {
        long long tk = tks[ti] < n ? tks[ti] : n;
        ttsort_uint32_topk(u32, n, tk, oku32);
        ttsort_uint32_topk_largest(u32, n, tk, oku32);
        ttsort_float32_topk(f32, n, tk, okf);
        ttsort_float32_topk_largest(f32, n, tk, okf);
        ttsort_uint64_topk(u64, n, tk, oku64);
        ttsort_uint64_topk_largest(u64, n, tk, oku64);
        ttsort_float64_topk(f64, n, tk, okd);
        ttsort_float64_topk_largest(f64, n, tk, okd);
    }

    /* Key-value sort, topk_kv, argtopk, and argsort (fast paths, scratch, and NO_MALLOC fallbacks). */
    long long k = n < 16 ? n : 16;
    ttsort_topk_kv_f32_u32(f32, v32, n, k, okf, ov32, 1, NULL, 0u);
    ttsort_topk_kv_f32_u64(f32, v64, n, k, okf, ov64, 1, NULL, 0u);
    ttsort_topk_kv_u64_u64(u64, v64, n, k, oku64, ov64, 0, NULL, 0u);
    ttsort_topk_kv_f64_u64(f64, v64, n, k, okd, ov64, 1, NULL, 0u);
    ttsort_topk_kv_i32_u32((const int32_t *)u32, v32, n, k, oki32, ov32, 0, NULL, 0u);
    ttsort_argtopk_i32((const int32_t *)u32, n, k, ov64, 0, NULL, 0u);
    ttsort_argtopk_u32(u32, n, k, ov64, 1, NULL, 0u);
    ttsort_argtopk_f32(f32, n, k, ov64, 1, NULL, 0u);
    ttsort_argtopk_i64((const int64_t *)u64, n, k, ov64, 0, NULL, 0u);
    ttsort_argtopk_u64(u64, n, k, ov64, 1, NULL, 0u);
    ttsort_argtopk_f64(f64, n, k, ov64, 1, NULL, 0u);
    if (n >= 65 && n <= 260) {
        size_t sb = ttsort_topk_scratch_bytes(65, TTSORT_TOPK_KV_64_ELEM_BYTES);
        void *sc = malloc(sb);
        if (!sc) exit(2);
        for (int pass = 0; pass < 2; pass++) {
            void *p = pass ? sc : NULL;
            size_t pb = pass ? sb : 0u;
            ttsort_topk_kv_f32_u32(f32, v32, n, 65, okf, ov32, 1, p, pb);
            ttsort_topk_kv_f32_u64(f32, v64, n, 65, okf, ov64, 1, p, pb);
            ttsort_topk_kv_u64_u64(u64, v64, n, 65, oku64, ov64, 0, p, pb);
            ttsort_topk_kv_f64_u64(f64, v64, n, 65, okd, ov64, 1, p, pb);
            ttsort_topk_kv_i32_u32((const int32_t *)u32, v32, n, 65, oki32, ov32, 0, p, pb);
            ttsort_argtopk_i32((const int32_t *)u32, n, 65, ov64, 0, p, pb);
            ttsort_argtopk_u32(u32, n, 65, ov64, 1, p, pb);
            ttsort_argtopk_f32(f32, n, 65, ov64, 1, p, pb);
            ttsort_argtopk_i64((const int64_t *)u64, n, 65, ov64, 0, p, pb);
            ttsort_argtopk_u64(u64, n, 65, ov64, 1, p, pb);
            ttsort_argtopk_f64(f64, n, 65, ov64, 1, p, pb);
        }
        free(sc);
    }
    if (n == 260) {
        /* Exceeds pk32 stack_buf[256] (k = 129 -> B = 256) to exercise NO_MALLOC in-place pk32 paths. */
        ttsort_topk_kv_f32_u32(f32, v32, n, 129, okf, ov32, 1, NULL, 0u);
        ttsort_topk_kv_i32_u32((const int32_t *)u32, v32, n, 129, oki32, ov32, 0, NULL, 0u);
        ttsort_argtopk_i32((const int32_t *)u32, n, 129, ov64, 0, NULL, 0u);
        ttsort_argtopk_u32(u32, n, 129, ov64, 1, NULL, 0u);
        ttsort_argtopk_f32(f32, n, 129, ov64, 1, NULL, 0u);
    }
    if (n <= 260) {
        size_t asb = ttsort_argsort_scratch_bytes(n, sizeof(double));
        void *asc = asb > 0 ? malloc(asb) : NULL;
        for (int pass = 0; pass < 2; pass++) {
            void *p = pass ? asc : NULL;
            size_t pb = pass ? asb : 0u;
            ttsort_argsort_i32((const int32_t *)u32, n, v64, 0, p, pb);
            ttsort_argsort_u32(u32, n, v64, 1, p, pb);
            ttsort_argsort_f32(f32, n, v64, 1, p, pb);
            ttsort_argsort_i64((const int64_t *)u64, n, v64, 0, p, pb);
            ttsort_argsort_u64(u64, n, v64, 1, p, pb);
            ttsort_argsort_f64(f64, n, v64, 1, p, pb);
        }
        free(asc);
    }
    ttsort_kv_i32_u32_down((int32_t *)u32, v32, n);
    ttsort_kv_u32_u32(u32, v32, n);
    ttsort_kv_u32_u32_down(u32, v32, n);
    ttsort_kv_f32_u32(f32, v32, n);
    ttsort_kv_f32_u32_down(f32, v32, n);
    ttsort_kv_i64_u64((int64_t *)u64, v64, n);
    ttsort_kv_i64_u64_down((int64_t *)u64, v64, n);
    ttsort_kv_u64_u64(u64, v64, n);
    ttsort_kv_u64_u64_down(u64, v64, n);
    ttsort_kv_f32_u64(f32, v64, n);
    ttsort_kv_f32_u64_down(f32, v64, n);
    ttsort_kv_f64_u64(f64, v64, n);
    ttsort_kv_f64_u64_down(f64, v64, n);

    VALGRIND_MAKE_MEM_DEFINED(&m1, sizeof m1);
    VALGRIND_MAKE_MEM_DEFINED(&m2, sizeof m2);
    VALGRIND_MAKE_MEM_DEFINED(&m3, sizeof m3);
    VALGRIND_MAKE_MEM_DEFINED(&s_i16, sizeof s_i16);
    VALGRIND_MAKE_MEM_DEFINED(&s_u16, sizeof s_u16);
    VALGRIND_MAKE_MEM_DEFINED(&m_i16, sizeof m_i16);
    VALGRIND_MAKE_MEM_DEFINED(&m_u16, sizeof m_u16);
    VALGRIND_MAKE_MEM_DEFINED(&s_i32, sizeof s_i32);
    VALGRIND_MAKE_MEM_DEFINED(&s_u32, sizeof s_u32);
    VALGRIND_MAKE_MEM_DEFINED(&s_f32, sizeof s_f32);
    VALGRIND_MAKE_MEM_DEFINED(&s_i64, sizeof s_i64);
    VALGRIND_MAKE_MEM_DEFINED(&s_u64, sizeof s_u64);
    VALGRIND_MAKE_MEM_DEFINED(&s_f64, sizeof s_f64);
    VALGRIND_MAKE_MEM_DEFINED(&m_u32, sizeof m_u32);
    VALGRIND_MAKE_MEM_DEFINED(&m_f32, sizeof m_f32);
    VALGRIND_MAKE_MEM_DEFINED(&m_u64, sizeof m_u64);
    VALGRIND_MAKE_MEM_DEFINED(&m_f64, sizeof m_f64);
    VALGRIND_MAKE_MEM_DEFINED(u32, (size_t)n * sizeof *u32);
    VALGRIND_MAKE_MEM_DEFINED(u64, (size_t)n * sizeof *u64);
    VALGRIND_MAKE_MEM_DEFINED(recs, (size_t)n * 64u);
    VALGRIND_MAKE_MEM_DEFINED(okf, sizeof okf);
    VALGRIND_MAKE_MEM_DEFINED(okd, sizeof okd);
    VALGRIND_MAKE_MEM_DEFINED(oku32, sizeof oku32);
    VALGRIND_MAKE_MEM_DEFINED(oku64, sizeof oku64);
    VALGRIND_MAKE_MEM_DEFINED(ov64, sizeof ov64);
    sink ^= m1 ^ m2 ^ m3 ^ (int64_t)s_i16 ^ (int64_t)s_u16 ^ (int64_t)m_i16 ^ (int64_t)m_u16
          ^ (int64_t)s_i32 ^ (int64_t)s_u32 ^ (int64_t)s_f32
          ^ s_i64 ^ (int64_t)s_u64 ^ (int64_t)s_f64
          ^ (int64_t)m_u32 ^ (int64_t)m_f32 ^ (int64_t)m_u64 ^ (int64_t)m_f64
          ^ (int64_t)u32[0] ^ (int64_t)u64[0] ^ (int64_t)recs[0]
          ^ (int64_t)okf[0] ^ (int64_t)okd[0] ^ (int64_t)oku32[0]
          ^ (int64_t)oku64[0] ^ (int64_t)ov64[0];

    free(u32); free(u64); free(f32); free(f64);
    free(marks); free(recs); free(v64); free(v32);
}

int main(void) {
    if (!RUNNING_ON_VALGRIND) {
        fprintf(stderr, "FAIL: test_ct_valgrind must be run under Valgrind\n");
        return 1;
    }
    long long sort_sizes[] = { 1, 7, 16, 63, 64, 128, 260, 761, 2048 };
    for (size_t i = 0; i < sizeof(sort_sizes) / sizeof(sort_sizes[0]); i++)
        taint_and_run_sorts(sort_sizes[i]);
    long long sel_sizes[] = { 1, 7, 16, 63, 64, 128, 260, 520 };
    for (size_t i = 0; i < sizeof(sel_sizes) / sizeof(sel_sizes[0]); i++) {
        taint_and_run_selection(sel_sizes[i]);
        taint_and_run_oblivious(sel_sizes[i]);
    }
    printf("PASS: Valgrind CT taint test clean [%s] (sink=%lld)\n",
           ttsort_backend_name(), (long long)sink);
    return 0;
}
