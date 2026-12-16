/* Deterministic OOM fault-injection verification for ttsort (link with -Wl,--wrap=malloc). */
#include "ttsort.h"
#include "ttsort_internal.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void *__real_malloc(size_t n);

static int oom_active = 0;
static long long oom_hits = 0;

void *__wrap_malloc(size_t n) {
    if (oom_active) {
        oom_hits++;
        return NULL;
    }
    return __real_malloc(n);
}

static uint64_t rng_s = 0xd1b54a32d192ed03ULL;
static uint64_t next_u64(void) {
    uint64_t x = rng_s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return rng_s = x;
}

static void fail(const char *msg) {
    fprintf(stderr, "FAIL [OOM]: %s\n", msg);
    exit(1);
}

static void *xmalloc(size_t bytes, const char *ctx) {
    void *p = __real_malloc(bytes);
    if (!p) fail(ctx);
    return p;
}

static void expect_oom(long long before, const char *ctx) {
    if (oom_hits <= before) fail(ctx);
}

static void check_perm_i32(const int32_t *keys, const int32_t *sorted,
                           const uint64_t *idx, long long n, long long k, const char *ctx) {
    uint8_t *seen = (uint8_t *)xmalloc((size_t)n, ctx);
    memset(seen, 0, (size_t)n);
    for (long long j = 0; j < k; j++) {
        if (idx[j] >= (uint64_t)n || seen[idx[j]] || keys[idx[j]] != sorted[j]) fail(ctx);
        seen[idx[j]] = 1;
    }
    free(seen);
}

static void check_perm_u64(const uint64_t *keys, const uint64_t *sorted,
                           const uint64_t *idx, long long n, long long k, const char *ctx) {
    uint8_t *seen = (uint8_t *)xmalloc((size_t)n, ctx);
    memset(seen, 0, (size_t)n);
    for (long long j = 0; j < k; j++) {
        if (idx[j] >= (uint64_t)n || seen[idx[j]] || keys[idx[j]] != sorted[j]) fail(ctx);
        seen[idx[j]] = 1;
    }
    free(seen);
}

static void check_perm_f32(const float *keys, const float *sorted,
                           const uint64_t *idx, long long n, long long k, int desc, const char *ctx) {
    uint8_t *seen = (uint8_t *)xmalloc((size_t)n, ctx);
    memset(seen, 0, (size_t)n);
    for (long long j = 0; j < k; j++) {
        float want = desc ? sorted[n - 1 - j] : sorted[j];
        if (idx[j] >= (uint64_t)n || seen[idx[j]] || memcmp(&keys[idx[j]], &want, sizeof want) != 0) fail(ctx);
        seen[idx[j]] = 1;
    }
    free(seen);
}

static void check_perm_f64(const double *keys, const double *sorted,
                           const uint64_t *idx, long long n, long long k, int desc, const char *ctx) {
    uint8_t *seen = (uint8_t *)xmalloc((size_t)n, ctx);
    memset(seen, 0, (size_t)n);
    for (long long j = 0; j < k; j++) {
        double want = desc ? sorted[n - 1 - j] : sorted[j];
        if (idx[j] >= (uint64_t)n || seen[idx[j]] || memcmp(&keys[idx[j]], &want, sizeof want) != 0) fail(ctx);
        seen[idx[j]] = 1;
    }
    free(seen);
}

static void check_oom_suite(void) {
    const int is_avx2 = strcmp(ttsort_backend_name(), "avx2") == 0;

    /* 1. Large int64 sort (AVX2/AVX-512 are in-place with L1 VPM; SSE4.2/NEON fall back on OOM). */
    {
        const long long n = 8192;
        int64_t *a = (int64_t *)xmalloc((size_t)n * sizeof *a, "setup sort64");
        int64_t *ref = (int64_t *)xmalloc((size_t)n * sizeof *ref, "setup sort64");
        for (long long i = 0; i < n; i++) a[i] = ref[i] = (int64_t)next_u64();
        ttsort_int64(ref, n);

        long long before = oom_hits;
        oom_active = 1;
        ttsort_int64(a, n);
        oom_active = 0;
        if (memcmp(a, ref, (size_t)n * sizeof *a) != 0) fail("int64 sort OOM mismatch");
        if (is_avx2 && oom_hits != before) fail("int64 sort unexpectedly called malloc");

        before = oom_hits;
        oom_active = 1;
        ttsort_int64_down(a, n);
        oom_active = 0;
        for (long long i = 0; i < n; i++)
            if (a[i] != ref[n - 1 - i]) fail("int64_down OOM mismatch");
        if (is_avx2 && oom_hits != before) fail("int64_down unexpectedly called malloc");
#ifdef TTSORT_ENABLE_AVX2
        if (is_avx2 || strcmp(ttsort_backend_name(), "avx512") == 0) {
            for (long long i = 0; i < n; i++) a[i] = ref[n - 1 - i];
            before = oom_hits;
            oom_active = 1;
            ttsort_avx2_int64(a, n);
            oom_active = 0;
            if (memcmp(a, ref, (size_t)n * sizeof *a) != 0) fail("avx2 direct int64 OOM mismatch");
            if (oom_hits != before) fail("avx2 direct int64 unexpectedly called malloc");

            for (long long i = 0; i < n; i++) a[i] = ref[n - 1 - i];
            before = oom_hits;
            oom_active = 1;
            ttsort_avx2_amd_int64(a, n);
            oom_active = 0;
            if (memcmp(a, ref, (size_t)n * sizeof *a) != 0) fail("avx2_amd direct int64 OOM mismatch");
            if (oom_hits != before) fail("avx2_amd direct int64 unexpectedly called malloc");

            before = oom_hits;
            oom_active = 1;
            ttsort_avx2_amd_int64_down(a, n);
            oom_active = 0;
            for (long long i = 0; i < n; i++)
                if (a[i] != ref[n - 1 - i]) fail("avx2_amd direct int64_down OOM mismatch");
            if (oom_hits != before) fail("avx2_amd direct int64_down unexpectedly called malloc");
        }
#endif
        free(a);
        free(ref);
    }

    /* 1b. Large int32 sort (AVX-512 hits tt512_32_vpm_leaf_l2 malloc -> in-place permute fallback). */
    {
        const long long n = 16384;
        int32_t *a = (int32_t *)xmalloc((size_t)n * sizeof *a, "setup sort32");
        int32_t *ref = (int32_t *)xmalloc((size_t)n * sizeof *ref, "setup sort32");
        for (long long i = 0; i < n; i++) a[i] = ref[i] = (int32_t)next_u64();
        ttsort_int32(ref, n);

        long long before = oom_hits;
        oom_active = 1;
        ttsort_int32(a, n);
        oom_active = 0;
        if (memcmp(a, ref, (size_t)n * sizeof *a) != 0) fail("int32 sort OOM mismatch");
        if (strcmp(ttsort_backend_name(), "avx512") == 0) expect_oom(before, "avx512 int32 sort did not hit malloc OOM");
        free(a);
        free(ref);
    }

    /* 2. Large-k topk: k=1025 -> B=2048 (> 1024 default x86 stack cap) for both n <= 2*B and n > 2*B. */
    {
        const long long k = 1025, n1 = 2500, n2 = 4200;
        int32_t *a32 = (int32_t *)xmalloc((size_t)n2 * sizeof *a32, "setup topk");
        int32_t *r32_1 = (int32_t *)xmalloc((size_t)n1 * sizeof *r32_1, "setup topk");
        int32_t *r32_2 = (int32_t *)xmalloc((size_t)n2 * sizeof *r32_2, "setup topk");
        int32_t *o32 = (int32_t *)xmalloc((size_t)k * sizeof *o32, "setup topk");
        float *f32 = (float *)xmalloc((size_t)n2 * sizeof *f32, "setup topk");
        float *rf32_1 = (float *)xmalloc((size_t)n1 * sizeof *rf32_1, "setup topk");
        float *rf32_2 = (float *)xmalloc((size_t)n2 * sizeof *rf32_2, "setup topk");
        float *of32 = (float *)xmalloc((size_t)k * sizeof *of32, "setup topk");
        int64_t *a64 = (int64_t *)xmalloc((size_t)n2 * sizeof *a64, "setup topk");
        int64_t *r64_2 = (int64_t *)xmalloc((size_t)n2 * sizeof *r64_2, "setup topk");
        int64_t *o64 = (int64_t *)xmalloc((size_t)k * sizeof *o64, "setup topk");

        for (long long i = 0; i < n2; i++) {
            uint64_t r = next_u64();
            a32[i] = r32_2[i] = (int32_t)r;
            f32[i] = rf32_2[i] = (float)((int32_t)r % 10000) * 0.25f;
            a64[i] = r64_2[i] = (int64_t)r;
            if (i < n1) { r32_1[i] = a32[i]; rf32_1[i] = f32[i]; }
        }
        ttsort_int32(r32_1, n1); ttsort_int32(r32_2, n2);
        ttsort_float32(rf32_1, n1); ttsort_float32(rf32_2, n2);
        ttsort_int64(r64_2, n2);

        long long b;
        b = oom_hits; oom_active = 1; ttsort_int32_topk(a32, n1, k, o32); oom_active = 0;
        expect_oom(b, "i32 topk n1 did not hit malloc");
        if (memcmp(o32, r32_1, (size_t)k * sizeof(int32_t)) != 0) fail("i32 topk n1 OOM");

        b = oom_hits; oom_active = 1; ttsort_int32_topk(a32, n2, k, o32); oom_active = 0;
        expect_oom(b, "i32 topk n2 did not hit malloc");
        if (memcmp(o32, r32_2, (size_t)k * sizeof(int32_t)) != 0) fail("i32 topk n2 OOM");

        b = oom_hits; oom_active = 1; ttsort_float32_topk(f32, n1, k, of32); oom_active = 0;
        expect_oom(b, "f32 topk n1 did not hit malloc");
        if (memcmp(of32, rf32_1, (size_t)k * sizeof(float)) != 0) fail("f32 topk n1 OOM");

        b = oom_hits; oom_active = 1; ttsort_float32_topk(f32, n2, k, of32); oom_active = 0;
        expect_oom(b, "f32 topk n2 did not hit malloc");
        if (memcmp(of32, rf32_2, (size_t)k * sizeof(float)) != 0) fail("f32 topk n2 OOM");

        b = oom_hits; oom_active = 1; ttsort_int64_topk(a64, n2, k, o64); oom_active = 0;
        expect_oom(b, "i64 topk n2 did not hit malloc");
        if (memcmp(o64, r64_2, (size_t)k * sizeof(int64_t)) != 0) fail("i64 topk n2 OOM");

        b = oom_hits; oom_active = 1; ttsort_portable_int32_topk(a32, n1, k, o32); oom_active = 0;
        expect_oom(b, "portable i32 topk n1 did not hit malloc");
        if (memcmp(o32, r32_1, (size_t)k * sizeof(int32_t)) != 0) fail("portable i32 topk n1 OOM");

        b = oom_hits; oom_active = 1; ttsort_portable_int32_topk(a32, n2, k, o32); oom_active = 0;
        expect_oom(b, "portable i32 topk n2 did not hit malloc");
        if (memcmp(o32, r32_2, (size_t)k * sizeof(int32_t)) != 0) fail("portable i32 topk n2 OOM");
#ifdef TTSORT_ENABLE_SSE42
        if (strcmp(ttsort_backend_name(), "avx2") == 0 || strcmp(ttsort_backend_name(), "avx512") == 0) {
            b = oom_hits; oom_active = 1; ttsort_sse42_int32_topk(a32, n1, k, o32); oom_active = 0;
            expect_oom(b, "sse42 i32 topk n1 did not hit malloc");
            if (memcmp(o32, r32_1, (size_t)k * sizeof(int32_t)) != 0) fail("sse42 i32 topk n1 OOM");

            b = oom_hits; oom_active = 1; ttsort_sse42_int32_topk(a32, n2, k, o32); oom_active = 0;
            expect_oom(b, "sse42 i32 topk n2 did not hit malloc");
            if (memcmp(o32, r32_2, (size_t)k * sizeof(int32_t)) != 0) fail("sse42 i32 topk n2 OOM");

            b = oom_hits; oom_active = 1; ttsort_sse42_int64_topk(a64, n2, k, o64); oom_active = 0;
            expect_oom(b, "sse42 i64 topk n2 did not hit malloc");
            if (memcmp(o64, r64_2, (size_t)k * sizeof(int64_t)) != 0) fail("sse42 i64 topk n2 OOM");
        }
#endif

        free(a32); free(r32_1); free(r32_2); free(o32);
        free(f32); free(rf32_1); free(rf32_2); free(of32);
        free(a64); free(r64_2); free(o64);
    }

    /* 3. topk_kv, argtopk, and argsort under malloc OOM (no caller scratch), verifying key+payload bijection. */
    {
        const long long n = 300, k = 257;
        int32_t *i32 = (int32_t *)xmalloc((size_t)n * sizeof *i32, "setup kv");
        int32_t *ri32 = (int32_t *)xmalloc((size_t)n * sizeof *ri32, "setup kv");
        int32_t *oi32 = (int32_t *)xmalloc((size_t)k * sizeof *oi32, "setup kv");
        uint32_t *v32 = (uint32_t *)xmalloc((size_t)n * sizeof *v32, "setup kv");
        uint32_t *ov32 = (uint32_t *)xmalloc((size_t)k * sizeof *ov32, "setup kv");
        uint64_t *u64 = (uint64_t *)xmalloc((size_t)n * sizeof *u64, "setup kv");
        uint64_t *ru64 = (uint64_t *)xmalloc((size_t)n * sizeof *ru64, "setup kv");
        uint64_t *ou64 = (uint64_t *)xmalloc((size_t)k * sizeof *ou64, "setup kv");
        uint64_t *v64 = (uint64_t *)xmalloc((size_t)n * sizeof *v64, "setup kv");
        uint64_t *ov64 = (uint64_t *)xmalloc((size_t)n * sizeof *ov64, "setup kv");
        uint64_t *ov32_as64 = (uint64_t *)xmalloc((size_t)k * sizeof *ov32_as64, "setup kv");

        for (long long i = 0; i < n; i++) {
            uint64_t r = next_u64();
            i32[i] = ri32[i] = (int32_t)r;
            u64[i] = ru64[i] = r;
            v32[i] = (uint32_t)i;
            v64[i] = (uint64_t)i;
        }
        ttsort_int32(ri32, n);
        ttsort_uint64(ru64, n);

        long long b;
        b = oom_hits; oom_active = 1; ttsort_topk_kv_i32_u32(i32, v32, n, k, oi32, ov32, 0, NULL, 0u); oom_active = 0;
        expect_oom(b, "topk_kv_i32_u32 did not hit malloc");
        if (memcmp(oi32, ri32, (size_t)k * sizeof(int32_t)) != 0) fail("topk_kv_i32_u32 keys OOM");
        for (long long j = 0; j < k; j++) ov32_as64[j] = (uint64_t)ov32[j];
        check_perm_i32(i32, ri32, ov32_as64, n, k, "topk_kv_i32_u32 payloads OOM");

        b = oom_hits; oom_active = 1; ttsort_topk_kv_u64_u64(u64, v64, n, k, ou64, ov64, 0, NULL, 0u); oom_active = 0;
        expect_oom(b, "topk_kv_u64_u64 did not hit malloc");
        if (memcmp(ou64, ru64, (size_t)k * sizeof(uint64_t)) != 0) fail("topk_kv_u64_u64 keys OOM");
        check_perm_u64(u64, ru64, ov64, n, k, "topk_kv_u64_u64 payloads OOM");

        b = oom_hits; oom_active = 1; ttsort_argtopk_i32(i32, n, k, ov64, 0, NULL, 0u); oom_active = 0;
        expect_oom(b, "argtopk_i32 did not hit malloc");
        check_perm_i32(i32, ri32, ov64, n, k, "argtopk_i32 OOM");

        b = oom_hits; oom_active = 1; ttsort_argtopk_u64(u64, n, k, ov64, 0, NULL, 0u); oom_active = 0;
        expect_oom(b, "argtopk_u64 did not hit malloc");
        check_perm_u64(u64, ru64, ov64, n, k, "argtopk_u64 OOM");

        b = oom_hits; oom_active = 1; ttsort_argsort_i32(i32, n, ov64, 0, NULL, 0u); oom_active = 0;
        expect_oom(b, "argsort_i32 did not hit malloc");
        check_perm_i32(i32, ri32, ov64, n, n, "argsort_i32 OOM");

        b = oom_hits; oom_active = 1; ttsort_argsort_u64(u64, n, ov64, 0, NULL, 0u); oom_active = 0;
        expect_oom(b, "argsort_u64 did not hit malloc");
        check_perm_u64(u64, ru64, ov64, n, n, "argsort_u64 OOM");

        b = oom_hits; oom_active = 1; ttsort_portable_topk_kv_i32_u32(i32, v32, n, k, oi32, ov32, 0, NULL, 0u); oom_active = 0;
        expect_oom(b, "portable topk_kv did not hit malloc");
        if (memcmp(oi32, ri32, (size_t)k * sizeof(int32_t)) != 0) fail("portable topk_kv keys OOM");
        for (long long j = 0; j < k; j++) ov32_as64[j] = (uint64_t)ov32[j];
        check_perm_i32(i32, ri32, ov32_as64, n, k, "portable topk_kv payloads OOM");

        b = oom_hits; oom_active = 1; ttsort_portable_argsort_i32(i32, n, ov64, 0, NULL, 0u); oom_active = 0;
        expect_oom(b, "portable argsort did not hit malloc");
        check_perm_i32(i32, ri32, ov64, n, n, "portable argsort OOM");

        b = oom_hits; oom_active = 1; ttsort_portable_topk_kv_u64_u64(u64, v64, n, k, ou64, ov64, 0, NULL, 0u); oom_active = 0;
        expect_oom(b, "portable topk_kv_u64 did not hit malloc");
        if (memcmp(ou64, ru64, (size_t)k * sizeof(uint64_t)) != 0) fail("portable topk_kv_u64 keys OOM");
        check_perm_u64(u64, ru64, ov64, n, k, "portable topk_kv_u64 payloads OOM");

        b = oom_hits; oom_active = 1; ttsort_portable_argtopk_u64(u64, n, k, ov64, 0, NULL, 0u); oom_active = 0;
        expect_oom(b, "portable argtopk_u64 did not hit malloc");
        check_perm_u64(u64, ru64, ov64, n, k, "portable argtopk_u64 OOM");

        b = oom_hits; oom_active = 1; ttsort_portable_argsort_u64(u64, n, ov64, 0, NULL, 0u); oom_active = 0;
        expect_oom(b, "portable argsort_u64 did not hit malloc");
        check_perm_u64(u64, ru64, ov64, n, n, "portable argsort_u64 OOM");

        float *pf32 = (float *)xmalloc((size_t)n * sizeof *pf32, "setup kv f32");
        float *rpf32 = (float *)xmalloc((size_t)n * sizeof *rpf32, "setup kv f32");
        float *opf32 = (float *)xmalloc((size_t)k * sizeof *opf32, "setup kv f32");
        double *pf64 = (double *)xmalloc((size_t)n * sizeof *pf64, "setup kv f64");
        double *rpf64 = (double *)xmalloc((size_t)n * sizeof *rpf64, "setup kv f64");
        double *opf64 = (double *)xmalloc((size_t)k * sizeof *opf64, "setup kv f64");
        for (long long i = 0; i < n; i++) {
            pf32[i] = rpf32[i] = (float)(i32[i] % 10000) * 0.25f;
            pf64[i] = rpf64[i] = (double)(i32[i] % 10000) * 0.25;
        }
        ttsort_float32(rpf32, n);
        ttsort_float64(rpf64, n);
        b = oom_hits; oom_active = 1; ttsort_portable_topk_kv_f32_u64(pf32, v64, n, k, opf32, ov64, 0, NULL, 0u); oom_active = 0;
        expect_oom(b, "portable topk_kv_f32_u64 did not hit malloc");
        if (memcmp(opf32, rpf32, (size_t)k * sizeof(float)) != 0) fail("portable topk_kv_f32_u64 OOM");
        check_perm_f32(pf32, rpf32, ov64, n, k, 0, "portable topk_kv_f32_u64 payloads OOM");
        b = oom_hits; oom_active = 1; ttsort_portable_topk_kv_f64_u64(pf64, v64, n, k, opf64, ov64, 0, NULL, 0u); oom_active = 0;
        expect_oom(b, "portable topk_kv_f64_u64 did not hit malloc");
        if (memcmp(opf64, rpf64, (size_t)k * sizeof(double)) != 0) fail("portable topk_kv_f64_u64 OOM");
        check_perm_f64(pf64, rpf64, ov64, n, k, 0, "portable topk_kv_f64_u64 payloads OOM");

        b = oom_hits; oom_active = 1; ttsort_portable_topk_kv_f32_u32(pf32, v32, n, k, opf32, ov32, 1, NULL, 0u); oom_active = 0;
        expect_oom(b, "portable topk_kv_f32_u32 did not hit malloc");
        for (long long j = 0; j < k; j++) {
            if (memcmp(&opf32[j], &rpf32[n - 1 - j], sizeof(float)) != 0) fail("portable topk_kv_f32_u32 keys OOM");
            ov32_as64[j] = (uint64_t)ov32[j];
        }
        check_perm_f32(pf32, rpf32, ov32_as64, n, k, 1, "portable topk_kv_f32_u32 payloads OOM");

        b = oom_hits; oom_active = 1; ttsort_portable_argtopk_i32(i32, n, k, ov64, 0, NULL, 0u); oom_active = 0;
        expect_oom(b, "portable argtopk_i32 did not hit malloc");
        check_perm_i32(i32, ri32, ov64, n, k, "portable argtopk_i32 OOM");

        b = oom_hits; oom_active = 1; ttsort_portable_argtopk_f64(pf64, n, k, ov64, 1, NULL, 0u); oom_active = 0;
        expect_oom(b, "portable argtopk_f64 did not hit malloc");
        check_perm_f64(pf64, rpf64, ov64, n, k, 1, "portable argtopk_f64 OOM");

        /* Non-OOM heap and caller-scratch paths for portable topk_kv / argsort. */
        size_t psc_b = ttsort_topk_scratch_bytes(k, TTSORT_TOPK_KV_64_ELEM_BYTES);
        size_t asc_b = ttsort_argsort_scratch_bytes(n, sizeof(double));
        void *psc = xmalloc(psc_b > asc_b ? psc_b : asc_b, "setup portable scratch");
        ttsort_portable_topk_kv_i32_u32(i32, v32, n, k, oi32, ov32, 0, NULL, 0u);
        if (memcmp(oi32, ri32, (size_t)k * sizeof(int32_t)) != 0) fail("portable topk_kv heap");
        ttsort_portable_topk_kv_i32_u32(i32, v32, n, k, oi32, ov32, 1, psc, psc_b);
        for (long long j = 0; j < k; j++) if (oi32[j] != ri32[n - 1 - j]) fail("portable topk_kv scratch");
        ttsort_portable_topk_kv_u64_u64(u64, v64, n, k, ou64, ov64, 0, NULL, 0u);
        if (memcmp(ou64, ru64, (size_t)k * sizeof(uint64_t)) != 0) fail("portable topk_kv_u64 heap");
        ttsort_portable_topk_kv_u64_u64(u64, v64, n, k, ou64, ov64, 1, psc, psc_b);
        for (long long j = 0; j < k; j++) if (ou64[j] != ru64[n - 1 - j]) fail("portable topk_kv_u64 scratch");
        ttsort_portable_argsort_i32(i32, n, ov64, 0, NULL, 0u);
        check_perm_i32(i32, ri32, ov64, n, n, "portable argsort_i32 heap");
        ttsort_portable_argsort_i32(i32, n, ov64, 1, psc, asc_b);
        for (long long j = 0; j < n; j++) if (ov64[j] >= (uint64_t)n || i32[ov64[j]] != ri32[n - 1 - j]) fail("portable argsort_i32 scratch desc");
        ttsort_portable_argsort_u32((const uint32_t *)i32, n, ov64, 1, psc, asc_b);
        ttsort_portable_argsort_f32(pf32, n, ov64, 1, NULL, 0u);
        check_perm_f32(pf32, rpf32, ov64, n, n, 1, "portable argsort_f32 heap desc");
        ttsort_portable_argsort_i64((const int64_t *)u64, n, ov64, 1, psc, asc_b);
        ttsort_portable_argsort_u64(u64, n, ov64, 0, NULL, 0u);
        check_perm_u64(u64, ru64, ov64, n, n, "portable argsort_u64 heap");
        ttsort_portable_argsort_f64(pf64, n, ov64, 1, psc, asc_b);
        check_perm_f64(pf64, rpf64, ov64, n, n, 1, "portable argsort_f64 scratch desc");
        free(psc);

        free(pf32); free(rpf32); free(opf32);
        free(pf64); free(rpf64); free(opf64);

        free(i32); free(ri32); free(oi32); free(v32); free(ov32);
        free(u64); free(ru64); free(ou64); free(v64); free(ov64); free(ov32_as64);
    }

    /* 4. Caller-supplied scratch guarantees zero malloc calls even for k >= 4096 (pow2, non-pow2, streaming). */
    {
        const long long k = 4096;
        const long long ns[3] = { 4096, 4500, 9000 };
        const long long nmax = 9000;
        int32_t *keys = (int32_t *)xmalloc((size_t)nmax * sizeof *keys, "setup scratch0");
        int32_t *ref = (int32_t *)xmalloc((size_t)nmax * sizeof *ref, "setup scratch0");
        uint32_t *vals = (uint32_t *)xmalloc((size_t)nmax * sizeof *vals, "setup scratch0");
        int32_t *ok = (int32_t *)xmalloc((size_t)k * sizeof *ok, "setup scratch0");
        uint32_t *ov = (uint32_t *)xmalloc((size_t)k * sizeof *ov, "setup scratch0");
        uint64_t *idx = (uint64_t *)xmalloc((size_t)k * sizeof *idx, "setup scratch0");
        size_t sc32_b = ttsort_topk_scratch_bytes(k, TTSORT_TOPK_KV_32_32_ELEM_BYTES);
        size_t sc64_b = ttsort_topk_scratch_bytes(k, TTSORT_TOPK_KV_64_ELEM_BYTES);
        void *sc = xmalloc(sc64_b > sc32_b ? sc64_b : sc32_b, "setup scratch0");

        for (long long i = 0; i < nmax; i++) {
            keys[i] = (int32_t)next_u64();
            vals[i] = (uint32_t)i;
        }
        for (int t = 0; t < 3; t++) {
            long long n = ns[t];
            memcpy(ref, keys, (size_t)n * sizeof *ref);
            ttsort_int32(ref, n);

            long long before = oom_hits;
            oom_active = 1;
            ttsort_topk_kv_i32_u32(keys, vals, n, k, ok, ov, 0, sc, sc32_b);
            oom_active = 0;
            if (oom_hits != before) fail("topk_kv_i32_u32 allocated despite caller scratch");
            if (memcmp(ok, ref, (size_t)k * sizeof *ok) != 0) fail("topk_kv_i32_u32 scratch keys");
            for (long long j = 0; j < k; j++) idx[j] = (uint64_t)ov[j];
            check_perm_i32(keys, ref, idx, n, k, "topk_kv_i32_u32 scratch payloads");

            before = oom_hits;
            oom_active = 1;
            ttsort_argtopk_i32(keys, n, k, idx, 0, sc, sc64_b);
            oom_active = 0;
            if (oom_hits != before) fail("argtopk_i32 allocated despite caller scratch");
            check_perm_i32(keys, ref, idx, n, k, "argtopk_i32 scratch");
#ifdef TTSORT_ENABLE_SSE42
            before = oom_hits;
            oom_active = 1;
            ttsort_sse42_topk_kv_i32_u32(keys, vals, n, k, ok, ov, 0, sc, sc32_b);
            oom_active = 0;
            if (oom_hits != before) fail("sse42 topk_kv_i32_u32 allocated despite caller scratch");
            if (memcmp(ok, ref, (size_t)k * sizeof *ok) != 0) fail("sse42 topk_kv_i32_u32 scratch keys");
            for (long long j = 0; j < k; j++) idx[j] = (uint64_t)ov[j];
            check_perm_i32(keys, ref, idx, n, k, "sse42 topk_kv_i32_u32 scratch payloads");

            before = oom_hits;
            oom_active = 1;
            ttsort_sse42_argtopk_i32(keys, n, k, idx, 0, sc, sc64_b);
            oom_active = 0;
            if (oom_hits != before) fail("sse42 argtopk_i32 allocated despite caller scratch");
            check_perm_i32(keys, ref, idx, n, k, "sse42 argtopk_i32 scratch");
#endif
        }
        free(sc); free(idx); free(ov); free(ok); free(vals); free(ref); free(keys);
    }
}

int main(void) {
    check_oom_suite();
    printf("PASS [OOM]: %lld injected malloc failures cleanly survived [%s]\n",
           oom_hits, ttsort_backend_name());
    return 0;
}
