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

static void check_oom_suite(void) {
    const int is_avx2 = strcmp(ttsort_backend_name(), "avx2") == 0;

    /* 1. Large int64 sort (AVX2 hits tt64_vpm_leaf_l2 malloc -> bitonic fallback; AVX-512 is in-place). */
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
        if (is_avx2) expect_oom(before, "int64 sort did not hit malloc OOM");

        before = oom_hits;
        oom_active = 1;
        ttsort_int64_down(a, n);
        oom_active = 0;
        for (long long i = 0; i < n; i++)
            if (a[i] != ref[n - 1 - i]) fail("int64_down OOM mismatch");
        if (is_avx2) expect_oom(before, "int64_down did not hit malloc OOM");
#if defined(TTSORT_ENABLE_AVX2) && defined(TTSORT_ENABLE_AVX512)
        if (strcmp(ttsort_backend_name(), "avx512") == 0) {
            for (long long i = 0; i < n; i++) a[i] = ref[n - 1 - i];
            before = oom_hits;
            oom_active = 1;
            ttsort_avx2_int64(a, n);
            oom_active = 0;
            if (memcmp(a, ref, (size_t)n * sizeof *a) != 0) fail("avx2 direct int64 OOM mismatch");
            expect_oom(before, "avx2 direct int64 did not hit malloc OOM");
        }
#endif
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

        free(i32); free(ri32); free(oi32); free(v32); free(ov32);
        free(u64); free(ru64); free(ou64); free(v64); free(ov64); free(ov32_as64);
    }
}

int main(void) {
    check_oom_suite();
    printf("PASS [OOM]: %lld injected malloc failures cleanly survived [%s]\n",
           oom_hits, ttsort_backend_name());
    return 0;
}
