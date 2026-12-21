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

static void assert_no_alloc(long long before, const char *ctx) {
    if (oom_hits != before) fail(ctx);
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

static void check_perm_u32(const uint32_t *keys, const uint32_t *sorted,
                           const uint64_t *idx, long long n, long long k, const char *ctx) {
    uint8_t *seen = (uint8_t *)xmalloc((size_t)n, ctx);
    memset(seen, 0, (size_t)n);
    for (long long j = 0; j < k; j++) {
        if (idx[j] >= (uint64_t)n || seen[idx[j]] || keys[idx[j]] != sorted[j]) fail(ctx);
        seen[idx[j]] = 1;
    }
    free(seen);
}

static void check_perm_i64(const int64_t *keys, const int64_t *sorted,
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
    /* 0. Self-test the --wrap=malloc fault-injection hook so silent link misses cannot pass. */
    {
        void *(*volatile alloc_fn)(size_t) = malloc;
        long long before = oom_hits;
        oom_active = 1;
        void *probe = alloc_fn(64u);
        oom_active = 0;
        if (probe != NULL || oom_hits <= before) fail("__wrap_malloc fault hook inactive");
    }
    const long long self_test_hits = oom_hits;

    /* 1. Large int64/uint64 sorts (power-of-two + smooth 3*2^k) must never call malloc. */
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
        if (oom_hits != before) fail("int64 sort unexpectedly called malloc");

        before = oom_hits;
        oom_active = 1;
        ttsort_int64_down(a, n);
        oom_active = 0;
        for (long long i = 0; i < n; i++)
            if (a[i] != ref[n - 1 - i]) fail("int64_down OOM mismatch");
        if (oom_hits != before) fail("int64_down unexpectedly called malloc");

        const long long n3x = 6144;
        for (long long i = 0; i < n3x; i++) a[i] = ref[i] = (int64_t)next_u64();
        ttsort_int64(ref, n3x);
        before = oom_hits;
        oom_active = 1;
        ttsort_int64(a, n3x);
        oom_active = 0;
        if (memcmp(a, ref, (size_t)n3x * sizeof *a) != 0) fail("int64 smooth sort OOM mismatch");
        if (oom_hits != before) fail("int64 smooth sort unexpectedly called malloc");

        uint64_t *u = (uint64_t *)xmalloc((size_t)n3x * sizeof *u, "setup sortu64");
        uint64_t *uref = (uint64_t *)xmalloc((size_t)n3x * sizeof *uref, "setup sortu64");
        for (long long i = 0; i < n3x; i++) u[i] = uref[i] = next_u64();
        ttsort_uint64(uref, n3x);
        before = oom_hits;
        oom_active = 1;
        ttsort_uint64(u, n3x);
        oom_active = 0;
        if (memcmp(u, uref, (size_t)n3x * sizeof *u) != 0) fail("uint64 smooth sort OOM mismatch");
        if (oom_hits != before) fail("uint64 smooth sort unexpectedly called malloc");
        free(u);
        free(uref);
        for (long long i = 0; i < n; i++) a[i] = ref[i] = (int64_t)next_u64();
        ttsort_int64(ref, n);
#ifdef TTSORT_ENABLE_AVX2
        if (strcmp(ttsort_backend_name(), "avx2") == 0 || strcmp(ttsort_backend_name(), "avx512") == 0) {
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

    /* 1b. Large int32/uint32/smooth sorts must never call malloc on any backend. */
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
        if (oom_hits != before) fail("int32 sort unexpectedly called malloc");

        const long long n3x = 12288;
        for (long long i = 0; i < n3x; i++) a[i] = ref[i] = (int32_t)next_u64();
        ttsort_int32(ref, n3x);
        before = oom_hits;
        oom_active = 1;
        ttsort_int32(a, n3x);
        oom_active = 0;
        if (memcmp(a, ref, (size_t)n3x * sizeof *a) != 0) fail("int32 smooth sort OOM mismatch");
        if (oom_hits != before) fail("int32 smooth sort unexpectedly called malloc");

        uint32_t *u = (uint32_t *)xmalloc((size_t)n * sizeof *u, "setup sortu32");
        uint32_t *uref = (uint32_t *)xmalloc((size_t)n * sizeof *uref, "setup sortu32");
        for (long long i = 0; i < n; i++) u[i] = uref[i] = (uint32_t)next_u64();
        ttsort_uint32(uref, n);
        before = oom_hits;
        oom_active = 1;
        ttsort_uint32(u, n);
        oom_active = 0;
        if (memcmp(u, uref, (size_t)n * sizeof *u) != 0) fail("uint32 sort OOM mismatch");
        if (oom_hits != before) fail("uint32 sort unexpectedly called malloc");

        free(u);
        free(uref);
        free(a);
        free(ref);
    }

    /* 1c. Remaining zero-heap sort types (float32/64, uint16, 128-bit) and zero-heap primitives. */
    {
        const long long n = 4096;
        float *f32 = (float *)xmalloc((size_t)n * sizeof *f32, "setup zero-heap f32");
        double *f64 = (double *)xmalloc((size_t)n * sizeof *f64, "setup zero-heap f64");
        uint16_t *u16 = (uint16_t *)xmalloc((size_t)n * sizeof *u16, "setup zero-heap u16");
        int32_t *i32 = (int32_t *)xmalloc((size_t)n * sizeof *i32, "setup zero-heap i32");
        uint32_t *u32 = (uint32_t *)xmalloc((size_t)n * sizeof *u32, "setup zero-heap u32");
        uint32_t *v32 = (uint32_t *)xmalloc(1024u * sizeof *v32, "setup zero-heap v32");
        uint64_t *u64 = (uint64_t *)xmalloc((size_t)n * sizeof *u64, "setup zero-heap u64");
        uint64_t *v64 = (uint64_t *)xmalloc(1024u * sizeof *v64, "setup zero-heap v64");
        uint8_t *marks = (uint8_t *)xmalloc((size_t)n, "setup zero-heap marks");
        uint8_t *recs = (uint8_t *)xmalloc(512u * 24u, "setup zero-heap recs");
        ttsort_u128_t *u128 = (ttsort_u128_t *)xmalloc(512u * sizeof *u128, "setup zero-heap u128");
        ttsort_i128_t *i128 = (ttsort_i128_t *)xmalloc(512u * sizeof *i128, "setup zero-heap i128");
        for (long long i = 0; i < n; i++) {
            uint64_t r = next_u64();
            f32[i] = (float)((int32_t)r % 10000) * 0.25f;
            f64[i] = (double)((int32_t)r % 10000) * 0.25;
            u16[i] = (uint16_t)r;
            i32[i] = (int32_t)r;
            u32[i] = (uint32_t)r;
            u64[i] = r;
            marks[i] = (uint8_t)(r & 1u);
            if (i < 1024) { v32[i] = (uint32_t)i; v64[i] = (uint64_t)i; }
        }
        memset(recs, 0x5A, 512u * 24u);
        for (long long i = 0; i < 512; i++) {
            u128[i].lo = next_u64(); u128[i].hi = next_u64();
            i128[i].lo = next_u64(); i128[i].hi = (int64_t)next_u64();
        }

        long long before = oom_hits;
        oom_active = 1;
        ttsort_float32(f32, n); ttsort_float32_down(f32, n);
        ttsort_float64(f64, n); ttsort_float64_down(f64, n);
        ttsort_uint16(u16, n); ttsort_uint16_down(u16, n);
        ttsort_uint128(u128, 512); ttsort_uint128_down(u128, 512);
        ttsort_int128(i128, 512); ttsort_int128_down(i128, 512);
        (void)ttsort_int32_select(i32, n, n / 2);
        (void)ttsort_uint64_median(u64, n);
        (void)ttsort_compact_u32(u32, marks, n);
        (void)ttsort_compact_u64(u64, marks, n);
        (void)ttsort_compact_bytes(recs, marks, 512, 24u);
        ttsort_kv_i32_u32(i32, v32, 1024);
        ttsort_kv_u64_u64(u64, v64, 1024);
        oom_active = 0;
        assert_no_alloc(before, "zero-heap sort or primitive unexpectedly called malloc");

        free(i128); free(u128); free(recs); free(marks);
        free(v64); free(u64); free(v32); free(u32); free(i32); free(u16); free(f64); free(f32);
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

        oom_active = 1; ttsort_int32_topk(a32, n1, k, o32); oom_active = 0;
        if (memcmp(o32, r32_1, (size_t)k * sizeof(int32_t)) != 0) fail("i32 topk n1 OOM");

        oom_active = 1; ttsort_int32_topk(a32, n2, k, o32); oom_active = 0;
        if (memcmp(o32, r32_2, (size_t)k * sizeof(int32_t)) != 0) fail("i32 topk n2 OOM");

        oom_active = 1; ttsort_float32_topk(f32, n1, k, of32); oom_active = 0;
        if (memcmp(of32, rf32_1, (size_t)k * sizeof(float)) != 0) fail("f32 topk n1 OOM");

        oom_active = 1; ttsort_float32_topk(f32, n2, k, of32); oom_active = 0;
        if (memcmp(of32, rf32_2, (size_t)k * sizeof(float)) != 0) fail("f32 topk n2 OOM");

        oom_active = 1; ttsort_int64_topk(a64, n2, k, o64); oom_active = 0;
        if (memcmp(o64, r64_2, (size_t)k * sizeof(int64_t)) != 0) fail("i64 topk n2 OOM");

        oom_active = 1; ttsort_portable_int32_topk(a32, n1, k, o32); oom_active = 0;
        if (memcmp(o32, r32_1, (size_t)k * sizeof(int32_t)) != 0) fail("portable i32 topk n1 OOM");

        oom_active = 1; ttsort_portable_int32_topk(a32, n2, k, o32); oom_active = 0;
        if (memcmp(o32, r32_2, (size_t)k * sizeof(int32_t)) != 0) fail("portable i32 topk n2 OOM");
#ifdef TTSORT_ENABLE_SSE42
        if (strcmp(ttsort_backend_name(), "avx2") == 0 || strcmp(ttsort_backend_name(), "avx512") == 0) {
            oom_active = 1; ttsort_sse42_int32_topk(a32, n1, k, o32); oom_active = 0;
            if (memcmp(o32, r32_1, (size_t)k * sizeof(int32_t)) != 0) fail("sse42 i32 topk n1 OOM");

            oom_active = 1; ttsort_sse42_int32_topk(a32, n2, k, o32); oom_active = 0;
            if (memcmp(o32, r32_2, (size_t)k * sizeof(int32_t)) != 0) fail("sse42 i32 topk n2 OOM");

            oom_active = 1; ttsort_sse42_int64_topk(a64, n2, k, o64); oom_active = 0;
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

        oom_active = 1; ttsort_topk_kv_i32_u32(i32, v32, n, k, oi32, ov32, 0, NULL, 0u); oom_active = 0;
        if (memcmp(oi32, ri32, (size_t)k * sizeof(int32_t)) != 0) fail("topk_kv_i32_u32 keys OOM");
        for (long long j = 0; j < k; j++) ov32_as64[j] = (uint64_t)ov32[j];
        check_perm_i32(i32, ri32, ov32_as64, n, k, "topk_kv_i32_u32 payloads OOM");

        oom_active = 1; ttsort_topk_kv_u64_u64(u64, v64, n, k, ou64, ov64, 0, NULL, 0u); oom_active = 0;
        if (memcmp(ou64, ru64, (size_t)k * sizeof(uint64_t)) != 0) fail("topk_kv_u64_u64 keys OOM");
        check_perm_u64(u64, ru64, ov64, n, k, "topk_kv_u64_u64 payloads OOM");

        oom_active = 1; ttsort_argtopk_i32(i32, n, k, ov64, 0, NULL, 0u); oom_active = 0;
        check_perm_i32(i32, ri32, ov64, n, k, "argtopk_i32 OOM");

        oom_active = 1; ttsort_argtopk_u64(u64, n, k, ov64, 0, NULL, 0u); oom_active = 0;
        check_perm_u64(u64, ru64, ov64, n, k, "argtopk_u64 OOM");

        oom_active = 1; ttsort_argsort_i32(i32, n, ov64, 0, NULL, 0u); oom_active = 0;
        check_perm_i32(i32, ri32, ov64, n, n, "argsort_i32 OOM");

        oom_active = 1; ttsort_argsort_u64(u64, n, ov64, 0, NULL, 0u); oom_active = 0;
        check_perm_u64(u64, ru64, ov64, n, n, "argsort_u64 OOM");

        oom_active = 1; ttsort_portable_topk_kv_i32_u32(i32, v32, n, k, oi32, ov32, 0, NULL, 0u); oom_active = 0;
        if (memcmp(oi32, ri32, (size_t)k * sizeof(int32_t)) != 0) fail("portable topk_kv keys OOM");
        for (long long j = 0; j < k; j++) ov32_as64[j] = (uint64_t)ov32[j];
        check_perm_i32(i32, ri32, ov32_as64, n, k, "portable topk_kv payloads OOM");

        oom_active = 1; ttsort_portable_argsort_i32(i32, n, ov64, 0, NULL, 0u); oom_active = 0;
        check_perm_i32(i32, ri32, ov64, n, n, "portable argsort OOM");

        oom_active = 1; ttsort_portable_topk_kv_u64_u64(u64, v64, n, k, ou64, ov64, 0, NULL, 0u); oom_active = 0;
        if (memcmp(ou64, ru64, (size_t)k * sizeof(uint64_t)) != 0) fail("portable topk_kv_u64 keys OOM");
        check_perm_u64(u64, ru64, ov64, n, k, "portable topk_kv_u64 payloads OOM");

        oom_active = 1; ttsort_portable_argtopk_u64(u64, n, k, ov64, 0, NULL, 0u); oom_active = 0;
        check_perm_u64(u64, ru64, ov64, n, k, "portable argtopk_u64 OOM");

        oom_active = 1; ttsort_portable_argsort_u64(u64, n, ov64, 0, NULL, 0u); oom_active = 0;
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
        oom_active = 1; ttsort_portable_topk_kv_f32_u64(pf32, v64, n, k, opf32, ov64, 0, NULL, 0u); oom_active = 0;
        if (memcmp(opf32, rpf32, (size_t)k * sizeof(float)) != 0) fail("portable topk_kv_f32_u64 OOM");
        check_perm_f32(pf32, rpf32, ov64, n, k, 0, "portable topk_kv_f32_u64 payloads OOM");
        oom_active = 1; ttsort_portable_topk_kv_f64_u64(pf64, v64, n, k, opf64, ov64, 0, NULL, 0u); oom_active = 0;
        if (memcmp(opf64, rpf64, (size_t)k * sizeof(double)) != 0) fail("portable topk_kv_f64_u64 OOM");
        check_perm_f64(pf64, rpf64, ov64, n, k, 0, "portable topk_kv_f64_u64 payloads OOM");

        oom_active = 1; ttsort_portable_topk_kv_f32_u32(pf32, v32, n, k, opf32, ov32, 1, NULL, 0u); oom_active = 0;
        for (long long j = 0; j < k; j++) {
            if (memcmp(&opf32[j], &rpf32[n - 1 - j], sizeof(float)) != 0) fail("portable topk_kv_f32_u32 keys OOM");
            ov32_as64[j] = (uint64_t)ov32[j];
        }
        check_perm_f32(pf32, rpf32, ov32_as64, n, k, 1, "portable topk_kv_f32_u32 payloads OOM");

        oom_active = 1; ttsort_portable_argtopk_i32(i32, n, k, ov64, 0, NULL, 0u); oom_active = 0;
        check_perm_i32(i32, ri32, ov64, n, k, "portable argtopk_i32 OOM");

        oom_active = 1; ttsort_portable_argtopk_f64(pf64, n, k, ov64, 1, NULL, 0u); oom_active = 0;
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

    /* 4. Full zero-malloc caller-scratch sweep across all 17 scratch APIs at L2 sizes (k/n >= 4096). */
    {
        const long long k = 4096;
        const long long ns[3] = { 4096, 4500, 9000 };
        const long long nmax = 9000;

        int32_t  *ki32 = (int32_t  *)xmalloc((size_t)nmax * sizeof *ki32, "setup scratch0");
        int32_t  *ri32 = (int32_t  *)xmalloc((size_t)nmax * sizeof *ri32, "setup scratch0");
        uint32_t *ku32 = (uint32_t *)xmalloc((size_t)nmax * sizeof *ku32, "setup scratch0");
        uint32_t *ru32 = (uint32_t *)xmalloc((size_t)nmax * sizeof *ru32, "setup scratch0");
        float    *kf32 = (float    *)xmalloc((size_t)nmax * sizeof *kf32, "setup scratch0");
        float    *rf32 = (float    *)xmalloc((size_t)nmax * sizeof *rf32, "setup scratch0");
        int64_t  *ki64 = (int64_t  *)xmalloc((size_t)nmax * sizeof *ki64, "setup scratch0");
        int64_t  *ri64 = (int64_t  *)xmalloc((size_t)nmax * sizeof *ri64, "setup scratch0");
        uint64_t *ku64 = (uint64_t *)xmalloc((size_t)nmax * sizeof *ku64, "setup scratch0");
        uint64_t *ru64 = (uint64_t *)xmalloc((size_t)nmax * sizeof *ru64, "setup scratch0");
        double   *kf64 = (double   *)xmalloc((size_t)nmax * sizeof *kf64, "setup scratch0");
        double   *rf64 = (double   *)xmalloc((size_t)nmax * sizeof *rf64, "setup scratch0");
        uint32_t *v32  = (uint32_t *)xmalloc((size_t)nmax * sizeof *v32,  "setup scratch0");
        uint64_t *v64  = (uint64_t *)xmalloc((size_t)nmax * sizeof *v64,  "setup scratch0");

        int32_t  *oi32 = (int32_t  *)xmalloc((size_t)k * sizeof *oi32, "setup scratch0");
        float    *of32 = (float    *)xmalloc((size_t)k * sizeof *of32, "setup scratch0");
        uint64_t *ou64 = (uint64_t *)xmalloc((size_t)k * sizeof *ou64, "setup scratch0");
        double   *of64 = (double   *)xmalloc((size_t)k * sizeof *of64, "setup scratch0");
        uint32_t *ov32 = (uint32_t *)xmalloc((size_t)k * sizeof *ov32, "setup scratch0");
        uint64_t *ov64 = (uint64_t *)xmalloc((size_t)k * sizeof *ov64, "setup scratch0");
        uint64_t *idx  = (uint64_t *)xmalloc((size_t)nmax * sizeof *idx, "setup scratch0");

        size_t sc32_b = ttsort_topk_scratch_bytes(k, TTSORT_TOPK_KV_32_32_ELEM_BYTES);
        size_t sc64_b = ttsort_topk_scratch_bytes(k, TTSORT_TOPK_KV_64_ELEM_BYTES);
        size_t as32_b = ttsort_argsort_scratch_bytes(4500, sizeof(int32_t));
        size_t as64_b = ttsort_argsort_scratch_bytes(4500, sizeof(int64_t));
        size_t sc_cap = sc64_b > sc32_b ? sc64_b : sc32_b;
        if (as64_b > sc_cap) sc_cap = as64_b;
        void *sc = xmalloc(sc_cap, "setup scratch0");

        for (long long i = 0; i < nmax; i++) {
            uint64_t r = next_u64();
            ki32[i] = (int32_t)r;
            ku32[i] = (uint32_t)(r >> 16);
            kf32[i] = (float)((int32_t)r % 10000) * 0.25f;
            ki64[i] = (int64_t)r;
            ku64[i] = r ^ 0x5a5a5a5a5a5a5a5aULL;
            kf64[i] = (double)((int32_t)r % 10000) * 0.125;
            v32[i]  = (uint32_t)i;
            v64[i]  = (uint64_t)i;
        }

        for (int t = 0; t < 3; t++) {
            long long n = ns[t];
            memcpy(ri32, ki32, (size_t)n * sizeof *ri32); ttsort_int32(ri32, n);
            memcpy(ru32, ku32, (size_t)n * sizeof *ru32); ttsort_uint32(ru32, n);
            memcpy(rf32, kf32, (size_t)n * sizeof *rf32); ttsort_float32(rf32, n);
            memcpy(ri64, ki64, (size_t)n * sizeof *ri64); ttsort_int64(ri64, n);
            memcpy(ru64, ku64, (size_t)n * sizeof *ru64); ttsort_uint64(ru64, n);
            memcpy(rf64, kf64, (size_t)n * sizeof *rf64); ttsort_float64(rf64, n);

            long long before;

            /* All 5 topk_kv_* */
            before = oom_hits; oom_active = 1;
            ttsort_topk_kv_i32_u32(ki32, v32, n, k, oi32, ov32, 0, sc, sc32_b);
            oom_active = 0;
            if (oom_hits != before) fail("topk_kv_i32_u32 allocated despite caller scratch");
            if (memcmp(oi32, ri32, (size_t)k * sizeof *oi32) != 0) fail("topk_kv_i32_u32 scratch keys");
            for (long long j = 0; j < k; j++) idx[j] = (uint64_t)ov32[j];
            check_perm_i32(ki32, ri32, idx, n, k, "topk_kv_i32_u32 scratch payloads");

            before = oom_hits; oom_active = 1;
            ttsort_topk_kv_f32_u32(kf32, v32, n, k, of32, ov32, 1, sc, sc32_b);
            oom_active = 0;
            if (oom_hits != before) fail("topk_kv_f32_u32 allocated despite caller scratch");
            for (long long j = 0; j < k; j++) {
                if (memcmp(&of32[j], &rf32[n - 1 - j], sizeof(float)) != 0) fail("topk_kv_f32_u32 scratch keys");
                idx[j] = (uint64_t)ov32[j];
            }
            check_perm_f32(kf32, rf32, idx, n, k, 1, "topk_kv_f32_u32 scratch payloads");

            before = oom_hits; oom_active = 1;
            ttsort_topk_kv_f32_u64(kf32, v64, n, k, of32, ov64, 0, sc, sc64_b);
            oom_active = 0;
            if (oom_hits != before) fail("topk_kv_f32_u64 allocated despite caller scratch");
            if (memcmp(of32, rf32, (size_t)k * sizeof *of32) != 0) fail("topk_kv_f32_u64 scratch keys");
            check_perm_f32(kf32, rf32, ov64, n, k, 0, "topk_kv_f32_u64 scratch payloads");

            before = oom_hits; oom_active = 1;
            ttsort_topk_kv_u64_u64(ku64, v64, n, k, ou64, ov64, 0, sc, sc64_b);
            oom_active = 0;
            if (oom_hits != before) fail("topk_kv_u64_u64 allocated despite caller scratch");
            if (memcmp(ou64, ru64, (size_t)k * sizeof *ou64) != 0) fail("topk_kv_u64_u64 scratch keys");
            check_perm_u64(ku64, ru64, ov64, n, k, "topk_kv_u64_u64 scratch payloads");

            before = oom_hits; oom_active = 1;
            ttsort_topk_kv_f64_u64(kf64, v64, n, k, of64, ov64, 1, sc, sc64_b);
            oom_active = 0;
            if (oom_hits != before) fail("topk_kv_f64_u64 allocated despite caller scratch");
            for (long long j = 0; j < k; j++)
                if (memcmp(&of64[j], &rf64[n - 1 - j], sizeof(double)) != 0) fail("topk_kv_f64_u64 scratch keys");
            check_perm_f64(kf64, rf64, ov64, n, k, 1, "topk_kv_f64_u64 scratch payloads");

            /* All 6 argtopk_* */
            before = oom_hits; oom_active = 1;
            ttsort_argtopk_i32(ki32, n, k, idx, 0, sc, sc64_b);
            oom_active = 0;
            if (oom_hits != before) fail("argtopk_i32 allocated despite caller scratch");
            check_perm_i32(ki32, ri32, idx, n, k, "argtopk_i32 scratch");

            before = oom_hits; oom_active = 1;
            ttsort_argtopk_u32(ku32, n, k, idx, 0, sc, sc64_b);
            oom_active = 0;
            if (oom_hits != before) fail("argtopk_u32 allocated despite caller scratch");
            check_perm_u32(ku32, ru32, idx, n, k, "argtopk_u32 scratch");

            before = oom_hits; oom_active = 1;
            ttsort_argtopk_f32(kf32, n, k, idx, 1, sc, sc64_b);
            oom_active = 0;
            if (oom_hits != before) fail("argtopk_f32 allocated despite caller scratch");
            check_perm_f32(kf32, rf32, idx, n, k, 1, "argtopk_f32 scratch");

            before = oom_hits; oom_active = 1;
            ttsort_argtopk_i64(ki64, n, k, idx, 0, sc, sc64_b);
            oom_active = 0;
            if (oom_hits != before) fail("argtopk_i64 allocated despite caller scratch");
            check_perm_i64(ki64, ri64, idx, n, k, "argtopk_i64 scratch");

            before = oom_hits; oom_active = 1;
            ttsort_argtopk_u64(ku64, n, k, idx, 0, sc, sc64_b);
            oom_active = 0;
            if (oom_hits != before) fail("argtopk_u64 allocated despite caller scratch");
            check_perm_u64(ku64, ru64, idx, n, k, "argtopk_u64 scratch");

            before = oom_hits; oom_active = 1;
            ttsort_argtopk_f64(kf64, n, k, idx, 0, sc, sc64_b);
            oom_active = 0;
            if (oom_hits != before) fail("argtopk_f64 allocated despite caller scratch");
            check_perm_f64(kf64, rf64, idx, n, k, 0, "argtopk_f64 scratch");

            /* All 6 argsort_* at n = 4096 (pow2) and n = 4500 (non-pow2) */
            if (t < 2) {
                before = oom_hits; oom_active = 1;
                ttsort_argsort_i32(ki32, n, idx, 0, sc, as32_b);
                oom_active = 0;
                if (oom_hits != before) fail("argsort_i32 allocated despite caller scratch");
                check_perm_i32(ki32, ri32, idx, n, n, "argsort_i32 scratch");

                before = oom_hits; oom_active = 1;
                ttsort_argsort_u32(ku32, n, idx, 0, sc, as32_b);
                oom_active = 0;
                if (oom_hits != before) fail("argsort_u32 allocated despite caller scratch");
                check_perm_u32(ku32, ru32, idx, n, n, "argsort_u32 scratch");

                before = oom_hits; oom_active = 1;
                ttsort_argsort_f32(kf32, n, idx, 1, sc, as32_b);
                oom_active = 0;
                if (oom_hits != before) fail("argsort_f32 allocated despite caller scratch");
                check_perm_f32(kf32, rf32, idx, n, n, 1, "argsort_f32 scratch");

                before = oom_hits; oom_active = 1;
                ttsort_argsort_i64(ki64, n, idx, 0, sc, as64_b);
                oom_active = 0;
                if (oom_hits != before) fail("argsort_i64 allocated despite caller scratch");
                check_perm_i64(ki64, ri64, idx, n, n, "argsort_i64 scratch");

                before = oom_hits; oom_active = 1;
                ttsort_argsort_u64(ku64, n, idx, 0, sc, as64_b);
                oom_active = 0;
                if (oom_hits != before) fail("argsort_u64 allocated despite caller scratch");
                check_perm_u64(ku64, ru64, idx, n, n, "argsort_u64 scratch");

                before = oom_hits; oom_active = 1;
                ttsort_argsort_f64(kf64, n, idx, 0, sc, as64_b);
                oom_active = 0;
                if (oom_hits != before) fail("argsort_f64 allocated despite caller scratch");
                check_perm_f64(kf64, rf64, idx, n, n, 0, "argsort_f64 scratch");
            }

#ifdef TTSORT_ENABLE_SSE42
            /* Direct SSE4.2 sweep on AVX2/AVX-512 hosts to exercise ttsort_vec128.inc L2 path. */
            before = oom_hits; oom_active = 1;
            ttsort_sse42_topk_kv_i32_u32(ki32, v32, n, k, oi32, ov32, 0, sc, sc32_b);
            oom_active = 0;
            if (oom_hits != before) fail("sse42 topk_kv_i32_u32 allocated despite caller scratch");
            if (memcmp(oi32, ri32, (size_t)k * sizeof *oi32) != 0) fail("sse42 topk_kv_i32_u32 scratch keys");
            for (long long j = 0; j < k; j++) idx[j] = (uint64_t)ov32[j];
            check_perm_i32(ki32, ri32, idx, n, k, "sse42 topk_kv_i32_u32 scratch payloads");

            before = oom_hits; oom_active = 1;
            ttsort_sse42_topk_kv_f32_u32(kf32, v32, n, k, of32, ov32, 0, sc, sc32_b);
            oom_active = 0;
            if (oom_hits != before) fail("sse42 topk_kv_f32_u32 allocated despite caller scratch");
            if (memcmp(of32, rf32, (size_t)k * sizeof *of32) != 0) fail("sse42 topk_kv_f32_u32 scratch keys");

            before = oom_hits; oom_active = 1;
            ttsort_sse42_argtopk_i32(ki32, n, k, idx, 0, sc, sc64_b);
            oom_active = 0;
            if (oom_hits != before) fail("sse42 argtopk_i32 allocated despite caller scratch");
            check_perm_i32(ki32, ri32, idx, n, k, "sse42 argtopk_i32 scratch");

            if (t == 0) {
                before = oom_hits; oom_active = 1;
                ttsort_sse42_argsort_i32(ki32, n, idx, 0, sc, as32_b);
                oom_active = 0;
                if (oom_hits != before) fail("sse42 argsort_i32 allocated despite caller scratch");
                check_perm_i32(ki32, ri32, idx, n, n, "sse42 argsort_i32 scratch");
            }
#endif
            if (t == 0) {
                before = oom_hits; oom_active = 1;
                ttsort_portable_topk_kv_i32_u32(ki32, v32, n, k, oi32, ov32, 0, sc, sc32_b);
                oom_active = 0;
                if (oom_hits != before) fail("portable topk_kv_i32_u32 allocated despite caller scratch");
                if (memcmp(oi32, ri32, (size_t)k * sizeof *oi32) != 0) fail("portable topk_kv_i32_u32 scratch keys");

                before = oom_hits; oom_active = 1;
                ttsort_portable_argtopk_i32(ki32, n, k, idx, 0, sc, sc64_b);
                oom_active = 0;
                if (oom_hits != before) fail("portable argtopk_i32 allocated despite caller scratch");
                check_perm_i32(ki32, ri32, idx, n, k, "portable argtopk_i32 scratch");

                before = oom_hits; oom_active = 1;
                ttsort_portable_argsort_i32(ki32, n, idx, 0, sc, as32_b);
                oom_active = 0;
                if (oom_hits != before) fail("portable argsort_i32 allocated despite caller scratch");
                check_perm_i32(ki32, ri32, idx, n, n, "portable argsort_i32 scratch");
            }
        }

        free(sc); free(idx); free(ov64); free(ov32);
        free(of64); free(ou64); free(of32); free(oi32);
        free(v64); free(v32);
        free(rf64); free(kf64); free(ru64); free(ku64);
        free(ri64); free(ki64); free(rf32); free(kf32);
        free(ru32); free(ku32); free(ri32); free(ki32);
    }

    /* Large int16 sorts (power-of-two + smooth 3*2^k) must never call malloc on any backend. */
    {
        const long long n = 32768;
        int16_t *a = (int16_t *)xmalloc((size_t)n * sizeof *a, "setup sort16");
        int16_t *ref = (int16_t *)xmalloc((size_t)n * sizeof *ref, "setup sort16");
        for (long long i = 0; i < n; i++) a[i] = ref[i] = (int16_t)next_u64();
        ttsort_int16(ref, n);

        long long before = oom_hits;
        oom_active = 1;
        ttsort_int16(a, n);
        oom_active = 0;
        if (memcmp(a, ref, (size_t)n * sizeof *a) != 0) fail("int16 sort OOM mismatch");
        if (oom_hits != before) fail("int16 sort unexpectedly called malloc");

        before = oom_hits;
        oom_active = 1;
        ttsort_int16_down(a, n);
        oom_active = 0;
        for (long long i = 0; i < n; i++)
            if (a[i] != ref[n - 1 - i]) fail("int16_down OOM mismatch");
        if (oom_hits != before) fail("int16_down unexpectedly called malloc");

        const long long n3x = 24576;
        for (long long i = 0; i < n3x; i++) a[i] = ref[i] = (int16_t)next_u64();
        ttsort_int16(ref, n3x);
        before = oom_hits;
        oom_active = 1;
        ttsort_int16(a, n3x);
        oom_active = 0;
        if (memcmp(a, ref, (size_t)n3x * sizeof *a) != 0) fail("int16 smooth sort OOM mismatch");
        if (oom_hits != before) fail("int16 smooth sort unexpectedly called malloc");
        free(a); free(ref);
    }
    if (oom_hits <= self_test_hits) fail("OOM suite never exercised any optional-heap fallback");
}

int main(void) {
    check_oom_suite();
    printf("PASS [OOM]: %lld injected malloc failures cleanly survived [%s]\n",
           oom_hits, ttsort_backend_name());
    return 0;
}
