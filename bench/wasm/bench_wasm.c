/* Standalone freestanding WebAssembly module for Node.js/V8 interleaved benchmarking. */
#include "ttsort.h"
#include <stddef.h>
#include <stdint.h>

#ifdef TTSORT_WASM_FREESTANDING
void *memcpy(void *dst, const void *src, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    for (size_t i = 0; i < n; i++) d[i] = s[i];
    return dst;
}

void *memmove(void *dst, const void *src, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    if (d < s) {
        for (size_t i = 0; i < n; i++) d[i] = s[i];
    } else if (d > s) {
        for (size_t i = n; i > 0; i--) d[i - 1] = s[i - 1];
    }
    return dst;
}

void *memset(void *dst, int c, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    for (size_t i = 0; i < n; i++) d[i] = (unsigned char)c;
    return dst;
}
#endif

/* 4 MiB aligned scratch arena shared with JS host (65536 * 8B = 512 KiB max). */
static uint64_t g_arena[524288];

#define WASM_EXPORT(name) __attribute__((export_name(name)))

WASM_EXPORT("arena_ptr")
uint32_t wasm_arena_ptr(void) {
    return (uint32_t)(uintptr_t)g_arena;
}

WASM_EXPORT("is_simd128")
int32_t wasm_is_simd128(void) {
#ifdef TTSORT_ENABLE_WASM128
    return 1;
#else
    return 0;
#endif
}

WASM_EXPORT("sort_i32")
void wasm_sort_i32(int32_t *x, int32_t n) {
    ttsort_int32(x, (long long)n);
}

WASM_EXPORT("sort_i64")
void wasm_sort_i64(int64_t *x, int32_t n) {
    ttsort_int64(x, (long long)n);
}

WASM_EXPORT("sort_f32")
void wasm_sort_f32(float *x, int32_t n) {
    ttsort_float32(x, (long long)n);
}

WASM_EXPORT("topk_i32")
void wasm_topk_i32(const int32_t *x, int32_t n, int32_t k, int32_t *out) {
    ttsort_int32_topk(x, (long long)n, (long long)k, out);
}

WASM_EXPORT("compact_u32")
int32_t wasm_compact_u32(uint32_t *x, const uint8_t *marks, int32_t n) {
    return (int32_t)ttsort_compact_u32(x, marks, (long long)n);
}

WASM_EXPORT("select_i32")
int32_t wasm_select_i32(const int32_t *x, int32_t n, int32_t k) {
    return ttsort_int32_select(x, (long long)n, (long long)k);
}
