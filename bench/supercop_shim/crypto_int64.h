#ifndef CRYPTO_INT64_H
#define CRYPTO_INT64_H
#include <stdint.h>
typedef int64_t crypto_int64;
static inline int64_t crypto_int64_min(int64_t a, int64_t b) { return a < b ? a : b; }
static inline int64_t crypto_int64_max(int64_t a, int64_t b) { return a > b ? a : b; }
static inline void crypto_int64_minmax(int64_t *a, int64_t *b) {
    int64_t x = *a, y = *b, ab = y ^ x, c = y - x;
    c ^= ab & (c ^ y);
    c >>= 63;
    c &= ab;
    *a = x ^ c;
    *b = y ^ c;
}
#define int64_MINMAX(a, b) crypto_int64_minmax(&(a), &(b))
#endif
