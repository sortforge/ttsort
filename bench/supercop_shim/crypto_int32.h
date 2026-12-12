#ifndef CRYPTO_INT32_H
#define CRYPTO_INT32_H
#include <stdint.h>
typedef int32_t crypto_int32;
static inline int32_t crypto_int32_min(int32_t a, int32_t b) { return a < b ? a : b; }
static inline int32_t crypto_int32_max(int32_t a, int32_t b) { return a > b ? a : b; }
static inline void crypto_int32_minmax(int32_t *a, int32_t *b) {
    int32_t x = *a, y = *b, ab = y ^ x, c = y - x;
    c ^= ab & (c ^ y);
    c >>= 31;
    c &= ab;
    *a = x ^ c;
    *b = y ^ c;
}
#define int32_MINMAX(a, b) crypto_int32_minmax(&(a), &(b))
#endif
