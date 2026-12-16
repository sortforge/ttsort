#ifndef CRYPTO_INT16_H
#define CRYPTO_INT16_H
#include <stdint.h>
typedef int16_t crypto_int16;
static inline int16_t crypto_int16_min(int16_t a, int16_t b) { return a < b ? a : b; }
static inline int16_t crypto_int16_max(int16_t a, int16_t b) { return a > b ? a : b; }
static inline void crypto_int16_minmax(int16_t *a, int16_t *b) {
    int32_t x = *a, y = *b, ab = y ^ x, c = y - x;
    c ^= ab & (c ^ y);
    c >>= 31;
    c &= ab;
    *a = (int16_t)(x ^ c);
    *b = (int16_t)(y ^ c);
}
#define int16_MINMAX(a, b) crypto_int16_minmax(&(a), &(b))
#endif
