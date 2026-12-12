#ifndef CRYPTO_SORT_H
#define CRYPTO_SORT_H
#include <stdint.h>
#define CRYPTO_NAMESPACE(s) sc_ns_##s
#ifdef __cplusplus
extern "C" {
#endif
void crypto_sort(void *array, long long n);
#ifdef __cplusplus
}
#endif
#endif
