#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "thirdparty/highway/sort/vqsort.h"
#include "thirdparty/pdqsort/pdqsort.h"

#ifdef HAVE_X86_SIMD_SORT
#include "thirdparty/intel_avx512/avx512-32bit-qsort.hpp"
#include "thirdparty/intel_avx512/avx512-64bit-qsort.hpp"
#endif

extern "C" {
void bench_cpp_std_i32(int32_t *p, size_t n) { std::sort(p, p + n); }
void bench_cpp_std_u64(uint64_t *p, size_t n) { std::sort(p, p + n); }
void bench_cpp_std_f32(float *p, size_t n) { std::sort(p, p + n); }

void bench_cpp_pdq_i32(int32_t *p, size_t n) { pdqsort_branchless(p, p + n); }
void bench_cpp_pdq_u64(uint64_t *p, size_t n) { pdqsort_branchless(p, p + n); }
void bench_cpp_pdq_f32(float *p, size_t n) { pdqsort_branchless(p, p + n); }

void bench_cpp_vqsort_i32(int32_t *p, size_t n) { hwy::Sorter{}(p, n, hwy::SortAscending{}); }
void bench_cpp_vqsort_u64(uint64_t *p, size_t n) { hwy::Sorter{}(p, n, hwy::SortAscending{}); }

#ifdef HAVE_X86_SIMD_SORT
void bench_cpp_x86simd_i32(int32_t *p, size_t n) { avx512_qsort<int32_t>(p, static_cast<int64_t>(n)); }
void bench_cpp_x86simd_u64(uint64_t *p, size_t n) { avx512_qsort<uint64_t>(p, static_cast<int64_t>(n)); }
void bench_cpp_x86simd_f32(float *p, size_t n) { avx512_qsort<float>(p, static_cast<int64_t>(n)); }
#endif
}
