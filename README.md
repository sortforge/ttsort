# ttsort

[![crates.io](https://img.shields.io/crates/v/ttsort?style=flat&color=1f6feb)](https://crates.io/crates/ttsort)
[![docs.rs](https://img.shields.io/docsrs/ttsort?style=flat)](https://docs.rs/ttsort)
[![C99 + Rust no_std](https://img.shields.io/badge/C99%20%2B%20Rust-no__std-1f6feb?style=flat)](rust/)
[![Lean 4](https://img.shields.io/badge/lean-4-4c566a?style=flat)](proofs/)
[![CI](https://github.com/sortforge/ttsort/actions/workflows/ci.yml/badge.svg)](https://github.com/sortforge/ttsort/actions/workflows/ci.yml)

[Website](https://sortforge.github.io/ttsort/) | [Benchmarks](bench/) | [C API](include/ttsort.h) | [Rust](rust/) | [Zig](zig/) | [Proofs](proofs/) | [Security](SECURITY.md) | [SortForge](https://sortforge.github.io/)

ttsort is a library for sorting, selecting, and compacting numeric arrays in constant time. It ships as zero-dependency C99 with no_std Rust and Zig bindings. It dispatches at runtime across x86-64 (AVX-512, AVX2, SSE4.2), ARM64 (SVE, NEON), RISC-V (RVV 1.0), WebAssembly SIMD128, and portable C99.

## Benchmarks

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/supercop-dark.svg">
  <img alt="ttsort vs eBACS/SUPERCOP 2026 across AVX-512 and AVX2" src="assets/supercop-light.svg" width="100%">
</picture>

All numbers are single-process interleaved medians against [eBACS / SUPERCOP 2026](https://bench.cr.yp.to/supercop.html) and [sort-research-rs](https://github.com/Voultapher/sort-research-rs).

On 32- and 64-bit integer sorts, ttsort matches or beats djbsort across AVX-512, AVX2, and ARM64 NEON, with native SIMD VPM-Sort kernels for 16-bit integers as well. On random inputs, it also beats non-constant-time Google vqsort and Intel x86-simd-sort up to 4K-16K elements. Past 16K-64K elements, single-threaded O(n log^2 n) networks fall behind data-dependent quicksort and radix sorts. [Full results and methodology](bench/).

## Scope

ttsort is built for cryptographic code and other workloads where array contents cannot leak through timing or memory access patterns. It also fits general numeric sorting up to 64K elements where predictable worst-case latency matters.

- Provides sort, argsort, key-value sort, top-k, argtopk, key-value top-k, select, median, and compaction.
- Handles int{16,32,64,128}, uint{16,32,64,128}, and float{32,64} types.
- Requires in-RAM arrays and non-aliasing pointers. Does not support arbitrary structs and custom comparators.
- Supports allocation-free builds with bounded stack usage for kernels, enclaves, and embedded targets.

## Usage

```c
#include "ttsort.h"

ttsort_int32(data, n);
ttsort_int32_topk(data, n, k, out);
```

```rust
ttsort::sort(&mut xs);
ttsort::topk(&xs, &mut out);
```

```zig
const ttsort = @import("ttsort");

ttsort.sort(i32, xs);
const top = ttsort.topk(i32, xs, out);
```

## Verification

ttsort is verified at both the algorithm and binary levels.

- Every algorithm is specified in [Lean 4](proofs/) and formally verified for all inputs.
- Compiled machine code is symbolically executed to prove the emitted instructions match the Lean proofs.
- Secret-dependent branches and timing leaks are tested with Valgrind taint tracking, dudect, and disassembly audits.
- Out-of-bounds accesses and undefined behavior are tested with hardware guard pages around buffers and compiler sanitizers.

ttsort has not undergone an independent third-party audit.
