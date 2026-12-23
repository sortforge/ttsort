# Changelog

## Unreleased

- Sped up selection and compaction. Selection counts ranks with carry-save adders, and compaction moves wider blocks per step.
- Selection clears the stack area where its kernels spill registers. This lowers what is left on the stack but does not remove all of it.
- Added a portable build to the test and coverage targets.
- Sped up key-value sorts, argsort, and top-k. Key-value sorts merge whole columns of registers at once, and top-k folds wider blocks.
- 32-bit argsort sorts packed key and index words inside the output array and needs no scratch or allocation for n up to 2^32.
- Key-value sorts and key-value top-k clear the stack area where their kernels spill registers.
- Added a sanitizer run of the whole suite with stack limits below 4096 bytes.
- Rebuilt the AVX-512 sorts for 32- and 64-bit integers around merge rounds that reuse one shuffle for two compare steps. Odd sizes and sizes between powers of two gain the most.

## 0.3.1 - 2026-12-21

- fix(avx512): remove heap allocations from 16-, 32-, and 64-bit sorts
- test: add strict C99 compile-matrix and SUPERCOP zero-heap gates
- test: harden OOM, OOB, and 10-type contract test coverage

## 0.3.0 - 2026-12-19

- Added native 16-bit VPM-Sort kernels across AVX-512BW, AVX2, ARM64 NEON, SSE4.2, and WebAssembly SIMD128, with zeroized scratch and low-stack fallback.
- Added smooth 3*2^k VPM-Sort kernels across x86-64 and 128-bit SIMD backends, speeding up non-power-of-two sizes such as 761, 768, and 1,536 elements.
- Added native unsigned 32-bit and 64-bit sort engines for AVX-512, AVX2, and ARM64 NEON, plus fused sign-bit XOR uint64 sorts on AVX2, SSE4.2, and WebAssembly SIMD128.
- Formalized VPM-Sort period-4 cleanup template optimality and retiming carry optimality in pure-core Lean 4, extended binary verification to the 761- and 768-element smooth AVX2 circuits, and added 151 AArch64 NEON static spill gates.
- Extended SUPERCOP exports and end-to-end cross-arch CI to cover uint32 and 128-bit int16, and refreshed AVX-512, ARM64, and WebAssembly SIMD128 benchmarks and charts. Bumped the shared-library SONAME from 0.2 to 0.3.

## 0.2.0 - 2026-12-16

- Added SSE4.2, ARM64 SVE, RISC-V RVV 1.0, and WebAssembly SIMD128 backends with runtime CPU dispatch.
- Added Zig bindings with full C API parity and expanded the Rust Backend enum.
- Added recursive compaction, 4-bit bit-sliced selection, and 128-bit SVE/NEON hybrid dispatch.
- Sped up AVX2 int64, AVX-512 L2 merge, and 128-bit sorting kernels.
- Fixed AVX-512 secret stack spills and masked key-value memory operations.
- Added OOM fault injection, coverage gates, an x86-64 constant-time disassembly allowlist, static spill gates, and Z3 binary proofs.
- Updated CMake packaging, SUPERCOP exports, and benchmark results across 7 platforms. Bumped the shared-library SONAME from 0 to 0.2.

## 0.1.0 - 2026-12-12

- Added constant-time SIMD backends for AVX-512, AVX2, ARM64 NEON, and portable C99 with runtime dispatch on Linux, macOS, and Windows.
- Added ascending and descending sorts for int16, uint16, int32, uint32, float32, int64, uint64, float64, int128, and uint128.
- Added constant-time topk, topk_largest, select, median, key-value sorts, topk_kv, argtopk, argsort, and compaction.
- Added a zero-dependency no_std Rust crate and allocation-free C99 builds with stack usage at or below 6 KiB per frame.
- Added standalone Lean 4 proofs, compiled-binary verification, Valgrind taint tests, guard-page OOB tests, and dudect timing checks.
