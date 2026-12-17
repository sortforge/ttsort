# Changelog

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
