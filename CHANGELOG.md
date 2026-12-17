# Changelog

## 0.2.0 - 2026-12-16

- Added SSE4.2, ARM64 SVE, RISC-V RVV 1.0, and WebAssembly SIMD128 backends with runtime CPU dispatch.
- Added Zig package with C API parity and extended the Rust `Backend` enum.
- Added recursive ORCompact, 4-bit bit-sliced selection, and 128-bit SVE/NEON hybrid dispatch.
- Optimized AVX2 `int64`, AVX-512 L2 merge, and 128-bit sorting kernels.
- Fixed AVX-512 secret stack spills and masked key-value memory operations.
- Added OOM fault injection, coverage gates, x86-64 constant-time disassembly allowlist, static spill gates, and Z3 binary proofs.
- Updated CMake packaging, SUPERCOP exports, and 7-platform benchmark results. Bumped shared-library SONAME from 0 to 0.2.

## 0.1.0 - 2026-12-12

- Constant-time SIMD backends for AVX-512, AVX2, ARM64 NEON, and portable C99 with runtime CPU dispatch (Linux, macOS, Windows/MSVC).
- Full ascending and descending sorts for `int16`, `uint16`, `int32`, `uint32`, `float32`, `int64`, `uint64`, `float64`, `int128`, and `uint128`.
- Constant-time `topk`, `topk_largest`, `select`, `median` (16/32/64-bit), key-value sorts (`kv_*`, `kv_*_down`, `topk_kv_*`), fused `argtopk`, read-only `argsort`, and compaction (`compact_*`).
- Zero-dependency `no_std` Rust crate (`alloc` optional) and `TTSORT_NO_MALLOC` / bounded-stack (`<= 6 KiB`) C99 mode.
- Standalone Lean 4 proofs (`proofs/`), compiled-binary verification (`make verif`), Valgrind taint tests (`make test-ct`), `PROT_NONE` guard-page OOB checks (`make test-oob`), and asserting `dudect` tests.
