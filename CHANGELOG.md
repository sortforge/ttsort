# Changelog

## Unreleased

- Constant-time SIMD backends for x86-64 SSE4.2 (`src/ttsort_sse42.c`), WebAssembly SIMD128 (`src/ttsort_wasm128.c`), vector-length-agnostic ARM SVE (`src/ttsort_sve.c`), and vector-length-agnostic RISC-V RVV 1.0 (`src/ttsort_rvv.c`), unifying ARM64 NEON (`src/ttsort_neon.c`) onto the shared 128-bit template (`src/ttsort_vec128.inc`) with 32-register leaves enabled for NEON and WebAssembly SIMD128, and enabling L1-blocked 4-way periodic merges across both 128-bit and VLA backends.
- Native SIMD auxiliary kernels (`int16`/`uint16`, `int128`/`uint128`, `select`/`median`, `compact`, `kv`/`topk_kv`/`argtopk`/`argsort`) unlocked for x86-64 SSE4.2 and WebAssembly SIMD128, plus vector-length-agnostic `int16`/`uint16` and `select` for ARM SVE and `int16`/`uint16`, `select`, and `compact` for RISC-V RVV 1.0.
- Shared public type-flip and recursive tail-sort driver (`src/ttsort_pub_sort.inc`) across AVX-512, AVX2, 128-bit, and VLA backends, unified 32/64-bit VLA core (`src/ttsort_vla_core.inc`), and SUPERCOP exporter support (`scripts/export_supercop.sh`) for `ttsortsse42`, `ttsortsve` (with runtime power-of-2 VL guard and NEON fallback), and `ttsortrvv` (with runtime power-of-2 VL guard and portable fallback).
- Unit-stride in-place VLA tile transpose (`zip1`/`zip2` + vector cycle permutation, zero scatter/strided stores) and register-resident `2W`/`4W` leaves in `src/ttsort_vla.inc`, verified in Lean 4 (`proofs/VpmSort/VlaTranspose.lean`).
- Deduplicated float top-k drivers in `src/ttsort_topk_vec.inc` (2x instantiation per backend instead of 4x), shared scalar-identical vtable slots via `src/ttsort_dispatch.c` (with ARM SVE delegating auxiliary operations to NEON when enabled), compacted `src/ttsort_kv.inc`, and hardened AVX-512 key-value register barriers against EVEX secret-masked memory loads.
- Runtime CPU dispatch updated for SSE4.2, ARM SVE (with per-thread power-of-2 vector-length guard and NEON fallback), RISC-V RVV 1.0 (`riscv_hwprobe` / `AT_HWCAP`), WebAssembly SIMD128, and direct `cpuid`/`xgetbv` detection on x86-64.
- Disassembly auditor (`scripts/audit_ct_binary.py`) extended for ARM SVE, RISC-V RVV, WebAssembly (`wasm-objdump`), and AVX-512 secret-masked memory operands.
- Zig package (`build.zig`, `build.zig.zon`, `zig/ttsort.zig`) exposing the C static library and a zero-overhead Zig module (`sort`, `sortDesc`, `topk`, `topkLargest`, `select`, `median`, `compact`).

## 0.1.0 - 2026-12-12

- Constant-time SIMD backends for AVX-512, AVX2, ARM64 NEON, and portable C99 with runtime CPU dispatch (Linux, macOS, Windows/MSVC).
- Full ascending and descending sorts for `int16`, `uint16`, `int32`, `uint32`, `float32`, `int64`, `uint64`, `float64`, `int128`, and `uint128`.
- Constant-time `topk`, `topk_largest`, `select`, `median` (16/32/64-bit), key-value sorts (`kv_*`, `kv_*_down`, `topk_kv_*`), fused `argtopk`, read-only `argsort`, and compaction (`compact_*`).
- Zero-dependency `no_std` Rust crate (`alloc` optional) and `TTSORT_NO_MALLOC` / bounded-stack (`<= 6 KiB`) C99 mode.
- Standalone Lean 4 proofs (`proofs/`), compiled-binary verification (`make verif`), Valgrind taint tests (`make test-ct`), asserting `dudect`, and disassembly audits (`make audit`).
- eBACS / SUPERCOP 2026 exporter (`scripts/export_supercop.sh`) and public benchmark suite (`make bench-supercop`, `make bench-srr`).
