# Changelog

## 0.2.0 - 2026-12-16

- feat: add SSE4.2, SVE, RVV 1.0, and WASM SIMD128 backends
- feat: add Zig package with full C API parity
- feat: add direct cpuid/xgetbv, SVE VL, and RVV runtime dispatch
- feat: extend Rust Backend enum and tighten no_std bindings
- perf: add recursive ORCompact and spill-free 4-bit select
- perf: optimize AVX2 int64, AVX-512 L2 merge, and 128-bit kernels
- perf: add 128-bit SVE/NEON hybrid dispatch and unit-stride VLA transpose
- fix: eliminate AVX-512 secret spills and masked key-value ops
- test: add OOM fault injection, coverage gates, and Z3 binary proofs
- ci: enforce x86-64 CT allowlist, perf gates, and benchmark parity
- build: harden CMake 0.x packaging and upgrade SUPERCOP exports
- build: bump shared-library SONAME from 0 to 0.2
- docs: refresh 7-platform benchmark results and charts

## 0.1.0 - 2026-12-12

- Constant-time SIMD backends for AVX-512, AVX2, ARM64 NEON, and portable C99 with runtime CPU dispatch (Linux, macOS, Windows/MSVC).
- Full ascending and descending sorts for `int16`, `uint16`, `int32`, `uint32`, `float32`, `int64`, `uint64`, `float64`, `int128`, and `uint128`.
- Constant-time `topk`, `topk_largest`, `select`, `median` (16/32/64-bit), key-value sorts (`kv_*`, `kv_*_down`, `topk_kv_*`), fused `argtopk`, read-only `argsort`, and compaction (`compact_*`).
- Zero-dependency `no_std` Rust crate (`alloc` optional) and `TTSORT_NO_MALLOC` / bounded-stack (`<= 6 KiB`) C99 mode.
- Standalone Lean 4 proofs (`proofs/`), compiled-binary verification (`make verif`), Valgrind taint tests (`make test-ct`), asserting `dudect`, and disassembly audits (`make audit`).
- eBACS / SUPERCOP 2026 exporter (`scripts/export_supercop.sh`) and public benchmark suite (`make bench-supercop`, `make bench-srr`).
