# Changelog

## 0.1.0 - 2026-12-12

- Constant-time SIMD backends for AVX-512, AVX2, ARM64 NEON, and portable C99 with runtime CPU dispatch (Linux, macOS, Windows/MSVC).
- Full ascending and descending sorts for `int16`, `uint16`, `int32`, `uint32`, `float32`, `int64`, `uint64`, `float64`, `int128`, and `uint128`.
- Constant-time `topk`, `topk_largest`, `select`, `median` (16/32/64-bit), key-value sorts (`kv_*`, `kv_*_down`, `topk_kv_*`), fused `argtopk`, read-only `argsort`, and compaction (`compact_*`).
- Zero-dependency `no_std` Rust crate (`alloc` optional) and `TTSORT_NO_MALLOC` / bounded-stack (`<= 6 KiB`) C99 mode.
- Standalone Lean 4 proofs (`proofs/`), compiled-binary verification (`make verif`), Valgrind taint tests (`make test-ct`), asserting `dudect`, and disassembly audits (`make audit`).
- eBACS / SUPERCOP 2026 exporter (`scripts/export_supercop.sh`) and public benchmark suite (`make bench-supercop`, `make bench-srr`).
