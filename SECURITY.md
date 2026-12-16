# Security Policy

## Threat Model

`ttsort` provides data-oblivious sorting, selection, and compaction with respect to element values, keys, payloads, and compaction marks.

- **Secret:** All values in input arrays (`int16`..`int128`, `uint16`..`uint128`, `float32`, `float64`, key-value pairs, byte records) and compaction marks `marks[0..n-1]`. Execution performs no secret-dependent branches, memory addresses, divisions, or masked loads. Internal temporaries and caller scratch buffers are zeroed before returning.
- **Public:** Array length `n`, selection count `k`, record width `elem_bytes`, type, direction, and the ISA selected at runtime dispatch.

## Verification

Every commit in CI runs:
- Standalone Lean 4 proofs (`proofs/`) with standard-axiom audit (`scripts/check_lean_axioms.py`).
- Compiled-binary verification (`make verif` across AVX-512, AVX2, SSE4.2, ARM64 NEON, and portable C99) checking Lean 4 circuit equivalence, Z3 functional proofs, differential hardware execution, symbolic zero-branch CT, and scratch/stack zeroization.
- Valgrind taint tracking (`make test-ct`) and per-ISA disassembly audits (`make audit`, including an x86-64 constant-time mnemonic allowlist) under GCC and Clang across `-O3`, `-O2`, `-Os`, `-O3 -flto`, and `TTSORT_NO_MALLOC` (including ARM64 NEON/SVE, RISC-V RVV, and WebAssembly SIMD128).
- `dudect` Welch t-tests (`|t| < 4.5`), `PROT_NONE` guard-page OOB tests, deterministic OOM fault injection (`make test-oom`), merged coverage gates (`make test-cov`), and ASan/UBSan.

## Build Caveats

- Build with `-O2`, `-O3`, or `-Os` and `-fno-strict-aliasing` (defaults in `Makefile`, `CMakeLists.txt`, `rust/build.rs`, and `build.zig`).
- If you enable custom flags or untested toolchains, run `make audit` on your resulting binary to confirm no secret-dependent branches were introduced.
- For kernels, enclaves, or embedded targets, define `-DTTSORT_NO_MALLOC -DTTSORT_MAX_STACK_BYTES=4096` (or disable the Rust `alloc` feature) for zero heap symbols and bounded per-frame stack usage (`<= 6 KiB`).

## Reporting a Vulnerability

Report suspected timing leaks, out-of-bounds bugs, or proof mismatches privately via GitHub Security Advisories on `sortforge/ttsort`.
