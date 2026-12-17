# AGENTS.md

ttsort is a zero-dependency C99, no_std Rust, and Zig library for constant-time SIMD sorting, selection, and compaction. It supports AVX-512, AVX2, SSE4.2, ARM SVE, ARM64 NEON, RISC-V RVV 1.0, WebAssembly SIMD128, and portable C99.

## Integration

- See SECURITY.md for the threat model, compiler flags, and allocation-free build macros.
- See include/ttsort.h for the C99 ABI, IEEE 754 totalOrder rules, non-aliasing rules, and scratch sizing.
- The Rust crate is no_std with zero runtime dependencies and MSRV 1.75. Disable the default alloc feature for heap-free builds.
- Run scripts/export_supercop.sh to export standalone eBACS / SUPERCOP crypto_sort implementations.

## Layout

- include/ttsort.h: public C99 ABI. Every exported symbol uses TTSORT_API.
- src/ttsort_dispatch.c: runtime CPU dispatch and public entry points.
- src/ttsort_*.c and src/ttsort_*.inc: ISA backends and shared SIMD templates.
- src/ttsort_internal.h: internal cross-TU declarations, ttsort_secure_zero, and optblocker barriers.
- rust/: safe no_std Rust crate.
- build.zig, build.zig.zon, zig/ttsort.zig: Zig package and module.
- proofs/: standalone Lean 4 proofs and the binary plan emitter.
- tests/: correctness, dudect, guard-page OOB, OOM fault injection, and Valgrind CT taint tests.
- bench/: local, interleaved A/B, SUPERCOP, and sort-research-rs benchmark harnesses.

## Scripts

- scripts/check.sh runs the full local check suite. Pass --fast to skip ASan and docs, or --lean to run lake build and the axiom check.
- make verif runs angr, Z3, and Lean 4 binary verification across all five ELF backends: avx512, avx2, sse42, neon, and portable.
- bench/bench.sh runs local benchmarks, interleaved A/B comparisons against a git ref, or third-party suites cached under build/bench-cache.

## Invariants

- Scope: constant-time sorting, selection, and compaction only. Every public primitive must be constant-time, Valgrind-taint clean, and proved in Lean 4.
- C99 and ABI: compile cleanly under strict C99 with -Wpedantic and -Wshadow. Leave zero leaked macros in src/*.inc, zero secret branches, zero disallowed instructions, and zero silent OOM failures. Keep TTSORT_NO_MALLOC and TTSORT_MAX_STACK_BYTES=4096 working, and export only symbols declared in include/ttsort.h.
- Rust: keep no_std, zero runtime dependencies, MSRV 1.75, clean cargo package, and zero clippy::pedantic or rustdoc warnings.
- Lean 4: prove every new kernel in core Lean 4 with zero sorry, zero native_decide, and standard axioms only. Keep hand-written .lean files at or below 350 lines and place heavy decide +kernel checks in *Cert.lean files.
- Benchmarks: run bench/bench.sh against the base branch for every SIMD, algorithmic, or refactor change. Drop any change that regresses.
- Prose: match the matter-of-fact tone of README.md across all docs, headers, and comments. Avoid hype adjectives, internal kernel names in user-facing text, LaTeX math, backticks in prose, and parenthetical piles. Keep bench/README.md to its 3-level heading hierarchy with one plain number per cell.

## Known Pitfalls

- Clang cmov on scalar masks: expressions such as 0 - (v >> 63) or !!mark can lower to cmov under Clang and fail Valgrind taint. Guard scalar masks with ttsort_optblocker_32 or ttsort_optblocker_64 and test under both GCC and Clang.
- Skewed dudect setup: data-dependent branches in dudect input setup can split into memset vs a loop and cause false timing failures. Initialize test classes branchlessly.
- Slow zeroization: byte-by-byte volatile loops regress large sorts by about 20%. Use ttsort_secure_zero.
- Regressions from code-size cleanups: unifying conditional XOR loads or adding noinline to hot merge helpers has regressed AVX2 topk by 11-27%. Always A/B benchmark refactors.
