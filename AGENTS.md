# AGENTS.md

`ttsort` is a zero-dependency C99, `no_std` Rust, and Zig library for constant-time SIMD sorting, selection, and compaction across AVX-512, AVX2, SSE4.2, ARM SVE, ARM64 NEON, RISC-V RVV 1.0, WebAssembly SIMD128, and portable C99.

## Integration

- Threat model, build flags, and `TTSORT_NO_MALLOC` / `TTSORT_MAX_STACK_BYTES=4096` guidance live in [SECURITY.md](SECURITY.md).
- Public C99 ABI, IEEE 754 `totalOrder` rules, non-aliasing requirements, and scratch sizing live in [include/ttsort.h](include/ttsort.h).
- Rust crate is `no_std` with zero runtime dependencies and MSRV 1.75 (`edition = "2021"`). Disable the default `alloc` feature for heap-free builds.
- Run `./scripts/export_supercop.sh` to export standalone eBACS / SUPERCOP `crypto_sort` implementations.

## Layout

- `include/ttsort.h`: Public C99 ABI (`TTSORT_API`).
- `src/ttsort_dispatch.c`: Runtime CPU dispatch and public entry points.
- `src/ttsort_{avx512,avx2,sse42,sve,neon,rvv,wasm128,portable}.c`: ISA backends instantiating shared templates (`src/ttsort_*.inc`).
- `src/ttsort_internal.h`: Internal ABI declarations (`TTSORT_INTERNAL`), `ttsort_secure_zero`, and `ttsort_optblocker_{32,64}`.
- `rust/`: Safe `no_std` crate (`lib.rs`, `ffi.rs`, `traits.rs`, `tests.rs`, `build.rs`).
- `build.zig`, `build.zig.zon`, `zig/ttsort.zig`: Zig package and module.
- `proofs/`: Standalone core Lean 4 proofs and binary plan emitter (`EmitBinaryPlans.lean`).
- `tests/`: Correctness + `dudect` (`test_ttsort.c`), `PROT_NONE` OOB (`test_oob.c`), OOM injection (`test_oom.c`), and Valgrind CT taint (`test_ct_valgrind.c`).
- `bench/`: Local (`bench_ttsort.c`), interleaved A/B (`bench_ab.c`), SUPERCOP (`bench_supercop.c`), and `sort-research-rs` harnesses.

## Scripts

- `./scripts/check.sh`: Full local verification (hygiene, strict C99/C++17 headers, `.dynsym` exports, CT audit, perf gates, `dudect`, OOB, `no_alloc`, ASan+UBSan, OOM, coverage, Rust). Pass `--fast` to skip ASan/docs, or `--lean` to add `proofs/` `lake build` and axiom checks.
- `make verif`: `angr` + Z3 + Lean 4 (`emit_plans`) binary verification across all five compiled ELF backends (`avx512`, `avx2`, `sse42`, `neon`, `portable`).
- `./bench/bench.sh [<ref>|--supercop|--srr|--all]`: Local throughput, single-process interleaved A/B vs `<ref>`, or third-party suites cached in `build/bench-cache/`.

## Invariants

- **Scope:** Constant-time sorting, selection, and compaction only. Every public primitive must be constant-time, Valgrind-taint clean, and Lean 4 proved.
- **C99 & ABI:** Strict C99 (`-Wpedantic -Wshadow`), zero leaked macros in `src/*.inc`, zero secret branches or disallowed instructions (`vpblendvb`, `vpmaskmov*`, `div`), zero silent OOM failures, and clean `TTSORT_NO_MALLOC` / `TTSORT_MAX_STACK_BYTES=4096` builds. Export only `TTSORT_API` symbols (`scripts/check_hygiene.py` checks `.dynsym` against `include/ttsort.h`).
- **Rust:** Keep `no_std`, zero runtime deps, MSRV 1.75, `cargo package` clean, and zero `clippy::pedantic` or `rustdoc` warnings.
- **Lean 4:** Prove every new kernel in pure core Lean 4 (zero `sorry`, zero `native_decide`, standard axioms only). Keep hand-written `.lean` files `<= 350` lines (generated `*Cert.lean` exempt) and move heavy `decide +kernel` checks into `*Cert.lean`.
- **Benchmarks:** Verify SIMD, algorithmic, and refactor changes with `./bench/bench.sh <base>` across affected sizes and `k` values; drop regressions.
- **Docs & prose:** Keep `README.md`, `CHANGELOG.md`, `SECURITY.md`, headers, and code comments terse and matter-of-fact. No hype adjectives, no internal kernel names in user-facing prose, no LaTeX math, no backticks or em-dashes in `README.md`, and no local machine names or external generator banners outside the hardware table in `bench/README.md`. Keep `bench/README.md` to the 3-level hierarchy (`## Suite` -> `### Arch (unit)` -> `#### benchmark`) with one plain number per cell.

## Known Pitfalls

- **Clang `cmov` on scalar masks:** Expressions like `0 - (v >> 63)`, `-(int64_t)(a < b)`, or `!!mark` lower to `cmov` under Clang and fail Valgrind taint. Guard scalar masks with `ttsort_optblocker_{32,64}` and test under both GCC and Clang (`make test-ct`).
- **Compiler-hoisted `dudect` setup skew:** Data-dependent branches in `dudect` setup (`cls ? rand() : 0`) split into `memset` vs loop and cause false `|t| > 4.5` failures. Initialize classes branchlessly (`rand() & mask`).
- **Secret zeroization speed:** Byte-by-byte volatile loops regress large sorts (~20%). Use `ttsort_secure_zero` (`__builtin_memset` + memory barrier on GCC/Clang, volatile loop on MSVC).
- **Code-size cleanups regressing hot loops:** Unifying conditional XOR loads or adding `noinline` to hot merge helpers has regressed AVX2 `topk` by 11-27%. Always A/B benchmark refactors.
