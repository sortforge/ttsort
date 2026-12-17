# AGENTS.md

`ttsort` is a standalone, zero-dependency C99, `no_std` Rust, and Zig library for constant-time SIMD sorting, selection, and compaction (AVX-512, AVX2, SSE4.2, ARM SVE, ARM64 NEON, RISC-V RVV 1.0, WebAssembly SIMD128, portable C99) with Lean 4 proofs and compiled-binary verification.

## For Integrators

- **Threat model:** Element values, keys, values, and compaction marks are secret (no secret-dependent branches, memory addresses, divisions, or masked loads). Array length `n`, selection count `k`, record width `elem_bytes`, type, direction, and runtime-dispatched ISA are public. Internal temporaries and caller scratch buffers are zeroed before returning.
- **Semantics:** Floats follow IEEE 754 `totalOrder` (`-NaN < -Inf < -0.0 < +0.0 < +Inf < +NaN`). Non-overlapping pointer arguments (`keys`/`vals`, `x`/`out`, `buf`/`marks`, `scratch`) are required (`TTSORT_RESTRICT`).
- **C / C++ integration:** Include `include/ttsort.h` and link `libttsort.a` or CMake target `ttsort::ttsort` (`BUILD_SHARED_LIBS=ON` supported). Compile with `-O2`/`-O3` and `-fno-strict-aliasing`. If you enable cross-TU LTO or custom flags, run `make audit` on your resulting binary to confirm no secret-dependent branches were introduced.
- **Heap-free / enclave / RTOS builds:** Define `-DTTSORT_NO_MALLOC -DTTSORT_MAX_STACK_BYTES=4096` for zero heap symbols and bounded per-frame stack usage (`<= 6 KiB`). Pass caller scratch sized via `ttsort_topk_scratch_bytes(k, elem_bytes)` for `topk_kv`/`argtopk` when `k > 32` and `ttsort_argsort_scratch_bytes(n, elem_bytes)` for `argsort` to avoid `O(n*k)` / `O(n^2)` in-place fallbacks.
- **Rust integration:** `no_std`, zero runtime dependencies, MSRV 1.75 (`edition = "2021"`). Disable the default `alloc` feature (`default-features = false`) for `TTSORT_NO_MALLOC` builds.
- **eBACS / SUPERCOP:** Run `./scripts/export_supercop.sh` to export standalone `crypto_sort` implementations.

## Architecture

- `include/ttsort.h`: Public C99 ABI (every exported symbol marked `TTSORT_API`).
- `src/ttsort_dispatch.c`: Atomic runtime CPU dispatch (`avx512`, `avx2`, `sse42`, `sve`, `neon`, `rvv`, `wasm128`, `portable`) and public entry points.
- `src/ttsort_{avx512,avx2,sse42,sve,neon,rvv,wasm128,portable}.c`: ISA backends instantiating shared templates (`ttsort_vec128.inc`, `ttsort_avx2_i64.inc`, `ttsort_avx2_i16.inc`, `ttsort_avx512_i16.inc`, `ttsort_vla.inc`, `ttsort_vla_core.inc`, `ttsort_pub_sort.inc`, `ttsort_vpm.inc`, `ttsort_merge.inc`, `ttsort_topk.inc`, `ttsort_topk_vec.inc`, `ttsort_select.inc`, `ttsort_compact.inc`, `ttsort_kv.inc`, `ttsort_16.inc`, `ttsort_128.inc`).
- `src/ttsort_internal.h`: Internal ABI declarations (`TTSORT_INTERNAL`), `ttsort_secure_zero`, and volatile `ttsort_optblocker_{32,64}` barriers.
- `rust/`: Safe `no_std` crate (`lib.rs`, `ffi.rs`, `traits.rs`, `tests.rs`, `build.rs`).
- `build.zig`, `build.zig.zon`, `zig/ttsort.zig`: Zig package building `libttsort.a` and exposing a zero-overhead Zig module.
- `proofs/`: Standalone core Lean 4 proofs and binary-verification plan emitter (`EmitBinaryPlans.lean`).
- `tests/`: Correctness + asserting `dudect` (`test_ttsort.c`), `PROT_NONE` guard-page OOB (`test_oob.c`), deterministic OOM fault injection (`test_oom.c`), and Valgrind CT taint (`test_ct_valgrind.c`).
- `bench/`: Local (`bench_ttsort.c`), interleaved A/B (`bench_ab.c`), SUPERCOP 2026 (`bench_supercop.c`), and `sort-research-rs` harnesses.

## Scripts

- `./scripts/check.sh`: Full verification (hygiene, `.inc` macro leaks, strict C99/C++17 headers, `.dynsym` export check, CT binary audit, `dudect` `|t| < 4.5`, `PROT_NONE` OOB, `no_alloc` 0 heap / `<= 6 KiB` stack, Valgrind CT taint, ASan+UBSan, Rust `fmt`/`clippy::pedantic`/`rustdoc`/`no_std`/`cargo package`). Pass `--fast` to skip ASan/docs.
- `./scripts/check.sh --lean`: All of the above plus `proofs/` `lake build` and `scripts/check_lean_axioms.py`.
- `make verif`: `angr` `unroll` -> Z3-checked `minmax` -> Lean 4 (`emit_plans`) translation validation on `build/ttsort_avx2.o` and `build/ttsort_avx512.o`.
- `./bench/bench.sh [<ref>|--supercop|--srr|--all]`: Local throughput, single-process interleaved A/B vs `<ref>`, or public head-to-head suites cached under `build/bench-cache/`.

## Invariants

- **Scope:** Constant-time sorting, selection, and compaction only. Do not add RNGs, ciphers, or unproved/rejection-sampled primitives. Every public primitive must be constant-time, Valgrind-taint clean, and Lean 4 proved.
- **C99 & ABI:** Strict C99 (`-Wpedantic -Wshadow`), zero leaked macros in `src/*.inc`, zero secret branches or forbidden instructions (`vpblendvb`, `vpmaskmov*`, `div`), zero silent OOM failures, and clean `TTSORT_NO_MALLOC` / `TTSORT_MAX_STACK_BYTES=4096` builds. Mark public exports `TTSORT_API` and internal cross-TU helpers `TTSORT_INTERNAL` (`scripts/check_hygiene.py` enforces exact `.dynsym` match against `include/ttsort.h`).
- **Rust:** Keep `no_std`, zero runtime deps, MSRV 1.75 (`edition = "2021"`), `cargo package` clean, and zero `clippy::pedantic` / `rustdoc` warnings.
- **Lean 4:** Prove every new sorting, merging, streaming, selection, or compaction kernel in pure core Lean 4 (zero `sorry`, zero `native_decide`, standard axioms only). Keep hand-written `.lean` files `<= 350` lines (generated `*Cert.lean` exempt) and factor heavy `decide +kernel` checks into `*Cert.lean`; `scripts/check_lean_axioms.py` automatically audits every declaration across all `lakefile.toml` roots.
- **Benchmarks:** Never merge a SIMD, algorithmic, or code-size refactor without verifying no regression via `./bench/bench.sh <base>` across affected sizes and `k` values; drop anything that regresses.
- **Docs & hygiene:** Keep `README.md`, `CHANGELOG.md`, `SECURITY.md`, headers, and code comments terse and engineer-facing. No marketing adjectives, no internal kernel names in user-facing prose, no LaTeX math, no backticks in README prose, and never commit machine/CPU names, local environment details, or external generator banners. Keep `bench/README.md` strictly to the 3-level hierarchy (`## Suite` -> `### Arch (unit)` -> `#### benchmark`) with one plain number per cell.

## Known Pitfalls

- **Clang `cmov` on scalar masks:** Expressions like `0 - (v >> 63)`, `-(int64_t)(a < b)`, or `!!mark` lower to `cmov`/`cmovs` under Clang and fail Valgrind CT taint. Guard scalar mask generation with `ttsort_optblocker_{32,64}` and test under both GCC and Clang (`make test-ct`).
- **Compiler-hoisted `dudect` setup skew:** Data-dependent branches in `dudect` input setup (`cls ? rand() : 0`) can split into `memset` vs loop and create false `|t| > 4.5` cache artifacts. Initialize classes branchlessly (`rand() & mask`).
- **Secret zeroization speed:** Byte-by-byte volatile loops regress large-array sorts (~20%). Use `ttsort_secure_zero` (`__builtin_memset` + compiler memory barrier on GCC/Clang, volatile byte loop on MSVC) and A/B benchmark after touching allocation paths.
- **Code-size cleanups regressing hot loops:** Unifying conditional XOR loads into unconditional `vpxor` or adding `noinline` to hot merge helpers silently regressed AVX2 `topk` by 11-27%. Always A/B benchmark refactors, not just new optimizations.
