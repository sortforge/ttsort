# Proofs & Binary Verification

Standalone Lean 4 proofs (`proofs/lean-toolchain`, zero external dependencies) and compiled-binary verification (`scripts/verify_binary_angr.py`).

## Scope

- **Algorithms (all sizes, Lean 4):** sorting, periodic/vertical merge, streaming top-k, compaction, bit-sliced selection, 16-bit and 128-bit sorts, and sign/float/descending/`argtopk` reductions. Zero `sorry`, zero `native_decide`, standard axioms only (`scripts/check_lean_axioms.py`).
- **Compiled machine code (fixed sizes, `angr` + Z3 -> Lean):** extracts comparator DAGs from all five compiled ELF backends (`avx2`, `avx512`, `sse42`, `neon`, `portable`), proves exact equivalence against Lean-emitted plans (with Z3-proved sign/IEEE-754 `totalOrder` bijections and 0-1 SAT miters), and differentially cross-checks extracted DAGs against concrete execution of the compiled `.o` binary on the host ISA:
  - `build/ttsort_sse42.o`: `int32` (N = 256, 512, 1024), `int64` (N = 64, 128), `uint32`/`float32` asc/desc (N = 256), `uint64`/`float64` asc/desc (N = 64), `topk` (0-1 SAT miter vs Lean sort: `int32`/`int64` N = 64, k = 8).
  - `build/ttsort_avx2.o`: `int32` (N = 16, 64, 761, 1024), `int64` (N = 16, 64, 128), `uint32`/`float32`/`uint64`/`float64` (N = 64), descending `uint32`/`float32`/`float64` (N = 16), `int16`/`uint16` (N = 16, 32), `topk` (0-1 SAT miter vs Lean sort: `int32` N = 64, `int64` N = 128, k = 8).
  - `build/ttsort_avx512.o`: `int32` (N = 64..1024, 761), `int64` (N = 8..512), `uint32`/`float32` asc/desc (N = 256), `uint64` (N = 64 XOR, N = 128 native), `float64` asc/desc (N = 64), `int16`/`uint16` (N = 32), `topk` (0-1 SAT miter vs Lean sort: `int32`/`int64` N = 64, k = 8).
  - `build/ttsort_neon.o`: `int32` (N = 256, 512, 1024), `int64` (N = 64, 128), `uint32`/`float32` asc/desc (N = 256), `uint64`/`float64` asc/desc (N = 64), `int16`/`uint16` (N = 16, 32), `topk` (0-1 SAT miter vs Lean sort: `int32`/`int64` N = 64, k = 8).
  - `build/ttsort_portable.o`: `int16`/`uint16`, `int32`/`uint32`/`float32`, `int64`/`uint64`/`float64`, descending `int32`/`int64` (N = 16), `topk` (0-1 SAT miter vs Lean sort: `int32`/`int64` N = 32, k = 8).
- **Functional Z3 binary checks (all four backends, `angr` + Z3):** exact output equivalence proved in Z3 on compiled ELF code for `compact_u32`/`compact_u64` (N = 8, arbitrary 8-bit secret marks, exact count + stability + tightness), `int128`/`uint128` (N = 2 exact 128-bit minmax), `kv_i32_u32`/`kv_u64_u64` (N = 2 sorted + pair bijection), and `int16_select` (N = 2, k = 0 and k = 1, unconstrained full 16-bit domain across all 8 passes).
- **Symbolic constant-time & zeroization (fixed sizes, `angr`):** 0 branch forks, 0 path constraints, 0 secret-dependent memory addresses, exact byte-for-byte zero-wipe verification of used caller scratch (0 symbolic bytes and 0 non-zero concrete residue), and stack-spill bounds catching unzeroed stack temp buffers (reporting compiler register-spill residue separately) across all four backends for `int128`/`uint128`, `topk`, `kv`, `topk_kv`, `argtopk`, `argsort`, `select` (including large-N 4-bit `select32_4b`/`select64_4b`), and `compact` (arbitrary 8-bit marks).

## Limits

Sizes beyond the concrete targets above, compiler/flag builds outside the verified ELF objects, and multi-element functional equivalence for `kv`/`argtopk`/`argsort`/`compact_bytes` binaries (symbolically CT-checked and zeroization-checked, with 2-element Z3 proofs for `kv` and `int128`/`uint128`). Those paths are still proved in Lean 4 and checked in CI with strict per-ISA disassembly audits (`scripts/audit_ct_binary.py`), Valgrind taint tracking (GCC and Clang across `-O3`, `-O2`, `-Os`, `-flto`, and `TTSORT_NO_MALLOC`), `dudect` (`|t| < 4.5`), `PROT_NONE` guard-page OOB tests, deterministic OOM fault injection, coverage gates, and ASan/UBSan.

## Trust Base

- **Algorithmic proofs:** Lean 4 kernel and standard axioms (`propext`, `Classical.choice`, `Quot.sound`).
- **Binary checks:** Lean 4 kernel, `angr`/PyVEX, Z3, and `scripts/verify_binary_angr.py`.

## Modules

| Root | Proves |
|---|---|
| `PeriodicMerge` | Periodic merge networks for powers of two |
| `VerticalTransposeSort` | Vertical SIMD transpose-and-sort soundness |
| `VpmSort` | Arbitrary-N vertical periodic merge sort, unit-stride VLA transpose (`VlaTranspose`), and kernel certificates |
| `TopK` | Streaming top-k networks, padding, and XOR domain transforms |
| `ORCompact` | Oblivious tight compaction stability and tightness |
| `SelectBitSlice` | Constant-time 2-bit and 4-bit bit-sliced selection |
| `Int16Sort` | 16-bit signed/unsigned bitonic sort and XOR maps |
| `Int128Sort` | 128-bit lexicographical comparator networks and XOR maps |
| `ApiSymmetry` | Sign/float/descending transforms, KV inversion, and fused `argtopk` |
| `BinaryVerif` | Sound comparator-DAG plans emitted by `emit_plans` for `make verif` |

## Reproducing

```bash
cd proofs && lake build
python3 scripts/check_lean_axioms.py
make verif
```
