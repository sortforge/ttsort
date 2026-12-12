# Proofs & Binary Verification

Standalone Lean 4 proofs (`proofs/lean-toolchain`, zero external dependencies) and compiled-binary verification (`scripts/verify_binary_angr.py`).

## Scope

- **Algorithms (all sizes, Lean 4):** sorting, periodic/vertical merge, streaming top-k, compaction, bit-sliced selection, 16-bit and 128-bit sorts, and sign/float/descending/`argtopk` reductions. Zero `sorry`, zero `native_decide`, standard axioms only (`scripts/check_lean_axioms.py`).
- **Compiled machine code (fixed sizes, `angr` + Z3 -> Lean):** extracts comparator DAGs from all four compiled ELF backends and proves exact equivalence against Lean-emitted plans (with Z3-proved sign/IEEE-754 `totalOrder` bijections and 0-1 SAT miters):
  - `build/ttsort_avx2.o`: `int32` (N = 16, 64, 761, 1024), `int64` (N = 16, 64, 128), `uint32`/`float32`/`uint64`/`float64` (N = 64), descending `uint32`/`float32`/`float64` (N = 16), `int16`/`uint16` (N = 16, 32).
  - `build/ttsort_avx512.o`: `int32` (N = 64..1024, 761), `int64` (N = 8..512), `uint32`/`float32` asc/desc (N = 256), `uint64` (N = 64 XOR, N = 128 native), `float64` asc/desc (N = 64), `int16`/`uint16` (N = 32).
  - `build/ttsort_neon.o`: `int32` (N = 256, 512, 1024), `int64` (N = 64, 128), `uint32`/`float32` asc/desc (N = 256), `uint64`/`float64` asc/desc (N = 64), `int16`/`uint16` (N = 16, 32).
  - `build/ttsort_portable.o`: `int16`/`uint16`, `int32`/`uint32`/`float32`, `int64`/`uint64`/`float64`, descending `int32`/`int64` (N = 16).
- **Symbolic constant-time (fixed sizes, `angr`):** 0 branch forks, 0 path constraints, and 0 secret-dependent memory addresses across all four backends for `int128`/`uint128`, `topk` (plus pure min/max DAG check on SIMD backends), `kv`, `topk_kv`, `argtopk`, `argsort`, `select`, and `compact`.

## Limits

Sizes beyond the concrete targets above, compiler/flag builds outside the verified ELF objects, and output equivalence for 128-bit/`kv`/`argtopk`/`argsort`/`select`/`compact` binaries (symbolically CT-checked rather than DAG-matched to Lean). Those paths are still proved in Lean 4 and checked in CI with Valgrind taint tracking and disassembly audits (GCC and Clang across `-O3`, `-O2`, `-Os`, `-flto`, and `TTSORT_NO_MALLOC`), `dudect` (`|t| < 4.5`), `PROT_NONE` guard-page OOB tests, and ASan/UBSan.

## Trust Base

- **Algorithmic proofs:** Lean 4 kernel and standard axioms (`propext`, `Classical.choice`, `Quot.sound`).
- **Binary checks:** Lean 4 kernel, `angr`/PyVEX, Z3, and `scripts/verify_binary_angr.py`.

## Modules

| Root | Proves |
|---|---|
| `PeriodicMerge` | Periodic merge networks for powers of two |
| `VerticalTransposeSort` | Vertical SIMD transpose-and-sort soundness |
| `VpmSort` | Arbitrary-N vertical periodic merge sort and kernel certificates |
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
