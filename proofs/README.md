# Proofs & Binary Verification

Standalone Lean 4 proofs (`proofs/lean-toolchain`, no external dependencies) and compiled-binary verification (`scripts/verify_binary_angr.py`).

## Scope

- **Algorithms (all sizes, Lean 4):** sorting, periodic and vertical merge, streaming top-k, compaction, bit-sliced selection, 16-bit and 128-bit sorts, and sign/float/descending/`argtopk` reductions. Zero `sorry`, zero `native_decide`, standard axioms only (`scripts/check_lean_axioms.py`).
- **Compiled binaries to Lean 4 (`angr` + Z3):** extracts comparator DAGs from all five compiled ELF backends, checks exact equivalence against Lean-emitted plans (including Z3-proved sign and IEEE-754 `totalOrder` bijections and 0-1 SAT miters), and cross-checks extracted DAGs against execution on the host ISA.
- **Functional Z3 checks:** proves output equivalence directly on compiled ELF code across all five backends for `compact_u32` and `compact_u64` (N = 8, arbitrary 8-bit marks), `int128` and `uint128` (N = 2), `kv_i32_u32` and `kv_u64_u64` (N = 2), and `int16_select` (N = 2, k = 0 and k = 1, full 16-bit domain).
- **Symbolic constant-time and zeroization (`angr`):** checks zero branch forks, zero path constraints, zero secret-dependent memory addresses, caller-scratch zeroing, and stack-temp zeroing across all five backends for `int128`, `uint128`, `topk`, `kv`, `topk_kv`, `argtopk`, `argsort`, `select`, and `compact`.

## Verified Binary Targets

| Backend | Comparator-DAG targets (`angr` -> Lean 4 / Z3) |
| --- | --- |
| `ttsort_sse42.o` | `int32` (256, 512, 1024), `int64` (64, 128), `uint32`/`float32` asc/desc (256), `uint64`/`float64` asc/desc (64), `topk` `int32`/`int64` (N=64, k=8) |
| `ttsort_avx2.o` | `int32` (16, 64, 761, 1024), `int64` (16, 64, 128), `uint32`/`float32`/`uint64`/`float64` (64), desc `uint32`/`float32`/`float64` (16), `int16`/`uint16` (16, 32), `topk` (`int32` N=64, `int64` N=128, k=8) |
| `ttsort_avx512.o` | `int32` (64..1024, 761), `int64` (8..512), `uint32`/`float32` asc/desc (256), `uint64` (64, 128), `float64` asc/desc (64), `int16`/`uint16` (32), `topk` `int32`/`int64` (N=64, k=8) |
| `ttsort_neon.o` | `int32` (256, 512, 1024), `int64` (64, 128), `uint32`/`float32` asc/desc (256), `uint64`/`float64` asc/desc (64), `int16`/`uint16` (16, 32), `topk` `int32`/`int64` (N=64, k=8) |
| `ttsort_portable.o` | `int16`/`uint16`, `int32`/`uint32`/`float32`, `int64`/`uint64`/`float64`, desc `int32`/`int64` (16), `topk` `int32`/`int64` (N=32, k=8) |

## Limits

Binary equivalence covers the concrete sizes and compiled ELF objects above. Larger sizes, other compiler/flag builds, and multi-element functional equivalence for `kv`, `argtopk`, `argsort`, and `compact_bytes` binaries are not symbolically proved end-to-end; those paths remain proved at the algorithm level in Lean 4 and tested in CI as described in [SECURITY.md](../SECURITY.md).

## Trust Base

- **Algorithmic proofs:** Lean 4 kernel and standard axioms (`propext`, `Classical.choice`, `Quot.sound`).
- **Binary checks:** Lean 4 kernel, `angr`/PyVEX, Z3, and `scripts/verify_binary_angr.py`.

## Modules

| Root | Proves |
| --- | --- |
| `PeriodicMerge` | Periodic merge networks for powers of two |
| `VerticalTransposeSort` | Vertical SIMD transpose-and-sort soundness |
| `VpmSort` | Arbitrary-N vertical periodic merge sort, unit-stride VLA transpose, and kernel certificates |
| `TopK` | Streaming top-k networks, padding, and XOR domain transforms |
| `ORCompact` | Oblivious tight compaction stability and tightness |
| `SelectBitSlice` | Constant-time 2-bit and 4-bit bit-sliced selection |
| `Int16Sort` | 16-bit signed/unsigned bitonic sort and XOR maps |
| `Int128Sort` | 128-bit lexicographical comparator networks and XOR maps |
| `ApiSymmetry` | Sign/float/descending transforms, KV inversion, and `argtopk` |
| `BinaryVerif` | Comparator-DAG plans emitted by `emit_plans` for `make verif` |

## Reproducing

```bash
cd proofs && lake build
python3 scripts/check_lean_axioms.py
make verif
```
