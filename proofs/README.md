# Proofs and Binary Verification

All algorithmic proofs live in standalone Lean 4 with no external dependencies. Compiled binaries are checked against those proofs by scripts/verify_binary_angr.py.

## Scope

- Algorithms: sorting, periodic and vertical merge, streaming top-k, compaction, bit-sliced selection, 16-bit and 128-bit sorts, and sign, float, descending, and argtopk reductions. Proofs cover all input sizes with no sorry, no native_decide, and standard axioms only.
- Binary to Lean: symbolic execution with angr and Z3 extracts comparator DAGs from all five compiled ELF backends and matches them against Lean-emitted plans. Sign and IEEE-754 totalOrder bijections are proved in Z3, and extracted DAGs are cross-checked on the host CPU.
- Functional Z3 checks: compiled code across all five backends is proved equivalent to its specification for compact_u32 and compact_u64 at N=8, int128 and uint128 at N=2, kv_i32_u32 and kv_u64_u64 at N=2, and int16_select at N=2 for all 16-bit inputs.
- Constant time and zeroization: symbolic execution checks zero branch forks, zero secret memory addresses, and full scratch and stack-temp zeroing across all five backends for int128, uint128, topk, kv, topk_kv, argtopk, argsort, select, and compact.

## Verified Binary Targets

| Backend | Targets checked against Lean 4 and Z3 |
| --- | --- |
| ttsort_sse42.o | int32 at 256, 512, 1024; int64 at 64, 128; uint32 and float32 at 256; uint64 and float64 at 64; topk int32 and int64 at N=64, k=8 |
| ttsort_avx2.o | int32 at 16, 64, 761, 768, 1024; int64 at 16, 64, 128; uint32 at 64, 768; float32, uint64, float64 at 64; int16 and uint16 at 16, 32; topk int32 at N=64 and int64 at N=128, k=8 |
| ttsort_avx512.o | int32 at 64..1024 and 761; int64 at 8..512; uint32 and float32 at 256; uint64 at 64 and 128; float64 at 64; int16 and uint16 at 32; topk int32 and int64 at N=64, k=8 |
| ttsort_neon.o | int32 at 256, 512, 1024; int64 at 64, 128; uint32 and float32 at 256; uint64 and float64 at 64; int16 and uint16 at 16, 32; topk int32 and int64 at N=64, k=8 |
| ttsort_portable.o | int16, uint16, int32, uint32, float32, int64, uint64, float64 at 16; topk int32 and int64 at N=32, k=8 |

## Limits

Binary equivalence covers only the fixed sizes and compiled ELF objects listed above. Larger sizes, other compiler flags, and multi-element binaries for kv, argtopk, argsort, and compact_bytes are not proved end-to-end. Those paths remain proved at the algorithm level in Lean 4 and tested in CI. See [Security](../SECURITY.md).

## Trust Base

- Algorithmic proofs: Lean 4 kernel and standard axioms propext, Classical.choice, and Quot.sound.
- Binary checks: Lean 4 kernel, angr, PyVEX, Z3, and scripts/verify_binary_angr.py.

## Modules

| Root | Proves |
| --- | --- |
| PeriodicMerge | Periodic merge networks for powers of two |
| VerticalTransposeSort | Vertical SIMD transpose-and-sort soundness |
| VpmSort | Arbitrary-N vertical periodic merge sort, VLA transpose, and kernel certificates |
| TopK | Streaming top-k networks, padding, and XOR domain transforms |
| ORCompact | Oblivious tight compaction stability and tightness |
| SelectBitSlice | Constant-time 2-bit and 4-bit bit-sliced selection |
| Int16Sort | 16-bit signed and unsigned bitonic sort and XOR maps |
| Int128Sort | 128-bit lexicographical comparator networks and XOR maps |
| ApiSymmetry | Sign, float, and descending transforms, KV inversion, and argtopk |
| BinaryVerif | Comparator-DAG plans emitted by emit_plans for make verif |

## Reproducing

```bash
cd proofs && lake build
python3 scripts/check_lean_axioms.py
make verif
```
