# Security Policy

## Threat Model

ttsort sorts, selects, and compacts numeric arrays without branching on data or indexing memory by data.

- Secret: all array elements, keys, payloads, byte records, and compaction marks. Internal temporaries and caller scratch buffers are zeroed before returning. Vector registers that the compiler spills to the stack are not covered: sorts, argsorts, top-k calls, and selections can leave some of these below the stack pointer.
- Public: array length n, selection count k, record width elem_bytes, element type, sort direction, and the ISA chosen at runtime.

## Verification

Every CI run verifies the library at the algorithm, binary, and runtime levels.

- Lean 4 proofs and standard-axiom checks cover all algorithms. See [Proofs](proofs/README.md).
- Symbolic execution checks compiled ELF binaries against the Lean proofs across AVX-512, AVX2, SSE4.2, ARM64 NEON, and portable C99.
- Valgrind taint tracking and per-ISA disassembly audits run under GCC and Clang across -O3, -O2, -Os, LTO, and allocation-free builds.
- Timing tests with dudect, guard-page OOB tests, OOM fault injection, coverage gates, and sanitizers run on every commit.

ttsort has not undergone an independent third-party audit.

## Build Notes

- Build with -O2, -O3, or -Os and -fno-strict-aliasing. The repository build files set these flags by default.
- If you use custom flags or an untested compiler, run make audit on your binary to check for secret-dependent branches.
- For kernels, enclaves, and embedded targets, define TTSORT_NO_MALLOC and TTSORT_MAX_STACK_BYTES=4096. In Rust, disable the default alloc feature. Both remove heap calls and keep per-frame stack usage at or below 6 KiB.

## Reporting a Vulnerability

Report suspected timing leaks, out-of-bounds bugs, or proof mismatches privately through GitHub Security Advisories on sortforge/ttsort.
