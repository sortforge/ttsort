#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

RUN_LEAN=0
RUN_SAN=1
for arg in "$@"; do
    case "$arg" in
        --lean|--all) RUN_LEAN=1 ;;
        --fast)       RUN_SAN=0 ;;
        -h|--help)
            echo "Usage: $0 [--fast] [--lean|--all]"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 2
            ;;
    esac
done

CC="${CC:-cc}"
ARCH="$(uname -m)"
if command -v nproc >/dev/null 2>&1; then
    JOBS="$(nproc)"
else
    JOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
fi

echo "==> [1/5] Repo, doc, ABI, Lean, and .inc macro hygiene"
python3 scripts/check_hygiene.py

echo "==> [2/5] Strict C99 (-Wpedantic -Wshadow) & C99/C++17 header check"
STRICT="-O3 -std=c99 -fno-strict-aliasing -Wall -Wextra -Werror -Wpedantic -Wshadow -Iinclude -Isrc"
case "$ARCH" in
    x86_64|amd64)
        "$CC" $STRICT -DTTSORT_ENABLE_SSE42 -DTTSORT_ENABLE_AVX2 -DTTSORT_ENABLE_AVX512 -fsyntax-only src/ttsort_dispatch.c
        "$CC" $STRICT -msse4.2 -DTTSORT_ENABLE_SSE42 -fsyntax-only src/ttsort_sse42.c
        "$CC" $STRICT -mavx2 -DTTSORT_ENABLE_AVX2 -fsyntax-only src/ttsort_avx2.c
        "$CC" $STRICT -mavx512f -mavx512vl -mavx512dq -mavx512bw -DTTSORT_ENABLE_AVX2 -DTTSORT_ENABLE_AVX512 -fsyntax-only src/ttsort_avx512.c
        ;;
    arm64|aarch64)
        if [ "$(uname -s)" = "Linux" ]; then
            "$CC" $STRICT -DTTSORT_ENABLE_NEON -DTTSORT_ENABLE_SVE -fsyntax-only src/ttsort_dispatch.c
            "$CC" $STRICT -march=armv8-a+sve -DTTSORT_ENABLE_SVE -fsyntax-only src/ttsort_sve.c
        else
            "$CC" $STRICT -DTTSORT_ENABLE_NEON -fsyntax-only src/ttsort_dispatch.c
        fi
        "$CC" $STRICT -DTTSORT_ENABLE_NEON -fsyntax-only src/ttsort_neon.c
        ;;
    riscv64)
        "$CC" $STRICT -DTTSORT_ENABLE_RVV -fsyntax-only src/ttsort_dispatch.c
        "$CC" $STRICT -march=rv64gcv -DTTSORT_ENABLE_RVV -fsyntax-only src/ttsort_rvv.c
        ;;
    *)
        "$CC" $STRICT -fsyntax-only src/ttsort_dispatch.c
        ;;
esac
"$CC" $STRICT -fsyntax-only src/ttsort_portable.c
printf '#include "ttsort.h"\nint main(void){return 0;}\n' \
    | "$CC" -x c -std=c99 -Wall -Wextra -Werror -Wpedantic -Iinclude -fsyntax-only -
if command -v c++ >/dev/null 2>&1; then
    printf '#include "ttsort.h"\nint main(){return 0;}\n' \
        | c++ -x c++ -std=c++17 -Wall -Wextra -Werror -Wpedantic -Iinclude -fsyntax-only -
fi

echo "==> [3/5] Build, tests, asserting dudect, PROT_NONE OOB, no_alloc (<=6KiB stack), CT audit"
if [ "$RUN_SAN" -eq 1 ]; then
    make -j"$JOBS" CC="$CC" all test-san test-noalloc
else
    make -j"$JOBS" CC="$CC" all test-noalloc
fi
if command -v valgrind >/dev/null 2>&1; then
    echo "==> [3b] Valgrind CT taint check"
    make -j"$JOBS" CC="$CC" test-ct
else
    echo "==> [3b] Valgrind not installed locally (enforced in CI)"
fi

if [ "$(uname -s)" = "Linux" ]; then
    echo "==> [3b-oom] Deterministic malloc OOM fault-injection check"
    make -j"$JOBS" CC="$CC" test-oom
    if [ "$RUN_SAN" -eq 1 ] && command -v gcc >/dev/null 2>&1 && command -v gcov >/dev/null 2>&1; then
        echo "==> [3b-cov] Merged function/line/branch coverage gate (normal + noalloc + OOM)"
        python3 scripts/check_coverage.py
    fi
fi
if [ "$(uname -s)" = "Linux" ]; then
    echo "==> [3c] Shared-library symbol visibility check (.dynsym)"
    VIS_SRCS="src/ttsort_dispatch.c src/ttsort_portable.c"
    VIS_FLAGS="-shared -fPIC -O3 -std=c99 -fno-strict-aliasing -fvisibility=hidden -DTTSORT_BUILDING -DTTSORT_SHARED -Iinclude -Isrc"
    case "$ARCH" in
        x86_64|amd64)
            "$CC" $VIS_FLAGS -DTTSORT_ENABLE_SSE42 -DTTSORT_ENABLE_AVX2 -DTTSORT_ENABLE_AVX512 -c src/ttsort_dispatch.c -o build/vis_dispatch.o
            "$CC" $VIS_FLAGS -c src/ttsort_portable.c -o build/vis_portable.o
            "$CC" $VIS_FLAGS -msse4.2 -DTTSORT_ENABLE_SSE42 -c src/ttsort_sse42.c -o build/vis_sse42.o
            "$CC" $VIS_FLAGS -mavx2 -DTTSORT_ENABLE_AVX2 -c src/ttsort_avx2.c -o build/vis_avx2.o
            "$CC" $VIS_FLAGS -mavx512f -mavx512vl -mavx512dq -mavx512bw -DTTSORT_ENABLE_AVX2 -DTTSORT_ENABLE_AVX512 -c src/ttsort_avx512.c -o build/vis_avx512.o
            "$CC" -shared -o build/libttsort_vis.so build/vis_dispatch.o build/vis_portable.o build/vis_sse42.o build/vis_avx2.o build/vis_avx512.o
            ;;
        arm64|aarch64)
            "$CC" $VIS_FLAGS -DTTSORT_ENABLE_NEON -DTTSORT_ENABLE_SVE -c src/ttsort_dispatch.c -o build/vis_dispatch.o
            "$CC" $VIS_FLAGS -c src/ttsort_portable.c -o build/vis_portable.o
            "$CC" $VIS_FLAGS -DTTSORT_ENABLE_NEON -c src/ttsort_neon.c -o build/vis_neon.o
            "$CC" $VIS_FLAGS -march=armv8-a+sve -DTTSORT_ENABLE_SVE -c src/ttsort_sve.c -o build/vis_sve.o
            "$CC" -shared -o build/libttsort_vis.so build/vis_dispatch.o build/vis_portable.o build/vis_neon.o build/vis_sve.o
            ;;
        riscv64)
            "$CC" $VIS_FLAGS -DTTSORT_ENABLE_RVV -c src/ttsort_dispatch.c -o build/vis_dispatch.o
            "$CC" $VIS_FLAGS -c src/ttsort_portable.c -o build/vis_portable.o
            "$CC" $VIS_FLAGS -march=rv64gcv -DTTSORT_ENABLE_RVV -c src/ttsort_rvv.c -o build/vis_rvv.o
            "$CC" -shared -o build/libttsort_vis.so build/vis_dispatch.o build/vis_portable.o build/vis_rvv.o
            ;;
        *)
            "$CC" $VIS_FLAGS -o build/libttsort_vis.so $VIS_SRCS
            ;;
    esac
    python3 scripts/check_hygiene.py --check-so build/libttsort_vis.so
    rm -f build/vis_*.o build/libttsort_vis.so
fi

echo "==> [4/5] Rust no_std crate (fmt, clippy::pedantic, doc, alloc + no_alloc tests, package)"
cargo fmt --check
cargo clippy --release --all-targets -- -D warnings
if [ "$RUN_SAN" -eq 1 ]; then
    RUSTDOCFLAGS="-D warnings" cargo doc --release --no-deps
fi
cargo check --release --lib
cargo check --release --lib --no-default-features
cargo test --release
cargo test --release --no-default-features
cargo package --allow-dirty --no-verify

if [ "$RUN_LEAN" -eq 1 ]; then
    echo "==> [5/5] Lean 4 proofs & axiom gate"
    (
        cd proofs
        lake build
        python3 ../scripts/check_lean_axioms.py
    )
else
    echo "==> [5/5] Lean 4 skipped (pass --lean to verify proofs/)"
fi

echo "ALL CHECKS PASSED."
