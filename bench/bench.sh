#!/usr/bin/env bash
# Benchmark runner:
#   ./bench/bench.sh              local throughput (bench_ttsort.c)
#   ./bench/bench.sh <git-ref>    single-process interleaved A/B vs <git-ref>
#   ./bench/bench.sh --supercop   head-to-head vs eBACS / SUPERCOP 2026
#   ./bench/bench.sh --srr        head-to-head vs sort-research-rs
#   ./bench/bench.sh --all        both public suites
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CC="${CC:-cc}"
CXX="${CXX:-c++}"
ARCH="$(uname -m)"
OS="$(uname -s)"
EXT="so"
DL_LIB=()
[ "$OS" = "Darwin" ] && EXT="dylib"
[ "$OS" = "Linux" ] && DL_LIB=(-ldl)

PIN=()
if command -v taskset >/dev/null 2>&1; then
    PIN=(taskset -c 0)
fi

CACHE="${TTSORT_BENCH_CACHE:-$ROOT/build/bench-cache}"
SUPERCOP_VER="${SUPERCOP_VER:-20261018}"
SUPERCOP_URL="${SUPERCOP_URL:-https://bench.cr.yp.to/supercop/supercop-${SUPERCOP_VER}.tar.xz}"
SRR_URL="${SRR_URL:-https://github.com/Voultapher/sort-research-rs.git}"

has_avx512() {
    case "$ARCH" in
        x86_64|amd64)
            [ -r /proc/cpuinfo ] &&
                grep -qm1 'avx512f' /proc/cpuinfo &&
                grep -qm1 'avx512vl' /proc/cpuinfo &&
                grep -qm1 'avx512dq' /proc/cpuinfo
            return $?
            ;;
    esac
    return 1
}

has_avx2() {
    case "$ARCH" in
        x86_64|amd64)
            [ -r /proc/cpuinfo ] && grep -qm1 'avx2' /proc/cpuinfo
            return $?
            ;;
    esac
    return 1
}

build_shared() {
    local srcdir="$1" outlib="$2" objdir="$3"
    mkdir -p "$objdir"
    local cflags=(-O3 -std=c99 -fno-strict-aliasing -fPIC -I"$srcdir/include" -I"$srcdir/src")
    local objs=()
    case "$ARCH" in
        x86_64|amd64)
            "$CC" "${cflags[@]}" -DTTSORT_ENABLE_AVX2 -DTTSORT_ENABLE_AVX512 -c "$srcdir/src/ttsort_dispatch.c" -o "$objdir/disp.o"
            "$CC" "${cflags[@]}" -mavx2 -DTTSORT_ENABLE_AVX2 -c "$srcdir/src/ttsort_avx2.c" -o "$objdir/avx2.o"
            "$CC" "${cflags[@]}" -mavx512f -mavx512vl -mavx512dq -mavx512bw -DTTSORT_ENABLE_AVX2 -DTTSORT_ENABLE_AVX512 -c "$srcdir/src/ttsort_avx512.c" -o "$objdir/avx512.o"
            objs=("$objdir/disp.o" "$objdir/avx512.o" "$objdir/avx2.o")
            ;;
        arm64|aarch64)
            "$CC" "${cflags[@]}" -DTTSORT_ENABLE_NEON -c "$srcdir/src/ttsort_dispatch.c" -o "$objdir/disp.o"
            "$CC" "${cflags[@]}" -DTTSORT_ENABLE_NEON -c "$srcdir/src/ttsort_neon.c" -o "$objdir/neon.o"
            objs=("$objdir/disp.o" "$objdir/neon.o")
            ;;
        *)
            "$CC" "${cflags[@]}" -c "$srcdir/src/ttsort_dispatch.c" -o "$objdir/disp.o"
            objs=("$objdir/disp.o")
            ;;
    esac
    "$CC" "${cflags[@]}" -c "$srcdir/src/ttsort_portable.c" -o "$objdir/port.o"
    objs+=("$objdir/port.o")
    "$CC" -shared -o "$outlib" "${objs[@]}"
}

run_ab() {
    local base_ref="$1"
    local tmp
    tmp="$(mktemp -d)"
    trap 'rm -rf "$tmp"' EXIT

    mkdir -p "$tmp/base"
    git archive "$base_ref" | tar -x -C "$tmp/base"
    build_shared "$tmp/base" "$tmp/libbase.$EXT" "$tmp/obj_base"
    build_shared "$ROOT"     "$tmp/libhead.$EXT" "$tmp/obj_head"

    "$CC" -O3 -std=c11 "$ROOT/bench/bench_ab.c" "${DL_LIB[@]}" -o "$tmp/bench_ab"
    exec "${PIN[@]}" "$tmp/bench_ab" "$tmp/libbase.$EXT" "$tmp/libhead.$EXT"
}

compile_sc_impl() {
    local prim="$1" name="$2" srcdir="$3" outso="$4" extra_obj="${5:-}"
    [ -d "$srcdir" ] || return 1
    local shim="$ROOT/bench/supercop_shim"
    local objdir="$CACHE/sc_libs/obj_${prim}_${name}"
    mkdir -p "$objdir"
    local objs=() idx=0 f
    shopt -s nullglob
    for f in "$srcdir"/*.c "$srcdir"/*.cc "$srcdir"/*.cpp "$srcdir"/*.S; do
        local obj="$objdir/f${idx}.o"
        idx=$((idx + 1))
        case "$f" in
            *.c)
                "$CC" -O3 -march=native -mtune=native -fwrapv -fPIC \
                    -I"$shim" -I"$srcdir" -c "$f" -o "$obj" 2>/dev/null || return 1
                ;;
            *.cc|*.cpp)
                "$CXX" -O3 -march=native -mtune=native -fwrapv -fPIC \
                    -I"$shim" -I"$srcdir" -c "$f" -o "$obj" 2>/dev/null || return 1
                ;;
            *.S)
                "$CC" -O3 -march=native -mtune=native -fPIC \
                    -I"$shim" -I"$srcdir" -c "$f" -o "$obj" 2>/dev/null || return 1
                ;;
        esac
        objs+=("$obj")
    done
    shopt -u nullglob
    [ "${#objs[@]}" -gt 0 ] || return 1

    local linker=("$CC")
    if ls "$srcdir"/*.cc "$srcdir"/*.cpp >/dev/null 2>&1; then
        linker=("$CXX")
    fi
    if [ -n "$extra_obj" ]; then
        "${linker[@]}" -shared -o "$outso" "${objs[@]}" "$extra_obj" 2>/dev/null || return 1
    else
        "${linker[@]}" -shared -o "$outso" "${objs[@]}" 2>/dev/null || return 1
    fi
}

run_supercop() {
    local sc_root="$CACHE/supercop-${SUPERCOP_VER}"
    local sc_tar="$CACHE/supercop-${SUPERCOP_VER}.tar.xz"
    mkdir -p "$CACHE"

    if [ ! -d "$sc_root/crypto_sort" ]; then
        if [ ! -f "$sc_tar" ]; then
            echo "==> Downloading SUPERCOP ${SUPERCOP_VER}..."
            curl -fsSL "$SUPERCOP_URL" -o "$sc_tar.tmp"
            mv "$sc_tar.tmp" "$sc_tar"
        fi
        tar -xf "$sc_tar" -C "$CACHE" "supercop-${SUPERCOP_VER}/crypto_sort"
    fi

    local tt_sc="$CACHE/ttsort_sc"
    local sodir="$CACHE/sc_libs"
    rm -rf "$sodir"
    mkdir -p "$sodir"
    "$ROOT/scripts/export_supercop.sh" "$tt_sc" >/dev/null

    "$CC" -O3 -std=c11 "$ROOT/bench/bench_supercop.c" "${DL_LIB[@]}" -o "$CACHE/bench_supercop"

    # Provide crypto_sort_int64 for uint64 wrappers (avx2useint64, useint64).
    local i64_obj="" cand
    for cand in 2026avx2 neon portable4; do
        if [ -f "$sc_root/crypto_sort/int64/$cand/sort.c" ]; then
            mkdir -p "$sodir/i64_helper"
            if "$CC" -O3 -march=native -mtune=native -fwrapv -fPIC \
                -I"$ROOT/bench/supercop_shim" -I"$sc_root/crypto_sort/int64/$cand" \
                -Dcrypto_sort=crypto_sort_int64 \
                -c "$sc_root/crypto_sort/int64/$cand/sort.c" -o "$sodir/i64_helper/int64.o" 2>/dev/null; then
                i64_obj="$sodir/i64_helper/int64.o"
                break
            fi
        fi
    done

    local prim impl
    for prim in int32 int64 uint64; do
        local args=() tt_list=() sc_list=()
        has_avx512 && tt_list+=(ttsortavx512)
        if has_avx2; then
            tt_list+=(ttsortavx2)
        elif [ "$ARCH" = "arm64" ] || [ "$ARCH" = "aarch64" ]; then
            tt_list+=(ttsortneon)
        else
            tt_list+=(ttsortportable)
        fi

        for impl in "${tt_list[@]}"; do
            local so="$sodir/${prim}_${impl}.${EXT}"
            compile_sc_impl "$prim" "$impl" "$tt_sc/crypto_sort/$prim/$impl" "$so" && args+=("${impl}=${so}")
        done

        case "$prim" in
            int32)  sc_list=(2026avx2 avx2 neon aarch64 herf radix256sml stdsort) ;;
            int64)  sc_list=(2026avx2 neon portable4 stdsort) ;;
            uint64) sc_list=(avx2useint64 useint64 stdsort) ;;
        esac

        for impl in "${sc_list[@]}"; do
            local so="$sodir/${prim}_${impl}.${EXT}" extra=""
            if { [ "$impl" = "avx2useint64" ] || [ "$impl" = "useint64" ]; } && [ -n "$i64_obj" ]; then
                extra="$i64_obj"
            fi
            compile_sc_impl "$prim" "$impl" "$sc_root/crypto_sort/$prim/$impl" "$so" "$extra" && args+=("${impl}=${so}")
        done

        "${PIN[@]}" "$CACHE/bench_supercop" "$prim" "${args[@]}"
    done
}

run_srr() {
    local srr_dir="$CACHE/sort-research-rs"
    mkdir -p "$CACHE"
    if [ ! -d "$srr_dir/src/cpp" ]; then
        rm -rf "$srr_dir"
        git clone --depth 1 "$SRR_URL" "$srr_dir" >/dev/null
    fi

    local have_512=0
    has_avx512 && have_512=1
    (
        cd "$ROOT/bench/srr"
        SRR_CPP_DIR="$srr_dir/src/cpp" SRR_HAVE_AVX512="$have_512" \
            CARGO_TARGET_DIR="$CACHE/srr_target" \
            cargo build --release --quiet
    )
    "${PIN[@]}" "$CACHE/srr_target/release/ttsort-srr-bench"
}

if [ $# -eq 0 ]; then
    make build/bench_ttsort
    exec "${PIN[@]}" ./build/bench_ttsort
fi

case "$1" in
    --supercop) run_supercop ;;
    --srr)      run_srr ;;
    --all)      run_supercop; run_srr ;;
    -h|--help)
        echo "Usage: $0 [--supercop|--srr|--all|<git-ref>]"
        exit 0
        ;;
    *)
        run_ab "$1"
        ;;
esac
