#!/usr/bin/env bash
# Benchmark runner:
#   ./bench/bench.sh                          local throughput (bench_ttsort.c)
#   ./bench/bench.sh <git-ref>                single-process interleaved A/B vs <git-ref>
#   ./bench/bench.sh --supercop               head-to-head vs eBACS / SUPERCOP 2026
#   ./bench/bench.sh --srr                    head-to-head vs sort-research-rs
#   ./bench/bench.sh --primitives             interleaved oblivious primitives across backends
#   ./bench/bench.sh --wasm                   WebAssembly SIMD128 (Node/V8 + Wasmtime)
#   ./bench/bench.sh --all                    supercop + srr + primitives
#
# Optional flags (before mode):
#   --json-out <file.json> [--label <name>]   record full provenance + median/IQR JSON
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

JSON_OUT="${TTSORT_BENCH_JSON:-}"
LABEL="${TTSORT_BENCH_LABEL:-}"

while [ $# -gt 0 ]; do
    case "$1" in
        --json-out)
            JSON_OUT="$2"
            shift 2
            ;;
        --label)
            LABEL="$2"
            shift 2
            ;;
        *)
            break
            ;;
    esac
done

JSONL_TMP=""
cleanup_json() {
    local rc=$?
    if [ -n "$JSONL_TMP" ] && [ -f "$JSONL_TMP" ]; then
        if [ "$rc" -eq 0 ] && [ -n "$JSON_OUT" ]; then
            python3 "$ROOT/bench/pack_results.py" "$JSONL_TMP" "$JSON_OUT" "$LABEL"
        fi
        rm -f "$JSONL_TMP"
    fi
}
if [ -n "$JSON_OUT" ]; then
    mkdir -p "$CACHE"
    JSONL_TMP="$(mktemp "$CACHE/bench_XXXXXX.jsonl")"
    export TTSORT_JSON_OUT="$JSONL_TMP"
    trap cleanup_json EXIT
fi

has_avx512() {
    case "$ARCH" in
        x86_64|amd64)
            [ -r /proc/cpuinfo ] &&
                grep -qwm1 'avx512f' /proc/cpuinfo &&
                grep -qwm1 'avx512vl' /proc/cpuinfo &&
                grep -qwm1 'avx512dq' /proc/cpuinfo &&
                grep -qwm1 'avx512bw' /proc/cpuinfo
            return $?
            ;;
    esac
    return 1
}

has_avx2() {
    case "$ARCH" in
        x86_64|amd64)
            [ -r /proc/cpuinfo ] && grep -qwm1 'avx2' /proc/cpuinfo
            return $?
            ;;
    esac
    return 1
}

has_sse42() {
    case "$ARCH" in
        x86_64|amd64)
            if [ -r /proc/cpuinfo ]; then
                grep -qwm1 'sse4_2' /proc/cpuinfo
                return $?
            fi
            return 0
            ;;
    esac
    return 1
}

has_sve() {
    case "$ARCH" in
        arm64|aarch64)
            [ "$OS" = "Linux" ] && [ -r /proc/cpuinfo ] && grep -qwm1 'sve' /proc/cpuinfo
            return $?
            ;;
    esac
    return 1
}

has_rvv() {
    case "$ARCH" in
        riscv64)
            [ -r /proc/cpuinfo ] && awk -F: '
                /^isa[[:space:]]*:/ {
                    s = tolower($2)
                    gsub(/[[:space:]]/, "", s)
                    sub(/^rv(32|64)/, "", s)
                    sub(/_.*/, "", s)
                    if (index(s, "v") > 0) found = 1
                }
                END { exit !found }
            ' /proc/cpuinfo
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
            local disp_defs=(-DTTSORT_ENABLE_AVX2 -DTTSORT_ENABLE_AVX512)
            if [ -f "$srcdir/src/ttsort_sse42.c" ]; then
                disp_defs+=(-DTTSORT_ENABLE_SSE42)
                "$CC" "${cflags[@]}" -msse4.2 -mno-avx -DTTSORT_ENABLE_SSE42 -c "$srcdir/src/ttsort_sse42.c" -o "$objdir/sse42.o"
                objs+=("$objdir/sse42.o")
            fi
            "$CC" "${cflags[@]}" "${disp_defs[@]}" -c "$srcdir/src/ttsort_dispatch.c" -o "$objdir/disp.o"
            "$CC" "${cflags[@]}" -mavx2 -mno-avx512f -DTTSORT_ENABLE_AVX2 -c "$srcdir/src/ttsort_avx2.c" -o "$objdir/avx2.o"
            "$CC" "${cflags[@]}" -mavx2 -mavx512f -mavx512vl -mavx512dq -mavx512bw -DTTSORT_ENABLE_AVX2 -DTTSORT_ENABLE_AVX512 -c "$srcdir/src/ttsort_avx512.c" -o "$objdir/avx512.o"
            objs+=("$objdir/disp.o" "$objdir/avx512.o" "$objdir/avx2.o")
            ;;
        arm64|aarch64)
            local disp_defs=(-DTTSORT_ENABLE_NEON)
            if has_sve && [ -f "$srcdir/src/ttsort_sve.c" ]; then
                disp_defs+=(-DTTSORT_ENABLE_SVE)
                "$CC" "${cflags[@]}" -march=armv8-a+sve -DTTSORT_ENABLE_SVE -DTTSORT_ENABLE_NEON -c "$srcdir/src/ttsort_sve.c" -o "$objdir/sve.o"
                objs+=("$objdir/sve.o")
            fi
            "$CC" "${cflags[@]}" "${disp_defs[@]}" -c "$srcdir/src/ttsort_dispatch.c" -o "$objdir/disp.o"
            "$CC" "${cflags[@]}" -DTTSORT_ENABLE_NEON -c "$srcdir/src/ttsort_neon.c" -o "$objdir/neon.o"
            objs+=("$objdir/disp.o" "$objdir/neon.o")
            ;;
        riscv64)
            local disp_defs=()
            if has_rvv && [ -f "$srcdir/src/ttsort_rvv.c" ]; then
                disp_defs+=(-DTTSORT_ENABLE_RVV)
                "$CC" "${cflags[@]}" -march=rv64gcv -DTTSORT_ENABLE_RVV -c "$srcdir/src/ttsort_rvv.c" -o "$objdir/rvv.o"
                objs+=("$objdir/rvv.o")
            fi
            "$CC" "${cflags[@]}" "${disp_defs[@]}" -c "$srcdir/src/ttsort_dispatch.c" -o "$objdir/disp.o"
            objs+=("$objdir/disp.o")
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

build_backend_shared() {
    local backend="$1" outlib="$2" objdir="$3"
    mkdir -p "$objdir"
    local cflags=(-O3 -std=c99 -fno-strict-aliasing -fPIC -I"$ROOT/include" -I"$ROOT/src")
    local objs=()
    case "$backend" in
        avx512)
            "$CC" "${cflags[@]}" -DTTSORT_ENABLE_AVX2 -DTTSORT_ENABLE_AVX512 -c "$ROOT/src/ttsort_dispatch.c" -o "$objdir/disp.o"
            "$CC" "${cflags[@]}" -mavx2 -mno-avx512f -DTTSORT_ENABLE_AVX2 -c "$ROOT/src/ttsort_avx2.c" -o "$objdir/avx2.o"
            "$CC" "${cflags[@]}" -mavx2 -mavx512f -mavx512vl -mavx512dq -mavx512bw -DTTSORT_ENABLE_AVX2 -DTTSORT_ENABLE_AVX512 -c "$ROOT/src/ttsort_avx512.c" -o "$objdir/avx512.o"
            objs=("$objdir/disp.o" "$objdir/avx512.o" "$objdir/avx2.o")
            ;;
        avx2)
            "$CC" "${cflags[@]}" -DTTSORT_ENABLE_AVX2 -c "$ROOT/src/ttsort_dispatch.c" -o "$objdir/disp.o"
            "$CC" "${cflags[@]}" -mavx2 -mno-avx512f -DTTSORT_ENABLE_AVX2 -c "$ROOT/src/ttsort_avx2.c" -o "$objdir/avx2.o"
            objs=("$objdir/disp.o" "$objdir/avx2.o")
            ;;
        sse42)
            "$CC" "${cflags[@]}" -DTTSORT_ENABLE_SSE42 -c "$ROOT/src/ttsort_dispatch.c" -o "$objdir/disp.o"
            "$CC" "${cflags[@]}" -msse4.2 -mno-avx -DTTSORT_ENABLE_SSE42 -c "$ROOT/src/ttsort_sse42.c" -o "$objdir/sse42.o"
            objs=("$objdir/disp.o" "$objdir/sse42.o")
            ;;
        sve)
            "$CC" "${cflags[@]}" -DTTSORT_ENABLE_SVE -DTTSORT_ENABLE_NEON -c "$ROOT/src/ttsort_dispatch.c" -o "$objdir/disp.o"
            "$CC" "${cflags[@]}" -march=armv8-a+sve -DTTSORT_ENABLE_SVE -DTTSORT_ENABLE_NEON -c "$ROOT/src/ttsort_sve.c" -o "$objdir/sve.o"
            "$CC" "${cflags[@]}" -DTTSORT_ENABLE_NEON -c "$ROOT/src/ttsort_neon.c" -o "$objdir/neon.o"
            objs=("$objdir/disp.o" "$objdir/sve.o" "$objdir/neon.o")
            ;;
        neon)
            "$CC" "${cflags[@]}" -DTTSORT_ENABLE_NEON -c "$ROOT/src/ttsort_dispatch.c" -o "$objdir/disp.o"
            "$CC" "${cflags[@]}" -DTTSORT_ENABLE_NEON -c "$ROOT/src/ttsort_neon.c" -o "$objdir/neon.o"
            objs=("$objdir/disp.o" "$objdir/neon.o")
            ;;
        rvv)
            "$CC" "${cflags[@]}" -DTTSORT_ENABLE_RVV -c "$ROOT/src/ttsort_dispatch.c" -o "$objdir/disp.o"
            "$CC" "${cflags[@]}" -march=rv64gcv -DTTSORT_ENABLE_RVV -c "$ROOT/src/ttsort_rvv.c" -o "$objdir/rvv.o"
            objs=("$objdir/disp.o" "$objdir/rvv.o")
            ;;
        portable)
            "$CC" "${cflags[@]}" -fno-tree-vectorize -c "$ROOT/src/ttsort_dispatch.c" -o "$objdir/disp.o"
            objs=("$objdir/disp.o")
            ;;
        *)
            return 1
            ;;
    esac
    if [ "$backend" = "portable" ]; then
        "$CC" "${cflags[@]}" -fno-tree-vectorize -c "$ROOT/src/ttsort_portable.c" -o "$objdir/port.o"
    else
        "$CC" "${cflags[@]}" -c "$ROOT/src/ttsort_portable.c" -o "$objdir/port.o"
    fi
    objs+=("$objdir/port.o")
    "$CC" -shared -o "$outlib" "${objs[@]}"
}

run_ab() {
    local base_ref="$1"
    local tmp
    tmp="$(mktemp -d)"
    trap "rm -rf '$tmp'; cleanup_json" EXIT

    mkdir -p "$tmp/base"
    git archive "$base_ref" | tar -x -C "$tmp/base"
    build_shared "$tmp/base" "$tmp/libbase.$EXT" "$tmp/obj_base"
    build_shared "$ROOT"     "$tmp/libhead.$EXT" "$tmp/obj_head"

    "$CC" -O3 -std=c11 "$ROOT/bench/bench_ab.c" ${DL_LIB[@]+"${DL_LIB[@]}"} -o "$tmp/bench_ab"
    ${PIN[@]+"${PIN[@]}"} "$tmp/bench_ab" "$tmp/libbase.$EXT" "$tmp/libhead.$EXT"
}

sc_isa_flags() {
    local name="$1"
    case "$name" in
        ttsortavx512)
            echo "-march=native -mtune=native"
            ;;
        ttsortavx2|2026avx2|avx2|avx2useint32|avx2useint64)
            echo "-mavx2 -mno-avx512f -mtune=native"
            ;;
        ttsortsse42|sse42)
            echo "-msse4.2 -mno-avx -mtune=native"
            ;;
        ttsortsve)
            echo "-march=armv8-a+sve"
            ;;
        ttsortneon)
            if [ "$OS" = "Darwin" ]; then
                echo ""
            else
                echo "-march=armv8-a"
            fi
            ;;
        ttsortrvv)
            echo "-march=rv64gcv"
            ;;
        ttsortportable)
            if [ "$ARCH" = "x86_64" ] || [ "$ARCH" = "amd64" ]; then
                echo "-mno-avx -mno-sse4.2 -fno-tree-vectorize"
            else
                echo "-fno-tree-vectorize"
            fi
            ;;
        *)
            if [ "$OS" = "Darwin" ]; then
                echo "-mcpu=native"
            else
                echo "-march=native -mtune=native"
            fi
            ;;
    esac
}

compile_sc_impl() {
    local prim="$1" name="$2" srcdir="$3" outso="$4" extra_obj="${5:-}"
    [ -d "$srcdir" ] || return 1
    local shim="$ROOT/bench/supercop_shim"
    local objdir="$CACHE/sc_libs/obj_${prim}_${name}"
    mkdir -p "$objdir"
    local isa_str
    isa_str="$(sc_isa_flags "$name")"
    # shellcheck disable=SC2206
    local isa_flags=($isa_str)
    local objs=() idx=0 has_cxx=0 f
    shopt -s nullglob
    for f in "$srcdir"/*.c "$srcdir"/*.cc "$srcdir"/*.cpp "$srcdir"/*.S; do
        local obj="$objdir/f${idx}.o"
        idx=$((idx + 1))
        case "$f" in
            *.c)
                "$CC" -O3 ${isa_flags[@]+"${isa_flags[@]}"} -fwrapv -fPIC \
                    -I"$shim" -I"$srcdir" -c "$f" -o "$obj" 2>/dev/null || return 1
                ;;
            *.cc|*.cpp)
                has_cxx=1
                "$CXX" -O3 ${isa_flags[@]+"${isa_flags[@]}"} -fwrapv -fPIC \
                    -I"$shim" -I"$srcdir" -c "$f" -o "$obj" 2>/dev/null || return 1
                ;;
            *.S)
                "$CC" -O3 ${isa_flags[@]+"${isa_flags[@]}"} -fPIC \
                    -I"$shim" -I"$srcdir" -c "$f" -o "$obj" 2>/dev/null || return 1
                ;;
        esac
        objs+=("$obj")
    done
    shopt -u nullglob
    [ "${#objs[@]}" -gt 0 ] || return 1

    local linker=("$CC")
    if [ "$has_cxx" -eq 1 ]; then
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

    "$CC" -O3 -std=c11 "$ROOT/bench/bench_supercop.c" ${DL_LIB[@]+"${DL_LIB[@]}"} -o "$CACHE/bench_supercop"

    # Provide crypto_sort_int32 / crypto_sort_int64 for uint32 / uint64 wrappers (useint32, useint64),
    # using each candidate's own symmetric ISA flags so avx2useint* stays strictly 256-bit AVX2.
    local i32_obj="" i64_obj="" cand i32_cands=() i64_cands=()
    has_avx2 && i32_cands+=(2026avx2 avx2)
    has_sse42 && i32_cands+=(sse42)
    case "$ARCH" in arm64|aarch64) i32_cands+=(neon aarch64) ;; esac
    i32_cands+=(portable4)
    for cand in "${i32_cands[@]}"; do
        if [ -f "$sc_root/crypto_sort/int32/$cand/sort.c" ]; then
            mkdir -p "$sodir/i32_helper"
            local cand_flags=()
            read -r -a cand_flags <<< "$(sc_isa_flags "$cand")"
            if "$CC" -O3 "${cand_flags[@]}" -fwrapv -fPIC \
                -I"$ROOT/bench/supercop_shim" -I"$sc_root/crypto_sort/int32/$cand" \
                -Dcrypto_sort=crypto_sort_int32 \
                -c "$sc_root/crypto_sort/int32/$cand/sort.c" -o "$sodir/i32_helper/int32.o" 2>/dev/null; then
                i32_obj="$sodir/i32_helper/int32.o"
                break
            fi
        fi
    done

    has_avx2 && i64_cands+=(2026avx2)
    case "$ARCH" in arm64|aarch64) i64_cands+=(neon) ;; esac
    i64_cands+=(portable4)
    for cand in "${i64_cands[@]}"; do
        if [ -f "$sc_root/crypto_sort/int64/$cand/sort.c" ]; then
            mkdir -p "$sodir/i64_helper"
            local cand_flags=()
            read -r -a cand_flags <<< "$(sc_isa_flags "$cand")"
            if "$CC" -O3 "${cand_flags[@]}" -fwrapv -fPIC \
                -I"$ROOT/bench/supercop_shim" -I"$sc_root/crypto_sort/int64/$cand" \
                -Dcrypto_sort=crypto_sort_int64 \
                -c "$sc_root/crypto_sort/int64/$cand/sort.c" -o "$sodir/i64_helper/int64.o" 2>/dev/null; then
                i64_obj="$sodir/i64_helper/int64.o"
                break
            fi
        fi
    done

    local prim impl
    for prim in int16 int32 uint32 int64 uint64; do
        local args=() tt_list=() sc_list=()
        case "$ARCH" in
            x86_64|amd64)
                has_avx512 && tt_list+=(ttsortavx512)
                has_avx2   && tt_list+=(ttsortavx2)
                has_sse42  && tt_list+=(ttsortsse42)
                tt_list+=(ttsortportable)
                ;;
            arm64|aarch64)
                has_sve && tt_list+=(ttsortsve)
                tt_list+=(ttsortneon ttsortportable)
                ;;
            riscv64)
                has_rvv && tt_list+=(ttsortrvv)
                tt_list+=(ttsortportable)
                ;;
            *)
                tt_list+=(ttsortportable)
                ;;
        esac

        for impl in "${tt_list[@]}"; do
            local so="$sodir/${prim}_${impl}.${EXT}"
            compile_sc_impl "$prim" "$impl" "$tt_sc/crypto_sort/$prim/$impl" "$so" && args+=("${impl}=${so}")
        done

        case "$prim" in
            int16)
                sc_list=(portable4 stdsort)
                ;;
            int32)
                has_avx2  && sc_list+=(2026avx2 avx2)
                has_sse42 && sc_list+=(sse42)
                case "$ARCH" in arm64|aarch64) sc_list+=(neon aarch64) ;; esac
                sc_list+=(herf radix256sml stdsort)
                ;;
            uint32)
                has_avx2 && sc_list+=(avx2useint32)
                sc_list+=(useint32 stdsort)
                ;;
            int64)
                has_avx2  && sc_list+=(2026avx2)
                has_sse42 && sc_list+=(sse42)
                case "$ARCH" in arm64|aarch64) sc_list+=(neon) ;; esac
                sc_list+=(portable4 stdsort)
                ;;
            uint64)
                has_avx2 && sc_list+=(avx2useint64)
                sc_list+=(useint64 stdsort)
                ;;
        esac

        for impl in "${sc_list[@]}"; do
            local so="$sodir/${prim}_${impl}.${EXT}" extra=""
            if { [ "$impl" = "avx2useint32" ] || [ "$impl" = "useint32" ]; } && [ -n "$i32_obj" ]; then
                extra="$i32_obj"
            elif { [ "$impl" = "avx2useint64" ] || [ "$impl" = "useint64" ]; } && [ -n "$i64_obj" ]; then
                extra="$i64_obj"
            fi
            compile_sc_impl "$prim" "$impl" "$sc_root/crypto_sort/$prim/$impl" "$so" "$extra" && args+=("${impl}=${so}")
        done

        ${PIN[@]+"${PIN[@]}"} "$CACHE/bench_supercop" "$prim" "${args[@]}"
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
    ${PIN[@]+"${PIN[@]}"} "$CACHE/srr_target/release/ttsort-srr-bench"
}

run_primitives() {
    local pdir="$CACHE/prim_libs"
    rm -rf "$pdir"
    mkdir -p "$pdir"
    "$CC" -O3 -std=c11 -I"$ROOT/include" "$ROOT/bench/bench_primitives.c" ${DL_LIB[@]+"${DL_LIB[@]}"} -o "$CACHE/bench_primitives"

    local backends=()
    case "$ARCH" in
        x86_64|amd64)
            has_avx512 && backends+=(avx512)
            has_avx2   && backends+=(avx2)
            has_sse42  && backends+=(sse42)
            backends+=(portable)
            ;;
        arm64|aarch64)
            has_sve && backends+=(sve)
            backends+=(neon portable)
            ;;
        riscv64)
            has_rvv && backends+=(rvv)
            backends+=(portable)
            ;;
        *)
            backends+=(portable)
            ;;
    esac

    local args=() b
    for b in "${backends[@]}"; do
        local so="$pdir/libttsort_${b}.${EXT}"
        build_backend_shared "$b" "$so" "$pdir/obj_${b}"
        args+=("${b}=${so}")
    done

    ${PIN[@]+"${PIN[@]}"} "$CACHE/bench_primitives" "${args[@]}"
}

run_wasm() {
    local wdir="$CACHE/wasm_build"
    mkdir -p "$wdir"

    local wasm_cc=""
    if command -v zig >/dev/null 2>&1; then
        wasm_cc="zig"
    elif command -v clang >/dev/null 2>&1; then
        wasm_cc="clang"
    else
        echo "error: need zig or clang with wasm32 target to build WASM benchmark" >&2
        return 1
    fi

    local common_srcs=("$ROOT/bench/wasm/bench_wasm.c" "$ROOT/src/ttsort_dispatch.c" "$ROOT/src/ttsort_portable.c")
    local base_flags=(-O3 -std=c99 -fno-strict-aliasing -DTTSORT_NO_MALLOC -DTTSORT_MAX_STACK_BYTES=65536 -I"$ROOT/include" -I"$ROOT/src")

    if [ "$wasm_cc" = "zig" ]; then
        zig cc -target wasm32-wasi -mexec-model=reactor -msimd128 -DTTSORT_ENABLE_WASM128 "${base_flags[@]}" \
            -Wl,--export-memory \
            "${common_srcs[@]}" "$ROOT/src/ttsort_wasm128.c" -o "$wdir/ttsort_wasm128.wasm"
        zig cc -target wasm32-wasi -mexec-model=reactor -mno-simd128 "${base_flags[@]}" \
            -Wl,--export-memory \
            "${common_srcs[@]}" -o "$wdir/ttsort_scalar.wasm"
    else
        clang --target=wasm32-wasi -mexec-model=reactor -msimd128 -DTTSORT_ENABLE_WASM128 "${base_flags[@]}" \
            -Wl,--export-memory \
            "${common_srcs[@]}" "$ROOT/src/ttsort_wasm128.c" -o "$wdir/ttsort_wasm128.wasm"
        clang --target=wasm32-wasi -mexec-model=reactor -mno-simd128 "${base_flags[@]}" \
            -Wl,--export-memory \
            "${common_srcs[@]}" -o "$wdir/ttsort_scalar.wasm"
    fi

    local rust_wasm=""
    if command -v cargo >/dev/null 2>&1 && rustup target list --installed 2>/dev/null | grep -q '^wasm32-unknown-unknown$'; then
        (
            cd "$ROOT/bench/wasm/rust_sort"
            CARGO_TARGET_DIR="$wdir/rust_target" cargo build --release --target wasm32-unknown-unknown --quiet
        )
        rust_wasm="$wdir/rust_target/wasm32-unknown-unknown/release/ttsort_wasm_rust_sort.wasm"
    fi

    if command -v node >/dev/null 2>&1; then
        ${PIN[@]+"${PIN[@]}"} node "$ROOT/bench/wasm/run_node.mjs" "$wdir/ttsort_wasm128.wasm" "$wdir/ttsort_scalar.wasm" "$rust_wasm"
    fi

    if command -v wasmtime >/dev/null 2>&1; then
        local wasi_bin="$wdir/bench_wasi.wasm"
        if [ "$wasm_cc" = "zig" ]; then
            zig cc -target wasm32-wasi -O3 -std=c99 -fno-strict-aliasing -msimd128 -DTTSORT_ENABLE_WASM128 \
                -I"$ROOT/include" -I"$ROOT/src" \
                "$ROOT/bench/wasm/bench_wasi.c" "$ROOT/src/ttsort_wasm128.c" "$ROOT/src/ttsort_portable.c" \
                -o "$wasi_bin"
            local wt_args=() wasi_json=""
            if [ -n "${TTSORT_JSON_OUT:-}" ]; then
                wasi_json="${TTSORT_JSON_OUT}.wasi"
                rm -f "$wasi_json"
                wt_args+=(--dir="$(dirname "$wasi_json")" --env "TTSORT_JSON_OUT=$wasi_json")
            fi
            ${PIN[@]+"${PIN[@]}"} wasmtime ${wt_args[@]+"${wt_args[@]}"} "$wasi_bin"
            if [ -n "$wasi_json" ] && [ -f "$wasi_json" ]; then
                cat "$wasi_json" >> "$TTSORT_JSON_OUT"
                rm -f "$wasi_json"
            fi
        fi
    fi
}

if [ $# -eq 0 ]; then
    make build/bench_ttsort
    ${PIN[@]+"${PIN[@]}"} ./build/bench_ttsort
    exit 0
fi

case "$1" in
    --supercop)   run_supercop ;;
    --srr)        run_srr ;;
    --primitives) run_primitives ;;
    --wasm)       run_wasm ;;
    --all)        run_supercop; run_srr; run_primitives ;;
    -h|--help)
        echo "Usage: $0 [--json-out <file.json>] [--label <name>] [--supercop|--srr|--primitives|--wasm|--all|<git-ref>]"
        exit 0
        ;;
    *)
        run_ab "$1"
        ;;
esac
