#!/usr/bin/env bash
# Export ttsort into a self-contained eBACS / SUPERCOP crypto_sort/ submission tree.
# Usage: ./scripts/export_supercop.sh [out_dir] [tarball_path]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/build/supercop}"
TARBALL="${2:-}"
VERSION="$(sed -n 's/^version = "\([^"]*\)"/\1/p' "$ROOT/Cargo.toml" | head -n1)"
REVIEW_DATE="$(date -u +%Y-%m-%d)"

rm -rf "$OUT"
mkdir -p "$OUT/crypto_sort"

emit_meta() {
    local dir="$1" bytes="$2" arch_lines="$3"
    printf '#define CRYPTO_BYTES %s\n#define CRYPTO_VERSION "%s"\n' "$bytes" "$VERSION" > "$dir/api.h"
    printf 'Anton Totomanov\n' > "$dir/implementors"
    printf 'Branches reviewed %s by Anton Totomanov.\n' "$REVIEW_DATE" > "$dir/goal-constbranch"
    printf 'Addresses reviewed %s by Anton Totomanov.\n' "$REVIEW_DATE" > "$dir/goal-constindex"
    cat > "$dir/README" <<EOF
ttsort v${VERSION} (https://github.com/sortforge/ttsort, https://sortforge.github.io/ttsort/)
Constant-time SIMD sort with Lean 4 proofs and angr/Z3 binary verification.
License: MIT OR Apache-2.0.
Copyright protection: Level 0.
Patent protection: Level 0.
EOF
    if [ -n "$arch_lines" ]; then
        printf '%s\n' "$arch_lines" > "$dir/architectures"
    fi
}

emit_impl_16() {
    local impl="$1" backend="$2" s16_id="$3" arch_lines="$4" guard="$5" hdr="$6"
    local dir="$OUT/crypto_sort/int16/$impl"
    mkdir -p "$dir"
    emit_meta "$dir" 2 "$arch_lines"

    cp "$ROOT/include/ttsort.h" "$dir/ttsort.h"
    cp "$ROOT/src/ttsort_internal.h" "$dir/ttsort_internal.h"
    cp "$ROOT/src/ttsort_16.inc" "$dir/ttsort_16.inc"

    cat > "$dir/sort.c" <<EOF
/*
 * ttsort (int16/${impl}) - Fast, formally verified constant-time SIMD sort.
 * https://github.com/sortforge/ttsort (MIT OR Apache-2.0)
 */
${guard}
#include "crypto_sort.h"
${hdr}
#ifndef CRYPTO_NAMESPACE
#define CRYPTO_NAMESPACE(s) ttsort_sc_int16_${impl}_##s
#endif

#define ttsort_optblocker_32 CRYPTO_NAMESPACE(ob32)
#define ttsort_optblocker_64 CRYPTO_NAMESPACE(ob64)
#define ttsort_${backend}_int16       CRYPTO_NAMESPACE(${backend}_int16)
#define ttsort_${backend}_int16_down  CRYPTO_NAMESPACE(${backend}_int16_down)
#define ttsort_${backend}_uint16      CRYPTO_NAMESPACE(${backend}_uint16)
#define ttsort_${backend}_uint16_down CRYPTO_NAMESPACE(${backend}_uint16_down)

#include "ttsort_internal.h"

volatile uint32_t ttsort_optblocker_32 = 0;
volatile uint64_t ttsort_optblocker_64 = 0;

#define S16_PFX ${backend}
#define S16_BACKEND ${s16_id}
#include "ttsort_16.inc"

void crypto_sort(void *array, long long n) {
    ttsort_${backend}_int16((int16_t *)array, n);
}
EOF
}

emit_impl() {
    local prim="$1" bytes="$2" ctype="$3" impl="$4" backend="$5" arch_lines="$6" guard="$7" fn="$8"
    local dir="$OUT/crypto_sort/$prim/$impl"
    mkdir -p "$dir"
    emit_meta "$dir" "$bytes" "$arch_lines"

    cp "$ROOT/include/ttsort.h" "$dir/ttsort.h"
    cp "$ROOT/src/ttsort_internal.h" "$dir/ttsort_internal.h"
    cp "$ROOT/src/ttsort_vpm.inc" "$dir/ttsort_vpm.inc"
    cp "$ROOT/src/ttsort_merge.inc" "$dir/ttsort_merge.inc"
    cp "$ROOT/src/ttsort_${backend}.c" "$dir/ttsort_backend.inc"

    local extra_defs=""
    if [ "$backend" = "avx512" ] && { [ "$prim" = "int32" ] || [ "$prim" = "uint32" ]; }; then
        cp "$ROOT/src/ttsort_avx2.c" "$dir/ttsort_avx2.inc"
        extra_defs="#define TTSORT_ENABLE_AVX2 1
#define ttsort_avx2_int32             CRYPTO_NAMESPACE(avx2_int32)
#define ttsort_avx2_int32_down        CRYPTO_NAMESPACE(avx2_int32_down)
#define ttsort_avx2_uint32            CRYPTO_NAMESPACE(avx2_uint32)
#define ttsort_avx2_uint32_down       CRYPTO_NAMESPACE(avx2_uint32_down)
#define ttsort_avx2_float32           CRYPTO_NAMESPACE(avx2_float32)
#define ttsort_avx2_float32_down      CRYPTO_NAMESPACE(avx2_float32_down)
#define ttsort_avx2_int64             CRYPTO_NAMESPACE(avx2_int64)
#define ttsort_avx2_int64_down        CRYPTO_NAMESPACE(avx2_int64_down)
#define ttsort_avx2_uint64            CRYPTO_NAMESPACE(avx2_uint64)
#define ttsort_avx2_uint64_down       CRYPTO_NAMESPACE(avx2_uint64_down)
#define ttsort_avx2_float64           CRYPTO_NAMESPACE(avx2_float64)
#define ttsort_avx2_float64_down      CRYPTO_NAMESPACE(avx2_float64_down)"

        cat > "$dir/avx2_small.c" <<EOF
/* AVX2 small-N companion TU for ttsort (${prim}/${impl}). */
${guard}
#include "crypto_sort.h"
#ifndef CRYPTO_NAMESPACE
#define CRYPTO_NAMESPACE(s) ttsort_sc_${prim}_${impl}_##s
#endif
#define TTSORT_SUPERCOP_ONLY 1
#define ttsort_optblocker_32 CRYPTO_NAMESPACE(ob32)
#define ttsort_optblocker_64 CRYPTO_NAMESPACE(ob64)
${extra_defs}
#include "ttsort_avx2.inc"
EOF
    fi

    cat > "$dir/sort.c" <<EOF
/*
 * ttsort (${prim}/${impl}) - Fast, formally verified constant-time SIMD sort.
 * https://github.com/sortforge/ttsort (MIT OR Apache-2.0)
 */
${guard}
#include "crypto_sort.h"

#ifndef CRYPTO_NAMESPACE
#define CRYPTO_NAMESPACE(s) ttsort_sc_${prim}_${impl}_##s
#endif

/* Namespace all internal symbols to avoid link collisions across SUPERCOP. */
#define TTSORT_SUPERCOP_ONLY 1
#define ttsort_optblocker_32 CRYPTO_NAMESPACE(ob32)
#define ttsort_optblocker_64 CRYPTO_NAMESPACE(ob64)
${extra_defs}
#define ttsort_${backend}_int32             CRYPTO_NAMESPACE(${backend}_int32)
#define ttsort_${backend}_int32_down        CRYPTO_NAMESPACE(${backend}_int32_down)
#define ttsort_${backend}_uint32            CRYPTO_NAMESPACE(${backend}_uint32)
#define ttsort_${backend}_uint32_down       CRYPTO_NAMESPACE(${backend}_uint32_down)
#define ttsort_${backend}_float32           CRYPTO_NAMESPACE(${backend}_float32)
#define ttsort_${backend}_float32_down      CRYPTO_NAMESPACE(${backend}_float32_down)
#define ttsort_${backend}_int64             CRYPTO_NAMESPACE(${backend}_int64)
#define ttsort_${backend}_int64_down        CRYPTO_NAMESPACE(${backend}_int64_down)
#define ttsort_${backend}_uint64            CRYPTO_NAMESPACE(${backend}_uint64)
#define ttsort_${backend}_uint64_down       CRYPTO_NAMESPACE(${backend}_uint64_down)
#define ttsort_${backend}_float64           CRYPTO_NAMESPACE(${backend}_float64)
#define ttsort_${backend}_float64_down      CRYPTO_NAMESPACE(${backend}_float64_down)

#include "ttsort_backend.inc"

volatile uint32_t ttsort_optblocker_32 = 0;
volatile uint64_t ttsort_optblocker_64 = 0;

void crypto_sort(void *array, long long n) {
    ${fn}((${ctype} *)array, n);
}
EOF
}

GUARD_AVX2='#if !defined(__AVX2__)
#error "ttsortavx2 requires AVX2 (-mavx2 / -march=native)"
#endif'

GUARD_AVX512='#if !defined(__AVX2__) || !defined(__AVX512F__) || !defined(__AVX512VL__) || !defined(__AVX512DQ__)
#error "ttsortavx512 requires AVX2 + AVX-512F + AVX-512VL + AVX-512DQ"
#endif'

GUARD_AVX512_16='#if !defined(__AVX512F__) || !defined(__AVX512BW__)
#error "ttsortavx512 (int16) requires AVX-512F + AVX-512BW"
#endif'

GUARD_NEON='#if !defined(__aarch64__) && !defined(_M_ARM64)
#error "ttsortneon requires AArch64 NEON"
#endif'

emit_impl_16 "ttsortavx2"     "avx2"     2 $'amd64 avx2\nx86 avx2'       "$GUARD_AVX2"      "#include <immintrin.h>"
emit_impl_16 "ttsortavx512"   "avx512"   3 "amd64 avx512f avx512bw"      "$GUARD_AVX512_16" "#include <immintrin.h>"
emit_impl_16 "ttsortneon"     "neon"     4 "aarch64"                     "$GUARD_NEON"      "#include <arm_neon.h>"
emit_impl_16 "ttsortportable" "portable" 1 ""                            ""                 ""

for spec in "int32:4:int32_t" "uint32:4:uint32_t" "int64:8:int64_t" "uint64:8:uint64_t"; do
    IFS=: read -r prim bytes ctype <<< "$spec"
    if [ "$prim" = "int32" ] || [ "$prim" = "uint32" ]; then
        avx512_arch="amd64 avx2 avx512f avx512vl avx512dq"
    else
        avx512_arch="amd64 avx512f avx512vl avx512dq"
    fi
    emit_impl "$prim" "$bytes" "$ctype" "ttsortavx2" "avx2" $'amd64 avx2\nx86 avx2' "$GUARD_AVX2" "ttsort_avx2_${prim}"
    emit_impl "$prim" "$bytes" "$ctype" "ttsortavx512" "avx512" "$avx512_arch" "$GUARD_AVX512" "ttsort_avx512_${prim}"
    emit_impl "$prim" "$bytes" "$ctype" "ttsortneon" "neon" "aarch64" "$GUARD_NEON" "ttsort_neon_${prim}"
    emit_impl "$prim" "$bytes" "$ctype" "ttsortportable" "portable" "" "" "ttsort_portable_${prim}"
done

if [ -n "$TARBALL" ]; then
    mkdir -p "$(dirname "$TARBALL")"
    tar -C "$OUT" -czf "$TARBALL" crypto_sort
    echo "Exported SUPERCOP tarball: $TARBALL"
else
    echo "Exported SUPERCOP tree: $OUT/crypto_sort"
fi
