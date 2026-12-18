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

    local vpm_inc="" vpm_hook=""
    if [ "$backend" = "avx2" ]; then
        cp "$ROOT/src/ttsort_vpm.inc" "$dir/ttsort_vpm.inc"
        cp "$ROOT/src/ttsort_avx2_i16.inc" "$dir/ttsort_avx2_i16.inc"
        vpm_inc='#include "ttsort_avx2_i16.inc"'
        vpm_hook='#if TTSORT_MAX_STACK_BYTES >= 4096
#define S16_V_POW2_HOOK         tt16_V_pow2_hook
#define S16_VPM_SORT_POW2_HOOK  tt16_vpm_sort_pow2
#define S16_VPM_SORT_3POW2_HOOK tt16_vpm_sort_3pow2
#define S16_VPM_SORT_PAD_HOOK   tt16_vpm_sort_pad
#endif'
    elif [ "$backend" = "avx512" ]; then
        cp "$ROOT/src/ttsort_vpm.inc" "$dir/ttsort_vpm.inc"
        cp "$ROOT/src/ttsort_avx512_i16.inc" "$dir/ttsort_avx512_i16.inc"
        vpm_inc='#include "ttsort_avx512_i16.inc"'
        vpm_hook='#if TTSORT_MAX_STACK_BYTES >= 4096
#define S16_VPM_SORT_POW2_HOOK  tt512_16_vpm_sort_pow2
#define S16_VPM_SORT_3POW2_HOOK tt512_16_vpm_sort_3pow2
#define S16_VPM_SORT_PAD_HOOK   tt512_16_vpm_sort_pad
#endif'
    elif [ "$backend" = "neon" ]; then
        cp "$ROOT/src/ttsort_vpm.inc" "$dir/ttsort_vpm.inc"
        cp "$ROOT/src/ttsort_vec128_i16.inc" "$dir/ttsort_vec128_i16.inc"
        vpm_inc='#define V128_I16_BACKEND 4
#include "ttsort_vec128_i16.inc"'
        vpm_hook='#if TTSORT_MAX_STACK_BYTES >= 2048
#define S16_V_POW2_HOOK         ttn16_V_pow2_hook
#define S16_VPM_SORT_POW2_HOOK  ttn16_vpm_sort_pow2
#define S16_VPM_SORT_3POW2_HOOK ttn16_vpm_sort_3pow2
#define S16_VPM_SORT_PAD_HOOK   ttn16_vpm_sort_pad
#endif'
    elif [ "$backend" = "sse42" ]; then
        cp "$ROOT/src/ttsort_vpm.inc" "$dir/ttsort_vpm.inc"
        cp "$ROOT/src/ttsort_vec128_i16.inc" "$dir/ttsort_vec128_i16.inc"
        vpm_inc='#define V128_I16_BACKEND 5
#include "ttsort_vec128_i16.inc"'
        vpm_hook='#if TTSORT_MAX_STACK_BYTES >= 2048
#define S16_V_POW2_HOOK         tts16_V_pow2_hook
#define S16_VPM_SORT_POW2_HOOK  tts16_vpm_sort_pow2
#define S16_VPM_SORT_3POW2_HOOK tts16_vpm_sort_3pow2
#define S16_VPM_SORT_PAD_HOOK   tts16_vpm_sort_pad
#endif'
    fi

    local fb_hdr="" fb_ns="" fb_inc="" fb_call="ttsort_${backend}_int16((int16_t *)array, n);"
    if [ "$backend" = "sve" ]; then
        cp "$ROOT/src/ttsort_vpm.inc" "$dir/ttsort_vpm.inc"
        cp "$ROOT/src/ttsort_vec128_i16.inc" "$dir/ttsort_vec128_i16.inc"
        fb_hdr="#include <arm_neon.h>"
        fb_ns="#define ttsort_neon_int16       CRYPTO_NAMESPACE(neon_int16)
#define ttsort_neon_int16_down  CRYPTO_NAMESPACE(neon_int16_down)
#define ttsort_neon_uint16      CRYPTO_NAMESPACE(neon_uint16)
#define ttsort_neon_uint16_down CRYPTO_NAMESPACE(neon_uint16_down)"
        fb_inc="#define V128_I16_BACKEND 4
#include \"ttsort_vec128_i16.inc\"
#define S16_PFX neon
#define S16_BACKEND 4
#if TTSORT_MAX_STACK_BYTES >= 2048
#define S16_V_POW2_HOOK         ttn16_V_pow2_hook
#define S16_VPM_SORT_POW2_HOOK  ttn16_vpm_sort_pow2
#define S16_VPM_SORT_3POW2_HOOK ttn16_vpm_sort_3pow2
#define S16_VPM_SORT_PAD_HOOK   ttn16_vpm_sort_pad
#endif
#include \"ttsort_16.inc\"

static int ttsort_sc_sve_use_sve16(void) {
    uint64_t w = (uint64_t)svcntw();
    return (w >= 8u) && (w <= 16u) && ((w & (w - 1u)) == 0u);
}"
        fb_call="if (ttsort_sc_sve_use_sve16()) ttsort_sve_int16((int16_t *)array, n);
    else ttsort_neon_int16((int16_t *)array, n);"
    elif [ "$backend" = "rvv" ]; then
        fb_ns="#define ttsort_portable_int16       CRYPTO_NAMESPACE(portable_int16)
#define ttsort_portable_int16_down  CRYPTO_NAMESPACE(portable_int16_down)
#define ttsort_portable_uint16      CRYPTO_NAMESPACE(portable_uint16)
#define ttsort_portable_uint16_down CRYPTO_NAMESPACE(portable_uint16_down)"
        fb_inc="#define S16_PFX portable
#define S16_BACKEND 1
#include \"ttsort_16.inc\"

static int ttsort_sc_rvv_is_pow2_vl(void) {
    size_t w = __riscv_vsetvlmax_e32m1();
    return (w >= 4u) && (w <= 16u) && ((w & (w - 1u)) == 0u);
}"
        fb_call="if (ttsort_sc_rvv_is_pow2_vl()) ttsort_rvv_int16((int16_t *)array, n);
    else ttsort_portable_int16((int16_t *)array, n);"
    fi

    cat > "$dir/sort.c" <<EOF
/*
 * ttsort (int16/${impl}) - Constant-time SIMD sort.
 * https://github.com/sortforge/ttsort (MIT OR Apache-2.0)
 */
${guard}
#include "crypto_sort.h"
${hdr}
${fb_hdr}
#ifndef CRYPTO_NAMESPACE
#define CRYPTO_NAMESPACE(s) ttsort_sc_int16_${impl}_##s
#endif

#define ttsort_optblocker_32 CRYPTO_NAMESPACE(ob32)
#define ttsort_optblocker_64 CRYPTO_NAMESPACE(ob64)
#define ttsort_${backend}_int16       CRYPTO_NAMESPACE(${backend}_int16)
#define ttsort_${backend}_int16_down  CRYPTO_NAMESPACE(${backend}_int16_down)
#define ttsort_${backend}_uint16      CRYPTO_NAMESPACE(${backend}_uint16)
#define ttsort_${backend}_uint16_down CRYPTO_NAMESPACE(${backend}_uint16_down)
${fb_ns}

#include "ttsort_internal.h"

volatile uint32_t ttsort_optblocker_32 = 0;
volatile uint64_t ttsort_optblocker_64 = 0;
${vpm_inc}

#define S16_PFX ${backend}
#define S16_BACKEND ${s16_id}
${vpm_hook}
#include "ttsort_16.inc"
${fb_inc}

void crypto_sort(void *array, long long n) {
    ${fb_call}
}
EOF
}

emit_impl() {
    local prim="$1" bytes="$2" ctype="$3" impl="$4" backend="$5" arch_lines="$6" guard="$7" fn="$8"
    local dir="$OUT/crypto_sort/$prim/$impl"
    mkdir -p "$dir"
    emit_meta "$dir" "$bytes" "$arch_lines"

    local prim_upper=""
    case "$prim" in
        int32)  prim_upper="INT32" ;;
        uint32) prim_upper="UINT32" ;;
        int64)  prim_upper="INT64" ;;
        uint64) prim_upper="UINT64" ;;
    esac

    cp "$ROOT/include/ttsort.h" "$dir/ttsort.h"
    cp "$ROOT/src/ttsort_internal.h" "$dir/ttsort_internal.h"
    cp "$ROOT/src/ttsort_vpm.inc" "$dir/ttsort_vpm.inc"
    cp "$ROOT/src/ttsort_merge.inc" "$dir/ttsort_merge.inc"
    cp "$ROOT/src/ttsort_pub_sort.inc" "$dir/ttsort_pub_sort.inc"
    if [ "$backend" = "neon" ] || [ "$backend" = "sse42" ]; then
        cp "$ROOT/src/ttsort_vec128.inc" "$dir/ttsort_vec128.inc"
        if [ "$bytes" = "4" ]; then
            cp "$ROOT/src/ttsort_vec128_32.inc" "$dir/ttsort_vec128_32.inc"
        else
            cp "$ROOT/src/ttsort_vec128_64.inc" "$dir/ttsort_vec128_64.inc"
        fi
    elif [ "$backend" = "avx2" ]; then
        if [ "$bytes" = "4" ]; then
            cp "$ROOT/src/ttsort_avx2_32.inc" "$dir/ttsort_avx2_32.inc"
        else
            cp "$ROOT/src/ttsort_avx2_i64.inc" "$dir/ttsort_avx2_i64.inc"
        fi
    elif [ "$backend" = "avx512" ]; then
        if [ "$bytes" = "4" ]; then
            cp "$ROOT/src/ttsort_avx512_32.inc" "$dir/ttsort_avx512_32.inc"
            cp "$ROOT/src/ttsort_avx2_32.inc" "$dir/ttsort_avx2_32.inc"
        else
            cp "$ROOT/src/ttsort_avx512_64.inc" "$dir/ttsort_avx512_64.inc"
        fi
    elif [ "$backend" = "sve" ] || [ "$backend" = "rvv" ]; then
        cp "$ROOT/src/ttsort_vla.inc" "$dir/ttsort_vla.inc"
        cp "$ROOT/src/ttsort_vla_core.inc" "$dir/ttsort_vla_core.inc"
    fi
    cp "$ROOT/src/ttsort_${backend}.c" "$dir/ttsort_backend.inc"

    local extra_defs=""
    local fb_decl=""
    local call_body="${fn}((${ctype} *)array, n);"
    if [ "$backend" = "sve" ]; then
        cp "$ROOT/src/ttsort_neon.c" "$dir/ttsort_neon.inc"
        cp "$ROOT/src/ttsort_vec128.inc" "$dir/ttsort_vec128.inc"
        if [ "$bytes" = "4" ]; then
            cp "$ROOT/src/ttsort_vec128_32.inc" "$dir/ttsort_vec128_32.inc"
        else
            cp "$ROOT/src/ttsort_vec128_64.inc" "$dir/ttsort_vec128_64.inc"
        fi
        local neon_defs="#define ttsort_neon_int32             CRYPTO_NAMESPACE(neon_int32)
#define ttsort_neon_int32_down        CRYPTO_NAMESPACE(neon_int32_down)
#define ttsort_neon_uint32            CRYPTO_NAMESPACE(neon_uint32)
#define ttsort_neon_uint32_down       CRYPTO_NAMESPACE(neon_uint32_down)
#define ttsort_neon_float32           CRYPTO_NAMESPACE(neon_float32)
#define ttsort_neon_float32_down      CRYPTO_NAMESPACE(neon_float32_down)
#define ttsort_neon_int64             CRYPTO_NAMESPACE(neon_int64)
#define ttsort_neon_int64_down        CRYPTO_NAMESPACE(neon_int64_down)
#define ttsort_neon_uint64            CRYPTO_NAMESPACE(neon_uint64)
#define ttsort_neon_uint64_down       CRYPTO_NAMESPACE(neon_uint64_down)
#define ttsort_neon_float64           CRYPTO_NAMESPACE(neon_float64)
#define ttsort_neon_float64_down      CRYPTO_NAMESPACE(neon_float64_down)"
        extra_defs="#define ttsort_sve_is_pow2_vl CRYPTO_NAMESPACE(sve_is_pow2_vl)
#define ttsort_sve_vl_words CRYPTO_NAMESPACE(sve_vl_words)
${neon_defs}"
        fb_decl="TTSORT_INTERNAL void ttsort_neon_${prim}(${ctype} *x, long long n);"
        if [ "$bytes" = "4" ]; then
            call_body="if (ttsort_sve_is_pow2_vl() && ttsort_sve_vl_words() >= 8) ${fn}((${ctype} *)array, n);
    else ttsort_neon_${prim}((${ctype} *)array, n);"
        else
            call_body="if (ttsort_sve_is_pow2_vl()) ${fn}((${ctype} *)array, n);
    else ttsort_neon_${prim}((${ctype} *)array, n);"
        fi
        cat > "$dir/neon_fallback.c" <<EOF
/* NEON non-power-of-2 VL fallback companion TU for ttsort (${prim}/${impl}). */
${guard}
#include "crypto_sort.h"
#ifndef CRYPTO_NAMESPACE
#define CRYPTO_NAMESPACE(s) ttsort_sc_${prim}_${impl}_##s
#endif
#define TTSORT_SUPERCOP_ONLY 1
#define TTSORT_SUPERCOP_${prim_upper}_ONLY 1
#define ttsort_optblocker_32 CRYPTO_NAMESPACE(ob32)
#define ttsort_optblocker_64 CRYPTO_NAMESPACE(ob64)
${neon_defs}
#include "ttsort_neon.inc"
EOF
    elif [ "$backend" = "rvv" ]; then
        cp "$ROOT/src/ttsort_portable.c" "$dir/ttsort_portable.inc"
        local port_defs="#define ttsort_portable_int32             CRYPTO_NAMESPACE(portable_int32)
#define ttsort_portable_int32_down        CRYPTO_NAMESPACE(portable_int32_down)
#define ttsort_portable_uint32            CRYPTO_NAMESPACE(portable_uint32)
#define ttsort_portable_uint32_down       CRYPTO_NAMESPACE(portable_uint32_down)
#define ttsort_portable_float32           CRYPTO_NAMESPACE(portable_float32)
#define ttsort_portable_float32_down      CRYPTO_NAMESPACE(portable_float32_down)
#define ttsort_portable_int64             CRYPTO_NAMESPACE(portable_int64)
#define ttsort_portable_int64_down        CRYPTO_NAMESPACE(portable_int64_down)
#define ttsort_portable_uint64            CRYPTO_NAMESPACE(portable_uint64)
#define ttsort_portable_uint64_down       CRYPTO_NAMESPACE(portable_uint64_down)
#define ttsort_portable_float64           CRYPTO_NAMESPACE(portable_float64)
#define ttsort_portable_float64_down      CRYPTO_NAMESPACE(portable_float64_down)"
        extra_defs="#define ttsort_rvv_is_pow2_vl CRYPTO_NAMESPACE(rvv_is_pow2_vl)
${port_defs}"
        fb_decl="TTSORT_INTERNAL void ttsort_portable_${prim}(${ctype} *x, long long n);"
        call_body="if (ttsort_rvv_is_pow2_vl()) ${fn}((${ctype} *)array, n);
    else ttsort_portable_${prim}((${ctype} *)array, n);"
        cat > "$dir/portable_fallback.c" <<EOF
/* Portable non-power-of-2 VL fallback companion TU for ttsort (${prim}/${impl}). */
${guard}
#include "crypto_sort.h"
#ifndef CRYPTO_NAMESPACE
#define CRYPTO_NAMESPACE(s) ttsort_sc_${prim}_${impl}_##s
#endif
#define TTSORT_SUPERCOP_ONLY 1
#define ttsort_optblocker_32 CRYPTO_NAMESPACE(ob32)
#define ttsort_optblocker_64 CRYPTO_NAMESPACE(ob64)
${port_defs}
#include "ttsort_portable.inc"
EOF
    fi
    if [ "$backend" = "avx2" ]; then
        if [ "$bytes" = "8" ]; then
            extra_defs="#define ttsort_avx2_amd_int64         CRYPTO_NAMESPACE(avx2_amd_int64)
#define ttsort_avx2_amd_int64_down    CRYPTO_NAMESPACE(avx2_amd_int64_down)
#define ttsort_avx2_amd_uint64        CRYPTO_NAMESPACE(avx2_amd_uint64)
#define ttsort_avx2_amd_uint64_down   CRYPTO_NAMESPACE(avx2_amd_uint64_down)
#define ttsort_avx2_amd_float64       CRYPTO_NAMESPACE(avx2_amd_float64)
#define ttsort_avx2_amd_float64_down  CRYPTO_NAMESPACE(avx2_amd_float64_down)"
            fb_decl="static int ttsort_sc_is_amd(void) {
    static int cached = -1;
    int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (v < 0) {
        unsigned int a = 0, b = 0, c = 0, d = 0;
        __asm__(\"cpuid\" : \"=a\"(a), \"=b\"(b), \"=c\"(c), \"=d\"(d) : \"a\"(0), \"c\"(0));
        (void)a;
        v = (((b ^ 0x68747541u) | (d ^ 0x69746e65u) | (c ^ 0x444d4163u)) == 0u);
        __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
    }
    return v;
}"
            call_body="if (ttsort_sc_is_amd()) ttsort_avx2_amd_${prim}((${ctype} *)array, n);
    else ${fn}((${ctype} *)array, n);"
        fi
    fi
    if [ "$backend" = "avx512" ] && { [ "$prim" = "int32" ] || [ "$prim" = "uint32" ]; }; then
        cp "$ROOT/src/ttsort_avx2.c" "$dir/ttsort_avx2.inc"
        extra_defs="#define TTSORT_ENABLE_AVX2 1
#define ttsort_avx2_int32             CRYPTO_NAMESPACE(avx2_int32)
#define ttsort_avx2_int32_down        CRYPTO_NAMESPACE(avx2_int32_down)
#define ttsort_avx2_uint32            CRYPTO_NAMESPACE(avx2_uint32)
#define ttsort_avx2_uint32_down       CRYPTO_NAMESPACE(avx2_uint32_down)
#define ttsort_avx2_float32           CRYPTO_NAMESPACE(avx2_float32)
#define ttsort_avx2_float32_down      CRYPTO_NAMESPACE(avx2_float32_down)"

        cat > "$dir/avx2_small.c" <<EOF
/* AVX2 small-N companion TU for ttsort (${prim}/${impl}). */
${guard}
#include "crypto_sort.h"
#ifndef CRYPTO_NAMESPACE
#define CRYPTO_NAMESPACE(s) ttsort_sc_${prim}_${impl}_##s
#endif
#define TTSORT_SUPERCOP_ONLY 1
#define TTSORT_SUPERCOP_${prim_upper}_ONLY 1
#define ttsort_optblocker_32 CRYPTO_NAMESPACE(ob32)
#define ttsort_optblocker_64 CRYPTO_NAMESPACE(ob64)
${extra_defs}
#include "ttsort_avx2.inc"
EOF
    fi

    local optblocker_defs="volatile uint32_t ttsort_optblocker_32 = 0;
volatile uint64_t ttsort_optblocker_64 = 0;"
    if [ "$backend" = "portable" ] || [ "$backend" = "rvv" ]; then
        optblocker_defs=""
    fi

    cat > "$dir/sort.c" <<EOF
/*
 * ttsort (${prim}/${impl}) - Constant-time SIMD sort.
 * https://github.com/sortforge/ttsort (MIT OR Apache-2.0)
 */
${guard}
#include "crypto_sort.h"

#ifndef CRYPTO_NAMESPACE
#define CRYPTO_NAMESPACE(s) ttsort_sc_${prim}_${impl}_##s
#endif

/* Namespace all internal symbols to avoid link collisions across SUPERCOP. */
#define TTSORT_SUPERCOP_ONLY 1
#define TTSORT_SUPERCOP_${prim_upper}_ONLY 1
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
${fb_decl}

${optblocker_defs}

void crypto_sort(void *array, long long n) {
    ${call_body}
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

GUARD_SSE42='#if !defined(__SSE4_2__)
#error "ttsortsse42 requires SSE4.2 (-msse4.2 / -march=native)"
#endif'

GUARD_NEON='#if !defined(__aarch64__) && !defined(_M_ARM64)
#error "ttsortneon requires AArch64 NEON"
#endif'

GUARD_SVE='#if !defined(__aarch64__) || !defined(__ARM_FEATURE_SVE)
#error "ttsortsve requires AArch64 SVE (-march=armv8-a+sve)"
#endif'

GUARD_RVV='#if !defined(__riscv) || (__riscv_xlen != 64) || !defined(__riscv_v)
#error "ttsortrvv requires RV64GCV (-march=rv64gcv)"
#endif'

emit_impl_16 "ttsortavx2"     "avx2"     2 "amd64 avx2"                  "$GUARD_AVX2"      "#include <immintrin.h>"
emit_impl_16 "ttsortavx512"   "avx512"   3 "amd64 avx512f avx512bw"      "$GUARD_AVX512_16" "#include <immintrin.h>"
emit_impl_16 "ttsortsse42"    "sse42"    5 "amd64 sse42"                 "$GUARD_SSE42"     "#include <nmmintrin.h>"
emit_impl_16 "ttsortneon"     "neon"     4 "aarch64"                     "$GUARD_NEON"      "#include <arm_neon.h>"
emit_impl_16 "ttsortsve"      "sve"      7 "aarch64 sve"                 "$GUARD_SVE"       "#include <arm_sve.h>"
emit_impl_16 "ttsortrvv"      "rvv"      8 "riscv64 rvv"                 "$GUARD_RVV"       "#include <riscv_vector.h>"
emit_impl_16 "ttsortportable" "portable" 1 ""                            ""                 ""

for spec in "int32:4:int32_t" "uint32:4:uint32_t" "int64:8:int64_t" "uint64:8:uint64_t"; do
    IFS=: read -r prim bytes ctype <<< "$spec"
    avx512_arch="amd64 avx2 avx512f avx512vl avx512dq"
    emit_impl "$prim" "$bytes" "$ctype" "ttsortavx2" "avx2" "amd64 avx2" "$GUARD_AVX2" "ttsort_avx2_${prim}"
    emit_impl "$prim" "$bytes" "$ctype" "ttsortavx512" "avx512" "$avx512_arch" "$GUARD_AVX512" "ttsort_avx512_${prim}"
    emit_impl "$prim" "$bytes" "$ctype" "ttsortsse42" "sse42" "amd64 sse42" "$GUARD_SSE42" "ttsort_sse42_${prim}"
    emit_impl "$prim" "$bytes" "$ctype" "ttsortneon" "neon" "aarch64" "$GUARD_NEON" "ttsort_neon_${prim}"
    emit_impl "$prim" "$bytes" "$ctype" "ttsortsve" "sve" "aarch64 sve" "$GUARD_SVE" "ttsort_sve_${prim}"
    emit_impl "$prim" "$bytes" "$ctype" "ttsortrvv" "rvv" "riscv64 rvv" "$GUARD_RVV" "ttsort_rvv_${prim}"
    emit_impl "$prim" "$bytes" "$ctype" "ttsortportable" "portable" "" "" "ttsort_portable_${prim}"
done

if [ -n "$TARBALL" ]; then
    mkdir -p "$(dirname "$TARBALL")"
    tar -C "$OUT" -czf "$TARBALL" crypto_sort
    echo "Exported SUPERCOP tarball: $TARBALL"
else
    echo "Exported SUPERCOP tree: $OUT/crypto_sort"
fi
