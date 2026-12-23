#!/usr/bin/env python3
"""
Deterministic static disassembly performance-regression auditor for ttsort object files.

Catches compiler register-spill blowups and accidental NOINLINE calls in hot SIMD kernels:
  1. Zero vector stack memory ops in AVX2/AVX-512 straight-line SIMD leaves and VPM core
     loops (`_vf4_4_reg`, `_vf4_4_blk`, `_vs8`, `_vs16`, `_vm4_2`, `_vm4_4`, `_sort_8/16/32`,
     `_sort_16/32/64_up`, `_V_8/16/32/64`), including folded vector ALU stack operands.
  2. Tight vector & GPR stack-operand ceilings on AVX2 `r1_3st8` / `r2_3st8` and
     `select32_4b` / `select64_4b` across both GCC and Clang.
  3. Zero `cmp_outer_bytes` calls inside `cmp_pow2_small_bytes`.
  4. Frame-pointer-aware `%rbp` classification (does not miscount `%rbp` used as an
     ordinary pointer when no frame pointer is established), compiler clone suffix
     normalization (`.constprop.0`, `.isra.0`, `.part.0`), and required-kernel presence
     checks for known backend object files.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys

# Memory-operand matchers (never match register-only moves like `mov %rsp, %rbp`).
RSP_MEM_RE = re.compile(r"\([^)]*%rsp[^)]*\)")
RBP_MEM_RE = re.compile(r"\([^)]*%rbp[^)]*\)")
FRAME_PTR_SETUP_RE = re.compile(r"\bmov[ql]?\s+%rsp\s*,\s*%rbp\b")
LEA_RE = re.compile(r"\blea[qlw]?\b")
VEC_REG_RE = re.compile(r"%[xyz]mm\d+\b")

X86_CALL_TARGET_RE = re.compile(r"\bcall[q]?\b.*<([^+>]+)")
RELOC_SYM_RE = re.compile(r"R_[A-Z0-9_]+\s+([A-Za-z0-9_.$]+)")
CLONE_SUFFIX_RE = re.compile(r"\.(?:constprop|isra|part|cold|lto_priv)\b.*$")

# Functions on 3-address x86-64 AVX2/AVX-512 that must have strictly 0 vector stack ops.
STRICT_ZERO_VEC_SPILL_SUFFIXES = (
    "_vf4_4_reg",
    "_vf4_4_blk",
    "_vf4_2_reg",
    "_vf4_2_blk",
    "_vf2_8_reg",
    "_vs6",
    "_vs8",
    "_vs12",
    "_vs16",
    "_vm4_2",
    "_vm4_3",
    "_vm4_4",
    "_vm2_6",
    "_vm2_12",
    "_vmerge_16",
    "_st3",
    "_sort_16_up",
    "_sort_32_up",
    "_sort_64_up",
    "_sort_8",
    "_sort_16",
    "_sort_32",
    "_V_8",
    "_V_16",
    "_V_32",
    "_V_64",
)

# AArch64 Q/V-register stack-spill matchers (excludes d8..d15 AAPCS64 callee-saved saves).
A64_STACK_MEM_RE = re.compile(r"\[(?:sp|x29)\b")
A64_MEM_OP_RE = re.compile(r"\b(?:str|ldr|stp|ldp|stur|ldur|st[1234]|ld[1234])\b")
A64_QREG_RE = re.compile(r"\b[qv]\d+\b")

A64_STRICT_ZERO_Q_SPILL_SUFFIXES = STRICT_ZERO_VEC_SPILL_SUFFIXES + (
    "_V_128",
    "_sort_96",
    "_sort_128",
    "_sort_192",
    "_sort_256",
    "_vmerge16_transpose_out",
    "_r1_3st8",
    "_r2_3st8",
    "_r4_3st8",
    "_r2_4st16",
    "_r4_4st16",
    "_r1_st6",
    "_r2_st6",
    "_r4_st6",
    "_r1_st12",
    "_r2_st12",
    "_r4_st12",
)

A64_STRICT_ZERO_Q_SPILL_NAMES = frozenset({
    "ttn32_r1_4st16",
    "ttn32_u_r1_4st16",
    "ttn64_r1_4st16",
    "ttn64_u_r1_4st16",
})

A64_Q_SPILL_CEILING_RULES: list[tuple[re.Pattern[str], int, str]] = [
    (re.compile(r"^ttn16_r1_4st16$"), 8, "NEON int16 r1_4st16 16-reg 4-stage pass"),
    (re.compile(r"^ttn16_V_256$"), 4, "NEON int16 fused V_256"),
    (re.compile(r"^ttn32(?:_u)?_sort_64$"), 2, "NEON 32-bit 16-reg sort_64"),
    (re.compile(r"^ttsort_(?:neon|portable)_(?:s128|kv32|kv64|kv3264)_v(?:f4_4_reg|f4_4_blk|m4_2|s8)$"), 32, "two-register-row VPM kernel"),
    # GCC 13 stays within 48. Clang 18 spills more of the 16-row windows.
    (re.compile(r"^ttsort_(?:neon|portable)_(?:s128|kv32|kv64|kv3264)_vm4_4$"), 112, "two-register-row column merge"),
    (re.compile(r"^ttsort_(?:neon|portable)_(?:s128|kv32|kv64|kv3264)_vs16$"), 136, "two-register-row column sort"),
]

# 2-address SSE4.2 prefixes where a few movdqa stack reloads are expected on 16-reg ISAs.
RELAXED_VEC_PREFIXES = ("tts32_", "tts64_")

# 128-bit elements and key-value pairs take two registers per row, so the 7- to 13-row VPM windows cannot stay
# in 16 registers. These kernels are checked against ceilings below instead of zero.
PAIR_ROW_KERNEL_RE = re.compile(r"^ttsort_[a-z0-9]+_(?:s128|kv32|kv64|kv3264)_v(?:f4_4_reg|f4_4_blk|m4_2|m4_4|s8|s16)$")

# Per-pattern ceilings (max_vec_stack_ops, max_gpr_stack_ops), calibrated across GCC 13/14 and Clang 18-23.
CEILING_RULES: list[tuple[re.Pattern[str], int, int, str]] = [
    (re.compile(r"^tt64_r[12]_3st8$"), 16, 30, "AVX2 Intel int64 3st8 staged pass"),
    (re.compile(r"^tt64a_r[12]_3st8$"), 48, 30, "AVX2 AMD int64 3st8 staged pass"),
    # One-hot selection keeps its 16 carry-save counter planes on the stack, so loads and stores there are expected.
    (re.compile(r"^ttsort_avx512_select(?:16|32|64)_onehot$"), 288, 68, "AVX-512 one-hot selection"),
    (re.compile(r"^ttsort_avx2_select(?:32|64)_onehot$"), 368, 60, "AVX2 one-hot selection"),
    (re.compile(r"^ttsort_sse42_select(?:32|64)_4b$"), 48, 85, "SSE4.2 4-bit bit-sliced selection"),
    (re.compile(r"^ttsort_avx512_s128_v(?:f4_4_reg|f4_4_blk|m4_2|m4_4|s8|s16)$"), 4, 40, "AVX-512 128-bit VPM kernel"),
    (re.compile(r"^ttsort_(?:avx2|sse42|portable)_s128_vf4_4_(?:reg|blk)$"), 48, 60, "16-reg 128-bit streaming merge"),
    (re.compile(r"^ttsort_(?:avx2|sse42|portable)_s128_v(?:m4_2|m4_4|s8)$"), 84, 60, "16-reg 128-bit column merge"),
    (re.compile(r"^ttsort_(?:avx2|sse42|portable)_s128_vs16$"), 168, 60, "16-reg 128-bit column sort"),
    # Key and value rows are addressed separately, so Clang keeps more row pointers on the stack.
    (re.compile(r"^ttsort_avx512_kv(?:32|64|3264)_v(?:f4_4_reg|f4_4_blk|m4_2|m4_4|s8|s16)$"), 4, 112, "AVX-512 key-value VPM kernel"),
    (re.compile(r"^ttsort_(?:avx2|sse42)_kv(?:32|64|3264)_vf4_4_(?:reg|blk)$"), 48, 112, "16-reg key-value streaming merge"),
    (re.compile(r"^ttsort_(?:avx2|sse42)_kv(?:32|64|3264)_v(?:m4_2|m4_4|s8)$"), 56, 112, "16-reg key-value column merge"),
    (re.compile(r"^ttsort_(?:avx2|sse42)_kv(?:32|64|3264)_vs16$"), 120, 112, "16-reg key-value column sort"),
]

# Expected kernel families that must appear in known backend object files (prevents silent skips).
REQUIRED_KERNEL_SUBSTRINGS: dict[str, tuple[str, ...]] = {
    "ttsort_avx2.o": ("_vf4_4_reg", "tt64_r1_3st8", "tt64a_r1_3st8", "_select32_onehot", "_cmp_pow2_small_bytes"),
    "ttsort_avx512.o": ("_vf4_4_reg", "_vf4_4_blk", "_select32_onehot", "_cmp_pow2_small_bytes"),
    "ttsort_sse42.o": ("_select32_4b", "_cmp_pow2_small_bytes"),
    "ttsort_neon.o": (
        "_vf4_4_reg",
        "_r1_4st16",
        "_r1_st12",
        "_V_128",
        "_V_256",
        "_vmerge16_transpose_out",
        "_cmp_pow2_small_bytes",
    ),
}


def normalize_sym(sym: str) -> str:
    if sym.startswith("_tt"):
        sym = sym[1:]
    return CLONE_SUFFIX_RE.sub("", sym)


def parse_functions(disasm: str) -> dict[str, list[str]]:
    funcs: dict[str, list[str]] = {}
    cur: str | None = None
    for line in disasm.splitlines():
        m = re.match(r"^[0-9a-fA-F]+\s+<([^>]+)>:", line)
        if m:
            cur = normalize_sym(m.group(1))
            funcs.setdefault(cur, [])
        elif cur is not None:
            funcs[cur].append(line)
    return funcs


def detect_arch(disasm: str) -> str:
    head = "\n".join(disasm.splitlines()[:40]).lower()
    if "x86-64" in head or "x86_64" in head or "elf64-x86-64" in head or "mach-o 64-bit x86-64" in head:
        return "x86_64"
    if "aarch64" in head or "arm64" in head:
        return "aarch64"
    return "other"


def has_frame_pointer(lines: list[str]) -> bool:
    for ln in lines[:16]:
        if FRAME_PTR_SETUP_RE.search(ln):
            return True
    return False


def audit_disasm(label: str, disasm: str) -> tuple[bool, list[str], int]:
    arch = detect_arch(disasm)
    funcs = parse_functions(disasm)
    errs: list[str] = []
    checked = 0

    if arch == "aarch64":
        base_obj = os.path.basename(label)
        for req in REQUIRED_KERNEL_SUBSTRINGS.get(base_obj, ()):
            if not any(req in fn for fn in funcs):
                errs.append(f"{base_obj}: required perf-gated kernel matching '{req}' not found")
        for name, lines in funcs.items():
            q_ops = 0
            for ln in lines:
                if A64_STACK_MEM_RE.search(ln) and A64_MEM_OP_RE.search(ln) and A64_QREG_RE.search(ln):
                    q_ops += 1
            relaxed = name.startswith(RELAXED_VEC_PREFIXES) or any(
                pat.search(name) for pat, _, _ in A64_Q_SPILL_CEILING_RULES
            )
            if name in A64_STRICT_ZERO_Q_SPILL_NAMES or (
                not relaxed and any(name.endswith(sfx) for sfx in A64_STRICT_ZERO_Q_SPILL_SUFFIXES)
            ):
                checked += 1
                if q_ops > 0:
                    errs.append(
                        f"{name}: {q_ops} AArch64 Q-register stack op(s) (expected 0 on 32-reg NEON core kernel)"
                    )
            for pat, max_q, desc in A64_Q_SPILL_CEILING_RULES:
                if pat.search(name):
                    checked += 1
                    if q_ops > max_q:
                        errs.append(f"{name} ({desc}): {q_ops} AArch64 Q-register stack ops > ceiling {max_q}")
            if name.endswith("_cmp_pow2_small_bytes"):
                checked += 1
                for ln in lines:
                    if "cmp_outer_bytes" in ln:
                        errs.append(f"{name}: forbidden call to cmp_outer_bytes in hot small leaf")
                        break
        return (len(errs) == 0), errs, checked

    if arch != "x86_64":
        for name, lines in funcs.items():
            if name.endswith("_cmp_pow2_small_bytes"):
                checked += 1
                for ln in lines:
                    if "cmp_outer_bytes" in ln:
                        errs.append(f"{name}: forbidden call to cmp_outer_bytes in hot small leaf")
                        break
        return (len(errs) == 0), errs, checked

    # Verify required kernel families were not stripped or renamed silently.
    base_obj = os.path.basename(label)
    for req in REQUIRED_KERNEL_SUBSTRINGS.get(base_obj, ()):
        if not any(req in fn for fn in funcs):
            errs.append(f"{base_obj}: required perf-gated kernel matching '{req}' not found")

    for name, lines in funcs.items():
        use_fp = has_frame_pointer(lines)
        vec_ops = 0
        gpr_ops = 0
        callees: set[str] = set()
        for ln in lines:
            if not LEA_RE.search(ln):
                is_stack_mem = bool(RSP_MEM_RE.search(ln) or (use_fp and RBP_MEM_RE.search(ln)))
                if is_stack_mem:
                    if VEC_REG_RE.search(ln):
                        vec_ops += 1
                    else:
                        gpr_ops += 1
            cm = X86_CALL_TARGET_RE.search(ln)
            if cm:
                tgt = normalize_sym(cm.group(1))
                if tgt != name:
                    callees.add(tgt)
            rm = RELOC_SYM_RE.search(ln)
            if rm:
                sym = normalize_sym(rm.group(1).split("-")[0])
                callees.add(sym)

        # Gate 1: strict 0 vector stack ops on AVX2/AVX-512 core leaves & VPM loops.
        if (
            not name.startswith(RELAXED_VEC_PREFIXES)
            and not PAIR_ROW_KERNEL_RE.match(name)
            and any(name.endswith(sfx) for sfx in STRICT_ZERO_VEC_SPILL_SUFFIXES)
        ):
            checked += 1
            if vec_ops > 0:
                errs.append(
                    f"{name}: {vec_ops} vector stack op(s) (expected 0 on AVX2/AVX-512 core kernel)"
                )

        # Gate 2: per-kernel spill ceilings (3st8, select32/64_4b).
        for pat, max_vec, max_gpr, desc in CEILING_RULES:
            if pat.search(name):
                checked += 1
                if vec_ops > max_vec:
                    errs.append(f"{name} ({desc}): {vec_ops} vector stack ops > ceiling {max_vec}")
                if gpr_ops > max_gpr:
                    errs.append(f"{name} ({desc}): {gpr_ops} GPR stack ops > ceiling {max_gpr}")

        # Gate 3: zero NOINLINE cmp_outer_bytes calls inside cmp_pow2_small_bytes.
        if name.endswith("_cmp_pow2_small_bytes"):
            checked += 1
            bad = [c for c in sorted(callees) if c.endswith("_cmp_outer_bytes")]
            if bad:
                errs.append(f"{name}: calls NOINLINE {', '.join(bad)} inside 16-element leaf")

    return (len(errs) == 0), errs, checked


def run_objdump(path: str) -> str:
    env_tool = os.environ.get("OBJDUMP")
    tool = (shutil.which(env_tool) if env_tool else None) or shutil.which("objdump") or shutil.which("llvm-objdump")
    if not tool:
        raise RuntimeError("objdump / llvm-objdump not found in PATH")
    return subprocess.check_output([tool, "-dr", path], text=True, stderr=subprocess.PIPE)


def self_test() -> int:
    fixtures = [
        (
            "x86-clean-ok",
            True,
            "file format elf64-x86-64\n"
            "0000000000000000 <tt64_vf4_4_reg>:\n"
            "   0: 55 push %rbp\n"
            "   1: c5 fd 6f 45 00 vmovdqu 0x0(%rbp),%ymm0\n"
            "0000000000000010 <ttsort_avx2_cmp_pow2_small_bytes>:\n"
            "  10: e8 00 00 00 00 call 15 <ttsort_avx2_cmp_pow2_small_bytes+0x5>\n"
            "      11: R_X86_64_PLT32 ttsort_avx2_cswap_generic_ob-0x4\n",
        ),
        (
            "x86-reg-only-fp-prologue-ok",
            True,
            "file format elf64-x86-64\n"
            "0000000000000000 <tt64_r1_3st8>:\n"
            "   0: 55 push %rbp\n"
            "   1: 48 89 e5 movq %rsp,%rbp\n"
            "   4: c5 fd 6f 07 vmovdqu (%rdi),%ymm0\n",
        ),
        (
            "x86-vf4-spill-fail",
            False,
            "file format elf64-x86-64\n"
            "0000000000000000 <tt32_vf4_4_reg>:\n"
            "   0: c5 fd 7f 44 24 20 vmovdqa %ymm0,0x20(%rsp)\n",
        ),
        (
            "x86-folded-vec-stack-op-fail",
            False,
            "file format elf64-x86-64\n"
            "0000000000000000 <tt32_vm4_4>:\n"
            "   0: c4 e2 7d 39 4c 24 40 vpminsd 0x40(%rsp),%ymm0,%ymm1\n",
        ),
        (
            "x86-constprop-suffix-fail",
            False,
            "file format elf64-x86-64\n"
            "0000000000000000 <tt32_vf4_4_reg.constprop.0>:\n"
            "   0: c5 fd 7f 44 24 20 vmovdqa %ymm0,0x20(%rsp)\n",
        ),
        (
            "x86-3st8-gpr-blowup-fail",
            False,
            "file format elf64-x86-64\n"
            "0000000000000000 <tt64_r1_3st8>:\n"
            + "".join(f"  {i:02x}: 48 89 44 24 {i*8:02x} mov %rax,0x{i*8:x}(%rsp)\n" for i in range(35)),
        ),
        (
            "x86-small-bytes-call-fail",
            False,
            "file format elf64-x86-64\n"
            "0000000000000000 <ttsort_avx2_cmp_pow2_small_bytes>:\n"
            "   0: e8 00 00 00 00 call 5 <ttsort_avx2_cmp_pow2_small_bytes+0x5>\n"
            "      1: R_X86_64_PLT32 ttsort_avx2_cmp_outer_bytes-0x4\n",
        ),
        (
            "ttsort_avx2.o",
            False,
            "file format elf64-x86-64\n"
            "0000000000000000 <unrelated_fn>:\n"
            "   0: c3 ret\n",
        ),
        (
            "aarch64-clean-ok",
            True,
            "file format elf64-littleaarch64\n"
            "0000000000000000 <ttn32_V_128>:\n"
            "   0: 6db827e8 stp d8, d9, [sp, #-64]!\n"
            "   4: ad400400 ldp q0, q1, [x0]\n"
            "   8: 4c000800 st4 {v0.4s-v3.4s}, [x0]\n"
            "   c: d65f03c0 ret\n",
        ),
        (
            "aarch64-qspill-fail",
            False,
            "file format elf64-littleaarch64\n"
            "0000000000000000 <ttn64_V_64>:\n"
            "   0: 3d8003e0 str q0, [sp]\n"
            "   4: d65f03c0 ret\n",
        ),
        (
            "ttsort_neon.o",
            False,
            "file format elf64-littleaarch64\n"
            "0000000000000000 <unrelated_fn>:\n"
            "   0: d65f03c0 ret\n",
        ),
    ]
    for name, want_ok, txt in fixtures:
        ok, errs, _ = audit_disasm(name, txt)
        if ok != want_ok:
            print(f"SELF-TEST FAIL [{name}]: got ok={ok}, expected {want_ok}, errs={errs}", file=sys.stderr)
            return 1
    print(f"PASS [audit_perf_gates self-test]: {len(fixtures)} fixtures verified")
    return 0


def main(argv: list[str]) -> int:
    if "--self-test" in argv:
        rc = self_test()
        objs = [a for a in argv[1:] if a != "--self-test"]
        if rc != 0 or not objs:
            return rc
    else:
        objs = argv[1:]

    if not objs:
        print("Usage: audit_perf_gates.py [--self-test] <obj1.o> [obj2.o ...]", file=sys.stderr)
        return 2

    failed = False
    for obj in objs:
        if not os.path.isfile(obj):
            print(f"FAIL [{obj}]: object file not found", file=sys.stderr)
            return 1
        disasm = run_objdump(obj)
        ok, errs, checked = audit_disasm(obj, disasm)
        if ok:
            print(f"PASS [{obj}]: {checked} perf-gated kernels clean (0 regressions)")
        else:
            failed = True
            print(f"FAIL [{obj}]: {len(errs)} perf gate violation(s):", file=sys.stderr)
            for e in errs:
                print(f"  - {e}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
