#!/usr/bin/env python3
"""
Automated binary constant-time disassembly auditor for ttsort object files
(Linux ELF and macOS Mach-O, x86-64 and ARM64).

Verifies:
  1. Non-empty disassembly and recognized architecture (x86_64 or aarch64; fails closed).
  2. Strict x86-64 constant-time mnemonic allowlist (rejects FP arithmetic/compare/convert,
     div/idiv, vpmaskmov*, gather/scatter, vpblendvb/vpcmpgtb, and any unexpected mnemonic).
  3. AArch64 forbidden FP/div instruction rejection (while allowing bit-transfer fmov).
  4. Fault-suppressing AVX-512 masked memory moves (`vmov* ... (%mem)...{%kN}`) are allowed
     ONLY in public-length tail helpers, never in secret-mask kernels (compact/select/kv/topk).
  5. Strict 0 conditional branches in straight-line SIMD leaves and <= 2 in direction leaves.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys

X86_PREFIXES = {
    "cs", "ds", "es", "fs", "gs", "ss",
    "lock", "rep", "repe", "repz", "repne", "repnz",
    "data16", "addr16", "bnd", "notrack",
    "{evex}", "{vex}", "{vex3}", "rex", "rex.w", "rex.r", "rex.x", "rex.b",
}

FORBIDDEN = {
    "vpmaskmovd", "vpmaskmovq", "vmaskmovps", "vmaskmovpd", "maskmovdqu",
    "div", "idiv", "divb", "idivb", "divw", "idivw", "divl", "idivl", "divq", "idivq",
    "sdiv", "udiv",
    "vpcmpgtb", "vpblendvb", "pblendvb",
}

# AArch64 forbidden FP arithmetic/compare/convert/div prefixes (fmov/fneg/fabs are bitwise, no FPSR/subnormal traps).
AARCH64_FORBIDDEN_RE = re.compile(
    r"^(sdiv|udiv|fadd|fsub|fmul|fdiv|fcmp|fccmp|fcm|fac|fsqrt|fcvt|"
    r"fmadd|fmsub|fnm|fmla|fmls|fmin|fmax|frecp|frsq|frint|fcsel|scvtf|ucvtf)"
)

# Curated x86-64 constant-time mnemonic allowlist (AT&T and Intel syntax).
X86_ALLOWED_RE = re.compile(
    r"^("
    r"(mov|movs|movz|movabs|movbe|lea|xchg|push|pop|leave|ret|call|nop|endbr64|cpuid|xgetbv|"
    r"add|adc|sub|sbb|inc|dec|neg|not|and|or|xor|imul|mul|cmp|test|"
    r"shl|shr|sal|sar|rol|ror|shld|shrd|bt|bts|btr|btc|bsf|bsr|tzcnt|lzcnt|popcnt|bswap|"
    r"andn|blsi|blsr|blsmsk|bextr|bzhi|mulx|rorx|sarx|shlx|shrx|"
    r"cdq|cqo|cdqe|cltd|cltq|cqto|cwde|cbtw|cwtl|cbw|cwd|"
    r"stos|movs|lods|scas|cmps)[bwlq]{0,2}"
    r"|cmov[a-z]{1,2}[wlq]?"
    r"|set[a-z]{1,2}"
    r"|j[a-z]{1,3}"
    r"|ud2|int3"
    r"|k(mov|add|and|andn|or|xor|xnor|not|shiftl|shiftr|test|ortest|unpck)[bwqdg]{1,3}"
    r"|(movd|movq|movdqa|movdqu|movaps|movapd|movups|movupd|movss|movsd|"
    r"movhlps|movlhps|movhps|movlps|movhpd|movlpd|movmskps|movmskpd|pmovmskb|"
    r"shufps|shufpd|unpcklps|unpckhps|unpcklpd|unpckhpd|andps|andpd|andnps|andnpd|orps|orpd|xorps|xorpd|"
    r"blendps|blendpd|blendvps|blendvpd|insertps|extractps)"
    r"|p(add|sub|hadd|hsub|and|andn|or|xor|min|max|cmpeq|cmpgt|shuf|unpck|alignr|sll|srl|sra|extr|insr|movsx|movzx|sad|blendw|madd|mul|abs|avg)[a-z0-9]*"
    r"|v?pack(ss|us)(wb|dw)"
    r"|v(zeroupper|zeroall|"
    r"movd|movq|movdqa|movdqa32|movdqa64|movdqu|movdqu8|movdqu16|movdqu32|movdqu64|"
    r"movaps|movapd|movups|movupd|movss|movsd|movhlps|movlhps|movhps|movlps|movhpd|movlpd|"
    r"movmskps|movmskpd|broadcastss|broadcastsd|broadcastf128|broadcasti128|"
    r"broadcastf32x[248]|broadcastf64x[24]|broadcasti32x[248]|broadcasti64x[24]|"
    r"shufps|shufpd|shufi32x4|shufi64x2|shuff32x4|shuff64x2|"
    r"unpcklps|unpckhps|unpcklpd|unpckhpd|andps|andpd|andnps|andnpd|orps|orpd|xorps|xorpd|"
    r"blendps|blendpd|blendvps|blendvpd|"
    r"extracti128|extracti32x4|extracti32x8|extracti64x2|extracti64x4|extractf128|extractf32x4|extractf64x2|"
    r"inserti128|inserti32x4|inserti32x8|inserti64x2|inserti64x4|insertf128|insertf32x4|insertf64x2|"
    r"perm2i128|perm2f128|permd|permq|permw|permb|permps|permpd|permi2[wdqb]|permi2p[sd]|permt2[wdqb]|permt2p[sd]|permilps|permilpd|"
    r"align[dq])"
    r"|vp(add|sub|hadd|hsub|and|andn|or|xor|ternlog|min|max|cmp|test|shuf|unpck|alignr|sll|srl|sra|rol|ror|"
    r"extr|insr|movsx|movzx|movmskb|movm2|movd2|movq2|movw2|movb2|mov[dwqb]b|mov[dq]w|movqd|"
    r"broadcast|sad|blend[dwm]|madd|mul|compress|expand|popcnt|abs|conflict)[a-z0-9]*"
    r")$"
)

MASKED_VMOV_RE = re.compile(r"^vmov(dqu|dqa|ap|up)")
OPMASK_OPERAND_RE = re.compile(r"\{%?k[1-7]\}")
MEM_OPERAND_RE = re.compile(r"[(\[]")

# Public-length tail helpers where fault-suppressing AVX-512 masked loads/stores use public `n % W`.
PUBLIC_MASKED_MEM_SUBSTRS = (
    "_vtail_masked", "_sort_pad", "_sort_8to16", "_sort_16to32", "_sort_32to64",
    "_sort_64to128", "_merge_128to256", "_3stage_bdy_",
)
PUBLIC_MASKED_MEM_EXACT = {
    "ttsort_avx512_int32", "ttsort_avx512_uint32", "ttsort_avx512_float32",
    "ttsort_avx512_int32_down", "ttsort_avx512_uint32_down", "ttsort_avx512_float32_down",
    "ttsort_avx512_int64", "ttsort_avx512_uint64", "ttsort_avx512_float64",
    "ttsort_avx512_int64_down", "ttsort_avx512_uint64_down", "ttsort_avx512_float64_down",
    "ttsort_int32", "ttsort_uint32", "ttsort_float32",
    "ttsort_int32_down", "ttsort_uint32_down", "ttsort_float32_down",
    "ttsort_int64", "ttsort_uint64", "ttsort_float64",
    "ttsort_int64_down", "ttsort_uint64_down", "ttsort_float64_down",
}

STRICT_ZERO_BRANCH_SUBSTRS = (
    "_vs8", "_vs16", "_vmerge_8",
    "_sort_16_up", "_sort_32_up", "_sort_64_up", "_sort_128_up",
    "_tk_vs16_copy", "_tk_vs16_min_acc", "_tk_s8_16_min_acc",
    "_tk_v8_mem", "_tk_v16_inplace", "_tk_v32_inplace", "_tk_fold8",
    "_minterm_accum_tail",
)

DIR_LEAF_SUBSTRS = (
    "_sort_8", "_sort_16", "_sort_32", "_sort_64", "_sort_128",
    "_V_8", "_V_16", "_V_32", "_V_64", "_V_128", "_leaf_64",
    "_pk64_v8_mem", "_pk64_merge16", "_u64_v8_mem", "_u64_merge16",
    "_tk_sort64_blk", "_tk_fold64", "_pick_nibble",
)

SYM_ANGLE_RE = re.compile(r"<([^>]+)>:\s*$")
SYM_BARE_RE = re.compile(r"^([A-Za-z_.$][A-Za-z0-9_.$]*):\s*$")
ADDR_PREFIX_RE = re.compile(r"^[0-9a-fA-F]+:")


def detect_arch(disasm: str) -> str:
    for line in disasm.splitlines()[:25]:
        low = line.lower()
        if "x86-64" in low or "x86_64" in low or "i386:x86-64" in low:
            return "x86_64"
        if "aarch64" in low or "arm64" in low:
            return "aarch64"
    return "unknown"


def parse_instruction(line: str) -> tuple[str, str] | None:
    """Parse (mnemonic, operands) from GNU objdump or LLVM/macOS objdump disassembly line."""
    if "\t" not in line:
        return None
    parts = line.split("\t")
    col0 = parts[0].strip()
    if not ADDR_PREFIX_RE.match(col0):
        return None
    # Structural split: GNU objdump ends col0 with `addr:` and puts raw bytes in parts[1];
    # LLVM/macOS objdump puts `addr: bytes` in col0 and the mnemonic directly in parts[1].
    if col0.endswith(":"):
        if len(parts) < 3:
            return None  # GNU wrapped hex-byte continuation line
        text = "\t".join(parts[2:]).strip()
    else:
        text = "\t".join(parts[1:]).strip()
    if not text:
        return None
    toks = text.split(None, 1)
    # Strip x86 prefixes ({evex}, rex, data16, etc.) one token at a time.
    while toks and toks[0].lower() in X86_PREFIXES:
        if len(toks) == 1:
            return None
        toks = toks[1].split(None, 1)
    if not toks:
        return None
    ins = toks[0].lower()
    ops = toks[1].strip() if len(toks) > 1 else ""
    return ins, ops


def is_cond_branch(ins: str) -> bool:
    if ins in ("jmp", "jmpq", "b", "bl", "blr", "br", "brx"):
        return False
    return ins.startswith(("j", "cbz", "cbnz", "tbz", "tbnz", "b."))


def is_allowed_mnemonic(arch: str, ins: str) -> bool:
    if ins in FORBIDDEN:
        return False
    if arch == "x86_64":
        return X86_ALLOWED_RE.match(ins) is not None
    if arch == "aarch64":
        return AARCH64_FORBIDDEN_RE.match(ins) is None
    return False


def is_public_masked_mem_fn(fn: str) -> bool:
    base = fn.split(".", 1)[0]
    if base in PUBLIC_MASKED_MEM_EXACT:
        return True
    return any(s in base for s in PUBLIC_MASKED_MEM_SUBSTRS)


def audit_disasm(path: str, out: str) -> bool:
    arch = detect_arch(out)
    if arch == "unknown":
        print(f"FAIL [{path}]: unrecognized disassembly architecture")
        return False

    cur = None
    disallowed_hits: list[tuple[str, str, str]] = []
    masked_mem_hits: list[tuple[str, str, str]] = []
    strict_branches: dict[str, int] = {}
    dir_branches: dict[str, int] = {}
    strict_seen = 0
    total_insns = 0

    for line in out.splitlines():
        m = SYM_ANGLE_RE.search(line)
        if m:
            cur = m.group(1).lstrip("_")
            if any(s in cur for s in STRICT_ZERO_BRANCH_SUBSTRS):
                strict_seen += 1
            continue
        m = SYM_BARE_RE.match(line)
        if m:
            cur = m.group(1).lstrip("_")
            if any(s in cur for s in STRICT_ZERO_BRANCH_SUBSTRS):
                strict_seen += 1
            continue
        if cur is None:
            continue
        parsed = parse_instruction(line)
        if parsed is None:
            continue
        ins, ops = parsed
        total_insns += 1
        if not is_allowed_mnemonic(arch, ins):
            disallowed_hits.append((cur, ins, line.strip()))
        if (
            arch == "x86_64"
            and MASKED_VMOV_RE.match(ins)
            and OPMASK_OPERAND_RE.search(ops)
            and MEM_OPERAND_RE.search(ops)
            and not is_public_masked_mem_fn(cur)
        ):
            masked_mem_hits.append((cur, ins, line.strip()))
        if is_cond_branch(ins):
            if any(s in cur for s in STRICT_ZERO_BRANCH_SUBSTRS):
                strict_branches[cur] = strict_branches.get(cur, 0) + 1
            elif any(s in cur for s in DIR_LEAF_SUBSTRS):
                dir_branches[cur] = dir_branches.get(cur, 0) + 1

    ok = True
    if total_insns == 0:
        print(f"FAIL [{path}]: parsed 0 instructions (objdump format mismatch?)")
        return False
    if disallowed_hits:
        ok = False
        print(f"FAIL [{path}]: {len(disallowed_hits)} disallowed instruction(s) [{arch}]:")
        for fn, ins, raw in disallowed_hits[:10]:
            print(f"  {fn}: {ins}  ({raw})")
    if masked_mem_hits:
        ok = False
        print(f"FAIL [{path}]: {len(masked_mem_hits)} masked memory vmov(s) outside public tail helpers:")
        for fn, ins, raw in masked_mem_hits[:10]:
            print(f"  {fn}: {ins}  ({raw})")
    for fn, cnt in sorted(strict_branches.items()):
        ok = False
        print(f"FAIL [{path}]: straight-line leaf `{fn}` has {cnt} conditional branch(es) (expected 0)")
    for fn, cnt in sorted(dir_branches.items()):
        if cnt > 2:
            ok = False
            print(f"FAIL [{path}]: fixed leaf `{fn}` has {cnt} conditional branches (> 2)")

    if ok:
        mode = f"{arch} allowlist" if arch == "x86_64" else f"{arch} audit"
        if strict_seen > 0:
            print(
                f"PASS [{path}]: {total_insns} insns ({mode}) | {strict_seen} strict-0 leaves "
                "| 0 disallowed | 0 secret-masked mem ops | 0 leaf-branch violations"
            )
        else:
            print(f"PASS [{path}]: {total_insns} insns ({mode}) | 0 disallowed | 0 secret-masked mem ops")
    return ok


def audit_object(path: str) -> bool:
    objdump = os.environ.get("OBJDUMP", "objdump")
    out = subprocess.check_output([objdump, "-d", path], text=True)
    return audit_disasm(path, out)


def self_test() -> bool:
    """Negative and positive parser/policy fixtures covering GNU and LLVM x86-64/ARM64."""
    cases = [
        ("gnu-x86-ok", True, "t.o: file format elf64-x86-64\n000 <f>:\n  0:\t01 d8\tadd %ebx,%eax\n  2:\t62 f1 7d 48 6f 07\tvmovdqa64 (%rdi),%zmm0\n  8:\t00\n"),
        ("llvm-x86-add-ok", True, "t.o: file format mach-o 64-bit x86-64\n_f:\n  0: 01 d8\tadd\t%ebx, %eax\n"),
        ("llvm-arm64-fmov-ok", True, "t.o: file format mach-o arm64\n_f:\n  0: 1e670000\tfmov\td0, x0\n  4: 6ee0f800\tfneg.2d\tv0, v0\n"),
        ("llvm-arm64-fadd-fail", False, "t.o: file format mach-o arm64\n_f:\n  0: 1e212800\tfadd\ts0, s0, s1\n"),
        ("gnu-x86-fp-fail", False, "t.o: file format elf64-x86-64\n000 <f>:\n  0:\tf3 0f 58 c1\taddss %xmm1,%xmm0\n"),
        ("x86-masked-mem-secret-fail", False, "t.o: file format elf64-x86-64\n000 <ttsort_avx512_kv_u64>:\n  0:\t62 f1 fe 49 6f 07\tvmovdqu64 (%rdi),%zmm0{%k1}\n"),
        ("x86-masked-mem-tail-ok", True, "t.o: file format elf64-x86-64\n000 <tt512_32_vtail_masked>:\n  0:\t62 f1 fe 49 6f 07\tvmovdqu32 (%rdi),%zmm0{%k1}{z}\n"),
        ("unknown-arch-fail", False, "t.o: file format elf64-mystery\n000 <f>:\n  0:\t01 d8\tadd %ebx,%eax\n"),
    ]
    ok = True
    for name, expect, disasm in cases:
        got = audit_disasm(f"fixture:{name}", disasm)
        if got != expect:
            print(f"FAIL [self-test]: {name} expected {expect}, got {got}", file=sys.stderr)
            ok = False
    if ok:
        print(f"PASS [self-test]: {len(cases)}/{len(cases)} GNU/LLVM/masked-mem/arch fixtures verified")
    return ok


def main() -> int:
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        return 0 if self_test() else 1
    if len(sys.argv) < 2:
        print("usage: audit_ct_binary.py [--self-test | <obj1.o> [obj2.o ...]]", file=sys.stderr)
        return 2
    all_ok = True
    for p in sys.argv[1:]:
        if not audit_object(p):
            all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
