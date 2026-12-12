#!/usr/bin/env python3
"""
Automated binary constant-time disassembly auditor for ttsort object files
(Linux ELF and macOS Mach-O, x86-64 and ARM64).
Verifies:
  1. Non-empty disassembly (guards against silent parser failure)
  2. Zero VPMASKMOV instructions (Intel/AMD fault-assist timing leak)
  3. Zero div / idiv / sdiv / udiv instructions (variable-latency division)
  4. Zero vpcmpgtb / vpblendvb on AVX2 (forces constant-time integer minmax)
  5. Strict zero conditional branches inside straight-line SIMD leaf kernels,
     and <= 2 (public direction flag only) in direction-dispatched leaves.
"""
import os
import re
import subprocess
import sys

FORBIDDEN = {
    "vpmaskmovd", "vpmaskmovq", "vmaskmovps", "vmaskmovpd", "maskmovdqu",
    "div", "idiv", "divb", "idivb", "divw", "idivw", "divl", "idivl", "divq", "idivq",
    "sdiv", "udiv",
    "vpcmpgtb", "vpblendvb", "pblendvb",
}

X86_PREFIXES = {
    "cs", "ds", "es", "fs", "gs", "ss",
    "lock", "rep", "repe", "repz", "repne", "repnz",
    "data16", "addr16", "bnd", "notrack",
}

# Pure straight-line SIMD leaves: must have strictly 0 conditional branches.
STRICT_ZERO_BRANCH_SUBSTRS = (
    "_vs8", "_vs16", "_vmerge_8",
    "_sort_16_up", "_sort_32_up", "_sort_64_up", "_sort_128_up",
    "_tk_vs16_copy", "_tk_vs16_min_acc", "_tk_s8_16_min_acc",
    "_tk_v8_mem", "_tk_v16_inplace", "_tk_v32_inplace", "_tk_fold8",
    "_minterm_accum_tail",
)

# Direction-dispatched fixed-size leaves: <= 2 conditional branches (public `down` flag).
DIR_LEAF_SUBSTRS = (
    "_sort_8", "_sort_16", "_sort_32", "_sort_64", "_sort_128",
    "_V_8", "_V_16", "_V_32", "_V_64", "_V_128", "_leaf_64",
    "_pk64_v8_mem", "_pk64_merge16", "_u64_v8_mem", "_u64_merge16",
    "_tk_sort64_blk", "_tk_fold64", "_pick_nibble",
)

# Match ELF `0000000000000000 <sym>:` and macOS Mach-O `0000000000000000 <_sym>:` or `_sym:`
SYM_ANGLE_RE = re.compile(r"<([^>]+)>:\s*$")
SYM_BARE_RE = re.compile(r"^([A-Za-z_.$][A-Za-z0-9_.$]*):\s*$")


def parse_instruction(line: str) -> str | None:
    if "\t" not in line:
        return None
    parts = line.split("\t")
    # ELF GNU objdump: `  addr:\tbytes\tmnemonic operands` (3 parts)
    # macOS llvm-objdump: `  addr: bytes\tmnemonic\toperands` (2+ parts, parts[1] is mnemonic)
    if len(parts) >= 3 and re.fullmatch(r"[0-9a-fA-F ]+", parts[1].strip()):
        cand = parts[2].strip()
    else:
        cand = parts[1].strip()
    if not cand:
        return None
    toks = cand.split()
    i = 0
    while i < len(toks) and toks[i].lower() in X86_PREFIXES:
        i += 1
    return toks[i].lower() if i < len(toks) else None


def is_cond_branch(ins: str) -> bool:
    if ins in ("jmp", "jmpq", "b", "bl", "blr", "br", "brx"):
        return False
    return ins.startswith(("j", "cbz", "cbnz", "tbz", "tbnz", "b."))


def audit_object(path: str) -> bool:
    objdump = os.environ.get("OBJDUMP", "objdump")
    out = subprocess.check_output([objdump, "-d", path], text=True)
    cur = None
    forbidden_hits = []
    strict_branches = {}
    dir_branches = {}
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
        ins = parse_instruction(line)
        if ins is None:
            continue
        total_insns += 1
        if ins in FORBIDDEN:
            forbidden_hits.append((cur, ins, line.strip()))
        if is_cond_branch(ins):
            if any(s in cur for s in STRICT_ZERO_BRANCH_SUBSTRS):
                strict_branches[cur] = strict_branches.get(cur, 0) + 1
            elif any(s in cur for s in DIR_LEAF_SUBSTRS):
                dir_branches[cur] = dir_branches.get(cur, 0) + 1

    ok = True
    if total_insns == 0:
        print(f"FAIL [{path}]: parsed 0 instructions (objdump format mismatch?)")
        return False
    if forbidden_hits:
        ok = False
        print(f"FAIL [{path}]: {len(forbidden_hits)} forbidden instruction(s):")
        for fn, ins, raw in forbidden_hits[:10]:
            print(f"  {fn}: {ins}  ({raw})")
    for fn, cnt in sorted(strict_branches.items()):
        ok = False
        print(f"FAIL [{path}]: straight-line leaf `{fn}` has {cnt} conditional branch(es) (expected 0)")
    for fn, cnt in sorted(dir_branches.items()):
        if cnt > 2:
            ok = False
            print(f"FAIL [{path}]: fixed leaf `{fn}` has {cnt} conditional branches (> 2)")

    if ok:
        if strict_seen > 0:
            print(
                f"PASS [{path}]: {total_insns} insns audited | {strict_seen} strict-0 leaves "
                "| 0 forbidden | 0 secret-dependent branches"
            )
        else:
            print(f"PASS [{path}]: {total_insns} insns audited | 0 forbidden")
    return ok


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: audit_ct_binary.py <obj1.o> [obj2.o ...]", file=sys.stderr)
        return 2
    all_ok = True
    for p in sys.argv[1:]:
        if not audit_object(p):
            all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
