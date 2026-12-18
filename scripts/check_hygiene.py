#!/usr/bin/env python3
"""Fast structural hygiene, ABI, doc, Lean, and CT-pattern checks for ttsort."""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LEAN_MAX_LINES = 350


def check_versions(errors: list[str]) -> None:
    h = (ROOT / "include/ttsort.h").read_text()
    maj = re.search(r"#define\s+TTSORT_VERSION_MAJOR\s+(\d+)", h)
    mn = re.search(r"#define\s+TTSORT_VERSION_MINOR\s+(\d+)", h)
    pat = re.search(r"#define\s+TTSORT_VERSION_PATCH\s+(\d+)", h)
    if not (maj and mn and pat):
        errors.append("include/ttsort.h: missing TTSORT_VERSION_{MAJOR,MINOR,PATCH}")
        return
    h_ver = f"{maj.group(1)}.{mn.group(1)}.{pat.group(1)}"

    hb = re.search(r"\(v([0-9.]+)\)", h.splitlines()[1] if len(h.splitlines()) > 1 else "")
    mk = re.search(r"^VERSION\s*:=\s*([0-9.]+)", (ROOT / "Makefile").read_text(), re.M)
    cm = re.search(r"project\(ttsort\s+VERSION\s+([0-9.]+)", (ROOT / "CMakeLists.txt").read_text())
    cg = re.search(r'^version\s*=\s*"([0-9.]+)"', (ROOT / "Cargo.toml").read_text(), re.M)
    cf = re.search(r"^version:\s*([0-9.]+)", (ROOT / "CITATION.cff").read_text(), re.M)
    zg = re.search(r'\.version\s*=\s*"([0-9.]+)"', (ROOT / "build.zig.zon").read_text())
    lk = re.search(r'^version\s*=\s*"([0-9.]+)"', (ROOT / "proofs/lakefile.toml").read_text(), re.M)
    for name, m in [
        ("include/ttsort.h banner", hb),
        ("Makefile", mk),
        ("CMakeLists.txt", cm),
        ("Cargo.toml", cg),
        ("CITATION.cff", cf),
        ("build.zig.zon", zg),
        ("proofs/lakefile.toml", lk),
    ]:
        if not m or m.group(1) != h_ver:
            got = m.group(1) if m else "<missing>"
            errors.append(f"{name}: version {got!r} != include/ttsort.h {h_ver!r}")


def parse_header_exports(errors: list[str]) -> set[str]:
    h = (ROOT / "include/ttsort.h").read_text()
    no_comments = re.sub(r"/\*.*?\*/", "", h, flags=re.S)
    exports: set[str] = set()
    for m in re.finditer(r"([^\n;{}]*\b(ttsort_[a-z0-9_]+)\s*\([^;{}]*\))\s*;", no_comments):
        decl, name = m.group(1).strip(), m.group(2)
        if "TTSORT_API" not in decl:
            errors.append(f"include/ttsort.h: public declaration {name!r} missing TTSORT_API")
        exports.add(name)
    if not exports:
        errors.append("include/ttsort.h: found 0 TTSORT_API declarations")
    return exports


def check_inc_macros(errors: list[str]) -> None:
    src_dir = ROOT / "src"
    inc_texts = {p.name: p.read_text() for p in sorted(src_dir.glob("*.inc"))}
    inc_undefs = {
        name: set(re.findall(r"^\s*#undef\s+([A-Z0-9_]+)", txt, re.M))
        for name, txt in inc_texts.items()
    }
    inc_children = {
        name: re.findall(r'^\s*#include\s+"([^"]+\.inc)"', txt, re.M)
        for name, txt in inc_texts.items()
    }

    def all_undefs(name: str, seen: set[str] | None = None) -> set[str]:
        if seen is None:
            seen = set()
        if name in seen or name not in inc_undefs:
            return set()
        seen.add(name)
        out = set(inc_undefs[name])
        for child in inc_children.get(name, ()):
            out |= all_undefs(child, seen)
        return out

    for name, txt in inc_texts.items():
        defs = set(re.findall(r"^\s*#define\s+([A-Z0-9_]+)", txt, re.M))
        leaked = sorted(defs - all_undefs(name))
        if leaked:
            errors.append(f"src/{name}: leaked macros {leaked}")


def check_docs(errors: list[str]) -> None:
    for rel in ["README.md", "CHANGELOG.md", "SECURITY.md", "AGENTS.md"]:
        p = ROOT / rel
        if not p.exists():
            continue
        in_fence = False
        for idx, line in enumerate(p.read_text().splitlines(), 1):
            if line.strip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            if "$O(" in line:
                errors.append(f"{rel}:{idx}: LaTeX math disallowed in docs")
            if rel == "README.md":
                if "`" in line:
                    errors.append(f"README.md:{idx}: backticks disallowed in README prose")
                if "—" in line:
                    errors.append(f"README.md:{idx}: em-dash disallowed in README prose")

    bench_md = ROOT / "bench/README.md"
    if bench_md.exists():
        in_fence = False
        in_results = False
        have_h2 = False
        have_h3 = False
        for idx, line in enumerate(bench_md.read_text().splitlines(), 1):
            s = line.strip()
            if s.startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            if "$O(" in line:
                errors.append(f"bench/README.md:{idx}: LaTeX math disallowed")
            if s.startswith("## "):
                if "—" in s:
                    errors.append(f"bench/README.md:{idx}: suite heading must not embed arch via em-dash")
                in_results = s != "## Running"
                have_h2 = True
                have_h3 = False
            elif s.startswith("### "):
                if not have_h2:
                    errors.append(f"bench/README.md:{idx}: ### heading before ## suite")
                if in_results and not re.search(r"\((cyc/el|ns/el)\)$", s):
                    errors.append(f"bench/README.md:{idx}: arch heading must end with (cyc/el) or (ns/el): {s!r}")
                if "—" in s:
                    errors.append(f"bench/README.md:{idx}: arch heading must not embed benchmark via em-dash")
                have_h3 = True
            elif s.startswith("#### "):
                if not have_h3:
                    errors.append(f"bench/README.md:{idx}: #### heading before ### arch")
            elif s.startswith("|") and not s.startswith("|---"):
                if "**" in s:
                    errors.append(f"bench/README.md:{idx}: bolding disallowed in benchmark table cells")
                if " / " in s:
                    errors.append(f"bench/README.md:{idx}: slashed multi-value list disallowed in benchmark table cells")


def check_lean_hygiene(errors: list[str]) -> None:
    proofs_dir = ROOT / "proofs"
    if not proofs_dir.exists():
        return
    for p in sorted(proofs_dir.rglob("*.lean")):
        if ".lake" in p.parts:
            continue
        rel = p.relative_to(ROOT).as_posix()
        raw = p.read_text()
        lines = raw.splitlines()
        if not p.name.endswith("Cert.lean") and len(lines) > LEAN_MAX_LINES:
            errors.append(f"{rel}: {len(lines)} lines exceeds cap of {LEAN_MAX_LINES}")
        stripped = re.sub(r"/-.*?-/", "", raw, flags=re.S)
        for line in stripped.splitlines():
            code = line.split("--", 1)[0]
            if re.search(r"\b(sorry|admit|native_decide)\b", code):
                errors.append(f"{rel}: forbidden proof term in {code.strip()!r}")
            if re.match(r"^\s*axiom\s+", code):
                errors.append(f"{rel}: custom axiom disallowed: {code.strip()!r}")


def check_ct_patterns(errors: list[str]) -> None:
    internal_h = (ROOT / "src/ttsort_internal.h").read_text()
    if "ttsort_secure_zero" not in internal_h or "memset(ptr, 0, n)" not in internal_h:
        errors.append("src/ttsort_internal.h: ttsort_secure_zero must use memset + compiler barrier")

    test_c = (ROOT / "tests/test_ttsort.c").read_text()
    in_dudect = False
    in_j_loop = False
    brace_depth = 0
    j_depth = 0
    for idx, line in enumerate(test_c.splitlines(), 1):
        if re.match(r"^static\s+double\s+run_dudect_", line):
            in_dudect = True
            brace_depth = 0
        if not in_dudect:
            continue
        if re.search(r"\bfor\s*\([^;]*\bj\b", line):
            in_j_loop = True
            j_depth = brace_depth + line.count("{") - line.count("}")
            if re.search(r"\bcls\s*\?", line):
                errors.append(f"tests/test_ttsort.c:{idx}: data-dependent `cls ?` inside dudect inner loop")
        elif in_j_loop and re.search(r"\bcls\s*\?", line):
            errors.append(f"tests/test_ttsort.c:{idx}: data-dependent `cls ?` inside dudect inner loop")
        brace_depth += line.count("{") - line.count("}")
        if in_j_loop and brace_depth < j_depth:
            in_j_loop = False
        if brace_depth <= 0 and "}" in line:
            in_dudect = False
            in_j_loop = False


def check_shared_object(so_path: pathlib.Path, expected: set[str], errors: list[str]) -> None:
    res = subprocess.run(
        ["nm", "-D", "--defined-only", "-g", "--format=just-symbols", str(so_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    syms = {s.strip() for s in res.stdout.splitlines() if s.strip() and not s.startswith("_")}
    missing = sorted(expected - syms)
    extra = sorted(syms - expected)
    if missing:
        errors.append(f"{so_path}: missing exported TTSORT_API symbols: {missing}")
    if extra:
        errors.append(f"{so_path}: unexpected exported symbols in .dynsym: {extra}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-so", type=pathlib.Path, help="Verify exact .dynsym exports of shared library")
    args = ap.parse_args()

    errors: list[str] = []
    expected = parse_header_exports(errors)
    if args.check_so:
        check_shared_object(args.check_so, expected, errors)
    else:
        check_versions(errors)
        check_inc_macros(errors)
        check_docs(errors)
        check_lean_hygiene(errors)
        check_ct_patterns(errors)

    if errors:
        for e in errors:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1

    if args.check_so:
        print(f"PASS [{args.check_so.name}]: {len(expected)} exact TTSORT_API symbols exported, 0 leaked")
    else:
        print(f"PASS [hygiene]: versions, {len(expected)} TTSORT_API decls, .inc macros, docs, Lean <=350, CT patterns clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
