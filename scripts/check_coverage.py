#!/usr/bin/env python3
"""Coverage-gated verification for ttsort (normal + TTSORT_NO_MALLOC + OOM fault injection).

Builds instrumented coverage binaries in parallel with GCC/gcov, merges function/line/branch
counts across test_ttsort, test_oob, and test_oom (with -Wl,--wrap=malloc on Linux), and fails
closed if any object is missing, backend detection fails, or any runnable TU drops below floors.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent

DEFAULT_LINE_FLOOR = 95.0
DEFAULT_BRANCH_FLOOR = 85.0

TU_FLOORS: dict[str, tuple[float, float, float]] = {
    "avx2":     (100.0, 98.0, 92.0),
    "avx512":   (97.5,  97.5, 90.0),
    "sse42":    (100.0, 98.0, 90.0),
    "neon":     (100.0, 95.0, 88.0),
    "portable": (100.0, 98.5, 90.0),
    "dispatch": (98.0,  98.0, 70.0),
}

ALLOWED_DEAD_BY_TU: dict[str, set[str]] = {
    # Unreachable on single CPU / single test init order.
    "dispatch": {"ttsort_init_int32", "ttsort_init_int64"},
    # Small-N helpers delegated to AVX2 when TTSORT_ENABLE_AVX2 is set + unused M==8 helpers.
    "avx512": {
        "tt512_32_sort_8_reg", "tt512_32_sort_8to16", "ttsort_sort_small32",
        "tt512_32_vmerge_8", "tt512_u32_vmerge_8", "tt512_64_vmerge_8", "tt512_u64_vmerge_8",
    },
}
# Lets the fallbacks for inputs past 2^30 elements run at test sizes. make test keeps the real limits.
SMALL_LIMITS = ["-DTTSORT_ARGSORT_PACK_MAX=32", "-DTTSORT_COMPACT_QUAD_MAX=4096"]
NOALLOC_DEFS = ["-DTTSORT_NO_MALLOC", "-DTTSORT_MAX_STACK_BYTES=4096", *SMALL_LIMITS]
KNOWN_BACKENDS = {"avx512", "avx2", "sse42", "neon", "portable"}


def run(cmd: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, cwd=ROOT, env=env, check=True, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )


def host_mods() -> tuple[list[str], list[str], dict[str, list[str]]]:
    mach = platform.machine().lower()
    if mach in ("x86_64", "amd64"):
        disp = ["-DTTSORT_ENABLE_SSE42", "-DTTSORT_ENABLE_AVX2", "-DTTSORT_ENABLE_AVX512"]
        mods = ["dispatch", "sse42", "avx2", "avx512", "portable"]
        flags = {
            "dispatch": disp,
            "sse42": ["-msse4.2", "-DTTSORT_ENABLE_SSE42"],
            "avx2": ["-mavx2", "-DTTSORT_ENABLE_AVX2"],
            "avx512": ["-mavx512f", "-mavx512vl", "-mavx512dq", "-mavx512bw", "-DTTSORT_ENABLE_AVX2", "-DTTSORT_ENABLE_AVX512"],
            "portable": [],
        }
    elif mach in ("aarch64", "arm64"):
        disp = ["-DTTSORT_ENABLE_NEON"]
        mods = ["dispatch", "neon", "portable"]
        flags = {"dispatch": disp, "neon": ["-DTTSORT_ENABLE_NEON"], "portable": []}
    else:
        disp = []
        mods = ["dispatch", "portable"]
        flags = {"dispatch": [], "portable": []}
    return disp, mods, flags


def build_and_run_variant(
    cc: str, out_dir: pathlib.Path, disp: list[str], mods: list[str],
    flags: dict[str, list[str]], extra: list[str], with_oom: bool, env: dict[str, str],
) -> str | None:
    """Build and sequentially execute all test binaries for one variant in its isolated .gcda dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base = [cc, "-O2", "--coverage", "-std=c99", "-fno-strict-aliasing",
            "-Wall", "-Wextra", "-Werror", "-Iinclude", "-Isrc"] + extra
    objs = [out_dir / f"{m}.o" for m in mods]
    procs = [
        subprocess.Popen(base + flags[m] + ["-c", f"src/ttsort_{m}.c", "-o", str(obj)], cwd=ROOT)
        for m, obj in zip(mods, objs)
    ]
    for p in procs:
        if p.wait() != 0:
            raise SystemExit(f"FAIL: compilation failed in {out_dir}")

    obj_strs = [str(o) for o in objs]
    bins = [
        (out_dir / "test_ttsort", base + disp + ["tests/test_ttsort.c"] + obj_strs + ["-lm", "-o", str(out_dir / "test_ttsort")]),
        (out_dir / "test_oob", base + disp + ["tests/test_oob.c"] + obj_strs + ["-o", str(out_dir / "test_oob")]),
    ]
    if with_oom and platform.system() == "Linux":
        bins.append((
            out_dir / "test_oom",
            base + disp + ["tests/test_oom.c"] + obj_strs + ["-Wl,--wrap=malloc", "-o", str(out_dir / "test_oom")],
        ))

    lprocs = [subprocess.Popen(cmd, cwd=ROOT) for _, cmd in bins]
    for p in lprocs:
        if p.wait() != 0:
            raise SystemExit(f"FAIL: link failed in {out_dir}")

    detected: str | None = None
    for b, _ in bins:
        proc = run([str(b)], env=env)
        for line in proc.stdout.splitlines():
            if "active backend:" in line:
                detected = line.split("active backend:", 1)[1].strip()
    return detected


def normalize_src_path(fname: str) -> str | None:
    p = pathlib.Path(fname)
    if p.is_absolute():
        try:
            rel = p.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            return None
    else:
        rel = p.as_posix().lstrip("./")
    return rel if rel.startswith(("src/", "include/")) else None


def collect_gcov(gcov: str, variants: list[tuple[str, pathlib.Path]], mods: list[str]):
    tu_funcs: dict[str, dict[str, int]] = defaultdict(dict)
    tu_lines: dict[str, dict[tuple[str, int], int]] = defaultdict(dict)
    # Track per-variant branch vectors first so #ifdef-divergent lines never collide on branch index.
    raw_branches: dict[tuple[str, str, int], dict[str, list[int]]] = defaultdict(dict)
    file_lines: dict[tuple[str, str], dict[int, int]] = defaultdict(dict)

    for vname, d in variants:
        for m in mods:
            obj = d / f"{m}.o"
            if not obj.is_file():
                raise SystemExit(f"FAIL: missing expected coverage object {obj}")
            proc = run([gcov, "-b", "-j", "-t", str(obj)])
            data = json.loads(proc.stdout)
            matched_files = 0
            for fobj in data.get("files", []):
                fname = normalize_src_path(fobj.get("file", ""))
                if fname is None:
                    continue
                matched_files += 1
                fk = (m, fname)
                for fn in fobj.get("functions", []):
                    nm = fn["name"]
                    tu_funcs[m][nm] = tu_funcs[m].get(nm, 0) + fn["execution_count"]
                for ln in fobj.get("lines", []):
                    lno = ln["line_number"]
                    c = ln["count"]
                    tu_lines[m][(fname, lno)] = tu_lines[m].get((fname, lno), 0) + c
                    file_lines[fk][lno] = file_lines[fk].get(lno, 0) + c
                    brs = [br["count"] for br in ln.get("branches", [])]
                    if brs:
                        raw_branches[(m, fname, lno)][vname] = brs
            if matched_files == 0:
                raise SystemExit(f"FAIL: gcov produced 0 src/include records for {obj}")

    tu_branches: dict[str, dict[tuple[str, str, int, int], int]] = defaultdict(dict)
    file_branches: dict[tuple[str, str], dict[tuple[str, int, int], int]] = defaultdict(dict)
    for (m, fname, lno), by_var in raw_branches.items():
        lens = {len(v) for v in by_var.values()}
        if len(lens) == 1:
            # Identical branch arity across variants: safe to merge edge counts by index.
            n_br = next(iter(lens))
            for bi in range(n_br):
                tot = sum(v[bi] for v in by_var.values())
                tu_branches[m][("merged", fname, lno, bi)] = tot
                file_branches[(m, fname)][("merged", lno, bi)] = tot
        else:
            # Variant-divergent branch arity (#ifdef TTSORT_NO_MALLOC): keep variant identity distinct.
            for vname, brs in by_var.items():
                for bi, bc in enumerate(brs):
                    tu_branches[m][(vname, fname, lno, bi)] = bc
                    file_branches[(m, fname)][(vname, lno, bi)] = bc

    return tu_funcs, tu_lines, tu_branches, file_lines, file_branches


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify merged C coverage across normal, no_alloc, and OOM suites.")
    ap.add_argument("--cc", default=os.environ.get("COV_CC", "gcc"))
    ap.add_argument("--gcov", default=os.environ.get("GCOV", "gcov"))
    ap.add_argument("--verbose", action="store_true", help="Print every uncovered line/branch.")
    args = ap.parse_args()

    if shutil.which(args.cc) is None or shutil.which(args.gcov) is None:
        raise SystemExit(f"FAIL: coverage requires {args.cc} and {args.gcov}")

    disp, mods, flags = host_mods()
    env = os.environ.copy()
    env["TTSORT_SKIP_DUDECT"] = "1"

    with tempfile.TemporaryDirectory(prefix="ttsort-cov-") as tmp:
        tmp_dir = pathlib.Path(tmp)
        norm_dir = tmp_dir / "norm"
        noalloc_dir = tmp_dir / "noalloc"
        sse_norm_dir = tmp_dir / "sse_norm"
        sse_noalloc_dir = tmp_dir / "sse_noalloc"
        port_norm_dir = tmp_dir / "port_norm"
        port_noalloc_dir = tmp_dir / "port_noalloc"
        want_forced_sse42 = "sse42" in mods
        sse_disp = ["-DTTSORT_ENABLE_SSE42"]
        sse_mods = ["dispatch", "sse42", "portable"]
        sse_flags = {"dispatch": sse_disp, "sse42": flags.get("sse42", []), "portable": []}

        port_mods = ["dispatch", "portable"]
        port_flags: dict[str, list[str]] = {"dispatch": [], "portable": []}

        with ThreadPoolExecutor(max_workers=6 if want_forced_sse42 else 4) as ex:
            f_norm = ex.submit(build_and_run_variant, args.cc, norm_dir, disp, mods, flags, SMALL_LIMITS, True, env)
            f_noalloc = ex.submit(
                build_and_run_variant, args.cc, noalloc_dir, disp, mods, flags,
                NOALLOC_DEFS, False, env,
            )
            f_sse_norm = (
                ex.submit(build_and_run_variant, args.cc, sse_norm_dir, sse_disp, sse_mods, sse_flags, SMALL_LIMITS, True, env)
                if want_forced_sse42 else None
            )
            f_sse_noalloc = (
                ex.submit(
                    build_and_run_variant, args.cc, sse_noalloc_dir, sse_disp, sse_mods, sse_flags,
                    NOALLOC_DEFS, False, env,
                )
                if want_forced_sse42 else None
            )
            f_port_norm = ex.submit(
                build_and_run_variant, args.cc, port_norm_dir, [], port_mods, port_flags, SMALL_LIMITS, True, env,
            )
            f_port_noalloc = ex.submit(
                build_and_run_variant, args.cc, port_noalloc_dir, [], port_mods, port_flags, NOALLOC_DEFS, False, env,
            )
            for f in (f_port_norm, f_port_noalloc):
                if f.result() != "portable":
                    raise SystemExit(f"FAIL: forced portable build detected backend {f.result()!r}")
            b_norm = f_norm.result()
            b_noalloc = f_noalloc.result()
            b_sse_norm = f_sse_norm.result() if f_sse_norm else None
            b_sse_noalloc = f_sse_noalloc.result() if f_sse_noalloc else None

        if b_norm not in KNOWN_BACKENDS or b_noalloc not in KNOWN_BACKENDS or b_norm != b_noalloc:
            raise SystemExit(
                f"FAIL: unrecognized or mismatched backend output (norm={b_norm!r}, noalloc={b_noalloc!r})"
            )
        active_backend = b_norm

        runnable = {
            "avx512": ["avx512", "portable", "dispatch"],
            "avx2": ["avx2", "portable", "dispatch"],
            "sse42": ["sse42", "portable", "dispatch"],
            "neon": ["neon", "portable", "dispatch"],
            "portable": ["dispatch", "portable"],
        }[active_backend]

        tu_funcs, tu_lines, tu_branches, file_lines, file_branches = collect_gcov(
            args.gcov, [("norm", norm_dir), ("noalloc", noalloc_dir)], runnable
        )

        def merge_forced(mod: str, variants: list[tuple[str, pathlib.Path]]) -> None:
            """Take mod's counts from the given variants and add their dispatch counts."""
            sf, sl, sb, sfl, sfb = collect_gcov(args.gcov, variants, [mod])
            tu_funcs[mod], tu_lines[mod], tu_branches[mod] = sf[mod], sl[mod], sb[mod]
            file_lines.update(sfl)
            file_branches.update(sfb)
            forced = [(v, d) for v, d in variants if v not in ("norm", "noalloc")]
            df, dl, _, dfl, _ = collect_gcov(args.gcov, forced, ["dispatch"])
            for nm, cnt in df["dispatch"].items():
                if nm in tu_funcs["dispatch"]:
                    tu_funcs["dispatch"][nm] += cnt
            for key, cnt in dl["dispatch"].items():
                if key in tu_lines["dispatch"]:
                    tu_lines["dispatch"][key] += cnt
            for fk, lines_map in dfl.items():
                for lno, cnt in lines_map.items():
                    if fk in file_lines and lno in file_lines[fk]:
                        file_lines[fk][lno] += cnt

        merge_forced("portable", [
            ("norm", norm_dir), ("noalloc", noalloc_dir),
            ("port_norm", port_norm_dir), ("port_noalloc", port_noalloc_dir),
        ])
        if want_forced_sse42 and active_backend != "sse42":
            if b_sse_norm != "sse42" or b_sse_noalloc != "sse42":
                raise SystemExit(
                    f"FAIL: forced SSE4.2 coverage run did not select sse42 "
                    f"(sse_norm={b_sse_norm!r}, sse_noalloc={b_sse_noalloc!r})"
                )
            merge_forced("sse42", [("sse_norm", sse_norm_dir), ("sse_noalloc", sse_noalloc_dir)])
            runnable = runnable + ["sse42"]

        print(f"Coverage summary [active={active_backend}, merged: normal + noalloc + OOM]:")
        print(f"{'TU':10s} | {'Funcs':14s} | {'Lines':16s} | {'Branches':16s}")
        print("-" * 66)

        failed = False
        for m in runnable:
            fn_tot = len(tu_funcs[m])
            ln_tot = len(tu_lines[m])
            br_tot = len(tu_branches[m])
            if fn_tot == 0 or ln_tot == 0 or br_tot == 0:
                failed = True
                print(f"  FAIL [{m}]: empty gcov denominator (funcs={fn_tot}, lines={ln_tot}, branches={br_tot})")
                continue
            fn_hit = sum(1 for c in tu_funcs[m].values() if c > 0)
            ln_hit = sum(1 for c in tu_lines[m].values() if c > 0)
            br_hit = sum(1 for c in tu_branches[m].values() if c > 0)
            fp, lp, bp = 100.0 * fn_hit / fn_tot, 100.0 * ln_hit / ln_tot, 100.0 * br_hit / br_tot
            print(f"{m:10s} | {fn_hit:3d}/{fn_tot:<3d} ({fp:5.1f}%) | {ln_hit:4d}/{ln_tot:<4d} ({lp:5.1f}%) | {br_hit:4d}/{br_tot:<4d} ({bp:5.1f}%)")

            min_f, min_l, min_b = TU_FLOORS.get(m, (100.0, DEFAULT_LINE_FLOOR, DEFAULT_BRANCH_FLOOR))
            allowed_dead = ALLOWED_DEAD_BY_TU.get(m, set())
            dead_fns = sorted(nm for nm, c in tu_funcs[m].items() if c == 0 and nm not in allowed_dead)
            if dead_fns:
                failed = True
                print(f"  FAIL [{m}]: {len(dead_fns)} unexecuted function(s): {', '.join(dead_fns)}")
            if fp < min_f:
                failed = True
                print(f"  FAIL [{m}]: function coverage {fp:.1f}% < {min_f:.1f}%")
            if lp < min_l:
                failed = True
                print(f"  FAIL [{m}]: line coverage {lp:.1f}% < {min_l:.1f}%")
            if bp < min_b:
                failed = True
                print(f"  FAIL [{m}]: branch coverage {bp:.1f}% < {min_b:.1f}%")

            if args.verbose or failed:
                for (_, fname) in sorted(k for k in file_lines if k[0] == m):
                    fl = file_lines[(m, fname)]
                    fb = file_branches[(m, fname)]
                    dl = sorted(l for l, c in fl.items() if c == 0)
                    db = sorted({l for (_, l, _), c in fb.items() if c == 0 and fl.get(l, 0) > 0})
                    if dl or db:
                        fl_hit = sum(1 for c in fl.values() if c > 0)
                        fb_hit = sum(1 for c in fb.values() if c > 0)
                        print(f"    {fname}: lines {fl_hit}/{len(fl)} ({len(dl)} dead), branches {fb_hit}/{len(fb)}")
                        if args.verbose and dl:
                            print(f"      dead lines: {dl[:20]}" + (" ..." if len(dl) > 20 else ""))
                        if args.verbose and db:
                            print(f"      half-br lines: {db[:20]}" + (" ..." if len(db) > 20 else ""))

        if failed:
            return 1
        print(f"PASS [coverage]: all {len(runnable)} runnable TUs meet function/line/branch gates.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
