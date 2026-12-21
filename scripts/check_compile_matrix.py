#!/usr/bin/env python3
"""Strict C99 compile-matrix gate for all src/*.c and tests/*.c feature/stack combos.

Catches unused variables, shadowed identifiers, pedantic C99 violations, and broken
#ifdef branches across every dispatch subset (portable-only through full ISA) and
every TTSORT_MAX_STACK_BYTES / TTSORT_NO_MALLOC configuration.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import pathlib
import platform
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

STRICT_BASE = [
    "-O3",
    "-std=c99",
    "-fno-strict-aliasing",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-Wpedantic",
    "-Wshadow",
    "-Iinclude",
    "-Isrc",
    "-fsyntax-only",
]

STACK_CAPS = (0, 2048, 4096, 32768)


def detect_arch() -> str:
    m = platform.machine().lower()
    if m in ("x86_64", "amd64"):
        return "x86_64"
    if m in ("aarch64", "arm64"):
        return "aarch64"
    if m == "riscv64":
        return "riscv64"
    return "portable"


def has_valgrind_headers(cc: str) -> bool:
    res = subprocess.run(
        [cc, "-x", "c", "-fsyntax-only", "-"],
        input="#include <valgrind/memcheck.h>\nint main(void){return 0;}\n",
        text=True,
        capture_output=True,
    )
    return res.returncode == 0


def build_jobs(arch: str, cc: str) -> list[tuple[str, list[str]]]:
    jobs: list[tuple[str, list[str]]] = []

    if arch == "x86_64":
        disp_subsets: list[tuple[str, list[str]]] = [
            ("portable", []),
            ("sse42", ["-DTTSORT_ENABLE_SSE42"]),
            ("avx2-only", ["-DTTSORT_ENABLE_AVX2"]),
            ("avx512-only", ["-DTTSORT_ENABLE_AVX512"]),
            ("sse42+avx2", ["-DTTSORT_ENABLE_SSE42", "-DTTSORT_ENABLE_AVX2"]),
            ("sse42+avx512", ["-DTTSORT_ENABLE_SSE42", "-DTTSORT_ENABLE_AVX512"]),
            ("avx2+avx512", ["-DTTSORT_ENABLE_AVX2", "-DTTSORT_ENABLE_AVX512"]),
            ("full", ["-DTTSORT_ENABLE_SSE42", "-DTTSORT_ENABLE_AVX2", "-DTTSORT_ENABLE_AVX512"]),
        ]
        src_backends: list[tuple[str, str, list[str]]] = [
            ("portable", "src/ttsort_portable.c", []),
            ("sse42", "src/ttsort_sse42.c", ["-msse4.2", "-DTTSORT_ENABLE_SSE42"]),
            ("avx2", "src/ttsort_avx2.c", ["-mavx2", "-DTTSORT_ENABLE_AVX2"]),
            (
                "avx512",
                "src/ttsort_avx512.c",
                [
                    "-mavx2",
                    "-mavx512f",
                    "-mavx512vl",
                    "-mavx512dq",
                    "-mavx512bw",
                    "-DTTSORT_ENABLE_AVX2",
                    "-DTTSORT_ENABLE_AVX512",
                ],
            ),
        ]
    elif arch == "aarch64":
        disp_subsets = [
            ("portable", []),
            ("neon", ["-DTTSORT_ENABLE_NEON"]),
        ]
        src_backends = [
            ("portable", "src/ttsort_portable.c", []),
            ("neon", "src/ttsort_neon.c", ["-DTTSORT_ENABLE_NEON"]),
        ]
        if platform.system() == "Linux":
            disp_subsets.append(("sve-only", ["-DTTSORT_ENABLE_SVE"]))
            disp_subsets.append(("sve", ["-DTTSORT_ENABLE_NEON", "-DTTSORT_ENABLE_SVE"]))
            src_backends.append(("sve", "src/ttsort_sve.c", ["-march=armv8-a+sve", "-DTTSORT_ENABLE_SVE"]))
    elif arch == "riscv64":
        disp_subsets = [
            ("portable", []),
            ("rvv", ["-DTTSORT_ENABLE_RVV"]),
        ]
        src_backends = [
            ("portable", "src/ttsort_portable.c", []),
            ("rvv", "src/ttsort_rvv.c", ["-march=rv64gcv", "-DTTSORT_ENABLE_RVV"]),
        ]
    else:
        disp_subsets = [("portable", [])]
        src_backends = [("portable", "src/ttsort_portable.c", [])]

    # 1. Dispatch TU across every dispatch subset x stack caps x normal/noalloc.
    for dname, dflags in disp_subsets:
        for cap in STACK_CAPS:
            for noalloc in (False, True):
                extra = [f"-DTTSORT_MAX_STACK_BYTES={cap}"]
                if noalloc:
                    extra.append("-DTTSORT_NO_MALLOC")
                tag = f"{dname}:stack={cap}{'+noalloc' if noalloc else ''}"
                jobs.append((f"src/ttsort_dispatch.c [{tag}]", [cc, *STRICT_BASE, *dflags, *extra, "src/ttsort_dispatch.c"]))

    # 2. Every backend TU across stack caps x normal/noalloc.
    for bname, src, bflags in src_backends:
        for cap in STACK_CAPS:
            for noalloc in (False, True):
                extra = [f"-DTTSORT_MAX_STACK_BYTES={cap}"]
                if noalloc:
                    extra.append("-DTTSORT_NO_MALLOC")
                tag = f"{bname}:stack={cap}{'+noalloc' if noalloc else ''}"
                jobs.append((f"{src} [{tag}]", [cc, *STRICT_BASE, *bflags, *extra, src]))

    # 3. Every test TU across every dispatch subset (catches #ifdef unused-var/symbol bugs).
    test_files = ["tests/test_ttsort.c", "tests/test_oom.c", "tests/test_oob.c"]
    if has_valgrind_headers(cc):
        test_files.append("tests/test_ct_valgrind.c")

    for tf in test_files:
        for dname, dflags in disp_subsets:
            jobs.append((f"{tf} [{dname}]", [cc, *STRICT_BASE, *dflags, tf]))
        # Also test with TTSORT_NO_MALLOC + 4 KiB stack cap on full dispatch flags.
        full_flags = disp_subsets[-1][1]
        jobs.append((
            f"{tf} [noalloc]",
            [cc, *STRICT_BASE, *full_flags, "-DTTSORT_NO_MALLOC", "-DTTSORT_MAX_STACK_BYTES=4096", tf],
        ))
        if tf != "tests/test_oom.c":
            jobs.append((
                f"{tf} [shared]",
                [cc, *STRICT_BASE, *full_flags, "-DTTSORT_SHARED", tf],
            ))

    return jobs


def run_job(label: str, cmd: list[str]) -> tuple[str, int, str]:
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return label, res.returncode, res.stderr


def main() -> int:
    ap = argparse.ArgumentParser(description="Strict compile-matrix gate for src/ and tests/.")
    ap.add_argument("--arch", default="auto", choices=("auto", "x86_64", "aarch64", "riscv64", "portable"))
    ap.add_argument("--cc", default=os.environ.get("CC", "cc"))
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()

    arch = detect_arch() if args.arch == "auto" else args.arch
    jobs = build_jobs(arch, args.cc)
    failures: list[tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        futs = [ex.submit(run_job, lbl, cmd) for lbl, cmd in jobs]
        for fut in as_completed(futs):
            lbl, rc, err = fut.result()
            if rc != 0:
                failures.append((lbl, err))

    if failures:
        for lbl, err in sorted(failures):
            print(f"FAIL [compile-matrix] {lbl}:\n{err.rstrip()}", file=sys.stderr)
        print(f"FAIL [compile-matrix:{arch}:{args.cc}]: {len(failures)}/{len(jobs)} configurations failed", file=sys.stderr)
        return 1

    print(f"PASS [compile-matrix:{arch}:{args.cc}]: {len(jobs)}/{len(jobs)} strict C99 configurations clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
