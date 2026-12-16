#!/usr/bin/env python3
"""
Cross-ISA contender parity and cache-scaling (L2-thrash) validator for bench/results/*.json.

Fails closed if:
  1. Any result file has empty records, duplicate records, or non-finite / nonpositive medians.
  2. Any native SUPERCOP primitive (int32/int64/uint64) is missing key endpoint sizes
     (1024, 65536) or has any same-width ttsort SIMD backend slower than its same-width
     djbsort contender at N=1024 or N=65536.
  3. Any recorded ORCompact primitive is missing 4096/65536 endpoints or exhibits
     cache-thrash scaling regressions: (median @ 65536) / (median @ 4096) above ceiling.
  4. Non-WASM files yield zero parity/scaling checks (prevents silent vacuous passes).
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "bench", "results")

# Same-width contender pairs: (ttsort_impl, contender_impls, min_speedup_ratio).
PARITY_PAIRS: list[tuple[str, tuple[str, ...], float]] = [
    ("ttsortavx512", ("2026avx2", "avx2", "avx2useint64"), 1.00),
    ("ttsortavx2",   ("2026avx2", "avx2", "avx2useint64"), 1.00),
    ("ttsortsse42",  ("sse42",),                            1.00),
    ("ttsortneon",   ("neon", "aarch64"),                   1.00),
    ("ttsortsve",    ("aarch64", "neon"),                   1.00),
]

PARITY_PRIMITIVES = {"int32", "int64", "uint64"}
KEY_SIZES = {1024, 65536}

# Self-normalized cache-scaling ceilings: (median @ 65536) / (median @ 4096).
COMPACT_SCALING_CEILINGS: dict[str, float] = {
    "compact_u32":      1.80,
    "compact_u64":      1.80,
    "compact_bytes_64": 2.40,
}


def is_valid_median(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0.0


def validate_result_doc(label: str, doc: dict) -> tuple[list[str], int, int]:
    errs: list[str] = []
    parity_checks = 0
    scaling_checks = 0

    records = doc.get("records")
    if not isinstance(records, list) or not records:
        return [f"{label}: missing or empty 'records' list"], 0, 0

    seen_keys: set[tuple] = set()
    suites_present: set[str] = set()
    sc_sizes_by_prim: dict[str, set[int]] = {}
    by_op: dict[str, dict[int, dict]] = {}

    for idx, rec in enumerate(records):
        suite = rec.get("suite", "")
        suites_present.add(suite)
        name = rec.get("primitive") or rec.get("op") or rec.get("type") or ""
        n = rec.get("n")
        rec_key = (suite, name, rec.get("dist", ""), rec.get("runtime", ""), n)
        if rec_key in seen_keys:
            errs.append(f"{label}: duplicate benchmark record {rec_key}")
            continue
        seen_keys.add(rec_key)

        impls = rec.get("impls")
        if not isinstance(impls, dict) or not impls:
            errs.append(f"{label}: record #{idx} ({suite}/{name} N={n}) has empty impls")
            continue

        for impl_name, stats in impls.items():
            med = stats.get("median") if isinstance(stats, dict) else None
            if not is_valid_median(med):
                errs.append(f"{label} {suite}/{name} N={n} [{impl_name}]: invalid median {med!r}")

        if suite == "supercop":
            sc_sizes_by_prim.setdefault(name, set()).add(n)
            if n in KEY_SIZES and name in PARITY_PRIMITIVES:
                for tt_name, contenders, floor in PARITY_PAIRS:
                    if tt_name not in impls:
                        continue
                    avail = [c for c in contenders if c in impls]
                    if not avail:
                        continue
                    tt_med = impls[tt_name].get("median")
                    if not is_valid_median(tt_med):
                        continue
                    valid_c = [c for c in avail if is_valid_median(impls[c].get("median"))]
                    if not valid_c:
                        continue
                    best_c = min(valid_c, key=lambda c: impls[c]["median"])
                    c_med = impls[best_c]["median"]
                    ratio = c_med / tt_med
                    parity_checks += 1
                    if ratio < floor:
                        errs.append(
                            f"{label} {name} N={n}: {tt_name} ({tt_med:.2f}) slower than "
                            f"{best_c} ({c_med:.2f}) -> {ratio:.2f}x < {floor:.2f}x"
                        )
        elif suite == "primitives" and name in COMPACT_SCALING_CEILINGS:
            by_op.setdefault(name, {})[n] = impls

    # Require key endpoint sizes for recorded SUPERCOP primitives.
    for prim, sizes in sc_sizes_by_prim.items():
        if prim in PARITY_PRIMITIVES:
            missing = sorted(KEY_SIZES - sizes)
            if missing:
                errs.append(f"{label} supercop/{prim}: missing required endpoint size(s) {missing}")

    # Require both 4096 and 65536 and check L2-thrash ceilings for recorded ORCompact ops.
    for op, ceiling in COMPACT_SCALING_CEILINGS.items():
        if op not in by_op:
            continue
        if 4096 not in by_op[op] or 65536 not in by_op[op]:
            errs.append(f"{label} primitives/{op}: missing 4096 or 65536 endpoint for cache-scaling check")
            continue
        im4 = by_op[op][4096]
        im64 = by_op[op][65536]
        for bk in im4:
            if bk not in im64:
                errs.append(f"{label} primitives/{op}: backend '{bk}' present at 4096 but missing at 65536")
                continue
            m4 = im4[bk].get("median")
            m64 = im64[bk].get("median")
            if not (is_valid_median(m4) and is_valid_median(m64)):
                continue
            ratio = m64 / m4
            scaling_checks += 1
            if ratio > ceiling:
                errs.append(
                    f"{label} {op} [{bk}]: L2-thrash scaling ratio 64K/4K = "
                    f"{m64:.2f}/{m4:.2f} = {ratio:.2f}x > {ceiling:.2f}x"
                )

    # Non-WASM native files must actually exercise at least one parity or scaling check.
    is_wasm_only = suites_present == {"wasm"}
    if not is_wasm_only and parity_checks == 0 and scaling_checks == 0:
        errs.append(f"{label}: 0 parity and 0 cache-scaling checks executed (missing contenders or ops)")

    return errs, parity_checks, scaling_checks


def self_test() -> int:
    good = {
        "records": [
            {
                "suite": "supercop", "primitive": "int32", "n": 1024,
                "impls": {"ttsortsse42": {"median": 10.0}, "sse42": {"median": 13.5}},
            },
            {
                "suite": "supercop", "primitive": "int32", "n": 65536,
                "impls": {"ttsortsse42": {"median": 18.0}, "sse42": {"median": 24.0}},
            },
            {
                "suite": "primitives", "op": "compact_bytes_64", "n": 4096,
                "impls": {"avx2": {"median": 11.0}},
            },
            {
                "suite": "primitives", "op": "compact_bytes_64", "n": 65536,
                "impls": {"avx2": {"median": 20.0}},
            },
        ]
    }
    good_wasm = {
        "records": [
            {
                "suite": "wasm", "runtime": "node-v8", "op": "i32", "n": 1024,
                "impls": {"ttsort_wasm128": {"median": 5.0}, "ttsort_scalar": {"median": 30.0}},
            }
        ]
    }
    bad_cases = {
        "empty": {"records": []},
        "nan-median": {
            "records": [
                {
                    "suite": "supercop", "primitive": "int32", "n": 1024,
                    "impls": {"ttsortsse42": {"median": float("nan")}, "sse42": {"median": 13.5}},
                },
                {
                    "suite": "supercop", "primitive": "int32", "n": 65536,
                    "impls": {"ttsortsse42": {"median": 18.0}, "sse42": {"median": 24.0}},
                },
            ]
        },
        "zero-median": {
            "records": [
                {
                    "suite": "wasm", "runtime": "node-v8", "op": "i32", "n": 1024,
                    "impls": {"ttsort_wasm128": {"median": 0.0}},
                }
            ]
        },
        "duplicate": {
            "records": [
                {
                    "suite": "wasm", "runtime": "node-v8", "op": "i32", "n": 1024,
                    "impls": {"ttsort_wasm128": {"median": 5.0}},
                },
                {
                    "suite": "wasm", "runtime": "node-v8", "op": "i32", "n": 1024,
                    "impls": {"ttsort_wasm128": {"median": 6.0}},
                },
            ]
        },
        "missing-endpoint": {
            "records": [
                {
                    "suite": "supercop", "primitive": "int32", "n": 1024,
                    "impls": {"ttsortsse42": {"median": 10.0}, "sse42": {"median": 13.5}},
                }
            ]
        },
        "bad-parity": {
            "records": [
                {
                    "suite": "supercop", "primitive": "int32", "n": 1024,
                    "impls": {"ttsortsse42": {"median": 15.0}, "sse42": {"median": 13.5}},
                },
                {
                    "suite": "supercop", "primitive": "int32", "n": 65536,
                    "impls": {"ttsortsse42": {"median": 18.0}, "sse42": {"median": 24.0}},
                },
            ]
        },
        "bad-thrash": {
            "records": [
                {
                    "suite": "primitives", "op": "compact_bytes_64", "n": 4096,
                    "impls": {"avx2": {"median": 11.0}},
                },
                {
                    "suite": "primitives", "op": "compact_bytes_64", "n": 65536,
                    "impls": {"avx2": {"median": 37.3}},
                },
            ]
        },
    }
    for name, doc in [("good", good), ("good-wasm", good_wasm)]:
        errs, _, _ = validate_result_doc(name, doc)
        if errs:
            print(f"SELF-TEST FAIL [{name}]: unexpected errs={errs}", file=sys.stderr)
            return 1
    for name, doc in bad_cases.items():
        errs, _, _ = validate_result_doc(name, doc)
        if not errs:
            print(f"SELF-TEST FAIL [{name}]: expected failure, got pass", file=sys.stderr)
            return 1
    print(f"PASS [check_bench_parity self-test]: {2 + len(bad_cases)} fixtures verified")
    return 0


def main(argv: list[str]) -> int:
    if "--self-test" in argv:
        rc = self_test()
        rest = [a for a in argv[1:] if a != "--self-test"]
        if rc != 0 or not rest:
            return rc
        paths = rest
    else:
        paths = argv[1:] or sorted(glob.glob(os.path.join(RESULTS_DIR, "*.json")))

    if not paths:
        print("FAIL: no benchmark JSON files found", file=sys.stderr)
        return 1

    total_errs: list[str] = []
    tot_p = 0
    tot_s = 0
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            doc = json.load(f)
        label = doc.get("meta", {}).get("label") or os.path.splitext(os.path.basename(p))[0]
        errs, pc, sc = validate_result_doc(label, doc)
        tot_p += pc
        tot_s += sc
        total_errs.extend(errs)

    if total_errs:
        print(f"FAIL [bench parity]: {len(total_errs)} violation(s):", file=sys.stderr)
        for e in total_errs:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print(
        f"PASS [bench parity]: {len(paths)} result files | {tot_p} same-width contender checks | "
        f"{tot_s} cache-scaling checks clean"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
