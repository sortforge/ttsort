#!/usr/bin/env python3
"""Merge benchmark JSONL records with full machine provenance into one JSON file."""
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone


def run_cmd(cmd):
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True)
        return out.strip().splitlines()[0] if out.strip() else ""
    except Exception:
        return ""


def detect_cpu():
    sysname = platform.system()
    if sysname == "Linux":
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()
            model = ""
            flags = ""
            impl = ""
            part = ""
            for line in txt.splitlines():
                if not model and line.lower().startswith("model name"):
                    model = line.split(":", 1)[1].strip()
                elif not flags and (line.lower().startswith("flags") or line.lower().startswith("features")):
                    flags = line.split(":", 1)[1].strip()
                elif not impl and line.lower().startswith("cpu implementer"):
                    impl = line.split(":", 1)[1].strip()
                elif not part and line.lower().startswith("cpu part"):
                    part = line.split(":", 1)[1].strip()
            if not model:
                lscpu = run_cmd(["bash", "-c", "lscpu | awk -F: '/Model name/{print $2; exit}'"])
                model = lscpu or (f"ARM impl={impl} part={part}" if impl else platform.machine())
            return model, flags
        except Exception:
            pass
    elif sysname == "Darwin":
        brand = run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        return brand or platform.machine(), ""
    return platform.processor() or platform.machine(), ""


def main():
    if len(sys.argv) < 3:
        sys.exit("Usage: pack_results.py <in.jsonl> <out.json> [label]")
    in_path, out_path = sys.argv[1], sys.argv[2]
    label = sys.argv[3] if len(sys.argv) > 3 else ""

    records = []
    if os.path.exists(in_path):
        with open(in_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

    cpu_model, cpu_flags = detect_cpu()
    cc = os.environ.get("CC", "cc")
    cxx = os.environ.get("CXX", "c++")
    meta = {
        "label": label,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": run_cmd(["git", "rev-parse", "--short", "HEAD"]),
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "cpu_model": cpu_model,
        "cpu_cores": os.cpu_count() or 1,
        "isa_highlights": sorted(
            f for f in ("avx512f", "avx512vl", "avx512dq", "avx512bw", "avx2", "sse4_2", "asimd", "sve", "sve2", "rvv")
            if f in cpu_flags.split()
        ),
        "cc": run_cmd([cc, "--version"]),
        "cxx": run_cmd([cxx, "--version"]),
        "rustc": run_cmd(["rustc", "--version"]) if shutil.which("rustc") else "",
        "node": run_cmd(["node", "--version"]) if shutil.which("node") else "",
        "wasmtime": run_cmd(["wasmtime", "--version"]) if shutil.which("wasmtime") else "",
        "pinned": bool(shutil.which("taskset")),
        "timer_note": "rdtscp ref-cycles (x86-64)" if platform.machine() in ("x86_64", "amd64") else "CLOCK_UPTIME_RAW / CLOCK_MONOTONIC ns",
    }

    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".pack_", suffix=".json.tmp", dir=out_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write('{\n  "meta": ')
            json.dump(meta, f, separators=(",", ":"))
            f.write(',\n  "records": [\n')
            for i, rec in enumerate(records):
                f.write("    ")
                json.dump(rec, f, separators=(",", ":"))
                f.write(",\n" if i + 1 < len(records) else "\n")
            f.write("  ]\n}\n")
        os.replace(tmp_path, out_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    print(f"Wrote {len(records)} benchmark records to {out_path}")


if __name__ == "__main__":
    main()
