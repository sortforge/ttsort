#!/usr/bin/env python3
"""Verify self-contained eBACS / SUPERCOP crypto_sort/ exports end-to-end.

Checks metadata completeness across all 35 (primitive, backend) exports, compiles
every exported translation unit with strict C99 flags matching each directory's
`architectures` guard, audits exported symbol namespacing (`CRYPTO_NAMESPACE`),
runs `audit_ct_binary.py` on every object file, links multi-TU implementations,
and verifies sorting correctness against `qsort` (native or via QEMU).
"""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent

PRIMS = {
    "int16": (2, "cmp_i16"),
    "int32": (4, "cmp_i32"),
    "uint32": (4, "cmp_u32"),
    "int64": (8, "cmp_i64"),
    "uint64": (8, "cmp_u64"),
}

ALL_IMPLS = (
    "ttsortavx2",
    "ttsortavx512",
    "ttsortsse42",
    "ttsortneon",
    "ttsortsve",
    "ttsortrvv",
    "ttsortportable",
)

DRIVER_C = r"""
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "crypto_sort.h"

static int cmp_i16(const void *a, const void *b) {
    int16_t x = *(const int16_t *)a, y = *(const int16_t *)b;
    return (x > y) - (x < y);
}
static int cmp_i32(const void *a, const void *b) {
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return (x > y) - (x < y);
}
static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}
static int cmp_i64(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}
static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static int check_case(int n, int mode, int unaligned, uint64_t seed) {
    size_t pad = (size_t)CRYPTO_BYTES * 2u;
    size_t sz = (size_t)(n > 0 ? n : 1) * CRYPTO_BYTES;
    unsigned char *raw_a = (unsigned char *)malloc(sz + pad);
    unsigned char *b = (unsigned char *)malloc(sz);
    if (!raw_a || !b) {
        free(raw_a);
        free(b);
        return 1;
    }
    memset(raw_a, 0xA5, sz + pad);
    unsigned char *a = raw_a + (unaligned ? (size_t)CRYPTO_BYTES : 0u);
    uint64_t s = seed;
    for (int i = 0; i < n; i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        uint64_t v = s;
        if (mode == 1) {
            v = (uint64_t)(n - i);
        } else if (mode == 2) {
            static const uint64_t ext[11] = {
                0ULL, 1ULL, 0x7FFFULL, 0x8000ULL, 0xFFFFULL,
                0x7FFFFFFFULL, 0x80000000ULL, 0xFFFFFFFFULL,
                0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL, 0xFFFFFFFFFFFFFFFFULL
            };
            v = ext[(s >> 56) % 11];
        } else if (mode == 3) {
            v = (s >> 60) & 3ULL;
        }
        memcpy(a + (size_t)i * CRYPTO_BYTES, &v, CRYPTO_BYTES);
    }
    memcpy(b, a, sz);
    crypto_sort(a, n);
    if (unaligned) {
        for (size_t j = 0; j < (size_t)CRYPTO_BYTES; j++) {
            if (raw_a[j] != 0xA5 || a[(size_t)n * CRYPTO_BYTES + j] != 0xA5) {
                fprintf(stderr, "CANARY CLOBBER n=%d mode=%d\n", n, mode);
                free(raw_a);
                free(b);
                return 1;
            }
        }
    }
    if (n > 0) {
        qsort(b, (size_t)n, CRYPTO_BYTES, CMP_FN);
        if (memcmp(a, b, (size_t)n * CRYPTO_BYTES) != 0) {
            fprintf(stderr, "MISMATCH n=%d mode=%d unaligned=%d\n", n, mode, unaligned);
            free(raw_a);
            free(b);
            return 1;
        }
    }
    free(raw_a);
    free(b);
    return 0;
}

int main(void) {
    static const int ns[] = {
        0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65,
        127, 128, 129, 255, 256, 512, 761, 768, 1024, 1536, 2048, 3072, 4096,
        6144, 8192, 12288, 16384
    };
    (void)cmp_i16; (void)cmp_i32; (void)cmp_u32; (void)cmp_i64; (void)cmp_u64;
    crypto_sort(NULL, 0);
    crypto_sort(NULL, -1);
    for (size_t k = 0; k < sizeof(ns) / sizeof(ns[0]); k++) {
        for (int mode = 0; mode < 4; mode++) {
            for (int unaligned = 0; unaligned <= 1; unaligned++) {
                if (check_case(ns[k], mode, unaligned, 0x9e3779b97f4a7c15ULL ^ (uint64_t)(k * 31 + mode * 2 + unaligned))) {
                    return 1;
                }
            }
        }
    }
    return 0;
}
"""


def run(cmd: list[str], *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, env=env)


def check_tree_metadata(base: pathlib.Path) -> list[str]:
    errors: list[str] = []
    for prim, (cbytes, _) in PRIMS.items():
        for impl in ALL_IMPLS:
            d = base / prim / impl
            if not d.is_dir():
                errors.append(f"missing export dir: {prim}/{impl}")
                continue
            for req in ("api.h", "implementors", "README", "goal-constbranch", "goal-constindex", "sort.c"):
                if not (d / req).is_file():
                    errors.append(f"{prim}/{impl}: missing {req}")
            api = (d / "api.h").read_text() if (d / "api.h").is_file() else ""
            if f"#define CRYPTO_BYTES {cbytes}" not in api:
                errors.append(f"{prim}/{impl}: api.h missing CRYPTO_BYTES {cbytes}")
            if impl == "ttsortportable":
                if (d / "architectures").exists():
                    errors.append(f"{prim}/{impl}: portable should not define architectures")
            else:
                if not (d / "architectures").is_file():
                    errors.append(f"{prim}/{impl}: missing architectures")
            if (impl == "ttsortavx512" or (impl == "ttsortavx2" and prim in ("int32", "uint32"))):
                if (d / "ttsort_avx2_i64.inc").exists():
                    errors.append(f"{prim}/{impl}: unexpected unused ttsort_avx2_i64.inc")
            if impl in ("ttsortavx2", "ttsortavx512") and prim in ("int64", "uint64"):
                if (d / "ttsort_avx2_32.inc").exists() or (d / "ttsort_avx512_32.inc").exists():
                    errors.append(f"{prim}/{impl}: unexpected unused 32-bit .inc")
            if impl == "ttsortavx512" and prim in ("int32", "uint32"):
                if (d / "ttsort_avx512_64.inc").exists():
                    errors.append(f"{prim}/{impl}: unexpected unused ttsort_avx512_64.inc")
            if prim == "int16" and impl == "ttsortavx2":
                for req in ("ttsort_vpm.inc", "ttsort_avx2_i16.inc"):
                    if not (d / req).is_file():
                        errors.append(f"{prim}/{impl}: missing {req}")
            if prim == "int16" and impl == "ttsortavx512":
                for req in ("ttsort_vpm.inc", "ttsort_avx512_i16.inc"):
                    if not (d / req).is_file():
                        errors.append(f"{prim}/{impl}: missing {req}")
            if prim == "int16" and impl in ("ttsortneon", "ttsortsse42", "ttsortsve"):
                for req in ("ttsort_vpm.inc", "ttsort_vec128_i16.inc"):
                    if not (d / req).is_file():
                        errors.append(f"{prim}/{impl}: missing {req}")
    return errors


def arch_matrix(arch: str, cc: str) -> list[tuple[str, list[str], bool]]:
    if arch == "x86_64":
        cpuinfo = pathlib.Path("/proc/cpuinfo").read_text() if pathlib.Path("/proc/cpuinfo").exists() else ""
        flags_set = set()
        for line in cpuinfo.splitlines():
            if line.startswith("flags"):
                flags_set.update(line.split(":", 1)[1].split())
                break
        has_sse42 = "sse4_2" in flags_set
        has_avx2 = "avx2" in flags_set
        has_avx512 = {"avx2", "avx512f", "avx512vl", "avx512dq", "avx512bw"}.issubset(flags_set)
        return [
            ("ttsortportable", [], True),
            ("ttsortsse42", ["-msse4.2"], has_sse42),
            ("ttsortavx2", ["-mavx2"], has_avx2),
            ("ttsortavx512", ["__AVX512_EXACT__"], has_avx512),
        ]
    if arch == "aarch64":
        return [
            ("ttsortportable", [], True),
            ("ttsortneon", [], True),
            ("ttsortsve", ["-march=armv8-a+sve"], True),
        ]
    if arch == "riscv64":
        return [
            ("ttsortportable", ["-march=rv64gc"], True),
            ("ttsortrvv", ["-march=rv64gcv"], True),
        ]
    raise SystemExit(f"unsupported --arch {arch!r}")


def isa_flags_for(prim: str, impl: str, base_flags: list[str]) -> list[str]:
    if base_flags != ["__AVX512_EXACT__"]:
        return base_flags
    if prim == "int16":
        return ["-mavx512f", "-mavx512bw", "-mno-avx512vl", "-mno-avx512dq"]
    return ["-mavx2", "-mavx512f", "-mavx512vl", "-mavx512dq", "-mno-avx512bw"]


def verify_exports(
    arch: str,
    cc: str,
    nm: str,
    objdump: str | None,
    opt_levels: list[str],
    runners: list[list[str]],
    no_run: bool,
) -> int:
    with tempfile.TemporaryDirectory(prefix="ttsort-supercop-") as td_str:
        td = pathlib.Path(td_str)
        export_dir = td / "export"
        r = run(["bash", str(ROOT / "scripts/export_supercop.sh"), str(export_dir)])
        if r.returncode != 0:
            print(f"FAIL: export_supercop.sh failed:\n{r.stderr}", file=sys.stderr)
            return 1

        base = export_dir / "crypto_sort"
        errors = check_tree_metadata(base)
        if errors:
            for e in errors:
                print(f"FAIL [meta]: {e}", file=sys.stderr)
            return 1

        hdr_dir = td / "inc"
        hdr_dir.mkdir()
        (hdr_dir / "crypto_sort.h").write_text(
            '#include "api.h"\n'
            "#define CRYPTO_NAMESPACE(s) sc_ns_test_##s\n"
            "#define crypto_sort CRYPTO_NAMESPACE(sort)\n"
            "extern void crypto_sort(void *, long long);\n"
        )
        driver = td / "driver.c"
        driver.write_text(DRIVER_C)

        audit_env = os.environ.copy()
        if objdump:
            audit_env["OBJDUMP"] = objdump

        matrix = arch_matrix(arch, cc)
        compiled = 0
        executed = 0

        for prim, (_, cmp_fn) in PRIMS.items():
            for impl, raw_flags, can_run in matrix:
                idir = base / prim / impl
                cfiles = sorted(idir.glob("*.c"))
                isa_flags = isa_flags_for(prim, impl, raw_flags)
                for opt in opt_levels:
                    objs: list[pathlib.Path] = []
                    for cf in cfiles:
                        obj = td / f"{prim}_{impl}_{opt.lstrip('-')}_{cf.stem}.o"
                        cmd = [
                            cc, opt, "-std=c99", "-fno-strict-aliasing",
                            "-Wall", "-Wextra", "-Werror", "-Wpedantic", "-Wshadow",
                            "-I", str(hdr_dir), "-I", str(idir),
                            *isa_flags, "-c", str(cf), "-o", str(obj),
                        ]
                        res = run(cmd)
                        if res.returncode != 0:
                            print(f"FAIL [compile] {prim}/{impl} ({opt}) {cf.name}:\n{res.stderr}", file=sys.stderr)
                            return 1
                        objs.append(obj)
                        compiled += 1

                        nm_res = run([nm, "--defined-only", "-g", str(obj)])
                        if nm_res.returncode != 0:
                            print(f"FAIL [nm] {prim}/{impl}: {nm_res.stderr}", file=sys.stderr)
                            return 1
                        bad_syms = []
                        for line in nm_res.stdout.splitlines():
                            parts = line.split()
                            if len(parts) >= 3:
                                sym = parts[2]
                                if not sym.startswith("sc_ns_test_"):
                                    bad_syms.append(sym)
                        if bad_syms:
                            print(f"FAIL [symbols] {prim}/{impl} {cf.name}: un-namespaced globals {bad_syms}", file=sys.stderr)
                            return 1

                        nmu_res = run([nm, "-u", str(obj)])
                        if nmu_res.returncode != 0:
                            print(f"FAIL [nm -u] {prim}/{impl}: {nmu_res.stderr}", file=sys.stderr)
                            return 1
                        heap_syms = []
                        for line in nmu_res.stdout.splitlines():
                            parts = line.split()
                            if parts and parts[-1].lstrip("_") in ("malloc", "calloc", "realloc", "free"):
                                heap_syms.append(parts[-1])
                        if heap_syms:
                            print(f"FAIL [heap] {prim}/{impl} {cf.name}: links heap symbols {heap_syms}", file=sys.stderr)
                            return 1

                        aud = run([sys.executable, str(ROOT / "scripts/audit_ct_binary.py"), str(obj)], env=audit_env)
                        if aud.returncode != 0:
                            print(f"FAIL [ct-audit] {prim}/{impl} ({opt}) {cf.name}:\n{aud.stdout}{aud.stderr}", file=sys.stderr)
                            return 1

                    # Link driver + all TUs at -O3 (and run where host/QEMU supports the ISA).
                    if opt == opt_levels[0]:
                        exe = td / f"{prim}_{impl}.bin"
                        link_cmd = [
                            cc, opt, "-std=c99", "-fno-strict-aliasing",
                            "-Wall", "-Wextra", "-Werror",
                            "-I", str(hdr_dir), "-I", str(idir),
                            f"-DCMP_FN={cmp_fn}",
                            *isa_flags, str(driver), *(str(o) for o in objs), "-o", str(exe),
                        ]
                        lres = run(link_cmd)
                        if lres.returncode != 0:
                            print(f"FAIL [link] {prim}/{impl}:\n{lres.stderr}", file=sys.stderr)
                            return 1

                        if not no_run and can_run:
                            run_cmds = runners if runners else [[]]
                            for prefix in run_cmds:
                                rres = run([*prefix, str(exe)])
                                if rres.returncode != 0:
                                    print(
                                        f"FAIL [run] {prim}/{impl} ({' '.join(prefix)}):\n{rres.stdout}{rres.stderr}",
                                        file=sys.stderr,
                                    )
                                    return 1
                                executed += 1

        print(
            f"PASS [supercop:{arch}:{cc}]: 35/35 metadata | "
            f"{compiled} TUs compiled/namespaced/CT-audited ({','.join(opt_levels)}) | "
            f"{executed} runtime suites ok"
        )
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify SUPERCOP crypto_sort exports.")
    ap.add_argument("--arch", default="x86_64", choices=("x86_64", "aarch64", "riscv64"))
    ap.add_argument("--cc", default=os.environ.get("CC", "cc"))
    ap.add_argument("--nm", default="nm")
    ap.add_argument("--objdump", default=os.environ.get("OBJDUMP"))
    ap.add_argument("--opts", default="O3,Os", help="Comma-separated optimization flags (e.g. O3,Os)")
    ap.add_argument(
        "--runner",
        action="append",
        default=[],
        help="Optional execution prefix (e.g. 'qemu-aarch64 -L /usr/aarch64-linux-gnu -cpu max,sve=on'); repeatable",
    )
    ap.add_argument("--no-run", action="store_true")
    args = ap.parse_args()

    opts = [f"-{o.lstrip('-')}" for o in args.opts.split(",") if o.strip()]
    runners = [r.split() for r in args.runner if r.strip()]
    return verify_exports(args.arch, args.cc, args.nm, args.objdump, opts, runners, args.no_run)


if __name__ == "__main__":
    raise SystemExit(main())
