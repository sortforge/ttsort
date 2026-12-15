#!/usr/bin/env python3
"""Render bench/README.md and light/dark SVG charts from bench/results/*.json."""
import glob
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "bench", "results")
ASSETS_DIR = os.path.join(ROOT, "assets")
README_OUT = os.path.join(ROOT, "bench", "README.md")

PLATFORM_ORDER = [
    "x86_64-avx512",
    "x86_64-xeon-avx512",
    "x86_64-alderlake-avx2",
    "x86_64-epyc-zen2",
    "arm64-linux",
    "arm64-macos",
    "x86_64-alderlake-wasm",
]

PLATFORM_TITLES = {
    "x86_64-avx512": "x86-64 AVX-512",
    "x86_64-xeon-avx512": "x86-64 AVX-512",
    "x86_64-alderlake-avx2": "x86-64 AVX2 (Intel Core i3-12100 Alder Lake)",
    "x86_64-epyc-zen2": "x86-64 AVX2 (AMD EPYC 7B12 Zen 2)",
    "arm64-linux": "ARM64 Linux",
    "arm64-macos": "ARM64 macOS",
    "x86_64-alderlake-wasm": "WebAssembly SIMD128 (Intel Alder Lake, Node V8)",
}

SC_DISPLAY = {
    "ttsortavx512": "ttsort AVX-512",
    "ttsortavx2": "ttsort AVX2",
    "ttsortsse42": "ttsort SSE4.2",
    "ttsortsve": "ttsort SVE",
    "ttsortneon": "ttsort NEON",
    "ttsortportable": "ttsort portable",
    "2026avx2": "2026avx2 (djb)",
    "avx2": "avx2 (djb)",
    "sse42": "sse42 (djb)",
    "avx2useint64": "avx2useint64 (djb)",
    "useint64": "useint64 (djb)",
    "aarch64": "aarch64 (djb)",
    "neon": "neon (djb)",
    "portable4": "portable4",
    "herf": "herf",
    "radix256sml": "radix256sml",
    "stdsort": "std::sort",
}

DJB_IMPLS = {"2026avx2", "avx2", "avx2useint64", "useint64", "aarch64", "neon"}


def load_results():
    data = {}
    for path in sorted(glob.glob(os.path.join(RESULTS_DIR, "*.json"))):
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        label = obj.get("meta", {}).get("label") or os.path.splitext(os.path.basename(path))[0]
        data[label] = obj
    return data


def ordered_labels(data):
    seen = []
    for k in PLATFORM_ORDER:
        if k in data:
            seen.append(k)
    for k in sorted(data.keys()):
        if k not in seen:
            seen.append(k)
    return seen


def median_rel_iqr(records):
    rels = []
    for r in records:
        for st in r.get("impls", {}).values():
            m = st.get("median", 0.0)
            iqr = st.get("iqr", 0.0)
            if m > 0:
                rels.append(100.0 * iqr / m)
    return statistics.median(rels) if rels else 0.0


def short_cc(cc_str):
    if not cc_str:
        return "-"
    parts = cc_str.split()
    if "clang" in cc_str.lower():
        for i, p in enumerate(parts):
            if p == "version" and i + 1 < len(parts):
                return f"Clang {parts[i + 1].split('-')[0]}"
    if parts:
        return f"GCC {parts[-1]}" if parts[0] in ("cc", "gcc") else cc_str[:32]
    return cc_str[:32]


def fmt_md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |"]
    out.append("|" + "|".join(["---:" if i > 0 else "---:" for i in range(len(headers))]) + "|")
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def fmt_md_table_left_first(headers, rows):
    out = ["| " + " | ".join(headers) + " |"]
    aligns = ["---"] + ["---:" for _ in range(len(headers) - 1)]
    out.append("| " + " | ".join(aligns) + " |")
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def by_suite(records, suite):
    return [r for r in records if r.get("suite") == suite]


def render_supercop_section(data, labels):
    lines = ["## eBACS / SUPERCOP 2026", ""]
    for label in labels:
        recs = by_suite(data[label]["records"], "supercop")
        if not recs:
            continue
        meta = data[label]["meta"]
        unit = recs[0]["unit"]
        title = PLATFORM_TITLES.get(label, label)
        if label in ("x86_64-avx512", "x86_64-xeon-avx512"):
            title = f"x86-64 AVX-512 ({meta.get('cpu_model', 'AVX-512')})"
        elif label == "arm64-linux":
            isas = meta.get("isa_highlights", [])
            has_sve = "sve" in isas
            cpu = meta.get("cpu_model", "ARM64")
            title = f"ARM64 Linux ({cpu}, {'SVE + NEON' if has_sve else 'NEON'})"
        elif label == "arm64-macos":
            cpu = meta.get("cpu_model", "Apple Silicon")
            title = f"ARM64 macOS ({cpu}, NEON)"
        lines.append(f"### {title} ({unit})")
        lines.append("")

        for prim in ("int16", "int32", "int64", "uint64"):
            precs = sorted([r for r in recs if r["primitive"] == prim], key=lambda x: x["n"])
            if not precs:
                continue
            impl_names = list(precs[0]["impls"].keys())
            has_djb = any(k in DJB_IMPLS for k in impl_names)
            has_sse_pair = ("ttsortsse42" in impl_names) and ("sse42" in impl_names)
            has_p4 = (prim == "int16") and ("portable4" in impl_names)

            headers = ["N"] + [SC_DISPLAY.get(k, k) for k in impl_names]
            if has_djb:
                headers.append("best vs djb")
            elif has_p4:
                headers.append("best vs portable4")
            if has_sse_pair:
                headers.append("SSE4.2 vs djb")

            rows = []
            for r in precs:
                im = r["impls"]
                row = [str(r["n"])] + [f"{im[k]['median']:.2f}" for k in impl_names]
                tt_vals = [im[k]["median"] for k in impl_names if k.startswith("ttsort") and k != "ttsortportable"]
                best_tt = min(tt_vals) if tt_vals else min(im[k]["median"] for k in impl_names if k.startswith("ttsort"))
                if has_djb:
                    best_djb = min(im[k]["median"] for k in impl_names if k in DJB_IMPLS)
                    row.append(f"{best_djb / best_tt:.2f}×")
                elif has_p4:
                    p4 = im["portable4"]["median"]
                    row.append(f"{p4 / best_tt:.2f}×")
                if has_sse_pair:
                    row.append(f"{im['sse42']['median'] / im['ttsortsse42']['median']:.2f}×")
                rows.append(row)

            lines.append(f"#### `crypto_sort/{prim}`")
            lines.append("")
            lines.append(fmt_md_table(headers, rows))
            lines.append("")
    return "\n".join(lines)


def render_srr_section(data, labels):
    lines = [
        "## sort-research-rs",
        "",
        "Only `ttsort` is constant-time; every other contender is data-dependent.",
        "",
    ]

    # Constant-time distribution invariance highlight from best x86-64 platform with SRR data
    invar_label = None
    for cand_lbl in ("x86_64-avx512", "x86_64-xeon-avx512", "x86_64-alderlake-avx2", "x86_64-epyc-zen2"):
        if cand_lbl in data and by_suite(data[cand_lbl]["records"], "srr"):
            invar_label = cand_lbl
            break
    if invar_label:
        srecs = by_suite(data[invar_label]["records"], "srr")
        i32_recs = [r for r in srecs if r["type"] == "i32"]
        if i32_recs:
            unit = i32_recs[0]["unit"]
            lines.append(f"### Constant-Time Distribution Invariance (`i32`, {PLATFORM_TITLES.get(invar_label, invar_label)}) ({unit})")
            lines.append("")
            lines.append("`ttsort` executes the exact same instruction stream on every input; its latency ratio across `random`, `random_d20` (heavy duplicates), and `descending` stays near 1.00× while data-dependent sorts swing dramatically.")
            lines.append("")
            for target_n in (1024, 16384):
                by_dist = {r["dist"]: r for r in i32_recs if r["n"] == target_n}
                if len(by_dist) == 3:
                    impls = list(by_dist["random"]["impls"].keys())
                    rows = []
                    for k in impls:
                        v_r = by_dist["random"]["impls"][k]["median"]
                        v_d = by_dist["random_d20"]["impls"][k]["median"]
                        v_desc = by_dist["descending"]["impls"][k]["median"]
                        spread = max(v_r, v_d, v_desc) / max(min(v_r, v_d, v_desc), 1e-9)
                        name = "ttsort (CT)" if k == "ttsort" else k
                        rows.append([name, f"{v_r:.2f}", f"{v_d:.2f}", f"{v_desc:.2f}", f"{spread:.2f}×"])
                    lines.append(f"#### `N = {target_n:,}`")
                    lines.append("")
                    lines.append(fmt_md_table_left_first(["Implementation", "random", "random_d20", "descending", "spread"], rows))
                    lines.append("")

    for label in labels:
        recs = [r for r in by_suite(data[label]["records"], "srr") if r["dist"] == "random"]
        if not recs:
            continue
        meta = data[label]["meta"]
        unit = recs[0]["unit"]
        backend = recs[0].get("backend", "")
        title = PLATFORM_TITLES.get(label, label)
        if label in ("x86_64-avx512", "x86_64-xeon-avx512"):
            title = f"x86-64 AVX-512 ({meta.get('cpu_model', 'AVX-512')})"
        elif label == "arm64-linux":
            title = f"ARM64 Linux ({meta.get('cpu_model', 'ARM64')}, backend={backend})"
        elif label == "arm64-macos":
            title = f"ARM64 macOS ({meta.get('cpu_model', 'Apple Silicon')}, backend={backend})"
        lines.append(f"### {title} ({unit})")
        lines.append("")
        for ty in ("i32", "u64", "f32"):
            trecs = sorted([r for r in recs if r["type"] == ty], key=lambda x: x["n"])
            if not trecs:
                continue
            impls = list(trecs[0]["impls"].keys())
            headers = ["N"] + [("ttsort (CT)" if k == "ttsort" else k) for k in impls]
            has_vq = "vqsort" in impls
            has_x86 = "x86-simd" in impls
            if has_vq:
                headers.append("vs vqsort")
            if has_x86:
                headers.append("vs x86-simd")
            if not has_vq and not has_x86 and "ipnsort" in impls:
                headers.append("vs ipnsort")
            rows = []
            for r in trecs:
                im = r["impls"]
                tt = im["ttsort"]["median"]
                row = [str(r["n"])] + [f"{im[k]['median']:.2f}" for k in impls]
                if has_vq:
                    row.append(f"{im['vqsort']['median'] / tt:.2f}×")
                if has_x86:
                    row.append(f"{im['x86-simd']['median'] / tt:.2f}×")
                if not has_vq and not has_x86 and "ipnsort" in impls:
                    row.append(f"{im['ipnsort']['median'] / tt:.2f}×")
                rows.append(row)
            lines.append(f"#### `{ty}`")
            lines.append("")
            lines.append(fmt_md_table(headers, rows))
            lines.append("")
    return "\n".join(lines)


def render_wasm_section(data, labels):
    wasm_labels = [l for l in labels if by_suite(data[l]["records"], "wasm")]
    if not wasm_labels:
        return ""
    lines = [
        "## WebAssembly SIMD128",
        "",
        "Real JIT/AOT WebAssembly execution (`ns/el`), single-process interleaved with exact output verification. `ttsort_wasm128` and `ttsort_scalar` are constant-time; `rust_ipnsort` and `js_typedarray` (`TypedArray.prototype.sort`) are data-dependent.",
        "",
    ]
    for label in wasm_labels:
        recs = by_suite(data[label]["records"], "wasm")
        meta = data[label]["meta"]
        cpu = meta.get("cpu_model", label)
        runtimes = []
        for r in recs:
            rt = r.get("runtime", "wasm")
            if rt not in runtimes:
                runtimes.append(rt)
        for rt in runtimes:
            rrecs = [r for r in recs if r.get("runtime") == rt]
            rt_ver = meta.get("node", "") if rt == "node-v8" else meta.get("wasmtime", "")
            rt_title = f"Node.js V8 ({rt_ver})" if rt == "node-v8" else f"Wasmtime Cranelift ({rt_ver})"
            lines.append(f"### {rt_title} on {cpu} (ns/el)")
            lines.append("")
            ops = []
            for r in rrecs:
                if r["op"] not in ops:
                    ops.append(r["op"])
            for op in ops:
                orecs = sorted([r for r in rrecs if r["op"] == op], key=lambda x: x["n"])
                impls = list(orecs[0]["impls"].keys())
                headers = ["N"] + impls + ["SIMD128 vs scalar"]
                if "js_typedarray" in impls:
                    headers.append("vs JS sort")
                if "rust_ipnsort" in impls:
                    headers.append("vs Rust ipnsort")
                rows = []
                for r in orecs:
                    im = r["impls"]
                    w = im["ttsort_wasm128"]["median"]
                    row = [str(r["n"])] + [f"{im[k]['median']:.2f}" for k in impls]
                    row.append(f"{im['ttsort_scalar']['median'] / w:.2f}×")
                    if "js_typedarray" in impls:
                        row.append(f"{im['js_typedarray']['median'] / w:.2f}×")
                    if "rust_ipnsort" in impls:
                        row.append(f"{im['rust_ipnsort']['median'] / w:.2f}×")
                    rows.append(row)
                lines.append(f"#### `{op}`")
                lines.append("")
                lines.append(fmt_md_table(headers, rows))
                lines.append("")
    return "\n".join(lines)


def render_primitives_section(data, labels):
    prim_labels = [l for l in labels if by_suite(data[l]["records"], "primitives")]
    if not prim_labels:
        return ""
    lines = [
        "## Oblivious Primitives",
        "",
        "Single-process interleaved benchmarks across every native backend compiled into isolated shared libraries (`./bench/bench.sh --primitives`).",
        "",
    ]
    # Keep the most informative platforms (Xeon AVX-512 ladder, ARM64 Linux SVE/NEON, Apple Silicon NEON)
    keep = [l for l in ("x86_64-avx512", "x86_64-xeon-avx512", "x86_64-alderlake-avx2", "arm64-linux", "arm64-macos") if l in prim_labels]
    if not keep:
        keep = prim_labels
    for label in keep:
        recs = by_suite(data[label]["records"], "primitives")
        meta = data[label]["meta"]
        unit = recs[0]["unit"]
        title = PLATFORM_TITLES.get(label, label)
        if label in ("x86_64-avx512", "x86_64-xeon-avx512"):
            title = f"x86-64 AVX-512 ({meta.get('cpu_model', 'AVX-512')})"
        elif label == "arm64-linux":
            title = f"ARM64 Linux ({meta.get('cpu_model', 'ARM64')})"
        elif label == "arm64-macos":
            title = f"ARM64 macOS ({meta.get('cpu_model', 'Apple Silicon')})"
        lines.append(f"### {title} ({unit})")
        lines.append("")
        ops = []
        for r in recs:
            if r["op"] not in ops:
                ops.append(r["op"])
        for op in ops:
            orecs = sorted([r for r in recs if r["op"] == op], key=lambda x: x["n"])
            impls = list(orecs[0]["impls"].keys())
            last_col = impls[-1]
            ratio_hdr = f"best vs {last_col}"
            headers = ["N"] + impls + [ratio_hdr]
            rows = []
            for r in orecs:
                im = r["impls"]
                best_v = im[impls[0]]["median"]
                base_v = im[last_col]["median"]
                row = [str(r["n"])] + [f"{im[k]['median']:.2f}" for k in impls] + [f"{base_v / best_v:.2f}×"]
                rows.append(row)
            lines.append(f"#### `{op}`")
            lines.append("")
            lines.append(fmt_md_table(headers, rows))
            lines.append("")
    return "\n".join(lines)


def render_supercop_svg(data, dark=False):
    """Regenerate assets/supercop-{light,dark}.svg preserving exact lollipop design."""
    src = data.get("x86_64-xeon-avx512") or data.get("x86_64-avx512")
    if not src:
        return None
    recs = by_suite(src["records"], "supercop")

    def get_med(prim, n, impl):
        for r in recs:
            if r["primitive"] == prim and r["n"] == n:
                return r["impls"].get(impl, {}).get("median")
        return None

    def ratios_for(prim, n, entries):
        djb = get_med(prim, n, "2026avx2")
        out = []
        for lbl, key, tier in entries:
            v = get_med(prim, n, key)
            if v is not None and djb:
                out.append((lbl, djb / v, tier))
        return out

    i32_entries = [
        ("ttsort AVX-512", "ttsortavx512", "top"),
        ("ttsort AVX2", "ttsortavx2", "mid"),
        ("djbsort", "2026avx2", "base"),
        ("radix256sml", "radix256sml", "base"),
    ]
    i64_entries = [
        ("ttsort AVX-512", "ttsortavx512", "top"),
        ("ttsort AVX2", "ttsortavx2", "mid"),
        ("djbsort", "2026avx2", "base"),
        ("std::sort", "stdsort", "base"),
    ]

    i32_1k = ratios_for("int32", 1024, i32_entries)
    i32_64k = ratios_for("int32", 65536, i32_entries)
    i64_1k = ratios_for("int64", 1024, i64_entries)
    i64_64k = ratios_for("int64", 65536, i64_entries)
    if not (i32_1k and i32_64k and i64_1k and i64_64k):
        return None

    all_vals = [v for grp in (i32_1k, i32_64k, i64_1k, i64_64k) for _, v, _ in grp]
    max_val = max(3.0, max(all_vals) * 1.08)

    pal = {
        "text": "#F0F6FC" if dark else "#1F2328",
        "muted": "#ADB7C2" if dark else "#59636E",
        "rule": "#3D444D" if dark else "#D1D9E0",
        "dash": "#6E7681" if dark else "#AAB5C0",
        "track": "#2B3139" if dark else "#E3E8ED",
        "top": "#FF633E",
        "top_txt": "#FF876B" if dark else "#C23915",
        "mid": "#FFDB55" if dark else "#F6A910",
        "low": "#58A6FF" if dark else "#2563EB",
        "base": "#929CAA" if dark else "#717D8E",
    }

    track_w = 271.0
    x1, x2 = 318.0, 711.0
    v1_x = 681.0
    v2_x = 1074.0
    unit_px = track_w / max_val
    row_step = 40.0

    def draw_group(name, left_rows, right_rows, y_top, draw_sep):
        parts = [f'  <g aria-label="{name}">']
        if draw_sep:
            parts.append(f'    <path d="M6 {y_top - 16:.0f}H1074" stroke="{pal["rule"]}" stroke-width="1.5"/>')
        parts.append(f'    <text x="6" y="{y_top + 20:.0f}" font-size="23" font-weight="600">{name}</text>')
        for idx, (lbl, _, tier) in enumerate(left_rows):
            y = y_top + 20 + idx * row_step
            if tier in ("top", "mid", "low"):
                parts.append(f'    <text x="97" y="{y:.0f}" font-size="21" font-weight="600">{lbl}</text>')
            else:
                parts.append(f'    <text x="97" y="{y:.0f}" font-size="21" fill="{pal["muted"]}">{lbl}</text>')

        dash_h = len(left_rows) * row_step - 8
        for col_lbl, x0, vx, rows in (
            ("1,024 elements", x1, v1_x, left_rows),
            ("65,536 elements", x2, v2_x, right_rows),
        ):
            parts.append(f'    <g aria-label="{col_lbl}">')
            bx = x0 + unit_px
            parts.append(f'      <path d="M{bx:.1f} {y_top - 4:.0f}v{dash_h:.0f}" stroke="{pal["dash"]}" stroke-width="1.7" stroke-dasharray="4 4"/>')
            for idx, (_, val, tier) in enumerate(rows):
                cy = y_top + 12 + idx * row_step
                ty = cy + 8
                w = max(4.0, min(track_w, val * unit_px))
                cx = x0 + w
                col = pal[tier]
                sw = 10 if tier in ("top", "mid", "low") else 8
                r = 9 if tier in ("top", "mid", "low") else 7.5
                parts.append(f'      <path d="M{x0:.0f} {cy:.0f}h{track_w:.0f}" stroke="{pal["track"]}" stroke-width="2"/>')
                parts.append(f'      <path d="M{x0:.0f} {cy:.0f}h{w:.1f}" stroke="{col}" stroke-width="{sw}"/>')
                parts.append(f'      <circle cx="{cx:.1f}" cy="{cy:.0f}" r="{r}" fill="{col}"/>')
                if tier == "top":
                    parts.append(f'      <text x="{vx:.0f}" y="{ty:.0f}" font-size="22" font-weight="600" fill="{pal["top_txt"]}" text-anchor="end">{val:.2f}×</text>')
                else:
                    parts.append(f'      <text x="{vx:.0f}" y="{ty:.0f}" font-size="22" text-anchor="end">{val:.2f}×</text>')
            parts.append("    </g>")
        parts.append("  </g>")
        return "\n".join(parts)

    g1 = draw_group("int32", i32_1k, i32_64k, 66, False)
    g2 = draw_group("int64", i64_1k, i64_64k, 246, True)
    height = 416
    cpu_lbl = src["meta"].get("cpu_model", "x86-64 AVX-512")
    desc = (
        f"SUPERCOP 2026, {cpu_lbl}. Speed relative to djbsort (2026avx2). "
        f"At 1,024 and 65,536 elements, ttsort AVX-512 reaches {i32_1k[0][1]:.2f}× and {i32_64k[0][1]:.2f}× for int32, "
        f"and {i64_1k[0][1]:.2f}× and {i64_64k[0][1]:.2f}× for int64."
    )
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{height}" viewBox="0 0 1080 {height}" fill="{pal["text"]}" role="img" aria-labelledby="title description" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" style="font-variant-numeric:tabular-nums">
  <title id="title">Sorting speed relative to djbsort</title>
  <desc id="description">{desc}</desc>
  <text x="6" y="27" font-size="20" fill="{pal["muted"]}">SUPERCOP 2026 (x86-64)</text>
  <text x="318" y="27" font-size="22" font-weight="600">1,024 elements</text>
  <text x="711" y="27" font-size="22" font-weight="600">65,536 elements</text>
  <path d="M6 45H1074" stroke="{pal["rule"]}" stroke-width="1.5"/>
{g1}
{g2}
</svg>
'''


def render_backends_svg(data, dark=False):
    """Generate assets/backends-{light,dark}.svg showcasing all 0.2.0 SIMD backends."""
    rows_spec = []

    def sc_ratio(label, prim, n, impl, base_impl):
        if label not in data:
            return None
        for r in by_suite(data[label]["records"], "supercop"):
            if r["primitive"] == prim and r["n"] == n:
                v = r["impls"].get(impl, {}).get("median")
                b = r["impls"].get(base_impl, {}).get("median")
                if v and b:
                    return b / v
        return None

    def wasm_ratio(label, runtime, op, n, base_impl):
        if label not in data:
            return None
        for r in by_suite(data[label]["records"], "wasm"):
            if r.get("runtime") == runtime and r["op"] == op and r["n"] == n:
                v = r["impls"].get("ttsort_wasm128", {}).get("median")
                b = r["impls"].get(base_impl, {}).get("median")
                if v and b:
                    return b / v
        return None

    # Gather cross-ISA highlight rows (1024 and 65536, int32 & int64)
    avx512_lbl = "x86_64-xeon-avx512" if "x86_64-xeon-avx512" in data else "x86_64-avx512"
    cand = [
        ("AVX-512 vs djbsort (int64)", sc_ratio(avx512_lbl, "int64", 1024, "ttsortavx512", "2026avx2"),
         sc_ratio(avx512_lbl, "int64", 65536, "ttsortavx512", "2026avx2"), "top"),
        ("AVX2 vs djbsort (int64)", sc_ratio("x86_64-alderlake-avx2", "int64", 1024, "ttsortavx2", "2026avx2"),
         sc_ratio("x86_64-alderlake-avx2", "int64", 65536, "ttsortavx2", "2026avx2"), "mid"),
        ("SSE4.2 vs djb sse42 (int32)", sc_ratio("x86_64-alderlake-avx2", "int32", 1024, "ttsortsse42", "sse42"),
         sc_ratio("x86_64-alderlake-avx2", "int32", 65536, "ttsortsse42", "sse42"), "low"),
        ("SSE4.2 vs djb sse42 (int64)", sc_ratio("x86_64-alderlake-avx2", "int64", 1024, "ttsortsse42", "sse42"),
         sc_ratio("x86_64-alderlake-avx2", "int64", 65536, "ttsortsse42", "sse42"), "low"),
        ("ARM64 SVE vs djb (int32)", sc_ratio("arm64-linux", "int32", 1024, "ttsortsve", "aarch64"),
         sc_ratio("arm64-linux", "int32", 65536, "ttsortsve", "aarch64"), "green"),
        ("ARM64 NEON vs djb (int32)", sc_ratio("arm64-macos", "int32", 1024, "ttsortneon", "aarch64"),
         sc_ratio("arm64-macos", "int32", 65536, "ttsortneon", "aarch64"), "green"),
    ]
    w_lbl = "x86_64-alderlake-wasm" if "x86_64-alderlake-wasm" in data else "x86_64-xeon-wasm"
    cand.append((
        "WASM128 vs JS sort (int32)",
        wasm_ratio(w_lbl, "node-v8", "i32", 1024, "js_typedarray"),
        wasm_ratio(w_lbl, "node-v8", "i32", 65536, "js_typedarray"),
        "purple",
    ))
    cand.append((
        "WASM128 vs scalar (int32)",
        wasm_ratio(w_lbl, "node-v8", "i32", 1024, "ttsort_scalar"),
        wasm_ratio(w_lbl, "node-v8", "i32", 65536, "ttsort_scalar"),
        "purple",
    ))

    for lbl, r1, r2, tier in cand:
        if r1 is not None and r2 is not None:
            rows_spec.append((lbl, r1, r2, tier))
    if not rows_spec:
        return None

    pal = {
        "text": "#F0F6FC" if dark else "#1F2328",
        "muted": "#ADB7C2" if dark else "#59636E",
        "rule": "#3D444D" if dark else "#D1D9E0",
        "dash": "#6E7681" if dark else "#AAB5C0",
        "track": "#2B3139" if dark else "#E3E8ED",
        "top": "#FF633E",
        "mid": "#FFDB55" if dark else "#F6A910",
        "low": "#58A6FF" if dark else "#2563EB",
        "green": "#3FB950" if dark else "#1A7F37",
        "purple": "#BC8CFF" if dark else "#8250DF",
    }

    max_val = max(v for _, r1, r2, _ in rows_spec for v in (r1, r2)) * 1.08
    track_w = 240.0
    x1, x2 = 345.0, 725.0
    v1_x, v2_x = 695.0, 1074.0
    unit_px = track_w / max_val
    y0 = 76.0
    step = 44.0
    height = int(y0 + len(rows_spec) * step + 18)

    body = []
    dash_h = len(rows_spec) * step - 8
    for x in (x1, x2):
        bx = x + unit_px
        body.append(f'  <path d="M{bx:.1f} {y0 - 16:.0f}v{dash_h:.0f}" stroke="{pal["dash"]}" stroke-width="1.7" stroke-dasharray="4 4"/>')

    for idx, (lbl, r1, r2, tier) in enumerate(rows_spec):
        cy = y0 + idx * step
        ty = cy + 7
        col = pal[tier]
        body.append(f'  <text x="6" y="{ty:.0f}" font-size="20" font-weight="600">{lbl}</text>')
        for x, vx, val in ((x1, v1_x, r1), (x2, v2_x, r2)):
            w = max(4.0, min(track_w, val * unit_px))
            body.append(f'  <path d="M{x:.0f} {cy:.0f}h{track_w:.0f}" stroke="{pal["track"]}" stroke-width="2"/>')
            body.append(f'  <path d="M{x:.0f} {cy:.0f}h{w:.1f}" stroke="{col}" stroke-width="10"/>')
            body.append(f'  <circle cx="{x + w:.1f}" cy="{cy:.0f}" r="9" fill="{col}"/>')
            body.append(f'  <text x="{vx:.0f}" y="{ty:.0f}" font-size="21" font-weight="600" text-anchor="end">{val:.2f}×</text>')

    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{height}" viewBox="0 0 1080 {height}" fill="{pal["text"]}" role="img" aria-labelledby="title description" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" style="font-variant-numeric:tabular-nums">
  <title id="title">ttsort v0.2.0 speedups across SIMD architectures</title>
  <desc id="description">Speedup relative to each architecture baseline (dashed line = 1.00×) at 1,024 and 65,536 elements across x86-64 AVX-512, AVX2, SSE4.2, ARM64 SVE/NEON, and WebAssembly SIMD128.</desc>
  <text x="6" y="27" font-size="20" fill="{pal["muted"]}">ttsort v0.2.0 Cross-ISA</text>
  <text x="345" y="27" font-size="21" font-weight="600">1,024 elements</text>
  <text x="725" y="27" font-size="21" font-weight="600">65,536 elements</text>
  <path d="M6 45H1074" stroke="{pal["rule"]}" stroke-width="1.5"/>
{chr(10).join(body)}
</svg>
'''


def main():
    data = load_results()
    if not data:
        sys.exit(f"No JSON files found in {RESULTS_DIR}")
    labels = ordered_labels(data)

    # Hardware provenance table
    hw_rows = []
    for label in labels:
        m = data[label]["meta"]
        isas = ", ".join(m.get("isa_highlights", [])) or m.get("arch", "")
        iqr_pct = median_rel_iqr(data[label]["records"])
        hw_rows.append([
            f"`{label}`",
            m.get("cpu_model", ""),
            isas,
            m.get("os", ""),
            short_cc(m.get("cc", "")),
            f"{iqr_pct:.1f}%",
        ])

    parts = [
        "# Benchmarks",
        "",
        "All benchmark harnesses live in this directory and emit structured JSON into [`bench/results/`](results/). Third-party suites (SUPERCOP 2026 and `sort-research-rs`) are downloaded on demand into `build/bench-cache/` and verified for exact output equality before timing.",
        "",
        "<picture>",
        '  <source media="(prefers-color-scheme: dark)" srcset="../assets/backends-dark.svg">',
        '  <img alt="ttsort v0.2.0 speedups across SIMD architectures" src="../assets/backends-light.svg" width="100%">',
        "</picture>",
        "",
        "## Running",
        "",
        "```bash",
        "make bench                               # local throughput (bench_ttsort.c)",
        "./bench/bench.sh <git-ref>               # single-process interleaved A/B vs a git ref",
        "make bench-supercop                      # head-to-head vs eBACS / SUPERCOP 2026 (int16/32/64, uint64)",
        "make bench-srr                           # head-to-head vs sort-research-rs (i32/u64/f32 x 3 dists)",
        "make bench-primitives                    # interleaved oblivious primitives across native backends",
        "make bench-wasm                          # WebAssembly SIMD128 (Node/V8 + Wasmtime)",
        "make bench-all                           # supercop + srr + primitives",
        "./bench/bench.sh --json-out out.json --all && python3 bench/render.py",
        "```",
        "",
        "## Methodology & Hardware",
        "",
        "Every result below is a single-process, warmup-stabilized blocked interleaved median (lower is better). Each `ttsort` backend is compiled with strict target ISA flags (`-msse4.2 -mno-avx`, `-mavx2 -mno-avx512f`, `-fno-tree-vectorize` for portable) so no backend silently benefits from higher host instructions; third-party SUPERCOP contenders use upstream `-march=native -mtune=native`.",
        "",
        "- **x86-64 units:** `cyc/el` via serialized `lfence + rdtscp` reference cycles, CPU-pinned with `taskset -c 0`.",
        "- **ARM64 & WebAssembly units:** `ns/el` via `CLOCK_UPTIME_RAW` (macOS), `CLOCK_MONOTONIC` (Linux / Wasmtime), or `process.hrtime.bigint()` (Node.js V8).",
        "- **RISC-V RVV 1.0:** Formally tested and verified under QEMU (`VL=128/256/512`), intentionally excluded from timing tables until measured on real RVV 1.0 silicon.",
        "",
        fmt_md_table_left_first(["Platform", "CPU", "ISAs", "OS", "Compiler", "Med IQR"], hw_rows),
        "",
        "---",
        "",
        render_supercop_section(data, labels),
        "---",
        "",
        render_srr_section(data, labels),
    ]

    wasm_md = render_wasm_section(data, labels)
    if wasm_md:
        parts.extend(["---", "", wasm_md])

    prim_md = render_primitives_section(data, labels)
    if prim_md:
        parts.extend(["---", "", prim_md])

    with open(README_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(parts).rstrip() + "\n")
    print(f"Wrote {README_OUT}")

    for dark, suffix in ((False, "light"), (True, "dark")):
        svg = render_supercop_svg(data, dark=dark)
        if svg:
            p = os.path.join(ASSETS_DIR, f"supercop-{suffix}.svg")
            with open(p, "w", encoding="utf-8") as f:
                f.write(svg)
            print(f"Wrote {p}")
        bsvg = render_backends_svg(data, dark=dark)
        if bsvg:
            p = os.path.join(ASSETS_DIR, f"backends-{suffix}.svg")
            with open(p, "w", encoding="utf-8") as f:
                f.write(bsvg)
            print(f"Wrote {p}")


if __name__ == "__main__":
    main()
