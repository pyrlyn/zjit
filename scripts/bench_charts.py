#!/usr/bin/env python3
"""Render the zjit vs AsmJit benchmark charts (SVG bar charts) from docs/benchmarks/results.json.

Stdlib only. Produced by scripts/bench_asmjit.py; output goes to docs/benchmarks/*.svg.
usage: scripts/bench_charts.py [--results FILE] [--out-dir DIR]
"""
import argparse
import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "docs/benchmarks"

SERIES = [  # (results key, legend label, colour)
    ("asmjit", "AsmJit", "#9aa5b1"),
    ("zjit", "zjit (layers off)", "#2f6fde"),
    ("zjit_validate", "zjit (validate on)", "#8fb4f0"),
]
WIDTH = 760
HEIGHT = 380
MARGIN_LEFT = 70
MARGIN_RIGHT = 20
MARGIN_TOP = 56
MARGIN_BOTTOM = 70
GROUP_GAP = 0.25  # fraction of a group's width left empty
GRID_LINES = 5
LEGEND_CHAR_W = 6  # approximate px per legend character at font-size 11
LEGEND_GAP = 20
FONT = "font-family='-apple-system,Segoe UI,Helvetica,Arial,sans-serif'"
NICE_STEPS = (1, 2, 2.5, 5, 10)


def nice_max(value):
    """Smallest 'nice' number (1, 2, 2.5, 5 x 10^k) >= value."""
    mag = 1.0
    while mag * 10 <= value:
        mag *= 10
    while mag > value:
        mag /= 10
    for step in NICE_STEPS:
        if step * mag >= value:
            return step * mag
    return value


def fmt(v):
    return f"{v:,.0f}" if v >= 100 else f"{v:.2f}".rstrip("0").rstrip(".")


def bar_chart(path, title, subtitle, categories, series, unit):
    """series: list of (label, colour, values aligned with categories)."""
    plot_w = WIDTH - MARGIN_LEFT - MARGIN_RIGHT
    plot_h = HEIGHT - MARGIN_TOP - MARGIN_BOTTOM
    top = nice_max(max(v for _, _, vals in series for v in vals))
    group_w = plot_w / len(categories)
    bar_w = group_w * (1 - GROUP_GAP) / len(series)
    y = lambda v: MARGIN_TOP + plot_h * (1 - v / top)
    out = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{WIDTH}' height='{HEIGHT}' "
           f"viewBox='0 0 {WIDTH} {HEIGHT}' {FONT}>",
           f"<rect width='{WIDTH}' height='{HEIGHT}' fill='#ffffff'/>",
           f"<text x='{MARGIN_LEFT}' y='22' font-size='16' font-weight='600' fill='#1f2933'>{escape(title)}</text>",
           f"<text x='{MARGIN_LEFT}' y='40' font-size='11' fill='#52606d'>{escape(subtitle)}</text>"]
    for i in range(GRID_LINES + 1):
        v = top * i / GRID_LINES
        out.append(f"<line x1='{MARGIN_LEFT}' x2='{WIDTH - MARGIN_RIGHT}' y1='{y(v):.1f}' y2='{y(v):.1f}' "
                   f"stroke='#e4e7eb'/>")
        out.append(f"<text x='{MARGIN_LEFT - 6}' y='{y(v) + 4:.1f}' font-size='10' text-anchor='end' "
                   f"fill='#52606d'>{fmt(v)}</text>")
    out.append(f"<text transform='translate(16 {MARGIN_TOP + plot_h / 2}) rotate(-90)' font-size='11' "
               f"text-anchor='middle' fill='#52606d'>{escape(unit)}</text>")
    for gi, cat in enumerate(categories):
        gx = MARGIN_LEFT + gi * group_w + group_w * GROUP_GAP / 2
        for si, (_, colour, vals) in enumerate(series):
            v = vals[gi]
            bx = gx + si * bar_w
            out.append(f"<rect x='{bx:.1f}' y='{y(v):.1f}' width='{bar_w - 2:.1f}' "
                       f"height='{MARGIN_TOP + plot_h - y(v):.1f}' fill='{colour}'/>")
            out.append(f"<text x='{bx + (bar_w - 2) / 2:.1f}' y='{y(v) - 3:.1f}' font-size='9' "
                       f"text-anchor='middle' fill='#323f4b'>{fmt(v)}</text>")
        out.append(f"<text x='{MARGIN_LEFT + (gi + 0.5) * group_w:.1f}' y='{MARGIN_TOP + plot_h + 16}' "
                   f"font-size='11' text-anchor='middle' fill='#1f2933'>{escape(cat)}</text>")
    lx = MARGIN_LEFT
    ly = HEIGHT - 22
    for label, colour, _ in series:
        out.append(f"<rect x='{lx}' y='{ly - 9}' width='10' height='10' fill='{colour}'/>")
        out.append(f"<text x='{lx + 14}' y='{ly}' font-size='11' fill='#1f2933'>{escape(label)}</text>")
        lx += 14 + LEGEND_CHAR_W * len(label) + LEGEND_GAP
    out.append("</svg>")
    path.write_text("\n".join(out) + "\n")
    print(path.relative_to(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=BENCH_DIR / "results.json")
    ap.add_argument("--out-dir", type=Path, default=BENCH_DIR)
    args = ap.parse_args()
    doc = json.loads(args.results.read_text())
    res = doc["results"]
    scen = list(res["asmjit"]["scenarios"])
    meta = (f"x86-64 codegen, Linux aarch64 Lima VM ({doc['machine']['cpus']} vCPU); "
            f"zjit {doc['commit']}, AsmJit {doc['asmjit_commit']}; "
            f"median of {doc['runs']} runs x {doc['iters']} iterations")

    def per_scenario(metric, keys=SERIES):
        return [(label, colour, [res[k]["scenarios"][s][metric] for s in scen]) for k, label, colour in keys]

    out = args.out_dir
    bar_chart(out / "throughput.svg", "Throughput: emitted instructions per second (higher is better)",
              meta, scen, per_scenario("minstr_per_s"), "million instructions / s")
    bar_chart(out / "latency_p50.svg", "Latency: one function, emit + finalize, p50 (lower is better)",
              meta, scen, per_scenario("p50_us_per_function"), "microseconds")
    bar_chart(out / "latency_p99.svg", "Latency: one function, emit + finalize, p99 (lower is better)",
              meta, scen, per_scenario("p99_us_per_function"), "microseconds")
    bar_chart(out / "code_size.svg", "Generated code size (identical bytes; lower is better)",
              meta, scen, per_scenario("bytes", SERIES[:2]), "bytes")
    bar_chart(out / "build_time.svg", "Library build time from clean (lower is better)",
              f"median of 3 warm clean builds, 2 vCPU; AsmJit: CMake + Ninja Release; zjit: zig build lib ReleaseFast",
              ["library build"],
              [(label, colour, [doc["build_seconds"][k]]) for k, label, colour in SERIES[:2]], "seconds")
    bar_chart(out / "peak_rss.svg", "Peak RSS of the whole harness process (lower is better)",
              meta + "; GNU time %M", ["all 6 scenarios"],
              [(label, colour, [res[k]["peak_rss_mib"]]) for k, label, colour in SERIES], "MiB")


if __name__ == "__main__":
    main()
