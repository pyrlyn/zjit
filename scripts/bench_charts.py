#!/usr/bin/env python3
"""Render the zjit vs AsmJit benchmark charts (SVG) from docs/benchmarks/results.json.

The look comes from the shared pyrlyn-charts library (https://github.com/pyrlyn/benchcharts, Python
standard library only); install it with `python3 -m pip install -r scripts/requirements-charts.txt`.
results.json is produced by scripts/bench_asmjit.py; output goes to docs/benchmarks/*.svg.
usage: scripts/bench_charts.py [--results FILE] [--out-dir DIR]
"""
import argparse
import json
import sys
from pathlib import Path

try:
    from pyrlyn_charts import BASE, OURS, Bar, Chart, ColumnPanel, Group, Panel, Series, fmt_value
except ImportError:  # pragma: no cover
    sys.exit("pyrlyn-charts is not installed: python3 -m pip install -r scripts/requirements-charts.txt")

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "docs/benchmarks"

SERIES = [  # (results key, legend label, role, style): ours first, the baseline last
    ("zjit", "zjit (layers off)", OURS, "solid"),
    ("zjit_validate", "zjit (validate on)", OURS, "outline"),
    ("asmjit", "AsmJit", BASE, "solid"),
]
KICKER = "zjit \u00b7 benchmarks"
BADGE_NOTE = "Badge: zjit relative to AsmJit (\u00d7); outlined badge: validate on."


def legend(keys):
    return [(label, role, style) for _, label, role, style in keys]


def column_chart(path, title, subtitle, note, scen, keys, values, unit, fmt=fmt_value):
    """One card of grouped columns, one group per scenario."""
    series = [Series(label, [values(k, s) for s in scen], role=role, style=style) for k, label, role, style in keys]
    chart = Chart(title, subtitle, legend=legend(keys), columns=1, kicker=KICKER, aria=title,
                  footnote=[BADGE_NOTE if len(keys) > 2 else "Badge: zjit relative to AsmJit (\u00d7)."])
    chart.add(ColumnPanel("Per scenario", note, scen, series, unit=unit, fmt=fmt))
    write(chart, path)


def bar_chart(path, title, subtitle, card_title, note, keys, value, unit, rng=None, footnote=None):
    """One card of named horizontal bars (a single measurement per configuration)."""
    bars = []
    for k, label, role, style in keys:
        lo, hi = rng(k) if rng else (None, None)
        bars.append(Bar(value(k), role, style=style, name=label, lo=lo, hi=hi))
    chart = Chart(title, subtitle, legend=legend(keys), columns=1, kicker=KICKER, aria=title,
                  footnote=footnote or "Badge: zjit relative to AsmJit (\u00d7).")
    chart.add(Panel(card_title, note, [Group(None, bars)], unit=unit, bar_h=22))
    write(chart, path)


def write(chart, path):
    chart.save(path)
    print(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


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
    metric = lambda m: (lambda k, s: res[k]["scenarios"][s][m])

    out = args.out_dir
    column_chart(out / "throughput.svg", "Throughput: emitted instructions per second", meta,
                 "Higher is better", scen, SERIES, metric("minstr_per_s"), "million instructions per second")
    column_chart(out / "latency_p50.svg", "Latency: one function, emit + finalize, p50", meta,
                 "Lower is better", scen, SERIES, metric("p50_us_per_function"), "microseconds")
    column_chart(out / "latency_p99.svg", "Latency: one function, emit + finalize, p99", meta,
                 "Lower is better", scen, SERIES, metric("p99_us_per_function"), "microseconds")
    column_chart(out / "code_size.svg", "Generated code size", meta,
                 "Identical bytes \u00b7 lower is better", scen, [SERIES[0], SERIES[2]], metric("bytes"), "bytes",
                 fmt=lambda v: fmt_value(v, 0))
    builds = doc["build_seconds"]
    bar_chart(out / "build_time.svg", "Library build time from clean",
              "Median of 3 warm clean builds, 2 vCPU; AsmJit: CMake + Ninja Release; zjit: zig build lib ReleaseFast",
              "Library", "Lower is better", [SERIES[0], SERIES[2]], lambda k: builds[k], "seconds",
              rng=lambda k: (min(builds[k + "_all"]), max(builds[k + "_all"])) if builds.get(k + "_all") else (None, None),
              footnote="Badge: zjit relative to AsmJit (\u00d7). Thin line under a bar: min to max of the 3 builds.")
    bar_chart(out / "peak_rss.svg", "Peak RSS of the whole harness process", meta + "; GNU time %M",
              "Harness process", "All 6 scenarios \u00b7 lower is better", SERIES, lambda k: res[k]["peak_rss_mib"], "MiB",
              footnote=BADGE_NOTE)


if __name__ == "__main__":
    main()
