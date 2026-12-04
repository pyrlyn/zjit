#!/usr/bin/env python3
"""Build and run the zjit vs AsmJit codegen benchmark, write docs/benchmarks/results.json.

Runs on the benchmark machine described in docs/benchmarks/ENVIRONMENT.md.
Stdlib only. Steps:
  1. clean builds of libasmjit (CMake + Ninja, Release) and libpyrlyn-jit (zig build lib,
     ReleaseFast), one untimed warm-up (fills Zig's global cache and the OS file cache), then
     timed BUILD_REPEATS times each (median is reported);
  2. the harnesses bench/asmjit_bench (C++) and zig-out/bin/bench_x86_64 (Zig), run
     alternately RUNS times with ITERS iterations per scenario; peak RSS of each harness
     process comes from GNU time (`/usr/bin/time -f %M`). os.wait4() is not used: on Linux a
     child spawned from Python inherits the Python process's RSS high-water mark at exec;
  3. the zjit harness rebuilt with -Dvalidate=true and run the same way (optional series).

usage: scripts/bench_asmjit.py --asmjit ../asmjit [--runs N] [--iters N] [--out FILE]
"""
import argparse
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench"
SCENARIOS = ["straight", "calls", "loops", "mem", "avx", "avx512"]
DEFAULT_RUNS = 9
DEFAULT_ITERS = 5000
BUILD_REPEATS = 3
KIB_PER_MIB = 1024
GNU_TIME = os.environ.get("GNU_TIME", "/usr/bin/time")
JOBS = os.environ.get("BENCH_JOBS")
RSS_MARK = "PEAK_RSS_KIB="
LINE_RE = re.compile(r"^(asmjit|pyrlyn_jit)\s+(\S+)\s+(.*)$")
FIELD_RE = re.compile(r"(\w+)=(\S+)")


def run(cmd, cwd=ROOT, env=None):
    subprocess.run(cmd, cwd=cwd, env=env, check=True, stdout=subprocess.DEVNULL)


def timed(cmd, cwd=ROOT):
    t0 = time.monotonic()
    run(cmd, cwd=cwd)
    return time.monotonic() - t0


def build_asmjit(src, build_dir):
    shutil.rmtree(build_dir, ignore_errors=True)
    t0 = time.monotonic()
    run(["cmake", "-S", str(src), "-B", str(build_dir), "-G", "Ninja",
         "-DCMAKE_BUILD_TYPE=Release", "-DASMJIT_STATIC=ON"])
    run(["ninja", "-C", str(build_dir)] + (["-j", JOBS] if JOBS else []))
    return time.monotonic() - t0


def build_zjit(extra):
    shutil.rmtree(ROOT / ".zig-cache", ignore_errors=True)
    shutil.rmtree(ROOT / "zig-out", ignore_errors=True)
    return timed(["zig", "build", "lib", "-Doptimize=ReleaseFast"] + (["-j" + JOBS] if JOBS else []) + extra)


def run_harness(cmd, env=None):
    """Run one harness process; return (parsed lines, peak RSS in KiB)."""
    proc = subprocess.run([GNU_TIME, "-f", RSS_MARK + "%M"] + cmd, cwd=BENCH, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        sys.exit(f"{cmd[0]} failed:\n{proc.stdout}")
    rows, rss = {}, None
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith(RSS_MARK):
            rss = int(line[len(RSS_MARK):])
        m = LINE_RE.match(line)
        if m:
            rows[m.group(2)] = {k: float(v) for k, v in FIELD_RE.findall(m.group(3))}
    return rows, rss


def collect(series, runs):
    """series: {name: (cmd, env)}; runs alternate between series to spread drift evenly."""
    raw = {name: {"rows": [], "rss_kib": []} for name in series}
    for _ in range(runs):
        for name, (cmd, env) in series.items():
            rows, rss = run_harness(cmd, env)
            raw[name]["rows"].append(rows)
            raw[name]["rss_kib"].append(rss)
    result = {}
    for name, data in raw.items():
        per = {}
        for s in SCENARIOS:
            vals = [r[s] for r in data["rows"]]
            avg = statistics.median(v["avg_ns_per_instr"] for v in vals)
            per[s] = {
                "instrs": int(vals[0]["instrs"]),
                "bytes": int(vals[0]["bytes"]),
                "median_ns_per_instr": round(avg, 3),
                "min_ns_per_instr": round(min(v["min_ns_per_instr"] for v in vals), 3),
                "minstr_per_s": round(1e3 / avg, 1),
                "p50_us_per_function": round(statistics.median(v["p50_ns"] for v in vals) / 1e3, 3),
                "p99_us_per_function": round(statistics.median(v["p99_ns"] for v in vals) / 1e3, 3),
            }
        result[name] = {"scenarios": per,
                        "peak_rss_mib": round(statistics.median(data["rss_kib"]) / KIB_PER_MIB, 2)}
    return result, raw


def tool_version(cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.splitlines()[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asmjit", required=True, type=Path, help="AsmJit source tree")
    ap.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    ap.add_argument("--iters", type=int, default=DEFAULT_ITERS)
    ap.add_argument("--machine-label", help="Short benchmark environment label for chart subtitles")
    ap.add_argument("--out", type=Path, default=ROOT / "docs/benchmarks/results.json")
    args = ap.parse_args()
    asmjit_src = args.asmjit.resolve()
    asmjit_build = BENCH / "asmjit-build"
    (BENCH / "out").mkdir(exist_ok=True)

    build_asmjit(asmjit_src, asmjit_build)
    asmjit_build_s = [build_asmjit(asmjit_src, asmjit_build) for _ in range(BUILD_REPEATS)]
    run(["c++", "-O2", "-std=c++20", "-DASMJIT_STATIC", "-I", str(asmjit_src),
         "bench/asmjit_bench.cpp", str(asmjit_build / "libasmjit.a"), "-o", "bench/asmjit_bench"])
    build_zjit(["-Dhooks=false"])
    zjit_build_s = [build_zjit(["-Dhooks=false"]) for _ in range(BUILD_REPEATS)]
    run(["zig", "build", "-Doptimize=ReleaseFast", "-Dhooks=false"] + (["-j" + JOBS] if JOBS else []))
    zjit_bin = BENCH / "zjit_bench_off"
    shutil.copy(ROOT / "zig-out/bin/bench_x86_64", zjit_bin)
    run(["zig", "build", "-Doptimize=ReleaseFast", "-Dvalidate=true"] + (["-j" + JOBS] if JOBS else []))
    zjit_val_bin = BENCH / "zjit_bench_validate"
    shutil.copy(ROOT / "zig-out/bin/bench_x86_64", zjit_val_bin)

    it = str(args.iters)
    asm_env = dict(os.environ, ASMJIT_OPT_SIZE="1")
    series = {
        "asmjit": (["./asmjit_bench", it, "out"], asm_env),
        "zjit": ([str(zjit_bin), it, "out"], None),
        "zjit_validate": ([str(zjit_val_bin), it], None),
    }
    results, raw = collect(series, args.runs)
    identical = {s: (BENCH / f"out/asmjit_{s}.bin").read_bytes()
                 == (BENCH / f"out/pyrlyn_jit_{s}.bin").read_bytes() for s in SCENARIOS}

    # Validation is measured without file I/O; compare its bytes in a separate untimed check.
    val_dir = BENCH / "out/validate"
    val_dir.mkdir(exist_ok=True)
    run([str(zjit_val_bin), "1", str(val_dir)], cwd=BENCH)
    identical_validate = {s: (val_dir / f"pyrlyn_jit_{s}.bin").read_bytes()
                          == (BENCH / f"out/asmjit_{s}.bin").read_bytes() for s in SCENARIOS}
    if not all(identical.values()) or not all(identical_validate.values()):
        raise RuntimeError("generated code differs across assembler/validation modes")
    for scenario in SCENARIOS:
        signatures = {(row[scenario]["instrs"], row[scenario]["bytes"])
                      for series_data in raw.values() for row in series_data["rows"]}
        if len(signatures) != 1:
            raise RuntimeError(f"unstable or mismatched instruction/byte count: {scenario}")
    doc = {
        # Sources may be copied into the VM without .git; ZJIT_COMMIT names the base commit then.
        "commit": os.environ.get("ZJIT_COMMIT") or subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
        "asmjit_commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=asmjit_src,
                                        capture_output=True, text=True).stdout.strip(),
        "date": time.strftime("%Y-%m-%d"),
        "runs": args.runs,
        "iters": args.iters,
        "machine": {
            "kernel": platform.release(),
            "arch": platform.machine(),
            "cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
            "label": args.machine_label,
            "jobs": int(JOBS) if JOBS else None,
            "zig": tool_version(["zig", "version"]),
            "cxx": tool_version(["c++", "--version"]),
            "cmake": tool_version(["cmake", "--version"]),
            "ninja": tool_version(["ninja", "--version"]),
            "gnu_time": tool_version([GNU_TIME, "--version"]),
        },
        "output_identical": identical,
        "validate_output_identical": identical_validate,
        "run_samples": raw,
        "build_seconds": {"asmjit": round(statistics.median(asmjit_build_s), 2),
                          "zjit": round(statistics.median(zjit_build_s), 2),
                          "asmjit_all": [round(v, 2) for v in asmjit_build_s],
                          "zjit_all": [round(v, 2) for v in zjit_build_s]},
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
