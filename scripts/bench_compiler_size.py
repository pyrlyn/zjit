#!/usr/bin/env python3
"""Compare IR compiler output sizes across two ZJIT revisions on one machine.

Use identical bench/compile_bench.zig source at both revisions. Generated-code
checksums may change across revisions (that is the optimization being measured),
but every repetition within a revision must reproduce lengths and checksums.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import time

ROW = re.compile(r"^(aarch64|x86_64|riscv64)\s+(small|medium|large|huge)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(\d+)$")
CASES = {f"{be}/{case}" for be in ("aarch64", "x86_64", "riscv64")
         for case in ("small", "medium", "large", "huge")}


def revision(src):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=src, text=True).strip()


def run(src, jobs, seed, ms):
    env = {**os.environ, "PJIT_BENCH_MS": str(ms), "PJIT_BENCH_SEED": str(seed),
           "PJIT_BENCH_CHECKSUM": "1"}
    env.pop("PJIT_BENCH_ONLY", None)
    p = subprocess.run(["zig", "build", "bench-compile", "-Doptimize=ReleaseFast", f"-j{jobs}"],
                       env=env, cwd=src, text=True, capture_output=True, check=True)
    rows, hashes = {}, {}
    for line in (p.stdout + p.stderr).splitlines():
        if m := ROW.fullmatch(line):
            rows[f"{m[1]}/{m[2]}"] = dict(zip(("median_us", "peak_kib", "total_kib", "allocs", "bytes"),
                                                    (*map(float, m.groups()[2:5]), *map(int, m.groups()[5:]))))
        elif line.startswith("checksum "):
            _, key, digest = line.split()
            hashes[key] = digest
    if set(rows) != CASES or set(hashes) != CASES:
        raise RuntimeError(f"{src}: expected all 12 cases and checksums; got:\n{p.stdout}{p.stderr}")
    for key in rows:
        rows[key]["checksum"] = hashes[key]
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True, type=Path)
    ap.add_argument("--candidate", required=True, type=Path)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--ms", type=int, default=300)
    ap.add_argument("--seed", type=lambda value: int(value, 0), default=0x5EED)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.repeats < 1 or args.ms < 0 or args.jobs < 1:
        ap.error("repeats and jobs must be positive, ms nonnegative")
    sources = {"baseline": args.baseline.resolve(), "candidate": args.candidate.resolve()}
    harnesses = [hashlib.sha256((src / "bench/compile_bench.zig").read_bytes()).hexdigest()
                 for src in sources.values()]
    if len(set(harnesses)) != 1:
        raise RuntimeError("benchmark harnesses differ between revisions")
    samples = {key: [] for key in sources}
    # Warm initial compiler builds, then alternate ordering of the actual runs.
    for key, src in sources.items():
        print(f"warm-up {key}", flush=True)
        run(src, args.jobs, args.seed, 0)
    for i in range(args.repeats):
        order = list(sources) if i % 2 == 0 else list(reversed(sources))
        for key in order:
            print(f"run {i+1}/{args.repeats} {key}", flush=True)
            rows = run(sources[key], args.jobs, args.seed, args.ms)
            if samples[key]:
                for case in CASES:
                    for field in ("bytes", "checksum", "allocs", "peak_kib", "total_kib"):
                        if rows[case][field] != samples[key][0][case][field]:
                            raise RuntimeError(f"{key}/{case}: unstable {field}")
            samples[key].append(rows)
    results = {key: {case: {**runs[0][case],
                            "median_us": statistics.median(r[case]["median_us"] for r in runs)}
                     for case in runs[0]} for key, runs in samples.items()}
    doc = {"date": time.strftime("%Y-%m-%d"), "revisions": {key: revision(src) for key, src in sources.items()},
           "harness_sha256": harnesses[0], "repeats": args.repeats, "ms_per_case": args.ms,
           "seed": args.seed, "jobs": args.jobs, "machine": {"arch": platform.machine(),
           "kernel": platform.release(), "cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
           "zig": subprocess.check_output(["zig", "version"], text=True).strip()},
           "results": results, "run_samples": samples}
    args.out.write_text(json.dumps(doc, indent=2) + "\n")


if __name__ == "__main__":
    main()
