---
title: Benchmark environment
tags:
  - zjit
  - reference
---

# Benchmark environment

The numbers in [results.json](results.json) and the six README charts were
collected on 2026-12-04 in one x86-64 Linux cloud VM. All measurement processes
were pinned to the same two logical CPUs (0,1) with `taskset`; CMake/Ninja and
Zig builds were limited to two jobs. No other known task performed compilation on this VM during
the campaign. This is not an exclusive host; scheduling noise remains visible
in the per-run latency samples. Do not directly compare these timings with the
previous AArch64 Lima campaign.

| | |
|---|---|
| CPU | AMD EPYC 9V74 80-Core Processor (reported by guest), 9 CPUs allowed to the process before affinity |
| Guest | Debian GNU/Linux 13 (trixie), Linux 6.18.64 x86_64, ~9.7 GiB RAM visible |
| Affinity | CPUs 0,1; explicit two build jobs |
| Zig | 0.17.0, official x86_64-linux tarball (SHA-256 `1cbe9df9f27e6b78d14ccbca43b6703a404ef79ef1c463de901d7f088d4e2026`) |
| C++ / CMake / Ninja | g++ 14.2.0 (Debian 14.2.0-19), CMake 4.5.1, Ninja 1.13.2 |
| Python | 3.12.16, driver standard library only; charts via pinned pyrlyn-charts `185ae4578c3ce4db594e1494c71e60ecb1d8e8eb` |
| Peak RSS | Debian GNU time 1.9-0.2 (`time -f %M`), SHA-256 of package `10257c6fe888e6578550b1f20705d282dd630b76f8df0c006aec3031fefe5e23` |
| AsmJit | `0464e1c8f1f43c861a0c73d4e59437fff255cdd9`, CMake Release + ASMJIT_STATIC=ON; own release flags (`-O2`) |
| zjit | `2428dab2f2c12213e0c2b406a4f9ff23580616ad` (benchmark driver only modified), `-Doptimize=ReleaseFast -Dhooks=false` and `-Doptimize=ReleaseFast -Dvalidate=true` |
| Repeats | 9 runs × 5000 iterations, interleaved series; 1 untimed warm-up + 3 timed clean library builds per library |
| Correctness | 6 cases byte-identical for both zjit configurations vs AsmJit; instruction and byte counts stable across all 27 timed harness runs |

The [raw JSON](results.json) includes each run's measurements and RSS, not just
summary medians. For example, AsmJit AVX-512 p99 ranges from 41 to 130 µs among the
nine runs; report the measured medians without assuming isolated-host timing.

## Reproduce

```sh
# Check out ZJIT and AsmJit at the commits above; tools as listed above.
# On Linux, choose two CPUs present in the process's allowed affinity.
BENCH_JOBS=2 taskset -c 0,1 python3 scripts/bench_asmjit.py --asmjit ../asmjit \
  --runs 9 --iters 5000 --machine-label 'Linux x86-64 cloud VM, CPU affinity'
# If GNU time is not installed at /usr/bin/time, set GNU_TIME to its absolute path.
python3 -m pip install -r scripts/requirements-charts.txt
python3 scripts/bench_charts.py
```

The previous 2026-12-02 AArch64 Lima environment, data and charts are preserved
at [commit 1272439](https://github.com/pyrlyn/zjit/tree/12724394d52fecfc508d1867d2a3e651add8529f/docs/benchmarks);
its [Lima YAML](zjit-bench.lima.yaml) remains available for reproducing that setup.
