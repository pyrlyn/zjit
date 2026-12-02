# Benchmark environment

All numbers in [results.json](results.json) and the charts in this directory come from one
dedicated Lima VM. The VM has no host mounts and nothing else runs in it, so host
activity (builds, browsers, other VMs) does not leak into the measurements as it does on a
busy desktop.

| | |
|---|---|
| Host | Apple M3 Max (Mac15,9, 16 cores, 64 GiB), macOS 27.0.1 |
| Lima | 2.2.0, VM `zjit-bench`, config [zjit-bench.lima.yaml](zjit-bench.lima.yaml) |
| vmType | `vz` (Apple Virtualization.framework), native aarch64, no emulation |
| VM size | 2 vCPU, 4 GiB RAM, 12 GiB disk, no host mounts |
| Guest OS | Ubuntu 26.04 LTS (Resolute Raccoon), Linux 7.0.0-28-generic aarch64 |
| Zig | 0.17.0 (official aarch64-linux tarball; same version as `mise.toml`) |
| C++ | g++ 15.2.0 (Ubuntu 15.2.0-16ubuntu1), CMake 4.2.3, Ninja 1.13.2 |
| Python | 3.14.4 (driver script stdlib only; charts drawn later with pyrlyn-charts, also stdlib only) |
| Peak RSS | GNU time from the Ubuntu `time` package (`/usr/bin/time -f %M`) |
| AsmJit | commit 0464e1c, CMake `Release` + `ASMJIT_STATIC=ON` (AsmJit's own release flags, `-O2`) |
| zjit | commit e47aa89 plus this change's harness edits; `-Doptimize=ReleaseFast -Dhooks=false` (layers off) and `-Doptimize=ReleaseFast -Dvalidate=true` (validate on) |

## Reproduce

```sh
limactl create --name zjit-bench docs/benchmarks/zjit-bench.lima.yaml && limactl start zjit-bench
# inside the VM: g++ cmake ninja-build time python3 git, Zig 0.17.0 on PATH,
# AsmJit cloned at 0464e1c next to the zjit sources, then:
python3 scripts/bench_asmjit.py --asmjit ../asmjit --runs 9 --iters 5000
# anywhere (pyrlyn-charts, standard library only):
python3 -m pip install -r scripts/requirements-charts.txt
python3 scripts/bench_charts.py
```
