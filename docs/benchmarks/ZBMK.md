---
title: Running the zjit benchmarks with zbmk
tags:
  - zjit
  - guide
---

# Running the zjit benchmarks with zbmk

The published charts at the top of the [README](../../README.md) still come from
[`scripts/bench_asmjit.py`](../../scripts/bench_asmjit.py) and
[`scripts/bench_charts.py`](../../scripts/bench_charts.py), measured in the environment
described in [[ENVIRONMENT]]. This document is the **zbmk** path:
the same two harnesses (`zig-out/bin/bench_x86_64` and `bench/asmjit_bench`) are
run by [zbmk](https://github.com/pyrlyn/zbmk) and the JSON report is drawn by
[pyrlyn-charts](https://github.com/pyrlyn/benchcharts).

zbmk is not released as a tagged install yet, so this repository pins git revision
`985d0db469eb583807146893c127b0f641b2f8ae` and installs it into `.tools/bin` (gitignored). pyrlyn-charts is pinned
to `185ae4578c3ce4db594e1494c71e60ecb1d8e8eb` (the merge commit of pyrlyn/benchcharts#1). **TODO:** switch both
pins to `v0.1.0` once those tags exist. The pins live in
[`scripts/zbmk_bench.py`](../../scripts/zbmk_bench.py).

## How it works

- [`suites/vs-asmjit.toml`](../../suites/vs-asmjit.toml) declares two `cli` runtimes,
  `zjit` and `asmjit`, and one `emit` benchmark. Each harness already runs every
  scenario (straight, calls, loops, mem, avx, avx512) in a single process, so zbmk
  measures that whole process: wall time, CPU, peak RSS and cold start. It does
  **not** replace the per-scenario ns/instr, generated-byte or library-build-time
  numbers in `docs/benchmarks/results.json`.
- [`suites/smoke.toml`](../../suites/smoke.toml) is a tiny portable `/bin/sh` loop
  used only to check that zbmk and pyrlyn-charts are wired up.
- `mise run bench` (or `python3 scripts/zbmk_bench.py run`) runs the main suite and
  copies the JSON report to [`zbmk-report.json`](zbmk-report.json).
- `mise run bench-charts` draws SVG (and PNG, when a renderer is installed) into
  [`charts/`](charts/) with `pyrlyn-charts zbmk … --ours zjit`.

## Run

```sh
# 1. Build the two harnesses the same way as docs/BENCHMARKS.md
cmake -S ../asmjit -B bench/asmjit-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DASMJIT_STATIC=ON
ninja -C bench/asmjit-build
c++ -O2 -std=c++20 -DASMJIT_STATIC -I ../asmjit bench/asmjit_bench.cpp \
  bench/asmjit-build/libasmjit.a -o bench/asmjit_bench
zig build -Doptimize=ReleaseFast -Dhooks=false
mkdir -p bench/zbmk-out

# 2. Run and draw. The first run installs the pinned zbmk and pyrlyn-charts into .tools/
mise run bench
mise run bench-charts
```

`python3 scripts/zbmk_bench.py run -- --runs 1 --warmups 0` overrides the suite
repetition for a quicker check. Pass any other `zbmk run` flag after `--`.

Extra environment: set `ZBMK_BIN` to a zbmk executable of the pinned revision to
skip `cargo install`.

## Disable

The existing `scripts/bench_asmjit.py` path is unchanged and remains the source of
the README charts until a campaign using zbmk is committed. To skip zbmk, do
not run the `bench` / `bench-charts` tasks. To skip one runtime in a run, pass
`-- --runtime zjit` (or `asmjit`). A missing harness makes that runtime
`unavailable`; other runtimes still run. To take a runtime out of the suite file
itself, set `status = "unavailable"` on it.

## Test

```sh
python3 -m unittest discover -s scripts -p 'test_zbmk*.py'
python3 scripts/zbmk_bench.py validate
python3 scripts/zbmk_bench.py smoke
```

`validate` only parses the suite files. `smoke` runs `suites/smoke.toml` once and
draws charts in a temporary directory; it does not overwrite published data.

## Limitations

- Official numbers have not been re-collected with zbmk in this
  change; do not treat a local `mise run bench` as a replacement for
  `docs/benchmarks/results.json`.
- One zbmk case covers every emit scenario, because the harnesses have a single
  process entry point (`bench_x86_64 [iters] [dump_dir]`).
- zbmk writes `zbmk-out/<suite>-<unix-ms>.json`; the helper copies the latest
  JSON to the stable `docs/benchmarks/zbmk-report.json` path.
- A `cli` runtime's program is the first `command` item; `{module}` is not
  expanded there. This suite does not need that (each runtime has a fixed binary).
- GitHub Actions in the pyrlyn organisation is blocked by billing; no new CI job
  is added. The existing Benchmark charts workflow still checks the AsmJit SVG
  charts and now pins pyrlyn-charts to `185ae4578c3ce4db594e1494c71e60ecb1d8e8eb`.
