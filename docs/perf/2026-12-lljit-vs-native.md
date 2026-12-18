---
title: "LLJIT (llvm_orc) vs native zjit: benchmark report"
tags:
  - zjit
  - research
---

# LLJIT (llvm_orc) vs native zjit: benchmark report

Date: 2026-12-14. Branch `feat/lljit-backend-prototype` (PR #124). Machine: Apple M3 Max (arm64), 64 GiB, macOS 27.0.1, Zig 0.17.0 (mise), Homebrew LLVM 23.1.5 (`libLLVM.23.1.dylib`, 169,369,168 bytes = 162 MiB). **The machine was not idle**: load average 7.5–10 during all runs (other agents work on it), so absolute numbers are noisy; the ranges below are min–max over 5 alternating rounds (native, llvm_orc, native, llvm_orc, ...). Differences of 10x and more are far outside this noise; differences of a few percent are not significant.

## Commands

```sh
LLVM="-Dllvm-prefix=/opt/homebrew/opt/llvm -Dcodegen-backend=llvm_orc"

# compile / load / first call (new: bench/lljit_bench.zig); binaries built once per backend, 5 alternating rounds
zig build bench-lljit-build -p /tmp/zjit-bench/nat
zig build bench-lljit-build $LLVM -p /tmp/zjit-bench/orc
for i in 1 2 3 4 5; do for v in nat orc; do /usr/bin/time -l /tmp/zjit-bench/$v/bin/lljit_bench; done; done   # PJIT_BENCH_ITERS=30 per workload

# generated-code speed (existing bench/exec_bench.zig), 5 alternating rounds
for i in 1 2 3 4 5; do zig build bench-exec; zig build bench-exec $LLVM; done

# existing report-only compile bench and regression test, once each per backend
zig build bench-compile ; zig build bench-compile $LLVM
zig build bench-test    ; zig build bench-test $LLVM
```

## Coverage: what really goes through LLVM

- `bench-lljit` (new): integer-only workloads (`ir.fib_src`, and generated straight-line functions of 200 / 2,000 / 20,000 add/mul/xor/sub/and/or ops). All of them are taken by LLVM under llvm_orc (the `backend` column of the tool checks `cb.foreign`). This is the apples-to-apples compile comparison.
- `bench-exec`: a workload/variant goes through LLVM exactly when its "code B" column is 0 under llvm_orc (foreign code has no bytes). `ir_sum_i64`, `ir_calls`, `ir_fib`, `kx_sum`, `kx_collatz`, `kx_gcd` are LLVM except `ir_sum_i64 o2+vec` (vector ops, stays native). `ir_add_f64`, `ir_saxpy_f32`, `ir_dot_f64` are float and stay native in every variant: their ratios are ~1.00 by construction and say nothing about LLVM. The optimizer variants (o2, o2+inline, o2+vec) run the zjit optimizer first and LLVM then compiles its output.
- `bench-compile` (existing): its generated functions are not accepted by the LLVM path, so every number and every code size is identical to native (580 / 11,424 / 101,552 / 511,692 bytes for aarch64). It measures nothing about LLVM and is kept only for completeness; the new `bench-lljit` replaces it for this comparison.
- `bench-test` (existing, regression test against `bench/baseline-aarch64-macos.txt`): it benchmarks the assemblers, bc2jit lowering and byte-level emission, which the LLVM path does not replace. It fails on this loaded machine for the native backend too (native: 14/18 passed, e.g. `x86_64_straight` +9.6%, `x86_64_calls` +15.3% over the 5% tolerance, plus `aarch64_emit`; llvm_orc: 16/18, `aarch64_emit` fails) and several baselines are reported as "IMPROVED" by up to -47%, i.e. the checked-in baseline is stale for this machine. No baseline or tolerance was changed.

## Results

### Compile / load / first call (bench-lljit), median (min–max) over 5 rounds, us unless noted

| workload | backend | compile | load | 1st call | compile+load+1st | steady ns/call |
|---|---|---|---|---|---|---|
| fib | native | 0.8 (0.8–1.3) | 0.2 (0.1–0.2) | 0.0 (0.0–0.0) | 1.0 (1.0–1.5) | 7.0 (7.0–13.0) |
| fib | llvm_orc | 950.3 (904.8–1077.6) | 0.1 (0.0–0.1) | 5.9 (4.4–6.8) | 955.5 (909.9–1085.2) | 7.0 (6.0–7.0) |
| straight_200 | native | 9.4 (9.3–13.8) | 0.3 (0.2–0.3) | 0.2 (0.1–0.2) | 9.8 (9.7–14.3) | 50.0 (45.0–67.0) |
| straight_200 | llvm_orc | 4512.1 (4334.2–4914.0) | 0.1 (0.0–0.2) | 7.0 (5.2–8.2) | 4517.8 (4340.3–4921.7) | 36.0 (36.0–40.0) |
| straight_2000 | native | 89.8 (86.3–129.5) | 1.5 (1.3–2.2) | 0.9 (0.8–1.4) | 92.1 (88.6–132.7) | 705.0 (690.0–978.0) |
| straight_2000 | llvm_orc | 31920.2 (31025.5–32466.9) | 0.4 (0.3–0.4) | 10.9 (8.8–12.0) | 31929.3 (31036.8–32478.4) | 611.0 (585.0–675.0) |
| straight_20000 | native | 858.0 (845.1–1003.0) | 34.5 (28.0–35.0) | 8.2 (8.0–9.5) | 899.3 (889.4–1037.3) | 7328.0 (7020.0–7812.0) |
| straight_20000 | llvm_orc | 299429.7 (297536.9–304957.8) | 0.4 (0.4–0.4) | 29.5 (27.3–30.1) | 299460.3 (297558.7–304981.8) | 6250.0 (6140.0–6395.0) |

Process-cold first compile+load+call (fib, includes one-time LLJIT creation), us: native 34.3 (32.6–152.5); llvm_orc 3739.0 (3626.0–3979.2)

Peak RSS of the whole bench-lljit process (/usr/bin/time -l), MiB: native 8.8 (8.6–11.3); llvm_orc 128.7 (127.8–131.6)

### Generated-code speed (bench-exec), jit ns/call median (min–max); "LLVM?" = code B is 0 under llvm_orc (foreign code)

| workload | variant | native backend | llvm_orc backend | LLVM? | llvm_orc / native |
|---|---|---|---|---|---|
| ir_sum_i64 | o0 | 1350.0 (1305.3–1360.1) | 398.2 (383.1–414.8) | yes | 0.29 |
| ir_sum_i64 | o2 | 1356.5 (1332.1–1376.0) | 395.7 (383.2–407.6) | yes | 0.29 |
| ir_sum_i64 | o2+inline | 1336.8 (1324.0–1357.8) | 396.3 (387.2–418.0) | yes | 0.30 |
| ir_sum_i64 | o2+vec | 1112.0 (1087.5–1121.1) | 1125.2 (1084.5–1153.0) | no (native fallback) | 1.01 |
| ir_add_f64 | o0 | 1430.3 (1417.7–1476.3) | 1436.5 (1411.1–1460.3) | no (native fallback) | 1.00 |
| ir_add_f64 | o2 | 1457.2 (1429.1–1459.8) | 1450.2 (1405.4–1498.3) | no (native fallback) | 1.00 |
| ir_add_f64 | o2+inline | 1465.9 (1427.9–1509.9) | 1447.3 (1410.9–1656.4) | no (native fallback) | 0.99 |
| ir_add_f64 | o2+vec | 844.0 (824.1–947.5) | 792.5 (782.5–847.9) | no (native fallback) | 0.94 |
| ir_saxpy_f32 | o0 | 1281.0 (1271.7–1324.2) | 1288.1 (1257.5–1303.3) | no (native fallback) | 1.01 |
| ir_saxpy_f32 | o2 | 1275.3 (1267.6–1285.1) | 1288.8 (1272.2–1383.6) | no (native fallback) | 1.01 |
| ir_saxpy_f32 | o2+inline | 1272.0 (1238.8–1278.7) | 1278.0 (1228.8–1285.7) | no (native fallback) | 1.00 |
| ir_saxpy_f32 | o2+vec | 347.2 (339.6–349.0) | 350.3 (344.6–356.7) | no (native fallback) | 1.01 |
| ir_dot_f64 | o0 | 2847.6 (2804.0–2864.5) | 2875.7 (2749.2–2904.6) | no (native fallback) | 1.01 |
| ir_dot_f64 | o2 | 2859.2 (2824.9–2892.0) | 2870.5 (2770.5–2939.2) | no (native fallback) | 1.00 |
| ir_dot_f64 | o2+inline | 2845.0 (2815.3–2954.6) | 2847.7 (2814.8–2863.6) | no (native fallback) | 1.00 |
| ir_dot_f64 | o2+vec | 2841.7 (2755.1–2853.1) | 2844.5 (2798.2–2895.6) | no (native fallback) | 1.00 |
| ir_calls | o0 | 1107.5 (1074.6–1137.2) | 1381.0 (1366.7–1392.1) | yes | 1.25 |
| ir_calls | o2 | 1116.3 (1081.6–1134.8) | 1373.1 (1366.1–1385.2) | yes | 1.23 |
| ir_calls | o2+inline | 289.6 (289.3–296.3) | 0.9 (0.9–0.9) | yes | 0.00 |
| ir_calls | o2+vec | 1105.6 (1040.1–1145.9) | 1383.5 (1370.8–1394.0) | yes | 1.25 |
| ir_fib | o0 | 36543.7 (35874.6–37580.0) | 32469.9 (31315.9–32711.4) | yes | 0.89 |
| ir_fib | o2 | 36283.1 (35323.3–37160.2) | 32281.4 (32102.8–33002.0) | yes | 0.89 |
| ir_fib | o2+inline | 36631.4 (35976.8–37500.0) | 32263.3 (32077.5–32507.2) | yes | 0.88 |
| ir_fib | o2+vec | 37071.4 (35520.6–37980.8) | 32425.8 (31756.9–32770.0) | yes | 0.87 |
| kx_sum | o0 | 6346.7 (6010.0–6482.4) | 1376.7 (1363.4–1384.2) | yes | 0.22 |
| kx_sum | o2 | 3622.6 (3524.7–3639.8) | 1381.0 (1325.4–1396.3) | yes | 0.38 |
| kx_sum | o2+inline | 3530.4 (3437.1–3618.5) | 1374.8 (1367.7–1396.8) | yes | 0.39 |
| kx_sum | o2+vec | 3662.7 (3568.7–3676.0) | 1372.9 (1358.9–1392.5) | yes | 0.37 |
| kx_collatz | o0 | 35698.6 (34567.3–35975.4) | 11976.8 (11846.3–12148.3) | yes | 0.34 |
| kx_collatz | o2 | 11673.5 (11593.0–11776.7) | 19337.3 (18638.3–19561.1) | yes | 1.66 |
| kx_collatz | o2+inline | 11665.0 (11131.2–11932.6) | 19348.0 (19231.2–19640.3) | yes | 1.66 |
| kx_collatz | o2+vec | 11533.0 (11286.2–11784.2) | 19321.0 (19183.0–19432.8) | yes | 1.68 |
| kx_gcd | o0 | 9177.4 (8974.7–9458.2) | 3024.8 (2970.9–3104.7) | yes | 0.33 |
| kx_gcd | o2 | 3760.8 (3693.3–4230.0) | 2933.3 (2860.7–2963.4) | yes | 0.78 |
| kx_gcd | o2+inline | 3777.0 (3688.2–4265.0) | 2920.6 (2897.9–2934.4) | yes | 0.77 |
| kx_gcd | o2+vec | 3798.9 (3682.2–3945.2) | 2920.7 (2903.7–2958.0) | yes | 0.77 |


### Size and dependencies

| | native | llvm_orc |
|---|---|---|
| `lljit_bench` binary (ReleaseFast) | 790,504 B | 818,248 B |
| dynamic dependencies | libSystem | libSystem + `libLLVM.23.1.dylib` (169,369,168 B, 162 MiB, Homebrew, not bundled) |
| peak RSS, whole process | 8.8 MiB | 128.7 MiB |

### Notes on the generated-code numbers

- `ir_calls o2+inline` under llvm_orc (0.9 ns) is LLVM folding the whole loop away after inlining, not a real speed-up.
- `kx_collatz o2*` is 1.66x slower under LLVM than native (the zjit optimizer's output is compiled less well by LLVM here); `ir_calls o0/o2` is 1.25x slower; the simple loops (`ir_sum_i64`, `kx_sum`, `kx_gcd` at o0) are 2.5–4.5x faster. At o0, native zjit is intentionally unoptimized.
- Steady-state ns/call in `bench-lljit` is a side measurement of the same generated code (straight-line, so LLVM's gain is ~15%).

## Raw data

Raw per-round outputs: `/tmp/zjit-bench/{ll,ex}-{nat,orc}-{1..5}.{time,txt}` on the Mac (not committed). Tables above are medians (min–max) computed from them.
