<h1><picture><source media="(prefers-color-scheme: dark)" srcset="brand/logo-dark.svg"><img src="brand/logo.svg" width="32" height="32" alt="" align="absmiddle"></picture> zjit</h1>

Repository [pyrlyn/zjit](https://github.com/pyrlyn/zjit) (formerly `pyrlyn/jit`). The library keeps its
package and artifact names: Zig module `pyrlyn_jit`, CMake package `pyrlyn-jit`, `libpyrlyn-jit`, header
`pyrlyn_jit.h`, so existing consumers build unchanged.

A small AsmJit-style machine code generator in Zig 0.17 (stdlib only by default).

- Backends are separate modules, picked at build time: **x86-64** and **AArch64**
  plus 32-bit x86 and RISC-V (MIPS and others: see [TODO-ARCHES.md](TODO-ARCHES.md)).
- Host and target are independent. You can emit x86-64 on an arm64 Mac; running the code
  needs target == host (x86-64 runs under Rosetta 2).
- No IR, no vtables, no runtime dispatch. Each method encodes one instruction directly into
  the buffer.
- Optional **safety layer**: operand validation and emission hooks. Both are chosen at
  comptime and cost nothing when off.
- Optional **LLVM backend** for KXBC: optimize through the LLVM C API, then execute with
  LLVM JIT or LLVM Interpreter. Enable with `-Dllvm-prefix=PREFIX`; see
  [bc2jit/README.md](bc2jit/README.md#llvm-backend).

Design and comparison with AsmJit: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

Third-party notice: AsmJit (Zlib) is used only for tests and is not distributed, see [third_party/THIRD_PARTY.txt](third_party/THIRD_PARTY.txt).

Contributing, formatting rules: [CONTRIBUTING.md](CONTRIBUTING.md).
Roadmap (architectures, SIMD, Builder, Compiler, register allocator): [docs/ROADMAP.md](docs/ROADMAP.md).

## Benchmarks

zjit vs AsmJit on the same six x86-64 codegen scenarios (straight-line ALU, calls, label
loops, memory operands, AVX/FMA, AVX-512; 1.3k–1.6k instructions each, buffer reset every
iteration). Both libraries emit byte-identical code in every scenario (AsmJit with
`kOptimizeForSize`). zjit is built with `-Doptimize=ReleaseFast -Dhooks=false`; the light
bars are the same harness with operand validation on (`-Dvalidate=true`).

**Test environment.** All runs happened in a dedicated Lima VM: Ubuntu 26.04 LTS
(Linux 7.0 aarch64), 2 vCPU, 4 GiB RAM, `vmType: vz` (native aarch64, no emulation) on an
Apple M3 Max host. The VM has no host mounts and runs nothing else, which keeps host noise
out of the numbers. Zig 0.17.0, g++ 15.2.0; zjit e47aa89, AsmJit 0464e1c; median of 9 runs
x 5000 iterations. Full config: [docs/benchmarks/ENVIRONMENT.md](docs/benchmarks/ENVIRONMENT.md),
[Lima YAML](docs/benchmarks/zjit-bench.lima.yaml), raw data:
[results.json](docs/benchmarks/results.json).

![Throughput](docs/benchmarks/throughput.svg)
![Latency p50](docs/benchmarks/latency_p50.svg)
![Latency p99](docs/benchmarks/latency_p99.svg)
![Code size](docs/benchmarks/code_size.svg)
![Build time](docs/benchmarks/build_time.svg)
![Peak RSS](docs/benchmarks/peak_rss.svg)

| Metric | AsmJit | zjit | zjit vs AsmJit |
|---|--:|--:|--:|
| Throughput, GP scenarios (M instr/s) | 95–137 | 524–826 | 4.2–7.0x faster |
| Throughput, AVX / AVX-512 (M instr/s) | 121 / 113 | 269 / 242 | 2.2x / 2.1x faster |
| Latency per function, p50 (µs) | 10.4–13.3 | 1.9–6.1 | 2.2–6.8x lower |
| Latency per function, p99 (µs) | 14.5–18.6 | 2.5–8.0 | 2.1–6.7x lower |
| Generated code size | 3330–11007 B | same bytes | equal |
| Peak RSS, whole harness (MiB) | 3.67 | 1.78 | 2.1x lower |
| Library build from clean, 2 vCPU (s) | 9.0 | 37.4 | 4.1x slower |

Where zjit wins: emission is 4–7x faster on general-purpose code and about 2x faster on
SIMD; tail latency stays low; the harness process uses half the memory. With validation on
zjit is still 2.1–6.0x faster than AsmJit. Where it loses: building the library takes about
4x longer (Zig compiles the whole library, including the IR compiler and optimizer, as one
unit). Code size is a tie: the output is byte-for-byte the same. The SIMD encoder (table
driven) is the slowest zjit path, so the gap is smallest there.

Scope: these are codegen numbers (x86-64 code emitted on an aarch64 host); executing the
generated code and `JitRuntime.add` are not part of this comparison. Method and older
results: [docs/BENCHMARKS.md](docs/BENCHMARKS.md), [bench/RESULTS.md](bench/RESULTS.md).

## Quick start

```zig
const std = @import("std");
const pjit = @import("pyrlyn_jit");

var cb = pjit.CodeBuffer.init(gpa);
defer cb.deinit();
const a = pjit.x86_64.Assembler.init(&cb);

// fn add(a: i64, b: i64) i64   (SysV: rdi, rsi -> rax)
try a.movRR(.rax, .rdi);
try a.addRR(.rax, .rsi);
try a.ret();

try cb.finalize();                       // resolve forward-label fixups
const f = try pjit.JitRuntime.add(&cb);    // copy into executable memory
defer f.release();
const add = f.ptr(*const fn (i64, i64) callconv(.c) i64);
std.debug.print("{d}\n", .{add(40, 2)});
```


## Building

Requires **Zig 0.17.0** (pinned in `mise.toml`). `zig build` builds the library, `zig build test` runs the tests.
Full build options, install, pkg-config, CMake and CPM: [docs/BUILDING.md](docs/BUILDING.md).

## Documentation

- [docs/API.md](docs/API.md): core, x86-64, AArch64 and C/C++/Rust API.
- [docs/c-api.md](docs/c-api.md): C ABI reference.
- [docs/OPTIMIZER.md](docs/OPTIMIZER.md): IR optimizer (inlining, scalar passes, vectorizer, layout) and the tiered engine.
- [docs/SAFETY.md](docs/SAFETY.md): validation, hooks, enabling and disabling.
- [docs/BUILDING.md](docs/BUILDING.md): building and using from C/C++.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): benchmark vs AsmJit.
- [docs/LIMITATIONS.md](docs/LIMITATIONS.md): current limitations and implemented features.
- [docs/OBJECT_FILES.md](docs/OBJECT_FILES.md): ELF and Mach-O object files, object-code IR (typed signatures, slots, symbols, narrow memory).
- [docs/llvm-tables.md](docs/llvm-tables.md): x86-64 GP table generated from LLVM.
- [bc2jit/README.md](bc2jit/README.md): KXBC bytecode (v0, v1) to machine code.
- [bench/BENCH_TESTS.md](bench/BENCH_TESTS.md): benchmark regression tests (`zig build bench-test`).
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/ROADMAP.md](docs/ROADMAP.md) (current state and planned work).

## License

You can use this project under **either** of the following licenses, at your choice:

1. [GNU GPLv3](LICENSE): free for open source applications on any platform, including embedded systems.
2. [Commercial license](PRICING.md): for proprietary applications, including embedded systems.

These licenses cover pyrlyn-jit's own code only. AsmJit is used for tests and is not part of the pyrlyn-jit distribution; see [third_party/THIRD_PARTY.txt](third_party/THIRD_PARTY.txt).
