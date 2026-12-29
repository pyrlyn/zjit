<h1><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg"><img src="assets/logo.svg" width="32" height="32" align="absmiddle" alt=""></picture> zjit</h1>

## Installation

The steps below are also in [docs/Status.md](docs/Status.md), which the project site uses.

### Zig package

```sh
zig fetch --save git+https://github.com/pyrlyn/zjit#v0.4.0
```

```zig
// build.zig.zon: .dependencies = .{ .zjit = .{ .url = "git+https://github.com/pyrlyn/zjit#v0.4.0", .hash = "..." } }
const zjit = b.dependency("zjit", .{ .target = target, .optimize = optimize, .bc2jit = false });
exe.root_module.addImport("pyrlyn_jit", zjit.module("pyrlyn_jit"));
```

### C/C++ library

```sh
git clone --branch v0.4.0 --depth 1 https://github.com/pyrlyn/zjit.git
cd zjit
zig build install -Doptimize=ReleaseFast --prefix /opt/zjit
# lib/libpyrlyn-jit.a, lib/libpyrlyn-jit.{dylib,so}, include/pyrlyn_jit.h, include/pyrlyn_jit.hpp,
# lib/pkgconfig/pyrlyn-jit.pc
```

CMake (`add_subdirectory`, FetchContent, CPM, `find_package`) and pkg-config usage:
[Building](docs/BUILDING.md#using-from-cc-install-pkg-config-cmake-cpm). Use `GIT_TAG v0.4.0` instead of
`main` to pin the release.

zjit is a machine code generator for Zig 0.17, in the spirit of AsmJit: assemblers for four architectures, an IR compiler with register allocation, an optimizer with a tiered engine, relocatable object files and a stable C ABI. Stdlib only by default. Licensed under Apache 2.0.

## Benchmarks

zjit vs AsmJit on the same six x86-64 assembler scenarios (straight-line ALU, calls,
label loops, memory operands, AVX/FMA, AVX-512; 1.3k–1.6k instructions each, buffer
reset every iteration). Both zjit configurations emit byte-identical code to AsmJit
(`kOptimizeForSize`). zjit is built with `-Doptimize=ReleaseFast -Dhooks=false`; the
light bars are the same harness with operand validation on (`-Dvalidate=true`).

**Test environment (2026-12-04).** Debian 13, x86-64 Linux 6.18.64 cloud VM on an
AMD EPYC 9V74, affinity pinned to two logical CPUs and build jobs limited to two.
Zig 0.17.0, g++ 14.2.0; zjit 2428dab, AsmJit 0464e1c; median of 9 runs × 5000
iterations. The cloud is not an exclusive bare-metal host; tail latency varies.
These timings are a fresh same-host comparison, not a speedup versus the earlier
AArch64 Lima numbers. Full config: [docs/benchmarks/ENVIRONMENT.md](docs/benchmarks/ENVIRONMENT.md),
raw data and individual repeats: [results.json](docs/benchmarks/results.json).
The same two harnesses can also be run with [zbmk](https://github.com/pyrlyn/zbmk)
and drawn with [pyrlyn-charts](https://github.com/pyrlyn/benchcharts); see
[docs/benchmarks/ZBMK.md](docs/benchmarks/ZBMK.md).

![Throughput](docs/benchmarks/throughput.svg)
![Latency p50](docs/benchmarks/latency_p50.svg)
![Latency p99](docs/benchmarks/latency_p99.svg)
![Code size](docs/benchmarks/code_size.svg)
![Build time](docs/benchmarks/build_time.svg)
![Peak RSS](docs/benchmarks/peak_rss.svg)

| Metric | AsmJit | zjit | zjit vs AsmJit |
|---|--:|--:|--:|
| Throughput, GP scenarios (M instr/s) | 63.2–91.3 | 465.1–1063.8 | 6.0–14.7× faster |
| Throughput, AVX / AVX-512 (M instr/s) | 81.4 / 75.2 | 86.2 / 80.7 | 1.06× / 1.07× faster |
| Latency per function, GP p50 (µs) | 13.5–18.6 | 1.25–2.59 | 6.1–14.8× lower |
| Latency per function, GP p99 (µs) | 44.8–70.7 | 2.31–4.99 | 11.2–30.6× lower |
| Latency per function, AVX / AVX-512 p99 (µs) | 48.2 / 60.8 | 67.7 / 63.9 | 1.41× / 1.05× higher |
| Generated code size | 3330–11007 B | same bytes | equal |
| Peak RSS, whole harness (MiB) | 1.89 | 1.57 | 17% lower |
| Library build from clean, 2 CPUs (s) | 16.91 | 67.85 | 4.0× slower |

Where zjit wins on this machine: GP emission is 6.0–14.7× faster and its p50/p99
latency is lower. With validation on, GP throughput is 2.6–5.6× that of AsmJit.
SIMD throughput is close, and non-validation SIMD p99 is higher; the individual
repeats show substantial tail variability, so small differences should not be
read as a universal ranking. The library build takes about 4× longer (Zig
compiles the whole library, including the IR compiler and optimizer, as one unit).
The six assembler code sizes are a tie: the output bytes are still identical.

Scope: these are code-emission numbers, not execution speed of generated code or
`JitRuntime.add`. Method and older results: [docs/BENCHMARKS.md](docs/BENCHMARKS.md),
[bench/RESULTS.md](bench/RESULTS.md).

### IR compiler generated-code size (before vs current ZJIT)

The assembler workloads above do not exercise register allocation. A separate
12-case IR compiler benchmark on the same cloud VM compares current ZJIT
(`2428dab`) with pre-[#106](https://github.com/pyrlyn/zjit/pull/106) ZJIT (`1272439`).
With the identical benchmark source, generated code is **3.1–41.3% smaller**
(13.8% equal-weight geometric mean), including x86-64 huge 815270 → 689401 B
and RV64 huge 647324 → 380136 B. Peak allocated heap is 6.4% lower; the
geometric mean of per-case median compile time is 4.8% higher on this host, not a speedup.
Five alternating runs, same seed, stable code sizes and checksums within each
revision. [Full byte-count table, raw samples and reproduction](docs/benchmarks/COMPILER_SIZE.md).

![IR compiler generated-code size](docs/benchmarks/compiler_size.svg)

## Overview

| Layer | What it does | Zig API (`@import("pyrlyn_jit")`) | Code |
|---|---|---|---|
| Assemblers | Typed emitters that encode one instruction directly into a `CodeBuffer`: x86-64, AArch64, x86 (32-bit), RISC-V (RV64, RV32). `inst` and `vinst` cover the instruction tables generated from LLVM (GP, SSE to AVX-512, AVX10); the AArch64 table (base, NEON, SVE) is reachable through the C ABI (`pjit_a64_emit`). | `x86_64`, `aarch64`, `x86`, `riscv` | `src/x86_64/`, `src/aarch64/`, `src/x86/`, `src/riscv/` |
| Builder | Node list over an Assembler with passes (dead code, jumps to the next block, branch shortening) and a text formatter. | `builder.BuilderT`, `x86_64_builder`, `aarch64_builder`, `x86_builder`, `riscv_builder` | `src/core/builder.zig`, `src/*/builder.zig` |
| IR and Compilers | Text IR with parser, verifier and reference interpreter. The Compilers lower it through the register allocator and a Builder to x86-64, AArch64, x86 and RV64 code. Integer IR on all four; scalar float, 128-bit vectors and object-code features on x86-64 and AArch64. | `ir`, `x86_64_compiler`, `aarch64_compiler`, `x86_compiler`, `riscv_compiler` | `src/core/ir.zig`, `src/*/compiler.zig` |
| Register allocator | Linear scan (default) or graph coloring (Chaitin-Briggs, `Config.algo = .graph`), run once per register class. | `regalloc`, `reg_classes` | `src/core/regalloc.zig`, `src/core/reg_classes.zig` |
| Optimizer and engine | `.o0` to `.o2`: SSA, constant propagation, GVN, LICM, inlining, loop rotation, a loop vectorizer and block layout. The tiered engine profiles tier-0 code and tiers up hot functions. | `opt`, `engine` | `src/core/opt/`, `src/core/engine.zig` |
| Runtime | W^X executable memory (`MAP_JIT` on Apple Silicon), optional dual RW/RX mapping, a pool that packs many functions into shared chunks, and an image of code and data side by side for loaders that link objects in memory. macOS, Linux and Windows hosts. | `JitRuntime`, `JitPool`, `JitImage` | `src/core/jit_runtime.zig`, `src/core/jit_pool.zig`, `src/core/jit_image.zig` |
| Object files | Relocatable ELF64 (x86-64, AArch64) and Mach-O 64 (arm64, x86-64) with symbols, relocations, data sections, DWARF line tables and unwind data. | `object.Module` | `src/core/object.zig` |
| Safety layer | Operand validation, ISA-form checks, CPU-feature checks and emission hooks. Chosen at comptime; free when off. | `safety`, `AssemblerT(.{...})` | `src/core/safety.zig` |
| bc2jit | Compiles KXBC bytecode (v0, v1) to machine code for x86-64, AArch64 or RISC-V and runs it on the host. Optional LLVM backend (`-Dllvm-prefix`). | `bc2jit` module, `bc2jit` CLI | `bc2jit/` |
| C ABI | Stable C API with a header-only C++ wrapper. Examples in C, C++, Rust and Zig. | `c_api` | `src/c_api.zig`, `include/`, `examples/` |

Design points:

- No vtables and no runtime dispatch in the Assembler. Each method encodes one instruction directly into the buffer.
- Host and target are independent. You can emit x86-64 on an arm64 Mac; running the code needs target == host (x86-64 runs under Rosetta 2).
- Backends are separate modules picked at build time (`-Dtargets=x86_64,aarch64`). x86 (32-bit) is part of the x86-64 build; RISC-V is always compiled.
- Comparison with AsmJit and what is not covered: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Names

The project is zjit. Build artifacts use these names: Zig module `pyrlyn_jit` (bytecode module `bc2jit`), library `libpyrlyn-jit`, header `pyrlyn_jit.h`, C prefix `pjit_`, CMake package `pyrlyn-jit`, pkg-config `pyrlyn-jit`. Install and CMake details: [docs/BUILDING.md](docs/BUILDING.md).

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

## Building and testing

Requires **Zig 0.17.0** (pinned in `mise.toml`). The library, tests and examples need nothing else; LLVM, clang and Python are optional (see [docs/BUILDING.md](docs/BUILDING.md)).

```sh
zig build                       # zig-out/: C ABI libraries (static + shared), headers, pyrlyn-jit.pc, the Zig examples and bench_x86_64
zig build test                  # all tests for the target (-Dtarget=x86_64-macos runs them under Rosetta)
zig build test-core             # only the pyrlyn_jit module tests (-Dtest-filter=NAME)
zig build examples              # build and run examples/{c,cpp,zig} (-Drust=true adds rust)
zig build run-example_aarch64   # also run-example_x86_64 (-Dtarget=x86_64-macos on arm64) and run-example_hooks
zig build fmt-check             # formatting (zig build fmt formats)
```

Build options (`-D...`):

| Option | Default | Meaning |
|---|---|---|
| `-Dtargets=x86_64,aarch64` | both | Backends to compile in |
| `-Dvalidate=` | on in Debug and ReleaseSafe | Operand validation in the default Assembler |
| `-Dhooks=` | on | The default Assembler can take an emission hook |
| `-Dx86-features=sse4_2,avx2,...` | all | Remove x86-64 forms that need other CPU features (calling them is a compile error) |
| `-Dbc2jit=` | on | Include the KXBC API and CLI |
| `-Dllvm-prefix=PREFIX` | off | Optional LLVM backend for bc2jit (shared libLLVM) |
| `-Dversion=X.Y.Z` | the `build.zig.zon` version | Version written to `pyrlyn-jit.pc` |
| `-Dasmjit-tests=true` | off | Also run the tests ported from AsmJit (needs the AsmJit clone from [third_party/THIRD_PARTY.txt](third_party/THIRD_PARTY.txt)) |

More steps (`zig build --help` lists all of them):

| Step | What it does |
|---|---|
| `lib` | Static and shared C ABI library only |
| `bc2jit` | The bc2jit CLI (`zig-out/bin/bc2jit`) |
| `test-bc2jit`, `e2e-bc2jit`, `test-bc2jit-api`, `test-bc2jit-c` | bc2jit unit, end-to-end, Zig API and C API tests |
| `test-capi`, `test-objects` | C ABI tests; object files linked by a C driver |
| `test-x86-32`, `test-riscv64` | Execution tests for x86 (32-bit) and RV64 (`-fqemu` for RV64) |
| `test-jit-runtime` | Executable memory reuse, ownership and concurrent calls |
| `fuzz` | Seeded fuzzing of the encoders and the code buffer ([SECURITY.md](SECURITY.md)) |
| `bench-test`, `bench-update` | Benchmark regression tests against the checked-in baseline, and refreshing it ([bench/BENCH_TESTS.md](bench/BENCH_TESTS.md)) |
| `bench-compile`, `bench-exec`, `bench-bc2jit-api` | Compiler time and memory, generated-code speed, C API JIT benchmark |
| `gen-tables`, `check-tables` | Regenerate or check the LLVM-generated encoder tables ([docs/llvm-tables.md](docs/llvm-tables.md)) |

Install, pkg-config, CMake (`add_subdirectory`, FetchContent, CPM, `find_package`): [docs/BUILDING.md](docs/BUILDING.md).

## Documentation

- [docs/Home.md](docs/Home.md): index of all documentation (the repository is an Obsidian vault).
- [docs/BUILDING.md](docs/BUILDING.md): building, tests, install, pkg-config and CMake.
- [docs/API.md](docs/API.md): core, x86-64, AArch64 and C/C++/Rust API; [docs/c-api.md](docs/c-api.md): C ABI reference.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): layers, comparison with AsmJit, build-time selection.
- [docs/LIMITATIONS.md](docs/LIMITATIONS.md): what is implemented and what is not.
- [docs/ROADMAP.md](docs/ROADMAP.md) and [TODO-ARCHES.md](TODO-ARCHES.md): current state and planned work.
- [docs/OPTIMIZER.md](docs/OPTIMIZER.md): IR optimizer and tiered engine. [docs/FLOAT_LOWERING.md](docs/FLOAT_LOWERING.md): float IR in the Compilers.
- [docs/OBJECT_FILES.md](docs/OBJECT_FILES.md): ELF and Mach-O object files and the object-code IR.
- [docs/SAFETY.md](docs/SAFETY.md) and [SECURITY.md](SECURITY.md): validation, hooks, W^X, fuzzing, reporting.
- [docs/llvm-tables.md](docs/llvm-tables.md): encoder tables generated from LLVM.
- [bc2jit/README.md](bc2jit/README.md): KXBC bytecode to machine code, CLI and APIs.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md), [bench/](bench/): benchmarks and benchmark regression tests.
- [CONTRIBUTING.md](CONTRIBUTING.md): pull requests and formatting rules. [brand/README.md](brand/README.md): logo.
- Third-party notice: AsmJit (Zlib) is used only for tests and is not distributed, see [third_party/THIRD_PARTY.txt](third_party/THIRD_PARTY.txt). LLVM-derived tables: [NOTICE](NOTICE).

## Repository layout

| Path | Contents |
|---|---|
| `src/` | The `pyrlyn_jit` module: `core/` (buffer, runtime, IR, optimizer, regalloc, objects), one directory per architecture, the C ABI (`c_api.zig`) and tests |
| `bc2jit/` | KXBC bytecode compiler, CLI, Zig and C APIs |
| `include/` | C and C++ headers |
| `examples/` | C, C++, Rust, Zig and CMake examples |
| `tests/` | C ABI tests and object-file link tests |
| `bench/` | Benchmarks, baselines and reference binaries |
| `tools/`, `scripts/` | Table generators (Zig, Python) and test generators |
| `cmake/`, `CMakeLists.txt` | CMake adapter around `zig build` |
| `brand/` | Logo files |

## License

Apache License 2.0 — see [LICENSE](LICENSE).

This license covers zjit's own code only. AsmJit is used for tests and is not part of the zjit distribution; see [third_party/THIRD_PARTY.txt](third_party/THIRD_PARTY.txt).
