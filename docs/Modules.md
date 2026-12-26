---
title: Modules
tags:
  - zjit
  - module
---

# Modules

Where the code lives, what each part is for and what it depends on. The Zig API names are the
members of the `pyrlyn_jit` module, declared in [src/pyrlyn_jit.zig](../src/pyrlyn_jit.zig). For
the design behind the layers see [[ARCHITECTURE]].

## How the parts fit

```mermaid
flowchart TD
    BC["bc2jit: KXBC bytecode"] --> IR
    IR["core/ir.zig: IR text, parser, verifier"] --> OPT["core/opt: optimizer"]
    OPT --> COMP
    IR --> COMP["arch compiler.zig"]
    RA["core/regalloc.zig"] --> COMP
    COMP --> BLD["Builder: core/builder.zig + arch builder.zig"]
    BLD --> ASM["arch assembler.zig"]
    USER["Caller using the Assembler API"] --> ASM
    BC --> ASM
    CAPI["c_api.zig: C ABI"] --> ASM
    CAPI --> IR
    ASM --> CB["core/code_buffer.zig: CodeBuffer"]
    CB --> RT["JitRuntime / JitPool / JitImage"]
    CB --> OBJ["core/object.zig: ELF64, Mach-O 64"]
    ENG["core/engine.zig: tiered engine"] --> OPT
    ENG --> RT
```

A caller can enter at any level: emit instructions with an Assembler, record them in a Builder,
or hand an IR function to a Compiler. Everything ends in a `CodeBuffer`, which is either mapped as
executable memory or written to an object file.

## `src/core/`: shared layers

No dependency on a particular architecture.

| File | Purpose |
|---|---|
| `code_buffer.zig` | `CodeBuffer`: bytes, labels, label fixups and relocations; `finalize` resolves forward references |
| `arch.zig` | `Arch` and `Environment`; host and target are kept separate |
| `safety.zig` | Safety layer options, event types and ready-made hooks ([[SAFETY]]) |
| `builder.zig` | `BuilderT(Instr)`: node list with cursor insertion, passes, text formatter, replay through an Assembler |
| `ir.zig` | The IR: text parser, verifier, printer and reference interpreter. The text format is documented at the top of the file |
| `regalloc.zig`, `reg_classes.zig` | Register allocator and the GP and FP/vector register classes, allocated one class per run |
| `copyprop.zig` | Copy and address propagation used by the IR Compilers |
| `abi.zig` | C placement of arguments and results of typed calls, shared by the x86-64 and AArch64 Compilers |
| `unwind.zig` | Unwind information of compiled functions for object files |
| `object.zig` | `object.Module`: relocatable ELF64 and Mach-O 64 files ([[OBJECT_FILES]]) |
| `jit_runtime.zig` | `JitRuntime`: executable memory with a bounded cache of released single-page mappings |
| `jit_pool.zig` | `JitPool`: many functions in shared executable chunks |
| `jit_image.zig` | `JitImage`: code and data in one mapping, the data right after the code |
| `engine.zig` | Tiered engine: stable entry points, profiled tier-0 code, tier-up ([[OPTIMIZER]]) |
| `scratch.zig` | Bounded stack scratch space and an exact-fit arena for scoped temporary data |
| `llvm.zig`, `llvm_enabled.zig` | Optional LLVM execution backend; the LLVM C API is imported only in LLVM-enabled builds |
| `llvm_host_compile.zig`, `llvm_ir_emit.zig`, `llvm_orc_jit.zig` | Optional host codegen through LLVM ORC (`-Dcodegen-backend=llvm_orc`): dispatch, IR to LLVM IR, the process-wide `LLJIT` |

## `src/core/opt/`: IR optimizer

Entry point: `opt.zig` (`pyrlyn_jit.opt`). It works on `ir.Func` and depends only on `core/ir.zig`.
Passes are one file each: `ssa.zig` and `out_of_ssa.zig` (into and out of SSA), `cfg.zig`
(control-flow analysis and dominators), `sccp.zig`, `instcombine.zig`, `gvn.zig`, `dce.zig`,
`simplifycfg.zig`, `licm.zig`, `loops.zig` (loop rotation), `inline.zig`, `vectorize.zig`
(128-bit loop vectorizer), `layout.zig` (block layout), `remat.zig` (constants to the entry
block) and `profile.zig` (tier-0 instrumentation). `testgen.zig` generates random valid IR for
differential tests. Levels and pass order: [[OPTIMIZER]].

## `src/x86_64/`: x86-64 backend

Compiled when `-Dtargets` includes `x86_64`; otherwise `pyrlyn_jit.x86_64` is `void`.

| File | Purpose |
|---|---|
| `assembler.zig` | `AssemblerT(opts)` and `Assembler`: hand-written emitters, `inst` and `vinst`, `CallConv`, prolog and epilog |
| `gp.zig`, `gp_table.zig` | Table-driven GP encoder and its generated table |
| `vec.zig`, `vec_table.zig` | Table-driven encoder for every non-GP form and its generated table |
| `isa.zig` | Generated validation table: allowed forms and required CPU features per instruction |
| `cpu.zig` | Host CPU feature detection (CPUID) |
| `simd.zig` | Small hand-written SIMD layer used by the tests |
| `builder.zig` | Builder over the x86-64 Assembler, with branch shortening as a pass |
| `compiler.zig`, `compiler_buffer.zig` | IR Compiler (`x86_64_compiler.compile`) and its append-only lowering sink |

`gp_table.zig`, `vec_table.zig` and `isa.zig` are generated; see [[llvm-tables]] and
[CONTRIBUTING.md](../CONTRIBUTING.md).

## `src/x86/`: x86 (32-bit) backend

Follows the `x86_64` build option. `assembler.zig` is a typed API over the shared GP encoder
(`x86_64/gp.zig`) in 32-bit mode; `builder.zig` and `compiler.zig` are the Builder and the IR
Compiler (`x86_compiler.compile`). The Compiler takes integer IR only.

## `src/aarch64/`: AArch64 backend

Compiled when `-Dtargets` includes `aarch64`.

| File | Purpose |
|---|---|
| `assembler.zig` | `AssemblerT(opts)` and `Assembler`: the hand-written A64 subset |
| `a64.zig`, `a64_table.zig` | Table-driven encoder (`emit`) and its generated table: base, NEON, SVE and SME forms. Used by the C ABI (`pjit_a64_emit`), the Compiler and the tests; not exported as a Zig API |
| `isa.zig` | Generated validation table |
| `cpu.zig` | Host CPU feature detection (`sysctlbyname` on macOS; returns null elsewhere) |
| `neon.zig` | Small hand-written NEON layer used by the tests |
| `builder.zig` | Builder over the AArch64 Assembler |
| `compiler.zig` | IR Compiler (`aarch64_compiler.compile`), AAPCS64, NEON for the 128-bit vector types |

## `src/riscv/`: RISC-V backend

Always compiled. `assembler.zig` has `Assembler` (RV64) and `Assembler32` (RV32); `builder.zig`
is the Builder; `compiler.zig` is the RV64 IR Compiler (`riscv_compiler`), integer IR only.

## C ABI: `src/c_api.zig`, `src/library.zig`, `include/`

`c_api.zig` implements the stable C ABI; every entry point validates its arguments and returns a
status code. `library.zig` is the export root of `libpyrlyn-jit` and exports both the core C API
and the bc2jit C API. Headers in [include/](../include/): `pyrlyn_jit.h`, `pyrlyn_jit.hpp`
(header-only C++ wrapper), `pyrlyn_jit_fast.h` (emit by opcode id, pool) and `bc2jit.h`.
Reference: [[c-api]].

## `bc2jit/`: KXBC bytecode compiler

A second Zig module, `bc2jit`, that imports `pyrlyn_jit`. Included by default; `-Dbc2jit=false`
leaves it out.

| File | Purpose |
|---|---|
| `bytecode.zig` | KXBC format: decoder and reference evaluator |
| `lower.zig` | Direct lowering of a decoded function with the assemblers |
| `lower_ir.zig` | KXBC v1 lowering through `core/ir.zig` and the IR Compilers |
| `driver.zig` | Bytecode to machine code to, on the host only, an executable function |
| `lib.zig` | Public Zig API: validate, compile, optionally map executable memory |
| `c_api.zig` | C ABI of the Zig API (`include/bc2jit.h`) |
| `cli.zig`, `main.zig` | Argument parsing and the `bc2jit` command-line tool |
| `build_steps.zig` | The `bc2jit`, `test-bc2jit` and `e2e-bc2jit` build steps |

Format, CLI and APIs: [bc2jit/README.md](../bc2jit/README.md).

## `tools/` and `scripts/`: generators

- [tools/](../tools/) (Zig): `gen_tables.zig` with `gen_x86_gp.zig`, `gen_x86_vec.zig`,
  `gen_a64.zig` and `llvm_json.zig` generates the encoder tables from `llvm-tblgen --dump-json`
  output; `compare_tables.zig` compares two generated tables. Run through `zig build gen-tables`
  and `zig build check-tables` ([[llvm-tables]]).
- [scripts/](../scripts/) (Python): `gen_isa_tables.py` generates the validation tables from
  AsmJit's instruction database; the `gen_*_tests.py` scripts generate byte-exact test suites;
  `bench_*.py` and `zbmk_*.py` run benchmarks and draw charts ([[BENCHMARKS]], [[ZBMK]]);
  `scripts/mutation/` is a mutation-testing harness with its own
  [README](../scripts/mutation/README.md).

None of these are needed for a normal build: the generated files are committed.

## Tests

- `src/*_tests.zig` and tests inside the modules are collected by the `test` block of
  `src/pyrlyn_jit.zig`. Several suites are generated (encoder bytes checked against LLVM); the
  AsmJit-ported suites run only with `-Dasmjit-tests=true`.
- `src/fuzz.zig` and `src/fuzz_main.zig`: seeded fuzzing of the encoders and the code buffer
  (`zig build fuzz`, [SECURITY.md](../SECURITY.md)).
- [tests/c/](../tests/c/): C ABI tests (`zig build test-capi`).
- [tests/objects/](../tests/objects/): object files written by zjit, linked by a C driver
  (`zig build test-objects`).
- `bc2jit/tests*.zig` and `bc2jit/api_tests.zig`: bc2jit unit, end-to-end and API tests.
- [bench/](../bench/): benchmark harnesses, the checked-in baseline and AsmJit reference binaries
  (`zig build bench-test`, [bench/BENCH_TESTS.md](../bench/BENCH_TESTS.md)).

Commands and build options are in [[BUILDING]] and the root [README.md](../README.md).

### What CI runs

[.github/workflows/ci.yml](../.github/workflows/ci.yml) is the source of truth for the exact steps.
It runs on pushes to `main`, once when a pull request is opened, reopened or marked ready for
review (drafts and later pushes start nothing), and on demand by a `/ci` or `run ci` comment
([ci-command.yml](../.github/workflows/ci-command.yml)). A failed job stops the rest. In order:

1. `fmt`: `zig build fmt-check`.
2. Linux: the unit tests, the 32-bit x86 tests, the C ABI tests on x86, a build with a restricted
   x86 feature set, and the RISC-V and bc2jit tests under `qemu-user`.
3. After Linux passes: `zig build test` on Windows and macOS, and the SonarCloud analysis
   ([sonarcloud.yml](../.github/workflows/sonarcloud.yml)).

[benchmark-charts.yml](../.github/workflows/benchmark-charts.yml) is a separate run that starts only
when the chart inputs change.

## Examples and packaging

- [examples/](../examples/): `c/`, `cpp/`, `rust/` and `zig/` use the C ABI or the Zig module
  (`zig build examples`); `example_x86_64.zig`, `example_aarch64.zig` and `example_hooks.zig` are
  run with `zig build run-example_...`; `cmake/` is a CMake consumer project.
- [CMakeLists.txt](../CMakeLists.txt) and [cmake/](../cmake/): a CMake adapter that runs
  `zig build install` and exposes imported targets ([[BUILDING]]).
- [build.zig.zon](../build.zig.zon): the Zig package manifest; no dependencies.
