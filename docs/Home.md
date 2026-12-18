---
title: zjit documentation
tags:
  - zjit
  - moc
---

# zjit documentation

Map of the notes in this vault. Notes live in `docs/`; the repository root is the vault.

## Start here

- [[Overview]]: what zjit is, what works today and what is planned.
- [[ARCHITECTURE]]: the layers, how they map to AsmJit, build-time backend selection, the safety
  layer and the generated encoders.
- [[Modules]]: every source directory, its entry points and what it depends on.
- [[BUILDING]]: toolchain, build and test commands, artifact names, install, pkg-config and CMake.

## Using zjit

- [[API]]: Zig API of the code buffer, runtime, assemblers and IR Compilers, with examples.
- [[c-api]]: the C ABI (`include/pyrlyn_jit.h`), the C++ wrapper and use from Rust and Zig.
- [[SAFETY]]: operand validation, emission hooks and CPU-feature checks.
- [[OBJECT_FILES]]: ELF and Mach-O object files, the object-code IR and using zjit as a Zig
  package.
- [bc2jit/README.md](../bc2jit/README.md): KXBC bytecode to machine code, CLI, Zig and C APIs.

## Internals

- [[OPTIMIZER]]: IR optimizer levels and passes, profiling and the tiered engine.
- [[FLOAT_LOWERING]]: scalar float and 128-bit vector IR in the Compilers.
- [[llvm-tables]]: encoder tables generated from LLVM's target descriptions.
- [[LIMITATIONS]]: what is not implemented.

## Specs

- [[ABI_EXTENSION_PLAN]]: additive ABI extensions for an external Rust code generator.
- [[OPAQUE_VECTOR_SHAPES]]: opaque SIMD transport shapes on Apple ARM64.

## Plans

- [[ROADMAP]]: current state and remaining work by priority.
- [TODO-ARCHES.md](../TODO-ARCHES.md): per-architecture plans the roadmap links to.

## Benchmarks

- [[BENCHMARKS]]: method of the comparison with AsmJit and where the results are.
- [[ENVIRONMENT]]: the machine and settings of the published numbers.
- [[ZBMK]]: running the same harnesses with zbmk and drawing charts.
- [[COMPILER_SIZE]]: generated-code size of the IR compiler before and after its size work.
- [[2026-12-lljit-vs-native]]: LLVM ORC LLJIT backend compared with the native Compilers.
- Outside the vault notes, plain Markdown in [bench/](../bench/):
  [BENCH_TESTS.md](../bench/BENCH_TESTS.md) (benchmark regression tests),
  [COMPILE_PERFORMANCE.md](../bench/COMPILE_PERFORMANCE.md),
  [RESULTS.md](../bench/RESULTS.md) and
  [BC2JIT_API_RESULTS.md](../bench/BC2JIT_API_RESULTS.md).

## Repository files

- [README.md](../README.md): summary, benchmark charts, build options and steps.
- [CONTRIBUTING.md](../CONTRIBUTING.md): pull requests and formatting rules.
- [SECURITY.md](../SECURITY.md): security model, fuzzing and reporting.
- [AGENTS.md](../AGENTS.md): rules for this vault.
- [scripts/mutation/README.md](../scripts/mutation/README.md): mutation testing.
- [brand/README.md](../brand/README.md): logo files.
- [third_party/THIRD_PARTY.txt](../third_party/THIRD_PARTY.txt) and [NOTICE](../NOTICE):
  third-party notices.
