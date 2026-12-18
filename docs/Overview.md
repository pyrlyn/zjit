---
title: Overview
tags:
  - zjit
  - overview
---

# Overview

zjit is a machine code generator written in Zig 0.17, in the spirit of AsmJit. A program uses it
to encode instructions into a buffer, map the result as executable memory and call it, or to write
the result into a relocatable object file for a system linker. The default build depends on the
Zig standard library only. The license is Apache 2.0.

It is meant for authors of JIT compilers, ahead-of-time code generators and tools that need to
emit machine code, from Zig or from any language that can call a C ABI (C, C++ and Rust examples
are in [examples/](../examples/)).

## Names

The project is called zjit; its artifacts use other names. The Zig module is `pyrlyn_jit` (the
bytecode module is `bc2jit`), the library is `libpyrlyn-jit`, the header is `pyrlyn_jit.h`, C
symbols start with `pjit_`, and the CMake and pkg-config package is `pyrlyn-jit`. The full table
is in [[BUILDING#Artifact names]].

## What works today

Each line names the note that documents the layer.

- **Assemblers** for x86-64, AArch64, x86 (32-bit) and RISC-V (RV64 and RV32). Each method encodes
  one instruction straight into a `CodeBuffer`; there is no virtual dispatch. Hand-written emitters
  cover the hot path, and encoders driven by tables generated from LLVM cover the rest
  ([[API]], [[ARCHITECTURE#Instruction coverage]], [[llvm-tables]]).
- **Builder**: a node list over an Assembler with passes and a text formatter ([[ARCHITECTURE]]).
- **IR and Compilers**: a text IR with a parser, verifier and reference interpreter, lowered
  through the register allocator to x86-64, AArch64, x86 and RV64 code. Integer IR works on all
  four targets; scalar float, 128-bit vectors and the object-code features work on x86-64 and
  AArch64 only ([[API#IR and Compilers]], [[FLOAT_LOWERING]]).
- **Optimizer and tiered engine**: levels `.o0` to `.o2` and tier-up of hot functions
  ([[OPTIMIZER]]).
- **Runtime**: W^X executable memory on macOS, Linux and Windows, an optional dual RW/RX mapping,
  a pool that packs many functions into shared chunks and an image of code and data in one mapping
  ([[API#Core]], [[ARCHITECTURE]]).
- **Object files**: relocatable ELF64 (x86-64, AArch64) and Mach-O 64 (arm64, x86-64)
  ([[OBJECT_FILES]]).
- **Safety layer**: operand validation, ISA-form checks, CPU-feature checks and emission hooks,
  chosen at compile time ([[SAFETY]]).
- **C ABI** with a header-only C++ wrapper ([[c-api]]).
- **bc2jit**: compiles KXBC bytecode (v0 and v1) to machine code for x86-64, AArch64 or RISC-V and
  runs it on the host ([bc2jit/README.md](../bc2jit/README.md)).
- **Optional LLVM paths**, off by default and enabled with `-Dllvm-prefix`: an LLVM backend for
  bc2jit and an LLVM ORC host backend for the x86-64 and AArch64 Compilers
  (`-Dcodegen-backend=llvm_orc`); see [[BUILDING]] and [[2026-12-lljit-vs-native]].

Host and target are independent: any host can emit code for any compiled-in target, but running
the code needs the target to be the host.

## What is planned or missing

[[ROADMAP]] lists the remaining work by priority and [[LIMITATIONS]] lists what is not covered.
The larger gaps they name: float and vector IR on x86 (32-bit) and RV64, COFF object files,
further register allocator work, and more of KXBC in bc2jit (calls, floats, more than four
arguments). Other architectures (MIPS, PowerPC64, LoongArch64, Wasm, AArch32) are planned only if
needed; see [TODO-ARCHES.md](../TODO-ARCHES.md).

## Related projects

- [AsmJit](https://github.com/asmjit/asmjit) is the reference for the design and for tests and
  benchmarks. It is not vendored and not distributed; see
  [third_party/THIRD_PARTY.txt](../third_party/THIRD_PARTY.txt).
- LLVM's target descriptions are the input of the encoder table generator. LLVM is needed only to
  regenerate the tables, and for the optional LLVM paths above ([[llvm-tables]]).
- [zbmk](https://github.com/pyrlyn/zbmk) and
  [pyrlyn-charts](https://github.com/pyrlyn/benchcharts) run and draw the benchmarks
  ([[ZBMK]], [[BENCHMARKS]]).
- KXBC is described in the bc2jit sources as the proposed hand-off format from the ZKotlin
  ahead-of-time pipeline; the side that emits KXBC is not in this repository.
- [[ABI_EXTENSION_PLAN]] and [[OPAQUE_VECTOR_SHAPES]] describe extensions requested by an external
  Rust code generator (ZRust) that consumes zjit.
