---
title: Roadmap
tags:
  - zjit
  - reference
---

# Roadmap

This is the single roadmap index. Detailed plans live in the linked sections.

## Current state (main)

Done and merged:

- Assemblers: x86-64 and AArch64 (AsmJit test parity, SIMD SSE..AVX2, AVX-512 vector table, NEON
  basics, per-form CPU feature checks), x86-32, RISC-V (RV64/RV32 with A, F/D and C extensions);
  GP/vector/AArch64 encoder tables generated from LLVM `.td` files; 30-bit immediate helpers.
- Safety layer (validation, pre/post hooks) and dual RW/RX mapping.
- Builder: generic `core/builder.zig` (`BuilderT`) used by x86-64 (branch shortening as a pass),
  AArch64, x86 and RISC-V.
- Compiler (IR -> register allocator -> Builder): x86-64, AArch64 (AAPCS64), x86-32 and RV64 (LP64,
  executed under qemu in CI); shifts, signed division, stack-passed arguments, SSA block parameters,
  immediate/memory folding; IR has i64, f32/f64 and 128-bit vector types. x86-64 and AArch64
  lower scalar float and vectors ([[FLOAT_LOWERING]]); x86 (32-bit) and RV64
  take integer IR only and return `error.UnsupportedType` for the rest.
- Register allocator: linear scan with splitting at calls and of spilled values; optional graph
  coloring (Chaitin-Briggs with Briggs coalescing, `Config.algo = .graph`); opt-in hints and
  clobber masks.
- IR optimizer (`opt`, levels `.o0`..`.o2`: SSA, SCCP, instcombine, GVN, DCE, CFG simplification,
  LICM, inlining, loop rotation, a 128-bit loop vectorizer, block layout) and the tiered `engine`
  (profiled tier-0 code, automatic tier-up); see [[OPTIMIZER]].
- Stable C ABI (`include/pyrlyn_jit.h`) with C, C++, Rust and Zig examples in `examples/`; CMake adapter.
- `bc2jit` (#63, out of draft with KXBC v1): compiles a KXBC bytecode function for
  `--arch x86-64|aarch64|riscv` and runs it on the host; v1 adds control flow, locals and the full
  integer op set, lowered through the IR Compilers; see [bc2jit/README.md](../bc2jit/README.md).
- Benchmark regression tests (#64): `zig build bench-test` against a checked-in per-arch baseline,
  `zig build bench-update` to refresh it; see [bench/BENCH_TESTS.md](../bench/BENCH_TESTS.md).
- CI (Linux, macOS, Windows; RISC-V under qemu-user).
- Object files (`object.Module`): ELF64 (x86-64, AArch64) and Mach-O 64 (arm64, x86-64) with
  relocations, symbols and `.rodata` / `.data.rel.ro` / `.data` / `.bss`; object-code IR (typed
  float signatures and calls, frame slots, symbol addresses and calls, narrow memory) on the
  x86-64 and AArch64 Compilers; see [[OBJECT_FILES]].

## Open work, 2026-12-31

As of main `989e7a0` the latest release is v0.4.0; 69 commits on main came after it, bug fixes included. On the last CI
run on main Linux and Windows passed, and no hosted runner picked up the macOS job. The numbers below refer to
"Remaining, by priority", which follows.

**P1**

- [ ] **Release after v0.4.0.** Users who pin a release get the fixes of
  [#131](https://github.com/pyrlyn/zjit/pull/131) and [#132](https://github.com/pyrlyn/zjit/pull/132). Done when CI is
  green on the three systems for the commit and the notes list the changes to the C API and the IR. Source: [[Status]].

**P2**

- [ ] **The optimizer and the newer operations.** Functions with narrow memory, frame slots or machine operations are
  left alone today. Done when the passes handle them, or skip only the operation. Source: Limits in
  [#159](https://github.com/pyrlyn/zjit/pull/159), [#162](https://github.com/pyrlyn/zjit/pull/162), [[OPTIMIZER]].
- [ ] **Float and vector IR on x86-32 and RV64.** Done when both compilers lower floats, and vectors work or are
  refused for a documented reason. Source: item 2, [[FLOAT_LOWERING]].
- [ ] **Register allocator.** Lifetime holes, splitting of intervals, spill weights by loop depth. Done when
  benchmarks show the gain and the random-program tests cover them. Source: item 3, [[#3. Register allocator]].
- [ ] **Object files.** COFF, typed functions on Win64, variables and types in DWARF. Done when a Windows program
  links an object of zjit and a debugger shows a variable. Source: item 7, [[OBJECT_FILES#Limitations]].
- [ ] **bc2jit.** Calls, floats, more than four arguments. Done when each has a test on every architecture. The
  ZKotlin side is a separate change. Source: item 5.

**P3**

- [ ] **Builder and assembler gaps.** SIMD forms and `inst(mnemonic, ...)` in the Builders, the remaining x86-64
  operand forms, execution tests for AVX-512. Done when the forms can be used and tested. Source: items 1 and 4,
  [TODO-ARCHES.md](../TODO-ARCHES.md).
- [ ] **Other architectures.** Only if someone needs them. Source: item 6.

**In progress**

- A fix for wrong results after inlining: draft [#162](https://github.com/pyrlyn/zjit/pull/162).
- Machine operations for typed functions, a stack of drafts in this order: liveness
  [#158](https://github.com/pyrlyn/zjit/pull/158), integers [#159](https://github.com/pyrlyn/zjit/pull/159), vectors
  [#160](https://github.com/pyrlyn/zjit/pull/160), faulting accesses [#161](https://github.com/pyrlyn/zjit/pull/161),
  jump tables [#163](https://github.com/pyrlyn/zjit/pull/163), shorter x86-64 code
  [#164](https://github.com/pyrlyn/zjit/pull/164).

## Remaining, by priority

1. Builder: SIMD forms and the generated `inst(mnemonic, ...)` path.
2. Compiler: float and vector IR on x86 (32-bit) and RV64 (rejected today), more operand forms.
3. Register allocator: lifetime holes, splitting of register-allocated intervals, loop-depth
   spill weights.
4. x86-64 operands: remaining sizes and forms, AVX10.
5. bc2jit / KXBC: calls, floats, more than four arguments; the ZKotlin side that emits KXBC is a
   separate change.
6. Other architectures (MIPS, PowerPC64, LoongArch64, Wasm, AArch32) only if needed.
7. Object files: COFF; DWARF variables and types (unwind tables, landing pads, line tables,
   indirect calls, pair and indirect results, stack-passed typed arguments and thread-local
   storage are done: docs/OBJECT_FILES.md).

| Topic | Detailed plan |
|---|---|
| x86 (32-bit) backend | [TODO-ARCHES.md §1](../TODO-ARCHES.md#1-x86-32-bit) |
| RISC-V backend | [TODO-ARCHES.md §2](../TODO-ARCHES.md#2-risc-v-rv64gc-first-rv32-later) |
| MIPS backend | [TODO-ARCHES.md §3](../TODO-ARCHES.md#3-mips-mips32mips64-r2-later-r6) |
| Other architectures (PowerPC64, LoongArch64, Wasm, AArch32) | [TODO-ARCHES.md §4](../TODO-ARCHES.md#4-others-only-if-needed) |
| x86-64 64-bit operands and immediates (8/16/32-bit sizes, RIP-relative, extension rules) | [TODO-ARCHES.md §5](../TODO-ARCHES.md#5-x86-64-64-bit-operands-and-immediates) |
| x86-64 SIMD (SSE..SSE4.2, AVX, AVX2/FMA, AVX-512, AVX10) | [TODO-ARCHES.md §6](../TODO-ARCHES.md#6-x86-64-simd) |
| x86 30-bit immediates | [TODO-ARCHES.md §7](../TODO-ARCHES.md#7-x86-30-bit-immediates) |
| Builder | [[#1. Builder\|below, §1]] |
| Compiler | [[#2. Compiler\|below, §2]] |
| Register allocator | [[#3. Register allocator\|below, §3]] |
| Float and vector lowering | [[FLOAT_LOWERING]] |
| Gaps compared with AsmJit | [[ARCHITECTURE#Gaps compared with AsmJit\|ARCHITECTURE.md]] |

---

The layers build on each other: Builder, then Compiler, then the register allocator. Each layer is
generic over the target with comptime parameters, like `AssemblerT`.

## 1. Builder

Implemented for every backend. `src/core/builder.zig` (`pyrlyn_jit.builder.BuilderT(Instr)`) is the
generic layer; `src/x86_64/builder.zig`, `src/aarch64/builder.zig`, `src/x86/builder.zig` and
`src/riscv/builder.zig` instantiate it with their instruction union (one `Instr` variant per
emitter, for example `b.emit(.add, .{ .x0, .x1, .x2 })` on AArch64).

- Nodes (instruction, label, align, embed, comment) live in an index-linked list with a cursor, so
  instructions can be inserted and removed before serialization.
- `serialize` replays the nodes through any `AssemblerT(opts)`, so validation and hooks work
  unchanged and the bytes are identical to emitting directly.
- Passes run in order via `runPasses(.{ ... })` (no pass manager, no vtables): `removeDeadCode`
  and `removeJumpsToNext` (generic), `shortenBranches` (x86-64: iterative relaxation to rel8,
  forward and backward). A text formatter prints the node list.

Not done: the generated `inst(mnemonic, ...)` path and SIMD forms in the Builders (the Compilers
emit the vector instructions they need as Builder nodes).

## 2. Compiler

Implemented for x86-64 (`src/x86_64/compiler.zig`), AArch64 (`src/aarch64/compiler.zig`), x86
32-bit (`src/x86/compiler.zig`) and RV64 (`src/riscv/compiler.zig`). Input is the IR in
`src/core/ir.zig` (`pyrlyn_jit.ir`); output is machine code through register allocation and a
Builder.

- IR: values in virtual registers (mutable, with optional SSA block parameters that are lowered to
  copies on edges), basic blocks, three-address instructions, `i64`, `f32`/`f64` and 128-bit vector
  types, a text parser, verifier, printer and a reference interpreter (the oracle for tests). The
  object-code extensions (frame slots, symbols, typed signatures) are in [[OBJECT_FILES]].
- Lowering: shifts, signed division, stack-passed parameters and call arguments (up to 64),
  immediate and spilled-operand memory folding, calls to absolute addresses, only-used callee-saved
  registers in the prolog and epilog. Calling conventions: SysV and Win64 (x86-64), AAPCS64,
  LP64 (RV64).
- Copy and address propagation before allocation, on x86-64 and AArch64
  (`src/core/copyprop.zig`): a read of `d`, the only definition of which is `d = copy s`, reads
  `s` where the copy dominates the read; a load or store through `d = s + constant` goes through
  `s` with the constant in its displacement; a copy nobody reads then is emitted as nothing. On
  AArch64 a load or store through a frame slot's address is addressed from the stack pointer,
  and the address is not made.
- Execution tests run generated code and compare with the interpreter, including differential
  fuzzing; x86 (32-bit) runs as an x86-linux process and RV64 under qemu-user in CI.

Remaining: see "Remaining, by priority" (float and vector IR on x86 and RV64).

## 3. Register allocator

`src/core/regalloc.zig` (`pyrlyn_jit.regalloc`) is arch-agnostic (register masks) and runs once per
register class (`src/core/reg_classes.zig`: GP and FP/vector).

- Liveness: bitset dataflow over the CFG; one interval per vreg. A value live out of the block
  that defines it starts at that definition, not at the start of the block.
- Default: linear scan with furthest-end spilling and spill-slot reuse, callee-saved registers for
  call-crossing values, pre-colored vregs, splitting around calls (`Config.split_at_calls`) and
  of spilled values per block (`Config.split`).
- Optional: graph coloring (Chaitin-Briggs, optimistic, Briggs coalescing) with
  `Config.algo = .graph`.
- Opt-in `Config.hints` (preferred registers, two-address operands) and `Config.clobbers`
  (instructions such as `idiv` that overwrite registers). The AArch64 Compiler passes hints:
  parameters, call arguments, call results and returned values prefer the registers of the
  calling convention, and the result of a copy the register of its source.
- Opt-in `Config.weighted` (used by the x86-64, AArch64 and RV64 Compilers): spilling by
  occurrence count instead of furthest end, splitting around a call only when cheaper than a
  spill, caller-saved registers taken first.
- `verify` checks that no two overlapping intervals share a register; it runs in the tests, with a
  random-program fuzz test.

Not done: lifetime holes, splitting of register-allocated intervals, spill weights by loop depth.
