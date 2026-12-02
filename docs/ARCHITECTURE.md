# zjit architecture vs AsmJit

Reference: AsmJit `0464e1c` (2026-10-16), read-only clone in `third_party/asmjit` (~115k lines C++,
see [third_party/THIRD_PARTY.txt](../third_party/THIRD_PARTY.txt)).
zjit: Zig 0.17, stdlib only; about 132k lines in `src/` and `bc2jit/`, a large part of it generated
encoder tables and tests.

## AsmJit, in brief
| Layer | AsmJit | Notes |
|---|---|---|
| Container | `CodeHolder` | sections, `LabelEntry`s, `Fixup`s, `RelocEntry`s, address tables, attached emitters |
| Bytes | `CodeBuffer` (per section) | growable, arena-backed |
| Emitter API | `BaseEmitter` -> `BaseAssembler` / `BaseBuilder` / `BaseCompiler` | virtual `_emit(InstId, ops...)`; generated typed wrappers (`x86_emitter.h`, 4.4k lines) |
| Assembler | `x86::Assembler`, `a64::Assembler` | encodes immediately from instruction DB tables |
| Builder | node list (InstNode, LabelNode, Align, Embed, ConstPool) + passes | serializes to an Assembler |
| Compiler | Builder + virtual regs + `FuncNode` + RA pass (`ra_*`, liveness, CFG, spill/stack) | per-arch `x86_ra_pass`, `a64_ra_pass` |
| Instruction DB | `db/isa_x86.json`, `isa_aarch64.json` + `tools/tablegen-*.js` | generates `x86_inst_db.cpp` (1641 instr), `a64_inst_db.cpp` (796 instr), validation/RW info, CPU features |
| Runtime | `JitRuntime` -> `JitAllocator` (pooled, bitmapped blocks) -> `VirtMem` (MAP_JIT, dual mapping, W^X, icache flush) | |
| Misc | `Environment`/`Arch`, `CpuInfo`, `Formatter`/`Logger`, `ConstPool`, `FuncFrame`/calling conventions, `ErrorHandler`, PAuth, `ujit` (portable SIMD compiler) | |
| Backends | x86/x64, AArch64 (AArch32 DB only) | |

## zjit mapping
Zig API names are members of the `pyrlyn_jit` module (`src/pyrlyn_jit.zig`).

| AsmJit | zjit | Status |
|---|---|---|
| `CodeHolder` + `CodeBuffer` | `core/code_buffer.zig: CodeBuffer` (bytes, labels, fixups, relocations, `reset`, `finalize`, sticky errors, size and label caps) | JIT code is one section; `object.Module` adds sections for object files |
| `Label`, `LabelEntry`, `Fixup` | `Label{id}`, `Fixup{at,base,label,kind}` resolved in `finalize` | done: rel8/rel32 (x86), imm26/imm19 (AArch64) and several RISC-V kinds; range-checked before patching |
| `RelocEntry`, base address | `CodeBuffer.relocs` (`Reloc`, `RelocKind`) used by `object.Module`; no base-address API | object files only: code with relocations cannot run in the JIT runtimes |
| `Environment`/`Arch` | `core/arch.zig` (`Arch`, `Environment`; host and target kept separate) | done |
| `BaseEmitter` virtual `_emit` | **none on purpose**: the user calls `x86_64.Assembler` methods; everything comptime, no vtable | by design |
| `x86::Assembler` | `x86_64/assembler.zig`: hand-written hot-path emitters plus `inst` (generated GP forms) and `vinst` (SSE to AVX-512, AVX10, AMX) | done, see "Instruction coverage" |
| `a64::Assembler` | `aarch64/assembler.zig` (hand-written subset) and `aarch64/a64.zig` `emit` (generated table: base, NEON, SVE; reachable from the C ABI as `pjit_a64_emit`, not exported to Zig callers) | done, see "Instruction coverage" |
| x86 (32-bit) | `x86/assembler.zig`: typed API over the shared GP encoder in 32-bit mode | done (GP forms and `vinst`) |
| RISC-V | `riscv/assembler.zig`: RV64IMA, F/D, C, RV32 (`Assembler32`) | no AsmJit equivalent |
| `BaseBuilder` | `core/builder.zig: BuilderT(Instr)` plus `x86_64`, `aarch64`, `x86`, `riscv` builders | done: node list, cursor, labels, align/embed/comment, passes `removeDeadCode`, `removeJumpsToNext`, `shortenBranches` (x86-64), text formatter |
| `BaseCompiler` + RA pass | `core/ir.zig` (IR), `*/compiler.zig`, `core/regalloc.zig`, `core/reg_classes.zig` | done for x86-64, AArch64, x86 and RV64; see [ROADMAP.md](ROADMAP.md) and [FLOAT_LOWERING.md](FLOAT_LOWERING.md). Not an AsmJit-style API: the input is a text/Zig IR, not virtual registers on a Builder |
| (none; `ujit` is the nearest) | `core/opt/` IR optimizer, `core/engine.zig` tiered engine | zjit only: [OPTIMIZER.md](OPTIMIZER.md) |
| Instruction DB + tablegen | `tools/gen_tables.zig` generates `x86_64/{gp,vec}_table.zig` and `aarch64/a64_table.zig` from LLVM `.td`; `scripts/gen_isa_tables.py` generates the validation tables `isa.zig` from AsmJit's DB | done: [llvm-tables.md](llvm-tables.md) |
| `JitRuntime`/`VirtMem` | `core/jit_runtime.zig` (`MAP_JIT` + `pthread_jit_write_protect_np` on Apple arm64; RW to RX `mprotect` elsewhere; VirtualAlloc on Windows) | bounded cache of eight released single-page mappings, opt-in dual mapping (`addDual`: mach_vm_remap / memfd) |
| `JitAllocator` (pooled) | `core/jit_pool.zig` (`JitPool.Pool`; C: `pjit_pool_*`) | functions appended into shared 256 KiB chunks (16-byte aligned), chunk unmapped when its last function is released; not thread-safe, no hole reuse inside a chunk |
| `DiagnosticOptions::kValidateAssembler` | `Options.validate` (comptime) plus ISA-form and CPU-feature checks | done |
| `Logger` / emitter hooks | `Options.Hooks` (comptime type, `pre`/`post`) + `LogHooks`, x86-64 `Logger` (Intel-syntax listing), `CountingHooks`, `CallbackHooks`; also on the `inst` path | done |
| `CpuInfo` | `x86_64/cpu.zig` (CPUID + XGETBV), `aarch64/cpu.zig` (sysctl on macOS) | done for those hosts |
| `ErrorHandler` | `cb.keep(...)`, `cb.sticky`, `cb.error_handler` | done |
| `Formatter` | `LogHooks`, x86-64 `Logger`, Builder text formatter | partial: no disassembling formatter for arbitrary operands |
| `ConstPool`, `FuncFrame`, PAuth | no `ConstPool` or PAuth. Frames come from `CallConv.prolog/epilog` and the Compilers | not implemented |

### Build-time selection
`zig build -Dtargets=x86_64,aarch64` (default both). A disabled backend is `void` in
`pyrlyn_jit.zig`, so it is never analyzed or compiled. The 32-bit x86 modules follow the x86_64
option; RISC-V is always compiled. The hot path has no runtime dispatch: `Assembler` is a
one-pointer struct, each method is a direct encoder that writes one instruction with a single
16-byte store into the pre-reserved buffer.

### Instruction coverage
- **x86-64, hand-written emitters** (64-bit operands, shortest forms): mov (r,r / r,imm / r,m / m,r / m,imm32), movabs, lea, add/or/adc/sbb/and/sub/xor/cmp (r,r / r,imm / r,m / m,r), test, imul, push/pop, call (label / reg / absolute via r11), jmp, jcc (16 conditions), ret, nop, movzx/movsx, cmovcc/setcc, 30-bit immediate helpers, prolog/epilog and `CallConv` (SysV, Win64). Memory: base, index*scale, disp8/disp32, no-base SIB, rsp/r12/rbp/r13 special cases.
- **x86-64, generated**: `inst` covers the legacy GP instructions of LLVM's X86 description with 8/16/32/64-bit operands, RIP-relative memory and immediates (1067 forms, 201 mnemonics). `vinst` covers every other form (SSE to SSE4.2, AVX/AVX2/FMA/F16C, AVX-512 with opmasks, broadcast and rounding, AVX10.2, MMX, x87, AMX): legacy, VEX, XOP and EVEX encodings, see "Generated vector encoder" below.
- **x86 (32-bit)**: the same encoders in 32-bit mode (no REX, eax..edi, absolute disp32).
- **AArch64, hand-written**: movz/movk/movImm (any u64), mov, add/sub (reg, imm12), mul/madd/msub/mneg, smulh/umulh, sdiv/udiv, neg, and/orr/eor, lsl/lsr/asr (imm), csel/cset, cmp, ldr/str (unsigned scaled offset), b/bl/b.cond/cbz/cbnz, blr, ret, udf, prolog/epilog and `CallConv` (AAPCS64).
- **AArch64, generated**: `aarch64/a64.zig` `emit` over the table generated from LLVM's AArch64 description (base instructions, NEON, SVE and SME forms). The module does not export it as a Zig API; it is used by the C ABI (`pjit_a64_emit`, by mnemonic), by the AArch64 Compiler's immediate helpers and by the tests. `aarch64/neon.zig` and `x86_64/simd.zig` are small hand-written SIMD layers that only the tests use.
- **RISC-V**: RV64I, M, A, F/D and C, RV32, pseudo-instructions (`li`, `la`, far calls and jumps).

Details and gaps: [LIMITATIONS.md](LIMITATIONS.md).

## Gaps compared with AsmJit
- No `ConstPool` and no PAuth support.
- No COFF object files (ELF64 and Mach-O 64 only) and no base-address or multi-section API for JIT code.
- The Compilers take an IR, not virtual registers on a Builder, and have no AsmJit-style `FuncFrame` API.
- No AArch32 backend, and no MIPS, PowerPC64, LoongArch64 or Wasm (see [TODO-ARCHES.md](../TODO-ARCHES.md)).
- Register allocator: no lifetime holes, edge move resolution, loop-depth spill weights or two-address hints yet ([ROADMAP.md](ROADMAP.md)).

## Safety layer (validation + hooks)

Files: `src/core/safety.zig` (Options, event types, ready-made hooks), and the `AssemblerT`
generic in each backend.

### How it works
Each backend defines `AssemblerT(comptime opts: Options) type`. Every public emitter is a
one-line wrapper:

```zig
pub fn movRR(a: Self, dst: Gp, src: Gp) Error!void {
    if (comptime !checked) return a.rawMovRR(dst, src); // both layers off
    return a.emit(.mov_rr, .{ .r0 = dst, .r1 = src }, rawMovRR, .{ dst, src });
}
```

The `checked` shortcut matters: routing every emitter through `emit` and relying on LLVM to
drop the unused `Ops` value did not always work (label-heavy code was ~25% slower in the
calls/loops benchmarks), so the off path never builds `Ops` at all.

When a layer is on, `emit` (inline) does:
1. `if (comptime opts.validate) try a.validate(id, ops);`
2. if `Hooks == void` (comptime) it tail-calls the raw encoder with `@call(.always_inline, ...)`;
3. otherwise, if a hook instance is attached: `pre` (may veto), raw encode, `post` with the
   offset and the encoded bytes.

With both layers off the wrapper is the raw encoder, and the struct holds only the buffer pointer. This is checked by a test (`@sizeOf`) and by
the benchmark (no slowdown, see bench/RESULTS.md).

AsmJit does the same job at runtime: `BaseEmitter::_emit` always goes through a virtual call,
checks `_diagnosticOptions` for validation, and calls the `Logger` if attached. zjit moves
that choice to compile time.

### What is validated and why
The typed API already rules out most bad operands: `Gp`/`X` enums cannot hold an invalid
register, immediates have exact widths (`i32`, `u12`, `u16`, `u15`, comptime shift). The
validator covers what types cannot express: x86 `rsp` as SIB index, scale without index,
foreign labels; AArch64 register-31 ambiguity (SP vs XZR) and backward branch ranges.

### Test
`zig build test` runs `src/tests.zig` (validation, hooks, disabled = identical bytes) and the
generated byte-exact suite `src/enc_tests.zig`.

### Limitations
No RW/register-class info from an instruction DB. CPU-feature checks exist (see the ISA database
section below) but are off by default. `ev.bytes` of forward branches has the displacement
unpatched until `finalize`.

## x86-64 emit hot path: inlining

Measured on the benchmark, not by rule:
- Forced `inline fn` (Zig semantic inlining) for the public emitters and raw encoders of
  `mov*`, `movabs`, `lea`, `aluRM/aluMR`, `test`, `imul*`, `callAbs`, the label helpers
  (`newLabel`, `bind`) and `CodeBuffer.newLabel/bind/addFixup` fast paths.
- Left to LLVM (`pub fn`, inlined by LLVM in practice): `aluRR`, `aluRI` (and `add/sub/cmp/xor`
  aliases), `push`, `pop`, `ret`, `nop`, `callR`, `jmpR`, `jmp`, `call`, `jcc`. Forcing these
  made the calls/loops scenarios 10–15% slower (bigger code, worse register allocation).
- Growth paths are `noinline` + `@branchHint(.cold)`: `CodeBuffer.grow`, `growLabels`, `growFixups`.
- The bench timing loop has no calls into emit functions (checked with `objdump -d`); the
  remaining calls are `grow*` (cold), timing and printing.
- With hooks compiled in, the hooked branch is `@branchHint(.unlikely)`.

## ISA database validation and always-on checks

- `scripts/gen_isa_tables.py` reads `third_party/asmjit/db/isa_x86.json` / `isa_aarch64.json` and generates `src/x86_64/isa.zig` and `src/aarch64/isa.zig`: per implemented instruction, the allowed forms (x86: opcode, /digit, immediate size, REX.W; AArch64: mask/value, register-31 meaning, immediate width/scale) and the required CPU features. `A64_OP_OVERRIDE` corrects two DB bugs (`cbz Xn`, `ret Xn`).
- With `validate`, `encode()` matches the emitted bytes against the forms; on mismatch the bytes are rolled back and `error.EncodingMismatch` is returned.
- `Options.cpu_check`: `.none` (default), `.target` (`target_features` resolved at comptime; an instruction needing a missing feature is a compile error), `.host` (`cpu.host()` via CPUID+XGETBV on x86-64, `sysctlbyname hw.optional.arm.FEAT_*` on macOS arm64; `error.UnsupportedCpuFeature`).
- `CodeBuffer.finalize` always runs a check pass before patching: unbound referenced labels (`UnboundLabel`, list via `unresolvedLabels`), rel8/rel32/imm19/imm26 range (`DisplacementOutOfRange`), size > `maxInt(i32)` (`CodeTooLarge`, also from `grow`). On error nothing is patched. `bind` rejects unknown ids (`InvalidLabel`) and double binding (`LabelAlreadyBound`); branches always check label validity.

## Generated GP encoder (`src/x86_64/gp.zig`)

- The table holds forms with operand kinds (`r8..r64`, `m8..m64`, `m`, immediate kinds `i8/s8/u8/i16/u16/i32/s32/u32/i64`, fixed `al/ax/eax/rax/cl/dx/1`). Each form also has prefixes, REX.W, opcode bytes, `+r`, ModRM `/r` or `/digit`, immediate size, which operands go to ModRM.reg/rm/opcode, and CPU features.
- `gp.emit` matches every form of the comptime-known mnemonic, encodes each match into a 16-byte scratch and keeps the shortest. Immediates are normalized to the operand size, so `0xFFFFFFFF` on a 32-bit operand can use the imm8 form. 8-bit `spl/bpl/sil/dil` get an empty REX.
- RIP-relative is ModRM mod=00 rm=101 + disp32. With a label, a `rel32` fixup is added with `base` = end of instruction, so a trailing immediate is handled correctly.
- This path is separate from the hand-written hot-path emitters (whose bytes and benchmarks are unchanged). It is meant for coverage; the hot path stays specialized.

## Generated vector encoder (`src/x86_64/vec.zig`)

- Covers every non-GP x86 form of LLVM's X86 description (`vec_table.zig`): SSE to SSE4.2, AVX/AVX2/FMA/F16C, AVX-512 (all subsets), AVX10.2, MMX/3DNow!, x87, mask operations, AMX, crypto and system instructions. See [llvm-tables.md](llvm-tables.md).
- Implements legacy, VEX, XOP and EVEX encodings, including opmasks (`{k}`, `{z}`), embedded broadcast, `{er}` rounding, `{sae}`, compressed disp8*N and VSIB.
- Form selection follows AsmJit: the first matching legacy or VEX form wins; EVEX is used when the operands need it (zmm, registers 16..31, opmask, broadcast, rounding or SAE) or when `.evex = true` is set.
- Entry points: `Assembler.vinst(mnemonic, operands, extra)` (hooks, validation and CPU checks) on `x86_64` and `x86`, or `vec.emit(&buf, ...)` on a raw `CodeBuffer`.
