# API

Zig names are members of the `pyrlyn_jit` module (`const pjit = @import("pyrlyn_jit");`). This page
covers the hand-written assemblers and the runtime; the other layers have their own pages:
IR optimizer and engine ([OPTIMIZER.md](OPTIMIZER.md)), object files ([OBJECT_FILES.md](OBJECT_FILES.md)),
safety layer ([SAFETY.md](SAFETY.md)), bytecode ([bc2jit/README.md](../bc2jit/README.md)), C ABI
([c-api.md](c-api.md)).

## Core
| Item | What it does |
|---|---|
| `CodeBuffer.init(gpa)` / `deinit()` | growable code buffer with labels and fixups |
| `cb.reset()` | drop code and labels, keep capacity (cheap reuse) |
| `cb.finalize()` | patch forward branches; returns `error.UnboundLabel` / `DisplacementOutOfRange` |
| `cb.code()` | the emitted bytes |
| `a.newLabel()`, `a.bind(label)` | labels; backward branches resolve at once, forward ones in `finalize` |
| `JitRuntime.add(&cb)` | acquire an exclusive executable mapping (W^X; `MAP_JIT` on Apple arm64), `.ptr(T)`, `.release()`; up to 128 KiB of released pages cached |
| `JitRuntime.addDual(&cb)` | dual RW/RX mapping (macOS, Linux): `f.rw`, `f.rx`, `f.write(offset, bytes)`; see [LIMITATIONS.md](LIMITATIONS.md) |
| `JitPool.Pool.init(gpa, .{})`, `pool.add(&cb)`, `pool.release(f)` | many functions in shared executable chunks (not thread-safe) |
| `JitRuntime.trimCache()` | release idle cached mappings, returns bytes unmapped; live functions unaffected, best effort under contention |

## x86-64 (`pjit.x86_64`)
Registers `Gp` (`.rax`..`.r15`), memory `ptr(base, disp)`, `ptrIdx(base, index, scale, disp)`,
or `Mem{ .index = .rcx, .scale = .x8, .disp = 16 }` (no base). The hand-written emitters below use
64-bit operands; `inst` and `vinst` (after the table) cover all operand sizes and vector forms.

| Method | Instruction |
|---|---|
| `movRR`, `movRM`, `movMR`, `movMI` | `mov r,r` / `r,[m]` / `[m],r` / `qword [m],imm32` |
| `movRI(r, i64)` | shortest form: `mov r32,imm32` (5–6 B), `mov r/m64,imm32` (7 B), `movabs` (10 B) |
| `movabs(r, u64)` | always 10 B (patchable constant) |
| `lea` | `lea r,[m]` |
| `aluRR/RM/MR/RI(op, ...)`, `addRR`, `addRI`, `subRR`, `subRI`, `cmpRR`, `cmpRI`, `xorRR` | `add or adc sbb and sub xor cmp`; imm8 / imm32 / accumulator short form |
| `testRR`, `imulRR`, `imulRM`, `imulRRI` | `test`, `imul` |
| `push`, `pop`, `ret`, `nop` | |
| `call(label)`, `callR(r)`, `callAbs(addr)`, `jmp(label)`, `jmpR(r)`, `jcc(cond, label)` | rel8 for near backward targets, else rel32 |
| `movzx`, `movsx`, `cmovcc`, `setcc`, `int3`, `alignNop`, `alignTrap` | extensions, conditional move and set, trap and alignment padding |
| `prolog(saved, locals)`, `epilog(saved, adj)`, `CallConv.sysv/.win64/.host`, `cc.stackArg(i)` | rbp frame and calling-convention helpers |

Generated paths (`x86_64/gp.zig`, `x86_64/vec.zig`):

```zig
const gp = pjit.x86_64.gp;
const vec = pjit.x86_64.vec;
try a.inst(.movzx, .{ gp.r32(.rax), gp.byte(pjit.x86_64.ptr(.rdi, 0)) });          // any GP form
try a.vinst(.vaddps, .{ vec.zmm(1), vec.zmm(2), vec.zmm(3) }, .{ .k = 1, .z = true }); // SSE..AVX-512, AVX10
```

32-bit x86 has the same typed API in `pjit.x86` (`src/x86/assembler.zig`), RISC-V in `pjit.riscv`
(`Assembler` for RV64, `Assembler32` for RV32).

## AArch64 (`pjit.aarch64`)
Registers `X` (`.x0`..`.x30`, `.zr_sp` = register 31, SP or XZR depending on the instruction).

| Method | Instruction |
|---|---|
| `movz`, `movk`, `movImm(rd, u64)` | 16-bit moves; `movImm` = movz + movk for non-zero halves |
| `mov`, `add`, `sub`, `mul`, `cmp` | register forms |
| `addImm`, `subImm`, `cmpImm` | 12-bit immediate forms (SP allowed) |
| `ldr`, `str` | `[xn, #off]`, `off` multiple of 8, < 32768 |
| `madd`, `msub`, `mneg`, `neg`, `smulh`, `umulh`, `sdiv`, `udiv` | multiply-add family and division |
| `and_`, `orr`, `eor`, `lslImm`, `lsrImm`, `asrImm`, `csel`, `cset` | logic, immediate shifts, conditional select |
| `b`, `bl`, `bcond`, `cbz`, `cbnz`, `blr`, `ret`, `udf`, `word(u32)` | branches; `udf` traps; `word` emits a raw instruction |
| `prolog(saved, locals)`, `epilog(saved, n)`, `alignNop`, `alignTrap` | frame and padding |

Everything else (base, NEON, SVE and SME forms) is table-driven and reachable by mnemonic from the
C ABI (`pjit_a64_emit`, below); the Zig module does not export that encoder.

## IR and Compilers

```zig
var f = try pjit.ir.parse(gpa,
    \\func add 2
    \\e:
    \\  v2 = add v0 v1
    \\  ret v2
);
defer f.deinit();
var cb = pjit.CodeBuffer.init(gpa);
defer cb.deinit();
_ = try pjit.x86_64_compiler.compile(gpa, &f, &cb, .{}); // aarch64_compiler, x86_compiler, riscv_compiler likewise
try cb.finalize();
```

The IR text format is documented at the top of `src/core/ir.zig`. `pjit.opt.optimize` runs the
optimizer before compiling and `pjit.engine` tiers up hot functions ([OPTIMIZER.md](OPTIMIZER.md)).

## C / C++ / Rust (`include/pyrlyn_jit.h`)

A stable C ABI with a header-only C++ RAII wrapper (`include/pyrlyn_jit.hpp`). It is used from
Rust via plain `extern "C"`. Full reference: [docs/c-api.md](c-api.md).

```c
pjit_buffer *b; pjit_func *f;
pjit_buffer_new(&b);
pjit_a64_op ops[] = { pjit_a64_x(0), pjit_a64_x(0), pjit_a64_x(1) };
pjit_a64_emit(b, "add", ops, 3);          /* any mnemonic of the AArch64 table; errors are return codes */
pjit_a64_emit(b, "ret", NULL, 0);
pjit_finalize(b);
pjit_jit_add(b, &f);                      /* W^X executable copy */
long r = ((long (*)(long, long))pjit_func_ptr(f))(40, 2);
```

Examples for every language live in `examples/{c,cpp,rust,zig}`. Run them with `zig build examples`
(add `-Drust=true` for Rust). They also run as part of `zig build test`.

