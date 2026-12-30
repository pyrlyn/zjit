---
title: Object files and object-code IR
tags:
  - zjit
  - reference
---

# Object files and object-code IR

The IR Compilers (x86-64, AArch64) can produce relocatable object files for a system linker,
not only code for the JIT. This is what an ahead-of-time code generator (for example a debug
backend of a compiler) needs: named functions calling each other and imported functions,
addresses of data, frame memory, narrow memory accesses and a C ABI with floats.

## Object files (`src/core/object.zig`)

```zig
const object = pyrlyn_jit.object;
var m = object.Module.init(gpa, .{ .format = .elf, .arch = .x86_64 }); // or .macho / .aarch64
defer m.deinit();
var f = try pyrlyn_jit.ir.parse(gpa, src);
defer f.deinit();
try m.addFunc(gpa, &f, try m.symbol("answer"), .global);           // compile + define
try m.addData(try m.symbol("msg"), .local, .rodata, "hi\x00", 1, &.{});
try m.addData(try m.symbol("ptrs"), .global, .relro, &zeros16, 8, &.{.{ .at = 0, .sym = msg }});
try m.addBss(try m.symbol("counter"), .global, 8, 8);
const bytes = try m.write(gpa); // the .o file
```

| | ELF64 (`ET_REL`) | Mach-O 64 (`MH_OBJECT`) |
|---|---|---|
| Architectures | x86-64, AArch64 | x86-64, arm64 |
| Sections | `.text`, `.rodata`, `.data.rel.ro`, `.data`, `.bss`, `.rela.*`, `.symtab`, `.strtab`, `.shstrtab`, `.note.GNU-stack` | `__TEXT,__text`, `__TEXT,__const`, `__DATA,__const`, `__DATA,__data`, `__DATA,__bss`; `LC_SEGMENT_64`, `LC_BUILD_VERSION` (macOS 11.0), `LC_SYMTAB`, `LC_DYSYMTAB` |
| Calls | `R_X86_64_PLT32`, `R_AARCH64_CALL26` | `X86_64_RELOC_BRANCH`, `ARM64_RELOC_BRANCH26` |
| Address via GOT | `R_X86_64_GOTPCREL`, `R_AARCH64_ADR_GOT_PAGE` + `LD64_GOT_LO12_NC` | `X86_64_RELOC_GOT_LOAD`, `ARM64_RELOC_GOT_LOAD_PAGE21` + `PAGEOFF12` |
| Direct address | `R_X86_64_PC32`, `ADR_PREL_PG_HI21` + `ADD_ABS_LO12_NC` | `X86_64_RELOC_SIGNED`, `ARM64_RELOC_PAGE21` + `PAGEOFF12` |
| Data addresses | `R_X86_64_64`, `R_AARCH64_ABS64` (explicit addends) | `*_RELOC_UNSIGNED` (implicit addends) |
| Unwind tables | `.eh_frame` (CIE + FDE per function, `R_X86_64_PC32` / `R_AARCH64_PREL32`), `.gcc_except_table` | `__LD,__compact_unwind` (one entry per function), `__TEXT,__gcc_except_tab` |
| Thread-locals (`addTls`, `tlsaddr`) | `.tdata`, `STT_TLS` symbols; x86-64 general dynamic (`R_X86_64_TLSGD` + `call __tls_get_addr@PLT`), AArch64 TLS descriptors (`R_AARCH64_TLSDESC_*`) | `__thread_data` + `__thread_vars` descriptors (`__tlv_bootstrap`); `X86_64_RELOC_TLV`, `ARM64_RELOC_TLVP_LOAD_PAGE21/PAGEOFF12` |
| Initializers (`addData` into `.init_array`) | `.init_array` (`SHT_INIT_ARRAY`), `R_*_64` per entry | `__DATA,__mod_init_func` (`S_MOD_INIT_FUNC_POINTERS`), `*_RELOC_UNSIGNED` per entry |
| Line tables | `.debug_abbrev`, `.debug_info`, `.debug_ranges`, `.debug_line` (DWARF 4; `R_*_ABS64` addresses, `R_*_ABS32` section offsets) | `__DWARF,__debug_*` (section-relative `*_RELOC_UNSIGNED` addresses, read by dsymutil) |

- Symbols: `Module.symbol(name)` creates or finds a symbol; it stays undefined (imported) until
  `addFunc` / `addCode` / `addData` / `addBss` defines it, `local`, `global` or `weak`
  (`STB_WEAK` / `N_WEAK_DEF`); `Module.hide(sym)` gives a defined non-local symbol hidden
  visibility (`STV_HIDDEN` / `N_PEXT`). Mach-O names get
  the C `_` prefix in the writer. Symbol tables are ordered locals, defined globals, undefined
  (each by name). A second definition is `error.DuplicateSymbol`.
- `addFunc` compiles with the Compiler of the module's architecture and maps the function's
  symbols (`ir.Func.symbols`) to module symbols by name. Calls to absolute addresses are
  refused (`error.AbsoluteCall`). `addCode` takes already compiled bytes and their
  `code_buffer.Reloc`s.
- Unwind tables (`src/core/unwind.zig`): every `addFunc` function gets one, so C++ and Rust
  exceptions pass through compiled code. ELF: DWARF call frame instructions for the body (the
  prolog is described instruction by instruction; epilogs are not, which is enough for
  synchronous unwinding from calls), one CIE per personality (`zR` without, `zPLR` with: the
  personality pointer goes through a weak hidden `DW.ref.<personality>` word, all pointers
  are `DW_EH_PE_pcrel | sdata4`). Mach-O: compact unwind encodings (arm64 `FRAME` with the
  canonical x19/x20 ... x27/x28 pairs below the frame record, `FRAMELESS` for leaves; x86-64
  `RBP_FRAME`, `STACK_IMMD` for leaves) with the personality and LSDA pointers; the linker
  builds `__unwind_info`. A function with a personality also gets an LSDA: one call-site
  record per call (landing pad or none; `uleb128` offsets from the function start), the
  catch-all action and a null type entry for `landingpad.catch` pads. To keep the encodings
  exact the compilers lay frames out for them in object mode: the AArch64 Compiler saves
  whole register pairs for Mach-O, the x86-64 Compiler gives every function that calls or
  saves registers an rbp frame.
- Thread-local variables: `addTls(sym, binding, bytes, align, relocs)` defines one with its
  initial value (zero-initialized ones are written out too: no `.tbss` / `__thread_bss`). On
  Mach-O the variable's symbol is its TLV descriptor and the value is the local
  `<sym>$tlv$init`. `v = tlsaddr @sym` gives the address of the calling thread's copy of
  `sym`, defined here or in another object (C's `_Thread_local`, Rust's `#[thread_local]`):
  Mach-O calls the descriptor's thunk, ELF x86-64 `__tls_get_addr` (the 16-byte sequence
  linkers relax), ELF AArch64 the TLS descriptor plus `tpidr_el0`. Every sequence is a call,
  and the register allocator treats `tlsaddr` as one.
- Line tables (when a function has `loc` positions): one compile unit per object
  (`Module.debug`: name, compilation directory, `DW_LANG_*` language; producer `zjit`) with a
  `DW_TAG_subprogram` (name, `low_pc`, size) per function with positions, its ranges in
  `.debug_ranges`, and one line program sequence per function (standard opcodes, one row per
  position at the offset of the first instruction of its op, file numbers in order of first
  use). Positions are lines with an optional column: no variables or types, no inlining.
  Debuggers (lldb, gdb) and symbolizers (`atos`, `llvm-symbolizer`) map addresses to lines;
  on macOS run `dsymutil` on the linked image (Apple ld leaves DWARF in the objects).
- Code with relocations cannot be loaded by `JitRuntime` / `JitPool` (`error.UnresolvedRelocations`).

## Object-code IR (`src/core/ir.zig`)

| Text | Meaning |
|---|---|
| `func f 3 f64 i64 f32 -> f64` | typed signature: parameter types and result type (default: all i64) |
| `slot 24 8` (before the first block) | frame slot of 24 bytes, 8-aligned (alignment up to 16, 16 MiB per function) |
| `v1 = slot 0` | address of frame slot 0 |
| `v2 = addr @sym 8` / `v2 = addr.direct @sym` | address of a symbol plus an addend: through the GOT, or PC-relative for a symbol defined in the same image |
| `func f 2 i64.s8 i64.u16` / `v3 = call @f v1.s8 v2.u16` | opt-in narrow GP argument ABI (Apple AArch64); vregs remain i64, signed/unsigned widths select extension and natural stack placement |
| `v3 = call @puts v1` / `v3 = call.f64 @half v2` | call a symbol; the result type is `i64` or the suffix; float arguments go in FP registers |
| `v3 = call *v5 v1` / `v3 = call.f64 *v5 v2` | indirect call of the address in `v5` (it counts toward the 16 operands of a call) |
| `v3, v4 = call.i64.f64 @f v1` | two-register (pair) result, the first in `v3` (of the first type), the second in `v4` |
| `v3 = call @f sret v6 v1` | `v6` is the indirect-result address: x8 on AArch64, the first GP argument on x86-64 |
| `func f 2 i64 i64 -> i64 f64` + `ret2 v4 v5` | function returning a pair |
| `func f 3 i64 i64 f64 sret` | `v0` is the indirect-result address (it arrives in x8 on AArch64; on x86-64 in rdi, and the function returns it: `ret v0`) |
| `personality @__gxx_personality_v0` (before the first block) | the personality routine of the function's landing pads |
| `v3 = call @f v1 unwind pad` | a call whose exceptions land in block `pad` (any call form) |
| `v5 = landingpad` / `v5 = landingpad.catch` | first op of a landing pad: the exception object (x0 / rax); `.catch` catches everything, otherwise a cleanup (resume with `call @_Unwind_Resume v5`) |
| `loc "src/lib.rs" 42 [7]` (in a block) | source position of the next op (and the ops after it), line and optional column (0 or none: no column): DWARF line tables |
| `v2 = tlsaddr @x` | address of the calling thread's copy of thread-local `x` (`addTls`, or defined elsewhere) |
| `v4 = load.u8/s8/u16/s16/u32/s32 v1 0` | narrow load, zero- or sign-extended to 64 bits |
| `store.i8/i16/i32 v1 0 v4` | narrow store of the low bits |
| `v4 = load.u32 v1 0 volatile` / `store v1 8 v4 volatile` | a volatile access, of any load or store form: it happens exactly once, in program order, as one access of its width; the optimizer leaves a function with one as written (object code) |
| `v4 = load.u32 v1 0 site 7` / `storex v1 v2 0 v4 site 8` | an access that may fault, of any `load`, `store`, `loadx` or `storex` form: like a volatile one, and `CodeBuffer.sites` pairs the number (not 0) with the offset of the one instruction that makes the access, so a signal handler can tell which access faulted (JIT code; the native x86-64 and AArch64 compilers) |
| `brtable v1 a b c` | goes to label number `v1` (its low 32 bits, unsigned), or to the last label past the end; the labels have no block parameters. The table is in the code, right after the jump (the native x86-64 and AArch64 compilers) |

- Typed signatures and typed calls (a float argument or result, or one of the call extensions
  above) are placed by `src/core/abi.zig`: GP and FP argument registers counted separately (6
  GP + 8 FP on SysV, 8 + 8 on AAPCS64), the rest on the stack in order (8-byte slots; on Apple
  arm64 a stack argument takes its natural size and alignment, so an `f32` takes 4 bytes; the
  AArch64 Compiler follows Apple's rules for the host on macOS and for Mach-O modules). On Win64
  a typed signature or call is `error.UnsupportedType`. For a typed call `al` holds the number
  of vector registers used (SysV variadic calls).
- Optional `ir.ArgAbi` metadata (`Func.param_abi`, `Op.call.arg_abi`) is additive: empty
  preserves existing signatures/calls and `abi.place` exactly. For Apple AArch64, `.s8`, `.u8`,
  `.s16`, `.u16`, `.s32`, `.u32` on i64 argument types or call operands describe narrow GP
  argument widths, not new vreg types. The caller truncates/extends register arguments and stores
  exactly the width of stack arguments; the callee extends them to i64. Stack offsets use the
  natural width and alignment. Metadata is indexed by call `params()` (excluding the indirect
  target) and includes an indirect-result pointer only with default width. Other compiled targets
  reject opt-in narrow metadata; the interpreter also refuses it rather than assuming legacy ABI.
  The old text syntax, public C ABI, `abi.place` and default fields remain unchanged.
- Pair results take the first two result registers of their classes: `x0`/`x1` or `d0`/`d1`,
  `rax`/`rdx` or `xmm0`/`xmm1`; a mixed pair returns in the first register of each class
  (`x0` and `d0`, `rax` and `xmm0`). That is LLVM's lowering of a two-element struct return
  (what rustc's scalar pairs use) and the C rule for a 16-byte struct of two integers or two
  doubles; a C `struct { long; double; }` matches on SysV but not on AArch64 (C returns it in
  `x0`/`x1`).
- Indirect calls take the callee from a register (x17 on AArch64, r11 on x86-64), loaded
  after the stack arguments; an indirect-result address goes to x8 last, so AArch64 slot
  accesses that would need x8 go through x16 there.
- `Func.needsObject()` is true when a function uses any of the above. The optimizer leaves such
  functions unchanged, the interpreter runs slots and narrow memory but returns
  `error.Unsupported` for `addr` and symbol or typed calls, and the x86 (32-bit) and RISC-V
  Compilers reject them (`error.UnsupportedType`).
- Landing pads are entered by the unwinder only: `verify` requires a personality, the
  `landingpad` first in a parameterless block that is no branch target and not the entry
  (`error.BadPad`), and `Func.checkPads` (run by `addFunc`) that no vreg is live into a pad
  (`error.PadLiveIn`): the unwinder restores the frame and the callee-saved registers, nothing
  else, so values a pad needs go through frame slots. The x86-64 pad first resets rsp from
  rbp (a call may have pushed arguments).
- Functions with a typed signature may also pass floats to calls at an absolute address
  (JIT code calling host functions).

## Testing

- `src/object_tests.zig`: typed signatures and calls, slots and narrow memory executed on the
  host JIT (also under Rosetta: `zig build test-core -Dtarget=x86_64-macos -frosetta
  -Dtest-filter=object`), the text round-trip, every target compiled into a module.
- `src/abi_tests.zig`: indirect calls, pair results and returns, indirect results and stack
  arguments (both classes, `f32` packing on Apple) against C-ABI Zig functions on the host JIT,
  with all registers and with two GP and two FP registers (everything spilled).
- `src/core/object.zig`: ELF and Mach-O layout checks (headers, section bounds, symbol order,
  implicit addends), refused definitions and relocations, `.eh_frame` / LSDA / compact unwind
  contents. `src/core/unwind.zig`: CFI, compact encodings and LSDA bytes.
- `zig build test-objects` (part of `zig build test` on native, non-Windows builds):
  `tests/objects/gen.zig` writes an object per target (ELF x86-64, ELF AArch64, and on macOS
  hosts Mach-O arm64 and x86-64), Zig's linker links each with `tests/objects/main.c` (an
  imported `puts`, GOT and direct addresses, a direct call, float arguments and results, a
  frame slot, `.rodata`, `.data`, `.data.rel.ro` and `.bss`, a pair result and return, an
  indirect call, an indirect result and a stack argument) and `tests/objects/unwind.cpp`
  (C++ exceptions thrown through compiled functions: a cleanup pad that resumes, a catch-all
  pad, a call without a pad in a function with a personality, callee-saved registers of an
  optimized C++ caller restored through a compiled frame), and the host's executable runs
  and checks its output. The objects are installed to `zig-out/objects/` for inspection:

```sh
llvm-readobj --sections --relocs --symbols zig-out/objects/elf-x86_64.o
llvm-dwarfdump --verify --debug-line zig-out/objects/elf-aarch64.o  # `half` has positions
llvm-objdump -d -r zig-out/objects/macho-aarch64.o
clang -arch x86_64 -o t tests/objects/main.c zig-out/objects/macho-x86_64.o && ./t  # Apple ld
```

## Limitations

- Debug information is line tables only (no variables, types or inlined frames).
- Unwind tables describe function bodies, not epilogs (no asynchronous unwinding, e.g. from
  a signal handler in an epilog); Mach-O functions always use compact unwind (no
  `__eh_frame` fallback).
- No COFF (Windows) objects; the x86-64 Compiler follows the host's calling-convention family,
  so `addFunc` for x86-64 is refused on Windows hosts.
- No aggregates passed by value (pass pointers to slots, or use pairs and `sret`), no 128-bit
  integers (producers split them into 64-bit halves and call compiler-rt, whose `__udivti3`
  and friends return pairs), no COMDAT/sections per function. Thread-locals use the
  dynamic models only (no initial-exec or local-exec sequences, which linkers may relax to
  anyway); no emulated TLS.
- No `udiv`/`urem`/integer compare-to-value ops in the IR; producers emulate them with
  branches.

## Using zjit as a Zig package

The repository has a `build.zig.zon`, so another Zig project can depend on it and import the
`pyrlyn_jit` module:

```zig
// build.zig.zon: .dependencies = .{ .zjit = .{ .url = "git+https://github.com/pyrlyn/zjit#<commit>", .hash = "..." } }
const zjit = b.dependency("zjit", .{ .target = target, .optimize = optimize, .bc2jit = false });
exe.root_module.addImport("pyrlyn_jit", zjit.module("pyrlyn_jit"));
```
