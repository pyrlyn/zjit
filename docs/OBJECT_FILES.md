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
- Code with relocations cannot be loaded by `JitRuntime` / `JitPool` (`error.UnresolvedRelocations`).

## Object-code IR (`src/core/ir.zig`)

| Text | Meaning |
|---|---|
| `func f 3 f64 i64 f32 -> f64` | typed signature: parameter types and result type (default: all i64) |
| `slot 24 8` (before the first block) | frame slot of 24 bytes, 8-aligned (alignment up to 16, 16 MiB per function) |
| `v1 = slot 0` | address of frame slot 0 |
| `v2 = addr @sym 8` / `v2 = addr.direct @sym` | address of a symbol plus an addend: through the GOT, or PC-relative for a symbol defined in the same image |
| `v3 = call @puts v1` / `v3 = call.f64 @half v2` | call a symbol; the result type is `i64` or the suffix; float arguments go in FP registers |
| `v4 = load.u8/s8/u16/s16/u32/s32 v1 0` | narrow load, zero- or sign-extended to 64 bits |
| `store.i8/i16/i32 v1 0 v4` | narrow store of the low bits |

- Typed signatures and typed calls (a float argument or result) use registers only: up to 8 GP
  and 8 FP arguments, counted separately (`error.TooManyParams` / `TooManyArgs` beyond). SysV
  and AAPCS64 (Apple arm64 included); on Win64 a typed float signature or call is
  `error.UnsupportedType`. For a typed call `al` holds the number of vector registers used
  (SysV variadic calls).
- `Func.needsObject()` is true when a function uses any of the above. The optimizer leaves such
  functions unchanged, the interpreter runs slots and narrow memory but returns
  `error.Unsupported` for `addr` and symbol or typed calls, and the x86 (32-bit) and RISC-V
  Compilers reject them (`error.UnsupportedType`).
- Functions with a typed signature may also pass floats to calls at an absolute address
  (JIT code calling host functions).

## Testing

- `src/object_tests.zig`: typed signatures and calls, slots and narrow memory executed on the
  host JIT (also under Rosetta: `zig build test-core -Dtarget=x86_64-macos -Dtest-filter=object`),
  the text round-trip, every target compiled into a module.
- `src/core/object.zig`: ELF and Mach-O layout checks (headers, section bounds, symbol order,
  implicit addends), refused definitions and relocations.
- `zig build test-objects` (part of `zig build test` on native, non-Windows builds):
  `tests/objects/gen.zig` writes an object per target (ELF x86-64, ELF AArch64, and on macOS
  hosts Mach-O arm64 and x86-64), Zig's linker links each with `tests/objects/main.c` (an
  imported `puts`, GOT and direct addresses, a direct call, float arguments and results, a
  frame slot, `.rodata`, `.data`, `.data.rel.ro` and `.bss`), and the host's executable runs
  and checks its output. The objects are installed to `zig-out/objects/` for inspection:

```sh
llvm-readobj --sections --relocs --symbols zig-out/objects/elf-x86_64.o
llvm-objdump -d -r zig-out/objects/macho-aarch64.o
clang -arch x86_64 -o t tests/objects/main.c zig-out/objects/macho-x86_64.o && ./t  # Apple ld
```

## Limitations

- No debug information (DWARF), no unwind tables (`.eh_frame` / compact unwind): debuggers
  show no source lines, and C++/Rust unwinding cannot pass through these functions.
- No COFF (Windows) objects; the x86-64 Compiler follows the host's calling-convention family,
  so `addFunc` for x86-64 is refused on Windows hosts.
- No stack-passed arguments in typed signatures or calls, no aggregates passed by value (pass
  pointers to slots), no 128-bit integers, no indirect calls through a register, no TLS, no
  COMDAT/sections per function.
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
