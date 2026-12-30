//! pyrlyn-jit — a machine code generator in the spirit of AsmJit.
//! Each target is a separate module compiled in only if enabled via `-Dtargets=`.
const opts = @import("pyrlyn_jit_options");

/// C ABI implementation, instantiated by the library export root.
pub const c_api = @import("c_api.zig");

pub const CodeBuffer = @import("core/code_buffer.zig").CodeBuffer;
/// Code owned by a foreign JIT (LLVM ORC) that a `CodeBuffer` can stand for.
pub const ForeignCode = @import("core/code_buffer.zig").Foreign;
pub const Label = @import("core/code_buffer.zig").Label;
pub const Arch = @import("core/arch.zig").Arch;
pub const Environment = @import("core/arch.zig").Environment;
/// Safety layer: `Options`, hook helpers (`CountingHooks`, `LogHooks`, `CallbackHooks`).
pub const safety = @import("core/safety.zig");
/// Build-time options (`validate`, `hooks`, enabled backends).
pub const build_options = opts;
/// Arch-agnostic linear-scan register allocator (vregs -> physical registers / spill slots).
pub const regalloc = @import("core/regalloc.zig");
/// GP/FP register classes for the compilers (separate allocation runs per class).
pub const reg_classes = @import("core/reg_classes.zig");
/// Compiler IR: text parser, verifier, printer, reference interpreter.
pub const ir = @import("core/ir.zig");
/// IR optimizer: SSA scalar passes, runtime inlining, profiling, loop vectorization.
pub const opt = @import("core/opt/opt.zig");
/// Tiered JIT engine: stable entry points, profiled tier-0 code, tier-up with runtime inlining.
pub const engine = @import("core/engine.zig");
/// Optional LLVM C API backend for integer IR (JIT and LLVM Interpreter).
pub const llvm = @import("core/llvm.zig");
/// Host codegen through LLVM ORC (`-Dcodegen-backend=llvm_orc`): `supports`, `tryCompile`, `diagnostic`.
pub const llvm_host = @import("core/llvm_host_compile.zig");
pub const JitRuntime = @import("core/jit_runtime.zig");
/// Relocatable object files (ELF64, Mach-O 64) from compiled IR and data: `object.Module`.
pub const object = @import("core/object.zig");
/// Shared executable memory: one mapping, functions appended (AsmJit JitAllocator-like).
pub const JitPool = @import("core/jit_pool.zig");
/// Code and data in one mapping, side by side, for loaders that link objects in memory.
pub const JitImage = @import("core/jit_image.zig");

/// `pyrlyn_jit.x86_64.Assembler`, `.Gp`, `.ptr`, ... (void if disabled at build time)
pub const x86_64 = if (opts.x86_64) @import("x86_64/assembler.zig") else void;
/// `pyrlyn_jit.x86_64_builder.Builder`: node-list layer over the x86-64 Assembler (void if disabled).
pub const x86_64_builder = if (opts.x86_64) @import("x86_64/builder.zig") else void;
/// `pyrlyn_jit.x86_64_compiler.compile`: IR -> regalloc -> Builder -> machine code (void if disabled).
pub const x86_64_compiler = if (opts.x86_64) @import("x86_64/compiler.zig") else void;
/// `pyrlyn_jit.x86.Assembler`: 32-bit x86 (part of the x86_64 backend's encoder; void if disabled).
pub const x86 = if (opts.x86_64) @import("x86/assembler.zig") else void;
/// `pyrlyn_jit.x86_builder.Builder`: node-list layer over the x86 (32-bit) Assembler.
pub const x86_builder = if (opts.x86_64) @import("x86/builder.zig") else void;
/// `pyrlyn_jit.x86_compiler.compile`: IR -> regalloc -> x86 (32-bit) Builder -> machine code.
pub const x86_compiler = if (opts.x86_64) @import("x86/compiler.zig") else void;
/// `pyrlyn_jit.riscv.Assembler` (RV64) / `Assembler32` (RV32) (always compiled; no host dependency).
pub const riscv = @import("riscv/assembler.zig");
/// `pyrlyn_jit.riscv_compiler`: IR -> RV64 machine code (always compiled; no host dependency).
pub const riscv_compiler = @import("riscv/compiler.zig");
/// `pyrlyn_jit.riscv_builder.Builder`: node-list layer over the RISC-V Assembler.
pub const riscv_builder = @import("riscv/builder.zig");
/// `pyrlyn_jit.aarch64.Assembler`, `.X`, ... (void if disabled at build time)
pub const aarch64 = if (opts.aarch64) @import("aarch64/assembler.zig") else void;
/// `pyrlyn_jit.aarch64_compiler.compile`: IR -> regalloc -> AArch64 machine code (void if disabled).
pub const aarch64_compiler = if (opts.aarch64) @import("aarch64/compiler.zig") else void;
/// `pyrlyn_jit.builder.BuilderT(Instr)`: arch-independent node list shared by the builders.
pub const builder = @import("core/builder.zig");
/// `pyrlyn_jit.aarch64_builder.Builder`: node-list layer over the AArch64 Assembler (void if disabled).
pub const aarch64_builder = if (opts.aarch64) @import("aarch64/builder.zig") else void;

test {
    _ = @import("core/code_buffer.zig");
    _ = @import("core/regalloc.zig");
    _ = @import("core/copyprop.zig");
    _ = @import("core/jit_pool.zig");
    _ = @import("core/jit_image.zig");
    _ = @import("core/reg_classes.zig");
    _ = @import("fp_tests.zig");
    _ = @import("code_size_tests.zig");
    _ = @import("core/ir.zig");
    _ = @import("core/object.zig");
    _ = @import("object_tests.zig");
    _ = @import("core/abi.zig");
    _ = @import("core/unwind.zig");
    _ = @import("abi_tests.zig");
    _ = @import("core/opt/opt.zig");
    _ = @import("opt_tests.zig");
    _ = @import("rev_codegen_tests.zig");
    _ = @import("scalar_review_tests.zig");
    _ = @import("vec_native_tests.zig");
    _ = @import("core/engine.zig");
    if (opts.aarch64) _ = @import("a64_codegen_tests.zig");
    if (opts.x86_64) _ = @import("x64_codegen_tests.zig");
    if (opts.x86_64 and opts.aarch64) _ = @import("wide_ops_tests.zig");
    if (opts.x86_64 and opts.aarch64) _ = @import("vector_ops_tests.zig");
    _ = @import("fault_site_tests.zig");
    if (opts.x86_64 and opts.aarch64) _ = @import("jump_table_tests.zig");
    if (opts.x86_64 and opts.aarch64) _ = @import("short_code_tests.zig");
    _ = @import("tests.zig");
    _ = @import("enc_tests.zig");
    _ = @import("gp_tests.zig");
    _ = @import("simd_tests.zig");
    if (opts.x86_64) _ = @import("imm30_tests.zig");
    if (opts.x86_64) _ = @import("cpu_feature_tests.zig");
    _ = @import("avx512_tests.zig");
    _ = @import("vec_table_tests.zig");
    _ = @import("a64_sve_tests.zig");
    _ = @import("a64_sve_extra_tests.zig");
    _ = @import("a64_table_tests.zig");
    if (opts.asmjit_tests) _ = @import("asmjit_x64_tests.zig");
    if (opts.asmjit_tests) _ = @import("asmjit_x86_tests.zig");
    if (opts.asmjit_tests) _ = @import("asmjit_a64_tests.zig");
    if (opts.gp_fuzz) _ = @import("gp_fuzz.zig");
    _ = @import("fuzz.zig");
    if (opts.x86_64) _ = x86_64;
    if (opts.x86_64) _ = x86_64_builder;
    if (opts.x86_64) _ = x86_compiler;
    if (opts.aarch64) _ = aarch64_compiler;
    _ = builder;
    if (opts.aarch64) _ = aarch64_builder;
    if (opts.x86_64) _ = x86_64_compiler;
    if (opts.x86_64) _ = x86;
    if (opts.x86_64) _ = x86_builder;
    _ = riscv;
    _ = riscv_compiler;
    _ = riscv_builder;
    _ = @import("riscv_tests.zig");
    if (opts.aarch64) _ = aarch64;
}
