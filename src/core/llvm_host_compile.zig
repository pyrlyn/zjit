//! Host codegen through LLVM ORC (build flag `-Dcodegen-backend=llvm_orc`, needs `-Dllvm-prefix`).
//!
//! The x86-64 and AArch64 `compile()` functions call `tryCompile` first when they target the
//! host. A function in the integer subset (`supports`) is translated to LLVM IR
//! (`llvm_ir_emit.zig`), optimized, and compiled by an ORC `LLJIT` (`llvm_orc_jit.zig`); the
//! result is machine code that LLVM owns. It is attached to the `CodeBuffer` as `foreign` code,
//! which `JitRuntime.add` turns into a callable `Function`. `tryCompile` returns false for
//! everything else, and the caller emits native code as before.
//!
//! The buffer then has no bytes (`code()` is empty): object files, raw code export and
//! `JitPool` need the native path (`Options.llvm = false`).
const std = @import("std");
const builtin = @import("builtin");
const ir = @import("ir.zig");
const api = @import("llvm.zig");
const CodeBuffer = @import("code_buffer.zig").CodeBuffer;
const options = @import("pyrlyn_jit_options");

/// True in builds with `-Dcodegen-backend=llvm_orc`.
pub const enabled = options.codegen_backend == .llvm_orc;

pub const Error = error{ OutOfMemory, LlvmFailed };

/// The pass pipeline run on every module before it is compiled.
pub const pipeline = "default<O2>";

/// Why the last `tryCompile` of this thread failed with `LlvmFailed`.
pub threadlocal var diagnostic: api.Diagnostic = .{};

/// True if `tryCompile` would take `f` (an LLVM-enabled build and the supported subset).
pub fn supports(f: *const ir.Func) bool {
    if (comptime !enabled) return false;
    return @import("llvm_ir_emit.zig").supports(f);
}

/// Compiles `f` with LLVM into `cb` (replacing its contents). False, and `cb` untouched, if the
/// backend is not built, `f` is outside the supported subset, or `host_arch` is not the arch of
/// this process (LLVM compiles for the host only).
pub fn tryCompile(gpa: std.mem.Allocator, f: *const ir.Func, cb: *CodeBuffer, host_arch: std.Target.Cpu.Arch) Error!bool {
    if (comptime !enabled) return false;
    if (host_arch != builtin.cpu.arch) return false;
    const emit = @import("llvm_ir_emit.zig");
    const orc = @import("llvm_orc_jit.zig");
    const c = @import("llvm_c");
    if (!emit.supports(f)) return false;
    diagnostic.len = 0;

    const g = try orc.get(&diagnostic);
    // LLVM 21+ dropped LLVMOrcThreadSafeContextGetContext: create the LLVMContext first and hand
    // it to a new ThreadSafeContext, which takes ownership of it.
    const ctx = c.LLVMContextCreate();
    const tsc = c.LLVMOrcCreateNewThreadSafeContextFromLLVMContext(ctx);
    defer c.LLVMOrcDisposeThreadSafeContext(tsc); // a module added to the JIT keeps its own reference

    var name_buf: [40]u8 = undefined;
    const name = orc.uniqueName(&name_buf);
    const module = emit.emit(gpa, ctx, f, name, g.triple, g.data_layout) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.InvalidIr, error.LlvmFailed => blk: {
            diagnostic.set("LLVM IR for the function did not verify");
            break :blk error.LlvmFailed;
        },
    };
    var owned = true;
    defer if (owned) c.LLVMDisposeModule(module);
    try orc.optimize(g, module, pipeline, &diagnostic);

    owned = false; // `add` consumes the module, also when it fails
    cb.setForeign(try orc.add(g, tsc, module, name, &diagnostic));
    return true;
}
