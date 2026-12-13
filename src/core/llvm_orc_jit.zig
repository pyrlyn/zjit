//! Process-wide LLVM ORC `LLJIT` for the host codegen backend (`llvm_host_compile.zig`). Needs
//! the LLVM C API (`-Dllvm-prefix`), so it is only imported by LLVM-enabled builds.
//!
//! One `LLJIT` is created on first use and kept for the life of the process. Every function is
//! added under its own resource tracker; the tracker is removed when the last reference to the
//! function's `ForeignCode` handle is dropped (`CodeBuffer.foreign`, `JitRuntime.Function`).
const std = @import("std");
const c = @import("llvm_c");
const api = @import("llvm.zig");
const Foreign = @import("code_buffer.zig").Foreign;

pub const Error = error{ OutOfMemory, LlvmFailed };

const Global = struct {
    jit: c.LLVMOrcLLJITRef,
    triple: [*:0]const u8,
    data_layout: [*:0]const u8,
    cpu: [*:0]u8,
    features: [*:0]u8,
};

var init_lock: std.atomic.Mutex = .unlocked;
/// Serializes adding, materializing and removing modules. Concurrent lookups that compile
/// different modules in LLVM 20's LLJIT corrupted the heap or lost definitions in stress tests
/// (`llvm_orc_tests.zig`, "concurrent compiles"); IR emission and optimization stay parallel.
var jit_lock: std.atomic.Mutex = .unlocked;

fn lock(m: *std.atomic.Mutex) void {
    while (!m.tryLock()) std.Thread.yield() catch std.atomic.spinLoopHint();
}
var global: ?Global = null;
var published = std.atomic.Value(bool).init(false);
var next_id = std.atomic.Value(u64).init(0);

fn failed(diag: *api.Diagnostic, err: c.LLVMErrorRef) error{LlvmFailed} {
    const msg = c.LLVMGetErrorMessage(err);
    defer c.LLVMDisposeErrorMessage(msg);
    diag.set(std.mem.span(msg));
    return error.LlvmFailed;
}

fn create(diag: *api.Diagnostic) Error!Global {
    if (c.LLVMInitializeNativeTarget() != 0 or c.LLVMInitializeNativeAsmPrinter() != 0) {
        diag.set("LLVM has no native target");
        return error.LlvmFailed;
    }
    var jtmb: c.LLVMOrcJITTargetMachineBuilderRef = null;
    if (c.LLVMOrcJITTargetMachineBuilderDetectHost(&jtmb)) |err| return failed(diag, err);
    const builder = c.LLVMOrcCreateLLJITBuilder();
    c.LLVMOrcLLJITBuilderSetJITTargetMachineBuilder(builder, jtmb); // takes `jtmb`
    var jit: c.LLVMOrcLLJITRef = null;
    if (c.LLVMOrcCreateLLJIT(&jit, builder)) |err| return failed(diag, err); // takes `builder`
    return .{
        .jit = jit,
        .triple = c.LLVMOrcLLJITGetTripleString(jit),
        .data_layout = c.LLVMOrcLLJITGetDataLayoutStr(jit),
        .cpu = c.LLVMGetHostCPUName(),
        .features = c.LLVMGetHostCPUFeatures(),
    };
}

/// The process-wide JIT, created on first use.
pub fn get(diag: *api.Diagnostic) Error!*const Global {
    if (published.load(.acquire)) return &global.?;
    lock(&init_lock);
    defer init_lock.unlock();
    if (global == null) global = try create(diag);
    published.store(true, .release);
    return &global.?;
}

/// Disposes the JIT. Only valid when every function it produced has been released and no other
/// thread uses the backend.
pub fn shutdown() void {
    lock(&init_lock);
    defer init_lock.unlock();
    const g = global orelse return;
    published.store(false, .release);
    global = null;
    if (c.LLVMOrcDisposeLLJIT(g.jit)) |err| c.LLVMConsumeError(err);
    c.LLVMDisposeMessage(g.cpu);
    c.LLVMDisposeMessage(g.features);
}

/// Runs the pass pipeline `pipeline` (e.g. "default<O2>") over `module` for the host CPU.
pub fn optimize(g: *const Global, module: c.LLVMModuleRef, pipeline: [*:0]const u8, diag: *api.Diagnostic) Error!void {
    var target: c.LLVMTargetRef = null;
    var msg: [*c]u8 = null;
    if (c.LLVMGetTargetFromTriple(g.triple, &target, &msg) != 0) {
        defer if (msg != null) c.LLVMDisposeMessage(msg);
        if (msg != null) diag.set(std.mem.span(msg));
        return error.LlvmFailed;
    }
    const tm = c.LLVMCreateTargetMachine(target, g.triple, g.cpu, g.features, c.LLVMCodeGenLevelDefault, c.LLVMRelocDefault, c.LLVMCodeModelJITDefault);
    if (tm == null) {
        diag.set("LLVM could not create a target machine for the host");
        return error.LlvmFailed;
    }
    defer c.LLVMDisposeTargetMachine(tm);
    const passes = c.LLVMCreatePassBuilderOptions();
    defer c.LLVMDisposePassBuilderOptions(passes);
    if (c.LLVMRunPasses(module, pipeline, tm, passes)) |err| return failed(diag, err);
}

/// A compiled function's resource tracker, shared by `CodeBuffer.foreign` and the functions
/// made from it.
const Handle = struct {
    refs: std.atomic.Value(usize),
    tracker: c.LLVMOrcResourceTrackerRef,
};

fn retain(handle: ?*anyopaque) void {
    const h: *Handle = @ptrCast(@alignCast(handle.?));
    _ = h.refs.fetchAdd(1, .monotonic);
}

fn release(handle: ?*anyopaque) void {
    const h: *Handle = @ptrCast(@alignCast(handle.?));
    if (h.refs.fetchSub(1, .acq_rel) != 1) return;
    lock(&jit_lock);
    if (c.LLVMOrcResourceTrackerRemove(h.tracker)) |err| c.LLVMConsumeError(err);
    c.LLVMOrcReleaseResourceTracker(h.tracker);
    jit_lock.unlock();
    std.heap.c_allocator.destroy(h);
}

const vtable: Foreign.VTable = .{ .retain = retain, .release = release };

/// A unique symbol name for the next function (valid until the next call on this thread).
pub fn uniqueName(buf: *[40]u8) [*:0]const u8 {
    return std.mem.printSentinel(buf, "pjit.fn.{d}", .{next_id.fetchAdd(1, .monotonic)}, 0) catch unreachable;
}

/// Compiles `module` (which defines `name`) and returns the function as `Foreign` code with one
/// reference. `module` (created in the context of `tsc`) is consumed whether or not this succeeds;
/// the caller keeps its reference to `tsc`.
pub fn add(g: *const Global, tsc: c.LLVMOrcThreadSafeContextRef, module: c.LLVMModuleRef, name: [*:0]const u8, diag: *api.Diagnostic) Error!Foreign {
    const tsm = c.LLVMOrcCreateNewThreadSafeModule(module, tsc);
    const handle = std.heap.c_allocator.create(Handle) catch {
        c.LLVMOrcDisposeThreadSafeModule(tsm);
        return error.OutOfMemory;
    };
    handle.* = .{ .refs = .init(1), .tracker = c.LLVMOrcJITDylibCreateResourceTracker(c.LLVMOrcLLJITGetMainJITDylib(g.jit)) };
    // From here on dropping the only reference removes whatever the JIT already holds.
    errdefer release(handle);
    var address: c.LLVMOrcExecutorAddress = 0;
    {
        lock(&jit_lock);
        defer jit_lock.unlock();
        if (c.LLVMOrcLLJITAddLLVMIRModuleWithRT(g.jit, handle.tracker, tsm)) |err| return failed(diag, err); // consumes `tsm`
        if (c.LLVMOrcLLJITLookup(g.jit, &address, name)) |err| return failed(diag, err); // compiles
    }
    if (address == 0) {
        diag.set("LLVM ORC returned a null address");
        return error.LlvmFailed;
    }
    return .{ .entry = @ptrFromInt(address), .handle = handle, .vtable = &vtable };
}
