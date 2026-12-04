//! Optional LLVM execution backend. No LLVM headers/library are needed unless enabled.
const std = @import("std");
const ir = @import("ir.zig");
pub const enabled = @import("pyrlyn_jit_options").llvm;
pub const Mode = enum { jit, interpreter };
pub const Options = struct {
    mode: Mode = .jit,
    /// Scalar SSA promotion, constant propagation, dead code and CFG simplification.
    optimize: bool = true,
};
pub const Error = error{ OutOfMemory, BackendNotBuilt, UnsupportedIr, InvalidIr, LlvmFailed };

/// Owns a bounded copy of LLVM's diagnostic; no LLVM-owned message escapes the API.
pub const Diagnostic = struct {
    buffer: [2048]u8 = undefined,
    len: usize = 0,
    pub fn message(d: *const Diagnostic) []const u8 {
        return d.buffer[0..d.len];
    }
    pub fn set(d: *Diagnostic, msg: []const u8) void {
        d.len = @min(d.buffer.len, msg.len);
        @memcpy(d.buffer[0..d.len], msg[0..d.len]);
    }
};

pub const Program = if (enabled) @import("llvm_enabled.zig").Program else struct {
    pub fn deinit(_: *@This()) void {}
    pub fn call(_: *const @This(), _: [4]i64) i64 {
        unreachable; // prepare cannot succeed in a build without LLVM
    }
    pub fn irText(_: *const @This(), _: std.mem.Allocator) Error![]u8 {
        return error.BackendNotBuilt;
    }
};

/// Accepts the integer, mutable-register subset emitted by bc2jit's lowering (<=4 args).
/// The returned program owns all LLVM state; the input IR may be freed immediately.
/// LLVM Interpreter has no instruction budget; call only terminating/trusted programs.
pub fn prepare(gpa: std.mem.Allocator, f: *const ir.Func, options: Options, diag: *Diagnostic) Error!Program {
    diag.len = 0;
    if (comptime enabled) {
        if (f.hasArgAbi() or f.vector_abi or f.hasVectorShapes()) return error.UnsupportedIr;
        return @import("llvm_enabled.zig").prepare(gpa, f, options, diag);
    }
    diag.set("LLVM backend not built; rebuild with -Dllvm-prefix=PREFIX");
    return error.BackendNotBuilt;
}

test "optional LLVM backend refuses opt-in narrow ABI metadata" {
    const t = std.testing;
    var f = try ir.parse(t.allocator, "func narrow 1 i64.s8\ne:\n  ret v0\n");
    defer f.deinit();
    var diag: Diagnostic = .{};
    try t.expectError(if (enabled) error.UnsupportedIr else error.BackendNotBuilt, prepare(t.allocator, &f, .{}, &diag));
}

test "optional LLVM backend refuses opt-in vector ABI metadata" {
    const t = std.testing;
    var f = try ir.parse(t.allocator, "func vector 1 v2i64 -> v2i64\nvector_abi\ne:\n  ret v0\n");
    defer f.deinit();
    var diag: Diagnostic = .{};
    try t.expectError(if (enabled) error.UnsupportedIr else error.BackendNotBuilt, prepare(t.allocator, &f, .{}, &diag));
}

test "optional LLVM backend rejects opaque shape metadata" {
    const t = std.testing;
    var f = try ir.parse(t.allocator, "func f 1 v2i64 -> v2i64\nvector_abi\nvector_shape v0 i64x1\nvector_return i64x1\ne:\n  ret v0\n");
    defer f.deinit();
    var diag: Diagnostic = .{};
    try t.expectError(if (enabled) error.UnsupportedIr else error.BackendNotBuilt, prepare(t.allocator, &f, .{}, &diag));
}
