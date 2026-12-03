//! Code-size regression tests: fixed IR functions compiled by every IR Compiler. The generated
//! code must not outgrow the recorded size; when a change shrinks it, lower the bound.
const std = @import("std");
const builtin = @import("builtin");
const ir = @import("core/ir.zig");
const CodeBuffer = @import("core/code_buffer.zig").CodeBuffer;
const opts = @import("pyrlyn_jit_options");
const t = std.testing;

/// Largest accepted code size in bytes, per Compiler.
const Bounds = struct { x86_64: usize, aarch64: usize, riscv64: usize };

fn expectAtMost(comptime name: []const u8, comptime compiler: type, f: *const ir.Func, max: usize) !void {
    var cb = CodeBuffer.init(t.allocator);
    defer cb.deinit();
    _ = try compiler.compile(t.allocator, f, &cb, .{});
    if (cb.code().len <= max) return;
    std.debug.print(name ++ ": {d} bytes of code, the bound is {d}\n", .{ cb.code().len, max });
    return error.CodeSizeRegression;
}

fn expectSizes(src: []const u8, max: Bounds) !void {
    var f = try ir.parse(t.allocator, src);
    defer f.deinit();
    // The x86-64 Compiler follows the host calling convention; the bounds are System V ones.
    if (opts.x86_64 and builtin.os.tag != .windows) try expectAtMost("x86-64", @import("x86_64/compiler.zig"), &f, max.x86_64);
    if (opts.aarch64) try expectAtMost("aarch64", @import("aarch64/compiler.zig"), &f, max.aarch64);
    try expectAtMost("riscv64", @import("riscv/compiler.zig"), &f, max.riscv64);
}

test "code size: a hot value among many values live across calls" {
    // 40 values stay live to the end and v2 is used by every instruction: more values than
    // registers, so the allocator has to choose what to spill and what to keep across calls.
    var src: std.ArrayList(u8) = .empty;
    defer src.deinit(t.allocator);
    try src.appendSlice(t.allocator, "func f 2\ne:\n  v2 = add v0 v1\n");
    for (3..43) |v| {
        if (v % 8 == 0) {
            try src.print(t.allocator, "  v{d} = call 0x1000 v2 v{d}\n", .{ v, v - 1 });
        } else try src.print(t.allocator, "  v{d} = add v2 v{d}\n", .{ v, v - 1 });
    }
    for (3..43) |v| try src.print(t.allocator, "  v2 = xor v2 v{d}\n", .{v});
    try src.appendSlice(t.allocator, "  ret v2\n");
    try expectSizes(src.items, .{ .x86_64 = 859, .aarch64 = 776, .riscv64 = 848 });
}

test "code size: loop and diamond in layout order" {
    // Every block ends in a jump to the next one or a conditional branch with it as one
    // target; the loop branches back to a block already emitted.
    try expectSizes(
        \\func f 2
        \\e:
        \\  v2 = const 0
        \\  br loop
        \\loop:
        \\  v2 = add v2 v0
        \\  v0 = sub v0 v1
        \\  cbr gt v0 v1 loop split
        \\split:
        \\  cbr lt v2 v1 small big
        \\small:
        \\  v2 = add v2 v1
        \\  br done
        \\big:
        \\  v2 = sub v2 v1
        \\  br done
        \\done:
        \\  ret v2
        \\
    , .{ .x86_64 = 27, .aarch64 = 48, .riscv64 = 80 });
}

test "code size: a frame of 600 spill slots" {
    // 600 values live at once: most slots are out of reach of a short frame offset.
    var src: std.ArrayList(u8) = .empty;
    defer src.deinit(t.allocator);
    try src.appendSlice(t.allocator, "func f 1\ne:\n");
    for (1..601) |v| try src.print(t.allocator, "  v{d} = add v{d} v0\n", .{ v, v - 1 });
    try src.appendSlice(t.allocator, "  v601 = const 0\n");
    for (1..601) |v| try src.print(t.allocator, "  v601 = add v601 v{d}\n", .{v});
    try src.appendSlice(t.allocator, "  ret v601\n");
    try expectSizes(src.items, .{ .x86_64 = 14152, .aarch64 = 11780, .riscv64 = 14088 });
}
