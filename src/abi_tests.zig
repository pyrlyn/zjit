//! Object-code calls on the host JIT (x86-64 System V, AArch64): indirect callees, pair
//! results (`call` with two results, `ret2`), indirect results (`sret`) and typed stack
//! arguments, checked against Zig functions with the C calling convention, also with the
//! register sets restricted so that every value is spilled.
const std = @import("std");
const builtin = @import("builtin");
const ir = @import("core/ir.zig");
const CodeBuffer = @import("core/code_buffer.zig").CodeBuffer;
const JitRuntime = @import("core/jit_runtime.zig");
const opts = @import("pyrlyn_jit_options");
const t = std.testing;

const host = switch (builtin.cpu.arch) {
    .x86_64 => if (opts.x86_64 and builtin.os.tag != .windows) @import("x86_64/compiler.zig") else void,
    .aarch64 => if (opts.aarch64) @import("aarch64/compiler.zig") else void,
    else => void,
};
const can_run = host != void;

/// Register sets of the spill runs: the fewest registers the compilers accept.
const few_gp: u64 = switch (builtin.cpu.arch) {
    .aarch64 => 0b11 << 19, // x19, x20
    else => (1 << 3) | (1 << 12), // rbx, r12
};
const few_fp: u64 = 0b11 << 16;

const Spill = enum { regs, spill };

fn compileFor(f: *const ir.Func, cb: *CodeBuffer, spill: Spill) !JitRuntime.Function {
    var o: host.Options = .{};
    if (spill == .spill) {
        o.allocatable = few_gp;
        o.fp_allocatable = few_fp;
    }
    _ = try host.compile(t.allocator, f, cb, o);
    return JitRuntime.add(cb);
}

/// Parses `src`, replacing `@N` in it by the decimal address `addrs[N]`.
fn parseWith(src: []const u8, addrs: []const usize) !ir.Func {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(t.allocator);
    var i: usize = 0;
    while (i < src.len) : (i += 1) {
        if (src[i] == '@' and i + 1 < src.len and std.ascii.isDigit(src[i + 1])) {
            try buf.print(t.allocator, "{d}", .{addrs[src[i + 1] - '0']});
            i += 1;
        } else try buf.append(t.allocator, src[i]);
    }
    return ir.parse(t.allocator, buf.items);
}

fn mix3(a: i64, x: f64, b: i64) callconv(.c) i64 {
    return a * 1000 + @as(i64, @intFromFloat(x)) * 10 + b;
}

test "abi: indirect calls through a register, a spilled vreg and a constant address" {
    if (!can_run) return error.SkipZigTest;
    for ([_]Spill{ .regs, .spill }) |sp| {
        var f = try parseWith(
            \\func ind 2
            \\e:
            \\  v2 = fconst.f64 4.0
            \\  v3 = call *v0 v1 v2 v1
            \\  v4 = const @0
            \\  v5 = call *v4 v3 v2 v1
            \\  v6 = add v5 v0
            \\  ret v6
        , &.{@intFromPtr(&mix3)});
        defer f.deinit();
        try t.expect(f.needsObject());
        var cb = CodeBuffer.init(t.allocator);
        defer cb.deinit();
        const fun = try compileFor(&f, &cb, sp);
        defer fun.release();
        const p = fun.ptr(*const fn (usize, i64) callconv(.c) i64);
        const want = mix3(mix3(7, 4.0, 7), 4.0, 7) + @as(i64, @intCast(@intFromPtr(&mix3)));
        try t.expectEqual(want, p(@intFromPtr(&mix3), 7));
    }
}

const I2 = extern struct { a: i64, b: i64 };
const F2 = extern struct { a: f64, b: f64 };

fn divmod(a: i64, b: i64) callconv(.c) I2 {
    return .{ .a = @divTrunc(a, b), .b = @rem(a, b) };
}
fn polar(r: f64, k: f64) callconv(.c) F2 {
    return .{ .a = r * k, .b = r - k };
}

test "abi: pair results of C functions and pair returns called from C" {
    if (!can_run) return error.SkipZigTest;
    for ([_]Spill{ .regs, .spill }) |sp| {
        // Both results live across another call; the pairs come back swapped.
        var f = try parseWith(
            \\func pairs 2 i64 i64 -> i64 i64
            \\e:
            \\  v2 = const @0
            \\  v3, v4 = call.i64.i64 *v2 v0 v1
            \\  v5 = cvt.f64.i64 v3
            \\  v6 = cvt.f64.i64 v4
            \\  v7 = const @1
            \\  v8, v9 = call.f64.f64 *v7 v5 v6
            \\  v10 = cvt.i64.f64 v8
            \\  v11 = cvt.i64.f64 v9
            \\  v12 = add v10 v4
            \\  v13 = add v11 v3
            \\  ret2 v13 v12
        , &.{ @intFromPtr(&divmod), @intFromPtr(&polar) });
        defer f.deinit();
        var cb = CodeBuffer.init(t.allocator);
        defer cb.deinit();
        const fun = try compileFor(&f, &cb, sp);
        defer fun.release();
        const p = fun.ptr(*const fn (i64, i64) callconv(.c) I2);
        for ([_][2]i64{ .{ 47, 5 }, .{ -100, 7 }, .{ 3, 9 } }) |ab| {
            const q = divmod(ab[0], ab[1]);
            const r = polar(@floatFromInt(q.a), @floatFromInt(q.b));
            const got = p(ab[0], ab[1]);
            try t.expectEqual(@as(i64, @intFromFloat(r.b)) + q.a, got.a);
            try t.expectEqual(@as(i64, @intFromFloat(r.a)) + q.b, got.b);
        }
    }
}

test "abi: mixed pairs between compiled functions (one result per class)" {
    if (!can_run) return error.SkipZigTest;
    for ([_]Spill{ .regs, .spill }) |sp| {
        var g = try ir.parse(t.allocator,
            \\func split 1 f64 -> f64 i64
            \\e:
            \\  v1 = cvt.i64.f64 v0
            \\  v2 = cvt.f64.i64 v1
            \\  v3 = sub.f64 v0 v2
            \\  ret2 v3 v1
        );
        defer g.deinit();
        var gcb = CodeBuffer.init(t.allocator);
        defer gcb.deinit();
        const gf = try compileFor(&g, &gcb, sp);
        defer gf.release();
        var f = try parseWith(
            \\func use 1 f64 -> i64 f64
            \\e:
            \\  v1 = const @0
            \\  v2, v3 = call.f64.i64 *v1 v0
            \\  v4 = mul v3 v3
            \\  ret2 v4 v2
        , &.{@intFromPtr(gf.ptr(*const anyopaque))});
        defer f.deinit();
        var cb = CodeBuffer.init(t.allocator);
        defer cb.deinit();
        const fun = try compileFor(&f, &cb, sp);
        defer fun.release();
        // An (i64, f64) pair returns in the first GP and the first FP register: a C
        // `struct { i64; f64; }` on System V. Read both through a pair-of-pairs wrapper.
        var w = try parseWith(
            \\func wrap 2 f64 i64 -> f64
            \\e:
            \\  v2 = const @0
            \\  v3, v4 = call.i64.f64 *v2 v0
            \\  v5 = cvt.f64.i64 v3
            \\  v6 = add.f64 v5 v4
            \\  ret v6
        , &.{@intFromPtr(fun.ptr(*const anyopaque))});
        defer w.deinit();
        var wcb = CodeBuffer.init(t.allocator);
        defer wcb.deinit();
        const wf = try compileFor(&w, &wcb, sp);
        defer wf.release();
        const p = wf.ptr(*const fn (f64, i64) callconv(.c) f64);
        try t.expectEqual(@as(f64, 49.0 + 0.25), p(7.25, 0));
        try t.expectEqual(@as(f64, 9.0 - 0.5), p(-3.5, 0));
    }
}

const Big = extern struct { a: i64, b: i64, c: f64, d: i64 };

fn makeBig(x: i64, y: f64) callconv(.c) Big {
    return .{ .a = x, .b = -x, .c = y * 2, .d = x + 1 };
}

test "abi: indirect results (sret) in calls and in signatures" {
    if (!can_run) return error.SkipZigTest;
    for ([_]Spill{ .regs, .spill }) |sp| {
        // Caller: a frame slot receives the C function's result.
        var f = try parseWith(
            \\func get 2 i64 f64 -> f64
            \\slot 32 8
            \\e:
            \\  v2 = slot 0
            \\  v3 = const @0
            \\  v4 = call *v3 sret v2 v0 v1
            \\  v5 = load v2 8
            \\  v6 = load.f64 v2 16
            \\  v7 = load v2 24
            \\  v8 = add v5 v7
            \\  v9 = cvt.f64.i64 v8
            \\  v10 = add.f64 v9 v6
            \\  ret v10
        , &.{@intFromPtr(&makeBig)});
        defer f.deinit();
        var cb = CodeBuffer.init(t.allocator);
        defer cb.deinit();
        const fun = try compileFor(&f, &cb, sp);
        defer fun.release();
        const p = fun.ptr(*const fn (i64, f64) callconv(.c) f64);
        try t.expectEqual(@as(f64, 1.0 + 3.0), p(5, 1.5));

        // Callee: v0 is the result address (x8 on AArch64, rdi on x86-64, returned in rax).
        var g = try ir.parse(t.allocator,
            \\func make 3 i64 i64 f64 sret
            \\e:
            \\  store v0 0 v1
            \\  v3 = sub v0 v0
            \\  v4 = sub v3 v1
            \\  store v0 8 v4
            \\  v5 = add.f64 v2 v2
            \\  store.f64 v0 16 v5
            \\  v6 = const 1
            \\  v7 = add v1 v6
            \\  store v0 24 v7
            \\  ret v0
        );
        defer g.deinit();
        var gcb = CodeBuffer.init(t.allocator);
        defer gcb.deinit();
        const gf = try compileFor(&g, &gcb, sp);
        defer gf.release();
        const q = gf.ptr(*const fn (i64, f64) callconv(.c) Big);
        try t.expectEqual(makeBig(9, -2.25), q(9, -2.25));
    }
}

test "abi: typed stack arguments in calls and in signatures" {
    if (!can_run) return error.SkipZigTest;
    for ([_]Spill{ .regs, .spill }) |sp| {
        // Callee with stack parameters of both classes (GP after x7 / r9, FP after v7 / xmm7,
        // f32 packed on Apple AArch64).
        var g = try ir.parse(t.allocator,
            \\func sum 16 i64 f32 i64 f64 i64 i64 i64 i64 i64 i64 i64 f32 f64 f32 f64 f32 -> f64
            \\e:
            \\  v16 = cvt.f64.i64 v0
            \\  v17 = cvt.f64.i64 v10
            \\  v18 = cvt.f64.f32 v1
            \\  v19 = cvt.f64.f32 v15
            \\  v20 = mul.f64 v17 v19
            \\  v21 = add.f64 v16 v20
            \\  v22 = add.f64 v21 v18
            \\  v23 = add.f64 v22 v14
            \\  v24 = cvt.f64.f32 v13
            \\  v25 = add.f64 v23 v24
            \\  v26 = add v8 v9
            \\  v27 = cvt.f64.i64 v26
            \\  v28 = add.f64 v25 v27
            \\  v29 = add.f64 v28 v12
            \\  v30 = cvt.f64.f32 v11
            \\  v31 = add.f64 v29 v30
            \\  v32 = add.f64 v31 v3
            \\  ret v32
        );
        defer g.deinit();
        var gcb = CodeBuffer.init(t.allocator);
        defer gcb.deinit();
        const gf = try compileFor(&g, &gcb, sp);
        defer gf.release();
        const S = *const fn (i64, f32, i64, f64, i64, i64, i64, i64, i64, i64, i64, f32, f64, f32, f64, f32) callconv(.c) f64;
        const q = gf.ptr(S);
        const want: f64 = 1.0 + 11.0 * 2.5 + 0.5 + 64.0 + 8.0 + (7 + 9) + 32.0 + 4.0 + 1.25;
        try t.expectEqual(want, q(1, 0.5, 2, 1.25, 3, 4, 5, 6, 7, 9, 11, 4.0, 32.0, 8.0, 64.0, 2.5));
        // Caller of the same function at its absolute address (an indirect callee would be a
        // 17th operand): stack arguments stored below sp.
        var f = try parseWith(
            \\func call16 2 i64 f64 -> f64
            \\e:
            \\  v3 = fconst.f32 0.5
            \\  v4 = fconst.f32 4.0
            \\  v5 = fconst.f32 8.0
            \\  v6 = fconst.f32 2.5
            \\  v7 = fconst.f64 32.0
            \\  v8 = fconst.f64 64.0
            \\  v9 = const 9
            \\  v10 = const 11
            \\  v11 = call.f64 @0 v0 v3 v0 v1 v0 v0 v0 v0 v0 v9 v10 v4 v7 v5 v8 v6
            \\  ret v11
        , &.{@intFromPtr(gf.ptr(*const anyopaque))});
        defer f.deinit();
        var cb = CodeBuffer.init(t.allocator);
        defer cb.deinit();
        const fun = try compileFor(&f, &cb, sp);
        defer fun.release();
        const p = fun.ptr(*const fn (i64, f64) callconv(.c) f64);
        try t.expectEqual(q(1, 0.5, 1, 1.25, 1, 1, 1, 1, 1, 9, 11, 4.0, 32.0, 8.0, 64.0, 2.5), p(1, 1.25));
    }
}

/// Forty arguments, every fifth an f64: far past both register files, so most are on the stack.
const wide_count = 40;
fn wideIsFloat(i: usize) bool {
    return i % 5 == 4;
}
/// `sum (i + 1) * arg`, the f64 arguments truncated: each argument weighs differently, so a swap shows.
fn wideExpected(args: WideArgs) i64 {
    var total: i64 = 0;
    inline for (0..wide_count) |i| {
        const v: i64 = if (comptime wideIsFloat(i)) @intFromFloat(args[i]) else args[i];
        total +%= v *% (i + 1);
    }
    return total;
}
fn wideNative(a0: i64, a1: i64, a2: i64, a3: i64, a4: f64, a5: i64, a6: i64, a7: i64, a8: i64, a9: f64, a10: i64, a11: i64, a12: i64, a13: i64, a14: f64, a15: i64, a16: i64, a17: i64, a18: i64, a19: f64, a20: i64, a21: i64, a22: i64, a23: i64, a24: f64, a25: i64, a26: i64, a27: i64, a28: i64, a29: f64, a30: i64, a31: i64, a32: i64, a33: i64, a34: f64, a35: i64, a36: i64, a37: i64, a38: i64, a39: f64) callconv(.c) i64 {
    return wideExpected(.{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39 });
}
const WideArgs = std.meta.ArgsTuple(@TypeOf(wideNative));
fn wideArgs(seed: i64) WideArgs {
    var args: WideArgs = undefined;
    inline for (0..wide_count) |i| {
        const v = seed *% 7919 +% @as(i64, i) * 104729 - 2_000_000;
        args[i] = if (comptime wideIsFloat(i)) @floatFromInt(v) else v;
    }
    return args;
}

test "abi: forty arguments in signatures and calls, both ways with native code" {
    if (!can_run) return error.SkipZigTest;
    const gpa = t.allocator;
    var sig: std.ArrayList(u8) = .empty;
    defer sig.deinit(gpa);
    for (0..wide_count) |i| try sig.appendSlice(gpa, if (wideIsFloat(i)) " f64" else " i64");
    // Callee: the weighted sum, every parameter read.
    var callee: std.ArrayList(u8) = .empty;
    defer callee.deinit(gpa);
    try callee.print(gpa, "func wide {d}{s} -> i64\ne:\n  v40 = const 0\n", .{ wide_count, sig.items });
    var acc: usize = 40;
    for (0..wide_count) |i| {
        const base = 41 + 4 * i;
        const value = if (wideIsFloat(i)) blk: {
            try callee.print(gpa, "  v{d} = cvt.i64.f64 v{d}\n", .{ base, i });
            break :blk base;
        } else i;
        try callee.print(gpa, "  v{d} = const {d}\n  v{d} = mul v{d} v{d}\n  v{d} = add v{d} v{d}\n", .{ base + 1, i + 1, base + 2, value, base + 1, base + 3, acc, base + 2 });
        acc = base + 3;
    }
    try callee.print(gpa, "  ret v{d}\n", .{acc});
    // Caller: passes its own forty parameters on to the function at @0 and returns its result.
    var caller: std.ArrayList(u8) = .empty;
    defer caller.deinit(gpa);
    try caller.print(gpa, "func pass {d}{s} -> i64\ne:\n  v40 = call @0", .{ wide_count, sig.items });
    for (0..wide_count) |i| try caller.print(gpa, " v{d}", .{i});
    try caller.appendSlice(gpa, "\n  ret v40\n");
    const F = *const @TypeOf(wideNative);
    for ([_]Spill{ .regs, .spill }) |sp| {
        var g = try ir.parse(gpa, callee.items);
        defer g.deinit();
        var gcb = CodeBuffer.init(gpa);
        defer gcb.deinit();
        const gf = try compileFor(&g, &gcb, sp);
        defer gf.release();
        // Native code calls the compiled callee.
        for ([_]i64{ 1, -3, 1 << 40 }) |seed| {
            const args = wideArgs(seed);
            try t.expectEqual(wideExpected(args), @call(.auto, gf.ptr(F), args));
        }
        // The compiled caller calls native code, and the compiled callee.
        for ([_]usize{ @intFromPtr(&wideNative), @intFromPtr(gf.ptr(*const anyopaque)) }) |target| {
            var f = try parseWith(caller.items, &.{target});
            defer f.deinit();
            var cb = CodeBuffer.init(gpa);
            defer cb.deinit();
            const fun = try compileFor(&f, &cb, sp);
            defer fun.release();
            for ([_]i64{ 5, -7 }) |seed| {
                const args = wideArgs(seed);
                try t.expectEqual(wideExpected(args), @call(.auto, fun.ptr(F), args));
            }
        }
    }
}

fn fsum(a: f32, b: f32, c: f32, d: f32, e: f32, f: f32, g: f32, h: f32, i: f32, j: f64, k: f32, n: i64) callconv(.c) f64 {
    return @as(f64, a + b + c + d + e + f + g + h) + @as(f64, i) * 10 + j * 100 + @as(f64, k) * 1000 + @as(f64, @floatFromInt(n)) * 10000;
}

test "abi: f32 and f64 stack arguments (packed on Apple AArch64)" {
    if (!can_run) return error.SkipZigTest;
    for ([_]Spill{ .regs, .spill }) |sp| {
        var g = try ir.parse(t.allocator,
            \\func fs 12 f32 f32 f32 f32 f32 f32 f32 f32 f32 f64 f32 i64 -> f64
            \\e:
            \\  v12 = add.f32 v0 v1
            \\  v13 = add.f32 v12 v2
            \\  v14 = add.f32 v13 v3
            \\  v15 = add.f32 v14 v4
            \\  v16 = add.f32 v15 v5
            \\  v17 = add.f32 v16 v6
            \\  v18 = add.f32 v17 v7
            \\  v19 = cvt.f64.f32 v18
            \\  v20 = fconst.f64 10.0
            \\  v21 = cvt.f64.f32 v8
            \\  v22 = mul.f64 v21 v20
            \\  v23 = add.f64 v19 v22
            \\  v24 = mul.f64 v20 v20
            \\  v25 = mul.f64 v9 v24
            \\  v26 = add.f64 v23 v25
            \\  v27 = mul.f64 v24 v20
            \\  v28 = cvt.f64.f32 v10
            \\  v29 = mul.f64 v28 v27
            \\  v30 = add.f64 v26 v29
            \\  v31 = mul.f64 v27 v20
            \\  v32 = cvt.f64.i64 v11
            \\  v33 = mul.f64 v32 v31
            \\  v34 = add.f64 v30 v33
            \\  ret v34
        );
        defer g.deinit();
        var gcb = CodeBuffer.init(t.allocator);
        defer gcb.deinit();
        const gf = try compileFor(&g, &gcb, sp);
        defer gf.release();
        const q = gf.ptr(*const @TypeOf(fsum));
        try t.expectEqual(fsum(1, 2, 3, 4, 5, 6, 7, 8, 0.5, 0.25, 3, 7), q(1, 2, 3, 4, 5, 6, 7, 8, 0.5, 0.25, 3, 7));
        var f = try parseWith(
            \\func callfs 2 f32 i64 -> f64
            \\e:
            \\  v2 = fconst.f64 0.25
            \\  v3 = fconst.f32 3.0
            \\  v4 = call.f64 @0 v0 v0 v0 v0 v0 v0 v0 v0 v0 v2 v3 v1
            \\  ret v4
        , &.{@intFromPtr(&fsum)});
        defer f.deinit();
        var cb = CodeBuffer.init(t.allocator);
        defer cb.deinit();
        const fun = try compileFor(&f, &cb, sp);
        defer fun.release();
        const p = fun.ptr(*const fn (f32, i64) callconv(.c) f64);
        try t.expectEqual(fsum(1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 0.25, 3, -4), p(1.5, -4));
    }
}

test "abi: text round-trip and verification of the call extensions" {
    const src =
        \\func g 3 i64 f64 i64 -> i64 f64 sret
        \\e:
        \\  v3, v4 = call.i64.f64 *v2 sret v0 v1
        \\  v5 = call.f32 @ext sret v0 v3
        \\  ret2 v3 v4
    ;
    var f = try ir.parse(t.allocator, src);
    defer f.deinit();
    try t.expect(f.needsObject());
    try t.expect(f.sret_param);
    try t.expectEqual(ir.Type.f64, f.ret2_ty.?);
    const c = f.blocks.items[0].ops.items[0].call;
    try t.expect(c.indirect and c.sret and c.dst2 == 4);
    try t.expectEqual(@as(usize, 2), c.params().len);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    try f.print(t.allocator, &out);
    var g = try ir.parse(t.allocator, out.items);
    defer g.deinit();
    var out2: std.ArrayList(u8) = .empty;
    defer out2.deinit(t.allocator);
    try g.print(t.allocator, &out2);
    try t.expectEqualStrings(out.items, out2.items);
    const types = try g.typeCheck(t.allocator);
    defer t.allocator.free(types);
    try t.expectEqual(ir.Type.f64, types[4]);
    // `ret` in a pair function, `ret2` in a single one, a pair without its types, a vector
    // second result.
    for ([_][]const u8{
        "func f 1 -> i64 i64\ne:\n  ret v0\n",
        "func f 1\ne:\n  ret2 v0 v0\n",
    }) |bad| {
        var h = try ir.parse(t.allocator, bad);
        defer h.deinit();
        try t.expectError(error.ArgCountMismatch, h.verify());
    }
    try t.expectError(error.Syntax, ir.parse(t.allocator, "func f 1\ne:\n  v1, v2 = call @x v0\n  ret v1\n"));
    try t.expectError(error.Syntax, ir.parse(t.allocator, "func f 1\ne:\n  v1, v2 = const 1\n  ret v1\n"));
    var vec = try ir.parse(t.allocator, "func f 1\ne:\n  v1, v2 = call.i64.v2i64 *v0\n  ret v1\n");
    defer vec.deinit();
    try t.expectError(error.TypeMismatch, vec.typeCheck(t.allocator));
}

fn packedNarrow(a: i8, b: u8, c: i16, d: u16, e: i32, f: u32, g: i64, h: i64, i: u8, j: i16, k: u8, l: u32, m: i64) callconv(.c) i64 {
    const vals = [_]i64{ a, b, c, d, e, f, g, h, i, j, k, l, m };
    var sum: i64 = 0;
    for (vals, 1..) |v, n| sum += v * @as(i64, @intCast(n));
    return sum;
}

test "abi: opt-in Apple packed narrow GP args from and to stock C, with spills" {
    if (!can_run or builtin.cpu.arch != .aarch64 or !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    for ([_]Spill{ .regs, .spill }) |sp| {
        // The first eight use GP registers; the next four use the packed offsets
        // 0, 2, 4, 8 and the trailing i64 uses offset 16. C's independently compiled
        // prototype provides both signed/unsigned extension and actual stack layout.
        var src: std.ArrayList(u8) = .empty;
        defer src.deinit(t.allocator);
        try src.appendSlice(t.allocator, "func packed 13 i64.s8 i64.u8 i64.s16 i64.u16 i64.s32 i64.u32 i64 i64 i64.u8 i64.s16 i64.u8 i64.u32 i64\ne:\n  v13 = const 0\n");
        var accumulator: u32 = 13;
        for (0..13) |idx| {
            const c = accumulator + 1;
            const product = accumulator + 2;
            const sum = accumulator + 3;
            try src.print(t.allocator, "  v{d} = const {d}\n  v{d} = mul v{d} v{d}\n  v{d} = add v{d} v{d}\n", .{ c, idx + 1, product, idx, c, sum, accumulator, product });
            accumulator = sum;
        }
        try src.print(t.allocator, "  ret v{d}\n", .{accumulator});
        var f = try ir.parse(t.allocator, src.items);
        defer f.deinit();
        var cb = CodeBuffer.init(t.allocator);
        defer cb.deinit();
        const fun = try compileFor(&f, &cb, sp);
        defer fun.release();
        const p = fun.ptr(*const @TypeOf(packedNarrow));
        const expected = packedNarrow(-73, 243, -32767, 65534, -2147483647, 4275878552, 17, -29, 165, -1234, 90, 4275878553, -131);
        try t.expectEqual(expected, p(-73, 243, -32767, 65534, -2147483647, 4275878552, 17, -29, 165, -1234, 90, 4275878553, -131));
        // Outgoing narrow vregs deliberately have non-normalized high bits. The ABI
        // truncates and extends only the advertised widths and leaves wide values intact.
        var caller = try parseWith(
            \\func callpacked 0
            \\e:
            \\  v0 = const 439
            \\  v1 = const 499
            \\  v2 = const 98305
            \\  v3 = const 131070
            \\  v4 = const 6442450945
            \\  v5 = const 8570845848
            \\  v6 = const 17
            \\  v7 = const -29
            \\  v8 = const 421
            \\  v9 = const 64302
            \\  v10 = const 346
            \\  v11 = const 8570845849
            \\  v12 = const -131
            \\  v13 = call @0 v0.s8 v1.u8 v2.s16 v3.u16 v4.s32 v5.u32 v6 v7 v8.u8 v9.s16 v10.u8 v11.u32 v12
            \\  ret v13
        , &.{@intFromPtr(&packedNarrow)});
        defer caller.deinit();
        var ccb = CodeBuffer.init(t.allocator);
        defer ccb.deinit();
        const cfun = try compileFor(&caller, &ccb, sp);
        defer cfun.release();
        try t.expectEqual(expected, cfun.ptr(*const fn () callconv(.c) i64)());
    }
}

test "abi: unsupported target refuses opt-in narrow metadata rather than silently using legacy ABI" {
    var f = try ir.parse(t.allocator, "func f 1 i64.s8\ne:\n  ret v0\n");
    defer f.deinit();
    if (opts.aarch64) {
        var cb = CodeBuffer.init(t.allocator);
        defer cb.deinit();
        try t.expectError(error.UnsupportedType, @import("aarch64/compiler.zig").compile(t.allocator, &f, &cb, .{ .apple = false }));
    }
    if (opts.x86_64) {
        var cb = CodeBuffer.init(t.allocator);
        defer cb.deinit();
        try t.expectError(error.UnsupportedType, @import("x86_64/compiler.zig").compile(t.allocator, &f, &cb, .{}));
    }
}

const PackedBig = extern struct { a: i64, b: i64, c: i64 };
fn packedBig(a: i64, b: i64, c: i64, d: i64, e: i64, f: i64, g: i64, h: i64, i: u8, j: i16, k: u32) callconv(.c) PackedBig {
    return .{ .a = a + b + c + d + e + f + g + h, .b = @as(i64, i) * 1000 + @as(i64, j), .c = k };
}

test "abi: opt-in Apple packed narrow args with indirect target and sret" {
    if (!can_run or builtin.cpu.arch != .aarch64 or !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    for ([_]Spill{ .regs, .spill }) |sp| {
        const expected = packedBig(1, 2, 3, 4, 5, 6, 7, 8, 165, -1234, 4275878553);
        var g = try ir.parse(t.allocator,
            \\func make 12 i64 i64 i64 i64 i64 i64 i64 i64 i64 i64.u8 i64.s16 i64.u32 sret
            \\e:
            \\  v12 = add v1 v2
            \\  v13 = add v12 v3
            \\  v14 = add v13 v4
            \\  v15 = add v14 v5
            \\  v16 = add v15 v6
            \\  v17 = add v16 v7
            \\  v18 = add v17 v8
            \\  store v0 0 v18
            \\  v19 = const 1000
            \\  v20 = mul v9 v19
            \\  v21 = add v20 v10
            \\  store v0 8 v21
            \\  store v0 16 v11
            \\  ret v0
        );
        defer g.deinit();
        var gcb = CodeBuffer.init(t.allocator);
        defer gcb.deinit();
        const gf = try compileFor(&g, &gcb, sp);
        defer gf.release();
        const p = gf.ptr(*const @TypeOf(packedBig));
        try t.expectEqual(expected, p(1, 2, 3, 4, 5, 6, 7, 8, 165, -1234, 4275878553));

        // The indirect target is not in the call's metadata, while the sret
        // pointer is metadata entry zero but consumes x8, not x0.
        var f = try ir.parse(t.allocator,
            \\func get 1
            \\slot 24 8
            \\e:
            \\  v1 = slot 0
            \\  v2 = const 1
            \\  v3 = const 2
            \\  v4 = const 3
            \\  v5 = const 4
            \\  v6 = const 5
            \\  v7 = const 6
            \\  v8 = const 7
            \\  v9 = const 8
            \\  v10 = const 421
            \\  v11 = const 64302
            \\  v12 = const 8570845849
            \\  v13 = call *v0 sret v1 v2 v3 v4 v5 v6 v7 v8 v9 v10.u8 v11.s16 v12.u32
            \\  v14 = load v1 0
            \\  v15 = load v1 8
            \\  v16 = load v1 16
            \\  v17 = add v14 v15
            \\  v18 = add v17 v16
            \\  ret v18
        );
        defer f.deinit();
        var cb = CodeBuffer.init(t.allocator);
        defer cb.deinit();
        const fun = try compileFor(&f, &cb, sp);
        defer fun.release();
        const q = fun.ptr(*const fn (usize) callconv(.c) i64);
        try t.expectEqual(expected.a + expected.b + expected.c, q(@intFromPtr(&packedBig)));
        try t.expectEqual(expected.a + expected.b + expected.c, q(@intFromPtr(p)));
    }
}

const Q = @Vector(2, u64);
fn addQ(a: Q, b: Q) callconv(.c) Q {
    return a +% b;
}

test "abi: opt-in Apple 128-bit vector register calls and return" {
    if (!can_run or builtin.cpu.arch != .aarch64 or !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const a: Q = .{ 0xFEDCBA9876543210, 0x0102030405060708 };
    const b: Q = .{ 0x1111111111111111, 0xF0E0D0C0B0A09080 };
    for ([_]Spill{ .regs, .spill }) |sp| {
        var f = try ir.parse(t.allocator,
            \\func addq 2 v2i64 v2i64 -> v2i64
            \\vector_abi
            \\e:
            \\  v2 = add.v2i64 v0 v1
            \\  ret v2
        );
        defer f.deinit();
        var cb = CodeBuffer.init(t.allocator);
        defer cb.deinit();
        const fun = try compileFor(&f, &cb, sp);
        defer fun.release();
        const p = fun.ptr(*const @TypeOf(addQ));
        try t.expectEqual(addQ(a, b), p(a, b));
        var caller = try parseWith(
            \\func callq 3 i64 v2i64 v2i64 -> v2i64
            \\vector_abi
            \\e:
            \\  v3 = call.v2i64 *v0 v1 v2
            \\  v4 = call.v2i64 @0 v3 v1
            \\  v5 = add.v2i64 v4 v2
            \\  ret v5
        , &.{@intFromPtr(&addQ)});
        defer caller.deinit();
        var ccb = CodeBuffer.init(t.allocator);
        defer ccb.deinit();
        const cf = try compileFor(&caller, &ccb, sp);
        defer cf.release();
        const q = cf.ptr(*const fn (usize, Q, Q) callconv(.c) Q);
        const expected = addQ(addQ(addQ(a, b), a), b);
        try t.expectEqual(expected, q(@intFromPtr(&addQ), a, b));
        try t.expectEqual(expected, q(@intFromPtr(p), a, b));
    }
}

test "abi: opt-in vector ABI refuses non-Apple and legacy targets" {
    var f = try ir.parse(t.allocator, "func f 1 v2i64 -> v2i64\nvector_abi\ne:\n  ret v0\n");
    defer f.deinit();
    if (opts.aarch64) {
        var cb = CodeBuffer.init(t.allocator);
        defer cb.deinit();
        try t.expectError(error.UnsupportedType, @import("aarch64/compiler.zig").compile(t.allocator, &f, &cb, .{ .apple = false }));
    }
    if (opts.x86_64) {
        var cb = CodeBuffer.init(t.allocator);
        defer cb.deinit();
        try t.expectError(error.UnsupportedType, @import("x86_64/compiler.zig").compile(t.allocator, &f, &cb, .{}));
    }
    if (opts.x86_64) {
        var b = @import("x86/builder.zig").Builder.init(t.allocator);
        defer b.deinit();
        try t.expectError(error.UnsupportedType, @import("x86/compiler.zig").lower(t.allocator, &f, &b, .{}));
        try t.expectEqual(@as(usize, 0), b.count());
    }
    var cb = CodeBuffer.init(t.allocator);
    defer cb.deinit();
    try t.expectError(error.UnsupportedType, @import("riscv/compiler.zig").lower(t.allocator, &f, @import("riscv/assembler.zig").Assembler.init(&cb), .{}));
    try t.expectEqual(@as(usize, 0), cb.offset());
}

fn stackQ(a: Q, b: Q, c: Q, d: Q, e: Q, f: Q, g: Q, h: Q, x: f32, i: Q, k: u64) callconv(.c) Q {
    const extra: Q = @splat(@as(u64, @intFromFloat(x)) +% k);
    return a +% b +% c +% d +% e +% f +% g +% h +% i +% extra;
}

test "abi: opt-in Apple 128-bit vector stack alignment both directions" {
    if (!can_run or builtin.cpu.arch != .aarch64 or !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const a: Q = .{ 0xABCD0123456789EF, 3 };
    const b: Q = .{ 2, 0xFEDCBA9876543210 };
    const c: Q = .{ 3, 7 };
    const d: Q = .{ 11, 13 };
    const e: Q = .{ 17, 19 };
    const f: Q = .{ 23, 29 };
    const g: Q = .{ 31, 37 };
    const h: Q = .{ 41, 43 };
    const i: Q = .{ 47, 0x8765432101234567 };
    const expected = stackQ(a, b, c, d, e, f, g, h, 9.5, i, 53);
    for ([_]Spill{ .regs, .spill }) |sp| {
        // The first eight vectors use v0..v7, f32 uses stack offset zero,
        // then the ninth vector occupies a complete 16-byte slot at offset 16.
        // The final GP argument independently uses x0.
        var inp = try ir.parse(t.allocator,
            \\func sumq 11 v2i64 v2i64 v2i64 v2i64 v2i64 v2i64 v2i64 v2i64 f32 v2i64 i64 -> v2i64
            \\vector_abi
            \\e:
            \\  v11 = add.v2i64 v0 v1
            \\  v12 = add.v2i64 v11 v2
            \\  v13 = add.v2i64 v12 v3
            \\  v14 = add.v2i64 v13 v4
            \\  v15 = add.v2i64 v14 v5
            \\  v16 = add.v2i64 v15 v6
            \\  v17 = add.v2i64 v16 v7
            \\  v18 = add.v2i64 v17 v9
            \\  v19 = cvt.i64.f32 v8
            \\  v20 = add v19 v10
            \\  v21 = splat.v2i64 v20
            \\  v22 = add.v2i64 v18 v21
            \\  ret v22
        );
        defer inp.deinit();
        var cb = CodeBuffer.init(t.allocator);
        defer cb.deinit();
        const fun = try compileFor(&inp, &cb, sp);
        defer fun.release();
        const p = fun.ptr(*const @TypeOf(stackQ));
        try t.expectEqual(expected, p(a, b, c, d, e, f, g, h, 9.5, i, 53));
        var caller = try parseWith(
            \\func callq 11 v2i64 v2i64 v2i64 v2i64 v2i64 v2i64 v2i64 v2i64 f32 v2i64 i64 -> v2i64
            \\vector_abi
            \\e:
            \\  v11 = call.v2i64 @0 v0 v1 v2 v3 v4 v5 v6 v7 v8 v9 v10
            \\  ret v11
        , &.{@intFromPtr(&stackQ)});
        defer caller.deinit();
        var ccb = CodeBuffer.init(t.allocator);
        defer ccb.deinit();
        const cf = try compileFor(&caller, &ccb, sp);
        defer cf.release();
        const q = cf.ptr(*const @TypeOf(stackQ));
        try t.expectEqual(expected, q(a, b, c, d, e, f, g, h, 9.5, i, 53));
    }
}

test "abi: opt-in Apple 128-bit vector existing integer and float lane types" {
    if (!can_run or builtin.cpu.arch != .aarch64 or !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    inline for (.{
        .{ @Vector(4, u32), "v4i32", .{ 0xFFFFFFFF, 7, 0x87654321, 11 }, .{ 2, 13, 17, 19 } },
        .{ @Vector(4, f32), "v4f32", .{ 1.25, -2.5, 3.75, 12 }, .{ 7.5, 10, -0.75, 0.25 } },
        .{ @Vector(2, f64), "v2f64", .{ 1.25, -3.5 }, .{ 7.75, -10.25 } },
    }) |item| {
        const V = item[0];
        const Case = struct {
            fn add(a: V, b: V) callconv(.c) V {
                return if (@typeInfo(@typeInfo(V).vector.child) == .int) a +% b else a + b;
            }
        };
        const a: V = item[2];
        const b: V = item[3];
        const ty = item[1];
        for ([_]Spill{ .regs, .spill }) |sp| {
            var f = try ir.parse(t.allocator, "func add 2 " ++ ty ++ " " ++ ty ++ " -> " ++ ty ++ "\nvector_abi\ne:\n  v2 = add." ++ ty ++ " v0 v1\n  ret v2\n");
            defer f.deinit();
            var cb = CodeBuffer.init(t.allocator);
            defer cb.deinit();
            const fun = try compileFor(&f, &cb, sp);
            defer fun.release();
            try t.expectEqual(Case.add(a, b), fun.ptr(*const @TypeOf(Case.add))(a, b));
            var caller = try parseWith("func call 2 " ++ ty ++ " " ++ ty ++ " -> " ++ ty ++ "\nvector_abi\ne:\n  v2 = call." ++ ty ++ " @0 v0 v1\n  ret v2\n", &.{@intFromPtr(&Case.add)});
            defer caller.deinit();
            var ccb = CodeBuffer.init(t.allocator);
            defer ccb.deinit();
            const cf = try compileFor(&caller, &ccb, sp);
            defer cf.release();
            try t.expectEqual(Case.add(a, b), cf.ptr(*const @TypeOf(Case.add))(a, b));
        }
    }
}

test "abi: public integer lower entrypoints refuse narrow metadata before emission" {
    var f = try ir.parse(t.allocator, "func f 1 i64.s8\ne:\n  ret v0\n");
    defer f.deinit();
    if (opts.x86_64) {
        var b = @import("x86/builder.zig").Builder.init(t.allocator);
        defer b.deinit();
        try t.expectError(error.UnsupportedType, @import("x86/compiler.zig").lower(t.allocator, &f, &b, .{}));
        try t.expectEqual(@as(usize, 0), b.count());
    }
    var cb = CodeBuffer.init(t.allocator);
    defer cb.deinit();
    const assembler = @import("riscv/assembler.zig").Assembler.init(&cb);
    try t.expectError(error.UnsupportedType, @import("riscv/compiler.zig").lower(t.allocator, &f, assembler, .{}));
    try t.expectEqual(@as(usize, 0), cb.offset());
}

test "abi: opaque shape metadata refuses unsupported emitters before code" {
    var f = try ir.parse(t.allocator, "func f 1 v2i64 -> v2i64\nvector_abi\nvector_shape v0 i64x1\nvector_return i64x1\ne:\n  ret v0\n");
    defer f.deinit();
    if (opts.aarch64) {
        var cb = CodeBuffer.init(t.allocator);
        defer cb.deinit();
        try t.expectError(error.UnsupportedType, @import("aarch64/compiler.zig").lower(t.allocator, &f, @import("aarch64/assembler.zig").Assembler.init(&cb), .{ .apple = false }));
        try t.expectEqual(@as(usize, 0), cb.offset());
        // A malformed shape must also refuse on the new supported target.
        f.ret_shape = .i8x8;
        try t.expectError(error.TypeMismatch, @import("aarch64/compiler.zig").lower(t.allocator, &f, @import("aarch64/assembler.zig").Assembler.init(&cb), .{ .apple = true }));
        try t.expectEqual(@as(usize, 0), cb.offset());
        f.ret_shape = .i64x1;
    }
    if (opts.x86_64) {
        var b = @import("x86_64/builder.zig").Builder.init(t.allocator);
        defer b.deinit();
        try t.expectError(error.UnsupportedType, @import("x86_64/compiler.zig").lower(t.allocator, &f, &b, .{}));
        try t.expectEqual(@as(usize, 0), b.count());
        var b32 = @import("x86/builder.zig").Builder.init(t.allocator);
        defer b32.deinit();
        try t.expectError(error.UnsupportedType, @import("x86/compiler.zig").lower(t.allocator, &f, &b32, .{}));
        try t.expectEqual(@as(usize, 0), b32.count());
    }
    var cb = CodeBuffer.init(t.allocator);
    defer cb.deinit();
    try t.expectError(error.UnsupportedType, @import("riscv/compiler.zig").lower(t.allocator, &f, @import("riscv/assembler.zig").Assembler.init(&cb), .{}));
    try t.expectEqual(@as(usize, 0), cb.offset());
}

test "abi: opaque Apple D/Q transport all shapes with exact memory and calls" {
    if (!can_run or builtin.cpu.arch != .aarch64 or !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    inline for (.{
        .{ @Vector(8, u8), "i8x8", .{ 0xFC, 0x93, 0x78, 0x4B, 0x12, 0xA5, 0x80, 0xFF } },
        .{ @Vector(1, u64), "i64x1", .{0xFEDCBA9876543210} },
        .{ @Vector(16, u8), "i8x16", .{ 0xFF, 0x19, 0x38, 0x57, 0x76, 0x95, 0xB4, 0xD3, 0xF2, 0x11, 0x30, 0x4F, 0x6E, 0x8D, 0xAC, 0xCB } },
        .{ @Vector(8, u16), "i16x8", .{ 0xFFFF, 0x9876, 0xABCD, 0x1234, 0xF005, 0x8806, 0x7007, 0x6008 } },
        .{ @Vector(4, u16), "i16x4", .{ 0xFFFF, 0x9876, 0x8001, 0x1234 } },
        .{ @Vector(2, u32), "i32x2", .{ 0xFEDCBA98, 0x80000001 } },
    }) |item| {
        const V = item[0];
        const sh = item[1];
        const a: V = item[2];
        const b: V = @splat(7);
        const Case = struct {
            fn mix(x: V, y: V) callconv(.c) V {
                return x ^ y;
            }
        };
        for ([_]Spill{ .regs, .spill }) |sp| {
            var f = try ir.parse(t.allocator, "func turn 2 i64 v2i64 -> v2i64\nvector_abi\nvector_shape v1 " ++ sh ++ "\nvector_shape v2 " ++ sh ++ "\nvector_shape v3 " ++ sh ++ "\nvector_return " ++ sh ++ "\ne:\n  v2 = copy v1\n  store.v2i64 v0 8 v2\n  v3 = load.v2i64 v0 8\n  ret v3\n");
            defer f.deinit();
            var cb = CodeBuffer.init(t.allocator);
            defer cb.deinit();
            const fun = try compileFor(&f, &cb, sp);
            defer fun.release();
            const p = fun.ptr(*const fn (usize, V) callconv(.c) V);
            var storage: [40]u8 align(16) = @splat(0xA5);
            try t.expectEqual(a, p(@intFromPtr(&storage), a));
            const raw: [@sizeOf(V)]u8 = @bitCast(a);
            try t.expectEqualSlices(u8, &raw, storage[8 .. 8 + @sizeOf(V)]);
            for (storage[0..8]) |v| try t.expectEqual(@as(u8, 0xA5), v);
            for (storage[8 + @sizeOf(V) ..]) |v| try t.expectEqual(@as(u8, 0xA5), v);

            var caller = try parseWith("func call 3 i64 v2i64 v2i64 -> v2i64\nvector_abi\nvector_shape v1 " ++ sh ++ "\nvector_shape v2 " ++ sh ++ "\nvector_shape v3 " ++ sh ++ "\nvector_shape v4 " ++ sh ++ "\nvector_return " ++ sh ++ "\ne:\n  v3 = call.v2i64 *v0 v1 v2\n  v4 = call.v2i64 @0 v3 v1\n  ret v4\n", &.{@intFromPtr(&Case.mix)});
            defer caller.deinit();
            var ccb = CodeBuffer.init(t.allocator);
            defer ccb.deinit();
            const cf = try compileFor(&caller, &ccb, sp);
            defer cf.release();
            const q = cf.ptr(*const fn (usize, V, V) callconv(.c) V);
            try t.expectEqual(b, q(@intFromPtr(&Case.mix), a, b));
        }
    }
}

test "abi: opaque D/Q splat and exact bitwise runtime" {
    if (!can_run or builtin.cpu.arch != .aarch64 or !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    inline for (.{
        .{ @Vector(8, u8), "i8x8" },
        .{ @Vector(1, u64), "i64x1" },
        .{ @Vector(16, u8), "i8x16" },
        .{ @Vector(8, u16), "i16x8" },
        .{ @Vector(4, u16), "i16x4" },
        .{ @Vector(2, u32), "i32x2" },
    }) |item| {
        const V = item[0];
        const sh = item[1];
        const Lane = @typeInfo(V).vector.child;
        var f = try ir.parse(t.allocator, "func f 4 i64 i64 v2i64 v2i64 -> v2i64\nvector_abi\nvector_shape v2 " ++ sh ++ "\nvector_shape v3 " ++ sh ++ "\nvector_shape v4 " ++ sh ++ "\nvector_shape v5 " ++ sh ++ "\nvector_shape v6 " ++ sh ++ "\nvector_shape v7 " ++ sh ++ "\nvector_return " ++ sh ++ "\ne:\n  v4 = splat.v2i64 v1\n  store.v2i64 v0 0 v4\n  v5 = and.v2i64 v2 v3\n  store.v2i64 v0 16 v5\n  v6 = or.v2i64 v2 v3\n  store.v2i64 v0 32 v6\n  v7 = xor.v2i64 v4 v6\n  store.v2i64 v0 48 v7\n  ret v7\n");
        defer f.deinit();
        for ([_]Spill{ .regs, .spill }) |sp| {
            var cb = CodeBuffer.init(t.allocator);
            defer cb.deinit();
            const fun = try compileFor(&f, &cb, sp);
            defer fun.release();
            const p = fun.ptr(*const fn (usize, u64, V, V) callconv(.c) V);
            var rng = std.Random.DefaultPrng.init(2026);
            for ([_]u64{ 0, 1, 0x80, 0xFF, 0x8000, 0xFFFF, 0xFEDCBA9876543210, 0xFFFFFFFFFFFFFFFF }) |raw| {
                var ar: [@sizeOf(V)]u8 = undefined;
                var br: [@sizeOf(V)]u8 = undefined;
                rng.random().bytes(&ar);
                rng.random().bytes(&br);
                const a: V = @bitCast(ar);
                const b: V = @bitCast(br);
                const splat: V = @splat(@as(Lane, @truncate(raw)));
                const values = [_]V{ splat, a & b, a | b, splat ^ (a | b) };
                var bytes: [64]u8 align(16) = @splat(0xA5);
                try t.expectEqual(values[3], p(@intFromPtr(&bytes), raw, a, b));
                for (values, 0..) |v, i| {
                    const want: [@sizeOf(V)]u8 = @bitCast(v);
                    try t.expectEqualSlices(u8, &want, bytes[i * 16 ..][0..@sizeOf(V)]);
                    for (bytes[i * 16 ..][@sizeOf(V)..16]) |sentinel| try t.expectEqual(@as(u8, 0xA5), sentinel);
                }
            }
        }
    }
}

test "abi: opaque D/Q equality masks all lane bits in register and spill modes" {
    if (!can_run or builtin.cpu.arch != .aarch64 or !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    inline for (.{
        .{ @Vector(8, u8), "i8x8" },
        .{ @Vector(1, u64), "i64x1" },
        .{ @Vector(16, u8), "i8x16" },
        .{ @Vector(8, u16), "i16x8" },
        .{ @Vector(4, u16), "i16x4" },
        .{ @Vector(2, u32), "i32x2" },
    }) |item| {
        const V = item[0];
        const sh = item[1];
        const Lane = @typeInfo(V).vector.child;
        var f = try ir.parse(t.allocator, "func f 3 i64 v2i64 v2i64 -> v2i64\nvector_abi\nvector_shape v1 " ++ sh ++ "\nvector_shape v2 " ++ sh ++ "\nvector_shape v3 " ++ sh ++ "\nvector_shape v4 " ++ sh ++ "\nvector_shape v5 " ++ sh ++ "\nvector_return " ++ sh ++ "\ne:\n  v3 = fcmp.v2i64 eq v1 v2\n  store.v2i64 v0 0 v3\n  v4 = fcmp.v2i64 eq v1 v1\n  store.v2i64 v0 16 v4\n  v5 = and.v2i64 v3 v4\n  ret v5\n");
        defer f.deinit();
        for ([_]Spill{ .regs, .spill }) |sp| {
            var cb = CodeBuffer.init(t.allocator);
            defer cb.deinit();
            const fun = try compileFor(&f, &cb, sp);
            defer fun.release();
            const p = fun.ptr(*const fn (usize, V, V) callconv(.c) V);
            var rng = std.Random.DefaultPrng.init(15);
            for (0..@typeInfo(V).vector.len + 2) |position| {
                var raw: [@sizeOf(V)]u8 = undefined;
                rng.random().bytes(&raw);
                const a: V = @bitCast(raw);
                const Lanes = [@typeInfo(V).vector.len]Lane;
                const al: Lanes = @bitCast(a);
                var bl = al;
                if (position < al.len) {
                    bl[position] ^= @as(Lane, 1) << (@bitSizeOf(Lane) - 1);
                } else if (position == al.len) {
                    for (&bl) |*v| v.* = ~v.*;
                }
                const b: V = @bitCast(bl);
                var mask_lanes: Lanes = undefined;
                for (0..al.len) |i| mask_lanes[i] = if (al[i] == bl[i]) std.math.maxInt(Lane) else 0;
                const expected: V = @bitCast(mask_lanes);
                var bytes: [32]u8 align(16) = @splat(0xA5);
                try t.expectEqual(expected, p(@intFromPtr(&bytes), a, b));
                const mask: [@sizeOf(V)]u8 = @bitCast(expected);
                try t.expectEqualSlices(u8, &mask, bytes[0..@sizeOf(V)]);
                for (bytes[16 .. 16 + @sizeOf(V)]) |v| try t.expectEqual(@as(u8, 0xFF), v);
                for (bytes[@sizeOf(V)..16]) |v| try t.expectEqual(@as(u8, 0xA5), v);
                for (bytes[16 + @sizeOf(V) ..]) |v| try t.expectEqual(@as(u8, 0xA5), v);
            }
        }
    }
}

test "abi: opaque D/Q reduce all reads only each actual lane sign bit" {
    if (!can_run or builtin.cpu.arch != .aarch64 or !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    inline for (.{
        .{ @Vector(8, u8), "i8x8" },
        .{ @Vector(1, u64), "i64x1" },
        .{ @Vector(16, u8), "i8x16" },
        .{ @Vector(8, u16), "i16x8" },
        .{ @Vector(4, u16), "i16x4" },
        .{ @Vector(2, u32), "i32x2" },
    }) |item| {
        const V = item[0];
        const sh = item[1];
        const Lane = @typeInfo(V).vector.child;
        const Lanes = [@typeInfo(V).vector.len]Lane;
        const sign: Lane = @as(Lane, 1) << (@bitSizeOf(Lane) - 1);
        var f = try ir.parse(t.allocator, "func f 2 i64 v2i64\nvector_abi\nvector_shape v1 " ++ sh ++ "\ne:\n  v2 = reduce_all_sign.v2i64 v1\n  store.v2i64 v0 0 v1\n  ret v2\n");
        defer f.deinit();
        for ([_]Spill{ .regs, .spill }) |sp| {
            var cb = CodeBuffer.init(t.allocator);
            defer cb.deinit();
            const fun = try compileFor(&f, &cb, sp);
            defer fun.release();
            const p = fun.ptr(*const fn (usize, V) callconv(.c) u64);
            var rng = std.Random.DefaultPrng.init(41);
            for (0..@typeInfo(V).vector.len + 3) |position| {
                var lanes: Lanes = undefined;
                rng.random().bytes(std.mem.asBytes(&lanes));
                for (&lanes) |*x| x.* |= sign;
                if (position < lanes.len) {
                    lanes[position] = ~sign; // nonzero positive is false
                } else if (position == lanes.len) {
                    @memset(&lanes, sign); // sign bit alone is true
                } else if (position == lanes.len + 1) {
                    @memset(&lanes, 0);
                }
                const want: u64 = @intFromBool(for (lanes) |x| {
                    if ((x & sign) == 0) break false;
                } else true);
                const value: V = @bitCast(lanes);
                var storage: [24]u8 align(16) = @splat(0xA5);
                try t.expectEqual(want, p(@intFromPtr(&storage), value));
                const raw: [@sizeOf(V)]u8 = @bitCast(value);
                try t.expectEqualSlices(u8, &raw, storage[0..@sizeOf(V)]);
                for (storage[@sizeOf(V)..]) |x| try t.expectEqual(@as(u8, 0xA5), x);
            }
        }
    }
}

test "abi: opaque local calls preserve scalar pair and x8 indirect result" {
    if (!can_run or builtin.cpu.arch != .aarch64 or !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const D = @Vector(8, u8);
    const Q8 = @Vector(16, u8);
    const Out = extern struct { lo: u64, hi: u64, tail: u64, all: u64 };
    const Stock = struct {
        fn flipD(a: D) callconv(.c) D {
            return a ^ @as(D, @splat(0x80));
        }
        fn flipQ(a: Q8) callconv(.c) Q8 {
            return a ^ @as(Q8, @splat(0x80));
        }
    };
    var pair = try parseWith("func p 2 i64 i64 -> i64 i64\nvector_abi\nvector_shape v2 i8x8\nvector_shape v3 i8x8\ne:\n  v2 = load.v2i64 v0 0\n  v3 = call.v2i64 @0 v2\n  v4 = reduce_all_sign.v2i64 v3\n  ret2 v4 v1\n", &.{@intFromPtr(&Stock.flipD)});
    defer pair.deinit();
    var big = try parseWith("func s 3 i64 i64 i64 sret\nvector_abi\nvector_shape v3 i8x16\nvector_shape v4 i8x16\ne:\n  v3 = load.v2i64 v1 0\n  v4 = call.v2i64 @0 v3\n  store.v2i64 v0 0 v4\n  store v0 16 v2\n  v5 = reduce_all_sign.v2i64 v4\n  store v0 24 v5\n  ret v0\n", &.{@intFromPtr(&Stock.flipQ)});
    defer big.deinit();
    for ([_]Spill{ .regs, .spill }) |sp| {
        var pcb = CodeBuffer.init(t.allocator);
        defer pcb.deinit();
        const pf = try compileFor(&pair, &pcb, sp);
        defer pf.release();
        var bcb = CodeBuffer.init(t.allocator);
        defer bcb.deinit();
        const bf = try compileFor(&big, &bcb, sp);
        defer bf.release();
        const p = pf.ptr(*const fn (usize, i64) callconv(.c) I2);
        const q = bf.ptr(*const fn (usize, u64) callconv(.c) Out);
        const tail: u64 = 0xFEDCBA9876543210;
        var raw: [16]u8 align(16) = undefined;
        for (0..17) |pos| {
            for (&raw, 0..) |*x, i| x.* = @as(u8, @intCast(i * 7)) ^ (if (pos == i) @as(u8, 0x80) else 0);
            const out = q(@intFromPtr(&raw), tail);
            const expected: [2]u64 = @bitCast(Stock.flipQ(@bitCast(raw)));
            try t.expectEqual(expected[0], out.lo);
            try t.expectEqual(expected[1], out.hi);
            try t.expectEqual(tail, out.tail);
            try t.expectEqual(@as(u64, @intFromBool(pos == 16)), out.all);
            const got = p(@intFromPtr(&raw), @bitCast(tail));
            try t.expectEqual(@as(i64, @intFromBool(pos >= 8)), got.a);
            try t.expectEqual(@as(i64, @bitCast(tail)), got.b);
        }
    }
}

test "abi: vector arguments keep their places beside an indirect or pair result" {
    if (!can_run or builtin.cpu.arch != .aarch64 or !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    inline for (.{
        .{ @Vector(2, u64), "" },
        .{ @Vector(8, u8), "i8x8" },
        .{ @Vector(1, u64), "i64x1" },
        .{ @Vector(16, u8), "i8x16" },
        .{ @Vector(8, u16), "i16x8" },
        .{ @Vector(4, u16), "i16x4" },
        .{ @Vector(2, u32), "i32x2" },
    }) |item| {
        const V = item[0];
        const sh = item[1];
        const size = @sizeOf(V);
        const Vecs = [9][size]u8;
        const Result = extern struct { v: Vecs, a: u64, b: u64 };
        // Eight vectors fill v0..v7, so the f32 and the ninth vector go on the stack, where
        // the vector is aligned to its own size; the integers go on in x0.. past them.
        const Stock = struct {
            fn all(v0: V, v1: V, v2: V, v3: V, v4: V, v5: V, v6: V, v7: V, v8: V) Vecs {
                return .{ @bitCast(v0), @bitCast(v1), @bitCast(v2), @bitCast(v3), @bitCast(v4), @bitCast(v5), @bitCast(v6), @bitCast(v7), @bitCast(v8) };
            }
            fn big(a: u64, v0: V, v1: V, v2: V, v3: V, v4: V, v5: V, v6: V, v7: V, x: f32, v8: V, b: u64) callconv(.c) Result {
                return .{ .v = all(v0, v1, v2, v3, v4, v5, v6, v7, v8), .a = a, .b = b +% @as(u64, @intFromFloat(x)) };
            }
            fn pair(out: *Vecs, a: u64, v0: V, v1: V, v2: V, v3: V, v4: V, v5: V, v6: V, v7: V, x: f32, v8: V, b: u64) callconv(.c) I2 {
                out.* = all(v0, v1, v2, v3, v4, v5, v6, v7, v8);
                return .{ .a = @bitCast(a), .b = @bitCast(b +% @as(u64, @intFromFloat(x))) };
            }
        };
        const BigCall = fn (u64, V, V, V, V, V, V, V, V, f32, V, u64, usize) callconv(.c) Result;
        const PairCall = fn (*Vecs, u64, V, V, V, V, V, V, V, V, f32, V, u64, usize) callconv(.c) I2;

        // v0 is the result address or `out`, v1 `a`, v2..v9 and v11 the vectors, v10 the f32,
        // v12 `b`, and v13 the address a caller calls.
        const vecs = " v2i64 v2i64 v2i64 v2i64 v2i64 v2i64 v2i64 v2i64 f32 v2i64 i64";
        comptime var shapes: []const u8 = "vector_abi\n";
        comptime var stores: []const u8 = "";
        inline for (.{ 2, 3, 4, 5, 6, 7, 8, 9, 11 }, 0..) |v, i| {
            if (sh.len != 0) shapes = shapes ++ std.fmt.comptimePrint("vector_shape v{d} {s}\n", .{ v, sh });
            stores = stores ++ std.fmt.comptimePrint("  store.v2i64 v0 {d} v{d}\n", .{ i * size, v });
        }
        const take = shapes ++ "e:\n" ++ stores ++ "  v13 = cvt.i64.f32 v10\n  v14 = add v12 v13\n";
        const big_take = "func s 13 i64 i64" ++ vecs ++ " sret\n" ++ take ++
            std.fmt.comptimePrint("  store v0 {d} v1\n  store v0 {d} v14\n  ret v0\n", .{ 9 * size, 9 * size + 8 });
        const pair_take = "func p 13 i64 i64" ++ vecs ++ " -> i64 i64\n" ++ take ++ "  ret2 v1 v14\n";
        // The last vector and `b` live across the call and overwrite what it returned.
        const passed = " v0 v1 v2 v3 v4 v5 v6 v7 v8 v9 v10 v11 v12\n";
        const again = "  store.v2i64 v0 0 v11\n";

        var rng = std.Random.DefaultPrng.init(50);
        var v: [9]V = undefined;
        for (&v) |*x| {
            var raw: [size]u8 = undefined;
            rng.random().bytes(&raw);
            x.* = @bitCast(raw);
        }
        const a: u64 = 0xFEDCBA9876543210;
        const b: u64 = 0x8765432101234567;
        const want = Stock.big(a, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], 9.5, v[8], b);
        var want_call = want;
        want_call.v[0] = want.v[8];

        for ([_]Spill{ .regs, .spill }) |sp| {
            var bt = try ir.parse(t.allocator, big_take);
            defer bt.deinit();
            var bt_cb = CodeBuffer.init(t.allocator);
            defer bt_cb.deinit();
            const big_fn = try compileFor(&bt, &bt_cb, sp);
            defer big_fn.release();
            const big = big_fn.ptr(*const @TypeOf(Stock.big));
            try t.expectEqual(want, big(a, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], 9.5, v[8], b));

            var pt = try ir.parse(t.allocator, pair_take);
            defer pt.deinit();
            var pt_cb = CodeBuffer.init(t.allocator);
            defer pt_cb.deinit();
            const pair_fn = try compileFor(&pt, &pt_cb, sp);
            defer pair_fn.release();
            const pair = pair_fn.ptr(*const @TypeOf(Stock.pair));
            var out: Vecs = undefined;
            const got = pair(&out, a, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], 9.5, v[8], b);
            try t.expectEqual(want.v, out);
            try t.expectEqual(I2{ .a = @bitCast(want.a), .b = @bitCast(want.b) }, got);

            inline for (.{ "@0", "*v13" }) |callee| {
                var bc = try parseWith("func s 14 i64 i64" ++ vecs ++ " i64 sret\n" ++ shapes ++ "e:\n  v14 = call " ++ callee ++ " sret" ++ passed ++ again ++ "  ret v0\n", &.{@intFromPtr(&Stock.big)});
                defer bc.deinit();
                var bc_cb = CodeBuffer.init(t.allocator);
                defer bc_cb.deinit();
                const bc_fn = try compileFor(&bc, &bc_cb, sp);
                defer bc_fn.release();

                var pc = try parseWith("func p 14 i64 i64" ++ vecs ++ " i64 -> i64 i64\n" ++ shapes ++ "e:\n  v14, v15 = call.i64.i64 " ++ callee ++ passed ++ again ++ "  v16 = add v15 v12\n  ret2 v14 v16\n", &.{@intFromPtr(&Stock.pair)});
                defer pc.deinit();
                var pc_cb = CodeBuffer.init(t.allocator);
                defer pc_cb.deinit();
                const pc_fn = try compileFor(&pc, &pc_cb, sp);
                defer pc_fn.release();

                for ([_]usize{ @intFromPtr(&Stock.big), @intFromPtr(big) }) |f|
                    try t.expectEqual(want_call, bc_fn.ptr(*const BigCall)(a, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], 9.5, v[8], b, f));
                for ([_]usize{ @intFromPtr(&Stock.pair), @intFromPtr(pair) }) |f| {
                    const r = pc_fn.ptr(*const PairCall)(&out, a, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], 9.5, v[8], b, f);
                    try t.expectEqual(want_call.v, out);
                    try t.expectEqual(I2{ .a = @bitCast(want.a), .b = @bitCast(want.b +% b) }, r);
                }
            }
        }
    }
}

test "abi: opaque vector arguments keep their places beside a pair result with a float" {
    if (!can_run or builtin.cpu.arch != .aarch64 or !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    inline for (.{
        .{ @Vector(8, u8), "i8x8" },
        .{ @Vector(1, u64), "i64x1" },
        .{ @Vector(16, u8), "i8x16" },
        .{ @Vector(8, u16), "i16x8" },
        .{ @Vector(4, u16), "i16x4" },
        .{ @Vector(2, u32), "i32x2" },
    }) |item| {
        const V = item[0];
        const size = @sizeOf(V);
        const Out = extern struct { first: [size]u8 align(16), last: [size]u8 align(16), a: f64 align(16), n: i64, kept: [size]u8 };
        const shapes = "vector_abi\nvector_shape v1 " ++ item[1] ++ "\nvector_shape v4 " ++ item[1] ++ "\ne:\n";
        const params = " i64 v2i64 f64 i64 v2i64";
        // The f64 comes in d1 and leaves in d0 (or d1), where the first vector (or the f64 itself) came in.
        inline for (.{
            .{ "f64", "i64", "v2 v3", "v5", "v6" },
            .{ "i64", "f64", "v3 v2", "v6", "v5" },
        }) |kinds| {
            const take = "func p 5" ++ params ++ " -> " ++ kinds[0] ++ " " ++ kinds[1] ++ "\n" ++ shapes ++
                "  store.v2i64 v0 0 v1\n  store.v2i64 v0 16 v4\n  ret2 " ++ kinds[2] ++ "\n";
            // The last vector lives across the call, whose results are stored by their kinds.
            const pass = "func c 5" ++ params ++ " -> i64\n" ++ shapes ++
                "  v5, v6 = call." ++ kinds[0] ++ "." ++ kinds[1] ++ " @0 v0 v1 v2 v3 v4\n" ++
                "  store.f64 v0 32 " ++ kinds[3] ++ "\n  store v0 40 " ++ kinds[4] ++ "\n  store.v2i64 v0 48 v4\n  ret v3\n";
            for ([_]Spill{ .regs, .spill }) |sp| {
                var callee = try ir.parse(t.allocator, take);
                defer callee.deinit();
                var callee_cb = CodeBuffer.init(t.allocator);
                defer callee_cb.deinit();
                const callee_fn = try compileFor(&callee, &callee_cb, sp);
                defer callee_fn.release();
                var caller = try parseWith(pass, &.{@intFromPtr(callee_fn.ptr(*const fn () callconv(.c) void))});
                defer caller.deinit();
                var caller_cb = CodeBuffer.init(t.allocator);
                defer caller_cb.deinit();
                const caller_fn = try compileFor(&caller, &caller_cb, sp);
                defer caller_fn.release();
                var raw: [2][size]u8 = undefined;
                for (std.mem.asBytes(&raw), 1..) |*x, i| x.* = @intCast(i * 7);
                var out: Out = undefined;
                const call = caller_fn.ptr(*const fn (*Out, V, f64, i64, V) callconv(.c) i64);
                try t.expectEqual(@as(i64, -77), call(&out, @bitCast(raw[0]), 1.625, -77, @bitCast(raw[1])));
                try t.expectEqual(raw[0], out.first);
                try t.expectEqual(raw[1], out.last);
                try t.expectEqual(@as(f64, 1.625), out.a);
                try t.expectEqual(@as(i64, -77), out.n);
                try t.expectEqual(raw[1], out.kept);
            }
        }
    }
    // Two floats are a C struct in d0 and d1, so the compiler of this test checks the registers.
    var two = try ir.parse(t.allocator, "func p 4 v2i64 f64 v2i64 f64 -> f64 f64\nvector_abi\nvector_shape v0 i8x16\nvector_shape v2 i8x16\ne:\n  ret2 v3 v1\n");
    defer two.deinit();
    for ([_]Spill{ .regs, .spill }) |sp| {
        var cb = CodeBuffer.init(t.allocator);
        defer cb.deinit();
        const f = try compileFor(&two, &cb, sp);
        defer f.release();
        const V = @Vector(16, u8);
        const got = f.ptr(*const fn (V, f64, V, f64) callconv(.c) F2)(@splat(1), 2.5, @splat(3), 4.5);
        try t.expectEqual(F2{ .a = 4.5, .b = 2.5 }, got);
    }
}
