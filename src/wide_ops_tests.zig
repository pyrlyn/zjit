//! The machine integer, bit, compare, select and indexed memory ops of the native x86-64 and
//! AArch64 compilers, run against `ir.interpret`: every op on edge values with each operand in a register
//! or constant, and random programs, all under spill pressure and without the optional CPU features.
const std = @import("std");
const builtin = @import("builtin");
const ir = @import("core/ir.zig");
const CodeBuffer = @import("core/code_buffer.zig").CodeBuffer;
const JitRuntime = @import("core/jit_runtime.zig");
const t = std.testing;

const x64 = builtin.cpu.arch == .x86_64;
pub const native = x64 or builtin.cpu.arch == .aarch64;
pub const C = if (x64) @import("x86_64/compiler.zig") else @import("aarch64/compiler.zig");

fn x64Bit(r: @import("x86_64/assembler.zig").Gp) u32 {
    return @as(u32, 1) << @backingInt(r);
}
pub const all: []const C.Options = if (x64) &.{
    .{},
    .{ .allocatable = x64Bit(.rbx), .fp_allocatable = 1 },
    .{ .allocatable = x64Bit(.rcx) | x64Bit(.rdx), .fp_allocatable = 0b11 },
    .{ .allocatable = x64Bit(.rax) | x64Bit(.rsi) | x64Bit(.r12), .split = false, .split_at_calls = false },
    .{ .algo = .graph },
    .{ .allocatable = x64Bit(.rcx) | x64Bit(.rdi) | x64Bit(.rbx), .algo = .graph },
    .{ .shorten_branches = false, .bit_counts = false, .bmi2 = false },
} else if (native) &.{
    .{},
    .{ .allocatable = 1 << 19, .fp_allocatable = 1 },
    .{ .allocatable = (1 << 0) | (1 << 9), .fp_allocatable = (1 << 16) | (1 << 17) },
    .{ .allocatable = (1 << 1) | (1 << 2) | (1 << 20) | (1 << 21), .fp_allocatable = (1 << 3) | (1 << 29) },
} else &.{};

pub const edges = [_]i64{
    0,                     1,           -1,   std.math.minInt(i64), std.math.maxInt(i64), 0x7fffffff, 0x80000000, -0x80000000, -0x80000001, 0xffffffff,
    0x100000000,           31,          32,   33,                   63,                   64,         65,         127,         -64,         3,
    0x123456789,           -0x12345678, 0x80, 0xff80,               4095,                 0xfff000,   7,          10,          1000,        0x5_0000_0000,
    0x7fff_0000_0000_0001,
};

/// Any NaN equals any NaN of the same width.
fn same(a: u64, b: u64) bool {
    if (a == b) return true;
    if (std.math.isNan(@as(f64, @bitCast(a))) and std.math.isNan(@as(f64, @bitCast(b)))) return true;
    for ([_]u6{ 0, 32 }) |sh| {
        const p: u32 = @truncate(a >> sh);
        const q: u32 = @truncate(b >> sh);
        if (p != q and !(std.math.isNan(@as(f32, @bitCast(p))) and std.math.isNan(@as(f32, @bitCast(q))))) return false;
    }
    return true;
}

/// Runs `f(memory, a, b)` for every input under every option set against the interpreter.
fn check(f: *const ir.Func, inputs: []const [2]i64, init: []const u64) !void {
    const n = init.len;
    const got_mem = try t.allocator.alloc(u64, n);
    defer t.allocator.free(got_mem);
    // The interpreter runs once per input, on the same addresses as the compiled code.
    const wants = try t.allocator.alloc(u64, inputs.len * (n + 1));
    defer t.allocator.free(wants);
    for (inputs, 0..) |in, i| {
        @memcpy(got_mem, init);
        wants[i * (n + 1)] = @bitCast(try ir.interpret(f, &.{ @bitCast(@intFromPtr(got_mem.ptr)), in[0], in[1] }, 1 << 20));
        @memcpy(wants[i * (n + 1) + 1 ..][0..n], got_mem);
    }
    for (all, 0..) |o, oi| {
        var cb = CodeBuffer.init(t.allocator);
        defer cb.deinit();
        _ = C.compile(t.allocator, f, &cb, o) catch |err| switch (err) {
            // `popcnt` and the float roundings have no sequence without the CPU feature.
            error.UnsupportedType => if (x64 and usesFeature(f, o)) continue else return err,
            else => return err,
        };
        const fun = try JitRuntime.add(&cb);
        defer fun.release();
        for (inputs, 0..) |in, i| {
            const want: i64 = @bitCast(wants[i * (n + 1)]);
            const want_mem = wants[i * (n + 1) + 1 ..][0..n];
            @memcpy(got_mem, init);
            const got = fun.ptr(*const fn (i64, i64, i64) callconv(.c) i64)(@bitCast(@intFromPtr(got_mem.ptr)), in[0], in[1]);
            var ok = same(@bitCast(got), @bitCast(want));
            for (got_mem, want_mem) |g, w| ok = ok and same(g, w);
            if (ok) continue;
            std.debug.print("options #{d}, input {any}: got {d} want {d}\n", .{ oi, in, got, want });
            for (got_mem, want_mem, 0..) |g, w, j| if (!same(g, w)) std.debug.print("  mem[{d}] got 0x{x} want 0x{x}\n", .{ j, g, w });
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(t.allocator);
            try f.print(t.allocator, &out);
            std.debug.print("{s}\n", .{out.items});
            return error.TestUnexpectedResult;
        }
    }
}
fn usesFeature(f: *const ir.Func, o: C.Options) bool {
    const h = @import("x86_64/cpu.zig").host();
    const sse41 = o.sse41 orelse if (h) |c| c.contains(.SSE4_1) else false;
    const bits = o.bit_counts orelse if (h) |c| c.contains(.LZCNT) and c.contains(.BMI) and c.contains(.POPCNT) else false;
    const sse42 = o.sse42 orelse if (h) |c| @import("x86_64/sse_ops.zig").needed.subsetOf(c) else false;
    for (f.blocks.items) |b| for (b.ops.items) |op| switch (op) {
        .un => |u| switch (u.op) {
            .popcnt, .popcnt32 => if (!bits) return true,
            .ceil, .floor, .trunc, .nearest => if (!sse41) return true,
            else => {},
        },
        .vconst, .vun, .vbin, .vshuf, .vsel => if (!sse42) return true,
        else => {},
    };
    return false;
}
pub fn checkSrc(src: []const u8, inputs: []const [2]i64, init: []const u64) !void {
    var f = try ir.parse(t.allocator, src);
    defer f.deinit();
    // The text form keeps every field of the new ops.
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    try f.print(t.allocator, &out);
    var g = try ir.parse(t.allocator, out.items);
    defer g.deinit();
    var again: std.ArrayList(u8) = .empty;
    defer again.deinit(t.allocator);
    try g.print(t.allocator, &again);
    try t.expectEqualStrings(out.items, again.items);
    try check(&g, inputs, init);
}

fn traps(op: ir.IntOp, a: i64, b: i64) bool {
    const a32: i32 = @truncate(a);
    const b32: i32 = @truncate(b);
    return switch (op) {
        .sdiv32, .srem32 => b32 == 0 or (a32 == std.math.minInt(i32) and b32 == -1),
        .udiv32, .urem32 => b32 == 0,
        .udiv, .urem => b == 0,
        else => false,
    };
}

pub const Text = struct {
    out: std.ArrayList(u8) = .empty,
    pub fn line(s: *Text, comptime fmt: []const u8, args: anytype) !void {
        try s.out.print(t.allocator, fmt ++ "\n", args);
    }
};

/// `op vA vB` with both operands in registers, `b` constant, `a` constant: the operands stay live, the
/// result also overwrites each operand.
fn binary(name: []const u8, k: i64, s: *Text) !void {
    s.out.clearRetainingCapacity();
    try s.line("func f 3\nb0:\n  v3 = const {d}", .{k});
    const div = std.mem.indexOf(u8, name, "div") != null or std.mem.indexOf(u8, name, "rem") != null;
    for ([_][2]u32{ .{ 1, 2 }, .{ 1, 3 }, .{ 3, 2 }, .{ 1, 1 } }, 0..) |p, i| {
        if (i == 3 and div) continue; // x / x may trap
        try s.line("  v{d} = {s} v{d} v{d}", .{ 4 + i, name, p[0], p[1] });
        try s.line("  store v0 {d} v{d}", .{ 8 * i, 4 + i });
    }
    try s.line("  v8 = copy v1\n  v9 = copy v2\n  v8 = {s} v8 v2\n  v9 = {s} v1 v9", .{ name, name });
    try s.line("  store v0 40 v8\n  store v0 48 v9\n  v10 = xor v1 v2\n  store v0 56 v10\n  ret v4", .{});
}

test "wide ops: integer ops, compares and selects on edge values, in registers and constant" {
    if (!native) return error.SkipZigTest;
    var s: Text = .{};
    defer s.out.deinit(t.allocator);
    const init: [8]u64 = @splat(0);
    var inputs: std.ArrayList([2]i64) = .empty;
    defer inputs.deinit(t.allocator);
    for (std.enums.values(ir.IntOp)) |op| for (edges, 0..) |k, ki| {
        // Every pair of edge values over the constants, a quarter of them with each.
        inputs.clearRetainingCapacity();
        for (edges, 0..) |a, ai| for (edges, 0..) |b, bi| if ((ai + bi + ki) % 4 != 0) continue else if (!traps(op, a, b) and !traps(op, a, k) and !traps(op, k, b)) try inputs.append(t.allocator, .{ a, b });
        if (inputs.items.len == 0) continue;
        try binary(@tagName(op), k, &s);
        try checkSrc(s.out.items, inputs.items, &init);
    };
    for (std.enums.values(ir.CondCode)) |cc| for ([_][]const u8{ "cmp", "cmp32" }) |mn| for (edges, 0..) |k, ki| {
        inputs.clearRetainingCapacity();
        for (edges, 0..) |a, ai| for (edges, 0..) |b, bi| if ((ai + bi + ki) % 4 == 0) try inputs.append(t.allocator, .{ a, b });
        var name: [16]u8 = undefined;
        try binary(try std.fmt.bufPrint(&name, "{s} {s}", .{ mn, @tagName(cc) }), k, &s);
        try checkSrc(s.out.items, inputs.items, &init);
        // The flags of the compare feed a select and a branch, both ways round.
        s.out.clearRetainingCapacity();
        try s.line("func f 3\nb0:\n  v3 = const {d}\n  v4 = const 0\n  v5 = const 77", .{k});
        inline for (.{ .{ 1, 2, 1, 5 }, .{ 1, 3, 4, 1 }, .{ 3, 2, 2, 1 }, .{ 2, 1, 5, 4 } }, 0..) |p, i| {
            try s.line("  v{d} = {s} {s} v{d} v{d}\n  v{d} = sel v{d} v{d} v{d}\n  store v0 {d} v{d}", .{ 10 + i, mn, @tagName(cc), p[0], p[1], 20 + i, 10 + i, p[2], p[3], 8 * i, 20 + i });
        }
        try s.line("  v30 = {s} {s} v1 v2\n  cbr ne v30 v4 b1 b2\nb1:\n  store v0 40 v5\n  br b2\nb2:\n  v31 = {s} {s} v1 v3\n  cbr eq v31 v4 b3 b4\nb3:\n  store v0 48 v5\n  br b4\nb4:", .{ mn, @tagName(cc), mn, @tagName(cc) });
        try s.line("  {s} {s} v1 v2 b5 b6\nb5:\n  store v0 56 v5\n  br b6\nb6:\n  {s} {s} v3 v2 b7 b8\nb7:\n  ret v5\nb8:\n  ret v1", .{ if (mn.len == 3) "cbr" else "cbr32", @tagName(cc), if (mn.len == 3) "cbr" else "cbr32", @tagName(cc) });
        try checkSrc(s.out.items, inputs.items, &init);
    };
}

test "wide ops: one-operand integer ops, bit casts and float ops" {
    if (!native) return error.SkipZigTest;
    var s: Text = .{};
    defer s.out.deinit(t.allocator);
    var inputs: std.ArrayList([2]i64) = .empty;
    defer inputs.deinit(t.allocator);
    for (edges) |a| try inputs.append(t.allocator, .{ a, 5 });
    for (0..64) |i| try inputs.append(t.allocator, .{ @bitCast(@as(u64, 1) << @intCast(i)), 5 });
    const f64s = [_]f64{ 0.0, -0.0, 0.5, -0.5, 1.5, 2.5, -2.5, 0.49999999999999994, 4503599627370497.5, 1e300, -1e300, 5e-324, std.math.inf(f64), -std.math.inf(f64), std.math.nan(f64), 3.999, -3.999, 2147483648.5 };
    for (f64s) |v| try inputs.append(t.allocator, .{ @bitCast(v), @as(u32, @bitCast(@as(f32, @floatCast(v)))) });
    const init: [8]u64 = @splat(0);
    for (std.enums.values(ir.UnOp)) |op| {
        const n = @tagName(op);
        if (op.isInt()) {
            for ([_]i64{ 0, -1, 0x80, 0x8000_0000, 0x1_0000_0000 }) |k| {
                s.out.clearRetainingCapacity();
                try s.line("func f 3\nb0:\n  v3 = const {d}\n  v4 = {s} v1\n  v5 = {s} v3\n  store v0 0 v4\n  store v0 8 v5\n  store v0 16 v1\n  v1 = {s} v1\n  ret v1", .{ k, n, n, n });
                try checkSrc(s.out.items, inputs.items, &init);
            }
            continue;
        }
        for ([_][]const u8{ "f64", "f32" }, [_]u32{ 1, 2 }) |ty, v| {
            s.out.clearRetainingCapacity();
            try s.line("func f 3\nb0:\n  v3 = frombits.{s} v{d}\n  v6 = const 4607182418800017408\n  v7 = frombits.{s} v6", .{ ty, v, ty });
            if (op == .frombits) {
                try s.line("  v4 = add.{s} v3 v7\n  store.{s} v0 0 v4\n  store.{s} v0 8 v3\n  ret v1", .{ ty, ty, ty });
            } else if (op == .bits) {
                try s.line("  v4 = bits.{s} v3\n  v5 = bits.{s} v7\n  store v0 0 v4\n  store v0 8 v5\n  ret v4", .{ ty, ty });
            } else {
                try s.line("  v4 = {s}.{s} v3\n  store.{s} v0 0 v4\n  store.{s} v0 8 v3\n  v3 = {s}.{s} v3\n  store.{s} v0 16 v3\n  v5 = bits.{s} v3\n  ret v5", .{ n, ty, ty, ty, n, ty, ty, ty });
            }
            try checkSrc(s.out.items, inputs.items, &init);
        }
    }
}

test "wide ops: float compares feed selects and branches, unordered included" {
    if (!native) return error.SkipZigTest;
    var s: Text = .{};
    defer s.out.deinit(t.allocator);
    const vals = [_]f64{ 0.0, -0.0, 1.0, -1.0, 2.5, std.math.inf(f64), std.math.nan(f64) };
    var init: [16]u64 = @splat(0);
    init[8] = @bitCast(@as(f64, 9.25));
    init[9] = @bitCast(@as(f64, -7.5));
    for ([_][]const u8{ "f64", "f32" }) |ty| {
        var inputs: std.ArrayList([2]i64) = .empty;
        defer inputs.deinit(t.allocator);
        for (vals) |a| for (vals) |b| try inputs.append(t.allocator, if (ty[1] == '6') .{ @bitCast(a), @bitCast(b) } else .{ @as(u32, @bitCast(@as(f32, @floatCast(a)))), @as(u32, @bitCast(@as(f32, @floatCast(b)))) });
        for (std.enums.values(ir.FCond)) |cc| {
            const c = @tagName(cc);
            s.out.clearRetainingCapacity();
            try s.line("func f 3\nb0:\n  v3 = const 0\n  v4 = const 77\n  v5 = frombits.{s} v1\n  v6 = frombits.{s} v2\n  v7 = load.{s} v0 64\n  v8 = load.{s} v0 72", .{ ty, ty, ty, ty });
            // The result takes a register of its own, the first or the second value's.
            try s.line("  v9 = fcmp.{s} {s} v5 v6\n  v10 = sel v9 v1 v2\n  store v0 0 v10", .{ ty, c });
            try s.line("  v9 = fcmp.{s} {s} v5 v6\n  v11 = sel v9 v3 v4\n  store v0 8 v11", .{ ty, c });
            try s.line("  v12 = copy v1\n  v13 = fcmp.{s} {s} v5 v6\n  v12 = sel v13 v12 v2\n  store v0 16 v12", .{ ty, c });
            try s.line("  v14 = copy v1\n  v15 = fcmp.{s} {s} v5 v6\n  v14 = sel v15 v2 v14\n  store v0 24 v14", .{ ty, c });
            try s.line("  v16 = fcmp.{s} {s} v5 v6\n  v17 = sel.{s} v16 v7 v8\n  store.{s} v0 32 v17", .{ ty, c, ty, ty });
            try s.line("  v18 = fcmp.{s} {s} v5 v6\n  v7 = sel.{s} v18 v8 v7\n  store.{s} v0 40 v7", .{ ty, c, ty, ty });
            try s.line("  v19 = fcmp.{s} {s} v5 v6\n  v8 = sel.{s} v19 v8 v5\n  store.{s} v0 48 v8", .{ ty, c, ty, ty });
            try s.line("  v20 = fcmp.{s} {s} v5 v6\n  cbr ne v20 v3 b1 b2\nb1:\n  store v0 80 v4\n  br b2\nb2:\n  v21 = fcmp.{s} {s} v6 v5\n  cbr eq v21 v3 b3 b4\nb3:\n  store v0 88 v4\n  br b5\nb4:\n  store v0 96 v4\n  br b5\nb5:", .{ ty, c, ty, c });
            try s.line("  v22 = fcmp.{s} {s} v5 v6\n  store v0 104 v22\n  cbr ne v22 v3 b6 b6\nb6:\n  v23 = fcmp.{s} {s} v5 v5\n  cbr eq v23 v3 b7 b7\nb7:\n  ret v22", .{ ty, c, ty, c });
            try checkSrc(s.out.items, inputs.items, &init);
        }
    }
}

test "wide ops: indexed loads and stores of every width, constant index, base and value" {
    if (!native) return error.SkipZigTest;
    var s: Text = .{};
    defer s.out.deinit(t.allocator);
    var init: [32]u64 = undefined;
    for (&init, 0..) |*w, i| w.* = 0x8182_8384_8586_8788 *% (2 * i + 1);
    const loads = [_][]const u8{ "", ".u8", ".s8", ".u16", ".s16", ".u32", ".s32", ".f32", ".f64" };
    const stores = [_][]const u8{ "", ".i8", ".i16", ".i32", ".f32", ".f64" };
    const inputs = [_][2]i64{ .{ 0, 0 }, .{ 8, -1 }, .{ 13, 0x1234_5678_9abc_def0 } };
    for ([_]i32{ 0, 16, -8, 100_000 }) |disp| {
        // v5 + v6 + disp is an address in the memory at v0 + 64 + v1.
        for (loads) |l| {
            const float = l.len == 4 and l[1] == 'f';
            s.out.clearRetainingCapacity();
            try s.line("func f 3\nb0:\n  v3 = const {d}\n  v4 = const 64\n  v5 = sub v0 v3\n  v6 = add v1 v4\n  v7 = loadx{s} v5 v6 {d}\n  v8 = loadx{s} v5 v4 {d}", .{ disp, l, disp, l, disp });
            const st = if (float) l else "";
            try s.line("  store{s} v0 0 v7\n  store{s} v0 8 v8\n  store v0 16 v5\n  v6 = loadx v5 v6 {d}\n  ret v6", .{ st, st, disp });
            // (v5 is an address, different in each memory: subtract it again.)
            const txt = try std.mem.replaceOwned(u8, t.allocator, s.out.items, "  store v0 16 v5\n", "  v9 = sub v5 v0\n  store v0 16 v9\n");
            defer t.allocator.free(txt);
            try checkSrc(txt, &inputs, &init);
        }
        for (stores) |l| {
            const float = l.len == 4 and l[1] == 'f';
            s.out.clearRetainingCapacity();
            try s.line("func f 3\nb0:\n  v3 = const {d}\n  v4 = const 64\n  v5 = sub v0 v3\n  v6 = add v1 v4\n  v10 = const 0\n  v11 = const -2\n  v12 = const 1311768467463790320", .{disp});
            if (float) {
                try s.line("  v7 = frombits{s} v2\n  storex{s} v5 v6 {d} v7\n  storex{s} v5 v4 {d} v7", .{ l, l, disp + 16, l, disp + 32 });
            } else for ([_]u32{ 2, 10, 11, 12 }, 0..) |v, i| {
                try s.line("  storex{s} v5 v6 {d} v{d}\n  storex{s} v5 v4 {d} v{d}", .{ l, disp + 16 * @as(i32, @intCast(i)), v, l, disp + 64 + 16 * @as(i32, @intCast(i)), v });
            }
            try s.line("  v9 = sub v5 v0\n  v9 = add v9 v6\n  v9 = xor v9 v2\n  ret v9", .{});
            try checkSrc(s.out.items, &inputs, &init);
        }
    }
}

/// Random programs over i64, f64 and f32 vregs that mix the new ops with the old ones, forward
/// branches and bounded back edges.
const Fuzz = struct {
    rng: std.Random,
    s: *Text,
    /// The next vreg that one op defines and the next one reads.
    fresh: u32 = 100,

    fn int(z: *Fuzz) u32 {
        return z.rng.intRangeAtMost(u32, 1, 14);
    }
    fn f64v(z: *Fuzz) u32 {
        return z.rng.intRangeAtMost(u32, 15, 18);
    }
    fn f32v(z: *Fuzz) u32 {
        return z.rng.intRangeAtMost(u32, 32, 34);
    }
    fn one(z: *Fuzz, comptime T: type) []const u8 {
        return @tagName(z.rng.enumValue(T));
    }
    fn imm(z: *Fuzz) i64 {
        return if (z.rng.boolean()) edges[z.rng.uintLessThan(usize, edges.len)] else z.rng.intRangeAtMost(i64, -300, 300);
    }
    fn op(z: *Fuzz) !void {
        const s = z.s;
        const d = z.int();
        const a = z.int();
        const b = z.int();
        const wide = z.rng.boolean();
        const ty: []const u8 = if (wide) "f64" else "f32";
        const fa = if (wide) z.f64v() else z.f32v();
        const fb = if (wide) z.f64v() else z.f32v();
        const fd = if (wide) z.f64v() else z.f32v();
        switch (z.rng.uintLessThan(u32, 28)) {
            0, 1 => try s.line("  v{d} = const {d}", .{ d, z.imm() }),
            2...6 => {
                const o = z.rng.enumValue(ir.IntOp);
                if (!o.isDiv()) return s.line("  v{d} = {s} v{d} v{d}", .{ d, @tagName(o), a, b });
                // A divisor of 1..255, or a constant that never traps.
                if (z.rng.boolean()) {
                    try s.line("  v30 = const 255\n  v30 = and v{d} v30\n  v31 = const 1\n  v30 = or v30 v31\n  v{d} = {s} v{d} v30", .{ b, d, @tagName(o), a });
                } else {
                    const ks = [_]i64{ 1, 2, 3, 7, 8, 10, 1 << 31, 0xffff_fff9, 1 << 20 };
                    try s.line("  v30 = const {d}\n  v{d} = {s} v{d} v30", .{ ks[z.rng.uintLessThan(usize, ks.len)], d, @tagName(o), a });
                }
            },
            7, 8 => {
                const o = z.rng.enumValue(ir.UnOp);
                if (o.isInt()) return s.line("  v{d} = {s} v{d}", .{ d, @tagName(o), a });
                if (o == .bits) return s.line("  v{d} = bits.{s} v{d}", .{ d, ty, fa });
                try s.line("  v{d} = {s}.{s} v{d}", .{ fd, @tagName(o), ty, if (o == .frombits) a else fa });
            },
            9 => try s.line("  v{d} = cmp{s} {s} v{d} v{d}", .{ d, if (wide) "" else "32", z.one(ir.CondCode), a, b }),
            10, 11 => try s.line("  v29 = cmp{s} {s} v{d} v{d}\n  v{d} = sel v29 v{d} v{d}", .{ if (wide) "" else "32", z.one(ir.CondCode), a, b, d, z.int(), z.int() }),
            12 => try s.line("  v28 = fcmp.{s} {s} v{d} v{d}\n  v{d} = sel v28 v{d} v{d}", .{ ty, z.one(ir.FCond), fa, fb, d, a, b }),
            13 => try s.line("  v27 = fcmp.{s} {s} v{d} v{d}\n  v{d} = sel.{s} v27 v{d} v{d}", .{ ty, z.one(ir.FCond), fa, fb, fd, ty, fa, if (wide) z.f64v() else z.f32v() }),
            14 => try s.line("  v{d} = sel.{s} v{d} v{d} v{d}", .{ fd, ty, a, fa, fb }),
            15, 16 => {
                const l = [_][]const u8{ "", ".u8", ".s8", ".u16", ".s16", ".u32", ".s32" };
                try s.line("  v30 = const 127\n  v30 = and v{d} v30\n  v{d} = loadx{s} v0 v30 {d}", .{ a, d, l[z.rng.uintLessThan(usize, l.len)], z.rng.uintLessThan(u32, 100) });
            },
            17, 18 => {
                const l = [_][]const u8{ "", ".i8", ".i16", ".i32" };
                try s.line("  v30 = const 127\n  v30 = and v{d} v30\n  storex{s} v0 v30 {d} v{d}", .{ a, l[z.rng.uintLessThan(usize, l.len)], z.rng.uintLessThan(u32, 100), b });
            },
            19 => try s.line("  v30 = const 127\n  v30 = and v{d} v30\n  v{d} = loadx.{s} v0 v30 {d}", .{ a, fd, ty, z.rng.uintLessThan(u32, 100) }),
            20 => try s.line("  v30 = const 127\n  v30 = and v{d} v30\n  storex.{s} v0 v30 {d} v{d}", .{ a, ty, z.rng.uintLessThan(u32, 100), fa }),
            21 => try s.line("  v{d} = {s}.{s} v{d} v{d}", .{ fd, ([_][]const u8{ "add", "sub", "mul", "div" })[z.rng.uintLessThan(usize, 4)], ty, fa, fb }),
            22 => try s.line("  v{d} = call {d} v{d} v{d} v{d}", .{ d, @intFromPtr(&callee), a, b, z.int() }),
            23, 24, 25 => {
                // A load that only the op after it reads, at times with a constant in between.
                const l = [_][]const u8{ "", ".u8", ".s8", ".u16", ".s16", ".u32", ".s32" };
                const v = z.fresh;
                z.fresh += 2;
                const float = z.rng.uintLessThan(u32, 4) == 0;
                const how = if (float) try std.fmt.allocPrint(t.allocator, ".{s}", .{ty}) else try t.allocator.dupe(u8, l[z.rng.uintLessThan(usize, l.len)]);
                defer t.allocator.free(how);
                if (z.rng.boolean()) {
                    try s.line("  v30 = const 127\n  v30 = and v{d} v30\n  v{d} = loadx{s} v0 v30 {d}", .{ a, v, how, z.rng.uintLessThan(u32, 100) });
                } else try s.line("  v{d} = load{s} v0 {d}", .{ v, how, z.rng.uintLessThan(u32, 200) });
                if (float) {
                    const p = if (z.rng.boolean()) [2]u32{ v, fb } else [2]u32{ fb, v };
                    if (z.rng.boolean()) return s.line("  v{d} = fcmp.{s} {s} v{d} v{d}\n  v{d} = sel v{d} v{d} v{d}", .{ v + 1, ty, z.one(ir.FCond), p[0], p[1], d, v + 1, a, b });
                    return s.line("  v{d} = {s}.{s} v{d} v{d}", .{ fd, ([_][]const u8{ "add", "sub", "mul", "div" })[z.rng.uintLessThan(usize, 4)], ty, p[0], p[1] });
                }
                const other = if (z.rng.boolean()) b else other: {
                    try s.line("  v{d} = const {d}", .{ v + 1, z.imm() });
                    break :other v + 1;
                };
                const p = if (z.rng.boolean()) [2]u32{ v, other } else [2]u32{ other, v };
                if (z.rng.boolean()) return s.line("  v29 = cmp{s} {s} v{d} v{d}\n  v{d} = sel v29 v{d} v{d}", .{ if (wide) "" else "32", z.one(ir.CondCode), p[0], p[1], d, a, b });
                try s.line("  v{d} = {s} v{d} v{d}", .{ d, ([_][]const u8{ "add", "sub", "mul", "and", "or", "xor", "add32", "sub32", "mul32" })[z.rng.uintLessThan(usize, 9)], p[0], p[1] });
            },
            26 => {
                // Compares with 0 what an op has just computed.
                try s.line("  v{d} = {s} v{d} v{d}\n  v31 = const 0\n  v29 = cmp{s} {s} v{d} v31\n  v{d} = sel v29 v{d} v{d}", .{ d, ([_][]const u8{ "add", "sub", "and", "or", "xor", "shl", "add32", "sub32", "shr32", "sar" })[z.rng.uintLessThan(usize, 10)], a, b, if (wide) "" else "32", z.one(ir.CondCode), d, z.int(), a, b });
            },
            else => try s.line("  v{d} = {s} v{d} v{d}", .{ d, ([_][]const u8{ "add", "sub", "mul", "and", "or", "xor", "shl", "shr", "sar" })[z.rng.uintLessThan(usize, 9)], a, b }),
        }
    }
    fn callee(a: i64, b: i64, c: i64) callconv(.c) i64 {
        return a *% 3 +% (b ^ c);
    }
    fn program(z: *Fuzz) !void {
        const s = z.s;
        s.out.clearRetainingCapacity();
        const blocks = z.rng.intRangeAtMost(u32, 2, 7);
        try s.line("func f 3\nb0:\n  v24 = const 0\n  v25 = const 1\n  v26 = const 3", .{});
        for (3..15) |v| if (z.rng.boolean()) try s.line("  v{d} = const {d}", .{ v, z.imm() }) else try s.line("  v{d} = load v0 {d}", .{ v, 8 * z.rng.uintLessThan(u32, 16) });
        for (15..19) |v| try s.line("  v{d} = load.f64 v0 {d}", .{ v, 8 * z.rng.uintLessThan(u32, 16) });
        for (32..35) |v| try s.line("  v{d} = load.f32 v0 {d}", .{ v, 4 * z.rng.uintLessThan(u32, 32) });
        for (0..blocks) |bi| {
            if (bi != 0) try s.line("b{d}:", .{bi});
            for (0..z.rng.intRangeAtMost(u32, 3, 12)) |_| try z.op();
            if (bi + 1 == blocks) break;
            const far = z.rng.intRangeAtMost(u32, @intCast(bi + 1), blocks - 1);
            switch (z.rng.uintLessThan(u32, 6)) {
                0 => if (bi > 0) try s.line("  v24 = add v24 v25\n  cbr lt v24 v26 b{d} b{d}", .{ z.rng.intRangeAtMost(u32, 1, @intCast(bi)), bi + 1 }) else try s.line("  br b1", .{}),
                1 => try s.line("  cbr32 {s} v{d} v{d} b{d} b{d}", .{ z.one(ir.CondCode), z.int(), z.int(), far, bi + 1 }),
                2 => try s.line("  v31 = const 0\n  v29 = cmp32 {s} v{d} v{d}\n  cbr {s} v29 v31 b{d} b{d}", .{ z.one(ir.CondCode), z.int(), z.int(), if (z.rng.boolean()) "ne" else "eq", bi + 1, far }),
                3 => try s.line("  v31 = const 0\n  v29 = fcmp.f64 {s} v{d} v{d}\n  cbr {s} v29 v31 b{d} b{d}", .{ z.one(ir.FCond), z.f64v(), z.f64v(), if (z.rng.boolean()) "ne" else "eq", far, bi + 1 }),
                4 => {
                    try s.out.print(t.allocator, "  brtable v{d}", .{if (z.rng.boolean()) z.int() else 24});
                    for (0..z.rng.intRangeAtMost(usize, 1, 9)) |_| try s.out.print(t.allocator, " b{d}", .{z.rng.intRangeAtMost(u32, @intCast(bi + 1), blocks - 1)});
                    try s.line("", .{});
                },
                else => try s.line("  cbr {s} v{d} v{d} b{d} b{d}", .{ z.one(ir.CondCode), z.int(), z.int(), bi + 1, far }),
            }
        }
        for (1..15) |v| try s.line("  store v0 {d} v{d}", .{ 256 + 8 * v, v });
        for (15..19) |v| try s.line("  store.f64 v0 {d} v{d}", .{ 256 + 8 * v, v });
        for (32..35) |v| try s.line("  store.f32 v0 {d} v{d}", .{ 256 + 8 * (v - 13), v });
        try s.line("  ret v{d}", .{z.int()});
    }
};

test "wide ops: random programs match the interpreter" {
    if (!native) return error.SkipZigTest;
    var s: Text = .{};
    defer s.out.deinit(t.allocator);
    var prng = std.Random.DefaultPrng.init(0x71de);
    const rng = prng.random();
    var mem: [64]u64 = undefined;
    for (0..600) |_| {
        var z: Fuzz = .{ .rng = rng, .s = &s };
        try z.program();
        for (&mem) |*w| w.* = switch (rng.uintLessThan(u32, 3)) {
            0 => @bitCast(edges[rng.uintLessThan(usize, edges.len)]),
            1 => @bitCast(@as(f64, @floatFromInt(rng.intRangeAtMost(i32, -100, 100))) / 4),
            else => rng.int(u64),
        };
        try checkSrc(s.out.items, &.{ .{ 7, -3 }, .{ std.math.minInt(i64), 64 }, .{ rng.int(i32), rng.int(i64) } }, &mem);
    }
}
