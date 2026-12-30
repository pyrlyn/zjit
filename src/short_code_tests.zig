//! Ways of the native x86-64 compiler to need fewer instructions: an op that reads its operand from memory
//! itself, a branch on the flags an earlier op left, shifts and rotates that leave their operands alone, and
//! results of a call that go straight to their registers. Every form runs against `ir.interpret` with values
//! at the edges of what the short form can do, under the option sets of `wide_ops_tests.zig`.
const std = @import("std");
const builtin = @import("builtin");
const ir = @import("core/ir.zig");
const CodeBuffer = @import("core/code_buffer.zig").CodeBuffer;
const JitRuntime = @import("core/jit_runtime.zig");
const wide = @import("wide_ops_tests.zig");
const Text = wide.Text;
const checkSrc = wide.checkSrc;
const t = std.testing;

const conds = std.enums.values(ir.CondCode);
const fconds = std.enums.values(ir.FCond);
const loads = [_][]const u8{ "", ".u8", ".s8", ".u16", ".s16", ".u32", ".s32" };

/// A line per value of `out`: 8 bytes each from `at` on.
fn keep(s: *Text, at: *u32, v: u32) !void {
    try s.line("  store v0 {d} v{d}", .{ at.*, v });
    at.* += 8;
}

test "short code: an op does the load of its operand, every width and op, result in an address register" {
    if (!wide.native) return error.SkipZigTest;
    var s: Text = .{};
    defer s.out.deinit(t.allocator);
    const mem: [48]u64 = @splat(0x8182_8384_8586_8788);
    for (loads) |l| for ([_][]const u8{ "add", "sub", "mul", "and", "or", "xor", "add32", "sub32", "mul32" }) |op| {
        s.out.clearRetainingCapacity();
        var at: u32 = 64;
        // The loaded value comes from the inputs; v5 = 8 and v6 = v0 + 8 are addresses.
        try s.line("func f 3\nb0:\n  store v0 0 v1\n  store v0 8 v2\n  v5 = const 8\n  v6 = add v0 v5\n  v7 = and v2 v5", .{});
        // Second operand, first operand, both, with the result in a register of its own.
        try s.line("  v10 = load{s} v0 0\n  v11 = {s} v2 v10", .{ l, op });
        try keep(&s, &at, 11);
        try s.line("  v12 = load{s} v0 8\n  v13 = {s} v12 v1", .{ l, op });
        try keep(&s, &at, 13);
        try s.line("  v14 = load{s} v0 8\n  v15 = {s} v14 v14", .{ l, op });
        try keep(&s, &at, 15);
        // Indexed, by a register and by a constant.
        try s.line("  v16 = loadx{s} v0 v7 0\n  v17 = {s} v2 v16", .{ l, op });
        try keep(&s, &at, 17);
        try s.line("  v18 = loadx{s} v0 v5 0\n  v19 = {s} v18 v1", .{ l, op });
        try keep(&s, &at, 19);
        // The result replaces the other operand, the base and the index.
        try s.line("  v20 = copy v1\n  v21 = load{s} v0 8\n  v20 = {s} v20 v21", .{ l, op });
        try keep(&s, &at, 20);
        try s.line("  v22 = copy v6\n  v23 = load{s} v22 0\n  v22 = {s} v1 v23", .{ l, op });
        try keep(&s, &at, 22);
        try s.line("  v24 = copy v7\n  v25 = loadx{s} v0 v24 0\n  v24 = {s} v25 v1", .{ l, op });
        try keep(&s, &at, 24);
        // A constant in between, one that is the operand, and one that replaces the base.
        try s.line("  v26 = load{s} v0 8\n  v27 = const 77\n  v28 = {s} v1 v26\n  v28 = xor v28 v27", .{ l, op });
        try keep(&s, &at, 28);
        try s.line("  v29 = load{s} v0 8\n  v30 = const 1311768467463790320\n  v31 = {s} v29 v30", .{ l, op });
        try keep(&s, &at, 31);
        try s.line("  v32 = copy v6\n  v33 = load{s} v32 0\n  v32 = const 5\n  v34 = {s} v1 v33\n  v34 = add v34 v32", .{ l, op });
        try keep(&s, &at, 34);
        try s.line("  v41 = const 8\n  v42 = loadx{s} v0 v41 0\n  v41 = const 0\n  v43 = {s} v1 v42", .{ l, op });
        try keep(&s, &at, 43);
        // Read twice, and not by the next op.
        try s.line("  v35 = load{s} v0 8\n  v36 = {s} v1 v35\n  v37 = xor v36 v35", .{ l, op });
        try keep(&s, &at, 37);
        try s.line("  v38 = load{s} v0 8\n  store v0 8 v1\n  v39 = {s} v1 v38", .{ l, op });
        try keep(&s, &at, 39);
        try s.line("  v40 = xor v1 v2\n  v40 = add v40 v7\n  ret v40", .{});
        try checkSrc(s.out.items, &.{ .{ 0, 0 }, .{ -1, 8 }, .{ 0x1234_5678_9abc_def0, -0x7f }, .{ 0x7fff_ffff, 0x8000_0000 }, .{ std.math.minInt(i64), 0xffff_8001 } }, &mem);
    };
}

test "short code: a load that the next op does not read stays where it is" {
    if (!wide.native) return error.SkipZigTest;
    var s: Text = .{};
    defer s.out.deinit(t.allocator);
    const mem: [24]u64 = @splat(0x3ff8_0000_4020_0000);
    // Any op the load could be part of, on two other values or on one that is loaded too.
    for ([_][]const u8{
        "v20 = add v1 v2",
        "v20 = mul v1 v10",
        "v20 = and v10 v2",
        "v20 = sub v1 v10",
        "v20 = add32 v1 v2",
        "v20 = mul32 v10 v2",
        "v20 = sub32 v1 v10",
        "v20 = cmp lt v1 v2",
        "v20 = cmp32 gt v1 v10",
        "v20 = cmp eq v10 v2",
        "v21 = add.f64 v11 v12\n  store.f64 v0 32 v21\n  v20 = load v0 32",
        "v21 = mul.f64 v11 v12\n  store.f64 v0 32 v21\n  v20 = load v0 32",
        "v21 = sub.f64 v11 v12\n  store.f64 v0 32 v21\n  v20 = load v0 32",
        "v21 = div.f64 v11 v11\n  store.f64 v0 32 v21\n  v20 = load v0 32",
        "v21 = fcmp.f64 lt v11 v12\n  v20 = sel v21 v1 v2",
        "v21 = fcmp.f64 ge v11 v12\n  v20 = sel v21 v1 v2",
        "cbr lt v1 v2 b1 b2\nb1:\n  v20 = const 1\n  br b3\nb2:\n  v20 = const 2\n  br b3\nb3:",
        "cbr32 ne v1 v10 b1 b2\nb1:\n  v20 = const 1\n  br b3\nb2:\n  v20 = const 2\n  br b3\nb3:",
    }) |op| for ([_][]const u8{ "load v0 0", "load.u32 v0 0", "load.f64 v0 0", "loadx.f64 v0 v13 0" }) |l| {
        s.out.clearRetainingCapacity();
        const f = std.mem.indexOf(u8, l, "f64") != null;
        try s.line("func f 3\nb0:\n  store v0 0 v1\n  v13 = and v2 v2\n  v13 = xor v13 v2\n  v10 = load v0 8\n  v11 = load.f64 v0 16\n  v12 = load.f64 v0 24", .{});
        try s.line("  v30 = {s}\n  {s}", .{ l, op });
        try s.line("  store v0 0 v2\n{s}", .{if (f) "  v31 = add.f64 v30 v12\n  store.f64 v0 40 v31" else "  store v0 40 v30"});
        try s.line("  v11 = add.f64 v11 v12\n  store.f64 v0 48 v11\n  store v0 56 v10\n  ret v20", .{});
        try checkSrc(s.out.items, &.{ .{ 0, 0 }, .{ 7, -3 }, .{ -1, 0x3ff8_0000_4020_0000 } }, &mem);
    };
}

/// Values around every bound of a narrow immediate.
const bounds = [_]i64{
    0,              1,                -1,                   0x7f,                 0x80,        -0x80,       -0x81,        0xff,         0x100,       0xff7f,      0xff80,      0xffff,
    0x10000,        0x7fff,           0x8000,               -0x8000,              0x7fff_ffff, 0x8000_0000, -0x8000_0000, -0x8000_0001, 0xffff_ffff, 0xffff_ff80, 0xffff_ff7f, 0x1_0000_0000,
    0x7f_0000_00ff, 0x1234_5678_0080, std.math.minInt(i64), std.math.maxInt(i64),
};

test "short code: a loaded value compared in memory, every width, condition and constant" {
    if (!wide.native) return error.SkipZigTest;
    var s: Text = .{};
    defer s.out.deinit(t.allocator);
    var inputs: [bounds.len][2]i64 = undefined;
    for (&inputs, bounds, 0..) |*in, k, i| in.* = .{ k, bounds[(i * 7 + 3) % bounds.len] };
    const mem: [8]u64 = @splat(0);
    for (loads) |l| for ([_][]const u8{ "", "32" }) |w| for (bounds) |k| {
        s.out.clearRetainingCapacity();
        try s.line("func f 3\ne:\n  store v0 0 v1\n  v3 = const {d}\n  v4 = const 0\n  br b0", .{k});
        for (conds, 0..) |c, i| {
            // Vregs of its own for every load: a second definition of one counts as another reader.
            const n: u32 = @intCast(10 + 10 * i);
            // For a `sel`, with the constant first; for a branch; with a register.
            try s.line("b{d}:\n  v{d} = load{s} v0 0\n  v6 = cmp{s} {t} v3 v{d}\n  v7 = sel v6 v1 v2", .{ i, n, l, w, c, n });
            try s.line("  v4 = add v4 v4\n  v4 = xor v4 v7\n  v{d} = load{s} v0 0\n  cbr{s} {t} v{d} v3 t{d} b{d}", .{ n + 1, l, w, c, n + 1, i, i + 1 });
            try s.line("t{d}:\n  v9 = const 3\n  v4 = mul v4 v9\n  v{d} = load{s} v0 0\n  cbr{s} {t} v2 v{d} u{d} b{d}", .{ i, n + 2, l, w, c, n + 2, i, i + 1 });
            // The value of the compare, also in the register of the address.
            try s.line("u{d}:\n  v{d} = load{s} v0 0\n  v{d} = cmp{s} {t} v{d} v3\n  v{d} = copy v0\n  v{d} = load{s} v{d} 0\n  v{d} = cmp{s} {t} v{d} v3", .{ i, n + 3, l, n + 4, w, c, n + 3, n + 5, n + 6, l, n + 5, n + 5, w, c, n + 6 });
            try s.line("  v4 = add v4 v{d}\n  v4 = add v4 v4\n  v4 = add v4 v{d}", .{ n + 4, n + 5 });
            // A constant that is another one before the load.
            try s.line("  v8 = const 7\n  v{d} = load{s} v0 0\n  v8 = const {d}\n  v{d} = cmp{s} {t} v{d} v8\n  v4 = add v4 v4\n  v4 = add v4 v{d}\n  br b{d}", .{ n + 7, l, k, n + 8, w, c, n + 7, n + 8, i + 1 });
        }
        try s.line("b{d}:\n  ret v4", .{conds.len});
        try checkSrc(s.out.items, &inputs, &mem);
    };
}

test "short code: float ops and compares do the load of their operand" {
    if (!wide.native) return error.SkipZigTest;
    var s: Text = .{};
    defer s.out.deinit(t.allocator);
    const values = [_]f64{ 0, -0.0, 1.5, -2.25, 1e30, std.math.inf(f64), -std.math.inf(f64), std.math.nan(f64) };
    for ([_][]const u8{ "f32", "f64" }) |ty| {
        const f32s = ty[1] == '3';
        for (values) |x| for (values) |y| {
            var mem: [80]u64 = @splat(0);
            for ([_]f64{ x, y }, 0..) |v, i| mem[i] = if (f32s) @as(u32, @bitCast(@as(f32, @floatCast(v)))) else @bitCast(v);
            s.out.clearRetainingCapacity();
            var at: u32 = 64;
            try s.line("func f 3\nb0:\n  v3 = load.{s} v0 0\n  v4 = load.{s} v0 8\n  v5 = const 8\n  v6 = const 0", .{ ty, ty });
            for ([_][]const u8{ "add", "sub", "mul", "div" }, 0..) |op, i| {
                const v: u32 = @intCast(10 + 10 * i);
                try s.line("  v{d} = load.{s} v0 8\n  v{d} = {s}.{s} v3 v{d}\n  store.{s} v0 {d} v{d}", .{ v, ty, v + 1, op, ty, v, ty, at, v + 1 });
                try s.line("  v{d} = loadx.{s} v0 v5 0\n  v{d} = {s}.{s} v{d} v3\n  store.{s} v0 {d} v{d}", .{ v + 2, ty, v + 3, op, ty, v + 2, ty, at + 8, v + 3 });
                try s.line("  v{d} = copy v3\n  v{d} = load.{s} v0 8\n  v{d} = {s}.{s} v{d} v{d}\n  store.{s} v0 {d} v{d}", .{ v + 4, v + 5, ty, v + 4, op, ty, v + 4, v + 5, ty, at + 16, v + 4 });
                try s.line("  v{d} = load.{s} v0 8\n  v{d} = {s}.{s} v{d} v{d}\n  store.{s} v0 {d} v{d}", .{ v + 6, ty, v + 7, op, ty, v + 6, v + 6, ty, at + 24, v + 7 });
                at += 32;
            }
            try s.line("  br c0", .{});
            for (fconds, 0..) |c, i| {
                const n: u32 = @intCast(60 + 10 * i);
                try s.line("c{d}:\n  v{d} = load.{s} v0 8\n  v{d} = fcmp.{s} {t} v3 v{d}\n  v{d} = sel v{d} v1 v2\n  v6 = add v6 v6\n  v6 = xor v6 v{d}", .{ i, n, ty, n + 1, ty, c, n, n + 2, n + 1, n + 2 });
                try s.line("  v{d} = load.{s} v0 0\n  v{d} = fcmp.{s} {t} v{d} v4\n  v{d} = const 0\n  cbr ne v{d} v{d} t{d} c{d}", .{ n + 3, ty, n + 4, ty, c, n + 3, n + 5, n + 4, n + 5, i, i + 1 });
                try s.line("t{d}:\n  v{d} = load.{s} v0 8\n  v{d} = fcmp.{s} {t} v3 v{d}\n  v6 = add v6 v{d}\n  br c{d}", .{ i, n + 6, ty, n + 7, ty, c, n + 6, n + 7, i + 1 });
            }
            try s.line("c{d}:\n  store.{s} v0 48 v4\n  ret v6", .{ fconds.len, ty });
            try checkSrc(s.out.items, &.{.{ 5, 9 }}, &mem);
        };
    }
}

test "short code: compares with 0 after the op that set the flags, both widths, every condition" {
    if (!wide.native) return error.SkipZigTest;
    var s: Text = .{};
    defer s.out.deinit(t.allocator);
    const mem: [64]u64 = @splat(0x8000_0000_0000_0001);
    const ops = [_][]const u8{ "add", "sub", "and", "or", "xor", "mul", "shl", "shr", "sar", "add32", "sub32", "mul32", "shl32", "shr32", "sar32", "rotl32", "rotr32", "rotl", "rotr" };
    const ks = [_]i64{ 0, 1, 4, 31, 32, 63, 64, -1, -16, 0xff, 0xffff, 0x7fff_ffff, 0x8000_0000 };
    // What happens between the op and the compare.
    const between = [_][]const u8{
        "",
        "  store v0 8 v3\n",
        "  v8 = copy v3\n  v3 = copy v8\n",
        "  v8 = load v0 16\n  v7 = xor v7 v8\n",
        "  v8 = load.s32 v0 16\n  store v0 24 v8\n",
        "  v8 = add v3 v1\n  store v0 24 v8\n",
        "  v8 = rotl v1 v9\n  store v0 24 v8\n",
        "  v8 = shl v1 v2\n  store v0 24 v8\n",
        "  v3 = load v0 0\n",
        "  v3 = copy v1\n",
        "  v3 = shl v1 v2\n",
        "  v3 = rotl v1 v9\n",
        "  v3 = sext8 v3\n",
        "  v3 = zext32 v3\n",
    };
    for (ops, 0..) |op, oi| for ([_]?i64{null} ++ ks[0..].*, 0..) |k, ki| {
        s.out.clearRetainingCapacity();
        try s.line("func f 3\ne:\n  v5 = const 0\n  v7 = const 0\n  v9 = const 13\n  v4 = const {d}\n  br b0", .{k orelse 0});
        var n: usize = 0;
        for ([_][]const u8{ "", "32" }) |w| for (conds) |c| {
            const mid = between[(oi * 3 + ki * 5 + n) % between.len];
            try s.line("b{d}:\n  v3 = {s} v1 v{d}\n{s}  v10 = cmp{s} {t} v3 v5\n  v6 = sel v10 v1 v2\n  v7 = add v7 v7\n  v7 = xor v7 v6", .{ n, op, if (k == null) @as(u32, 2) else 4, mid, w, c });
            // The same through a branch, with the 0 first, and a truth value.
            try s.line("  v3 = {s} v1 v{d}\n{s}  cbr{s} {t} v5 v3 t{d} b{d}", .{ op, if (k == null) @as(u32, 2) else 4, mid, w, c, n, n + 1 });
            try s.line("t{d}:\n  v3 = {s} v1 v{d}\n  v11 = sel v3 v7 v2\n  v7 = add v7 v11\n  br b{d}", .{ n, op, if (k == null) @as(u32, 2) else 4, n + 1 });
            n += 1;
        };
        try s.line("b{d}:\n  store v0 40 v3\n  ret v7", .{n});
        try checkSrc(s.out.items, &.{ .{ 0, 0 }, .{ 5, -5 }, .{ 0x8000_0000, 0x8000_0000 }, .{ -0x8000_0000, 1 }, .{ std.math.maxInt(i64), 1 }, .{ std.math.minInt(i64), std.math.minInt(i64) }, .{ 0x7fff_ffff, 33 }, .{ 0x1_0000_0000, 64 } }, &mem);
    };
}

test "short code: rotates and shifts into another register, masks as extensions" {
    if (!wide.native) return error.SkipZigTest;
    var s: Text = .{};
    defer s.out.deinit(t.allocator);
    const mem: [32]u64 = @splat(0);
    for ([_][]const u8{ "shl", "shr", "sar", "shl32", "shr32", "sar32", "rotl32", "rotr32", "rotl", "rotr", "and" }) |op| for ([_]i64{ 0, 1, 31, 32, 33, 63, 64, 65, -1, 0xff, 0xffff, 0xffff_ffff }) |k| {
        s.out.clearRetainingCapacity();
        var at: u32 = 0;
        try s.line("func f 3\nb0:\n  v3 = const {d}\n  v4 = const -81985529216486896", .{k});
        try s.line("  v5 = {s} v1 v3\n  v6 = {s} v1 v2\n  v7 = {s} v4 v2\n  v8 = {s} v2 v1\n  v9 = copy v1\n  v9 = {s} v9 v2\n  v10 = copy v2\n  v10 = {s} v1 v10\n  v11 = {s} v1 v1", .{ op, op, op, op, op, op, op });
        for (5..12) |v| try keep(&s, &at, @intCast(v));
        try s.line("  v12 = xor v1 v2\n  ret v12", .{});
        try checkSrc(s.out.items, &.{ .{ 0x1234_5678_9abc_def0, 7 }, .{ -2, 32 }, .{ 0x8000_0000, 63 }, .{ std.math.minInt(i64), 129 } }, &mem);
    };
}

const Pair = extern struct { a: i64, b: i64 };
fn pairOf(a: i64, b: i64, c: i64) callconv(.c) Pair {
    return .{ .a = a *% 3 +% b, .b = b *% 5 +% c };
}

test "short code: the results of a call and the values kept across it" {
    if (!wide.native) return error.SkipZigTest;
    var s: Text = .{};
    defer s.out.deinit(t.allocator);
    var rng = std.Random.DefaultPrng.init(3);
    const r = rng.random();
    // Up to 12 values live across calls whose results replace some of them, are dropped or are swapped.
    for (0..60) |round| {
        const n = 2 + round % 11;
        s.out.clearRetainingCapacity();
        try s.line("func f 3 i64 i64 i64 -> i64\nb0:\n  v3 = const {d}", .{@intFromPtr(&pairOf)});
        for (0..n) |i| try s.line("  v{d} = const {d}\n  v{d} = mul v1 v{d}\n  v{d} = xor v{d} v2", .{ 10 + i, 2 * i + 3, 10 + i, 10 + i, 10 + i, 10 + i });
        var v: [12]i64 = undefined;
        for (v[0..n], 0..) |*x, i| x.* = (7 *% @as(i64, @intCast(2 * i + 3))) ^ -9;
        for (0..6) |_| {
            const a = r.uintLessThan(usize, n);
            const b = r.uintLessThan(usize, n);
            const c = r.uintLessThan(usize, n);
            const d = r.uintLessThan(usize, n);
            const e = (d + 1 + r.uintLessThan(usize, n - 1)) % n;
            const q = pairOf(v[a], v[b], v[c]);
            // The callee in a register, or a constant.
            const how: []const u8 = if (r.boolean()) "*v3 " else "*v4 ";
            if (how[2] == '4') try s.line("  v4 = load v0 0", .{});
            switch (r.uintLessThan(u32, 3)) {
                0 => {
                    try s.line("  v{d}, v{d} = call.i64.i64 {s}v{d} v{d} v{d}", .{ 10 + d, 10 + e, how, 10 + a, 10 + b, 10 + c });
                    v[d] = q.a;
                    v[e] = q.b;
                },
                1 => {
                    try s.line("  v{d}, v40 = call.i64.i64 {s}v{d} v{d} v{d}", .{ 10 + d, how, 10 + a, 10 + b, 10 + c });
                    v[d] = q.a;
                },
                else => {
                    try s.line("  v41, v{d} = call.i64.i64 {s}v{d} v{d} v{d}\n  v{d} = add v{d} v41", .{ 10 + d, how, 10 + a, 10 + b, 10 + c, 10 + d, 10 + d });
                    v[d] = q.a +% q.b;
                },
            }
        }
        try s.line("  v5 = const 31\n  v6 = const 0", .{});
        var want: i64 = 0;
        for (0..n) |i| {
            try s.line("  v6 = mul v6 v5\n  v6 = add v6 v{d}", .{10 + i});
            want = want *% 31 +% v[i];
        }
        try s.line("  ret v6", .{});
        var f = try ir.parse(t.allocator, s.out.items);
        defer f.deinit();
        const at: usize = @intFromPtr(&pairOf);
        for (wide.all, 0..) |o, oi| {
            var cb = CodeBuffer.init(t.allocator);
            defer cb.deinit();
            _ = try wide.C.compile(t.allocator, &f, &cb, o);
            const fun = try JitRuntime.add(&cb);
            defer fun.release();
            const got = fun.ptr(*const fn (*const usize, i64, i64) callconv(.c) i64)(&at, 7, -9);
            if (got == want) continue;
            std.debug.print("options #{d}: got {d} want {d}\n{s}\n", .{ oi, got, want, s.out.items });
            return error.TestUnexpectedResult;
        }
    }
}

fn expectCode(src: []const u8, want: []const u8) !void {
    const x64 = @import("x86_64/compiler.zig");
    var f = try ir.parse(t.allocator, src);
    defer f.deinit();
    var cb = CodeBuffer.init(t.allocator);
    defer cb.deinit();
    _ = try x64.compile(t.allocator, &f, &cb, .{ .bmi2 = true });
    const got = try std.fmt.allocPrint(t.allocator, "{x}", .{cb.code()});
    defer t.allocator.free(got);
    try t.expectEqualStrings(want, got);
}

test "short code: the instructions" {
    // The registers are those of the System V arguments.
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const f = "func f 3\nb0:\n";
    try expectCode(f ++ "  v3 = load v0 8\n  v4 = add v1 v3\n  ret v4\n", "4889f048034708c3");
    try expectCode(f ++ "  v3 = load.u32 v0 8\n  v4 = add32 v3 v1\n  ret v4\n", "4889f0034708c3");
    try expectCode(f ++ "  v3 = load.u8 v0 0\n  v4 = const 200\n  cbr lt v3 v4 b1 b2\nb1:\n  ret v1\nb2:\n  ret v2\n", "803fc873044889f0c34889d0c3");
    try expectCode(f ++ "  v3 = sub v1 v2\n  v4 = const 0\n  cbr eq v3 v4 b1 b2\nb1:\n  ret v1\nb2:\n  ret v3\n", "4889f04829d075044889f0c3c3");
    try expectCode(f ++ "  v3 = const 7\n  v4 = rotl32 v1 v3\n  v5 = shl v4 v2\n  v6 = add v5 v1\n  ret v6\n", "c4637bf0c619c442e9f7c0498d0430c3");
    try expectCode(f ++ "  v3 = const 255\n  v4 = and v1 v3\n  ret v4\n", "400fb6c6c3");
    try expectCode("func f 2 i64 f64 -> f64\nb0:\n  v2 = load.f64 v0 8\n  v3 = mul.f64 v2 v1\n  ret v3\n", "f20f594708c3");
    try expectCode(f ++ "  v3 = call *v2 v1 v0\n  v4 = add v3 v3\n  ret v4\n", "4883ec084989fa4889f74c89d631c0ffd24801c04883c408c3");
    try expectCode(f ++ "  v3, v4 = call.i64.i64 *v2 v1 v0\n  v5 = sub v4 v3\n  ret v5\n", "4883ec084989fa4889f74c89d631c0ffd248f7d84801d04883c408c3");
}
