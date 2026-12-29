//! The machine vector ops (`vconst`, `vun`, `vbin`, `vshuf`, `vsel`) of the native x86-64 and AArch64
//! compilers against `ir.interpret`: every op and lane type on edge values with the operands in registers,
//! spilled, the same and overwritten, every shuffle form, and random programs. The meaning of the ops
//! itself is pinned by a table of known results.
const std = @import("std");
const ir = @import("core/ir.zig");
const wide = @import("wide_ops_tests.zig");
const vo = ir.vec_ops;
const t = std.testing;
const Text = wide.Text;
const checkSrc = wide.checkSrc;

fn vec(comptime T: type, v: [@divExact(16, @sizeOf(T))]T) u128 {
    return @bitCast(v);
}

test "vector ops: known results" {
    const e = t.expectEqual;
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    // Integer lanes, wrapping and saturating.
    const a8 = vec(i8, .{ 127, -128, 1, -1, 0, 100, -100, 50, 5, 6, 7, 8, 9, 10, 11, 12 });
    const b8 = vec(i8, .{ 1, -1, 2, 1, 0, 100, -100, -50, 1, 1, 1, 1, 1, 1, 1, 1 });
    try e(vec(i8, .{ -128, 127, 3, 0, 0, -56, 56, 0, 6, 7, 8, 9, 10, 11, 12, 13 }), vo.evalBin(.add, .i8, 0, a8, b8));
    try e(vec(i8, .{ 127, -128, 3, 0, 0, 127, -128, 0, 6, 7, 8, 9, 10, 11, 12, 13 }), vo.evalBin(.add_sat_s, .i8, 0, a8, b8));
    try e(vec(u16, .{ 0, 5, 0, 0, 0, 0, 0, 0xffff }), vo.evalBin(.sub_sat_u, .i16, 0, vec(u16, .{ 1, 7, 0, 0, 0, 0, 0, 0xffff }), vec(u16, .{ 2, 2, 0, 0, 0, 0, 1, 0 })));
    try e(vec(u16, .{ 2, 0x8000, 0, 0, 0, 0, 0, 0xffff }), vo.evalBin(.avg_u, .i16, 0, vec(u16, .{ 1, 0xffff, 0, 0, 0, 0, 0, 0xffff }), vec(u16, .{ 2, 0, 0, 0, 0, 0, 0, 0xffff })));
    try e(vec(i8, .{ 127, -128, 0, 1, 2, 3, 4, 5, 127, 127, 127, 127, -128, -128, -128, -128 }), vo.evalBin(.pack_s, .i16, 0, vec(i16, .{ 300, -300, 0, 1, 2, 3, 4, 5 }), vec(i16, .{ 128, 127, 1000, 32767, -128, -129, -1000, -32768 })));
    try e(vec(u8, .{ 255, 0, 0, 1, 2, 3, 4, 5, 128, 127, 255, 255, 0, 0, 0, 0 }), vo.evalBin(.pack_u, .i16, 0, vec(i16, .{ 300, -300, 0, 1, 2, 3, 4, 5 }), vec(i16, .{ 128, 127, 1000, 32767, -128, -129, -1000, -32768 })));
    try e(vec(u32, .{ 0x8000_0000, 11, 0, 0 }), vo.evalBin(.dot, .i16, 0, vec(i16, .{ -32768, -32768, 1, 2, 0, 0, 0, 0 }), vec(i16, .{ -32768, -32768, 3, 4, 0, 0, 0, 0 })));
    try e(vec(i16, .{ 32767, 0, 1, 16384, 0, 0, 0, 0 }), vo.evalBin(.q15mulr, .i16, 0, vec(i16, .{ -32768, 1, 1, 32767, 0, 0, 0, 0 }), vec(i16, .{ -32768, 1, 16384, 16384, 0, 0, 0, 0 })));
    try e(vec(i32, .{ -2, 0, 0, 0 }), vo.evalBin(.mull_s, .i16, 0, vec(i16, .{ 1, 0, 0, 0, 9, 9, 9, 9 }), vec(i16, .{ -2, 0, 0, 0, 9, 9, 9, 9 })));
    try e(vec(u64, .{ 0xffff_fffe_0000_0001, 6 }), vo.evalBin(.mulh_u, .i32, 0, vec(u32, .{ 7, 7, 0xffff_ffff, 2 }), vec(u32, .{ 7, 7, 0xffff_ffff, 3 })));
    try e(vec(u8, .{ 11, 10, 0, 0, 25, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 }), vo.evalBin(.swizzle, .i8, 0, vec(u8, .{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25 }), vec(u8, .{ 1, 0, 16, 255, 15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 })));
    // Shift counts are taken modulo the lane width.
    try e(vec(i8, @splat(-2)), vo.evalBin(.shr_s, .i8, 0, vec(i8, @splat(-4)), 9));
    try e(vec(u64, .{ 2, 4 }), vo.evalBin(.shl, .i64, 0, vec(u64, .{ 1, 2 }), 65));
    // Float comparisons, and the two kinds of minimum.
    const m = 0xffff_ffff;
    try e(vec(u32, .{ m, 0, 0, m }), vo.evalBin(.eq, .f32, 0, vec(f32, .{ 0, nan, 1, 2 }), vec(f32, .{ -0.0, nan, 2, 2 })));
    try e(vec(u32, .{ 0, m, m, 0 }), vo.evalBin(.ne, .f32, 0, vec(f32, .{ 0, nan, 1, 2 }), vec(f32, .{ -0.0, nan, 2, 2 })));
    try e(vec(f32, .{ -0.0, -1, 2, 3 }), vo.evalBin(.min, .f32, 0, vec(f32, .{ 0, -1, 2, 3 }), vec(f32, .{ -0.0, 1, 2, inf })));
    try e(vec(f32, .{ 0, 1, 2, inf }), vo.evalBin(.max, .f32, 0, vec(f32, .{ 0, -1, 2, 3 }), vec(f32, .{ -0.0, 1, 2, inf })));
    const mn: [4]f32 = @bitCast(vo.evalBin(.min, .f32, 0, vec(f32, .{ nan, 1, 0, 0 }), vec(f32, .{ 1, nan, 0, 0 })));
    try t.expect(std.math.isNan(mn[0]) and std.math.isNan(mn[1]));
    try e(vec(f32, .{ 0, 5, 1, 1 }), vo.evalBin(.pmin, .f32, 0, vec(f32, .{ 0, 5, 1, 2 }), vec(f32, .{ -0.0, nan, 2, 1 })));
    // Conversions and roundings.
    try e(vec(i32, .{ 2147483647, -2147483648, 0, -1 }), vo.evalUn(.sat_s, .f32, 0, vec(f32, .{ 1e10, -inf, nan, -1.9 })));
    try e(vec(u32, .{ 0xffff_ffff, 0, 0, 3 }), vo.evalUn(.sat_u, .f32, 0, vec(f32, .{ 1e10, -5, nan, 3.9 })));
    try e(vec(u32, .{ 0xffff_ffff, 3, 0, 0 }), vo.evalUn(.sat_u, .f64, 0, vec(f64, .{ 1e10, 3.9 })));
    try e(vec(f64, .{ 4294967295, 2 }), vo.evalUn(.cvt_u, .f64, 0, vec(u32, .{ 0xffff_ffff, 2, 7, 7 })));
    try e(vec(f32, .{ 4294967296, 16777216, 16777220, 0 }), vo.evalUn(.cvt_u, .f32, 0, vec(u32, .{ 0xffff_ffff, 16777217, 16777219, 0 })));
    try e(vec(f32, .{ 2, 2, -0.0, 4 }), vo.evalUn(.nearest, .f32, 0, vec(f32, .{ 1.5, 2.5, -0.5, 3.5 })));
    try e(vec(f64, .{ -0.0, 4503599627370496 }), vo.evalUn(.ceil, .f64, 0, vec(f64, .{ -0.5, 4503599627370495.5 })));
    // Lanes in and out.
    try e(@as(u128, 0xffff_ffff_ffff_ff80), vo.evalUn(.get_s, .i8, 3, vec(u8, .{ 0, 0, 0, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 })));
    try e(@as(u128, 0b1010), vo.evalUn(.mask, .i32, 0, vec(i32, .{ 1, -1, 0, -2147483648 })));
    try e(@as(u128, 0), vo.evalUn(.all, .i16, 0, vec(i16, .{ 1, 1, 1, 1, 1, 1, 1, 0 })));
    try e(vec(i16, .{ -2, -1, 254, 0, 0, 0, 0, 0 }), vo.evalUn(.addp_s, .i8, 0, vec(i8, .{ -1, -1, 127, -128, 127, 127, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 })));
    try e(vec(u32, .{ 0x1fffe, 0, 0, 3 }), vo.evalUn(.addp_u, .i16, 0, vec(u16, .{ 0xffff, 0xffff, 0, 0, 0, 0, 1, 2 })));
    try e(vec(i32, .{ 1, 2, 9, 4 }), vo.evalBin(.set, .i32, 2, vec(i32, .{ 1, 2, 3, 4 }), 9));
    // A shuffle mask counts bytes of a, then of b.
    try e(vec(u8, .{ 16, 0, 31, 15, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 }), vo.evalShuf(vec(u8, .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 }), vec(u8, .{ 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 }), .{ 16, 0, 31, 15, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 }));
    // Each op rejects the lanes it does not have.
    try t.expect(!vo.valid(vo.Bin.mul, .i8, 0) and !vo.valid(vo.Bin.set, .i64, 2) and !vo.valid(vo.Un.popcnt, .i16, 0) and vo.valid(vo.Un.get_s, .i8, 15));
}

/// Words 0..31 take results, the vectors follow.
const at = 32;
const Mem = [at + 2 * 24]u64;
/// Edge values of the lane type, in every lane.
fn memory(ty: vo.Lane, rng: std.Random) Mem {
    var m: Mem = @splat(0);
    for (0..24) |i| {
        var v: [16]u8 = undefined;
        rng.bytes(&v);
        const x: u128 = switch (ty) {
            inline .f32, .f64 => |l| blk: {
                const F = if (l == .f32) f32 else f64;
                const vals = [_]F{ 0.0, -0.0, 1.0, -1.0, 0.5, 1.5, -2.5, 3.999, 2147483520, 2147483648, -2147483648, -2147483904, 4294967040, 4294967296, 1e30, -1e30, 8388607.5, 1e-40, std.math.inf(F), -std.math.inf(F), std.math.nan(F), -std.math.nan(F) };
                var r: [16 / @sizeOf(F)]F = undefined;
                for (&r) |*d| d.* = if (i < 20) vals[rng.uintLessThan(usize, vals.len)] else @floatFromInt(rng.int(i32));
                break :blk @bitCast(r);
            },
            inline else => |l| blk: {
                const T = @Int(.unsigned, @as(vo.Lane, l).bits());
                const top = @as(T, 1) << (@bitSizeOf(T) - 1);
                const vals = [_]T{ 0, 1, std.math.maxInt(T), top, top - 1, top + 1, 2, 3, 15, 16, 0x70, 0x7f };
                var r: [16 / @sizeOf(T)]T = undefined;
                for (&r) |*d| d.* = vals[rng.uintLessThan(usize, vals.len)];
                break :blk if (i < 18) @bitCast(r) else @bitCast(v);
            },
        };
        const w: [2]u64 = @bitCast(x);
        m[at + 2 * i ..][0..2].* = w;
    }
    // All zeros, all ones.
    m[at..][0..4].* = .{ 0, 0, ~@as(u64, 0), ~@as(u64, 0) };
    return m;
}
/// The byte offsets of pairs of vectors: each with several others.
fn pairs() [24 * 4][2]i64 {
    var r: [24 * 4][2]i64 = undefined;
    for (0..24) |i| for (0..4, [_]usize{ 0, 1, 7, 18 }) |j, step| {
        r[4 * i + j] = .{ @intCast(8 * at + 16 * i), @intCast(8 * at + 16 * ((i + step) % 24)) };
    };
    return r;
}
const head = "func f 3\nb0:\n  v3 = loadx.v2i64 v0 v1 0\n  v4 = loadx.v2i64 v0 v2 0";

test "vector ops: every operation and lane type matches the interpreter" {
    if (!wide.native) return error.SkipZigTest;
    var s: Text = .{};
    defer s.out.deinit(t.allocator);
    var prng = std.Random.DefaultPrng.init(0x7ec);
    const ps = pairs();
    for (std.enums.values(vo.Un)) |op| for (op.lanes()) |ty| {
        const m = memory(if (op == .cvt_s or op == .cvt_u) .i32 else ty, prng.random());
        const n = @tagName(op);
        const l = @tagName(ty);
        s.out.clearRetainingCapacity();
        try s.line(head, .{});
        if (op == .splat) {
            const sc = @tagName(ir.laneScalar(ty));
            if (ty.isFloat()) try s.line("  v5 = loadx.{s} v0 v1 0\n  v6 = loadx.{s} v0 v2 0", .{ sc, sc }) else try s.line("  v5 = loadx v0 v1 0\n  v6 = const -4822678189205112", .{});
            try s.line("  v7 = vun.splat.{s} v5\n  v8 = vun.splat.{s} v6\n  store.v2i64 v0 0 v7\n  store.v2i64 v0 16 v8", .{ l, l });
            if (ty.isFloat()) try s.line("  store.{s} v0 32 v5", .{sc}) else try s.line("  store v0 32 v5", .{});
        } else if (op.toScalar()) {
            const sc = if (op.hasIndex()) ir.laneScalar(ty) else ir.Type.i64;
            const st = if (sc == .i64) "" else if (sc == .f32) ".f32" else ".f64";
            for (0..if (op.hasIndex()) ty.count() else 1) |i| {
                try s.line("  v{d} = vun.{s}.{s} v3{s}{s}", .{ 10 + i, n, l, if (op.hasIndex()) " " else "", if (op.hasIndex()) digits(i) else "" });
                try s.line("  store{s} v0 {d} v{d}", .{ st, 8 * i, 10 + i });
            }
            try s.line("  store.v2i64 v0 128 v3", .{});
        } else {
            try s.line("  v5 = vun.{s}.{s} v3\n  store.v2i64 v0 0 v5\n  v6 = vun.{s}.{s} v4\n  store.v2i64 v0 16 v3\n  v4 = vun.{s}.{s} v4\n  store.v2i64 v0 32 v4\n  store.v2i64 v0 48 v6", .{ n, l, n, l, n, l });
        }
        try s.line("  ret v1", .{});
        try checkSrc(s.out.items, &ps, &m);
    };
    for (std.enums.values(vo.Bin)) |op| for (op.lanes()) |ty| {
        const m = memory(ty, prng.random());
        const n = @tagName(op);
        const l = @tagName(ty);
        s.out.clearRetainingCapacity();
        try s.line(head, .{});
        if (op.isShift()) {
            // By a register, and by constants (0, in range, beyond the width).
            try s.line("  v5 = loadx v0 v2 0\n  v6 = vbin.{s}.{s} v3 v5\n  store.v2i64 v0 0 v6\n  store.v2i64 v0 16 v3\n  store v0 32 v5", .{ n, l });
            for ([_]i64{ 0, 1, 3, ty.bits() - 1, @as(i64, ty.bits()) + 5, -1 }, 0..) |k, i|
                try s.line("  v7 = const {d}\n  v8 = vbin.{s}.{s} v4 v7\n  store.v2i64 v0 {d} v8", .{ k, n, l, 48 + 16 * i });
            try s.line("  v3 = vbin.{s}.{s} v3 v5\n  store.v2i64 v0 160 v3", .{ n, l });
        } else if (op == .set) {
            const sc = @tagName(ir.laneScalar(ty));
            const st = if (ty.isFloat()) sc else "v2i64";
            if (ty.isFloat()) try s.line("  v5 = loadx.{s} v0 v2 0", .{sc}) else try s.line("  v5 = loadx v0 v2 0\n  v9 = const -77", .{});
            for (0..ty.count()) |i| {
                // (Each lane on top of the one before; the scalar and the first vector stay.)
                try s.line("  v{d} = vbin.set.{s} v{d} v5 {d}", .{ 21 + i, l, if (i % 3 == 0) 3 else 20 + i, i });
                if (i % 3 == 2 or i + 1 == ty.count()) try s.line("  store.v2i64 v0 {d} v{d}", .{ 16 * (i / 3), 21 + i });
            }
            if (!ty.isFloat()) try s.line("  v6 = vbin.set.{s} v4 v9 1\n  store.v2i64 v0 112 v6", .{l}) else try s.line("  store.{s} v0 112 v5", .{st});
            // The scalar ends here: the result may take its register.
            if (ty.isFloat()) try s.line("  v10 = loadx.{s} v0 v1 0\n  v11 = vbin.set.{s} v4 v10 1\n  store.v2i64 v0 144 v11", .{ sc, l });
            try s.line("  store.v2i64 v0 128 v3", .{});
        } else {
            try s.line("  v5 = vbin.{s}.{s} v3 v4\n  store.v2i64 v0 0 v5\n  v6 = vbin.{s}.{s} v4 v3\n  store.v2i64 v0 16 v6\n  v7 = vbin.{s}.{s} v3 v3\n  store.v2i64 v0 32 v7", .{ n, l, n, l, n, l });
            // The result in the place of the first, then of the second operand.
            try s.line("  v8 = loadx.v2i64 v0 v1 0\n  v8 = vbin.{s}.{s} v8 v4\n  v9 = loadx.v2i64 v0 v2 0\n  v9 = vbin.{s}.{s} v3 v9\n  store.v2i64 v0 48 v8\n  store.v2i64 v0 64 v9\n  store.v2i64 v0 80 v3\n  store.v2i64 v0 96 v4", .{ n, l, n, l });
        }
        try s.line("  ret v2", .{});
        try checkSrc(s.out.items, &ps, &m);
    };
}
fn digits(i: usize) []const u8 {
    return ([_][]const u8{ "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15" })[i];
}

fn maskText(m: [16]u8) [32]u8 {
    return std.fmt.bytesToHex(m, .lower);
}
fn shuffled(s: *Text, m: [16]u8) !void {
    var both = m;
    for (&both) |*i| i.* ^= 16;
    const p = maskText(m);
    const q = maskText(both);
    s.out.clearRetainingCapacity();
    try s.line(head, .{});
    try s.line("  v5 = vshuf v3 v4 {s}\n  store.v2i64 v0 0 v5\n  v6 = vshuf v3 v4 {s}\n  store.v2i64 v0 16 v6\n  v7 = vshuf v3 v3 {s}\n  store.v2i64 v0 32 v7", .{ p, q, p });
    try s.line("  v8 = loadx.v2i64 v0 v1 0\n  v8 = vshuf v8 v4 {s}\n  v9 = loadx.v2i64 v0 v2 0\n  v9 = vshuf v3 v9 {s}\n  store.v2i64 v0 48 v8\n  store.v2i64 v0 64 v9\n  store.v2i64 v0 80 v3\n  store.v2i64 v0 96 v4\n  ret v1", .{ p, p });
}

test "vector ops: shuffles of every form, selects and constants match the interpreter" {
    if (!wide.native) return error.SkipZigTest;
    var s: Text = .{};
    defer s.out.deinit(t.allocator);
    var prng = std.Random.DefaultPrng.init(0x5f);
    const rng = prng.random();
    const m = memory(.i8, rng);
    const some = pairs()[72..80];
    var mask: [16]u8 = undefined;
    for (0..32) |from| { // byte windows, broadcasts
        for (&mask, 0..) |*d, i| d.* = @intCast((from + i) % 32);
        try shuffled(&s, mask);
        try checkSrc(s.out.items, some, &m);
        mask = @splat(@intCast(from));
        try shuffled(&s, mask);
        try checkSrc(s.out.items, some, &m);
    }
    for ([_]u8{ 1, 2, 4, 8 }) |size| {
        for ([_]bool{ false, true }) |high| { // interleaves, even and odd lanes, reversed lanes
            for (&mask, 0..) |*d, i| d.* = @intCast(i / size / 2 * size + i % size + (if (high) @as(usize, 8) else 0) + (i / size % 2) * 16);
            try shuffled(&s, mask);
            try checkSrc(s.out.items, some, &m);
            for (&mask, 0..) |*d, i| d.* = @intCast((i / size * 2 + @intFromBool(high)) * size + i % size);
            try shuffled(&s, mask);
            try checkSrc(s.out.items, some, &m);
        }
        for (&mask, 0..) |*d, i| d.* = @intCast(i ^ (8 - size));
        try shuffled(&s, mask);
        try checkSrc(s.out.items, some, &m);
        for (0..30) |_| { // whole lanes anywhere, then in place
            const in_place = rng.boolean();
            for (0..16 / size) |i| {
                const l = if (in_place) i + (if (rng.boolean()) 16 / size else 0) else rng.uintLessThan(usize, 32 / size);
                for (0..size) |j| mask[i * size + j] = @intCast(l * size + j);
            }
            try shuffled(&s, mask);
            try checkSrc(s.out.items, some, &m);
        }
    }
    for ([_][2]u64{ .{ 0, 0 }, .{ ~@as(u64, 0), ~@as(u64, 0) }, .{ 1, 0 }, .{ 0, 1 }, .{ 5, 5 }, .{ 0x0123456789abcdef, 0xfedcba9876543210 }, .{ 0x8080808080808080, 0x8080808080808080 }, .{ 0x3f8000003f800000, 0x3f8000003f800000 } }) |c| {
        s.out.clearRetainingCapacity();
        try s.line(head, .{});
        try s.line("  v5 = vconst 0x{x} 0x{x}\n  store.v2i64 v0 0 v5\n  v6 = vsel v3 v4 v5\n  store.v2i64 v0 16 v6\n  v7 = vsel v5 v3 v4\n  store.v2i64 v0 32 v7\n  v8 = loadx.v2i64 v0 v2 0\n  v8 = vsel v8 v3 v5\n  store.v2i64 v0 48 v8", .{ c[0], c[1] });
        try s.line("  v9 = loadx.v2i64 v0 v2 0\n  v9 = vsel v3 v9 v5\n  store.v2i64 v0 64 v9\n  v10 = loadx.v2i64 v0 v2 0\n  v10 = vsel v3 v5 v10\n  store.v2i64 v0 80 v10\n  store.v2i64 v0 96 v3\n  store.v2i64 v0 112 v4\n  ret v1", .{});
        try checkSrc(s.out.items, &pairs(), &m);
    }
}

test "vector ops: random programs match the interpreter" {
    if (!wide.native) return error.SkipZigTest;
    var s: Text = .{};
    defer s.out.deinit(t.allocator);
    var prng = std.Random.DefaultPrng.init(0xf0221);
    const rng = prng.random();
    // v10 and up are vectors, v3..v6 integers; the loop runs three times. Every other program has more
    // vectors than there are registers.
    for (0..300) |round| {
        const end: u32 = if (round % 2 == 0) 20 else 46;
        s.out.clearRetainingCapacity();
        const m = memory(rng.enumValue(vo.Lane), rng);
        try s.line("func f 3\nb0:\n  v7 = const 0\n  v8 = const 1\n  v9 = const 3", .{});
        for (3..7) |v| try s.line("  v{d} = load v0 {d}", .{ v, 8 * (at + v) });
        for (10..end) |v| try s.line("  v{d} = load.v2i64 v0 {d}", .{ v, 8 * at + 16 * rng.uintLessThan(usize, 24) });
        try s.line("  br b1\nb1:", .{});
        const nv = struct {
            r: std.Random,
            end: u32,
            fn pick(n: @This()) u32 {
                return n.r.intRangeLessThan(u32, 10, n.end);
            }
        }{ .r = rng, .end = end };
        for (0..rng.intRangeAtMost(u32, 5, end + 10)) |_| {
            const d = nv.pick();
            const i = rng.intRangeAtMost(u32, 3, 6);
            switch (rng.uintLessThan(u32, 8)) {
                0, 1 => {
                    const op = rng.enumValue(vo.Un);
                    const ty = op.lanes()[rng.uintLessThan(usize, op.lanes().len)];
                    const l = @tagName(ty);
                    if (op.toScalar()) {
                        if (ty.isFloat()) {
                            // Bit patterns only: a NaN may change on its way through a scalar.
                            try s.line("  v{d} = vun.mask.i8 v{d}", .{ i, nv.pick() });
                        } else if (op.hasIndex()) try s.line("  v{d} = vun.{s}.{s} v{d} {d}", .{ i, @tagName(op), l, nv.pick(), rng.uintLessThan(u8, ty.count()) }) else try s.line("  v{d} = vun.{s}.{s} v{d}", .{ i, @tagName(op), l, nv.pick() });
                    } else if (op == .splat) {
                        if (!ty.isFloat()) try s.line("  v{d} = vun.splat.{s} v{d}", .{ d, l, i });
                    } else {
                        try s.line("  v{d} = vun.{s}.{s} v{d}", .{ d, @tagName(op), l, nv.pick() });
                        if (ty.isFloat() and op != .sat_s and op != .sat_u) try quiet(&s, d, if (op == .demote) .f32 else if (op == .promote) .f64 else ty);
                    }
                },
                2...4 => {
                    const op = rng.enumValue(vo.Bin);
                    const ty = op.lanes()[rng.uintLessThan(usize, op.lanes().len)];
                    const l = @tagName(ty);
                    if (op.isShift()) try s.line("  v{d} = vbin.{s}.{s} v{d} v{d}", .{ d, @tagName(op), l, nv.pick(), if (rng.boolean()) i else 9 }) else if (op == .set) {
                        if (!ty.isFloat()) try s.line("  v{d} = vbin.set.{s} v{d} v{d} {d}", .{ d, l, nv.pick(), i, rng.uintLessThan(u8, ty.count()) });
                    } else {
                        try s.line("  v{d} = vbin.{s}.{s} v{d} v{d}", .{ d, @tagName(op), l, nv.pick(), nv.pick() });
                        if (ty.isFloat() and op != .eq and op != .ne and op != .lt and op != .le) try quiet(&s, d, ty);
                    }
                },
                5 => {
                    var mask: [16]u8 = undefined;
                    for (&mask) |*b| b.* = rng.uintLessThan(u8, 32);
                    try s.line("  v{d} = vshuf v{d} v{d} {s}", .{ d, nv.pick(), nv.pick(), maskText(mask) });
                },
                6 => try s.line("  v{d} = vsel v{d} v{d} v{d}", .{ d, nv.pick(), nv.pick(), nv.pick() }),
                else => try s.line("  v{d} = vconst 0x{x} 0x{x}", .{ d, rng.int(u64), if (rng.boolean()) 0 else rng.int(u64) }),
            }
        }
        try s.line("  v7 = add v7 v8\n  cbr lt v7 v9 b1 b2\nb2:", .{});
        for (20..end) |v| try s.line("  v{d} = vbin.xor.i64 v{d} v{d}", .{ 10 + v % 10, 10 + v % 10, v });
        for (10..20) |v| try s.line("  store.v2i64 v0 {d} v{d}", .{ 16 * (v - 10), v });
        for (3..7) |v| try s.line("  store v0 {d} v{d}", .{ 160 + 8 * (v - 3), v });
        try s.line("  ret v3", .{});
        try checkSrc(s.out.items, &.{.{ 1, 2 }}, &m);
    }
}
/// NaN lanes of `v` become zero: their payload is the machine's choice.
fn quiet(s: *Text, v: u32, ty: vo.Lane) !void {
    try s.line("  v60 = vbin.eq.{s} v{d} v{d}\n  v{d} = vbin.and.i64 v{d} v60", .{ @tagName(ty), v, v, v, v });
}

/// Overwrites every vector register, as a callee may (AArch64 callees keep the low halves of v8..v15).
fn clobber(a: i64, b: i64, c: i64) callconv(.c) i64 {
    switch (@import("builtin").cpu.arch) {
        .x86_64 => asm volatile (blk: {
                var s: []const u8 = "";
                for (0..16) |i| s = s ++ std.fmt.comptimePrint("pcmpeqb %%xmm{d}, %%xmm{d}\n", .{ i, i });
                break :blk s;
            } ::: .{ .xmm0 = true, .xmm1 = true, .xmm2 = true, .xmm3 = true, .xmm4 = true, .xmm5 = true, .xmm6 = true, .xmm7 = true, .xmm8 = true, .xmm9 = true, .xmm10 = true, .xmm11 = true, .xmm12 = true, .xmm13 = true, .xmm14 = true, .xmm15 = true }),
        .aarch64 => asm volatile (blk: {
                var s: []const u8 = "";
                for (0..32) |i| s = s ++ std.fmt.comptimePrint("movi v{d}.16b, #255\n", .{i});
                break :blk s;
            } ::: .{ .v0 = true, .v1 = true, .v2 = true, .v3 = true, .v4 = true, .v5 = true, .v6 = true, .v7 = true, .v8 = true, .v9 = true, .v10 = true, .v11 = true, .v12 = true, .v13 = true, .v14 = true, .v15 = true, .v16 = true, .v17 = true, .v18 = true, .v19 = true, .v20 = true, .v21 = true, .v22 = true, .v23 = true, .v24 = true, .v25 = true, .v26 = true, .v27 = true, .v28 = true, .v29 = true, .v30 = true, .v31 = true }),
        else => {},
    }
    return a *% 3 +% (b ^ c);
}
test "vector ops: values live across calls keep both halves" {
    if (!wide.native) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(5);
    const m = memory(.i64, prng.random());
    var s: Text = .{};
    defer s.out.deinit(t.allocator);
    // Twenty vectors, more than the registers of either machine hold in every option set.
    try s.line("func f 3\nb0:", .{});
    for (0..20) |i| try s.line("  v{d} = load.v2i64 v0 {d}", .{ 10 + i, 8 * at + 16 * i });
    for (0..3) |round| {
        try s.line("  v{d} = call {d} v1 v2 v{d}", .{ 3 + round, @intFromPtr(&clobber), 1 + round });
        for (0..20) |i| try s.line("  v{d} = vbin.add.i8 v{d} v{d}", .{ 10 + i, 10 + i, 10 + (i + 7) % 20 });
    }
    for (0..16) |i| try s.line("  store.v2i64 v0 {d} v{d}", .{ 16 * i, 10 + i });
    for (0..4) |i| try s.line("  v{d} = vbin.xor.i64 v{d} v{d}\n  store.v2i64 v0 {d} v{d}", .{ 10 + i, 10 + i, 26 + i, 8 * at + 16 * i, 10 + i });
    try s.line("  ret v5", .{});
    try checkSrc(s.out.items, &.{.{ 1, 2 }}, &m);
}

test "vector ops: refused without the CPU feature" {
    if (@import("builtin").cpu.arch != .x86_64) return error.SkipZigTest;
    var f = try ir.parse(t.allocator, head ++ "\n  v5 = vbin.add.i8 v3 v4\n  store.v2i64 v0 0 v5\n  ret v1\n");
    defer f.deinit();
    var cb = @import("core/code_buffer.zig").CodeBuffer.init(t.allocator);
    defer cb.deinit();
    try t.expectError(error.UnsupportedType, wide.C.compile(t.allocator, &f, &cb, .{ .sse42 = false }));
}
