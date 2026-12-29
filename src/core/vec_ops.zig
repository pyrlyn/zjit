//! The machine-level 128-bit vector ops of the IR (`vconst`, `vun`, `vbin`, `vshuf`, `vsel`): their
//! kinds, which lane types each takes, and their meaning on interpreter values. Vectors are untyped
//! 128-bit values on the `v2i64` carrier; every op names the lanes it works on.
const std = @import("std");

pub const Lane = enum {
    i8,
    i16,
    i32,
    i64,
    f32,
    f64,

    pub fn bits(l: Lane) u8 {
        return switch (l) {
            .i8 => 8,
            .i16 => 16,
            .i32, .f32 => 32,
            .i64, .f64 => 64,
        };
    }
    /// log2 of the lane size in bytes.
    pub fn log2(l: Lane) u2 {
        return @intCast(@ctz(l.bits() / 8));
    }
    pub fn count(l: Lane) u8 {
        return 128 / l.bits();
    }
    pub fn isFloat(l: Lane) bool {
        return l == .f32 or l == .f64;
    }
};

const ints: []const Lane = &.{ .i8, .i16, .i32, .i64 };
const small: []const Lane = &.{ .i8, .i16, .i32 };
const floats: []const Lane = &.{ .f32, .f64 };

/// One-operand ops. The lane type is that of the operand unless noted.
pub const Un = enum {
    /// Scalar to every lane (integer lanes take the low bits of an i64).
    splat,
    /// Lane `lane` as a scalar: an integer sign- or zero-extended to i64 (`get_u.i64`), a float as is
    /// (`get_u.f32`, `get_u.f64`).
    get_s,
    get_u,
    /// i64 0/1: any bit set; every lane nonzero.
    any,
    all,
    /// i64: the sign bit of lane i in bit i.
    mask,
    not,
    abs,
    neg,
    popcnt,
    sqrt,
    ceil,
    floor,
    trunc,
    nearest,
    /// The low / high half of the lanes, extended to twice the width.
    extl_s,
    extl_u,
    exth_s,
    exth_u,
    /// Sums of neighbouring lanes, extended to twice the width.
    addp_s,
    addp_u,
    /// i32 lanes to floats of `ty` (f64: the low two lanes).
    cvt_s,
    cvt_u,
    /// Floats of `ty` to i32 lanes, truncated and saturated, NaN to 0 (f64: the high two lanes are 0).
    sat_s,
    sat_u,
    /// f64 to f32 (the high two lanes are 0); the low two f32 to f64.
    demote,
    promote,

    pub fn lanes(op: Un) []const Lane {
        return switch (op) {
            .splat, .get_u => std.enums.values(Lane),
            .get_s, .extl_s, .extl_u, .exth_s, .exth_u => small,
            .any, .not => &.{.i64},
            .all, .mask => ints,
            .abs, .neg => std.enums.values(Lane),
            .popcnt => &.{.i8},
            .sqrt, .ceil, .floor, .trunc, .nearest, .cvt_s, .cvt_u, .sat_s, .sat_u => floats,
            .addp_s, .addp_u => &.{ .i8, .i16 },
            .demote => &.{.f64},
            .promote => &.{.f32},
        };
    }
    pub fn hasIndex(op: Un) bool {
        return op == .get_s or op == .get_u;
    }
    pub fn fromScalar(op: Un) bool {
        return op == .splat;
    }
    pub fn toScalar(op: Un) bool {
        return switch (op) {
            .get_s, .get_u, .any, .all, .mask => true,
            else => false,
        };
    }
};

/// Two-operand ops.
pub const Bin = enum {
    add,
    sub,
    mul,
    div,
    add_sat_s,
    add_sat_u,
    sub_sat_s,
    sub_sat_u,
    min_s,
    min_u,
    max_s,
    max_u,
    /// (a + b + 1) / 2 without overflow.
    avg_u,
    /// Comparisons: lanes of all ones or zeros. Float ones are false on NaN, except `ne`.
    eq,
    ne,
    gt_s,
    gt_u,
    ge_s,
    ge_u,
    lt,
    le,
    /// NaN when either operand is; -0 < +0.
    min,
    max,
    /// `b < a ? b : a` and `a < b ? b : a`.
    pmin,
    pmax,
    @"and",
    @"or",
    xor,
    /// a & ~b.
    andnot,
    /// The lanes of a, then those of b, narrowed to half the width with signed / unsigned saturation of
    /// the signed inputs.
    pack_s,
    pack_u,
    /// Sums of neighbouring products of i16 lanes, as i32 lanes.
    dot,
    /// Byte b[i] of a, 0 when b[i] > 15.
    swizzle,
    /// Rounding, saturating Q15 product.
    q15mulr,
    /// Full products of the low / high half of the lanes.
    mull_s,
    mull_u,
    mulh_s,
    mulh_u,
    /// Shifts of every lane by the i64 `b` mod the lane width.
    shl,
    shr_s,
    shr_u,
    /// `a` with lane `lane` replaced by the scalar `b`.
    set,

    pub fn lanes(op: Bin) []const Lane {
        return switch (op) {
            .add, .sub => std.enums.values(Lane),
            .mul => &.{ .i16, .i32, .i64, .f32, .f64 },
            .div, .ne, .lt, .le, .min, .max, .pmin, .pmax => floats,
            .add_sat_s, .add_sat_u, .sub_sat_s, .sub_sat_u, .avg_u => &.{ .i8, .i16 },
            .min_s, .min_u, .max_s, .max_u, .gt_u, .ge_u, .mull_s, .mull_u, .mulh_s, .mulh_u => small,
            .eq => std.enums.values(Lane),
            .gt_s, .ge_s, .shl, .shr_s, .shr_u => ints,
            .@"and", .@"or", .xor, .andnot => &.{.i64},
            .pack_s, .pack_u => &.{ .i16, .i32 },
            .dot, .q15mulr => &.{.i16},
            .swizzle => &.{.i8},
            .set => std.enums.values(Lane),
        };
    }
    pub fn isShift(op: Bin) bool {
        return op == .shl or op == .shr_s or op == .shr_u;
    }
    /// `b` is a scalar: a shift count (i64) or the lane value of `set`.
    pub fn scalarB(op: Bin) bool {
        return op.isShift() or op == .set;
    }
};

/// Whether `op` exists for `lane` and the lane index is in range.
pub fn valid(op: anytype, ty: Lane, lane: u8) bool {
    if (std.mem.indexOfScalar(Lane, op.lanes(), ty) == null) return false;
    const indexed = if (@TypeOf(op) == Un) op.hasIndex() else op == .set;
    return if (indexed) lane < ty.count() else lane == 0;
}

fn Elem(comptime l: Lane, comptime signed: bool) type {
    return switch (l) {
        .f32 => f32,
        .f64 => f64,
        else => @Int(if (signed) .signed else .unsigned, l.bits()),
    };
}
fn Vec(comptime l: Lane, comptime signed: bool) type {
    return @Vector(l.count(), Elem(l, signed));
}
fn Wide(comptime T: type) type {
    const i = @typeInfo(T).int;
    return @Int(i.signedness, i.bits * 2);
}

fn sat32(comptime R: type, x: f64) R {
    if (std.math.isNan(x)) return 0;
    if (x <= std.math.minInt(R)) return std.math.minInt(R);
    if (x >= std.math.maxInt(R)) return std.math.maxInt(R);
    return @intFromFloat(x);
}

pub fn evalUn(op: Un, ty: Lane, lane: u8, v: u128) u128 {
    switch (ty) {
        inline else => |l| {
            const n = comptime l.count();
            const u: [n]Elem(l, false) = @bitCast(v);
            const s: [n]Elem(l, true) = @bitCast(v);
            const float = comptime l.isFloat();
            const Bits = @Int(.unsigned, l.bits());
            const raw: [n]Bits = @bitCast(v);
            switch (op) {
                .splat => return @bitCast(@as([n]Bits, @splat(@truncate(v)))),
                .get_u => return raw[lane],
                .any => return @intFromBool(v != 0),
                .not => return ~v,
                else => {},
            }
            if (float) {
                var r: [n]Elem(l, true) = undefined;
                switch (op) {
                    .abs => for (&r, s) |*d, x| {
                        d.* = @abs(x);
                    },
                    .neg => for (&r, s) |*d, x| {
                        d.* = -x;
                    },
                    .sqrt => for (&r, s) |*d, x| {
                        d.* = @sqrt(x);
                    },
                    .ceil => for (&r, s) |*d, x| {
                        d.* = @ceil(x);
                    },
                    .floor => for (&r, s) |*d, x| {
                        d.* = @floor(x);
                    },
                    .trunc => for (&r, s) |*d, x| {
                        d.* = @trunc(x);
                    },
                    .nearest => for (&r, s) |*d, x| {
                        // Ties to even: adding 2^(mantissa bits) rounds that way.
                        const big: @TypeOf(x) = comptime 1.0 / std.math.floatEps(@TypeOf(x));
                        d.* = if (@abs(x) < big) std.math.copysign(roundEven(@abs(x), big), x) else x;
                    },
                    .cvt_s, .cvt_u => {
                        const w: [4]u32 = @bitCast(v);
                        for (&r, 0..) |*d, i| d.* = if (op == .cvt_s) @floatFromInt(@as(i32, @bitCast(w[i]))) else @floatFromInt(w[i]);
                    },
                    .sat_s, .sat_u => {
                        var w: [4]u32 = @splat(0);
                        for (s, 0..) |x, i| w[i] = if (op == .sat_s) @bitCast(sat32(i32, x)) else sat32(u32, x);
                        return @bitCast(w);
                    },
                    .demote => {
                        var w: [4]f32 = @splat(0);
                        for (s, 0..) |x, i| w[i] = @floatCast(x);
                        return @bitCast(w);
                    },
                    .promote => {
                        const w: [4]f32 = @bitCast(v);
                        return @bitCast([2]f64{ w[0], w[1] });
                    },
                    else => unreachable,
                }
                return @bitCast(r);
            } else {
                switch (op) {
                    .get_s => return @as(u64, @bitCast(@as(i64, s[lane]))),
                    .all => {
                        for (u) |x| if (x == 0) return 0;
                        return 1;
                    },
                    .mask => {
                        var m: u128 = 0;
                        for (s, 0..) |x, i| m |= @as(u128, @intFromBool(x < 0)) << @intCast(i);
                        return m;
                    },
                    .abs => {
                        var r = u;
                        for (&r, s) |*d, x| d.* = @abs(x);
                        return @bitCast(r);
                    },
                    .neg => {
                        var r = u;
                        for (&r, u) |*d, x| d.* = 0 -% x;
                        return @bitCast(r);
                    },
                    .popcnt => {
                        var r = u;
                        for (&r, u) |*d, x| d.* = @popCount(x);
                        return @bitCast(r);
                    },
                    .extl_s, .extl_u, .exth_s, .exth_u, .addp_s, .addp_u => if (l == .i64) unreachable else {
                        const h = n / 2;
                        const at: usize = if (op == .exth_s or op == .exth_u) h else 0;
                        var rs: [h]Wide(Elem(l, true)) = undefined;
                        var ru: [h]Wide(Elem(l, false)) = undefined;
                        for (0..h) |i| switch (op) {
                            .addp_s, .addp_u => {
                                rs[i] = @as(Wide(Elem(l, true)), s[2 * i]) + s[2 * i + 1];
                                ru[i] = @as(Wide(Elem(l, false)), u[2 * i]) + u[2 * i + 1];
                            },
                            else => {
                                rs[i] = s[at + i];
                                ru[i] = u[at + i];
                            },
                        };
                        return switch (op) {
                            .extl_s, .exth_s, .addp_s => @bitCast(rs),
                            else => @bitCast(ru),
                        };
                    },
                    else => unreachable,
                }
            }
        },
    }
}

/// `x` (nonnegative, below `big` = 2^(mantissa bits)) rounded to an integral value, ties to even.
fn roundEven(x: anytype, big: @TypeOf(x)) @TypeOf(x) {
    const Bits = @Int(.unsigned, @bitSizeOf(@TypeOf(x)));
    // (The sum goes through memory so that no compiler folds it away.)
    var sum: Bits = @bitCast(x + big);
    std.mem.doNotOptimizeAway(&sum);
    return @as(@TypeOf(x), @bitCast(sum)) - big;
}

fn fmin(comptime T: type, x: T, y: T) T {
    if (std.math.isNan(x) or std.math.isNan(y)) return std.math.nan(T);
    if (x == y) return if (std.math.signbit(x)) x else y;
    return if (x < y) x else y;
}
fn fmax(comptime T: type, x: T, y: T) T {
    if (std.math.isNan(x) or std.math.isNan(y)) return std.math.nan(T);
    if (x == y) return if (std.math.signbit(x)) y else x;
    return if (x > y) x else y;
}

pub fn evalBin(op: Bin, ty: Lane, lane: u8, a: u128, b: u128) u128 {
    switch (op) {
        .@"and" => return a & b,
        .@"or" => return a | b,
        .xor => return a ^ b,
        .andnot => return a & ~b,
        else => {},
    }
    switch (ty) {
        inline else => |l| {
            const n = comptime l.count();
            const w = comptime l.bits();
            const float = comptime l.isFloat();
            const Bits = @Int(.unsigned, w);
            if (op == .set) {
                var r: [n]Bits = @bitCast(a);
                r[lane] = @truncate(b);
                return @bitCast(r);
            }
            const U = Elem(l, false);
            const S = Elem(l, true);
            const ua: [n]U = @bitCast(a);
            const ub: [n]U = @bitCast(b);
            const sa: [n]S = @bitCast(a);
            const sb: [n]S = @bitCast(b);
            const yes: Bits = std.math.maxInt(Bits);
            var r: [n]Bits = undefined;
            if (float) {
                for (&r, sa, sb) |*d, x, y| d.* = switch (op) {
                    .add => @bitCast(x + y),
                    .sub => @bitCast(x - y),
                    .mul => @bitCast(x * y),
                    .div => @bitCast(x / y),
                    .eq => if (x == y) yes else 0,
                    .ne => if (x != y) yes else 0,
                    .lt => if (x < y) yes else 0,
                    .le => if (x <= y) yes else 0,
                    .min => @bitCast(fmin(S, x, y)),
                    .max => @bitCast(fmax(S, x, y)),
                    .pmin => @bitCast(if (y < x) y else x),
                    .pmax => @bitCast(if (x < y) y else x),
                    else => unreachable,
                };
                return @bitCast(r);
            } else {
                const by: std.math.Log2Int(Bits) = @truncate(b);
                switch (op) {
                    .pack_s, .pack_u => if (l == .i8 or l == .i64) unreachable else {
                        const H = @Int(.unsigned, w / 2);
                        const SH = @Int(.signed, w / 2);
                        var h: [2 * n]H = undefined;
                        for (sa ++ sb, &h) |x, *d| d.* = if (op == .pack_s)
                            @bitCast(@as(SH, @intCast(std.math.clamp(x, std.math.minInt(SH), std.math.maxInt(SH)))))
                        else
                            @intCast(std.math.clamp(x, 0, std.math.maxInt(H)));
                        return @bitCast(h);
                    },
                    .mull_s, .mull_u, .mulh_s, .mulh_u => if (l == .i64) unreachable else {
                        const at: usize = if (op == .mulh_s or op == .mulh_u) n / 2 else 0;
                        var rs: [n / 2]Wide(S) = undefined;
                        var ru: [n / 2]Wide(U) = undefined;
                        for (&rs, &ru, at..) |*p, *q, i| {
                            p.* = @as(Wide(S), sa[i]) * sb[i];
                            q.* = @as(Wide(U), ua[i]) * ub[i];
                        }
                        return if (op == .mull_s or op == .mulh_s) @bitCast(rs) else @bitCast(ru);
                    },
                    .dot => if (l != .i16) unreachable else {
                        var d: [4]i32 = undefined;
                        for (&d, 0..) |*x, i| x.* = @as(i32, sa[2 * i]) * sb[2 * i] +% @as(i32, sa[2 * i + 1]) * sb[2 * i + 1];
                        return @bitCast(d);
                    },
                    .swizzle => if (l != .i8) unreachable else {
                        for (&r, ub) |*d, i| d.* = if (i < 16) ua[i] else 0;
                        return @bitCast(r);
                    },
                    .q15mulr => if (l != .i16) unreachable else {
                        for (&r, sa, sb) |*d, x, y| d.* = @bitCast(@as(i16, @intCast(@min((@as(i32, x) * y + 0x4000) >> 15, 0x7fff))));
                        return @bitCast(r);
                    },
                    else => {},
                }
                for (&r, 0..) |*d, i| {
                    const x = ua[i];
                    const y = ub[i];
                    const p = sa[i];
                    const q = sb[i];
                    d.* = switch (op) {
                        .add => x +% y,
                        .sub => x -% y,
                        .mul => x *% y,
                        .add_sat_s => @bitCast(p +| q),
                        .add_sat_u => x +| y,
                        .sub_sat_s => @bitCast(p -| q),
                        .sub_sat_u => x -| y,
                        .min_s => @bitCast(@min(p, q)),
                        .min_u => @min(x, y),
                        .max_s => @bitCast(@max(p, q)),
                        .max_u => @max(x, y),
                        .avg_u => @intCast((@as(Wide(U), x) + y + 1) >> 1),
                        .eq => if (x == y) yes else 0,
                        .gt_s => if (p > q) yes else 0,
                        .gt_u => if (x > y) yes else 0,
                        .ge_s => if (p >= q) yes else 0,
                        .ge_u => if (x >= y) yes else 0,
                        .shl => x << by,
                        .shr_u => x >> by,
                        .shr_s => @bitCast(p >> by),
                        else => unreachable,
                    };
                }
                return @bitCast(r);
            }
        },
    }
}

/// Bytes of `a` (0..15) and `b` (16..31) picked by `mask`.
pub fn evalShuf(a: u128, b: u128, mask: [16]u8) u128 {
    const x: [32]u8 = @as([16]u8, @bitCast(a)) ++ @as([16]u8, @bitCast(b));
    var r: [16]u8 = undefined;
    for (&r, mask) |*d, i| d.* = x[i];
    return @bitCast(r);
}
/// The bits of `a` where `c` is 1, else those of `b`.
pub fn evalSel(c: u128, a: u128, b: u128) u128 {
    return (a & c) | (b & ~c);
}
