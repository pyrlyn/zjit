//! AArch64 code for the machine vector ops of the IR (`vconst`, `vun`, `vbin`, `vshuf`, `vsel`), with the
//! NEON of ARMv8.0. `e` is the emitter of `compiler.zig`. Free registers: the vector scratches `fs0` to
//! `fs2` (a function with these ops keeps all three) and the GP ones `s0` to `s2`. An operand is in its own
//! register, which must be kept unless it is the destination too, or was loaded into the scratch given to
//! `fget`; the scratches are fs0 for the first operand, fs1 for the second.
const std = @import("std");
const ir = @import("../core/ir.zig");
const comp = @import("compiler.zig");
const enc = comp.enc;
const vo = ir.vec_ops;

const s0 = comp.s0;
const s1 = comp.s1;
const s2 = comp.s2;
const fs0 = comp.fs0;
const fs1 = comp.fs1;
const fs2 = comp.fs2;

fn u(x: anytype) u32 {
    return x;
}
fn size(ty: vo.Lane) u32 {
    return @as(u32, ty.log2()) << 22;
}
/// Three registers of the same shape, `.16b` .. `.2d` by `ty`.
fn same(un: u1, opc: u5, ty: vo.Lane, d: u5, n: u5, m: u5) u32 {
    return enc.rrr(0x4E200400 | u(un) << 29 | size(ty) | u(opc) << 11, d, n, m);
}
/// The float form: `a` is the high bit of the size field.
fn fsame(un: u1, a: u1, opc: u5, ty: vo.Lane, d: u5, n: u5, m: u5) u32 {
    return enc.rrr(0x4E200400 | u(un) << 29 | u(a) << 23 | sz(ty) | u(opc) << 11, d, n, m);
}
fn sz(ty: vo.Lane) u32 {
    return if (ty == .f64) enc.sz_2d else 0;
}
/// One register, `ty` the lane the size field names; `q` = 0 for the forms on the low half.
fn misc(q: u1, un: u1, opc: u5, ty: vo.Lane, d: u5, n: u5) u32 {
    return enc.rr(0x0E200800 | u(q) << 30 | u(un) << 29 | size(ty) | u(opc) << 12, d, n);
}
fn fmisc(un: u1, a: u1, opc: u5, ty: vo.Lane, d: u5, n: u5) u32 {
    return enc.rr(0x4E200800 | u(un) << 29 | u(a) << 23 | sz(ty) | u(opc) << 12, d, n);
}
/// The low (`q` = 0) or high half of the lanes `ty`, extended to twice the width.
fn xtl(q: u1, un: u1, ty: vo.Lane, d: u5, n: u5) u32 {
    return enc.rr(0x0F00A400 | u(q) << 30 | u(un) << 29 | u(8) << ty.log2() << 16, d, n);
}
/// smull / umull (`q` = 1: the high half).
fn mull(q: u1, un: u1, ty: vo.Lane, d: u5, n: u5, m: u5) u32 {
    return enc.rrr(0x0E20C000 | u(q) << 30 | u(un) << 29 | size(ty), d, n, m);
}
/// shl / sshr / ushr by a constant below the lane width (not 0 to the right).
fn shiftImm(op: vo.Bin, ty: vo.Lane, d: u5, n: u5, k: u32) u32 {
    const w: u32 = ty.bits();
    return enc.rr(switch (op) {
        .shl => 0x4F005400 | (w + k) << 16,
        .shr_s => 0x4F000400 | (2 * w - k) << 16,
        else => 0x6F000400 | (2 * w - k) << 16,
    }, d, n);
}
/// The lane field of dup, ins, smov and umov.
fn imm5(ty: vo.Lane, lane: u8) u32 {
    return (u(lane) << 1 | 1) << ty.log2() << 16;
}
/// dup v<d>, w|x<n>.
fn dup(ty: vo.Lane, d: u5, n: u5) u32 {
    return enc.rr(0x4E000C00 | imm5(ty, 0), d, n);
}
/// dup v<d>, v<n>[lane].
fn dupLane(ty: vo.Lane, d: u5, n: u5, lane: u8) u32 {
    return enc.rr(0x4E000400 | imm5(ty, lane), d, n);
}
fn movi(d: u5, byte: u8) u32 {
    return 0x4F00E400 | u(byte >> 5) << 16 | u(byte & 31) << 5 | d;
}
fn tbl(d: u5, n: u5, regs: u2, m: u5) u32 {
    return enc.rrr(0x4E000000 | (u(regs) - 1) << 13, d, n, m);
}

/// The destination register when no operand of `ops` is in it, else fs2: free before the last read.
fn acc(e: anytype, d: ir.VReg, ops: []const u5) u5 {
    const r = e.fdst(d, fs2);
    for (ops) |o| if (o == r) return fs2;
    return r;
}
/// `d = lo, hi` (uses s0).
fn constant(e: anytype, d: u5, lo: u64, hi: u64) !void {
    const byte: u8 = @truncate(lo);
    if (lo == hi and lo == @as(u64, byte) * 0x0101010101010101) return e.w(movi(d, byte));
    try e.movImm(s0, lo);
    if (lo == hi) return e.w(enc.dupGp(true, d, s0));
    try e.w(enc.fmovFromGp(.f64, d, s0));
    if (hi != 0) {
        try e.movImm(s0, hi);
        try e.w(enc.insD(d, 1, s0));
    }
}
/// `d = the condition of the flags`, 0 or 1.
fn setcc(e: anytype, d: ir.VReg, cond: u4) !void {
    const r = e.dst(d);
    try e.w(enc.cset(r, cond));
    try e.put(d, r);
}

pub fn vconst(e: anytype, c: anytype) !void {
    const d = e.fdst(c.dst, fs0);
    try constant(e, d, c.lo, c.hi);
    try e.fput(c.dst, d);
}

/// `k`: the scalar operand when it is a known constant (not in a register then).
pub fn vun(e: anytype, c: anytype, k: ?i64) !void {
    const ty: vo.Lane = c.ty;
    if (c.op == .splat) {
        const d = e.fdst(c.dst, fs0);
        if (ty.isFloat()) {
            try e.w(dupLane(ty, d, try e.fget(c.src, fs0), 0));
        } else if (k) |val| {
            const q: u64 = switch (ty) {
                .i8 => @as(u64, @as(u8, @truncate(@as(u64, @bitCast(val))))) * 0x0101010101010101,
                .i16 => @as(u64, @as(u16, @truncate(@as(u64, @bitCast(val))))) * 0x0001000100010001,
                .i32 => @as(u64, @as(u32, @truncate(@as(u64, @bitCast(val))))) * 0x100000001,
                else => @bitCast(val),
            };
            try constant(e, d, q, q);
        } else try e.w(dup(ty, d, try e.get(c.src, s0, true)));
        return e.fput(c.dst, d);
    }
    const a = try e.fget(c.src, fs0);
    if (c.op.toScalar()) return toScalar(e, c, a);
    const d = e.fdst(c.dst, fs0);
    switch (c.op) {
        .splat, .get_s, .get_u, .any, .all, .mask => unreachable,
        .not => try e.w(misc(1, 1, 0b00101, .i8, d, a)),
        .abs => try e.w(if (ty.isFloat()) fmisc(0, 1, 0b01111, ty, d, a) else misc(1, 0, 0b01011, ty, d, a)),
        .neg => try e.w(if (ty.isFloat()) fmisc(1, 1, 0b01111, ty, d, a) else misc(1, 1, 0b01011, ty, d, a)),
        .popcnt => try e.w(misc(1, 0, 0b00101, .i8, d, a)),
        .sqrt => try e.w(fmisc(1, 1, 0b11111, ty, d, a)),
        .nearest => try e.w(fmisc(0, 0, 0b11000, ty, d, a)),
        .floor => try e.w(fmisc(0, 0, 0b11001, ty, d, a)),
        .ceil => try e.w(fmisc(0, 1, 0b11000, ty, d, a)),
        .trunc => try e.w(fmisc(0, 1, 0b11001, ty, d, a)),
        .extl_s => try e.w(xtl(0, 0, ty, d, a)),
        .extl_u => try e.w(xtl(0, 1, ty, d, a)),
        .exth_s => try e.w(xtl(1, 0, ty, d, a)),
        .exth_u => try e.w(xtl(1, 1, ty, d, a)),
        .addp_s => try e.w(misc(1, 0, 0b00010, ty, d, a)),
        .addp_u => try e.w(misc(1, 1, 0b00010, ty, d, a)),
        .cvt_s, .cvt_u => {
            const un: u1 = @intFromBool(c.op == .cvt_u);
            var src = a;
            if (ty == .f64) {
                try e.w(xtl(0, un, .i32, d, a));
                src = d;
            }
            try e.w(fmisc(un, 0, 0b11101, ty, d, src));
        },
        // (The conversion saturates and takes NaN to 0; so does the narrowing.)
        .sat_s, .sat_u => {
            const un: u1 = @intFromBool(c.op == .sat_u);
            try e.w(fmisc(un, 1, 0b11011, ty, d, a));
            if (ty == .f64) try e.w(misc(0, un, 0b10100, .i32, d, d));
        },
        .demote => try e.w(enc.rr(0x0E616800, d, a)),
        .promote => try e.w(enc.rr(0x0E617800, d, a)),
    }
    try e.fput(c.dst, d);
}

fn toScalar(e: anytype, c: anytype, a: u5) !void {
    const ty: vo.Lane = c.ty;
    switch (c.op) {
        .get_s, .get_u => {
            if (ty.isFloat()) {
                const d = e.fdst(c.dst, fs0);
                try e.w(enc.dupScalar(ty == .f64, d, a, c.lane));
                return e.fput(c.dst, d);
            }
            const d = e.dst(c.dst);
            // smov x, umov w (or x for a 64-bit lane).
            const base: u32 = if (c.op == .get_s) 0x4E002C00 else if (ty == .i64) 0x4E003C00 else 0x0E003C00;
            try e.w(enc.rr(base | imm5(ty, c.lane), d, a));
            try e.put(c.dst, d);
        },
        .any => {
            // umaxp folds the two halves together.
            try e.w(same(1, 0b10100, .i32, fs0, a, a));
            try e.w(enc.umovD(s0, fs0, 0));
            try e.w(enc.cmpImm(false, s0, 0, 0));
            try setcc(e, c.dst, enc.ne);
        },
        .all => if (ty == .i64) {
            // The lanes that are 0 count as -1 each.
            try e.w(misc(1, 0, 0b01001, ty, fs0, a));
            try e.w(enc.rr(0x5EF1B800, fs0, fs0)); // addp d, v.2d
            try e.w(enc.umovD(s0, fs0, 0));
            try e.w(enc.cmpImm(false, s0, 0, 0));
            try setcc(e, c.dst, enc.eq);
        } else {
            try e.w(enc.rr(0x6E31A800 | size(ty), fs0, a)); // uminv
            try e.w(enc.umovD(s0, fs0, 0));
            try e.w(enc.cmpImm(false, s0, 0, 0));
            try setcc(e, c.dst, enc.ne);
        },
        .mask => {
            const d = e.dst(c.dst);
            if (ty == .i64) {
                try e.w(enc.umovD(s0, a, 0));
                try e.w(enc.umovD(s1, a, 1));
                try e.w(enc.shiftImm(.shr, s0, s0, 63));
                try e.w(enc.shiftImm(.shr, s1, s1, 63));
                try e.w(enc.rrr(enc.orr_r | 1 << 10, d, s0, s1)); // orr d, s0, s1, lsl #1
                return e.put(c.dst, d);
            }
            // Every lane with the sign bit keeps its own bit of the result, then the lanes are added.
            const lo: u64, const hi: u64 = switch (ty) {
                .i8 => .{ 0x8040201008040201, 0x8040201008040201 },
                .i16 => .{ 0x0008000400020001, 0x0080004000200010 },
                else => .{ 0x0000000200000001, 0x0000000800000004 },
            };
            try constant(e, fs1, lo, hi);
            try e.w(misc(1, 0, 0b01010, ty, fs0, a)); // cmlt #0
            try e.w(enc.rrr(enc.and_16b, fs0, fs0, fs1));
            if (ty == .i8) {
                // The two halves side by side: 16-bit lanes.
                try e.w(enc.rrr(0x6E004000, fs1, fs0, fs0)); // ext #8
                try e.w(enc.rrr(0x4E003800, fs0, fs0, fs1)); // zip1 .16b
            }
            try e.w(enc.rr(0x4E31B800 | size(if (ty == .i32) .i32 else .i16), fs0, fs0)); // addv
            try e.w(enc.umovD(d, fs0, 0));
            try e.put(c.dst, d);
        },
        else => unreachable,
    }
}

/// Operand b is in a GP register.
pub fn gpB(c: anytype) bool {
    return c.op.isShift() or c.op == .set and !c.ty.isFloat();
}

/// `k`: the scalar operand b when it is a known constant (not in a register then).
pub fn vbin(e: anytype, c: anytype, k: ?i64) !void {
    const ty: vo.Lane = c.ty;
    const a = try e.fget(c.a, fs0);
    if (c.op.isShift()) {
        const d = e.fdst(c.dst, fs0);
        const w: u32 = ty.bits();
        if (k) |val| {
            const by: u32 = @intCast(@as(u64, @bitCast(val)) & (w - 1));
            if (by != 0) try e.w(shiftImm(c.op, ty, d, a, by)) else if (d != a) try e.w(enc.movV(d, a));
        } else {
            const r = try e.get(c.b, s0, true);
            try e.w(enc.logImm(enc.and_i, s0, r, comp.bitmask(w - 1).?));
            // sshl / ushl by a negative count is the shift right.
            if (c.op != .shl) try e.w(enc.rrr(enc.sub_r, s0, comp.zr, s0));
            try e.w(dup(ty, fs1, s0));
            try e.w(same(@intFromBool(c.op == .shr_u), 0b01000, ty, d, a, fs1));
        }
        return e.fput(c.dst, d);
    }
    if (c.op == .set) {
        if (ty.isFloat()) {
            const b = try e.fget(c.b, fs1);
            const d = acc(e, c.dst, &.{b});
            if (d != a) try e.w(enc.movV(d, a));
            try e.w(enc.rr(0x6E000400 | imm5(ty, c.lane), d, b)); // ins d[lane], b[0]
            return e.fput(c.dst, d);
        }
        const r = if (k) |val| blk: {
            if (val == 0) break :blk comp.zr;
            try e.movImm(s0, @bitCast(val));
            break :blk s0;
        } else try e.get(c.b, s0, true);
        const d = e.fdst(c.dst, fs0);
        if (d != a) try e.w(enc.movV(d, a));
        try e.w(enc.rr(0x4E001C00 | imm5(ty, c.lane), d, r));
        return e.fput(c.dst, d);
    }
    const b = try e.fget(c.b, fs1);
    var d = e.fdst(c.dst, fs0);
    const fl = ty.isFloat();
    switch (c.op) {
        .shl, .shr_s, .shr_u, .set => unreachable,
        .add => try e.w(if (fl) fsame(0, 0, 0b11010, ty, d, a, b) else same(0, 0b10000, ty, d, a, b)),
        .sub => try e.w(if (fl) fsame(0, 1, 0b11010, ty, d, a, b) else same(1, 0b10000, ty, d, a, b)),
        .mul => if (fl) {
            try e.w(fsame(1, 0, 0b11011, ty, d, a, b));
        } else if (ty == .i64) {
            // No 64-bit lane multiply in NEON: per lane through GP registers.
            try e.w(enc.umovD(s0, a, 0));
            try e.w(enc.umovD(s1, b, 0));
            try e.w(enc.rrr(enc.mul, s0, s0, s1));
            try e.w(enc.umovD(s1, a, 1));
            try e.w(enc.umovD(s2, b, 1));
            try e.w(enc.rrr(enc.mul, s1, s1, s2));
            try e.w(enc.fmovFromGp(.f64, d, s0));
            try e.w(enc.insD(d, 1, s1));
        } else try e.w(same(0, 0b10011, ty, d, a, b)),
        .div => try e.w(fsame(1, 0, 0b11111, ty, d, a, b)),
        .add_sat_s => try e.w(same(0, 0b00001, ty, d, a, b)),
        .add_sat_u => try e.w(same(1, 0b00001, ty, d, a, b)),
        .sub_sat_s => try e.w(same(0, 0b00101, ty, d, a, b)),
        .sub_sat_u => try e.w(same(1, 0b00101, ty, d, a, b)),
        .max_s => try e.w(same(0, 0b01100, ty, d, a, b)),
        .max_u => try e.w(same(1, 0b01100, ty, d, a, b)),
        .min_s => try e.w(same(0, 0b01101, ty, d, a, b)),
        .min_u => try e.w(same(1, 0b01101, ty, d, a, b)),
        .avg_u => try e.w(same(1, 0b00010, ty, d, a, b)),
        .eq => try e.w(if (fl) fsame(0, 0, 0b11100, ty, d, a, b) else same(1, 0b10001, ty, d, a, b)),
        .ne => {
            try e.w(fsame(0, 0, 0b11100, ty, d, a, b));
            try e.w(misc(1, 1, 0b00101, .i8, d, d));
        },
        .gt_s => try e.w(same(0, 0b00110, ty, d, a, b)),
        .gt_u => try e.w(same(1, 0b00110, ty, d, a, b)),
        .ge_s => try e.w(same(0, 0b00111, ty, d, a, b)),
        .ge_u => try e.w(same(1, 0b00111, ty, d, a, b)),
        .lt => try e.w(fsame(1, 1, 0b11100, ty, d, b, a)),
        .le => try e.w(fsame(1, 0, 0b11100, ty, d, b, a)),
        .max => try e.w(fsame(0, 0, 0b11110, ty, d, a, b)),
        .min => try e.w(fsame(0, 1, 0b11110, ty, d, a, b)),
        .pmin, .pmax => {
            const n, const m = if (c.op == .pmin) .{ a, b } else .{ b, a };
            d = acc(e, c.dst, &.{ a, b });
            try e.w(fsame(1, 1, 0b11100, ty, d, n, m));
            try e.w(enc.rrr(enc.bsl_16b, d, b, a));
        },
        .@"and" => try e.w(enc.rrr(enc.and_16b, d, a, b)),
        .@"or" => try e.w(enc.rrr(enc.orr_16b, d, a, b)),
        .xor => try e.w(enc.rrr(enc.eor_16b, d, a, b)),
        .andnot => try e.w(enc.rrr(0x4E601C00, d, a, b)),
        .pack_s, .pack_u => {
            const to: vo.Lane = if (ty == .i16) .i8 else .i16;
            const un: u1, const opc: u5 = if (c.op == .pack_s) .{ 0, 0b10100 } else .{ 1, 0b10010 };
            d = acc(e, c.dst, &.{b});
            try e.w(misc(0, un, opc, to, d, a));
            try e.w(misc(1, un, opc, to, d, b));
        },
        .dot => {
            try e.w(mull(0, 0, ty, fs2, a, b));
            try e.w(mull(1, 0, ty, fs0, a, b));
            try e.w(same(0, 0b10111, .i32, d, fs2, fs0));
        },
        .swizzle => try e.w(tbl(d, a, 1, b)),
        .q15mulr => try e.w(same(1, 0b10110, ty, d, a, b)),
        .mull_s => try e.w(mull(0, 0, ty, d, a, b)),
        .mull_u => try e.w(mull(0, 1, ty, d, a, b)),
        .mulh_s => try e.w(mull(1, 0, ty, d, a, b)),
        .mulh_u => try e.w(mull(1, 1, ty, d, a, b)),
    }
    try e.fput(c.dst, d);
}

/// zip1, zip2, uzp1, uzp2, trn1, trn2 by lane size: the bytes each picks.
const Perm = enum(u32) { zip1 = 0x4E003800, zip2 = 0x4E007800, uzp1 = 0x4E001800, uzp2 = 0x4E005800, trn1 = 0x4E002800, trn2 = 0x4E006800 };
fn permMask(p: Perm, lg: u2) [16]u8 {
    const w = @as(u8, 1) << lg;
    const cnt = 16 / w;
    var m: [16]u8 = undefined;
    for (&m, 0..) |*o, i| {
        const l: u8 = @as(u8, @intCast(i)) / w;
        const from = switch (p) {
            .zip1 => l / 2 + (l & 1) * cnt,
            .zip2 => l / 2 + cnt / 2 + (l & 1) * cnt,
            .uzp1 => 2 * l,
            .uzp2 => 2 * l + 1,
            .trn1 => (l & ~@as(u8, 1)) + (l & 1) * cnt,
            .trn2 => (l & ~@as(u8, 1)) + 1 + (l & 1) * cnt,
        };
        o.* = from * w + @as(u8, @intCast(i)) % w;
    }
    return m;
}

pub fn vshuf(e: anytype, c: anytype) !void {
    var mask: [16]u8 = c.mask;
    var va = c.a;
    var vb = c.b;
    // Bytes from one operand only: 0..15 of it.
    const any_a, const any_b = blk: {
        var x: [2]bool = .{ false, false };
        for (mask) |m| x[m >> 4 & 1] = true;
        break :blk x;
    };
    const one = va == vb or !any_a or !any_b;
    if (one) {
        for (&mask) |*m| m.* &= 15;
        if (!any_a) va = vb;
        vb = va;
    }
    const a = try e.fget(va, fs0);
    const b = if (one) a else try e.fget(vb, fs1);
    const d = e.fdst(c.dst, fs0);
    if (try known(e, mask, one, d, a, b)) return e.fput(c.dst, d);
    try constant(e, fs2, std.mem.readInt(u64, mask[0..8], .little), std.mem.readInt(u64, mask[8..], .little));
    if (one) {
        try e.w(tbl(d, a, 1, fs2));
    } else {
        // The two table registers are fs0 and fs1.
        if (a != fs0) try e.w(enc.movV(fs0, a));
        if (b != fs1) try e.w(enc.movV(fs1, b));
        try e.w(tbl(d, fs0, 2, fs2));
    }
    try e.fput(c.dst, d);
}

/// One instruction for the byte selection, when there is one.
fn known(e: anytype, mask: [16]u8, one: bool, d: u5, a: u5, b: u5) !bool {
    const lim: u8 = if (one) 15 else 31;
    // The same lane everywhere.
    for ([_]vo.Lane{ .i64, .i32, .i16, .i8 }) |ty| {
        const w = ty.bits() / 8;
        const first = mask[0];
        if (first % w != 0) continue;
        const all = for (mask, 0..) |m, i| {
            if (m != first + i % w) break false;
        } else true;
        if (all) {
            try e.w(dupLane(ty, d, if (first < 16) a else b, (first & 15) / w));
            return true;
        }
    }
    // Sixteen neighbouring bytes of the two operands, in either order.
    const start = mask[0];
    if (for (mask, 0..) |m, i| {
        if (m != (start + i) & lim) break false;
    } else true) {
        const n, const m = if (start < 16) .{ a, b } else .{ b, a };
        const by = start & 15;
        if (by == 0) {
            if (d != n) try e.w(enc.movV(d, n));
        } else try e.w(enc.rrr(0x6E000000 | u(by) << 11, d, n, m));
        return true;
    }
    for (std.enums.values(Perm)) |p| for (0..4) |lg| {
        const m = permMask(p, @intCast(lg));
        const eq = for (mask, m) |x, y| {
            if (x != y & lim) break false;
        } else true;
        const swapped = for (mask, m) |x, y| {
            if (x != (y ^ 16) & lim) break false;
        } else true;
        if (!eq and !swapped) continue;
        try e.w(enc.rrr(@backingInt(p) | @as(u32, @intCast(lg)) << 22, d, if (eq) a else b, if (eq) b else a));
        return true;
    };
    // Lanes reversed within wider ones: rev64, rev32, rev16.
    for ([_]struct { u4, u32 }{ .{ 8, 0x4E200800 }, .{ 4, 0x6E200800 }, .{ 2, 0x4E201800 } }) |r| {
        var lg: u2 = 0;
        while (@as(u8, 1) << lg < r[0]) : (lg += 1) {
            const w = @as(u8, 1) << lg;
            const x = r[0] - w;
            if (for (mask, 0..) |m, i| {
                if (m != i ^ x) break false;
            } else true) {
                try e.w(enc.rr(r[1] | @as(u32, lg) << 22, d, a));
                return true;
            }
        }
    }
    return false;
}

pub fn vsel(e: anytype, c: anytype) !void {
    const m = try e.fget(c.c, fs0);
    const a = try e.fget(c.a, fs1);
    const b = try e.fget(c.b, fs2);
    // The result may be built in any register that is free or holds an operand for the last time.
    const d = switch (e.flocs[c.dst]) {
        .reg => |r| @as(u5, @intCast(r)),
        else => if (m == fs0) fs0 else if (a == fs1) fs1 else if (b == fs2) fs2 else fs0,
    };
    if (d == m) {
        try e.w(enc.rrr(enc.bsl_16b, d, a, b));
    } else if (d == a) {
        try e.w(enc.rrr(enc.bif_16b, d, b, m));
    } else if (d == b) {
        try e.w(enc.rrr(enc.bit_16b, d, a, m));
    } else {
        try e.w(enc.movV(d, m));
        try e.w(enc.rrr(enc.bsl_16b, d, a, b));
    }
    try e.fput(c.dst, d);
}
