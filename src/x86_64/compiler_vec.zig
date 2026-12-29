//! x86-64 code for the machine vector ops of the IR (`vconst`, `vun`, `vbin`, `vshuf`, `vsel`), with SSE2
//! to SSE4.2. `s` is the lowering state of `compiler.zig`. Two xmm scratch registers (`fs0`, `fs1`) and
//! two GP ones (`s0`, `s1`) are free; an operand is in a register that must be kept, unless it is the
//! destination too, or in an aligned slot.
const std = @import("std");
const ir = @import("../core/ir.zig");
const x = @import("assembler.zig");
const bld = @import("builder.zig");
const comp = @import("compiler.zig");
const vo = ir.vec_ops;

const Gp = x.Gp;
const Xmm = bld.Xmm;
const V = bld.SseVec;
const FLoc = comp.FLoc;
const fs0 = comp.fs0;
const fs1 = comp.fs1;
const s0 = comp.s0;
const s1 = comp.s1;

fn n(r: Gp) u4 {
    return @backingInt(r);
}
fn at(l: FLoc, r: Xmm) bool {
    return l == .reg and l.reg == r;
}
/// `op r, l`.
fn vi(s: anytype, op: V, r: Xmm, l: FLoc, imm: u8) !void {
    switch (l) {
        .reg => |q| try s.b.emit(.vec, .{ op, r, q, imm }),
        .mem => |m| {
            s.folded_mem += 1;
            try s.b.emit(.vecM, .{ op, r, m, imm });
        },
    }
}
fn v(s: anytype, op: V, r: Xmm, l: FLoc) !void {
    try vi(s, op, r, l, 0);
}
/// `op r, q` on registers.
fn rr(s: anytype, op: V, r: Xmm, q: Xmm) !void {
    try s.b.emit(.vec, .{ op, r, q, 0 });
}
/// `r = r shifted by imm`.
fn shi(s: anytype, op: V, r: Xmm, imm: u8) !void {
    if (imm != 0) try s.b.emit(.vec, .{ op, 0, r, imm });
}
fn mov(s: anytype, r: Xmm, l: FLoc) !void {
    try s.fmov(r, l, .v2i64);
}
fn zero(s: anytype, r: Xmm) !void {
    try rr(s, .pxor, r, r);
}
fn ones(s: anytype, r: Xmm) !void {
    try rr(s, .pcmpeqd, r, r);
}
/// `r = lo, hi` (uses s0).
fn constant(s: anytype, r: Xmm, lo: u64, hi: u64) !void {
    if (lo == 0 and hi == 0) return zero(s, r);
    if (lo & hi == ~@as(u64, 0)) return ones(s, r);
    if (lo == 0) {
        // The constant in the low half moves up, zeros come in.
        try s.materialize(s0, @bitCast(hi));
        try s.b.emit(.movqXR, .{ r, s0 });
        return s.b.emit(.vec, .{ .pshufd, r, r, 0x4E });
    }
    try s.materialize(s0, @bitCast(lo));
    try s.b.emit(.movqXR, .{ r, s0 });
    if (lo == hi) return rr(s, .punpcklqdq, r, r);
    if (hi == 0) return;
    try s.materialize(s0, @bitCast(hi));
    try s.b.emit(.vec, .{ .pinsrq, r, n(s0), 1 });
}
fn splatConst(s: anytype, r: Xmm, ty: vo.Lane, k: u64) !void {
    const q: u64 = switch (ty) {
        .i8 => (k & 0xff) * 0x0101010101010101,
        .i16 => (k & 0xffff) * 0x0001000100010001,
        .i32, .f32 => (k & 0xffffffff) * 0x100000001,
        else => k,
    };
    try constant(s, r, q, q);
}
/// The destination register when no operand is in it, else fs0: free to write before the last read.
fn acc(s: anytype, d: ir.VReg, ls: []const FLoc) Xmm {
    const w = s.fdst(d);
    for (ls) |l| if (at(l, w)) return fs0;
    return w;
}
/// The GP register of `r` (constants in `scratch`).
fn gpr(s: anytype, r: ir.VReg, scratch: Gp) !Gp {
    if (s.k.get(r)) |k| {
        try s.materialize(scratch, k);
        return scratch;
    }
    return s.src(r, scratch);
}
/// `d = op(a, b)` for a two-operand instruction (`fs0` when b is in the destination).
fn two(s: anytype, d: ir.VReg, op: V, comm: bool, la: FLoc, lb: FLoc, imm: u8) !void {
    const w = s.fdst(d);
    if (at(la, w)) {
        try vi(s, op, w, lb, imm);
        return s.fput(d, w);
    }
    if (at(lb, w)) {
        if (comm) {
            try vi(s, op, w, la, imm);
            return s.fput(d, w);
        }
        try mov(s, fs0, la);
        try vi(s, op, fs0, lb, imm);
        return s.fput(d, fs0);
    }
    try mov(s, w, la);
    try vi(s, op, w, lb, imm);
    try s.fput(d, w);
}
fn not(s: anytype, r: Xmm, t: Xmm) !void {
    try ones(s, t);
    try rr(s, .pxor, r, t);
}

pub fn vconst(s: anytype, c: anytype) !void {
    const w = s.fdst(c.dst);
    try constant(s, w, c.lo, c.hi);
    try s.fput(c.dst, w);
}

fn pick(ty: vo.Lane, ops: []const V) V {
    return ops[@backingInt(ty)];
}

pub fn vun(s: anytype, c: anytype) !void {
    const b = s.b;
    const l = if (c.op == .splat) undefined else s.floc(c.src);
    const w = if (c.op.toScalar() and !(c.op == .get_u and c.ty.isFloat())) undefined else s.fdst(c.dst);
    const f64s = c.ty == .f64;
    switch (c.op) {
        .splat => {
            if (c.ty.isFloat()) {
                try s.fmov(w, s.floc(c.src), if (f64s) .f64 else .f32);
                try b.emit(.vec, .{ .pshufd, w, w, if (f64s) 0x44 else 0 });
                return s.fput(c.dst, w);
            }
            if (s.k.get(c.src)) |k| {
                try splatConst(s, w, c.ty, @bitCast(k));
                return s.fput(c.dst, w);
            }
            const r = try s.src(c.src, s0);
            if (c.ty == .i64) {
                try b.emit(.movqXR, .{ w, r });
                try rr(s, .punpcklqdq, w, w);
                return s.fput(c.dst, w);
            }
            try b.emit(.movdXR, .{ w, r });
            switch (c.ty) {
                .i8 => {
                    try zero(s, fs1);
                    try rr(s, .pshufb, w, fs1);
                },
                .i16 => {
                    try b.emit(.vec, .{ .pshuflw, w, w, 0 });
                    try b.emit(.vec, .{ .pshufd, w, w, 0 });
                },
                else => try b.emit(.vec, .{ .pshufd, w, w, 0 }),
            }
        },
        .get_s, .get_u => {
            if (c.ty.isFloat()) {
                if (c.lane == 0) try mov(s, w, l) else try vi(s, .pshufd, w, l, if (f64s) 0xEE else c.lane);
                return s.fput(c.dst, w);
            }
            const d = s.dst(c.dst);
            switch (l) {
                .mem => |m| {
                    const p = x.ptr(m.base.?, m.disp + @as(i32, c.lane) * (c.ty.bits() / 8));
                    if (c.ty == .i64) try b.emit(.movRM, .{ d, p }) else try b.emit(.loadN, .{ narrow(c.ty, c.op == .get_s), d, p });
                },
                .reg => |q| {
                    switch (c.ty) {
                        .i8 => try b.emit(.vec, .{ .pextrb, q, n(d), c.lane }),
                        .i16 => try b.emit(.vec, .{ .pextrw, q, n(d), c.lane }),
                        .i32 => if (c.lane == 0) try b.emit(.movdRX, .{ d, q }) else try b.emit(.vec, .{ .pextrd, q, n(d), c.lane }),
                        else => if (c.lane == 0) try b.emit(.movqRX, .{ d, q }) else try b.emit(.vec, .{ .pextrq, q, n(d), 1 }),
                    }
                    if (c.op == .get_s) try b.emit(.ext, .{ narrow(c.ty, true), d, d });
                },
            }
            return s.put(c.dst, d);
        },
        .any, .all => {
            const d = s.dst(c.dst);
            if (c.op == .any) {
                const r = try s.fsrc(c.src, fs0);
                try b.emit(.zero32, .{d});
                try rr(s, .ptest, r, r);
                try b.emit(.setcc, .{ .ne, d });
            } else {
                try zero(s, fs1);
                try v(s, pick(c.ty, &.{ .pcmpeqb, .pcmpeqw, .pcmpeqd, .pcmpeqq }), fs1, l);
                try b.emit(.zero32, .{d});
                try rr(s, .ptest, fs1, fs1);
                try b.emit(.setcc, .{ .e, d });
            }
            return s.put(c.dst, d);
        },
        .mask => {
            const d = s.dst(c.dst);
            switch (c.ty) {
                .i16 => {
                    try zero(s, fs1);
                    try mov(s, fs0, l);
                    try rr(s, .packsswb, fs0, fs1);
                    try b.emit(.vec, .{ .pmovmskb, n(d), fs0, 0 });
                },
                else => try b.emit(.vec, .{ pick(c.ty, &.{ .pmovmskb, .pmovmskb, .movmskps, .movmskpd }), n(d), try s.fsrc(c.src, fs0), 0 }),
            }
            return s.put(c.dst, d);
        },
        .not => {
            try mov(s, w, l);
            try not(s, w, fs1);
        },
        .abs => switch (c.ty) {
            .i8, .i16, .i32 => try v(s, pick(c.ty, &.{ .pabsb, .pabsw, .pabsd }), w, l),
            .i64 => {
                try zero(s, fs1);
                try v(s, .pcmpgtq, fs1, l);
                try mov(s, w, l);
                try rr(s, .pxor, w, fs1);
                try rr(s, .psubq, w, fs1);
            },
            .f32, .f64 => {
                try ones(s, fs1);
                try shi(s, if (f64s) .psrlqi else .psrldi, fs1, 1);
                try mov(s, w, l);
                try rr(s, .pand, w, fs1);
            },
        },
        .neg => if (c.ty.isFloat()) {
            try ones(s, fs1);
            try shi(s, if (f64s) .psllqi else .pslldi, fs1, if (f64s) 63 else 31);
            try mov(s, w, l);
            try rr(s, .pxor, w, fs1);
        } else {
            const r = acc(s, c.dst, &.{l});
            try zero(s, r);
            try v(s, pick(c.ty, &.{ .psubb, .psubw, .psubd, .psubq }), r, l);
            return s.fput(c.dst, r);
        },
        .popcnt => {
            // Bits of each pair, of each nibble, of each byte; one mask register does for a step.
            try splatConst(s, fs0, .i8, 0xAA);
            try v(s, .pand, fs0, l);
            try shi(s, .psrlwi, fs0, 1);
            try mov(s, fs1, l);
            try rr(s, .psubb, fs1, fs0);
            // hi:lo pairs: 4 hi + lo - 3 hi.
            try splatConst(s, fs0, .i8, 0xCC);
            try rr(s, .pand, fs0, fs1);
            try shi(s, .psrlwi, fs0, 2);
            for (0..3) |_| try rr(s, .psubb, fs1, fs0);
            try splatConst(s, fs0, .i8, 0xF0);
            try rr(s, .pand, fs0, fs1);
            try rr(s, .pxor, fs1, fs0);
            try shi(s, .psrlwi, fs0, 4);
            try rr(s, .paddb, fs1, fs0);
            return s.fput(c.dst, fs1);
        },
        .sqrt => try v(s, if (f64s) .sqrtpd else .sqrtps, w, l),
        .ceil, .floor, .trunc, .nearest => try vi(s, if (f64s) .roundpd else .roundps, w, l, switch (c.op) {
            .nearest => 8,
            .floor => 9,
            .ceil => 10,
            else => 11,
        }),
        .extl_s, .extl_u, .exth_s, .exth_u => {
            const op: V = if (c.op == .extl_s or c.op == .exth_s)
                pick(c.ty, &.{ .pmovsxbw, .pmovsxwd, .pmovsxdq })
            else
                pick(c.ty, &.{ .pmovzxbw, .pmovzxwd, .pmovzxdq });
            if (c.op == .extl_s or c.op == .extl_u) try v(s, op, w, l) else {
                try vi(s, .pshufd, w, l, 0xEE);
                try rr(s, op, w, w);
            }
        },
        .addp_s, .addp_u => if (c.ty == .i8) {
            // pmaddubsw multiplies unsigned bytes of the first operand by signed ones of the second.
            if (c.op == .addp_s) {
                try splatConst(s, fs0, .i8, 1);
                try v(s, .pmaddubsw, fs0, l);
                return s.fput(c.dst, fs0);
            }
            try splatConst(s, fs1, .i8, 1);
            try mov(s, w, l);
            try rr(s, .pmaddubsw, w, fs1);
        } else if (c.op == .addp_s) {
            try splatConst(s, fs1, .i16, 1);
            try mov(s, w, l);
            try rr(s, .pmaddwd, w, fs1);
        } else {
            try mov(s, fs1, l);
            try shi(s, .psrldi, fs1, 16);
            try mov(s, w, l);
            try shi(s, .pslldi, w, 16);
            try shi(s, .psrldi, w, 16);
            try rr(s, .paddd, w, fs1);
        },
        .cvt_s => try v(s, if (f64s) .cvtdq2pd else .cvtdq2ps, w, l),
        .cvt_u => if (f64s) {
            // 2^52 + x as a bit pattern, minus 2^52.
            try splatConst(s, fs1, .i32, 0x43300000);
            try mov(s, w, l);
            try rr(s, .punpckldq, w, fs1);
            try splatConst(s, fs1, .i64, 0x4330000000000000);
            try rr(s, .subpd, w, fs1);
        } else {
            // The low 16 bits and the rest are exact as floats; their sum rounds once.
            const r = acc(s, c.dst, &.{l});
            try mov(s, r, l);
            try shi(s, .pslldi, r, 16);
            try shi(s, .psrldi, r, 16);
            try mov(s, fs1, l);
            try rr(s, .psubd, fs1, r);
            try rr(s, .cvtdq2ps, r, r);
            try shi(s, .psrldi, fs1, 1);
            try rr(s, .cvtdq2ps, fs1, fs1);
            try rr(s, .addps, fs1, fs1);
            try rr(s, .addps, r, fs1);
            return s.fput(c.dst, r);
        },
        .sat_s => if (f64s) {
            // min(x, 2^31 - 1), and 0 for NaN (`minpd` gives its second operand then).
            try splatConst(s, fs1, .f64, @bitCast(@as(f64, 2147483647.0)));
            try mov(s, fs0, l);
            try b.emit(.vec, .{ .cmppd, fs0, fs0, 0 });
            try rr(s, .pand, fs0, fs1);
            try mov(s, fs1, l);
            try rr(s, .minpd, fs1, fs0);
            try rr(s, .cvttpd2dq, fs1, fs1);
            return s.fput(c.dst, fs1);
        } else {
            // cvttps2dq gives 0x80000000 out of range: flip it to 0x7fffffff where x was not negative.
            try mov(s, fs1, l);
            try b.emit(.vec, .{ .cmpps, fs1, fs1, 0 });
            try mov(s, fs0, l);
            try rr(s, .pand, fs0, fs1);
            try rr(s, .pxor, fs1, fs0);
            try rr(s, .cvttps2dq, fs0, fs0);
            try rr(s, .pand, fs1, fs0);
            try shi(s, .psradi, fs1, 31);
            try rr(s, .pxor, fs0, fs1);
            return s.fput(c.dst, fs0);
        },
        .sat_u => if (f64s) {
            try mov(s, fs0, l);
            try satU(s);
            try zero(s, fs1);
            try b.emit(.vec, .{ .shufps, fs0, fs1, 0x88 });
            return s.fput(c.dst, fs0);
        } else {
            // Two lanes at a time as f64; the first two results wait in s1.
            try v(s, .cvtps2pd, fs0, l);
            try satU(s);
            try b.emit(.vec, .{ .shufps, fs0, fs0, 0x88 });
            try b.emit(.movqRX, .{ s1, fs0 });
            try vi(s, .pshufd, fs0, l, 0xEE);
            try rr(s, .cvtps2pd, fs0, fs0);
            try satU(s);
            try b.emit(.vec, .{ .shufps, fs0, fs0, 0x88 });
            try b.emit(.movqXR, .{ fs1, s1 });
            try rr(s, .punpcklqdq, fs1, fs0);
            return s.fput(c.dst, fs1);
        },
        .demote => try v(s, .cvtpd2ps, w, l),
        .promote => try v(s, .cvtps2pd, w, l),
    }
    try s.fput(c.dst, w);
}

/// fs0 (f64 lanes) to u32, truncated and saturated, in the low half of each lane (uses fs1).
fn satU(s: anytype) !void {
    try zero(s, fs1);
    try rr(s, .maxpd, fs0, fs1); // 0 for NaN: the second operand
    try splatConst(s, fs1, .f64, @bitCast(@as(f64, 4294967295.0)));
    try rr(s, .minpd, fs0, fs1);
    try s.b.emit(.vec, .{ .roundpd, fs0, fs0, 11 });
    try splatConst(s, fs1, .f64, 0x4330000000000000); // 2^52
    try rr(s, .addpd, fs0, fs1);
}

fn narrow(ty: vo.Lane, signed: bool) bld.LoadN {
    return switch (ty) {
        .i8 => if (signed) .sx8 else .zx8,
        .i16 => if (signed) .sx16 else .zx16,
        else => if (signed) .sx32 else .zx32,
    };
}

pub fn vbin(s: anytype, c: anytype) !void {
    const b = s.b;
    const la = s.floc(c.a);
    if (c.op.isShift()) return shift(s, c, la);
    if (c.op == .set) return set(s, c, la);
    const lb = s.floc(c.b);
    const f64s = c.ty == .f64;
    // One instruction.
    const Two = struct { V, bool };
    const P = struct {
        fn f(ty: vo.Lane, ops: []const V) V {
            return pick(ty, ops);
        }
    };
    const z: V = .pxor;
    const one: ?Two = switch (c.op) {
        .add => .{ P.f(c.ty, &.{ .paddb, .paddw, .paddd, .paddq, .addps, .addpd }), true },
        .sub => .{ P.f(c.ty, &.{ .psubb, .psubw, .psubd, .psubq, .subps, .subpd }), false },
        .mul => if (c.ty == .i64) null else .{ P.f(c.ty, &.{ z, .pmullw, .pmulld, z, .mulps, .mulpd }), true },
        .div => .{ if (f64s) .divpd else .divps, false },
        .add_sat_s => .{ P.f(c.ty, &.{ .paddsb, .paddsw }), true },
        .add_sat_u => .{ P.f(c.ty, &.{ .paddusb, .paddusw }), true },
        .sub_sat_s => .{ P.f(c.ty, &.{ .psubsb, .psubsw }), false },
        .sub_sat_u => .{ P.f(c.ty, &.{ .psubusb, .psubusw }), false },
        .min_s => .{ P.f(c.ty, &.{ .pminsb, .pminsw, .pminsd }), true },
        .min_u => .{ P.f(c.ty, &.{ .pminub, .pminuw, .pminud }), true },
        .max_s => .{ P.f(c.ty, &.{ .pmaxsb, .pmaxsw, .pmaxsd }), true },
        .max_u => .{ P.f(c.ty, &.{ .pmaxub, .pmaxuw, .pmaxud }), true },
        .avg_u => .{ P.f(c.ty, &.{ .pavgb, .pavgw }), true },
        .eq => .{ P.f(c.ty, &.{ .pcmpeqb, .pcmpeqw, .pcmpeqd, .pcmpeqq, .cmpps, .cmppd }), true },
        .ne => .{ if (f64s) .cmppd else .cmpps, true },
        .lt, .le => .{ if (f64s) .cmppd else .cmpps, false },
        .gt_s => .{ P.f(c.ty, &.{ .pcmpgtb, .pcmpgtw, .pcmpgtd, .pcmpgtq }), false },
        .@"and" => .{ .pand, true },
        .@"or" => .{ .por, true },
        .xor => .{ .pxor, true },
        .pack_s => .{ if (c.ty == .i16) .packsswb else .packssdw, false },
        .pack_u => .{ if (c.ty == .i16) .packuswb else .packusdw, false },
        .dot => .{ .pmaddwd, true },
        else => null,
    };
    if (one) |o| return two(s, c.dst, o[0], o[1], la, lb, switch (c.op) {
        .lt => 1,
        .le => 2,
        .ne => 4,
        else => 0,
    });
    switch (c.op) {
        // ~b & a; `minps x, y` is x < y ? x : y.
        .andnot => return two(s, c.dst, .pandn, false, lb, la, 0),
        .pmin => return two(s, c.dst, if (f64s) .minpd else .minps, false, lb, la, 0),
        .pmax => return two(s, c.dst, if (f64s) .maxpd else .maxps, false, lb, la, 0),
        .mul => {
            // a.hi * b.lo + a.lo * b.hi, moved up, plus a.lo * b.lo.
            try mov(s, fs0, la);
            try shi(s, .psrlqi, fs0, 32);
            try v(s, .pmuludq, fs0, lb);
            try mov(s, fs1, lb);
            try shi(s, .psrlqi, fs1, 32);
            try v(s, .pmuludq, fs1, la);
            try rr(s, .paddq, fs0, fs1);
            try shi(s, .psllqi, fs0, 32);
            try mov(s, fs1, la);
            try v(s, .pmuludq, fs1, lb);
            try rr(s, .paddq, fs0, fs1);
        },
        .min, .max => {
            // Both orders differ where one operand is NaN and for zeros of opposite signs.
            const op: V = if (c.op == .min) if (f64s) .minpd else .minps else if (f64s) .maxpd else .maxps;
            try mov(s, fs0, la);
            try v(s, op, fs0, lb);
            try mov(s, fs1, lb);
            try v(s, op, fs1, la);
            if (c.op == .min) {
                try rr(s, .por, fs0, fs1); // -0, and NaN of either
                try mov(s, fs1, .{ .reg = fs0 });
            } else {
                try rr(s, .pxor, fs1, fs0); // where they differ
                try rr(s, .por, fs0, fs1); // NaN of either
                try rr(s, if (f64s) .subpd else .subps, fs0, fs1); // -0 - -0 = +0
                try mov(s, fs1, .{ .reg = fs0 });
            }
            // A NaN becomes the quiet one.
            try b.emit(.vec, .{ if (f64s) .cmppd else .cmpps, fs1, fs0, 3 });
            try rr(s, .por, fs0, fs1);
            try shi(s, if (f64s) .psrlqi else .psrldi, fs1, if (f64s) 13 else 10);
            try rr(s, .pandn, fs1, fs0);
            return s.fput(c.dst, fs1);
        },
        .gt_u, .ge_u, .ge_s => {
            const r = acc(s, c.dst, &.{ la, lb });
            if (c.op == .ge_s and c.ty == .i64) {
                try mov(s, r, lb);
                try v(s, .pcmpgtq, r, la);
                try not(s, r, fs1);
                return s.fput(c.dst, r);
            }
            try mov(s, r, la);
            try v(s, switch (c.op) {
                .gt_u => pick(c.ty, &.{ .pmaxub, .pmaxuw, .pmaxud }),
                .ge_u => pick(c.ty, &.{ .pminub, .pminuw, .pminud }),
                else => pick(c.ty, &.{ .pminsb, .pminsw, .pminsd }),
            }, r, lb);
            try v(s, pick(c.ty, &.{ .pcmpeqb, .pcmpeqw, .pcmpeqd }), r, lb);
            if (c.op == .gt_u) try not(s, r, fs1);
            return s.fput(c.dst, r);
        },
        .swizzle => {
            // pshufb gives 0 for an index with bit 7: saturate those above 15 up to there.
            try splatConst(s, fs1, .i8, 0x70);
            try v(s, .paddusb, fs1, lb);
            const w = s.fdst(c.dst);
            try mov(s, w, la);
            try rr(s, .pshufb, w, fs1);
            return s.fput(c.dst, w);
        },
        .q15mulr => {
            // Only -1 * -1 overflows, to 0x8000.
            const r = acc(s, c.dst, &.{ la, lb });
            try mov(s, r, la);
            try v(s, .pmulhrsw, r, lb);
            try splatConst(s, fs1, .i16, 0x8000);
            try rr(s, .pcmpeqw, fs1, r);
            try rr(s, .pxor, r, fs1);
            return s.fput(c.dst, r);
        },
        .mull_s, .mull_u, .mulh_s, .mulh_u => {
            const signed = c.op == .mull_s or c.op == .mulh_s;
            const high = c.op == .mulh_s or c.op == .mulh_u;
            switch (c.ty) {
                .i8 => {
                    const e: V = if (signed) .pmovsxbw else .pmovzxbw;
                    for ([2]Xmm{ fs0, fs1 }, [2]FLoc{ la, lb }) |r, l| if (high) {
                        try vi(s, .pshufd, r, l, 0xEE);
                        try rr(s, e, r, r);
                    } else try v(s, e, r, l);
                    try rr(s, .pmullw, fs0, fs1);
                },
                .i16 => {
                    try mov(s, fs1, la);
                    try v(s, if (signed) .pmulhw else .pmulhuw, fs1, lb);
                    try mov(s, fs0, la);
                    try v(s, .pmullw, fs0, lb);
                    try rr(s, if (high) .punpckhwd else .punpcklwd, fs0, fs1);
                },
                else => {
                    const sh: u8 = if (high) 0xFA else 0x50;
                    try vi(s, .pshufd, fs0, la, sh);
                    try vi(s, .pshufd, fs1, lb, sh);
                    try rr(s, if (signed) .pmuldq else .pmuludq, fs0, fs1);
                },
            }
        },
        else => unreachable, // one instruction, above
    }
    try s.fput(c.dst, fs0);
}

fn set(s: anytype, c: anytype, la: FLoc) !void {
    const b = s.b;
    const w = s.fdst(c.dst);
    if (!c.ty.isFloat()) {
        const r = try gpr(s, c.b, s0);
        try mov(s, w, la);
        try b.emit(.vec, .{ pick(c.ty, &.{ .pinsrb, .pinsrw, .pinsrd, .pinsrq }), w, n(r), c.lane });
        return s.fput(c.dst, w);
    }
    const q: FLoc = .{ .reg = try s.fsrc(c.b, fs1) };
    if (c.ty == .f32) return two(s, c.dst, .insertps, false, la, q, @as(u8, c.lane) << 4);
    return two(s, c.dst, if (c.lane == 0) .movsd else .punpcklqdq, false, la, q, 0);
}

fn shift(s: anytype, c: anytype, la: FLoc) !void {
    const b = s.b;
    const bits = c.ty.bits();
    const byte = c.ty == .i8;
    const imm: V = switch (c.op) {
        .shl => pick(c.ty, &.{ .psllwi, .psllwi, .pslldi, .psllqi }),
        .shr_u => pick(c.ty, &.{ .psrlwi, .psrlwi, .psrldi, .psrlqi }),
        else => pick(c.ty, &.{ .psrawi, .psrawi, .psradi, .psrlqi }),
    };
    if (s.k.get(c.b)) |k| {
        const w = s.fdst(c.dst);
        const by: u8 = @intCast(k & (bits - 1));
        if (by == 0) {
            try mov(s, w, la);
            return s.fput(c.dst, w);
        }
        if (byte and c.op == .shr_s) {
            // Each byte in the high half of a word.
            try mov(s, fs0, la);
            try v(s, .punpckhbw, fs0, la);
            try shi(s, .psrawi, fs0, 8 + by);
            try mov(s, fs1, la);
            try rr(s, .punpcklbw, fs1, fs1);
            try shi(s, .psrawi, fs1, 8 + by);
            try rr(s, .packsswb, fs1, fs0);
            return s.fput(c.dst, fs1);
        }
        try mov(s, w, la);
        try shi(s, imm, w, by);
        if (byte) {
            const m = @as(u32, 0xff);
            try splatConst(s, fs1, .i8, if (c.op == .shl) m << @intCast(by) else m >> @intCast(by));
            try rr(s, .pand, w, fs1);
        } else if (c.op == .shr_s and c.ty == .i64) {
            // No arithmetic shift of 64-bit lanes: extend from the moved sign bit.
            try splatConst(s, fs1, .i64, @as(u64, 1) << @intCast(63 - by));
            try rr(s, .pxor, w, fs1);
            try rr(s, .psubq, w, fs1);
        }
        return s.fput(c.dst, w);
    }
    try b.emit(.movRR, .{ s0, try s.src(c.b, s0) });
    try b.emit(.alu32RI, .{ .@"and", s0, bits - 1 });
    if (byte) {
        // As words, with the bits that cross into the neighbour masked off: before a left shift, after a
        // right one.
        if (c.op == .shl) {
            try byteMask(s, 0xff);
            try v(s, .pand, fs1, la);
            try mov(s, fs0, .{ .reg = fs1 });
            try b.emit(.movdXR, .{ fs1, s0 });
            try rr(s, .psllw, fs0, fs1);
        } else {
            try mov(s, fs0, la);
            try b.emit(.movdXR, .{ fs1, s0 });
            try rr(s, .psrlw, fs0, fs1);
            try byteMask(s, 0xff);
            try rr(s, .pand, fs0, fs1);
            if (c.op == .shr_s) {
                try byteMask(s, 0x80); // the moved sign bit
                try rr(s, .pxor, fs0, fs1);
                try rr(s, .psubb, fs0, fs1);
            }
        }
        return s.fput(c.dst, fs0);
    }
    try b.emit(.movdXR, .{ fs1, s0 });
    if (c.ty == .i64 and c.op == .shr_s) {
        // The high half of the count register carries the sign bit, moved by the count in the low half.
        try s.materialize(s1, std.math.minInt(i64));
        try b.emit(.vec, .{ .pinsrq, fs1, n(s1), 1 });
        try mov(s, fs0, la);
        try rr(s, .psrlq, fs0, fs1);
        try rr(s, .psrlq, fs1, fs1);
        try b.emit(.vec, .{ .pshufd, fs1, fs1, 0xEE });
        try rr(s, .pxor, fs0, fs1);
        try rr(s, .psubq, fs0, fs1);
        return s.fput(c.dst, fs0);
    }
    const w = s.fdst(c.dst);
    try mov(s, w, la);
    try rr(s, switch (c.op) {
        .shl => pick(c.ty, &.{ .psllw, .psllw, .pslld, .psllq }),
        .shr_u => pick(c.ty, &.{ .psrlw, .psrlw, .psrld, .psrlq }),
        else => pick(c.ty, &.{ .psraw, .psraw, .psrad, .psrlq }),
    }, w, fs1);
    try s.fput(c.dst, w);
}

/// fs1 = `m >> s0` in every byte (uses s1).
fn byteMask(s: anytype, m: u8) !void {
    const b = s.b;
    try b.emit(.movdXR, .{ fs1, s0 });
    try s.materialize(s1, @as(i64, m) * 0x0001000100010001);
    try b.emit(.vec, .{ .pinsrq, fs1, n(s1), 1 });
    try rr(s, .psrlw, fs1, fs1);
    try b.emit(.vec, .{ .pextrq, fs1, n(s1), 1 });
    try b.emit(.imulRRI, .{ s1, s1, 0x101 });
    try b.emit(.movqXR, .{ fs1, s1 });
    try rr(s, .punpcklqdq, fs1, fs1);
}

pub fn vsel(s: anytype, c: anytype) !void {
    const lc = s.floc(c.c);
    try mov(s, fs0, lc);
    try v(s, .pandn, fs0, s.floc(c.b));
    try mov(s, fs1, s.floc(c.a));
    try v(s, .pand, fs1, lc);
    const w = s.fdst(c.dst);
    if (w == fs0) {
        try rr(s, .por, fs0, fs1);
    } else {
        // (All operands are read.)
        try mov(s, w, .{ .reg = fs0 });
        try rr(s, .por, w, fs1);
    }
    try s.fput(c.dst, w);
}

fn iota(from: u8, comptime step: u8) [16]u8 {
    var r: [16]u8 = undefined;
    for (&r, 0..) |*d, i| d.* = from +% @as(u8, @intCast(i)) *% step;
    return r;
}

/// The bytes that `punpck{l,h}{bw,wd,dq,qdq} a, b` picks.
fn interleave(size: u8, high: bool) [16]u8 {
    var r: [16]u8 = undefined;
    for (&r, 0..) |*d, i_| {
        const i: u8 = @intCast(i_);
        const lane = i / size;
        d.* = lane / 2 * size + i % size + @as(u8, if (high) 8 else 0) + @as(u8, if (lane % 2 == 1) 16 else 0);
    }
    return r;
}

pub fn vshuf(s: anytype, c: anytype) !void {
    const b = s.b;
    var la = s.floc(c.a);
    var lb = s.floc(c.b);
    var m = c.mask;
    if (c.a == c.b) for (&m) |*i| {
        i.* &= 15;
    };
    var from_a = false;
    var from_b = false;
    for (m) |i| if (i < 16) {
        from_a = true;
    } else {
        from_b = true;
    };
    const w = s.fdst(c.dst);
    if (!from_a or !from_b) {
        if (from_b) la = lb;
        for (&m) |*i| i.* &= 15;
        if (std.mem.eql(u8, &m, &comptime iota(0, 1))) {
            try mov(s, w, la);
        } else if (words4(m)) |imm| {
            try vi(s, .pshufd, w, la, imm);
        } else {
            try maskConst(s, fs1, m);
            try mov(s, w, la);
            try rr(s, .pshufb, w, fs1);
        }
        return s.fput(c.dst, w);
    }
    const punpck = [_]V{ .punpcklbw, .punpcklwd, .punpckldq, .punpcklqdq, .punpckhbw, .punpckhwd, .punpckhdq, .punpckhqdq };
    // The single instructions, for both orders of the operands.
    for (0..2) |_| {
        inline for (punpck, 0..) |op, i| if (std.mem.eql(u8, &m, &comptime interleave(1 << (i & 3), i >= 4)))
            return two(s, c.dst, op, false, la, lb, 0);
        if (m[0] < 16 and std.mem.eql(u8, &m, &iota(m[0], 1))) return two(s, c.dst, .palignr, false, lb, la, m[0]);
        if (blend(m)) |imm| return two(s, c.dst, .pblendw, false, la, lb, imm);
        if (dwords(m)) |d| if (d[0] < 4 and d[1] < 4 and d[2] >= 4 and d[3] >= 4)
            return two(s, c.dst, .shufps, false, la, lb, d[0] | d[1] << 2 | (d[2] - 4) << 4 | (d[3] - 4) << 6);
        std.mem.swap(FLoc, &la, &lb);
        for (&m) |*i| i.* ^= 16;
    }
    // The bytes of each, zeros where the other's go.
    var ma: [16]u8 = undefined;
    var mb: [16]u8 = undefined;
    for (&ma, &mb, m) |*p, *q, i| {
        p.* = if (i < 16) i else 0x80;
        q.* = if (i < 16) 0x80 else i - 16;
    }
    if (at(lb, w)) {
        std.mem.swap(FLoc, &la, &lb);
        std.mem.swap([16]u8, &ma, &mb);
    }
    if (w != fs0) {
        try maskConst(s, fs1, ma);
        try mov(s, w, la);
        try rr(s, .pshufb, w, fs1);
        try maskConst(s, fs1, mb);
        try mov(s, fs0, lb);
        try rr(s, .pshufb, fs0, fs1);
        try rr(s, .por, w, fs0);
        return s.fput(c.dst, w);
    }
    // A spilled result: the first half waits in the GP scratch registers.
    try maskConst(s, fs1, ma);
    try mov(s, fs0, la);
    try rr(s, .pshufb, fs0, fs1);
    try maskConst(s, fs1, mb);
    try b.emit(.movqRX, .{ s0, fs0 });
    try b.emit(.vec, .{ .pextrq, fs0, n(s1), 1 });
    try mov(s, fs0, lb);
    try rr(s, .pshufb, fs0, fs1);
    try b.emit(.movqXR, .{ fs1, s0 });
    try b.emit(.vec, .{ .pinsrq, fs1, n(s1), 1 });
    try rr(s, .por, fs0, fs1);
    try s.fput(c.dst, fs0);
}

fn maskConst(s: anytype, r: Xmm, m: [16]u8) !void {
    try constant(s, r, std.mem.readInt(u64, m[0..8], .little), std.mem.readInt(u64, m[8..16], .little));
}
/// The dwords that `m` moves as wholes.
fn dwords(m: [16]u8) ?[4]u8 {
    var r: [4]u8 = undefined;
    for (&r, 0..) |*d, i| {
        const f = m[4 * i];
        if (f % 4 != 0) return null;
        for (0..4) |j| if (m[4 * i + j] != f + j) return null;
        d.* = f / 4;
    }
    return r;
}
fn words4(m: [16]u8) ?u8 {
    const d = dwords(m) orelse return null;
    return d[0] | d[1] << 2 | d[2] << 4 | d[3] << 6;
}
/// The `pblendw` immediate when every word stays in its place.
fn blend(m: [16]u8) ?u8 {
    var imm: u8 = 0;
    for (0..8) |i| {
        const f = m[2 * i];
        if (f & 15 != 2 * i or m[2 * i + 1] != f + 1) return null;
        if (f >= 16) imm |= @as(u8, 1) << @intCast(i);
    }
    return imm;
}
