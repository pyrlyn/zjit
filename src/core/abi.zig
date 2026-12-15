//! C placement of the arguments and results of typed calls and signatures (object code),
//! shared by the x86-64 (System V) and AArch64 (AAPCS64 and its Apple variant) compilers.
//!
//! Arguments are scalars: i64 values take the next free GP argument register, f32/f64 values
//! the next free FP one (the classes are counted apart). Once a class is exhausted, its
//! arguments go to the stack in order: 8-byte slots, except on Apple AArch64, where a stack
//! argument takes its own size and alignment (an f32 takes 4 bytes). A pair result takes the
//! first two result registers of its classes (x0/x1 or d0/d1, rax/rdx or xmm0/xmm1; an i64
//! and an f64 come back in x0 and d0, rax and xmm0), as C returns a struct of two scalars.
const std = @import("std");
const ir = @import("ir.zig");

pub const Conv = struct {
    /// Argument registers of each class.
    gp: u8,
    fp: u8,
    /// Stack arguments take their natural size and alignment (Apple AArch64).
    natural_stack: bool = false,

    pub const sysv: Conv = .{ .gp = 6, .fp = 8 };
    pub const aapcs64: Conv = .{ .gp = 8, .fp = 8 };
    pub const apple_arm64: Conv = .{ .gp = 8, .fp = 8, .natural_stack = true };
};

/// Size of a stack argument slot outside `Conv.natural_stack`.
pub const stack_slot = 8;
/// Stack pointer alignment at a call.
pub const stack_align = 16;

/// Where one argument (or result) goes: argument register `n` of its class, or the stack
/// argument area at byte offset `n` (from the stack pointer at the call).
pub const Place = union(enum) { gp: u8, fp: u8, stack: u32 };

pub fn isFp(tp: ir.Type) bool {
    return tp == .f32 or tp == .f64;
}

/// Places arguments of types `tys` into `out` (`out.len >= tys.len`); returns the size of
/// the stack argument area, not rounded to `stack_align`.
pub fn place(conv: Conv, tys: []const ir.Type, out: []Place) u32 {
    return placeWithArgAbi(conv, tys, &.{}, out);
}

/// Additive argument ABI metadata; empty uses the legacy scalar placement.
/// On Apple AArch64 narrow GP values take their stated natural stack width.
/// Callers must verify length and integer-only metadata before placement.
pub fn placeWithArgAbi(conv: Conv, tys: []const ir.Type, metas: []const ir.ArgAbi, out: []Place) u32 {
    return placeImpl(conv, tys, metas, &.{}, out, false);
}

/// Opt-in AArch64 short-vector ABI. Existing `place` and `placeWithArgAbi`
/// retain scalar classification. All current IR vector types are 16 bytes.
pub fn placeAarch64Vector(apple: bool, tys: []const ir.Type, metas: []const ir.ArgAbi, out: []Place) u32 {
    return placeImpl(if (apple) .apple_arm64 else .aapcs64, tys, metas, &.{}, out, true);
}

/// Checked shape-aware Apple AArch64 layout for the future opaque transport path.
/// Missing shape metadata retains the existing vector layout. A non-null shape
/// requires the v2i64 FP carrier and cannot also be a narrow integer argument.
/// This is a layout-only API; compilation of these shapes is not yet enabled.
pub fn placeAppleVectorShapes(tys: []const ir.Type, metas: []const ir.ArgAbi, shapes: []const ?ir.VectorShape, out: []Place) error{InvalidShape}!u32 {
    if (tys.len > ir.max_args or out.len < tys.len or
        (metas.len != 0 and metas.len != tys.len) or
        (shapes.len != 0 and shapes.len != tys.len)) return error.InvalidShape;
    for (tys, 0..) |tp, i| {
        if (metas.len != 0 and metas[i].narrow() and tp != .i64) return error.InvalidShape;
        if (shapes.len != 0 and shapes[i] != null and tp != .v2i64) return error.InvalidShape;
    }
    return placeImpl(.apple_arm64, tys, metas, shapes, out, true);
}

fn placeImpl(conv: Conv, tys: []const ir.Type, metas: []const ir.ArgAbi, shapes: []const ?ir.VectorShape, out: []Place, comptime vectors: bool) u32 {
    std.debug.assert(metas.len == 0 or metas.len == tys.len);
    var ng: u8 = 0;
    var nf: u8 = 0;
    var off: u32 = 0;
    for (tys, out[0..tys.len], 0..) |tp, *p, i| {
        const fp = isFp(tp) or (vectors and tp.isVector());
        if (fp and nf < conv.fp) {
            p.* = .{ .fp = nf };
            nf += 1;
        } else if (!fp and ng < conv.gp) {
            p.* = .{ .gp = ng };
            ng += 1;
        } else {
            const size: u32 = if (vectors and tp.isVector())
                if (shapes.len != 0) if (shapes[i]) |shape| shape.bytes() else tp.size() else tp.size()
            else if (conv.natural_stack)
                if (metas.len != 0 and metas[i].narrow()) metas[i].width.bytes() else tp.size()
            else
                stack_slot;
            off = std.mem.alignForward(u32, off, size);
            p.* = .{ .stack = off };
            off += size;
        }
    }
    return off;
}

/// Result registers of a single (`second == null`) or pair result.
pub fn results(first: ir.Type, second: ?ir.Type) [2]Place {
    var out: [2]Place = undefined;
    out[0] = if (isFp(first)) .{ .fp = 0 } else .{ .gp = 0 };
    if (second) |s| {
        const same = isFp(s) == isFp(first);
        const n: u8 = @intFromBool(same);
        out[1] = if (isFp(s)) .{ .fp = n } else .{ .gp = n };
    } else out[1] = out[0];
    return out;
}

const t = std.testing;

test "abi: register classes counted apart, then stack slots" {
    var out: [12]Place = undefined;
    const tys = [_]ir.Type{ .i64, .f64, .i64, .f32, .i64, .i64, .i64, .i64, .i64, .f32, .i64 };
    try t.expectEqual(@as(u32, 8 + 8), place(.sysv, &tys, &out));
    try t.expectEqual(Place{ .gp = 0 }, out[0]);
    try t.expectEqual(Place{ .fp = 0 }, out[1]);
    try t.expectEqual(Place{ .fp = 1 }, out[3]);
    try t.expectEqual(Place{ .gp = 5 }, out[7]);
    try t.expectEqual(Place{ .stack = 0 }, out[8]);
    try t.expectEqual(Place{ .fp = 2 }, out[9]);
    try t.expectEqual(Place{ .stack = 8 }, out[10]);
    // AAPCS64: eight GP registers; Apple packs an f32 stack argument into 4 bytes.
    const many = [_]ir.Type{ .f32, .f32, .f32, .f32, .f32, .f32, .f32, .f32, .f32, .f32, .f64 };
    try t.expectEqual(@as(u32, 8 + 8 + 8), place(.aapcs64, &many, &out));
    try t.expectEqual(Place{ .stack = 8 }, out[9]);
    try t.expectEqual(@as(u32, 4 + 4 + 8), place(.apple_arm64, &many, &out));
    try t.expectEqual(Place{ .stack = 4 }, out[9]);
    try t.expectEqual(Place{ .stack = 8 }, out[10]);
}

test "abi: pair results take the first registers of their classes" {
    try t.expectEqual([2]Place{ .{ .gp = 0 }, .{ .gp = 1 } }, results(.i64, .i64));
    try t.expectEqual([2]Place{ .{ .fp = 0 }, .{ .fp = 1 } }, results(.f64, .f32));
    try t.expectEqual([2]Place{ .{ .gp = 0 }, .{ .fp = 0 } }, results(.i64, .f64));
    try t.expectEqual([2]Place{ .{ .fp = 0 }, .{ .gp = 0 } }, results(.f32, .i64));
}

test "abi: opt-in packed integer widths leave legacy placements unchanged" {
    const tys: [13]ir.Type = @splat(.i64);
    const metas = [_]ir.ArgAbi{ .{}, .{}, .{}, .{}, .{}, .{}, .{}, .{}, .{ .width = .w8 }, .{ .width = .w16, .signed = true }, .{ .width = .w8 }, .{ .width = .w32 }, .{} };
    var old: [tys.len]Place = undefined;
    var out: [tys.len]Place = undefined;
    try t.expectEqual(@as(u32, 40), place(.apple_arm64, &tys, &old));
    try t.expectEqual(@as(u32, 24), placeWithArgAbi(.apple_arm64, &tys, &metas, &out));
    for (0..8) |i| try t.expectEqual(Place{ .gp = @intCast(i) }, out[i]);
    for ([_]u32{ 0, 2, 4, 8, 16 }, out[8..]) |offset, actual| try t.expectEqual(Place{ .stack = offset }, actual);
    try t.expectEqual(@as(u32, 40), placeWithArgAbi(.apple_arm64, &tys, &.{}, &out));
    try t.expectEqual(old, out);
    // The lower-level layout API retains ordinary AAPCS64 slot placement.
    try t.expectEqual(@as(u32, 40), placeWithArgAbi(.aapcs64, &tys, &metas, &out));
    try t.expectEqual(old, out);
}

test "abi: opt-in AArch64 128-bit vectors share FP registers and use aligned stack slots" {
    const tys = [_]ir.Type{ .v2i64, .f32, .v4f32, .v4i32, .v2f64, .f64, .v2i64, .v4i32, .i64, .f32, .v2i64, .f64 };
    var placements: [tys.len]Place = undefined;
    try t.expectEqual(@as(u32, 40), placeAarch64Vector(true, &tys, &.{}, &placements));
    for (0..8) |i| try t.expectEqual(Place{ .fp = @intCast(i) }, placements[i]);
    try t.expectEqual(Place{ .gp = 0 }, placements[8]);
    try t.expectEqual(Place{ .stack = 0 }, placements[9]);
    try t.expectEqual(Place{ .stack = 16 }, placements[10]);
    try t.expectEqual(Place{ .stack = 32 }, placements[11]);
    try t.expectEqual(@as(u32, 40), placeAarch64Vector(false, &tys, &.{}, &placements));
    try t.expectEqual(Place{ .stack = 16 }, placements[10]);
    // No new interpretation for clients of the legacy scalar classifier.
    try t.expect(!isFp(.v2i64));
    try t.expectEqual(Place{ .gp = 0 }, results(.v2i64, null)[0]);
}

test "abi: opaque vector shapes use the stock Apple D/Q stack widths" {
    const tys = [_]ir.Type{ .f32, .v2i64, .f32, .f32, .f32, .f32, .f32, .f32, .f32, .v2i64, .v2i64, .f32, .i64 };
    const shapes = [_]?ir.VectorShape{ null, .i8x8, null, null, null, null, null, null, null, .i64x1, .i8x16, null, null };
    var out: [tys.len]Place = undefined;
    try t.expectEqual(@as(u32, 36), try placeAppleVectorShapes(&tys, &.{}, &shapes, &out));
    for (0..8) |i| try t.expectEqual(Place{ .fp = @intCast(i) }, out[i]);
    for ([_]u32{ 0, 8, 16, 32 }, out[8..12]) |offset, actual| try t.expectEqual(Place{ .stack = offset }, actual);
    try t.expectEqual(Place{ .gp = 0 }, out[12]);
    // Empty shape metadata is exactly the existing Q layout.
    var legacy: [tys.len]Place = undefined;
    const size = placeAarch64Vector(true, &tys, &.{}, &legacy);
    try t.expectEqual(size, try placeAppleVectorShapes(&tys, &.{}, &.{}, &out));
    try t.expectEqual(legacy, out);
}

test "abi: opaque layout rejects malformed input before touching output" {
    var out = [_]Place{.{ .gp = 7 }};
    try t.expectError(error.InvalidShape, placeAppleVectorShapes(&.{.i64}, &.{}, &.{.i8x8}, &out));
    try t.expectError(error.InvalidShape, placeAppleVectorShapes(&.{.v2i64}, &.{.{ .width = .w8 }}, &.{.i8x8}, &out));
    try t.expectError(error.InvalidShape, placeAppleVectorShapes(&.{.v2i64}, &.{}, &.{ .i8x8, .i16x8 }, &out));
    try t.expectError(error.InvalidShape, placeAppleVectorShapes(&.{ .v2i64, .v2i64 }, &.{}, &.{}, &out));
    try t.expectEqual(Place{ .gp = 7 }, out[0]);
    for ([_]ir.VectorShape{ .i8x8, .i64x1, .i8x16, .i16x8, .i16x4, .i32x2 }, [_]u8{ 8, 1, 16, 8, 4, 2 }) |shape, lanes| try t.expectEqual(lanes, shape.lanes());
}
