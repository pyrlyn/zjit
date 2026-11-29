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
    var ng: u8 = 0;
    var nf: u8 = 0;
    var off: u32 = 0;
    for (tys, out[0..tys.len]) |tp, *p| {
        if (isFp(tp) and nf < conv.fp) {
            p.* = .{ .fp = nf };
            nf += 1;
        } else if (!isFp(tp) and ng < conv.gp) {
            p.* = .{ .gp = ng };
            ng += 1;
        } else {
            const size: u32 = if (conv.natural_stack) tp.size() else stack_slot;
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
