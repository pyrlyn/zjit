//! Unwind information of compiled functions, for object files (docs/OBJECT_FILES.md):
//! the compilers describe the frame of each function (`Frame`) and its calls (`CallSite`,
//! with their landing pads); this module encodes them as DWARF call frame instructions
//! (ELF `.eh_frame`), Mach-O compact unwind encodings (`__LD,__compact_unwind`) and language
//! specific data areas (LSDA: `.gcc_except_table`, the call-site tables a personality routine
//! such as `__gxx_personality_v0` or `rust_eh_personality` reads).
//!
//! The rules describe the function body (after the prolog, each register from the
//! instruction that saves it): exceptions are thrown by calls, so this is enough for
//! synchronous unwinding. The epilogs are not described (no asynchronous unwinding from them).
const std = @import("std");

pub const Arch = enum { x86_64, aarch64 };

/// Most callee-saved registers a frame describes (AArch64 x19..x28; x86-64 has 5).
pub const max_saved = 10;

/// A callee-saved register stored by the prolog.
pub const Saved = struct {
    /// DWARF register number (`dwarf`).
    reg: u8,
    /// Bytes below the canonical frame address (CFA: the stack pointer before the call).
    cfa_off: u16,
    /// Code offset just after the store.
    at: u32,
};

/// The frame of one function.
pub const Frame = struct {
    /// False: a leaf without a frame (AArch64: the return address stays in x30; x86-64: at
    /// [rsp]); the stack pointer does not move.
    has_frame: bool = false,
    /// Code offsets just after the frame record is pushed (x29/x30 or rbp) and just after
    /// the frame pointer is set.
    record_end: u32 = 0,
    fp_end: u32 = 0,
    saved: [max_saved]Saved = undefined,
    nsaved: u8 = 0,

    pub fn save(f: *Frame, s: Saved) void {
        f.saved[f.nsaved] = s;
        f.nsaved += 1;
    }
};

pub const no_pad = std.math.maxInt(u32);

/// One call instruction: code offsets `[start, end)` (`end` is the return address) and its
/// landing pad (a code offset, or `no_pad`: the exception propagates to the caller).
pub const CallSite = struct { start: u32, end: u32, pad: u32 = no_pad, catch_all: bool = false };

/// A row of the line table: the code from offset `at` comes from line `line` of file `file`
/// (`ir.Func.files`), column `column` (0: none), from an `ir.Loc`.
pub const Line = struct { at: u32, file: u32, line: u32, column: u32 = 0 };

/// What a compiler reports for `Options.unwind`: the frame, the calls and the source lines.
pub const Info = struct {
    frame: Frame = .{},
    calls: std.ArrayList(CallSite) = .empty,
    lines: std.ArrayList(Line) = .empty,

    pub fn deinit(i: *Info, gpa: std.mem.Allocator) void {
        i.calls.deinit(gpa);
        i.lines.deinit(gpa);
        i.* = undefined;
    }
    /// True if some call has a landing pad.
    pub fn hasPads(i: *const Info) bool {
        for (i.calls.items) |c| if (c.pad != no_pad) return true;
        return false;
    }
};

/// DWARF register numbers.
pub const dwarf = struct {
    pub const a64_fp = 29;
    pub const a64_lr = 30;
    pub const a64_sp = 31;
    pub const x64_rbp = 6;
    pub const x64_rsp = 7;
    /// The return address column of x86-64.
    pub const x64_ra = 16;
    /// DWARF number of the x86-64 register with hardware encoding `hw` (rax, rcx, rdx, rbx,
    /// rsp, rbp, rsi, rdi, r8..r15).
    pub fn x64(hw: u4) u8 {
        const map = [16]u8{ 0, 2, 1, 3, 7, 6, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15 };
        return map[hw];
    }
};

/// Size of a frame record (two registers) and of one stack slot.
const record = 16;
const word = 8;

// ---- DWARF call frame information ------------------------------------------------------
pub const cfa = struct {
    pub const advance_loc: u8 = 0x40;
    pub const offset: u8 = 0x80;
    pub const nop: u8 = 0x00;
    pub const advance_loc1: u8 = 0x02;
    pub const advance_loc2: u8 = 0x03;
    pub const advance_loc4: u8 = 0x04;
    pub const def_cfa: u8 = 0x0c;
    pub const def_cfa_register: u8 = 0x0d;
    pub const def_cfa_offset: u8 = 0x0e;
    /// Low 6 bits of the one-byte forms.
    pub const low_mask: u8 = 0x3F;
};
/// CIE factors: code offsets in bytes, register offsets in words below the CFA.
pub const code_align = 1;
pub const data_align = -word;

/// The return address column.
pub fn raRegister(arch: Arch) u8 {
    return if (arch == .x86_64) dwarf.x64_ra else dwarf.a64_lr;
}

/// The CIE's initial instructions: CFA = sp at the call (x86-64: + the return address, which
/// is saved at CFA - 8).
pub fn initialInstructions(arch: Arch, gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
    try out.append(gpa, cfa.def_cfa);
    switch (arch) {
        .x86_64 => {
            try uleb(gpa, out, dwarf.x64_rsp);
            try uleb(gpa, out, word);
            try out.append(gpa, cfa.offset | dwarf.x64_ra);
            try uleb(gpa, out, 1);
        },
        .aarch64 => {
            try uleb(gpa, out, dwarf.a64_sp);
            try uleb(gpa, out, 0);
        },
    }
}

/// The FDE instructions of `fr`.
pub fn frameInstructions(arch: Arch, fr: Frame, gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
    if (!fr.has_frame) return;
    var at: u32 = 0;
    try advance(gpa, out, &at, fr.record_end);
    const x86 = arch == .x86_64;
    // After the frame record push: CFA = sp + 16 (x86-64: return address and rbp).
    try out.append(gpa, cfa.def_cfa_offset);
    try uleb(gpa, out, record);
    if (x86) {
        try offsetRule(gpa, out, dwarf.x64_rbp, record);
    } else {
        try offsetRule(gpa, out, dwarf.a64_fp, record);
        try offsetRule(gpa, out, dwarf.a64_lr, word);
    }
    try advance(gpa, out, &at, fr.fp_end);
    try out.append(gpa, cfa.def_cfa_register);
    try uleb(gpa, out, if (x86) dwarf.x64_rbp else dwarf.a64_fp);
    for (fr.saved[0..fr.nsaved]) |s| {
        try advance(gpa, out, &at, s.at);
        try offsetRule(gpa, out, s.reg, s.cfa_off);
    }
}

fn offsetRule(gpa: std.mem.Allocator, out: *std.ArrayList(u8), reg: u8, cfa_off: u16) !void {
    std.debug.assert(cfa_off % word == 0 and reg <= cfa.low_mask);
    try out.append(gpa, cfa.offset | reg);
    try uleb(gpa, out, cfa_off / word);
}

fn advance(gpa: std.mem.Allocator, out: *std.ArrayList(u8), at: *u32, to: u32) !void {
    std.debug.assert(to >= at.*);
    const d = to - at.*;
    at.* = to;
    if (d == 0) return;
    if (d <= cfa.low_mask) {
        try out.append(gpa, cfa.advance_loc | @as(u8, @intCast(d)));
    } else if (d <= std.math.maxInt(u8)) {
        try out.appendSlice(gpa, &.{ cfa.advance_loc1, @intCast(d) });
    } else if (d <= std.math.maxInt(u16)) {
        try out.append(gpa, cfa.advance_loc2);
        try put(gpa, out, u16, @intCast(d));
    } else {
        try out.append(gpa, cfa.advance_loc4);
        try put(gpa, out, u32, d);
    }
}

// ---- Mach-O compact unwind -------------------------------------------------------------
pub const compact = struct {
    pub const has_lsda: u32 = 0x40000000;
    pub const a64_frameless: u32 = 0x02000000;
    pub const a64_frame: u32 = 0x04000000;
    /// x19/x20, x21/x22, ... x27/x28 saved as pairs below the frame record.
    pub const a64_first_pair: u32 = 0x1;
    pub const a64_pairs = 5;
    pub const a64_first_reg = 19;
    pub const x64_rbp_frame: u32 = 0x01000000;
    pub const x64_stack_immd: u32 = 0x02000000;
    /// RBP_FRAME: offset (in words below rbp) of the lowest saved register, then the
    /// registers from the lowest address up, 3 bits each.
    pub const x64_offset_shift = 16;
    pub const x64_reg_bits = 3;
    /// STACK_IMMD: stack size in words (the return address alone: 1).
    pub const x64_size_shift = 16;
    /// x86-64 register numbers of the encoding (DWARF rbx, r12..r15).
    pub fn x64Reg(dw: u8) ?u32 {
        return switch (dw) {
            3 => 1,
            12...15 => dw - 10,
            else => null,
        };
    }
};

pub const Error = error{ OutOfMemory, UnsupportedFrame };

/// The compact unwind encoding of `fr` (without `compact.has_lsda`). AArch64 frames must
/// save their registers as the canonical pairs: x19 at CFA-24, x20 at CFA-32, then x21/x22
/// below them, and so on, only whole pairs (the AArch64 compiler lays them out so).
pub fn compactEncoding(arch: Arch, fr: Frame) Error!u32 {
    const sv = fr.saved[0..fr.nsaved];
    switch (arch) {
        .aarch64 => {
            if (!fr.has_frame) return compact.a64_frameless;
            if (sv.len % 2 != 0) return error.UnsupportedFrame;
            var enc: u32 = compact.a64_frame;
            var slot: u16 = record + word; // the first pair's low register: CFA - 24
            var p: u32 = 0;
            var i: usize = 0;
            while (p < compact.a64_pairs) : (p += 1) {
                const lo: u8 = @intCast(compact.a64_first_reg + 2 * p);
                const at_lo = for (sv) |s| {
                    if (s.reg == lo) break s.cfa_off;
                } else null;
                const at_hi = for (sv) |s| {
                    if (s.reg == lo + 1) break s.cfa_off;
                } else null;
                if (at_lo == null and at_hi == null) continue;
                if (at_lo != slot or at_hi != slot + word) return error.UnsupportedFrame;
                enc |= compact.a64_first_pair << @intCast(p);
                slot += record;
                i += 2;
            }
            if (i != sv.len) return error.UnsupportedFrame;
            return enc;
        },
        .x86_64 => {
            if (!fr.has_frame) return compact.x64_stack_immd | 1 << compact.x64_size_shift;
            // Pushed right after `mov rbp, rsp`: register i at rbp - 8 * (i + 1).
            var regs: u32 = 0;
            const n: u32 = @intCast(sv.len);
            for (0..sv.len) |k| {
                const s = sv[sv.len - 1 - k]; // lowest address first
                if (s.cfa_off != record + word * (n - k)) return error.UnsupportedFrame;
                const r = compact.x64Reg(s.reg) orelse return error.UnsupportedFrame;
                regs |= r << @intCast(compact.x64_reg_bits * k);
            }
            return compact.x64_rbp_frame | n << compact.x64_offset_shift | regs;
        },
    }
}

// ---- LSDA ------------------------------------------------------------------------------
pub const eh_pe = struct {
    pub const absptr: u8 = 0x00;
    pub const uleb128: u8 = 0x01;
    pub const sdata4: u8 = 0x0b;
    pub const pcrel: u8 = 0x10;
    pub const indirect: u8 = 0x80;
    pub const omit: u8 = 0xff;
};

/// The LSDA of a function: landing pads relative to the function start, one call-site
/// record per call (`calls` in code order), a catch-all action (type filter 1, a null type
/// entry: "catch everything") for `catch_all` pads, no action (a cleanup) for the others.
pub fn writeLsda(calls: []const CallSite, gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
    var catches = false;
    for (calls) |c| catches = catches or (c.pad != no_pad and c.catch_all);
    var table: std.ArrayList(u8) = .empty;
    defer table.deinit(gpa);
    for (calls) |c| {
        try uleb(gpa, &table, c.start);
        try uleb(gpa, &table, c.end - c.start);
        try uleb(gpa, &table, if (c.pad == no_pad) 0 else c.pad);
        // Action 1: the first (only) action record.
        try uleb(gpa, &table, @intFromBool(c.pad != no_pad and c.catch_all));
    }
    // The action record: type filter 1, no next action; the type table: one null entry.
    const action = [_]u8{ 1, 0 };
    const type_entry = word;
    try out.append(gpa, eh_pe.omit); // landing pads relative to the function start
    if (catches) {
        try out.append(gpa, eh_pe.absptr);
        try uleb(gpa, out, 1 + ulebLen(table.items.len) + table.items.len + action.len + type_entry);
    } else try out.append(gpa, eh_pe.omit);
    try out.append(gpa, eh_pe.uleb128);
    try uleb(gpa, out, table.items.len);
    try out.appendSlice(gpa, table.items);
    if (catches) {
        try out.appendSlice(gpa, &action);
        try out.appendNTimes(gpa, 0, type_entry);
    }
}

// ---- encoding helpers ------------------------------------------------------------------
pub fn uleb(gpa: std.mem.Allocator, out: *std.ArrayList(u8), v: u64) !void {
    var x = v;
    while (true) {
        const b: u8 = @truncate(x & 0x7F);
        x >>= 7;
        if (x == 0) return out.append(gpa, b);
        try out.append(gpa, b | 0x80);
    }
}
pub fn sleb(gpa: std.mem.Allocator, out: *std.ArrayList(u8), v: i64) !void {
    var x = v;
    while (true) {
        const b: u8 = @truncate(@as(u64, @bitCast(x)) & 0x7F);
        x >>= 7;
        const done = (x == 0 and b & 0x40 == 0) or (x == -1 and b & 0x40 != 0);
        if (done) return out.append(gpa, b);
        try out.append(gpa, b | 0x80);
    }
}
pub fn ulebLen(v: u64) usize {
    var n: usize = 1;
    var x = v >> 7;
    while (x != 0) : (x >>= 7) n += 1;
    return n;
}
fn put(gpa: std.mem.Allocator, out: *std.ArrayList(u8), comptime T: type, v: T) !void {
    var b: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &b, v, .little);
    try out.appendSlice(gpa, &b);
}

// ---- tests -----------------------------------------------------------------------------
const t = std.testing;

test "unwind: LEB128" {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    try uleb(t.allocator, &out, 624485);
    try sleb(t.allocator, &out, -123456);
    try sleb(t.allocator, &out, -8);
    try t.expectEqualSlices(u8, &.{ 0xE5, 0x8E, 0x26, 0xC0, 0xBB, 0x78, 0x78 }, out.items);
    try t.expectEqual(@as(usize, 3), ulebLen(624485));
}

fn a64Frame(regs: []const u8) Frame {
    var fr: Frame = .{ .has_frame = true, .record_end = 4, .fp_end = 8 };
    // stp regs[2k], regs[2k+1]: the first at CFA - 32 - 16k, the second 8 above.
    for (regs, 0..) |r, i| fr.save(.{ .reg = r, .cfa_off = @intCast(32 + 16 * (i / 2) - 8 * (i % 2)), .at = @intCast(12 + 4 * (i / 2)) });
    return fr;
}

test "unwind: compact encodings" {
    try t.expectEqual(compact.a64_frameless, try compactEncoding(.aarch64, .{}));
    try t.expectEqual(compact.a64_frame, try compactEncoding(.aarch64, a64Frame(&.{})));
    // Canonical: (x20, x19) then (x22, x21) / only the x23/x24 pair.
    try t.expectEqual(compact.a64_frame | 0b11, try compactEncoding(.aarch64, a64Frame(&.{ 20, 19, 22, 21 })));
    try t.expectEqual(compact.a64_frame | 0b100, try compactEncoding(.aarch64, a64Frame(&.{ 24, 23 })));
    try t.expectError(error.UnsupportedFrame, compactEncoding(.aarch64, a64Frame(&.{ 19, 20 })));
    try t.expectError(error.UnsupportedFrame, compactEncoding(.aarch64, a64Frame(&.{19})));
    try t.expectEqual(compact.x64_stack_immd | 1 << compact.x64_size_shift, try compactEncoding(.x86_64, .{}));
    // push rbx; push r12: rbx at rbp-8 (CFA-24), r12 at rbp-16 (CFA-32), listed from r12.
    var fr: Frame = .{ .has_frame = true, .record_end = 1, .fp_end = 4 };
    fr.save(.{ .reg = 3, .cfa_off = 24, .at = 5 });
    fr.save(.{ .reg = 12, .cfa_off = 32, .at = 7 });
    try t.expectEqual(compact.x64_rbp_frame | 2 << 16 | 2 | 1 << 3, try compactEncoding(.x86_64, fr));
}

test "unwind: frame instructions" {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    try frameInstructions(.aarch64, a64Frame(&.{ 20, 19 }), t.allocator, &out);
    // advance 4; cfa_offset 16; x29 at cfa-16, x30 at cfa-8; advance 4; cfa x29;
    // advance 4; x20 at cfa-32, x19 at cfa-24.
    try t.expectEqualSlices(u8, &.{ 0x44, 0x0e, 16, 0x80 | 29, 2, 0x80 | 30, 1, 0x44, 0x0d, 29, 0x44, 0x80 | 20, 4, 0x80 | 19, 3 }, out.items);
    out.clearRetainingCapacity();
    try initialInstructions(.x86_64, t.allocator, &out);
    try t.expectEqualSlices(u8, &.{ 0x0c, 7, 8, 0x90, 1 }, out.items);
    out.clearRetainingCapacity();
    var at: u32 = 0;
    try advance(t.allocator, &out, &at, 300);
    try advance(t.allocator, &out, &at, 70000 + 300);
    try t.expectEqualSlices(u8, &.{ 0x03, 0x2C, 0x01, 0x04, 0x70, 0x11, 0x01, 0x00 }, out.items);
}

test "unwind: LSDA call-site tables" {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    try writeLsda(&.{ .{ .start = 8, .end = 12, .pad = 40 }, .{ .start = 20, .end = 24 } }, t.allocator, &out);
    try t.expectEqualSlices(u8, &.{ 0xff, 0xff, 0x01, 8, 8, 4, 40, 0, 20, 4, 0, 0 }, out.items);
    out.clearRetainingCapacity();
    try writeLsda(&.{.{ .start = 8, .end = 12, .pad = 40, .catch_all = true }}, t.allocator, &out);
    // TType base: 1 + 1 + 4 + 2 + 8 bytes after its own field.
    try t.expectEqualSlices(u8, &([_]u8{ 0xff, 0x00, 16, 0x01, 4, 8, 4, 40, 1, 1, 0 } ++ @as([8]u8, @splat(0))), out.items);
}
