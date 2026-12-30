//! `brtable` in the native x86-64 and AArch64 compilers, against `ir.interpret`: every index inside and outside the
//! table, the index in a register, in memory and constant, loops and the entry block as targets, code that follows
//! another function, long tables and far targets.
const std = @import("std");
const builtin = @import("builtin");
const ir = @import("core/ir.zig");
const CodeBuffer = @import("core/code_buffer.zig").CodeBuffer;
const JitRuntime = @import("core/jit_runtime.zig");
const wide = @import("wide_ops_tests.zig");
const t = std.testing;
const Text = wide.Text;

/// Around the ends of a table of `n` targets, with and without garbage in the high half.
fn indices(n: u32, buf: *[16][2]i64) []const [2]i64 {
    const garbage = 0x7fff_ffff_0000_0000;
    const last: i64 = n - 1;
    var k: usize = 0;
    for ([_]i64{ 0, 1, @divTrunc(last, 2), last - 1, last, last + 1, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, -1, garbage, garbage + last - 1, garbage + last, std.math.minInt(i64), std.math.minInt(i64) + 1 }) |i| {
        buf[k] = .{ i, 3 *% i +% 1 };
        k += 1;
    }
    return buf[0..k];
}

/// `n` targets of which every third repeats the first one. Each adds a number of its own to a value that lives
/// across the jump.
fn table(s: *Text, n: u32, head: []const u8, index: []const u8, pad: usize) !void {
    s.out.clearRetainingCapacity();
    try s.line("func f 3\nb0:\n  v3 = load v0 0\n  v4 = add v3 v2\n  v5 = mul v4 v1{s}", .{head});
    try s.out.print(t.allocator, "  brtable {s}", .{index});
    for (0..n) |i| try s.out.print(t.allocator, " t{d}", .{if (i % 3 == 2) 0 else i});
    try s.line("", .{});
    for (0..n) |i| {
        if (i % 3 == 2) continue;
        try s.line("t{d}:\n  v6 = const {d}\n  v5 = add v5 v6", .{ i, 1000 * i + 7 });
        for (0..pad) |_| try s.line("  v5 = mul v5 v4\n  v5 = xor v5 v6", .{});
        try s.line("  br end", .{});
    }
    try s.line("end:\n  v5 = xor v5 v3\n  v5 = add v5 v4\n  store v0 8 v5\n  ret v5", .{});
}

test "jump tables: every index, in a register, computed and constant" {
    if (!wide.native) return error.SkipZigTest;
    var s: Text = .{};
    defer s.out.deinit(t.allocator);
    var buf: [16][2]i64 = undefined;
    for ([_]u32{ 1, 2, 3, 4, 7, 16, 17, 129, 300 }) |n| {
        const in = indices(n, &buf);
        try table(&s, n, "", "v1", 0);
        try wide.checkSrc(s.out.items, in, &.{ 11, 0 });
        // Every target of the table.
        if (n == 17) for (0..19) |i| try wide.checkSrc(s.out.items, &.{.{ @intCast(i), 5 }}, &.{ 11, 0 });
        // The index dies in the jump, or is live after it.
        try table(&s, n, "\n  v7 = add v1 v3", "v7", 0);
        try wide.checkSrc(s.out.items, in, &.{ @bitCast(@as(i64, -11)), 0 });
        try table(&s, n, "\n  v7 = load v0 8", "v7", 0);
        for (in) |x| try wide.checkSrc(s.out.items, &.{.{ x[1], x[0] }}, &.{ 11, @bitCast(x[0]) });
        for (in) |x| {
            const head = try std.fmt.allocPrint(t.allocator, "\n  v7 = const {d}", .{x[0]});
            defer t.allocator.free(head);
            try table(&s, n, head, "v7", 0);
            try wide.checkSrc(s.out.items, &.{.{ 5, 6 }}, &.{ 11, 0 });
        }
    }
}

test "jump tables: the index is one of several constants" {
    if (!wide.native) return error.SkipZigTest;
    // Only the jump reads v3, which is known in each block that sets it and not where they meet.
    try wide.checkSrc(
        \\func f 3
        \\b0:
        \\  v3 = const 0
        \\  cbr lt v1 v2 less more
        \\less:
        \\  v3 = const 2
        \\  br next
        \\more:
        \\  cbr eq v1 v2 next far
        \\far:
        \\  v3 = const 9
        \\  br next
        \\next:
        \\  brtable v3 one two three four
        \\one:
        \\  ret v1
        \\two:
        \\  ret v0
        \\three:
        \\  ret v2
        \\four:
        \\  v4 = sub v1 v2
        \\  ret v4
    , &.{ .{ 5, 5 }, .{ 5, 6 }, .{ 8, 6 }, .{ -1, 1 } }, &.{0});
}

test "jump tables: a value that only one target reads lives across the jump" {
    if (!wide.native) return error.SkipZigTest;
    const src =
        \\func f 3
        \\b0:
        \\  v3 = mul v1 v1
        \\  v4 = add v3 v1
        \\  v5 = xor v4 v3
        \\  v6 = sub v5 v4
        \\  brtable v2 a b c d
        \\a:
        \\  ret v3
        \\b:
        \\  ret v4
        \\c:
        \\  ret v5
        \\d:
        \\  ret v6
    ;
    for (0..5) |i| try wide.checkSrc(src, &.{ .{ 7, @intCast(i) }, .{ -13, @intCast(i) } }, &.{0});
}

test "jump tables: a landing pad must not read what a target of its table reads" {
    // The value is read behind one of the targets only.
    for ([_][]const u8{ "a b c", "b a c", "b c a" }) |targets| {
        const src = try std.fmt.allocPrint(t.allocator,
            \\func f 1
            \\personality @pers
            \\e:
            \\  v1 = call @g v0 unwind pad
            \\  ret v1
            \\pad:
            \\  v2 = landingpad
            \\  brtable v2 {s}
            \\a:
            \\  ret v0
            \\b:
            \\  ret v2
            \\c:
            \\  ret v2
        , .{targets});
        defer t.allocator.free(src);
        var f = try ir.parse(t.allocator, src);
        defer f.deinit();
        try f.verify();
        try t.expectError(error.PadLiveIn, f.checkPads(t.allocator));
        for (f.blocks.items[2].ops.items) |*op| op.ret = 2;
        try f.checkPads(t.allocator);
    }
}

test "jump tables: more targets than a compare holds, targets out of reach of a short branch" {
    if (!wide.native) return error.SkipZigTest;
    var s: Text = .{};
    defer s.out.deinit(t.allocator);
    var buf: [16][2]i64 = undefined;
    // 4095 is the last immediate of AArch64 compares.
    for ([_]u32{ 4096, 4097, 5000 }) |n| {
        try table(&s, n, "", "v1", 0);
        try wide.checkSrc(s.out.items, indices(n, &buf), &.{ 11, 0 });
    }
    // Bodies of some kilobytes: the default is past the reach of a conditional branch of either machine in the large one.
    try table(&s, 12, "", "v1", 60);
    try wide.checkSrc(s.out.items, indices(12, &buf), &.{ 11, 0 });
    try table(&s, 40, "", "v1", 4000);
    try wide.checkSrc(s.out.items, indices(40, &buf), &.{ 11, 0 });
}

test "jump tables: loops, targets before the jump, the entry block and the next block" {
    if (!wide.native) return error.SkipZigTest;
    // An interpreter loop: v5 is the program counter, the opcode is the byte at v0 + v5.
    try wide.checkSrc(
        \\func f 3
        \\b0:
        \\  v5 = const 0
        \\  v6 = const 1
        \\  br next
        \\inc:
        \\  v2 = add v2 v6
        \\  br next
        \\next:
        \\  v7 = loadx.u8 v0 v5 0
        \\  v5 = add v5 v6
        \\  brtable v7 inc dbl next dec halt
        \\dbl:
        \\  v2 = add v2 v2
        \\  br next
        \\dec:
        \\  v2 = sub v2 v6
        \\  v2 = xor v2 v1
        \\  br next
        \\halt:
        \\  store v0 24 v2
        \\  ret v5
    , &.{ .{ 0, 0 }, .{ 7, -3 }, .{ -1, 1 << 40 } }, &.{ 0x0102_0300_0001_0100, 0x0303_0101_0200_0001, 0xff04_0302_0100_0101, 0 });
    // The entry block is a target: it runs again with the parameters as they are.
    try wide.checkSrc(
        \\func f 3
        \\b0:
        \\  v3 = load v0 0
        \\  v4 = const 1
        \\  v3 = sub v3 v4
        \\  store v0 0 v3
        \\  v1 = add v1 v2
        \\  v5 = and v1 v4
        \\  v6 = const 0
        \\  v7 = cmp lt v3 v6
        \\  v5 = add v5 v7
        \\  v5 = add v5 v7
        \\  brtable v5 b0 b0 done
        \\done:
        \\  ret v1
    , &.{ .{ 0, 0 }, .{ 7, -3 }, .{ -1, 1 << 40 } }, &.{9});
    // All targets are one block, and it comes next.
    try wide.checkSrc("func f 3\nb0:\n  brtable v1 a a a\na:\n  ret v2\n", &.{ .{ 0, 4 }, .{ 9, 5 } }, &.{0});
    try wide.checkSrc("func f 3\nb0:\n  brtable v1 a\na:\n  ret v2\n", &.{ .{ 0, 4 }, .{ 9, 5 } }, &.{0});
}

test "jump tables: functions one after another in a buffer" {
    if (!wide.native) return error.SkipZigTest;
    var s: Text = .{};
    defer s.out.deinit(t.allocator);
    var cb = CodeBuffer.init(t.allocator);
    defer cb.deinit();
    var at: [6]usize = undefined;
    var funcs: [6]ir.Func = undefined;
    var made: usize = 0;
    defer for (funcs[0..made]) |*f| f.deinit();
    for (&at, &funcs, 0..) |*a, *f, i| {
        try table(&s, @intCast(3 + 2 * i), "", "v1", 3 * i);
        f.* = try ir.parse(t.allocator, s.out.items);
        made += 1;
        a.* = cb.offset();
        _ = try wide.C.compile(t.allocator, f, &cb, .{});
    }
    const code = try JitRuntime.add(&cb);
    defer code.release();
    const base = @intFromPtr(code.ptr(*const u8));
    for (at, &funcs) |a, *f| for (0..16) |i| {
        var mem = [2]u64{ 3, 0 };
        const p: i64 = @bitCast(@intFromPtr(&mem));
        const want = try ir.interpret(f, &.{ p, @intCast(i), 9 }, 1000);
        const run: *const fn (i64, i64, i64) callconv(.c) i64 = @ptrFromInt(base + a);
        try t.expectEqual(want, run(p, @intCast(i), 9));
    };
}

test "jump tables: the editable builder gives the same bytes" {
    const C = @import("x86_64/compiler.zig");
    const bld = @import("x86_64/builder.zig");
    var s: Text = .{};
    defer s.out.deinit(t.allocator);
    for ([_][2]usize{ .{ 2, 0 }, .{ 9, 0 }, .{ 12, 30 } }) |x| {
        try table(&s, @intCast(x[0]), "", "v1", x[1]);
        var f = try ir.parse(t.allocator, s.out.items);
        defer f.deinit();
        var stream = CodeBuffer.init(t.allocator);
        defer stream.deinit();
        _ = try C.compile(t.allocator, &f, &stream, .{});
        for (0..2) |separate| {
            var b = bld.Builder.init(t.allocator);
            defer b.deinit();
            _ = try C.lower(t.allocator, &f, &b, .{});
            try b.runPasses(.{ bld.removeDeadCode, bld.removeJumpsToNext });
            var cb = CodeBuffer.init(t.allocator);
            defer cb.deinit();
            if (separate == 1) {
                try b.runPasses(.{bld.shortenBranches});
                try b.serialize(@import("x86_64/assembler.zig").Assembler.init(&cb));
            } else try bld.serializeShortened(&b, &cb);
            try cb.finalize();
            try t.expectEqualSlices(u8, stream.code(), cb.code());
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(t.allocator);
            try b.format(&out);
            try t.expect(std.mem.indexOf(u8, out.items, "movsxd r10, [r11 + r10*4]") != null);
            try t.expectEqual(x[0] - 1, std.mem.count(u8, out.items, " - table\n"));
        }
    }
}

test "jump tables: verify refuses bad tables, copies are their own" {
    const cases = [_]struct { anyerror, ir.Op }{
        .{ error.ArgCountMismatch, .{ .brtable = .{ .index = 0, .targets = &.{} } } },
        .{ error.BadBlock, .{ .brtable = .{ .index = 0, .targets = &.{ 1, 3 } } } },
        .{ error.BadVReg, .{ .brtable = .{ .index = 9, .targets = &.{ 1, 1 } } } },
        // Block 2 has a parameter.
        .{ error.ArgCountMismatch, .{ .brtable = .{ .index = 0, .targets = &.{ 1, 2, 1 } } } },
    };
    for (cases) |c| {
        var f = try ir.parse(t.allocator, "func f 1\nb0:\n  br a\na:\n  ret v0\nb(v2):\n  ret v2\n");
        defer f.deinit();
        try f.verify();
        f.blocks.items[0].ops.items[0] = c[1];
        try t.expectError(c[0], f.verify());
    }
    // The index is an integer.
    var g = try ir.parse(t.allocator, "func f 2 i64 f64 -> i64\nb0:\n  brtable v1 a a\na:\n  ret v0\n");
    defer g.deinit();
    try t.expectError(error.TypeMismatch, g.typeCheck(t.allocator));
    try t.expectError(error.TypeMismatch, g.verifyTypeCheck(t.allocator));
    try t.expectError(error.Syntax, ir.parse(t.allocator, "func f 1\nb0:\n  brtable v0\n"));

    var f = try ir.parse(t.allocator, "func f 1\nb0:\n  brtable v0 a b a\na:\n  ret v0\nb:\n  ret v0\n");
    defer f.deinit();
    try f.verify();
    try t.expect(f.needsObject());
}

test "jump tables: the compilers without them refuse the function" {
    var f = try ir.parse(t.allocator, "func f 1\nb0:\n  brtable v0 a b a\na:\n  ret v0\nb:\n  ret v0\n");
    defer f.deinit();
    inline for (.{ @import("x86/compiler.zig"), @import("riscv/compiler.zig") }) |C| {
        var cb = CodeBuffer.init(t.allocator);
        defer cb.deinit();
        try t.expectError(error.UnsupportedType, C.compile(t.allocator, &f, &cb, .{}));
    }
}

test "jump tables: allocation failures leak nothing" {
    if (!wide.native) return error.SkipZigTest;
    const Case = struct {
        fn run(gpa: std.mem.Allocator) !void {
            var f = try ir.parse(gpa, "func f 2\nb0:\n  brtable v1 a b a c\na:\n  ret v0\nb:\n  ret v1\nc:\n  v0 = add v0 v1\n  br b0\n");
            defer f.deinit();
            var cb = CodeBuffer.init(gpa);
            defer cb.deinit();
            _ = try wide.C.compile(gpa, &f, &cb, .{});
        }
    };
    try t.checkAllAllocationFailures(t.allocator, Case.run, .{});
}
