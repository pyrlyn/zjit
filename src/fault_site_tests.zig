//! Accesses that may fault (`site` of `load`, `store`, `loadx` and `storex`): every access of a program goes to a
//! protected page of its own, and the signal handler makes that page accessible and lets the instruction run again.
//! The instructions that faulted must be the ones `CodeBuffer.sites` names, in the order of the program, and the
//! program must still compute what `ir.interpret` computes.
const std = @import("std");
const builtin = @import("builtin");
const ir = @import("core/ir.zig");
const CodeBuffer = @import("core/code_buffer.zig").CodeBuffer;
const JitRuntime = @import("core/jit_runtime.zig");
const opts = @import("pyrlyn_jit_options");
const posix = std.posix;
const t = std.testing;

const posix_like = builtin.os.tag == .linux or builtin.os.tag.isDarwin();
const compiler = switch (builtin.cpu.arch) {
    .x86_64 => if (opts.x86_64 and posix_like) @import("x86_64/compiler.zig") else void,
    .aarch64 => if (opts.aarch64 and posix_like) @import("aarch64/compiler.zig") else void,
    else => void,
};
const native = compiler != void;

extern "c" fn mprotect(addr: [*]u8, len: usize, prot: c_int) c_int;

/// What the handler sees and records. One program runs at a time.
const watch = struct {
    const Fault = struct { page: usize, pc: usize };
    var region: []align(std.heap.page_size_min) u8 = &.{};
    var faults: [64]Fault = undefined;
    var len: usize = 0;

    fn handle(sig: posix.SIG, info: *const posix.siginfo_t, ctx: ?*anyopaque) callconv(.c) void {
        const addr: usize = if (comptime builtin.os.tag == .linux) @intFromPtr(info.fields.sigfault.addr) else @intFromPtr(info.addr);
        const at = addr -% @intFromPtr(region.ptr);
        if (at >= region.len or len == faults.len) {
            // Not a fault of the test: the default action.
            posix.sigaction(sig, &.{ .handler = .{ .handler = posix.SIG.DFL }, .mask = posix.sigemptyset(), .flags = 0 }, null);
            return;
        }
        const size = std.heap.pageSize();
        const cpu = std.debug.cpu_context.fromPosixSignalContext(ctx).?;
        faults[len] = .{ .page = at / size, .pc = cpu.getPc() };
        len += 1;
        if (mprotect(region.ptr + at / size * size, size, 3) != 0) std.process.abort();
    }
    fn start(mem: []align(std.heap.page_size_min) u8) !void {
        if (mprotect(mem.ptr, mem.len, 0) != 0) return error.ProtectFailed;
        region = mem;
        len = 0;
    }
};

const Region = struct {
    mem: []align(std.heap.page_size_min) u8,
    fn init(pages: usize) !Region {
        return .{ .mem = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), pages * std.heap.pageSize()) };
    }
    fn deinit(r: Region) void {
        _ = mprotect(r.mem.ptr, r.mem.len, 3);
        std.heap.page_allocator.free(r.mem);
    }
    fn fill(r: Region, seed: u64) !void {
        if (mprotect(r.mem.ptr, r.mem.len, 3) != 0) return error.ProtectFailed;
        var rng = std.Random.DefaultPrng.init(seed);
        // Small values: a float made of them is no NaN.
        for (r.mem) |*b| b.* = rng.random().uintLessThan(u8, 0x70);
    }
    fn expectSame(a: Region, b: Region) !void {
        for ([2]Region{ a, b }) |r| if (mprotect(r.mem.ptr, r.mem.len, 3) != 0) return error.ProtectFailed;
        try t.expectEqualSlices(u8, a.mem, b.mem);
    }
};

const Out = [40]u64;

/// Runs `src` (`v0` = 40 words, `v1` = the protected pages, `v2` = 24) in the interpreter and as machine code.
/// Access `n` must be to page `n - 1`.
fn check(src: []const u8, pages: usize) !usize {
    var f = try ir.parse(t.allocator, src);
    defer f.deinit();
    try f.verify();
    try t.expect(f.needsObject());
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(t.allocator);
    try f.print(t.allocator, &text);
    try t.expectEqualStrings(src, text.items);

    const old = install();
    defer restore(old);
    const want = try Region.init(pages);
    defer want.deinit();
    const got = try Region.init(pages);
    defer got.deinit();
    try want.fill(7);
    try got.fill(7);
    var out_want: Out = @splat(0);
    var out_got: Out = @splat(0);

    try watch.start(want.mem);
    const result = try ir.interpret(&f, &.{ @bitCast(@intFromPtr(&out_want)), @bitCast(@intFromPtr(want.mem.ptr)), 24 }, 10_000);
    var order: [64]usize = undefined;
    const n = watch.len;
    for (watch.faults[0..n], order[0..n]) |x, *o| o.* = x.page;

    var cb = CodeBuffer.init(t.allocator);
    defer cb.deinit();
    // A function before it: the offsets are those of the buffer.
    var before = try ir.parse(t.allocator, "func b 1\ne:\n  v1 = load v0 0 site 99\n  ret v1\n");
    defer before.deinit();
    _ = try compiler.compile(t.allocator, &before, &cb, .{});
    const start = cb.offset();
    _ = try compiler.compile(t.allocator, &f, &cb, .{});
    try t.expectEqual(@as(u32, 99), cb.sites.items[0].site);
    const code = try JitRuntime.add(&cb);
    defer code.release();
    const base = @intFromPtr(code.ptr(*const u8));
    const run: *const fn (*Out, [*]u8, i64) callconv(.c) i64 = @ptrFromInt(base + start);
    try watch.start(got.mem);
    try t.expectEqual(result, run(&out_got, got.mem.ptr, 24));
    try t.expectEqualSlices(u64, &out_want, &out_got);
    try t.expectEqual(n, watch.len);
    for (watch.faults[0..n], order[0..n]) |x, page| {
        try t.expectEqual(page, x.page);
        for (cb.sites.items[1..]) |s| {
            if (s.at == x.pc - base) break try t.expectEqual(page + 1, s.site);
        } else return error.NoSite;
    }
    try want.expectSame(got);
    return n;
}

const Handlers = [2]posix.Sigaction;
const signals = [2]posix.SIG{ .SEGV, .BUS };
fn install() Handlers {
    var old: Handlers = undefined;
    for (signals, &old) |s, *o| posix.sigaction(s, &.{
        .handler = .{ .sigaction = watch.handle },
        .mask = posix.sigemptyset(),
        .flags = posix.SA.SIGINFO,
    }, o);
    return old;
}
fn restore(old: Handlers) void {
    for (signals, &old) |s, *o| posix.sigaction(s, o, null);
}

const loads = [_][]const u8{ "", ".u8", ".s8", ".u16", ".s16", ".u32", ".s32", ".f32", ".f64", ".v2i64" };
const stores = [_][]const u8{ "", ".i8", ".i16", ".i32", ".f32", ".f64", ".v2i64" };

test "fault sites: every kind of access, alone" {
    if (!native) return error.SkipZigTest;
    var buf: [512]u8 = undefined;
    const size: i64 = @intCast(std.heap.pageSize());
    // Offsets that fit and do not fit an instruction, and an index in a register, constant and spilled.
    for ([_]i64{ 0, 40, 41, size - 16 }) |at| for ([_]bool{ false, true }) |indexed| {
        const idx = if (indexed) "x" else "";
        const reg = if (indexed) " v2" else "";
        for (loads) |ty| {
            const save = if (ty.len != 0 and (ty[1] == 'f' or ty[1] == 'v')) ty else "";
            const src = try std.fmt.bufPrint(&buf, "func f 3\ne:\n  v3 = load{s}{s} v1{s} {d} site 1\n  store{s} v0 0 v3\n  ret v2\n", .{ idx, ty, reg, at - @as(i64, if (indexed) 24 else 0), save });
            try t.expectEqual(@as(usize, 1), try check(src, 1));
        }
        // The value is one from memory, a small and a large constant.
        for (stores) |ty| for ([_][]const u8{ "load", "const 5", "const 81985529216486895" }) |value| {
            const other = ty.len != 0 and (ty[1] == 'f' or ty[1] == 'v');
            const load = std.mem.eql(u8, value, "load");
            if (other and !load) continue;
            const from = if (load) try std.fmt.allocPrint(t.allocator, "load{s} v0 16", .{if (other) ty else ""}) else try t.allocator.dupe(u8, value);
            defer t.allocator.free(from);
            const src = try std.fmt.bufPrint(&buf, "func f 3\ne:\n  v3 = {s}\n  store{s}{s} v1{s} {d} v3 site 1\n  ret v2\n", .{ from, idx, ty, reg, at - @as(i64, if (indexed) 24 else 0) });
            try t.expectEqual(@as(usize, 1), try check(src, 1));
        };
    };
}

test "fault sites: a load that the next op does" {
    if (!native) return error.SkipZigTest;
    const size: i64 = @intCast(std.heap.pageSize());
    var src: std.ArrayList(u8) = .empty;
    defer src.deinit(t.allocator);
    try src.appendSlice(t.allocator, "func f 3\nb0:\n  v3 = const 5\n  v4 = load.f64 v0 0\n  v5 = const 0\n");
    var site: u32 = 0;
    const p = struct {
        fn load(s: *std.ArrayList(u8), v: u32, ty: []const u8, n: *u32, page: i64) !void {
            n.* += 1;
            const indexed = n.* % 2 == 0;
            try s.print(t.allocator, "  v{d} = load{s}{s} v1{s} {d} site {d}\n", .{ v, if (indexed) "x" else "", ty, if (indexed) " v2" else "", (n.* - 1) * page + 8 - @as(i64, if (indexed) 24 else 0), n.* });
        }
    };
    var v: u32 = 10;
    for ([_][2][]const u8{ .{ "add", "" }, .{ "sub", "" }, .{ "mul", "" }, .{ "and", ".u32" }, .{ "or", "" }, .{ "xor", "" }, .{ "add32", ".u32" }, .{ "sub32", ".s32" }, .{ "mul32", ".u32" } }) |c| {
        try p.load(&src, v, c[1], &site, size);
        try src.print(t.allocator, "  v{d} = {s} v2 v{d}\n  v5 = add v5 v{d}\n", .{ v + 1, c[0], v, v + 1 });
        v += 2;
    }
    for ([_][]const u8{ "add", "sub", "mul", "div" }) |op| {
        try p.load(&src, v, ".f64", &site, size);
        try src.print(t.allocator, "  v4 = {s}.f64 v4 v{d}\n", .{ op, v });
        v += 1;
    }
    try p.load(&src, v, ".f64", &site, size);
    try src.print(t.allocator, "  v{d} = fcmp.f64 gt v4 v{d}\n  v5 = sel v{d} v5 v3\n", .{ v + 1, v, v + 1 });
    v += 2;
    // Compares with a constant in memory and with a register.
    for ([_][]const u8{ "", ".u8", ".s8", ".u16", ".s16", ".u32", ".s32" }, 0..) |ty, i| {
        try p.load(&src, v, ty, &site, size);
        try src.print(t.allocator, "  v{d} = cmp gt v{d} v3\n  v5 = add v5 v{d}\n", .{ v + 1, v, v + 1 });
        v += 2;
        try p.load(&src, v, if (i % 2 == 0) "" else ".u32", &site, size);
        try src.print(t.allocator, "  cbr{s} lt v2 v{d} s{d} b{d}\ns{d}:\n  v5 = add v5 v3\n  br b{d}\nb{d}:\n", .{ if (i % 2 == 0) "" else "32", v, i, i + 1, i, i + 1, i + 1 });
        v += 1;
    }
    try src.appendSlice(t.allocator, "  store.f64 v0 0 v4\n  ret v5\n");
    try t.expectEqual(@as(usize, site), try check(src.items, site));
}

test "fault sites: random programs with spills and branches, a dead load, two stores of one value" {
    if (!native) return error.SkipZigTest;
    const size: i64 = @intCast(std.heap.pageSize());
    var src: std.ArrayList(u8) = .empty;
    defer src.deinit(t.allocator);
    var total: usize = 0;
    for (0..60) |seed| {
        var rng = std.Random.DefaultPrng.init(seed);
        const r = rng.random();
        src.clearRetainingCapacity();
        const p = struct {
            fn line(s: *std.ArrayList(u8), comptime fmt: []const u8, args: anytype) !void {
                try s.print(t.allocator, fmt ++ "\n", args);
            }
        }.line;
        const blocks = 1 + r.uintLessThan(usize, 5);
        const each = 40 / blocks;
        // Values of the three register classes, live until the end.
        const ints = 3 + r.uintLessThan(u32, 24);
        const floats = 1 + r.uintLessThan(u32, 24);
        const vecs = 1 + r.uintLessThan(u32, 3);
        try p(&src, "func f 3\nb0:", .{});
        for (0..ints) |i| try p(&src, "  v{d} = const {d}", .{ 3 + i, i * 7 });
        for (0..floats) |i| try p(&src, "  v{d} = load.f64 v0 0", .{40 + i});
        for (0..vecs) |i| try p(&src, "  v{d} = load.v2i64 v0 0", .{70 + i});
        var site: usize = 0;
        for (0..blocks) |b| {
            if (b != 0) try p(&src, "b{d}:", .{b});
            for (0..each) |_| {
                const i = 3 + r.uintLessThan(u32, ints);
                const j = 3 + r.uintLessThan(u32, ints);
                const v, const kind: []const u8 = switch (r.uintLessThan(u32, 4)) {
                    0 => .{ 40 + r.uintLessThan(u32, floats), ".f64" },
                    1 => .{ 70 + r.uintLessThan(u32, vecs), ".v2i64" },
                    else => .{ i, "" },
                };
                const at = @as(i64, @intCast(site)) * size + r.intRangeLessThan(i64, 0, size - 16);
                site += 1;
                const indexed = r.boolean();
                const idx = if (indexed) "x" else "";
                const reg = if (indexed) " v2" else "";
                const disp = at - @as(i64, if (indexed) 24 else 0);
                if (r.boolean()) {
                    const ty = if (kind.len != 0) kind else loads[r.uintLessThan(usize, 7)];
                    try p(&src, "  v{d} = load{s}{s} v1{s} {d} site {d}", .{ v, idx, ty, reg, disp, site });
                } else {
                    const ty = if (kind.len != 0) kind else stores[r.uintLessThan(usize, 4)];
                    try p(&src, "  store{s}{s} v1{s} {d} v{d} site {d}", .{ idx, ty, reg, disp, v, site });
                }
                if (r.boolean()) try p(&src, "  v{d} = add v{d} v{d}", .{ j, i, j });
            }
            // Skips a block at times, so the code is moved for branches of both lengths.
            if (b + 2 < blocks) try p(&src, "  cbr ult v{d} v{d} b{d} b{d}", .{ 3 + r.uintLessThan(u32, ints), 3 + r.uintLessThan(u32, ints), b + 1, b + 2 }) else if (b + 1 < blocks) try p(&src, "  br b{d}", .{b + 1});
        }
        var sum: u32 = 3;
        for (1..ints) |i| {
            try p(&src, "  v{d} = add v{d} v{d}", .{ 80 + i, sum, 3 + i });
            sum = @intCast(80 + i);
        }
        for (0..floats) |i| try p(&src, "  store.f64 v0 {d} v{d}", .{ i * 8, 40 + i });
        for (0..vecs) |i| try p(&src, "  store.v2i64 v0 {d} v{d}", .{ 256 + i * 16, 70 + i });
        try p(&src, "  ret v{d}", .{sum});
        total += check(src.items, site) catch |e| {
            std.debug.print("seed {d}:\n{s}", .{ seed, src.items });
            return e;
        };
    }
    try t.expect(total > 1500);
    // Never merged, forwarded or dropped, also by the optimizer.
    try t.expectEqual(@as(usize, 3), try check(try std.fmt.bufPrint(&line_buf,
        \\func f 3
        \\e:
        \\  v3 = load v1 0 site 1
        \\  v4 = load v1 {d} site 2
        \\  store v1 {d} v2 site 3
        \\  ret v4
        \\
    , .{ size, 2 * size }), 3));
}
var line_buf: [256]u8 = undefined;

test "fault sites: text errors, `lower` and `reset`" {
    for ([_][]const u8{ "site 0", "site", "site 1 site 2", "site 1 volatile" }) |bad| {
        var buf: [96]u8 = undefined;
        try t.expectError(error.Syntax, ir.parse(t.allocator, try std.fmt.bufPrint(&buf, "func f 1\ne:\n  v1 = load v0 0 {s}\n  ret v1\n", .{bad})));
    }
    try t.expectError(error.Overflow, ir.parse(t.allocator, "func f 1\ne:\n  v1 = load v0 0 site -1\n  ret v1\n"));
    var both = try ir.parse(t.allocator, "func f 1\ne:\n  v1 = load v0 0 volatile site 4294967295\n  ret v1\n");
    defer both.deinit();
    const x = both.blocks.items[0].ops.items[0].load;
    try t.expect(x.@"volatile" and x.site == std.math.maxInt(u32));
    if (!native) return;
    var cb = CodeBuffer.init(t.allocator);
    defer cb.deinit();
    _ = try compiler.compile(t.allocator, &both, &cb, .{});
    try t.expectEqual(@as(usize, 1), cb.sites.items.len);
    cb.reset();
    try t.expectEqual(@as(usize, 0), cb.sites.items.len);
    if (builtin.cpu.arch == .x86_64) {
        // A list of nodes has no offsets.
        var b = @import("x86_64/builder.zig").Builder.init(t.allocator);
        defer b.deinit();
        try t.expectError(error.UnsupportedType, compiler.lower(t.allocator, &both, &b, .{}));
    }
}
