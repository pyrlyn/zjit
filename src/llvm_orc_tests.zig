//! Tests of the LLVM ORC host codegen backend (`zig build test-llvm-orc -Dllvm-prefix=PREFIX`).
//! Built with `codegen_backend = llvm_orc` as the `pyrlyn_jit` module (see build.zig): the host
//! compiler's `compile()` hands functions of the integer subset to LLVM, and everything else to
//! the native compiler. Results are checked against the reference interpreter.
const std = @import("std");
const builtin = @import("builtin");
const pj = @import("pyrlyn_jit");
const ir = pj.ir;
const t = std.testing;

const host = switch (builtin.cpu.arch) {
    .x86_64 => pj.x86_64_compiler,
    .aarch64 => pj.aarch64_compiler,
    else => void,
};
const can_run = host != void;

const Fn6 = *const fn (i64, i64, i64, i64, i64, i64) callconv(.c) i64;

/// Compiles `f` and checks that LLVM, not the native compiler, produced the code.
fn compileLlvm(f: *const ir.Func, cb: *pj.CodeBuffer) !void {
    _ = try host.compile(t.allocator, f, cb, .{});
    try t.expect(cb.foreign != null);
    try t.expectEqual(@as(usize, 0), cb.code().len);
}

fn call(fun: pj.JitRuntime.Function, args: []const i64) i64 {
    var a: [6]i64 = @splat(0);
    for (args, 0..) |v, i| a[i] = v;
    return fun.ptr(Fn6)(a[0], a[1], a[2], a[3], a[4], a[5]);
}

/// Compiles `f` with LLVM and compares with the interpreter on each argument list.
fn expectMatchesInterpreter(f: *const ir.Func, cases: []const []const i64) !void {
    var cb = pj.CodeBuffer.init(t.allocator);
    defer cb.deinit();
    try compileLlvm(f, &cb);
    const fun = try pj.JitRuntime.add(&cb);
    defer fun.release();
    for (cases) |args| {
        const want = try ir.interpret(f, args, 1 << 24);
        try t.expectEqual(want, call(fun, args));
    }
}

const interesting = [_]i64{ 0, 1, -1, 2, 7, -7, 31, 63, 64, 65, 255, 0x1234_5678_9abc_def0, std.math.maxInt(i64), std.math.minInt(i64) };

test "llvm-orc: fib matches the interpreter" {
    if (!can_run) return error.SkipZigTest;
    var f = try ir.parse(t.allocator, ir.fib_src);
    defer f.deinit();
    try t.expect(pj.llvm_host.supports(&f));
    try expectMatchesInterpreter(&f, &.{ &.{0}, &.{1}, &.{2}, &.{10}, &.{50}, &.{90} });
}

test "llvm-orc: every arithmetic op on edge values" {
    if (!can_run) return error.SkipZigTest;
    inline for (@typeInfo(ir.Arith).@"enum".field_names) |name| {
        const text = try std.fmt.allocPrint(t.allocator, "func f 2\ne:\n  v2 = {s} v0 v1\n  ret v2\n", .{name});
        defer t.allocator.free(text);
        var f = try ir.parse(t.allocator, text);
        defer f.deinit();
        var cb = pj.CodeBuffer.init(t.allocator);
        defer cb.deinit();
        try compileLlvm(&f, &cb);
        const fun = try pj.JitRuntime.add(&cb);
        defer fun.release();
        const is_div = comptime std.mem.eql(u8, name, "sdiv") or std.mem.eql(u8, name, "srem");
        for (interesting) |a| for (interesting) |b| {
            if (is_div and (b == 0 or (a == std.math.minInt(i64) and b == -1))) continue; // traps
            try t.expectEqual(try ir.interpret(&f, &.{ a, b }, 100), call(fun, &.{ a, b }));
        };
    }
}

test "llvm-orc: every condition, signed and unsigned" {
    if (!can_run) return error.SkipZigTest;
    inline for (@typeInfo(ir.CondCode).@"enum".field_names) |name| {
        const text = try std.fmt.allocPrint(t.allocator,
            \\func f 2
            \\e:
            \\  cbr {s} v0 v1 yes no
            \\yes:
            \\  v2 = const 111
            \\  ret v2
            \\no:
            \\  v3 = const 222
            \\  ret v3
            \\
        , .{name});
        defer t.allocator.free(text);
        var f = try ir.parse(t.allocator, text);
        defer f.deinit();
        var cb = pj.CodeBuffer.init(t.allocator);
        defer cb.deinit();
        try compileLlvm(&f, &cb);
        const fun = try pj.JitRuntime.add(&cb);
        defer fun.release();
        for (interesting) |a| for (interesting) |b| {
            try t.expectEqual(try ir.interpret(&f, &.{ a, b }, 100), call(fun, &.{ a, b }));
        };
    }
}

test "llvm-orc: a value that is undefined on one path reads as 0" {
    if (!can_run) return error.SkipZigTest;
    var f = try ir.parse(t.allocator,
        \\func f 2
        \\e:
        \\  v9 = const 7
        \\  cbr gt v0 v9 a j
        \\a:
        \\  v2 = const 5
        \\  br j
        \\j:
        \\  v3 = add v2 v0
        \\  ret v3
        \\
    );
    defer f.deinit();
    try expectMatchesInterpreter(&f, &.{ &.{ 1, 1000 }, &.{ 10, 1000 }, &.{ 7, 0 }, &.{ 8, 0 } });
}

test "llvm-orc: block parameters, swap and loop" {
    if (!can_run) return error.SkipZigTest;
    var swap = try ir.parse(t.allocator,
        \\func f 2
        \\e:
        \\  br s v1 v0
        \\s(v2 v3):
        \\  br b v3 v2
        \\b(v4 v5):
        \\  v6 = const 10
        \\  v7 = mul v4 v6
        \\  v8 = add v7 v5
        \\  ret v8
        \\
    );
    defer swap.deinit();
    try expectMatchesInterpreter(&swap, &.{ &.{ 1, 2 }, &.{ -3, 9 } });
    var loop = try ir.parse(t.allocator,
        \\func f 1
        \\e:
        \\  v1 = const 0
        \\  br loop v0 v1
        \\loop(v2 v3):
        \\  v4 = add v3 v2
        \\  v5 = const 1
        \\  v6 = sub v2 v5
        \\  cbr gt v6 v1 loop:v6:v4 done:v4
        \\done(v7):
        \\  ret v7
        \\
    );
    defer loop.deinit();
    try expectMatchesInterpreter(&loop, &.{ &.{1}, &.{2}, &.{100}, &.{1000} });
}

test "llvm-orc: loads and stores, also unaligned" {
    if (!can_run) return error.SkipZigTest;
    var f = try ir.parse(t.allocator,
        \\func f 3
        \\e:
        \\  store v2 8 v0
        \\  store v2 19 v1
        \\  v3 = load v2 8
        \\  v4 = load v2 19
        \\  v5 = load v2 0
        \\  v6 = add v3 v4
        \\  v7 = add v6 v5
        \\  ret v7
        \\
    );
    defer f.deinit();
    var cb = pj.CodeBuffer.init(t.allocator);
    defer cb.deinit();
    try compileLlvm(&f, &cb);
    const fun = try pj.JitRuntime.add(&cb);
    defer fun.release();
    var mem: [5]i64 = .{ 100, 0, 0, 0, 0 };
    const p: i64 = @bitCast(@intFromPtr(&mem));
    try t.expectEqual(@as(i64, 11 + 22 + 100), call(fun, &.{ 11, 22, p }));
    try t.expectEqual(@as(i64, 11), mem[1]);
    var bytes: [8]u8 = undefined;
    @memcpy(&bytes, std.mem.asBytes(&mem)[19..27]);
    try t.expectEqual(@as(i64, 22), std.mem.readInt(i64, &bytes, builtin.cpu.arch.endian()));
}

const Helper = struct {
    fn sum9(a: i64, b: i64, c: i64, d: i64, e: i64, f: i64, g: i64, h: i64, i: i64) callconv(.c) i64 {
        return a + 2 * b + 3 * c + 4 * d + 5 * e + 6 * f + 7 * g + 8 * h + 9 * i;
    }
    fn mul3(a: i64, b: i64, c: i64) callconv(.c) i64 {
        return a * b * c;
    }
};

test "llvm-orc: calls, stack arguments and values live across calls" {
    if (!can_run) return error.SkipZigTest;
    const text = try std.fmt.allocPrint(t.allocator,
        \\func f 8
        \\e:
        \\  v8 = call {d} v0 v1 v2 v3 v4 v5 v6 v7 v7
        \\  v9 = call {d} v0 v1 v2
        \\  v10 = add v8 v9
        \\  v11 = add v10 v0
        \\  ret v11
        \\
    , .{ @intFromPtr(&Helper.sum9), @intFromPtr(&Helper.mul3) });
    defer t.allocator.free(text);
    var f = try ir.parse(t.allocator, text);
    defer f.deinit();
    var cb = pj.CodeBuffer.init(t.allocator);
    defer cb.deinit();
    try compileLlvm(&f, &cb);
    const fun = try pj.JitRuntime.add(&cb);
    defer fun.release();
    const p = [_]i64{ 1, 20, 300, 4000, 50000, 600000, 7000000, 80000000 };
    const want = Helper.sum9(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[7]) + Helper.mul3(p[0], p[1], p[2]) + p[0];
    const F8 = *const fn (i64, i64, i64, i64, i64, i64, i64, i64) callconv(.c) i64;
    try t.expectEqual(want, fun.ptr(F8)(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]));
}

test "llvm-orc: unsupported functions and opt-outs use the native compiler" {
    if (!can_run) return error.SkipZigTest;
    var fl = try ir.parse(t.allocator,
        \\func f 1
        \\e:
        \\  v1 = cvt.f64.i64 v0
        \\  v2 = fconst.f64 2.5
        \\  v3 = mul.f64 v1 v2
        \\  v4 = cvt.i64.f64 v3
        \\  ret v4
        \\
    );
    defer fl.deinit();
    try t.expect(!pj.llvm_host.supports(&fl));
    {
        var cb = pj.CodeBuffer.init(t.allocator);
        defer cb.deinit();
        _ = try host.compile(t.allocator, &fl, &cb, .{});
        try t.expect(cb.foreign == null and cb.code().len > 0);
        const fun = try pj.JitRuntime.add(&cb);
        defer fun.release();
        try t.expectEqual(@as(i64, 25), call(fun, &.{10}));
    }
    var f = try ir.parse(t.allocator, ir.fib_src);
    defer f.deinit();
    var cb = pj.CodeBuffer.init(t.allocator);
    defer cb.deinit();
    _ = try host.compile(t.allocator, &f, &cb, .{ .llvm = false });
    try t.expect(cb.foreign == null and cb.code().len > 0);
    // A function that does not verify is rejected by the native compiler, with its error.
    var bad = try ir.parse(t.allocator, "func f 1\ne:\n  v1 = add v0 v0\n");
    defer bad.deinit();
    cb.reset();
    try t.expect(!pj.llvm_host.supports(&bad));
    try t.expectError(error.MissingTerminator, host.compile(t.allocator, &bad, &cb, .{}));
}

test "llvm-orc: foreign code cannot be copied into byte-level runtimes" {
    if (!can_run) return error.SkipZigTest;
    var f = try ir.parse(t.allocator, ir.fib_src);
    defer f.deinit();
    var cb = pj.CodeBuffer.init(t.allocator);
    defer cb.deinit();
    try compileLlvm(&f, &cb);
    if (pj.JitRuntime.dual_mapping_supported) try t.expectError(error.ForeignCode, pj.JitRuntime.addDual(&cb));
    var pool = pj.JitPool.Pool.init(t.allocator, .{});
    defer pool.deinit();
    try t.expectError(error.ForeignCode, pool.add(&cb));
}

test "llvm-orc: a function outlives its buffer, and shares code with copies" {
    if (!can_run) return error.SkipZigTest;
    var f = try ir.parse(t.allocator, ir.fib_src);
    defer f.deinit();
    var cb = pj.CodeBuffer.init(t.allocator);
    try compileLlvm(&f, &cb);
    const a = try pj.JitRuntime.add(&cb);
    const b = try pj.JitRuntime.add(&cb);
    try t.expectEqual(a.entry(), b.entry());
    cb.deinit();
    a.release();
    try t.expectEqual(@as(i64, 55), call(b, &.{10}));
    b.release();
}

test "llvm-orc: many functions are compiled, run and released" {
    if (!can_run) return error.SkipZigTest;
    var live: [8]?pj.JitRuntime.Function = @splat(null);
    defer for (live) |l| if (l) |fun| fun.release();
    for (0..64) |i| {
        const text = try std.fmt.allocPrint(t.allocator, "func f 1\ne:\n  v1 = const {d}\n  v2 = add v0 v1\n  ret v2\n", .{i});
        defer t.allocator.free(text);
        var f = try ir.parse(t.allocator, text);
        defer f.deinit();
        var cb = pj.CodeBuffer.init(t.allocator);
        defer cb.deinit();
        try compileLlvm(&f, &cb);
        const slot = &live[i % live.len];
        if (slot.*) |old| old.release();
        slot.* = try pj.JitRuntime.add(&cb);
        try t.expectEqual(@as(i64, 1000) + @as(i64, @intCast(i)), call(slot.*.?, &.{1000}));
    }
    for (live, 0..) |l, k| try t.expectEqual(@as(i64, 1000) + @as(i64, @intCast(56 + k)), call(l.?, &.{1000}));
}

fn worker(seed: i64, failed: *std.atomic.Value(bool)) void {
    workerChecked(seed) catch failed.store(true, .release);
}

fn workerChecked(seed: i64) !void {
    var f = try ir.parse(std.heap.c_allocator, ir.fib_src);
    defer f.deinit();
    for (0..12) |round| {
        var cb = pj.CodeBuffer.init(std.heap.c_allocator);
        defer cb.deinit();
        _ = try host.compile(std.heap.c_allocator, &f, &cb, .{});
        const fun = try pj.JitRuntime.add(&cb);
        defer fun.release();
        const n: i64 = seed + @as(i64, @intCast(round));
        if (call(fun, &.{n}) != try ir.interpret(&f, &.{n}, 1 << 20)) return error.WrongResult;
    }
}

test "llvm-orc: concurrent compiles" {
    if (!can_run) return error.SkipZigTest;
    var failed = std.atomic.Value(bool).init(false);
    var threads: [4]std.Thread = undefined;
    var started: usize = 0;
    errdefer for (threads[0..started]) |th| th.join();
    for (&threads, 0..) |*th, i| {
        th.* = try std.Thread.spawn(.{}, worker, .{ @as(i64, @intCast(i * 10)), &failed });
        started += 1;
    }
    for (threads) |th| th.join();
    started = 0;
    try t.expect(!failed.load(.acquire));
}

test "llvm-orc: the tiered engine runs LLVM-compiled code" {
    if (!can_run) return error.SkipZigTest;
    var f = try ir.parse(t.allocator,
        \\func squares 1
        \\e:
        \\  v1 = const 0
        \\  v2 = const 0
        \\  v3 = const 1
        \\  br h
        \\h:
        \\  cbr lt v2 v0 body done
        \\body:
        \\  v4 = mul v2 v2
        \\  v1 = add v1 v4
        \\  v2 = add v2 v3
        \\  br h
        \\done:
        \\  ret v1
        \\
    );
    defer f.deinit();
    const e = try pj.engine.Engine.create(t.allocator, .{ .hot_calls = 5 });
    defer e.destroy();
    const id = try e.add(&f);
    const fun = e.ptr(id, *const fn (i64) callconv(.c) i64);
    for (0..20) |k| {
        const n: i64 = @as(i64, @intCast(k)) * 7 - 3;
        try t.expectEqual(try ir.interpret(&f, &.{n}, 1 << 20), fun(n));
    }
    try t.expectEqual(pj.engine.Tier.optimized, e.tier(id));
    try t.expectEqual(@as(u32, 0), e.stats().failed);
}

test "llvm-orc: frame slots and narrow loads/stores match the interpreter" {
    if (!can_run) return error.SkipZigTest;
    // Slot 1 sits 16 bytes above slot 0 (~ir.slotOffsets~), as in the interpreter: v16 checks it.
    var f = try ir.parse(t.allocator,
        \\func narrow 1
        \\slot 16 8
        \\slot 4 4
        \\e:
        \\  v1 = slot 0
        \\  v2 = slot 1
        \\  store.i8 v1 0 v0
        \\  store.i16 v1 2 v0
        \\  store.i32 v1 4 v0
        \\  store v1 8 v0
        \\  store.i32 v2 0 v0
        \\  v3 = load.u8 v1 0
        \\  v4 = load.s8 v1 0
        \\  v5 = load.u16 v1 2
        \\  v6 = load.s16 v1 2
        \\  v7 = load.u32 v1 4
        \\  v8 = load.s32 v2 0
        \\  v9 = load v1 8
        \\  v10 = add v3 v4
        \\  v11 = add v10 v5
        \\  v12 = add v11 v6
        \\  v13 = xor v12 v7
        \\  v14 = add v13 v8
        \\  v15 = sub v14 v9
        \\  v16 = sub v2 v1
        \\  v17 = add v15 v16
        \\  ret v17
        \\
    );
    defer f.deinit();
    try t.expect(pj.llvm_host.supports(&f));
    var cases: [interesting.len + 4][]const i64 = undefined;
    const all = interesting ++ [_]i64{ 0x7F, 0x80, 0xFFFF, -0x8000 };
    for (&all, &cases) |*x, *c| c.* = x[0..1];
    try expectMatchesInterpreter(&f, &cases);
}

test "llvm-orc: an access that may fault stays with the native compiler, which says where it is" {
    if (!can_run) return error.SkipZigTest;
    var f = try ir.parse(t.allocator, "func f 1\ne:\n  v1 = load v0 0 site 3\n  store v0 8 v1 site 4\n  ret v1\n");
    defer f.deinit();
    try t.expect(!pj.llvm_host.supports(&f));
}

test "llvm-orc: volatile accesses are neither merged nor dropped" {
    if (!can_run) return error.SkipZigTest;
    var f = try ir.parse(t.allocator,
        \\func vol 2
        \\e:
        \\  store v0 0 v1 volatile
        \\  v2 = load v0 0 volatile
        \\  v3 = load v0 0 volatile
        \\  v4 = load v0 8 volatile
        \\  store v0 16 v2 volatile
        \\  store v0 16 v3 volatile
        \\  v5 = add v2 v3
        \\  ret v5
        \\
    );
    defer f.deinit();
    try t.expect(pj.llvm_host.supports(&f));
    var cb = pj.CodeBuffer.init(t.allocator);
    defer cb.deinit();
    try compileLlvm(&f, &cb);
    const fun = try pj.JitRuntime.add(&cb);
    defer fun.release();
    var mem = [3]i64{ 0, 5, 0 };
    try t.expectEqual(@as(i64, 84), fun.ptr(*const fn (*[3]i64, i64) callconv(.c) i64)(&mem, 42));
    try t.expectEqualSlices(i64, &.{ 42, 5, 42 }, &mem);
}
