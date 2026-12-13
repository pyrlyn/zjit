//! Compile / load / first-call benchmark of the host IR compiler (`zig build bench-lljit`), built with the
//! backend chosen by `-Dcodegen-backend`. Integer-subset workloads only, so the llvm_orc backend takes all of
//! them (checked: `backend` column). Report only: one process prints, per workload, the median over
//! `PJIT_BENCH_ITERS` iterations (default 30) of: compile, load (JitRuntime.add), first call, and the steady
//! per-call time of the generated code. The first workload is preceded by the process-cold compile
//! (includes the one-time LLJIT creation for llvm_orc).
const std = @import("std");
const builtin = @import("builtin");
const pj = @import("pyrlyn_jit");
const ir = pj.ir;

extern "c" fn clock_gettime_nsec_np(clock: c_int) u64;
fn now() u64 {
    return clock_gettime_nsec_np(4);
}

const host = switch (builtin.cpu.arch) {
    .x86_64 => pj.x86_64_compiler,
    .aarch64 => pj.aarch64_compiler,
    else => @compileError("host compiler needed"),
};
const Fn2 = *const fn (i64, i64) callconv(.c) i64;
const gpa = std.heap.c_allocator;

fn genStraight(n: usize) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.print(gpa, "func f 2\ne:\n", .{});
    const ops = [_][]const u8{ "add", "mul", "xor", "sub", "and", "or" };
    var i: usize = 0;
    while (i < n) : (i += 1) {
        try out.print(gpa, "  v{d} = {s} v{d} v{d}\n", .{ i + 2, ops[i % ops.len], i + 1, i });
    }
    try out.print(gpa, "  ret v{d}\n", .{n + 1});
    return out.toOwnedSlice(gpa);
}

fn median(v: []u64) u64 {
    std.mem.sort(u64, v, {}, std.sort.asc(u64));
    return v[v.len / 2];
}

fn envInt(name: [:0]const u8, default: usize) usize {
    const v = std.c.getenv(name) orelse return default;
    return std.fmt.parseInt(usize, std.mem.span(v), 10) catch default;
}

pub fn main() !void {
    const iters = envInt("PJIT_BENCH_ITERS", 30);
    const names = [_][]const u8{ "fib", "straight_200", "straight_2000", "straight_20000" };
    const small = ir.fib_src;
    const srcs = [_][]const u8{ small, try genStraight(200), try genStraight(2000), try genStraight(20000) };
    std.debug.print("backend={s}\n", .{if (pj.llvm_host.enabled) "llvm_orc" else "native"});
    std.debug.print("{s:<16} {s:<8} {s:>12} {s:>10} {s:>12} {s:>14} {s:>12}\n", .{ "workload", "backend", "compile us", "load us", "1st call us", "compile+load+1st", "steady ns" });
    var cold_done = false;
    for (names, srcs) |name, src| {
        var f = try ir.parse(gpa, src);
        defer f.deinit();
        if (!cold_done) {
            cold_done = true;
            var cb = pj.CodeBuffer.init(gpa);
            defer cb.deinit();
            const t0 = now();
            _ = try host.compile(gpa, &f, &cb, .{});
            const fun = try pj.JitRuntime.add(&cb);
            defer fun.release();
            const r = fun.ptr(Fn2)(10, 3);
            std.mem.doNotOptimizeAway(r);
            std.debug.print("cold first compile+load+call (fib, process start): {d:.1} us\n", .{@as(f64, @floatFromInt(now() - t0)) / 1000});
        }
        const comp = try gpa.alloc(u64, iters);
        const load = try gpa.alloc(u64, iters);
        const first = try gpa.alloc(u64, iters);
        const tot = try gpa.alloc(u64, iters);
        var steady: u64 = 0;
        var backend: []const u8 = "native";
        for (0..iters) |i| {
            var cb = pj.CodeBuffer.init(gpa);
            defer cb.deinit();
            const t0 = now();
            _ = try host.compile(gpa, &f, &cb, .{});
            const t1 = now();
            const fun = try pj.JitRuntime.add(&cb);
            defer fun.release();
            const t2 = now();
            const arg: i64 = if (std.mem.eql(u8, name, "fib")) 20 else 7;
            const r = fun.ptr(Fn2)(arg, 3);
            const t3 = now();
            const want = try ir.interpret(&f, &.{ arg, 3 }, 1 << 28);
            if (r != want) return error.WrongResult;
            if (cb.foreign != null) backend = "llvm_orc";
            comp[i] = t1 - t0;
            load[i] = t2 - t1;
            first[i] = t3 - t2;
            tot[i] = t3 - t0;
            if (i == iters - 1) {
                const reps: u64 = if (std.mem.eql(u8, name, "fib")) 2000 else 20000 / (@as(u64, @intCast(src.len)) / 200 + 1) + 1;
                const s0 = now();
                var k: u64 = 0;
                while (k < reps) : (k += 1) std.mem.doNotOptimizeAway(fun.ptr(Fn2)(arg, @intCast(k & 7)));
                steady = (now() - s0) / reps;
            }
        }
        std.debug.print("{s:<16} {s:<8} {d:>12.1} {d:>10.1} {d:>12.1} {d:>14.1} {d:>12}\n", .{
            name,                                          backend,
            @as(f64, @floatFromInt(median(comp))) / 1000,  @as(f64, @floatFromInt(median(load))) / 1000,
            @as(f64, @floatFromInt(median(first))) / 1000, @as(f64, @floatFromInt(median(tot))) / 1000,
            steady,
        });
    }
}
