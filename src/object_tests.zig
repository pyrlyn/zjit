//! Object-code IR on the x86-64 and AArch64 Compilers: typed (float) signatures and calls,
//! frame slots and narrow memory executed on the host JIT, and whole functions compiled into
//! ELF and Mach-O objects (`core/object.zig`) for every supported target. Linking and running
//! the objects is `zig build test-objects`.
const std = @import("std");
const builtin = @import("builtin");
const ir = @import("core/ir.zig");
const object = @import("core/object.zig");
const CodeBuffer = @import("core/code_buffer.zig").CodeBuffer;
const JitRuntime = @import("core/jit_runtime.zig");
const opts = @import("pyrlyn_jit_options");
const t = std.testing;

const host_compiler = switch (builtin.cpu.arch) {
    .x86_64 => if (opts.x86_64 and builtin.os.tag != .windows) @import("x86_64/compiler.zig") else void,
    .aarch64 => if (opts.aarch64) @import("aarch64/compiler.zig") else void,
    else => void,
};
const can_run = host_compiler != void;

fn jit(f: *const ir.Func, cb: *CodeBuffer) !JitRuntime.Function {
    _ = try host_compiler.compile(t.allocator, f, cb, .{});
    return JitRuntime.add(cb);
}

test "object ir: float parameters, float result, mixed GP/FP argument registers" {
    if (!can_run) return error.SkipZigTest;
    var f = try ir.parse(t.allocator,
        \\func mix 4 f64 i64 f32 i64 -> f64
        \\e:
        \\  v4 = cvt.f64.i64 v1
        \\  v5 = add.f64 v0 v4
        \\  v6 = cvt.f64.f32 v2
        \\  v7 = mul.f64 v5 v6
        \\  v8 = cvt.f64.i64 v3
        \\  v9 = sub.f64 v7 v8
        \\  ret v9
    );
    defer f.deinit();
    var cb = CodeBuffer.init(t.allocator);
    defer cb.deinit();
    const fun = try jit(&f, &cb);
    defer fun.release();
    const p = fun.ptr(*const fn (f64, i64, f32, i64) callconv(.c) f64);
    try t.expectEqual(@as(f64, (1.5 + 2.0) * 4.0 - 3.0), p(1.5, 2, 4.0, 3));
    try t.expectEqual(@as(f64, (-0.25 + -8.0) * 0.5 - 100.0), p(-0.25, -8, 0.5, 100));
}

test "object ir: frame slots and narrow loads/stores match the interpreter" {
    if (!can_run) return error.SkipZigTest;
    const src =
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
    ;
    var f = try ir.parse(t.allocator, src);
    defer f.deinit();
    var cb = CodeBuffer.init(t.allocator);
    defer cb.deinit();
    const fun = try jit(&f, &cb);
    defer fun.release();
    const p = fun.ptr(*const fn (i64) callconv(.c) i64);
    for ([_]i64{ 0, 1, -1, -2, 0x7F, 0x80, 0xFFFF, -0x8000, 0x1234_5678_9ABC_DEF0, std.math.minInt(i64) }) |x| {
        try t.expectEqual(try ir.interpret(&f, &.{x}, 1 << 10), p(x));
    }
}

fn callee(a: f64, n: i64, b: f32, m: i64) callconv(.c) f64 {
    return a * @as(f64, @floatFromInt(n)) + @as(f64, b) - @as(f64, @floatFromInt(m));
}
fn icallee(a: i64, x: f64) callconv(.c) i64 {
    return a + @as(i64, @intFromFloat(x));
}

test "object ir: typed calls pass floats in FP registers and keep floats across calls" {
    if (!can_run) return error.SkipZigTest;
    var f = try ir.parse(t.allocator,
        \\func caller 2 f64 i64 -> f64
        \\e:
        \\  v2 = fconst.f32 0.5
        \\  v3 = const 7
        \\  v4 = call.f64 @callee v0 v1 v2 v3
        \\  v5 = call.i64 @icallee v1 v4
        \\  v6 = cvt.f64.i64 v5
        \\  v7 = add.f64 v6 v0
        \\  v8 = add.f64 v7 v4
        \\  ret v8
    );
    defer f.deinit();
    // The JIT has no linker: point the symbol calls at the Zig functions.
    for (f.blocks.items[0].ops.items) |*o| if (o.* == .call) {
        const c = &o.call;
        c.addr = if (std.mem.eql(u8, f.symbols.items[c.sym].name, "callee")) @intFromPtr(&callee) else @intFromPtr(&icallee);
        c.sym = ir.no_sym;
    };
    var cb = CodeBuffer.init(t.allocator);
    defer cb.deinit();
    const fun = try jit(&f, &cb);
    defer fun.release();
    const p = fun.ptr(*const fn (f64, i64) callconv(.c) f64);
    for ([_]f64{ 1.25, -3.5 }) |a| {
        const n: i64 = 3;
        const r = callee(a, n, 0.5, 7);
        const want = @as(f64, @floatFromInt(icallee(n, r))) + a + r;
        try t.expectEqual(want, p(a, n));
    }
}

test "object ir: text round-trip of typed signatures, slots and symbols" {
    const src =
        \\func g 2 f64 i64 -> f32
        \\slot 24 8
        \\e:
        \\  v2 = slot 0
        \\  v3 = addr @data 8
        \\  v4 = addr.direct @local
        \\  v5 = load.s16 v3 0
        \\  store.i8 v2 1 v5
        \\  v6 = call.f32 @ext v0 v4
        \\  ret v6
    ;
    var f = try ir.parse(t.allocator, src);
    defer f.deinit();
    try t.expect(f.needsObject());
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    try f.print(t.allocator, &out);
    var g = try ir.parse(t.allocator, out.items);
    defer g.deinit();
    var out2: std.ArrayList(u8) = .empty;
    defer out2.deinit(t.allocator);
    try g.print(t.allocator, &out2);
    try t.expectEqualStrings(out.items, out2.items);
    try t.expectEqual(3, g.symbols.items.len);
    try t.expect(g.symbols.items[1].direct);
}

/// `i64 answer(i64)`: calls `puts(msg)` through the GOT / PLT and returns a byte of `table`
/// plus a float computed by `half(f64) -> f64` (direct call inside the object).
const sample_main =
    \\func answer 1
    \\e:
    \\  v1 = addr @msg
    \\  v2 = call @puts v1
    \\  v3 = addr.direct @table 1
    \\  v4 = load.u8 v3 0
    \\  v5 = cvt.f64.i64 v0
    \\  v6 = call.f64 @half v5
    \\  v7 = cvt.i64.f64 v6
    \\  v8 = add v4 v7
    \\  ret v8
;
const sample_half =
    \\func half 1 f64 -> f64
    \\e:
    \\  v1 = fconst.f64 0.5
    \\  v2 = mul.f64 v0 v1
    \\  ret v2
;

/// The sample module for `target`: `answer` (global), `half` (local), `msg` (.rodata),
/// `table` (.data), `ptrs` (.data.rel.ro: address of `msg`), `counter` (.bss).
pub fn sampleModule(gpa: std.mem.Allocator, target: object.Target) !object.Module {
    var m = object.Module.init(gpa, target);
    errdefer m.deinit();
    inline for (.{ .{ "answer", sample_main, object.Binding.global }, .{ "half", sample_half, object.Binding.local } }) |e| {
        var f = try ir.parse(gpa, e[1]);
        defer f.deinit();
        // `half` is defined in this object: reach it directly.
        for (f.symbols.items) |*s| if (std.mem.eql(u8, s.name, "half")) {
            s.direct = true;
        };
        try m.addFunc(gpa, &f, try m.symbol(e[0]), e[2]);
    }
    const msg = try m.symbol("msg");
    try m.addData(msg, .local, .rodata, "hello from zjit\x00", 1, &.{});
    try m.addData(try m.symbol("table"), .local, .data, &.{ 1, 40, 3, 4 }, 4, &.{});
    try m.addData(try m.symbol("ptrs"), .global, .relro, &@as([8]u8, @splat(0)), 8, &.{.{ .at = 0, .sym = msg }});
    try m.addBss(try m.symbol("counter"), .global, 8, 8);
    return m;
}

test "object: compiled functions in ELF and Mach-O for x86-64 and AArch64" {
    const targets = [_]object.Target{
        .{ .format = .elf, .arch = .x86_64 },
        .{ .format = .elf, .arch = .aarch64 },
        .{ .format = .macho, .arch = .aarch64 },
        .{ .format = .macho, .arch = .x86_64 },
    };
    for (targets) |tg| {
        if (tg.arch == .x86_64 and (!opts.x86_64 or builtin.os.tag == .windows)) continue;
        if (tg.arch == .aarch64 and !opts.aarch64) continue;
        var m = try sampleModule(t.allocator, tg);
        defer m.deinit();
        // puts (GOT/PLT), msg (GOT), table (direct), half (direct call), ptrs -> msg.
        const text = m.relocs[@backingInt(object.SectionKind.text)].items;
        try t.expect(text.len >= 4);
        try t.expectEqual(1, m.relocs[@backingInt(object.SectionKind.relro)].items.len);
        const o = try m.write(t.allocator);
        defer t.allocator.free(o);
        try t.expect(o.len > 256);
    }
}

test "object: absolute calls are refused" {
    var f = try ir.parse(t.allocator,
        \\func f 0
        \\e:
        \\  v0 = call 4096
        \\  ret v0
    );
    defer f.deinit();
    var m = object.Module.init(t.allocator, object.Target.host());
    defer m.deinit();
    try t.expectError(error.AbsoluteCall, m.addFunc(t.allocator, &f, try m.symbol("f"), .global));
}

test "object ir: volatile accesses each compile to one memory instruction, in order" {
    if (!can_run) return error.SkipZigTest;
    // Two loads of one address, a dead load and two stores to one address: none may be merged or dropped.
    const src =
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
    ;
    var f = try ir.parse(t.allocator, src);
    defer f.deinit();
    var cb = CodeBuffer.init(t.allocator);
    defer cb.deinit();
    const fun = try jit(&f, &cb);
    defer fun.release();
    if (builtin.cpu.arch == .aarch64) {
        // Counts the native compiler's instructions, so it asks for its bytes, also in a
        // `-Dcodegen-backend=llvm_orc` build where `jit` may hand the function to LLVM (marked
        // volatile there: `src/llvm_orc_tests.zig`).
        var native = CodeBuffer.init(t.allocator);
        defer native.deinit();
        _ = try host_compiler.compile(t.allocator, &f, &native, .{ .llvm = false });
        var loads: usize = 0;
        var stores: usize = 0;
        const code = native.code();
        var i: usize = 0;
        while (i + 4 <= code.len) : (i += 4) {
            const w = std.mem.readInt(u32, code[i..][0..4], .little);
            // LDR/STR (64-bit, unsigned immediate offset), the form of a small displacement, not through the
            // stack or frame pointer (a saved register).
            const rn = (w >> 5) & 31;
            if (rn == 29 or rn == 31) continue;
            if (w & 0xFFC0_0000 == 0xF940_0000) loads += 1;
            if (w & 0xFFC0_0000 == 0xF900_0000) stores += 1;
        }
        try t.expectEqual(@as(usize, 3), loads);
        try t.expectEqual(@as(usize, 3), stores);
    }
    const p = fun.ptr(*const fn (*[3]i64, i64) callconv(.c) i64);
    var mem = [3]i64{ 0, 5, 0 };
    try t.expectEqual(@as(i64, 84), p(&mem, 42));
    try t.expectEqual([3]i64{ 42, 5, 42 }, mem);
}
