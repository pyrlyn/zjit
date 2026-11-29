//! Writes the object-file test module (`zig build test-objects`) for one target:
//! `gen <out.o> <elf|macho> <x86_64|aarch64>`. `main.c` links against it and checks the result.
const std = @import("std");
const jit = @import("pyrlyn_jit");
const ir = jit.ir;
const object = jit.object;

/// `i64 answer(i64 n)`: `puts(msg)` (an imported function, the address of a local string
/// through the GOT), `table[1]` (a direct data address with an addend) and `half(n)` (a float
/// function defined in the same object, called directly): returns `table[1] + (i64)(n * 0.5)`.
/// `f32 scale(f32 x, i64 k)`: `x * k` through a frame slot (narrow stores and loads).
/// `struct pair pairs(a, b)`: a pair result of `divmod2` (C), its quotient doubled by `twice`
/// called through a GOT address (indirect call), returned as a pair. `struct big big(a, b)`:
/// an indirect result, filled by `fill` (C, nine arguments: one on the stack).
const funcs = [_]struct { name: []const u8, src: []const u8, binding: object.Binding }{
    .{ .name = "answer", .binding = .global, .src =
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
    },
    .{ .name = "half", .binding = .local, .src =
    \\func half 1 f64 -> f64
    \\e:
    \\  v1 = fconst.f64 0.5
    \\  v2 = mul.f64 v0 v1
    \\  ret v2
    },
    .{ .name = "scale", .binding = .global, .src =
    \\func scale 2 f32 i64 -> f32
    \\slot 8 8
    \\e:
    \\  v2 = slot 0
    \\  store.i32 v2 0 v1
    \\  v3 = load.s32 v2 0
    \\  v4 = cvt.f32.i64 v3
    \\  v5 = mul.f32 v0 v4
    \\  ret v5
    },
    .{ .name = "pairs", .binding = .global, .src =
    \\func pairs 2 -> i64 i64
    \\e:
    \\  v2, v3 = call.i64.i64 @divmod2 v0 v1
    \\  v4 = addr @twice
    \\  v5 = call *v4 v2
    \\  ret2 v5 v3
    },
    .{ .name = "big", .binding = .global, .src =
    \\func big 3 sret
    \\e:
    \\  v3 = call @fill sret v0 v1 v2 v1 v2 v1 v2 v1 v2 v1
    \\  ret v0
    },
};

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 4) return error.Usage;
    const target: object.Target = .{
        .format = std.meta.stringToEnum(object.Format, args[2]) orelse return error.Usage,
        .arch = std.meta.stringToEnum(object.Arch, args[3]) orelse return error.Usage,
    };
    var m = object.Module.init(gpa, target);
    defer m.deinit();
    for (funcs) |fd| {
        var f = try ir.parse(gpa, fd.src);
        defer f.deinit();
        for (f.symbols.items) |*s| if (std.mem.eql(u8, s.name, "half")) {
            s.direct = true;
        };
        try m.addFunc(gpa, &f, try m.symbol(fd.name), fd.binding);
    }
    const msg = try m.symbol("msg");
    try m.addData(msg, .local, .rodata, "hello from zjit\x00", 1, &.{});
    try m.addData(try m.symbol("table"), .local, .data, &.{ 1, 40, 3, 4 }, 4, &.{});
    // `ptrs[0]` = &msg, `ptrs[1]` = &answer + 0 (absolute relocations in read-only data).
    try m.addData(try m.symbol("ptrs"), .global, .relro, &@as([16]u8, @splat(0)), 8, &.{ .{ .at = 0, .sym = msg }, .{ .at = 8, .sym = try m.symbol("answer") } });
    try m.addBss(try m.symbol("counter"), .global, 8, 8);
    const bytes = try m.write(gpa);
    defer gpa.free(bytes);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = args[1], .data = bytes });
}
