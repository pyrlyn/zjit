//! Copy and address propagation for the IR Compilers: a read of `d`, where `d = copy s` is the
//! only definition of `d`, reads `s` instead when that is the same value at every such read. Each
//! copy then left without readers is emitted as nothing, and the allocator never sees the two
//! values as two intervals that need a move between them. Likewise a load or store through `d`,
//! where `d = s + k` (`add`/`sub` of a constant) is the only definition of `d`, goes through `s`
//! with `k` added to its displacement, and a vreg whose only definition is `slot i` is reported
//! (`Result.slot_of`), so that a compiler can address the slot from the stack pointer.
//!
//! IR vregs are mutable, so `d` and `s` qualify only when each has a single definition (a
//! parameter counts as defined once, at the entry) and the copy sits where both are known: the
//! definition of `s` dominates the copy, and the copy dominates every read of `d`. A read the
//! copy does not dominate may see `d` before it is set (0, as `ir.interpret` has it), so it
//! keeps `d`. The same holds for `d = s + k` and the constant `k`, and for `d = slot i`. Chains
//! `d = copy c`, `c = copy s` collapse to `s`; offsets along a chain add up. Vector values keep
//! their copies (their shapes are per vreg).
//!
//! The result shares everything with the input but its blocks; op positions do not move, so
//! `Func.locs` still holds.
const std = @import("std");
const ir = @import("ir.zig");
const Cfg = @import("opt/cfg.zig").Cfg;
const abi = @import("abi.zig");

const none = std.math.maxInt(u32);

/// Where the single definition of a vreg is: op `op` of block `block`; `entry` for a parameter.
const Site = struct {
    block: u32,
    op: u32,
    const entry: Site = .{ .block = none, .op = none };
};

pub const Result = struct {
    /// A copy of the input (blocks rewritten into the arena, everything else shared, never
    /// `deinit`ed), or null when nothing changed.
    func: ?ir.Func = null,
    /// Per vreg, the frame slot (`Func.slots` index) whose address it always holds when read,
    /// else `none`; empty when no vreg does. Loads and stores through it may address the slot
    /// from the stack pointer.
    slot_of: []const u32 = &.{},

    pub fn slotOf(r: *const Result, v: ir.VReg) ?u32 {
        if (r.slot_of.len == 0 or r.slot_of[v] == none) return null;
        return r.slot_of[v];
    }
};

/// Copy and address propagation over `f` (see the file comment). `types` is `f`'s vreg types
/// (`reg_classes.checkWith`); `arena` holds the result.
pub fn propagate(arena: std.mem.Allocator, gpa: std.mem.Allocator, f: *const ir.Func, types: []const ir.Type) !Result {
    const n = f.num_vregs;
    if (n == 0 or f.blocks.items.len == 0) return .{};
    // Definitions per vreg, saturating at 2, and the site of the first.
    const ndefs = try arena.alloc(u8, n);
    @memset(ndefs, 0);
    const site = try arena.alloc(Site, n);
    for (0..@min(f.params, n)) |p| {
        ndefs[p] = 1;
        site[p] = Site.entry;
    }
    var interesting = false;
    for (f.blocks.items, 0..) |blk, bi| for (blk.ops.items, 0..) |o, oi| {
        if (o.def()) |d| {
            if (ndefs[d] == 0) site[d] = .{ .block = @intCast(bi), .op = @intCast(oi) };
            ndefs[d] +|= 1;
        }
        if (o == .call and o.call.dst2 != ir.no_vreg) {
            const d = o.call.dst2;
            if (ndefs[d] == 0) site[d] = .{ .block = @intCast(bi), .op = @intCast(oi) };
            ndefs[d] +|= 1;
        }
        interesting = interesting or o == .copy or o == .slot or (o == .arith and (o.arith.op == .add or o.arith.op == .sub));
    };
    if (!interesting) return .{};
    // The links: `d = copy s` (`from[d] = s`, `off[d] = null`), `d = s + k` with `k` a constant
    // (`off[d] = k`), and `d = slot i` (`slot_of[d] = i`). A link holds while `d` qualifies.
    const from = try arena.alloc(u32, n);
    @memset(from, none);
    const off = try arena.alloc(?i64, n);
    @memset(off, null);
    const slot_of = try arena.alloc(u32, n);
    @memset(slot_of, none);
    const Single = struct {
        ndefs: []const u8,
        f: *const ir.Func,
        site: []const Site,
        /// The value of `v` when its only definition is a `const`.
        fn konst(c: @This(), v: ir.VReg) ?i64 {
            if (c.ndefs[v] != 1 or c.site[v].block == none) return null;
            return switch (c.f.blocks.items[c.site[v].block].ops.items[c.site[v].op]) {
                .@"const" => |x| x.imm,
                else => null,
            };
        }
    };
    const single: Single = .{ .ndefs = ndefs, .f = f, .site = site };
    // Each link also needs the definitions it reads (`src`, a constant) to come first.
    const needs_before = try arena.alloc(u32, n);
    @memset(needs_before, none);
    var candidates = false;
    for (f.blocks.items) |blk| for (blk.ops.items) |o| switch (o) {
        .copy => |x| {
            if (x.dst == x.src or ndefs[x.dst] != 1 or ndefs[x.src] != 1) continue;
            if (types[x.dst] != types[x.src] or types[x.dst].isVector()) continue;
            from[x.dst] = x.src;
            candidates = true;
        },
        .arith => |x| {
            if (ndefs[x.dst] != 1 or x.a == x.dst or x.b == x.dst) continue;
            const s, const c, const k = switch (x.op) {
                .add => if (single.konst(x.b)) |k| .{ x.a, x.b, k } else if (single.konst(x.a)) |k| .{ x.b, x.a, k } else continue,
                .sub => if (single.konst(x.b)) |k| .{ x.a, x.b, -%k } else continue,
                else => continue,
            };
            if (ndefs[s] != 1) continue;
            from[x.dst] = s;
            off[x.dst] = k;
            needs_before[x.dst] = c;
            candidates = true;
        },
        .slot => |x| if (ndefs[x.dst] == 1) {
            slot_of[x.dst] = x.index;
            candidates = true;
        },
        else => {},
    };
    if (!candidates) return .{};
    // Most links are read in the block that makes them, which needs no dominators: the graph
    // is built for the first question about two blocks.
    var graph: ?Cfg = null;
    defer if (graph) |*c| c.deinit();
    var oom = false;
    const Dom = struct {
        gpa: std.mem.Allocator,
        f: *const ir.Func,
        graph: *?Cfg,
        oom: *bool,
        /// The definition at `a` has run whenever control is at `b`.
        fn before(d: @This(), a: Site, b: Site) bool {
            if (a.block == none) return true;
            if (a.block == b.block) return a.op < b.op;
            if (d.graph.* == null) d.graph.* = Cfg.init(d.gpa, d.f) catch {
                d.oom.* = true;
                return false;
            };
            const cfg = &d.graph.*.?;
            return cfg.reachable(a.block) and cfg.reachable(b.block) and cfg.dominates(a.block, b.block);
        }
    };
    const dom: Dom = .{ .gpa = gpa, .f = f, .graph = &graph, .oom = &oom };
    for (from, needs_before, 0..) |*s, c, d| if (s.* != none) {
        if (!dom.before(site[s.*], site[d]) or (c != none and !dom.before(site[c], site[d]))) s.* = none;
    };
    // Every read of `d` must come after its definition.
    const Reads = struct {
        from: []u32,
        slot_of: []u32,
        site: []const Site,
        dom: Dom,
        at: Site,
        fn read(c: @This(), v: ir.VReg) void {
            if ((c.from[v] != none or c.slot_of[v] != none) and !c.dom.before(c.site[v], c.at)) {
                c.from[v] = none;
                c.slot_of[v] = none;
            }
        }
    };
    for (f.blocks.items, 0..) |blk, bi| for (blk.ops.items, 0..) |*o, oi| {
        eachRead(o, Reads{ .from = from, .slot_of = slot_of, .site = site, .dom = dom, .at = .{ .block = @intCast(bi), .op = @intCast(oi) } });
    };
    if (oom) return error.OutOfMemory;
    // Roots, following copies only (no cycle: each link's definition strictly dominates the
    // next one's).
    const root = try arena.alloc(u32, n);
    var renames = false;
    for (root, 0..) |*r, v| {
        var x: u32 = @intCast(v);
        while (from[x] != none and off[x] == null) x = from[x];
        r.* = x;
        renames = renames or x != v;
    }
    var slots = false;
    for (slot_of) |i| slots = slots or i != none;
    const L = Links{ .from = from, .off = off, .root = root };
    var bases = false;
    if (!renames) for (f.blocks.items) |blk| for (blk.ops.items) |o| switch (o) {
        inline .load, .store => |x| bases = bases or L.address(x.base, x.disp) != null,
        else => {},
    };
    var r: Result = .{ .slot_of = if (slots) slot_of else &.{} };
    if (!renames and !bases) return r;
    // A copy of the function with its reads renamed and its addresses folded.
    var g = f.*;
    g.blocks = .empty;
    try g.blocks.ensureTotalCapacityPrecise(arena, f.blocks.items.len);
    // A link nobody reads any more still reads its source, which would keep that alive (and a
    // slot's address made) up to it: it becomes a constant, which reads nothing and, unread, is
    // emitted as nothing.
    const reads = try arena.alloc(u32, n);
    @memset(reads, 0);
    const Count = struct {
        reads: []u32,
        fn read(c: @This(), v: ir.VReg) void {
            c.reads[v] += 1;
        }
    };
    for (f.blocks.items) |blk| {
        var ops = try std.ArrayList(ir.Op).initCapacity(arena, blk.ops.items.len);
        for (blk.ops.items) |o| {
            ops.appendAssumeCapacity(try L.renamed(arena, o));
            eachRead(&ops.items[ops.items.len - 1], Count{ .reads = reads });
        }
        g.blocks.appendAssumeCapacity(.{ .name = blk.name, .ops = ops, .params = blk.params });
    }
    // Takes the reads of a link that goes away back, and notes a link left unread that the
    // walk has already passed.
    const Drop = struct {
        reads: []u32,
        from: []const u32,
        site: []const Site,
        at: Site,
        again: *bool,
        fn read(c: @This(), v: ir.VReg) void {
            c.reads[v] -= 1;
            if (c.reads[v] != 0 or c.from[v] == none) return;
            const s = c.site[v];
            if (s.block > c.at.block or (s.block == c.at.block and s.op > c.at.op)) c.again.* = true;
        }
    };
    // Backwards, since a link reads what an earlier one made; again when one fell out of
    // order (a block that comes later in the list and earlier in the function).
    var again = true;
    while (again) {
        again = false;
        var bi = g.blocks.items.len;
        while (bi > 0) {
            bi -= 1;
            const ops = g.blocks.items[bi].ops.items;
            var oi = ops.len;
            while (oi > 0) {
                oi -= 1;
                const o = &ops[oi];
                const d = switch (o.*) {
                    inline .copy, .arith => |x| x.dst,
                    else => continue,
                };
                if (from[d] == none or reads[d] != 0) continue;
                eachRead(o, Drop{ .reads = reads, .from = from, .site = site, .at = .{ .block = @intCast(bi), .op = @intCast(oi) }, .again = &again });
                o.* = if (abi.isFp(types[d]))
                    .{ .fconst = .{ .dst = d, .ty = types[d], .bits = 0 } }
                else
                    .{ .@"const" = .{ .dst = d, .imm = 0 } };
            }
        }
    }
    r.func = g;
    return r;
}

const Links = struct {
    from: []const u32,
    off: []const ?i64,
    root: []const u32,

    /// The base and displacement a load or store through `base` at `disp` may use instead,
    /// following copies and constant offsets, or null when it stays (no link, or the
    /// displacement would leave i32).
    fn address(l: Links, base: ir.VReg, disp: i32) ?struct { ir.VReg, i32 } {
        var x = base;
        var d: i64 = disp;
        while (l.from[x] != none) {
            if (l.off[x]) |k| d +%= k;
            x = l.from[x];
        }
        if (x == base) return null;
        return .{ x, std.math.cast(i32, d) orelse return if (l.root[base] != base) .{ l.root[base], disp } else null };
    }

    fn renamed(l: Links, arena: std.mem.Allocator, o: ir.Op) !ir.Op {
        const root = l.root;
        var r = o;
        switch (r) {
            .@"const", .fconst, .br, .slot, .addr, .landingpad, .vconst => {},
            inline .copy, .cvt, .splat, .extract, .un, .vun => |*x| x.src = root[x.src],
            inline .sel, .vsel => |*x| {
                x.c = root[x.c];
                x.a = root[x.a];
                x.b = root[x.b];
            },
            inline .loadx, .storex => |*x, tag| {
                if (tag == .storex) x.src = root[x.src];
                x.base = root[x.base];
                x.index = root[x.index];
            },
            inline .load, .store => |*x, tag| {
                if (tag == .store) x.src = root[x.src];
                if (l.address(x.base, x.disp)) |a| {
                    x.base, x.disp = a;
                }
            },
            inline .arith, .typed, .fcmp, .cbr, .int, .cmp, .vbin, .vshuf => |*x| {
                x.a = root[x.a];
                x.b = root[x.b];
            },
            .brtable => |*x| x.index = root[x.index],
            .ret => |*v| v.* = root[v.*],
            .ret2 => |*x| {
                x.a = root[x.a];
                x.b = root[x.b];
            },
            .call => |*x| x.args = try renamedAll(arena, x.args, root),
            .bra => |*x| x.args = try renamedAll(arena, x.args, root),
            .cbra => |*x| {
                x.a = root[x.a];
                x.b = root[x.b];
                x.then_args = try renamedAll(arena, x.then_args, root);
                x.else_args = try renamedAll(arena, x.else_args, root);
            },
        }
        return r;
    }
};

/// Calls `ctx.read(v)` for every read of `o`, block arguments included.
fn eachRead(o: *const ir.Op, ctx: anytype) void {
    switch (o.*) {
        .@"const", .fconst, .br, .slot, .addr, .landingpad, .vconst => {},
        inline .copy, .cvt, .splat, .extract, .un, .vun => |x| ctx.read(x.src),
        inline .sel, .vsel => |x| {
            ctx.read(x.c);
            ctx.read(x.a);
            ctx.read(x.b);
        },
        inline .loadx, .storex => |x, tag| {
            ctx.read(x.base);
            ctx.read(x.index);
            if (tag == .storex) ctx.read(x.src);
        },
        .load => |x| ctx.read(x.base),
        .store => |x| {
            ctx.read(x.base);
            ctx.read(x.src);
        },
        inline .arith, .typed, .fcmp, .cbr, .ret2, .int, .cmp, .vbin, .vshuf => |x| {
            ctx.read(x.a);
            ctx.read(x.b);
        },
        .brtable => |x| ctx.read(x.index),
        .ret => |v| ctx.read(v),
        inline .call, .bra => |x| for (x.args) |v| ctx.read(v),
        .cbra => |x| {
            ctx.read(x.a);
            ctx.read(x.b);
            for (x.then_args) |v| ctx.read(v);
            for (x.else_args) |v| ctx.read(v);
        },
    }
}

fn renamedAll(arena: std.mem.Allocator, vs: []const ir.VReg, root: []const u32) ![]const ir.VReg {
    for (vs) |v| {
        if (root[v] != v) break;
    } else return vs;
    const out = try arena.alloc(ir.VReg, vs.len);
    for (out, vs) |*o, v| o.* = root[v];
    return out;
}

const t = std.testing;
const rc = @import("reg_classes.zig");

/// The function `propagate` makes of `src`, printed; null when it changes nothing. `slots`
/// receives the vregs reported as slot addresses, as `v<n>=<slot>` joined by spaces.
fn rewritten(src: []const u8, slots: ?*std.ArrayList(u8)) !?[]u8 {
    var f = try ir.parse(t.allocator, src);
    defer f.deinit();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const types = try rc.checkWith(arena.allocator(), &f, .{ .vectors = true });
    const r = try propagate(arena.allocator(), t.allocator, &f, types);
    if (slots) |list| for (r.slot_of, 0..) |i, v| if (i != none) {
        if (list.items.len != 0) try list.append(t.allocator, ' ');
        try list.print(t.allocator, "v{d}={d}", .{ v, i });
    };
    const g = r.func orelse return null;
    // The same values: the interpreter is the oracle (functions without memory or calls).
    var pure = true;
    for (f.blocks.items) |blk| for (blk.ops.items) |o| switch (o) {
        .load, .store, .call, .slot, .addr => pure = false,
        else => {},
    };
    if (pure) for ([_]i64{ 0, 3, -9 }) |x| {
        const args = [_]i64{ x, 100 - x, 7 };
        const want = ir.interpret(&f, args[0..f.params], 10_000);
        try t.expectEqual(want, ir.interpret(&g, args[0..f.params], 10_000));
    };
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(t.allocator);
    try g.print(t.allocator, &out);
    return try out.toOwnedSlice(t.allocator);
}

fn expectRewritten(src: []const u8, want: ?[]const u8) !void {
    const got = try rewritten(src, null);
    defer if (got) |g| t.allocator.free(g);
    if (want) |w| try t.expectEqualStrings(w, got orelse return error.TestExpectedEqual) else try t.expect(got == null);
}

test "copyprop: a chain of copies reads its source, and the copies read nothing" {
    try expectRewritten(
        \\func f 2
        \\e:
        \\  v2 = copy v0
        \\  v3 = copy v2
        \\  br b
        \\b:
        \\  v4 = copy v3
        \\  v5 = add v4 v1
        \\  v6 = copy v5
        \\  ret v6
        \\
    ,
        \\func f 2
        \\e:
        \\  v2 = const 0
        \\  v3 = const 0
        \\  br b
        \\b:
        \\  v4 = const 0
        \\  v5 = add v0 v1
        \\  v6 = const 0
        \\  ret v5
        \\
    );
}

test "copyprop: a vreg defined twice keeps its copies" {
    // v1 counts down: a copy of it is a snapshot, and a copy into it is one of two definitions.
    try expectRewritten(
        \\func f 1
        \\e:
        \\  v1 = copy v0
        \\  v2 = const 0
        \\  v9 = const 1
        \\  br l
        \\l:
        \\  v3 = copy v1
        \\  v1 = sub v1 v9
        \\  v2 = add v2 v3
        \\  cbr gt v1 v9 l d
        \\d:
        \\  ret v2
        \\
    , null);
}

test "copyprop: a read the copy does not dominate keeps the copy" {
    // e -> j skips the copy: v2 reads as 0 there, v0 does not.
    try expectRewritten(
        \\func f 1
        \\e:
        \\  v9 = const 7
        \\  cbr gt v0 v9 a j
        \\a:
        \\  v2 = copy v0
        \\  br j
        \\j:
        \\  v3 = add v2 v0
        \\  ret v3
        \\
    , null);
    // A read before the copy in its own block, reached again around a loop.
    try expectRewritten(
        \\func f 1
        \\e:
        \\  v9 = const 1
        \\  v4 = const 0
        \\  br l
        \\l:
        \\  v3 = add v2 v4
        \\  v2 = copy v0
        \\  v4 = add v4 v9
        \\  cbr lt v4 v0 l d
        \\d:
        \\  ret v3
        \\
    , null);
    // The source defined after the copy has run once.
    try expectRewritten(
        \\func f 1
        \\e:
        \\  v9 = const 1
        \\  v4 = const 0
        \\  br l
        \\l:
        \\  v2 = copy v5
        \\  v5 = add v0 v9
        \\  v4 = add v4 v2
        \\  cbr lt v4 v0 l d
        \\d:
        \\  ret v4
        \\
    , null);
}

test "copyprop: a constant offset moves into the displacement of loads and stores" {
    try expectRewritten(
        \\func f 2
        \\e:
        \\  v2 = const 8
        \\  v3 = add v0 v2
        \\  v4 = copy v3
        \\  v5 = const 16
        \\  v6 = sub v4 v5
        \\  v7 = load v4 4
        \\  store v6 0 v7
        \\  v8 = add v2 v1
        \\  v9 = load.s32 v8 -8
        \\  ret v9
        \\
    ,
        \\func f 2
        \\e:
        \\  v2 = const 8
        \\  v3 = const 0
        \\  v4 = const 0
        \\  v5 = const 16
        \\  v6 = const 0
        \\  v7 = load v0 12
        \\  store v0 -8 v7
        \\  v8 = const 0
        \\  v9 = load.s32 v1 0
        \\  ret v9
        \\
    );
    // An offset still read as a value stays; a displacement past i32 keeps the base.
    try expectRewritten(
        \\func f 1
        \\e:
        \\  v1 = const 2147483647
        \\  v2 = add v0 v1
        \\  v3 = load v2 8
        \\  v4 = const 8
        \\  v5 = add v0 v4
        \\  v6 = load v5 0
        \\  v7 = add v5 v6
        \\  v8 = add v7 v3
        \\  ret v8
        \\
    ,
        \\func f 1
        \\e:
        \\  v1 = const 2147483647
        \\  v2 = add v0 v1
        \\  v3 = load v2 8
        \\  v4 = const 8
        \\  v5 = add v0 v4
        \\  v6 = load v0 8
        \\  v7 = add v5 v6
        \\  v8 = add v7 v3
        \\  ret v8
        \\
    );
}

test "copyprop: the vregs that hold a slot's address" {
    var slots: std.ArrayList(u8) = .empty;
    defer slots.deinit(t.allocator);
    const got = try rewritten(
        \\func f 1
        \\slot 16 8
        \\slot 8 8
        \\e:
        \\  v1 = slot 0
        \\  v2 = copy v1
        \\  v3 = const 8
        \\  v4 = add v2 v3
        \\  store v4 0 v0
        \\  v5 = slot 1
        \\  v5 = slot 0
        \\  v6 = load v5 8
        \\  ret v6
        \\
    , &slots);
    defer if (got) |g| t.allocator.free(g);
    try t.expectEqualStrings("v1=0", slots.items);
    try t.expectEqualStrings(
        \\func f 1
        \\slot 16 8
        \\slot 8 8
        \\e:
        \\  v1 = slot 0
        \\  v2 = const 0
        \\  v3 = const 8
        \\  v4 = const 0
        \\  store v1 8 v0
        \\  v5 = slot 1
        \\  v5 = slot 0
        \\  v6 = load v5 8
        \\  ret v6
        \\
    , got.?);
}
