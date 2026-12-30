//! Minimal compiler IR (docs/ROADMAP.md §2): i64 values in virtual registers, functions of
//! basic blocks, three-address instructions, a text parser, a verifier, a printer and a
//! reference interpreter (used for differential tests against generated code).
//!
//! Values are mutable virtual registers (`v0`, `v1`, ...) rather than SSA with block
//! parameters: the linear-scan allocator works on def/use sets, so no phi lowering is needed.
//! Parameters are `v0 .. v(params-1)`.
//!
//! Text format (one instruction per line, `#` starts a comment):
//!   func <name> <params>
//!   <label>:
//!     vD = const <int>          vD = copy vA
//!     vD = add|sub|mul|and|or|xor|shl|shr|sar|sdiv|srem vA vB
//!     vD = load vA <disp>       store vA <disp> vB         (64-bit memory at vA+disp)
//!     vD = call <addr> vA ...   (up to `max_args` args, C calling convention)
//!     br <label>                cbr <cond> vA vB <then> <else>
//!     ret vA
//!
//! Block parameters (SSA style, optional): a block header `name(vP vQ):` declares
//! parameters; edges pass arguments with `br name vA vB` and `cbr <cond> vA vB then:vC else:vD:vE`
//! (`:`-separated argument lists). Arguments are assigned in parallel on the edge.
//! `verifySsa` checks single definitions; `lowerBlockParams` rewrites edges into copies
//! (splitting `cbr` edges that carry arguments) so the compilers see plain mutable vregs.
//!   conds: eq ne lt le gt ge ult ule ugt uge
//!
//! Typed values (f32/f64 scalars, 128-bit vectors v4i32/v2i64/v4f32/v2f64). Untyped ops work on
//! i64; a vreg's type comes from its definition (`typeCheck` infers and checks them), and a vreg
//! that is never defined is an i64 that reads as 0:
//!   vD = fconst.<f32|f64> <float>          vD = <add|sub|mul|div|min|max|and|or|xor>.<type> vA vB
//!     (`<float>` may be `bits:<int>`, the raw bit pattern: how NaNs are printed)
//!   vD = fcmp.<f32|f64> <eq|ne|lt|le|gt|ge> vA vB   (i64 0/1; ordered, false on NaN except ne)
//!   vD = fcmp.v2i64 eq vA vB  (opt-in identical opaque vector shapes; all-ones/zero lanes)
//!   vD = cvt.<to>.<from> vA        (i64 <-> f32/f64, f32 <-> f64; float -> i64 truncates)
//!   vD = splat.<vector> vA         vD = extract.<vector> vA <lane>   (lane scalar: i64/f32/f64)
//!   vD = reduce_all_sign.v2i64 vA  (explicit opaque integer shape; i64 0/1 for all lane sign bits)
//!   vD = load.<type> vA <disp>     store.<type> vA <disp> vB
//! `div`/`min`/`max` are float-only; `and`/`or`/`xor` integer-vector-only. Vector integer lanes
//! wrap; `splat.v4i32` truncates the i64, `extract.v4i32` sign-extends.
//!
//! Machine integer and bit ops (typed functions; `opt` leaves functions that use them unchanged). The 32-bit
//! forms read the low 32 bits of their operands and zero-extend the result:
//!   vD = add32|sub32|mul32|shl32|shr32|sar32|rotl32|rotr32|rotl|rotr vA vB   (counts mod the width)
//!   vD = sdiv32|srem32|udiv32|urem32|udiv|urem vA vB
//!   vD = zext32|sext8|sext16|sext32|clz32|ctz32|popcnt32|clz|ctz|popcnt vA
//!   vD = <sqrt|abs|neg|ceil|floor|trunc|nearest>.<f32|f64> vA
//!   vD = bits.<f32|f64> vA         vD = frombits.<f32|f64> vA   (raw bits <-> i64, f32 zero-extended)
//!   vD = cmp <cond> vA vB          vD = cmp32 <cond> vA vB      (i64 0/1)
//!   vD = sel[.<type>] vC vA vB     (vA when vC != 0, else vB)
//!   vD = loadx[.<suffix>] vA vI <disp>    storex[.<suffix>] vA vI <disp> vB   (memory at vA+vI+disp,
//!                                  suffixes as for load / store)
//!   cbr32 <cond> vA vB <then> <else>      (compares the low 32 bits)
//!   brtable vA <l0> <l1> ... <default>    (to label number vA, the low 32 bits unsigned; past the end to the last)
//!
//! Machine vector ops (same rule for `opt`): untyped 128-bit values on the v2i64 carrier; every op names
//! the lanes it works on (i8, i16, i32, i64, f32, f64). `vec_ops.zig` lists and defines them:
//!   vD = vconst <int> <int>        (the low and the high 64 bits)
//!   vD = vun.<op>.<lane> vA [<index>]      vD = vbin.<op>.<lane> vA vB [<index>]
//!   vD = vshuf vA vB <32 hex digits>       (byte i is byte mask[i] of vA then vB)
//!   vD = vsel vC vA vB             (the bits of vA where vC has ones, those of vB elsewhere)
//! x86-64 compiles them with SSE4.2 only (`error.UnsupportedType` without it).
//!
//! Object code (docs/OBJECT_FILES.md): ops that need a stack frame, a symbol table or a
//! linker. A function that uses them is compiled into an `object.Module`, not run by the JIT
//! (its relocations are left for the linker) and not optimized (`opt` leaves it unchanged).
//!   func <name> <params> [<type>...] [-> <type>]   typed parameters (`i64`, `f32`, `f64`) and
//!                                                  result; floats travel in FP registers
//!   slot <size> <align>                            (after `func`) declares frame slot 0, 1, ...
//!   vD = slot <index>                              address of a frame slot
//!   vD = addr @<symbol> [<addend>]                 address of a symbol (through the GOT)
//!   vD = addr.direct @<symbol> [<addend>]          same, PC-relative (symbol in the same image)
//!   vD = call[.<type>] @<symbol> vA ...            direct call of a symbol, typed result
//!   vD = call[.<type>] *vC vA ...                  indirect call of the address in vC
//!   vD, vE = call.<type>.<type> <target> vA ...    two-register result (GP and FP results
//!                                                  counted apart: x0/x1 or d0/d1, rax/rdx or
//!                                                  xmm0/xmm1), as a C struct of two scalars
//!   vD = call <target> sret vP vA ...              vP is the indirect-result address
//!                                                  (AArch64 x8, x86-64 the first argument)
//!   ret2 vA vB                                     returns a pair (`-> <type> <type>`)
//!   func <name> <params> [...] [-> ...] sret       v0 is the indirect-result address
//!   personality @<symbol>                          (after `func`) the unwinding personality
//!   vD = call <target> vA ... unwind <label>       a call whose exceptions land in <label>
//!   vD = landingpad[.catch]                        first op of a landing pad: the exception
//!                                                  object (`.catch` catches everything,
//!                                                  without it the pad is a cleanup)
//!   loc "<file>" <line>                            (in a block) source line of the next op,
//!                                                  for DWARF line tables (no spaces in <file>)
//! Landing pads are entered only by unwinding: they are no branch targets, and no vreg is
//! live into them (values that cross into a pad go through frame slots; `checkPads`).
//! Typed calls and signatures pass arguments that do not fit the argument registers on the
//! stack (C rules: 8-byte slots; Apple AArch64 packs f32 into 4 bytes).
//! Optional Apple AArch64 narrow GP ABI metadata: `func f 2 i64.s8 i64.u16`,
//! `vD = call @f vA.s8 vB.u16`; vregs remain i64. Empty metadata is the legacy ABI.
//!   vD = load.<u8|s8|u16|s16|u32|s32> vA <disp>    narrow loads, zero- or sign-extended to i64
//!   store.<i8|i16|i32> vA <disp> vB                narrow stores (the low bits of vB)
//!   vD = load[.<type>] vA <disp> volatile          a volatile access (any load or store form): it
//!   store[.<type>] vA <disp> vB volatile           happens once, in program order, as one access
//!   <any load, store, loadx or storex> site <n>    an access that may fault, `n` > 0: like a volatile
//!                                                  one, and `CodeBuffer.sites` says where it is
const std = @import("std");
pub const vec_ops = @import("vec_ops.zig");

pub const Type = enum {
    i64,
    f32,
    f64,
    v4i32,
    v2i64,
    v4f32,
    v2f64,
    pub fn isFloat(tp: Type) bool {
        return tp == .f32 or tp == .f64 or tp == .v4f32 or tp == .v2f64;
    }
    pub fn isVector(tp: Type) bool {
        return @backingInt(tp) >= @backingInt(Type.v4i32);
    }
    /// Scalar type of one lane (`i64` for integer lanes).
    pub fn lane(tp: Type) Type {
        return switch (tp) {
            .v4i32, .v2i64 => .i64,
            .v4f32 => .f32,
            .v2f64 => .f64,
            else => tp,
        };
    }
    pub fn lanes(tp: Type) u8 {
        return switch (tp) {
            .v4i32, .v4f32 => 4,
            .v2i64, .v2f64 => 2,
            else => 1,
        };
    }
    /// Size in memory (`load`/`store`).
    pub fn size(tp: Type) u8 {
        return switch (tp) {
            .f32 => 4,
            .i64, .f64 => 8,
            else => 16,
        };
    }
};
/// The type of a lane of the machine vector ops as a scalar.
pub fn laneScalar(l: vec_ops.Lane) Type {
    return switch (l) {
        .f32 => .f32,
        .f64 => .f64,
        else => .i64,
    };
}
/// Opaque integer vector payload metadata, separate from the legacy public Type enum.
pub const VectorShape = enum {
    i8x8,
    i64x1,
    i8x16,
    i16x8,
    i16x4,
    i32x2,

    pub fn bytes(shape: VectorShape) u8 {
        return switch (shape) {
            .i8x8, .i64x1, .i16x4, .i32x2 => 8,
            .i8x16, .i16x8 => 16,
        };
    }
    pub fn laneBits(shape: VectorShape) u8 {
        return switch (shape) {
            .i8x8, .i8x16 => 8,
            .i16x8, .i16x4 => 16,
            .i32x2 => 32,
            .i64x1 => 64,
        };
    }
    pub fn lanes(shape: VectorShape) u8 {
        return shape.bytes() * 8 / shape.laneBits();
    }
};
pub const TArith = enum { add, sub, mul, div, min, max, @"and", @"or", xor };
pub const FCond = enum { eq, ne, lt, le, gt, ge };
/// Raw value of a vreg in the interpreter (scalars in the low bits).
pub const Val = u128;

pub const VReg = u32;
/// Maximum call arguments and function parameters (extra ones are passed on the stack).
pub const max_args = 64;
/// Most integer arguments the reference interpreter passes to a native function (`call <addr>`).
pub const interp_call_args = 16;
/// Maximum block parameters, i.e. arguments on one `bra` edge or on each `cbra` edge
/// (SSA form keeps every value that is live across a join in a block parameter).
pub const max_edge_args = 4096;
/// Largest vreg count (and parameter count) `parse` accepts. Every pass allocates per vreg, so
/// a sparse number such as `v4000000000` would turn a one-line text into gigabytes of memory.
pub const max_text_vregs = 1 << 20;
/// `shl/shr/sar` mask the count to 6 bits; `sdiv/srem` truncate toward zero and are
/// undefined (trap in generated code) for a zero divisor or `minInt(i64) / -1`.
pub const Arith = enum { add, sub, mul, @"and", @"or", xor, shl, shr, sar, sdiv, srem };
/// Integer ops of the `int` op. The `32` forms read the low 32 bits of the operands and zero-extend the
/// result. Shift and rotate counts are taken mod the width. Divisions are undefined (trap in generated
/// code) for a zero divisor and `minInt / -1`.
pub const IntOp = enum {
    add32,
    sub32,
    mul32,
    shl32,
    shr32,
    sar32,
    rotl32,
    rotr32,
    sdiv32,
    srem32,
    udiv32,
    urem32,
    rotl,
    rotr,
    udiv,
    urem,

    pub fn is32(op: IntOp) bool {
        return @backingInt(op) <= @backingInt(IntOp.urem32);
    }
    pub fn isDiv(op: IntOp) bool {
        return switch (op) {
            .sdiv32, .srem32, .udiv32, .urem32, .udiv, .urem => true,
            else => false,
        };
    }
};
/// One-operand ops of the `un` op. The integer ones have `ty == .i64`; for `bits` and the float ones `ty`
/// is the operand's float type, for `frombits` the result's. `clz`/`ctz` of 0 give the width;
/// `ceil/floor/trunc/nearest` round to an integral value (`nearest`: ties to even).
pub const UnOp = enum {
    zext32,
    sext8,
    sext16,
    sext32,
    clz32,
    ctz32,
    popcnt32,
    clz,
    ctz,
    popcnt,
    bits,
    frombits,
    sqrt,
    abs,
    neg,
    ceil,
    floor,
    trunc,
    nearest,

    /// `un` ops whose operand and result are floats of `ty`.
    pub fn isFloat(op: UnOp) bool {
        return @backingInt(op) >= @backingInt(UnOp.sqrt);
    }
    pub fn isInt(op: UnOp) bool {
        return @backingInt(op) <= @backingInt(UnOp.popcnt);
    }
    pub fn from(op: UnOp, ty: Type) Type {
        return if (op == .frombits) .i64 else ty;
    }
    pub fn to(op: UnOp, ty: Type) Type {
        return if (op == .bits) .i64 else ty;
    }
};
/// Width of an integer `load`/`store` (only with `ty == .i64`). Narrow loads zero-extend, or
/// sign-extend with `signed`; narrow stores write the low bits.
pub const Width = enum(u8) {
    w8,
    w16,
    w32,
    w64,
    pub fn bytes(w: Width) u8 {
        return @as(u8, 1) << @intCast(@backingInt(w));
    }
};
/// Optional scalar argument ABI metadata. The virtual register remains i64; on Apple
/// AArch64, a narrow argument uses its natural stack width and is normalized to i64
/// when entering the callee. Empty metadata retains the original ABI exactly.
pub const ArgAbi = struct {
    width: Width = .w64,
    signed: bool = false,

    pub fn narrow(a: ArgAbi) bool {
        return a.width != .w64;
    }
};

/// A frame slot (`slot` op): `size` bytes at an address aligned to `align` (at most
/// `max_slot_align`).
pub const Slot = struct { size: u32, @"align": u32 };
/// Largest frame slot alignment: the stack pointer's alignment at calls.
pub const max_slot_align = 16;
/// Largest frame slot area of one function (all slots together).
pub const max_slot_bytes = 1 << 24;
/// A symbol a function refers to (`addr`, `call @sym`): `direct` symbols are reached
/// PC-relative, the others through the global offset table (they may be in another image).
pub const Symbol = struct { name: []const u8, direct: bool = false };
/// "No symbol" in `call.sym`: the call goes to the absolute address `addr`.
pub const no_sym = std.math.maxInt(u32);
/// Source position of op `op` of block `block` (and the ops after it until the next `Loc`):
/// line `line` of file `file` (`Func.files`), at column `column` (0: no column). `Func.locs` is
/// ordered by (block, op).
pub const Loc = struct { block: u32, op: u32, file: u32, line: u32, column: u32 = 0 };

/// "No block" in `call.unwind`: exceptions propagate to the caller.
pub const no_block = std.math.maxInt(u32);
/// "No vreg" in `call.dst2`: a single result.
pub const no_vreg = std.math.maxInt(VReg);
pub const CondCode = enum {
    eq,
    ne,
    lt,
    le,
    gt,
    ge,
    ult,
    ule,
    ugt,
    uge,

    /// The condition that holds exactly when `cc` does not.
    pub fn invert(cc: CondCode) CondCode {
        return switch (cc) {
            .eq => .ne,
            .ne => .eq,
            .lt => .ge,
            .ge => .lt,
            .le => .gt,
            .gt => .le,
            .ult => .uge,
            .uge => .ult,
            .ule => .ugt,
            .ugt => .ule,
        };
    }
};

pub const Op = union(enum) {
    @"const": struct { dst: VReg, imm: i64 },
    copy: struct { dst: VReg, src: VReg },
    arith: struct { op: Arith, dst: VReg, a: VReg, b: VReg },
    /// `volatile`: the access happens exactly once, in program order, as one access of its width (see
    /// `needsObject`).
    /// `site`: not 0 for an access that may fault. The caller finds its instruction in `CodeBuffer.sites`.
    load: struct { dst: VReg, base: VReg, disp: i32, ty: Type = .i64, width: Width = .w64, signed: bool = false, @"volatile": bool = false, site: u32 = 0 },
    store: struct { base: VReg, disp: i32, src: VReg, ty: Type = .i64, width: Width = .w64, @"volatile": bool = false, site: u32 = 0 },
    /// Float constant: `bits` holds the f32 (low 32 bits) or f64 bit pattern.
    fconst: struct { dst: VReg, ty: Type, bits: u64 },
    /// Typed arithmetic on f32/f64 or vector values (both operands and the result of `ty`).
    typed: struct { op: TArith, ty: Type, dst: VReg, a: VReg, b: VReg },
    /// Scalar FP comparison, or explicitly shaped opaque integer equality
    /// (vector mask, only .eq with v2i64 carrier and equal shapes).
    fcmp: struct { cond: FCond, ty: Type, dst: VReg, a: VReg, b: VReg },
    cvt: struct { to: Type, from: Type, dst: VReg, src: VReg },
    splat: struct { ty: Type, dst: VReg, src: VReg },
    /// The additive all_sign_bits mode requires an explicit opaque source
    /// shape, the v2i64 carrier and canonical lane=0; legacy lane extraction
    /// is unchanged when the default flag is false.
    extract: struct { ty: Type, dst: VReg, src: VReg, lane: u8, all_sign_bits: bool = false },
    /// `sym` (an index into `Func.symbols`) or the absolute address `addr` when `sym` is
    /// `no_sym`; with `indirect`, `args[0]` holds the address instead (and is not an
    /// argument). The result has type `ret_ty` (i64, f32 or f64); float arguments (by the
    /// type of their vreg) go in FP argument registers. `dst2` (of `ret2_ty`) receives a
    /// second result register; with `sret` the first argument (after an indirect callee) is
    /// the indirect-result address (`Abi` in the compilers places it).
    call: struct {
        dst: VReg,
        addr: usize,
        args: []const VReg,
        /// Empty for the legacy ABI; otherwise one entry per `params()` (not
        /// the indirect target; an sret pointer must have default metadata).
        arg_abi: []const ArgAbi = &.{},
        sym: u32 = no_sym,
        ret_ty: Type = .i64,
        indirect: bool = false,
        sret: bool = false,
        ret2_ty: Type = .i64,
        dst2: VReg = no_vreg,
        /// Landing pad block of an exception thrown by the callee (`no_block`: none).
        unwind: u32 = no_block,
        /// `tlsaddr @sym`: no callee and no arguments; `dst` is the address of the thread-local
        /// variable `sym` for the calling thread. The access sequences of every target call
        /// (Mach-O `tlv_get_addr`, ELF `__tls_get_addr` or a TLS descriptor), so it clobbers
        /// what a call does.
        tls: bool = false,

        /// The arguments proper: `args` without an indirect callee.
        pub fn params(c: @This()) []const VReg {
            return c.args[@intFromBool(c.indirect)..];
        }
        pub fn argAbi(c: @This(), i: usize) ArgAbi {
            return if (i < c.arg_abi.len) c.arg_abi[i] else .{};
        }
        /// Uses the object-code extensions (indirect callee, pair result, indirect result).
        pub fn extended(c: @This()) bool {
            return c.indirect or c.sret or c.dst2 != no_vreg or c.tls;
        }
    },
    /// Address of frame slot `index` (`Func.slots`).
    slot: struct { dst: VReg, index: u32 },
    /// Address of symbol `sym` (`Func.symbols`) plus `addend`.
    addr: struct { dst: VReg, sym: u32, addend: i32 = 0 },
    /// Entry of a landing pad (the first op of a block named by `call.unwind`): `dst` is the
    /// exception object the personality passes (x0 / rax). `catch_all` stops the unwinding
    /// here; otherwise the pad is a cleanup that resumes it.
    landingpad: struct { dst: VReg, catch_all: bool = false },
    int: struct { op: IntOp, dst: VReg, a: VReg, b: VReg },
    un: struct { op: UnOp, ty: Type = .i64, dst: VReg, src: VReg },
    /// Integer comparison into 0/1; `w32` compares the low 32 bits.
    cmp: struct { cond: CondCode, w32: bool = false, dst: VReg, a: VReg, b: VReg },
    /// Machine vector ops (`vec_ops`); every vector operand and result is a v2i64.
    vconst: struct { dst: VReg, lo: u64, hi: u64 },
    vun: struct { op: vec_ops.Un, ty: vec_ops.Lane, lane: u8 = 0, dst: VReg, src: VReg },
    vbin: struct { op: vec_ops.Bin, ty: vec_ops.Lane, lane: u8 = 0, dst: VReg, a: VReg, b: VReg },
    vshuf: struct { dst: VReg, a: VReg, b: VReg, mask: [16]u8 },
    vsel: struct { dst: VReg, c: VReg, a: VReg, b: VReg },
    /// `c != 0 ? a : b` (both of `ty`, which is scalar).
    sel: struct { ty: Type = .i64, dst: VReg, c: VReg, a: VReg, b: VReg },
    /// `load` / `store` at `base + index + disp` (64-bit address arithmetic).
    loadx: struct { dst: VReg, base: VReg, index: VReg, disp: i32, ty: Type = .i64, width: Width = .w64, signed: bool = false, site: u32 = 0 },
    storex: struct { base: VReg, index: VReg, disp: i32, src: VReg, ty: Type = .i64, width: Width = .w64, site: u32 = 0 },
    br: u32,
    /// `w32` compares the low 32 bits.
    cbr: struct { cond: CondCode, a: VReg, b: VReg, then: u32, @"else": u32, w32: bool = false },
    /// `br` with block arguments.
    bra: struct { target: u32, args: []const VReg },
    /// `cbr` with block arguments on each edge.
    cbra: struct { cond: CondCode, a: VReg, b: VReg, then: u32, @"else": u32, then_args: []const VReg, else_args: []const VReg },
    /// Goes to `targets[min(index, targets.len - 1)]`, with the low 32 bits of `index` read as unsigned: the last
    /// target is the default. No target has block parameters.
    brtable: struct { index: VReg, targets: []const u32 },
    ret: VReg,
    /// Returns a pair (`Func.ret2_ty`): `a` and `b` in the result registers of their classes.
    ret2: struct { a: VReg, b: VReg },

    pub fn isTerminator(o: Op) bool {
        return switch (o) {
            .br, .cbr, .bra, .cbra, .brtable, .ret, .ret2 => true,
            else => false,
        };
    }
    pub fn def(o: Op) ?VReg {
        return switch (o) {
            inline .@"const", .copy, .arith, .load, .call, .fconst, .typed, .fcmp, .cvt, .splat, .extract, .slot, .addr, .landingpad, .int, .un, .cmp, .sel, .loadx, .vconst, .vun, .vbin, .vshuf, .vsel => |x| x.dst,
            else => null,
        };
    }
    /// Number of vregs `uses` reports (at most `max_args` except for `bra`/`cbra`).
    pub fn numUses(o: Op) usize {
        return switch (o) {
            .@"const", .br, .fconst, .slot, .addr, .landingpad, .vconst => 0,
            .copy, .load, .cvt, .splat, .extract, .brtable, .ret, .un, .vun => 1,
            .arith, .typed, .fcmp, .store, .cbr, .ret2, .int, .cmp, .loadx, .vbin, .vshuf => 2,
            .sel, .storex, .vsel => 3,
            .call => |x| x.args.len,
            .bra => |x| x.args.len,
            .cbra => |x| 2 + x.then_args.len + x.else_args.len,
        };
    }
    /// Writes used vregs into `buf` (at least `numUses()` long; `[max_args]VReg` suffices
    /// except for `bra`/`cbra` with many arguments), returns the slice.
    pub fn uses(o: Op, buf: []VReg) []const VReg {
        std.debug.assert(buf.len >= o.numUses());
        return switch (o) {
            .@"const", .br, .fconst, .slot, .addr, .landingpad, .vconst => buf[0..0],
            inline .typed, .int, .cmp, .vbin, .vshuf => |x| blk: {
                buf[0] = x.a;
                buf[1] = x.b;
                break :blk buf[0..2];
            },
            inline .sel, .vsel => |x| blk: {
                buf[0] = x.c;
                buf[1] = x.a;
                buf[2] = x.b;
                break :blk buf[0..3];
            },
            .brtable => |x| blk: {
                buf[0] = x.index;
                break :blk buf[0..1];
            },
            .loadx => |x| blk: {
                buf[0] = x.base;
                buf[1] = x.index;
                break :blk buf[0..2];
            },
            .storex => |x| blk: {
                buf[0] = x.base;
                buf[1] = x.index;
                buf[2] = x.src;
                break :blk buf[0..3];
            },
            .fcmp => |x| blk: {
                buf[0] = x.a;
                buf[1] = x.b;
                break :blk buf[0..2];
            },
            inline .cvt, .splat, .extract, .un, .vun => |x| blk: {
                buf[0] = x.src;
                break :blk buf[0..1];
            },
            .copy => |x| blk: {
                buf[0] = x.src;
                break :blk buf[0..1];
            },
            .arith => |x| blk: {
                buf[0] = x.a;
                buf[1] = x.b;
                break :blk buf[0..2];
            },
            .load => |x| blk: {
                buf[0] = x.base;
                break :blk buf[0..1];
            },
            .store => |x| blk: {
                buf[0] = x.base;
                buf[1] = x.src;
                break :blk buf[0..2];
            },
            .call => |x| blk: {
                for (x.args, 0..) |a, i| buf[i] = a;
                break :blk buf[0..x.args.len];
            },
            .cbr => |x| blk: {
                buf[0] = x.a;
                buf[1] = x.b;
                break :blk buf[0..2];
            },
            .bra => |x| blk: {
                for (x.args, 0..) |a, i| buf[i] = a;
                break :blk buf[0..x.args.len];
            },
            .cbra => |x| blk: {
                buf[0] = x.a;
                buf[1] = x.b;
                for (x.then_args, 2..) |a, i| buf[i] = a;
                for (x.else_args, 2 + x.then_args.len..) |a, i| buf[i] = a;
                break :blk buf[0 .. 2 + x.then_args.len + x.else_args.len];
            },
            .ret => |v| blk: {
                buf[0] = v;
                break :blk buf[0..1];
            },
            .ret2 => |x| blk: {
                buf[0] = x.a;
                buf[1] = x.b;
                break :blk buf[0..2];
            },
        };
    }
};

/// Operand layout of one `Op` tag, for walks that need the vregs of an op and not its kind:
/// they read the operands through `shapes` instead of a `switch` on the tag (a branch that
/// is mispredicted on most ops of mixed code).
pub const Shape = struct {
    /// Byte offsets of the used vregs in the payload (`nuses` of them are valid).
    use: [3]u8 = .{ 0, 0, 0 },
    /// Byte offset of the defined vreg in the payload (when `has_def`).
    def: u8 = 0,
    nuses: u8 = 0,
    has_def: bool = false,
    /// Variable operand list (`call`, `bra`, `cbra`): not described here.
    list: bool = false,
    /// Neither a terminator nor a `list` op: `verify` only range-checks its vregs, the four
    /// at the offsets `check` (an op with fewer repeats one of them).
    plain: bool = false,
    check: [4]u8 = .{ 0, 0, 0, 0 },
    /// False for the float and vector ops and the ops only the typed compilers know (`Func.isIntOnly`).
    int: bool = true,
    /// Byte offset of the memory type of `load` / `store` in the payload, else `no_ty`.
    ty: u8 = no_ty,

    pub const no_ty = 0xFF;

    /// Address of the payload of `o`. Every field of a union starts there; `ret` is a bare
    /// vreg, so the compiler's own layout gives the address for any active tag.
    inline fn payload(o: *const Op) [*]const u8 {
        const field: *align(1) const VReg = @ptrCast(o);
        const parent: *align(1) const Op = @fieldParentPtr("ret", field);
        return @as([*]const u8, @ptrCast(o)) + (@intFromPtr(o) -% @intFromPtr(parent));
    }
    /// The vreg at payload offset `off` of `o`.
    pub inline fn vreg(o: *const Op, off: u8) VReg {
        return @as(*align(1) const VReg, @ptrCast(payload(o) + off)).*;
    }
    /// The memory type at payload offset `off` of `o` (`ty`).
    pub inline fn typeAt(o: *const Op, off: u8) Type {
        return @as(*align(1) const Type, @ptrCast(payload(o) + off)).*;
    }
    /// The shape of `o`. Safe builds compare it with `Op.uses` / `Op.def` on every op.
    pub inline fn of(o: *const Op) *const Shape {
        const sh = &shapes[@backingInt(std.meta.activeTag(o.*))];
        if (std.debug.runtime_safety and !sh.list) {
            var buf: [3]VReg = undefined;
            const us = o.uses(&buf);
            std.debug.assert(us.len == sh.nuses);
            for (us, sh.use[0..us.len]) |u, off| std.debug.assert(u == vreg(o, off));
            std.debug.assert((o.def() != null) == sh.has_def);
            if (o.def()) |d| std.debug.assert(d == vreg(o, sh.def));
        }
        return sh;
    }
};
/// `shapes[@intFromEnum(tag)]`. Uses are in the order of `Op.uses`.
pub const shapes = blk: {
    const info = @typeInfo(Op).@"union";
    var table: [info.field_names.len]Shape = undefined;
    for (info.field_names, info.field_types, 0..) |name_, P, i| {
        std.debug.assert(@backingInt(@field(std.meta.Tag(Op), name_)) == i);
        var sh: Shape = .{};
        if (std.mem.eql(u8, name_, "ret")) {
            sh.nuses = 1;
        } else if (@typeInfo(P) == .@"struct") {
            if (@hasField(P, "args") or @hasField(P, "then_args")) {
                sh.list = true;
            } else {
                for ([_][]const u8{ "base", "index", "src", "c", "a", "b" }) |name| if (@hasField(P, name)) {
                    sh.use[sh.nuses] = @offsetOf(P, name);
                    sh.nuses += 1;
                };
                if (@hasField(P, "dst")) {
                    sh.def = @offsetOf(P, "dst");
                    sh.has_def = true;
                }
            }
        }
        const tag = @field(std.meta.Tag(Op), name_);
        // A slot's `index` is no vreg.
        if (tag == .slot) sh.nuses = 0;
        sh.plain = !sh.list and switch (tag) {
            .br, .cbr, .bra, .cbra, .brtable, .ret, .ret2 => false,
            else => true,
        };
        if (sh.plain) {
            var offs: [4]u8 = undefined;
            var k = 0;
            for (sh.use[0..sh.nuses]) |off| {
                offs[k] = off;
                k += 1;
            }
            if (sh.has_def) {
                offs[k] = sh.def;
                k += 1;
            }
            std.debug.assert(k != 0);
            for (&sh.check, 0..) |*c, j| c.* = offs[if (j < k) j else 0];
        }
        sh.int = switch (tag) {
            .fconst, .typed, .fcmp, .cvt, .splat, .extract, .int, .un, .cmp, .sel, .loadx, .storex, .vconst, .vun, .vbin, .vshuf, .vsel, .brtable => false,
            else => true,
        };
        sh.ty = switch (tag) {
            .load, .store => @offsetOf(P, "ty"),
            else => Shape.no_ty,
        };
        table[i] = sh;
    }
    break :blk table;
};
pub const Block = struct {
    name: []const u8,
    ops: std.ArrayList(Op) = .empty,
    /// Block parameters (assigned by incoming `bra`/`cbra` edges).
    params: []const VReg = &.{},
};

pub const Func = struct {
    arena: std.heap.ArenaAllocator,
    name: []const u8 = "",
    params: u32 = 0,
    num_vregs: u32 = 0,
    blocks: std.ArrayList(Block) = .empty,
    /// Types of the parameters (empty: all i64) and of the result (`ret`).
    param_types: []const Type = &.{},
    /// Empty for the legacy ABI; otherwise one entry per parameter, including sret.
    param_abi: []const ArgAbi = &.{},
    /// Explicit opt-in for existing 128-bit vector values crossing the AArch64 ABI.
    vector_abi: bool = false,
    /// Optional VReg-indexed opaque shapes; missing trailing entries are null.
    /// The carrier is v2i64; a shape is never inferred from the carrier alone.
    vector_shapes: []const ?VectorShape = &.{},
    ret_shape: ?VectorShape = null,
    ret_ty: Type = .i64,
    /// Second result type: the function returns pairs (`ret2`).
    ret2_ty: ?Type = null,
    /// Parameter v0 is the indirect-result address (AArch64: it arrives in x8).
    sret_param: bool = false,
    /// The personality routine of the landing pads (`Func.symbols` index, or `no_sym`).
    personality: u32 = no_sym,
    /// Source files and positions (DWARF line tables of object files).
    files: std.ArrayList([]const u8) = .empty,
    /// The file `file` found last (a `files` index).
    last_file: u32 = 0,
    locs: std.ArrayList(Loc) = .empty,
    /// Frame slots (`slot`) and symbols (`addr`, `call @sym`).
    slots: std.ArrayList(Slot) = .empty,
    symbols: std.ArrayList(Symbol) = .empty,

    pub fn init(gpa: std.mem.Allocator) Func {
        return .{ .arena = std.heap.ArenaAllocator.init(gpa) };
    }
    pub fn deinit(f: *Func) void {
        f.arena.deinit();
    }
    pub fn alloc(f: *Func) std.mem.Allocator {
        return f.arena.allocator();
    }

    // ---- IrBuilder-style API ----------------------------------------------------------
    pub fn newVReg(f: *Func) VReg {
        f.num_vregs += 1;
        return f.num_vregs - 1;
    }
    /// Type of parameter `i`.
    pub fn paramType(f: *const Func, i: usize) Type {
        return if (i < f.param_types.len) f.param_types[i] else .i64;
    }
    pub fn paramAbi(f: *const Func, i: usize) ArgAbi {
        return if (i < f.param_abi.len) f.param_abi[i] else .{};
    }

    pub fn hasVectorShapes(f: *const Func) bool {
        return f.vector_shapes.len != 0 or f.ret_shape != null;
    }
    pub fn vectorShape(f: *const Func, v: VReg) ?VectorShape {
        return if (v < f.vector_shapes.len) f.vector_shapes[v] else null;
    }

    /// True if this function explicitly requests the new argument ABI metadata.
    pub fn hasArgAbi(f: *const Func) bool {
        for (f.param_abi) |a| if (a.narrow()) return true;
        for (f.blocks.items) |b| for (b.ops.items) |o| if (o == .call) {
            for (o.call.arg_abi) |a| if (a.narrow()) return true;
        };
        return false;
    }

    /// Declares a frame slot, returns its index.
    pub fn addSlot(f: *Func, s: Slot) !u32 {
        try f.slots.append(f.alloc(), s);
        return @intCast(f.slots.items.len - 1);
    }
    /// Index of the symbol `name` (added on first use; `direct` is sticky once set).
    pub fn symbol(f: *Func, name: []const u8, direct: bool) !u32 {
        for (f.symbols.items, 0..) |*s, i| if (std.mem.eql(u8, s.name, name)) {
            s.direct = s.direct or direct;
            return @intCast(i);
        };
        try f.symbols.append(f.alloc(), .{ .name = try f.alloc().dupe(u8, name), .direct = direct });
        return @intCast(f.symbols.items.len - 1);
    }
    /// Index of source file `name` in `files` (added on first use). Positions in a row are mostly in the file of
    /// the one before, which is looked at first.
    pub fn file(f: *Func, name: []const u8) !u32 {
        if (f.last_file < f.files.items.len and std.mem.eql(u8, f.files.items[f.last_file], name)) return f.last_file;
        for (f.files.items, 0..) |n, i| if (std.mem.eql(u8, n, name)) {
            f.last_file = @intCast(i);
            return f.last_file;
        };
        try f.files.append(f.alloc(), try f.alloc().dupe(u8, name));
        f.last_file = @intCast(f.files.items.len - 1);
        return f.last_file;
    }
    /// The next op emitted into `block` is at line `line` of file `name`, column `column` (0: none).
    pub fn addLoc(f: *Func, block: u32, name: []const u8, line: u32, column: u32) !void {
        const fi = try f.file(name);
        try f.locs.append(f.alloc(), .{ .block = block, .op = @intCast(f.blocks.items[block].ops.items.len), .file = fi, .line = line, .column = column });
    }
    /// True if `f` uses an op or a signature that only object code supports (header comment).
    pub fn needsObject(f: *const Func) bool {
        // Source positions name ops: passes that move ops would invalidate them.
        if (f.locs.items.len != 0) return true;
        if (f.ret_ty != .i64 or f.slots.items.len != 0 or f.symbols.items.len != 0) return true;
        if (f.ret2_ty != null or f.sret_param or f.personality != no_sym or f.param_abi.len != 0 or f.vector_abi or f.hasVectorShapes()) return true;
        for (f.param_types) |pt| if (pt != .i64) return true;
        return f.hasObjectOps();
    }
    /// True if `f` has an op the optimizer passes do not know: they would drop what it says beyond the JIT subset
    /// (the width of a load, for one).
    pub fn hasObjectOps(f: *const Func) bool {
        for (f.blocks.items) |b| for (b.ops.items) |o| switch (o) {
            .slot, .addr, .landingpad => return true,
            .call => |x| if (x.sym != no_sym or x.ret_ty != .i64 or x.extended() or x.unwind != no_block or x.arg_abi.len != 0) return true,
            // The passes merge, forward, hoist and delete memory accesses; a volatile one must stay as written.
            inline .load, .store => |x| if (x.width != .w64 or x.@"volatile" or x.site != 0) return true,
            .ret2 => return true,
            // The passes do not know these.
            .int, .un, .cmp, .sel, .loadx, .storex, .vconst, .vun, .vbin, .vshuf, .vsel, .brtable => return true,
            .cbr => |x| if (x.w32) return true,
            else => {},
        };
        return false;
    }
    pub fn addBlock(f: *Func, name: []const u8) !u32 {
        try f.blocks.append(f.alloc(), .{ .name = try f.alloc().dupe(u8, name) });
        return @intCast(f.blocks.items.len - 1);
    }
    pub fn emit(f: *Func, block: u32, op: Op) !void {
        // Argument limits as in `verify`; `num_vregs = v + 1` must not overflow.
        switch (op) {
            .call => |c| if (c.args.len > max_args) return error.TooManyArgs,
            .bra => |c| if (c.args.len > max_edge_args) return error.TooManyArgs,
            .cbra => |c| if (c.then_args.len > max_edge_args or c.else_args.len > max_edge_args) return error.TooManyArgs,
            else => {},
        }
        var buf: [max_args]VReg = undefined;
        const used: [3][]const VReg = switch (op) {
            .bra => |x| .{ x.args, &.{}, &.{} },
            .cbra => |x| .{ &.{ x.a, x.b }, x.then_args, x.else_args },
            else => .{ op.uses(&buf), &.{}, &.{} },
        };
        var hi: VReg = 0;
        for (used) |us| for (us) |u| {
            if (u == std.math.maxInt(VReg)) return error.BadVReg;
            hi = @max(hi, u + 1);
        };
        if (op.def()) |d| if (d == std.math.maxInt(VReg)) return error.BadVReg;
        try f.blocks.items[block].ops.append(f.alloc(), op);
        if (op.def()) |d| f.num_vregs = @max(f.num_vregs, d + 1);
        if (op == .call and op.call.dst2 != no_vreg) f.num_vregs = @max(f.num_vregs, op.call.dst2 + 1);
        f.num_vregs = @max(f.num_vregs, hi);
    }

    pub const VerifyError = error{ EmptyFunction, MissingTerminator, TerminatorNotLast, BadBlock, BadVReg, TooManyArgs, ArgCountMismatch, MultipleDefs, BadSlot, BadSymbol, BadWidth, BadPad, BadLoc, BadTls };
    /// Structural checks: every block ends with exactly one terminator, branch targets exist,
    /// vregs are in range, calls carry at most `max_args` and edges `max_edge_args` arguments.
    pub fn verify(f: *const Func) VerifyError!void {
        if (f.blocks.items.len == 0) return error.EmptyFunction;
        const n = f.num_vregs;
        for (f.blocks.items) |b| {
            const ops = b.ops.items;
            if (ops.len == 0 or !ops[ops.len - 1].isTerminator()) return error.MissingTerminator;
            for (ops, 0..) |*o, oi| {
                const sh = Shape.of(o);
                if (sh.plain) {
                    // All in range iff the largest is: no branch on the kind of op.
                    if (@max(Shape.vreg(o, sh.check[0]), Shape.vreg(o, sh.check[1]), Shape.vreg(o, sh.check[2]), Shape.vreg(o, sh.check[3])) >= n) return error.BadVReg;
                    continue;
                }
                switch (o.*) {
                    inline .call, .br, .cbr, .bra, .cbra, .brtable, .ret, .ret2 => |x, tag| try f.checkSpecial(tag, x, oi == ops.len - 1),
                    else => unreachable,
                }
            }
        }
        return f.checkParams();
    }

    /// Structural checks of the ops that are not `Shape.plain`: `call` and the terminators.
    inline fn checkSpecial(f: *const Func, comptime tag: std.meta.Tag(Op), x: anytype, at_end: bool) VerifyError!void {
        const n = f.num_vregs;
        const fb = f.blocks.items;
        const all = struct {
            inline fn f_(vs: []const VReg, n_: u32) bool {
                for (vs) |v| if (v >= n_) return false;
                return true;
            }
        }.f_;
        if (tag != .call and !at_end) return error.TerminatorNotLast;
        switch (tag) {
            .call => {
                if (x.args.len > max_args) return error.TooManyArgs;
                if (!all(x.args, n) or x.dst >= n) return error.BadVReg;
                if (x.dst2 != no_vreg and (x.dst2 >= n or x.dst2 == x.dst)) return error.BadVReg;
                // The callee address and the indirect-result address are operands.
                if (x.args.len < @as(usize, @intFromBool(x.indirect)) + @intFromBool(x.sret)) return error.ArgCountMismatch;
                if (x.arg_abi.len != 0 and x.arg_abi.len != x.params().len) return error.ArgCountMismatch;
                if (x.sret and x.argAbi(0).narrow()) return error.BadWidth;
                for (x.arg_abi) |a| if (a.signed and !a.narrow()) return error.BadWidth;
                if (x.unwind != no_block and x.unwind >= fb.len) return error.BadBlock;
                if (x.tls) {
                    if (x.args.len != 0 or x.indirect or x.sret or x.dst2 != no_vreg) return error.ArgCountMismatch;
                    if (x.sym == no_sym) return error.BadSymbol;
                    if (x.ret_ty != .i64 or x.unwind != no_block) return error.BadTls;
                }
            },
            .br => {
                if (x >= fb.len) return error.BadBlock;
                if (fb[x].params.len != 0) return error.ArgCountMismatch;
            },
            .cbr => {
                if (x.then >= fb.len or x.@"else" >= fb.len) return error.BadBlock;
                if (fb[x.then].params.len != 0 or fb[x.@"else"].params.len != 0) return error.ArgCountMismatch;
                if (x.a >= n or x.b >= n) return error.BadVReg;
            },
            .bra => {
                if (x.target >= fb.len) return error.BadBlock;
                if (x.args.len > max_edge_args) return error.TooManyArgs;
                if (x.args.len != fb[x.target].params.len) return error.ArgCountMismatch;
                if (!all(x.args, n)) return error.BadVReg;
            },
            .cbra => {
                if (x.then >= fb.len or x.@"else" >= fb.len) return error.BadBlock;
                if (x.then_args.len > max_edge_args or x.else_args.len > max_edge_args) return error.TooManyArgs;
                if (x.then_args.len != fb[x.then].params.len or
                    x.else_args.len != fb[x.@"else"].params.len) return error.ArgCountMismatch;
                if (x.a >= n or x.b >= n or !all(x.then_args, n) or !all(x.else_args, n)) return error.BadVReg;
            },
            .brtable => {
                if (x.targets.len == 0) return error.ArgCountMismatch;
                for (x.targets) |tg| {
                    if (tg >= fb.len) return error.BadBlock;
                    if (fb[tg].params.len != 0) return error.ArgCountMismatch;
                }
                if (x.index >= n) return error.BadVReg;
            },
            .ret => {
                if (x >= n) return error.BadVReg;
                if (f.ret2_ty != null) return error.ArgCountMismatch;
            },
            .ret2 => {
                if (x.a >= n or x.b >= n) return error.BadVReg;
                if (f.ret2_ty == null) return error.ArgCountMismatch;
            },
            else => comptime unreachable,
        }
    }

    /// The range checks of `verify` after its walk: block and function parameters.
    fn checkParams(f: *const Func) VerifyError!void {
        const n = f.num_vregs;
        for (f.blocks.items) |b| for (b.params) |p| if (p >= n) return error.BadVReg;
        if (f.params > n and f.params > 0) return error.BadVReg;
        if (f.param_types.len != 0 and f.param_types.len != f.params) return error.ArgCountMismatch;
        if (f.param_abi.len != 0 and f.param_abi.len != f.params) return error.ArgCountMismatch;
        if (f.sret_param and f.paramAbi(0).narrow()) return error.BadWidth;
        for (f.param_abi, 0..) |a, i| if ((a.signed and !a.narrow()) or (a.narrow() and f.paramType(i) != .i64)) return error.BadWidth;
        if (f.sret_param and (f.params == 0 or f.paramType(0) != .i64)) return error.ArgCountMismatch;
        var total: u64 = 0;
        for (f.slots.items) |s| {
            if (s.@"align" == 0 or s.@"align" > max_slot_align or !std.math.isPowerOfTwo(s.@"align")) return error.BadSlot;
            total = std.mem.alignForward(u64, total, s.@"align") + s.size;
        }
        if (total > max_slot_bytes) return error.BadSlot;
        const ns = f.slots.items.len;
        const nsym = f.symbols.items.len;
        if (f.personality != no_sym and f.personality >= nsym) return error.BadSymbol;
        const fb = f.blocks.items;
        var prev: ?Loc = null;
        for (f.locs.items) |l| {
            if (l.block >= fb.len or l.op >= fb[l.block].ops.items.len or l.file >= f.files.items.len) return error.BadLoc;
            if (prev) |p| if (l.block < p.block or (l.block == p.block and l.op < p.op)) return error.BadLoc;
            prev = l;
        }
        for (fb, 0..) |b, bi| for (b.ops.items, 0..) |o, oi| switch (o) {
            .slot => |x| if (x.index >= ns) return error.BadSlot,
            .addr => |x| if (x.sym >= nsym) return error.BadSymbol,
            .call => |x| {
                if (x.sym != no_sym and x.sym >= nsym) return error.BadSymbol;
                // A pad needs a personality to be entered, and starts with `landingpad`.
                if (x.unwind != no_block and (f.personality == no_sym or !isPad(fb[x.unwind]))) return error.BadPad;
            },
            .load => |x| if (x.width != .w64 and x.ty != .i64) return error.BadWidth,
            .store => |x| if (x.width != .w64 and x.ty != .i64) return error.BadWidth,
            // Only at the start of a parameterless block other than the entry.
            .landingpad => if (oi != 0 or bi == 0 or b.params.len != 0) return error.BadPad,
            // Pads are entered by the unwinder only.
            .br => |tg| if (isPad(fb[tg])) return error.BadPad,
            inline .cbr, .cbra => |x| if (isPad(fb[x.then]) or isPad(fb[x.@"else"])) return error.BadPad,
            .bra => |x| if (isPad(fb[x.target])) return error.BadPad,
            .brtable => |x| for (x.targets) |tg| if (isPad(fb[tg])) return error.BadPad,
            else => {},
        };
    }

    fn isPad(b: Block) bool {
        return b.ops.items.len != 0 and b.ops.items[0] == .landingpad;
    }

    /// True if some call has a landing pad.
    pub fn hasPads(f: *const Func) bool {
        for (f.blocks.items) |b| for (b.ops.items) |o| if (o == .call and o.call.unwind != no_block) return true;
        return false;
    }

    /// Checks (after `verify`) that no vreg is live into a landing pad: the unwinder restores
    /// only the frame, so a pad reads nothing but its exception object and memory. Liveness
    /// follows the branch edges (pads have no others).
    pub fn checkPads(f: *const Func, gpa: std.mem.Allocator) error{ OutOfMemory, PadLiveIn }!void {
        const nb = f.blocks.items.len;
        const n: usize = f.num_vregs;
        const Set = std.DynamicBitSetUnmanaged;
        const live = try gpa.alloc(Set, nb);
        defer gpa.free(live);
        var done: usize = 0;
        defer for (live[0..done]) |*s| s.deinit(gpa);
        while (done < nb) : (done += 1) live[done] = try Set.initEmpty(gpa, n);
        var cur = try Set.initEmpty(gpa, n);
        defer cur.deinit(gpa);
        var buf: [max_args]VReg = undefined;
        var changed = true;
        while (changed) {
            changed = false;
            var bi = nb;
            while (bi > 0) {
                bi -= 1;
                const b = f.blocks.items[bi];
                cur.unsetAll();
                const ops = b.ops.items;
                // Live out: live into each successor (stored without its parameters), plus
                // the edge arguments.
                switch (ops[ops.len - 1]) {
                    .br => |tg| unionLive(&cur, live, tg, &.{}),
                    .bra => |x| unionLive(&cur, live, x.target, x.args),
                    .cbr => |x| {
                        unionLive(&cur, live, x.then, &.{});
                        unionLive(&cur, live, x.@"else", &.{});
                    },
                    .cbra => |x| {
                        unionLive(&cur, live, x.then, x.then_args);
                        unionLive(&cur, live, x.@"else", x.else_args);
                    },
                    .brtable => |x| for (x.targets) |tg| unionLive(&cur, live, tg, &.{}),
                    else => {},
                }
                var oi = ops.len;
                while (oi > 0) {
                    oi -= 1;
                    const o = ops[oi];
                    if (o.def()) |d| cur.unset(d);
                    if (o == .call and o.call.dst2 != no_vreg) cur.unset(o.call.dst2);
                    switch (o) {
                        .bra, .cbra => {},
                        else => for (o.uses(&buf)) |u| cur.set(u),
                    }
                    if (o == .cbra) {
                        cur.set(o.cbra.a);
                        cur.set(o.cbra.b);
                    }
                }
                for (b.params) |p| cur.unset(p);
                if (!cur.eql(live[bi])) {
                    live[bi].unsetAll();
                    live[bi].setUnion(cur);
                    changed = true;
                }
            }
        }
        for (f.blocks.items, live) |b, l| if (isPad(b) and l.count() != 0) return error.PadLiveIn;
    }
    fn unionLive(cur: *std.DynamicBitSetUnmanaged, live: []const std.DynamicBitSetUnmanaged, tg: u32, args: []const VReg) void {
        cur.setUnion(live[tg]);
        for (args) |a| cur.set(a);
    }

    /// `verify` plus SSA form: every vreg is defined once (function parameters, block
    /// parameters and instruction results count as definitions).
    pub fn verifySsa(f: *const Func, gpa: std.mem.Allocator) (VerifyError || error{OutOfMemory})!void {
        try f.verify();
        const seen = try gpa.alloc(bool, f.num_vregs);
        defer gpa.free(seen);
        @memset(seen, false);
        for (0..f.params) |i| seen[i] = true;
        for (f.blocks.items) |b| {
            for (b.params) |p| {
                if (seen[p]) return error.MultipleDefs;
                seen[p] = true;
            }
            for (b.ops.items) |o| if (o.def()) |d| {
                if (seen[d]) return error.MultipleDefs;
                seen[d] = true;
            };
        }
    }

    /// True if the function only uses untyped (i64) operations (what the compilers support).
    pub fn isIntOnly(f: *const Func) bool {
        if (f.needsObject()) return false;
        for (f.blocks.items) |b| for (b.ops.items) |*o| {
            const sh = Shape.of(o);
            if (!sh.int) return false;
            if (sh.ty != Shape.no_ty and Shape.typeAt(o, sh.ty) != .i64) return false;
        };
        return true;
    }

    pub const TypeError = error{ TypeMismatch, OutOfMemory };
    /// Infers the type of every vreg (parameters i64, `copy`/block parameters from their
    /// sources, a never-defined vreg i64) and checks operand types. Returns `types[v]` (caller
    /// frees with `gpa`).
    pub fn typeCheck(f: *const Func, gpa: std.mem.Allocator) TypeError![]Type {
        return f.checkWalk(gpa, false, true);
    }

    /// `verify` followed by `typeCheck`, with the same result and the same error. A function
    /// without block parameters is checked in a single walk over its ops.
    pub fn verifyTypeCheck(f: *const Func, gpa: std.mem.Allocator) (VerifyError || TypeError)![]Type {
        // The walk types parameters and edge arguments before `verify`'s trailing range checks.
        if (f.params <= f.num_vregs and !f.hasBlockParams()) {
            if (f.checkWalk(gpa, true, true)) |types| return types else |e| switch (e) {
                // A structural error later in the function takes precedence.
                error.TypeMismatch, error.OutOfMemory => {
                    try f.verify();
                    return e;
                },
                else => return e,
            }
        }
        try f.verify();
        return f.typeCheck(gpa);
    }

    /// One walk over the ops for `verify` (`V`), `typeCheck` (`T`) or both. Per op, the
    /// structural checks come first: the type rules index by vreg and block.
    fn checkWalk(f: *const Func, gpa: std.mem.Allocator, comptime V: bool, comptime T: bool) !if (T) []Type else void {
        const nb = f.blocks.items.len;
        if (V and nb == 0) return error.EmptyFunction;
        const n = f.num_vregs;
        const ty: []?Type = if (T) try gpa.alloc(?Type, @max(n, 1)) else &.{};
        defer if (T) gpa.free(ty);
        // Validate known operands during inference. For forward references retain one
        // type constraint per vreg, then check it after the copy/edge fixpoint.
        const required: []?Type = if (T) try gpa.alloc(?Type, ty.len) else &.{};
        defer if (T) gpa.free(required);
        if (T) {
            @memset(ty, null);
            @memset(required, null);
            for (0..f.params) |i| ty[i] = f.paramType(i);
        }
        const set = struct {
            fn f_(t_: []?Type, v: VReg, want: Type) error{TypeMismatch}!bool {
                if (t_[v]) |have| {
                    if (have != want) return error.TypeMismatch;
                    return false;
                }
                t_[v] = want;
                return true;
            }
        }.f_;
        // Defs with fixed types in one pass; copies / block arguments whose source is not
        // typed yet go to a worklist that is iterated to a fixpoint (types only flow from
        // source to destination, and every constraint is an equality, so the order does not
        // change the result or whether there is a mismatch).
        const Pending = struct { b: u32, i: u32 };
        var work: std.ArrayList(Pending) = .empty;
        defer if (T) work.deinit(gpa);
        const flow = struct {
            /// Propagates what it can; true if some source is still untyped.
            fn edge(t_: []?Type, fb: []const Block, args: []const VReg, target: u32, ch: *bool) error{TypeMismatch}!bool {
                var open = false;
                for (args, fb[target].params) |a, p| if (t_[a]) |at| {
                    if (try set(t_, p, at)) ch.* = true;
                } else {
                    open = true;
                };
                return open;
            }
            fn op(t_: []?Type, fb: []const Block, o: *const Op, ch: *bool) error{TypeMismatch}!bool {
                return switch (o.*) {
                    .copy => |x| if (t_[x.src]) |st| blk: {
                        if (try set(t_, x.dst, st)) ch.* = true;
                        break :blk false;
                    } else true,
                    .bra => |x| try edge(t_, fb, x.args, x.target, ch),
                    .cbra => |x| blk: {
                        const a = try edge(t_, fb, x.then_args, x.then, ch);
                        const b = try edge(t_, fb, x.else_args, x.@"else", ch);
                        break :blk a or b;
                    },
                    else => false,
                };
            }
        };
        const C = struct {
            inline fn is(types: []const ?Type, need: []?Type, v: VReg, want: Type) error{TypeMismatch}!void {
                if (types[v]) |have| {
                    if (have != want) return error.TypeMismatch;
                } else {
                    _ = try set(need, v, want);
                }
            }
        };
        var ch = false;
        for (f.blocks.items, 0..) |b, bi| {
            if (V and (b.ops.items.len == 0 or !b.ops.items[b.ops.items.len - 1].isTerminator())) return error.MissingTerminator;
            const last = b.ops.items.len -% 1;
            for (b.ops.items, 0..) |*o, oi| switch (o.*) {
                .@"const" => |x| {
                    if (V and x.dst >= n) return error.BadVReg;
                    if (T) _ = try set(ty, x.dst, .i64);
                },
                .copy => |x| {
                    if (V and (x.src >= n or x.dst >= n)) return error.BadVReg;
                    if (T and try flow.op(ty, f.blocks.items, o, &ch)) try work.append(gpa, .{ .b = @intCast(bi), .i = @intCast(oi) });
                },
                .arith => |x| {
                    if (V and (x.a >= n or x.b >= n or x.dst >= n)) return error.BadVReg;
                    if (T) {
                        _ = try set(ty, x.dst, .i64);
                        try C.is(ty, required, x.a, .i64);
                        try C.is(ty, required, x.b, .i64);
                    }
                },
                .load => |x| {
                    if (V and (x.base >= n or x.dst >= n)) return error.BadVReg;
                    if (T) {
                        _ = try set(ty, x.dst, x.ty);
                        try C.is(ty, required, x.base, .i64);
                    }
                },
                .store => |x| {
                    if (V and (x.base >= n or x.src >= n)) return error.BadVReg;
                    if (T) {
                        try C.is(ty, required, x.base, .i64);
                        try C.is(ty, required, x.src, x.ty);
                    }
                },
                .fconst => |x| {
                    if (V and x.dst >= n) return error.BadVReg;
                    if (T) {
                        _ = try set(ty, x.dst, x.ty);
                        if (x.ty != .f32 and x.ty != .f64) return error.TypeMismatch;
                    }
                },
                .typed => |x| {
                    if (V and (x.a >= n or x.b >= n or x.dst >= n)) return error.BadVReg;
                    if (T) {
                        _ = try set(ty, x.dst, x.ty);
                        if (x.ty == .i64) return error.TypeMismatch;
                        const fl = x.ty.isFloat();
                        switch (x.op) {
                            .div, .min, .max => if (!fl) return error.TypeMismatch,
                            .@"and", .@"or", .xor => if (fl) return error.TypeMismatch,
                            else => {},
                        }
                        try C.is(ty, required, x.a, x.ty);
                        try C.is(ty, required, x.b, x.ty);
                    }
                },
                .fcmp => |x| {
                    if (V and (x.a >= n or x.b >= n or x.dst >= n)) return error.BadVReg;
                    if (T) {
                        if (x.ty == .v2i64) {
                            const shape = f.vectorShape(x.dst) orelse return error.TypeMismatch;
                            if (x.cond != .eq or f.vectorShape(x.a) != shape or f.vectorShape(x.b) != shape) return error.TypeMismatch;
                            _ = try set(ty, x.dst, .v2i64);
                        } else {
                            _ = try set(ty, x.dst, .i64);
                            if (x.ty != .f32 and x.ty != .f64) return error.TypeMismatch;
                        }
                        try C.is(ty, required, x.a, x.ty);
                        try C.is(ty, required, x.b, x.ty);
                    }
                },
                .cvt => |x| {
                    if (V and (x.src >= n or x.dst >= n)) return error.BadVReg;
                    if (T) {
                        _ = try set(ty, x.dst, x.to);
                        const ok = switch (x.to) {
                            .i64 => x.from == .f32 or x.from == .f64,
                            .f32 => x.from == .i64 or x.from == .f64,
                            .f64 => x.from == .i64 or x.from == .f32,
                            else => false,
                        };
                        if (!ok) return error.TypeMismatch;
                        try C.is(ty, required, x.src, x.from);
                    }
                },
                .splat => |x| {
                    if (V and (x.src >= n or x.dst >= n)) return error.BadVReg;
                    if (T) {
                        _ = try set(ty, x.dst, x.ty);
                        if (!x.ty.isVector()) return error.TypeMismatch;
                        try C.is(ty, required, x.src, x.ty.lane());
                    }
                },
                .extract => |x| {
                    if (V and (x.src >= n or x.dst >= n)) return error.BadVReg;
                    if (T) {
                        if (x.all_sign_bits) {
                            if (x.ty != .v2i64 or x.lane != 0 or f.vectorShape(x.src) == null or f.vectorShape(x.dst) != null)
                                return error.TypeMismatch;
                        } else if (!x.ty.isVector() or x.lane >= x.ty.lanes()) return error.TypeMismatch;
                        _ = try set(ty, x.dst, x.ty.lane());
                        try C.is(ty, required, x.src, x.ty);
                    }
                },
                .call => |x| {
                    if (V) try f.checkSpecial(.call, x, oi == last);
                    if (T) {
                        if (x.ret2_ty.isVector() or (x.ret_ty.isVector() and (!f.vector_abi or x.dst2 != no_vreg or x.sret))) return error.TypeMismatch;
                        _ = try set(ty, x.dst, x.ret_ty);
                        if (x.dst2 != no_vreg) _ = try set(ty, x.dst2, x.ret2_ty);
                        // Untyped calls (absolute address, i64 result, in a function without a
                        // typed signature) keep i64 arguments; the others take scalars of any
                        // class (checked after inference). Callee and indirect-result
                        // addresses are i64.
                        if (x.sym == no_sym and x.ret_ty == .i64 and f.param_types.len == 0 and !x.extended() and !f.vector_abi) for (x.args) |arg| try C.is(ty, required, arg, .i64);
                        if (x.indirect) try C.is(ty, required, x.args[0], .i64);
                        if (x.sret) try C.is(ty, required, x.params()[0], .i64);
                    }
                },
                inline .int, .cmp => |x| {
                    if (V and (x.a >= n or x.b >= n or x.dst >= n)) return error.BadVReg;
                    if (T) {
                        _ = try set(ty, x.dst, .i64);
                        try C.is(ty, required, x.a, .i64);
                        try C.is(ty, required, x.b, .i64);
                    }
                },
                .un => |x| {
                    if (V and (x.src >= n or x.dst >= n)) return error.BadVReg;
                    if (T) {
                        if (if (x.op.isInt()) x.ty != .i64 else x.ty != .f32 and x.ty != .f64) return error.TypeMismatch;
                        _ = try set(ty, x.dst, x.op.to(x.ty));
                        try C.is(ty, required, x.src, x.op.from(x.ty));
                    }
                },
                .vconst => |x| {
                    if (V and x.dst >= n) return error.BadVReg;
                    if (T) _ = try set(ty, x.dst, .v2i64);
                },
                .vun => |x| {
                    if (V and (x.src >= n or x.dst >= n)) return error.BadVReg;
                    if (T) {
                        if (!vec_ops.valid(x.op, x.ty, x.lane)) return error.TypeMismatch;
                        _ = try set(ty, x.dst, if (!x.op.toScalar()) .v2i64 else if (x.op == .get_u) laneScalar(x.ty) else .i64);
                        try C.is(ty, required, x.src, if (x.op.fromScalar()) laneScalar(x.ty) else .v2i64);
                    }
                },
                .vbin => |x| {
                    if (V and (x.a >= n or x.b >= n or x.dst >= n)) return error.BadVReg;
                    if (T) {
                        if (!vec_ops.valid(x.op, x.ty, x.lane)) return error.TypeMismatch;
                        _ = try set(ty, x.dst, .v2i64);
                        try C.is(ty, required, x.a, .v2i64);
                        try C.is(ty, required, x.b, if (x.op.isShift()) .i64 else if (x.op == .set) laneScalar(x.ty) else .v2i64);
                    }
                },
                .vshuf => |x| {
                    if (V and (x.a >= n or x.b >= n or x.dst >= n)) return error.BadVReg;
                    if (T) {
                        for (x.mask) |m| if (m >= 32) return error.TypeMismatch;
                        _ = try set(ty, x.dst, .v2i64);
                        try C.is(ty, required, x.a, .v2i64);
                        try C.is(ty, required, x.b, .v2i64);
                    }
                },
                .vsel => |x| {
                    if (V and (x.c >= n or x.a >= n or x.b >= n or x.dst >= n)) return error.BadVReg;
                    if (T) {
                        _ = try set(ty, x.dst, .v2i64);
                        try C.is(ty, required, x.c, .v2i64);
                        try C.is(ty, required, x.a, .v2i64);
                        try C.is(ty, required, x.b, .v2i64);
                    }
                },
                .sel => |x| {
                    if (V and (x.c >= n or x.a >= n or x.b >= n or x.dst >= n)) return error.BadVReg;
                    if (T) {
                        if (x.ty.isVector()) return error.TypeMismatch;
                        _ = try set(ty, x.dst, x.ty);
                        try C.is(ty, required, x.c, .i64);
                        try C.is(ty, required, x.a, x.ty);
                        try C.is(ty, required, x.b, x.ty);
                    }
                },
                .loadx => |x| {
                    if (V and (x.base >= n or x.index >= n or x.dst >= n)) return error.BadVReg;
                    if (T) {
                        if (x.width != .w64 and x.ty != .i64) return error.TypeMismatch;
                        _ = try set(ty, x.dst, x.ty);
                        try C.is(ty, required, x.base, .i64);
                        try C.is(ty, required, x.index, .i64);
                    }
                },
                .storex => |x| {
                    if (V and (x.base >= n or x.index >= n or x.src >= n)) return error.BadVReg;
                    if (T) {
                        if (x.width != .w64 and x.ty != .i64) return error.TypeMismatch;
                        try C.is(ty, required, x.base, .i64);
                        try C.is(ty, required, x.index, .i64);
                        try C.is(ty, required, x.src, x.ty);
                    }
                },
                inline .slot, .addr, .landingpad => |x| {
                    if (V and x.dst >= n) return error.BadVReg;
                    if (T) _ = try set(ty, x.dst, .i64);
                },
                .br => |tg| if (V) try f.checkSpecial(.br, tg, oi == last),
                .cbr => |x| {
                    if (V) try f.checkSpecial(.cbr, x, oi == last);
                    if (T) {
                        try C.is(ty, required, x.a, .i64);
                        try C.is(ty, required, x.b, .i64);
                    }
                },
                .brtable => |x| {
                    if (V) try f.checkSpecial(.brtable, x, oi == last);
                    if (T) try C.is(ty, required, x.index, .i64);
                },
                .bra => |x| {
                    if (V) try f.checkSpecial(.bra, x, oi == last);
                    if (T and try flow.op(ty, f.blocks.items, o, &ch)) try work.append(gpa, .{ .b = @intCast(bi), .i = @intCast(oi) });
                },
                .cbra => |x| {
                    if (V) try f.checkSpecial(.cbra, x, oi == last);
                    if (T) {
                        if (try flow.op(ty, f.blocks.items, o, &ch)) try work.append(gpa, .{ .b = @intCast(bi), .i = @intCast(oi) });
                        try C.is(ty, required, x.a, .i64);
                        try C.is(ty, required, x.b, .i64);
                    }
                },
                .ret => |v| {
                    if (V) try f.checkSpecial(.ret, v, oi == last);
                    if (T) try C.is(ty, required, v, f.ret_ty);
                },
                .ret2 => |x| {
                    if (V) try f.checkSpecial(.ret2, x, oi == last);
                    if (T) {
                        try C.is(ty, required, x.a, f.ret_ty);
                        try C.is(ty, required, x.b, f.ret2_ty orelse Type.i64);
                    }
                },
            };
        }
        if (V) try f.checkParams();
        if (!T) return;
        // Another round only if the previous one typed some vreg.
        ch = true;
        while (ch and work.items.len != 0) {
            ch = false;
            var keep: usize = 0;
            for (work.items) |w| if (try flow.op(ty, f.blocks.items, &f.blocks.items[w.b].ops.items[w.i], &ch)) {
                work.items[keep] = w;
                keep += 1;
            };
            work.items.len = keep;
        }
        // A source still untyped is never defined: it reads as i64 0, so the vreg it is copied
        // or passed into must not be a float or a vector (a compiler would read a register of
        // the wrong class).
        const open = struct {
            fn edge(t_: []const ?Type, fb: []const Block, args: []const VReg, target: u32) bool {
                for (args, fb[target].params) |a, p| if (t_[a] == null and (t_[p] orelse .i64) != .i64) return true;
                return false;
            }
        }.edge;
        for (work.items) |w| if (switch (f.blocks.items[w.b].ops.items[w.i]) {
            .copy => |x| (ty[x.dst] orelse .i64) != .i64,
            .bra => |x| open(ty, f.blocks.items, x.args, x.target),
            .cbra => |x| open(ty, f.blocks.items, x.then_args, x.then) or open(ty, f.blocks.items, x.else_args, x.@"else"),
            else => unreachable,
        }) return error.TypeMismatch;
        const out = try gpa.alloc(Type, @max(n, 1));
        errdefer gpa.free(out);
        for (ty, required, 0..) |t_, need, i| {
            out[i] = t_ orelse .i64; // never defined: reads as i64 0
            if (need) |want| if (out[i] != want) return error.TypeMismatch;
        }
        if (f.hasVectorShapes()) try f.checkVectorShapes(out);
        for (f.param_abi, 0..) |a, i| if (a.narrow() and f.paramType(i) != .i64) return error.TypeMismatch;
        for (f.param_types) |pt| if (pt.isVector() and !f.vector_abi) return error.TypeMismatch;
        if ((f.ret2_ty orelse Type.i64).isVector() or (f.ret_ty.isVector() and (!f.vector_abi or f.sret_param or f.ret2_ty != null))) return error.TypeMismatch;
        for (f.blocks.items) |b| for (b.ops.items) |o| switch (o) {
            .call => |x| {
                for (x.args) |arg| if (out[arg].isVector() and !f.vector_abi) return error.TypeMismatch;
                for (x.params(), 0..) |arg, i| if (x.argAbi(i).narrow() and out[arg] != .i64) return error.TypeMismatch;
            },
            else => {},
        };
        return out;
    }

    /// Opaque transport plus exact integer splat and equal-shape bitwise ops.
    /// No interpretation as legacy lanes, shape-changing copies or CFG edges.
    fn checkVectorShapes(f: *const Func, types: []const Type) TypeError!void {
        if (!f.vector_abi or f.hasBlockEdges() or f.vector_shapes.len > f.num_vregs) return error.TypeMismatch;
        // The result of such a function stays scalar: an indirect result takes x8
        // and a pair x0/x1 and d0/d1, and no result register moves an argument.
        // `typeCheck` refuses a vector half of a pair.
        if (f.sret_param or f.ret2_ty != null) {
            if ((f.sret_param and (f.ret_ty != .i64 or f.ret2_ty != null)) or f.ret_shape != null)
                return error.TypeMismatch;
        }
        if (f.ret_shape != null and f.ret_ty != .v2i64) return error.TypeMismatch;
        var has_shape = f.ret_shape != null;
        for (f.vector_shapes, 0..) |shape, v| if (shape != null) {
            has_shape = true;
            if (types[v] != .v2i64) return error.TypeMismatch;
        };
        if (!has_shape) return error.TypeMismatch;
        // Trailing nulls have no semantics; only explicit shapes serialize.
        for (f.blocks.items) |b| for (b.ops.items) |o| {
            const dshape = if (o.def()) |d| f.vectorShape(d) else null;
            switch (o) {
                .copy => |x| if (dshape != f.vectorShape(x.src)) return error.TypeMismatch,
                .splat => |x| if (f.vectorShape(x.src) != null or (dshape != null and x.ty != .v2i64)) return error.TypeMismatch,
                .extract => |x| {
                    if (dshape != null or (f.vectorShape(x.src) != null) != x.all_sign_bits) return error.TypeMismatch;
                },
                .fcmp => |x| {
                    const sa = f.vectorShape(x.a);
                    const sb = f.vectorShape(x.b);
                    if (dshape != null or sa != null or sb != null) {
                        if (dshape == null or sa != dshape or sb != dshape or x.ty != .v2i64 or x.cond != .eq) return error.TypeMismatch;
                    }
                },
                .typed => |x| {
                    const sa = f.vectorShape(x.a);
                    const sb = f.vectorShape(x.b);
                    if (dshape != null or sa != null or sb != null) {
                        if (dshape == null or sa != dshape or sb != dshape or x.ty != .v2i64) return error.TypeMismatch;
                        switch (x.op) {
                            .@"and", .@"or", .xor => {},
                            else => return error.TypeMismatch,
                        }
                    }
                },
                .load => |x| if (f.vectorShape(x.base) != null or (dshape != null and x.ty != .v2i64)) return error.TypeMismatch,
                .store => |x| if (f.vectorShape(x.base) != null or (f.vectorShape(x.src) != null and x.ty != .v2i64)) return error.TypeMismatch,
                .ret => |v| if (f.vectorShape(v) != f.ret_shape) return error.TypeMismatch,
                .call => |x| {
                    var shaped = dshape != null;
                    for (x.args) |v| shaped = shaped or f.vectorShape(v) != null;
                    if (x.dst2 != no_vreg and f.vectorShape(x.dst2) != null) return error.TypeMismatch;
                    if (shaped and x.tls) return error.TypeMismatch;
                    if (x.indirect and f.vectorShape(x.args[0]) != null) return error.TypeMismatch;
                },
                else => {
                    if (dshape != null) return error.TypeMismatch;
                    var uses: [max_args]VReg = undefined;
                    if (o.numUses() > uses.len) return error.TypeMismatch;
                    for (o.uses(&uses)) |v| if (f.vectorShape(v) != null) return error.TypeMismatch;
                },
            }
        };
    }

    pub fn hasBlockParams(f: *const Func) bool {
        for (f.blocks.items) |b| if (b.params.len != 0) return true;
        return false;
    }

    /// True if `lowerBlockParams` changes `f`: a block has parameters or ends in `bra`/`cbra`
    /// (valid without arguments when the targets have no parameters). The compilers lower
    /// only `br`/`cbr`.
    pub fn hasBlockEdges(f: *const Func) bool {
        for (f.blocks.items) |b| {
            if (b.params.len != 0) return true;
            if (b.ops.items.len != 0) switch (b.ops.items[b.ops.items.len - 1]) {
                .bra, .cbra => return true,
                else => {},
            };
        }
        return false;
    }

    /// Returns an equivalent function without block parameters: each edge becomes
    /// `copy tmp_i = arg_i; copy param_i = tmp_i` (parallel assignment), and `cbra` edges
    /// that carry arguments go through a new edge block. Caller owns the result.
    pub fn lowerBlockParams(f: *const Func, gpa: std.mem.Allocator) !Func {
        if (f.hasVectorShapes()) return error.Unsupported;
        var g = Func.init(gpa);
        errdefer g.deinit();
        g.name = try g.alloc().dupe(u8, f.name);
        g.params = f.params;
        g.num_vregs = f.num_vregs;
        g.param_types = try g.alloc().dupe(Type, f.param_types);
        g.param_abi = try g.alloc().dupe(ArgAbi, f.param_abi);
        g.vector_abi = f.vector_abi;
        g.ret_ty = f.ret_ty;
        g.ret2_ty = f.ret2_ty;
        g.sret_param = f.sret_param;
        g.personality = f.personality;
        for (f.files.items) |n| try g.files.append(g.alloc(), try g.alloc().dupe(u8, n));
        try g.slots.appendSlice(g.alloc(), f.slots.items);
        for (f.symbols.items) |s| try g.symbols.append(g.alloc(), .{ .name = try g.alloc().dupe(u8, s.name), .direct = s.direct });
        for (f.blocks.items) |b| _ = try g.addBlock(b.name);
        const Edge = struct {
            fn copies(h: *Func, blk: u32, params: []const VReg, args: []const VReg) !void {
                const base = h.num_vregs;
                h.num_vregs += @intCast(args.len);
                for (args, 0..) |a, i| try h.emit(blk, .{ .copy = .{ .dst = base + @as(VReg, @intCast(i)), .src = a } });
                for (params, 0..) |p, i| try h.emit(blk, .{ .copy = .{ .dst = p, .src = base + @as(VReg, @intCast(i)) } });
            }
            fn split(h: *Func, src: *const Func, target: u32, args: []const VReg) !u32 {
                if (args.len == 0) return target;
                // Unique name (`edge.<index>`) so the printed function parses again.
                var name_buf: [32]u8 = undefined;
                const e = try h.addBlock(std.fmt.bufPrint(&name_buf, "edge.{d}", .{h.blocks.items.len}) catch unreachable);
                try copies(h, e, src.blocks.items[target].params, args);
                try h.emit(e, .{ .br = target });
                return e;
            }
        };
        var li: usize = 0;
        for (f.blocks.items, 0..) |b, bi| {
            const blk: u32 = @intCast(bi);
            for (b.ops.items, 0..) |o, oi| {
                // Positions move with their ops (edge copies go before a terminator).
                while (li < f.locs.items.len and f.locs.items[li].block == blk and f.locs.items[li].op == oi) : (li += 1) {
                    var l = f.locs.items[li];
                    l.op = @intCast(g.blocks.items[blk].ops.items.len);
                    try g.locs.append(g.alloc(), l);
                }
                try lowerOp(&g, f, blk, o, Edge);
            }
        }
        return g;
    }

    fn lowerOp(g: *Func, f: *const Func, blk: u32, o: Op, comptime Edge: type) !void {
        {
            switch (o) {
                .bra => |x| {
                    try Edge.copies(g, blk, f.blocks.items[x.target].params, x.args);
                    try g.emit(blk, .{ .br = x.target });
                },
                .cbra => |x| {
                    const th = try Edge.split(g, f, x.then, x.then_args);
                    const el = try Edge.split(g, f, x.@"else", x.else_args);
                    try g.emit(blk, .{ .cbr = .{ .cond = x.cond, .a = x.a, .b = x.b, .then = th, .@"else" = el } });
                },
                .call => |x| {
                    var call = x;
                    call.arg_abi = try g.alloc().dupe(ArgAbi, x.arg_abi);
                    try g.emit(blk, .{ .call = call });
                },
                .brtable => |x| try g.emit(blk, .{ .brtable = .{ .index = x.index, .targets = try g.alloc().dupe(u32, x.targets) } }),
                else => try g.emit(blk, o),
            }
        }
    }

    /// Name of block `i` (a placeholder for an index out of range, so that a function that
    /// does not verify can still be printed).
    fn blockName(f: *const Func, i: u32) []const u8 {
        return if (i < f.blocks.items.len) f.blocks.items[i].name else "<bad-block>";
    }

    /// Symbol `i` (a placeholder out of range, as `blockName`).
    fn symName(f: *const Func, i: u32) Symbol {
        return if (i < f.symbols.items.len) f.symbols.items[i] else .{ .name = "<bad-symbol>" };
    }

    /// Prints the function in the text format accepted by `parse`.
    pub fn print(f: *const Func, gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
        // (A function built without a name still prints as text that parses.)
        try out.print(gpa, "func {s} {d}", .{ if (f.name.len == 0) "_" else f.name, f.params });
        if (f.param_abi.len != 0) {
            for (0..f.params) |i| {
                const a = f.paramAbi(i);
                try out.print(gpa, " {s}{s}", .{ @tagName(f.paramType(i)), loadSuffix(a.width, a.signed) });
            }
        } else for (f.param_types) |pt| try out.print(gpa, " {s}", .{@tagName(pt)});
        if (f.ret2_ty) |r2| {
            try out.print(gpa, " -> {s} {s}", .{ @tagName(f.ret_ty), @tagName(r2) });
        } else if (f.ret_ty != .i64) try out.print(gpa, " -> {s}", .{@tagName(f.ret_ty)});
        if (f.sret_param) try out.appendSlice(gpa, " sret");
        try out.append(gpa, '\n');
        if (f.vector_abi) try out.appendSlice(gpa, "vector_abi\n");
        for (f.vector_shapes, 0..) |shape, v| if (shape) |sh| {
            try out.print(gpa, "vector_shape v{d} {s}\n", .{ v, @tagName(sh) });
        };
        if (f.ret_shape) |sh| try out.print(gpa, "vector_return {s}\n", .{@tagName(sh)});
        for (f.slots.items) |s| try out.print(gpa, "slot {d} {d}\n", .{ s.size, s.@"align" });
        if (f.personality != no_sym) try out.print(gpa, "personality @{s}\n", .{f.symName(f.personality).name});
        for (f.blocks.items, 0..) |b, bi| {
            try out.appendSlice(gpa, b.name);
            if (b.params.len != 0) {
                try out.append(gpa, '(');
                for (b.params, 0..) |p, i| try out.print(gpa, "{s}v{d}", .{ if (i == 0) "" else " ", p });
                try out.append(gpa, ')');
            }
            try out.appendSlice(gpa, ":\n");
            for (b.ops.items, 0..) |o, oi| {
                for (f.locs.items) |l| if (l.block == bi and l.op == oi) {
                    try out.print(gpa, "  loc \"{s}\" {d}", .{ f.files.items[l.file], l.line });
                    if (l.column != 0) try out.print(gpa, " {d}", .{l.column});
                    try out.append(gpa, '\n');
                };
                try out.appendSlice(gpa, "  ");
                switch (o) {
                    .@"const" => |x| try out.print(gpa, "v{d} = const {d}", .{ x.dst, x.imm }),
                    .copy => |x| try out.print(gpa, "v{d} = copy v{d}", .{ x.dst, x.src }),
                    .arith => |x| try out.print(gpa, "v{d} = {s} v{d} v{d}", .{ x.dst, @tagName(x.op), x.a, x.b }),
                    .load => |x| try out.print(gpa, "v{d} = load{s} v{d} {d}{s}", .{ x.dst, if (x.width == .w64) tySuffix(x.ty) else loadSuffix(x.width, x.signed), x.base, x.disp, volatileSuffix(x.@"volatile") }),
                    .store => |x| try out.print(gpa, "store{s} v{d} {d} v{d}{s}", .{ if (x.width == .w64) tySuffix(x.ty) else storeSuffix(x.width), x.base, x.disp, x.src, volatileSuffix(x.@"volatile") }),
                    .int => |x| try out.print(gpa, "v{d} = {s} v{d} v{d}", .{ x.dst, @tagName(x.op), x.a, x.b }),
                    .un => |x| try out.print(gpa, "v{d} = {s}{s} v{d}", .{ x.dst, @tagName(x.op), tySuffix(x.ty), x.src }),
                    .cmp => |x| try out.print(gpa, "v{d} = cmp{s} {s} v{d} v{d}", .{ x.dst, if (x.w32) "32" else "", @tagName(x.cond), x.a, x.b }),
                    .vconst => |x| try out.print(gpa, "v{d} = vconst 0x{x} 0x{x}", .{ x.dst, x.lo, x.hi }),
                    .vun => |x| {
                        try out.print(gpa, "v{d} = vun.{s}.{s} v{d}", .{ x.dst, @tagName(x.op), @tagName(x.ty), x.src });
                        if (x.lane != 0) try out.print(gpa, " {d}", .{x.lane});
                    },
                    .vbin => |x| {
                        try out.print(gpa, "v{d} = vbin.{s}.{s} v{d} v{d}", .{ x.dst, @tagName(x.op), @tagName(x.ty), x.a, x.b });
                        if (x.lane != 0) try out.print(gpa, " {d}", .{x.lane});
                    },
                    .vshuf => |x| try out.print(gpa, "v{d} = vshuf v{d} v{d} {x}", .{ x.dst, x.a, x.b, &x.mask }),
                    .vsel => |x| try out.print(gpa, "v{d} = vsel v{d} v{d} v{d}", .{ x.dst, x.c, x.a, x.b }),
                    .sel => |x| try out.print(gpa, "v{d} = sel{s} v{d} v{d} v{d}", .{ x.dst, tySuffix(x.ty), x.c, x.a, x.b }),
                    .loadx => |x| try out.print(gpa, "v{d} = loadx{s} v{d} v{d} {d}", .{ x.dst, if (x.width == .w64) tySuffix(x.ty) else loadSuffix(x.width, x.signed), x.base, x.index, x.disp }),
                    .storex => |x| try out.print(gpa, "storex{s} v{d} v{d} {d} v{d}", .{ if (x.width == .w64) tySuffix(x.ty) else storeSuffix(x.width), x.base, x.index, x.disp, x.src }),
                    .slot => |x| try out.print(gpa, "v{d} = slot {d}", .{ x.dst, x.index }),
                    .addr => |x| {
                        const s = f.symName(x.sym);
                        try out.print(gpa, "v{d} = addr{s} @{s} {d}", .{ x.dst, if (s.direct) ".direct" else "", s.name, x.addend });
                    },
                    .fconst => |x| if (x.ty == .f32) {
                        const v: f32 = @bitCast(@as(u32, @truncate(x.bits)));
                        // A decimal `nan` keeps neither the sign nor the payload.
                        if (std.math.isNan(v))
                            try out.print(gpa, "v{d} = fconst.f32 bits:0x{x}", .{ x.dst, @as(u32, @truncate(x.bits)) })
                        else
                            try out.print(gpa, "v{d} = fconst.f32 {e}", .{ x.dst, v });
                    } else {
                        const v: f64 = @bitCast(x.bits);
                        if (std.math.isNan(v))
                            try out.print(gpa, "v{d} = fconst.f64 bits:0x{x}", .{ x.dst, x.bits })
                        else
                            try out.print(gpa, "v{d} = fconst.f64 {e}", .{ x.dst, v });
                    },
                    .typed => |x| try out.print(gpa, "v{d} = {s}.{s} v{d} v{d}", .{ x.dst, @tagName(x.op), @tagName(x.ty), x.a, x.b }),
                    .fcmp => |x| try out.print(gpa, "v{d} = fcmp.{s} {s} v{d} v{d}", .{ x.dst, @tagName(x.ty), @tagName(x.cond), x.a, x.b }),
                    .cvt => |x| try out.print(gpa, "v{d} = cvt.{s}.{s} v{d}", .{ x.dst, @tagName(x.to), @tagName(x.from), x.src }),
                    .splat => |x| try out.print(gpa, "v{d} = splat.{s} v{d}", .{ x.dst, @tagName(x.ty), x.src }),
                    .extract => |x| {
                        if (x.all_sign_bits) {
                            try out.print(gpa, "v{d} = reduce_all_sign.{s} v{d}", .{ x.dst, @tagName(x.ty), x.src });
                            // An invalid noncanonical flag/lane combination must not
                            // silently reprint as a valid legacy extraction.
                            if (x.lane != 0) try out.print(gpa, " {d}", .{x.lane});
                        } else try out.print(gpa, "v{d} = extract.{s} v{d} {d}", .{ x.dst, @tagName(x.ty), x.src, x.lane });
                    },
                    .call => |x| if (x.tls) {
                        try out.print(gpa, "v{d} = tlsaddr @{s}", .{ x.dst, f.symName(x.sym).name });
                    } else {
                        if (x.dst2 != no_vreg)
                            try out.print(gpa, "v{d}, v{d} = call.{s}.{s} ", .{ x.dst, x.dst2, @tagName(x.ret_ty), @tagName(x.ret2_ty) })
                        else
                            try out.print(gpa, "v{d} = call{s} ", .{ x.dst, tySuffix(x.ret_ty) });
                        if (x.indirect)
                            try out.print(gpa, "*v{d}", .{x.args[0]})
                        else if (x.sym == no_sym) try out.print(gpa, "0x{x}", .{x.addr}) else try out.print(gpa, "@{s}", .{f.symName(x.sym).name});
                        if (x.sret) try out.appendSlice(gpa, " sret");
                        for (x.params(), 0..) |a, i| {
                            const meta = x.argAbi(i);
                            try out.print(gpa, " v{d}{s}", .{ a, loadSuffix(meta.width, meta.signed) });
                        }
                        if (x.unwind != no_block) try out.print(gpa, " unwind {s}", .{f.blockName(x.unwind)});
                    },
                    .landingpad => |x| try out.print(gpa, "v{d} = landingpad{s}", .{ x.dst, if (x.catch_all) ".catch" else "" }),
                    .br => |tg| try out.print(gpa, "br {s}", .{f.blockName(tg)}),
                    .cbr => |x| try out.print(gpa, "cbr{s} {s} v{d} v{d} {s} {s}", .{ if (x.w32) "32" else "", @tagName(x.cond), x.a, x.b, f.blockName(x.then), f.blockName(x.@"else") }),
                    .brtable => |x| {
                        try out.print(gpa, "brtable v{d}", .{x.index});
                        for (x.targets) |tg| try out.print(gpa, " {s}", .{f.blockName(tg)});
                    },
                    .ret => |v| try out.print(gpa, "ret v{d}", .{v}),
                    .ret2 => |x| try out.print(gpa, "ret2 v{d} v{d}", .{ x.a, x.b }),
                    .bra => |x| {
                        try out.print(gpa, "br {s}", .{f.blockName(x.target)});
                        for (x.args) |a| try out.print(gpa, " v{d}", .{a});
                    },
                    .cbra => |x| {
                        try out.print(gpa, "cbr {s} v{d} v{d} {s}", .{ @tagName(x.cond), x.a, x.b, f.blockName(x.then) });
                        for (x.then_args) |a| try out.print(gpa, ":v{d}", .{a});
                        try out.print(gpa, " {s}", .{f.blockName(x.@"else")});
                        for (x.else_args) |a| try out.print(gpa, ":v{d}", .{a});
                    },
                }
                switch (o) {
                    inline .load, .store, .loadx, .storex => |x| if (x.site != 0) try out.print(gpa, " site {d}", .{x.site}),
                    else => {},
                }
                try out.append(gpa, '\n');
            }
        }
    }
};

fn loadSuffix(w: Width, signed: bool) []const u8 {
    return switch (w) {
        .w8 => if (signed) ".s8" else ".u8",
        .w16 => if (signed) ".s16" else ".u16",
        .w32 => if (signed) ".s32" else ".u32",
        .w64 => "",
    };
}
fn volatileSuffix(v: bool) []const u8 {
    return if (v) " volatile" else "";
}
fn storeSuffix(w: Width) []const u8 {
    return switch (w) {
        .w8 => ".i8",
        .w16 => ".i16",
        .w32 => ".i32",
        .w64 => "",
    };
}
/// Narrow load suffix (`u8`, `s32`, ...) -> width and signedness.
fn parseLoadWidth(s: []const u8) ?struct { Width, bool } {
    const names = [_][]const u8{ "u8", "s8", "u16", "s16", "u32", "s32" };
    for (names, 0..) |nm, i| if (std.mem.eql(u8, s, nm)) return .{ @fromBackingInt(@intCast(i / 2)), i % 2 == 1 };
    return null;
}
fn parseArgAbi(s: []const u8) ParseError!ArgAbi {
    if (s.len == 0) return .{};
    const width, const signed = parseLoadWidth(s) orelse return error.Syntax;
    return .{ .width = width, .signed = signed };
}

fn parseStoreWidth(s: []const u8) ?Width {
    const names = [_][]const u8{ "i8", "i16", "i32" };
    for (names, 0..) |nm, i| if (std.mem.eql(u8, s, nm)) return @fromBackingInt(@intCast(i));
    return null;
}
/// `@name` -> name.
fn parseSym(tok: ?[]const u8) ParseError![]const u8 {
    const s = tok orelse return error.Syntax;
    if (s.len < 2 or s[0] != '@') return error.Syntax;
    return s[1..];
}
fn tySuffix(t_: Type) []const u8 {
    return switch (t_) {
        .i64 => "",
        inline else => |tt| "." ++ @tagName(tt),
    };
}

/// `call[.<type>[.<type>]] <@sym|addr|*vC> [sret] vA ... [unwind <label>]` (header comment);
/// `dst2` is the second result vreg of `vD, vE = ...` or `no_vreg`.
fn parseCall(f: *Func, names: *const std.StringHashMapUnmanaged(u32), dst: VReg, dst2: VReg, sfx: []const u8, it: anytype) ParseError!Op {
    var c: @FieldType(Op, "call") = .{ .dst = dst, .addr = 0, .args = &.{}, .dst2 = dst2 };
    const r1, const r2 = splitMn(sfx);
    if (r1.len != 0) c.ret_ty = try parseType(r1);
    if (r2.len != 0) c.ret2_ty = try parseType(r2);
    // A pair result names both types; a single one at most one.
    if ((dst2 != no_vreg) != (r2.len != 0)) return error.Syntax;
    const tok = it.next() orelse return error.Syntax;
    var args: std.ArrayList(VReg) = .empty;
    var metas: std.ArrayList(ArgAbi) = .empty;
    var has_meta = false;
    if (tok.len != 0 and tok[0] == '@') {
        c.sym = try f.symbol(tok[1..], false);
    } else if (tok.len != 0 and tok[0] == '*') {
        c.indirect = true;
        try args.append(f.alloc(), try parseVReg(tok[1..]));
    } else c.addr = try parseInt(usize, tok);
    if (it.peek()) |nx| if (std.mem.eql(u8, nx, "sret")) {
        c.sret = true;
        _ = it.next();
    };
    while (it.next()) |a| {
        if (std.mem.eql(u8, a, "unwind")) {
            c.unwind = names.get(it.next() orelse return error.Syntax) orelse return error.UnknownLabel;
            break;
        }
        const reg, const suffix = splitMn(a);
        const meta = try parseArgAbi(suffix);
        try args.append(f.alloc(), try parseVReg(reg));
        if (meta.narrow() and !has_meta) {
            // No allocation or metadata copy for legacy text calls.
            for (0..args.items.len - 1 - @intFromBool(c.indirect)) |_| try metas.append(f.alloc(), .{});
            has_meta = true;
        }
        if (has_meta) try metas.append(f.alloc(), meta);
    }
    c.args = args.items;
    if (has_meta) c.arg_abi = metas.items;
    return .{ .call = c };
}

/// `mn.suffix` -> (mn, suffix) (suffix empty when there is no '.').
fn splitMn(mn: []const u8) struct { []const u8, []const u8 } {
    const d = std.mem.indexOfScalar(u8, mn, '.') orelse return .{ mn, "" };
    return .{ mn[0..d], mn[d + 1 ..] };
}
fn parseType(s: []const u8) ParseError!Type {
    return std.meta.stringToEnum(Type, s) orelse error.Syntax;
}

pub const ParseError = error{ Syntax, UnknownLabel, DuplicateLabel, OutOfMemory, InvalidCharacter, Overflow, TooManyArgs, BadVReg };

fn parseVReg(tok: ?[]const u8) ParseError!VReg {
    const s = tok orelse return error.Syntax;
    if (s.len < 2 or s[0] != 'v') return error.Syntax;
    const v = try std.fmt.parseInt(VReg, s[1..], 10);
    return if (v >= max_text_vregs) error.Overflow else v;
}
fn parseInt(comptime T: type, tok: ?[]const u8) ParseError!T {
    return std.fmt.parseInt(T, tok orelse return error.Syntax, 0);
}

/// The tokens of a line of the text form: what `std.mem.tokenizeAny(u8, line, " \t,")` gives, with the end of a
/// token looked for `token_chunk` bytes at a time. Symbol names and file paths make most of the text.
const Tokens = struct {
    text: []const u8,
    index: usize = 0,

    fn next(tokens: *Tokens) ?[]const u8 {
        const at = tokens.first() orelse return null;
        tokens.index = tokenEnd(tokens.text, at);
        return tokens.text[at..tokens.index];
    }
    fn peek(tokens: *const Tokens) ?[]const u8 {
        const at = tokens.first() orelse return null;
        return tokens.text[at..tokenEnd(tokens.text, at)];
    }
    fn first(tokens: *const Tokens) ?usize {
        var i = tokens.index;
        while (i < tokens.text.len and isTokenSeparator(tokens.text[i])) i += 1;
        return if (i == tokens.text.len) null else i;
    }
};

fn isTokenSeparator(c: u8) bool {
    return c == ' ' or c == '\t' or c == ',';
}

/// How many bytes `tokenEnd` looks at at once.
const token_chunk = std.simd.suggestVectorLength(u8) orelse 16;

/// Where the token that starts at `start` ends: at the first separator, or the end of `text`.
fn tokenEnd(text: []const u8, start: usize) usize {
    const Chunk = @Vector(token_chunk, u8);
    var i = start;
    while (i + token_chunk <= text.len) : (i += token_chunk) {
        const chunk: Chunk = text[i..][0..token_chunk].*;
        const separators = @intFromBool(chunk == @as(Chunk, @splat(' '))) |
            @intFromBool(chunk == @as(Chunk, @splat('\t'))) |
            @intFromBool(chunk == @as(Chunk, @splat(',')));
        if (std.simd.firstTrue(separators != @as(@Vector(token_chunk, u1), @splat(0)))) |at| return i + at;
    }
    while (i < text.len and !isTokenSeparator(text[i])) i += 1;
    return i;
}

fn headerName(line: []const u8) []const u8 {
    const end = std.mem.indexOfScalar(u8, line, '(') orelse line.len - 1;
    return std.mem.trim(u8, line[0..end], " \t");
}

/// `name` or `name:vA:vB` (edge with block arguments).
fn edgeTarget(names: *const std.StringHashMapUnmanaged(u32), a: std.mem.Allocator, tok: ?[]const u8, args: *std.ArrayList(VReg)) ParseError!u32 {
    var parts = std.mem.splitScalar(u8, tok orelse return error.Syntax, ':');
    const tg = names.get(parts.next().?) orelse return error.UnknownLabel;
    while (parts.next()) |p| try args.append(a, try parseVReg(p));
    return tg;
}

/// Parses one function from the text format (two passes: labels, then instructions).
pub fn parse(gpa: std.mem.Allocator, src: []const u8) ParseError!Func {
    var f = Func.init(gpa);
    errdefer f.deinit();
    // Pass 1: block names, and the lines without their comments, the blank ones left out, so that pass 2 does
    // not split and trim the text again.
    var names: std.StringHashMapUnmanaged(u32) = .empty;
    defer names.deinit(gpa);
    var lines: std.ArrayList([]const u8) = .empty;
    defer lines.deinit(gpa);
    var raw_lines = std.mem.splitScalar(u8, src, '\n');
    while (raw_lines.next()) |raw| {
        const line = std.mem.trim(u8, raw[0 .. std.mem.indexOfScalar(u8, raw, '#') orelse raw.len], " \t\r");
        if (line.len == 0) continue;
        try lines.append(gpa, line);
        if (line.len > 1 and line[line.len - 1] == ':') {
            const name = headerName(line);
            if (names.contains(name)) return error.DuplicateLabel;
            try names.put(gpa, name, try f.addBlock(name));
        }
    }
    var cur: ?u32 = null;
    var vector_shapes: std.ArrayList(?VectorShape) = .empty;
    for (lines.items) |line| {
        if (line[line.len - 1] == ':') {
            // Pass 1 skipped one-character lines (a lone ':'): not a block header.
            cur = names.get(headerName(line)) orelse return error.Syntax;
            if (std.mem.indexOfScalar(u8, line, '(')) |lp| {
                const rp = std.mem.lastIndexOfScalar(u8, line, ')') orelse return error.Syntax;
                if (rp < lp) return error.Syntax;
                var ps: std.ArrayList(VReg) = .empty;
                var pit: Tokens = .{ .text = line[lp + 1 .. rp] };
                while (pit.next()) |tok| {
                    const v = try parseVReg(tok);
                    try ps.append(f.alloc(), v);
                    f.num_vregs = @max(f.num_vregs, v + 1);
                }
                f.blocks.items[cur.?].params = ps.items;
            }
            continue;
        }
        var it: Tokens = .{ .text = line };
        const first = it.next() orelse continue; // only separators
        if (std.mem.eql(u8, first, "func")) {
            f.name = try f.alloc().dupe(u8, it.next() orelse return error.Syntax);
            f.params = try parseInt(u32, it.next());
            if (f.params > max_text_vregs) return error.Overflow;
            f.num_vregs = @max(f.num_vregs, f.params);
            var pts: std.ArrayList(Type) = .empty;
            var metas: std.ArrayList(ArgAbi) = .empty;
            var has_meta = false;
            var arrow = false;
            while (it.next()) |tok| {
                if (std.mem.eql(u8, tok, "sret")) {
                    f.sret_param = true;
                } else if (std.mem.eql(u8, tok, "->")) {
                    if (arrow) return error.Syntax;
                    arrow = true;
                    f.ret_ty = try parseType(it.next() orelse return error.Syntax);
                    if (it.peek()) |nx| if (!std.mem.eql(u8, nx, "sret")) {
                        f.ret2_ty = try parseType(nx);
                        _ = it.next();
                    };
                } else if (arrow or f.sret_param) {
                    return error.Syntax;
                } else {
                    const ty, const suffix = splitMn(tok);
                    const meta = try parseArgAbi(suffix);
                    try pts.append(f.alloc(), try parseType(ty));
                    if (meta.narrow() and !has_meta) {
                        for (0..pts.items.len - 1) |_| try metas.append(f.alloc(), .{});
                        has_meta = true;
                    }
                    if (has_meta) try metas.append(f.alloc(), meta);
                }
            }
            if (pts.items.len != 0 and pts.items.len != f.params) return error.Syntax;
            f.param_types = pts.items;
            if (has_meta) f.param_abi = metas.items;
            continue;
        }
        if (std.mem.eql(u8, first, "vector_abi") and cur == null) {
            if (f.vector_abi or it.next() != null) return error.Syntax;
            f.vector_abi = true;
            continue;
        }
        if (std.mem.eql(u8, first, "vector_shape") and cur == null) {
            const v = try parseVReg(it.next());
            const sh = std.meta.stringToEnum(VectorShape, it.next() orelse return error.Syntax) orelse return error.Syntax;
            if (it.next() != null) return error.Syntax;
            if (v >= vector_shapes.items.len) {
                const old = vector_shapes.items.len;
                try vector_shapes.resize(f.alloc(), @as(usize, v) + 1);
                @memset(vector_shapes.items[old..], null);
            }
            if (vector_shapes.items[v] != null) return error.Syntax;
            vector_shapes.items[v] = sh;
            continue;
        }
        if (std.mem.eql(u8, first, "vector_return") and cur == null) {
            if (f.ret_shape != null) return error.Syntax;
            f.ret_shape = std.meta.stringToEnum(VectorShape, it.next() orelse return error.Syntax) orelse return error.Syntax;
            if (it.next() != null) return error.Syntax;
            continue;
        }
        if (std.mem.eql(u8, first, "personality") and cur == null) {
            f.personality = try f.symbol(try parseSym(it.next()), false);
            if (it.next() != null) return error.Syntax;
            continue;
        }
        if (std.mem.eql(u8, first, "slot") and cur == null) {
            const size = try parseInt(u32, it.next());
            _ = try f.addSlot(.{ .size = size, .@"align" = try parseInt(u32, it.next()) });
            if (it.next() != null) return error.Syntax;
            continue;
        }
        const blk = cur orelse return error.Syntax;
        if (std.mem.eql(u8, first, "loc")) {
            const q = it.next() orelse return error.Syntax;
            if (q.len < 2 or q[0] != '"' or q[q.len - 1] != '"') return error.Syntax;
            const ln = try parseInt(u32, it.next());
            const col = if (it.next()) |c| try parseInt(u32, c) else 0;
            if (it.next() != null) return error.Syntax;
            try f.addLoc(blk, q[1 .. q.len - 1], ln, col);
            continue;
        }
        const label = struct {
            fn get(n: *const std.StringHashMapUnmanaged(u32), tok: ?[]const u8) ParseError!u32 {
                return n.get(tok orelse return error.Syntax) orelse error.UnknownLabel;
            }
        }.get;
        var op: Op = if (std.mem.eql(u8, first, "br")) blk2: {
            const tg = try label(&names, it.next());
            var args: std.ArrayList(VReg) = .empty;
            while (it.next()) |a| try args.append(f.alloc(), try parseVReg(a));
            break :blk2 if (args.items.len == 0) .{ .br = tg } else .{ .bra = .{ .target = tg, .args = args.items } };
        } else if (std.mem.eql(u8, first, "cbr") or std.mem.eql(u8, first, "cbr32")) blk2: {
            const w32 = first.len != 3;
            const c = std.meta.stringToEnum(CondCode, it.next() orelse return error.Syntax) orelse return error.Syntax;
            const a = try parseVReg(it.next());
            const b = try parseVReg(it.next());
            var ta: std.ArrayList(VReg) = .empty;
            var ea: std.ArrayList(VReg) = .empty;
            const th = try edgeTarget(&names, f.alloc(), it.next(), &ta);
            const el = try edgeTarget(&names, f.alloc(), it.next(), &ea);
            if (ta.items.len == 0 and ea.items.len == 0) break :blk2 .{ .cbr = .{ .cond = c, .a = a, .b = b, .then = th, .@"else" = el, .w32 = w32 } };
            if (w32) return error.Syntax;
            break :blk2 .{ .cbra = .{ .cond = c, .a = a, .b = b, .then = th, .@"else" = el, .then_args = ta.items, .else_args = ea.items } };
        } else if (std.mem.eql(u8, first, "brtable")) blk2: {
            const index = try parseVReg(it.next());
            var targets: std.ArrayList(u32) = .empty;
            try targets.append(f.alloc(), try label(&names, it.next()));
            while (it.next()) |tok| try targets.append(f.alloc(), try label(&names, tok));
            break :blk2 .{ .brtable = .{ .index = index, .targets = targets.items } };
        } else if (std.mem.eql(u8, first, "ret"))
            .{ .ret = try parseVReg(it.next()) }
        else if (std.mem.eql(u8, first, "ret2")) blk2: {
            const a = try parseVReg(it.next());
            break :blk2 .{ .ret2 = .{ .a = a, .b = try parseVReg(it.next()) } };
        } else if (std.mem.eql(u8, splitMn(first)[0], "store")) blk2: {
            const sfx = splitMn(first)[1];
            const width: Width = parseStoreWidth(sfx) orelse .w64;
            const sty: Type = if (sfx.len == 0 or width != .w64) .i64 else try parseType(sfx);
            const base = try parseVReg(it.next());
            const disp = try parseInt(i32, it.next());
            break :blk2 .{ .store = .{ .base = base, .disp = disp, .src = try parseVReg(it.next()), .ty = sty, .width = width } };
        } else if (std.mem.eql(u8, splitMn(first)[0], "storex")) blk2: {
            const sfx = splitMn(first)[1];
            const width: Width = parseStoreWidth(sfx) orelse .w64;
            const sty: Type = if (sfx.len == 0 or width != .w64) .i64 else try parseType(sfx);
            const base = try parseVReg(it.next());
            const index = try parseVReg(it.next());
            const disp = try parseInt(i32, it.next());
            break :blk2 .{ .storex = .{ .base = base, .index = index, .disp = disp, .src = try parseVReg(it.next()), .ty = sty, .width = width } };
        } else blk2: {
            const dst = try parseVReg(first);
            var dst2: VReg = no_vreg;
            var eq = it.next() orelse return error.Syntax;
            if (!std.mem.eql(u8, eq, "=")) {
                // `vD, vE = call...` (the tokenizer drops the comma).
                dst2 = try parseVReg(eq);
                eq = it.next() orelse return error.Syntax;
                if (!std.mem.eql(u8, eq, "=")) return error.Syntax;
            }
            const full = it.next() orelse return error.Syntax;
            const mn, const sfx = splitMn(full);
            if (std.mem.eql(u8, mn, "call")) break :blk2 try parseCall(&f, &names, dst, dst2, sfx, &it);
            if (dst2 != no_vreg) return error.Syntax;
            if (std.mem.eql(u8, mn, "tlsaddr")) {
                const tok = it.next() orelse return error.Syntax;
                if (sfx.len != 0 or tok.len < 2 or tok[0] != '@' or it.next() != null) return error.Syntax;
                break :blk2 .{ .call = .{ .dst = dst, .addr = 0, .args = &.{}, .sym = try f.symbol(tok[1..], false), .tls = true } };
            }
            if (std.mem.eql(u8, mn, "landingpad")) {
                if (sfx.len != 0 and !std.mem.eql(u8, sfx, "catch")) return error.Syntax;
                break :blk2 .{ .landingpad = .{ .dst = dst, .catch_all = sfx.len != 0 } };
            }
            if (std.mem.eql(u8, mn, "vconst")) {
                const lo = try parseInt(u64, it.next());
                break :blk2 .{ .vconst = .{ .dst = dst, .lo = lo, .hi = try parseInt(u64, it.next()) } };
            }
            if (std.mem.eql(u8, mn, "vun")) {
                const o, const l = splitMn(sfx);
                const uop = std.meta.stringToEnum(vec_ops.Un, o) orelse return error.Syntax;
                const lty = std.meta.stringToEnum(vec_ops.Lane, l) orelse return error.Syntax;
                const from = try parseVReg(it.next());
                break :blk2 .{ .vun = .{ .op = uop, .ty = lty, .dst = dst, .src = from, .lane = if (it.next()) |tok| try parseInt(u8, tok) else 0 } };
            }
            if (std.mem.eql(u8, mn, "vbin")) {
                const o, const l = splitMn(sfx);
                const bop = std.meta.stringToEnum(vec_ops.Bin, o) orelse return error.Syntax;
                const lty = std.meta.stringToEnum(vec_ops.Lane, l) orelse return error.Syntax;
                const a = try parseVReg(it.next());
                const b = try parseVReg(it.next());
                break :blk2 .{ .vbin = .{ .op = bop, .ty = lty, .dst = dst, .a = a, .b = b, .lane = if (it.next()) |tok| try parseInt(u8, tok) else 0 } };
            }
            if (std.mem.eql(u8, mn, "vshuf")) {
                const a = try parseVReg(it.next());
                const b = try parseVReg(it.next());
                const digits = it.next() orelse return error.Syntax;
                var mask: [16]u8 = undefined;
                if (digits.len != 32) return error.Syntax;
                _ = std.fmt.hexToBytes(&mask, digits) catch return error.Syntax;
                break :blk2 .{ .vshuf = .{ .dst = dst, .a = a, .b = b, .mask = mask } };
            }
            if (std.mem.eql(u8, mn, "vsel")) {
                const c = try parseVReg(it.next());
                const a = try parseVReg(it.next());
                break :blk2 .{ .vsel = .{ .dst = dst, .c = c, .a = a, .b = try parseVReg(it.next()) } };
            }
            if (std.mem.eql(u8, mn, "sel")) {
                const c = try parseVReg(it.next());
                const a = try parseVReg(it.next());
                break :blk2 .{ .sel = .{ .ty = if (sfx.len == 0) .i64 else try parseType(sfx), .dst = dst, .c = c, .a = a, .b = try parseVReg(it.next()) } };
            }
            if (std.mem.eql(u8, mn, "loadx")) {
                const width, const signed = parseLoadWidth(sfx) orelse .{ Width.w64, false };
                const lty: Type = if (sfx.len == 0 or width != .w64) .i64 else try parseType(sfx);
                const base = try parseVReg(it.next());
                const index = try parseVReg(it.next());
                break :blk2 .{ .loadx = .{ .dst = dst, .base = base, .index = index, .disp = try parseInt(i32, it.next()), .ty = lty, .width = width, .signed = signed } };
            }
            if (std.meta.stringToEnum(UnOp, mn)) |uop|
                break :blk2 .{ .un = .{ .op = uop, .ty = if (sfx.len == 0) .i64 else try parseType(sfx), .dst = dst, .src = try parseVReg(it.next()) } };
            if (sfx.len != 0) {
                if (std.mem.eql(u8, mn, "load")) {
                    const base = try parseVReg(it.next());
                    const disp = try parseInt(i32, it.next());
                    if (parseLoadWidth(sfx)) |ws| break :blk2 .{ .load = .{ .dst = dst, .base = base, .disp = disp, .width = ws[0], .signed = ws[1] } };
                    break :blk2 .{ .load = .{ .dst = dst, .base = base, .disp = disp, .ty = try parseType(sfx) } };
                }
                if (std.mem.eql(u8, mn, "addr")) {
                    if (!std.mem.eql(u8, sfx, "direct")) return error.Syntax;
                    const name = try parseSym(it.next());
                    const addend = if (it.next()) |tok| try parseInt(i32, tok) else 0;
                    break :blk2 .{ .addr = .{ .dst = dst, .sym = try f.symbol(name, true), .addend = addend } };
                }
                if (std.mem.eql(u8, mn, "fconst")) {
                    const fty = try parseType(sfx);
                    const tok = it.next() orelse return error.Syntax;
                    const bits: u64 = if (std.mem.startsWith(u8, tok, "bits:")) switch (fty) {
                        .f32 => try parseInt(u32, tok[5..]),
                        .f64 => try parseInt(u64, tok[5..]),
                        else => return error.Syntax,
                    } else bits: {
                        const v = std.fmt.parseFloat(f64, tok) catch return error.Syntax;
                        break :bits switch (fty) {
                            .f32 => @as(u32, @bitCast(@as(f32, @floatCast(v)))),
                            .f64 => @bitCast(v),
                            else => return error.Syntax,
                        };
                    };
                    break :blk2 .{ .fconst = .{ .dst = dst, .ty = fty, .bits = bits } };
                }
                if (std.mem.eql(u8, mn, "fcmp")) {
                    const c = std.meta.stringToEnum(FCond, it.next() orelse return error.Syntax) orelse return error.Syntax;
                    const a = try parseVReg(it.next());
                    break :blk2 .{ .fcmp = .{ .cond = c, .ty = try parseType(sfx), .dst = dst, .a = a, .b = try parseVReg(it.next()) } };
                }
                if (std.mem.eql(u8, mn, "cvt")) {
                    const to_s, const from_s = splitMn(sfx);
                    break :blk2 .{ .cvt = .{ .to = try parseType(to_s), .from = try parseType(from_s), .dst = dst, .src = try parseVReg(it.next()) } };
                }
                if (std.mem.eql(u8, mn, "splat")) break :blk2 .{ .splat = .{ .ty = try parseType(sfx), .dst = dst, .src = try parseVReg(it.next()) } };
                if (std.mem.eql(u8, mn, "reduce_all_sign")) {
                    break :blk2 .{ .extract = .{ .ty = try parseType(sfx), .dst = dst, .src = try parseVReg(it.next()), .lane = 0, .all_sign_bits = true } };
                }
                if (std.mem.eql(u8, mn, "extract")) {
                    const src_v = try parseVReg(it.next());
                    break :blk2 .{ .extract = .{ .ty = try parseType(sfx), .dst = dst, .src = src_v, .lane = try parseInt(u8, it.next()) } };
                }
                const top = std.meta.stringToEnum(TArith, mn) orelse return error.Syntax;
                const a = try parseVReg(it.next());
                break :blk2 .{ .typed = .{ .op = top, .ty = try parseType(sfx), .dst = dst, .a = a, .b = try parseVReg(it.next()) } };
            }
            if (std.mem.eql(u8, mn, "const")) break :blk2 .{ .@"const" = .{ .dst = dst, .imm = try parseInt(i64, it.next()) } };
            if (std.mem.eql(u8, mn, "copy")) break :blk2 .{ .copy = .{ .dst = dst, .src = try parseVReg(it.next()) } };
            if (std.mem.eql(u8, mn, "load")) {
                const base = try parseVReg(it.next());
                break :blk2 .{ .load = .{ .dst = dst, .base = base, .disp = try parseInt(i32, it.next()) } };
            }
            if (std.mem.eql(u8, mn, "slot")) break :blk2 .{ .slot = .{ .dst = dst, .index = try parseInt(u32, it.next()) } };
            if (std.mem.eql(u8, mn, "addr")) {
                const name = try parseSym(it.next());
                const addend = if (it.next()) |tok| try parseInt(i32, tok) else 0;
                break :blk2 .{ .addr = .{ .dst = dst, .sym = try f.symbol(name, false), .addend = addend } };
            }
            if (std.mem.eql(u8, mn, "cmp") or std.mem.eql(u8, mn, "cmp32")) {
                const c = std.meta.stringToEnum(CondCode, it.next() orelse return error.Syntax) orelse return error.Syntax;
                const a = try parseVReg(it.next());
                break :blk2 .{ .cmp = .{ .cond = c, .w32 = mn.len != 3, .dst = dst, .a = a, .b = try parseVReg(it.next()) } };
            }
            if (std.meta.stringToEnum(IntOp, mn)) |iop| {
                const a = try parseVReg(it.next());
                break :blk2 .{ .int = .{ .op = iop, .dst = dst, .a = a, .b = try parseVReg(it.next()) } };
            }
            const ar = std.meta.stringToEnum(Arith, mn) orelse return error.Syntax;
            const a = try parseVReg(it.next());
            break :blk2 .{ .arith = .{ .op = ar, .dst = dst, .a = a, .b = try parseVReg(it.next()) } };
        };
        if (it.peek()) |tok| if (std.mem.eql(u8, tok, "volatile")) switch (op) {
            inline .load, .store => |*x| {
                x.@"volatile" = true;
                _ = it.next();
            },
            else => {},
        };
        if (it.peek()) |tok| if (std.mem.eql(u8, tok, "site")) switch (op) {
            inline .load, .store, .loadx, .storex => |*x| {
                _ = it.next();
                x.site = try parseInt(u32, it.next());
                if (x.site == 0) return error.Syntax;
            },
            else => {},
        };
        if (it.next() != null) return error.Syntax;
        try f.emit(blk, op);
    }
    if (vector_shapes.items.len > f.num_vregs) return error.BadVReg;
    f.vector_shapes = vector_shapes.items;
    return f;
}

/// Reference interpreter. `mem` backs load/store (vA is an address inside it). Calls go to
/// real function pointers. Returns error.StepLimit after `max_steps` instructions.
pub fn interpret(f: *const Func, args: []const i64, max_steps: usize) !i64 {
    return interpretWithAllocator(std.heap.page_allocator, f, args, max_steps);
}

/// Interpreter with caller-owned scratch allocation, for embedding in foreign runtimes.
pub fn interpretWithAllocator(gpa: std.mem.Allocator, f: *const Func, args: []const i64, max_steps: usize) !i64 {
    if (f.hasArgAbi() or f.vector_abi or f.hasVectorShapes()) return error.Unsupported;
    const regs = try gpa.alloc(Val, @max(f.num_vregs, 1));
    defer gpa.free(regs);
    @memset(regs, 0);
    // Parallel assignment of edge arguments goes through `tmp` (one slot per block param).
    var max_params: usize = 1;
    for (f.blocks.items) |blk| max_params = @max(max_params, blk.params.len);
    const tmp = try gpa.alloc(Val, max_params);
    defer gpa.free(tmp);
    for (args, 0..) |a, i| regs[i] = fromI(a);
    // Frame slots: one buffer, each slot at its aligned offset (`slotOffsets`).
    const offs = try gpa.alloc(u32, f.slots.items.len);
    defer gpa.free(offs);
    const frame = try gpa.alignedAlloc(u8, .fromByteUnits(max_slot_align), @max(slotOffsets(f, offs), 1));
    defer gpa.free(frame);
    @memset(frame, 0);
    var b: u32 = 0;
    var steps: usize = 0;
    while (true) {
        for (f.blocks.items[b].ops.items) |o| {
            steps += 1;
            if (steps > max_steps) return error.StepLimit;
            switch (o) {
                .@"const" => |x| regs[x.dst] = fromI(x.imm),
                .copy => |x| regs[x.dst] = regs[x.src],
                .arith => |x| regs[x.dst] = fromI(arith(x.op, toI(regs[x.a]), toI(regs[x.b]))),
                .load => |x| {
                    const p: [*]const u8 = @ptrFromInt(@as(usize, @truncate(@as(u64, @bitCast(toI(regs[x.base]) +% x.disp)))));
                    var v: Val = 0;
                    const sz = if (x.width == .w64) x.ty.size() else x.width.bytes();
                    @memcpy(std.mem.asBytes(&v)[0..sz], p[0..sz]);
                    regs[x.dst] = if (x.width == .w64) v else fromI(extend(x.width, x.signed, @truncate(v)));
                },
                .store => |x| {
                    const p: [*]u8 = @ptrFromInt(@as(usize, @truncate(@as(u64, @bitCast(toI(regs[x.base]) +% x.disp)))));
                    const sz = if (x.width == .w64) x.ty.size() else x.width.bytes();
                    @memcpy(p[0..sz], std.mem.asBytes(&regs[x.src])[0..sz]);
                },
                .int => |x| regs[x.dst] = fromI(intArith(x.op, toI(regs[x.a]), toI(regs[x.b]))),
                .un => |x| regs[x.dst] = unary(x.op, x.ty, regs[x.src]),
                .cmp => |x| regs[x.dst] = @intFromBool(if (x.w32) cond32(x.cond, toI(regs[x.a]), toI(regs[x.b])) else cond(x.cond, toI(regs[x.a]), toI(regs[x.b]))),
                .vconst => |x| regs[x.dst] = @as(Val, x.hi) << 64 | x.lo,
                .vun => |x| regs[x.dst] = vec_ops.evalUn(x.op, x.ty, x.lane, regs[x.src]),
                .vbin => |x| regs[x.dst] = vec_ops.evalBin(x.op, x.ty, x.lane, regs[x.a], regs[x.b]),
                .vshuf => |x| regs[x.dst] = vec_ops.evalShuf(regs[x.a], regs[x.b], x.mask),
                .vsel => |x| regs[x.dst] = vec_ops.evalSel(regs[x.c], regs[x.a], regs[x.b]),
                .sel => |x| regs[x.dst] = if (toI(regs[x.c]) != 0) regs[x.a] else regs[x.b],
                .loadx => |x| {
                    const p: [*]const u8 = @ptrFromInt(@as(usize, @truncate(@as(u64, @bitCast(toI(regs[x.base]) +% toI(regs[x.index]) +% x.disp)))));
                    var v: Val = 0;
                    const sz = if (x.width == .w64) x.ty.size() else x.width.bytes();
                    @memcpy(std.mem.asBytes(&v)[0..sz], p[0..sz]);
                    regs[x.dst] = if (x.width == .w64) v else fromI(extend(x.width, x.signed, @truncate(v)));
                },
                .storex => |x| {
                    const p: [*]u8 = @ptrFromInt(@as(usize, @truncate(@as(u64, @bitCast(toI(regs[x.base]) +% toI(regs[x.index]) +% x.disp)))));
                    const sz = if (x.width == .w64) x.ty.size() else x.width.bytes();
                    @memcpy(p[0..sz], std.mem.asBytes(&regs[x.src])[0..sz]);
                },
                .slot => |x| regs[x.dst] = @intFromPtr(frame.ptr + offs[x.index]),
                // Symbols are resolved by a linker, pads entered by an unwinder: object code only.
                .addr, .landingpad => return error.Unsupported,
                .call => |x| {
                    if (x.sym != no_sym or x.ret_ty != .i64 or x.extended() or x.unwind != no_block) return error.Unsupported;
                    // Up to `interp_call_args` integers; unused trailing args are 0. A native C call of more would need a
                    // function type of each arity, so the interpreter leaves those to compiled code.
                    if (x.args.len > interp_call_args) return error.Unsupported;
                    const F = fn (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) callconv(.c) i64;
                    var a: std.meta.ArgsTuple(F) = undefined;
                    inline for (0..interp_call_args) |i| a[i] = if (i < x.args.len) toI(regs[x.args[i]]) else 0;
                    regs[x.dst] = fromI(@call(.auto, @as(*const F, @ptrFromInt(x.addr)), a));
                },
                .fconst => |x| regs[x.dst] = x.bits,
                .typed => |x| regs[x.dst] = typedArith(x.op, x.ty, regs[x.a], regs[x.b]),
                .fcmp => |x| regs[x.dst] = @intFromBool(if (x.ty == .f32)
                    fcond(x.cond, getF32(regs[x.a]), getF32(regs[x.b]))
                else
                    fcond(x.cond, getF64(regs[x.a]), getF64(regs[x.b]))),
                .cvt => |x| regs[x.dst] = convert(x.to, x.from, regs[x.src]),
                .splat => |x| {
                    var v: Val = 0;
                    for (0..x.ty.lanes()) |l| v = setLane(x.ty, v, @intCast(l), regs[x.src]);
                    regs[x.dst] = v;
                },
                .extract => |x| regs[x.dst] = getLane(x.ty, regs[x.src], x.lane),
                .br => |tg| {
                    b = tg;
                    break;
                },
                .cbr => |x| {
                    b = if (if (x.w32) cond32(x.cond, toI(regs[x.a]), toI(regs[x.b])) else cond(x.cond, toI(regs[x.a]), toI(regs[x.b]))) x.then else x.@"else";
                    break;
                },
                .bra => |x| {
                    assignParams(regs, tmp, f.blocks.items[x.target].params, x.args);
                    b = x.target;
                    break;
                },
                .cbra => |x| {
                    const taken = cond(x.cond, toI(regs[x.a]), toI(regs[x.b]));
                    b = if (taken) x.then else x.@"else";
                    assignParams(regs, tmp, f.blocks.items[b].params, if (taken) x.then_args else x.else_args);
                    break;
                },
                .brtable => |x| {
                    b = x.targets[@min(@as(u32, @truncate(regs[x.index])), x.targets.len - 1)];
                    break;
                },
                .ret => |v| return toI(regs[v]),
                .ret2 => return error.Unsupported,
            }
        }
    }
}

/// Interpreter value helpers (also used by the optimizer to fold constants exactly as
/// `interpret` evaluates them).
pub fn fromI(v: i64) Val {
    return @as(u64, @bitCast(v));
}
pub fn toI(v: Val) i64 {
    return @bitCast(@as(u64, @truncate(v)));
}
pub fn getF32(v: Val) f32 {
    return @bitCast(@as(u32, @truncate(v)));
}
pub fn getF64(v: Val) f64 {
    return @bitCast(@as(u64, @truncate(v)));
}
pub fn fromF32(x: f32) Val {
    return @as(u32, @bitCast(x));
}
pub fn fromF64(x: f64) Val {
    return @as(u64, @bitCast(x));
}
/// Ordered float comparison (`fcmp`): false on NaN except `ne`.
pub fn fcond(c: FCond, a: anytype, b: @TypeOf(a)) bool {
    return switch (c) {
        .eq => a == b,
        .ne => a != b,
        .lt => a < b,
        .le => a <= b,
        .gt => a > b,
        .ge => a >= b,
    };
}
/// Lane `l` of vector type `t` as a scalar value (integer lanes sign-extended to i64).
pub fn getLane(tp: Type, v: Val, l: u8) Val {
    return switch (tp) {
        .v4i32 => fromI(@as(i32, @bitCast(@as(u32, @truncate(v >> (32 * @as(u7, @intCast(l)))))))),
        .v4f32 => @as(u32, @truncate(v >> (32 * @as(u7, @intCast(l))))),
        .v2i64, .v2f64 => @as(u64, @truncate(v >> (64 * @as(u7, @intCast(l))))),
        else => v,
    };
}
/// Replaces lane `l` of vector `v` with the scalar `x` (integer lanes truncate).
pub fn setLane(tp: Type, v: Val, l: u8, x: Val) Val {
    const w: u7 = if (tp == .v4i32 or tp == .v4f32) 32 else 64;
    const sh: u7 = w * @as(u7, @intCast(l));
    const mask: Val = (@as(Val, 1) << w) - 1;
    return (v & ~(mask << sh)) | ((x & mask) << sh);
}
fn scalarArith(op: TArith, tp: Type, a: Val, b: Val) Val {
    switch (tp) {
        .f32, .f64 => {
            const F = struct {
                fn run(comptime T: type, o: TArith, x: T, y: T) T {
                    return switch (o) {
                        .add => x + y,
                        .sub => x - y,
                        .mul => x * y,
                        .div => x / y,
                        // x86 minss/maxss semantics: the second operand when unordered or equal.
                        .min => if (x < y) x else y,
                        .max => if (x > y) x else y,
                        else => unreachable,
                    };
                }
            };
            return if (tp == .f32) fromF32(F.run(f32, op, getF32(a), getF32(b))) else fromF64(F.run(f64, op, getF64(a), getF64(b)));
        },
        else => {
            const x = toI(a);
            const y = toI(b);
            return fromI(switch (op) {
                .add => x +% y,
                .sub => x -% y,
                .mul => x *% y,
                .@"and" => x & y,
                .@"or" => x | y,
                .xor => x ^ y,
                else => unreachable,
            });
        },
    }
}
pub fn typedArith(op: TArith, tp: Type, a: Val, b: Val) Val {
    if (!tp.isVector()) return scalarArith(op, tp, a, b);
    var r: Val = 0;
    for (0..tp.lanes()) |l| r = setLane(tp, r, @intCast(l), scalarArith(op, tp.lane(), getLane(tp, a, @intCast(l)), getLane(tp, b, @intCast(l))));
    return r;
}
/// `cvt.<to>.<from>` on an interpreter value.
pub fn convert(to: Type, from: Type, v: Val) Val {
    return switch (to) {
        .i64 => fromI(if (from == .f32) floatToI(getF32(v)) else floatToI(getF64(v))),
        .f32 => if (from == .i64) fromF32(@floatFromInt(toI(v))) else fromF32(@floatCast(getF64(v))),
        .f64 => if (from == .i64) fromF64(@floatFromInt(toI(v))) else fromF64(getF32(v)),
        else => unreachable,
    };
}
/// Truncating float -> i64 (x86 `cvttsd2si`: NaN / out of range give minInt(i64)).
pub fn floatToI(x: anytype) i64 {
    if (std.math.isNan(x) or x >= 9.223372036854775807e18 or x < -9.223372036854775808e18) return std.math.minInt(i64);
    return @intFromFloat(x);
}

fn assignParams(regs: []Val, tmp: []Val, params: []const VReg, args: []const VReg) void {
    for (args, 0..) |a, i| tmp[i] = regs[a];
    for (params, 0..) |p, i| regs[p] = tmp[i];
}

/// The low `w` bits of `v`, zero- or sign-extended (narrow `load`).
pub fn extend(w: Width, signed: bool, v: u64) i64 {
    return switch (w) {
        .w8 => if (signed) @as(i8, @bitCast(@as(u8, @truncate(v)))) else @as(u8, @truncate(v)),
        .w16 => if (signed) @as(i16, @bitCast(@as(u16, @truncate(v)))) else @as(u16, @truncate(v)),
        .w32 => if (signed) @as(i32, @bitCast(@as(u32, @truncate(v)))) else @as(u32, @truncate(v)),
        .w64 => @bitCast(v),
    };
}

/// Offsets of the frame slots of `f` from a `max_slot_align`-aligned base, in declaration
/// order, into `offs`; returns the size of the slot area. The compilers lay slots out the
/// same way.
pub fn slotOffsets(f: *const Func, offs: []u32) u32 {
    var at: u32 = 0;
    for (f.slots.items, offs) |s, *o| {
        at = std.mem.alignForward(u32, at, s.@"align");
        o.* = at;
        at += s.size;
    }
    return std.mem.alignForward(u32, at, max_slot_align);
}

pub fn arith(op: Arith, a: i64, b: i64) i64 {
    return switch (op) {
        .add => a +% b,
        .sub => a -% b,
        .mul => a *% b,
        .@"and" => a & b,
        .@"or" => a | b,
        .xor => a ^ b,
        .shl => @bitCast(@as(u64, @bitCast(a)) << @intCast(b & 63)),
        .shr => @bitCast(@as(u64, @bitCast(a)) >> @intCast(b & 63)),
        .sar => a >> @intCast(b & 63),
        // Undefined cases (b == 0, minInt / -1) return 0 here; callers must avoid them.
        .sdiv => if (b == 0 or (a == std.math.minInt(i64) and b == -1)) 0 else @divTrunc(a, b),
        .srem => if (b == 0 or (a == std.math.minInt(i64) and b == -1)) 0 else @rem(a, b),
    };
}
/// `int` on interpreter values. Undefined divisions return 0 here; callers must avoid them.
pub fn intArith(op: IntOp, a: i64, b: i64) i64 {
    const ua: u64 = @bitCast(a);
    const ub: u64 = @bitCast(b);
    const x: u32 = @truncate(ua);
    const y: u32 = @truncate(ub);
    const sx: i32 = @bitCast(x);
    const sy: i32 = @bitCast(y);
    const bad = y == 0 or (sx == std.math.minInt(i32) and sy == -1);
    const r: u32 = switch (op) {
        .add32 => x +% y,
        .sub32 => x -% y,
        .mul32 => x *% y,
        .shl32 => x << @truncate(y),
        .shr32 => x >> @truncate(y),
        .sar32 => @bitCast(sx >> @truncate(y)),
        .rotl32 => std.math.rotl(u32, x, y % 32),
        .rotr32 => std.math.rotr(u32, x, y % 32),
        .sdiv32 => if (bad) 0 else @bitCast(@divTrunc(sx, sy)),
        .srem32 => if (bad) 0 else @bitCast(@rem(sx, sy)),
        .udiv32 => if (y == 0) 0 else x / y,
        .urem32 => if (y == 0) 0 else x % y,
        .rotl => return @bitCast(std.math.rotl(u64, ua, ub % 64)),
        .rotr => return @bitCast(std.math.rotr(u64, ua, ub % 64)),
        .udiv => return if (ub == 0) 0 else @bitCast(ua / ub),
        .urem => return if (ub == 0) 0 else @bitCast(ua % ub),
    };
    return r;
}
/// `un` on an interpreter value.
pub fn unary(op: UnOp, ty: Type, v: Val) Val {
    const x: u64 = @truncate(v);
    const w: u32 = @truncate(v);
    const F = struct {
        fn run(comptime T: type, o: UnOp, a: T) T {
            return switch (o) {
                .sqrt => @sqrt(a),
                .ceil => @ceil(a),
                .floor => @floor(a),
                .trunc => @trunc(a),
                .nearest => blk: {
                    // Ties to even; magnitudes from 2^(mantissa bits) on are integral already.
                    const big: T = if (T == f32) 0x1p23 else 0x1p52;
                    if (!(@abs(a) < big)) break :blk a;
                    const lower = @floor(a);
                    const d = a - lower;
                    const up = d > 0.5 or (d == 0.5 and @mod(lower, 2) != 0);
                    break :blk std.math.copysign(if (up) lower + 1 else lower, a);
                },
                else => unreachable,
            };
        }
    };
    return switch (op) {
        .zext32 => w,
        .sext8 => fromI(extend(.w8, true, x)),
        .sext16 => fromI(extend(.w16, true, x)),
        .sext32 => fromI(extend(.w32, true, x)),
        .clz32 => @clz(w),
        .ctz32 => @ctz(w),
        .popcnt32 => @popCount(w),
        .clz => @clz(x),
        .ctz => @ctz(x),
        .popcnt => @popCount(x),
        .bits, .frombits => if (ty == .f32) w else x,
        .abs => if (ty == .f32) w & 0x7fff_ffff else x & std.math.maxInt(i64),
        .neg => if (ty == .f32) w ^ 0x8000_0000 else x ^ (1 << 63),
        else => if (ty == .f32) fromF32(F.run(f32, op, getF32(v))) else fromF64(F.run(f64, op, getF64(v))),
    };
}
/// `cond` on the low 32 bits.
pub fn cond32(c: CondCode, a: i64, b: i64) bool {
    return cond(c, extend(.w32, true, @bitCast(a)), extend(.w32, true, @bitCast(b)));
}
pub fn cond(c: CondCode, a: i64, b: i64) bool {
    const ua: u64 = @bitCast(a);
    const ub: u64 = @bitCast(b);
    return switch (c) {
        .eq => a == b,
        .ne => a != b,
        .lt => a < b,
        .le => a <= b,
        .gt => a > b,
        .ge => a >= b,
        .ult => ua < ub,
        .ule => ua <= ub,
        .ugt => ua > ub,
        .uge => ua >= ub,
    };
}

// ---- tests ------------------------------------------------------------------------------
const t = std.testing;

pub const fib_src =
    \\func fib 1
    \\entry:
    \\  v1 = const 0      # a
    \\  v2 = const 1      # b
    \\  v3 = const 0      # i
    \\  v5 = const 1
    \\  br loop
    \\loop:
    \\  cbr lt v3 v0 body done
    \\body:
    \\  v4 = add v1 v2
    \\  v1 = copy v2
    \\  v2 = copy v4
    \\  v3 = add v3 v5
    \\  br loop
    \\done:
    \\  ret v1
;

test "ir: Tokens splits a line as std.mem.tokenizeAny does" {
    const testing = std.testing;
    const fixed = [_][]const u8{
        "",
        " ",
        ",,\t ",
        "v1 = call @f v2, v3",
        "  loc \"/a/b.rs\" 12 3",
        "x",
    };
    var buf: [4 * token_chunk + 7]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(0x7a6a);
    const alphabet = "ab ,\tv1@\"";
    for (0..fixed.len + buf.len + 2000) |case| {
        const line = if (case < fixed.len) fixed[case] else if (case - fixed.len < buf.len) line: {
            // A run of one character as long as a chunk or longer, with a separator at every place in turn.
            @memset(&buf, 'a');
            buf[case - fixed.len] = ',';
            break :line buf[0..];
        } else line: {
            const len = prng.random().uintAtMost(usize, buf.len);
            for (buf[0..len]) |*c| c.* = alphabet[prng.random().uintLessThan(usize, alphabet.len)];
            break :line buf[0..len];
        };
        var want = std.mem.tokenizeAny(u8, line, " \t,");
        var got: Tokens = .{ .text = line };
        while (true) {
            const peeked = got.peek();
            const w = want.next();
            const g = got.next();
            try testing.expectEqual(w == null, g == null);
            try testing.expectEqual(w == null, peeked == null);
            if (w == null) break;
            try testing.expectEqualStrings(w.?, g.?);
            try testing.expectEqualStrings(w.?, peeked.?);
        }
    }
}

test "ir: parse, verify, print round-trip, interpret" {
    var f = try parse(t.allocator, fib_src);
    defer f.deinit();
    try f.verify();
    try t.expectEqual(@as(i64, 55), try interpret(&f, &.{10}, 10_000));
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    try f.print(t.allocator, &out);
    var g = try parse(t.allocator, out.items);
    defer g.deinit();
    var out2: std.ArrayList(u8) = .empty;
    defer out2.deinit(t.allocator);
    try g.print(t.allocator, &out2);
    try t.expectEqualStrings(out.items, out2.items);
}

test "ir: verifier and parser reject bad input" {
    try t.expectError(error.UnknownLabel, parse(t.allocator, "func f 0\na:\n  br nowhere\n"));
    try t.expectError(error.Syntax, parse(t.allocator, "func f 0\na:\n  v0 = frob v1 v2\n"));
    try t.expectError(error.DuplicateLabel, parse(t.allocator, "func f 0\na:\na:\n"));
    var f = try parse(t.allocator, "func f 1\na:\n  v1 = add v0 v0\n");
    defer f.deinit();
    try t.expectError(error.MissingTerminator, f.verify());
    var g = Func.init(t.allocator);
    defer g.deinit();
    const b = try g.addBlock("a");
    try g.emit(b, .{ .ret = 0 });
    try g.emit(b, .{ .ret = 0 });
    try t.expectError(error.TerminatorNotLast, g.verify());
}

pub const fib_ssa_src =
    \\func fib 1
    \\entry:
    \\  v1 = const 0
    \\  v2 = const 1
    \\  v3 = const 0
    \\  v4 = const 1
    \\  br loop v1 v2 v3
    \\loop(v5 v6 v7):
    \\  cbr lt v7 v0 body done:v5
    \\body:
    \\  v8 = add v5 v6
    \\  v9 = add v7 v4
    \\  br loop v6 v8 v9
    \\done(v10):
    \\  ret v10
;

test "ir: block parameters - parse, SSA verify, print round-trip, interpret, lower" {
    var f = try parse(t.allocator, fib_ssa_src);
    defer f.deinit();
    try f.verifySsa(t.allocator);
    try t.expect(f.hasBlockParams());
    for ([_]i64{ 0, 1, 2, 10, 50 }) |n| {
        var p = try parse(t.allocator, fib_src);
        defer p.deinit();
        const want = try interpret(&p, &.{n}, 1 << 20);
        try t.expectEqual(want, try interpret(&f, &.{n}, 1 << 20));
        var g = try f.lowerBlockParams(t.allocator);
        defer g.deinit();
        try g.verify();
        try t.expect(!g.hasBlockParams());
        try t.expectEqual(want, try interpret(&g, &.{n}, 1 << 20));
    }
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    try f.print(t.allocator, &out);
    try t.expect(std.mem.indexOf(u8, out.items, "loop(v5 v6 v7):") != null);
    var g = try parse(t.allocator, out.items);
    defer g.deinit();
    var out2: std.ArrayList(u8) = .empty;
    defer out2.deinit(t.allocator);
    try g.print(t.allocator, &out2);
    try t.expectEqualStrings(out.items, out2.items);
}

test "ir: block parameters - parallel swap and verifier errors" {
    // b(v1 v2) receives (v2 v1): a swap that sequential copies would get wrong.
    const src =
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
    ;
    var f = try parse(t.allocator, src);
    defer f.deinit();
    try f.verifySsa(t.allocator);
    try t.expectEqual(@as(i64, 12), try interpret(&f, &.{ 1, 2 }, 100));
    var g = try f.lowerBlockParams(t.allocator);
    defer g.deinit();
    try t.expectEqual(@as(i64, 12), try interpret(&g, &.{ 1, 2 }, 100));

    var bad = try parse(t.allocator, "func f 1\na:\n  br b v0\nb(v1 v2):\n  ret v1\n");
    defer bad.deinit();
    try t.expectError(error.ArgCountMismatch, bad.verify());
    var nossa = try parse(t.allocator, "func f 1\na:\n  v1 = const 1\n  v1 = const 2\n  ret v1\n");
    defer nossa.deinit();
    try nossa.verify();
    try t.expectError(error.MultipleDefs, nossa.verifySsa(t.allocator));
}

test "ir: typed values - parse, type check, print round-trip, interpret" {
    const src =
        \\func k 2
        \\e:
        \\  v2 = cvt.f64.i64 v0
        \\  v3 = fconst.f64 0.5
        \\  v4 = mul.f64 v2 v3
        \\  v5 = cvt.f32.f64 v4
        \\  v6 = splat.v4f32 v5
        \\  v7 = add.v4f32 v6 v6
        \\  v8 = extract.v4f32 v7 3
        \\  v9 = cvt.i64.f32 v8
        \\  v10 = splat.v4i32 v1
        \\  v11 = mul.v4i32 v10 v10
        \\  v12 = extract.v4i32 v11 2
        \\  v13 = add v9 v12
        \\  v14 = fcmp.f64 lt v2 v4
        \\  v15 = add v13 v14
        \\  ret v15
    ;
    var f = try parse(t.allocator, src);
    defer f.deinit();
    try f.verify();
    try t.expect(!f.isIntOnly());
    const ty = try f.typeCheck(t.allocator);
    defer t.allocator.free(ty);
    try t.expectEqual(Type.f64, ty[4]);
    try t.expectEqual(Type.v4f32, ty[7]);
    try t.expectEqual(Type.f32, ty[8]);
    try t.expectEqual(Type.i64, ty[12]);
    // v0 = 6: 6*0.5 = 3 -> f32 3 -> splat+add 6 -> i64 6; v1 = 5: 25; lt(6.0, 3.0) = 0
    try t.expectEqual(@as(i64, 31), try interpret(&f, &.{ 6, 5 }, 100));
    // negative: lt(-4.0, -2.0) = 1; -2 -> -4 ; v1 = -3 -> 9 => -4 + 9 + 1
    try t.expectEqual(@as(i64, 6), try interpret(&f, &.{ -4, -3 }, 100));
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    try f.print(t.allocator, &out);
    var g = try parse(t.allocator, out.items);
    defer g.deinit();
    var out2: std.ArrayList(u8) = .empty;
    defer out2.deinit(t.allocator);
    try g.print(t.allocator, &out2);
    try t.expectEqualStrings(out.items, out2.items);
    try t.expectEqual(@as(i64, 31), try interpret(&g, &.{ 6, 5 }, 100));
}

test "ir: typed memory and type errors" {
    var mem: [4]f64 = .{ 1.5, 2.25, 0, 0 };
    const p: i64 = @intCast(@intFromPtr(&mem));
    const src =
        \\func m 1
        \\e:
        \\  v1 = load.v2f64 v0 0
        \\  v2 = add.v2f64 v1 v1
        \\  store.v2f64 v0 16 v2
        \\  v3 = load.f64 v0 24
        \\  v4 = cvt.i64.f64 v3
        \\  ret v4
    ;
    var f = try parse(t.allocator, src);
    defer f.deinit();
    const ty = try f.typeCheck(t.allocator);
    t.allocator.free(ty);
    try t.expectEqual(@as(i64, 4), try interpret(&f, &.{p}, 100));
    try t.expectEqual(@as(f64, 3.0), mem[2]);
    const bad = [_][]const u8{
        "func b 1\ne:\n  v1 = fconst.f64 1\n  v2 = add v1 v0\n  ret v2\n", // i64 add on f64
        "func b 1\ne:\n  v1 = div.v4i32 v0 v0\n  ret v0\n", // div on int vector (and operand types)
        "func b 1\ne:\n  v1 = fconst.f32 1\n  ret v1\n", // ret needs i64
        "func b 1\ne:\n  v1 = splat.v2f64 v0\n  ret v0\n", // lane type f64, got i64
        "func b 1\ne:\n  v1 = fconst.f64 1\n  v2 = extract.v2f64 v1 0\n  ret v0\n",
        "func b 1\ne:\n  v1 = fconst.f64 1\n  v1 = fconst.f32 1\n  ret v0\n", // conflicting defs
        // A never-defined vreg (i64 0) copied or passed into a float or vector vreg.
        "func b 1\ne:\n  v1 = fconst.f64 1\n  v1 = copy v9\n  ret v0\n",
        "func b 1\ne:\n  v1 = fconst.f32 1\n  v2 = copy v9\n  v1 = copy v2\n  ret v0\n",
        "func b 1\ne:\n  v1 = fconst.f64 1\n  br j v9\nj(v2):\n  v1 = add.f64 v1 v2\n  ret v0\n",
        "func b 1\ne:\n  v1 = fconst.f64 1\n  v3 = splat.v2f64 v1\n  cbr lt v0 v9 j:v3 j:v9\nj(v2):\n  ret v0\n",
        "func b 1\ne:\n  ret v0\ndead:\n  v1 = fconst.f64 1\n  v1 = copy v9\n  ret v0\n",
    };
    for (bad) |b| {
        var g = try parse(t.allocator, b);
        defer g.deinit();
        try t.expectError(error.TypeMismatch, g.typeCheck(t.allocator));
    }
    // Into i64 vregs the same reads are fine.
    var ok = try parse(t.allocator, "func b 1\ne:\n  v1 = copy v9\n  br j v9\nj(v2):\n  v1 = add v1 v2\n  ret v1\n");
    defer ok.deinit();
    t.allocator.free(try ok.typeCheck(t.allocator));
}

test "ir: op shapes match the ops, table-driven verify equals the op walk" {
    // Every tag: the shape's operands are those of `uses` / `def` (asserted by `Shape.of`).
    const args = [_]VReg{ 21, 22 };
    var samples = [_]Op{
        .{ .@"const" = .{ .dst = 1, .imm = -5 } },
        .{ .copy = .{ .dst = 1, .src = 2 } },
        .{ .arith = .{ .op = .sdiv, .dst = 1, .a = 2, .b = 3 } },
        .{ .load = .{ .dst = 1, .base = 2, .disp = 8, .ty = .f64 } },
        .{ .store = .{ .base = 1, .disp = -8, .src = 2, .ty = .f32 } },
        .{ .fconst = .{ .dst = 1, .ty = .f64, .bits = 7 } },
        .{ .typed = .{ .op = .add, .ty = .f64, .dst = 1, .a = 2, .b = 3 } },
        .{ .fcmp = .{ .cond = .lt, .ty = .f64, .dst = 1, .a = 2, .b = 3 } },
        .{ .cvt = .{ .to = .i64, .from = .f64, .dst = 1, .src = 2 } },
        .{ .splat = .{ .ty = .v2f64, .dst = 1, .src = 2 } },
        .{ .extract = .{ .ty = .v2f64, .dst = 1, .src = 2, .lane = 1 } },
        .{ .call = .{ .dst = 1, .addr = 0x1000, .args = &args } },
        .{ .slot = .{ .dst = 1, .index = 0 } },
        .{ .addr = .{ .dst = 1, .sym = 0, .addend = 4 } },
        .{ .landingpad = .{ .dst = 1, .catch_all = true } },
        .{ .int = .{ .op = .udiv, .dst = 1, .a = 2, .b = 3 } },
        .{ .un = .{ .op = .sqrt, .ty = .f64, .dst = 1, .src = 2 } },
        .{ .cmp = .{ .cond = .ult, .dst = 1, .a = 2, .b = 3 } },
        .{ .vconst = .{ .dst = 1, .lo = 5, .hi = 6 } },
        .{ .vun = .{ .op = .get_u, .ty = .i8, .lane = 3, .dst = 1, .src = 2 } },
        .{ .vbin = .{ .op = .set, .ty = .f32, .lane = 2, .dst = 1, .a = 2, .b = 3 } },
        .{ .vshuf = .{ .dst = 1, .a = 2, .b = 3, .mask = @splat(17) } },
        .{ .vsel = .{ .dst = 1, .c = 2, .a = 3, .b = 4 } },
        .{ .sel = .{ .dst = 1, .c = 2, .a = 3, .b = 4 } },
        .{ .loadx = .{ .dst = 1, .base = 2, .index = 3, .disp = 4 } },
        .{ .storex = .{ .base = 1, .index = 2, .disp = 4, .src = 3 } },
        .{ .br = 0 },
        .{ .cbr = .{ .cond = .eq, .a = 1, .b = 2, .then = 0, .@"else" = 0 } },
        .{ .bra = .{ .target = 0, .args = &args } },
        .{ .cbra = .{ .cond = .eq, .a = 1, .b = 2, .then = 0, .@"else" = 0, .then_args = &args, .else_args = &args } },
        .{ .brtable = .{ .index = 1, .targets = &.{0} } },
        .{ .ret = 1 },
        .{ .ret2 = .{ .a = 1, .b = 2 } },
    };
    try t.expectEqual(shapes.len, samples.len);
    for (&samples, 0..) |*o, i| {
        try t.expectEqual(i, @backingInt(std.meta.activeTag(o.*)));
        const sh = Shape.of(o);
        var buf: [2 + 2 * args.len]VReg = undefined;
        try t.expectEqual(sh.list, o.numUses() > 3 or o.* == .call or o.* == .bra);
        try t.expectEqual(sh.plain, !sh.list and !o.isTerminator());
        if (sh.plain) {
            // `check` names every vreg of the op, and nothing else.
            var want: [4]VReg = undefined;
            var k: usize = 0;
            for (o.uses(&buf)) |u| {
                want[k] = u;
                k += 1;
            }
            if (o.def()) |d| {
                want[k] = d;
                k += 1;
            }
            for (sh.check, 0..) |off, j| try t.expectEqual(want[if (j < k) j else 0], Shape.vreg(o, off));
        }
        try t.expectEqual(sh.ty != Shape.no_ty, o.* == .load or o.* == .store);
    }
    try t.expectEqual(Type.f64, Shape.typeAt(&samples[3], shapes[3].ty));
    try t.expectEqual(Type.f32, Shape.typeAt(&samples[4], shapes[4].ty));

    // `verify` against the op walk it replaced, on a function with every kind of op and on
    // each single-field corruption of it: the same result, error for error.
    var f = Func.init(t.allocator);
    defer f.deinit();
    f.params = 2;
    const b0 = try f.addBlock("b0");
    const b1 = try f.addBlock("b1");
    const b2 = try f.addBlock("b2");
    f.blocks.items[b2].params = try f.alloc().dupe(VReg, &.{ 8, 9 });
    for (samples[0..12]) |o| try f.emit(b0, o);
    for (samples[15..21]) |o| try f.emit(b0, o);
    try f.emit(b0, .{ .cbr = .{ .cond = .ne, .a = 1, .b = 2, .then = b1, .@"else" = b1 } });
    try f.emit(b1, .{ .cbra = .{ .cond = .eq, .a = 1, .b = 2, .then = b2, .@"else" = b2, .then_args = &args, .else_args = &args } });
    try f.emit(b2, .{ .ret = 3 });
    try f.verify();
    try f.checkWalk(undefined, true, false);
    const Same = struct {
        var seen: [8]anyerror = undefined;
        var nseen: usize = 0;
        fn check(g: *const Func) !void {
            const want = g.checkWalk(undefined, true, false);
            try t.expectEqual(want, g.verify());
            want catch |e| if (std.mem.indexOfScalar(anyerror, seen[0..nseen], e) == null) {
                seen[nseen] = e;
                nseen += 1;
            };
        }
    };
    const bad = f.num_vregs + 100;
    const long = try f.alloc().alloc(VReg, max_args + 1);
    @memset(long, 1);
    for (f.blocks.items) |*b| {
        for (b.ops.items) |*o| switch (o.*) {
            // Every vreg, block index and argument list in turn.
            inline else => |*x| {
                const P = @TypeOf(x.*);
                if (P == u32) {
                    const old = x.*;
                    x.* = bad;
                    try Same.check(&f);
                    x.* = old;
                } else inline for (@typeInfo(P).@"struct".field_names, @typeInfo(P).@"struct".field_types) |name, F| {
                    const old = @field(x, name);
                    if (F == u32) {
                        @field(x, name) = bad;
                        try Same.check(&f);
                    } else if (F == []const VReg) {
                        @field(x, name) = &.{ 1, bad };
                        try Same.check(&f);
                        @field(x, name) = &.{1};
                        try Same.check(&f);
                        @field(x, name) = long;
                        try Same.check(&f);
                    }
                    @field(x, name) = old;
                }
            },
        };
        // A block without a terminator, a terminator before the end.
        const ops = b.ops.items;
        const term = ops[ops.len - 1];
        ops[ops.len - 1] = .{ .@"const" = .{ .dst = 1, .imm = 0 } };
        try Same.check(&f);
        ops[ops.len - 1] = term;
        const first = ops[0];
        ops[0] = term;
        try Same.check(&f);
        ops[0] = first;
    }
    try f.verify();
    f.num_vregs = 3;
    try Same.check(&f);
    f.params = 4;
    try Same.check(&f);
    f.blocks.items.len = 0;
    try Same.check(&f);
    f.blocks.items.len = 3;
    // Every structural error occurred (`MultipleDefs` belongs to `verifySsa`).
    for ([_]anyerror{ error.EmptyFunction, error.MissingTerminator, error.TerminatorNotLast, error.BadBlock, error.BadVReg, error.TooManyArgs, error.ArgCountMismatch }) |e| {
        try t.expect(std.mem.indexOfScalar(anyerror, Same.seen[0..Same.nseen], e) != null);
    }
}

test "ir: int-only check" {
    var f = try parse(t.allocator, fib_src);
    defer f.deinit();
    try t.expect(f.isIntOnly());
    var g = try parse(t.allocator, "func b 0\ne:\n  v0 = fconst.f64 1\n  v1 = cvt.i64.f64 v0\n  ret v1\n");
    defer g.deinit();
    try t.expect(!g.isIntOnly());
    try t.expectEqual(@as(i64, 1), try interpret(&g, &.{}, 10));
}

test "ir: malformed input is an error, not a panic" {
    const bad = [_][]const u8{
        "func f 0\n:\n",
        "func f 0\na)(:\n  ret v0\n",
        "func f 0\na:\n  v4294967295 = const 1\n  ret v0\n",
        "func f 1\na:\n  v1 = call 0" ++ comptime blk: {
            var args: []const u8 = "";
            for (0..max_args + 1) |_| args = args ++ " v0";
            break :blk args;
        } ++ "\n  ret v1\n",
        "func f 1\na:\n  br a v0 v0 v0 v0 v0 v0 v0 v0 v0 v0 v0 v0 v0 v0 v0 v0 v0\n",
    };
    // Rejected by `parse` or, for edge-argument counts, by `verify`.
    for (bad) |src| {
        if (parse(std.testing.allocator, src)) |f_| {
            var f = f_;
            defer f.deinit();
            if (f.verify()) |_| return error.TestUnexpectedResult else |_| {}
        } else |_| {}
    }
}

test "ir: text - separator-only lines, vreg limit, NaN constants, unnamed and unverified functions" {
    // A line of separators only is skipped.
    var f = try parse(t.allocator, "func f 1\na:\n , ,\n  ret v0\n");
    defer f.deinit();
    try t.expectEqual(@as(i64, 7), try interpret(&f, &.{7}, 10));
    // Every pass allocates per vreg: a sparse number must not turn one line into gigabytes.
    try t.expectError(error.Overflow, parse(t.allocator, "func f 0\na:\n  v1048576 = const 1\n  ret v0\n"));
    try t.expectError(error.Overflow, parse(t.allocator, "func f 0\na:\n  ret v4000000000\n"));
    try t.expectError(error.Overflow, parse(t.allocator, "func f 1048577\na:\n  ret v0\n"));

    // NaN sign and payload survive print -> parse, and a function without a name prints as
    // text that parses.
    var g = Func.init(t.allocator);
    defer g.deinit();
    const b = try g.addBlock("a");
    try g.emit(b, .{ .fconst = .{ .dst = 0, .ty = .f64, .bits = 0xfff8_0000_0000_1234 } });
    try g.emit(b, .{ .fconst = .{ .dst = 1, .ty = .f32, .bits = 0xffc0_0001 } });
    try g.emit(b, .{ .ret = 2 });
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    try g.print(t.allocator, &out);
    var h = try parse(t.allocator, out.items);
    defer h.deinit();
    for (g.blocks.items[0].ops.items[0..2], h.blocks.items[0].ops.items[0..2]) |want, got| {
        try t.expectEqual(want.fconst.ty, got.fconst.ty);
        try t.expectEqual(want.fconst.bits, got.fconst.bits);
    }
    try t.expectError(error.Overflow, parse(t.allocator, "func f 0\na:\n  v0 = fconst.f32 bits:0x100000000\n  ret v1\n"));

    // Printing a function `verify` rejects (a branch to a block that does not exist) is safe.
    g.blocks.items[0].ops.items[2] = .{ .cbr = .{ .cond = .eq, .a = 2, .b = 2, .then = 0, .@"else" = 9 } };
    try t.expectError(error.BadBlock, g.verify());
    out.clearRetainingCapacity();
    try g.print(t.allocator, &out);
    try t.expect(std.mem.indexOf(u8, out.items, "<bad-block>") != null);
}

fn sum7(a: i64, b: i64, c: i64, d: i64, e: i64, g: i64, h: i64) callconv(.c) i64 {
    return a + 2 * b + 3 * c + 4 * d + 5 * e + 6 * g + 7 * h;
}

test "ir: interpreter calls with more than 6 arguments" {
    var f = Func.init(std.testing.allocator);
    defer f.deinit();
    f.params = 1;
    f.num_vregs = 1;
    const e = try f.addBlock("e");
    const args = try f.alloc().dupe(VReg, &.{ 0, 0, 0, 0, 0, 0, 0 });
    try f.emit(e, .{ .call = .{ .dst = 1, .addr = @intFromPtr(&sum7), .args = args } });
    try f.emit(e, .{ .ret = 1 });
    try f.verify();
    try std.testing.expectEqual(@as(i64, 28), try interpret(&f, &.{1}, 100));
}

test "ir: operand constraints survive forward copies and undefined defaults" {
    var f = try parse(t.allocator,
        \\func forward 0
        \\e:
        \\  v1 = copy v2
        \\  v3 = add.f64 v1 v2
        \\  v2 = fconst.f64 1
        \\  v0 = cvt.i64.f64 v3
        \\  ret v0
    );
    defer f.deinit();
    const ty = try f.typeCheck(t.allocator);
    defer t.allocator.free(ty);
    try t.expectEqualSlices(Type, &.{ .i64, .f64, .f64, .f64 }, ty);
    for ([_][]const u8{
        "func f 0\ne:\n v0 = add.f64 v1 v1\n v2 = cvt.i64.f64 v0\n ret v2\n", // undefined source defaults to i64
        "func f 0\ne:\n v0 = add v1 v1\n v2 = add.f64 v1 v1\n v1 = fconst.f64 1\n ret v0\n", // conflicting forward uses
        "func f 0\ne:\n v0 = copy v1\n v1 = copy v0\n v2 = add.f64 v0 v1\n v3 = cvt.i64.f64 v2\n ret v3\n", // untyped copy cycle
    }) |src| {
        var bad = try parse(t.allocator, src);
        defer bad.deinit();
        try t.expectError(error.TypeMismatch, bad.typeCheck(t.allocator));
    }
}

test "interpreter uses the supplied allocator" {
    var f = try parse(std.testing.allocator, "func f 1\ne:\n  ret v0\n");
    defer f.deinit();
    try std.testing.expectEqual(@as(i64, 42), try interpretWithAllocator(std.testing.allocator, &f, &.{42}, 10));
    try std.testing.expectError(error.StepLimit, interpretWithAllocator(std.testing.allocator, &f, &.{42}, 0));
    try std.testing.expectError(error.OutOfMemory, interpretWithAllocator(std.testing.failing_allocator, &f, &.{42}, 10));
}

test "ir: block parameters beyond max_args (SSA joins with many live values)" {
    // 40 values rotate through a loop header's parameters: every iteration v[i] <- v[i+1].
    var f = Func.init(t.allocator);
    defer f.deinit();
    f.name = "rot";
    f.params = 1;
    _ = f.newVReg(); // v0 = n
    const n_vals = 40;
    const entry = try f.addBlock("entry");
    const loop = try f.addBlock("loop");
    const done = try f.addBlock("done");
    var init_args: [n_vals + 1]VReg = undefined;
    for (0..n_vals) |i| {
        init_args[i] = f.newVReg();
        try f.emit(entry, .{ .@"const" = .{ .dst = init_args[i], .imm = @intCast(i) } });
    }
    init_args[n_vals] = f.newVReg(); // counter
    try f.emit(entry, .{ .@"const" = .{ .dst = init_args[n_vals], .imm = 0 } });
    try f.emit(entry, .{ .bra = .{ .target = loop, .args = try f.alloc().dupe(VReg, &init_args) } });
    var params: [n_vals + 1]VReg = undefined;
    for (&params) |*p| p.* = f.newVReg();
    f.blocks.items[loop].params = try f.alloc().dupe(VReg, &params);
    const one = f.newVReg();
    try f.emit(loop, .{ .@"const" = .{ .dst = one, .imm = 1 } });
    const next = f.newVReg();
    try f.emit(loop, .{ .arith = .{ .op = .add, .dst = next, .a = params[n_vals], .b = one } });
    var back: [n_vals + 1]VReg = undefined;
    for (0..n_vals) |i| back[i] = params[(i + 1) % n_vals];
    back[n_vals] = next;
    try f.emit(loop, .{ .cbra = .{ .cond = .lt, .a = next, .b = 0, .then = loop, .@"else" = done, .then_args = try f.alloc().dupe(VReg, &back), .else_args = &.{} } });
    try f.emit(done, .{ .ret = params[0] });
    try f.verifySsa(t.allocator);
    // After n iterations (n >= 1) the header saw n-1 rotations when it last ran.
    for ([_]i64{ 1, 2, 5, 41, 100 }) |n| {
        const want: i64 = @mod(n - 1, n_vals);
        try t.expectEqual(want, try interpret(&f, &.{n}, 100_000));
        var g = try f.lowerBlockParams(t.allocator);
        defer g.deinit();
        try t.expectEqual(want, try interpret(&g, &.{n}, 100_000));
    }
    // The printed form (unique edge block names) parses back to the same behavior.
    var lowered = try f.lowerBlockParams(t.allocator);
    defer lowered.deinit();
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(t.allocator);
    try lowered.print(t.allocator, &text);
    var reparsed = try parse(t.allocator, text.items);
    defer reparsed.deinit();
    try t.expectEqual(@as(i64, 4), try interpret(&reparsed, &.{5}, 100_000));
}

test "ir: landing pads - text, verify, live-in check" {
    const src =
        \\func f 1
        \\slot 8 8
        \\personality @pers
        \\e:
        \\  v1 = call @g v0 unwind pad
        \\  ret v1
        \\pad:
        \\  v2 = landingpad.catch
        \\  v3 = call @resume v2
        \\  br e2
        \\e2:
        \\  v4 = landingpad
        \\  ret v4
        \\
    ;
    var f = try parse(t.allocator, src);
    defer f.deinit();
    // `e2` starts with a landingpad but is a branch target.
    try t.expectError(error.BadPad, f.verify());
    var g = try parse(t.allocator,
        \\func f 1
        \\personality @pers
        \\e:
        \\  v1 = call @g v0 unwind pad
        \\  ret v1
        \\pad:
        \\  v2 = landingpad
        \\  v3 = call @resume v2
        \\  ret v3
        \\
    );
    defer g.deinit();
    try g.verify();
    try t.expect(g.needsObject() and g.hasPads());
    try g.checkPads(t.allocator);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    try g.print(t.allocator, &out);
    try t.expectEqualStrings(
        \\func f 1
        \\personality @pers
        \\e:
        \\  v1 = call @g v0 unwind pad
        \\  ret v1
        \\pad:
        \\  v2 = landingpad
        \\  v3 = call @resume v2
        \\  ret v3
        \\
    , out.items);
    try t.expectError(error.Unsupported, interpret(&g, &.{1}, 100));
    // v0 read in the pad: live into it.
    var h = try parse(t.allocator,
        \\func f 1
        \\personality @pers
        \\e:
        \\  v1 = call @g v0 unwind pad
        \\  ret v1
        \\pad:
        \\  v2 = landingpad
        \\  ret v0
        \\
    );
    defer h.deinit();
    try h.verify();
    try t.expectError(error.PadLiveIn, h.checkPads(t.allocator));
    // A pad without a personality, a landingpad not first, in the entry block.
    for ([_][]const u8{
        "func f 1\ne:\n  v1 = call @g v0 unwind p\n  ret v1\np:\n  v2 = landingpad\n  ret v2\n",
        "func f 1\npersonality @p\ne:\n  v1 = call @g v0 unwind p\n  ret v1\np:\n  v3 = const 1\n  v2 = landingpad\n  ret v2\n",
        "func f 1\npersonality @p\ne:\n  v2 = landingpad\n  ret v2\n",
    }) |s| {
        var k = try parse(t.allocator, s);
        defer k.deinit();
        try t.expectError(error.BadPad, k.verify());
    }
    try t.expectError(error.UnknownLabel, parse(t.allocator, "func f 1\ne:\n  v1 = call @g v0 unwind nowhere\n  ret v1\n"));
    try t.expectError(error.Syntax, parse(t.allocator, "func f 1\ne:\n  v1 = landingpad.cleanup\n  ret v1\n"));
}

test "ir: volatile loads and stores - text, object code" {
    const src =
        \\func f 1
        \\e:
        \\  v1 = load v0 0 volatile
        \\  v2 = load.u8 v0 1 volatile
        \\  v3 = load.f64 v0 8 volatile
        \\  store.i16 v0 2 v2 volatile
        \\  store.f64 v0 16 v3 volatile
        \\  store v0 24 v1
        \\  ret v1
        \\
    ;
    var f = try parse(t.allocator, src);
    defer f.deinit();
    try f.verify();
    // The optimizer leaves object code alone, which is what keeps a volatile access as written.
    try t.expect(f.needsObject());
    const ops = f.blocks.items[0].ops.items;
    try t.expect(ops[0].load.@"volatile" and ops[1].load.@"volatile" and ops[2].load.@"volatile");
    try t.expect(ops[3].store.@"volatile" and ops[4].store.@"volatile" and !ops[5].store.@"volatile");
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    try f.print(t.allocator, &out);
    try t.expectEqualStrings(src, out.items);
    // A plain 64-bit access alone is still JIT code.
    var g = try parse(t.allocator, "func f 1\ne:\n  v1 = load v0 0\n  store v0 8 v1\n  ret v1\n");
    defer g.deinit();
    try t.expect(!g.needsObject());
    for ([_][]const u8{
        "func f 1\ne:\n  v1 = load v0 0 nonvolatile\n  ret v1\n",
        "func f 1\ne:\n  v1 = load v0 0 volatile volatile\n  ret v1\n",
        "func f 1\ne:\n  v1 = copy v0 volatile\n  ret v1\n",
        "func f 1\ne:\n  store v0 0 v0 v0\n  ret v0\n",
    }) |bad| try t.expectError(error.Syntax, parse(t.allocator, bad));
}

test "ir: tlsaddr - text, verify" {
    const src =
        \\func f 0
        \\e:
        \\  v0 = tlsaddr @x
        \\  v1 = load v0 0
        \\  ret v1
        \\
    ;
    var f = try parse(t.allocator, src);
    defer f.deinit();
    try f.verify();
    try t.expect(f.needsObject());
    const c = f.blocks.items[0].ops.items[0].call;
    try t.expect(c.tls and c.args.len == 0 and std.mem.eql(u8, f.symName(c.sym).name, "x"));
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    try f.print(t.allocator, &out);
    try t.expectEqualStrings(src, out.items);
    try t.expectError(error.Syntax, parse(t.allocator, "func f 0\ne:\n  v0 = tlsaddr x\n  ret v0\n"));
    try t.expectError(error.Syntax, parse(t.allocator, "func f 0\ne:\n  v0 = tlsaddr @x @y\n  ret v0\n"));
    // A thread-local access has no arguments and lands in no pad.
    var g = try parse(t.allocator, src);
    defer g.deinit();
    const op = &g.blocks.items[0].ops.items[0].call;
    op.args = &.{1};
    try t.expectError(error.ArgCountMismatch, g.verify());
    op.args = &.{};
    op.ret_ty = .f64;
    try t.expectError(error.BadTls, g.verify());
}

test "ir: source positions - text, verify, block parameter lowering" {
    const src =
        \\func f 1
        \\e:
        \\  loc "a.rs" 3
        \\  v1 = const 0
        \\  br loop v0 v1
        \\loop(v2 v3):
        \\  loc "b.rs" 7 12
        \\  v4 = add v3 v2
        \\  v5 = const 1
        \\  loc "a.rs" 9
        \\  v6 = sub v2 v5
        \\  cbr gt v6 v1 loop:v6:v4 done:v4
        \\done(v7):
        \\  ret v7
        \\
    ;
    var f = try parse(t.allocator, src);
    defer f.deinit();
    try f.verifySsa(t.allocator);
    try t.expect(f.needsObject());
    try t.expectEqual(@as(usize, 2), f.files.items.len);
    try t.expectEqual(@as(usize, 3), f.locs.items.len);
    try t.expectEqual(@as(u32, 12), f.locs.items[1].column);
    try t.expectEqual(@as(u32, 0), f.locs.items[2].column);
    try t.expectEqual(@as(i64, 10), try interpret(&f, &.{4}, 1 << 10));
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    try f.print(t.allocator, &out);
    try t.expectEqualStrings(src, out.items);
    // Lowering inserts copies before the branches: the positions keep their ops.
    var g = try f.lowerBlockParams(t.allocator);
    defer g.deinit();
    try g.verify();
    for (g.locs.items, [_]std.meta.Tag(Op){ .@"const", .arith, .arith }) |l, want|
        try t.expectEqual(want, std.meta.activeTag(g.blocks.items[l.block].ops.items[l.op]));
    try t.expectEqual(@as(i64, 10), try interpret(&g, &.{4}, 1 << 10));
    // Out of range, out of order, an unknown file.
    const bad = [_]Loc{
        .{ .block = 0, .op = 2, .file = 0, .line = 1 },
        .{ .block = 3, .op = 0, .file = 0, .line = 1 },
        .{ .block = 0, .op = 0, .file = 2, .line = 1 },
    };
    for (bad) |l| {
        var h = try parse(t.allocator, src);
        defer h.deinit();
        try h.locs.append(h.alloc(), l);
        try t.expectError(error.BadLoc, h.verify());
    }
    var h = try parse(t.allocator, src);
    defer h.deinit();
    std.mem.swap(Loc, &h.locs.items[0], &h.locs.items[1]);
    try t.expectError(error.BadLoc, h.verify());
    try t.expectError(error.Syntax, parse(t.allocator, "func f 1\ne:\n  loc a.rs 3\n  ret v0\n"));
    try t.expectError(error.Syntax, parse(t.allocator, "func f 1\ne:\n  loc \"a.rs\" 3 4 5\n  ret v0\n"));
}

test "ir: optional narrow ABI metadata round trips and legacy syntax stays identical" {
    const src =
        \\func f 3 i64.s8 f32 i64.u16
        \\e:
        \\  v3 = call @callee v0.s8 v1 v2.u16
        \\  ret v3
        \\
    ;
    var f = try parse(t.allocator, src);
    defer f.deinit();
    try f.verify();
    const types = try f.typeCheck(t.allocator);
    defer t.allocator.free(types);
    try t.expectEqual(Type.i64, types[0]);
    try t.expectEqual(ArgAbi{ .width = .w8, .signed = true }, f.paramAbi(0));
    try t.expectEqual(ArgAbi{ .width = .w16 }, f.blocks.items[0].ops.items[0].call.argAbi(2));
    try t.expect(f.hasArgAbi() and f.needsObject());
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    try f.print(t.allocator, &out);
    try t.expectEqualStrings(src, out.items);
    var g = try f.lowerBlockParams(t.allocator);
    defer g.deinit();
    try t.expectEqual(f.paramAbi(0), g.paramAbi(0));
    try t.expectEqual(f.blocks.items[0].ops.items[0].call.argAbi(2), g.blocks.items[0].ops.items[0].call.argAbi(2));
    try t.expectError(error.Unsupported, interpret(&f, &.{ 1, 2, 3 }, 100));

    const legacy = "func old 2\ne:\n  v2 = call 0x1234 v0 v1\n  ret v2\n";
    var old = try parse(t.allocator, legacy);
    defer old.deinit();
    try t.expect(!old.hasArgAbi());
    try t.expectEqual(@as(usize, 0), old.param_abi.len);
    try t.expectEqual(@as(usize, 0), old.blocks.items[0].ops.items[0].call.arg_abi.len);
    out.clearRetainingCapacity();
    try old.print(t.allocator, &out);
    try t.expectEqualStrings(legacy, out.items);

    var bad = try parse(t.allocator, "func f 1 f32.s8 -> f32\ne:\n  ret v0\n");
    defer bad.deinit();
    try t.expectError(error.BadWidth, bad.verify());
    var bad_sret = try parse(t.allocator, "func f 1 i64.u8 sret\ne:\n  ret v0\n");
    defer bad_sret.deinit();
    try t.expectError(error.BadWidth, bad_sret.verify());
    var bad_call = try parse(t.allocator, "func f 1 f32\ne:\n  v1 = call @x v0.u8\n  ret v1\n");
    defer bad_call.deinit();
    try t.expectError(error.TypeMismatch, bad_call.typeCheck(t.allocator));
}

test "ir: vector ABI is explicit, round trips, and preserves legacy refusals" {
    const src = "func f 2 v2i64 v2i64 -> v2i64\nvector_abi\ne:\n  v2 = call.v2i64 @x v0 v1\n  ret v2\n";
    var f = try parse(t.allocator, src);
    defer f.deinit();
    try f.verify();
    const inferred = try f.typeCheck(t.allocator);
    defer t.allocator.free(inferred);
    try t.expectEqual(Type.v2i64, inferred[2]);
    try t.expect(f.vector_abi and f.needsObject());
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    try f.print(t.allocator, &out);
    try t.expectEqualStrings(src, out.items);
    var g = try f.lowerBlockParams(t.allocator);
    defer g.deinit();
    try t.expect(g.vector_abi);
    try t.expectError(error.Unsupported, interpret(&f, &.{ 1, 2 }, 100));
    var old = try parse(t.allocator, "func f 2 v2i64 v2i64 -> v2i64\ne:\n  v2 = call.v2i64 @x v0 v1\n  ret v2\n");
    defer old.deinit();
    try t.expectError(error.TypeMismatch, old.typeCheck(t.allocator));
    var bad = try parse(t.allocator, "func f 1 v2i64 -> v2i64 i64\nvector_abi\ne:\n  v1 = const 1\n  ret2 v0 v1\n");
    defer bad.deinit();
    try t.expectError(error.TypeMismatch, bad.typeCheck(t.allocator));
    var bad_call = try parse(t.allocator, "func f 1 v2i64\nvector_abi\ne:\n  v1, v2 = call.v2i64.i64 @x v0\n  ret v2\n");
    defer bad_call.deinit();
    try t.expectError(error.TypeMismatch, bad_call.typeCheck(t.allocator));
}

test "ir: vector arguments beside an indirect or pair result need the vector ABI" {
    const srcs = [_][]const u8{
        "func s 2 i64 v2i64 sret\nvector_abi\ne:\n  v2 = call @x sret v0 v1\n  ret v0\n",
        "func p 1 v4f32 -> i64 i64\nvector_abi\ne:\n  v1, v2 = call.i64.i64 @x v0\n  ret2 v1 v2\n",
        "func m 1 v2i64 -> i64 f64\nvector_abi\ne:\n  v1, v2 = call.i64.f64 @x v0\n  ret2 v1 v2\n",
    };
    for (srcs) |src| {
        var f = try parse(t.allocator, src);
        defer f.deinit();
        t.allocator.free(try f.verifyTypeCheck(t.allocator));
        f.vector_abi = false;
        try t.expectError(error.TypeMismatch, f.verifyTypeCheck(t.allocator));
    }
}

test "ir: opaque vector shape metadata roundtrip allows only transport" {
    const src = "func f 2 i64 v2i64 -> v2i64\nvector_abi\nvector_shape v1 i8x8\nvector_shape v2 i8x8\nvector_shape v3 i8x8\nvector_return i8x8\ne:\n  v2 = copy v1\n  store.v2i64 v0 0 v2\n  v3 = load.v2i64 v0 0\n  ret v3\n";
    var f = try parse(t.allocator, src);
    defer f.deinit();
    const types = try f.verifyTypeCheck(t.allocator);
    defer t.allocator.free(types);
    try t.expect(f.needsObject() and f.hasVectorShapes());
    try t.expectEqual(@as(?VectorShape, .i8x8), f.vectorShape(3));
    try t.expectEqual(@as(?VectorShape, null), f.vectorShape(0));
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    try f.print(t.allocator, &out);
    try t.expectEqualStrings(src, out.items);
    try t.expectError(error.Unsupported, f.lowerBlockParams(t.allocator));
    try t.expectError(error.Unsupported, interpret(&f, &.{ 0, 0 }, 20));
}

test "ir: opaque vector metadata rejects invalid shapes and legacy lane operations" {
    const bad = [_][]const u8{
        "func f 1 i64\nvector_abi\nvector_shape v0 i8x8\ne:\n  ret v0\n",
        "func f 1 v2i64 -> v2i64\nvector_shape v0 i8x8\nvector_return i8x8\ne:\n  ret v0\n",
        "func f 1 v2i64 -> v2i64\nvector_abi\nvector_shape v0 i8x8\nvector_return i64x1\ne:\n  ret v0\n",
        "func f 1 v2i64 -> v2i64\nvector_abi\nvector_shape v0 i8x8\nvector_return i8x8\ne:\n  v1 = copy v0\n  ret v1\n",
        "func f 1 v2i64 -> v2i64\nvector_abi\nvector_shape v0 i8x8\nvector_shape v1 i8x8\nvector_return i8x8\ne:\n  v1 = add.v2i64 v0 v0\n  ret v1\n",
        "func f 1 v2i64\nvector_abi\nvector_shape v0 i64x1\ne:\n  v1 = extract.v2i64 v0 0\n  ret v1\n",
        "func f 1 v2i64 -> v2i64\nvector_abi\nvector_shape v0 i8x8\nvector_return i8x8\ne:\n  br next v0\nnext(v1):\n  ret v1\n",
    };
    for (bad) |src| {
        var f = try parse(t.allocator, src);
        defer f.deinit();
        try t.expectError(error.TypeMismatch, f.verifyTypeCheck(t.allocator));
    }
    try t.expectError(error.Syntax, parse(t.allocator, "func f 1 v2i64\nvector_abi\nvector_shape v0 i8x8\nvector_shape v0 i64x1\ne:\n  ret v0\n"));
    try t.expectError(error.Syntax, parse(t.allocator, "func f 1 v2i64\nvector_return i8x8\nvector_return i64x1\ne:\n  ret v0\n"));
    try t.expectError(error.BadVReg, parse(t.allocator, "func f 1 v2i64\nvector_shape v1 i8x8\ne:\n  ret v0\n"));
}

test "ir: opaque splat and same-shape bitwise only" {
    const good = "func splat 1 i64 -> v2i64\nvector_abi\nvector_shape v1 i8x8\nvector_shape v2 i8x8\nvector_return i8x8\ne:\n  v1 = splat.v2i64 v0\n  v2 = xor.v2i64 v1 v1\n  ret v2\n";
    var f = try parse(t.allocator, good);
    defer f.deinit();
    t.allocator.free(try f.verifyTypeCheck(t.allocator));
    try t.expectError(error.Unsupported, interpret(&f, &.{1}, 20));
    const bad = [_][]const u8{
        "func f 2 v2i64 v2i64 -> v2i64\nvector_abi\nvector_shape v0 i8x8\nvector_shape v1 i64x1\nvector_shape v2 i8x8\nvector_return i8x8\ne:\n  v2 = xor.v2i64 v0 v1\n  ret v2\n",
        "func f 2 v2i64 v2i64 -> v2i64\nvector_abi\nvector_shape v0 i8x8\nvector_shape v2 i8x8\nvector_return i8x8\ne:\n  v2 = or.v2i64 v0 v1\n  ret v2\n",
        "func f 2 v2i64 v2i64 -> v2i64\nvector_abi\nvector_shape v0 i8x8\nvector_shape v1 i8x8\ne:\n  v2 = and.v2i64 v0 v1\n  ret v2\n",
    };
    for (bad) |src| {
        var g = try parse(t.allocator, src);
        defer g.deinit();
        try t.expectError(error.TypeMismatch, g.verifyTypeCheck(t.allocator));
    }
}

test "ir: opaque equality is opt-in and requires identical explicit shapes" {
    const src = "func f 2 v2i64 v2i64 -> v2i64\nvector_abi\nvector_shape v0 i8x8\nvector_shape v1 i8x8\nvector_shape v2 i8x8\nvector_return i8x8\ne:\n  v2 = fcmp.v2i64 eq v0 v1\n  ret v2\n";
    var f = try parse(t.allocator, src);
    defer f.deinit();
    const types = try f.verifyTypeCheck(t.allocator);
    defer t.allocator.free(types);
    try t.expectEqual(Type.v2i64, types[2]);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    try f.print(t.allocator, &out);
    try t.expectEqualStrings(src, out.items);
    const bad = [_][]const u8{
        "func f 2 v2i64 v2i64 -> v2i64\nvector_abi\ne:\n  v2 = fcmp.v2i64 eq v0 v1\n  ret v2\n",
        "func f 2 v2i64 v2i64 -> v2i64\nvector_abi\nvector_shape v0 i8x8\nvector_shape v1 i64x1\nvector_shape v2 i8x8\nvector_return i8x8\ne:\n  v2 = fcmp.v2i64 eq v0 v1\n  ret v2\n",
        "func f 2 v2i64 v2i64 -> v2i64\nvector_abi\nvector_shape v0 i8x8\nvector_shape v1 i8x8\nvector_shape v2 i8x8\nvector_return i8x8\ne:\n  v2 = fcmp.v2i64 ne v0 v1\n  ret v2\n",
        "func f 2 v2i64 v2i64 -> v2i64\nvector_abi\nvector_shape v0 i8x8\nvector_shape v1 i8x8\ne:\n  v2 = fcmp.v2i64 eq v0 v1\n  ret v2\n",
    };
    for (bad) |text| {
        var g = try parse(t.allocator, text);
        defer g.deinit();
        try t.expectError(error.TypeMismatch, g.verifyTypeCheck(t.allocator));
    }
}

test "ir: opaque reduce all sign bits is explicit and scalar only" {
    const src = "func f 1 v2i64\nvector_abi\nvector_shape v0 i8x8\ne:\n  v1 = reduce_all_sign.v2i64 v0\n  ret v1\n";
    var f = try parse(t.allocator, src);
    defer f.deinit();
    const types = try f.verifyTypeCheck(t.allocator);
    defer t.allocator.free(types);
    try t.expectEqual(Type.i64, types[1]);
    try t.expect(f.blocks.items[0].ops.items[0].extract.all_sign_bits);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    try f.print(t.allocator, &out);
    try t.expectEqualStrings(src, out.items);
    try t.expectError(error.Unsupported, interpret(&f, &.{0}, 20));
    // A programmatic invalid lane, or source without metadata, is refused.
    f.blocks.items[0].ops.items[0].extract.lane = 1;
    try t.expectError(error.TypeMismatch, f.verifyTypeCheck(t.allocator));
    var bad = try parse(t.allocator, "func f 1 v2i64\nvector_abi\ne:\n  v1 = reduce_all_sign.v2i64 v0\n  ret v1\n");
    defer bad.deinit();
    try t.expectError(error.TypeMismatch, bad.verifyTypeCheck(t.allocator));
    var old = try parse(t.allocator, "func f 1 v2i64\nvector_abi\ne:\n  v1 = extract.v2i64 v0 1\n  ret v1\n");
    defer old.deinit();
    const old_types = try old.verifyTypeCheck(t.allocator);
    defer t.allocator.free(old_types);
    try t.expect(!old.blocks.items[0].ops.items[0].extract.all_sign_bits);
    try t.expectEqual(Type.i64, old_types[1]);
}

test "ir: opaque arguments and locals may coexist with scalar pair and sret" {
    const good = [_][]const u8{
        "func p 2 i64 i64 -> i64 i64\nvector_abi\nvector_shape v2 i8x8\ne:\n  v2 = load.v2i64 v0 0\n  v3 = reduce_all_sign.v2i64 v2\n  ret2 v3 v1\n",
        "func s 3 sret\nvector_abi\nvector_shape v3 i8x16\nvector_shape v4 i8x16\ne:\n  v3 = load.v2i64 v1 0\n  v4 = call.v2i64 @x v3\n  store.v2i64 v0 0 v4\n  store v0 16 v2\n  ret v0\n",
        "func p 1 v2i64 -> i64 i64\nvector_abi\nvector_shape v0 i8x8\ne:\n  v1 = reduce_all_sign.v2i64 v0\n  ret2 v1 v1\n",
        "func s 2 i64 v2i64 sret\nvector_abi\nvector_shape v1 i8x16\ne:\n  store.v2i64 v0 0 v1\n  ret v0\n",
        "func s 2 sret\nvector_abi\nvector_shape v2 i8x16\ne:\n  v2 = load.v2i64 v1 0\n  v3 = call @x sret v0 v2\n  ret v0\n",
        "func p 1 i64 -> i64 i64\nvector_abi\nvector_shape v1 i8x8\ne:\n  v1 = load.v2i64 v0 0\n  v2, v3 = call.i64.i64 @x v1\n  ret2 v2 v3\n",
        "func p 1 i64 -> i64 f64\nvector_abi\nvector_shape v1 i8x8\ne:\n  v1 = load.v2i64 v0 0\n  v2 = reduce_all_sign.v2i64 v1\n  v3 = cvt.f64.i64 v2\n  ret2 v2 v3\n",
    };
    for (good) |src| {
        var f = try parse(t.allocator, src);
        defer f.deinit();
        t.allocator.free(try f.verifyTypeCheck(t.allocator));
        try t.expectError(error.Unsupported, interpret(&f, &.{}, 20));
    }
    // A vector in the result itself stays refused.
    const bad = [_][]const u8{
        "func p 1 v2i64 -> v2i64 i64\nvector_abi\nvector_shape v0 i8x8\ne:\n  v1 = const 1\n  ret2 v0 v1\n",
        "func s 2 i64 v2i64 -> v2i64 sret\nvector_abi\nvector_shape v1 i8x16\nvector_return i8x16\ne:\n  ret v1\n",
        "func s 2 i64 v2i64 sret\nvector_abi\nvector_shape v1 i8x16\nvector_shape v2 i8x16\ne:\n  v2 = call.v2i64 @x sret v0 v1\n  ret v0\n",
        "func p 1 v2i64\nvector_abi\nvector_shape v0 i8x8\nvector_shape v1 i8x8\ne:\n  v1, v2 = call.v2i64.i64 @x v0\n  ret v2\n",
        "func p 1 v2i64 -> i64 v2i64\nvector_abi\nvector_shape v0 i8x8\ne:\n  v1 = const 1\n  ret2 v1 v0\n",
        "func p 1 v2i64 -> f64 v2i64\nvector_abi\nvector_shape v0 i8x8\ne:\n  v1 = fconst.f64 1.0\n  ret2 v1 v0\n",
    };
    for (bad) |src| {
        var f = try parse(t.allocator, src);
        defer f.deinit();
        try t.expectError(error.TypeMismatch, f.verifyTypeCheck(t.allocator));
    }
}
