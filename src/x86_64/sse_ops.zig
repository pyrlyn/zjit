//! The 128-bit SSE2 to SSE4.2 instructions of the machine vector ops as a compact run-time table:
//! one encoder for all of them instead of one specialized `vinst` per mnemonic. The encodings come
//! from the generated instruction table at compile time.
const std = @import("std");
const isa = @import("isa.zig");
const vec = @import("vec.zig");

/// `op reg, rm` with xmm operands unless noted. Names are `vec.Mnemonic` names, except the shifts by an
/// immediate (`*i`: the register is `rm`, `reg` is ignored).
pub const Op = enum(u8) {
    paddb,
    paddw,
    paddd,
    paddq,
    psubb,
    psubw,
    psubd,
    psubq,
    paddsb,
    paddsw,
    paddusb,
    paddusw,
    psubsb,
    psubsw,
    psubusb,
    psubusw,
    pmullw,
    pmulhw,
    pmulhuw,
    pmuludq,
    pmaddwd,
    pavgb,
    pavgw,
    pminub,
    pminsw,
    pmaxub,
    pmaxsw,
    pcmpeqb,
    pcmpeqw,
    pcmpeqd,
    pcmpgtb,
    pcmpgtw,
    pcmpgtd,
    pand,
    pandn,
    por,
    pxor,
    packsswb,
    packssdw,
    packuswb,
    punpcklbw,
    punpcklwd,
    punpckldq,
    punpcklqdq,
    punpckhbw,
    punpckhwd,
    punpckhdq,
    punpckhqdq,
    psllw,
    pslld,
    psllq,
    psrlw,
    psrld,
    psrlq,
    psraw,
    psrad,
    addps,
    addpd,
    subps,
    subpd,
    mulps,
    mulpd,
    divps,
    divpd,
    minps,
    minpd,
    maxps,
    maxpd,
    sqrtps,
    sqrtpd,
    cvtdq2ps,
    cvtdq2pd,
    cvttps2dq,
    cvttpd2dq,
    cvtps2pd,
    cvtpd2ps,
    movaps,
    /// Merges the low 64 bits of `rm` into `reg`.
    movsd,
    // With an immediate.
    cmpps,
    cmppd,
    pshufd,
    pshuflw,
    pshufhw,
    shufps,
    // `reg` is a 32-bit GP register.
    pmovmskb,
    movmskps,
    movmskpd,
    // SSSE3.
    pshufb,
    pabsb,
    pabsw,
    pabsd,
    pmaddubsw,
    pmulhrsw,
    palignr,
    // SSE4.1.
    pmulld,
    pmuldq,
    pminsb,
    pminsd,
    pminuw,
    pminud,
    pmaxsb,
    pmaxsd,
    pmaxuw,
    pmaxud,
    pcmpeqq,
    packusdw,
    pmovsxbw,
    pmovsxwd,
    pmovsxdq,
    pmovzxbw,
    pmovzxwd,
    pmovzxdq,
    ptest,
    roundps,
    roundpd,
    pblendw,
    insertps,
    // `rm` is a GP register (or memory of the lane's size).
    pinsrb,
    pinsrw,
    pinsrd,
    pinsrq,
    // `rm` is the GP destination, `reg` the xmm source.
    pextrb,
    pextrw,
    pextrd,
    pextrq,
    // SSE4.2.
    pcmpgtq,
    // Shifts by an immediate.
    psllwi,
    pslldi,
    psllqi,
    psrlwi,
    psrldi,
    psrlqi,
    psrawi,
    psradi,

    pub fn hasImm(op: Op) bool {
        return table[@backingInt(op)].imm;
    }
};

pub const Enc = packed struct(u32) {
    op: u8,
    /// Mandatory prefix byte (0: none).
    pre: u8,
    /// 1: 0F, 2: 0F 38, 3: 0F 3A.
    map: u2,
    rexw: bool,
    imm: bool,
    /// The ModRM.reg field is `digit`.
    has_digit: bool,
    digit: u3,
    _: u8 = 0,
};

/// The CPU features a compiler that emits any of these must have.
pub const needed = isa.featureSet(&.{ .SSE2, .SSSE3, .SSE4_1, .SSE4_2 });

pub const table: [std.enums.values(Op).len]Enc = blk: {
    @setEvalBranchQuota(1_000_000);
    var t: [std.enums.values(Op).len]Enc = undefined;
    for (&t, 0..) |*e, i| {
        const name = @tagName(@as(Op, @fromBackingInt(i)));
        const shift = name[name.len - 1] == 'i';
        const forms = @field(vec.tbl.table, if (shift) name[0 .. name.len - 1] else name);
        var found: ?vec.Form = null;
        for (forms) |f| {
            if (f.enc != .legacy or f.map == 0 or f.ops.len < 2) continue;
            // Register forms with an xmm operand; `pextrw r32, xmm` has two, the later one (SSE4.1) is of the
            // shape of the others.
            var regs = true;
            var xmm = false;
            for (f.ops, 0..) |o, j| {
                regs = regs and switch (o.k) {
                    .xmm, .r32, .r64 => true,
                    .imm => j == f.ops.len - 1,
                    else => false,
                };
                xmm = xmm or o.k == .xmm;
            }
            if (!regs or !xmm or (f.digit != null) != shift) continue;
            if (std.mem.eql(u8, name, "pextrw") and f.map != 3) continue;
            if (found == null) found = f;
        }
        const f = found orelse @compileError("no register form of " ++ name);
        if (f.pre.len > 1 or f.op.len != 1) @compileError("unexpected encoding of " ++ name);
        e.* = .{
            .op = f.op[0],
            .pre = if (f.pre.len == 1) f.pre[0] else 0,
            .map = f.map,
            .rexw = f.rexw,
            .imm = f.imm != 0,
            .has_digit = shift,
            .digit = f.digit orelse 0,
        };
    }
    break :blk t;
};
