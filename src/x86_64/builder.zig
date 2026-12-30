//! x86-64 Builder: records instructions as nodes on the generic `core/builder.zig` layer
//! (`BuilderT`), runs passes over the node list, then replays it through an `AssemblerT(opts)`
//! (like AsmJit's BaseBuilder / x86::Builder).
//!
//! - `Instr` has one variant per Assembler emitter, named after it, whose payload is the
//!   emitter's argument tuple: `b.emit(.movRR, .{ .rax, .rdi })`, `b.add(.ret)`.
//! - With no pass run, `serialize` is byte-identical to calling the Assembler directly
//!   (validation and hooks unchanged).
//! - Passes: `removeDeadCode`, `removeJumpsToNext` (generic) and `shortenBranches`, which
//!   rewrites `jmp`/`jcc` into fixed-size `jmp8`/`jmp32`/`jcc8`/`jcc32` nodes by relaxation.
const std = @import("std");
const x = @import("assembler.zig");
const core = @import("../core/code_buffer.zig");
const generic = @import("../core/builder.zig");
const CodeBuffer = core.CodeBuffer;
const Gp = x.Gp;
const Mem = x.Mem;
const Alu = x.Alu;
const Cond = x.Cond;
const gp = @import("gp.zig");
const vec = x.vec;

/// SSE/SSE2 ops used by the Compiler (`op xmm, xmm`, `sseRR`; `op xmm, m`, `sseRMop`):
/// scalar float ops, then packed 128-bit float/integer ops and shuffles (SSE2 baseline only).
pub const SseOp = enum {
    addss,
    addsd,
    subss,
    subsd,
    mulss,
    mulsd,
    divss,
    divsd,
    minss,
    minsd,
    maxss,
    maxsd,
    movaps,
    xorps,
    ucomiss,
    ucomisd,
    cvtss2sd,
    cvtsd2ss,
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
    paddd,
    paddq,
    psubd,
    psubq,
    pand,
    por,
    pxor,
    pmuludq,
    punpckldq,
    punpcklqdq,
    unpcklpd,
    sqrtss,
    sqrtsd,

    /// Memory operand size of `op xmm, m` (packed forms need a 16-byte aligned m128).
    pub fn memSize(op: SseOp) u16 {
        return switch (op) {
            .addss, .subss, .mulss, .divss, .minss, .maxss, .ucomiss, .cvtss2sd, .sqrtss => 4,
            .addsd, .subsd, .mulsd, .divsd, .minsd, .maxsd, .ucomisd, .cvtsd2ss, .sqrtsd => 8,
            else => 16,
        };
    }
};
/// SSE load/store (`mov* xmm, m` and `m, xmm`): scalar movss/movsd, unaligned movups/movdqu,
/// aligned movaps.
pub const SseMov = enum {
    movss,
    movsd,
    movups,
    movdqu,
    movaps,

    pub fn size(op: SseMov) u16 {
        return switch (op) {
            .movss => 4,
            .movsd => 8,
            else => 16,
        };
    }
};
/// `pshufd/shufps xmm, xmm, imm8`.
pub const SseImm = enum { pshufd, shufps };
/// `cvtsi2ss/sd xmm, r64`.
pub const SseFromInt = enum { cvtsi2ss, cvtsi2sd };
/// `cvttss2si/cvttsd2si r64, xmm` (truncating; NaN/out of range give minInt(i64)).
pub const SseToInt = enum { cvttss2si, cvttsd2si };
/// Vector instructions of the compact table (`Instr.vec`).
pub const SseVec = @import("sse_ops.zig").Op;
/// xmm register number (0..15).
pub const Xmm = u4;

/// Narrow load: zero- or sign-extended to 64 bits.
pub const LoadN = enum { zx8, sx8, zx16, sx16, zx32, sx32 };
/// Narrow store: the low 8, 16 or 32 bits of the register.
pub const StoreN = enum { b8, b16, b32 };
/// Size of the disp32 / rel32 field a symbol relocation patches, at the end of the instruction.
const rel32_field = 4;

pub const Error = x.Error || generic.Error;

/// Shift kind for `shiftRCl` (count in cl, masked to 6 bits by the CPU).
pub const Shift = enum { shl, shr, sar };
/// Shift and rotate kinds of `shiftI` / `shiftCl` (either operand size).
pub const ShiftRot = enum { shl, shr, sar, rol, ror };
/// Unsigned and signed division of rdx:rax (edx:eax).
pub const Div = enum { div, idiv };
/// `op r, r` bit counts. `lzcnt`, `tzcnt` and `popcnt` only for callers that checked the CPU; a build gated
/// without the feature (`-Dx86-features`) rejects them with `error.InvalidOperand`.
pub const BitCount = enum { bsf, bsr, lzcnt, tzcnt, popcnt };
/// `roundss/roundsd` (SSE4.1), under the same rule.
pub const Round = enum { roundss, roundsd };

/// Whether this build may emit `op`.
pub fn gated(op: BitCount) bool {
    const g = x.build_gate orelse return true;
    return switch (op) {
        .bsf, .bsr => true,
        .lzcnt => g.contains(.LZCNT),
        .tzcnt => g.contains(.BMI),
        .popcnt => g.contains(.POPCNT),
    };
}

/// Whether this build may emit `rorx` and `shiftX`.
pub fn gatedBmi2() bool {
    return (x.build_gate orelse return true).contains(.BMI2);
}

fn mapGp(e: anyerror) Error {
    return switch (e) {
        error.NoMatchingForm => error.InvalidOperand,
        else => |x_| @errorCast(x_),
    };
}

/// Builder-side label (mapped to buffer labels at serialize).
pub const Label = generic.Label;

/// One recorded instruction: tag = Assembler method name, payload = its arguments.
/// Payloads are underaligned to avoid padding in the union and its enclosing Builder node.
/// Accesses retain Zig's alignment information; no pointers are cast to stronger alignment.
pub const Instr = union(enum) {
    movRR: struct { Gp, Gp } align(1),
    movRM: struct { Gp, Mem } align(1),
    movMR: struct { Mem, Gp } align(1),
    movMI: struct { Mem, i32 } align(1),
    lea: struct { Gp, Mem } align(1),
    movRI: struct { Gp, i64 } align(1),
    movabs: struct { Gp, u64 } align(1),
    aluRR: struct { Alu, Gp, Gp } align(1),
    aluRM: struct { Alu, Gp, Mem } align(1),
    aluMR: struct { Alu, Mem, Gp } align(1),
    aluRI: struct { Alu, Gp, i32 } align(1),
    addRR: struct { Gp, Gp } align(1),
    addRI: struct { Gp, i32 } align(1),
    subRR: struct { Gp, Gp } align(1),
    subRI: struct { Gp, i32 } align(1),
    cmpRR: struct { Gp, Gp } align(1),
    cmpRI: struct { Gp, i32 } align(1),
    xorRR: struct { Gp, Gp } align(1),
    testRR: struct { Gp, Gp } align(1),
    imulRR: struct { Gp, Gp } align(1),
    imulRM: struct { Gp, Mem } align(1),
    imulRRI: struct { Gp, Gp, i32 } align(1),
    /// `shl/shr/sar r64, cl`.
    shiftRCl: struct { Shift, Gp } align(1),
    /// `idiv r64` (rdx:rax / r).
    idivR: struct { Gp } align(1),
    /// `cqo` (sign-extend rax into rdx:rax).
    cqo,
    push: struct { Gp } align(1),
    pop: struct { Gp } align(1),
    ret,
    nop,
    int3,
    callR: struct { Gp } align(1),
    jmpR: struct { Gp } align(1),
    callAbs: struct { usize } align(1),
    jmp: struct { Label } align(1),
    call: struct { Label } align(1),
    jcc: struct { Cond, Label } align(1),
    /// Fixed-size branches (produced by `shortenBranches`; rel8 / rel32).
    jmp8: struct { Label } align(1),
    jmp32: struct { Label } align(1),
    jcc8: struct { Cond, Label } align(1),
    jcc32: struct { Cond, Label } align(1),
    /// Scalar SSE (SSE/SSE2 legacy encoding, xmm0..15).
    sseRR: struct { SseOp, Xmm, Xmm } align(1),
    sseRM: struct { SseMov, Xmm, Mem } align(1),
    sseMR: struct { SseMov, Mem, Xmm } align(1),
    /// `movq xmm, r64` / `movq r64, xmm`.
    movqXR: struct { Xmm, Gp } align(1),
    movqRX: struct { Gp, Xmm } align(1),
    cvtFromInt: struct { SseFromInt, Xmm, Gp } align(1),
    cvtToInt: struct { SseToInt, Gp, Xmm } align(1),
    /// `setcc r8` (low byte of the register).
    setcc: struct { Cond, Gp } align(1),
    /// `movzx r32, r8` (zero-extends into the full register).
    movzxB: struct { Gp, Gp } align(1),
    /// `op xmm, m` (`SseOp.memSize`; packed forms need a 16-byte aligned operand).
    sseRMop: struct { SseOp, Xmm, Mem } align(1),
    /// `pshufd/shufps xmm, xmm, imm8`.
    sseRRI: struct { SseImm, Xmm, Xmm, u8 } align(1),
    /// `pshufd/shufps xmm, m128, imm8` (16-byte aligned operand).
    sseRMI: struct { SseImm, Xmm, Mem, u8 } align(1),
    /// `movd xmm, r32` / `movd r32, xmm`.
    movdXR: struct { Xmm, Gp } align(1),
    movdRX: struct { Gp, Xmm } align(1),
    /// `movsxd r64, r32`.
    movsxd: struct { Gp, Gp } align(1),
    /// `shl/shr/sar r64, imm8`.
    shiftRI: struct { Shift, Gp, u8 } align(1),
    /// `neg r64`.
    neg: struct { Gp } align(1),
    /// `xor r32, r32`: zeroes the 64-bit register (clobbers flags).
    zero32: struct { Gp } align(1),
    /// `pmulld xmm, xmm` (SSE4.1). Only for callers that checked the CPU; a build gated
    /// without SSE4.1 (`-Dx86-features`) rejects it with `error.InvalidOperand`.
    pmulld: struct { Xmm, Xmm } align(1),
    /// `call rel32` to symbol `sym` (relocation `x86_branch32`; object files only).
    callSym: struct { u32 } align(1),
    /// `mov rdi, [rip + sym@TLVP]; call [rdi]`: the address of Mach-O thread-local `sym` in
    /// rax (relocation `x86_tlv_pcrel32`).
    tlvSym: struct { u32 } align(1),
    /// The ELF general dynamic sequence `lea rdi, [rip + sym@TLSGD]; call __tls_get_addr@PLT`
    /// (padded to 16 bytes with prefixes, for linker relaxation): the address in rax.
    tlsGd: struct { u32 } align(1),
    /// `mov r64, [rip + sym@GOTPCREL]` (relocation `x86_got_pcrel32`).
    movGot: struct { Gp, u32 } align(1),
    /// `lea r64, [rip + sym]` (relocation `x86_pcrel32`).
    leaSym: struct { Gp, u32 } align(1),
    /// `movzx/movsx/movsxd/mov r, m8/m16/m32`.
    loadN: struct { LoadN, Gp, Mem } align(1),
    /// `mov m8/m16/m32, r8/r16/r32`.
    storeN: struct { StoreN, Mem, Gp } align(1),
    /// 32-bit forms (the result is zero-extended into the 64-bit register).
    alu32RR: struct { Alu, Gp, Gp } align(1),
    alu32RM: struct { Alu, Gp, Mem } align(1),
    alu32RI: struct { Alu, Gp, i32 } align(1),
    test32RR: struct { Gp, Gp } align(1),
    imul32RR: struct { Gp, Gp } align(1),
    imul32RM: struct { Gp, Mem } align(1),
    imul32RRI: struct { Gp, Gp, i32 } align(1),
    lea32: struct { Gp, Mem } align(1),
    /// `mov r32, imm32`.
    mov32RI: struct { Gp, u32 } align(1),
    /// `op r32/r64, imm8` and `op r32/r64, cl` (the flag: 64-bit).
    shiftI: struct { ShiftRot, bool, Gp, u8 } align(1),
    shiftCl: struct { ShiftRot, bool, Gp } align(1),
    /// `div/idiv r32/r64` (the flag: 64-bit).
    divR: struct { Div, bool, Gp } align(1),
    /// `rorx r, r, imm8` (the flag: 64-bit) and `shlx/shrx/sarx r, r, count` (BMI2): the flags stay. Only for
    /// callers that checked the CPU; a build gated without BMI2 rejects them with `error.InvalidOperand`.
    rorx: struct { bool, Gp, Gp, u8 } align(1),
    shiftX: struct { Shift, bool, Gp, Gp, Gp } align(1),
    /// `cmp m8/m16/m32/m64, imm`, with the immediate sign-extended from at most 32 bits.
    cmpMI: struct { u8, Mem, i32 } align(1),
    /// `cdq` (sign-extend eax into edx:eax).
    cdq,
    /// Register extension: `loadN` with a register source.
    ext: struct { LoadN, Gp, Gp } align(1),
    /// `cmovcc r64, r64`.
    cmov: struct { Cond, Gp, Gp } align(1),
    /// The flag: 64-bit.
    bitCount: struct { BitCount, bool, Gp, Gp } align(1),
    /// `roundss/roundsd xmm, xmm, imm8`.
    round: struct { Round, Xmm, Xmm, u8 } align(1),
    /// `op reg, rm[, imm8]` and `op reg, m[, imm8]` of the compact SSE table (up to SSE4.2; the immediate of
    /// an op without one is ignored). Only for callers that checked the CPU, as `round`.
    vec: struct { SseVec, u4, u4, u8 } align(1),
    vecM: struct { SseVec, u4, Mem, u8 } align(1),
    /// Jump through the table that follows, by the index in the first register (all 64 bits, below the number of
    /// entries). The second register is overwritten too. Exactly the entries of the table must come next.
    jmpTable: struct { Gp, Gp } align(1),
    /// Entry `n` of the table of a `jmpTable`: the distance of the label from the start of the table. The flag: the
    /// last entry, after which control never falls through.
    tableEntry: struct { Label, u32, bool } align(1),

    pub const comment_prefix: []const u8 = ";";
    pub const special: []const []const u8 = &.{ "aluRR", "aluRM", "aluMR", "aluRI", "shiftRCl", "idivR", "cqo", "jcc", "jmp8", "jmp32", "jcc8", "jcc32", "sseRR", "sseRM", "sseMR", "movqXR", "movqRX", "cvtFromInt", "cvtToInt", "setcc", "movzxB", "sseRMop", "sseRRI", "sseRMI", "movdXR", "movdRX", "movsxd", "shiftRI", "neg", "zero32", "pmulld", "callSym", "tlvSym", "tlsGd", "movGot", "leaSym", "loadN", "storeN", "alu32RR", "alu32RM", "alu32RI", "test32RR", "imul32RR", "imul32RM", "imul32RRI", "lea32", "mov32RI", "shiftI", "shiftCl", "divR", "rorx", "shiftX", "cmpMI", "cdq", "ext", "cmov", "bitCount", "round", "vec", "vecM", "jmpTable", "tableEntry" };
    pub fn emitSpecial(a: anytype, i: Instr, labels: []const core.Label) !void {
        switch (i) {
            inline else => |o, tag| try emitSpecialTyped(a, tag, o, labels),
        }
    }
    /// Typed variant for append-only compiler emission: select the emitter at comptime.
    pub inline fn emitSpecialTyped(a: anytype, comptime tag: std.meta.Tag(Instr), o: @FieldType(Instr, @tagName(tag)), labels: []const core.Label) !void {
        switch (tag) {
            .aluRR => switch (o[0]) {
                inline else => |op| try a.aluRR(op, o[1], o[2]),
            },
            .aluRM => switch (o[0]) {
                inline else => |op| try a.aluRM(op, o[1], o[2]),
            },
            .aluMR => switch (o[0]) {
                inline else => |op| try a.aluMR(op, o[1], o[2]),
            },
            .aluRI => switch (o[0]) {
                inline else => |op| try a.aluRI(op, o[1], o[2]),
            },
            .shiftRCl => switch (o[0]) {
                inline else => |op| a.inst(@field(gp.Mnemonic, @tagName(op)), .{ gp.r64(o[1]), gp.r8(.rcx) }) catch |e| return mapGp(e),
            },
            .idivR => a.inst(.idiv, .{gp.r64(o[0])}) catch |e| return mapGp(e),
            .cqo => a.inst(.cqo, .{}) catch |e| return mapGp(e),
            .jcc => switch (o[0]) {
                inline else => |c| try a.jcc(c, labels[o[1].id]),
            },
            .sseRR => switch (o[0]) {
                inline else => |op| try a.vinst(@field(vec.Mnemonic, @tagName(op)), .{ vec.xmm(o[1]), vec.xmm(o[2]) }, .{}),
            },
            .sseRM => switch (o[0]) {
                inline else => |op| try a.vinst(@field(vec.Mnemonic, @tagName(op)), .{ vec.xmm(o[1]), vec.mem(o[2], comptime op.size()) }, .{}),
            },
            .sseMR => switch (o[0]) {
                inline else => |op| try a.vinst(@field(vec.Mnemonic, @tagName(op)), .{ vec.mem(o[1], comptime op.size()), vec.xmm(o[2]) }, .{}),
            },
            .sseRMop => switch (o[0]) {
                inline else => |op| try a.vinst(@field(vec.Mnemonic, @tagName(op)), .{ vec.xmm(o[1]), vec.mem(o[2], comptime op.memSize()) }, .{}),
            },
            .sseRRI => switch (o[0]) {
                inline else => |op| try a.vinst(@field(vec.Mnemonic, @tagName(op)), .{ vec.xmm(o[1]), vec.xmm(o[2]), o[3] }, .{}),
            },
            .sseRMI => switch (o[0]) {
                inline else => |op| try a.vinst(@field(vec.Mnemonic, @tagName(op)), .{ vec.xmm(o[1]), vec.mem(o[2], 16), o[3] }, .{}),
            },
            .movdXR => try a.vinst(.movd, .{ vec.xmm(o[0]), gp.r32(o[1]) }, .{}),
            .movdRX => try a.vinst(.movd, .{ gp.r32(o[0]), vec.xmm(o[1]) }, .{}),
            .movsxd => a.movsx(.dword, o[0], o[1]) catch |e| return mapGp(e),
            .shiftRI => switch (o[0]) {
                inline else => |op| a.inst(@field(gp.Mnemonic, @tagName(op)), .{ gp.r64(o[1]), o[2] }) catch |e| return mapGp(e),
            },
            .neg => a.inst(.neg, .{gp.r64(o[0])}) catch |e| return mapGp(e),
            .zero32 => a.inst(.xor, .{ gp.r32(o[0]), gp.r32(o[0]) }) catch |e| return mapGp(e),
            .pmulld => if (comptime x.build_gate == null or x.build_gate.?.contains(.SSE4_1))
                try a.vinst(.pmulld, .{ vec.xmm(o[0]), vec.xmm(o[1]) }, .{})
            else
                return error.InvalidOperand,
            .movqXR => try a.vinst(.movq, .{ vec.xmm(o[0]), gp.r64(o[1]) }, .{}),
            .movqRX => try a.vinst(.movq, .{ gp.r64(o[0]), vec.xmm(o[1]) }, .{}),
            .cvtFromInt => switch (o[0]) {
                inline else => |op| try a.vinst(@field(vec.Mnemonic, @tagName(op)), .{ vec.xmm(o[1]), gp.r64(o[2]) }, .{}),
            },
            .cvtToInt => switch (o[0]) {
                inline else => |op| try a.vinst(@field(vec.Mnemonic, @tagName(op)), .{ gp.r64(o[1]), vec.xmm(o[2]) }, .{}),
            },
            .setcc => switch (o[0]) {
                inline else => |c| a.setcc(c, o[1]) catch |e| return mapGp(e),
            },
            .movzxB => a.movzx(.byte, o[0], o[1]) catch |e| return mapGp(e),
            .callSym => {
                try a.buf.emitBytes(&.{ 0xE8, 0, 0, 0, 0 });
                try symReloc(a.buf, .x86_branch32, o[0]);
            },
            .tlvSym => {
                try a.buf.emitBytes(&.{ 0x48, 0x8B, 0x3D, 0, 0, 0, 0 });
                try symReloc(a.buf, .x86_tlv_pcrel32, o[0]);
                try a.buf.emitBytes(&.{ 0xFF, 0x17 });
            },
            .tlsGd => {
                // The call's relocation comes from the object writer (`x86_tlsgd_pcrel32`).
                try a.buf.emitBytes(&.{ 0x66, 0x48, 0x8D, 0x3D, 0, 0, 0, 0 });
                try symReloc(a.buf, .x86_tlsgd_pcrel32, o[0]);
                try a.buf.emitBytes(&.{ 0x66, 0x66, 0x48, 0xE8, 0, 0, 0, 0 });
            },
            .movGot => {
                a.inst(.mov, .{ gp.r64(o[0]), gp.rip(0, .q) }) catch |e| return mapGp(e);
                try symReloc(a.buf, .x86_got_pcrel32, o[1]);
            },
            .leaSym => {
                a.inst(.lea, .{ gp.r64(o[0]), gp.rip(0, .q) }) catch |e| return mapGp(e);
                try symReloc(a.buf, .x86_pcrel32, o[1]);
            },
            .loadN => (switch (o[0]) {
                .zx8 => a.inst(.movzx, .{ gp.r32(o[1]), gp.byte(o[2]) }),
                .sx8 => a.inst(.movsx, .{ gp.r64(o[1]), gp.byte(o[2]) }),
                .zx16 => a.inst(.movzx, .{ gp.r32(o[1]), gp.word(o[2]) }),
                .sx16 => a.inst(.movsx, .{ gp.r64(o[1]), gp.word(o[2]) }),
                .zx32 => a.inst(.mov, .{ gp.r32(o[1]), gp.dword(o[2]) }),
                .sx32 => a.inst(.movsxd, .{ gp.r64(o[1]), gp.dword(o[2]) }),
            }) catch |e| return mapGp(e),
            .storeN => (switch (o[0]) {
                .b8 => a.inst(.mov, .{ gp.byte(o[1]), gp.r8(o[2]) }),
                .b16 => a.inst(.mov, .{ gp.word(o[1]), gp.r16(o[2]) }),
                .b32 => a.inst(.mov, .{ gp.dword(o[1]), gp.r32(o[2]) }),
            }) catch |e| return mapGp(e),
            .alu32RR => switch (o[0]) {
                inline else => |op| a.inst(@field(gp.Mnemonic, @tagName(op)), .{ gp.r32(o[1]), gp.r32(o[2]) }) catch |e| return mapGp(e),
            },
            .alu32RM => switch (o[0]) {
                inline else => |op| a.inst(@field(gp.Mnemonic, @tagName(op)), .{ gp.r32(o[1]), gp.dword(o[2]) }) catch |e| return mapGp(e),
            },
            .alu32RI => switch (o[0]) {
                inline else => |op| a.inst(@field(gp.Mnemonic, @tagName(op)), .{ gp.r32(o[1]), o[2] }) catch |e| return mapGp(e),
            },
            .test32RR => a.inst(.@"test", .{ gp.r32(o[0]), gp.r32(o[1]) }) catch |e| return mapGp(e),
            .imul32RR => a.inst(.imul, .{ gp.r32(o[0]), gp.r32(o[1]) }) catch |e| return mapGp(e),
            .imul32RM => a.inst(.imul, .{ gp.r32(o[0]), gp.dword(o[1]) }) catch |e| return mapGp(e),
            .imul32RRI => a.inst(.imul, .{ gp.r32(o[0]), gp.r32(o[1]), o[2] }) catch |e| return mapGp(e),
            .lea32 => a.inst(.lea, .{ gp.r32(o[0]), gp.dword(o[1]) }) catch |e| return mapGp(e),
            .mov32RI => a.inst(.mov, .{ gp.r32(o[0]), @as(i64, o[1]) }) catch |e| return mapGp(e),
            .shiftI => switch (o[0]) {
                inline else => |op| (if (o[1])
                    a.inst(@field(gp.Mnemonic, @tagName(op)), .{ gp.r64(o[2]), o[3] })
                else
                    a.inst(@field(gp.Mnemonic, @tagName(op)), .{ gp.r32(o[2]), o[3] })) catch |e| return mapGp(e),
            },
            .shiftCl => switch (o[0]) {
                inline else => |op| (if (o[1])
                    a.inst(@field(gp.Mnemonic, @tagName(op)), .{ gp.r64(o[2]), gp.r8(.rcx) })
                else
                    a.inst(@field(gp.Mnemonic, @tagName(op)), .{ gp.r32(o[2]), gp.r8(.rcx) })) catch |e| return mapGp(e),
            },
            .divR => switch (o[0]) {
                inline else => |op| (if (o[1])
                    a.inst(@field(gp.Mnemonic, @tagName(op)), .{gp.r64(o[2])})
                else
                    a.inst(@field(gp.Mnemonic, @tagName(op)), .{gp.r32(o[2])})) catch |e| return mapGp(e),
            },
            .rorx => if (comptime gatedBmi2()) {
                if (o[0]) try a.vinst(.rorx, .{ gp.r64(o[1]), gp.r64(o[2]), o[3] }, .{}) else try a.vinst(.rorx, .{ gp.r32(o[1]), gp.r32(o[2]), o[3] }, .{});
            } else return error.InvalidOperand,
            .shiftX => if (comptime gatedBmi2()) switch (o[0]) {
                inline else => |op| {
                    const mn = @field(vec.Mnemonic, @tagName(op) ++ "x");
                    if (o[1]) try a.vinst(mn, .{ gp.r64(o[2]), gp.r64(o[3]), gp.r64(o[4]) }, .{}) else try a.vinst(mn, .{ gp.r32(o[2]), gp.r32(o[3]), gp.r32(o[4]) }, .{});
                },
            } else return error.InvalidOperand,
            .cmpMI => (switch (o[0]) {
                1 => a.inst(.cmp, .{ gp.byte(o[1]), o[2] }),
                2 => a.inst(.cmp, .{ gp.word(o[1]), o[2] }),
                4 => a.inst(.cmp, .{ gp.dword(o[1]), o[2] }),
                else => a.inst(.cmp, .{ gp.qword(o[1]), o[2] }),
            }) catch |e| return mapGp(e),
            .cdq => a.inst(.cdq, .{}) catch |e| return mapGp(e),
            .ext => (switch (o[0]) {
                .zx8 => a.inst(.movzx, .{ gp.r32(o[1]), gp.r8(o[2]) }),
                .sx8 => a.inst(.movsx, .{ gp.r64(o[1]), gp.r8(o[2]) }),
                .zx16 => a.inst(.movzx, .{ gp.r32(o[1]), gp.r16(o[2]) }),
                .sx16 => a.inst(.movsx, .{ gp.r64(o[1]), gp.r16(o[2]) }),
                .zx32 => a.inst(.mov, .{ gp.r32(o[1]), gp.r32(o[2]) }),
                .sx32 => a.inst(.movsxd, .{ gp.r64(o[1]), gp.r32(o[2]) }),
            }) catch |e| return mapGp(e),
            .cmov => switch (o[0]) {
                inline else => |c| a.cmovcc(c, o[1], o[2]) catch |e| return mapGp(e),
            },
            .bitCount => switch (o[0]) {
                inline else => |op| if (comptime gated(op)) (if (o[1])
                    a.inst(@field(gp.Mnemonic, @tagName(op)), .{ gp.r64(o[2]), gp.r64(o[3]) })
                else
                    a.inst(@field(gp.Mnemonic, @tagName(op)), .{ gp.r32(o[2]), gp.r32(o[3]) })) catch |e| return mapGp(e) else return error.InvalidOperand,
            },
            .round => if (comptime x.build_gate == null or x.build_gate.?.contains(.SSE4_1)) switch (o[0]) {
                inline else => |op| try a.vinst(@field(vec.Mnemonic, @tagName(op)), .{ vec.xmm(o[1]), vec.xmm(o[2]), o[3] }, .{}),
            } else return error.InvalidOperand,
            .vec => try a.sse(o[0], o[1], o[2], o[3]),
            .vecM => try a.sseM(o[0], o[1], o[2], o[3]),
            .jmpTable => {
                // The table starts right after the jump, `len` bytes after the lea.
                const len = 10;
                a.inst(.lea, .{ gp.r64(o[1]), gp.rip(len, .q) }) catch |e| return mapGp(e);
                const at = a.buf.offset();
                a.inst(.movsxd, .{ gp.r64(o[0]), gp.dword(x.ptrIdx(o[1], o[0], .x4, 0)) }) catch |e| return mapGp(e);
                try a.addRR(o[0], o[1]);
                try a.jmpR(o[0]);
                // Some registers make the load longer.
                if (a.buf.offset() - at != len) return error.InvalidOperand;
            },
            .tableEntry => {
                const at = a.buf.offset();
                try a.buf.emitBytes(&.{ 0, 0, 0, 0 });
                try a.buf.addFixup(.{ .at = at, .base = at -% 4 * o[1], .label = labels[o[0].id].id, .kind = .rel32 });
            },
            .jmp8 => try rawBranch(a.buf, &.{0xEB}, true, labels[o[0].id]),
            .jmp32 => try rawBranch(a.buf, &.{0xE9}, false, labels[o[0].id]),
            .jcc8 => try rawBranch(a.buf, &.{0x70 + @as(u8, @backingInt(o[0]))}, true, labels[o[1].id]),
            .jcc32 => try rawBranch(a.buf, &.{ 0x0F, 0x80 + @as(u8, @backingInt(o[0])) }, false, labels[o[1].id]),
            else => unreachable,
        }
    }
    /// Unconditional jump target (for `removeJumpsToNext`).
    pub fn jumpTarget(i: Instr) ?Label {
        return switch (i) {
            .jmp, .jmp8, .jmp32 => |o| o[0],
            else => null,
        };
    }
    /// Any branch/call target.
    pub fn target(i: Instr) ?Label {
        return switch (i) {
            .jmp, .call, .jmp8, .jmp32 => |o| o[0],
            .jcc, .jcc8, .jcc32 => |o| o[1],
            else => null,
        };
    }
    /// Control never falls through to the next node.
    pub fn isTerminator(i: Instr) bool {
        return switch (i) {
            .jmp, .jmp8, .jmp32, .jmpR, .ret => true,
            .tableEntry => |o| o[2],
            else => false,
        };
    }
    pub const formatInst = formatInstImpl;
};

/// Relocation of `sym` on the rel32/disp32 field that ends the instruction just emitted
/// (addend -4: PC-relative to the end of the field, as in ELF RELA).
fn symReloc(buf: *CodeBuffer, kind: core.RelocKind, sym: u32) Error!void {
    const at: u32 = @intCast(buf.offset() - rel32_field);
    try buf.addReloc(.{ .at = at, .kind = kind, .sym = sym, .addend = -rel32_field });
}

/// Branch with a size fixed by `shortenBranches` (bypasses the Assembler's choice).
fn rawBranch(buf: *CodeBuffer, op: []const u8, short: bool, l: core.Label) Error!void {
    try buf.emitBytes(op);
    const at = buf.offset();
    const w: u32 = if (short) 1 else 4;
    const zeros: [4]u8 = @splat(0);
    try buf.emitBytes(zeros[0..w]);
    try buf.addFixup(.{ .at = at, .base = at + w, .label = l.id, .kind = if (short) .rel8 else .rel32 });
}

pub const Builder = generic.BuilderT(Instr);
pub const Node = Builder.Node;

fn fmtMem(gpa: std.mem.Allocator, out: *std.ArrayList(u8), m: Mem) !void {
    try out.append(gpa, '[');
    var first = true;
    if (m.base) |r| {
        try out.appendSlice(gpa, @tagName(r));
        first = false;
    }
    if (m.index) |r| {
        if (!first) try out.append(gpa, '+');
        try out.print(gpa, "{s}*{d}", .{ @tagName(r), @as(u8, 1) << @backingInt(m.scale) });
        first = false;
    }
    if (m.disp != 0 or first) {
        if (!first and m.disp >= 0) try out.append(gpa, '+');
        try out.print(gpa, "{d}", .{m.disp});
    }
    try out.append(gpa, ']');
}

fn formatInstImpl(gpa: std.mem.Allocator, out: *std.ArrayList(u8), i: Instr) !void {
    switch (i) {
        .movRR => |o| try out.print(gpa, "mov {s}, {s}", .{ @tagName(o[0]), @tagName(o[1]) }),
        .movRM, .lea => |o| {
            try out.print(gpa, "{s} {s}, ", .{ if (i == .lea) "lea" else "mov", @tagName(o[0]) });
            try fmtMem(gpa, out, o[1]);
        },
        .imulRM => |o| {
            try out.print(gpa, "imul {s}, ", .{@tagName(o[0])});
            try fmtMem(gpa, out, o[1]);
        },
        .movMR => |o| {
            try out.appendSlice(gpa, "mov ");
            try fmtMem(gpa, out, o[0]);
            try out.print(gpa, ", {s}", .{@tagName(o[1])});
        },
        .movMI => |o| {
            try out.appendSlice(gpa, "mov qword ");
            try fmtMem(gpa, out, o[0]);
            try out.print(gpa, ", {d}", .{o[1]});
        },
        .movRI => |o| try out.print(gpa, "mov {s}, {d}", .{ @tagName(o[0]), o[1] }),
        .movabs => |o| try out.print(gpa, "movabs {s}, 0x{x}", .{ @tagName(o[0]), o[1] }),
        .aluRR => |o| try out.print(gpa, "{s} {s}, {s}", .{ @tagName(o[0]), @tagName(o[1]), @tagName(o[2]) }),
        .aluRM => |o| {
            try out.print(gpa, "{s} {s}, ", .{ @tagName(o[0]), @tagName(o[1]) });
            try fmtMem(gpa, out, o[2]);
        },
        .aluMR => |o| {
            try out.print(gpa, "{s} ", .{@tagName(o[0])});
            try fmtMem(gpa, out, o[1]);
            try out.print(gpa, ", {s}", .{@tagName(o[2])});
        },
        .aluRI => |o| try out.print(gpa, "{s} {s}, {d}", .{ @tagName(o[0]), @tagName(o[1]), o[2] }),
        .testRR => |o| try out.print(gpa, "test {s}, {s}", .{ @tagName(o[0]), @tagName(o[1]) }),
        .imulRR => |o| try out.print(gpa, "imul {s}, {s}", .{ @tagName(o[0]), @tagName(o[1]) }),
        .imulRRI => |o| try out.print(gpa, "imul {s}, {s}, {d}", .{ @tagName(o[0]), @tagName(o[1]), o[2] }),
        .shiftRCl => |o| try out.print(gpa, "{s} {s}, cl", .{ @tagName(o[0]), @tagName(o[1]) }),
        .idivR => |o| try out.print(gpa, "idiv {s}", .{@tagName(o[0])}),
        .cqo => try out.print(gpa, "cqo", .{}),
        .push => |o| try out.print(gpa, "push {s}", .{@tagName(o[0])}),
        .pop => |o| try out.print(gpa, "pop {s}", .{@tagName(o[0])}),
        .ret => try out.appendSlice(gpa, "ret"),
        .nop => try out.appendSlice(gpa, "nop"),
        .int3 => try out.appendSlice(gpa, "int3"),
        .callR => |o| try out.print(gpa, "call {s}", .{@tagName(o[0])}),
        .jmpR => |o| try out.print(gpa, "jmp {s}", .{@tagName(o[0])}),
        .callAbs => |o| try out.print(gpa, "call 0x{x}", .{o[0]}),
        .callSym => |o| try out.print(gpa, "call @{d}", .{o[0]}),
        .tlvSym => |o| try out.print(gpa, "mov rdi, [rip + @{d}@TLVP]; call [rdi]", .{o[0]}),
        .tlsGd => |o| try out.print(gpa, "lea rdi, [rip + @{d}@TLSGD]; call __tls_get_addr@PLT", .{o[0]}),
        .movGot => |o| try out.print(gpa, "mov {s}, [rip + @{d}@GOTPCREL]", .{ @tagName(o[0]), o[1] }),
        .leaSym => |o| try out.print(gpa, "lea {s}, [rip + @{d}]", .{ @tagName(o[0]), o[1] }),
        .loadN => |o| {
            try out.print(gpa, "{s} {s}, ", .{ @tagName(o[0]), @tagName(o[1]) });
            try fmtMem(gpa, out, o[2]);
        },
        .storeN => |o| {
            try out.print(gpa, "mov.{s} ", .{@tagName(o[0])});
            try fmtMem(gpa, out, o[1]);
            try out.print(gpa, ", {s}", .{@tagName(o[2])});
        },
        .jmp, .jmp8, .jmp32 => |o| try out.print(gpa, "jmp{s} L{d}", .{ bsuf(i), o[0].id }),
        .call => |o| try out.print(gpa, "call L{d}", .{o[0].id}),
        .jcc, .jcc8, .jcc32 => |o| try out.print(gpa, "j{s}{s} L{d}", .{ @tagName(o[0]), bsuf(i), o[1].id }),
        .addRR, .subRR, .cmpRR, .xorRR => |o| try out.print(gpa, "{s} {s}, {s}", .{ aliasName(i), @tagName(o[0]), @tagName(o[1]) }),
        .addRI, .subRI, .cmpRI => |o| try out.print(gpa, "{s} {s}, {d}", .{ aliasName(i), @tagName(o[0]), o[1] }),
        .sseRR => |o| try out.print(gpa, "{s} xmm{d}, xmm{d}", .{ @tagName(o[0]), o[1], o[2] }),
        .sseRM => |o| {
            try out.print(gpa, "{s} xmm{d}, ", .{ @tagName(o[0]), o[1] });
            try fmtMem(gpa, out, o[2]);
        },
        .sseMR => |o| {
            try out.print(gpa, "{s} ", .{@tagName(o[0])});
            try fmtMem(gpa, out, o[1]);
            try out.print(gpa, ", xmm{d}", .{o[2]});
        },
        .movqXR => |o| try out.print(gpa, "movq xmm{d}, {s}", .{ o[0], @tagName(o[1]) }),
        .movqRX => |o| try out.print(gpa, "movq {s}, xmm{d}", .{ @tagName(o[0]), o[1] }),
        .cvtFromInt => |o| try out.print(gpa, "{s} xmm{d}, {s}", .{ @tagName(o[0]), o[1], @tagName(o[2]) }),
        .cvtToInt => |o| try out.print(gpa, "{s} {s}, xmm{d}", .{ @tagName(o[0]), @tagName(o[1]), o[2] }),
        .setcc => |o| try out.print(gpa, "set{s} {s}", .{ @tagName(o[0]), @tagName(o[1]) }),
        .movzxB => |o| try out.print(gpa, "movzx {s}, {s}.b", .{ @tagName(o[0]), @tagName(o[1]) }),
        .sseRMop => |o| {
            try out.print(gpa, "{s} xmm{d}, ", .{ @tagName(o[0]), o[1] });
            try fmtMem(gpa, out, o[2]);
        },
        .sseRRI => |o| try out.print(gpa, "{s} xmm{d}, xmm{d}, {d}", .{ @tagName(o[0]), o[1], o[2], o[3] }),
        .sseRMI => |o| {
            try out.print(gpa, "{s} xmm{d}, ", .{ @tagName(o[0]), o[1] });
            try fmtMem(gpa, out, o[2]);
            try out.print(gpa, ", {d}", .{o[3]});
        },
        .movdXR => |o| try out.print(gpa, "movd xmm{d}, {s}.d", .{ o[0], @tagName(o[1]) }),
        .movdRX => |o| try out.print(gpa, "movd {s}.d, xmm{d}", .{ @tagName(o[0]), o[1] }),
        .movsxd => |o| try out.print(gpa, "movsxd {s}, {s}.d", .{ @tagName(o[0]), @tagName(o[1]) }),
        .shiftRI => |o| try out.print(gpa, "{s} {s}, {d}", .{ @tagName(o[0]), @tagName(o[1]), o[2] }),
        .neg => |o| try out.print(gpa, "neg {s}", .{@tagName(o[0])}),
        .zero32 => |o| try out.print(gpa, "xor {s}.d, {s}.d", .{ @tagName(o[0]), @tagName(o[0]) }),
        .vec => |o| {
            try out.print(gpa, "{s} r{d}, r{d}", .{ @tagName(o[0]), o[1], o[2] });
            if (o[0].hasImm()) try out.print(gpa, ", {d}", .{o[3]});
        },
        .vecM => |o| {
            try out.print(gpa, "{s} r{d}, ", .{ @tagName(o[0]), o[1] });
            try fmtMem(gpa, out, o[2]);
            if (o[0].hasImm()) try out.print(gpa, ", {d}", .{o[3]});
        },
        .pmulld => |o| try out.print(gpa, "pmulld xmm{d}, xmm{d}", .{ o[0], o[1] }),
        .alu32RR => |o| try out.print(gpa, "{s} {s}.d, {s}.d", .{ @tagName(o[0]), @tagName(o[1]), @tagName(o[2]) }),
        .alu32RM => |o| {
            try out.print(gpa, "{s} {s}.d, ", .{ @tagName(o[0]), @tagName(o[1]) });
            try fmtMem(gpa, out, o[2]);
        },
        .alu32RI => |o| try out.print(gpa, "{s} {s}.d, {d}", .{ @tagName(o[0]), @tagName(o[1]), o[2] }),
        .test32RR => |o| try out.print(gpa, "test {s}.d, {s}.d", .{ @tagName(o[0]), @tagName(o[1]) }),
        .imul32RR => |o| try out.print(gpa, "imul {s}.d, {s}.d", .{ @tagName(o[0]), @tagName(o[1]) }),
        .imul32RM, .lea32 => |o| {
            try out.print(gpa, "{s} {s}.d, ", .{ if (i == .lea32) "lea" else "imul", @tagName(o[0]) });
            try fmtMem(gpa, out, o[1]);
        },
        .imul32RRI => |o| try out.print(gpa, "imul {s}.d, {s}.d, {d}", .{ @tagName(o[0]), @tagName(o[1]), o[2] }),
        .mov32RI => |o| try out.print(gpa, "mov {s}.d, {d}", .{ @tagName(o[0]), o[1] }),
        .shiftI => |o| try out.print(gpa, "{s} {s}{s}, {d}", .{ @tagName(o[0]), @tagName(o[2]), if (o[1]) "" else ".d", o[3] }),
        .shiftCl => |o| try out.print(gpa, "{s} {s}{s}, cl", .{ @tagName(o[0]), @tagName(o[2]), if (o[1]) "" else ".d" }),
        .divR => |o| try out.print(gpa, "{s} {s}{s}", .{ @tagName(o[0]), @tagName(o[2]), if (o[1]) "" else ".d" }),
        .rorx => |o| try out.print(gpa, "rorx {s}{s}, {s}, {d}", .{ @tagName(o[1]), if (o[0]) "" else ".d", @tagName(o[2]), o[3] }),
        .shiftX => |o| try out.print(gpa, "{s}x {s}{s}, {s}, {s}", .{ @tagName(o[0]), @tagName(o[2]), if (o[1]) "" else ".d", @tagName(o[3]), @tagName(o[4]) }),
        .cmpMI => |o| {
            try out.print(gpa, "cmp{d} ", .{8 * o[0]});
            try fmtMem(gpa, out, o[1]);
            try out.print(gpa, ", {d}", .{o[2]});
        },
        .cdq => try out.appendSlice(gpa, "cdq"),
        .jmpTable => |o| try out.print(gpa, "lea {s}, [rip + table]; movsxd {s}, [{s} + {s}*4]; add {s}, {s}; jmp {s}", .{ @tagName(o[1]), @tagName(o[0]), @tagName(o[1]), @tagName(o[0]), @tagName(o[0]), @tagName(o[1]), @tagName(o[0]) }),
        .tableEntry => |o| try out.print(gpa, ".long L{d} - table", .{o[0].id}),
        .ext => |o| try out.print(gpa, "{s} {s}, {s}", .{ @tagName(o[0]), @tagName(o[1]), @tagName(o[2]) }),
        .cmov => |o| try out.print(gpa, "cmov{s} {s}, {s}", .{ @tagName(o[0]), @tagName(o[1]), @tagName(o[2]) }),
        .bitCount => |o| try out.print(gpa, "{s} {s}, {s}{s}", .{ @tagName(o[0]), @tagName(o[2]), @tagName(o[3]), if (o[1]) "" else " (32)" }),
        .round => |o| try out.print(gpa, "{s} xmm{d}, xmm{d}, {d}", .{ @tagName(o[0]), o[1], o[2], o[3] }),
    }
}

fn bsuf(i: Instr) []const u8 {
    return switch (i) {
        .jmp8, .jcc8 => " short",
        .jmp32, .jcc32 => " near",
        else => "",
    };
}
fn aliasName(i: Instr) []const u8 {
    const n = @tagName(i);
    return n[0 .. n.len - 2];
}

// ---- passes ---------------------------------------------------------------------------
/// Removes instructions after an unconditional `jmp`/`ret`/`jmp reg` up to the next label or
/// embed (unreachable code). Comments and align nodes are kept.
pub const removeDeadCode = Builder.removeDeadCode;
/// Removes `jmp L` when `L` is bound right after it (only labels/comments in between).
pub const removeJumpsToNext = Builder.removeJumpsToNext;

/// Rewrites every `jmp`/`jcc` (forward and backward) into `jmp8`/`jcc8` where the
/// displacement fits and `jmp32`/`jcc32` otherwise, by iterative relaxation: start
/// all-short, grow the ones that do not fit, repeat until stable (sizes only grow, so it
/// terminates). Non-branch sizes are measured by encoding each node once; align padding is
/// recomputed from the current layout on every round. Already-sized branches keep growing
/// rules, so the pass can be re-run after edits.
pub fn shortenBranches(b: *Builder) !void {
    const n = b.nodes.items.len;
    const sizes = try b.gpa.alloc(u32, n);
    defer b.gpa.free(sizes);
    const offs = try b.gpa.alloc(u32, n);
    defer b.gpa.free(offs);
    var scratch = CodeBuffer.init(b.gpa);
    defer scratch.deinit();
    const labels = try b.gpa.alloc(core.Label, b.label_node.items.len);
    defer b.gpa.free(labels);
    for (labels) |*l| l.* = try scratch.newLabel();
    const A = x.AssemblerT(.{});
    var it = b.first;
    while (it != Node.none) : (it = b.nodes.items[it].next) {
        const p = &b.nodes.items[it];
        sizes[it] = 0;
        switch (p.data) {
            .inst => |*in| switch (in.*) {
                .jmp, .jmp32 => |o| in.* = .{ .jmp8 = o },
                .jcc, .jcc32 => |o| in.* = .{ .jcc8 = o },
                .jmp8, .jcc8 => {},
                else => {
                    scratch.len = 0;
                    scratch.fixups.clearRetainingCapacity();
                    scratch.relocs.clearRetainingCapacity();
                    try Builder.emitInst(A.init(&scratch), in.*, labels);
                    sizes[it] = @intCast(scratch.len);
                },
            },
            .embed => |e| sizes[it] = e.len,
            else => {},
        }
    }
    var changed = true;
    while (changed) {
        changed = false;
        var off: u32 = 0;
        it = b.first;
        while (it != Node.none) : (it = b.nodes.items[it].next) {
            offs[it] = off;
            off += switch (b.nodes.items[it].data) {
                .inst => |in| switch (in) {
                    .jmp8, .jcc8 => 2,
                    .jmp32 => 5,
                    .jcc32 => 6,
                    else => sizes[it],
                },
                .@"align" => |al| (al.boundary - (off & (al.boundary - 1))) & (al.boundary - 1),
                else => sizes[it],
            };
        }
        it = b.first;
        while (it != Node.none) : (it = b.nodes.items[it].next) {
            const p = &b.nodes.items[it];
            if (p.data != .inst) continue;
            const in = &p.data.inst;
            if (in.* != .jmp8 and in.* != .jcc8) continue;
            const l = in.target().?;
            const ln = b.label_node.items[l.id];
            if (ln == Node.none) return error.UnboundLabel;
            const disp: i64 = @as(i64, offs[ln]) - @as(i64, offs[it] + 2);
            if (std.math.cast(i8, disp) == null) {
                in.* = switch (in.*) {
                    .jmp8 => |o| .{ .jmp32 = o },
                    .jcc8 => |o| .{ .jcc32 = o },
                    else => unreachable,
                };
                changed = true;
            }
        }
    }
}

/// `shortenBranches` followed by `serialize` through a validating Assembler into `cb`, with
/// every instruction encoded once instead of twice (same bytes; call `cb.finalize()` after).
/// 1. Every non-branch node is encoded at a compact offset (branches, labels and padding take
///    no space yet), which gives its size.
/// 2. Branch relaxation over those sizes, as in `shortenBranches`, gives final offsets.
/// 3. Back to front, each node moves to its final offset (never before its compact one) and
///    branches, padding and label bindings are emitted there; fixups of moved instructions
///    are shifted with them.
/// One u32 per node: the size of an instruction or embed, or the final offset of any other
/// node (those take no space in the compact layout).
pub fn serializeShortened(b: *Builder, cb: *CodeBuffer) !void {
    const slot = try b.gpa.alloc(u32, b.nodes.items.len);
    defer b.gpa.free(slot);
    const labels = try b.gpa.alloc(core.Label, b.label_node.items.len);
    defer b.gpa.free(labels);
    for (labels) |*l| l.* = try cb.newLabel();
    const a = x.AssemblerT(.{ .validate = true }).init(cb);
    const fix0 = cb.fixups.items.len;
    const rel0 = cb.relocs.items.len;
    const start = cb.offset();
    const isBranch = struct {
        inline fn f(d: Node.Data) bool {
            return d == .inst and switch (d.inst) {
                .jmp8, .jcc8, .jmp32, .jcc32 => true,
                else => false,
            };
        }
    }.f;
    var it = b.first;
    while (it != Node.none) : (it = b.nodes.items[it].next) {
        const p = &b.nodes.items[it];
        const at = cb.offset();
        switch (p.data) {
            .inst => |*in| switch (in.*) {
                .jmp, .jmp32 => |o| in.* = .{ .jmp8 = o },
                .jcc, .jcc32 => |o| in.* = .{ .jcc8 = o },
                .jmp8, .jcc8 => {},
                else => try Builder.emitInst(a, in.*, labels),
            },
            .embed => |e| try cb.emitBytes(b.slice(e.off, e.len)),
            else => {},
        }
        slot[it] = cb.offset() - at;
    }
    const compact_end = cb.offset();
    const fix_end = cb.fixups.items.len;
    var end = start;
    var changed = true;
    while (changed) {
        changed = false;
        var off = start;
        it = b.first;
        while (it != Node.none) : (it = b.nodes.items[it].next) {
            const d = b.nodes.items[it].data;
            switch (d) {
                .inst => |in| switch (in) {
                    .jmp8, .jcc8, .jmp32, .jcc32 => {
                        slot[it] = off;
                        off += switch (in) {
                            .jmp8, .jcc8 => 2,
                            .jmp32 => 5,
                            else => 6,
                        };
                    },
                    else => off += slot[it],
                },
                .embed => off += slot[it],
                .@"align" => |al| {
                    slot[it] = off;
                    off += (al.boundary - (off & (al.boundary - 1))) & (al.boundary - 1);
                },
                .label, .comment => slot[it] = off,
            }
        }
        end = off;
        it = b.first;
        while (it != Node.none) : (it = b.nodes.items[it].next) {
            const p = &b.nodes.items[it];
            if (p.data != .inst) continue;
            const in = &p.data.inst;
            if (in.* != .jmp8 and in.* != .jcc8) continue;
            const ln = b.label_node.items[in.target().?.id];
            if (ln == Node.none) return error.UnboundLabel;
            const disp: i64 = @as(i64, slot[ln]) - @as(i64, slot[it] + 2);
            if (std.math.cast(i8, disp) == null) {
                in.* = switch (in.*) {
                    .jmp8 => |o| .{ .jmp32 = o },
                    .jcc8 => |o| .{ .jcc32 = o },
                    else => unreachable,
                };
                changed = true;
            }
        }
    }
    // Capacity for the final size now: emitting at `len = offset` below must never grow the
    // buffer (growth only keeps the bytes below `len`).
    try cb.ensure(end - compact_end);
    var k = fix_end;
    var kr = cb.relocs.items.len;
    var next_off = end; // final offset of the node after `it`
    var cpos = compact_end; // compact offset of the node after `it`
    it = b.last;
    while (it != Node.none) : (it = b.nodes.items[it].prev) {
        const d = b.nodes.items[it].data;
        if (d == .inst and !isBranch(d) or d == .embed) {
            const sz = slot[it];
            const off = next_off - sz;
            cpos -= sz;
            std.mem.copyBackwards(u8, cb.data[off..][0..sz], cb.data[cpos..][0..sz]);
            const shift = off - cpos;
            while (k > fix0 and cb.fixups.items[k - 1].at >= cpos) : (k -= 1) {
                cb.fixups.items[k - 1].at += shift;
                cb.fixups.items[k - 1].base += shift;
            }
            while (kr > rel0 and cb.relocs.items[kr - 1].at >= cpos) : (kr -= 1) {
                cb.relocs.items[kr - 1].at += @intCast(shift);
            }
            next_off = off;
            continue;
        }
        cb.len = slot[it];
        switch (d) {
            .inst => |in| try Builder.emitInst(a, in, labels),
            .label => |l| try a.bind(labels[l.id]),
            .@"align" => |al| if (al.nop) try a.alignNop(al.boundary) else try a.alignTrap(al.boundary),
            .comment, .embed => {},
        }
        next_off = slot[it];
    }
    cb.len = end;
}

// ---- tests ----------------------------------------------------------------------------
const t = std.testing;

fn expectSame(comptime f: fn (anytype) anyerror!void) !void {
    // Same program through the Assembler and through the Builder => identical bytes.
    var direct = CodeBuffer.init(t.allocator);
    defer direct.deinit();
    const a = x.AssemblerT(.{ .validate = true }).init(&direct);
    try f(a);
    try direct.finalize();

    var bld = Builder.init(t.allocator);
    defer bld.deinit();
    try f(&bld);
    var via = CodeBuffer.init(t.allocator);
    defer via.deinit();
    try bld.serialize(x.AssemblerT(.{ .validate = true }).init(&via));
    try via.finalize();
    try t.expectEqualSlices(u8, direct.code(), via.code());
}

/// Emits through either an Assembler (by method name) or a `*Builder` (as a node).
fn em(a: anytype, comptime tag: std.meta.Tag(Instr), args: anytype) !void {
    if (@TypeOf(a) == *Builder) {
        if (@TypeOf(args) == void) return a.add(tag);
        return a.emit(tag, args);
    }
    const f = @field(@TypeOf(a), @tagName(tag));
    if (@TypeOf(args) == void) return f(a);
    return @call(.auto, f, .{a} ++ args);
}

fn progLoop(e: anytype) anyerror!void {
    const a = e;
    const top = try a.newLabel();
    const done = try a.newLabel();
    try em(a, .push, .{.rbx});
    try em(a, .movRR, .{ .rax, .rdi });
    try em(a, .xorRR, .{ .rcx, .rcx });
    try a.bind(top);
    try em(a, .cmpRR, .{ .rcx, .rsi });
    try em(a, .jcc, .{ .ge, done });
    try em(a, .aluRM, .{ .add, .rax, x.ptrIdx(.rdx, .rcx, .x8, 0) });
    try em(a, .imulRRI, .{ .rbx, .rax, 3 });
    try em(a, .lea, .{ .rax, x.ptr(.rbx, -8) });
    try em(a, .movMR, .{ x.ptr(.rsp, 16), .rax });
    try em(a, .movMI, .{ x.ptr(.rdi, 0), -1 });
    try em(a, .aluRI, .{ .add, .rcx, 1 });
    try em(a, .movRI, .{ .r9, 1 << 40 });
    try em(a, .movabs, .{ .r10, 0xdead_beef_cafe });
    try em(a, .testRR, .{ .rax, .rax });
    try em(a, .jmp, .{top});
    try a.bind(done);
    try a.alignNop(16);
    try em(a, .pop, .{.rbx});
    try em(a, .callR, .{.r11});
    try em(a, .call, .{top});
    try em(a, .ret, {});
}

test "builder: serialize is byte-identical to the Assembler" {
    try expectSame(progLoop);
}

test "builder: node insertion with cursor and removal" {
    var b = Builder.init(t.allocator);
    defer b.deinit();
    try b.emit(.movRR, .{ .rax, .rdi }); // node 0
    try b.add(.ret); // node 1
    b.setCursor(0);
    try b.emit(.addRI, .{ .rax, 1 }); // inserted between
    b.setCursor(Node.none);
    try b.add(.nop); // inserted at the front
    try t.expectEqual(@as(usize, 4), b.count());
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    try b.format(&out);
    try t.expectEqualStrings("  nop\n  mov rax, rdi\n  add rax, 1\n  ret\n", out.items);
    b.removeNode(3); // the nop
    var cb = CodeBuffer.init(t.allocator);
    defer cb.deinit();
    try b.serialize(x.AssemblerT(.{}).init(&cb));
    try cb.finalize();
    try t.expectEqualSlices(u8, &.{ 0x48, 0x89, 0xF8, 0x48, 0x83, 0xC0, 0x01, 0xC3 }, cb.code());
}

test "builder: label errors" {
    var b = Builder.init(t.allocator);
    defer b.deinit();
    try t.expectError(error.InvalidLabel, b.emit(.jmp, .{.{ .id = 0 }}));
    const l = try b.newLabel();
    try b.bind(l);
    try t.expectError(error.LabelAlreadyBound, b.bind(l));
}

test "builder: dead code and jump-to-next removal" {
    var b = Builder.init(t.allocator);
    defer b.deinit();
    const l = try b.newLabel();
    try b.emit(.movRI, .{ .rax, 1 });
    try b.emit(.jmp, .{l});
    try b.emit(.movRI, .{ .rax, 2 }); // dead
    try b.add(.nop); // dead
    try b.comment("kept");
    try b.bind(l);
    try b.add(.ret);
    try b.add(.ret); // dead
    try b.runPasses(.{ removeDeadCode, removeJumpsToNext });
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    try b.format(&out);
    try t.expectEqualStrings("  mov rax, 1\n  ; kept\nL0:\n  ret\n", out.items);
}

test "builder: forward branch shortening (rel8 where it fits)" {
    var b = Builder.init(t.allocator);
    defer b.deinit();
    const near = try b.newLabel();
    const far = try b.newLabel();
    try b.emit(.jcc, .{ .e, near }); // 2 bytes
    try b.emit(.jmp, .{far}); // must stay rel32: 130 nops in between
    try b.bind(near);
    for (0..130) |_| try b.add(.nop);
    try b.bind(far);
    try b.add(.ret);
    try shortenBranches(&b);
    var cb = CodeBuffer.init(t.allocator);
    defer cb.deinit();
    try b.serialize(x.AssemblerT(.{}).init(&cb));
    try cb.finalize();
    const c = cb.code();
    try t.expectEqualSlices(u8, &.{ 0x74, 0x05 }, c[0..2]);
    try t.expectEqualSlices(u8, &.{ 0xE9, 130, 0, 0, 0 }, c[2..7]);
    try t.expectEqual(@as(usize, 2 + 5 + 130 + 1), c.len);
}

test "builder: shortening converges when one long branch pushes another out of range" {
    var b = Builder.init(t.allocator);
    defer b.deinit();
    const l1 = try b.newLabel();
    const l2 = try b.newLabel();
    try b.emit(.jmp, .{l1}); // spans the jcc below plus 124 nops
    try b.emit(.jcc, .{ .ne, l2 }); // spans 124 nops + 4 more: 128 -> long
    for (0..124) |_| try b.add(.nop);
    try b.bind(l1);
    for (0..4) |_| try b.add(.nop);
    try b.bind(l2);
    try b.add(.ret);
    try shortenBranches(&b);
    var cb = CodeBuffer.init(t.allocator);
    defer cb.deinit();
    try b.serialize(x.AssemblerT(.{}).init(&cb));
    try cb.finalize();
    const c = cb.code();
    // jcc rel32 (6 B) makes jmp's displacement 6+124 = 130 -> jmp long too.
    try t.expectEqual(@as(u8, 0xE9), c[0]);
    try t.expectEqualSlices(u8, &.{ 0x0F, 0x85 }, c[5..7]);
}

test "builder: shortened code executes (fuzz vs Assembler semantics)" {
    // Random streams of nops and forward/backward branches: shortened output must be no
    // longer than the Assembler's and must finalize (all displacements in range).
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const r = prng.random();
    for (0..200) |_| {
        var b = Builder.init(t.allocator);
        defer b.deinit();
        var labels: [8]Label = undefined;
        for (&labels) |*l| l.* = try b.newLabel();
        var bound: [8]bool = @splat(false);
        for (0..60) |_| {
            switch (r.uintLessThan(u8, 4)) {
                0 => for (0..r.uintLessThan(u8, 40)) |_| try b.add(.nop),
                1 => try b.emit(.jmp, .{labels[r.uintLessThan(u8, 8)]}),
                2 => try b.emit(.jcc, .{ .ne, labels[r.uintLessThan(u8, 8)] }),
                else => {
                    const k = r.uintLessThan(u8, 8);
                    if (!bound[k]) {
                        try b.bind(labels[k]);
                        bound[k] = true;
                    }
                },
            }
        }
        for (labels, 0..) |l, k| if (!bound[k]) try b.bind(l);
        try b.add(.ret);
        var plain = CodeBuffer.init(t.allocator);
        defer plain.deinit();
        try b.serialize(x.AssemblerT(.{}).init(&plain));
        try plain.finalize();
        try shortenBranches(&b);
        var short = CodeBuffer.init(t.allocator);
        defer short.deinit();
        try b.serialize(x.AssemblerT(.{}).init(&short));
        try short.finalize();
        try t.expect(short.code().len <= plain.code().len);
    }
}

test "builder: shortenBranches is a re-runnable pass; sized branches format and embed" {
    var b = Builder.init(t.allocator);
    defer b.deinit();
    const l = try b.newLabel();
    try b.bind(l);
    try b.emit(.jcc, .{ .ne, l });
    try b.emit(.jmp, .{l});
    try b.embed(&.{ 0xAB, 0xCD }); // reachable data: not removed as dead code
    try b.runPasses(.{ removeDeadCode, shortenBranches, shortenBranches });
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    try b.format(&out);
    try t.expectEqualStrings("L0:\n  jne short L0\n  jmp short L0\n  .embed 2 bytes\n", out.items);
    var cb = CodeBuffer.init(t.allocator);
    defer cb.deinit();
    try b.serialize(x.AssemblerT(.{}).init(&cb));
    try cb.finalize();
    try t.expectEqualSlices(u8, &.{ 0x75, 0xFE, 0xEB, 0xFC, 0xAB, 0xCD }, cb.code());
}

test "builder: scalar SSE nodes encode like LLVM" {
    var b = Builder.init(std.testing.allocator);
    defer b.deinit();
    try b.emit(.sseRR, .{ .addsd, 1, 2 }); // f2 0f 58 ca
    try b.emit(.sseRR, .{ .ucomiss, 9, 0 }); // 44 0f 2e c8
    try b.emit(.sseRM, .{ .movss, 0, x.ptr(.rbp, -8) }); // f3 0f 10 45 f8
    try b.emit(.sseMR, .{ .movsd, x.ptr(.rax, 0), 15 }); // f2 44 0f 11 38
    try b.emit(.movqXR, .{ 3, .r10 }); // 66 49 0f 6e da
    try b.emit(.movqRX, .{ .rax, 3 }); // 66 48 0f 7e d8
    try b.emit(.cvtFromInt, .{ .cvtsi2sd, 0, .rdi }); // f2 48 0f 2a c7
    try b.emit(.cvtToInt, .{ .cvttss2si, .r10, 1 }); // f3 4c 0f 2c d1
    try b.emit(.setcc, .{ .a, .r10 }); // 41 0f 97 c2
    try b.emit(.movzxB, .{ .r10, .r10 }); // 45 0f b6 d2
    var cb = CodeBuffer.init(std.testing.allocator);
    defer cb.deinit();
    try b.serialize(x.AssemblerT(.{ .validate = true }).init(&cb));
    try std.testing.expectEqualSlices(u8, &.{
        0xf2, 0x0f, 0x58, 0xca,
        0x44, 0x0f, 0x2e, 0xc8,
        0xf3, 0x0f, 0x10, 0x45,
        0xf8, 0xf2, 0x44, 0x0f,
        0x11, 0x38, 0x66, 0x49,
        0x0f, 0x6e, 0xda, 0x66,
        0x48, 0x0f, 0x7e, 0xd8,
        0xf2, 0x48, 0x0f, 0x2a,
        0xc7, 0xf3, 0x4c, 0x0f,
        0x2c, 0xd1, 0x41, 0x0f,
        0x97, 0xc2, 0x45, 0x0f,
        0xb6, 0xd2,
    }, cb.code());
    var txt: std.ArrayList(u8) = .empty;
    defer txt.deinit(std.testing.allocator);
    try formatInstImpl(std.testing.allocator, &txt, .{ .sseRR = .{ .addsd, 1, 2 } });
    try std.testing.expectEqualStrings("addsd xmm1, xmm2", txt.items);
}

test "builder: vector SSE and extra GP nodes encode like LLVM" {
    var b = Builder.init(std.testing.allocator);
    defer b.deinit();
    try b.emit(.sseRR, .{ .addps, 1, 2 }); // 0f 58 ca
    try b.emit(.sseRR, .{ .mulpd, 1, 10 }); // 66 41 0f 59 ca
    try b.emit(.sseRR, .{ .maxpd, 9, 2 }); // 66 44 0f 5f ca
    try b.emit(.sseRR, .{ .paddd, 1, 2 }); // 66 0f fe ca
    try b.emit(.sseRR, .{ .psubq, 1, 2 }); // 66 0f fb ca
    try b.emit(.sseRR, .{ .pxor, 14, 15 }); // 66 45 0f ef f7
    try b.emit(.sseRR, .{ .pmuludq, 1, 9 }); // 66 41 0f f4 c9
    try b.emit(.sseRR, .{ .punpckldq, 1, 2 }); // 66 0f 62 ca
    try b.emit(.sseRR, .{ .punpcklqdq, 1, 2 }); // 66 0f 6c ca
    try b.emit(.sseRR, .{ .unpcklpd, 1, 2 }); // 66 0f 14 ca
    try b.emit(.sseRMop, .{ .addpd, 3, x.ptr(.rbp, -32) }); // 66 0f 58 5d e0
    try b.emit(.sseRMop, .{ .addsd, 10, x.ptr(.rax, 8) }); // f2 44 0f 58 50 08
    try b.emit(.sseRMop, .{ .paddd, 1, x.ptr(.r12, 0) }); // 66 41 0f fe 0c 24
    try b.emit(.sseRM, .{ .movups, 1, x.ptr(.rdi, 0) }); // 0f 10 0f
    try b.emit(.sseMR, .{ .movdqu, x.ptr(.rsi, 16), 9 }); // f3 44 0f 7f 4e 10
    try b.emit(.sseRM, .{ .movaps, 2, x.ptr(.rbp, -48) }); // 0f 28 55 d0
    try b.emit(.sseRRI, .{ .pshufd, 1, 9, 0xF5 }); // 66 41 0f 70 c9 f5
    try b.emit(.sseRRI, .{ .shufps, 2, 2, 0 }); // 0f c6 d2 00
    try b.emit(.sseRMI, .{ .pshufd, 3, x.ptr(.rbp, -32), 0xF5 }); // 66 0f 70 5d e0 f5
    try b.emit(.movdXR, .{ 1, .rax }); // 66 0f 6e c8
    try b.emit(.movdRX, .{ .r10, 9 }); // 66 45 0f 7e ca
    try b.emit(.movsxd, .{ .rax, .r10 }); // 49 63 c2
    try b.emit(.shiftRI, .{ .shl, .r10, 3 }); // 49 c1 e2 03
    try b.emit(.shiftRI, .{ .sar, .rax, 63 }); // 48 c1 f8 3f
    try b.emit(.neg, .{.r9}); // 49 f7 d9
    try b.emit(.zero32, .{.r8}); // 45 31 c0
    try b.emit(.zero32, .{.rax}); // 31 c0
    var cb = CodeBuffer.init(std.testing.allocator);
    defer cb.deinit();
    try b.serialize(x.AssemblerT(.{ .validate = true }).init(&cb));
    try std.testing.expectEqualSlices(u8, &.{
        0x0f, 0x58, 0xca, 0x66, 0x41, 0x0f, 0x59, 0xca, 0x66, 0x44, 0x0f, 0x5f,
        0xca, 0x66, 0x0f, 0xfe, 0xca, 0x66, 0x0f, 0xfb, 0xca, 0x66, 0x45, 0x0f,
        0xef, 0xf7, 0x66, 0x41, 0x0f, 0xf4, 0xc9, 0x66, 0x0f, 0x62, 0xca, 0x66,
        0x0f, 0x6c, 0xca, 0x66, 0x0f, 0x14, 0xca, 0x66, 0x0f, 0x58, 0x5d, 0xe0,
        0xf2, 0x44, 0x0f, 0x58, 0x50, 0x08, 0x66, 0x41, 0x0f, 0xfe, 0x0c, 0x24,
        0x0f, 0x10, 0x0f, 0xf3, 0x44, 0x0f, 0x7f, 0x4e, 0x10, 0x0f, 0x28, 0x55,
        0xd0, 0x66, 0x41, 0x0f, 0x70, 0xc9, 0xf5, 0x0f, 0xc6, 0xd2, 0x00, 0x66,
        0x0f, 0x70, 0x5d, 0xe0, 0xf5, 0x66, 0x0f, 0x6e, 0xc8, 0x66, 0x45, 0x0f,
        0x7e, 0xca, 0x49, 0x63, 0xc2, 0x49, 0xc1, 0xe2, 0x03, 0x48, 0xc1, 0xf8,
        0x3f, 0x49, 0xf7, 0xd9, 0x45, 0x31, 0xc0, 0x31, 0xc0,
    }, cb.code());
    // pmulld (SSE4.1) unless the build gate excludes it.
    var b2 = Builder.init(std.testing.allocator);
    defer b2.deinit();
    try b2.emit(.pmulld, .{ 1, 2 }); // 66 0f 38 40 ca
    var cb2 = CodeBuffer.init(std.testing.allocator);
    defer cb2.deinit();
    if (b2.serialize(x.AssemblerT(.{ .validate = true }).init(&cb2))) {
        try std.testing.expectEqualSlices(u8, &.{ 0x66, 0x0f, 0x38, 0x40, 0xca }, cb2.code());
    } else |e| {
        try std.testing.expect(x.build_gate != null and !x.build_gate.?.contains(.SSE4_1));
        try std.testing.expectEqual(error.InvalidOperand, e);
    }
    // The BMI2 forms, under the same rule.
    var b3 = Builder.init(std.testing.allocator);
    defer b3.deinit();
    try b3.emit(.rorx, .{ true, .rax, .r9, 13 }); // c4 c3 fb f0 c1 0d
    try b3.emit(.rorx, .{ false, .r8, .rsi, 25 }); // c4 63 7b f0 c6 19
    try b3.emit(.shiftX, .{ .shl, true, .rax, .r8, .rdx }); // c4 c2 e9 f7 c0
    try b3.emit(.shiftX, .{ .shr, false, .r10, .rcx, .rbx }); // c4 62 63 f7 d1
    try b3.emit(.shiftX, .{ .sar, true, .rdi, .rbp, .r12 }); // c4 e2 9a f7 fd
    var cb3 = CodeBuffer.init(std.testing.allocator);
    defer cb3.deinit();
    if (b3.serialize(x.AssemblerT(.{ .validate = true }).init(&cb3))) {
        try std.testing.expectEqualSlices(u8, &.{
            0xc4, 0xc3, 0xfb, 0xf0, 0xc1, 0x0d, 0xc4, 0x63, 0x7b, 0xf0, 0xc6, 0x19, 0xc4, 0xc2, 0xe9, 0xf7, 0xc0,
            0xc4, 0x62, 0x63, 0xf7, 0xd1, 0xc4, 0xe2, 0x9a, 0xf7, 0xfd,
        }, cb3.code());
    } else |e| {
        try std.testing.expect(!gatedBmi2());
        try std.testing.expectEqual(error.InvalidOperand, e);
    }
    var b4 = Builder.init(std.testing.allocator);
    defer b4.deinit();
    try b4.emit(.cmpMI, .{ 1, x.ptr(.rdi, 0), -56 }); // 80 3f c8
    try b4.emit(.cmpMI, .{ 2, x.ptr(.rax, 8), 100 }); // 66 83 78 08 64
    try b4.emit(.cmpMI, .{ 4, x.ptr(.r12, 0), 0x12345 }); // 41 81 3c 24 45 23 01 00
    try b4.emit(.cmpMI, .{ 8, x.ptr(.rbp, -32), -1 }); // 48 83 7d e0 ff
    var cb4 = CodeBuffer.init(std.testing.allocator);
    defer cb4.deinit();
    try b4.serialize(x.AssemblerT(.{ .validate = true }).init(&cb4));
    try std.testing.expectEqualSlices(u8, &.{
        0x80, 0x3f, 0xc8, 0x66, 0x83, 0x78, 0x08, 0x64, 0x41, 0x81, 0x3c, 0x24, 0x45, 0x23, 0x01, 0x00, 0x48, 0x83, 0x7d, 0xe0, 0xff,
    }, cb4.code());
    var txt: std.ArrayList(u8) = .empty;
    defer txt.deinit(std.testing.allocator);
    for ([_]Instr{ .{ .rorx = .{ false, .r8, .rsi, 25 } }, .{ .shiftX = .{ .sar, true, .rdi, .rbp, .r12 } }, .{ .cmpMI = .{ 2, x.ptr(.rax, 8), 100 } } }, [_][]const u8{ "rorx r8.d, rsi, 25", "sarx rdi, rbp, r12", "cmp16 [rax+8], 100" }) |i, want| {
        txt.clearRetainingCapacity();
        try formatInstImpl(std.testing.allocator, &txt, i);
        try std.testing.expectEqualStrings(want, txt.items);
    }
    txt.clearRetainingCapacity();
    try formatInstImpl(std.testing.allocator, &txt, .{ .sseRRI = .{ .pshufd, 1, 9, 0xF5 } });
    try std.testing.expectEqualStrings("pshufd xmm1, xmm9, 245", txt.items);
}

test "x64 builder: serializeShortened matches shortenBranches + serialize" {
    // Short and long forward/backward branches, an alignment, embedded bytes, a call to a
    // label (a fixup inside a moved instruction) and a non-empty buffer to start with.
    const build = struct {
        fn f(b: *Builder) !void {
            const top = try b.newLabel();
            const far = try b.newLabel();
            const near = try b.newLabel();
            const func = try b.newLabel();
            try b.bind(top);
            try b.emit(.call, .{func});
            try b.emit(.jcc, .{ .e, near });
            try b.emit(.jmp, .{far});
            try b.bind(near);
            for (0..40) |_| try b.emit(.addRI, .{ .rax, 0x12345 });
            try b.alignNop(16);
            try b.embed(&.{ 0xAA, 0xBB, 0xCC });
            try b.emit(.jcc, .{ .ne, top });
            try b.emit(.jmp, .{near});
            try b.bind(far);
            try b.add(.ret);
            try b.alignTrap(8);
            try b.bind(func);
            try b.emit(.movRR, .{ .rax, .rcx });
            try b.add(.ret);
        }
    }.f;
    for ([_]usize{ 0, 5 }) |pre| {
        var b1 = Builder.init(t.allocator);
        defer b1.deinit();
        try build(&b1);
        try shortenBranches(&b1);
        var want = CodeBuffer.init(t.allocator);
        defer want.deinit();
        for (0..pre) |_| try want.emitBytes(&.{0x90});
        try b1.serialize(x.AssemblerT(.{ .validate = true }).init(&want));
        try want.finalize();

        var b2 = Builder.init(t.allocator);
        defer b2.deinit();
        try build(&b2);
        var got = CodeBuffer.init(t.allocator);
        defer got.deinit();
        for (0..pre) |_| try got.emitBytes(&.{0x90});
        try serializeShortened(&b2, &got);
        try got.finalize();
        if (pre == 0) try t.expectEqualSlices(u8, want.code(), got.code());
        // With a prefix, alignment is taken from the absolute offset (here 5) in both.
        try t.expectEqual(want.code().len, got.code().len);
    }
}
