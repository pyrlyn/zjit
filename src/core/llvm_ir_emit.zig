//! `ir.Func` -> LLVM IR for the ORC host backend (`llvm_host_compile.zig`). Needs the LLVM C API
//! (`-Dllvm-prefix`), so it is only imported by LLVM-enabled builds.
//!
//! Accepted: the untyped i64 subset the host compilers share (`Func.isIntOnly`): constants,
//! copies, integer arithmetic, 64-bit loads and stores, calls of absolute addresses with i64
//! arguments, and `br`/`cbr`/`ret`, plus block parameters (rewritten by `lowerBlockParams`).
//! Anything else (floats, vectors, frame slots, symbols, narrow loads, unwinding, ABI metadata)
//! is `supports == false` and stays with the native compilers.
//!
//! Every vreg is an `alloca` of i64, zero-initialized (a vreg that is read before its definition
//! reads 0, as in the interpreter); `mem2reg` turns them into SSA values.
const std = @import("std");
const ir = @import("ir.zig");
const c = @import("llvm_c");

pub const Error = error{ OutOfMemory, InvalidIr, LlvmFailed };

/// True if `emit` accepts `f`. A function that does not verify is not accepted either, so the
/// native compiler reports its error.
pub fn supports(f: *const ir.Func) bool {
    if (f.hasArgAbi() or f.vector_abi or f.hasVectorShapes()) return false;
    if (f.params > ir.max_args or !f.isIntOnly()) return false;
    f.verify() catch return false;
    return true;
}

/// Builds a module holding `f` as the C-ABI function `name` (i64 parameters, i64 result) in
/// `ctx`. `f` must satisfy `supports`. The caller owns the module.
pub fn emit(
    gpa: std.mem.Allocator,
    ctx: c.LLVMContextRef,
    f0: *const ir.Func,
    name: [*:0]const u8,
    triple: [*:0]const u8,
    data_layout: [*:0]const u8,
) Error!c.LLVMModuleRef {
    var lowered: ?ir.Func = if (f0.hasBlockEdges()) f0.lowerBlockParams(gpa) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.InvalidIr,
    } else null;
    defer if (lowered) |*g| g.deinit();
    const f: *const ir.Func = if (lowered) |*g| g else f0;

    const module = c.LLVMModuleCreateWithNameInContext(name, ctx);
    errdefer c.LLVMDisposeModule(module);
    c.LLVMSetTarget(module, triple);
    c.LLVMSetDataLayout(module, data_layout);
    const builder = c.LLVMCreateBuilderInContext(ctx);
    defer c.LLVMDisposeBuilder(builder);

    const i64_ty = c.LLVMInt64TypeInContext(ctx);
    const ptr_ty = c.LLVMPointerTypeInContext(ctx, 0);
    const param_types = try gpa.alloc(c.LLVMTypeRef, f.params);
    defer gpa.free(param_types);
    @memset(param_types, i64_ty);
    const fn_ty = c.LLVMFunctionType(i64_ty, param_types.ptr, f.params, 0);
    const function = c.LLVMAddFunction(module, name, fn_ty);

    const entry = c.LLVMAppendBasicBlockInContext(ctx, function, "entry");
    const blocks = try gpa.alloc(c.LLVMBasicBlockRef, f.blocks.items.len);
    defer gpa.free(blocks);
    for (blocks) |*b| b.* = c.LLVMAppendBasicBlockInContext(ctx, function, "bb");

    c.LLVMPositionBuilderAtEnd(builder, entry);
    const slots = try gpa.alloc(c.LLVMValueRef, f.num_vregs);
    defer gpa.free(slots);
    const zero = c.LLVMConstInt(i64_ty, 0, 0);
    for (slots, 0..) |*slot, i| {
        slot.* = c.LLVMBuildAlloca(builder, i64_ty, "v");
        _ = c.LLVMBuildStore(builder, if (i < f.params) c.LLVMGetParam(function, @intCast(i)) else zero, slot.*);
    }
    _ = c.LLVMBuildBr(builder, blocks[0]);

    var e: Emitter = .{ .ctx = ctx, .module = module, .function = function, .builder = builder, .i64_ty = i64_ty, .ptr_ty = ptr_ty, .slots = slots, .gpa = gpa, .trap = null };
    for (f.blocks.items, blocks) |block, llvm_block| {
        c.LLVMPositionBuilderAtEnd(builder, llvm_block);
        for (block.ops.items) |op| try e.op(op, blocks);
    }

    var msg: [*c]u8 = null;
    defer if (msg != null) c.LLVMDisposeMessage(msg);
    if (c.LLVMVerifyModule(module, c.LLVMReturnStatusAction, &msg) != 0) return error.LlvmFailed;
    return module;
}

const Emitter = struct {
    ctx: c.LLVMContextRef,
    module: c.LLVMModuleRef,
    function: c.LLVMValueRef,
    builder: c.LLVMBuilderRef,
    i64_ty: c.LLVMTypeRef,
    ptr_ty: c.LLVMTypeRef,
    slots: []const c.LLVMValueRef,
    gpa: std.mem.Allocator,
    /// Shared block that traps; created by the first division.
    trap: ?c.LLVMBasicBlockRef,

    fn load(e: *const Emitter, v: ir.VReg) c.LLVMValueRef {
        return c.LLVMBuildLoad2(e.builder, e.i64_ty, e.slots[v], "");
    }
    fn store(e: *const Emitter, v: ir.VReg, value: c.LLVMValueRef) void {
        _ = c.LLVMBuildStore(e.builder, value, e.slots[v]);
    }
    fn imm(e: *const Emitter, v: i64) c.LLVMValueRef {
        return c.LLVMConstInt(e.i64_ty, @bitCast(v), 0);
    }

    /// Address `base + disp` as a pointer; unaligned accesses are allowed.
    fn address(e: *const Emitter, base: ir.VReg, disp: i32) c.LLVMValueRef {
        const p = c.LLVMBuildIntToPtr(e.builder, e.load(base), e.ptr_ty, "");
        if (disp == 0) return p;
        var off = e.imm(disp);
        return c.LLVMBuildGEP2(e.builder, c.LLVMInt8TypeInContext(e.ctx), p, &off, 1, "");
    }

    /// Division and remainder trap (as the interpreter and the native compilers do) for a zero
    /// divisor and for `minInt / -1`, instead of being undefined behaviour for LLVM.
    fn guardDivision(e: *Emitter, a: c.LLVMValueRef, b: c.LLVMValueRef) void {
        if (e.trap == null) {
            const saved = c.LLVMGetInsertBlock(e.builder);
            const bb = c.LLVMAppendBasicBlockInContext(e.ctx, e.function, "trap");
            c.LLVMPositionBuilderAtEnd(e.builder, bb);
            const id = c.LLVMLookupIntrinsicID("llvm.trap", "llvm.trap".len);
            const decl = c.LLVMGetIntrinsicDeclaration(e.module, id, null, 0);
            _ = c.LLVMBuildCall2(e.builder, c.LLVMGlobalGetValueType(decl), decl, null, 0, "");
            _ = c.LLVMBuildUnreachable(e.builder);
            c.LLVMPositionBuilderAtEnd(e.builder, saved);
            e.trap = bb;
        }
        const is_zero = c.LLVMBuildICmp(e.builder, c.LLVMIntEQ, b, e.imm(0), "");
        const is_min = c.LLVMBuildICmp(e.builder, c.LLVMIntEQ, a, e.imm(std.math.minInt(i64)), "");
        const is_neg1 = c.LLVMBuildICmp(e.builder, c.LLVMIntEQ, b, e.imm(-1), "");
        const overflow = c.LLVMBuildAnd(e.builder, is_min, is_neg1, "");
        const bad = c.LLVMBuildOr(e.builder, is_zero, overflow, "");
        const ok = c.LLVMAppendBasicBlockInContext(e.ctx, e.function, "div");
        _ = c.LLVMBuildCondBr(e.builder, bad, e.trap.?, ok);
        c.LLVMPositionBuilderAtEnd(e.builder, ok);
    }

    fn op(e: *Emitter, o: ir.Op, blocks: []const c.LLVMBasicBlockRef) Error!void {
        const b = e.builder;
        switch (o) {
            .@"const" => |x| e.store(x.dst, e.imm(x.imm)),
            .copy => |x| e.store(x.dst, e.load(x.src)),
            .arith => |x| {
                const lhs = e.load(x.a);
                var rhs = e.load(x.b);
                // IR shifts mask the count to 6 bits; LLVM shifts by 64 or more are poison.
                if (x.op == .shl or x.op == .shr or x.op == .sar) rhs = c.LLVMBuildAnd(b, rhs, e.imm(63), "");
                if (x.op == .sdiv or x.op == .srem) e.guardDivision(lhs, rhs);
                const v = switch (x.op) {
                    .add => c.LLVMBuildAdd(b, lhs, rhs, ""),
                    .sub => c.LLVMBuildSub(b, lhs, rhs, ""),
                    .mul => c.LLVMBuildMul(b, lhs, rhs, ""),
                    .@"and" => c.LLVMBuildAnd(b, lhs, rhs, ""),
                    .@"or" => c.LLVMBuildOr(b, lhs, rhs, ""),
                    .xor => c.LLVMBuildXor(b, lhs, rhs, ""),
                    .shl => c.LLVMBuildShl(b, lhs, rhs, ""),
                    .shr => c.LLVMBuildLShr(b, lhs, rhs, ""),
                    .sar => c.LLVMBuildAShr(b, lhs, rhs, ""),
                    .sdiv => c.LLVMBuildSDiv(b, lhs, rhs, ""),
                    .srem => c.LLVMBuildSRem(b, lhs, rhs, ""),
                };
                e.store(x.dst, v);
            },
            .load => |x| {
                const v = c.LLVMBuildLoad2(b, e.i64_ty, e.address(x.base, x.disp), "");
                c.LLVMSetAlignment(v, 1);
                e.store(x.dst, v);
            },
            .store => |x| {
                const s = c.LLVMBuildStore(b, e.load(x.src), e.address(x.base, x.disp));
                c.LLVMSetAlignment(s, 1);
            },
            .call => |x| {
                const types = try e.gpa.alloc(c.LLVMTypeRef, x.args.len);
                defer e.gpa.free(types);
                const args = try e.gpa.alloc(c.LLVMValueRef, x.args.len);
                defer e.gpa.free(args);
                for (x.args, types, args) |a, *t, *v| {
                    t.* = e.i64_ty;
                    v.* = e.load(a);
                }
                const ty = c.LLVMFunctionType(e.i64_ty, types.ptr, @intCast(types.len), 0);
                const callee = c.LLVMConstIntToPtr(c.LLVMConstInt(e.i64_ty, x.addr, 0), e.ptr_ty);
                e.store(x.dst, c.LLVMBuildCall2(b, ty, callee, args.ptr, @intCast(args.len), ""));
            },
            .br => |target| _ = c.LLVMBuildBr(b, blocks[target]),
            .cbr => |x| {
                const pred: c.LLVMIntPredicate = switch (x.cond) {
                    .eq => c.LLVMIntEQ,
                    .ne => c.LLVMIntNE,
                    .lt => c.LLVMIntSLT,
                    .le => c.LLVMIntSLE,
                    .gt => c.LLVMIntSGT,
                    .ge => c.LLVMIntSGE,
                    .ult => c.LLVMIntULT,
                    .ule => c.LLVMIntULE,
                    .ugt => c.LLVMIntUGT,
                    .uge => c.LLVMIntUGE,
                };
                const cond = c.LLVMBuildICmp(b, pred, e.load(x.a), e.load(x.b), "");
                _ = c.LLVMBuildCondBr(b, cond, blocks[x.then], blocks[x.@"else"]);
            },
            .ret => |v| _ = c.LLVMBuildRet(b, e.load(v)),
            else => return error.InvalidIr, // excluded by `supports`; `bra`/`cbra` by lowerBlockParams
        }
    }
};
