//! Writes the object-file test module (`zig build test-objects`) for one target:
//! `gen <out.o> <elf|macho> <x86_64|aarch64>`. `main.c` links against it and checks the result.
const std = @import("std");
const jit = @import("pyrlyn_jit");
const ir = jit.ir;
const object = jit.object;

/// `i64 answer(i64 n)`: `puts(msg)` (an imported function, the address of a local string
/// through the GOT), `table[1]` (a direct data address with an addend) and `half(n)` (a float
/// function defined in the same object, called directly): returns `table[1] + (i64)(n * 0.5)`.
/// It has source positions: the object gets DWARF line tables.
/// `f32 scale(f32 x, i64 k)`: `x * k` through a frame slot (narrow stores and loads).
/// `struct pair pairs(a, b)`: a pair result of `divmod2` (C), its quotient doubled by `twice`
/// called through a GOT address (indirect call), returned as a pair. `struct big big(a, b)`:
/// an indirect result, filled by `fill` (C, nine arguments: one on the stack).
/// Unwinding (`unwind.cpp` throws through them, with `__gxx_personality_v0`):
/// `guarded(f, count, x)` returns `f(x)`, its cleanup pad increments `*count` and resumes;
/// `catcher(f, count, x)` calls `guarded`, its catch-all pad returns -1; `relay` calls
/// `guarded` without a pad (the exception passes); `keep(f, x)` holds six values in
/// callee-saved registers across `f(x)` (no personality: unwound through).
/// Thread-locals: `tls_bump()` increments this thread's `tls_counter` (defined here, 40 in
/// every thread) and returns it; `tls_c(x)` returns `x * 3 + c_tls` (C's `_Thread_local`),
/// `x * 3` kept across the access.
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
    \\  loc "tests/objects/half.src" 1
    \\  v1 = fconst.f64 0.5
    \\  loc "tests/objects/half.src" 2
    \\  v2 = mul.f64 v0 v1
    \\  loc "tests/objects/half.src" 3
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
    .{ .name = "guarded", .binding = .global, .src =
    \\func guarded 3
    \\slot 8 8
    \\personality @__gxx_personality_v0
    \\e:
    \\  v3 = slot 0
    \\  store v3 0 v1
    \\  v4 = call *v0 v2 unwind pad
    \\  ret v4
    \\pad:
    \\  v5 = landingpad
    \\  v6 = slot 0
    \\  v7 = load v6 0
    \\  v8 = load v7 0
    \\  v9 = const 1
    \\  v10 = add v8 v9
    \\  store v7 0 v10
    \\  v11 = call @_Unwind_Resume v5
    \\  ret v11
    },
    .{ .name = "catcher", .binding = .global, .src =
    \\func catcher 3
    \\personality @__gxx_personality_v0
    \\e:
    \\  v3 = call @guarded v0 v1 v2 unwind pad
    \\  ret v3
    \\pad:
    \\  v4 = landingpad.catch
    \\  v5 = call @__cxa_begin_catch v4
    \\  v6 = call @__cxa_end_catch
    \\  v7 = const -1
    \\  ret v7
    },
    .{ .name = "relay", .binding = .global, .src =
    \\func relay 3
    \\personality @__gxx_personality_v0
    \\e:
    \\  v3 = call @guarded v0 v1 v2
    \\  ret v3
    },
    .{ .name = "tls_bump", .binding = .global, .src =
    \\func tls_bump 0
    \\e:
    \\  v0 = tlsaddr @tls_counter
    \\  v1 = load v0 0
    \\  v2 = const 1
    \\  v3 = add v1 v2
    \\  store v0 0 v3
    \\  ret v3
    },
    .{ .name = "tls_c", .binding = .global, .src =
    \\func tls_c 1
    \\e:
    \\  v1 = const 3
    \\  v2 = mul v0 v1
    \\  v3 = tlsaddr @c_tls
    \\  v4 = load v3 0
    \\  v5 = add v4 v2
    \\  ret v5
    },
    .{ .name = "keep", .binding = .global, .src =
    \\func keep 2
    \\e:
    \\  v2 = const 3
    \\  v3 = mul v1 v2
    \\  v4 = add v3 v1
    \\  v5 = mul v4 v2
    \\  v6 = sub v5 v1
    \\  v7 = xor v6 v3
    \\  v8 = add v7 v4
    \\  v9 = call *v0 v1
    \\  v10 = add v9 v3
    \\  v11 = add v10 v4
    \\  v12 = add v11 v5
    \\  v13 = add v12 v6
    \\  v14 = add v13 v7
    \\  v15 = add v14 v8
    \\  ret v15
    },
};

/// Explicit Apple ARM64 vector ABI is not emitted for legacy targets.
const vector_funcs = [_]struct { name: []const u8, src: []const u8 }{
    .{ .name = "vector_add", .src =
    \\func vector_add 2 v2i64 v2i64 -> v2i64
    \\vector_abi
    \\e:
    \\  v2 = add.v2i64 v0 v1
    \\  ret v2
    },
    .{ .name = "vector_stack", .src =
    \\func vector_stack 11 v2i64 v2i64 v2i64 v2i64 v2i64 v2i64 v2i64 v2i64 f32 v2i64 i64 -> v2i64
    \\vector_abi
    \\e:
    \\  v11 = add.v2i64 v0 v1
    \\  v12 = add.v2i64 v11 v2
    \\  v13 = add.v2i64 v12 v3
    \\  v14 = add.v2i64 v13 v4
    \\  v15 = add.v2i64 v14 v5
    \\  v16 = add.v2i64 v15 v6
    \\  v17 = add.v2i64 v16 v7
    \\  v18 = add.v2i64 v17 v9
    \\  v19 = cvt.i64.f32 v8
    \\  v20 = add v19 v10
    \\  v21 = splat.v2i64 v20
    \\  v22 = add.v2i64 v18 v21
    \\  ret v22
    },
    .{ .name = "vector_call", .src =
    \\func vector_call 11 v2i64 v2i64 v2i64 v2i64 v2i64 v2i64 v2i64 v2i64 f32 v2i64 i64 -> v2i64
    \\vector_abi
    \\e:
    \\  v11 = call.v2i64 @vector_stock v0 v1 v2 v3 v4 v5 v6 v7 v8 v9 v10
    \\  v12 = add.v2i64 v11 v0
    \\  ret v12
    },
    .{ .name = "opaque_turn_i8x8", .src =
    \\func opaque_turn_i8x8 2 i64 v2i64 -> v2i64
    \\vector_abi
    \\vector_shape v1 i8x8
    \\vector_shape v2 i8x8
    \\vector_return i8x8
    \\e:
    \\  store.v2i64 v0 8 v1
    \\  v2 = load.v2i64 v0 8
    \\  ret v2
    },
    .{ .name = "opaque_call_i8x8", .src =
    \\func opaque_call_i8x8 3 i64 v2i64 v2i64 -> v2i64
    \\vector_abi
    \\vector_shape v1 i8x8
    \\vector_shape v2 i8x8
    \\vector_shape v3 i8x8
    \\vector_shape v4 i8x8
    \\vector_return i8x8
    \\e:
    \\  v3 = call.v2i64 *v0 v1 v2
    \\  v4 = call.v2i64 @opaque_stock_i8x8 v3 v1
    \\  ret v4
    },
    .{ .name = "opaque_turn_i64x1", .src =
    \\func opaque_turn_i64x1 2 i64 v2i64 -> v2i64
    \\vector_abi
    \\vector_shape v1 i64x1
    \\vector_shape v2 i64x1
    \\vector_return i64x1
    \\e:
    \\  store.v2i64 v0 8 v1
    \\  v2 = load.v2i64 v0 8
    \\  ret v2
    },
    .{ .name = "opaque_call_i64x1", .src =
    \\func opaque_call_i64x1 3 i64 v2i64 v2i64 -> v2i64
    \\vector_abi
    \\vector_shape v1 i64x1
    \\vector_shape v2 i64x1
    \\vector_shape v3 i64x1
    \\vector_shape v4 i64x1
    \\vector_return i64x1
    \\e:
    \\  v3 = call.v2i64 *v0 v1 v2
    \\  v4 = call.v2i64 @opaque_stock_i64x1 v3 v1
    \\  ret v4
    },
    .{ .name = "opaque_turn_i8x16", .src =
    \\func opaque_turn_i8x16 2 i64 v2i64 -> v2i64
    \\vector_abi
    \\vector_shape v1 i8x16
    \\vector_shape v2 i8x16
    \\vector_return i8x16
    \\e:
    \\  store.v2i64 v0 8 v1
    \\  v2 = load.v2i64 v0 8
    \\  ret v2
    },
    .{ .name = "opaque_call_i8x16", .src =
    \\func opaque_call_i8x16 3 i64 v2i64 v2i64 -> v2i64
    \\vector_abi
    \\vector_shape v1 i8x16
    \\vector_shape v2 i8x16
    \\vector_shape v3 i8x16
    \\vector_shape v4 i8x16
    \\vector_return i8x16
    \\e:
    \\  v3 = call.v2i64 *v0 v1 v2
    \\  v4 = call.v2i64 @opaque_stock_i8x16 v3 v1
    \\  ret v4
    },
    .{ .name = "opaque_turn_i16x8", .src =
    \\func opaque_turn_i16x8 2 i64 v2i64 -> v2i64
    \\vector_abi
    \\vector_shape v1 i16x8
    \\vector_shape v2 i16x8
    \\vector_return i16x8
    \\e:
    \\  store.v2i64 v0 8 v1
    \\  v2 = load.v2i64 v0 8
    \\  ret v2
    },
    .{ .name = "opaque_call_i16x8", .src =
    \\func opaque_call_i16x8 3 i64 v2i64 v2i64 -> v2i64
    \\vector_abi
    \\vector_shape v1 i16x8
    \\vector_shape v2 i16x8
    \\vector_shape v3 i16x8
    \\vector_shape v4 i16x8
    \\vector_return i16x8
    \\e:
    \\  v3 = call.v2i64 *v0 v1 v2
    \\  v4 = call.v2i64 @opaque_stock_i16x8 v3 v1
    \\  ret v4
    },
    .{ .name = "opaque_stack", .src =
    \\func opaque_stack 13 f32 f32 f32 f32 f32 f32 f32 f32 f32 v2i64 v2i64 f32 i64 -> v2i64
    \\vector_abi
    \\vector_shape v9 i64x1
    \\vector_shape v10 i8x16
    \\vector_return i64x1
    \\e:
    \\  store.f32 v12 0 v8
    \\  store.v2i64 v12 8 v9
    \\  store.v2i64 v12 16 v10
    \\  store.f32 v12 32 v11
    \\  ret v9
    },
    .{ .name = "opaque_stack_call", .src =
    \\func opaque_stack_call 13 f32 f32 f32 f32 f32 f32 f32 f32 f32 v2i64 v2i64 f32 i64 -> v2i64
    \\vector_abi
    \\vector_shape v9 i64x1
    \\vector_shape v10 i8x16
    \\vector_shape v13 i64x1
    \\vector_return i64x1
    \\e:
    \\  v13 = call.v2i64 @opaque_stack_stock v0 v1 v2 v3 v4 v5 v6 v7 v8 v9 v10 v11 v12
    \\  ret v13
    },
    .{ .name = "opaque_ops_i8x8", .src =
    \\func opaque_ops_i8x8 4 i64 i64 v2i64 v2i64 -> v2i64
    \\vector_abi
    \\vector_shape v2 i8x8
    \\vector_shape v3 i8x8
    \\vector_shape v4 i8x8
    \\vector_shape v5 i8x8
    \\vector_shape v6 i8x8
    \\vector_shape v7 i8x8
    \\vector_return i8x8
    \\e:
    \\  v4 = splat.v2i64 v1
    \\  store.v2i64 v0 0 v4
    \\  v5 = and.v2i64 v2 v3
    \\  store.v2i64 v0 16 v5
    \\  v6 = or.v2i64 v2 v3
    \\  store.v2i64 v0 32 v6
    \\  v7 = xor.v2i64 v4 v6
    \\  store.v2i64 v0 48 v7
    \\  ret v7
    },
    .{ .name = "opaque_ops_i64x1", .src =
    \\func opaque_ops_i64x1 4 i64 i64 v2i64 v2i64 -> v2i64
    \\vector_abi
    \\vector_shape v2 i64x1
    \\vector_shape v3 i64x1
    \\vector_shape v4 i64x1
    \\vector_shape v5 i64x1
    \\vector_shape v6 i64x1
    \\vector_shape v7 i64x1
    \\vector_return i64x1
    \\e:
    \\  v4 = splat.v2i64 v1
    \\  store.v2i64 v0 0 v4
    \\  v5 = and.v2i64 v2 v3
    \\  store.v2i64 v0 16 v5
    \\  v6 = or.v2i64 v2 v3
    \\  store.v2i64 v0 32 v6
    \\  v7 = xor.v2i64 v4 v6
    \\  store.v2i64 v0 48 v7
    \\  ret v7
    },
    .{ .name = "opaque_ops_i8x16", .src =
    \\func opaque_ops_i8x16 4 i64 i64 v2i64 v2i64 -> v2i64
    \\vector_abi
    \\vector_shape v2 i8x16
    \\vector_shape v3 i8x16
    \\vector_shape v4 i8x16
    \\vector_shape v5 i8x16
    \\vector_shape v6 i8x16
    \\vector_shape v7 i8x16
    \\vector_return i8x16
    \\e:
    \\  v4 = splat.v2i64 v1
    \\  store.v2i64 v0 0 v4
    \\  v5 = and.v2i64 v2 v3
    \\  store.v2i64 v0 16 v5
    \\  v6 = or.v2i64 v2 v3
    \\  store.v2i64 v0 32 v6
    \\  v7 = xor.v2i64 v4 v6
    \\  store.v2i64 v0 48 v7
    \\  ret v7
    },
    .{ .name = "opaque_ops_i16x8", .src =
    \\func opaque_ops_i16x8 4 i64 i64 v2i64 v2i64 -> v2i64
    \\vector_abi
    \\vector_shape v2 i16x8
    \\vector_shape v3 i16x8
    \\vector_shape v4 i16x8
    \\vector_shape v5 i16x8
    \\vector_shape v6 i16x8
    \\vector_shape v7 i16x8
    \\vector_return i16x8
    \\e:
    \\  v4 = splat.v2i64 v1
    \\  store.v2i64 v0 0 v4
    \\  v5 = and.v2i64 v2 v3
    \\  store.v2i64 v0 16 v5
    \\  v6 = or.v2i64 v2 v3
    \\  store.v2i64 v0 32 v6
    \\  v7 = xor.v2i64 v4 v6
    \\  store.v2i64 v0 48 v7
    \\  ret v7
    },
    .{ .name = "opaque_eq_i8x8", .src =
    \\func opaque_eq_i8x8 3 i64 v2i64 v2i64 -> v2i64
    \\vector_abi
    \\vector_shape v1 i8x8
    \\vector_shape v2 i8x8
    \\vector_shape v3 i8x8
    \\vector_shape v4 i8x8
    \\vector_shape v5 i8x8
    \\vector_return i8x8
    \\e:
    \\  v3 = fcmp.v2i64 eq v1 v2
    \\  store.v2i64 v0 0 v3
    \\  v4 = fcmp.v2i64 eq v1 v1
    \\  store.v2i64 v0 16 v4
    \\  v5 = and.v2i64 v3 v4
    \\  ret v5
    },
    .{ .name = "opaque_eq_i64x1", .src =
    \\func opaque_eq_i64x1 3 i64 v2i64 v2i64 -> v2i64
    \\vector_abi
    \\vector_shape v1 i64x1
    \\vector_shape v2 i64x1
    \\vector_shape v3 i64x1
    \\vector_shape v4 i64x1
    \\vector_shape v5 i64x1
    \\vector_return i64x1
    \\e:
    \\  v3 = fcmp.v2i64 eq v1 v2
    \\  store.v2i64 v0 0 v3
    \\  v4 = fcmp.v2i64 eq v1 v1
    \\  store.v2i64 v0 16 v4
    \\  v5 = and.v2i64 v3 v4
    \\  ret v5
    },
    .{ .name = "opaque_eq_i8x16", .src =
    \\func opaque_eq_i8x16 3 i64 v2i64 v2i64 -> v2i64
    \\vector_abi
    \\vector_shape v1 i8x16
    \\vector_shape v2 i8x16
    \\vector_shape v3 i8x16
    \\vector_shape v4 i8x16
    \\vector_shape v5 i8x16
    \\vector_return i8x16
    \\e:
    \\  v3 = fcmp.v2i64 eq v1 v2
    \\  store.v2i64 v0 0 v3
    \\  v4 = fcmp.v2i64 eq v1 v1
    \\  store.v2i64 v0 16 v4
    \\  v5 = and.v2i64 v3 v4
    \\  ret v5
    },
    .{ .name = "opaque_eq_i16x8", .src =
    \\func opaque_eq_i16x8 3 i64 v2i64 v2i64 -> v2i64
    \\vector_abi
    \\vector_shape v1 i16x8
    \\vector_shape v2 i16x8
    \\vector_shape v3 i16x8
    \\vector_shape v4 i16x8
    \\vector_shape v5 i16x8
    \\vector_return i16x8
    \\e:
    \\  v3 = fcmp.v2i64 eq v1 v2
    \\  store.v2i64 v0 0 v3
    \\  v4 = fcmp.v2i64 eq v1 v1
    \\  store.v2i64 v0 16 v4
    \\  v5 = and.v2i64 v3 v4
    \\  ret v5
    },
    .{ .name = "opaque_reduce_i8x8", .src =
    \\func opaque_reduce_i8x8 2 i64 v2i64
    \\vector_abi
    \\vector_shape v1 i8x8
    \\e:
    \\  v2 = reduce_all_sign.v2i64 v1
    \\  store.v2i64 v0 0 v1
    \\  ret v2
    },
    .{ .name = "opaque_reduce_i64x1", .src =
    \\func opaque_reduce_i64x1 2 i64 v2i64
    \\vector_abi
    \\vector_shape v1 i64x1
    \\e:
    \\  v2 = reduce_all_sign.v2i64 v1
    \\  store.v2i64 v0 0 v1
    \\  ret v2
    },
    .{ .name = "opaque_reduce_i8x16", .src =
    \\func opaque_reduce_i8x16 2 i64 v2i64
    \\vector_abi
    \\vector_shape v1 i8x16
    \\e:
    \\  v2 = reduce_all_sign.v2i64 v1
    \\  store.v2i64 v0 0 v1
    \\  ret v2
    },
    .{ .name = "opaque_reduce_i16x8", .src =
    \\func opaque_reduce_i16x8 2 i64 v2i64
    \\vector_abi
    \\vector_shape v1 i16x8
    \\e:
    \\  v2 = reduce_all_sign.v2i64 v1
    \\  store.v2i64 v0 0 v1
    \\  ret v2
    },
    .{ .name = "opaque_local_pair", .src =
    \\func opaque_local_pair 2 i64 i64 -> i64 i64
    \\vector_abi
    \\vector_shape v2 i8x8
    \\vector_shape v3 i8x8
    \\e:
    \\  v2 = load.v2i64 v0 0
    \\  v3 = call.v2i64 @opaque_flip_d v2
    \\  v4 = reduce_all_sign.v2i64 v3
    \\  ret2 v4 v1
    },
    .{ .name = "opaque_local_big", .src =
    \\func opaque_local_big 3 i64 i64 i64 sret
    \\vector_abi
    \\vector_shape v3 i8x16
    \\vector_shape v4 i8x16
    \\e:
    \\  v3 = load.v2i64 v1 0
    \\  v4 = call.v2i64 @opaque_flip_q v3
    \\  store.v2i64 v0 0 v4
    \\  store v0 16 v2
    \\  v5 = reduce_all_sign.v2i64 v4
    \\  store v0 24 v5
    \\  ret v0
    },
    .{ .name = "opaque_local_pair_ind", .src =
    \\func opaque_local_pair_ind 3 i64 i64 i64 -> i64 i64
    \\vector_abi
    \\vector_shape v3 i8x8
    \\vector_shape v4 i8x8
    \\e:
    \\  v3 = load.v2i64 v0 0
    \\  v4 = call.v2i64 *v2 v3
    \\  v5 = reduce_all_sign.v2i64 v4
    \\  ret2 v5 v1
    },
    .{ .name = "opaque_local_big_ind", .src =
    \\func opaque_local_big_ind 4 i64 i64 i64 i64 sret
    \\vector_abi
    \\vector_shape v4 i8x16
    \\vector_shape v5 i8x16
    \\e:
    \\  v4 = load.v2i64 v1 0
    \\  v5 = call.v2i64 *v3 v4
    \\  store.v2i64 v0 0 v5
    \\  store v0 16 v2
    \\  v6 = reduce_all_sign.v2i64 v5
    \\  store v0 24 v6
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
    m.debug = .{ .name = "gen.zig", .comp_dir = "/zjit" };
    for (funcs) |fd| {
        var f = try ir.parse(gpa, fd.src);
        defer f.deinit();
        for (f.symbols.items) |*s| if (std.mem.eql(u8, s.name, "half")) {
            s.direct = true;
        };
        try m.addFunc(gpa, &f, try m.symbol(fd.name), fd.binding);
    }
    if (target.format == .macho and target.arch == .aarch64) for (vector_funcs) |fd| {
        var f = try ir.parse(gpa, fd.src);
        defer f.deinit();
        try m.addFunc(gpa, &f, try m.symbol(fd.name), .global);
    };
    const msg = try m.symbol("msg");
    try m.addData(msg, .local, .rodata, "hello from zjit\x00", 1, &.{});
    try m.addData(try m.symbol("table"), .local, .data, &.{ 1, 40, 3, 4 }, 4, &.{});
    // `ptrs[0]` = &msg, `ptrs[1]` = &answer + 0 (absolute relocations in read-only data).
    try m.addData(try m.symbol("ptrs"), .global, .relro, &@as([16]u8, @splat(0)), 8, &.{ .{ .at = 0, .sym = msg }, .{ .at = 8, .sym = try m.symbol("answer") } });
    try m.addBss(try m.symbol("counter"), .global, 8, 8);
    try m.addTls(try m.symbol("tls_counter"), .global, &.{ 40, 0, 0, 0, 0, 0, 0, 0 }, 8, &.{});
    const bytes = try m.write(gpa);
    defer gpa.free(bytes);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = args[1], .data = bytes });
}
