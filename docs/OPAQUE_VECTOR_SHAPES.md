---
title: Additive opaque SIMD transport (Apple ARM64)
tags:
  - zjit
  - spec
---

# Additive opaque SIMD transport (Apple ARM64)

ZRust's real Apple ARM64 diagnostic inventory after integrating the existing
four Q-vector types still includes u8x8, u64x1, u8x16, u16x8 and
signed byte/mask counterparts. The existing v4i32/v2i64/v4f32/v2f64
calling convention cannot express these shapes. The transport-only implementation adds the four byte/half/one-lane forms
through optional metadata, leaving existing public enum/union cases and
calling conventions unchanged. It does not claim SIMD arithmetic support.
The Apple ARM64 lowerer alone accepts this opt-in; other lowerers and
engines refuse it. The standalone ZRust integration is not yet implemented.

## Compatibility fence

Do not add cases to the public exhaustive `ir.Type` or `ir.Op` enums/unions:
downstream Zig clients may exhaustively switch on them. Retain their existing
meaning and tags. Introduce an opt-in shape side table indexed by VReg
(default empty), and optional single function result shape (default null);
empty metadata means exactly the existing IR and object format. Proposed
`VectorShape` records lane kind (integer bits, no sign arithmetic in this
stage), lane width and count; checked payload width must be 8 or 16 bytes.
Start with D: 8x8 and 64x1; Q: 8x16 and 16x8. Both signed and unsigned
integer transport use the same bits; lane semantics later require explicit
operations. Existing four typed vectors remain on the old path.

Use an existing FP/vector register carrier, e.g. v2i64, with explicit
shape metadata. It is not a pair of GP words. The carrier must not silently
permit its old arithmetic, conversions, lane extraction, reinterpretation
or full-width memory operations on opaque shapes. Initially allow only
direct same-shape copies, exact-size memory reads and writes, signatures,
single-result returns and typed direct/indirect calls. Reject mixed shape
copies, pair/sret-vector cases, unsupported instructions, and shaped block
parameters until their edge lowering is proven. Check every def/use, and
reject shape metadata on non-carrier VRegs, out-of-range ids and duplicate
definitions. Text format needs explicit top-level directives with duplicate
and bounds checks; an old program reprints and recompiles identically. Implemented text directives: `vector_shape vN i8x8`, etc., and
`vector_return i8x8`; require `vector_abi` opt-in. Shape bindings are
VReg-indexed with absent trailing entries null; the parser rejects duplicate
or out-of-range bindings. The initial validator rejects shaped CFG edges,
legacy lane operations and shape-changing copies. The lowerBlockParams,
profiling clone, tiered engine, interpreter, optional LLVM and non-Apple
native lowerers explicitly refuse the new metadata before emission.
The Apple lowerer validates metadata before any code is emitted. Focused
ABI/IR tests passed 28/28; the initial metadata-only refusal gate passed
5/5 before Apple transport activation.

## ABI proof

Apple AArch64 uses v0..v7 for D and Q vectors, separate from x0..x7.
A D vector is not a scalar integer even when lane count equals one.
The stock Clang C fixture `tests/objects/vector_shapes_oracle.c` demonstrates
u64x1 and u8x8 in d0/v0 and the Q forms in v0. With eight preceding scalar
FP arguments, then f32, D, Q, f32, stack offsets are 0,8,16,32 respectively;
the caller stores exactly 4,8,16,4 bytes. The callee loads d0 at sp+8 and
q2 at sp+16. Reproduce without project code:

```sh
clang -target arm64-apple-macos -O2 -S tests/objects/vector_shapes_oracle.c -o -
```

The additive `abi.placeAppleVectorShapes` is now implemented separately from
`abi.placeAarch64Vector`; legacy callers retain the original layout. Its
optional per-argument shapes require the v2i64 carrier, reject conflicting
narrow integer metadata and malformed lengths before mutating outputs.
Focused `zig test src/core/abi.zig` passed 26/26, including legacy IR tests. Exact D ABI boundary load/store
uses .d (8 bytes); Q uses .q (16 bytes). Internal FP register moves and
private Q spill slots may preserve extra bits, but no D result/store/stack
argument may externally read or write the high half. Audit incoming/outgoing
parameters, typed-call stack sizing, explicit memory ops, all call results
and returns, live-across-call preservation, stack frame alignment, and
instruction-size accounting. No new non-Apple target enablement.

## Local transport acceptance before dependency update

- Pure placement and metadata validation on all CI targets (hosted exact-head
  full verification pending); old API parse,
  dump, object, C ABI, JIT and optional LLVM regression.
- Apple ARM64 runtime test with independent C calling convention: each of the
  four shapes, direct/indirect both directions, full bits including high
  lane bytes, distinct GP/FP register pressure and adjacent spilled
  f32/D/Q/f32 arguments. Check real Mach-O relocation and linked execution,
  not only JIT using its own calling convention.
- Stress forced internal spills and values live across calls. Confirm D
  external memory writes preserve adjacent sentinel bytes, Q preserves
  all 16 bytes, and negative unsupported types/operations refuse.
- Local Apple runtime 10/10 (including all four D/Q shapes in default and
  forced-spill allocation, sentinel exact-size memory roundtrip and direct/
  indirect calls with a live value across them); object test 16/16 including
  the native linked executable. Separate Apple Clang -O2 -Wall -Wextra
  -Werror C compile and C++ link against the generated Mach-O succeeded,
  executable printed `ok 45 1`. All four shapes C↔native; spilled
  f32/D/Q/f32 with separate GP out pointer and sentinel byte parity both
  incoming and outgoing.
- Only after hosted full verification update exact ZRust dependency; validate stock Rust NEON
  signatures and same Tokio workload. Keep fallback for unsupported cases.
- SIMD splat, eq/or/and and reduction are independent subsequent semantic
  stages. Opaque transport is not arithmetic support; preserve fallback.

## Separate operation stage: integer splat and bitwise (Apple ARM64)

The new operation subset uses existing IR `splat.v2i64` and
`and/or/xor.v2i64` only when explicit opaque shape metadata is present.
No new public enum/union tags, default field, method signatures, or
legacy textual op semantics changed. A shaped splat takes an i64 raw
lane payload and broadcasts its low 8/16/64 bits into the exact
declared shape. For i64x1 use FMOV D,X; for byte/half vectors use
the correct DUP D/Q encoding. Full-width bitwise operations require
both operands and destination to have the identical shape (signedness
is irrelevant to raw bits). D instructions operate on 8 bytes and Q
on 16 bytes. Reject mixed shapes, unshaped-carrier mixing, all other
shaped lane operations, shaped edges, and unsupported providers
exactly as before. This is not general SIMD arithmetic support.

The independent stock Apple assembler emitted 10 checked words for
D8/Q8/Q16 duplication, D1 move and D/Q AND/OR/XOR. Runtime fixtures
check each result individually, in every shape with both default and
forced-spill allocation, using 8 boundary inputs (all zero, one, sign
bits, max narrow/full words and mixed bits) and deterministic random
payloads. Adjacent D bytes are untouched. Local focused test-core
13/13; test-objects 16/16 including the actual native Apple Mach-O
object executable. Independent Apple Clang -O2 -Wall -Wextra -Werror
C plus C++ link of the generated object ran `ok 45 1`; every shape and
operation intermediate was compared to stock C and adjacent sentinel
bytes. Old transport tests and unsupported controls remain.
Hosted exact-head full regression required before a ZRust pin.

ZRust measured splat120, or50, and8, xor1 refusal occurrences in the
same pinned Tokio workload. These are candidate operations, not
a predicted coverage improvement: actual consumer selection and
measurements are a separate task. Equality, reduction, lane bitmask,
shuffles, casts and ordinary SIMD arithmetic are not enabled here.

## Separate operation stage: exact integer equality mask (Apple ARM64)

A new opt-in form, previously rejected by validation, uses existing
`fcmp.v2i64 eq` with explicit identical opaque shapes on both operands
and destination. It yields the declared vector result (true lane =
all bits one, false lane = zero), not scalar 0/1. No public Type, Op,
TArith or FCond tag, struct field, function signature or old textual
form changes. Scalar f32/f64 comparisons and their unordered/NaN
semantics remain unchanged. Only `eq` on the four exact opaque integer
shapes is accepted; no arbitrary predicate, mixed shapes, implicit
carrier shape, float vector, or other targets/providers. The result
is allocated in the FP/vector class, including under forced spills,
and still uses exact 8/16-byte memory/ABI boundaries.

The independent Apple assembler produced four verified CMEQ encodings
for D8, Q8, Q16 and D1 (scalar D comparison). Tests compare each
lane's full mask, flipping a single high bit across every lane as
well as all-equal/all-different cases; default and forced-spill
allocation, raw payload comparisons, live masks reused by bitwise
ops and adjacent D sentinels. Focused local test-core 16/16;
test-objects 16/16 including native Mach-O runtime; separate Apple
Clang -O2 -Wall -Wextra -Werror C compile and C++ link against that
object ran `ok 45 1` with the independent C lane oracle.
Hosted exact-head full regression required before consumer pin.

ZRust measured 105 `simd_eq` occurrences, many with other blockers.
This is not a guaranteed coverage increase. Reduction is separate:
Rust's LLVM implementation reads each lane's sign bit, not whether
the entire lane equals all ones, so `reduce_all` needs its own exact
mask-reduction semantics, validation and independent oracle. Other
predicates, shuffle, bitmask and general arithmetic remain refused.

## Separate source checkpoint: reduce all lane sign bits (Apple ARM64)

Rust's SIMD mask interpretation checks the sign bit of each integer lane.
A true mask does not require every bit to be one. Introduce additive
`Op.extract.all_sign_bits: bool = false` (no new public union/enum tag;
legacy extract literals and behavior unchanged), printed/parsing as
`reduce_all_sign.v2i64 vA`. Requires explicit opaque shape on source,
canonical lane=0 and unshaped scalar i64 output (0/1). Other shapes,
targets, lane extraction on opaque values, and undefined mode
combinations remain refused. No `reduce_any`, bitmask, new shape
or arithmetic enablement.

Native implementation extracts the actual 64-bit low word, ANDs high
and low only for Q, masks repeated lane sign bits (8-bit:
0x8080808080808080, 16-bit: 0x8000800080008000, 64-bit:
0x8000000000000000), then compares the masked word to that mask.
D ignores its unused high half. Independent deterministic model
checked 2,000 random payload identities per shape against per-lane
sign-bit truth. Prepared tests include positive nonzero false, sign-bit
only true, noncanonical negatives, one false lane in every position, all
zero, exact memory and D sentinels, register and forced-spill modes,
and independent C object oracle with the same semantics. Clang
syntax-only test of the C fixture passed.
**Source-only checkpoint:** local Zig compilation/runtime and native
object execution not yet verified because Mac disk is near the 25 GiB
guard. Hosted exact full tests must pass before enabling this in ZRust;
no coverage claim. Existing scalar FP comparisons and legacy vector
lane extraction are unchanged.

## Separate source checkpoint: opaque locals with scalar pair/indirect results

The retained pinned ZRust Tokio SIMD-ops baseline recorded 48 blanket
"combining opaque vector transport with an indirect or pair function
result" refusals in eight units, four solely due to that reason (two
Tokio units, mockall_derive cgu02 and proptest cgu07). This is measured
evidence of a candidate, not measured after this change.

(Vector arguments are allowed since; see the last section.) Do not enable vector arguments or vector returns across a pair/indirect
ABI boundary. Only an external scalar-only signature with an i64
indirect-result pointer or i64+i64 GP pair result may have opaque local
temporaries and ordinary single-result shaped calls. Mixed FP pair
results, actual vector parameter or result metadata, shaped calls
with sret or pair result, shaped CFG edges and unsupported providers
remain refused. No public API, parser syntax or lowering convention
changes: the existing Apple lowerer already places the hidden result
pointer in x8 and normal pair in x0/x1; this only admits the checked
composition. Shape metadata does not enter the external boundary.

Prepared independent Apple runtime and C object oracles:
- scalar pair from D8 loaded from memory, ordinary shaped call returning
  a different payload, sign-bit reduction plus original GP value live
  across it, with both register and forced-spill allocation;
- scalar-only 32-byte indirect result receives a transformed Q8 and
  independent scalars, x8 pointer and GP tail live across shaped call;
- actual C caller with both direct and indirect shaped calls inside
  scalar-result generated functions; every position's high-bit mismatch,
  full payload, reduction and untouched tail compared;
- explicit negative vector parameter/return boundary, shaped sret/pair
  call and mixed FP pair, old API regressions preserved.

**Source-only checkpoint:** independent Apple Clang C syntax-only test
passed with warnings as errors; local Zig/native runtime and object
link not executed because disk is below 25 GiB guard. Full hosted
legacy tests, native runtime and real C object linkage required before
consumer pin. No coverage gain claimed before matched Tokio measurement.

## D shapes of 16- and 32-bit lanes: i16x4 and i32x2

`VectorShape` gains `i16x4` and `i32x2`, the 64-bit NEON types `uint16x4_t` and
`int32x2_t` / `uint32x2_t`. rustc passes them directly to the Rust ABI
functions of `core::arch` (zmij, which rust-analyzer formats floats with,
calls such functions), and Apple ARM64 passes them in a D register as it does
`i8x8`. They allow everything the other shapes allow: transport, splat
(`dup v.4h` / `dup v.2s`), bitwise operations, equality (`cmeq v.4h` /
`cmeq v.2s`) and the sign-bit reduction. The stock Apple assembler gives the
encoding words that the compiler tests check. Every runtime fixture above
runs both shapes too, in register and spill modes.

Adding cases to the public `VectorShape` enum breaks a downstream exhaustive
switch on it. ZRust, its only consumer, has none.

## Vector arguments beside an indirect or pair result

With `vector_abi`, a function or a call may take vector arguments, shaped or
not, and return its result through `sret` or as a pair. The verifier used to
refuse this; the Apple ARM64 lowerer already placed it. The result address
goes to x8 and a pair comes back in x0/x1 (or the FP registers of its
classes), so neither takes an argument register or moves a stack argument.
rustc passes `core::arch` vectors this way throughout memchr and
aho-corasick, which regex and ripgrep search with.

The halves of the pair may be `i64`, `f32` or `f64`, in any mix: rustc
returns a Rust pair such as `(u64, f64)` in x0 and d0.

Still refused: a vector in the result of such a function or call, a shaped
argument of a TLS call, shaped CFG edges and every target except Apple ARM64.

The runtime test passes nine vectors of every shape and the unshaped `v2i64`,
with an `f32` before the ninth on the stack, in both directions against the
C calling convention of the Zig compiler, through direct and indirect calls,
in register and spill modes. A second one returns a pair with a float beside
two vectors of every shape; C has no such mixed result, so the generated code
calls itself there, and a pair of two `f64` is checked as a C struct.
