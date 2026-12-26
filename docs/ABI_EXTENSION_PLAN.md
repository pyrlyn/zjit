---
title: Additive ABI extensions for external Rust code generation
tags:
  - zjit
  - spec
---

# Additive ABI extensions for external Rust code generation

The current ZRust consumer can keep its existing scalar IR while requesting two
limited ABI extensions. Keep the existing public API, default behavior, text
syntax and C ABI compatible; unsupported new cases must refuse before emitting
code. Do not change the consumer pin or remove its fallbacks until independent
interop tests pass.

## Stage 1: Apple AArch64 narrow GP stack widths

`ir.ArgAbi` separates ABI width and extension from i64 virtual-register width.
`Func.param_abi` and `call.arg_abi` are optional fields defaulting to empty;
`abi.place` stays unchanged and `abi.placeWithArgAbi` is additive. One entry per
actual parameter (call `params()`, excluding indirect target), sret pointer
always default. Metadata can select 1/2/4 bytes signed or unsigned, natural
stack alignment and full i64 register normalization; incoming/outgoing stack
accesses must not read or overwrite adjacent arguments. The interpreter and
other code generators refuse this new behavior until supported. Legacy
callers must continue to compile and run without changing their IR or API.

Verify old parse/print/compile APIs and C ABI through existing tests; new
placement/validation tests on all hosts, and bidirectional Apple ARM64 native
JIT against independently compiled C-convention functions with odd-width and
mixed signedness boundary values, adjacent arguments, register spill stress,
sret/indirect target accounting. Then repeat ZRust's exact former packed-stack
fixtures and pinned Tokio subset using the verified dependency commit.

## Stage 2: typed vector call/return ABI (not implemented by Stage 1)

Current vector IR includes `v4i32`, `v2i64`, `v4f32`, `v2f64` for internal
calculation. Validation intentionally rejects vector parameters/results/call
operands, and the shared ABI classifies only scalar f32/f64 as FP. The
consumer's measured ARM64 NEON blockers include 64-bit `u8x8`/`u64x1`,
128-bit `u8x16`/`u16x8`/`u32x4`/`u64x2`, and wrapper types with vector layout.
Do not reinterpret a vector as GP words, treat it as a homogeneous scalar pair,
or globally relax validation before the target ABI can actually lower it.

Implement in independent steps:

1. Add an explicit opt-in vector ABI capability, preserving old scalar APIs
   and the validation contract of legacy inputs. Use existing 128-bit vector
   types first; classify them as the SIMD/FP register class separately from
   GP values, with exact 16-byte stack width/alignment. Handle vector single
   result, direct/indirect calls, distinct GP/sret and FP register counters;
   validate unsupported mixed/pair/aggregate ABI cases and targets.
2. Implement AArch64 q-register moves, incoming/outgoing stack arguments and
   spill stores/loads; use the target's correct SIMD register ABI (v0..v7)
   and preserve caller/callee-saved semantics. Avoid x86-64 SysV or Win64
   enablement until independently verified. Existing scalar paths remain the
   same. Test object linkage with a stock C/LLVM oracle both directions with
   register pressure, >8 vector args, mixed scalar GP/FP/vectors, and indirect
   calls, checking all lanes and high bits. Verify byte-level target code on
   non-ARM64 hosts and genuine Apple ARM64 runtime in hosted CI.
   Initial opt-in implementation in the separate vector branch uses the existing
   `Func.vector_abi` flag (text `vector_abi` on a top-level line) and does not
   change any existing `ir.Type` tags or the legacy scalar ABI functions.
   It supports Apple ARM64's single-result direct/indirect calls and signatures
   for the four existing 128-bit vector types. The independent Zig C-convention
   oracle covers all four existing types, full 128-bit result payloads,
   register pressure and a ninth vector after a spilled f32 with exact
   16-byte stack alignment and a separate GP argument. `test-objects` also
   links and runs a native Apple ARM64 Mach-O object against a C
   `vector_size(16)` oracle in both directions, including a real external
   relocation, ninth vector and values live across the call. Pair/aggregate and
   sret-vector combinations remain refused; other targets and engines also
   refuse the opt-in. These are standalone ZJIT capabilities, not yet ZRust
   integration or support for new lane representations.
3. Add 64-bit and remaining integer lane vector representations with exact
   lane widths and signedness, memory access, spills and object ABI. Preserve
   existing enum tag numbering/text names, do not require old callers to
   change signatures. Tests must distinguish D-register 64-bit vector
   payload from Q-register 128-bit payload (including one-lane vectors).
   Add scalarization/NEON lowering for the measured splat/eq/reduce_all/or/and
   independently, not by widening/truncating unsupported ABI calls.
4. Once each supported shape has independent stock parity, update the
   ZRust dependency and only enable that shape there. Keep exact current
   unsupported mixed cases on the fallback until proven. Re-run the pinned
   upstream reviewed tests and same Tokio workload before any coverage claim.

No change to the existing C public API is required in Stage 1; additions to
vector APIs must likewise remain backward compatible. The stages are separate
correctness gates, not a guarantee of complete Rust or SIMD support.
