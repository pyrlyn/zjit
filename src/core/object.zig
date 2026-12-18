//! Relocatable object files (ELF64 and Mach-O 64) from compiled functions and data, for an
//! ahead-of-time code generator that hands the result to a system linker.
//!
//! A `Module` holds named symbols, code (one `CodeBuffer` worth of bytes per function, with
//! its `code_buffer.Reloc`s) and data sections (`.rodata`, `.data.rel.ro`, `.data`, `.bss`)
//! with 64-bit absolute relocations. `write` serializes it for one `Target`:
//! - ELF: `ET_REL` with `.text`, `.rodata`, `.data.rel.ro`, `.data`, `.bss`, their `.rela.*`
//!   sections (explicit addends), `.symtab` (locals first), `.strtab`, `.shstrtab` and an empty
//!   `.note.GNU-stack` (non-executable stack). x86-64 and AArch64.
//! - Mach-O: `MH_OBJECT` with one `LC_SEGMENT_64` (`__TEXT,__text`, `__TEXT,__const`,
//!   `__DATA,__const`, `__DATA,__data`, `__DATA,__bss`), `LC_BUILD_VERSION` (macOS),
//!   `LC_SYMTAB` and `LC_DYSYMTAB`. Names get the leading `_` of the C ABI; addends are
//!   implicit (stored in the patched field). arm64 and x86-64.
//! Symbol references from code: calls (`*_call26` / `x86_branch32`), addresses through the GOT
//! (`*_got_*`) or PC-relative for `direct` symbols.
//! Unwind tables (`addFunc`): every compiled function gets one, ELF an `.eh_frame` FDE (DWARF
//! call frame instructions), Mach-O a `__LD,__compact_unwind` entry; a function with a
//! personality also gets an LSDA (`.gcc_except_table` / `__TEXT,__gcc_except_tab`) with its
//! call sites and landing pads (`core/unwind.zig`). These sections are written only when
//! they have contents.
//! DWARF 4 line tables (`addFunc` of functions with `ir.Loc`s): one compile unit per object in
//! `.debug_info` / `.debug_abbrev` (`__DWARF,__debug_*` on Mach-O) with `.debug_line` (one
//! sequence per function) and `.debug_ranges` (the functions' address ranges).
//! Initializers (`addData` into `.init_array`): ELF `.init_array` (`SHT_INIT_ARRAY`), Mach-O
//! `__DATA,__mod_init_func` (`S_MOD_INIT_FUNC_POINTERS`), written only when they have contents.
const std = @import("std");
const opts = @import("pyrlyn_jit_options");
const ir = @import("ir.zig");
const cbuf = @import("code_buffer.zig");
const unwind = @import("unwind.zig");
const Reloc = cbuf.Reloc;
const RelocKind = cbuf.RelocKind;

pub const Format = enum { elf, macho };
pub const Arch = enum { x86_64, aarch64 };

/// Minimum macOS version in `LC_BUILD_VERSION` (`xxxx.yy.zz` nibbles: 11.0.0).
pub const default_macos_min: u32 = 11 << 16;

pub const Target = struct {
    format: Format,
    arch: Arch,
    macos_min: u32 = default_macos_min,

    pub fn host() Target {
        const builtin = @import("builtin");
        return .{
            .format = if (builtin.os.tag.isDarwin()) .macho else .elf,
            .arch = switch (builtin.cpu.arch) {
                .aarch64 => .aarch64,
                else => .x86_64,
            },
        };
    }
};

pub const SectionKind = enum(u8) {
    text,
    rodata,
    /// Read-only after relocation (constant data holding addresses).
    relro,
    data,
    bss,
    /// LSDAs (`addFunc`).
    except_table,
    /// ELF unwind tables (`addFunc`).
    eh_frame,
    /// Mach-O compact unwind entries (`addFunc`).
    compact_unwind,
    /// DWARF (`write`, from the source positions of `addFunc`): not loaded.
    debug_abbrev,
    debug_info,
    debug_line,
    debug_ranges,
    /// Initial values of thread-local variables (`addTls`): ELF `.tdata`, Mach-O
    /// `__DATA,__thread_data`.
    tdata,
    /// Mach-O TLV descriptors (`__DATA,__thread_vars`), the symbols of thread-local variables.
    tvars,
    /// Pointers to functions the loader calls before `main` (`addData`: 8-byte entries, each with an address
    /// relocation): ELF `.init_array`, Mach-O `__DATA,__mod_init_func`. Linkers keep these sections whole.
    init_array,
};
const num_sections: u32 = @typeInfo(SectionKind).@"enum".field_names.len;
/// The sections every object has (the others only with contents).
const num_base_sections: u32 = @backingInt(SectionKind.bss) + 1;

/// `weak`: a global definition another object may override or duplicate (ELF `STB_WEAK`,
/// Mach-O `N_WEAK_DEF`), for `linkonce`/`weak` items of compilers.
pub const Binding = enum { local, global, weak };

pub const Symbol = struct {
    name: []const u8,
    binding: Binding = .global,
    /// Not exported from the linked image (ELF `STV_HIDDEN`, Mach-O private extern).
    hidden: bool = false,
    /// Defined in `section` at `offset` (`size` bytes); undefined (imported) when null.
    section: ?SectionKind = null,
    offset: u64 = 0,
    size: u64 = 0,
};

/// A 64-bit absolute address of `sym` + `addend` stored at `at` of a data section.
pub const DataReloc = struct { at: u64, sym: u32, addend: i64 = 0 };

const SecReloc = struct { at: u64, kind: RelocKind, sym: u32, addend: i64 };

pub const Error = std.mem.Allocator.Error || error{ DuplicateSymbol, BadRelocation, UnsupportedRelocation, ObjectTooLarge, UnsupportedFrame };

/// Alignment of each function in `.text` and the default for data.
pub const code_align = 16;
/// Largest section alignment accepted (log2 must fit Mach-O's `align` field).
pub const max_align = 1 << 12;

/// DWARF compile unit attributes: `DW_AT_name`, `DW_AT_comp_dir` (relative file names are
/// relative to it) and `DW_AT_language` (`dwarf.lang_*`).
pub const Debug = struct {
    name: []const u8 = "zjit",
    comp_dir: []const u8 = "",
    language: u16 = dwarf.lang_c99,
};
const LineFunc = struct { sym: u32, size: u32, first: u32, len: u32 };

pub const Module = struct {
    gpa: std.mem.Allocator,
    target: Target,
    symbols: std.ArrayList(Symbol) = .empty,
    by_name: std.StringHashMapUnmanaged(u32) = .empty,
    bytes: [num_sections]std.ArrayList(u8) = @splat(.empty),
    relocs: [num_sections]std.ArrayList(SecReloc) = @splat(.empty),
    bss_size: u64 = 0,
    aligns: [num_sections]u32 = @splat(1),
    names: std.ArrayList(u8) = .empty,
    /// `.eh_frame` CIE offsets by personality symbol (`no_personality`: none).
    cies: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    /// `DW.ref.<personality>` symbols (ELF: the personality pointer of a CIE).
    dwrefs: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    nlsda: u32 = 0,
    /// DWARF compile unit attributes (when some function has source positions).
    debug: Debug = .{},
    /// Source files of the line tables (`files_by_name`: their indices), and per function its
    /// rows (`line_rows[first..][0..len]`, files as module indices).
    files: std.ArrayList([]const u8) = .empty,
    files_by_name: std.StringHashMapUnmanaged(u32) = .empty,
    line_funcs: std.ArrayList(LineFunc) = .empty,
    line_rows: std.ArrayList(unwind.Line) = .empty,

    pub fn init(gpa: std.mem.Allocator, target: Target) Module {
        return .{ .gpa = gpa, .target = target };
    }
    pub fn deinit(m: *Module) void {
        for (m.symbols.items) |s| m.gpa.free(s.name);
        m.symbols.deinit(m.gpa);
        m.by_name.deinit(m.gpa);
        for (&m.bytes) |*b| b.deinit(m.gpa);
        for (&m.relocs) |*r| r.deinit(m.gpa);
        m.names.deinit(m.gpa);
        m.cies.deinit(m.gpa);
        m.dwrefs.deinit(m.gpa);
        for (m.files.items) |n| m.gpa.free(n);
        m.files.deinit(m.gpa);
        m.files_by_name.deinit(m.gpa);
        m.line_funcs.deinit(m.gpa);
        m.line_rows.deinit(m.gpa);
        m.* = undefined;
    }

    /// Index of the symbol `name`, created undefined (global) on first use.
    pub fn symbol(m: *Module, name: []const u8) Error!u32 {
        if (m.by_name.get(name)) |i| return i;
        const own = try m.gpa.dupe(u8, name);
        errdefer m.gpa.free(own);
        const i: u32 = @intCast(m.symbols.items.len);
        try m.symbols.append(m.gpa, .{ .name = own });
        errdefer _ = m.symbols.pop();
        try m.by_name.put(m.gpa, own, i);
        return i;
    }

    fn define(m: *Module, sym: u32, binding: Binding, kind: SectionKind, al: u32) Error!u64 {
        const s = &m.symbols.items[sym];
        if (s.section != null) return error.DuplicateSymbol;
        if (al == 0 or al > max_align or !std.math.isPowerOfTwo(al)) return error.BadRelocation;
        m.aligns[@backingInt(kind)] = @max(m.aligns[@backingInt(kind)], al);
        const at: u64 = if (kind == .bss) std.mem.alignForward(u64, m.bss_size, al) else blk: {
            const b = &m.bytes[@backingInt(kind)];
            const pad = std.mem.alignForward(usize, b.items.len, al) - b.items.len;
            // Code is padded with traps, data with zeros.
            const fill: u8 = if (kind == .text and m.target.arch == .x86_64) 0xCC else 0;
            try b.appendNTimes(m.gpa, fill, pad);
            break :blk b.items.len;
        };
        s.binding = binding;
        s.section = kind;
        s.offset = at;
        return at;
    }

    /// Defines `sym` as a function: `code` with relocations `relocs`, whose `sym` fields index
    /// `syms` (for `ir.Func.symbols`: the module symbol of each function symbol).
    pub fn addCode(m: *Module, sym: u32, binding: Binding, code: []const u8, relocs: []const Reloc, syms: []const u32) Error!void {
        for (relocs) |r| {
            // (`r.at + width` could wrap.)
            if (r.sym >= syms.len or syms[r.sym] >= m.symbols.items.len or r.at > code.len or code.len - r.at < relocWidth(r.kind)) return error.BadRelocation;
            if (!kindFits(r.kind, m.target)) return error.UnsupportedRelocation;
            // The `call` field this relocation also covers (below) must be part of the code.
            if (r.kind == .x86_tlsgd_pcrel32 and code.len - r.at < tlsgd_call_field + relocWidth(.x86_branch32)) return error.BadRelocation;
        }
        const at = try m.define(sym, binding, .text, code_align);
        try m.bytes[@backingInt(SectionKind.text)].appendSlice(m.gpa, code);
        m.symbols.items[sym].size = code.len;
        for (relocs) |r| {
            try m.relocs[@backingInt(SectionKind.text)].append(m.gpa, .{ .at = at + r.at, .kind = r.kind, .sym = syms[r.sym], .addend = r.addend });
            // The general dynamic sequence ends in `call __tls_get_addr@PLT`.
            if (r.kind == .x86_tlsgd_pcrel32) {
                const get = try m.symbol("__tls_get_addr");
                try m.relocs[@backingInt(SectionKind.text)].append(m.gpa, .{ .at = at + r.at + tlsgd_call_field, .kind = .x86_branch32, .sym = get, .addend = r.addend });
            }
        }
    }

    /// Defines `sym` as data in `kind` (not `.text` / `.bss`) with 64-bit address relocations.
    pub fn addData(m: *Module, sym: u32, binding: Binding, kind: SectionKind, bytes: []const u8, al: u32, relocs: []const DataReloc) Error!void {
        std.debug.assert(kind != .text and kind != .bss);
        for (relocs) |r| if (r.sym >= m.symbols.items.len or r.at > bytes.len or bytes.len - r.at < 8) return error.BadRelocation;
        const at = try m.define(sym, binding, kind, al);
        try m.bytes[@backingInt(kind)].appendSlice(m.gpa, bytes);
        m.symbols.items[sym].size = bytes.len;
        for (relocs) |r| {
            try m.relocs[@backingInt(kind)].append(m.gpa, .{ .at = at + r.at, .kind = .abs64, .sym = r.sym, .addend = r.addend });
        }
    }

    /// Mach-O: the suffix of the symbol of a thread-local variable's initial value, and the
    /// size of its TLV descriptor (thunk, key, offset: `__tlv_bootstrap`, 0, the value).
    const tlv_init_suffix = "$tlv$init";
    const tlv_descriptor = 24;
    const tlv_init_at = 16;

    /// Defines `sym` as a thread-local variable whose every thread starts with `bytes`
    /// (aligned to `al`, with 64-bit address relocations), read by `ir` `tlsaddr`. ELF: an
    /// `STT_TLS` symbol in `.tdata`; Mach-O: a TLV descriptor in `__thread_vars` whose value is
    /// the local `<sym>$tlv$init` in `__thread_data`.
    pub fn addTls(m: *Module, sym: u32, binding: Binding, bytes: []const u8, al: u32, relocs: []const DataReloc) Error!void {
        switch (m.target.format) {
            .elf => try m.addData(sym, binding, .tdata, bytes, al, relocs),
            .macho => {
                if (m.symbols.items[sym].section != null) return error.DuplicateSymbol;
                const name = try std.mem.concat(m.gpa, u8, &.{ m.symbols.items[sym].name, tlv_init_suffix });
                defer m.gpa.free(name);
                const value = try m.symbol(name);
                try m.addData(value, .local, .tdata, bytes, al, relocs);
                const zero: [tlv_descriptor]u8 = @splat(0);
                // `__tlv_bootstrap` (the writer adds the C prefix).
                const bootstrap = try m.symbol("_tlv_bootstrap");
                try m.addData(sym, binding, .tvars, &zero, 8, &.{ .{ .at = 0, .sym = bootstrap }, .{ .at = tlv_init_at, .sym = value } });
            },
        }
    }

    /// Key of `cies` for functions without a personality.
    const no_personality = std.math.maxInt(u32);
    /// `.eh_frame` and LSDA pointers: 4-byte PC-relative (`DW_EH_PE_pcrel | sdata4`).
    const eh_ptr = unwind.eh_pe.pcrel | unwind.eh_pe.sdata4;
    const eh_frame_align = 8;
    const lsda_align = 4;
    const compact_entry = 32;

    /// Unwind table entries of function `sym` (`size` bytes of code, `info` from the
    /// compiler) with the personality symbol `personality` (and then an LSDA), or none.
    pub fn addUnwind(m: *Module, sym: u32, size: u32, info: *const unwind.Info, personality: ?u32) Error!void {
        const arch: unwind.Arch = if (m.target.arch == .x86_64) .x86_64 else .aarch64;
        var lsda: ?u32 = null;
        if (personality != null) {
            var bytes: std.ArrayList(u8) = .empty;
            defer bytes.deinit(m.gpa);
            try unwind.writeLsda(info.calls.items, m.gpa, &bytes);
            var name_buf: [32]u8 = undefined;
            const name = std.fmt.bufPrint(&name_buf, "zjit.lsda.{d}", .{m.nlsda}) catch unreachable;
            m.nlsda += 1;
            const s = try m.symbol(name);
            try m.addData(s, .local, .except_table, bytes.items, lsda_align, &.{});
            lsda = s;
        }
        switch (m.target.format) {
            .macho => {
                const enc = try unwind.compactEncoding(arch, info.frame);
                const k = @backingInt(SectionKind.compact_unwind);
                m.aligns[k] = @max(m.aligns[k], eh_frame_align);
                const b = &m.bytes[k];
                const at = b.items.len;
                try b.appendNTimes(m.gpa, 0, compact_entry);
                std.mem.writeInt(u32, b.items[at + 8 ..][0..4], size, .little);
                std.mem.writeInt(u32, b.items[at + 12 ..][0..4], enc | if (lsda != null) unwind.compact.has_lsda else 0, .little);
                const rs = &m.relocs[k];
                try rs.append(m.gpa, .{ .at = at, .kind = .abs64, .sym = sym, .addend = 0 });
                if (personality) |p| try rs.append(m.gpa, .{ .at = at + 16, .kind = .abs64, .sym = p, .addend = 0 });
                if (lsda) |l| try rs.append(m.gpa, .{ .at = at + 24, .kind = .abs64, .sym = l, .addend = 0 });
            },
            .elf => {
                const cie_at = try m.cie(arch, personality);
                const k = @backingInt(SectionKind.eh_frame);
                const b = &m.bytes[k];
                const rs = &m.relocs[k];
                const at = b.items.len;
                try put(b, m.gpa, u32, 0); // length
                try put(b, m.gpa, u32, @intCast(b.items.len - cie_at));
                try rs.append(m.gpa, .{ .at = b.items.len, .kind = .pcrel32, .sym = sym, .addend = 0 });
                try put(b, m.gpa, u32, 0); // pc_begin
                try put(b, m.gpa, u32, size);
                try unwind.uleb(m.gpa, b, if (lsda != null) 4 else 0);
                if (lsda) |l| {
                    try rs.append(m.gpa, .{ .at = b.items.len, .kind = .pcrel32, .sym = l, .addend = 0 });
                    try put(b, m.gpa, u32, 0);
                }
                try unwind.frameInstructions(arch, info.frame, m.gpa, b);
                try m.endEhRecord(at);
            },
        }
    }

    /// Pads the `.eh_frame` record at `at` with `DW_CFA_nop`s and writes its length.
    fn endEhRecord(m: *Module, at: usize) Error!void {
        const b = &m.bytes[@backingInt(SectionKind.eh_frame)];
        try padTo(b, m.gpa, eh_frame_align);
        std.mem.writeInt(u32, b.items[at..][0..4], @intCast(b.items.len - at - 4), .little);
    }

    /// Offset of the CIE for `personality` (written on first use).
    fn cie(m: *Module, arch: unwind.Arch, personality: ?u32) Error!u32 {
        const key = personality orelse no_personality;
        if (m.cies.get(key)) |o| return o;
        const k = @backingInt(SectionKind.eh_frame);
        m.aligns[k] = @max(m.aligns[k], eh_frame_align);
        // The personality pointer goes through a hidden data word (the image's copy of its
        // address), so that `.eh_frame` needs no absolute relocation.
        const ref: ?u32 = if (personality) |p| try m.dwref(p) else null;
        const b = &m.bytes[k];
        const at: u32 = @intCast(b.items.len);
        try put(b, m.gpa, u32, 0); // length
        try put(b, m.gpa, u32, 0); // CIE id
        try b.append(m.gpa, 1); // version
        try b.appendSlice(m.gpa, if (ref != null) "zPLR\x00" else "zR\x00");
        try unwind.uleb(m.gpa, b, unwind.code_align);
        try unwind.sleb(m.gpa, b, unwind.data_align);
        try unwind.uleb(m.gpa, b, unwind.raRegister(arch));
        if (ref) |r| {
            try unwind.uleb(m.gpa, b, 1 + 4 + 1 + 1);
            try b.append(m.gpa, unwind.eh_pe.indirect | eh_ptr);
            try m.relocs[k].append(m.gpa, .{ .at = b.items.len, .kind = .pcrel32, .sym = r, .addend = 0 });
            try put(b, m.gpa, u32, 0);
            try b.append(m.gpa, eh_ptr); // LSDA pointers
        } else try unwind.uleb(m.gpa, b, 1);
        try b.append(m.gpa, eh_ptr); // FDE pointers
        try unwind.initialInstructions(arch, m.gpa, b);
        try m.endEhRecord(at);
        try m.cies.put(m.gpa, key, at);
        return at;
    }

    /// The `DW.ref.<name>` word holding the address of `p` (weak and hidden: one per image).
    fn dwref(m: *Module, p: u32) Error!u32 {
        if (m.dwrefs.get(p)) |s| return s;
        var name: std.ArrayList(u8) = .empty;
        defer name.deinit(m.gpa);
        try name.appendSlice(m.gpa, "DW.ref.");
        try name.appendSlice(m.gpa, m.symbols.items[p].name);
        const s = try m.symbol(name.items);
        const zero: [8]u8 = @splat(0);
        try m.addData(s, .weak, .relro, &zero, 8, &.{.{ .at = 0, .sym = p }});
        m.hide(s);
        try m.dwrefs.put(m.gpa, p, s);
        return s;
    }

    /// Defines `sym` as `size` zero bytes in `.bss`.
    pub fn addBss(m: *Module, sym: u32, binding: Binding, size: u64, al: u32) Error!void {
        const at = try m.define(sym, binding, .bss, al);
        m.symbols.items[sym].size = size;
        m.bss_size = at + size;
    }

    /// Compiles `f` for the module's architecture and defines `sym` as it. Function symbols
    /// (`ir.Func.symbols`) become module symbols by name; calls must name a symbol (an absolute
    /// address means nothing in an object file).
    pub fn addFunc(m: *Module, gpa: std.mem.Allocator, f: *const ir.Func, sym: u32, binding: Binding) !void {
        for (f.blocks.items) |b| for (b.ops.items) |o| switch (o) {
            .call => |c| if (c.sym == ir.no_sym and !c.indirect) return error.AbsoluteCall,
            else => {},
        };
        if (f.hasPads()) try f.checkPads(gpa);
        var cb = cbuf.CodeBuffer.init(gpa);
        defer cb.deinit();
        var info: unwind.Info = .{};
        defer info.deinit(gpa);
        switch (m.target.arch) {
            .x86_64 => if (comptime opts.x86_64) {
                // The x86-64 Compiler follows the host's calling convention family.
                if (comptime @import("builtin").os.tag == .windows) return error.UnsupportedTarget;
                _ = try @import("../x86_64/compiler.zig").compile(gpa, f, &cb, .{ .unwind = &info, .macho = m.target.format == .macho });
            } else return error.UnsupportedTarget,
            .aarch64 => if (comptime opts.aarch64) {
                // Apple's AAPCS64 variant for Mach-O (`abi.Conv.apple_arm64`), whose compact
                // unwind encoding needs the canonical register pairs.
                const apple = m.target.format == .macho;
                _ = try @import("../aarch64/compiler.zig").compile(gpa, f, &cb, .{ .apple = apple, .unwind = &info, .canonical_pairs = apple });
            } else return error.UnsupportedTarget,
        }
        const syms = try gpa.alloc(u32, f.symbols.items.len);
        defer gpa.free(syms);
        for (f.symbols.items, syms) |s, *o| o.* = try m.symbol(s.name);
        try m.addCode(sym, binding, cb.code(), cb.relocs.items, syms);
        const personality: ?u32 = if (f.personality != ir.no_sym) syms[f.personality] else null;
        try m.addUnwind(sym, @intCast(cb.code().len), &info, personality);
        if (info.lines.items.len != 0) {
            const first: u32 = @intCast(m.line_rows.items.len);
            // The module index of each file of the function, looked up by name at its first row rather than at every
            // one (a file no row names stays out of the module, as before).
            const file_of = try gpa.alloc(?u32, f.files.items.len);
            defer gpa.free(file_of);
            @memset(file_of, null);
            try m.line_rows.ensureUnusedCapacity(m.gpa, info.lines.items.len);
            for (info.lines.items) |l| {
                var row = l;
                row.file = file_of[l.file] orelse found: {
                    const index = try m.fileIndex(f.files.items[l.file]);
                    file_of[l.file] = index;
                    break :found index;
                };
                m.line_rows.appendAssumeCapacity(row);
            }
            try m.line_funcs.append(m.gpa, .{ .sym = sym, .size = @intCast(cb.code().len), .first = first, .len = @intCast(info.lines.items.len) });
        }
    }

    fn fileIndex(m: *Module, name: []const u8) Error!u32 {
        if (m.files_by_name.get(name)) |i| return i;
        const own = try m.gpa.dupe(u8, name);
        errdefer m.gpa.free(own);
        const i: u32 = @intCast(m.files.items.len);
        try m.files.append(m.gpa, own);
        errdefer _ = m.files.pop();
        try m.files_by_name.put(m.gpa, own, i);
        return i;
    }

    /// Keeps a global symbol out of the exports of the image it is linked into.
    pub fn hide(m: *Module, sym: u32) void {
        m.symbols.items[sym].hidden = true;
    }

    /// The object file (caller frees).
    pub fn write(m: *const Module, gpa: std.mem.Allocator) Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        if (m.line_funcs.items.len == 0) {
            try writeAs(m, gpa, &out);
            return out.toOwnedSlice(gpa);
        }
        // A copy with the DWARF sections (and, for ELF, symbols at their starts): `m` keeps
        // none of it, so writing twice gives the same bytes.
        var d = m.*;
        d.symbols = try m.symbols.clone(gpa);
        defer d.symbols.deinit(gpa);
        for (dwarf.kinds) |k| {
            d.bytes[@backingInt(k)] = .empty;
            d.relocs[@backingInt(k)] = .empty;
        }
        defer for (dwarf.kinds) |k| {
            d.bytes[@backingInt(k)].deinit(gpa);
            d.relocs[@backingInt(k)].deinit(gpa);
        };
        try dwarf.emit(&d, gpa);
        try writeAs(&d, gpa, &out);
        return out.toOwnedSlice(gpa);
    }
    fn writeAs(m: *const Module, gpa: std.mem.Allocator, out: *std.ArrayList(u8)) Error!void {
        switch (m.target.format) {
            .elf => try writeElf(m, gpa, out),
            .macho => try writeMachO(m, gpa, out),
        }
    }
};

/// ELF x86-64 general dynamic: the `call` field is 8 bytes after the `lea` field
/// (`lea rdi, [rip + x@TLSGD]` = 66 48 8D 3D disp32, then 66 66 48 E8 rel32).
const tlsgd_call_field = 8;

fn kindFits(k: RelocKind, target: Target) bool {
    const arch = target.arch;
    const is_macho = target.format == .macho;
    return switch (k) {
        .x86_branch32, .x86_pcrel32, .x86_got_pcrel32 => arch == .x86_64,
        .a64_call26, .a64_page21, .a64_pageoff12, .a64_got_page21, .a64_got_pageoff12 => arch == .aarch64,
        .x86_tlv_pcrel32 => arch == .x86_64 and is_macho,
        .x86_tlsgd_pcrel32 => arch == .x86_64 and !is_macho,
        .a64_tlvp_page21, .a64_tlvp_pageoff12 => arch == .aarch64 and is_macho,
        .a64_tlsdesc_page21, .a64_tlsdesc_ld64_lo12, .a64_tlsdesc_add_lo12, .a64_tlsdesc_call => arch == .aarch64 and !is_macho,
        // Data only (`Module.addUnwind`).
        .abs64 => true,
        .abs32, .pcrel32 => false,
    };
}
fn relocWidth(k: RelocKind) u32 {
    return if (k == .abs64) 8 else 4;
}

// ---- byte helpers ----------------------------------------------------------------------
fn put(out: *std.ArrayList(u8), gpa: std.mem.Allocator, comptime T: type, v: T) Error!void {
    var b: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &b, v, .little);
    try out.appendSlice(gpa, &b);
}
fn padTo(out: *std.ArrayList(u8), gpa: std.mem.Allocator, al: usize) Error!void {
    try out.appendNTimes(gpa, 0, std.mem.alignForward(usize, out.items.len, al) - out.items.len);
}
fn putName16(out: *std.ArrayList(u8), gpa: std.mem.Allocator, name: []const u8) Error!void {
    var b: [16]u8 = @splat(0);
    @memcpy(b[0..name.len], name);
    try out.appendSlice(gpa, &b);
}

// ---- DWARF ------------------------------------------------------------------------------
pub const dwarf = struct {
    pub const lang_c99: u16 = 0x000c;
    pub const lang_rust: u16 = 0x001c;
    const version = 4;
    const addr_size = 8;
    const kinds = [_]SectionKind{ .debug_abbrev, .debug_info, .debug_line, .debug_ranges };
    fn isSection(k: SectionKind) bool {
        return std.mem.indexOfScalar(SectionKind, &kinds, k) != null;
    }
    const tag_compile_unit = 0x11;
    const tag_subprogram = 0x2e;
    const children_no = 0;
    const children_yes = 1;
    const at_name = 0x03;
    const at_stmt_list = 0x10;
    const at_low_pc = 0x11;
    const at_high_pc = 0x12;
    const at_language = 0x13;
    const at_comp_dir = 0x1b;
    const at_producer = 0x25;
    const at_ranges = 0x55;
    const form_addr = 0x01;
    const form_data2 = 0x05;
    const form_data4 = 0x06;
    const form_string = 0x08;
    const form_sec_offset = 0x17;
    const cu_abbrev = 1;
    const subprogram_abbrev = 2;
    const producer = "zjit";
    // Line programs: standard opcodes only.
    const min_inst_length = 1;
    const max_ops_per_inst = 1;
    const default_is_stmt = 1;
    const line_base: i8 = -5;
    const line_range = 14;
    const opcode_base = 13;
    const std_opcode_lengths = [opcode_base - 1]u8{ 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1 };
    const lns_copy = 0x01;
    const lns_advance_pc = 0x02;
    const lns_advance_line = 0x03;
    const lns_set_file = 0x04;
    const lns_set_column = 0x05;
    const lne_end_sequence = 0x01;
    const lne_set_address = 0x02;
    /// The first file and line of a sequence.
    const first_file = 1;
    const first_line = 1;
    const first_column = 0;

    /// Fills the DWARF sections of `d` (a copy of a module, `Module.write`).
    fn emit(d: *Module, gpa: std.mem.Allocator) Error!void {
        const elf_obj = d.target.format == .elf;
        // ELF: section offsets are relocated against symbols at the section starts (a linker
        // concatenates the sections of all objects); Mach-O debug sections stay in the
        // objects (dsymutil reads them there), offsets are plain.
        var start: [kinds.len]?u32 = @splat(null);
        if (elf_obj) for (kinds, 0..) |k, i| {
            const names = [kinds.len][]const u8{ "zjit.debug_abbrev", "zjit.debug_info", "zjit.debug_line", "zjit.debug_ranges" };
            start[i] = @intCast(d.symbols.items.len);
            try d.symbols.append(gpa, .{ .name = names[i], .binding = .local, .section = k });
        };
        const Sec = struct {
            d: *Module,
            gpa: std.mem.Allocator,
            k: SectionKind,
            fn b(s: @This()) *std.ArrayList(u8) {
                return &s.d.bytes[@backingInt(s.k)];
            }
            fn reloc(s: @This(), kind: RelocKind, sym: u32, addend: i64, width: u32) Error!void {
                const at = s.b().items.len;
                try s.d.relocs[@backingInt(s.k)].append(s.gpa, .{ .at = at, .kind = kind, .sym = sym, .addend = addend });
                try s.b().appendNTimes(s.gpa, 0, width);
            }
            /// A 4-byte offset into the section `i` of `kinds` (0: the unit is at its start).
            fn secOffset(s: @This(), st: ?u32) Error!void {
                if (st) |sym| return s.reloc(.abs32, sym, 0, 4);
                try put(s.b(), s.gpa, u32, 0);
            }
            fn str(s: @This(), v: []const u8) Error!void {
                try s.b().appendSlice(s.gpa, v);
                try s.b().append(s.gpa, 0);
            }
        };
        // .debug_abbrev
        {
            const s: Sec = .{ .d = d, .gpa = gpa, .k = .debug_abbrev };
            const b = s.b();
            try unwind.uleb(gpa, b, cu_abbrev);
            try unwind.uleb(gpa, b, tag_compile_unit);
            try b.append(gpa, children_yes);
            const attrs = [_][2]u8{
                .{ at_producer, form_string },
                .{ at_language, form_data2 },
                .{ at_name, form_string },
                .{ at_comp_dir, form_string },
                .{ at_stmt_list, form_sec_offset },
                .{ at_low_pc, form_addr },
                .{ at_ranges, form_sec_offset },
            };
            for (attrs) |a| {
                try unwind.uleb(gpa, b, a[0]);
                try unwind.uleb(gpa, b, a[1]);
            }
            try b.appendSlice(gpa, &.{ 0, 0 }); // end of attributes
            // One per function: dsymutil keeps only the units whose functions it can map.
            try unwind.uleb(gpa, b, subprogram_abbrev);
            try unwind.uleb(gpa, b, tag_subprogram);
            try b.append(gpa, children_no);
            const sub_attrs = [_][2]u8{
                .{ at_name, form_string },
                .{ at_low_pc, form_addr },
                .{ at_high_pc, form_data4 }, // the size (DWARF 4)
            };
            for (sub_attrs) |a| {
                try unwind.uleb(gpa, b, a[0]);
                try unwind.uleb(gpa, b, a[1]);
            }
            try b.appendSlice(gpa, &.{ 0, 0, 0 }); // end of attributes, end of abbreviations
        }
        // .debug_info: the compile unit, its code in `DW_AT_ranges` (base address 0).
        {
            const s: Sec = .{ .d = d, .gpa = gpa, .k = .debug_info };
            const b = s.b();
            try put(b, gpa, u32, 0); // unit_length
            try put(b, gpa, u16, version);
            try s.secOffset(start[0]);
            try b.append(gpa, addr_size);
            try unwind.uleb(gpa, b, cu_abbrev);
            try s.str(producer);
            try put(b, gpa, u16, d.debug.language);
            try s.str(d.debug.name);
            try s.str(d.debug.comp_dir);
            try s.secOffset(start[2]);
            try put(b, gpa, u64, 0);
            try s.secOffset(start[3]);
            for (d.line_funcs.items) |lf| {
                try unwind.uleb(gpa, b, subprogram_abbrev);
                try s.str(d.symbols.items[lf.sym].name);
                try s.reloc(.abs64, lf.sym, 0, addr_size);
                try put(b, gpa, u32, lf.size);
            }
            try b.append(gpa, 0); // end of the unit's children
            std.mem.writeInt(u32, b.items[0..4], @intCast(b.items.len - 4), .little);
        }
        // .debug_ranges
        {
            const s: Sec = .{ .d = d, .gpa = gpa, .k = .debug_ranges };
            for (d.line_funcs.items) |lf| {
                try s.reloc(.abs64, lf.sym, 0, addr_size);
                try s.reloc(.abs64, lf.sym, lf.size, addr_size);
            }
            try s.b().appendNTimes(gpa, 0, 2 * addr_size);
        }
        // .debug_line
        {
            const s: Sec = .{ .d = d, .gpa = gpa, .k = .debug_line };
            const b = s.b();
            try put(b, gpa, u32, 0); // unit_length
            try put(b, gpa, u16, version);
            try put(b, gpa, u32, 0); // header_length
            const hdr = b.items.len;
            try b.appendSlice(gpa, &.{ min_inst_length, max_ops_per_inst, default_is_stmt, @bitCast(line_base), line_range, opcode_base });
            try b.appendSlice(gpa, &std_opcode_lengths);
            try b.append(gpa, 0); // no include directories
            for (d.files.items) |n| {
                try s.str(n);
                try b.appendSlice(gpa, &.{ 0, 0, 0 }); // directory, mtime, length
            }
            try b.append(gpa, 0);
            std.mem.writeInt(u32, b.items[hdr - 4 ..][0..4], @intCast(b.items.len - hdr), .little);
            for (d.line_funcs.items) |lf| {
                try b.appendSlice(gpa, &.{ 0, 1 + addr_size, lne_set_address });
                try s.reloc(.abs64, lf.sym, 0, addr_size);
                var at: u32 = 0;
                var fi: u32 = first_file;
                var line: i64 = first_line;
                var column: u32 = first_column;
                for (d.line_rows.items[lf.first..][0..lf.len]) |r| {
                    if (r.column != column) {
                        try b.append(gpa, lns_set_column);
                        try unwind.uleb(gpa, b, r.column);
                        column = r.column;
                    }
                    if (r.file + 1 != fi) {
                        fi = r.file + 1;
                        try b.append(gpa, lns_set_file);
                        try unwind.uleb(gpa, b, fi);
                    }
                    if (r.line != line) {
                        try b.append(gpa, lns_advance_line);
                        try unwind.sleb(gpa, b, @as(i64, r.line) - line);
                        line = r.line;
                    }
                    if (r.at != at) {
                        try b.append(gpa, lns_advance_pc);
                        try unwind.uleb(gpa, b, r.at - at);
                        at = r.at;
                    }
                    try b.append(gpa, lns_copy);
                }
                if (lf.size > at) {
                    try b.append(gpa, lns_advance_pc);
                    try unwind.uleb(gpa, b, lf.size - at);
                }
                try b.appendSlice(gpa, &.{ 0, 1, lne_end_sequence });
            }
            std.mem.writeInt(u32, b.items[0..4], @intCast(b.items.len - 4), .little);
        }
    }
};

/// Section header indices (from 1) of the sections an object has: the base ones, then the
/// others with contents (0: not written).
fn sectionIndices(m: *const Module) [num_sections]u16 {
    var idx: [num_sections]u16 = @splat(0);
    var n: u16 = 0;
    for (0..num_sections) |i| if (i < num_base_sections or m.bytes[i].items.len != 0) {
        n += 1;
        idx[i] = n;
    };
    return idx;
}

/// Symbol order of the symbol table: locals, then defined globals, then undefined ones
/// (each group by name, as linkers expect for the Mach-O dysymtab ranges).
const Order = struct {
    order: []u32,
    /// `index[module symbol]` = symbol-table index (without ELF's null entry).
    index: []u32,
    nlocal: u32,
    ndefined: u32,

    fn init(gpa: std.mem.Allocator, m: *const Module) Error!Order {
        const n = m.symbols.items.len;
        const order = try gpa.alloc(u32, n);
        errdefer gpa.free(order);
        const index = try gpa.alloc(u32, n);
        errdefer gpa.free(index);
        for (order, 0..) |*o, i| o.* = @intCast(i);
        const Ctx = struct {
            syms: []const Symbol,
            fn group(s: Symbol) u2 {
                if (s.section == null) return 2;
                return if (s.binding == .local) 0 else 1;
            }
            fn less(c: @This(), a: u32, b: u32) bool {
                const sa = c.syms[a];
                const sb = c.syms[b];
                if (group(sa) != group(sb)) return group(sa) < group(sb);
                return std.mem.lessThan(u8, sa.name, sb.name);
            }
        };
        std.mem.sort(u32, order, Ctx{ .syms = m.symbols.items }, Ctx.less);
        var nlocal: u32 = 0;
        var ndefined: u32 = 0;
        for (order, 0..) |s, i| {
            index[s] = @intCast(i);
            switch (Ctx.group(m.symbols.items[s])) {
                0 => nlocal += 1,
                1 => ndefined += 1,
                else => {},
            }
        }
        return .{ .order = order, .index = index, .nlocal = nlocal, .ndefined = ndefined };
    }
    fn deinit(o: Order, gpa: std.mem.Allocator) void {
        gpa.free(o.order);
        gpa.free(o.index);
    }
};

// ---- ELF ---------------------------------------------------------------------------------
const elf = struct {
    const ehdr_size = 64;
    const shdr_size = 64;
    const sym_size = 24;
    const rela_size = 24;
    const et_rel = 1;
    const ev_current = 1;
    const em_x86_64 = 62;
    const em_aarch64 = 183;
    const sht_progbits = 1;
    const sht_symtab = 2;
    const sht_strtab = 3;
    const sht_rela = 4;
    const sht_nobits = 8;
    const sht_init_array = 14;
    const shf_write = 0x1;
    const shf_alloc = 0x2;
    const shf_execinstr = 0x4;
    const shf_info_link = 0x40;
    const stb_local = 0;
    const stb_global = 1;
    const stb_weak = 2;
    const stv_default = 0;
    const stv_hidden = 2;
    const stt_notype = 0;
    const stt_object = 1;
    const stt_func = 2;
    const stt_tls = 6;
    const shf_tls = 0x400;
    const r_x86_64_tlsgd = 19;
    const r_aarch64_tlsdesc_adr_page21 = 562;
    const r_aarch64_tlsdesc_ld64_lo12 = 563;
    const r_aarch64_tlsdesc_add_lo12 = 564;
    const r_aarch64_tlsdesc_call = 569;
    const sht_x86_64_unwind = 0x70000001;
    const r_x86_64_64 = 1;
    const r_x86_64_pc32 = 2;
    const r_x86_64_32 = 10;
    const r_aarch64_abs32 = 258;
    const r_aarch64_prel32 = 261;
    const r_x86_64_gotpcrel = 9;
    const r_x86_64_plt32 = 4;
    const r_aarch64_abs64 = 257;
    const r_aarch64_adr_prel_pg_hi21 = 275;
    const r_aarch64_add_abs_lo12_nc = 277;
    const r_aarch64_call26 = 283;
    const r_aarch64_adr_got_page = 311;
    const r_aarch64_ld64_got_lo12_nc = 312;
    const names = [num_sections][]const u8{ ".text", ".rodata", ".data.rel.ro", ".data", ".bss", ".gcc_except_table", ".eh_frame", "", ".debug_abbrev", ".debug_info", ".debug_line", ".debug_ranges", ".tdata", "", ".init_array" };

    fn relType(k: RelocKind, arch: Arch) u32 {
        return switch (k) {
            .x86_branch32 => r_x86_64_plt32,
            .x86_pcrel32 => r_x86_64_pc32,
            .x86_got_pcrel32 => r_x86_64_gotpcrel,
            .a64_call26 => r_aarch64_call26,
            .a64_page21 => r_aarch64_adr_prel_pg_hi21,
            .a64_pageoff12 => r_aarch64_add_abs_lo12_nc,
            .a64_got_page21 => r_aarch64_adr_got_page,
            .a64_got_pageoff12 => r_aarch64_ld64_got_lo12_nc,
            .x86_tlsgd_pcrel32 => r_x86_64_tlsgd,
            .a64_tlsdesc_page21 => r_aarch64_tlsdesc_adr_page21,
            .a64_tlsdesc_ld64_lo12 => r_aarch64_tlsdesc_ld64_lo12,
            .a64_tlsdesc_add_lo12 => r_aarch64_tlsdesc_add_lo12,
            .a64_tlsdesc_call => r_aarch64_tlsdesc_call,
            // Mach-O only (`kindFits`).
            .x86_tlv_pcrel32, .a64_tlvp_page21, .a64_tlvp_pageoff12 => unreachable,
            .abs64 => if (arch == .x86_64) r_x86_64_64 else r_aarch64_abs64,
            .abs32 => if (arch == .x86_64) r_x86_64_32 else r_aarch64_abs32,
            .pcrel32 => if (arch == .x86_64) r_x86_64_pc32 else r_aarch64_prel32,
        };
    }
    fn flags(k: SectionKind) u64 {
        return switch (k) {
            .text => shf_alloc | shf_execinstr,
            .rodata, .except_table, .eh_frame, .compact_unwind => shf_alloc,
            .relro, .data, .bss, .tvars, .init_array => shf_alloc | shf_write,
            .tdata => shf_alloc | shf_write | shf_tls,
            .debug_abbrev, .debug_info, .debug_line, .debug_ranges => 0,
        };
    }
    fn sectionType(k: SectionKind, arch: Arch) u32 {
        return switch (k) {
            .bss => sht_nobits,
            .init_array => sht_init_array,
            .eh_frame => if (arch == .x86_64) sht_x86_64_unwind else sht_progbits,
            else => sht_progbits,
        };
    }
};

const Shdr = struct { name: u32, type: u32, flags: u64 = 0, offset: u64 = 0, size: u64 = 0, link: u32 = 0, info: u32 = 0, addralign: u64 = 1, entsize: u64 = 0 };

fn writeElf(m: *const Module, gpa: std.mem.Allocator, out: *std.ArrayList(u8)) Error!void {
    const ord = try Order.init(gpa, m);
    defer ord.deinit(gpa);
    var shstr: std.ArrayList(u8) = .empty;
    defer shstr.deinit(gpa);
    var strtab: std.ArrayList(u8) = .empty;
    defer strtab.deinit(gpa);
    try shstr.append(gpa, 0);
    try strtab.append(gpa, 0);
    var shdrs: std.ArrayList(Shdr) = .empty;
    defer shdrs.deinit(gpa);
    try shdrs.append(gpa, .{ .name = 0, .type = 0 });

    try out.appendNTimes(gpa, 0, elf.ehdr_size);
    // Allocated sections (index `secidx[kind]`).
    const secidx = sectionIndices(m);
    var nsec: u32 = 0;
    for (0..num_sections) |i| {
        if (secidx[i] == 0) continue;
        nsec += 1;
        const kind: SectionKind = @fromBackingInt(@intCast(i));
        const name: u32 = @intCast(shstr.items.len);
        try shstr.appendSlice(gpa, elf.names[i]);
        try shstr.append(gpa, 0);
        const al = m.aligns[i];
        try padTo(out, gpa, al);
        const off = out.items.len;
        if (kind != .bss) try out.appendSlice(gpa, m.bytes[i].items);
        try shdrs.append(gpa, .{
            .name = name,
            .type = elf.sectionType(kind, m.target.arch),
            .flags = elf.flags(kind),
            .offset = off,
            .size = if (kind == .bss) m.bss_size else m.bytes[i].items.len,
            .addralign = al,
        });
    }
    // Symbol table: null, locals, globals (defined, then undefined). Its header follows the
    // allocated sections and one `.rela` header per section with relocations.
    var nrela: u32 = 0;
    for (m.relocs) |r| nrela += @intFromBool(r.items.len != 0);
    const symtab_index: u32 = 1 + nsec + nrela;
    try padTo(out, gpa, 8);
    const symoff = out.items.len;
    try out.appendNTimes(gpa, 0, elf.sym_size);
    for (ord.order) |si| {
        const s = m.symbols.items[si];
        const name: u32 = @intCast(strtab.items.len);
        try strtab.appendSlice(gpa, s.name);
        try strtab.append(gpa, 0);
        const bind: u8 = if (s.section == null) elf.stb_global else switch (s.binding) {
            .local => elf.stb_local,
            .global => elf.stb_global,
            .weak => elf.stb_weak,
        };
        const typ: u8 = if (s.section) |k| switch (k) {
            .text => elf.stt_func,
            .tdata => elf.stt_tls,
            else => elf.stt_object,
        } else elf.stt_notype;
        try put(out, gpa, u32, name);
        try out.append(gpa, (bind << 4) | typ);
        try out.append(gpa, if (s.hidden and s.section != null) elf.stv_hidden else elf.stv_default);
        try put(out, gpa, u16, if (s.section) |k| secidx[@backingInt(k)] else 0);
        try put(out, gpa, u64, s.offset);
        try put(out, gpa, u64, s.size);
    }
    const symsize = out.items.len - symoff;
    // Relocation sections (`.rela` + name), one per allocated section with relocations.
    var rela_hdrs: [num_sections]?Shdr = @splat(null);
    for (0..num_sections) |i| {
        if (m.relocs[i].items.len == 0) continue;
        const name: u32 = @intCast(shstr.items.len);
        try shstr.appendSlice(gpa, ".rela");
        try shstr.appendSlice(gpa, elf.names[i]);
        try shstr.append(gpa, 0);
        const off = out.items.len;
        for (m.relocs[i].items) |r| {
            try put(out, gpa, u64, r.at);
            const symidx: u64 = ord.index[r.sym] + 1;
            try put(out, gpa, u64, (symidx << 32) | elf.relType(r.kind, m.target.arch));
            try put(out, gpa, i64, r.addend);
        }
        rela_hdrs[i] = .{ .name = name, .type = elf.sht_rela, .flags = elf.shf_info_link, .offset = off, .size = out.items.len - off, .link = symtab_index, .info = secidx[i], .addralign = 8, .entsize = elf.rela_size };
    }
    for (rela_hdrs) |h| if (h) |hh| try shdrs.append(gpa, hh);
    std.debug.assert(shdrs.items.len == symtab_index);
    const strtab_index = symtab_index + 1;
    {
        const name: u32 = @intCast(shstr.items.len);
        try shstr.appendSlice(gpa, ".symtab\x00");
        try shdrs.append(gpa, .{ .name = name, .type = elf.sht_symtab, .offset = symoff, .size = symsize, .link = strtab_index, .info = ord.nlocal + 1, .addralign = 8, .entsize = elf.sym_size });
    }
    {
        const name: u32 = @intCast(shstr.items.len);
        try shstr.appendSlice(gpa, ".strtab\x00");
        const off = out.items.len;
        try out.appendSlice(gpa, strtab.items);
        try shdrs.append(gpa, .{ .name = name, .type = elf.sht_strtab, .offset = off, .size = strtab.items.len });
    }
    {
        const name: u32 = @intCast(shstr.items.len);
        try shstr.appendSlice(gpa, ".note.GNU-stack\x00");
        try shdrs.append(gpa, .{ .name = name, .type = elf.sht_progbits, .offset = out.items.len });
    }
    const shstrndx: u16 = @intCast(shdrs.items.len);
    {
        const name: u32 = @intCast(shstr.items.len);
        try shstr.appendSlice(gpa, ".shstrtab\x00");
        const off = out.items.len;
        try out.appendSlice(gpa, shstr.items);
        try shdrs.append(gpa, .{ .name = name, .type = elf.sht_strtab, .offset = off, .size = shstr.items.len });
    }
    try padTo(out, gpa, 8);
    const shoff = out.items.len;
    for (shdrs.items) |h| {
        try put(out, gpa, u32, h.name);
        try put(out, gpa, u32, h.type);
        try put(out, gpa, u64, h.flags);
        try put(out, gpa, u64, 0); // addr
        try put(out, gpa, u64, h.offset);
        try put(out, gpa, u64, h.size);
        try put(out, gpa, u32, h.link);
        try put(out, gpa, u32, h.info);
        try put(out, gpa, u64, h.addralign);
        try put(out, gpa, u64, h.entsize);
    }
    // Header.
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(gpa);
    try hdr.appendSlice(gpa, &.{ 0x7F, 'E', 'L', 'F', 2, 1, elf.ev_current, 0 });
    try hdr.appendNTimes(gpa, 0, 8);
    try put(&hdr, gpa, u16, elf.et_rel);
    try put(&hdr, gpa, u16, if (m.target.arch == .x86_64) elf.em_x86_64 else elf.em_aarch64);
    try put(&hdr, gpa, u32, elf.ev_current);
    try put(&hdr, gpa, u64, 0); // entry
    try put(&hdr, gpa, u64, 0); // phoff
    try put(&hdr, gpa, u64, shoff);
    try put(&hdr, gpa, u32, 0); // flags
    try put(&hdr, gpa, u16, elf.ehdr_size);
    try put(&hdr, gpa, u16, 0); // phentsize
    try put(&hdr, gpa, u16, 0); // phnum
    try put(&hdr, gpa, u16, elf.shdr_size);
    try put(&hdr, gpa, u16, @intCast(shdrs.items.len));
    try put(&hdr, gpa, u16, shstrndx);
    @memcpy(out.items[0..elf.ehdr_size], hdr.items);
}

// ---- Mach-O ------------------------------------------------------------------------------
const macho = struct {
    const mh_magic_64 = 0xFEEDFACF;
    const cpu_type_x86_64 = 0x01000007;
    const cpu_subtype_x86_64_all = 3;
    const cpu_type_arm64 = 0x0100000C;
    const cpu_subtype_arm64_all = 0;
    const mh_object = 1;
    const mh_subsections_via_symbols = 0x2000;
    const lc_segment_64 = 0x19;
    const lc_symtab = 0x2;
    const lc_dysymtab = 0xB;
    const lc_build_version = 0x32;
    const platform_macos = 1;
    const header_size = 32;
    const segment_size = 72;
    const section_size = 80;
    const symtab_size = 24;
    const dysymtab_size = 80;
    const build_version_size = 24;
    const nlist_size = 16;
    const s_regular = 0;
    const s_zerofill = 1;
    const s_attr_debug = 0x02000000;
    const s_thread_local_regular = 0x11;
    const s_thread_local_variables = 0x13;
    const s_mod_init_func_pointers = 0x9;
    const s_attr_pure_instructions = 0x80000000;
    const s_attr_some_instructions = 0x400;
    const n_ext = 0x1;
    const n_sect = 0xE;
    const n_pext = 0x10;
    const n_weak_def = 0x80;
    const vm_prot_all = 7;
    // relocation_info types
    const arm64_reloc_unsigned = 0;
    const arm64_reloc_branch26 = 2;
    const arm64_reloc_page21 = 3;
    const arm64_reloc_pageoff12 = 4;
    const arm64_reloc_got_load_page21 = 5;
    const arm64_reloc_got_load_pageoff12 = 6;
    const x86_64_reloc_unsigned = 0;
    const x86_64_reloc_signed = 1;
    const x86_64_reloc_branch = 2;
    const x86_64_reloc_got_load = 3;
    const x86_64_reloc_tlv = 9;
    const arm64_reloc_tlvp_load_page21 = 8;
    const arm64_reloc_tlvp_load_pageoff12 = 9;
    /// r_length: log2 of the patched field size.
    const len_4 = 2;
    const len_8 = 3;
    const sections = [num_sections]struct { []const u8, []const u8 }{
        .{ "__text", "__TEXT" },
        .{ "__const", "__TEXT" },
        .{ "__const", "__DATA" },
        .{ "__data", "__DATA" },
        .{ "__bss", "__DATA" },
        .{ "__gcc_except_tab", "__TEXT" },
        .{ "__eh_frame", "__TEXT" },
        .{ "__compact_unwind", "__LD" },
        .{ "__debug_abbrev", "__DWARF" },
        .{ "__debug_info", "__DWARF" },
        .{ "__debug_line", "__DWARF" },
        .{ "__debug_ranges", "__DWARF" },
        .{ "__thread_data", "__DATA" },
        .{ "__thread_vars", "__DATA" },
        .{ "__mod_init_func", "__DATA" },
    };
    fn flags(k: SectionKind) u32 {
        return switch (k) {
            .bss => s_zerofill,
            .tdata => s_thread_local_regular,
            .tvars => s_thread_local_variables,
            .init_array => s_mod_init_func_pointers,
            .text => s_regular | s_attr_pure_instructions | s_attr_some_instructions,
            // Read by the linker (into `__unwind_info`), not loaded.
            .compact_unwind, .debug_abbrev, .debug_info, .debug_line, .debug_ranges => s_regular | s_attr_debug,
            else => s_regular,
        };
    }

    const Info = struct { type: u4, pcrel: bool, len: u2 };
    fn info(k: RelocKind, arch: Arch) Info {
        return switch (k) {
            .x86_branch32 => .{ .type = x86_64_reloc_branch, .pcrel = true, .len = len_4 },
            .x86_pcrel32 => .{ .type = x86_64_reloc_signed, .pcrel = true, .len = len_4 },
            .x86_got_pcrel32 => .{ .type = x86_64_reloc_got_load, .pcrel = true, .len = len_4 },
            .a64_call26 => .{ .type = arm64_reloc_branch26, .pcrel = true, .len = len_4 },
            .a64_page21 => .{ .type = arm64_reloc_page21, .pcrel = true, .len = len_4 },
            .a64_pageoff12 => .{ .type = arm64_reloc_pageoff12, .pcrel = false, .len = len_4 },
            .a64_got_page21 => .{ .type = arm64_reloc_got_load_page21, .pcrel = true, .len = len_4 },
            .a64_got_pageoff12 => .{ .type = arm64_reloc_got_load_pageoff12, .pcrel = false, .len = len_4 },
            .x86_tlv_pcrel32 => .{ .type = x86_64_reloc_tlv, .pcrel = true, .len = len_4 },
            .a64_tlvp_page21 => .{ .type = arm64_reloc_tlvp_load_page21, .pcrel = true, .len = len_4 },
            .a64_tlvp_pageoff12 => .{ .type = arm64_reloc_tlvp_load_pageoff12, .pcrel = false, .len = len_4 },
            // ELF only (`kindFits`).
            .x86_tlsgd_pcrel32, .a64_tlsdesc_page21, .a64_tlsdesc_ld64_lo12, .a64_tlsdesc_add_lo12, .a64_tlsdesc_call => unreachable,
            .abs64 => .{ .type = if (arch == .x86_64) x86_64_reloc_unsigned else arm64_reloc_unsigned, .pcrel = false, .len = len_8 },
            .abs32 => .{ .type = if (arch == .x86_64) x86_64_reloc_unsigned else arm64_reloc_unsigned, .pcrel = false, .len = len_4 },
            // Not used for Mach-O (`writeMachO` refuses it).
            .pcrel32 => unreachable,
        };
    }
};

fn writeMachO(m: *const Module, gpa: std.mem.Allocator, out: *std.ArrayList(u8)) Error!void {
    const ord = try Order.init(gpa, m);
    defer ord.deinit(gpa);
    const x86 = m.target.arch == .x86_64;
    // Section contents with the implicit addends written in.
    var contents: [num_sections][]u8 = @splat(&.{});
    defer for (contents) |c| gpa.free(c);
    for (0..num_sections) |i| {
        contents[i] = try gpa.dupe(u8, m.bytes[i].items);
        for (m.relocs[i].items) |r| switch (r.kind) {
            // Mach-O x86-64 PC-relative fields hold the addend relative to the end of the
            // field (ELF's -4 is implicit).
            .x86_branch32, .x86_pcrel32, .x86_got_pcrel32, .x86_tlv_pcrel32 => std.mem.writeInt(i32, contents[i][r.at..][0..4], std.math.cast(i32, r.addend + 4) orelse return error.BadRelocation, .little),
            .abs64 => std.mem.writeInt(i64, contents[i][r.at..][0..8], r.addend, .little),
            .abs32 => std.mem.writeInt(i32, contents[i][r.at..][0..4], std.math.cast(i32, r.addend) orelse return error.BadRelocation, .little),
            .pcrel32 => return error.UnsupportedRelocation,
            else => if (r.addend != 0) return error.UnsupportedRelocation,
        };
    }
    // Section addresses in the object's single segment (zero-fill last).
    const secidx = sectionIndices(m);
    var nsec: u32 = 0;
    for (secidx) |s| nsec += @intFromBool(s != 0);
    const bss = @backingInt(SectionKind.bss);
    var addrs: [num_sections]u64 = @splat(0);
    var vm: u64 = 0;
    for (0..num_sections) |i| {
        if (secidx[i] == 0 or i == bss) continue;
        vm = std.mem.alignForward(u64, vm, m.aligns[i]);
        addrs[i] = vm;
        vm += m.bytes[i].items.len;
    }
    vm = std.mem.alignForward(u64, vm, m.aligns[bss]);
    addrs[bss] = vm;
    vm += m.bss_size;
    // DWARF addresses are section-relative (as compilers write them): the field holds the
    // address in the object, which dsymutil maps through the debug map.
    for (dwarf.kinds) |k| for (m.relocs[@backingInt(k)].items) |r| {
        const ts = m.symbols.items[r.sym].section orelse return error.UnsupportedRelocation;
        const v = addrs[@backingInt(ts)] + m.symbols.items[r.sym].offset;
        const at = contents[@backingInt(k)][r.at..];
        switch (r.kind) {
            .abs64 => std.mem.writeInt(u64, at[0..8], v +% @as(u64, @bitCast(r.addend)), .little),
            else => return error.UnsupportedRelocation,
        }
    };
    const cmds_size = macho.segment_size + macho.section_size * nsec + macho.build_version_size + macho.symtab_size + macho.dysymtab_size;
    const data_start = std.mem.alignForward(u64, macho.header_size + cmds_size, code_align);
    var file_offs: [num_sections]u64 = undefined;
    var fo = data_start;
    for (0..num_sections) |i| {
        // `.bss` takes no file space.
        if (i == @backingInt(SectionKind.bss)) {
            file_offs[i] = 0;
            continue;
        }
        fo = std.mem.alignForward(u64, fo, m.aligns[i]);
        file_offs[i] = fo;
        fo += m.bytes[i].items.len;
    }
    const filesize = fo - data_start;
    var reloffs: [num_sections]u64 = undefined;
    fo = std.mem.alignForward(u64, fo, 8);
    for (0..num_sections) |i| {
        reloffs[i] = fo;
        fo += 8 * m.relocs[i].items.len;
    }
    const symoff = std.mem.alignForward(u64, fo, 8);
    const nsyms = m.symbols.items.len;
    const stroff = symoff + macho.nlist_size * nsyms;
    var strtab: std.ArrayList(u8) = .empty;
    defer strtab.deinit(gpa);
    try strtab.append(gpa, 0);
    const strx = try gpa.alloc(u32, nsyms);
    defer gpa.free(strx);
    for (ord.order, 0..) |si, i| {
        strx[i] = @intCast(strtab.items.len);
        try strtab.append(gpa, '_');
        try strtab.appendSlice(gpa, m.symbols.items[si].name);
        try strtab.append(gpa, 0);
    }
    try padTo(&strtab, gpa, 8);
    if (stroff + strtab.items.len > std.math.maxInt(u32)) return error.ObjectTooLarge;

    // Header.
    try put(out, gpa, u32, macho.mh_magic_64);
    try put(out, gpa, u32, if (x86) macho.cpu_type_x86_64 else macho.cpu_type_arm64);
    try put(out, gpa, u32, if (x86) macho.cpu_subtype_x86_64_all else macho.cpu_subtype_arm64_all);
    try put(out, gpa, u32, macho.mh_object);
    try put(out, gpa, u32, 4); // ncmds
    try put(out, gpa, u32, cmds_size);
    try put(out, gpa, u32, macho.mh_subsections_via_symbols);
    try put(out, gpa, u32, 0); // reserved
    // LC_SEGMENT_64 (unnamed, as in compiler output).
    try put(out, gpa, u32, macho.lc_segment_64);
    try put(out, gpa, u32, macho.segment_size + macho.section_size * nsec);
    try putName16(out, gpa, "");
    try put(out, gpa, u64, 0);
    try put(out, gpa, u64, vm);
    try put(out, gpa, u64, data_start);
    try put(out, gpa, u64, filesize);
    try put(out, gpa, u32, macho.vm_prot_all);
    try put(out, gpa, u32, macho.vm_prot_all);
    try put(out, gpa, u32, nsec);
    try put(out, gpa, u32, 0);
    for (0..num_sections) |i| {
        if (secidx[i] == 0) continue;
        const zerofill = i == bss;
        try putName16(out, gpa, macho.sections[i][0]);
        try putName16(out, gpa, macho.sections[i][1]);
        try put(out, gpa, u64, addrs[i]);
        try put(out, gpa, u64, if (zerofill) m.bss_size else m.bytes[i].items.len);
        try put(out, gpa, u32, if (zerofill) 0 else @intCast(file_offs[i]));
        try put(out, gpa, u32, std.math.log2_int(u32, m.aligns[i]));
        try put(out, gpa, u32, if (m.relocs[i].items.len == 0) 0 else @intCast(reloffs[i]));
        try put(out, gpa, u32, @intCast(m.relocs[i].items.len));
        try put(out, gpa, u32, macho.flags(@fromBackingInt(@intCast(i))));
        try put(out, gpa, u32, 0);
        try put(out, gpa, u32, 0);
        try put(out, gpa, u32, 0);
    }
    // LC_BUILD_VERSION.
    try put(out, gpa, u32, macho.lc_build_version);
    try put(out, gpa, u32, macho.build_version_size);
    try put(out, gpa, u32, macho.platform_macos);
    try put(out, gpa, u32, m.target.macos_min);
    try put(out, gpa, u32, m.target.macos_min); // sdk
    try put(out, gpa, u32, 0); // ntools
    // LC_SYMTAB.
    try put(out, gpa, u32, macho.lc_symtab);
    try put(out, gpa, u32, macho.symtab_size);
    try put(out, gpa, u32, @intCast(symoff));
    try put(out, gpa, u32, @intCast(nsyms));
    try put(out, gpa, u32, @intCast(stroff));
    try put(out, gpa, u32, @intCast(strtab.items.len));
    // LC_DYSYMTAB.
    try put(out, gpa, u32, macho.lc_dysymtab);
    try put(out, gpa, u32, macho.dysymtab_size);
    try put(out, gpa, u32, 0);
    try put(out, gpa, u32, ord.nlocal);
    try put(out, gpa, u32, ord.nlocal);
    try put(out, gpa, u32, ord.ndefined);
    try put(out, gpa, u32, ord.nlocal + ord.ndefined);
    try put(out, gpa, u32, @intCast(nsyms - ord.nlocal - ord.ndefined));
    try out.appendNTimes(gpa, 0, macho.dysymtab_size - 8 - 6 * 4);
    // Section data.
    for (0..num_sections) |i| {
        if (i == @backingInt(SectionKind.bss)) continue;
        try out.appendNTimes(gpa, 0, file_offs[i] - out.items.len);
        try out.appendSlice(gpa, contents[i]);
    }
    try out.appendNTimes(gpa, 0, std.mem.alignForward(usize, out.items.len, 8) - out.items.len);
    // Relocations (extern: against the symbol-table index).
    for (0..num_sections) |i| {
        std.debug.assert(out.items.len == reloffs[i]);
        for (m.relocs[i].items) |r| {
            const inf = macho.info(r.kind, m.target.arch);
            try put(out, gpa, i32, std.math.cast(i32, r.at) orelse return error.ObjectTooLarge);
            // DWARF: against the target's section (from 1), not extern.
            const local = dwarf.isSection(@fromBackingInt(@intCast(i)));
            const target: u32 = if (local) secidx[@backingInt(m.symbols.items[r.sym].section.?)] else ord.index[r.sym];
            const word: u32 = target | (@as(u32, @intFromBool(inf.pcrel)) << 24) | (@as(u32, inf.len) << 25) | (@as(u32, @intFromBool(!local)) << 27) | (@as(u32, inf.type) << 28);
            try put(out, gpa, u32, word);
        }
    }
    try out.appendNTimes(gpa, 0, symoff - out.items.len);
    // nlist_64 entries.
    for (ord.order, 0..) |si, i| {
        const s = m.symbols.items[si];
        try put(out, gpa, u32, strx[i]);
        if (s.section) |k| {
            const ext: u8 = if (s.binding == .local) 0 else macho.n_ext | @as(u8, if (s.hidden) macho.n_pext else 0);
            try out.append(gpa, macho.n_sect | ext);
            try out.append(gpa, @intCast(secidx[@backingInt(k)]));
            try put(out, gpa, u16, if (s.binding == .weak) macho.n_weak_def else 0);
            try put(out, gpa, u64, addrs[@backingInt(k)] + s.offset);
        } else {
            try out.append(gpa, macho.n_ext);
            try out.append(gpa, 0);
            try put(out, gpa, u16, 0);
            try put(out, gpa, u64, 0);
        }
    }
    try out.appendSlice(gpa, strtab.items);
}

// ---- tests -----------------------------------------------------------------------------
const t = std.testing;

fn sample(target: Target) !Module {
    var m = Module.init(t.allocator, target);
    errdefer m.deinit();
    const main = try m.symbol("main");
    const puts = try m.symbol("puts");
    const msg = try m.symbol("msg");
    const tbl = try m.symbol("table");
    const zero = try m.symbol("zeros");
    const code: []const u8 = if (target.arch == .x86_64) &.{ 0xE8, 0, 0, 0, 0, 0xC3 } else &.{ 0, 0, 0, 0x94, 0xC0, 0x03, 0x5F, 0xD6 };
    const relocs: []const Reloc = if (target.arch == .x86_64) &.{.{ .at = 1, .kind = .x86_branch32, .sym = 0, .addend = -4 }} else &.{.{ .at = 0, .kind = .a64_call26, .sym = 0 }};
    try m.addCode(main, .global, code, relocs, &.{puts});
    try m.addData(msg, .local, .rodata, "hi\x00", 1, &.{});
    try m.addData(tbl, .global, .relro, &(@as([8]u8, @splat(0)) ++ @as([8]u8, @splat(0))), 8, &.{ .{ .at = 0, .sym = msg }, .{ .at = 8, .sym = main, .addend = 2 } });
    try m.addBss(zero, .local, 64, 16);
    const w = try m.symbol("weakfn");
    try m.addCode(w, .weak, code[code.len - 4 ..], &.{}, &.{});
    m.hide(w);
    return m;
}

test "object: a relocation offset near the integer limit is rejected" {
    var m = Module.init(t.allocator, .{ .format = .elf, .arch = .x86_64 });
    defer m.deinit();
    const f = try m.symbol("f");
    const g = try m.symbol("g");
    const d = try m.symbol("d");
    const code = [_]u8{ 0xE8, 0, 0, 0, 0, 0xC3 };
    const far: Reloc = .{ .at = std.math.maxInt(u32) - 1, .kind = .x86_branch32, .sym = 0, .addend = -4 };
    try t.expectError(error.BadRelocation, m.addCode(f, .global, &code, &.{far}, &.{g}));
    const zero: [8]u8 = @splat(0);
    try t.expectError(error.BadRelocation, m.addData(d, .global, .data, &zero, 8, &.{.{ .at = std.math.maxInt(u64) - 3, .sym = g }}));
    // Nothing was defined by the failed calls.
    try m.addCode(f, .global, &code, &.{.{ .at = 1, .kind = .x86_branch32, .sym = 0, .addend = -4 }}, &.{g});
    try m.addData(d, .global, .data, &zero, 8, &.{.{ .at = 0, .sym = g }});
}

test "object: a TLS general dynamic relocation needs its call field inside the code" {
    var m = Module.init(t.allocator, .{ .format = .elf, .arch = .x86_64 });
    defer m.deinit();
    const f = try m.symbol("f");
    const h = try m.symbol("h");
    const v = try m.symbol("v");
    // lea rdi, [rip + v@TLSGD]; data16 data16 rex.W call __tls_get_addr@PLT
    const seq = [_]u8{ 0x66, 0x48, 0x8D, 0x3D, 0, 0, 0, 0, 0x66, 0x66, 0x48, 0xE8, 0, 0, 0, 0 };
    const gd: Reloc = .{ .at = 4, .kind = .x86_tlsgd_pcrel32, .sym = 0, .addend = -4 };
    // Only the `lea`: the call's relocation would land in the next function.
    try t.expectError(error.BadRelocation, m.addCode(f, .global, seq[0..8], &.{gd}, &.{v}));
    try t.expectEqual(@as(usize, 0), m.relocs[@backingInt(SectionKind.text)].items.len);
    try m.addCode(h, .global, &seq, &.{gd}, &.{v});
    const rs = m.relocs[@backingInt(SectionKind.text)].items;
    try t.expectEqual(@as(usize, 2), rs.len);
    try t.expectEqual(@as(u64, 12), rs[1].at - m.symbols.items[h].offset);
}

test "object: ELF64 relocatable layout (x86-64 and AArch64)" {
    for ([_]Arch{ .x86_64, .aarch64 }) |arch| {
        var m = try sample(.{ .format = .elf, .arch = arch });
        defer m.deinit();
        const o = try m.write(t.allocator);
        defer t.allocator.free(o);
        try t.expectEqualSlices(u8, &.{ 0x7F, 'E', 'L', 'F', 2, 1 }, o[0..6]);
        try t.expectEqual(@as(u16, elf.et_rel), std.mem.readInt(u16, o[16..18], .little));
        try t.expectEqual(@as(u16, if (arch == .x86_64) elf.em_x86_64 else elf.em_aarch64), std.mem.readInt(u16, o[18..20], .little));
        const shoff = std.mem.readInt(u64, o[40..48], .little);
        const shnum = std.mem.readInt(u16, o[60..62], .little);
        try t.expect(shoff + @as(u64, shnum) * elf.shdr_size == o.len);
        // Every section lies in the file; one SHT_RELA per section with relocations (text, relro).
        var nrela: u32 = 0;
        for (0..shnum) |i| {
            const h = o[shoff + i * elf.shdr_size ..][0..elf.shdr_size];
            const ty = std.mem.readInt(u32, h[4..8], .little);
            const off = std.mem.readInt(u64, h[24..32], .little);
            const size = std.mem.readInt(u64, h[32..40], .little);
            if (ty != elf.sht_nobits) try t.expect(off + size <= o.len);
            if (ty == elf.sht_rela) nrela += 1;
            if (ty == elf.sht_symtab) {
                // `weakfn` is STB_WEAK and STV_HIDDEN; locals come first (`sh_info`).
                const link = std.mem.readInt(u32, h[40..44], .little);
                const sh_info = std.mem.readInt(u32, h[44..48], .little);
                const strh = o[shoff + link * elf.shdr_size ..][0..elf.shdr_size];
                const stroff = std.mem.readInt(u64, strh[24..32], .little);
                var found = false;
                for (0..size / elf.sym_size) |k| {
                    const e = o[off + k * elf.sym_size ..][0..elf.sym_size];
                    const name = std.mem.sliceTo(o[stroff + std.mem.readInt(u32, e[0..4], .little) ..], 0);
                    if (k != 0) try t.expectEqual(k < sh_info, e[4] >> 4 == elf.stb_local);
                    if (std.mem.eql(u8, name, "weakfn")) {
                        try t.expectEqual(elf.stb_weak, e[4] >> 4);
                        try t.expectEqual(elf.stv_hidden, e[5]);
                        found = true;
                    }
                }
                try t.expect(found);
            }
        }
        try t.expectEqual(2, nrela);
    }
}

test "object: Mach-O 64 relocatable layout (arm64 and x86-64)" {
    for ([_]Arch{ .aarch64, .x86_64 }) |arch| {
        var m = try sample(.{ .format = .macho, .arch = arch });
        defer m.deinit();
        const o = try m.write(t.allocator);
        defer t.allocator.free(o);
        try t.expectEqual(@as(u32, macho.mh_magic_64), std.mem.readInt(u32, o[0..4], .little));
        try t.expectEqual(@as(u32, macho.mh_object), std.mem.readInt(u32, o[12..16], .little));
        try t.expectEqual(@as(u32, 4), std.mem.readInt(u32, o[16..20], .little));
        // Symbol order: locals (msg, zeros), defined globals (main, table), undefined (puts).
        const lc_symtab_at = macho.header_size + macho.segment_size + macho.section_size * num_base_sections + macho.build_version_size;
        try t.expectEqual(@as(u32, macho.lc_symtab), std.mem.readInt(u32, o[lc_symtab_at..][0..4], .little));
        const symoff = std.mem.readInt(u32, o[lc_symtab_at + 8 ..][0..4], .little);
        const stroff = std.mem.readInt(u32, o[lc_symtab_at + 16 ..][0..4], .little);
        const want = [_][]const u8{ "_msg", "_zeros", "_main", "_table", "_weakfn", "_puts" };
        for (want, 0..) |w, i| {
            const nl = o[symoff + i * macho.nlist_size ..][0..macho.nlist_size];
            const sx = std.mem.readInt(u32, nl[0..4], .little);
            const name = std.mem.sliceTo(o[stroff + sx ..], 0);
            try t.expectEqualStrings(w, name);
            if (std.mem.eql(u8, w, "_weakfn")) {
                try t.expectEqual(macho.n_sect | macho.n_ext | macho.n_pext, nl[4]);
                try t.expectEqual(@as(u16, macho.n_weak_def), std.mem.readInt(u16, nl[6..8], .little));
            }
        }
        // The implicit addend of `table[1]` (main + 2).
        try t.expect(std.mem.indexOf(u8, o, &.{ 2, 0, 0, 0, 0, 0, 0, 0 }) != null);
    }
}

test "object: duplicate definitions and bad relocations are refused" {
    var m = Module.init(t.allocator, .{ .format = .elf, .arch = .x86_64 });
    defer m.deinit();
    const f = try m.symbol("f");
    try m.addCode(f, .global, &.{0xC3}, &.{}, &.{});
    try t.expectError(error.DuplicateSymbol, m.addCode(f, .global, &.{0xC3}, &.{}, &.{}));
    const g = try m.symbol("g");
    try t.expectError(error.BadRelocation, m.addCode(g, .global, &.{ 0xE8, 0, 0 }, &.{.{ .at = 1, .kind = .x86_branch32, .sym = 0 }}, &.{f}));
    const h = try m.symbol("h");
    try t.expectError(error.UnsupportedRelocation, m.addCode(h, .global, &.{ 0, 0, 0, 0x94 }, &.{.{ .at = 0, .kind = .a64_call26, .sym = 0 }}, &.{f}));
}

const pad_src =
    \\func guarded 2
    \\personality @pers
    \\e:
    \\  v2 = call *v0 v1 unwind pad
    \\  v3 = call *v0 v2
    \\  ret v3
    \\pad:
    \\  v4 = landingpad.catch
    \\  v5 = call @resume v4
    \\  ret v5
;

/// Section header `name` of an ELF object: (offset, size, type).
fn elfSection(o: []const u8, name: []const u8) ?struct { u64, u64, u32 } {
    const shoff = std.mem.readInt(u64, o[40..48], .little);
    const shnum = std.mem.readInt(u16, o[60..62], .little);
    const shstrndx = std.mem.readInt(u16, o[62..64], .little);
    const strs = std.mem.readInt(u64, o[shoff + @as(u64, shstrndx) * elf.shdr_size + 24 ..][0..8], .little);
    for (0..shnum) |i| {
        const h = o[shoff + i * elf.shdr_size ..][0..elf.shdr_size];
        const n = std.mem.sliceTo(o[strs + std.mem.readInt(u32, h[0..4], .little) ..], 0);
        if (std.mem.eql(u8, n, name)) return .{ std.mem.readInt(u64, h[24..32], .little), std.mem.readInt(u64, h[32..40], .little), std.mem.readInt(u32, h[4..8], .little) };
    }
    return null;
}

/// The architectures `addFunc` compiles for on this host (the x86-64 Compiler follows the host's calling-convention
/// family, so a Windows host has only AArch64).
const func_arches: []const Arch = if (@import("builtin").os.tag == .windows) &.{.aarch64} else &.{ .x86_64, .aarch64 };

test "object: unwind tables and LSDAs (ELF)" {
    for (func_arches) |arch| {
        var m = Module.init(t.allocator, .{ .format = .elf, .arch = arch });
        defer m.deinit();
        var f = try ir.parse(t.allocator, pad_src);
        defer f.deinit();
        try m.addFunc(t.allocator, &f, try m.symbol("guarded"), .global);
        const o = try m.write(t.allocator);
        defer t.allocator.free(o);
        const eh = elfSection(o, ".eh_frame").?;
        try t.expectEqual(@as(u32, if (arch == .x86_64) elf.sht_x86_64_unwind else elf.sht_progbits), eh[2]);
        // One CIE ("zPLR") and one FDE, each padded to 8 bytes.
        const sec = o[eh[0]..][0..eh[1]];
        try t.expectEqualStrings("zPLR", std.mem.sliceTo(sec[9..], 0));
        const cie_len = std.mem.readInt(u32, sec[0..4], .little) + 4;
        try t.expect(cie_len % 8 == 0 and cie_len < sec.len);
        try t.expectEqual(eh[1], cie_len + std.mem.readInt(u32, sec[cie_len..][0..4], .little) + 4);
        // The CIE pointer of the FDE leads back to offset 0.
        try t.expectEqual(cie_len + 4, std.mem.readInt(u32, sec[cie_len + 4 ..][0..4], .little));
        try t.expect(elfSection(o, ".rela.eh_frame") != null);
        // The LSDA: catch-all type table, two call sites (a pad, then none).
        const lsda = elfSection(o, ".gcc_except_table").?;
        const l = o[lsda[0]..][0..lsda[1]];
        try t.expectEqual(unwind.eh_pe.omit, l[0]);
        try t.expectEqual(unwind.eh_pe.absptr, l[1]);
        try t.expectEqual(unwind.eh_pe.uleb128, l[3]);
        // Three 4-byte records: the call with the pad, then the calls after it and in the pad.
        try t.expectEqual(@as(u8, 12), l[4]);
        try t.expect(l[7] != 0 and l[8] == 1); // pad, catch action
        try t.expect(l[11] == 0 and l[12] == 0 and l[15] == 0 and l[16] == 0); // no pad, no action
    }
}

test "object: compact unwind entries (Mach-O)" {
    for (func_arches) |arch| {
        var m = Module.init(t.allocator, .{ .format = .macho, .arch = arch });
        defer m.deinit();
        var f = try ir.parse(t.allocator, pad_src);
        defer f.deinit();
        try m.addFunc(t.allocator, &f, try m.symbol("guarded"), .global);
        var leaf = try ir.parse(t.allocator, "func leaf 1\ne:\n  ret v0\n");
        defer leaf.deinit();
        try m.addFunc(t.allocator, &leaf, try m.symbol("leaf"), .local);
        const cu = m.bytes[@backingInt(SectionKind.compact_unwind)].items;
        try t.expectEqual(@as(usize, 2 * Module.compact_entry), cu.len);
        const enc0 = std.mem.readInt(u32, cu[12..16], .little);
        const enc1 = std.mem.readInt(u32, cu[Module.compact_entry + 12 ..][0..4], .little);
        try t.expect(enc0 & unwind.compact.has_lsda != 0);
        try t.expectEqual(if (arch == .x86_64) unwind.compact.x64_stack_immd | 1 << unwind.compact.x64_size_shift else unwind.compact.a64_frameless, enc1);
        // Function, personality and LSDA relocations of the first entry; the function only.
        try t.expectEqual(@as(usize, 4), m.relocs[@backingInt(SectionKind.compact_unwind)].items.len);
        const o = try m.write(t.allocator);
        defer t.allocator.free(o);
        try t.expect(std.mem.indexOf(u8, o, "__compact_unwind") != null);
        try t.expect(std.mem.indexOf(u8, o, "__gcc_except_tab") != null);
        // No ELF unwind sections in a Mach-O object.
        try t.expect(std.mem.indexOf(u8, o, "__eh_frame") == null);
    }
}

/// Rows (address, file, line) of a DWARF 4 line program with standard opcodes only (what
/// `dwarf.emit` writes), and the end addresses of its sequences.
fn decodeLines(sec: []const u8, rows: *std.ArrayList([4]u64), ends: *std.ArrayList(u64)) !void {
    const unit_end = 4 + std.mem.readInt(u32, sec[0..4], .little);
    const header_end = 10 + std.mem.readInt(u32, sec[6..10], .little);
    var i: usize = header_end;
    var addr: u64 = 0;
    var file: u64 = 1;
    var line: i64 = 1;
    var column: u64 = 0;
    const Leb = struct {
        fn u(s: []const u8, p: *usize) u64 {
            var r: u64 = 0;
            var sh: u6 = 0;
            while (true) {
                const b = s[p.*];
                p.* += 1;
                r |= @as(u64, b & 0x7F) << sh;
                if (b & 0x80 == 0) return r;
                sh += 7;
            }
        }
        fn s_(s: []const u8, p: *usize) i64 {
            var r: i64 = 0;
            var sh: u6 = 0;
            while (true) {
                const b = s[p.*];
                p.* += 1;
                r |= @as(i64, b & 0x7F) << sh;
                sh += 7;
                if (b & 0x80 == 0) {
                    if (b & 0x40 != 0 and sh < 64) r |= @as(i64, -1) << sh;
                    return r;
                }
            }
        }
    };
    while (i < unit_end) {
        const op = sec[i];
        i += 1;
        switch (op) {
            0 => {
                const len = Leb.u(sec, &i);
                const sub = sec[i];
                if (sub == dwarf.lne_set_address) {
                    addr = std.mem.readInt(u64, sec[i + 1 ..][0..8], .little);
                } else if (sub == dwarf.lne_end_sequence) {
                    try ends.append(t.allocator, addr);
                    addr = 0;
                    file = 1;
                    line = 1;
                    column = 0;
                } else return error.BadOpcode;
                i += len;
            },
            dwarf.lns_copy => try rows.append(t.allocator, .{ addr, file, @intCast(line), column }),
            dwarf.lns_set_column => column = Leb.u(sec, &i),
            dwarf.lns_advance_pc => addr += Leb.u(sec, &i),
            dwarf.lns_advance_line => line += Leb.s_(sec, &i),
            dwarf.lns_set_file => file = Leb.u(sec, &i),
            else => return error.BadOpcode,
        }
    }
}

test "object: thread-local variables and their access sequences" {
    const src =
        \\func bump 0
        \\e:
        \\  v0 = tlsaddr @tv
        \\  v1 = load v0 0
        \\  ret v1
        \\
    ;
    for ([_]Format{ .elf, .macho }) |format| for (func_arches) |arch| {
        var m = Module.init(t.allocator, .{ .format = format, .arch = arch });
        defer m.deinit();
        var f = try ir.parse(t.allocator, src);
        defer f.deinit();
        try m.addFunc(t.allocator, &f, try m.symbol("bump"), .global);
        const tv = try m.symbol("tv");
        try m.addTls(tv, .global, &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, 8, &.{});
        try t.expectError(error.DuplicateSymbol, m.addTls(tv, .global, &.{0}, 1, &.{}));
        var kinds: std.ArrayList(RelocKind) = .empty;
        defer kinds.deinit(t.allocator);
        for (m.relocs[@backingInt(SectionKind.text)].items) |r| try kinds.append(t.allocator, r.kind);
        const want: []const RelocKind = switch (format) {
            .elf => if (arch == .x86_64) &.{ .x86_tlsgd_pcrel32, .x86_branch32 } else &.{ .a64_tlsdesc_page21, .a64_tlsdesc_ld64_lo12, .a64_tlsdesc_add_lo12, .a64_tlsdesc_call },
            .macho => if (arch == .x86_64) &.{.x86_tlv_pcrel32} else &.{ .a64_tlvp_page21, .a64_tlvp_pageoff12 },
        };
        try t.expectEqualSlices(RelocKind, want, kinds.items);
        const o = try m.write(t.allocator);
        defer t.allocator.free(o);
        switch (format) {
            .elf => {
                const td = elfSection(o, ".tdata").?;
                try t.expectEqualSlices(u8, &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, o[td[0]..][0..8]);
                try t.expectEqual(SectionKind.tdata, m.symbols.items[tv].section.?);
                if (arch == .x86_64) try t.expect(m.by_name.get("__tls_get_addr") != null);
            },
            .macho => {
                // The descriptor (thunk, key, value) holds the variable's symbol; the value is local.
                try t.expectEqual(SectionKind.tvars, m.symbols.items[tv].section.?);
                const init_sym = m.by_name.get("tv$tlv$init").?;
                try t.expectEqual(Binding.local, m.symbols.items[init_sym].binding);
                const rs = m.relocs[@backingInt(SectionKind.tvars)].items;
                try t.expectEqual(@as(usize, 2), rs.len);
                try t.expectEqual(m.by_name.get("_tlv_bootstrap").?, rs[0].sym);
                try t.expectEqual(init_sym, rs[1].sym);
                try t.expect(std.mem.indexOf(u8, o, "__thread_vars") != null and std.mem.indexOf(u8, o, "__thread_data") != null);
            },
        }
    };
    // A sequence of one format is refused in the other.
    var m = Module.init(t.allocator, .{ .format = .elf, .arch = .aarch64 });
    defer m.deinit();
    const s = try m.symbol("x");
    try t.expectError(error.UnsupportedRelocation, m.addCode(s, .global, &.{ 0, 0, 0, 0 }, &.{.{ .at = 0, .kind = .a64_tlvp_page21, .sym = 0 }}, &.{s}));
}

test "object: initializers in .init_array and __mod_init_func" {
    const src =
        \\func init 0
        \\e:
        \\  v0 = const 0
        \\  ret v0
        \\
    ;
    for ([_]Format{ .elf, .macho }) |format| for (func_arches) |arch| {
        var m = Module.init(t.allocator, .{ .format = format, .arch = arch });
        defer m.deinit();
        var f = try ir.parse(t.allocator, src);
        defer f.deinit();
        const init = try m.symbol("init");
        try m.addFunc(t.allocator, &f, init, .local);
        const entry = try m.symbol("entry");
        try m.addData(entry, .local, .init_array, &(@as([8]u8, @splat(0))), 8, &.{.{ .at = 0, .sym = init }});
        try t.expectEqual(SectionKind.init_array, m.symbols.items[entry].section.?);
        const o = try m.write(t.allocator);
        defer t.allocator.free(o);
        switch (format) {
            .elf => {
                const off, const size, const typ = elfSection(o, ".init_array").?;
                _ = off;
                try t.expectEqual(@as(u64, 8), size);
                try t.expectEqual(elf.sht_init_array, typ);
                try t.expect(elfSection(o, ".rela.init_array") != null);
            },
            .macho => {
                // section_64: the names, then addr, size, offset, align, reloff, nreloc and flags.
                const at = std.mem.indexOf(u8, o, "__mod_init_func\x00").?;
                try t.expectEqualStrings("__DATA", std.mem.sliceTo(o[at + 16 ..][0..16], 0));
                try t.expectEqual(@as(u64, 8), std.mem.readInt(u64, o[at + 40 ..][0..8], .little));
                try t.expectEqual(@as(u32, 1), std.mem.readInt(u32, o[at + 60 ..][0..4], .little));
                try t.expectEqual(macho.s_mod_init_func_pointers, std.mem.readInt(u32, o[at + 64 ..][0..4], .little));
            },
        }
    };
}

test "object: DWARF line tables" {
    const src =
        \\func f 2
        \\e:
        \\  loc "src/a.rs" 10
        \\  v2 = add v0 v1
        \\  loc "src/a.rs" 12 5
        \\  v3 = call @g v2
        \\  loc "src/b.rs" 3
        \\  v4 = mul v3 v2
        \\  ret v4
        \\
    ;
    for ([_]Format{ .elf, .macho }) |format| for (func_arches) |arch| {
        var m = Module.init(t.allocator, .{ .format = format, .arch = arch });
        defer m.deinit();
        m.debug = .{ .name = "a.rs", .comp_dir = "/work", .language = dwarf.lang_rust };
        var f = try ir.parse(t.allocator, src);
        defer f.deinit();
        try m.addFunc(t.allocator, &f, try m.symbol("f"), .global);
        try m.addFunc(t.allocator, &f, try m.symbol("f2"), .local);
        const o = try m.write(t.allocator);
        defer t.allocator.free(o);
        // Writing does not change the module.
        const o2 = try m.write(t.allocator);
        defer t.allocator.free(o2);
        try t.expectEqualSlices(u8, o, o2);
        try t.expectEqual(@as(usize, 0), m.bytes[@backingInt(SectionKind.debug_line)].items.len);
        if (format == .elf) {
            const dl = elfSection(o, ".debug_line").?;
            try t.expect(elfSection(o, ".rela.debug_info") != null);
            try t.expect(elfSection(o, ".rela.debug_line") != null);
            try t.expect(elfSection(o, ".debug_abbrev") != null and elfSection(o, ".debug_ranges") != null);
            var rows: std.ArrayList([4]u64) = .empty;
            defer rows.deinit(t.allocator);
            var ends: std.ArrayList(u64) = .empty;
            defer ends.deinit(t.allocator);
            try decodeLines(o[dl[0]..][0..dl[1]], &rows, &ends);
            // Two sequences (one per function) of three rows: a.rs:10, a.rs:12:5, b.rs:3.
            try t.expectEqual(@as(usize, 2), ends.items.len);
            try t.expectEqual(@as(usize, 6), rows.items.len);
            for (0..2) |s| {
                const r = rows.items[3 * s ..][0..3];
                try t.expectEqual([4]u64{ r[0][0], 1, 10, 0 }, r[0]);
                try t.expect(r[1][0] > r[0][0] and r[2][0] > r[1][0]);
                try t.expectEqual([2]u64{ 12, 5 }, [2]u64{ r[1][2], r[1][3] });
                try t.expectEqual([3]u64{ 2, 3, 0 }, [3]u64{ r[2][1], r[2][2], r[2][3] });
                try t.expect(ends.items[s] > r[2][0]);
            }
            const info = elfSection(o, ".debug_info").?;
            try t.expect(std.mem.indexOf(u8, o[info[0]..][0..info[1]], "/work\x00") != null);
        } else {
            try t.expect(std.mem.indexOf(u8, o, "__debug_line") != null);
            try t.expect(std.mem.indexOf(u8, o, "__DWARF") != null);
            try t.expect(std.mem.indexOf(u8, o, "src/b.rs\x00") != null);
        }
    };
}
