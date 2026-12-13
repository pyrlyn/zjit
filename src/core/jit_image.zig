//! An executable image: code and data in one mapping, the data right after the code.
//!
//! A loader that links relocatable objects in memory (a JIT linker) needs its code and its data
//! close together: AArch64 `adrp` reaches ±4 GiB, unwind tables and `__eh_frame` hold 32-bit
//! deltas. Separate `JitRuntime` mappings land wherever the system puts them. An `Image` is one
//! reservation: the code part executable, the data part read-write, never both.
//!
//! W^X per host:
//! - macOS/arm64: the whole range is mapped `MAP_JIT`, then the data part is replaced by an
//!   ordinary read-write mapping (`MAP_FIXED`). The code is written inside the calling thread's
//!   `pthread_jit_write_protect_np(0)` window; other threads keep executing it.
//! - other POSIX hosts: mapped read-write; `endWrite` makes the code part read-execute.
//! - Windows: `VirtualAlloc` read-write; `endWrite` makes the code part execute-read.
//! Outside macOS/arm64 the code is not executable between `beginWrite` and `endWrite`.
//!
//! Fresh memory is zero: `udf #0` on AArch64. Fill unused code with `JitRuntime.fillTrap`.
const std = @import("std");
const builtin = @import("builtin");
const rt = @import("jit_runtime.zig");

extern "c" fn mmap(addr: ?*anyopaque, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) ?*anyopaque;
extern "c" fn munmap(addr: *anyopaque, len: usize) c_int;
extern "c" fn mprotect(addr: *anyopaque, len: usize, prot: c_int) c_int;
extern "c" fn pthread_jit_write_protect_np(enabled: c_int) void;
extern "c" fn sys_icache_invalidate(start: *anyopaque, len: usize) void;
extern "c" fn __clear_cache(start: *anyopaque, end: *anyopaque) void;

const is_windows = builtin.os.tag == .windows;
const is_darwin = builtin.os.tag.isDarwin();
const use_map_jit = is_darwin and builtin.cpu.arch == .aarch64;
const needs_icache_flush = switch (builtin.cpu.arch) {
    .aarch64, .riscv64, .riscv32 => true,
    else => false,
};

const PROT_READ = 1;
const PROT_WRITE = 2;
const PROT_EXEC = 4;
const MAP_PRIVATE = 0x02;
const MAP_FIXED = 0x10;
const MAP_ANON: c_int = if (is_darwin) 0x1000 else 0x20;
const MAP_JIT = 0x800;
const MAP_FAILED: usize = std.math.maxInt(usize);

const MEM_COMMIT = 0x1000;
const MEM_RESERVE = 0x2000;
const MEM_RELEASE = 0x8000;
const PAGE_READWRITE = 0x04;
const PAGE_EXECUTE_READ = 0x20;
extern "kernel32" fn VirtualAlloc(addr: ?*anyopaque, size: usize, kind: u32, protect: u32) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn VirtualFree(addr: *anyopaque, size: usize, kind: u32) callconv(.winapi) i32;
extern "kernel32" fn VirtualProtect(addr: *anyopaque, size: usize, protect: u32, old: *u32) callconv(.winapi) i32;
extern "kernel32" fn FlushInstructionCache(process: *anyopaque, addr: ?*const anyopaque, size: usize) callconv(.winapi) i32;
extern "kernel32" fn GetCurrentProcess() callconv(.winapi) *anyopaque;

pub const Error = rt.Error;

/// Both parts start at a multiple of this (16 KiB: Apple arm64 pages, four x86 pages; more
/// where the target's pages may be larger, so `endWrite` protects whole pages).
pub const page: usize = @max(16384, std.heap.page_size_max);
/// What `mmap` and `VirtualAlloc` promise: the smallest page of the target.
const map_align = std.heap.page_size_min;

pub const Image = struct {
    /// The code part, then the data part, contiguous.
    mem: []align(map_align) u8,
    code_len: usize,

    pub fn code(self: Image) []align(map_align) u8 {
        return self.mem[0..self.code_len];
    }

    pub fn data(self: Image) []align(map_align) u8 {
        return @alignCast(self.mem[self.code_len..]);
    }

    /// Makes the code writable for the calling thread (macOS/arm64) or the process (elsewhere).
    pub fn beginWrite(self: Image) Error!void {
        if (self.code_len == 0) return;
        if (use_map_jit) {
            pthread_jit_write_protect_np(0);
        } else if (is_windows) {
            var old: u32 = 0;
            if (VirtualProtect(self.mem.ptr, self.code_len, PAGE_READWRITE, &old) == 0) return error.ProtectFailed;
        } else if (mprotect(self.mem.ptr, self.code_len, PROT_READ | PROT_WRITE) != 0) return error.ProtectFailed;
    }

    /// Makes the code executable again and flushes the instruction cache over all of it.
    pub fn endWrite(self: Image) Error!void {
        if (self.code_len == 0) return;
        if (use_map_jit) {
            pthread_jit_write_protect_np(1);
        } else if (is_windows) {
            var old: u32 = 0;
            if (VirtualProtect(self.mem.ptr, self.code_len, PAGE_EXECUTE_READ, &old) == 0) return error.ProtectFailed;
        } else if (mprotect(self.mem.ptr, self.code_len, PROT_READ | PROT_EXEC) != 0) return error.ProtectFailed;
        if (is_windows) {
            _ = FlushInstructionCache(GetCurrentProcess(), self.mem.ptr, self.code_len);
        } else if (is_darwin) {
            sys_icache_invalidate(self.mem.ptr, self.code_len);
        } else if (needs_icache_flush) {
            __clear_cache(self.mem.ptr, self.mem.ptr + self.code_len);
        }
    }

    pub fn release(self: Image) void {
        if (is_windows) _ = VirtualFree(self.mem.ptr, 0, MEM_RELEASE) else _ = munmap(self.mem.ptr, self.mem.len);
    }
};

/// Maps an image of at least `code_len` bytes of code followed by at least `data_len` bytes of
/// data, both zero. The code is writable until the first `endWrite`.
pub fn allocImage(code_len: usize, data_len: usize) Error!Image {
    const limit = std.math.maxInt(isize) / 2 - page;
    if (code_len > limit or data_len > limit) return error.MapFailed;
    const code_size = std.mem.alignForward(usize, code_len, page);
    const size = code_size + std.mem.alignForward(usize, data_len, page);
    if (size == 0) return error.MapFailed;
    const p: *anyopaque = if (is_windows)
        VirtualAlloc(null, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) orelse return error.MapFailed
    else blk: {
        const flags: c_int = MAP_PRIVATE | MAP_ANON | (if (use_map_jit) MAP_JIT else 0);
        const prot: c_int = if (use_map_jit) PROT_READ | PROT_WRITE | PROT_EXEC else PROT_READ | PROT_WRITE;
        const ptr = mmap(null, size, prot, flags, -1, 0) orelse return error.MapFailed;
        if (@intFromPtr(ptr) == MAP_FAILED) return error.MapFailed;
        break :blk ptr;
    };
    const mem = @as([*]align(map_align) u8, @ptrCast(@alignCast(p)))[0..size];
    const image: Image = .{ .mem = mem, .code_len = code_size };
    errdefer image.release();
    // A `MAP_JIT` page is writable only inside a thread's write window, which would also make the
    // thread's view of the code non-executable: the data gets an ordinary mapping of its own.
    if (use_map_jit and size > code_size) {
        const at = mmap(mem.ptr + code_size, size - code_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
        if (at == null or @intFromPtr(at) != @intFromPtr(mem.ptr + code_size)) return error.MapFailed;
    }
    if (use_map_jit and code_size > 0) pthread_jit_write_protect_np(0);
    return image;
}

fn emitLoad(code: []u8) usize {
    switch (builtin.cpu.arch) {
        .aarch64 => {
            std.mem.writeInt(u32, code[0..4], 0xf9400000, .little); // ldr x0, [x0]
            std.mem.writeInt(u32, code[4..8], 0xd65f03c0, .little); // ret
            return 8;
        },
        .x86_64 => {
            const bytes = if (is_windows) [_]u8{ 0x48, 0x8b, 0x01, 0xc3 } else [_]u8{ 0x48, 0x8b, 0x07, 0xc3 }; // mov rax, [rcx|rdi]; ret
            @memcpy(code[0..4], &bytes);
            return 4;
        },
        else => return 0,
    }
}

test "image: code runs and reads the data next to it, both rewritable" {
    const image = try allocImage(100, 3 * page + 1);
    defer image.release();
    try std.testing.expectEqual(@as(usize, page), image.code().len);
    try std.testing.expectEqual(@as(usize, 4 * page), image.data().len);
    try std.testing.expectEqual(@intFromPtr(image.code().ptr) + page, @intFromPtr(image.data().ptr));
    const len = emitLoad(image.code());
    try image.endWrite();
    if (len == 0) return error.SkipZigTest;
    const load = @as(*const fn (*const u64) callconv(.c) u64, @ptrCast(image.code().ptr));
    const cell: *u64 = @ptrCast(image.data()[page..].ptr);
    cell.* = 42;
    try std.testing.expectEqual(@as(u64, 42), load(cell));
    // Data stays writable while the code runs; the code can be patched again.
    cell.* = 7;
    try std.testing.expectEqual(@as(u64, 7), load(cell));
    try image.beginWrite();
    @memset(image.code()[0..len], 0);
    _ = emitLoad(image.code());
    try image.endWrite();
    try std.testing.expectEqual(@as(u64, 7), load(cell));
}

test "image: code only, data only, and sizes that cannot be mapped" {
    const code_only = try allocImage(1, 0);
    defer code_only.release();
    try std.testing.expectEqual(@as(usize, 0), code_only.data().len);
    try code_only.endWrite();
    const data_only = try allocImage(0, 1);
    defer data_only.release();
    try std.testing.expectEqual(@as(usize, 0), data_only.code().len);
    data_only.data()[0] = 1;
    try data_only.endWrite();
    try std.testing.expectError(error.MapFailed, allocImage(0, 0));
    try std.testing.expectError(error.MapFailed, allocImage(std.math.maxInt(usize), 1));
}
