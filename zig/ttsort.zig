//! Zero-overhead Zig bindings for ttsort (constant-time SIMD sort).
//!
//! Dispatches at runtime across AVX-512, AVX2, SSE4.2, ARM64 SVE/NEON, RISC-V RVV 1.0,
//! WebAssembly SIMD128, and portable C99.
//!
//! Security model:
//! - Element values, keys, payload values, and compaction marks are secret; array lengths `n`,
//!   top-k counts `k`, and record sizes `elem_bytes` are public.
//! - Floating-point operations follow IEEE-754 totalOrder
//!   (-NaN < -Inf < -0.0 < +0.0 < +Inf < +NaN).
//! - Tie-breaking on equal keys in `sortKv`, `topkKv`, `argtopk`, and `argsort` is unstable;
//!   `compact` and `compactBytes` are stable.
//! - Input, output, and scratch slices must not overlap.

const std = @import("std");
const builtin = @import("builtin");

const topk_kv_32_32_elem_bytes: usize = 8;
const topk_kv_64_elem_bytes: usize = 16;

// C99 portable 128-bit integer layouts (little-endian word order: lo then hi).
const U128 = extern struct {
    lo: u64,
    hi: u64,
};

const I128 = extern struct {
    lo: u64,
    hi: i64,
};

comptime {
    if (@sizeOf(u128) != @sizeOf(U128) or @alignOf(u128) < @alignOf(U128)) {
        @compileError("u128 layout incompatible with ttsort_u128_t");
    }
    if (@sizeOf(i128) != @sizeOf(I128) or @alignOf(i128) < @alignOf(I128)) {
        @compileError("i128 layout incompatible with ttsort_i128_t");
    }
}

extern "c" fn ttsort_backend_name() [*:0]const u8;

extern "c" fn ttsort_int16(x: [*]i16, n: c_longlong) void;
extern "c" fn ttsort_int16_down(x: [*]i16, n: c_longlong) void;
extern "c" fn ttsort_uint16(x: [*]u16, n: c_longlong) void;
extern "c" fn ttsort_uint16_down(x: [*]u16, n: c_longlong) void;

extern "c" fn ttsort_int32(x: [*]i32, n: c_longlong) void;
extern "c" fn ttsort_int32_down(x: [*]i32, n: c_longlong) void;
extern "c" fn ttsort_uint32(x: [*]u32, n: c_longlong) void;
extern "c" fn ttsort_uint32_down(x: [*]u32, n: c_longlong) void;
extern "c" fn ttsort_float32(x: [*]f32, n: c_longlong) void;
extern "c" fn ttsort_float32_down(x: [*]f32, n: c_longlong) void;

extern "c" fn ttsort_int64(x: [*]i64, n: c_longlong) void;
extern "c" fn ttsort_int64_down(x: [*]i64, n: c_longlong) void;
extern "c" fn ttsort_uint64(x: [*]u64, n: c_longlong) void;
extern "c" fn ttsort_uint64_down(x: [*]u64, n: c_longlong) void;
extern "c" fn ttsort_float64(x: [*]f64, n: c_longlong) void;
extern "c" fn ttsort_float64_down(x: [*]f64, n: c_longlong) void;

extern "c" fn ttsort_uint128(x: [*]U128, n: c_longlong) void;
extern "c" fn ttsort_uint128_down(x: [*]U128, n: c_longlong) void;
extern "c" fn ttsort_int128(x: [*]I128, n: c_longlong) void;
extern "c" fn ttsort_int128_down(x: [*]I128, n: c_longlong) void;

extern "c" fn ttsort_int32_topk(x: [*]const i32, n: c_longlong, k: c_longlong, out: [*]i32) void;
extern "c" fn ttsort_int32_topk_largest(x: [*]const i32, n: c_longlong, k: c_longlong, out: [*]i32) void;
extern "c" fn ttsort_uint32_topk(x: [*]const u32, n: c_longlong, k: c_longlong, out: [*]u32) void;
extern "c" fn ttsort_uint32_topk_largest(x: [*]const u32, n: c_longlong, k: c_longlong, out: [*]u32) void;
extern "c" fn ttsort_float32_topk(x: [*]const f32, n: c_longlong, k: c_longlong, out: [*]f32) void;
extern "c" fn ttsort_float32_topk_largest(x: [*]const f32, n: c_longlong, k: c_longlong, out: [*]f32) void;
extern "c" fn ttsort_int64_topk(x: [*]const i64, n: c_longlong, k: c_longlong, out: [*]i64) void;
extern "c" fn ttsort_int64_topk_largest(x: [*]const i64, n: c_longlong, k: c_longlong, out: [*]i64) void;
extern "c" fn ttsort_uint64_topk(x: [*]const u64, n: c_longlong, k: c_longlong, out: [*]u64) void;
extern "c" fn ttsort_uint64_topk_largest(x: [*]const u64, n: c_longlong, k: c_longlong, out: [*]u64) void;
extern "c" fn ttsort_float64_topk(x: [*]const f64, n: c_longlong, k: c_longlong, out: [*]f64) void;
extern "c" fn ttsort_float64_topk_largest(x: [*]const f64, n: c_longlong, k: c_longlong, out: [*]f64) void;

extern "c" fn ttsort_kv_i32_u32(keys: [*]i32, vals: [*]u32, n: c_longlong) void;
extern "c" fn ttsort_kv_i32_u32_down(keys: [*]i32, vals: [*]u32, n: c_longlong) void;
extern "c" fn ttsort_kv_u32_u32(keys: [*]u32, vals: [*]u32, n: c_longlong) void;
extern "c" fn ttsort_kv_u32_u32_down(keys: [*]u32, vals: [*]u32, n: c_longlong) void;
extern "c" fn ttsort_kv_f32_u32(keys: [*]f32, vals: [*]u32, n: c_longlong) void;
extern "c" fn ttsort_kv_f32_u32_down(keys: [*]f32, vals: [*]u32, n: c_longlong) void;
extern "c" fn ttsort_kv_i64_u64(keys: [*]i64, vals: [*]u64, n: c_longlong) void;
extern "c" fn ttsort_kv_i64_u64_down(keys: [*]i64, vals: [*]u64, n: c_longlong) void;
extern "c" fn ttsort_kv_u64_u64(keys: [*]u64, vals: [*]u64, n: c_longlong) void;
extern "c" fn ttsort_kv_u64_u64_down(keys: [*]u64, vals: [*]u64, n: c_longlong) void;
extern "c" fn ttsort_kv_f32_u64(keys: [*]f32, vals: [*]u64, n: c_longlong) void;
extern "c" fn ttsort_kv_f32_u64_down(keys: [*]f32, vals: [*]u64, n: c_longlong) void;
extern "c" fn ttsort_kv_f64_u64(keys: [*]f64, vals: [*]u64, n: c_longlong) void;
extern "c" fn ttsort_kv_f64_u64_down(keys: [*]f64, vals: [*]u64, n: c_longlong) void;

extern "c" fn ttsort_topk_scratch_bytes(k: c_longlong, elem_bytes: usize) usize;
extern "c" fn ttsort_argsort_scratch_bytes(n: c_longlong, elem_bytes: usize) usize;

extern "c" fn ttsort_topk_kv_f32_u32(
    keys: [*]const f32,
    vals: [*]const u32,
    n: c_longlong,
    k: c_longlong,
    out_keys: [*]f32,
    out_vals: [*]u32,
    largest: c_int,
    scratch: ?*anyopaque,
    scratch_bytes: usize,
) void;
extern "c" fn ttsort_topk_kv_i32_u32(
    keys: [*]const i32,
    vals: [*]const u32,
    n: c_longlong,
    k: c_longlong,
    out_keys: [*]i32,
    out_vals: [*]u32,
    largest: c_int,
    scratch: ?*anyopaque,
    scratch_bytes: usize,
) void;
extern "c" fn ttsort_topk_kv_f32_u64(
    keys: [*]const f32,
    vals: [*]const u64,
    n: c_longlong,
    k: c_longlong,
    out_keys: [*]f32,
    out_vals: [*]u64,
    largest: c_int,
    scratch: ?*anyopaque,
    scratch_bytes: usize,
) void;
extern "c" fn ttsort_topk_kv_u64_u64(
    keys: [*]const u64,
    vals: [*]const u64,
    n: c_longlong,
    k: c_longlong,
    out_keys: [*]u64,
    out_vals: [*]u64,
    largest: c_int,
    scratch: ?*anyopaque,
    scratch_bytes: usize,
) void;
extern "c" fn ttsort_topk_kv_f64_u64(
    keys: [*]const f64,
    vals: [*]const u64,
    n: c_longlong,
    k: c_longlong,
    out_keys: [*]f64,
    out_vals: [*]u64,
    largest: c_int,
    scratch: ?*anyopaque,
    scratch_bytes: usize,
) void;

extern "c" fn ttsort_argtopk_i32(
    keys: [*]const i32,
    n: c_longlong,
    k: c_longlong,
    out_idx: [*]u64,
    largest: c_int,
    scratch: ?*anyopaque,
    scratch_bytes: usize,
) void;
extern "c" fn ttsort_argtopk_u32(
    keys: [*]const u32,
    n: c_longlong,
    k: c_longlong,
    out_idx: [*]u64,
    largest: c_int,
    scratch: ?*anyopaque,
    scratch_bytes: usize,
) void;
extern "c" fn ttsort_argtopk_f32(
    keys: [*]const f32,
    n: c_longlong,
    k: c_longlong,
    out_idx: [*]u64,
    largest: c_int,
    scratch: ?*anyopaque,
    scratch_bytes: usize,
) void;
extern "c" fn ttsort_argtopk_i64(
    keys: [*]const i64,
    n: c_longlong,
    k: c_longlong,
    out_idx: [*]u64,
    largest: c_int,
    scratch: ?*anyopaque,
    scratch_bytes: usize,
) void;
extern "c" fn ttsort_argtopk_u64(
    keys: [*]const u64,
    n: c_longlong,
    k: c_longlong,
    out_idx: [*]u64,
    largest: c_int,
    scratch: ?*anyopaque,
    scratch_bytes: usize,
) void;
extern "c" fn ttsort_argtopk_f64(
    keys: [*]const f64,
    n: c_longlong,
    k: c_longlong,
    out_idx: [*]u64,
    largest: c_int,
    scratch: ?*anyopaque,
    scratch_bytes: usize,
) void;

extern "c" fn ttsort_argsort_i32(
    keys: [*]const i32,
    n: c_longlong,
    out_idx: [*]u64,
    descending: c_int,
    scratch: ?*anyopaque,
    scratch_bytes: usize,
) void;
extern "c" fn ttsort_argsort_u32(
    keys: [*]const u32,
    n: c_longlong,
    out_idx: [*]u64,
    descending: c_int,
    scratch: ?*anyopaque,
    scratch_bytes: usize,
) void;
extern "c" fn ttsort_argsort_f32(
    keys: [*]const f32,
    n: c_longlong,
    out_idx: [*]u64,
    descending: c_int,
    scratch: ?*anyopaque,
    scratch_bytes: usize,
) void;
extern "c" fn ttsort_argsort_i64(
    keys: [*]const i64,
    n: c_longlong,
    out_idx: [*]u64,
    descending: c_int,
    scratch: ?*anyopaque,
    scratch_bytes: usize,
) void;
extern "c" fn ttsort_argsort_u64(
    keys: [*]const u64,
    n: c_longlong,
    out_idx: [*]u64,
    descending: c_int,
    scratch: ?*anyopaque,
    scratch_bytes: usize,
) void;
extern "c" fn ttsort_argsort_f64(
    keys: [*]const f64,
    n: c_longlong,
    out_idx: [*]u64,
    descending: c_int,
    scratch: ?*anyopaque,
    scratch_bytes: usize,
) void;

extern "c" fn ttsort_int16_select(x: [*]const i16, n: c_longlong, k: c_longlong) i16;
extern "c" fn ttsort_uint16_select(x: [*]const u16, n: c_longlong, k: c_longlong) u16;
extern "c" fn ttsort_int32_select(x: [*]const i32, n: c_longlong, k: c_longlong) i32;
extern "c" fn ttsort_uint32_select(x: [*]const u32, n: c_longlong, k: c_longlong) u32;
extern "c" fn ttsort_float32_select(x: [*]const f32, n: c_longlong, k: c_longlong) f32;
extern "c" fn ttsort_int64_select(x: [*]const i64, n: c_longlong, k: c_longlong) i64;
extern "c" fn ttsort_uint64_select(x: [*]const u64, n: c_longlong, k: c_longlong) u64;
extern "c" fn ttsort_float64_select(x: [*]const f64, n: c_longlong, k: c_longlong) f64;

extern "c" fn ttsort_compact_u32(x: [*]u32, marks: [*]const u8, n: c_longlong) c_longlong;
extern "c" fn ttsort_compact_u64(x: [*]u64, marks: [*]const u8, n: c_longlong) c_longlong;
extern "c" fn ttsort_compact_bytes(buf: ?*anyopaque, marks: [*]const u8, n: c_longlong, elem_bytes: usize) c_longlong;

/// Active SIMD backend selected at runtime.
pub const Backend = enum {
    avx512,
    avx2,
    sse42,
    sve,
    neon,
    rvv,
    wasm128,
    portable,

    /// Returns the lowercase backend identifier.
    pub fn asStr(self: Backend) []const u8 {
        return switch (self) {
            .avx512 => "avx512",
            .avx2 => "avx2",
            .sse42 => "sse42",
            .sve => "sve",
            .neon => "neon",
            .rvv => "rvv",
            .wasm128 => "wasm128",
            .portable => "portable",
        };
    }

    fn fromCName(name: []const u8) Backend {
        if (std.mem.eql(u8, name, "avx512")) return .avx512;
        if (std.mem.eql(u8, name, "avx2")) return .avx2;
        if (std.mem.eql(u8, name, "sse42")) return .sse42;
        if (std.mem.eql(u8, name, "sve")) return .sve;
        if (std.mem.eql(u8, name, "neon")) return .neon;
        if (std.mem.eql(u8, name, "rvv")) return .rvv;
        if (std.mem.eql(u8, name, "wasm128")) return .wasm128;
        return .portable;
    }
};

/// Returns the active runtime-selected backend.
pub fn backend() Backend {
    return Backend.fromCName(backendName());
}

/// Returns the name of the active runtime SIMD backend (e.g. "avx512", "avx2", "neon", "portable").
pub fn backendName() []const u8 {
    return std.mem.span(ttsort_backend_name());
}

const ScratchParts = struct {
    ptr: ?*anyopaque,
    len: usize,
};

inline fn scratchParts(scratch: ?[]u8) ScratchParts {
    if (scratch) |s| {
        if (s.len != 0) {
            return .{ .ptr = @ptrCast(s.ptr), .len = s.len };
        }
    }
    return .{ .ptr = null, .len = 0 };
}

inline fn swapWords128(comptime T: type, slice: []T) void {
    const words: [*][2]u64 = @ptrCast(slice.ptr);
    for (0..slice.len) |i| {
        const tmp = words[i][0];
        words[i][0] = words[i][1];
        words[i][1] = tmp;
    }
}

/// Constant-time in-place ascending sort.
/// Floats follow IEEE 754 totalOrder (-NaN < -Inf < -0.0 < +0.0 < +Inf < +NaN).
pub fn sort(comptime T: type, slice: []T) void {
    if (slice.len <= 1) return;
    const n: c_longlong = @intCast(slice.len);
    switch (T) {
        i16 => ttsort_int16(slice.ptr, n),
        u16 => ttsort_uint16(slice.ptr, n),
        i32 => ttsort_int32(slice.ptr, n),
        u32 => ttsort_uint32(slice.ptr, n),
        f32 => ttsort_float32(slice.ptr, n),
        i64 => ttsort_int64(slice.ptr, n),
        u64 => ttsort_uint64(slice.ptr, n),
        f64 => ttsort_float64(slice.ptr, n),
        u128 => {
            if (comptime builtin.cpu.arch.endian() == .big) swapWords128(u128, slice);
            ttsort_uint128(@ptrCast(slice.ptr), n);
            if (comptime builtin.cpu.arch.endian() == .big) swapWords128(u128, slice);
        },
        i128 => {
            if (comptime builtin.cpu.arch.endian() == .big) swapWords128(i128, slice);
            ttsort_int128(@ptrCast(slice.ptr), n);
            if (comptime builtin.cpu.arch.endian() == .big) swapWords128(i128, slice);
        },
        else => @compileError("ttsort.sort: unsupported type " ++ @typeName(T)),
    }
}

/// Constant-time in-place descending sort.
/// Floats follow reverse IEEE 754 totalOrder (+NaN > +Inf > +0.0 > -0.0 > -Inf > -NaN).
pub fn sortDesc(comptime T: type, slice: []T) void {
    if (slice.len <= 1) return;
    const n: c_longlong = @intCast(slice.len);
    switch (T) {
        i16 => ttsort_int16_down(slice.ptr, n),
        u16 => ttsort_uint16_down(slice.ptr, n),
        i32 => ttsort_int32_down(slice.ptr, n),
        u32 => ttsort_uint32_down(slice.ptr, n),
        f32 => ttsort_float32_down(slice.ptr, n),
        i64 => ttsort_int64_down(slice.ptr, n),
        u64 => ttsort_uint64_down(slice.ptr, n),
        f64 => ttsort_float64_down(slice.ptr, n),
        u128 => {
            if (comptime builtin.cpu.arch.endian() == .big) swapWords128(u128, slice);
            ttsort_uint128_down(@ptrCast(slice.ptr), n);
            if (comptime builtin.cpu.arch.endian() == .big) swapWords128(u128, slice);
        },
        i128 => {
            if (comptime builtin.cpu.arch.endian() == .big) swapWords128(i128, slice);
            ttsort_int128_down(@ptrCast(slice.ptr), n);
            if (comptime builtin.cpu.arch.endian() == .big) swapWords128(i128, slice);
        },
        else => @compileError("ttsort.sortDesc: unsupported type " ++ @typeName(T)),
    }
}

/// Constant-time top-k smallest selection into `out[0..@min(out.len, input.len)]` (ascending),
/// returning the written prefix. `input` and `out` must not overlap.
pub fn topk(comptime T: type, input: []const T, out: []T) []T {
    const k = @min(out.len, input.len);
    if (k == 0) return out[0..0];
    const n: c_longlong = @intCast(input.len);
    const kc: c_longlong = @intCast(k);
    switch (T) {
        i32 => ttsort_int32_topk(input.ptr, n, kc, out.ptr),
        u32 => ttsort_uint32_topk(input.ptr, n, kc, out.ptr),
        f32 => ttsort_float32_topk(input.ptr, n, kc, out.ptr),
        i64 => ttsort_int64_topk(input.ptr, n, kc, out.ptr),
        u64 => ttsort_uint64_topk(input.ptr, n, kc, out.ptr),
        f64 => ttsort_float64_topk(input.ptr, n, kc, out.ptr),
        else => @compileError("ttsort.topk: unsupported type " ++ @typeName(T)),
    }
    return out[0..k];
}

/// Constant-time top-k largest selection into `out[0..@min(out.len, input.len)]` (descending),
/// returning the written prefix. `input` and `out` must not overlap.
pub fn topkLargest(comptime T: type, input: []const T, out: []T) []T {
    const k = @min(out.len, input.len);
    if (k == 0) return out[0..0];
    const n: c_longlong = @intCast(input.len);
    const kc: c_longlong = @intCast(k);
    switch (T) {
        i32 => ttsort_int32_topk_largest(input.ptr, n, kc, out.ptr),
        u32 => ttsort_uint32_topk_largest(input.ptr, n, kc, out.ptr),
        f32 => ttsort_float32_topk_largest(input.ptr, n, kc, out.ptr),
        i64 => ttsort_int64_topk_largest(input.ptr, n, kc, out.ptr),
        u64 => ttsort_uint64_topk_largest(input.ptr, n, kc, out.ptr),
        f64 => ttsort_float64_topk_largest(input.ptr, n, kc, out.ptr),
        else => @compileError("ttsort.topkLargest: unsupported type " ++ @typeName(T)),
    }
    return out[0..k];
}

/// Constant-time O(N) order-statistic selection: returns `sorted[k]`, or `null` if `k >= input.len`.
pub fn select(comptime T: type, input: []const T, k: usize) ?T {
    if (k >= input.len) return null;
    const n: c_longlong = @intCast(input.len);
    const kc: c_longlong = @intCast(k);
    return switch (T) {
        i16 => ttsort_int16_select(input.ptr, n, kc),
        u16 => ttsort_uint16_select(input.ptr, n, kc),
        i32 => ttsort_int32_select(input.ptr, n, kc),
        u32 => ttsort_uint32_select(input.ptr, n, kc),
        f32 => ttsort_float32_select(input.ptr, n, kc),
        i64 => ttsort_int64_select(input.ptr, n, kc),
        u64 => ttsort_uint64_select(input.ptr, n, kc),
        f64 => ttsort_float64_select(input.ptr, n, kc),
        else => @compileError("ttsort.select: unsupported type " ++ @typeName(T)),
    };
}

/// Constant-time lower median at `sorted[(input.len - 1) / 2]`, or `null` if `input` is empty.
pub fn median(comptime T: type, input: []const T) ?T {
    if (input.len == 0) return null;
    return select(T, input, (input.len - 1) / 2);
}

/// Oblivious tight compaction (ORCompact): stably moves marked elements to `slice[0..m]`
/// and returns that prefix. Any non-zero byte in `marks` counts as marked.
/// `slice` and `marks` must have equal length and must not overlap.
pub fn compact(comptime T: type, slice: []T, marks: []const u8) []T {
    std.debug.assert(slice.len == marks.len);
    if (slice.len == 0) return slice[0..0];
    const n: c_longlong = @intCast(slice.len);
    const m: c_longlong = switch (T) {
        u32 => ttsort_compact_u32(slice.ptr, marks.ptr, n),
        u64 => ttsort_compact_u64(slice.ptr, marks.ptr, n),
        else => ttsort_compact_bytes(
            if (@sizeOf(T) == 0) null else @ptrCast(slice.ptr),
            marks.ptr,
            n,
            @sizeOf(T),
        ),
    };
    return slice[0..@intCast(m)];
}

/// Stably compacts `marks.len` fixed-size records of `elem_bytes` bytes each in `buf`
/// in constant time, returning the number of marked records.
/// `buf.len` must equal `marks.len * elem_bytes`, and `buf` and `marks` must not overlap.
pub fn compactBytes(buf: []u8, elem_bytes: usize, marks: []const u8) usize {
    const expected = std.math.mul(usize, marks.len, elem_bytes) catch unreachable;
    std.debug.assert(buf.len == expected);
    if (marks.len == 0) return 0;
    const m = ttsort_compact_bytes(
        if (elem_bytes == 0) null else @ptrCast(buf.ptr),
        marks.ptr,
        @intCast(marks.len),
        elem_bytes,
    );
    return @intCast(m);
}

/// Constant-time ascending key-value sort. `keys` and `vals` must have equal length and not overlap.
pub fn sortKv(comptime K: type, comptime V: type, keys: []K, vals: []V) void {
    std.debug.assert(keys.len == vals.len);
    if (keys.len <= 1) return;
    const n: c_longlong = @intCast(keys.len);
    if (K == i32 and V == u32) {
        ttsort_kv_i32_u32(keys.ptr, vals.ptr, n);
    } else if (K == u32 and V == u32) {
        ttsort_kv_u32_u32(keys.ptr, vals.ptr, n);
    } else if (K == f32 and V == u32) {
        ttsort_kv_f32_u32(keys.ptr, vals.ptr, n);
    } else if (K == i64 and V == u64) {
        ttsort_kv_i64_u64(keys.ptr, vals.ptr, n);
    } else if (K == u64 and V == u64) {
        ttsort_kv_u64_u64(keys.ptr, vals.ptr, n);
    } else if (K == f32 and V == u64) {
        ttsort_kv_f32_u64(keys.ptr, vals.ptr, n);
    } else if (K == f64 and V == u64) {
        ttsort_kv_f64_u64(keys.ptr, vals.ptr, n);
    } else {
        @compileError("ttsort.sortKv: unsupported key-value pair (" ++ @typeName(K) ++ ", " ++ @typeName(V) ++ ")");
    }
}

/// Constant-time descending key-value sort. `keys` and `vals` must have equal length and not overlap.
pub fn sortKvDesc(comptime K: type, comptime V: type, keys: []K, vals: []V) void {
    std.debug.assert(keys.len == vals.len);
    if (keys.len <= 1) return;
    const n: c_longlong = @intCast(keys.len);
    if (K == i32 and V == u32) {
        ttsort_kv_i32_u32_down(keys.ptr, vals.ptr, n);
    } else if (K == u32 and V == u32) {
        ttsort_kv_u32_u32_down(keys.ptr, vals.ptr, n);
    } else if (K == f32 and V == u32) {
        ttsort_kv_f32_u32_down(keys.ptr, vals.ptr, n);
    } else if (K == i64 and V == u64) {
        ttsort_kv_i64_u64_down(keys.ptr, vals.ptr, n);
    } else if (K == u64 and V == u64) {
        ttsort_kv_u64_u64_down(keys.ptr, vals.ptr, n);
    } else if (K == f32 and V == u64) {
        ttsort_kv_f32_u64_down(keys.ptr, vals.ptr, n);
    } else if (K == f64 and V == u64) {
        ttsort_kv_f64_u64_down(keys.ptr, vals.ptr, n);
    } else {
        @compileError("ttsort.sortKvDesc: unsupported key-value pair (" ++ @typeName(K) ++ ", " ++ @typeName(V) ++ ")");
    }
}

/// Written key/value prefixes returned by `topkKv` and `topkKvLargest`.
pub fn TopkKvResult(comptime K: type, comptime V: type) type {
    return struct {
        keys: []K,
        vals: []V,
    };
}

fn topkKvElemBytes(comptime K: type, comptime V: type) usize {
    if ((K == f32 or K == i32) and V == u32) return topk_kv_32_32_elem_bytes;
    if ((K == f32 or K == u64 or K == f64) and V == u64) return topk_kv_64_elem_bytes;
    @compileError("ttsort.topkKv: unsupported key-value pair (" ++ @typeName(K) ++ ", " ++ @typeName(V) ++ ")");
}

/// Scratch size in bytes needed for zero-allocation `topkKv` / `topkKvLargest`.
/// Returns `0` when `k <= 32`, or `null` on size overflow.
pub fn topkKvScratchBytes(comptime K: type, comptime V: type, k: usize) ?usize {
    const elem_bytes = comptime topkKvElemBytes(K, V);
    if (k <= 32) return 0;
    const kc = std.math.cast(c_longlong, k) orelse return null;
    const bytes = ttsort_topk_scratch_bytes(kc, elem_bytes);
    return if (bytes == 0) null else bytes;
}

fn topkKvImpl(
    comptime K: type,
    comptime V: type,
    keys: []const K,
    vals: []const V,
    out_keys: []K,
    out_vals: []V,
    largest: bool,
    scratch: ?[]u8,
) TopkKvResult(K, V) {
    _ = comptime topkKvElemBytes(K, V);
    std.debug.assert(keys.len == vals.len);
    std.debug.assert(out_keys.len == out_vals.len);
    const k = @min(out_keys.len, keys.len);
    if (k == 0) return .{ .keys = out_keys[0..0], .vals = out_vals[0..0] };
    const n: c_longlong = @intCast(keys.len);
    const kc: c_longlong = @intCast(k);
    const lg: c_int = @intFromBool(largest);
    const sc = scratchParts(scratch);
    if (K == f32 and V == u32) {
        ttsort_topk_kv_f32_u32(keys.ptr, vals.ptr, n, kc, out_keys.ptr, out_vals.ptr, lg, sc.ptr, sc.len);
    } else if (K == i32 and V == u32) {
        ttsort_topk_kv_i32_u32(keys.ptr, vals.ptr, n, kc, out_keys.ptr, out_vals.ptr, lg, sc.ptr, sc.len);
    } else if (K == f32 and V == u64) {
        ttsort_topk_kv_f32_u64(keys.ptr, vals.ptr, n, kc, out_keys.ptr, out_vals.ptr, lg, sc.ptr, sc.len);
    } else if (K == u64 and V == u64) {
        ttsort_topk_kv_u64_u64(keys.ptr, vals.ptr, n, kc, out_keys.ptr, out_vals.ptr, lg, sc.ptr, sc.len);
    } else if (K == f64 and V == u64) {
        ttsort_topk_kv_f64_u64(keys.ptr, vals.ptr, n, kc, out_keys.ptr, out_vals.ptr, lg, sc.ptr, sc.len);
    } else unreachable;
    return .{ .keys = out_keys[0..k], .vals = out_vals[0..k] };
}

/// Constant-time top-k smallest key-value selection (ascending), returning the written prefixes.
/// Optional `scratch` (sized via `topkKvScratchBytes`) avoids heap allocation and is wiped before returning.
pub fn topkKv(
    comptime K: type,
    comptime V: type,
    keys: []const K,
    vals: []const V,
    out_keys: []K,
    out_vals: []V,
    scratch: ?[]u8,
) TopkKvResult(K, V) {
    return topkKvImpl(K, V, keys, vals, out_keys, out_vals, false, scratch);
}

/// Constant-time top-k largest key-value selection (descending), returning the written prefixes.
/// Optional `scratch` (sized via `topkKvScratchBytes`) avoids heap allocation and is wiped before returning.
pub fn topkKvLargest(
    comptime K: type,
    comptime V: type,
    keys: []const K,
    vals: []const V,
    out_keys: []K,
    out_vals: []V,
    scratch: ?[]u8,
) TopkKvResult(K, V) {
    return topkKvImpl(K, V, keys, vals, out_keys, out_vals, true, scratch);
}

fn checkArgType(comptime T: type, comptime fn_name: []const u8) void {
    switch (T) {
        i32, u32, f32, i64, u64, f64 => {},
        else => @compileError("ttsort." ++ fn_name ++ ": unsupported type " ++ @typeName(T)),
    }
}

/// Scratch size in bytes needed for zero-allocation `argtopk` / `argtopkLargest`.
/// Returns `0` when `k <= 32`, or `null` on size overflow.
pub fn argtopkScratchBytes(comptime T: type, k: usize) ?usize {
    comptime checkArgType(T, "argtopkScratchBytes");
    if (k <= 32) return 0;
    const kc = std.math.cast(c_longlong, k) orelse return null;
    const bytes = ttsort_topk_scratch_bytes(kc, topk_kv_64_elem_bytes);
    return if (bytes == 0) null else bytes;
}

fn argtopkImpl(
    comptime T: type,
    keys: []const T,
    out_idx: []u64,
    largest: bool,
    scratch: ?[]u8,
) []u64 {
    comptime checkArgType(T, "argtopk");
    const k = @min(out_idx.len, keys.len);
    if (k == 0) return out_idx[0..0];
    const n: c_longlong = @intCast(keys.len);
    const kc: c_longlong = @intCast(k);
    const lg: c_int = @intFromBool(largest);
    const sc = scratchParts(scratch);
    switch (T) {
        i32 => ttsort_argtopk_i32(keys.ptr, n, kc, out_idx.ptr, lg, sc.ptr, sc.len),
        u32 => ttsort_argtopk_u32(keys.ptr, n, kc, out_idx.ptr, lg, sc.ptr, sc.len),
        f32 => ttsort_argtopk_f32(keys.ptr, n, kc, out_idx.ptr, lg, sc.ptr, sc.len),
        i64 => ttsort_argtopk_i64(keys.ptr, n, kc, out_idx.ptr, lg, sc.ptr, sc.len),
        u64 => ttsort_argtopk_u64(keys.ptr, n, kc, out_idx.ptr, lg, sc.ptr, sc.len),
        f64 => ttsort_argtopk_f64(keys.ptr, n, kc, out_idx.ptr, lg, sc.ptr, sc.len),
        else => unreachable,
    }
    return out_idx[0..k];
}

/// Fused constant-time argtopk: writes indices (`0..keys.len`) of the smallest elements
/// in ascending key order into `out_idx` and returns the written prefix.
pub fn argtopk(comptime T: type, keys: []const T, out_idx: []u64, scratch: ?[]u8) []u64 {
    return argtopkImpl(T, keys, out_idx, false, scratch);
}

/// Fused constant-time argtopk: writes indices (`0..keys.len`) of the largest elements
/// in descending key order into `out_idx` and returns the written prefix.
pub fn argtopkLargest(comptime T: type, keys: []const T, out_idx: []u64, scratch: ?[]u8) []u64 {
    return argtopkImpl(T, keys, out_idx, true, scratch);
}

/// Scratch size in bytes needed for zero-allocation `argsort` / `argsortDesc`.
/// Returns `0` when `n <= 1`, or `null` on size overflow.
pub fn argsortScratchBytes(comptime T: type, n: usize) ?usize {
    comptime checkArgType(T, "argsortScratchBytes");
    if (n <= 1) return 0;
    const nc = std.math.cast(c_longlong, n) orelse return null;
    const bytes = ttsort_argsort_scratch_bytes(nc, @sizeOf(T));
    return if (bytes == 0) null else bytes;
}

fn argsortImpl(
    comptime T: type,
    keys: []const T,
    out_idx: []u64,
    descending: bool,
    scratch: ?[]u8,
) void {
    comptime checkArgType(T, "argsort");
    std.debug.assert(keys.len == out_idx.len);
    if (keys.len == 0) return;
    const n: c_longlong = @intCast(keys.len);
    const desc: c_int = @intFromBool(descending);
    const sc = scratchParts(scratch);
    switch (T) {
        i32 => ttsort_argsort_i32(keys.ptr, n, out_idx.ptr, desc, sc.ptr, sc.len),
        u32 => ttsort_argsort_u32(keys.ptr, n, out_idx.ptr, desc, sc.ptr, sc.len),
        f32 => ttsort_argsort_f32(keys.ptr, n, out_idx.ptr, desc, sc.ptr, sc.len),
        i64 => ttsort_argsort_i64(keys.ptr, n, out_idx.ptr, desc, sc.ptr, sc.len),
        u64 => ttsort_argsort_u64(keys.ptr, n, out_idx.ptr, desc, sc.ptr, sc.len),
        f64 => ttsort_argsort_f64(keys.ptr, n, out_idx.ptr, desc, sc.ptr, sc.len),
        else => unreachable,
    }
}

/// Constant-time argsort: writes permutation indices `0..keys.len` ordering `keys` ascending
/// into `out_idx` without mutating `keys`.
pub fn argsort(comptime T: type, keys: []const T, out_idx: []u64, scratch: ?[]u8) void {
    argsortImpl(T, keys, out_idx, false, scratch);
}

/// Constant-time argsort: writes permutation indices `0..keys.len` ordering `keys` descending
/// into `out_idx` without mutating `keys`.
pub fn argsortDesc(comptime T: type, keys: []const T, out_idx: []u64, scratch: ?[]u8) void {
    argsortImpl(T, keys, out_idx, true, scratch);
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

const testing = std.testing;

const test_sizes = [_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 64, 129, 257, 1024 };

fn floatKey(comptime F: type, val: F) std.meta.Int(.unsigned, @bitSizeOf(F)) {
    const U = std.meta.Int(.unsigned, @bitSizeOf(F));
    const I = std.meta.Int(.signed, @bitSizeOf(F));
    const bits: U = @bitCast(val);
    const sign_bit: U = @as(U, 1) << (@bitSizeOf(F) - 1);
    const mask: U = @bitCast(@as(I, @bitCast(bits)) >> (@bitSizeOf(F) - 1));
    return bits ^ (mask | sign_bit);
}

fn elemLess(comptime T: type, a: T, b: T) bool {
    return switch (@typeInfo(T)) {
        .float => floatKey(T, a) < floatKey(T, b),
        else => a < b,
    };
}

fn lessThan(comptime T: type) fn (void, T, T) bool {
    return struct {
        fn cmp(_: void, a: T, b: T) bool {
            return elemLess(T, a, b);
        }
    }.cmp;
}

fn greaterThan(comptime T: type) fn (void, T, T) bool {
    return struct {
        fn cmp(_: void, a: T, b: T) bool {
            return elemLess(T, b, a);
        }
    }.cmp;
}

fn expectEqualElem(comptime T: type, expected: T, actual: T) !void {
    switch (@typeInfo(T)) {
        .float => {
            const U = std.meta.Int(.unsigned, @bitSizeOf(T));
            try testing.expectEqual(@as(U, @bitCast(expected)), @as(U, @bitCast(actual)));
        },
        else => try testing.expectEqual(expected, actual),
    }
}

fn fillRandom(comptime T: type, prng: *std.Random.DefaultPrng, buf: []T) void {
    const rand = prng.random();
    for (buf) |*elem| {
        elem.* = switch (T) {
            f32 => blk: {
                const r = rand.int(u32);
                if (r & 0x3f == 0) break :blk -0.0;
                if (r & 0x3f == 1) break :blk 0.0;
                if (r & 0x3f == 2) break :blk std.math.inf(f32);
                if (r & 0x3f == 3) break :blk -std.math.inf(f32);
                if (r & 0x3f == 4) break :blk @bitCast(@as(u32, 0x7fc0_0001));
                if (r & 0x3f == 5) break :blk @bitCast(@as(u32, 0xffc0_0001));
                break :blk @as(f32, @floatFromInt(rand.int(i16))) * 0.25;
            },
            f64 => blk: {
                const r = rand.int(u32);
                if (r & 0x3f == 0) break :blk -0.0;
                if (r & 0x3f == 1) break :blk 0.0;
                if (r & 0x3f == 2) break :blk std.math.inf(f64);
                if (r & 0x3f == 3) break :blk -std.math.inf(f64);
                if (r & 0x3f == 4) break :blk @bitCast(@as(u64, 0x7ff8_0000_0000_0001));
                if (r & 0x3f == 5) break :blk @bitCast(@as(u64, 0xfff8_0000_0000_0001));
                break :blk @as(f64, @floatFromInt(rand.int(i32))) * 0.125;
            },
            else => rand.int(T),
        };
    }
}

fn testSortType(comptime T: type) !void {
    var prng = std.Random.DefaultPrng.init(0x5eed_1234_5678_9abc ^ @sizeOf(T));
    var actual: [1024]T = undefined;
    var expected: [1024]T = undefined;

    for (test_sizes) |n| {
        fillRandom(T, &prng, actual[0..n]);
        @memcpy(expected[0..n], actual[0..n]);

        sort(T, actual[0..n]);
        std.mem.sort(T, expected[0..n], {}, lessThan(T));
        for (0..n) |i| try expectEqualElem(T, expected[i], actual[i]);

        fillRandom(T, &prng, actual[0..n]);
        @memcpy(expected[0..n], actual[0..n]);

        sortDesc(T, actual[0..n]);
        std.mem.sort(T, expected[0..n], {}, greaterThan(T));
        for (0..n) |i| try expectEqualElem(T, expected[i], actual[i]);
    }
}

fn testTopkType(comptime T: type) !void {
    var prng = std.Random.DefaultPrng.init(0x709c_aaaa_bbbb_cccc ^ @sizeOf(T));
    var input: [257]T = undefined;
    var sorted: [257]T = undefined;
    var out: [64]T = undefined;

    const ks = [_]usize{ 0, 1, 2, 7, 16, 33, 64 };
    for ([_]usize{ 0, 1, 5, 16, 64, 257 }) |n| {
        fillRandom(T, &prng, input[0..n]);
        for (ks) |k| {
            const m = @min(k, n);

            @memcpy(sorted[0..n], input[0..n]);
            std.mem.sort(T, sorted[0..n], {}, lessThan(T));
            const got_min = topk(T, input[0..n], out[0..k]);
            try testing.expectEqual(m, got_min.len);
            for (0..m) |i| try expectEqualElem(T, sorted[i], got_min[i]);

            @memcpy(sorted[0..n], input[0..n]);
            std.mem.sort(T, sorted[0..n], {}, greaterThan(T));
            const got_max = topkLargest(T, input[0..n], out[0..k]);
            try testing.expectEqual(m, got_max.len);
            for (0..m) |i| try expectEqualElem(T, sorted[i], got_max[i]);
        }
    }
}

fn testSelectMedianType(comptime T: type) !void {
    var prng = std.Random.DefaultPrng.init(0x5e1e_c700_0000_0001 ^ @sizeOf(T));
    var input: [257]T = undefined;
    var sorted: [257]T = undefined;

    try testing.expectEqual(@as(?T, null), select(T, input[0..0], 0));
    try testing.expectEqual(@as(?T, null), median(T, input[0..0]));

    for ([_]usize{ 1, 2, 3, 7, 8, 16, 31, 64, 129, 257 }) |n| {
        fillRandom(T, &prng, input[0..n]);
        @memcpy(sorted[0..n], input[0..n]);
        std.mem.sort(T, sorted[0..n], {}, lessThan(T));

        try expectEqualElem(T, sorted[0], select(T, input[0..n], 0).?);
        try expectEqualElem(T, sorted[n / 2], select(T, input[0..n], n / 2).?);
        try expectEqualElem(T, sorted[n - 1], select(T, input[0..n], n - 1).?);
        try testing.expectEqual(@as(?T, null), select(T, input[0..n], n));
        try testing.expectEqual(@as(?T, null), select(T, input[0..n], n + 10));
        try expectEqualElem(T, sorted[(n - 1) / 2], median(T, input[0..n]).?);
    }
}

fn testKvPair(comptime K: type, comptime V: type) !void {
    var prng = std.Random.DefaultPrng.init(0x4b56_1234_5678_9abc ^ @sizeOf(K) ^ (@sizeOf(V) << 4));
    var keys: [257]K = undefined;
    var vals: [257]V = undefined;
    var orig_keys: [257]K = undefined;
    var sorted_keys: [257]K = undefined;

    for ([_]usize{ 0, 1, 2, 7, 16, 65, 257 }) |n| {
        fillRandom(K, &prng, orig_keys[0..n]);
        for (0..n) |i| vals[i] = @intCast(i);
        @memcpy(keys[0..n], orig_keys[0..n]);
        @memcpy(sorted_keys[0..n], orig_keys[0..n]);
        std.mem.sort(K, sorted_keys[0..n], {}, lessThan(K));

        sortKv(K, V, keys[0..n], vals[0..n]);
        var seen = [_]bool{false} ** 257;
        for (0..n) |i| {
            try expectEqualElem(K, sorted_keys[i], keys[i]);
            const idx: usize = @intCast(vals[i]);
            try testing.expect(idx < n and !seen[idx]);
            seen[idx] = true;
            try expectEqualElem(K, orig_keys[idx], keys[i]);
        }

        for (0..n) |i| vals[i] = @intCast(i);
        @memcpy(keys[0..n], orig_keys[0..n]);
        std.mem.sort(K, sorted_keys[0..n], {}, greaterThan(K));

        sortKvDesc(K, V, keys[0..n], vals[0..n]);
        seen = [_]bool{false} ** 257;
        for (0..n) |i| {
            try expectEqualElem(K, sorted_keys[i], keys[i]);
            const idx: usize = @intCast(vals[i]);
            try testing.expect(idx < n and !seen[idx]);
            seen[idx] = true;
            try expectEqualElem(K, orig_keys[idx], keys[i]);
        }
    }
}

fn testTopkKvPair(comptime K: type, comptime V: type) !void {
    var prng = std.Random.DefaultPrng.init(0x709c_4b56_1111_2222 ^ @sizeOf(K) ^ (@sizeOf(V) << 4));
    var keys: [257]K = undefined;
    var vals: [257]V = undefined;
    var sorted_keys: [257]K = undefined;
    var out_k: [64]K = undefined;
    var out_v: [64]V = undefined;
    var scratch_buf: [4096]u8 = undefined;

    try testing.expectEqual(@as(?usize, 0), topkKvScratchBytes(K, V, 0));
    try testing.expectEqual(@as(?usize, 0), topkKvScratchBytes(K, V, 32));
    try testing.expectEqual(@as(?usize, null), topkKvScratchBytes(K, V, std.math.maxInt(usize)));

    for ([_]usize{ 0, 1, 7, 33, 257 }) |n| {
        fillRandom(K, &prng, keys[0..n]);
        for (0..n) |i| vals[i] = @intCast(i);

        for ([_]usize{ 0, 1, 8, 33, 64 }) |k| {
            const m = @min(k, n);
            const need = topkKvScratchBytes(K, V, k).?;
            try testing.expect(need <= scratch_buf.len);
            const sc: ?[]u8 = if (need > 0) blk: {
                @memset(scratch_buf[0..need], 0xA5);
                break :blk scratch_buf[0..need];
            } else null;

            @memcpy(sorted_keys[0..n], keys[0..n]);
            std.mem.sort(K, sorted_keys[0..n], {}, lessThan(K));
            const res_min = topkKv(K, V, keys[0..n], vals[0..n], out_k[0..k], out_v[0..k], sc);
            try testing.expectEqual(m, res_min.keys.len);
            try testing.expectEqual(m, res_min.vals.len);
            var seen = [_]bool{false} ** 257;
            for (0..m) |i| {
                try expectEqualElem(K, sorted_keys[i], res_min.keys[i]);
                const idx: usize = @intCast(res_min.vals[i]);
                try testing.expect(idx < n and !seen[idx]);
                seen[idx] = true;
                try expectEqualElem(K, keys[idx], res_min.keys[i]);
            }
            if (sc) |s| {
                if (m > 32 and n >= 2 * std.math.ceilPowerOfTwoAssert(usize, m)) {
                    const pad = (0 -% @intFromPtr(s.ptr)) & 7;
                    for (s[pad .. pad + need - 7]) |b| try testing.expectEqual(@as(u8, 0), b);
                }
            }

            std.mem.sort(K, sorted_keys[0..n], {}, greaterThan(K));
            const res_max = topkKvLargest(K, V, keys[0..n], vals[0..n], out_k[0..k], out_v[0..k], null);
            try testing.expectEqual(m, res_max.keys.len);
            try testing.expectEqual(m, res_max.vals.len);
            seen = [_]bool{false} ** 257;
            for (0..m) |i| {
                try expectEqualElem(K, sorted_keys[i], res_max.keys[i]);
                const idx: usize = @intCast(res_max.vals[i]);
                try testing.expect(idx < n and !seen[idx]);
                seen[idx] = true;
                try expectEqualElem(K, keys[idx], res_max.keys[i]);
            }
        }
    }
}

fn testArgType(comptime T: type) !void {
    var prng = std.Random.DefaultPrng.init(0xa460_0000_1234_5678 ^ @sizeOf(T));
    var keys: [257]T = undefined;
    var sorted_keys: [257]T = undefined;
    var out_idx: [257]u64 = undefined;
    var scratch_buf: [4096]u8 = undefined;

    try testing.expectEqual(@as(?usize, 0), argtopkScratchBytes(T, 32));
    try testing.expectEqual(@as(?usize, null), argtopkScratchBytes(T, std.math.maxInt(usize)));
    try testing.expectEqual(@as(?usize, 0), argsortScratchBytes(T, 1));
    try testing.expectEqual(@as(?usize, null), argsortScratchBytes(T, std.math.maxInt(usize)));

    for ([_]usize{ 0, 1, 2, 7, 33, 129, 257 }) |n| {
        fillRandom(T, &prng, keys[0..n]);

        // argsort ascending (with caller scratch) + descending (without scratch)
        const as_need = argsortScratchBytes(T, n).?;
        try testing.expect(as_need <= scratch_buf.len);
        const as_sc: ?[]u8 = if (as_need > 0) blk: {
            @memset(scratch_buf[0..as_need], 0x5A);
            break :blk scratch_buf[0..as_need];
        } else null;

        @memcpy(sorted_keys[0..n], keys[0..n]);
        std.mem.sort(T, sorted_keys[0..n], {}, lessThan(T));
        argsort(T, keys[0..n], out_idx[0..n], as_sc);
        var seen = [_]bool{false} ** 257;
        for (0..n) |i| {
            const idx: usize = @intCast(out_idx[i]);
            try testing.expect(idx < n and !seen[idx]);
            seen[idx] = true;
            try expectEqualElem(T, sorted_keys[i], keys[idx]);
        }
        if (as_sc) |s| {
            const pad = (0 -% @intFromPtr(s.ptr)) & 7;
            for (s[pad .. pad + as_need - 7]) |b| try testing.expectEqual(@as(u8, 0), b);
        }

        std.mem.sort(T, sorted_keys[0..n], {}, greaterThan(T));
        argsortDesc(T, keys[0..n], out_idx[0..n], null);
        seen = [_]bool{false} ** 257;
        for (0..n) |i| {
            const idx: usize = @intCast(out_idx[i]);
            try testing.expect(idx < n and !seen[idx]);
            seen[idx] = true;
            try expectEqualElem(T, sorted_keys[i], keys[idx]);
        }

        // argtopk ascending & descending
        for ([_]usize{ 0, 1, 8, 33, 64 }) |k| {
            const m = @min(k, n);
            const at_need = argtopkScratchBytes(T, k).?;
            const at_sc: ?[]u8 = if (at_need > 0) scratch_buf[0..at_need] else null;

            std.mem.sort(T, sorted_keys[0..n], {}, lessThan(T));
            const got_min = argtopk(T, keys[0..n], out_idx[0..k], at_sc);
            try testing.expectEqual(m, got_min.len);
            seen = [_]bool{false} ** 257;
            for (0..m) |i| {
                const idx: usize = @intCast(got_min[i]);
                try testing.expect(idx < n and !seen[idx]);
                seen[idx] = true;
                try expectEqualElem(T, sorted_keys[i], keys[idx]);
            }

            std.mem.sort(T, sorted_keys[0..n], {}, greaterThan(T));
            const got_max = argtopkLargest(T, keys[0..n], out_idx[0..k], null);
            try testing.expectEqual(m, got_max.len);
            seen = [_]bool{false} ** 257;
            for (0..m) |i| {
                const idx: usize = @intCast(got_max[i]);
                try testing.expect(idx < n and !seen[idx]);
                seen[idx] = true;
                try expectEqualElem(T, sorted_keys[i], keys[idx]);
            }
        }
    }
}

test "backend and backendName round-trip" {
    const b = backend();
    try testing.expectEqualStrings(b.asStr(), backendName());
    const all = [_]Backend{ .avx512, .avx2, .sse42, .sve, .neon, .rvv, .wasm128, .portable };
    for (all) |variant| {
        try testing.expectEqual(variant, Backend.fromCName(variant.asStr()));
    }
    try testing.expectEqual(Backend.portable, Backend.fromCName("unknown"));
}

test "sort and sortDesc all 10 types across sizes" {
    const types = .{ i16, u16, i32, u32, f32, i64, u64, f64, u128, i128 };
    inline for (types) |T| {
        try testSortType(T);
    }
}

test "IEEE 754 float totalOrder for f32 and f64" {
    {
        const neg_nan: f32 = @bitCast(@as(u32, 0xffc0_0001));
        const pos_nan: f32 = @bitCast(@as(u32, 0x7fc0_0001));
        const ordered = [_]f32{
            neg_nan,
            -std.math.inf(f32),
            -1.0,
            -0.0,
            0.0,
            1.0,
            std.math.inf(f32),
            pos_nan,
        };
        var buf = [_]f32{
            pos_nan,
            0.0,
            -1.0,
            std.math.inf(f32),
            neg_nan,
            -0.0,
            1.0,
            -std.math.inf(f32),
        };
        sort(f32, &buf);
        for (ordered, buf) |e, a| try expectEqualElem(f32, e, a);

        sortDesc(f32, &buf);
        for (0..ordered.len) |i| try expectEqualElem(f32, ordered[ordered.len - 1 - i], buf[i]);
    }
    {
        const neg_nan: f64 = @bitCast(@as(u64, 0xfff8_0000_0000_0001));
        const pos_nan: f64 = @bitCast(@as(u64, 0x7ff8_0000_0000_0001));
        const ordered = [_]f64{
            neg_nan,
            -std.math.inf(f64),
            -1.0,
            -0.0,
            0.0,
            1.0,
            std.math.inf(f64),
            pos_nan,
        };
        var buf = [_]f64{
            0.0,
            pos_nan,
            -std.math.inf(f64),
            1.0,
            -0.0,
            neg_nan,
            std.math.inf(f64),
            -1.0,
        };
        sort(f64, &buf);
        for (ordered, buf) |e, a| try expectEqualElem(f64, e, a);

        sortDesc(f64, &buf);
        for (0..ordered.len) |i| try expectEqualElem(f64, ordered[ordered.len - 1 - i], buf[i]);
    }
}

test "topk and topkLargest all 6 types" {
    const types = .{ i32, u32, f32, i64, u64, f64 };
    inline for (types) |T| {
        try testTopkType(T);
    }
}

test "select and median all 8 types" {
    const types = .{ i16, u16, i32, u32, f32, i64, u64, f64 };
    inline for (types) |T| {
        try testSelectMedianType(T);
    }
}

test "sortKv and sortKvDesc all 7 pairs" {
    try testKvPair(i32, u32);
    try testKvPair(u32, u32);
    try testKvPair(f32, u32);
    try testKvPair(i64, u64);
    try testKvPair(u64, u64);
    try testKvPair(f32, u64);
    try testKvPair(f64, u64);
}

test "topkKv and topkKvLargest all 5 pairs" {
    try testTopkKvPair(f32, u32);
    try testTopkKvPair(i32, u32);
    try testTopkKvPair(f32, u64);
    try testTopkKvPair(u64, u64);
    try testTopkKvPair(f64, u64);
}

test "argtopk and argsort all 6 types" {
    const types = .{ i32, u32, f32, i64, u64, f64 };
    inline for (types) |T| {
        try testArgType(T);
    }
}

test "compact and compactBytes preserve relative order" {
    var prng = std.Random.DefaultPrng.init(0xc0a9_ac70_1234_5678);
    const rand = prng.random();

    for ([_]usize{ 0, 1, 2, 7, 16, 65, 130 }) |n| {
        var data: [130]u32 = undefined;
        var marks: [130]u8 = undefined;
        var expected: [130]u32 = undefined;
        var exp_len: usize = 0;
        for (0..n) |i| {
            data[i] = @intCast(i * 17 + 3);
            marks[i] = if (rand.boolean()) @intCast((i % 255) + 1) else 0;
            if (marks[i] != 0) {
                expected[exp_len] = data[i];
                exp_len += 1;
            }
        }
        const kept = compact(u32, data[0..n], marks[0..n]);
        try testing.expectEqualSlices(u32, expected[0..exp_len], kept);
    }

    for ([_]usize{ 0, 1, 8, 33, 100 }) |n| {
        var data: [100]u64 = undefined;
        var marks: [100]u8 = undefined;
        var expected: [100]u64 = undefined;
        var exp_len: usize = 0;
        for (0..n) |i| {
            data[i] = (@as(u64, i) << 32) | @as(u64, i ^ 0x55aa);
            marks[i] = if ((i % 3) != 0) 1 else 0;
            if (marks[i] != 0) {
                expected[exp_len] = data[i];
                exp_len += 1;
            }
        }
        const kept = compact(u64, data[0..n], marks[0..n]);
        try testing.expectEqualSlices(u64, expected[0..exp_len], kept);
    }

    for ([_]usize{ 0, 1, 5, 19, 64 }) |n| {
        var data: [64][12]u8 = undefined;
        var marks: [64]u8 = undefined;
        var expected: [64][12]u8 = undefined;
        var exp_len: usize = 0;
        for (0..n) |i| {
            for (0..12) |b| data[i][b] = @truncate(i * 13 + b);
            marks[i] = if (rand.boolean()) 0xff else 0;
            if (marks[i] != 0) {
                expected[exp_len] = data[i];
                exp_len += 1;
            }
        }
        const kept = compact([12]u8, data[0..n], marks[0..n]);
        try testing.expectEqualSlices([12]u8, expected[0..exp_len], kept);
    }

    // compactBytes + zero-width records
    var raw = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const marks3 = [_]u8{ 1, 0, 2 };
    try testing.expectEqual(@as(usize, 2), compactBytes(&raw, 3, &marks3));
    try testing.expectEqualSlices(u8, &[_]u8{ 1, 2, 3, 7, 8, 9 }, raw[0..6]);

    var zst: [3][0]u8 = .{ .{}, .{}, .{} };
    try testing.expectEqual(@as(usize, 2), compact([0]u8, &zst, &marks3).len);
    var empty_bytes: [0]u8 = .{};
    try testing.expectEqual(@as(usize, 2), compactBytes(&empty_bytes, 0, &marks3));
}
