//! Thin, zero-overhead Zig bindings for ttsort (constant-time SIMD sort).

const std = @import("std");
const builtin = @import("builtin");

/// C99 portable 128-bit unsigned integer layout (little-endian word order: lo then hi).
pub const U128 = extern struct {
    lo: u64,
    hi: u64,
};

/// C99 portable 128-bit signed integer layout (little-endian word order: lo then hi).
pub const I128 = extern struct {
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

extern "c" fn ttsort_int16_select(x: [*]const i16, n: c_longlong, k: c_longlong) i16;
extern "c" fn ttsort_uint16_select(x: [*]const u16, n: c_longlong, k: c_longlong) u16;
extern "c" fn ttsort_int32_select(x: [*]const i32, n: c_longlong, k: c_longlong) i32;
extern "c" fn ttsort_uint32_select(x: [*]const u32, n: c_longlong, k: c_longlong) u32;
extern "c" fn ttsort_float32_select(x: [*]const f32, n: c_longlong, k: c_longlong) f32;
extern "c" fn ttsort_int64_select(x: [*]const i64, n: c_longlong, k: c_longlong) i64;
extern "c" fn ttsort_uint64_select(x: [*]const u64, n: c_longlong, k: c_longlong) u64;
extern "c" fn ttsort_float64_select(x: [*]const f64, n: c_longlong, k: c_longlong) f64;

extern "c" fn ttsort_int16_median(x: [*]const i16, n: c_longlong) i16;
extern "c" fn ttsort_uint16_median(x: [*]const u16, n: c_longlong) u16;
extern "c" fn ttsort_int32_median(x: [*]const i32, n: c_longlong) i32;
extern "c" fn ttsort_uint32_median(x: [*]const u32, n: c_longlong) u32;
extern "c" fn ttsort_float32_median(x: [*]const f32, n: c_longlong) f32;
extern "c" fn ttsort_int64_median(x: [*]const i64, n: c_longlong) i64;
extern "c" fn ttsort_uint64_median(x: [*]const u64, n: c_longlong) u64;
extern "c" fn ttsort_float64_median(x: [*]const f64, n: c_longlong) f64;

extern "c" fn ttsort_compact_u32(x: [*]u32, marks: [*]const u8, n: c_longlong) c_longlong;
extern "c" fn ttsort_compact_u64(x: [*]u64, marks: [*]const u8, n: c_longlong) c_longlong;
extern "c" fn ttsort_compact_bytes(buf: ?*anyopaque, marks: [*]const u8, n: c_longlong, elem_bytes: usize) c_longlong;

/// Returns the name of the active runtime SIMD backend (e.g., "avx512", "avx2", "neon", "portable").
pub fn backendName() []const u8 {
    return std.mem.span(ttsort_backend_name());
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

/// Constant-time top-k smallest selection into `out[0..@min(out.len, input.len)]` (ascending).
/// `input` and `out` must not overlap.
pub fn topk(comptime T: type, input: []const T, out: []T) void {
    if (input.len == 0 or out.len == 0) return;
    const n: c_longlong = @intCast(input.len);
    const k: c_longlong = @intCast(out.len);
    switch (T) {
        i32 => ttsort_int32_topk(input.ptr, n, k, out.ptr),
        u32 => ttsort_uint32_topk(input.ptr, n, k, out.ptr),
        f32 => ttsort_float32_topk(input.ptr, n, k, out.ptr),
        i64 => ttsort_int64_topk(input.ptr, n, k, out.ptr),
        u64 => ttsort_uint64_topk(input.ptr, n, k, out.ptr),
        f64 => ttsort_float64_topk(input.ptr, n, k, out.ptr),
        else => @compileError("ttsort.topk: unsupported type " ++ @typeName(T)),
    }
}

/// Constant-time top-k largest selection into `out[0..@min(out.len, input.len)]` (descending).
/// `input` and `out` must not overlap.
pub fn topkLargest(comptime T: type, input: []const T, out: []T) void {
    if (input.len == 0 or out.len == 0) return;
    const n: c_longlong = @intCast(input.len);
    const k: c_longlong = @intCast(out.len);
    switch (T) {
        i32 => ttsort_int32_topk_largest(input.ptr, n, k, out.ptr),
        u32 => ttsort_uint32_topk_largest(input.ptr, n, k, out.ptr),
        f32 => ttsort_float32_topk_largest(input.ptr, n, k, out.ptr),
        i64 => ttsort_int64_topk_largest(input.ptr, n, k, out.ptr),
        u64 => ttsort_uint64_topk_largest(input.ptr, n, k, out.ptr),
        f64 => ttsort_float64_topk_largest(input.ptr, n, k, out.ptr),
        else => @compileError("ttsort.topkLargest: unsupported type " ++ @typeName(T)),
    }
}

/// Constant-time O(N) order-statistic selection: returns `sorted[k]`.
/// Returns 0 / 0.0 when `input.len == 0`; clamps `k` to `[0, input.len - 1]`.
pub fn select(comptime T: type, input: []const T, k: usize) T {
    const n: c_longlong = @intCast(input.len);
    const kc: c_longlong = if (input.len == 0) 0 else @intCast(@min(k, input.len - 1));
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

/// Constant-time lower median at `sorted[(input.len - 1) / 2]`.
/// Returns 0 / 0.0 when `input.len == 0`.
pub fn median(comptime T: type, input: []const T) T {
    const n: c_longlong = @intCast(input.len);
    return switch (T) {
        i16 => ttsort_int16_median(input.ptr, n),
        u16 => ttsort_uint16_median(input.ptr, n),
        i32 => ttsort_int32_median(input.ptr, n),
        u32 => ttsort_uint32_median(input.ptr, n),
        f32 => ttsort_float32_median(input.ptr, n),
        i64 => ttsort_int64_median(input.ptr, n),
        u64 => ttsort_uint64_median(input.ptr, n),
        f64 => ttsort_float64_median(input.ptr, n),
        else => @compileError("ttsort.median: unsupported type " ++ @typeName(T)),
    };
}

/// Oblivious tight compaction (ORCompact): stably moves marked elements to `slice[0..m]`
/// and returns `m`. Any non-zero byte in `marks` counts as marked.
/// `slice` and `marks` must have equal length and must not overlap.
pub fn compact(comptime T: type, slice: []T, marks: []const u8) usize {
    std.debug.assert(slice.len == marks.len);
    if (slice.len == 0) return 0;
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
    return @intCast(m);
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

fn lessThan(comptime T: type) fn (void, T, T) bool {
    return struct {
        fn cmp(_: void, a: T, b: T) bool {
            return switch (@typeInfo(T)) {
                .float => floatKey(T, a) < floatKey(T, b),
                else => a < b,
            };
        }
    }.cmp;
}

fn greaterThan(comptime T: type) fn (void, T, T) bool {
    return struct {
        fn cmp(_: void, a: T, b: T) bool {
            return switch (@typeInfo(T)) {
                .float => floatKey(T, a) > floatKey(T, b),
                else => a > b,
            };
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
            topk(T, input[0..n], out[0..k]);
            for (0..m) |i| try expectEqualElem(T, sorted[i], out[i]);

            @memcpy(sorted[0..n], input[0..n]);
            std.mem.sort(T, sorted[0..n], {}, greaterThan(T));
            topkLargest(T, input[0..n], out[0..k]);
            for (0..m) |i| try expectEqualElem(T, sorted[i], out[i]);
        }
    }
}

fn testSelectMedianType(comptime T: type) !void {
    var prng = std.Random.DefaultPrng.init(0x5e1e_c700_0000_0001 ^ @sizeOf(T));
    var input: [257]T = undefined;
    var sorted: [257]T = undefined;

    // Empty input returns 0 / 0.0.
    try expectEqualElem(T, @as(T, 0), select(T, input[0..0], 0));
    try expectEqualElem(T, @as(T, 0), median(T, input[0..0]));

    for ([_]usize{ 1, 2, 3, 7, 8, 16, 31, 64, 129, 257 }) |n| {
        fillRandom(T, &prng, input[0..n]);
        @memcpy(sorted[0..n], input[0..n]);
        std.mem.sort(T, sorted[0..n], {}, lessThan(T));

        try expectEqualElem(T, sorted[0], select(T, input[0..n], 0));
        try expectEqualElem(T, sorted[n / 2], select(T, input[0..n], n / 2));
        try expectEqualElem(T, sorted[n - 1], select(T, input[0..n], n - 1));
        try expectEqualElem(T, sorted[n - 1], select(T, input[0..n], n + 10));
        try expectEqualElem(T, sorted[(n - 1) / 2], median(T, input[0..n]));
    }
}

test "backendName returns non-empty known backend" {
    const name = backendName();
    try testing.expect(name.len > 0);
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

test "compact u32, u64, and [12]u8 preserves relative order" {
    var prng = std.Random.DefaultPrng.init(0xc0a9_ac70_1234_5678);
    const rand = prng.random();

    // u32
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
        const m = compact(u32, data[0..n], marks[0..n]);
        try testing.expectEqual(exp_len, m);
        try testing.expectEqualSlices(u32, expected[0..exp_len], data[0..m]);
    }

    // u64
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
        const m = compact(u64, data[0..n], marks[0..n]);
        try testing.expectEqual(exp_len, m);
        try testing.expectEqualSlices(u64, expected[0..exp_len], data[0..m]);
    }

    // [12]u8 via ttsort_compact_bytes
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
        const m = compact([12]u8, data[0..n], marks[0..n]);
        try testing.expectEqual(exp_len, m);
        try testing.expectEqualSlices([12]u8, expected[0..exp_len], data[0..m]);
    }
}
