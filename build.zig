const std = @import("std");

fn concatFlags(
    allocator: std.mem.Allocator,
    base: []const []const u8,
    extra: []const []const u8,
) []const []const u8 {
    var list: std.ArrayListUnmanaged([]const u8) = .empty;
    list.appendSlice(allocator, base) catch @panic("OOM");
    list.appendSlice(allocator, extra) catch @panic("OOM");
    return list.toOwnedSlice(allocator) catch @panic("OOM");
}

fn addSimdObject(
    b: *std.Build,
    lib: *std.Build.Step.Compile,
    name: []const u8,
    base_target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    extra_features: std.Target.Cpu.Feature.Set,
    file: std.Build.LazyPath,
    flags: []const []const u8,
) void {
    var query = base_target.query;
    query.cpu_features_add.addFeatureSet(extra_features);
    query.cpu_features_sub.removeFeatureSet(extra_features);
    const obj_mod = b.createModule(.{
        .target = b.resolveTargetQuery(query),
        .optimize = optimize,
        .link_libc = true,
    });
    obj_mod.addIncludePath(b.path("include"));
    obj_mod.addIncludePath(b.path("src"));
    obj_mod.addCSourceFile(.{
        .file = file,
        .flags = flags,
    });
    const obj = b.addObject(.{
        .name = name,
        .root_module = obj_mod,
    });
    lib.root_module.addObject(obj);
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const no_alloc = b.option(
        bool,
        "no_alloc",
        "Disable heap allocation (defines TTSORT_NO_MALLOC and defaults TTSORT_MAX_STACK_BYTES=4096)",
    ) orelse false;
    const max_stack_bytes = b.option(
        u32,
        "max_stack_bytes",
        "Maximum stack bytes for temporary buffers (TTSORT_MAX_STACK_BYTES)",
    ) orelse (if (no_alloc) @as(?u32, 4096) else null);

    const os_tag = target.result.os.tag;

    // Always compile C kernels at -O3 so branchless constant-time codegen holds in Debug builds.
    var base_flags_list: std.ArrayListUnmanaged([]const u8) = .empty;
    base_flags_list.appendSlice(b.allocator, &.{
        "-O3",
        "-std=c99",
        "-fno-strict-aliasing",
        "-fvisibility=hidden",
    }) catch @panic("OOM");
    if (no_alloc) {
        base_flags_list.append(b.allocator, "-DTTSORT_NO_MALLOC") catch @panic("OOM");
    }
    if (max_stack_bytes) |bytes| {
        base_flags_list.append(b.allocator, b.fmt("-DTTSORT_MAX_STACK_BYTES={d}", .{bytes})) catch @panic("OOM");
    }
    const base_flags = base_flags_list.toOwnedSlice(b.allocator) catch @panic("OOM");

    const lib_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    lib_mod.addIncludePath(b.path("include"));
    lib_mod.addIncludePath(b.path("src"));

    const lib = b.addLibrary(.{
        .linkage = .static,
        .name = "ttsort",
        .root_module = lib_mod,
    });
    lib.installHeader(b.path("include/ttsort.h"), "ttsort.h");

    var dispatch_extra: std.ArrayListUnmanaged([]const u8) = .empty;

    switch (target.result.cpu.arch) {
        .x86_64 => {
            if (os_tag != .freestanding and os_tag != .uefi) {
                dispatch_extra.appendSlice(b.allocator, &.{
                    "-DTTSORT_ENABLE_SSE42",
                    "-DTTSORT_ENABLE_AVX2",
                    "-DTTSORT_ENABLE_AVX512",
                }) catch @panic("OOM");
                addSimdObject(
                    b,
                    lib,
                    "ttsort_sse42",
                    target,
                    optimize,
                    std.Target.x86.featureSet(&.{.sse4_2}),
                    b.path("src/ttsort_sse42.c"),
                    concatFlags(b.allocator, base_flags, &.{
                        "-msse4.2",
                        "-DTTSORT_ENABLE_SSE42",
                    }),
                );
                addSimdObject(
                    b,
                    lib,
                    "ttsort_avx2",
                    target,
                    optimize,
                    std.Target.x86.featureSet(&.{.avx2}),
                    b.path("src/ttsort_avx2.c"),
                    concatFlags(b.allocator, base_flags, &.{
                        "-mavx2",
                        "-DTTSORT_ENABLE_AVX2",
                    }),
                );
                addSimdObject(
                    b,
                    lib,
                    "ttsort_avx512",
                    target,
                    optimize,
                    std.Target.x86.featureSet(&.{ .avx2, .avx512f, .avx512vl, .avx512dq, .avx512bw, .evex512 }),
                    b.path("src/ttsort_avx512.c"),
                    concatFlags(b.allocator, base_flags, &.{
                        "-mavx512f",
                        "-mavx512vl",
                        "-mavx512dq",
                        "-mavx512bw",
                        "-DTTSORT_ENABLE_AVX2",
                        "-DTTSORT_ENABLE_AVX512",
                    }),
                );
            }
        },
        .aarch64 => {
            const enable_neon = std.Target.aarch64.featureSetHas(target.result.cpu.features, .neon);
            const enable_sve = os_tag == .linux or os_tag == .freebsd;
            if (enable_neon) {
                dispatch_extra.append(b.allocator, "-DTTSORT_ENABLE_NEON") catch @panic("OOM");
                addSimdObject(
                    b,
                    lib,
                    "ttsort_neon",
                    target,
                    optimize,
                    std.Target.aarch64.featureSet(&.{.neon}),
                    b.path("src/ttsort_neon.c"),
                    concatFlags(b.allocator, base_flags, &.{
                        "-DTTSORT_ENABLE_NEON",
                    }),
                );
            }
            if (enable_sve) {
                dispatch_extra.append(b.allocator, "-DTTSORT_ENABLE_SVE") catch @panic("OOM");
                addSimdObject(
                    b,
                    lib,
                    "ttsort_sve",
                    target,
                    optimize,
                    std.Target.aarch64.featureSet(&.{.sve}),
                    b.path("src/ttsort_sve.c"),
                    concatFlags(b.allocator, base_flags, &.{
                        "-march=armv8-a+sve",
                        "-DTTSORT_ENABLE_SVE",
                    }),
                );
            }
        },
        .riscv64 => {
            if (os_tag == .linux or std.Target.riscv.featureSetHas(target.result.cpu.features, .v)) {
                dispatch_extra.append(b.allocator, "-DTTSORT_ENABLE_RVV") catch @panic("OOM");
                addSimdObject(
                    b,
                    lib,
                    "ttsort_rvv",
                    target,
                    optimize,
                    std.Target.riscv.featureSet(&.{.v}),
                    b.path("src/ttsort_rvv.c"),
                    concatFlags(b.allocator, base_flags, &.{
                        "-march=rv64gcv",
                        "-DTTSORT_ENABLE_RVV",
                    }),
                );
            }
        },
        .wasm32 => {
            if (std.Target.wasm.featureSetHas(target.result.cpu.features, .simd128)) {
                dispatch_extra.append(b.allocator, "-DTTSORT_ENABLE_WASM128") catch @panic("OOM");
                addSimdObject(
                    b,
                    lib,
                    "ttsort_wasm128",
                    target,
                    optimize,
                    std.Target.wasm.featureSet(&.{.simd128}),
                    b.path("src/ttsort_wasm128.c"),
                    concatFlags(b.allocator, base_flags, &.{
                        "-msimd128",
                        "-DTTSORT_ENABLE_WASM128",
                    }),
                );
            }
        },
        else => {},
    }

    lib_mod.addCSourceFile(.{
        .file = b.path("src/ttsort_dispatch.c"),
        .flags = concatFlags(b.allocator, base_flags, dispatch_extra.items),
    });
    lib_mod.addCSourceFile(.{
        .file = b.path("src/ttsort_portable.c"),
        .flags = base_flags,
    });

    b.installArtifact(lib);

    const mod = b.addModule("ttsort", .{
        .root_source_file = b.path("zig/ttsort.zig"),
        .target = target,
        .optimize = optimize,
    });
    mod.linkLibrary(lib);

    const test_mod = b.createModule(.{
        .root_source_file = b.path("zig/ttsort.zig"),
        .target = target,
        .optimize = optimize,
    });
    test_mod.linkLibrary(lib);

    const unit_tests = b.addTest(.{
        .root_module = test_mod,
    });

    const run_unit_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run ttsort unit tests");
    test_step.dependOn(&run_unit_tests.step);
}
