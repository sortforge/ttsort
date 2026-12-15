//! Build script compiling the C99 `ttsort` backends via `cc`.

use std::env;
use std::path::{Path, PathBuf};

const SOURCES: &[&str] = &[
    "include/ttsort.h",
    "src/ttsort_internal.h",
    "src/ttsort_vpm.inc",
    "src/ttsort_merge.inc",
    "src/ttsort_topk.inc",
    "src/ttsort_topk_vec.inc",
    "src/ttsort_compact.inc",
    "src/ttsort_select.inc",
    "src/ttsort_kv.inc",
    "src/ttsort_16.inc",
    "src/ttsort_128.inc",
    "src/ttsort_pub_sort.inc",
    "src/ttsort_vec128.inc",
    "src/ttsort_vla_core.inc",
    "src/ttsort_vla.inc",
    "src/ttsort_dispatch.c",
    "src/ttsort_sse42.c",
    "src/ttsort_avx2.c",
    "src/ttsort_avx512.c",
    "src/ttsort_neon.c",
    "src/ttsort_sve.c",
    "src/ttsort_rvv.c",
    "src/ttsort_wasm128.c",
    "src/ttsort_portable.c",
];

fn base_build(root: &Path, is_msvc: bool, no_alloc: bool) -> cc::Build {
    let mut b = cc::Build::new();
    // Always compile C kernels at -O3 so branchless constant-time codegen holds in debug builds.
    b.include(root.join("include"))
        .include(root.join("src"))
        .opt_level(3)
        .warnings(true);
    if !is_msvc {
        b.flag("-std=c99")
            .flag("-fno-strict-aliasing")
            .flag("-fvisibility=hidden")
            .define("TTSORT_API", Some(""));
    }
    if no_alloc {
        b.define("TTSORT_NO_MALLOC", None);
    }
    b
}

fn compile_x86_backends(root: &Path, is_msvc: bool, no_alloc: bool) {
    let mut avx512 = base_build(root, is_msvc, no_alloc);
    avx512
        .file(root.join("src/ttsort_avx512.c"))
        .define("TTSORT_ENABLE_AVX2", None)
        .define("TTSORT_ENABLE_AVX512", None);
    if is_msvc {
        avx512.flag("/arch:AVX512");
    } else {
        avx512
            .flag("-mavx512f")
            .flag("-mavx512vl")
            .flag("-mavx512dq")
            .flag("-mavx512bw");
    }
    avx512.compile("ttsort_avx512");

    let mut avx2 = base_build(root, is_msvc, no_alloc);
    avx2.file(root.join("src/ttsort_avx2.c"))
        .define("TTSORT_ENABLE_AVX2", None);
    if is_msvc {
        avx2.flag("/arch:AVX2");
    } else {
        avx2.flag("-mavx2");
    }
    avx2.compile("ttsort_avx2");

    let mut sse42 = base_build(root, is_msvc, no_alloc);
    sse42
        .file(root.join("src/ttsort_sse42.c"))
        .define("TTSORT_ENABLE_SSE42", None);
    if !is_msvc {
        sse42.flag("-msse4.2");
    }
    sse42.compile("ttsort_sse42");
}

fn main() {
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let is_msvc = cc::Build::new().get_compiler().is_like_msvc();
    let no_alloc = env::var_os("CARGO_FEATURE_ALLOC").is_none();

    let enable_x86_simd = arch == "x86_64" && !matches!(target_os.as_str(), "none" | "uefi");
    let enable_neon = arch == "aarch64" && features.split(',').any(|f| f == "neon");
    let enable_sve = arch == "aarch64"
        && matches!(target_os.as_str(), "linux" | "android" | "freebsd")
        && !is_msvc
        && cc::Build::new()
            .is_flag_supported("-march=armv8-a+sve")
            .unwrap_or(false);
    let enable_rvv = arch == "riscv64"
        && !is_msvc
        && (target_os == "linux" || features.split(',').any(|f| f == "v"))
        && cc::Build::new()
            .is_flag_supported("-march=rv64gcv")
            .unwrap_or(false);
    let enable_wasm128 = arch == "wasm32" && features.split(',').any(|f| f == "simd128");

    for rel in SOURCES {
        println!("cargo:rerun-if-changed={}", root.join(rel).display());
    }

    // Acyclic archive order: dispatch -> ISA backends -> portable.
    let mut dispatch = base_build(&root, is_msvc, no_alloc);
    dispatch.file(root.join("src/ttsort_dispatch.c"));
    if enable_x86_simd {
        dispatch
            .define("TTSORT_ENABLE_SSE42", None)
            .define("TTSORT_ENABLE_AVX2", None)
            .define("TTSORT_ENABLE_AVX512", None);
    } else if enable_neon || enable_sve {
        if enable_neon {
            dispatch.define("TTSORT_ENABLE_NEON", None);
        }
        if enable_sve {
            dispatch.define("TTSORT_ENABLE_SVE", None);
        }
    } else if enable_rvv {
        dispatch.define("TTSORT_ENABLE_RVV", None);
    } else if enable_wasm128 {
        dispatch
            .flag("-msimd128")
            .define("TTSORT_ENABLE_WASM128", None);
    }
    dispatch.compile("ttsort_dispatch");

    if enable_x86_simd {
        compile_x86_backends(&root, is_msvc, no_alloc);
    } else if enable_neon || enable_sve {
        if enable_sve {
            let mut sve = base_build(&root, is_msvc, no_alloc);
            sve.file(root.join("src/ttsort_sve.c"))
                .flag("-march=armv8-a+sve")
                .define("TTSORT_ENABLE_SVE", None);
            sve.compile("ttsort_sve");
        }
        if enable_neon {
            let mut neon = base_build(&root, is_msvc, no_alloc);
            neon.file(root.join("src/ttsort_neon.c"))
                .define("TTSORT_ENABLE_NEON", None);
            neon.compile("ttsort_neon");
        }
    } else if enable_rvv {
        let mut rvv = base_build(&root, is_msvc, no_alloc);
        rvv.file(root.join("src/ttsort_rvv.c"))
            .flag("-march=rv64gcv")
            .define("TTSORT_ENABLE_RVV", None);
        rvv.compile("ttsort_rvv");
    } else if enable_wasm128 {
        let mut wasm128 = base_build(&root, is_msvc, no_alloc);
        wasm128
            .file(root.join("src/ttsort_wasm128.c"))
            .flag("-msimd128")
            .define("TTSORT_ENABLE_WASM128", None);
        wasm128.compile("ttsort_wasm128");
    }

    let mut portable = base_build(&root, is_msvc, no_alloc);
    portable.file(root.join("src/ttsort_portable.c"));
    portable.compile("ttsort_portable");
}
