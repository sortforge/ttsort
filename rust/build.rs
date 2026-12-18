//! Build script compiling the C99 `ttsort` backends via `cc`.

use std::env;
use std::path::PathBuf;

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
    "src/ttsort_vec128_32.inc",
    "src/ttsort_vec128_64.inc",
    "src/ttsort_vec128_i16.inc",
    "src/ttsort_avx2_32.inc",
    "src/ttsort_avx2_i64.inc",
    "src/ttsort_avx2_i16.inc",
    "src/ttsort_avx512_32.inc",
    "src/ttsort_avx512_64.inc",
    "src/ttsort_avx512_i16.inc",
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

struct BuildCtx {
    root: PathBuf,
    is_msvc: bool,
    no_alloc: bool,
}

impl BuildCtx {
    fn base(&self) -> cc::Build {
        let mut b = cc::Build::new();
        // Always compile C kernels at -O3 so branchless constant-time codegen holds in debug builds.
        b.include(self.root.join("include"))
            .include(self.root.join("src"))
            .opt_level(3)
            .warnings(true);
        if !self.is_msvc {
            b.flag("-std=c99")
                .flag("-fno-strict-aliasing")
                .flag("-fvisibility=hidden")
                .define("TTSORT_API", Some(""));
        }
        if self.no_alloc {
            b.define("TTSORT_NO_MALLOC", None);
        }
        b
    }

    fn compile(&self, src: &str, lib: &str, flags: &[&str], defines: &[&str]) {
        let mut b = self.base();
        b.file(self.root.join(src));
        for flag in flags {
            b.flag(flag);
        }
        for def in defines {
            b.define(def, None);
        }
        b.compile(lib);
    }

    fn compile_x86_backends(&self) {
        let avx512_flags: &[&str] = if self.is_msvc {
            &["/arch:AVX512"]
        } else {
            &["-mavx512f", "-mavx512vl", "-mavx512dq", "-mavx512bw"]
        };
        let avx2_flags: &[&str] = if self.is_msvc {
            &["/arch:AVX2"]
        } else {
            &["-mavx2"]
        };
        let sse42_flags: &[&str] = if self.is_msvc { &[] } else { &["-msse4.2"] };

        self.compile(
            "src/ttsort_avx512.c",
            "ttsort_avx512",
            avx512_flags,
            &["TTSORT_ENABLE_AVX2", "TTSORT_ENABLE_AVX512"],
        );
        self.compile(
            "src/ttsort_avx2.c",
            "ttsort_avx2",
            avx2_flags,
            &["TTSORT_ENABLE_AVX2"],
        );
        self.compile(
            "src/ttsort_sse42.c",
            "ttsort_sse42",
            sse42_flags,
            &["TTSORT_ENABLE_SSE42"],
        );
    }
}

fn main() {
    let ctx = BuildCtx {
        root: PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR")),
        is_msvc: cc::Build::new().get_compiler().is_like_msvc(),
        no_alloc: env::var_os("CARGO_FEATURE_ALLOC").is_none(),
    };
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();

    let enable_x86_simd = arch == "x86_64" && !matches!(target_os.as_str(), "none" | "uefi");
    let enable_neon = arch == "aarch64" && features.split(',').any(|f| f == "neon");
    let enable_sve = arch == "aarch64"
        && matches!(target_os.as_str(), "linux" | "android" | "freebsd")
        && !ctx.is_msvc
        && cc::Build::new()
            .is_flag_supported("-march=armv8-a+sve")
            .unwrap_or(false);
    let enable_rvv = arch == "riscv64"
        && !ctx.is_msvc
        && (target_os == "linux" || features.split(',').any(|f| f == "v"))
        && cc::Build::new()
            .is_flag_supported("-march=rv64gcv")
            .unwrap_or(false);
    let enable_wasm128 = arch == "wasm32" && features.split(',').any(|f| f == "simd128");

    for rel in SOURCES {
        println!("cargo:rerun-if-changed={}", ctx.root.join(rel).display());
    }

    // Acyclic archive order: dispatch -> ISA backends -> portable.
    let mut dispatch = ctx.base();
    dispatch.file(ctx.root.join("src/ttsort_dispatch.c"));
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
        ctx.compile_x86_backends();
    } else if enable_neon || enable_sve {
        if enable_sve {
            ctx.compile(
                "src/ttsort_sve.c",
                "ttsort_sve",
                &["-march=armv8-a+sve"],
                &["TTSORT_ENABLE_SVE"],
            );
        }
        if enable_neon {
            ctx.compile(
                "src/ttsort_neon.c",
                "ttsort_neon",
                &[],
                &["TTSORT_ENABLE_NEON"],
            );
        }
    } else if enable_rvv {
        ctx.compile(
            "src/ttsort_rvv.c",
            "ttsort_rvv",
            &["-march=rv64gcv"],
            &["TTSORT_ENABLE_RVV"],
        );
    } else if enable_wasm128 {
        ctx.compile(
            "src/ttsort_wasm128.c",
            "ttsort_wasm128",
            &["-msimd128"],
            &["TTSORT_ENABLE_WASM128"],
        );
    }

    ctx.compile("src/ttsort_portable.c", "ttsort_portable", &[], &[]);
}
