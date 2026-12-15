use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(have_x86_simd_sort)");
    println!("cargo:rerun-if-env-changed=SRR_CPP_DIR");
    println!("cargo:rerun-if-env-changed=SRR_HAVE_AVX512");
    println!("cargo:rerun-if-changed=src/cpp_bridge.cpp");

    let srr_cpp = PathBuf::from(env::var("SRR_CPP_DIR").expect("SRR_CPP_DIR must be set"));
    let have_avx512 = env::var("SRR_HAVE_AVX512").as_deref() == Ok("1");

    let mut b = cc::Build::new();
    b.cpp(true)
        .opt_level(3)
        .flag("-std=c++17")
        .define("HWY_COMPILE_ONLY_STATIC", None)
        .warnings(false)
        .include(&srr_cpp)
        .file("src/cpp_bridge.cpp");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        b.flag("-mcpu=native");
    } else {
        b.flag("-march=native").flag("-mtune=native");
    }

    if have_avx512 {
        b.define("HAVE_X86_SIMD_SORT", None);
        println!("cargo:rustc-cfg=have_x86_simd_sort");
    }

    b.compile("srr_cpp_bridge");
}
