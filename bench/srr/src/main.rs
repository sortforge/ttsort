#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn now_ticks() -> u64 {
    let mut aux: u32 = 0;
    // SAFETY: rdtscp is available on all x86-64 CPUs targeted by this benchmark.
    unsafe { core::arch::x86_64::__rdtscp(&mut aux) }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn now_ticks() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_nanos() as u64
}

#[cfg(target_arch = "x86_64")]
const UNIT: &str = "cyc/el";
#[cfg(not(target_arch = "x86_64"))]
const UNIT: &str = "ns/el";

extern "C" {
    fn bench_cpp_std_i32(p: *mut i32, n: usize);
    fn bench_cpp_std_u64(p: *mut u64, n: usize);
    fn bench_cpp_pdq_i32(p: *mut i32, n: usize);
    fn bench_cpp_pdq_u64(p: *mut u64, n: usize);
    fn bench_cpp_vqsort_i32(p: *mut i32, n: usize);
    fn bench_cpp_vqsort_u64(p: *mut u64, n: usize);
    #[cfg(have_x86_simd_sort)]
    fn bench_cpp_x86simd_i32(p: *mut i32, n: usize);
    #[cfg(have_x86_simd_sort)]
    fn bench_cpp_x86simd_u64(p: *mut u64, n: usize);
}

fn splitmix64(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn make_i32(n: usize, dist: &str) -> Vec<i32> {
    let mut s = 0x1234_5678_9abc_def0u64;
    match dist {
        "random" => (0..n).map(|_| splitmix64(&mut s) as i32).collect(),
        "random_d20" => (0..n).map(|_| (splitmix64(&mut s) % 20) as i32).collect(),
        "descending" => (0..n).map(|i| (n - i) as i32).collect(),
        _ => unreachable!(),
    }
}

fn make_u64(n: usize, dist: &str) -> Vec<u64> {
    let mut s = 0x1234_5678_9abc_def0u64;
    match dist {
        "random" => (0..n).map(|_| splitmix64(&mut s)).collect(),
        "random_d20" => (0..n).map(|_| splitmix64(&mut s) % 20).collect(),
        "descending" => (0..n).map(|i| (n - i) as u64).collect(),
        _ => unreachable!(),
    }
}

fn bench_suite<T: Copy + Ord>(
    ty: &str,
    dist: &str,
    make: fn(usize, &str) -> Vec<T>,
    impls: &[(&str, fn(&mut [T]))],
) {
    const SIZES: [usize; 8] = [16, 64, 256, 761, 1024, 4096, 16384, 65536];
    const ROUNDS: usize = 5;

    println!(
        "\n=== sort-research-rs {ty} [{dist}] ({UNIT}, backend={:?}) ===",
        ttsort::backend()
    );
    print!("{:<7}", "N");
    for (name, _) in impls {
        print!(" | {:>11}", name);
    }
    print!(" | {:>9}", "vs vqsort");
    if cfg!(have_x86_simd_sort) {
        print!(" | {:>10}", "vs x86simd");
    }
    println!();

    for &n in &SIZES {
        let src = make(n, dist);
        let mut expected = src.clone();
        expected.sort();
        let mut buf = vec![src[0]; n];
        for (name, f) in impls {
            buf.copy_from_slice(&src);
            f(&mut buf);
            assert!(buf == expected, "MISMATCH {ty}/{dist}/{name} N={n}");
        }

        let iters = if n <= 1024 {
            15
        } else if n <= 16384 {
            7
        } else {
            5
        };
        let warm = if n <= 128 {
            256
        } else if n <= 2048 {
            24
        } else {
            3
        };
        let mut samples: Vec<Vec<u64>> = vec![Vec::with_capacity(ROUNDS * iters); impls.len()];

        for r in 0..ROUNDS {
            for j in 0..impls.len() {
                let k = (j + r) % impls.len();
                let f = impls[k].1;
                for _ in 0..warm {
                    buf.copy_from_slice(&src);
                    f(&mut buf);
                }
                for _ in 0..iters {
                    buf.copy_from_slice(&src);
                    let t0 = now_ticks();
                    f(&mut buf);
                    samples[k].push(now_ticks() - t0);
                }
            }
        }

        let mut meds = Vec::with_capacity(impls.len());
        for s in &mut samples {
            s.sort_unstable();
            meds.push(s[s.len() / 2] as f64 / n as f64);
        }

        print!("{:<7}", n);
        for m in &meds {
            print!(" | {:>11.2}", m);
        }
        let tt = meds[0];
        let vq = impls
            .iter()
            .position(|(k, _)| *k == "vqsort")
            .map(|i| meds[i]);
        match vq {
            Some(v) => print!(" | {:>8.2}x", v / tt),
            None => print!(" | {:>9}", "n/a"),
        }
        if cfg!(have_x86_simd_sort) {
            let x86 = impls
                .iter()
                .position(|(k, _)| *k == "x86-simd")
                .map(|i| meds[i]);
            match x86 {
                Some(v) => print!(" | {:>9.2}x", v / tt),
                None => print!(" | {:>10}", "n/a"),
            }
        }
        println!();
    }
}

fn main() {
    let mut i32_impls: Vec<(&str, fn(&mut [i32]))> = vec![
        ("ttsort", ttsort::sort),
        ("vqsort", |s| unsafe {
            bench_cpp_vqsort_i32(s.as_mut_ptr(), s.len());
        }),
    ];
    #[cfg(have_x86_simd_sort)]
    i32_impls.push(("x86-simd", |s| unsafe {
        bench_cpp_x86simd_i32(s.as_mut_ptr(), s.len());
    }));
    i32_impls.extend_from_slice(&[
        ("ipnsort", |s| s.sort_unstable()),
        ("driftsort", |s| s.sort()),
        ("radsort", radsort::sort),
        ("pdqsort", |s| unsafe {
            bench_cpp_pdq_i32(s.as_mut_ptr(), s.len());
        }),
        ("std::sort", |s| unsafe {
            bench_cpp_std_i32(s.as_mut_ptr(), s.len());
        }),
    ]);

    let mut u64_impls: Vec<(&str, fn(&mut [u64]))> = vec![
        ("ttsort", ttsort::sort),
        ("vqsort", |s| unsafe {
            bench_cpp_vqsort_u64(s.as_mut_ptr(), s.len());
        }),
    ];
    #[cfg(have_x86_simd_sort)]
    u64_impls.push(("x86-simd", |s| unsafe {
        bench_cpp_x86simd_u64(s.as_mut_ptr(), s.len());
    }));
    u64_impls.extend_from_slice(&[
        ("ipnsort", |s| s.sort_unstable()),
        ("driftsort", |s| s.sort()),
        ("radsort", radsort::sort),
        ("pdqsort", |s| unsafe {
            bench_cpp_pdq_u64(s.as_mut_ptr(), s.len());
        }),
        ("std::sort", |s| unsafe {
            bench_cpp_std_u64(s.as_mut_ptr(), s.len());
        }),
    ]);

    for dist in ["random", "random_d20", "descending"] {
        bench_suite("i32", dist, make_i32, &i32_impls);
    }
    for dist in ["random", "random_d20", "descending"] {
        bench_suite("u64", dist, make_u64, &u64_impls);
    }
}
