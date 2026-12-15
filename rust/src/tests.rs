extern crate alloc;

use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;

use crate::{
    argsort, argsort_down, argsort_down_with_scratch, argsort_scratch_bytes, argsort_with_scratch,
    argtopk, argtopk_largest, argtopk_largest_with_scratch, argtopk_scratch_bytes,
    argtopk_with_scratch, backend, compact, compact_bytes, median, select, sort, sort_down,
    sort_kv, sort_kv_down, topk, topk_kv, topk_kv_largest, topk_kv_largest_with_scratch,
    topk_kv_scratch_bytes, topk_kv_with_scratch, topk_largest, Backend, OrderSelectable,
    Selectable, Sortable,
};

fn next_u64(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

fn next_u32(state: &mut u64) -> u32 {
    let [_, _, _, _, b4, b5, b6, b7] = next_u64(state).to_le_bytes();
    u32::from_le_bytes([b4, b5, b6, b7])
}

fn next_i32(state: &mut u64) -> i32 {
    i32::from_ne_bytes(next_u32(state).to_ne_bytes())
}

fn next_i64(state: &mut u64) -> i64 {
    i64::from_ne_bytes(next_u64(state).to_ne_bytes())
}

fn next_u16(state: &mut u64) -> u16 {
    let [_, _, _, _, _, _, b6, b7] = next_u64(state).to_le_bytes();
    u16::from_le_bytes([b6, b7])
}

fn next_i16(state: &mut u64) -> i16 {
    i16::from_ne_bytes(next_u16(state).to_ne_bytes())
}

fn next_u128(state: &mut u64) -> u128 {
    let lo = u128::from(next_u64(state));
    let hi = u128::from(next_u64(state));
    (hi << 64) | lo
}

fn next_i128(state: &mut u64) -> i128 {
    i128::from_ne_bytes(next_u128(state).to_ne_bytes())
}

fn check_int_sort<T: Sortable + Ord + Copy + core::fmt::Debug>(n: usize, gen: impl FnMut() -> T) {
    let mut a: Vec<T> = core::iter::repeat_with(gen).take(n).collect();
    let mut expected = a.clone();
    sort(&mut a);
    expected.sort_unstable();
    assert_eq!(a, expected);
    sort_down(&mut a);
    expected.reverse();
    assert_eq!(a, expected);
}

fn check_select_and_topk<T: Selectable + OrderSelectable + Ord + Copy + core::fmt::Debug>(
    xs: &[T],
    k: usize,
) {
    let mut sorted = xs.to_vec();
    sorted.sort_unstable();
    let mut out = vec![sorted[0]; k];
    assert_eq!(topk(xs, &mut out), &sorted[..k]);
    let mut exp_max = sorted[sorted.len() - k..].to_vec();
    exp_max.reverse();
    assert_eq!(topk_largest(xs, &mut out), &exp_max[..]);
    assert_eq!(median(xs), Some(sorted[(xs.len() - 1) / 2]));
}

#[test]
fn detects_backend() {
    let b = backend();
    assert_eq!(b.to_string(), b.as_str());
    assert_eq!(b.as_ref(), b.as_str());
    assert_eq!(Backend::from_c_name(b.as_str().as_bytes()), b);
    for (v, s) in [
        (Backend::Avx512, "avx512"),
        (Backend::Avx2, "avx2"),
        (Backend::Sse42, "sse42"),
        (Backend::Sve, "sve"),
        (Backend::Neon, "neon"),
        (Backend::Rvv, "rvv"),
        (Backend::Wasm128, "wasm128"),
        (Backend::Portable, "portable"),
    ] {
        assert_eq!(v.as_str(), s);
        assert_eq!(Backend::from_c_name(s.as_bytes()), v);
    }
    assert_eq!(Backend::from_c_name(b"unknown"), Backend::Portable);
}

#[test]
fn sorts_all_integer_types() {
    let mut rng = 0x1234_5678_9abc_def0_u64;
    for n in [
        0, 1, 2, 7, 8, 16, 32, 64, 128, 256, 512, 761, 1024, 2048, 4096,
    ] {
        check_int_sort(n, || next_i16(&mut rng));
        check_int_sort(n, || next_u16(&mut rng));
        check_int_sort(n, || next_i32(&mut rng));
        check_int_sort(n, || next_u32(&mut rng));
        check_int_sort(n, || next_i64(&mut rng));
        check_int_sort(n, || next_u64(&mut rng));
    }
    for n in [0, 1, 2, 3, 4, 7, 8, 15, 16, 33, 64, 128, 257, 512] {
        check_int_sort(n, || next_u128(&mut rng));
        check_int_sort(n, || next_i128(&mut rng));
    }
    // 128-bit tie-breaking on identical hi words and signed/unsigned boundaries.
    let mut u128_edge = [
        u128::MAX,
        0,
        (1_u128 << 64) | 9,
        (1_u128 << 64) | 2,
        1_u128 << 64,
        u128::from(u64::MAX),
        (u128::from(u64::MAX) << 64) | 1,
    ];
    let mut exp_u128 = u128_edge;
    exp_u128.sort_unstable();
    sort(&mut u128_edge);
    assert_eq!(u128_edge, exp_u128);
    sort_down(&mut u128_edge);
    exp_u128.reverse();
    assert_eq!(u128_edge, exp_u128);

    let mut i128_edge = [
        i128::MAX,
        i128::MIN,
        -1,
        0,
        1,
        -(1_i128 << 64),
        -(1_i128 << 64) + 1,
        -(1_i128 << 64) - 1,
    ];
    let mut expected_signed_128 = i128_edge;
    expected_signed_128.sort_unstable();
    sort(&mut i128_edge);
    assert_eq!(i128_edge, expected_signed_128);
    sort_down(&mut i128_edge);
    expected_signed_128.reverse();
    assert_eq!(i128_edge, expected_signed_128);
}

#[test]
fn sorts_floats_in_ieee754_total_order() {
    let neg_nan = f32::from_bits(0xFFFF_FFFF);
    let pos_nan = f32::from_bits(0x7FC0_0001);
    let mut f = [
        3.5_f32,
        pos_nan,
        -0.0,
        0.0,
        f32::NEG_INFINITY,
        f32::INFINITY,
        neg_nan,
        -3.5,
    ];
    let mut exp_f = f;
    exp_f.sort_by(f32::total_cmp);
    sort(&mut f);
    assert_eq!(f.map(f32::to_bits), exp_f.map(f32::to_bits));
    sort_down(&mut f);
    exp_f.reverse();
    assert_eq!(f.map(f32::to_bits), exp_f.map(f32::to_bits));

    let neg_nan64 = f64::from_bits(0xFFFF_FFFF_FFFF_FFFF);
    let pos_nan64 = f64::from_bits(0x7FF8_0000_0000_0001);
    let mut d = [
        2.25_f64,
        pos_nan64,
        -0.0,
        0.0,
        f64::NEG_INFINITY,
        f64::INFINITY,
        neg_nan64,
        -2.25,
    ];
    let mut exp_d = d;
    exp_d.sort_by(f64::total_cmp);
    sort(&mut d);
    assert_eq!(d.map(f64::to_bits), exp_d.map(f64::to_bits));
    sort_down(&mut d);
    exp_d.reverse();
    assert_eq!(d.map(f64::to_bits), exp_d.map(f64::to_bits));
}

#[test]
fn selects_topk_and_median_all_types() {
    assert_eq!(median::<i32>(&[]), None);
    assert_eq!(median::<u32>(&[]), None);
    assert_eq!(median::<f32>(&[]), None);
    assert_eq!(median::<i64>(&[]), None);
    assert_eq!(median::<u64>(&[]), None);
    assert_eq!(median::<f64>(&[]), None);
    assert_eq!(select::<i32>(&[], 0), None);
    assert_eq!(select(&[5_i32], 1), None);

    let mut empty_out = [99_i32; 4];
    assert_eq!(topk(&[], &mut empty_out), []);
    assert_eq!(topk(&[7_i32, 3], &mut empty_out), &[3, 7]);

    let mut rng = 0xfedc_ba98_7654_3210_u64;
    let xs32: Vec<i32> = (0..1024).map(|_| next_i32(&mut rng)).collect();
    let big32: Vec<i32> = (0..2048).map(|_| next_i32(&mut rng)).collect();
    let xs64: Vec<i64> = (0..512).map(|_| next_i64(&mut rng)).collect();
    let big64: Vec<i64> = (0..1024).map(|_| next_i64(&mut rng)).collect();

    check_select_and_topk(&xs32, 8);
    check_select_and_topk(&big32, 64);
    check_select_and_topk(&xs64, 12);
    check_select_and_topk(&big64, 64);

    let unsigned32: Vec<u32> = (0..300).map(|_| next_u32(&mut rng)).collect();
    let mut ref_unsigned32 = unsigned32.clone();
    sort(&mut ref_unsigned32);
    for k in [0, 1, 75, 149, 150, 299] {
        assert_eq!(select(&unsigned32, k), Some(ref_unsigned32[k]));
    }
    assert_eq!(median(&unsigned32), Some(ref_unsigned32[149]));

    let unsigned64: Vec<u64> = (0..300).map(|_| next_u64(&mut rng)).collect();
    let mut ref_unsigned64 = unsigned64.clone();
    sort(&mut ref_unsigned64);
    assert_eq!(select(&unsigned64, 0), Some(ref_unsigned64[0]));
    assert_eq!(median(&unsigned64), Some(ref_unsigned64[149]));

    let single_floats: Vec<f32> = (0..300)
        .map(|_| f32::from((next_i32(&mut rng) % 1000) as i16) * 0.25)
        .collect();
    let mut ref_single = single_floats.clone();
    sort(&mut ref_single);
    assert_eq!(
        median(&single_floats).map(f32::to_bits),
        Some(ref_single[149].to_bits())
    );

    let double_floats: Vec<f64> = (0..300)
        .map(|_| f64::from(next_i32(&mut rng) % 1000) * 0.25)
        .collect();
    let mut ref_double = double_floats.clone();
    sort(&mut ref_double);
    assert_eq!(
        select(&double_floats, 150).map(f64::to_bits),
        Some(ref_double[150].to_bits())
    );
    assert_eq!(
        median(&double_floats).map(f64::to_bits),
        Some(ref_double[149].to_bits())
    );
}

#[test]
fn compacts_scalars_bytes_and_fixed_arrays() {
    let mut rng = 0x55aa_1337_dead_beef_u64;
    for n in [0, 1, 7, 16, 33, 128, 761, 1024] {
        let mut xs: Vec<u32> = (0..n).map(|i| u32::try_from(i).unwrap() * 3 + 1).collect();
        let marks: Vec<u8> = (0..n)
            .map(|_| match next_u64(&mut rng) & 3 {
                0 => 0,
                1 => 1,
                2 => 0x80,
                _ => 0xFF,
            })
            .collect();
        let expected: Vec<u32> = xs
            .iter()
            .zip(&marks)
            .filter_map(|(&x, &m)| (m != 0).then_some(x))
            .collect();
        let m = compact(&mut xs, &marks);
        assert_eq!(m, expected.len());
        assert_eq!(&xs[..m], &expected[..]);

        let mut x64: Vec<u64> = (0..n).map(|i| i as u64 + 10).collect();
        let exp64: Vec<u64> = x64
            .iter()
            .zip(&marks)
            .filter_map(|(&x, &m)| (m != 0).then_some(x))
            .collect();
        let m64 = compact(&mut x64, &marks);
        assert_eq!(m64, exp64.len());
        assert_eq!(&x64[..m64], &exp64[..]);

        let mut recs: Vec<[u8; 24]> = (0..n)
            .map(|i| {
                let mut r = [0u8; 24];
                r[..8].copy_from_slice(&(i as u64).to_le_bytes());
                r
            })
            .collect();
        let exp_recs: Vec<[u8; 24]> = recs
            .iter()
            .zip(&marks)
            .filter_map(|(&r, &mk)| (mk != 0).then_some(r))
            .collect();
        let mr = compact(&mut recs, &marks);
        assert_eq!(mr, exp_recs.len());
        assert_eq!(&recs[..mr], &exp_recs[..]);

        let mut raw = vec![0u8; n * 13];
        let mut exp_raw = Vec::new();
        for i in 0..n {
            raw[i * 13] = u8::try_from(i & 0xFF).unwrap();
            raw[i * 13 + 12] = u8::try_from((i * 7) & 0xFF).unwrap();
            if marks[i] != 0 {
                exp_raw.extend_from_slice(&raw[i * 13..(i + 1) * 13]);
            }
        }
        let m_raw = compact_bytes(&mut raw, 13, &marks);
        assert_eq!(m_raw, expected.len());
        assert_eq!(&raw[..m_raw * 13], &exp_raw[..]);

        let mut i16s: Vec<i16> = (0..n)
            .map(|i| i16::try_from(i).unwrap().wrapping_mul(-37))
            .collect();
        let exp_i16: Vec<i16> = i16s
            .iter()
            .zip(&marks)
            .filter_map(|(&x, &mk)| (mk != 0).then_some(x))
            .collect();
        let m16 = compact(&mut i16s, &marks);
        assert_eq!(&i16s[..m16], &exp_i16[..]);

        let mut u128s: Vec<u128> = (0..n)
            .map(|i| (u128::from(i as u64) << 64) | 0xA5)
            .collect();
        let exp_u128: Vec<u128> = u128s
            .iter()
            .zip(&marks)
            .filter_map(|(&x, &mk)| (mk != 0).then_some(x))
            .collect();
        let m128 = compact(&mut u128s, &marks);
        assert_eq!(&u128s[..m128], &exp_u128[..]);
    }
    let mut zst_arr = [[0u8; 0]; 5];
    assert_eq!(compact(&mut zst_arr, &[0, 1, 0, 2, 1]), 3);
    assert_eq!(compact_bytes(&mut [], 0, &[0, 1, 0, 1]), 2);
}

fn check_kv_sorted<K: crate::KvSortable<V> + Copy, V: Copy>(
    orig_keys: &[K],
    orig_vals: &[V],
    val_idx: impl Fn(V) -> usize,
    cmp: impl Fn(&K, &K) -> core::cmp::Ordering,
    eq_bits: impl Fn(K, K) -> bool,
) -> Vec<K> {
    let mut keys = orig_keys.to_vec();
    let mut vals = orig_vals.to_vec();
    sort_kv(&mut keys, &mut vals);
    assert!(keys
        .windows(2)
        .all(|w| cmp(&w[0], &w[1]) != core::cmp::Ordering::Greater));
    let mut seen = vec![false; orig_keys.len()];
    for (&k, &v) in keys.iter().zip(&vals) {
        let idx = val_idx(v);
        assert!(!seen[idx]);
        seen[idx] = true;
        assert!(eq_bits(orig_keys[idx], k));
    }
    keys
}

fn check_kv_sorted_down<K: crate::KvSortable<V> + Copy, V: Copy>(
    orig_keys: &[K],
    orig_vals: &[V],
    val_idx: impl Fn(V) -> usize,
    cmp: impl Fn(&K, &K) -> core::cmp::Ordering,
    eq_bits: impl Fn(K, K) -> bool,
) -> Vec<K> {
    let mut keys = orig_keys.to_vec();
    let mut vals = orig_vals.to_vec();
    sort_kv_down(&mut keys, &mut vals);
    assert!(keys
        .windows(2)
        .all(|w| cmp(&w[0], &w[1]) != core::cmp::Ordering::Less));
    let mut seen = vec![false; orig_keys.len()];
    for (&k, &v) in keys.iter().zip(&vals) {
        let idx = val_idx(v);
        assert!(!seen[idx]);
        seen[idx] = true;
        assert!(eq_bits(orig_keys[idx], k));
    }
    keys
}

#[test]
fn sorts_kv_and_topk_kv_with_unaligned_scratch() {
    let mut rng = 0x1122_3344_5566_7788_u64;
    let n = 512usize;
    let idx32: Vec<u32> = (0..u32::try_from(n).unwrap()).collect();
    let idx64: Vec<u64> = (0..n as u64).collect();

    // All KV sort pairs (verifying sorted keys AND bijective payload permutation).
    let signed_keys: Vec<i32> = (0..n).map(|_| next_i32(&mut rng)).collect();
    let sorted_signed = check_kv_sorted(
        &signed_keys,
        &idx32,
        |v| v as usize,
        Ord::cmp,
        |a, b| a == b,
    );

    let word32_keys: Vec<u32> = (0..n).map(|_| next_u32(&mut rng)).collect();
    let _ = check_kv_sorted(
        &word32_keys,
        &idx32,
        |v| v as usize,
        Ord::cmp,
        |a, b| a == b,
    );

    let wide_signed: Vec<i64> = (0..n).map(|_| next_i64(&mut rng)).collect();
    let _ = check_kv_sorted(
        &wide_signed,
        &idx64,
        |v| usize::try_from(v).unwrap(),
        Ord::cmp,
        |a, b| a == b,
    );

    let wide_unsigned: Vec<u64> = (0..n).map(|_| next_u64(&mut rng)).collect();
    let sorted_wide = check_kv_sorted(
        &wide_unsigned,
        &idx64,
        |v| usize::try_from(v).unwrap(),
        Ord::cmp,
        |a, b| a == b,
    );

    let mut score_keys: Vec<f32> = (0..n)
        .map(|_| f32::from((next_i32(&mut rng) % 10000) as i16) * 0.125)
        .collect();
    score_keys[0] = f32::from_bits(0xFFFF_FFFF); // -NaN
    score_keys[1] = -0.0;
    score_keys[2] = 0.0;
    score_keys[3] = f32::from_bits(0x7FFF_FFFF); // +NaN
    let _ = check_kv_sorted(
        &score_keys,
        &idx32,
        |v| v as usize,
        f32::total_cmp,
        |a, b| a.to_bits() == b.to_bits(),
    );
    let sorted_scores = check_kv_sorted(
        &score_keys,
        &idx64,
        |v| usize::try_from(v).unwrap(),
        f32::total_cmp,
        |a, b| a.to_bits() == b.to_bits(),
    );

    // Unaligned scratch slice (&mut buf[1..]) of exact topk_kv_scratch_bytes length.
    let need = topk_kv_scratch_bytes::<f32, u64>(48);
    assert!(need > 0);
    let mut score_scratch = vec![0u8; need + 1];
    let mut best_scores = [0.0_f32; 48];
    let mut best_ids = [0_u64; 48];
    let (got_scores, got_ids) = topk_kv_largest_with_scratch(
        &score_keys,
        &idx64,
        &mut best_scores,
        &mut best_ids,
        &mut score_scratch[1..],
    );
    assert_eq!(got_scores.len(), 48);
    assert_eq!(got_ids.len(), 48);
    let mut seen = vec![false; n];
    for j in 0..48 {
        let pos = usize::try_from(got_ids[j]).unwrap();
        assert!(!seen[pos]);
        seen[pos] = true;
        assert_eq!(got_scores[j].to_bits(), sorted_scores[n - 1 - j].to_bits());
        assert_eq!(score_keys[pos].to_bits(), got_scores[j].to_bits());
    }
    let _ = (sorted_signed, sorted_wide);
}

#[test]
fn topk_kv_fallbacks_and_edge_cases() {
    let mut rng = 0x2233_4455_6677_8899_u64;
    let n = 512usize;
    let idx32: Vec<u32> = (0..u32::try_from(n).unwrap()).collect();
    let idx64: Vec<u64> = (0..n as u64).collect();
    let signed_keys: Vec<i32> = (0..n).map(|_| next_i32(&mut rng)).collect();
    let mut sorted_signed = signed_keys.clone();
    sorted_signed.sort_unstable();
    let wide_unsigned: Vec<u64> = (0..n).map(|_| next_u64(&mut rng)).collect();
    let mut sorted_wide = wide_unsigned.clone();
    sorted_wide.sort_unstable();
    let score_keys: Vec<f32> = (0..n)
        .map(|_| f32::from((next_i32(&mut rng) % 10000) as i16) * 0.125)
        .collect();
    let mut sorted_scores = score_keys.clone();
    sorted_scores.sort_by(f32::total_cmp);

    // Small, large, and no_alloc/undersized-scratch fallback topk_kv across typed pairs.
    let mut out_signed = [0_i32; 129];
    let mut out_idx = [0_u32; 129];
    let mut int_scratch = vec![0u8; topk_kv_scratch_bytes::<i32, u32>(129) + 1];
    let (gk, gv) = topk_kv_with_scratch(
        &signed_keys,
        &idx32,
        &mut out_signed[..40],
        &mut out_idx[..40],
        &mut int_scratch[1..],
    );
    assert_eq!(gk.len(), 40);
    for j in 0..40 {
        assert_eq!(gk[j], sorted_signed[j]);
        assert_eq!(signed_keys[gv[j] as usize], gk[j]);
    }
    // k = 129 with no scratch (exercises in-place fallback under --no-default-features).
    let (gk, gv) = topk_kv(&signed_keys, &idx32, &mut out_signed, &mut out_idx);
    assert_eq!(gk.len(), 129);
    for j in 0..129 {
        assert_eq!(gk[j], sorted_signed[j]);
        assert_eq!(signed_keys[gv[j] as usize], gk[j]);
    }

    let mut out_wide = [0_u64; 65];
    let mut out_wide_vals = [0_u64; 65];
    let (gk, gv) = topk_kv(&wide_unsigned, &idx64, &mut out_wide, &mut out_wide_vals);
    assert_eq!(gk.len(), 65);
    for j in 0..65 {
        assert_eq!(gk[j], sorted_wide[j]);
        assert_eq!(wide_unsigned[usize::try_from(gv[j]).unwrap()], gk[j]);
    }
    // Aliased immutable keys/vals (&wide_unsigned, &wide_unsigned).
    let (gk, gv) = topk_kv(
        &wide_unsigned,
        &wide_unsigned,
        &mut out_wide[..8],
        &mut out_wide_vals[..8],
    );
    assert_eq!(gk.len(), 8);
    assert_eq!(gk, gv);

    let mut head_keys = [0.0_f32; 8];
    let mut head_vals = [0_u32; 8];
    let (gk, gv) = topk_kv(&score_keys, &idx32, &mut head_keys, &mut head_vals);
    assert_eq!(gk.len(), 8);
    for j in 0..8 {
        assert_eq!(gk[j].to_bits(), sorted_scores[j].to_bits());
        assert_eq!(score_keys[gv[j] as usize].to_bits(), gk[j].to_bits());
    }
    let (gk, gv) = topk_kv_largest(&score_keys, &idx32, &mut head_keys, &mut head_vals);
    assert_eq!(gk.len(), 8);
    for j in 0..8 {
        assert_eq!(gk[j].to_bits(), sorted_scores[n - 1 - j].to_bits());
        assert_eq!(score_keys[gv[j] as usize].to_bits(), gk[j].to_bits());
    }
    let (ek, ev) = topk_kv::<u64, u64>(&[], &[], &mut out_wide[..4], &mut out_wide_vals[..4]);
    assert_eq!((ek, ev), (&mut [][..], &mut [][..]));
    // Output buffer larger than input returns only the written prefix.
    let (pk, pv) = topk_kv(
        &[3_u64, 1],
        &[10_u64, 20],
        &mut out_wide[..5],
        &mut out_wide_vals[..5],
    );
    assert_eq!((pk, pv), (&mut [1_u64, 3][..], &mut [20_u64, 10][..]));
    assert_eq!(topk_kv_scratch_bytes::<f32, u32>(usize::MAX), 0);
    assert_eq!(argtopk_scratch_bytes::<i32>(usize::MAX), 0);
    assert_eq!(argsort_scratch_bytes::<f64>(usize::MAX), 0);
}

#[test]
fn topk_and_select_cover_all_scalar_types() {
    let mut rng = 0x9876_5432_10fe_dcba_u64;
    let signed16: Vec<i16> = (0..300).map(|_| next_i16(&mut rng)).collect();
    let mut sorted_signed16 = signed16.clone();
    sorted_signed16.sort_unstable();
    assert_eq!(select(&signed16, 0), Some(sorted_signed16[0]));
    assert_eq!(select(&signed16, 299), Some(sorted_signed16[299]));
    assert_eq!(median(&signed16), Some(sorted_signed16[149]));
    assert_eq!(median::<i16>(&[]), None);

    let unsigned16: Vec<u16> = (0..300).map(|_| next_u16(&mut rng)).collect();
    let mut sorted_unsigned16 = unsigned16.clone();
    sorted_unsigned16.sort_unstable();
    assert_eq!(select(&unsigned16, 17), Some(sorted_unsigned16[17]));
    assert_eq!(median(&unsigned16), Some(sorted_unsigned16[149]));
    assert_eq!(median::<u16>(&[]), None);

    let u32s: Vec<u32> = (0..512).map(|_| next_u32(&mut rng)).collect();
    check_select_and_topk(&u32s, 1);
    check_select_and_topk(&u32s, 12);
    check_select_and_topk(&u32s, 48);

    let u64s: Vec<u64> = (0..512).map(|_| next_u64(&mut rng)).collect();
    check_select_and_topk(&u64s, 1);
    check_select_and_topk(&u64s, 12);
    check_select_and_topk(&u64s, 48);

    let mut singles: Vec<f32> = (0..300)
        .map(|_| f32::from(next_i16(&mut rng)) * 0.125)
        .collect();
    singles[0] = f32::from_bits(0xFFFF_FFFF);
    singles[1] = f32::from_bits(0x7FC0_0001);
    singles[2] = -0.0;
    singles[3] = 0.0;
    singles[4] = f32::NEG_INFINITY;
    singles[5] = f32::INFINITY;
    let mut sorted_singles = singles.clone();
    sorted_singles.sort_by(f32::total_cmp);
    for k in [1usize, 4, 16, 40] {
        let mut out = vec![0.0_f32; k];
        let got = topk(&singles, &mut out);
        assert_eq!(
            got.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
            sorted_singles[..k]
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        );
        let got_hi = topk_largest(&singles, &mut out);
        let mut exp_hi: Vec<u32> = sorted_singles[singles.len() - k..]
            .iter()
            .copied()
            .map(f32::to_bits)
            .collect();
        exp_hi.reverse();
        assert_eq!(
            got_hi.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
            exp_hi
        );
    }

    let mut doubles: Vec<f64> = (0..300)
        .map(|_| f64::from(next_i32(&mut rng)) * 1e-4)
        .collect();
    doubles[0] = f64::from_bits(0xFFFF_FFFF_FFFF_FFFF);
    doubles[1] = f64::from_bits(0x7FF8_0000_0000_0001);
    doubles[2] = -0.0;
    doubles[3] = 0.0;
    let mut sorted_doubles = doubles.clone();
    sorted_doubles.sort_by(f64::total_cmp);
    for k in [1usize, 4, 16, 40] {
        let mut out = vec![0.0_f64; k];
        let got = topk(&doubles, &mut out);
        assert_eq!(
            got.iter().copied().map(f64::to_bits).collect::<Vec<_>>(),
            sorted_doubles[..k]
                .iter()
                .copied()
                .map(f64::to_bits)
                .collect::<Vec<_>>()
        );
        let got_hi = topk_largest(&doubles, &mut out);
        let mut exp_hi: Vec<u64> = sorted_doubles[doubles.len() - k..]
            .iter()
            .copied()
            .map(f64::to_bits)
            .collect();
        exp_hi.reverse();
        assert_eq!(
            got_hi.iter().copied().map(f64::to_bits).collect::<Vec<_>>(),
            exp_hi
        );
    }
}

#[test]
fn kv_descending_and_f64() {
    let mut rng = 0x2468_ace0_1357_9bdf_u64;
    let n = 300usize;
    let idx32: Vec<u32> = (0..u32::try_from(n).unwrap()).collect();
    let idx64: Vec<u64> = (0..n as u64).collect();

    let mut f64_keys: Vec<f64> = (0..n)
        .map(|_| f64::from(next_i32(&mut rng) % 10_000) * 0.125)
        .collect();
    f64_keys[0] = f64::NEG_INFINITY;
    f64_keys[1] = f64::INFINITY;
    f64_keys[2] = -0.0;
    f64_keys[3] = 0.0;

    let mut k_asc = f64_keys.clone();
    let mut v_asc = idx64.clone();
    sort_kv(&mut k_asc, &mut v_asc);
    assert!(k_asc
        .windows(2)
        .all(|w| w[0].total_cmp(&w[1]) != core::cmp::Ordering::Greater));
    for (&k, &v) in k_asc.iter().zip(&v_asc) {
        assert_eq!(f64_keys[usize::try_from(v).unwrap()].to_bits(), k.to_bits());
    }

    let mut k_desc = f64_keys.clone();
    let mut v_desc = idx64.clone();
    sort_kv_down(&mut k_desc, &mut v_desc);
    assert!(k_desc
        .windows(2)
        .all(|w| w[0].total_cmp(&w[1]) != core::cmp::Ordering::Less));
    for (&k, &v) in k_desc.iter().zip(&v_desc) {
        assert_eq!(f64_keys[usize::try_from(v).unwrap()].to_bits(), k.to_bits());
    }

    let i32_k: Vec<i32> = (0..n).map(|_| next_i32(&mut rng)).collect();
    let _ = check_kv_sorted_down(&i32_k, &idx32, |v| v as usize, Ord::cmp, |a, b| a == b);

    let u32_k: Vec<u32> = (0..n).map(|_| next_u32(&mut rng)).collect();
    let _ = check_kv_sorted_down(&u32_k, &idx32, |v| v as usize, Ord::cmp, |a, b| a == b);

    let f32_k: Vec<f32> = (0..n)
        .map(|_| f32::from(next_i16(&mut rng)) * 0.125)
        .collect();
    let _ = check_kv_sorted_down(
        &f32_k,
        &idx32,
        |v| v as usize,
        f32::total_cmp,
        |a, b| a.to_bits() == b.to_bits(),
    );
    let _ = check_kv_sorted_down(
        &f32_k,
        &idx64,
        |v| usize::try_from(v).unwrap(),
        f32::total_cmp,
        |a, b| a.to_bits() == b.to_bits(),
    );

    let i64_k: Vec<i64> = (0..n).map(|_| next_i64(&mut rng)).collect();
    let _ = check_kv_sorted_down(
        &i64_k,
        &idx64,
        |v| usize::try_from(v).unwrap(),
        Ord::cmp,
        |a, b| a == b,
    );

    let u64_k: Vec<u64> = (0..n).map(|_| next_u64(&mut rng)).collect();
    let _ = check_kv_sorted_down(
        &u64_k,
        &idx64,
        |v| usize::try_from(v).unwrap(),
        Ord::cmp,
        |a, b| a == b,
    );

    let mut top_keys = [0.0_f64; 40];
    let mut top_vals = [0_u64; 40];
    let mut f64_sc = vec![0u8; topk_kv_scratch_bytes::<f64, u64>(40) + 1];
    let (gk, gv) = topk_kv_largest_with_scratch(
        &f64_keys,
        &idx64,
        &mut top_keys,
        &mut top_vals,
        &mut f64_sc[1..],
    );
    assert_eq!(gk.len(), 40);
    for j in 0..40 {
        assert_eq!(gk[j].to_bits(), k_desc[j].to_bits());
        assert_eq!(
            f64_keys[usize::try_from(gv[j]).unwrap()].to_bits(),
            gk[j].to_bits()
        );
    }
}

fn assert_valid_arg_indices<T: Copy>(
    orig: &[T],
    sorted: &[T],
    indices: &[u64],
    descending: bool,
    eq_bits: impl Fn(T, T) -> bool,
) {
    let n = orig.len();
    let mut seen = vec![false; n];
    for (j, &idx) in indices.iter().enumerate() {
        let pos = usize::try_from(idx).unwrap();
        assert!(pos < n && !seen[pos], "duplicate or OOB index {pos}");
        seen[pos] = true;
        let expected = if descending {
            sorted[n - 1 - j]
        } else {
            sorted[j]
        };
        assert!(eq_bits(orig[pos], expected));
    }
}

#[test]
fn argsort_all_types() {
    let mut rng = 0x369c_f258_147a_d036_u64;
    let n = 300usize;
    let mut out_idx = vec![0_u64; n];

    // Edge cases: n = 0 and n = 1.
    argsort::<i32>(&[], &mut []);
    let mut one = [99_u64];
    argsort(&[42_i32], &mut one);
    assert_eq!(one, [0]);

    let mut f64_keys: Vec<f64> = (0..n)
        .map(|_| f64::from(next_i32(&mut rng) % 10_000) * 0.125)
        .collect();
    f64_keys[0] = f64::from_bits(0xFFFF_FFFF_FFFF_FFFF); // -NaN
    f64_keys[1] = f64::NEG_INFINITY;
    f64_keys[2] = -0.0;
    f64_keys[3] = 0.0;
    f64_keys[4] = f64::INFINITY;
    f64_keys[5] = f64::from_bits(0x7FFF_FFFF_FFFF_FFFF); // +NaN
    let mut f64_sorted = f64_keys.clone();
    f64_sorted.sort_by(f64::total_cmp);

    let mut as_sc = vec![0u8; argsort_scratch_bytes::<f64>(n) + 1];
    argsort_with_scratch(&f64_keys, &mut out_idx, &mut as_sc[1..]);
    assert_valid_arg_indices(&f64_keys, &f64_sorted, &out_idx, false, |a, b| {
        a.to_bits() == b.to_bits()
    });
    argsort_down_with_scratch(&f64_keys, &mut out_idx, &mut as_sc[1..]);
    assert_valid_arg_indices(&f64_keys, &f64_sorted, &out_idx, true, |a, b| {
        a.to_bits() == b.to_bits()
    });
    // Undersized / no scratch fallback at n = 300 (> 128).
    argsort(&f64_keys, &mut out_idx);
    assert_valid_arg_indices(&f64_keys, &f64_sorted, &out_idx, false, |a, b| {
        a.to_bits() == b.to_bits()
    });

    let i32_orig: Vec<i32> = (0..n).map(|_| next_i32(&mut rng) % 37).collect();
    let mut i32_sorted = i32_orig.clone();
    i32_sorted.sort_unstable();
    argsort(&i32_orig, &mut out_idx);
    assert_valid_arg_indices(&i32_orig, &i32_sorted, &out_idx, false, |a, b| a == b);
    argsort_down(&i32_orig, &mut out_idx);
    assert_valid_arg_indices(&i32_orig, &i32_sorted, &out_idx, true, |a, b| a == b);

    let u32_orig: Vec<u32> = (0..n).map(|_| next_u32(&mut rng)).collect();
    let mut u32_sorted = u32_orig.clone();
    u32_sorted.sort_unstable();
    argsort(&u32_orig, &mut out_idx);
    assert_valid_arg_indices(&u32_orig, &u32_sorted, &out_idx, false, |a, b| a == b);

    let mut f32_orig: Vec<f32> = (0..n)
        .map(|_| f32::from(next_i16(&mut rng)) * 0.25)
        .collect();
    f32_orig[0] = f32::from_bits(0xFFFF_FFFF);
    f32_orig[1] = -0.0;
    f32_orig[2] = 0.0;
    f32_orig[3] = f32::from_bits(0x7FFF_FFFF);
    let mut f32_sorted = f32_orig.clone();
    f32_sorted.sort_by(f32::total_cmp);
    argsort(&f32_orig, &mut out_idx);
    assert_valid_arg_indices(&f32_orig, &f32_sorted, &out_idx, false, |a, b| {
        a.to_bits() == b.to_bits()
    });

    let i64_orig: Vec<i64> = (0..n).map(|_| next_i64(&mut rng)).collect();
    let mut i64_sorted = i64_orig.clone();
    i64_sorted.sort_unstable();
    argsort(&i64_orig, &mut out_idx);
    assert_valid_arg_indices(&i64_orig, &i64_sorted, &out_idx, false, |a, b| a == b);

    let u64_orig: Vec<u64> = (0..n).map(|_| next_u64(&mut rng)).collect();
    let mut u64_sorted = u64_orig.clone();
    u64_sorted.sort_unstable();
    argsort_down(&u64_orig, &mut out_idx);
    assert_valid_arg_indices(&u64_orig, &u64_sorted, &out_idx, true, |a, b| a == b);
}

#[test]
fn argtopk_all_types() {
    let mut rng = 0x517c_c1b7_2722_0a95_u64;
    let n = 300usize;
    let mut atk_buf = [0_u64; 129];
    let mut atk8 = [0_u64; 8];

    // Edge cases: empty keys, empty out, k > n.
    assert_eq!(argtopk::<i32>(&[], &mut atk8), []);
    assert_eq!(argtopk(&[1_i32, 2, 3], &mut []), []);
    assert_eq!(argtopk(&[3_i32, 1, 2], &mut atk8).len(), 3);

    let i32_orig: Vec<i32> = (0..n).map(|_| next_i32(&mut rng) % 37).collect();
    let mut i32_sorted = i32_orig.clone();
    i32_sorted.sort_unstable();
    let mut atk_sc = vec![0u8; argtopk_scratch_bytes::<i32>(40) + 1];
    let got_lo = argtopk_with_scratch(&i32_orig, &mut atk_buf[..40], &mut atk_sc[1..]);
    assert_eq!(got_lo.len(), 40);
    assert_valid_arg_indices(&i32_orig, &i32_sorted, got_lo, false, |a, b| a == b);
    let got_hi = argtopk_largest_with_scratch(&i32_orig, &mut atk_buf[..40], &mut atk_sc[1..]);
    assert_eq!(got_hi.len(), 40);
    assert_valid_arg_indices(&i32_orig, &i32_sorted, got_hi, true, |a, b| a == b);
    // k = 129 with no scratch (exercises argtopk_inplace_pk32 under --no-default-features).
    let got_fb = argtopk(&i32_orig, &mut atk_buf);
    assert_eq!(got_fb.len(), 129);
    assert_valid_arg_indices(&i32_orig, &i32_sorted, got_fb, false, |a, b| a == b);

    let u32_orig: Vec<u32> = (0..n).map(|_| next_u32(&mut rng)).collect();
    let mut u32_sorted = u32_orig.clone();
    u32_sorted.sort_unstable();
    assert_valid_arg_indices(
        &u32_orig,
        &u32_sorted,
        argtopk(&u32_orig, &mut atk8),
        false,
        |a, b| a == b,
    );
    assert_valid_arg_indices(
        &u32_orig,
        &u32_sorted,
        argtopk_largest(&u32_orig, &mut atk8),
        true,
        |a, b| a == b,
    );

    let mut f32_orig: Vec<f32> = (0..n)
        .map(|_| f32::from(next_i16(&mut rng)) * 0.25)
        .collect();
    f32_orig[0] = f32::from_bits(0xFFFF_FFFF);
    f32_orig[1] = -0.0;
    f32_orig[2] = 0.0;
    f32_orig[3] = f32::from_bits(0x7FFF_FFFF);
    let mut f32_sorted = f32_orig.clone();
    f32_sorted.sort_by(f32::total_cmp);
    assert_valid_arg_indices(
        &f32_orig,
        &f32_sorted,
        argtopk_largest(&f32_orig, &mut atk8),
        true,
        |a, b| a.to_bits() == b.to_bits(),
    );

    let i64_orig: Vec<i64> = (0..n).map(|_| next_i64(&mut rng)).collect();
    let mut i64_sorted = i64_orig.clone();
    i64_sorted.sort_unstable();
    assert_valid_arg_indices(
        &i64_orig,
        &i64_sorted,
        argtopk(&i64_orig, &mut atk8),
        false,
        |a, b| a == b,
    );
    // k = 65 with no scratch (exercises argtopk_inplace_u64 under --no-default-features).
    assert_valid_arg_indices(
        &i64_orig,
        &i64_sorted,
        argtopk(&i64_orig, &mut atk_buf[..65]),
        false,
        |a, b| a == b,
    );

    let u64_orig: Vec<u64> = (0..n).map(|_| next_u64(&mut rng)).collect();
    let mut u64_sorted = u64_orig.clone();
    u64_sorted.sort_unstable();
    assert_valid_arg_indices(
        &u64_orig,
        &u64_sorted,
        argtopk_largest(&u64_orig, &mut atk8),
        true,
        |a, b| a == b,
    );

    let mut f64_orig: Vec<f64> = (0..n)
        .map(|_| f64::from(next_i32(&mut rng) % 10_000) * 0.125)
        .collect();
    f64_orig[0] = f64::from_bits(0xFFFF_FFFF_FFFF_FFFF);
    f64_orig[1] = -0.0;
    f64_orig[2] = 0.0;
    f64_orig[3] = f64::from_bits(0x7FFF_FFFF_FFFF_FFFF);
    let mut f64_sorted = f64_orig.clone();
    f64_sorted.sort_by(f64::total_cmp);
    assert_valid_arg_indices(
        &f64_orig,
        &f64_sorted,
        argtopk(&f64_orig, &mut atk8),
        false,
        |a, b| a.to_bits() == b.to_bits(),
    );
}

#[test]
fn int16_and_int128_boundary_values() {
    let mut s16 = [i16::MAX, 0, i16::MIN, -1, 1];
    sort(&mut s16);
    assert_eq!(s16, [i16::MIN, -1, 0, 1, i16::MAX]);
    let mut s128 = [
        (5_i128 << 64) | (1_i128 << 63),
        (5_i128 << 64) | ((1_i128 << 63) - 1),
        (-5_i128 << 64) | (1_i128 << 63),
        (-5_i128 << 64) | ((1_i128 << 63) - 1),
        i128::MIN,
        i128::MAX,
    ];
    let mut exp128 = s128;
    exp128.sort_unstable();
    sort(&mut s128);
    assert_eq!(s128, exp128);
}

#[test]
#[should_panic(expected = "keys and out_idx length mismatch")]
fn argsort_panics_on_length_mismatch() {
    let keys = [1_i32, 2, 3];
    let mut out = [0_u64; 2];
    argsort(&keys, &mut out);
}

#[test]
#[should_panic(expected = "slice and marks length mismatch")]
fn compact_panics_on_length_mismatch() {
    let mut xs = [1_u32, 2, 3];
    let _ = compact(&mut xs, &[1, 0]);
}

#[test]
#[should_panic(expected = "keys and vals length mismatch")]
fn sort_kv_panics_on_length_mismatch() {
    let mut keys = [1_i32, 2];
    let mut vals = [0_u32];
    sort_kv(&mut keys, &mut vals);
}
