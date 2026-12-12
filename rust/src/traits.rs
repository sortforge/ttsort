//! Sealed traits and typed implementations backing the public free functions.

use core::ffi::{c_int, c_longlong, c_void};
use core::mem::{align_of, size_of};

use crate::{ffi, scratch_parts, slice_len};

pub(crate) mod sealed {
    pub trait Sealed {}
    impl Sealed for i16 {}
    impl Sealed for u16 {}
    impl Sealed for i32 {}
    impl Sealed for u32 {}
    impl Sealed for f32 {}
    impl Sealed for i64 {}
    impl Sealed for u64 {}
    impl Sealed for f64 {}
    impl Sealed for i128 {}
    impl Sealed for u128 {}
    impl<const N: usize> Sealed for [u8; N] {}

    pub trait SealedKv<V> {}
    impl SealedKv<u32> for i32 {}
    impl SealedKv<u32> for u32 {}
    impl SealedKv<u32> for f32 {}
    impl SealedKv<u64> for i64 {}
    impl SealedKv<u64> for u64 {}
    impl SealedKv<u64> for f32 {}
    impl SealedKv<u64> for f64 {}

    pub trait SealedTopkKv<V> {}
    impl SealedTopkKv<u32> for f32 {}
    impl SealedTopkKv<u32> for i32 {}
    impl SealedTopkKv<u64> for f32 {}
    impl SealedTopkKv<u64> for u64 {}
    impl SealedTopkKv<u64> for f64 {}
}

/// Element types supported by constant-time [`sort`](crate::sort) and
/// [`sort_down`](crate::sort_down).
///
/// Floating-point types follow IEEE-754 total order (`-NaN < -inf < -0.0 < +0.0 < +inf < +NaN`).
pub trait Sortable: sealed::Sealed + Sized {
    /// Sorts `xs` in ascending order in constant time.
    fn ct_sort(xs: &mut [Self]);

    /// Sorts `xs` in descending order in constant time.
    fn ct_sort_down(xs: &mut [Self]);
}

/// Element types supported by constant-time [`topk`](crate::topk) and
/// [`topk_largest`](crate::topk_largest).
pub trait Selectable: Sortable {
    /// Writes the smallest elements of `xs` into `out` in ascending order.
    #[must_use]
    fn ct_topk<'a>(xs: &[Self], out: &'a mut [Self]) -> &'a mut [Self];

    /// Writes the largest elements of `xs` into `out` in descending order.
    #[must_use]
    fn ct_topk_largest<'a>(xs: &[Self], out: &'a mut [Self]) -> &'a mut [Self];
}

/// Element types supported by constant-time [`select`](crate::select) and
/// [`median`](crate::median).
pub trait OrderSelectable: Sortable {
    /// Returns the element at rank `k` (`0 <= k < xs.len()`) in ascending order,
    /// or `None` if `xs` is empty or `k >= xs.len()`.
    #[must_use]
    fn ct_select(xs: &[Self], k: usize) -> Option<Self>;
}

/// Element types supported by constant-time [`compact`](crate::compact).
pub trait Compactable: sealed::Sealed + Sized {
    /// Stably moves marked elements to `xs[..m]` in constant time and returns `m`.
    ///
    /// # Panics
    ///
    /// Panics if `xs.len() != marks.len()`.
    #[must_use]
    fn ct_compact(xs: &mut [Self], marks: &[u8]) -> usize;
}

/// Key-value pairs supported by in-place constant-time [`sort_kv`](crate::sort_kv) and
/// [`sort_kv_down`](crate::sort_kv_down).
pub trait KvSortable<V>: sealed::SealedKv<V> + Sized {
    /// Sorts `keys` ascending in constant time while permuting `vals` in lockstep.
    ///
    /// # Panics
    ///
    /// Panics if `keys.len() != vals.len()`.
    fn ct_sort_kv(keys: &mut [Self], vals: &mut [V]);

    /// Sorts `keys` descending in constant time while permuting `vals` in lockstep.
    ///
    /// # Panics
    ///
    /// Panics if `keys.len() != vals.len()`.
    fn ct_sort_kv_down(keys: &mut [Self], vals: &mut [V]);
}

/// Element types supported by constant-time [`argtopk`](crate::argtopk) and
/// [`argsort`](crate::argsort).
pub trait ArgSortable: Sortable {
    /// Scratch buffer size in bytes for zero-allocation `argtopk` (`0` when `k <= 32`).
    #[must_use]
    fn ct_argtopk_scratch_bytes(k: usize) -> usize;

    /// Writes the indices (`0..keys.len()`) of the smallest (or largest if `largest` is `true`)
    /// elements into `out_idx`, returning the written prefix.
    #[must_use]
    fn ct_argtopk_with_scratch<'a>(
        keys: &[Self],
        out_idx: &'a mut [u64],
        largest: bool,
        scratch: Option<&mut [u8]>,
    ) -> &'a mut [u64];

    /// Scratch buffer size in bytes for zero-allocation `argsort` (`0` when `n <= 1`).
    #[must_use]
    fn ct_argsort_scratch_bytes(n: usize) -> usize;

    /// Writes permutation indices `0..keys.len()` ordering `keys` ascending (or descending if
    /// `descending` is `true`) into `out_idx` without mutating `keys`.
    ///
    /// # Panics
    ///
    /// Panics if `keys.len() != out_idx.len()`.
    fn ct_argsort_with_scratch(
        keys: &[Self],
        out_idx: &mut [u64],
        descending: bool,
        scratch: Option<&mut [u8]>,
    );
}

/// Key-value pairs supported by constant-time [`topk_kv`](crate::topk_kv) and
/// [`topk_kv_largest`](crate::topk_kv_largest).
pub trait TopkKv<V>: sealed::SealedTopkKv<V> + Sized {
    /// Scratch buffer size in bytes for zero-allocation execution (`0` when `k <= 32`).
    #[must_use]
    fn ct_topk_kv_scratch_bytes(k: usize) -> usize;

    /// Writes the smallest (or largest if `largest` is `true`) pairs into `(out_keys, out_vals)`
    /// using an optional caller-supplied `scratch` buffer, returning the written prefixes.
    ///
    /// # Panics
    ///
    /// Panics if `keys.len() != vals.len()` or `out_keys.len() != out_vals.len()`.
    #[must_use]
    fn ct_topk_kv_with_scratch<'a, 'b>(
        keys: &[Self],
        vals: &[V],
        out_keys: &'a mut [Self],
        out_vals: &'b mut [V],
        largest: bool,
        scratch: Option<&mut [u8]>,
    ) -> (&'a mut [Self], &'b mut [V]);
}

macro_rules! impl_sortable {
    ($($ty:ty => ($asc:ident, $desc:ident)),+ $(,)?) => {
        $(
            impl Sortable for $ty {
                #[inline]
                fn ct_sort(xs: &mut [Self]) {
                    if xs.len() <= 1 {
                        return;
                    }
                    // SAFETY: `xs` is valid for `xs.len()` mutable elements.
                    unsafe { ffi::$asc(xs.as_mut_ptr(), slice_len(xs.len())) }
                }

                #[inline]
                fn ct_sort_down(xs: &mut [Self]) {
                    if xs.len() <= 1 {
                        return;
                    }
                    // SAFETY: `xs` is valid for `xs.len()` mutable elements.
                    unsafe { ffi::$desc(xs.as_mut_ptr(), slice_len(xs.len())) }
                }
            }
        )+
    };
}

macro_rules! impl_selectable {
    ($($ty:ty => ($topk:ident, $topk_max:ident)),+ $(,)?) => {
        $(
            impl Selectable for $ty {
                #[inline]
                fn ct_topk<'a>(xs: &[Self], out: &'a mut [Self]) -> &'a mut [Self] {
                    let k = out.len().min(xs.len());
                    if k == 0 {
                        return &mut out[..0];
                    }
                    // SAFETY: `xs` is valid for `xs.len()` reads and `out` for `k` writes.
                    unsafe {
                        ffi::$topk(
                            xs.as_ptr(),
                            slice_len(xs.len()),
                            slice_len(k),
                            out.as_mut_ptr(),
                        );
                    }
                    &mut out[..k]
                }

                #[inline]
                fn ct_topk_largest<'a>(xs: &[Self], out: &'a mut [Self]) -> &'a mut [Self] {
                    let k = out.len().min(xs.len());
                    if k == 0 {
                        return &mut out[..0];
                    }
                    // SAFETY: `xs` is valid for `xs.len()` reads and `out` for `k` writes.
                    unsafe {
                        ffi::$topk_max(
                            xs.as_ptr(),
                            slice_len(xs.len()),
                            slice_len(k),
                            out.as_mut_ptr(),
                        );
                    }
                    &mut out[..k]
                }
            }
        )+
    };
}

macro_rules! impl_order_selectable {
    ($($ty:ty => $sel:ident),+ $(,)?) => {
        $(
            impl OrderSelectable for $ty {
                #[inline]
                fn ct_select(xs: &[Self], k: usize) -> Option<Self> {
                    if k >= xs.len() {
                        return None;
                    }
                    // SAFETY: `xs` is non-empty and `k < xs.len()`.
                    Some(unsafe { ffi::$sel(xs.as_ptr(), slice_len(xs.len()), slice_len(k)) })
                }
            }
        )+
    };
}

macro_rules! impl_compactable {
    ($($ty:ty => ($raw:ty, $func:ident)),+ $(,)?) => {
        $(
            const _: () = {
                assert!(size_of::<$ty>() == size_of::<$raw>());
                assert!(align_of::<$ty>() == align_of::<$raw>());
            };

            impl Compactable for $ty {
                #[inline]
                fn ct_compact(xs: &mut [Self], marks: &[u8]) -> usize {
                    assert_eq!(xs.len(), marks.len(), "slice and marks length mismatch");
                    if xs.is_empty() {
                        return 0;
                    }
                    // SAFETY: size and alignment of `$ty` equal `$raw` (verified at compile time),
                    // and `xs` / `marks` are valid for `xs.len()` elements.
                    let m = unsafe {
                        ffi::$func(
                            xs.as_mut_ptr().cast::<$raw>(),
                            marks.as_ptr(),
                            slice_len(xs.len()),
                        )
                    };
                    usize::try_from(m).unwrap_or(0)
                }
            }
        )+
    };
}

macro_rules! impl_compactable_bytes {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl Compactable for $ty {
                #[inline]
                fn ct_compact(xs: &mut [Self], marks: &[u8]) -> usize {
                    assert_eq!(xs.len(), marks.len(), "slice and marks length mismatch");
                    if xs.is_empty() {
                        return 0;
                    }
                    // SAFETY: `xs` is contiguous for `xs.len() * size_of::<Self>()` mutable bytes
                    // and `ttsort_compact_bytes` permutes whole `size_of::<Self>()`-byte records.
                    let m = unsafe {
                        ffi::ttsort_compact_bytes(
                            xs.as_mut_ptr().cast::<c_void>(),
                            marks.as_ptr(),
                            slice_len(marks.len()),
                            size_of::<Self>(),
                        )
                    };
                    usize::try_from(m).unwrap_or(0)
                }
            }
        )+
    };
}

impl_compactable_bytes!(i16, u16, i128, u128);

impl<const N: usize> Compactable for [u8; N] {
    #[inline]
    fn ct_compact(xs: &mut [Self], marks: &[u8]) -> usize {
        assert_eq!(xs.len(), marks.len(), "slice and marks length mismatch");
        if xs.is_empty() {
            return 0;
        }
        // SAFETY: `xs` is contiguous for `xs.len() * N` mutable bytes and `marks` has `xs.len()` bytes.
        let m = unsafe {
            ffi::ttsort_compact_bytes(
                xs.as_mut_ptr().cast::<c_void>(),
                marks.as_ptr(),
                slice_len(marks.len()),
                N,
            )
        };
        usize::try_from(m).unwrap_or(0)
    }
}

macro_rules! impl_kv_sortable {
    ($(($k:ty, $v:ty) => ($asc:ident, $desc:ident)),+ $(,)?) => {
        $(
            impl KvSortable<$v> for $k {
                #[inline]
                fn ct_sort_kv(keys: &mut [Self], vals: &mut [$v]) {
                    assert_eq!(keys.len(), vals.len(), "keys and vals length mismatch");
                    if keys.len() <= 1 {
                        return;
                    }
                    // SAFETY: `keys` and `vals` are disjoint mutable slices of equal length.
                    unsafe {
                        ffi::$asc(keys.as_mut_ptr(), vals.as_mut_ptr(), slice_len(keys.len()));
                    }
                }

                #[inline]
                fn ct_sort_kv_down(keys: &mut [Self], vals: &mut [$v]) {
                    assert_eq!(keys.len(), vals.len(), "keys and vals length mismatch");
                    if keys.len() <= 1 {
                        return;
                    }
                    // SAFETY: `keys` and `vals` are disjoint mutable slices of equal length.
                    unsafe {
                        ffi::$desc(keys.as_mut_ptr(), vals.as_mut_ptr(), slice_len(keys.len()));
                    }
                }
            }
        )+
    };
}

macro_rules! impl_arg_sortable {
    ($($ty:ty => ($argtopk:ident, $argsort:ident)),+ $(,)?) => {
        $(
            impl ArgSortable for $ty {
                #[inline]
                fn ct_argtopk_scratch_bytes(k: usize) -> usize {
                    let Ok(k_ll) = c_longlong::try_from(k) else {
                        return 0;
                    };
                    // SAFETY: pure size query with no pointer dereference.
                    unsafe { ffi::ttsort_topk_scratch_bytes(k_ll, ffi::TOPK_KV_64_ELEM_BYTES) }
                }

                #[inline]
                fn ct_argtopk_with_scratch<'a>(
                    keys: &[Self],
                    out_idx: &'a mut [u64],
                    largest: bool,
                    scratch: Option<&mut [u8]>,
                ) -> &'a mut [u64] {
                    let k = out_idx.len().min(keys.len());
                    if k == 0 {
                        return &mut out_idx[..0];
                    }
                    let (sc_ptr, sc_len) = scratch_parts(scratch);
                    // SAFETY: `keys` is valid for `keys.len()` reads, `out_idx` for `k` writes,
                    // and `sc_ptr` is null or valid for `sc_len` mutable bytes.
                    unsafe {
                        ffi::$argtopk(
                            keys.as_ptr(),
                            slice_len(keys.len()),
                            slice_len(k),
                            out_idx.as_mut_ptr(),
                            c_int::from(largest),
                            sc_ptr,
                            sc_len,
                        );
                    }
                    &mut out_idx[..k]
                }

                #[inline]
                fn ct_argsort_scratch_bytes(n: usize) -> usize {
                    let Ok(n_ll) = c_longlong::try_from(n) else {
                        return 0;
                    };
                    // SAFETY: pure size query with no pointer dereference.
                    unsafe { ffi::ttsort_argsort_scratch_bytes(n_ll, size_of::<Self>()) }
                }

                #[inline]
                fn ct_argsort_with_scratch(
                    keys: &[Self],
                    out_idx: &mut [u64],
                    descending: bool,
                    scratch: Option<&mut [u8]>,
                ) {
                    assert_eq!(keys.len(), out_idx.len(), "keys and out_idx length mismatch");
                    if keys.is_empty() {
                        return;
                    }
                    let (sc_ptr, sc_len) = scratch_parts(scratch);
                    // SAFETY: `keys` is valid for `keys.len()` reads, `out_idx` for `keys.len()`
                    // writes, and `sc_ptr` is null or valid for `sc_len` mutable bytes.
                    unsafe {
                        ffi::$argsort(
                            keys.as_ptr(),
                            slice_len(keys.len()),
                            out_idx.as_mut_ptr(),
                            c_int::from(descending),
                            sc_ptr,
                            sc_len,
                        );
                    }
                }
            }
        )+
    };
}

macro_rules! impl_topk_kv {
    ($(($k:ty, $v:ty, $elem_bytes:expr) => $func:ident),+ $(,)?) => {
        $(
            impl TopkKv<$v> for $k {
                #[inline]
                fn ct_topk_kv_scratch_bytes(k: usize) -> usize {
                    let Ok(k_ll) = c_longlong::try_from(k) else {
                        return 0;
                    };
                    // SAFETY: pure size query with no pointer dereference.
                    unsafe { ffi::ttsort_topk_scratch_bytes(k_ll, $elem_bytes) }
                }

                #[inline]
                fn ct_topk_kv_with_scratch<'a, 'b>(
                    keys: &[Self],
                    vals: &[$v],
                    out_keys: &'a mut [Self],
                    out_vals: &'b mut [$v],
                    largest: bool,
                    scratch: Option<&mut [u8]>,
                ) -> (&'a mut [Self], &'b mut [$v]) {
                    assert_eq!(keys.len(), vals.len(), "keys and vals length mismatch");
                    assert_eq!(
                        out_keys.len(),
                        out_vals.len(),
                        "out_keys and out_vals length mismatch"
                    );
                    let k = out_keys.len().min(keys.len());
                    if k == 0 {
                        return (&mut out_keys[..0], &mut out_vals[..0]);
                    }
                    let (sc_ptr, sc_len) = scratch_parts(scratch);
                    // SAFETY: inputs are valid for `keys.len()` reads, outputs for `k` writes,
                    // and `sc_ptr` is null or valid for `sc_len` mutable bytes.
                    unsafe {
                        ffi::$func(
                            keys.as_ptr(),
                            vals.as_ptr(),
                            slice_len(keys.len()),
                            slice_len(k),
                            out_keys.as_mut_ptr(),
                            out_vals.as_mut_ptr(),
                            c_int::from(largest),
                            sc_ptr,
                            sc_len,
                        );
                    }
                    (&mut out_keys[..k], &mut out_vals[..k])
                }
            }
        )+
    };
}

const _: () = {
    assert!(size_of::<u128>() == size_of::<ffi::TtsortU128>());
    assert!(align_of::<u128>() >= align_of::<ffi::TtsortU128>());
    assert!(size_of::<i128>() == size_of::<ffi::TtsortI128>());
    assert!(align_of::<i128>() >= align_of::<ffi::TtsortI128>());
};

#[cfg(not(target_endian = "little"))]
#[inline]
fn swap_u128_words(xs: &mut [u128]) {
    for x in xs {
        *x = x.rotate_left(64);
    }
}

#[cfg(not(target_endian = "little"))]
#[inline]
fn swap_i128_words(xs: &mut [i128]) {
    for x in xs {
        *x = x.rotate_left(64);
    }
}

impl Sortable for u128 {
    #[inline]
    fn ct_sort(xs: &mut [Self]) {
        if xs.len() <= 1 {
            return;
        }
        #[cfg(not(target_endian = "little"))]
        swap_u128_words(xs);
        // SAFETY: `TtsortU128` has exact size 16, alignment <= `u128`, and `(lo, hi)` word order
        // matches native `u128` on little-endian (and after word-swap on big-endian).
        unsafe {
            ffi::ttsort_uint128(
                xs.as_mut_ptr().cast::<ffi::TtsortU128>(),
                slice_len(xs.len()),
            );
        }
        #[cfg(not(target_endian = "little"))]
        swap_u128_words(xs);
    }

    #[inline]
    fn ct_sort_down(xs: &mut [Self]) {
        if xs.len() <= 1 {
            return;
        }
        #[cfg(not(target_endian = "little"))]
        swap_u128_words(xs);
        // SAFETY: `TtsortU128` has exact size 16, alignment <= `u128`, and `(lo, hi)` word order
        // matches native `u128` on little-endian (and after word-swap on big-endian).
        unsafe {
            ffi::ttsort_uint128_down(
                xs.as_mut_ptr().cast::<ffi::TtsortU128>(),
                slice_len(xs.len()),
            );
        }
        #[cfg(not(target_endian = "little"))]
        swap_u128_words(xs);
    }
}

impl Sortable for i128 {
    #[inline]
    fn ct_sort(xs: &mut [Self]) {
        if xs.len() <= 1 {
            return;
        }
        #[cfg(not(target_endian = "little"))]
        swap_i128_words(xs);
        // SAFETY: `TtsortI128` has exact size 16, alignment <= `i128`, and `(lo, hi)` word order
        // matches native `i128` on little-endian (and after word-swap on big-endian).
        unsafe {
            ffi::ttsort_int128(
                xs.as_mut_ptr().cast::<ffi::TtsortI128>(),
                slice_len(xs.len()),
            );
        }
        #[cfg(not(target_endian = "little"))]
        swap_i128_words(xs);
    }

    #[inline]
    fn ct_sort_down(xs: &mut [Self]) {
        if xs.len() <= 1 {
            return;
        }
        #[cfg(not(target_endian = "little"))]
        swap_i128_words(xs);
        // SAFETY: `TtsortI128` has exact size 16, alignment <= `i128`, and `(lo, hi)` word order
        // matches native `i128` on little-endian (and after word-swap on big-endian).
        unsafe {
            ffi::ttsort_int128_down(
                xs.as_mut_ptr().cast::<ffi::TtsortI128>(),
                slice_len(xs.len()),
            );
        }
        #[cfg(not(target_endian = "little"))]
        swap_i128_words(xs);
    }
}

impl_sortable! {
    i16 => (ttsort_int16, ttsort_int16_down),
    u16 => (ttsort_uint16, ttsort_uint16_down),
    i32 => (ttsort_int32, ttsort_int32_down),
    u32 => (ttsort_uint32, ttsort_uint32_down),
    f32 => (ttsort_float32, ttsort_float32_down),
    i64 => (ttsort_int64, ttsort_int64_down),
    u64 => (ttsort_uint64, ttsort_uint64_down),
    f64 => (ttsort_float64, ttsort_float64_down),
}

impl_selectable! {
    i32 => (ttsort_int32_topk, ttsort_int32_topk_largest),
    u32 => (ttsort_uint32_topk, ttsort_uint32_topk_largest),
    f32 => (ttsort_float32_topk, ttsort_float32_topk_largest),
    i64 => (ttsort_int64_topk, ttsort_int64_topk_largest),
    u64 => (ttsort_uint64_topk, ttsort_uint64_topk_largest),
    f64 => (ttsort_float64_topk, ttsort_float64_topk_largest),
}

impl_order_selectable! {
    i16 => ttsort_int16_select,
    u16 => ttsort_uint16_select,
    i32 => ttsort_int32_select,
    u32 => ttsort_uint32_select,
    f32 => ttsort_float32_select,
    i64 => ttsort_int64_select,
    u64 => ttsort_uint64_select,
    f64 => ttsort_float64_select,
}

impl_compactable! {
    u32 => (u32, ttsort_compact_u32),
    i32 => (u32, ttsort_compact_u32),
    f32 => (u32, ttsort_compact_u32),
    u64 => (u64, ttsort_compact_u64),
    i64 => (u64, ttsort_compact_u64),
    f64 => (u64, ttsort_compact_u64),
}

impl_kv_sortable! {
    (i32, u32) => (ttsort_kv_i32_u32, ttsort_kv_i32_u32_down),
    (u32, u32) => (ttsort_kv_u32_u32, ttsort_kv_u32_u32_down),
    (f32, u32) => (ttsort_kv_f32_u32, ttsort_kv_f32_u32_down),
    (i64, u64) => (ttsort_kv_i64_u64, ttsort_kv_i64_u64_down),
    (u64, u64) => (ttsort_kv_u64_u64, ttsort_kv_u64_u64_down),
    (f32, u64) => (ttsort_kv_f32_u64, ttsort_kv_f32_u64_down),
    (f64, u64) => (ttsort_kv_f64_u64, ttsort_kv_f64_u64_down),
}

impl_topk_kv! {
    (f32, u32, ffi::TOPK_KV_32_32_ELEM_BYTES) => ttsort_topk_kv_f32_u32,
    (i32, u32, ffi::TOPK_KV_32_32_ELEM_BYTES) => ttsort_topk_kv_i32_u32,
    (f32, u64, ffi::TOPK_KV_64_ELEM_BYTES)    => ttsort_topk_kv_f32_u64,
    (u64, u64, ffi::TOPK_KV_64_ELEM_BYTES)    => ttsort_topk_kv_u64_u64,
    (f64, u64, ffi::TOPK_KV_64_ELEM_BYTES)    => ttsort_topk_kv_f64_u64,
}

impl_arg_sortable! {
    i32 => (ttsort_argtopk_i32, ttsort_argsort_i32),
    u32 => (ttsort_argtopk_u32, ttsort_argsort_u32),
    f32 => (ttsort_argtopk_f32, ttsort_argsort_f32),
    i64 => (ttsort_argtopk_i64, ttsort_argsort_i64),
    u64 => (ttsort_argtopk_u64, ttsort_argsort_u64),
    f64 => (ttsort_argtopk_f64, ttsort_argsort_f64),
}
