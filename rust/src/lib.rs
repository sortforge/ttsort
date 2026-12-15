//! Fast, formally verified constant-time SIMD sort.
//!
//! Dispatches at runtime across AVX-512, AVX2, SSE4.2, ARM64 SVE/NEON, RISC-V RVV 1.0,
//! WebAssembly SIMD128, and portable C99.
//!
//! # Security model
//!
//! - Element values, keys, payload values, and compaction marks are treated as secret; array
//!   lengths `n`, top-k counts `k`, and record sizes `elem_bytes` are public.
//! - Floating-point operations follow IEEE-754 total order
//!   (`-NaN < -inf < -0.0 < +0.0 < +inf < +NaN`). Tie-breaking on equal keys in
//!   [`sort_kv`], [`topk_kv`], [`argtopk`], and [`argsort`] is unstable; [`compact`] is stable.
//! - The default `alloc` feature enables C heap allocation (`malloc`/`free`) for large `topk`,
//!   `topk_kv`, `argtopk`, and `argsort` scratch buffers. Disable it (`default-features = false`)
//!   for heap-free `no_std` builds (`TTSORT_NO_MALLOC`), and pass caller-owned scratch sized with
//!   [`topk_kv_scratch_bytes`], [`argtopk_scratch_bytes`], or [`argsort_scratch_bytes`] to avoid
//!   O(1)-space fallbacks (`O(n*k)` for `topk_kv`/`argtopk`, `O(n^2)` for `argsort`). Undersized
//!   scratch falls back to heap allocation (with `alloc`) or the in-place path (without `alloc`).
//!
//! # Examples
//!
//! ```
//! let mut xs = [42i32, -7, 13, 0, 99];
//! ttsort::sort(&mut xs);
//! assert_eq!(xs, [-7, 0, 13, 42, 99]);
//!
//! let mut buf = [0i32; 2];
//! let top = ttsort::topk(&xs, &mut buf);
//! assert_eq!(top, [-7, 0]);
//!
//! assert_eq!(ttsort::select(&xs, 2), Some(13));
//! assert_eq!(ttsort::median(&xs), Some(13));
//! ```
#![no_std]
#![doc(
    html_logo_url = "https://sortforge.github.io/favicon.svg",
    html_favicon_url = "https://sortforge.github.io/favicon.svg"
)]

mod ffi;
mod traits;

#[cfg(test)]
mod tests;

use core::ffi::{c_char, c_longlong, c_void, CStr};
use core::fmt;
use core::ptr;

pub use traits::{
    ArgSortable, Compactable, KvSortable, OrderSelectable, Selectable, Sortable, TopkKv,
};

// Every Rust slice of non-ZST elements has `len <= isize::MAX <= c_longlong::MAX`.
const _: () = assert!((isize::MAX as i128) <= (c_longlong::MAX as i128));

/// Active SIMD backend selected at runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Backend {
    /// x86-64 AVX-512.
    Avx512,
    /// x86-64 AVX2.
    Avx2,
    /// x86-64 SSE4.2.
    Sse42,
    /// ARM64 SVE / SVE2.
    Sve,
    /// ARM64 NEON.
    Neon,
    /// RISC-V RVV 1.0.
    Rvv,
    /// WebAssembly SIMD128.
    Wasm128,
    /// Portable scalar C99 fallback.
    Portable,
}

impl Backend {
    /// Returns the lowercase backend identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Avx512 => "avx512",
            Self::Avx2 => "avx2",
            Self::Sse42 => "sse42",
            Self::Sve => "sve",
            Self::Neon => "neon",
            Self::Rvv => "rvv",
            Self::Wasm128 => "wasm128",
            Self::Portable => "portable",
        }
    }
    /// Parses a C `ttsort_backend_name()` ASCII byte slice into a [`Backend`].
    #[must_use]
    pub(crate) fn from_c_name(name: &[u8]) -> Self {
        match name {
            b"avx512" => Self::Avx512,
            b"avx2" => Self::Avx2,
            b"sse42" => Self::Sse42,
            b"sve" => Self::Sve,
            b"neon" => Self::Neon,
            b"rvv" => Self::Rvv,
            b"wasm128" => Self::Wasm128,
            _ => Self::Portable,
        }
    }
}

impl AsRef<str> for Backend {
    #[inline]
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Returns the active runtime-selected backend.
#[must_use]
pub fn backend() -> Backend {
    // SAFETY: `ttsort_backend_name` returns a static NUL-terminated ASCII literal.
    let ptr: *const c_char = unsafe { ffi::ttsort_backend_name() };
    // SAFETY: `ptr` points to a static NUL-terminated ASCII literal.
    let name = unsafe { CStr::from_ptr(ptr) };
    Backend::from_c_name(name.to_bytes())
}

#[inline]
#[allow(clippy::cast_possible_wrap)]
pub(crate) const fn slice_len(len: usize) -> c_longlong {
    len as c_longlong
}

#[inline]
pub(crate) fn scratch_parts(scratch: Option<&mut [u8]>) -> (*mut c_void, usize) {
    match scratch {
        Some(s) if !s.is_empty() => (s.as_mut_ptr().cast::<c_void>(), s.len()),
        _ => (ptr::null_mut(), 0),
    }
}

/// Sorts `xs` in ascending order in constant time.
#[inline]
pub fn sort<T: Sortable>(xs: &mut [T]) {
    T::ct_sort(xs);
}

/// Sorts `xs` in descending order in constant time.
#[inline]
pub fn sort_down<T: Sortable>(xs: &mut [T]) {
    T::ct_sort_down(xs);
}

/// Writes the smallest `out.len().min(xs.len())` elements of `xs` in ascending order into `out`
/// and returns the written prefix.
#[must_use]
#[inline]
pub fn topk<'a, T: Selectable>(xs: &[T], out: &'a mut [T]) -> &'a mut [T] {
    T::ct_topk(xs, out)
}

/// Writes the largest `out.len().min(xs.len())` elements of `xs` in descending order into `out`
/// and returns the written prefix.
#[must_use]
#[inline]
pub fn topk_largest<'a, T: Selectable>(xs: &[T], out: &'a mut [T]) -> &'a mut [T] {
    T::ct_topk_largest(xs, out)
}

/// Returns the constant-time order statistic `sorted[k]`, or `None` if `k >= xs.len()`.
#[must_use]
#[inline]
pub fn select<T: OrderSelectable>(xs: &[T], k: usize) -> Option<T> {
    T::ct_select(xs, k)
}

/// Returns the constant-time lower median `sorted[(n - 1) / 2]`, or `None` if `xs` is empty.
#[must_use]
#[inline]
pub fn median<T: OrderSelectable>(xs: &[T]) -> Option<T> {
    T::ct_select(xs, xs.len().checked_sub(1)? / 2)
}

/// Stably moves all marked elements of `xs` to `xs[..m]` in constant time and returns `m`.
///
/// Any non-zero byte in `marks` is treated as marked.
///
/// # Panics
///
/// Panics if `xs.len() != marks.len()`.
#[must_use]
#[inline]
pub fn compact<T: Compactable>(xs: &mut [T], marks: &[u8]) -> usize {
    T::ct_compact(xs, marks)
}

/// Stably compacts `marks.len()` fixed-size records of `elem_bytes` bytes each in `buf`
/// in constant time, returning the number of marked records.
///
/// # Panics
///
/// Panics if `buf.len() != marks.len().checked_mul(elem_bytes)`.
#[must_use]
#[inline]
pub fn compact_bytes(buf: &mut [u8], elem_bytes: usize, marks: &[u8]) -> usize {
    let expected = marks
        .len()
        .checked_mul(elem_bytes)
        .expect("record buffer byte size overflow");
    assert_eq!(buf.len(), expected, "buf.len() != marks.len() * elem_bytes");
    if marks.is_empty() {
        return 0;
    }
    // SAFETY: `buf` has exact length `marks.len() * elem_bytes` and `marks` has `marks.len()` bytes.
    let m = unsafe {
        ffi::ttsort_compact_bytes(
            buf.as_mut_ptr().cast::<c_void>(),
            marks.as_ptr(),
            slice_len(marks.len()),
            elem_bytes,
        )
    };
    usize::try_from(m).unwrap_or(0)
}

/// Sorts `keys` ascending in constant time while permuting `vals` in lockstep.
///
/// # Panics
///
/// Panics if `keys.len() != vals.len()`.
#[inline]
pub fn sort_kv<K: KvSortable<V>, V>(keys: &mut [K], vals: &mut [V]) {
    K::ct_sort_kv(keys, vals);
}

/// Sorts `keys` descending in constant time while permuting `vals` in lockstep.
///
/// # Panics
///
/// Panics if `keys.len() != vals.len()`.
#[inline]
pub fn sort_kv_down<K: KvSortable<V>, V>(keys: &mut [K], vals: &mut [V]) {
    K::ct_sort_kv_down(keys, vals);
}

/// Returns the scratch buffer size in bytes needed for zero-allocation [`topk_kv_with_scratch`]
/// (including alignment headroom; returns `0` when `k <= 32` or on size overflow).
#[must_use]
#[inline]
pub fn topk_kv_scratch_bytes<K: TopkKv<V>, V>(k: usize) -> usize {
    K::ct_topk_kv_scratch_bytes(k)
}

/// Writes the smallest `out_keys.len().min(keys.len())` `(key, val)` pairs in ascending key order
/// into `(out_keys, out_vals)` and returns the written prefixes.
///
/// # Panics
///
/// Panics if `keys.len() != vals.len()` or `out_keys.len() != out_vals.len()`.
#[must_use]
#[inline]
pub fn topk_kv<'a, 'b, K: TopkKv<V>, V>(
    keys: &[K],
    vals: &[V],
    out_keys: &'a mut [K],
    out_vals: &'b mut [V],
) -> (&'a mut [K], &'b mut [V]) {
    K::ct_topk_kv_with_scratch(keys, vals, out_keys, out_vals, false, None)
}

/// Writes the largest `out_keys.len().min(keys.len())` `(key, val)` pairs in descending key order
/// into `(out_keys, out_vals)` and returns the written prefixes.
///
/// # Panics
///
/// Panics if `keys.len() != vals.len()` or `out_keys.len() != out_vals.len()`.
#[must_use]
#[inline]
pub fn topk_kv_largest<'a, 'b, K: TopkKv<V>, V>(
    keys: &[K],
    vals: &[V],
    out_keys: &'a mut [K],
    out_vals: &'b mut [V],
) -> (&'a mut [K], &'b mut [V]) {
    K::ct_topk_kv_with_scratch(keys, vals, out_keys, out_vals, true, None)
}

/// Zero-allocation variant of [`topk_kv`] using a caller-provided `scratch` buffer
/// sized with [`topk_kv_scratch_bytes`].
///
/// # Panics
///
/// Panics if `keys.len() != vals.len()` or `out_keys.len() != out_vals.len()`.
#[must_use]
#[inline]
pub fn topk_kv_with_scratch<'a, 'b, K: TopkKv<V>, V>(
    keys: &[K],
    vals: &[V],
    out_keys: &'a mut [K],
    out_vals: &'b mut [V],
    scratch: &mut [u8],
) -> (&'a mut [K], &'b mut [V]) {
    K::ct_topk_kv_with_scratch(keys, vals, out_keys, out_vals, false, Some(scratch))
}

/// Zero-allocation variant of [`topk_kv_largest`] using a caller-provided `scratch` buffer
/// sized with [`topk_kv_scratch_bytes`].
///
/// # Panics
///
/// Panics if `keys.len() != vals.len()` or `out_keys.len() != out_vals.len()`.
#[must_use]
#[inline]
pub fn topk_kv_largest_with_scratch<'a, 'b, K: TopkKv<V>, V>(
    keys: &[K],
    vals: &[V],
    out_keys: &'a mut [K],
    out_vals: &'b mut [V],
    scratch: &mut [u8],
) -> (&'a mut [K], &'b mut [V]) {
    K::ct_topk_kv_with_scratch(keys, vals, out_keys, out_vals, true, Some(scratch))
}

/// Returns the scratch buffer size in bytes needed for zero-allocation
/// [`argtopk_with_scratch`] (`0` when `k <= 32` or on size overflow).
#[must_use]
#[inline]
pub fn argtopk_scratch_bytes<T: ArgSortable>(k: usize) -> usize {
    T::ct_argtopk_scratch_bytes(k)
}

/// Writes the indices (`0..keys.len()`) of the smallest `out_idx.len().min(keys.len())`
/// elements in ascending key order into `out_idx` and returns the written prefix.
#[must_use]
#[inline]
pub fn argtopk<'a, T: ArgSortable>(keys: &[T], out_idx: &'a mut [u64]) -> &'a mut [u64] {
    T::ct_argtopk_with_scratch(keys, out_idx, false, None)
}

/// Writes the indices (`0..keys.len()`) of the largest `out_idx.len().min(keys.len())`
/// elements in descending key order into `out_idx` and returns the written prefix.
#[must_use]
#[inline]
pub fn argtopk_largest<'a, T: ArgSortable>(keys: &[T], out_idx: &'a mut [u64]) -> &'a mut [u64] {
    T::ct_argtopk_with_scratch(keys, out_idx, true, None)
}

/// Zero-allocation variant of [`argtopk`] using a caller-provided `scratch` buffer
/// sized with [`argtopk_scratch_bytes`].
#[must_use]
#[inline]
pub fn argtopk_with_scratch<'a, T: ArgSortable>(
    keys: &[T],
    out_idx: &'a mut [u64],
    scratch: &mut [u8],
) -> &'a mut [u64] {
    T::ct_argtopk_with_scratch(keys, out_idx, false, Some(scratch))
}

/// Zero-allocation variant of [`argtopk_largest`] using a caller-provided `scratch` buffer
/// sized with [`argtopk_scratch_bytes`].
#[must_use]
#[inline]
pub fn argtopk_largest_with_scratch<'a, T: ArgSortable>(
    keys: &[T],
    out_idx: &'a mut [u64],
    scratch: &mut [u8],
) -> &'a mut [u64] {
    T::ct_argtopk_with_scratch(keys, out_idx, true, Some(scratch))
}

/// Returns the scratch buffer size in bytes needed for zero-allocation
/// [`argsort_with_scratch`] (`0` when `n <= 1` or on size overflow).
#[must_use]
#[inline]
pub fn argsort_scratch_bytes<T: ArgSortable>(n: usize) -> usize {
    T::ct_argsort_scratch_bytes(n)
}

/// Writes permutation indices `0..keys.len()` ordering `keys` ascending into `out_idx`
/// in constant time without mutating `keys`.
///
/// # Panics
///
/// Panics if `keys.len() != out_idx.len()`.
#[inline]
pub fn argsort<T: ArgSortable>(keys: &[T], out_idx: &mut [u64]) {
    T::ct_argsort_with_scratch(keys, out_idx, false, None);
}

/// Writes permutation indices `0..keys.len()` ordering `keys` descending into `out_idx`
/// in constant time without mutating `keys`.
///
/// # Panics
///
/// Panics if `keys.len() != out_idx.len()`.
#[inline]
pub fn argsort_down<T: ArgSortable>(keys: &[T], out_idx: &mut [u64]) {
    T::ct_argsort_with_scratch(keys, out_idx, true, None);
}

/// Zero-allocation variant of [`argsort`] using a caller-provided `scratch` buffer
/// sized with [`argsort_scratch_bytes`].
///
/// # Panics
///
/// Panics if `keys.len() != out_idx.len()`.
#[inline]
pub fn argsort_with_scratch<T: ArgSortable>(keys: &[T], out_idx: &mut [u64], scratch: &mut [u8]) {
    T::ct_argsort_with_scratch(keys, out_idx, false, Some(scratch));
}

/// Zero-allocation variant of [`argsort_down`] using a caller-provided `scratch` buffer
/// sized with [`argsort_scratch_bytes`].
///
/// # Panics
///
/// Panics if `keys.len() != out_idx.len()`.
#[inline]
pub fn argsort_down_with_scratch<T: ArgSortable>(
    keys: &[T],
    out_idx: &mut [u64],
    scratch: &mut [u8],
) {
    T::ct_argsort_with_scratch(keys, out_idx, true, Some(scratch));
}
