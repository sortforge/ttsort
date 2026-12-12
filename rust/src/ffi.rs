//! Raw C99 FFI declarations matching `include/ttsort.h`.

use core::ffi::{c_char, c_int, c_longlong, c_void};

pub(crate) const TOPK_KV_32_32_ELEM_BYTES: usize = 8;
pub(crate) const TOPK_KV_64_ELEM_BYTES: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TtsortU128 {
    pub(crate) lo: u64,
    pub(crate) hi: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TtsortI128 {
    pub(crate) lo: u64,
    pub(crate) hi: i64,
}

extern "C" {
    pub(crate) fn ttsort_backend_name() -> *const c_char;

    pub(crate) fn ttsort_int16(x: *mut i16, n: c_longlong);
    pub(crate) fn ttsort_int16_down(x: *mut i16, n: c_longlong);
    pub(crate) fn ttsort_uint16(x: *mut u16, n: c_longlong);
    pub(crate) fn ttsort_uint16_down(x: *mut u16, n: c_longlong);

    pub(crate) fn ttsort_int32(x: *mut i32, n: c_longlong);
    pub(crate) fn ttsort_int32_down(x: *mut i32, n: c_longlong);
    pub(crate) fn ttsort_uint32(x: *mut u32, n: c_longlong);
    pub(crate) fn ttsort_uint32_down(x: *mut u32, n: c_longlong);
    pub(crate) fn ttsort_float32(x: *mut f32, n: c_longlong);
    pub(crate) fn ttsort_float32_down(x: *mut f32, n: c_longlong);

    pub(crate) fn ttsort_int64(x: *mut i64, n: c_longlong);
    pub(crate) fn ttsort_int64_down(x: *mut i64, n: c_longlong);
    pub(crate) fn ttsort_uint64(x: *mut u64, n: c_longlong);
    pub(crate) fn ttsort_uint64_down(x: *mut u64, n: c_longlong);
    pub(crate) fn ttsort_float64(x: *mut f64, n: c_longlong);
    pub(crate) fn ttsort_float64_down(x: *mut f64, n: c_longlong);

    pub(crate) fn ttsort_uint128(x: *mut TtsortU128, n: c_longlong);
    pub(crate) fn ttsort_uint128_down(x: *mut TtsortU128, n: c_longlong);
    pub(crate) fn ttsort_int128(x: *mut TtsortI128, n: c_longlong);
    pub(crate) fn ttsort_int128_down(x: *mut TtsortI128, n: c_longlong);

    pub(crate) fn ttsort_int32_topk(x: *const i32, n: c_longlong, k: c_longlong, out: *mut i32);
    pub(crate) fn ttsort_int32_topk_largest(
        x: *const i32,
        n: c_longlong,
        k: c_longlong,
        out: *mut i32,
    );
    pub(crate) fn ttsort_uint32_topk(x: *const u32, n: c_longlong, k: c_longlong, out: *mut u32);
    pub(crate) fn ttsort_uint32_topk_largest(
        x: *const u32,
        n: c_longlong,
        k: c_longlong,
        out: *mut u32,
    );
    pub(crate) fn ttsort_float32_topk(x: *const f32, n: c_longlong, k: c_longlong, out: *mut f32);
    pub(crate) fn ttsort_float32_topk_largest(
        x: *const f32,
        n: c_longlong,
        k: c_longlong,
        out: *mut f32,
    );
    pub(crate) fn ttsort_int64_topk(x: *const i64, n: c_longlong, k: c_longlong, out: *mut i64);
    pub(crate) fn ttsort_int64_topk_largest(
        x: *const i64,
        n: c_longlong,
        k: c_longlong,
        out: *mut i64,
    );
    pub(crate) fn ttsort_uint64_topk(x: *const u64, n: c_longlong, k: c_longlong, out: *mut u64);
    pub(crate) fn ttsort_uint64_topk_largest(
        x: *const u64,
        n: c_longlong,
        k: c_longlong,
        out: *mut u64,
    );
    pub(crate) fn ttsort_float64_topk(x: *const f64, n: c_longlong, k: c_longlong, out: *mut f64);
    pub(crate) fn ttsort_float64_topk_largest(
        x: *const f64,
        n: c_longlong,
        k: c_longlong,
        out: *mut f64,
    );

    pub(crate) fn ttsort_kv_i32_u32(keys: *mut i32, vals: *mut u32, n: c_longlong);
    pub(crate) fn ttsort_kv_i32_u32_down(keys: *mut i32, vals: *mut u32, n: c_longlong);
    pub(crate) fn ttsort_kv_u32_u32(keys: *mut u32, vals: *mut u32, n: c_longlong);
    pub(crate) fn ttsort_kv_u32_u32_down(keys: *mut u32, vals: *mut u32, n: c_longlong);
    pub(crate) fn ttsort_kv_f32_u32(keys: *mut f32, vals: *mut u32, n: c_longlong);
    pub(crate) fn ttsort_kv_f32_u32_down(keys: *mut f32, vals: *mut u32, n: c_longlong);
    pub(crate) fn ttsort_kv_i64_u64(keys: *mut i64, vals: *mut u64, n: c_longlong);
    pub(crate) fn ttsort_kv_i64_u64_down(keys: *mut i64, vals: *mut u64, n: c_longlong);
    pub(crate) fn ttsort_kv_u64_u64(keys: *mut u64, vals: *mut u64, n: c_longlong);
    pub(crate) fn ttsort_kv_u64_u64_down(keys: *mut u64, vals: *mut u64, n: c_longlong);
    pub(crate) fn ttsort_kv_f32_u64(keys: *mut f32, vals: *mut u64, n: c_longlong);
    pub(crate) fn ttsort_kv_f32_u64_down(keys: *mut f32, vals: *mut u64, n: c_longlong);
    pub(crate) fn ttsort_kv_f64_u64(keys: *mut f64, vals: *mut u64, n: c_longlong);
    pub(crate) fn ttsort_kv_f64_u64_down(keys: *mut f64, vals: *mut u64, n: c_longlong);

    pub(crate) fn ttsort_topk_scratch_bytes(k: c_longlong, elem_bytes: usize) -> usize;
    pub(crate) fn ttsort_argsort_scratch_bytes(n: c_longlong, elem_bytes: usize) -> usize;

    pub(crate) fn ttsort_topk_kv_f32_u32(
        keys: *const f32,
        vals: *const u32,
        n: c_longlong,
        k: c_longlong,
        out_keys: *mut f32,
        out_vals: *mut u32,
        largest: c_int,
        scratch: *mut c_void,
        scratch_bytes: usize,
    );
    pub(crate) fn ttsort_topk_kv_f32_u64(
        keys: *const f32,
        vals: *const u64,
        n: c_longlong,
        k: c_longlong,
        out_keys: *mut f32,
        out_vals: *mut u64,
        largest: c_int,
        scratch: *mut c_void,
        scratch_bytes: usize,
    );
    pub(crate) fn ttsort_topk_kv_u64_u64(
        keys: *const u64,
        vals: *const u64,
        n: c_longlong,
        k: c_longlong,
        out_keys: *mut u64,
        out_vals: *mut u64,
        largest: c_int,
        scratch: *mut c_void,
        scratch_bytes: usize,
    );
    pub(crate) fn ttsort_topk_kv_f64_u64(
        keys: *const f64,
        vals: *const u64,
        n: c_longlong,
        k: c_longlong,
        out_keys: *mut f64,
        out_vals: *mut u64,
        largest: c_int,
        scratch: *mut c_void,
        scratch_bytes: usize,
    );
    pub(crate) fn ttsort_topk_kv_i32_u32(
        keys: *const i32,
        vals: *const u32,
        n: c_longlong,
        k: c_longlong,
        out_keys: *mut i32,
        out_vals: *mut u32,
        largest: c_int,
        scratch: *mut c_void,
        scratch_bytes: usize,
    );

    pub(crate) fn ttsort_argtopk_i32(
        keys: *const i32,
        n: c_longlong,
        k: c_longlong,
        out_idx: *mut u64,
        largest: c_int,
        scratch: *mut c_void,
        scratch_bytes: usize,
    );
    pub(crate) fn ttsort_argtopk_u32(
        keys: *const u32,
        n: c_longlong,
        k: c_longlong,
        out_idx: *mut u64,
        largest: c_int,
        scratch: *mut c_void,
        scratch_bytes: usize,
    );
    pub(crate) fn ttsort_argtopk_f32(
        keys: *const f32,
        n: c_longlong,
        k: c_longlong,
        out_idx: *mut u64,
        largest: c_int,
        scratch: *mut c_void,
        scratch_bytes: usize,
    );
    pub(crate) fn ttsort_argtopk_i64(
        keys: *const i64,
        n: c_longlong,
        k: c_longlong,
        out_idx: *mut u64,
        largest: c_int,
        scratch: *mut c_void,
        scratch_bytes: usize,
    );
    pub(crate) fn ttsort_argtopk_u64(
        keys: *const u64,
        n: c_longlong,
        k: c_longlong,
        out_idx: *mut u64,
        largest: c_int,
        scratch: *mut c_void,
        scratch_bytes: usize,
    );
    pub(crate) fn ttsort_argtopk_f64(
        keys: *const f64,
        n: c_longlong,
        k: c_longlong,
        out_idx: *mut u64,
        largest: c_int,
        scratch: *mut c_void,
        scratch_bytes: usize,
    );

    pub(crate) fn ttsort_argsort_i32(
        keys: *const i32,
        n: c_longlong,
        out_idx: *mut u64,
        descending: c_int,
        scratch: *mut c_void,
        scratch_bytes: usize,
    );
    pub(crate) fn ttsort_argsort_u32(
        keys: *const u32,
        n: c_longlong,
        out_idx: *mut u64,
        descending: c_int,
        scratch: *mut c_void,
        scratch_bytes: usize,
    );
    pub(crate) fn ttsort_argsort_f32(
        keys: *const f32,
        n: c_longlong,
        out_idx: *mut u64,
        descending: c_int,
        scratch: *mut c_void,
        scratch_bytes: usize,
    );
    pub(crate) fn ttsort_argsort_i64(
        keys: *const i64,
        n: c_longlong,
        out_idx: *mut u64,
        descending: c_int,
        scratch: *mut c_void,
        scratch_bytes: usize,
    );
    pub(crate) fn ttsort_argsort_u64(
        keys: *const u64,
        n: c_longlong,
        out_idx: *mut u64,
        descending: c_int,
        scratch: *mut c_void,
        scratch_bytes: usize,
    );
    pub(crate) fn ttsort_argsort_f64(
        keys: *const f64,
        n: c_longlong,
        out_idx: *mut u64,
        descending: c_int,
        scratch: *mut c_void,
        scratch_bytes: usize,
    );

    pub(crate) fn ttsort_int16_select(x: *const i16, n: c_longlong, k: c_longlong) -> i16;
    pub(crate) fn ttsort_uint16_select(x: *const u16, n: c_longlong, k: c_longlong) -> u16;
    pub(crate) fn ttsort_int32_select(x: *const i32, n: c_longlong, k: c_longlong) -> i32;
    pub(crate) fn ttsort_uint32_select(x: *const u32, n: c_longlong, k: c_longlong) -> u32;
    pub(crate) fn ttsort_float32_select(x: *const f32, n: c_longlong, k: c_longlong) -> f32;
    pub(crate) fn ttsort_int64_select(x: *const i64, n: c_longlong, k: c_longlong) -> i64;
    pub(crate) fn ttsort_uint64_select(x: *const u64, n: c_longlong, k: c_longlong) -> u64;
    pub(crate) fn ttsort_float64_select(x: *const f64, n: c_longlong, k: c_longlong) -> f64;

    pub(crate) fn ttsort_compact_u32(x: *mut u32, marks: *const u8, n: c_longlong) -> c_longlong;
    pub(crate) fn ttsort_compact_u64(x: *mut u64, marks: *const u8, n: c_longlong) -> c_longlong;
    pub(crate) fn ttsort_compact_bytes(
        buf: *mut c_void,
        marks: *const u8,
        n: c_longlong,
        elem_bytes: usize,
    ) -> c_longlong;
}
