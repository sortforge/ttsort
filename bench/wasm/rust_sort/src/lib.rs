use core::slice;

static mut ARENA: [u64; 524_288] = [0; 524_288];

#[no_mangle]
pub extern "C" fn arena_ptr() -> u32 {
    core::ptr::addr_of_mut!(ARENA) as u32
}

#[no_mangle]
pub extern "C" fn ipnsort_i32(ptr: *mut i32, n: usize) {
    let s = unsafe { slice::from_raw_parts_mut(ptr, n) };
    s.sort_unstable();
}

#[no_mangle]
pub extern "C" fn ipnsort_i64(ptr: *mut i64, n: usize) {
    let s = unsafe { slice::from_raw_parts_mut(ptr, n) };
    s.sort_unstable();
}

#[no_mangle]
pub extern "C" fn ipnsort_f32(ptr: *mut f32, n: usize) {
    let s = unsafe { slice::from_raw_parts_mut(ptr, n) };
    s.sort_unstable_by(f32::total_cmp);
}
