//! Metal KV ring-window tail-store kernel wrapper.

use mlx_sys as sys;
use napi::bindgen_prelude::*;

use crate::array::MxArray;

#[inline]
pub(super) fn store_window_tail(
    window: [&MxArray; 4],
    keys: &MxArray,
    values: &MxArray,
) -> Result<Option<Vec<MxArray>>> {
    let args = [
        window[0].as_raw_ptr(),
        window[1].as_raw_ptr(),
        window[2].as_raw_ptr(),
        window[3].as_raw_ptr(),
        keys.as_raw_ptr(),
        values.as_raw_ptr(),
    ];
    let mut out = [std::ptr::null_mut(); 4];
    let stored = unsafe { sys::mlx_kv_store_window_tail(args.as_ptr(), out.as_mut_ptr()) };
    if !stored {
        return Ok(None);
    }
    let handles = out
        .into_iter()
        .map(|handle| MxArray::from_handle(handle, "compiled draft tail store"))
        .collect::<Result<Vec<_>>>()?;
    Ok(Some(handles))
}

#[inline]
pub(super) fn store_window_tail_batched(
    windows: &[MxArray],
    block_keys: &MxArray,
    block_values: &MxArray,
    n: usize,
) -> Result<Option<Vec<MxArray>>> {
    if n == 0 || n > 8 || windows.len() != n * 4 {
        return Ok(None);
    }
    let mut win_ptrs = [std::ptr::null_mut(); 32];
    for (dst, src) in win_ptrs.iter_mut().zip(windows.iter()) {
        *dst = src.as_raw_ptr();
    }
    let mut raw_out = [std::ptr::null_mut(); 32];
    let ok = unsafe {
        sys::mlx_kv_store_window_tail_batched(
            win_ptrs.as_ptr(),
            block_keys.as_raw_ptr(),
            block_values.as_raw_ptr(),
            n as i32,
            raw_out.as_mut_ptr(),
        )
    };
    if !ok {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(n * 4);
    for &ptr in &raw_out[..n * 4] {
        out.push(MxArray::from_handle(ptr, "kv_store_window_tail_batched")?);
    }
    Ok(Some(out))
}
