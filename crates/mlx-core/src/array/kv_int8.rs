//! Per-row symmetric int8 KV rows (Splash's target KV format): one int8 row
//! of `head_dim` per (batch, head, token) with one fp32 scale,
//! `scale = max|x| / 127`, `q = clamp(rint(x * 127 / max), -127, 127)`.
//!
//! The block-paged pool stores its int8 pages this way; its dense readers
//! dequantize through [`dequantize_kv_rows`]. The row quantizer is the
//! reference the pool's store is checked against.

use super::MxArray;
use mlx_sys as sys;
use napi::bindgen_prelude::*;

/// Quantized rows: `keys` / `values` int8 `[B, H, N, 256]`, `key_scales` /
/// `value_scales` float32 `[B, H, N]`.
#[cfg(any(test, feature = "test-hooks"))]
#[derive(Clone)]
pub struct Int8KvRows {
    pub keys: MxArray,
    pub values: MxArray,
    pub key_scales: MxArray,
    pub value_scales: MxArray,
}

#[cfg(any(test, feature = "test-hooks"))]
fn quantize_with(
    x: &MxArray,
    entry: unsafe extern "C-unwind" fn(
        *mut sys::mlx_array,
        *mut *mut sys::mlx_array,
        *mut *mut sys::mlx_array,
    ) -> i32,
    context: &str,
) -> Result<(MxArray, MxArray)> {
    let mut q: *mut sys::mlx_array = std::ptr::null_mut();
    let mut s: *mut sys::mlx_array = std::ptr::null_mut();
    // SAFETY: `x` is a live array handle; the out pointers receive owned
    // handles on success and stay null on failure.
    let status = unsafe { entry(x.as_raw_ptr(), &mut q, &mut s) };
    if status != 0 {
        return Err(Error::from_reason(format!(
            "{context}: int8 row quantization failed (details on stderr)"
        )));
    }
    Ok((
        MxArray::from_handle(q, context)?,
        MxArray::from_handle(s, context)?,
    ))
}

/// BF16 rows `[B, H, N, 256]` -> `(int8 rows, fp32 scales [B, H, N])`.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn quantize_kv_rows(x: &MxArray) -> Result<(MxArray, MxArray)> {
    quantize_with(x, sys::mlx_kv_int8_quantize_rows, "quantize_kv_rows")
}

/// The MLX-op reference of [`quantize_kv_rows`] (tests).
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn quantize_kv_rows_reference(x: &MxArray) -> Result<(MxArray, MxArray)> {
    quantize_with(
        x,
        sys::mlx_kv_int8_quantize_rows_reference,
        "quantize_kv_rows_reference",
    )
}

/// int8 rows `[B, H, N, 128 | 256]` x fp32 scales `[B, H, N]` -> BF16 rows
/// (the paged int8 pool's dense readers use the 128 form).
pub fn dequantize_kv_rows(q: &MxArray, s: &MxArray) -> Result<MxArray> {
    // SAFETY: both handles are live arrays; the result is an owned handle or
    // null on failure.
    let handle = unsafe { sys::mlx_kv_int8_dequantize_rows(q.as_raw_ptr(), s.as_raw_ptr()) };
    MxArray::from_handle(handle, "dequantize_kv_rows")
}

#[cfg(any(test, feature = "test-hooks"))]
impl Int8KvRows {
    /// Quantize a BF16 `(keys, values)` pair.
    pub fn quantize(keys: &MxArray, values: &MxArray) -> Result<Self> {
        let (k, ks) = quantize_kv_rows(keys)?;
        let (v, vs) = quantize_kv_rows(values)?;
        Ok(Self {
            keys: k,
            values: v,
            key_scales: ks,
            value_scales: vs,
        })
    }

    /// BF16 `(keys, values)` of these rows.
    pub fn dequantize(&self) -> Result<(MxArray, MxArray)> {
        Ok((
            dequantize_kv_rows(&self.keys, &self.key_scales)?,
            dequantize_kv_rows(&self.values, &self.value_scales)?,
        ))
    }

    /// Rows `[start, end)` along the token axis of every array (views).
    pub fn slice_tokens(&self, start: i64, end: i64) -> Result<Self> {
        Ok(Self {
            keys: self.keys.slice_axis(2, start, end)?,
            values: self.values.slice_axis(2, start, end)?,
            key_scales: self.key_scales.slice_axis(2, start, end)?,
            value_scales: self.value_scales.slice_axis(2, start, end)?,
        })
    }
}
