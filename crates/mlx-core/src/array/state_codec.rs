//! Per-32 symmetric int8 GDN recurrent state codec (Splash 1.7.0+ StateCodec
//! parity): each 32-element block along the last axis stores 32 `Int8` codes
//! and one `BFloat16` scale (`max|x| * (1 / 127)` rounded to BF16, or quiet
//! NaN `0x7fc0` if any element in the block is NaN/Inf so non-finite state
//! never restores finite).

use super::{DType, MxArray};
use mlx_sys as sys;
use napi::bindgen_prelude::*;

/// Elements per BF16 scale block along the last dimension (`SPLASH_STATE_CODEC_BLOCK`).
pub const STATE_CODEC_BLOCK: usize = 32;

fn validate_quantize_input(x: &MxArray, context: &str) -> Result<()> {
    let dtype = x.dtype()?;
    if dtype != DType::Float32 {
        return Err(Error::from_reason(format!(
            "{context}: expected Float32 input, got {dtype:?}"
        )));
    }
    let ndim = x.ndim()?;
    if ndim == 0 {
        return Err(Error::from_reason(format!(
            "{context}: expected rank >= 1 input"
        )));
    }
    let last_dim = x.shape_at(ndim - 1)?;
    if last_dim <= 0 || !(last_dim as usize).is_multiple_of(STATE_CODEC_BLOCK) {
        return Err(Error::from_reason(format!(
            "{context}: last dimension {last_dim} must be a positive multiple of {STATE_CODEC_BLOCK}"
        )));
    }
    Ok(())
}

fn validate_dequantize_inputs(codes: &MxArray, scales: &MxArray, context: &str) -> Result<()> {
    let codes_dtype = codes.dtype()?;
    if codes_dtype != DType::Int8 {
        return Err(Error::from_reason(format!(
            "{context}: expected Int8 codes, got {codes_dtype:?}"
        )));
    }
    let scales_dtype = scales.dtype()?;
    if scales_dtype != DType::BFloat16 {
        return Err(Error::from_reason(format!(
            "{context}: expected BFloat16 scales, got {scales_dtype:?}"
        )));
    }
    let ndim = codes.ndim()?;
    if ndim == 0 || scales.ndim()? != ndim {
        return Err(Error::from_reason(format!(
            "{context}: codes (ndim {ndim}) and scales (ndim {}) must match with ndim >= 1",
            scales.ndim()?
        )));
    }
    for axis in 0..ndim - 1 {
        let cd = codes.shape_at(axis)?;
        let sd = scales.shape_at(axis)?;
        if cd != sd {
            return Err(Error::from_reason(format!(
                "{context}: dimension mismatch at axis {axis} ({cd} vs {sd})"
            )));
        }
    }
    let last_dim = codes.shape_at(ndim - 1)?;
    let scales_last = scales.shape_at(ndim - 1)?;
    if last_dim <= 0
        || !(last_dim as usize).is_multiple_of(STATE_CODEC_BLOCK)
        || scales_last != last_dim / STATE_CODEC_BLOCK as i64
    {
        return Err(Error::from_reason(format!(
            "{context}: invalid last dims codes={last_dim}, scales={scales_last} (block={STATE_CODEC_BLOCK})"
        )));
    }
    Ok(())
}

fn quantize_with(
    x: &MxArray,
    entry: unsafe extern "C-unwind" fn(
        *mut sys::mlx_array,
        *mut *mut sys::mlx_array,
        *mut *mut sys::mlx_array,
    ) -> i32,
    context: &str,
) -> Result<(MxArray, MxArray)> {
    validate_quantize_input(x, context)?;
    let mut codes: *mut sys::mlx_array = std::ptr::null_mut();
    let mut scales: *mut sys::mlx_array = std::ptr::null_mut();
    // SAFETY: `x` is a live array handle; the out pointers receive owned
    // handles on success and remain null on failure.
    let status = unsafe { entry(x.as_raw_ptr(), &mut codes, &mut scales) };
    if status != 0 {
        return Err(Error::from_reason(format!(
            "{context}: state codec quantization failed (details on stderr)"
        )));
    }
    Ok((
        MxArray::from_handle(codes, context)?,
        MxArray::from_handle(scales, context)?,
    ))
}

/// Float32 `[..., D]` (`D > 0`, `D % 32 == 0`) -> `(Int8 [..., D], BFloat16 [..., D/32])`.
pub fn quantize_f32_block32(x: &MxArray) -> Result<(MxArray, MxArray)> {
    quantize_with(x, sys::mlx_state_codec_quantize_f32, "quantize_f32_block32")
}

/// MLX-op reference implementation of [`quantize_f32_block32`] for bit-exact testing.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn quantize_f32_block32_reference(x: &MxArray) -> Result<(MxArray, MxArray)> {
    quantize_with(
        x,
        sys::mlx_state_codec_quantize_f32_reference,
        "quantize_f32_block32_reference",
    )
}

/// `(Int8 [..., D], BFloat16 [..., D/32])` -> `Float32 [..., D]`.
pub fn dequantize_f32_block32(codes: &MxArray, scales: &MxArray) -> Result<MxArray> {
    validate_dequantize_inputs(codes, scales, "dequantize_f32_block32")?;
    // SAFETY: both handles are live arrays; the result is an owned handle or
    // null on failure.
    let handle =
        unsafe { sys::mlx_state_codec_dequantize_f32(codes.as_raw_ptr(), scales.as_raw_ptr()) };
    MxArray::from_handle(handle, "dequantize_f32_block32")
}
