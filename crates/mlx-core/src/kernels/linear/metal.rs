//! Metal dense & quantized linear kernel wrappers.

use mlx_sys as sys;
use napi::bindgen_prelude::*;

use crate::array::{DType, MxArray};

#[inline]
pub(super) fn bf16_matmul_few(
    input: &MxArray,
    weight: &MxArray,
    out_features: i64,
    out_f32: bool,
) -> Result<Option<MxArray>> {
    if input.dtype()? != DType::BFloat16 || weight.dtype()? != DType::BFloat16 {
        return Ok(None);
    }
    let ndim = input.ndim()?;
    if ndim < 2 || weight.ndim()? != 2 {
        return Ok(None);
    }
    let k = input.shape_at(ndim - 1)?;
    let rows = if k > 0 { input.size()? as i64 / k } else { 0 };
    if !(1..=16).contains(&rows)
        || k < 64
        || k % 64 != 0
        || out_features < 1
        || weight.shape_at(0)? != out_features
        || weight.shape_at(1)? != k
    {
        return Ok(None);
    }
    crate::kernels::qwen4::metal::small_dense_bf16(input, weight, out_f32)
}

#[inline]
pub(super) fn bf16_gemm_few_pair(
    x: &MxArray,
    w0: &MxArray,
    w1: &MxArray,
    out_f32: bool,
) -> Result<Option<(MxArray, MxArray)>> {
    if x.dtype()? != DType::BFloat16
        || w0.dtype()? != DType::BFloat16
        || w1.dtype()? != DType::BFloat16
    {
        return Ok(None);
    }
    let ndim = x.ndim()?;
    if ndim < 2 || w0.ndim()? != 2 || w1.ndim()? != 2 {
        return Ok(None);
    }
    let k = x.shape_at(ndim - 1)?;
    let rows = if k > 0 { x.size()? as i64 / k } else { 0 };
    if !(1..=16).contains(&rows)
        || k < 64
        || k % 64 != 0
        || w0.shape_at(1)? != k
        || w1.shape_at(1)? != k
        || w0.shape_at(0)? < 1
        || w1.shape_at(0)? < 1
    {
        return Ok(None);
    }
    if out_f32 {
        crate::kernels::qwen4::metal::gdn_ab_proj_f32(x, w0, w1)
    } else {
        let Some(a) = crate::kernels::qwen4::metal::small_dense_bf16(x, w0, false)? else {
            return Ok(None);
        };
        let Some(b) = crate::kernels::qwen4::metal::small_dense_bf16(x, w1, false)? else {
            return Ok(None);
        };
        Ok(Some((a, b)))
    }
}

#[inline]
pub(super) fn affine_bf16_matmul_few(
    x: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
    group_size: i32,
    bits: i32,
) -> Result<Option<MxArray>> {
    let handle = unsafe {
        sys::mlx_quantized_matmul_affine_bf16(
            x.handle.0,
            weight.handle.0,
            scales.handle.0,
            biases.handle.0,
            group_size,
            bits,
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            handle,
            "quantized_matmul_affine_bf16",
        )?))
    }
}
