//! CUDA dense & quantized linear kernel wrappers.

use std::ffi::CString;

use mlx_sys as sys;
use napi::bindgen_prelude::*;

use super::intern_kquant_mode;
use crate::array::{DType, MxArray};

#[inline]
pub(super) fn bf16_matmul_few(
    input: &MxArray,
    weight: &MxArray,
    out_features: i64,
) -> Result<Option<MxArray>> {
    if input.dtype()? != DType::BFloat16 || weight.dtype()? != DType::BFloat16 {
        return Ok(None);
    }
    let ndim = input.ndim()?;
    if ndim < 2 {
        return Ok(None);
    }
    let k = input.shape_at(ndim - 1)?;
    let rows = if k > 0 { input.size()? as i64 / k } else { 0 };
    if !(1..=32).contains(&rows) || k < 256 || k % 16 != 0 || out_features < 1 {
        return Ok(None);
    }
    let handle = unsafe { sys::mlx_bf16_gemm_few_cuda(input.as_raw_ptr(), weight.as_raw_ptr()) };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(handle, "bf16_gemm_few_cuda")?))
    }
}

#[inline]
pub(super) fn bf16_gemm_few_pair(
    x0: &MxArray,
    w0: &MxArray,
    x1: &MxArray,
    w1: &MxArray,
) -> Result<Option<(MxArray, MxArray)>> {
    if !crate::accelerator::cuda_ops_available() {
        return Ok(None);
    }
    if x0.dtype()? != DType::BFloat16
        || w0.dtype()? != DType::BFloat16
        || x1.dtype()? != DType::BFloat16
        || w1.dtype()? != DType::BFloat16
    {
        return Ok(None);
    }
    let nd0 = x0.ndim()?;
    let nd1 = x1.ndim()?;
    if nd0 < 2 || nd1 < 2 || w0.ndim()? != 2 || w1.ndim()? != 2 {
        return Ok(None);
    }
    let k = x0.shape_at(nd0 - 1)?;
    if k < 8 || k % 8 != 0 || x1.shape_at(nd1 - 1)? != k {
        return Ok(None);
    }
    let m0 = x0.size()? as i64 / k;
    let m1 = x1.size()? as i64 / k;
    if !(1..=32).contains(&m0) || m1 != m0 {
        return Ok(None);
    }
    let n0 = w0.shape_at(0)?;
    let n1 = w1.shape_at(0)?;
    if n0 < 1 || n1 != n0 || w0.shape_at(1)? != k || w1.shape_at(1)? != k {
        return Ok(None);
    }
    let mut out0 = std::ptr::null_mut();
    let mut out1 = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_bf16_gemm_few_pair_cuda(
            x0.as_raw_ptr(),
            w0.as_raw_ptr(),
            x1.as_raw_ptr(),
            w1.as_raw_ptr(),
            &mut out0,
            &mut out1,
        )
    };
    if !ok || out0.is_null() || out1.is_null() {
        unsafe {
            if !out0.is_null() {
                sys::mlx_array_delete(out0);
            }
            if !out1.is_null() {
                sys::mlx_array_delete(out1);
            }
        }
        return Ok(None);
    }
    let arr0 = match MxArray::from_handle(out0, "bf16_gemm_few_pair_cuda:0") {
        Ok(arr) => arr,
        Err(err) => {
            unsafe { sys::mlx_array_delete(out1) };
            return Err(err);
        }
    };
    let arr1 = MxArray::from_handle(out1, "bf16_gemm_few_pair_cuda:1")?;
    Ok(Some((arr0, arr1)))
}

#[inline]
pub(super) fn affine_q8_matmul_few(
    x: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: Option<&MxArray>,
) -> Result<Option<MxArray>> {
    let biases_ptr = biases.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let handle = unsafe {
        sys::mlx_affine_q8_few_cuda(
            x.as_raw_ptr(),
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases_ptr,
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(handle, "affine_q8_few_cuda")?))
    }
}

#[inline]
pub(super) fn affine_q8_g64_matmul_few(
    x: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: Option<&MxArray>,
) -> Result<Option<MxArray>> {
    let biases_ptr = biases.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let handle = unsafe {
        sys::mlx_affine_q8_g64_few_cuda(
            x.as_raw_ptr(),
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases_ptr,
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            handle,
            "affine_q8_g64_few_cuda",
        )?))
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn affine_q8_matmul_few_pair(
    x0: &MxArray,
    w0: &MxArray,
    s0: &MxArray,
    b0: Option<&MxArray>,
    x1: &MxArray,
    w1: &MxArray,
    s1: &MxArray,
    b1: Option<&MxArray>,
    group_size: i32,
) -> Result<Option<(MxArray, MxArray)>> {
    if group_size != 32 || b0.is_some() != b1.is_some() {
        return Ok(None);
    }
    let b0_ptr = b0.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let b1_ptr = b1.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out0 = std::ptr::null_mut();
    let mut out1 = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_affine_q8_few_pair_cuda(
            x0.as_raw_ptr(),
            w0.as_raw_ptr(),
            s0.as_raw_ptr(),
            b0_ptr,
            x1.as_raw_ptr(),
            w1.as_raw_ptr(),
            s1.as_raw_ptr(),
            b1_ptr,
            group_size,
            &mut out0,
            &mut out1,
        )
    };
    if !ok || out0.is_null() || out1.is_null() {
        unsafe {
            if !out0.is_null() {
                sys::mlx_array_delete(out0);
            }
            if !out1.is_null() {
                sys::mlx_array_delete(out1);
            }
        }
        return Ok(None);
    }
    let arr0 = match MxArray::from_handle(out0, "affine_q8_few_pair_cuda:0") {
        Ok(arr) => arr,
        Err(err) => {
            unsafe { sys::mlx_array_delete(out1) };
            return Err(err);
        }
    };
    let arr1 = MxArray::from_handle(out1, "affine_q8_few_pair_cuda:1")?;
    Ok(Some((arr0, arr1)))
}

#[inline]
pub(super) fn kquant_matmul_few(
    x: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
    mode: &str,
) -> Result<Option<MxArray>> {
    let handle = if let Some(mode_c) = intern_kquant_mode(mode) {
        unsafe {
            sys::mlx_kquant_few(
                x.as_raw_ptr(),
                weight.as_raw_ptr(),
                scales.as_raw_ptr(),
                biases.as_raw_ptr(),
                mode_c.as_ptr(),
            )
        }
    } else {
        let mode_c = CString::new(mode)
            .map_err(|e| Error::from_reason(format!("Invalid mode string: {e}")))?;
        unsafe {
            sys::mlx_kquant_few(
                x.as_raw_ptr(),
                weight.as_raw_ptr(),
                scales.as_raw_ptr(),
                biases.as_raw_ptr(),
                mode_c.as_ptr(),
            )
        }
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(handle, "kquant_few")?))
    }
}

#[inline]
pub(super) fn q6k_lm_head_greedy_argmax(
    x: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
) -> Result<Option<(MxArray, MxArray)>> {
    let mut out_ids = std::ptr::null_mut();
    let mut out_vals = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_kquant_q6k_lm_head_argmax_cuda(
            x.as_raw_ptr(),
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases.as_raw_ptr(),
            &mut out_ids,
            &mut out_vals,
        )
    };
    if !ok || out_ids.is_null() || out_vals.is_null() {
        unsafe {
            if !out_ids.is_null() {
                sys::mlx_array_delete(out_ids);
            }
            if !out_vals.is_null() {
                sys::mlx_array_delete(out_vals);
            }
        }
        return Ok(None);
    }
    let ids = match MxArray::from_handle(out_ids, "q6k_lm_head_argmax_cuda:ids") {
        Ok(arr) => arr,
        Err(err) => {
            unsafe { sys::mlx_array_delete(out_vals) };
            return Err(err);
        }
    };
    let vals = MxArray::from_handle(out_vals, "q6k_lm_head_argmax_cuda:vals")?;
    Ok(Some((ids, vals)))
}

#[inline]
pub(super) fn kquant_matmul_prefill(
    x: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
    mode: &str,
) -> Result<Option<MxArray>> {
    let handle = if let Some(mode_c) = intern_kquant_mode(mode) {
        unsafe {
            sys::mlx_kquant_prefill(
                x.as_raw_ptr(),
                weight.as_raw_ptr(),
                scales.as_raw_ptr(),
                biases.as_raw_ptr(),
                mode_c.as_ptr(),
            )
        }
    } else {
        let mode_c = CString::new(mode)
            .map_err(|e| Error::from_reason(format!("Invalid mode string: {e}")))?;
        unsafe {
            sys::mlx_kquant_prefill(
                x.as_raw_ptr(),
                weight.as_raw_ptr(),
                scales.as_raw_ptr(),
                biases.as_raw_ptr(),
                mode_c.as_ptr(),
            )
        }
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(handle, "kquant_prefill")?))
    }
}

#[inline]
pub(super) fn kquant_matmul_multi(
    x: &MxArray,
    rows: i64,
    projections: &[(&MxArray, &MxArray, &MxArray, &str)],
) -> Result<Option<Vec<MxArray>>> {
    if !(2..=4).contains(&projections.len()) {
        return Ok(None);
    }
    let count = projections.len();
    let mut weights = [std::ptr::null_mut(); 4];
    let mut scales = [std::ptr::null_mut(); 4];
    let mut biases = [std::ptr::null_mut(); 4];
    let mut mode_ptrs = [std::ptr::null(); 4];
    let mut owned_modes: Vec<CString> = Vec::new();
    for (i, &(w, sc, bi, mode)) in projections.iter().enumerate() {
        weights[i] = w.as_raw_ptr();
        scales[i] = sc.as_raw_ptr();
        biases[i] = bi.as_raw_ptr();
        if let Some(interned) = intern_kquant_mode(mode) {
            mode_ptrs[i] = interned.as_ptr();
        } else {
            let cs = CString::new(mode)
                .map_err(|e| Error::from_reason(format!("Invalid mode string: {e}")))?;
            owned_modes.push(cs);
            mode_ptrs[i] = owned_modes[owned_modes.len() - 1].as_ptr();
        }
    }
    let mut out_handles = [std::ptr::null_mut(); 4];
    let all_q4k_tiled = projections.iter().all(|p| p.3 == "q4k@t64");
    let few_max_rows = if all_q4k_tiled { 32 } else { 16 };
    let mut ok = if (1..=few_max_rows).contains(&rows) {
        unsafe {
            sys::mlx_kquant_few_multi(
                x.as_raw_ptr(),
                count as u32,
                weights.as_ptr(),
                scales.as_ptr(),
                biases.as_ptr(),
                mode_ptrs.as_ptr(),
                out_handles.as_mut_ptr(),
            )
        }
    } else {
        false
    };
    if !ok && rows >= 17 {
        out_handles = [std::ptr::null_mut(); 4];
        ok = unsafe {
            sys::mlx_kquant_prefill_multi(
                x.as_raw_ptr(),
                count as u32,
                weights.as_ptr(),
                scales.as_ptr(),
                biases.as_ptr(),
                mode_ptrs.as_ptr(),
                out_handles.as_mut_ptr(),
            )
        };
    }
    // Keep any dynamically allocated CStrings alive across the FFI call.
    drop(owned_modes);
    if !ok {
        return Ok(None);
    }
    let mut result = Vec::with_capacity(count);
    for handle in out_handles.iter().take(count) {
        if handle.is_null() {
            return Ok(None);
        }
        result.push(MxArray::from_handle(*handle, "kquant_multi")?);
    }
    Ok(Some(result))
}

#[inline]
pub(super) fn affine_q4_g64_matmul_few(
    x: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
) -> Result<Option<MxArray>> {
    let handle = unsafe {
        sys::mlx_affine_q4_g64_few_cuda(
            x.as_raw_ptr(),
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases.as_raw_ptr(),
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(handle, "affine_q4_g64_few")?))
    }
}

#[inline]
pub(super) fn dequant_q8_bf16_cuda(
    w: &MxArray,
    scales: &MxArray,
    biases: Option<&MxArray>,
) -> Result<Option<MxArray>> {
    let biases_ptr = biases.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let handle = unsafe {
        sys::mlx_qwen4_dequant_q8_bf16_cuda(w.as_raw_ptr(), scales.as_raw_ptr(), biases_ptr)
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            handle,
            "qwen4_dequant_q8_bf16_cuda",
        )?))
    }
}

#[inline]
pub(super) fn q8_prefill_cuda(
    x: &MxArray,
    w: &MxArray,
    scales: &MxArray,
    biases: Option<&MxArray>,
    gs_shift: i32,
    general_bias: bool,
) -> Result<Option<MxArray>> {
    let biases_ptr = biases.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let handle = unsafe {
        sys::mlx_qwen4_q8_prefill_cuda(
            x.as_raw_ptr(),
            w.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases_ptr,
            gs_shift,
            general_bias,
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(handle, "qwen4_q8_prefill_cuda")?))
    }
}

#[inline]
pub(super) fn mxfp8_few(x: &MxArray, w: &MxArray, scales: &MxArray) -> Result<Option<MxArray>> {
    let handle =
        unsafe { sys::mlx_mxfp8_few_cuda(x.as_raw_ptr(), w.as_raw_ptr(), scales.as_raw_ptr()) };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(handle, "mxfp8_few_cuda")?))
    }
}

#[inline]
pub(super) fn mxfp8_prefill(
    x: &MxArray,
    w: &MxArray,
    scales: &MxArray,
    swizzled_scales: Option<&MxArray>,
    mode: super::Mxfp8PrefillMode,
) -> Result<Option<MxArray>> {
    let sw_ptr = swizzled_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let handle = unsafe {
        sys::mlx_mxfp8_prefill_cuda(
            x.as_raw_ptr(),
            w.as_raw_ptr(),
            scales.as_raw_ptr(),
            sw_ptr,
            mode as i32,
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(handle, "mxfp8_prefill_cuda")?))
    }
}
