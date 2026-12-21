//! Metal attention & QK-Norm/RoPE kernel wrappers.

use mlx_sys as sys;
use napi::bindgen_prelude::*;

use crate::array::MxArray;

#[inline]
pub(super) fn sdpa_draft_masked(
    queries: &MxArray,
    keys: &MxArray,
    values: &MxArray,
    mask: Option<&MxArray>,
    scale: f32,
    tensor_attention_enabled: bool,
) -> Result<Option<MxArray>> {
    let mut tensor_op = std::ptr::null_mut();
    let status = unsafe {
        sys::mlx_dflash2_attention_with_policy(
            queries.as_raw_ptr(),
            keys.as_raw_ptr(),
            values.as_raw_ptr(),
            mask.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            scale,
            tensor_attention_enabled,
            &mut tensor_op,
        )
    };
    match status {
        1 => Ok(Some(MxArray::from_handle(
            tensor_op,
            "dflash2 tensor-op attention",
        )?)),
        0 => Ok(None),
        _ => Err(Error::from_reason(
            "dflash2 tensor-op attention failed after admission",
        )),
    }
}

#[inline]
pub(super) fn sdpa_draft_masked_batched(
    queries: &MxArray,
    keys: &[&MxArray],
    values: &[&MxArray],
    masks: &[Option<&MxArray>],
    scale: f32,
    tensor_attention_enabled: bool,
) -> Result<Option<MxArray>> {
    let n = keys.len();
    if n == 0 || n > 8 || values.len() != n || masks.len() != n || !tensor_attention_enabled {
        return Ok(None);
    }
    let mut k_ptrs = [std::ptr::null_mut(); 8];
    let mut v_ptrs = [std::ptr::null_mut(); 8];
    let mut m_ptrs = [std::ptr::null_mut(); 8];
    for i in 0..n {
        k_ptrs[i] = keys[i].as_raw_ptr();
        v_ptrs[i] = values[i].as_raw_ptr();
        m_ptrs[i] = masks[i].map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    }
    let mut out = std::ptr::null_mut();
    let status = unsafe {
        sys::mlx_dflash2_attention_batched_with_policy(
            queries.as_raw_ptr(),
            k_ptrs.as_ptr(),
            v_ptrs.as_ptr(),
            m_ptrs.as_ptr(),
            n as i32,
            scale,
            tensor_attention_enabled,
            &mut out,
        )
    };
    match status {
        1 => {
            let arr = MxArray::from_handle(out, "dflash2 batched tensor-op attention")?;
            let q_rows = arr.shape_at(1)?;
            let hq = arr.shape_at(2)?;
            Ok(Some(arr.reshape(&[n as i64, q_rows, hq * 128])?))
        }
        0 => Ok(None),
        _ => Err(Error::from_reason(
            "dflash2 batched tensor-op attention failed after admission",
        )),
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn qk_norm_rope_offsets(
    queries: &MxArray,
    keys: &MxArray,
    q_weight: &MxArray,
    k_weight: &MxArray,
    offsets: &MxArray,
    eps: f32,
    rope_base: f32,
    rope_scale: f32,
    rope_dims: i32,
) -> Result<Option<(MxArray, MxArray)>> {
    let mut out_q = std::ptr::null_mut();
    let mut out_k = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_qk_norm_rope(
            queries.as_raw_ptr(),
            keys.as_raw_ptr(),
            q_weight.as_raw_ptr(),
            k_weight.as_raw_ptr(),
            offsets.as_raw_ptr(),
            eps,
            rope_base,
            rope_scale,
            rope_dims,
            &mut out_q,
            &mut out_k,
        )
    };
    if !ok || out_q.is_null() || out_k.is_null() {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(out_q, "qk_norm_rope:q")?,
        MxArray::from_handle(out_k, "qk_norm_rope:k")?,
    )))
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn qk_norm_rope_offsets_ext(
    queries: &MxArray,
    keys: &MxArray,
    q_weight: &MxArray,
    k_weight: &MxArray,
    offsets: &MxArray,
    eps: f32,
    rope_base: f32,
    rope_scale: f32,
    rope_dims: i32,
    traditional: bool,
) -> Result<Option<(MxArray, MxArray)>> {
    let mut out_q = std::ptr::null_mut();
    let mut out_k = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_qk_norm_rope_ext(
            queries.as_raw_ptr(),
            keys.as_raw_ptr(),
            q_weight.as_raw_ptr(),
            k_weight.as_raw_ptr(),
            offsets.as_raw_ptr(),
            eps,
            rope_base,
            rope_scale,
            rope_dims,
            traditional,
            true,
            &mut out_q,
            &mut out_k,
        )
    };
    if !ok || out_q.is_null() || out_k.is_null() {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(out_q, "qk_norm_rope_ext:q")?,
        MxArray::from_handle(out_k, "qk_norm_rope_ext:k")?,
    )))
}
