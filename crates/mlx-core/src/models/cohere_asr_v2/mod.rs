pub mod alignment;
pub mod audio;
pub mod config;
pub mod decoder;
pub mod encoder;
pub mod model;
pub mod weights;

pub use model::{
    CohereAsrV2Metadata, CohereAsrV2Model, CohereAsrV2Result, CohereAsrV2Task,
    CohereAsrV2TranscribeOptions, CohereAsrV2WordTimestamp,
};

#[cfg(any(test, feature = "test-hooks", feature = "e2e-tests"))]
pub use model::CohereAsrV2SyncHarness;

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn fused_add_scaled_bias_rmsnorm_for_test(
    x: &crate::array::MxArray,
    delta: &crate::array::MxArray,
    bias: Option<&crate::array::MxArray>,
    w: &crate::array::MxArray,
    eps: f32,
    res_scale: f32,
) -> napi::bindgen_prelude::Result<(crate::array::MxArray, crate::array::MxArray)> {
    let mut out_h: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let mut out_n: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        mlx_sys::mlx_fused_add_scaled_bias_rmsnorm(
            x.handle.0,
            delta.handle.0,
            bias.map(|b| b.handle.0).unwrap_or(std::ptr::null_mut()),
            w.handle.0,
            eps,
            res_scale,
            &mut out_h,
            &mut out_n,
        )
    };
    if !ok {
        return Err(napi::bindgen_prelude::Error::from_reason(
            "mlx_fused_add_scaled_bias_rmsnorm returned false",
        ));
    }
    Ok((
        crate::array::MxArray::from_handle(out_h, "test_fused_h")?,
        crate::array::MxArray::from_handle(out_n, "test_fused_n")?,
    ))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn stacked_gate_bias_for_test(
    stacked: &crate::array::MxArray,
    bias: Option<&crate::array::MxArray>,
    is_swiglu: bool,
) -> napi::bindgen_prelude::Result<crate::array::MxArray> {
    let ptr = unsafe {
        mlx_sys::mlx_stacked_gate_bias(
            stacked.handle.0,
            bias.map(|b| b.handle.0).unwrap_or(std::ptr::null_mut()),
            is_swiglu,
        )
    };
    crate::array::MxArray::from_handle(ptr, "test_stacked_gate_bias")
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn sdpa_d160_metal_for_test(
    q: &crate::array::MxArray,
    k: &crate::array::MxArray,
    v: &crate::array::MxArray,
    scale: f32,
    emit_btd_output: bool,
    force_non_nax: bool,
) -> napi::bindgen_prelude::Result<Option<crate::array::MxArray>> {
    let ptr = unsafe {
        mlx_sys::mlx_cohere_asr_sdpa_d160_metal(
            q.handle.0,
            k.handle.0,
            v.handle.0,
            scale,
            emit_btd_output,
            force_non_nax,
        )
    };
    if ptr.is_null() {
        return Ok(None);
    }
    Ok(Some(crate::array::MxArray::from_handle(
        ptr,
        "test_cohere_sdpa_d160",
    )?))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_metal_for_test(
    q: &crate::array::MxArray,
    k: &crate::array::MxArray,
    wq: &crate::array::MxArray,
    wk: &crate::array::MxArray,
    offsets: &crate::array::MxArray,
    eps: f32,
    base: f32,
    scale: f32,
    rope_dims: i32,
) -> napi::bindgen_prelude::Result<Option<(crate::array::MxArray, crate::array::MxArray)>> {
    let mut out_q: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let mut out_k: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        mlx_sys::mlx_cohere_asr_qk_norm_rope_metal(
            q.handle.0,
            k.handle.0,
            wq.handle.0,
            wk.handle.0,
            offsets.handle.0,
            eps,
            base,
            scale,
            rope_dims,
            &mut out_q,
            &mut out_k,
        )
    };
    if !ok || out_q.is_null() || out_k.is_null() {
        return Ok(None);
    }
    Ok(Some((
        crate::array::MxArray::from_handle(out_q, "test_cohere_qk_norm_rope_q")?,
        crate::array::MxArray::from_handle(out_k, "test_cohere_qk_norm_rope_k")?,
    )))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn glu_dwconv1d_bias_silu_metal_for_test(
    pw1_out: &crate::array::MxArray,
    pw1_bias: Option<&crate::array::MxArray>,
    dw_weight_kc: &crate::array::MxArray,
    dw_bias: &crate::array::MxArray,
) -> napi::bindgen_prelude::Result<Option<crate::array::MxArray>> {
    let ptr = unsafe {
        mlx_sys::mlx_cohere_asr_glu_dwconv1d_bias_silu_metal(
            pw1_out.handle.0,
            pw1_bias.map(|b| b.handle.0).unwrap_or(std::ptr::null_mut()),
            dw_weight_kc.handle.0,
            dw_bias.handle.0,
        )
    };
    if ptr.is_null() {
        return Ok(None);
    }
    Ok(Some(crate::array::MxArray::from_handle(
        ptr,
        "test_cohere_glu_dwconv1d",
    )?))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn dwconv1d_bias_silu_metal_for_test(
    x: &crate::array::MxArray,
    dw_weight_kc: &crate::array::MxArray,
    dw_bias: &crate::array::MxArray,
) -> napi::bindgen_prelude::Result<Option<crate::array::MxArray>> {
    let ptr = unsafe {
        mlx_sys::mlx_cohere_asr_dwconv1d_bias_silu_metal(
            x.handle.0,
            dw_weight_kc.handle.0,
            dw_bias.handle.0,
        )
    };
    if ptr.is_null() {
        return Ok(None);
    }
    Ok(Some(crate::array::MxArray::from_handle(
        ptr,
        "test_cohere_dwconv1d",
    )?))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn bias_silu_metal_for_test(
    x: &crate::array::MxArray,
    bias: &crate::array::MxArray,
) -> napi::bindgen_prelude::Result<Option<crate::array::MxArray>> {
    let ptr = unsafe { mlx_sys::mlx_cohere_asr_bias_silu_metal(x.handle.0, bias.handle.0) };
    if ptr.is_null() {
        return Ok(None);
    }
    Ok(Some(crate::array::MxArray::from_handle(
        ptr,
        "test_cohere_bias_silu",
    )?))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn bias_silu_nchw_flat_metal_for_test(
    x: &crate::array::MxArray,
    bias: &crate::array::MxArray,
) -> napi::bindgen_prelude::Result<Option<crate::array::MxArray>> {
    let ptr =
        unsafe { mlx_sys::mlx_cohere_asr_bias_silu_nchw_flat_metal(x.handle.0, bias.handle.0) };
    if ptr.is_null() {
        return Ok(None);
    }
    Ok(Some(crate::array::MxArray::from_handle(
        ptr,
        "test_cohere_bias_silu_nchw_flat",
    )?))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_kv_store_metal_for_test(
    q: &crate::array::MxArray,
    k: &crate::array::MxArray,
    v: &crate::array::MxArray,
    wq: &crate::array::MxArray,
    wk: &crate::array::MxArray,
    k_cache_in: &crate::array::MxArray,
    v_cache_in: &crate::array::MxArray,
    offsets: &crate::array::MxArray,
    cache_offset: i32,
    eps: f32,
    base: f32,
    scale: f32,
    rope_dims: i32,
) -> napi::bindgen_prelude::Result<
    Option<(
        crate::array::MxArray,
        crate::array::MxArray,
        crate::array::MxArray,
    )>,
> {
    let mut out_q: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let mut out_kc: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let mut out_vc: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        mlx_sys::mlx_cohere_asr_qk_norm_rope_kv_store_metal(
            q.handle.0,
            k.handle.0,
            v.handle.0,
            wq.handle.0,
            wk.handle.0,
            k_cache_in.handle.0,
            v_cache_in.handle.0,
            offsets.handle.0,
            cache_offset,
            eps,
            base,
            scale,
            rope_dims,
            &mut out_q,
            &mut out_kc,
            &mut out_vc,
        )
    };
    if !ok || out_q.is_null() || out_kc.is_null() || out_vc.is_null() {
        return Ok(None);
    }
    Ok(Some((
        crate::array::MxArray::from_handle(out_q, "test_cohere_qk_kv_q")?,
        crate::array::MxArray::from_handle(out_kc, "test_cohere_qk_kv_kc")?,
        crate::array::MxArray::from_handle(out_vc, "test_cohere_qk_kv_vc")?,
    )))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn head_rmsnorm_bhtd_metal_for_test(
    x: &crate::array::MxArray,
    w: &crate::array::MxArray,
    num_heads: i32,
    head_dim: i32,
    eps: f32,
) -> napi::bindgen_prelude::Result<Option<crate::array::MxArray>> {
    let ptr = unsafe {
        mlx_sys::mlx_cohere_asr_head_rmsnorm_bhtd_metal(
            x.handle.0, w.handle.0, num_heads, head_dim, eps,
        )
    };
    if ptr.is_null() {
        return Ok(None);
    }
    Ok(Some(crate::array::MxArray::from_handle(
        ptr,
        "test_cohere_head_rmsnorm_bhtd",
    )?))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn bf16_linear_m1_metal_for_test(
    x: &crate::array::MxArray,
    w_nk: &crate::array::MxArray,
) -> napi::bindgen_prelude::Result<Option<crate::array::MxArray>> {
    let ptr = unsafe { mlx_sys::mlx_cohere_asr_bf16_linear_m1_metal(x.handle.0, w_nk.handle.0) };
    if ptr.is_null() {
        return Ok(None);
    }
    Ok(Some(crate::array::MxArray::from_handle(
        ptr,
        "test_cohere_bf16_linear_m1",
    )?))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn bf16_add_rmsnorm_linear_m1_metal_for_test(
    h_in: &crate::array::MxArray,
    delta: &crate::array::MxArray,
    norm_w: &crate::array::MxArray,
    w_nk: &crate::array::MxArray,
    eps: f32,
) -> napi::bindgen_prelude::Result<Option<(crate::array::MxArray, crate::array::MxArray)>> {
    let mut out_h: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let mut out_y: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        mlx_sys::mlx_cohere_asr_bf16_add_rmsnorm_linear_m1_metal(
            h_in.handle.0,
            delta.handle.0,
            norm_w.handle.0,
            w_nk.handle.0,
            eps,
            &mut out_h,
            &mut out_y,
        )
    };
    if !ok || out_h.is_null() || out_y.is_null() {
        return Ok(None);
    }
    Ok(Some((
        crate::array::MxArray::from_handle(out_h, "test_cohere_add_rmsnorm_lin_h")?,
        crate::array::MxArray::from_handle(out_y, "test_cohere_add_rmsnorm_lin_y")?,
    )))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn bf16_embed_rmsnorm_linear_m1_metal_for_test(
    tok_id: &crate::array::MxArray,
    emb_w: &crate::array::MxArray,
    norm_w: &crate::array::MxArray,
    w_nk: &crate::array::MxArray,
    eps: f32,
) -> napi::bindgen_prelude::Result<Option<(crate::array::MxArray, crate::array::MxArray)>> {
    let mut out_h0: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let mut out_y: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        mlx_sys::mlx_cohere_asr_bf16_embed_rmsnorm_linear_m1_metal(
            tok_id.handle.0,
            emb_w.handle.0,
            norm_w.handle.0,
            w_nk.handle.0,
            eps,
            &mut out_h0,
            &mut out_y,
        )
    };
    if !ok || out_h0.is_null() || out_y.is_null() {
        return Ok(None);
    }
    Ok(Some((
        crate::array::MxArray::from_handle(out_h0, "test_cohere_embed_rmsnorm_lin_h0")?,
        crate::array::MxArray::from_handle(out_y, "test_cohere_embed_rmsnorm_lin_y")?,
    )))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn bf16_add_rmsnorm_gate_up_swiglu_m1_metal_for_test(
    h_in: &crate::array::MxArray,
    delta: &crate::array::MxArray,
    norm_w: &crate::array::MxArray,
    w_gate_up_nk: &crate::array::MxArray,
    eps: f32,
) -> napi::bindgen_prelude::Result<Option<(crate::array::MxArray, crate::array::MxArray)>> {
    let mut out_h: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let mut out_act: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        mlx_sys::mlx_cohere_asr_bf16_add_rmsnorm_gate_up_swiglu_m1_metal(
            h_in.handle.0,
            delta.handle.0,
            norm_w.handle.0,
            w_gate_up_nk.handle.0,
            eps,
            &mut out_h,
            &mut out_act,
        )
    };
    if !ok || out_h.is_null() || out_act.is_null() {
        return Ok(None);
    }
    Ok(Some((
        crate::array::MxArray::from_handle(out_h, "test_cohere_add_rmsnorm_gu_h")?,
        crate::array::MxArray::from_handle(out_act, "test_cohere_add_rmsnorm_gu_act")?,
    )))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn bf16_add_rmsnorm_lm_head_argmax_m1_metal_for_test(
    h_in: &crate::array::MxArray,
    delta: &crate::array::MxArray,
    norm_w: &crate::array::MxArray,
    emb_w: &crate::array::MxArray,
    eps: f32,
) -> napi::bindgen_prelude::Result<Option<crate::array::MxArray>> {
    let ptr = unsafe {
        mlx_sys::mlx_cohere_asr_bf16_add_rmsnorm_lm_head_argmax_m1_metal(
            h_in.handle.0,
            delta.handle.0,
            norm_w.handle.0,
            emb_w.handle.0,
            eps,
        )
    };
    if ptr.is_null() {
        return Ok(None);
    }
    Ok(Some(crate::array::MxArray::from_handle(
        ptr,
        "test_cohere_lm_head_argmax_m1",
    )?))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn argmax_2stage_metal_for_test(
    x: &crate::array::MxArray,
) -> napi::bindgen_prelude::Result<Option<crate::array::MxArray>> {
    let ptr = unsafe { mlx_sys::mlx_cohere_asr_argmax_2stage_metal(x.handle.0) };
    if ptr.is_null() {
        return Ok(None);
    }
    Ok(Some(crate::array::MxArray::from_handle(
        ptr,
        "test_cohere_argmax_2stage",
    )?))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn sdpa_m1_bf16_metal_for_test(
    q: &crate::array::MxArray,
    k: &crate::array::MxArray,
    v: &crate::array::MxArray,
    k_len: i32,
    scale: f32,
    q_norm_w_opt: Option<&crate::array::MxArray>,
    norm_eps: f32,
) -> napi::bindgen_prelude::Result<Option<crate::array::MxArray>> {
    let w_ptr = q_norm_w_opt
        .map(|a| a.handle.0)
        .unwrap_or(std::ptr::null_mut());
    let ptr = unsafe {
        mlx_sys::mlx_cohere_asr_sdpa_m1_bf16_metal(
            q.handle.0, k.handle.0, v.handle.0, k_len, scale, w_ptr, norm_eps,
        )
    };
    if ptr.is_null() {
        return Ok(None);
    }
    Ok(Some(crate::array::MxArray::from_handle(
        ptr,
        "test_cohere_sdpa_m1_bf16",
    )?))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn dither_preemph_pad_f32_metal_for_test(
    pcm: &crate::array::MxArray,
    pad: i32,
    dither: f32,
    preemph: f32,
) -> napi::bindgen_prelude::Result<Option<crate::array::MxArray>> {
    let ptr = unsafe {
        mlx_sys::mlx_cohere_asr_dither_preemph_pad_f32(pcm.handle.0, pad, dither, preemph)
    };
    if ptr.is_null() {
        return Ok(None);
    }
    Ok(Some(crate::array::MxArray::from_handle(
        ptr,
        "test_cohere_dither_preemph_pad_f32",
    )?))
}
