//! Safe Rust FFI wrappers for Hy4-flash (`hy_v4_flash`) CUDA kernels.
//!
//! Targets RTX Spark (Windows ARM64 `sm_121a`, CUDA 13.4+) and DGX Spark
//! (Linux aarch64 `sm_121a`, CUDA 13.0+). Every function returns `Ok(None)`
//! off CUDA or when a shape/dtype declines the fast path.

use mlx_sys as sys;
use napi::bindgen_prelude::*;

use crate::accelerator::{ActiveBackend, active_backend};
use crate::array::MxArray;

#[inline]
pub fn available() -> bool {
    active_backend() == ActiveBackend::CudaGpu
}

/// NVFP4 prefill mode selector (`MLX_HY4_NVFP4_PREFILL_MODE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Nvfp4PrefillMode {
    Auto = 0,
    Bf16Tc = 1,
    CublasFp4 = 2,
}

/// Weight format selector for Hy4 LM head kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum LmHeadWeightMode {
    Nvfp4 = 0,
    SymQ8 = 1,
    Bf16 = 2,
    Mxfp8 = 3,
}

/// Weight format selector for Hy4 MoE kernels (`NVFP4` trunk, `SymQ8` MTP).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum MoeWeightMode {
    Nvfp4 = 0,
    SymQ8 = 1,
}

/// Weight format selector for Hy4 HC `*_fn` matrices.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum HcFnMode {
    Nvfp4 = 0,
    SymQ8 = 1,
    F32 = 2,
    Bf16 = 3,
}

/// Precompile hot NVFP4 dense, SwiGLU, and LM-head CUDA kernels in parallel.
#[inline]
pub fn nvfp4_precompile_hot() {
    if available() {
        unsafe { sys::mlx_hy4_nvfp4_cuda_precompile_hot() };
    }
}

/// Pre-swizzle 2D `uint8 [N, K/16]` NVFP4 scales into 128×4 cuBLASLt tiled layout.
#[inline]
pub fn nvfp4_swizzle_scales(scales: &MxArray) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let h = unsafe { sys::mlx_hy4_nvfp4_swizzle_scales_cuda(scales.as_raw_ptr()) };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            h,
            "hy4_nvfp4_swizzle_scales_cuda",
        )?))
    }
}

/// Dense NVFP4 small-M matmul (`M in 1..=32`, `K % 64 == 0`, BF16 -> BF16).
/// Honors `mode` (`Nvfp4PrefillMode::Bf16Tc` disables Blackwell FP4 activation quantization and
/// runs exact BF16-activation TC MMA).
#[inline]
pub fn nvfp4_few(
    x: &MxArray,
    w: &MxArray,
    scales: &MxArray,
    mode: Nvfp4PrefillMode,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let h = unsafe {
        sys::mlx_hy4_nvfp4_few_cuda(
            x.as_raw_ptr(),
            w.as_raw_ptr(),
            scales.as_raw_ptr(),
            mode as i32,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(h, "hy4_nvfp4_few_cuda")?))
    }
}

/// Dense NVFP4 small-M matmul (`M in 1..=32`, `K % 64 == 0`, BF16 -> BF16) with optional
/// fused FP32 scalar `outer_scale` (`[1]`) or segmented `(seg_scales: f32 [S], seg_ends: i32 [S])`
/// (`S in 1..=16`) applied in FP32 epilogue before BF16 conversion.
/// Honors `mode` (`Nvfp4PrefillMode::Bf16Tc` disables Blackwell FP4 activation quantization and
/// runs exact BF16-activation TC MMA).
#[inline]
pub fn nvfp4_few_scaled(
    x: &MxArray,
    w: &MxArray,
    scales: &MxArray,
    outer_scale: Option<&MxArray>,
    seg_scales_and_ends: Option<(&MxArray, &MxArray)>,
    mode: Nvfp4PrefillMode,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let os_ptr = outer_scale.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let (ss_ptr, se_ptr) = match seg_scales_and_ends {
        Some((ss, se)) => (ss.as_raw_ptr(), se.as_raw_ptr()),
        None => (std::ptr::null_mut(), std::ptr::null_mut()),
    };
    let h = unsafe {
        sys::mlx_hy4_nvfp4_few_scaled_cuda(
            x.as_raw_ptr(),
            w.as_raw_ptr(),
            scales.as_raw_ptr(),
            os_ptr,
            ss_ptr,
            se_ptr,
            mode as i32,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(h, "hy4_nvfp4_few_scaled_cuda")?))
    }
}

/// Dense NVFP4 prefill matmul (`CublasQQMM` FP4×FP4 or exact BF16 TC MMA).
#[inline]
pub fn nvfp4_prefill(
    x: &MxArray,
    w: &MxArray,
    scales: &MxArray,
    swizzled_scales: Option<&MxArray>,
    mode: Nvfp4PrefillMode,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let sw_ptr = swizzled_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let h = unsafe {
        sys::mlx_hy4_nvfp4_prefill_cuda(
            x.as_raw_ptr(),
            w.as_raw_ptr(),
            scales.as_raw_ptr(),
            sw_ptr,
            mode as i32,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(h, "hy4_nvfp4_prefill_cuda")?))
    }
}

/// Dense NVFP4 prefill matmul (`CublasQQMM` FP4×FP4 or exact BF16 TC MMA) with optional
/// fused FP32 scalar `outer_scale` (`[1]`) or segmented `(seg_scales: f32 [S], seg_ends: i32 [S])`
/// (`S in 1..=16`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn nvfp4_prefill_scaled(
    x: &MxArray,
    w: &MxArray,
    scales: &MxArray,
    swizzled_scales: Option<&MxArray>,
    outer_scale: Option<&MxArray>,
    seg_scales_and_ends: Option<(&MxArray, &MxArray)>,
    mode: Nvfp4PrefillMode,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let sw_ptr = swizzled_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let os_ptr = outer_scale.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let (ss_ptr, se_ptr) = match seg_scales_and_ends {
        Some((ss, se)) => (ss.as_raw_ptr(), se.as_raw_ptr()),
        None => (std::ptr::null_mut(), std::ptr::null_mut()),
    };
    let h = unsafe {
        sys::mlx_hy4_nvfp4_prefill_scaled_cuda(
            x.as_raw_ptr(),
            w.as_raw_ptr(),
            scales.as_raw_ptr(),
            sw_ptr,
            os_ptr,
            ss_ptr,
            se_ptr,
            mode as i32,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            h,
            "hy4_nvfp4_prefill_scaled_cuda",
        )?))
    }
}

/// Fused dense NVFP4 stacked `gate_up` SwiGLU (`gu_w: [2*N, K/8] u32`, `gu_s: [2*N, K/16] u8`,
/// optional `outer_scales: f32 [2]` = `[s_gate, s_up]`) -> `[..., N]` BF16 for all `M >= 1`.
/// Honors `mode` (`Nvfp4PrefillMode::Bf16Tc` disables Blackwell FP4 activation quantization and
/// runs exact BF16-activation TC MMA).
#[inline]
pub fn nvfp4_matmul_swiglu_stacked(
    x: &MxArray,
    gu_w: &MxArray,
    gu_s: &MxArray,
    outer_scales: Option<&MxArray>,
    mode: Nvfp4PrefillMode,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let os_ptr = outer_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let h = unsafe {
        sys::mlx_hy4_nvfp4_matmul_swiglu_stacked_cuda(
            x.as_raw_ptr(),
            gu_w.as_raw_ptr(),
            gu_s.as_raw_ptr(),
            os_ptr,
            mode as i32,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            h,
            "hy4_nvfp4_matmul_swiglu_stacked_cuda",
        )?))
    }
}

/// Fused LM head returning `f32 [M, V]` logits.
#[inline]
pub fn lm_head_logits(
    x: &MxArray,
    w: &MxArray,
    scales: Option<&MxArray>,
    weight_mode: LmHeadWeightMode,
) -> Result<Option<MxArray>> {
    lm_head_logits_scaled(x, w, scales, None, 0.0, weight_mode)
}

/// Fused LM head returning `f32 [M, V]` logits with optional FP32 `outer_scale` (`[1]`)
/// and optional `softcap > 0.0` (`softcap * tanh(v / softcap)`).
#[inline]
pub fn lm_head_logits_scaled(
    x: &MxArray,
    w: &MxArray,
    scales: Option<&MxArray>,
    outer_scale: Option<&MxArray>,
    softcap: f32,
    weight_mode: LmHeadWeightMode,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let s_ptr = scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let os_ptr = outer_scale.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_a: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_b: *mut sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_hy4_lm_head_scaled_cuda(
            x.as_raw_ptr(),
            w.as_raw_ptr(),
            s_ptr,
            os_ptr,
            softcap,
            weight_mode as i32,
            0,
            &mut out_a,
            &mut out_b,
        )
    };
    if !ok || out_a.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            out_a,
            "hy4_lm_head_logits_cuda",
        )?))
    }
}

/// 2-stage zero-DRAM GreedyArgmax LM head returning `(argmax_ids: i32 [M], max_vals: f32 [M])`.
#[allow(dead_code)]
#[inline]
pub fn lm_head_greedy_argmax(
    x: &MxArray,
    w: &MxArray,
    scales: Option<&MxArray>,
    weight_mode: LmHeadWeightMode,
) -> Result<Option<(MxArray, MxArray)>> {
    lm_head_greedy_argmax_scaled(x, w, scales, None, 0.0, weight_mode)
}

/// 2-stage zero-DRAM GreedyArgmax LM head with optional FP32 `outer_scale` (`[1]`)
/// and optional `softcap > 0.0`.
#[allow(dead_code)]
#[inline]
pub fn lm_head_greedy_argmax_scaled(
    x: &MxArray,
    w: &MxArray,
    scales: Option<&MxArray>,
    outer_scale: Option<&MxArray>,
    softcap: f32,
    weight_mode: LmHeadWeightMode,
) -> Result<Option<(MxArray, MxArray)>> {
    if !available() {
        return Ok(None);
    }
    let s_ptr = scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let os_ptr = outer_scale.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_idx: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_val: *mut sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_hy4_lm_head_scaled_cuda(
            x.as_raw_ptr(),
            w.as_raw_ptr(),
            s_ptr,
            os_ptr,
            softcap,
            weight_mode as i32,
            1,
            &mut out_idx,
            &mut out_val,
        )
    };
    if !ok || out_idx.is_null() || out_val.is_null() {
        Ok(None)
    } else {
        Ok(Some((
            MxArray::from_handle(out_idx, "hy4_lm_head_argmax_idx")?,
            MxArray::from_handle(out_val, "hy4_lm_head_argmax_val")?,
        )))
    }
}

/// 2-stage zero-DRAM BF16-rounded GreedyArgmax LM head (`out_mode = 2`) returning
/// `(argmax_ids: i32 [M], max_vals: f32 [M])`. Rounds each candidate logit to BF16
/// before ranking so ties break bit-identically to materialized BF16 logits + `argmax`.
#[allow(dead_code)]
#[inline]
pub fn lm_head_greedy_argmax_bf16(
    x: &MxArray,
    w: &MxArray,
    scales: Option<&MxArray>,
    weight_mode: LmHeadWeightMode,
) -> Result<Option<(MxArray, MxArray)>> {
    lm_head_greedy_argmax_bf16_scaled(x, w, scales, None, 0.0, weight_mode)
}

/// 2-stage zero-DRAM BF16-rounded GreedyArgmax LM head (`out_mode = 2`) with optional
/// FP32 `outer_scale` (`[1]`) and optional `softcap > 0.0`.
#[allow(dead_code)]
#[inline]
pub fn lm_head_greedy_argmax_bf16_scaled(
    x: &MxArray,
    w: &MxArray,
    scales: Option<&MxArray>,
    outer_scale: Option<&MxArray>,
    softcap: f32,
    weight_mode: LmHeadWeightMode,
) -> Result<Option<(MxArray, MxArray)>> {
    if !available() {
        return Ok(None);
    }
    let s_ptr = scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let os_ptr = outer_scale.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_idx: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_val: *mut sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_hy4_lm_head_scaled_cuda(
            x.as_raw_ptr(),
            w.as_raw_ptr(),
            s_ptr,
            os_ptr,
            softcap,
            weight_mode as i32,
            2,
            &mut out_idx,
            &mut out_val,
        )
    };
    if !ok || out_idx.is_null() || out_val.is_null() {
        Ok(None)
    } else {
        Ok(Some((
            MxArray::from_handle(out_idx, "hy4_lm_head_argmax_bf16_idx")?,
            MxArray::from_handle(out_val, "hy4_lm_head_argmax_bf16_val")?,
        )))
    }
}

/// Grouped SymQ8 matmul for MLA `attn_k_b` (`[H, 512, 192]`) and `attn_v_b`
/// (`[H, 256, 512]` with optional fused `* sigmoid(gate)`).
#[inline]
pub fn grouped_q8(
    x: &MxArray,
    w: &MxArray,
    scales: &MxArray,
    gate: Option<&MxArray>,
    n_heads: i32,
    in_dim: i32,
    out_dim: i32,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let g_ptr = gate.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let h = unsafe {
        sys::mlx_hy4_grouped_q8_cuda(
            x.as_raw_ptr(),
            w.as_raw_ptr(),
            scales.as_raw_ptr(),
            g_ptr,
            n_heads,
            in_dim,
            out_dim,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(h, "hy4_grouped_q8_cuda")?))
    }
}

/// Hy4 MoE sigmoid + optional bias top-K router (ties -> lowest ID, ascending expert order).
#[inline]
pub fn moe_router_topk(
    x: &MxArray,
    router_w: &MxArray,
    exp_probs_b: Option<&MxArray>,
    top_k: i32,
    route_scale: f32,
    norm_topk: bool,
) -> Result<Option<(MxArray, MxArray)>> {
    if !available() {
        return Ok(None);
    }
    let b_ptr = exp_probs_b.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_ids: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_weights: *mut sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_hy4_moe_router_topk_cuda(
            x.as_raw_ptr(),
            router_w.as_raw_ptr(),
            b_ptr,
            top_k,
            route_scale,
            norm_topk,
            &mut out_ids,
            &mut out_weights,
        )
    };
    if !ok || out_ids.is_null() || out_weights.is_null() {
        Ok(None)
    } else {
        Ok(Some((
            MxArray::from_handle(out_ids, "hy4_moe_router_ids")?,
            MxArray::from_handle(out_weights, "hy4_moe_router_weights")?,
        )))
    }
}

/// Hy4 MoE decode/verify (`M in 1..=16`, NVFP4 or SymQ8, asymmetric clamped SwiGLU).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn moe_routed_few(
    z: &MxArray,
    topk_ids: &MxArray,
    topk_weights: &MxArray,
    gate_w: &MxArray,
    gate_s: &MxArray,
    up_w: &MxArray,
    up_s: &MxArray,
    down_w: &MxArray,
    down_s: &MxArray,
    mode: MoeWeightMode,
    swiglu_limit: f32,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let h = unsafe {
        sys::mlx_hy4_moe_routed_few_cuda(
            z.as_raw_ptr(),
            topk_ids.as_raw_ptr(),
            topk_weights.as_raw_ptr(),
            gate_w.as_raw_ptr(),
            gate_s.as_raw_ptr(),
            up_w.as_raw_ptr(),
            up_s.as_raw_ptr(),
            down_w.as_raw_ptr(),
            down_s.as_raw_ptr(),
            mode as i32,
            swiglu_limit,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(h, "hy4_moe_routed_few_cuda")?))
    }
}

/// Hy4 MoE prefill (`M >= 1`, Zipfian `BM=64` hot / `BM=32` cold, NVFP4 or SymQ8).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn moe_routed_prefill(
    z: &MxArray,
    topk_ids: &MxArray,
    topk_weights: &MxArray,
    gate_w: &MxArray,
    gate_s: &MxArray,
    up_w: &MxArray,
    up_s: &MxArray,
    down_w: &MxArray,
    down_s: &MxArray,
    mode: MoeWeightMode,
    swiglu_limit: f32,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let h = unsafe {
        sys::mlx_hy4_moe_routed_prefill_cuda(
            z.as_raw_ptr(),
            topk_ids.as_raw_ptr(),
            topk_weights.as_raw_ptr(),
            gate_w.as_raw_ptr(),
            gate_s.as_raw_ptr(),
            up_w.as_raw_ptr(),
            up_s.as_raw_ptr(),
            down_w.as_raw_ptr(),
            down_s.as_raw_ptr(),
            mode as i32,
            swiglu_limit,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            h,
            "hy4_moe_routed_prefill_cuda",
        )?))
    }
}

/// Fused 4-stream HC pre-gate + mix + optional RMSNorm -> `(h_normed: bf16 [M, D], post: f32 [M, HC])`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn hc_pre_norm(
    x: &MxArray,
    w_fn: &MxArray,
    s_fn: Option<&MxArray>,
    scale: &MxArray,
    base: &MxArray,
    norm_w: Option<&MxArray>,
    fn_mode: HcFnMode,
    norm_eps: f32,
    hc_eps: f32,
    hc_mag: f32,
) -> Result<Option<(MxArray, MxArray)>> {
    if !available() {
        return Ok(None);
    }
    let s_ptr = s_fn.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let nw_ptr = norm_w.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_h: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_post: *mut sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_hy4_hc_pre_cuda(
            x.as_raw_ptr(),
            w_fn.as_raw_ptr(),
            s_ptr,
            scale.as_raw_ptr(),
            base.as_raw_ptr(),
            nw_ptr,
            fn_mode as i32,
            norm_eps,
            hc_eps,
            hc_mag,
            false,
            &mut out_h,
            &mut out_post,
        )
    };
    if !ok || out_h.is_null() || out_post.is_null() {
        Ok(None)
    } else {
        Ok(Some((
            MxArray::from_handle(out_h, "hy4_hc_pre_h")?,
            MxArray::from_handle(out_post, "hy4_hc_pre_post")?,
        )))
    }
}

/// Fused 4-stream output HC head + `output_norm` -> `bf16 [M, D]`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn hc_head_norm(
    x: &MxArray,
    w_fn: &MxArray,
    s_fn: Option<&MxArray>,
    scale: &MxArray,
    base: &MxArray,
    output_norm: &MxArray,
    fn_mode: HcFnMode,
    norm_eps: f32,
    hc_eps: f32,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let s_ptr = s_fn.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let h = unsafe {
        sys::mlx_hy4_hc_head_cuda(
            x.as_raw_ptr(),
            w_fn.as_raw_ptr(),
            s_ptr,
            scale.as_raw_ptr(),
            base.as_raw_ptr(),
            output_norm.as_raw_ptr(),
            fn_mode as i32,
            norm_eps,
            hc_eps,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(h, "hy4_hc_head_cuda")?))
    }
}

/// Fused post-norm + 4-stream HC identity scatter (`X + post * rms_norm(y, post_norm_w)`).
#[inline]
pub fn hc_post_norm(
    x: &MxArray,
    y: &MxArray,
    post: &MxArray,
    post_norm_w: Option<&MxArray>,
    norm_eps: f32,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let nw_ptr = post_norm_w.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let h = unsafe {
        sys::mlx_hy4_hc_post_cuda(
            x.as_raw_ptr(),
            y.as_raw_ptr(),
            post.as_raw_ptr(),
            nw_ptr,
            norm_eps,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(h, "hy4_hc_post_cuda")?))
    }
}

/// Fused 4-stream HC post-norm + residual scatter + next HC pre-gate + mix + optional RMSNorm
/// -> `(x_next: bf16 [M, HC, D], h_out: bf16 [M, D], next_post: f32 [M, HC])`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn hc_post_pre_norm(
    x: &MxArray,
    y: &MxArray,
    prev_post: &MxArray,
    prev_post_norm_w: Option<&MxArray>,
    w_fn: &MxArray,
    s_fn: Option<&MxArray>,
    scale: &MxArray,
    base: &MxArray,
    next_norm_w: Option<&MxArray>,
    fn_mode: HcFnMode,
    norm_eps: f32,
    hc_eps: f32,
    hc_mag: f32,
) -> Result<Option<(MxArray, MxArray, MxArray)>> {
    if !available() {
        return Ok(None);
    }
    let pnw_ptr = prev_post_norm_w.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let s_ptr = s_fn.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let nnw_ptr = next_norm_w.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_x: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_h: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_post: *mut sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_hy4_hc_post_pre_cuda(
            x.as_raw_ptr(),
            y.as_raw_ptr(),
            prev_post.as_raw_ptr(),
            pnw_ptr,
            w_fn.as_raw_ptr(),
            s_ptr,
            scale.as_raw_ptr(),
            base.as_raw_ptr(),
            nnw_ptr,
            fn_mode as i32,
            norm_eps,
            hc_eps,
            hc_mag,
            &mut out_x,
            &mut out_h,
            &mut out_post,
        )
    };
    if !ok || out_x.is_null() || out_h.is_null() || out_post.is_null() {
        Ok(None)
    } else {
        Ok(Some((
            MxArray::from_handle(out_x, "hy4_hc_post_pre_x")?,
            MxArray::from_handle(out_h, "hy4_hc_post_pre_h")?,
            MxArray::from_handle(out_post, "hy4_hc_post_pre_post")?,
        )))
    }
}

/// Engram per-column lookup RMSNorm (`kEngramEps`) -> flattened `bf16 [M, n_cols * e_hd]`.
#[inline]
pub fn engram_lookup_norm(raw_rows: &MxArray, lookup_norm: &MxArray) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let h = unsafe {
        sys::mlx_hy4_engram_lookup_norm_cuda(raw_rows.as_raw_ptr(), lookup_norm.as_raw_ptr())
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            h,
            "hy4_engram_lookup_norm_cuda",
        )?))
    }
}

/// Fused Engram stream dot + `sign_{+0}` gate + `pre_gamma` + `hc_scale` + `keep_mask` residual add.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn engram_gate_add(
    x: &MxArray,
    kv: &MxArray,
    kv_b: &MxArray,
    gate_w: &MxArray,
    pre_gamma: &MxArray,
    hc_scale: &MxArray,
    keep_mask: Option<&MxArray>,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let km_ptr = keep_mask.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let h = unsafe {
        sys::mlx_hy4_engram_gate_add_cuda(
            x.as_raw_ptr(),
            kv.as_raw_ptr(),
            kv_b.as_raw_ptr(),
            gate_w.as_raw_ptr(),
            pre_gamma.as_raw_ptr(),
            hc_scale.as_raw_ptr(),
            km_ptr,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(h, "hy4_engram_gate_add_cuda")?))
    }
}

/// Fused MTP `[rms_norm(emb, enorm) | rms_norm(hidden, hnorm)]` -> `bf16 [M, 2*D]`.
#[inline]
pub fn mtp_eh_norm_concat(
    emb: &MxArray,
    hidden: &MxArray,
    enorm: &MxArray,
    hnorm: &MxArray,
    norm_eps: f32,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let h = unsafe {
        sys::mlx_hy4_mtp_eh_norm_concat_cuda(
            emb.as_raw_ptr(),
            hidden.as_raw_ptr(),
            enorm.as_raw_ptr(),
            hnorm.as_raw_ptr(),
            norm_eps,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            h,
            "hy4_mtp_eh_norm_concat_cuda",
        )?))
    }
}

/// GPU-native ring / slab write (`f16`/`f32`/`bf16`, `ring_cap > 0` = circular, `<= 0` = linear).
/// Preserves copy-on-write when `buf` has other live references (`is_donatable`).
#[inline]
pub fn ring_write(
    buf: &MxArray,
    rows: &MxArray,
    start_pos: i64,
    ring_cap: i32,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let h = unsafe {
        sys::mlx_hy4_ring_write_cuda(
            buf.as_raw_ptr(),
            rows.as_raw_ptr(),
            start_pos,
            ring_cap,
            false,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(h, "hy4_ring_write_cuda")?))
    }
}

/// GPU-native aliased in-place ring / slab write (`f16`/`f32`/`bf16`, `ring_cap > 0` = circular, `<= 0` = linear).
/// Caller MUST guarantee that no lazy reader depends on overwritten rows of `buf`.
#[inline]
pub fn ring_write_in_place(
    buf: &MxArray,
    rows: &MxArray,
    start_pos: i64,
    ring_cap: i32,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let h = unsafe {
        sys::mlx_hy4_ring_write_cuda(
            buf.as_raw_ptr(),
            rows.as_raw_ptr(),
            start_pos,
            ring_cap,
            true,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            h,
            "hy4_ring_write_in_place_cuda",
        )?))
    }
}

/// Fused MLA `q_a_norm` (optional) + `kv_a_norm` + NORM-RoPE (`rope_start`) + in-place `f16` KV store (`slot_start`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn mla_prep_kv_store(
    q_a: Option<&MxArray>,
    kv_a: &MxArray,
    q_a_norm: Option<&MxArray>,
    kv_a_norm: &MxArray,
    inv_freq: &MxArray,
    kv_buf: &MxArray,
    slot_start: i64,
    rope_start: i64,
    ring_cap: i32,
    norm_eps: f32,
) -> Result<Option<(Option<MxArray>, MxArray)>> {
    if !available() {
        return Ok(None);
    }
    let qa_ptr = q_a.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let qn_ptr = q_a_norm.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_qr: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_kv: *mut sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_hy4_mla_prep_kv_store_cuda(
            qa_ptr,
            kv_a.as_raw_ptr(),
            qn_ptr,
            kv_a_norm.as_raw_ptr(),
            inv_freq.as_raw_ptr(),
            kv_buf.as_raw_ptr(),
            slot_start,
            rope_start,
            ring_cap,
            norm_eps,
            &mut out_qr,
            &mut out_kv,
        )
    };
    if !ok || out_kv.is_null() {
        Ok(None)
    } else {
        let qr = if out_qr.is_null() {
            None
        } else {
            Some(MxArray::from_handle(out_qr, "hy4_mla_prep_qr")?)
        };
        let kv = MxArray::from_handle(out_kv, "hy4_mla_prep_kv_buf")?;
        Ok(Some((qr, kv)))
    }
}

/// Fused MLA `q_a_norm` (optional) + `kv_a_norm` + NORM-RoPE (`rope_pos: i64 [M]`) + in-place
/// paged split-plane `f16` KV store (`k_pool`, `v_pool`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn mla_prep_kv_store_paged(
    q_a: Option<&MxArray>,
    kv_a: &MxArray,
    q_a_norm: Option<&MxArray>,
    kv_a_norm: &MxArray,
    inv_freq: &MxArray,
    k_pool: &MxArray,
    v_pool: &MxArray,
    slot_mapping: &MxArray,
    rope_pos: &MxArray,
    norm_eps: f32,
) -> Result<Option<(Option<MxArray>, MxArray, MxArray)>> {
    if !available() || q_a.is_some() != q_a_norm.is_some() {
        return Ok(None);
    }
    let qa_ptr = q_a.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let qn_ptr = q_a_norm.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_qr: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_k: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_v: *mut sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_hy4_mla_prep_kv_store_paged_cuda(
            qa_ptr,
            kv_a.as_raw_ptr(),
            qn_ptr,
            kv_a_norm.as_raw_ptr(),
            inv_freq.as_raw_ptr(),
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            slot_mapping.as_raw_ptr(),
            rope_pos.as_raw_ptr(),
            norm_eps,
            &mut out_qr,
            &mut out_k,
            &mut out_v,
        )
    };
    if !ok || out_k.is_null() || out_v.is_null() || (q_a.is_some() && out_qr.is_null()) {
        Ok(None)
    } else {
        let qr = if out_qr.is_null() {
            None
        } else {
            Some(MxArray::from_handle(out_qr, "hy4_mla_prep_paged_qr")?)
        };
        let k = MxArray::from_handle(out_k, "hy4_mla_prep_paged_k_pool")?;
        let v = MxArray::from_handle(out_v, "hy4_mla_prep_paged_v_pool")?;
        Ok(Some((qr, k, v)))
    }
}

/// Fused NORM-RoPE on `q_raw[..., nope_dim:]` + concat `[q_abs | q_pe]` -> `bf16 [M, H, kv_lora + rope]`.
#[inline]
pub fn rope_norm_q(
    q_abs: &MxArray,
    q_raw: &MxArray,
    inv_freq: &MxArray,
    rope_start: i64,
    nope_dim: i32,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let h = unsafe {
        sys::mlx_hy4_rope_norm_q_cuda(
            q_abs.as_raw_ptr(),
            q_raw.as_raw_ptr(),
            inv_freq.as_raw_ptr(),
            rope_start,
            nope_dim,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(h, "hy4_rope_norm_q_cuda")?))
    }
}

/// Fused NORM-RoPE on `q_raw[..., nope_dim:]` at per-row `rope_pos: i64 [M]` + concat
/// `[q_abs | q_pe]` -> `bf16 [M, H, kv_lora + rope]`.
#[inline]
pub fn rope_norm_q_pos(
    q_abs: &MxArray,
    q_raw: &MxArray,
    inv_freq: &MxArray,
    rope_pos: &MxArray,
    nope_dim: i32,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let h = unsafe {
        sys::mlx_hy4_rope_norm_q_pos_cuda(
            q_abs.as_raw_ptr(),
            q_raw.as_raw_ptr(),
            inv_freq.as_raw_ptr(),
            rope_pos.as_raw_ptr(),
            nope_dim,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(h, "hy4_rope_norm_q_pos_cuda")?))
    }
}

/// Absorbed MLA Sink Softmax SDPA (`D_qk=576, D_v=512`, SWA ring / linear / sparse indexed).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn mla_sdpa(
    q: &MxArray,
    kv_buf: &MxArray,
    sinks: &MxArray,
    idx: Option<&MxArray>,
    slot_start: i64,
    total_len: i32,
    ring_cap: i32,
    window: i32,
    scale: f32,
    kv_lora: i32,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let idx_ptr = idx.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let h = unsafe {
        sys::mlx_hy4_mla_sdpa_cuda(
            q.as_raw_ptr(),
            kv_buf.as_raw_ptr(),
            sinks.as_raw_ptr(),
            idx_ptr,
            slot_start,
            total_len,
            ring_cap,
            window,
            scale,
            kv_lora,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(h, "hy4_mla_sdpa_cuda")?))
    }
}

/// Absorbed MLA Sink Softmax SDPA over paged split-plane `f16` KV pools (`k0_pool`, `k1_pool`)
/// indexed by physical `slots: i32 [M, kmax]`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn mla_sdpa_paged(
    q: &MxArray,
    k0_pool: &MxArray,
    k1_pool: &MxArray,
    sinks: &MxArray,
    slots: &MxArray,
    scale: f32,
    kv_lora: i32,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let h = unsafe {
        sys::mlx_hy4_mla_sdpa_paged_cuda(
            q.as_raw_ptr(),
            k0_pool.as_raw_ptr(),
            k1_pool.as_raw_ptr(),
            sinks.as_raw_ptr(),
            slots.as_raw_ptr(),
            scale,
            kv_lora,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(h, "hy4_mla_sdpa_paged_cuda")?))
    }
}

/// DFly2 fused MLA prep: `q_a_norm` (when `q_lora > 0`) + `kv_a_norm` + GPT-J adjacent-pair
/// RoPE (F32) with per-row `rope_pos: i64 [M]` -> `(qr: bf16 [M, max(q_lora, 1)], blk_kv: f16 [M, kv_lora + rope_dim])`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn dfly2_mla_prep_q_kv(
    q_a_kv: &MxArray,
    q_a_norm: Option<&MxArray>,
    kv_a_norm: &MxArray,
    inv_freq: &MxArray,
    rope_pos: &MxArray,
    q_lora: i32,
    kv_lora: i32,
    rope_dim: i32,
    eps: f32,
) -> Result<Option<(MxArray, MxArray)>> {
    if !available() || (q_lora > 0 && q_a_norm.is_none()) {
        return Ok(None);
    }
    let qn_ptr = q_a_norm.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_qr: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_blk_kv: *mut sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_hy4_dfly2_mla_prep_q_kv_cuda(
            q_a_kv.as_raw_ptr(),
            qn_ptr,
            kv_a_norm.as_raw_ptr(),
            inv_freq.as_raw_ptr(),
            rope_pos.as_raw_ptr(),
            q_lora,
            kv_lora,
            rope_dim,
            eps,
            &mut out_qr,
            &mut out_blk_kv,
        )
    };
    if !ok || out_qr.is_null() || out_blk_kv.is_null() {
        Ok(None)
    } else {
        Ok(Some((
            MxArray::from_handle(out_qr, "hy4_dfly2_mla_prep_qr")?,
            MxArray::from_handle(out_blk_kv, "hy4_dfly2_mla_prep_blk_kv")?,
        )))
    }
}

/// DFly2 batched `N`-lane dual-source Split-K BF16 TC MLA attention (`D_v=512, D_qk=576`):
/// attends optional target KV (`Whole` `[S, 576]` f16 or `Split` paged `[nb, 1, 32, 288]` f16)
/// plus local `blk_kv: f16 [N*B, 576]` with per-head `sink: f32 [H]` -> `bf16 [N*B, H, 512]`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn dfly2_mla_attn(
    q: &MxArray,
    k_pool: Option<&MxArray>,
    v_pool: Option<&MxArray>,
    idx: Option<&MxArray>,
    blk_kv: &MxArray,
    sink: &MxArray,
    n_lanes: i32,
    block_size: i32,
    is_split: bool,
    causal_block: bool,
    scale: f32,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let kp_ptr = k_pool.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let vp_ptr = v_pool.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let idx_ptr = idx.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let h = unsafe {
        sys::mlx_hy4_dfly2_mla_attn_cuda(
            q.as_raw_ptr(),
            kp_ptr,
            vp_ptr,
            idx_ptr,
            blk_kv.as_raw_ptr(),
            sink.as_raw_ptr(),
            n_lanes,
            block_size,
            i32::from(is_split),
            i32::from(causal_block),
            scale,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(h, "hy4_dfly2_mla_attn_cuda")?))
    }
}

/// DFly2 fused AttentiveCorrection context + causal gated block attention (`D_v=512, D_qk=576`):
/// computes `bf16(o_ctx + tanh(gate_lin + gate_bias) * o_blk)` -> `bf16 [N, H, 512]`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn dfly2_acorr_attend(
    q: &MxArray,
    k_pool: Option<&MxArray>,
    v_pool: Option<&MxArray>,
    idx: Option<&MxArray>,
    blk_kv: &MxArray,
    gate_lin: &MxArray,
    gate_bias: &MxArray,
    rel_bias: &MxArray,
    ctx_sink: Option<&MxArray>,
    blk_sink: &MxArray,
    n_lanes: i32,
    s_len: i32,
    is_split: bool,
    scale: f32,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let kp_ptr = k_pool.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let vp_ptr = v_pool.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let idx_ptr = idx.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let cs_ptr = ctx_sink.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let h = unsafe {
        sys::mlx_hy4_dfly2_acorr_attend_cuda(
            q.as_raw_ptr(),
            kp_ptr,
            vp_ptr,
            idx_ptr,
            blk_kv.as_raw_ptr(),
            gate_lin.as_raw_ptr(),
            gate_bias.as_raw_ptr(),
            rel_bias.as_raw_ptr(),
            cs_ptr,
            blk_sink.as_raw_ptr(),
            n_lanes,
            s_len,
            i32::from(is_split),
            scale,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            h,
            "hy4_dfly2_acorr_attend_cuda",
        )?))
    }
}

/// Fused K-pool compression (`kpool=4` per-channel softmax + `comp_norm` + tail NORM-RoPE -> `f16` slab).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn kpool_compress(
    tok_k: &MxArray,
    w_val: &MxArray,
    w_gate: &MxArray,
    ape: &MxArray,
    comp_norm: &MxArray,
    inv_freq: &MxArray,
    pooled_buf: &MxArray,
    start_group: i64,
    kpool: i32,
    norm_eps: f32,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let h = unsafe {
        sys::mlx_hy4_kpool_compress_cuda(
            tok_k.as_raw_ptr(),
            w_val.as_raw_ptr(),
            w_gate.as_raw_ptr(),
            ape.as_raw_ptr(),
            comp_norm.as_raw_ptr(),
            inv_freq.as_raw_ptr(),
            pooled_buf.as_raw_ptr(),
            start_group,
            kpool,
            norm_eps,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(h, "hy4_kpool_compress_cuda")?))
    }
}

/// Fused paged K-pool compression (`kpool=4` per-channel softmax + `comp_norm` + tail NORM-RoPE -> paged `f16` index pool).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn kpool_compress_paged(
    tok_k: &MxArray,
    w_val: &MxArray,
    w_gate: &MxArray,
    ape: &MxArray,
    comp_norm: &MxArray,
    inv_freq: &MxArray,
    index_pool: &MxArray,
    dst_slots: &MxArray,
    start_group: i64,
    rope_delta: i64,
    kpool: i32,
    norm_eps: f32,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let h = unsafe {
        sys::mlx_hy4_kpool_compress_paged_cuda(
            tok_k.as_raw_ptr(),
            w_val.as_raw_ptr(),
            w_gate.as_raw_ptr(),
            ape.as_raw_ptr(),
            comp_norm.as_raw_ptr(),
            inv_freq.as_raw_ptr(),
            index_pool.as_raw_ptr(),
            dst_slots.as_raw_ptr(),
            start_group,
            rope_delta,
            kpool,
            norm_eps,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            h,
            "hy4_kpool_compress_paged_cuda",
        )?))
    }
}

/// Fused `16×128` Lightning Indexer tail NORM-RoPE + scoring + Radix top-K + ascending expand (`i32 [M, kmax]`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn indexer_select(
    q_idx_raw: &MxArray,
    w_proj: &MxArray,
    pooled_buf: &MxArray,
    inv_freq: &MxArray,
    slot_start: i64,
    rope_start: i64,
    kpool: i32,
    top_k: i32,
    select_tail: bool,
    weight_scale: f32,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let h = unsafe {
        sys::mlx_hy4_indexer_select_cuda(
            q_idx_raw.as_raw_ptr(),
            w_proj.as_raw_ptr(),
            pooled_buf.as_raw_ptr(),
            inv_freq.as_raw_ptr(),
            slot_start,
            rope_start,
            kpool,
            top_k,
            select_tail,
            weight_scale,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(h, "hy4_indexer_select_cuda")?))
    }
}

/// Fused single-owner paged `16×128` Lightning Indexer tail NORM-RoPE + scoring + Radix top-K +
/// physical slot expansion (`i32 [M, kmax]`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn indexer_select_paged(
    q_idx_raw: &MxArray,
    w_proj: &MxArray,
    index_pool: &MxArray,
    inv_freq: &MxArray,
    page_table: &MxArray,
    slot_start: i64,
    rope_start: i64,
    kpool: i32,
    top_k: i32,
    block_size: i32,
    select_tail: bool,
    weight_scale: f32,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let h = unsafe {
        sys::mlx_hy4_indexer_select_paged_cuda(
            q_idx_raw.as_raw_ptr(),
            w_proj.as_raw_ptr(),
            index_pool.as_raw_ptr(),
            inv_freq.as_raw_ptr(),
            page_table.as_raw_ptr(),
            slot_start,
            rope_start,
            kpool,
            top_k,
            block_size,
            select_tail,
            weight_scale,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            h,
            "hy4_indexer_select_paged_cuda",
        )?))
    }
}

/// Fused multi-lane batched paged `16×128` Lightning Indexer tail NORM-RoPE + scoring + Radix top-K +
/// physical slot expansion (`i32 [M, kmax]`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn indexer_select_paged_batch(
    q_idx_raw: &MxArray,
    w_proj: &MxArray,
    index_pool: &MxArray,
    inv_freq: &MxArray,
    page_tables: &MxArray,
    lane_meta: &MxArray,
    row_lane: &MxArray,
    row_slot: &MxArray,
    row_rope: &MxArray,
    max_vis_all: i32,
    kpool: i32,
    top_k: i32,
    block_size: i32,
    select_tail: bool,
    weight_scale: f32,
) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let h = unsafe {
        sys::mlx_hy4_indexer_select_paged_batch_cuda(
            q_idx_raw.as_raw_ptr(),
            w_proj.as_raw_ptr(),
            index_pool.as_raw_ptr(),
            inv_freq.as_raw_ptr(),
            page_tables.as_raw_ptr(),
            lane_meta.as_raw_ptr(),
            row_lane.as_raw_ptr(),
            row_slot.as_raw_ptr(),
            row_rope.as_raw_ptr(),
            max_vis_all,
            kpool,
            top_k,
            block_size,
            select_tail,
            weight_scale,
        )
    };
    if h.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            h,
            "hy4_indexer_select_paged_batch_cuda",
        )?))
    }
}

#[cfg(test)]
mod nvfp4_dflash2_tests {
    use super::*;
    use crate::array::DType;

    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self, scale: f32) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((self.0 >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next_f32(scale)).collect()
        }
    }

    fn quantize_nvfp4(w_f32: &MxArray) -> (MxArray, MxArray) {
        let mut out_q: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_s: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_b: *mut sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_quantize(
                w_f32.as_raw_ptr(),
                16,
                4,
                c"nvfp4".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            )
        };
        assert!(ok && !out_q.is_null() && !out_s.is_null() && out_b.is_null());
        let w = MxArray::from_handle(out_q, "test_nvfp4_w").unwrap();
        let s = MxArray::from_handle(out_s, "test_nvfp4_s").unwrap();
        MxArray::eval_arrays_with_context(&[&w, &s], "quantize_nvfp4").unwrap();
        (w, s)
    }

    fn dequantize_nvfp4(w: &MxArray, scales: &MxArray) -> MxArray {
        let h = unsafe {
            sys::mlx_dequantize(
                w.as_raw_ptr(),
                scales.as_raw_ptr(),
                std::ptr::null_mut(),
                16,
                4,
                DType::Float32 as i32,
                c"nvfp4".as_ptr(),
            )
        };
        let out = MxArray::from_handle(h, "test_nvfp4_deq").unwrap();
        MxArray::eval_arrays_with_context(&[&out], "dequantize_nvfp4").unwrap();
        out
    }

    fn to_f32_vec(a: &MxArray) -> Vec<f32> {
        let f = a.astype(DType::Float32).unwrap();
        MxArray::eval_arrays_with_context(&[&f], "to_f32_vec").unwrap();
        f.to_float32().unwrap().to_vec()
    }

    fn rel_l2(got: &[f32], want: &[f32]) -> f32 {
        assert_eq!(got.len(), want.len());
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&g, &w) in got.iter().zip(want.iter()) {
            let d = (g as f64) - (w as f64);
            num += d * d;
            den += (w as f64) * (w as f64);
        }
        (num.sqrt() / den.sqrt().max(1e-12)) as f32
    }

    #[test]
    fn test_nvfp4_few_scaled_and_prefill_scaled() {
        if !available() {
            return;
        }
        let mut rng = Lcg(42);

        // 1. nvfp4_few_scaled: M in 1..=32, Split-K (N=128, K=2048) & non-Split-K (N=640, K=512) & odd N (N=137, K=256)
        for &(n, k) in &[(128usize, 2048usize), (640, 512), (137, 256)] {
            let w_f32 = MxArray::from_float32(
                &rng.vec(n * k, 1.0 / (k as f32).sqrt()),
                &[n as i64, k as i64],
            )
            .unwrap();
            let (w_q, s_q) = quantize_nvfp4(&w_f32);
            let w_deq_t = dequantize_nvfp4(&w_q, &s_q)
                .transpose(Some(&[1, 0]))
                .unwrap();

            let outer_val = 0.375f32;
            let outer_arr = MxArray::from_float32(&[outer_val], &[1]).unwrap();

            let seg_ends_vec = vec![(n / 3) as i32, (2 * n / 3) as i32, n as i32];
            let seg_scales_vec = vec![0.25f32, 1.75f32, 0.5f32];
            let seg_scales = MxArray::from_float32(&seg_scales_vec, &[3]).unwrap();
            let seg_ends = MxArray::from_int32(&seg_ends_vec, &[3]).unwrap();

            const E2M1_EXACT: [f32; 15] = [
                -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            ];
            for &m in &[1usize, 4, 16, 17, 24, 28, 32] {
                let x = MxArray::from_float32(&rng.vec(m * k, 1.0), &[m as i64, k as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let base_ref =
                    to_f32_vec(&x.astype(DType::Float32).unwrap().matmul(&w_deq_t).unwrap());
                // M == 1 runs exact W4A16 GEMV; M = 2..16 runs exact W4A16 BF16-TC;
                // M = 17..32 runs Blackwell `cand_d1_bk512` W4A4 FP4xFP4 TC (uniform
                // random BF16 inputs carry ~6-12% 4-bit E2M1 activation quant noise).
                let few_tol = if m == 1 {
                    1.5e-2
                } else if m <= 16 {
                    2.0e-2
                } else {
                    0.16
                };

                // Scalar outer_scale
                let got_s = nvfp4_few_scaled(
                    &x,
                    &w_q,
                    &s_q,
                    Some(&outer_arr),
                    None,
                    Nvfp4PrefillMode::Auto,
                )
                .unwrap()
                .expect("nvfp4_few_scaled scalar");
                let want_s: Vec<f32> = base_ref.iter().map(|&v| v * outer_val).collect();
                let err_s = rel_l2(&to_f32_vec(&got_s), &want_s);
                assert!(
                    err_s < few_tol,
                    "few scalar M={m} N={n} K={k}: rel_l2={err_s:.4e} (tol={few_tol})"
                );

                // Segmented scales
                let got_seg = nvfp4_few_scaled(
                    &x,
                    &w_q,
                    &s_q,
                    None,
                    Some((&seg_scales, &seg_ends)),
                    Nvfp4PrefillMode::Auto,
                )
                .unwrap()
                .expect("nvfp4_few_scaled seg");
                let mut want_seg = vec![0.0f32; m * n];
                for r in 0..m {
                    for c in 0..n {
                        let s = if (c as i32) < seg_ends_vec[0] {
                            seg_scales_vec[0]
                        } else if (c as i32) < seg_ends_vec[1] {
                            seg_scales_vec[1]
                        } else {
                            seg_scales_vec[2]
                        };
                        want_seg[r * n + c] = base_ref[r * n + c] * s;
                    }
                }
                let err_seg = rel_l2(&to_f32_vec(&got_seg), &want_seg);
                assert!(
                    err_seg < few_tol,
                    "few seg M={m} N={n} K={k}: rel_l2={err_seg:.4e} (tol={few_tol})"
                );

                // Exact BF16-activation TC parity when Bf16Tc mode is requested
                if matches!(m, 4 | 24 | 32) {
                    let got_s_bf16 = nvfp4_few_scaled(
                        &x,
                        &w_q,
                        &s_q,
                        Some(&outer_arr),
                        None,
                        Nvfp4PrefillMode::Bf16Tc,
                    )
                    .unwrap()
                    .expect("nvfp4_few_scaled Bf16Tc scalar");
                    let err_s_bf16 = rel_l2(&to_f32_vec(&got_s_bf16), &want_s);
                    assert!(
                        err_s_bf16 < 2.0e-2,
                        "few scalar Bf16Tc M={m} N={n} K={k}: rel_l2={err_s_bf16:.4e}"
                    );

                    let got_seg_bf16 = nvfp4_few_scaled(
                        &x,
                        &w_q,
                        &s_q,
                        None,
                        Some((&seg_scales, &seg_ends)),
                        Nvfp4PrefillMode::Bf16Tc,
                    )
                    .unwrap()
                    .expect("nvfp4_few_scaled Bf16Tc seg");
                    let err_seg_bf16 = rel_l2(&to_f32_vec(&got_seg_bf16), &want_seg);
                    assert!(
                        err_seg_bf16 < 2.0e-2,
                        "few seg Bf16Tc M={m} N={n} K={k}: rel_l2={err_seg_bf16:.4e}"
                    );
                }

                // Exact E2M1 activation parity (< 5e-3 catches any scale/lane/Split-K bug)
                if matches!(m, 4 | 24 | 28 | 32) {
                    let x_exact_vals: Vec<f32> = (0..m * k)
                        .map(|i| E2M1_EXACT[(i * 7 + 3) % E2M1_EXACT.len()])
                        .collect();
                    let x_ex = MxArray::from_float32(&x_exact_vals, &[m as i64, k as i64])
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap();
                    let ref_ex = to_f32_vec(
                        &x_ex
                            .astype(DType::Float32)
                            .unwrap()
                            .matmul(&w_deq_t)
                            .unwrap(),
                    );
                    let got_ex = nvfp4_few_scaled(
                        &x_ex,
                        &w_q,
                        &s_q,
                        Some(&outer_arr),
                        None,
                        Nvfp4PrefillMode::Auto,
                    )
                    .unwrap()
                    .expect("nvfp4_few_scaled exact E2M1");
                    let want_ex: Vec<f32> = ref_ex.iter().map(|&v| v * outer_val).collect();
                    let err_ex = rel_l2(&to_f32_vec(&got_ex), &want_ex);
                    assert!(
                        err_ex < 5e-3,
                        "few exact-E2M1 M={m} N={n} K={k}: rel_l2={err_ex:.4e}"
                    );
                }
            }
        }

        // 2. 10-segment context_kv test at M=32
        {
            let (m, n, k) = (32usize, 640usize, 512usize);
            let w_f32 = MxArray::from_float32(
                &rng.vec(n * k, 1.0 / (k as f32).sqrt()),
                &[n as i64, k as i64],
            )
            .unwrap();
            let (w_q, s_q) = quantize_nvfp4(&w_f32);
            let w_deq_t = dequantize_nvfp4(&w_q, &s_q)
                .transpose(Some(&[1, 0]))
                .unwrap();
            let x = MxArray::from_float32(&rng.vec(m * k, 1.0), &[m as i64, k as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let base_ref = to_f32_vec(&x.astype(DType::Float32).unwrap().matmul(&w_deq_t).unwrap());
            let ends: Vec<i32> = (1..=10).map(|i| (i * 64) as i32).collect();
            let scales_v: Vec<f32> = (1..=10).map(|i| 0.1f32 * (i as f32)).collect();
            let seg_s = MxArray::from_float32(&scales_v, &[10]).unwrap();
            let seg_e = MxArray::from_int32(&ends, &[10]).unwrap();
            let got = nvfp4_few_scaled(
                &x,
                &w_q,
                &s_q,
                None,
                Some((&seg_s, &seg_e)),
                Nvfp4PrefillMode::Auto,
            )
            .unwrap()
            .expect("10-seg context_kv");
            let mut want = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    want[r * n + c] = base_ref[r * n + c] * scales_v[c / 64];
                }
            }
            let err = rel_l2(&to_f32_vec(&got), &want);
            assert!(err < 0.16, "10-seg M=32: rel_l2={err:.4e}");
        }

        // 3. nvfp4_prefill_scaled: M = 32, 48, 64, 128 across Auto, Bf16Tc, CublasFp4
        {
            let (n, k) = (768usize, 512usize);
            let w_f32 = MxArray::from_float32(
                &rng.vec(n * k, 1.0 / (k as f32).sqrt()),
                &[n as i64, k as i64],
            )
            .unwrap();
            let (w_q, s_q) = quantize_nvfp4(&w_f32);
            let swz = nvfp4_swizzle_scales(&s_q).unwrap().unwrap();
            let w_deq_t = dequantize_nvfp4(&w_q, &s_q)
                .transpose(Some(&[1, 0]))
                .unwrap();
            let outer_val = 0.625f32;
            let outer_arr = MxArray::from_float32(&[outer_val], &[1]).unwrap();
            let seg_ends_vec = vec![256i32, 512i32, 768i32];
            let seg_scales_vec = vec![0.3f32, 1.4f32, 0.8f32];
            let seg_s = MxArray::from_float32(&seg_scales_vec, &[3]).unwrap();
            let seg_e = MxArray::from_int32(&seg_ends_vec, &[3]).unwrap();

            for &m in &[32usize, 48, 64, 128] {
                let x = MxArray::from_float32(&rng.vec(m * k, 1.0), &[m as i64, k as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let base_ref =
                    to_f32_vec(&x.astype(DType::Float32).unwrap().matmul(&w_deq_t).unwrap());
                let want_s: Vec<f32> = base_ref.iter().map(|&v| v * outer_val).collect();
                let mut want_seg = vec![0.0f32; m * n];
                for r in 0..m {
                    for c in 0..n {
                        want_seg[r * n + c] = base_ref[r * n + c] * seg_scales_vec[c / 256];
                    }
                }
                for &mode in &[
                    Nvfp4PrefillMode::Auto,
                    Nvfp4PrefillMode::Bf16Tc,
                    Nvfp4PrefillMode::CublasFp4,
                ] {
                    let tol = if mode == Nvfp4PrefillMode::Bf16Tc {
                        1.5e-2
                    } else {
                        0.16
                    };
                    let got_s = nvfp4_prefill_scaled(
                        &x,
                        &w_q,
                        &s_q,
                        Some(&swz),
                        Some(&outer_arr),
                        None,
                        mode,
                    )
                    .unwrap()
                    .expect("prefill scalar");
                    let err_s = rel_l2(&to_f32_vec(&got_s), &want_s);
                    assert!(
                        err_s < tol,
                        "prefill scalar M={m} {mode:?}: rel_l2={err_s:.4e}"
                    );

                    let got_seg = nvfp4_prefill_scaled(
                        &x,
                        &w_q,
                        &s_q,
                        Some(&swz),
                        None,
                        Some((&seg_s, &seg_e)),
                        mode,
                    )
                    .unwrap()
                    .expect("prefill seg");
                    let err_seg = rel_l2(&to_f32_vec(&got_seg), &want_seg);
                    assert!(
                        err_seg < tol,
                        "prefill seg M={m} {mode:?}: rel_l2={err_seg:.4e}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_nvfp4_swiglu_stacked_and_lm_head_scaled() {
        if !available() {
            return;
        }
        let mut rng = Lcg(777);

        // 1. Fused stacked gate_up SwiGLU: both Split-K (N=64, K=2048) & larger N (N=384, K=512) & odd N (N=133, K=256)
        for &(n, k) in &[(64usize, 2048usize), (384, 512), (133, 256)] {
            let gu_f32 = MxArray::from_float32(
                &rng.vec(2 * n * k, 1.0 / (k as f32).sqrt()),
                &[(2 * n) as i64, k as i64],
            )
            .unwrap();
            let (gu_w, gu_s) = quantize_nvfp4(&gu_f32);
            let gu_deq_t = dequantize_nvfp4(&gu_w, &gu_s)
                .transpose(Some(&[1, 0]))
                .unwrap();
            let s_gate = 0.7f32;
            let s_up = 1.3f32;
            let os_arr = MxArray::from_float32(&[s_gate, s_up], &[2]).unwrap();

            for &m in &[1usize, 4, 16, 24, 28, 32, 48, 64, 128] {
                let x = MxArray::from_float32(&rng.vec(m * k, 1.0), &[m as i64, k as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let proj =
                    to_f32_vec(&x.astype(DType::Float32).unwrap().matmul(&gu_deq_t).unwrap());

                for with_os in [false, true] {
                    let sg = if with_os { s_gate } else { 1.0 };
                    let su = if with_os { s_up } else { 1.0 };
                    let mut want = vec![0.0f32; m * n];
                    for r in 0..m {
                        for c in 0..n {
                            let g = proj[r * (2 * n) + c] * sg;
                            let u = proj[r * (2 * n) + n + c] * su;
                            want[r * n + c] = (g / (1.0 + (-g).exp())) * u;
                        }
                    }
                    let got = nvfp4_matmul_swiglu_stacked(
                        &x,
                        &gu_w,
                        &gu_s,
                        if with_os { Some(&os_arr) } else { None },
                        Nvfp4PrefillMode::Auto,
                    )
                    .unwrap()
                    .expect("nvfp4_matmul_swiglu_stacked");
                    let err = rel_l2(&to_f32_vec(&got), &want);
                    // M <= 16 runs exact W4A16 (GEMV / BF16-TC); M >= 17 runs Blackwell W4A4 FP4-act.
                    let swiglu_tol = if m <= 16 { 2.0e-2 } else { 0.20 };
                    assert!(
                        err < swiglu_tol,
                        "swiglu M={m} N={n} K={k} with_os={with_os}: rel_l2={err:.4e} (tol={swiglu_tol})"
                    );
                    if matches!(m, 4 | 24 | 32 | 64 | 128) {
                        let got_bf16 = nvfp4_matmul_swiglu_stacked(
                            &x,
                            &gu_w,
                            &gu_s,
                            if with_os { Some(&os_arr) } else { None },
                            Nvfp4PrefillMode::Bf16Tc,
                        )
                        .unwrap()
                        .expect("nvfp4_matmul_swiglu_stacked Bf16Tc");
                        let err_bf16 = rel_l2(&to_f32_vec(&got_bf16), &want);
                        assert!(
                            err_bf16 < 2.0e-2,
                            "swiglu Bf16Tc M={m} N={n} K={k} with_os={with_os}: rel_l2={err_bf16:.4e}"
                        );
                    }
                }
                if matches!(m, 4 | 24 | 32 | 64) {
                    const E2M1_EXACT: [f32; 15] = [
                        -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0,
                        4.0, 6.0,
                    ];
                    let x_ex_vals: Vec<f32> = (0..m * k)
                        .map(|i| E2M1_EXACT[(i * 11 + 5) % E2M1_EXACT.len()])
                        .collect();
                    let x_ex = MxArray::from_float32(&x_ex_vals, &[m as i64, k as i64])
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap();
                    let proj_ex = to_f32_vec(
                        &x_ex
                            .astype(DType::Float32)
                            .unwrap()
                            .matmul(&gu_deq_t)
                            .unwrap(),
                    );
                    let mut want_ex = vec![0.0f32; m * n];
                    for r in 0..m {
                        for c in 0..n {
                            let g = proj_ex[r * (2 * n) + c] * s_gate;
                            let u = proj_ex[r * (2 * n) + n + c] * s_up;
                            want_ex[r * n + c] = (g / (1.0 + (-g).exp())) * u;
                        }
                    }
                    let got_ex = nvfp4_matmul_swiglu_stacked(
                        &x_ex,
                        &gu_w,
                        &gu_s,
                        Some(&os_arr),
                        Nvfp4PrefillMode::Auto,
                    )
                    .unwrap()
                    .expect("nvfp4_matmul_swiglu_stacked exact E2M1");
                    let err_ex = rel_l2(&to_f32_vec(&got_ex), &want_ex);
                    assert!(
                        err_ex < 5e-3,
                        "swiglu exact-E2M1 M={m} N={n} K={k}: rel_l2={err_ex:.4e}"
                    );
                }
            }
        }

        // 2. LM head scaled + softcap=20.0 across M = 1, 4, 28, 32
        {
            let (v, k) = (1024usize, 512usize);
            let w_f32 = MxArray::from_float32(
                &rng.vec(v * k, 4.0 / (k as f32).sqrt()),
                &[v as i64, k as i64],
            )
            .unwrap();
            let (w_q, s_q) = quantize_nvfp4(&w_f32);
            let w_deq_t = dequantize_nvfp4(&w_q, &s_q)
                .transpose(Some(&[1, 0]))
                .unwrap();
            let outer_val = 2.5f32;
            let outer_arr = MxArray::from_float32(&[outer_val], &[1]).unwrap();
            let softcap = 20.0f32;

            for &m in &[1usize, 4, 28, 32] {
                let x = MxArray::from_float32(&rng.vec(m * k, 1.0), &[m as i64, k as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let raw_ref =
                    to_f32_vec(&x.astype(DType::Float32).unwrap().matmul(&w_deq_t).unwrap());
                let want: Vec<f32> = raw_ref
                    .iter()
                    .map(|&z| softcap * ((z * outer_val) / softcap).tanh())
                    .collect();

                let logits = lm_head_logits_scaled(
                    &x,
                    &w_q,
                    Some(&s_q),
                    Some(&outer_arr),
                    softcap,
                    LmHeadWeightMode::Nvfp4,
                )
                .unwrap()
                .expect("lm_head_logits_scaled");
                let got_logits = to_f32_vec(&logits);
                let err = rel_l2(&got_logits, &want);
                assert!(
                    err < 1.5e-2,
                    "lm_head scaled+softcap M={m}: rel_l2={err:.4e}"
                );

                let (ids, vals) = lm_head_greedy_argmax_scaled(
                    &x,
                    &w_q,
                    Some(&s_q),
                    Some(&outer_arr),
                    softcap,
                    LmHeadWeightMode::Nvfp4,
                )
                .unwrap()
                .expect("lm_head_greedy_argmax_scaled");
                MxArray::eval_arrays_with_context(&[&ids, &vals], "lm_head_argmax_eval").unwrap();
                let got_ids = ids.to_int32().unwrap();
                let got_vals = vals.to_float32().unwrap();
                for r in 0..m {
                    let row = &got_logits[r * v..(r + 1) * v];
                    let (best_i, best_v) = row.iter().enumerate().fold(
                        (0usize, f32::NEG_INFINITY),
                        |(bi, bv), (i, &val)| {
                            if val > bv { (i, val) } else { (bi, bv) }
                        },
                    );
                    assert_eq!(
                        got_ids[r], best_i as i32,
                        "lm_head argmax id mismatch M={m} row={r}"
                    );
                    assert!(
                        (got_vals[r] - best_v).abs() < 1e-4,
                        "lm_head argmax val mismatch M={m} row={r}"
                    );
                }
            }
        }

        // 3. Cold precompile smoke test (verifies all NVFP4 + DFlash2 entry names compile via NVRTC)
        nvfp4_precompile_hot();
        unsafe { sys::mlx_muse_glimmer_cuda_precompile() };
    }
}
