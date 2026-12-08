//! Metal kernel facades for Qwen3.8-Flash-Next (`qwen4_exp`), backed by
//! `metal/mlx_qwen4_*.cpp` and `metal/mlx_gated_delta_metal.cpp`.
//!
//! Every wrapper takes only `&MxArray` / `&[&MxArray]` and primitive scalars
//! (zero dependency on `models::qwen4_exp` types). On non-Metal builds the C++
//! entry points return null/false/0 cleanly; callers keep their existing guards
//! and fallback/error handling unchanged.

use mlx_sys as sys;
use napi::bindgen_prelude::*;

use crate::array::{DType, MxArray};

// ---------------------------------------------------------------------------
// Hyper-connections, residual norm, and dense quantized projections
// ---------------------------------------------------------------------------

/// Fused prefill hyper-connection combine (`sigmoid(up) * normed` + 4-stream mean).
#[inline]
pub fn prefill_hc_mix(up: &MxArray, normed: &MxArray) -> Result<Option<MxArray>> {
    let handle = unsafe { sys::mlx_qwen4_prefill_hc_mix(up.as_raw_ptr(), normed.as_raw_ptr()) };
    if handle.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(handle, "Qwen4 prefill mixer combine").map(Some)
    }
}

/// Fused residual injection + per-stream RMSNorm (`mlx_qwen4_inject_norm`) with
/// optional branch injection.
///
/// When `inject` is `Some((branch, gate))`, computes `stream = x + branch * gate`
/// and `normed = rms_norm(stream, weight, eps)`. When `inject` is `None`, skips
/// residual injection and returns `(x_alias, rms_norm(x, weight, eps))`.
#[inline]
#[allow(dead_code)]
pub(crate) fn inject_norm_opt(
    x: &MxArray,
    inject: Option<(&MxArray, &MxArray)>,
    weight: &MxArray,
    eps: f64,
) -> Result<Option<(MxArray, MxArray)>> {
    let (branch_ptr, gate_ptr) = match inject {
        Some((branch, gate)) => (branch.as_raw_ptr(), gate.as_raw_ptr()),
        None => (std::ptr::null_mut(), std::ptr::null_mut()),
    };
    let (mut stream, mut normed) = (std::ptr::null_mut(), std::ptr::null_mut());
    let ok = unsafe {
        sys::mlx_qwen4_inject_norm(
            x.as_raw_ptr(),
            branch_ptr,
            gate_ptr,
            weight.as_raw_ptr(),
            eps,
            &mut stream,
            &mut normed,
        )
    };
    if !ok {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(stream, "Qwen4 fused injection stream")?,
        MxArray::from_handle(normed, "Qwen4 fused injection normalization")?,
    )))
}

/// Fused residual injection + per-stream RMSNorm (`mlx_qwen4_inject_norm`).
#[inline]
pub fn inject_norm(
    x: &MxArray,
    branch: &MxArray,
    gate: &MxArray,
    weight: &MxArray,
    eps: f64,
) -> Result<Option<(MxArray, MxArray)>> {
    inject_norm_opt(x, Some((branch, gate)), weight, eps)
}

/// Fused single-row Q8 hyper-connection down projection + mixer activation.
#[inline]
pub fn decode_mixer_act(
    x: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
) -> Result<Option<MxArray>> {
    let raw = unsafe {
        sys::mlx_qwen4_decode_mixer_act(
            x.as_raw_ptr(),
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases.as_raw_ptr(),
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 reference mixer activation").map(Some)
    }
}

/// Fused prefill Q8 hyper-connection down projection + mixer activation.
#[inline]
pub(crate) fn prefill_mixer_act(
    x: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
) -> Result<Option<MxArray>> {
    let raw = unsafe {
        sys::mlx_qwen4_prefill_mixer_act(
            x.as_raw_ptr(),
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases.as_raw_ptr(),
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 reference mixer activation").map(Some)
    }
}

/// Fused Q8 hyper-connection up projection + sigmoid + 4-stream weighted mean.
#[inline]
pub fn hyper_up(
    x: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
    normed: &MxArray,
) -> Result<Option<MxArray>> {
    let raw = unsafe {
        sys::mlx_qwen4_hyper_up(
            x.as_raw_ptr(),
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases.as_raw_ptr(),
            normed.as_raw_ptr(),
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 hyper up").map(Some)
    }
}

/// Compact Q8 dense decode GEMV (`mlx_qwen4_dense_decode`).
#[inline]
pub fn dense_decode(
    x: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
) -> Result<Option<MxArray>> {
    let raw = unsafe {
        sys::mlx_qwen4_dense_decode(
            x.as_raw_ptr(),
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases.as_raw_ptr(),
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 compact dense decode").map(Some)
    }
}

/// Compact Q8 dense prefill GEMM (`mlx_qwen4_dense_prefill`).
#[inline]
pub(crate) fn dense_prefill(
    x: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
) -> Result<Option<MxArray>> {
    let raw = unsafe {
        sys::mlx_qwen4_dense_prefill(
            x.as_raw_ptr(),
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases.as_raw_ptr(),
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 compact dense prefill").map(Some)
    }
}

/// AOT Metal 4 NAX Q8 dense GEMM for small batches (`R <= 16`, `mlx_qwen4_dense_nax`).
#[inline]
pub fn dense_nax(
    x: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
) -> Result<Option<MxArray>> {
    let raw = unsafe {
        sys::mlx_qwen4_dense_nax(
            x.as_raw_ptr(),
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases.as_raw_ptr(),
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 dense NAX").map(Some)
    }
}

/// AOT Metal 4 NAX symmetric Q8_0 dense GEMM for small batches (`R <= 16`,
/// no biases buffer, `mlx_qwen4_dense_sym_nax`).
#[inline]
pub fn dense_sym_nax(x: &MxArray, weight: &MxArray, scales: &MxArray) -> Result<Option<MxArray>> {
    let raw = unsafe {
        sys::mlx_qwen4_dense_sym_nax(x.as_raw_ptr(), weight.as_raw_ptr(), scales.as_raw_ptr())
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 dense symmetric NAX").map(Some)
    }
}

// ---------------------------------------------------------------------------
// Row-batched decode kernels (1..=4 rows sharing one weight stream)
// ---------------------------------------------------------------------------

/// Row-batched compact Q8 dense decode (`mlx_qwen4_dense_decode_rows`).
#[inline]
pub fn dense_decode_rows(
    x: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
) -> Result<Option<MxArray>> {
    let raw = unsafe {
        sys::mlx_qwen4_dense_decode_rows(
            x.as_raw_ptr(),
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases.as_raw_ptr(),
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 row-batched dense decode").map(Some)
    }
}

/// Row-batched Q8 mixer down projection + activation (`mlx_qwen4_decode_mixer_act_rows`).
#[inline]
pub(crate) fn decode_mixer_act_rows(
    x: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
) -> Result<Option<MxArray>> {
    let raw = unsafe {
        sys::mlx_qwen4_decode_mixer_act_rows(
            x.as_raw_ptr(),
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases.as_raw_ptr(),
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 row-batched mixer activation").map(Some)
    }
}

/// Row-batched Q8 hyper-connection up projection + mix (`mlx_qwen4_hyper_up_rows`).
#[inline]
pub(crate) fn hyper_up_rows(
    x: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
    normed: &MxArray,
) -> Result<Option<MxArray>> {
    let raw = unsafe {
        sys::mlx_qwen4_hyper_up_rows(
            x.as_raw_ptr(),
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases.as_raw_ptr(),
            normed.as_raw_ptr(),
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 row-batched hyper up").map(Some)
    }
}

/// Row-batched fused routed + shared MoE decode (`mlx_qwen4_routed_shared_experts_rows`).
///
/// Expects the 22-element ABI input array: `[x, ids, scores, routed(gate,up,down * 3),
/// shared(gate,up,down * 3), shared_gate]`.
#[inline]
pub(crate) fn routed_shared_experts_rows(inputs: &[&MxArray; 22]) -> Result<Option<MxArray>> {
    let ptrs: [*mut sys::mlx_array; 22] = std::array::from_fn(|i| inputs[i].as_raw_ptr());
    let raw = unsafe { sys::mlx_qwen4_routed_shared_experts_rows(ptrs.as_ptr(), ptrs.len()) };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 row-batched routed/shared experts").map(Some)
    }
}

/// Direct AOT grouped routed + shared MoE primitive (`mlx_qwen4_grouped_moe`),
/// admitting arbitrary runtime dims (`H % 256 == 0`, `I % 32 == 0`, `E <= 512`).
#[cfg(any(test, feature = "test-hooks"))]
#[inline]
pub fn grouped_moe(inputs: &[&MxArray; 22]) -> Result<Option<MxArray>> {
    let ptrs: [*mut sys::mlx_array; 22] = std::array::from_fn(|i| inputs[i].as_raw_ptr());
    let raw = unsafe { sys::mlx_qwen4_grouped_moe(ptrs.as_ptr(), ptrs.len()) };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 grouped MoE").map(Some)
    }
}

// ---------------------------------------------------------------------------
// MoE routing and expert projections
// ---------------------------------------------------------------------------

/// Fused routed-expert MoE decode (`mlx_qwen4_routed_experts`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn routed_experts(
    x: &MxArray,
    ids: &MxArray,
    scores: &MxArray,
    gate_w: &MxArray,
    gate_s: &MxArray,
    gate_b: &MxArray,
    up_w: &MxArray,
    up_s: &MxArray,
    up_b: &MxArray,
    down_w: &MxArray,
    down_s: &MxArray,
    down_b: &MxArray,
) -> Result<Option<MxArray>> {
    let raw = unsafe {
        sys::mlx_qwen4_routed_experts(
            x.as_raw_ptr(),
            ids.as_raw_ptr(),
            scores.as_raw_ptr(),
            gate_w.as_raw_ptr(),
            gate_s.as_raw_ptr(),
            gate_b.as_raw_ptr(),
            up_w.as_raw_ptr(),
            up_s.as_raw_ptr(),
            up_b.as_raw_ptr(),
            down_w.as_raw_ptr(),
            down_s.as_raw_ptr(),
            down_b.as_raw_ptr(),
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 fused routed experts").map(Some)
    }
}

/// Fused routed + shared MoE decode (`mlx_qwen4_routed_shared_experts`).
///
/// Expects the 22-element ABI input array: `[x, ids, scores, routed(gate,up,down * 3),
/// shared(gate,up,down * 3), shared_gate]`.
#[inline]
pub(crate) fn routed_shared_experts(inputs: &[&MxArray; 22]) -> Result<Option<MxArray>> {
    let ptrs: [*mut sys::mlx_array; 22] = std::array::from_fn(|i| inputs[i].as_raw_ptr());
    let raw = unsafe { sys::mlx_qwen4_routed_shared_experts(ptrs.as_ptr(), ptrs.len()) };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 fused routed/shared experts").map(Some)
    }
}

/// Indirect sorted-route expert prefill (`mlx_qwen4_prefill_indirect`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_indirect(
    x: &MxArray,
    ids: &MxArray,
    token_rows: &MxArray,
    gate_w: &MxArray,
    gate_s: &MxArray,
    gate_b: &MxArray,
    up_w: &MxArray,
    up_s: &MxArray,
    up_b: &MxArray,
    down_w: &MxArray,
    down_s: &MxArray,
    down_b: &MxArray,
    experts: usize,
) -> Result<Option<MxArray>> {
    let raw = unsafe {
        sys::mlx_qwen4_prefill_indirect(
            x.as_raw_ptr(),
            ids.as_raw_ptr(),
            token_rows.as_raw_ptr(),
            gate_w.as_raw_ptr(),
            gate_s.as_raw_ptr(),
            gate_b.as_raw_ptr(),
            up_w.as_raw_ptr(),
            up_s.as_raw_ptr(),
            up_b.as_raw_ptr(),
            down_w.as_raw_ptr(),
            down_s.as_raw_ptr(),
            down_b.as_raw_ptr(),
            experts as i32,
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 indirect expert prefill").map(Some)
    }
}

/// Expert tile table builder for NAX tiled expert prefill (`mlx_qwen4_expert_tiles`).
#[inline]
pub(crate) fn expert_tiles(ids: &MxArray, experts: usize) -> Result<Option<MxArray>> {
    let raw = unsafe { sys::mlx_qwen4_expert_tiles(ids.as_raw_ptr(), experts as i32) };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 expert tile table").map(Some)
    }
}

/// Sorted expert output weighted combine (`mlx_qwen4_sorted_combine`).
#[inline]
pub fn sorted_combine(
    values: &MxArray,
    scores: &MxArray,
    inverse: &MxArray,
    top: usize,
) -> Result<Option<MxArray>> {
    let raw = unsafe {
        sys::mlx_qwen4_sorted_combine(
            values.as_raw_ptr(),
            scores.as_raw_ptr(),
            inverse.as_raw_ptr(),
            top as i32,
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 sorted expert combine").map(Some)
    }
}

/// Singleton router softmax + top-10 + normalize (`mlx_qwen4_singleton_routes`).
#[inline]
pub(crate) fn singleton_routes(logits: &MxArray) -> Result<(MxArray, MxArray)> {
    let (mut ids, mut scores) = (std::ptr::null_mut(), std::ptr::null_mut());
    let ok = unsafe { sys::mlx_qwen4_singleton_routes(logits.as_raw_ptr(), &mut ids, &mut scores) };
    if !ok {
        return Err(Error::from_reason("Qwen4 singleton routing kernel failed"));
    }
    Ok((
        MxArray::from_handle(ids, "singleton route IDs")?,
        MxArray::from_handle(scores, "singleton route scores")?,
    ))
}

/// Multi-row router softmax + top-10 + normalize (`mlx_qwen4_prefill_routes`).
///
/// Returns `Ok(None)` when the FFI call returns `false` so callers can emit
/// their context-specific error message.
#[inline]
pub(crate) fn prefill_routes(logits: &MxArray) -> Result<Option<(MxArray, MxArray)>> {
    let (mut ids, mut scores) = (std::ptr::null_mut(), std::ptr::null_mut());
    let ok = unsafe { sys::mlx_qwen4_prefill_routes(logits.as_raw_ptr(), &mut ids, &mut scores) };
    if !ok {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(ids, "prefill route IDs")?,
        MxArray::from_handle(scores, "prefill route scores")?,
    )))
}

/// Stable GPU route sort (`mlx_qwen4_route_sort`).
#[inline]
pub(crate) fn route_sort(ids: &MxArray, experts: usize) -> Result<(MxArray, MxArray, MxArray)> {
    let (mut order, mut inverse, mut sorted) = (
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
    );
    let ok = unsafe {
        sys::mlx_qwen4_route_sort(
            ids.as_raw_ptr(),
            experts as i32,
            &mut order,
            &mut inverse,
            &mut sorted,
        )
    };
    if !ok {
        return Err(Error::from_reason("Qwen4 stable routing kernel failed"));
    }
    Ok((
        MxArray::from_handle(order, "route order")?,
        MxArray::from_handle(inverse, "route inverse")?,
        MxArray::from_handle(sorted, "sorted routes")?,
    ))
}

/// Expert-aligned tiled prefill GEMM (`mlx_qwen4_expert_prefill`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn expert_prefill(
    x: &MxArray,
    ids: &MxArray,
    tiles: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
    experts: usize,
    group: i32,
    bits: i32,
    mode: &str,
) -> Result<Option<MxArray>> {
    let mode = std::ffi::CString::new(mode).map_err(|e| Error::from_reason(e.to_string()))?;
    let out = unsafe {
        sys::mlx_qwen4_expert_prefill(
            x.as_raw_ptr(),
            ids.as_raw_ptr(),
            tiles.as_raw_ptr(),
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases.as_raw_ptr(),
            experts as i32,
            group,
            bits,
            mode.as_ptr(),
        )
    };
    if out.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(out, "Qwen4 expert-aligned prefill").map(Some)
    }
}

/// Direct affine quantized expert GEMV (`mlx_qwen4_affine_expert_gemv`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn affine_expert_gemv(
    x: &MxArray,
    ids: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
    experts: usize,
    group: i32,
    bits: i32,
) -> Result<MxArray> {
    let out = unsafe {
        sys::mlx_qwen4_affine_expert_gemv(
            x.as_raw_ptr(),
            ids.as_raw_ptr(),
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases.as_raw_ptr(),
            experts as i32,
            group,
            bits,
        )
    };
    MxArray::from_handle(out, "Qwen4 affine expert GEMV")
}

/// Direct K-quant expert GEMV (`mlx_qwen4_expert_gemv`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn expert_gemv(
    x: &MxArray,
    ids: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
    experts: usize,
    group: i32,
    bits: i32,
    mode: &str,
) -> Result<MxArray> {
    let mode = std::ffi::CString::new(mode).map_err(|e| Error::from_reason(e.to_string()))?;
    let out = unsafe {
        sys::mlx_qwen4_expert_gemv(
            x.as_raw_ptr(),
            ids.as_raw_ptr(),
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases.as_raw_ptr(),
            experts as i32,
            group,
            bits,
            mode.as_ptr(),
        )
    };
    MxArray::from_handle(out, "Qwen4 direct expert GEMV")
}

// ---------------------------------------------------------------------------
// Gated Delta Net (GDN) and convolutions
// ---------------------------------------------------------------------------

/// Complete singleton GGUF GDN graph (`mlx_qwen4_complete_gdn`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn complete_gdn(
    qkv: &MxArray,
    z: &MxArray,
    a: &MxArray,
    b: &MxArray,
    conv: &MxArray,
    history: &MxArray,
    scale: &MxArray,
    dt: &MxArray,
    state: &MxArray,
    norm: &MxArray,
    eps: f64,
) -> Result<(MxArray, MxArray, MxArray)> {
    let (mut out, mut next, mut next_history) = (
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
    );
    let ok = unsafe {
        sys::mlx_qwen4_complete_gdn(
            qkv.as_raw_ptr(),
            z.as_raw_ptr(),
            a.as_raw_ptr(),
            b.as_raw_ptr(),
            conv.as_raw_ptr(),
            history.as_raw_ptr(),
            scale.as_raw_ptr(),
            dt.as_raw_ptr(),
            state.as_raw_ptr(),
            norm.as_raw_ptr(),
            eps,
            &mut out,
            &mut next,
            &mut next_history,
        )
    };
    if !ok {
        return Err(Error::from_reason("Qwen4 complete GDN graph failed"));
    }
    Ok((
        MxArray::from_handle(out, "Qwen4 complete GDN output")?,
        MxArray::from_handle(next, "Qwen4 complete GDN state")?,
        MxArray::from_handle(next_history, "Qwen4 complete GDN history")?,
    ))
}

/// Fused Metal gated-delta recurrence kernel (`mlx_qwen4_gated_delta_kernel`).
///
/// Returns `Ok(None)` when the FFI call returns `false` so callers can emit
/// their context-specific error message.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_delta_kernel(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    g: &MxArray,
    beta: &MxArray,
    state: &MxArray,
    mask: Option<&MxArray>,
) -> Result<Option<(MxArray, MxArray)>> {
    let (mut out, mut next) = (std::ptr::null_mut(), std::ptr::null_mut());
    let mask_ptr = mask.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ok = unsafe {
        sys::mlx_qwen4_gated_delta_kernel(
            q.as_raw_ptr(),
            k.as_raw_ptr(),
            v.as_raw_ptr(),
            g.as_raw_ptr(),
            beta.as_raw_ptr(),
            state.as_raw_ptr(),
            mask_ptr,
            &mut out,
            &mut next,
        )
    };
    if !ok {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(out, "Qwen4 recurrent output")?,
        MxArray::from_handle(next, "Qwen4 recurrent state")?,
    )))
}

/// Fused causal depthwise window convolution + SiLU (`mlx_qwen4_window_conv`).
#[inline]
pub fn window_conv(
    x: &MxArray,
    history: &MxArray,
    weight: &MxArray,
) -> Result<Option<(MxArray, MxArray)>> {
    let (mut out, mut next_history) = (std::ptr::null_mut(), std::ptr::null_mut());
    let ok = unsafe {
        sys::mlx_qwen4_window_conv(
            x.as_raw_ptr(),
            history.as_raw_ptr(),
            weight.as_raw_ptr(),
            &mut out,
            &mut next_history,
        )
    };
    if !ok {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(out, "Qwen4 window convolution")?,
        MxArray::from_handle(next_history, "Qwen4 convolution history")?,
    )))
}

/// Prefill dilated PLE depthwise convolution (`mlx_qwen4_prefill_ple_conv`).
#[inline]
pub(crate) fn prefill_ple_conv(full: &MxArray, weight: &MxArray) -> Result<Option<MxArray>> {
    let raw = unsafe { sys::mlx_qwen4_prefill_ple_conv(full.as_raw_ptr(), weight.as_raw_ptr()) };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 reference PLE convolution").map(Some)
    }
}

// ---------------------------------------------------------------------------
// Qwen4 Sparse Attention (QSA) and paged KV gather
// ---------------------------------------------------------------------------

/// Indexed QSA sparse attention kernel (`mlx_qwen4_qsa_attention`).
///
/// Returns `(output, heads_per_kv_read)` where `heads_per_kv_read` is `1` or `2`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn qsa_attention(
    queries: &MxArray,
    keys: &MxArray,
    values: &MxArray,
    selected: &MxArray,
    query_ends: &MxArray,
    scale: f32,
    block_size: usize,
    heads_per_group: i32,
) -> Result<(MxArray, i32)> {
    let mut out = std::ptr::null_mut();
    let heads = unsafe {
        sys::mlx_qwen4_qsa_attention(
            queries.as_raw_ptr(),
            keys.as_raw_ptr(),
            values.as_raw_ptr(),
            selected.as_raw_ptr(),
            query_ends.as_raw_ptr(),
            scale,
            block_size as i32,
            heads_per_group,
            &mut out,
        )
    };
    if heads == 0 {
        return Err(Error::from_reason("Qwen4 sparse attention kernel failed"));
    }
    Ok((MxArray::from_handle(out, "Qwen4 sparse attention")?, heads))
}

/// Test-only probe returning `maxTotalThreadsPerThreadgroup` for a QSA pipeline.
#[cfg(any(test, feature = "test-hooks"))]
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn qsa_attention_pipeline_threads(
    queries: &MxArray,
    keys: &MxArray,
    values: &MxArray,
    selected: &MxArray,
    query_ends: &MxArray,
    block_size: usize,
    heads_per_group: i32,
) -> i32 {
    unsafe {
        sys::mlx_qwen4_qsa_attention_pipeline_threads(
            queries.as_raw_ptr(),
            keys.as_raw_ptr(),
            values.as_raw_ptr(),
            selected.as_raw_ptr(),
            query_ends.as_raw_ptr(),
            block_size as i32,
            heads_per_group,
        )
    }
}

/// GPU gather from paged KV cache pools by absolute slot index (`mlx_qwen4_gather_pages`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gather_pages(
    keys: &MxArray,
    values: &MxArray,
    key_scales: &MxArray,
    value_scales: &MxArray,
    slots: &MxArray,
    heads: usize,
    dim: usize,
    block_size: usize,
) -> Result<(MxArray, MxArray)> {
    let (mut ko, mut vo) = (std::ptr::null_mut(), std::ptr::null_mut());
    let ok = unsafe {
        sys::mlx_qwen4_gather_pages(
            keys.as_raw_ptr(),
            values.as_raw_ptr(),
            key_scales.as_raw_ptr(),
            value_scales.as_raw_ptr(),
            slots.as_raw_ptr(),
            heads as i32,
            dim as i32,
            block_size as i32,
            &mut ko,
            &mut vo,
        )
    };
    if !ok {
        return Err(Error::from_reason("Qwen4 native page gather failed"));
    }
    Ok((
        MxArray::from_handle(ko, "Qwen4 gathered keys")?,
        MxArray::from_handle(vo, "Qwen4 gathered values")?,
    ))
}

/// GPU sparse window gather combining paged KV pools and fresh chunk rows (`mlx_qwen4_gather_window`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gather_window(
    keys: &MxArray,
    values: &MxArray,
    key_scales: &MxArray,
    value_scales: &MxArray,
    table: &MxArray,
    tokens: &MxArray,
    fresh_k: &MxArray,
    fresh_v: &MxArray,
    base: usize,
    block_size: usize,
) -> Result<(MxArray, MxArray)> {
    let (mut k, mut v) = (std::ptr::null_mut(), std::ptr::null_mut());
    let ok = unsafe {
        sys::mlx_qwen4_gather_window(
            keys.as_raw_ptr(),
            values.as_raw_ptr(),
            key_scales.as_raw_ptr(),
            value_scales.as_raw_ptr(),
            table.as_raw_ptr(),
            tokens.as_raw_ptr(),
            fresh_k.as_raw_ptr(),
            fresh_v.as_raw_ptr(),
            base as i32,
            block_size as i32,
            &mut k,
            &mut v,
        )
    };
    if !ok {
        return Err(Error::from_reason("Qwen4 GPU sparse page gather failed"));
    }
    Ok((
        MxArray::from_handle(k, "sparse page keys")?,
        MxArray::from_handle(v, "sparse page values")?,
    ))
}

/// Outputs of `gdn_verify_batch_deferred`:
/// `(out, state_out, conv_out, k_tape, v_tape, g_tape, beta_tape)`.
pub struct GdnVerifyBatchOutputs {
    pub out: MxArray,
    pub state_out: MxArray,
    pub conv_out: MxArray,
    pub k_tape: MxArray,
    pub v_tape: MxArray,
    pub g_tape: MxArray,
    pub beta_tape: MxArray,
}

/// AOT batched multi-lane deferred-fold GDN kernel
/// (`mlx_qwen4_gdn_verify_batch_deferred`).
/// Returns `Ok(None)` when Metal/AOT pipeline is unavailable or geometry
/// does not match the Flash-Next `(16, 48, 128, 128)` contract.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gdn_verify_batch_deferred(
    qkv: &MxArray,
    z: &MxArray,
    a: &MxArray,
    b: &MxArray,
    conv_w: &MxArray,
    scale: &MxArray,
    dt: &MxArray,
    norm_w: &MxArray,
    state_in: &MxArray,
    conv_in: &MxArray,
    prev_qkv: &MxArray,
    prev_k: &MxArray,
    prev_v: &MxArray,
    prev_g: &MxArray,
    prev_beta: &MxArray,
    row_offsets: &MxArray,
    prev_row_offsets: &MxArray,
    prev_keep: &MxArray,
    eps: f64,
    tiled_heads: bool,
) -> Result<Option<GdnVerifyBatchOutputs>> {
    let mut raw = [std::ptr::null_mut(); 7];
    let ok = unsafe {
        sys::mlx_qwen4_gdn_verify_batch_deferred(
            qkv.as_raw_ptr(),
            z.as_raw_ptr(),
            a.as_raw_ptr(),
            b.as_raw_ptr(),
            conv_w.as_raw_ptr(),
            scale.as_raw_ptr(),
            dt.as_raw_ptr(),
            norm_w.as_raw_ptr(),
            state_in.as_raw_ptr(),
            conv_in.as_raw_ptr(),
            prev_qkv.as_raw_ptr(),
            prev_k.as_raw_ptr(),
            prev_v.as_raw_ptr(),
            prev_g.as_raw_ptr(),
            prev_beta.as_raw_ptr(),
            row_offsets.as_raw_ptr(),
            prev_row_offsets.as_raw_ptr(),
            prev_keep.as_raw_ptr(),
            eps,
            tiled_heads,
            raw.as_mut_ptr(),
        )
    };
    if !ok {
        return Ok(None);
    }
    Ok(Some(GdnVerifyBatchOutputs {
        out: MxArray::from_handle(raw[0], "Qwen4 GDN verify batch out")?,
        state_out: MxArray::from_handle(raw[1], "Qwen4 GDN verify batch state_out")?,
        conv_out: MxArray::from_handle(raw[2], "Qwen4 GDN verify batch conv_out")?,
        k_tape: MxArray::from_handle(raw[3], "Qwen4 GDN verify batch k_tape")?,
        v_tape: MxArray::from_handle(raw[4], "Qwen4 GDN verify batch v_tape")?,
        g_tape: MxArray::from_handle(raw[5], "Qwen4 GDN verify batch g_tape")?,
        beta_tape: MxArray::from_handle(raw[6], "Qwen4 GDN verify batch beta_tape")?,
    }))
}

/// Outputs of [`gdn_verify_batch_deferred_lanes`]: separate per-lane
/// `state_outs` (`[1, HV, 128, 128]`) with zero `state_batch` concat or
/// multi-lane slab retention.
pub struct GdnVerifyBatchLanesOutputs {
    pub out: MxArray,
    pub state_outs: Vec<MxArray>,
    pub conv_out: MxArray,
    pub k_tape: MxArray,
    pub v_tape: MxArray,
    pub g_tape: MxArray,
    pub beta_tape: MxArray,
}

/// Zero-concat multi-lane (`1..=4` lanes) AOT Metal deferred-fold GDN kernel
/// (`mlx_qwen4_gdn_verify_batch_deferred_lanes`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gdn_verify_batch_deferred_lanes(
    qkv: &MxArray,
    z: &MxArray,
    a: &MxArray,
    b: &MxArray,
    conv_w: &MxArray,
    scale: &MxArray,
    dt: &MxArray,
    norm_w: &MxArray,
    state_ins: &[&MxArray],
    conv_in: &MxArray,
    prev_qkv: &MxArray,
    prev_k: &MxArray,
    prev_v: &MxArray,
    prev_g: &MxArray,
    prev_beta: &MxArray,
    row_offsets: &[i32],
    prev_row_offsets: &[i32],
    prev_masks: &[u32],
    conv_in_lane_idx: &[u32],
    eps: f64,
    tiled_heads: bool,
) -> Result<Option<GdnVerifyBatchLanesOutputs>> {
    let num_lanes = state_ins.len();
    if !(1..=4).contains(&num_lanes)
        || row_offsets.len() != num_lanes + 1
        || prev_row_offsets.len() != num_lanes
        || prev_masks.len() != num_lanes
        || conv_in_lane_idx.len() != num_lanes
    {
        return Ok(None);
    }
    let mut state_ptrs = [std::ptr::null::<sys::mlx_array>(); 4];
    for (dst, s) in state_ptrs.iter_mut().zip(state_ins.iter()) {
        *dst = s.as_raw_ptr() as *const sys::mlx_array;
    }
    let mut raw = [std::ptr::null_mut(); 10];
    let ok = unsafe {
        sys::mlx_qwen4_gdn_verify_batch_deferred_lanes(
            qkv.as_raw_ptr(),
            z.as_raw_ptr(),
            a.as_raw_ptr(),
            b.as_raw_ptr(),
            conv_w.as_raw_ptr(),
            scale.as_raw_ptr(),
            dt.as_raw_ptr(),
            norm_w.as_raw_ptr(),
            state_ptrs.as_ptr(),
            num_lanes as i32,
            conv_in.as_raw_ptr(),
            prev_qkv.as_raw_ptr(),
            prev_k.as_raw_ptr(),
            prev_v.as_raw_ptr(),
            prev_g.as_raw_ptr(),
            prev_beta.as_raw_ptr(),
            row_offsets.as_ptr(),
            prev_row_offsets.as_ptr(),
            prev_masks.as_ptr(),
            conv_in_lane_idx.as_ptr(),
            eps,
            tiled_heads,
            raw.as_mut_ptr(),
        )
    };
    if !ok {
        return Ok(None);
    }
    let mut state_outs = Vec::with_capacity(num_lanes);
    for l in 0..num_lanes {
        state_outs.push(MxArray::from_handle(
            raw[6 + l],
            "Qwen4 GDN verify batch lanes state_out",
        )?);
    }
    Ok(Some(GdnVerifyBatchLanesOutputs {
        out: MxArray::from_handle(raw[0], "Qwen4 GDN verify batch lanes out")?,
        state_outs,
        conv_out: MxArray::from_handle(raw[1], "Qwen4 GDN verify batch lanes conv_out")?,
        k_tape: MxArray::from_handle(raw[2], "Qwen4 GDN verify batch lanes k_tape")?,
        v_tape: MxArray::from_handle(raw[3], "Qwen4 GDN verify batch lanes v_tape")?,
        g_tape: MxArray::from_handle(raw[4], "Qwen4 GDN verify batch lanes g_tape")?,
        beta_tape: MxArray::from_handle(raw[5], "Qwen4 GDN verify batch lanes beta_tape")?,
    }))
}

/// AOT deferred GDN settle kernel (`mlx_qwen4_gdn_replay_settle`): folds
/// `0..prev_keep[l]` rows into `(state_in, conv_in)` and returns settled
/// `(state_out, conv_out)` lazily on GPU (zero CPU<->GPU sync).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gdn_replay_settle(
    state_in: &MxArray,
    conv_in: &MxArray,
    prev_qkv: &MxArray,
    prev_k: &MxArray,
    prev_v: &MxArray,
    prev_g: &MxArray,
    prev_beta: &MxArray,
    prev_row_offsets: &MxArray,
    prev_keep: &MxArray,
    tiled_heads: bool,
) -> Result<Option<(MxArray, MxArray)>> {
    let mut raw = [std::ptr::null_mut(); 2];
    let ok = unsafe {
        sys::mlx_qwen4_gdn_replay_settle(
            state_in.as_raw_ptr(),
            conv_in.as_raw_ptr(),
            prev_qkv.as_raw_ptr(),
            prev_k.as_raw_ptr(),
            prev_v.as_raw_ptr(),
            prev_g.as_raw_ptr(),
            prev_beta.as_raw_ptr(),
            prev_row_offsets.as_raw_ptr(),
            prev_keep.as_raw_ptr(),
            tiled_heads,
            raw.as_mut_ptr(),
        )
    };
    if !ok {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(raw[0], "Qwen4 GDN settle state_out")?,
        MxArray::from_handle(raw[1], "Qwen4 GDN settle conv_out")?,
    )))
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static FORCE_PAGED_QSA_BATCH_DECLINE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// RAII guard returned by [`force_paged_qsa_batch_decline`].
#[cfg(any(test, feature = "test-hooks"))]
pub struct PagedQsaBatchDeclineGuard(bool);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for PagedQsaBatchDeclineGuard {
    fn drop(&mut self) {
        FORCE_PAGED_QSA_BATCH_DECLINE.with(|flag| flag.set(self.0));
    }
}

/// Test-only guard that forces [`paged_qsa_attention_batch`] to return `Ok(None)`
/// on the current thread so callers exercise their fallback paths cleanly.
#[cfg(any(test, feature = "test-hooks"))]
pub fn force_paged_qsa_batch_decline() -> PagedQsaBatchDeclineGuard {
    let prev = FORCE_PAGED_QSA_BATCH_DECLINE.with(|flag| {
        let prev = flag.get();
        flag.set(true);
        prev
    });
    PagedQsaBatchDeclineGuard(prev)
}

/// AOT batched paged QSA attention (`mlx_qwen4_paged_qsa_attention_batch`):
/// reads directly from token-major KV pools (`int8` with scales or `bf16`),
/// supporting unified per-row dense and sparse attention across lanes.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn paged_qsa_attention_batch(
    queries: &MxArray,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: &MxArray,
    v_scales: &MxArray,
    block_tables: &MxArray,
    row_to_lane: &MxArray,
    query_ends: &MxArray,
    selected_blocks: &MxArray,
    dense_mode: &MxArray,
    scale: f32,
    page_size: usize,
    block_size: usize,
) -> Result<Option<MxArray>> {
    #[cfg(any(test, feature = "test-hooks"))]
    if FORCE_PAGED_QSA_BATCH_DECLINE.with(std::cell::Cell::get) {
        return Ok(None);
    }
    let raw = unsafe {
        sys::mlx_qwen4_paged_qsa_attention_batch(
            queries.as_raw_ptr(),
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            k_scales.as_raw_ptr(),
            v_scales.as_raw_ptr(),
            block_tables.as_raw_ptr(),
            row_to_lane.as_raw_ptr(),
            query_ends.as_raw_ptr(),
            selected_blocks.as_raw_ptr(),
            dense_mode.as_raw_ptr(),
            scale,
            page_size as i32,
            block_size as i32,
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 batched paged QSA attention").map(Some)
    }
}

/// AOT batched paged QSA tree attention (`mlx_qwen4_paged_qsa_attention_tree_batch`):
/// reads directly from token-major KV pools (`int8` with scales or `bf16`) with
/// per-row tree ancestor bitmasks (`tree_ancestors`) and tree anchors (`tree_anchors`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn paged_qsa_attention_tree_batch(
    queries: &MxArray,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: &MxArray,
    v_scales: &MxArray,
    block_tables: &MxArray,
    row_to_lane: &MxArray,
    query_ends: &MxArray,
    selected_blocks: &MxArray,
    dense_mode: &MxArray,
    tree_ancestors: &MxArray,
    tree_anchors: &MxArray,
    scale: f32,
    page_size: usize,
    block_size: usize,
    max_active_tokens: usize,
) -> Result<Option<MxArray>> {
    #[cfg(any(test, feature = "test-hooks"))]
    if FORCE_PAGED_QSA_BATCH_DECLINE.with(std::cell::Cell::get) {
        return Ok(None);
    }
    let raw = unsafe {
        sys::mlx_qwen4_paged_qsa_attention_tree_batch(
            queries.as_raw_ptr(),
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            k_scales.as_raw_ptr(),
            v_scales.as_raw_ptr(),
            block_tables.as_raw_ptr(),
            row_to_lane.as_raw_ptr(),
            query_ends.as_raw_ptr(),
            selected_blocks.as_raw_ptr(),
            dense_mode.as_raw_ptr(),
            tree_ancestors.as_raw_ptr(),
            tree_anchors.as_raw_ptr(),
            scale,
            page_size as i32,
            block_size as i32,
            max_active_tokens as i32,
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 batched paged QSA tree attention").map(Some)
    }
}

/// AOT fused paged QSA indexer score + 11-bit radix top-k select
/// (`mlx_qwen4_paged_indexer_select`): reads BF16 block keys directly from the
/// paged indexer plane via `block_tables` and returns sorted ascending
/// `Int32 [total_rows, topk]` (`-1` padded when `nb < topk`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn paged_indexer_select(
    iq_rot: &MxArray,
    plane: &MxArray,
    block_tables: &MxArray,
    row_to_lane: &MxArray,
    nb_per_row: &MxArray,
    topk: usize,
    max_blocks: usize,
) -> Result<Option<MxArray>> {
    let raw = unsafe {
        sys::mlx_qwen4_paged_indexer_select(
            iq_rot.as_raw_ptr(),
            plane.as_raw_ptr(),
            block_tables.as_raw_ptr(),
            row_to_lane.as_raw_ptr(),
            nb_per_row.as_raw_ptr(),
            topk as i32,
            max_blocks as i32,
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 paged indexer select").map(Some)
    }
}

/// AOT fused paged QSA indexer score + 11-bit radix top-k select returning BOTH
/// sorted ascending `selected [total_rows, topk] Int32` (`-1` padded when `nb < topk`)
/// AND their exact `scores [total_rows, topk] Float32` (`-1.0f` padded when `nb < topk`),
/// eliminating Regime 3's redundant `gather_plane_blocks` + F32 cast + `iq_rot @ old_keys_t`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn paged_indexer_select_with_scores(
    iq_rot: &MxArray,
    plane: &MxArray,
    block_tables: &MxArray,
    row_to_lane: &MxArray,
    nb_per_row: &MxArray,
    topk: usize,
    max_blocks: usize,
) -> Result<Option<(MxArray, MxArray)>> {
    let (mut out_sel, mut out_scores) = (std::ptr::null_mut(), std::ptr::null_mut());
    let ok = unsafe {
        sys::mlx_qwen4_paged_indexer_select_with_scores(
            iq_rot.as_raw_ptr(),
            plane.as_raw_ptr(),
            block_tables.as_raw_ptr(),
            row_to_lane.as_raw_ptr(),
            nb_per_row.as_raw_ptr(),
            topk as i32,
            max_blocks as i32,
            &mut out_sel,
            &mut out_scores,
        )
    };
    if !ok {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(out_sel, "Qwen4 paged indexer select ids")?,
        MxArray::from_handle(out_scores, "Qwen4 paged indexer select scores")?,
    )))
}

/// Fused 1-TG-per-row Metal Regime 3 sparse tree top-k merge (`mlx_qwen4_merge_sparse_tree_topk`)
/// taking precomputed `scores_new [T, max_extra] Float32`, `valid_new [T, max_extra]`
/// (`Int32`, `Bool`, or `UInt8`), `init_ancestors [T] UInt32`, and row-major
/// `bmasks_new [T, max_extra] UInt32`.
///
/// Matches `tree_metal::merge_sparse_tree_topk` bit-for-bit in ONE Metal dispatch.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn merge_sparse_tree_topk(
    sel_old: &MxArray,
    scores_old: &MxArray,
    scores_new: &MxArray,
    valid_new: &MxArray,
    init_ancestors: &MxArray,
    bmasks_new: &MxArray,
    prefer_latest_on_tie: bool,
) -> Result<Option<(MxArray, MxArray)>> {
    let (mut out_sel, mut out_anc) = (std::ptr::null_mut(), std::ptr::null_mut());
    let ok = unsafe {
        sys::mlx_qwen4_merge_sparse_tree_topk(
            sel_old.as_raw_ptr(),
            scores_old.as_raw_ptr(),
            scores_new.as_raw_ptr(),
            valid_new.as_raw_ptr(),
            init_ancestors.as_raw_ptr(),
            bmasks_new.as_raw_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0.0f32,
            prefer_latest_on_tie,
            &mut out_sel,
            &mut out_anc,
        )
    };
    if !ok {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(out_sel, "Qwen4 merge sparse tree topk selected")?,
        MxArray::from_handle(out_anc, "Qwen4 merge sparse tree topk ancestors")?,
    )))
}

/// Fused 1-TG-per-row Metal Regime 3 new-block BF16 scoring + sparse tree top-k merge
/// (`mlx_qwen4_merge_sparse_tree_topk`, `score_from_qk = true`): scores `iq_rot [T, 4, 128]`
/// against `new_block_keys [K_new, 128]` indexed by `row_new_uid [T, max_extra]` and merges
/// into `(sel_old, scores_old)` in ONE Metal dispatch with ZERO F32 casts or MLX ops.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn merge_sparse_tree_topk_qk(
    sel_old: &MxArray,
    scores_old: &MxArray,
    iq_rot: &MxArray,
    new_block_keys: &MxArray,
    row_new_uid: &MxArray,
    valid_new: &MxArray,
    init_ancestors: &MxArray,
    bmasks_new: &MxArray,
    idx_scale: f32,
    prefer_latest_on_tie: bool,
) -> Result<Option<(MxArray, MxArray)>> {
    let (mut out_sel, mut out_anc) = (std::ptr::null_mut(), std::ptr::null_mut());
    let ok = unsafe {
        sys::mlx_qwen4_merge_sparse_tree_topk(
            sel_old.as_raw_ptr(),
            scores_old.as_raw_ptr(),
            std::ptr::null_mut(),
            valid_new.as_raw_ptr(),
            init_ancestors.as_raw_ptr(),
            bmasks_new.as_raw_ptr(),
            iq_rot.as_raw_ptr(),
            new_block_keys.as_raw_ptr(),
            row_new_uid.as_raw_ptr(),
            idx_scale,
            prefer_latest_on_tie,
            &mut out_sel,
            &mut out_anc,
        )
    };
    if !ok {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(out_sel, "Qwen4 merge sparse tree topk qk selected")?,
        MxArray::from_handle(out_anc, "Qwen4 merge sparse tree topk qk ancestors")?,
    )))
}

/// AOT small-row dense BF16 projection `X @ W^T` (`mlx_qwen4_small_dense_bf16`)
/// with BF16 or FP32 output (zero transpose, zero per-row slicing).
#[inline]
pub fn small_dense_bf16(x: &MxArray, w: &MxArray, out_f32: bool) -> Result<Option<MxArray>> {
    let raw = unsafe { sys::mlx_qwen4_small_dense_bf16(x.as_raw_ptr(), w.as_raw_ptr(), out_f32) };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 small dense BF16").map(Some)
    }
}

/// AOT paired GDN `ssm_alpha` + `ssm_beta` FP32 projection in one dispatch
/// (`mlx_qwen4_gdn_ab_proj_f32`).
#[inline]
pub(crate) fn gdn_ab_proj_f32(
    x: &MxArray,
    w_alpha: &MxArray,
    w_beta: &MxArray,
) -> Result<Option<(MxArray, MxArray)>> {
    let (mut out_a, mut out_b) = (std::ptr::null_mut(), std::ptr::null_mut());
    let ok = unsafe {
        sys::mlx_qwen4_gdn_ab_proj_f32(
            x.as_raw_ptr(),
            w_alpha.as_raw_ptr(),
            w_beta.as_raw_ptr(),
            &mut out_a,
            &mut out_b,
        )
    };
    if !ok {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(out_a, "Qwen4 GDN alpha proj f32")?,
        MxArray::from_handle(out_b, "Qwen4 GDN beta proj f32")?,
    )))
}

/// AOT fused MoE router projection + shared gate logit + top-k selection
/// (`mlx_qwen4_fused_router`): returns `(ids [..., top_k] u32, scores [..., top_k] bf16,
/// shared_gate_logit [..., 1] bf16)` where `shared_gate_logit` is pre-sigmoid.
#[inline]
pub fn fused_router(
    x: &MxArray,
    gate_w_bf16: &MxArray,
    shared_w_bf16: &MxArray,
    top_k: usize,
) -> Result<Option<(MxArray, MxArray, MxArray)>> {
    let (mut ids, mut scores, mut shared_g) = (
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
    );
    let ok = unsafe {
        sys::mlx_qwen4_fused_router(
            x.as_raw_ptr(),
            gate_w_bf16.as_raw_ptr(),
            shared_w_bf16.as_raw_ptr(),
            top_k as i32,
            &mut ids,
            &mut scores,
            &mut shared_g,
        )
    };
    if !ok {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(ids, "Qwen4 fused router ids")?,
        MxArray::from_handle(scores, "Qwen4 fused router scores")?,
        MxArray::from_handle(shared_g, "Qwen4 fused router shared gate")?,
    )))
}

/// AOT 4-stream BF16 mean (`mlx_qwen4_stream_mean_bf16`, FP32 stream-order sum -> BF16).
#[inline]
pub fn stream_mean_bf16(x: &MxArray) -> Result<Option<MxArray>> {
    let raw = unsafe { sys::mlx_qwen4_stream_mean_bf16(x.as_raw_ptr()) };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 stream mean BF16").map(Some)
    }
}

/// AOT fused symmetric Q8_0 `lm_head` + 2-stage GPU argmax
/// (`mlx_qwen4_lm_head_q8_argmax`), returning `Int32 [M]` token IDs.
#[inline]
pub(crate) fn lm_head_q8_argmax(
    x: &MxArray,
    w_u32: &MxArray,
    scales_f16: &MxArray,
    round_bf16: bool,
) -> Result<Option<MxArray>> {
    let raw = unsafe {
        sys::mlx_qwen4_lm_head_q8_argmax(
            x.as_raw_ptr(),
            w_u32.as_raw_ptr(),
            scales_f16.as_raw_ptr(),
            round_bf16,
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 lm_head Q8 argmax").map(Some)
    }
}

/// AOT batched multi-lane GDN single-token decode (`mlx_qwen4_gdn_decode_batch`),
/// returning `(out_y [1, L, 6144], out_state [L, 48, 128, 128], out_conv [L, hist_len, 10240])`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gdn_decode_batch(
    qkv: &MxArray,
    z: &MxArray,
    a: &MxArray,
    b: &MxArray,
    conv_w: &MxArray,
    scale: &MxArray,
    dt: &MxArray,
    norm_w: &MxArray,
    state_in: &MxArray,
    conv_in: &MxArray,
    eps: f64,
) -> Result<Option<(MxArray, MxArray, MxArray)>> {
    let (mut out_y, mut out_state, mut out_conv) = (
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
    );
    let ok = unsafe {
        sys::mlx_qwen4_gdn_decode_batch(
            qkv.as_raw_ptr(),
            z.as_raw_ptr(),
            a.as_raw_ptr(),
            b.as_raw_ptr(),
            conv_w.as_raw_ptr(),
            scale.as_raw_ptr(),
            dt.as_raw_ptr(),
            norm_w.as_raw_ptr(),
            state_in.as_raw_ptr(),
            conv_in.as_raw_ptr(),
            eps,
            &mut out_y,
            &mut out_state,
            &mut out_conv,
        )
    };
    if !ok {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(out_y, "Qwen4 GDN decode batch out")?,
        MxArray::from_handle(out_state, "Qwen4 GDN decode batch state")?,
        MxArray::from_handle(out_conv, "Qwen4 GDN decode batch conv")?,
    )))
}

/// AOT tree-topology deferred-fold GDN verify kernel (`mlx_qwen4_gdn_verify_tree_deferred`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gdn_verify_tree_deferred(
    qkv: &MxArray,
    z: &MxArray,
    a: &MxArray,
    b: &MxArray,
    conv_w: &MxArray,
    scale: &MxArray,
    dt: &MxArray,
    norm_w: &MxArray,
    state_in: &MxArray,
    conv_in: &MxArray,
    prev_qkv: &MxArray,
    prev_k: &MxArray,
    prev_v: &MxArray,
    prev_g: &MxArray,
    prev_beta: &MxArray,
    prev_path_mask: &MxArray,
    tree_ancestors: &MxArray,
    conv_taps: &MxArray,
    eps: f64,
    tiled_heads: bool,
    sigmoid_gate: bool,
) -> Result<Option<GdnVerifyBatchOutputs>> {
    let mut raw = [std::ptr::null_mut(); 7];
    let ok = unsafe {
        sys::mlx_qwen4_gdn_verify_tree_deferred(
            qkv.as_raw_ptr(),
            z.as_raw_ptr(),
            a.as_raw_ptr(),
            b.as_raw_ptr(),
            conv_w.as_raw_ptr(),
            scale.as_raw_ptr(),
            dt.as_raw_ptr(),
            norm_w.as_raw_ptr(),
            state_in.as_raw_ptr(),
            conv_in.as_raw_ptr(),
            prev_qkv.as_raw_ptr(),
            prev_k.as_raw_ptr(),
            prev_v.as_raw_ptr(),
            prev_g.as_raw_ptr(),
            prev_beta.as_raw_ptr(),
            prev_path_mask.as_raw_ptr(),
            tree_ancestors.as_raw_ptr(),
            conv_taps.as_raw_ptr(),
            eps,
            tiled_heads,
            sigmoid_gate,
            raw.as_mut_ptr(),
        )
    };
    if !ok {
        return Ok(None);
    }
    Ok(Some(GdnVerifyBatchOutputs {
        out: MxArray::from_handle(raw[0], "Qwen4 GDN verify tree out")?,
        state_out: MxArray::from_handle(raw[1], "Qwen4 GDN verify tree state_out")?,
        conv_out: MxArray::from_handle(raw[2], "Qwen4 GDN verify tree conv_out")?,
        k_tape: MxArray::from_handle(raw[3], "Qwen4 GDN verify tree k_tape")?,
        v_tape: MxArray::from_handle(raw[4], "Qwen4 GDN verify tree v_tape")?,
        g_tape: MxArray::from_handle(raw[5], "Qwen4 GDN verify tree g_tape")?,
        beta_tape: MxArray::from_handle(raw[6], "Qwen4 GDN verify tree beta_tape")?,
    }))
}

// ---------------------------------------------------------------------------
// Metal AOT prefill primitives (`mlx_qwen4_prefill_ops.cpp`)
// ---------------------------------------------------------------------------

/// AOT Metal fused PLE gate + dilated causal conv (`k=4, d=3`) + optional
/// residual add (`mlx_qwen4_ple_gate_conv_metal`), returning `(out_x, history_out [9, 4H])`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ple_gate_conv_metal(
    x: &MxArray,
    key: &MxArray,
    value: &MxArray,
    norm_key_w: &MxArray,
    norm_query_w: &MxArray,
    norm_conv_w: &MxArray,
    conv_w: &MxArray,
    history: Option<&MxArray>,
    eps: f32,
    weight_offset: f32,
    fuse_residual: bool,
) -> Result<Option<(MxArray, MxArray)>> {
    let (mut out_x, mut out_hist) = (std::ptr::null_mut(), std::ptr::null_mut());
    let hist_ptr = history.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ok = unsafe {
        sys::mlx_qwen4_ple_gate_conv_metal(
            x.as_raw_ptr(),
            key.as_raw_ptr(),
            value.as_raw_ptr(),
            norm_key_w.as_raw_ptr(),
            norm_query_w.as_raw_ptr(),
            norm_conv_w.as_raw_ptr(),
            conv_w.as_raw_ptr(),
            hist_ptr,
            eps,
            weight_offset,
            fuse_residual,
            &mut out_x,
            &mut out_hist,
        )
    };
    if !ok {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(out_x, "Qwen4 PLE gate/conv out")?,
        MxArray::from_handle(out_hist, "Qwen4 PLE gate/conv history")?,
    )))
}

/// AOT Metal fused PLE gate + dilated causal conv (`k=4, d=3`) + optional
/// residual add with in-pass checkpoint capture at `ckpt_row` (`0 < ckpt_row < T`),
/// returning `(out_x, history_out [9, 4H], history_ckpt [9, 4H])`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ple_gate_conv_metal_ckpt(
    x: &MxArray,
    key: &MxArray,
    value: &MxArray,
    norm_key_w: &MxArray,
    norm_query_w: &MxArray,
    norm_conv_w: &MxArray,
    conv_w: &MxArray,
    history: Option<&MxArray>,
    eps: f32,
    weight_offset: f32,
    fuse_residual: bool,
    ckpt_row: usize,
) -> Result<Option<(MxArray, MxArray, MxArray)>> {
    let Ok(ckpt_i32) = i32::try_from(ckpt_row) else {
        return Ok(None);
    };
    let (mut out_x, mut out_hist, mut out_hist_ckpt) = (
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
    );
    let hist_ptr = history.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ok = unsafe {
        sys::mlx_qwen4_ple_gate_conv_metal_ckpt(
            x.as_raw_ptr(),
            key.as_raw_ptr(),
            value.as_raw_ptr(),
            norm_key_w.as_raw_ptr(),
            norm_query_w.as_raw_ptr(),
            norm_conv_w.as_raw_ptr(),
            conv_w.as_raw_ptr(),
            hist_ptr,
            eps,
            weight_offset,
            fuse_residual,
            ckpt_i32,
            &mut out_x,
            &mut out_hist,
            &mut out_hist_ckpt,
        )
    };
    if !ok {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(out_x, "Qwen4 PLE gate/conv ckpt out")?,
        MxArray::from_handle(out_hist, "Qwen4 PLE gate/conv ckpt history")?,
        MxArray::from_handle(out_hist_ckpt, "Qwen4 PLE gate/conv ckpt snapshot")?,
    )))
}

/// Outputs of [`sparse_qsa_qkv_prep_store`]: staged Q plus updated pool handles.
pub struct SparseQsaPrepOutputs {
    pub q_staged: MxArray,
    pub k_pool: MxArray,
    pub v_pool: MxArray,
    pub k_scales: Option<MxArray>,
    pub v_scales: Option<MxArray>,
}

/// AOT Metal fused Q/K RMSNorm + partial RoPE + Q staging + write-before-attention
/// paged KV pool store (`mlx_qwen4_sparse_qsa_qkv_prep_store`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn sparse_qsa_qkv_prep_store(
    qg: &MxArray,
    k_in: &MxArray,
    v_in: &MxArray,
    q_norm_w: &MxArray,
    k_norm_w: &MxArray,
    cos_tbl: &MxArray,
    sin_tbl: &MxArray,
    block_table: &MxArray,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    base: usize,
    page_size: usize,
    rope_dims: usize,
    eps: f32,
    weight_offset: f32,
) -> Result<Option<SparseQsaPrepOutputs>> {
    let (mut out_q, mut out_kp, mut out_vp, mut out_ks, mut out_vs) = (
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
    );
    let ks_ptr = k_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let vs_ptr = v_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ok = unsafe {
        sys::mlx_qwen4_sparse_qsa_qkv_prep_store(
            qg.as_raw_ptr(),
            k_in.as_raw_ptr(),
            v_in.as_raw_ptr(),
            q_norm_w.as_raw_ptr(),
            k_norm_w.as_raw_ptr(),
            cos_tbl.as_raw_ptr(),
            sin_tbl.as_raw_ptr(),
            block_table.as_raw_ptr(),
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            ks_ptr,
            vs_ptr,
            base as i32,
            page_size as i32,
            rope_dims as i32,
            eps,
            weight_offset,
            &mut out_q,
            &mut out_kp,
            &mut out_vp,
            &mut out_ks,
            &mut out_vs,
        )
    };
    if !ok {
        return Ok(None);
    }
    let k_scales = if out_ks.is_null() {
        None
    } else {
        Some(MxArray::from_handle(
            out_ks,
            "Qwen4 sparse QSA prep k_scales",
        )?)
    };
    let v_scales = if out_vs.is_null() {
        None
    } else {
        Some(MxArray::from_handle(
            out_vs,
            "Qwen4 sparse QSA prep v_scales",
        )?)
    };
    Ok(Some(SparseQsaPrepOutputs {
        q_staged: MxArray::from_handle(out_q, "Qwen4 sparse QSA prep q_staged")?,
        k_pool: MxArray::from_handle(out_kp, "Qwen4 sparse QSA prep k_pool")?,
        v_pool: MxArray::from_handle(out_vp, "Qwen4 sparse QSA prep v_pool")?,
        k_scales,
        v_scales,
    }))
}

/// AOT Metal MPP (with non-NAX SIMD fallback) paged sparse/dense QSA prefill
/// attention with optional fused `sigmoid(gate)` epilogue
/// (`mlx_qwen4_sparse_qsa_prefill_with_split_window`), computing the MPP
/// split-K reduction schedule from `(split_base, split_rows)` while executing
/// attention for rows `base..base + rows`.
///
/// Sub-tiled callers (such as SSD KV Case B prefill) pass the outer prefill
/// window `(base, full_rows)` so every sub-tile uses the exact same split-K
/// reduction tree as a single full-window launch.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn sparse_qsa_prefill_with_split_window(
    q_staged: &MxArray,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    block_table: &MxArray,
    selected: Option<&MxArray>,
    query_ends: Option<&MxArray>,
    qg: Option<&MxArray>,
    base: usize,
    rows: usize,
    page_size: usize,
    ratio: usize,
    scale: f32,
    split_base: usize,
    split_rows: usize,
) -> Result<Option<MxArray>> {
    let (
        Ok(base_i32),
        Ok(rows_i32),
        Ok(page_size_i32),
        Ok(ratio_i32),
        Ok(split_base_i32),
        Ok(split_rows_i32),
    ) = (
        i32::try_from(base),
        i32::try_from(rows),
        i32::try_from(page_size),
        i32::try_from(ratio),
        i32::try_from(split_base),
        i32::try_from(split_rows),
    )
    else {
        return Ok(None);
    };
    let ks_ptr = k_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let vs_ptr = v_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let sel_ptr = selected.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let qe_ptr = query_ends.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let qg_ptr = qg.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let raw = unsafe {
        sys::mlx_qwen4_sparse_qsa_prefill_with_split_window(
            q_staged.as_raw_ptr(),
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            ks_ptr,
            vs_ptr,
            block_table.as_raw_ptr(),
            sel_ptr,
            qe_ptr,
            qg_ptr,
            base_i32,
            rows_i32,
            page_size_i32,
            ratio_i32,
            scale,
            split_base_i32,
            split_rows_i32,
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 sparse QSA prefill").map(Some)
    }
}

/// AOT Metal MPP (with non-NAX SIMD fallback) paged sparse/dense QSA prefill
/// attention with optional fused `sigmoid(gate)` epilogue
/// (`mlx_qwen4_sparse_qsa_prefill`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn sparse_qsa_prefill(
    q_staged: &MxArray,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    block_table: &MxArray,
    selected: Option<&MxArray>,
    query_ends: Option<&MxArray>,
    qg: Option<&MxArray>,
    base: usize,
    rows: usize,
    page_size: usize,
    ratio: usize,
    scale: f32,
) -> Result<Option<MxArray>> {
    sparse_qsa_prefill_with_split_window(
        q_staged,
        k_pool,
        v_pool,
        k_scales,
        v_scales,
        block_table,
        selected,
        query_ends,
        qg,
        base,
        rows,
        page_size,
        ratio,
        scale,
        base,
        rows,
    )
}

/// Whether the active Metal GPU device and loaded `paged_attn.metallib` export
/// all symbols required by the tiled Metal paged QSA prefill path for
/// `(num_attention_heads, is_int8)` (`mlx_qwen4_sparse_qsa_prefill_supported`).
///
/// Returns `false` on non-Metal builds or when the metallib is missing/stale.
#[inline]
pub fn sparse_qsa_prefill_supported(num_attention_heads: i32, is_int8: bool) -> bool {
    unsafe { sys::mlx_qwen4_sparse_qsa_prefill_supported(num_attention_heads, is_int8) }
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static SPARSE_QSA_VARPAGE_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// RAII guard restoring the thread-local sparse QSA variable-page capability
/// override on drop.
#[cfg(any(test, feature = "test-hooks"))]
pub struct SparseQsaVarpageOverrideGuard(Option<bool>);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for SparseQsaVarpageOverrideGuard {
    fn drop(&mut self) {
        SPARSE_QSA_VARPAGE_OVERRIDE.with(|cell| cell.set(self.0));
    }
}

/// Temporarily override [`sparse_qsa_varpage_supported`] on the current thread
/// for tests (for example, simulating an older 32-token-only
/// `paged_attn.metallib`).
#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_sparse_qsa_varpage_override(enabled: Option<bool>) -> SparseQsaVarpageOverrideGuard {
    SparseQsaVarpageOverrideGuard(SPARSE_QSA_VARPAGE_OVERRIDE.with(|cell| cell.replace(enabled)))
}

/// Whether the active Metal GPU device and loaded `paged_attn.metallib` export
/// the `qwen4_sparse_qsa_varpage_v1` capability marker confirming dynamic
/// `params.page_size` support (including 4-token SSD KV pages)
/// (`mlx_qwen4_sparse_qsa_varpage_supported`).
///
/// Returns `false` on non-Metal builds or when the metallib is stale/missing
/// the variable-page kernels.
#[inline]
pub fn sparse_qsa_varpage_supported() -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(enabled) = SPARSE_QSA_VARPAGE_OVERRIDE.with(std::cell::Cell::get) {
        return enabled;
    }
    unsafe { sys::mlx_qwen4_sparse_qsa_varpage_supported() }
}

/// Shared INT8-quantized BF16 activation matrix for Metal 4 NAX Q8_0 prefill
/// projections. Quantizing once per sublayer input lets sibling projections
/// (`qkv + gate`, `q + k + v + iq + ik`, `shared_gate + up`, `ple_key + value`)
/// share `(xq, x_sa)` without re-running `qwen4_prefill_quantize_x_bf16`.
#[derive(Clone)]
pub struct QuantizedPrefillInput {
    pub xq: MxArray,
    pub x_sa: MxArray,
    pub rows: usize,
    pub k: i64,
    pub orig_shape: Vec<i64>,
}

impl QuantizedPrefillInput {
    /// Quantize a BF16 prefill activation tensor `[..., K]` (`rows >= 33`,
    /// `K >= 64 && K % 64 == 0`, `rows <= 65536`) on Metal 4 NAX hosts.
    /// Returns `Ok(None)` when ineligible (CUDA, non-NAX, small M, wrong dtype/shape).
    pub fn try_new(x: &MxArray) -> Result<Option<Self>> {
        if crate::accelerator::cuda_ops_available()
            || !crate::engine::persistence::compiled_forward_backend_available()
            || !prefill_int8_available()
            || x.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let shape = x.shape()?;
        if shape.len() < 2 {
            return Ok(None);
        }
        let k = *shape.last().unwrap_or(&0);
        if k < 64 || k % 64 != 0 {
            return Ok(None);
        }
        let rows = (x.size()? as i64) / k;
        if !(33..=65536).contains(&rows) {
            return Ok(None);
        }
        let flat;
        let x_in = if shape.len() == 2 || (shape.len() == 3 && shape[0] == 1) {
            x
        } else {
            flat = x.reshape(&[rows, k])?;
            &flat
        };
        let Some((xq, x_sa)) = prefill_int8_quantize(x_in)? else {
            return Ok(None);
        };
        Ok(Some(Self {
            xq,
            x_sa,
            rows: rows as usize,
            k,
            orig_shape: shape.to_vec(),
        }))
    }
}

/// Whether Metal 4 Apple10+ INT8-activation NAX Q8_0 prefill is available and enabled.
#[inline]
pub(crate) fn prefill_int8_available() -> bool {
    unsafe { sys::mlx_qwen4_prefill_int8_available() }
}

/// Quantize a BF16 prefill activation tensor once for sharing across sibling
/// symmetric Q8_0 projections (`mlx_qwen4_prefill_int8_quantize`).
#[inline]
pub(crate) fn prefill_int8_quantize(x: &MxArray) -> Result<Option<(MxArray, MxArray)>> {
    let (mut xq, mut x_sa) = (std::ptr::null_mut(), std::ptr::null_mut());
    let ok = unsafe { sys::mlx_qwen4_prefill_int8_quantize(x.as_raw_ptr(), &mut xq, &mut x_sa) };
    if !ok {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(xq, "Qwen4 prefill int8 xq")?,
        MxArray::from_handle(x_sa, "Qwen4 prefill int8 x_sa")?,
    )))
}

/// Run Metal 4 INT8-act NAX Q8_0 GEMM on pre-quantized `(xq, x_sa)`
/// (`mlx_qwen4_q8_prefill_int8_quantized`). `epilogue`: 0 = plain,
/// 1 = `silu(y / 4.0)`, 2 = `swiglu(aux, y)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn q8_prefill_int8_quantized(
    xq: &MxArray,
    x_sa: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    aux: Option<&MxArray>,
    rows: usize,
    epilogue: i32,
    out_ndim: i32,
) -> Result<Option<MxArray>> {
    let aux_ptr = aux.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let raw = unsafe {
        sys::mlx_qwen4_q8_prefill_int8_quantized(
            xq.as_raw_ptr(),
            x_sa.as_raw_ptr(),
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            aux_ptr,
            rows as i32,
            epilogue,
            out_ndim,
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 Q8 prefill int8 quantized").map(Some)
    }
}

/// One-shot Metal 4 INT8-act NAX Q8_0 GEMM (`mlx_qwen4_q8_prefill_int8`).
/// `epilogue`: 0 = plain, 1 = `silu(y / 4.0)`, 2 = `swiglu(aux, y)`.
#[inline]
pub(crate) fn q8_prefill_int8(
    x: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    aux: Option<&MxArray>,
    epilogue: i32,
) -> Result<Option<MxArray>> {
    let aux_ptr = aux.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let raw = unsafe {
        sys::mlx_qwen4_q8_prefill_int8(
            x.as_raw_ptr(),
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            aux_ptr,
            epilogue,
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 Q8 prefill int8").map(Some)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn gdn_prefill_fused_inner(
    qkv: &MxArray,
    z: &MxArray,
    a: &MxArray,
    b: &MxArray,
    conv_w: &MxArray,
    scale: &MxArray,
    dt: &MxArray,
    norm_w: &MxArray,
    state_in: Option<&MxArray>,
    history_in: Option<&MxArray>,
    eps: f32,
    tiled_heads: bool,
    sigmoid_gate: bool,
    force_non_nax: bool,
) -> Result<Option<(MxArray, MxArray, MxArray)>> {
    let (mut out_y, mut out_state, mut out_history) = (
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
    );
    let state_ptr = state_in.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let hist_ptr = history_in.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ok = unsafe {
        sys::mlx_qwen4_gdn_prefill_fused(
            qkv.as_raw_ptr(),
            z.as_raw_ptr(),
            a.as_raw_ptr(),
            b.as_raw_ptr(),
            conv_w.as_raw_ptr(),
            scale.as_raw_ptr(),
            dt.as_raw_ptr(),
            norm_w.as_raw_ptr(),
            state_ptr,
            hist_ptr,
            eps,
            tiled_heads,
            sigmoid_gate,
            force_non_nax,
            &mut out_y,
            &mut out_state,
            &mut out_history,
        )
    };
    if !ok {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(out_y, "Qwen4 GDN prefill fused out")?,
        MxArray::from_handle(out_state, "Qwen4 GDN prefill fused state")?,
        MxArray::from_handle(out_history, "Qwen4 GDN prefill fused history")?,
    )))
}

/// AOT 3-dispatch Metal fused GDN prefill (`mlx_qwen4_gdn_prefill_fused`),
/// returning `(out_y [1, T, hv*128] bf16, out_state [1, hv, 128, 128] f32,
/// out_history [3, qkv_width] bf16)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gdn_prefill_fused(
    qkv: &MxArray,
    z: &MxArray,
    a: &MxArray,
    b: &MxArray,
    conv_w: &MxArray,
    scale: &MxArray,
    dt: &MxArray,
    norm_w: &MxArray,
    state_in: Option<&MxArray>,
    history_in: Option<&MxArray>,
    eps: f32,
    tiled_heads: bool,
    sigmoid_gate: bool,
) -> Result<Option<(MxArray, MxArray, MxArray)>> {
    gdn_prefill_fused_inner(
        qkv,
        z,
        a,
        b,
        conv_w,
        scale,
        dt,
        norm_w,
        state_in,
        history_in,
        eps,
        tiled_heads,
        sigmoid_gate,
        false,
    )
}

/// Variant of [`gdn_prefill_fused`] that forces the sequential non-NAX scan
/// path on the `Qwen4GdnPrefill` primitive (used by `Plan::EXACT` and parity
/// tests without mutating process-wide environment variables).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gdn_prefill_fused_force_non_nax(
    qkv: &MxArray,
    z: &MxArray,
    a: &MxArray,
    b: &MxArray,
    conv_w: &MxArray,
    scale: &MxArray,
    dt: &MxArray,
    norm_w: &MxArray,
    state_in: Option<&MxArray>,
    history_in: Option<&MxArray>,
    eps: f32,
    tiled_heads: bool,
    sigmoid_gate: bool,
) -> Result<Option<(MxArray, MxArray, MxArray)>> {
    gdn_prefill_fused_inner(
        qkv,
        z,
        a,
        b,
        conv_w,
        scale,
        dt,
        norm_w,
        state_in,
        history_in,
        eps,
        tiled_heads,
        sigmoid_gate,
        true,
    )
}

#[inline]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn gdn_prefill_fused_ckpt_inner(
    qkv: &MxArray,
    z: &MxArray,
    a: &MxArray,
    b: &MxArray,
    conv_w: &MxArray,
    scale: &MxArray,
    dt: &MxArray,
    norm_w: &MxArray,
    state_in: Option<&MxArray>,
    history_in: Option<&MxArray>,
    eps: f32,
    tiled_heads: bool,
    sigmoid_gate: bool,
    force_non_nax: bool,
    ckpt_row: usize,
) -> Result<Option<(MxArray, MxArray, MxArray, MxArray, MxArray)>> {
    let Ok(ckpt_i32) = i32::try_from(ckpt_row) else {
        return Ok(None);
    };
    let (mut out_y, mut out_state, mut out_history, mut out_state_ckpt, mut out_history_ckpt) = (
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
    );
    let state_ptr = state_in.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let hist_ptr = history_in.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ok = unsafe {
        sys::mlx_qwen4_gdn_prefill_fused_ckpt(
            qkv.as_raw_ptr(),
            z.as_raw_ptr(),
            a.as_raw_ptr(),
            b.as_raw_ptr(),
            conv_w.as_raw_ptr(),
            scale.as_raw_ptr(),
            dt.as_raw_ptr(),
            norm_w.as_raw_ptr(),
            state_ptr,
            hist_ptr,
            eps,
            tiled_heads,
            sigmoid_gate,
            force_non_nax,
            ckpt_i32,
            &mut out_y,
            &mut out_state,
            &mut out_history,
            &mut out_state_ckpt,
            &mut out_history_ckpt,
        )
    };
    if !ok {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(out_y, "Qwen4 GDN prefill fused ckpt out")?,
        MxArray::from_handle(out_state, "Qwen4 GDN prefill fused ckpt state")?,
        MxArray::from_handle(out_history, "Qwen4 GDN prefill fused ckpt history")?,
        MxArray::from_handle(out_state_ckpt, "Qwen4 GDN prefill fused state ckpt")?,
        MxArray::from_handle(out_history_ckpt, "Qwen4 GDN prefill fused history ckpt")?,
    )))
}

/// AOT 3-dispatch Metal fused GDN prefill with in-pass checkpoint capture at
/// `ckpt_row` (`0 < ckpt_row < T`, `ckpt_row % 16 == 0`), returning
/// `(out_y, out_state, out_history, state_ckpt [1, hv, 128, 128] f32,
/// history_ckpt [3, qkv_width] bf16)`.
#[inline]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn gdn_prefill_fused_ckpt(
    qkv: &MxArray,
    z: &MxArray,
    a: &MxArray,
    b: &MxArray,
    conv_w: &MxArray,
    scale: &MxArray,
    dt: &MxArray,
    norm_w: &MxArray,
    state_in: Option<&MxArray>,
    history_in: Option<&MxArray>,
    eps: f32,
    tiled_heads: bool,
    sigmoid_gate: bool,
    ckpt_row: usize,
) -> Result<Option<(MxArray, MxArray, MxArray, MxArray, MxArray)>> {
    gdn_prefill_fused_ckpt_inner(
        qkv,
        z,
        a,
        b,
        conv_w,
        scale,
        dt,
        norm_w,
        state_in,
        history_in,
        eps,
        tiled_heads,
        sigmoid_gate,
        false,
        ckpt_row,
    )
}

/// Variant of [`gdn_prefill_fused_ckpt`] that forces the sequential non-NAX
/// scan path on `Qwen4GdnPrefill` (used by `Plan::EXACT` and parity tests).
#[inline]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn gdn_prefill_fused_ckpt_force_non_nax(
    qkv: &MxArray,
    z: &MxArray,
    a: &MxArray,
    b: &MxArray,
    conv_w: &MxArray,
    scale: &MxArray,
    dt: &MxArray,
    norm_w: &MxArray,
    state_in: Option<&MxArray>,
    history_in: Option<&MxArray>,
    eps: f32,
    tiled_heads: bool,
    sigmoid_gate: bool,
    ckpt_row: usize,
) -> Result<Option<(MxArray, MxArray, MxArray, MxArray, MxArray)>> {
    gdn_prefill_fused_ckpt_inner(
        qkv,
        z,
        a,
        b,
        conv_w,
        scale,
        dt,
        norm_w,
        state_in,
        history_in,
        eps,
        tiled_heads,
        sigmoid_gate,
        true,
        ckpt_row,
    )
}

/// Whether the loaded Metal `paged_attn.metallib` exposes all versioned `_ckpt`
/// kernels required for single-pass GDN + PLE prefill checkpoint capture.
///
/// Guards against stale external `MLX_PAGED_ATTN_METALLIB` overrides that
/// predate in-pass checkpoint support.
#[inline]
pub fn qwen4_metal_prefill_ckpt_supported() -> bool {
    #[cfg(target_os = "macos")]
    {
        crate::engine::persistence::compiled_forward_backend_available()
            && unsafe { sys::mlx_qwen4_metal_prefill_ckpt_supported() }
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

// ---------------------------------------------------------------------------
// Wave 3 Metal AOT primitives: Tiled64 Q8_0 linear, fused hc_down+inject,
// gated paged QSA, unified MoE prefill, tree PLE, indexed QSA prep, block indexer
// ---------------------------------------------------------------------------

/// Tiled64 Q8_0 linear epilogue modes (matches `qwen4_tiled64_abi.h`).
#[allow(dead_code)]
pub const TILED64_EP_NONE: i32 = 0;
#[allow(dead_code)]
pub const TILED64_EP_SILU_DIV4: i32 = 1;
#[allow(dead_code)]
pub const TILED64_EP_SWIGLU: i32 = 2;
#[allow(dead_code)]
pub const TILED64_EP_HCMIX: i32 = 3;

/// Repack row-major `q8_symmetric_128` (`weight [N, K/4]` u32, `scales [N, K/32]` f16)
/// into Splash Tiled64 Q8_0 (`plane0 [N/64, K/32, 64, 32]` u8, `meta [N/64, K/32, 64]` f16).
#[inline]
#[allow(dead_code)]
pub(crate) fn repack_q8_to_tiled64(
    weight: &MxArray,
    scales: &MxArray,
) -> Result<Option<(MxArray, MxArray)>> {
    let (mut plane0, mut meta) = (std::ptr::null_mut(), std::ptr::null_mut());
    let ok = unsafe {
        sys::mlx_qwen4_repack_q8_to_tiled64(
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            &mut plane0,
            &mut meta,
        )
    };
    if !ok {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(plane0, "Qwen4 Tiled64 plane0")?,
        MxArray::from_handle(meta, "Qwen4 Tiled64 meta")?,
    )))
}

/// Per-64 symmetric INT8 activation quantizer for sharing `(xq, x_sa)` across
/// sibling Tiled64 Q8_0 prefill projections (`mlx_qwen4_tiled64_int8_quantize`).
#[inline]
#[allow(dead_code)]
pub fn tiled64_int8_quantize(x: &MxArray) -> Result<Option<(MxArray, MxArray)>> {
    let (mut xq, mut x_sa) = (std::ptr::null_mut(), std::ptr::null_mut());
    let ok = unsafe { sys::mlx_qwen4_tiled64_int8_quantize(x.as_raw_ptr(), &mut xq, &mut x_sa) };
    if !ok {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(xq, "Qwen4 Tiled64 INT8 xq")?,
        MxArray::from_handle(x_sa, "Qwen4 Tiled64 INT8 x_sa")?,
    )))
}

/// Pre-quantized INT8-activation Tiled64 Q8_0 prefill GEMM
/// (`mlx_qwen4_tiled64_q8_prefill_int8`).
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn tiled64_q8_prefill_int8(
    xq: &MxArray,
    x_sa: &MxArray,
    plane0: &MxArray,
    meta: &MxArray,
    aux: Option<&MxArray>,
    rows: usize,
    epilogue: i32,
    out_ndim: i32,
) -> Result<Option<MxArray>> {
    let aux_ptr = aux.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let raw = unsafe {
        sys::mlx_qwen4_tiled64_q8_prefill_int8(
            xq.as_raw_ptr(),
            x_sa.as_raw_ptr(),
            plane0.as_raw_ptr(),
            meta.as_raw_ptr(),
            aux_ptr,
            rows as i32,
            epilogue,
            out_ndim,
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 Tiled64 Q8 prefill INT8").map(Some)
    }
}

/// Unified Tiled64 Q8_0 linear primitive across all regimes (`M = 1..=2` column GEMV,
/// `M = 3..=64` NAX/SIMD tiled, `M > 64` INT8-act NAX/SIMD) with fused epilogue
/// (`0 = plain`, `1 = silu_div4`, `2 = swiglu`, `3 = hcmix`).
#[inline]
#[allow(dead_code)]
pub fn tiled64_q8_linear(
    x: &MxArray,
    plane0: &MxArray,
    meta: &MxArray,
    aux: Option<&MxArray>,
    epilogue: i32,
) -> Result<Option<MxArray>> {
    let aux_ptr = aux.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let raw = unsafe {
        sys::mlx_qwen4_tiled64_q8_linear(
            x.as_raw_ptr(),
            plane0.as_raw_ptr(),
            meta.as_raw_ptr(),
            aux_ptr,
            epilogue,
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 Tiled64 Q8 linear").map(Some)
    }
}

/// Single-dispatch fused `hc_down` (row-major Q8_0 or Tiled64 Q8_0) + optional BF16
/// `hc_inject` (`2 * sigmoid(w * post_scale)`) (`mlx_qwen4_hc_down_inject_fused`).
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn hc_down_inject_fused(
    x: &MxArray,
    w_down: &MxArray,
    scales_down: &MxArray,
    biases_down: Option<&MxArray>,
    is_tiled64: bool,
    w_inject: Option<&MxArray>,
    post_scale: f32,
) -> Result<Option<(MxArray, Option<MxArray>)>> {
    let b_ptr = biases_down.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let inj_ptr = w_inject.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_down: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_inject: *mut sys::mlx_array = std::ptr::null_mut();
    let out_inject_ptr = if w_inject.is_some() {
        &mut out_inject as *mut *mut sys::mlx_array
    } else {
        std::ptr::null_mut()
    };
    let ok = unsafe {
        sys::mlx_qwen4_hc_down_inject_fused(
            x.as_raw_ptr(),
            w_down.as_raw_ptr(),
            scales_down.as_raw_ptr(),
            b_ptr,
            is_tiled64,
            inj_ptr,
            post_scale,
            &mut out_down,
            out_inject_ptr,
        )
    };
    if !ok {
        return Ok(None);
    }
    let down = MxArray::from_handle(out_down, "Qwen4 hc_down_inject out_down")?;
    let inject = if out_inject.is_null() {
        None
    } else {
        Some(MxArray::from_handle(
            out_inject,
            "Qwen4 hc_down_inject out_inject",
        )?)
    };
    Ok(Some((down, inject)))
}

/// Output bundle returned by [`inject_norm_hc_down_inject`].
pub struct FusedDecodeHcOutput {
    pub stream: Option<MxArray>,
    pub normed: MxArray,
    pub down: MxArray,
    pub inject_out: Option<MxArray>,
}

/// Single-dispatch decode (`M == 1`) fused `inject_norm` + `hc_down` (Tiled64
/// or row-major Q8_0) + optional BF16 `hc_inject` (`mlx_qwen4_inject_norm_hc_down_inject`).
///
/// Keeps `normed` in threadgroup SRAM across Phase 1 -> Phase 2 while writing
/// `normed` (needed by `hyper_up`) and optional `stream` once from TG 0.
/// 0-ULP bit-identical to `inject_norm_opt` + `hc_down_inject_fused`.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn inject_norm_hc_down_inject(
    x: &MxArray,
    branch_gate: Option<(&MxArray, &MxArray)>,
    norm_w: &MxArray,
    eps: f64,
    w_down: &MxArray,
    scales_down: &MxArray,
    biases_down: Option<&MxArray>,
    is_tiled64: bool,
    w_inject: Option<&MxArray>,
    post_scale: f32,
) -> Result<Option<FusedDecodeHcOutput>> {
    let (branch_ptr, prev_inj_ptr) = match branch_gate {
        Some((branch, gate)) => (branch.as_raw_ptr(), gate.as_raw_ptr()),
        None => (std::ptr::null_mut(), std::ptr::null_mut()),
    };
    let b_ptr = biases_down.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let inj_ptr = w_inject.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_stream: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_normed: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_down: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_inject: *mut sys::mlx_array = std::ptr::null_mut();
    let out_stream_ptr = if branch_gate.is_some() {
        &mut out_stream as *mut *mut sys::mlx_array
    } else {
        std::ptr::null_mut()
    };
    let out_inject_ptr = if w_inject.is_some() {
        &mut out_inject as *mut *mut sys::mlx_array
    } else {
        std::ptr::null_mut()
    };
    let ok = unsafe {
        sys::mlx_qwen4_inject_norm_hc_down_inject(
            x.as_raw_ptr(),
            branch_ptr,
            prev_inj_ptr,
            norm_w.as_raw_ptr(),
            eps,
            w_down.as_raw_ptr(),
            scales_down.as_raw_ptr(),
            b_ptr,
            is_tiled64,
            inj_ptr,
            post_scale,
            out_stream_ptr,
            &mut out_normed,
            &mut out_down,
            out_inject_ptr,
        )
    };
    if !ok {
        return Ok(None);
    }
    let stream = if out_stream.is_null() {
        None
    } else {
        Some(MxArray::from_handle(
            out_stream,
            "Qwen4 inject_norm_hc_down_inject stream",
        )?)
    };
    let normed = MxArray::from_handle(out_normed, "Qwen4 inject_norm_hc_down_inject normed")?;
    let down = MxArray::from_handle(out_down, "Qwen4 inject_norm_hc_down_inject down")?;
    let inject_out = if out_inject.is_null() {
        None
    } else {
        Some(MxArray::from_handle(
            out_inject,
            "Qwen4 inject_norm_hc_down_inject inject",
        )?)
    };
    Ok(Some(FusedDecodeHcOutput {
        stream,
        normed,
        down,
        inject_out,
    }))
}

/// Fused elementwise `2 * sigmoid(bf16(w * inv_hc))` (`mlx_qwen4_hc_inject_scale_bf16`).
#[inline]
#[allow(dead_code)]
pub(crate) fn hc_inject_scale_bf16(w: &MxArray, inv_hc: f32) -> Result<Option<MxArray>> {
    let raw = unsafe { sys::mlx_qwen4_hc_inject_scale_bf16(w.as_raw_ptr(), inv_hc) };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 hc_inject_scale_bf16").map(Some)
    }
}

/// Gate buffer layout modes for gated paged QSA attention.
#[allow(dead_code)]
pub const PAGED_QSA_GATE_INTERLEAVED_QG: i32 = 0;
#[allow(dead_code)]
pub(crate) const PAGED_QSA_GATE_PACKED: i32 = 1;

/// AOT batched paged QSA attention with fused `sigmoid(gate)` epilogue emitting
/// token-major BF16 `[1, total_rows, num_q_heads * head_dim]` directly for `o_proj`
/// (`mlx_qwen4_paged_qsa_attention_gated_batch`).
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn paged_qsa_attention_gated_batch(
    queries: &MxArray,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: &MxArray,
    v_scales: &MxArray,
    block_tables: &MxArray,
    row_to_lane: &MxArray,
    query_ends: &MxArray,
    selected_blocks: &MxArray,
    dense_mode: &MxArray,
    scale: f32,
    page_size: usize,
    block_size: usize,
    gate_buf: &MxArray,
    gate_mode: i32,
) -> Result<Option<MxArray>> {
    #[cfg(any(test, feature = "test-hooks"))]
    if FORCE_PAGED_QSA_BATCH_DECLINE.with(std::cell::Cell::get) {
        return Ok(None);
    }
    let raw = unsafe {
        sys::mlx_qwen4_paged_qsa_attention_gated_batch(
            queries.as_raw_ptr(),
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            k_scales.as_raw_ptr(),
            v_scales.as_raw_ptr(),
            block_tables.as_raw_ptr(),
            row_to_lane.as_raw_ptr(),
            query_ends.as_raw_ptr(),
            selected_blocks.as_raw_ptr(),
            dense_mode.as_raw_ptr(),
            scale,
            page_size as i32,
            block_size as i32,
            gate_buf.as_raw_ptr(),
            gate_mode,
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 batched paged QSA gated attention").map(Some)
    }
}

/// AOT batched paged QSA tree attention with fused `sigmoid(gate)` epilogue emitting
/// token-major BF16 `[1, total_rows, num_q_heads * head_dim]`
/// (`mlx_qwen4_paged_qsa_attention_tree_gated_batch`).
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn paged_qsa_attention_tree_gated_batch(
    queries: &MxArray,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: &MxArray,
    v_scales: &MxArray,
    block_tables: &MxArray,
    row_to_lane: &MxArray,
    query_ends: &MxArray,
    selected_blocks: &MxArray,
    dense_mode: &MxArray,
    tree_ancestors: &MxArray,
    tree_anchors: &MxArray,
    scale: f32,
    page_size: usize,
    block_size: usize,
    max_active_tokens: usize,
    gate_buf: &MxArray,
    gate_mode: i32,
) -> Result<Option<MxArray>> {
    #[cfg(any(test, feature = "test-hooks"))]
    if FORCE_PAGED_QSA_BATCH_DECLINE.with(std::cell::Cell::get) {
        return Ok(None);
    }
    let raw = unsafe {
        sys::mlx_qwen4_paged_qsa_attention_tree_gated_batch(
            queries.as_raw_ptr(),
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            k_scales.as_raw_ptr(),
            v_scales.as_raw_ptr(),
            block_tables.as_raw_ptr(),
            row_to_lane.as_raw_ptr(),
            query_ends.as_raw_ptr(),
            selected_blocks.as_raw_ptr(),
            dense_mode.as_raw_ptr(),
            tree_ancestors.as_raw_ptr(),
            tree_anchors.as_raw_ptr(),
            scale,
            page_size as i32,
            block_size as i32,
            max_active_tokens as i32,
            gate_buf.as_raw_ptr(),
            gate_mode,
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 batched paged QSA tree gated attention").map(Some)
    }
}

/// Weight format IDs for [`prefill_moe_fused`] (matches `qwen4_moe_prefill_abi.h`).
#[allow(dead_code)]
pub(crate) const PREFILL_MOE_FMT_AUTO: i32 = -1;
#[allow(dead_code)]
pub const PREFILL_MOE_FMT_Q4K: i32 = 0;
#[allow(dead_code)]
pub const PREFILL_MOE_FMT_Q5K: i32 = 1;
#[allow(dead_code)]
pub const PREFILL_MOE_FMT_Q6K: i32 = 2;
#[allow(dead_code)]
pub(crate) const PREFILL_MOE_FMT_AFFINE_Q4_G32: i32 = 3;
#[allow(dead_code)]
pub(crate) const PREFILL_MOE_FMT_AFFINE_Q5_G32: i32 = 4;
#[allow(dead_code)]
pub const PREFILL_MOE_FMT_AFFINE_Q8_G32: i32 = 5;
#[allow(dead_code)]
pub(crate) const PREFILL_MOE_FMT_AFFINE_Q4_G64: i32 = 6;
#[allow(dead_code)]
pub(crate) const PREFILL_MOE_FMT_AFFINE_Q5_G64: i32 = 7;
#[allow(dead_code)]
pub(crate) const PREFILL_MOE_FMT_AFFINE_Q8_G64: i32 = 8;
#[allow(dead_code)]
pub(crate) const PREFILL_MOE_FMT_Q8_0_SYM_G32: i32 = 9;

/// Optional unified shared-expert inputs for [`prefill_moe_fused`].
#[allow(dead_code)]
pub struct PrefillMoeSharedInputs<'a> {
    pub gate_w: &'a MxArray,
    pub gate_s: &'a MxArray,
    pub gate_b: Option<&'a MxArray>,
    pub up_w: Option<&'a MxArray>,
    pub up_s: Option<&'a MxArray>,
    pub up_b: Option<&'a MxArray>,
    pub down_w: &'a MxArray,
    pub down_s: &'a MxArray,
    pub down_b: Option<&'a MxArray>,
    pub shared_gate_logit: Option<&'a MxArray>,
    pub gu_fmt: i32,
    pub dn_fmt: i32,
}

/// Inputs for [`prefill_moe_fused`] (`mlx_qwen4_prefill_moe_fused`).
#[allow(dead_code)]
pub struct PrefillMoeFusedInputs<'a> {
    pub x: &'a MxArray,
    pub route_indices: &'a MxArray,
    pub route_weights: &'a MxArray,
    pub slot_table: Option<&'a MxArray>,
    pub routed_gate_w: &'a MxArray,
    pub routed_gate_s: &'a MxArray,
    pub routed_gate_b: Option<&'a MxArray>,
    pub routed_up_w: Option<&'a MxArray>,
    pub routed_up_s: Option<&'a MxArray>,
    pub routed_up_b: Option<&'a MxArray>,
    pub routed_down_w: &'a MxArray,
    pub routed_down_s: &'a MxArray,
    pub routed_down_b: Option<&'a MxArray>,
    pub shared: Option<PrefillMoeSharedInputs<'a>>,
    pub num_experts: usize,
    pub top_k: usize,
    pub routed_gu_fmt: i32,
    pub routed_dn_fmt: i32,
}

/// AOT 4-stage indirect unified MoE prefill (`mlx_qwen4_prefill_moe_fused`).
#[inline]
#[allow(dead_code)]
pub fn prefill_moe_fused(args: &PrefillMoeFusedInputs<'_>) -> Result<Option<MxArray>> {
    let opt = |a: Option<&MxArray>| a.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let (sg_w, sg_s, sg_b, su_w, su_s, su_b, sd_w, sd_s, sd_b, sg_logit, s_gu_fmt, s_dn_fmt) =
        match &args.shared {
            Some(sh) => (
                sh.gate_w.as_raw_ptr(),
                sh.gate_s.as_raw_ptr(),
                opt(sh.gate_b),
                opt(sh.up_w),
                opt(sh.up_s),
                opt(sh.up_b),
                sh.down_w.as_raw_ptr(),
                sh.down_s.as_raw_ptr(),
                opt(sh.down_b),
                opt(sh.shared_gate_logit),
                sh.gu_fmt,
                sh.dn_fmt,
            ),
            None => (
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                PREFILL_MOE_FMT_AUTO,
                PREFILL_MOE_FMT_AUTO,
            ),
        };
    let ptrs: [*mut sys::mlx_array; 23] = [
        args.x.as_raw_ptr(),
        args.route_indices.as_raw_ptr(),
        args.route_weights.as_raw_ptr(),
        opt(args.slot_table),
        args.routed_gate_w.as_raw_ptr(),
        args.routed_gate_s.as_raw_ptr(),
        opt(args.routed_gate_b),
        opt(args.routed_up_w),
        opt(args.routed_up_s),
        opt(args.routed_up_b),
        args.routed_down_w.as_raw_ptr(),
        args.routed_down_s.as_raw_ptr(),
        opt(args.routed_down_b),
        sg_w,
        sg_s,
        sg_b,
        su_w,
        su_s,
        su_b,
        sd_w,
        sd_s,
        sd_b,
        sg_logit,
    ];
    let raw = unsafe {
        sys::mlx_qwen4_prefill_moe_fused(
            ptrs.as_ptr(),
            ptrs.len(),
            args.num_experts as i32,
            args.top_k as i32,
            args.routed_gu_fmt,
            args.routed_dn_fmt,
            s_gu_fmt,
            s_dn_fmt,
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 prefill MoE fused").map(Some)
    }
}

/// Single-dispatch tree-aware PLE gate + dilated causal conv + optional residual add
/// (`mlx_qwen4_ple_gate_conv_tree_metal`).
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn ple_gate_conv_tree_metal(
    x: &MxArray,
    key: &MxArray,
    value: &MxArray,
    norm_key_w: &MxArray,
    norm_query_w: &MxArray,
    norm_conv_w: &MxArray,
    conv_w: &MxArray,
    history: Option<&MxArray>,
    parent_idx: &MxArray,
    kernel_size: usize,
    dilation: usize,
    eps: f32,
    weight_offset: f32,
    fuse_residual: bool,
    emit_conv_in: bool,
) -> Result<Option<(MxArray, Option<MxArray>)>> {
    let hist_ptr = history.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_x: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_conv_in: *mut sys::mlx_array = std::ptr::null_mut();
    let out_conv_ptr = if emit_conv_in {
        &mut out_conv_in as *mut *mut sys::mlx_array
    } else {
        std::ptr::null_mut()
    };
    let ok = unsafe {
        sys::mlx_qwen4_ple_gate_conv_tree_metal(
            x.as_raw_ptr(),
            key.as_raw_ptr(),
            value.as_raw_ptr(),
            norm_key_w.as_raw_ptr(),
            norm_query_w.as_raw_ptr(),
            norm_conv_w.as_raw_ptr(),
            conv_w.as_raw_ptr(),
            hist_ptr,
            parent_idx.as_raw_ptr(),
            kernel_size as i32,
            dilation as i32,
            eps,
            weight_offset,
            fuse_residual,
            &mut out_x,
            out_conv_ptr,
        )
    };
    if !ok {
        return Ok(None);
    }
    let x_arr = MxArray::from_handle(out_x, "Qwen4 tree PLE out_x")?;
    let conv_in_arr = if out_conv_in.is_null() {
        None
    } else {
        Some(MxArray::from_handle(
            out_conv_in,
            "Qwen4 tree PLE out_conv_in",
        )?)
    };
    Ok(Some((x_arr, conv_in_arr)))
}

/// AOT Metal indexed Q/K RMSNorm + partial RoPE + Q staging + arbitrary `slot_mapping`
/// KV pool store (`mlx_qwen4_sparse_qsa_qkv_prep_store_indexed`).
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn sparse_qsa_qkv_prep_store_indexed(
    qg: &MxArray,
    k_in: &MxArray,
    v_in: &MxArray,
    q_norm_w: &MxArray,
    k_norm_w: &MxArray,
    positions: Option<&MxArray>,
    cos_tbl: Option<&MxArray>,
    sin_tbl: Option<&MxArray>,
    slot_mapping: &MxArray,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    page_size: usize,
    rope_dims: usize,
    rope_theta: f32,
    eps: f32,
    weight_offset: f32,
) -> Result<Option<SparseQsaPrepOutputs>> {
    let opt = |a: Option<&MxArray>| a.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let (mut out_q, mut out_kp, mut out_vp, mut out_ks, mut out_vs) = (
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
    );
    let ok = unsafe {
        sys::mlx_qwen4_sparse_qsa_qkv_prep_store_indexed(
            qg.as_raw_ptr(),
            k_in.as_raw_ptr(),
            v_in.as_raw_ptr(),
            q_norm_w.as_raw_ptr(),
            k_norm_w.as_raw_ptr(),
            opt(positions),
            opt(cos_tbl),
            opt(sin_tbl),
            slot_mapping.as_raw_ptr(),
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            opt(k_scales),
            opt(v_scales),
            page_size as i32,
            rope_dims as i32,
            rope_theta,
            eps,
            weight_offset,
            &mut out_q,
            &mut out_kp,
            &mut out_vp,
            &mut out_ks,
            &mut out_vs,
        )
    };
    if !ok {
        return Ok(None);
    }
    let k_scales = if out_ks.is_null() {
        None
    } else {
        Some(MxArray::from_handle(
            out_ks,
            "Qwen4 indexed QSA prep k_scales",
        )?)
    };
    let v_scales = if out_vs.is_null() {
        None
    } else {
        Some(MxArray::from_handle(
            out_vs,
            "Qwen4 indexed QSA prep v_scales",
        )?)
    };
    Ok(Some(SparseQsaPrepOutputs {
        q_staged: MxArray::from_handle(out_q, "Qwen4 indexed QSA prep q_staged")?,
        k_pool: MxArray::from_handle(out_kp, "Qwen4 indexed QSA prep k_pool")?,
        v_pool: MxArray::from_handle(out_vp, "Qwen4 indexed QSA prep v_pool")?,
        k_scales,
        v_scales,
    }))
}

/// Fused block-indexer Q RMSNorm + partial RoPE (`mlx_qwen4_block_indexer_q_prep`),
/// returning BF16 `[rows, num_heads, head_dim]`.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn block_indexer_q_prep(
    iq_raw: &MxArray,
    q_norm_w: &MxArray,
    positions: Option<&MxArray>,
    cos_tbl: Option<&MxArray>,
    sin_tbl: Option<&MxArray>,
    num_heads: usize,
    base_pos: i32,
    rope_dims: usize,
    rope_theta: f32,
    eps: f32,
    weight_offset: f32,
) -> Result<Option<MxArray>> {
    let opt = |a: Option<&MxArray>| a.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let raw = unsafe {
        sys::mlx_qwen4_block_indexer_q_prep(
            iq_raw.as_raw_ptr(),
            q_norm_w.as_raw_ptr(),
            opt(positions),
            opt(cos_tbl),
            opt(sin_tbl),
            num_heads as i32,
            base_pos,
            rope_dims as i32,
            rope_theta,
            eps,
            weight_offset,
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 block indexer Q prep").map(Some)
    }
}

/// Fused block-indexer K mean-pool over `ratio` tokens + RMSNorm + partial RoPE +
/// optional paged index-plane scatter (`mlx_qwen4_block_indexer_k_pool_store`).
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn block_indexer_k_pool_store(
    k_rows: &MxArray,
    row_indices: Option<&MxArray>,
    k_norm_w: &MxArray,
    block_start_pos: Option<&MxArray>,
    cos_tbl: Option<&MxArray>,
    sin_tbl: Option<&MxArray>,
    block_slots: Option<&MxArray>,
    index_plane: Option<&MxArray>,
    num_blocks: usize,
    ratio: usize,
    base_pos: i32,
    rope_dims: usize,
    rope_theta: f32,
    eps: f32,
    weight_offset: f32,
    emit_keys: bool,
) -> Result<Option<(Option<MxArray>, Option<MxArray>)>> {
    let opt = |a: Option<&MxArray>| a.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_keys: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_plane: *mut sys::mlx_array = std::ptr::null_mut();
    let out_keys_ptr = if emit_keys {
        &mut out_keys as *mut *mut sys::mlx_array
    } else {
        std::ptr::null_mut()
    };
    let out_plane_ptr = if index_plane.is_some() {
        &mut out_plane as *mut *mut sys::mlx_array
    } else {
        std::ptr::null_mut()
    };
    let ok = unsafe {
        sys::mlx_qwen4_block_indexer_k_pool_store(
            k_rows.as_raw_ptr(),
            opt(row_indices),
            k_norm_w.as_raw_ptr(),
            opt(block_start_pos),
            opt(cos_tbl),
            opt(sin_tbl),
            opt(block_slots),
            opt(index_plane),
            num_blocks as i32,
            ratio as i32,
            base_pos,
            rope_dims as i32,
            rope_theta,
            eps,
            weight_offset,
            out_keys_ptr,
            out_plane_ptr,
        )
    };
    if !ok {
        return Ok(None);
    }
    let keys = if out_keys.is_null() {
        None
    } else {
        Some(MxArray::from_handle(
            out_keys,
            "Qwen4 block indexer K pool keys",
        )?)
    };
    let plane = if out_plane.is_null() {
        None
    } else {
        Some(MxArray::from_handle(
            out_plane,
            "Qwen4 block indexer K pool plane",
        )?)
    };
    Ok(Some((keys, plane)))
}

/// Fused block-indexer K mean-pool over `ratio` tokens + RMSNorm + partial RoPE +
/// optional paged index-plane scatter with up to 3 prepended `[1, D]` BF16 tail
/// rows (`mlx_qwen4_block_indexer_k_pool_store_tail`), eliminating
/// `MxArray::concatenate_many([pre_index_tail..., ik_rows])`.
///
/// Returns `Ok(None)` when `tails.len() > 3` or when the C++/Metal entrypoint
/// rejects the call (e.g., stale metallib missing
/// `qwen4_block_indexer_k_pool_store_tail`, non-BF16 inputs, or shape mismatch)
/// so callers fall back seamlessly to `concatenate_many` +
/// `block_indexer_k_pool_store`.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn block_indexer_k_pool_store_tail(
    k_rows: &MxArray,
    tails: &[&MxArray],
    row_indices: Option<&MxArray>,
    k_norm_w: &MxArray,
    block_start_pos: Option<&MxArray>,
    cos_tbl: Option<&MxArray>,
    sin_tbl: Option<&MxArray>,
    block_slots: Option<&MxArray>,
    index_plane: Option<&MxArray>,
    num_blocks: usize,
    ratio: usize,
    base_pos: i32,
    rope_dims: usize,
    rope_theta: f32,
    eps: f32,
    weight_offset: f32,
    emit_keys: bool,
) -> Result<Option<(Option<MxArray>, Option<MxArray>)>> {
    if tails.len() > 3 {
        return Ok(None);
    }
    let (Ok(num_blocks_i32), Ok(ratio_i32), Ok(rope_dims_i32)) = (
        i32::try_from(num_blocks),
        i32::try_from(ratio),
        i32::try_from(rope_dims),
    ) else {
        return Ok(None);
    };
    let opt = |a: Option<&MxArray>| a.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let tail0 = tails
        .first()
        .map_or(std::ptr::null_mut(), |a| a.as_raw_ptr());
    let tail1 = tails
        .get(1)
        .map_or(std::ptr::null_mut(), |a| a.as_raw_ptr());
    let tail2 = tails
        .get(2)
        .map_or(std::ptr::null_mut(), |a| a.as_raw_ptr());
    let mut out_keys: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_plane: *mut sys::mlx_array = std::ptr::null_mut();
    let out_keys_ptr = if emit_keys {
        &mut out_keys as *mut *mut sys::mlx_array
    } else {
        std::ptr::null_mut()
    };
    let out_plane_ptr = if index_plane.is_some() {
        &mut out_plane as *mut *mut sys::mlx_array
    } else {
        std::ptr::null_mut()
    };
    let ok = unsafe {
        sys::mlx_qwen4_block_indexer_k_pool_store_tail(
            k_rows.as_raw_ptr(),
            tail0,
            tail1,
            tail2,
            tails.len() as i32,
            opt(row_indices),
            k_norm_w.as_raw_ptr(),
            opt(block_start_pos),
            opt(cos_tbl),
            opt(sin_tbl),
            opt(block_slots),
            opt(index_plane),
            num_blocks_i32,
            ratio_i32,
            base_pos,
            rope_dims_i32,
            rope_theta,
            eps,
            weight_offset,
            out_keys_ptr,
            out_plane_ptr,
        )
    };
    if !ok {
        return Ok(None);
    }
    let keys = if out_keys.is_null() {
        None
    } else {
        Some(MxArray::from_handle(
            out_keys,
            "Qwen4 block indexer K pool keys",
        )?)
    };
    let plane = if out_plane.is_null() {
        None
    } else {
        Some(MxArray::from_handle(
            out_plane,
            "Qwen4 block indexer K pool plane",
        )?)
    };
    Ok(Some((keys, plane)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accelerator::{ActiveBackend, active_backend};
    use crate::kernels::qwen4::tests::{Rng, bf16_array, f32_to_bf16_bits};

    fn metal_available() -> bool {
        active_backend() == ActiveBackend::MetalGpu
    }

    fn assert_bf16_bit_exact(label: &str, got: &MxArray, want: &MxArray) {
        assert_eq!(
            got.shape().unwrap().as_ref(),
            want.shape().unwrap().as_ref(),
            "{label}: shape mismatch"
        );
        got.eval();
        want.eval();
        let got_bits = got.to_uint16_native().unwrap();
        let want_bits = want.to_uint16_native().unwrap();
        assert!(!got_bits.is_empty(), "{label}: empty output");
        assert!(
            got_bits.iter().any(|&b| (b & 0x7fff) != 0),
            "{label}: output is all zero"
        );
        for (idx, &b) in got_bits.iter().enumerate() {
            assert_ne!(
                b & 0x7f80,
                0x7f80,
                "{label}: non-finite bf16 bit pattern 0x{b:04x} at index {idx}"
            );
        }
        if got_bits != want_bits {
            let first = got_bits
                .iter()
                .zip(want_bits.iter())
                .position(|(a, b)| a != b)
                .unwrap();
            let mismatches = got_bits
                .iter()
                .zip(want_bits.iter())
                .filter(|(a, b)| a != b)
                .count();
            panic!(
                "{label}: BF16 bit mismatch ({mismatches}/{} elems); first at {first}: got=0x{:04x} want=0x{:04x}",
                got_bits.len(),
                got_bits[first],
                want_bits[first]
            );
        }
    }

    /// Build a deterministic non-identity permuted page table (`table[i] != i` for all `i`)
    /// picking `logical_pages` distinct physical pages from `0..pool_blocks`.
    fn make_permuted_block_table(
        rng: &mut Rng,
        logical_pages: usize,
        pool_blocks: usize,
    ) -> Vec<i32> {
        assert!(pool_blocks >= logical_pages && pool_blocks >= 2);
        let mut perm: Vec<i32> = (0..pool_blocks as i32).collect();
        for i in (1..pool_blocks).rev() {
            let j = (rng.next_u32() as usize) % (i + 1);
            perm.swap(i, j);
        }
        // Guarantee non-identity at every mapped index so any page_idx bug hits wrong data.
        for i in 0..logical_pages {
            if perm[i] == i as i32 {
                let swap_idx = (i + 1) % pool_blocks;
                perm.swap(i, swap_idx);
            }
        }
        perm.truncate(logical_pages);
        assert!(
            perm.iter().enumerate().any(|(i, &p)| p != i as i32),
            "block table must be non-identity"
        );
        perm
    }

    struct PagedPool {
        k_pool: MxArray,
        v_pool: MxArray,
        k_scales: Option<MxArray>,
        v_scales: Option<MxArray>,
    }

    /// Allocate a fresh contiguous paged KV pool initialized with finite non-zero poison values
    /// so any mis-indexed page or offset read immediately diverges.
    fn alloc_poisoned_pool(
        pool_blocks: usize,
        kv_heads: usize,
        page_size: usize,
        head_dim: usize,
        is_int8: bool,
    ) -> PagedPool {
        let pool_shape = [
            pool_blocks as i64,
            kv_heads as i64,
            page_size as i64,
            head_dim as i64,
        ];
        let elems = pool_blocks * kv_heads * page_size * head_dim;
        if is_int8 {
            let scale_shape = [pool_blocks as i64, kv_heads as i64, page_size as i64];
            let scale_elems = pool_blocks * kv_heads * page_size;
            PagedPool {
                k_pool: MxArray::from_int8(&vec![41i8; elems], &pool_shape).unwrap(),
                v_pool: MxArray::from_int8(&vec![-37i8; elems], &pool_shape).unwrap(),
                k_scales: Some(
                    MxArray::from_float32(&vec![0.25f32; scale_elems], &scale_shape).unwrap(),
                ),
                v_scales: Some(
                    MxArray::from_float32(&vec![0.3125f32; scale_elems], &scale_shape).unwrap(),
                ),
            }
        } else {
            let k_poison = f32_to_bf16_bits(0.75);
            let v_poison = f32_to_bf16_bits(-0.625);
            PagedPool {
                k_pool: MxArray::from_bfloat16(&vec![k_poison; elems], &pool_shape).unwrap(),
                v_pool: MxArray::from_bfloat16(&vec![v_poison; elems], &pool_shape).unwrap(),
                k_scales: None,
                v_scales: None,
            }
        }
    }

    fn make_cos_sin(base: usize, rows: usize, rope_dims: usize, theta: f64) -> (MxArray, MxArray) {
        let half = rope_dims / 2;
        let mut cos_vals = Vec::with_capacity(rows * half);
        let mut sin_vals = Vec::with_capacity(rows * half);
        for t in 0..rows {
            let pos = (base + t) as f64;
            for j in 0..half {
                let inv_freq = theta.powf(-(2.0 * j as f64) / (rope_dims as f64));
                let angle = (pos * inv_freq) as f32;
                cos_vals.push(angle.cos());
                sin_vals.push(angle.sin());
            }
        }
        let shape = [rows as i64, half as i64];
        (bf16_array(&cos_vals, &shape), bf16_array(&sin_vals, &shape))
    }

    fn make_qkv_inputs(
        rng: &mut Rng,
        rows: usize,
        num_q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> (MxArray, MxArray, MxArray) {
        let qg_vals: Vec<f32> = (0..rows * num_q_heads * 2 * head_dim)
            .map(|_| rng.uniform(-1.25, 1.25))
            .collect();
        let k_vals: Vec<f32> = (0..rows * kv_heads * head_dim)
            .map(|_| rng.uniform(-1.25, 1.25))
            .collect();
        let v_vals: Vec<f32> = (0..rows * kv_heads * head_dim)
            .map(|_| rng.uniform(-1.25, 1.25))
            .collect();
        (
            bf16_array(
                &qg_vals,
                &[1, rows as i64, (num_q_heads * 2 * head_dim) as i64],
            ),
            bf16_array(&k_vals, &[1, rows as i64, (kv_heads * head_dim) as i64]),
            bf16_array(&v_vals, &[1, rows as i64, (kv_heads * head_dim) as i64]),
        )
    }

    /// Build realistic per-row sorted ascending `selected` `[rows, topk]` and `query_ends` `[rows]`
    /// covering both prefix and chunk blocks across multiple 4-token and 32-token page boundaries.
    fn make_sparse_selection(
        rng: &mut Rng,
        base: usize,
        rows: usize,
        ratio: usize,
        topk: usize,
    ) -> (MxArray, MxArray) {
        let mut selected = vec![-1i32; rows * topk];
        let mut query_ends = vec![0i32; rows];
        for r in 0..rows {
            let qe = base + r + 1;
            query_ends[r] = qe as i32;
            let num_complete = qe / ratio;
            if num_complete == 0 {
                continue;
            }
            let mut picks: Vec<i32> = Vec::with_capacity(topk);
            picks.push(0);
            picks.push((num_complete - 1) as i32);
            if num_complete > 2 {
                picks.push((num_complete / 2) as i32);
            }
            while picks.len() < topk.min(num_complete) {
                let candidate = (rng.next_u32() as usize % num_complete) as i32;
                if !picks.contains(&candidate) {
                    picks.push(candidate);
                }
            }
            picks.sort_unstable();
            picks.dedup();
            for (j, &blk) in picks.iter().take(topk).enumerate() {
                selected[r * topk + j] = blk;
            }
        }
        (
            MxArray::from_int32(&selected, &[rows as i64, topk as i64]).unwrap(),
            MxArray::from_int32(&query_ends, &[rows as i64]).unwrap(),
        )
    }

    #[test]
    fn sparse_qsa_page_size_4_matches_page_size_32_bit_exact() {
        if !metal_available() {
            return;
        }
        const KV_HEADS: usize = 2;
        const HEAD_DIM: usize = 256;
        const ROPE_DIMS: usize = 64;
        const RATIO: usize = 4;
        const EPS: f32 = 1e-6;
        const ROPE_THETA: f32 = 1_000_000.0;
        const SCALE: f32 = 0.0625; // 1 / sqrt(256)
        const ROWS: usize = 64;
        const DECODE_ROWS: usize = 6;
        const TOPK: usize = 8;

        let mut rng = Rng::new(0x05A4_0032);
        let dummy_scale = MxArray::from_float32(&[1.0f32], &[1]).unwrap();

        for &num_q_heads in &[16usize, 24] {
            let group = num_q_heads / KV_HEADS;
            for &is_int8 in &[true, false] {
                assert!(
                    sparse_qsa_prefill_supported(num_q_heads as i32, is_int8),
                    "sparse_qsa_prefill_supported({num_q_heads}, {is_int8}) must be true on Metal"
                );
                let qnw_vals: Vec<f32> = (0..HEAD_DIM).map(|_| rng.uniform(0.5, 1.5)).collect();
                let knw_vals: Vec<f32> = (0..HEAD_DIM).map(|_| rng.uniform(0.5, 1.5)).collect();
                let q_norm_w = MxArray::from_float32(&qnw_vals, &[HEAD_DIM as i64]).unwrap();
                let k_norm_w = MxArray::from_float32(&knw_vals, &[HEAD_DIM as i64]).unwrap();

                for &base in &[0usize, 37] {
                    let weight_offset = if base == 0 { 0.0f32 } else { 1.0f32 };
                    let tag = format!("H={num_q_heads} int8={is_int8} base={base}");
                    let total_with_decode = base + ROWS + DECODE_ROWS;

                    // Size both page tables to the exact same token capacity (`pages_32 * 32 == pages_4 * 4`)
                    // so `paged_qsa_attention_batch` chooses identical `k_splits` for both page sizes.
                    let pages_32 = total_with_decode.div_ceil(32);
                    let pages_4 = pages_32 * 8;
                    let pool_blocks_32 = pages_32 + 3;
                    let pool_blocks_4 = pages_4 + 9;

                    let bt_32_vec = make_permuted_block_table(&mut rng, pages_32, pool_blocks_32);
                    let bt_4_vec = make_permuted_block_table(&mut rng, pages_4, pool_blocks_4);
                    let bt_32 = MxArray::from_int32(&bt_32_vec, &[pages_32 as i64]).unwrap();
                    let bt_4 = MxArray::from_int32(&bt_4_vec, &[pages_4 as i64]).unwrap();

                    let mut pool_32 =
                        alloc_poisoned_pool(pool_blocks_32, KV_HEADS, 32, HEAD_DIM, is_int8);
                    let mut pool_4 =
                        alloc_poisoned_pool(pool_blocks_4, KV_HEADS, 4, HEAD_DIM, is_int8);

                    // Populate prefix `[0..base)` first when `base > 0`, crossing page & block boundaries.
                    if base > 0 {
                        let (qg_pre, k_pre, v_pre) =
                            make_qkv_inputs(&mut rng, base, num_q_heads, KV_HEADS, HEAD_DIM);
                        let (cos_pre, sin_pre) =
                            make_cos_sin(0, base, ROPE_DIMS, ROPE_THETA as f64);

                        let p32 = sparse_qsa_qkv_prep_store(
                            &qg_pre,
                            &k_pre,
                            &v_pre,
                            &q_norm_w,
                            &k_norm_w,
                            &cos_pre,
                            &sin_pre,
                            &bt_32,
                            &pool_32.k_pool,
                            &pool_32.v_pool,
                            pool_32.k_scales.as_ref(),
                            pool_32.v_scales.as_ref(),
                            0,
                            32,
                            ROPE_DIMS,
                            EPS,
                            weight_offset,
                        )
                        .unwrap()
                        .expect("prefix prep_store page_size=32");
                        let p4 = sparse_qsa_qkv_prep_store(
                            &qg_pre,
                            &k_pre,
                            &v_pre,
                            &q_norm_w,
                            &k_norm_w,
                            &cos_pre,
                            &sin_pre,
                            &bt_4,
                            &pool_4.k_pool,
                            &pool_4.v_pool,
                            pool_4.k_scales.as_ref(),
                            pool_4.v_scales.as_ref(),
                            0,
                            4,
                            ROPE_DIMS,
                            EPS,
                            weight_offset,
                        )
                        .unwrap()
                        .expect("prefix prep_store page_size=4");

                        assert_bf16_bit_exact(
                            &format!("{tag} prefix q_staged"),
                            &p4.q_staged,
                            &p32.q_staged,
                        );
                        pool_32 = PagedPool {
                            k_pool: p32.k_pool,
                            v_pool: p32.v_pool,
                            k_scales: p32.k_scales,
                            v_scales: p32.v_scales,
                        };
                        pool_4 = PagedPool {
                            k_pool: p4.k_pool,
                            v_pool: p4.v_pool,
                            k_scales: p4.k_scales,
                            v_scales: p4.v_scales,
                        };
                    }

                    // Main prefill chunk `[base .. base + ROWS)`.
                    let (qg, k_in, v_in) =
                        make_qkv_inputs(&mut rng, ROWS, num_q_heads, KV_HEADS, HEAD_DIM);
                    let (cos_tbl, sin_tbl) = make_cos_sin(base, ROWS, ROPE_DIMS, ROPE_THETA as f64);

                    let prep_32 = sparse_qsa_qkv_prep_store(
                        &qg,
                        &k_in,
                        &v_in,
                        &q_norm_w,
                        &k_norm_w,
                        &cos_tbl,
                        &sin_tbl,
                        &bt_32,
                        &pool_32.k_pool,
                        &pool_32.v_pool,
                        pool_32.k_scales.as_ref(),
                        pool_32.v_scales.as_ref(),
                        base,
                        32,
                        ROPE_DIMS,
                        EPS,
                        weight_offset,
                    )
                    .unwrap()
                    .expect("chunk prep_store page_size=32");
                    let prep_4 = sparse_qsa_qkv_prep_store(
                        &qg,
                        &k_in,
                        &v_in,
                        &q_norm_w,
                        &k_norm_w,
                        &cos_tbl,
                        &sin_tbl,
                        &bt_4,
                        &pool_4.k_pool,
                        &pool_4.v_pool,
                        pool_4.k_scales.as_ref(),
                        pool_4.v_scales.as_ref(),
                        base,
                        4,
                        ROPE_DIMS,
                        EPS,
                        weight_offset,
                    )
                    .unwrap()
                    .expect("chunk prep_store page_size=4");

                    assert_bf16_bit_exact(
                        &format!("{tag} chunk q_staged"),
                        &prep_4.q_staged,
                        &prep_32.q_staged,
                    );

                    let (sel, qe) = make_sparse_selection(&mut rng, base, ROWS, RATIO, TOPK);

                    // 1. Dense ungated
                    let dense_ug_32 = sparse_qsa_prefill(
                        &prep_32.q_staged,
                        &prep_32.k_pool,
                        &prep_32.v_pool,
                        prep_32.k_scales.as_ref(),
                        prep_32.v_scales.as_ref(),
                        &bt_32,
                        None,
                        None,
                        None,
                        base,
                        ROWS,
                        32,
                        RATIO,
                        SCALE,
                    )
                    .unwrap()
                    .expect("dense ungated page_size=32");
                    let dense_ug_4 = sparse_qsa_prefill(
                        &prep_4.q_staged,
                        &prep_4.k_pool,
                        &prep_4.v_pool,
                        prep_4.k_scales.as_ref(),
                        prep_4.v_scales.as_ref(),
                        &bt_4,
                        None,
                        None,
                        None,
                        base,
                        ROWS,
                        4,
                        RATIO,
                        SCALE,
                    )
                    .unwrap()
                    .expect("dense ungated page_size=4");
                    assert_bf16_bit_exact(
                        &format!("{tag} prefill dense ungated"),
                        &dense_ug_4,
                        &dense_ug_32,
                    );

                    // 2. Dense gated
                    let dense_g_32 = sparse_qsa_prefill(
                        &prep_32.q_staged,
                        &prep_32.k_pool,
                        &prep_32.v_pool,
                        prep_32.k_scales.as_ref(),
                        prep_32.v_scales.as_ref(),
                        &bt_32,
                        None,
                        None,
                        Some(&qg),
                        base,
                        ROWS,
                        32,
                        RATIO,
                        SCALE,
                    )
                    .unwrap()
                    .expect("dense gated page_size=32");
                    let dense_g_4 = sparse_qsa_prefill(
                        &prep_4.q_staged,
                        &prep_4.k_pool,
                        &prep_4.v_pool,
                        prep_4.k_scales.as_ref(),
                        prep_4.v_scales.as_ref(),
                        &bt_4,
                        None,
                        None,
                        Some(&qg),
                        base,
                        ROWS,
                        4,
                        RATIO,
                        SCALE,
                    )
                    .unwrap()
                    .expect("dense gated page_size=4");
                    assert_bf16_bit_exact(
                        &format!("{tag} prefill dense gated"),
                        &dense_g_4,
                        &dense_g_32,
                    );

                    // 3. Sparse ungated
                    let sparse_ug_32 = sparse_qsa_prefill(
                        &prep_32.q_staged,
                        &prep_32.k_pool,
                        &prep_32.v_pool,
                        prep_32.k_scales.as_ref(),
                        prep_32.v_scales.as_ref(),
                        &bt_32,
                        Some(&sel),
                        Some(&qe),
                        None,
                        base,
                        ROWS,
                        32,
                        RATIO,
                        SCALE,
                    )
                    .unwrap()
                    .expect("sparse ungated page_size=32");
                    let sparse_ug_4 = sparse_qsa_prefill(
                        &prep_4.q_staged,
                        &prep_4.k_pool,
                        &prep_4.v_pool,
                        prep_4.k_scales.as_ref(),
                        prep_4.v_scales.as_ref(),
                        &bt_4,
                        Some(&sel),
                        Some(&qe),
                        None,
                        base,
                        ROWS,
                        4,
                        RATIO,
                        SCALE,
                    )
                    .unwrap()
                    .expect("sparse ungated page_size=4");
                    assert_bf16_bit_exact(
                        &format!("{tag} prefill sparse ungated"),
                        &sparse_ug_4,
                        &sparse_ug_32,
                    );

                    // 4. Sparse gated
                    let sparse_g_32 = sparse_qsa_prefill(
                        &prep_32.q_staged,
                        &prep_32.k_pool,
                        &prep_32.v_pool,
                        prep_32.k_scales.as_ref(),
                        prep_32.v_scales.as_ref(),
                        &bt_32,
                        Some(&sel),
                        Some(&qe),
                        Some(&qg),
                        base,
                        ROWS,
                        32,
                        RATIO,
                        SCALE,
                    )
                    .unwrap()
                    .expect("sparse gated page_size=32");
                    let sparse_g_4 = sparse_qsa_prefill(
                        &prep_4.q_staged,
                        &prep_4.k_pool,
                        &prep_4.v_pool,
                        prep_4.k_scales.as_ref(),
                        prep_4.v_scales.as_ref(),
                        &bt_4,
                        Some(&sel),
                        Some(&qe),
                        Some(&qg),
                        base,
                        ROWS,
                        4,
                        RATIO,
                        SCALE,
                    )
                    .unwrap()
                    .expect("sparse gated page_size=4");
                    assert_bf16_bit_exact(
                        &format!("{tag} prefill sparse gated"),
                        &sparse_g_4,
                        &sparse_g_32,
                    );

                    // 5. Query-row sub-tiling slice of `q_staged` (non-contiguous axis-1 slice
                    //    with non-multiple-of-8 active `sub_rows = 21` and padded slice `24`).
                    let sub_start: usize = 16;
                    let sub_rows: usize = 21;
                    let sub_stride: usize = sub_rows.div_ceil(8) * 8; // 24
                    let q_sub_32 = prep_32
                        .q_staged
                        .slice(
                            &[0, sub_start as i64, 0, 0],
                            &[
                                2,
                                (sub_start + sub_stride) as i64,
                                group as i64,
                                HEAD_DIM as i64,
                            ],
                        )
                        .unwrap();
                    let q_sub_4 = prep_4
                        .q_staged
                        .slice(
                            &[0, sub_start as i64, 0, 0],
                            &[
                                2,
                                (sub_start + sub_stride) as i64,
                                group as i64,
                                HEAD_DIM as i64,
                            ],
                        )
                        .unwrap();
                    let qg_sub = qg
                        .slice(
                            &[0, sub_start as i64, 0],
                            &[1, (sub_start + sub_rows) as i64, (num_q_heads * 512) as i64],
                        )
                        .unwrap();
                    let sel_sub = sel
                        .slice(
                            &[sub_start as i64, 0],
                            &[(sub_start + sub_rows) as i64, TOPK as i64],
                        )
                        .unwrap();
                    let qe_sub = qe
                        .slice(&[sub_start as i64], &[(sub_start + sub_rows) as i64])
                        .unwrap();

                    let sub_dense_32 = sparse_qsa_prefill(
                        &q_sub_32,
                        &prep_32.k_pool,
                        &prep_32.v_pool,
                        prep_32.k_scales.as_ref(),
                        prep_32.v_scales.as_ref(),
                        &bt_32,
                        None,
                        None,
                        Some(&qg_sub),
                        base + sub_start,
                        sub_rows,
                        32,
                        RATIO,
                        SCALE,
                    )
                    .unwrap()
                    .expect("sub-tile dense gated page_size=32");
                    let sub_dense_4 = sparse_qsa_prefill(
                        &q_sub_4,
                        &prep_4.k_pool,
                        &prep_4.v_pool,
                        prep_4.k_scales.as_ref(),
                        prep_4.v_scales.as_ref(),
                        &bt_4,
                        None,
                        None,
                        Some(&qg_sub),
                        base + sub_start,
                        sub_rows,
                        4,
                        RATIO,
                        SCALE,
                    )
                    .unwrap()
                    .expect("sub-tile dense gated page_size=4");
                    assert_bf16_bit_exact(
                        &format!("{tag} sub-tile dense gated"),
                        &sub_dense_4,
                        &sub_dense_32,
                    );

                    let sub_sparse_32 = sparse_qsa_prefill(
                        &q_sub_32,
                        &prep_32.k_pool,
                        &prep_32.v_pool,
                        prep_32.k_scales.as_ref(),
                        prep_32.v_scales.as_ref(),
                        &bt_32,
                        Some(&sel_sub),
                        Some(&qe_sub),
                        Some(&qg_sub),
                        base + sub_start,
                        sub_rows,
                        32,
                        RATIO,
                        SCALE,
                    )
                    .unwrap()
                    .expect("sub-tile sparse gated page_size=32");
                    let sub_sparse_4 = sparse_qsa_prefill(
                        &q_sub_4,
                        &prep_4.k_pool,
                        &prep_4.v_pool,
                        prep_4.k_scales.as_ref(),
                        prep_4.v_scales.as_ref(),
                        &bt_4,
                        Some(&sel_sub),
                        Some(&qe_sub),
                        Some(&qg_sub),
                        base + sub_start,
                        sub_rows,
                        4,
                        RATIO,
                        SCALE,
                    )
                    .unwrap()
                    .expect("sub-tile sparse gated page_size=4");
                    assert_bf16_bit_exact(
                        &format!("{tag} sub-tile sparse gated"),
                        &sub_sparse_4,
                        &sub_sparse_32,
                    );

                    // 6. Decode/verify path: `sparse_qsa_qkv_prep_store_indexed` +
                    //    `paged_qsa_attention_batch` + `paged_qsa_attention_gated_batch`
                    let dec_base = base + ROWS;
                    let (qg_dec, k_dec, v_dec) =
                        make_qkv_inputs(&mut rng, DECODE_ROWS, num_q_heads, KV_HEADS, HEAD_DIM);
                    let positions_vec: Vec<i32> =
                        (0..DECODE_ROWS).map(|t| (dec_base + t) as i32).collect();
                    let positions =
                        MxArray::from_int32(&positions_vec, &[DECODE_ROWS as i64]).unwrap();
                    let (cos_dec, sin_dec) =
                        make_cos_sin(dec_base, DECODE_ROWS, ROPE_DIMS, ROPE_THETA as f64);
                    let use_cos_sin = base == 0;

                    let slots_32_vec: Vec<i32> = positions_vec
                        .iter()
                        .map(|&pos| {
                            let p = pos as usize;
                            bt_32_vec[p / 32] * 32 + (p % 32) as i32
                        })
                        .collect();
                    let slots_4_vec: Vec<i32> = positions_vec
                        .iter()
                        .map(|&pos| {
                            let p = pos as usize;
                            bt_4_vec[p / 4] * 4 + (p % 4) as i32
                        })
                        .collect();
                    let slots_32 =
                        MxArray::from_int32(&slots_32_vec, &[DECODE_ROWS as i64]).unwrap();
                    let slots_4 = MxArray::from_int32(&slots_4_vec, &[DECODE_ROWS as i64]).unwrap();

                    let idx_32 = sparse_qsa_qkv_prep_store_indexed(
                        &qg_dec,
                        &k_dec,
                        &v_dec,
                        &q_norm_w,
                        &k_norm_w,
                        (!use_cos_sin).then_some(&positions),
                        use_cos_sin.then_some(&cos_dec),
                        use_cos_sin.then_some(&sin_dec),
                        &slots_32,
                        &prep_32.k_pool,
                        &prep_32.v_pool,
                        prep_32.k_scales.as_ref(),
                        prep_32.v_scales.as_ref(),
                        32,
                        ROPE_DIMS,
                        ROPE_THETA,
                        EPS,
                        weight_offset,
                    )
                    .unwrap()
                    .expect("indexed prep_store page_size=32");
                    let idx_4 = sparse_qsa_qkv_prep_store_indexed(
                        &qg_dec,
                        &k_dec,
                        &v_dec,
                        &q_norm_w,
                        &k_norm_w,
                        (!use_cos_sin).then_some(&positions),
                        use_cos_sin.then_some(&cos_dec),
                        use_cos_sin.then_some(&sin_dec),
                        &slots_4,
                        &prep_4.k_pool,
                        &prep_4.v_pool,
                        prep_4.k_scales.as_ref(),
                        prep_4.v_scales.as_ref(),
                        4,
                        ROPE_DIMS,
                        ROPE_THETA,
                        EPS,
                        weight_offset,
                    )
                    .unwrap()
                    .expect("indexed prep_store page_size=4");

                    assert_bf16_bit_exact(
                        &format!("{tag} indexed prep q_out"),
                        &idx_4.q_staged,
                        &idx_32.q_staged,
                    );

                    let bt_32_2d = MxArray::from_int32(&bt_32_vec, &[1, pages_32 as i64]).unwrap();
                    let bt_4_2d = MxArray::from_int32(&bt_4_vec, &[1, pages_4 as i64]).unwrap();
                    let row_to_lane =
                        MxArray::from_int32(&[0i32; DECODE_ROWS], &[DECODE_ROWS as i64]).unwrap();
                    let dense_mode =
                        MxArray::from_int32(&[1, 0, 1, 0, 1, 0], &[DECODE_ROWS as i64]).unwrap();
                    let (sel_dec, qe_dec) =
                        make_sparse_selection(&mut rng, dec_base, DECODE_ROWS, RATIO, TOPK);

                    let ks_32_ref = idx_32.k_scales.as_ref().unwrap_or(&dummy_scale);
                    let vs_32_ref = idx_32.v_scales.as_ref().unwrap_or(&dummy_scale);
                    let ks_4_ref = idx_4.k_scales.as_ref().unwrap_or(&dummy_scale);
                    let vs_4_ref = idx_4.v_scales.as_ref().unwrap_or(&dummy_scale);

                    let batch_32 = paged_qsa_attention_batch(
                        &idx_32.q_staged,
                        &idx_32.k_pool,
                        &idx_32.v_pool,
                        ks_32_ref,
                        vs_32_ref,
                        &bt_32_2d,
                        &row_to_lane,
                        &qe_dec,
                        &sel_dec,
                        &dense_mode,
                        SCALE,
                        32,
                        RATIO,
                    )
                    .unwrap()
                    .expect("paged_qsa_attention_batch page_size=32");
                    let batch_4 = paged_qsa_attention_batch(
                        &idx_4.q_staged,
                        &idx_4.k_pool,
                        &idx_4.v_pool,
                        ks_4_ref,
                        vs_4_ref,
                        &bt_4_2d,
                        &row_to_lane,
                        &qe_dec,
                        &sel_dec,
                        &dense_mode,
                        SCALE,
                        4,
                        RATIO,
                    )
                    .unwrap()
                    .expect("paged_qsa_attention_batch page_size=4");
                    assert_bf16_bit_exact(
                        &format!("{tag} paged_qsa_attention_batch"),
                        &batch_4,
                        &batch_32,
                    );

                    let gated_32 = paged_qsa_attention_gated_batch(
                        &idx_32.q_staged,
                        &idx_32.k_pool,
                        &idx_32.v_pool,
                        ks_32_ref,
                        vs_32_ref,
                        &bt_32_2d,
                        &row_to_lane,
                        &qe_dec,
                        &sel_dec,
                        &dense_mode,
                        SCALE,
                        32,
                        RATIO,
                        &qg_dec,
                        PAGED_QSA_GATE_INTERLEAVED_QG,
                    )
                    .unwrap()
                    .expect("paged_qsa_attention_gated_batch page_size=32");
                    let gated_4 = paged_qsa_attention_gated_batch(
                        &idx_4.q_staged,
                        &idx_4.k_pool,
                        &idx_4.v_pool,
                        ks_4_ref,
                        vs_4_ref,
                        &bt_4_2d,
                        &row_to_lane,
                        &qe_dec,
                        &sel_dec,
                        &dense_mode,
                        SCALE,
                        4,
                        RATIO,
                        &qg_dec,
                        PAGED_QSA_GATE_INTERLEAVED_QG,
                    )
                    .unwrap()
                    .expect("paged_qsa_attention_gated_batch page_size=4");
                    assert_bf16_bit_exact(
                        &format!("{tag} paged_qsa_attention_gated_batch"),
                        &gated_4,
                        &gated_32,
                    );
                }

                // 7. Split-K (`splits > 1` + reduce kernel) parity at long prefix (`base = 384, rows = 8`
                //    -> `total_blocks = 98 >= 96`, triggering `splits >= 2` on MPP) AND power-of-2
                //    `page_size = 8` / `16` check.
                {
                    const SPLIT_BASE: usize = 384;
                    const SPLIT_ROWS: usize = 8;
                    const SPLIT_TOPK: usize = 64;
                    let total = SPLIT_BASE + SPLIT_ROWS;
                    let pages_32 = total.div_ceil(32);
                    let bt_32_vec = make_permuted_block_table(&mut rng, pages_32, pages_32 + 2);
                    let bt_32 = MxArray::from_int32(&bt_32_vec, &[pages_32 as i64]).unwrap();
                    let pool_32 =
                        alloc_poisoned_pool(pages_32 + 2, KV_HEADS, 32, HEAD_DIM, is_int8);

                    let (qg_pre, k_pre, v_pre) =
                        make_qkv_inputs(&mut rng, SPLIT_BASE, num_q_heads, KV_HEADS, HEAD_DIM);
                    let (cos_pre, sin_pre) =
                        make_cos_sin(0, SPLIT_BASE, ROPE_DIMS, ROPE_THETA as f64);
                    let (qg_chk, k_chk, v_chk) =
                        make_qkv_inputs(&mut rng, SPLIT_ROWS, num_q_heads, KV_HEADS, HEAD_DIM);
                    let (cos_chk, sin_chk) =
                        make_cos_sin(SPLIT_BASE, SPLIT_ROWS, ROPE_DIMS, ROPE_THETA as f64);
                    let (sel_s, qe_s) =
                        make_sparse_selection(&mut rng, SPLIT_BASE, SPLIT_ROWS, RATIO, SPLIT_TOPK);

                    let pre_32 = sparse_qsa_qkv_prep_store(
                        &qg_pre,
                        &k_pre,
                        &v_pre,
                        &q_norm_w,
                        &k_norm_w,
                        &cos_pre,
                        &sin_pre,
                        &bt_32,
                        &pool_32.k_pool,
                        &pool_32.v_pool,
                        pool_32.k_scales.as_ref(),
                        pool_32.v_scales.as_ref(),
                        0,
                        32,
                        ROPE_DIMS,
                        EPS,
                        0.0,
                    )
                    .unwrap()
                    .unwrap();
                    let chk_32 = sparse_qsa_qkv_prep_store(
                        &qg_chk,
                        &k_chk,
                        &v_chk,
                        &q_norm_w,
                        &k_norm_w,
                        &cos_chk,
                        &sin_chk,
                        &bt_32,
                        &pre_32.k_pool,
                        &pre_32.v_pool,
                        pre_32.k_scales.as_ref(),
                        pre_32.v_scales.as_ref(),
                        SPLIT_BASE,
                        32,
                        ROPE_DIMS,
                        EPS,
                        0.0,
                    )
                    .unwrap()
                    .unwrap();
                    let ref_dense = sparse_qsa_prefill(
                        &chk_32.q_staged,
                        &chk_32.k_pool,
                        &chk_32.v_pool,
                        chk_32.k_scales.as_ref(),
                        chk_32.v_scales.as_ref(),
                        &bt_32,
                        None,
                        None,
                        Some(&qg_chk),
                        SPLIT_BASE,
                        SPLIT_ROWS,
                        32,
                        RATIO,
                        SCALE,
                    )
                    .unwrap()
                    .unwrap();
                    let ref_sparse = sparse_qsa_prefill(
                        &chk_32.q_staged,
                        &chk_32.k_pool,
                        &chk_32.v_pool,
                        chk_32.k_scales.as_ref(),
                        chk_32.v_scales.as_ref(),
                        &bt_32,
                        Some(&sel_s),
                        Some(&qe_s),
                        Some(&qg_chk),
                        SPLIT_BASE,
                        SPLIT_ROWS,
                        32,
                        RATIO,
                        SCALE,
                    )
                    .unwrap()
                    .unwrap();

                    for &ps in &[4usize, 8, 16] {
                        let pages_ps = total.div_ceil(ps);
                        let bt_ps_vec = make_permuted_block_table(&mut rng, pages_ps, pages_ps + 5);
                        let bt_ps = MxArray::from_int32(&bt_ps_vec, &[pages_ps as i64]).unwrap();
                        let pool_ps =
                            alloc_poisoned_pool(pages_ps + 5, KV_HEADS, ps, HEAD_DIM, is_int8);
                        let pre_ps = sparse_qsa_qkv_prep_store(
                            &qg_pre,
                            &k_pre,
                            &v_pre,
                            &q_norm_w,
                            &k_norm_w,
                            &cos_pre,
                            &sin_pre,
                            &bt_ps,
                            &pool_ps.k_pool,
                            &pool_ps.v_pool,
                            pool_ps.k_scales.as_ref(),
                            pool_ps.v_scales.as_ref(),
                            0,
                            ps,
                            ROPE_DIMS,
                            EPS,
                            0.0,
                        )
                        .unwrap()
                        .unwrap();
                        let chk_ps = sparse_qsa_qkv_prep_store(
                            &qg_chk,
                            &k_chk,
                            &v_chk,
                            &q_norm_w,
                            &k_norm_w,
                            &cos_chk,
                            &sin_chk,
                            &bt_ps,
                            &pre_ps.k_pool,
                            &pre_ps.v_pool,
                            pre_ps.k_scales.as_ref(),
                            pre_ps.v_scales.as_ref(),
                            SPLIT_BASE,
                            ps,
                            ROPE_DIMS,
                            EPS,
                            0.0,
                        )
                        .unwrap()
                        .unwrap();
                        let out_dense = sparse_qsa_prefill(
                            &chk_ps.q_staged,
                            &chk_ps.k_pool,
                            &chk_ps.v_pool,
                            chk_ps.k_scales.as_ref(),
                            chk_ps.v_scales.as_ref(),
                            &bt_ps,
                            None,
                            None,
                            Some(&qg_chk),
                            SPLIT_BASE,
                            SPLIT_ROWS,
                            ps,
                            RATIO,
                            SCALE,
                        )
                        .unwrap()
                        .unwrap();
                        let out_sparse = sparse_qsa_prefill(
                            &chk_ps.q_staged,
                            &chk_ps.k_pool,
                            &chk_ps.v_pool,
                            chk_ps.k_scales.as_ref(),
                            chk_ps.v_scales.as_ref(),
                            &bt_ps,
                            Some(&sel_s),
                            Some(&qe_s),
                            Some(&qg_chk),
                            SPLIT_BASE,
                            SPLIT_ROWS,
                            ps,
                            RATIO,
                            SCALE,
                        )
                        .unwrap()
                        .unwrap();
                        assert_bf16_bit_exact(
                            &format!("H={num_q_heads} int8={is_int8} split-K page_size={ps} dense"),
                            &out_dense,
                            &ref_dense,
                        );
                        assert_bf16_bit_exact(
                            &format!(
                                "H={num_q_heads} int8={is_int8} split-K page_size={ps} sparse"
                            ),
                            &out_sparse,
                            &ref_sparse,
                        );
                    }
                }
            }
        }

        // 8. Non-power-of-2 and <4 `page_size` must be cleanly rejected.
        let (qg_bad, k_bad, v_bad) = make_qkv_inputs(&mut rng, 8, 24, KV_HEADS, HEAD_DIM);
        let (cos_bad, sin_bad) = make_cos_sin(0, 8, ROPE_DIMS, ROPE_THETA as f64);
        let nw_bad = MxArray::from_float32(&vec![1.0f32; HEAD_DIM], &[HEAD_DIM as i64]).unwrap();
        let q_staged_bad =
            MxArray::zeros(&[2, 8, 12, HEAD_DIM as i64], Some(DType::BFloat16)).unwrap();
        for &bad_ps in &[1usize, 2, 3, 6, 12, 24] {
            let pages = 8usize.div_ceil(bad_ps);
            let bt = MxArray::from_int32(&(0..pages as i32).collect::<Vec<_>>(), &[pages as i64])
                .unwrap();
            let pool = alloc_poisoned_pool(pages, KV_HEADS, bad_ps, HEAD_DIM, false);
            assert!(
                sparse_qsa_qkv_prep_store(
                    &qg_bad,
                    &k_bad,
                    &v_bad,
                    &nw_bad,
                    &nw_bad,
                    &cos_bad,
                    &sin_bad,
                    &bt,
                    &pool.k_pool,
                    &pool.v_pool,
                    None,
                    None,
                    0,
                    bad_ps,
                    ROPE_DIMS,
                    EPS,
                    0.0,
                )
                .unwrap()
                .is_none(),
                "prep_store must reject invalid page_size={bad_ps}"
            );
            assert!(
                sparse_qsa_prefill(
                    &q_staged_bad,
                    &pool.k_pool,
                    &pool.v_pool,
                    None,
                    None,
                    &bt,
                    None,
                    None,
                    None,
                    0,
                    8,
                    bad_ps,
                    RATIO,
                    SCALE,
                )
                .unwrap()
                .is_none(),
                "prefill must reject invalid page_size={bad_ps}"
            );
        }
    }

    /// Build `rows` sorted ascending unique sparse selections of width `topk`
    /// in `O(rows * topk)` time via partial Fisher-Yates (fast for production
    /// `topk = 512` over `1000+` history blocks).
    fn make_large_sparse_selection(
        rng: &mut Rng,
        base: usize,
        rows: usize,
        ratio: usize,
        topk: usize,
    ) -> (MxArray, MxArray) {
        let max_blocks = (base + rows).div_ceil(ratio);
        let mut perm: Vec<i32> = (0..max_blocks as i32).collect();
        let mut selected = vec![-1i32; rows * topk];
        let mut query_ends = vec![0i32; rows];
        for r in 0..rows {
            let qe = base + r + 1;
            query_ends[r] = qe as i32;
            let num_complete = qe / ratio;
            let take = topk.min(num_complete);
            if take == 0 {
                continue;
            }
            for i in 0..take {
                let j = i + (rng.next_u32() as usize % (num_complete - i));
                perm.swap(i, j);
            }
            let row_slice = &mut selected[r * topk..r * topk + take];
            row_slice.copy_from_slice(&perm[..take]);
            row_slice.sort_unstable();
            // Restore `perm[..num_complete]` only where swapped is unnecessary
            // because every prefix `[0..num_complete)` stays a permutation of
            // `0..num_complete` across rows as long as we reset or only swap
            // within `0..num_complete` when `num_complete` grows monotonically:
            // `perm[num_complete - 1]` is always initialized to `num_complete - 1`
            // because earlier rows had smaller `num_complete` and never touched
            // indices `>= old_num_complete`.
        }
        (
            MxArray::from_int32(&selected, &[rows as i64, topk as i64]).unwrap(),
            MxArray::from_int32(&query_ends, &[rows as i64]).unwrap(),
        )
    }

    #[test]
    fn sparse_qsa_prefill_split_window_matches_full_window_bit_exact() {
        if !metal_available() {
            return;
        }
        const KV_HEADS: usize = 2;
        const HEAD_DIM: usize = 256;
        const ROPE_DIMS: usize = 64;
        const RATIO: usize = 4;
        const PAGE_SIZE: usize = 4;
        const EPS: f32 = 1e-6;
        const ROPE_THETA: f32 = 1_000_000.0;
        const SCALE: f32 = 0.0625;
        // Production `topk = 512`, `base = 4096`, `rows = 256` -> `total_blocks = 1088`
        // so `block_stride = min(1088, tile_rows * 513) = 1088` exercises split-K on MPP.
        const BASE: usize = 4096;
        const FULL_ROWS: usize = 256;
        const TOPK: usize = 512;

        let total_blocks = (BASE + FULL_ROWS).div_ceil(RATIO);
        assert_eq!(total_blocks, 1088);
        let pool_blocks = total_blocks + 17;

        let mut rng = Rng::new(0x5B17_0512);
        let bt_vec = make_permuted_block_table(&mut rng, total_blocks, pool_blocks);
        let bt = MxArray::from_int32(&bt_vec, &[total_blocks as i64]).unwrap();

        // Populate Int8 KV pool `[pool_blocks, 2, 4, 256]` + F32 scales directly
        // with varied non-uniform values so differing split-K reduction orders
        // would visibly perturb online-softmax accumulation.
        let kv_elems = pool_blocks * KV_HEADS * PAGE_SIZE * HEAD_DIM;
        let k_vals: Vec<i8> = (0..kv_elems)
            .map(|_| ((rng.next_u32() % 253) as i32 - 126) as i8)
            .collect();
        let v_vals: Vec<i8> = (0..kv_elems)
            .map(|_| ((rng.next_u32() % 253) as i32 - 126) as i8)
            .collect();
        let scale_elems = pool_blocks * KV_HEADS * PAGE_SIZE;
        let ks_vals: Vec<f32> = (0..scale_elems)
            .map(|_| rng.uniform(0.002, 0.025))
            .collect();
        let vs_vals: Vec<f32> = (0..scale_elems)
            .map(|_| rng.uniform(0.002, 0.025))
            .collect();

        let pool_shape = [
            pool_blocks as i64,
            KV_HEADS as i64,
            PAGE_SIZE as i64,
            HEAD_DIM as i64,
        ];
        let scale_shape = [pool_blocks as i64, KV_HEADS as i64, PAGE_SIZE as i64];
        let base_k_pool = MxArray::from_int8(&k_vals, &pool_shape).unwrap();
        let base_v_pool = MxArray::from_int8(&v_vals, &pool_shape).unwrap();
        let base_k_scales = MxArray::from_float32(&ks_vals, &scale_shape).unwrap();
        let base_v_scales = MxArray::from_float32(&vs_vals, &scale_shape).unwrap();

        let (sel_full, qe_full) =
            make_large_sparse_selection(&mut rng, BASE, FULL_ROWS, RATIO, TOPK);
        let qnw_vals: Vec<f32> = (0..HEAD_DIM).map(|_| rng.uniform(0.5, 1.5)).collect();
        let knw_vals: Vec<f32> = (0..HEAD_DIM).map(|_| rng.uniform(0.5, 1.5)).collect();
        let q_norm_w = MxArray::from_float32(&qnw_vals, &[HEAD_DIM as i64]).unwrap();
        let k_norm_w = MxArray::from_float32(&knw_vals, &[HEAD_DIM as i64]).unwrap();
        let (cos_tbl, sin_tbl) = make_cos_sin(BASE, FULL_ROWS, ROPE_DIMS, ROPE_THETA as f64);

        for &num_q_heads in &[16usize, 24] {
            assert!(
                sparse_qsa_prefill_supported(num_q_heads as i32, true),
                "sparse_qsa_prefill_supported({num_q_heads}, true) must be true on Metal"
            );
            let group = num_q_heads / KV_HEADS;
            let (qg, k_in, v_in) =
                make_qkv_inputs(&mut rng, FULL_ROWS, num_q_heads, KV_HEADS, HEAD_DIM);
            let prep = sparse_qsa_qkv_prep_store(
                &qg,
                &k_in,
                &v_in,
                &q_norm_w,
                &k_norm_w,
                &cos_tbl,
                &sin_tbl,
                &bt,
                &base_k_pool,
                &base_v_pool,
                Some(&base_k_scales),
                Some(&base_v_scales),
                BASE,
                PAGE_SIZE,
                ROPE_DIMS,
                EPS,
                0.0,
            )
            .unwrap()
            .expect("sparse_qsa_qkv_prep_store page_size=4");

            let full_sparse = sparse_qsa_prefill(
                &prep.q_staged,
                &prep.k_pool,
                &prep.v_pool,
                prep.k_scales.as_ref(),
                prep.v_scales.as_ref(),
                &bt,
                Some(&sel_full),
                Some(&qe_full),
                Some(&qg),
                BASE,
                FULL_ROWS,
                PAGE_SIZE,
                RATIO,
                SCALE,
            )
            .unwrap()
            .expect("full-window sparse prefill");

            let full_dense = sparse_qsa_prefill(
                &prep.q_staged,
                &prep.k_pool,
                &prep.v_pool,
                prep.k_scales.as_ref(),
                prep.v_scales.as_ref(),
                &bt,
                None,
                None,
                Some(&qg),
                BASE,
                FULL_ROWS,
                PAGE_SIZE,
                RATIO,
                SCALE,
            )
            .unwrap()
            .expect("full-window dense prefill");

            let chunk_stride = prep.q_staged.shape_at(1).unwrap() as usize;

            // Helper to slice `[r0..r1)` matching SSD KV Case B sub-tiling and
            // run `sparse_qsa_prefill_with_split_window(..., BASE, FULL_ROWS)`.
            let run_subtile = |r0: usize, r1: usize, sparse: bool| -> MxArray {
                let sub_rows = r1 - r0;
                let sub_stride = sub_rows.div_ceil(8) * 8;
                let q_sub = if r0 + sub_stride <= chunk_stride {
                    prep.q_staged
                        .slice_axis(1, r0 as i64, (r0 + sub_stride) as i64)
                        .unwrap()
                } else {
                    let tail = prep
                        .q_staged
                        .slice_axis(1, r0 as i64, chunk_stride as i64)
                        .unwrap();
                    let pad = MxArray::zeros(
                        &[
                            2,
                            (r0 + sub_stride - chunk_stride) as i64,
                            group as i64,
                            HEAD_DIM as i64,
                        ],
                        Some(DType::BFloat16),
                    )
                    .unwrap();
                    MxArray::concatenate(&tail, &pad, 1).unwrap()
                };
                let qg_sub = qg.slice_axis(1, r0 as i64, r1 as i64).unwrap();
                let sel_sub = sparse.then(|| sel_full.slice_axis(0, r0 as i64, r1 as i64).unwrap());
                let qe_sub = sparse.then(|| qe_full.slice_axis(0, r0 as i64, r1 as i64).unwrap());
                sparse_qsa_prefill_with_split_window(
                    &q_sub,
                    &prep.k_pool,
                    &prep.v_pool,
                    prep.k_scales.as_ref(),
                    prep.v_scales.as_ref(),
                    &bt,
                    sel_sub.as_ref(),
                    qe_sub.as_ref(),
                    Some(&qg_sub),
                    BASE + r0,
                    sub_rows,
                    PAGE_SIZE,
                    RATIO,
                    SCALE,
                    BASE,
                    FULL_ROWS,
                )
                .unwrap()
                .expect("sub-tile sparse_qsa_prefill_with_split_window")
            };

            // Tile-aligned sub-tile sizes:
            //   G=8  (16 Q heads, tile_rows=4): 4, 8, 16, 36 (all multiples of 4)
            //   G=12 (24 Q heads, tile_rows=8): 8, 16, 32, 40 (all multiples of 8)
            let sub_sizes: &[usize] = if num_q_heads == 16 {
                &[4, 8, 16, 36]
            } else {
                &[8, 16, 32, 40]
            };

            for &sub_size in sub_sizes {
                let mut sparse_parts = Vec::new();
                let mut dense_parts = Vec::new();
                let mut r0 = 0usize;
                while r0 < FULL_ROWS {
                    let r1 = (r0 + sub_size).min(FULL_ROWS);
                    sparse_parts.push(run_subtile(r0, r1, true));
                    dense_parts.push(run_subtile(r0, r1, false));
                    r0 = r1;
                }
                let stitched_sparse =
                    MxArray::concatenate_many(sparse_parts.iter().collect(), Some(1)).unwrap();
                let stitched_dense =
                    MxArray::concatenate_many(dense_parts.iter().collect(), Some(1)).unwrap();
                assert_bf16_bit_exact(
                    &format!("H={num_q_heads} split-window sparse topk=512 sub_rows={sub_size}"),
                    &stitched_sparse,
                    &full_sparse,
                );
                assert_bf16_bit_exact(
                    &format!("H={num_q_heads} split-window dense sub_rows={sub_size}"),
                    &stitched_dense,
                    &full_dense,
                );
            }

            // Also verify G=12 partial-tile tail windows (e.g. `tail_full_rows = 100`,
            // ending on a 4-row partial tile `[96..100)`): sub-tiles of 36 rows
            // (`[64..100)`) and 4 rows (`[96..100)`) must match the 100-row window
            // bit-exact when aligned to `tile_rows = 8`.
            if num_q_heads == 24 {
                const TAIL_FULL_ROWS: usize = 100;
                let tail_stride = TAIL_FULL_ROWS.div_ceil(8) * 8;
                let q_tail_full = prep.q_staged.slice_axis(1, 0, tail_stride as i64).unwrap();
                let qg_tail_full = qg.slice_axis(1, 0, TAIL_FULL_ROWS as i64).unwrap();
                let sel_tail_full = sel_full.slice_axis(0, 0, TAIL_FULL_ROWS as i64).unwrap();
                let qe_tail_full = qe_full.slice_axis(0, 0, TAIL_FULL_ROWS as i64).unwrap();
                let ref_tail = sparse_qsa_prefill(
                    &q_tail_full,
                    &prep.k_pool,
                    &prep.v_pool,
                    prep.k_scales.as_ref(),
                    prep.v_scales.as_ref(),
                    &bt,
                    Some(&sel_tail_full),
                    Some(&qe_tail_full),
                    Some(&qg_tail_full),
                    BASE,
                    TAIL_FULL_ROWS,
                    PAGE_SIZE,
                    RATIO,
                    SCALE,
                )
                .unwrap()
                .expect("100-row G=12 sparse prefill");

                for &splits_ranges in &[
                    &[(0usize, 64usize), (64, 100)][..],
                    &[(0, 96), (96, 100)][..],
                ] {
                    let mut parts = Vec::new();
                    for &(r0, r1) in splits_ranges {
                        let sub_rows = r1 - r0;
                        let sub_stride = sub_rows.div_ceil(8) * 8;
                        let q_sub = prep
                            .q_staged
                            .slice_axis(1, r0 as i64, (r0 + sub_stride) as i64)
                            .unwrap();
                        let qg_sub = qg.slice_axis(1, r0 as i64, r1 as i64).unwrap();
                        let sel_sub = sel_full.slice_axis(0, r0 as i64, r1 as i64).unwrap();
                        let qe_sub = qe_full.slice_axis(0, r0 as i64, r1 as i64).unwrap();
                        let out = sparse_qsa_prefill_with_split_window(
                            &q_sub,
                            &prep.k_pool,
                            &prep.v_pool,
                            prep.k_scales.as_ref(),
                            prep.v_scales.as_ref(),
                            &bt,
                            Some(&sel_sub),
                            Some(&qe_sub),
                            Some(&qg_sub),
                            BASE + r0,
                            sub_rows,
                            PAGE_SIZE,
                            RATIO,
                            SCALE,
                            BASE,
                            TAIL_FULL_ROWS,
                        )
                        .unwrap()
                        .expect("G=12 tail sub-tile prefill");
                        parts.push(out);
                    }
                    let stitched =
                        MxArray::concatenate_many(parts.iter().collect(), Some(1)).unwrap();
                    assert_bf16_bit_exact(
                        &format!("H=24 tail-100 split-window ranges={splits_ranges:?}"),
                        &stitched,
                        &ref_tail,
                    );
                }
            }

            // Validation: invalid `split_rows` (0 or > 65535) must return `Ok(None)`.
            for &bad_split_rows in &[0usize, 65536] {
                assert!(
                    sparse_qsa_prefill_with_split_window(
                        &prep.q_staged,
                        &prep.k_pool,
                        &prep.v_pool,
                        prep.k_scales.as_ref(),
                        prep.v_scales.as_ref(),
                        &bt,
                        Some(&sel_full),
                        Some(&qe_full),
                        Some(&qg),
                        BASE,
                        FULL_ROWS,
                        PAGE_SIZE,
                        RATIO,
                        SCALE,
                        BASE,
                        bad_split_rows,
                    )
                    .unwrap()
                    .is_none(),
                    "must reject invalid split_rows={bad_split_rows}"
                );
            }
        }
    }

    #[test]
    fn sparse_qsa_varpage_supported_reports_metallib_capability_and_respects_override() {
        if metal_available() {
            assert!(
                sparse_qsa_varpage_supported(),
                "rebuilt paged_attn.metallib must export qwen4_sparse_qsa_varpage_v1"
            );
        } else {
            assert!(!sparse_qsa_varpage_supported());
        }
        let baseline = sparse_qsa_varpage_supported();
        {
            let _off = scoped_sparse_qsa_varpage_override(Some(false));
            assert!(!sparse_qsa_varpage_supported());
            {
                let _on = scoped_sparse_qsa_varpage_override(Some(true));
                assert!(sparse_qsa_varpage_supported());
            }
            assert!(!sparse_qsa_varpage_supported());
        }
        assert_eq!(sparse_qsa_varpage_supported(), baseline);
    }
}
