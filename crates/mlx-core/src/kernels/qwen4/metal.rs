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

pub use super::{GdnDeferredLanesOutcome, GdnDeferredTreeOutcome, GdnVerifyBatchLanesOutputs};

/// Zero-concat multi-lane (`1..=8` lanes) AOT Metal deferred-fold GDN kernel
/// (`mlx_qwen4_gdn_verify_batch_deferred_lanes`).
///
/// Borrowed entrypoint: strictly non-mutating (`inplace_state_mask = 0`).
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
    if !(1..=8).contains(&num_lanes)
        || row_offsets.len() != num_lanes + 1
        || prev_row_offsets.len() != num_lanes
        || prev_masks.len() != num_lanes
        || conv_in_lane_idx.len() != num_lanes
    {
        return Ok(None);
    }
    let mut state_ptrs = [std::ptr::null::<sys::mlx_array>(); 8];
    for (dst, s) in state_ptrs.iter_mut().zip(state_ins.iter()) {
        *dst = s.as_raw_ptr() as *const sys::mlx_array;
    }
    let mut raw = [std::ptr::null_mut(); 14];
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
            0u32,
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

/// Returns `true` iff a cached GDN recurrent state `s` satisfies BOTH Rust-side
/// unique handle ownership (`Arc::strong_count == 1`) AND every native MLX
/// Metal buffer/layout invariant required for in-place donation (`S_pre -> S_settled`),
/// including evaluated availability, non-tracer, native `is_donatable()`,
/// `offset() == 0`, `row_contiguous`, unique owned `data_shared_ptr()`, `[1, HV, 128, 128]`
/// FP32 shape, and `buffer_size()` within `allocator::max_reusable_size(nbytes)`.
///
/// Callers MUST check this predicate BEFORE `.take()`-ing `caches[i].recurrent`
/// so shared (e.g. prefix-snapshot), slab-sliced (e.g. batched-decode views with
/// `Arc::strong_count == 1` but shared storage or nonzero offset), or unevaluated
/// active lanes keep their pre-wave cache and `metal_pending_gdn` tape untouched.
#[inline]
pub fn can_donate_gdn_state(s: &MxArray) -> bool {
    std::sync::Arc::strong_count(&s.handle) == 1
        && unsafe { sys::mlx_qwen4_gdn_state_can_donate(s.as_raw_ptr()) }
}

/// Owned zero-concat multi-lane (`1..=8` lanes) AOT Metal deferred-fold GDN
/// kernel (`mlx_qwen4_gdn_verify_batch_deferred_lanes`).
///
/// Consumes owned `state_ins`. Active lanes (`prev_masks[l] != 0`) whose
/// input state is uniquely owned in Rust (`Arc::strong_count == 1`), already
/// evaluated (`mlx_array_is_available`), and uniquely owned in native MLX
/// (`is_donatable()`, contiguous, `offset == 0`, buffer-disjoint, and within
/// `allocator::max_reusable_size`) fold `prev_masks[l]` in-place with zero
/// allocation; inactive lanes alias read-only with zero writes; shared or
/// unevaluated active lanes fall back to allocating a fresh output buffer.
/// All `state_ins` handles are dropped BEFORE returning lazy outputs so no
/// later lazy consumer can alias a donated buffer.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gdn_verify_batch_deferred_lanes_owned(
    qkv: &MxArray,
    z: &MxArray,
    a: &MxArray,
    b: &MxArray,
    conv_w: &MxArray,
    scale: &MxArray,
    dt: &MxArray,
    norm_w: &MxArray,
    state_ins: Vec<MxArray>,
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
) -> Result<GdnDeferredLanesOutcome> {
    let num_lanes = state_ins.len();
    if !(1..=8).contains(&num_lanes)
        || row_offsets.len() != num_lanes + 1
        || prev_row_offsets.len() != num_lanes
        || prev_masks.len() != num_lanes
        || conv_in_lane_idx.len() != num_lanes
    {
        return Ok(GdnDeferredLanesOutcome::Unsupported(state_ins));
    }
    let mut inplace_state_mask = 0u32;
    let mut state_ptrs = [std::ptr::null::<sys::mlx_array>(); 8];
    for (l, s) in state_ins.iter().enumerate() {
        state_ptrs[l] = s.as_raw_ptr() as *const sys::mlx_array;
        if prev_masks[l] != 0 && can_donate_gdn_state(s) {
            inplace_state_mask |= 1u32 << l;
        }
    }
    let n_out = 6 + num_lanes;
    let mut raw = [std::ptr::null_mut(); 14];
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
            inplace_state_mask,
            eps,
            tiled_heads,
            raw.as_mut_ptr(),
        )
    };
    if !ok || raw[..n_out].iter().any(|p| p.is_null()) {
        unsafe {
            for &p in &raw[..n_out] {
                if !p.is_null() {
                    sys::mlx_array_delete(p);
                }
            }
        }
        return Ok(GdnDeferredLanesOutcome::Unsupported(state_ins));
    }
    let out = MxArray::from_handle(raw[0], "Qwen4 GDN verify batch lanes out")?;
    let conv_out = MxArray::from_handle(raw[1], "Qwen4 GDN verify batch lanes conv_out")?;
    let k_tape = MxArray::from_handle(raw[2], "Qwen4 GDN verify batch lanes k_tape")?;
    let v_tape = MxArray::from_handle(raw[3], "Qwen4 GDN verify batch lanes v_tape")?;
    let g_tape = MxArray::from_handle(raw[4], "Qwen4 GDN verify batch lanes g_tape")?;
    let beta_tape = MxArray::from_handle(raw[5], "Qwen4 GDN verify batch lanes beta_tape")?;
    let mut state_outs = Vec::with_capacity(num_lanes);
    for &ptr in &raw[6..6 + num_lanes] {
        state_outs.push(MxArray::from_handle(
            ptr,
            "Qwen4 GDN verify batch lanes state_out",
        )?);
    }
    // Release consumed input handles BEFORE returning lazy outputs so donated
    // buffers have no surviving caller-owned handle that could attach a later
    // lazy consumer before evaluation.
    drop(state_ins);
    Ok(GdnDeferredLanesOutcome::Ready(GdnVerifyBatchLanesOutputs {
        out,
        state_outs,
        conv_out,
        k_tape,
        v_tape,
        g_tape,
        beta_tape,
    }))
}

/// Zero-concat multi-lane (`1..=8` lanes, `T_tot <= 32`, per-lane `T_l <= 16`)
/// AOT Metal deferred-fold GDN verify-tree kernel
/// (`mlx_qwen4_gdn_verify_tree_deferred_lanes`).
///
/// Borrowed entrypoint: strictly non-mutating (`inplace_state_mask = 0`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gdn_verify_tree_deferred_lanes(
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
    tree_ancestors: &[u16],
    conv_taps: &[i8],
    eps: f64,
    tiled_heads: bool,
    sigmoid_gate: bool,
) -> Result<Option<GdnVerifyBatchLanesOutputs>> {
    let num_lanes = state_ins.len();
    if !(1..=8).contains(&num_lanes)
        || row_offsets.len() != num_lanes + 1
        || prev_row_offsets.len() != num_lanes
        || prev_masks.len() != num_lanes
        || conv_in_lane_idx.len() != num_lanes
    {
        return Ok(None);
    }
    let total_rows = *row_offsets.last().unwrap_or(&0);
    if !(1..=32).contains(&total_rows) || tree_ancestors.len() != total_rows as usize {
        return Ok(None);
    }
    let kc = conv_in.shape_at(1)? as usize + 1;
    if !(2..=8).contains(&kc) || conv_taps.len() != (total_rows as usize) * kc {
        return Ok(None);
    }
    let mut state_ptrs = [std::ptr::null::<sys::mlx_array>(); 8];
    for (dst, s) in state_ptrs.iter_mut().zip(state_ins.iter()) {
        *dst = s.as_raw_ptr() as *const sys::mlx_array;
    }
    let n_out = 6 + num_lanes;
    let mut raw = [std::ptr::null_mut(); 14];
    let ok = unsafe {
        sys::mlx_qwen4_gdn_verify_tree_deferred_lanes(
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
            tree_ancestors.as_ptr(),
            conv_taps.as_ptr(),
            0u32,
            eps,
            tiled_heads,
            sigmoid_gate,
            raw.as_mut_ptr(),
        )
    };
    if !ok || raw[..n_out].iter().any(|p| p.is_null()) {
        unsafe {
            for &p in &raw[..n_out] {
                if !p.is_null() {
                    sys::mlx_array_delete(p);
                }
            }
        }
        return Ok(None);
    }
    let mut state_outs = Vec::with_capacity(num_lanes);
    for &ptr in &raw[6..6 + num_lanes] {
        state_outs.push(MxArray::from_handle(
            ptr,
            "Qwen4 GDN verify tree lanes state_out",
        )?);
    }
    Ok(Some(GdnVerifyBatchLanesOutputs {
        out: MxArray::from_handle(raw[0], "Qwen4 GDN verify tree lanes out")?,
        state_outs,
        conv_out: MxArray::from_handle(raw[1], "Qwen4 GDN verify tree lanes conv_out")?,
        k_tape: MxArray::from_handle(raw[2], "Qwen4 GDN verify tree lanes k_tape")?,
        v_tape: MxArray::from_handle(raw[3], "Qwen4 GDN verify tree lanes v_tape")?,
        g_tape: MxArray::from_handle(raw[4], "Qwen4 GDN verify tree lanes g_tape")?,
        beta_tape: MxArray::from_handle(raw[5], "Qwen4 GDN verify tree lanes beta_tape")?,
    }))
}

/// Owned zero-concat multi-lane (`1..=8` lanes, `T_tot <= 32`, per-lane `T_l <= 16`)
/// AOT Metal deferred-fold GDN verify-tree kernel
/// (`mlx_qwen4_gdn_verify_tree_deferred_lanes`).
///
/// Consumes owned `state_ins`. Active lanes (`prev_masks[l] != 0`) whose input
/// state satisfies [`can_donate_gdn_state`] fold `prev_masks[l]` in-place with
/// zero allocation; inactive lanes alias read-only with zero writes; shared or
/// unevaluated active lanes allocate a fresh output buffer. All `state_ins`
/// handles are dropped BEFORE returning lazy outputs so no later lazy consumer
/// can alias a donated buffer.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gdn_verify_tree_deferred_lanes_owned(
    qkv: &MxArray,
    z: &MxArray,
    a: &MxArray,
    b: &MxArray,
    conv_w: &MxArray,
    scale: &MxArray,
    dt: &MxArray,
    norm_w: &MxArray,
    state_ins: Vec<MxArray>,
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
    tree_ancestors: &[u16],
    conv_taps: &[i8],
    eps: f64,
    tiled_heads: bool,
    sigmoid_gate: bool,
) -> Result<GdnDeferredLanesOutcome> {
    let num_lanes = state_ins.len();
    if !(1..=8).contains(&num_lanes)
        || row_offsets.len() != num_lanes + 1
        || prev_row_offsets.len() != num_lanes
        || prev_masks.len() != num_lanes
        || conv_in_lane_idx.len() != num_lanes
    {
        return Ok(GdnDeferredLanesOutcome::Unsupported(state_ins));
    }
    let total_rows = *row_offsets.last().unwrap_or(&0);
    if !(1..=32).contains(&total_rows) || tree_ancestors.len() != total_rows as usize {
        return Ok(GdnDeferredLanesOutcome::Unsupported(state_ins));
    }
    let kc = conv_in.shape_at(1)? as usize + 1;
    if !(2..=8).contains(&kc) || conv_taps.len() != (total_rows as usize) * kc {
        return Ok(GdnDeferredLanesOutcome::Unsupported(state_ins));
    }
    let mut inplace_state_mask = 0u32;
    let mut state_ptrs = [std::ptr::null::<sys::mlx_array>(); 8];
    for (l, s) in state_ins.iter().enumerate() {
        state_ptrs[l] = s.as_raw_ptr() as *const sys::mlx_array;
        if prev_masks[l] != 0 && can_donate_gdn_state(s) {
            inplace_state_mask |= 1u32 << l;
        }
    }
    let n_out = 6 + num_lanes;
    let mut raw = [std::ptr::null_mut(); 14];
    let ok = unsafe {
        sys::mlx_qwen4_gdn_verify_tree_deferred_lanes(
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
            tree_ancestors.as_ptr(),
            conv_taps.as_ptr(),
            inplace_state_mask,
            eps,
            tiled_heads,
            sigmoid_gate,
            raw.as_mut_ptr(),
        )
    };
    if !ok || raw[..n_out].iter().any(|p| p.is_null()) {
        unsafe {
            for &p in &raw[..n_out] {
                if !p.is_null() {
                    sys::mlx_array_delete(p);
                }
            }
        }
        return Ok(GdnDeferredLanesOutcome::Unsupported(state_ins));
    }
    let out = MxArray::from_handle(raw[0], "Qwen4 GDN verify tree lanes out")?;
    let conv_out = MxArray::from_handle(raw[1], "Qwen4 GDN verify tree lanes conv_out")?;
    let k_tape = MxArray::from_handle(raw[2], "Qwen4 GDN verify tree lanes k_tape")?;
    let v_tape = MxArray::from_handle(raw[3], "Qwen4 GDN verify tree lanes v_tape")?;
    let g_tape = MxArray::from_handle(raw[4], "Qwen4 GDN verify tree lanes g_tape")?;
    let beta_tape = MxArray::from_handle(raw[5], "Qwen4 GDN verify tree lanes beta_tape")?;
    let mut state_outs = Vec::with_capacity(num_lanes);
    for &ptr in &raw[6..6 + num_lanes] {
        state_outs.push(MxArray::from_handle(
            ptr,
            "Qwen4 GDN verify tree lanes state_out",
        )?);
    }
    drop(state_ins);
    Ok(GdnDeferredLanesOutcome::Ready(GdnVerifyBatchLanesOutputs {
        out,
        state_outs,
        conv_out,
        k_tape,
        v_tape,
        g_tape,
        beta_tape,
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

/// Same as [`paged_qsa_attention_batch`], passing an explicit `logical_max_pages`
/// width hint (`0` = use `block_tables.shape(1)`) so padded row-contiguous shared
/// block tables keep exact split-K dispatch parity with exact-width dense tables.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn paged_qsa_attention_batch_with_logical_pages(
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
    logical_max_pages: usize,
) -> Result<Option<MxArray>> {
    #[cfg(any(test, feature = "test-hooks"))]
    if FORCE_PAGED_QSA_BATCH_DECLINE.with(std::cell::Cell::get) {
        return Ok(None);
    }
    let raw = unsafe {
        sys::mlx_qwen4_paged_qsa_attention_batch_strided(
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
            logical_max_pages.min(i32::MAX as usize) as i32,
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

/// Dual-output AOT paged QSA indexer select (`mlx_qwen4_paged_indexer_select_dual`):
/// scores all blocks ONCE with the fast NAX/SIMD kernel and returns
/// `(sel_resident [M, topk], sel_all [M, topk])` Int32 ascending — selecting
/// strictly resident blocks from raw scores alongside unbiased top-k across all blocks.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn paged_indexer_select_dual(
    iq_rot: &MxArray,
    plane: &MxArray,
    block_tables: &MxArray,
    row_to_lane: &MxArray,
    nb_per_row: &MxArray,
    resident_bits: &MxArray,
    topk: usize,
    max_blocks: usize,
) -> Result<Option<(MxArray, MxArray)>> {
    let (mut out_resident, mut out_all) = (std::ptr::null_mut(), std::ptr::null_mut());
    let ok = unsafe {
        sys::mlx_qwen4_paged_indexer_select_dual(
            iq_rot.as_raw_ptr(),
            plane.as_raw_ptr(),
            block_tables.as_raw_ptr(),
            row_to_lane.as_raw_ptr(),
            nb_per_row.as_raw_ptr(),
            resident_bits.as_raw_ptr(),
            topk as i32,
            max_blocks as i32,
            &mut out_resident,
            &mut out_all,
        )
    };
    if !ok {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(out_resident, "Qwen4 paged indexer select dual resident")?,
        MxArray::from_handle(out_all, "Qwen4 paged indexer select dual all")?,
    )))
}

/// Dual-output AOT paged QSA indexer select with optional in-place cache-hit
/// residency bonus on `sel_all` (`mlx_qwen4_paged_indexer_select_dual_biased`).
///
/// `sel_resident` (output 0) is ALWAYS selected from raw unbiased scores.
/// When `residency_bonus == 0.0`, delegates directly to
/// [`paged_indexer_select_dual`] with zero extra dispatches or barriers.
/// Returns `Ok(None)` when `residency_bonus` is negative or non-finite, or when
/// Metal / the bias AOT kernel is unavailable.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn paged_indexer_select_dual_with_bonus(
    iq_rot: &MxArray,
    plane: &MxArray,
    block_tables: &MxArray,
    row_to_lane: &MxArray,
    nb_per_row: &MxArray,
    resident_bits: &MxArray,
    topk: usize,
    max_blocks: usize,
    residency_bonus: f32,
) -> Result<Option<(MxArray, MxArray)>> {
    if !residency_bonus.is_finite() || residency_bonus < 0.0 {
        return Ok(None);
    }
    if residency_bonus == 0.0 {
        return paged_indexer_select_dual(
            iq_rot,
            plane,
            block_tables,
            row_to_lane,
            nb_per_row,
            resident_bits,
            topk,
            max_blocks,
        );
    }
    let (mut out_resident, mut out_all) = (std::ptr::null_mut(), std::ptr::null_mut());
    let ok = unsafe {
        sys::mlx_qwen4_paged_indexer_select_dual_biased(
            iq_rot.as_raw_ptr(),
            plane.as_raw_ptr(),
            block_tables.as_raw_ptr(),
            row_to_lane.as_raw_ptr(),
            nb_per_row.as_raw_ptr(),
            resident_bits.as_raw_ptr(),
            topk as i32,
            max_blocks as i32,
            residency_bonus,
            &mut out_resident,
            &mut out_all,
        )
    };
    if !ok {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(
            out_resident,
            "Qwen4 paged indexer select dual biased resident",
        )?,
        MxArray::from_handle(out_all, "Qwen4 paged indexer select dual biased all")?,
    )))
}

/// Resident-only AOT paged QSA indexer select
/// (`mlx_qwen4_paged_indexer_select_resident_only`): scores ONLY resident blocks
/// (skipping cold 32-block tiles and cold 4-block nibbles with zero page/key
/// loads) and returns ascending `sel_resident [M, topk]` Int32 matching
/// `paged_indexer_select_dual(...).0` bit-for-bit.
///
/// Supports both BF16 and uint8 FP8 E4M3FN index planes, as well as 1D
/// `[res_words]` and 2D `[num_lanes, lane_res_words]` `resident_bits`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn paged_indexer_select_resident_only(
    iq_rot: &MxArray,
    plane: &MxArray,
    block_tables: &MxArray,
    row_to_lane: &MxArray,
    nb_per_row: &MxArray,
    resident_bits: &MxArray,
    topk: usize,
    max_blocks: usize,
) -> Result<Option<MxArray>> {
    let mut out_resident = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_qwen4_paged_indexer_select_resident_only(
            iq_rot.as_raw_ptr(),
            plane.as_raw_ptr(),
            block_tables.as_raw_ptr(),
            row_to_lane.as_raw_ptr(),
            nb_per_row.as_raw_ptr(),
            resident_bits.as_raw_ptr(),
            topk as i32,
            max_blocks as i32,
            &mut out_resident,
        )
    };
    if !ok {
        return Ok(None);
    }
    MxArray::from_handle(out_resident, "Qwen4 paged indexer select resident only").map(Some)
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
///
/// Borrowed entrypoint: strictly non-mutating (`inplace_state = false`).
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
            false,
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

/// Owned AOT tree-topology deferred-fold GDN verify kernel
/// (`mlx_qwen4_gdn_verify_tree_deferred`).
///
/// Consumes owned `state_in`. When `allow_inplace` is `true` (caller must pass
/// `false` when `prev_path_mask == 0` because the kernel writes `state_out`
/// unconditionally), `Arc::strong_count(&state_in.handle) == 1`,
/// `mlx_array_is_available`, and native MLX ownership (`is_donatable()`,
/// contiguous, `offset == 0`, buffer-disjoint, and within
/// `allocator::max_reusable_size`) hold, `state_out` mutates `state_in`'s
/// buffer in-place with zero allocation. `state_in` is dropped BEFORE
/// returning lazy outputs so no later lazy consumer can alias a donated buffer.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gdn_verify_tree_deferred_owned(
    qkv: &MxArray,
    z: &MxArray,
    a: &MxArray,
    b: &MxArray,
    conv_w: &MxArray,
    scale: &MxArray,
    dt: &MxArray,
    norm_w: &MxArray,
    state_in: MxArray,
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
    allow_inplace: bool,
) -> Result<GdnDeferredTreeOutcome> {
    let inplace_state = allow_inplace && can_donate_gdn_state(&state_in);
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
            inplace_state,
            raw.as_mut_ptr(),
        )
    };
    if !ok || raw.iter().any(|p| p.is_null()) {
        unsafe {
            for &p in &raw {
                if !p.is_null() {
                    sys::mlx_array_delete(p);
                }
            }
        }
        return Ok(GdnDeferredTreeOutcome::Unsupported(state_in));
    }
    let res = GdnVerifyBatchOutputs {
        out: MxArray::from_handle(raw[0], "Qwen4 GDN verify tree out")?,
        state_out: MxArray::from_handle(raw[1], "Qwen4 GDN verify tree state_out")?,
        conv_out: MxArray::from_handle(raw[2], "Qwen4 GDN verify tree conv_out")?,
        k_tape: MxArray::from_handle(raw[3], "Qwen4 GDN verify tree k_tape")?,
        v_tape: MxArray::from_handle(raw[4], "Qwen4 GDN verify tree v_tape")?,
        g_tape: MxArray::from_handle(raw[5], "Qwen4 GDN verify tree g_tape")?,
        beta_tape: MxArray::from_handle(raw[6], "Qwen4 GDN verify tree beta_tape")?,
    };
    // Release consumed input handle BEFORE returning lazy outputs so a donated
    // buffer has no surviving caller-owned handle that could attach a later
    // lazy consumer before evaluation.
    drop(state_in);
    Ok(GdnDeferredTreeOutcome::Ready(res))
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

/// AOT Metal fused Q/K RMSNorm + partial RoPE + Q staging + write-before-attention
/// paged KV pool store (`mlx_qwen4_sparse_qsa_qkv_prep_store_v2`).
///
/// Accepts `cos_tbl = None, sin_tbl = None` with `rope_theta > 0.0` for analytical
/// 1D RoPE (`pos = base + t`) and zero-copy 2D/3D row-strided `qg`/`k_in`/`v_in` views.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn sparse_qsa_qkv_prep_store_v2(
    qg: &MxArray,
    k_in: &MxArray,
    v_in: &MxArray,
    q_norm_w: &MxArray,
    k_norm_w: &MxArray,
    cos_tbl: Option<&MxArray>,
    sin_tbl: Option<&MxArray>,
    block_table: &MxArray,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    base: usize,
    page_size: usize,
    rope_dims: usize,
    rope_theta: f32,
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
    let cos_ptr = cos_tbl.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let sin_ptr = sin_tbl.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ks_ptr = k_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let vs_ptr = v_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ok = unsafe {
        sys::mlx_qwen4_sparse_qsa_qkv_prep_store_v2(
            qg.as_raw_ptr(),
            k_in.as_raw_ptr(),
            v_in.as_raw_ptr(),
            q_norm_w.as_raw_ptr(),
            k_norm_w.as_raw_ptr(),
            cos_ptr,
            sin_ptr,
            block_table.as_raw_ptr(),
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            ks_ptr,
            vs_ptr,
            base as i32,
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
            "Qwen4 sparse QSA prep v2 k_scales",
        )?)
    };
    let v_scales = if out_vs.is_null() {
        None
    } else {
        Some(MxArray::from_handle(
            out_vs,
            "Qwen4 sparse QSA prep v2 v_scales",
        )?)
    };
    Ok(Some(SparseQsaPrepOutputs {
        q_staged: MxArray::from_handle(out_q, "Qwen4 sparse QSA prep v2 q_staged")?,
        k_pool: MxArray::from_handle(out_kp, "Qwen4 sparse QSA prep v2 k_pool")?,
        v_pool: MxArray::from_handle(out_vp, "Qwen4 sparse QSA prep v2 v_pool")?,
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
        // Prefer the vectorized uint4 `qwen4_tiled64_int8_quantize` (0-ULP
        // bit-exact output shapes/layout/scaling with `qwen4_prefill_int8_quantize`,
        // 8 groups/simdgroup vs 1), falling back seamlessly on older metallibs.
        let quant = match tiled64_int8_quantize(x_in)? {
            Some(pair) => Some(pair),
            None => prefill_int8_quantize(x_in)?,
        };
        let Some((xq, x_sa)) = quant else {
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

/// Single-dispatch decode/verify (`M = 1..=32`) fused `inject_norm` + `hc_down` (Tiled64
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

/// Same as [`paged_qsa_attention_gated_batch`], passing an explicit
/// `logical_max_pages` width hint (`0` = use `block_tables.shape(1)`) so padded
/// row-contiguous shared block tables keep exact split-K dispatch parity with
/// exact-width dense tables.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn paged_qsa_attention_gated_batch_with_logical_pages(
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
    logical_max_pages: usize,
) -> Result<Option<MxArray>> {
    #[cfg(any(test, feature = "test-hooks"))]
    if FORCE_PAGED_QSA_BATCH_DECLINE.with(std::cell::Cell::get) {
        return Ok(None);
    }
    let raw = unsafe {
        sys::mlx_qwen4_paged_qsa_attention_gated_batch_strided(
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
            logical_max_pages.min(i32::MAX as usize) as i32,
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

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod test_hooks {
    use super::*;

    pub const PAGED_QSA_GATE_PACKED: i32 = super::PAGED_QSA_GATE_PACKED;
    pub const PREFILL_MOE_FMT_AUTO: i32 = super::PREFILL_MOE_FMT_AUTO;
    pub const PREFILL_MOE_FMT_AFFINE_Q5_G32: i32 = super::PREFILL_MOE_FMT_AFFINE_Q5_G32;

    pub fn inject_norm_opt(
        x: &MxArray,
        inject: Option<(&MxArray, &MxArray)>,
        weight: &MxArray,
        eps: f64,
    ) -> Result<Option<(MxArray, MxArray)>> {
        super::inject_norm_opt(x, inject, weight, eps)
    }

    pub fn repack_q8_to_tiled64(
        weight: &MxArray,
        scales: &MxArray,
    ) -> Result<Option<(MxArray, MxArray)>> {
        super::repack_q8_to_tiled64(weight, scales)
    }

    pub fn tiled64_q8_prefill_int8(
        xq: &MxArray,
        x_sa: &MxArray,
        plane0: &MxArray,
        meta: &MxArray,
        aux: Option<&MxArray>,
        rows: usize,
        epilogue: i32,
        out_ndim: i32,
    ) -> Result<Option<MxArray>> {
        super::tiled64_q8_prefill_int8(xq, x_sa, plane0, meta, aux, rows, epilogue, out_ndim)
    }

    pub fn hc_inject_scale_bf16(w: &MxArray, inv_hc: f32) -> Result<Option<MxArray>> {
        super::hc_inject_scale_bf16(w, inv_hc)
    }

    pub fn paged_qsa_attention_tree_gated_batch(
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
        super::paged_qsa_attention_tree_gated_batch(
            queries,
            k_pool,
            v_pool,
            k_scales,
            v_scales,
            block_tables,
            row_to_lane,
            query_ends,
            selected_blocks,
            dense_mode,
            tree_ancestors,
            tree_anchors,
            scale,
            page_size,
            block_size,
            max_active_tokens,
            gate_buf,
            gate_mode,
        )
    }

    pub fn sparse_qsa_qkv_prep_store_indexed(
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
        super::sparse_qsa_qkv_prep_store_indexed(
            qg,
            k_in,
            v_in,
            q_norm_w,
            k_norm_w,
            positions,
            cos_tbl,
            sin_tbl,
            slot_mapping,
            k_pool,
            v_pool,
            k_scales,
            v_scales,
            page_size,
            rope_dims,
            rope_theta,
            eps,
            weight_offset,
        )
    }

    pub fn block_indexer_q_prep(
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
        super::block_indexer_q_prep(
            iq_raw,
            q_norm_w,
            positions,
            cos_tbl,
            sin_tbl,
            num_heads,
            base_pos,
            rope_dims,
            rope_theta,
            eps,
            weight_offset,
        )
    }

    pub fn block_indexer_k_pool_store(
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
        super::block_indexer_k_pool_store(
            k_rows,
            row_indices,
            k_norm_w,
            block_start_pos,
            cos_tbl,
            sin_tbl,
            block_slots,
            index_plane,
            num_blocks,
            ratio,
            base_pos,
            rope_dims,
            rope_theta,
            eps,
            weight_offset,
            emit_keys,
        )
    }
}
