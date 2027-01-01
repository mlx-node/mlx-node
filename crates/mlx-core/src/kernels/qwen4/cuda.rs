//! CUDA kernel facades for Qwen3.8-Flash-Next (`qwen4_exp`).
//!
//! All functions dispatch only when `active_backend() == ActiveBackend::CudaGpu`,
//! returning `Ok(None)` cleanly on Metal/CPU or off-contract shapes/dtypes so
//! callers can fall back to the Metal or generic MLX paths.

use mlx_sys as sys;
use napi::bindgen_prelude::*;

use super::common::{Qwen4HcInjectWeight, Qwen4MoeRoutedWeights, Qwen4MoeSharedWeights};
use super::metal::GdnVerifyBatchOutputs;
use super::{GdnDeferredLanesOutcome, GdnVerifyBatchLanesOutputs};
use crate::accelerator::{ActiveBackend, active_backend};
use crate::array::{DType, MxArray};

/// Fused CUDA MoE decode/verify primitive (`M in 1..=16`, `H=2560`, `D_FF=640`, `top_k <= 10`).
///
/// Runs GPU route planning, Q8_1 quantization, routed gate/up/SwiGLU, routed down,
/// optional fused shared expert, and weighted combine in a single `eval_gpu` call
/// with zero host sync. Pass `shared = None` for routed-only execution.
#[inline]
#[allow(dead_code)]
pub fn moe_routed_shared_few_cuda(
    x: &MxArray,
    ids: &MxArray,
    scores: &MxArray,
    routed: &Qwen4MoeRoutedWeights<'_>,
    shared: Option<&Qwen4MoeSharedWeights<'_>>,
) -> Result<Option<MxArray>> {
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let (swg, ssg, sbg, swu, ssu, sbu, swd, ssd, sbd, sgate) = match shared {
        Some(s) => (
            s.gate_w.as_raw_ptr(),
            s.gate_s.as_raw_ptr(),
            s.gate_b.as_raw_ptr(),
            s.up_w.as_raw_ptr(),
            s.up_s.as_raw_ptr(),
            s.up_b.as_raw_ptr(),
            s.down_w.as_raw_ptr(),
            s.down_s.as_raw_ptr(),
            s.down_b.as_raw_ptr(),
            s.shared_gate.as_raw_ptr(),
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
        ),
    };
    let handle = unsafe {
        sys::mlx_qwen4_moe_routed_shared_few_cuda(
            x.as_raw_ptr(),
            ids.as_raw_ptr(),
            scores.as_raw_ptr(),
            routed.gate_w.as_raw_ptr(),
            routed.gate_s.as_raw_ptr(),
            routed.gate_b.as_raw_ptr(),
            routed.up_w.as_raw_ptr(),
            routed.up_s.as_raw_ptr(),
            routed.up_b.as_raw_ptr(),
            routed.down_w.as_raw_ptr(),
            routed.down_s.as_raw_ptr(),
            routed.down_b.as_raw_ptr(),
            routed.mode_gu,
            routed.bits_dn,
            swg,
            ssg,
            sbg,
            swu,
            ssu,
            sbu,
            swd,
            ssd,
            sbd,
            sgate,
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            handle,
            "qwen4_moe_routed_shared_few_cuda",
        )?))
    }
}

/// Fused CUDA MoE prefill primitive (`M >= 1`, designed for `M >= 17`, `H=2560`, `D_FF=640`).
///
/// Runs deterministic route sort + super-block INT8 activation quantization + grouped
/// gate/up/SwiGLU + grouped down + sorted combine (with optional `+ sigmoid(shared_gate) * shared_out`)
/// in a single `eval_gpu` call with zero host sync.
#[inline]
#[allow(dead_code)]
pub fn moe_prefill_cuda(
    x: &MxArray,
    ids: &MxArray,
    scores: &MxArray,
    routed: &Qwen4MoeRoutedWeights<'_>,
    shared: Option<(&MxArray, &MxArray)>,
) -> Result<Option<MxArray>> {
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let (shared_out, shared_gate) = match shared {
        Some((so, sg)) => (so.as_raw_ptr(), sg.as_raw_ptr()),
        None => (std::ptr::null_mut(), std::ptr::null_mut()),
    };
    let handle = unsafe {
        sys::mlx_qwen4_moe_prefill_cuda(
            x.as_raw_ptr(),
            ids.as_raw_ptr(),
            scores.as_raw_ptr(),
            routed.gate_w.as_raw_ptr(),
            routed.gate_s.as_raw_ptr(),
            routed.gate_b.as_raw_ptr(),
            routed.up_w.as_raw_ptr(),
            routed.up_s.as_raw_ptr(),
            routed.up_b.as_raw_ptr(),
            routed.down_w.as_raw_ptr(),
            routed.down_s.as_raw_ptr(),
            routed.down_b.as_raw_ptr(),
            routed.mode_gu,
            routed.bits_dn,
            shared_out,
            shared_gate,
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            handle,
            "qwen4_moe_prefill_cuda",
        )?))
    }
}

/// Fused mHC v2 residual stream inject + 4-stream per-stream RMSNorm (`W=10240`, `H=2560`, `HC=4`).
///
/// When `inject` is `Some((branch, gate))`, returns `(x_out, normed)` where
/// `x_out[m, s, h] = x[m, s, h] + branch[m, h] * gate[m, s]` and `normed` is per-stream RMSNorm
/// of `x_out` with `(norm_w + weight_offset)`. When `inject` is `None`, returns `(x_alias, normed)`.
#[inline]
#[allow(dead_code)]
pub fn inject_norm_cuda(
    x: &MxArray,
    inject: Option<(&MxArray, &MxArray)>,
    norm_w: &MxArray,
    eps: f32,
    weight_offset: f32,
) -> Result<Option<(MxArray, MxArray)>> {
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let (branch_ptr, gate_ptr) = match inject {
        Some((branch, gate)) => (branch.as_raw_ptr(), gate.as_raw_ptr()),
        None => (std::ptr::null_mut(), std::ptr::null_mut()),
    };
    let mut out_x = std::ptr::null_mut();
    let mut out_normed = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_qwen4_inject_norm_cuda(
            x.as_raw_ptr(),
            branch_ptr,
            gate_ptr,
            norm_w.as_raw_ptr(),
            eps,
            weight_offset,
            &mut out_x,
            &mut out_normed,
        )
    };
    if !ok || out_x.is_null() || out_normed.is_null() {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(out_x, "qwen4_inject_norm_cuda:x")?,
        MxArray::from_handle(out_normed, "qwen4_inject_norm_cuda:normed")?,
    )))
}

/// Residual stream injection without RMSNorm on CUDA (`W=10240`, `H=2560`, `HC=4`):
/// `x_out[m, s, h] = bf16(x[m, s, h] + bf16(branch[m, h] * gate[m, s]))`.
#[inline]
#[allow(dead_code)]
pub fn inject_only_cuda(x: &MxArray, branch: &MxArray, gate: &MxArray) -> Result<Option<MxArray>> {
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let mut out_x = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_qwen4_inject_norm_cuda(
            x.as_raw_ptr(),
            branch.as_raw_ptr(),
            gate.as_raw_ptr(),
            std::ptr::null_mut(),
            0.0,
            0.0,
            &mut out_x,
            std::ptr::null_mut(),
        )
    };
    if !ok || out_x.is_null() {
        return Ok(None);
    }
    Ok(Some(MxArray::from_handle(out_x, "qwen4_inject_only_cuda")?))
}

/// Fused mHC v2 `down_proj` (`[320, 10240]` Q8_0Bias) + `SiLU(0.25 * y)` and optional
/// `inject_proj` (`[4, 10240]`) + `2 * sigmoid(0.25 * y)` for `M in 1..=16`.
///
/// Returns `(down_act, Some(inject_gate))` when `inject` is not `None`, or
/// `(down_act, None)` when `inject` is `Qwen4HcInjectWeight::None`.
#[inline]
#[allow(dead_code)]
pub fn hc_down_act_cuda(
    normed: &MxArray,
    w_down: &MxArray,
    s_down: &MxArray,
    b_down: &MxArray,
    inject: Qwen4HcInjectWeight<'_>,
) -> Result<Option<(MxArray, Option<MxArray>)>> {
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let (w_inj, s_inj, b_inj, inj_mode) = match inject {
        Qwen4HcInjectWeight::None => (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
        ),
        Qwen4HcInjectWeight::Q8_0Bias {
            weight,
            scales,
            biases,
        } => (
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases.as_raw_ptr(),
            1,
        ),
        Qwen4HcInjectWeight::DenseBf16(w) => (
            w.as_raw_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            2,
        ),
        Qwen4HcInjectWeight::DenseFp16(w) => (
            w.as_raw_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            3,
        ),
        Qwen4HcInjectWeight::DenseFp32(w) => (
            w.as_raw_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            4,
        ),
    };
    let mut out_down: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_inj: *mut sys::mlx_array = std::ptr::null_mut();
    let out_inj_ptr = if inj_mode != 0 {
        &mut out_inj as *mut *mut sys::mlx_array
    } else {
        std::ptr::null_mut()
    };
    let ok = unsafe {
        sys::mlx_qwen4_hc_down_act_cuda(
            normed.as_raw_ptr(),
            w_down.as_raw_ptr(),
            s_down.as_raw_ptr(),
            b_down.as_raw_ptr(),
            w_inj,
            s_inj,
            b_inj,
            inj_mode,
            &mut out_down,
            out_inj_ptr,
        )
    };
    if !ok || out_down.is_null() || (inj_mode != 0 && out_inj.is_null()) {
        return Ok(None);
    }
    let down = MxArray::from_handle(out_down, "qwen4_hc_down_act_cuda:down")?;
    let inj = if inj_mode != 0 {
        Some(MxArray::from_handle(out_inj, "qwen4_hc_down_act_cuda:inj")?)
    } else {
        None
    };
    Ok(Some((down, inj)))
}

/// Fused mHC v2 `down_proj` (`[rank, W]` dense BF16) + `0.25x` + `SiLU` + optional
/// `inject_proj` (`[4, W]` BF16/FP16/FP32) + `0.25x` + `2*sigmoid` on CUDA.
/// Supports both `(H=2048, W=8192, rank=256)` and `(H=2560, W=10240, rank=320)`
/// across all `M >= 1` (`M == 1` streaming u4, `M >= 2` BF16 TC MMA).
#[inline]
#[allow(dead_code)]
pub fn hc_down_act_bf16_cuda(
    normed: &MxArray,
    w_down: &MxArray,
    inject: Qwen4HcInjectWeight<'_>,
) -> Result<Option<(MxArray, Option<MxArray>)>> {
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let (w_inj, inj_mode) = match inject {
        Qwen4HcInjectWeight::None => (std::ptr::null_mut(), 0),
        Qwen4HcInjectWeight::Q8_0Bias { .. } => return Ok(None),
        Qwen4HcInjectWeight::DenseBf16(w) => (w.as_raw_ptr(), 2),
        Qwen4HcInjectWeight::DenseFp16(w) => (w.as_raw_ptr(), 3),
        Qwen4HcInjectWeight::DenseFp32(w) => (w.as_raw_ptr(), 4),
    };
    let mut out_down: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_inj: *mut sys::mlx_array = std::ptr::null_mut();
    let out_inj_ptr = if inj_mode != 0 {
        &mut out_inj as *mut *mut sys::mlx_array
    } else {
        std::ptr::null_mut()
    };
    let ok = unsafe {
        sys::mlx_qwen4_hc_down_act_cuda(
            normed.as_raw_ptr(),
            w_down.as_raw_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            w_inj,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            inj_mode,
            &mut out_down,
            out_inj_ptr,
        )
    };
    if !ok || out_down.is_null() || (inj_mode != 0 && out_inj.is_null()) {
        unsafe {
            if !out_down.is_null() {
                sys::mlx_array_delete(out_down);
            }
            if !out_inj.is_null() {
                sys::mlx_array_delete(out_inj);
            }
        }
        return Ok(None);
    }
    let down = match MxArray::from_handle(out_down, "qwen4_hc_down_act_bf16_cuda:down") {
        Ok(arr) => arr,
        Err(err) => {
            if !out_inj.is_null() {
                unsafe { sys::mlx_array_delete(out_inj) };
            }
            return Err(err);
        }
    };
    let inj = if inj_mode != 0 {
        Some(MxArray::from_handle(
            out_inj,
            "qwen4_hc_down_act_bf16_cuda:inj",
        )?)
    } else {
        None
    };
    Ok(Some((down, inj)))
}

/// Fused mHC v2 `up_proj` (`[W, rank]` dense BF16) + `sigmoid` + 4-stream weighted mix
/// -> `[.., H]` BF16 across all `M >= 1` without materializing `[M, W]` to DRAM.
/// Supports both `(H=2048, W=8192, rank=256)` and `(H=2560, W=10240, rank=320)`.
#[inline]
#[allow(dead_code)]
pub fn hc_up_mix_bf16_cuda(
    down_act: &MxArray,
    normed: &MxArray,
    w_up: &MxArray,
) -> Result<Option<MxArray>> {
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let handle = unsafe {
        sys::mlx_qwen4_hc_up_mix_cuda(
            down_act.as_raw_ptr(),
            normed.as_raw_ptr(),
            w_up.as_raw_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            handle,
            "qwen4_hc_up_mix_bf16_cuda",
        )?))
    }
}

/// Fused mHC v2 `down_proj` (`[rank, W/4]` u32 + `[rank, W/32]` u8 MXFP8) + `0.25x` + `SiLU`
/// and optional `inject_proj` (MXFP8 or dense BF16/FP16/FP32) + `0.25x` + `2*sigmoid` on CUDA.
/// Supports both `(H=2048, W=8192, rank=256)` and `(H=2560, W=10240, rank=320)` across `M >= 1`
/// (`M == 1` streaming u4, `M >= 2` BF16 TC MMA).
#[inline]
#[allow(dead_code)]
pub fn hc_down_act_mxfp8_cuda(
    normed: &MxArray,
    w_down: &MxArray,
    s_down: &MxArray,
    inject: Qwen4HcInjectWeight<'_>,
    mxfp8_inject: Option<(&MxArray, &MxArray)>,
) -> Result<Option<(MxArray, Option<MxArray>)>> {
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let (w_inj, s_inj, inj_mode) = match (mxfp8_inject, inject) {
        (Some((w, s)), Qwen4HcInjectWeight::None) => (w.as_raw_ptr(), s.as_raw_ptr(), 1),
        (Some(_), _) => return Ok(None),
        (None, Qwen4HcInjectWeight::None) => (std::ptr::null_mut(), std::ptr::null_mut(), 0),
        (None, Qwen4HcInjectWeight::Q8_0Bias { .. }) => return Ok(None),
        (None, Qwen4HcInjectWeight::DenseBf16(w)) => (w.as_raw_ptr(), std::ptr::null_mut(), 2),
        (None, Qwen4HcInjectWeight::DenseFp16(w)) => (w.as_raw_ptr(), std::ptr::null_mut(), 3),
        (None, Qwen4HcInjectWeight::DenseFp32(w)) => (w.as_raw_ptr(), std::ptr::null_mut(), 4),
    };
    let mut out_down: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_inj: *mut sys::mlx_array = std::ptr::null_mut();
    let out_inj_ptr = if inj_mode != 0 {
        &mut out_inj as *mut *mut sys::mlx_array
    } else {
        std::ptr::null_mut()
    };
    let ok = unsafe {
        sys::mlx_qwen4_hc_down_act_cuda(
            normed.as_raw_ptr(),
            w_down.as_raw_ptr(),
            s_down.as_raw_ptr(),
            std::ptr::null_mut(),
            w_inj,
            s_inj,
            std::ptr::null_mut(),
            inj_mode,
            &mut out_down,
            out_inj_ptr,
        )
    };
    if !ok || out_down.is_null() || (inj_mode != 0 && out_inj.is_null()) {
        unsafe {
            if !out_down.is_null() {
                sys::mlx_array_delete(out_down);
            }
            if !out_inj.is_null() {
                sys::mlx_array_delete(out_inj);
            }
        }
        return Ok(None);
    }
    let down = match MxArray::from_handle(out_down, "qwen4_hc_down_act_mxfp8_cuda:down") {
        Ok(arr) => arr,
        Err(err) => {
            if !out_inj.is_null() {
                unsafe { sys::mlx_array_delete(out_inj) };
            }
            return Err(err);
        }
    };
    let inj = if inj_mode != 0 {
        Some(MxArray::from_handle(
            out_inj,
            "qwen4_hc_down_act_mxfp8_cuda:inj",
        )?)
    } else {
        None
    };
    Ok(Some((down, inj)))
}

/// Fused mHC v2 `up_proj` (`[W, rank/4]` u32 + `[W, rank/32]` u8 MXFP8) + `sigmoid` +
/// 4-stream weighted mix -> `[.., H]` BF16 across `M >= 1` without materializing `[M, W]` to DRAM.
/// Supports both `(H=2048, W=8192, rank=256)` and `(H=2560, W=10240, rank=320)`.
#[inline]
#[allow(dead_code)]
pub fn hc_up_mix_mxfp8_cuda(
    down_act: &MxArray,
    normed: &MxArray,
    w_up: &MxArray,
    s_up: &MxArray,
) -> Result<Option<MxArray>> {
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let handle = unsafe {
        sys::mlx_qwen4_hc_up_mix_cuda(
            down_act.as_raw_ptr(),
            normed.as_raw_ptr(),
            w_up.as_raw_ptr(),
            s_up.as_raw_ptr(),
            std::ptr::null_mut(),
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            handle,
            "qwen4_hc_up_mix_mxfp8_cuda",
        )?))
    }
}

/// Fused mHC v2 `up_proj` (`[W, rank]` Q8_0Bias) + `sigmoid` + 4-stream weighted mix
/// -> `[.., H]` BF16 (`M >= 1`). Supports `(H=2048, rank=256)` and `(H=2560, rank=320)`.
#[inline]
#[allow(dead_code)]
pub fn hc_up_mix_cuda(
    down_act: &MxArray,
    normed: &MxArray,
    w_up: &MxArray,
    s_up: &MxArray,
    b_up: &MxArray,
) -> Result<Option<MxArray>> {
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let handle = unsafe {
        sys::mlx_qwen4_hc_up_mix_cuda(
            down_act.as_raw_ptr(),
            normed.as_raw_ptr(),
            w_up.as_raw_ptr(),
            s_up.as_raw_ptr(),
            b_up.as_raw_ptr(),
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(handle, "qwen4_hc_up_mix_cuda")?))
    }
}

/// Fused L2-tiled + 2-stream ping-pong CUDA Hyper-Connections prefill primitive
/// (`inject_norm` + BF16 `hc_down_act` + BF16 `hc_up_mix` in a single `eval_gpu` call).
///
/// Supports `(H=2048, W=8192, R=256)` and `(H=2560, W=10240, R=320)` across `M in 1..=65535`.
/// Keeps per-slice `normed` and `down_act` buffers L2-resident so `[M, 4*H]` `normed` is
/// never materialized to DRAM.
///
/// Returns `Ok(Some((out_x, out_mixed, out_next_gate)))` where `out_x` is the updated
/// residual stream (or a zero-copy alias of `x` when `inject` is `None`), `out_mixed` is
/// `[.., H]` BF16, and `out_next_gate` is `Some([.., 4] BF16)` when `inject_w` is dense
/// BF16/FP16/FP32.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn fused_hc_prefill_cuda(
    x: &MxArray,
    inject: Option<(&MxArray, &MxArray)>,
    norm_w: &MxArray,
    w_down: &MxArray,
    w_up: &MxArray,
    inject_w: Qwen4HcInjectWeight<'_>,
    eps: f32,
    weight_offset: f32,
) -> Result<Option<(MxArray, MxArray, Option<MxArray>)>> {
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let (branch_ptr, prev_gate_ptr) = match inject {
        Some((branch, prev_gate)) => (branch.as_raw_ptr(), prev_gate.as_raw_ptr()),
        None => (std::ptr::null_mut(), std::ptr::null_mut()),
    };
    let (w_inj_ptr, inj_mode) = match inject_w {
        Qwen4HcInjectWeight::None => (std::ptr::null_mut(), 0),
        Qwen4HcInjectWeight::Q8_0Bias { .. } => return Ok(None),
        Qwen4HcInjectWeight::DenseBf16(w) => (w.as_raw_ptr(), 2),
        Qwen4HcInjectWeight::DenseFp16(w) => (w.as_raw_ptr(), 3),
        Qwen4HcInjectWeight::DenseFp32(w) => (w.as_raw_ptr(), 4),
    };
    let mut out_x: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_mixed: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_next_gate: *mut sys::mlx_array = std::ptr::null_mut();
    let out_next_gate_ptr = if inj_mode != 0 {
        &mut out_next_gate as *mut *mut sys::mlx_array
    } else {
        std::ptr::null_mut()
    };
    let ok = unsafe {
        sys::mlx_qwen4_fused_hc_prefill_cuda(
            x.as_raw_ptr(),
            branch_ptr,
            prev_gate_ptr,
            norm_w.as_raw_ptr(),
            w_down.as_raw_ptr(),
            w_up.as_raw_ptr(),
            w_inj_ptr,
            inj_mode,
            eps,
            weight_offset,
            &mut out_x,
            &mut out_mixed,
            out_next_gate_ptr,
        )
    };
    if !ok || out_x.is_null() || out_mixed.is_null() || (inj_mode != 0 && out_next_gate.is_null()) {
        unsafe {
            if !out_x.is_null() {
                sys::mlx_array_delete(out_x);
            }
            if !out_mixed.is_null() {
                sys::mlx_array_delete(out_mixed);
            }
            if !out_next_gate.is_null() {
                sys::mlx_array_delete(out_next_gate);
            }
        }
        return Ok(None);
    }
    let x_arr = match MxArray::from_handle(out_x, "qwen4_fused_hc_prefill_cuda:x") {
        Ok(arr) => arr,
        Err(err) => {
            unsafe {
                sys::mlx_array_delete(out_mixed);
                if !out_next_gate.is_null() {
                    sys::mlx_array_delete(out_next_gate);
                }
            }
            return Err(err);
        }
    };
    let mixed_arr = match MxArray::from_handle(out_mixed, "qwen4_fused_hc_prefill_cuda:mixed") {
        Ok(arr) => arr,
        Err(err) => {
            if !out_next_gate.is_null() {
                unsafe { sys::mlx_array_delete(out_next_gate) };
            }
            return Err(err);
        }
    };
    let next_gate_arr = if inj_mode != 0 {
        Some(MxArray::from_handle(
            out_next_gate,
            "qwen4_fused_hc_prefill_cuda:next_gate",
        )?)
    } else {
        None
    };
    Ok(Some((x_arr, mixed_arr, next_gate_arr)))
}

/// Fused prefill mHC mix (`sigmoid(up) * normed` + 4-stream `mean(-2)`, `W=10240 -> H=2560`).
#[inline]
#[allow(dead_code)]
pub fn prefill_hc_mix_cuda(up: &MxArray, normed: &MxArray) -> Result<Option<MxArray>> {
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let handle =
        unsafe { sys::mlx_qwen4_prefill_hc_mix_cuda(up.as_raw_ptr(), normed.as_raw_ptr()) };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            handle,
            "qwen4_prefill_hc_mix_cuda",
        )?))
    }
}

/// Fused 4-stream mean (`[.., 10240] -> [.., 2560]` BF16, FP32 sum in stream order 0..3 / 4).
#[inline]
#[allow(dead_code)]
pub fn stream_mean_cuda(x: &MxArray) -> Result<Option<MxArray>> {
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let handle = unsafe { sys::mlx_qwen4_stream_mean_cuda(x.as_raw_ptr()) };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            handle,
            "qwen4_stream_mean_cuda",
        )?))
    }
}

/// Fused prefill mHC `up_proj` (`[10240, 320]` symmetric Q8_0) + `sigmoid` +
/// 4-stream weighted mean -> `[.., 2560]` BF16 (bit-exact BF16 MMA, zero
/// `[M, 10240]` DRAM materialization).
#[inline]
#[allow(dead_code)]
pub fn hc_up_mix_prefill_cuda(
    down_act: &MxArray,
    normed: &MxArray,
    w_up: &MxArray,
    s_up: &MxArray,
    b_up: &MxArray,
) -> Result<Option<MxArray>> {
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let handle = unsafe {
        sys::mlx_qwen4_hc_up_mix_prefill_cuda(
            down_act.as_raw_ptr(),
            normed.as_raw_ptr(),
            w_up.as_raw_ptr(),
            s_up.as_raw_ptr(),
            b_up.as_raw_ptr(),
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            handle,
            "qwen4_hc_up_mix_prefill_cuda",
        )?))
    }
}

/// Fused Qwen4 Sparse Attention (QSA) indexer Top-512 + zero-gather Sparse SDPA on CUDA.
///
/// - `q`: `[1, Hq, Q_len, 256]` BF16 (`GQA = Hq / Hkv in 1..=16`)
/// - `k`, `v`: `[1, Hkv, K_cap, 256]` BF16 (strided cache views accepted directly)
/// - `iq`: `[1, 4, Q_len, 128]` or `[4, Q_len, 128]` BF16
/// - `pooled_k`: `[num_blocks_cap, 128]` or `[1, num_blocks_cap, 128]` BF16
/// - `tree_mask`: `Some(uint32[Q_len])` for `mask_mode = 1` (speculative tree, `Q_len <= 16`),
///   `None` for `mask_mode = 0` (causal)
/// - `kv_len`: active KV length (`>= Q_len`, `<= K_cap`); `base_pos = kv_len - Q_len`
/// - `num_blocks`: number of complete 4-token blocks in `pooled_k`
/// - `scale`: SDPA score scale (`1 / sqrt(256)`)
/// - `idx_scale`: positive indexer score scale (`1 / sqrt(128)`)
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn qsa_sparse_sdpa_cuda(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    iq: &MxArray,
    pooled_k: &MxArray,
    tree_mask: Option<&MxArray>,
    kv_len: i32,
    num_blocks: i32,
    scale: f32,
    idx_scale: f32,
    mask_mode: i32,
) -> Result<Option<MxArray>> {
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let tree_mask_ptr = tree_mask.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let handle = unsafe {
        sys::mlx_qwen4_qsa_sparse_sdpa_cuda(
            q.as_raw_ptr(),
            k.as_raw_ptr(),
            v.as_raw_ptr(),
            iq.as_raw_ptr(),
            pooled_k.as_raw_ptr(),
            tree_mask_ptr,
            kv_len,
            num_blocks,
            scale,
            idx_scale,
            mask_mode,
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            handle,
            "qwen4_qsa_sparse_sdpa_cuda",
        )?))
    }
}

/// Fused Qwen4 PLE Layer-1 gate + 3x per-stream RMSNorm + dilated causal depthwise conv1d
/// (`k=4, d=3`, `keep=9`) + SiLU + add (+ optional residual add).
///
/// Returns `(out_x [same shape as x], next_history [9, 10240])` BF16.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn ple_gate_conv_cuda(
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
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let hist_ptr = history.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_x = std::ptr::null_mut();
    let mut out_hist = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_qwen4_ple_gate_conv_cuda(
            x.as_raw_ptr(),
            key.as_raw_ptr(),
            value.as_raw_ptr(),
            norm_key_w.as_raw_ptr(),
            norm_query_w.as_raw_ptr(),
            norm_conv_w.as_raw_ptr(),
            conv_w.as_raw_ptr(),
            hist_ptr,
            std::ptr::null_mut(),
            eps,
            weight_offset,
            fuse_residual,
            &mut out_x,
            &mut out_hist,
            std::ptr::null_mut(),
        )
    };
    if !ok || out_x.is_null() || out_hist.is_null() {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(out_x, "qwen4_ple_gate_conv_cuda:x")?,
        MxArray::from_handle(out_hist, "qwen4_ple_gate_conv_cuda:hist")?,
    )))
}

/// Fused Qwen4 PLE Layer-1 gate + 3x per-stream RMSNorm + dilated causal depthwise conv1d
/// (`k=4, d=3`, `keep=9`) + SiLU + add (+ optional residual add) with in-pass interior
/// checkpoint capture at `ckpt_row` (`0 < ckpt_row < T`).
///
/// Returns `(out_x [same shape as x], next_history [9, 4H], ckpt_history [9, 4H])` BF16.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn ple_gate_conv_cuda_ckpt(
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
    const PLE_CONV_KEEP: usize = 9;
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let x_shape = x.shape()?;
    if x_shape.len() < 2 {
        return Ok(None);
    }
    let Some(&w) = x_shape.last() else {
        return Ok(None);
    };
    if w <= 0 {
        return Ok(None);
    }
    let total = x_shape
        .iter()
        .try_fold(1i64, |acc, &d| acc.checked_mul(d))
        .unwrap_or(0);
    if total <= 0 || total % w != 0 {
        return Ok(None);
    }
    let t = (total / w) as usize;
    if ckpt_row == 0 || ckpt_row >= t {
        return Ok(None);
    }
    let hist_ptr = history.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_x = std::ptr::null_mut();
    let mut out_hist = std::ptr::null_mut();
    let mut out_conv_in = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_qwen4_ple_gate_conv_cuda(
            x.as_raw_ptr(),
            key.as_raw_ptr(),
            value.as_raw_ptr(),
            norm_key_w.as_raw_ptr(),
            norm_query_w.as_raw_ptr(),
            norm_conv_w.as_raw_ptr(),
            conv_w.as_raw_ptr(),
            hist_ptr,
            std::ptr::null_mut(),
            eps,
            weight_offset,
            fuse_residual,
            &mut out_x,
            &mut out_hist,
            &mut out_conv_in,
        )
    };
    if !ok || out_x.is_null() || out_hist.is_null() || out_conv_in.is_null() {
        unsafe {
            if !out_x.is_null() {
                sys::mlx_array_delete(out_x);
            }
            if !out_hist.is_null() {
                sys::mlx_array_delete(out_hist);
            }
            if !out_conv_in.is_null() {
                sys::mlx_array_delete(out_conv_in);
            }
        }
        return Ok(None);
    }
    let x_arr = match MxArray::from_handle(out_x, "qwen4_ple_gate_conv_cuda_ckpt:x") {
        Ok(arr) => arr,
        Err(err) => {
            unsafe {
                sys::mlx_array_delete(out_hist);
                sys::mlx_array_delete(out_conv_in);
            }
            return Err(err);
        }
    };
    let hist_arr = match MxArray::from_handle(out_hist, "qwen4_ple_gate_conv_cuda_ckpt:hist") {
        Ok(arr) => arr,
        Err(err) => {
            unsafe {
                sys::mlx_array_delete(out_conv_in);
            }
            return Err(err);
        }
    };
    let conv_in = MxArray::from_handle(out_conv_in, "qwen4_ple_gate_conv_cuda_ckpt:conv_in")?;
    let ckpt_hist = if ckpt_row >= PLE_CONV_KEEP {
        // Deep-copy the 9-row slice so the tiny checkpoint does not pin the
        // full `[T, W]` `conv_in` prefill allocation.
        conv_in
            .slice_axis(0, (ckpt_row - PLE_CONV_KEEP) as i64, ckpt_row as i64)?
            .deep_copy()?
    } else {
        let need_old = PLE_CONV_KEEP - ckpt_row;
        let tail = match history {
            Some(old) => old.reshape(&[PLE_CONV_KEEP as i64, w])?.slice_axis(
                0,
                ckpt_row as i64,
                PLE_CONV_KEEP as i64,
            )?,
            None => MxArray::zeros(&[need_old as i64, w], Some(DType::BFloat16))?,
        };
        let head = conv_in.slice_axis(0, 0, ckpt_row as i64)?;
        MxArray::concatenate(&tail, &head, 0)?
    };
    Ok(Some((x_arr, hist_arr, ckpt_hist)))
}

/// Tree-aware fused Qwen4 PLE Layer-1 gate + 3x per-stream RMSNorm + dilated
/// depthwise conv1d (`k=4, d=3`, `keep=9`) + SiLU + add (+ optional residual add).
///
/// - `conv_taps`: optional `[T, 4]` `Int32` dilated tap indices (`>= 0` reads
///   `conv_in[idx]`, `-9 <= idx < 0` reads `history[9 + idx]`, `< -9` reads `0`).
///   When `None`, uses linear causal indices `[t-9, t-6, t-3, t]`.
/// - Returns `(out_x [same shape as x], conv_in [T, 10240])` BF16 so tree commit
///   can rebuild exact `[9, 10240]` `ple_conv` history along any accepted branch.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn ple_gate_conv_tree_cuda(
    x: &MxArray,
    key: &MxArray,
    value: &MxArray,
    norm_key_w: &MxArray,
    norm_query_w: &MxArray,
    norm_conv_w: &MxArray,
    conv_w: &MxArray,
    history: Option<&MxArray>,
    conv_taps: Option<&MxArray>,
    eps: f32,
    weight_offset: f32,
    fuse_residual: bool,
) -> Result<Option<(MxArray, MxArray)>> {
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let hist_ptr = history.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let taps_ptr = conv_taps.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_x = std::ptr::null_mut();
    let mut out_conv_in = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_qwen4_ple_gate_conv_cuda(
            x.as_raw_ptr(),
            key.as_raw_ptr(),
            value.as_raw_ptr(),
            norm_key_w.as_raw_ptr(),
            norm_query_w.as_raw_ptr(),
            norm_conv_w.as_raw_ptr(),
            conv_w.as_raw_ptr(),
            hist_ptr,
            taps_ptr,
            eps,
            weight_offset,
            fuse_residual,
            &mut out_x,
            std::ptr::null_mut(),
            &mut out_conv_in,
        )
    };
    if !ok || out_x.is_null() || out_conv_in.is_null() {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(out_x, "qwen4_ple_gate_conv_tree_cuda:x")?,
        MxArray::from_handle(out_conv_in, "qwen4_ple_gate_conv_tree_cuda:conv_in")?,
    )))
}

/// Fused CUDA router FP32 softmax + deterministic top-k + normalize
/// (`E <= 512`, `top_k in 1..=16`, `M >= 1`).
///
/// Returns `(ids: Uint32[..., top_k], scores: Float32[..., top_k])`.
#[inline]
#[allow(dead_code)]
pub fn router_topk_cuda(logits: &MxArray, top_k: usize) -> Result<Option<(MxArray, MxArray)>> {
    if active_backend() != ActiveBackend::CudaGpu || top_k == 0 || top_k > 16 {
        return Ok(None);
    }
    let mut out_ids = std::ptr::null_mut();
    let mut out_scores = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_qwen4_router_topk_cuda(
            logits.as_raw_ptr(),
            top_k as i32,
            &mut out_ids,
            &mut out_scores,
        )
    };
    if !ok || out_ids.is_null() || out_scores.is_null() {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(out_ids, "qwen4_router_topk_cuda:ids")?,
        MxArray::from_handle(out_scores, "qwen4_router_topk_cuda:scores")?,
    )))
}

/// Fused CUDA indexer K-pool compression (1 launch replacing 6-8 MLX ops):
/// `raw [blocks * 4, D]` BF16 -> unweighted F32 mean of 4 rows -> BF16 ->
/// RMSNorm (`norm_w + weight_offset`) -> leading split-half NeoX partial RoPE
/// (standard, YaRN via `inv_freq`, or explicit M-RoPE via `cos_tbl`/`sin_tbl`)
/// -> `[blocks, D]` BF16.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn index_kpool_compress_cuda(
    raw: &MxArray,
    norm_w: &MxArray,
    inv_freq: Option<&MxArray>,
    rope_dims: usize,
    rope_base: f32,
    mscale: f32,
    eps: f32,
    weight_offset: f32,
    start_pos: usize,
    pos_stride: usize,
    cos_tbl: Option<&MxArray>,
    sin_tbl: Option<&MxArray>,
) -> Result<Option<MxArray>> {
    if active_backend() != ActiveBackend::CudaGpu
        || rope_dims > i32::MAX as usize
        || start_pos > i32::MAX as usize
        || pos_stride > i32::MAX as usize
        || cos_tbl.is_some() != sin_tbl.is_some()
        || (inv_freq.is_some() && cos_tbl.is_some())
    {
        return Ok(None);
    }
    let inv_freq_ptr = inv_freq.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let cos_tbl_ptr = cos_tbl.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let sin_tbl_ptr = sin_tbl.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let handle = unsafe {
        sys::mlx_qwen4_index_kpool_compress_cuda(
            raw.as_raw_ptr(),
            norm_w.as_raw_ptr(),
            inv_freq_ptr,
            rope_dims as i32,
            rope_base,
            mscale,
            eps,
            weight_offset,
            start_pos as i32,
            pos_stride as i32,
            cos_tbl_ptr,
            sin_tbl_ptr,
        )
    };
    if handle.is_null() {
        return Ok(None);
    }
    Ok(Some(MxArray::from_handle(
        handle,
        "qwen4_index_kpool_compress_cuda",
    )?))
}

/// Batched single-launch CUDA indexer K-pool gather + compression across `E`
/// extra tree blocks (`mlx_qwen4_index_kpool_compress_gather_cuda`).
///
/// Each block `b in 0..E` gathers 4 BF16 rows from `ik_all [T_tot, D]`
/// (`src_indices[b, k] >= 0`) or `tail_rows[-(src_indices[b, k] + 1)]`
/// (`src_indices[b, k] < 0`, up to 12 committed tail rows), computes the exact
/// 0-ULP mean-of-4 -> RMSNorm -> partial NeoX RoPE (standard or YaRN) at
/// `block_positions[b]`, and writes `[E, D]` BF16 in ONE kernel launch.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn index_kpool_compress_gather_cuda(
    ik_all: &MxArray,
    tail_rows: &[&MxArray],
    src_indices: &MxArray,
    block_positions: &MxArray,
    norm_w: &MxArray,
    inv_freq: Option<&MxArray>,
    rope_dims: usize,
    rope_base: f32,
    mscale: f32,
    eps: f32,
    weight_offset: f32,
) -> Result<Option<MxArray>> {
    if active_backend() != ActiveBackend::CudaGpu
        || rope_dims > i32::MAX as usize
        || tail_rows.len() > 12
    {
        return Ok(None);
    }
    let mut tail_ptrs: [*const sys::mlx_array; 12] = [std::ptr::null(); 12];
    for (idx, row) in tail_rows.iter().enumerate() {
        tail_ptrs[idx] = row.as_raw_ptr() as *const sys::mlx_array;
    }
    let tail_ptr = if tail_rows.is_empty() {
        std::ptr::null()
    } else {
        tail_ptrs.as_ptr()
    };
    let inv_freq_ptr = inv_freq.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let handle = unsafe {
        sys::mlx_qwen4_index_kpool_compress_gather_cuda(
            ik_all.as_raw_ptr(),
            tail_ptr,
            tail_rows.len() as i32,
            src_indices.as_raw_ptr(),
            block_positions.as_raw_ptr(),
            norm_w.as_raw_ptr(),
            inv_freq_ptr,
            rope_dims as i32,
            rope_base,
            mscale,
            eps,
            weight_offset,
        )
    };
    if handle.is_null() {
        return Ok(None);
    }
    Ok(Some(MxArray::from_handle(
        handle,
        "qwen4_index_kpool_compress_gather_cuda",
    )?))
}

/// YaRN- and M-RoPE-capable fused CUDA QK-Norm + non-traditional partial RoPE
/// + in-place KV-cache store (sequential when `depths` is `None`, tree when `Some`).
///
/// Exactly one of `inv_freq` (YaRN) or `(cos_tbl, sin_tbl)` (explicit M-RoPE
/// BF16 `[T, rope_dims/2]` tables) must be provided.
///
/// Returns `(q_out [B, Hq, T, D], k_cache_out, v_cache_out)`.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn qk_norm_rope_kv_store_yarn_cuda(
    q_in: &MxArray,
    k_in: &MxArray,
    v_in: &MxArray,
    q_norm_w: &MxArray,
    k_norm_w: &MxArray,
    inv_freq: Option<&MxArray>,
    depths: Option<&MxArray>,
    k_cache: &MxArray,
    v_cache: &MxArray,
    eps: f32,
    rope_dims: usize,
    rope_scale: f32,
    mscale: f32,
    offset: usize,
    cos_tbl: Option<&MxArray>,
    sin_tbl: Option<&MxArray>,
) -> Result<Option<(MxArray, MxArray, MxArray)>> {
    if active_backend() != ActiveBackend::CudaGpu
        || rope_dims > i32::MAX as usize
        || offset > i32::MAX as usize
        || cos_tbl.is_some() != sin_tbl.is_some()
        || (inv_freq.is_some() && cos_tbl.is_some())
        || (inv_freq.is_none() && cos_tbl.is_none())
    {
        return Ok(None);
    }
    let inv_freq_ptr = inv_freq.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let depths_ptr = depths.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let cos_tbl_ptr = cos_tbl.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let sin_tbl_ptr = sin_tbl.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_q = std::ptr::null_mut();
    let mut out_k = std::ptr::null_mut();
    let mut out_v = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_qwen4_qk_norm_rope_kv_store_yarn_cuda(
            q_in.as_raw_ptr(),
            k_in.as_raw_ptr(),
            v_in.as_raw_ptr(),
            q_norm_w.as_raw_ptr(),
            k_norm_w.as_raw_ptr(),
            inv_freq_ptr,
            depths_ptr,
            k_cache.as_raw_ptr(),
            v_cache.as_raw_ptr(),
            eps,
            rope_dims as i32,
            rope_scale,
            mscale,
            offset as i32,
            &mut out_q,
            &mut out_k,
            &mut out_v,
            cos_tbl_ptr,
            sin_tbl_ptr,
        )
    };
    if !ok || out_q.is_null() || out_k.is_null() || out_v.is_null() {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(out_q, "qwen4_qk_norm_rope_kv_store_yarn_cuda:q")?,
        MxArray::from_handle(out_k, "qwen4_qk_norm_rope_kv_store_yarn_cuda:k")?,
        MxArray::from_handle(out_v, "qwen4_qk_norm_rope_kv_store_yarn_cuda:v")?,
    )))
}

/// Fused CUDA paged QK-Norm + partial NeoX RoPE (standard, YaRN via `inv_freq`,
/// or explicit M-RoPE via `cos_tbl`/`sin_tbl`) + in-place token-major KV pool
/// write (`mlx_qwen4_paged_qk_norm_rope_kv_write_cuda`).
///
/// Supports BF16 pools (`k_scales = None, v_scales = None`) and NVFP4 pools
/// (`k_scales = Some(..), v_scales = Some(..)`).
///
/// Returns `(q_out [1, Hq, T, 256], k_pool_out, v_pool_out, k_scales_out, v_scales_out)`.
#[cfg(not(feature = "test-hooks"))]
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn paged_qk_norm_rope_kv_write_cuda(
    q_in: &MxArray,
    k_in: &MxArray,
    v_in: &MxArray,
    q_norm_w: &MxArray,
    k_norm_w: &MxArray,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    slot_mapping: &MxArray,
    positions: &MxArray,
    inv_freq: Option<&MxArray>,
    eps: f32,
    rope_dims: usize,
    rope_base: f32,
    rope_scale: f32,
    mscale: f32,
    q_head_stride: usize,
    weight_offset: f32,
    cos_tbl: Option<&MxArray>,
    sin_tbl: Option<&MxArray>,
) -> Result<Option<(MxArray, MxArray, MxArray, Option<MxArray>, Option<MxArray>)>> {
    paged_qk_norm_rope_kv_write_cuda_impl(
        q_in,
        k_in,
        v_in,
        q_norm_w,
        k_norm_w,
        k_pool,
        v_pool,
        k_scales,
        v_scales,
        slot_mapping,
        positions,
        inv_freq,
        eps,
        rope_dims,
        rope_base,
        rope_scale,
        mscale,
        q_head_stride,
        weight_offset,
        cos_tbl,
        sin_tbl,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn paged_qk_norm_rope_kv_write_cuda(
    q_in: &MxArray,
    k_in: &MxArray,
    v_in: &MxArray,
    q_norm_w: &MxArray,
    k_norm_w: &MxArray,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    slot_mapping: &MxArray,
    positions: &MxArray,
    inv_freq: Option<&MxArray>,
    eps: f32,
    rope_dims: usize,
    rope_base: f32,
    rope_scale: f32,
    mscale: f32,
    q_head_stride: usize,
    weight_offset: f32,
    cos_tbl: Option<&MxArray>,
    sin_tbl: Option<&MxArray>,
) -> Result<Option<(MxArray, MxArray, MxArray, Option<MxArray>, Option<MxArray>)>> {
    paged_qk_norm_rope_kv_write_cuda_impl(
        q_in,
        k_in,
        v_in,
        q_norm_w,
        k_norm_w,
        k_pool,
        v_pool,
        k_scales,
        v_scales,
        slot_mapping,
        positions,
        inv_freq,
        eps,
        rope_dims,
        rope_base,
        rope_scale,
        mscale,
        q_head_stride,
        weight_offset,
        cos_tbl,
        sin_tbl,
    )
}

#[allow(dead_code, clippy::too_many_arguments)]
fn paged_qk_norm_rope_kv_write_cuda_impl(
    q_in: &MxArray,
    k_in: &MxArray,
    v_in: &MxArray,
    q_norm_w: &MxArray,
    k_norm_w: &MxArray,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    slot_mapping: &MxArray,
    positions: &MxArray,
    inv_freq: Option<&MxArray>,
    eps: f32,
    rope_dims: usize,
    rope_base: f32,
    rope_scale: f32,
    mscale: f32,
    q_head_stride: usize,
    weight_offset: f32,
    cos_tbl: Option<&MxArray>,
    sin_tbl: Option<&MxArray>,
) -> Result<Option<(MxArray, MxArray, MxArray, Option<MxArray>, Option<MxArray>)>> {
    if active_backend() != ActiveBackend::CudaGpu
        || rope_dims > i32::MAX as usize
        || q_head_stride > i32::MAX as usize
        || cos_tbl.is_some() != sin_tbl.is_some()
        || (inv_freq.is_some() && cos_tbl.is_some())
    {
        return Ok(None);
    }
    let ks_ptr = k_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let vs_ptr = v_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let inv_freq_ptr = inv_freq.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let cos_tbl_ptr = cos_tbl.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let sin_tbl_ptr = sin_tbl.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_q = std::ptr::null_mut();
    let mut out_k = std::ptr::null_mut();
    let mut out_v = std::ptr::null_mut();
    let mut out_ks = std::ptr::null_mut();
    let mut out_vs = std::ptr::null_mut();
    let want_scales = k_scales.is_some() && v_scales.is_some();
    let ok = unsafe {
        sys::mlx_qwen4_paged_qk_norm_rope_kv_write_cuda(
            q_in.as_raw_ptr(),
            k_in.as_raw_ptr(),
            v_in.as_raw_ptr(),
            q_norm_w.as_raw_ptr(),
            k_norm_w.as_raw_ptr(),
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            ks_ptr,
            vs_ptr,
            slot_mapping.as_raw_ptr(),
            positions.as_raw_ptr(),
            inv_freq_ptr,
            eps,
            rope_dims as i32,
            rope_base,
            rope_scale,
            mscale,
            q_head_stride as i32,
            weight_offset,
            &mut out_q,
            &mut out_k,
            &mut out_v,
            if want_scales {
                &mut out_ks
            } else {
                std::ptr::null_mut()
            },
            if want_scales {
                &mut out_vs
            } else {
                std::ptr::null_mut()
            },
            cos_tbl_ptr,
            sin_tbl_ptr,
        )
    };
    if !ok || out_q.is_null() || out_k.is_null() || out_v.is_null() {
        return Ok(None);
    }
    let out_ks_arr = if !out_ks.is_null() {
        Some(MxArray::from_handle(
            out_ks,
            "qwen4_paged_qk_norm_rope_kv_write_cuda:k_scales",
        )?)
    } else {
        None
    };
    let out_vs_arr = if !out_vs.is_null() {
        Some(MxArray::from_handle(
            out_vs,
            "qwen4_paged_qk_norm_rope_kv_write_cuda:v_scales",
        )?)
    } else {
        None
    };
    Ok(Some((
        MxArray::from_handle(out_q, "qwen4_paged_qk_norm_rope_kv_write_cuda:q")?,
        MxArray::from_handle(out_k, "qwen4_paged_qk_norm_rope_kv_write_cuda:k_pool")?,
        MxArray::from_handle(out_v, "qwen4_paged_qk_norm_rope_kv_write_cuda:v_pool")?,
        out_ks_arr,
        out_vs_arr,
    )))
}

/// Zero-copy CUDA paged QSA prefill (`Q >= 1`, `B = 1`, `D = 256`, `block_size = 32`)
/// over `LayerKVPool` BF16 or NVFP4 token-major `k_pool`/`v_pool` and BF16 or FP8 E4M3
/// `index_pool`.
///
/// Automatically dispatches causal BF16 Tensor-Core paged FlashAttention-2 when
/// `base_pos + Q <= top_k_blocks * 4` (or `num_index_blocks <= top_k_blocks`),
/// and paged BF16 Tensor-Core indexer + radix top-K + `premerge_bq5` + `qtiled5` /
/// `indep4w` sparse SDPA otherwise. Supports both `base_pos == 0` and incremental
/// prefix-cached `base_pos > 0`.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn paged_qsa_prefill_cuda(
    q: &MxArray,
    iq: Option<&MxArray>,
    iw: Option<&MxArray>,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    index_pool: Option<&MxArray>,
    block_table: &MxArray,
    base_pos: usize,
    num_index_blocks: Option<usize>,
    scale: f32,
    top_k_blocks: usize,
    qg: Option<&MxArray>,
) -> Result<Option<MxArray>> {
    if active_backend() != ActiveBackend::CudaGpu
        || base_pos > i32::MAX as usize
        || top_k_blocks > i32::MAX as usize
    {
        return Ok(None);
    }
    let num_idx = match num_index_blocks {
        Some(n) => {
            if n > i32::MAX as usize {
                return Ok(None);
            }
            n as i32
        }
        None => -1,
    };
    let iq_ptr = iq.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let iw_ptr = iw.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ks_ptr = k_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let vs_ptr = v_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ip_ptr = index_pool.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let qg_ptr = qg.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let handle = unsafe {
        sys::mlx_qwen4_paged_qsa_prefill_cuda(
            q.as_raw_ptr(),
            iq_ptr,
            iw_ptr,
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            ks_ptr,
            vs_ptr,
            ip_ptr,
            block_table.as_raw_ptr(),
            base_pos as i32,
            num_idx,
            scale,
            top_k_blocks as i32,
            qg_ptr,
        )
    };
    if handle.is_null() {
        return Ok(None);
    }
    Ok(Some(MxArray::from_handle(
        handle,
        "qwen4_paged_qsa_prefill_cuda",
    )?))
}

/// Optional extra 4-token blocks completed along tree ancestor chains during
/// paged QSA tree verify (`mask_mode == 1`, solo or multi-lane `L in 1..=32`).
///
/// For `L > 1`, each lane's newly completed extra blocks are concatenated into
/// `extra_index_keys [E_tot, 128]` and `extra_kv_slots [E_tot, 4]` (`1 <= E_tot <= 32`),
/// and each row `q` in lane `l` stores its lane-offset IDs in `row_extra_ids[q, 0..4]`
/// (padded with `-1`) and per-lane unindexed ancestor bitmask (bits `0..lane_tree_len[l]`)
/// in `tail_mask[q]`.
#[allow(dead_code)]
pub struct PagedQsaTreeExtra<'a> {
    /// `[E, 128]` BF16 compressed & RoPE'd newly completed tree blocks (`1 <= E <= 32`).
    pub extra_index_keys: &'a MxArray,
    /// `[E, 4]` Int32 exact physical KV pool slots (`pg * 32 + off`) for each extra block.
    pub extra_kv_slots: &'a MxArray,
    /// `[T_tot, 4]` Int32 per-row lane-offset extra block IDs (`0..E-1`), padded with `-1`.
    pub row_extra_ids: &'a MxArray,
    /// `[T_tot]` Int32 number of extra completed blocks (`0..=4`) per tree row.
    pub row_extra_cnt: &'a MxArray,
    /// `[T_tot]` UInt32 per-lane bitmask (bits `0..lane_tree_len[l]`) of tree ancestors
    /// remaining in the unindexed tail.
    pub tail_mask: &'a MxArray,
}

/// Unified CUDA paged QSA attention for small-query decode, linear DFlash2 verify,
/// solo & multi-lane tree DFlash2 verify (`tree_mask = Some(...)`,
/// `lane_tree_base_pos = Some(Int32[L])`, `lane_tree_len = Some(Int32[L])`), and
/// multi-lane concurrent batches (`T_tot in 1..=32`, `L in 1..=32`, `D = 256`,
/// `block_size = 32`), with optional exact 4-token tree-boundary extra blocks
/// (`mlx_qwen4_paged_qsa_attention_batch_cuda`).
///
/// Dynamically handles mixed dense and sparse rows per lane on-GPU with zero host
/// sync and persistent workspace reuse. In tree mode, bit `j in 0..lane_tree_len[l]`
/// of `tree_mask[q]` (for `l = row_to_lane[q]`) maps strictly to lane `l`'s logical
/// KV position `lane_tree_base_pos[l] + j` through lane `l`'s block table row.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn paged_qsa_attention_batch_lanes_tree_cuda(
    q: &MxArray,
    iq: Option<&MxArray>,
    iw: Option<&MxArray>,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    index_pool: Option<&MxArray>,
    block_table: &MxArray,
    row_to_lane: &MxArray,
    query_ends: &MxArray,
    lane_num_blocks: &MxArray,
    tree_mask: Option<&MxArray>,
    lane_tree_base_pos: Option<&MxArray>,
    lane_tree_len: Option<&MxArray>,
    scale: f32,
    top_k_blocks: usize,
    tree_extra: Option<PagedQsaTreeExtra<'_>>,
) -> Result<Option<MxArray>> {
    if active_backend() != ActiveBackend::CudaGpu || top_k_blocks > i32::MAX as usize {
        return Ok(None);
    }
    let iq_ptr = iq.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let iw_ptr = iw.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ks_ptr = k_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let vs_ptr = v_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ip_ptr = index_pool.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let tm_ptr = tree_mask.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ltbase_ptr = lane_tree_base_pos.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ltlen_ptr = lane_tree_len.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let (eik_ptr, eks_ptr, reid_ptr, rcnt_ptr, tlm_ptr) = match tree_extra {
        Some(ref ex) => (
            ex.extra_index_keys.as_raw_ptr(),
            ex.extra_kv_slots.as_raw_ptr(),
            ex.row_extra_ids.as_raw_ptr(),
            ex.row_extra_cnt.as_raw_ptr(),
            ex.tail_mask.as_raw_ptr(),
        ),
        None => (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        ),
    };
    let handle = unsafe {
        sys::mlx_qwen4_paged_qsa_attention_batch_cuda(
            q.as_raw_ptr(),
            iq_ptr,
            iw_ptr,
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            ks_ptr,
            vs_ptr,
            ip_ptr,
            block_table.as_raw_ptr(),
            row_to_lane.as_raw_ptr(),
            query_ends.as_raw_ptr(),
            lane_num_blocks.as_raw_ptr(),
            tm_ptr,
            ltbase_ptr,
            ltlen_ptr,
            scale,
            top_k_blocks as i32,
            eik_ptr,
            eks_ptr,
            reid_ptr,
            rcnt_ptr,
            tlm_ptr,
        )
    };
    if handle.is_null() {
        return Ok(None);
    }
    Ok(Some(MxArray::from_handle(
        handle,
        "qwen4_paged_qsa_attention_batch_cuda",
    )?))
}

#[derive(Clone)]
pub struct PagedQsaBlockSelection {
    /// `[T_tot, top_k_blocks]` Int32 selected 4-token block IDs (ascending for `0..num_selected[r]`).
    pub block_ids: MxArray,
    /// `[T_tot]` Int32 valid block count per row (`0` when row was dense).
    pub num_selected: MxArray,
    /// `[T_tot]` Int32 `1` if row took dense path, `0` if sparse top-k ran.
    pub row_is_dense: MxArray,
}

/// Variant of [`paged_qsa_attention_batch_lanes_tree_cuda`] that also exports the
/// already-computed 4-token sparse indexer top-K selection (`block_ids`, `num_selected`,
/// `row_is_dense`) directly from the GPU primitive with zero extra copies.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn paged_qsa_attention_batch_lanes_tree_with_blocks_cuda(
    q: &MxArray,
    iq: Option<&MxArray>,
    iw: Option<&MxArray>,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    index_pool: Option<&MxArray>,
    block_table: &MxArray,
    row_to_lane: &MxArray,
    query_ends: &MxArray,
    lane_num_blocks: &MxArray,
    tree_mask: Option<&MxArray>,
    lane_tree_base_pos: Option<&MxArray>,
    lane_tree_len: Option<&MxArray>,
    scale: f32,
    top_k_blocks: usize,
    tree_extra: Option<PagedQsaTreeExtra<'_>>,
) -> Result<Option<(MxArray, PagedQsaBlockSelection)>> {
    if active_backend() != ActiveBackend::CudaGpu || top_k_blocks > i32::MAX as usize {
        return Ok(None);
    }
    let iq_ptr = iq.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let iw_ptr = iw.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ks_ptr = k_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let vs_ptr = v_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ip_ptr = index_pool.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let tm_ptr = tree_mask.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ltbase_ptr = lane_tree_base_pos.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ltlen_ptr = lane_tree_len.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let (eik_ptr, eks_ptr, reid_ptr, rcnt_ptr, tlm_ptr) = match tree_extra {
        Some(ref ex) => (
            ex.extra_index_keys.as_raw_ptr(),
            ex.extra_kv_slots.as_raw_ptr(),
            ex.row_extra_ids.as_raw_ptr(),
            ex.row_extra_cnt.as_raw_ptr(),
            ex.tail_mask.as_raw_ptr(),
        ),
        None => (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        ),
    };
    let mut out_attn: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_block_ids: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_num_selected: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_row_is_dense: *mut sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_qwen4_paged_qsa_attention_batch_with_blocks_cuda(
            q.as_raw_ptr(),
            iq_ptr,
            iw_ptr,
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            ks_ptr,
            vs_ptr,
            ip_ptr,
            block_table.as_raw_ptr(),
            row_to_lane.as_raw_ptr(),
            query_ends.as_raw_ptr(),
            lane_num_blocks.as_raw_ptr(),
            tm_ptr,
            ltbase_ptr,
            ltlen_ptr,
            scale,
            top_k_blocks as i32,
            eik_ptr,
            eks_ptr,
            reid_ptr,
            rcnt_ptr,
            tlm_ptr,
            &mut out_attn,
            &mut out_block_ids,
            &mut out_num_selected,
            &mut out_row_is_dense,
        )
    };
    if !ok
        || out_attn.is_null()
        || out_block_ids.is_null()
        || out_num_selected.is_null()
        || out_row_is_dense.is_null()
    {
        unsafe {
            if !out_attn.is_null() {
                sys::mlx_array_delete(out_attn);
            }
            if !out_block_ids.is_null() {
                sys::mlx_array_delete(out_block_ids);
            }
            if !out_num_selected.is_null() {
                sys::mlx_array_delete(out_num_selected);
            }
            if !out_row_is_dense.is_null() {
                sys::mlx_array_delete(out_row_is_dense);
            }
        }
        return Ok(None);
    }
    let attn = match MxArray::from_handle(
        out_attn,
        "qwen4_paged_qsa_attention_batch_with_blocks_cuda:attn",
    ) {
        Ok(arr) => arr,
        Err(err) => {
            unsafe {
                sys::mlx_array_delete(out_block_ids);
                sys::mlx_array_delete(out_num_selected);
                sys::mlx_array_delete(out_row_is_dense);
            }
            return Err(err);
        }
    };
    let block_ids = match MxArray::from_handle(
        out_block_ids,
        "qwen4_paged_qsa_attention_batch_with_blocks_cuda:block_ids",
    ) {
        Ok(arr) => arr,
        Err(err) => {
            unsafe {
                sys::mlx_array_delete(out_num_selected);
                sys::mlx_array_delete(out_row_is_dense);
            }
            return Err(err);
        }
    };
    let num_selected = match MxArray::from_handle(
        out_num_selected,
        "qwen4_paged_qsa_attention_batch_with_blocks_cuda:num_selected",
    ) {
        Ok(arr) => arr,
        Err(err) => {
            unsafe {
                sys::mlx_array_delete(out_row_is_dense);
            }
            return Err(err);
        }
    };
    let row_is_dense = MxArray::from_handle(
        out_row_is_dense,
        "qwen4_paged_qsa_attention_batch_with_blocks_cuda:row_is_dense",
    )?;
    Ok(Some((
        attn,
        PagedQsaBlockSelection {
            block_ids,
            num_selected,
            row_is_dense,
        },
    )))
}

/// Solo-lane (`L == 1`) convenience facade for [`paged_qsa_attention_batch_lanes_tree_cuda`]
/// taking a scalar `tree_base_pos` and deriving `lane_tree_len = [T_tot]` when `tree_mask`
/// is `Some`.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn paged_qsa_attention_batch_tree_cuda(
    q: &MxArray,
    iq: Option<&MxArray>,
    iw: Option<&MxArray>,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    index_pool: Option<&MxArray>,
    block_table: &MxArray,
    row_to_lane: &MxArray,
    query_ends: &MxArray,
    lane_num_blocks: &MxArray,
    tree_mask: Option<&MxArray>,
    tree_base_pos: usize,
    scale: f32,
    top_k_blocks: usize,
    tree_extra: Option<PagedQsaTreeExtra<'_>>,
) -> Result<Option<MxArray>> {
    if active_backend() != ActiveBackend::CudaGpu
        || tree_base_pos > i32::MAX as usize
        || top_k_blocks > i32::MAX as usize
    {
        return Ok(None);
    }
    let (ltbase_owned, ltlen_owned) = if tree_mask.is_some() {
        let t_tot = q.shape_at(2)?;
        if !(1..=32).contains(&t_tot) {
            return Ok(None);
        }
        (
            Some(MxArray::from_int32(&[tree_base_pos as i32], &[1])?),
            Some(MxArray::from_int32(&[t_tot as i32], &[1])?),
        )
    } else {
        (None, None)
    };
    paged_qsa_attention_batch_lanes_tree_cuda(
        q,
        iq,
        iw,
        k_pool,
        v_pool,
        k_scales,
        v_scales,
        index_pool,
        block_table,
        row_to_lane,
        query_ends,
        lane_num_blocks,
        tree_mask,
        ltbase_owned.as_ref(),
        ltlen_owned.as_ref(),
        scale,
        top_k_blocks,
        tree_extra,
    )
}

/// Convenience facade for [`paged_qsa_attention_batch_tree_cuda`] without extra
/// tree-boundary blocks.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn paged_qsa_attention_batch_cuda(
    q: &MxArray,
    iq: Option<&MxArray>,
    iw: Option<&MxArray>,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    index_pool: Option<&MxArray>,
    block_table: &MxArray,
    row_to_lane: &MxArray,
    query_ends: &MxArray,
    lane_num_blocks: &MxArray,
    tree_mask: Option<&MxArray>,
    tree_base_pos: usize,
    scale: f32,
    top_k_blocks: usize,
) -> Result<Option<MxArray>> {
    paged_qsa_attention_batch_tree_cuda(
        q,
        iq,
        iw,
        k_pool,
        v_pool,
        k_scales,
        v_scales,
        index_pool,
        block_table,
        row_to_lane,
        query_ends,
        lane_num_blocks,
        tree_mask,
        tree_base_pos,
        scale,
        top_k_blocks,
        None,
    )
}

/// CUDA GPU gather from token-major paged KV pools (`BF16`, `INT8 + scales`,
/// or `NVFP4 + UE4M3 scales`) by absolute slot index (`mlx_qwen4_gather_pages_cuda`).
#[cfg(not(feature = "test-hooks"))]
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn gather_pages_cuda(
    keys: &MxArray,
    values: &MxArray,
    key_scales: Option<&MxArray>,
    value_scales: Option<&MxArray>,
    slots: &MxArray,
    heads: usize,
    dim: usize,
    block_size: usize,
) -> Result<Option<(MxArray, MxArray)>> {
    gather_pages_cuda_impl(
        keys,
        values,
        key_scales,
        value_scales,
        slots,
        heads,
        dim,
        block_size,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn gather_pages_cuda(
    keys: &MxArray,
    values: &MxArray,
    key_scales: Option<&MxArray>,
    value_scales: Option<&MxArray>,
    slots: &MxArray,
    heads: usize,
    dim: usize,
    block_size: usize,
) -> Result<Option<(MxArray, MxArray)>> {
    gather_pages_cuda_impl(
        keys,
        values,
        key_scales,
        value_scales,
        slots,
        heads,
        dim,
        block_size,
    )
}

#[allow(dead_code, clippy::too_many_arguments)]
fn gather_pages_cuda_impl(
    keys: &MxArray,
    values: &MxArray,
    key_scales: Option<&MxArray>,
    value_scales: Option<&MxArray>,
    slots: &MxArray,
    heads: usize,
    dim: usize,
    block_size: usize,
) -> Result<Option<(MxArray, MxArray)>> {
    if active_backend() != ActiveBackend::CudaGpu
        || heads > i32::MAX as usize
        || dim > i32::MAX as usize
        || block_size > i32::MAX as usize
    {
        return Ok(None);
    }
    let ks_ptr = key_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let vs_ptr = value_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let (mut ko, mut vo) = (std::ptr::null_mut(), std::ptr::null_mut());
    let ok = unsafe {
        sys::mlx_qwen4_gather_pages_cuda(
            keys.as_raw_ptr(),
            values.as_raw_ptr(),
            ks_ptr,
            vs_ptr,
            slots.as_raw_ptr(),
            heads as i32,
            dim as i32,
            block_size as i32,
            &mut ko,
            &mut vo,
        )
    };
    if !ok || ko.is_null() || vo.is_null() {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(ko, "qwen4_gather_pages_cuda:keys")?,
        MxArray::from_handle(vo, "qwen4_gather_pages_cuda:values")?,
    )))
}

/// CUDA GPU sparse window gather combining token-major paged KV pools and
/// fresh chunk rows (`mlx_qwen4_gather_window_cuda`).
#[cfg(not(feature = "test-hooks"))]
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn gather_window_cuda(
    keys: &MxArray,
    values: &MxArray,
    key_scales: Option<&MxArray>,
    value_scales: Option<&MxArray>,
    table: &MxArray,
    tokens: &MxArray,
    fresh_k: &MxArray,
    fresh_v: &MxArray,
    base: usize,
    block_size: usize,
) -> Result<Option<(MxArray, MxArray)>> {
    gather_window_cuda_impl(
        keys,
        values,
        key_scales,
        value_scales,
        table,
        tokens,
        fresh_k,
        fresh_v,
        base,
        block_size,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn gather_window_cuda(
    keys: &MxArray,
    values: &MxArray,
    key_scales: Option<&MxArray>,
    value_scales: Option<&MxArray>,
    table: &MxArray,
    tokens: &MxArray,
    fresh_k: &MxArray,
    fresh_v: &MxArray,
    base: usize,
    block_size: usize,
) -> Result<Option<(MxArray, MxArray)>> {
    gather_window_cuda_impl(
        keys,
        values,
        key_scales,
        value_scales,
        table,
        tokens,
        fresh_k,
        fresh_v,
        base,
        block_size,
    )
}

#[allow(dead_code, clippy::too_many_arguments)]
fn gather_window_cuda_impl(
    keys: &MxArray,
    values: &MxArray,
    key_scales: Option<&MxArray>,
    value_scales: Option<&MxArray>,
    table: &MxArray,
    tokens: &MxArray,
    fresh_k: &MxArray,
    fresh_v: &MxArray,
    base: usize,
    block_size: usize,
) -> Result<Option<(MxArray, MxArray)>> {
    if active_backend() != ActiveBackend::CudaGpu
        || base > i32::MAX as usize
        || block_size > i32::MAX as usize
    {
        return Ok(None);
    }
    let ks_ptr = key_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let vs_ptr = value_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let (mut ko, mut vo) = (std::ptr::null_mut(), std::ptr::null_mut());
    let ok = unsafe {
        sys::mlx_qwen4_gather_window_cuda(
            keys.as_raw_ptr(),
            values.as_raw_ptr(),
            ks_ptr,
            vs_ptr,
            table.as_raw_ptr(),
            tokens.as_raw_ptr(),
            fresh_k.as_raw_ptr(),
            fresh_v.as_raw_ptr(),
            base as i32,
            block_size as i32,
            &mut ko,
            &mut vo,
        )
    };
    if !ok || ko.is_null() || vo.is_null() {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(ko, "qwen4_gather_window_cuda:keys")?,
        MxArray::from_handle(vo, "qwen4_gather_window_cuda:values")?,
    )))
}

/// In-place overlap-safe CUDA compaction of `keep <= 16` rows from `src_slots[j]`
/// to `dst_slots[j]` inside BF16 or NVFP4 token-major `k_pool`/`v_pool`
/// (`mlx_qwen4_paged_kv_compact_rows_cuda`).
#[cfg(not(feature = "test-hooks"))]
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn paged_kv_compact_rows_cuda(
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    src_slots: &MxArray,
    dst_slots: &MxArray,
    keep: usize,
) -> Result<Option<(MxArray, MxArray, Option<MxArray>, Option<MxArray>)>> {
    paged_kv_compact_rows_cuda_impl(
        k_pool, v_pool, k_scales, v_scales, src_slots, dst_slots, keep,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn paged_kv_compact_rows_cuda(
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    src_slots: &MxArray,
    dst_slots: &MxArray,
    keep: usize,
) -> Result<Option<(MxArray, MxArray, Option<MxArray>, Option<MxArray>)>> {
    paged_kv_compact_rows_cuda_impl(
        k_pool, v_pool, k_scales, v_scales, src_slots, dst_slots, keep,
    )
}

#[allow(dead_code, clippy::too_many_arguments)]
fn paged_kv_compact_rows_cuda_impl(
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    src_slots: &MxArray,
    dst_slots: &MxArray,
    keep: usize,
) -> Result<Option<(MxArray, MxArray, Option<MxArray>, Option<MxArray>)>> {
    if active_backend() != ActiveBackend::CudaGpu || keep > 16 {
        return Ok(None);
    }
    let ks_ptr = k_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let vs_ptr = v_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let want_scales = k_scales.is_some() && v_scales.is_some();
    let (mut ok_k, mut ok_v) = (std::ptr::null_mut(), std::ptr::null_mut());
    let (mut ok_ks, mut ok_vs) = (std::ptr::null_mut(), std::ptr::null_mut());
    let ok = unsafe {
        sys::mlx_qwen4_paged_kv_compact_rows_cuda(
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            ks_ptr,
            vs_ptr,
            src_slots.as_raw_ptr(),
            dst_slots.as_raw_ptr(),
            keep as i32,
            &mut ok_k,
            &mut ok_v,
            if want_scales {
                &mut ok_ks
            } else {
                std::ptr::null_mut()
            },
            if want_scales {
                &mut ok_vs
            } else {
                std::ptr::null_mut()
            },
        )
    };
    if !ok || ok_k.is_null() || ok_v.is_null() {
        return Ok(None);
    }
    let out_ks_arr = if !ok_ks.is_null() {
        Some(MxArray::from_handle(
            ok_ks,
            "qwen4_paged_kv_compact_rows_cuda:k_scales",
        )?)
    } else {
        None
    };
    let out_vs_arr = if !ok_vs.is_null() {
        Some(MxArray::from_handle(
            ok_vs,
            "qwen4_paged_kv_compact_rows_cuda:v_scales",
        )?)
    } else {
        None
    };
    Ok(Some((
        MxArray::from_handle(ok_k, "qwen4_paged_kv_compact_rows_cuda:k_pool")?,
        MxArray::from_handle(ok_v, "qwen4_paged_kv_compact_rows_cuda:v_pool")?,
        out_ks_arr,
        out_vs_arr,
    )))
}

/// Batched in-place overlap-safe CUDA compaction across `1..=16` lanes
/// (each `keep_l <= 16` rows, disjoint physical slots across lanes) inside
/// BF16 or NVFP4 token-major `k_pool`/`v_pool`
/// (`mlx_qwen4_paged_kv_compact_rows_batch_cuda`).
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn paged_kv_compact_rows_batch_cuda(
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    src_slots: &MxArray,
    dst_slots: &MxArray,
    lane_offsets: &[i32],
) -> Result<Option<(MxArray, MxArray, Option<MxArray>, Option<MxArray>)>> {
    if active_backend() != ActiveBackend::CudaGpu
        || k_scales.is_some() != v_scales.is_some()
        || lane_offsets.len() < 2
        || lane_offsets.len() > 17
    {
        return Ok(None);
    }
    let num_lanes = (lane_offsets.len() - 1) as i32;
    let ks_ptr = k_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let vs_ptr = v_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let want_scales = k_scales.is_some() && v_scales.is_some();
    let (mut ok_k, mut ok_v) = (std::ptr::null_mut(), std::ptr::null_mut());
    let (mut ok_ks, mut ok_vs) = (std::ptr::null_mut(), std::ptr::null_mut());
    let ok = unsafe {
        sys::mlx_qwen4_paged_kv_compact_rows_batch_cuda(
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            ks_ptr,
            vs_ptr,
            src_slots.as_raw_ptr(),
            dst_slots.as_raw_ptr(),
            lane_offsets.as_ptr(),
            num_lanes,
            &mut ok_k,
            &mut ok_v,
            if want_scales {
                &mut ok_ks
            } else {
                std::ptr::null_mut()
            },
            if want_scales {
                &mut ok_vs
            } else {
                std::ptr::null_mut()
            },
        )
    };
    if !ok
        || ok_k.is_null()
        || ok_v.is_null()
        || (want_scales && (ok_ks.is_null() || ok_vs.is_null()))
    {
        unsafe {
            for ptr in [ok_k, ok_v, ok_ks, ok_vs] {
                if !ptr.is_null() {
                    sys::mlx_array_delete(ptr);
                }
            }
        }
        return Ok(None);
    }
    let out_k = match MxArray::from_handle(ok_k, "qwen4_paged_kv_compact_rows_batch_cuda:k_pool") {
        Ok(arr) => arr,
        Err(err) => {
            unsafe {
                for ptr in [ok_v, ok_ks, ok_vs] {
                    if !ptr.is_null() {
                        sys::mlx_array_delete(ptr);
                    }
                }
            }
            return Err(err);
        }
    };
    let out_v = match MxArray::from_handle(ok_v, "qwen4_paged_kv_compact_rows_batch_cuda:v_pool") {
        Ok(arr) => arr,
        Err(err) => {
            unsafe {
                for ptr in [ok_ks, ok_vs] {
                    if !ptr.is_null() {
                        sys::mlx_array_delete(ptr);
                    }
                }
            }
            return Err(err);
        }
    };
    let out_ks = if !ok_ks.is_null() {
        match MxArray::from_handle(ok_ks, "qwen4_paged_kv_compact_rows_batch_cuda:k_scales") {
            Ok(arr) => Some(arr),
            Err(err) => {
                unsafe {
                    if !ok_vs.is_null() {
                        sys::mlx_array_delete(ok_vs);
                    }
                }
                return Err(err);
            }
        }
    } else {
        None
    };
    let out_vs = if !ok_vs.is_null() {
        Some(MxArray::from_handle(
            ok_vs,
            "qwen4_paged_kv_compact_rows_batch_cuda:v_scales",
        )?)
    } else {
        None
    };
    Ok(Some((out_k, out_v, out_ks, out_vs)))
}

/// Zero-D2H CUDA builder for the DFlash2 long-context archive virtual-window
/// gather index vector `[window_rows]` Int32
/// (`mlx_qwen4_build_archive_gather_idx_cuda`).
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn build_archive_gather_idx_cuda(
    block_ids: &MxArray,
    num_selected: &MxArray,
    row_is_dense: &MxArray,
    row_idx: usize,
    archive_start: i64,
    archive_end: i64,
    archive_cap: i64,
    window_rows: usize,
    max_blocks: usize,
    min_blocks: usize,
) -> Result<Option<MxArray>> {
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let Ok(row_idx_i32) = i32::try_from(row_idx) else {
        return Ok(None);
    };
    let Ok(window_rows_i32) = i32::try_from(window_rows) else {
        return Ok(None);
    };
    let Ok(max_blocks_i32) = i32::try_from(max_blocks) else {
        return Ok(None);
    };
    let Ok(min_blocks_i32) = i32::try_from(min_blocks) else {
        return Ok(None);
    };
    let ptr = unsafe {
        sys::mlx_qwen4_build_archive_gather_idx_cuda(
            block_ids.as_raw_ptr(),
            num_selected.as_raw_ptr(),
            row_is_dense.as_raw_ptr(),
            row_idx_i32,
            archive_start,
            archive_end,
            archive_cap,
            window_rows_i32,
            max_blocks_i32,
            min_blocks_i32,
        )
    };
    if ptr.is_null() {
        return Ok(None);
    }
    Ok(Some(MxArray::from_handle(
        ptr,
        "qwen4_build_archive_gather_idx_cuda",
    )?))
}

/// Batched multi-lane deferred-fold CUDA GDN verify kernel
/// (`mlx_qwen4_gdn_verify_batch_cuda`, deferred mode: 2 launches per layer).
///
/// Exact contract parity with [`super::metal::gdn_verify_batch_deferred`] and
/// bit-accurate with single-lane CUDA GDN (`scale` is `-exp(A_log)` or `ssm_a`).
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn gdn_verify_batch_deferred_cuda(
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
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let mut raw = [std::ptr::null_mut(); 7];
    let ok = unsafe {
        sys::mlx_qwen4_gdn_verify_batch_cuda(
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
        out: MxArray::from_handle(raw[0], "qwen4_gdn_verify_batch_cuda:out")?,
        state_out: MxArray::from_handle(raw[1], "qwen4_gdn_verify_batch_cuda:state_out")?,
        conv_out: MxArray::from_handle(raw[2], "qwen4_gdn_verify_batch_cuda:conv_out")?,
        k_tape: MxArray::from_handle(raw[3], "qwen4_gdn_verify_batch_cuda:k_tape")?,
        v_tape: MxArray::from_handle(raw[4], "qwen4_gdn_verify_batch_cuda:v_tape")?,
        g_tape: MxArray::from_handle(raw[5], "qwen4_gdn_verify_batch_cuda:g_tape")?,
        beta_tape: MxArray::from_handle(raw[6], "qwen4_gdn_verify_batch_cuda:beta_tape")?,
    }))
}

/// Batched multi-lane direct (non-deferred) CUDA GDN step
/// (`mlx_qwen4_gdn_verify_batch_cuda` with `prev_* = null`, 2 launches per layer).
///
/// Advances each lane's state and conv history directly through its current-wave
/// rows `[row_offsets[l]..row_offsets[l+1])`, returning
/// `(out [1, T_tot, 6144], next_states [L, 48, 128, 128], next_conv_states [L, hist_len, 10240])`.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn gdn_verify_batch_direct_cuda(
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
    row_offsets: &MxArray,
    eps: f64,
    tiled_heads: bool,
) -> Result<Option<(MxArray, MxArray, MxArray)>> {
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let mut raw = [std::ptr::null_mut(); 3];
    let ok = unsafe {
        sys::mlx_qwen4_gdn_verify_batch_cuda(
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
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            row_offsets.as_raw_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            eps,
            tiled_heads,
            raw.as_mut_ptr(),
        )
    };
    if !ok {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(raw[0], "qwen4_gdn_verify_batch_direct_cuda:out")?,
        MxArray::from_handle(raw[1], "qwen4_gdn_verify_batch_direct_cuda:next_states")?,
        MxArray::from_handle(
            raw[2],
            "qwen4_gdn_verify_batch_direct_cuda:next_conv_states",
        )?,
    )))
}

/// Zero-copy per-lane multi-pointer deferred-fold CUDA GDN verify kernel
/// (`mlx_qwen4_gdn_verify_batch_lanes_cuda`, `1 <= state_ins.len() <= 4`).
///
/// Borrowed entrypoint: strictly non-mutating. Each lane `l` reads its own
/// `[1, Hv, 128, 128]` FP32 `state_ins[l]` directly without `concatenate_many`.
/// Bit `l` of `active_prev_mask` must be set iff `prev_keep[l] > 0`; inactive
/// lanes alias `state_ins[l]` read-only with zero state allocation or write,
/// while active lanes always allocate a fresh output buffer so borrowed
/// `state_ins[l]` remain preserved for rollback or later consumers.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn gdn_verify_batch_deferred_lanes_cuda(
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
    row_offsets: &MxArray,
    prev_row_offsets: &MxArray,
    prev_keep: &MxArray,
    active_prev_mask: u32,
    eps: f64,
    tiled_heads: bool,
) -> Result<Option<GdnVerifyBatchLanesOutputs>> {
    let num_lanes = state_ins.len();
    if active_backend() != ActiveBackend::CudaGpu || num_lanes == 0 || num_lanes > 4 {
        return Ok(None);
    }
    let mut state_ptrs: [*const sys::mlx_array; 4] = [std::ptr::null(); 4];
    for (i, s) in state_ins.iter().enumerate() {
        state_ptrs[i] = s.as_raw_ptr() as *const sys::mlx_array;
    }
    let mut raw = [std::ptr::null_mut(); 10];
    let ok = unsafe {
        sys::mlx_qwen4_gdn_verify_batch_lanes_cuda(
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
            row_offsets.as_raw_ptr(),
            prev_row_offsets.as_raw_ptr(),
            prev_keep.as_raw_ptr(),
            // Borrowed entrypoint is strictly non-mutating: mask out bits 8..11
            // (`kGdnLanesInplaceStateMask`).
            active_prev_mask & !0x0F00u32,
            eps,
            tiled_heads,
            raw.as_mut_ptr(),
        )
    };
    if !ok {
        return Ok(None);
    }
    let out = MxArray::from_handle(raw[0], "qwen4_gdn_verify_batch_lanes_cuda:out")?;
    let conv_out = MxArray::from_handle(raw[1], "qwen4_gdn_verify_batch_lanes_cuda:conv_out")?;
    let k_tape = MxArray::from_handle(raw[2], "qwen4_gdn_verify_batch_lanes_cuda:k_tape")?;
    let v_tape = MxArray::from_handle(raw[3], "qwen4_gdn_verify_batch_lanes_cuda:v_tape")?;
    let g_tape = MxArray::from_handle(raw[4], "qwen4_gdn_verify_batch_lanes_cuda:g_tape")?;
    let beta_tape = MxArray::from_handle(raw[5], "qwen4_gdn_verify_batch_lanes_cuda:beta_tape")?;
    let mut state_outs = Vec::with_capacity(num_lanes);
    for l in 0..num_lanes {
        state_outs.push(MxArray::from_handle(
            raw[6 + l],
            "qwen4_gdn_verify_batch_lanes_cuda:state_out",
        )?);
    }
    Ok(Some(GdnVerifyBatchLanesOutputs {
        out,
        state_outs,
        conv_out,
        k_tape,
        v_tape,
        g_tape,
        beta_tape,
    }))
}

/// Owned zero-copy per-lane multi-pointer deferred-fold CUDA GDN verify kernel
/// (`mlx_qwen4_gdn_verify_batch_lanes_cuda`, `1 <= state_ins.len() <= 4`).
///
/// Consumes owned `state_ins`. Active lanes (`(active_prev_mask & (1 << l)) != 0`)
/// whose input state is uniquely owned in Rust (`Arc::strong_count == 1`),
/// already evaluated (`mlx_array_is_available`), and uniquely owned in native
/// MLX (`is_donatable()`, contiguous, 16-byte aligned, buffer-disjoint) fold
/// `0..prev_keep[l]` in-place with zero `cu::malloc_async` and zero sm_121
/// graph splits; inactive lanes alias read-only with zero writes; shared or
/// unevaluated active lanes fall back to allocating a fresh output buffer.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn gdn_verify_batch_deferred_lanes_owned_cuda(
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
    row_offsets: &MxArray,
    prev_row_offsets: &MxArray,
    prev_keep: &MxArray,
    active_prev_mask: u32,
    eps: f64,
    tiled_heads: bool,
) -> Result<GdnDeferredLanesOutcome> {
    let num_lanes = state_ins.len();
    if active_backend() != ActiveBackend::CudaGpu || num_lanes == 0 || num_lanes > 4 {
        return Ok(GdnDeferredLanesOutcome::Unsupported(state_ins));
    }
    let mut inplace_state_mask = 0u32;
    let mut state_ptrs: [*const sys::mlx_array; 4] = [std::ptr::null(); 4];
    for (l, s) in state_ins.iter().enumerate() {
        state_ptrs[l] = s.as_raw_ptr() as *const sys::mlx_array;
        if l < 4
            && (active_prev_mask & (1u32 << l)) != 0
            && std::sync::Arc::strong_count(&s.handle) == 1
            && unsafe { sys::mlx_array_is_available(s.as_raw_ptr()) }
        {
            inplace_state_mask |= 1u32 << l;
        }
    }
    let packed_mask = (active_prev_mask & !0x0F00u32) | ((inplace_state_mask & 0xFu32) << 8);
    let n_out = 6 + num_lanes;
    let mut raw = [std::ptr::null_mut(); 10];
    let ok = unsafe {
        sys::mlx_qwen4_gdn_verify_batch_lanes_cuda(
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
            row_offsets.as_raw_ptr(),
            prev_row_offsets.as_raw_ptr(),
            prev_keep.as_raw_ptr(),
            packed_mask,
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
    let out = MxArray::from_handle(raw[0], "qwen4_gdn_verify_batch_lanes_cuda:out")?;
    let conv_out = MxArray::from_handle(raw[1], "qwen4_gdn_verify_batch_lanes_cuda:conv_out")?;
    let k_tape = MxArray::from_handle(raw[2], "qwen4_gdn_verify_batch_lanes_cuda:k_tape")?;
    let v_tape = MxArray::from_handle(raw[3], "qwen4_gdn_verify_batch_lanes_cuda:v_tape")?;
    let g_tape = MxArray::from_handle(raw[4], "qwen4_gdn_verify_batch_lanes_cuda:g_tape")?;
    let beta_tape = MxArray::from_handle(raw[5], "qwen4_gdn_verify_batch_lanes_cuda:beta_tape")?;
    let mut state_outs = Vec::with_capacity(num_lanes);
    for &ptr in &raw[6..6 + num_lanes] {
        state_outs.push(MxArray::from_handle(
            ptr,
            "qwen4_gdn_verify_batch_lanes_cuda:state_out",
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

/// Outcome of [`gdn_verify_batch_direct_lanes_cuda`].
///
/// Consuming owned `state_ins` lets the direct step donate uniquely owned lane
/// buffers in-place and release the input handles before returning lazy
/// outputs, preventing callers from attaching post-construction lazy consumers
/// to a donated state. When unsupported, the untouched `state_ins` are returned.
#[allow(dead_code)]
pub enum GdnDirectLanesOutcome {
    Ready {
        out: MxArray,
        next_states: Vec<MxArray>,
        next_convs: MxArray,
    },
    Unsupported(Vec<MxArray>),
}

/// Zero-copy per-lane multi-pointer direct (non-deferred) CUDA GDN step
/// (`mlx_qwen4_gdn_verify_batch_direct_lanes_cuda`, `1 <= state_ins.len() <= 4`).
///
/// Consumes owned `state_ins`. Each lane whose input state is uniquely owned in
/// Rust (`Arc::strong_count == 1`), already evaluated (`mlx_array_is_available`),
/// and uniquely owned in native MLX (no views or pending lazy consumers,
/// contiguous, 16-byte aligned, buffer-disjoint) mutates in-place with zero
/// allocation and zero concatenation copy; all input handles are dropped before
/// lazy outputs are returned so no later lazy consumer can alias a donated
/// buffer. Shared or unevaluated lanes allocate fresh output buffers.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn gdn_verify_batch_direct_lanes_cuda(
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
    row_offsets: &MxArray,
    eps: f64,
    tiled_heads: bool,
) -> Result<GdnDirectLanesOutcome> {
    let num_lanes = state_ins.len();
    if active_backend() != ActiveBackend::CudaGpu || num_lanes == 0 || num_lanes > 4 {
        return Ok(GdnDirectLanesOutcome::Unsupported(state_ins));
    }
    let mut inplace_state_mask = 0u32;
    let mut state_ptrs: [*const sys::mlx_array; 4] = [std::ptr::null(); 4];
    for (l, s) in state_ins.iter().enumerate() {
        state_ptrs[l] = s.as_raw_ptr() as *const sys::mlx_array;
        if l < 32
            && std::sync::Arc::strong_count(&s.handle) == 1
            && unsafe { sys::mlx_array_is_available(s.as_raw_ptr()) }
        {
            inplace_state_mask |= 1u32 << l;
        }
    }
    let n_out = 2 + num_lanes;
    let mut raw = [std::ptr::null_mut(); 6];
    let ok = unsafe {
        sys::mlx_qwen4_gdn_verify_batch_direct_lanes_cuda(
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
            row_offsets.as_raw_ptr(),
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
        return Ok(GdnDirectLanesOutcome::Unsupported(state_ins));
    }
    let out = MxArray::from_handle(raw[0], "qwen4_gdn_verify_batch_direct_lanes_cuda:out")?;
    let next_convs = MxArray::from_handle(
        raw[1],
        "qwen4_gdn_verify_batch_direct_lanes_cuda:next_conv_states",
    )?;
    let mut next_states = Vec::with_capacity(num_lanes);
    for &ptr in &raw[2..2 + num_lanes] {
        next_states.push(MxArray::from_handle(
            ptr,
            "qwen4_gdn_verify_batch_direct_lanes_cuda:next_state",
        )?);
    }
    // Release consumed input handles BEFORE returning lazy outputs so donated
    // buffers have no surviving caller-owned handle that could attach a later
    // lazy consumer before evaluation.
    drop(state_ins);
    Ok(GdnDirectLanesOutcome::Ready {
        out,
        next_states,
        next_convs,
    })
}

/// Batched multi-lane CUDA GDN deferred replay settle (`mlx_qwen4_gdn_replay_settle_cuda`):
/// folds `0..prev_keep[l]` rows into `(state_in, conv_in)` lazily on GPU with zero sync.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn gdn_replay_settle_cuda(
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
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let mut raw = [std::ptr::null_mut(); 2];
    let ok = unsafe {
        sys::mlx_qwen4_gdn_replay_settle_cuda(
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
        MxArray::from_handle(raw[0], "qwen4_gdn_replay_settle_cuda:state_out")?,
        MxArray::from_handle(raw[1], "qwen4_gdn_replay_settle_cuda:conv_out")?,
    )))
}

/// Peak-speed parametric NVFP4 MoE on CUDA (`mlx_qwen4_moe_nvfp4_cuda`):
/// - `M == 1`: 2-launch streaming `ld.cs.u4`/`ld.cs.u2` SwiGLU + fused down+combine
/// - `M in 2..=16`: 1-CTA expert grouping + grouped BF16-TC `m16n8k16` + zero-atomic combine
/// - `M > 16`: Blackwell `sm_120a/sm_121a` native `m16n8k64` FP4xFP4 persistent gate+up
///   + 2D-grid `BN=128` down + zero-atomic combine (BF16-TC fallback on pre-Blackwell).
///
/// Supports arbitrary `E <= 512, top_k <= 16, H % 128 == 0, I % 64 == 0`,
/// `Int32` or `UInt32` `top_ids`, optional `shared_out` + optional pre-sigmoid
/// `shared_logits` (BF16 or FP32, `M` elements; when provided, fuses
/// `sigmoid(shared_logits) * shared_out` into combine), and per-expert `[E]` /
/// scalar `[1]` / `None` outer scales `g_outer`, `u_outer`, `d_outer`.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn moe_nvfp4_cuda(
    x: &MxArray,
    top_ids: &MxArray,
    top_w: &MxArray,
    shared_out: Option<&MxArray>,
    shared_logits: Option<&MxArray>,
    wg: &MxArray,
    sg: &MxArray,
    g_outer: Option<&MxArray>,
    wu: &MxArray,
    su: &MxArray,
    u_outer: Option<&MxArray>,
    wd: &MxArray,
    sd: &MxArray,
    d_outer: Option<&MxArray>,
    top_k: i32,
) -> Result<Option<MxArray>> {
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let handle = unsafe {
        sys::mlx_qwen4_moe_nvfp4_cuda(
            x.as_raw_ptr(),
            top_ids.as_raw_ptr(),
            top_w.as_raw_ptr(),
            shared_out.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            shared_logits.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            wg.as_raw_ptr(),
            sg.as_raw_ptr(),
            g_outer.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            wu.as_raw_ptr(),
            su.as_raw_ptr(),
            u_outer.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            wd.as_raw_ptr(),
            sd.as_raw_ptr(),
            d_outer.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            top_k,
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(handle, "qwen4_moe_nvfp4_cuda")?))
    }
}

/// Grouped CUDA K-Quant (`Q4_K=0`, `Q5_K=1`, `Q6_K=2`) MoE via `mlx_qwen35_moe_cuda`
/// (supports `E <= 512, top_k <= 16, H % 256 == 0, I % 64 == 0, M >= 1`, fused
/// softmax-then-topK router + shared-expert sigmoid combine).
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn qwen35_moe_kquant_cuda(
    x: &MxArray,
    router_input: &MxArray,
    router_is_weight: bool,
    shared_out: &MxArray,
    shared_logits: &MxArray,
    wg: &MxArray,
    sg: &MxArray,
    bg: &MxArray,
    wu: &MxArray,
    su: &MxArray,
    bu: &MxArray,
    wd: &MxArray,
    sd: &MxArray,
    bd: &MxArray,
    g_fmt: i32,
    u_fmt: i32,
    d_fmt: i32,
    top_k: i32,
    norm_topk_prob: bool,
) -> Result<Option<MxArray>> {
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(None);
    }
    let handle = unsafe {
        sys::mlx_qwen4_moe_kquant_cuda(
            x.as_raw_ptr(),
            router_input.as_raw_ptr(),
            router_is_weight,
            shared_out.as_raw_ptr(),
            shared_logits.as_raw_ptr(),
            wg.as_raw_ptr(),
            sg.as_raw_ptr(),
            bg.as_raw_ptr(),
            std::ptr::null_mut(),
            wu.as_raw_ptr(),
            su.as_raw_ptr(),
            bu.as_raw_ptr(),
            std::ptr::null_mut(),
            wd.as_raw_ptr(),
            sd.as_raw_ptr(),
            bd.as_raw_ptr(),
            std::ptr::null_mut(),
            g_fmt,
            u_fmt,
            d_fmt,
            top_k,
            norm_topk_prob,
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            handle,
            "qwen35_moe_kquant_cuda",
        )?))
    }
}

/// Outputs of [`gdn_tree_batch_lanes_cuda`] returning wave-shared GDN tapes and
/// per-lane `[3, W]` settled pre-wave conv histories + `[1, Hv, 128, 128]` settled states.
#[allow(dead_code)]
pub struct GdnTreeBatchLanesOutputs {
    pub out: MxArray,
    pub k_tape: MxArray,
    pub v_tape: MxArray,
    pub g_tape: MxArray,
    pub beta_tape: MxArray,
    pub conv_outs: Vec<MxArray>,
    pub state_outs: Vec<MxArray>,
}

/// Batched multi-lane speculative tree CUDA GDN kernel
/// (`mlx_qwen4_gdn_tree_batch_lanes_cuda`, `1 <= L <= 4`, `1 <= T_tot <= 32`,
/// 2 launches per layer with 0-ULP parity vs per-lane `prepare_tree` +
/// `tree_step_deferred_with_gate_inplace`).
///
/// When `(active_prev_conv_mask & (1 << l)) != 0`, Launch 1 folds `prev_keep[l]`
/// accepted rows from `prev_qkvs[l]` along `prev_indices[l]` into `conv_ins[l]`
/// in registers, writes the settled pre-wave conv history to a fresh `conv_outs[l]`,
/// and uses it for causal conv1d taps; otherwise `conv_outs[l]` aliases `conv_ins[l]`
/// read-only with zero allocation and zero write.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn gdn_tree_batch_lanes_cuda(
    qkv: &MxArray,
    z: &MxArray,
    a: &MxArray,
    b: &MxArray,
    conv_w: &MxArray,
    scale: &MxArray,
    dt: &MxArray,
    norm_w: &MxArray,
    row_offsets: &MxArray,
    conv_taps: &MxArray,
    parent: &MxArray,
    prev_keep: &MxArray,
    prev_indices: &MxArray,
    state_ins: &[&MxArray],
    conv_ins: &[&MxArray],
    prev_qkvs: &[&MxArray],
    prev_ks: &[&MxArray],
    prev_vs: &[&MxArray],
    prev_gs: &[&MxArray],
    prev_betas: &[&MxArray],
    active_prev_mask: u32,
    active_prev_conv_mask: u32,
    inplace_state_mask: u32,
    eps: f64,
    tiled_heads: bool,
    sigmoid_gate: bool,
) -> Result<Option<GdnTreeBatchLanesOutputs>> {
    let num_lanes = state_ins.len();
    if active_backend() != ActiveBackend::CudaGpu
        || num_lanes == 0
        || num_lanes > 4
        || conv_ins.len() != num_lanes
        || prev_qkvs.len() != num_lanes
        || prev_ks.len() != num_lanes
        || prev_vs.len() != num_lanes
        || prev_gs.len() != num_lanes
        || prev_betas.len() != num_lanes
    {
        return Ok(None);
    }
    let mut state_ptrs: [*const sys::mlx_array; 4] = [std::ptr::null(); 4];
    let mut conv_ptrs: [*const sys::mlx_array; 4] = [std::ptr::null(); 4];
    let mut pqkv_ptrs: [*const sys::mlx_array; 4] = [std::ptr::null(); 4];
    let mut pk_ptrs: [*const sys::mlx_array; 4] = [std::ptr::null(); 4];
    let mut pv_ptrs: [*const sys::mlx_array; 4] = [std::ptr::null(); 4];
    let mut pg_ptrs: [*const sys::mlx_array; 4] = [std::ptr::null(); 4];
    let mut pb_ptrs: [*const sys::mlx_array; 4] = [std::ptr::null(); 4];
    for l in 0..num_lanes {
        state_ptrs[l] = state_ins[l].as_raw_ptr() as *const sys::mlx_array;
        conv_ptrs[l] = conv_ins[l].as_raw_ptr() as *const sys::mlx_array;
        pqkv_ptrs[l] = prev_qkvs[l].as_raw_ptr() as *const sys::mlx_array;
        pk_ptrs[l] = prev_ks[l].as_raw_ptr() as *const sys::mlx_array;
        pv_ptrs[l] = prev_vs[l].as_raw_ptr() as *const sys::mlx_array;
        pg_ptrs[l] = prev_gs[l].as_raw_ptr() as *const sys::mlx_array;
        pb_ptrs[l] = prev_betas[l].as_raw_ptr() as *const sys::mlx_array;
    }
    let n_out = 5 + 2 * num_lanes;
    let mut raw = [std::ptr::null_mut(); 13];
    let ok = unsafe {
        sys::mlx_qwen4_gdn_tree_batch_lanes_cuda(
            qkv.as_raw_ptr(),
            z.as_raw_ptr(),
            a.as_raw_ptr(),
            b.as_raw_ptr(),
            conv_w.as_raw_ptr(),
            scale.as_raw_ptr(),
            dt.as_raw_ptr(),
            norm_w.as_raw_ptr(),
            row_offsets.as_raw_ptr(),
            conv_taps.as_raw_ptr(),
            parent.as_raw_ptr(),
            prev_keep.as_raw_ptr(),
            prev_indices.as_raw_ptr(),
            state_ptrs.as_ptr(),
            conv_ptrs.as_ptr(),
            pqkv_ptrs.as_ptr(),
            pk_ptrs.as_ptr(),
            pv_ptrs.as_ptr(),
            pg_ptrs.as_ptr(),
            pb_ptrs.as_ptr(),
            num_lanes as i32,
            active_prev_mask,
            active_prev_conv_mask,
            inplace_state_mask,
            eps,
            tiled_heads,
            sigmoid_gate,
            raw.as_mut_ptr(),
        )
    };
    if !ok || raw[..n_out].iter().any(|p| p.is_null()) {
        unsafe {
            for p in &raw[..n_out] {
                if !p.is_null() {
                    sys::mlx_array_delete(*p);
                }
            }
        }
        return Ok(None);
    }
    let out = MxArray::from_handle(raw[0], "qwen4_gdn_tree_batch_lanes_cuda:out")?;
    let k_tape = MxArray::from_handle(raw[1], "qwen4_gdn_tree_batch_lanes_cuda:k_tape")?;
    let v_tape = MxArray::from_handle(raw[2], "qwen4_gdn_tree_batch_lanes_cuda:v_tape")?;
    let g_tape = MxArray::from_handle(raw[3], "qwen4_gdn_tree_batch_lanes_cuda:g_tape")?;
    let beta_tape = MxArray::from_handle(raw[4], "qwen4_gdn_tree_batch_lanes_cuda:beta_tape")?;
    let mut conv_outs = Vec::with_capacity(num_lanes);
    for &ptr in &raw[5..5 + num_lanes] {
        conv_outs.push(MxArray::from_handle(
            ptr,
            "qwen4_gdn_tree_batch_lanes_cuda:conv_out",
        )?);
    }
    let mut state_outs = Vec::with_capacity(num_lanes);
    for &ptr in &raw[5 + num_lanes..5 + 2 * num_lanes] {
        state_outs.push(MxArray::from_handle(
            ptr,
            "qwen4_gdn_tree_batch_lanes_cuda:state_out",
        )?);
    }
    Ok(Some(GdnTreeBatchLanesOutputs {
        out,
        k_tape,
        v_tape,
        g_tape,
        beta_tape,
        conv_outs,
        state_outs,
    }))
}

/// Standalone CUDA SSD-KV linear-index top-K selector (`mlx_qwen4_ssd_kv_index_select_cuda`,
/// single-output `sel_all [Q_len, top_k_blocks]` Int32 ascending, `-1` padded when
/// `complete < top_k_blocks`).
///
/// Reads linearly indexed `index_pool [num_idx_pages, 8, 128]` (or `[cap_blocks, 128]`)
/// in either FP8 E4M3 (`Uint8`) or `BFloat16` with zero `block_table` indirection.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn ssd_kv_index_select_cuda(
    iq: &MxArray,
    iw: Option<&MxArray>,
    index_pool: &MxArray,
    base_pos: usize,
    num_index_blocks: usize,
    top_k_blocks: usize,
) -> Result<Option<MxArray>> {
    if active_backend() != ActiveBackend::CudaGpu
        || base_pos > i32::MAX as usize
        || num_index_blocks > i32::MAX as usize
        || top_k_blocks == 0
        || top_k_blocks > 512
    {
        return Ok(None);
    }
    let idx_fp8 = index_pool.dtype()? == DType::Uint8;
    let iw_ptr = iw.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_sel = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_qwen4_ssd_kv_index_select_cuda(
            iq.as_raw_ptr(),
            iw_ptr,
            index_pool.as_raw_ptr(),
            std::ptr::null_mut(),
            base_pos as i32,
            num_index_blocks as i32,
            top_k_blocks as i32,
            idx_fp8,
            0.0,
            &mut out_sel,
            std::ptr::null_mut(),
        )
    };
    if !ok || out_sel.is_null() {
        if !out_sel.is_null() {
            unsafe { sys::mlx_array_delete(out_sel) };
        }
        return Ok(None);
    }
    Ok(Some(MxArray::from_handle(
        out_sel,
        "qwen4_ssd_kv_index_select_cuda",
    )?))
}

/// Dual-output CUDA SSD-KV linear-index top-K selector (`mlx_qwen4_ssd_kv_index_select_cuda`)
/// returning `(sel_res [Q_len, top_k_blocks], sel_next [Q_len, top_k_blocks])` Int32 ascending:
///
/// - `sel_res`: strictly unbiased top-K among resident blocks (`resident_bits`), `-1` padded
///   if fewer than `top_k_blocks` resident blocks exist.
/// - `sel_next`: top-K across all `0..complete` blocks with MFlashKV adaptive residency bonus
///   `delta = residency_bonus * max(mean, 0.1)` added to resident blocks when
///   `residency_bonus > 0.0` (exact unbiased top-K when `residency_bonus == 0.0`).
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn ssd_kv_index_select_dual_cuda(
    iq: &MxArray,
    iw: Option<&MxArray>,
    index_pool: &MxArray,
    resident_bits: &MxArray,
    base_pos: usize,
    num_index_blocks: usize,
    top_k_blocks: usize,
    residency_bonus: f32,
) -> Result<Option<(MxArray, MxArray)>> {
    if active_backend() != ActiveBackend::CudaGpu
        || base_pos > i32::MAX as usize
        || num_index_blocks > i32::MAX as usize
        || top_k_blocks == 0
        || top_k_blocks > 512
        || !residency_bonus.is_finite()
        || residency_bonus < 0.0
    {
        return Ok(None);
    }
    let idx_fp8 = index_pool.dtype()? == DType::Uint8;
    let iw_ptr = iw.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_res = std::ptr::null_mut();
    let mut out_next = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_qwen4_ssd_kv_index_select_cuda(
            iq.as_raw_ptr(),
            iw_ptr,
            index_pool.as_raw_ptr(),
            resident_bits.as_raw_ptr(),
            base_pos as i32,
            num_index_blocks as i32,
            top_k_blocks as i32,
            idx_fp8,
            residency_bonus,
            &mut out_res,
            &mut out_next,
        )
    };
    if !ok || out_res.is_null() || out_next.is_null() {
        unsafe {
            if !out_res.is_null() {
                sys::mlx_array_delete(out_res);
            }
            if !out_next.is_null() {
                sys::mlx_array_delete(out_next);
            }
        }
        return Ok(None);
    }
    let sel_res = match MxArray::from_handle(out_res, "qwen4_ssd_kv_index_select_dual_cuda:res") {
        Ok(arr) => arr,
        Err(err) => {
            unsafe { sys::mlx_array_delete(out_next) };
            return Err(err);
        }
    };
    let sel_next = MxArray::from_handle(out_next, "qwen4_ssd_kv_index_select_dual_cuda:next")?;
    Ok(Some((sel_res, sel_next)))
}

/// 4-token (`page_size = 4`) CUDA SSD-KV prefill (`mlx_qwen4_ssd_kv_prefill_cuda`) over
/// `SsdKvPlanes` (NVFP4+FP8 or BF16+BF16) with optional fused sigmoid gate (`qg`).
///
/// Supports 3 modes:
/// 1. **Dense**: `preselected_block_ids = None` and `base_pos + Q_len <= top_k_blocks * 4`
///    (or `num_index_blocks <= top_k_blocks`).
/// 2. **Sparse with inline linear index**: `preselected_block_ids = None`, `iq = Some(..)`,
///    `index_pool = Some(..)`.
/// 3. **Sparse with pre-selected `block_ids`**: `preselected_block_ids = Some(ids)` with
///    optional `sel_row_offset` for zero-copy sub-tiling (handles `-1` padding cleanly).
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn ssd_kv_prefill_cuda(
    q: &MxArray,
    iq: Option<&MxArray>,
    iw: Option<&MxArray>,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    index_pool: Option<&MxArray>,
    block_table: &MxArray,
    preselected_block_ids: Option<&MxArray>,
    sel_row_offset: usize,
    base_pos: usize,
    num_index_blocks: Option<usize>,
    scale: f32,
    top_k_blocks: usize,
    qg: Option<&MxArray>,
) -> Result<Option<MxArray>> {
    if active_backend() != ActiveBackend::CudaGpu
        || sel_row_offset > i32::MAX as usize
        || base_pos > i32::MAX as usize
        || top_k_blocks == 0
        || top_k_blocks > 512
    {
        return Ok(None);
    }
    let num_idx = match num_index_blocks {
        Some(n) => {
            if n > i32::MAX as usize {
                return Ok(None);
            }
            n as i32
        }
        None => -1,
    };
    let iq_ptr = iq.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let iw_ptr = iw.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ks_ptr = k_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let vs_ptr = v_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ip_ptr = index_pool.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let presel_ptr = preselected_block_ids.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let qg_ptr = qg.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let handle = unsafe {
        sys::mlx_qwen4_ssd_kv_prefill_cuda(
            q.as_raw_ptr(),
            iq_ptr,
            iw_ptr,
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            ks_ptr,
            vs_ptr,
            ip_ptr,
            block_table.as_raw_ptr(),
            presel_ptr,
            sel_row_offset as i32,
            base_pos as i32,
            num_idx,
            scale,
            top_k_blocks as i32,
            qg_ptr,
        )
    };
    if handle.is_null() {
        return Ok(None);
    }
    Ok(Some(MxArray::from_handle(
        handle,
        "qwen4_ssd_kv_prefill_cuda",
    )?))
}

/// Single-lane (`L = 1`, `T_tot in 1..=32`) 4-token (`page_size = 4`) CUDA SSD-KV decode
/// & linear verify attention (`mlx_qwen4_ssd_kv_attention_batch_cuda`).
///
/// Supports Dense (`preselected_block_ids = None` and `iq = None` or
/// `num_index_blocks <= top_k_blocks`), Sparse with pre-selected `block_ids`
/// (`preselected_block_ids = Some(..)`), and inline linear-index sparse
/// (`iq = Some(..)`, `index_pool = Some(..)`).
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn ssd_kv_attention_batch_cuda(
    q: &MxArray,
    iq: Option<&MxArray>,
    iw: Option<&MxArray>,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    index_pool: Option<&MxArray>,
    block_table: &MxArray,
    query_ends: &MxArray,
    preselected_block_ids: Option<&MxArray>,
    num_index_blocks: usize,
    scale: f32,
    top_k_blocks: usize,
) -> Result<Option<MxArray>> {
    if active_backend() != ActiveBackend::CudaGpu
        || num_index_blocks > i32::MAX as usize
        || top_k_blocks == 0
        || top_k_blocks > 512
    {
        return Ok(None);
    }
    let iq_ptr = iq.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let iw_ptr = iw.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ks_ptr = k_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let vs_ptr = v_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ip_ptr = index_pool.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let presel_ptr = preselected_block_ids.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_attn = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_qwen4_ssd_kv_attention_batch_cuda(
            q.as_raw_ptr(),
            iq_ptr,
            iw_ptr,
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            ks_ptr,
            vs_ptr,
            ip_ptr,
            block_table.as_raw_ptr(),
            query_ends.as_raw_ptr(),
            presel_ptr,
            std::ptr::null_mut(),
            num_index_blocks as i32,
            scale,
            top_k_blocks as i32,
            0.0,
            &mut out_attn,
            std::ptr::null_mut(),
        )
    };
    if !ok || out_attn.is_null() {
        if !out_attn.is_null() {
            unsafe { sys::mlx_array_delete(out_attn) };
        }
        return Ok(None);
    }
    Ok(Some(MxArray::from_handle(
        out_attn,
        "qwen4_ssd_kv_attention_batch_cuda",
    )?))
}

/// Fused dual-output step-ahead 4-token (`page_size = 4`) CUDA SSD-KV decode & linear verify
/// (`mlx_qwen4_ssd_kv_attention_batch_cuda` with `resident_bits`):
///
/// Scores linear `index_pool` once, extracts unbiased resident-only `sel_res` for split-K
/// TC SDPA + causal tail AND `sel_next` with MFlashKV adaptive residency bonus
/// (`residency_bonus * max(mean, 0.1)` on resident blocks), and returns
/// `(out [1, Hq, T_tot, 256] BF16, sel_next [T_tot, top_k_blocks] Int32)`.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub fn ssd_kv_attention_batch_dual_cuda(
    q: &MxArray,
    iq: &MxArray,
    iw: Option<&MxArray>,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    index_pool: &MxArray,
    block_table: &MxArray,
    query_ends: &MxArray,
    resident_bits: &MxArray,
    num_index_blocks: usize,
    scale: f32,
    top_k_blocks: usize,
    residency_bonus: f32,
) -> Result<Option<(MxArray, MxArray)>> {
    if active_backend() != ActiveBackend::CudaGpu
        || num_index_blocks > i32::MAX as usize
        || top_k_blocks == 0
        || top_k_blocks > 512
        || !residency_bonus.is_finite()
        || residency_bonus < 0.0
    {
        return Ok(None);
    }
    let iw_ptr = iw.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ks_ptr = k_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let vs_ptr = v_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_attn = std::ptr::null_mut();
    let mut out_sel_next = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_qwen4_ssd_kv_attention_batch_cuda(
            q.as_raw_ptr(),
            iq.as_raw_ptr(),
            iw_ptr,
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            ks_ptr,
            vs_ptr,
            index_pool.as_raw_ptr(),
            block_table.as_raw_ptr(),
            query_ends.as_raw_ptr(),
            std::ptr::null_mut(),
            resident_bits.as_raw_ptr(),
            num_index_blocks as i32,
            scale,
            top_k_blocks as i32,
            residency_bonus,
            &mut out_attn,
            &mut out_sel_next,
        )
    };
    if !ok || out_attn.is_null() || out_sel_next.is_null() {
        unsafe {
            if !out_attn.is_null() {
                sys::mlx_array_delete(out_attn);
            }
            if !out_sel_next.is_null() {
                sys::mlx_array_delete(out_sel_next);
            }
        }
        return Ok(None);
    }
    let attn = match MxArray::from_handle(out_attn, "qwen4_ssd_kv_attention_batch_dual_cuda:attn") {
        Ok(arr) => arr,
        Err(err) => {
            unsafe { sys::mlx_array_delete(out_sel_next) };
            return Err(err);
        }
    };
    let sel_next = MxArray::from_handle(
        out_sel_next,
        "qwen4_ssd_kv_attention_batch_dual_cuda:sel_next",
    )?;
    Ok(Some((attn, sel_next)))
}
