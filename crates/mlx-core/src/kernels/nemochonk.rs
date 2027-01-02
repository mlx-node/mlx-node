//! Fused AOT Metal & CUDA kernel facades for Mistral 5 / NemoChonk, with pure-MLX
//! fallbacks off GPU.
//!
//! Every wrapper dispatches directly to the prebuilt AOT Metal primitives in
//! `crates/mlx-sys/src/metal/mlx_nemochonk_ops.cpp` (`paged_attn.metallib`)
//! when `active_backend() == ActiveBackend::MetalGpu`, or to the native CUDA
//! kernels (`crates/mlx-sys/src/cuda/nemochonk/*`) when
//! `active_backend() == ActiveBackend::CudaGpu`, and falls back to an exact
//! pure-MLX implementation off GPU (or on off-contract shapes/dtypes).

use mlx_sys as sys;
use napi::bindgen_prelude::*;

use crate::accelerator::{ActiveBackend, active_backend};
use crate::array::{DType, MxArray};
use crate::moe::dispatch::{gather_sort, scatter_unsort};
use crate::nn::{Activations, normalization::rms_norm_scaled};

/// True when the NemoChonk AOT Metal kernels are loaded and ready on the active GPU.
#[inline]
pub fn metal_kernels_available() -> bool {
    active_backend() == ActiveBackend::MetalGpu && unsafe { sys::mlx_nemochonk_metal_available() }
}

/// True when the NemoChonk CUDA kernels are ready on the active GPU.
#[inline]
pub fn cuda_kernels_available() -> bool {
    active_backend() == ActiveBackend::CudaGpu && unsafe { sys::mlx_nemochonk_cuda_available() }
}

/// True when native Metal or CUDA NemoChonk kernels should be dispatched.
#[inline]
fn native_gpu_active() -> bool {
    match active_backend() {
        ActiveBackend::MetalGpu => true,
        ActiveBackend::CudaGpu => cuda_kernels_available(),
        ActiveBackend::Cpu => false,
    }
}

// ============================================================================
// 1. Wide Residual
// ============================================================================

/// Fused wide-residual read + RMSNorm:
/// - `r`: `[T, S, D]` (BF16 or F32)
/// - `read_logit`: `[S]` (F32 or BF16)
/// - `norm_w`: `[D]` (BF16 or F32)
/// - Returns `[T, D]` BF16.
#[inline]
pub fn wide_read_norm(
    r: &MxArray,
    read_logit: &MxArray,
    norm_w: &MxArray,
    eps: f32,
) -> Result<MxArray> {
    if native_gpu_active() {
        let raw = unsafe {
            sys::mlx_nemochonk_wide_read_norm(
                r.as_raw_ptr(),
                read_logit.as_raw_ptr(),
                norm_w.as_raw_ptr(),
                eps,
            )
        };
        if !raw.is_null() {
            return MxArray::from_handle(raw, "nemochonk::wide_read_norm");
        }
    }
    wide_read_norm_fallback(r, read_logit, norm_w, eps)
}

fn wide_read_norm_fallback(
    r: &MxArray,
    read_logit: &MxArray,
    norm_w: &MxArray,
    eps: f32,
) -> Result<MxArray> {
    let r_dtype = r.dtype()?;
    let alpha = Activations::sigmoid(&read_logit.astype(DType::Float32)?)?;
    let alpha_cast = if r_dtype == DType::Float32 {
        alpha
    } else {
        alpha.astype(r_dtype)?.astype(DType::Float32)?
    };
    let s_dim = r.shape_at(1)?;
    let alpha_3d = alpha_cast.reshape(&[1, s_dim, 1])?;
    let r_f32 = r.astype(DType::Float32)?;
    let mix = r_f32
        .mul(&alpha_3d)?
        .sum(Some(&[1]), Some(false))?
        .astype(DType::BFloat16)?;
    let w_bf16 = if norm_w.dtype()? == DType::BFloat16 {
        norm_w.clone()
    } else {
        norm_w.astype(DType::BFloat16)?
    };
    rms_norm_scaled(&mix, &w_bf16, eps)
}

/// Fused dual wide-residual read + RMSNorm (single pass over `r [T, S, D]`):
/// emits both `(out_a, out_b)` in BF16 `[T, D]`.
#[inline]
pub fn wide_dual_read_norm(
    r: &MxArray,
    read_logit_a: &MxArray,
    norm_w_a: &MxArray,
    read_logit_b: &MxArray,
    norm_w_b: &MxArray,
    eps: f32,
) -> Result<(MxArray, MxArray)> {
    if native_gpu_active() {
        let mut out_a = std::ptr::null_mut();
        let mut out_b = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_nemochonk_wide_dual_read_norm(
                r.as_raw_ptr(),
                read_logit_a.as_raw_ptr(),
                norm_w_a.as_raw_ptr(),
                read_logit_b.as_raw_ptr(),
                norm_w_b.as_raw_ptr(),
                eps,
                &mut out_a,
                &mut out_b,
            )
        };
        if ok && !out_a.is_null() && !out_b.is_null() {
            return Ok((
                MxArray::from_handle(out_a, "nemochonk::wide_dual_read_norm:a")?,
                MxArray::from_handle(out_b, "nemochonk::wide_dual_read_norm:b")?,
            ));
        }
    }
    Ok((
        wide_read_norm_fallback(r, read_logit_a, norm_w_a, eps)?,
        wide_read_norm_fallback(r, read_logit_b, norm_w_b, eps)?,
    ))
}

/// Fused wide-residual write:
/// `R_out[t, s, d] = cast_R(rho[s] * R[t, s, d] + beta[s] * (u_a[t, d] + opt u_b[t, d]))`
/// where `beta = 2 * sigmoid(write_logit)` and `rho = 1 - max_forget * sigmoid(-retention_logit)`.
#[inline]
pub fn wide_write(
    r: &MxArray,
    u_a: &MxArray,
    u_b: Option<&MxArray>,
    write_logit: &MxArray,
    retention_logit: &MxArray,
    max_forget: f32,
) -> Result<MxArray> {
    if native_gpu_active() {
        let u_b_ptr = u_b.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
        let raw = unsafe {
            sys::mlx_nemochonk_wide_write(
                r.as_raw_ptr(),
                u_a.as_raw_ptr(),
                u_b_ptr,
                write_logit.as_raw_ptr(),
                retention_logit.as_raw_ptr(),
                max_forget,
            )
        };
        if !raw.is_null() {
            return MxArray::from_handle(raw, "nemochonk::wide_write");
        }
    }
    let r_dtype = r.dtype()?;
    let s_dim = r.shape_at(1)?;
    let beta = Activations::sigmoid(&write_logit.astype(DType::Float32)?)?
        .mul_scalar(2.0)?
        .reshape(&[1, s_dim, 1])?;
    let neg_ret = retention_logit.astype(DType::Float32)?.negative()?;
    let forget = Activations::sigmoid(&neg_ret)?.mul_scalar(f64::from(max_forget))?;
    let rho = MxArray::scalar_float(1.0)?
        .astype(DType::Float32)?
        .sub(&forget)?
        .reshape(&[1, s_dim, 1])?;
    let mut u = u_a.astype(DType::Float32)?;
    if let Some(ub) = u_b {
        u = u.add(&ub.astype(DType::Float32)?)?;
    }
    let u_3d = u.expand_dims(1)?;
    let out_f32 = r
        .astype(DType::Float32)?
        .mul(&rho)?
        .add(&u_3d.mul(&beta)?)?;
    if r_dtype == DType::Float32 {
        Ok(out_f32)
    } else {
        out_f32.astype(r_dtype)
    }
}

/// Fused single-pass wide-residual write + next read + RMSNorm:
/// writes `R_out` AND computes `x_next` in registers with zero DRAM re-read of `R_out`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn wide_write_read_norm(
    r: &MxArray,
    u_a: &MxArray,
    u_b: Option<&MxArray>,
    write_logit: &MxArray,
    retention_logit: &MxArray,
    max_forget: f32,
    next_read_logit: &MxArray,
    next_norm_w: &MxArray,
    eps: f32,
) -> Result<(MxArray, MxArray)> {
    if native_gpu_active() {
        let mut out_r = std::ptr::null_mut();
        let mut out_x = std::ptr::null_mut();
        let u_b_ptr = u_b.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
        let ok = unsafe {
            sys::mlx_nemochonk_wide_write_read_norm(
                r.as_raw_ptr(),
                u_a.as_raw_ptr(),
                u_b_ptr,
                write_logit.as_raw_ptr(),
                retention_logit.as_raw_ptr(),
                max_forget,
                next_read_logit.as_raw_ptr(),
                next_norm_w.as_raw_ptr(),
                eps,
                &mut out_r,
                &mut out_x,
            )
        };
        if ok && !out_r.is_null() && !out_x.is_null() {
            return Ok((
                MxArray::from_handle(out_r, "nemochonk::wide_write_read_norm:r")?,
                MxArray::from_handle(out_x, "nemochonk::wide_write_read_norm:x")?,
            ));
        }
    }
    let r_out = wide_write(r, u_a, u_b, write_logit, retention_logit, max_forget)?;
    let x_next = wide_read_norm(&r_out, next_read_logit, next_norm_w, eps)?;
    Ok((r_out, x_next))
}

/// Fused single-pass wide-residual write + dual read + RMSNorm:
/// writes `R_out` AND emits both `(x_a, x_b)` in BF16 with zero DRAM re-read of `R_out`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn wide_write_dual_read_norm(
    r: &MxArray,
    u_a: &MxArray,
    u_b: Option<&MxArray>,
    write_logit: &MxArray,
    retention_logit: &MxArray,
    max_forget: f32,
    read_logit_a: &MxArray,
    norm_w_a: &MxArray,
    read_logit_b: &MxArray,
    norm_w_b: &MxArray,
    eps: f32,
) -> Result<(MxArray, MxArray, MxArray)> {
    if native_gpu_active() {
        let mut out_r = std::ptr::null_mut();
        let mut out_a = std::ptr::null_mut();
        let mut out_b = std::ptr::null_mut();
        let u_b_ptr = u_b.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
        let ok = unsafe {
            sys::mlx_nemochonk_wide_write_dual_read_norm(
                r.as_raw_ptr(),
                u_a.as_raw_ptr(),
                u_b_ptr,
                write_logit.as_raw_ptr(),
                retention_logit.as_raw_ptr(),
                max_forget,
                read_logit_a.as_raw_ptr(),
                norm_w_a.as_raw_ptr(),
                read_logit_b.as_raw_ptr(),
                norm_w_b.as_raw_ptr(),
                eps,
                &mut out_r,
                &mut out_a,
                &mut out_b,
            )
        };
        if ok && !out_r.is_null() && !out_a.is_null() && !out_b.is_null() {
            return Ok((
                MxArray::from_handle(out_r, "nemochonk::wide_write_dual_read_norm:r")?,
                MxArray::from_handle(out_a, "nemochonk::wide_write_dual_read_norm:a")?,
                MxArray::from_handle(out_b, "nemochonk::wide_write_dual_read_norm:b")?,
            ));
        }
    }
    let r_out = wide_write(r, u_a, u_b, write_logit, retention_logit, max_forget)?;
    let (x_a, x_b) =
        wide_dual_read_norm(&r_out, read_logit_a, norm_w_a, read_logit_b, norm_w_b, eps)?;
    Ok((r_out, x_a, x_b))
}

// ============================================================================
// 2. Gated DeltaProduct (GDP)
// ============================================================================

/// Outputs of [`gdp_decode_batch`].
pub struct GdpDecodeOutputs {
    /// `[B, K, H * d_v]` BF16.
    pub out: MxArray,
    /// `[B, 3, C_conv]` BF16.
    pub conv_state_out: MxArray,
    /// `[B, H, d_v, d_k]` F32.
    pub rec_state_out: MxArray,
    /// `[B, K, H, d_v, d_k]` F32 (present when `save_tape == true`).
    pub rec_state_tape: Option<MxArray>,
    /// `[B, K, 3, C_conv]` BF16 (present when `save_tape == true`).
    pub conv_state_tape: Option<MxArray>,
}

/// Outputs of [`gdp_decode_lanes`]: standalone per-lane compact state arrays (zero stack/scatter).
pub struct GdpDecodeLanesOutputs {
    /// `[B, 1, H * d_v]` BF16.
    pub out: MxArray,
    /// `B` standalone `[3, C_conv]` BF16 arrays.
    pub conv_states_out: Vec<MxArray>,
    /// `B` standalone `[H, d_v, d_k]` F32 arrays.
    pub rec_states_out: Vec<MxArray>,
}

/// Outputs of [`gdp_prefill`].
pub struct GdpPrefillOutputs {
    /// `[T, H * d_v]` (2D input) or `[B, T, H * d_v]` (3D input) BF16.
    pub out: MxArray,
    /// `[3, C_conv]` (2D input) or `[B, 3, C_conv]` (3D input) BF16.
    pub conv_state_out: MxArray,
    /// `[H, d_v, d_k]` (2D input) or `[B, H, d_v, d_k]` (3D input) F32.
    pub rec_state_out: MxArray,
}

/// Outputs of [`gdp_verify_deferred`]: zero FP32 `[B, K, H, 64, 128]` state tape.
pub struct GdpDeferredVerifyOutputs {
    /// `[B, K, H * d_v]` BF16.
    pub out: MxArray,
    /// `[B, K, H, n_H, 128]` F32.
    pub k_hat_tape: MxArray,
    /// `[B, K, H, n_H, 64]` F32.
    pub v_tape: MxArray,
    /// `[B, K, H, 1 + n_H]` F32 (`[..., 0] = exp(g)`, `[..., 1+m] = beta_m`).
    pub g_beta_tape: MxArray,
    /// `[B, K, 3, C_conv]` BF16.
    pub conv_state_tape: MxArray,
}

/// Outputs of [`gdp_verify_deferred_lanes`]: 4-output compact deferred tape with
/// zero `conv_state_tape` (trailing conv window is reconstructed on commit from
/// `conv_states_in` + already-computed `qkv_gate [B, K, C_all]`).
pub struct GdpDeferredVerifyLanesOutputs {
    /// `[B, K, H * d_v]` BF16.
    pub out: MxArray,
    /// `[B, K, H, n_H, 128]` F32.
    pub k_hat_tape: MxArray,
    /// `[B, K, H, n_H, 64]` F32.
    pub v_tape: MxArray,
    /// `[B, K, H, 1 + n_H]` F32 (`[..., 0] = exp(g)`, `[..., 1+m] = beta_m`).
    pub g_beta_tape: MxArray,
}

/// Outputs of [`gdp_replay_commit_lanes`]: standalone compact per-lane states.
pub struct GdpReplayCommitLanesOutputs {
    /// `B` standalone `[3, C_conv]` BF16 arrays.
    pub conv_states_out: Vec<MxArray>,
    /// `B` standalone `[H, d_v, d_k]` F32 arrays.
    pub rec_states_out: Vec<MxArray>,
}

/// Deferred-fold Gated DeltaProduct verify (`v_splits=4`, ~16x smaller tape than full FP32 state tape,
/// bit-exact with AR decode).
#[allow(clippy::too_many_arguments)]
pub fn gdp_verify_deferred(
    qkv_gate: &MxArray,
    decay_beta: &MxArray,
    conv_w: &MxArray,
    a_log: &MxArray,
    dt_bias: &MxArray,
    o_norm_w: &MxArray,
    conv_state_in: &MxArray,
    rec_state_in: &MxArray,
    num_householder: u32,
    decay_lower_bound: f32,
    norm_eps: f32,
) -> Result<GdpDeferredVerifyOutputs> {
    if native_gpu_active() {
        let mut out_y = std::ptr::null_mut();
        let mut out_kt = std::ptr::null_mut();
        let mut out_vt = std::ptr::null_mut();
        let mut out_gbt = std::ptr::null_mut();
        let mut out_ct = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_nemochonk_gdp_verify_deferred(
                qkv_gate.as_raw_ptr(),
                decay_beta.as_raw_ptr(),
                conv_w.as_raw_ptr(),
                a_log.as_raw_ptr(),
                dt_bias.as_raw_ptr(),
                o_norm_w.as_raw_ptr(),
                conv_state_in.as_raw_ptr(),
                rec_state_in.as_raw_ptr(),
                num_householder,
                decay_lower_bound,
                norm_eps,
                &mut out_y,
                &mut out_kt,
                &mut out_vt,
                &mut out_gbt,
                &mut out_ct,
            )
        };
        if ok
            && !out_y.is_null()
            && !out_kt.is_null()
            && !out_vt.is_null()
            && !out_gbt.is_null()
            && !out_ct.is_null()
        {
            return Ok(GdpDeferredVerifyOutputs {
                out: MxArray::from_handle(out_y, "nemochonk::gdp_verify_deferred:out")?,
                k_hat_tape: MxArray::from_handle(out_kt, "nemochonk::gdp_verify_deferred:k_hat")?,
                v_tape: MxArray::from_handle(out_vt, "nemochonk::gdp_verify_deferred:v")?,
                g_beta_tape: MxArray::from_handle(
                    out_gbt,
                    "nemochonk::gdp_verify_deferred:g_beta",
                )?,
                conv_state_tape: MxArray::from_handle(
                    out_ct,
                    "nemochonk::gdp_verify_deferred:conv",
                )?,
            });
        }
    }
    gdp_verify_deferred_fallback(
        qkv_gate,
        decay_beta,
        conv_w,
        a_log,
        dt_bias,
        o_norm_w,
        conv_state_in,
        rec_state_in,
        num_householder,
        decay_lower_bound,
        norm_eps,
    )
}

/// Zero-copy multi-lane deferred-fold Gated DeltaProduct verify (`B >= 1, K >= 1`).
///
/// Reads each lane's standalone `[3, C_conv]` conv state and `[H, 64, 128]` recurrent
/// state directly on Metal without `stack_batch` copies (chunked in groups of up to 8 lanes),
/// producing bit-exact outputs and compact deferred tapes matching [`gdp_verify_deferred`].
/// Passing `None` for `conv_states_in` or `rec_states_in` zero-initializes that state.
#[allow(clippy::too_many_arguments)]
pub fn gdp_verify_deferred_lanes(
    qkv_gate: &MxArray,
    decay_beta: &MxArray,
    conv_w: &MxArray,
    a_log: &MxArray,
    dt_bias: &MxArray,
    o_norm_w: &MxArray,
    conv_states_in: Option<&[&MxArray]>,
    rec_states_in: Option<&[&MxArray]>,
    num_householder: u32,
    decay_lower_bound: f32,
    norm_eps: f32,
) -> Result<GdpDeferredVerifyLanesOutputs> {
    if qkv_gate.ndim()? != 3 {
        return Err(Error::from_reason(
            "nemochonk::gdp_verify_deferred_lanes: expected 3D qkv_gate [B, K, C_all]",
        ));
    }
    let b_i64 = qkv_gate.shape_at(0)?;
    if b_i64 < 1 {
        return Err(Error::from_reason(format!(
            "nemochonk::gdp_verify_deferred_lanes: expected B >= 1, got {b_i64}"
        )));
    }
    let b = b_i64 as usize;
    if let Some(conv_ins) = conv_states_in
        && conv_ins.len() != b
    {
        return Err(Error::from_reason(format!(
            "nemochonk::gdp_verify_deferred_lanes: conv_states_in len {} != B={b}",
            conv_ins.len()
        )));
    }
    if let Some(rec_ins) = rec_states_in
        && rec_ins.len() != b
    {
        return Err(Error::from_reason(format!(
            "nemochonk::gdp_verify_deferred_lanes: rec_states_in len {} != B={b}",
            rec_ins.len()
        )));
    }

    if native_gpu_active() {
        let conv_ptrs: Vec<*mut sys::mlx_array> = conv_states_in
            .map(|ins| ins.iter().map(|a| a.as_raw_ptr()).collect())
            .unwrap_or_default();
        let rec_ptrs: Vec<*mut sys::mlx_array> = rec_states_in
            .map(|ins| ins.iter().map(|a| a.as_raw_ptr()).collect())
            .unwrap_or_default();
        let conv_ptr = if conv_states_in.is_some() {
            conv_ptrs.as_ptr()
        } else {
            std::ptr::null()
        };
        let rec_ptr = if rec_states_in.is_some() {
            rec_ptrs.as_ptr()
        } else {
            std::ptr::null()
        };
        let mut out_y = std::ptr::null_mut();
        let mut out_kt = std::ptr::null_mut();
        let mut out_vt = std::ptr::null_mut();
        let mut out_gbt = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_nemochonk_gdp_verify_deferred_lanes(
                qkv_gate.as_raw_ptr(),
                decay_beta.as_raw_ptr(),
                conv_w.as_raw_ptr(),
                a_log.as_raw_ptr(),
                dt_bias.as_raw_ptr(),
                o_norm_w.as_raw_ptr(),
                conv_ptr,
                rec_ptr,
                b,
                num_householder,
                decay_lower_bound,
                norm_eps,
                &mut out_y,
                &mut out_kt,
                &mut out_vt,
                &mut out_gbt,
            )
        };
        if ok && !out_y.is_null() && !out_kt.is_null() && !out_vt.is_null() && !out_gbt.is_null() {
            return Ok(GdpDeferredVerifyLanesOutputs {
                out: MxArray::from_handle(out_y, "nemochonk::gdp_verify_deferred_lanes:out")?,
                k_hat_tape: MxArray::from_handle(
                    out_kt,
                    "nemochonk::gdp_verify_deferred_lanes:k_hat",
                )?,
                v_tape: MxArray::from_handle(out_vt, "nemochonk::gdp_verify_deferred_lanes:v")?,
                g_beta_tape: MxArray::from_handle(
                    out_gbt,
                    "nemochonk::gdp_verify_deferred_lanes:g_beta",
                )?,
            });
        }
        unsafe {
            if !out_y.is_null() {
                sys::mlx_array_delete(out_y);
            }
            if !out_kt.is_null() {
                sys::mlx_array_delete(out_kt);
            }
            if !out_vt.is_null() {
                sys::mlx_array_delete(out_vt);
            }
            if !out_gbt.is_null() {
                sys::mlx_array_delete(out_gbt);
            }
        }
    }

    let h = a_log.size()? as i64;
    let n_h = i64::from(num_householder);
    let c_conv = h * (128 + n_h * 128 + n_h * 64);
    let conv_stacked = match conv_states_in {
        Some(ins) if ins.len() == 1 => ins[0].expand_dims(0)?,
        Some(ins) => {
            let mut expanded = Vec::with_capacity(b);
            for c in ins {
                expanded.push(c.expand_dims(0)?);
            }
            let refs: Vec<&MxArray> = expanded.iter().collect();
            MxArray::concatenate_many(refs, Some(0))?
        }
        None => MxArray::zeros(&[b_i64, 3, c_conv], Some(DType::BFloat16))?,
    };
    let rec_stacked = match rec_states_in {
        Some(ins) if ins.len() == 1 => ins[0].expand_dims(0)?,
        Some(ins) => {
            let mut expanded = Vec::with_capacity(b);
            for r in ins {
                expanded.push(r.expand_dims(0)?);
            }
            let refs: Vec<&MxArray> = expanded.iter().collect();
            MxArray::concatenate_many(refs, Some(0))?
        }
        None => MxArray::zeros(&[b_i64, h, 64, 128], Some(DType::Float32))?,
    };
    let res = gdp_verify_deferred_fallback(
        qkv_gate,
        decay_beta,
        conv_w,
        a_log,
        dt_bias,
        o_norm_w,
        &conv_stacked,
        &rec_stacked,
        num_householder,
        decay_lower_bound,
        norm_eps,
    )?;
    Ok(GdpDeferredVerifyLanesOutputs {
        out: res.out,
        k_hat_tape: res.k_hat_tape,
        v_tape: res.v_tape,
        g_beta_tape: res.g_beta_tape,
    })
}

#[allow(clippy::too_many_arguments)]
fn gdp_verify_deferred_fallback(
    qkv_gate: &MxArray,
    decay_beta: &MxArray,
    conv_w: &MxArray,
    a_log: &MxArray,
    dt_bias: &MxArray,
    o_norm_w: &MxArray,
    conv_state_in: &MxArray,
    rec_state_in: &MxArray,
    num_householder: u32,
    decay_lower_bound: f32,
    norm_eps: f32,
) -> Result<GdpDeferredVerifyOutputs> {
    const DK: i64 = 128;
    const DV: i64 = 64;
    let b = qkv_gate.shape_at(0)?;
    let k_steps = qkv_gate.shape_at(1)?;
    let h = a_log.size()? as i64;
    let n_h = i64::from(num_householder);
    let c_q = h * DK;
    let c_k = h * n_h * DK;
    let c_v = h * n_h * DV;
    let c_conv = c_q + c_k + c_v;
    let c_all = c_conv + h * DV;

    let mut conv_state = conv_state_in.clone();
    let mut rec_state = rec_state_in.astype(DType::Float32)?;
    let conv_w_f32 = conv_w
        .astype(DType::Float32)?
        .reshape(&[c_conv, 4])?
        .transpose(Some(&[1, 0]))?
        .expand_dims(0)?;
    let neg_exp_a = a_log
        .astype(DType::Float32)?
        .exp()?
        .negative()?
        .reshape(&[1, h])?;
    let dt_b = dt_bias.astype(DType::Float32)?.reshape(&[1, h])?;
    let o_w = if o_norm_w.size()? as i64 == DV {
        o_norm_w.astype(DType::Float32)?.reshape(&[1, 1, DV])?
    } else {
        o_norm_w.astype(DType::Float32)?.reshape(&[1, h, DV])?
    };
    let inv_sqrt_dk = (DK as f64).sqrt().recip();

    let mut outs = Vec::with_capacity(k_steps as usize);
    let mut k_tapes = Vec::with_capacity(k_steps as usize);
    let mut v_tapes = Vec::with_capacity(k_steps as usize);
    let mut gb_tapes = Vec::with_capacity(k_steps as usize);
    let mut c_tapes = Vec::with_capacity(k_steps as usize);

    for t in 0..k_steps {
        let x_step = qkv_gate.slice(&[0, t, 0], &[b, t + 1, c_conv])?;
        let z_step = qkv_gate
            .slice(&[0, t, c_conv], &[b, t + 1, c_all])?
            .reshape(&[b, h, DV])?
            .astype(DType::Float32)?;
        let win = MxArray::concatenate(&conv_state, &x_step, 1)?;
        conv_state = win.slice(&[0, 1, 0], &[b, 4, c_conv])?;

        let conv_out = win
            .astype(DType::Float32)?
            .mul(&conv_w_f32)?
            .sum(Some(&[1]), Some(false))?;
        let act = conv_out.mul(&Activations::sigmoid(&conv_out)?)?;

        let q_raw = act.slice(&[0, 0], &[b, c_q])?.reshape(&[b, h, DK])?;
        let q_norm = q_raw
            .square()?
            .sum(Some(&[-1]), Some(true))?
            .add_scalar(1e-6)?
            .sqrt()?;
        let q_hat = q_raw.div(&q_norm)?.mul_scalar(inv_sqrt_dk)?;

        let k_raw = act
            .slice(&[0, c_q], &[b, c_q + c_k])?
            .reshape(&[b, h, n_h, DK])?;
        let k_norm = k_raw
            .square()?
            .sum(Some(&[-1]), Some(true))?
            .add_scalar(1e-6)?
            .sqrt()?;
        let k_hat = k_raw.div(&k_norm)?;
        let v_act = act
            .slice(&[0, c_q + c_k], &[b, c_conv])?
            .reshape(&[b, h, n_h, DV])?;

        let db_t = decay_beta
            .slice(&[0, t, 0], &[b, t + 1, h * (1 + n_h)])?
            .reshape(&[b, h * (1 + n_h)])?
            .astype(DType::Float32)?;
        let a_t = db_t.slice(&[0, 0], &[b, h])?;
        let u = a_t.add(&dt_b)?;
        let sp = u
            .greater(&MxArray::scalar_float(20.0)?.astype(DType::Float32)?)?
            .where_(&u, &u.exp()?.log1p()?)?;
        let g = neg_exp_a
            .mul(&sp)?
            .clip(Some(f64::from(decay_lower_bound)), None)?;
        let decay = g.exp()?; // [B, H]
        rec_state = rec_state.mul(&decay.reshape(&[b, h, 1, 1])?)?;

        let b_t = Activations::sigmoid(
            &db_t
                .slice(&[0, h], &[b, h * (1 + n_h)])?
                .reshape(&[b, h, n_h])?,
        )?;
        for m in 0..n_h {
            let km = k_hat
                .slice(&[0, 0, m, 0], &[b, h, m + 1, DK])?
                .reshape(&[b, h, DK, 1])?;
            let vm = v_act
                .slice(&[0, 0, m, 0], &[b, h, m + 1, DV])?
                .reshape(&[b, h, DV])?;
            let bm = b_t.slice(&[0, 0, m], &[b, h, m + 1])?.reshape(&[b, h, 1])?;
            let kv_mem = rec_state.matmul(&km)?.squeeze(Some(&[-1]))?;
            let delta = vm.sub(&kv_mem)?.mul(&bm)?;
            let outer = delta
                .expand_dims(-1)?
                .matmul(&km.transpose(Some(&[0, 1, 3, 2]))?)?;
            rec_state = rec_state.add(&outer)?;
        }

        let o = rec_state
            .matmul(&q_hat.expand_dims(-1)?)?
            .squeeze(Some(&[-1]))?;
        let y = o.mul(&z_step.mul(&Activations::sigmoid(&z_step)?)?)?;
        let rms = y
            .square()?
            .mean(Some(&[-1]), Some(true))?
            .add_scalar(f64::from(norm_eps))?
            .sqrt()?;
        let out_t = y
            .div(&rms)?
            .mul(&o_w)?
            .astype(DType::BFloat16)?
            .reshape(&[b, 1, h * DV])?;

        let gb_t = MxArray::concatenate(&decay.expand_dims(-1)?, &b_t, -1)?;
        outs.push(out_t);
        k_tapes.push(k_hat.expand_dims(1)?);
        v_tapes.push(v_act.expand_dims(1)?);
        gb_tapes.push(gb_t.expand_dims(1)?);
        c_tapes.push(conv_state.expand_dims(1)?);
    }

    let cat1 = |mut items: Vec<MxArray>| -> Result<MxArray> {
        if items.len() == 1 {
            Ok(items.swap_remove(0))
        } else {
            let refs: Vec<&MxArray> = items.iter().collect();
            MxArray::concatenate_many(refs, Some(1))
        }
    };

    Ok(GdpDeferredVerifyOutputs {
        out: cat1(outs)?,
        k_hat_tape: cat1(k_tapes)?,
        v_tape: cat1(v_tapes)?,
        g_beta_tape: cat1(gb_tapes)?,
        conv_state_tape: cat1(c_tapes)?,
    })
}

/// Batched deferred GDP replay commit: replays `0..keep_steps[b]` steps from `rec_state_in`
/// using the compact deferred tape and returns standalone compact `rec_state_out [B, H, 64, 128]` F32.
pub fn gdp_replay_commit(
    rec_state_in: &MxArray,
    k_hat_tape: &MxArray,
    v_tape: &MxArray,
    g_beta_tape: &MxArray,
    keep_steps: &MxArray,
) -> Result<MxArray> {
    if native_gpu_active() {
        let raw = unsafe {
            sys::mlx_nemochonk_gdp_replay_commit(
                rec_state_in.as_raw_ptr(),
                k_hat_tape.as_raw_ptr(),
                v_tape.as_raw_ptr(),
                g_beta_tape.as_raw_ptr(),
                keep_steps.as_raw_ptr(),
            )
        };
        if !raw.is_null() {
            return MxArray::from_handle(raw, "nemochonk::gdp_replay_commit");
        }
    }
    let b = rec_state_in.shape_at(0)?;
    let keeps = keep_steps.to_int32()?;
    let mut lanes = Vec::with_capacity(b as usize);
    for lane in 0..b {
        let k = keeps[lane as usize].max(0) as u32;
        lanes.push(
            gdp_replay_commit_lane_fallback(
                rec_state_in,
                k_hat_tape,
                v_tape,
                g_beta_tape,
                lane as u32,
                k,
            )?
            .expand_dims(0)?,
        );
    }
    if lanes.len() == 1 {
        Ok(lanes.swap_remove(0))
    } else {
        let refs: Vec<&MxArray> = lanes.iter().collect();
        MxArray::concatenate_many(refs, Some(0))
    }
}

/// Single-lane deferred GDP replay commit: replays `0..keep_steps` for `lane_idx`
/// and returns standalone compact `[H, 64, 128]` F32.
pub fn gdp_replay_commit_lane(
    rec_state_in: &MxArray,
    k_hat_tape: &MxArray,
    v_tape: &MxArray,
    g_beta_tape: &MxArray,
    lane_idx: u32,
    keep_steps: u32,
) -> Result<MxArray> {
    if native_gpu_active() {
        let raw = unsafe {
            sys::mlx_nemochonk_gdp_replay_commit_lane(
                rec_state_in.as_raw_ptr(),
                k_hat_tape.as_raw_ptr(),
                v_tape.as_raw_ptr(),
                g_beta_tape.as_raw_ptr(),
                lane_idx,
                keep_steps,
            )
        };
        if !raw.is_null() {
            return MxArray::from_handle(raw, "nemochonk::gdp_replay_commit_lane");
        }
    }
    gdp_replay_commit_lane_fallback(
        rec_state_in,
        k_hat_tape,
        v_tape,
        g_beta_tape,
        lane_idx,
        keep_steps,
    )
}

/// Zero-copy batched multi-lane deferred GDP replay commit (`B >= 1`).
///
/// Replays `0..keep_steps[b]` for every lane and writes standalone compact per-lane
/// `conv_states_out[b] [3, C_conv]` BF16 (reconstructed directly from `conv_states_in[b]`
/// and `qkv_gate[b, 0..keep, 0..C_conv]`) and `rec_states_out[b] [H, 64, 128]` F32 in a
/// single GPU dispatch for `B <= 4` (chunked in groups of 4 for `B > 4`), eliminating
/// `conv_state_tape` writes during verify and per-lane commit dispatches.
#[allow(clippy::too_many_arguments)]
pub fn gdp_replay_commit_lanes(
    rec_states_in: &[&MxArray],
    conv_states_in: &[&MxArray],
    k_hat_tape: &MxArray,
    v_tape: &MxArray,
    g_beta_tape: &MxArray,
    qkv_gate: &MxArray,
    keep_steps: &[u32],
) -> Result<GdpReplayCommitLanesOutputs> {
    let b = rec_states_in.len();
    if b == 0 || conv_states_in.len() != b || keep_steps.len() != b {
        return Err(Error::from_reason(format!(
            "nemochonk::gdp_replay_commit_lanes: invalid lane counts rec={} conv={} keep={}",
            rec_states_in.len(),
            conv_states_in.len(),
            keep_steps.len()
        )));
    }
    if qkv_gate.ndim()? != 3 || qkv_gate.shape_at(0)? as usize != b {
        return Err(Error::from_reason(format!(
            "nemochonk::gdp_replay_commit_lanes: expected 3D qkv_gate [B={b}, K, C_all], got shape {:?}",
            qkv_gate.shape()?.as_ref()
        )));
    }
    if native_gpu_active() {
        let rec_ptrs: Vec<*mut sys::mlx_array> =
            rec_states_in.iter().map(|a| a.as_raw_ptr()).collect();
        let conv_ptrs: Vec<*mut sys::mlx_array> =
            conv_states_in.iter().map(|a| a.as_raw_ptr()).collect();
        let mut out_conv_ptrs = vec![std::ptr::null_mut(); b];
        let mut out_rec_ptrs = vec![std::ptr::null_mut(); b];
        let ok = unsafe {
            sys::mlx_nemochonk_gdp_replay_commit_lanes(
                rec_ptrs.as_ptr(),
                conv_ptrs.as_ptr(),
                k_hat_tape.as_raw_ptr(),
                v_tape.as_raw_ptr(),
                g_beta_tape.as_raw_ptr(),
                qkv_gate.as_raw_ptr(),
                keep_steps.as_ptr(),
                b,
                out_conv_ptrs.as_mut_ptr(),
                out_rec_ptrs.as_mut_ptr(),
            )
        };
        if ok
            && out_conv_ptrs.iter().all(|p| !p.is_null())
            && out_rec_ptrs.iter().all(|p| !p.is_null())
        {
            let mut conv_states_out = Vec::with_capacity(b);
            let mut rec_states_out = Vec::with_capacity(b);
            for (c_ptr, r_ptr) in out_conv_ptrs.into_iter().zip(out_rec_ptrs) {
                conv_states_out.push(MxArray::from_handle(
                    c_ptr,
                    "nemochonk::gdp_replay_commit_lanes:conv_out",
                )?);
                rec_states_out.push(MxArray::from_handle(
                    r_ptr,
                    "nemochonk::gdp_replay_commit_lanes:rec_out",
                )?);
            }
            return Ok(GdpReplayCommitLanesOutputs {
                conv_states_out,
                rec_states_out,
            });
        }
        unsafe {
            for p in out_conv_ptrs.into_iter().chain(out_rec_ptrs) {
                if !p.is_null() {
                    sys::mlx_array_delete(p);
                }
            }
        }
    }

    let rec_stacked = if b == 1 {
        rec_states_in[0].expand_dims(0)?
    } else {
        let mut expanded = Vec::with_capacity(b);
        for r in rec_states_in {
            expanded.push(r.expand_dims(0)?);
        }
        let refs: Vec<&MxArray> = expanded.iter().collect();
        MxArray::concatenate_many(refs, Some(0))?
    };
    let k_max = k_hat_tape.shape_at(1)? as u32;
    let mut conv_states_out = Vec::with_capacity(b);
    let mut rec_states_out = Vec::with_capacity(b);
    for (lane, &keep_raw) in keep_steps.iter().enumerate() {
        let keep = keep_raw.min(k_max);
        rec_states_out.push(gdp_replay_commit_lane_fallback(
            &rec_stacked,
            k_hat_tape,
            v_tape,
            g_beta_tape,
            lane as u32,
            keep,
        )?);
        let c_conv = conv_states_in[lane].shape_at(1)?;
        let conv_dt = conv_states_in[lane].dtype()?;
        if keep == 0 {
            conv_states_out.push(conv_states_in[lane].deep_copy()?);
        } else if keep < 3 {
            let li = lane as i64;
            let k_i64 = i64::from(keep);
            let old_tail = conv_states_in[lane].slice(&[k_i64, 0], &[3, c_conv])?;
            let mut new_head = qkv_gate
                .slice(&[li, 0, 0], &[li + 1, k_i64, c_conv])?
                .squeeze(Some(&[0]))?;
            if new_head.dtype()? != conv_dt {
                new_head = new_head.astype(conv_dt)?;
            }
            conv_states_out.push(MxArray::concatenate(&old_tail, &new_head, 0)?);
        } else {
            let li = lane as i64;
            let k_i64 = i64::from(keep);
            let mut win = qkv_gate
                .slice(&[li, k_i64 - 3, 0], &[li + 1, k_i64, c_conv])?
                .squeeze(Some(&[0]))?;
            if win.dtype()? != conv_dt {
                win = win.astype(conv_dt)?;
            }
            conv_states_out.push(win.deep_copy()?);
        }
    }
    Ok(GdpReplayCommitLanesOutputs {
        conv_states_out,
        rec_states_out,
    })
}

fn gdp_replay_commit_lane_fallback(
    rec_state_in: &MxArray,
    k_hat_tape: &MxArray,
    v_tape: &MxArray,
    g_beta_tape: &MxArray,
    lane_idx: u32,
    keep_steps: u32,
) -> Result<MxArray> {
    const DK: i64 = 128;
    const DV: i64 = 64;
    let b_i = i64::from(lane_idx);
    let h = rec_state_in.shape_at(1)?;
    let k_max = k_hat_tape.shape_at(1)?;
    let n_h = k_hat_tape.shape_at(3)?;
    let keep = i64::from(keep_steps).min(k_max);

    let mut st = rec_state_in
        .slice(&[b_i, 0, 0, 0], &[b_i + 1, h, DV, DK])?
        .squeeze(Some(&[0]))?
        .astype(DType::Float32)?; // [H, 64, 128]
    for t in 0..keep {
        let gb = g_beta_tape
            .slice(&[b_i, t, 0, 0], &[b_i + 1, t + 1, h, 1 + n_h])?
            .reshape(&[h, 1 + n_h])?
            .astype(DType::Float32)?;
        let decay = gb.slice(&[0, 0], &[h, 1])?.reshape(&[h, 1, 1])?;
        st = st.mul(&decay)?;
        let kt = k_hat_tape
            .slice(&[b_i, t, 0, 0, 0], &[b_i + 1, t + 1, h, n_h, DK])?
            .reshape(&[h, n_h, DK])?
            .astype(DType::Float32)?;
        let vt = v_tape
            .slice(&[b_i, t, 0, 0, 0], &[b_i + 1, t + 1, h, n_h, DV])?
            .reshape(&[h, n_h, DV])?
            .astype(DType::Float32)?;
        for m in 0..n_h {
            let km = kt
                .slice(&[0, m, 0], &[h, m + 1, DK])?
                .reshape(&[h, DK, 1])?;
            let vm = vt.slice(&[0, m, 0], &[h, m + 1, DV])?.reshape(&[h, DV])?;
            let bm = gb.slice(&[0, 1 + m], &[h, 2 + m])?.reshape(&[h, 1])?;
            let kv_mem = st.matmul(&km)?.squeeze(Some(&[-1]))?;
            let delta = vm.sub(&kv_mem)?.mul(&bm)?;
            let outer = delta
                .expand_dims(-1)?
                .matmul(&km.transpose(Some(&[0, 2, 1]))?)?;
            st = st.add(&outer)?;
        }
    }
    Ok(st)
}

/// Single-dispatch fused Gated DeltaProduct decode/verify batch (`B >= 1, K >= 1`).
#[allow(clippy::too_many_arguments)]
pub fn gdp_decode_batch(
    qkv_gate: &MxArray,
    decay_beta: &MxArray,
    conv_w: &MxArray,
    a_log: &MxArray,
    dt_bias: &MxArray,
    o_norm_w: &MxArray,
    conv_state_in: &MxArray,
    rec_state_in: &MxArray,
    num_householder: u32,
    decay_lower_bound: f32,
    norm_eps: f32,
    save_tape: bool,
) -> Result<GdpDecodeOutputs> {
    if native_gpu_active() {
        let mut out_y = std::ptr::null_mut();
        let mut out_conv = std::ptr::null_mut();
        let mut out_rec = std::ptr::null_mut();
        let mut out_rec_tape = std::ptr::null_mut();
        let mut out_conv_tape = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_nemochonk_gdp_decode_batch(
                qkv_gate.as_raw_ptr(),
                decay_beta.as_raw_ptr(),
                conv_w.as_raw_ptr(),
                a_log.as_raw_ptr(),
                dt_bias.as_raw_ptr(),
                o_norm_w.as_raw_ptr(),
                conv_state_in.as_raw_ptr(),
                rec_state_in.as_raw_ptr(),
                num_householder,
                decay_lower_bound,
                norm_eps,
                save_tape,
                &mut out_y,
                &mut out_conv,
                &mut out_rec,
                &mut out_rec_tape,
                &mut out_conv_tape,
            )
        };
        if ok && !out_y.is_null() && !out_conv.is_null() && !out_rec.is_null() {
            let rec_state_tape = if save_tape {
                Some(MxArray::from_handle(
                    out_rec_tape,
                    "nemochonk::gdp_decode_batch:rec_tape",
                )?)
            } else {
                None
            };
            let conv_state_tape = if save_tape {
                Some(MxArray::from_handle(
                    out_conv_tape,
                    "nemochonk::gdp_decode_batch:conv_tape",
                )?)
            } else {
                None
            };
            return Ok(GdpDecodeOutputs {
                out: MxArray::from_handle(out_y, "nemochonk::gdp_decode_batch:out")?,
                conv_state_out: MxArray::from_handle(
                    out_conv,
                    "nemochonk::gdp_decode_batch:conv_out",
                )?,
                rec_state_out: MxArray::from_handle(
                    out_rec,
                    "nemochonk::gdp_decode_batch:rec_out",
                )?,
                rec_state_tape,
                conv_state_tape,
            });
        }
    }
    gdp_fallback(
        qkv_gate,
        decay_beta,
        conv_w,
        a_log,
        dt_bias,
        o_norm_w,
        Some(conv_state_in),
        Some(rec_state_in),
        num_householder,
        decay_lower_bound,
        norm_eps,
        save_tape,
    )
}

/// Zero-copy multi-lane Gated DeltaProduct decode (`B >= 1, K == 1`).
///
/// Reads and writes each lane's standalone `[3, C_conv]` conv state and `[H, 64, 128]`
/// recurrent state directly on Metal without `stack_batch` or `scatter_batch` copies.
#[allow(clippy::too_many_arguments)]
pub fn gdp_decode_lanes(
    qkv_gate: &MxArray,
    decay_beta: &MxArray,
    conv_w: &MxArray,
    a_log: &MxArray,
    dt_bias: &MxArray,
    o_norm_w: &MxArray,
    conv_states_in: &[&MxArray],
    rec_states_in: &[&MxArray],
    num_householder: u32,
    decay_lower_bound: f32,
    norm_eps: f32,
) -> Result<GdpDecodeLanesOutputs> {
    let b = conv_states_in.len();
    if b == 0 || rec_states_in.len() != b {
        return Err(Error::from_reason(format!(
            "nemochonk::gdp_decode_lanes: invalid lane counts conv={} rec={}",
            conv_states_in.len(),
            rec_states_in.len()
        )));
    }
    if native_gpu_active() {
        let conv_ptrs: Vec<*mut sys::mlx_array> =
            conv_states_in.iter().map(|a| a.as_raw_ptr()).collect();
        let rec_ptrs: Vec<*mut sys::mlx_array> =
            rec_states_in.iter().map(|a| a.as_raw_ptr()).collect();
        let mut out_y = std::ptr::null_mut();
        let mut out_conv_ptrs = vec![std::ptr::null_mut(); b];
        let mut out_rec_ptrs = vec![std::ptr::null_mut(); b];
        let ok = unsafe {
            sys::mlx_nemochonk_gdp_decode_lanes(
                qkv_gate.as_raw_ptr(),
                decay_beta.as_raw_ptr(),
                conv_w.as_raw_ptr(),
                a_log.as_raw_ptr(),
                dt_bias.as_raw_ptr(),
                o_norm_w.as_raw_ptr(),
                conv_ptrs.as_ptr(),
                rec_ptrs.as_ptr(),
                b,
                num_householder,
                decay_lower_bound,
                norm_eps,
                &mut out_y,
                out_conv_ptrs.as_mut_ptr(),
                out_rec_ptrs.as_mut_ptr(),
            )
        };
        if ok
            && !out_y.is_null()
            && out_conv_ptrs.iter().all(|p| !p.is_null())
            && out_rec_ptrs.iter().all(|p| !p.is_null())
        {
            let out = MxArray::from_handle(out_y, "nemochonk::gdp_decode_lanes:out")?;
            let mut conv_states_out = Vec::with_capacity(b);
            let mut rec_states_out = Vec::with_capacity(b);
            for (c_ptr, r_ptr) in out_conv_ptrs.into_iter().zip(out_rec_ptrs) {
                conv_states_out.push(MxArray::from_handle(
                    c_ptr,
                    "nemochonk::gdp_decode_lanes:conv_out",
                )?);
                rec_states_out.push(MxArray::from_handle(
                    r_ptr,
                    "nemochonk::gdp_decode_lanes:rec_out",
                )?);
            }
            return Ok(GdpDecodeLanesOutputs {
                out,
                conv_states_out,
                rec_states_out,
            });
        }
    }

    // Fallback: stack -> gdp_decode_batch -> unstack standalone per-lane states.
    let conv_stacked = if b == 1 {
        conv_states_in[0].expand_dims(0)?
    } else {
        let mut expanded = Vec::with_capacity(b);
        for c in conv_states_in {
            expanded.push(c.expand_dims(0)?);
        }
        let refs: Vec<&MxArray> = expanded.iter().collect();
        MxArray::concatenate_many(refs, Some(0))?
    };
    let rec_stacked = if b == 1 {
        rec_states_in[0].expand_dims(0)?
    } else {
        let mut expanded = Vec::with_capacity(b);
        for r in rec_states_in {
            expanded.push(r.expand_dims(0)?);
        }
        let refs: Vec<&MxArray> = expanded.iter().collect();
        MxArray::concatenate_many(refs, Some(0))?
    };
    let res = gdp_decode_batch(
        qkv_gate,
        decay_beta,
        conv_w,
        a_log,
        dt_bias,
        o_norm_w,
        &conv_stacked,
        &rec_stacked,
        num_householder,
        decay_lower_bound,
        norm_eps,
        false,
    )?;
    let conv_shape = res.conv_state_out.shape()?;
    let rec_shape = res.rec_state_out.shape()?;
    let mut conv_states_out = Vec::with_capacity(b);
    let mut rec_states_out = Vec::with_capacity(b);
    for lane in 0..b {
        let i = lane as i64;
        let c = res
            .conv_state_out
            .slice(&[i, 0, 0], &[i + 1, conv_shape[1], conv_shape[2]])?
            .squeeze(Some(&[0]))?;
        let r = res
            .rec_state_out
            .slice(
                &[i, 0, 0, 0],
                &[i + 1, rec_shape[1], rec_shape[2], rec_shape[3]],
            )?
            .squeeze(Some(&[0]))?;
        conv_states_out.push(c);
        rec_states_out.push(r);
    }
    Ok(GdpDecodeLanesOutputs {
        out: res.out,
        conv_states_out,
        rec_states_out,
    })
}

/// Multi-dispatch fused Gated DeltaProduct prefill (zero CPU sync).
#[allow(clippy::too_many_arguments)]
pub fn gdp_prefill(
    qkv_gate: &MxArray,
    decay_beta: &MxArray,
    conv_w: &MxArray,
    a_log: &MxArray,
    dt_bias: &MxArray,
    o_norm_w: &MxArray,
    conv_state_in: Option<&MxArray>,
    rec_state_in: Option<&MxArray>,
    num_householder: u32,
    decay_lower_bound: f32,
    norm_eps: f32,
) -> Result<GdpPrefillOutputs> {
    if native_gpu_active() {
        let mut out_y = std::ptr::null_mut();
        let mut out_conv = std::ptr::null_mut();
        let mut out_rec = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_nemochonk_gdp_prefill(
                qkv_gate.as_raw_ptr(),
                decay_beta.as_raw_ptr(),
                conv_w.as_raw_ptr(),
                a_log.as_raw_ptr(),
                dt_bias.as_raw_ptr(),
                o_norm_w.as_raw_ptr(),
                conv_state_in.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                rec_state_in.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                num_householder,
                decay_lower_bound,
                norm_eps,
                &mut out_y,
                &mut out_conv,
                &mut out_rec,
            )
        };
        if ok && !out_y.is_null() && !out_conv.is_null() && !out_rec.is_null() {
            return Ok(GdpPrefillOutputs {
                out: MxArray::from_handle(out_y, "nemochonk::gdp_prefill:out")?,
                conv_state_out: MxArray::from_handle(out_conv, "nemochonk::gdp_prefill:conv_out")?,
                rec_state_out: MxArray::from_handle(out_rec, "nemochonk::gdp_prefill:rec_out")?,
            });
        }
    }
    let was_2d = qkv_gate.ndim()? == 2;
    let qkv_3d = if was_2d {
        qkv_gate.expand_dims(0)?
    } else {
        qkv_gate.clone()
    };
    let db_3d = if decay_beta.ndim()? == 2 {
        decay_beta.expand_dims(0)?
    } else {
        decay_beta.clone()
    };
    let cin_3d = match conv_state_in {
        Some(c) if c.ndim()? == 2 => Some(c.expand_dims(0)?),
        Some(c) => Some(c.clone()),
        None => None,
    };
    let rin_4d = match rec_state_in {
        Some(r) if r.ndim()? == 3 => Some(r.expand_dims(0)?),
        Some(r) => Some(r.clone()),
        None => None,
    };
    let res = gdp_fallback(
        &qkv_3d,
        &db_3d,
        conv_w,
        a_log,
        dt_bias,
        o_norm_w,
        cin_3d.as_ref(),
        rin_4d.as_ref(),
        num_householder,
        decay_lower_bound,
        norm_eps,
        false,
    )?;
    if was_2d {
        Ok(GdpPrefillOutputs {
            out: res.out.squeeze(Some(&[0]))?,
            conv_state_out: res.conv_state_out.squeeze(Some(&[0]))?,
            rec_state_out: res.rec_state_out.squeeze(Some(&[0]))?,
        })
    } else {
        Ok(GdpPrefillOutputs {
            out: res.out,
            conv_state_out: res.conv_state_out,
            rec_state_out: res.rec_state_out,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn gdp_fallback(
    qkv_gate: &MxArray,
    decay_beta: &MxArray,
    conv_w: &MxArray,
    a_log: &MxArray,
    dt_bias: &MxArray,
    o_norm_w: &MxArray,
    conv_state_in: Option<&MxArray>,
    rec_state_in: Option<&MxArray>,
    num_householder: u32,
    decay_lower_bound: f32,
    norm_eps: f32,
    save_tape: bool,
) -> Result<GdpDecodeOutputs> {
    const DK: i64 = 128;
    const DV: i64 = 64;
    let b = qkv_gate.shape_at(0)?;
    let k_steps = qkv_gate.shape_at(1)?;
    let h = a_log.size()? as i64;
    let n_h = i64::from(num_householder);
    let c_q = h * DK;
    let c_k = h * n_h * DK;
    let c_v = h * n_h * DV;
    let c_conv = c_q + c_k + c_v;
    let c_all = c_conv + h * DV;

    let mut conv_state = match conv_state_in {
        Some(c) => c.clone(),
        None => MxArray::zeros(&[b, 3, c_conv], Some(DType::BFloat16))?,
    };
    let mut rec_state = match rec_state_in {
        Some(r) => r.astype(DType::Float32)?,
        None => MxArray::zeros(&[b, h, DV, DK], Some(DType::Float32))?,
    };

    let conv_w_f32 = conv_w
        .astype(DType::Float32)?
        .reshape(&[c_conv, 4])?
        .transpose(Some(&[1, 0]))?
        .expand_dims(0)?; // [1, 4, C_conv]
    let neg_exp_a = a_log
        .astype(DType::Float32)?
        .exp()?
        .negative()?
        .reshape(&[1, h])?;
    let dt_b = dt_bias.astype(DType::Float32)?.reshape(&[1, h])?;
    let o_w = if o_norm_w.size()? as i64 == DV {
        o_norm_w.astype(DType::Float32)?.reshape(&[1, 1, DV])?
    } else {
        o_norm_w.astype(DType::Float32)?.reshape(&[1, h, DV])?
    };
    let inv_sqrt_dk = (DK as f64).sqrt().recip();

    let mut outs = Vec::with_capacity(k_steps as usize);
    let mut rec_tape = Vec::new();
    let mut conv_tape = Vec::new();

    for t in 0..k_steps {
        let x_step = qkv_gate.slice(&[0, t, 0], &[b, t + 1, c_conv])?; // [B, 1, C_conv]
        let z_step = qkv_gate
            .slice(&[0, t, c_conv], &[b, t + 1, c_all])?
            .reshape(&[b, h, DV])?
            .astype(DType::Float32)?;
        let win = MxArray::concatenate(&conv_state, &x_step, 1)?; // [B, 4, C_conv]
        conv_state = win.slice(&[0, 1, 0], &[b, 4, c_conv])?;

        let conv_out = win
            .astype(DType::Float32)?
            .mul(&conv_w_f32)?
            .sum(Some(&[1]), Some(false))?; // [B, C_conv]
        let act = conv_out.mul(&Activations::sigmoid(&conv_out)?)?;

        let q_raw = act.slice(&[0, 0], &[b, c_q])?.reshape(&[b, h, DK])?;
        let q_norm = q_raw
            .square()?
            .sum(Some(&[-1]), Some(true))?
            .add_scalar(1e-6)?
            .sqrt()?;
        let q_hat = q_raw.div(&q_norm)?.mul_scalar(inv_sqrt_dk)?; // [B, H, DK]

        let k_raw = act
            .slice(&[0, c_q], &[b, c_q + c_k])?
            .reshape(&[b, h, n_h, DK])?;
        let k_norm = k_raw
            .square()?
            .sum(Some(&[-1]), Some(true))?
            .add_scalar(1e-6)?
            .sqrt()?;
        let k_hat = k_raw.div(&k_norm)?; // [B, H, n_H, DK]

        let v_act = act
            .slice(&[0, c_q + c_k], &[b, c_conv])?
            .reshape(&[b, h, n_h, DV])?;

        let db_t = decay_beta
            .slice(&[0, t, 0], &[b, t + 1, h * (1 + n_h)])?
            .reshape(&[b, h * (1 + n_h)])?
            .astype(DType::Float32)?;
        let a_t = db_t.slice(&[0, 0], &[b, h])?;
        let u = a_t.add(&dt_b)?;
        let sp = u
            .greater(&MxArray::scalar_float(20.0)?.astype(DType::Float32)?)?
            .where_(&u, &u.exp()?.log1p()?)?;
        let g = neg_exp_a
            .mul(&sp)?
            .clip(Some(f64::from(decay_lower_bound)), None)?;
        let decay = g.exp()?.reshape(&[b, h, 1, 1])?;
        rec_state = rec_state.mul(&decay)?;

        let b_t = Activations::sigmoid(
            &db_t
                .slice(&[0, h], &[b, h * (1 + n_h)])?
                .reshape(&[b, h, n_h])?,
        )?;
        for m in 0..n_h {
            let km = k_hat
                .slice(&[0, 0, m, 0], &[b, h, m + 1, DK])?
                .reshape(&[b, h, DK, 1])?;
            let vm = v_act
                .slice(&[0, 0, m, 0], &[b, h, m + 1, DV])?
                .reshape(&[b, h, DV])?;
            let bm = b_t.slice(&[0, 0, m], &[b, h, m + 1])?.reshape(&[b, h, 1])?;
            let kv_mem = rec_state.matmul(&km)?.squeeze(Some(&[-1]))?; // [B, H, DV]
            let delta = vm.sub(&kv_mem)?.mul(&bm)?; // [B, H, DV]
            let outer = delta
                .expand_dims(-1)?
                .matmul(&km.transpose(Some(&[0, 1, 3, 2]))?)?;
            rec_state = rec_state.add(&outer)?;
        }

        let o = rec_state
            .matmul(&q_hat.expand_dims(-1)?)?
            .squeeze(Some(&[-1]))?; // [B, H, DV]
        let y = o.mul(&z_step.mul(&Activations::sigmoid(&z_step)?)?)?;
        let rms = y
            .square()?
            .mean(Some(&[-1]), Some(true))?
            .add_scalar(f64::from(norm_eps))?
            .sqrt()?;
        let out_t = y
            .div(&rms)?
            .mul(&o_w)?
            .astype(DType::BFloat16)?
            .reshape(&[b, 1, h * DV])?;
        outs.push(out_t);
        if save_tape {
            rec_tape.push(rec_state.expand_dims(1)?);
            conv_tape.push(conv_state.expand_dims(1)?);
        }
    }

    let out = if outs.len() == 1 {
        outs.swap_remove(0)
    } else {
        let refs: Vec<&MxArray> = outs.iter().collect();
        MxArray::concatenate_many(refs, Some(1))?
    };
    let rec_state_tape = if save_tape {
        let refs: Vec<&MxArray> = rec_tape.iter().collect();
        Some(MxArray::concatenate_many(refs, Some(1))?)
    } else {
        None
    };
    let conv_state_tape = if save_tape {
        let refs: Vec<&MxArray> = conv_tape.iter().collect();
        Some(MxArray::concatenate_many(refs, Some(1))?)
    } else {
        None
    };
    Ok(GdpDecodeOutputs {
        out,
        conv_state_out: conv_state,
        rec_state_out: rec_state,
        rec_state_tape,
        conv_state_tape,
    })
}

// ============================================================================
// 3. DSA Paged KV+Index Store, Indexer Top-K, Paged MQA
// ============================================================================

/// Outputs of [`dsa_kv_index_store`].
pub struct DsaKvIndexStoreOutputs {
    pub key_cache: MxArray,
    pub value_cache: MxArray,
    pub k_scales: Option<MxArray>,
    pub v_scales: Option<MxArray>,
    pub index_cache: MxArray,
    pub index_scales: Option<MxArray>,
}

#[derive(Clone)]
struct ValidatedDsaStore {
    t_dim: usize,
    nb: i64,
    bs: i64,
    total_slots: usize,
    kv_fmt: u32,
    index_is_fp8: bool,
    index_scale_shape: Vec<i64>,
}

#[allow(clippy::too_many_arguments)]
fn validate_dsa_kv_index_store(
    k: &MxArray,
    v: &MxArray,
    k_idx: &MxArray,
    slot_mapping: &MxArray,
    key_cache: &MxArray,
    value_cache: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    index_cache: &MxArray,
    index_scales: Option<&MxArray>,
) -> Result<ValidatedDsaStore> {
    if slot_mapping.ndim()? != 1 || slot_mapping.dtype()? != DType::Int32 {
        return Err(Error::from_reason(
            "nemochonk::dsa_kv_index_store: slot_mapping must be 1D Int32 [T >= 1]",
        ));
    }
    let t_i64 = slot_mapping.shape_at(0)?;
    if t_i64 < 1 {
        return Err(Error::from_reason(
            "nemochonk::dsa_kv_index_store: slot_mapping must have T >= 1",
        ));
    }
    let t_dim = t_i64 as usize;

    let valid_src = |arr: &MxArray, dim: i64, name: &str| -> Result<()> {
        if arr.dtype()? != DType::BFloat16 {
            return Err(Error::from_reason(format!(
                "nemochonk::dsa_kv_index_store: {name} must be BFloat16"
            )));
        }
        let ok = match arr.ndim()? {
            2 => arr.shape_at(0)? == t_i64 && arr.shape_at(1)? == dim,
            3 => arr.shape_at(0)? == t_i64 && arr.shape_at(1)? == 1 && arr.shape_at(2)? == dim,
            _ => false,
        };
        if !ok {
            return Err(Error::from_reason(format!(
                "nemochonk::dsa_kv_index_store: {name} must have shape [{t_i64}, {dim}] or [{t_i64}, 1, {dim}]"
            )));
        }
        Ok(())
    };
    valid_src(k, 256, "k")?;
    valid_src(v, 256, "v")?;
    valid_src(k_idx, 128, "k_idx")?;

    let kc_dt = key_cache.dtype()?;
    let kv_fmt: u32 = match kc_dt {
        DType::BFloat16 => 0,
        DType::Int8 => 1,
        DType::Uint8 => 2,
        other => {
            return Err(Error::from_reason(format!(
                "nemochonk::dsa_kv_index_store: key_cache must be BFloat16, Int8, or Uint8 (FP8), got {other:?}"
            )));
        }
    };
    if value_cache.dtype()? != kc_dt {
        return Err(Error::from_reason(
            "nemochonk::dsa_kv_index_store: value_cache dtype must match key_cache",
        ));
    }
    if key_cache.ndim()? != 4 || value_cache.ndim()? != 4 {
        return Err(Error::from_reason(
            "nemochonk::dsa_kv_index_store: key_cache and value_cache must be 4D [nb, 1, bs, 256]",
        ));
    }
    let nb = key_cache.shape_at(0)?;
    let bs = key_cache.shape_at(2)?;
    if nb < 1
        || key_cache.shape_at(1)? != 1
        || bs < 1
        || key_cache.shape_at(3)? != 256
        || value_cache.shape_at(0)? != nb
        || value_cache.shape_at(1)? != 1
        || value_cache.shape_at(2)? != bs
        || value_cache.shape_at(3)? != 256
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_kv_index_store: key_cache and value_cache must share shape [nb >= 1, 1, bs >= 1, 256]",
        ));
    }
    let ic_dt = index_cache.dtype()?;
    let index_is_fp8 = match ic_dt {
        DType::BFloat16 => false,
        DType::Uint8 => true,
        other => {
            return Err(Error::from_reason(format!(
                "nemochonk::dsa_kv_index_store: index_cache must be BFloat16 or Uint8 (FP8), got {other:?}"
            )));
        }
    };
    if index_cache.ndim()? != 3
        || index_cache.shape_at(0)? != nb
        || index_cache.shape_at(1)? != bs
        || index_cache.shape_at(2)? != 128
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_kv_index_store: index_cache must be 3D [nb, bs, 128]",
        ));
    }
    let index_scale_shape = if index_is_fp8 {
        let is = index_scales.ok_or_else(|| {
            Error::from_reason(
                "nemochonk::dsa_kv_index_store: FP8 index_cache requires index_scales",
            )
        })?;
        if is.dtype()? != DType::Uint8 {
            return Err(Error::from_reason(
                "nemochonk::dsa_kv_index_store: FP8 index_scales must be Uint8",
            ));
        }
        let ok = match is.ndim()? {
            2 => is.shape_at(0)? == nb && is.shape_at(1)? == bs,
            3 => is.shape_at(0)? == nb && is.shape_at(1)? == bs && is.shape_at(2)? == 1,
            _ => false,
        };
        if !ok {
            return Err(Error::from_reason(
                "nemochonk::dsa_kv_index_store: FP8 index_scales must have shape [nb, bs] or [nb, bs, 1]",
            ));
        }
        is.shape()?.to_vec()
    } else {
        if index_scales.is_some() {
            return Err(Error::from_reason(
                "nemochonk::dsa_kv_index_store: BF16 index_cache must not pass index_scales",
            ));
        }
        Vec::new()
    };
    let total_slots = (nb as usize).checked_mul(bs as usize).ok_or_else(|| {
        Error::from_reason("nemochonk::dsa_kv_index_store: cache slot count overflow")
    })?;
    if total_slots.checked_mul(256).is_none() || t_dim.checked_mul(256).is_none() {
        return Err(Error::from_reason(
            "nemochonk::dsa_kv_index_store: element count overflow",
        ));
    }
    if kv_fmt == 1 {
        let (Some(ks), Some(vs)) = (k_scales, v_scales) else {
            return Err(Error::from_reason(
                "nemochonk::dsa_kv_index_store: INT8 cache requires k_scales and v_scales",
            ));
        };
        if ks.dtype()? != DType::Float32
            || vs.dtype()? != DType::Float32
            || ks.ndim()? != 3
            || vs.ndim()? != 3
            || ks.shape_at(0)? != nb
            || ks.shape_at(1)? != 1
            || ks.shape_at(2)? != bs
            || vs.shape_at(0)? != nb
            || vs.shape_at(1)? != 1
            || vs.shape_at(2)? != bs
        {
            return Err(Error::from_reason(
                "nemochonk::dsa_kv_index_store: INT8 k_scales and v_scales must be 3D Float32 [nb, 1, bs]",
            ));
        }
    } else if kv_fmt == 2 {
        let (Some(ks), Some(vs)) = (k_scales, v_scales) else {
            return Err(Error::from_reason(
                "nemochonk::dsa_kv_index_store: FP8 cache requires k_scales and v_scales",
            ));
        };
        if ks.dtype()? != DType::Uint8
            || vs.dtype()? != DType::Uint8
            || ks.ndim()? != 4
            || vs.ndim()? != 4
            || ks.shape_at(0)? != nb
            || ks.shape_at(1)? != 1
            || ks.shape_at(2)? != bs
            || ks.shape_at(3)? != 2
            || vs.shape_at(0)? != nb
            || vs.shape_at(1)? != 1
            || vs.shape_at(2)? != bs
            || vs.shape_at(3)? != 2
        {
            return Err(Error::from_reason(
                "nemochonk::dsa_kv_index_store: FP8 k_scales and v_scales must be 4D Uint8 [nb, 1, bs, 2]",
            ));
        }
    }
    Ok(ValidatedDsaStore {
        t_dim,
        nb,
        bs,
        total_slots,
        kv_fmt,
        index_is_fp8,
        index_scale_shape,
    })
}

/// Single-dispatch fused DSA paged KV (BF16, INT8, or FP8 E4M3FN+UE8M0) + indexer key store.
#[allow(clippy::too_many_arguments)]
pub fn dsa_kv_index_store(
    k: &MxArray,
    v: &MxArray,
    k_idx: &MxArray,
    slot_mapping: &MxArray,
    key_cache: &MxArray,
    value_cache: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    index_cache: &MxArray,
    index_scales: Option<&MxArray>,
    fp8_round_idx: bool,
) -> Result<DsaKvIndexStoreOutputs> {
    let validated = validate_dsa_kv_index_store(
        k,
        v,
        k_idx,
        slot_mapping,
        key_cache,
        value_cache,
        k_scales,
        v_scales,
        index_cache,
        index_scales,
    )?;
    let kv_fmt = validated.kv_fmt;
    let has_kv_scales = kv_fmt != 0;
    let index_is_fp8 = validated.index_is_fp8;
    let use_native =
        native_gpu_active() && ((kv_fmt != 2 && !index_is_fp8) || cuda_kernels_available());
    if use_native {
        let mut out_kc = std::ptr::null_mut();
        let mut out_vc = std::ptr::null_mut();
        let mut out_ks = std::ptr::null_mut();
        let mut out_vs = std::ptr::null_mut();
        let mut out_ic = std::ptr::null_mut();
        let mut out_is = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_nemochonk_dsa_kv_index_store(
                k.as_raw_ptr(),
                v.as_raw_ptr(),
                k_idx.as_raw_ptr(),
                slot_mapping.as_raw_ptr(),
                key_cache.as_raw_ptr(),
                value_cache.as_raw_ptr(),
                k_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                v_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                index_cache.as_raw_ptr(),
                index_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                kv_fmt,
                fp8_round_idx,
                &mut out_kc,
                &mut out_vc,
                &mut out_ks,
                &mut out_vs,
                &mut out_ic,
                &mut out_is,
            )
        };
        if !ok
            || out_kc.is_null()
            || out_vc.is_null()
            || out_ic.is_null()
            || (has_kv_scales && (out_ks.is_null() || out_vs.is_null()))
            || (index_is_fp8 && out_is.is_null())
        {
            let backend_name = if active_backend() == ActiveBackend::MetalGpu {
                "Metal"
            } else {
                "CUDA"
            };
            return Err(Error::from_reason(format!(
                "nemochonk::dsa_kv_index_store: native in-place {backend_name} store failed"
            )));
        }
        return Ok(DsaKvIndexStoreOutputs {
            key_cache: MxArray::from_handle(out_kc, "nemochonk::dsa_kv_index_store:k")?,
            value_cache: MxArray::from_handle(out_vc, "nemochonk::dsa_kv_index_store:v")?,
            k_scales: if has_kv_scales {
                Some(MxArray::from_handle(
                    out_ks,
                    "nemochonk::dsa_kv_index_store:ks",
                )?)
            } else {
                None
            },
            v_scales: if has_kv_scales {
                Some(MxArray::from_handle(
                    out_vs,
                    "nemochonk::dsa_kv_index_store:vs",
                )?)
            } else {
                None
            },
            index_cache: MxArray::from_handle(out_ic, "nemochonk::dsa_kv_index_store:idx")?,
            index_scales: if index_is_fp8 {
                Some(MxArray::from_handle(
                    out_is,
                    "nemochonk::dsa_kv_index_store:idx_scales",
                )?)
            } else {
                None
            },
        });
    }
    dsa_kv_index_store_fallback(
        k,
        v,
        k_idx,
        slot_mapping,
        key_cache,
        value_cache,
        k_scales,
        v_scales,
        index_cache,
        index_scales,
        validated,
        fp8_round_idx,
    )
}

/// Outputs of [`dsa_kv_index_store_decoupled_cuda`].
pub struct DsaKvIndexStoreDecoupledOutputs {
    pub key_cache: MxArray,
    pub value_cache: MxArray,
    pub k_scales: Option<MxArray>,
    pub v_scales: Option<MxArray>,
    pub index_cache: Option<MxArray>,
    pub index_scales: Option<MxArray>,
}

/// Decoupled in-place CUDA store for SSD-KV:
/// - Writes `k`/`v` to hot paged KV planes `[hot_slots, 1, block_size, 256]` via `kv_slot_mapping [N]`.
/// - Optionally (`k_idx.is_some()` for `DsaMode::Full` layers; `None` for `DsaMode::Shared` layers)
///   writes `k_idx` to linear VRAM `index_cache [max_tokens, 128]` (or `[1, max_tokens, 128]`)
///   and optional `index_scales [max_tokens]` via `idx_slot_mapping [N]`.
#[allow(clippy::too_many_arguments)]
pub fn dsa_kv_index_store_decoupled_cuda(
    k: &MxArray,
    v: &MxArray,
    k_idx: Option<&MxArray>,
    kv_slot_mapping: &MxArray,
    idx_slot_mapping: Option<&MxArray>,
    key_cache: &MxArray,
    value_cache: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    index_cache: Option<&MxArray>,
    index_scales: Option<&MxArray>,
    fp8_round_idx: bool,
) -> Result<DsaKvIndexStoreDecoupledOutputs> {
    if kv_slot_mapping.ndim()? != 1
        || kv_slot_mapping.dtype()? != DType::Int32
        || kv_slot_mapping.shape_at(0)? < 1
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_kv_index_store_decoupled_cuda: kv_slot_mapping must be 1D Int32 [N >= 1]",
        ));
    }
    let t_dim_i64 = kv_slot_mapping.shape_at(0)?;
    let t_dim = t_dim_i64 as usize;
    let valid_src = |a: &MxArray, d: i64| -> Result<bool> {
        let nd = a.ndim()?;
        Ok(
            (nd == 2 && a.shape_at(0)? == t_dim_i64 && a.shape_at(1)? == d)
                || (nd == 3
                    && a.shape_at(0)? == t_dim_i64
                    && a.shape_at(1)? == 1
                    && a.shape_at(2)? == d),
        )
    };
    if !valid_src(k, 256)? || !valid_src(v, 256)? {
        return Err(Error::from_reason(
            "nemochonk::dsa_kv_index_store_decoupled_cuda: k and v must be [N, 256] or [N, 1, 256]",
        ));
    }
    if key_cache.ndim()? != 4 || value_cache.ndim()? != 4 {
        return Err(Error::from_reason(
            "nemochonk::dsa_kv_index_store_decoupled_cuda: key_cache/value_cache must be 4D [hot_slots, 1, bs, 256]",
        ));
    }
    let nb = key_cache.shape_at(0)?;
    let bs = key_cache.shape_at(2)?;
    if nb < 1
        || key_cache.shape_at(1)? != 1
        || bs < 1
        || key_cache.shape_at(3)? != 256
        || value_cache.shape_at(0)? != nb
        || value_cache.shape_at(1)? != 1
        || value_cache.shape_at(2)? != bs
        || value_cache.shape_at(3)? != 256
        || value_cache.dtype()? != key_cache.dtype()?
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_kv_index_store_decoupled_cuda: key_cache/value_cache shape or dtype mismatch",
        ));
    }
    let kv_fmt: u32 = match key_cache.dtype()? {
        DType::BFloat16 => 0,
        DType::Int8 => 1,
        DType::Uint8 => 2,
        other => {
            return Err(Error::from_reason(format!(
                "nemochonk::dsa_kv_index_store_decoupled_cuda: unsupported KV cache dtype {other:?}"
            )));
        }
    };
    let has_kv_scales = kv_fmt != 0;
    if kv_fmt == 1 {
        let (Some(ks), Some(vs)) = (k_scales, v_scales) else {
            return Err(Error::from_reason(
                "nemochonk::dsa_kv_index_store_decoupled_cuda: INT8 KV cache requires k_scales and v_scales",
            ));
        };
        if ks.dtype()? != DType::Float32
            || vs.dtype()? != DType::Float32
            || ks.ndim()? != 3
            || vs.ndim()? != 3
            || ks.shape_at(0)? != nb
            || ks.shape_at(1)? != 1
            || ks.shape_at(2)? != bs
            || vs.shape_at(0)? != nb
            || vs.shape_at(1)? != 1
            || vs.shape_at(2)? != bs
        {
            return Err(Error::from_reason(
                "nemochonk::dsa_kv_index_store_decoupled_cuda: INT8 k_scales/v_scales must be [hot_slots, 1, bs] Float32",
            ));
        }
    } else if kv_fmt == 2 {
        let (Some(ks), Some(vs)) = (k_scales, v_scales) else {
            return Err(Error::from_reason(
                "nemochonk::dsa_kv_index_store_decoupled_cuda: FP8 KV cache requires k_scales and v_scales",
            ));
        };
        let expected_sc = (nb as u64).saturating_mul(bs as u64).saturating_mul(2);
        if ks.dtype()? != DType::Uint8
            || vs.dtype()? != DType::Uint8
            || ks.size()? != expected_sc
            || vs.size()? != expected_sc
        {
            return Err(Error::from_reason(
                "nemochonk::dsa_kv_index_store_decoupled_cuda: FP8 k_scales/v_scales must be Uint8 with hot_slots * bs * 2 elements",
            ));
        }
    } else if k_scales.is_some() || v_scales.is_some() {
        return Err(Error::from_reason(
            "nemochonk::dsa_kv_index_store_decoupled_cuda: BF16 KV cache must not pass k_scales/v_scales",
        ));
    }

    let has_index = k_idx.is_some();
    let mut index_is_fp8 = false;
    let mut idx_max_tokens: i64 = 0;
    let mut ic_shape: Vec<i64> = Vec::new();
    let mut is_shape: Vec<i64> = Vec::new();
    if let Some(ki) = k_idx {
        let (Some(ism), Some(ic)) = (idx_slot_mapping, index_cache) else {
            return Err(Error::from_reason(
                "nemochonk::dsa_kv_index_store_decoupled_cuda: k_idx requires idx_slot_mapping and index_cache",
            ));
        };
        if !valid_src(ki, 128)? {
            return Err(Error::from_reason(
                "nemochonk::dsa_kv_index_store_decoupled_cuda: k_idx must be [N, 128] or [N, 1, 128]",
            ));
        }
        if ism.ndim()? != 1 || ism.dtype()? != DType::Int32 || ism.shape_at(0)? != t_dim_i64 {
            return Err(Error::from_reason(
                "nemochonk::dsa_kv_index_store_decoupled_cuda: idx_slot_mapping must be 1D Int32 [N]",
            ));
        }
        ic_shape = ic.shape()?.to_vec();
        idx_max_tokens = match ic_shape.as_slice() {
            [mt, 128] if *mt >= 1 => *mt,
            [1, mt, 128] if *mt >= 1 => *mt,
            _ => {
                return Err(Error::from_reason(
                    "nemochonk::dsa_kv_index_store_decoupled_cuda: index_cache must be [max_tokens, 128] or [1, max_tokens, 128]",
                ));
            }
        };
        match ic.dtype()? {
            DType::Uint8 => {
                index_is_fp8 = true;
                let is = index_scales.ok_or_else(|| {
                    Error::from_reason(
                        "nemochonk::dsa_kv_index_store_decoupled_cuda: FP8 Uint8 index_cache requires index_scales",
                    )
                })?;
                if is.dtype()? != DType::Uint8 {
                    return Err(Error::from_reason(
                        "nemochonk::dsa_kv_index_store_decoupled_cuda: FP8 index_scales must be Uint8",
                    ));
                }
                is_shape = is.shape()?.to_vec();
                let valid_is = matches!(
                    is_shape.as_slice(),
                    [mt] if *mt == idx_max_tokens
                ) || matches!(
                    is_shape.as_slice(),
                    [mt, 1] if *mt == idx_max_tokens
                ) || matches!(
                    is_shape.as_slice(),
                    [1, mt] if *mt == idx_max_tokens
                ) || matches!(
                    is_shape.as_slice(),
                    [1, mt, 1] if *mt == idx_max_tokens
                );
                if !valid_is {
                    return Err(Error::from_reason(
                        "nemochonk::dsa_kv_index_store_decoupled_cuda: FP8 index_scales shape mismatch",
                    ));
                }
            }
            DType::BFloat16 => {
                if index_scales.is_some() {
                    return Err(Error::from_reason(
                        "nemochonk::dsa_kv_index_store_decoupled_cuda: BF16 index_cache must not pass index_scales",
                    ));
                }
            }
            other => {
                return Err(Error::from_reason(format!(
                    "nemochonk::dsa_kv_index_store_decoupled_cuda: unsupported index_cache dtype {other:?}"
                )));
            }
        }
    } else if idx_slot_mapping.is_some() || index_cache.is_some() || index_scales.is_some() {
        return Err(Error::from_reason(
            "nemochonk::dsa_kv_index_store_decoupled_cuda: index args provided with k_idx=None",
        ));
    }

    if cuda_kernels_available() {
        let mut out_kc = std::ptr::null_mut();
        let mut out_vc = std::ptr::null_mut();
        let mut out_ks = std::ptr::null_mut();
        let mut out_vs = std::ptr::null_mut();
        let mut out_ic = std::ptr::null_mut();
        let mut out_is = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_nemochonk_dsa_kv_index_store_decoupled_cuda(
                k.as_raw_ptr(),
                v.as_raw_ptr(),
                k_idx.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                kv_slot_mapping.as_raw_ptr(),
                idx_slot_mapping.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                key_cache.as_raw_ptr(),
                value_cache.as_raw_ptr(),
                k_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                v_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                index_cache.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                index_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                kv_fmt,
                fp8_round_idx,
                &mut out_kc,
                &mut out_vc,
                &mut out_ks,
                &mut out_vs,
                &mut out_ic,
                &mut out_is,
            )
        };
        if !ok
            || out_kc.is_null()
            || out_vc.is_null()
            || (has_kv_scales && (out_ks.is_null() || out_vs.is_null()))
            || (has_index && out_ic.is_null())
            || (index_is_fp8 && out_is.is_null())
        {
            return Err(Error::from_reason(
                "nemochonk::dsa_kv_index_store_decoupled_cuda: native in-place CUDA store failed",
            ));
        }
        return Ok(DsaKvIndexStoreDecoupledOutputs {
            key_cache: MxArray::from_handle(out_kc, "nemochonk::dsa_kv_store_decoupled:k")?,
            value_cache: MxArray::from_handle(out_vc, "nemochonk::dsa_kv_store_decoupled:v")?,
            k_scales: if has_kv_scales {
                Some(MxArray::from_handle(
                    out_ks,
                    "nemochonk::dsa_kv_store_decoupled:ks",
                )?)
            } else {
                None
            },
            v_scales: if has_kv_scales {
                Some(MxArray::from_handle(
                    out_vs,
                    "nemochonk::dsa_kv_store_decoupled:vs",
                )?)
            } else {
                None
            },
            index_cache: if has_index {
                Some(MxArray::from_handle(
                    out_ic,
                    "nemochonk::dsa_kv_store_decoupled:idx",
                )?)
            } else {
                None
            },
            index_scales: if index_is_fp8 {
                Some(MxArray::from_handle(
                    out_is,
                    "nemochonk::dsa_kv_store_decoupled:idx_scales",
                )?)
            } else {
                None
            },
        });
    }

    // Host fallback off CUDA
    let kv_slots = kv_slot_mapping.to_int32()?;
    let k_f32 = k.astype(DType::Float32)?.to_float32_vec()?;
    let v_f32 = v.astype(DType::Float32)?.to_float32_vec()?;
    let kv_total_slots = (nb as usize) * (bs as usize);

    let (ic_out, is_out) = if let (Some(ki), Some(ism), Some(ic)) =
        (k_idx, idx_slot_mapping, index_cache)
    {
        let idx_slots = ism.to_int32()?;
        let mut ki_f32 = ki.astype(DType::Float32)?.to_float32_vec()?;
        let idx_total = idx_max_tokens as usize;
        if index_is_fp8 {
            let is_in = index_scales.ok_or_else(|| Error::from_reason("missing index_scales"))?;
            let mut ic_u8 = ic.to_uint8()?;
            let mut is_u8 = is_in.to_uint8()?;
            for (t, &slot_i) in idx_slots.iter().enumerate().take(t_dim) {
                if slot_i < 0 || (slot_i as usize) >= idx_total {
                    continue;
                }
                let slot = slot_i as usize;
                is_u8[slot] = fp8_quantize_128_row_host(
                    &ki_f32[t * 128..(t + 1) * 128],
                    &mut ic_u8[slot * 128..(slot + 1) * 128],
                );
            }
            (
                Some(MxArray::from_uint8(&ic_u8, &ic_shape)?),
                Some(MxArray::from_uint8(&is_u8, &is_shape)?),
            )
        } else {
            let mut ic_f32 = ic.astype(DType::Float32)?.to_float32_vec()?;
            for (t, &slot_i) in idx_slots.iter().enumerate().take(t_dim) {
                if slot_i < 0 || (slot_i as usize) >= idx_total {
                    continue;
                }
                let slot = slot_i as usize;
                let src = &mut ki_f32[t * 128..(t + 1) * 128];
                if fp8_round_idx {
                    fp8_roundtrip_128_host(src);
                }
                ic_f32[slot * 128..(slot + 1) * 128].copy_from_slice(src);
            }
            (
                Some(MxArray::from_float32(&ic_f32, &ic_shape)?.astype(DType::BFloat16)?),
                None,
            )
        }
    } else {
        (None, None)
    };

    if kv_fmt == 0 {
        let mut kc_f32 = key_cache.astype(DType::Float32)?.to_float32_vec()?;
        let mut vc_f32 = value_cache.astype(DType::Float32)?.to_float32_vec()?;
        for (t, &slot_i) in kv_slots.iter().enumerate().take(t_dim) {
            if slot_i < 0 || (slot_i as usize) >= kv_total_slots {
                continue;
            }
            let slot = slot_i as usize;
            kc_f32[slot * 256..(slot + 1) * 256].copy_from_slice(&k_f32[t * 256..(t + 1) * 256]);
            vc_f32[slot * 256..(slot + 1) * 256].copy_from_slice(&v_f32[t * 256..(t + 1) * 256]);
        }
        return Ok(DsaKvIndexStoreDecoupledOutputs {
            key_cache: MxArray::from_float32(&kc_f32, &[nb, 1, bs, 256])?
                .astype(DType::BFloat16)?,
            value_cache: MxArray::from_float32(&vc_f32, &[nb, 1, bs, 256])?
                .astype(DType::BFloat16)?,
            k_scales: None,
            v_scales: None,
            index_cache: ic_out,
            index_scales: is_out,
        });
    }

    if kv_fmt == 2 {
        let ks_in = k_scales.ok_or_else(|| Error::from_reason("missing k_scales"))?;
        let vs_in = v_scales.ok_or_else(|| Error::from_reason("missing v_scales"))?;
        let ks_shape = ks_in.shape()?.to_vec();
        let vs_shape = vs_in.shape()?.to_vec();
        let mut kc_u8 = key_cache.to_uint8()?;
        let mut vc_u8 = value_cache.to_uint8()?;
        let mut ks_u8 = ks_in.to_uint8()?;
        let mut vs_u8 = vs_in.to_uint8()?;
        for (t, &slot_i) in kv_slots.iter().enumerate().take(t_dim) {
            if slot_i < 0 || (slot_i as usize) >= kv_total_slots {
                continue;
            }
            let slot = slot_i as usize;
            ks_u8[slot * 2] = fp8_quantize_128_row_host(
                &k_f32[t * 256..t * 256 + 128],
                &mut kc_u8[slot * 256..slot * 256 + 128],
            );
            ks_u8[slot * 2 + 1] = fp8_quantize_128_row_host(
                &k_f32[t * 256 + 128..(t + 1) * 256],
                &mut kc_u8[slot * 256 + 128..(slot + 1) * 256],
            );
            vs_u8[slot * 2] = fp8_quantize_128_row_host(
                &v_f32[t * 256..t * 256 + 128],
                &mut vc_u8[slot * 256..slot * 256 + 128],
            );
            vs_u8[slot * 2 + 1] = fp8_quantize_128_row_host(
                &v_f32[t * 256 + 128..(t + 1) * 256],
                &mut vc_u8[slot * 256 + 128..(slot + 1) * 256],
            );
        }
        return Ok(DsaKvIndexStoreDecoupledOutputs {
            key_cache: MxArray::from_uint8(&kc_u8, &[nb, 1, bs, 256])?,
            value_cache: MxArray::from_uint8(&vc_u8, &[nb, 1, bs, 256])?,
            k_scales: Some(MxArray::from_uint8(&ks_u8, &ks_shape)?),
            v_scales: Some(MxArray::from_uint8(&vs_u8, &vs_shape)?),
            index_cache: ic_out,
            index_scales: is_out,
        });
    }

    let ks_in = k_scales.ok_or_else(|| Error::from_reason("missing k_scales"))?;
    let vs_in = v_scales.ok_or_else(|| Error::from_reason("missing v_scales"))?;
    let mut kc_i8 = key_cache.to_int8()?;
    let mut vc_i8 = value_cache.to_int8()?;
    let mut ks_f32 = ks_in.to_float32_vec()?;
    let mut vs_f32 = vs_in.to_float32_vec()?;
    let quant_row = |src: &[f32], dst: &mut [i8]| -> f32 {
        let mut amax = 0.0f32;
        for &val in src {
            amax = amax.max(val.abs());
        }
        if amax == 0.0 {
            dst.fill(0);
            return 0.0;
        }
        for (d, &val) in dst.iter_mut().zip(src.iter()) {
            *d = (val * 127.0 / amax).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
        amax / 127.0
    };
    for (t, &slot_i) in kv_slots.iter().enumerate().take(t_dim) {
        if slot_i < 0 || (slot_i as usize) >= kv_total_slots {
            continue;
        }
        let slot = slot_i as usize;
        ks_f32[slot] = quant_row(
            &k_f32[t * 256..(t + 1) * 256],
            &mut kc_i8[slot * 256..(slot + 1) * 256],
        );
        vs_f32[slot] = quant_row(
            &v_f32[t * 256..(t + 1) * 256],
            &mut vc_i8[slot * 256..(slot + 1) * 256],
        );
    }
    Ok(DsaKvIndexStoreDecoupledOutputs {
        key_cache: MxArray::from_int8(&kc_i8, &[nb, 1, bs, 256])?,
        value_cache: MxArray::from_int8(&vc_i8, &[nb, 1, bs, 256])?,
        k_scales: Some(MxArray::from_float32(&ks_f32, &[nb, 1, bs])?),
        v_scales: Some(MxArray::from_float32(&vs_f32, &[nb, 1, bs])?),
        index_cache: ic_out,
        index_scales: is_out,
    })
}

/// Test hook: invoke the shared validation + host fallback path for
/// [`dsa_kv_index_store`] directly on macOS Metal hosts.
#[cfg(feature = "test-hooks")]
#[allow(clippy::too_many_arguments)]
pub fn dsa_kv_index_store_host_fallback(
    k: &MxArray,
    v: &MxArray,
    k_idx: &MxArray,
    slot_mapping: &MxArray,
    key_cache: &MxArray,
    value_cache: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    index_cache: &MxArray,
    index_scales: Option<&MxArray>,
    fp8_round_idx: bool,
) -> Result<DsaKvIndexStoreOutputs> {
    let validated = validate_dsa_kv_index_store(
        k,
        v,
        k_idx,
        slot_mapping,
        key_cache,
        value_cache,
        k_scales,
        v_scales,
        index_cache,
        index_scales,
    )?;
    dsa_kv_index_store_fallback(
        k,
        v,
        k_idx,
        slot_mapping,
        key_cache,
        value_cache,
        k_scales,
        v_scales,
        index_cache,
        index_scales,
        validated,
        fp8_round_idx,
    )
}

#[inline]
fn e4m3_encode_host(f: f32) -> u8 {
    let fp8_max: u32 = 543 << 21;
    let denorm_mask: u32 = 141 << 23;
    let mut f_bits = f.to_bits();
    let sign = f_bits & 0x8000_0000;
    f_bits ^= sign;
    let mag: u8 = if f_bits >= fp8_max {
        if f_bits > 0x7F80_0000 { 0x7F } else { 0x7E }
    } else if f_bits < (121 << 23) {
        let shifted = (f32::from_bits(f_bits) + f32::from_bits(denorm_mask)).to_bits();
        shifted.wrapping_sub(denorm_mask) as u8
    } else {
        let mant_odd = (f_bits >> 20) & 1;
        let rebias = ((7i32 - 127) as u32) << 23;
        f_bits = f_bits
            .wrapping_add(rebias)
            .wrapping_add(0x7_FFFF)
            .wrapping_add(mant_odd);
        (f_bits >> 20) as u8
    };
    mag | ((sign >> 24) as u8)
}

#[inline]
fn e4m3_decode_host(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((bits >> 3) & 0x0F) as i32;
    let mant = (bits & 0x07) as f32;
    let mag = if exp == 0 {
        mant * (2.0f32).powi(-9)
    } else {
        (1.0 + mant / 8.0) * (2.0f32).powi(exp - 7)
    };
    sign * mag
}

#[inline]
fn ue8m0_ceil_host(r: f32) -> f32 {
    if r.is_nan() || r <= 0.0 {
        return 0.0;
    }
    let min_scale = f32::from_bits(0x0040_0000);
    let min_norm = f32::from_bits(0x0080_0000);
    let max_scale = f32::from_bits(0x7F00_0000);
    if r <= min_scale {
        return min_scale;
    }
    if r <= min_norm {
        return min_norm;
    }
    if r >= max_scale {
        return max_scale;
    }
    let bits = r.to_bits();
    let exp_bits = if (bits & 0x007F_FFFF) != 0 {
        (bits & 0x7F80_0000) + 0x0080_0000
    } else {
        bits & 0x7F80_0000
    };
    f32::from_bits(exp_bits)
}

fn fp8_quantize_128_row_host(src: &[f32], dst_q: &mut [u8]) -> u8 {
    debug_assert_eq!(src.len(), 128);
    debug_assert_eq!(dst_q.len(), 128);
    let mut amax = 0.0f32;
    for &v in src {
        amax = amax.max(v.abs());
    }
    if amax <= 0.0 || amax.is_nan() {
        dst_q.fill(0);
        return 0u8;
    }
    let scale = ue8m0_ceil_host(amax / 448.0);
    let min_scale = f32::from_bits(0x0040_0000);
    let sb = if scale <= min_scale {
        0u8
    } else {
        ((scale.to_bits() >> 23) & 0xFF).min(254) as u8
    };
    let inv_s = 1.0 / scale;
    for (d, &v) in dst_q.iter_mut().zip(src.iter()) {
        let c = if v.is_nan() {
            0.0
        } else {
            (v * inv_s).clamp(-448.0, 448.0)
        };
        *d = e4m3_encode_host(c);
    }
    sb
}

fn fp8_roundtrip_128_host(row: &mut [f32]) {
    let mut amax = 0.0f32;
    for &v in row.iter() {
        amax = amax.max(v.abs());
    }
    if amax.is_nan() || amax <= 0.0 {
        row.fill(0.0);
        return;
    }
    let scale = ue8m0_ceil_host(amax / 448.0);
    let inv_s = 1.0 / scale;
    for v in row.iter_mut() {
        let code = e4m3_encode_host((*v * inv_s).clamp(-448.0, 448.0));
        *v = e4m3_decode_host(code) * scale;
    }
}

#[allow(clippy::too_many_arguments)]
fn dsa_kv_index_store_fallback(
    k: &MxArray,
    v: &MxArray,
    k_idx: &MxArray,
    slot_mapping: &MxArray,
    key_cache: &MxArray,
    value_cache: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    index_cache: &MxArray,
    index_scales: Option<&MxArray>,
    validated: ValidatedDsaStore,
    fp8_round_idx: bool,
) -> Result<DsaKvIndexStoreOutputs> {
    let ValidatedDsaStore {
        t_dim,
        nb,
        bs,
        total_slots,
        kv_fmt,
        index_is_fp8,
        index_scale_shape,
    } = validated;
    let slots = slot_mapping.to_int32()?;
    let k_f32 = k.astype(DType::Float32)?.to_float32_vec()?;
    let v_f32 = v.astype(DType::Float32)?.to_float32_vec()?;
    let mut ki_f32 = k_idx.astype(DType::Float32)?.to_float32_vec()?;

    if slots.len() != t_dim
        || k_f32.len() != t_dim * 256
        || v_f32.len() != t_dim * 256
        || ki_f32.len() != t_dim * 128
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_kv_index_store: materialized buffer length mismatch",
        ));
    }

    let (ic_out, is_out) = if index_is_fp8 {
        let is_in = index_scales.ok_or_else(|| Error::from_reason("missing index_scales"))?;
        let mut ic_u8 = index_cache.to_uint8()?;
        let mut is_u8 = is_in.to_uint8()?;
        if ic_u8.len() != total_slots * 128 || is_u8.len() != total_slots {
            return Err(Error::from_reason(
                "nemochonk::dsa_kv_index_store: materialized FP8 index buffer length mismatch",
            ));
        }
        for (t, &slot_i) in slots.iter().enumerate() {
            if slot_i < 0 || (slot_i as usize) >= total_slots {
                continue;
            }
            let slot = slot_i as usize;
            let sb = fp8_quantize_128_row_host(
                &ki_f32[t * 128..(t + 1) * 128],
                &mut ic_u8[slot * 128..(slot + 1) * 128],
            );
            is_u8[slot] = sb;
        }
        (
            MxArray::from_uint8(&ic_u8, &[nb, bs, 128])?,
            Some(MxArray::from_uint8(&is_u8, &index_scale_shape)?),
        )
    } else {
        let mut ic_f32 = index_cache.astype(DType::Float32)?.to_float32_vec()?;
        if ic_f32.len() != total_slots * 128 {
            return Err(Error::from_reason(
                "nemochonk::dsa_kv_index_store: materialized BF16 index buffer length mismatch",
            ));
        }
        for (t, &slot_i) in slots.iter().enumerate() {
            if slot_i < 0 || (slot_i as usize) >= total_slots {
                continue;
            }
            let slot = slot_i as usize;
            let idx_src = &mut ki_f32[t * 128..(t + 1) * 128];
            if fp8_round_idx {
                fp8_roundtrip_128_host(idx_src);
            }
            ic_f32[slot * 128..(slot + 1) * 128].copy_from_slice(idx_src);
        }
        (
            MxArray::from_float32(&ic_f32, &[nb, bs, 128])?.astype(DType::BFloat16)?,
            None,
        )
    };

    if kv_fmt == 0 {
        let mut kc_f32 = key_cache.astype(DType::Float32)?.to_float32_vec()?;
        let mut vc_f32 = value_cache.astype(DType::Float32)?.to_float32_vec()?;
        if kc_f32.len() != total_slots * 256 || vc_f32.len() != total_slots * 256 {
            return Err(Error::from_reason(
                "nemochonk::dsa_kv_index_store: materialized BF16 cache length mismatch",
            ));
        }
        for (t, &slot_i) in slots.iter().enumerate() {
            if slot_i < 0 || (slot_i as usize) >= total_slots {
                continue;
            }
            let slot = slot_i as usize;
            kc_f32[slot * 256..(slot + 1) * 256].copy_from_slice(&k_f32[t * 256..(t + 1) * 256]);
            vc_f32[slot * 256..(slot + 1) * 256].copy_from_slice(&v_f32[t * 256..(t + 1) * 256]);
        }
        return Ok(DsaKvIndexStoreOutputs {
            key_cache: MxArray::from_float32(&kc_f32, &[nb, 1, bs, 256])?
                .astype(DType::BFloat16)?,
            value_cache: MxArray::from_float32(&vc_f32, &[nb, 1, bs, 256])?
                .astype(DType::BFloat16)?,
            k_scales: None,
            v_scales: None,
            index_cache: ic_out,
            index_scales: is_out,
        });
    }

    if kv_fmt == 2 {
        let ks_in = k_scales.ok_or_else(|| Error::from_reason("missing k_scales"))?;
        let vs_in = v_scales.ok_or_else(|| Error::from_reason("missing v_scales"))?;
        let mut kc_u8 = key_cache.to_uint8()?;
        let mut vc_u8 = value_cache.to_uint8()?;
        let mut ks_u8 = ks_in.to_uint8()?;
        let mut vs_u8 = vs_in.to_uint8()?;
        if kc_u8.len() != total_slots * 256
            || vc_u8.len() != total_slots * 256
            || ks_u8.len() != total_slots * 2
            || vs_u8.len() != total_slots * 2
        {
            return Err(Error::from_reason(
                "nemochonk::dsa_kv_index_store: materialized FP8 cache/scale length mismatch",
            ));
        }
        for (t, &slot_i) in slots.iter().enumerate() {
            if slot_i < 0 || (slot_i as usize) >= total_slots {
                continue;
            }
            let slot = slot_i as usize;
            ks_u8[slot * 2] = fp8_quantize_128_row_host(
                &k_f32[t * 256..t * 256 + 128],
                &mut kc_u8[slot * 256..slot * 256 + 128],
            );
            ks_u8[slot * 2 + 1] = fp8_quantize_128_row_host(
                &k_f32[t * 256 + 128..(t + 1) * 256],
                &mut kc_u8[slot * 256 + 128..(slot + 1) * 256],
            );
            vs_u8[slot * 2] = fp8_quantize_128_row_host(
                &v_f32[t * 256..t * 256 + 128],
                &mut vc_u8[slot * 256..slot * 256 + 128],
            );
            vs_u8[slot * 2 + 1] = fp8_quantize_128_row_host(
                &v_f32[t * 256 + 128..(t + 1) * 256],
                &mut vc_u8[slot * 256 + 128..(slot + 1) * 256],
            );
        }
        return Ok(DsaKvIndexStoreOutputs {
            key_cache: MxArray::from_uint8(&kc_u8, &[nb, 1, bs, 256])?,
            value_cache: MxArray::from_uint8(&vc_u8, &[nb, 1, bs, 256])?,
            k_scales: Some(MxArray::from_uint8(&ks_u8, &[nb, 1, bs, 2])?),
            v_scales: Some(MxArray::from_uint8(&vs_u8, &[nb, 1, bs, 2])?),
            index_cache: ic_out,
            index_scales: is_out,
        });
    }

    let ks_in = k_scales.ok_or_else(|| Error::from_reason("missing k_scales"))?;
    let vs_in = v_scales.ok_or_else(|| Error::from_reason("missing v_scales"))?;
    let mut kc_i8 = key_cache.to_int8()?;
    let mut vc_i8 = value_cache.to_int8()?;
    let mut ks_f32 = ks_in.to_float32_vec()?;
    let mut vs_f32 = vs_in.to_float32_vec()?;
    if kc_i8.len() != total_slots * 256
        || vc_i8.len() != total_slots * 256
        || ks_f32.len() != total_slots
        || vs_f32.len() != total_slots
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_kv_index_store: materialized INT8 cache/scale length mismatch",
        ));
    }

    let quant_row = |src: &[f32], dst: &mut [i8]| -> f32 {
        let mut amax = 0.0f32;
        for &val in src {
            amax = amax.max(val.abs());
        }
        if amax == 0.0 {
            dst.fill(0);
            return 0.0;
        }
        for (d, &val) in dst.iter_mut().zip(src.iter()) {
            let q = (val * 127.0 / amax).round_ties_even().clamp(-127.0, 127.0) as i8;
            *d = q;
        }
        amax / 127.0
    };

    for (t, &slot_i) in slots.iter().enumerate() {
        if slot_i < 0 || (slot_i as usize) >= total_slots {
            continue;
        }
        let slot = slot_i as usize;
        ks_f32[slot] = quant_row(
            &k_f32[t * 256..(t + 1) * 256],
            &mut kc_i8[slot * 256..(slot + 1) * 256],
        );
        vs_f32[slot] = quant_row(
            &v_f32[t * 256..(t + 1) * 256],
            &mut vc_i8[slot * 256..(slot + 1) * 256],
        );
    }

    Ok(DsaKvIndexStoreOutputs {
        key_cache: MxArray::from_int8(&kc_i8, &[nb, 1, bs, 256])?,
        value_cache: MxArray::from_int8(&vc_i8, &[nb, 1, bs, 256])?,
        k_scales: Some(MxArray::from_float32(&ks_f32, &[nb, 1, bs])?),
        v_scales: Some(MxArray::from_float32(&vs_f32, &[nb, 1, bs])?),
        index_cache: ic_out,
        index_scales: is_out,
    })
}

/// Fused DSA paged Lightning Indexer score + GPU 11-bit radix top-k selection.
/// Returns `topk_indices [Q, topk]` Int32 (sorted ascending, `-1` padded if `q_pos + 1 < topk`).
#[allow(clippy::too_many_arguments)]
pub fn dsa_indexer_topk(
    q_idx: &MxArray,
    weights: &MxArray,
    index_cache: &MxArray,
    index_scales: Option<&MxArray>,
    block_tables: &MxArray,
    q_seq_ids: &MxArray,
    q_positions: &MxArray,
    topk: u32,
    scale: f32,
    fp8_round_q: bool,
    max_seq_len_hint: Option<u32>,
) -> Result<MxArray> {
    dsa_indexer_topk_with_overlay(
        q_idx,
        weights,
        index_cache,
        index_scales,
        None,
        None,
        block_tables,
        q_seq_ids,
        q_positions,
        topk,
        scale,
        fp8_round_q,
        max_seq_len_hint,
    )
}

/// Fused DSA Lightning Indexer score + GPU 11-bit radix top-k selection with optional
/// flat speculative overlay index keys (`[ov_len, 128]` BF16 or FP8 E4M3FN UInt8 + UE8M0 scales).
///
/// When `overlay_index_keys` is `Some`, `index_cache` must be flat single-page
/// `[1, base_len, 128]` and `block_tables` must be `[1, 1]` Int32; logical keys
/// `0..base_len` read `index_cache[0, k, :]` and logical keys `base_len..base_len+ov_len`
/// read `overlay_index_keys[k - base_len, :]`.
/// Returns `topk_indices [Q, topk]` Int32 (sorted ascending, `-1` padded if `q_pos + 1 < topk`).
#[allow(clippy::too_many_arguments)]
pub fn dsa_indexer_topk_with_overlay(
    q_idx: &MxArray,
    weights: &MxArray,
    index_cache: &MxArray,
    index_scales: Option<&MxArray>,
    overlay_index_keys: Option<&MxArray>,
    overlay_index_scales: Option<&MxArray>,
    block_tables: &MxArray,
    q_seq_ids: &MxArray,
    q_positions: &MxArray,
    topk: u32,
    scale: f32,
    fp8_round_q: bool,
    max_seq_len_hint: Option<u32>,
) -> Result<MxArray> {
    if topk == 0 || !scale.is_finite() {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_topk: topk must be >= 1 and scale must be finite",
        ));
    }
    if q_idx.ndim()? != 3 {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_topk: q_idx must be 3D [Q, H_idx, 128]",
        ));
    }
    let q_count = q_idx.shape_at(0)?;
    let h_idx = q_idx.shape_at(1)?;
    if q_count < 1 || h_idx < 1 || q_idx.shape_at(2)? != 128 {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_topk: q_idx must have shape [Q >= 1, H_idx >= 1, 128]",
        ));
    }
    if weights.ndim()? != 2 || weights.shape_at(0)? != q_count || weights.shape_at(1)? != h_idx {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_topk: weights must be 2D [Q, H_idx]",
        ));
    }
    if index_cache.ndim()? != 3
        || index_cache.shape_at(0)? < 1
        || index_cache.shape_at(1)? < 1
        || index_cache.shape_at(2)? != 128
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_topk: index_cache must be 3D [num_pages >= 1, block_size >= 1, 128]",
        ));
    }
    let ic_nb = index_cache.shape_at(0)?;
    let ic_bs = index_cache.shape_at(1)?;
    let index_is_fp8 = index_cache.dtype()? == DType::Uint8;
    if index_is_fp8 {
        let is = index_scales.ok_or_else(|| {
            Error::from_reason(
                "nemochonk::dsa_indexer_topk: FP8 Uint8 index_cache requires index_scales",
            )
        })?;
        if is.dtype()? != DType::Uint8 {
            return Err(Error::from_reason(
                "nemochonk::dsa_indexer_topk: FP8 index_scales must be Uint8",
            ));
        }
        let ok = match is.ndim()? {
            2 => is.shape_at(0)? == ic_nb && is.shape_at(1)? == ic_bs,
            3 => is.shape_at(0)? == ic_nb && is.shape_at(1)? == ic_bs && is.shape_at(2)? == 1,
            _ => false,
        };
        if !ok {
            return Err(Error::from_reason(
                "nemochonk::dsa_indexer_topk: FP8 index_scales must have shape [num_pages, block_size] or [num_pages, block_size, 1]",
            ));
        }
    } else if index_scales.is_some() {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_topk: non-FP8 index_cache must not pass index_scales",
        ));
    }
    if block_tables.ndim()? != 2
        || block_tables.dtype()? != DType::Int32
        || block_tables.shape_at(0)? < 1
        || block_tables.shape_at(1)? < 1
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_topk: block_tables must be 2D Int32 [num_seqs >= 1, max_blocks >= 1]",
        ));
    }
    if let Some(ov) = overlay_index_keys {
        if ic_nb != 1 || block_tables.shape_at(0)? != 1 || block_tables.shape_at(1)? != 1 {
            return Err(Error::from_reason(
                "nemochonk::dsa_indexer_topk_with_overlay: overlay mode requires index_cache [1, base_len, 128] and block_tables [1, 1]",
            ));
        }
        if ov.ndim()? != 2 || ov.shape_at(0)? < 1 || ov.shape_at(1)? != 128 {
            return Err(Error::from_reason(
                "nemochonk::dsa_indexer_topk_with_overlay: overlay_index_keys must be 2D [ov_len >= 1, 128]",
            ));
        }
        let ov_len = ov.shape_at(0)?;
        if index_is_fp8 {
            if ov.dtype()? != DType::Uint8 {
                return Err(Error::from_reason(
                    "nemochonk::dsa_indexer_topk_with_overlay: FP8 overlay_index_keys must be Uint8",
                ));
            }
            let ovs = overlay_index_scales.ok_or_else(|| {
                Error::from_reason(
                    "nemochonk::dsa_indexer_topk_with_overlay: FP8 overlay_index_keys requires overlay_index_scales",
                )
            })?;
            if ovs.dtype()? != DType::Uint8 {
                return Err(Error::from_reason(
                    "nemochonk::dsa_indexer_topk_with_overlay: FP8 overlay_index_scales must be Uint8",
                ));
            }
            let ok = match ovs.ndim()? {
                1 => ovs.shape_at(0)? == ov_len,
                2 => ovs.shape_at(0)? == ov_len && ovs.shape_at(1)? == 1,
                _ => false,
            };
            if !ok {
                return Err(Error::from_reason(
                    "nemochonk::dsa_indexer_topk_with_overlay: FP8 overlay_index_scales must have shape [ov_len] or [ov_len, 1]",
                ));
            }
        } else {
            if ov.dtype()? == DType::Uint8 {
                return Err(Error::from_reason(
                    "nemochonk::dsa_indexer_topk_with_overlay: non-FP8 index_cache cannot pair with Uint8 overlay_index_keys",
                ));
            }
            if overlay_index_scales.is_some() {
                return Err(Error::from_reason(
                    "nemochonk::dsa_indexer_topk_with_overlay: non-FP8 overlay_index_keys must not pass overlay_index_scales",
                ));
            }
        }
    } else if overlay_index_scales.is_some() {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_topk_with_overlay: overlay_index_scales provided without overlay_index_keys",
        ));
    }
    if q_seq_ids.ndim()? != 1
        || q_seq_ids.dtype()? != DType::Int32
        || q_seq_ids.shape_at(0)? != q_count
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_topk: q_seq_ids must be 1D Int32 [Q]",
        ));
    }
    if q_positions.ndim()? != 1
        || q_positions.dtype()? != DType::Int32
        || q_positions.shape_at(0)? != q_count
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_topk: q_positions must be 1D Int32 [Q]",
        ));
    }
    if native_gpu_active() && (!index_is_fp8 || cuda_kernels_available()) {
        let is_ptr = index_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
        let ov_ptr = overlay_index_keys.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
        let ovs_ptr = overlay_index_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
        let raw = unsafe {
            sys::mlx_nemochonk_dsa_indexer_topk_overlay(
                q_idx.as_raw_ptr(),
                weights.as_raw_ptr(),
                index_cache.as_raw_ptr(),
                is_ptr,
                ov_ptr,
                ovs_ptr,
                block_tables.as_raw_ptr(),
                q_seq_ids.as_raw_ptr(),
                q_positions.as_raw_ptr(),
                topk,
                scale,
                fp8_round_q,
                max_seq_len_hint.unwrap_or(0),
            )
        };
        if !raw.is_null() {
            return MxArray::from_handle(raw, "nemochonk::dsa_indexer_topk");
        }
    }
    dsa_indexer_topk_fallback(
        q_idx,
        weights,
        index_cache,
        index_scales,
        overlay_index_keys,
        overlay_index_scales,
        block_tables,
        q_seq_ids,
        q_positions,
        topk,
        scale,
        fp8_round_q,
        max_seq_len_hint,
    )
}

#[allow(clippy::too_many_arguments)]
fn dsa_indexer_topk_fallback(
    q_idx: &MxArray,
    weights: &MxArray,
    index_cache: &MxArray,
    index_scales: Option<&MxArray>,
    overlay_index_keys: Option<&MxArray>,
    overlay_index_scales: Option<&MxArray>,
    block_tables: &MxArray,
    q_seq_ids: &MxArray,
    q_positions: &MxArray,
    topk: u32,
    scale: f32,
    fp8_round_q: bool,
    max_seq_len_hint: Option<u32>,
) -> Result<MxArray> {
    let q_count = q_idx.shape_at(0)? as usize;
    let h_idx = q_idx.shape_at(1)? as usize;
    let nb = index_cache.shape_at(0)? as usize;
    let bs = index_cache.shape_at(1)? as usize;
    let num_seqs = block_tables.shape_at(0)? as usize;
    let max_blocks = block_tables.shape_at(1)? as usize;
    let topk_u = topk as usize;
    let index_is_fp8 = index_cache.dtype()? == DType::Uint8;

    let dequant_fp8_rows = |q_arr: &MxArray, s_arr: &MxArray, rows: usize| -> Result<Vec<f32>> {
        let q_u8 = q_arr.to_uint8()?;
        let s_u8 = s_arr.to_uint8()?;
        if q_u8.len() != rows * 128 || s_u8.len() != rows {
            return Err(Error::from_reason(
                "nemochonk::dsa_indexer_topk: FP8 index/scale buffer length mismatch",
            ));
        }
        let mut out = vec![0.0f32; rows * 128];
        for (r, &sb) in s_u8.iter().enumerate().take(rows) {
            let sc = e8m0_decode_host(sb);
            let base = r * 128;
            for d in 0..128 {
                out[base + d] = e4m3_decode_host(q_u8[base + d]) * sc;
            }
        }
        Ok(out)
    };

    let (ov_f32, ov_len) = match overlay_index_keys {
        Some(ov) => {
            let len = ov.shape_at(0)? as usize;
            let vals = if index_is_fp8 {
                let ovs = overlay_index_scales
                    .ok_or_else(|| Error::from_reason("missing overlay_index_scales"))?;
                dequant_fp8_rows(ov, ovs, len)?
            } else {
                ov.astype(DType::Float32)?.to_float32_vec()?
            };
            (Some(vals), len)
        }
        None => (None, 0usize),
    };
    let cap_keys = if ov_len > 0 {
        bs.saturating_add(ov_len)
    } else {
        max_blocks.saturating_mul(bs)
    };
    let max_keys = match max_seq_len_hint {
        Some(h) if h > 0 => cap_keys.min(h as usize),
        _ => cap_keys,
    };

    let mut q_f32 = q_idx.astype(DType::Float32)?.to_float32_vec()?;
    let w_f32 = weights.astype(DType::Float32)?.to_float32_vec()?;
    let ic_f32 = if index_is_fp8 {
        let is = index_scales.ok_or_else(|| Error::from_reason("missing index_scales"))?;
        dequant_fp8_rows(index_cache, is, nb * bs)?
    } else {
        index_cache.astype(DType::Float32)?.to_float32_vec()?
    };
    let bt = block_tables.to_int32()?;
    let sids = q_seq_ids.to_int32()?;
    let qpos = q_positions.to_int32()?;

    let mut out = vec![-1i32; q_count * topk_u];
    for q in 0..q_count {
        let pos = qpos[q];
        if pos < 0 {
            continue;
        }
        let num_keys = (pos as usize).saturating_add(1).min(max_keys);
        if num_keys <= topk_u {
            for i in 0..num_keys {
                out[q * topk_u + i] = i as i32;
            }
            continue;
        }
        let seq_id = sids[q];
        if seq_id < 0 || (seq_id as usize) >= num_seqs {
            continue;
        }
        let seq_u = seq_id as usize;
        if fp8_round_q {
            for h in 0..h_idx {
                let off = (q * h_idx + h) * 128;
                fp8_roundtrip_128_host(&mut q_f32[off..off + 128]);
            }
        }
        let mut scored: Vec<(f32, usize)> = Vec::with_capacity(num_keys);
        for s in 0..num_keys {
            let k_slice: &[f32] = if let Some(ref ov_v) = ov_f32 {
                if s < bs {
                    &ic_f32[s * 128..(s + 1) * 128]
                } else if s - bs < ov_len {
                    let oi = s - bs;
                    &ov_v[oi * 128..(oi + 1) * 128]
                } else {
                    scored.push((0.0, s));
                    continue;
                }
            } else {
                let page_idx = s / bs;
                if page_idx >= max_blocks {
                    scored.push((0.0, s));
                    continue;
                }
                let page_off = s % bs;
                let phys = bt[seq_u * max_blocks + page_idx];
                if phys < 0 || (phys as usize) >= nb {
                    scored.push((0.0, s));
                    continue;
                }
                let k_off = ((phys as usize) * bs + page_off) * 128;
                &ic_f32[k_off..k_off + 128]
            };
            let mut total = 0.0f32;
            for h in 0..h_idx {
                let q_off = (q * h_idx + h) * 128;
                let mut dot = 0.0f32;
                for d in 0..128 {
                    dot += q_f32[q_off + d] * k_slice[d];
                }
                if dot > 0.0 {
                    total += (w_f32[q * h_idx + h] * scale) * dot;
                }
            }
            scored.push((total, s));
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut chosen: Vec<usize> = scored.into_iter().take(topk_u).map(|(_, s)| s).collect();
        chosen.sort_unstable();
        for (i, s) in chosen.into_iter().enumerate() {
            out[q * topk_u + i] = s as i32;
        }
    }
    MxArray::from_int32(&out, &[q_count as i64, topk_u as i64])
}

/// Fused DSA linear-index Lightning Indexer score + GPU 11-bit radix top-k for SSD-KV:
/// reads linear `index_cache [max_tokens, 128]` (or `[1, max_tokens, 128]`) directly with zero
/// `block_tables` indirection. Returns `[Q, topk]` Int32 (strictly ascending, `-1` padded).
#[allow(clippy::too_many_arguments)]
pub fn dsa_indexer_topk_linear_cuda(
    q_idx: &MxArray,
    weights: &MxArray,
    index_cache: &MxArray,
    index_scales: Option<&MxArray>,
    q_positions: &MxArray,
    topk: u32,
    scale: f32,
    fp8_round_q: bool,
    max_seq_len_hint: Option<u32>,
) -> Result<MxArray> {
    if topk == 0 || !scale.is_finite() {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_topk_linear_cuda: topk must be >= 1 and scale must be finite",
        ));
    }
    if q_idx.ndim()? != 3 {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_topk_linear_cuda: q_idx must be 3D [Q, H_idx, 128]",
        ));
    }
    let q_count = q_idx.shape_at(0)?;
    let h_idx = q_idx.shape_at(1)?;
    if q_count < 1 || h_idx < 1 || q_idx.shape_at(2)? != 128 {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_topk_linear_cuda: q_idx must have shape [Q >= 1, H_idx >= 1, 128]",
        ));
    }
    if weights.ndim()? != 2 || weights.shape_at(0)? != q_count || weights.shape_at(1)? != h_idx {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_topk_linear_cuda: weights must be 2D [Q, H_idx]",
        ));
    }
    let ic_shape = index_cache.shape()?.to_vec();
    let max_tokens = match ic_shape.as_slice() {
        [mt, 128] if *mt >= 1 => *mt,
        [1, mt, 128] if *mt >= 1 => *mt,
        _ => {
            return Err(Error::from_reason(
                "nemochonk::dsa_indexer_topk_linear_cuda: index_cache must be [max_tokens, 128] or [1, max_tokens, 128]",
            ));
        }
    };
    let index_is_fp8 = index_cache.dtype()? == DType::Uint8;
    if index_is_fp8 {
        let is = index_scales.ok_or_else(|| {
            Error::from_reason(
                "nemochonk::dsa_indexer_topk_linear_cuda: FP8 Uint8 index_cache requires index_scales",
            )
        })?;
        if is.dtype()? != DType::Uint8 {
            return Err(Error::from_reason(
                "nemochonk::dsa_indexer_topk_linear_cuda: FP8 index_scales must be Uint8",
            ));
        }
        let is_shape = is.shape()?.to_vec();
        let ok = matches!(is_shape.as_slice(), [mt] if *mt == max_tokens)
            || matches!(is_shape.as_slice(), [mt, 1] if *mt == max_tokens)
            || matches!(is_shape.as_slice(), [1, mt] if *mt == max_tokens)
            || matches!(is_shape.as_slice(), [1, mt, 1] if *mt == max_tokens);
        if !ok {
            return Err(Error::from_reason(
                "nemochonk::dsa_indexer_topk_linear_cuda: FP8 index_scales shape mismatch",
            ));
        }
    } else if index_scales.is_some() {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_topk_linear_cuda: non-FP8 index_cache must not pass index_scales",
        ));
    }
    if q_positions.ndim()? != 1
        || q_positions.dtype()? != DType::Int32
        || q_positions.shape_at(0)? != q_count
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_topk_linear_cuda: q_positions must be 1D Int32 [Q]",
        ));
    }

    if cuda_kernels_available() {
        let is_ptr = index_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
        let raw = unsafe {
            sys::mlx_nemochonk_dsa_indexer_topk_linear_cuda(
                q_idx.as_raw_ptr(),
                weights.as_raw_ptr(),
                index_cache.as_raw_ptr(),
                is_ptr,
                q_positions.as_raw_ptr(),
                topk,
                scale,
                fp8_round_q,
                max_seq_len_hint.unwrap_or(0),
            )
        };
        if !raw.is_null() {
            return MxArray::from_handle(raw, "nemochonk::dsa_indexer_topk_linear_cuda");
        }
    }

    // Host fallback off CUDA
    let q_u = q_count as usize;
    let h_u = h_idx as usize;
    let cap_keys = max_tokens as usize;
    let max_keys = match max_seq_len_hint {
        Some(h) if h > 0 => cap_keys.min(h as usize),
        _ => cap_keys,
    };
    let topk_u = topk as usize;

    let mut q_f32 = q_idx.astype(DType::Float32)?.to_float32_vec()?;
    let w_f32 = weights.astype(DType::Float32)?.to_float32_vec()?;
    let ic_f32 = if index_is_fp8 {
        let is = index_scales.ok_or_else(|| Error::from_reason("missing index_scales"))?;
        let q_u8 = index_cache.to_uint8()?;
        let s_u8 = is.to_uint8()?;
        let mut out = vec![0.0f32; cap_keys * 128];
        for (r, &sb) in s_u8.iter().enumerate().take(cap_keys) {
            let sc = e8m0_decode_host(sb);
            let base = r * 128;
            for d in 0..128 {
                out[base + d] = e4m3_decode_host(q_u8[base + d]) * sc;
            }
        }
        out
    } else {
        index_cache.astype(DType::Float32)?.to_float32_vec()?
    };
    let qpos = q_positions.to_int32()?;
    let mut out = vec![-1i32; q_u * topk_u];
    for q in 0..q_u {
        let pos = qpos[q];
        if pos < 0 {
            continue;
        }
        let num_keys = (pos as usize).saturating_add(1).min(max_keys);
        if num_keys <= topk_u {
            for i in 0..num_keys {
                out[q * topk_u + i] = i as i32;
            }
            continue;
        }
        if fp8_round_q {
            for h in 0..h_u {
                let off = (q * h_u + h) * 128;
                fp8_roundtrip_128_host(&mut q_f32[off..off + 128]);
            }
        }
        let mut scored: Vec<(f32, usize)> = Vec::with_capacity(num_keys);
        for s in 0..num_keys {
            let k_slice = &ic_f32[s * 128..(s + 1) * 128];
            let mut total = 0.0f32;
            for h in 0..h_u {
                let q_off = (q * h_u + h) * 128;
                let mut dot = 0.0f32;
                for d in 0..128 {
                    dot += q_f32[q_off + d] * k_slice[d];
                }
                if dot > 0.0 {
                    total += (w_f32[q * h_u + h] * scale) * dot;
                }
            }
            scored.push((total, s));
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut chosen: Vec<usize> = scored.into_iter().take(topk_u).map(|(_, s)| s).collect();
        chosen.sort_unstable();
        for (i, s) in chosen.into_iter().enumerate() {
            out[q * topk_u + i] = s as i32;
        }
    }
    MxArray::from_int32(&out, &[q_count, topk_u as i64])
}

/// Outputs of [`dsa_indexer_dual_topk_linear_cuda`].
pub struct DsaDualTopkOutputs {
    /// Unbiased resident-only top-K token indices `[Q, topk]` Int32 (ascending, `-1` padded).
    pub sel_res: MxArray,
    /// All-tokens top-K token indices `[Q, topk]` Int32 (ascending, `-1` padded, with optional
    /// MFlashKV residency bonus applied to resident tokens).
    pub sel_next: MxArray,
}

/// Fused DSA linear-index single-score dual-output 11-bit radix top-k for SSD-KV ReadWave decode:
/// computes token scores ONCE and emits `(sel_res, sel_next)` in `[Q, topk]` Int32.
#[allow(clippy::too_many_arguments)]
pub fn dsa_indexer_dual_topk_linear_cuda(
    q_idx: &MxArray,
    weights: &MxArray,
    index_cache: &MxArray,
    index_scales: Option<&MxArray>,
    q_positions: &MxArray,
    res_bits: &MxArray,
    block_size: u32,
    max_keys: u32,
    topk: u32,
    scale: f32,
    fp8_round_q: bool,
    residency_bonus: f32,
) -> Result<DsaDualTopkOutputs> {
    if block_size == 0 || !block_size.is_power_of_two() {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_dual_topk_linear_cuda: block_size must be a positive power of 2",
        ));
    }
    if max_keys == 0
        || topk == 0
        || !scale.is_finite()
        || !residency_bonus.is_finite()
        || residency_bonus < 0.0
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_dual_topk_linear_cuda: invalid max_keys, topk, scale, or residency_bonus",
        ));
    }
    if q_idx.ndim()? != 3 {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_dual_topk_linear_cuda: q_idx must be 3D [Q, H_idx, 128]",
        ));
    }
    let q_count = q_idx.shape_at(0)?;
    let h_idx = q_idx.shape_at(1)?;
    if q_count < 1 || h_idx < 1 || q_idx.shape_at(2)? != 128 {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_dual_topk_linear_cuda: q_idx must have shape [Q >= 1, H_idx >= 1, 128]",
        ));
    }
    if weights.ndim()? != 2 || weights.shape_at(0)? != q_count || weights.shape_at(1)? != h_idx {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_dual_topk_linear_cuda: weights must be 2D [Q, H_idx]",
        ));
    }
    let ic_shape = index_cache.shape()?.to_vec();
    let max_tokens = match ic_shape.as_slice() {
        [mt, 128] if *mt >= 1 => *mt,
        [1, mt, 128] if *mt >= 1 => *mt,
        _ => {
            return Err(Error::from_reason(
                "nemochonk::dsa_indexer_dual_topk_linear_cuda: index_cache must be [max_tokens, 128] or [1, max_tokens, 128]",
            ));
        }
    };
    let index_is_fp8 = index_cache.dtype()? == DType::Uint8;
    if index_is_fp8 {
        let is = index_scales.ok_or_else(|| {
            Error::from_reason(
                "nemochonk::dsa_indexer_dual_topk_linear_cuda: FP8 Uint8 index_cache requires index_scales",
            )
        })?;
        if is.dtype()? != DType::Uint8 {
            return Err(Error::from_reason(
                "nemochonk::dsa_indexer_dual_topk_linear_cuda: FP8 index_scales must be Uint8",
            ));
        }
        let is_shape = is.shape()?.to_vec();
        let ok = matches!(is_shape.as_slice(), [mt] if *mt == max_tokens)
            || matches!(is_shape.as_slice(), [mt, 1] if *mt == max_tokens)
            || matches!(is_shape.as_slice(), [1, mt] if *mt == max_tokens)
            || matches!(is_shape.as_slice(), [1, mt, 1] if *mt == max_tokens);
        if !ok {
            return Err(Error::from_reason(
                "nemochonk::dsa_indexer_dual_topk_linear_cuda: FP8 index_scales shape mismatch",
            ));
        }
    } else if index_scales.is_some() {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_dual_topk_linear_cuda: non-FP8 index_cache must not pass index_scales",
        ));
    }
    if q_positions.ndim()? != 1
        || q_positions.dtype()? != DType::Int32
        || q_positions.shape_at(0)? != q_count
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_dual_topk_linear_cuda: q_positions must be 1D Int32 [Q]",
        ));
    }
    if res_bits.ndim()? != 1
        || !matches!(res_bits.dtype()?, DType::Uint32 | DType::Int32)
        || res_bits.shape_at(0)? < 1
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_indexer_dual_topk_linear_cuda: res_bits must be 1D Uint32/Int32 [res_words >= 1]",
        ));
    }

    if cuda_kernels_available() {
        let is_ptr = index_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
        let mut out_res = std::ptr::null_mut();
        let mut out_next = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_nemochonk_dsa_indexer_dual_topk_linear_cuda(
                q_idx.as_raw_ptr(),
                weights.as_raw_ptr(),
                index_cache.as_raw_ptr(),
                is_ptr,
                q_positions.as_raw_ptr(),
                res_bits.as_raw_ptr(),
                block_size,
                max_keys,
                topk,
                scale,
                fp8_round_q,
                residency_bonus,
                &mut out_res,
                &mut out_next,
            )
        };
        if ok && !out_res.is_null() && !out_next.is_null() {
            return Ok(DsaDualTopkOutputs {
                sel_res: MxArray::from_handle(
                    out_res,
                    "nemochonk::dsa_indexer_dual_topk_linear_cuda:sel_res",
                )?,
                sel_next: MxArray::from_handle(
                    out_next,
                    "nemochonk::dsa_indexer_dual_topk_linear_cuda:sel_next",
                )?,
            });
        }
    }

    // Host fallback off CUDA
    let q_u = q_count as usize;
    let h_u = h_idx as usize;
    let cap_keys = max_tokens as usize;
    let eff_max_keys = cap_keys.min(max_keys as usize);
    let topk_u = topk as usize;
    let b_shift = block_size.trailing_zeros();

    let mut q_f32 = q_idx.astype(DType::Float32)?.to_float32_vec()?;
    let w_f32 = weights.astype(DType::Float32)?.to_float32_vec()?;
    let ic_f32 = if index_is_fp8 {
        let is = index_scales.ok_or_else(|| Error::from_reason("missing index_scales"))?;
        let q_u8 = index_cache.to_uint8()?;
        let s_u8 = is.to_uint8()?;
        let mut out = vec![0.0f32; cap_keys * 128];
        for (r, &sb) in s_u8.iter().enumerate().take(cap_keys) {
            let sc = e8m0_decode_host(sb);
            let base = r * 128;
            for d in 0..128 {
                out[base + d] = e4m3_decode_host(q_u8[base + d]) * sc;
            }
        }
        out
    } else {
        index_cache.astype(DType::Float32)?.to_float32_vec()?
    };
    let qpos = q_positions.to_int32()?;
    let rb: Vec<u32> = if res_bits.dtype()? == DType::Uint32 {
        res_bits.to_uint32()?.to_vec()
    } else {
        res_bits.to_int32()?.iter().map(|&v| v as u32).collect()
    };
    let is_res = |k: usize| -> bool {
        let blk = k >> b_shift;
        let w = blk >> 5;
        w < rb.len() && (((rb[w] >> (blk & 31)) & 1) != 0)
    };

    let mut sel_res = vec![-1i32; q_u * topk_u];
    let mut sel_next = vec![-1i32; q_u * topk_u];
    for q in 0..q_u {
        let pos = qpos[q];
        if pos < 0 {
            continue;
        }
        let num_keys = (pos as usize).saturating_add(1).min(eff_max_keys);
        if num_keys <= topk_u {
            let mut r_pos = 0usize;
            for s in 0..num_keys {
                sel_next[q * topk_u + s] = s as i32;
                if is_res(s) && r_pos < topk_u {
                    sel_res[q * topk_u + r_pos] = s as i32;
                    r_pos += 1;
                }
            }
            continue;
        }
        if fp8_round_q {
            for h in 0..h_u {
                let off = (q * h_u + h) * 128;
                fp8_roundtrip_128_host(&mut q_f32[off..off + 128]);
            }
        }
        let mut raw_scores = Vec::with_capacity(num_keys);
        let mut sum_f64 = 0.0f64;
        for s in 0..num_keys {
            let k_slice = &ic_f32[s * 128..(s + 1) * 128];
            let mut total = 0.0f32;
            for h in 0..h_u {
                let q_off = (q * h_u + h) * 128;
                let mut dot = 0.0f32;
                for d in 0..128 {
                    dot += q_f32[q_off + d] * k_slice[d];
                }
                if dot > 0.0 {
                    total += (w_f32[q * h_u + h] * scale) * dot;
                }
            }
            if total.is_finite() {
                sum_f64 += f64::from(total);
            }
            raw_scores.push(total);
        }

        // Pass A: resident-only unbiased top-K
        let mut res_scored: Vec<(f32, usize)> = raw_scores
            .iter()
            .enumerate()
            .filter(|&(s, _)| is_res(s))
            .map(|(s, &v)| (v, s))
            .collect();
        res_scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut chosen_res: Vec<usize> = res_scored
            .into_iter()
            .take(topk_u)
            .map(|(_, s)| s)
            .collect();
        chosen_res.sort_unstable();
        for (i, s) in chosen_res.into_iter().enumerate() {
            sel_res[q * topk_u + i] = s as i32;
        }

        // Pass B: all-tokens top-K with optional residency bonus
        let delta = if residency_bonus > 0.0 {
            let mean = (sum_f64 / (num_keys as f64)) as f32;
            let d = residency_bonus * mean.max(0.1);
            if d.is_finite() { d } else { 0.0 }
        } else {
            0.0
        };
        let mut next_scored: Vec<(f32, usize)> = raw_scores
            .into_iter()
            .enumerate()
            .map(|(s, v)| {
                let eff = if delta > 0.0 && v.is_finite() && is_res(s) {
                    v + delta
                } else {
                    v
                };
                (eff, s)
            })
            .collect();
        next_scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut chosen_next: Vec<usize> = next_scored
            .into_iter()
            .take(topk_u)
            .map(|(_, s)| s)
            .collect();
        chosen_next.sort_unstable();
        for (i, s) in chosen_next.into_iter().enumerate() {
            sel_next[q * topk_u + i] = s as i32;
        }
    }

    Ok(DsaDualTopkOutputs {
        sel_res: MxArray::from_int32(&sel_res, &[q_count, topk_u as i64])?,
        sel_next: MxArray::from_int32(&sel_next, &[q_count, topk_u as i64])?,
    })
}

/// Fused DSA paged sparse/dense MQA (`H_kv = 1, D = 256`, BF16, INT8, or FP8 E4M3FN+UE8M0).
/// Returns `[Q, H_q, 256]` BF16.
#[allow(clippy::too_many_arguments)]
pub fn dsa_paged_mqa(
    q: &MxArray,
    key_cache: &MxArray,
    value_cache: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    block_tables: &MxArray,
    q_seq_ids: &MxArray,
    q_positions: &MxArray,
    topk_indices: Option<&MxArray>,
    sm_scale: f32,
    max_seq_len_hint: Option<u32>,
) -> Result<MxArray> {
    if !sm_scale.is_finite() {
        return Err(Error::from_reason(
            "nemochonk::dsa_paged_mqa: sm_scale must be finite",
        ));
    }
    if q.ndim()? != 3 {
        return Err(Error::from_reason(
            "nemochonk::dsa_paged_mqa: q must be 3D [Q, H_q, 256]",
        ));
    }
    let q_count = q.shape_at(0)?;
    let h_q = q.shape_at(1)?;
    if q_count < 1 || h_q < 1 || q.shape_at(2)? != 256 {
        return Err(Error::from_reason(
            "nemochonk::dsa_paged_mqa: q must have shape [Q >= 1, H_q >= 1, 256]",
        ));
    }
    if key_cache.ndim()? != 4 || value_cache.ndim()? != 4 {
        return Err(Error::from_reason(
            "nemochonk::dsa_paged_mqa: key_cache and value_cache must be 4D [nb, 1, bs, 256]",
        ));
    }
    let nb = key_cache.shape_at(0)?;
    let bs = key_cache.shape_at(2)?;
    if nb < 1
        || key_cache.shape_at(1)? != 1
        || bs < 1
        || key_cache.shape_at(3)? != 256
        || value_cache.shape_at(0)? != nb
        || value_cache.shape_at(1)? != 1
        || value_cache.shape_at(2)? != bs
        || value_cache.shape_at(3)? != 256
        || value_cache.dtype()? != key_cache.dtype()?
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_paged_mqa: key_cache and value_cache must share shape [nb >= 1, 1, bs >= 1, 256] and dtype",
        ));
    }
    let kv_fmt: u32 = match key_cache.dtype()? {
        DType::BFloat16 => 0,
        DType::Int8 => 1,
        DType::Uint8 => 2,
        other => {
            return Err(Error::from_reason(format!(
                "nemochonk::dsa_paged_mqa: key_cache must be BFloat16, Int8, or Uint8 (FP8), got {other:?}"
            )));
        }
    };
    let use_sparse = topk_indices.is_some();
    if kv_fmt == 1 {
        let (Some(ks), Some(vs)) = (k_scales, v_scales) else {
            return Err(Error::from_reason(
                "nemochonk::dsa_paged_mqa: INT8 cache requires k_scales and v_scales",
            ));
        };
        let expected_slots = (nb as u64).saturating_mul(bs as u64);
        if ks.dtype()? != DType::Float32
            || vs.dtype()? != DType::Float32
            || ks.size()? != expected_slots
            || vs.size()? != expected_slots
        {
            return Err(Error::from_reason(
                "nemochonk::dsa_paged_mqa: INT8 k_scales and v_scales must be Float32 with nb * bs elements",
            ));
        }
    } else if kv_fmt == 2 {
        let (Some(ks), Some(vs)) = (k_scales, v_scales) else {
            return Err(Error::from_reason(
                "nemochonk::dsa_paged_mqa: FP8 cache requires k_scales and v_scales",
            ));
        };
        let expected_scales = (nb as u64).saturating_mul(bs as u64).saturating_mul(2);
        if ks.dtype()? != DType::Uint8
            || vs.dtype()? != DType::Uint8
            || ks.size()? != expected_scales
            || vs.size()? != expected_scales
        {
            return Err(Error::from_reason(
                "nemochonk::dsa_paged_mqa: FP8 k_scales and v_scales must be Uint8 with nb * bs * 2 elements",
            ));
        }
    }
    if block_tables.ndim()? != 2
        || block_tables.dtype()? != DType::Int32
        || block_tables.shape_at(0)? < 1
        || block_tables.shape_at(1)? < 1
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_paged_mqa: block_tables must be 2D Int32 [num_seqs >= 1, max_blocks >= 1]",
        ));
    }
    if q_seq_ids.ndim()? != 1
        || q_seq_ids.dtype()? != DType::Int32
        || q_seq_ids.shape_at(0)? != q_count
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_paged_mqa: q_seq_ids must be 1D Int32 [Q]",
        ));
    }
    if q_positions.ndim()? != 1
        || q_positions.dtype()? != DType::Int32
        || q_positions.shape_at(0)? != q_count
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_paged_mqa: q_positions must be 1D Int32 [Q]",
        ));
    }
    if let Some(tk) = topk_indices
        && (tk.ndim()? != 2
            || tk.dtype()? != DType::Int32
            || tk.shape_at(0)? != q_count
            || tk.shape_at(1)? < 1)
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_paged_mqa: topk_indices must be 2D Int32 [Q, topk >= 1]",
        ));
    }
    if native_gpu_active() && (kv_fmt != 2 || cuda_kernels_available()) {
        let raw = unsafe {
            sys::mlx_nemochonk_dsa_paged_mqa(
                q.as_raw_ptr(),
                key_cache.as_raw_ptr(),
                value_cache.as_raw_ptr(),
                k_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                v_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                block_tables.as_raw_ptr(),
                q_seq_ids.as_raw_ptr(),
                q_positions.as_raw_ptr(),
                topk_indices.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                sm_scale,
                kv_fmt,
                use_sparse,
                max_seq_len_hint.unwrap_or(0),
            )
        };
        if !raw.is_null() {
            return MxArray::from_handle(raw, "nemochonk::dsa_paged_mqa");
        }
    }
    dsa_paged_mqa_fallback(
        q,
        key_cache,
        value_cache,
        k_scales,
        v_scales,
        block_tables,
        q_seq_ids,
        q_positions,
        topk_indices,
        sm_scale,
        kv_fmt,
        max_seq_len_hint,
    )
}

#[allow(clippy::too_many_arguments)]
fn dsa_paged_mqa_fallback(
    q: &MxArray,
    key_cache: &MxArray,
    value_cache: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    block_tables: &MxArray,
    q_seq_ids: &MxArray,
    q_positions: &MxArray,
    topk_indices: Option<&MxArray>,
    sm_scale: f32,
    kv_fmt: u32,
    max_seq_len_hint: Option<u32>,
) -> Result<MxArray> {
    let q_count = q.shape_at(0)? as usize;
    let h_q = q.shape_at(1)? as usize;
    let nb = key_cache.shape_at(0)? as usize;
    let bs = key_cache.shape_at(2)? as usize;
    let num_seqs = block_tables.shape_at(0)? as usize;
    let max_blocks = block_tables.shape_at(1)? as usize;
    let cap_keys = max_blocks.saturating_mul(bs);
    let max_keys = match max_seq_len_hint {
        Some(h) if h > 0 => cap_keys.min(h as usize),
        _ => cap_keys,
    };

    let q_f32 = q.astype(DType::Float32)?.to_float32_vec()?;
    let (k_f32, v_f32) = if kv_fmt == 1 {
        let ks = k_scales.ok_or_else(|| Error::from_reason("missing k_scales"))?;
        let vs = v_scales.ok_or_else(|| Error::from_reason("missing v_scales"))?;
        let ks_4d = ks.reshape(&[nb as i64, 1, bs as i64, 1])?;
        let vs_4d = vs.reshape(&[nb as i64, 1, bs as i64, 1])?;
        let kf = key_cache
            .astype(DType::Float32)?
            .mul(&ks_4d)?
            .astype(DType::BFloat16)?
            .astype(DType::Float32)?
            .to_float32_vec()?;
        let vf = value_cache
            .astype(DType::Float32)?
            .mul(&vs_4d)?
            .astype(DType::BFloat16)?
            .astype(DType::Float32)?
            .to_float32_vec()?;
        (kf, vf)
    } else if kv_fmt == 2 {
        let ks = k_scales.ok_or_else(|| Error::from_reason("missing k_scales"))?;
        let vs = v_scales.ok_or_else(|| Error::from_reason("missing v_scales"))?;
        let kc_u8 = key_cache.to_uint8()?;
        let vc_u8 = value_cache.to_uint8()?;
        let ks_u8 = ks.to_uint8()?;
        let vs_u8 = vs.to_uint8()?;
        let total_slots = nb * bs;
        let mut kf = vec![0.0f32; total_slots * 256];
        let mut vf = vec![0.0f32; total_slots * 256];
        for slot in 0..total_slots {
            let ks0 = e8m0_decode_host(ks_u8[slot * 2]);
            let ks1 = e8m0_decode_host(ks_u8[slot * 2 + 1]);
            let vs0 = e8m0_decode_host(vs_u8[slot * 2]);
            let vs1 = e8m0_decode_host(vs_u8[slot * 2 + 1]);
            let base = slot * 256;
            for d in 0..128 {
                kf[base + d] = e4m3_decode_host(kc_u8[base + d]) * ks0;
                kf[base + 128 + d] = e4m3_decode_host(kc_u8[base + 128 + d]) * ks1;
                vf[base + d] = e4m3_decode_host(vc_u8[base + d]) * vs0;
                vf[base + 128 + d] = e4m3_decode_host(vc_u8[base + 128 + d]) * vs1;
            }
        }
        (kf, vf)
    } else {
        (
            key_cache.astype(DType::Float32)?.to_float32_vec()?,
            value_cache.astype(DType::Float32)?.to_float32_vec()?,
        )
    };
    let bt = block_tables.to_int32()?;
    let sids = q_seq_ids.to_int32()?;
    let qpos = q_positions.to_int32()?;
    let tk_data = match topk_indices {
        Some(t) => Some((t.shape_at(1)? as usize, t.to_int32()?)),
        None => None,
    };

    let mut out = vec![0.0f32; q_count * h_q * 256];
    for qi in 0..q_count {
        let seq_id = sids[qi];
        let pos = qpos[qi];
        if seq_id < 0 || (seq_id as usize) >= num_seqs || pos < 0 {
            continue;
        }
        let seq_u = seq_id as usize;
        let key_list: Vec<usize> = match &tk_data {
            Some((tk_len, tk_vals)) => tk_vals[qi * tk_len..(qi + 1) * tk_len]
                .iter()
                .filter(|&&kp| kp >= 0 && kp <= pos)
                .map(|&kp| kp as usize)
                .collect(),
            None => {
                let num_keys = (pos as usize).saturating_add(1).min(max_keys);
                (0..num_keys).collect()
            }
        };
        if key_list.is_empty() {
            continue;
        }
        let slots: Vec<usize> = key_list
            .iter()
            .filter_map(|&kp| {
                let pi = kp / bs;
                if pi >= max_blocks {
                    return None;
                }
                let phys = bt[seq_u * max_blocks + pi];
                if phys < 0 || (phys as usize) >= nb {
                    return None;
                }
                Some((phys as usize) * bs + (kp % bs))
            })
            .collect();
        if slots.is_empty() {
            continue;
        }
        for h in 0..h_q {
            let q_off = (qi * h_q + h) * 256;
            let q_vec = &q_f32[q_off..q_off + 256];
            let mut max_s = f32::NEG_INFINITY;
            let mut scores = Vec::with_capacity(slots.len());
            for &sl in &slots {
                let k_vec = &k_f32[sl * 256..(sl + 1) * 256];
                let mut dot = 0.0f32;
                for d in 0..256 {
                    dot += q_vec[d] * k_vec[d];
                }
                let sc = dot * sm_scale;
                max_s = max_s.max(sc);
                scores.push(sc);
            }
            let mut sum_e = 0.0f32;
            let mut acc = [0.0f32; 256];
            for (&sl, &sc) in slots.iter().zip(scores.iter()) {
                let w = (sc - max_s).exp();
                sum_e += w;
                let v_vec = &v_f32[sl * 256..(sl + 1) * 256];
                for d in 0..256 {
                    acc[d] += w * v_vec[d];
                }
            }
            if sum_e > 0.0 {
                let dst = &mut out[q_off..q_off + 256];
                for d in 0..256 {
                    dst[d] = acc[d] / sum_e;
                }
            }
        }
    }
    MxArray::from_float32(&out, &[q_count as i64, h_q as i64, 256])?.astype(DType::BFloat16)
}

/// Fused DSA paged sparse prefill MQA with exact online-softmax LSE statistics
/// (`H_kv = 1, D = 256`, BF16, INT8, or FP8 E4M3FN+UE8M0) for KV-Partitioned
/// Flash-SSD Prefill.
///
/// Returns `(out [Q, H_q, 256] F32, out_m [Q, H_q] F32, out_l [Q, H_q] F32)`.
/// Emitting normalized FP32 `out` directly eliminates inter-partition BF16
/// quantization error and avoids an extra `astype(F32)` cast on every partition.
/// When all selected keys for a query row are masked out (`block_tables[blk] < 0`),
/// `out` is `0.0`, `out_m` is `-inf`, and `out_l` is `0.0`.
#[allow(clippy::too_many_arguments)]
pub fn dsa_paged_mqa_prefill_sparse_lse_cuda(
    q: &MxArray,
    key_cache: &MxArray,
    value_cache: &MxArray,
    k_scales: Option<&MxArray>,
    v_scales: Option<&MxArray>,
    block_tables: &MxArray,
    q_seq_ids: &MxArray,
    q_positions: &MxArray,
    topk_indices: &MxArray,
    sm_scale: f32,
    max_seq_len_hint: Option<u32>,
) -> Result<(MxArray, MxArray, MxArray)> {
    if !sm_scale.is_finite() {
        return Err(Error::from_reason(
            "nemochonk::dsa_paged_mqa_prefill_sparse_lse_cuda: sm_scale must be finite",
        ));
    }
    if q.ndim()? != 3 {
        return Err(Error::from_reason(
            "nemochonk::dsa_paged_mqa_prefill_sparse_lse_cuda: q must be 3D [Q, H_q, 256]",
        ));
    }
    let q_count = q.shape_at(0)?;
    let h_q = q.shape_at(1)?;
    if q_count < 1 || h_q < 1 || q.shape_at(2)? != 256 {
        return Err(Error::from_reason(
            "nemochonk::dsa_paged_mqa_prefill_sparse_lse_cuda: q must have shape [Q >= 1, H_q >= 1, 256]",
        ));
    }
    if key_cache.ndim()? != 4 || value_cache.ndim()? != 4 {
        return Err(Error::from_reason(
            "nemochonk::dsa_paged_mqa_prefill_sparse_lse_cuda: key_cache and value_cache must be 4D [nb, 1, bs, 256]",
        ));
    }
    let nb = key_cache.shape_at(0)?;
    let bs = key_cache.shape_at(2)?;
    if nb < 1
        || key_cache.shape_at(1)? != 1
        || bs < 1
        || key_cache.shape_at(3)? != 256
        || value_cache.shape_at(0)? != nb
        || value_cache.shape_at(1)? != 1
        || value_cache.shape_at(2)? != bs
        || value_cache.shape_at(3)? != 256
        || value_cache.dtype()? != key_cache.dtype()?
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_paged_mqa_prefill_sparse_lse_cuda: key_cache and value_cache must share shape [nb >= 1, 1, bs >= 1, 256] and dtype",
        ));
    }
    let kv_fmt: u32 = match key_cache.dtype()? {
        DType::BFloat16 => 0,
        DType::Int8 => 1,
        DType::Uint8 => 2,
        other => {
            return Err(Error::from_reason(format!(
                "nemochonk::dsa_paged_mqa_prefill_sparse_lse_cuda: key_cache must be BFloat16, Int8, or Uint8 (FP8), got {other:?}"
            )));
        }
    };
    if kv_fmt == 1 {
        let (Some(ks), Some(vs)) = (k_scales, v_scales) else {
            return Err(Error::from_reason(
                "nemochonk::dsa_paged_mqa_prefill_sparse_lse_cuda: INT8 cache requires k_scales and v_scales",
            ));
        };
        let expected_slots = (nb as u64).saturating_mul(bs as u64);
        if ks.dtype()? != DType::Float32
            || vs.dtype()? != DType::Float32
            || ks.size()? != expected_slots
            || vs.size()? != expected_slots
        {
            return Err(Error::from_reason(
                "nemochonk::dsa_paged_mqa_prefill_sparse_lse_cuda: INT8 k_scales and v_scales must be Float32 with nb * bs elements",
            ));
        }
    } else if kv_fmt == 2 {
        let (Some(ks), Some(vs)) = (k_scales, v_scales) else {
            return Err(Error::from_reason(
                "nemochonk::dsa_paged_mqa_prefill_sparse_lse_cuda: FP8 cache requires k_scales and v_scales",
            ));
        };
        let expected_scales = (nb as u64).saturating_mul(bs as u64).saturating_mul(2);
        if ks.dtype()? != DType::Uint8
            || vs.dtype()? != DType::Uint8
            || ks.size()? != expected_scales
            || vs.size()? != expected_scales
        {
            return Err(Error::from_reason(
                "nemochonk::dsa_paged_mqa_prefill_sparse_lse_cuda: FP8 k_scales and v_scales must be Uint8 with nb * bs * 2 elements",
            ));
        }
    }
    if block_tables.ndim()? != 2
        || block_tables.dtype()? != DType::Int32
        || block_tables.shape_at(0)? < 1
        || block_tables.shape_at(1)? < 1
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_paged_mqa_prefill_sparse_lse_cuda: block_tables must be 2D Int32 [num_seqs >= 1, max_blocks >= 1]",
        ));
    }
    if q_seq_ids.ndim()? != 1
        || q_seq_ids.dtype()? != DType::Int32
        || q_seq_ids.shape_at(0)? != q_count
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_paged_mqa_prefill_sparse_lse_cuda: q_seq_ids must be 1D Int32 [Q]",
        ));
    }
    if q_positions.ndim()? != 1
        || q_positions.dtype()? != DType::Int32
        || q_positions.shape_at(0)? != q_count
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_paged_mqa_prefill_sparse_lse_cuda: q_positions must be 1D Int32 [Q]",
        ));
    }
    if topk_indices.ndim()? != 2
        || topk_indices.dtype()? != DType::Int32
        || topk_indices.shape_at(0)? != q_count
        || topk_indices.shape_at(1)? < 1
    {
        return Err(Error::from_reason(
            "nemochonk::dsa_paged_mqa_prefill_sparse_lse_cuda: topk_indices must be 2D Int32 [Q, topk >= 1]",
        ));
    }

    if cuda_kernels_available() {
        let mut out_ptr = std::ptr::null_mut();
        let mut out_m_ptr = std::ptr::null_mut();
        let mut out_l_ptr = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_nemochonk_dsa_paged_mqa_prefill_sparse_lse_cuda(
                q.as_raw_ptr(),
                key_cache.as_raw_ptr(),
                value_cache.as_raw_ptr(),
                k_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                v_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                block_tables.as_raw_ptr(),
                q_seq_ids.as_raw_ptr(),
                q_positions.as_raw_ptr(),
                topk_indices.as_raw_ptr(),
                sm_scale,
                kv_fmt,
                max_seq_len_hint.unwrap_or(0),
                &mut out_ptr,
                &mut out_m_ptr,
                &mut out_l_ptr,
            )
        };
        if ok && !out_ptr.is_null() && !out_m_ptr.is_null() && !out_l_ptr.is_null() {
            return Ok((
                MxArray::from_handle(
                    out_ptr,
                    "nemochonk::dsa_paged_mqa_prefill_sparse_lse_cuda:out",
                )?,
                MxArray::from_handle(
                    out_m_ptr,
                    "nemochonk::dsa_paged_mqa_prefill_sparse_lse_cuda:out_m",
                )?,
                MxArray::from_handle(
                    out_l_ptr,
                    "nemochonk::dsa_paged_mqa_prefill_sparse_lse_cuda:out_l",
                )?,
            ));
        }
        unsafe {
            if !out_ptr.is_null() {
                sys::mlx_array_delete(out_ptr);
            }
            if !out_m_ptr.is_null() {
                sys::mlx_array_delete(out_m_ptr);
            }
            if !out_l_ptr.is_null() {
                sys::mlx_array_delete(out_l_ptr);
            }
        }
    }

    // Host fallback off CUDA
    let q_u = q_count as usize;
    let h_u = h_q as usize;
    let nb_u = nb as usize;
    let bs_u = bs as usize;
    let num_seqs = block_tables.shape_at(0)? as usize;
    let max_blocks = block_tables.shape_at(1)? as usize;
    let tk_len = topk_indices.shape_at(1)? as usize;

    let q_f32 = q.astype(DType::Float32)?.to_float32_vec()?;
    let (k_f32, v_f32) = if kv_fmt == 1 {
        let ks = k_scales.ok_or_else(|| Error::from_reason("missing k_scales"))?;
        let vs = v_scales.ok_or_else(|| Error::from_reason("missing v_scales"))?;
        let ks_4d = ks.reshape(&[nb, 1, bs, 1])?;
        let vs_4d = vs.reshape(&[nb, 1, bs, 1])?;
        let kf = key_cache
            .astype(DType::Float32)?
            .mul(&ks_4d)?
            .astype(DType::BFloat16)?
            .astype(DType::Float32)?
            .to_float32_vec()?;
        let vf = value_cache
            .astype(DType::Float32)?
            .mul(&vs_4d)?
            .astype(DType::BFloat16)?
            .astype(DType::Float32)?
            .to_float32_vec()?;
        (kf, vf)
    } else if kv_fmt == 2 {
        let ks = k_scales.ok_or_else(|| Error::from_reason("missing k_scales"))?;
        let vs = v_scales.ok_or_else(|| Error::from_reason("missing v_scales"))?;
        let kc_u8 = key_cache.to_uint8()?;
        let vc_u8 = value_cache.to_uint8()?;
        let ks_u8 = ks.to_uint8()?;
        let vs_u8 = vs.to_uint8()?;
        let total_slots = nb_u * bs_u;
        let mut kf = vec![0.0f32; total_slots * 256];
        let mut vf = vec![0.0f32; total_slots * 256];
        for slot in 0..total_slots {
            let ks0 = e8m0_decode_host(ks_u8[slot * 2]);
            let ks1 = e8m0_decode_host(ks_u8[slot * 2 + 1]);
            let vs0 = e8m0_decode_host(vs_u8[slot * 2]);
            let vs1 = e8m0_decode_host(vs_u8[slot * 2 + 1]);
            let base = slot * 256;
            for d in 0..128 {
                kf[base + d] = e4m3_decode_host(kc_u8[base + d]) * ks0;
                kf[base + 128 + d] = e4m3_decode_host(kc_u8[base + 128 + d]) * ks1;
                vf[base + d] = e4m3_decode_host(vc_u8[base + d]) * vs0;
                vf[base + 128 + d] = e4m3_decode_host(vc_u8[base + 128 + d]) * vs1;
            }
        }
        (kf, vf)
    } else {
        (
            key_cache.astype(DType::Float32)?.to_float32_vec()?,
            value_cache.astype(DType::Float32)?.to_float32_vec()?,
        )
    };
    let bt = block_tables.to_int32()?;
    let sids = q_seq_ids.to_int32()?;
    let qpos = q_positions.to_int32()?;
    let tk_vals = topk_indices.to_int32()?;

    let mut out = vec![0.0f32; q_u * h_u * 256];
    let mut out_m = vec![f32::NEG_INFINITY; q_u * h_u];
    let mut out_l = vec![0.0f32; q_u * h_u];

    for qi in 0..q_u {
        let seq_id = sids[qi];
        let pos = qpos[qi];
        if seq_id < 0 || (seq_id as usize) >= num_seqs || pos < 0 {
            continue;
        }
        let seq_u = seq_id as usize;
        let slots: Vec<usize> = tk_vals[qi * tk_len..(qi + 1) * tk_len]
            .iter()
            .filter_map(|&kp| {
                if kp < 0 || kp > pos {
                    return None;
                }
                let kp_u = kp as usize;
                let pi = kp_u / bs_u;
                if pi >= max_blocks {
                    return None;
                }
                let phys = bt[seq_u * max_blocks + pi];
                if phys < 0 || (phys as usize) >= nb_u {
                    return None;
                }
                Some((phys as usize) * bs_u + (kp_u % bs_u))
            })
            .collect();
        if slots.is_empty() {
            continue;
        }
        for h in 0..h_u {
            let ml_idx = qi * h_u + h;
            let q_off = ml_idx * 256;
            let q_vec = &q_f32[q_off..q_off + 256];
            let mut max_s = f32::NEG_INFINITY;
            let mut scores = Vec::with_capacity(slots.len());
            for &sl in &slots {
                let k_vec = &k_f32[sl * 256..(sl + 1) * 256];
                let mut dot = 0.0f32;
                for d in 0..256 {
                    dot += q_vec[d] * k_vec[d];
                }
                let sc = dot * sm_scale;
                max_s = max_s.max(sc);
                scores.push(sc);
            }
            let mut sum_e = 0.0f32;
            let mut acc = [0.0f32; 256];
            for (&sl, &sc) in slots.iter().zip(scores.iter()) {
                let w = (sc - max_s).exp();
                sum_e += w;
                let v_vec = &v_f32[sl * 256..(sl + 1) * 256];
                for d in 0..256 {
                    acc[d] += w * v_vec[d];
                }
            }
            out_m[ml_idx] = max_s;
            out_l[ml_idx] = sum_e;
            if sum_e > 0.0 {
                let dst = &mut out[q_off..q_off + 256];
                for d in 0..256 {
                    dst[d] = acc[d] / sum_e;
                }
            }
        }
    }

    Ok((
        MxArray::from_float32(&out, &[q_count, h_q, 256])?,
        MxArray::from_float32(&out_m, &[q_count, h_q])?,
        MxArray::from_float32(&out_l, &[q_count, h_q])?,
    ))
}

/// Single-dispatch flat base + overlay split-K MQA for MTP draft steps (`D = 256`, BF16).
/// Supports both dense causal (`topk_indices = None`) and sparse (`topk_indices = Some([Q, topk])`).
/// Returns `[Q, H_q, 256]` BF16.
#[allow(clippy::too_many_arguments)]
pub fn dsa_flat_overlay_mqa(
    q: &MxArray,
    k_base: &MxArray,
    v_base: &MxArray,
    k_ov: Option<&MxArray>,
    v_ov: Option<&MxArray>,
    topk_indices: Option<&MxArray>,
    start_pos: u32,
    sm_scale: f32,
) -> Result<MxArray> {
    let use_sparse = topk_indices.is_some();
    if native_gpu_active() {
        let raw = unsafe {
            sys::mlx_nemochonk_dsa_flat_overlay_mqa(
                q.as_raw_ptr(),
                k_base.as_raw_ptr(),
                v_base.as_raw_ptr(),
                k_ov.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                v_ov.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                topk_indices.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                start_pos,
                sm_scale,
                use_sparse,
            )
        };
        if !raw.is_null() {
            return MxArray::from_handle(raw, "nemochonk::dsa_flat_overlay_mqa");
        }
    }
    let q_count = q.shape_at(0)? as usize;
    let h_q = q.shape_at(1)? as usize;
    let base_len = k_base.shape_at(0)? as usize;
    let (ov_len, ko_f32, vo_f32) = match (k_ov, v_ov) {
        (Some(ko), Some(vo)) if ko.shape_at(0)? > 0 => (
            ko.shape_at(0)? as usize,
            ko.astype(DType::Float32)?.to_float32_vec()?,
            vo.astype(DType::Float32)?.to_float32_vec()?,
        ),
        _ => (0usize, Vec::new(), Vec::new()),
    };
    let total_len = base_len + ov_len;
    let q_f32 = q.astype(DType::Float32)?.to_float32_vec()?;
    let kb_f32 = k_base.astype(DType::Float32)?.to_float32_vec()?;
    let vb_f32 = v_base.astype(DType::Float32)?.to_float32_vec()?;
    let tk_data = match topk_indices {
        Some(t) => Some((t.shape_at(1)? as usize, t.to_int32()?)),
        None => None,
    };

    let mut out = vec![0.0f32; q_count * h_q * 256];
    if total_len == 0 {
        return MxArray::from_float32(&out, &[q_count as i64, h_q as i64, 256])?
            .astype(DType::BFloat16);
    }
    for qi in 0..q_count {
        let q_pos = (start_pos as usize) + qi;
        let key_list: Vec<usize> = match &tk_data {
            Some((tk_len, tk_vals)) => tk_vals[qi * tk_len..(qi + 1) * tk_len]
                .iter()
                .filter_map(|&kp| {
                    if kp >= 0 && (kp as usize) <= q_pos && (kp as usize) < total_len {
                        Some(kp as usize)
                    } else {
                        None
                    }
                })
                .collect(),
            None => (0..(q_pos + 1).min(total_len)).collect(),
        };
        if key_list.is_empty() {
            continue;
        }
        for h in 0..h_q {
            let q_off = (qi * h_q + h) * 256;
            let q_vec = &q_f32[q_off..q_off + 256];
            let mut max_s = f32::NEG_INFINITY;
            let mut scores = Vec::with_capacity(key_list.len());
            for &kp in &key_list {
                let k_vec = if kp < base_len {
                    &kb_f32[kp * 256..(kp + 1) * 256]
                } else {
                    let oi = kp - base_len;
                    &ko_f32[oi * 256..(oi + 1) * 256]
                };
                let mut dot = 0.0f32;
                for d in 0..256 {
                    dot += q_vec[d] * k_vec[d];
                }
                let sc = dot * sm_scale;
                max_s = max_s.max(sc);
                scores.push(sc);
            }
            let mut sum_e = 0.0f32;
            let mut acc = [0.0f32; 256];
            for (&kp, &sc) in key_list.iter().zip(scores.iter()) {
                let w = (sc - max_s).exp();
                sum_e += w;
                let v_vec = if kp < base_len {
                    &vb_f32[kp * 256..(kp + 1) * 256]
                } else {
                    let oi = kp - base_len;
                    &vo_f32[oi * 256..(oi + 1) * 256]
                };
                for d in 0..256 {
                    acc[d] += w * v_vec[d];
                }
            }
            if sum_e > 0.0 {
                let dst = &mut out[q_off..q_off + 256];
                for d in 0..256 {
                    dst[d] = acc[d] / sum_e;
                }
            }
        }
    }
    MxArray::from_float32(&out, &[q_count as i64, h_q as i64, 256])?.astype(DType::BFloat16)
}

/// Batched multi-lane CUDA flat+overlay Lightning Indexer top-k (`1 <= B <= 8`, `D = 128`):
/// scores all `B` lanes across `k_base[b][0..base_lens[b]] U {ov_k_steps[s][b] : s in 0..ov_len}`
/// with zero `concatenate` launches and returns `[B, topk]` Int32 (`-1` padded for dense lanes).
///
/// Returns `Ok(None)` cleanly off CUDA or if the native CUDA kernel rejects the call
/// so callers fall back to the per-lane flat+overlay path.
#[allow(clippy::too_many_arguments)]
pub fn dsa_flat_overlay_indexer_topk_lanes_cuda(
    q_idx: &MxArray,
    weights: &MxArray,
    k_base: &[&MxArray],
    ks_base: Option<&[&MxArray]>,
    ov_k_steps: &[&MxArray],
    ov_ks_steps: Option<&[&MxArray]>,
    base_lens: &[i32],
    topk: i32,
    is_fp8: bool,
) -> Result<Option<MxArray>> {
    if !crate::accelerator::cuda_ops_available() || !cuda_kernels_available() {
        return Ok(None);
    }
    let num_lanes = k_base.len();
    if num_lanes == 0 || num_lanes > 8 || base_lens.len() != num_lanes || topk < 1 {
        return Ok(None);
    }
    let b_i64 = num_lanes as i64;
    if q_idx.ndim()? != 3
        || q_idx.dtype()? != DType::BFloat16
        || q_idx.shape_at(0)? != b_i64
        || q_idx.shape_at(1)? < 1
        || q_idx.shape_at(2)? != 128
    {
        return Ok(None);
    }
    let h_idx = q_idx.shape_at(1)?;
    let w_dt = weights.dtype()?;
    if weights.ndim()? != 2
        || (w_dt != DType::BFloat16 && w_dt != DType::Float32)
        || weights.shape_at(0)? != b_i64
        || weights.shape_at(1)? != h_idx
    {
        return Ok(None);
    }
    let expected_k_dt = if is_fp8 {
        DType::Uint8
    } else {
        DType::BFloat16
    };
    for (&kb, &bl) in k_base.iter().zip(base_lens.iter()) {
        if bl < 0
            || kb.ndim()? != 2
            || kb.dtype()? != expected_k_dt
            || kb.shape_at(0)? < i64::from(bl)
            || kb.shape_at(1)? != 128
        {
            return Ok(None);
        }
    }
    let ov_len = ov_k_steps.len();
    for step_k in ov_k_steps {
        if step_k.ndim()? != 2
            || step_k.dtype()? != expected_k_dt
            || step_k.shape_at(0)? != b_i64
            || step_k.shape_at(1)? != 128
        {
            return Ok(None);
        }
    }
    if is_fp8 {
        let Some(ksb) = ks_base else {
            return Ok(None);
        };
        if ksb.len() != num_lanes {
            return Ok(None);
        }
        for (&ks, &bl) in ksb.iter().zip(base_lens.iter()) {
            if ks.dtype()? != DType::Uint8 {
                return Ok(None);
            }
            let valid = match ks.ndim()? {
                1 => ks.shape_at(0)? >= i64::from(bl),
                2 => ks.shape_at(0)? >= i64::from(bl) && ks.shape_at(1)? == 1,
                _ => false,
            };
            if !valid {
                return Ok(None);
            }
        }
        if ov_len > 0 {
            let Some(ov_ks) = ov_ks_steps else {
                return Ok(None);
            };
            if ov_ks.len() != ov_len {
                return Ok(None);
            }
            for step_ks in ov_ks {
                if step_ks.dtype()? != DType::Uint8 {
                    return Ok(None);
                }
                let valid = match step_ks.ndim()? {
                    1 => step_ks.shape_at(0)? == b_i64,
                    2 => step_ks.shape_at(0)? == b_i64 && step_ks.shape_at(1)? == 1,
                    _ => false,
                };
                if !valid {
                    return Ok(None);
                }
            }
        }
    } else if ks_base.is_some() || ov_ks_steps.is_some() {
        return Ok(None);
    }

    let k_base_ptrs: Vec<*mut sys::mlx_array> = k_base.iter().map(|a| a.as_raw_ptr()).collect();
    let ks_base_ptrs: Vec<*mut sys::mlx_array> = ks_base
        .map(|s| s.iter().map(|a| a.as_raw_ptr()).collect())
        .unwrap_or_default();
    let ov_k_ptrs: Vec<*mut sys::mlx_array> = ov_k_steps.iter().map(|a| a.as_raw_ptr()).collect();
    let ov_ks_ptrs: Vec<*mut sys::mlx_array> = ov_ks_steps
        .map(|s| s.iter().map(|a| a.as_raw_ptr()).collect())
        .unwrap_or_default();

    let mut out_ptr = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_nemochonk_dsa_flat_overlay_indexer_topk_lanes_cuda(
            q_idx.as_raw_ptr(),
            weights.as_raw_ptr(),
            k_base_ptrs.as_ptr(),
            if is_fp8 {
                ks_base_ptrs.as_ptr()
            } else {
                std::ptr::null()
            },
            if ov_len > 0 {
                ov_k_ptrs.as_ptr()
            } else {
                std::ptr::null()
            },
            if is_fp8 && ov_len > 0 {
                ov_ks_ptrs.as_ptr()
            } else {
                std::ptr::null()
            },
            base_lens.as_ptr(),
            ov_len as i32,
            num_lanes as i32,
            topk,
            is_fp8,
            &mut out_ptr,
        )
    };
    if ok && !out_ptr.is_null() {
        return Ok(Some(MxArray::from_handle(
            out_ptr,
            "nemochonk::dsa_flat_overlay_indexer_topk_lanes_cuda",
        )?));
    }
    if !out_ptr.is_null() {
        unsafe {
            sys::mlx_array_delete(out_ptr);
        }
    }
    Ok(None)
}

/// Batched multi-lane CUDA flat+overlay MQA (`1 <= B <= 8`, `D = 256`, BF16):
/// attends all `B` lanes across `k_base[b][0..base_lens[b]] U {ov_k_steps[s][b] : s in 0..ov_len}`
/// (dense when `topk_indices` is `None` or `base_lens[b] + ov_len <= topk`, sparse over
/// `topk_indices[b, 0..topk]` otherwise) with zero `concatenate` launches.
///
/// Returns `Ok(Some([B, H_q, 256] BF16))`, or `Ok(None)` cleanly off CUDA / if native FFI
/// returns `false`.
#[allow(clippy::too_many_arguments)]
pub fn dsa_flat_overlay_mqa_lanes_cuda(
    q: &MxArray,
    k_base: &[&MxArray],
    v_base: &[&MxArray],
    ov_k_steps: &[&MxArray],
    ov_v_steps: &[&MxArray],
    topk_indices: Option<&MxArray>,
    base_lens: &[i32],
    topk: i32,
    scale: f32,
) -> Result<Option<MxArray>> {
    if !crate::accelerator::cuda_ops_available() || !cuda_kernels_available() {
        return Ok(None);
    }
    let num_lanes = k_base.len();
    if num_lanes == 0
        || num_lanes > 8
        || v_base.len() != num_lanes
        || base_lens.len() != num_lanes
        || ov_k_steps.len() != ov_v_steps.len()
        || !scale.is_finite()
    {
        return Ok(None);
    }
    let b_i64 = num_lanes as i64;
    if q.ndim()? != 3
        || q.dtype()? != DType::BFloat16
        || q.shape_at(0)? != b_i64
        || q.shape_at(1)? < 1
        || q.shape_at(2)? != 256
    {
        return Ok(None);
    }
    for ((&kb, &vb), &bl) in k_base.iter().zip(v_base.iter()).zip(base_lens.iter()) {
        if bl < 0
            || kb.ndim()? != 2
            || vb.ndim()? != 2
            || kb.dtype()? != DType::BFloat16
            || vb.dtype()? != DType::BFloat16
            || kb.shape_at(0)? < i64::from(bl)
            || vb.shape_at(0)? < i64::from(bl)
            || kb.shape_at(1)? != 256
            || vb.shape_at(1)? != 256
        {
            return Ok(None);
        }
    }
    let ov_len = ov_k_steps.len();
    for (&sk, &sv) in ov_k_steps.iter().zip(ov_v_steps.iter()) {
        if sk.ndim()? != 2
            || sv.ndim()? != 2
            || sk.dtype()? != DType::BFloat16
            || sv.dtype()? != DType::BFloat16
            || sk.shape_at(0)? != b_i64
            || sv.shape_at(0)? != b_i64
            || sk.shape_at(1)? != 256
            || sv.shape_at(1)? != 256
        {
            return Ok(None);
        }
    }
    if let Some(tk) = topk_indices {
        if topk < 1
            || tk.ndim()? != 2
            || tk.dtype()? != DType::Int32
            || tk.shape_at(0)? != b_i64
            || tk.shape_at(1)? != i64::from(topk)
        {
            return Ok(None);
        }
    } else if topk < 0 {
        return Ok(None);
    }

    let k_base_ptrs: Vec<*mut sys::mlx_array> = k_base.iter().map(|a| a.as_raw_ptr()).collect();
    let v_base_ptrs: Vec<*mut sys::mlx_array> = v_base.iter().map(|a| a.as_raw_ptr()).collect();
    let ov_k_ptrs: Vec<*mut sys::mlx_array> = ov_k_steps.iter().map(|a| a.as_raw_ptr()).collect();
    let ov_v_ptrs: Vec<*mut sys::mlx_array> = ov_v_steps.iter().map(|a| a.as_raw_ptr()).collect();

    let mut out_ptr = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_nemochonk_dsa_flat_overlay_mqa_lanes_cuda(
            q.as_raw_ptr(),
            k_base_ptrs.as_ptr(),
            v_base_ptrs.as_ptr(),
            if ov_len > 0 {
                ov_k_ptrs.as_ptr()
            } else {
                std::ptr::null()
            },
            if ov_len > 0 {
                ov_v_ptrs.as_ptr()
            } else {
                std::ptr::null()
            },
            topk_indices.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            base_lens.as_ptr(),
            ov_len as i32,
            num_lanes as i32,
            topk,
            scale,
            &mut out_ptr,
        )
    };
    if ok && !out_ptr.is_null() {
        return Ok(Some(MxArray::from_handle(
            out_ptr,
            "nemochonk::dsa_flat_overlay_mqa_lanes_cuda",
        )?));
    }
    if !out_ptr.is_null() {
        unsafe {
            sys::mlx_array_delete(out_ptr);
        }
    }
    Ok(None)
}

pub use self::dsa_flat_overlay_indexer_topk_lanes_cuda as nemochonk_dsa_flat_overlay_indexer_topk_lanes_cuda;
pub use self::dsa_flat_overlay_mqa_lanes_cuda as nemochonk_dsa_flat_overlay_mqa_lanes_cuda;

// ============================================================================
// 4. MoE: ClampedReLU2, Router, MXFP4 MoE Decode
// ============================================================================

/// Vectorized `bf16(max(0, round(scale * tanh(x / scale)))^2)`.
#[inline]
pub fn clamped_relu2(x: &MxArray, scale: f32, round_tanh_bf16: bool) -> Result<MxArray> {
    if native_gpu_active() {
        let raw =
            unsafe { sys::mlx_nemochonk_clamped_relu2(x.as_raw_ptr(), scale, round_tanh_bf16) };
        if !raw.is_null() {
            return MxArray::from_handle(raw, "nemochonk::clamped_relu2");
        }
    }
    let xf = x.astype(DType::Float32)?;
    let mut t = xf
        .div_scalar(f64::from(scale))?
        .clip(Some(-20.0), Some(20.0))?
        .tanh()?
        .mul_scalar(f64::from(scale))?;
    if round_tanh_bf16 {
        t = t.astype(DType::BFloat16)?.astype(DType::Float32)?;
    }
    let relu = t.maximum(&MxArray::scalar_float(0.0)?.astype(DType::Float32)?)?;
    relu.square()?.astype(DType::BFloat16)
}

/// Fused MoE router: sigmoid + `"score"`/`"logit"` bias + deterministic top-k
/// (smaller index wins ties) + unbiased renorm `* routed_scale`.
/// Returns `(indices [T, top_k] UInt32, weights [T, top_k] Float32)`.
#[inline]
pub fn moe_router(
    logits: &MxArray,
    bias: Option<&MxArray>,
    top_k: u32,
    routed_scale: f32,
    bias_in_logit_space: bool,
) -> Result<(MxArray, MxArray)> {
    if native_gpu_active() {
        let mut out_idx = std::ptr::null_mut();
        let mut out_w = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_nemochonk_moe_router(
                logits.as_raw_ptr(),
                bias.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                top_k,
                routed_scale,
                bias_in_logit_space,
                &mut out_idx,
                &mut out_w,
            )
        };
        if ok && !out_idx.is_null() && !out_w.is_null() {
            return Ok((
                MxArray::from_handle(out_idx, "nemochonk::moe_router:indices")?,
                MxArray::from_handle(out_w, "nemochonk::moe_router:weights")?,
            ));
        }
    }
    let t_dim = logits.shape_at(0)? as usize;
    let e_dim = logits.shape_at(1)? as usize;
    let k_u = top_k as usize;
    let l_vec = logits.astype(DType::Float32)?.to_float32_vec()?;
    let b_vec = match bias {
        Some(b) => Some(b.astype(DType::Float32)?.to_float32_vec()?),
        None => None,
    };
    let mut out_i = vec![0u32; t_dim * k_u];
    let mut out_w = vec![0.0f32; t_dim * k_u];
    for t in 0..t_dim {
        let mut items: Vec<(f32, usize, f32)> = Vec::with_capacity(e_dim);
        for e in 0..e_dim {
            let l = l_vec[t * e_dim + e];
            let p = 1.0f32 / (1.0f32 + (-l).exp());
            let bv = b_vec.as_ref().map_or(0.0, |v| v[e]);
            let sel = if bias_in_logit_space { l + bv } else { p + bv };
            items.push((sel, e, p));
        }
        items.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let sum_p: f32 = items.iter().take(k_u).map(|x| x.2).sum();
        for (slot, &(_, e, p)) in items.iter().take(k_u).enumerate() {
            out_i[t * k_u + slot] = e as u32;
            out_w[t * k_u + slot] = if sum_p > 0.0 {
                (p / sum_p) * routed_scale
            } else {
                0.0
            };
        }
    }
    Ok((
        MxArray::from_uint32(&out_i, &[t_dim as i64, k_u as i64])?,
        MxArray::from_float32(&out_w, &[t_dim as i64, k_u as i64])?,
    ))
}

/// Sanitize MoE `(indices, weights)` on fallback paths so out-of-range expert
/// IDs (`< 0` or `>= num_experts`) never reach `gather_qmm` and contribute
/// exact zero to the weighted combine (matching the native Metal kernels with
/// zero CPU sync).
fn sanitize_moe_routes(
    indices: &MxArray,
    weights: &MxArray,
    t_dim: i64,
    num_experts: i64,
) -> Result<(MxArray, MxArray, MxArray)> {
    if num_experts < 1 {
        return Err(Error::from_reason(format!(
            "nemochonk::mxfp4_moe: expected num_experts >= 1, got {num_experts}"
        )));
    }
    if indices.ndim()? != 2 || weights.ndim()? != 2 {
        return Err(Error::from_reason(
            "nemochonk::mxfp4_moe: indices and weights must be 2D [T, top_k]",
        ));
    }
    let top_k = indices.shape_at(1)?;
    if top_k < 1
        || indices.shape_at(0)? != t_dim
        || weights.shape_at(0)? != t_dim
        || weights.shape_at(1)? != top_k
    {
        return Err(Error::from_reason(
            "nemochonk::mxfp4_moe: indices/weights shape mismatch with z_in",
        ));
    }
    let (valid, safe_indices) = match indices.dtype()? {
        DType::Uint32 => {
            let e_u32 = u32::try_from(num_experts).map_err(|_| {
                Error::from_reason("nemochonk::mxfp4_moe: num_experts exceeds u32::MAX")
            })?;
            let zero_u32 = MxArray::from_uint32(&[0u32], &[])?;
            let e_bound = MxArray::from_uint32(&[e_u32], &[])?;
            let valid = indices.less(&e_bound)?;
            let safe_idx = valid.where_(indices, &zero_u32)?;
            (valid, safe_idx)
        }
        DType::Int32 => {
            let e_i32 = i32::try_from(num_experts).map_err(|_| {
                Error::from_reason("nemochonk::mxfp4_moe: num_experts exceeds i32::MAX")
            })?;
            let zero_i32 = MxArray::scalar_int(0)?;
            let e_bound = MxArray::scalar_int(e_i32)?;
            let valid = indices
                .greater_equal(&zero_i32)?
                .logical_and(&indices.less(&e_bound)?)?;
            let safe_idx = valid.where_(indices, &zero_i32)?.astype(DType::Uint32)?;
            (valid, safe_idx)
        }
        dt => {
            return Err(Error::from_reason(format!(
                "nemochonk::mxfp4_moe: indices must be UInt32 or Int32, got {dt:?}"
            )));
        }
    };
    let zero_f32 = MxArray::scalar_float(0.0)?;
    let safe_weights = valid.where_(&weights.astype(DType::Float32)?, &zero_f32)?;
    Ok((safe_indices, safe_weights, valid))
}

/// Validate that all four MXFP4 MoE expert weight/scale banks are 3D and share
/// the same nonzero expert count `dim(0) > 0` before dispatching to Metal or
/// the pure-MLX `gather_qmm` fallback.
#[inline]
fn validate_mxfp4_moe_expert_banks(
    w1_q: &MxArray,
    w1_s: &MxArray,
    w2_q: &MxArray,
    w2_s: &MxArray,
    fn_name: &str,
) -> Result<i64> {
    if w1_q.ndim()? != 3 || w1_s.ndim()? != 3 || w2_q.ndim()? != 3 || w2_s.ndim()? != 3 {
        return Err(Error::from_reason(format!(
            "{fn_name}: expected 3D expert banks (w1_q, w1_s, w2_q, w2_s)"
        )));
    }
    let e_w1q = w1_q.shape_at(0)?;
    let e_w1s = w1_s.shape_at(0)?;
    let e_w2q = w2_q.shape_at(0)?;
    let e_w2s = w2_s.shape_at(0)?;
    if e_w1q < 1 || e_w1s != e_w1q || e_w2q != e_w1q || e_w2s != e_w1q {
        return Err(Error::from_reason(format!(
            "{fn_name}: mismatched or empty expert bank counts (w1_q={e_w1q}, w1_s={e_w1s}, w2_q={e_w2q}, w2_s={e_w2s})"
        )));
    }
    Ok(e_w1q)
}

/// Fused MXFP4 latent MoE decode (`w1 + ClampedReLU2 + w2 + weighted combine + RMSNorm`).
/// Returns `z_normed [T, D_lat]` BF16.
#[allow(clippy::too_many_arguments)]
pub fn mxfp4_moe_decode(
    z_in: &MxArray,
    w1_q: &MxArray,
    w1_s: &MxArray,
    w2_q: &MxArray,
    w2_s: &MxArray,
    indices: &MxArray,
    weights: &MxArray,
    norm_w: &MxArray,
    clamp_scale: f32,
    norm_eps: f32,
    round_tanh_bf16: bool,
) -> Result<MxArray> {
    let num_experts =
        validate_mxfp4_moe_expert_banks(w1_q, w1_s, w2_q, w2_s, "nemochonk::mxfp4_moe_decode")?;
    if native_gpu_active() {
        let raw = unsafe {
            sys::mlx_nemochonk_mxfp4_moe_decode(
                z_in.as_raw_ptr(),
                w1_q.as_raw_ptr(),
                w1_s.as_raw_ptr(),
                w2_q.as_raw_ptr(),
                w2_s.as_raw_ptr(),
                indices.as_raw_ptr(),
                weights.as_raw_ptr(),
                norm_w.as_raw_ptr(),
                clamp_scale,
                norm_eps,
                round_tanh_bf16,
            )
        };
        if !raw.is_null() {
            return MxArray::from_handle(raw, "nemochonk::mxfp4_moe_decode");
        }
    }
    if z_in.ndim()? != 2 {
        return Err(Error::from_reason(
            "nemochonk::mxfp4_moe_decode: expected 2D z_in",
        ));
    }
    let t_dim = z_in.shape_at(0)?;
    let d_lat = z_in.shape_at(1)?;
    let (safe_indices, safe_weights, valid) =
        sanitize_moe_routes(indices, weights, t_dim, num_experts)?;
    let top_k = safe_indices.shape_at(1)?;
    let mode = c"mxfp4";
    // x_1: [T, 1, 1, D_lat] -> gather_qmm with rhs_indices [T, top_k] -> [T, top_k, 1, I_exp]
    let x1 = z_in.reshape(&[t_dim, 1, 1, d_lat])?;
    let h1_raw = unsafe {
        sys::mlx_gather_qmm(
            x1.as_raw_ptr(),
            w1_q.as_raw_ptr(),
            w1_s.as_raw_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            safe_indices.as_raw_ptr(),
            true,
            32,
            4,
            mode.as_ptr(),
            false,
        )
    };
    let h1 = MxArray::from_handle(h1_raw, "nemochonk::mxfp4_moe_decode:fallback_w1")?;
    let h_act = clamped_relu2(&h1, clamp_scale, round_tanh_bf16)?;
    let h2_raw = unsafe {
        sys::mlx_gather_qmm(
            h_act.as_raw_ptr(),
            w2_q.as_raw_ptr(),
            w2_s.as_raw_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            safe_indices.as_raw_ptr(),
            true,
            32,
            4,
            mode.as_ptr(),
            false,
        )
    };
    let h2 = MxArray::from_handle(h2_raw, "nemochonk::mxfp4_moe_decode:fallback_w2")?
        .reshape(&[t_dim, top_k, d_lat])?;
    let w3d = safe_weights.reshape(&[t_dim, top_k, 1])?;
    let valid_3d = valid.reshape(&[t_dim, top_k, 1])?;
    let zero_f32 = MxArray::scalar_float(0.0)?;
    let comb = valid_3d
        .where_(&h2.astype(DType::Float32)?.mul(&w3d)?, &zero_f32)?
        .sum(Some(&[1]), Some(false))?
        .astype(DType::BFloat16)?;
    let nw_bf16 = if norm_w.dtype()? == DType::BFloat16 {
        norm_w.clone()
    } else {
        norm_w.astype(DType::BFloat16)?
    };
    rms_norm_scaled(&comb, &nw_bf16, norm_eps)
}

/// GPU-grouped MXFP4 latent MoE (`T >= 2` deduplicates active expert reads across tokens
/// via GPU counting sort + MAX_TILE=4 indirect dispatch; `T == 1` uses the 2-dispatch decode path).
/// Returns `z_normed [T, D_lat]` BF16.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn mxfp4_moe_grouped(
    z_in: &MxArray,
    w1_q: &MxArray,
    w1_s: &MxArray,
    w2_q: &MxArray,
    w2_s: &MxArray,
    indices: &MxArray,
    weights: &MxArray,
    norm_w: &MxArray,
    clamp_scale: f32,
    norm_eps: f32,
    round_tanh_bf16: bool,
) -> Result<MxArray> {
    if cuda_kernels_available() {
        let _num_experts = validate_mxfp4_moe_expert_banks(
            w1_q,
            w1_s,
            w2_q,
            w2_s,
            "nemochonk::mxfp4_moe_grouped",
        )?;
        let raw = unsafe {
            sys::mlx_nemochonk_mxfp4_moe_grouped(
                z_in.as_raw_ptr(),
                w1_q.as_raw_ptr(),
                w1_s.as_raw_ptr(),
                w2_q.as_raw_ptr(),
                w2_s.as_raw_ptr(),
                indices.as_raw_ptr(),
                weights.as_raw_ptr(),
                norm_w.as_raw_ptr(),
                clamp_scale,
                norm_eps,
                round_tanh_bf16,
            )
        };
        if !raw.is_null() {
            return MxArray::from_handle(raw, "nemochonk::mxfp4_moe_grouped");
        }
    }
    mxfp4_moe_decode(
        z_in,
        w1_q,
        w1_s,
        w2_q,
        w2_s,
        indices,
        weights,
        norm_w,
        clamp_scale,
        norm_eps,
        round_tanh_bf16,
    )
}

/// Apple10 Metal 4 NAX grouped MXFP4 latent MoE prefill (5 dispatches, 0 CB budget,
/// adaptive BM=32/64, lossless BF16 weight staging, fused ClampedReLU2 and sorted combine+norm).
/// Falls back cleanly to `gather_sort + gather_qmm(mxfp4) + scatter_unsort` off Apple10 or on
/// off-contract shapes (`E > 1024`, `D_lat % 64 != 0`, `I_exp % 64 != 0`).
/// Returns `z_normed [T, D_lat]` BF16.
#[allow(clippy::too_many_arguments)]
pub fn mxfp4_moe_prefill(
    z_in: &MxArray,
    w1_q: &MxArray,
    w1_s: &MxArray,
    w2_q: &MxArray,
    w2_s: &MxArray,
    indices: &MxArray,
    weights: &MxArray,
    norm_w: &MxArray,
    clamp_scale: f32,
    norm_eps: f32,
    round_tanh_bf16: bool,
) -> Result<MxArray> {
    let num_experts =
        validate_mxfp4_moe_expert_banks(w1_q, w1_s, w2_q, w2_s, "nemochonk::mxfp4_moe_prefill")?;
    if native_gpu_active() {
        let raw = unsafe {
            sys::mlx_nemochonk_mxfp4_moe_prefill(
                z_in.as_raw_ptr(),
                w1_q.as_raw_ptr(),
                w1_s.as_raw_ptr(),
                w2_q.as_raw_ptr(),
                w2_s.as_raw_ptr(),
                indices.as_raw_ptr(),
                weights.as_raw_ptr(),
                norm_w.as_raw_ptr(),
                clamp_scale,
                norm_eps,
                round_tanh_bf16,
            )
        };
        if !raw.is_null() {
            return MxArray::from_handle(raw, "nemochonk::mxfp4_moe_prefill");
        }
    }
    if z_in.ndim()? != 2 {
        return Err(Error::from_reason(
            "nemochonk::mxfp4_moe_prefill: expected 2D z_in",
        ));
    }
    let t_dim = z_in.shape_at(0)?;
    let (safe_indices, safe_weights, valid) =
        sanitize_moe_routes(indices, weights, t_dim, num_experts)?;
    let top_k = safe_indices.shape_at(1)?;
    let mode = c"mxfp4";
    let sorted = gather_sort(z_in, &safe_indices)?;
    let h1_raw = unsafe {
        sys::mlx_gather_qmm(
            sorted.x_sorted.as_raw_ptr(),
            w1_q.as_raw_ptr(),
            w1_s.as_raw_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            sorted.idx_sorted.as_raw_ptr(),
            true,
            32,
            4,
            mode.as_ptr(),
            true,
        )
    };
    let h1 = MxArray::from_handle(h1_raw, "nemochonk::mxfp4_moe_prefill:fallback_w1")?;
    let h_act = clamped_relu2(&h1, clamp_scale, round_tanh_bf16)?;
    let h2_raw = unsafe {
        sys::mlx_gather_qmm(
            h_act.as_raw_ptr(),
            w2_q.as_raw_ptr(),
            w2_s.as_raw_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            sorted.idx_sorted.as_raw_ptr(),
            true,
            32,
            4,
            mode.as_ptr(),
            true,
        )
    };
    let h2_sorted = MxArray::from_handle(h2_raw, "nemochonk::mxfp4_moe_prefill:fallback_w2")?;
    let h2 =
        scatter_unsort(&h2_sorted, &sorted.inv_order, &[t_dim, top_k])?.squeeze(Some(&[-2]))?;
    let w3d = safe_weights.expand_dims(-1)?;
    let valid_3d = valid.expand_dims(-1)?;
    let zero_f32 = MxArray::scalar_float(0.0)?;
    let z_comb = valid_3d
        .where_(&h2.astype(DType::Float32)?.mul(&w3d)?, &zero_f32)?
        .sum(Some(&[1]), Some(false))?
        .astype(DType::BFloat16)?;
    let nw_bf16 = if norm_w.dtype()? == DType::BFloat16 {
        norm_w.clone()
    } else {
        norm_w.astype(DType::BFloat16)?
    };
    rms_norm_scaled(&z_comb, &nw_bf16, norm_eps)
}

// ============================================================================
// 5. Quantization & LM Head
// ============================================================================

/// GPU MXFP8 pack with exact power-of-2 `qscale_weight`:
/// - `w`: `[..., K]` BF16 or F32 (`K % 32 == 0`)
/// - `qscale_weight`: `[..., K/32]` F32
/// - Returns `(w_packed [..., K/4] UInt32, e8m0_scales [..., K/32] UInt8)`.
#[inline]
pub fn mxfp8_pack_with_scale(w: &MxArray, qscale_weight: &MxArray) -> Result<(MxArray, MxArray)> {
    if native_gpu_active() {
        let mut out_packed = std::ptr::null_mut();
        let mut out_scales = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_nemochonk_mxfp8_pack_with_scale(
                w.as_raw_ptr(),
                qscale_weight.as_raw_ptr(),
                &mut out_packed,
                &mut out_scales,
            )
        };
        if ok && !out_packed.is_null() && !out_scales.is_null() {
            return Ok((
                MxArray::from_handle(out_packed, "nemochonk::mxfp8_pack_with_scale:packed")?,
                MxArray::from_handle(out_scales, "nemochonk::mxfp8_pack_with_scale:scales")?,
            ));
        }
    }
    let shape = w.shape()?.to_vec();
    let ndim = shape.len();
    if ndim < 2 {
        return Err(Error::from_reason(
            "nemochonk::mxfp8_pack_with_scale: expected rank >= 2",
        ));
    }
    let k = shape[ndim - 1] as usize;
    if k < 32 || !k.is_multiple_of(32) {
        return Err(Error::from_reason(format!(
            "nemochonk::mxfp8_pack_with_scale: K={k} must be a positive multiple of 32"
        )));
    }
    let w_f32 = w.astype(DType::Float32)?.to_float32_vec()?;
    let qs_f32 = qscale_weight.astype(DType::Float32)?.to_float32_vec()?;
    let n_groups = w_f32.len() / 32;
    let mut packed = vec![0u32; w_f32.len() / 4];
    let mut scales = vec![0u8; n_groups];
    let min_scale = f32::from_bits(0x0040_0000);
    for g in 0..n_groups {
        let s = qs_f32[g];
        let (sb, s_eff) = if !s.is_finite() {
            (0xFFu8, 0.0f32)
        } else if s <= 0.0 {
            (0x00u8, 0.0f32)
        } else if s <= min_scale {
            (0x00u8, min_scale)
        } else {
            let exp_byte = ((s.to_bits() >> 23) & 0xFF).min(0xFE);
            (exp_byte as u8, f32::from_bits(exp_byte << 23))
        };
        scales[g] = sb;
        for c in 0..8 {
            let base = g * 32 + c * 4;
            let mut word = 0u32;
            if s_eff > 0.0 {
                let inv_s = 1.0 / s_eff;
                for j in 0..4 {
                    let b = e4m3_encode_host((w_f32[base + j] * inv_s).clamp(-448.0, 448.0));
                    word |= u32::from(b) << (j * 8);
                }
            }
            packed[g * 8 + c] = word;
        }
    }
    let mut wp_shape = shape.clone();
    wp_shape[ndim - 1] = (k / 4) as i64;
    let mut sc_shape = shape;
    sc_shape[ndim - 1] = (k / 32) as i64;
    Ok((
        MxArray::from_uint32(&packed, &wp_shape)?,
        MxArray::from_uint8(&scales, &sc_shape)?,
    ))
}

/// Single-dispatch GPU MXFP8 quantization (`w [..., K]` BF16/F32 -> `(w_u32 [..., K/4] U32, s_u8 [..., K/32] U8)`),
/// computing per-32 upward-pow2 UE8M0 scales and E4M3FN packed bytes.
#[inline]
pub fn mxfp8_quantize(w: &MxArray) -> Result<(MxArray, MxArray)> {
    if native_gpu_active() {
        let mut out_packed = std::ptr::null_mut();
        let mut out_scales = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_nemochonk_mxfp8_quantize(w.as_raw_ptr(), &mut out_packed, &mut out_scales)
        };
        if ok && !out_packed.is_null() && !out_scales.is_null() {
            return Ok((
                MxArray::from_handle(out_packed, "nemochonk::mxfp8_quantize:packed")?,
                MxArray::from_handle(out_scales, "nemochonk::mxfp8_quantize:scales")?,
            ));
        }
    }
    let shape = w.shape()?.to_vec();
    let ndim = shape.len();
    if ndim < 2 {
        return Err(Error::from_reason(
            "nemochonk::mxfp8_quantize: expected rank >= 2",
        ));
    }
    let k = shape[ndim - 1] as usize;
    if k < 32 || !k.is_multiple_of(32) {
        return Err(Error::from_reason(format!(
            "nemochonk::mxfp8_quantize: K={k} must be a positive multiple of 32"
        )));
    }
    let w_f32 = w.astype(DType::Float32)?.to_float32_vec()?;
    let n_groups = w_f32.len() / 32;
    let mut packed = vec![0u32; w_f32.len() / 4];
    let mut scales = vec![0u8; n_groups];
    let min_scale = f32::from_bits(0x0040_0000);
    for g in 0..n_groups {
        let g_slice = &w_f32[g * 32..(g + 1) * 32];
        let mut amax = 0.0f32;
        for &v in g_slice {
            amax = amax.max(v.abs());
        }
        let s_eff = if amax.is_nan() || amax <= 0.0 {
            0.0
        } else {
            ue8m0_ceil_host(amax / 448.0)
        };
        let sb = if s_eff <= 0.0 || s_eff <= min_scale {
            0x00u8
        } else {
            ((s_eff.to_bits() >> 23) & 0xFF).min(0xFE) as u8
        };
        scales[g] = sb;
        for c in 0..8 {
            let base = g * 32 + c * 4;
            let mut word = 0u32;
            if s_eff > 0.0 {
                let inv_s = 1.0 / s_eff;
                for j in 0..4 {
                    let b = e4m3_encode_host((w_f32[base + j] * inv_s).clamp(-448.0, 448.0));
                    word |= u32::from(b) << (j * 8);
                }
            }
            packed[g * 8 + c] = word;
        }
    }
    let mut wp_shape = shape.clone();
    wp_shape[ndim - 1] = (k / 4) as i64;
    let mut sc_shape = shape;
    sc_shape[ndim - 1] = (k / 32) as i64;
    Ok((
        MxArray::from_uint32(&packed, &wp_shape)?,
        MxArray::from_uint8(&scales, &sc_shape)?,
    ))
}

/// AOT resident-budget BF16 linear (`x [..., K] BF16`, `w [N, K] BF16`, budget=0 on `w`):
/// - Metal `M == 1..=3`: dispatches AOT `nemochonk_bf16_linear_{m1,simd}` (with fused
///   `ClampedReLU2` epilogue, 0 CB budget, bit-exact across `M = 1..=3`).
/// - Metal `M >= 4`: routes directly to MLX native Steel NAX GEMM
///   (`x.matmul(&w.transpose(None)?)`) + optional `clamped_relu2(..., false)`.
/// - CUDA `M == 1..=8`: dispatches `nc_bf16_u4` streaming `uint4` (with fused `ClampedReLU2`).
/// - CUDA `M == 9..=24`: dispatches single-pass `nc_bf16_few_mma` (`m16n8k16` TC MMA, 1× weight
///   read, with fused `ClampedReLU2`).
/// - CUDA `M >= 25`: routes directly to cuBLASLt (`x.matmul(&w.transpose(None)?)`)
///   + optional `clamped_relu2(..., false)`.
///
/// Returns `[..., N]` BF16.
#[inline]
pub fn bf16_linear(x: &MxArray, w: &MxArray, clamp_relu2_scale: f32) -> Result<MxArray> {
    let backend = active_backend();
    let is_metal = backend == ActiveBackend::MetalGpu;
    let is_cuda_native = backend == ActiveBackend::CudaGpu && cuda_kernels_available();
    if is_metal || is_cuda_native {
        let x_ndim = x.ndim()?;
        if x_ndim >= 2
            && w.ndim()? == 2
            && x.dtype()? == DType::BFloat16
            && w.dtype()? == DType::BFloat16
        {
            let k = x.shape_at(x_ndim - 1)? as usize;
            let total = x.size()? as usize;
            let m = total.checked_div(k).unwrap_or(0);
            let matmul_min_m = if is_metal { 4 } else { 25 };
            if m >= matmul_min_m {
                let y = x.matmul(&w.transpose(None)?)?;
                return if clamp_relu2_scale > 0.0 {
                    clamped_relu2(&y, clamp_relu2_scale, false)
                } else {
                    Ok(y)
                };
            }
        }
        let raw = unsafe {
            sys::mlx_nemochonk_bf16_linear(x.as_raw_ptr(), w.as_raw_ptr(), clamp_relu2_scale)
        };
        if !raw.is_null() {
            return MxArray::from_handle(raw, "nemochonk::bf16_linear");
        }
    }
    let y = x
        .astype(DType::Float32)?
        .matmul(&w.astype(DType::Float32)?.transpose(Some(&[1, 0]))?)?
        .astype(DType::BFloat16)?;
    if clamp_relu2_scale > 0.0 {
        clamped_relu2(&y, clamp_relu2_scale, false)
    } else {
        Ok(y)
    }
}

/// Split-output BF16 linear (`x [..., K]` BF16, `w [N, K]` BF16, `1 <= split_n < N`, budget=0 on `w`):
/// computes `(x @ w[0..split_n]^T, x @ w[split_n..N]^T)`:
/// - Metal (all `M`): single AOT dispatch (`M == 1` uint4 GEMV, `M == 2..=3` SIMD,
///   `M == 4..=32` Apple10 NAX split-K, `M > 32` Apple10 NAX BM=64/BN=64).
/// - CUDA `M <= 8`: single fused `sys::mlx_nemochonk_bf16_linear_split2` (`nc_bf16_u4`).
/// - CUDA `M == 9..=24`: single fused `sys::mlx_nemochonk_bf16_linear_split2` (`nc_bf16_few_mma`,
///   single-pass `m16n8k16` TC MMA, 1× weight read, bit-exact with `bf16_linear`).
/// - CUDA `M >= 25`: two contiguous cuBLASLt matmuls on zero-copy dim-0 views `w[0..split_n]`
///   and `w[split_n..N]` (full Blackwell Tensor Core throughput for prefill).
///
/// Returns contiguous `([..., split_n], [..., N - split_n])` BF16.
#[inline]
pub fn bf16_linear_split2(x: &MxArray, w: &MxArray, split_n: usize) -> Result<(MxArray, MxArray)> {
    if w.ndim()? != 2 {
        return Err(Error::from_reason(
            "nemochonk::bf16_linear_split2: expected 2D weight matrix w [N, K]",
        ));
    }
    let n = w.shape_at(0)? as usize;
    if split_n == 0 || split_n >= n {
        return Err(Error::from_reason(format!(
            "nemochonk::bf16_linear_split2: split_n={split_n} out of range 1..{n}"
        )));
    }
    let split_n_u32 = u32::try_from(split_n).map_err(|_| {
        Error::from_reason(format!(
            "nemochonk::bf16_linear_split2: split_n={split_n} overflows u32"
        ))
    })?;
    if cuda_kernels_available() {
        let x_ndim = x.ndim()?;
        if x_ndim >= 2 && x.dtype()? == DType::BFloat16 && w.dtype()? == DType::BFloat16 {
            let k = x.shape_at(x_ndim - 1)? as usize;
            let m = (x.size()? as usize).checked_div(k).unwrap_or(0);
            if m >= 25 {
                let split_i64 = split_n as i64;
                let w0 = w.slice_axis(0, 0, split_i64)?;
                let w1 = w.slice_axis(0, split_i64, n as i64)?;
                return Ok((
                    x.matmul(&w0.transpose(None)?)?,
                    x.matmul(&w1.transpose(None)?)?,
                ));
            }
        }
    }
    if native_gpu_active() {
        let mut out0 = std::ptr::null_mut();
        let mut out1 = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_nemochonk_bf16_linear_split2(
                x.as_raw_ptr(),
                w.as_raw_ptr(),
                split_n_u32,
                &mut out0,
                &mut out1,
            )
        };
        if ok && !out0.is_null() && !out1.is_null() {
            return Ok((
                MxArray::from_handle(out0, "nemochonk::bf16_linear_split2:out0")?,
                MxArray::from_handle(out1, "nemochonk::bf16_linear_split2:out1")?,
            ));
        }
    }
    let split_i64 = split_n as i64;
    let w0 = w.slice_axis(0, 0, split_i64)?;
    let w1 = w.slice_axis(0, split_i64, n as i64)?;
    Ok((bf16_linear(x, &w0, 0.0)?, bf16_linear(x, &w1, 0.0)?))
}

/// Resident-budget MXFP8 linear (`x [..., K]` BF16, `w_u32 [N, K/4]` U32,
/// `s_u8 [N, K/32]` U8) with optional pre-swizzled 128×4 cuBLASLt scales and
/// optional `ClampedReLU2` epilogue (`clamp_relu2_scale > 0.0`, `round_tanh_bf16 = false`):
/// - Metal `M == 1..=5`: dispatches AOT `nemochonk_mxfp8_linear_{m1,simd}` (0 CB budget, fused
///   `ClampedReLU2` epilogue, faster than MLX `quantized_matmul`).
/// - Metal `M >= 6`: routes directly to MLX native `quantized_matmul(..., mode="mxfp8")`
///   + optional `clamped_relu2(..., false)`.
/// - CUDA `M == 1..=8`: dispatches `nc_mxfp8_linear_u4` streaming `uint4` with fused `ClampedReLU2`.
/// - CUDA `M == 9..=32`: dispatches `sys::mlx_nemochonk_mxfp8_linear` -> `Mxfp8FewCuda`
///   (`mxfp8_few_mma`, 2-stage BK=256 TC MMA + Split-K) with fused `ClampedReLU2` epilogue.
/// - CUDA `M >= 33`:
///   - When `clamp_relu2_scale > 0.0 && (m < 128 || swizzled_scales.is_none())`: dispatches
///     directly to `sys::mlx_nemochonk_mxfp8_linear` (`Mxfp8PrefillCuda` with fused
///     `ClampedReLU2` epilogue in 1 kernel).
///   - Otherwise (`clamp_relu2_scale == 0.0` or `m >= 128 && swizzled_scales.is_some()`):
///     routes to `mlx_mxfp8_prefill_cuda(..., mode=Auto)` (Blackwell native FP8×FP8
///     `cublasLtMatmul` with `swizzled_scales` at `M >= 128`) + optional `clamped_relu2`.
///
/// Falls back cleanly to `sys::mlx_nemochonk_mxfp8_linear` / `mlx_quantized_matmul` if null.
///
/// Returns `[..., N]` BF16.
#[inline]
pub fn mxfp8_linear_with_swizzled_scales(
    x: &MxArray,
    w_u32: &MxArray,
    s_u8: &MxArray,
    swizzled_scales: Option<&MxArray>,
    clamp_relu2_scale: f32,
) -> Result<MxArray> {
    let backend = active_backend();
    if backend == ActiveBackend::CudaGpu && cuda_kernels_available() {
        let x_ndim = x.ndim()?;
        if x_ndim >= 2 && x.dtype()? == DType::BFloat16 {
            let k = x.shape_at(x_ndim - 1)? as usize;
            if k >= 32 && k.is_multiple_of(32) {
                let m = (x.size()? as usize) / k;
                let use_fused_clamp_prefill =
                    clamp_relu2_scale > 0.0 && (m < 128 || swizzled_scales.is_none());
                if m >= 33 && !use_fused_clamp_prefill {
                    let mode = if swizzled_scales.is_some() {
                        crate::kernels::linear::Mxfp8PrefillMode::Auto
                    } else {
                        crate::kernels::linear::Mxfp8PrefillMode::Bf16Tc
                    };
                    if let Some(y) = crate::kernels::linear::mxfp8_prefill(
                        x,
                        w_u32,
                        s_u8,
                        swizzled_scales,
                        mode,
                    )? {
                        return if clamp_relu2_scale > 0.0 {
                            clamped_relu2(&y, clamp_relu2_scale, false)
                        } else {
                            Ok(y)
                        };
                    }
                }
            }
        }
        let raw = unsafe {
            sys::mlx_nemochonk_mxfp8_linear(
                x.as_raw_ptr(),
                w_u32.as_raw_ptr(),
                s_u8.as_raw_ptr(),
                clamp_relu2_scale,
            )
        };
        if !raw.is_null() {
            return MxArray::from_handle(raw, "nemochonk::mxfp8_linear");
        }
    } else if backend == ActiveBackend::MetalGpu {
        let x_ndim = x.ndim()?;
        let use_native = if x_ndim >= 2 && x.dtype()? == DType::BFloat16 {
            let k = x.shape_at(x_ndim - 1)? as usize;
            let m = (x.size()? as usize).checked_div(k).unwrap_or(0);
            (1..=5).contains(&m)
        } else {
            false
        };
        if use_native {
            let raw = unsafe {
                sys::mlx_nemochonk_mxfp8_linear(
                    x.as_raw_ptr(),
                    w_u32.as_raw_ptr(),
                    s_u8.as_raw_ptr(),
                    clamp_relu2_scale,
                )
            };
            if !raw.is_null() {
                return MxArray::from_handle(raw, "nemochonk::mxfp8_linear");
            }
        }
    }
    let mode = c"mxfp8";
    let raw = unsafe {
        sys::mlx_quantized_matmul(
            x.as_raw_ptr(),
            w_u32.as_raw_ptr(),
            s_u8.as_raw_ptr(),
            std::ptr::null_mut(),
            true,
            32,
            8,
            mode.as_ptr(),
        )
    };
    let y = MxArray::from_handle(raw, "nemochonk::mxfp8_linear:qmm")?;
    if clamp_relu2_scale > 0.0 {
        clamped_relu2(&y, clamp_relu2_scale, false)
    } else {
        Ok(y)
    }
}

/// Resident-budget MXFP8 linear (`x [..., K]` BF16, `w_u32 [N, K/4]` U32,
/// `s_u8 [N, K/32]` U8) with optional `ClampedReLU2` epilogue (`clamp_relu2_scale > 0.0`,
/// `round_tanh_bf16 = false`). Returns `[..., N]` BF16.
#[inline]
pub fn mxfp8_linear(
    x: &MxArray,
    w_u32: &MxArray,
    s_u8: &MxArray,
    clamp_relu2_scale: f32,
) -> Result<MxArray> {
    mxfp8_linear_with_swizzled_scales(x, w_u32, s_u8, None, clamp_relu2_scale)
}

/// MXFP8 linear + `ClampedReLU2(clamp_scale, round_bf16=false)` (`M <= 5` fused AOT kernel,
/// `M >= 6` MLX native `quantized_matmul(mxfp8)` + `clamped_relu2`). Returns `[..., N]` BF16.
#[inline]
pub fn mxfp8_linear_clamped_relu2(
    x: &MxArray,
    w_u32: &MxArray,
    s_u8: &MxArray,
    clamp_scale: f32,
) -> Result<MxArray> {
    mxfp8_linear(x, w_u32, s_u8, clamp_scale)
}

/// BF16 x BF16 -> FP32 LM head (`M == 1` 2x unrolled, `M == 2..3` SIMD, `M >= 4` Metal 4 NAX),
/// zero FP32 weight copy.
#[inline]
pub fn lm_head_f32(x: &MxArray, w: &MxArray) -> Result<MxArray> {
    if native_gpu_active() {
        let raw = unsafe { sys::mlx_nemochonk_lm_head_f32(x.as_raw_ptr(), w.as_raw_ptr()) };
        if !raw.is_null() {
            return MxArray::from_handle(raw, "nemochonk::lm_head_f32");
        }
    }
    x.astype(DType::Float32)?
        .matmul(&w.astype(DType::Float32)?.transpose(Some(&[1, 0]))?)
}

/// 2-stage GPU LM-head argmax (`x [..., K] BF16`, `w [V, K] BF16` -> `[...]` Int32):
/// 100% bit-exact with `argmax(lm_head_f32(x, w))` (breaking ties toward smaller vocab index).
#[inline]
pub fn lm_head_argmax(x: &MxArray, w: &MxArray) -> Result<MxArray> {
    if native_gpu_active() {
        let raw = unsafe { sys::mlx_nemochonk_lm_head_argmax(x.as_raw_ptr(), w.as_raw_ptr()) };
        if !raw.is_null() {
            return MxArray::from_handle(raw, "nemochonk::lm_head_argmax");
        }
    }
    let logits = lm_head_f32(x, w)?;
    logits.argmax(-1, Some(false))?.astype(DType::Int32)
}

/// 2-stage GPU MXFP8 LM-head argmax (`x [..., K] BF16`, `w_u32 [V, K/4] U32`, `s_u8 [V, K/32] U8`
/// -> `[...]` Int32) for MTP draft steps.
#[inline]
pub fn mxfp8_lm_head_argmax(x: &MxArray, w_u32: &MxArray, s_u8: &MxArray) -> Result<MxArray> {
    if native_gpu_active() {
        let raw = unsafe {
            sys::mlx_nemochonk_mxfp8_lm_head_argmax(
                x.as_raw_ptr(),
                w_u32.as_raw_ptr(),
                s_u8.as_raw_ptr(),
            )
        };
        if !raw.is_null() {
            return MxArray::from_handle(raw, "nemochonk::mxfp8_lm_head_argmax");
        }
    }
    let x_shape = x.shape()?.to_vec();
    let ndim = x_shape.len();
    let k = x_shape[ndim - 1] as usize;
    let m = (x.size()? as usize) / k;
    let v = w_u32.shape_at(0)? as usize;
    let x_f32 = x.astype(DType::Float32)?.to_float32_vec()?;
    let w_packed = w_u32.to_uint32()?;
    let s_bytes = s_u8.to_uint8()?;
    let n_groups = k / 32;
    let mut ids = vec![0i32; m];
    for row in 0..m {
        let x_row = &x_f32[row * k..(row + 1) * k];
        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = 0i32;
        for vocab in 0..v {
            let mut acc = 0.0f32;
            for g in 0..n_groups {
                let sb = s_bytes[vocab * n_groups + g];
                let sc = if sb == 0 {
                    f32::from_bits(0x0040_0000)
                } else if sb == 0xFF {
                    0.0
                } else {
                    f32::from_bits(u32::from(sb) << 23)
                };
                let mut gacc = 0.0f32;
                for c in 0..8 {
                    let word = w_packed[vocab * (k / 4) + g * 8 + c];
                    let base = g * 32 + c * 4;
                    for j in 0..4 {
                        let byte = ((word >> (j * 8)) & 0xFF) as u8;
                        gacc += e4m3_decode_host(byte) * x_row[base + j];
                    }
                }
                acc += sc * gacc;
            }
            if acc > best_v {
                best_v = acc;
                best_i = vocab as i32;
            }
        }
        ids[row] = best_i;
    }
    let out_shape = &x_shape[..ndim - 1];
    MxArray::from_int32(&ids, out_shape)
}

/// Single-dispatch AOT per-128 E4M3FN + upward-pow2 UE8M0 round-trip:
/// `x [..., 128]` (BF16 on Metal fast path, or any float dtype via fallback) -> `[..., 128]` BF16.
#[inline]
pub fn fp8_roundtrip_128(x: &MxArray) -> Result<MxArray> {
    let shape = x.shape()?.to_vec();
    let ndim = shape.len();
    if ndim < 1 || shape[ndim - 1] != 128 {
        return Err(Error::from_reason(format!(
            "nemochonk::fp8_roundtrip_128: expected last dim 128, got shape {shape:?}"
        )));
    }
    if x.size()? == 0 {
        return x.astype(DType::BFloat16);
    }
    if native_gpu_active() && x.dtype()? == DType::BFloat16 {
        let raw = unsafe { sys::mlx_nemochonk_fp8_roundtrip_128(x.as_raw_ptr()) };
        if !raw.is_null() {
            return MxArray::from_handle(raw, "nemochonk::fp8_roundtrip_128");
        }
    }
    let mut vals = x.astype(DType::Float32)?.to_float32_vec()?;
    for row in vals.as_chunks_mut::<128>().0 {
        fp8_roundtrip_128_host(row);
    }
    MxArray::from_float32(&vals, &shape)?.astype(DType::BFloat16)
}

/// Single-dispatch per-128 E4M3FN + upward-pow2 UE8M0 quantization:
/// `x [..., 128]` -> `(q [..., 128] UInt8, scales [..., 1] UInt8)`.
#[inline]
pub fn fp8_quantize_128(x: &MxArray) -> Result<(MxArray, MxArray)> {
    let shape = x.shape()?.to_vec();
    let ndim = shape.len();
    if ndim < 1 || shape[ndim - 1] != 128 {
        return Err(Error::from_reason(format!(
            "nemochonk::fp8_quantize_128: expected last dim 128, got shape {shape:?}"
        )));
    }
    let mut scale_shape = shape.clone();
    scale_shape[ndim - 1] = 1;
    if x.size()? == 0 {
        return Ok((
            MxArray::zeros(&shape, Some(DType::Uint8))?,
            MxArray::zeros(&scale_shape, Some(DType::Uint8))?,
        ));
    }
    if cuda_kernels_available() {
        let mut out_q = std::ptr::null_mut();
        let mut out_s = std::ptr::null_mut();
        let ok =
            unsafe { sys::mlx_nemochonk_fp8_quantize_128(x.as_raw_ptr(), &mut out_q, &mut out_s) };
        if ok && !out_q.is_null() && !out_s.is_null() {
            return Ok((
                MxArray::from_handle(out_q, "nemochonk::fp8_quantize_128:q")?,
                MxArray::from_handle(out_s, "nemochonk::fp8_quantize_128:scales")?,
            ));
        }
    }
    let vals = x.astype(DType::Float32)?.to_float32_vec()?;
    let n_rows = vals.len() / 128;
    let mut q_u8 = vec![0u8; vals.len()];
    let mut s_u8 = vec![0u8; n_rows];
    for r in 0..n_rows {
        s_u8[r] = fp8_quantize_128_row_host(
            &vals[r * 128..(r + 1) * 128],
            &mut q_u8[r * 128..(r + 1) * 128],
        );
    }
    Ok((
        MxArray::from_uint8(&q_u8, &shape)?,
        MxArray::from_uint8(&s_u8, &scale_shape)?,
    ))
}

#[inline]
fn fp4_e2m1_encode_host(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7;
    }
    let sign_bit: u8 = if x.is_sign_negative() { 0x8 } else { 0x0 };
    let a = x.abs();
    let mag: u8 = if a > 5.0 {
        0x7
    } else if a >= 3.5 {
        0x6
    } else if a > 2.5 {
        0x5
    } else if a >= 1.75 {
        0x4
    } else if a > 1.25 {
        0x3
    } else if a >= 0.75 {
        0x2
    } else if a > 0.25 {
        0x1
    } else {
        0x0
    };
    mag | sign_bit
}

#[inline]
fn fp4_e2m1_decode_host(nibble: u8) -> f32 {
    const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mag = LUT[(nibble & 0x7) as usize];
    if (nibble & 0x8) != 0 { -mag } else { mag }
}

#[inline]
fn e8m0_decode_host(sb: u8) -> f32 {
    if sb == 0 {
        f32::from_bits(0x0040_0000)
    } else if sb == 0xFF {
        f32::NAN
    } else {
        f32::from_bits(u32::from(sb) << 23)
    }
}

/// Single-dispatch GPU OCP MXFP4 quantization (`w [..., K]` BF16/F32, `K % 32 == 0`):
/// returns `(w_q [..., K/2] UInt8, w_s [..., K/32] UInt8)` with upward-pow2 UE8M0 group-32 scales
/// and round-to-nearest-even E2M1 nibbles (2 nibbles/byte, low nibble = even index).
#[inline]
pub fn quantize_mxfp4_lm_head(w: &MxArray) -> Result<(MxArray, MxArray)> {
    let shape = w.shape()?.to_vec();
    let ndim = shape.len();
    if ndim < 2 {
        return Err(Error::from_reason(
            "nemochonk::quantize_mxfp4_lm_head: expected rank >= 2",
        ));
    }
    let k = shape[ndim - 1] as usize;
    if k < 32 || !k.is_multiple_of(32) {
        return Err(Error::from_reason(format!(
            "nemochonk::quantize_mxfp4_lm_head: K={k} must be a positive multiple of 32"
        )));
    }
    if native_gpu_active() {
        let mut out_packed = std::ptr::null_mut();
        let mut out_scales = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_nemochonk_mxfp4_quantize(w.as_raw_ptr(), &mut out_packed, &mut out_scales)
        };
        if ok && !out_packed.is_null() && !out_scales.is_null() {
            return Ok((
                MxArray::from_handle(out_packed, "nemochonk::quantize_mxfp4_lm_head:packed")?,
                MxArray::from_handle(out_scales, "nemochonk::quantize_mxfp4_lm_head:scales")?,
            ));
        }
    }
    let w_f32 = w.astype(DType::Float32)?.to_float32_vec()?;
    let n_groups = w_f32.len() / 32;
    let mut packed = vec![0u8; w_f32.len() / 2];
    let mut scales = vec![0u8; n_groups];
    let min_scale = f32::from_bits(0x0040_0000);
    for g in 0..n_groups {
        let g_slice = &w_f32[g * 32..(g + 1) * 32];
        let mut amax = 0.0f32;
        for &v in g_slice {
            amax = amax.max(v.abs());
        }
        let s_eff = if amax.is_nan() || amax <= 0.0 {
            0.0
        } else {
            ue8m0_ceil_host(amax / 6.0)
        };
        let sb = if s_eff <= 0.0 || s_eff <= min_scale {
            0x00u8
        } else {
            ((s_eff.to_bits() >> 23) & 0xFF).min(0xFE) as u8
        };
        scales[g] = sb;
        if s_eff > 0.0 {
            let inv_s = 1.0 / s_eff;
            for b in 0..16 {
                let lo = fp4_e2m1_encode_host(g_slice[b * 2] * inv_s);
                let hi = fp4_e2m1_encode_host(g_slice[b * 2 + 1] * inv_s);
                packed[g * 16 + b] = lo | (hi << 4);
            }
        }
    }
    let mut wp_shape = shape.clone();
    wp_shape[ndim - 1] = (k / 2) as i64;
    let mut sc_shape = shape;
    sc_shape[ndim - 1] = (k / 32) as i64;
    Ok((
        MxArray::from_uint8(&packed, &wp_shape)?,
        MxArray::from_uint8(&scales, &sc_shape)?,
    ))
}

fn validate_mxfp4_lm_head_inputs(
    x: &MxArray,
    w_q: &MxArray,
    w_s: &MxArray,
    fn_name: &str,
) -> Result<(Vec<i64>, usize, usize, usize)> {
    let x_shape = x.shape()?.to_vec();
    let ndim = x_shape.len();
    if ndim < 2 {
        return Err(Error::from_reason(format!(
            "{fn_name}: expected x rank >= 2, got {ndim}"
        )));
    }
    if w_q.ndim()? != 2 || w_s.ndim()? != 2 {
        return Err(Error::from_reason(format!(
            "{fn_name}: expected 2D w_q and w_s"
        )));
    }
    let k = x_shape[ndim - 1] as usize;
    let v = w_q.shape_at(0)? as usize;
    if k < 32
        || !k.is_multiple_of(32)
        || v < 1
        || w_q.shape_at(1)? as usize != k / 2
        || w_s.shape_at(0)? as usize != v
        || w_s.shape_at(1)? as usize != k / 32
    {
        return Err(Error::from_reason(format!(
            "{fn_name}: shape mismatch for K={k}, V={v}"
        )));
    }
    let total = x.size()? as usize;
    if total == 0 {
        return Err(Error::from_reason(format!("{fn_name}: empty x input")));
    }
    let m = total / k;
    Ok((x_shape, m, v, k))
}

#[inline]
fn mxfp4_dot_row_host(x_row: &[f32], wq_row: &[u8], ws_row: &[u8], n_groups: usize) -> f32 {
    let mut acc = 0.0f32;
    for g in 0..n_groups {
        let sc = e8m0_decode_host(ws_row[g]);
        let mut gacc = 0.0f32;
        let x_g = &x_row[g * 32..(g + 1) * 32];
        let w_g = &wq_row[g * 16..(g + 1) * 16];
        for b in 0..16 {
            let byte = w_g[b];
            gacc += fp4_e2m1_decode_host(byte & 0x0F) * x_g[b * 2];
            gacc += fp4_e2m1_decode_host(byte >> 4) * x_g[b * 2 + 1];
        }
        acc += sc * gacc;
    }
    acc
}

/// 2-stage GPU MXFP4 LM-head argmax (`x [..., K]` BF16, `w_q [V, K/2]` U8, `w_s [V, K/32]` U8
/// -> `[...]` Int32) with zero `[M, V]` logits DRAM write.
#[inline]
pub fn mxfp4_lm_head_argmax(x: &MxArray, w_q: &MxArray, w_s: &MxArray) -> Result<MxArray> {
    let (x_shape, m, v, k) =
        validate_mxfp4_lm_head_inputs(x, w_q, w_s, "nemochonk::mxfp4_lm_head_argmax")?;
    if native_gpu_active() {
        let raw = unsafe {
            sys::mlx_nemochonk_mxfp4_lm_head_argmax(
                x.as_raw_ptr(),
                w_q.as_raw_ptr(),
                w_s.as_raw_ptr(),
            )
        };
        if !raw.is_null() {
            return MxArray::from_handle(raw, "nemochonk::mxfp4_lm_head_argmax");
        }
    }
    let x_f32 = x.astype(DType::Float32)?.to_float32_vec()?;
    let w_bytes = w_q.to_uint8()?;
    let s_bytes = w_s.to_uint8()?;
    let n_groups = k / 32;
    let w_row_stride = k / 2;
    let mut ids = vec![0i32; m];
    for row in 0..m {
        let x_row = &x_f32[row * k..(row + 1) * k];
        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = -1i32;
        for vocab in 0..v {
            let dot = mxfp4_dot_row_host(
                x_row,
                &w_bytes[vocab * w_row_stride..(vocab + 1) * w_row_stride],
                &s_bytes[vocab * n_groups..(vocab + 1) * n_groups],
                n_groups,
            );
            let vi = vocab as i32;
            if best_i < 0 || dot > best_v || (dot == best_v && vi < best_i) {
                best_v = dot;
                best_i = vi;
            }
        }
        ids[row] = best_i;
    }
    let out_shape = &x_shape[..x_shape.len() - 1];
    MxArray::from_int32(&ids, out_shape)
}

/// 2-stage fused GPU MXFP4 LM-head top-16 + NaN check (`x [..., K]` BF16, `w_q [V, K/2]` U8,
/// `w_s [V, K/32]` U8): zero `[M, V]` logits DRAM write!
/// Returns `(top16_ids [..., 16] I32, top16_vals [..., 16] F32, no_nan [...] Bool)` in
/// ascending order (index 15 is largest / argmax, smaller vocab ID wins ties, exact match to `dflash2::topk16`).
#[inline]
pub fn mxfp4_lm_head_topk16(
    x: &MxArray,
    w_q: &MxArray,
    w_s: &MxArray,
) -> Result<(MxArray, MxArray, MxArray)> {
    let (x_shape, m, v, k) =
        validate_mxfp4_lm_head_inputs(x, w_q, w_s, "nemochonk::mxfp4_lm_head_topk16")?;
    if native_gpu_active() {
        let mut out_ids = std::ptr::null_mut();
        let mut out_vals = std::ptr::null_mut();
        let mut out_no_nan = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_nemochonk_mxfp4_lm_head_topk16(
                x.as_raw_ptr(),
                w_q.as_raw_ptr(),
                w_s.as_raw_ptr(),
                &mut out_ids,
                &mut out_vals,
                &mut out_no_nan,
            )
        };
        if ok && !out_ids.is_null() && !out_vals.is_null() && !out_no_nan.is_null() {
            return Ok((
                MxArray::from_handle(out_ids, "nemochonk::mxfp4_lm_head_topk16:ids")?,
                MxArray::from_handle(out_vals, "nemochonk::mxfp4_lm_head_topk16:vals")?,
                MxArray::from_handle(out_no_nan, "nemochonk::mxfp4_lm_head_topk16:no_nan")?,
            ));
        }
    }
    let x_f32 = x.astype(DType::Float32)?.to_float32_vec()?;
    let w_bytes = w_q.to_uint8()?;
    let s_bytes = w_s.to_uint8()?;
    let n_groups = k / 32;
    let w_row_stride = k / 2;
    let mut out_ids = vec![-1i32; m * 16];
    let mut out_vals = vec![f32::NEG_INFINITY; m * 16];
    let mut out_no_nan = vec![true; m];

    let better = |cv: f32, ci: i32, bv: f32, bi: i32| -> bool {
        ci >= 0 && !cv.is_nan() && (bi < 0 || cv > bv || (cv == bv && ci < bi))
    };

    for row in 0..m {
        let x_row = &x_f32[row * k..(row + 1) * k];
        let mut top_v = [f32::NEG_INFINITY; 16];
        let mut top_i = [-1i32; 16];
        let mut any_nan = false;
        for vocab in 0..v {
            let dot = mxfp4_dot_row_host(
                x_row,
                &w_bytes[vocab * w_row_stride..(vocab + 1) * w_row_stride],
                &s_bytes[vocab * n_groups..(vocab + 1) * n_groups],
                n_groups,
            );
            if dot.is_nan() {
                any_nan = true;
                continue;
            }
            let vi = vocab as i32;
            if better(dot, vi, top_v[15], top_i[15]) {
                let mut pos = 15usize;
                while pos > 0 && better(dot, vi, top_v[pos - 1], top_i[pos - 1]) {
                    top_v[pos] = top_v[pos - 1];
                    top_i[pos] = top_i[pos - 1];
                    pos -= 1;
                }
                top_v[pos] = dot;
                top_i[pos] = vi;
            }
        }
        out_no_nan[row] = !any_nan;
        for rank in 0..16 {
            out_ids[row * 16 + (15 - rank)] = top_i[rank];
            out_vals[row * 16 + (15 - rank)] = top_v[rank];
        }
    }
    let mut top_shape = x_shape.clone();
    let ndim = top_shape.len();
    top_shape[ndim - 1] = 16;
    let nan_shape = &x_shape[..ndim - 1];
    Ok((
        MxArray::from_int32(&out_ids, &top_shape)?,
        MxArray::from_float32(&out_vals, &top_shape)?,
        MxArray::from_bool(&out_no_nan, nan_shape)?,
    ))
}

/// Single-SG GPU sparse top-16 sampler using the active sampler parity mode
/// (`crate::sampling::default_filter_order()`):
/// returns `(sampled_ids [M] I32, sparse_ids [M, eff_k] I32, sparse_probs [M, eff_k] F32)`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn sparse_topk16_sample(
    top16_ids: &MxArray,
    top16_vals: &MxArray,
    no_nan: &MxArray,
    uniforms: &MxArray,
    temperature: f32,
    top_k: i32,
    top_p: f32,
    min_p: f32,
    vocab_size: i32,
) -> Result<(MxArray, MxArray, MxArray)> {
    sparse_topk16_sample_with_mode(
        top16_ids,
        top16_vals,
        no_nan,
        uniforms,
        temperature,
        top_k,
        top_p,
        min_p,
        vocab_size,
        !crate::sampling::default_filter_order(),
    )
}

/// Single-SG GPU sparse top-16 sampler with explicit filter ordering
/// (`temperature_first = false` -> `Current` mode, `true` -> `Mtplx` parity mode).
/// Returns `(sampled_ids [M] I32, sparse_ids [M, eff_k] I32, sparse_probs [M, eff_k] F32)`.
#[allow(clippy::too_many_arguments)]
pub fn sparse_topk16_sample_with_mode(
    top16_ids: &MxArray,
    top16_vals: &MxArray,
    no_nan: &MxArray,
    uniforms: &MxArray,
    temperature: f32,
    top_k: i32,
    top_p: f32,
    min_p: f32,
    vocab_size: i32,
    temperature_first: bool,
) -> Result<(MxArray, MxArray, MxArray)> {
    if !temperature.is_finite() || !top_p.is_finite() || !min_p.is_finite() || vocab_size < 1 {
        return Err(Error::from_reason(
            "nemochonk::sparse_topk16_sample: invalid sampling parameters or vocab_size",
        ));
    }
    let ids_shape = top16_ids.shape()?.to_vec();
    let vals_shape = top16_vals.shape()?.to_vec();
    let m: usize = match ids_shape.as_slice() {
        [16] => 1,
        [rows, 16] if *rows >= 1 => *rows as usize,
        _ => {
            return Err(Error::from_reason(format!(
                "nemochonk::sparse_topk16_sample: expected top16_ids shape [16] or [M, 16], got {ids_shape:?}"
            )));
        }
    };
    if vals_shape != ids_shape {
        return Err(Error::from_reason(format!(
            "nemochonk::sparse_topk16_sample: top16_vals shape {vals_shape:?} != top16_ids shape {ids_shape:?}"
        )));
    }
    if no_nan.size()? as usize != m || uniforms.size()? as usize != m {
        return Err(Error::from_reason(format!(
            "nemochonk::sparse_topk16_sample: expected no_nan and uniforms size {m}"
        )));
    }

    if native_gpu_active() {
        let mut out_sampled = std::ptr::null_mut();
        let mut out_ids = std::ptr::null_mut();
        let mut out_probs = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_nemochonk_sparse_topk16_sample(
                top16_ids.as_raw_ptr(),
                top16_vals.as_raw_ptr(),
                no_nan.as_raw_ptr(),
                uniforms.as_raw_ptr(),
                temperature,
                top_k,
                top_p,
                min_p,
                vocab_size,
                temperature_first,
                &mut out_sampled,
                &mut out_ids,
                &mut out_probs,
            )
        };
        if ok && !out_sampled.is_null() && !out_ids.is_null() && !out_probs.is_null() {
            return Ok((
                MxArray::from_handle(out_sampled, "nemochonk::sparse_topk16_sample:sampled")?,
                MxArray::from_handle(out_ids, "nemochonk::sparse_topk16_sample:ids")?,
                MxArray::from_handle(out_probs, "nemochonk::sparse_topk16_sample:probs")?,
            ));
        }
    }

    let is_greedy = temperature <= 1e-6;
    let max_k = 16usize.min(vocab_size as usize);
    let eff_k = if is_greedy {
        1usize
    } else if top_k > 0 {
        (top_k as usize).min(max_k)
    } else {
        max_k
    };

    let ids_vec = top16_ids.astype(DType::Int32)?.to_int32()?;
    let vals_vec = top16_vals.astype(DType::Float32)?.to_float32_vec()?;
    let nan_vec = no_nan.astype(DType::Uint8)?.to_uint8()?;
    let uni_vec = uniforms.astype(DType::Float32)?.to_float32_vec()?;

    let mut out_sampled = vec![-1i32; m];
    let mut out_ids = vec![0i32; m * eff_k];
    let mut out_probs = vec![0.0f32; m * eff_k];

    for row in 0..m {
        let row_no_nan = nan_vec[row] != 0;
        let in_base = row * 16;
        let out_base = row * eff_k;
        if is_greedy {
            let raw_id = ids_vec[in_base + 15];
            let raw_val = vals_vec[in_base + 15];
            let valid = row_no_nan && raw_val.is_finite() && raw_id >= 0 && raw_id < vocab_size;
            out_sampled[row] = if valid { raw_id } else { -1 };
            out_ids[out_base] = if valid { raw_id } else { 0 };
            out_probs[out_base] = 1.0;
            continue;
        }

        let start = 16 - eff_k;
        let mut ids = [0i32; 16];
        let mut vals = [0.0f32; 16];
        let mut valid_row = row_no_nan;
        for i in 0..eff_k {
            ids[i] = ids_vec[in_base + start + i];
            vals[i] = vals_vec[in_base + start + i];
            if ids[i] < 0 || ids[i] >= vocab_size || vals[i].is_nan() {
                valid_row = false;
            }
        }

        let use_top_p = top_p > 0.0 && top_p < 1.0;
        let use_min_p = min_p > 0.0;
        let needs_filters = use_top_p || use_min_p;
        let inv_temp = 1.0f32 / temperature;
        let mut probs = [0.0f32; 16];

        if !needs_filters {
            let mut max_s = f32::NEG_INFINITY;
            let mut scaled = [0.0f32; 16];
            for i in 0..eff_k {
                scaled[i] = vals[i] * inv_temp;
                if scaled[i] > max_s {
                    max_s = scaled[i];
                }
            }
            if !max_s.is_finite() {
                valid_row = false;
            }
            let mut esum = 0.0f32;
            for i in 0..eff_k {
                let e = if scaled[i] == f32::NEG_INFINITY {
                    0.0
                } else {
                    (scaled[i] - max_s).exp()
                };
                probs[i] = e;
                esum += e;
            }
            for p in probs.iter_mut().take(eff_k) {
                *p = if esum > 0.0 && esum.is_finite() {
                    *p / esum
                } else {
                    0.0
                };
            }
        } else {
            let mut lp = [0.0f32; 16];
            let mut max_l = f32::NEG_INFINITY;
            for i in 0..eff_k {
                lp[i] = if temperature_first {
                    vals[i] * inv_temp
                } else {
                    vals[i]
                };
                if lp[i] > max_l {
                    max_l = lp[i];
                }
            }
            if !max_l.is_finite() {
                valid_row = false;
            }
            let mut sum_e = 0.0f32;
            for &v in lp.iter().take(eff_k) {
                sum_e += if v == f32::NEG_INFINITY {
                    0.0
                } else {
                    (v - max_l).exp()
                };
            }
            let lse = max_l + sum_e.ln();
            for v in lp.iter_mut().take(eff_k) {
                *v = if *v == f32::NEG_INFINITY {
                    f32::NEG_INFINITY
                } else {
                    *v - lse
                };
            }

            if use_top_p {
                let mut ord = [0usize; 16];
                for (i, slot) in ord.iter_mut().take(eff_k).enumerate() {
                    *slot = i;
                }
                if !temperature_first {
                    for i in 1..eff_k {
                        let key_i = ord[i];
                        let key_v = lp[key_i];
                        let mut j = i;
                        while j > 0 && lp[ord[j - 1]] > key_v {
                            ord[j] = ord[j - 1];
                            j -= 1;
                        }
                        ord[j] = key_i;
                    }
                    let threshold = 1.0f32 - (top_p - 1e-7f32);
                    let mut cum = 0.0f32;
                    for &idx in ord.iter().take(eff_k) {
                        cum += if lp[idx] == f32::NEG_INFINITY {
                            0.0
                        } else {
                            lp[idx].exp()
                        };
                        if cum.partial_cmp(&threshold) != Some(std::cmp::Ordering::Greater) {
                            lp[idx] = f32::NEG_INFINITY;
                        }
                    }
                } else {
                    for i in 1..eff_k {
                        let key_i = ord[i];
                        let key_v = lp[key_i];
                        let mut j = i;
                        while j > 0 && lp[ord[j - 1]] < key_v {
                            ord[j] = ord[j - 1];
                            j -= 1;
                        }
                        ord[j] = key_i;
                    }
                    let mut cum = 0.0f32;
                    for &idx in ord.iter().take(eff_k) {
                        let p_cur = if lp[idx] == f32::NEG_INFINITY {
                            0.0
                        } else {
                            lp[idx].exp()
                        };
                        let cum_before = cum;
                        cum += p_cur;
                        if cum_before.partial_cmp(&top_p) != Some(std::cmp::Ordering::Less) {
                            lp[idx] = f32::NEG_INFINITY;
                        }
                    }
                }
            }

            if use_min_p {
                let mut ord = [0usize; 16];
                for (i, slot) in ord.iter_mut().take(eff_k).enumerate() {
                    *slot = i;
                }
                for i in 1..eff_k {
                    let key_i = ord[i];
                    let key_v = lp[key_i];
                    let mut j = i;
                    while j > 0 && lp[ord[j - 1]] < key_v {
                        ord[j] = ord[j - 1];
                        j -= 1;
                    }
                    ord[j] = key_i;
                }
                let top_lp = lp[ord[0]];
                let scaled_min_p = top_lp + min_p.ln();
                for &idx in ord.iter().take(eff_k).skip(1) {
                    if lp[idx] < scaled_min_p {
                        lp[idx] = f32::NEG_INFINITY;
                    }
                }
            }

            let final_inv_t = if temperature_first { 1.0 } else { inv_temp };
            let mut scaled = [0.0f32; 16];
            let mut max_s = f32::NEG_INFINITY;
            for i in 0..eff_k {
                scaled[i] = if lp[i] == f32::NEG_INFINITY {
                    f32::NEG_INFINITY
                } else {
                    lp[i] * final_inv_t
                };
                if scaled[i] > max_s {
                    max_s = scaled[i];
                }
            }
            if !max_s.is_finite() {
                valid_row = false;
            }
            let mut esum = 0.0f32;
            for i in 0..eff_k {
                let e = if scaled[i] == f32::NEG_INFINITY {
                    0.0
                } else {
                    (scaled[i] - max_s).exp()
                };
                probs[i] = e;
                esum += e;
            }
            for p in probs.iter_mut().take(eff_k) {
                *p = if esum > 0.0 && esum.is_finite() {
                    *p / esum
                } else {
                    0.0
                };
            }
        }

        let mut raw_sum = 0.0f32;
        for &p in probs.iter().take(eff_k) {
            if !p.is_finite() || p < 0.0 {
                valid_row = false;
            }
            raw_sum += p;
        }
        if !raw_sum.is_finite() || raw_sum <= 0.0 {
            valid_row = false;
        }

        let safe_sum = if valid_row { raw_sum } else { 1.0 };
        let mut norm_p = [0.0f32; 16];
        let mut norm_sum = 0.0f32;
        for i in 0..eff_k {
            norm_p[i] = probs[i] / safe_sum;
            norm_sum += norm_p[i];
        }
        if !norm_sum.is_finite() || norm_sum <= 0.0 {
            valid_row = false;
        }

        let u = uni_vec[row];
        let mut cdf = 0.0f32;
        let mut chosen_slot: Option<usize> = None;
        let mut fb_slot = 0usize;
        let mut fb_max = norm_p[0];
        for (i, &p) in norm_p.iter().take(eff_k).enumerate() {
            cdf += p;
            if chosen_slot.is_none() && cdf > u {
                chosen_slot = Some(i);
            }
            if p > fb_max {
                fb_max = p;
                fb_slot = i;
            }
        }
        let slot = chosen_slot.unwrap_or(fb_slot);
        out_sampled[row] = if valid_row { ids[slot] } else { -1 };
        for i in 0..eff_k {
            out_ids[out_base + i] = if valid_row { ids[i] } else { i as i32 };
            out_probs[out_base + i] = if valid_row {
                norm_p[i]
            } else if i == 0 {
                1.0
            } else {
                0.0
            };
        }
    }

    Ok((
        MxArray::from_int32(&out_sampled, &[m as i64])?,
        MxArray::from_int32(&out_ids, &[m as i64, eff_k as i64])?,
        MxArray::from_float32(&out_probs, &[m as i64, eff_k as i64])?,
    ))
}
