//! Kernel facades for Qwen3.8-Flash-Next (`qwen4_exp`), split by backend:
//!
//! - [`common`]: shared weight descriptors and cross-backend compiled FFI ops
//!   (`common/mlx_qwen4_common.cpp`).
//! - [`cuda`]: CUDA kernel facades (`cuda/qwen4/*.cpp`), dispatching only when
//!   `active_backend() == ActiveBackend::CudaGpu`.
//! - [`metal`]: Metal kernel facades (`metal/mlx_qwen4_*.cpp`,
//!   `metal/mlx_gated_delta_metal.cpp`).

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod common;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod common;

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod cuda;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod cuda;

pub mod metal;

#[cfg(not(feature = "test-hooks"))]
pub(crate) use common::*;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use common::*;

#[cfg(not(feature = "test-hooks"))]
#[allow(unused_imports)]
pub(crate) use cuda::*;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use cuda::*;
#[cfg(not(feature = "test-hooks"))]
pub use cuda::{prefill_hc_mix_cuda, stream_mean_cuda};

#[allow(unused_imports)]
pub use metal::GdnVerifyBatchOutputs;

/// Outputs of multi-lane deferred-fold GDN verify (`Metal` and `CUDA`),
/// returning per-lane `[1, HV, 128, 128]` FP32 recurrent states with zero
/// `state_batch` concat or multi-lane slab retention.
#[allow(dead_code)]
pub struct GdnVerifyBatchLanesOutputs {
    pub out: MxArray,
    pub state_outs: Vec<MxArray>,
    pub conv_out: MxArray,
    pub k_tape: MxArray,
    pub v_tape: MxArray,
    pub g_tape: MxArray,
    pub beta_tape: MxArray,
}

/// Outcome of owned multi-lane deferred-fold GDN verify (`Metal` and `CUDA`).
///
/// Consuming owned `state_ins` lets the deferred-fold verify kernel donate
/// uniquely owned active-lane state buffers in-place (`S_pre -> S_settled`) and
/// drop all caller handles before returning lazy outputs. When unsupported,
/// the untouched `state_ins` are returned.
#[allow(dead_code)]
pub enum GdnDeferredLanesOutcome {
    Ready(GdnVerifyBatchLanesOutputs),
    Unsupported(Vec<MxArray>),
}

/// Outcome of owned solo tree deferred-fold GDN verify on Metal.
///
/// Consuming owned `state_in` lets the tree verify kernel donate a uniquely
/// owned active state buffer in-place (`S_pre -> S_settled`) and drop the
/// caller handle before returning lazy outputs. When unsupported, the untouched
/// `state_in` is returned.
#[allow(dead_code)]
pub enum GdnDeferredTreeOutcome {
    Ready(GdnVerifyBatchOutputs),
    Unsupported(MxArray),
}

use napi::bindgen_prelude::*;

use crate::accelerator::{ActiveBackend, active_backend};
use crate::array::MxArray;

/// Cross-backend paged KV gather by absolute slot index: dispatches to
/// [`cuda::gather_pages_cuda`] on CUDA and [`metal::gather_pages`] on Metal.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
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
    if active_backend() == ActiveBackend::CudaGpu
        && let Some(out) = cuda::gather_pages_cuda(
            keys,
            values,
            Some(key_scales),
            Some(value_scales),
            slots,
            heads,
            dim,
            block_size,
        )?
    {
        return Ok(out);
    }
    metal::gather_pages(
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

/// Cross-backend sparse window gather combining paged KV pools and fresh rows:
/// dispatches to [`cuda::gather_window_cuda`] on CUDA and [`metal::gather_window`] on Metal.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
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
    if active_backend() == ActiveBackend::CudaGpu {
        let orig_k_dtype = fresh_k.dtype()?;
        let orig_v_dtype = fresh_v.dtype()?;
        let fk = if orig_k_dtype != crate::array::DType::BFloat16 {
            fresh_k.astype(crate::array::DType::BFloat16)?
        } else {
            fresh_k.clone()
        };
        let fv = if orig_v_dtype != crate::array::DType::BFloat16 {
            fresh_v.astype(crate::array::DType::BFloat16)?
        } else {
            fresh_v.clone()
        };
        if let Some((gk, gv)) = cuda::gather_window_cuda(
            keys,
            values,
            Some(key_scales),
            Some(value_scales),
            table,
            tokens,
            &fk,
            &fv,
            base,
            block_size,
        )? {
            let gk = if orig_k_dtype != crate::array::DType::BFloat16 {
                gk.astype(orig_k_dtype)?
            } else {
                gk
            };
            let gv = if orig_v_dtype != crate::array::DType::BFloat16 {
                gv.astype(orig_v_dtype)?
            } else {
                gv
            };
            return Ok((gk, gv));
        }
    }
    metal::gather_window(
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

/// Cross-backend batched multi-lane deferred-fold GDN verify: dispatches to
/// [`cuda::gdn_verify_batch_deferred_cuda`] on CUDA and
/// [`metal::gdn_verify_batch_deferred`] on Metal.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn gdn_verify_batch_deferred(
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
    if active_backend() == ActiveBackend::CudaGpu {
        return cuda::gdn_verify_batch_deferred_cuda(
            qkv,
            z,
            a,
            b,
            conv_w,
            scale,
            dt,
            norm_w,
            state_in,
            conv_in,
            prev_qkv,
            prev_k,
            prev_v,
            prev_g,
            prev_beta,
            row_offsets,
            prev_row_offsets,
            prev_keep,
            eps,
            tiled_heads,
        );
    }
    metal::gdn_verify_batch_deferred(
        qkv,
        z,
        a,
        b,
        conv_w,
        scale,
        dt,
        norm_w,
        state_in,
        conv_in,
        prev_qkv,
        prev_k,
        prev_v,
        prev_g,
        prev_beta,
        row_offsets,
        prev_row_offsets,
        prev_keep,
        eps,
        tiled_heads,
    )
}

/// Cross-backend batched multi-lane deferred GDN replay settle: dispatches to
/// [`cuda::gdn_replay_settle_cuda`] on CUDA and [`metal::gdn_replay_settle`] on Metal.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn gdn_replay_settle(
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
    if active_backend() == ActiveBackend::CudaGpu {
        return cuda::gdn_replay_settle_cuda(
            state_in,
            conv_in,
            prev_qkv,
            prev_k,
            prev_v,
            prev_g,
            prev_beta,
            prev_row_offsets,
            prev_keep,
            tiled_heads,
        );
    }
    metal::gdn_replay_settle(
        state_in,
        conv_in,
        prev_qkv,
        prev_k,
        prev_v,
        prev_g,
        prev_beta,
        prev_row_offsets,
        prev_keep,
        tiled_heads,
    )
}
