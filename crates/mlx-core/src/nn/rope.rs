use std::sync::Arc;

use crate::array::{DType, MxArray};
use crate::nn::RMSNorm;
use mlx_sys as sys;
use napi::bindgen_prelude::*;

use super::rope_scaling::{RopeScaling, rotary_inverse_frequencies};

// ============================================
// Positional Encoding (Internal)
// ============================================

/// Pre-rotation input scaling applied before `mlx_fast_rope_with_freqs`.
#[derive(Clone)]
enum PreRotateScale {
    /// Uniform scalar pre-scale applied in the input's native dtype (`mul_scalar`),
    /// preserving bf16 without an f32 round-trip (e.g. YaRN `attention_factor` / `mscale`).
    Scalar(f64),
    /// Per-dimension `[head_dim]` f32 vector applied in f32 before rotation and cast
    /// back to the input dtype after rotation (Splash YaRN partial-dim `attentionFactor`).
    PerDimF32(Arc<MxArray>),
}

/// Rotary Position Embedding (RoPE)
///
/// Applies rotary position embeddings to the input tensor.
/// Used internally by transformer models.
pub struct RoPE {
    pub(crate) dims: i32,
    pub(crate) traditional: bool,
    pub(crate) base: f32,
    pub(crate) scale: f32,
    /// Precomputed `[dims / 2]` f32 periods (MLX `freqs`, `1 / inverse frequency`).
    /// Used by YaRN (`RoPE::yarn`) and custom frequency tables (`RoPE::with_freqs`,
    /// e.g. Gemma4 inf-padded proportional RoPE and Privacy Filter YaRN).
    periods: Option<Arc<MxArray>>,
    /// Optional pre-rotation scale applied before `mlx_fast_rope_with_freqs`.
    rotated_scale: Option<PreRotateScale>,
}

impl RoPE {
    /// Create a new RoPE module
    pub fn new(
        dims: i32,
        traditional: Option<bool>,
        base: Option<f64>,
        scale: Option<f64>,
    ) -> Self {
        Self {
            dims,
            traditional: traditional.unwrap_or(false),
            base: base.unwrap_or(10000.0) as f32,
            scale: scale.unwrap_or(1.0) as f32,
            periods: None,
            rotated_scale: None,
        }
    }

    /// Create a RoPE module backed by precomputed `[dims / 2]` f32 periods
    /// (`freqs`, i.e. `1 / inverse_frequency` as expected by `mx.fast.rope`).
    ///
    /// When `rotated_scale` is `Some(factor)` with `(factor - 1.0).abs() > 1e-7`,
    /// inputs are pre-scaled in their native dtype via `mul_scalar(factor)` before
    /// rotation (matching mlx-lm `YarnRoPE.__call__` while preserving bf16).
    pub fn with_freqs(
        dims: i32,
        traditional: bool,
        freqs: MxArray,
        rotated_scale: Option<f64>,
    ) -> Self {
        let rotated_scale = rotated_scale
            .filter(|factor| (*factor - 1.0).abs() > 1e-7)
            .map(PreRotateScale::Scalar);
        Self {
            dims,
            traditional,
            base: 0.0,
            scale: 1.0,
            periods: Some(Arc::new(freqs)),
            rotated_scale,
        }
    }

    /// A target RoPE of `dims` rotated dims over `head_dim` scaled by
    /// `scaling` (Splash `RopeTableParams::target_scale` on cos and sin);
    /// without YaRN, [`Self::new`].
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn yarn(dims: i32, head_dim: i32, base: f64, scaling: &RopeScaling) -> Result<Self> {
        Self::yarn_inner(dims, head_dim, base, scaling)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn yarn(dims: i32, head_dim: i32, base: f64, scaling: &RopeScaling) -> Result<Self> {
        Self::yarn_inner(dims, head_dim, base, scaling)
    }

    fn yarn_inner(dims: i32, head_dim: i32, base: f64, scaling: &RopeScaling) -> Result<Self> {
        let mut rope = Self::new(dims, Some(false), Some(base), None);
        if !scaling.yarn() {
            return Ok(rope);
        }
        let inverse = rotary_inverse_frequencies(base as f32, (dims / 2) as u32, scaling)?;
        let periods: Vec<f32> = inverse.iter().map(|value| 1.0 / value).collect();
        let factor = scaling.attention_factor();
        let rotated: Vec<f32> = (0..head_dim)
            .map(|dim| if dim < dims { factor } else { 1.0 })
            .collect();
        rope.periods = Some(Arc::new(MxArray::from_float32(
            &periods,
            &[i64::from(dims / 2)],
        )?));
        rope.rotated_scale = Some(PreRotateScale::PerDimF32(Arc::new(MxArray::from_float32(
            &rotated,
            &[i64::from(head_dim)],
        )?)));
        Ok(rope)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn is_scaled(&self) -> bool {
        self.is_scaled_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn is_scaled(&self) -> bool {
        self.is_scaled_inner()
    }

    fn is_scaled_inner(&self) -> bool {
        self.periods.is_some()
    }

    /// Number of leading head dimensions rotated by this layer.
    pub fn dims(&self) -> i32 {
        self.dims
    }

    /// Whether traditional interleaved pairing (`(2i, 2i+1)`) is used instead
    /// of split-half pairing (`(i, i + dims/2)`).
    pub fn traditional(&self) -> bool {
        self.traditional
    }

    /// Base rotary frequency (`rope_theta`).
    pub fn base(&self) -> f32 {
        self.base
    }

    /// Position scale factor applied to token indices.
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Whether this layer carries custom frequency periods or pre-rotation
    /// scaling (e.g. YaRN or proportional RoPE), disqualifying plain
    /// `base`/`scale` fused kernels.
    pub fn has_custom_freqs(&self) -> bool {
        self.periods.is_some() || self.rotated_scale.is_some()
    }

    /// Apply `mlx_fast_rope_with_freqs` using `self.periods` and optional pre-rotation scale.
    fn freqs_rope(&self, x: &MxArray, offsets: &MxArray) -> Result<MxArray> {
        let Some(periods) = &self.periods else {
            return Err(Error::from_reason("RoPE has no frequency table"));
        };
        match &self.rotated_scale {
            Some(PreRotateScale::PerDimF32(rotated_scale)) => {
                let dtype = x.dtype()?;
                let scaled = x.astype(DType::Float32)?.mul(rotated_scale)?;
                let handle = unsafe {
                    sys::mlx_fast_rope_with_freqs(
                        scaled.handle.0,
                        self.dims,
                        self.traditional,
                        0.0,
                        self.scale,
                        offsets.handle.0,
                        periods.handle.0,
                    )
                };
                MxArray::from_handle(handle, "yarn_rope")?.astype(dtype)
            }
            Some(PreRotateScale::Scalar(factor)) => {
                let scaled = x.mul_scalar(*factor)?;
                let handle = unsafe {
                    sys::mlx_fast_rope_with_freqs(
                        scaled.handle.0,
                        self.dims,
                        self.traditional,
                        0.0,
                        self.scale,
                        offsets.handle.0,
                        periods.handle.0,
                    )
                };
                MxArray::from_handle(handle, "rope_with_freqs")
            }
            None => {
                let handle = unsafe {
                    sys::mlx_fast_rope_with_freqs(
                        x.handle.0,
                        self.dims,
                        self.traditional,
                        0.0,
                        self.scale,
                        offsets.handle.0,
                        periods.handle.0,
                    )
                };
                MxArray::from_handle(handle, "rope_with_freqs")
            }
        }
    }

    /// Apply RoPE to input tensor
    pub fn forward(&self, x: &MxArray, offset: Option<i32>) -> Result<MxArray> {
        let offset = offset.unwrap_or(0);
        if self.is_scaled() {
            return self.freqs_rope(x, &MxArray::from_int32(&[offset], &[1])?);
        }
        let handle = unsafe {
            sys::mlx_fast_rope(
                x.handle.0,
                self.dims,
                self.traditional,
                self.base,
                self.scale,
                offset,
            )
        };
        MxArray::from_handle(handle, "rope")
    }

    /// Apply RoPE with one position offset per batch row.
    ///
    /// The MLX primitive broadcasts an int32 `[batch]` offset array across the
    /// head and sequence axes. Continuous-batching decode uses this for
    /// `[N, heads, 1, dims]` inputs whose requests have different cache cursors.
    pub fn forward_with_offsets(&self, x: &MxArray, offsets: &MxArray) -> Result<MxArray> {
        let shape = x.shape()?;
        if shape.is_empty() || shape[0] <= 0 {
            return Err(Error::from_reason(
                "RoPE::forward_with_offsets requires a non-empty batch",
            ));
        }
        let offset_shape = offsets.shape()?;
        if offset_shape.as_ref() != [shape[0]] {
            return Err(Error::from_reason(format!(
                "RoPE::forward_with_offsets expects offsets shape [{}], got {:?}",
                shape[0],
                offset_shape.as_ref()
            )));
        }
        if offsets.dtype()? != crate::array::DType::Int32 {
            return Err(Error::from_reason(format!(
                "RoPE::forward_with_offsets expects int32 offsets, got {:?}",
                offsets.dtype()?
            )));
        }
        if self.is_scaled() {
            return self.freqs_rope(x, offsets);
        }
        let handle = unsafe {
            sys::mlx_fast_rope_with_freqs(
                x.handle.0,
                self.dims,
                self.traditional,
                self.base,
                self.scale,
                offsets.handle.0,
                std::ptr::null_mut(),
            )
        };
        MxArray::from_handle(handle, "rope_with_offsets")
    }

    /// Fused per-head optional RMSNorm + RoPE + `[B, T, H, D] -> [B, H, T, D]`
    /// transpose for `(q, k)` in a single GPU dispatch (`mlx_qk_norm_rope_ext`,
    /// supporting both Metal and CUDA GPUs).
    ///
    /// Supports both split-half (`traditional = false`) and interleaved
    /// (`traditional = true`) pairing, and skips RMSNorm when both `q_norm` and
    /// `k_norm` are `None`. Returns `Ok(None)` when no GPU backend is available,
    /// custom frequency tables are configured, norm specs disagree, or inputs
    /// miss the kernel contract so callers fall back cleanly to the unfused MLX
    /// chain.
    pub fn fused_qk_norm_rope(
        &self,
        q: &MxArray,
        k: &MxArray,
        q_norm: Option<&RMSNorm>,
        k_norm: Option<&RMSNorm>,
        offsets: &MxArray,
    ) -> Result<Option<(MxArray, MxArray)>> {
        if self.has_custom_freqs() {
            return Ok(None);
        }
        let (wq_ptr, wk_ptr, eps, apply_norm) = match (q_norm, k_norm) {
            (Some(qn), Some(kn)) => {
                if qn.eps_f32() != kn.eps_f32() {
                    return Ok(None);
                }
                (
                    qn.weight_ref().as_raw_ptr(),
                    kn.weight_ref().as_raw_ptr(),
                    qn.eps_f32(),
                    true,
                )
            }
            (None, None) => (std::ptr::null_mut(), std::ptr::null_mut(), 0.0f32, false),
            _ => return Ok(None),
        };
        let mut out_q = std::ptr::null_mut();
        let mut out_k = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_qk_norm_rope_ext(
                q.as_raw_ptr(),
                k.as_raw_ptr(),
                wq_ptr,
                wk_ptr,
                offsets.as_raw_ptr(),
                eps,
                self.base,
                self.scale,
                self.dims,
                self.traditional,
                apply_norm,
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
}

impl Clone for RoPE {
    fn clone(&self) -> Self {
        Self {
            dims: self.dims,
            traditional: self.traditional,
            base: self.base,
            scale: self.scale,
            periods: self.periods.clone(),
            rotated_scale: self.rotated_scale.clone(),
        }
    }
}
