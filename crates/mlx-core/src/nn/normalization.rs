use super::activations::Activations;
use crate::array::MxArray;
use mlx_sys as sys;
use napi::bindgen_prelude::*;

// ============================================
// Normalization Layers
// ============================================

/// RMS normalization without a learnable weight (`weight=None` in Python).
///
/// Uses the fused `mlx_fast_rms_norm` kernel with a nullptr weight (the C++
/// side maps nullptr → `std::nullopt`), computing in f32 accumulators and
/// returning the input dtype. This is the canonical inference-path version of
/// the per-model `rms_norm_no_weight` / `scaleless_rms_norm` copies it
/// replaces; the autograd functional code keeps its own elementwise spell-out
/// so gradients flow through ordinary VJP nodes.
pub fn rms_norm_unscaled(x: &MxArray, eps: f32) -> Result<MxArray> {
    let handle = unsafe { sys::mlx_fast_rms_norm(x.handle.0, std::ptr::null_mut(), eps) };
    MxArray::from_handle(handle, "rms_norm_unscaled")
}

/// `rms_norm(x) * weight` in one fused dispatch — for constant per-channel
/// scales that would otherwise cost a separate `Multiply` op (e.g. the GDN
/// q/k `inv_scale` factors).
pub fn rms_norm_scaled(x: &MxArray, weight: &MxArray, eps: f32) -> Result<MxArray> {
    let handle = unsafe { sys::mlx_fast_rms_norm(x.handle.0, weight.handle.0, eps) };
    MxArray::from_handle(handle, "rms_norm_scaled")
}

/// Layer normalization without learnable affine parameters (`weight=None`, `bias=None`).
///
/// Uses the fused `mlx_fast_layer_norm` kernel with nullptr weight and bias
/// (the C++ side maps nullptr → `std::nullopt`), avoiding weight/bias allocations.
pub fn layer_norm_no_affine(x: &MxArray, eps: f32) -> Result<MxArray> {
    let handle = unsafe {
        sys::mlx_fast_layer_norm(x.handle.0, std::ptr::null_mut(), std::ptr::null_mut(), eps)
    };
    MxArray::from_handle(handle, "layer_norm_no_affine")
}

#[derive(Clone, Copy, Default)]
enum RmsNormOutputPolicy {
    #[default]
    Native,
    /// Compute RMSNorm in Float32 and cast the output back to the input dtype
    /// (matching `mlx_engine.py::PreciseRMSNorm` for Clairic checkpoints).
    PreciseF32,
}

pub struct RMSNorm {
    weight: MxArray,
    eps: f64,
    eps_scalar: MxArray,
    output_policy: RmsNormOutputPolicy,
}

impl RMSNorm {
    /// Create a new RMSNorm layer
    pub fn new(dims: u32, eps: Option<f64>) -> Result<Self> {
        let weight_shape = vec![dims as i64];
        let weight = MxArray::ones(&weight_shape, None)?;
        let eps_val = eps.unwrap_or(1e-5);
        let eps_scalar = MxArray::from_float32(&[eps_val as f32], &[])?;

        Ok(Self {
            weight,
            eps: eps_val,
            eps_scalar,
            output_policy: RmsNormOutputPolicy::Native,
        })
    }

    /// Forward pass: RMSNorm(x) = x * weight / sqrt(mean(x^2) + eps)
    /// Uses mx.fast.rms_norm for optimal performance (single fused Metal kernel)
    pub fn forward(&self, input: &MxArray) -> Result<MxArray> {
        if matches!(self.output_policy, RmsNormOutputPolicy::PreciseF32) {
            let in_dtype = input.dtype()?;
            let w_dtype = self.weight.dtype()?;
            if crate::accelerator::cuda_ops_available()
                && matches!(
                    in_dtype,
                    crate::array::DType::BFloat16 | crate::array::DType::Float16
                )
                && w_dtype == crate::array::DType::Float32
            {
                let handle = unsafe {
                    sys::mlx_rmsnorm_precise_f32_cuda(
                        input.handle.0,
                        self.weight.handle.0,
                        self.eps as f32,
                    )
                };
                if !handle.is_null() {
                    return MxArray::from_handle(handle, "precise_f32_rms_norm_cuda");
                }
            }
            let x_f32 = if in_dtype == crate::array::DType::Float32 {
                input.clone()
            } else {
                input.astype(crate::array::DType::Float32)?
            };
            let w_f32 = if w_dtype == crate::array::DType::Float32 {
                self.weight.clone()
            } else {
                self.weight.astype(crate::array::DType::Float32)?
            };
            let handle =
                unsafe { sys::mlx_fast_rms_norm(x_f32.handle.0, w_f32.handle.0, self.eps as f32) };
            let out = MxArray::from_handle(handle, "precise_f32_rms_norm")?;
            return if in_dtype == crate::array::DType::Float32 {
                Ok(out)
            } else {
                out.astype(in_dtype)
            };
        }
        let handle = unsafe {
            sys::mlx_fast_rms_norm(input.handle.0, self.weight.handle.0, self.eps as f32)
        };
        MxArray::from_handle(handle, "fast_rms_norm")
    }

    /// Expected output dtype of [`Self::forward`] for `input_dtype`.
    pub(crate) fn expected_output_dtype(
        &self,
        input_dtype: crate::array::DType,
    ) -> Option<crate::array::DType> {
        if matches!(self.output_policy, RmsNormOutputPolicy::PreciseF32) {
            return Some(input_dtype);
        }
        let w_dt = self.weight.dtype().ok()?;
        input_dtype.promote_float(w_dt)
    }

    /// Fused `h = x + res` + `normed = self.forward(h)` — one Metal dispatch
    /// replacing the [Add + RMSNorm] pair at residual/norm boundaries, while
    /// still emitting `h` so the residual stream stays exact.
    ///
    /// `None` → contract miss (non-Metal, dtype/shape/contiguity mismatch);
    /// callers must fall back to `x.add(res)` + `self.forward(h)`.
    pub fn forward_residual_add(&self, x: &MxArray, res: &MxArray) -> Option<(MxArray, MxArray)> {
        static DISABLE_FUSED_ADD_RMSNORM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let disabled = *DISABLE_FUSED_ADD_RMSNORM
            .get_or_init(|| std::env::var_os("MLX_DISABLE_FUSED_ADD_RMSNORM").is_some());
        if disabled
            || (!crate::accelerator::host_has_metal() && !crate::accelerator::cuda_ops_available())
        {
            return None;
        }
        match self.output_policy {
            RmsNormOutputPolicy::PreciseF32 => {
                if !crate::accelerator::cuda_ops_available() {
                    return None;
                }
                let x_dtype = x.dtype().ok()?;
                if !matches!(
                    x_dtype,
                    crate::array::DType::BFloat16 | crate::array::DType::Float16
                ) || res.dtype().ok()? != x_dtype
                    || self.weight.dtype().ok()? != crate::array::DType::Float32
                {
                    return None;
                }
                let mut h = std::ptr::null_mut();
                let mut normed = std::ptr::null_mut();
                if !unsafe {
                    sys::mlx_fused_add_rmsnorm_precise_f32_cuda(
                        x.handle.0,
                        res.handle.0,
                        self.weight.handle.0,
                        self.eps as f32,
                        &mut h,
                        &mut normed,
                    )
                } || h.is_null()
                    || normed.is_null()
                {
                    return None;
                }
                let h = MxArray::from_handle(h, "add_rmsnorm_precise_f32:h").ok()?;
                let normed = MxArray::from_handle(normed, "add_rmsnorm_precise_f32:normed").ok()?;
                return Some((h, normed));
            }
            RmsNormOutputPolicy::Native => {}
        }
        let mut h = std::ptr::null_mut();
        let mut normed = std::ptr::null_mut();
        if !unsafe {
            sys::mlx_fused_add_rmsnorm(
                x.handle.0,
                res.handle.0,
                self.weight.handle.0,
                self.eps_scalar.handle.0,
                &mut h,
                &mut normed,
            )
        } || h.is_null()
            || normed.is_null()
        {
            return None;
        }
        // Both pointers are non-null, so from_handle cannot fail.
        let h = MxArray::from_handle(h, "add_rmsnorm:h").ok()?;
        let normed = MxArray::from_handle(normed, "add_rmsnorm:normed").ok()?;
        Some((h, normed))
    }

    /// Fused sandwich norm boundary:
    ///   `h = x + post_norm.forward(delta)`
    ///   `normed = self.forward(h)`
    ///
    /// Dispatches one fused Metal/CUDA kernel (`mlx_fused_post_norm_add_pre_norm`)
    /// when both norms use `Native` output policy and GPU acceleration is active,
    /// keeping `delta` and `h` in registers for `H <= 8192`. Falls back cleanly
    /// to eager `post_norm.forward(delta)` + `x.add(...)` + `self.forward(&h)`.
    pub fn forward_post_norm_residual_pre_norm(
        &self,
        x: &MxArray,
        delta: &MxArray,
        post_norm: &RMSNorm,
    ) -> Result<(MxArray, MxArray)> {
        static DISABLE_FUSED_ADD_RMSNORM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let disabled = *DISABLE_FUSED_ADD_RMSNORM
            .get_or_init(|| std::env::var_os("MLX_DISABLE_FUSED_ADD_RMSNORM").is_some());
        if !disabled
            && self.is_native_policy()
            && post_norm.is_native_policy()
            && (crate::accelerator::host_has_metal() || crate::accelerator::cuda_ops_available())
        {
            let mut h = std::ptr::null_mut();
            let mut normed = std::ptr::null_mut();
            let ok = unsafe {
                sys::mlx_fused_post_norm_add_pre_norm(
                    x.handle.0,
                    delta.handle.0,
                    post_norm.weight.handle.0,
                    self.weight.handle.0,
                    post_norm.eps_f32(),
                    self.eps_f32(),
                    &mut h,
                    &mut normed,
                )
            };
            if ok && !h.is_null() && !normed.is_null() {
                let h = MxArray::from_handle(h, "post_norm_add_pre_norm:h")?;
                let normed = MxArray::from_handle(normed, "post_norm_add_pre_norm:normed")?;
                return Ok((h, normed));
            }
            if !h.is_null() {
                unsafe { sys::mlx_array_delete(h) };
            }
            if !normed.is_null() {
                unsafe { sys::mlx_array_delete(normed) };
            }
        }
        let post = post_norm.forward(delta)?;
        let h = x.add(&post)?;
        let normed = self.forward(&h)?;
        Ok((h, normed))
    }

    /// Evaluate RMSNorm in Float32 (casting input and weight to Float32) and
    /// cast the result back to the input dtype.
    pub fn set_precise_f32(&mut self) {
        self.output_policy = RmsNormOutputPolicy::PreciseF32;
    }

    /// Whether this layer evaluates RMSNorm in Float32 (`PreciseF32` policy).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn is_precise_f32(&self) -> bool {
        matches!(self.output_policy, RmsNormOutputPolicy::PreciseF32)
    }

    /// Whether this layer evaluates RMSNorm in Float32 (`PreciseF32` policy).
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn is_precise_f32(&self) -> bool {
        matches!(self.output_policy, RmsNormOutputPolicy::PreciseF32)
    }

    /// Whether this layer uses the default `Native` output policy (not `PreciseF32`).
    pub(crate) fn is_native_policy(&self) -> bool {
        matches!(self.output_policy, RmsNormOutputPolicy::Native)
    }

    /// Get the weight (scale) parameter
    pub fn get_weight(&self) -> MxArray {
        self.weight.clone()
    }

    /// The weight (scale) parameter, borrowed.
    pub fn weight(&self) -> &MxArray {
        &self.weight
    }

    /// The weight (scale) parameter, borrowed.
    pub fn weight_ref(&self) -> &MxArray {
        &self.weight
    }

    /// Mutable borrow of the weight (scale) parameter (for batched CUDA device promotion).
    pub(crate) fn weight_mut(&mut self) -> &mut MxArray {
        &mut self.weight
    }

    /// The epsilon (`f64`) configured on this layer.
    pub fn eps(&self) -> f64 {
        self.eps
    }

    /// The epsilon exactly as [`Self::forward`] hands it to `fast::rms_norm`.
    pub fn eps_f32(&self) -> f32 {
        self.eps as f32
    }

    /// Set the weight (scale) parameter
    pub fn set_weight(&mut self, weight: &MxArray) -> Result<()> {
        let shape = weight.shape()?;
        if shape.len() != 1 {
            return Err(Error::from_reason(format!(
                "RMSNorm weight must be 1D, got shape {:?}",
                shape.as_ref()
            )));
        }
        // Clone the Arc reference (no need to copy the underlying MLX array)
        self.weight = weight.clone();
        Ok(())
    }
}

pub struct LayerNorm {
    weight: MxArray,
    bias: MxArray,
    eps: f64,
}

impl LayerNorm {
    /// Create a new LayerNorm layer
    pub fn new(dims: u32, eps: Option<f64>) -> Result<Self> {
        let shape = vec![dims as i64];
        let weight = MxArray::ones(&shape, None)?;
        let bias = MxArray::zeros(&shape, None)?;

        Ok(Self {
            weight,
            bias,
            eps: eps.unwrap_or(1e-5),
        })
    }

    /// Forward pass: LayerNorm(x) = (x - mean) / sqrt(var + eps) * weight + bias
    /// Uses mx.fast.layer_norm for optimal performance (single fused Metal kernel)
    pub fn forward(&self, input: &MxArray) -> Result<MxArray> {
        let handle = unsafe {
            sys::mlx_fast_layer_norm(
                input.handle.0,
                self.weight.handle.0,
                self.bias.handle.0,
                self.eps as f32,
            )
        };
        MxArray::from_handle(handle, "fast_layer_norm")
    }

    /// Fused Metal/CUDA `h = x + (bias ? bias : 0) + res` and `normed = self.forward(h)`
    /// in one dispatch, emitting both `h` and `normed`.
    ///
    /// Returns `None` on contract miss or unsupported backends so callers can fall
    /// back cleanly to separate add + `self.forward(h)`.
    pub fn forward_bias_residual_add(
        &self,
        x: &MxArray,
        bias: Option<&MxArray>,
        res: &MxArray,
    ) -> Option<(MxArray, MxArray)> {
        if !crate::accelerator::host_has_metal() && !crate::accelerator::cuda_ops_available() {
            return None;
        }
        let mut h = std::ptr::null_mut();
        let mut normed = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_fused_add_bias_layernorm(
                x.handle.0,
                bias.map_or(std::ptr::null_mut(), |b| b.handle.0),
                res.handle.0,
                self.weight.handle.0,
                self.bias.handle.0,
                self.eps as f32,
                &mut h,
                &mut normed,
            )
        };
        if !ok || h.is_null() || normed.is_null() {
            if !h.is_null() {
                unsafe { sys::mlx_array_delete(h) };
            }
            if !normed.is_null() {
                unsafe { sys::mlx_array_delete(normed) };
            }
            return None;
        }
        let h = MxArray::from_handle(h, "add_bias_layernorm:h").ok()?;
        let normed = MxArray::from_handle(normed, "add_bias_layernorm:normed").ok()?;
        Some((h, normed))
    }
}

impl Clone for RMSNorm {
    fn clone(&self) -> Self {
        Self {
            weight: self.weight.clone(),
            eps: self.eps,
            eps_scalar: self.eps_scalar.clone(),
            output_policy: self.output_policy,
        }
    }
}

impl RMSNorm {
    /// Create an RMSNorm layer from pre-loaded weight
    ///
    /// # Arguments
    /// * `weight` - Scale parameter [dims]
    /// * `eps` - Small constant for numerical stability
    pub fn from_weight(weight: &MxArray, eps: Option<f64>) -> Result<Self> {
        let shape = weight.shape()?;
        if shape.len() != 1 {
            return Err(Error::from_reason(format!(
                "RMSNorm weight must be 1D, got shape {:?}",
                shape.as_ref()
            )));
        }
        let eps_val = eps.unwrap_or(1e-5);
        let eps_scalar = MxArray::from_float32(&[eps_val as f32], &[])?;

        Ok(Self {
            weight: weight.clone(),
            eps: eps_val,
            eps_scalar,
            output_policy: RmsNormOutputPolicy::Native,
        })
    }
}

impl Clone for LayerNorm {
    fn clone(&self) -> Self {
        Self {
            weight: self.weight.clone(),
            bias: self.bias.clone(),
            eps: self.eps,
        }
    }
}

impl LayerNorm {
    /// Get the weight (scale) parameter.
    pub fn get_weight(&self) -> MxArray {
        self.weight.clone()
    }

    /// Get the bias parameter
    pub fn get_bias(&self) -> MxArray {
        self.bias.clone()
    }

    pub fn from_weights(
        weight: &MxArray,
        bias: Option<&MxArray>,
        eps: Option<f64>,
    ) -> Result<Self> {
        let shape = weight.shape()?;
        if shape.len() != 1 {
            return Err(Error::from_reason(format!(
                "LayerNorm weight must be 1D, got shape {:?}",
                shape.as_ref()
            )));
        }

        let bias_arr = if let Some(b) = bias {
            let bias_shape = b.shape()?;
            if bias_shape.as_ref() != shape.as_ref() {
                return Err(Error::from_reason(format!(
                    "LayerNorm bias shape {:?} must match weight shape {:?}",
                    bias_shape.as_ref(),
                    shape.as_ref()
                )));
            }
            b.clone()
        } else {
            MxArray::zeros(&shape, Some(weight.dtype()?))?
        };

        Ok(Self {
            weight: weight.clone(),
            bias: bias_arr,
            eps: eps.unwrap_or(1e-5),
        })
    }
}

/// RMSNorm with optional SwiGLU gating.
///
/// When `gate` is provided: `swiglu(gate, rms_norm(x))`
/// When `gate` is None: `rms_norm(x)`
///
/// Lives beside `RMSNorm`/`LayerNorm`/`GroupedRMSNorm` — it has no model-
/// family dependencies (moved out of `models::qwen3_5`, which re-exports it
/// via `qwen3_5::rms_norm_gated`).
pub struct RMSNormGated {
    weight: MxArray,
    eps: f32,
}

impl RMSNormGated {
    pub fn new(dims: u32, eps: Option<f64>) -> Result<Self> {
        let weight = MxArray::ones(&[dims as i64], None)?;
        Ok(Self {
            weight,
            eps: eps.unwrap_or(1e-6) as f32,
        })
    }

    /// Forward pass with optional gating.
    pub fn forward(&self, x: &MxArray, gate: Option<&MxArray>) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_fast_rms_norm(x.handle.0, self.weight.handle.0, self.eps) };
        let normed = MxArray::from_handle(handle, "rms_norm_gated")?;
        match gate {
            Some(g) => Activations::swiglu_compiled(g, &normed),
            None => Ok(normed),
        }
    }

    pub fn get_weight(&self) -> MxArray {
        self.weight.clone()
    }

    /// The weight, borrowed, and the epsilon exactly as [`Self::forward`]
    /// hands them to `fast::rms_norm`.
    pub fn weight(&self) -> &MxArray {
        &self.weight
    }

    pub fn eps(&self) -> f32 {
        self.eps
    }

    pub fn set_weight(&mut self, weight: &MxArray) -> Result<()> {
        self.weight = weight.clone();
        Ok(())
    }
}

impl Clone for RMSNormGated {
    fn clone(&self) -> Self {
        Self {
            weight: self.weight.clone(),
            eps: self.eps,
        }
    }
}

/// Grouped RMSNorm (K2-Horizon).
///
/// HF remote-code semantics (`K2HorizonRMSNorm`, verified against
/// `IFM/K2-Horizon-7B-FP8` modeling file):
///
/// ```python
/// def forward(self, hidden_states):
///     input_dtype = hidden_states.dtype
///     hidden_states = hidden_states.to(torch.float32)
///     hidden_states = hidden_states.reshape(*hidden_states.shape[:-1], self.num_groups, -1)
///     variance = hidden_states.pow(2).mean(-1, keepdim=True)
///     hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
///     return (hidden_states.reshape(input_shape) * self.weight).to(input_dtype)
/// ```
///
/// Unlike plain [`RMSNorm`] (one variance over the whole hidden dim), the
/// variance is computed **per group** of `hidden_size / num_groups`
/// channels, so each group's statistics are independent. With
/// `num_groups == 1` this degenerates to ordinary RMSNorm.
///
/// Uses MLX's fused RMSNorm on a grouped f32 view, followed by the
/// full-width learned scale and a cast back to the input dtype.
pub struct GroupedRMSNorm {
    weight: MxArray,
    eps: f64,
    num_groups: i64,
}

impl GroupedRMSNorm {
    /// `hidden_size` is the last-dim extent of inputs; `num_groups`
    /// partitions it. `eps` is added to the per-group variance.
    pub fn new(hidden_size: i64, num_groups: i64, eps: f64) -> Result<Self> {
        if num_groups <= 0 || hidden_size % num_groups != 0 {
            return Err(Error::from_reason(format!(
                "GroupedRMSNorm: hidden_size ({hidden_size}) must be divisible by num_groups ({num_groups})"
            )));
        }
        let weight = MxArray::ones(&[hidden_size], Some(crate::array::DType::Float32))?;
        Ok(Self {
            weight,
            eps,
            num_groups,
        })
    }

    /// x: `[..., hidden_size]` → grouped-RMS-normalized, same shape.
    ///
    /// Normalization runs in f32 (per-group variance → `x * rsqrt`); the
    /// learned `weight` multiplies the f32-normalized tensor, then the
    /// result casts back to the input dtype — matching HF's
    /// `K2HorizonRMSNorm` op-for-op. The variance/normalize core uses the
    /// fused `fast.rms_norm` kernel on the `[..., G, C]` view (its Metal
    /// kernel accumulates in f32), so a call is 4 real kernels instead of
    /// the ~9 an elementwise port needs — this fires twice per layer per
    /// decode token, so the shape is load-bearing for decode speed.
    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let in_dtype = x.dtype()?;
        let shape = x.shape()?;
        let dims = shape.as_ref();
        let hidden = *dims
            .last()
            .ok_or_else(|| Error::from_reason("GroupedRMSNorm: input must have at least 1 dim"))?;
        let group_size = hidden / self.num_groups;

        // Cast to f32, reshape [..., H] → [..., G, C]. The fused kernel
        // normalizes over the last axis (per group) in f32 accumulators;
        // weight=None keeps the per-element multiply outside since the
        // binding requires a 1-D weight of size C while ours is H-sized.
        let x32 = x.astype(crate::array::DType::Float32)?;
        let mut grouped = dims.to_vec();
        let last = grouped.len() - 1;
        grouped[last] = self.num_groups;
        grouped.push(group_size);
        let xg = x32.reshape(&grouped)?;

        let handle =
            unsafe { sys::mlx_fast_rms_norm(xg.handle.0, std::ptr::null_mut(), self.eps as f32) };
        let normed = MxArray::from_handle(handle, "grouped_fast_rms_norm")?;

        // Back to [..., H], apply learned weight in f32, restore dtype.
        normed.reshape(dims)?.mul(&self.weight)?.astype(in_dtype)
    }

    /// Set the weight (scale) parameter
    pub fn set_weight(&mut self, weight: &MxArray) -> Result<()> {
        let shape = weight.shape()?;
        if shape.as_ref().len() != 1 {
            return Err(Error::from_reason(format!(
                "GroupedRMSNorm weight must be 1D, got shape {:?}",
                shape.as_ref()
            )));
        }
        self.weight = weight.astype(crate::array::DType::Float32)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_layer_norm_no_affine_matches_formula() {
        let eps = 1e-6_f32;
        let shape = [2i64, 3, 5];
        let last_dim = shape[2] as usize;
        let data: Vec<f32> = (0..(2 * 3 * 5))
            .map(|i| {
                let x = i as f32;
                (x * 0.37 - 4.2) + (x * 0.73).sin() * 2.5
            })
            .collect();

        let x = MxArray::from_float32(&data, &shape).unwrap();
        let out = layer_norm_no_affine(&x, eps).unwrap();
        assert_eq!(out.shape().unwrap().as_ref(), &shape);

        let actual = out.to_float32_vec().unwrap();
        assert_eq!(actual.len(), data.len());

        for (row_idx, (in_row, out_row)) in data
            .chunks_exact(last_dim)
            .zip(actual.chunks_exact(last_dim))
            .enumerate()
        {
            let mean = in_row.iter().map(|&v| f64::from(v)).sum::<f64>() / (last_dim as f64);
            let var = in_row
                .iter()
                .map(|&v| {
                    let d = f64::from(v) - mean;
                    d * d
                })
                .sum::<f64>()
                / (last_dim as f64);
            let inv_std = 1.0 / (var + f64::from(eps)).sqrt();

            for (col_idx, (&v, &got)) in in_row.iter().zip(out_row.iter()).enumerate() {
                let expected = ((f64::from(v) - mean) * inv_std) as f32;
                assert!(
                    (got - expected).abs() < 1e-5,
                    "row {} col {}: got {} vs expected {}",
                    row_idx,
                    col_idx,
                    got,
                    expected
                );
            }
        }
    }
}
