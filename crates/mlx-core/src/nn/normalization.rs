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

    /// Evaluate RMSNorm in Float32 (casting input and weight to Float32) and
    /// cast the result back to the input dtype.
    pub fn set_precise_f32(&mut self) {
        self.output_policy = RmsNormOutputPolicy::PreciseF32;
    }

    /// Whether this layer evaluates RMSNorm in Float32 (`PreciseF32` policy).
    pub(crate) fn is_precise_f32(&self) -> bool {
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
    use crate::array::DType;

    /// Reference in plain f32 element ops (no fused kernel anywhere) so the
    /// test verifies the *grouped* math, not just shape plumbing.
    fn reference_grouped_rms(
        x: &[f32],
        shape: &[i64],
        weight: &[f32],
        num_groups: i64,
        eps: f64,
    ) -> Vec<f32> {
        let hidden = *shape.last().unwrap() as usize;
        let rows = x.len() / hidden;
        let group_size = hidden / num_groups as usize;
        let mut out = vec![0.0f32; x.len()];
        for r in 0..rows {
            let row = &x[r * hidden..(r + 1) * hidden];
            for g in 0..num_groups as usize {
                let grp = &row[g * group_size..(g + 1) * group_size];
                let var = grp.iter().map(|v| v * v).sum::<f32>() / group_size as f32;
                let inv = (var as f64 + eps).sqrt().recip() as f32;
                for (i, v) in grp.iter().enumerate() {
                    let idx = g * group_size + i;
                    out[r * hidden + idx] = v * inv * weight[idx];
                }
            }
        }
        out
    }

    #[test]
    fn test_grouped_norm_matches_reference() {
        let hidden = 8i64;
        let num_groups = 2i64;
        let eps = 1e-6;
        let mut norm = GroupedRMSNorm::new(hidden, num_groups, eps).unwrap();
        let weight: Vec<f32> = (0..hidden).map(|i| 0.5 + i as f32 * 0.25).collect();
        norm.set_weight(&MxArray::from_float32(&weight, &[hidden]).unwrap())
            .unwrap();

        let x: Vec<f32> = (0..2 * 4 * hidden)
            .map(|i| (i as f32 * 0.37).sin() * 3.0)
            .collect();
        let input = MxArray::from_float32(&x, &[2, 4, hidden]).unwrap();
        let out = norm.forward(&input).unwrap();
        assert_eq!(out.shape().unwrap().as_ref(), &[2, 4, hidden]);

        let got = out.to_float32().unwrap().to_vec();
        let want = reference_grouped_rms(&x, &[2, 4, hidden], &weight, num_groups, eps);
        for (g, w) in got.iter().zip(want.iter()) {
            assert!((g - w).abs() < 1e-5, "got {g}, want {w}");
        }
    }

    #[test]
    fn test_single_group_equals_plain_rmsnorm() {
        // num_groups == 1 degenerates to ordinary RMSNorm.
        let hidden = 16i64;
        let mut grouped = GroupedRMSNorm::new(hidden, 1, 1e-6).unwrap();
        let weight: Vec<f32> = vec![1.0; hidden as usize];
        grouped
            .set_weight(&MxArray::from_float32(&weight, &[hidden]).unwrap())
            .unwrap();
        let plain = RMSNorm::new(hidden as u32, Some(1e-6)).unwrap();

        let x: Vec<f32> = (0..hidden).map(|i| i as f32 * 0.5 - 2.0).collect();
        let input = MxArray::from_float32(&x, &[hidden]).unwrap();
        let a = grouped
            .forward(&input)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let b = plain
            .forward(&input)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        for (x, y) in a.iter().zip(b.iter()) {
            assert!((x - y).abs() < 1e-5, "grouped {x} vs plain {y}");
        }
    }

    #[test]
    fn test_dtype_roundtrip_bf16() {
        let mut norm = GroupedRMSNorm::new(8, 4, 1e-6).unwrap();
        norm.set_weight(&MxArray::from_float32(&[1.0; 8], &[8]).unwrap())
            .unwrap();
        let x: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let input = MxArray::from_float32(&x, &[8])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let out = norm.forward(&input).unwrap();
        assert_eq!(out.dtype().unwrap(), DType::BFloat16);
        assert_eq!(out.shape().unwrap().as_ref(), &[8]);
    }

    /// Fused add_rmsnorm must be bit-identical to `x.add(res)` + `norm.forward`
    /// across dtypes and row counts — the kernel mirrors the stock
    /// rms_single_row/rms_looped element mapping and reduction order.
    #[test]
    fn test_fused_add_rmsnorm_bit_exact() {
        if !unsafe { sys::mlx_metal_is_available() } {
            return;
        }
        let eps = 1e-6f64;
        for dtype in [DType::Float32, DType::Float16, DType::BFloat16] {
            for shape in [
                vec![1i64, 256i64],
                vec![7, 2560],
                vec![8, 128],
                vec![1, 4096],
                vec![1, 7, 2560],
                vec![2, 3, 128],
                // Above 4096 the kernel mirrors rms_looped (Qwen3.8 hidden
                // 5120, draft rows 8, verify rows 1..8).
                vec![1, 5120],
                vec![7, 5120],
                vec![8, 5120],
                vec![1, 8, 5120],
                vec![1, 6144],
            ] {
                let hidden = *shape.last().unwrap();
                let mut norm = RMSNorm::new(hidden as u32, Some(eps)).unwrap();
                let weight: Vec<f32> = (0..hidden)
                    .map(|i| 0.8 + (i as f32 * 0.01).sin() * 0.4)
                    .collect();
                norm.set_weight(
                    &MxArray::from_float32(&weight, &[hidden])
                        .unwrap()
                        .astype(dtype)
                        .unwrap(),
                )
                .unwrap();
                let n = shape.iter().product::<i64>() as usize;
                let xv: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin() * 2.0).collect();
                let rv: Vec<f32> = (0..n).map(|i| (i as f32 * 0.53).cos()).collect();
                let x = MxArray::from_float32(&xv, &shape)
                    .unwrap()
                    .astype(dtype)
                    .unwrap();
                let res = MxArray::from_float32(&rv, &shape)
                    .unwrap()
                    .astype(dtype)
                    .unwrap();

                let (h, normed) = norm
                    .forward_residual_add(&x, &res)
                    .expect("fused path declined a valid contract");
                let h_ref = x.add(&res).unwrap();
                let normed_ref = norm.forward(&h_ref).unwrap();
                assert_eq!(h.shape().unwrap().as_ref(), shape.as_slice());
                assert_eq!(normed.shape().unwrap().as_ref(), shape.as_slice());

                assert_eq!(
                    h.to_float32().unwrap().to_vec(),
                    h_ref.to_float32().unwrap().to_vec(),
                    "h mismatch dtype={dtype:?} shape={shape:?}"
                );
                assert_eq!(
                    normed.to_float32().unwrap().to_vec(),
                    normed_ref.to_float32().unwrap().to_vec(),
                    "normed mismatch dtype={dtype:?} shape={shape:?}"
                );
            }
        }
    }

    /// Shape/dtype contract violations must return None so callers fall back.
    #[test]
    fn test_fused_add_rmsnorm_contract_misses() {
        if !unsafe { sys::mlx_metal_is_available() } {
            return;
        }
        let norm = RMSNorm::new(64, Some(1e-6)).unwrap();
        let x = MxArray::from_float32(&vec![0.1; 4 * 64], &[4, 64]).unwrap();
        let res = MxArray::from_float32(&vec![0.1; 4 * 64], &[4, 64]).unwrap();
        // Weight dtype mismatch (weight stays f32, x is bf16) → decline.
        let xb = x.astype(DType::BFloat16).unwrap();
        let rb = res.astype(DType::BFloat16).unwrap();
        assert!(norm.forward_residual_add(&xb, &rb).is_none());
        // Shape mismatch between x and res → decline.
        let res_bad = MxArray::from_float32(&vec![0.1; 4 * 32], &[4, 32]).unwrap();
        assert!(norm.forward_residual_add(&x, &res_bad).is_none());
    }

    #[test]
    fn test_rms_norm_precise_f32_bf16_input_matches_reference() {
        let eps = 1e-6f64;
        let hidden = 16i64;
        let mut norm = RMSNorm::new(hidden as u32, Some(eps)).unwrap();
        // High-precision FP32 weight values that would lose precision if downcast to BF16.
        let w_vals: Vec<f32> = (0..hidden)
            .map(|i| 1.0 + (i as f32 + 1.0) * 0.001_357_9)
            .collect();
        let w_f32 = MxArray::from_float32(&w_vals, &[hidden]).unwrap();
        norm.set_weight(&w_f32).unwrap();
        norm.set_precise_f32();

        assert_eq!(norm.weight().dtype().unwrap(), DType::Float32);

        let x_vals: Vec<f32> = (0..2 * hidden)
            .map(|i| ((i as f32) * 0.37).sin() * 2.5)
            .collect();
        let x_bf16 = MxArray::from_float32(&x_vals, &[2, hidden])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let res_bf16 = MxArray::from_float32(&vec![0.25; (2 * hidden) as usize], &[2, hidden])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        if crate::accelerator::cuda_ops_available() {
            let (h_fused, normed_fused) = norm
                .forward_residual_add(&x_bf16, &res_bf16)
                .expect("CUDA PreciseF32 fused residual-add declined a valid contract");
            let h_ref = x_bf16.add(&res_bf16).unwrap();
            let normed_ref = norm.forward(&h_ref).unwrap();
            assert_eq!(h_fused.dtype().unwrap(), DType::BFloat16);
            assert_eq!(normed_fused.dtype().unwrap(), DType::BFloat16);
            assert_eq!(h_fused.shape().unwrap().as_ref(), &[2, hidden]);
            assert_eq!(normed_fused.shape().unwrap().as_ref(), &[2, hidden]);
            assert_eq!(
                h_fused.to_float32().unwrap().to_vec(),
                h_ref.to_float32().unwrap().to_vec(),
                "PreciseF32 fused residual-add h mismatch"
            );
            for (got, want) in normed_fused
                .to_float32()
                .unwrap()
                .iter()
                .zip(normed_ref.to_float32().unwrap().iter())
            {
                assert!(
                    (got - want).abs() <= 1e-5,
                    "PreciseF32 fused residual-add normed mismatch: got {got}, want {want}"
                );
            }
        } else {
            // Non-CUDA PreciseF32 declines the fused residual-add kernel so callers fall back.
            assert!(norm.forward_residual_add(&x_bf16, &res_bf16).is_none());
        }

        let out = norm.forward(&x_bf16).unwrap();
        assert_eq!(out.dtype().unwrap(), DType::BFloat16);
        assert_eq!(out.shape().unwrap().as_ref(), &[2, hidden]);

        // Explicit FP32 reference: rms_norm(x.astype(f32), w_f32, eps).astype(bf16)
        let x_f32 = x_bf16.astype(DType::Float32).unwrap();
        let ref_handle =
            unsafe { sys::mlx_fast_rms_norm(x_f32.handle.0, w_f32.handle.0, eps as f32) };
        let expected = MxArray::from_handle(ref_handle, "ref_precise_f32")
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        assert_eq!(
            out.to_float32().unwrap().to_vec(),
            expected.to_float32().unwrap().to_vec()
        );
    }

    #[test]
    fn test_fused_add_bias_layernorm_matches_eager() {
        if !crate::accelerator::host_has_metal() && !crate::accelerator::cuda_ops_available() {
            return;
        }
        let eps = 1e-5f64;
        for (dtype, tol) in [
            (DType::Float32, 1e-5_f32),
            (DType::Float16, 2e-2_f32),
            (DType::BFloat16, 6e-2_f32),
        ] {
            for shape in [
                vec![1i64, 13i64],
                vec![4, 256],
                vec![2, 7, 1280],
                vec![1, 4096],
                // Verify rows > 4096 (audio clip lengths) are NOT artificially capped at 4096.
                vec![5000, 64],
            ] {
                let hidden = *shape.last().unwrap();
                let w_vals: Vec<f32> = (0..hidden)
                    .map(|i| 0.7 + (i as f32 * 0.03).sin() * 0.5)
                    .collect();
                let lnb_vals: Vec<f32> = (0..hidden)
                    .map(|i| (i as f32 * 0.07).cos() * 0.25)
                    .collect();
                let b_vals: Vec<f32> = (0..hidden).map(|i| (i as f32 * 0.11).sin() * 0.3).collect();

                let w = MxArray::from_float32(&w_vals, &[hidden])
                    .unwrap()
                    .astype(dtype)
                    .unwrap();
                let ln_b = MxArray::from_float32(&lnb_vals, &[hidden])
                    .unwrap()
                    .astype(dtype)
                    .unwrap();
                let bias = MxArray::from_float32(&b_vals, &[hidden])
                    .unwrap()
                    .astype(dtype)
                    .unwrap();
                let ln = LayerNorm::from_weights(&w, Some(&ln_b), Some(eps)).unwrap();

                let n = shape.iter().product::<i64>() as usize;
                let xv: Vec<f32> = (0..n).map(|i| (i as f32 * 0.17).sin() * 2.0).collect();
                let rv: Vec<f32> = (0..n).map(|i| (i as f32 * 0.29).cos() * 1.5).collect();
                let x = MxArray::from_float32(&xv, &shape)
                    .unwrap()
                    .astype(dtype)
                    .unwrap();
                let res = MxArray::from_float32(&rv, &shape)
                    .unwrap()
                    .astype(dtype)
                    .unwrap();

                for with_bias in [false, true] {
                    let b_opt = with_bias.then_some(&bias);
                    let (h, normed) = ln
                        .forward_bias_residual_add(&x, b_opt, &res)
                        .expect("fused add_bias_layernorm declined valid contract");
                    assert_eq!(h.dtype().unwrap(), dtype);
                    assert_eq!(normed.dtype().unwrap(), dtype);
                    assert_eq!(h.shape().unwrap().as_ref(), shape.as_slice());
                    assert_eq!(normed.shape().unwrap().as_ref(), shape.as_slice());

                    // Compare against the actual Rust fallback:
                    //   with_bias = bias.map_or(x, |b| x.add(b))
                    //   h_ref = with_bias.add(res)
                    //   normed_ref = ln.forward(h_ref)
                    let with_bias_ref = match b_opt {
                        Some(b) => x.add(b).unwrap(),
                        None => x.clone(),
                    };
                    let h_ref = with_bias_ref.add(&res).unwrap();
                    let normed_ref = ln.forward(&h_ref).unwrap();

                    let got_h = h.to_float32_vec().unwrap();
                    let want_h = h_ref.to_float32_vec().unwrap();
                    let got_n = normed.to_float32_vec().unwrap();
                    let want_n = normed_ref.to_float32_vec().unwrap();
                    assert_eq!(
                        got_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        want_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "h mismatch dtype={dtype:?} shape={shape:?} bias={with_bias}"
                    );
                    for (i, (gn, wn)) in got_n.iter().zip(&want_n).enumerate() {
                        assert!(
                            (gn - wn).abs() <= tol * (1.0 + wn.abs()),
                            "normed mismatch dtype={dtype:?} shape={shape:?} bias={with_bias} idx={i}: got {gn} want {wn}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_fused_add_bias_layernorm_bf16_cancellation_bit_exact() {
        if !crate::accelerator::host_has_metal() && !crate::accelerator::cuda_ops_available() {
            return;
        }
        // In BF16 (7-bit mantissa), 1.0 + 2^-8 rounds to 1.0 (tie-to-even), so
        // (1.0 + 2^-8) + (-1.0) == 0.0 when x + bias rounds to BF16 before adding
        // res, whereas keeping x + bias in F32 before adding res produces 2^-8.
        let hidden = 16i64;
        let eps = 1e-5f64;
        let half_ulp = 2.0_f32.powi(-8);
        let one_ulp = 2.0_f32.powi(-7);

        let w = MxArray::from_float32(
            &(0..hidden)
                .map(|i| 0.8 + (i as f32) * 0.05)
                .collect::<Vec<_>>(),
            &[hidden],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let ln_b = MxArray::from_float32(
            &(0..hidden)
                .map(|i| -0.2 + (i as f32) * 0.03)
                .collect::<Vec<_>>(),
            &[hidden],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let ln = LayerNorm::from_weights(&w, Some(&ln_b), Some(eps)).unwrap();

        // Row 0: pure cancellation (x = 1.0, bias = 2^-8, res = -1.0) -> h == 0.0.
        // Row 1: alternating cancellation (2^-8 -> 0.0) and non-cancellation (2^-7 -> 2^-7)
        //        so LayerNorm mean/variance also depend on exact intermediate rounding.
        let mut x_vals = vec![1.0_f32; (2 * hidden) as usize];
        let mut res_vals = vec![-1.0_f32; (2 * hidden) as usize];
        for c in 0..hidden as usize {
            if c % 2 == 1 {
                // On row 1 odd lanes, set res = -1.0 + 2^-7 so only even lanes cancel to 0.0
                // while bias stays uniform 2^-8 across the hidden axis.
                res_vals[hidden as usize + c] = -1.0 + one_ulp;
                x_vals[hidden as usize + c] = 1.0;
            }
        }
        let bias = MxArray::from_float32(&vec![half_ulp; hidden as usize], &[hidden])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let x = MxArray::from_float32(&x_vals, &[2, hidden])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let res = MxArray::from_float32(&res_vals, &[2, hidden])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let (h, normed) = ln
            .forward_bias_residual_add(&x, Some(&bias), &res)
            .expect("fused add_bias_layernorm declined valid BF16 contract");
        let biased = x.add(&bias).unwrap();
        let h_ref = biased.add(&res).unwrap();
        let normed_ref = ln.forward(&h_ref).unwrap();

        let got_h = h.to_float32_vec().unwrap();
        let want_h = h_ref.to_float32_vec().unwrap();
        // Verify row 0 actually cancelled to exact 0.0 (proving BF16 rounding of x + bias).
        assert!(
            got_h[..hidden as usize].iter().all(|&v| v == 0.0),
            "expected BF16 cancellation to 0.0 on row 0, got {:?}",
            &got_h[..hidden as usize]
        );
        assert_eq!(
            got_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "BF16 cancellation h must be bit-identical to Rust fallback"
        );

        let got_n = normed.to_float32_vec().unwrap();
        let want_n = normed_ref.to_float32_vec().unwrap();
        for (i, (gn, wn)) in got_n.iter().zip(&want_n).enumerate() {
            assert!(
                (gn - wn).abs() <= 2e-2 * (1.0 + wn.abs()),
                "BF16 cancellation normed mismatch idx={i}: got {gn} want {wn}"
            );
        }
    }

    #[test]
    fn test_fused_add_bias_layernorm_bf16_affine_cast_bit_exact() {
        if !crate::accelerator::host_has_metal() && !crate::accelerator::cuda_ops_available() {
            return;
        }
        // Alternating residual ±0.0625 with x = 0, eps = 1e-5 gives
        // (h - mean) * rsqrt(var + eps) ≈ ±0.998721.
        // Pinned MLX casts that normalized value to BF16 (±1.0) BEFORE multiplying
        // by weight (256.0) and adding ln_bias (-256.0), yielding exact 0.0 on the
        // positive lanes. Computing the affine transform in FP32 before casting to
        // BF16 would yield ~-0.328125 instead.
        let hidden = 16i64;
        let rows = 2i64;
        let eps = 1e-5f64;

        let w = MxArray::from_float32(&vec![256.0_f32; hidden as usize], &[hidden])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let ln_b = MxArray::from_float32(&vec![-256.0_f32; hidden as usize], &[hidden])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let ln = LayerNorm::from_weights(&w, Some(&ln_b), Some(eps)).unwrap();

        let x = MxArray::zeros(&[rows, hidden], Some(DType::BFloat16)).unwrap();
        let bias_zero = MxArray::zeros(&[hidden], Some(DType::BFloat16)).unwrap();
        let res_vals: Vec<f32> = (0..(rows * hidden) as usize)
            .map(|i| if i % 2 == 0 { 0.0625 } else { -0.0625 })
            .collect();
        let res = MxArray::from_float32(&res_vals, &[rows, hidden])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        for with_bias in [false, true] {
            let b_opt = with_bias.then_some(&bias_zero);
            let (h, normed) = ln
                .forward_bias_residual_add(&x, b_opt, &res)
                .expect("fused add_bias_layernorm declined valid BF16 contract");
            let with_bias_ref = match b_opt {
                Some(b) => x.add(b).unwrap(),
                None => x.clone(),
            };
            let h_ref = with_bias_ref.add(&res).unwrap();
            let normed_ref = ln.forward(&h_ref).unwrap();

            let got_h = h.to_float32_vec().unwrap();
            let want_h = h_ref.to_float32_vec().unwrap();
            let got_n = normed.to_float32_vec().unwrap();
            let want_n = normed_ref.to_float32_vec().unwrap();

            for (i, &val) in got_n.iter().enumerate() {
                if i % 2 == 0 {
                    assert_eq!(
                        val, 0.0,
                        "with_bias={with_bias} lane {i}: expected exact 0.0 from pre-affine BF16 cast, got {val}"
                    );
                }
            }
            assert_eq!(
                got_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "with_bias={with_bias}: h must match eager bit-for-bit"
            );
            assert_eq!(
                got_n.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want_n.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "with_bias={with_bias}: normed must match eager LayerNorm::forward bit-for-bit"
            );
        }

        // Non-power-of-two weight: [1, -1, 0] with eps=1e-5, w=127.5, ln_bias=-156.0.
        // Verifies fused LayerNorm matches the backend's eager `LayerNorm::forward`
        // bit-for-bit on non-power-of-two affine weights (CUDA accumulates `w * norm_t
        // + ln_bias` in FP32 -> 0.38671875; Metal rounds `w * norm_t` in BF16 -> 0.0).
        let w3 = MxArray::from_float32(&[127.5_f32; 3], &[3])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let lnb3 = MxArray::from_float32(&[-156.0_f32; 3], &[3])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let ln3 = LayerNorm::from_weights(&w3, Some(&lnb3), Some(eps)).unwrap();
        let x3 = MxArray::zeros(&[1, 3], Some(DType::BFloat16)).unwrap();
        let res3 = MxArray::from_float32(&[1.0_f32, -1.0, 0.0], &[1, 3])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let (_, got3) = ln3
            .forward_bias_residual_add(&x3, None, &res3)
            .expect("fused add_bias_layernorm declined valid [1, 3] BF16 contract");
        let want3 = ln3.forward(&res3).unwrap();
        assert_eq!(
            got3.to_float32_vec()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            want3
                .to_float32_vec()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "non-power-of-two BF16 affine product rounding must match eager LayerNorm::forward bit-for-bit"
        );
    }

    #[test]
    fn test_fused_add_bias_layernorm_contract_misses() {
        if !crate::accelerator::host_has_metal() && !crate::accelerator::cuda_ops_available() {
            return;
        }
        let ln = LayerNorm::new(64, Some(1e-5)).unwrap();
        let x = MxArray::from_float32(&vec![0.1; 4 * 64], &[4, 64]).unwrap();
        let res = MxArray::from_float32(&vec![0.2; 4 * 64], &[4, 64]).unwrap();
        // Dtype mismatch between weight (f32) and x (bf16) -> None
        let xb = x.astype(DType::BFloat16).unwrap();
        let rb = res.astype(DType::BFloat16).unwrap();
        assert!(ln.forward_bias_residual_add(&xb, None, &rb).is_none());
        // Shape mismatch -> None
        let res_bad = MxArray::from_float32(&vec![0.1; 4 * 32], &[4, 32]).unwrap();
        assert!(ln.forward_bias_residual_add(&x, None, &res_bad).is_none());
        // Non-1D broadcastable bias `[2, 1]` on `[2, 2]` must NOT be reinterpreted as `[2]`
        let ln2 = LayerNorm::new(2, Some(1e-5)).unwrap();
        let x2 = MxArray::zeros(&[2, 2], Some(DType::Float32)).unwrap();
        let res2 = MxArray::zeros(&[2, 2], Some(DType::Float32)).unwrap();
        let bias_col = MxArray::from_float32(&[1.0, 3.0], &[2, 1]).unwrap();
        assert!(
            ln2.forward_bias_residual_add(&x2, Some(&bias_col), &res2)
                .is_none(),
            "broadcast [2, 1] bias must decline fused channel-bias fast path"
        );
        // Axis > 4096 -> None
        let ln_big = LayerNorm::new(4097, Some(1e-5)).unwrap();
        let x_big = MxArray::zeros(&[1, 4097], Some(DType::Float32)).unwrap();
        assert!(
            ln_big
                .forward_bias_residual_add(&x_big, None, &x_big)
                .is_none()
        );
    }
}
