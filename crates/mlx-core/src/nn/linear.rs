use crate::array::{DType, MxArray};
use napi::bindgen_prelude::*;
use std::borrow::Cow;
use std::ffi::{CStr, CString};

/// Zero-allocation lookup for well-known MLX quantization mode strings, falling
/// back to a heap `CString` only for unknown/custom modes.
#[inline]
fn quant_mode_cstr(mode: &str) -> Result<Cow<'static, CStr>> {
    match mode {
        "affine" => Ok(Cow::Borrowed(c"affine")),
        "mxfp4" => Ok(Cow::Borrowed(c"mxfp4")),
        "mxfp8" => Ok(Cow::Borrowed(c"mxfp8")),
        "nvfp4" => Ok(Cow::Borrowed(c"nvfp4")),
        other => Ok(Cow::Owned(CString::new(other).map_err(|_| {
            Error::from_reason("Invalid quantized linear mode string")
        })?)),
    }
}

// ============================================
// Linear Layer (supports optional quantized backend)
// ============================================

/// Quantized weight storage for Linear.
struct QuantizedBackend {
    weight: MxArray,         // Packed uint32 [out, in_packed]
    scales: MxArray,         // Quantization scales
    biases: Option<MxArray>, // Quantization biases (affine mode)
    group_size: i32,
    bits: i32,
    mode: String,
}

pub struct Linear {
    weight: MxArray,
    /// Pre-transposed weight [in_features, out_features] for efficient matmul.
    /// Avoids creating a transpose graph node on every forward() call.
    weight_t: MxArray,
    bias: Option<MxArray>,
    in_features: u32,
    out_features: u32,
    /// When set, `forward()` uses quantized_matmul instead of plain matmul.
    quantized: Option<QuantizedBackend>,
}

impl Linear {
    /// Create a new Linear layer
    pub fn new(in_features: u32, out_features: u32, use_bias: Option<bool>) -> Result<Self> {
        // Initialize weight with Xavier/Glorot uniform initialization
        let scale = (6.0 / (in_features + out_features) as f64).sqrt();

        // Create weight matrix [out_features, in_features]
        let weight_shape = [out_features as i64, in_features as i64];
        let weight = MxArray::random_uniform(&weight_shape, -scale, scale, None)?;
        let weight_t = weight.transpose(Some(&[1, 0]))?;

        // Create bias if needed
        let bias = if use_bias.unwrap_or(true) {
            let bias_shape = [out_features as i64];
            Some(MxArray::zeros(&bias_shape, None)?)
        } else {
            None
        };

        Ok(Self {
            weight,
            weight_t,
            bias,
            in_features,
            out_features,
            quantized: None,
        })
    }

    /// Forward pass: y = xW^T + b
    /// When quantized, uses fused dequantize+matmul GPU kernels where eligible.
    pub fn forward(&self, input: &MxArray) -> Result<MxArray> {
        if let Some(ref q) = self.quantized {
            let activation_dtype = input.dtype()?;
            // On Metal, bias-free affine projections with F32 sidecars avoid
            // FP32 output promotion for small decode batches via the fused kernel.
            if self.bias.is_none()
                && q.mode == "affine"
                && activation_dtype == DType::BFloat16
                && q.biases.is_some()
                && crate::accelerator::metal_ops_available()
                && q.scales.dtype()? == DType::Float32
                && let Some(out) = crate::kernels::linear::affine_bf16_matmul_few(
                    input,
                    &q.weight,
                    &q.scales,
                    q.biases.as_ref(),
                    q.group_size,
                    q.bits,
                )?
            {
                return Ok(out);
            }

            if crate::accelerator::cuda_ops_available()
                && activation_dtype == DType::BFloat16
                && !crate::autograd::in_grad_tracing()
            {
                let apply_bias_bf16 = |mut out: MxArray| -> Result<MxArray> {
                    if let Some(ref b) = self.bias {
                        out = out.add(b)?;
                        if out.dtype()? != DType::BFloat16 {
                            out = out.astype(DType::BFloat16)?;
                        }
                    }
                    Ok(out)
                };

                if q.mode == "mxfp8"
                    && q.bits == 8
                    && q.group_size == 32
                    && q.biases.is_none()
                    && q.scales.dtype()? == DType::Uint8
                {
                    if let Some(out) =
                        crate::kernels::linear::mxfp8_few(input, &q.weight, &q.scales)?
                    {
                        return apply_bias_bf16(out);
                    }
                    if let Some(out) = crate::kernels::linear::mxfp8_prefill(
                        input,
                        &q.weight,
                        &q.scales,
                        None,
                        crate::kernels::linear::Mxfp8PrefillMode::Bf16Tc,
                    )? {
                        return apply_bias_bf16(out);
                    }
                } else if q.mode == "affine" {
                    let scales_dtype = q.scales.dtype()?;
                    let bf16_sidecars = scales_dtype == DType::BFloat16
                        && match q.biases.as_ref() {
                            Some(b) => b.dtype()? == DType::BFloat16,
                            None => true,
                        };
                    // Affine QMM with F32/F16 sidecars promotes to FP32 before adding
                    // `self.bias`. Only take BF16-output CUDA fast paths when
                    // `self.bias.is_none()` or sidecars are already BF16 (matching Metal's
                    // contract above and avoiding FP32->BF16 bias cancellation).
                    // For Q8-g64 with BF16 asymmetric sidecars, stay on MLX native
                    // `cu::qmv_kernel`/`qmm_sm80` (benchmarks prove it beats
                    // `mlx_affine_q8_g64_few_cuda`); only intercept F32/F16 sidecars
                    // (avoiding native FP32 promotion + extra astype/copy launches) or
                    // symmetric Q8-g64 (`q.biases.is_none()`).
                    let q8_few_eligible = q.bits == 8
                        && (self.bias.is_none() || bf16_sidecars)
                        && (q.group_size == 32
                            || (q.group_size == 64
                                && ((!bf16_sidecars && self.bias.is_none())
                                    || q.biases.is_none())));
                    if q8_few_eligible {
                        if let Some(out) = crate::kernels::linear::affine_bf16_matmul_few(
                            input,
                            &q.weight,
                            &q.scales,
                            q.biases.as_ref(),
                            q.group_size,
                            q.bits,
                        )? {
                            return apply_bias_bf16(out);
                        }
                        if q.group_size == 32
                            && scales_dtype == DType::Float16
                            && let Some(out) = crate::kernels::linear::q8_prefill_cuda(
                                input,
                                &q.weight,
                                &q.scales,
                                q.biases.as_ref(),
                                -2,
                                q.biases.is_some(),
                            )?
                        {
                            return apply_bias_bf16(out);
                        }
                    } else if q.bits == 4
                        && q.group_size == 64
                        && let Some(ref biases) = q.biases
                        && bf16_sidecars
                        && let Some(out) = crate::kernels::linear::affine_q4_g64_matmul_few(
                            input, &q.weight, &q.scales, biases,
                        )?
                    {
                        return apply_bias_bf16(out);
                    }
                }
            }

            let mode_c = quant_mode_cstr(q.mode.as_str())?;
            let biases_ptr = q
                .biases
                .as_ref()
                .map_or(std::ptr::null_mut(), |b| b.as_raw_ptr());

            let handle = unsafe {
                mlx_sys::mlx_quantized_matmul(
                    input.as_raw_ptr(),
                    q.weight.as_raw_ptr(),
                    q.scales.as_raw_ptr(),
                    biases_ptr,
                    true, // transpose
                    q.group_size,
                    q.bits,
                    mode_c.as_ptr(),
                )
            };
            let mut result = MxArray::from_handle(handle, "quantized_linear_forward")?;

            if let Some(ref b) = self.bias {
                result = result.add(b)?;
            }

            // Affine QMM promotes mixed activation/sidecar dtypes to FP32.
            // Retain that arithmetic through the additive linear bias, then
            // match the dense Linear contract at the projection boundary.
            if result.dtype()? != activation_dtype {
                result = result.astype(activation_dtype)?;
            }
            Ok(result)
        } else if let Some(ref b) = self.bias {
            input.addmm(b, &self.weight_t, None, None)
        } else {
            if let Some(out) = crate::kernels::linear::bf16_matmul_few(
                input,
                &self.weight,
                i64::from(self.out_features),
            )? {
                return Ok(out);
            }
            input.matmul(&self.weight_t)
        }
    }

    /// Set new weights (dense bf16)
    pub fn set_weight(&mut self, weight: &MxArray) -> Result<()> {
        let ndim = weight.ndim()?;
        if ndim != 2
            || weight.shape_at(0)? != self.out_features as i64
            || weight.shape_at(1)? != self.in_features as i64
        {
            return Err(Error::from_reason(format!(
                "Weight shape mismatch: expected [{}, {}], got {:?}",
                self.out_features,
                self.in_features,
                weight.shape()?.as_ref()
            )));
        }
        self.weight_t = weight.transpose(Some(&[1, 0]))?;
        self.weight = weight.clone();
        self.quantized = None;
        Ok(())
    }

    /// Load quantized weights. `forward()` will use quantized_matmul.
    ///
    /// EAGERLY constructs an (unevaluated) dequant graph for the dense `weight`
    /// — `mlx_dequantize` is called here at load, building the graph node now;
    /// MLX's laziness means the actual dense table only materializes on the
    /// first `eval`/use of `get_weight()` (e.g. a tied-embedding lm_head
    /// matmul). Callers whose `forward()` path never reads `get_weight()` (it
    /// uses the quantized backend directly) thus keep the weight packed-only
    /// resident, since the dequant node is never evaluated.
    pub fn load_quantized(
        &mut self,
        weight: &MxArray,
        scales: &MxArray,
        biases: Option<&MxArray>,
        group_size: i32,
        bits: i32,
    ) -> Result<()> {
        self.load_quantized_mode(weight, scales, biases, group_size, bits, "affine")
    }

    /// Mode-aware packed load used by model families that support MLX's
    /// microscaling formats in addition to affine integer packing.
    pub fn load_quantized_mode(
        &mut self,
        weight: &MxArray,
        scales: &MxArray,
        biases: Option<&MxArray>,
        group_size: i32,
        bits: i32,
        mode: &str,
    ) -> Result<()> {
        // Verify out_features matches
        if weight.shape_at(0)? != self.out_features as i64 {
            return Err(Error::from_reason(format!(
                "Quantized weight out_features mismatch: expected {}, got {}",
                self.out_features,
                weight.shape_at(0)?
            )));
        }

        // Dequantize for get_weight() (used by tied embeddings path)
        let biases_ptr = biases.map_or(std::ptr::null_mut(), |b| b.as_raw_ptr());
        let mode_c = quant_mode_cstr(mode)?;
        let handle = unsafe {
            mlx_sys::mlx_dequantize(
                weight.as_raw_ptr(),
                scales.as_raw_ptr(),
                biases_ptr,
                group_size,
                bits,
                -1,
                mode_c.as_ptr(),
            )
        };
        self.weight = MxArray::from_handle(handle, "dequantize_linear")?;

        self.quantized = Some(QuantizedBackend {
            weight: weight.clone(),
            scales: scales.clone(),
            biases: biases.cloned(),
            group_size,
            bits,
            mode: mode.to_string(),
        });
        Ok(())
    }

    /// Set new bias
    pub fn set_bias(&mut self, bias: Option<&MxArray>) -> Result<()> {
        if let Some(b) = bias {
            let ndim = b.ndim()?;
            if ndim != 1 || b.shape_at(0)? != self.out_features as i64 {
                return Err(Error::from_reason(format!(
                    "Bias shape mismatch: expected [{}], got {:?}",
                    self.out_features,
                    b.shape()?.as_ref()
                )));
            }
            self.bias = Some(b.copy()?);
        } else {
            self.bias = None;
        }
        Ok(())
    }

    /// Get the weight matrix (always dense bf16)
    pub fn get_weight(&self) -> MxArray {
        self.weight.clone()
    }

    /// Borrow the weight matrix without cloning the underlying handle
    pub fn weight_ref(&self) -> &MxArray {
        &self.weight
    }

    /// Borrow the pre-transposed weight matrix `[in_features, out_features]`
    pub(crate) fn weight_t_ref(&self) -> &MxArray {
        &self.weight_t
    }

    /// Get the bias vector (if present)
    pub fn get_bias(&self) -> Option<MxArray> {
        self.bias.clone()
    }

    /// Borrow the bias vector (if present) without cloning the underlying handle
    pub fn bias_ref(&self) -> Option<&MxArray> {
        self.bias.as_ref()
    }

    /// Whether this linear layer uses quantized weights
    pub fn is_quantized(&self) -> bool {
        self.quantized.is_some()
    }

    /// Expected output dtype of [`Self::forward`] for `activation_dtype`
    /// without materializing or dequantizing weights.
    pub(crate) fn expected_output_dtype(&self, activation_dtype: DType) -> Option<DType> {
        if self.quantized.is_some() {
            // Quantized `Linear::forward` casts back to `activation_dtype`.
            return Some(activation_dtype);
        }
        let mut out = activation_dtype.promote_float(self.weight.dtype().ok()?)?;
        if let Some(ref b) = self.bias {
            out = out.promote_float(b.dtype().ok()?)?;
        }
        Some(out)
    }

    /// Whether dense BF16 decode (`M <= 32`) routes through `bf16_matmul_few`
    /// using `self.weight` directly instead of `self.weight_t`.
    pub(crate) fn prefers_bf16_matmul_few(&self) -> bool {
        if self.quantized.is_some() || self.bias.is_some() {
            return false;
        }
        if self.weight.dtype().ok() != Some(DType::BFloat16) {
            return false;
        }
        let k = i64::from(self.in_features);
        match crate::accelerator::active_backend() {
            crate::accelerator::ActiveBackend::MetalGpu => k >= 64 && k % 64 == 0,
            crate::accelerator::ActiveBackend::CudaGpu => k >= 256 && k % 16 == 0,
            crate::accelerator::ActiveBackend::Cpu => false,
        }
    }

    /// Collect resident arrays backing this layer for batched load-time
    /// materialization. Skips the lazy dequant graph on quantized layers and
    /// skips `weight_t` when `include_weight_t` is `false`.
    pub(crate) fn collect_resident<'a>(
        &'a self,
        out: &mut Vec<&'a MxArray>,
        include_weight_t: bool,
    ) {
        if let Some(ref q) = self.quantized {
            out.push(&q.weight);
            out.push(&q.scales);
            if let Some(ref qb) = q.biases {
                out.push(qb);
            }
        } else if include_weight_t {
            out.push(&self.weight_t);
        } else {
            out.push(&self.weight);
        }
        if let Some(ref b) = self.bias {
            out.push(b);
        }
    }

    /// Construct a quantized `Linear` directly from packed tensors without
    /// creating a throwaway `weight_t` transpose of the packed storage.
    pub(crate) fn from_quantized_parts(
        weight: MxArray,
        scales: MxArray,
        biases: Option<MxArray>,
        bias: Option<MxArray>,
        in_features: u32,
        out_features: u32,
        group_size: i32,
        bits: i32,
        mode: &str,
    ) -> Result<Self> {
        if weight.shape_at(0)? != i64::from(out_features) {
            return Err(Error::from_reason(format!(
                "Quantized weight out_features mismatch: expected {}, got {}",
                out_features,
                weight.shape_at(0)?
            )));
        }
        let mode_c = quant_mode_cstr(mode)?;
        let biases_ptr = biases
            .as_ref()
            .map_or(std::ptr::null_mut(), |b| b.as_raw_ptr());
        let handle = unsafe {
            mlx_sys::mlx_dequantize(
                weight.as_raw_ptr(),
                scales.as_raw_ptr(),
                biases_ptr,
                group_size,
                bits,
                -1,
                mode_c.as_ptr(),
            )
        };
        let dense_lazy = MxArray::from_handle(handle, "dequantize_linear")?;
        let placeholder_t = MxArray::zeros(&[1, 1], None)?;
        Ok(Self {
            weight: dense_lazy,
            weight_t: placeholder_t,
            bias,
            in_features,
            out_features,
            quantized: Some(QuantizedBackend {
                weight,
                scales,
                biases,
                group_size,
                bits,
                mode: mode.to_string(),
            }),
        })
    }

    /// Stack two bias-free `Linear` layers with identical `in_features` along
    /// output axis 0 (`[a; b]`) for fused projections such as `[w1; w3]` SwiGLU.
    ///
    /// Supports both dense layers (matching dtype) and quantized layers with
    /// matching `(bits, group_size, mode, has_biases, dtypes)`. Returns
    /// `Ok(None)` when the two layers cannot be stacked cleanly.
    pub(crate) fn try_stack_output(a: &Linear, b: &Linear) -> Result<Option<Linear>> {
        if a.in_features != b.in_features || a.bias.is_some() || b.bias.is_some() {
            return Ok(None);
        }
        let Some(out_features) = a.out_features.checked_add(b.out_features) else {
            return Ok(None);
        };
        match (&a.quantized, &b.quantized) {
            (None, None) => {
                if a.weight.dtype()? != b.weight.dtype()? {
                    return Ok(None);
                }
                let stacked = MxArray::concatenate(&a.weight, &b.weight, 0)?;
                Ok(Some(Linear::from_weights(&stacked, None)?))
            }
            (Some(qa), Some(qb)) => {
                if qa.bits != qb.bits
                    || qa.group_size != qb.group_size
                    || qa.mode != qb.mode
                    || qa.biases.is_some() != qb.biases.is_some()
                    || qa.weight.dtype()? != qb.weight.dtype()?
                    || qa.scales.dtype()? != qb.scales.dtype()?
                {
                    return Ok(None);
                }
                if let (Some(ba), Some(bb)) = (&qa.biases, &qb.biases)
                    && ba.dtype()? != bb.dtype()?
                {
                    return Ok(None);
                }
                let weight = MxArray::concatenate(&qa.weight, &qb.weight, 0)?;
                let scales = MxArray::concatenate(&qa.scales, &qb.scales, 0)?;
                let biases = match (&qa.biases, &qb.biases) {
                    (Some(ba), Some(bb)) => Some(MxArray::concatenate(ba, bb, 0)?),
                    _ => None,
                };
                Ok(Some(Linear::from_quantized_parts(
                    weight,
                    scales,
                    biases,
                    None,
                    a.in_features,
                    out_features,
                    qa.group_size,
                    qa.bits,
                    &qa.mode,
                )?))
            }
            _ => Ok(None),
        }
    }

    /// Build a row-sliced `Linear` covering `[first_row, range_start..range_end]`
    /// along axis 0 (works for both dense and packed-quantized bias-free linears).
    pub(crate) fn slice_rows_concat(
        &self,
        first_row: i64,
        range_start: i64,
        range_end: i64,
    ) -> Result<Option<Linear>> {
        if self.bias.is_some() || range_end < range_start {
            return Ok(None);
        }
        let total_rows = 1i64
            .checked_add(range_end - range_start)
            .and_then(|r| u32::try_from(r).ok())
            .ok_or_else(|| Error::from_reason("Linear::slice_rows_concat row count overflow"))?;
        let slice_concat = |arr: &MxArray| -> Result<MxArray> {
            let r0 = arr.slice_axis(0, first_row, first_row + 1)?;
            let rest = arr.slice_axis(0, range_start, range_end)?;
            MxArray::concatenate(&r0, &rest, 0)
        };
        if let Some(ref q) = self.quantized {
            let weight = slice_concat(&q.weight)?;
            let scales = slice_concat(&q.scales)?;
            let biases = q.biases.as_ref().map(slice_concat).transpose()?;
            Ok(Some(Linear::from_quantized_parts(
                weight,
                scales,
                biases,
                None,
                self.in_features,
                total_rows,
                q.group_size,
                q.bits,
                &q.mode,
            )?))
        } else {
            let weight = slice_concat(&self.weight)?;
            Ok(Some(Linear::from_weights(&weight, None)?))
        }
    }
}

impl Clone for Linear {
    fn clone(&self) -> Self {
        Self {
            weight: self.weight.clone(),
            weight_t: self.weight_t.clone(),
            bias: self.bias.clone(),
            in_features: self.in_features,
            out_features: self.out_features,
            quantized: self.quantized.as_ref().map(|q| QuantizedBackend {
                weight: q.weight.clone(),
                scales: q.scales.clone(),
                biases: q.biases.clone(),
                group_size: q.group_size,
                bits: q.bits,
                mode: q.mode.clone(),
            }),
        }
    }
}

impl Linear {
    /// Create a Linear layer from pre-loaded weights
    pub fn from_weights(weight: &MxArray, bias: Option<&MxArray>) -> Result<Self> {
        let shape = weight.shape()?;
        if shape.len() != 2 {
            return Err(Error::from_reason(format!(
                "Linear weight must be 2D, got shape {:?}",
                shape.as_ref()
            )));
        }

        let out_features = shape[0] as u32;
        let in_features = shape[1] as u32;

        Ok(Self {
            weight_t: weight.transpose(Some(&[1, 0]))?,
            weight: weight.clone(),
            bias: bias.cloned(),
            in_features,
            out_features,
            quantized: None,
        })
    }

    /// Collect mutable refs to backing arrays for batched CUDA device promotion.
    pub(crate) fn collect_cuda_device_arrays<'a>(&'a mut self, out: &mut Vec<&'a mut MxArray>) {
        if let Some(ref mut q) = self.quantized {
            out.push(&mut q.weight);
            out.push(&mut q.scales);
            if let Some(ref mut b) = q.biases {
                out.push(b);
            }
        } else {
            out.push(&mut self.weight);
        }
        if let Some(ref mut b) = self.bias {
            out.push(b);
        }
    }

    /// Refresh derived `weight_t` view after batched CUDA device promotion.
    pub(crate) fn refresh_after_cuda_promote(&mut self) -> Result<()> {
        if self.quantized.is_none() {
            self.weight_t = self.weight.transpose(Some(&[1, 0]))?;
        }
        Ok(())
    }

    /// Promote settled CUDA pinned-host linear weights into GPU device memory
    /// and refresh derived `weight_t` views. Returns total promoted bytes.
    pub(crate) fn ensure_cuda_device(&mut self) -> Result<usize> {
        if !crate::accelerator::cuda_ops_available() {
            return Ok(0);
        }
        let mut promoted = 0usize;
        if let Some(ref mut q) = self.quantized {
            // Keep dense placeholder lazy — only promote the active packed backend.
            promoted += q.weight.promote_cuda_device()?;
            promoted += q.scales.promote_cuda_device()?;
            if let Some(ref mut b) = q.biases {
                promoted += b.promote_cuda_device()?;
            }
        } else {
            let w_bytes = self.weight.promote_cuda_device()?;
            if w_bytes > 0 {
                self.weight_t = self.weight.transpose(Some(&[1, 0]))?;
                promoted += w_bytes;
            }
        }
        if let Some(ref mut b) = self.bias {
            promoted += b.promote_cuda_device()?;
        }
        Ok(promoted)
    }
}
