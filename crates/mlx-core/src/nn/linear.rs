use crate::array::MxArray;
use napi::bindgen_prelude::*;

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
    /// When quantized, uses fused dequantize+matmul Metal kernel.
    pub fn forward(&self, input: &MxArray) -> Result<MxArray> {
        if let Some(ref q) = self.quantized {
            let activation_dtype = input.dtype()?;
            let mode_c = std::ffi::CString::new(q.mode.as_str())
                .map_err(|_| Error::from_reason("Invalid quantized linear mode string"))?;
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
        let mode_c = std::ffi::CString::new(mode)
            .map_err(|_| Error::from_reason("Invalid quantized linear mode string"))?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addmm_bias_broadcast_rank() {
        // a [2,3] @ b [3,4] -> [2,4]; add c. Test 1D c[4] vs 2D c[1,4] vs c[2,4].
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        let b = MxArray::from_float32(
            &[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0],
            &[3, 4],
        )
        .unwrap();
        // a@b row0 = [1, 2, 3, 1+2+3=6]; row1 = [4, 5, 6, 15]
        let probe = |c: &MxArray, label: &str| {
            let out = a.addmm(c, &b, None, None).unwrap();
            let got = out.to_float32().unwrap();
            eprintln!("[addmm c={label}] out[0]={:?}", &got[..4]);
            got
        };
        let c1d = MxArray::from_float32(&[10.0, 20.0, 30.0, 40.0], &[4]).unwrap();
        let c2d_row = MxArray::from_float32(&[10.0, 20.0, 30.0, 40.0], &[1, 4]).unwrap();
        let c2d_full =
            MxArray::from_float32(&[10.0, 20.0, 30.0, 40.0, 10.0, 20.0, 30.0, 40.0], &[2, 4])
                .unwrap();
        let g1 = probe(&c1d, "[4]");
        let g2 = probe(&c2d_row, "[1,4]");
        let g3 = probe(&c2d_full, "[2,4]");
        // matmul + add (candidate fix)
        let add_out = a
            .matmul(&b)
            .unwrap()
            .add(&c1d)
            .unwrap()
            .to_float32()
            .unwrap();
        eprintln!("[matmul+add c=[4]] out[0]={:?}", &add_out[..4]);
        // a@b[0] = [1,2,3,6]; +c = [11,22,33,46]
        eprintln!(
            "applies bias -> 1D-c:{} 2D-row-c:{} 2D-full-c:{} matmul+add:{}",
            (g1[0] - 11.0).abs() < 1e-3,
            (g2[0] - 11.0).abs() < 1e-3,
            (g3[0] - 11.0).abs() < 1e-3,
            (add_out[0] - 11.0).abs() < 1e-3
        );
    }

    #[test]
    fn linear_forward_applies_bias() {
        // weight [out=4, in=3], bias [4], input [2,3].
        // expected = input @ weight.T + bias
        let weight = MxArray::from_float32(
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            &[4, 3],
        )
        .unwrap();
        let bias = MxArray::from_float32(&[10.0, 20.0, 30.0, 40.0], &[4]).unwrap();
        let lin = Linear::from_weights(&weight, Some(&bias)).unwrap();

        let input = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        let out = lin.forward(&input).unwrap();
        let got = out.to_float32().unwrap();
        let want = [11.0, 22.0, 33.0, 46.0, 14.0, 25.0, 36.0, 55.0];
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - w).abs() < 1e-3,
                "bias not applied at {i}: got {g}, want {w} (no-bias would be {})",
                w - [10.0, 20.0, 30.0, 40.0][i % 4]
            );
        }
    }
    #[test]
    fn mxfp4_backend_and_clone_match_dequantized_reference() {
        let weight_values: Vec<f32> = (0..8 * 64)
            .map(|index| ((index % 17) as f32 - 8.0) * 0.025)
            .collect();
        let weight = MxArray::from_float32(&weight_values, &[8, 64])
            .unwrap()
            .astype(crate::array::DType::BFloat16)
            .unwrap();
        let mut packed = std::ptr::null_mut();
        let mut scales = std::ptr::null_mut();
        let mut biases = std::ptr::null_mut();
        let ok = unsafe {
            mlx_sys::mlx_quantize(
                weight.as_raw_ptr(),
                32,
                4,
                c"mxfp4".as_ptr(),
                &mut packed,
                &mut scales,
                &mut biases,
            )
        };
        assert!(ok);
        assert!(biases.is_null());
        let packed = MxArray::from_handle(packed, "mxfp4_linear_weight").unwrap();
        let scales = MxArray::from_handle(scales, "mxfp4_linear_scales").unwrap();

        let mut linear = Linear::new(64, 8, Some(false)).unwrap();
        linear
            .load_quantized_mode(&packed, &scales, None, 32, 4, "mxfp4")
            .unwrap();
        let input_values: Vec<f32> = (0..64)
            .map(|index| ((index % 11) as f32 - 5.0) * 0.05)
            .collect();
        let input = MxArray::from_float32(&input_values, &[1, 64])
            .unwrap()
            .astype(crate::array::DType::BFloat16)
            .unwrap();
        let got = linear.forward(&input).unwrap().to_float32().unwrap();
        let cloned = linear
            .clone()
            .forward(&input)
            .unwrap()
            .to_float32()
            .unwrap();

        let dense_handle = unsafe {
            mlx_sys::mlx_dequantize(
                packed.as_raw_ptr(),
                scales.as_raw_ptr(),
                std::ptr::null_mut(),
                32,
                4,
                -1,
                c"mxfp4".as_ptr(),
            )
        };
        let dense = MxArray::from_handle(dense_handle, "mxfp4_linear_reference").unwrap();
        let reference = input
            .matmul(&dense.transpose(Some(&[1, 0])).unwrap())
            .unwrap()
            .to_float32()
            .unwrap();
        for (index, ((got, cloned), reference)) in got
            .iter()
            .zip(cloned.iter())
            .zip(reference.iter())
            .enumerate()
        {
            assert!((got - reference).abs() < 5e-3, "output {index}");
            assert!((cloned - reference).abs() < 5e-3, "clone output {index}");
        }
    }

    #[test]
    fn affine_quantized_forward_restores_bfloat16_after_additive_bias() {
        let input =
            MxArray::from_bfloat16(&[half::bf16::from_f32(0.5).to_bits(); 32], &[1, 32]).unwrap();
        let weight = MxArray::from_uint32(&[0x7654_3210; 4], &[1, 4]).unwrap();
        let scales =
            MxArray::from_float16(&[half::f16::from_f32(0.03125).to_bits()], &[1, 1]).unwrap();
        let biases =
            MxArray::from_float16(&[half::f16::from_f32(-0.25).to_bits()], &[1, 1]).unwrap();
        let additive_bias = MxArray::from_float32(&[0.00390625], &[1]).unwrap();

        let raw_handle = unsafe {
            mlx_sys::mlx_quantized_matmul(
                input.as_raw_ptr(),
                weight.as_raw_ptr(),
                scales.as_raw_ptr(),
                biases.as_raw_ptr(),
                true,
                32,
                4,
                c"affine".as_ptr(),
            )
        };
        let raw = MxArray::from_handle(raw_handle, "test_raw_affine_linear").unwrap();
        assert_eq!(raw.dtype().unwrap(), crate::array::DType::Float32);
        let expected = raw
            .add(&additive_bias)
            .unwrap()
            .astype(crate::array::DType::BFloat16)
            .unwrap();

        let mut linear = Linear::new(32, 1, Some(false)).unwrap();
        linear
            .load_quantized(&weight, &scales, Some(&biases), 32, 4)
            .unwrap();
        linear.set_bias(Some(&additive_bias)).unwrap();
        let actual = linear.forward(&input).unwrap();
        assert_eq!(actual.dtype().unwrap(), crate::array::DType::BFloat16);
        actual.eval();
        expected.eval();
        assert_eq!(
            actual.to_uint16_native().unwrap(),
            expected.to_uint16_native().unwrap(),
            "the additive bias must be applied before the projection-boundary cast"
        );
    }
}
