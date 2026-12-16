use super::{DType, MxArray};
use mlx_sys as sys;
use napi::bindgen_prelude::*;
use napi_derive::napi;

#[napi]
impl MxArray {
    // Unary math operations

    #[napi]
    pub fn log_softmax(&self, axis: i32) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_log_softmax(self.handle.0, axis) };
        MxArray::from_handle(handle, "array_log_softmax")
    }

    /// Power spectrum `|rfft(self, axis)|^2 = re^2 + im^2` as `float32`
    /// with shape `[..., n_fft / 2 + 1]` along `axis`.
    pub fn rfft_power(&self, axis: i32) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_fft_rfft_power(self.handle.0, axis) };
        MxArray::from_handle(handle, "fft_rfft_power")
    }

    #[napi]
    pub fn exp(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_exp(self.handle.0) };
        MxArray::from_handle(handle, "array_exp")
    }

    #[napi]
    pub fn log(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_log(self.handle.0) };
        MxArray::from_handle(handle, "array_log")
    }

    #[napi]
    pub fn clip(&self, minimum: Option<f64>, maximum: Option<f64>) -> Result<MxArray> {
        let lo = minimum.unwrap_or(f64::NEG_INFINITY);
        let hi = maximum.unwrap_or(f64::INFINITY);
        let handle = unsafe { sys::mlx_array_clip(self.handle.0, lo, hi) };
        MxArray::from_handle(handle, "array_clip")
    }

    #[napi]
    pub fn minimum(&self, other: &MxArray) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_minimum(self.handle.0, other.handle.0) };
        MxArray::from_handle(handle, "array_minimum")
    }

    #[napi]
    pub fn maximum(&self, other: &MxArray) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_maximum(self.handle.0, other.handle.0) };
        MxArray::from_handle(handle, "array_maximum")
    }

    // Arithmetic operations

    #[napi]
    pub fn add(&self, other: &MxArray) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_add(self.handle.0, other.handle.0) };
        MxArray::from_handle(handle, "array_add")
    }

    #[napi]
    pub fn sub(&self, other: &MxArray) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_sub(self.handle.0, other.handle.0) };
        MxArray::from_handle(handle, "array_sub")
    }

    #[napi]
    pub fn mul(&self, other: &MxArray) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_mul(self.handle.0, other.handle.0) };
        MxArray::from_handle(handle, "array_mul")
    }

    #[napi]
    pub fn div(&self, other: &MxArray) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_div(self.handle.0, other.handle.0) };
        MxArray::from_handle(handle, "array_div")
    }

    #[napi]
    pub fn add_scalar(&self, value: f64) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_add_scalar(self.handle.0, value) };
        MxArray::from_handle(handle, "array_add_scalar")
    }

    #[napi]
    pub fn mul_scalar(&self, value: f64) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_mul_scalar(self.handle.0, value) };
        MxArray::from_handle(handle, "array_mul_scalar")
    }

    #[napi]
    pub fn sub_scalar(&self, value: f64) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_sub_scalar(self.handle.0, value) };
        MxArray::from_handle(handle, "array_sub_scalar")
    }

    #[napi]
    pub fn div_scalar(&self, value: f64) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_div_scalar(self.handle.0, value) };
        MxArray::from_handle(handle, "array_div_scalar")
    }

    // Linear algebra

    #[napi]
    pub fn matmul(&self, other: &MxArray) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_matmul(self.handle.0, other.handle.0) };
        MxArray::from_handle(handle, "array_matmul")
    }

    /// Fused matrix multiply-add: D = beta * C + alpha * (self @ B), where self is A.
    /// Default: alpha=1.0, beta=1.0, giving D = C + (self @ B).
    ///
    /// Dispatches MLX's fused `mlx::core::addmm` primitive on both Metal
    /// (`gemv_wide` / `gemv_axbpy` / `steel_matmul_axpby`) and CUDA
    /// (`cublasLtMatmul` with `CUBLASLT_EPILOGUE_BIAS` / fused `alpha*AB + beta*C`)
    /// whenever `self`, `b`, and `c` share a real floating dtype (`f16`/`bf16`/`f32`)
    /// and `alpha != 0.0`. Falls back to explicit `matmul` + `add` for mixed dtypes
    /// (avoiding unintended BF16->F32 weight promotion), non-floating dtypes,
    /// `alpha == 0.0` (avoiding upstream Metal `steel_gemm_thin_nax` `alpha == 0`
    /// edge case), or broadcast shapes where `c` expands `self @ b`.
    #[napi]
    pub fn addmm(
        &self,
        c: &MxArray,
        b: &MxArray,
        alpha: Option<f64>,
        beta: Option<f64>,
    ) -> Result<MxArray> {
        let alpha = alpha.unwrap_or(1.0);
        let beta = beta.unwrap_or(1.0);

        // On CUDA, MLX's AddMM skips `cu::gemv` when a bias is present and routes
        // M=1 to `cublasLtMatmul + CUBLASLT_EPILOGUE_BIAS` (~0.95x vs `cu::gemv + add`
        // at M=1, 1.04x-1.59x faster for M>1). Metal fuses bias directly into
        // `gemv_wide` and `gemv_axbpy`, so Metal uses fused `addmm` for all M.
        let skip_cuda_m1 = crate::accelerator::cuda_ops_available()
            && self
                .ndim()
                .ok()
                .and_then(|nd| {
                    if nd <= 1 {
                        Some(true)
                    } else {
                        let k = self.shape_at(nd - 1).ok()?;
                        let total = self.size().ok()?;
                        Some(k > 0 && total == k as u64)
                    }
                })
                .unwrap_or(false);

        if !skip_cuda_m1
            && alpha != 0.0
            && let (Ok(a_dt), Ok(b_dt), Ok(c_dt)) = (self.dtype(), b.dtype(), c.dtype())
            && a_dt == b_dt
            && a_dt == c_dt
            && matches!(a_dt, DType::Float16 | DType::BFloat16 | DType::Float32)
        {
            let handle = unsafe {
                sys::mlx_array_addmm(
                    c.handle.0,
                    self.handle.0,
                    b.handle.0,
                    alpha as f32,
                    beta as f32,
                )
            };
            if !handle.is_null() {
                return MxArray::from_handle(handle, "array_addmm");
            }
        }

        let mut mm = self.matmul(b)?;
        if alpha != 1.0 {
            mm = mm.mul_scalar(alpha)?;
        }
        if beta != 1.0 {
            mm.add(&c.mul_scalar(beta)?)
        } else {
            mm.add(c)
        }
    }

    /// Indexed matrix multiply for MoE expert selection.
    /// Uses MLX's gather_mm which has full VJP support for autograd.
    ///
    /// - `self` (a): input tokens (expanded shape)
    /// - `b`: expert weights (pre-transposed)
    /// - `rhs_indices`: which experts per token
    /// - `sorted`: whether indices are pre-sorted by expert
    pub fn gather_mm(&self, b: &MxArray, rhs_indices: &MxArray, sorted: bool) -> Result<MxArray> {
        let handle = unsafe {
            sys::mlx_gather_mm(
                self.handle.0,
                b.handle.0,
                std::ptr::null_mut(), // no lhs_indices
                rhs_indices.handle.0,
                sorted,
            )
        };
        MxArray::from_handle(handle, "gather_mm")
    }

    // Additional math operations

    #[napi]
    pub fn abs(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_abs(self.handle.0) };
        MxArray::from_handle(handle, "abs")
    }

    #[napi]
    pub fn negative(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_negative(self.handle.0) };
        MxArray::from_handle(handle, "negative")
    }

    #[napi]
    pub fn sign(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_sign(self.handle.0) };
        MxArray::from_handle(handle, "sign")
    }

    #[napi]
    pub fn sqrt(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_sqrt(self.handle.0) };
        MxArray::from_handle(handle, "sqrt")
    }

    #[napi]
    pub fn square(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_square(self.handle.0) };
        MxArray::from_handle(handle, "square")
    }

    #[napi]
    pub fn power(&self, other: &MxArray) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_power(self.handle.0, other.handle.0) };
        MxArray::from_handle(handle, "power")
    }

    // Trigonometric operations

    #[napi]
    pub fn sin(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_sin(self.handle.0) };
        MxArray::from_handle(handle, "sin")
    }

    #[napi]
    pub fn cos(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_cos(self.handle.0) };
        MxArray::from_handle(handle, "cos")
    }

    #[napi]
    pub fn tanh(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_tanh(self.handle.0) };
        MxArray::from_handle(handle, "tanh")
    }

    /// Error function: erf(x) = (2/sqrt(pi)) * integral(0..x, exp(-t^2) dt)
    #[napi]
    pub fn erf(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_erf(self.handle.0) };
        MxArray::from_handle(handle, "erf")
    }

    // Rounding operations

    #[napi]
    pub fn floor(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_floor(self.handle.0) };
        MxArray::from_handle(handle, "floor")
    }

    #[napi]
    pub fn ceil(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_ceil(self.handle.0) };
        MxArray::from_handle(handle, "ceil")
    }

    #[napi]
    pub fn round(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_round(self.handle.0) };
        MxArray::from_handle(handle, "round")
    }

    #[napi]
    pub fn floor_divide(&self, other: &MxArray) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_floor_divide(self.handle.0, other.handle.0) };
        MxArray::from_handle(handle, "floor_divide")
    }

    #[napi]
    pub fn remainder(&self, other: &MxArray) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_remainder(self.handle.0, other.handle.0) };
        MxArray::from_handle(handle, "remainder")
    }

    #[napi]
    pub fn reciprocal(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_reciprocal(self.handle.0) };
        MxArray::from_handle(handle, "reciprocal")
    }

    // Logarithmic variants

    #[napi]
    pub fn log10(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_log10(self.handle.0) };
        MxArray::from_handle(handle, "log10")
    }

    #[napi]
    pub fn log2(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_log2(self.handle.0) };
        MxArray::from_handle(handle, "log2")
    }

    #[napi(js_name = "log1p")]
    pub fn log1p(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_log1p(self.handle.0) };
        MxArray::from_handle(handle, "log1p")
    }

    // NaN/Inf checking operations (GPU-native)

    /// Element-wise check for NaN values
    ///
    /// Returns a boolean array where True indicates the element is NaN.
    /// This is a GPU-native operation that avoids CPU data transfer.
    #[napi(js_name = "isnan")]
    pub fn isnan(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_isnan(self.handle.0) };
        MxArray::from_handle(handle, "isnan")
    }

    /// Element-wise check for Inf values
    ///
    /// Returns a boolean array where True indicates the element is +Inf or -Inf.
    /// This is a GPU-native operation that avoids CPU data transfer.
    #[napi(js_name = "isinf")]
    pub fn isinf(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_isinf(self.handle.0) };
        MxArray::from_handle(handle, "isinf")
    }

    /// Element-wise check for finite values
    ///
    /// Returns a boolean array where True indicates the element is finite (not NaN and not Inf).
    /// This is a GPU-native operation that avoids CPU data transfer.
    #[napi(js_name = "isfinite")]
    pub fn isfinite(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_isfinite(self.handle.0) };
        MxArray::from_handle(handle, "isfinite")
    }

    /// Detach tensor from the computation graph (no gradients flow through).
    /// Used for MoE routing indices during training.
    pub fn stop_gradient(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_stop_gradient(self.handle.0) };
        MxArray::from_handle(handle, "stop_gradient")
    }

    /// Check if array contains any NaN or Inf values (GPU-native)
    ///
    /// Returns true if any element is NaN or Inf. Uses GPU reduction instead of
    /// transferring entire array to CPU for checking.
    /// Only transfers a single scalar value (4 bytes).
    pub fn has_nan_or_inf(&self) -> Result<bool> {
        // Check for non-finite values: !isfinite = isnan | isinf
        let finite_mask = self.isfinite()?;
        let non_finite = finite_mask.logical_not()?;
        let non_finite_int = non_finite.astype(DType::Int32)?;
        let sum = non_finite_int.sum(None, None)?;
        sum.eval();
        let count = sum.item_at_int32(0)?;
        Ok(count > 0)
    }
}
