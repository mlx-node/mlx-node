use crate::array::MxArray;
use mlx_sys as sys;
use napi::bindgen_prelude::*;

// ============================================
// Activation Functions (Internal)
// ============================================

pub struct Activations;

impl Activations {
    /// Inference attention gate: value * sigmoid(gate), fused without widening
    /// the activation dtype or changing the projection's quantization format.
    pub fn sigmoid_mul_compiled(gate: &MxArray, value: &MxArray) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_sigmoid_mul_compiled(gate.handle.0, value.handle.0) };
        MxArray::from_handle(handle, "sigmoid_mul_compiled")
    }

    /// Inference SwiGLU fused by MLX compilation, preserving the input dtype.
    /// Projections remain separate so mixed native quantization formats are kept.
    pub fn swiglu_compiled(gate: &MxArray, up: &MxArray) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_swiglu_compiled(gate.handle.0, up.handle.0) };
        MxArray::from_handle(handle, "swiglu_compiled")
    }

    /// Fused SwiGLU directly from a stacked `[..., 2 * I]` gate|up tensor,
    /// eliminating Split copies and broadcast kernels on Metal.
    pub fn swiglu_from_stacked(gate_up: &MxArray) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_swiglu_from_stacked(gate_up.handle.0) };
        MxArray::from_handle(handle, "swiglu_from_stacked")
    }

    /// Compiled SwiGLU with asymmetric clamp when `limit > 0`: gate is upper-clamped
    /// (`<= limit`), up is clamped to `[-limit, +limit]`. Falls back to unclamped
    /// `swiglu_compiled` when `limit <= 0`.
    pub fn swiglu_clamped_compiled(gate: &MxArray, up: &MxArray, limit: f32) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_swiglu_clamped_compiled(gate.handle.0, up.handle.0, limit) };
        MxArray::from_handle(handle, "swiglu_clamped_compiled")
    }

    /// Sigmoid Linear Unit (SiLU): x * sigmoid(x)
    /// This is the most common activation in modern LLMs (Llama, Qwen, Phi)
    ///
    /// Uses MLX's native sigmoid primitive which preserves dtype (no f32 promotion).
    pub fn silu(input: &MxArray) -> Result<MxArray> {
        // SiLU(x) = x * sigmoid(x)
        // Uses native MLX sigmoid which preserves input dtype (bf16/f16/f32)
        let handle = unsafe {
            let sig = sys::mlx_array_sigmoid(input.handle.0);
            let result = sys::mlx_array_mul(input.handle.0, sig);
            sys::mlx_array_delete(sig);
            result
        };
        MxArray::from_handle(handle, "silu")
    }

    /// SiLU activation for autograd training contexts
    ///
    /// Uses high-level MxArray operations that properly preserve the computation
    /// graph for autograd. All intermediates are wrapped in MxArray to ensure
    /// proper lifetime management.
    ///
    /// This implementation uses a numerically stable sigmoid based on tanh:
    ///   sigmoid(x) = 0.5 * (1 + tanh(x/2))
    ///
    /// The standard sigmoid formula `1 / (1 + exp(-x))` causes NaN gradients
    /// for large negative x because:
    ///   - exp(-x) overflows when x < -88 (float32 limit)
    ///   - Forward: 1/inf = 0 (OK)
    ///   - Backward: exp(-x) / (1 + exp(-x))^2 = inf/inf = NaN
    ///
    /// The tanh formulation avoids overflow because tanh is bounded [-1, 1].
    ///
    /// Only use this in functional forward passes for training (not generation).
    pub fn silu_for_autograd(input: &MxArray) -> Result<MxArray> {
        // SiLU(x) = x * sigmoid(x)
        //
        // Use numerically stable sigmoid: sigmoid(x) = 0.5 * (1 + tanh(x/2))
        // This avoids exp overflow for large negative x.

        // x/2
        let half_x = input.mul_scalar(0.5)?;

        // tanh(x/2)
        let tanh_half_x = half_x.tanh()?;

        // 1 + tanh(x/2)
        let one = MxArray::scalar_float(1.0)?;
        let one_plus_tanh = one.add(&tanh_half_x)?;

        // 0.5 * (1 + tanh(x/2)) = sigmoid(x)
        let half = MxArray::scalar_float(0.5)?;
        let sigmoid = half.mul(&one_plus_tanh)?;

        // SiLU = x * sigmoid
        input.mul(&sigmoid)
    }

    /// Gaussian Error Linear Unit (GELU) — tanh approximation.
    /// Approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    ///
    /// Uses a compiled (fused) Metal kernel via `mx.compile(shapeless=True)`,
    /// matching Python's `nn.gelu_approx`. Operates in native dtype (no f32 upcast)
    /// for maximum performance — the compile fusion handles numerical stability.
    pub fn gelu(input: &MxArray) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_gelu_approx(input.handle.0) };
        MxArray::from_handle(handle, "gelu_approx")
    }

    /// Gaussian Error Linear Unit — exact (non-approximate) variant.
    /// GELU(x) = x * 0.5 * (1 + erf(x / sqrt(2)))
    ///
    /// This matches PyTorch's `F.gelu(x, approximate="none")`.
    /// Used by Gemma4 MoE experts (vLLM's `activation="gelu"` defaults to exact).
    pub fn gelu_exact(input: &MxArray) -> Result<MxArray> {
        // One fused kernel with its constants in the input's floating dtype.
        // A float32 scalar array would promote a bf16 activation stream to
        // float32 for the rest of the graph, including every weight it later
        // touches. Same expression and operation order as the clef compiled
        // builder, so both paths compute the same value.
        let handle = unsafe { sys::mlx_gelu_exact(input.handle.0) };
        MxArray::from_handle(handle, "gelu_exact")
    }

    /// Fused `gelu_exact(x + bias)` preserving MLX dtype promotion for `x + bias`
    /// (zero F32 upcast when `x` and `bias` share a floating dtype).
    pub fn bias_gelu_exact(x: &MxArray, bias: &MxArray) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_bias_gelu_exact(x.handle.0, bias.handle.0) };
        MxArray::from_handle(handle, "bias_gelu_exact")
    }

    /// Fused SnakeBeta activation: `y = x + (sin(x * alpha)^2) * inv_beta`.
    /// Runs in F32 registers on Metal (single kernel) with shapeless compiled
    /// fallback on non-Metal backends, casting back to `x.dtype()`.
    pub fn snake_beta(x: &MxArray, alpha: &MxArray, inv_beta: &MxArray) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_snake_beta(x.handle.0, alpha.handle.0, inv_beta.handle.0) };
        MxArray::from_handle(handle, "snake_beta")
    }

    /// Fused bias + SnakeBeta activation: `z = x + bias; y = snake_beta(z)`.
    pub fn bias_snake_beta(
        x: &MxArray,
        bias: &MxArray,
        alpha: &MxArray,
        inv_beta: &MxArray,
    ) -> Result<MxArray> {
        let handle = unsafe {
            sys::mlx_bias_snake_beta(x.handle.0, bias.handle.0, alpha.handle.0, inv_beta.handle.0)
        };
        MxArray::from_handle(handle, "bias_snake_beta")
    }

    /// Fused `h = x + (bias ? bias : 0) + residual` and `y = snake_beta(h)` in
    /// one Metal dispatch when dtypes match (falling back to compiled MLX with
    /// normal dtype promotion otherwise), returning `(h, y)` in the promoted
    /// dtype of `x`, `bias`, and `residual`.
    pub fn add_bias_residual_snake_beta(
        x: &MxArray,
        bias: Option<&MxArray>,
        residual: &MxArray,
        alpha: &MxArray,
        inv_beta: &MxArray,
    ) -> Result<(MxArray, MxArray)> {
        let mut out_h = std::ptr::null_mut();
        let mut out_y = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_add_bias_residual_snake_beta(
                x.handle.0,
                bias.map_or(std::ptr::null_mut(), |b| b.handle.0),
                residual.handle.0,
                alpha.handle.0,
                inv_beta.handle.0,
                &mut out_h,
                &mut out_y,
            )
        };
        if !ok || out_h.is_null() || out_y.is_null() {
            if !out_h.is_null() {
                unsafe { sys::mlx_array_delete(out_h) };
            }
            if !out_y.is_null() {
                unsafe { sys::mlx_array_delete(out_y) };
            }
            return Err(Error::from_reason(
                "add_bias_residual_snake_beta failed (check shapes and dtypes)",
            ));
        }
        let h = MxArray::from_handle(out_h, "add_bias_residual_snake_beta:h")?;
        let y = MxArray::from_handle(out_y, "add_bias_residual_snake_beta:y")?;
        Ok((h, y))
    }

    /// Fused `y = snake_beta(x + (bias ? bias : 0) + residual)` in one dispatch,
    /// returning only `y` without writing the intermediate residual sum `h`.
    pub fn add_bias_residual_snake_beta_only(
        x: &MxArray,
        bias: Option<&MxArray>,
        residual: &MxArray,
        alpha: &MxArray,
        inv_beta: &MxArray,
    ) -> Result<MxArray> {
        let handle = unsafe {
            sys::mlx_add_bias_residual_snake_beta_only(
                x.handle.0,
                bias.map_or(std::ptr::null_mut(), |b| b.handle.0),
                residual.handle.0,
                alpha.handle.0,
                inv_beta.handle.0,
            )
        };
        MxArray::from_handle(handle, "add_bias_residual_snake_beta_only")
    }

    /// ReLU: max(0, x)
    /// Uses dtype-aware zero to avoid f32 promotion with bf16 inputs.
    pub fn relu(input: &MxArray) -> Result<MxArray> {
        let zero = MxArray::zeros(&[], Some(input.dtype()?))?;
        input.maximum(&zero)
    }

    /// Sigmoid: 1 / (1 + exp(-x))
    /// Uses MLX's native sigmoid primitive which preserves dtype (no f32 promotion).
    pub fn sigmoid(input: &MxArray) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_sigmoid(input.handle.0) };
        MxArray::from_handle(handle, "sigmoid")
    }

    /// Softmax along the specified axis (uses MLX's native fused softmax primitive)
    pub fn softmax(input: &MxArray, axis: Option<i32>) -> Result<MxArray> {
        let axis_val = axis.unwrap_or(-1);
        let handle = unsafe { sys::mlx_array_softmax(input.handle.0, axis_val) };
        MxArray::from_handle(handle, "softmax")
    }

    /// Softmax with precise=true (computes in f32 internally, casts back to input dtype).
    /// Use for numerically sensitive operations like MoE routing with many experts.
    pub fn softmax_precise(input: &MxArray, axis: Option<i32>) -> Result<MxArray> {
        let axis_val = axis.unwrap_or(-1);
        let handle = unsafe { sys::mlx_array_softmax_precise(input.handle.0, axis_val) };
        MxArray::from_handle(handle, "softmax_precise")
    }

    /// Log-Softmax along the specified axis
    pub fn log_softmax(input: &MxArray, axis: Option<i32>) -> Result<MxArray> {
        let axis_val = axis.unwrap_or(-1);

        // MLX has native log_softmax
        let handle = unsafe { sys::mlx_array_log_softmax(input.handle.0, axis_val) };
        MxArray::from_handle(handle, "log_softmax")
    }

    /// Hard Swish: x * clamp(x + 3, 0, 6) / 6
    /// Used in PP-LCNet (MobileNet-style architectures).
    pub fn hard_swish(input: &MxArray) -> Result<MxArray> {
        let handle = unsafe {
            let three = sys::mlx_array_scalar_float(3.0);
            let six = sys::mlx_array_scalar_float(6.0);
            let x_plus_3 = sys::mlx_array_add(input.handle.0, three);
            let clamped = sys::mlx_array_clip(x_plus_3, 0.0, 6.0);
            let x_times_clamped = sys::mlx_array_mul(input.handle.0, clamped);
            let result = sys::mlx_array_div(x_times_clamped, six);

            sys::mlx_array_delete(three);
            sys::mlx_array_delete(six);
            sys::mlx_array_delete(x_plus_3);
            sys::mlx_array_delete(clamped);
            sys::mlx_array_delete(x_times_clamped);

            result
        };
        MxArray::from_handle(handle, "hard_swish")
    }

    /// Hard Sigmoid: clamp(x / 6 + 0.5, 0, 1)
    /// Used in SE modules of PP-LCNet.
    pub fn hard_sigmoid(input: &MxArray) -> Result<MxArray> {
        let handle = unsafe {
            let six = sys::mlx_array_scalar_float(6.0);
            let half = sys::mlx_array_scalar_float(0.5);
            let x_div_6 = sys::mlx_array_div(input.handle.0, six);
            let x_div_6_plus_half = sys::mlx_array_add(x_div_6, half);
            let result = sys::mlx_array_clip(x_div_6_plus_half, 0.0, 1.0);

            sys::mlx_array_delete(six);
            sys::mlx_array_delete(half);
            sys::mlx_array_delete(x_div_6);
            sys::mlx_array_delete(x_div_6_plus_half);

            result
        };
        MxArray::from_handle(handle, "hard_sigmoid")
    }

    /// Softplus: log(1 + exp(x))
    /// Used in GatedDeltaNet for computing decay rates.
    ///
    /// Numerically stable implementation:
    ///   softplus(x) = max(x, 0) + log1p(exp(-|x|))
    ///
    /// The naive formula `log(1 + exp(x))` overflows for x > ~88 (float32)
    /// because exp(x) → inf. The stable form avoids this because -|x| <= 0,
    /// so exp(-|x|) is always in (0, 1] and never overflows.
    pub fn softplus(input: &MxArray) -> Result<MxArray> {
        // softplus(x) = max(x, 0) + log1p(exp(-|x|))  (numerically stable)
        // Use dtype-aware zero to avoid f32 promotion with bf16 inputs
        let zero = MxArray::zeros(&[], Some(input.dtype()?))?;
        let max_x_0 = input.maximum(&zero)?;
        let abs_x = input.abs()?;
        let neg_abs_x = abs_x.negative()?;
        let exp_neg = neg_abs_x.exp()?;
        let log1p_term = exp_neg.log1p()?;
        max_x_0.add(&log1p_term)
    }
}
