//! Shared top-k router for Mixture-of-Experts.
//!
//! Three routing conventions are supported, mirroring the upstream Python
//! implementations in `mlx-lm` / HuggingFace `transformers`:
//!
//! - [`RoutingMode::Qwen35`] — softmax-then-top-k in the input logit dtype,
//!   with conditional renormalization:
//!     1. `logits = hidden @ weight.T + bias`  → `[B, T, E]`
//!     2. `probs = softmax(logits, axis=-1)`
//!     3. `(top_probs, top_indices) = topk(probs)` along axis=-1
//!     4. If `renormalize_topk`, divide `top_probs` by their sum.
//!
//! - [`RoutingMode::Qwen3Moe`] — F32-precise softmax-then-top-k (mirrors HF
//!   `Qwen3MoeSparseMoeBlock`, `mlx-lm` `softmax(..., precise=True)`, and
//!   `mlx_splash_moe_routed` with Float32 logits):
//!     1. `logits_f32 = logits.astype(Float32)` (skips cast when already F32)
//!     2. `probs = softmax(logits_f32, axis=-1)` in Float32
//!     3. `(top_probs, top_indices) = topk(probs)` along axis=-1
//!     4. If `renormalize_topk`, divide `top_probs` by their sum in Float32
//!     5. Returns `(top_probs_f32, top_indices)` so callers accumulate
//!        `(y * top_weights[..., None]).sum(axis=-2).astype(y.dtype())`.
//!
//! - [`RoutingMode::GptOss`] — top-k-then-softmax (mirrors `MLPBlock` in
//!   `mlx-lm/mlx_lm/models/gpt_oss.py`):
//!     1. `logits = hidden @ weight.T + bias`  → `[B, T, E]`
//!     2. `(top_logits, top_indices) = topk(logits)` along axis=-1
//!     3. `weights = softmax(top_logits, axis=-1)` — auto-sums to 1, no
//!        renormalization needed. Mathematically the cheaper path because
//!        softmax is taken over `k`, not the full `E`.
//!
//! All modes return `(weights, indices)` with shape `[B, T, top_k]` each.
//!
//! This module is intentionally minimal: it owns no expert MLPs and no
//! shared-expert branch. Dispatch (token → expert routing) lives in
//! [`crate::moe::dispatch`].

use crate::array::{DType, MxArray};
use crate::nn::Activations;
use napi::bindgen_prelude::*;

/// Routing convention selector.
#[derive(Debug, Clone, Copy)]
pub enum RoutingMode {
    /// gpt-oss style: top-k of logits, then softmax over top-k. No
    /// renormalization (softmax over the top-k already sums to 1).
    GptOss,
    /// Qwen3.5 style: softmax over all experts, then top-k.
    ///
    /// If `renormalize_topk` is true, divide the top-k weights by their sum
    /// (so they sum to 1.0). Mirrors Qwen3.5's `config.norm_topk_prob`.
    Qwen35 { renormalize_topk: bool },
    /// Qwen3-MoE style: upcast router logits to `Float32` before softmax over
    /// all experts, top-k selection, and optional top-k sum renormalization.
    ///
    /// Always returns `Float32` routing weights so the caller promotes
    /// `(y * top_weights[..., None]).sum(axis=-2)` to `Float32` before casting
    /// back to `y.dtype()` — matching HF `Qwen3MoeSparseMoeBlock`, `mlx-lm`
    /// `softmax(..., precise=True)`, and `mlx_splash_moe_routed`.
    Qwen3Moe { renormalize_topk: bool },
}

/// Compute top-k routing weights and indices from raw router logits.
///
/// `logits` must be 2D with shape `[N, num_experts]` where `N` is any flat
/// batch (typically `batch * seq_len`). Returns `(weights, indices)` each of
/// shape `[N, top_k]`. Indices are MLX `uint32` (the dtype returned by
/// `argpartition`).
///
/// This function is the single source of truth for the topk + softmax +
/// renormalize math. It is consumed in two places:
///
/// - [`TopKRouter::route`], the all-in-one router used by models that own
///   their gate weight as a plain `MxArray` (e.g. privacy-filter, gpt-oss).
/// - `Qwen3_5MoeSparseMoeBlock::forward`, which retains its own
///   `LinearProj` gate so it can run a quantized router matmul, but
///   delegates the routing math here for parity with the shared router.
///
/// The dispatch on `mode` mirrors the description in this module's docs.
pub fn topk_from_logits(
    logits: &MxArray,
    num_experts: i32,
    top_k: i32,
    mode: RoutingMode,
) -> Result<(MxArray, MxArray)> {
    if top_k <= 0 || top_k > num_experts {
        return Err(Error::from_reason(format!(
            "topk_from_logits requires 0 < top_k <= num_experts, got top_k={}, num_experts={}",
            top_k, num_experts
        )));
    }
    let num_experts_i64 = num_experts as i64;
    let top_k_i64 = top_k as i64;

    match mode {
        RoutingMode::GptOss => {
            // Top-k of logits, then softmax over the k selected logits.
            // argpartition with kth=-k puts the k largest at the tail.
            let top_indices_full = logits.argpartition(-top_k, Some(-1))?;
            let top_indices =
                top_indices_full.slice_axis(1, num_experts_i64 - top_k_i64, num_experts_i64)?;
            let top_logits = logits.take_along_axis(&top_indices, -1)?;
            let top_weights = Activations::softmax(&top_logits, Some(-1))?;
            Ok((top_weights, top_indices))
        }
        RoutingMode::Qwen35 { renormalize_topk } => {
            // Softmax over all experts, then top-k of probs, with
            // optional renormalization.
            let routing_weights = Activations::softmax(logits, Some(-1))?;
            let top_indices_full = routing_weights.argpartition(-top_k, Some(-1))?;
            let top_indices =
                top_indices_full.slice_axis(1, num_experts_i64 - top_k_i64, num_experts_i64)?;
            let top_weights = routing_weights.take_along_axis(&top_indices, -1)?;
            let top_weights = if renormalize_topk {
                let sum = top_weights.sum(Some(&[-1]), Some(true))?;
                top_weights.div(&sum)?
            } else {
                top_weights
            };
            Ok((top_weights, top_indices))
        }
        RoutingMode::Qwen3Moe { renormalize_topk } => {
            // Upcast logits to Float32 so softmax, top-k selection, and
            // optional renormalization stay in F32 (matching HF
            // Qwen3MoeSparseMoeBlock, mlx-lm `softmax(..., precise=True)`,
            // and `mlx_splash_moe_routed` with F32 logits).
            let logits_f32 = if logits.dtype()? == DType::Float32 {
                logits.clone()
            } else {
                logits.astype(DType::Float32)?
            };
            let routing_weights = Activations::softmax(&logits_f32, Some(-1))?;
            let top_indices_full = routing_weights.argpartition(-top_k, Some(-1))?;
            let top_indices =
                top_indices_full.slice_axis(1, num_experts_i64 - top_k_i64, num_experts_i64)?;
            let top_weights = routing_weights.take_along_axis(&top_indices, -1)?;
            let top_weights = if renormalize_topk {
                let sum = top_weights.sum(Some(&[-1]), Some(true))?;
                top_weights.div(&sum)?
            } else {
                top_weights
            };
            Ok((top_weights, top_indices))
        }
    }
}

/// Compute top-k routing weights and indices using sigmoid gating with an
/// optional selection-only expert bias (DeepSeek-V3 / LFM2 / NemotronH /
/// Inkling2 convention):
///
/// 1. `scores = sigmoid(logits.astype(Float32))` (skips cast when already F32)
/// 2. `selection = scores + bias` when `bias` is `Some`, else `scores`
/// 3. Top-k selection along axis `-1`:
///    - `deterministic_tie_break = true`: descending `argsort(-selection)[:, :top_k]`
///      (breaks exact ties in favor of lower expert indices; used by Inkling2)
///    - `deterministic_tie_break = false`: `argpartition(selection, -top_k)[:, E-top_k:]`
///      (used by LFM2 and NemotronH)
/// 4. Gather routing weights from the **unbiased** `scores` at `top_indices`.
/// 5. If `norm_topk`, divide by `sum(weights, axis=-1, keepdims=true) + renorm_eps`.
/// 6. If `route_scale != 1.0`, multiply weights by `route_scale`.
///
/// `logits` must be 2D `[N, num_experts]`. Returns `(weights, indices)` each
/// of shape `[N, top_k]`, with `weights` in `Float32` so each caller can cast
/// back to its activation dtype at its own boundary.
#[allow(clippy::too_many_arguments)]
pub fn sigmoid_biased_topk_from_logits(
    logits: &MxArray,
    bias: Option<&MxArray>,
    top_k: i32,
    renorm_eps: f64,
    route_scale: f64,
    norm_topk: bool,
    deterministic_tie_break: bool,
) -> Result<(MxArray, MxArray)> {
    let shape = logits.shape()?;
    if shape.len() != 2 {
        return Err(Error::from_reason(format!(
            "sigmoid_biased_topk_from_logits expects 2D [N, num_experts] logits, got {}D",
            shape.len()
        )));
    }
    let num_experts = shape[1];
    let top_k_i64 = i64::from(top_k);
    if top_k <= 0 || top_k_i64 > num_experts {
        return Err(Error::from_reason(format!(
            "sigmoid_biased_topk_from_logits requires 0 < top_k <= num_experts, got top_k={}, num_experts={}",
            top_k, num_experts
        )));
    }

    let logits_f32 = if logits.dtype()? == crate::array::DType::Float32 {
        logits.clone()
    } else {
        logits.astype(crate::array::DType::Float32)?
    };
    let scores = Activations::sigmoid(&logits_f32)?;
    let selection = match bias {
        Some(b) => scores.add(b)?,
        None => scores.clone(),
    };

    let top_indices = if deterministic_tie_break {
        selection
            .negative()?
            .argsort(Some(-1))?
            .slice_axis(1, 0, top_k_i64)?
    } else {
        let inds_full = selection.argpartition(-top_k, Some(-1))?;
        inds_full.slice_axis(1, num_experts - top_k_i64, num_experts)?
    };

    let mut top_weights = scores.take_along_axis(&top_indices, -1)?;
    if norm_topk {
        let denom = top_weights
            .sum(Some(&[-1]), Some(true))?
            .add_scalar(renorm_eps)?;
        top_weights = top_weights.div(&denom)?;
    }
    if route_scale != 1.0 {
        top_weights = top_weights.mul_scalar(route_scale)?;
    }
    Ok((top_weights, top_indices))
}

/// Static configuration for a [`TopKRouter`].
#[derive(Debug, Clone, Copy)]
pub struct RouterConfig {
    pub num_experts: usize,
    pub hidden: usize,
    pub top_k: usize,
    pub mode: RoutingMode,
}

/// Top-k MoE router.
///
/// Stores its own `weight` (`[num_experts, hidden]`) and `bias`
/// (`[num_experts]`) tensors plus a cached transposed view of the weight to
/// avoid rebuilding the transpose graph node on every forward pass. The
/// `route` method computes routing weights and indices for an input
/// `hidden [B, T, H]` according to `config.mode`.
pub struct TopKRouter {
    pub config: RouterConfig,
    /// Router gate weight, shape `[num_experts, hidden]`.
    pub weight: MxArray,
    /// Cached transposed weight, shape `[hidden, num_experts]`. Built once
    /// at construction; used by `route` via `addmm` for the fused matmul +
    /// bias add. Mirrors the `weight_t` caching pattern in
    /// `crate::nn::linear::Linear`.
    weight_t: MxArray,
    /// Router gate bias, shape `[num_experts]`.
    pub bias: MxArray,
}

impl TopKRouter {
    /// Construct a new router. The caller is responsible for the weight and
    /// bias shapes matching `config`; validation happens lazily on the first
    /// `route` call (via MLX shape errors) to avoid evaluating lazy tensors.
    pub fn new(config: RouterConfig, weight: MxArray, bias: MxArray) -> Result<Self> {
        let weight_t = weight.transpose(Some(&[1, 0]))?;
        Ok(Self {
            config,
            weight,
            weight_t,
            bias,
        })
    }

    /// Compute the top-k routing weights and indices for `hidden`.
    ///
    /// `hidden` must have shape `[B, T, H]`. The result is
    /// `(top_k_weights, top_k_indices)` with shape `[B, T, top_k]` each.
    /// Internally this flattens the leading dims to a 2D `[B*T, H]` matmul,
    /// then delegates the topk + softmax + (optional) renormalize math to
    /// [`topk_from_logits`], reshaping the result back to `[B, T, top_k]`.
    pub fn route(&self, hidden: &MxArray) -> Result<(MxArray, MxArray)> {
        let shape = hidden.shape()?;
        if shape.len() != 3 {
            return Err(Error::from_reason(format!(
                "TopKRouter::route expects 3D input [B, T, H], got {}D",
                shape.len()
            )));
        }
        let batch = shape[0];
        let seq_len = shape[1];
        let hidden_dim = shape[2];

        let num_experts = self.config.num_experts as i32;
        let top_k = self.config.top_k as i32;

        // Flatten leading dims for the matmul, like sparse_moe.rs.
        let ne = batch * seq_len;
        let x_flat = hidden.reshape(&[ne, hidden_dim])?;

        // Fused logits = x_flat @ weight_t + bias  → [ne, num_experts]
        // weight_t is cached; addmm fuses the bias add. Mirrors
        // `Linear::forward` in `crate::nn::linear`.
        let logits = x_flat.addmm(&self.bias, &self.weight_t, None, None)?;

        let (top_weights_flat, top_indices_flat) =
            topk_from_logits(&logits, num_experts, top_k, self.config.mode)?;

        // Reshape back to [B, T, top_k].
        let out_shape = [batch, seq_len, top_k as i64];
        let top_weights = top_weights_flat.reshape(&out_shape)?;
        let top_indices = top_indices_flat.reshape(&out_shape)?;

        Ok((top_weights, top_indices))
    }
}
