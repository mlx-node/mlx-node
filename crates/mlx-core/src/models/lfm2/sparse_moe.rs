//! LFM2.5 sparse Mixture-of-Experts feed-forward block.
//!
//! Mirrors HF `transformers/models/lfm2_moe/modeling_lfm2_moe.py::
//! Lfm2MoeTopKRouter.forward` and post-fix `mlx-lm/mlx_lm/models/lfm2_moe.py`
//! (mlx-lm PR #1354, "Fix LFM2 MoE routing to match the HF reference —
//! sigmoid gating") EXACTLY:
//!
//! ```text
//! gates  = sigmoid(gate(x))                          # NOT softmax
//! if use_expert_bias:
//!     inds = topk(gates + expert_bias)               # bias selects only
//!     scores = gather(gates, inds)                   # UNBIASED weights
//! else:
//!     scores, inds = topk(gates)
//! if norm_topk_prob: scores /= sum(scores, -1) + 1e-6
//! scores *= routed_scaling_factor
//! scores = scores.astype(x.dtype)
//! y = switch_mlp(x, inds)
//! y = (y * scores[..., None]).sum(axis=-2)
//! ```
//!
//! Differences from `qwen3_5_moe::SparseMoeBlock`:
//! - NO shared expert / shared_expert_gate.
//! - The learned `expert_bias` is a selection-only correction
//!   (DeepSeek-V3-style `e_score_correction_bias`): it perturbs top-k
//!   selection but is never gathered into the combination weights.
//!   Delegated to [`crate::moe::sigmoid_biased_topk_from_logits`].
//! - `expert_bias` stays f32 (matches Python `cast_predicate`).

use crate::array::{DType, MxArray};
use crate::models::quantized_linear::{LinearProj, QuantizedLinear};
use crate::moe::{SwitchGLU, sigmoid_biased_topk_from_logits};
use crate::nn::Linear;
use napi::bindgen_prelude::*;

use super::config::Lfm2Config;

/// LFM2.5 sparse MoE block.
pub struct Lfm2SparseMoeBlock {
    /// Router gate: `Standard(Linear)` for bf16/f16, `Quantized` for quantized
    /// checkpoints. Convert forces `feed_forward.gate` to 8-bit affine (never
    /// mxfp8) via `is_router_gate`, so the quantized form is 8-bit affine.
    gate: LinearProj,
    /// Expert-indexed SwiGLU (gather_mm / gather_qmm).
    switch_mlp: SwitchGLU,
    /// Per-expert routing bias `(num_experts,)`, kept f32. `None` when
    /// `use_expert_bias` is false.
    expert_bias: Option<MxArray>,
    top_k: i32,
    norm_topk_prob: bool,
    /// Scaling factor applied after renorm (HF default 1.0).
    routed_scaling_factor: f64,
}

impl Lfm2SparseMoeBlock {
    /// Build a bf16/f16 MoE block from config. Quantized experts/gate are
    /// installed afterward by the loader via the setters.
    pub fn new(config: &Lfm2Config) -> Result<Self> {
        let hidden = config.hidden_size;
        let num_experts = config
            .num_experts
            .ok_or_else(|| Error::from_reason("Lfm2SparseMoeBlock::new requires num_experts"))?;
        let top_k = config.num_experts_per_tok.ok_or_else(|| {
            Error::from_reason("Lfm2SparseMoeBlock::new requires num_experts_per_tok")
        })?;
        if num_experts <= 0 || top_k <= 0 || top_k > num_experts {
            return Err(Error::from_reason(format!(
                "Lfm2SparseMoeBlock requires 0 < num_experts_per_tok <= num_experts, \
                 got top_k={top_k} num_experts={num_experts}"
            )));
        }
        let moe_inter = config.moe_intermediate_size.ok_or_else(|| {
            Error::from_reason("Lfm2SparseMoeBlock::new requires moe_intermediate_size")
        })?;

        let gate = Linear::new(hidden as u32, num_experts as u32, Some(false))?;
        let switch_mlp = SwitchGLU::new(hidden as u32, moe_inter as u32, num_experts as u32)?;
        let expert_bias = if config.use_expert_bias.unwrap_or(true) {
            Some(MxArray::zeros(&[num_experts as i64], Some(DType::Float32))?)
        } else {
            None
        };

        let norm_topk_prob = config.norm_topk_prob.unwrap_or(true);
        let routed_scaling_factor = config.routed_scaling_factor.unwrap_or(1.0);

        Ok(Self {
            gate: LinearProj::Standard(gate),
            switch_mlp,
            expert_bias,
            top_k,
            norm_topk_prob,
            routed_scaling_factor,
        })
    }

    // ========== Weight setters (used by persistence) ==========

    pub fn set_gate_weight(&mut self, w: &MxArray) -> Result<()> {
        self.gate.set_weight(w, "feed_forward.gate")
    }

    pub fn set_quantized_gate(&mut self, q: QuantizedLinear) {
        self.gate.set_quantized(q);
    }

    pub fn set_switch_mlp(&mut self, m: SwitchGLU) {
        self.switch_mlp = m;
    }

    pub fn set_switch_mlp_gate_proj_weight(&mut self, w: &MxArray) {
        self.switch_mlp.set_gate_proj_weight(w);
    }

    pub fn set_switch_mlp_up_proj_weight(&mut self, w: &MxArray) {
        self.switch_mlp.set_up_proj_weight(w);
    }

    pub fn set_switch_mlp_down_proj_weight(&mut self, w: &MxArray) {
        self.switch_mlp.set_down_proj_weight(w);
    }

    /// Set the per-expert routing bias. Defensively re-cast to f32 to match
    /// Python `cast_predicate` (which excludes `expert_bias` from the bf16
    /// cast).
    pub fn set_expert_bias(&mut self, b: &MxArray) -> Result<()> {
        self.expert_bias = Some(b.astype(DType::Float32)?);
        Ok(())
    }

    /// Test-only inspector: whether an expert bias is currently installed.
    /// Used by persistence tests to assert the loader honors
    /// `config.use_expert_bias` for version-skewed checkpoints.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn expert_bias_is_some(&self) -> bool {
        self.expert_bias.is_some()
    }

    /// Forward pass. Input `x` is `[B, T, D]`; output is `[B, T, D]`.
    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let shape = x.shape()?;
        if shape.len() != 3 {
            return Err(Error::from_reason(format!(
                "Lfm2SparseMoeBlock::forward expects 3D input [B, T, D], got {}D",
                shape.len()
            )));
        }
        let batch = shape[0];
        let seq_len = shape[1];
        let hidden = shape[2];
        let ne = batch * seq_len;
        let k = self.top_k as i64;

        let x_flat = x.reshape(&[ne, hidden])?;
        let x_dtype = x.dtype()?;

        let logits = self.gate.forward(&x_flat)?;
        let (scores, inds) = sigmoid_biased_topk_from_logits(
            &logits,
            self.expert_bias.as_ref(),
            self.top_k,
            1e-6,
            self.routed_scaling_factor,
            self.norm_topk_prob,
            false,
        )?;
        let scores = scores.astype(x_dtype)?;

        // y = switch_mlp(x, inds);  y = (y * scores[..., None]).sum(axis=-2)
        let y = self.switch_mlp.forward(&x_flat, &inds)?; // [ne, k, hidden]
        let scores_exp = scores.reshape(&[ne, k, 1])?;
        let weighted = y.mul(&scores_exp)?;
        let out = weighted.sum(Some(&[1]), None)?; // [ne, hidden]
        out.reshape(&[batch, seq_len, hidden])
    }
}
