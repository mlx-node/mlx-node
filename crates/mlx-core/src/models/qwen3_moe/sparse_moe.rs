//! Qwen3-MoE sparse Mixture-of-Experts block (routed-only, no shared expert).
//!
//! Routing math matches HuggingFace `Qwen3MoeSparseMoeBlock` and `mlx-lm`:
//! 1. `logits = gate(x_flat)` -> `[N, num_experts]`
//! 2. Fast path (K-quant `q4k`/`q5k`/`q6k` on Metal, `top_k <= 8`, BF16 input):
//!    `SwitchGLU::forward_grouped_routed` (`mlx_splash_moe_routed`) computes
//!    F32 softmax, top-k, optional renormalization, SwiGLU expert projections,
//!    and weighted reduction in fused grouped GPU dispatches.
//! 3. Generic path (affine / MXFP / NVFP / sym8 / BF16 / non-Metal / `top_k > 8`):
//!    [`crate::moe::topk_from_logits`] with [`RoutingMode::Qwen3Moe`] (F32
//!    softmax-then-top-k + optional renormalization), [`SwitchGLU::forward`],
//!    and F32 weighted sum cast back to `y.dtype()`.

use napi::bindgen_prelude::*;

use crate::array::{DType, MxArray};
use crate::models::quantized_linear::LinearProj;
use crate::moe::splash::RoutedGroupedStatic;
use crate::moe::{RoutingMode, SwitchGLU, topk_from_logits};
#[cfg(feature = "test-hooks")]
use crate::nn::Linear;

/// Routed-only sparse MoE block for `qwen3_moe`.
pub struct Qwen3MoeSparseMoeBlock {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) gate: LinearProj,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub gate: LinearProj,
    switch_mlp: SwitchGLU,
    num_experts: i32,
    top_k: i32,
    norm_topk_prob: bool,
    /// Cached static weight-only eligibility for `mlx_splash_moe_routed`,
    /// refreshed whenever `switch_mlp` is installed or tiled.
    routed_grouped_static: Option<RoutedGroupedStatic>,
}

impl Qwen3MoeSparseMoeBlock {
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn new(
        hidden_size: i32,
        moe_intermediate_size: i32,
        num_experts: i32,
        top_k: i32,
        norm_topk_prob: bool,
    ) -> Result<Self> {
        let gate = LinearProj::Standard(Linear::new(
            hidden_size as u32,
            num_experts as u32,
            Some(false),
        )?);
        let switch_mlp = SwitchGLU::new(
            hidden_size as u32,
            moe_intermediate_size as u32,
            num_experts as u32,
        )?;
        let routed_grouped_static = switch_mlp.routed_grouped_static()?;
        Ok(Self {
            gate,
            switch_mlp,
            num_experts,
            top_k,
            norm_topk_prob,
            routed_grouped_static,
        })
    }

    /// Construct directly from loaded router gate and expert `SwitchGLU`
    /// without creating throwaway random expert weight graphs.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn from_loaded(
        gate: LinearProj,
        switch_mlp: SwitchGLU,
        num_experts: i32,
        top_k: i32,
        norm_topk_prob: bool,
    ) -> Result<Self> {
        Self::from_loaded_inner(gate, switch_mlp, num_experts, top_k, norm_topk_prob)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn from_loaded(
        gate: LinearProj,
        switch_mlp: SwitchGLU,
        num_experts: i32,
        top_k: i32,
        norm_topk_prob: bool,
    ) -> Result<Self> {
        Self::from_loaded_inner(gate, switch_mlp, num_experts, top_k, norm_topk_prob)
    }

    fn from_loaded_inner(
        gate: LinearProj,
        switch_mlp: SwitchGLU,
        num_experts: i32,
        top_k: i32,
        norm_topk_prob: bool,
    ) -> Result<Self> {
        let routed_grouped_static = switch_mlp.routed_grouped_static()?;
        Ok(Self {
            gate,
            switch_mlp,
            num_experts,
            top_k,
            norm_topk_prob,
            routed_grouped_static,
        })
    }

    /// Read-only access to the expert `SwitchGLU` (kept non-mutable outside
    /// this module so `routed_grouped_static` can never go stale).
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn switch_mlp(&self) -> &SwitchGLU {
        &self.switch_mlp
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn routed_grouped_static(&self) -> Option<RoutedGroupedStatic> {
        self.routed_grouped_static
    }

    /// Forward pass: `x: [B, T, H]` -> `[B, T, H]`.
    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let shape = x.shape()?;
        if shape.len() != 3 {
            return Err(Error::from_reason(format!(
                "Qwen3MoeSparseMoeBlock::forward expects 3D [B, T, H], got {:?}",
                shape.as_ref()
            )));
        }
        let batch = shape[0];
        let seq_len = shape[1];
        let hidden = shape[2];
        let n = batch * seq_len;
        let x_flat = x.reshape(&[n, hidden])?;

        let logits = self.gate.forward(&x_flat)?;

        if self.top_k <= 8
            && self.routed_grouped_static.is_some()
            && SwitchGLU::supports_grouped_routed_fast_dims(
                self.routed_grouped_static,
                n,
                hidden,
                x.dtype()?,
            )
        {
            // `mlx_splash_moe_routed` promotes BF16 router logits to F32 on
            // read inside `splash_moe_route`, running exact F32 softmax, top-k,
            // renorm, and combine with zero extra `AsType` dispatches.
            let logits_for_splash = match logits.dtype()? {
                DType::Float32 | DType::BFloat16 => logits,
                _ => logits.astype(DType::Float32)?,
            };
            let out = self.switch_mlp.forward_grouped_routed(
                &x_flat,
                &logits_for_splash,
                self.top_k,
                self.norm_topk_prob,
                None,
            )?;
            return out.reshape(&[batch, seq_len, hidden]);
        }

        let (top_weights, top_indices) = topk_from_logits(
            &logits,
            self.num_experts,
            self.top_k,
            RoutingMode::Qwen3Moe {
                renormalize_topk: self.norm_topk_prob,
            },
        )?;
        let y = self.switch_mlp.forward(&x_flat, &top_indices)?;
        let y_dtype = y.dtype()?;
        let weighted = y
            .mul(&top_weights.reshape(&[n, self.top_k as i64, 1])?)?
            .sum(Some(&[1]), Some(false))?;
        let out = if weighted.dtype()? != y_dtype {
            weighted.astype(y_dtype)?
        } else {
            weighted
        };
        out.reshape(&[batch, seq_len, hidden])
    }

    /// Interleave routed K-quant expert slabs into Tiled64 layout for
    /// `mlx_splash_moe_routed`. Returns `true` when tiling occurred.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn tile_grouped_routed_layout(&mut self) -> Result<bool> {
        self.tile_grouped_routed_layout_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn tile_grouped_routed_layout(&mut self) -> Result<bool> {
        self.tile_grouped_routed_layout_inner()
    }

    fn tile_grouped_routed_layout_inner(&mut self) -> Result<bool> {
        let tiled = self.switch_mlp.tile_grouped_routed_layout()?;
        if tiled {
            self.routed_grouped_static = self.switch_mlp.routed_grouped_static()?;
        }
        Ok(tiled)
    }
}
