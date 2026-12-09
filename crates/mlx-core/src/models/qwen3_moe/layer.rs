//! Qwen3-MoE decoder layer.
//!
//! Pre-norm transformer block with standard RMSNorm, GQA attention with Q/K
//! norm + RoPE, and either a sparse MoE block or a dense SwiGLU MLP (when
//! `mlp_only_layers` or `decoder_sparse_step` marks the layer dense):
//!
//! ```text
//! h   = x + attention(input_layernorm(x))
//! out = h + mlp(post_attention_layernorm(h))
//! ```

use napi::bindgen_prelude::*;

use crate::array::{DType, MxArray};
use crate::models::quantized_linear::{MLPVariant, MixerResidual};
use crate::nn::RMSNorm;
use crate::transformer::KVCache;
#[cfg(feature = "test-hooks")]
use crate::transformer::MLP;
use crate::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, SeqId};

use super::attention::Qwen3MoeAttention;
#[cfg(feature = "test-hooks")]
use super::config::Qwen3MoeConfig;
use super::sparse_moe::Qwen3MoeSparseMoeBlock;

/// `h = x + delta`, `normed = norm(h)` fused in one kernel when supported,
/// else separate `add` + `RMSNorm`.
pub(crate) fn add_residual_norm(
    norm: &RMSNorm,
    x: &MxArray,
    delta: &MxArray,
) -> Result<(MxArray, MxArray)> {
    if let Some(pair) = norm.forward_residual_add(x, delta) {
        return Ok(pair);
    }
    let h = x.add(delta)?;
    let normed = norm.forward(&h)?;
    Ok((h, normed))
}

/// Cross-layer residual state threaded through [`Qwen3MoeDecoderLayer`]:
/// either an already-materialized hidden state (`Hidden`, e.g. layer 0 after
/// embedding or after a `down_proj` store-residual epilogue) or a deferred
/// `(h, delta)` pair whose sum fuses directly into the next layer's
/// `input_layernorm` (or `final_norm` after the last layer) via
/// [`RMSNorm::forward_residual_add`].
pub(crate) enum LayerResidual {
    Hidden(MxArray),
    Pending { h: MxArray, delta: MxArray },
}

impl LayerResidual {
    /// Apply `norm` to this residual state, returning `(materialized_h, normed)`.
    pub(crate) fn apply_norm(self, norm: &RMSNorm) -> Result<(MxArray, MxArray)> {
        match self {
            Self::Hidden(x) => {
                let normed = norm.forward(&x)?;
                Ok((x, normed))
            }
            Self::Pending { h, delta } => add_residual_norm(norm, &h, &delta),
        }
    }

    /// Apply `norm` and return only the normalized tensor (for `final_norm`).
    pub(crate) fn apply_final_norm_only(self, norm: &RMSNorm) -> Result<MxArray> {
        match self {
            Self::Hidden(x) => norm.forward(&x),
            Self::Pending { h, delta } => Ok(add_residual_norm(norm, &h, &delta)?.1),
        }
    }

    /// Slice axis 1 to the last token `[seq_len - 1 .. seq_len]` when `T > 1`,
    /// preserving `Pending` so `final_norm` fuses `h_last + delta_last` on a
    /// single row.
    pub(crate) fn slice_last_token(self) -> Result<Self> {
        match self {
            Self::Hidden(x) => {
                let seq_len = x.shape_at(1)?;
                if seq_len <= 0 {
                    return Err(Error::from_reason("LayerResidual::slice_last_token: empty"));
                }
                if seq_len > 1 {
                    Ok(Self::Hidden(x.slice_axis(1, seq_len - 1, seq_len)?))
                } else {
                    Ok(Self::Hidden(x))
                }
            }
            Self::Pending { h, delta } => {
                let seq_len = h.shape_at(1)?;
                if seq_len <= 0 {
                    return Err(Error::from_reason("LayerResidual::slice_last_token: empty"));
                }
                if seq_len > 1 {
                    Ok(Self::Pending {
                        h: h.slice_axis(1, seq_len - 1, seq_len)?,
                        delta: delta.slice_axis(1, seq_len - 1, seq_len)?,
                    })
                } else {
                    Ok(Self::Pending { h, delta })
                }
            }
        }
    }

    /// Materialize the pending array(s) without forcing an extra residual add.
    pub(crate) fn eval(&self) -> Result<()> {
        match self {
            Self::Hidden(h) => {
                h.eval();
                Ok(())
            }
            Self::Pending { h, delta } => MxArray::eval_arrays(&[h, delta]),
        }
    }

    /// Periodic prefill memory barrier matching
    /// [`crate::array::maybe_eval_clear_for_paged_prefill_layer`], evaluating
    /// both `(h, delta)` when `Pending` so the full layer graph is materialized
    /// without forcing a standalone residual add.
    pub(crate) fn maybe_eval_clear_for_paged_prefill_layer(&self, layer_idx: usize) -> Result<()> {
        let interval = crate::array::paged_prefill_eval_interval();
        if interval <= 0 {
            return Ok(());
        }
        if (layer_idx + 1).is_multiple_of(interval as usize) {
            match self {
                Self::Hidden(h) => {
                    MxArray::eval_arrays_with_context(&[h], "paged_prefill_layer_barrier")?;
                }
                Self::Pending { h, delta } => {
                    MxArray::eval_arrays_with_context(&[h, delta], "paged_prefill_layer_barrier")?;
                }
            }
            if crate::accelerator::cuda_ops_available() {
                crate::array::clear_cache();
            } else {
                crate::array::soft_trim_metal_cache(crate::array::SoftTrimPhase::Prefill);
            }
        }
        Ok(())
    }

    /// Borrow one underlying array (for discarded non-final chunk returns).
    pub(crate) fn into_discard_array(self) -> MxArray {
        match self {
            Self::Hidden(h) => h,
            Self::Pending { h, .. } => h,
        }
    }

    /// Materialize the summed hidden tensor when a caller needs a single array.
    #[allow(dead_code)]
    pub(crate) fn into_hidden(self) -> Result<MxArray> {
        match self {
            Self::Hidden(x) => Ok(x),
            Self::Pending { h, delta } => h.add(&delta),
        }
    }
}

enum AttnOut {
    /// `o_proj` already fused `x + attn_out` in its GEMM store epilogue.
    Hidden(MxArray),
    /// Standalone `attn_out` to fuse into `post_attention_layernorm`.
    Delta(MxArray),
}

/// Feed-forward sublayer of a Qwen3-MoE decoder layer: either dense SwiGLU
/// (`MLPVariant`) or sparse routed MoE (`Qwen3MoeSparseMoeBlock`).
pub enum Qwen3MoeMlp {
    Dense(Box<MLPVariant>),
    SparseMoe(Box<Qwen3MoeSparseMoeBlock>),
}

impl Qwen3MoeMlp {
    #[allow(dead_code)]
    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        match self {
            Self::Dense(mlp) => mlp.forward(x),
            Self::SparseMoe(moe) => moe.forward(x),
        }
    }
}

/// One Qwen3-MoE decoder layer.
pub struct Qwen3MoeDecoderLayer {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) attention: Qwen3MoeAttention,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub attention: Qwen3MoeAttention,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) mlp: Qwen3MoeMlp,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub mlp: Qwen3MoeMlp,
    pub(crate) input_layernorm: RMSNorm,
    pub(crate) post_attention_layernorm: RMSNorm,
}

impl Qwen3MoeDecoderLayer {
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn new(config: &Qwen3MoeConfig, layer_idx: usize) -> Result<Self> {
        let h = config.hidden_size;
        let yarn = config.parsed_yarn_scaling()?;
        let attention = Qwen3MoeAttention::new(
            h,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim(),
            config.rms_norm_eps,
            config.effective_rope_theta(),
            yarn,
            config.attention_bias,
            true,
        )?;
        let mlp = if config.is_moe_layer(layer_idx) {
            Qwen3MoeMlp::SparseMoe(Box::new(Qwen3MoeSparseMoeBlock::new(
                h,
                config.moe_intermediate_size,
                config.num_experts,
                config.num_experts_per_tok,
                config.norm_topk_prob,
            )?))
        } else {
            Qwen3MoeMlp::Dense(Box::new(MLPVariant::Standard(MLP::new(
                h as u32,
                config.intermediate_size as u32,
            )?)))
        };
        let input_layernorm = RMSNorm::new(h as u32, Some(config.rms_norm_eps))?;
        let post_attention_layernorm = RMSNorm::new(h as u32, Some(config.rms_norm_eps))?;
        Ok(Self {
            attention,
            mlp,
            input_layernorm,
            post_attention_layernorm,
        })
    }

    /// Construct directly from loaded sublayers without allocating throwaway
    /// random weight graphs.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn from_loaded(
        attention: Qwen3MoeAttention,
        mlp: Qwen3MoeMlp,
        input_layernorm: RMSNorm,
        post_attention_layernorm: RMSNorm,
    ) -> Self {
        Self::from_loaded_inner(attention, mlp, input_layernorm, post_attention_layernorm)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn from_loaded(
        attention: Qwen3MoeAttention,
        mlp: Qwen3MoeMlp,
        input_layernorm: RMSNorm,
        post_attention_layernorm: RMSNorm,
    ) -> Self {
        Self::from_loaded_inner(attention, mlp, input_layernorm, post_attention_layernorm)
    }

    fn from_loaded_inner(
        attention: Qwen3MoeAttention,
        mlp: Qwen3MoeMlp,
        input_layernorm: RMSNorm,
        post_attention_layernorm: RMSNorm,
    ) -> Self {
        Self {
            attention,
            mlp,
            input_layernorm,
            post_attention_layernorm,
        }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn is_moe_layer(&self) -> bool {
        matches!(self.mlp, Qwen3MoeMlp::SparseMoe(_))
    }

    fn apply_post_attn_and_mlp_residual(
        &self,
        x: MxArray,
        attn_res: AttnOut,
        is_prefill: bool,
        int8_prefill: bool,
    ) -> Result<LayerResidual> {
        let (h, ffn_normed) = match attn_res {
            AttnOut::Hidden(h) => {
                let normed = self.post_attention_layernorm.forward(&h)?;
                (h, normed)
            }
            AttnOut::Delta(attn_out) => {
                add_residual_norm(&self.post_attention_layernorm, &x, &attn_out)?
            }
        };
        match &self.mlp {
            Qwen3MoeMlp::Dense(mlp) => {
                let rows = ffn_normed.size()? as i64
                    / ffn_normed
                        .shape_at(ffn_normed.ndim()?.saturating_sub(1))?
                        .max(1);
                let use_down_store = is_prefill
                    && ffn_normed.dtype()? == DType::BFloat16
                    && mlp.down_proj_store_route(rows)?;
                if use_down_store {
                    let out =
                        mlp.forward_store_residual_with_int8(&ffn_normed, &h, int8_prefill)?;
                    Ok(LayerResidual::Hidden(out))
                } else {
                    let delta = mlp.forward_with_int8(&ffn_normed, is_prefill && int8_prefill)?;
                    Ok(LayerResidual::Pending { h, delta })
                }
            }
            Qwen3MoeMlp::SparseMoe(moe) => {
                let delta = moe.forward(&ffn_normed)?;
                Ok(LayerResidual::Pending { h, delta })
            }
        }
    }

    /// Flat forward: `x: [B, T, hidden]` -> `[B, T, hidden]`.
    #[allow(dead_code)]
    pub fn forward(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        cache: Option<&mut KVCache>,
    ) -> Result<MxArray> {
        let is_prefill = x.shape_at(1)? > 1;
        self.forward_residual(
            LayerResidual::Hidden(x.clone()),
            mask,
            cache,
            is_prefill,
            false,
            None,
        )?
        .into_hidden()
    }

    /// Flat forward threading [`LayerResidual`] across layers with optional
    /// store-residual epilogue, INT8-activation NAX prefill, and a shared
    /// prebuilt `[1]` RoPE offset array.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_residual(
        &self,
        input: LayerResidual,
        mask: Option<&MxArray>,
        cache: Option<&mut KVCache>,
        is_prefill: bool,
        int8_prefill: bool,
        prebuilt_rope_offset: Option<&MxArray>,
    ) -> Result<LayerResidual> {
        let (x, normed) = input.apply_norm(&self.input_layernorm)?;
        let rows = x.size()? as i64 / x.shape_at(x.ndim()?.saturating_sub(1))?.max(1);
        let use_o_store = is_prefill
            && x.dtype()? == DType::BFloat16
            && self.attention.o_proj_store_route(rows)?;
        let attn_res = if use_o_store {
            AttnOut::Hidden(self.attention.forward_with_options(
                &normed,
                mask,
                cache,
                Some(MixerResidual::Store(&x)),
                int8_prefill,
                prebuilt_rope_offset,
            )?)
        } else {
            AttnOut::Delta(self.attention.forward_with_options(
                &normed,
                mask,
                cache,
                None,
                is_prefill && int8_prefill,
                prebuilt_rope_offset,
            )?)
        };
        self.apply_post_attn_and_mlp_residual(x, attn_res, is_prefill, int8_prefill)
    }

    /// Single-sequence paged forward threading [`LayerResidual`] across layers.
    /// Every Qwen3-MoE layer is full attention, so `layer_idx` IS the adapter's
    /// attention-layer ordinal.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_paged_residual(
        &self,
        input: LayerResidual,
        adapter: &mut PagedKVCacheAdapter,
        layer_idx: u32,
        first_logical_position: u32,
        cached_prefix_len: u32,
        is_prefill: bool,
        int8_prefill: bool,
        prebuilt_rope_offset: Option<&MxArray>,
    ) -> Result<LayerResidual> {
        let (x, normed) = input.apply_norm(&self.input_layernorm)?;
        let rows = x.size()? as i64 / x.shape_at(x.ndim()?.saturating_sub(1))?.max(1);
        let use_o_store = is_prefill
            && x.dtype()? == DType::BFloat16
            && self.attention.o_proj_store_route(rows)?;
        let attn_res = if use_o_store {
            AttnOut::Hidden(self.attention.forward_paged_with_options(
                &normed,
                adapter,
                layer_idx,
                first_logical_position,
                cached_prefix_len,
                is_prefill,
                Some(MixerResidual::Store(&x)),
                int8_prefill,
                prebuilt_rope_offset,
            )?)
        } else {
            AttnOut::Delta(self.attention.forward_paged_with_options(
                &normed,
                adapter,
                layer_idx,
                first_logical_position,
                cached_prefix_len,
                is_prefill,
                None,
                is_prefill && int8_prefill,
                prebuilt_rope_offset,
            )?)
        };
        self.apply_post_attn_and_mlp_residual(x, attn_res, is_prefill, int8_prefill)
    }

    /// Batched paged decode threading [`LayerResidual`] across layers:
    /// `[N, 1, H]` rows, one token each.
    pub(crate) fn forward_paged_batched_residual(
        &self,
        input: LayerResidual,
        adapter: &mut PagedKVCacheAdapter,
        layer_idx: u32,
        rows: &[(SeqId, u32)],
    ) -> Result<LayerResidual> {
        let (x, normed) = input.apply_norm(&self.input_layernorm)?;
        let attn_out = self
            .attention
            .forward_paged_batched(&normed, adapter, layer_idx, rows)?;
        self.apply_post_attn_and_mlp_residual(x, AttnOut::Delta(attn_out), false, false)
    }
}
