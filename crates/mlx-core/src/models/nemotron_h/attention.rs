//! NemotronH GQA attention mixer: bias-free projections, no Q/K RMSNorm, no
//! softcap.
//!
//! NoPE - no positional rotation anywhere. HF, vLLM and mlx-lm all agree
//! (`apply_rotary_pos_emb` is defined in the HF module but never called from
//! this class); position reaches the model through the Mamba-2 mixers.
//!
//! The MTP head is a real decoder layer with its own KV cache group, so it
//! drives this same `forward` with its own per-layer cache.

use crate::array::{DType, MxArray};
use crate::models::attention_core::{
    BatchedDecodeLabels, CacheHitPrefillRoute, PagedAttentionCore,
};
use crate::models::quantized_linear::LinearProj;
use crate::nn::Linear;
use crate::transformer::KVCache;
use crate::transformer::paged_kv_cache_adapter::{
    PagedDecodeRouteHint, PagedKVCacheAdapter, SeqId,
};
use napi::bindgen_prelude::*;

use super::config::NemotronHConfig;

/// The dtype the block-paged KV pool stores, and therefore the dtype the flat
/// `KVCache` must end up holding for the two lanes to run the same attention
/// arithmetic. Hard constraint: `PagedKVCacheAdapter` rejects anything but
/// half-precision and the pool is byte-allocated for 2-byte elements, while
/// the flat cache has no dtype of its own — it stores whatever the residual
/// stream hands the K/V projections (see `gated_rmsnorm` in `mamba2.rs`).
///
/// `pub(crate)` so the loader seam gate in `persistence.rs` asserts against
/// this constant instead of re-typing the literal.
#[cfg(not(feature = "test-hooks"))]
pub(crate) const PAGED_KV_IO_DTYPE: DType = DType::BFloat16;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const PAGED_KV_IO_DTYPE: DType = DType::BFloat16;

pub struct NemotronHAttention {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) q_proj: LinearProj,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub q_proj: LinearProj,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) k_proj: LinearProj,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub k_proj: LinearProj,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) v_proj: LinearProj,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub v_proj: LinearProj,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) o_proj: LinearProj,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub o_proj: LinearProj,
    pub(crate) num_heads: i32,
    pub(crate) num_kv_heads: i32,
    pub(crate) head_dim: i32,
    pub(crate) scale: f64,
}

impl NemotronHAttention {
    pub fn new(config: &NemotronHConfig) -> Result<Self> {
        let h = config.hidden_size as u32;
        let q_dim = (config.num_attention_heads * config.head_dim) as u32;
        let kv_dim = (config.num_key_value_heads * config.head_dim) as u32;

        let q_proj = LinearProj::Standard(Linear::new(h, q_dim, Some(false))?);
        let k_proj = LinearProj::Standard(Linear::new(h, kv_dim, Some(false))?);
        let v_proj = LinearProj::Standard(Linear::new(h, kv_dim, Some(false))?);
        let o_proj = LinearProj::Standard(Linear::new(q_dim, h, Some(false))?);

        let scale = (config.head_dim as f64).powf(-0.5);

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            num_heads: config.num_attention_heads,
            num_kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            scale,
        })
    }
}

impl NemotronHAttention {
    /// Standard causal attention forward with an optional flat KVCache.
    pub fn forward(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        cache: Option<&mut KVCache>,
    ) -> Result<MxArray> {
        self.paged_core().forward_flat(x, mask, cache)
    }

    pub fn is_quantized(&self) -> bool {
        self.q_proj.is_quantized()
            || self.k_proj.is_quantized()
            || self.v_proj.is_quantized()
            || self.o_proj.is_quantized()
    }

    /// The shared paged skeleton with Nemotron-H's parameterization: no
    /// Q/K norm, no RoPE (NoPE — position reaches the model through the
    /// Mamba-2 mixers), `Auto` decode route, the unconditional
    /// `gather_kv_for_prefill_chunk` bridge for cache-hit prefill, and a
    /// `PAGED_KV_IO_DTYPE` cast at the pool boundary (a production bf16
    /// stream is a no-op; an f32 one — unit-test fixtures — is accepted).
    fn paged_core(&self) -> PagedAttentionCore<'_> {
        PagedAttentionCore {
            q_proj: &self.q_proj,
            k_proj: &self.k_proj,
            v_proj: &self.v_proj,
            o_proj: &self.o_proj,
            fused_qkv: None,
            fused_qk: None,
            fused_kv: None,
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            scale: self.scale,
            qk_norm: None,
            rope: None,
            prebuilt_rope_offset: None,
            kv_io_dtype: Some(PAGED_KV_IO_DTYPE),
            decode_route_hint: PagedDecodeRouteHint::Auto,
            cache_hit_prefill: CacheHitPrefillRoute::BridgeUnconditional,
            family: "nemotron_h",
        }
    }

    /// Block-paged forward driven by the PagedKVCacheAdapter.
    ///
    /// Mirrors the LFM2 forward_paged contract: `x` is already pre-normalized,
    /// `attn_layer_idx` is the ATTENTION-LAYER ORDINAL into the adapter's
    /// LayerKVPool (NOT the absolute decoder index), and the caller must have
    /// recorded the suffix in the adapter BEFORE this call or the
    /// `update_keys_values` alignment check fails.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_paged(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        first_logical_position: u32,
        cached_prefix_len: u32,
        is_prefill: bool,
    ) -> Result<MxArray> {
        self.paged_core().forward_paged(
            x,
            adapter,
            attn_layer_idx,
            first_logical_position,
            cached_prefix_len,
            is_prefill,
            None,
        )
    }

    /// Uniform batched paged decode for the continuous-batching lane.
    ///
    /// One token per row, one batched native K/V write and one batched gather.
    /// No serial fallback - a genuine N-row wave must share the weight stream.
    /// `rows` carries the (seq id, logical position) pairs the adapter needs
    /// for slot mapping; being NoPE, nothing rotates them.
    pub(crate) fn forward_paged_batched(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        rows: &[(SeqId, u32)],
    ) -> Result<MxArray> {
        self.paged_core().forward_paged_batched(
            x,
            adapter,
            attn_layer_idx,
            rows,
            &BatchedDecodeLabels {
                type_name: "NemotronHAttention",
                family: "NemotronH",
            },
        )
    }
}
