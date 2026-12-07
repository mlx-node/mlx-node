//! AttentionLayer for the OpenAI Privacy Filter.
//!
//! Composes:
//! - Q/K/V projections with bias (GQA: 14 query heads, 2 KV heads, head_dim=64
//!   for the shipped 8-layer checkpoint).
//! - YaRN-scaled RoPE applied to Q and K (frequencies precomputed once at
//!   model load and shared across all 8 layers — see [`super::yarn`]).
//! - [`banded_attention`] with per-head attention sinks and a bidirectional
//!   band equal to `sliding_window`.
//! - Output projection with bias.
//!
//! The layer is intentionally a thin borrow-only wrapper around
//! [`AttnWeights`] and [`PrivacyFilterConfig`]; the model assembles it on the
//! fly during the forward pass. No mutable state lives here — KV caches are
//! not applicable to the bidirectional token-classification setting.

use crate::array::{MxArray, banded_attention};
use crate::nn::RoPE;
use napi::bindgen_prelude::*;

use super::config::PrivacyFilterConfig;
use super::persistence::AttnWeights;

/// One privacy-filter attention block, parameterised by borrowed weights /
/// config / shared YaRN frequencies.
pub struct AttentionLayer<'a> {
    pub weights: &'a AttnWeights,
    pub config: &'a PrivacyFilterConfig,
    /// Shape `[head_dim / 2]`, `f32`. Built once at model load.
    pub yarn_freqs: &'a MxArray,
}

impl<'a> AttentionLayer<'a> {
    /// Compute one block's attention forward pass.
    ///
    /// Input shape:  `[B, T, hidden_size]`
    /// Output shape: `[B, T, hidden_size]`
    ///
    /// `band_mask` is the precomputed `[T, T]` bidirectional band mask
    /// (`0` where `|q_pos - k_pos| <= band`, `-inf` otherwise) for this
    /// layer's attention window — built once via
    /// `crate::array::banded_attention::build_band_mask` and shared by
    /// every layer of the same type (`sliding_attention` vs
    /// `full_attention`; see [`PrivacyFilterConfig::band_for_layer`]).
    /// Building it once per distinct `(T, band)` pair instead of once per
    /// layer matters here: gpt-oss alternates only 2 distinct bands
    /// across the whole stack, so per-layer rebuilding is pure waste.
    pub fn forward(&self, hidden: &MxArray, band_mask: &MxArray) -> Result<MxArray> {
        let batch = hidden.shape_at(0)?;
        let seq_len = hidden.shape_at(1)?;

        let hidden_size = self.config.hidden_size as i64;
        let head_dim = self.config.head_dim as i64;
        let num_q_heads = self.config.num_attention_heads as i64;
        let num_kv_heads = self.config.num_key_value_heads as i64;
        let q_dim = num_q_heads * head_dim; // 14 * 64 = 896

        // 1. Q, K, V projections with bias via canonical `LinearProj`.
        let q = self.weights.q_proj.forward(hidden)?;
        let k = self.weights.k_proj.forward(hidden)?;
        let v = self.weights.v_proj.forward(hidden)?;

        // 2. Reshape `[B, T, *]` to `[B, T, H, D]` and permute to `[B, H, T, D]`.
        let q = q
            .reshape(&[batch, seq_len, num_q_heads, head_dim])?
            .transpose(Some(&[0, 2, 1, 3]))?;
        let k = k
            .reshape(&[batch, seq_len, num_kv_heads, head_dim])?
            .transpose(Some(&[0, 2, 1, 3]))?;
        let v = v
            .reshape(&[batch, seq_len, num_kv_heads, head_dim])?
            .transpose(Some(&[0, 2, 1, 3]))?;

        // 3-4. YaRN RoPE on Q and K with native-dtype `attention_factor`
        //      (mscale) pre-scaling. Offset is always 0 (bidirectional
        //      self-attention over a single chunk — no KV cache).
        //      `traditional=true` selects interleaved [::2]/[1::2] pairs
        //      matching HF `_apply_rotary_emb`, while `RoPE::with_freqs`
        //      pre-scales via `mul_scalar` so bf16 stays intact.
        let rope = RoPE::with_freqs(
            head_dim as i32,
            true,
            self.yarn_freqs.clone(),
            Some(self.config.rope_parameters.attention_factor() as f64),
        );
        let q = rope.forward(&q, Some(0))?;
        let k = rope.forward(&k, Some(0))?;

        // 5. Banded attention with per-head sinks. Sliding window is
        //    bidirectional: |q - k| <= band, already baked into
        //    `band_mask` by the caller because gpt-oss alternates
        //    sliding / full attention per layer — see
        //    [`PrivacyFilterConfig::band_for_layer`].
        let attn = banded_attention(&q, &k, &v, &self.weights.sinks, band_mask)?;

        // 6. Merge heads `[B, H, T, D]` → `[B, T, H*D]` and apply the output
        //    projection (`o_proj.weight` shape `[hidden_size, num_q_heads *
        //    head_dim]`, so its transpose maps `q_dim → hidden_size`).
        let merged = attn
            .transpose(Some(&[0, 2, 1, 3]))?
            .reshape(&[batch, seq_len, q_dim])?;

        let out = self.weights.o_proj.forward(&merged)?;

        // Output shape sanity: `[B, T, hidden_size]`. Use a debug_assert so
        // tests pin the contract without paying for a shape check on every
        // production forward.
        debug_assert_eq!(
            out.shape()?.as_ref(),
            &[batch, seq_len, hidden_size],
            "AttentionLayer::forward output shape mismatch"
        );
        let _ = hidden_size; // silence unused warning in release builds
        Ok(out)
    }
}
