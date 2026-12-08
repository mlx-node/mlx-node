//! End-to-end forward pass for the OpenAI Privacy Filter model.
//!
//! Wires the 8 transformer [`Block`]s together with the input embedding,
//! the final RMSNorm, and the classifier head to produce per-token
//! logits ready for Viterbi decoding.
//!
//! ```text
//!   input_ids [B, T]
//!         │
//!         ├── embed_tokens[input_ids]   → hidden [B, T, 640]
//!         │
//!         ├── for layer in 0..8:
//!         │     Block { input_layernorm → AttentionLayer
//!         │             post_attention_layernorm → GptOssMlp }
//!         │
//!         ├── final RMSNorm (model.norm)
//!         └── classifier head (score.weight / score.bias)
//!                                       → logits [B, T, 33]
//! ```
//!
//! Shared per-model state (YaRN frequencies) is computed once at load
//! time and threaded through every block as a `&MxArray`. The runtime
//! call sequence is identical to mlx-lm's reference forward pass — see
//! `mlx-lm/mlx_lm/models/gpt_oss.py` — modulo bidirectional banded
//! attention (no KV cache) and the per-token classifier output instead
//! of an LM head.

use crate::array::MxArray;
use crate::array::banded_attention::build_band_mask;
use crate::nn::RMSNorm;
use napi::bindgen_prelude::*;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::path::Path;

use super::classifier::classifier_forward;
use super::persistence::{LoadedModel, load_from_directory};
use super::transformer::Block;
use super::yarn::compute_yarn_freqs;

/// A loaded privacy-filter model plus its precomputed YaRN frequencies.
///
/// The frequencies depend only on `head_dim` and `rope_parameters` so we
/// build them once at load time and share the resulting `[head_dim/2]`
/// f32 array across all 8 attention layers.
pub struct PrivacyFilterModel {
    pub loaded: LoadedModel,
    /// Shared YaRN frequencies (`[head_dim / 2]`, f32).
    pub yarn_freqs: MxArray,
}

impl PrivacyFilterModel {
    /// Load a privacy-filter checkpoint from a directory and precompute
    /// the shared YaRN frequencies.
    pub fn load_from_dir(path: &Path) -> Result<Self> {
        let loaded = load_from_directory(path)?;
        let yarn_freqs =
            compute_yarn_freqs(loaded.config.head_dim, &loaded.config.rope_parameters)?;
        Ok(Self { loaded, yarn_freqs })
    }

    /// Run the full forward pass and return per-token logits.
    ///
    /// - `input_ids` shape `[B, T]`, dtype int32 / int64 / uint32 (anything
    ///   `mx.take` accepts as an integer index).
    /// - Output shape `[B, T, num_classes]` (33 for the shipped
    ///   privacy-filter checkpoint).
    /// - Output dtype is the model's native weight dtype (bf16 for the
    ///   shipped checkpoint); callers wanting f32 should `astype` the
    ///   result themselves.
    pub fn forward_logits(&self, input_ids: &MxArray) -> Result<MxArray> {
        let weights = &self.loaded.weights;
        let cfg = &self.loaded.config;

        // 1. Embedding lookup: hidden = embed_tokens[input_ids].
        //    `take(axis=0)` on `[vocab, hidden]` with `[B, T]` indices
        //    produces `[B, T, hidden]`. Same pattern as
        //    `crate::nn::Embedding::forward`.
        let mut hidden = weights.embed_tokens.take(input_ids, 0)?;
        let seq_len = hidden.shape_at(1)?;

        // 2. Run all 8 transformer blocks. Each block needs to know
        //    whether to apply the sliding band or run full bidirectional
        //    attention — gpt-oss alternates by default. `band_for_layer`
        //    only ever returns a handful of distinct values (2 for the
        //    default alternation), so the `[T, T]` band mask is built
        //    once per distinct value here and reused across every layer
        //    that shares it, instead of being rebuilt from scratch on
        //    each of the 8 layers.
        let mut band_mask_cache: HashMap<i32, MxArray> = HashMap::new();
        for (layer_idx, layer) in weights.layers.iter().enumerate() {
            let band = cfg.band_for_layer(layer_idx);
            if let Entry::Vacant(entry) = band_mask_cache.entry(band) {
                entry.insert(build_band_mask(seq_len, band)?);
            }
            let band_mask = band_mask_cache
                .get(&band)
                .ok_or_else(|| Error::from_reason("band_mask inserted above"))?;

            let block = Block {
                weights: layer,
                config: cfg,
                yarn_freqs: &self.yarn_freqs,
                band_mask,
            };
            hidden = block.forward(&hidden)?;
        }

        // 3. Final RMSNorm (model.norm).
        let final_norm = RMSNorm::from_weight(&weights.final_norm, Some(cfg.rms_norm_eps as f64))?;
        let hidden = final_norm.forward(&hidden)?;

        // 4. Classifier head — `score.weight` `[33, hidden]`,
        //    `score.bias` `[33]`. See [`classifier_forward`].
        classifier_forward(&hidden, &weights.score_weight, &weights.score_bias)
    }
}
