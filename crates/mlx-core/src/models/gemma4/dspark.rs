//! DeepSeek DSpark draft model for Gemma 4 speculative decoding.
//!
//! Standalone 5-layer draft transformer that cross-attends to fused
//! target-layer hidden states and drafts a `block_size`-token block via mask
//! tokens. Port of the DeepSpec reference
//! (`deepspec/modeling/dspark/gemma4/modeling.py` + `markov_head.py` +
//! `common.py`), inference subset only: the draft backbone, markov bias head,
//! confidence head, context K/V cache, and weight loader. The generation-engine
//! loop and target-side hidden-state capture live elsewhere.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use mlx_sys as sys;
use napi::bindgen_prelude::*;
use rand::Rng;
use serde::Deserialize;

use crate::array::attention::scaled_dot_product_attention;
use crate::array::{DType, MxArray};
use crate::nn::{Embedding, Linear, RMSNorm};
use crate::sampling::{self, SamplingConfig};
use crate::transformer::kv_cache::KVCache;
use crate::utils::safetensors::load_safetensors_lazy;

use crate::models::quantized_linear::LinearProj;

use super::attention::Gemma4ProportionalRoPE;
use super::mlp::GemmaMLP;

/// Draft architecture name required in the checkpoint's `architectures` list.
pub const DSPARK_ARCHITECTURE: &str = "Gemma4DSparkModel";

// Greedy-vs-sampled detection for draft sampling uses the ENGINE's
// `sampling::is_greedy_temperature` predicate — the same predicate the
// speculative-decode loop (`engine::dspark_turn::run_dspark_turn`) uses for
// its accept policy. The two MUST agree: at a "greedy" temperature the loop
// requires `draft_dists` to be EMPTY (argmax accept, no RNG), while at a
// "sampled" temperature it requires one proposal distribution per drafted
// token. A private threshold here (the DeepSpec reference used
// `temperature < 1e-5`) would disagree with the engine on temperatures in
// (1e-6, 1e-5) and hard-error the sampled accept path.

// Fixed DSpark v1 checkpoint geometry. The loader's 74-tensor completeness
// gate derives its expected keys and shapes from the config, so these values
// are PINNED at validation rather than trusted from config.json — a
// config-consistent checkpoint with different geometry (fewer layers, no
// confidence head, other head widths, other rope constants) must be rejected,
// not silently loaded under a weaker contract.
pub const DSPARK_NUM_LAYERS: usize = 5;
const DSPARK_NUM_ATTENTION_HEADS: i64 = 16;
const DSPARK_NUM_KV_HEADS: i64 = 1;
const DSPARK_GLOBAL_HEAD_DIM: i64 = 512;
const DSPARK_PARTIAL_ROTARY_FACTOR: f64 = 0.25;
const DSPARK_ROPE_THETA: f64 = 1_000_000.0;
/// Pinned like the geometry above: `block_size` flows straight into the
/// default `mtp_depth` (resolve_params) and sizes every `[1, 1+L, vocab]`
/// verify forward, so a corrupted config with real weights and a huge
/// block_size would otherwise turn the first request into an OOM/abort.
const DSPARK_BLOCK_SIZE: usize = 7;

// ============================================
// Config
// ============================================

/// RoPE parameters for the draft's full-attention layers
/// (`rope_parameters.full_attention` in config.json).
#[derive(Debug, Clone, Deserialize)]
pub struct DsparkFullAttentionRope {
    pub partial_rotary_factor: f64,
    pub rope_theta: f64,
    pub rope_type: String,
}

/// `rope_parameters` sub-object of the draft config.
#[derive(Debug, Clone, Deserialize)]
pub struct DsparkRopeParameters {
    pub full_attention: DsparkFullAttentionRope,
}

/// DSpark draft model configuration, deserialized from the draft directory's
/// `config.json`. Field set mirrors the DeepSpec `build_draft_config` output.
#[derive(Debug, Clone, Deserialize)]
pub struct DsparkConfig {
    pub architectures: Vec<String>,
    pub block_size: usize,
    pub mask_token_id: i32,
    pub hidden_size: i64,
    pub intermediate_size: i64,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i64,
    pub global_head_dim: i64,
    pub num_global_key_value_heads: i64,
    pub rms_norm_eps: f64,
    pub final_logit_softcapping: Option<f64>,
    pub vocab_size: i64,
    pub target_layer_ids: Vec<i64>,
    pub num_target_layers: Option<usize>,
    pub markov_rank: i64,
    pub markov_head_type: Option<String>,
    pub enable_confidence_head: bool,
    pub attention_k_eq_v: bool,
    pub rope_parameters: DsparkRopeParameters,
}

impl DsparkConfig {
    /// Validate the draft config against the target model's geometry.
    ///
    /// `target_num_layers` is the target's decoder layer count; tapped
    /// `target_layer_ids` must reference non-final target layers only (the
    /// final layer's hidden is where the target's own logits come from, so it
    /// is never a tap point).
    pub fn validate(
        &self,
        target_hidden: i64,
        target_vocab: i64,
        target_num_layers: usize,
    ) -> Result<()> {
        if !self.architectures.iter().any(|a| a == DSPARK_ARCHITECTURE) {
            return Err(Error::from_reason(format!(
                "DSpark draft config architectures {:?} must contain {:?}",
                self.architectures, DSPARK_ARCHITECTURE
            )));
        }
        if self.hidden_size != target_hidden {
            return Err(Error::from_reason(format!(
                "DSpark draft hidden_size={} does not match target hidden_size={}",
                self.hidden_size, target_hidden
            )));
        }
        if self.vocab_size != target_vocab {
            return Err(Error::from_reason(format!(
                "DSpark draft vocab_size={} does not match target vocab_size={}",
                self.vocab_size, target_vocab
            )));
        }
        if let Some(n) = self.num_target_layers
            && n != target_num_layers
        {
            return Err(Error::from_reason(format!(
                "DSpark draft num_target_layers={n} does not match the target's {target_num_layers} decoder layers"
            )));
        }
        if self.target_layer_ids.is_empty() {
            return Err(Error::from_reason(
                "DSpark draft target_layer_ids must not be empty",
            ));
        }
        let mut previous: Option<i64> = None;
        for &id in &self.target_layer_ids {
            if let Some(prev) = previous
                && id <= prev
            {
                return Err(Error::from_reason(format!(
                    "DSpark draft target_layer_ids {:?} must be strictly ascending (found {id} after {prev})",
                    self.target_layer_ids
                )));
            }
            // The final target layer (target_num_layers - 1) is not tappable.
            let max_tappable = target_num_layers as i64 - 2;
            if id < 0 || id > max_tappable {
                return Err(Error::from_reason(format!(
                    "DSpark draft target_layer_id {id} is out of range [0, {max_tappable}] for a {target_num_layers}-layer target (the final layer is never tapped)"
                )));
            }
            previous = Some(id);
        }
        if !self.attention_k_eq_v {
            return Err(Error::from_reason(
                "DSpark draft requires attention_k_eq_v=true (the checkpoint has no v_proj weights)",
            ));
        }
        if self.num_hidden_layers != DSPARK_NUM_LAYERS {
            return Err(Error::from_reason(format!(
                "DSpark draft num_hidden_layers={} is unsupported: the v1 checkpoint contract pins {} decoder layers",
                self.num_hidden_layers, DSPARK_NUM_LAYERS
            )));
        }
        if self.num_attention_heads != DSPARK_NUM_ATTENTION_HEADS {
            return Err(Error::from_reason(format!(
                "DSpark draft num_attention_heads={} is unsupported: the v1 checkpoint contract pins {}",
                self.num_attention_heads, DSPARK_NUM_ATTENTION_HEADS
            )));
        }
        if self.num_global_key_value_heads != DSPARK_NUM_KV_HEADS {
            return Err(Error::from_reason(format!(
                "DSpark draft num_global_key_value_heads={} is unsupported: the v1 checkpoint contract pins {}",
                self.num_global_key_value_heads, DSPARK_NUM_KV_HEADS
            )));
        }
        if self.global_head_dim != DSPARK_GLOBAL_HEAD_DIM {
            return Err(Error::from_reason(format!(
                "DSpark draft global_head_dim={} is unsupported: the v1 checkpoint contract pins {}",
                self.global_head_dim, DSPARK_GLOBAL_HEAD_DIM
            )));
        }
        if !self.enable_confidence_head {
            return Err(Error::from_reason(
                "DSpark draft requires enable_confidence_head=true: the v1 checkpoint contract includes the confidence head tensors",
            ));
        }
        let rope = &self.rope_parameters.full_attention;
        if rope.rope_type != "proportional" {
            return Err(Error::from_reason(format!(
                "DSpark draft rope_parameters.full_attention.rope_type must be \"proportional\", got {:?}",
                rope.rope_type
            )));
        }
        if rope.partial_rotary_factor != DSPARK_PARTIAL_ROTARY_FACTOR {
            return Err(Error::from_reason(format!(
                "DSpark draft rope partial_rotary_factor={} is unsupported: the v1 checkpoint contract pins {}",
                rope.partial_rotary_factor, DSPARK_PARTIAL_ROTARY_FACTOR
            )));
        }
        if rope.rope_theta != DSPARK_ROPE_THETA {
            return Err(Error::from_reason(format!(
                "DSpark draft rope_theta={} is unsupported: the v1 checkpoint contract pins {}",
                rope.rope_theta, DSPARK_ROPE_THETA
            )));
        }
        if self.markov_rank <= 0 {
            return Err(Error::from_reason(format!(
                "DSpark draft markov_rank={} is unsupported: the sequential draft sampler requires a markov head (markov_rank > 0)",
                self.markov_rank
            )));
        }
        if let Some(ref head_type) = self.markov_head_type
            && head_type != "vanilla"
        {
            return Err(Error::from_reason(format!(
                "DSpark draft markov_head_type {head_type:?} is unsupported (only \"vanilla\")"
            )));
        }
        if self.block_size != DSPARK_BLOCK_SIZE {
            return Err(Error::from_reason(format!(
                "DSpark draft block_size={} is unsupported: the v1 checkpoint contract pins {} \
                 (block_size becomes the default mtp_depth and sizes every verify forward)",
                self.block_size, DSPARK_BLOCK_SIZE
            )));
        }
        if self.mask_token_id < 0 || (self.mask_token_id as i64) >= self.vocab_size {
            return Err(Error::from_reason(format!(
                "DSpark draft mask_token_id={} is out of range for vocab_size={}",
                self.mask_token_id, self.vocab_size
            )));
        }
        if let Some(cap) = self.final_logit_softcapping
            && cap <= 0.0
        {
            return Err(Error::from_reason(format!(
                "DSpark draft final_logit_softcapping={cap} must be positive when provided"
            )));
        }
        Ok(())
    }
}

// ============================================
// Target-side hidden tap
// ============================================

/// Capture request threaded through the TARGET model's forward passes.
///
/// `layer_ids` lists the decoder layers whose residual-stream hidden state
/// the target must capture, and must be strictly ascending (the order the
/// layer loop pushes captures — matches the `target_layer_ids` contract in
/// [`DsparkConfig::validate`]). For each forward call the target pushes the
/// FULL `[B, T, hidden]` hidden of layer `i` taken immediately after the
/// layer's residual add, PRE final-norm (the HF `hidden_states[i + 1]`
/// convention) — one entry per `layer_ids` entry, in order. Chunked prefill
/// therefore appends `layer_ids.len()` entries per chunk; callers slice what
/// they need.
pub struct DsparkTap<'a> {
    pub layer_ids: &'a [usize],
    pub captured: Vec<MxArray>,
}

impl<'a> DsparkTap<'a> {
    pub fn new(layer_ids: &'a [usize]) -> Self {
        Self {
            layer_ids,
            captured: Vec::new(),
        }
    }
}

// ============================================
// Confidence truncation
// ============================================

/// Keep the longest prefix of `probs` where every keep-probability is at or
/// above `threshold`; cut at the first position below it. A non-positive
/// threshold disables truncation (keep all).
pub fn truncate_by_confidence(probs: &[f32], threshold: f32) -> usize {
    if threshold <= 0.0 {
        return probs.len();
    }
    probs
        .iter()
        .position(|&p| p < threshold)
        .unwrap_or(probs.len())
}

// ============================================
// Attention
// ============================================

/// RMS-normalize without a learned scale (`mx.fast.rms_norm` with a NULL
/// weight), matching the reference `Gemma4RMSNorm(..., with_scale=False)`.
fn scale_free_rms_norm(x: &MxArray, eps: f32) -> Result<MxArray> {
    let handle = unsafe { sys::mlx_fast_rms_norm(x.handle.0, std::ptr::null_mut(), eps) };
    MxArray::from_handle(handle, "dspark_v_norm")
}

/// Draft cross+self attention (`Gemma4DSparkAttention`).
///
/// Geometrically the target's GLOBAL-layer attention: MQA with one shared KV
/// head, `global_head_dim`-wide heads, learned Q/K RMSNorm + scale-free V
/// RMSNorm, proportional RoPE on Q/K only, SDPA scale 1.0. K doubles as V
/// (`attention_k_eq_v`), so there is no v_proj. Queries come from the draft
/// block; keys/values are the projected fused context (from the ctx cache)
/// concatenated with the block's own K/V, attended NON-causally.
struct DsparkAttention {
    q_proj: LinearProj,
    k_proj: LinearProj,
    o_proj: LinearProj,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    v_norm_eps: f32,
    rope: Gemma4ProportionalRoPE,
    num_heads: i64,
    num_kv_heads: i64,
    head_dim: i64,
}

impl DsparkAttention {
    fn new(config: &DsparkConfig) -> Result<Self> {
        let hidden = config.hidden_size;
        let num_heads = config.num_attention_heads;
        let num_kv_heads = config.num_global_key_value_heads;
        let head_dim = config.global_head_dim;

        let q_proj = LinearProj::Standard(Linear::new(
            hidden as u32,
            (num_heads * head_dim) as u32,
            Some(false),
        )?);
        let k_proj = LinearProj::Standard(Linear::new(
            hidden as u32,
            (num_kv_heads * head_dim) as u32,
            Some(false),
        )?);
        let o_proj = LinearProj::Standard(Linear::new(
            (num_heads * head_dim) as u32,
            hidden as u32,
            Some(false),
        )?);
        let q_norm = RMSNorm::new(head_dim as u32, Some(config.rms_norm_eps))?;
        let k_norm = RMSNorm::new(head_dim as u32, Some(config.rms_norm_eps))?;
        let rope_cfg = &config.rope_parameters.full_attention;
        let rope = Gemma4ProportionalRoPE::new(
            head_dim as i32,
            rope_cfg.partial_rotary_factor,
            rope_cfg.rope_theta,
        )?;

        Ok(Self {
            q_proj,
            k_proj,
            o_proj,
            q_norm,
            k_norm,
            v_norm_eps: config.rms_norm_eps as f32,
            rope,
            num_heads,
            num_kv_heads,
            head_dim,
        })
    }

    /// Project hidden states `[B, S, hidden]` into attention K/V
    /// `[B, H_kv, S, head_dim]`. K is RMS-normed and roped at absolute
    /// positions `base_pos..base_pos+S`; V is the SAME k_proj output with a
    /// scale-free RMSNorm and NO RoPE. Used both for the block's own K/V and
    /// for the fused-context rows persisted in [`DsparkContextCache`].
    fn project_kv(&self, x: &MxArray, base_pos: i32) -> Result<(MxArray, MxArray)> {
        let batch = x.shape_at(0)?;
        let seq_len = x.shape_at(1)?;
        let k_raw =
            self.k_proj
                .forward(x)?
                .reshape(&[batch, seq_len, self.num_kv_heads, self.head_dim])?;
        let keys = self
            .k_norm
            .forward(&k_raw)?
            .transpose(Some(&[0, 2, 1, 3]))?;
        let keys = self.rope.forward(&keys, base_pos)?;
        let values =
            scale_free_rms_norm(&k_raw, self.v_norm_eps)?.transpose(Some(&[0, 2, 1, 3]))?;
        Ok((keys, values))
    }

    /// Attend the (pre-normed) draft block `x` over context K/V ++ block K/V.
    ///
    /// `ctx_kv` is the layer's cached context K/V in `[B, H_kv, S_ctx, D]`
    /// (already normed + roped). `start_pos` is the absolute position of the
    /// block's first token (the anchor position). The mask is None over the
    /// whole ctx+block span — draft attention is non-causal.
    fn forward(
        &self,
        x: &MxArray,
        ctx_kv: Option<&(MxArray, MxArray)>,
        start_pos: i32,
    ) -> Result<MxArray> {
        let batch = x.shape_at(0)?;
        let seq_len = x.shape_at(1)?;

        let queries =
            self.q_proj
                .forward(x)?
                .reshape(&[batch, seq_len, self.num_heads, self.head_dim])?;
        let queries = self
            .q_norm
            .forward(&queries)?
            .transpose(Some(&[0, 2, 1, 3]))?;
        let queries = self.rope.forward(&queries, start_pos)?;

        let (block_keys, block_values) = self.project_kv(x, start_pos)?;
        let (keys, values) = match ctx_kv {
            Some((ctx_keys, ctx_values)) => (
                MxArray::concatenate(ctx_keys, &block_keys, 2)?,
                MxArray::concatenate(ctx_values, &block_values, 2)?,
            ),
            None => (block_keys, block_values),
        };

        let output = scaled_dot_product_attention(&queries, &keys, &values, 1.0, None)?;
        let output = output.transpose(Some(&[0, 2, 1, 3]))?.reshape(&[
            batch,
            seq_len,
            self.num_heads * self.head_dim,
        ])?;
        self.o_proj.forward(&output)
    }
}

// ============================================
// Decoder layer
// ============================================

/// Draft decoder layer (`Gemma4DSparkDecoderLayer`): Gemma sandwich norms
/// around attention and MLP, then a per-layer `[1]` output scalar.
struct DsparkDecoderLayer {
    self_attn: DsparkAttention,
    mlp: GemmaMLP,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
    pre_feedforward_layernorm: RMSNorm,
    post_feedforward_layernorm: RMSNorm,
    layer_scalar: MxArray,
}

impl DsparkDecoderLayer {
    fn new(config: &DsparkConfig) -> Result<Self> {
        let hidden = config.hidden_size as u32;
        let eps = Some(config.rms_norm_eps);
        Ok(Self {
            self_attn: DsparkAttention::new(config)?,
            mlp: GemmaMLP::new(hidden, config.intermediate_size as u32)?,
            input_layernorm: RMSNorm::new(hidden, eps)?,
            post_attention_layernorm: RMSNorm::new(hidden, eps)?,
            pre_feedforward_layernorm: RMSNorm::new(hidden, eps)?,
            post_feedforward_layernorm: RMSNorm::new(hidden, eps)?,
            layer_scalar: MxArray::ones(&[1], None)?,
        })
    }

    fn forward(
        &self,
        x: &MxArray,
        ctx_kv: Option<&(MxArray, MxArray)>,
        start_pos: i32,
    ) -> Result<MxArray> {
        let residual = x;
        let hidden = self.input_layernorm.forward(x)?;
        let hidden = self.self_attn.forward(&hidden, ctx_kv, start_pos)?;
        let hidden = self.post_attention_layernorm.forward(&hidden)?;
        let hidden = residual.add(&hidden)?;

        let residual = &hidden;
        let ff = self.pre_feedforward_layernorm.forward(&hidden)?;
        let ff = self.mlp.forward(&ff)?;
        let ff = self.post_feedforward_layernorm.forward(&ff)?;
        let out = residual.add(&ff)?;
        out.mul(&self.layer_scalar)
    }
}

// ============================================
// Context cache
// ============================================

/// Per-layer cache of the draft's projected context K/V.
///
/// Each layer holds the fused target hidden states (`fuse_context` output)
/// projected through that layer's `k_proj` and split into roped K / un-roped V
/// (see [`DsparkAttention::project_kv`]). The draft block's own K/V are
/// computed inside `forward_block` per call and NEVER persisted here — the
/// equivalent of the reference's append-then-crop.
pub struct DsparkContextCache {
    caches: Vec<KVCache>,
}

impl DsparkContextCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            caches: (0..num_layers).map(|_| KVCache::new()).collect(),
        }
    }

    /// Project `h_ctx` (`[B, S, hidden]` fused context rows, first row at
    /// absolute position `base_pos`) through every layer's attention and
    /// append the resulting K/V to the per-layer caches.
    pub fn append(
        &mut self,
        model: &DsparkDraftModel,
        h_ctx: &MxArray,
        base_pos: i32,
    ) -> Result<()> {
        if self.caches.len() != model.layers.len() {
            return Err(Error::from_reason(format!(
                "DSpark context cache has {} layers but the draft model has {}",
                self.caches.len(),
                model.layers.len()
            )));
        }
        for (layer, cache) in model.layers.iter().zip(self.caches.iter_mut()) {
            let (keys, values) = layer.self_attn.project_kv(h_ctx, base_pos)?;
            cache.update_and_fetch(&keys, &values)?;
        }
        Ok(())
    }

    /// Materialize the live context K/V arrays. Production decode normally
    /// leaves these lazy so the next proposal can fuse work naturally; the
    /// DSpark break-even calibration calls this at its two measurement
    /// boundaries so each speculative timer owns its own context-append cost.
    pub fn eval(&self) -> Result<()> {
        let mut arrays: Vec<&MxArray> = Vec::with_capacity(self.caches.len() * 2);
        self.collect_arrays(&mut arrays);
        if arrays.is_empty() {
            Ok(())
        } else {
            MxArray::eval_arrays(&arrays)
        }
    }

    pub fn collect_arrays<'a>(&'a self, arrays: &mut Vec<&'a MxArray>) {
        for cache in &self.caches {
            if let Some(keys) = cache.keys_ref() {
                arrays.push(keys);
            }
            if let Some(values) = cache.values_ref() {
                arrays.push(values);
            }
        }
    }

    /// Number of cached context positions for structural tests.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn len(&self) -> i32 {
        self.caches.first().map_or(0, |c| c.get_offset())
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn reset(&mut self) {
        for cache in &mut self.caches {
            cache.reset();
        }
    }

    /// Keep only the first `new_len` context positions (passthrough to each
    /// layer's `KVCache::trim`).
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn trim(&mut self, new_len: i32) {
        for cache in &mut self.caches {
            cache.trim(new_len);
        }
    }

    /// The cached context K/V for one layer, sliced to the live length.
    /// `None` when the cache is empty.
    pub fn layer_kv(&self, layer_idx: usize) -> Result<Option<(MxArray, MxArray)>> {
        let cache = self.caches.get(layer_idx).ok_or_else(|| {
            Error::from_reason(format!(
                "DSpark context cache layer index {layer_idx} out of bounds ({} layers)",
                self.caches.len()
            ))
        })?;
        let offset = cache.get_offset();
        if offset == 0 {
            return Ok(None);
        }
        let (Some(keys), Some(values)) = (cache.keys_ref(), cache.values_ref()) else {
            return Ok(None);
        };
        Ok(Some((
            keys.slice_axis(2, 0, offset as i64)?,
            values.slice_axis(2, 0, offset as i64)?,
        )))
    }
}

// ============================================
// Draft model
// ============================================

/// The DSpark draft model: own scaled embedding table, context-fusion
/// projection, 5-layer cross-attending backbone, untied lm_head with logit
/// softcap, vanilla markov bias head, and optional confidence head.
pub struct DsparkDraftModel {
    pub config: DsparkConfig,
    embed_tokens: Embedding,
    fc: LinearProj,
    hidden_norm: RMSNorm,
    layers: Vec<DsparkDecoderLayer>,
    norm: RMSNorm,
    lm_head: LinearProj,
    /// `[vocab, markov_rank]` — embedding: one row per token.
    pub markov_w1: MxArray,
    /// `[vocab, markov_rank]` — `Linear(markov_rank -> vocab)` weight.
    pub markov_w2: MxArray,
    /// `Linear(hidden + markov_rank -> 1)` with bias; `None` when
    /// `enable_confidence_head` is false.
    pub confidence_proj: Option<Linear>,
    /// Total checkpoint tensor bytes, summed by `load_draft_model` BEFORE
    /// `apply_weights` drains the tensor map. Model-owned resident weights
    /// — the gemma4 loader folds this into the deterministic weight-byte
    /// total it registers with the cache-limit coordinator. `0` for a
    /// placeholder-weight model built via `new` alone (tests).
    weight_bytes: u64,
}

impl DsparkDraftModel {
    /// Build the module tree for `config` with placeholder weights.
    /// Callers must apply checkpoint weights before running a forward pass.
    pub fn new(config: DsparkConfig) -> Result<Self> {
        let hidden = config.hidden_size;
        let vocab = config.vocab_size;
        let embed_tokens = Embedding::new(vocab as u32, hidden as u32)?;
        let fc = LinearProj::Standard(Linear::new(
            (config.target_layer_ids.len() as i64 * hidden) as u32,
            hidden as u32,
            Some(false),
        )?);
        let hidden_norm = RMSNorm::new(hidden as u32, Some(config.rms_norm_eps))?;
        let layers = (0..config.num_hidden_layers)
            .map(|_| DsparkDecoderLayer::new(&config))
            .collect::<Result<Vec<_>>>()?;
        let norm = RMSNorm::new(hidden as u32, Some(config.rms_norm_eps))?;
        let lm_head = LinearProj::Standard(Linear::new(hidden as u32, vocab as u32, Some(false))?);
        let markov_w1 = MxArray::zeros(&[vocab, config.markov_rank], None)?;
        let markov_w2 = MxArray::zeros(&[vocab, config.markov_rank], None)?;
        let confidence_proj = if config.enable_confidence_head {
            Some(Linear::new(
                (hidden + config.markov_rank) as u32,
                1,
                Some(true),
            )?)
        } else {
            None
        };
        Ok(Self {
            config,
            embed_tokens,
            fc,
            hidden_norm,
            layers,
            norm,
            lm_head,
            markov_w1,
            markov_w2,
            confidence_proj,
            weight_bytes: 0,
        })
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Checkpoint tensor bytes (see the field doc) for cache-limit
    /// accounting.
    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    /// Every checkpoint-backed tensor the draft owns, as cheap array-handle
    /// clones — 74 on the v1 contract (9 top-level + 13 per layer). The
    /// gemma4 loader feeds these to `materialize_weights` right after the
    /// draft loads, mirroring the target's own materialization pass: left
    /// lazy, the whole checkpoint would page-fault from cold mmap during
    /// the FIRST speculative forward (the qwen3.5 cold-mmap load-watchdog
    /// failure class). The handles are exactly the applied checkpoint
    /// arrays (`apply_weights` installs them verbatim — bf16-only, no
    /// casts), so their byte total equals [`Self::weight_bytes`]; the
    /// coverage test pins both the count and that byte equality.
    pub fn collect_weight_arrays(&self) -> Vec<MxArray> {
        fn push_proj(out: &mut Vec<MxArray>, proj: &LinearProj) {
            match proj {
                LinearProj::Standard(l) => {
                    out.push(l.get_weight());
                    if let Some(b) = l.get_bias() {
                        out.push(b);
                    }
                }
                // Unreachable today (apply_weights is bf16-only, so every
                // draft projection is Standard); collecting nothing here
                // means a future quantized draft FAILS the byte-coverage
                // test loudly instead of silently under-materializing.
                LinearProj::Quantized(_) | LinearProj::SplashTiled64Q8(_) => {}
            }
        }
        let mut out = Vec::with_capacity(9 + 13 * self.layers.len());
        out.push(self.embed_tokens.get_weight());
        push_proj(&mut out, &self.fc);
        out.push(self.hidden_norm.get_weight());
        for layer in &self.layers {
            out.push(layer.input_layernorm.get_weight());
            out.push(layer.post_attention_layernorm.get_weight());
            out.push(layer.pre_feedforward_layernorm.get_weight());
            out.push(layer.post_feedforward_layernorm.get_weight());
            out.push(layer.layer_scalar.clone());
            out.push(layer.self_attn.q_norm.get_weight());
            out.push(layer.self_attn.k_norm.get_weight());
            push_proj(&mut out, &layer.self_attn.q_proj);
            push_proj(&mut out, &layer.self_attn.k_proj);
            push_proj(&mut out, &layer.self_attn.o_proj);
            out.push(layer.mlp.gate_proj_weight());
            out.push(layer.mlp.up_proj_weight());
            out.push(layer.mlp.down_proj_weight());
        }
        out.push(self.norm.get_weight());
        push_proj(&mut out, &self.lm_head);
        out.push(self.markov_w1.clone());
        out.push(self.markov_w2.clone());
        if let Some(conf) = &self.confidence_proj {
            out.push(conf.get_weight());
            if let Some(b) = conf.get_bias() {
                out.push(b);
            }
        }
        out
    }

    /// Fuse the tapped target-layer hidden states into the draft's context
    /// stream: `H_ctx = hidden_norm(fc(concat_featuredim(tapped)))`.
    ///
    /// `tapped` must hold one `[B, S, hidden]` array per configured
    /// `target_layer_ids` entry, in `target_layer_ids` order.
    pub fn fuse_context(&self, tapped: &[MxArray]) -> Result<MxArray> {
        let expected = self.config.target_layer_ids.len();
        if tapped.len() != expected || tapped.is_empty() {
            return Err(Error::from_reason(format!(
                "DSpark fuse_context expects {} tapped target hiddens (target_layer_ids order), got {}",
                expected,
                tapped.len()
            )));
        }
        let feature_axis = tapped[0].ndim()? as i32 - 1;
        let refs: Vec<&MxArray> = tapped.iter().collect();
        let concat = MxArray::concatenate_many(refs, Some(feature_axis))?;
        let fused = self.fc.forward(&concat)?;
        self.hidden_norm.forward(&fused)
    }

    /// Run the draft backbone over one block of token ids.
    ///
    /// `block_ids` is `[1, T]` (anchor token + mask tokens), `start_pos` the
    /// absolute position of the block's first token (the anchor position),
    /// `ctx` the persisted context K/V (positions before the anchor). Returns
    /// the post-final-norm hidden `[1, T, hidden]` and the softcapped logits
    /// `[1, T, vocab]`.
    pub fn forward_block(
        &self,
        block_ids: &MxArray,
        start_pos: i32,
        ctx: &DsparkContextCache,
    ) -> Result<(MxArray, MxArray)> {
        if ctx.caches.len() != self.layers.len() {
            return Err(Error::from_reason(format!(
                "DSpark forward_block: context cache has {} layers but the draft model has {}",
                ctx.caches.len(),
                self.layers.len()
            )));
        }
        let embedded = self.embed_tokens.forward(block_ids)?;
        let mut hidden = embedded.mul_scalar((self.config.hidden_size as f64).sqrt())?;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let ctx_kv = ctx.layer_kv(layer_idx)?;
            hidden = layer.forward(&hidden, ctx_kv.as_ref(), start_pos)?;
        }
        let hidden = self.norm.forward(&hidden)?;
        let logits = self.compute_logits(&hidden)?;
        Ok((hidden, logits))
    }

    /// lm_head + logit softcap (`tanh(x / cap) * cap`) ONLY — no re-norm.
    /// The input must already be post-final-norm hidden states.
    pub fn compute_logits(&self, hidden: &MxArray) -> Result<MxArray> {
        let logits = self.lm_head.forward(hidden)?;
        match self.config.final_logit_softcapping {
            Some(cap) => {
                let cap_arr = MxArray::scalar_float_like(cap, &logits)?;
                let handle = unsafe { sys::mlx_logit_softcap(logits.handle.0, cap_arr.handle.0) };
                MxArray::from_handle(handle, "dspark_logit_softcap")
            }
            None => Ok(logits),
        }
    }

    /// Sample `len` draft tokens sequentially from softcapped block logits.
    ///
    /// Position k's logits are `base_logits[:, k] + markov_correction(prev)`
    /// where `prev` starts at `anchor` and chains through the sampled tokens
    /// (the markov bias is added AFTER the softcap; there is no second
    /// softcap). Greedy iff [`sampling::is_greedy_temperature`] — the SAME
    /// predicate the engine's accept loop uses, so draft sampling mode and
    /// accept mode can never disagree: argmax, empty distribution list.
    /// Otherwise each token is drawn (via `rng`) from the EXACT filtered
    /// distribution `sampling::sampling_distribution` builds for `cfg`, and
    /// the per-position f32 `[vocab]` distribution rows are returned for
    /// later rejection sampling.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn sample_block_sequential<R: Rng + ?Sized>(
        &self,
        base_logits: &MxArray,
        anchor: i32,
        len: usize,
        cfg: &SamplingConfig,
        rng: &mut R,
    ) -> Result<(Vec<i32>, Vec<MxArray>)> {
        let proposal = self.sample_block_proposal(base_logits, None, anchor, len, cfg, rng)?;
        Ok((proposal.draft_ids, proposal.draft_dists))
    }

    pub fn sample_block_proposal<R: Rng + ?Sized>(
        &self,
        base_logits: &MxArray,
        confidence_hidden: Option<&MxArray>,
        anchor: i32,
        len: usize,
        cfg: &SamplingConfig,
        rng: &mut R,
    ) -> Result<crate::engine::backend::DsparkProposal> {
        let vocab = self.config.vocab_size;
        if base_logits.ndim()? != 3 || base_logits.shape_at(0)? != 1 {
            return Err(Error::from_reason(
                "DSpark sample_block_sequential expects base_logits shaped [1, block, vocab]",
            ));
        }
        let positions = base_logits.shape_at(1)? as usize;
        if len > positions {
            return Err(Error::from_reason(format!(
                "DSpark sample_block_sequential: len={len} exceeds base_logits block size {positions}"
            )));
        }
        if anchor < 0 || (anchor as i64) >= vocab {
            return Err(Error::from_reason(format!(
                "DSpark sample_block_sequential: anchor token {anchor} out of vocab range [0, {vocab})"
            )));
        }
        let temperature = cfg.temperature.unwrap_or(1.0);
        let greedy = sampling::is_greedy_temperature(temperature);

        let mut tokens = Vec::with_capacity(len);
        let mut dists = Vec::new();
        let mut prev_embeddings = Vec::new();
        let mut prev = MxArray::from_int32(&[anchor], &[1])?;
        for k in 0..len {
            let base_k = base_logits
                .slice_axis(1, k as i64, k as i64 + 1)?
                .reshape(&[vocab])?;
            let prev_row = self
                .markov_w1
                .take(&prev, 0)?
                .reshape(&[self.markov_w1.shape_at(1)?, 1])?;
            if confidence_hidden.is_some() {
                prev_embeddings.push(prev_row.reshape(&[1, self.markov_w1.shape_at(1)?])?);
            }
            let correction = self.markov_w2.matmul(&prev_row)?.reshape(&[vocab])?;
            let step_logits = base_k.add(&correction)?;
            let token = if greedy {
                step_logits.argmax(0, Some(false))?.astype(DType::Int32)?
            } else {
                let dist = sampling::sampling_distribution(&step_logits, Some(*cfg))?
                    .astype(DType::Float32)?;
                let token = sampling::sample_dense_distribution_array(&dist, rng)?;
                dists.push(dist);
                token
            };
            // Keep the Markov chain on device. Clamp only the next embedding
            // index; materialization rejects any invalid (-1) proposal token.
            prev = token.clip(Some(0.0), None)?.reshape(&[1])?;
            tokens.push(token);
        }
        let confidence = confidence_hidden
            .map(|hidden| {
                let refs = prev_embeddings.iter().collect::<Vec<_>>();
                let embeddings = MxArray::concatenate_many(refs, Some(0))?
                    .reshape(&[1, len as i64, self.markov_w1.shape_at(1)?])?
                    .astype(hidden.dtype()?)?;
                self.confidence_probs_with_embeddings(hidden, &embeddings)
            })
            .transpose()?;
        let roots = tokens.iter().chain(confidence.iter()).collect::<Vec<_>>();
        MxArray::eval_arrays_with_context(&roots, "dspark_proposal_and_confidence")?;
        Ok(crate::engine::backend::DsparkProposal {
            draft_ids: sampling::materialize_draft_tokens(&tokens)?,
            device_draft_ids: None,
            device_draft_sparse: None,
            draft_dists: dists,
            draft_sparse_dists: Vec::new(),
            keep_probabilities: confidence
                .map(|probs| probs.to_float32().map(|p| p.to_vec()))
                .transpose()?,
        })
    }

    /// Per-position keep probabilities from the confidence head:
    /// `sigmoid(proj · concat[block_hidden_k, markov_w1[prev_k]] + bias)`.
    ///
    /// `block_hidden` is the POST-final-norm `[1, T, hidden]` from
    /// `forward_block` (the reference feeds `_forward_backbone`'s output,
    /// which is already `norm(...)`-ed). `prev_tokens` is
    /// `[anchor, tok_0, .., tok_{T-2}]`.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn confidence_keep_probs(
        &self,
        block_hidden: &MxArray,
        prev_tokens: &[i32],
    ) -> Result<Vec<f32>> {
        let seq_len = block_hidden.shape_at(1)?;
        if block_hidden.ndim()? != 3 || block_hidden.shape_at(0)? != 1 {
            return Err(Error::from_reason(
                "DSpark confidence_keep_probs expects block_hidden shaped [1, T, hidden]",
            ));
        }
        if prev_tokens.len() != seq_len as usize {
            return Err(Error::from_reason(format!(
                "DSpark confidence_keep_probs: {} prev tokens for a block of {} positions",
                prev_tokens.len(),
                seq_len
            )));
        }
        let vocab = self.config.vocab_size;
        for &token in prev_tokens {
            if token < 0 || (token as i64) >= vocab {
                return Err(Error::from_reason(format!(
                    "DSpark confidence_keep_probs: prev token {token} out of vocab range [0, {vocab})"
                )));
            }
        }
        let idx = MxArray::from_int32(prev_tokens, &[1, seq_len])?;
        let prev_emb = self
            .markov_w1
            .take(&idx, 0)?
            .astype(block_hidden.dtype()?)?;
        Ok(self
            .confidence_probs_with_embeddings(block_hidden, &prev_emb)?
            .to_float32()?
            .to_vec())
    }

    fn confidence_probs_with_embeddings(
        &self,
        block_hidden: &MxArray,
        prev_emb: &MxArray,
    ) -> Result<MxArray> {
        let proj = self.confidence_proj.as_ref().ok_or_else(|| {
            Error::from_reason("DSpark confidence head is disabled for this checkpoint")
        })?;
        let features = MxArray::concatenate(block_hidden, prev_emb, 2)?;
        let logits = proj.forward(&features)?;
        let probs = {
            let handle = unsafe { sys::mlx_array_sigmoid(logits.handle.0) };
            MxArray::from_handle(handle, "dspark_confidence_sigmoid")?
        };
        probs.astype(DType::Float32)
    }

    /// Apply checkpoint tensors, consuming entries from `tensors`.
    ///
    /// Errors listing every missing expected key and every unexpected
    /// leftover key, so a truncated or wrong-family checkpoint can never load
    /// with default-initialized weights.
    pub fn apply_weights(&mut self, tensors: &mut HashMap<String, MxArray>) -> Result<()> {
        let hidden = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        let rank = self.config.markov_rank;
        let head_dim = self.config.global_head_dim;
        let mut missing: Vec<String> = Vec::new();

        if let Some(w) = take_tensor(tensors, "embed_tokens.weight", &mut missing)? {
            self.embed_tokens.load_weight(&w)?;
        }
        if let Some(w) = take_tensor(tensors, "lm_head.weight", &mut missing)? {
            self.lm_head.set_weight(&w, "lm_head")?;
        }
        if let Some(w) = take_tensor(tensors, "norm.weight", &mut missing)? {
            apply_norm_weight(&mut self.norm, &w, hidden, "norm")?;
        }
        if let Some(w) = take_tensor(tensors, "fc.weight", &mut missing)? {
            self.fc.set_weight(&w, "fc")?;
        }
        if let Some(w) = take_tensor(tensors, "hidden_norm.weight", &mut missing)? {
            apply_norm_weight(&mut self.hidden_norm, &w, hidden, "hidden_norm")?;
        }
        if let Some(w) = take_tensor(tensors, "markov_head.markov_w1.weight", &mut missing)? {
            check_2d_shape(&w, vocab, rank, "markov_head.markov_w1.weight")?;
            self.markov_w1 = w;
        }
        if let Some(w) = take_tensor(tensors, "markov_head.markov_w2.weight", &mut missing)? {
            check_2d_shape(&w, vocab, rank, "markov_head.markov_w2.weight")?;
            self.markov_w2 = w;
        }
        if let Some(proj) = self.confidence_proj.as_mut() {
            if let Some(w) = take_tensor(tensors, "confidence_head.proj.weight", &mut missing)? {
                check_2d_shape(&w, 1, hidden + rank, "confidence_head.proj.weight")?;
                proj.set_weight(&w)?;
            }
            if let Some(b) = take_tensor(tensors, "confidence_head.proj.bias", &mut missing)? {
                if b.ndim()? != 1 || b.shape_at(0)? != 1 {
                    return Err(Error::from_reason(format!(
                        "DSpark confidence_head.proj.bias must be [1], got {:?}",
                        b.shape()?.as_ref()
                    )));
                }
                proj.set_bias(Some(&b))?;
            }
        }

        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            let prefix = format!("layers.{layer_idx}");
            for (suffix, norm, dims) in [
                ("input_layernorm", &mut layer.input_layernorm, hidden),
                (
                    "post_attention_layernorm",
                    &mut layer.post_attention_layernorm,
                    hidden,
                ),
                (
                    "pre_feedforward_layernorm",
                    &mut layer.pre_feedforward_layernorm,
                    hidden,
                ),
                (
                    "post_feedforward_layernorm",
                    &mut layer.post_feedforward_layernorm,
                    hidden,
                ),
                ("self_attn.q_norm", &mut layer.self_attn.q_norm, head_dim),
                ("self_attn.k_norm", &mut layer.self_attn.k_norm, head_dim),
            ] {
                let key = format!("{prefix}.{suffix}.weight");
                if let Some(w) = take_tensor(tensors, &key, &mut missing)? {
                    apply_norm_weight(norm, &w, dims, &key)?;
                }
            }
            let scalar_key = format!("{prefix}.layer_scalar");
            if let Some(w) = take_tensor(tensors, &scalar_key, &mut missing)? {
                if w.ndim()? != 1 || w.shape_at(0)? != 1 {
                    return Err(Error::from_reason(format!(
                        "DSpark {scalar_key} must be [1], got {:?}",
                        w.shape()?.as_ref()
                    )));
                }
                layer.layer_scalar = w;
            }
            if let Some(w) = take_tensor(
                tensors,
                &format!("{prefix}.self_attn.q_proj.weight"),
                &mut missing,
            )? {
                layer.self_attn.q_proj.set_weight(&w, "q_proj")?;
            }
            if let Some(w) = take_tensor(
                tensors,
                &format!("{prefix}.self_attn.k_proj.weight"),
                &mut missing,
            )? {
                layer.self_attn.k_proj.set_weight(&w, "k_proj")?;
            }
            if let Some(w) = take_tensor(
                tensors,
                &format!("{prefix}.self_attn.o_proj.weight"),
                &mut missing,
            )? {
                layer.self_attn.o_proj.set_weight(&w, "o_proj")?;
            }
            if let Some(w) = take_tensor(
                tensors,
                &format!("{prefix}.mlp.gate_proj.weight"),
                &mut missing,
            )? {
                layer.mlp.set_gate_proj_weight(&w)?;
            }
            if let Some(w) = take_tensor(
                tensors,
                &format!("{prefix}.mlp.up_proj.weight"),
                &mut missing,
            )? {
                layer.mlp.set_up_proj_weight(&w)?;
            }
            if let Some(w) = take_tensor(
                tensors,
                &format!("{prefix}.mlp.down_proj.weight"),
                &mut missing,
            )? {
                layer.mlp.set_down_proj_weight(&w)?;
            }
        }

        if !missing.is_empty() || !tensors.is_empty() {
            missing.sort();
            let mut leftover: Vec<String> = tensors.keys().cloned().collect();
            leftover.sort();
            return Err(Error::from_reason(format!(
                "DSpark draft checkpoint key mismatch: {} missing expected tensor(s) {:?}; {} unexpected leftover tensor(s) {:?}",
                missing.len(),
                missing,
                leftover.len(),
                leftover
            )));
        }
        Ok(())
    }
}

/// Remove `key` from `tensors`, recording it in `missing` when absent.
/// Shared by the DSpark and assistant draft loaders.
///
/// A present tensor must be bf16 — the draft checkpoint contract is
/// bf16-only, and an exact-key f32/f16 file would otherwise push the whole
/// forward into an unsupported dtype regime (f32 stays confined to runtime
/// readbacks: sampling distributions and confidence probabilities).
pub(crate) fn take_tensor(
    tensors: &mut HashMap<String, MxArray>,
    key: &str,
    missing: &mut Vec<String>,
) -> Result<Option<MxArray>> {
    let Some(tensor) = tensors.remove(key) else {
        missing.push(key.to_string());
        return Ok(None);
    };
    let dtype = tensor.dtype()?;
    if dtype != DType::BFloat16 {
        return Err(Error::from_reason(format!(
            "Gemma4 draft tensor {key} must be bf16, got {dtype:?} (only bf16 checkpoints are supported)"
        )));
    }
    Ok(Some(tensor))
}

/// Shape-checked RMSNorm weight install, shared by the DSpark and assistant
/// draft loaders.
pub(crate) fn apply_norm_weight(
    norm: &mut RMSNorm,
    w: &MxArray,
    dims: i64,
    name: &str,
) -> Result<()> {
    if w.ndim()? != 1 || w.shape_at(0)? != dims {
        return Err(Error::from_reason(format!(
            "Gemma4 draft {name} weight must be [{dims}], got {:?}",
            w.shape()?.as_ref()
        )));
    }
    norm.set_weight(w)
}

pub(crate) fn check_2d_shape(w: &MxArray, rows: i64, cols: i64, name: &str) -> Result<()> {
    if w.ndim()? != 2 || w.shape_at(0)? != rows || w.shape_at(1)? != cols {
        return Err(Error::from_reason(format!(
            "DSpark {name} must be [{rows}, {cols}], got {:?}",
            w.shape()?.as_ref()
        )));
    }
    Ok(())
}

// ============================================
// Loader
// ============================================

/// Load a DSpark draft checkpoint (config.json + single model.safetensors)
/// and validate it against the target model's geometry.
pub fn load_draft_model(
    dir: &Path,
    target_hidden: i64,
    target_vocab: i64,
    target_num_layers: usize,
) -> Result<DsparkDraftModel> {
    let config_path = dir.join("config.json");
    let raw = fs::read_to_string(&config_path).map_err(|e| {
        Error::from_reason(format!(
            "Failed to read DSpark draft config {}: {e}",
            config_path.display()
        ))
    })?;
    let config: DsparkConfig = serde_json::from_str(&raw).map_err(|e| {
        Error::from_reason(format!(
            "Failed to parse DSpark draft config {}: {e}",
            config_path.display()
        ))
    })?;
    config.validate(target_hidden, target_vocab, target_num_layers)?;

    let weights_path = dir.join("model.safetensors");
    if !weights_path.is_file() {
        return Err(Error::from_reason(format!(
            "DSpark draft weights not found: {}",
            weights_path.display()
        )));
    }
    let mut tensors = load_safetensors_lazy(&weights_path)?;
    // Sum the checkpoint bytes BEFORE `apply_weights` drains the map.
    // `nbytes` is shape×itemsize metadata — no eval. `apply_weights`
    // rejects leftover keys, so this total is exactly the applied set.
    let weight_bytes: u64 = tensors
        .values()
        .map(|t| t.nbytes() as u64)
        .fold(0u64, |acc, v| acc.saturating_add(v));
    let mut model = DsparkDraftModel::new(config)?;
    model.apply_weights(&mut tensors)?;
    model.weight_bytes = weight_bytes;
    Ok(model)
}
