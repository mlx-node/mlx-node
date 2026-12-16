//! Google assistant draft model for Gemma 4 speculative decoding.
//!
//! Standalone 4-layer draft transformer shipped alongside the official
//! Gemma 4 checkpoints (`google/gemma-4-*-it-assistant`). Unlike the DSpark
//! draft it owns NO K/V projections: every layer runs Q-only attention over
//! the TARGET model's committed KV caches (one shared pair per attention
//! type), and the input embedding comes from the TARGET's embed table — the
//! draft's own `embed_tokens` is used exclusively as the tied lm_head.
//! Inference subset only: config, module tree, single-step forward, and the
//! weight loader. The chained drafting loop and target-side plumbing live in
//! the decode stepper.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use mlx_sys as sys;
use napi::bindgen_prelude::*;
use serde::Deserialize;

use crate::array::MxArray;
use crate::array::attention::scaled_dot_product_attention;
use crate::engine::persistence::load_all_safetensors;
use crate::nn::{Linear, RMSNorm, RoPE};

use crate::models::quantized_linear::LinearProj;

use super::attention::Gemma4ProportionalRoPE;
use super::config::Gemma4Config;
use super::dspark::{apply_norm_weight, take_tensor};
use super::mlp::GemmaMLP;

/// Draft `model_type` values accepted by the loader: the dense/MoE assistant
/// (`26B-A4B`/`31B`) and the unified-multimodal assistant (`12B`).
pub const ASSISTANT_MODEL_TYPES: [&str; 2] = ["gemma4_assistant", "gemma4_unified_assistant"];

/// Tokens drafted per propose/verify cycle when the request leaves
/// `mtpDepth` unset. Unlike DSpark there is no checkpoint-pinned block
/// size — the assistant drafts by chained single-token AR steps — so the
/// default is a quality/latency tradeoff, not a checkpoint contract.
pub const ASSISTANT_DEFAULT_DEPTH: usize = 3;

/// Hard cap on an explicit `mtpDepth` for the assistant draft: each drafted
/// token is one full chained draft forward AND one extra verify row, so an
/// unbounded depth would let a single request inflate every verify block.
pub const ASSISTANT_MAX_DEPTH: usize = 8;

pub const SLIDING_ATTENTION: &str = "sliding_attention";
pub const FULL_ATTENTION: &str = "full_attention";

/// Upper bound on every draft config dimension AND on the projection widths
/// derived from them (`num_attention_heads * head_dim`, `2 *
/// backbone_hidden_size`): 2^24 = 16,777,216 — far above any real checkpoint
/// value (max real: vocab_size 262144, intermediate_size 8192) and low
/// enough that every downstream `as u32`/`as i32` cast and dimension product
/// in module construction is lossless.
const ASSISTANT_MAX_DIM: i64 = 1 << 24;

// ============================================
// Config
// ============================================

/// `text_config.rope_parameters.full_attention` in the draft config.json.
#[derive(Debug, Clone, Deserialize)]
pub struct AssistantFullAttentionRope {
    pub partial_rotary_factor: f64,
    pub rope_theta: f64,
    pub rope_type: String,
}

/// `text_config.rope_parameters.sliding_attention` in the draft config.json.
#[derive(Debug, Clone, Deserialize)]
pub struct AssistantSlidingAttentionRope {
    pub rope_theta: f64,
    pub rope_type: String,
}

/// `text_config.rope_parameters` sub-object: one entry per attention type.
#[derive(Debug, Clone, Deserialize)]
pub struct AssistantRopeParameters {
    pub full_attention: AssistantFullAttentionRope,
    pub sliding_attention: AssistantSlidingAttentionRope,
}

/// `text_config` sub-object of the draft config.json. `hidden_size` is the
/// draft-internal width H; the backbone width B lives on the outer config.
#[derive(Debug, Clone, Deserialize)]
pub struct AssistantTextConfig {
    pub hidden_size: i64,
    pub intermediate_size: i64,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<String>,
    pub num_attention_heads: i64,
    pub num_key_value_heads: i64,
    pub num_global_key_value_heads: i64,
    pub head_dim: i64,
    #[serde(default)]
    pub global_head_dim: Option<i64>,
    pub attention_k_eq_v: bool,
    pub sliding_window: i64,
    pub rms_norm_eps: f64,
    pub vocab_size: i64,
    #[serde(default)]
    pub final_logit_softcapping: Option<f64>,
    pub rope_parameters: AssistantRopeParameters,
}

impl AssistantTextConfig {
    /// Head dimension of the full-attention layers
    /// (`global_head_dim`, falling back to `head_dim` like the target).
    pub fn full_head_dim(&self) -> i64 {
        self.global_head_dim.unwrap_or(self.head_dim)
    }
}

/// Assistant draft model configuration, deserialized from the draft
/// directory's `config.json`. The HF layout is NESTED: pairing fields
/// (`backbone_hidden_size`, `use_ordered_embeddings`) sit at the top level
/// next to a `text_config` sub-object carrying the transformer geometry.
#[derive(Debug, Clone, Deserialize)]
pub struct AssistantConfig {
    pub model_type: String,
    /// Backbone width B — the TARGET model's hidden size. The draft consumes
    /// `[token_embed, h_prev]` pairs in this width and projects back to it.
    pub backbone_hidden_size: i64,
    /// True on the E2B/E4B assistant heads, which replace the dense tied
    /// lm_head with an ordered/centroid masked-embedding head — unsupported.
    #[serde(default)]
    pub use_ordered_embeddings: bool,
    pub text_config: AssistantTextConfig,
}

impl AssistantConfig {
    /// Validate the draft config against the target model's geometry.
    ///
    /// The draft attends over the TARGET's KV caches verbatim, so every K/V
    /// geometry field (head dims, KV head counts, K=V sharing, RoPE, window)
    /// must match the target exactly — the target values are ground truth.
    pub fn validate(&self, target: &Gemma4Config) -> Result<()> {
        if !ASSISTANT_MODEL_TYPES.contains(&self.model_type.as_str()) {
            return Err(Error::from_reason(format!(
                "assistant draft model_type {:?} must be one of {:?}",
                self.model_type, ASSISTANT_MODEL_TYPES
            )));
        }
        if self.use_ordered_embeddings {
            return Err(Error::from_reason(
                "ordered/centroid masked-embedding assistant heads (E2B/E4B) are not yet supported",
            ));
        }
        // Draft-local sanity BEFORE the target-compat arms: every signed
        // dimension below is later cast with `as u32`/`as i32`/`as usize`
        // (or used in modulo math) during module construction. Bounding each
        // field to (0, ASSISTANT_MAX_DIM] — and the projection-width
        // products below to the same bound — guarantees all of those casts
        // and dimension products are lossless, instead of zero/negative or
        // oversized values wrapping into absurd placeholder allocations.
        let text = &self.text_config;
        for (field, value) in [
            ("backbone_hidden_size", self.backbone_hidden_size),
            ("hidden_size", text.hidden_size),
            ("intermediate_size", text.intermediate_size),
            ("num_attention_heads", text.num_attention_heads),
            ("num_key_value_heads", text.num_key_value_heads),
            (
                "num_global_key_value_heads",
                text.num_global_key_value_heads,
            ),
            ("head_dim", text.head_dim),
            ("vocab_size", text.vocab_size),
            ("sliding_window", text.sliding_window),
        ] {
            if value <= 0 {
                return Err(Error::from_reason(format!(
                    "assistant draft {field}={value} must be positive"
                )));
            }
            if value > ASSISTANT_MAX_DIM {
                return Err(Error::from_reason(format!(
                    "assistant draft {field}={value} exceeds sane bound {ASSISTANT_MAX_DIM}"
                )));
            }
        }
        if let Some(global_head_dim) = text.global_head_dim {
            if global_head_dim <= 0 {
                return Err(Error::from_reason(format!(
                    "assistant draft global_head_dim={global_head_dim} must be positive"
                )));
            }
            if global_head_dim > ASSISTANT_MAX_DIM {
                return Err(Error::from_reason(format!(
                    "assistant draft global_head_dim={global_head_dim} exceeds sane bound {ASSISTANT_MAX_DIM}"
                )));
            }
        }
        // The projection widths built from these fields must stay within the
        // bound too: each factor can pass individually while the product
        // still overflows the `as u32` casts at the construction sites.
        for (expr, product) in [
            (
                "num_attention_heads*head_dim",
                text.num_attention_heads.checked_mul(text.head_dim),
            ),
            (
                "num_attention_heads*global_head_dim",
                text.num_attention_heads.checked_mul(text.full_head_dim()),
            ),
            (
                "2*backbone_hidden_size",
                self.backbone_hidden_size.checked_mul(2),
            ),
        ] {
            if product.is_none_or(|p| p > ASSISTANT_MAX_DIM) {
                return Err(Error::from_reason(format!(
                    "assistant draft {expr} overflows/exceeds sane bound {ASSISTANT_MAX_DIM}"
                )));
            }
        }
        if text.num_hidden_layers < 1 {
            return Err(Error::from_reason(format!(
                "assistant draft num_hidden_layers={} must be at least 1",
                text.num_hidden_layers
            )));
        }
        if text.rms_norm_eps <= 0.0 {
            return Err(Error::from_reason(format!(
                "assistant draft rms_norm_eps={} must be positive",
                text.rms_norm_eps
            )));
        }
        if self.backbone_hidden_size != target.hidden_size as i64 {
            return Err(Error::from_reason(format!(
                "assistant draft backbone_hidden_size={} does not match target hidden_size={}",
                self.backbone_hidden_size, target.hidden_size
            )));
        }
        if text.vocab_size != target.vocab_size as i64 {
            return Err(Error::from_reason(format!(
                "assistant draft vocab_size={} does not match target vocab_size={}",
                text.vocab_size, target.vocab_size
            )));
        }
        if text.layer_types.len() != text.num_hidden_layers {
            return Err(Error::from_reason(format!(
                "assistant draft layer_types has {} entries but num_hidden_layers={}",
                text.layer_types.len(),
                text.num_hidden_layers
            )));
        }
        for layer_type in &text.layer_types {
            if layer_type != SLIDING_ATTENTION && layer_type != FULL_ATTENTION {
                return Err(Error::from_reason(format!(
                    "assistant draft has unrecognized layer_types entry {layer_type:?} (expected {SLIDING_ATTENTION:?} or {FULL_ATTENTION:?})"
                )));
            }
        }
        if !text.layer_types.iter().any(|t| t == SLIDING_ATTENTION) {
            return Err(Error::from_reason(
                "assistant draft needs at least one sliding_attention layer (it reads one target KV pair per attention type)",
            ));
        }
        if !text.layer_types.iter().any(|t| t == FULL_ATTENTION) {
            return Err(Error::from_reason(
                "assistant draft needs at least one full_attention layer (it reads one target KV pair per attention type)",
            ));
        }
        if text.head_dim != target.head_dim as i64 {
            return Err(Error::from_reason(format!(
                "assistant draft head_dim={} does not match target head_dim={}",
                text.head_dim, target.head_dim
            )));
        }
        let target_full_head_dim = target.effective_head_dim(true) as i64;
        if text.full_head_dim() != target_full_head_dim {
            return Err(Error::from_reason(format!(
                "assistant draft global_head_dim={} does not match the target's full-attention head_dim={}",
                text.full_head_dim(),
                target_full_head_dim
            )));
        }
        let target_sliding_kv = target.effective_kv_heads(false) as i64;
        if text.num_key_value_heads != target_sliding_kv {
            return Err(Error::from_reason(format!(
                "assistant draft num_key_value_heads={} does not match the target's sliding-attention KV heads={}",
                text.num_key_value_heads, target_sliding_kv
            )));
        }
        let target_full_kv = target.effective_kv_heads(true) as i64;
        if text.num_global_key_value_heads != target_full_kv {
            return Err(Error::from_reason(format!(
                "assistant draft num_global_key_value_heads={} does not match the target's full-attention KV heads={}",
                text.num_global_key_value_heads, target_full_kv
            )));
        }
        if text.attention_k_eq_v != target.attention_k_eq_v {
            return Err(Error::from_reason(format!(
                "assistant draft attention_k_eq_v={} does not match target attention_k_eq_v={}",
                text.attention_k_eq_v, target.attention_k_eq_v
            )));
        }
        for (type_name, kv_heads) in [
            (SLIDING_ATTENTION, text.num_key_value_heads),
            (FULL_ATTENTION, text.num_global_key_value_heads),
        ] {
            if kv_heads <= 0 || text.num_attention_heads % kv_heads != 0 {
                return Err(Error::from_reason(format!(
                    "assistant draft num_attention_heads={} is not divisible by the {type_name} KV head count {kv_heads}",
                    text.num_attention_heads
                )));
            }
        }
        let full_rope = &text.rope_parameters.full_attention;
        if full_rope.rope_type != "proportional" {
            return Err(Error::from_reason(format!(
                "assistant draft rope_parameters.full_attention.rope_type must be \"proportional\", got {:?}",
                full_rope.rope_type
            )));
        }
        if full_rope.rope_theta != target.rope_theta {
            return Err(Error::from_reason(format!(
                "assistant draft full_attention rope_theta={} does not match target rope_theta={}",
                full_rope.rope_theta, target.rope_theta
            )));
        }
        if full_rope.partial_rotary_factor != target.partial_rotary_factor {
            return Err(Error::from_reason(format!(
                "assistant draft partial_rotary_factor={} does not match target partial_rotary_factor={}",
                full_rope.partial_rotary_factor, target.partial_rotary_factor
            )));
        }
        let sliding_rope = &text.rope_parameters.sliding_attention;
        if sliding_rope.rope_type != "default" {
            return Err(Error::from_reason(format!(
                "assistant draft rope_parameters.sliding_attention.rope_type must be \"default\", got {:?}",
                sliding_rope.rope_type
            )));
        }
        if sliding_rope.rope_theta != target.rope_local_base_freq {
            return Err(Error::from_reason(format!(
                "assistant draft sliding_attention rope_theta={} does not match target rope_local_base_freq={}",
                sliding_rope.rope_theta, target.rope_local_base_freq
            )));
        }
        if text.sliding_window != target.sliding_window as i64 {
            return Err(Error::from_reason(format!(
                "assistant draft sliding_window={} does not match target sliding_window={}",
                text.sliding_window, target.sliding_window
            )));
        }
        if let Some(cap) = text.final_logit_softcapping
            && cap <= 0.0
        {
            return Err(Error::from_reason(format!(
                "assistant draft final_logit_softcapping={cap} must be positive when provided"
            )));
        }
        Ok(())
    }
}

// ============================================
// Attention
// ============================================

/// RoPE variant for the draft's Q-only attention: sliding layers rotate the
/// full `head_dim` with the standard kernel; full layers partially rotate
/// `global_head_dim` with the target's proportional kernel.
enum AssistantRope {
    Sliding(RoPE),
    Full(Gemma4ProportionalRoPE),
}

impl AssistantRope {
    fn forward(&self, x: &MxArray, offset: i32) -> Result<MxArray> {
        match self {
            Self::Sliding(rope) => rope.forward(x, Some(offset)),
            Self::Full(rope) => rope.forward(x, offset),
        }
    }
}

/// Draft Q-only attention (`Gemma4AssistantAttention`).
///
/// Geometrically the target's attention for the same layer type, minus every
/// K/V-side module: NO k_proj/v_proj/k_norm/v_norm. Keys and values arrive
/// VERBATIM from the target's committed KV caches (`[1, H_kv, S, Dh]`, K
/// already RoPE'd at absolute positions and V already scale-free-normed by
/// the target's own attention), so the draft must not re-rope or re-norm
/// them. Queries are RoPE'd at the round-constant `q_pos`; SDPA runs with
/// scale 1.0 (Q norm handles scaling; GQA over the shared KV heads is
/// native) and mask None (single-token queries over past-only K/V; sliding
/// K/V stays within the window by cache construction).
pub struct AssistantAttention {
    q_proj: LinearProj,
    o_proj: LinearProj,
    q_norm: RMSNorm,
    rope: AssistantRope,
    num_heads: i64,
    num_kv_heads: i64,
    head_dim: i64,
}

impl AssistantAttention {
    pub fn new(config: &AssistantConfig, is_sliding: bool) -> Result<Self> {
        let text = &config.text_config;
        let hidden = text.hidden_size;
        let num_heads = text.num_attention_heads;
        let (num_kv_heads, head_dim, rope) = if is_sliding {
            let rope = AssistantRope::Sliding(RoPE::new(
                text.head_dim as i32,
                Some(false),
                Some(text.rope_parameters.sliding_attention.rope_theta),
                None,
            ));
            (text.num_key_value_heads, text.head_dim, rope)
        } else {
            let full_rope = &text.rope_parameters.full_attention;
            let head_dim = text.full_head_dim();
            let rope = AssistantRope::Full(Gemma4ProportionalRoPE::new(
                head_dim as i32,
                full_rope.partial_rotary_factor,
                full_rope.rope_theta,
            )?);
            (text.num_global_key_value_heads, head_dim, rope)
        };

        let q_proj = LinearProj::Standard(Linear::new(
            hidden as u32,
            (num_heads * head_dim) as u32,
            Some(false),
        )?);
        let o_proj = LinearProj::Standard(Linear::new(
            (num_heads * head_dim) as u32,
            hidden as u32,
            Some(false),
        )?);
        let q_norm = RMSNorm::new(head_dim as u32, Some(text.rms_norm_eps))?;

        Ok(Self {
            q_proj,
            o_proj,
            q_norm,
            rope,
            num_heads,
            num_kv_heads,
            head_dim,
        })
    }

    /// Attend the (pre-normed) draft hidden `x` over one target K/V pair.
    ///
    /// `q_pos` is the absolute position of the last committed token, held
    /// CONSTANT across every chained step of a drafting round.
    pub fn forward(&self, x: &MxArray, kv: &(MxArray, MxArray), q_pos: i32) -> Result<MxArray> {
        let (keys, values) = kv;
        if keys.shape_at(1)? != self.num_kv_heads || keys.shape_at(3)? != self.head_dim {
            return Err(Error::from_reason(format!(
                "assistant attention expects target K/V shaped [1, {}, S, {}], got {:?} (sliding/full pair swapped?)",
                self.num_kv_heads,
                self.head_dim,
                keys.shape()?.as_ref()
            )));
        }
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
        let queries = self.rope.forward(&queries, q_pos)?;

        let output = scaled_dot_product_attention(&queries, keys, values, 1.0, None)?;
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

/// Draft decoder layer (`Gemma4AssistantDecoderLayer`): Gemma sandwich norms
/// around attention and MLP, then a per-layer `[1]` output scalar — the
/// exact residual shape of the DSpark draft layer, with the type-dispatched
/// Q-only attention in place of the cross+self attention.
struct AssistantDecoderLayer {
    self_attn: AssistantAttention,
    mlp: GemmaMLP,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
    pre_feedforward_layernorm: RMSNorm,
    post_feedforward_layernorm: RMSNorm,
    layer_scalar: MxArray,
    is_sliding: bool,
}

impl AssistantDecoderLayer {
    fn new(config: &AssistantConfig, is_sliding: bool) -> Result<Self> {
        let text = &config.text_config;
        let hidden = text.hidden_size as u32;
        let eps = Some(text.rms_norm_eps);
        Ok(Self {
            self_attn: AssistantAttention::new(config, is_sliding)?,
            mlp: GemmaMLP::new(hidden, text.intermediate_size as u32)?,
            input_layernorm: RMSNorm::new(hidden, eps)?,
            post_attention_layernorm: RMSNorm::new(hidden, eps)?,
            pre_feedforward_layernorm: RMSNorm::new(hidden, eps)?,
            post_feedforward_layernorm: RMSNorm::new(hidden, eps)?,
            layer_scalar: MxArray::ones(&[1], None)?,
            is_sliding,
        })
    }

    pub fn forward(&self, x: &MxArray, kv: &(MxArray, MxArray), q_pos: i32) -> Result<MxArray> {
        let residual = x;
        let hidden = self.input_layernorm.forward(x)?;
        let hidden = self.self_attn.forward(&hidden, kv, q_pos)?;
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
// Draft model
// ============================================

/// The two target K/V pairs one drafting round reads (each `[1, H_kv, S,
/// Dh]`, committed positions only): the last non-KV-shared target layer of
/// each attention type. Every draft layer attends to the pair matching its
/// own type.
pub struct AssistantSharedKv {
    pub sliding: (MxArray, MxArray),
    pub full: (MxArray, MxArray),
}

/// One chained draft step's outputs.
pub struct AssistantStepOutput {
    /// Softcapped draft logits `[1, 1, vocab]`.
    pub logits: MxArray,
    /// The next step's chained backbone hidden `[1, 1, backbone_hidden_size]`.
    pub h_prev_next: MxArray,
}

/// The assistant draft model: backbone-pair input projection, hybrid Q-only
/// decoder layers over the target's shared K/V, final norm, tied lm_head,
/// and backbone output projection.
pub struct AssistantDraftModel {
    pub config: AssistantConfig,
    /// `Linear(2B -> H)` over `concat([token_embed, h_prev])` — token FIRST.
    pub pre_projection: LinearProj,
    /// `Linear(H -> B)` producing the next chained `h_prev`.
    post_projection: LinearProj,
    layers: Vec<AssistantDecoderLayer>,
    norm: RMSNorm,
    /// The checkpoint's `model.embed_tokens.weight` `[V, H]`, used ONLY as
    /// the tied lm_head. The draft never embeds input tokens itself — token
    /// embeddings come from the TARGET's table (already scaled by sqrt(B)).
    pub lm_head: LinearProj,
    /// Total checkpoint tensor bytes, summed by `load_draft_model` BEFORE
    /// `apply_weights` drains the tensor map (see the DSpark field doc for
    /// the cache-limit contract). `0` for a placeholder-weight model.
    weight_bytes: u64,
}

impl AssistantDraftModel {
    /// Build the module tree for `config` with placeholder weights.
    /// Callers must apply checkpoint weights before running a forward pass.
    pub fn new(config: AssistantConfig) -> Result<Self> {
        let text = &config.text_config;
        let hidden = text.hidden_size;
        let backbone = config.backbone_hidden_size;
        let vocab = text.vocab_size;
        let pre_projection = LinearProj::Standard(Linear::new(
            (2 * backbone) as u32,
            hidden as u32,
            Some(false),
        )?);
        let post_projection =
            LinearProj::Standard(Linear::new(hidden as u32, backbone as u32, Some(false))?);
        let layers = text
            .layer_types
            .iter()
            .map(|t| AssistantDecoderLayer::new(&config, t == SLIDING_ATTENTION))
            .collect::<Result<Vec<_>>>()?;
        let norm = RMSNorm::new(hidden as u32, Some(text.rms_norm_eps))?;
        let lm_head = LinearProj::Standard(Linear::new(hidden as u32, vocab as u32, Some(false))?);
        Ok(Self {
            config,
            pre_projection,
            post_projection,
            layers,
            norm,
            lm_head,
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
    /// clones — `4 + 11 * num_layers` on the assistant contract (48 on the
    /// real 4-layer checkpoints). Same materialization contract as
    /// `DsparkDraftModel::collect_weight_arrays`: the handles are exactly
    /// the applied checkpoint arrays, so their byte total equals
    /// [`Self::weight_bytes`]; the coverage test pins count and byte
    /// equality.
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
        let mut out = Vec::with_capacity(4 + 11 * self.layers.len());
        push_proj(&mut out, &self.pre_projection);
        push_proj(&mut out, &self.post_projection);
        push_proj(&mut out, &self.lm_head);
        out.push(self.norm.get_weight());
        for layer in &self.layers {
            out.push(layer.input_layernorm.get_weight());
            out.push(layer.post_attention_layernorm.get_weight());
            out.push(layer.pre_feedforward_layernorm.get_weight());
            out.push(layer.post_feedforward_layernorm.get_weight());
            out.push(layer.layer_scalar.clone());
            out.push(layer.self_attn.q_norm.get_weight());
            push_proj(&mut out, &layer.self_attn.q_proj);
            push_proj(&mut out, &layer.self_attn.o_proj);
            out.push(layer.mlp.gate_proj_weight());
            out.push(layer.mlp.up_proj_weight());
            out.push(layer.mlp.down_proj_weight());
        }
        out
    }

    /// Run ONE chained draft step.
    ///
    /// `token_embed` is the TARGET's embedding of the previous token,
    /// already scaled by `sqrt(backbone_hidden_size)` (the target's own
    /// `forward_body` step 1); `h_prev` is the chained backbone hidden
    /// (round 1: the target's post-final-norm hidden of the anchor slot;
    /// later steps: the previous step's `h_prev_next`). Both `[1, 1, B]`.
    /// `kv` holds the two target K/V pairs and `q_pos` the round-constant
    /// query position.
    pub fn forward_step(
        &self,
        token_embed: &MxArray,
        h_prev: &MxArray,
        kv: &AssistantSharedKv,
        q_pos: i32,
    ) -> Result<AssistantStepOutput> {
        let backbone = self.config.backbone_hidden_size;
        for (name, arr) in [("token_embed", token_embed), ("h_prev", h_prev)] {
            if arr.ndim()? != 3
                || arr.shape_at(0)? != 1
                || arr.shape_at(1)? != 1
                || arr.shape_at(2)? != backbone
            {
                return Err(Error::from_reason(format!(
                    "assistant forward_step expects {name} shaped [1, 1, {backbone}], got {:?}",
                    arr.shape()?.as_ref()
                )));
            }
        }
        let stacked = MxArray::concatenate(token_embed, h_prev, 2)?;
        let mut hidden = self.pre_projection.forward(&stacked)?;
        for layer in &self.layers {
            let pair = if layer.is_sliding {
                &kv.sliding
            } else {
                &kv.full
            };
            hidden = layer.forward(&hidden, pair, q_pos)?;
        }
        let hidden = self.norm.forward(&hidden)?;
        let logits = self.compute_logits(&hidden)?;
        let h_prev_next = self.post_projection.forward(&hidden)?;
        Ok(AssistantStepOutput {
            logits,
            h_prev_next,
        })
    }

    /// Tied lm_head + logit softcap (`tanh(x / cap) * cap`) ONLY — no
    /// re-norm. The input must already be post-final-norm hidden states.
    fn compute_logits(&self, hidden: &MxArray) -> Result<MxArray> {
        let logits = self.lm_head.forward(hidden)?;
        match self.config.text_config.final_logit_softcapping {
            Some(cap) => {
                let cap_arr = MxArray::scalar_float_like(cap, &logits)?;
                let handle = unsafe { sys::mlx_logit_softcap(logits.handle.0, cap_arr.handle.0) };
                MxArray::from_handle(handle, "assistant_logit_softcap")
            }
            None => Ok(logits),
        }
    }

    /// Apply checkpoint tensors, consuming entries from `tensors`.
    ///
    /// Key names are the checkpoint's EXACT names: `pre_projection.weight`
    /// and `post_projection.weight` are bare (no `model.` prefix), the rest
    /// live under `model.` and `layer_scalar` carries no `.weight` suffix.
    /// Errors listing every missing expected key and every unexpected
    /// leftover key, so a truncated or wrong-family checkpoint can never
    /// load with default-initialized weights.
    pub fn apply_weights(&mut self, tensors: &mut HashMap<String, MxArray>) -> Result<()> {
        let hidden = self.config.text_config.hidden_size;
        let sliding_head_dim = self.config.text_config.head_dim;
        let full_head_dim = self.config.text_config.full_head_dim();
        let mut missing: Vec<String> = Vec::new();

        if let Some(w) = take_tensor(tensors, "model.embed_tokens.weight", &mut missing)? {
            self.lm_head.set_weight(&w, "tied lm_head (embed_tokens)")?;
        }
        if let Some(w) = take_tensor(tensors, "model.norm.weight", &mut missing)? {
            apply_norm_weight(&mut self.norm, &w, hidden, "model.norm")?;
        }
        if let Some(w) = take_tensor(tensors, "pre_projection.weight", &mut missing)? {
            self.pre_projection.set_weight(&w, "pre_projection")?;
        }
        if let Some(w) = take_tensor(tensors, "post_projection.weight", &mut missing)? {
            self.post_projection.set_weight(&w, "post_projection")?;
        }

        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            let prefix = format!("model.layers.{layer_idx}");
            let head_dim = if layer.is_sliding {
                sliding_head_dim
            } else {
                full_head_dim
            };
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
                        "assistant draft {scalar_key} must be [1], got {:?}",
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
                "assistant draft checkpoint key mismatch: {} missing expected tensor(s) {:?}; {} unexpected leftover tensor(s) {:?}",
                missing.len(),
                missing,
                leftover.len(),
                leftover
            )));
        }
        Ok(())
    }
}

// ============================================
// Loader
// ============================================

/// Load an assistant draft checkpoint (config.json + safetensors, single
/// file or sharded) and validate it against the target model's geometry.
pub fn load_draft_model(dir: &Path, target: &Gemma4Config) -> Result<AssistantDraftModel> {
    let config_path = dir.join("config.json");
    let raw = fs::read_to_string(&config_path).map_err(|e| {
        Error::from_reason(format!(
            "Failed to read assistant draft config {}: {e}",
            config_path.display()
        ))
    })?;
    let config: AssistantConfig = serde_json::from_str(&raw).map_err(|e| {
        Error::from_reason(format!(
            "Failed to parse assistant draft config {}: {e}",
            config_path.display()
        ))
    })?;
    config.validate(target)?;

    let mut tensors = load_all_safetensors(dir, false)?;
    // Sum the checkpoint bytes BEFORE `apply_weights` drains the map.
    // `nbytes` is shape×itemsize metadata — no eval. `apply_weights`
    // rejects leftover keys, so this total is exactly the applied set.
    let weight_bytes: u64 = tensors
        .values()
        .map(|t| t.nbytes() as u64)
        .fold(0u64, |acc, v| acc.saturating_add(v));
    let mut model = AssistantDraftModel::new(config)?;
    model.apply_weights(&mut tensors)?;
    model.weight_bytes = weight_bytes;
    Ok(model)
}
