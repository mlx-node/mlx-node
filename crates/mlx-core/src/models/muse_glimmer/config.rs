//! Muse-Glimmer config parsing.
//!
//! Two layers: `Raw*` mirrors the on-disk `config.json` verbatim; the
//! `MuseGlimmer*Config` types are the validated, resolved form the runtime
//! uses. The resolution step is the point of this module — it turns the two
//! parallel per-layer arrays (`layer_types`, `layer_rope_theta`) into tables
//! that cannot disagree, and refuses configs where they do.

use napi::bindgen_prelude::*;
use serde::Deserialize;
use std::path::Path;

use crate::models::paged_config::PagedCacheConfig;

/// `qk_scale_factor` when the checkpoint omits it.
fn default_qk_scale_factor() -> f32 {
    3.87
}

/// `output_multiplier` when the checkpoint omits it. The reference config
/// records `0.19611613513818404`; written here at f32 precision because the
/// remaining digits do not survive the cast (and `clippy::excessive_precision`
/// rejects them).
fn default_output_multiplier() -> f32 {
    0.196_116_13
}

/// `post_norm_eps` when the checkpoint omits it. Deliberately NOT
/// `rms_norm_eps` (1e-5) — see [`MuseGlimmerTextConfig::post_norm_eps`].
fn default_post_norm_eps() -> f32 {
    1e-8
}

/// `final_logit_softcapping` when the checkpoint omits it.
fn default_final_logit_softcapping() -> f32 {
    20.0
}

/// `sliding_window` when the checkpoint omits it.
fn default_sliding_window() -> usize {
    2048
}

/// Per-layer attention span. The decoder repeats
/// `[Sliding, Sliding, Sliding, Full]` thirteen times over 52 layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    Sliding,
    Full,
}

/// Raw on-disk `text_config`. Unknown keys (`bos_token_id`, `rope_parameters`,
/// `use_cache`, …) are ignored; only what the runtime needs is named.
#[derive(Debug, Clone, Deserialize)]
struct RawTextConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    /// REQUIRED, deliberately with no `#[serde(default)]`. This is the KV-cache
    /// seam's `max_model_len`, so a guessed value silently mis-sizes every KV
    /// pool the model allocates. The checkpoint carries it (131072); an absent
    /// key must be a hard deserialize error, not a resolved one.
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    #[serde(default = "default_sliding_window")]
    sliding_window: usize,
    #[serde(default = "default_post_norm_eps")]
    post_norm_eps: f32,
    #[serde(default = "default_qk_scale_factor")]
    qk_scale_factor: f32,
    #[serde(default = "default_output_multiplier")]
    output_multiplier: f32,
    #[serde(default = "default_final_logit_softcapping")]
    final_logit_softcapping: f32,
    #[serde(default)]
    tie_word_embeddings: bool,
    layer_types: Vec<String>,
    layer_rope_theta: Vec<f32>,
}

/// Raw on-disk top-level config.
#[derive(Debug, Clone, Deserialize)]
struct RawConfig {
    image_token_id: usize,
    video_token_id: usize,
    out_hidden_size: usize,
    projector_hidden_size: usize,
    projector_hidden_act: String,
    text_config: RawTextConfig,
    vision_config: MuseGlimmerVisionConfig,
    #[serde(default)]
    muse_glimmer_gguf_rope_layout: Option<String>,
    #[serde(default)]
    dflash_config: Option<MuseGlimmerDFlashConfig>,
    /// The flat block-paged KV keys shared with every paged family
    /// (`paged_cache_memory_mb`, `paged_block_size`, `use_block_paged_cache`,
    /// `persist_paged_cache`). Flattened so the keys stay top-level in
    /// `config.json`; `RawConfig` is serde-only (no `#[napi]` surface, no
    /// struct literals outside this module), which is what makes the shared
    /// embed safe here — the resolved `MuseGlimmerConfig` keeps its flat
    /// fields for the literals in `kv_cache.rs` / `model.rs` tests.
    #[serde(flatten)]
    paged: PagedCacheConfig,
}

/// Configuration written from Meta's companion DFlash GGUF header.
///
/// The draft intentionally shares the target embedding and LM head, so these
/// are the complete independent geometry and protocol fields needed to build
/// it from `draft.safetensors`.
#[derive(Debug, Clone, Deserialize)]
pub struct MuseGlimmerDFlashConfig {
    pub num_hidden_layers: usize,
    pub block_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    #[serde(alias = "target_layer_ids")]
    pub target_layers: Vec<usize>,
    pub mask_token_id: usize,
    #[serde(alias = "is_causal")]
    pub causal: bool,
    /// Muse-Glimmer 1.5 DFlash2 ShortConv kernel size (`4`).
    #[serde(default)]
    pub conv_kernel_size: Option<u32>,
    /// Muse-Glimmer 1.5 DFlash2 ShortConv group size (`16`).
    #[serde(default)]
    pub conv_group_size: Option<u32>,
    /// Muse-Glimmer 1.5 DFlash2 candidate selector low-rank bottleneck (`256`).
    #[serde(default)]
    pub selector_rank: Option<u32>,
    /// Muse-Glimmer 1.5 DFlash2 candidate selector top-K (`16`).
    #[serde(default)]
    pub selector_top_k: Option<u32>,
    /// Optional RoPE layout override (`"interleaved"` for GGUF DFlash2, `"half_split"` for HF).
    #[serde(default)]
    pub rope_layout: Option<String>,
}

/// Vision tower geometry.
///
/// Deserialized straight from `config.json` with no `Raw` counterpart: unlike
/// the text config, nothing here needs cross-field RESOLUTION — there are no two
/// parallel tables to reconcile. Read "no resolution" narrowly: the fields are
/// still VALIDATED, by [`MuseGlimmerVisionConfig::validate`], which
/// `from_json_str` calls. The earlier wording said only "nothing here needs
/// cross-field resolution", and a reader took that as "nothing here needs
/// checking" — at which point `patch_size: 0`, `merge_size: 0` and
/// `num_attention_heads: 0` all parsed and reached the runtime while the text
/// config next door refused seven separate traps.
///
/// Optional 1.5 vision fields (`use_ij_pos_encoding`, `video_compression_ratio`,
/// `layer_types`, `max_position_embeddings`, `rope_parameters`, `hidden_act`)
/// are accepted via `#[serde(default)]` so 1.5 checkpoints parse cleanly without
/// relaxing any 1.0 geometry invariant.
#[derive(Debug, Clone, Deserialize)]
pub struct MuseGlimmerVisionConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub patch_size: usize,
    pub merge_size: usize,
    pub patch_temporal: usize,
    pub pos_emb_height: usize,
    pub pos_emb_width: usize,
    pub layer_norm_eps: f32,
    #[serde(default)]
    pub use_ij_pos_encoding: Option<bool>,
    #[serde(default)]
    pub video_compression_ratio: Option<u32>,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default)]
    pub max_position_embeddings: Option<u32>,
    #[serde(default)]
    pub rope_parameters: Option<serde_json::Value>,
    #[serde(default)]
    pub hidden_act: Option<String>,
}

/// Validated text-decoder config.
#[derive(Debug, Clone)]
pub struct MuseGlimmerTextConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    /// Independent of `hidden_size`: 32 x 128 = 4096 while `hidden_size` is
    /// 6656. Never derive one from the other.
    pub head_dim: usize,
    pub vocab_size: usize,
    pub sliding_window: usize,
    /// Maximum context length. Consumed by the KV-cache seam as `max_model_len`:
    /// it is the full-attention groups' admission bound outright, and the cap on
    /// the sliding groups' `window - 1 + max_chunk`. Never defaulted — see
    /// [`MuseGlimmerConfig::from_json_str`].
    pub max_position_embeddings: usize,
    /// Epsilon for the input/pre-feedforward RMS norms.
    pub rms_norm_eps: f32,
    /// Epsilon for the POST norms — three orders of magnitude smaller than
    /// `rms_norm_eps`. Reusing `rms_norm_eps` here is a silent accuracy bug.
    pub post_norm_eps: f32,
    /// Extra multiplier on q, applied ON TOP OF 1/sqrt(head_dim). See
    /// [`MuseGlimmerTextConfig::effective_qk_scale`].
    pub qk_scale_factor: f32,
    pub output_multiplier: f32,
    pub final_logit_softcapping: f32,
    pub tie_word_embeddings: bool,
    /// One entry per layer, resolved from `layer_types`; length is guaranteed
    /// to equal `num_hidden_layers`.
    pub layer_kinds: Vec<LayerKind>,
    /// One entry per layer; `0.0` means NoPE. Prefer
    /// [`MuseGlimmerTextConfig::rope_theta_for`] over indexing this directly.
    ///
    /// Validation guarantees the biconditional
    /// `layer_kinds[i] == Full` **iff** `layer_rope_theta[i] == 0.0`, so
    /// `rope_theta_for(i).is_none()` is equivalent to
    /// `layer_kinds[i] == LayerKind::Full` for every in-range `i`.
    pub layer_rope_theta: Vec<f32>,
}

/// Validated Muse-Glimmer config.
///
/// Rust-internal by design: no `#[napi(object)]` surface here. The other
/// families expose napi configs with `i32`/`f64` fields because TypeScript
/// reads `config.json` itself and hands the object across the bridge
/// (`packages/lm/src/models/model-loader.ts`). This family resolves and
/// validates the file in Rust instead, so the resolved type keeps native
/// `usize`/`f32` and never crosses the bridge. The napi-facing loader options
/// are a separate concern owned by the model-loading milestone.
#[derive(Debug, Clone)]
pub struct MuseGlimmerConfig {
    pub image_token_id: usize,
    pub video_token_id: usize,
    pub out_hidden_size: usize,
    pub projector_hidden_size: usize,
    pub projector_hidden_act: String,
    pub text_config: MuseGlimmerTextConfig,
    pub vision_config: MuseGlimmerVisionConfig,
    /// Official llama.cpp GGUFs store decoder and vision Q/K rows in
    /// interleaved RoPE layout. Base SafeTensors keep HF's half-split layout.
    pub rope_traditional: bool,
    pub dflash_config: Option<MuseGlimmerDFlashConfig>,
    /// Block-paged KV is enabled by default on Metal. `false` is an explicit
    /// flat-cache opt-out for diagnostics and parity checks.
    pub use_block_paged_cache: Option<bool>,
    pub paged_block_size: Option<u32>,
    pub paged_cache_memory_mb: Option<u32>,
    /// Persist full-attention blocks plus the exact-boundary sliding sidecar
    /// to the process-global SSD cold tier.
    pub persist_paged_cache: Option<bool>,
}

impl MuseGlimmerDFlashConfig {
    /// True when this config describes a Muse-Glimmer 1.5 DFlash2 drafter
    /// (ShortConv + candidate selector) rather than a legacy 1.0 DFlash drafter.
    pub fn is_dflash2(&self) -> bool {
        self.selector_rank.is_some()
            || self.selector_top_k.is_some()
            || self.conv_kernel_size.is_some()
            || self.conv_group_size.is_some()
    }

    fn validate(&self, target: &RawTextConfig) -> Result<()> {
        for (name, value) in [
            ("num_hidden_layers", self.num_hidden_layers),
            ("block_size", self.block_size),
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("head_dim", self.head_dim),
            ("sliding_window", self.sliding_window),
            ("max_position_embeddings", self.max_position_embeddings),
        ] {
            if value == 0 {
                return Err(Error::from_reason(format!(
                    "muse_glimmer: dflash_config.{name} must be non-zero"
                )));
            }
        }
        if self.hidden_size != target.hidden_size {
            return Err(Error::from_reason(format!(
                "muse_glimmer: DFlash hidden_size {} does not match target hidden_size {}",
                self.hidden_size, target.hidden_size
            )));
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(Error::from_reason(format!(
                "muse_glimmer: DFlash num_key_value_heads {} must divide num_attention_heads {}",
                self.num_key_value_heads, self.num_attention_heads
            )));
        }
        if self.target_layers.is_empty() {
            return Err(Error::from_reason(
                "muse_glimmer: DFlash target_layers must not be empty",
            ));
        }
        let mut previous = None;
        for &layer in &self.target_layers {
            if layer >= target.num_hidden_layers.saturating_sub(1) {
                return Err(Error::from_reason(format!(
                    "muse_glimmer: DFlash target layer {layer} is not a non-final target layer"
                )));
            }
            if previous.is_some_and(|prior| layer <= prior) {
                return Err(Error::from_reason(
                    "muse_glimmer: DFlash target_layers must be strictly ascending",
                ));
            }
            previous = Some(layer);
        }
        if self.mask_token_id >= target.vocab_size {
            return Err(Error::from_reason(format!(
                "muse_glimmer: DFlash mask_token_id {} is outside target vocab_size {}",
                self.mask_token_id, target.vocab_size
            )));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(Error::from_reason(
                "muse_glimmer: DFlash rms_norm_eps must be finite and positive",
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(Error::from_reason(
                "muse_glimmer: DFlash rope_theta must be finite and positive",
            ));
        }
        if self.causal {
            return Err(Error::from_reason(
                "muse_glimmer: Meta's DFlash companion must use non-causal query attention",
            ));
        }
        for (name, value) in [
            ("conv_kernel_size", self.conv_kernel_size),
            ("conv_group_size", self.conv_group_size),
            ("selector_rank", self.selector_rank),
            ("selector_top_k", self.selector_top_k),
        ] {
            if value == Some(0) {
                return Err(Error::from_reason(format!(
                    "muse_glimmer: dflash_config.{name} must be non-zero when present"
                )));
            }
        }
        if let Some(group_size) = self.conv_group_size
            && !self.hidden_size.is_multiple_of(group_size as usize)
        {
            return Err(Error::from_reason(format!(
                "muse_glimmer: dflash_config.conv_group_size {group_size} must divide hidden_size {}",
                self.hidden_size
            )));
        }
        if let Some(layout) = self.rope_layout.as_deref()
            && !matches!(layout, "half_split" | "interleaved")
        {
            return Err(Error::from_reason(format!(
                "muse_glimmer: unsupported dflash_config.rope_layout '{layout}'"
            )));
        }
        Ok(())
    }
}

impl MuseGlimmerVisionConfig {
    /// Refuse a tower geometry that cannot describe a real vision stack.
    ///
    /// Every field below is a DIVISOR or a DIMENSION of something M2 will build,
    /// and each zero fails in a different place far from the config:
    ///
    ///   * `patch_size` and `merge_size` divide the image grid. `smart_resize`
    ///     rounds a resolution to a multiple of `patch_size * merge_size`; a 0
    ///     there is a division by zero or an infinite loop depending on how the
    ///     rounding is written, in M2's resize helper, on the first image.
    ///   * `patch_temporal` is the temporal stride (2 real frames per patch).
    ///     A 0 makes `grid_t = frames / patch_temporal` a division by zero.
    ///   * `pos_emb_height` / `pos_emb_width` are the interpolation grid the
    ///     position embedding is resampled FROM (32 x 32). A 0 makes the source
    ///     grid empty, so interpolation reads from nothing.
    ///   * `hidden_size % num_attention_heads == 0` is the tower's own head
    ///     split (1536 / 16 = 96). Unlike the text decoder — where `head_dim` is
    ///     an independent field and `32 x 128 != 6656` on purpose — the tower has
    ///     no `head_dim` key, so its head dim IS the quotient and a non-dividing
    ///     pair silently truncates or panics on reshape.
    ///   * `layer_norm_eps` is the only FLOAT here, so the usize table above
    ///     cannot reach it and it needs its own clause. It is the `eps` of
    ///     `sqrt(var + eps)` in every LayerNorm of the tower: a negative one
    ///     drives that argument negative and the activation to NaN, and a `+inf`
    ///     one drives the normalized activation to zero. Required finite and
    ///     strictly positive — a FLOOR, not a sanity check, since `1e-30` passes
    ///     and is still not a usable epsilon.
    ///
    /// Kept as a method rather than inlined so the tower can re-check a config it
    /// did not parse: the type has all-`pub` fields and no private constructor,
    /// so a struct literal bypasses `from_json_str` entirely.
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("hidden_size", self.hidden_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("intermediate_size", self.intermediate_size),
            ("num_attention_heads", self.num_attention_heads),
            ("patch_size", self.patch_size),
            ("merge_size", self.merge_size),
            ("patch_temporal", self.patch_temporal),
            ("pos_emb_height", self.pos_emb_height),
            ("pos_emb_width", self.pos_emb_width),
        ] {
            if value == 0 {
                return Err(Error::from_reason(format!(
                    "muse_glimmer: vision_config.{name} must be non-zero; it is a divisor \
                     or a dimension of the patch grid, so a 0 surfaces as a division by \
                     zero or an empty tensor inside the tower rather than here"
                )));
            }
        }
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(Error::from_reason(format!(
                "muse_glimmer: vision_config.num_attention_heads {} must divide \
                 hidden_size {} (real checkpoint: 1536 / 16 = 96); the tower has no \
                 head_dim key, so its head dim IS this quotient",
                self.num_attention_heads, self.hidden_size
            )));
        }
        if !self.layer_norm_eps.is_finite() || self.layer_norm_eps <= 0.0 {
            return Err(Error::from_reason(format!(
                "muse_glimmer: vision_config.layer_norm_eps must be finite and strictly \
                 positive, got {}; it is the eps of sqrt(var + eps) in every LayerNorm of \
                 the tower, so a negative one turns the activation NaN and an infinite one \
                 turns it to zero — neither raises anything",
                self.layer_norm_eps
            )));
        }
        Ok(())
    }
}

impl MuseGlimmerTextConfig {
    /// `None` means NoPE: no rotation is applied to q/k on this layer. A caller
    /// that substitutes theta = 1.0 applies an identity-ish rotation where the
    /// reference applies none, which is a silent correctness bug.
    pub fn rope_theta_for(&self, layer: usize) -> Option<f32> {
        match self.layer_rope_theta.get(layer) {
            Some(t) if *t != 0.0 => Some(*t),
            _ => None,
        }
    }

    /// Net multiplier on the q·k product: `qk_scale_factor` is applied to q ON TOP
    /// OF the standard 1/sqrt(head_dim) SDPA scale, not instead of it.
    pub fn effective_qk_scale(&self) -> f32 {
        self.qk_scale_factor * (self.head_dim as f32).powf(-0.5)
    }
}

fn parse_layer_kind(raw: &str) -> Result<LayerKind> {
    match raw {
        "sliding_attention" => Ok(LayerKind::Sliding),
        "full_attention" => Ok(LayerKind::Full),
        other => Err(Error::from_reason(format!(
            "muse_glimmer: unrecognized layer_types entry {other:?}; \
             expected \"sliding_attention\" or \"full_attention\""
        ))),
    }
}

impl MuseGlimmerConfig {
    /// Read and validate `<dir>/config.json`.
    pub fn from_path(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let json = std::fs::read_to_string(&path).map_err(|e| {
            Error::from_reason(format!(
                "muse_glimmer: failed to read {}: {e}",
                path.display()
            ))
        })?;
        Self::from_json_str(&json)
    }

    /// Validate a `config.json` body. Every check below fails closed on a
    /// documented trap of this architecture rather than resolving it silently.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let raw: RawConfig = serde_json::from_str(json)
            .map_err(|e| Error::from_reason(format!("muse_glimmer: invalid config.json: {e}")))?;
        let text = raw.text_config;
        if let Some(dflash) = raw.dflash_config.as_ref() {
            dflash.validate(&text)?;
        }
        let layers = text.num_hidden_layers;

        // Resolve the layer kinds first so an unrecognized span names itself.
        let layer_kinds = text
            .layer_types
            .iter()
            .map(|s| parse_layer_kind(s))
            .collect::<Result<Vec<LayerKind>>>()?;

        // Both arity checks precede any per-layer indexing: a short table must
        // be reported as such, never surface as an out-of-bounds panic below.
        if layer_kinds.len() != layers {
            return Err(Error::from_reason(format!(
                "muse_glimmer: layer_types has {} entries but num_hidden_layers is {layers}",
                layer_kinds.len()
            )));
        }
        if text.layer_rope_theta.len() != layers {
            return Err(Error::from_reason(format!(
                "muse_glimmer: layer_rope_theta has {} entries but num_hidden_layers is {layers}",
                text.layer_rope_theta.len()
            )));
        }

        // In this architecture a layer is full_attention if and only if its theta
        // is 0 (NoPE). Either direction of disagreement means the two tables
        // describe different models, and guessing silently mis-rotates a whole
        // layer, so refuse the config. Both directions are checked and reported
        // separately, because the reader needs to know WHICH table is wrong.
        //
        // The `theta != 0` on a Full layer half matters most: it fails open. The
        // model loads, `rope_theta_for` hands back `Some(theta)`, and inference
        // stays numerically valid while rotating a layer the reference does not
        // rotate — fluent output that is quietly wrong.
        for (i, (kind, theta)) in layer_kinds
            .iter()
            .zip(text.layer_rope_theta.iter())
            .enumerate()
        {
            if *theta == 0.0 && *kind != LayerKind::Full {
                return Err(Error::from_reason(format!(
                    "muse_glimmer: layer {i} has layer_rope_theta 0 (NoPE) but layer_types says \
                     {kind:?}; NoPE is expected only on full_attention layers"
                )));
            }
            if *kind == LayerKind::Full && *theta != 0.0 {
                return Err(Error::from_reason(format!(
                    "muse_glimmer: layer {i} is full_attention with layer_rope_theta {theta}; \
                     the full_attention layers of this architecture are NoPE, so their theta \
                     must be 0 — a non-zero theta here would rotate a layer the reference \
                     leaves unrotated"
                )));
            }
            // The two clauses above partition on zero-vs-nonzero and say NOTHING
            // about the sign, magnitude or finiteness of the non-zero half. There
            // is no backstop: MLX validates only `dims` on this path
            // (`fast.cpp:411`) and has no base check anywhere. Worse, the two
            // backends disagree about what a bad base does, and the PRODUCTION
            // one is the silent one:
            //
            //   * CPU (`fast.cpp:463`, `exp(arange * log(base) / hd)`): a base of
            //     -500000 gives 1024/1024 NaN. Loud, and not what runs.
            //   * Metal (`rope.cpp:123`, `std::log2(base_)`): the same base gives
            //     0 NaN and 1024/1024 EXACT ZEROS. q and k come back all-zero and
            //     attention degenerates to the plain causal mean of V — measured
            //     max|good - bad| = 1.5308 against the correct output, and
            //     max|bad - causal_mean_of_V| = 1.19e-07. Finite, plausible, no
            //     error: the same fail-open shape as the negative `sliding_window`
            //     documented below.
            //
            // `is_finite` is not redundant with `> 0.0` here. With serde_json's
            // `float_roundtrip` (set in the workspace Cargo.toml) `1e40` is
            // refused at parse ("number out of range"), as `1e400` always is.
            // Without it, or through a `serde_json::Value` or `#[serde(flatten)]`,
            // `1e40` is read as an f64 and lands in an f32 as `+inf` with nothing
            // raised. A `+inf` base zeroes 16/1024 lanes on Metal and NaNs on CPU.
            //
            // Only the rotated entries are checked, and that is deliberate:
            // `-0.0 == 0.0` in IEEE 754, so a `-0.0` never reaches this clause —
            // it is NoPE, which is correct, and is pinned by
            // `a_negative_zero_rope_theta_on_a_full_layer_is_still_nope_and_still_accepted`.
            if *theta != 0.0 && (!theta.is_finite() || *theta <= 0.0) {
                return Err(Error::from_reason(format!(
                    "muse_glimmer: layer {i} has layer_rope_theta {theta}; a rotated layer's \
                     RoPE base must be finite and strictly positive. MLX validates only the \
                     `dims` argument, never the base, and on the Metal path a non-positive \
                     base produces all-zero q/k rather than a NaN — attention then returns \
                     the causal mean of V, which is finite, plausible and wrong"
                )));
            }
        }

        // A 0-layer decoder validates without this check and fails OPEN, one
        // layer down. Both per-layer arity checks above pass (0 == 0), the
        // NoPE<->Full loop iterates nothing, and `compute_layer_kv_cache_specs`
        // returns `Ok(vec![])`. The refusal that does eventually fire is
        // `compute_layer_kv_cache_groups`' both-kinds guard, whose message reads
        // "0 layers produced 0 full-attention group(s) and 0 sliding-window
        // group(s)" — it points the reader at grouping when the bad value is a
        // config field. Refuse here, where the field has a name.
        if layers == 0 {
            return Err(Error::from_reason(
                "muse_glimmer: num_hidden_layers must be non-zero; a 0 passes both \
                 per-layer arity checks against empty tables and surfaces much later as \
                 an empty KV-cache grouping, blaming grouping for a config field",
            ));
        }

        // GQA's only real head-count invariant: the query heads must divide
        // evenly into kv groups (32 / 2 = 16 here). Note there is deliberately
        // NO `head_dim * num_attention_heads == hidden_size` check — that holds
        // in most families but not this one, and would reject the real
        // checkpoint (32 x 128 = 4096 vs hidden_size 6656).
        //
        // `num_attention_heads == 0` needs its own clause because divisibility
        // does not catch it: `0.is_multiple_of(1)` is `true`, so a 0 with
        // `num_key_value_heads: 1` passes. And it fails OPEN through the KV seam
        // specifically — the physical layout is built from `num_key_value_heads`
        // and `head_dim`, never from the query heads, so a 0-query-head config
        // sizes a perfectly valid cache for a decoder with no attention.
        if text.num_attention_heads == 0 {
            return Err(Error::from_reason(
                "muse_glimmer: num_attention_heads must be non-zero; the KV-cache layout \
                 is built from num_key_value_heads and head_dim, so a 0 here sizes a valid \
                 cache and is never caught downstream",
            ));
        }
        if text.num_key_value_heads == 0
            || !text
                .num_attention_heads
                .is_multiple_of(text.num_key_value_heads)
        {
            return Err(Error::from_reason(format!(
                "muse_glimmer: num_key_value_heads {} must be non-zero and divide \
                 num_attention_heads {}",
                text.num_key_value_heads, text.num_attention_heads
            )));
        }
        if text.head_dim == 0 {
            return Err(Error::from_reason(
                "muse_glimmer: head_dim must be non-zero",
            ));
        }

        // The three decoder dimensions nothing else reaches. In most families a
        // 0 `hidden_size` would be caught by `head_dim * num_attention_heads ==
        // hidden_size`, and this family deliberately does NOT have that check
        // (see the GQA clause above: 32 x 128 = 4096 against the checkpoint's
        // hidden_size of 6656), so the usual backstop is absent by design. The
        // head tables do not reach these either — they describe per-layer kinds,
        // not widths.
        //
        // Each one fails far from here and in a way that does not name the
        // config: a 0 `hidden_size` is a zero-width residual stream, a 0
        // `intermediate_size` is an FFN projecting to nothing, and a 0
        // `vocab_size` is an empty embedding and an empty logits table. All three
        // surface inside M1's decoder as an invalid tensor construction or a
        // silently unusable model.
        //
        // Named individually rather than in a loop so a dropped clause is a red
        // test rather than a gap that still reads as covered.
        for (field, value) in [
            ("hidden_size", text.hidden_size),
            ("intermediate_size", text.intermediate_size),
            ("vocab_size", text.vocab_size),
        ] {
            if value == 0 {
                return Err(Error::from_reason(format!(
                    "muse_glimmer: {field} must be non-zero; nothing downstream catches a 0 \
                     here because this family has no head_dim * num_attention_heads == \
                     hidden_size invariant, so it would surface as an invalid tensor inside \
                     the decoder rather than as a config error"
                )));
            }
        }

        // Every remaining f32 of the text config. Not one of them has a guard
        // today and not one has a non-test consumer yet, so this is LATENT rather
        // than live — but each entry below is a measured failure, and none of
        // them is caught anywhere downstream.
        //
        // One rule for all five: FINITE and STRICTLY POSITIVE. `is_finite` is not
        // redundant with `> 0.0`, for the same reason as the RoPE base above: only
        // `float_roundtrip` makes the parser refuse `1e40` before it arrives here
        // as `+inf`. Bare `NaN` / `Infinity` literals are not valid JSON at all,
        // so serde covers those.
        //
        // Strictly positive is a FLOOR, not a sanity check: `1e-30` passes every
        // clause here and is still not a usable epsilon or a usable multiplier.
        // What the guard buys is that the values which provably destroy the
        // forward pass are named here instead of surfacing as NaN, as zeros, or
        // as plausible-looking wrong output. `effective_qk_scale` needs no clause
        // of its own — it is `qk_scale_factor * head_dim^-0.5`, and `head_dim`'s
        // own non-zero check is above, so guarding the factor covers the product.
        //
        // Each field carries its own consequence rather than sharing one message,
        // so dropping a row is a red test rather than a gap that still reads as
        // covered — and so the softcapping row can say what is actually true of
        // it, which is not what is true of the others.
        for (field, value, consequence) in [
            (
                "rms_norm_eps",
                text.rms_norm_eps,
                "it is the eps of the input and pre-feedforward RMS norms; -1.0 measured \
                 64/64 NaN on GPU and CPU alike, and +inf drives the whole normalized \
                 activation to zero. A small negative such as -1e-8 does not even fail \
                 reliably — it survives while mean(x^2) stays larger than its magnitude — \
                 so the harm is data-dependent, which is precisely why it is refused at \
                 load rather than left to the forward pass",
            ),
            (
                "post_norm_eps",
                text.post_norm_eps,
                "same class as rms_norm_eps, on the POST norms; it is a separate field \
                 carrying this family's smaller epsilon (1e-8), so it needs its own clause",
            ),
            (
                "qk_scale_factor",
                text.qk_scale_factor,
                "it multiplies q on top of 1/sqrt(head_dim), so a 0 flattens every \
                 attention logit and makes attention uniform over the whole context, while \
                 a negative one inverts the ranking outright — the model attends hardest to \
                 what it should attend to least. Both stay finite and fluent",
            ),
            (
                "output_multiplier",
                text.output_multiplier,
                "it scales the final hidden state into the logits, so a 0 zeroes every \
                 logit and makes sampling uniform over the vocabulary, while a negative one \
                 flips the sign of every logit and inverts argmax — greedy decoding then \
                 picks the LEAST likely token",
            ),
            (
                "final_logit_softcapping",
                text.final_logit_softcapping,
                "cap * tanh(x / cap) with cap = 0 flattens EVERY logit to +/-0, i.e. a \
                 uniform distribution over the vocabulary — and 0 is not a \"disabled\" \
                 sentinel, because the default is 20.0 and this family has no \
                 representation for disabled at all. A NEGATIVE cap is the other case and \
                 the honest description differs: the formula is EVEN in cap, so -20.0 \
                 computes exactly what +20.0 computes and corrupts nothing. It is refused \
                 because a config that says -20.0 is silently equivalent to its magnitude, \
                 and the magnitude is what should have been written",
            ),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(Error::from_reason(format!(
                    "muse_glimmer: {field} must be finite and strictly positive, got \
                     {value}; {consequence}"
                )));
            }
        }

        // `sliding_window` leaves this module as the `AttentionKind::SlidingWindow`
        // payload of 39 of the 52 layers, so a bad value here mis-describes three
        // quarters of the decoder. Two traps, both of which fail OPEN without a
        // check here:
        //
        //   * 0 is not "no window" in the direction a reader expects. vLLM's
        //     disable sentinel is `sliding_window = None`
        //     (`vllm/config/model.py`, `disable_sliding_window`) and its
        //     truthiness checks read a literal 0 as "not a sliding layer", so a 0
        //     would silently promote every sliding layer to full attention —
        //     fluent output, wrong receptive field, no error anywhere. Note this
        //     0 is a DIFFERENT namespace from `layer_rope_theta`'s 0, which means
        //     NoPE; the same digit means unrelated things in the two tables and
        //     they must never be conflated.
        //   * a value past `i32::MAX` reaches a dispatch NEGATIVE. The KV-cache
        //     seam stores the window as a `u32`, so `u32::MAX` looks like the
        //     natural bound, but both things that consume the window take an
        //     `i32`: the Metal kernel's `sliding_window` FFI argument and
        //     `create_causal_mask`'s `window_size` (`array/mask.rs:35`). So the
        //     band `[2^31, 2^32-1]` fits every type on the way down and still
        //     arrives wrong — 3_000_000_000 becomes -1_294_967_296. The kernel
        //     route then fails closed (the C++ validator rejects a negative
        //     window, `mlx_paged_ops.cpp:483`), but the MASK route fails open and
        //     silent: `create_causal_mask` keeps a cell only when
        //     `linds < rinds + window_size`, so a negative width keeps NOTHING,
        //     and the fused SDPA fed an all-false mask returns the uniform mean
        //     of every V row — finite, plausible, no NaN, no error, max|delta|
        //     1.2485 against the windowed reference on real MLX. Beyond
        //     `u32::MAX` the value also truncates outright (5_000_000_000 would
        //     arrive as 705_032_704), which the same check covers.
        //
        // Validating here rather than at spec derivation is deliberate, and the
        // reason is stronger than "earlier is better": the seam's own refusal is
        // NOT where a reader expects it. `validate_layer_kv_cache_specs`
        // (`transformer/kv_cache_spec.rs`) checks duplicate layer indices, layout
        // validity and shared-anchor rules — it never looks at the window. The
        // only `KVCacheSpecError::InvalidSlidingWindow` lives inside
        // `AttentionKind::sliding_window_max_admission_blocks`, i.e. in the
        // ADMISSION-BLOCK ARITHMETIC that grouping happens to call. So the
        // `KVCacheCoordinator::from_groups` ->
        // `derive_layer_kv_cache_routes_from_groups` path, which calls only the
        // `validate_*` functions, catches a 0 window NOWHERE. Neither this family
        // nor gemma4 reaches that path with an unvalidated window today, but the
        // seam is `pub`, so this check plus `compute_layer_kv_cache_specs`' own
        // are the refusals that actually exist.
        if text.sliding_window == 0 {
            return Err(Error::from_reason(format!(
                "muse_glimmer: sliding_window must be non-zero, got {}; 39 of this \
                 decoder's layers are sliding_attention, and a 0 window would widen \
                 all of them to full attention instead of failing",
                text.sliding_window
            )));
        }
        if i32::try_from(text.sliding_window).is_err() {
            return Err(Error::from_reason(format!(
                "muse_glimmer: sliding_window {} exceeds i32::MAX ({}); the window's two \
                 consumers are both i32 — the paged kernel's sliding_window argument and \
                 create_causal_mask's window_size — so a larger value reaches a dispatch \
                 negative, and a negative mask width keeps no keys at all instead of \
                 failing",
                text.sliding_window,
                i32::MAX
            )));
        }

        // `max_position_embeddings` reaches the KV-cache seam as `max_model_len`.
        // A 0 there makes the full-attention bound `div_ceil(0, block_size) == 0`
        // — a group that can admit no blocks — and the same `u32` truncation trap
        // as the window applies. Both fail closed here, where the field has a
        // name, rather than deep inside group construction.
        if text.max_position_embeddings == 0 {
            return Err(Error::from_reason(format!(
                "muse_glimmer: max_position_embeddings must be non-zero, got {}; it is \
                 the KV cache seam's max_model_len and a 0 admits no blocks at all",
                text.max_position_embeddings
            )));
        }
        if u32::try_from(text.max_position_embeddings).is_err() {
            return Err(Error::from_reason(format!(
                "muse_glimmer: max_position_embeddings {} does not fit in a u32; the KV \
                 cache seam carries max_model_len as a u32 and a cast would truncate it",
                text.max_position_embeddings
            )));
        }

        // The two projector dimensions. Both are top-level and REQUIRED (no
        // serde default), and both reach the resolved config completely
        // unchecked: `from_json_str` validates the text config and the vision
        // config, and nothing at all in between.
        //
        // Nothing reads either field yet — the projector module does not exist —
        // so this is hardening ahead of the consumer, not a live bug fix. The
        // reference dimensions all three projector stages from these two ints
        // (`modeling_muse_glimmer.py:990-1004`), and a 0 in either is not
        // symmetric:
        //
        //   * `projector_hidden_size: 0` makes fc1 emit a `[n_tokens, 0]` tensor.
        //     No error whatsoever — a degenerate value that just flows on.
        //   * `out_hidden_size: 0` ABORTS THE PROCESS. The fc1 matmul
        //     `[8, 6144] @ [0, 4096]` throws a C++ exception out of MLX and
        //     across the FFI boundary, where Rust cannot catch it: "fatal runtime
        //     error: Rust cannot catch foreign exceptions", SIGABRT, and no
        //     diagnostic naming the config. Strictly worse than an `Err`.
        //
        // Zero only. `out_hidden_size` happens to equal
        // `vision_config.hidden_size * merge_size^2` (1536 * 4 = 6144) on this
        // checkpoint, and enforcing that equality WOULD catch more — it is
        // deliberately NOT enforced, because the HF reference does not enforce it
        // either and it would reject a variant checkpoint with a different merge
        // geometry. Negatives need no clause: both fields are `usize`, so serde
        // already refuses them with a message that names the field.
        //
        // `projector_hidden_act` is deliberately left alone despite sitting right
        // next to these. No family in this repo validates an activation name at
        // config load — they all resolve it at the use site (see
        // `pp_doclayout_v3/persistence.rs:211`) — and the supported set is not
        // known until the projector exists.
        for (field, value) in [
            ("out_hidden_size", raw.out_hidden_size),
            ("projector_hidden_size", raw.projector_hidden_size),
        ] {
            if value == 0 {
                return Err(Error::from_reason(format!(
                    "muse_glimmer: {field} must be non-zero; both projector dimensions are \
                     unchecked by the text and vision validators, and a 0 here is either a \
                     degenerate zero-width tensor or an MLX C++ exception thrown across the \
                     FFI boundary, which aborts the process instead of returning an error"
                )));
            }
        }

        // The vision tower's geometry, checked here for the same reason as
        // everything above: the fields are `pub` on a type with no private
        // constructor, so this is the one place a real `config.json` is
        // guaranteed to pass through.
        raw.vision_config.validate()?;

        // Media placeholders enter the text token stream after expansion, so
        // both ids must be representable by the decoder embedding table. Catch a
        // malformed checkpoint at load instead of on its first image or video.
        for (field, id) in [
            ("image_token_id", raw.image_token_id),
            ("video_token_id", raw.video_token_id),
        ] {
            if id >= text.vocab_size {
                return Err(Error::from_reason(format!(
                    "muse_glimmer: {field} {id} must be less than text_config.vocab_size {}",
                    text.vocab_size
                )));
            }
        }

        let rope_traditional = match raw.muse_glimmer_gguf_rope_layout.as_deref() {
            None | Some("half_split") => false,
            Some("interleaved") => true,
            Some(layout) => {
                return Err(Error::from_reason(format!(
                    "muse_glimmer: unsupported muse_glimmer_gguf_rope_layout '{layout}'"
                )));
            }
        };

        Ok(Self {
            image_token_id: raw.image_token_id,
            video_token_id: raw.video_token_id,
            out_hidden_size: raw.out_hidden_size,
            projector_hidden_size: raw.projector_hidden_size,
            projector_hidden_act: raw.projector_hidden_act,
            text_config: MuseGlimmerTextConfig {
                hidden_size: text.hidden_size,
                intermediate_size: text.intermediate_size,
                num_hidden_layers: layers,
                num_attention_heads: text.num_attention_heads,
                num_key_value_heads: text.num_key_value_heads,
                head_dim: text.head_dim,
                vocab_size: text.vocab_size,
                sliding_window: text.sliding_window,
                max_position_embeddings: text.max_position_embeddings,
                rms_norm_eps: text.rms_norm_eps,
                post_norm_eps: text.post_norm_eps,
                qk_scale_factor: text.qk_scale_factor,
                output_multiplier: text.output_multiplier,
                final_logit_softcapping: text.final_logit_softcapping,
                tie_word_embeddings: text.tie_word_embeddings,
                layer_kinds,
                layer_rope_theta: text.layer_rope_theta,
            },
            vision_config: raw.vision_config,
            rope_traditional,
            dflash_config: raw.dflash_config,
            use_block_paged_cache: raw.paged.use_block_paged_cache,
            paged_block_size: raw.paged.paged_block_size,
            paged_cache_memory_mb: raw.paged.paged_cache_memory_mb,
            persist_paged_cache: raw.paged.persist_paged_cache,
        })
    }
}

/// `config.json` bodies for tests.
///
/// Shared rather than private to `mod tests` so the sibling modules that
/// consume a validated config — [`super::kv_cache`] — derive their fixtures from
/// the SAME JSON this module's tests validate. Two hand-written copies of the
/// checkpoint shape would let one drift into describing a model the parser would
/// reject.
#[cfg(any(test, feature = "test-hooks"))]
#[cfg_attr(not(test), allow(dead_code))]
#[doc(hidden)]
pub mod fixtures {
    /// The two parallel per-layer tables at full length, as JSON array bodies.
    pub fn layer_tables(layers: usize) -> (String, String) {
        let kinds: Vec<String> = (0..layers)
            .map(|i| {
                if (layers - 1 - i).is_multiple_of(4) {
                    "\"full_attention\"".to_string()
                } else {
                    "\"sliding_attention\"".to_string()
                }
            })
            .collect();
        let thetas: Vec<String> = (0..layers)
            .map(|i| {
                if (layers - 1 - i).is_multiple_of(4) {
                    "0".into()
                } else {
                    "500000.0".into()
                }
            })
            .collect();
        (kinds.join(","), thetas.join(","))
    }

    /// The real checkpoint's text_config, trimmed to the fields under test.
    /// layer_types / layer_rope_theta are given at full length by the helper.
    pub fn text_config_json(layers: usize) -> String {
        let (kinds, thetas) = layer_tables(layers);
        format!(
            r#"{{
              "model_type": "muse_glimmer_text",
              "hidden_size": 6656, "intermediate_size": 19968,
              "num_hidden_layers": {layers},
              "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
              "vocab_size": 202048, "sliding_window": 2048,
              "max_position_embeddings": 131072,
              "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8,
              "qk_scale_factor": 3.87,
              "output_multiplier": 0.19611613513818404,
              "final_logit_softcapping": 20.0,
              "tie_word_embeddings": false,
              "layer_types": [{kinds}],
              "layer_rope_theta": [{thetas}]
            }}"#
        )
    }

    /// Only the fields the parser requires: every `#[serde(default)]` field is
    /// omitted so the documented defaults are what gets exercised.
    pub fn minimal_text_config_json(layers: usize) -> String {
        let (kinds, thetas) = layer_tables(layers);
        format!(
            r#"{{
              "model_type": "muse_glimmer_text",
              "hidden_size": 6656, "intermediate_size": 19968,
              "num_hidden_layers": {layers},
              "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
              "vocab_size": 202048,
              "max_position_embeddings": 131072,
              "rms_norm_eps": 1e-5,
              "layer_types": [{kinds}],
              "layer_rope_theta": [{thetas}]
            }}"#
        )
    }

    /// The brief's `write_config` body, returned as a JSON string rather than
    /// written to a temp dir: `tempfile` is not a dependency of this workspace,
    /// so the validating core takes `&str` and `from_path` is a thin I/O shim
    /// over it. Not one asserted value changed.
    pub fn config_json(text: &str) -> String {
        format!(
            r#"{{"model_type":"muse_glimmer","image_token_id":200092,
                 "video_token_id":200091,"out_hidden_size":6144,
                 "projector_hidden_size":4096,"projector_hidden_act":"gelu",
                 "text_config":{text},
                 "vision_config":{{"model_type":"muse_glimmer_vision",
                   "hidden_size":1536,"num_hidden_layers":50,
                   "intermediate_size":8960,"num_attention_heads":16,
                   "patch_size":14,"merge_size":2,"patch_temporal":2,
                   "pos_emb_height":32,"pos_emb_width":32,
                   "layer_norm_eps":1e-5}}}}"#
        )
    }
}
