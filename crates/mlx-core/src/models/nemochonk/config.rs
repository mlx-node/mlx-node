//! Mistral 5 / NemoChonk model configuration, hybrid layer pattern parsing,
//! and load/context-limit NAPI option types.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::path::{Path, PathBuf};

use napi::{Error, Result};
use napi_derive::napi;
use serde::{Deserialize, Serialize};

/// Default context cap when `max_position_embeddings` is unset or larger than
/// what a single runtime sequence reserves without explicit opt-in.
pub const DEFAULT_CONTEXT_CAP: usize = 1_048_576;

/// Default paged KV page size (tokens per block) for NemoChonk DSA layers.
pub const NEMOCHONK_PAGE_TOKENS: u32 = 32;

/// Mixer sublayer kind inside a NemoChonk decoder block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MixerKind {
    /// Gated DeltaProduct linear attention (`M`).
    Gdp,
    /// DeepSeek Sparse Attention MQA (`*`).
    Dsa,
}

/// Feed-forward sublayer kind inside a NemoChonk decoder block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FfnKind {
    /// No FFN after this mixer (mixer followed directly by another mixer).
    None,
    /// Dense clamped squared-ReLU FFN (`-`).
    Dense,
    /// Latent shortcut MXFP4 MoE + shared clamped squared-ReLU FFN (`E`).
    Moe,
}

/// Indexer mode for a block's mixer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DsaMode {
    /// Not a DSA block or DSA disabled (dense causal MQA).
    Off,
    /// Owns a Lightning Indexer and computes top-k token indices.
    Full,
    /// Reuses the top-k token indices produced by `anchor_dsa_idx`.
    Shared { anchor_dsa_idx: usize },
}

/// Resolved per-block architecture specification produced by [`parse_hybrid_pattern`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockSpec {
    /// 0-based decoder block index (`0..num_blocks`).
    pub block_idx: usize,
    /// Mixer kind (`Gdp` or `Dsa`).
    pub mixer: MixerKind,
    /// FFN kind (`None`, `Dense`, or `Moe`).
    pub ffn: FfnKind,
    /// 0-based sublayer index of the mixer in `hybrid_layer_pattern`.
    pub mixer_sublayer: usize,
    /// 0-based sublayer index of the FFN in `hybrid_layer_pattern` (if any).
    pub ffn_sublayer: Option<usize>,
    /// Dense 0-based GDP state index (`0..num_gdp_layers`) for GDP blocks.
    pub gdp_layer_idx: Option<usize>,
    /// Dense 0-based DSA KV-cache layer index (`0..num_dsa_layers`) for DSA blocks.
    pub dsa_layer_idx: Option<usize>,
    /// DSA indexer mode (`Off`, `Full`, or `Shared { anchor_dsa_idx }`).
    pub dsa_mode: DsaMode,
}

impl BlockSpec {
    #[inline]
    pub fn has_indexer(&self) -> bool {
        matches!(self.dsa_mode, DsaMode::Full)
    }

    #[inline]
    pub fn uses_sparse(&self) -> bool {
        matches!(self.dsa_mode, DsaMode::Full | DsaMode::Shared { .. })
    }
}

/// Decay activation parameters for Gated DeltaProduct (GDP).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GdpDecayConfig {
    #[serde(default = "default_softplus")]
    pub activation: String,
    #[serde(default)]
    pub lower_bound: Option<f32>,
}

impl Default for GdpDecayConfig {
    fn default() -> Self {
        Self {
            activation: default_softplus(),
            lower_bound: None,
        }
    }
}

/// Gated DeltaProduct (GDP) linear attention configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GdpConfig {
    pub n_qk_heads: usize,
    pub n_v_heads: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    #[serde(default = "default_conv_kernel")]
    pub conv_kernel_size: usize,
    #[serde(default = "default_mamba2")]
    pub output_gate: String,
    #[serde(default)]
    pub decay: GdpDecayConfig,
    #[serde(default = "default_num_householder")]
    pub num_householder: usize,
}

impl GdpConfig {
    /// Total depthwise conv1d channels: `H * (d_k + n_H * d_k + n_H * d_v)`.
    #[inline]
    pub fn conv_channels(&self) -> usize {
        self.n_qk_heads
            * (self.qk_head_dim
                + self.num_householder * self.qk_head_dim
                + self.num_householder * self.v_head_dim)
    }

    /// Total fused `wqkv_gate` output width: `conv_channels + H * d_v`.
    #[inline]
    pub fn qkv_gate_dim(&self) -> usize {
        self.conv_channels() + self.n_v_heads * self.v_head_dim
    }

    /// Total fused `w_decay_beta` output width: `H * (1 + n_H)`.
    #[inline]
    pub fn decay_beta_dim(&self) -> usize {
        self.n_qk_heads * (1 + self.num_householder)
    }

    /// Finite lower bound passed to Metal GDP kernels (`-1.0e9` when unbounded,
    /// since `exp(-104.0f32) == 0.0` and the Metal C++ gate requires `isfinite`).
    #[inline]
    pub fn kernel_decay_lower_bound(&self) -> f32 {
        self.decay.lower_bound.unwrap_or(-1.0e9_f32)
    }
}

/// DeepSeek Sparse Attention (DSA) MQA + Lightning Indexer configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DsaConfig {
    pub topk: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    #[serde(default)]
    pub rope_head_dim: usize,
    #[serde(default = "default_true")]
    pub match_nope: bool,
    #[serde(default)]
    pub ssmax_scaling: bool,
    #[serde(default = "default_indexer_norm_eps")]
    pub norm_eps: f32,
    #[serde(default)]
    pub sharing: Option<String>,
    #[serde(default = "default_true")]
    pub fp8_indexer: bool,
    #[serde(default)]
    pub fp8_kv_cache: bool,
}

impl DsaConfig {
    /// Lightning Indexer score scale: `(head_dim * n_heads)^(-0.5)`.
    #[inline]
    pub fn indexer_weight_scale(&self) -> f32 {
        ((self.head_dim * self.n_heads) as f32).sqrt().recip()
    }
}

/// Latent shortcut MXFP4 MoE + shared expert configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoeConfig {
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default = "default_one")]
    pub num_expert_groups: usize,
    #[serde(default = "default_one")]
    pub num_expert_groups_per_tok: usize,
    #[serde(default = "default_one_f32")]
    pub routed_scale: f32,
    pub expert_hidden_dim: usize,
    #[serde(default = "default_one")]
    pub num_shared_experts: usize,
    pub expert_latent_dim: usize,
    #[serde(default = "default_true")]
    pub expert_latent_rms_norm: bool,
    #[serde(default = "default_true")]
    pub shortcut_moe_pos1: bool,
    #[serde(default)]
    pub experts_fake_quant: Option<String>,
    #[serde(default = "default_renorm_strategy")]
    pub renorm_strategy: String,
    #[serde(default = "default_true")]
    pub use_load_balancing_bias: bool,
    #[serde(default = "default_score_space")]
    pub router_bias_space: String,
}

impl MoeConfig {
    /// `true` when `router_biases` is added to raw logits (`"logit"`, e.g. Flash),
    /// `false` when added to `sigmoid(logits)` (`"score"`, e.g. Nano).
    #[inline]
    pub fn bias_in_logit_space(&self) -> bool {
        self.router_bias_space == "logit"
    }
}

/// Wide-residual retention schedule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WideResidualRetentionConfig {
    #[serde(default = "default_retention_init")]
    pub init: f32,
    #[serde(default = "default_max_forget")]
    pub max_forget: f32,
}

impl Default for WideResidualRetentionConfig {
    fn default() -> Self {
        Self {
            init: default_retention_init(),
            max_forget: default_max_forget(),
        }
    }
}

/// Wide-residual multi-stream parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WideResidualConfig {
    #[serde(default = "default_num_residuals")]
    pub num_residuals: usize,
    #[serde(default)]
    pub wide_embedding: bool,
    #[serde(default = "default_write_init_scale")]
    pub write_init_scale: f32,
    #[serde(default)]
    pub retention: WideResidualRetentionConfig,
}

impl Default for WideResidualConfig {
    fn default() -> Self {
        Self {
            num_residuals: default_num_residuals(),
            wide_embedding: false,
            write_init_scale: default_write_init_scale(),
            retention: WideResidualRetentionConfig::default(),
        }
    }
}

/// Top-level `residual` object in `params.json`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ResidualConfig {
    #[serde(default)]
    pub residual_discount: Option<f32>,
    #[serde(default)]
    pub wide_residual: WideResidualConfig,
}

/// Pixtral vision encoder + patch merger + vision-language adapter configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionEncoderConfig {
    #[serde(default = "default_image_token_id")]
    pub image_token_id: u32,
    #[serde(default = "default_image_break_token_id")]
    pub image_break_token_id: u32,
    #[serde(default = "default_image_end_token_id")]
    pub image_end_token_id: u32,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_mm_projector_id")]
    pub mm_projector_id: String,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: usize,
    pub hidden_size: usize,
    #[serde(default = "default_num_channels")]
    pub num_channels: usize,
    #[serde(default = "default_max_image_size")]
    pub image_size: usize,
    #[serde(default = "default_max_image_size")]
    pub max_image_size: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_true")]
    pub add_pre_mm_projector_layer_norm: bool,
    #[serde(default)]
    pub adapter_bias: bool,
    #[serde(default = "default_true")]
    pub projector_gelu_tanh_approximate: bool,
}

impl VisionEncoderConfig {
    #[inline]
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads.max(1)
    }

    /// Compute the merged image token grid `(width_tokens, height_tokens)` for an
    /// image of pixel dimensions `(width, height)`, matching `mistral-common`.
    pub fn image_grid_size(&self, width: u32, height: u32) -> Result<(usize, usize)> {
        if width == 0 || height == 0 {
            return Err(Error::from_reason(format!(
                "VisionEncoderConfig::image_grid_size: dimensions must be > 0, got ({width}, {height})"
            )));
        }
        let max_dim = self.max_image_size as f64;
        let mut w = width as usize;
        let mut h = height as usize;
        let ratio = (h as f64 / max_dim).max(w as f64 / max_dim);
        if ratio > 1.0 {
            w = ((w as f64 / ratio).round_ties_even() as usize).max(1);
            h = ((h as f64 / ratio).round_ties_even() as usize).max(1);
        }
        let divisor = self.patch_size * self.spatial_merge_size;
        if divisor == 0 {
            return Err(Error::from_reason(
                "VisionEncoderConfig: patch_size * spatial_merge_size must be > 0",
            ));
        }
        let width_tokens = (w - 1) / divisor + 1;
        let height_tokens = (h - 1) / divisor + 1;
        Ok((width_tokens, height_tokens))
    }

    /// Target resized pixel dimensions `(new_width, new_height)`.
    pub fn resized_pixel_size(&self, width: u32, height: u32) -> Result<(usize, usize)> {
        let (wt, ht) = self.image_grid_size(width, height)?;
        let stride = self.patch_size * self.spatial_merge_size;
        Ok((wt * stride, ht * stride))
    }
}

/// Multi-Token Prediction (MTP) drafter configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MtpConfig {
    #[serde(default = "default_one")]
    pub n_layers: usize,
    #[serde(default = "default_mtp_depth")]
    pub depth: usize,
    #[serde(default)]
    pub target_activation_layers: Option<String>,
    #[serde(default = "default_megatron")]
    pub norm_strategy: String,
    #[serde(default = "default_true")]
    pub is_moe: bool,
    #[serde(default)]
    pub nope: Option<String>,
    #[serde(default = "default_true")]
    pub shortcut_moe: bool,
    #[serde(default)]
    pub dsa: Option<DsaConfig>,
}

/// Checkpoint quantization metadata (e.g., MXFP8 block scales on trunk projections).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct QuantizationConfig {
    #[serde(default)]
    pub qscheme_act: Option<String>,
    #[serde(default)]
    pub qformat_weight: Option<String>,
    #[serde(default)]
    pub qdynamic_act: Option<bool>,
    #[serde(default)]
    pub qscheme_weight: Option<String>,
    #[serde(default)]
    pub use_ue8m0_for_qscales: Option<bool>,
    #[serde(default)]
    pub block_size_out: Option<usize>,
    #[serde(default)]
    pub block_size_in: Option<usize>,
    #[serde(default)]
    pub quantize_kv_a: Option<bool>,
    #[serde(default)]
    pub qformat_act: Option<String>,
    #[serde(default)]
    pub quantize_attn_projections: Option<bool>,
    #[serde(default)]
    pub quantize_indexer_q_projection: Option<bool>,
}

/// Checkpoint conversion flags.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ConvertedConfig {
    #[serde(rename = "PackMxfp4RoutedExperts", default)]
    pub pack_mxfp4_routed_experts: bool,
}

/// Complete Mistral 5 / NemoChonk model configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NemoChonkConfig {
    pub dim: usize,
    pub n_layers: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f32,
    pub vocab_size: usize,
    #[serde(default)]
    pub tied_embeddings: bool,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub nope: Option<String>,
    pub hybrid_layer_pattern: String,
    #[serde(default = "default_megatron")]
    pub layer_naming_convention: String,
    #[serde(default = "default_squared_relu")]
    pub ffn_type: String,
    #[serde(default = "default_clamp_scale")]
    pub squared_relu_tanh_clamp_scale: f32,
    #[serde(default = "default_true")]
    pub unemb_logits_in_fp32: bool,
    #[serde(default)]
    pub residual_in_fp32: bool,
    #[serde(default)]
    pub dsa: Option<DsaConfig>,
    #[serde(default)]
    pub moe: Option<MoeConfig>,
    pub gdp: GdpConfig,
    #[serde(default)]
    pub residual: ResidualConfig,
    #[serde(default)]
    pub vision_encoder: Option<VisionEncoderConfig>,
    #[serde(default)]
    pub mtp: Option<MtpConfig>,
    #[serde(default)]
    pub quantization: Option<QuantizationConfig>,
    #[serde(default)]
    pub converted: Option<ConvertedConfig>,
    /// Pre-parsed block specs (not serialized; populated during load/parse).
    #[serde(skip)]
    pub blocks: Vec<BlockSpec>,
}

fn default_softplus() -> String {
    "softplus".to_string()
}
fn default_conv_kernel() -> usize {
    4
}
fn default_mamba2() -> String {
    "mamba2".to_string()
}
fn default_num_householder() -> usize {
    3
}
fn default_true() -> bool {
    true
}
fn default_indexer_norm_eps() -> f32 {
    1e-6
}
fn default_one() -> usize {
    1
}
fn default_one_f32() -> f32 {
    1.0
}
fn default_renorm_strategy() -> String {
    "NORMALIZED_SIGMOID".to_string()
}
fn default_score_space() -> String {
    "score".to_string()
}
fn default_retention_init() -> f32 {
    0.999
}
fn default_max_forget() -> f32 {
    0.1
}
fn default_num_residuals() -> usize {
    3
}
fn default_write_init_scale() -> f32 {
    0.01
}
fn default_image_token_id() -> u32 {
    10
}
fn default_image_break_token_id() -> u32 {
    12
}
fn default_image_end_token_id() -> u32 {
    13
}
fn default_mm_projector_id() -> String {
    "patch_merge".to_string()
}
fn default_spatial_merge_size() -> usize {
    2
}
fn default_num_channels() -> usize {
    3
}
fn default_max_image_size() -> usize {
    1540
}
fn default_patch_size() -> usize {
    14
}
fn default_rope_theta() -> f64 {
    10_000.0
}
fn default_mtp_depth() -> usize {
    3
}
fn default_megatron() -> String {
    "megatron".to_string()
}
fn default_norm_eps() -> f32 {
    1e-5
}
fn default_max_pos() -> usize {
    131_072
}
fn default_squared_relu() -> String {
    "squared_relu".to_string()
}
fn default_clamp_scale() -> f32 {
    16.0
}

/// Parse a Mistral 5 / NemoChonk `hybrid_layer_pattern` string and optional
/// comma-separated `dsa.sharing` string into ordered [`BlockSpec`] entries.
///
/// Pattern grammar:
/// - `M` starts a GDP linear-attention block.
/// - `*` starts a DSA sparse-MQA attention block.
/// - An immediately following `-` attaches a Dense FFN to that block.
/// - An immediately following `E` attaches a Latent Shortcut MoE to that block.
/// - A mixer followed by another mixer (or end of string) has `FfnKind::None`.
///
/// `dsa_sharing` may be:
/// - `None`: every `*` block gets `DsaMode::Full`, every `M` gets `DsaMode::Off`.
/// - Comma-separated list of `"off" | "full" | "shared"` (or HF shorthand
///   `"D" | "F" | "S"`) of length `pattern.len()` (sublayer-indexed),
///   length `blocks.len()` (block-indexed), or a shorter cyclic period expanded
///   to `pattern.len()` matching vLLM `_expand_ml5_layer_pattern`.
pub fn parse_hybrid_pattern(pattern: &str, dsa_sharing: Option<&str>) -> Result<Vec<BlockSpec>> {
    if pattern.is_empty() {
        return Err(Error::from_reason("hybrid_layer_pattern must not be empty"));
    }

    let bytes = pattern.as_bytes();
    let mut blocks: Vec<BlockSpec> = Vec::new();
    let mut gdp_count = 0usize;
    let mut dsa_count = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        let ch = bytes[i] as char;
        let (mixer, gdp_layer_idx, dsa_layer_idx) = match ch {
            'M' => {
                let idx = gdp_count;
                gdp_count += 1;
                (MixerKind::Gdp, Some(idx), None)
            }
            '*' => {
                let idx = dsa_count;
                dsa_count += 1;
                (MixerKind::Dsa, None, Some(idx))
            }
            other => {
                return Err(Error::from_reason(format!(
                    "Unexpected symbol {other:?} at position {i} of hybrid_layer_pattern: \
                     expected mixer 'M' or '*'"
                )));
            }
        };
        let mixer_sublayer = i;
        let (ffn, ffn_sublayer, step) = if i + 1 < bytes.len() {
            match bytes[i + 1] as char {
                '-' => (FfnKind::Dense, Some(i + 1), 2),
                'E' => (FfnKind::Moe, Some(i + 1), 2),
                'M' | '*' => (FfnKind::None, None, 1),
                other => {
                    return Err(Error::from_reason(format!(
                        "Unexpected symbol {other:?} at position {} of hybrid_layer_pattern",
                        i + 1
                    )));
                }
            }
        } else {
            (FfnKind::None, None, 1)
        };

        let block_idx = blocks.len();
        blocks.push(BlockSpec {
            block_idx,
            mixer,
            ffn,
            mixer_sublayer,
            ffn_sublayer,
            gdp_layer_idx,
            dsa_layer_idx,
            dsa_mode: if mixer == MixerKind::Dsa {
                DsaMode::Full
            } else {
                DsaMode::Off
            },
        });
        i += step;
    }

    if let Some(raw_sharing) = dsa_sharing {
        let tokens: Vec<&str> = raw_sharing
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if tokens.is_empty() {
            return Err(Error::from_reason(
                "dsa.sharing must not be empty when specified",
            ));
        }

        // Resolve per-block sharing labels:
        // - If len == blocks.len() (and != pattern.len()), treat as block-indexed.
        // - Otherwise expand cyclically to pattern.len() and index by mixer_sublayer.
        let per_block_tokens: Vec<&str> =
            if tokens.len() == blocks.len() && tokens.len() != bytes.len() {
                tokens
            } else {
                blocks
                    .iter()
                    .map(|b| tokens[b.mixer_sublayer % tokens.len()])
                    .collect()
            };

        let mut last_full_dsa_idx: Option<usize> = None;
        for (block, mode_str) in blocks.iter_mut().zip(per_block_tokens) {
            let normalized = mode_str.to_ascii_lowercase();
            match (block.mixer, normalized.as_str()) {
                (MixerKind::Gdp, "off" | "d") => {
                    block.dsa_mode = DsaMode::Off;
                }
                (MixerKind::Gdp, other) => {
                    return Err(Error::from_reason(format!(
                        "GDP block {} (sublayer {}) has invalid dsa.sharing mode {other:?}",
                        block.block_idx, block.mixer_sublayer
                    )));
                }
                (MixerKind::Dsa, "off" | "d") => {
                    block.dsa_mode = DsaMode::Off;
                }
                (MixerKind::Dsa, "full" | "f") => {
                    block.dsa_mode = DsaMode::Full;
                    last_full_dsa_idx = block.dsa_layer_idx;
                }
                (MixerKind::Dsa, "shared" | "s") => {
                    let anchor = last_full_dsa_idx.ok_or_else(|| {
                        Error::from_reason(format!(
                            "DSA block {} (sublayer {}) specifies 'shared' before any 'full' DSA block",
                            block.block_idx, block.mixer_sublayer
                        ))
                    })?;
                    block.dsa_mode = DsaMode::Shared {
                        anchor_dsa_idx: anchor,
                    };
                }
                (MixerKind::Dsa, other) => {
                    return Err(Error::from_reason(format!(
                        "DSA block {} (sublayer {}) has unrecognized dsa.sharing mode {other:?}",
                        block.block_idx, block.mixer_sublayer
                    )));
                }
            }
        }
    }

    Ok(blocks)
}

impl NemoChonkConfig {
    /// Parse either native Mistral `params.json` or HF-style `config.json` from JSON bytes.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let value: serde_json::Value = serde_json::from_slice(bytes).map_err(|e| {
            Error::from_reason(format!("Failed to parse NemoChonk JSON config: {e}"))
        })?;
        Self::from_json_value(&value)
    }

    /// Parse either native Mistral `params.json` or HF-style `config.json` from a JSON value.
    pub fn from_json_value(raw: &serde_json::Value) -> Result<Self> {
        let mut cfg = if raw.get("dim").is_some() && raw.get("hybrid_layer_pattern").is_some() {
            Self::from_mistral_params_value(raw)?
        } else {
            Self::from_hf_config_value(raw)?
        };
        cfg.finalize_and_validate()?;
        Ok(cfg)
    }

    fn from_mistral_params_value(raw: &serde_json::Value) -> Result<Self> {
        let mut cfg: Self = serde_json::from_value(raw.clone()).map_err(|e| {
            Error::from_reason(format!("Invalid Mistral params.json for NemoChonk: {e}"))
        })?;
        // Honor `max_seq_len` if `max_position_embeddings` was absent or smaller.
        if let Some(max_seq) = raw.get("max_seq_len").and_then(|v| v.as_u64()) {
            let max_seq_u = usize::try_from(max_seq).unwrap_or(usize::MAX);
            if raw.get("max_position_embeddings").is_none()
                || max_seq_u > cfg.max_position_embeddings
            {
                cfg.max_position_embeddings = max_seq_u;
            }
        }
        Ok(cfg)
    }

    fn from_hf_config_value(raw: &serde_json::Value) -> Result<Self> {
        let top_model_type = raw.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
        let text = raw.get("text_config").unwrap_or(raw);
        let text_model_type = text
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or(top_model_type);

        let recognized =
            matches!(
                top_model_type,
                "nemochonk" | "mistral5" | "mistral_large5" | "mistral_large5_vl" | "pixtral"
            ) || matches!(text_model_type, "nemochonk" | "mistral5" | "mistral_large5");
        if !recognized {
            return Err(Error::from_reason(format!(
                "Unrecognized NemoChonk config model_type={top_model_type:?} / text_model_type={text_model_type:?}"
            )));
        }

        // If `text_config` itself is native Mistral `params.json` format, parse directly.
        if text.get("dim").is_some() && text.get("hybrid_layer_pattern").is_some() {
            let mut cfg = Self::from_mistral_params_value(text)?;
            if cfg.vision_encoder.is_none()
                && let Some(vc) = raw
                    .get("vision_config")
                    .or_else(|| raw.get("vision_encoder"))
            {
                cfg.vision_encoder = parse_hf_vision_config(vc, raw)?;
            }
            return Ok(cfg);
        }

        let get_usize = |obj: &serde_json::Value, key: &str| -> Result<usize> {
            obj.get(key)
                .and_then(|v| v.as_u64())
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| Error::from_reason(format!("HF NemoChonk config missing {key}")))
        };
        let opt_usize = |obj: &serde_json::Value, key: &str| -> Option<usize> {
            obj.get(key)
                .and_then(|v| v.as_u64())
                .and_then(|v| usize::try_from(v).ok())
        };
        let opt_f32 = |obj: &serde_json::Value, key: &str| -> Option<f32> {
            obj.get(key).and_then(|v| v.as_f64()).map(|v| v as f32)
        };

        let dim = get_usize(text, "hidden_size")?;
        let n_heads = get_usize(text, "num_attention_heads")?;
        let n_kv_heads = opt_usize(text, "num_key_value_heads").unwrap_or(1);
        let head_dim = opt_usize(text, "head_dim").unwrap_or(dim / n_heads.max(1));
        let hidden_dim = get_usize(text, "intermediate_size")?;
        let vocab_size = get_usize(text, "vocab_size")?;
        let norm_eps = opt_f32(text, "rms_norm_eps")
            .or_else(|| opt_f32(text, "norm_eps"))
            .unwrap_or(1e-5);
        let tied_embeddings = text
            .get("tie_word_embeddings")
            .or_else(|| text.get("tied_embeddings"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let max_position_embeddings = opt_usize(text, "max_position_embeddings")
            .or_else(|| opt_usize(text, "max_seq_len"))
            .unwrap_or(default_max_pos());
        let clamp_scale = opt_f32(text, "activation_tanh_clamp_scale")
            .or_else(|| opt_f32(text, "squared_relu_tanh_clamp_scale"))
            .unwrap_or(default_clamp_scale());
        let unemb_logits_in_fp32 = text
            .get("unemb_logits_in_fp32")
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| {
                text.get("head_dtype")
                    .and_then(|v| v.as_str())
                    .is_none_or(|d| d == "float32" || d == "fp32")
            });
        let residual_in_fp32 = text
            .get("residual_in_fp32")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let hybrid_layer_pattern =
            if let Some(p) = text.get("hybrid_layer_pattern").and_then(|v| v.as_str()) {
                p.to_string()
            } else {
                reconstruct_pattern_from_hf_arrays(text)?
            };
        let n_layers = opt_usize(text, "n_layers").unwrap_or(hybrid_layer_pattern.len());

        let gdp = if let Some(gdp_val) = text.get("gdp") {
            serde_json::from_value(gdp_val.clone())
                .map_err(|e| Error::from_reason(format!("Invalid HF gdp config: {e}")))?
        } else {
            let n_qk_heads = get_usize(text, "linear_num_key_heads")?;
            let n_v_heads = opt_usize(text, "linear_num_value_heads").unwrap_or(n_qk_heads);
            let qk_head_dim = get_usize(text, "linear_key_head_dim")?;
            let v_head_dim = get_usize(text, "linear_value_head_dim")?;
            let conv_kernel_size = opt_usize(text, "linear_conv_kernel_dim").unwrap_or(4);
            let num_householder = opt_usize(text, "linear_num_householder").unwrap_or(3);
            let lower_bound = opt_f32(text, "linear_decay_lower_bound");
            GdpConfig {
                n_qk_heads,
                n_v_heads,
                qk_head_dim,
                v_head_dim,
                conv_kernel_size,
                output_gate: default_mamba2(),
                decay: GdpDecayConfig {
                    activation: default_softplus(),
                    lower_bound,
                },
                num_householder,
            }
        };

        let residual = if let Some(res_val) = text.get("residual") {
            serde_json::from_value(res_val.clone())
                .map_err(|e| Error::from_reason(format!("Invalid HF residual config: {e}")))?
        } else {
            let num_residuals = opt_usize(text, "num_residual_streams").unwrap_or(3);
            let max_forget = opt_f32(text, "wide_residual_max_forget").unwrap_or(0.1);
            ResidualConfig {
                residual_discount: None,
                wide_residual: WideResidualConfig {
                    num_residuals,
                    wide_embedding: false,
                    write_init_scale: default_write_init_scale(),
                    retention: WideResidualRetentionConfig {
                        init: default_retention_init(),
                        max_forget,
                    },
                },
            }
        };

        let moe = if let Some(moe_val) = text.get("moe") {
            if moe_val.is_null() {
                None
            } else {
                Some(
                    serde_json::from_value(moe_val.clone())
                        .map_err(|e| Error::from_reason(format!("Invalid HF moe config: {e}")))?,
                )
            }
        } else if let Some(num_experts) =
            opt_usize(text, "n_routed_experts").or_else(|| opt_usize(text, "num_experts"))
        {
            Some(MoeConfig {
                num_experts,
                num_experts_per_tok: get_usize(text, "num_experts_per_tok")?,
                num_expert_groups: opt_usize(text, "n_group").unwrap_or(1),
                num_expert_groups_per_tok: opt_usize(text, "topk_group").unwrap_or(1),
                routed_scale: opt_f32(text, "routed_scaling_factor")
                    .or_else(|| opt_f32(text, "routed_scale"))
                    .unwrap_or(1.0),
                expert_hidden_dim: get_usize(text, "moe_intermediate_size")?,
                num_shared_experts: opt_usize(text, "n_shared_experts").unwrap_or(1),
                expert_latent_dim: get_usize(text, "moe_latent_size")?,
                expert_latent_rms_norm: true,
                shortcut_moe_pos1: true,
                experts_fake_quant: text
                    .get("experts_fake_quant")
                    .and_then(|v| v.as_str())
                    .map(String::from),
                renorm_strategy: default_renorm_strategy(),
                use_load_balancing_bias: text
                    .get("use_load_balancing_bias")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
                router_bias_space: text
                    .get("router_bias_space")
                    .and_then(|v| v.as_str())
                    .unwrap_or("score")
                    .to_string(),
            })
        } else {
            None
        };

        let dsa = if let Some(dsa_val) = text.get("dsa") {
            if dsa_val.is_null() {
                None
            } else {
                Some(
                    serde_json::from_value(dsa_val.clone())
                        .map_err(|e| Error::from_reason(format!("Invalid HF dsa config: {e}")))?,
                )
            }
        } else if let Some(topk) = opt_usize(text, "index_topk") {
            let sharing = text
                .get("index_topk_pattern")
                .or_else(|| text.get("index_sharing"))
                .and_then(|v| match v {
                    serde_json::Value::String(s) => Some(s.clone()),
                    serde_json::Value::Array(arr) => {
                        let joined: Vec<&str> = arr.iter().filter_map(|x| x.as_str()).collect();
                        if joined.is_empty() {
                            None
                        } else {
                            Some(joined.join(","))
                        }
                    }
                    _ => None,
                });
            Some(DsaConfig {
                topk,
                n_heads: get_usize(text, "index_n_heads")?,
                head_dim: get_usize(text, "index_head_dim")?,
                rope_head_dim: opt_usize(text, "rope_head_dim").unwrap_or(0),
                match_nope: true,
                ssmax_scaling: text
                    .get("indexer_ssmax_scaling")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                norm_eps: opt_f32(text, "indexer_norm_eps").unwrap_or(1e-6),
                sharing,
                fp8_indexer: text
                    .get("dsa_fp8_indexer")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
                fp8_kv_cache: text
                    .get("dsa_fp8_kv_cache")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
            })
        } else {
            None
        };

        let mtp = if let Some(mtp_val) = text.get("mtp").or_else(|| text.get("mtp_config")) {
            if mtp_val.is_null() {
                None
            } else {
                Some(
                    serde_json::from_value(mtp_val.clone())
                        .map_err(|e| Error::from_reason(format!("Invalid HF mtp config: {e}")))?,
                )
            }
        } else {
            None
        };

        let vision_encoder = if let Some(vc) = raw
            .get("vision_encoder")
            .or_else(|| raw.get("vision_config"))
            .or_else(|| text.get("vision_encoder"))
        {
            parse_hf_vision_config(vc, raw)?
        } else {
            None
        };

        Ok(Self {
            dim,
            n_layers,
            head_dim,
            hidden_dim,
            n_heads,
            n_kv_heads,
            rope_theta: text
                .get("rope_theta")
                .and_then(|v| v.as_f64())
                .unwrap_or(default_rope_theta()),
            norm_eps,
            vocab_size,
            tied_embeddings,
            max_position_embeddings,
            nope: text
                .get("nope")
                .and_then(|v| v.as_str())
                .map(String::from)
                .or_else(|| Some("nope".to_string())),
            hybrid_layer_pattern,
            layer_naming_convention: text
                .get("layer_naming_convention")
                .and_then(|v| v.as_str())
                .unwrap_or("megatron")
                .to_string(),
            ffn_type: text
                .get("ffn_type")
                .and_then(|v| v.as_str())
                .unwrap_or("squared_relu")
                .to_string(),
            squared_relu_tanh_clamp_scale: clamp_scale,
            unemb_logits_in_fp32,
            residual_in_fp32,
            dsa,
            moe,
            gdp,
            residual,
            vision_encoder,
            mtp,
            quantization: None,
            converted: None,
            blocks: Vec::new(),
        })
    }

    /// Populate `self.blocks` from `hybrid_layer_pattern` and validate architecture invariants.
    pub fn finalize_and_validate(&mut self) -> Result<()> {
        let sharing = self.dsa.as_ref().and_then(|d| d.sharing.as_deref());
        let blocks = parse_hybrid_pattern(&self.hybrid_layer_pattern, sharing)?;
        if self.n_layers != self.hybrid_layer_pattern.len() && self.n_layers != blocks.len() {
            return Err(Error::from_reason(format!(
                "NemoChonkConfig: n_layers ({}) matches neither pattern len ({}) nor block count ({})",
                self.n_layers,
                self.hybrid_layer_pattern.len(),
                blocks.len()
            )));
        }
        if self.dim == 0
            || self.n_heads == 0
            || self.n_kv_heads == 0
            || self.head_dim == 0
            || self.vocab_size == 0
        {
            return Err(Error::from_reason(
                "NemoChonkConfig: dim, n_heads, n_kv_heads, head_dim, and vocab_size must be > 0",
            ));
        }
        if self.n_kv_heads != 1 {
            return Err(Error::from_reason(format!(
                "NemoChonkConfig: DSA MQA requires n_kv_heads == 1, got {}",
                self.n_kv_heads
            )));
        }
        if self.gdp.n_qk_heads == 0 || self.gdp.n_qk_heads != self.gdp.n_v_heads {
            return Err(Error::from_reason(format!(
                "NemoChonkConfig: GDP requires n_qk_heads == n_v_heads > 0, got {}/{}",
                self.gdp.n_qk_heads, self.gdp.n_v_heads
            )));
        }
        if self.gdp.conv_kernel_size != 4 {
            return Err(Error::from_reason(format!(
                "NemoChonkConfig: GDP requires conv_kernel_size == 4, got {}",
                self.gdp.conv_kernel_size
            )));
        }
        if self.gdp.num_householder == 0 || self.gdp.num_householder > 8 {
            return Err(Error::from_reason(format!(
                "NemoChonkConfig: GDP num_householder must be in 1..=8, got {}",
                self.gdp.num_householder
            )));
        }
        if self.residual.wide_residual.num_residuals == 0 {
            return Err(Error::from_reason(
                "NemoChonkConfig: wide_residual.num_residuals must be > 0",
            ));
        }
        if !self.squared_relu_tanh_clamp_scale.is_finite()
            || self.squared_relu_tanh_clamp_scale <= 0.0
        {
            return Err(Error::from_reason(
                "NemoChonkConfig: squared_relu_tanh_clamp_scale must be finite and > 0",
            ));
        }
        if blocks.iter().any(|b| b.ffn == FfnKind::Moe) && self.moe.is_none() {
            return Err(Error::from_reason(
                "NemoChonkConfig: hybrid_layer_pattern contains 'E' (MoE) but moe config is missing",
            ));
        }
        if let Some(ref moe) = self.moe {
            if moe.num_experts == 0
                || moe.num_experts_per_tok == 0
                || moe.num_experts_per_tok > moe.num_experts
                || moe.expert_latent_dim == 0
                || moe.expert_hidden_dim == 0
            {
                return Err(Error::from_reason(
                    "NemoChonkConfig: invalid MoE dimensions or top-k count",
                ));
            }
            if !matches!(moe.router_bias_space.as_str(), "score" | "logit") {
                return Err(Error::from_reason(format!(
                    "NemoChonkConfig: unsupported router_bias_space {:?} (expected 'score' or 'logit')",
                    moe.router_bias_space
                )));
            }
        }
        self.blocks = blocks;
        Ok(())
    }

    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    #[inline]
    pub fn num_gdp_layers(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| b.mixer == MixerKind::Gdp)
            .count()
    }

    #[inline]
    pub fn num_dsa_layers(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| b.mixer == MixerKind::Dsa)
            .count()
    }

    #[inline]
    pub fn num_dense_ffn_layers(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| b.ffn == FfnKind::Dense)
            .count()
    }

    #[inline]
    pub fn num_moe_layers(&self) -> usize {
        self.blocks.iter().filter(|b| b.ffn == FfnKind::Moe).count()
    }

    #[inline]
    pub fn num_residual_streams(&self) -> usize {
        self.residual.wide_residual.num_residuals
    }

    #[inline]
    pub fn wide_max_forget(&self) -> f32 {
        self.residual.wide_residual.retention.max_forget
    }

    #[inline]
    pub fn dsa_topk(&self) -> usize {
        self.dsa.as_ref().map_or(usize::MAX, |d| d.topk)
    }

    #[inline]
    pub fn dsa_index_dim(&self) -> usize {
        self.dsa.as_ref().map_or(128, |d| d.head_dim)
    }

    #[inline]
    pub fn attention_scale(&self) -> f32 {
        (self.head_dim as f32).sqrt().recip()
    }
}

fn reconstruct_pattern_from_hf_arrays(text: &serde_json::Value) -> Result<String> {
    let layer_types = text
        .get("layer_types")
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            Error::from_reason("HF NemoChonk config requires hybrid_layer_pattern or layer_types")
        })?;
    let ffn_types = text
        .get("ffn_layer_types")
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            Error::from_reason(
                "HF NemoChonk config requires hybrid_layer_pattern or ffn_layer_types",
            )
        })?;
    if layer_types.len() != ffn_types.len() || layer_types.is_empty() {
        return Err(Error::from_reason(
            "HF NemoChonk config layer_types and ffn_layer_types must be non-empty and equal length",
        ));
    }
    let mut out = String::with_capacity(layer_types.len() * 2);
    for (lt, ft) in layer_types.iter().zip(ffn_types.iter()) {
        match lt.as_str() {
            Some("linear_attention") => out.push('M'),
            Some("full_attention") => out.push('*'),
            other => {
                return Err(Error::from_reason(format!(
                    "Unsupported layer_types entry {other:?}"
                )));
            }
        }
        match ft.as_str() {
            Some("none") => {}
            Some("dense") => out.push('-'),
            Some("moe") => out.push('E'),
            other => {
                return Err(Error::from_reason(format!(
                    "Unsupported ffn_layer_types entry {other:?}"
                )));
            }
        }
    }
    Ok(out)
}

fn parse_hf_vision_config(
    vc: &serde_json::Value,
    root: &serde_json::Value,
) -> Result<Option<VisionEncoderConfig>> {
    if vc.is_null() {
        return Ok(None);
    }
    if let Ok(parsed) = serde_json::from_value::<VisionEncoderConfig>(vc.clone()) {
        return Ok(Some(parsed));
    }
    // Map HF Pixtral vision_config keys when native keys differ slightly.
    let mut obj = vc.as_object().cloned().ok_or_else(|| {
        Error::from_reason("vision_config / vision_encoder must be a JSON object")
    })?;
    if !obj.contains_key("image_token_id")
        && let Some(id) = root
            .get("image_token_index")
            .or_else(|| root.get("image_token_id"))
    {
        obj.insert("image_token_id".to_string(), id.clone());
    }
    if !obj.contains_key("spatial_merge_size")
        && let Some(sm) = root.get("spatial_merge_size")
    {
        obj.insert("spatial_merge_size".to_string(), sm.clone());
    }
    if !obj.contains_key("max_image_size")
        && let Some(sz) = obj.get("image_size").cloned()
    {
        obj.insert("max_image_size".to_string(), sz);
    }
    let parsed: VisionEncoderConfig = serde_json::from_value(serde_json::Value::Object(obj))
        .map_err(|e| Error::from_reason(format!("Invalid vision_config for NemoChonk: {e}")))?;
    Ok(Some(parsed))
}

/// Load [`NemoChonkConfig`] from a model directory, preferring native Mistral
/// `params.json` and falling back to HuggingFace `config.json`.
///
/// Returns `(config, config_file_path)`.
pub fn load_config_from_dir(model_dir: &Path) -> Result<(NemoChonkConfig, PathBuf)> {
    let params_path = model_dir.join("params.json");
    let config_path = model_dir.join("config.json");
    let chosen = if params_path.is_file() {
        params_path
    } else if config_path.is_file() {
        config_path
    } else {
        return Err(Error::from_reason(format!(
            "No params.json or config.json found in {}",
            model_dir.display()
        )));
    };
    let bytes = std::fs::read(&chosen).map_err(|e| {
        Error::from_reason(format!(
            "Failed to read NemoChonk config {}: {e}",
            chosen.display()
        ))
    })?;
    let cfg = NemoChonkConfig::from_json_bytes(&bytes)?;
    Ok((cfg, chosen))
}

/// Load-time options for NemoChonk models (exposed via NAPI).
#[napi(object)]
#[derive(Clone, Debug, Default)]
pub struct NemoChonkLoadOptions {
    /// Element format of DSA attention K/V pages: `'fp8'`, `'int8'`, or `'bf16'`
    /// (default: `'fp8'` on CUDA when `dsa.fp8_kv_cache` is set, `'int8'` on Metal/CUDA otherwise, `'bf16'` elsewhere).
    #[napi(ts_type = "'fp8' | 'int8' | 'bf16' | undefined")]
    pub kv_format: Option<String>,
    /// Optional Metal memory budget (`--max-memory`) in bytes.
    pub max_memory_bytes: Option<i64>,
    /// Context token limit (`--max-context`).
    pub max_context_tokens: Option<i64>,
    /// Keep prefix states persisted on SSD across restarts (`--no-persist-cache`).
    pub persist_paged_cache: Option<bool>,
    /// SSD prefix cache budget (`--max-cache-disk`: `'auto'`, byte count, or `'0'`).
    pub cache_disk: Option<String>,
    /// Persistent SSD prefix cache root directory (`--cache-dir`).
    pub cache_dir: Option<String>,
    /// Enable loading and using the built-in MTP drafter (`mtp_layers.0`). Default `true`.
    pub enable_mtp: Option<bool>,
    /// Load the Pixtral vision encoder weights eagerly (`false` skips loading vision). Default `true`.
    pub load_vision: Option<bool>,
}

/// Resolved runtime context limits for a loaded NemoChonk model.
#[napi(object)]
#[derive(Clone, Debug, PartialEq)]
pub struct NemoChonkContextLimits {
    pub effective_window_tokens: u32,
    pub paged_block_capacity: u32,
    pub paged_block_size: u32,
    pub trained_window_tokens: u32,
    pub rest_of_window_output_budget: bool,
    pub omitted_budget_is_rest_of_window: bool,
    #[napi(ts_type = "'fp8' | 'int8' | 'bf16'")]
    pub kv_format: String,
    pub has_mtp: bool,
    pub has_vision: bool,
    /// The model's `modelId` in `memoryGovernorStatus().scheduler`; unset
    /// when the load registered no pool with the memory governor.
    pub governor_model_id: Option<f64>,
}
