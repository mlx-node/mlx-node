//! Shared configuration structs for Qwen-Image models (2512, Edit-2511, Lightning).
//!
//! Defaults match the official HuggingFace `transformer/config.json`, `vae/config.json`,
//! and `scheduler/scheduler_config.json` from `Qwen/Qwen-Image-2512` and
//! `Qwen/Qwen-Image-Edit-2511`.

use std::path::Path;

use napi::bindgen_prelude::*;
use serde::{Deserialize, Serialize};

/// Configuration for the Qwen-Image MMDiT (double-stream) diffusion transformer.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct QwenImageTransformerConfig {
    /// Input patchified latent channels (`out_channels * patch_size^2 = 16 * 4 = 64`).
    pub in_channels: i32,
    /// Unpatchified VAE latent channels (`16`).
    pub out_channels: i32,
    /// Spatial patch size applied to VAE latents (`2`).
    pub patch_size: i32,
    /// Number of double-stream `QwenImageTransformerBlock` layers (`60`).
    pub num_layers: usize,
    /// Number of multi-head attention heads (`24`).
    pub num_attention_heads: i32,
    /// Dimension per attention head (`128`).
    pub attention_head_dim: i32,
    /// Hidden size of the Qwen2.5-VL conditioning encoder (`3584`).
    pub joint_attention_dim: i32,
    /// RoPE dimensions across `(frame, height, width)` axes (`[16, 56, 56]`, sum = 128).
    pub axes_dims_rope: [i32; 3],
    /// Whether guidance scale embeddings are enabled (`false` for 2512 / Edit-2511).
    pub guidance_embeds: bool,
    /// Whether conditioning image tokens use `t = 0` modulation (`true` for Edit-2511).
    pub zero_cond_t: bool,
}

impl Default for QwenImageTransformerConfig {
    fn default() -> Self {
        Self {
            in_channels: 64,
            out_channels: 16,
            patch_size: 2,
            num_layers: 60,
            num_attention_heads: 24,
            attention_head_dim: 128,
            joint_attention_dim: 3584,
            axes_dims_rope: [16, 56, 56],
            guidance_embeds: false,
            zero_cond_t: false,
        }
    }
}

impl QwenImageTransformerConfig {
    /// Total transformer hidden dimension (`num_attention_heads * attention_head_dim = 3072`).
    pub fn inner_dim(&self) -> i32 {
        self.num_attention_heads * self.attention_head_dim
    }

    /// Load transformer configuration from a HuggingFace `config.json` file.
    pub fn from_json_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let content = std::fs::read_to_string(path.as_ref()).map_err(|e| {
            Error::from_reason(format!(
                "Failed to read transformer config {}: {}",
                path.as_ref().display(),
                e
            ))
        })?;
        serde_json::from_str(&content).map_err(|e| {
            Error::from_reason(format!(
                "Failed to parse transformer config {}: {}",
                path.as_ref().display(),
                e
            ))
        })
    }
}

/// Configuration for the Qwen-Image 2.1 single-stream DiT (`QwenImage21Transformer2DModel`).
///
/// Defaults match HuggingFace `Qwen/Qwen-Image-2.1/transformer/config.json`:
/// 32 single-stream blocks, shared timestep modulation, zero-centered text RMSNorm,
/// SwiGLU MLP (`mlp_ratio = 3`), unpatched 64-channel latents (`patch_size = 1`),
/// and `causal_condition = true` for step-invariant prefix KV caching.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct QwenImage21TransformerConfig {
    /// Input latent channels (`64`).
    pub in_channels: i32,
    /// Output latent channels (`64`).
    pub out_channels: i32,
    /// Spatial patch size folded into the channel dim (`1` — Qwen-Image 2.1 consumes latents unpatched).
    pub patch_size: i32,
    /// Number of single-stream `QwenImage21TransformerBlock` layers (`32`).
    pub num_layers: usize,
    /// Number of multi-head attention heads (`32`).
    pub num_attention_heads: i32,
    /// Dimension per attention head (`128`).
    pub attention_head_dim: i32,
    /// Hidden size of the Qwen3-VL text encoder (`4096`).
    pub context_in_dim: i32,
    /// SwiGLU feed-forward expansion factor (`3`, giving `inner_dim * mlp_ratio = 12288`).
    pub mlp_ratio: i32,
    /// RoPE dimensions across `(frame, height, width)` axes (`[16, 56, 56]`, sum = 128).
    pub axes_dims_rope: [i32; 3],
    /// Epsilon for LayerNorm and RMSNorm (`1e-6`).
    pub eps: f64,
    /// Whether text and condition-image tokens modulate from `t = 0` (`true`; required for prefix KV caching).
    pub causal_condition: bool,
}

impl Default for QwenImage21TransformerConfig {
    fn default() -> Self {
        Self {
            in_channels: 64,
            out_channels: 64,
            patch_size: 1,
            num_layers: 32,
            num_attention_heads: 32,
            attention_head_dim: 128,
            context_in_dim: 4096,
            mlp_ratio: 3,
            axes_dims_rope: [16, 56, 56],
            eps: 1e-6,
            causal_condition: true,
        }
    }
}

impl QwenImage21TransformerConfig {
    /// Total transformer hidden dimension (`num_attention_heads * attention_head_dim = 4096`).
    pub fn inner_dim(&self) -> i32 {
        self.num_attention_heads * self.attention_head_dim
    }

    /// Feed-forward SwiGLU intermediate dimension (`inner_dim * mlp_ratio = 12288`).
    pub fn mlp_hidden_dim(&self) -> i32 {
        self.inner_dim() * self.mlp_ratio
    }

    /// Load Qwen-Image 2.1 transformer configuration from a HuggingFace `config.json` file.
    pub fn from_json_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let content = std::fs::read_to_string(path.as_ref()).map_err(|e| {
            Error::from_reason(format!(
                "Failed to read Qwen-Image 2.1 transformer config {}: {}",
                path.as_ref().display(),
                e
            ))
        })?;
        serde_json::from_str(&content).map_err(|e| {
            Error::from_reason(format!(
                "Failed to parse Qwen-Image 2.1 transformer config {}: {}",
                path.as_ref().display(),
                e
            ))
        })
    }
}

/// Configuration for the Qwen-Image 3D causal Wan-style VAE.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct QwenImageVaeConfig {
    /// Latent channel count (`16`).
    pub z_dim: i32,
    /// Base channel multiplier (`96`).
    pub base_dim: i32,
    /// Per-stage channel multipliers (`[1, 2, 4, 4]`).
    pub dim_mult: Vec<i32>,
    /// Number of residual blocks per encoder/decoder stage (`2`).
    pub num_res_blocks: usize,
    /// Temporal downsampling flags per stage (exact HF key spelling `temperal_downsample`).
    #[serde(alias = "temporal_downsample")]
    pub temperal_downsample: Vec<bool>,
    /// Per-channel latent mean used for denormalization/normalization (`16` floats).
    pub latents_mean: Vec<f32>,
    /// Per-channel latent standard deviation used for denormalization/normalization (`16` floats).
    pub latents_std: Vec<f32>,
}

impl Default for QwenImageVaeConfig {
    fn default() -> Self {
        Self {
            z_dim: 16,
            base_dim: 96,
            dim_mult: vec![1, 2, 4, 4],
            num_res_blocks: 2,
            temperal_downsample: vec![false, true, true],
            latents_mean: vec![
                -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134,
                -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
            ],
            latents_std: vec![
                2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526,
                2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.916,
            ],
        }
    }
}

impl QwenImageVaeConfig {
    /// Load VAE configuration from a HuggingFace `vae/config.json` file.
    pub fn from_json_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let content = std::fs::read_to_string(path.as_ref()).map_err(|e| {
            Error::from_reason(format!(
                "Failed to read VAE config {}: {}",
                path.as_ref().display(),
                e
            ))
        })?;
        serde_json::from_str(&content).map_err(|e| {
            Error::from_reason(format!(
                "Failed to parse VAE config {}: {}",
                path.as_ref().display(),
                e
            ))
        })
    }
}

/// Configuration for `FlowMatchEulerDiscreteScheduler` used by Qwen-Image.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct FlowMatchSchedulerConfig {
    /// Number of training timesteps (`1000`).
    pub num_train_timesteps: usize,
    /// Static flow-matching shift factor used when `use_dynamic_shifting == false` (`1.0`).
    pub shift: f64,
    /// Enable resolution-dependent dynamic shifting (`true`).
    pub use_dynamic_shifting: bool,
    /// Shift parameter `mu` at `base_image_seq_len` (`0.5` for base, `ln(3)` for Lightning).
    pub base_shift: f64,
    /// Shift parameter `mu` at `max_image_seq_len` (`0.9` for base, `ln(3)` for Lightning).
    pub max_shift: f64,
    /// Reference minimum image token sequence length (`256`).
    pub base_image_seq_len: usize,
    /// Reference maximum image token sequence length (`8192`).
    pub max_image_seq_len: usize,
    /// Shifting function family: `"exponential"` or `"linear"`.
    pub time_shift_type: String,
    /// Optional terminal sigma to stretch the schedule onto (`Some(0.02)` for base, `None` for Lightning).
    pub shift_terminal: Option<f64>,
}

impl Default for FlowMatchSchedulerConfig {
    fn default() -> Self {
        Self {
            num_train_timesteps: 1000,
            shift: 1.0,
            use_dynamic_shifting: true,
            base_shift: 0.5,
            max_shift: 0.9,
            base_image_seq_len: 256,
            max_image_seq_len: 8192,
            time_shift_type: "exponential".to_string(),
            shift_terminal: Some(0.02),
        }
    }
}

impl FlowMatchSchedulerConfig {
    /// Preset for LightX2V Qwen-Image Lightning 4-step / 8-step LoRA inference.
    ///
    /// Uses constant `mu = ln(3)` (`exp(mu) = 3.0`) with exponential shifting and no
    /// terminal stretching (`shift_terminal = None`).
    pub fn lightning() -> Self {
        let ln3 = 3.0_f64.ln();
        Self {
            num_train_timesteps: 1000,
            shift: 1.0,
            use_dynamic_shifting: true,
            base_shift: ln3,
            max_shift: ln3,
            base_image_seq_len: 256,
            max_image_seq_len: 8192,
            time_shift_type: "exponential".to_string(),
            shift_terminal: None,
        }
    }

    /// Load scheduler configuration from a HuggingFace `scheduler_config.json` file.
    pub fn from_json_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let content = std::fs::read_to_string(path.as_ref()).map_err(|e| {
            Error::from_reason(format!(
                "Failed to read scheduler config {}: {}",
                path.as_ref().display(),
                e
            ))
        })?;
        serde_json::from_str(&content).map_err(|e| {
            Error::from_reason(format!(
                "Failed to parse scheduler config {}: {}",
                path.as_ref().display(),
                e
            ))
        })
    }
}
