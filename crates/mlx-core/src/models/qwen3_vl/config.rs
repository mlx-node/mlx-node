//! Configuration structs for the slim reusable `Qwen3-VL-8B-Instruct` text + vision encoder.
//!
//! Defaults match `Qwen/Qwen3-VL-8B-Instruct` and `Qwen-Image-2.1` text/vision conditioning
//! (including 3 DeepStack vision injection points at ViT blocks `[8, 16, 24]`).

/// Vision tower configuration for `Qwen3-VL` (`Qwen3VLVisionModel`).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3VlVisionConfig {
    /// Number of ViT transformer blocks (27 for Qwen3-VL-8B).
    pub depth: usize,
    /// Vision hidden dimension (1152).
    pub hidden_size: usize,
    /// Number of attention heads (16 -> `head_dim = 72`).
    pub num_heads: usize,
    /// GELU (tanh-approx) MLP intermediate dimension (4304).
    pub intermediate_size: usize,
    /// Output projection dimension matching the language model hidden size (4096).
    pub out_hidden_size: usize,
    /// Spatial patch size in pixels (16).
    pub patch_size: usize,
    /// Temporal patch size in frames (2; still images duplicate the frame).
    pub temporal_patch_size: usize,
    /// Spatial patch merger factor (2 -> merges 2x2 = 4 patches per token).
    pub spatial_merge_size: usize,
    /// Number of learned 2D position embeddings (`48 * 48 = 2304`).
    pub num_position_embeddings: usize,
    /// LayerNorm epsilon (1e-6).
    pub layer_norm_eps: f64,
    /// Base theta for 2D vision RoPE (10000.0).
    pub rope_theta: f64,
    /// 0-based ViT block indices whose post-block residuals feed DeepStack mergers (`[8, 16, 24]`).
    pub deepstack_visual_indexes: Vec<usize>,
    /// Per-channel image normalization mean (RGB: `[0.5, 0.5, 0.5]`).
    pub image_mean: [f32; 3],
    /// Per-channel image normalization std (RGB: `[0.5, 0.5, 0.5]`).
    pub image_std: [f32; 3],
    /// Minimum resized image area in pixels (`256 * 256 = 65536`).
    pub min_pixels: u32,
    /// Maximum resized image area in pixels (`4096 * 4096 = 16777216`).
    pub max_pixels: u32,
}

impl Default for Qwen3VlVisionConfig {
    fn default() -> Self {
        Self {
            depth: 27,
            hidden_size: 1152,
            num_heads: 16,
            intermediate_size: 4304,
            out_hidden_size: 4096,
            patch_size: 16,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            num_position_embeddings: 2304,
            layer_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            deepstack_visual_indexes: vec![8, 16, 24],
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            min_pixels: 65_536,
            max_pixels: 16_777_216,
        }
    }
}

impl Qwen3VlVisionConfig {
    /// Per-head dimension (`hidden_size / num_heads`, 72 for Qwen3-VL-8B).
    #[inline]
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Number of raw patches merged into a single LLM vision token (`spatial_merge_size^2 = 4`).
    #[inline]
    pub fn spatial_merge_unit(&self) -> usize {
        self.spatial_merge_size * self.spatial_merge_size
    }

    /// Merged patch-merger feature dimension (`hidden_size * spatial_merge_size^2 = 4608`).
    #[inline]
    pub fn merged_hidden_size(&self) -> usize {
        self.hidden_size * self.spatial_merge_unit()
    }

    /// Spatial resize multiple (`patch_size * spatial_merge_size = 32`).
    #[inline]
    pub fn resize_factor(&self) -> u32 {
        (self.patch_size * self.spatial_merge_size) as u32
    }

    /// Flattened patch feature dimension (`3 * temporal_patch_size * patch_size * patch_size = 1536`).
    #[inline]
    pub fn patch_input_dim(&self) -> usize {
        3 * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    /// Side length of the square learned 2D position-embedding grid (`sqrt(2304) = 48`).
    #[inline]
    pub fn num_grid_per_side(&self) -> usize {
        (self.num_position_embeddings as f64).sqrt().round() as usize
    }
}

/// Language + vision encoder configuration for `Qwen3-VL-8B-Instruct`.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3VlConfig {
    /// Vocabulary size (151936).
    pub vocab_size: usize,
    /// Hidden dimension (4096).
    pub hidden_size: usize,
    /// SwiGLU MLP intermediate dimension (12288).
    pub intermediate_size: usize,
    /// Number of transformer layers (36).
    pub num_hidden_layers: usize,
    /// Number of query attention heads (32).
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (8, GQA 4:1).
    pub num_key_value_heads: usize,
    /// Per-head dimension (128).
    pub head_dim: usize,
    /// RMSNorm epsilon (1e-6).
    pub rms_norm_eps: f64,
    /// RoPE base frequency (5,000,000.0).
    pub rope_theta: f64,
    /// Interleaved M-RoPE half-dim section sizes `[temporal, height, width]` (`[24, 20, 20]`).
    pub mrope_section: [usize; 3],
    /// `<|vision_start|>` special token ID (151652).
    pub vision_start_token_id: u32,
    /// `<|vision_end|>` special token ID (151653).
    pub vision_end_token_id: u32,
    /// `<|image_pad|>` special token ID (151655).
    pub image_token_id: u32,
    /// Companion vision tower configuration.
    pub vision_config: Qwen3VlVisionConfig,
}

impl Default for Qwen3VlConfig {
    fn default() -> Self {
        Self {
            vocab_size: 151_936,
            hidden_size: 4096,
            intermediate_size: 12_288,
            num_hidden_layers: 36,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            mrope_section: [24, 20, 20],
            vision_start_token_id: 151_652,
            vision_end_token_id: 151_653,
            image_token_id: 151_655,
            vision_config: Qwen3VlVisionConfig::default(),
        }
    }
}
