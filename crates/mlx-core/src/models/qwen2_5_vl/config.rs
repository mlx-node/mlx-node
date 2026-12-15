//! Configuration structs for the slim reusable `Qwen2.5-VL-7B` text + vision encoder.
//!
//! Defaults match `Qwen/Qwen-Image-Edit-2511/text_encoder/config.json` and
//! `Qwen/Qwen2.5-VL-7B-Instruct`.

/// Vision tower configuration for `Qwen2.5-VL` (`Qwen2_5_VisionTransformerPretrainedModel`).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen2_5VlVisionConfig {
    /// Number of ViT transformer blocks (32 for Qwen2.5-VL-7B).
    pub depth: usize,
    /// Vision hidden dimension (1280).
    pub hidden_size: usize,
    /// Number of attention heads (16 -> `head_dim = 80`).
    pub num_heads: usize,
    /// SwiGLU MLP intermediate dimension (3420).
    pub intermediate_size: usize,
    /// Output projection dimension matching the language model hidden size (3584).
    pub out_hidden_size: usize,
    /// Spatial patch size in pixels (14).
    pub patch_size: usize,
    /// Temporal patch size in frames (2; still images duplicate the frame).
    pub temporal_patch_size: usize,
    /// Spatial patch merger factor (2 -> merges 2x2 = 4 patches per token).
    pub spatial_merge_size: usize,
    /// Pixel window size for windowed ViT attention (112 -> 4x4 merged windows).
    pub window_size: usize,
    /// 0-based layer indices that use full per-image attention instead of windowed attention.
    pub fullatt_block_indexes: Vec<usize>,
    /// RMSNorm epsilon (1e-6).
    pub rms_norm_eps: f64,
    /// Base theta for 2D vision RoPE (10000.0).
    pub rope_theta: f64,
    /// Per-channel CLIP image normalization mean (RGB).
    pub image_mean: [f32; 3],
    /// Per-channel CLIP image normalization std (RGB).
    pub image_std: [f32; 3],
    /// Minimum resized image area in pixels (`56 * 56 = 3136`).
    pub min_pixels: u32,
    /// Maximum resized image area in pixels (`12845056`).
    pub max_pixels: u32,
}

impl Default for Qwen2_5VlVisionConfig {
    fn default() -> Self {
        Self {
            depth: 32,
            hidden_size: 1280,
            num_heads: 16,
            intermediate_size: 3420,
            out_hidden_size: 3584,
            patch_size: 14,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            window_size: 112,
            fullatt_block_indexes: vec![7, 15, 23, 31],
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            image_mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
            image_std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
            min_pixels: 3136,
            max_pixels: 12_845_056,
        }
    }
}

impl Qwen2_5VlVisionConfig {
    /// Per-head dimension (`hidden_size / num_heads`, 80 for Qwen2.5-VL-7B).
    #[inline]
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Number of raw patches merged into a single LLM vision token (`spatial_merge_size^2 = 4`).
    #[inline]
    pub fn spatial_merge_unit(&self) -> usize {
        self.spatial_merge_size * self.spatial_merge_size
    }

    /// Window side length in merged-token units (`window_size / spatial_merge_size / patch_size = 4`).
    #[inline]
    pub fn vit_merger_window_size(&self) -> usize {
        self.window_size / self.spatial_merge_size / self.patch_size
    }

    /// Spatial resize multiple (`patch_size * spatial_merge_size = 28`).
    #[inline]
    pub fn resize_factor(&self) -> u32 {
        (self.patch_size * self.spatial_merge_size) as u32
    }

    /// Flattened patch feature dimension (`3 * temporal_patch_size * patch_size * patch_size = 1176`).
    #[inline]
    pub fn patch_input_dim(&self) -> usize {
        3 * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    /// Whether block `layer_idx` uses full per-image attention rather than windowed attention.
    #[inline]
    pub fn is_fullatt_block(&self, layer_idx: usize) -> bool {
        self.fullatt_block_indexes.contains(&layer_idx)
    }
}

/// Language + vision encoder configuration for `Qwen2.5-VL-7B`.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen2_5VlConfig {
    /// Vocabulary size (152064).
    pub vocab_size: usize,
    /// Hidden dimension (3584).
    pub hidden_size: usize,
    /// SwiGLU MLP intermediate dimension (18944).
    pub intermediate_size: usize,
    /// Number of transformer layers (28).
    pub num_hidden_layers: usize,
    /// Number of query attention heads (28).
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (4, GQA 7:1).
    pub num_key_value_heads: usize,
    /// Per-head dimension (128).
    pub head_dim: usize,
    /// RMSNorm epsilon (1e-6).
    pub rms_norm_eps: f64,
    /// RoPE base frequency (1,000,000.0).
    pub rope_theta: f64,
    /// Mirrored contiguous M-RoPE half-dim section sizes `[temporal, height, width]` (`[16, 24, 24]`).
    pub mrope_section: [usize; 3],
    /// `<|vision_start|>` special token ID (151652).
    pub vision_start_token_id: u32,
    /// `<|vision_end|>` special token ID (151653).
    pub vision_end_token_id: u32,
    /// `<|image_pad|>` special token ID (151655).
    pub image_token_id: u32,
    /// Companion vision tower configuration.
    pub vision_config: Qwen2_5VlVisionConfig,
}

impl Default for Qwen2_5VlConfig {
    fn default() -> Self {
        Self {
            vocab_size: 152_064,
            hidden_size: 3584,
            intermediate_size: 18_944,
            num_hidden_layers: 28,
            num_attention_heads: 28,
            num_key_value_heads: 4,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            mrope_section: [16, 24, 24],
            vision_start_token_id: 151_652,
            vision_end_token_id: 151_653,
            image_token_id: 151_655,
            vision_config: Qwen2_5VlVisionConfig::default(),
        }
    }
}
