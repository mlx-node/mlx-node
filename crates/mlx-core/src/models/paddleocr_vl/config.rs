/**
 * PaddleOCR-VL Configuration
 *
 * Model configuration for PaddleOCR-VL models.
 */
use napi_derive::napi;

/// Vision encoder configuration
#[napi(object)]
#[derive(Debug, Clone)]
pub struct VisionConfig {
    pub model_type: String,
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub num_hidden_layers: i32,
    pub num_attention_heads: i32,
    pub num_channels: i32,
    pub image_size: i32,
    pub patch_size: i32,
    pub hidden_act: String,
    pub layer_norm_eps: f64,
    pub attention_dropout: f64,
    pub spatial_merge_size: i32,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            model_type: "paddleocr_vl".to_string(),
            hidden_size: 1152,
            intermediate_size: 4304,
            num_hidden_layers: 27,
            num_attention_heads: 16,
            num_channels: 3,
            image_size: 384,
            patch_size: 14,
            hidden_act: "gelu_pytorch_tanh".to_string(),
            layer_norm_eps: 1e-6,
            attention_dropout: 0.0,
            spatial_merge_size: 2,
        }
    }
}

/// Language model (text decoder) configuration
#[napi(object)]
#[derive(Debug, Clone)]
pub struct TextConfig {
    pub model_type: String,
    pub hidden_size: i32,
    pub num_hidden_layers: i32,
    pub intermediate_size: i32,
    pub num_attention_heads: i32,
    pub rms_norm_eps: f64,
    pub vocab_size: i32,
    pub num_key_value_heads: i32,
    pub max_position_embeddings: i32,
    pub rope_theta: f64,
    pub rope_traditional: bool,
    pub use_bias: bool,
    pub head_dim: i32,
    /// Multimodal RoPE sections: [temporal, height, width]
    /// These define how the head_dim is split for 3D position encoding
    pub mrope_section: Vec<i32>,
}

impl Default for TextConfig {
    fn default() -> Self {
        Self {
            model_type: "paddleocr_vl".to_string(),
            hidden_size: 1024,
            num_hidden_layers: 18,
            intermediate_size: 3072,
            num_attention_heads: 16,
            rms_norm_eps: 1e-5,
            vocab_size: 103424,
            num_key_value_heads: 2,
            max_position_embeddings: 131072,
            rope_theta: 500000.0,
            rope_traditional: false,
            use_bias: false,
            head_dim: 128,
            mrope_section: vec![16, 24, 24],
        }
    }
}

/// Full model configuration
#[napi(object)]
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub vision_config: VisionConfig,
    pub text_config: TextConfig,
    pub model_type: String,
    pub ignore_index: i32,
    pub image_token_id: i32,
    pub video_token_id: i32,
    pub vision_start_token_id: i32,
    pub vision_end_token_id: i32,
    pub eos_token_id: i32,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            vision_config: VisionConfig::default(),
            text_config: TextConfig::default(),
            model_type: "paddleocr_vl".to_string(),
            ignore_index: -100,
            image_token_id: 100295,
            video_token_id: 100296,
            vision_start_token_id: 101305,
            vision_end_token_id: 101306,
            eos_token_id: 2,
        }
    }
}

impl ModelConfig {
    /// Get the head dimension for attention
    pub fn head_dim(&self) -> i32 {
        self.text_config.head_dim
    }

    /// Get the number of query heads
    pub fn n_heads(&self) -> i32 {
        self.text_config.num_attention_heads
    }

    /// Get the number of key-value heads (for GQA)
    pub fn n_kv_heads(&self) -> i32 {
        self.text_config.num_key_value_heads
    }
}

/// Create a default PaddleOCR-VL 1.5 configuration (JS factory function)
#[napi]
pub fn create_paddleocr_vl_config() -> ModelConfig {
    ModelConfig::default()
}
