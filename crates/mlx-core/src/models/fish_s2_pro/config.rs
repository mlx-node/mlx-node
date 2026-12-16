//! Configuration types and validation for `fishaudio/s2-pro` (`fish_qwen3_omni`).

use napi::{Error, Result};
use serde::Deserialize;
use std::path::Path;

fn default_model_type() -> String {
    "fish_qwen3_omni".to_string()
}

fn default_pad_token_id() -> i32 {
    151669
}

fn default_eos_token_id() -> i32 {
    151645
}

fn default_audio_pad_token_id() -> i32 {
    151677
}

fn default_semantic_start_token_id() -> i32 {
    151678
}

fn default_semantic_end_token_id() -> i32 {
    155773
}

fn default_sample_rate() -> u32 {
    44100
}

fn default_text_vocab_size() -> usize {
    155776
}

fn default_text_n_layer() -> usize {
    36
}

fn default_n_head() -> usize {
    32
}

fn default_dim() -> i64 {
    2560
}

fn default_intermediate_size() -> i64 {
    9728
}

fn default_n_local_heads() -> usize {
    8
}

fn default_head_dim() -> i64 {
    128
}

fn default_rope_base() -> f64 {
    1_000_000.0
}

fn default_norm_eps() -> f64 {
    1e-6
}

fn default_text_max_seq_len() -> usize {
    32768
}

fn default_true() -> bool {
    true
}

fn default_audio_vocab_size() -> usize {
    4096
}

fn default_audio_n_layer() -> usize {
    4
}

fn default_audio_max_seq_len() -> usize {
    11
}

fn default_num_codebooks() -> usize {
    10
}

#[derive(Clone, Debug, Deserialize)]
pub struct FishTextConfig {
    #[serde(default = "default_text_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_text_n_layer")]
    pub n_layer: usize,
    #[serde(default = "default_n_head")]
    pub n_head: usize,
    #[serde(default = "default_dim")]
    pub dim: i64,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: i64,
    #[serde(default = "default_n_local_heads")]
    pub n_local_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: i64,
    #[serde(default = "default_rope_base")]
    pub rope_base: f64,
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f64,
    #[serde(default = "default_text_max_seq_len")]
    pub max_seq_len: usize,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub attention_qkv_bias: bool,
    #[serde(default)]
    pub attention_o_bias: bool,
    #[serde(default = "default_true")]
    pub attention_qk_norm: bool,
}

impl Default for FishTextConfig {
    fn default() -> Self {
        Self {
            vocab_size: default_text_vocab_size(),
            n_layer: default_text_n_layer(),
            n_head: default_n_head(),
            dim: default_dim(),
            intermediate_size: default_intermediate_size(),
            n_local_heads: default_n_local_heads(),
            head_dim: default_head_dim(),
            rope_base: default_rope_base(),
            norm_eps: default_norm_eps(),
            max_seq_len: default_text_max_seq_len(),
            tie_word_embeddings: true,
            attention_qkv_bias: false,
            attention_o_bias: false,
            attention_qk_norm: true,
        }
    }
}

impl FishTextConfig {
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0
            || self.n_layer == 0
            || self.n_head == 0
            || self.n_local_heads == 0
            || !self.n_head.is_multiple_of(self.n_local_heads)
            || self.dim <= 0
            || self.intermediate_size <= 0
            || self.head_dim <= 0
            || self.head_dim % 2 != 0
            || !self.rope_base.is_finite()
            || self.rope_base <= 0.0
            || !self.norm_eps.is_finite()
            || self.norm_eps <= 0.0
            || self.max_seq_len == 0
        {
            return Err(Error::from_reason(
                "Invalid Fish S2-Pro text_config geometry",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct FishAudioDecoderConfig {
    #[serde(default = "default_audio_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_audio_n_layer")]
    pub n_layer: usize,
    #[serde(default = "default_n_head")]
    pub n_head: usize,
    #[serde(default = "default_dim")]
    pub dim: i64,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: i64,
    #[serde(default = "default_n_local_heads")]
    pub n_local_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: i64,
    #[serde(default = "default_rope_base")]
    pub rope_base: f64,
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f64,
    #[serde(default = "default_audio_max_seq_len")]
    pub max_seq_len: usize,
    #[serde(default = "default_dim")]
    pub text_dim: i64,
    #[serde(default = "default_num_codebooks")]
    pub num_codebooks: usize,
    #[serde(default)]
    pub attention_qkv_bias: bool,
    #[serde(default)]
    pub attention_o_bias: bool,
    #[serde(default)]
    pub attention_qk_norm: bool,
}

impl Default for FishAudioDecoderConfig {
    fn default() -> Self {
        Self {
            vocab_size: default_audio_vocab_size(),
            n_layer: default_audio_n_layer(),
            n_head: default_n_head(),
            dim: default_dim(),
            intermediate_size: default_intermediate_size(),
            n_local_heads: default_n_local_heads(),
            head_dim: default_head_dim(),
            rope_base: default_rope_base(),
            norm_eps: default_norm_eps(),
            max_seq_len: default_audio_max_seq_len(),
            text_dim: default_dim(),
            num_codebooks: default_num_codebooks(),
            attention_qkv_bias: false,
            attention_o_bias: false,
            attention_qk_norm: false,
        }
    }
}

impl FishAudioDecoderConfig {
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0
            || self.n_layer == 0
            || self.n_head == 0
            || self.n_local_heads == 0
            || !self.n_head.is_multiple_of(self.n_local_heads)
            || self.dim <= 0
            || self.intermediate_size <= 0
            || self.head_dim <= 0
            || self.head_dim % 2 != 0
            || !self.rope_base.is_finite()
            || self.rope_base <= 0.0
            || !self.norm_eps.is_finite()
            || self.norm_eps <= 0.0
            || self.text_dim <= 0
            || self.num_codebooks == 0
            || self.max_seq_len < self.num_codebooks
        {
            return Err(Error::from_reason(
                "Invalid Fish S2-Pro audio_decoder_config geometry",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct FishS2ProConfig {
    #[serde(default = "default_model_type")]
    pub model_type: String,
    #[serde(default = "default_pad_token_id")]
    pub pad_token_id: i32,
    #[serde(default = "default_eos_token_id")]
    pub eos_token_id: i32,
    #[serde(default = "default_audio_pad_token_id")]
    pub audio_pad_token_id: i32,
    #[serde(default = "default_semantic_start_token_id")]
    pub semantic_start_token_id: i32,
    #[serde(default = "default_semantic_end_token_id")]
    pub semantic_end_token_id: i32,
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
    #[serde(default)]
    pub mlx_node_tts_format: Option<u32>,
    #[serde(default)]
    pub text_config: FishTextConfig,
    #[serde(default)]
    pub audio_decoder_config: FishAudioDecoderConfig,
    #[serde(default)]
    pub quantization: Option<serde_json::Value>,
}

impl Default for FishS2ProConfig {
    fn default() -> Self {
        Self {
            model_type: default_model_type(),
            pad_token_id: default_pad_token_id(),
            eos_token_id: default_eos_token_id(),
            audio_pad_token_id: default_audio_pad_token_id(),
            semantic_start_token_id: default_semantic_start_token_id(),
            semantic_end_token_id: default_semantic_end_token_id(),
            sample_rate: default_sample_rate(),
            mlx_node_tts_format: None,
            text_config: FishTextConfig::default(),
            audio_decoder_config: FishAudioDecoderConfig::default(),
            quantization: None,
        }
    }
}

impl FishS2ProConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let bytes = std::fs::read(&path)
            .map_err(|e| Error::from_reason(format!("{}: {e}", path.display())))?;
        let config: Self = serde_json::from_slice(&bytes)
            .map_err(|e| Error::from_reason(format!("{}: {e}", path.display())))?;
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<()> {
        if !matches!(self.model_type.as_str(), "fish_qwen3_omni" | "fish_speech") {
            return Err(Error::from_reason(format!(
                "Unsupported Fish S2-Pro model_type: '{}' (expected 'fish_qwen3_omni' or 'fish_speech')",
                self.model_type
            )));
        }
        if let Some(version) = self.mlx_node_tts_format
            && version != 1
        {
            return Err(Error::from_reason(format!(
                "Unsupported Fish S2-Pro mlx_node_tts_format version: {version}"
            )));
        }
        if self.sample_rate == 0 {
            return Err(Error::from_reason(
                "Fish S2-Pro sample_rate must be positive",
            ));
        }
        self.text_config.validate()?;
        self.audio_decoder_config.validate()?;

        let vocab_size = i64::try_from(self.text_config.vocab_size)
            .map_err(|_| Error::from_reason("Fish S2-Pro vocab_size exceeds i64"))?;
        if self.pad_token_id < 0 || i64::from(self.pad_token_id) >= vocab_size {
            return Err(Error::from_reason(
                "Fish S2-Pro pad_token_id is out of vocabulary range",
            ));
        }
        if self.eos_token_id < 0 || i64::from(self.eos_token_id) >= vocab_size {
            return Err(Error::from_reason(
                "Fish S2-Pro eos_token_id is out of vocabulary range",
            ));
        }
        if self.audio_pad_token_id < 0 || i64::from(self.audio_pad_token_id) >= vocab_size {
            return Err(Error::from_reason(
                "Fish S2-Pro audio_pad_token_id is out of vocabulary range",
            ));
        }
        if self.semantic_start_token_id < 0
            || self.semantic_end_token_id < self.semantic_start_token_id
            || i64::from(self.semantic_end_token_id) >= vocab_size
        {
            return Err(Error::from_reason(
                "Fish S2-Pro semantic token range is invalid",
            ));
        }
        let semantic_count = (i64::from(self.semantic_end_token_id)
            - i64::from(self.semantic_start_token_id)
            + 1) as usize;
        if semantic_count != self.audio_decoder_config.vocab_size {
            return Err(Error::from_reason(format!(
                "Fish S2-Pro semantic token span ({semantic_count}) does not match audio_decoder_config.vocab_size ({})",
                self.audio_decoder_config.vocab_size
            )));
        }
        if i64::from(self.eos_token_id) >= i64::from(self.semantic_start_token_id)
            && i64::from(self.eos_token_id) <= i64::from(self.semantic_end_token_id)
        {
            return Err(Error::from_reason(
                "Fish S2-Pro eos_token_id overlaps semantic token range",
            ));
        }
        Ok(())
    }
}
