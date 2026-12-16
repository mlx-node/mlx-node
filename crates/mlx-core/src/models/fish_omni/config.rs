use std::fs;
use std::path::Path;

use napi::bindgen_prelude::{Error, Result};
use napi_derive::napi;
use serde_json::Value;

use crate::models::fish_audio::{
    FishAudioEncoderConfig, FishAudioFrontendConfig, HOP_LENGTH, N_FFT, N_MELS, PAD_MULTIPLE,
    SAMPLE_RATE, WIN_LENGTH,
};
use crate::models::qwen3_5::persistence_moe::parse_moe_config;
use crate::models::qwen3_5_moe::config::Qwen3_5MoeConfig;
use crate::tokenizer::Qwen3Tokenizer;

/// Special token spelling for the start of an audio span.
pub const AUDIO_START_TOKEN: &str = "<|audio_start|>";
/// Special token spelling for each audio placeholder position.
pub const AUDIO_PAD_TOKEN: &str = "<|audio_pad|>";
/// Special token spelling for the end of an audio span.
pub const AUDIO_END_TOKEN: &str = "<|audio_end|>";

/// Default `<|audio_pad|>` token ID in `fishaudio/realtime1-mini-thinker`.
pub const DEFAULT_AUDIO_PAD_TOKEN_ID: i32 = 248_076;
/// Default `<|audio_start|>` token ID in `fishaudio/realtime1-mini-thinker`.
pub const DEFAULT_AUDIO_START_TOKEN_ID: i32 = 248_070;
/// Default `<|audio_end|>` token ID in `fishaudio/realtime1-mini-thinker`.
pub const DEFAULT_AUDIO_END_TOKEN_ID: i32 = 248_071;
/// Default `<|im_end|>` EOS token ID in `fishaudio/realtime1-mini-thinker`.
pub const DEFAULT_EOS_TOKEN_ID: i32 = 248_046;
/// Default `<|endoftext|>` pad token ID in `fishaudio/realtime1-mini-thinker`.
pub const DEFAULT_PAD_TOKEN_ID: i32 = 248_044;

/// N-API view of key `FishOmniConfig` fields for TypeScript model loaders.
#[napi(object)]
#[derive(Debug, Clone)]
pub struct FishOmniConfigNapi {
    pub hidden_size: i32,
    pub num_layers: i32,
    pub vocab_size: i32,
    pub num_experts: i32,
    pub num_experts_per_tok: i32,
    pub max_position_embeddings: i32,
    pub audio_pad_token_id: i32,
    pub audio_start_token_id: i32,
    pub audio_end_token_id: i32,
    pub eos_token_id: i32,
    pub pad_token_id: i32,
    pub sample_rate: u32,
    pub encoder_layers: u32,
    pub encoder_output_dim: u32,
}

/// Trained and effective context window limits for `FishOmniModel`.
#[napi(object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FishOmniContextLimits {
    pub trained_window_tokens: u32,
    pub effective_window_tokens: u32,
    pub paged_block_capacity: u32,
    pub paged_block_size: u32,
    pub rest_of_window_output_budget: Option<bool>,
}

/// Configuration for `fishaudio/realtime1-mini-thinker` (`model_type = "fish_omni"`).
///
/// Pairs the shared causal sliding-window RoPE audio encoder (`FishAudioEncoderConfig`)
/// and non-centered log-mel frontend (`FishAudioFrontendConfig`) with the hybrid
/// Qwen3.5 MoE language backbone (`Qwen3_5MoeConfig`).
#[derive(Debug, Clone)]
pub struct FishOmniConfig {
    pub audio_encoder_config: FishAudioEncoderConfig,
    pub text_config: Qwen3_5MoeConfig,
    pub fish_audio_frontend: FishAudioFrontendConfig,
    pub audio_pad_token_id: i32,
    pub audio_start_token_id: i32,
    pub audio_end_token_id: i32,
    pub eos_token_id: i32,
    pub pad_token_id: i32,
}

fn read_opt_i32(val: &Value, key: &str) -> Option<i32> {
    val.get(key)
        .and_then(Value::as_i64)
        .and_then(|n| i32::try_from(n).ok())
}

impl FishOmniConfig {
    /// Load and validate a `FishOmniConfig` from a `config.json` file on disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let content = fs::read_to_string(path).map_err(|e| {
            Error::from_reason(format!(
                "FishOmniConfig: failed to read '{}': {e}",
                path.display()
            ))
        })?;
        let raw: Value = serde_json::from_str(&content).map_err(|e| {
            Error::from_reason(format!(
                "FishOmniConfig: failed to parse JSON '{}': {e}",
                path.display()
            ))
        })?;
        Self::from_json(&raw)
    }

    /// Parse and validate `FishOmniConfig` from a decoded `config.json` JSON value.
    pub fn from_json(raw: &Value) -> Result<Self> {
        if let Some(model_type) = raw.get("model_type").and_then(Value::as_str)
            && model_type != "fish_omni"
        {
            return Err(Error::from_reason(format!(
                "FishOmniConfig: expected model_type='fish_omni', got '{model_type}'"
            )));
        }

        // Reject Drama 3 TTS checkpoints that carry an audio decoder alongside the thinker.
        if let Some(decoder_cfg) = raw.get("audio_decoder_config")
            && !decoder_cfg.is_null()
        {
            return Err(Error::from_reason(
                "FishOmniConfig: checkpoint defines non-null audio_decoder_config \
                 (Fish Drama 3 TTS checkpoints are not supported by FishOmniModel; \
                 expected a speech-in/text-out Realtime1-Mini-Thinker checkpoint)",
            ));
        }

        let audio_enc_val = raw.get("audio_encoder_config").ok_or_else(|| {
            Error::from_reason("FishOmniConfig: missing required 'audio_encoder_config' section")
        })?;
        if !audio_enc_val.is_object() {
            return Err(Error::from_reason(
                "FishOmniConfig: 'audio_encoder_config' must be a JSON object",
            ));
        }
        if let Some(enc_type) = audio_enc_val.get("model_type").and_then(Value::as_str)
            && enc_type != "fish_qwen3_audio_encoder"
        {
            return Err(Error::from_reason(format!(
                "FishOmniConfig: unsupported audio_encoder_config.model_type='{enc_type}' \
                 (expected 'fish_qwen3_audio_encoder')"
            )));
        }
        let audio_encoder_config: FishAudioEncoderConfig =
            serde_json::from_value(audio_enc_val.clone()).map_err(|e| {
                Error::from_reason(format!(
                    "FishOmniConfig: failed to parse audio_encoder_config: {e}"
                ))
            })?;

        let text_val = raw.get("text_config").ok_or_else(|| {
            Error::from_reason("FishOmniConfig: missing required 'text_config' section")
        })?;
        if !text_val.is_object() {
            return Err(Error::from_reason(
                "FishOmniConfig: 'text_config' must be a JSON object",
            ));
        }
        if let Some(text_type) = text_val.get("model_type").and_then(Value::as_str)
            && text_type != "fish_omni_text"
            && text_type != "qwen3_5_moe_text"
        {
            return Err(Error::from_reason(format!(
                "FishOmniConfig: unsupported text_config.model_type='{text_type}' \
                 (expected 'fish_omni_text' or 'qwen3_5_moe_text')"
            )));
        }
        if text_val
            .get("layernorm_zero_centered_gamma")
            .and_then(Value::as_bool)
            == Some(false)
        {
            return Err(Error::from_reason(
                "FishOmniConfig: text_config.layernorm_zero_centered_gamma=false is unsupported",
            ));
        }

        let mut text_config = parse_moe_config(raw)?;

        // Top-level eos_token_id and pad_token_id win over text_config when both are present.
        let eos_token_id = read_opt_i32(raw, "eos_token_id")
            .or_else(|| read_opt_i32(text_val, "eos_token_id"))
            .unwrap_or(DEFAULT_EOS_TOKEN_ID);
        let pad_token_id = read_opt_i32(raw, "pad_token_id")
            .or_else(|| read_opt_i32(text_val, "pad_token_id"))
            .unwrap_or(DEFAULT_PAD_TOKEN_ID);
        text_config.eos_token_id = eos_token_id;
        text_config.pad_token_id = pad_token_id;

        // Validate layer_types against full_attention_interval when declared in text_config.
        if let Some(layer_types_val) = text_val.get("layer_types") {
            let layer_types = layer_types_val.as_array().ok_or_else(|| {
                Error::from_reason("FishOmniConfig: text_config.layer_types must be an array")
            })?;
            let expected_len = text_config.num_layers as usize;
            if layer_types.len() != expected_len {
                return Err(Error::from_reason(format!(
                    "FishOmniConfig: text_config.layer_types length ({}) != num_hidden_layers ({expected_len})",
                    layer_types.len()
                )));
            }
            for (idx, entry) in layer_types.iter().enumerate() {
                let kind = entry.as_str().ok_or_else(|| {
                    Error::from_reason(format!(
                        "FishOmniConfig: text_config.layer_types[{idx}] must be a string"
                    ))
                })?;
                let expected = if text_config.is_linear_layer(idx) {
                    "linear_attention"
                } else {
                    "full_attention"
                };
                if kind != expected {
                    return Err(Error::from_reason(format!(
                        "FishOmniConfig: text_config.layer_types[{idx}] is '{kind}', \
                         expected '{expected}' for full_attention_interval={}",
                        text_config.full_attention_interval
                    )));
                }
            }
        }

        // Validate mlp_layer_types are all "moe" when declared in text_config.
        if let Some(mlp_types_val) = text_val.get("mlp_layer_types") {
            let mlp_types = mlp_types_val.as_array().ok_or_else(|| {
                Error::from_reason("FishOmniConfig: text_config.mlp_layer_types must be an array")
            })?;
            let expected_len = text_config.num_layers as usize;
            if mlp_types.len() != expected_len {
                return Err(Error::from_reason(format!(
                    "FishOmniConfig: text_config.mlp_layer_types length ({}) != num_hidden_layers ({expected_len})",
                    mlp_types.len()
                )));
            }
            for (idx, entry) in mlp_types.iter().enumerate() {
                let kind = entry.as_str().ok_or_else(|| {
                    Error::from_reason(format!(
                        "FishOmniConfig: text_config.mlp_layer_types[{idx}] must be a string"
                    ))
                })?;
                if kind != "moe" {
                    return Err(Error::from_reason(format!(
                        "FishOmniConfig: text_config.mlp_layer_types[{idx}] is '{kind}', expected 'moe'"
                    )));
                }
            }
        }

        let fish_audio_frontend: FishAudioFrontendConfig = match raw.get("fish_audio_frontend") {
            Some(val) if !val.is_null() => serde_json::from_value(val.clone()).map_err(|e| {
                Error::from_reason(format!(
                    "FishOmniConfig: failed to parse fish_audio_frontend: {e}"
                ))
            })?,
            _ => FishAudioFrontendConfig::default(),
        };

        let audio_pad_token_id =
            read_opt_i32(raw, "audio_pad_token_id").unwrap_or(DEFAULT_AUDIO_PAD_TOKEN_ID);
        let audio_start_token_id =
            read_opt_i32(raw, "audio_start_token_id").unwrap_or(DEFAULT_AUDIO_START_TOKEN_ID);
        let audio_end_token_id =
            read_opt_i32(raw, "audio_end_token_id").unwrap_or(DEFAULT_AUDIO_END_TOKEN_ID);

        let cfg = Self {
            audio_encoder_config,
            text_config,
            fish_audio_frontend,
            audio_pad_token_id,
            audio_start_token_id,
            audio_end_token_id,
            eos_token_id,
            pad_token_id,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate all audio encoder, frontend, and text backbone cross-invariants.
    pub fn validate(&self) -> Result<()> {
        self.audio_encoder_config.validate()?;
        self.fish_audio_frontend.validate()?;

        if self.fish_audio_frontend.sample_rate != SAMPLE_RATE
            || self.fish_audio_frontend.n_fft != N_FFT
            || self.fish_audio_frontend.win_length != WIN_LENGTH
            || self.fish_audio_frontend.hop_length != HOP_LENGTH
            || self.fish_audio_frontend.n_mels != N_MELS
            || self.fish_audio_frontend.pad_multiple != PAD_MULTIPLE
            || self.fish_audio_frontend.mel_center
        {
            return Err(Error::from_reason(format!(
                "FishOmniConfig: unsupported fish_audio_frontend settings \
                 (expected sample_rate={SAMPLE_RATE}, n_fft={N_FFT}, win_length={WIN_LENGTH}, \
                 hop_length={HOP_LENGTH}, n_mels={N_MELS}, pad_multiple={PAD_MULTIPLE}, \
                 mel_center=false; got {:?})",
                self.fish_audio_frontend
            )));
        }

        if self.audio_encoder_config.num_mel_bins != self.fish_audio_frontend.n_mels {
            return Err(Error::from_reason(format!(
                "FishOmniConfig: audio_encoder_config.num_mel_bins ({}) != fish_audio_frontend.n_mels ({})",
                self.audio_encoder_config.num_mel_bins, self.fish_audio_frontend.n_mels
            )));
        }

        let hidden_size = usize::try_from(self.text_config.hidden_size).map_err(|_| {
            Error::from_reason(format!(
                "FishOmniConfig: text_config.hidden_size must be positive, got {}",
                self.text_config.hidden_size
            ))
        })?;
        if self.audio_encoder_config.output_dim != hidden_size {
            return Err(Error::from_reason(format!(
                "FishOmniConfig: audio_encoder_config.output_dim ({}) != text_config.hidden_size ({hidden_size})",
                self.audio_encoder_config.output_dim
            )));
        }

        if let Some([left, right]) = self.audio_encoder_config.attention_window_size
            && (left < 0 || right != 0)
        {
            return Err(Error::from_reason(format!(
                "FishOmniConfig: expected a causal finite audio attention_window_size [left>=0, 0], got [{left}, {right}]"
            )));
        }

        if self.audio_pad_token_id < 0
            || self.audio_start_token_id < 0
            || self.audio_end_token_id < 0
        {
            return Err(Error::from_reason(
                "FishOmniConfig: audio special token IDs must be non-negative",
            ));
        }

        Ok(())
    }

    /// Resolve `<|audio_start|>` and `<|audio_end|>` token IDs from the loaded tokenizer
    /// (retaining configured fallbacks when absent) and verify `<|audio_pad|>` consistency.
    pub fn resolve_audio_tokens_from_tokenizer(
        &mut self,
        tokenizer: &Qwen3Tokenizer,
    ) -> Result<()> {
        if let Some(start_id) = tokenizer.token_to_id(AUDIO_START_TOKEN.to_string()) {
            self.audio_start_token_id = i32::try_from(start_id).map_err(|_| {
                Error::from_reason("FishOmniConfig: <|audio_start|> token ID exceeds i32")
            })?;
        }
        if let Some(end_id) = tokenizer.token_to_id(AUDIO_END_TOKEN.to_string()) {
            self.audio_end_token_id = i32::try_from(end_id).map_err(|_| {
                Error::from_reason("FishOmniConfig: <|audio_end|> token ID exceeds i32")
            })?;
        }
        if let Some(pad_id) = tokenizer.token_to_id(AUDIO_PAD_TOKEN.to_string()) {
            let pad_i32 = i32::try_from(pad_id).map_err(|_| {
                Error::from_reason("FishOmniConfig: <|audio_pad|> token ID exceeds i32")
            })?;
            if pad_i32 != self.audio_pad_token_id {
                return Err(Error::from_reason(format!(
                    "FishOmniConfig: tokenizer '{AUDIO_PAD_TOKEN}' ID ({pad_i32}) != config.audio_pad_token_id ({})",
                    self.audio_pad_token_id
                )));
            }
        }
        Ok(())
    }

    /// Approximate total parameter count across the causal audio encoder and Qwen3.5 MoE LM.
    pub fn num_parameters(&self) -> i64 {
        // Audio encoder parameters
        let enc = &self.audio_encoder_config;
        let ds = enc.downsample_hidden_size as i64;
        let d_model = enc.d_model as i64;
        let ffn = enc.encoder_ffn_dim as i64;
        let conv_in = enc.conv_out_in_features() as i64;
        let proj_h = enc.proj_hidden_size() as i64;
        let out_dim = enc.output_dim as i64;

        let mut total = (ds * 9 + ds) // conv2d1
            + (ds * ds * 9 + ds) // conv2d2
            + (ds * ds * 9 + ds) // conv2d3
            + (d_model * conv_in) // conv_out (no bias)
            + (enc.encoder_layers as i64)
                * (2 * d_model // self_attn_layer_norm
                    + 4 * (d_model * d_model + d_model) // q/k/v/out_proj
                    + 2 * d_model // final_layer_norm
                    + (ffn * d_model + ffn) // fc1
                    + (d_model * ffn + d_model)) // fc2
            + (2 * d_model) // ln_post
            + (proj_h * d_model + proj_h) // proj1
            + (out_dim * proj_h + out_dim); // proj2

        // Text MoE backbone parameters
        let tc = &self.text_config;
        let h = tc.hidden_size as i64;
        let v = tc.vocab_size as i64;
        let n = tc.num_layers.max(0) as usize;
        let dense_i = tc.intermediate_size as i64;

        total += v * h;
        if !tc.tie_word_embeddings {
            total += v * h;
        }

        let num_experts = tc.num_experts as i64;
        let moe_i = tc.moe_intermediate_size.unwrap_or(tc.intermediate_size) as i64;
        let shared_i = tc
            .shared_expert_intermediate_size
            .unwrap_or(tc.intermediate_size) as i64;
        let kd = tc.linear_key_dim() as i64;
        let vd = tc.linear_value_dim() as i64;

        for layer_idx in 0..n {
            if tc.is_linear_layer(layer_idx) {
                let num_vh = tc.linear_num_value_heads as i64;
                let vhd = tc.linear_value_head_dim as i64;
                total += h * (kd * 2 + vd * 2)
                    + h * (num_vh * 2)
                    + (kd * 2 + vd) * tc.linear_conv_kernel_dim as i64
                    + vd * h
                    + num_vh
                    + num_vh
                    + vhd;
            } else {
                let d = tc.head_dim as i64;
                let q_dim = tc.num_heads as i64 * d;
                let kv_dim = tc.num_kv_heads as i64 * d;
                total += h * q_dim * 2 + h * kv_dim * 2 + q_dim * h + d * 2;
            }

            if tc.is_moe_layer(layer_idx) {
                total += h * num_experts + num_experts * 3 * h * moe_i + 3 * h * shared_i + h;
            } else {
                total += 3 * h * dense_i;
            }
            total += h * 2;
        }
        total += h;
        total
    }

    /// Convert to the N-API configuration summary object.
    pub fn to_napi(&self) -> FishOmniConfigNapi {
        FishOmniConfigNapi {
            hidden_size: self.text_config.hidden_size,
            num_layers: self.text_config.num_layers,
            vocab_size: self.text_config.vocab_size,
            num_experts: self.text_config.num_experts,
            num_experts_per_tok: self.text_config.num_experts_per_tok,
            max_position_embeddings: self.text_config.max_position_embeddings,
            audio_pad_token_id: self.audio_pad_token_id,
            audio_start_token_id: self.audio_start_token_id,
            audio_end_token_id: self.audio_end_token_id,
            eos_token_id: self.eos_token_id,
            pad_token_id: self.pad_token_id,
            sample_rate: self.fish_audio_frontend.sample_rate,
            encoder_layers: self.audio_encoder_config.encoder_layers as u32,
            encoder_output_dim: self.audio_encoder_config.output_dim as u32,
        }
    }

    /// Context window snapshot surfaced to `ChatSession` preflight and HTTP admission.
    pub fn context_limits(&self) -> FishOmniContextLimits {
        let window = u32::try_from(self.text_config.max_position_embeddings).unwrap_or(0);
        FishOmniContextLimits {
            trained_window_tokens: window,
            effective_window_tokens: window,
            paged_block_capacity: 0,
            paged_block_size: 0,
            rest_of_window_output_budget: Some(true),
        }
    }
}
