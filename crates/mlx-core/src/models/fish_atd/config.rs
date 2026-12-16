//! Configuration parser and validator for `fishaudio/realtime1-mini-atd` (`model_type = "fish_atd"`).

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use napi::bindgen_prelude::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::models::fish_audio::{
    FishAudioEncoderConfig, FishAudioFrontendConfig, HOP_LENGTH, N_FFT, N_MELS, SAMPLE_RATE,
    WIN_LENGTH, get_feat_extract_output_lengths,
};
use crate::models::qwen3_5::Qwen3_5Config;

use super::decode_chain::{
    AggregatorParams, DEFAULT_VOICE_REARM, HARD_RESET_CHUNKS, RESET_QUIET_CHUNKS,
    SOFT_RESET_CHUNKS, TURN_TOKEN_ORDER, is_background_token,
};

fn default_chunk_duration_sec() -> f64 {
    0.32
}
fn default_tokens_per_chunk() -> usize {
    8
}
fn default_audio_slots_per_chunk() -> usize {
    4
}
fn default_chunk_frames() -> usize {
    300
}
fn default_chunk_encoder_frames() -> [usize; 2] {
    [35, 39]
}
fn default_preroll_chunks() -> usize {
    4
}
fn default_max_chunks() -> usize {
    HARD_RESET_CHUNKS
}
fn default_mel_calibration() -> FishAudioFrontendConfig {
    FishAudioFrontendConfig::atd_default()
}
fn default_theta() -> f64 {
    0.6
}
fn default_theta_ev() -> f64 {
    0.2
}
fn default_tol() -> usize {
    2
}
fn default_voice_rearm() -> Vec<String> {
    DEFAULT_VOICE_REARM.iter().map(|&s| s.to_owned()).collect()
}
fn default_k_confirm() -> usize {
    2
}
fn default_max_silent_chunks() -> usize {
    6
}
fn default_confirm_extra_chunks() -> usize {
    1
}
fn default_soft_reset_chunks() -> usize {
    SOFT_RESET_CHUNKS
}
fn default_hard_reset_chunks() -> usize {
    HARD_RESET_CHUNKS
}
fn default_reset_quiet_chunks() -> usize {
    RESET_QUIET_CHUNKS
}

/// Assistant playback state token IDs (`<|asst_playing|>` and `<|asst_idle|>`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FishAtdStateTokenIds {
    pub playing: i32,
    pub idle: i32,
}

/// Default post-processing decode chain thresholds from `turn_detection.decode_defaults`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FishAtdDecodeDefaults {
    #[serde(default = "default_theta")]
    pub theta: f64,
    #[serde(default = "default_theta_ev")]
    pub theta_ev: f64,
    #[serde(default = "default_tol")]
    pub tol: usize,
    #[serde(default = "default_voice_rearm")]
    pub voice_rearm: Vec<String>,
    #[serde(default = "default_k_confirm")]
    pub k_confirm: usize,
    #[serde(default = "default_max_silent_chunks")]
    pub max_silent_chunks: usize,
    #[serde(default = "default_confirm_extra_chunks")]
    pub confirm_extra_chunks: usize,
    #[serde(default = "default_soft_reset_chunks")]
    pub soft_reset_chunks: usize,
    #[serde(default = "default_hard_reset_chunks")]
    pub hard_reset_chunks: usize,
    #[serde(default = "default_reset_quiet_chunks")]
    pub reset_quiet_chunks: usize,
}

impl Default for FishAtdDecodeDefaults {
    fn default() -> Self {
        Self {
            theta: default_theta(),
            theta_ev: default_theta_ev(),
            tol: default_tol(),
            voice_rearm: default_voice_rearm(),
            k_confirm: default_k_confirm(),
            max_silent_chunks: default_max_silent_chunks(),
            confirm_extra_chunks: default_confirm_extra_chunks(),
            soft_reset_chunks: default_soft_reset_chunks(),
            hard_reset_chunks: default_hard_reset_chunks(),
            reset_quiet_chunks: default_reset_quiet_chunks(),
        }
    }
}

impl FishAtdDecodeDefaults {
    /// Convert into validated [`AggregatorParams`].
    pub fn to_aggregator_params(&self) -> Result<AggregatorParams> {
        let params = AggregatorParams {
            theta: self.theta,
            theta_ev: self.theta_ev,
            tol: self.tol,
            voice_rearm: self.voice_rearm.clone(),
            label_theta: Vec::new(),
        };
        params.validate()?;
        Ok(params)
    }
}

/// Turn-detection streaming contract block (`turn_detection` in `config.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FishAtdTurnConfig {
    #[serde(default = "default_chunk_duration_sec")]
    pub chunk_duration_sec: f64,
    #[serde(default = "default_tokens_per_chunk")]
    pub tokens_per_chunk: usize,
    #[serde(default = "default_audio_slots_per_chunk")]
    pub audio_slots_per_chunk: usize,
    #[serde(default = "default_chunk_frames")]
    pub chunk_frames: usize,
    #[serde(default = "default_chunk_encoder_frames")]
    pub chunk_encoder_frames: [usize; 2],
    #[serde(default = "default_preroll_chunks")]
    pub preroll_chunks: usize,
    #[serde(default = "default_max_chunks")]
    pub max_chunks: usize,
    pub turn_token_ids: Vec<i32>,
    pub turn_token_names: Vec<String>,
    #[serde(default)]
    pub background_token_ids: Vec<i32>,
    pub state_token_ids: FishAtdStateTokenIds,
    pub turn_slot_token_id: i32,
    pub audio_start_token_id: i32,
    pub audio_end_token_id: i32,
    pub audio_pad_token_id: i32,
    #[serde(default = "default_mel_calibration")]
    pub mel_calibration: FishAudioFrontendConfig,
    #[serde(default)]
    pub decode_defaults: FishAtdDecodeDefaults,
}

impl FishAtdTurnConfig {
    /// Resolve the vocabulary token ID for a turn token name (e.g. `<|background_user_silent|>`).
    pub fn turn_token_id_for_name(&self, name: &str) -> Result<i32> {
        let idx = self
            .turn_token_names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "FishAtdTurnConfig: unknown turn token name '{name}'"
                ))
            })?;
        self.turn_token_ids.get(idx).copied().ok_or_else(|| {
            Error::from_reason(format!(
                "FishAtdTurnConfig: turn_token_ids missing index {idx} for '{name}'"
            ))
        })
    }

    /// Maximum allowed hard reset chunk limit (`min(decode_defaults.hard_reset_chunks, max_chunks, 2000)`).
    pub fn max_hard_reset_chunks(&self) -> usize {
        self.decode_defaults
            .hard_reset_chunks
            .min(self.max_chunks)
            .min(HARD_RESET_CHUNKS)
    }
}

/// Top-level configuration for `fishaudio/realtime1-mini-atd` (`model_type = "fish_atd"`).
#[derive(Debug, Clone)]
pub struct FishAtdConfig {
    pub audio_encoder_config: FishAudioEncoderConfig,
    pub text_config: Qwen3_5Config,
    pub turn_detection: FishAtdTurnConfig,
}

fn validate_text_config_invariants(raw: &Value, text_config: &Qwen3_5Config) -> Result<()> {
    let text_obj = raw.get("text_config").unwrap_or(raw);
    let num_layers = usize::try_from(text_config.num_layers).map_err(|_| {
        Error::from_reason(format!(
            "FishAtdConfig: text_config.num_layers must be > 0, got {}",
            text_config.num_layers
        ))
    })?;

    if let Some(layer_types_val) = text_obj.get("layer_types") {
        let arr = layer_types_val.as_array().ok_or_else(|| {
            Error::from_reason("FishAtdConfig: text_config.layer_types must be an array")
        })?;
        if arr.len() != num_layers {
            return Err(Error::from_reason(format!(
                "FishAtdConfig: text_config.layer_types has {} entries, expected {num_layers}",
                arr.len()
            )));
        }
        for (i, item) in arr.iter().enumerate() {
            let actual = item.as_str().ok_or_else(|| {
                Error::from_reason(format!(
                    "FishAtdConfig: text_config.layer_types[{i}] must be a string"
                ))
            })?;
            let expected = if text_config.is_linear_layer(i) {
                "linear_attention"
            } else {
                "full_attention"
            };
            if actual != expected {
                return Err(Error::from_reason(format!(
                    "FishAtdConfig: text_config.layer_types[{i}] is '{actual}', expected '{expected}' \
                     for full_attention_interval={}",
                    text_config.full_attention_interval
                )));
            }
        }
    }

    if let Some(mlp_types_val) = text_obj.get("mlp_layer_types") {
        let arr = mlp_types_val.as_array().ok_or_else(|| {
            Error::from_reason("FishAtdConfig: text_config.mlp_layer_types must be an array")
        })?;
        if arr.len() != num_layers {
            return Err(Error::from_reason(format!(
                "FishAtdConfig: text_config.mlp_layer_types has {} entries, expected {num_layers}",
                arr.len()
            )));
        }
        for (i, item) in arr.iter().enumerate() {
            let actual = item.as_str().ok_or_else(|| {
                Error::from_reason(format!(
                    "FishAtdConfig: text_config.mlp_layer_types[{i}] must be a string"
                ))
            })?;
            if actual != "dense" {
                return Err(Error::from_reason(format!(
                    "FishAtdConfig: text_config.mlp_layer_types[{i}] is '{actual}', only 'dense' is supported"
                )));
            }
        }
    }

    if let Some(zero_centered) = text_obj
        .get("layernorm_zero_centered_gamma")
        .and_then(Value::as_bool)
        && !zero_centered
    {
        return Err(Error::from_reason(
            "FishAtdConfig: text_config.layernorm_zero_centered_gamma=false is not supported",
        ));
    }
    if let Some(attn_gate) = text_obj.get("attn_output_gate").and_then(Value::as_bool)
        && !attn_gate
    {
        return Err(Error::from_reason(
            "FishAtdConfig: text_config.attn_output_gate=false is not supported",
        ));
    }
    if let Some(qk_norm) = text_obj.get("use_qk_norm").and_then(Value::as_bool)
        && !qk_norm
    {
        return Err(Error::from_reason(
            "FishAtdConfig: text_config.use_qk_norm=false is not supported",
        ));
    }
    if let Some(interleaved) = text_obj.get("rotary_interleaved").and_then(Value::as_bool)
        && interleaved
    {
        return Err(Error::from_reason(
            "FishAtdConfig: text_config.rotary_interleaved=true is not supported",
        ));
    }

    Ok(())
}

impl FishAtdConfig {
    /// Parse and validate a `FishAtdConfig` from raw `config.json` JSON.
    pub fn from_json_value(raw: &Value) -> Result<Self> {
        if let Some(model_type) = raw.get("model_type").and_then(Value::as_str)
            && model_type != "fish_atd"
        {
            return Err(Error::from_reason(format!(
                "FishAtdConfig: expected model_type='fish_atd', got '{model_type}'"
            )));
        }

        let audio_val = raw.get("audio_encoder_config").ok_or_else(|| {
            Error::from_reason("FishAtdConfig: missing required 'audio_encoder_config' block")
        })?;
        let audio_encoder_config: FishAudioEncoderConfig =
            serde_json::from_value(audio_val.clone()).map_err(|e| {
                Error::from_reason(format!(
                    "FishAtdConfig: failed to parse audio_encoder_config: {e}"
                ))
            })?;

        let mut text_config = crate::models::qwen3_5::persistence::parse_config(raw)?;
        text_config.n_mtp_layers = 0;
        text_config.kv_format = Some("bf16".to_owned());
        validate_text_config_invariants(raw, &text_config)?;

        let td_val = raw.get("turn_detection").ok_or_else(|| {
            Error::from_reason("FishAtdConfig: missing required 'turn_detection' block")
        })?;
        let turn_detection: FishAtdTurnConfig =
            serde_json::from_value(td_val.clone()).map_err(|e| {
                Error::from_reason(format!(
                    "FishAtdConfig: failed to parse turn_detection: {e}"
                ))
            })?;

        let config = Self {
            audio_encoder_config,
            text_config,
            turn_detection,
        };
        config.validate()?;
        Ok(config)
    }

    /// Load and validate `config.json` (plus optional `mel_calibration.json` override) from `dir`.
    pub fn load_from_dir(dir: &Path) -> Result<(Self, Value)> {
        let config_path = dir.join("config.json");
        let config_text = fs::read_to_string(&config_path).map_err(|e| {
            Error::from_reason(format!(
                "FishAtdConfig: failed to read {}: {e}",
                config_path.display()
            ))
        })?;
        let raw: Value = serde_json::from_str(&config_text).map_err(|e| {
            Error::from_reason(format!(
                "FishAtdConfig: failed to parse {}: {e}",
                config_path.display()
            ))
        })?;
        let mut config = Self::from_json_value(&raw)?;

        let cal_path = dir.join("mel_calibration.json");
        if cal_path.is_file() {
            let cal_text = fs::read_to_string(&cal_path).map_err(|e| {
                Error::from_reason(format!(
                    "FishAtdConfig: failed to read {}: {e}",
                    cal_path.display()
                ))
            })?;
            let cal: FishAudioFrontendConfig = serde_json::from_str(&cal_text).map_err(|e| {
                Error::from_reason(format!(
                    "FishAtdConfig: failed to parse {}: {e}",
                    cal_path.display()
                ))
            })?;
            config.turn_detection.mel_calibration = cal;
            config.validate()?;
        }

        Ok((config, raw))
    }

    /// Validate all audio encoder, text backbone, mel calibration, and turn-detection invariants.
    pub fn validate(&self) -> Result<()> {
        self.audio_encoder_config.validate()?;
        let td = &self.turn_detection;
        let cal = &td.mel_calibration;
        cal.validate()?;

        if cal.sample_rate != SAMPLE_RATE
            || cal.n_fft != N_FFT
            || cal.win_length != WIN_LENGTH
            || cal.hop_length != HOP_LENGTH
            || cal.n_mels != N_MELS
        {
            return Err(Error::from_reason(format!(
                "FishAtdConfig: unsupported mel_calibration geometry (sr={}, n_fft={}, win={}, hop={}, n_mels={}); \
                 expected ({SAMPLE_RATE}, {N_FFT}, {WIN_LENGTH}, {HOP_LENGTH}, {N_MELS})",
                cal.sample_rate, cal.n_fft, cal.win_length, cal.hop_length, cal.n_mels
            )));
        }
        if cal.floor.is_none() {
            return Err(Error::from_reason(
                "FishAtdConfig: mel_calibration.floor is required for ATD fixed-floor streaming",
            ));
        }

        if self.audio_encoder_config.num_mel_bins != cal.n_mels {
            return Err(Error::from_reason(format!(
                "FishAtdConfig: audio_encoder_config.num_mel_bins ({}) != mel_calibration.n_mels ({})",
                self.audio_encoder_config.num_mel_bins, cal.n_mels
            )));
        }

        let hidden_size = usize::try_from(self.text_config.hidden_size).map_err(|_| {
            Error::from_reason(format!(
                "FishAtdConfig: text_config.hidden_size must be > 0, got {}",
                self.text_config.hidden_size
            ))
        })?;
        if self.audio_encoder_config.output_dim != hidden_size {
            return Err(Error::from_reason(format!(
                "FishAtdConfig: audio_encoder_config.output_dim ({}) != text_config.hidden_size ({hidden_size})",
                self.audio_encoder_config.output_dim
            )));
        }

        if !td.chunk_duration_sec.is_finite() || td.chunk_duration_sec <= 0.0 {
            return Err(Error::from_reason(format!(
                "FishAtdConfig: chunk_duration_sec must be finite and > 0, got {}",
                td.chunk_duration_sec
            )));
        }
        if td.tokens_per_chunk != 8 {
            return Err(Error::from_reason(format!(
                "FishAtdConfig: tokens_per_chunk must be 8, got {}",
                td.tokens_per_chunk
            )));
        }
        if td.chunk_frames == 0 {
            return Err(Error::from_reason(
                "FishAtdConfig: chunk_frames must be > 0",
            ));
        }

        let [lo, hi] = td.chunk_encoder_frames;
        let enc_total = get_feat_extract_output_lengths(td.chunk_frames);
        if lo >= hi || hi > enc_total {
            return Err(Error::from_reason(format!(
                "FishAtdConfig: invalid chunk_encoder_frames [{lo}, {hi}] for chunk_frames={} (encoder outputs {enc_total} frames)",
                td.chunk_frames
            )));
        }
        let slice_slots = hi - lo;
        if td.audio_slots_per_chunk != slice_slots || td.audio_slots_per_chunk != 4 {
            return Err(Error::from_reason(format!(
                "FishAtdConfig: audio_slots_per_chunk ({}) must equal chunk_encoder_frames[1] - chunk_encoder_frames[0] ({slice_slots}) and equal 4",
                td.audio_slots_per_chunk
            )));
        }

        if td.max_chunks == 0 {
            return Err(Error::from_reason("FishAtdConfig: max_chunks must be > 0"));
        }

        if td.turn_token_ids.len() != 8 || td.turn_token_names.len() != 8 {
            return Err(Error::from_reason(format!(
                "FishAtdConfig: turn_token_ids ({}) and turn_token_names ({}) must both have length 8",
                td.turn_token_ids.len(),
                td.turn_token_names.len()
            )));
        }

        let name_set: HashSet<&str> = td.turn_token_names.iter().map(String::as_str).collect();
        if name_set.len() != 8 {
            return Err(Error::from_reason(
                "FishAtdConfig: turn_token_names must contain 8 distinct tokens",
            ));
        }
        for &required_tok in &TURN_TOKEN_ORDER {
            if !name_set.contains(required_tok) {
                return Err(Error::from_reason(format!(
                    "FishAtdConfig: turn_token_names missing required token '{required_tok}'"
                )));
            }
        }

        let vocab_size = self.text_config.vocab_size;
        let check_id = |label: &str, tid: i32| -> Result<()> {
            if tid < 0 || tid >= vocab_size {
                return Err(Error::from_reason(format!(
                    "FishAtdConfig: {label}={tid} out of vocab range [0, {vocab_size})"
                )));
            }
            Ok(())
        };
        for (i, &tid) in td.turn_token_ids.iter().enumerate() {
            check_id(&format!("turn_token_ids[{i}]"), tid)?;
        }
        for (i, &tid) in td.background_token_ids.iter().enumerate() {
            check_id(&format!("background_token_ids[{i}]"), tid)?;
            let matched = td
                .turn_token_ids
                .iter()
                .zip(td.turn_token_names.iter())
                .find(|&(&t, _)| t == tid)
                .is_some_and(|(_, name)| is_background_token(name));
            if !matched {
                return Err(Error::from_reason(format!(
                    "FishAtdConfig: background_token_ids[{i}]={tid} does not correspond to a background turn token"
                )));
            }
        }
        check_id("state_token_ids.playing", td.state_token_ids.playing)?;
        check_id("state_token_ids.idle", td.state_token_ids.idle)?;
        check_id("turn_slot_token_id", td.turn_slot_token_id)?;
        check_id("audio_start_token_id", td.audio_start_token_id)?;
        check_id("audio_end_token_id", td.audio_end_token_id)?;
        check_id("audio_pad_token_id", td.audio_pad_token_id)?;

        td.decode_defaults.to_aggregator_params()?;
        let max_hard = td.max_hard_reset_chunks();
        if max_hard <= td.decode_defaults.soft_reset_chunks {
            return Err(Error::from_reason(format!(
                "FishAtdConfig: effective hard_reset_chunks ({max_hard}) must exceed soft_reset_chunks ({})",
                td.decode_defaults.soft_reset_chunks
            )));
        }

        Ok(())
    }
}
