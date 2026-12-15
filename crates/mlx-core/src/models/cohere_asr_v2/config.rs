use std::path::Path;

use napi::bindgen_prelude::{Error, Result};
use serde::Deserialize;
use tokenizers::Tokenizer;

/// ISO 639-1 language codes supported by Cohere-ASR v2 checkpoints.
pub const SUPPORTED_LANGUAGES: [&str; 14] = [
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

/// Verified special token IDs from `CohereLabs/cohere-transcribe-2.0` (`tokenizer.json`).
/// Used only as a fallback when a tokenizer lookup returns `None`.
pub const DEFAULT_PAD_TOKEN_ID: u32 = 2;
pub const DEFAULT_EOS_TOKEN_ID: u32 = 3;
pub const DEFAULT_BOS_TOKEN_ID: u32 = 4;
pub const DEFAULT_START_OF_TRANSCRIPT_TOKEN_ID: u32 = 4;
pub const DEFAULT_PNC_TOKEN_ID: u32 = 5;
pub const DEFAULT_NOPNC_TOKEN_ID: u32 = 6;
pub const DEFAULT_START_OF_CONTEXT_TOKEN_ID: u32 = 7;
pub const DEFAULT_UNKLANG_TOKEN_ID: u32 = 21;
pub const DEFAULT_VERBATIM_TOKEN_ID: u32 = 221;
pub const DEFAULT_CLEAN_TOKEN_ID: u32 = 222;
pub const DEFAULT_DECODER_START_TOKEN_ID: u32 = 13764;

/// Transcript style requested in the decoder prompt.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TranscriptMode {
    /// Keep disfluencies such as fillers and repetitions (`<|verbatim|>`).
    #[default]
    Verbatim,
    /// Remove disfluencies (`<|clean|>`).
    Clean,
}

impl TranscriptMode {
    pub fn as_token_str(self) -> &'static str {
        match self {
            Self::Verbatim => "<|verbatim|>",
            Self::Clean => "<|clean|>",
        }
    }

    pub fn from_str_opt(value: Option<&str>) -> std::result::Result<Self, String> {
        match value.map(str::trim).filter(|s| !s.is_empty()) {
            None => Ok(Self::Verbatim),
            Some(s) if s.eq_ignore_ascii_case("verbatim") => Ok(Self::Verbatim),
            Some(s) if s.eq_ignore_ascii_case("clean") => Ok(Self::Clean),
            Some(other) => Err(format!(
                "Unsupported Cohere-ASR transcript_mode: '{other}'. Expected 'verbatim' or 'clean'."
            )),
        }
    }
}

/// Word timestamp alignment mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TimestampMode {
    /// Do not compute word timestamps.
    #[default]
    None,
    /// Coarse 80 ms timestamps from the CTC word-timestamp head only.
    Ctc,
    /// 10 ms refined word timestamps from CTC + word-boundary head DP.
    Word,
}

impl TimestampMode {
    pub fn from_str_opt(value: Option<&str>) -> std::result::Result<Self, String> {
        match value.map(str::trim).filter(|s| !s.is_empty()) {
            None => Ok(Self::None),
            Some(s) if s.eq_ignore_ascii_case("none") => Ok(Self::None),
            Some(s) if s.eq_ignore_ascii_case("ctc") => Ok(Self::Ctc),
            Some(s) if s.eq_ignore_ascii_case("word") => Ok(Self::Word),
            Some(other) => Err(format!(
                "Unsupported Cohere-ASR timestamp mode: '{other}'. Expected 'none', 'ctc', or 'word'."
            )),
        }
    }
}

fn default_true() -> bool {
    true
}
fn default_model_type() -> String {
    "cohere_asr_v2".to_owned()
}
fn default_silu() -> String {
    "silu".to_owned()
}
fn default_gelu() -> String {
    "gelu".to_owned()
}
fn default_rope_theta() -> f64 {
    10_000.0
}
fn default_rms_norm_eps() -> f64 {
    2.44140625e-10
}
fn default_encoder_hidden_size() -> usize {
    1280
}
fn default_encoder_num_hidden_layers() -> usize {
    48
}
fn default_encoder_num_attention_heads() -> usize {
    8
}
fn default_encoder_intermediate_size() -> usize {
    3840
}
fn default_conv_kernel_size() -> usize {
    9
}
fn default_subsampling_factor() -> usize {
    8
}
fn default_subsampling_conv_channels() -> usize {
    256
}
fn default_subsampling_conv_kernel_size() -> usize {
    3
}
fn default_subsampling_conv_stride() -> usize {
    2
}
fn default_num_mel_bins() -> usize {
    128
}
fn default_ff_residual_scale() -> f64 {
    0.5
}
fn default_decoder_hidden_size() -> usize {
    1024
}
fn default_decoder_num_hidden_layers() -> usize {
    8
}
fn default_decoder_num_attention_heads() -> usize {
    8
}
fn default_decoder_num_key_value_heads() -> usize {
    4
}
fn default_decoder_intermediate_size() -> usize {
    3072
}
fn default_max_position_embeddings() -> usize {
    4096
}
fn default_vocab_size() -> usize {
    16384
}
fn default_pad_token_id() -> u32 {
    DEFAULT_PAD_TOKEN_ID
}
fn default_bos_token_id() -> u32 {
    DEFAULT_BOS_TOKEN_ID
}
fn default_eos_token_id() -> u32 {
    DEFAULT_EOS_TOKEN_ID
}
fn default_decoder_start_token_id() -> u32 {
    DEFAULT_DECODER_START_TOKEN_ID
}
fn default_word_timestamp_layer() -> usize {
    8
}
fn default_word_boundary_layer() -> usize {
    24
}
fn default_alignment_vocab_size() -> usize {
    14965
}
fn default_alignment_hidden_size() -> usize {
    256
}
fn default_alignment_kernel_size() -> usize {
    5
}
fn default_word_boundary_dilations() -> Vec<usize> {
    vec![1, 2, 4, 8]
}
fn default_sampling_rate() -> u32 {
    16_000
}
fn default_feature_size() -> usize {
    128
}
fn default_n_fft() -> usize {
    512
}
fn default_win_length() -> usize {
    400
}
fn default_hop_length() -> usize {
    160
}
fn default_preemphasis() -> f64 {
    0.97
}
fn default_dither() -> f64 {
    1e-5
}
fn default_max_audio_clip_s() -> f64 {
    35.0
}
fn default_overlap_chunk_second() -> f64 {
    5.0
}
fn default_min_energy_window_samples() -> usize {
    1600
}
fn default_word_boundary_window() -> usize {
    48
}
fn default_word_boundary_penalty() -> f64 {
    0.05
}
fn default_word_boundary_min_duration() -> usize {
    6
}

/// Rotary position embedding parameters (`rope_parameters` in HF `config.json`).
#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub rope_type: Option<String>,
}

impl Default for RopeParameters {
    fn default() -> Self {
        Self {
            rope_theta: default_rope_theta(),
            rope_type: Some("default".to_owned()),
        }
    }
}

/// FastConformer encoder configuration (`encoder_config` in `config.json`).
/// Supports both `cohere-transcribe-2.0` (48L / 1280) and `cohere-transcribe-2.0-nano` (24L / 768).
#[derive(Debug, Clone, Deserialize)]
pub struct CohereAsrV2EncoderConfig {
    #[serde(default = "default_encoder_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_encoder_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_encoder_num_attention_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_encoder_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_silu")]
    pub hidden_act: String,
    #[serde(default = "default_silu", alias = "subsampler_hidden_act")]
    pub subsampling_act: String,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default = "default_true")]
    pub attention_output_bias: bool,
    #[serde(default = "default_true")]
    pub mlp_bias: bool,
    #[serde(default = "default_true")]
    pub convolution_bias: bool,
    #[serde(default = "default_true")]
    pub qk_norm: bool,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub rope_parameters: RopeParameters,
    #[serde(default = "default_conv_kernel_size")]
    pub conv_kernel_size: usize,
    #[serde(default = "default_subsampling_factor")]
    pub subsampling_factor: usize,
    #[serde(default = "default_subsampling_conv_channels")]
    pub subsampling_conv_channels: usize,
    #[serde(default = "default_subsampling_conv_kernel_size")]
    pub subsampling_conv_kernel_size: usize,
    #[serde(default = "default_subsampling_conv_stride")]
    pub subsampling_conv_stride: usize,
    #[serde(default = "default_num_mel_bins")]
    pub num_mel_bins: usize,
    #[serde(default = "default_ff_residual_scale")]
    pub feed_forward_residual_scale: f64,
}

impl Default for CohereAsrV2EncoderConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_encoder_hidden_size(),
            num_hidden_layers: default_encoder_num_hidden_layers(),
            num_attention_heads: default_encoder_num_attention_heads(),
            intermediate_size: default_encoder_intermediate_size(),
            hidden_act: default_silu(),
            subsampling_act: default_silu(),
            attention_bias: false,
            attention_output_bias: true,
            mlp_bias: true,
            convolution_bias: true,
            qk_norm: true,
            rms_norm_eps: default_rms_norm_eps(),
            rope_parameters: RopeParameters::default(),
            conv_kernel_size: default_conv_kernel_size(),
            subsampling_factor: default_subsampling_factor(),
            subsampling_conv_channels: default_subsampling_conv_channels(),
            subsampling_conv_kernel_size: default_subsampling_conv_kernel_size(),
            subsampling_conv_stride: default_subsampling_conv_stride(),
            num_mel_bins: default_num_mel_bins(),
            feed_forward_residual_scale: default_ff_residual_scale(),
        }
    }
}

impl CohereAsrV2EncoderConfig {
    pub fn head_dim(&self) -> usize {
        if self.num_attention_heads == 0 {
            return 0;
        }
        self.hidden_size / self.num_attention_heads
    }

    pub fn rope_theta(&self) -> f64 {
        self.rope_parameters.rope_theta
    }
}

#[derive(Debug, Clone, Deserialize)]
struct RawCohereAsrV2DecoderConfig {
    #[serde(default = "default_decoder_hidden_size")]
    hidden_size: usize,
    #[serde(default)]
    encoder_hidden_size: Option<usize>,
    #[serde(default = "default_decoder_num_hidden_layers")]
    num_hidden_layers: usize,
    #[serde(default = "default_decoder_num_attention_heads")]
    num_attention_heads: usize,
    #[serde(default = "default_decoder_num_key_value_heads")]
    num_key_value_heads: usize,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default = "default_decoder_intermediate_size")]
    intermediate_size: usize,
    #[serde(default = "default_silu")]
    hidden_act: String,
    #[serde(default = "default_rms_norm_eps")]
    rms_norm_eps: f64,
    #[serde(default)]
    rope_parameters: RopeParameters,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    mlp_bias: bool,
    #[serde(default = "default_max_position_embeddings")]
    max_position_embeddings: usize,
    #[serde(default = "default_vocab_size")]
    vocab_size: usize,
    #[serde(default = "default_pad_token_id")]
    pad_token_id: u32,
    #[serde(default = "default_bos_token_id")]
    bos_token_id: u32,
    #[serde(default = "default_eos_token_id")]
    eos_token_id: u32,
}

/// Transformer decoder configuration (`decoder_config` in `config.json`).
/// Supports both `cohere-transcribe-2.0` (8L) and `cohere-transcribe-2.0-nano` (4L).
#[derive(Debug, Clone, Deserialize)]
#[serde(from = "RawCohereAsrV2DecoderConfig")]
pub struct CohereAsrV2DecoderConfig {
    pub hidden_size: usize,
    pub encoder_hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub hidden_act: String,
    pub rms_norm_eps: f64,
    pub rope_parameters: RopeParameters,
    pub attention_bias: bool,
    pub mlp_bias: bool,
    pub max_position_embeddings: usize,
    pub vocab_size: usize,
    pub pad_token_id: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
}

impl From<RawCohereAsrV2DecoderConfig> for CohereAsrV2DecoderConfig {
    fn from(raw: RawCohereAsrV2DecoderConfig) -> Self {
        let head_dim = raw.head_dim.unwrap_or_else(|| {
            if raw.num_attention_heads > 0 {
                raw.hidden_size / raw.num_attention_heads
            } else {
                128
            }
        });
        Self {
            hidden_size: raw.hidden_size,
            encoder_hidden_size: raw
                .encoder_hidden_size
                .unwrap_or_else(default_encoder_hidden_size),
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            head_dim,
            intermediate_size: raw.intermediate_size,
            hidden_act: raw.hidden_act,
            rms_norm_eps: raw.rms_norm_eps,
            rope_parameters: raw.rope_parameters,
            attention_bias: raw.attention_bias,
            mlp_bias: raw.mlp_bias,
            max_position_embeddings: raw.max_position_embeddings,
            vocab_size: raw.vocab_size,
            pad_token_id: raw.pad_token_id,
            bos_token_id: raw.bos_token_id,
            eos_token_id: raw.eos_token_id,
        }
    }
}

impl Default for CohereAsrV2DecoderConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_decoder_hidden_size(),
            encoder_hidden_size: default_encoder_hidden_size(),
            num_hidden_layers: default_decoder_num_hidden_layers(),
            num_attention_heads: default_decoder_num_attention_heads(),
            num_key_value_heads: default_decoder_num_key_value_heads(),
            head_dim: default_decoder_hidden_size() / default_decoder_num_attention_heads(),
            intermediate_size: default_decoder_intermediate_size(),
            hidden_act: default_silu(),
            rms_norm_eps: default_rms_norm_eps(),
            rope_parameters: RopeParameters::default(),
            attention_bias: false,
            mlp_bias: false,
            max_position_embeddings: default_max_position_embeddings(),
            vocab_size: default_vocab_size(),
            pad_token_id: default_pad_token_id(),
            bos_token_id: default_bos_token_id(),
            eos_token_id: default_eos_token_id(),
        }
    }
}

impl CohereAsrV2DecoderConfig {
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn rope_theta(&self) -> f64 {
        self.rope_parameters.rope_theta
    }
}

/// Alignment head configuration (`alignment_head_config` in `config.json`).
#[derive(Debug, Clone, Deserialize)]
pub struct CohereAsrV2AlignmentHeadConfig {
    #[serde(default = "default_word_timestamp_layer")]
    pub word_timestamp_layer: usize,
    #[serde(default = "default_word_boundary_layer")]
    pub word_boundary_layer: usize,
    #[serde(default = "default_alignment_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_alignment_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_alignment_kernel_size")]
    pub kernel_size: usize,
    #[serde(default = "default_word_boundary_dilations")]
    pub word_boundary_dilations: Vec<usize>,
    #[serde(default = "default_gelu")]
    pub hidden_act: String,
}

impl Default for CohereAsrV2AlignmentHeadConfig {
    fn default() -> Self {
        Self {
            word_timestamp_layer: default_word_timestamp_layer(),
            word_boundary_layer: default_word_boundary_layer(),
            vocab_size: default_alignment_vocab_size(),
            hidden_size: default_alignment_hidden_size(),
            kernel_size: default_alignment_kernel_size(),
            word_boundary_dilations: default_word_boundary_dilations(),
            hidden_act: default_gelu(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct RawCohereAsrV2Config {
    #[serde(default = "default_model_type")]
    model_type: String,
    #[serde(default)]
    encoder_config: CohereAsrV2EncoderConfig,
    #[serde(default)]
    decoder_config: Option<RawCohereAsrV2DecoderConfig>,
    #[serde(default)]
    alignment_head_config: Option<CohereAsrV2AlignmentHeadConfig>,
    #[serde(default = "default_vocab_size")]
    vocab_size: usize,
    #[serde(default = "default_true")]
    tie_word_embeddings: bool,
    #[serde(default = "default_pad_token_id")]
    pad_token_id: u32,
    #[serde(default = "default_bos_token_id")]
    bos_token_id: u32,
    #[serde(default = "default_eos_token_id")]
    eos_token_id: u32,
    #[serde(default = "default_decoder_start_token_id")]
    decoder_start_token_id: u32,
    #[serde(default)]
    quantization: Option<serde_json::Value>,
    #[serde(default)]
    quantization_config: Option<serde_json::Value>,
}

/// Top-level Cohere-ASR v2 checkpoint configuration (`config.json`).
#[derive(Debug, Clone, Deserialize)]
#[serde(from = "RawCohereAsrV2Config")]
pub struct CohereAsrV2Config {
    pub model_type: String,
    pub encoder_config: CohereAsrV2EncoderConfig,
    pub decoder_config: CohereAsrV2DecoderConfig,
    pub alignment_head_config: Option<CohereAsrV2AlignmentHeadConfig>,
    pub vocab_size: usize,
    pub tie_word_embeddings: bool,
    pub pad_token_id: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub decoder_start_token_id: u32,
    pub quantization: Option<serde_json::Value>,
}

impl From<RawCohereAsrV2Config> for CohereAsrV2Config {
    fn from(raw: RawCohereAsrV2Config) -> Self {
        let encoder_hidden_size = raw.encoder_config.hidden_size;
        let decoder_config = match raw.decoder_config {
            Some(mut raw_dec) => {
                if raw_dec.encoder_hidden_size.is_none() {
                    raw_dec.encoder_hidden_size = Some(encoder_hidden_size);
                }
                CohereAsrV2DecoderConfig::from(raw_dec)
            }
            None => CohereAsrV2DecoderConfig {
                encoder_hidden_size,
                ..CohereAsrV2DecoderConfig::default()
            },
        };
        let quantization = raw.quantization.or(raw.quantization_config);
        Self {
            model_type: raw.model_type,
            encoder_config: raw.encoder_config,
            decoder_config,
            alignment_head_config: raw.alignment_head_config,
            vocab_size: raw.vocab_size,
            tie_word_embeddings: raw.tie_word_embeddings,
            pad_token_id: raw.pad_token_id,
            bos_token_id: raw.bos_token_id,
            eos_token_id: raw.eos_token_id,
            decoder_start_token_id: raw.decoder_start_token_id,
            quantization,
        }
    }
}

impl Default for CohereAsrV2Config {
    fn default() -> Self {
        Self {
            model_type: default_model_type(),
            encoder_config: CohereAsrV2EncoderConfig::default(),
            decoder_config: CohereAsrV2DecoderConfig::default(),
            alignment_head_config: Some(CohereAsrV2AlignmentHeadConfig::default()),
            vocab_size: default_vocab_size(),
            tie_word_embeddings: true,
            pad_token_id: default_pad_token_id(),
            bos_token_id: default_bos_token_id(),
            eos_token_id: default_eos_token_id(),
            decoder_start_token_id: default_decoder_start_token_id(),
            quantization: None,
        }
    }
}

impl CohereAsrV2Config {
    pub fn from_json_str(json: &str) -> Result<Self> {
        let config: Self = serde_json::from_str(json).map_err(|e| {
            Error::from_reason(format!("Failed to parse Cohere-ASR v2 config.json: {e}"))
        })?;
        config.validate()?;
        Ok(config)
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| Error::from_reason(format!("Failed to read {}: {e}", path.display())))?;
        Self::from_json_str(&raw)
    }

    /// Apply optional overrides from HuggingFace `generation_config.json`.
    pub fn apply_generation_config(&mut self, gen_cfg: &CohereAsrV2GenerationConfig) {
        if let Some(bos) = gen_cfg.bos_token_id {
            self.bos_token_id = bos;
        }
        if let Some(eos) = gen_cfg.eos_token_id {
            self.eos_token_id = eos;
        }
        if let Some(pad) = gen_cfg.pad_token_id {
            self.pad_token_id = pad;
        }
        if let Some(start) = gen_cfg.decoder_start_token_id {
            self.decoder_start_token_id = start;
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.model_type != "cohere_asr_v2" {
            return Err(Error::from_reason(format!(
                "Expected config model_type='cohere_asr_v2', got '{}'",
                self.model_type
            )));
        }
        let enc = &self.encoder_config;
        if enc.num_attention_heads == 0 || !enc.hidden_size.is_multiple_of(enc.num_attention_heads)
        {
            return Err(Error::from_reason(format!(
                "encoder hidden_size ({}) must be divisible by num_attention_heads ({})",
                enc.hidden_size, enc.num_attention_heads
            )));
        }
        if enc.num_hidden_layers == 0 || enc.intermediate_size == 0 || enc.num_mel_bins == 0 {
            return Err(Error::from_reason(
                "encoder num_hidden_layers, intermediate_size, and num_mel_bins must be non-zero",
            ));
        }
        if enc.conv_kernel_size == 0 || enc.conv_kernel_size.is_multiple_of(2) {
            return Err(Error::from_reason(format!(
                "encoder conv_kernel_size ({}) must be a positive odd integer",
                enc.conv_kernel_size
            )));
        }
        if enc.subsampling_factor == 0 || !enc.subsampling_factor.is_power_of_two() {
            return Err(Error::from_reason(format!(
                "encoder subsampling_factor ({}) must be a power of two",
                enc.subsampling_factor
            )));
        }
        if enc.subsampling_conv_stride == 0
            || enc.subsampling_conv_kernel_size == 0
            || enc.subsampling_conv_channels == 0
        {
            return Err(Error::from_reason(
                "encoder subsampling conv parameters must be non-zero",
            ));
        }

        let dec = &self.decoder_config;
        if dec.num_attention_heads == 0
            || dec.num_key_value_heads == 0
            || !dec
                .num_attention_heads
                .is_multiple_of(dec.num_key_value_heads)
        {
            return Err(Error::from_reason(format!(
                "decoder num_attention_heads ({}) must be a positive multiple of num_key_value_heads ({})",
                dec.num_attention_heads, dec.num_key_value_heads
            )));
        }
        if dec.head_dim == 0 || dec.hidden_size == 0 {
            return Err(Error::from_reason(
                "decoder hidden_size and head_dim must be non-zero",
            ));
        }
        if dec.vocab_size != self.vocab_size {
            return Err(Error::from_reason(format!(
                "decoder vocab_size ({}) must match top-level vocab_size ({})",
                dec.vocab_size, self.vocab_size
            )));
        }
        if dec.encoder_hidden_size != enc.hidden_size {
            return Err(Error::from_reason(format!(
                "decoder encoder_hidden_size ({}) must match encoder hidden_size ({})",
                dec.encoder_hidden_size, enc.hidden_size
            )));
        }
        if (self.decoder_start_token_id as usize) >= self.vocab_size
            || (self.eos_token_id as usize) >= self.vocab_size
            || (self.pad_token_id as usize) >= self.vocab_size
        {
            return Err(Error::from_reason(
                "Cohere-ASR v2 special token IDs must be within vocab_size",
            ));
        }

        if let Some(ref align) = self.alignment_head_config {
            if align.word_timestamp_layer >= enc.num_hidden_layers {
                return Err(Error::from_reason(format!(
                    "alignment word_timestamp_layer ({}) must be < encoder num_hidden_layers ({})",
                    align.word_timestamp_layer, enc.num_hidden_layers
                )));
            }
            if align.word_boundary_layer >= enc.num_hidden_layers {
                return Err(Error::from_reason(format!(
                    "alignment word_boundary_layer ({}) must be < encoder num_hidden_layers ({})",
                    align.word_boundary_layer, enc.num_hidden_layers
                )));
            }
            if align.kernel_size == 0 || align.kernel_size.is_multiple_of(2) {
                return Err(Error::from_reason(format!(
                    "alignment kernel_size ({}) must be a positive odd integer",
                    align.kernel_size
                )));
            }
            if align.vocab_size == 0 || align.hidden_size == 0 {
                return Err(Error::from_reason(
                    "alignment vocab_size and hidden_size must be non-zero",
                ));
            }
        }

        Ok(())
    }
}

/// Optional HuggingFace `generation_config.json`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct CohereAsrV2GenerationConfig {
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    pub eos_token_id: Option<u32>,
    #[serde(default)]
    pub pad_token_id: Option<u32>,
    #[serde(default)]
    pub decoder_start_token_id: Option<u32>,
    #[serde(default)]
    pub max_length: Option<usize>,
}

impl CohereAsrV2GenerationConfig {
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| Error::from_reason(format!("Failed to read {}: {e}", path.display())))?;
        serde_json::from_str(&raw)
            .map_err(|e| Error::from_reason(format!("Failed to parse generation_config.json: {e}")))
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
struct RawFeatureExtractorOverlay {
    #[serde(default)]
    sampling_rate: Option<u32>,
    #[serde(default)]
    feature_size: Option<usize>,
    #[serde(default)]
    n_fft: Option<usize>,
    #[serde(default)]
    win_length: Option<usize>,
    #[serde(default)]
    hop_length: Option<usize>,
    #[serde(default)]
    preemphasis: Option<f64>,
    #[serde(default)]
    dither: Option<f64>,
    #[serde(default)]
    max_audio_clip_s: Option<f64>,
    #[serde(default)]
    overlap_chunk_second: Option<f64>,
    #[serde(default)]
    min_energy_window_samples: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawCohereAsrV2ProcessorConfig {
    #[serde(default)]
    feature_extractor: Option<RawFeatureExtractorOverlay>,
    #[serde(default)]
    sampling_rate: Option<u32>,
    #[serde(default)]
    feature_size: Option<usize>,
    #[serde(default)]
    n_fft: Option<usize>,
    #[serde(default)]
    win_length: Option<usize>,
    #[serde(default)]
    hop_length: Option<usize>,
    #[serde(default)]
    preemphasis: Option<f64>,
    #[serde(default)]
    dither: Option<f64>,
    #[serde(default)]
    max_audio_clip_s: Option<f64>,
    #[serde(default)]
    overlap_chunk_second: Option<f64>,
    #[serde(default)]
    min_energy_window_samples: Option<usize>,
    #[serde(default, alias = "word_boundary_window_frames")]
    word_boundary_window: Option<usize>,
    #[serde(default)]
    word_boundary_penalty: Option<f64>,
    #[serde(default, alias = "word_boundary_min_duration_frames")]
    word_boundary_min_duration: Option<usize>,
}

/// Feature extractor + alignment DP configuration (`processor_config.json`).
/// Accepts both flat JSON and HF nested `{"feature_extractor": {...}, ...}` format.
#[derive(Debug, Clone, Deserialize)]
#[serde(from = "RawCohereAsrV2ProcessorConfig")]
pub struct CohereAsrV2ProcessorConfig {
    pub sampling_rate: u32,
    pub feature_size: usize,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub preemphasis: f64,
    pub dither: f64,
    pub max_audio_clip_s: f64,
    pub overlap_chunk_second: f64,
    pub min_energy_window_samples: usize,
    pub word_boundary_window: usize,
    pub word_boundary_penalty: f64,
    pub word_boundary_min_duration: usize,
}

impl From<RawCohereAsrV2ProcessorConfig> for CohereAsrV2ProcessorConfig {
    fn from(raw: RawCohereAsrV2ProcessorConfig) -> Self {
        let fe = raw.feature_extractor.unwrap_or_default();
        Self {
            sampling_rate: raw
                .sampling_rate
                .or(fe.sampling_rate)
                .unwrap_or_else(default_sampling_rate),
            feature_size: raw
                .feature_size
                .or(fe.feature_size)
                .unwrap_or_else(default_feature_size),
            n_fft: raw.n_fft.or(fe.n_fft).unwrap_or_else(default_n_fft),
            win_length: raw
                .win_length
                .or(fe.win_length)
                .unwrap_or_else(default_win_length),
            hop_length: raw
                .hop_length
                .or(fe.hop_length)
                .unwrap_or_else(default_hop_length),
            preemphasis: raw
                .preemphasis
                .or(fe.preemphasis)
                .unwrap_or_else(default_preemphasis),
            dither: raw.dither.or(fe.dither).unwrap_or_else(default_dither),
            max_audio_clip_s: raw
                .max_audio_clip_s
                .or(fe.max_audio_clip_s)
                .unwrap_or_else(default_max_audio_clip_s),
            overlap_chunk_second: raw
                .overlap_chunk_second
                .or(fe.overlap_chunk_second)
                .unwrap_or_else(default_overlap_chunk_second),
            min_energy_window_samples: raw
                .min_energy_window_samples
                .or(fe.min_energy_window_samples)
                .unwrap_or_else(default_min_energy_window_samples),
            word_boundary_window: raw
                .word_boundary_window
                .unwrap_or_else(default_word_boundary_window),
            word_boundary_penalty: raw
                .word_boundary_penalty
                .unwrap_or_else(default_word_boundary_penalty),
            word_boundary_min_duration: raw
                .word_boundary_min_duration
                .unwrap_or_else(default_word_boundary_min_duration),
        }
    }
}

impl Default for CohereAsrV2ProcessorConfig {
    fn default() -> Self {
        Self {
            sampling_rate: default_sampling_rate(),
            feature_size: default_feature_size(),
            n_fft: default_n_fft(),
            win_length: default_win_length(),
            hop_length: default_hop_length(),
            preemphasis: default_preemphasis(),
            dither: default_dither(),
            max_audio_clip_s: default_max_audio_clip_s(),
            overlap_chunk_second: default_overlap_chunk_second(),
            min_energy_window_samples: default_min_energy_window_samples(),
            word_boundary_window: default_word_boundary_window(),
            word_boundary_penalty: default_word_boundary_penalty(),
            word_boundary_min_duration: default_word_boundary_min_duration(),
        }
    }
}

impl CohereAsrV2ProcessorConfig {
    pub fn from_json_str(json: &str) -> Result<Self> {
        serde_json::from_str(json)
            .map_err(|e| Error::from_reason(format!("Failed to parse processor_config.json: {e}")))
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| Error::from_reason(format!("Failed to read {}: {e}", path.display())))?;
        Self::from_json_str(&raw)
    }

    /// Frame step duration in seconds (`hop_length / sampling_rate`, default 0.01s = 10ms).
    pub fn hop_duration_s(&self) -> f64 {
        self.hop_length as f64 / self.sampling_rate as f64
    }
}

/// Normalize a user-supplied language specifier to a canonical ISO 639-1 code
/// or `None` for automatic language detection (`<|unklang|>`).
///
/// Accepts both ISO codes (`"en"`, `"zh"`) and full English names
/// (`"english"`, `"chinese"`, `"mandarin"`, ...) case-insensitively, as well as
/// `None`, `""`, or `"auto"`.
pub fn resolve_language(
    language: Option<&str>,
) -> std::result::Result<Option<&'static str>, String> {
    let Some(raw) = language else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    let normalized = trimmed.to_ascii_lowercase();
    let code = match normalized.as_str() {
        "ar" | "arabic" => "ar",
        "de" | "german" => "de",
        "el" | "greek" => "el",
        "en" | "english" => "en",
        "es" | "spanish" => "es",
        "fr" | "french" => "fr",
        "it" | "italian" => "it",
        "ja" | "japanese" => "ja",
        "ko" | "korean" => "ko",
        "nl" | "dutch" => "nl",
        "pl" | "polish" => "pl",
        "pt" | "portuguese" => "pt",
        "vi" | "vietnamese" => "vi",
        "zh" | "chinese" | "mandarin" => "zh",
        _ => return Err(format!("Unsupported Cohere-ASR language: {trimmed}")),
    };
    Ok(Some(code))
}

fn fallback_special_token_id(token: &str) -> Option<u32> {
    match token {
        "<|startofcontext|>" => Some(DEFAULT_START_OF_CONTEXT_TOKEN_ID),
        "<|startoftranscript|>" => Some(DEFAULT_START_OF_TRANSCRIPT_TOKEN_ID),
        "<|pnc|>" => Some(DEFAULT_PNC_TOKEN_ID),
        "<|nopnc|>" => Some(DEFAULT_NOPNC_TOKEN_ID),
        "<|verbatim|>" => Some(DEFAULT_VERBATIM_TOKEN_ID),
        "<|clean|>" => Some(DEFAULT_CLEAN_TOKEN_ID),
        "<|unklang|>" => Some(DEFAULT_UNKLANG_TOKEN_ID),
        "<|ar|>" => Some(28),
        "<|de|>" => Some(76),
        "<|el|>" => Some(77),
        "<|en|>" => Some(62),
        "<|es|>" => Some(169),
        "<|fr|>" => Some(69),
        "<|it|>" => Some(97),
        "<|ja|>" => Some(98),
        "<|ko|>" => Some(110),
        "<|nl|>" => Some(60),
        "<|pl|>" => Some(148),
        "<|pt|>" => Some(149),
        "<|vi|>" => Some(194),
        "<|zh|>" => Some(50),
        _ => None,
    }
}

fn resolve_prompt_token_id(tokenizer: &Tokenizer, token: &str) -> Result<u32> {
    if let Some(id) = tokenizer.token_to_id(token) {
        return Ok(id);
    }
    if let Some(fallback) = fallback_special_token_id(token) {
        return Ok(fallback);
    }
    Err(Error::from_reason(format!(
        "Cohere-ASR v2 tokenizer is missing required prompt token '{token}'"
    )))
}

/// Build the 6-token decoder prompt sequence:
/// `[decoder_start_token_id, <|startofcontext|>, <|startoftranscript|>, <|pnc|>|<|nopnc|>, <|verbatim|>|<|clean|>, <|lang|>|<|unklang|>]`.
pub fn build_prompt_ids(
    tokenizer: &Tokenizer,
    config: &CohereAsrV2Config,
    language: Option<&str>,
    mode: TranscriptMode,
    punctuation: bool,
) -> Result<Vec<u32>> {
    let resolved_lang = resolve_language(language).map_err(Error::from_reason)?;
    let lang_token = match resolved_lang {
        Some(code) => format!("<|{code}|>"),
        None => "<|unklang|>".to_owned(),
    };
    let pnc_token = if punctuation { "<|pnc|>" } else { "<|nopnc|>" };
    let mode_token = mode.as_token_str();

    let start_id = tokenizer
        .token_to_id("▁")
        .unwrap_or(config.decoder_start_token_id);
    let soc_id = resolve_prompt_token_id(tokenizer, "<|startofcontext|>")?;
    let sot_id = resolve_prompt_token_id(tokenizer, "<|startoftranscript|>")?;
    let pnc_id = resolve_prompt_token_id(tokenizer, pnc_token)?;
    let mode_id = resolve_prompt_token_id(tokenizer, mode_token)?;
    let lang_id = resolve_prompt_token_id(tokenizer, &lang_token)?;

    Ok(vec![start_id, soc_id, sot_id, pnc_id, mode_id, lang_id])
}
