use napi::bindgen_prelude::{Error, Result};
use serde::{Deserialize, Serialize};

/// Default audio sample rate in Hz (16 kHz mono).
pub const SAMPLE_RATE: u32 = 16_000;
/// Default STFT FFT size in samples (25 ms at 16 kHz).
pub const N_FFT: usize = 400;
/// Default STFT Hann window length in samples.
pub const WIN_LENGTH: usize = 400;
/// Default STFT hop length in samples (10 ms at 16 kHz).
pub const HOP_LENGTH: usize = 160;
/// Default number of Slaney mel bins.
pub const N_MELS: usize = 128;
/// Default lower mel frequency bound in Hz.
pub const F_MIN: f32 = 0.0;
/// Default upper mel frequency bound in Hz (Nyquist for 16 kHz).
pub const F_MAX: f32 = 8_000.0;
/// Default clip waveform right-padding multiple in samples (40 ms at 16 kHz).
pub const PAD_MULTIPLE: usize = 640;
/// Number of mel frames per 320 ms streaming ATD chunk.
pub const CHUNK_FRAMES: usize = 32;
/// Number of new 16 kHz samples per 320 ms streaming ATD chunk (5120 samples).
pub const CHUNK_SAMPLES: usize = CHUNK_FRAMES * HOP_LENGTH;
/// Non-centered STFT lookahead overhang (`WIN_LENGTH - HOP_LENGTH` = 240 samples = 15 ms).
pub const CHUNK_OVERHANG_SAMPLES: usize = WIN_LENGTH - HOP_LENGTH;

/// Default fixed log10 floor used by Realtime1-Mini-ATD (`mel_calibration.json`).
pub const DEFAULT_ATD_FLOOR: f32 = (-6.558_402_478_694_916_f64) as f32;
/// Default affine normalization offset: `(log_spec + offset) / scale`.
pub const DEFAULT_NORM_OFFSET: f32 = 4.0;
/// Default affine normalization scale: `(log_spec + offset) / scale`.
pub const DEFAULT_NORM_SCALE: f32 = 4.0;
/// Default dynamic range (in log10 units, equivalent to 80 dB) for clip normalization.
pub const DEFAULT_DYNAMIC_RANGE: f32 = 8.0;

fn default_sample_rate() -> u32 {
    SAMPLE_RATE
}
fn default_n_fft() -> usize {
    N_FFT
}
fn default_win_length() -> usize {
    WIN_LENGTH
}
fn default_hop_length() -> usize {
    HOP_LENGTH
}
fn default_n_mels() -> usize {
    N_MELS
}
fn default_f_min() -> f32 {
    F_MIN
}
fn default_f_max() -> f32 {
    F_MAX
}
fn default_pad_multiple() -> usize {
    PAD_MULTIPLE
}
fn default_norm_offset() -> f32 {
    DEFAULT_NORM_OFFSET
}
fn default_norm_scale() -> f32 {
    DEFAULT_NORM_SCALE
}

/// Configuration for the Fish Audio non-centered log-mel frontend.
///
/// Deserializes cleanly from both `fish_audio_frontend` (Thinker `config.json`)
/// and `mel_calibration` (ATD `mel_calibration.json` / `config.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FishAudioFrontendConfig {
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
    #[serde(default = "default_n_fft")]
    pub n_fft: usize,
    #[serde(default = "default_win_length")]
    pub win_length: usize,
    #[serde(default = "default_hop_length")]
    pub hop_length: usize,
    #[serde(default = "default_n_mels")]
    pub n_mels: usize,
    #[serde(default = "default_f_min")]
    pub f_min: f32,
    #[serde(default = "default_f_max")]
    pub f_max: f32,
    #[serde(default = "default_pad_multiple")]
    pub pad_multiple: usize,
    #[serde(default, alias = "center")]
    pub mel_center: bool,
    #[serde(default)]
    pub floor: Option<f32>,
    #[serde(default = "default_norm_offset")]
    pub norm_offset: f32,
    #[serde(default = "default_norm_scale")]
    pub norm_scale: f32,
}

impl Default for FishAudioFrontendConfig {
    fn default() -> Self {
        Self {
            sample_rate: SAMPLE_RATE,
            n_fft: N_FFT,
            win_length: WIN_LENGTH,
            hop_length: HOP_LENGTH,
            n_mels: N_MELS,
            f_min: F_MIN,
            f_max: F_MAX,
            pad_multiple: PAD_MULTIPLE,
            mel_center: false,
            floor: None,
            norm_offset: DEFAULT_NORM_OFFSET,
            norm_scale: DEFAULT_NORM_SCALE,
        }
    }
}

impl FishAudioFrontendConfig {
    /// Default configuration calibrated for Realtime1-Mini-ATD fixed-floor streaming.
    pub fn atd_default() -> Self {
        Self {
            floor: Some(DEFAULT_ATD_FLOOR),
            ..Self::default()
        }
    }

    /// Validate all STFT, mel filterbank, and normalization invariants.
    pub fn validate(&self) -> Result<()> {
        if self.sample_rate == 0 {
            return Err(Error::from_reason(
                "FishAudioFrontendConfig: sample_rate must be > 0",
            ));
        }
        if self.n_fft == 0 || !self.n_fft.is_multiple_of(2) {
            return Err(Error::from_reason(format!(
                "FishAudioFrontendConfig: n_fft must be a positive even integer, got {}",
                self.n_fft
            )));
        }
        if self.win_length == 0 || self.win_length != self.n_fft {
            return Err(Error::from_reason(format!(
                "FishAudioFrontendConfig: win_length ({}) must be positive and equal to n_fft ({})",
                self.win_length, self.n_fft
            )));
        }
        if self.hop_length == 0 {
            return Err(Error::from_reason(
                "FishAudioFrontendConfig: hop_length must be > 0",
            ));
        }
        if self.n_mels == 0 {
            return Err(Error::from_reason(
                "FishAudioFrontendConfig: n_mels must be > 0",
            ));
        }
        if self.pad_multiple == 0 {
            return Err(Error::from_reason(
                "FishAudioFrontendConfig: pad_multiple must be > 0",
            ));
        }
        if self.mel_center {
            return Err(Error::from_reason(
                "FishAudioFrontendConfig: unsupported mel_center=true; Fish Audio frontend requires center=false",
            ));
        }
        let nyquist = self.sample_rate as f32 / 2.0;
        if !self.f_min.is_finite()
            || !self.f_max.is_finite()
            || self.f_min < 0.0
            || self.f_min >= self.f_max
            || self.f_max > nyquist
        {
            return Err(Error::from_reason(format!(
                "FishAudioFrontendConfig: invalid mel frequency bounds [{}, {}] for {} Hz",
                self.f_min, self.f_max, self.sample_rate
            )));
        }
        if let Some(floor) = self.floor
            && !floor.is_finite()
        {
            return Err(Error::from_reason(format!(
                "FishAudioFrontendConfig: floor must be finite, got {floor}"
            )));
        }
        if !self.norm_offset.is_finite() {
            return Err(Error::from_reason(format!(
                "FishAudioFrontendConfig: norm_offset must be finite, got {}",
                self.norm_offset
            )));
        }
        if !self.norm_scale.is_finite() || self.norm_scale <= 0.0 {
            return Err(Error::from_reason(format!(
                "FishAudioFrontendConfig: norm_scale must be finite and > 0, got {}",
                self.norm_scale
            )));
        }
        Ok(())
    }
}

fn default_num_mel_bins() -> usize {
    N_MELS
}
fn default_d_model() -> usize {
    1280
}
fn default_encoder_layers() -> usize {
    32
}
fn default_encoder_attention_heads() -> usize {
    20
}
fn default_encoder_ffn_dim() -> usize {
    5120
}
fn default_output_dim() -> usize {
    2048
}
fn default_downsample_hidden_size() -> usize {
    480
}
fn default_max_source_positions() -> usize {
    32_000
}
fn default_n_window() -> usize {
    50
}
fn default_n_window_infer() -> usize {
    800
}
fn default_conv_chunksize() -> usize {
    500
}
fn default_pe_mode() -> String {
    "rope".to_owned()
}
fn default_rope_base() -> f64 {
    10_000.0
}
fn default_attention_segment_mode() -> String {
    "sample".to_owned()
}
fn default_attention_window_size() -> Option<[i32; 2]> {
    Some([255, 0])
}

/// Configuration for the shared Fish Audio causal sliding-window RoPE audio encoder.
///
/// Deserializes from both `fish_qwen3_audio_encoder` (Realtime1-Mini-Thinker,
/// `output_dim = 2048`) and `fish_atd_audio_encoder` (Realtime1-Mini-ATD,
/// `output_dim = 2560`, `conv_block_limit` alias).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FishAudioEncoderConfig {
    #[serde(default = "default_num_mel_bins")]
    pub num_mel_bins: usize,
    #[serde(default = "default_d_model")]
    pub d_model: usize,
    #[serde(default = "default_encoder_layers")]
    pub encoder_layers: usize,
    #[serde(default = "default_encoder_attention_heads")]
    pub encoder_attention_heads: usize,
    #[serde(default = "default_encoder_ffn_dim")]
    pub encoder_ffn_dim: usize,
    #[serde(default = "default_output_dim")]
    pub output_dim: usize,
    #[serde(default = "default_downsample_hidden_size")]
    pub downsample_hidden_size: usize,
    #[serde(default = "default_max_source_positions")]
    pub max_source_positions: usize,
    #[serde(default = "default_n_window")]
    pub n_window: usize,
    #[serde(default = "default_n_window_infer")]
    pub n_window_infer: usize,
    #[serde(default = "default_conv_chunksize", alias = "conv_block_limit")]
    pub conv_chunksize: usize,
    #[serde(default)]
    pub scale_embedding: bool,
    #[serde(default = "default_pe_mode")]
    pub pe_mode: String,
    #[serde(default = "default_rope_base")]
    pub rope_base: f64,
    #[serde(default = "default_attention_segment_mode")]
    pub attention_segment_mode: String,
    #[serde(default = "default_attention_window_size")]
    pub attention_window_size: Option<[i32; 2]>,
    #[serde(default)]
    pub first_layer_attention_window_size: Option<[i32; 2]>,
    #[serde(default)]
    pub proj_hidden_dim: Option<i32>,
}

impl Default for FishAudioEncoderConfig {
    fn default() -> Self {
        Self {
            num_mel_bins: default_num_mel_bins(),
            d_model: default_d_model(),
            encoder_layers: default_encoder_layers(),
            encoder_attention_heads: default_encoder_attention_heads(),
            encoder_ffn_dim: default_encoder_ffn_dim(),
            output_dim: default_output_dim(),
            downsample_hidden_size: default_downsample_hidden_size(),
            max_source_positions: default_max_source_positions(),
            n_window: default_n_window(),
            n_window_infer: default_n_window_infer(),
            conv_chunksize: default_conv_chunksize(),
            scale_embedding: false,
            pe_mode: default_pe_mode(),
            rope_base: default_rope_base(),
            attention_segment_mode: default_attention_segment_mode(),
            attention_window_size: default_attention_window_size(),
            first_layer_attention_window_size: None,
            proj_hidden_dim: None,
        }
    }
}

fn validate_window(name: &str, win: [i32; 2]) -> Result<()> {
    let [left, right] = win;
    if left < -1 || right < -1 {
        return Err(Error::from_reason(format!(
            "FishAudioEncoderConfig: {name} entries must be >= -1, got [{left}, {right}]"
        )));
    }
    Ok(())
}

fn normalize_window(win: [i32; 2]) -> Option<(i32, i32)> {
    let [left, right] = win;
    if left == -1 && right == -1 {
        None
    } else {
        Some((left, right))
    }
}

impl FishAudioEncoderConfig {
    /// Validate encoder dimensions, window settings, and positional encoding parameters.
    pub fn validate(&self) -> Result<()> {
        if self.num_mel_bins == 0 {
            return Err(Error::from_reason(
                "FishAudioEncoderConfig: num_mel_bins must be > 0",
            ));
        }
        if self.d_model == 0 {
            return Err(Error::from_reason(
                "FishAudioEncoderConfig: d_model must be > 0",
            ));
        }
        if self.encoder_attention_heads == 0 {
            return Err(Error::from_reason(
                "FishAudioEncoderConfig: encoder_attention_heads must be > 0",
            ));
        }
        if !self.d_model.is_multiple_of(self.encoder_attention_heads) {
            return Err(Error::from_reason(format!(
                "FishAudioEncoderConfig: d_model ({}) must be divisible by encoder_attention_heads ({})",
                self.d_model, self.encoder_attention_heads
            )));
        }
        if self.encoder_ffn_dim == 0 {
            return Err(Error::from_reason(
                "FishAudioEncoderConfig: encoder_ffn_dim must be > 0",
            ));
        }
        if self.output_dim == 0 {
            return Err(Error::from_reason(
                "FishAudioEncoderConfig: output_dim must be > 0",
            ));
        }
        if self.downsample_hidden_size == 0 {
            return Err(Error::from_reason(
                "FishAudioEncoderConfig: downsample_hidden_size must be > 0",
            ));
        }
        if self.max_source_positions == 0 {
            return Err(Error::from_reason(
                "FishAudioEncoderConfig: max_source_positions must be > 0",
            ));
        }
        if self.n_window * 2 != 100 {
            return Err(Error::from_reason(format!(
                "FishAudioEncoderConfig: n_window must be 50 (2 * n_window = 100), got {}",
                self.n_window
            )));
        }
        let block_frames = self.n_window * 2;
        if self.n_window_infer < block_frames || !self.n_window_infer.is_multiple_of(block_frames) {
            return Err(Error::from_reason(format!(
                "FishAudioEncoderConfig: n_window_infer ({}) must be a positive multiple of 2 * n_window ({block_frames})",
                self.n_window_infer
            )));
        }
        if self.conv_chunksize == 0 {
            return Err(Error::from_reason(
                "FishAudioEncoderConfig: conv_chunksize must be > 0",
            ));
        }
        match self.pe_mode.as_str() {
            "rope" => {
                let head_dim = self.head_dim();
                if head_dim == 0 || !head_dim.is_multiple_of(2) {
                    return Err(Error::from_reason(format!(
                        "FishAudioEncoderConfig: head_dim ({head_dim}) must be a positive even integer for pe_mode='rope'"
                    )));
                }
                if !self.rope_base.is_finite() || self.rope_base <= 0.0 {
                    return Err(Error::from_reason(format!(
                        "FishAudioEncoderConfig: rope_base must be finite and > 0, got {}",
                        self.rope_base
                    )));
                }
            }
            "none" => {}
            other => {
                return Err(Error::from_reason(format!(
                    "FishAudioEncoderConfig: unsupported pe_mode='{other}' (expected 'rope' or 'none')"
                )));
            }
        }
        if self.attention_segment_mode != "sample" && self.attention_segment_mode != "block" {
            return Err(Error::from_reason(format!(
                "FishAudioEncoderConfig: attention_segment_mode must be 'sample' or 'block', got '{}'",
                self.attention_segment_mode
            )));
        }
        if let Some(win) = self.attention_window_size {
            validate_window("attention_window_size", win)?;
        }
        if let Some(first_win) = self.first_layer_attention_window_size {
            validate_window("first_layer_attention_window_size", first_win)?;
        }
        if let Some(hidden) = self.proj_hidden_dim
            && hidden <= 0
        {
            return Err(Error::from_reason(format!(
                "FishAudioEncoderConfig: proj_hidden_dim must be > 0, got {hidden}"
            )));
        }
        Ok(())
    }

    /// Attention head dimension (`d_model / encoder_attention_heads`).
    pub fn head_dim(&self) -> usize {
        self.d_model / self.encoder_attention_heads
    }

    /// Number of mel frames per Conv2d block (`2 * n_window`, always 100).
    pub fn conv_block_frames(&self) -> usize {
        self.n_window * 2
    }

    /// Output frequency bins after three stride-2 Conv2d layers (`128 -> 64 -> 32 -> 16`).
    pub fn conv_out_freq_bins(&self) -> usize {
        self.num_mel_bins.div_ceil(2).div_ceil(2).div_ceil(2)
    }

    /// Input feature width of `conv_out` (`downsample_hidden_size * conv_out_freq_bins`).
    pub fn conv_out_in_features(&self) -> usize {
        self.downsample_hidden_size * self.conv_out_freq_bins()
    }

    /// Hidden width of the 2-layer output projection (`proj1` -> GELU -> `proj2`).
    pub fn proj_hidden_size(&self) -> usize {
        self.proj_hidden_dim
            .map(|h| h as usize)
            .unwrap_or(self.d_model)
    }

    /// Effective `(left, right)` attention window for `layer_idx`, or `None` for full attention.
    ///
    /// Matches Fish Audio's `audio_attention_window_for_layer`: layer 0 uses
    /// `first_layer_attention_window_size` when configured, and `[-1, -1]`
    /// normalizes to `None`.
    pub fn window_for_layer(&self, layer_idx: usize) -> Option<(i32, i32)> {
        if layer_idx == 0
            && let Some(first) = self.first_layer_attention_window_size
        {
            return normalize_window(first);
        }
        self.attention_window_size.and_then(normalize_window)
    }
}

/// Output token length after three stride-2 Conv2d layers over 100-frame conv blocks.
///
/// Exact Rust equivalent of Fish Audio's `get_feat_extract_output_lengths`:
/// each full 100-frame block produces 13 tokens, and any trailing remainder
/// `leave in 1..=99` passes through three `(x - 1) / 2 + 1` downsampling stages.
pub fn get_feat_extract_output_lengths(input_lengths: usize) -> usize {
    let full_blocks = (input_lengths / 100) * 13;
    let leave = input_lengths % 100;
    if leave == 0 {
        return full_blocks;
    }
    let l1 = (leave - 1) / 2 + 1;
    let l2 = (l1 - 1) / 2 + 1;
    let l3 = (l2 - 1) / 2 + 1;
    l3 + full_blocks
}

/// Number of complete `center=false` STFT frames available in `n_samples` PCM samples.
pub fn frames_available(n_samples: usize, win_length: usize, hop_length: usize) -> usize {
    if n_samples < win_length || hop_length == 0 {
        return 0;
    }
    (n_samples - win_length) / hop_length + 1
}

/// Minimum PCM sample count needed to finalize `n_frames` complete `center=false` STFT frames.
pub fn samples_needed(n_frames: usize, win_length: usize, hop_length: usize) -> usize {
    if n_frames == 0 {
        return 0;
    }
    (n_frames - 1) * hop_length + win_length
}

/// Minimum 16 kHz sample count at which 0-based 320 ms chunk `chunk` has all 32 frames finalized.
///
/// Chunk `k` covers frames `[32 * k, 32 * (k + 1))` and becomes final at `5120 * (k + 1) + 240`.
pub fn chunk_available_at_samples(chunk: usize) -> usize {
    samples_needed(CHUNK_FRAMES * (chunk + 1), WIN_LENGTH, HOP_LENGTH)
}
