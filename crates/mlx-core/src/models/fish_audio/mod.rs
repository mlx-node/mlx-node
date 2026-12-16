//! Shared Fish Audio non-centered log-mel frontend and causal sliding-window RoPE audio encoder.
//!
//! Used by both `fishaudio/realtime1-mini-thinker` (`output_dim = 2048`) and
//! `fishaudio/realtime1-mini-atd` (`output_dim = 2560`).

pub mod config;
pub mod encoder;
pub mod frontend;

pub use config::{
    CHUNK_FRAMES, CHUNK_OVERHANG_SAMPLES, CHUNK_SAMPLES, DEFAULT_ATD_FLOOR, DEFAULT_DYNAMIC_RANGE,
    DEFAULT_NORM_OFFSET, DEFAULT_NORM_SCALE, F_MAX, F_MIN, FishAudioEncoderConfig,
    FishAudioFrontendConfig, HOP_LENGTH, N_FFT, N_MELS, PAD_MULTIPLE, SAMPLE_RATE, WIN_LENGTH,
    chunk_available_at_samples, frames_available, get_feat_extract_output_lengths, samples_needed,
};
pub use encoder::{FishAudioEncoderCache, FishCausalAudioEncoder};
pub use frontend::{FishMelExtractor, MelNormMode, StreamingLogMel};
