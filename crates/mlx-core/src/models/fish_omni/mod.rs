//! Fish Audio Realtime1-Mini-Thinker (`model_type = "fish_omni"`).
//!
//! Combines the shared causal sliding-window RoPE audio encoder (`fish_audio`) with
//! the hybrid Qwen3.5-35B-A3B MoE language backbone (`qwen3_5`), exposing both:
//! - Standard multi-turn `ChatBackend` / N-API chat sessions (text + WAV audio)
//! - Incremental 1-second full-duplex streaming sessions (`FishOmniAudioSession`)
//!   with non-destructive `draft()` branching and `next_turn()` continuation.

pub mod config;
pub mod model;
pub mod persistence;
pub mod streaming;

pub use config::{
    AUDIO_END_TOKEN, AUDIO_PAD_TOKEN, AUDIO_START_TOKEN, DEFAULT_AUDIO_END_TOKEN_ID,
    DEFAULT_AUDIO_PAD_TOKEN_ID, DEFAULT_AUDIO_START_TOKEN_ID, DEFAULT_EOS_TOKEN_ID,
    DEFAULT_PAD_TOKEN_ID, FishOmniConfig, FishOmniConfigNapi,
};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use model::FishOmniInner;
pub use model::{
    FishOmniAudioSession, FishOmniModel, expand_audio_pad_tokens, prepare_fish_omni_messages,
    scatter_audio_embeddings,
};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use persistence::load_fish_omni_inner;
pub use persistence::load_fish_omni_with_thread;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use streaming::FishOmniAudioSessionState;
pub use streaming::{
    FishOmniAudioSessionOptions, FishOmniHistoryMessage, FishOmniStreamStepResult,
    FishOmniStreamingSamplingConfig, STREAM_BLOCK_FRAMES, STREAM_BLOCK_SAMPLES,
    STREAM_BLOCK_WITH_OVERLAP, STREAM_OVERLAP_SAMPLES, STREAM_SAMPLE_RATE,
};
