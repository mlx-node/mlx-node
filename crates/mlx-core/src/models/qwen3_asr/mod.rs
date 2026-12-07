//! Qwen3-ASR audio encoder and autoregressive transcription runtime.
//!
//! The implementation follows the Hugging Face `qwen3_asr` model shipped in
//! Transformers main.  In particular, the feature extractor is deliberately
//! model-local: its Slaney mel bank, centered periodic-Hann STFT, dynamic
//! range clamp, and 100-frame CNN chunking are part of the checkpoint's
//! numerical contract rather than generic audio preprocessing choices.

#[cfg(not(feature = "test-hooks"))]
mod audio;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod audio;

#[cfg(not(feature = "test-hooks"))]
mod capture;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod capture;

#[cfg(not(feature = "test-hooks"))]
mod config;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod config;

#[cfg(not(feature = "test-hooks"))]
mod gguf_loader;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod gguf_loader;

#[cfg(not(feature = "test-hooks"))]
mod model;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod model;

pub use capture::{
    Qwen3AsrAudioDevice, Qwen3AsrCapture, Qwen3AsrCaptureStats, Qwen3AsrInputDevice,
    qwen3_asr_audio_devices, qwen3_asr_input_devices,
};
pub use config::{
    Qwen3AsrCaptureOptions, Qwen3AsrCaptureSource, Qwen3AsrResult, Qwen3AsrStreamOptions,
    Qwen3AsrTranscribeOptions,
};
pub use model::{Qwen3AsrModel, Qwen3AsrStream, Qwen3AsrTask};
