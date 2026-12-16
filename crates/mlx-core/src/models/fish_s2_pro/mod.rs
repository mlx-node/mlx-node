//! Native Rust + MLX + N-API support for `fishaudio/s2-pro` (`model_type = "fish_qwen3_omni"`).

pub mod codec;
pub mod config;
pub mod model;
pub mod prompt;
pub mod runtime;
pub mod weights;

pub use runtime::{FishS2ProTtsChunk, FishS2ProTtsModel, FishS2ProTtsStream};
