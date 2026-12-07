#[cfg(not(feature = "test-hooks"))]
pub(crate) mod assistant;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod assistant;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod assistant_decode;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod assistant_decode;
pub mod attention;
pub mod audio_processor;
pub mod clippable_linear;
pub mod config;
mod decode_tuning;
pub mod decoder_layer;
pub(crate) mod diagnostic;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod dspark;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod dspark;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod dspark_decode;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod dspark_decode;
pub mod image_processor;
pub mod layer_cache;
pub mod mlp;
pub mod model;
pub mod moe;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod output_parser;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod output_parser;
#[cfg(not(feature = "test-hooks"))]
#[path = "persistence.rs"]
pub(crate) mod persistence_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod persistence {
    pub use super::persistence_inner::sanitize_weights;
    #[allow(unused_imports)]
    pub(crate) use super::persistence_inner::*;
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod persistence;
pub mod quantized_linear;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod scheduled_dspark;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod scheduled_dspark;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod sliding_sidecar;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod sliding_sidecar;
pub mod unified_vision_config;
pub mod vision;
pub mod vision_config;
pub mod vision_embedder;
pub mod vision_mask;
pub mod vision_rope;

pub use config::Gemma4Config;
pub use model::Gemma4Model;
