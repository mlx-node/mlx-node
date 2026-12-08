//! Qianfan-OCR Model (InternVL architecture)
//!
//! Vision-Language Model for OCR tasks.
//! Based on the InternVL2.5 architecture with InternViT vision encoder
//! and Qwen3 language model.

#[cfg(not(feature = "test-hooks"))]
#[path = "bridge.rs"]
pub(crate) mod bridge_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod bridge {
    #[allow(unused_imports)]
    pub(crate) use super::bridge_inner::*;
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod bridge;

pub mod config;

#[cfg(not(feature = "test-hooks"))]
#[path = "language.rs"]
pub(crate) mod language_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod language {
    #[allow(unused_imports)]
    pub(crate) use super::language_inner::*;
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod language;

pub mod model;

#[cfg(not(feature = "test-hooks"))]
#[path = "persistence.rs"]
pub(crate) mod persistence_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod persistence {
    #[allow(unused_imports)]
    pub(crate) use super::persistence_inner::*;
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod persistence;

#[cfg(not(feature = "test-hooks"))]
#[path = "processing.rs"]
pub(crate) mod processing_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod processing {
    #[allow(unused_imports)]
    pub(crate) use super::processing_inner::*;
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod processing;

#[cfg(not(feature = "test-hooks"))]
#[path = "vision.rs"]
pub(crate) mod vision_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod vision {
    #[allow(unused_imports)]
    pub(crate) use super::vision_inner::*;
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod vision;

// Re-export public items
pub use config::{InternVisionConfig, QianfanOCRConfig, Qwen3LMConfig, create_qianfan_ocr_config};
pub use model::QianfanOCRModel;
