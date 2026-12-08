// Utility Module
//
// This module contains utility functions for:
// - functional: Stateless, functional transformer components for autograd
// - safetensors: SafeTensors format loader for model weights
// - pickle: Minimal Python pickle deserializer
// - foreign_weights: PyTorch/Paddle weight loaders

pub mod foreign_weights;
pub mod functional;
pub mod gemma_quant_repack;
pub mod gguf;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod gguf_cpu_repack;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod gguf_cpu_repack;
pub mod gguf_gpu;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod gguf_import;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod gguf_import;
pub mod gguf_kquant;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod gguf_plan;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod gguf_plan;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod gguf_planes;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod gguf_planes;
pub mod gguf_read;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod gguf_source;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod gguf_source;
#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
#[cfg_attr(not(test), allow(clippy::unwrap_used, clippy::expect_used))]
#[doc(hidden)]
pub mod gguf_test_fixtures;
pub mod host;
pub mod imatrix;
pub mod pickle;
pub mod safetensors;

// Re-export all public items
pub use foreign_weights::*;
pub use functional::*;
pub use gguf::*;
pub use safetensors::*;

/// Normalize a weight override key to use the `language_model.model.*` prefix
/// expected by mlx-lm/mlx-vlm's class_predicate. Our own persistence.rs strips
/// prefixes on read, so it handles any format.
pub(crate) fn normalize_override_key(path: &str) -> String {
    if path.starts_with("language_model.") {
        path.to_string()
    } else if let Some(rest) = path.strip_prefix("model.") {
        format!("language_model.model.{rest}")
    } else {
        format!("language_model.model.{path}")
    }
}
