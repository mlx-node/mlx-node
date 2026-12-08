/**
 * Qwen3 Model Module
 *
 * Complete Rust implementation of Qwen3 model for automatic differentiation.
 * This replaces the TypeScript model composition with native Rust code,
 * enabling MLX's autograd to trace through the entire forward pass.
 */
// Module declarations
#[cfg(not(feature = "test-hooks"))]
mod config;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod config;
mod generation;
#[cfg(not(feature = "test-hooks"))]
mod model;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod model;
#[cfg(not(feature = "test-hooks"))]
#[path = "persistence.rs"]
pub(crate) mod persistence_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod persistence {
    #[allow(unused_imports)]
    pub(crate) use super::persistence_inner::*;
    pub use super::persistence_inner::{create_random_qwen3_checkpoint, load_with_thread};
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod persistence;

// Public re-exports
pub use config::Qwen3Config;
pub use generation::*;
pub use model::Qwen3Model;
#[allow(unused_imports)]
pub(crate) use model::{Qwen3Cmd, Qwen3Inner};
