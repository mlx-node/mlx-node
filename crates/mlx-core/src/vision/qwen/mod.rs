//! Shared Qwen vision tower and image prompt preparation.
//! Used by Qwen3.5 dense, Qwen3.5 MoE, and Qwen3.8-Flash-Next.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod cache;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod cache;
pub mod encoder;
pub mod processing;
pub mod prompt;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod weights;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod weights;
