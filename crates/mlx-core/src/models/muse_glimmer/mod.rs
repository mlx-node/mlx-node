//! Muse-Glimmer-30B: windowed vision tower + 3-stage projector + hybrid text
//! decoder ([slide,slide,slide,full] x13, NoPE on the full layers).

pub mod attention;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod cold_sidecar;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod cold_sidecar;
pub mod config;
#[cfg(not(feature = "test-hooks"))]
mod decode_tuning;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod decode_tuning;
pub mod decoder_layer;
pub(crate) mod dflash;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod dflash_decode;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod dflash_decode;
pub mod kv_cache;
pub mod mlp;
pub mod model;
pub mod output_parser;
pub mod persistence;
#[cfg(not(feature = "test-hooks"))]
mod row_exact;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod row_exact;
pub mod stream_guard;

pub use model::MuseGlimmerModel;
