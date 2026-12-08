//! Hy4-flash (`hy_v4_flash`) text model from the llama.cpp PR #32517 GGUF
//! (AngelSlim Q4_K_M: Q4_K/Q6_K experts, Q8_0 / F32 / BF16 dense, F8_E4M3
//! Engram table stored as GGUF type 43).

pub mod attention;
pub mod bank;
pub mod batch;
pub mod block;
pub mod cache;
pub mod chat;
pub mod config;
pub mod cuda_forward;
pub mod dfly2;
pub mod engram;
pub mod f8;
pub mod finalize;
pub mod indexer;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod kq_slot;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod kq_slot;
pub mod ladder;
pub mod media;
pub mod model;
pub mod moe;
pub mod mtp;
pub mod mtp_weights;
pub mod ops;
pub mod owner;
pub mod paged;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod persist;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod persist;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod persist_codec;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod persist_codec;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod persist_writer;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod persist_writer;
pub mod prefill;
pub mod prefix_state;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod restore;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod restore;
pub mod rows;
pub mod scan;
pub mod sched;
pub mod sparse;
pub mod spec;
pub mod stats;
pub mod store;
pub mod vision;
pub mod weights;

pub use config::{
    Attn, DEFAULT_CONTEXT_CAP, HcConfig, HyV4FlashConfig, IndexerConfig, LayerConfig, MlaConfig,
    MoeConfig,
};
