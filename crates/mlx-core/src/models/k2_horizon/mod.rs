//! K2-Horizon (IFM `K2HorizonForCausalLM`) — dense decoder-only LM.
//!
//! GQA + grouped RMSNorm (`layernorm_num_groups=4`) + SwiGLU + full RoPE,
//! untied `lm_head`. Loads compressed-tensors block-FP8 checkpoints
//! (dequantized to the target dtype at ingest) or MLX mxfp8-converted
//! checkpoints. Pure standard-KV: flat `KVCache` path, block-paged
//! prefix cache, and the continuous-batching scheduler — no
//! conv/recurrent sidecar, no MTP.

pub(crate) mod attention;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod config;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod config;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod finalize;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod finalize;
pub(crate) mod layer;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod model;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod model;
pub(crate) mod persistence;
