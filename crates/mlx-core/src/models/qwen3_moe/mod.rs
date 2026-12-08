//! Qwen3-MoE (`Qwen3MoeForCausalLM`) — sparse Mixture-of-Experts decoder-only LM.
//!
//! Full GQA attention with per-head Q/K RMSNorm + full RoPE (and optional YaRN
//! scaling) + sparse MoE FFN (`SwitchGLU` with F32-precise softmax-then-top-k
//! routing, optional top-k renormalization, and Splash grouped K-quant dispatch
//! via `mlx_splash_moe_routed`) + optional dense MLP layers (`mlp_only_layers` /
//! `decoder_sparse_step`).
//!
//! Supports HF per-expert BF16/FP8, Transformers v5 fused 3-D, MLX quantized
//! (affine / MXFP4 / MXFP8 / NVFP4 / sym8 with per-layer overrides), and direct
//! `qwen3moe` GGUF checkpoints across flat, block-paged, and continuous-batching
//! scheduler paths.

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod attention;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod attention;

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod config;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod config;

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod layer;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod layer;

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod model;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod model;

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod persistence;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod persistence;

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod sparse_moe;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod sparse_moe;
