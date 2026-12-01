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

pub(crate) mod attention;
pub(crate) mod config;
pub(crate) mod layer;
pub(crate) mod model;
pub(crate) mod persistence;
pub(crate) mod sparse_moe;

#[cfg(test)]
mod tests;
