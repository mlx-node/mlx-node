//! Slim reusable `Qwen2.5-VL-7B` text + vision encoder module.
//!
//! Designed for conditioning diffusion models (`Qwen-Image-2512` text-only and
//! `Qwen-Image-Edit-2511` multimodal) directly from llama.cpp `.gguf` checkpoints
//! (`Qwen2.5-VL-7B-Instruct` + optional `mmproj-BF16.gguf`) without KV-cache,
//! generation loops, or `lm_head` overhead.

pub mod config;
pub mod language;
pub mod persistence;
pub mod processing;
pub mod vision;

pub use config::{Qwen2_5VlConfig, Qwen2_5VlVisionConfig};
pub use language::{
    LmGateUpProj, LmQkvProj, PrecomputedVision, Qwen2_5VlAttention, Qwen2_5VlEncoder,
    Qwen2_5VlLayer, Qwen2_5VlMlp, apply_rotary_pos_emb, compute_mrope_cos_sin,
};
pub use persistence::load_vision_from_gguf;
pub use processing::{
    ProcessedImage, compute_mrope_position_ids, expand_image_tokens, preprocess_condition_image,
    smart_resize,
};
pub use vision::{
    Qwen2_5VlPatchMerger, Qwen2_5VlVisionAttention, Qwen2_5VlVisionBlock, Qwen2_5VlVisionMlp,
    Qwen2_5VlVisionModel, VisionMlpGateUp, VisionQkvProj, compute_vision_rotary_pos_emb,
    compute_window_index, reverse_window_index,
};
