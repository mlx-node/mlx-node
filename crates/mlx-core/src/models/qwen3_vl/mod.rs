//! Slim reusable `Qwen3-VL-8B-Instruct` text + vision encoder module with DeepStack
//! multi-scale visual injection and pre-norm hidden-state extraction.
//!
//! Designed for conditioning diffusion models (e.g. `Qwen-Image-2.1`) directly from
//! llama.cpp `.gguf` checkpoints (`Qwen3-VL-8B-Instruct-*.gguf` + optional `mmproj-BF16.gguf`)
//! without KV-cache, generation loops, or `lm_head` overhead.

pub mod config;
pub mod language;
pub mod persistence;
pub mod processing;
pub mod vision;

pub use config::{Qwen3VlConfig, Qwen3VlVisionConfig};
pub use language::{
    LmGateUpProj, Qwen3VlAttention, Qwen3VlEncoder, Qwen3VlLayer, Qwen3VlMlp,
    Qwen3VlPrecomputedVision, Qwen3VlQkvProj, apply_rotary_pos_emb, compute_mrope_cos_sin,
    compute_mrope_cos_sin_half_f32, interleaved_mrope_selector,
};
pub use persistence::{is_qwen3_vl_gguf, load_vision_from_gguf, validate_qwen3_vl_mmproj_gguf};
pub use processing::{
    ProcessedImage, compute_mrope_position_ids, expand_image_tokens, flatten_rgba_on_white,
    preprocess_condition_image, preprocess_condition_image_exact,
    preprocess_condition_image_to_size, smart_resize,
};
pub use vision::{
    Qwen3VlPatchMerger, Qwen3VlVisionAttention, Qwen3VlVisionBlock, Qwen3VlVisionMlp,
    Qwen3VlVisionModel, VisionQkvProj, compute_vision_rotary_pos_emb, fast_pos_embed_interpolate,
};
