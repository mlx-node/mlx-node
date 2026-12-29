//! Shared helpers for the `inkling2` out-of-crate test suite.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use mlx_core::array::{DType, MxArray};
use mlx_core::cache_limit::CacheLimitCoordinator;
use mlx_core::engine::governor::governor::{GovernorIo, HostSample, MemoryStats};
use mlx_core::engine::governor::host::{HostMemory, Pressure, spare_reserve_bytes};
use mlx_core::models::inkling2::config::Inkling2VisionConfig;
use mlx_core::models::inkling2::dspark::{
    discover_inkling2_dspark_candidates, discover_inkling2_dspark_ggufs,
};
use mlx_core::models::inkling2::model::Inkling2Inner;
use mlx_core::models::inkling2::vision::{
    Inkling2VisionBlock, Inkling2VisionEncoder, VisionLinear,
};
use mlx_core::nn::LayerNorm;
use mlx_core::tokenizer::Qwen3Tokenizer;

#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::scheduler::tests::{
    build_synthetic_dflash2_inner_with_window, build_synthetic_inkling2_tokenizer, det_bf16,
    det_f32, det_f32_vec,
};

pub(crate) fn test_real_model_path() -> String {
    if let Ok(p) =
        std::env::var("INKLING2_MODEL_DIR").or_else(|_| std::env::var("INKLING2_MODEL_PATH"))
        && !p.trim().is_empty()
    {
        return p;
    }
    let xl = "/Users/brooklyn/.mlx-node/models/inkling-2-mini-gguf/Inkling-2-Mini-UD-Q4_K_XL.gguf";
    if Path::new(xl).exists() {
        return xl.to_string();
    }
    "/Users/brooklyn/.mlx-node/models/inkling-2-mini-gguf".to_string()
}

/// Auto-discover the first colocated Inkling2 DSpark GGUF (`dspark-*.gguf` or any `*.gguf`
/// matching `is_inkling2_dspark_gguf`) inside `model_dir`.
pub(crate) fn discover_inkling2_dspark_gguf(model_dir: &Path) -> Option<PathBuf> {
    discover_inkling2_dspark_ggufs(model_dir).into_iter().next()
}

/// Auto-discover the preferred colocated Inkling2 DSpark checkpoint inside `model_dir`:
/// - For SafeTensors directories, prefers `mtp.safetensors` (with `config.json` `mtp_config`),
///   falling back to `dspark-*.gguf`.
/// - For GGUF file paths, prefers `dspark-*.gguf`, falling back to `mtp.safetensors`.
pub(crate) fn discover_inkling2_dspark(model_dir: &Path) -> Option<PathBuf> {
    let is_gguf_file = model_dir
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    discover_inkling2_dspark_candidates(model_dir, is_gguf_file)
        .into_iter()
        .next()
}

/// Build a fast 4-layer (2 SWA + 2 Global) synthetic Metal `Inkling2Inner` with `d=256`,
/// `DFlash2` drafter (`block_size=7`, `target_layers=[1, 3]`), capped paged KV pool
/// (`max_model_len`, `block_size=32`, `max_concurrent_sequences=1`), and synthetic tokenizer.
///
/// When `force_lm_token` is `Some(tok_id)`, `lm_head` row `tok_id` is strongly biased so
/// greedy argmax deterministically emits `tok_id`.
pub(crate) fn build_synthetic_dflash2_inner(
    max_model_len: u32,
    force_lm_token: Option<u32>,
) -> Inkling2Inner {
    build_synthetic_dflash2_inner_with_window(max_model_len, force_lm_token, 8, 1)
}

pub(crate) struct TestCoordGovernorIo {
    pub(crate) coord: Arc<CacheLimitCoordinator>,
    pub(crate) active: u64,
}

impl GovernorIo for TestCoordGovernorIo {
    fn stats(&self) -> MemoryStats {
        MemoryStats {
            active: self.active,
            pools: self.coord.registered_pool_bytes(),
            cache: 0,
        }
    }
    fn host(&self) -> HostSample {
        let spare = spare_reserve_bytes(32 << 30) + (16 << 30);
        HostSample {
            memory: Some(HostMemory {
                available: spare,
                spare,
            }),
            pressure: Some(Pressure::Normal),
        }
    }
    fn now(&self) -> f64 {
        0.0
    }
    fn sleep(&self, _seconds: f64) {}
    fn clear_cache(&self) {}
    fn set_memory_limit(&self, bytes: u64) -> u64 {
        bytes
    }
    fn physical_memory(&self) -> u64 {
        32 << 30
    }
}

/// Build a synthetic WordLevel Inkling2 tokenizer whose control tokens use the exact
/// official Inkling2 token IDs (`CONTENT_IMAGE_ID = 200_005`, `IMAGE_PAD_ID = 200_054`, etc.)
/// so `render_inkling2_chat_messages_to_ids` + `expand_image_tokens` work identically to a
/// real Inkling-2-Mini checkpoint.
pub(crate) fn build_synthetic_multimodal_inkling2_tokenizer() -> Qwen3Tokenizer {
    use mlx_core::tools::inkling::*;

    let mut vocab = serde_json::Map::new();
    for (i, ch) in (32u8..=126u8).enumerate() {
        vocab.insert((ch as char).to_string(), serde_json::json!(i));
    }
    vocab.insert("\n".to_string(), serde_json::json!(95));

    let control_entries: &[(&str, u32)] = &[
        (END_OF_TEXT, 199_998),
        (MESSAGE_USER, MESSAGE_USER_ID),
        (MESSAGE_MODEL, MESSAGE_MODEL_ID),
        (MESSAGE_SYSTEM, MESSAGE_SYSTEM_ID),
        (MESSAGE_TOOL, MESSAGE_TOOL_ID),
        (CONTENT_TEXT, CONTENT_TEXT_ID),
        (CONTENT_IMAGE, CONTENT_IMAGE_ID),
        (CONTENT_MODEL_END_SAMPLING, CONTENT_MODEL_END_SAMPLING_ID),
        (CONTENT_THINKING, CONTENT_THINKING_ID),
        (END_MESSAGE, END_MESSAGE_ID),
        (CONTENT_TOOL_ERROR, CONTENT_TOOL_ERROR_ID),
        (CONTENT_XML, CONTENT_XML_ID),
        (BEGIN_OF_TEXT, BEGIN_OF_TEXT_ID),
        (CONTENT_INVOKE_TOOL_JSON, CONTENT_INVOKE_TOOL_JSON_ID),
        (IMAGE_PAD, IMAGE_PAD_ID),
        (CONTENT_INVOKE_TOOL_TEXT, CONTENT_INVOKE_TOOL_TEXT_ID),
    ];
    for &(content, id) in control_entries {
        vocab.insert(content.to_string(), serde_json::json!(id));
    }
    let added_tokens: Vec<serde_json::Value> = control_entries
        .iter()
        .map(|&(content, id)| {
            serde_json::json!({
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        })
        .collect();

    let tokenizer_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Split",
            "pattern": { "Regex": "." },
            "behavior": "Isolated",
            "invert": false
        },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "?"
        }
    });
    let tok = mlx_tokenizer::Tokenizer::from_bytes(tokenizer_json.to_string().as_bytes())
        .expect("build multimodal WordLevel tokenizer");
    assert_eq!(tok.token_to_id(CONTENT_IMAGE), Some(CONTENT_IMAGE_ID));
    assert_eq!(tok.token_to_id(IMAGE_PAD), Some(IMAGE_PAD_ID));
    Qwen3Tokenizer::from_tokenizer(tok, None).expect("wrap Qwen3Tokenizer")
}

/// Build a fast synthetic `Inkling2VisionEncoder` (`patch_size=4, spatial_merge_size=2 ->
/// alignment=8, hidden_size=16, 1 ViT block, projection_dim=256`) with deterministic
/// pixel-sensitive weights so distinct RGB images produce distinct projected embeddings.
pub(crate) fn build_synthetic_vision_encoder(projection_dim: usize) -> Inkling2VisionEncoder {
    let cfg = Inkling2VisionConfig {
        hidden_size: 16,
        intermediate_size: 16,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        image_size: 8,
        patch_size: 4,
        spatial_merge_size: 2,
        projection_dim,
        layer_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        image_mean: [0.5, 0.5, 0.5],
        image_std: [0.5, 0.5, 0.5],
    };
    let d = 16i64;
    let ones_d = MxArray::ones(&[d], Some(DType::Float32)).unwrap();
    let zeros_d = MxArray::zeros(&[d], Some(DType::Float32)).unwrap();
    let block = Inkling2VisionBlock {
        norm1: LayerNorm::from_weights(&ones_d, Some(&zeros_d), Some(1e-5)).unwrap(),
        q_proj: VisionLinear::from_weights(&det_bf16(701, &[d, d], 0.1, 0.0), None).unwrap(),
        k_proj: VisionLinear::from_weights(&det_bf16(702, &[d, d], 0.1, 0.0), None).unwrap(),
        v_proj: VisionLinear::from_weights(&det_bf16(703, &[d, d], 0.1, 0.0), None).unwrap(),
        o_proj: VisionLinear::from_weights(&det_bf16(704, &[d, d], 0.1, 0.0), None).unwrap(),
        ls1: MxArray::from_float32(&[0.25f32; 16], &[d]).unwrap(),
        norm2: LayerNorm::from_weights(&ones_d, Some(&zeros_d), Some(1e-5)).unwrap(),
        fc1: VisionLinear::from_weights(&det_bf16(705, &[d, d], 0.1, 0.0), None).unwrap(),
        fc2: VisionLinear::from_weights(&det_bf16(706, &[d, d], 0.1, 0.0), None).unwrap(),
        ls2: MxArray::from_float32(&[0.25f32; 16], &[d]).unwrap(),
    };
    let merged_dim = 64i64; // (spatial_merge_size^2) * hidden_size = 4 * 16
    Inkling2VisionEncoder {
        config: cfg,
        class_embedding: det_f32(710, &[d], 0.05, 0.0),
        class_position_embedding: det_f32(711, &[d], 0.05, 0.0),
        patch_weight_flat: det_f32(712, &[d, 3 * 4 * 4], 0.35, 0.0),
        position_embedding: det_f32(713, &[4, d], 0.05, 0.0),
        pre_ln: LayerNorm::from_weights(&ones_d, Some(&zeros_d), Some(1e-5)).unwrap(),
        blocks: vec![block],
        proj_fc1: VisionLinear::from_weights(
            &det_bf16(714, &[merged_dim, merged_dim], 0.25, 0.0),
            None,
        )
        .unwrap(),
        proj_fc2: VisionLinear::from_weights(
            &det_bf16(715, &[projection_dim as i64, merged_dim], 0.4, 0.0),
            None,
        )
        .unwrap(),
    }
}

pub(crate) fn make_solid_png(width: u32, height: u32, rgb: [u8; 3]) -> Vec<u8> {
    let mut bytes = Vec::new();
    let img = image::RgbImage::from_pixel(width, height, image::Rgb(rgb));
    image::DynamicImage::ImageRgb8(img)
        .write_to(
            &mut std::io::Cursor::new(&mut bytes),
            image::ImageFormat::Png,
        )
        .expect("encode solid png");
    bytes
}
