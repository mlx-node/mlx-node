use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use mlx_core::array::{DType, MxArray};
use mlx_core::engine::checkpoint_source::CheckpointSource;
use mlx_core::models::gemma4::config::Gemma4Config;
use mlx_core::models::gemma4::model::Gemma4Inner;
use mlx_core::models::gemma4::persistence::*;
use mlx_core::models::quant_dispatch::default_per_layer_quant;
use mlx_core::models::quantized_linear::{
    MXFP8_BITS, MXFP8_GROUP_SIZE, MXFP8_MODE, PerLayerMode, PerLayerQuant,
};
use mlx_core::utils::gguf::NativeGgufFamily;

fn work_dir(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("mlx-gemma4-{tag}-{}", uuid::Uuid::new_v4()))
}

async fn resolve_gguf(gguf: &Path, cache: &Path) -> CheckpointSource {
    let source = CheckpointSource::resolve_in(gguf, NativeGgufFamily::Gemma4, Some(cache))
        .await
        .unwrap();
    let CheckpointSource::Gguf(ckpt) = &source else {
        panic!("the gemma GGUF resolved to a plain directory");
    };
    ckpt.check_asset_config().unwrap();
    source
}

fn gguf_checkpoint(
    source: &CheckpointSource,
) -> &mlx_core::engine::checkpoint_source::GgufCheckpoint {
    match source {
        CheckpointSource::Gguf(ckpt) => ckpt,
        CheckpointSource::Dir(_) => unreachable!(),
    }
}

#[tokio::test]
async fn gemma_mmproj_appended_only_with_media() {
    use mlx_core::utils::gguf_test_fixtures::write_import_fixture;

    let work = work_dir("mmproj");
    let fx = write_import_fixture("gemma4-mmproj", &work.join("src"));
    let source = resolve_gguf(&fx.main, &work.join("cache")).await;
    let ckpt = gguf_checkpoint(&source);
    let media_on = parse_config(&ckpt.asset_dir).unwrap();
    assert!(should_load_media_sidecar(&media_on));
    let mut media_off = media_on.clone();
    media_off.vision_config = None;
    media_off.unified_vision_config = None;
    media_off.has_audio = false;
    assert!(!should_load_media_sidecar(&media_off));

    let is_media = |key: &String| key.contains("embed_vision");
    let (on, _) = load_gemma_weights(
        &ckpt.asset_dir,
        &media_on,
        Some(ckpt.preload_input(false)),
        usize::MAX,
    )
    .unwrap();
    let (off, _) = load_gemma_weights(
        &ckpt.asset_dir,
        &media_off,
        Some(ckpt.preload_input(false)),
        usize::MAX,
    )
    .unwrap();
    let media_keys: Vec<&String> = on.keys().filter(|key| is_media(key)).collect();
    assert!(
        !media_keys.is_empty(),
        "media on: the mmproj tensors were not appended"
    );
    let leaked: Vec<&String> = off.keys().filter(|key| is_media(key)).collect();
    assert!(
        leaked.is_empty(),
        "media off: the mmproj tensors were appended: {leaked:?}"
    );
    assert_eq!(
        off.len() + media_keys.len(),
        on.len(),
        "media on/off differ beyond the mmproj tensors"
    );
    source.release_lease();
    std::fs::remove_dir_all(&work).ok();
}

#[tokio::test]
async fn gemma_ple_shards_from_preload_pass_validation() {
    use mlx_core::utils::gguf::{GgufMetaValue, GgufTensorType};
    use mlx_core::utils::gguf_test_fixtures::build_minimal_gguf;

    const ROWS: u64 = 64;
    const COLS: u64 = 4;
    const BUDGET: usize = 100;
    let rows_per_shard = BUDGET / (COLS as usize * 2);
    let bf16 = |n: usize, seed: u16| -> Vec<u8> {
        (0..n as u16)
            .flat_map(|i| (0x3c00u16 + seed.wrapping_add(i)).to_le_bytes())
            .collect()
    };
    let f32s = |n: usize| -> Vec<u8> { (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect() };
    let (embed, proj, ple) = (bf16(32, 0), bf16(32, 100), bf16((ROWS * COLS) as usize, 7));
    let (norm, proj_norm) = (f32s(8), f32s(4));

    let work = work_dir("ple");
    let src = work.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        src.join("config.json"),
        serde_json::json!({
            "model_type": "gemma4",
            "text_config": {
                "num_hidden_layers": 0,
                "hidden_size_per_layer_input": COLS,
                "vocab_size_per_layer_input": ROWS
            }
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(src.join("tokenizer.json"), "{}").unwrap();
    let gguf = src.join("gemma-ple.gguf");
    std::fs::write(
        &gguf,
        build_minimal_gguf(
            &[(
                "general.architecture",
                GgufMetaValue::String("gemma4".into()),
            )],
            &[
                ("token_embd.weight", &[8, 4], GgufTensorType::BF16, &embed),
                ("output_norm.weight", &[8], GgufTensorType::F32, &norm),
                (
                    "model.per_layer_model_projection.weight",
                    &[8, 4],
                    GgufTensorType::BF16,
                    &proj,
                ),
                (
                    "model.per_layer_projection_norm.weight",
                    &[4],
                    GgufTensorType::F32,
                    &proj_norm,
                ),
                (
                    "model.embed_tokens_per_layer.weight",
                    &[COLS, ROWS],
                    GgufTensorType::BF16,
                    &ple,
                ),
            ],
        ),
    )
    .unwrap();

    let source = resolve_gguf(&gguf, &work.join("cache")).await;
    let ckpt = gguf_checkpoint(&source);
    let config = parse_config(&ckpt.asset_dir).unwrap();
    assert!(config.per_layer_input_embeds, "fixture config has no PLE");

    let (whole, none) = load_gemma_weights(
        &ckpt.asset_dir,
        &config,
        Some(ckpt.preload_input(false)),
        usize::MAX,
    )
    .unwrap();
    assert!(none.is_none(), "a PLE under the budget was sharded");
    let want = whole["model.embed_tokens_per_layer.weight"]
        .to_uint16_native()
        .unwrap();

    let (mut params, shards) = load_gemma_weights(
        &ckpt.asset_dir,
        &config,
        Some(ckpt.preload_input(false)),
        BUDGET,
    )
    .unwrap();
    let (shards, rps) = shards.expect("the PLE above the budget was not sharded");
    assert_eq!(rps, rows_per_shard, "rows per shard");
    assert_eq!(
        shards.len(),
        (ROWS as usize).div_ceil(rows_per_shard),
        "shard count"
    );
    assert!(
        !params.contains_key("model.embed_tokens_per_layer.weight"),
        "the sharded PLE is still in the weight map"
    );
    let mut got = Vec::new();
    for (i, shard) in shards.iter().enumerate() {
        assert!(shard.nbytes() <= BUDGET, "shard {i}: {} B", shard.nbytes());
        got.extend(shard.to_uint16_native().unwrap());
    }
    assert_eq!(got, want, "PLE shard bytes differ from the whole table");

    let sanitized = sanitize_weights(&mut params, &config).unwrap();
    let validated = validate_required_weights(&sanitized, &config, true);
    assert!(
        validated.is_ok(),
        "PLE shards from the preload failed validation: {}",
        validated
            .as_ref()
            .err()
            .map(|e| e.reason.as_str())
            .unwrap_or_default()
    );
    let err = validate_required_weights(&sanitized, &config, false).unwrap_err();
    assert!(
        err.reason.contains(PLE_EMBED_KEY),
        "unexpected error: {}",
        err.reason
    );
    source.release_lease();
    std::fs::remove_dir_all(&work).ok();
}

/// Write a `config.json` into a fresh temp dir and run `parse_config` on it.
/// Returns the parsed config plus the temp dir path so the caller can clean up.
fn parse_config_from_json(json: serde_json::Value) -> (Gemma4Config, std::path::PathBuf) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "gemma4_parse_config_test_{}_{}",
        std::process::id(),
        id
    ));
    fs::create_dir_all(&dir).expect("create temp config dir");
    fs::write(
        dir.join("config.json"),
        serde_json::to_string(&json).expect("serialize config json"),
    )
    .expect("write config.json");
    let cfg = parse_config(&dir).expect("parse_config");
    (cfg, dir)
}

#[test]
fn paged_config_reads_root_options_without_nested_fallback() {
    let mut raw = serde_json::json!({
        "text_config": {
            "hidden_size": 64,
            "paged_cache_memory_mb": 999,
            "paged_block_size": 32,
            "use_block_paged_cache": true,
            "persist_paged_cache": true
        }
    });
    let (absent, dir) = parse_config_from_json(raw.clone());
    std::fs::remove_dir_all(dir).unwrap();
    assert_eq!(absent.paged_cache_memory_mb, None);
    assert_eq!(absent.paged_block_size, None);
    assert_eq!(absent.use_block_paged_cache, None);
    assert_eq!(absent.persist_paged_cache, None);
    raw["paged_cache_memory_mb"] = serde_json::json!(4294967360_u64);
    raw["paged_block_size"] = serde_json::json!(-1);
    raw["pagedBlockSize"] = serde_json::json!(32);
    raw["use_block_paged_cache"] = serde_json::json!(false);
    raw["persist_paged_cache"] = serde_json::json!(false);
    let (config, dir) = parse_config_from_json(raw);
    std::fs::remove_dir_all(dir).unwrap();
    assert_eq!(config.paged_cache_memory_mb, Some(64));
    assert_eq!(config.paged_block_size, None);
    assert_eq!(config.use_block_paged_cache, Some(false));
    assert_eq!(config.persist_paged_cache, Some(false));
}

/// The unified 12B checkpoint advertises `model_type == "gemma4_unified"`
/// (and the unified conditional-generation architecture) plus a
/// `text_config.use_bidirectional_attention == "vision"`. `parse_config`
/// must flag it `is_unified` and surface that field, while a plain `gemma4`
/// checkpoint stays `is_unified == false`.
#[test]
fn parse_config_detects_unified_text_model() {
    let unified = serde_json::json!({
        "model_type": "gemma4_unified",
        "architectures": ["Gemma4UnifiedForConditionalGeneration"],
        "tie_word_embeddings": true,
        "text_config": {
            "model_type": "gemma4_unified_text",
            "hidden_size": 3840,
            "num_hidden_layers": 48,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 256,
            "intermediate_size": 15360,
            "use_bidirectional_attention": "vision"
        },
        "vision_config": {
            "model_type": "gemma4_unified_vision",
            "model_patch_size": 48,
            "mm_embed_dim": 3840,
            "mm_posemb_size": 1120,
            "num_soft_tokens": 280,
            "output_proj_dims": 3840,
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "rms_norm_eps": 1e-6
        },
        "image_token_id": 258880,
        "audio_token_id": 258881,
        "boa_token_id": 256000,
        "eoa_token_index": 258883,
        "audio_config": {
            "model_type": "gemma4_unified_audio",
            "audio_embed_dim": 640,
            "audio_samples_per_token": 640,
            "output_proj_dims": 640,
            "hidden_size": 640,
            "rms_norm_eps": 1e-6
        }
    });
    let (cfg, dir) = parse_config_from_json(unified);
    assert!(cfg.is_unified, "gemma4_unified must set is_unified=true");
    // Audio fields parse from the unified config (top-level ids + audio_config).
    assert!(cfg.has_audio, "audio_config presence must set has_audio");
    assert_eq!(cfg.audio_token_id, Some(258881));
    assert_eq!(cfg.boa_token_id, Some(256000));
    assert_eq!(
        cfg.eoa_token_id,
        Some(258883),
        "eoa_token_id must parse from eoa_token_index"
    );
    assert_eq!(cfg.audio_samples_per_token, Some(640));
    assert_eq!(
        cfg.use_bidirectional_attention.as_deref(),
        Some("vision"),
        "use_bidirectional_attention must round-trip from text_config"
    );
    // Unified vision_config must NOT enable the dense SigLIP vision tower.
    assert!(
        cfg.vision_config.is_none(),
        "unified checkpoint must load text-only (vision_config None)"
    );
    // The encoder-free unified vision config must be populated instead.
    let uvc = cfg
        .unified_vision_config
        .as_ref()
        .expect("unified checkpoint must populate unified_vision_config");
    assert_eq!(uvc.model_patch_size, 48);
    assert_eq!(uvc.mm_embed_dim, 3840);
    assert_eq!(uvc.mm_posemb_size, 1120);
    assert_eq!(uvc.num_soft_tokens, 280);
    assert_eq!(uvc.output_proj_dims, 3840);
    assert_eq!(uvc.patch_size, 16);
    assert_eq!(uvc.pooling_kernel_size, 3);
    assert!(
        should_load_media_sidecar(&cfg),
        "unified vision/audio config must request vision.safetensors"
    );
    let mut vision_only = cfg.clone();
    vision_only.has_audio = false;
    assert!(
        should_load_media_sidecar(&vision_only),
        "unified vision-only config must request vision.safetensors"
    );
    let mut audio_only = cfg.clone();
    audio_only.unified_vision_config = None;
    assert!(
        should_load_media_sidecar(&audio_only),
        "unified audio-only config must request vision.safetensors"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// A plain gemma4 checkpoint must never populate `unified_vision_config`,
/// even if it carries a (SigLIP) `vision_config`.
#[test]
fn parse_config_plain_gemma4_has_no_unified_vision_config() {
    let plain = serde_json::json!({
        "model_type": "gemma4_text",
        "text_config": { "hidden_size": 3840 }
    });
    let (cfg, dir) = parse_config_from_json(plain);
    assert!(
        cfg.unified_vision_config.is_none(),
        "plain gemma4 must leave unified_vision_config None"
    );
    assert!(
        !should_load_media_sidecar(&cfg),
        "plain gemma4 must not request vision.safetensors"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// A plain `gemma4` config carrying the SigLIP `vision_config` (the
/// `unsloth/gemma-4-26B-A4B-it-GGUF` shape) is the one case where
/// `should_load_media_sidecar` and `native_gguf_requires_media` diverge:
/// the checkpoint reads `vision.safetensors` when the prepare stage
/// produced one, but the companion stays opportunistic — never a
/// preflight requirement.
#[test]
fn plain_siglip_vision_config_loads_but_does_not_require_sidecar() {
    let siglip = serde_json::json!({
        "model_type": "gemma4",
        "text_config": { "hidden_size": 3840 },
        "vision_config": {
            "hidden_size": 1152,
            "num_hidden_layers": 27,
            "num_attention_heads": 16,
            "head_dim": 72,
            "patch_size": 16,
            "position_embedding_size": 10240,
        },
    });
    let (cfg, dir) = parse_config_from_json(siglip);
    assert!(
        cfg.vision_config.is_some(),
        "plain gemma4 must populate the SigLIP vision_config"
    );
    assert!(
        should_load_media_sidecar(&cfg),
        "SigLIP vision_config must request vision.safetensors when present"
    );
    assert!(
        !native_gguf_requires_media(&dir).expect("requires_media"),
        "the gemma4v companion is optional — never a preflight requirement"
    );
    assert!(
        native_gguf_declares_vision_tower(&dir).expect("declares_vision_tower"),
        "the same config must report the opportunistic pairing probe"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// Write a config.json into a fresh temp dir (no weights) for
/// `load_from_dir` guard tests that must fail BEFORE any weight I/O.
fn write_config_dir(json: serde_json::Value) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "gemma4_dspark_load_guard_test_{}_{}",
        std::process::id(),
        id
    ));
    fs::create_dir_all(&dir).expect("create temp config dir");
    fs::write(
        dir.join("config.json"),
        serde_json::to_string(&json).expect("serialize config json"),
    )
    .expect("write config.json");
    dir
}

#[test]
fn embedded_draft_directory_is_discovered() {
    let dir = write_config_dir(serde_json::json!({
        "model_type": "gemma4_text",
        "text_config": { "hidden_size": 64 }
    }));
    let embedded = dir.join(EMBEDDED_DRAFT_DIR);
    fs::create_dir_all(&embedded).expect("create embedded draft dir");

    let resolved = resolve_draft_model_path(&dir, None)
        .expect("embedded draft discovery must succeed")
        .expect("embedded draft must be present");
    assert_eq!(resolved, embedded);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn checkpoint_without_embedded_draft_keeps_plain_load_policy() {
    let dir = write_config_dir(serde_json::json!({
        "model_type": "gemma4_text",
        "text_config": { "hidden_size": 64 }
    }));

    let resolved = resolve_draft_model_path(&dir, None)
        .expect("missing embedded draft must not fail discovery");
    assert!(resolved.is_none());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn explicit_draft_path_overrides_embedded_directory() {
    let dir = write_config_dir(serde_json::json!({
        "model_type": "gemma4_text",
        "text_config": { "hidden_size": 64 }
    }));
    fs::create_dir_all(dir.join(EMBEDDED_DRAFT_DIR)).expect("create embedded draft dir");
    let explicit = dir.join("explicit-draft");

    let resolved = resolve_draft_model_path(
        &dir,
        Some(explicit.to_str().expect("utf8 explicit draft path")),
    )
    .expect("explicit draft resolution must succeed")
    .expect("explicit draft must be present");
    assert_eq!(resolved, explicit);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn embedded_draft_non_directory_is_rejected() {
    let dir = write_config_dir(serde_json::json!({
        "model_type": "gemma4_text",
        "text_config": { "hidden_size": 64 }
    }));
    fs::write(dir.join(EMBEDDED_DRAFT_DIR), b"not a directory")
        .expect("write malformed embedded draft path");

    let err = resolve_draft_model_path(&dir, None)
        .expect_err("a non-directory embedded draft must be rejected");
    assert!(
        err.reason.contains("exists but is not a directory"),
        "unexpected error: {}",
        err.reason
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn embedded_draft_coexists_with_explicit_paged_cache() {
    let dir = write_config_dir(serde_json::json!({
        "model_type": "gemma4_text",
        "text_config": { "hidden_size": 64 },
        "use_block_paged_cache": true
    }));
    fs::create_dir_all(dir.join(EMBEDDED_DRAFT_DIR)).expect("create embedded draft dir");

    let err = match Gemma4Inner::load_from_dir(dir.to_str().expect("utf8 temp dir"), None) {
        Ok(_) => panic!("temp dir has no weights; the load must fail downstream"),
        Err(e) => e,
    };
    assert!(
        err.reason.contains("No safetensors files found")
            && !err.reason.contains("use_block_paged_cache=true"),
        "paged target pools and an embedded draft must pass the feature guard: {}",
        err.reason
    );
    let _ = fs::remove_dir_all(&dir);
}

/// A separately supplied draft coexists with explicitly enabled paged
/// target pools; this fixture then fails later because it has no weights.
#[test]
fn dspark_draft_coexists_with_explicit_paged_cache() {
    let dir = write_config_dir(serde_json::json!({
        "model_type": "gemma4_text",
        "text_config": { "hidden_size": 64 },
        "use_block_paged_cache": true
    }));
    let err = match Gemma4Inner::load_from_dir(
        dir.to_str().expect("utf8 temp dir"),
        Some("/nonexistent/dspark-draft"),
    ) {
        Ok(_) => panic!("temp dir has no weights; the load must fail downstream"),
        Err(e) => e,
    };
    assert!(
        err.reason.contains("No safetensors files found")
            && !err.reason.contains("use_block_paged_cache=true"),
        "paged target pools and draft_model_path must pass the feature guard: {}",
        err.reason
    );
    let _ = fs::remove_dir_all(&dir);
}

/// With `use_block_paged_cache` unset, a draft request keeps the paged
/// default and fails later on the deliberately missing weights.
#[test]
fn dspark_draft_with_unset_paged_flag_passes_the_guard() {
    let dir = write_config_dir(serde_json::json!({
        "model_type": "gemma4_text",
        "text_config": { "hidden_size": 64 }
    }));
    let err = match Gemma4Inner::load_from_dir(
        dir.to_str().expect("utf8 temp dir"),
        Some("/nonexistent/dspark-draft"),
    ) {
        Ok(_) => panic!("temp dir has no weights; the load must still fail downstream"),
        Err(e) => e,
    };
    assert!(
        !err.reason.contains("use_block_paged_cache=true"),
        "unset paged flag must not trip the conflict guard, got: {}",
        err.reason
    );
    let _ = fs::remove_dir_all(&dir);
}

/// Draft loading preserves the target's paged-cache choice. The scheduler
/// selects a request-local flat lane only while speculative decode runs;
/// load-time feature suppression would unnecessarily disable batching for
/// every ordinary AR owner.
///
/// ```text
///   explicit      draft   ->  resolved       what it pins
///   None          no      ->  None           forcing is DRAFT-scoped
///   Some(true)    no      ->  Some(true)     ...not a blanket override
///   Some(false)   no      ->  Some(false)    passthrough
///   None          yes     ->  None           keep the paged default
///   Some(false)   yes     ->  Some(false)    explicit flat target
///   Some(true)    yes     ->  Some(true)     explicit paged target
/// ```
///
#[test]
fn draft_paged_cache_resolution_covers_the_whole_truth_table() {
    for (explicit, draft_source, expected, why) in [
        (
            None,
            None,
            None,
            "no draft: an absent key must stay absent, so a plain load keeps the \
             paged default",
        ),
        (
            Some(true),
            None,
            Some(true),
            "no draft: an explicit opt-in must survive — the forcing is scoped to \
             draft loads, not a blanket paged kill switch",
        ),
        (
            Some(false),
            None,
            Some(false),
            "no draft: an explicit opt-out passes through untouched",
        ),
        (
            None,
            Some("draft_model_path"),
            None,
            "draft with the key absent keeps the paged target default; the scheduler \
             hides those pools only while the request-local flat draft lane runs",
        ),
        (
            Some(false),
            Some("embedded draft/ checkpoint"),
            Some(false),
            "draft plus an explicit target opt-out stays flat",
        ),
        (
            Some(true),
            Some("draft_model_path"),
            Some(true),
            "draft plus an explicit paged target keeps both resident features",
        ),
    ] {
        let resolved = resolve_gemma4_draft_paged_cache(explicit, draft_source);
        assert_eq!(
            resolved, expected,
            "resolve_gemma4_draft_paged_cache({explicit:?}, {draft_source:?}) = \
             {resolved:?}, expected {expected:?} — {why}"
        );
    }
}

// ── draft kind probe (load_draft_variant) ──────────────────────────

/// Tiny target config for the kind-probe tests: only the geometry the
/// variant validators compare matters (hidden 8 / vocab 16 guarantees a
/// mismatch against both real-checkpoint-shaped draft configs below).
fn probe_target_config() -> Gemma4Config {
    serde_json::from_value(serde_json::json!({
        "vocab_size": 16,
        "hidden_size": 8,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "intermediate_size": 16,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true,
        "max_position_embeddings": 128,
        "sliding_window": 8,
        "layer_types": [
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention"
        ],
        "eos_token_ids": []
    }))
    .expect("probe target config must deserialize")
}

/// An assistant `model_type` must route to the ASSISTANT loader: the
/// error is the assistant validator's distinct geometry mismatch
/// against the tiny target, not a DSpark schema/architecture error.
#[test]
fn draft_probe_routes_assistant_model_type_to_assistant_loader() {
    let dir = write_config_dir(serde_json::json!({
        "architectures": ["Gemma4UnifiedAssistantForCausalLM"],
        "model_type": "gemma4_unified_assistant",
        "backbone_hidden_size": 3840,
        "use_ordered_embeddings": false,
        "tie_word_embeddings": true,
        "text_config": {
            "hidden_size": 1024,
            "intermediate_size": 8192,
            "num_hidden_layers": 4,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention"
            ],
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 1,
            "head_dim": 256,
            "global_head_dim": 512,
            "attention_k_eq_v": true,
            "sliding_window": 1024,
            "rms_norm_eps": 1e-6,
            "vocab_size": 262144,
            "final_logit_softcapping": null,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional"
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                    "rope_type": "default"
                }
            }
        }
    }));
    let err = match load_draft_variant(&dir, &probe_target_config()) {
        Ok(_) => panic!("a geometry-mismatched assistant draft must be rejected"),
        Err(e) => e,
    };
    assert!(
        err.reason.contains("backbone_hidden_size=3840")
            && err.reason.contains("does not match target hidden_size=8"),
        "expected the assistant validator's geometry error, got: {}",
        err.reason
    );
    let _ = fs::remove_dir_all(&dir);
}

/// A `Gemma4DSparkModel` architecture (and no assistant model_type)
/// must still route to the DSPARK loader: the error is the DSpark
/// validator's distinct geometry mismatch.
#[test]
fn draft_probe_routes_dspark_architecture_to_dspark_loader() {
    let dir = write_config_dir(serde_json::json!({
        "architectures": ["Gemma4DSparkModel"],
        "model_type": "gemma4_text",
        "block_size": 7,
        "mask_token_id": 4,
        "hidden_size": 3840,
        "intermediate_size": 8192,
        "num_hidden_layers": 5,
        "num_attention_heads": 16,
        "global_head_dim": 512,
        "num_global_key_value_heads": 1,
        "rms_norm_eps": 1e-6,
        "final_logit_softcapping": 30.0,
        "vocab_size": 262144,
        "target_layer_ids": [0, 2],
        "num_target_layers": 4,
        "markov_rank": 2,
        "markov_head_type": "vanilla",
        "enable_confidence_head": true,
        "attention_k_eq_v": true,
        "rope_parameters": {
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1000000.0,
                "rope_type": "proportional"
            }
        }
    }));
    let err = match load_draft_variant(&dir, &probe_target_config()) {
        Ok(_) => panic!("a geometry-mismatched DSpark draft must be rejected"),
        Err(e) => e,
    };
    assert!(
        err.reason.contains("DSpark draft hidden_size=3840")
            && err.reason.contains("does not match target hidden_size=8"),
        "expected the DSpark validator's geometry error, got: {}",
        err.reason
    );
    let _ = fs::remove_dir_all(&dir);
}

/// A draft config matching NEITHER kind is a hard error naming both
/// accepted kinds (so a typo'd checkpoint points at the fix).
#[test]
fn draft_probe_unknown_kind_errors_naming_both_kinds() {
    let dir = write_config_dir(serde_json::json!({
        "architectures": ["SomeOtherModel"],
        "model_type": "gemma4_text"
    }));
    let err = match load_draft_variant(&dir, &probe_target_config()) {
        Ok(_) => panic!("an unknown draft kind must be rejected"),
        Err(e) => e,
    };
    assert!(
        err.reason.contains("gemma4_assistant")
            && err.reason.contains("gemma4_unified_assistant")
            && err.reason.contains("Gemma4DSparkModel"),
        "the error must name both accepted draft kinds, got: {}",
        err.reason
    );
    let _ = fs::remove_dir_all(&dir);
}

/// Loading WITH the draft must report a strictly larger weight-byte
/// total to the cache-limit coordinator than loading without — larger
/// by EXACTLY the draft checkpoint's tensor bytes (the draft's ~GBs of
/// bf16 are model-owned resident weights; omitting them over-grants
/// cache on exactly the constrained devices the limit protects).
///
/// Run (single-threaded; two sequential full 12B loads):
///
/// ```shell
/// PATH=/usr/bin:$PATH SDKROOT=$(xcrun --show-sdk-path) \
/// MLX_TEST_GEMMA4_MODEL_PATH=... MLX_TEST_GEMMA4_DSPARK_PATH=... \
///     cargo test -p mlx-core --lib --release -- --ignored \
///     --test-threads=1 load_with_draft_registers_strictly_larger_weight_bytes
/// ```
#[test]
#[ignore = "needs MLX_TEST_GEMMA4_MODEL_PATH + MLX_TEST_GEMMA4_DSPARK_PATH (two full 12B loads)"]
fn load_with_draft_registers_strictly_larger_weight_bytes() {
    let (Ok(model), Ok(draft)) = (
        std::env::var("MLX_TEST_GEMMA4_MODEL_PATH"),
        std::env::var("MLX_TEST_GEMMA4_DSPARK_PATH"),
    ) else {
        eprintln!("skipping: set MLX_TEST_GEMMA4_MODEL_PATH + MLX_TEST_GEMMA4_DSPARK_PATH");
        return;
    };
    // Two full loads back-to-back: skip the warmup forwards.
    // SAFETY: env-gated model test, run single-threaded by contract.
    unsafe { std::env::set_var("GEMMA4_NO_WARMUP", "1") };
    let plain_bytes = {
        let (_inner, bytes) =
            Gemma4Inner::load_from_dir(&model, None).expect("plain 12B load failed");
        bytes
    };
    mlx_core::array::clear_cache();
    let (inner, with_draft_bytes) =
        Gemma4Inner::load_from_dir(&model, Some(&draft)).expect("12B + draft load failed");
    unsafe { std::env::remove_var("GEMMA4_NO_WARMUP") };

    let draft_bytes = inner
        .draft
        .as_ref()
        .expect("draft must be attached")
        .weight_bytes();
    assert!(
        draft_bytes > (1u64 << 30),
        "the real 12B draft checkpoint is multi-GB, got {draft_bytes} bytes"
    );
    assert!(
        with_draft_bytes > plain_bytes,
        "draft load must register strictly more weight bytes \
         (with={with_draft_bytes} without={plain_bytes})"
    );
    assert_eq!(
        with_draft_bytes,
        plain_bytes.saturating_add(draft_bytes),
        "the weight-byte delta must be exactly the draft checkpoint's tensor bytes"
    );
    println!(
        "[draft_weight_bytes] without={plain_bytes} with={with_draft_bytes} \
         draft={draft_bytes}"
    );
}

#[test]
fn parse_config_unified_via_architecture_only() {
    let unified = serde_json::json!({
        "architectures": ["Gemma4UnifiedForConditionalGeneration"],
        "text_config": { "hidden_size": 3840 }
    });
    let (cfg, dir) = parse_config_from_json(unified);
    assert!(
        cfg.is_unified,
        "architecture alone must set is_unified=true"
    );
    assert!(
        !should_load_media_sidecar(&cfg),
        "unified text-only config must not request vision.safetensors"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn parse_config_plain_gemma4_is_not_unified() {
    let plain = serde_json::json!({
        "model_type": "gemma4_text",
        "text_config": { "hidden_size": 3840 }
    });
    let (cfg, dir) = parse_config_from_json(plain);
    assert!(!cfg.is_unified, "plain gemma4 must keep is_unified=false");
    assert_eq!(cfg.use_bidirectional_attention, None);
    // No audio_config → audio stays inert (purely additive for unified).
    assert!(!cfg.has_audio, "plain gemma4 must keep has_audio=false");
    assert_eq!(cfg.audio_token_id, None);
    assert_eq!(cfg.boa_token_id, None);
    assert_eq!(cfg.eoa_token_id, None);
    assert_eq!(cfg.audio_samples_per_token, None);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn parse_config_non_unified_audio_config_stays_inert() {
    // Real non-unified gemma4 checkpoints DO carry an `audio_config` key:
    // E2B ships a legacy mel dict, 26B/31B ship `audio_config: null`. Keying
    // `has_audio` on mere presence would wrongly enable the unified raw-window
    // audio path and break their loads. All must stay inert.
    for audio_config in [
        // E2B-shape: legacy mel `audio_config` object (would mis-load a
        // [1536,1536] projection into a 640→hidden embedder).
        serde_json::json!({ "model_type": "gemma4_unified_audio", "audio_embed_dim": 1536 }),
        // 26B/31B-shape: explicit null.
        serde_json::Value::Null,
    ] {
        let plain = serde_json::json!({
            "model_type": "gemma4",
            "text_config": { "hidden_size": 3840 },
            "audio_config": audio_config,
            // Even a stray top-level audio_token_id must not leak in.
            "audio_token_id": 258881,
        });
        let (cfg, dir) = parse_config_from_json(plain);
        assert!(!cfg.is_unified, "model_type gemma4 must stay non-unified");
        assert!(
            !cfg.has_audio,
            "non-unified gemma4 must keep has_audio=false regardless of audio_config"
        );
        assert_eq!(cfg.audio_token_id, None, "audio ids must stay None");
        assert_eq!(cfg.boa_token_id, None);
        assert_eq!(cfg.eoa_token_id, None);
        assert_eq!(cfg.audio_samples_per_token, None);
        let _ = fs::remove_dir_all(&dir);
    }
}

/// The widener runs before `apply_weights`, and a K-quant group passes its
/// filters (uint32 `.weight`, drifted `Affine` mode). Widening the float16
/// `.biases` would erase the signature
/// `ensure_kquant_storage_resolves_kquant` needs, turning a named refusal
/// into an anonymous shape error on the first forward.
///
/// Q6_K was never at risk (int8 scales are not float16); asserted so a
/// change to either dtype table has to face both.
#[test]
fn affine_sidecar_widen_leaves_kquant_storage_alone() {
    for (label, scales) in [
        ("q4k/q5k", MxArray::zeros(&[2, 32], Some(DType::Uint8))),
        ("q6k", MxArray::zeros(&[2, 16], Some(DType::Int8))),
    ] {
        let mut params = HashMap::new();
        params.insert(
            "layers.0.self_attn.q_proj.weight".to_string(),
            MxArray::zeros(&[2, 64], Some(DType::Uint32)).expect("packed weight"),
        );
        params.insert(
            "layers.0.self_attn.q_proj.scales".to_string(),
            scales.expect("kquant scales"),
        );
        params.insert(
            "layers.0.self_attn.q_proj.biases".to_string(),
            MxArray::zeros(&[2, 2], Some(DType::Float16)).expect("ggml d"),
        );

        let stats = widen_bf16_affine_text_qmm_sidecars(
            &mut params,
            true,
            4,
            32,
            Some(PerLayerMode::Affine),
            &HashMap::new(),
            &Default::default(),
        )
        .expect("widen");

        assert_eq!(stats.arrays, 0, "{label}: K-quant storage must not widen");
        assert_eq!(stats.projections, 0, "{label}: no projection may count");
        assert_eq!(
            params["layers.0.self_attn.q_proj.biases"]
                .dtype()
                .expect("biases dtype"),
            DType::Float16,
            "{label}: the float16 .biases is the guard's signature and must survive"
        );
    }
}

#[test]
fn affine_decode_retention_respects_symmetry_overrides_and_storage() {
    use mlx_core::models::quant_dispatch::SymmetricZeroPoints;
    let q = "layers.0.self_attn.q_proj";
    let k = "layers.0.self_attn.k_proj";
    let v = "layers.0.self_attn.v_proj";
    let media = "embed_vision.embedding_projection";
    let mut params = HashMap::new();
    for prefix in [q, k, v, media] {
        let scales = MxArray::from_float32(&[0.0371; 8], &[8, 1])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let biases = scales
            .mul_scalar(if prefix == k { -3.0 } else { -8.0 })
            .unwrap();
        params.insert(
            format!("{prefix}.weight"),
            MxArray::zeros(&[8, 4], Some(DType::Uint32)).unwrap(),
        );
        params.insert(format!("{prefix}.scales"), scales);
        params.insert(format!("{prefix}.biases"), biases);
    }
    let original = params[&format!("{q}.scales")]
        .to_float32()
        .unwrap()
        .to_vec();
    let zero_points = SymmetricZeroPoints {
        default: Some(8),
        per_layer: HashMap::from([(k.to_string(), None), (v.to_string(), None)]),
    };
    let per_layer = HashMap::from([(
        v.to_string(),
        PerLayerQuant {
            bits: 4,
            group_size: 32,
            mode: PerLayerMode::Mxfp4,
            input_amax: None,
            layout: Default::default(),
        },
    )]);
    let stats = widen_bf16_affine_text_qmm_sidecars(
        &mut params,
        true,
        4,
        32,
        Some(PerLayerMode::Affine),
        &per_layer,
        &zero_points,
    )
    .unwrap();
    let enabled = mixed_affine_qmv_enabled_for_test();
    assert_eq!(stats.decode_bytes, if enabled { 48 } else { 0 });
    assert!(!params.contains_key(&format!("{q}.decode_biases")));
    for prefix in [v, media] {
        assert!(
            !params
                .keys()
                .any(|key| key.starts_with(&format!("{prefix}.decode_")))
        );
        assert_eq!(
            params[&format!("{prefix}.scales")].dtype().unwrap(),
            DType::Float16
        );
    }
    assert!(
        !params.contains_key(&format!("{k}.decode_q4_0_scales")),
        "asymmetric override must shadow Q4_0"
    );
    if enabled {
        let retained = &params[&format!("{q}.decode_q4_0_scales")];
        assert_eq!(retained.dtype().unwrap(), DType::Float16);
        assert_eq!(retained.to_float32().unwrap().to_vec(), original);
        assert_eq!(
            params[&format!("{k}.decode_biases")].dtype().unwrap(),
            DType::Float16
        );
    } else {
        assert!(!params.keys().any(|key| key.contains(".decode_")));
    }
    assert_eq!(
        params[&format!("{q}.scales")].dtype().unwrap(),
        DType::Float32
    );
    assert_eq!(
        params[&format!("{k}.biases")].dtype().unwrap(),
        DType::Float32
    );
}

#[test]
fn affine_sidecar_widen_gate_requires_explicit_nested_bfloat16() {
    let cases = [
        (
            serde_json::json!({
                "dtype": "float16",
                "text_config": { "dtype": "bfloat16" }
            }),
            true,
        ),
        (
            serde_json::json!({
                "text_config": { "torch_dtype": "BFLOAT16" }
            }),
            true,
        ),
        (
            serde_json::json!({
                "dtype": "bfloat16",
                "text_config": { "hidden_size": 64 }
            }),
            false,
        ),
        (
            serde_json::json!({
                "dtype": "bfloat16",
                "text_config": { "dtype": "float16" }
            }),
            false,
        ),
        (
            serde_json::json!({
                "text_config": {
                    "dtype": "float16",
                    "torch_dtype": "bfloat16"
                }
            }),
            false,
        ),
    ];

    for (json, expected) in cases {
        let dir = write_config_dir(json);
        let parsed = parse_config_with_load_metadata(&dir).expect("parse load metadata");
        assert_eq!(
            parsed.text_config_explicitly_bfloat16, expected,
            "only an explicit nested text dtype may enable widening"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn affine_sidecar_widen_selection_excludes_mixed_modes_embeddings_and_media() {
    let packed = || MxArray::zeros(&[2, 4], Some(DType::Uint32)).expect("packed weight");
    let f16 = || {
        MxArray::from_float32(&[0.03125, 0.0625], &[2, 1])
            .expect("sidecar")
            .astype(DType::Float16)
            .expect("f16 sidecar")
    };
    let mut params: HashMap<String, MxArray> = HashMap::new();
    {
        let mut insert_affine_shaped = |prefix: &str| {
            params.insert(format!("{prefix}.weight"), packed());
            params.insert(format!("{prefix}.scales"), f16());
            params.insert(format!("{prefix}.biases"), f16());
        };

        // These two are real text QMM projections and use the affine default.
        insert_affine_shaped("layers.0.self_attn.q_proj");
        insert_affine_shaped("lm_head");
        // Mixed-mode overrides must win over the affine default even when a
        // malformed fixture uses FP16 sidecars instead of each MX mode's uint8
        // scale storage. This proves selection is metadata-driven, not dtype- or
        // suffix-only.
        insert_affine_shaped("layers.0.self_attn.k_proj");
        insert_affine_shaped("layers.0.self_attn.v_proj");
        insert_affine_shaped("layers.0.self_attn.o_proj");
        insert_affine_shaped("layers.0.mlp.gate_proj");
    }

    // Affine-shaped, but not text QMM paths: packed embedding lookup and
    // unified media projection must retain their FP16 dequant semantics.
    params.insert("embed_tokens.weight".into(), packed());
    params.insert("embed_tokens.scales".into(), f16());
    params.insert("embed_tokens.biases".into(), f16());
    params.insert("embed_vision.embedding_projection.weight".into(), packed());
    params.insert("embed_vision.embedding_projection.scales".into(), f16());
    params.insert("embed_vision.embedding_projection.biases".into(), f16());

    // A dense sibling with a stray scales key cannot be treated as packed
    // affine storage.
    params.insert(
        "layers.0.mlp.up_proj.weight".into(),
        MxArray::zeros(&[2, 32], Some(DType::BFloat16)).expect("dense weight"),
    );
    params.insert("layers.0.mlp.up_proj.scales".into(), f16());

    let plq = |mode| PerLayerQuant {
        bits: 4,
        group_size: 32,
        mode,
        input_amax: None,
        layout: Default::default(),
    };
    let per_layer_quant = HashMap::from([
        ("layers.0.self_attn.k_proj".into(), plq(PerLayerMode::Mxfp4)),
        ("layers.0.self_attn.v_proj".into(), plq(PerLayerMode::Mxfp8)),
        ("layers.0.self_attn.o_proj".into(), plq(PerLayerMode::Nvfp4)),
        ("layers.0.mlp.gate_proj".into(), plq(PerLayerMode::Sym8)),
    ]);

    let stats = widen_bf16_affine_text_qmm_sidecars(
        &mut params,
        true,
        4,
        32,
        Some(PerLayerMode::Affine),
        &per_layer_quant,
        &Default::default(),
    )
    .expect("widen selected sidecars");
    assert_eq!(stats.projections, 2);
    assert_eq!(stats.arrays, 4);
    assert_eq!(stats.source_bytes, 16);
    assert_eq!(stats.resident_bytes, 32);

    for prefix in ["layers.0.self_attn.q_proj", "lm_head"] {
        assert_eq!(
            params[&format!("{prefix}.scales")].dtype().unwrap(),
            DType::Float32
        );
        assert_eq!(
            params[&format!("{prefix}.biases")].dtype().unwrap(),
            DType::Float32
        );
    }
    for prefix in [
        "layers.0.self_attn.k_proj",
        "layers.0.self_attn.v_proj",
        "layers.0.self_attn.o_proj",
        "layers.0.mlp.gate_proj",
        "embed_tokens",
        "embed_vision.embedding_projection",
    ] {
        assert_eq!(
            params[&format!("{prefix}.scales")].dtype().unwrap(),
            DType::Float16,
            "{prefix} must be excluded"
        );
        assert_eq!(
            params[&format!("{prefix}.biases")].dtype().unwrap(),
            DType::Float16,
            "{prefix} must be excluded"
        );
    }
    assert_eq!(
        params["layers.0.mlp.up_proj.scales"].dtype().unwrap(),
        DType::Float16,
        "a non-packed sibling must be excluded"
    );
}

/// The embedding is the one group the widening above leaves at FP16, and the
/// one group that turns the residual stream into FP32 when the checkpoint is
/// bf16. Only its float sidecars are retargeted, and only when the text
/// config declares bf16.
#[test]
fn embedding_sidecar_alignment_retargets_only_float_embedding_sidecars() {
    let packed = || MxArray::zeros(&[2, 4], Some(DType::Uint32)).expect("packed weight");
    let f16 = || {
        MxArray::from_float32(&[0.03125, 0.0625], &[2, 1])
            .expect("sidecar")
            .astype(DType::Float16)
            .expect("f16 sidecar")
    };
    let bf16 = || {
        MxArray::from_float32(&[0.03125, 0.0625], &[2, 1])
            .expect("sidecar")
            .astype(DType::BFloat16)
            .expect("bf16 sidecar")
    };

    let mut params: HashMap<String, MxArray> = HashMap::new();
    params.insert("embed_tokens.weight".into(), packed());
    params.insert("embed_tokens.scales".into(), f16());
    params.insert("embed_tokens.biases".into(), f16());
    // A text projection's FP16 sidecars are the widening function's business
    // and must not be touched here.
    params.insert("layers.0.self_attn.q_proj.scales".into(), f16());

    assert!(
        align_bf16_affine_embedding_sidecars(&mut params).expect("align"),
        "an FP16 affine embedding group must be retargeted"
    );
    assert_eq!(
        params["embed_tokens.scales"].dtype().unwrap(),
        DType::BFloat16
    );
    assert_eq!(
        params["embed_tokens.biases"].dtype().unwrap(),
        DType::BFloat16
    );
    assert_eq!(
        params["layers.0.self_attn.q_proj.scales"].dtype().unwrap(),
        DType::Float16,
        "the text QMM projections belong to the widening pass"
    );
    // Idempotent: an already-bf16 group is left byte-identical.
    assert!(!align_bf16_affine_embedding_sidecars(&mut params).expect("align"));

    // Integer scales mean a K/IQ group whatever the mode says — those decode
    // to bf16 on their own and must keep their sidecars untouched.
    let mut kquant: HashMap<String, MxArray> = HashMap::new();
    kquant.insert("embed_tokens.weight".into(), packed());
    kquant.insert(
        "embed_tokens.scales".into(),
        MxArray::from_float32(&[1.0, 1.0], &[2, 1])
            .expect("scales")
            .astype(DType::Int8)
            .expect("int8 scales"),
    );
    kquant.insert("embed_tokens.biases".into(), f16());
    assert!(!align_bf16_affine_embedding_sidecars(&mut kquant).expect("align"));
    assert_eq!(
        kquant["embed_tokens.biases"].dtype().unwrap(),
        DType::Float16,
        "a K/IQ group must be left alone"
    );

    // A dense embedding (no group) is a no-op, as is an already-bf16 one.
    let mut dense: HashMap<String, MxArray> = HashMap::new();
    dense.insert("embed_tokens.weight".into(), bf16());
    assert!(!align_bf16_affine_embedding_sidecars(&mut dense).expect("align"));
}

#[test]
fn affine_sidecar_widen_is_value_and_qmm_exact_and_config_gated() {
    let prefix = "layers.0.self_attn.q_proj";
    let packed_words = [
        0x7654_3210,
        0xfedc_ba98,
        0x1357_9bdf,
        0xeca8_6420,
        0x0123_4567,
        0x89ab_cdef,
        0x0246_8ace,
        0x1357_9bdf,
        0x1111_1111,
        0x7777_7777,
        0x9999_9999,
        0xffff_ffff,
        0xaaaa_aaaa,
        0x5555_5555,
        0x0f0f_f0f0,
        0x1234_abcd,
    ];
    let weight = MxArray::from_uint32(&packed_words, &[4, 4]).expect("packed q4 weight");
    let scales = MxArray::from_float32(&[0.03125, 0.0625, 0.125, 0.25], &[4, 1])
        .expect("scales")
        .astype(DType::Float16)
        .expect("f16 scales");
    let biases = MxArray::from_float32(&[-0.25, -0.5, -1.0, -2.0], &[4, 1])
        .expect("biases")
        .astype(DType::Float16)
        .expect("f16 biases");
    let original_scales = scales.to_float32().expect("read scales").to_vec();
    let original_biases = biases.to_float32().expect("read biases").to_vec();
    let input_values: Vec<f32> = (0..64).map(|i| ((i as f32 % 13.0) - 6.0) / 8.0).collect();
    let input = MxArray::from_float32(&input_values, &[2, 32])
        .expect("input")
        .astype(DType::BFloat16)
        .expect("bf16 input");

    let affine_qmm = |weight: &MxArray, scales: &MxArray, biases: &MxArray| {
        let handle = unsafe {
            mlx_sys::mlx_quantized_matmul(
                input.as_raw_ptr(),
                weight.as_raw_ptr(),
                scales.as_raw_ptr(),
                biases.as_raw_ptr(),
                true,
                32,
                4,
                c"affine".as_ptr(),
            )
        };
        MxArray::from_handle(handle, "test_affine_qmm").expect("affine qmm")
    };

    let before = {
        let output = affine_qmm(&weight, &scales, &biases);
        assert_eq!(output.dtype().unwrap(), DType::Float32);
        output.to_float32().expect("read original qmm").to_vec()
    };

    let mut params = HashMap::from([
        (format!("{prefix}.weight"), weight),
        (format!("{prefix}.scales"), scales),
        (format!("{prefix}.biases"), biases),
    ]);

    let gated_off = widen_bf16_affine_text_qmm_sidecars(
        &mut params,
        false,
        4,
        32,
        Some(PerLayerMode::Affine),
        &HashMap::new(),
        &Default::default(),
    )
    .expect("non-bf16 gate");
    assert_eq!(gated_off, AffineSidecarWidenStats::default());
    assert_eq!(
        params[&format!("{prefix}.scales")].dtype().unwrap(),
        DType::Float16
    );

    let stats = widen_bf16_affine_text_qmm_sidecars(
        &mut params,
        true,
        4,
        32,
        Some(PerLayerMode::Affine),
        &HashMap::new(),
        &Default::default(),
    )
    .expect("bf16 affine widening");
    assert_eq!(stats.projections, 1);
    assert_eq!(stats.arrays, 2);
    assert_eq!(stats.source_bytes, 16);
    assert_eq!(stats.resident_bytes, 32);
    assert_eq!(
        params[&format!("{prefix}.scales")]
            .to_float32()
            .expect("read widened scales")
            .to_vec(),
        original_scales,
        "FP16 -> FP32 must preserve every sidecar value exactly"
    );
    assert_eq!(
        params[&format!("{prefix}.biases")]
            .to_float32()
            .expect("read widened biases")
            .to_vec(),
        original_biases,
        "FP16 -> FP32 must preserve every sidecar value exactly"
    );

    // This is the same chunked materialization seam used by model load.
    // Evaluating the cast outputs detaches their FP16 parent graph, so only
    // the widened runtime arrays remain retained by params/model clones.
    let materialize = [
        &params[&format!("{prefix}.scales")],
        &params[&format!("{prefix}.biases")],
    ];
    mlx_core::array::memory::materialize_weights(&materialize)
        .expect("materialize widened sidecars");

    let after = {
        let output = affine_qmm(
            &params[&format!("{prefix}.weight")],
            &params[&format!("{prefix}.scales")],
            &params[&format!("{prefix}.biases")],
        );
        assert_eq!(output.dtype().unwrap(), DType::Float32);
        output.to_float32().expect("read widened qmm").to_vec()
    };
    assert_eq!(
        after, before,
        "pre-widening must preserve the existing promoted-FP32 QMM result bit-for-bit"
    );
}

/// sym8's mandatory f32 `[N]` `.scales` (sibling `.weight` is Int8) must
/// survive `sanitize_weights`' blanket f32->bf16 cast — the exemption is
/// content-based because quant settings load from config.json AFTER
/// sanitize. Every other f32 tensor keeps today's bf16 cast, including
/// affine `.scales` whose sibling weight is packed Uint32.
#[test]
fn sanitize_weights_preserves_f32_scales_only_for_int8_sym8_siblings() {
    let json = serde_json::json!({
        "vocab_size": 8,
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "intermediate_size": 16,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "max_position_embeddings": 64,
    });
    let config: Gemma4Config = serde_json::from_value(json).expect("minimal Gemma4Config");

    let f32_arr =
        |len: usize, shape: &[i64]| MxArray::from_float32(&vec![0.5f32; len], shape).unwrap();
    let mut params: HashMap<String, MxArray> = HashMap::new();
    // sym8-shaped layer: int8 [N,K] weight + f32 [N] scales.
    let w_i8 = f32_arr(4 * 16, &[4, 16]).astype(DType::Int8).unwrap();
    params.insert("layers.0.self_attn.q_proj.weight".into(), w_i8);
    params.insert("layers.0.self_attn.q_proj.scales".into(), f32_arr(4, &[4]));
    // affine-shaped layer: packed uint32 weight + f32 group scales.
    let w_u32 = f32_arr(4 * 2, &[4, 2]).astype(DType::Uint32).unwrap();
    params.insert("layers.0.self_attn.k_proj.weight".into(), w_u32);
    params.insert(
        "layers.0.self_attn.k_proj.scales".into(),
        f32_arr(4, &[4, 1]),
    );
    // Plain f32 tensor — the cast the exemption must NOT disturb.
    params.insert("norm.weight".into(), f32_arr(16, &[16]));

    let sanitized = sanitize_weights(&mut params, &config).expect("sanitize_weights");
    let dt = |k: &str| sanitized.get(k).unwrap().dtype().unwrap();
    assert_eq!(
        dt("layers.0.self_attn.q_proj.scales"),
        DType::Float32,
        "sym8 .scales (Int8 sibling weight) must stay f32"
    );
    assert_eq!(dt("layers.0.self_attn.q_proj.weight"), DType::Int8);
    assert_eq!(
        dt("layers.0.self_attn.k_proj.scales"),
        DType::BFloat16,
        "affine .scales (Uint32 sibling weight) must keep the bf16 cast"
    );
    assert_eq!(dt("norm.weight"), DType::BFloat16);
}

/// Partial dense-MLP quant group: a checkpoint where SOME of
/// gate/up/down ship a quantized group and the rest are dense is
/// truncated/malformed — `apply_weights` must FAIL LOUD naming the
/// projections missing their quant group, never leave the
/// randomly-initialized MLP live (gate quantized, up/down dense) or
/// dense-load packed sidecar weights unchecked (gate dense, up/down
/// quantized). The two happy paths — all-dense and all-quantized — must
/// keep loading.
#[test]
fn partial_dense_mlp_quant_group_fails_loud() {
    let json = serde_json::json!({
        "vocab_size": 8,
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "intermediate_size": 16,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "max_position_embeddings": 64,
        // Skip the GPU paged-KV pool (it rejects the tiny head_dim) —
        // this is a loader-seam test, not an inference test.
        "use_block_paged_cache": false,
    });
    let config: Gemma4Config = serde_json::from_value(json).expect("minimal Gemma4Config");

    let bf16_w = |shape: &[i64]| {
        let n: i64 = shape.iter().product();
        MxArray::from_float32(&vec![0.01f32; n as usize], shape)
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("bf16")
    };
    // Affine-SHAPED quant group (packed Uint32 weight + both companions).
    // The affine builder stores tensors as-is, so dummies are sufficient
    // for this loader-seam test — but the group must be complete, or the
    // missing-bias guard fires first and this stops testing partial
    // quantization at all.
    let quant_group = |p: &mut HashMap<String, MxArray>, base: &str| {
        let w = MxArray::from_float32(&[0.0f32; 4 * 2], &[4, 2])
            .expect("from_float32")
            .astype(DType::Uint32)
            .expect("uint32");
        p.insert(format!("{base}.weight"), w);
        p.insert(format!("{base}.scales"), bf16_w(&[4, 1]));
        p.insert(format!("{base}.biases"), bf16_w(&[4, 1]));
    };
    let run = |params: &HashMap<String, MxArray>| {
        // lm_head.weight is required for untied configs; inject a valid bf16
        // dummy so this loader-seam test can reach the MLP path under test.
        let mut p = params.clone();
        p.entry("lm_head.weight".to_string())
            .or_insert_with(|| bf16_w(&[8, 16]));
        let mut inner = Gemma4Inner::new(config.clone()).expect("Gemma4Inner::new");
        apply_weights(&mut inner, &p, &config, 4, 64, None, &HashMap::new())
    };

    // (a) gate quantized, up/down dense → Err naming up_proj + down_proj.
    let mut params: HashMap<String, MxArray> = HashMap::new();
    quant_group(&mut params, "layers.0.mlp.gate_proj");
    params.insert("layers.0.mlp.up_proj.weight".into(), bf16_w(&[16, 16]));
    params.insert("layers.0.mlp.down_proj.weight".into(), bf16_w(&[16, 16]));
    let err = run(&params).expect_err("partial MLP quant group (gate-only) must fail loud");
    let msg = format!("{err}");
    assert!(
        msg.contains("up_proj") && msg.contains("down_proj") && msg.contains("layers.0.mlp"),
        "error must name the projections missing their quant group, got: {msg}"
    );

    // (b) the inverse mix (gate dense, up/down quantized) must ALSO fail
    // — the old code dense-loaded the packed up/down weights unchecked.
    let mut params: HashMap<String, MxArray> = HashMap::new();
    params.insert("layers.0.mlp.gate_proj.weight".into(), bf16_w(&[16, 16]));
    quant_group(&mut params, "layers.0.mlp.up_proj");
    quant_group(&mut params, "layers.0.mlp.down_proj");
    let err = run(&params).expect_err("partial MLP quant group (gate dense) must fail loud");
    let msg = format!("{err}");
    assert!(
        msg.contains("gate_proj") && !msg.contains("up_proj,"),
        "error must name exactly the projection missing its quant group, got: {msg}"
    );

    // Control 1: all-dense MLP keeps loading through the (dtype-guarded)
    // dense branch.
    let mut params: HashMap<String, MxArray> = HashMap::new();
    params.insert("layers.0.mlp.gate_proj.weight".into(), bf16_w(&[16, 16]));
    params.insert("layers.0.mlp.up_proj.weight".into(), bf16_w(&[16, 16]));
    params.insert("layers.0.mlp.down_proj.weight".into(), bf16_w(&[16, 16]));
    run(&params).expect("all-dense MLP must keep loading");

    // Control 2: all-quantized MLP keeps loading through
    // `set_quantized_dense_mlp`.
    let mut params: HashMap<String, MxArray> = HashMap::new();
    quant_group(&mut params, "layers.0.mlp.gate_proj");
    quant_group(&mut params, "layers.0.mlp.up_proj");
    quant_group(&mut params, "layers.0.mlp.down_proj");
    run(&params).expect("all-quantized MLP must keep loading");
}

/// On Metal the bf16-companion MLX affine 4/64 and 8/64 projections of a
/// gemma-4-e2b-it-4bit-style checkpoint that pass the affine shape rule
/// (`gate_proj`/`up_proj`: `[6144, 1536]`) load as `a4g64@t64` /
/// `a8g64@t64` (sources released from the map), while the attention
/// projections under the rule (N = 256 or K = 256), f16 companions and a
/// non-tileable shape keep MLX's `affine` route.
#[test]
fn affine_bf16_projections_load_tiled_and_f16_or_odd_sites_stay_affine() {
    use mlx_core::models::gemma4::mlp::Gemma4MLPVariant;
    use mlx_core::models::quantized_linear::LinearProj;
    let json = serde_json::json!({
        "vocab_size": 8,
        "hidden_size": 1536,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 256,
        "intermediate_size": 6144,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "max_position_embeddings": 64,
        "use_block_paged_cache": false,
    });
    let config: Gemma4Config = serde_json::from_value(json).expect("minimal Gemma4Config");
    // SAFETY: nullary predicate that catches internally.
    let metal = unsafe { mlx_sys::mlx_metal_is_available() };
    let tiled = |mode: &str| -> String {
        if metal {
            format!("{mode}@t64")
        } else {
            "affine".to_string()
        }
    };
    let mut state = 5u32;
    let mut lcg = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state
    };
    // A deterministic affine [rows x k] group at `bits`/64 with companions
    // of `dtype`.
    let mut insert = |params: &mut HashMap<String, MxArray>,
                      prefix: &str,
                      rows: i64,
                      k: i64,
                      bits: i64,
                      dtype: DType| {
        let words: Vec<u32> = (0..rows * k * bits / 32).map(|_| lcg()).collect();
        let groups = rows * k / 64;
        let scales: Vec<f32> = (0..groups)
            .map(|_| 0.004 + (lcg() % 100) as f32 * 1e-4)
            .collect();
        let biases: Vec<f32> = (0..groups)
            .map(|_| -((lcg() % 100) as f32) * 1e-3)
            .collect();
        params.insert(
            format!("{prefix}.weight"),
            MxArray::from_uint32(&words, &[rows, k * bits / 32]).unwrap(),
        );
        params.insert(
            format!("{prefix}.scales"),
            MxArray::from_float32(&scales, &[rows, k / 64])
                .unwrap()
                .astype(dtype)
                .unwrap(),
        );
        params.insert(
            format!("{prefix}.biases"),
            MxArray::from_float32(&biases, &[rows, k / 64])
                .unwrap()
                .astype(dtype)
                .unwrap(),
        );
    };
    let mut params = HashMap::new();
    for (proj, rows, k) in [
        ("q_proj", 256, 1536),
        ("k_proj", 256, 1536),
        ("o_proj", 1536, 256),
    ] {
        insert(
            &mut params,
            &format!("layers.0.self_attn.{proj}"),
            rows,
            k,
            4,
            DType::BFloat16,
        );
    }
    insert(
        &mut params,
        "layers.0.mlp.gate_proj",
        6144,
        1536,
        4,
        DType::BFloat16,
    );
    insert(
        &mut params,
        "layers.0.mlp.up_proj",
        6144,
        1536,
        8,
        DType::BFloat16,
    );
    insert(
        &mut params,
        "layers.0.mlp.down_proj",
        1536,
        6144,
        4,
        DType::Float16,
    );
    // lm_head: 8 rows, not a whole tile.
    insert(&mut params, "lm_head", 8, 1536, 8, DType::BFloat16);
    let affine = |bits: i32| PerLayerQuant {
        bits,
        group_size: 64,
        mode: PerLayerMode::Affine,
        input_amax: None,
        layout: Default::default(),
    };
    let per_layer_quant = HashMap::from([
        ("layers.0.mlp.up_proj".to_string(), affine(8)),
        ("lm_head".to_string(), affine(8)),
    ]);
    let mut inner = Gemma4Inner::new(config.clone()).expect("Gemma4Inner::new");
    let mut live = params.clone();
    apply_weights_mut(
        &mut inner,
        &mut live,
        &config,
        4,
        64,
        Some(PerLayerMode::Affine),
        &per_layer_quant,
    )
    .expect("affine checkpoint must load");

    assert_eq!(live.contains_key("layers.0.mlp.gate_proj.weight"), !metal);
    assert!(live.contains_key("layers.0.self_attn.q_proj.weight"));
    assert!(live.contains_key("layers.0.mlp.down_proj.weight"));
    assert!(live.contains_key("lm_head.weight"));

    let [q, k, o] = inner.layers[0].self_attn.proj_modes();
    assert_eq!(
        q.as_deref(),
        Some("affine"),
        "[256, 1536] is under the shape rule"
    );
    assert_eq!(k.as_deref(), Some("affine"));
    assert_eq!(
        o.as_deref(),
        Some("affine"),
        "[1536, 256] is under the shape rule"
    );
    let Gemma4MLPVariant::Quantized {
        gate_proj,
        up_proj,
        down_proj,
    } = &inner.layers[0].mlp
    else {
        panic!("the MLP must be quantized");
    };
    assert_eq!(gate_proj.mode(), tiled("a4g64"));
    assert_eq!(up_proj.mode(), tiled("a8g64"), "8/64 tiles into a8g64");
    assert_eq!(
        down_proj.mode(),
        "affine",
        "f16 companions keep MLX's route"
    );
    match inner.lm_head.as_ref() {
        Some(LinearProj::Quantized(head)) => {
            assert_eq!(head.mode(), "affine", "8 rows are not a whole tile")
        }
        other => panic!("lm_head must be quantized, got {:?}", other.map(|_| ())),
    }

    // The tiled MLP computes what the row-major arrays compute.
    if metal {
        for (ql, name, bits) in [
            (gate_proj, "layers.0.mlp.gate_proj", 4),
            (up_proj, "layers.0.mlp.up_proj", 8),
        ] {
            let row_major = mlx_core::models::quantized_linear::try_build_quantized_linear(
                &params, name, 64, bits,
            )
            .unwrap();
            for m in [1i64, 8, 12, 64] {
                let x: Vec<f32> = (0..(m * 1536) as usize)
                    .map(|i| ((i * 2654435761usize) % 1000) as f32 / 500.0 - 1.0)
                    .collect();
                let x = MxArray::from_float32(&x, &[1, m, 1536])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let ours = ql.forward(&x).unwrap().astype(DType::Float32).unwrap();
                let theirs = row_major
                    .forward(&x)
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap();
                let (ours, theirs) = (ours.to_float32().unwrap(), theirs.to_float32().unwrap());
                let peak = theirs.iter().fold(0f32, |p, v| p.max(v.abs()));
                let worst = ours
                    .iter()
                    .zip(theirs.iter())
                    .fold(0f32, |w, (a, b)| w.max((a - b).abs()));
                assert!(
                    worst <= 3e-2 * peak,
                    "{name} M={m}: tiled forward off MLX's affine route by {worst} (peak {peak})"
                );
            }
        }
    }
}

/// Scales-only MLP group: if the MLP projections ship ONLY their quant
/// sidecars (`.scales`/`.biases`, `.weight` stripped), every builder
/// returns `None`, the tuple match lands in the all-dense arm, and the
/// dense loads find no `.weight` keys. The load MUST fail loud naming
/// the orphaned sidecars rather than leaving the constructor-RANDOM MLP
/// live.
#[test]
fn scales_only_mlp_group_fails_loud_not_random() {
    let json = serde_json::json!({
        "vocab_size": 8,
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "intermediate_size": 16,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "max_position_embeddings": 64,
        "use_block_paged_cache": false,
    });
    let config: Gemma4Config = serde_json::from_value(json).expect("minimal Gemma4Config");
    let bf16_w = |shape: &[i64]| {
        let n: i64 = shape.iter().product();
        MxArray::from_float32(&vec![0.01f32; n as usize], shape)
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("bf16")
    };
    let run = |params: &HashMap<String, MxArray>| {
        // lm_head.weight is required for untied configs; inject a valid bf16
        // dummy so this loader-seam test can reach the MLP path under test.
        let mut p = params.clone();
        p.entry("lm_head.weight".to_string())
            .or_insert_with(|| bf16_w(&[8, 16]));
        let mut inner = Gemma4Inner::new(config.clone()).expect("Gemma4Inner::new");
        apply_weights(&mut inner, &p, &config, 4, 64, None, &HashMap::new())
    };

    // (a) ALL THREE projections scales-only (no `.weight` anywhere) →
    // Err naming every orphaned sidecar.
    let mut params: HashMap<String, MxArray> = HashMap::new();
    for proj in ["gate_proj", "up_proj", "down_proj"] {
        params.insert(format!("layers.0.mlp.{proj}.scales"), bf16_w(&[4, 1]));
    }
    let err = run(&params).expect_err("all-scales-only MLP group must fail loud, not random");
    let msg = format!("{err}");
    assert!(
        msg.contains("layers.0.mlp")
            && msg.contains("gate_proj.scales")
            && msg.contains("up_proj.scales")
            && msg.contains("down_proj.scales"),
        "error must name the MLP and every orphaned sidecar, got: {msg}"
    );

    // (b) ONE projection scales-only, the others dense — the tuple is
    // still (None, None, None), so the orphan scan must catch the single
    // stray sidecar too.
    let mut params: HashMap<String, MxArray> = HashMap::new();
    params.insert("layers.0.mlp.gate_proj.scales".into(), bf16_w(&[4, 1]));
    params.insert("layers.0.mlp.up_proj.weight".into(), bf16_w(&[16, 16]));
    params.insert("layers.0.mlp.down_proj.weight".into(), bf16_w(&[16, 16]));
    let err = run(&params).expect_err("single scales-only projection must fail loud");
    let msg = format!("{err}");
    assert!(
        msg.contains("layers.0.mlp.gate_proj.scales"),
        "error must name the orphaned sidecar, got: {msg}"
    );

    // Control: the all-dense MLP keeps loading.
    let mut params: HashMap<String, MxArray> = HashMap::new();
    params.insert("layers.0.mlp.gate_proj.weight".into(), bf16_w(&[16, 16]));
    params.insert("layers.0.mlp.up_proj.weight".into(), bf16_w(&[16, 16]));
    params.insert("layers.0.mlp.down_proj.weight".into(), bf16_w(&[16, 16]));
    run(&params).expect("all-dense MLP must keep loading");
}

/// Vision embedding projection: the dense fallback of
/// `embed_vision.embedding_projection` must be dtype-guarded. When the
/// `.scales` sidecar is stripped, the quantized branch (keyed on `.scales`
/// presence) is skipped and the packed Uint32 `.weight` would route
/// straight into `set_weight` — the shape can validate while the dtype is
/// garbage. The load MUST fail loud naming the key; a bf16 dense weight
/// keeps loading.
#[test]
fn vision_embedding_projection_stripped_sidecar_fails_loud() {
    let json = serde_json::json!({
        "vocab_size": 8,
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "intermediate_size": 16,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "max_position_embeddings": 64,
        "use_block_paged_cache": false,
        // Tiny vision config so `Gemma4Inner::new` builds `embed_vision`.
        "vision_config": {
            "hidden_size": 16,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "rms_norm_eps": 1e-6,
            "patch_size": 2,
            "position_embedding_size": 4,
            "default_output_length": 4,
            "pooling_kernel_size": 1,
            "use_clipped_linears": false,
            "rope_theta": 100.0,
            "standardize": false,
        },
    });
    let config: Gemma4Config =
        serde_json::from_value(json).expect("minimal Gemma4Config with vision");
    let run = |params: &HashMap<String, MxArray>| {
        let mut inner = Gemma4Inner::new(config.clone()).expect("Gemma4Inner::new");
        apply_vision_weights(&mut inner, params, &config, 8, 64, None, &HashMap::new())
    };

    // (a) Stripped sidecar: a non-float (packed Uint32) `.weight` with NO
    // `.scales`. Its shape matches the dense projection ([text=16,
    // vision=16]) exactly, so the old unguarded `set_weight` would have
    // installed the packed bytes silently — proving the new dtype guard
    // (not an unrelated shape check) is what rejects it.
    let mut params: HashMap<String, MxArray> = HashMap::new();
    let packed = MxArray::from_float32(&[0.0f32; 16 * 16], &[16, 16])
        .expect("from_float32")
        .astype(DType::Uint32)
        .expect("uint32");
    params.insert("embed_vision.embedding_projection.weight".into(), packed);
    let err = run(&params).expect_err("non-float projection weight without .scales must fail loud");
    let msg = format!("{err}");
    assert!(
        msg.contains("embed_vision.embedding_projection.weight") && msg.contains("Uint32"),
        "error must name the key and the non-float dtype, got: {msg}"
    );

    // (b) bf16 control: the dense route keeps loading.
    let mut params: HashMap<String, MxArray> = HashMap::new();
    let dense = MxArray::from_float32(&vec![0.01f32; 16 * 16], &[16, 16])
        .expect("from_float32")
        .astype(DType::BFloat16)
        .expect("bf16");
    params.insert("embed_vision.embedding_projection.weight".into(), dense);
    run(&params).expect("bf16 dense projection must keep loading");
}

/// The vision and audio embedding projections name the tensor when their
/// affine `.biases` companion is missing, instead of handing the `None`
/// straight to `mlx_dequantize`.
///
/// Affine decode is `scale * q + bias`, so a null bias is rejected inside
/// MLX — but that rejection prints to stderr and comes back as a null
/// handle, so the Rust error names only `dequantize_linear`: neither the
/// tensor nor `symmetric_zero_point`, the marker whose absence from
/// config.json is the reachable cause.
///
/// Six gemma4 sites read `.biases` as an `Option` and all are guarded: the
/// two linear builders, these two projections, the PLE embedding and
/// `router.proj`. The last two fail differently — `router.proj` dequantizes
/// eagerly and throws at load, the PLE defers to the first forward.
///
/// Mutation this catches: delete either `ensure_affine_biases_present` call
/// and the load still fails, but with the anonymous handle error — the
/// assertions on the tensor name and the marker fail.
#[test]
fn embedding_projections_name_a_missing_affine_bias() {
    use mlx_core::models::quant_dispatch::SYMMETRIC_ZERO_POINT_KEY;

    let json = serde_json::json!({
        "vocab_size": 8,
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "intermediate_size": 16,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "max_position_embeddings": 64,
        "use_block_paged_cache": false,
        "has_audio": true,
        "audio_samples_per_token": 64,
        "vision_config": {
            "hidden_size": 16,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "rms_norm_eps": 1e-6,
            "patch_size": 2,
            "position_embedding_size": 4,
            "default_output_length": 4,
            "pooling_kernel_size": 1,
            "use_clipped_linears": false,
            "rope_theta": 100.0,
            "standardize": false,
        },
    });
    let config: Gemma4Config =
        serde_json::from_value(json).expect("minimal Gemma4Config with vision + audio");

    // Correctly shaped 4-bit affine groups so nothing but the absent
    // `.biases` can be what rejects them: `load_quantized` checks
    // out_features, and a shape error would pass this test for the wrong
    // reason. Vision projects 16 → 16, audio 64 → 16, at group_size 16.
    let packed = |cols: i64| {
        MxArray::from_float32(&vec![0.0f32; 16 * cols as usize], &[16, cols])
            .expect("from_float32")
            .astype(DType::Uint32)
            .expect("uint32")
    };
    let scales = |cols: i64| {
        MxArray::from_float32(&vec![0.5f32; 16 * cols as usize], &[16, cols])
            .expect("from_float32")
            .astype(DType::Float16)
            .expect("f16")
    };

    let mut params: HashMap<String, MxArray> = HashMap::new();
    params.insert("embed_vision.embedding_projection.weight".into(), packed(2));
    params.insert("embed_vision.embedding_projection.scales".into(), scales(1));
    params.insert("embed_audio.embedding_projection.weight".into(), packed(8));
    params.insert("embed_audio.embedding_projection.scales".into(), scales(4));

    let mut inner = Gemma4Inner::new(config.clone()).expect("Gemma4Inner::new");
    let err = format!(
        "{}",
        apply_embed_vision_projection(
            &mut inner,
            &params,
            &HashMap::new(),
            default_per_layer_quant(4, 16, PerLayerMode::Affine),
        )
        .expect_err("an affine vision projection with no .biases must fail loud")
    );
    assert!(err.contains("embed_vision.embedding_projection"), "{err}");
    assert!(err.contains(SYMMETRIC_ZERO_POINT_KEY), "{err}");

    let err = format!(
        "{}",
        apply_audio_weights(&mut inner, &params, 4, 16, None, &HashMap::new())
            .expect_err("an affine audio projection with no .biases must fail loud")
    );
    assert!(err.contains("embed_audio.embedding_projection"), "{err}");
    assert!(err.contains(SYMMETRIC_ZERO_POINT_KEY), "{err}");

    // Control: with the companion present both projections load, so the
    // guard is scoped to the missing-bias case and not rejecting every
    // quantized projection.
    params.insert("embed_vision.embedding_projection.biases".into(), scales(1));
    params.insert("embed_audio.embedding_projection.biases".into(), scales(4));
    let mut inner = Gemma4Inner::new(config).expect("Gemma4Inner::new");
    apply_embed_vision_projection(
        &mut inner,
        &params,
        &HashMap::new(),
        default_per_layer_quant(4, 16, PerLayerMode::Affine),
    )
    .expect("a complete affine vision group must load");
    apply_audio_weights(&mut inner, &params, 4, 16, None, &HashMap::new())
        .expect("a complete affine audio group must load");
}

/// Validator side: `validate_required_weights`' `has()` does not treat a
/// lone `.scales` as satisfying a required `.weight`. Every quant format
/// stores its payload under the `.weight` key (packed Uint32 / fp8 /
/// int8) with `.scales` as a SIDECAR, so a well-formed quantized
/// checkpoint still passes the strict check, while a scales-only
/// (stripped `.weight`) group is reported missing instead of loading as
/// constructor-random weights downstream.
#[test]
fn validate_required_weights_rejects_scales_only_groups() {
    let json = serde_json::json!({
        "vocab_size": 8,
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "intermediate_size": 16,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "max_position_embeddings": 64,
    });
    let config: Gemma4Config = serde_json::from_value(json).expect("minimal Gemma4Config");
    // The validator only checks key presence, so a 1-element dummy works.
    let dummy = || MxArray::from_float32(&[0.0], &[1]).expect("dummy");

    let full = || -> HashMap<String, MxArray> {
        let mut p: HashMap<String, MxArray> = HashMap::new();
        for key in [
            "embed_tokens.weight",
            "norm.weight",
            "lm_head.weight",
            "layers.0.self_attn.q_proj.weight",
            "layers.0.self_attn.k_proj.weight",
            "layers.0.self_attn.v_proj.weight",
            "layers.0.self_attn.o_proj.weight",
            "layers.0.self_attn.q_norm.weight",
            "layers.0.self_attn.k_norm.weight",
            "layers.0.layer_scalar",
            "layers.0.mlp.gate_proj.weight",
            "layers.0.mlp.up_proj.weight",
            "layers.0.mlp.down_proj.weight",
            "layers.0.input_layernorm.weight",
            "layers.0.post_attention_layernorm.weight",
            "layers.0.pre_feedforward_layernorm.weight",
            "layers.0.post_feedforward_layernorm.weight",
        ] {
            p.insert(key.to_string(), dummy());
        }
        p
    };

    // Control 1: the complete dense key set validates.
    validate_required_weights(&full(), &config, false).expect("complete dense set must validate");

    // Control 2: a legitimate QUANTIZED group carries BOTH `.weight`
    // (packed) and `.scales` — the strict check must still pass.
    let mut p = full();
    p.insert("layers.0.mlp.gate_proj.scales".into(), dummy());
    validate_required_weights(&p, &config, false)
        .expect("quantized group (weight + scales sidecar) must validate");

    // Scales-only: stripping `.weight` while keeping `.scales` must be
    // reported as the missing `.weight` (the old `has()` accepted it).
    let mut p = full();
    p.remove("layers.0.mlp.gate_proj.weight");
    p.insert("layers.0.mlp.gate_proj.scales".into(), dummy());
    let err = validate_required_weights(&p, &config, false)
        .expect_err("a lone .scales must no longer satisfy a required .weight");
    assert!(
        format!("{err}").contains("layers.0.mlp.gate_proj.weight"),
        "error must name the missing .weight, got: {err}"
    );
}

/// Gemma 4 E2B checkpoints store K/V projections only on the physical
/// (non-shared) prefix of the decoder. Trailing KV-shared layers retain
/// their own Q/O projections but reuse K/V from an earlier same-kind
/// anchor, so their absent k_proj/v_proj weights are valid.
#[test]
fn validate_required_weights_accepts_kv_shared_projection_omissions() {
    let config: Gemma4Config = serde_json::from_value(serde_json::json!({
        "vocab_size": 8,
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "intermediate_size": 16,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true,
        "max_position_embeddings": 64,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "num_kv_shared_layers": 1,
        "attention_k_eq_v": false
    }))
    .expect("minimal KV-shared Gemma4Config");
    assert_eq!(config.first_kv_shared_layer(), 1);

    let dummy = || MxArray::from_float32(&[0.0], &[1]).expect("dummy");
    let full = || -> HashMap<String, MxArray> {
        let mut params = HashMap::new();
        for key in ["embed_tokens.weight", "norm.weight"] {
            params.insert(key.to_string(), dummy());
        }
        for layer in 0..2 {
            for suffix in [
                "self_attn.q_proj.weight",
                "self_attn.o_proj.weight",
                "self_attn.q_norm.weight",
                "layer_scalar",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
            ] {
                params.insert(format!("layers.{layer}.{suffix}"), dummy());
            }
        }
        for suffix in [
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.k_norm.weight",
        ] {
            params.insert(format!("layers.0.{suffix}"), dummy());
        }
        params
    };

    let params = full();
    assert!(!params.contains_key("layers.1.self_attn.k_proj.weight"));
    assert!(!params.contains_key("layers.1.self_attn.v_proj.weight"));
    validate_required_weights(&params, &config, false)
        .expect("a KV-shared layer may omit its own K/V projections");

    for missing in [
        "layers.0.self_attn.k_proj.weight",
        "layers.0.self_attn.v_proj.weight",
        "layers.1.self_attn.q_proj.weight",
    ] {
        let mut params = full();
        params.remove(missing);
        let err = validate_required_weights(&params, &config, false)
            .expect_err("owned K/V and every layer's Q projection remain mandatory");
        assert!(
            format!("{err}").contains(missing),
            "error must name {missing}, got: {err}"
        );
    }
}

#[test]
fn validate_required_weights_fails_closed_for_ple() {
    let make_config = |ple: bool| -> Gemma4Config {
        serde_json::from_value(serde_json::json!({
            "vocab_size": 8,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "intermediate_size": 16,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true,
            "max_position_embeddings": 64,
            "per_layer_input_embeds": ple,
            "hidden_size_per_layer_input": if ple { Some(8) } else { None },
            "vocab_size_per_layer_input": if ple { Some(8) } else { None }
        }))
        .expect("minimal Gemma4Config")
    };
    let dummy = || MxArray::from_float32(&[0.0], &[1]).expect("dummy");
    let full = || -> HashMap<String, MxArray> {
        let mut params = HashMap::new();
        for key in [
            "embed_tokens.weight",
            "norm.weight",
            "embed_tokens_per_layer.weight",
            "per_layer_model_projection.weight",
            "per_layer_projection_norm.weight",
            "layers.0.self_attn.q_proj.weight",
            "layers.0.self_attn.k_proj.weight",
            "layers.0.self_attn.v_proj.weight",
            "layers.0.self_attn.o_proj.weight",
            "layers.0.self_attn.q_norm.weight",
            "layers.0.self_attn.k_norm.weight",
            "layers.0.layer_scalar",
            "layers.0.mlp.gate_proj.weight",
            "layers.0.mlp.up_proj.weight",
            "layers.0.mlp.down_proj.weight",
            "layers.0.input_layernorm.weight",
            "layers.0.post_attention_layernorm.weight",
            "layers.0.pre_feedforward_layernorm.weight",
            "layers.0.post_feedforward_layernorm.weight",
            "layers.0.per_layer_input_gate.weight",
            "layers.0.per_layer_projection.weight",
            "layers.0.post_per_layer_input_norm.weight",
        ] {
            params.insert(key.to_string(), dummy());
        }
        params
    };

    let ple_config = make_config(true);
    validate_required_weights(&full(), &ple_config, false)
        .expect("complete PLE checkpoint must validate");
    for missing in [
        "embed_tokens_per_layer.weight",
        "per_layer_model_projection.weight",
        "per_layer_projection_norm.weight",
        "layers.0.per_layer_input_gate.weight",
        "layers.0.per_layer_projection.weight",
        "layers.0.post_per_layer_input_norm.weight",
    ] {
        let mut params = full();
        params.remove(missing);
        let err = validate_required_weights(&params, &ple_config, false)
            .expect_err("every enabled PLE component must be required");
        assert!(
            format!("{err}").contains(missing),
            "error must name {missing}, got: {err}"
        );
    }

    let mut non_ple = full();
    non_ple.retain(|key, _| !key.contains("per_layer"));
    validate_required_weights(&non_ple, &make_config(false), false)
        .expect("non-PLE checkpoints must not require PLE weights");
}

/// An untied Gemma4 checkpoint that carries `lm_head.scales` (and
/// `.biases`) but NO `lm_head.weight` must be rejected by both
/// `validate_required_weights` and `apply_weights`; a tied checkpoint
/// (tie_word_embeddings=true) has no lm_head.weight by design and must
/// still pass validation.
#[test]
fn validate_rejects_untied_lm_head_missing_weight() {
    // Compact config for validate_required_weights (no Gemma4Inner::new).
    let make_validate_config = |tied: bool| -> Gemma4Config {
        serde_json::from_value(serde_json::json!({
            "vocab_size": 8,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "intermediate_size": 16,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": tied,
            "max_position_embeddings": 64,
        }))
        .expect("minimal Gemma4Config")
    };
    // Valid config for apply_weights (head_dim must be accepted by KV pool).
    let apply_config_untied: Gemma4Config = serde_json::from_value(serde_json::json!({
        "vocab_size": 8,
        "hidden_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "intermediate_size": 64,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "max_position_embeddings": 64,
        "use_block_paged_cache": false,
    }))
    .expect("apply Gemma4Config (untied)");

    let dummy = || MxArray::from_float32(&[0.0], &[1]).expect("dummy");

    // Build a param map with all required layer weights but no lm_head.weight.
    let base_params = || -> HashMap<String, MxArray> {
        let mut p: HashMap<String, MxArray> = HashMap::new();
        for key in [
            "embed_tokens.weight",
            "norm.weight",
            "layers.0.self_attn.q_proj.weight",
            "layers.0.self_attn.k_proj.weight",
            "layers.0.self_attn.v_proj.weight",
            "layers.0.self_attn.o_proj.weight",
            "layers.0.self_attn.q_norm.weight",
            "layers.0.self_attn.k_norm.weight",
            "layers.0.layer_scalar",
            "layers.0.mlp.gate_proj.weight",
            "layers.0.mlp.up_proj.weight",
            "layers.0.mlp.down_proj.weight",
            "layers.0.input_layernorm.weight",
            "layers.0.post_attention_layernorm.weight",
            "layers.0.pre_feedforward_layernorm.weight",
            "layers.0.post_feedforward_layernorm.weight",
        ] {
            p.insert(key.to_string(), dummy());
        }
        p
    };

    // Untied + scales-only lm_head (no .weight) → validate must reject.
    {
        let config = make_validate_config(false);
        let mut p = base_params();
        p.insert("lm_head.scales".into(), dummy());
        p.insert("lm_head.biases".into(), dummy());
        let err = validate_required_weights(&p, &config, false)
            .expect_err("untied lm_head with only .scales must fail validation");
        assert!(
            format!("{err}").contains("lm_head.weight"),
            "error must name lm_head.weight, got: {err}"
        );
    }

    // Untied + scales-only lm_head → apply_weights defensive else must also reject.
    // apply_weights loads embed_tokens before lm_head, so embed_tokens.weight
    // must be correctly shaped (vocab=8, hidden=64) to reach the lm_head block.
    {
        let bf16 = |shape: &[i64]| {
            let n: i64 = shape.iter().product();
            MxArray::from_float32(&vec![0.01f32; n as usize], shape)
                .expect("from_float32")
                .astype(DType::BFloat16)
                .expect("bf16")
        };
        let mut p: HashMap<String, MxArray> = HashMap::new();
        p.insert("embed_tokens.weight".into(), bf16(&[8, 64]));
        p.insert("lm_head.scales".into(), dummy());
        let mut inner = Gemma4Inner::new(apply_config_untied.clone()).expect("Gemma4Inner::new");
        let err = apply_weights(
            &mut inner,
            &p,
            &apply_config_untied,
            4,
            64,
            None,
            &HashMap::new(),
        )
        .expect_err("apply_weights must fail closed on untied lm_head with no .weight");
        assert!(
            format!("{err}").contains("lm_head"),
            "error must mention lm_head, got: {err}"
        );
    }

    // Tied path: no lm_head.weight is expected and must still validate.
    {
        let config = make_validate_config(true);
        let p = base_params();
        validate_required_weights(&p, &config, false)
            .expect("tied model without lm_head.weight must still validate");
    }
}

/// MoE expert dense fallback: `try_build_qsl` returns
/// `Ok(None)` when `.scales` is absent, so a stripped expert quant group
/// reaches the dense fallback — including the BARE HF fused key form
/// (`layers.N.experts.gate_up_proj`, no `.weight` suffix), which is
/// invisible to `ensure_int8_storage_resolves_sym8` (it probes only
/// `{base}.weight`). Both key forms — and the router-proj dense fallback —
/// must fail loud on non-float storage instead of installing it into the
/// dense expert/router matmul routes.
#[test]
fn moe_expert_dense_fallback_rejects_non_float() {
    let json = serde_json::json!({
        "vocab_size": 8,
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "intermediate_size": 16,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "max_position_embeddings": 64,
        "use_block_paged_cache": false,
        "enable_moe_block": true,
        "num_experts": 2,
        "top_k_experts": 1,
        "moe_intermediate_size": 4,
    });
    let config: Gemma4Config = serde_json::from_value(json).expect("MoE Gemma4Config");
    let int8 = |shape: &[i64]| {
        let n: i64 = shape.iter().product();
        MxArray::from_float32(&vec![1.0f32; n as usize], shape)
            .expect("from_float32")
            .astype(DType::Int8)
            .expect("astype int8")
    };
    let bf16_w = |shape: &[i64]| {
        let n: i64 = shape.iter().product();
        MxArray::from_float32(&vec![0.01f32; n as usize], shape)
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("bf16")
    };
    let run = |params: &HashMap<String, MxArray>| {
        // lm_head.weight is required for untied configs; inject a valid bf16
        // dummy so this loader-seam test can reach the MoE path under test.
        let mut p = params.clone();
        p.entry("lm_head.weight".to_string())
            .or_insert_with(|| bf16_w(&[8, 16]));
        let mut inner = Gemma4Inner::new(config.clone()).expect("Gemma4Inner::new");
        apply_weights(&mut inner, &p, &config, 4, 64, None, &HashMap::new())
    };
    // Either guard is a valid fail-loud outcome: the `.weight`-suffixed
    // form trips `ensure_int8_storage_resolves_sym8` first ("is int8
    // (sym8 storage) but ... resolves to Affine"), while the BARE key
    // forms are invisible to it and must be stopped by the install-time
    // `ensure_dense_weight_floating` ("non-float dtype Int8").
    let assert_int8_rejected = |params: &HashMap<String, MxArray>, key: &str| {
        let err = match run(params) {
            Err(e) => e,
            Ok(_) => panic!("int8 '{key}' on a dense route must fail loud"),
        };
        let msg = format!("{err}");
        assert!(
            msg.to_lowercase().contains("int8") && msg.contains(key),
            "error must name the key and the non-float dtype, got: {msg}"
        );
    };

    // (a) BARE HF fused expert key (no `.weight` suffix), int8 storage.
    let key = "layers.0.experts.gate_up_proj";
    let mut params: HashMap<String, MxArray> = HashMap::new();
    params.insert(key.into(), int8(&[2, 8, 16]));
    assert_int8_rejected(&params, key);

    // (b) mlx-lm fused `.weight` key form, int8 storage (stripped scales).
    let key = "layers.0.experts.gate_up_proj.weight";
    let mut params: HashMap<String, MxArray> = HashMap::new();
    params.insert(key.into(), int8(&[2, 8, 16]));
    assert_int8_rejected(&params, key);

    // (c) bare down_proj form, int8 storage.
    let key = "layers.0.experts.down_proj";
    let mut params: HashMap<String, MxArray> = HashMap::new();
    params.insert(key.into(), int8(&[2, 16, 4]));
    assert_int8_rejected(&params, key);

    // (d) router-proj dense fallback, int8 storage (same hole class).
    let key = "layers.0.router.proj.weight";
    let mut params: HashMap<String, MxArray> = HashMap::new();
    params.insert(key.into(), int8(&[2, 16]));
    assert_int8_rejected(&params, key);

    // Control: dense bf16 fused experts + router keep loading.
    let mut params: HashMap<String, MxArray> = HashMap::new();
    params.insert(
        "layers.0.experts.gate_up_proj.weight".into(),
        bf16_w(&[2, 8, 16]),
    );
    params.insert(
        "layers.0.experts.down_proj.weight".into(),
        bf16_w(&[2, 16, 4]),
    );
    params.insert("layers.0.router.proj.weight".into(), bf16_w(&[2, 16]));
    run(&params).expect("dense bf16 MoE weights must keep loading");
}

/// Plain E4M3 linears keep both their serialized Uint8 checkpoint tensors
/// and a reconstructed BF16 weight for the correctness fallback. The
/// loader must report the latter as an additional model-owned resident
/// allocation so cache-limit registration cannot over-grant the freelist.
#[test]
fn apply_weights_reports_plain_fp8_reconstruction_bytes() {
    let config: Gemma4Config = serde_json::from_value(serde_json::json!({
        "vocab_size": 8,
        "hidden_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "intermediate_size": 64,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true,
        "max_position_embeddings": 64,
        "use_block_paged_cache": false,
    }))
    .expect("minimal Gemma4Config");
    let source = MxArray::from_float32(&vec![0.25f32; 64 * 64], &[64, 64])
        .expect("from_float32")
        .astype(DType::BFloat16)
        .expect("bf16");
    let expected_reconstruction_bytes = source.nbytes() as u64;
    let (weight, scales) = mlx_core::quant::fp8_weight::quantize_per_output_channel(
        &source,
        "layers.0.self_attn.q_proj",
    )
    .expect("plain FP8 fixture");
    let params = HashMap::from([
        ("layers.0.self_attn.q_proj.weight".to_string(), weight),
        ("layers.0.self_attn.q_proj.scales".to_string(), scales),
    ]);
    let per_layer_quant = HashMap::from([(
        "layers.0.self_attn.q_proj".to_string(),
        PerLayerQuant {
            bits: mlx_core::quant::fp8_weight::FP8_E4M3_BITS,
            group_size: mlx_core::quant::fp8_weight::FP8_E4M3_GROUP_SIZE,
            mode: PerLayerMode::Fp8E4m3,
            input_amax: None,
            layout: Default::default(),
        },
    )]);

    let mut inner = Gemma4Inner::new(config.clone()).expect("Gemma4Inner::new");
    let reported = apply_weights(&mut inner, &params, &config, 4, 64, None, &per_layer_quant)
        .expect("plain FP8 attention must load");
    assert_eq!(
        reported.nbytes(),
        expected_reconstruction_bytes,
        "apply_weights must report the model-owned BF16 reconstruction"
    );

    let dense_params = HashMap::from([("layers.0.self_attn.q_proj.weight".to_string(), source)]);
    let mut dense_inner = Gemma4Inner::new(config.clone()).expect("Gemma4Inner::new");
    assert_eq!(
        apply_weights(
            &mut dense_inner,
            &dense_params,
            &config,
            4,
            64,
            None,
            &HashMap::new(),
        )
        .expect("dense attention must load")
        .nbytes(),
        0,
        "checkpoint-backed dense weights must not be counted as extra allocations"
    );
}

/// A quantized `lm_head` (2-bit affine, untied) must be installed as
/// `LinearProj::Quantized`; the dense fallback (no `.scales`) must produce
/// `LinearProj::Standard`; the tied path (`tie_word_embeddings=true`) must
/// leave `lm_head` as `None` (regression).
#[test]
fn lm_head_quantized_and_dense_install() {
    use mlx_core::models::quantized_linear::LinearProj;

    let base_json = |tied: bool| {
        serde_json::json!({
            "vocab_size": 8,
            "hidden_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "intermediate_size": 64,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": tied,
            "max_position_embeddings": 64,
            "use_block_paged_cache": false,
        })
    };

    // Helpers for building a 2-bit affine quantized lm_head fixture:
    //   weight: Uint32 [vocab=8, hidden*bits/32 = 64*2/32 = 4]
    //   scales: BFloat16 [vocab=8, hidden/group_size = 64/64 = 1]
    //   biases: BFloat16 [vocab=8, 1]
    let u32_w = || {
        MxArray::from_float32(&[0.0f32; 8 * 4], &[8, 4])
            .expect("from_float32")
            .astype(DType::Uint32)
            .expect("uint32")
    };
    let bf16_sidecar = |shape: &[i64]| {
        let n: i64 = shape.iter().product();
        MxArray::from_float32(&vec![1.0f32; n as usize], shape)
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("bf16")
    };

    // Per-layer override: 2-bit affine for lm_head.
    let mut plq_map: HashMap<String, PerLayerQuant> = HashMap::new();
    plq_map.insert(
        "lm_head".to_string(),
        PerLayerQuant {
            bits: 2,
            group_size: 64,
            mode: PerLayerMode::Affine,
            input_amax: None,
            layout: Default::default(),
        },
    );

    // (a) Quantized path: lm_head.weight (Uint32) + .scales + .biases
    //     with the per-layer affine override → must install Quantized.
    {
        let config: Gemma4Config =
            serde_json::from_value(base_json(false)).expect("Gemma4Config (untied)");
        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert("lm_head.weight".into(), u32_w());
        params.insert("lm_head.scales".into(), bf16_sidecar(&[8, 1]));
        params.insert("lm_head.biases".into(), bf16_sidecar(&[8, 1]));
        let mut inner = Gemma4Inner::new(config.clone()).expect("Gemma4Inner::new");
        apply_weights(&mut inner, &params, &config, 4, 64, None, &plq_map)
            .expect("quantized lm_head must load");
        assert!(
            matches!(inner.lm_head, Some(LinearProj::Quantized(_))),
            "quantized lm_head must install as LinearProj::Quantized"
        );
    }

    // (b) Dense fallback: lm_head.weight (BFloat16), no .scales, empty
    //     per-layer map → must install Standard.
    {
        let config: Gemma4Config =
            serde_json::from_value(base_json(false)).expect("Gemma4Config (untied)");
        let bf16_dense = {
            let n = 8i64 * 64;
            MxArray::from_float32(&vec![0.01f32; n as usize], &[8, 64])
                .expect("from_float32")
                .astype(DType::BFloat16)
                .expect("bf16")
        };
        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert("lm_head.weight".into(), bf16_dense);
        let mut inner = Gemma4Inner::new(config.clone()).expect("Gemma4Inner::new");
        apply_weights(&mut inner, &params, &config, 4, 64, None, &HashMap::new())
            .expect("dense lm_head must load");
        assert!(
            matches!(inner.lm_head, Some(LinearProj::Standard(_))),
            "dense lm_head must install as LinearProj::Standard"
        );
    }

    // (c) Tied-embedding regression: tie_word_embeddings=true → lm_head
    //     must remain None regardless of params.
    {
        let config: Gemma4Config =
            serde_json::from_value(base_json(true)).expect("Gemma4Config (tied)");
        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert("lm_head.weight".into(), u32_w());
        params.insert("lm_head.scales".into(), bf16_sidecar(&[8, 1]));
        let mut inner = Gemma4Inner::new(config.clone()).expect("Gemma4Inner::new");
        apply_weights(&mut inner, &params, &config, 4, 64, None, &plq_map)
            .expect("tied lm_head must load without error");
        assert!(
            inner.lm_head.is_none(),
            "tied lm_head must remain None when tie_word_embeddings=true"
        );
    }
}

#[test]
fn ple_projections_install_quantized_and_dense_weights() {
    use mlx_core::models::quantized_linear::LinearProj;

    let config: Gemma4Config = serde_json::from_value(serde_json::json!({
        "vocab_size": 8,
        "hidden_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "intermediate_size": 64,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true,
        "max_position_embeddings": 64,
        "use_block_paged_cache": false,
        "per_layer_input_embeds": true,
        "hidden_size_per_layer_input": 32,
        "vocab_size_per_layer_input": 8
    }))
    .expect("minimal PLE Gemma4Config");

    let packed = |rows: i64, cols: i64| {
        MxArray::from_float32(&vec![0.0f32; (rows * cols) as usize], &[rows, cols])
            .expect("from_float32")
            .astype(DType::Uint32)
            .expect("uint32")
    };
    let bf16 = |rows: i64, cols: i64, value: f32| {
        MxArray::from_float32(&vec![value; (rows * cols) as usize], &[rows, cols])
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("bf16")
    };
    let groups = [
        ("per_layer_model_projection", 32, 8, 2),
        ("layers.0.per_layer_input_gate", 32, 8, 2),
        ("layers.0.per_layer_projection", 64, 4, 1),
    ];

    let mut quantized = HashMap::new();
    for (prefix, rows, packed_cols, sidecar_cols) in groups {
        quantized.insert(format!("{prefix}.weight"), packed(rows, packed_cols));
        quantized.insert(format!("{prefix}.scales"), bf16(rows, sidecar_cols, 0.5));
        quantized.insert(format!("{prefix}.biases"), bf16(rows, sidecar_cols, 0.0));
    }

    let mut inner = Gemma4Inner::new(config.clone()).expect("Gemma4Inner::new");
    apply_weights(
        &mut inner,
        &quantized,
        &config,
        4,
        32,
        Some(PerLayerMode::Affine),
        &HashMap::new(),
    )
    .expect("all quantized PLE projections must load");
    assert!(matches!(
        inner.ple.as_ref().expect("PLE").per_layer_model_projection,
        LinearProj::Quantized(_)
    ));
    assert_eq!(
        inner.layers[0].ple_projections_are_quantized(),
        (true, true)
    );
    let input = bf16(1, 64, 1.0);
    let output = inner
        .ple
        .as_ref()
        .expect("PLE")
        .per_layer_model_projection
        .forward(&input)
        .expect("quantized model-level PLE projection forward");
    assert_eq!(output.shape().expect("shape").as_ref(), &[1, 32]);

    let dense = HashMap::from([
        (
            "per_layer_model_projection.weight".to_string(),
            bf16(32, 64, 0.01),
        ),
        (
            "layers.0.per_layer_input_gate.weight".to_string(),
            bf16(32, 64, 0.01),
        ),
        (
            "layers.0.per_layer_projection.weight".to_string(),
            bf16(64, 32, 0.01),
        ),
    ]);
    let mut inner = Gemma4Inner::new(config.clone()).expect("Gemma4Inner::new");
    apply_weights(
        &mut inner,
        &dense,
        &config,
        4,
        32,
        Some(PerLayerMode::Affine),
        &HashMap::new(),
    )
    .expect("dense PLE projections must remain supported");
    assert!(matches!(
        inner.ple.as_ref().expect("PLE").per_layer_model_projection,
        LinearProj::Standard(_)
    ));
    assert_eq!(
        inner.layers[0].ple_projections_are_quantized(),
        (false, false)
    );
}

#[test]
fn ple_quantized_projection_sidecars_fail_closed() {
    use mlx_core::models::quant_dispatch::SYMMETRIC_ZERO_POINT_KEY;

    let config: Gemma4Config = serde_json::from_value(serde_json::json!({
        "vocab_size": 8,
        "hidden_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "intermediate_size": 64,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true,
        "max_position_embeddings": 64,
        "use_block_paged_cache": false,
        "per_layer_input_embeds": true,
        "hidden_size_per_layer_input": 32,
        "vocab_size_per_layer_input": 8
    }))
    .expect("minimal PLE Gemma4Config");
    let packed = |rows: i64, cols: i64| {
        MxArray::from_float32(&vec![0.0f32; (rows * cols) as usize], &[rows, cols])
            .expect("from_float32")
            .astype(DType::Uint32)
            .expect("uint32")
    };
    let sidecar = |rows: i64, cols: i64| {
        MxArray::from_float32(&vec![0.5f32; (rows * cols) as usize], &[rows, cols])
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("bf16")
    };

    for (prefix, rows, packed_cols, sidecar_cols) in [
        ("per_layer_model_projection", 32, 8, 2),
        ("layers.0.per_layer_input_gate", 32, 8, 2),
        ("layers.0.per_layer_projection", 64, 4, 1),
    ] {
        let truncated = HashMap::from([
            (format!("{prefix}.weight"), packed(rows, packed_cols)),
            (format!("{prefix}.biases"), sidecar(rows, sidecar_cols)),
        ]);
        let mut inner = Gemma4Inner::new(config.clone()).expect("Gemma4Inner::new");
        let err = apply_weights(
            &mut inner,
            &truncated,
            &config,
            4,
            32,
            Some(PerLayerMode::Affine),
            &HashMap::new(),
        )
        .expect_err("packed PLE weight without scales must fail loud");
        let message = format!("{err}");
        assert!(message.contains(prefix), "got: {message}");
        assert!(message.contains("non-float dtype"), "got: {message}");

        let missing_bias = HashMap::from([
            (format!("{prefix}.weight"), packed(rows, packed_cols)),
            (format!("{prefix}.scales"), sidecar(rows, sidecar_cols)),
        ]);
        let mut inner = Gemma4Inner::new(config.clone()).expect("Gemma4Inner::new");
        let err = apply_weights(
            &mut inner,
            &missing_bias,
            &config,
            4,
            32,
            Some(PerLayerMode::Affine),
            &HashMap::new(),
        )
        .expect_err("affine PLE weight without biases must fail loud");
        let message = format!("{err}");
        assert!(message.contains(prefix), "got: {message}");
        assert!(message.contains(SYMMETRIC_ZERO_POINT_KEY), "got: {message}");
    }
}

#[test]
fn merge_split_experts_uses_bare_experts_prefix() {
    let mut per_layer_quant: HashMap<String, PerLayerQuant> = HashMap::new();
    let mxfp8 = PerLayerQuant {
        bits: 8,
        group_size: 32,
        mode: PerLayerMode::Mxfp8,
        input_amax: None,
        layout: Default::default(),
    };
    per_layer_quant.insert("layers.0.experts.switch_glu.gate_proj".to_string(), mxfp8);
    per_layer_quant.insert("layers.0.experts.switch_glu.up_proj".to_string(), mxfp8);
    per_layer_quant.insert("layers.0.experts.switch_glu.down_proj".to_string(), mxfp8);

    merge_split_experts_into_fused(&mut per_layer_quant, 1);

    assert_eq!(
        per_layer_quant.get("layers.0.experts.gate_up_proj"),
        Some(&mxfp8),
    );
    assert_eq!(
        per_layer_quant.get("layers.0.experts.down_proj"),
        Some(&mxfp8),
    );
    assert!(!per_layer_quant.contains_key("layers.0.mlp.experts.gate_up_proj"));
    assert!(!per_layer_quant.contains_key("layers.0.mlp.experts.down_proj"));
}

/// The standard Gemma4 SigLIP path must fail closed over exactly the keys
/// consumed by `apply_vision_weights`. The configured vision depth is
/// independent of the text depth, clip scalars exist only when
/// `use_clipped_linears=true`, and standardization buffers exist only when
/// `standardize=true`.
#[test]
fn validate_required_weights_standard_siglip_fails_closed() {
    let make_config = |use_clipped_linears: bool, standardize: bool| -> Gemma4Config {
        serde_json::from_value(serde_json::json!({
            "vocab_size": 8,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "intermediate_size": 16,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false,
            "max_position_embeddings": 64,
            "vision_config": {
                "hidden_size": 16,
                "intermediate_size": 16,
                // Deliberately differs from the one-layer text model so the
                // validator is pinned to the vision config's depth.
                "num_hidden_layers": 2,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "rms_norm_eps": 1e-6,
                "patch_size": 2,
                "position_embedding_size": 4,
                "default_output_length": 4,
                "pooling_kernel_size": 1,
                "use_clipped_linears": use_clipped_linears,
                "rope_theta": 100.0,
                "standardize": standardize
            }
        }))
        .expect("standard SigLIP Gemma4Config")
    };

    let standard_vision_keys = |config: &Gemma4Config| -> Vec<String> {
        let vc = config.vision_config.as_ref().expect("vision config");
        let mut keys = vec![
            "vision_tower.patch_embedder.input_proj.weight".to_string(),
            "vision_tower.patch_embedder.position_embedding_table".to_string(),
            "embed_vision.embedding_projection.weight".to_string(),
        ];
        for i in 0..vc.num_hidden_layers as usize {
            let prefix = format!("vision_tower.encoder.layers.{i}");
            for projection in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ] {
                let projection = format!("{prefix}.{projection}");
                keys.push(format!("{projection}.weight"));
                if vc.use_clipped_linears {
                    for bound in ["input_min", "input_max", "output_min", "output_max"] {
                        keys.push(format!("{projection}.{bound}"));
                    }
                }
            }
            for norm in [
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
            ] {
                keys.push(format!("{prefix}.{norm}"));
            }
        }
        if vc.standardize {
            keys.push("vision_tower.std_bias".to_string());
            keys.push("vision_tower.std_scale".to_string());
        }
        keys
    };

    let dummy = || MxArray::from_float32(&[0.0], &[1]).expect("dummy");
    let full = |config: &Gemma4Config| -> HashMap<String, MxArray> {
        let mut params = HashMap::new();
        for key in [
            "embed_tokens.weight",
            "norm.weight",
            "lm_head.weight",
            "layers.0.self_attn.q_proj.weight",
            "layers.0.self_attn.k_proj.weight",
            "layers.0.self_attn.v_proj.weight",
            "layers.0.self_attn.o_proj.weight",
            "layers.0.self_attn.q_norm.weight",
            "layers.0.self_attn.k_norm.weight",
            "layers.0.layer_scalar",
            "layers.0.mlp.gate_proj.weight",
            "layers.0.mlp.up_proj.weight",
            "layers.0.mlp.down_proj.weight",
            "layers.0.input_layernorm.weight",
            "layers.0.post_attention_layernorm.weight",
            "layers.0.pre_feedforward_layernorm.weight",
            "layers.0.post_feedforward_layernorm.weight",
        ] {
            params.insert(key.to_string(), dummy());
        }
        for key in standard_vision_keys(config) {
            params.insert(key, dummy());
        }
        params
    };

    // Unclipped, non-standardized checkpoints require only learned tower
    // tensors. Every one, including the second vision layer, is mandatory.
    let base = make_config(false, false);
    validate_required_weights(&full(&base), &base, false)
        .expect("complete standard SigLIP key set must validate");
    for missing in standard_vision_keys(&base) {
        let mut params = full(&base);
        params.remove(&missing);
        let err = validate_required_weights(&params, &base, false).unwrap_err();
        assert!(
            format!("{err}").contains(&missing),
            "missing standard vision key '{missing}' must fail closed and name the key, got: {err}"
        );
    }

    // Dense projection: `.weight` alone is valid. Supported affine-packed
    // projection: `.weight + .scales` is valid and `.biases` is optional.
    let mut quantized_projection = full(&base);
    quantized_projection.insert(
        "embed_vision.embedding_projection.scales".to_string(),
        dummy(),
    );
    validate_required_weights(&quantized_projection, &base, false)
        .expect("quantized vision projection may omit affine biases");
    quantized_projection.insert(
        "embed_vision.embedding_projection.biases".to_string(),
        dummy(),
    );
    validate_required_weights(&quantized_projection, &base, false)
        .expect("quantized vision projection with affine biases must validate");
    quantized_projection.remove("embed_vision.embedding_projection.weight");
    let err = validate_required_weights(&quantized_projection, &base, false)
        .expect_err("projection sidecars without payload weight must fail closed");
    assert!(
        format!("{err}").contains("embed_vision.embedding_projection.weight"),
        "projection error must name its missing payload weight, got: {err}"
    );

    // Clipping and standardization are config-gated, but complete and
    // mandatory when enabled. Removing any conditional tensor must fail.
    let conditioned = make_config(true, true);
    validate_required_weights(&full(&conditioned), &conditioned, false)
        .expect("complete clipped+standardized SigLIP key set must validate");
    let conditional_keys: Vec<String> = standard_vision_keys(&conditioned)
        .into_iter()
        .filter(|key| {
            key.ends_with("input_min")
                || key.ends_with("input_max")
                || key.ends_with("output_min")
                || key.ends_with("output_max")
                || key == "vision_tower.std_bias"
                || key == "vision_tower.std_scale"
        })
        .collect();
    for missing in conditional_keys {
        let mut params = full(&conditioned);
        params.remove(&missing);
        let err = validate_required_weights(&params, &conditioned, false).unwrap_err();
        assert!(
            format!("{err}").contains(&missing),
            "missing conditional vision key '{missing}' must fail closed and name the key, got: {err}"
        );
    }
}

/// Pin the raw-HF/converted checkpoint spelling at the sanitizer seam:
/// `model.vision_tower.*.linear.weight` becomes the exact
/// `vision_tower.*.weight` names required by the standard validator, while
/// non-linear vision buffers retain their suffixes.
#[test]
fn sanitize_standard_siglip_keys_match_required_validator() {
    let config: Gemma4Config = serde_json::from_value(serde_json::json!({
        "vocab_size": 8,
        "hidden_size": 16,
        "num_hidden_layers": 0,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "intermediate_size": 16,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true,
        "max_position_embeddings": 64,
        "vision_config": {
            "hidden_size": 16,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "rms_norm_eps": 1e-6,
            "patch_size": 2,
            "position_embedding_size": 4,
            "default_output_length": 4,
            "pooling_kernel_size": 1,
            "use_clipped_linears": true,
            "rope_theta": 100.0,
            "standardize": true
        }
    }))
    .expect("standard SigLIP sanitizer config");
    let dummy = || MxArray::from_float32(&[0.0], &[1]).expect("dummy");
    let mut raw = HashMap::new();
    for key in [
        "model.language_model.model.embed_tokens.weight",
        "model.language_model.model.norm.weight",
        "model.vision_tower.patch_embedder.input_proj.weight",
        "model.vision_tower.patch_embedder.position_embedding_table",
        "model.vision_tower.std_bias",
        "model.vision_tower.std_scale",
        "model.embed_vision.embedding_projection.weight",
    ] {
        raw.insert(key.to_string(), dummy());
    }
    let prefix = "model.vision_tower.encoder.layers.0";
    for projection in [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ] {
        raw.insert(format!("{prefix}.{projection}.linear.weight"), dummy());
        for bound in ["input_min", "input_max", "output_min", "output_max"] {
            raw.insert(format!("{prefix}.{projection}.{bound}"), dummy());
        }
    }
    for norm in [
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "pre_feedforward_layernorm.weight",
        "post_feedforward_layernorm.weight",
    ] {
        raw.insert(format!("{prefix}.{norm}"), dummy());
    }

    let sanitized = sanitize_weights(&mut raw, &config).expect("sanitize standard SigLIP");
    assert!(raw.is_empty(), "sanitizer consumes the input map");
    assert!(
        sanitized
            .keys()
            .all(|key| !key.starts_with("model.") && !key.contains(".linear.weight")),
        "sanitized SigLIP keys must use loader-internal names"
    );
    validate_required_weights(&sanitized, &config, false)
        .expect("sanitized raw SigLIP key set must satisfy the validator");
}

/// Unified vision loader must fail closed. The encoder-free vision path
/// (`apply_unified_vision_embedder_weights` + `apply_embed_vision_projection`)
/// installs each tensor only `if let Some(...)`, so a missing key silently
/// keeps the constructor default (pos_embedding stays mx.zeros, LayerNorms
/// stay constructor-init) → a truncated shard loads "successfully" with
/// random/zero vision weights. When `unified_vision_config` is populated,
/// `validate_required_weights` must reject a params map that is missing any
/// required `vision_embedder.*` / `embed_vision.embedding_projection.weight`
/// key, naming the missing key (matching the bias requirement the real
/// `gemma-4-12b-it` checkpoint ships: patch_dense + all 3 LayerNorms carry
/// both `.weight` and `.bias`).
#[test]
fn validate_required_weights_unified_vision_fails_closed() {
    // Minimal text config PLUS a unified_vision_config sub-dict so the
    // vision branch in validate_required_weights is exercised.
    let config: Gemma4Config = serde_json::from_value(serde_json::json!({
        "vocab_size": 8,
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "intermediate_size": 16,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "max_position_embeddings": 64,
        "unified_vision_config": {
            "model_patch_size": 48,
            "mm_embed_dim": 3840,
            "mm_posemb_size": 1120,
            "num_soft_tokens": 280,
            "output_proj_dims": 3840,
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "rms_norm_eps": 1e-6
        }
    }))
    .expect("unified-vision Gemma4Config");
    assert!(
        config.unified_vision_config.is_some(),
        "test config must populate unified_vision_config"
    );

    // The validator only checks key presence, so a 1-element dummy works.
    let dummy = || MxArray::from_float32(&[0.0], &[1]).expect("dummy");

    // The full required key set: all text keys plus every required unified
    // vision key.
    let full = || -> HashMap<String, MxArray> {
        let mut p: HashMap<String, MxArray> = HashMap::new();
        for key in [
            // Text weights (already validated by the text path).
            "embed_tokens.weight",
            "norm.weight",
            "lm_head.weight",
            "layers.0.self_attn.q_proj.weight",
            "layers.0.self_attn.k_proj.weight",
            "layers.0.self_attn.v_proj.weight",
            "layers.0.self_attn.o_proj.weight",
            "layers.0.self_attn.q_norm.weight",
            "layers.0.self_attn.k_norm.weight",
            "layers.0.layer_scalar",
            "layers.0.mlp.gate_proj.weight",
            "layers.0.mlp.up_proj.weight",
            "layers.0.mlp.down_proj.weight",
            "layers.0.input_layernorm.weight",
            "layers.0.post_attention_layernorm.weight",
            "layers.0.pre_feedforward_layernorm.weight",
            "layers.0.post_feedforward_layernorm.weight",
            // Unified vision weights — patch_dense + all 3 LayerNorms carry
            // BOTH weight and bias in the real checkpoint.
            "vision_embedder.patch_ln1.weight",
            "vision_embedder.patch_ln1.bias",
            "vision_embedder.patch_ln2.weight",
            "vision_embedder.patch_ln2.bias",
            "vision_embedder.pos_norm.weight",
            "vision_embedder.pos_norm.bias",
            "vision_embedder.patch_dense.weight",
            "vision_embedder.patch_dense.bias",
            "vision_embedder.pos_embedding",
            "embed_vision.embedding_projection.weight",
        ] {
            p.insert(key.to_string(), dummy());
        }
        p
    };

    // Happy path: the complete set (text + unified vision) validates.
    validate_required_weights(&full(), &config, false)
        .expect("complete unified-vision key set must validate");

    // Negative: each required unified vision key, when absent, must fail
    // validation with an error that names the missing key (the documented
    // example, pos_embedding, included).
    for missing in [
        "vision_embedder.pos_embedding",
        "vision_embedder.patch_ln1.weight",
        "vision_embedder.patch_ln1.bias",
        "vision_embedder.patch_ln2.weight",
        "vision_embedder.patch_ln2.bias",
        "vision_embedder.pos_norm.weight",
        "vision_embedder.pos_norm.bias",
        "vision_embedder.patch_dense.weight",
        "vision_embedder.patch_dense.bias",
        "embed_vision.embedding_projection.weight",
    ] {
        let mut p = full();
        p.remove(missing);
        let err = validate_required_weights(&p, &config, false).unwrap_err();
        assert!(
            format!("{err}").contains(missing),
            "missing unified vision key '{missing}' must fail closed and name the key, got: {err}"
        );
    }

    // A plain text config (no unified_vision_config) must NOT require any
    // vision key — the unified gate must not leak into the text path.
    let text_only: Gemma4Config = serde_json::from_value(serde_json::json!({
        "vocab_size": 8,
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "intermediate_size": 16,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "max_position_embeddings": 64,
    }))
    .expect("text-only Gemma4Config");
    assert!(text_only.unified_vision_config.is_none());
    let mut p = full();
    // Strip every vision key — a text-only model still validates.
    p.retain(|k, _| !k.starts_with("vision_embedder.") && !k.starts_with("embed_vision."));
    validate_required_weights(&p, &text_only, false)
        .expect("text-only config must not require unified vision keys");
}

/// A SigLIP-declaring config over a text-only checkpoint is the Unsloth UD
/// GGUF shape (their `config.json` keeps `vision_config` while the GGUF
/// carries text tensors only, and the `gemma4v` mmproj that could fill the
/// tower is absent). It loads text-only, exactly like a dense Qwen3.5
/// checkpoint without vision tensors — but a checkpoint that *does* ship
/// vision tensors still has to ship the whole tower, and the text weights
/// stay fail-closed either way.
#[test]
fn siglip_vision_config_without_vision_tensors_validates_text_only() {
    // Minimal SigLIP vision config, matching `Gemma4VisionConfig::from_json`.
    let config: Gemma4Config = serde_json::from_value(serde_json::json!({
        "vocab_size": 8,
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "intermediate_size": 16,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "max_position_embeddings": 64,
        "vision_config": {
            "hidden_size": 16,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "rms_norm_eps": 1e-6,
            "patch_size": 2,
            "position_embedding_size": 4,
            "default_output_length": 4,
            "pooling_kernel_size": 1,
            "use_clipped_linears": false,
            "rope_theta": 100.0,
            "standardize": false,
        },
    }))
    .expect("Gemma4Config with a SigLIP vision_config");
    assert!(
        config.vision_config.is_some(),
        "the fixture must declare the dense SigLIP tower"
    );

    // The validator only checks key presence, so a 1-element dummy works.
    let dummy = || MxArray::from_float32(&[0.0], &[1]).expect("dummy");
    let text_only = || -> HashMap<String, MxArray> {
        let mut p: HashMap<String, MxArray> = HashMap::new();
        for key in [
            "embed_tokens.weight",
            "norm.weight",
            "lm_head.weight",
            "layers.0.self_attn.q_proj.weight",
            "layers.0.self_attn.k_proj.weight",
            "layers.0.self_attn.v_proj.weight",
            "layers.0.self_attn.o_proj.weight",
            "layers.0.self_attn.q_norm.weight",
            "layers.0.self_attn.k_norm.weight",
            "layers.0.layer_scalar",
            "layers.0.mlp.gate_proj.weight",
            "layers.0.mlp.up_proj.weight",
            "layers.0.mlp.down_proj.weight",
            "layers.0.input_layernorm.weight",
            "layers.0.post_attention_layernorm.weight",
            "layers.0.pre_feedforward_layernorm.weight",
            "layers.0.post_feedforward_layernorm.weight",
        ] {
            p.insert(key.to_string(), dummy());
        }
        p
    };

    // The declared tower does not exist in the checkpoint: text-only.
    validate_required_weights(&text_only(), &config, false)
        .expect("a vision-declaring text-only checkpoint must validate");

    // One vision tensor makes the whole tower required again — a truncated
    // vision stack must never load as constructor-random weights.
    let mut partial = text_only();
    partial.insert(
        "vision_tower.patch_embedder.input_proj.weight".to_string(),
        dummy(),
    );
    let err = validate_required_weights(&partial, &config, false)
        .expect_err("a partially present vision tower must fail closed");
    assert!(
        format!("{err}").contains("vision_tower.patch_embedder.position_embedding_table"),
        "the truncated tower must name its first missing key, got: {err}"
    );

    // Text weights stay fail-closed with no vision tensors at all.
    let mut missing_text = text_only();
    missing_text.remove("norm.weight");
    let err = validate_required_weights(&missing_text, &config, false)
        .expect_err("a missing text weight must still fail");
    assert!(
        format!("{err}").contains("Missing required weight: norm.weight"),
        "got: {err}"
    );
}

/// `drop_vision_stack` is what keeps a text-only load from running image
/// turns on constructor-random weights: `new` builds the tower from the
/// config alone, and `image_path_loaded` trusts a `Some` tower.
#[test]
fn drop_vision_stack_clears_every_config_built_component() {
    let config: Gemma4Config = serde_json::from_value(serde_json::json!({
        "vocab_size": 8,
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "intermediate_size": 32,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "max_position_embeddings": 64,
        "vision_config": {
            "hidden_size": 16,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "rms_norm_eps": 1e-6,
            "patch_size": 2,
            "position_embedding_size": 4,
            "default_output_length": 4,
            "pooling_kernel_size": 1,
            "use_clipped_linears": false,
            "rope_theta": 100.0,
            "standardize": false,
        },
    }))
    .expect("Gemma4Config with a SigLIP vision_config");

    let mut inner = Gemma4Inner::new(config).expect("Gemma4Inner::new");
    assert!(
        inner.vision_tower.is_some()
            && inner.embed_vision.is_some()
            && inner.image_processor.is_some(),
        "the constructor must build the tower the config declares"
    );

    inner.drop_vision_stack();
    assert!(inner.vision_tower.is_none());
    assert!(inner.unified_vision_embedder.is_none());
    assert!(inner.embed_vision.is_none());
    assert!(inner.image_processor.is_none());
    assert!(
        !inner.image_path_loaded(),
        "a dropped vision stack must not report a loadable image path"
    );
}

/// An mxfp8-mode embedding whose resolved PLQ still carries the affine
/// 4-bit / group_size-64 defaults (e.g. `default_plq` fallback, or an
/// override missing explicit bits/group_size) must NOT thread 4/64 into the
/// packed backend: MLX honors the passed bits/group_size, so 4/64 would
/// mis-unpack the E8M0 table. The resolver forces the MX pack constants
/// (8 / 32) and nulls biases.
#[test]
fn resolve_packed_embed_mxfp8_forces_mx_constants() {
    // Genuine mxfp8 table for hidden=64, vocab=4: 8-bit packs 4 vals/u32 so
    // the packed weight has 64/4 = 16 u32 cols; group_size 32 gives 64/32 = 2
    // scale groups. weight_last(16)*4 == scales_last(2)*32 == 64, so the
    // 8-bit/gs32 self-consistency guard accepts it.
    let weight = MxArray::zeros(&[4, 16], Some(DType::Uint32)).expect("packed weight");
    let scales = MxArray::zeros(&[4, 2], Some(DType::Uint8)).expect("uint8 scales");
    let plq = PerLayerQuant {
        bits: 4,
        group_size: 64,
        mode: PerLayerMode::Mxfp8,
        input_amax: None,
        layout: Default::default(),
    };
    let packed = resolve_packed_embed_params("embed_tokens", plq, &weight, &scales, None)
        .expect("mxfp8 with affine-default bits must resolve, not error");
    assert_eq!(packed.bits, MXFP8_BITS, "mxfp8 bits must be forced to 8");
    assert_eq!(
        packed.group_size, MXFP8_GROUP_SIZE,
        "mxfp8 group_size must be forced to 32"
    );
    assert_eq!(packed.mode_str, MXFP8_MODE);
    assert!(packed.biases.is_none(), "mxfp8 carries no biases");
}

/// A uint8-scale table whose packed-weight / scales shapes match mxfp4
/// (4-bit, group_size 32) rather than mxfp8 — but which a mode-less config
/// mis-resolved to `Mxfp8` via `is_mxfp8_checkpoint` (uint8 scales only) —
/// must be rejected loud, NOT loaded with forced 8/32 mxfp8 constants.
///
/// hidden=64, vocab=4: 4-bit packs 8 vals/u32 so the packed weight has
/// 64/8 = 8 u32 cols; group_size 32 gives 64/32 = 2 scale groups. Under the
/// forced 8-bit reading, weight_last(8)*4 = 32 != scales_last(2)*32 = 64, so
/// the shapes are inconsistent with 8-bit/gs32 and the guard fires.
#[test]
fn resolve_packed_embed_mxfp4_shapes_resolved_to_mxfp8_fails_loud() {
    let weight = MxArray::zeros(&[4, 8], Some(DType::Uint32)).expect("mxfp4-packed weight");
    let scales = MxArray::zeros(&[4, 2], Some(DType::Uint8)).expect("uint8 scales");
    let plq = PerLayerQuant {
        bits: 4,
        group_size: 32,
        mode: PerLayerMode::Mxfp8,
        input_amax: None,
        layout: Default::default(),
    };
    let err = resolve_packed_embed_params("embed_tokens", plq, &weight, &scales, None)
        .err()
        .expect("mxfp4-shaped table mis-resolved to mxfp8 must fail loud");
    assert!(
        err.reason.contains("mxfp8") && err.reason.contains("mxfp4"),
        "error names the mxfp8/mxfp4 mismatch: {}",
        err.reason
    );
}

/// Affine mode threads the PLQ's own bits/group_size through and passes the
/// `.biases` tensor (asymmetric affine has per-group biases).
#[test]
fn resolve_packed_embed_affine_passes_plq_params_and_biases() {
    let weight = MxArray::zeros(&[4, 16], Some(DType::Uint32)).expect("packed weight");
    let scales = MxArray::zeros(&[4, 2], Some(DType::BFloat16)).expect("bf16 scales");
    let biases = MxArray::zeros(&[4, 2], Some(DType::BFloat16)).expect("bf16 biases");
    let plq = PerLayerQuant {
        bits: 8,
        group_size: 32,
        mode: PerLayerMode::Affine,
        input_amax: None,
        layout: Default::default(),
    };
    let packed = resolve_packed_embed_params("embed_tokens", plq, &weight, &scales, Some(&biases))
        .expect("affine embedding must resolve");
    assert_eq!(packed.bits, 8);
    assert_eq!(packed.group_size, 32);
    assert_eq!(packed.mode_str, "affine");
    assert!(packed.biases.is_some(), "affine biases must pass through");
}

/// Mode/tensor contradiction is rejected loud: mxfp8 mode never coexists
/// with a `.biases` tensor (mxfp8 has none).
#[test]
fn resolve_packed_embed_mxfp8_with_biases_fails_loud() {
    let weight = MxArray::zeros(&[4, 16], Some(DType::Uint32)).expect("packed weight");
    let scales = MxArray::zeros(&[4, 2], Some(DType::Uint8)).expect("uint8 scales");
    let biases = MxArray::zeros(&[4, 2], Some(DType::BFloat16)).expect("bf16 biases");
    let plq = PerLayerQuant {
        bits: 8,
        group_size: 32,
        mode: PerLayerMode::Mxfp8,
        input_amax: None,
        layout: Default::default(),
    };
    // `.err()` (not `expect_err`) so the success type needs no `Debug` bound
    // (`PackedEmbedParams` holds `Option<&MxArray>`, and `MxArray: !Debug`).
    let err = resolve_packed_embed_params("embed_tokens", plq, &weight, &scales, Some(&biases))
        .err()
        .expect("mxfp8 + biases must fail loud");
    assert!(
        err.reason.contains("mxfp8"),
        "error mentions mxfp8: {}",
        err.reason
    );
}

/// Affine mode with uint8 (E8M0/MX) scales is a contradiction — reject loud
/// rather than feed an MX-format table to the affine dequant.
#[test]
fn resolve_packed_embed_affine_with_uint8_scales_fails_loud() {
    let weight = MxArray::zeros(&[4, 16], Some(DType::Uint32)).expect("packed weight");
    let scales = MxArray::zeros(&[4, 2], Some(DType::Uint8)).expect("uint8 scales");
    let plq = PerLayerQuant {
        bits: 8,
        group_size: 32,
        mode: PerLayerMode::Affine,
        input_amax: None,
        layout: Default::default(),
    };
    let err = resolve_packed_embed_params("embed_tokens", plq, &weight, &scales, None)
        .err()
        .expect("affine + uint8 scales must fail loud");
    assert!(
        err.reason.contains("affine"),
        "error mentions affine: {}",
        err.reason
    );
}

/// Q6_K mode (int8 sub-block scales + mandatory f16 `d` super-block scale)
/// threads the PLQ's resolved 6-bit / group_size-16 params through, tags the
/// static "q6k" mode string, and passes the `.biases` tensor. Real gemma4 UD
/// GGUFs ship `token_embd` as Q6_K, so this is the load that previously hit
/// the `other => Err` arm and could not resolve.
#[test]
fn resolve_packed_embed_q6k_passes_kquant_params_and_biases() {
    let weight = MxArray::zeros(&[4, 48], Some(DType::Uint32)).expect("q6k packed weight");
    let scales = MxArray::zeros(&[4, 16], Some(DType::Int8)).expect("int8 sub-scales");
    let biases = MxArray::zeros(&[4, 1], Some(DType::Float16)).expect("f16 d");
    let plq = PerLayerQuant {
        bits: 6,
        group_size: 16,
        mode: PerLayerMode::Q6K,
        input_amax: None,
        layout: Default::default(),
    };
    let packed = resolve_packed_embed_params("embed_tokens", plq, &weight, &scales, Some(&biases))
        .expect("q6k embedding must resolve");
    assert_eq!(packed.bits, 6);
    assert_eq!(packed.group_size, 16);
    assert_eq!(packed.mode_str, "q6k");
    assert!(packed.biases.is_some(), "q6k `d` biases must pass through");
}

/// Q4_K mode (uint8 (sc, m) sub-scales + f16 (d, dmin) biases) threads the
/// resolved 4-bit / group_size-32 params through and tags "q4k".
#[test]
fn resolve_packed_embed_q4k_passes_kquant_params_and_biases() {
    let weight = MxArray::zeros(&[4, 32], Some(DType::Uint32)).expect("q4k packed weight");
    let scales = MxArray::zeros(&[4, 16], Some(DType::Uint8)).expect("uint8 (sc,m) scales");
    let biases = MxArray::zeros(&[4, 2], Some(DType::Float16)).expect("f16 (d,dmin)");
    let plq = PerLayerQuant {
        bits: 4,
        group_size: 32,
        mode: PerLayerMode::Q4K,
        input_amax: None,
        layout: Default::default(),
    };
    let packed = resolve_packed_embed_params("embed_tokens", plq, &weight, &scales, Some(&biases))
        .expect("q4k embedding must resolve");
    assert_eq!(packed.bits, 4);
    assert_eq!(packed.group_size, 32);
    assert_eq!(packed.mode_str, "q4k");
    assert!(packed.biases.is_some(), "q4k biases must pass through");
}

/// A K-quant embedding with no `.biases` is malformed — the ggml `d`
/// super-block scale is mandatory — so it is rejected loud rather than fed to
/// the K-quant kernel with a null biases pointer.
#[test]
fn resolve_packed_embed_q6k_without_biases_fails_loud() {
    let weight = MxArray::zeros(&[4, 48], Some(DType::Uint32)).expect("q6k packed weight");
    let scales = MxArray::zeros(&[4, 16], Some(DType::Int8)).expect("int8 sub-scales");
    let plq = PerLayerQuant {
        bits: 6,
        group_size: 16,
        mode: PerLayerMode::Q6K,
        input_amax: None,
        layout: Default::default(),
    };
    let err = resolve_packed_embed_params("embed_tokens", plq, &weight, &scales, None)
        .err()
        .expect("q6k without biases must fail loud");
    assert!(
        err.reason.contains("q6k") && err.reason.contains("biases"),
        "error names the missing q6k biases: {}",
        err.reason
    );
}

/// Q6_K storage requires int8 sub-scales; a uint8-scale table under a Q6_K
/// mode is a config/tensor contradiction and is rejected loud.
#[test]
fn resolve_packed_embed_q6k_with_uint8_scales_fails_loud() {
    let weight = MxArray::zeros(&[4, 48], Some(DType::Uint32)).expect("q6k packed weight");
    let scales = MxArray::zeros(&[4, 16], Some(DType::Uint8)).expect("wrong uint8 scales");
    let biases = MxArray::zeros(&[4, 1], Some(DType::Float16)).expect("f16 d");
    let plq = PerLayerQuant {
        bits: 6,
        group_size: 16,
        mode: PerLayerMode::Q6K,
        input_amax: None,
        layout: Default::default(),
    };
    let err = resolve_packed_embed_params("embed_tokens", plq, &weight, &scales, Some(&biases))
        .err()
        .expect("q6k + uint8 scales must fail loud");
    assert!(
        err.reason.contains("q6k") && err.reason.contains("Uint8"),
        "error names the q6k/uint8 scale mismatch: {}",
        err.reason
    );
}

/// `.biases` on a K-quant embedding is a raw ggml f16 `d` bit pattern that
/// the kernel reads as float16; any other dtype means it is not that array.
/// Presence alone is not enough — an upcast/recast sidecar must be rejected
/// loud, the same way `resolve_kquant_group` and convert's
/// `validate_existing_kquant_entry` reject it on the linear/switch paths.
#[test]
fn resolve_packed_embed_kquant_with_non_f16_biases_fails_loud() {
    for (mode, bits, group_size, scales_dtype, weight_cols, scale_cols) in [
        (PerLayerMode::Q6K, 6, 16, DType::Int8, 48, 16),
        (PerLayerMode::Q4K, 4, 32, DType::Uint8, 32, 16),
        (PerLayerMode::Q5K, 5, 32, DType::Uint8, 40, 16),
    ] {
        for wrong in [DType::BFloat16, DType::Float32, DType::Uint8] {
            let weight =
                MxArray::zeros(&[4, weight_cols], Some(DType::Uint32)).expect("packed weight");
            let scales = MxArray::zeros(&[4, scale_cols], Some(scales_dtype)).expect("sub-scales");
            let biases = MxArray::zeros(&[4, 2], Some(wrong)).expect("wrong-dtype biases");
            let plq = PerLayerQuant {
                bits,
                group_size,
                mode,
                input_amax: None,
                layout: Default::default(),
            };
            let err =
                resolve_packed_embed_params("embed_tokens", plq, &weight, &scales, Some(&biases))
                    .err()
                    .unwrap_or_else(|| panic!("{mode:?} with {wrong:?} biases must fail loud"));
            assert!(
                err.reason.contains("biases") && err.reason.contains("Float16"),
                "error names the biases dtype contract for {mode:?}/{wrong:?}: {}",
                err.reason
            );
        }
    }
}

#[test]
fn gemma_ql_accepts_plain_fp8_while_qsl_keeps_experts_fail_closed() {
    let dense_prefix = "layers.0.self_attn.q_proj";
    let dense_params = HashMap::from([
        (
            format!("{dense_prefix}.weight"),
            MxArray::from_uint8(&[0; 8], &[2, 4]).unwrap(),
        ),
        (
            format!("{dense_prefix}.scales"),
            MxArray::from_float32(&[1.0, 1.0], &[2, 1]).unwrap(),
        ),
    ]);
    let stale = PerLayerQuant {
        bits: 4,
        group_size: 32,
        mode: PerLayerMode::Mxfp4,
        input_amax: None,
        layout: Default::default(),
    };
    let err = build_gemma_ql(&dense_params, dense_prefix, stale)
        .err()
        .expect("stale plain-FP8 QL metadata must reject");
    assert!(
        err.reason.contains("plain E4M3 FP8 storage"),
        "{}",
        err.reason
    );

    let explicit_fp8 = PerLayerQuant {
        bits: 8,
        group_size: mlx_core::quant::fp8_weight::FP8_E4M3_GROUP_SIZE,
        mode: PerLayerMode::Fp8E4m3,
        input_amax: None,
        layout: Default::default(),
    };
    let ql = build_gemma_ql(&dense_params, dense_prefix, explicit_fp8)
        .expect("well-formed Gemma plain-FP8 QL must load")
        .expect("plain-FP8 sidecars must build a QL");
    assert_eq!(ql.mode(), mlx_core::quant::fp8_weight::FP8_E4M3_MODE);
    assert_eq!(ql.get_weight().dtype().unwrap(), DType::Uint8);

    let expert_prefix = "layers.0.experts.gate_up_proj";
    let expert_params = HashMap::from([
        (
            format!("{expert_prefix}.weight"),
            MxArray::from_uint8(&[0; 24], &[2, 3, 4]).unwrap(),
        ),
        (
            format!("{expert_prefix}.scales"),
            MxArray::from_float32(&[1.0; 6], &[2, 3, 1]).unwrap(),
        ),
    ]);
    let err = build_gemma_qsl(&expert_params, expert_prefix, stale)
        .err()
        .expect("stale plain-FP8 QSL metadata must reject");
    assert!(
        err.reason.contains("plain E4M3 FP8 storage"),
        "{}",
        err.reason
    );
    let err = build_gemma_qsl(&expert_params, expert_prefix, explicit_fp8)
        .err()
        .expect("Gemma expert plain-FP8 QSL must remain unsupported");
    assert!(
        err.reason.contains("experts must use the upstream NVFP4"),
        "{}",
        err.reason
    );
}
