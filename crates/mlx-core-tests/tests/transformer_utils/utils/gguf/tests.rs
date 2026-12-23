use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use mlx_core::array::{DType, MxArray};
use mlx_core::models::quant_dispatch::{KQUANT_LAYOUT_KEY, KQuantLayout, SYMMETRIC_ZERO_POINT_KEY};
#[cfg(unix)]
use mlx_core::test_support::sweep_until_removed;
use mlx_core::utils::gguf::gguf_test_hooks::{
    Gemma4MmprojKind, JOYAI_LLM_PRE_TOKENIZER, NATIVE_GGUF_POST_PLAN_TEST_HOOKS,
    NativeGgufSweepDigests, QWEN35_INLINE_MTP_INDEX_METADATA, align_offset,
    apply_gguf_awq_prescaling, apply_qwen35_inline_mtp_config, fixup_gemma4_mmproj_layout,
    fixup_gemma4v_mmproj_layout, gemma4_config_states, gemma4_layer_types_from_missing_v,
    gemma4_name_to_hf, gemma4_native_mmproj, inkling2_name_to_hf, is_gguf_engram_name,
    is_inkling2_main_gguf, is_inkling2_mmproj_gguf, is_muse_glimmer_dflash_gguf,
    is_qwen35_hybrid_gguf, is_qwen35_moe_main_gguf, k_quant_output_keys,
    kquant_tiled_disk_candidate, load_checkpoint_preload, load_kquant_repack,
    muse_dflash_config_value, muse_glimmer_native_draft, native_gguf_cache_candidates_from,
    native_gguf_entry_is_current, native_gguf_entry_stale_reason, native_gguf_is_entry_name,
    prepare_muse_secondary_config, preserved_source_quantization, prism_hadamard_config,
    qwen35_inline_mtp_index, qwen35_native_asset_digest, rename_global_quant_group,
    repack_rows_from_reader, resolve_gemma4_gguf_source, resolve_inkling2_gguf_source,
    resolve_muse_glimmer_gguf_source, source_quantization_profiles,
    validate_muse_dflash_tensor_descriptors, validate_qwen3_dense_block_count,
    write_embedded_gpt2_tokenizer,
};
#[cfg(unix)]
use mlx_core::utils::gguf::gguf_test_hooks::{
    InFlightPrepare, NATIVE_GGUF_STAGING_INFIX, POST_LEASE_SWEEP_PAUSE, Qwen35NativeCacheLock,
    native_gguf_hex_encode, native_gguf_in_use, native_gguf_in_use_delete_guard,
    native_gguf_in_use_dir, native_gguf_lease_in_use, native_gguf_lease_name,
    native_gguf_locked_remove, native_gguf_mtime_older, native_gguf_object_recency,
    native_gguf_os_bytes, native_gguf_path_bytes,
};
use mlx_core::utils::gguf::{
    GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_MAX_BLOCK_COUNT, GGUF_VERSION_3,
    GgufConversionOptions, GgufFile, GgufLoadOptions, GgufMetaValue, GgufTensorInfo,
    GgufTensorType, GgufValueType, NATIVE_GGUF_ASSETS_FORMAT, NativeGgufFamily, SourceQuantProfile,
    check_gguf_headers, convert_gguf_to_safetensors, decode_mxfp8_rows,
    derived_symmetric_bias_bits, e4m3_to_f32, e8m0_to_f32, embedded_gpt2_tokenizer_json,
    extract_config, gguf_architecture, gguf_name_to_hf, gguf_name_to_hf_for_metadata,
    is_gather_only_mxfp8, is_inkling2_dspark_gguf, is_qwen3_dense_main_gguf, load_gguf_tensor,
    load_gguf_tensors, load_quantized_tensor, native_gguf_preflight, native_gguf_unlease_in_use,
    nvfp4_repack_block, parse_gguf, parse_gguf_reader, preflight_muse_dflash_gguf,
    prepare_gguf_assets_in, remap_keys, sweep_env_lock, symmetric_zero_point,
    validate_qwen35_standalone_geometry,
};
#[cfg(unix)]
use mlx_core::utils::gguf::{
    NATIVE_GGUF_ASSETS_PREFIX, source_file_identity_digest, sweep_native_gguf_cache,
};
use mlx_core::utils::gguf_kquant::{KQuantFormat, KQuantScales, QK_K, q2k_code, repack_kquant};
use mlx_core::utils::gguf_test_fixtures::{
    build_minimal_gguf, build_qwen35_moe_fixture, complete_muse_glimmer_dflash_metadata,
    gemma_native_fixture, gemma4v_mmproj_fixture, muse_glimmer_dflash_metadata,
    muse_native_draft_fixture, muse_native_fixture, write_import_fixture,
};
use napi::Result;

async fn prepare_asset_dir_for_test(
    input: &Path,
    family: NativeGgufFamily,
    root: &Path,
) -> Result<PathBuf> {
    Ok(prepare_gguf_assets_in(input, family, root).await?.asset_dir)
}

async fn prepare_qwen35_asset_dir_for_test(input: &Path, root: &Path) -> Result<PathBuf> {
    prepare_asset_dir_for_test(input, NativeGgufFamily::Qwen35, root).await
}

async fn prepare_qwen35_moe_asset_dir_for_test(input: &Path, root: &Path) -> Result<PathBuf> {
    prepare_asset_dir_for_test(input, NativeGgufFamily::Qwen35Moe, root).await
}

async fn prepare_gemma4_asset_dir_for_test(input: &Path, root: &Path) -> Result<PathBuf> {
    prepare_asset_dir_for_test(input, NativeGgufFamily::Gemma4, root).await
}

async fn prepare_muse_glimmer_asset_dir_for_test(input: &Path, root: &Path) -> Result<PathBuf> {
    prepare_asset_dir_for_test(input, NativeGgufFamily::MuseGlimmer, root).await
}

struct GemmaNativeTestDir(PathBuf);

impl GemmaNativeTestDir {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("mlx-gemma-native-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for GemmaNativeTestDir {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).ok();
    }
}

#[test]
fn muse_native_directory_resolution_requires_an_exact_variant_and_preserves_safetensors() {
    let root = GemmaNativeTestDir::new();
    let input = muse_native_fixture(root.path());
    muse_native_draft_fixture(&root.path().join("dflash-kquant.gguf"));
    fs::write(
        root.path().join("mmproj.gguf"),
        build_minimal_gguf(
            &[("general.architecture", GgufMetaValue::String("clip".into()))],
            &[],
        ),
    )
    .unwrap();
    assert_eq!(
        resolve_muse_glimmer_gguf_source(root.path()).unwrap(),
        Some(input.clone())
    );
    let second = root.path().join("muse-Q4_K_XL.gguf");
    fs::copy(&input, &second).unwrap();
    assert!(
        resolve_muse_glimmer_gguf_source(root.path())
            .unwrap_err()
            .reason
            .contains("Multiple Muse-Glimmer")
    );
    assert_eq!(
        resolve_muse_glimmer_gguf_source(&second).unwrap(),
        Some(second)
    );
    for name in [
        "model.safetensors",
        "weights.safetensors",
        "model-00001-of-00002.safetensors",
        "model.safetensors-00001-of-00002.safetensors",
    ] {
        let primary = root.path().join(name);
        fs::write(&primary, []).unwrap();
        assert!(
            resolve_muse_glimmer_gguf_source(root.path())
                .unwrap()
                .is_none(),
            "{name} must take precedence over retained GGUF variants"
        );
        assert_eq!(
            resolve_muse_glimmer_gguf_source(&input).unwrap(),
            Some(input.clone())
        );
        fs::remove_file(primary).unwrap();
    }
}

#[test]
fn muse_native_draft_selection_handles_aliases_and_rejects_ambiguity() {
    let root = GemmaNativeTestDir::new();
    let input = muse_native_fixture(root.path());
    assert!(muse_glimmer_native_draft(&input).unwrap().is_none());
    let first = root.path().join("dflash-first.gguf");
    muse_native_draft_fixture(&first);
    assert_eq!(
        muse_glimmer_native_draft(&input).unwrap(),
        Some(first.canonicalize().unwrap())
    );
    fs::copy(&first, root.path().join("dflash-second.gguf")).unwrap();
    assert!(
        muse_glimmer_native_draft(&input)
            .unwrap_err()
            .reason
            .contains("Ambiguous")
    );
    let shared = root.path().join("dflash-kquant.gguf");
    fs::copy(&first, &shared).unwrap();
    assert_eq!(
        muse_glimmer_native_draft(&input).unwrap(),
        Some(shared.canonicalize().unwrap())
    );
    let exact = root.path().join("dflash-muse-Q4_K_M.gguf");
    fs::copy(&first, &exact).unwrap();
    assert_eq!(
        muse_glimmer_native_draft(&input).unwrap(),
        Some(exact.canonicalize().unwrap())
    );
    fs::copy(&input, &exact).unwrap();
    assert!(
        muse_glimmer_native_draft(&input)
            .unwrap_err()
            .reason
            .contains("not a DFlash")
    );
}

#[tokio::test]
async fn muse_native_preparation_preserves_packed_weights_and_tracks_draft_lifecycle() {
    let root = GemmaNativeTestDir::new();
    let source = root.path().join("source");
    let input = muse_native_fixture(&source);
    let source_config = fs::read(source.join("config.json")).unwrap();
    let cache = root.path().join("cache");
    let plain_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::MuseGlimmer, &cache)
        .await
        .unwrap();
    let plain = plain_ckpt.asset_dir.clone();
    let preload = load_checkpoint_preload(&plain_ckpt, false).unwrap();
    let params = preload.main;
    let prefix = "model.language_model.layers.0.mlp.up_proj";
    assert_eq!(
        params[&format!("{prefix}.weight")].dtype().unwrap(),
        DType::Uint32
    );
    assert_eq!(
        params[&format!("{prefix}.scales")].dtype().unwrap(),
        DType::Uint8
    );
    assert_eq!(
        params["model.language_model.layers.0.input_layernorm.weight"]
            .dtype()
            .unwrap(),
        DType::BFloat16
    );
    let config: serde_json::Value =
        serde_json::from_slice(&fs::read(plain.join("config.json")).unwrap()).unwrap();
    assert_eq!(config["quantization"]["mode"], "q4k");
    assert_eq!(config["muse_glimmer_gguf_rope_layout"], "interleaved");
    assert!(plain_ckpt.companion.is_none());
    assert_eq!(
        prepare_muse_glimmer_asset_dir_for_test(&input, &cache)
            .await
            .unwrap(),
        plain
    );

    let draft = source.join("dflash-kquant.gguf");
    muse_native_draft_fixture(&draft);
    let with_draft_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::MuseGlimmer, &cache)
        .await
        .unwrap();
    let with_draft = with_draft_ckpt.asset_dir.clone();
    assert_ne!(with_draft, plain);
    let draft_preload = load_checkpoint_preload(&with_draft_ckpt, true).unwrap();
    assert!(!draft_preload.companion.is_empty());
    let config: serde_json::Value =
        serde_json::from_slice(&fs::read(with_draft.join("config.json")).unwrap()).unwrap();
    assert_eq!(config["dflash_config"]["num_hidden_layers"], 1);
    fs::remove_file(with_draft.join("gguf-source.json")).unwrap();
    // A still-leased entry is a load output: damaging it does not make
    // it replaceable, so publish falls back to a fresh staged asset dir.
    let refusal_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::MuseGlimmer, &cache)
        .await
        .unwrap();
    let refusal = refusal_ckpt.asset_dir.clone();
    assert_ne!(refusal, with_draft);
    assert!(refusal_ckpt.companion.is_some());
    assert!(refusal.join("gguf-source.json").is_file());
    // The staging load output is leased like a published dir; release
    // this attempt's references so the test leaves nothing pinned.
    native_gguf_unlease_in_use(&refusal);
    native_gguf_unlease_in_use(&with_draft);

    // Missing or changed companions never select the previously prepared
    // target-plus-draft cache. Source assets remain untouched throughout.
    fs::write(&draft, fs::read(&draft).unwrap()).unwrap();
    assert_ne!(
        prepare_muse_glimmer_asset_dir_for_test(&input, &cache)
            .await
            .unwrap(),
        with_draft
    );
    fs::remove_file(&draft).unwrap();
    assert_eq!(
        prepare_muse_glimmer_asset_dir_for_test(&input, &cache)
            .await
            .unwrap(),
        plain
    );
    fs::write(source.join("tokenizer.json"), "[]").unwrap();
    assert_ne!(
        prepare_muse_glimmer_asset_dir_for_test(&input, &cache)
            .await
            .unwrap(),
        plain
    );
    assert_eq!(fs::read(source.join("config.json")).unwrap(), source_config);
}

#[tokio::test]
async fn muse_native_preflight_rejects_missing_assets_and_invalid_companions_before_import() {
    let root = GemmaNativeTestDir::new();
    let input = muse_native_fixture(root.path());
    let cache = root.path().join("cache");
    fs::remove_file(root.path().join("tokenizer.json")).unwrap();
    assert!(
        prepare_muse_glimmer_asset_dir_for_test(&input, &cache)
            .await
            .unwrap_err()
            .reason
            .contains("tokenizer.json")
    );
    assert!(!cache.exists());
    fs::write(root.path().join("tokenizer.json"), "{}").unwrap();
    let draft = root.path().join("dflash-kquant.gguf");
    fs::write(
        &draft,
        build_minimal_gguf(
            &[(
                "general.architecture",
                GgufMetaValue::String("dflash".into()),
            )],
            &[],
        ),
    )
    .unwrap();
    assert!(
        prepare_muse_glimmer_asset_dir_for_test(&input, &cache)
            .await
            .unwrap_err()
            .reason
            .contains("DFlash")
    );
    assert!(!cache.exists());
    assert!(
        prepare_muse_glimmer_asset_dir_for_test(&draft, &cache)
            .await
            .unwrap_err()
            .reason
            .contains("text GGUF")
    );
}

#[tokio::test]
async fn muse_native_disable_companion_draft_ignores_malformed_and_ambiguous_siblings() {
    use mlx_core::engine::checkpoint_source::CheckpointSource;

    let root = GemmaNativeTestDir::new();
    let source = root.path().join("source");
    let input = muse_native_fixture(&source);
    let cache = root.path().join("cache");

    // 1. Corrupt non-GGUF bytes in a colocated `dflash-kquant.gguf`.
    let bad_draft = source.join("dflash-kquant.gguf");
    fs::write(&bad_draft, b"not a valid gguf file").unwrap();

    // Default (`load_companion_draft = true`) fails on both directory and file paths.
    assert!(
        CheckpointSource::resolve_in_with_companion_draft(
            &source,
            NativeGgufFamily::MuseGlimmer,
            Some(&cache),
            true,
        )
        .await
        .is_err()
    );
    assert!(
        CheckpointSource::resolve_in_with_companion_draft(
            &input,
            NativeGgufFamily::MuseGlimmer,
            Some(&cache),
            true,
        )
        .await
        .is_err()
    );

    // Disabled (`load_companion_draft = false`) ignores the malformed sibling on both
    // directory and direct `.gguf` inputs, producing a target-only asset dir.
    let dir_resolved = CheckpointSource::resolve_in_with_companion_draft(
        &source,
        NativeGgufFamily::MuseGlimmer,
        Some(&cache),
        false,
    )
    .await
    .expect("load_companion_draft=false must ignore corrupt dflash-*.gguf on directory path");
    let target_only_dir = match &dir_resolved {
        CheckpointSource::Gguf(ckpt) => {
            assert!(ckpt.companion.is_none());
            assert!(ckpt.plans.1.is_none());
            let cfg: serde_json::Value =
                serde_json::from_slice(&fs::read(ckpt.asset_dir.join("config.json")).unwrap())
                    .unwrap();
            assert!(
                cfg.get("dflash_config").is_none(),
                "target-only asset dir must not carry dflash_config"
            );
            ckpt.asset_dir.clone()
        }
        CheckpointSource::Dir(_) => panic!("expected GGUF checkpoint source"),
    };
    dir_resolved.release_lease();

    // 2. Header-valid but tensor-malformed `dflash-kquant.gguf` + ambiguous siblings.
    fs::write(
        &bad_draft,
        build_minimal_gguf(
            &[(
                "general.architecture",
                GgufMetaValue::String("dflash".into()),
            )],
            &[],
        ),
    )
    .unwrap();
    fs::write(source.join("dflash-ambiguous-a.gguf"), b"garbage-a").unwrap();
    fs::write(source.join("dflash-ambiguous-b.gguf"), b"garbage-b").unwrap();

    let file_resolved = CheckpointSource::resolve_in_with_companion_draft(
        &input,
        NativeGgufFamily::MuseGlimmer,
        Some(&cache),
        false,
    )
    .await
    .expect("load_companion_draft=false must ignore malformed/ambiguous dflash siblings");
    match &file_resolved {
        CheckpointSource::Gguf(ckpt) => {
            assert!(ckpt.companion.is_none());
            assert_eq!(
                ckpt.asset_dir, target_only_dir,
                "target-only loads must reuse the same target-only cache entry"
            );
        }
        CheckpointSource::Dir(_) => panic!("expected GGUF checkpoint source"),
    }
    file_resolved.release_lease();

    // 3. Replace with a valid draft: companion-enabled load must use a distinct cache dir,
    //    and reloading that prepared asset dir after deleting the draft file must still
    //    succeed with `load_companion_draft = false`.
    fs::remove_file(source.join("dflash-ambiguous-a.gguf")).unwrap();
    fs::remove_file(source.join("dflash-ambiguous-b.gguf")).unwrap();
    muse_native_draft_fixture(&bad_draft);

    let with_draft = CheckpointSource::resolve_in_with_companion_draft(
        &input,
        NativeGgufFamily::MuseGlimmer,
        Some(&cache),
        true,
    )
    .await
    .expect("valid companion draft must resolve when enabled");
    let with_draft_dir = match &with_draft {
        CheckpointSource::Gguf(ckpt) => {
            assert!(ckpt.companion.is_some());
            assert!(ckpt.plans.1.is_some());
            assert_ne!(
                ckpt.asset_dir, target_only_dir,
                "companion-enabled and target-only cache entries must stay distinct"
            );
            ckpt.asset_dir.clone()
        }
        CheckpointSource::Dir(_) => panic!("expected GGUF checkpoint source"),
    };
    with_draft.release_lease();

    fs::remove_file(&bad_draft).unwrap();
    assert!(
        CheckpointSource::resolve_in_with_companion_draft(
            &with_draft_dir,
            NativeGgufFamily::MuseGlimmer,
            Some(&cache),
            true,
        )
        .await
        .is_err(),
        "reopening prepared asset dir with deleted companion must fail when draft is enabled"
    );
    let reopened = CheckpointSource::resolve_in_with_companion_draft(
        &with_draft_dir,
        NativeGgufFamily::MuseGlimmer,
        Some(&cache),
        false,
    )
    .await
    .expect(
        "reopening prepared asset dir with deleted companion must succeed when draft is disabled",
    );
    match &reopened {
        CheckpointSource::Gguf(ckpt) => {
            assert!(ckpt.companion.is_none());
            assert!(ckpt.plans.1.is_none());
        }
        CheckpointSource::Dir(_) => panic!("expected GGUF checkpoint source"),
    }
    reopened.release_lease();
}

#[test]
fn gemma_native_directory_resolution_is_unambiguous_and_preserves_safetensors() {
    let root = GemmaNativeTestDir::new();
    let input = gemma_native_fixture(root.path());
    assert_eq!(
        resolve_gemma4_gguf_source(root.path()).unwrap(),
        Some(input.clone())
    );
    assert_eq!(
        resolve_gemma4_gguf_source(&input).unwrap(),
        Some(input.clone())
    );
    let second = root.path().join("another.gguf");
    fs::copy(&input, &second).unwrap();
    assert!(
        resolve_gemma4_gguf_source(root.path())
            .unwrap_err()
            .reason
            .contains("Multiple Gemma4")
    );
    fs::write(root.path().join("model.safetensors"), []).unwrap();
    assert!(resolve_gemma4_gguf_source(root.path()).unwrap().is_none());
    // Explicit GGUF paths remain usable next to an existing conversion.
    assert_eq!(resolve_gemma4_gguf_source(&input).unwrap(), Some(input));
}

#[test]
fn gemma_native_projector_selection_prefers_exact_match_and_rejects_ambiguity() {
    let root = GemmaNativeTestDir::new();
    let input = gemma_native_fixture(root.path());
    let first = root.path().join("mmproj-gemma.gguf");
    assert_eq!(
        gemma4_native_mmproj(&input, Gemma4MmprojKind::UnifiedMedia).unwrap(),
        Some(first.clone())
    );
    fs::copy(&first, root.path().join("mmproj-other.gguf")).unwrap();
    assert!(
        gemma4_native_mmproj(&input, Gemma4MmprojKind::UnifiedMedia)
            .unwrap_err()
            .reason
            .contains("Ambiguous")
    );
    let exact = root.path().join(format!(
        "mmproj-{}",
        input.file_name().unwrap().to_string_lossy()
    ));
    fs::copy(first, &exact).unwrap();
    assert_eq!(
        gemma4_native_mmproj(&input, Gemma4MmprojKind::UnifiedMedia).unwrap(),
        Some(exact)
    );
}

#[tokio::test]
async fn gemma_native_cache_keeps_mixed_packs_and_tracks_media_and_assets() {
    let root = GemmaNativeTestDir::new();
    let source = root.path().join("source");
    let input = gemma_native_fixture(&source);
    let original = fs::read(&input).unwrap();
    let cache = root.path().join("cache");
    let output_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::Gemma4, &cache)
        .await
        .unwrap();
    let output = output_ckpt.asset_dir.clone();
    let preload = load_checkpoint_preload(&output_ckpt, true).unwrap();
    let params = preload.main;
    assert_eq!(
        params["model.embed_tokens.weight"].dtype().unwrap(),
        DType::Uint32
    );
    assert_eq!(
        params["model.embed_tokens.scales"].dtype().unwrap(),
        DType::Int8
    );
    assert_eq!(
        params["model.embed_tokens.biases"].dtype().unwrap(),
        DType::Float16
    );
    assert_eq!(params["lm_head.weight"].dtype().unwrap(), DType::Uint32);
    assert!(!params.contains_key("lm_head.biases"));
    let config: serde_json::Value =
        serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
    assert_eq!(
        config["quantization"]["language_model.model.embed_tokens"]["mode"],
        "q6k"
    );
    assert_eq!(
        config["quantization"]["language_model.model.lm_head"]["symmetric_zero_point"],
        8
    );
    assert!(config.get("qwen35_gguf_gdn_layout").is_none());
    assert_eq!(config["text_config"]["dtype"], "bfloat16");
    let media = preload.companion;
    assert!(media.contains_key("model.embed_vision.embedding_projection.weight"));
    assert_eq!(fs::read(&input).unwrap(), original);
    assert!(!source.join("model.safetensors").exists());
    assert_eq!(
        prepare_gemma4_asset_dir_for_test(&input, &cache)
            .await
            .unwrap(),
        output
    );
    fs::remove_file(output.join("gguf-source.json")).unwrap();
    // A still-leased entry is a load output: publish falls back to fresh
    // staged assets rather than replacing the leased directory.
    let refusal_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::Gemma4, &cache)
        .await
        .unwrap();
    let refusal = refusal_ckpt.asset_dir.clone();
    assert_ne!(refusal, output);
    assert!(refusal_ckpt.companion.is_some());
    assert!(refusal.join("gguf-source.json").is_file());
    // The staging load output is leased like a published dir; release
    // this attempt's references so the test leaves nothing pinned.
    native_gguf_unlease_in_use(&refusal);
    native_gguf_unlease_in_use(&output);
    // Same-length media mutation invalidates the cache by source identity.
    let companion = source.join("mmproj-gemma.gguf");
    let mut bytes = fs::read(&companion).unwrap();
    *bytes.last_mut().unwrap() = 1;
    fs::write(&companion, bytes).unwrap();
    let changed = prepare_gemma4_asset_dir_for_test(&input, &cache)
        .await
        .unwrap();
    assert_ne!(changed, output);
    fs::write(source.join("tokenizer.json"), "[]").unwrap();
    assert_ne!(
        prepare_gemma4_asset_dir_for_test(&input, &cache)
            .await
            .unwrap(),
        changed
    );
}

#[tokio::test]
async fn gemma_native_configs_without_unified_media_do_not_require_companion() {
    let root = GemmaNativeTestDir::new();
    for (index, mut config) in [
        // E2B's legacy mel settings must not enable unified audio.
        serde_json::json!({
            "model_type": "gemma4",
            "audio_config": {"model_type": "gemma4_unified_audio", "audio_embed_dim": 1536}
        }),
        serde_json::json!({"model_type": "gemma4", "audio_config": null}),
        // Plain Gemma's SigLIP tower belongs to the main checkpoint.
        serde_json::json!({"model_type": "gemma4", "vision_config": {}}),
        serde_json::json!({"model_type": "gemma4_unified", "audio_config": null}),
        serde_json::json!({"architectures": ["Gemma4UnifiedForConditionalGeneration"]}),
    ]
    .into_iter()
    .enumerate()
    {
        let source = root.path().join(format!("source-{index}"));
        let input = gemma_native_fixture(&source);
        fs::remove_file(source.join("mmproj-gemma.gguf")).unwrap();
        config["text_config"] = serde_json::json!({"num_hidden_layers": 0});
        fs::write(source.join("config.json"), config.to_string()).unwrap();
        let cache = root.path().join(format!("cache-{index}"));
        let output_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::Gemma4, &cache)
            .await
            .unwrap_or_else(|error| panic!("config {config}: {error}"));
        let output = output_ckpt.asset_dir.clone();
        assert!(output_ckpt.companion.is_none());
        assert!(output.join("gguf-source.json").is_file());
        assert_eq!(
            prepare_gemma4_asset_dir_for_test(&input, &cache)
                .await
                .unwrap(),
            output
        );
    }
}

#[tokio::test]
async fn gemma_native_ignores_unused_projectors_for_plain_and_text_only_unified_configs() {
    let root = GemmaNativeTestDir::new();
    for (index, mut config) in [
        serde_json::json!({"model_type": "gemma4", "audio_config": {"audio_embed_dim": 1536}}),
        serde_json::json!({"model_type": "gemma4_unified"}),
    ]
    .into_iter()
    .enumerate()
    {
        let source = root.path().join(format!("source-{index}"));
        let input = gemma_native_fixture(&source);
        config["text_config"] = serde_json::json!({"num_hidden_layers": 0});
        fs::write(source.join("config.json"), config.to_string()).unwrap();
        let cache = root.path().join(format!("cache-{index}"));

        // Even a valid unused projector must not be loaded or affect the
        // asset identity of the text checkpoint.
        let output_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::Gemma4, &cache)
            .await
            .unwrap();
        let output = output_ckpt.asset_dir.clone();
        assert!(output_ckpt.companion.is_none());
        fs::copy(
            source.join("mmproj-gemma.gguf"),
            source.join("mmproj-other.gguf"),
        )
        .unwrap();
        assert_eq!(
            prepare_gemma4_asset_dir_for_test(&input, &cache)
                .await
                .unwrap(),
            output
        );

        // Exact-name precedence must not parse an irrelevant file either.
        let exact = source.join(format!(
            "mmproj-{}",
            input.file_name().unwrap().to_string_lossy()
        ));
        fs::write(exact, b"not a GGUF").unwrap();
        assert_eq!(
            prepare_gemma4_asset_dir_for_test(&input, &cache)
                .await
                .unwrap(),
            output
        );
        assert!(output_ckpt.companion.is_none());
    }
}

/// The `unsloth/gemma-4-26B-A4B-it` config.json shape: a plain `gemma4`
/// model_type with the SigLIP `vision_config` the gemma4v mmproj fills.
fn gemma4_siglip_vision_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "gemma4",
        "image_token_id": 258880,
        "text_config": {"num_hidden_layers": 0},
        "vision_config": {
            "model_type": "gemma4_vision",
            "hidden_size": 1152,
            "num_hidden_layers": 27,
            "num_attention_heads": 16,
            "head_dim": 72,
            "patch_size": 16,
            "position_embedding_size": 10240,
            "use_clipped_linears": false,
            "standardize": true,
        },
    })
}

#[tokio::test]
async fn gemma_native_converts_the_gemma4v_siglip_tower_when_present() {
    // `unsloth/gemma-4-26B-A4B-it-GGUF` shape: the sibling config.json keeps
    // a SigLIP `vision_config`, the text GGUF carries text tensors only, and
    // `mmproj-BF16.gguf` declares `clip.vision.projector_type = "gemma4v"`.
    // The tower loads into the companion preload and the asset marker
    // records its identity. The fixture's gemma4uv file stays in place
    // to prove a unified media projector beside a plain config is ignored.
    let root = GemmaNativeTestDir::new();
    let source = root.path().join("source");
    let input = gemma_native_fixture(&source);
    fs::write(
        source.join("config.json"),
        gemma4_siglip_vision_config().to_string(),
    )
    .unwrap();
    gemma4v_mmproj_fixture(&source.join("mmproj-BF16.gguf"));

    let cache = root.path().join("cache");
    let output_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::Gemma4, &cache)
        .await
        .unwrap_or_else(|error| {
            panic!(
                "a gemma4v-paired Gemma4 checkpoint must load: {}",
                error.reason
            )
        });
    let output = output_ckpt.asset_dir.clone();
    let preload = load_checkpoint_preload(&output_ckpt, true).unwrap();
    let media = preload.companion;
    assert!(!media.is_empty());
    for key in [
        "model.vision_tower.patch_embedder.input_proj.weight",
        "model.vision_tower.patch_embedder.position_embedding_table",
        "model.vision_tower.encoder.layers.0.self_attn.q_proj.weight",
        "model.vision_tower.std_bias",
        "model.vision_tower.std_scale",
        "model.embed_vision.embedding_projection.weight",
    ] {
        assert!(media.contains_key(key), "missing converted tower key {key}");
    }
    // The conv kernel lands flattened to the Linear's [hidden, C*p*p].
    assert_eq!(
        media["model.vision_tower.patch_embedder.input_proj.weight"]
            .shape()
            .unwrap()
            .as_ref(),
        &[1, 12]
    );
    assert_eq!(
        media["model.vision_tower.patch_embedder.position_embedding_table"]
            .shape()
            .unwrap()
            .as_ref(),
        &[2, 2, 1]
    );
    let marker = fs::read_to_string(output.join(".complete")).unwrap();
    assert!(
        !marker.contains("companion_sha256=none\n"),
        "the gemma4v companion must be recorded in the cache marker"
    );
    assert_eq!(
        prepare_gemma4_asset_dir_for_test(&input, &cache)
            .await
            .unwrap(),
        output
    );
}

#[tokio::test]
async fn gemma_native_prepares_a_vision_declaring_text_only_checkpoint() {
    // Same `unsloth/gemma-4-26B-A4B-it-GGUF` shape — a SigLIP
    // `vision_config` over text-only tensors — but the projector beside it
    // declares a projector_type mlx-node has no importer for. The text
    // model must still convert, and must not claim media it cannot
    // execute.
    let root = GemmaNativeTestDir::new();
    let source = root.path().join("source");
    let input = gemma_native_fixture(&source);
    fs::remove_file(source.join("mmproj-gemma.gguf")).unwrap();
    fs::write(
        source.join("config.json"),
        gemma4_siglip_vision_config().to_string(),
    )
    .unwrap();
    // An unsupported projector type: not a Gemma4 media companion, so it is
    // neither required nor converted.
    fs::write(
        source.join("mmproj-BF16.gguf"),
        build_minimal_gguf(
            &[
                ("general.architecture", GgufMetaValue::String("clip".into())),
                (
                    "clip.vision.projector_type",
                    GgufMetaValue::String("gemma4z".into()),
                ),
            ],
            &[(
                "v.patch_embd.weight",
                &[2, 2],
                GgufTensorType::BF16,
                &[0; 8],
            )],
        ),
    )
    .unwrap();

    let cache = root.path().join("cache");
    let output_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::Gemma4, &cache)
        .await
        .unwrap_or_else(|error| {
            panic!(
                "a vision-declaring text-only Gemma4 checkpoint must load: {}",
                error.reason
            )
        });
    let output = output_ckpt.asset_dir.clone();
    assert!(
        output_ckpt.companion.is_none(),
        "no supported projector was present, so no media companion may be selected"
    );
    let marker = fs::read_to_string(output.join(".complete")).unwrap();
    assert!(
        marker.contains("companion_sha256=none\n"),
        "the text cache must record that it has no media companion"
    );
    // The unsupported projector must not change the cache identity either.
    assert_eq!(
        prepare_gemma4_asset_dir_for_test(&input, &cache)
            .await
            .unwrap(),
        output
    );
}

#[tokio::test]
async fn gemma_native_ignores_projector_types_the_config_cannot_consume() {
    let root = GemmaNativeTestDir::new();

    // A gemma4v tower beside a unified-media config cannot fill the
    // encoder-free media slots: the required-companion error fires exactly
    // as if no mmproj were present — the file is invisible to the pairing.
    let source = root.path().join("source-unified");
    let input = gemma_native_fixture(&source);
    fs::remove_file(source.join("mmproj-gemma.gguf")).unwrap();
    gemma4v_mmproj_fixture(&source.join("mmproj-BF16.gguf"));
    let cache = root.path().join("cache-unified");
    assert!(
        prepare_gemma4_asset_dir_for_test(&input, &cache)
            .await
            .unwrap_err()
            .reason
            .contains("no matching mmproj"),
        "a gemma4v file must not satisfy a unified-media config"
    );
    assert!(!cache.exists());

    // A gemma4uv projector beside a plain `vision_config` is likewise the
    // wrong kind: ignored, not converted, and the cache records no
    // companion — its unified media tensors belong to a namespace the
    // SigLIP tower never reads.
    let source = root.path().join("source-plain");
    let input = gemma_native_fixture(&source);
    fs::write(
        source.join("config.json"),
        gemma4_siglip_vision_config().to_string(),
    )
    .unwrap();
    let cache = root.path().join("cache-plain");
    let output_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::Gemma4, &cache)
        .await
        .unwrap();
    let output = output_ckpt.asset_dir.clone();
    assert!(output_ckpt.companion.is_none());
    let marker = fs::read_to_string(output.join(".complete")).unwrap();
    assert!(marker.contains("companion_sha256=none\n"));
}

#[test]
fn gemma_native_projector_kind_filter_matches_the_config_namespace() {
    let root = GemmaNativeTestDir::new();
    let input = gemma_native_fixture(root.path());
    // The fixture's mmproj-gemma.gguf is gemma4uv: invisible to the
    // SigLIP probe, paired for the unified one.
    assert_eq!(
        gemma4_native_mmproj(&input, Gemma4MmprojKind::SigLipVision).unwrap(),
        None
    );
    let exact = root.path().join(format!(
        "mmproj-{}",
        input.file_name().unwrap().to_string_lossy()
    ));
    gemma4v_mmproj_fixture(&exact);
    assert_eq!(
        gemma4_native_mmproj(&input, Gemma4MmprojKind::SigLipVision).unwrap(),
        Some(exact)
    );
    // A wrong-kind file at the exact-name slot is ignored rather than
    // paired or errored — and it must NOT shadow the scan: the gemma4uv
    // file beside it still satisfies the unified probe.
    let root2 = GemmaNativeTestDir::new();
    let input2 = gemma_native_fixture(root2.path());
    let exact2 = root2.path().join(format!(
        "mmproj-{}",
        input2.file_name().unwrap().to_string_lossy()
    ));
    gemma4v_mmproj_fixture(&exact2);
    assert_eq!(
        gemma4_native_mmproj(&input2, Gemma4MmprojKind::UnifiedMedia).unwrap(),
        Some(root2.path().join("mmproj-gemma.gguf"))
    );
    // Fall through to an empty scan and the probe reports absent, not an
    // error — same as if no mmproj file existed at all.
    fs::remove_file(root2.path().join("mmproj-gemma.gguf")).unwrap();
    assert_eq!(
        gemma4_native_mmproj(&input2, Gemma4MmprojKind::UnifiedMedia).unwrap(),
        None
    );
}

#[test]
fn gemma_native_projector_selection_prefers_bf16_among_same_kind_dtypes() {
    // The real `unsloth/gemma-4-26B-A4B-it-GGUF` repo ships gemma4v towers
    // at BF16/F16/F32: a full-repo download must resolve deterministically
    // to BF16 rather than hard-error on ambiguity.
    let root = GemmaNativeTestDir::new();
    let input = gemma_native_fixture(root.path());
    fs::remove_file(root.path().join("mmproj-gemma.gguf")).unwrap();
    for name in ["mmproj-F32.gguf", "mmproj-F16.gguf", "mmproj-BF16.gguf"] {
        gemma4v_mmproj_fixture(&root.path().join(name));
    }
    assert_eq!(
        gemma4_native_mmproj(&input, Gemma4MmprojKind::SigLipVision).unwrap(),
        Some(root.path().join("mmproj-BF16.gguf"))
    );

    // The preference applies to the unified kind too — and a non-BF16
    // best tier still wins (F16 > F32 > unnamed like mmproj-gemma.gguf).
    let root2 = GemmaNativeTestDir::new();
    let input2 = gemma_native_fixture(root2.path());
    let unified = root2.path().join("mmproj-gemma.gguf");
    for name in ["mmproj-F16.gguf", "mmproj-F32.gguf"] {
        fs::copy(&unified, root2.path().join(name)).unwrap();
    }
    assert_eq!(
        gemma4_native_mmproj(&input2, Gemma4MmprojKind::UnifiedMedia).unwrap(),
        Some(root2.path().join("mmproj-F16.gguf"))
    );

    // Two candidates in the same preferred tier are still ambiguous.
    let root3 = GemmaNativeTestDir::new();
    let input3 = gemma_native_fixture(root3.path());
    fs::remove_file(root3.path().join("mmproj-gemma.gguf")).unwrap();
    gemma4v_mmproj_fixture(&root3.path().join("mmproj-BF16-a.gguf"));
    gemma4v_mmproj_fixture(&root3.path().join("mmproj-BF16-b.gguf"));
    assert!(
        gemma4_native_mmproj(&input3, Gemma4MmprojKind::SigLipVision)
            .unwrap_err()
            .reason
            .contains("Ambiguous")
    );
}

#[tokio::test]
async fn gemma_native_unified_media_requires_companion_for_both_family_markers() {
    let root = GemmaNativeTestDir::new();
    for mut config in [
        serde_json::json!({"model_type": "gemma4_unified"}),
        serde_json::json!({"architectures": ["Gemma4UnifiedForConditionalGeneration"]}),
    ] {
        for media in ["vision_config", "audio_config"] {
            let source = root.path().join("source");
            let input = gemma_native_fixture(&source);
            fs::remove_file(source.join("mmproj-gemma.gguf")).unwrap();
            config.as_object_mut().unwrap().remove("vision_config");
            config.as_object_mut().unwrap().remove("audio_config");
            config[media] = serde_json::json!({});
            config["text_config"] = serde_json::json!({"num_hidden_layers": 0});
            fs::write(source.join("config.json"), config.to_string()).unwrap();
            let cache = root.path().join("cache");
            let error = prepare_gemma4_asset_dir_for_test(&input, &cache)
                .await
                .unwrap_err();
            assert!(
                error.reason.contains("no matching mmproj"),
                "{config}: {error}"
            );
            assert!(!cache.exists());
        }
    }
}

#[tokio::test]
async fn gemma_native_preflight_requires_assets_and_declared_media() {
    let root = GemmaNativeTestDir::new();
    let source = root.path().join("source");
    let input = gemma_native_fixture(&source);
    let cache = root.path().join("cache");
    fs::remove_file(source.join("mmproj-gemma.gguf")).unwrap();
    assert!(
        prepare_gemma4_asset_dir_for_test(&input, &cache)
            .await
            .unwrap_err()
            .reason
            .contains("no matching mmproj")
    );
    fs::remove_file(source.join("tokenizer.json")).unwrap();
    assert!(
        prepare_gemma4_asset_dir_for_test(&input, &cache)
            .await
            .unwrap_err()
            .reason
            .contains("tokenizer.json")
    );
    assert!(!cache.exists());
}

#[test]
fn embedded_gpt2_tokenizer_preserves_decomposed_unicode_bytes() {
    let root = std::env::temp_dir().join(format!(
        "mlx-node-gguf-tokenizer-normalizer-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();
    let metadata = HashMap::from([
        (
            "tokenizer.ggml.model".to_string(),
            GgufMetaValue::String("gpt2".to_string()),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            GgufMetaValue::ArrayString(vec!["e".into(), "Ì".into(), "ģ".into()]),
        ),
        (
            "tokenizer.ggml.token_type".to_string(),
            GgufMetaValue::ArrayI32(vec![1, 1, 1]),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            GgufMetaValue::ArrayString(Vec::new()),
        ),
    ]);

    assert!(write_embedded_gpt2_tokenizer(&metadata, &root).unwrap());
    let json: serde_json::Value =
        serde_json::from_slice(&fs::read(root.join("tokenizer.json")).unwrap()).unwrap();
    assert!(json["normalizer"].is_null());
    let tokenizer = tokenizers::Tokenizer::from_file(root.join("tokenizer.json")).unwrap();
    assert!(tokenizer.get_normalizer().is_none());
    assert_eq!(
        tokenizer.encode("e\u{301}", false).unwrap().get_ids(),
        &[0, 1, 2]
    );
    fs::remove_dir_all(root).ok();
}

/// The tokenizer the pre-Splash rule built: every CONTROL and
/// USER_DEFINED row special.
fn all_added_special(json: &serde_json::Value) -> tokenizers::Tokenizer {
    let mut json = json.clone();
    for token in json["added_tokens"].as_array_mut().unwrap() {
        token["special"] = serde_json::json!(true);
    }
    tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&json).unwrap()).unwrap()
}

#[test]
fn embedded_gpt2_tokenizer_marks_only_control_rows_special() {
    let metadata = mlx_core::utils::gguf_test_fixtures::qwen_tag_tokenizer_metadata(&[]);
    let json = embedded_gpt2_tokenizer_json(&metadata).unwrap().unwrap();
    let flags: HashMap<&str, bool> = json["added_tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| {
            (
                t["content"].as_str().unwrap(),
                t["special"].as_bool().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        flags,
        HashMap::from([
            ("<|endoftext|>", true),
            ("<|im_start|>", true),
            ("<|im_end|>", true),
            ("<tool_call>", false),
            ("</tool_call>", false),
            ("<think>", false),
            ("</think>", false),
        ])
    );
    let tokenizer = tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&json).unwrap()).unwrap();
    let id = |token: &str| tokenizer.token_to_id(token).unwrap();
    assert_eq!(
        tokenizer.decode(&[id("<tool_call>")], true).unwrap(),
        "<tool_call>"
    );
    assert_eq!(tokenizer.decode(&[id("<|im_end|>")], true).unwrap(), "");
    let a = tokenizer.encode("r", false).unwrap().get_ids()[0];
    let b = tokenizer.encode("x", false).unwrap().get_ids()[0];
    assert_eq!(
        tokenizer
            .decode(
                &[
                    a,
                    id("</think>"),
                    id("<tool_call>"),
                    b,
                    id("</tool_call>"),
                    id("<|im_end|>")
                ],
                true
            )
            .unwrap(),
        "r</think><tool_call>x</tool_call>"
    );
}

#[test]
fn embedded_gpt2_tokenizer_qwen4_control_tags_and_ignore_merges() {
    let mut alphabet: Vec<char> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .collect();
    alphabet.sort_unstable();
    let mut tokens: Vec<String> = alphabet.iter().map(char::to_string).collect();
    // Multi-byte vocab entry with NO merge rule "a b" so we can verify
    // `ignore_merges: true` matches whole vocab words directly.
    tokens.push("ab".to_string());
    let mut types = vec![1; tokens.len()];
    for token in [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|fim_prefix|>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<think>",
        "</think>",
    ] {
        tokens.push(token.to_string());
        types.push(3); // GGML_TOKEN_TYPE_CONTROL — matches Qwen4-35B-A3B GGUF
    }
    let make_metadata = |pre: &str| {
        HashMap::from([
            (
                "tokenizer.ggml.model".to_string(),
                GgufMetaValue::String("gpt2".to_string()),
            ),
            (
                "tokenizer.ggml.pre".to_string(),
                GgufMetaValue::String(pre.to_string()),
            ),
            (
                "tokenizer.ggml.tokens".to_string(),
                GgufMetaValue::ArrayString(tokens.clone()),
            ),
            (
                "tokenizer.ggml.token_type".to_string(),
                GgufMetaValue::ArrayI32(types.clone()),
            ),
            (
                "tokenizer.ggml.merges".to_string(),
                GgufMetaValue::ArrayString(Vec::new()),
            ),
        ])
    };

    let qwen4_json = embedded_gpt2_tokenizer_json(&make_metadata("qwen4"))
        .unwrap()
        .unwrap();
    assert_eq!(qwen4_json["model"]["ignore_merges"], true);

    let flags: HashMap<&str, bool> = qwen4_json["added_tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| {
            (
                t["content"].as_str().unwrap(),
                t["special"].as_bool().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        flags,
        HashMap::from([
            ("<|endoftext|>", true),
            ("<|im_start|>", true),
            ("<|im_end|>", true),
            ("<|vision_start|>", true),
            ("<|fim_prefix|>", true),
            ("<tool_call>", false),
            ("</tool_call>", false),
            ("<tool_response>", false),
            ("</tool_response>", false),
            ("<think>", false),
            ("</think>", false),
        ])
    );

    let qwen4_tok =
        tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&qwen4_json).unwrap()).unwrap();
    let id = |tok: &tokenizers::Tokenizer, s: &str| tok.token_to_id(s).unwrap();
    for tag in [
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    ] {
        let ids = qwen4_tok.encode(tag, false).unwrap().get_ids().to_vec();
        assert_eq!(ids.len(), 1, "{tag} must encode as a single token");
        assert_eq!(
            qwen4_tok.decode(&ids, true).unwrap(),
            tag,
            "{tag} must survive skip-special decode"
        );
    }
    for special in [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|fim_prefix|>",
    ] {
        assert_eq!(
            qwen4_tok.decode(&[id(&qwen4_tok, special)], true).unwrap(),
            "",
            "{special} must stay special"
        );
    }
    // `ignore_merges: true` emits the direct vocab entry "ab" without a merge.
    assert_eq!(
        qwen4_tok.encode("ab", false).unwrap().get_ids(),
        &[id(&qwen4_tok, "ab")]
    );

    // Non-qwen4 pre-tokenizers keep `ignore_merges: false` and all CONTROL
    // tokens special (unchanged behavior).
    let qwen35_json = embedded_gpt2_tokenizer_json(&make_metadata("qwen35"))
        .unwrap()
        .unwrap();
    assert_eq!(qwen35_json["model"]["ignore_merges"], false);
    for token in qwen35_json["added_tokens"].as_array().unwrap() {
        assert!(
            token["special"].as_bool().unwrap(),
            "non-qwen4 CONTROL token {:?} must remain special",
            token["content"]
        );
    }
    let qwen35_tok =
        tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&qwen35_json).unwrap()).unwrap();
    assert_eq!(
        qwen35_tok.encode("ab", false).unwrap().get_ids(),
        &[id(&qwen35_tok, "a"), id(&qwen35_tok, "b")]
    );
}

/// The flag only steers decoding: a rendered tool prompt encodes to the
/// same ids whether USER_DEFINED rows are special or not, and each tag
/// is one id.
#[test]
fn embedded_gpt2_tokenizer_flags_leave_prompt_ids_unchanged() {
    let metadata = mlx_core::utils::gguf_test_fixtures::qwen_tag_tokenizer_metadata(&[]);
    let json = embedded_gpt2_tokenizer_json(&metadata).unwrap().unwrap();
    let template = "{%- if tools %}<|im_start|>system\n<tools>\n{%- for tool in tools %}\n{{ tool | tojson }}{%- endfor %}\n</tools><|im_end|>\n{%- endif %}\
        {%- for message in messages %}<|im_start|>{{ message.role }}\n\
        {%- if message.reasoning_content %}<think>\n{{ message.reasoning_content }}\n</think>\n\n{%- endif %}\
        {{ message.content }}\
        {%- for call in message.tool_calls or [] %}\n<tool_call>\n<function={{ call.function.name }}>\n<parameter=q>\nv\n</parameter>\n</function>\n</tool_call>{%- endfor %}<|im_end|>\n{%- endfor %}\
        {%- if add_generation_prompt %}<|im_start|>assistant\n<think>\n{%- endif %}";
    let messages: Vec<mlx_core::tokenizer::ChatMessage> =
        serde_json::from_value(serde_json::json!([
            {"role": "user", "content": "Find <tool_call> docs"},
            {"role": "assistant", "content": "", "reasoning_content": "search",
             "tool_calls": [{"id": "c1", "name": "web_search", "arguments": "{\"q\":\"v\"}"}]},
            {"role": "user", "content": "<tool_response>\nok\n</tool_response>"}
        ]))
        .unwrap();
    let tools: Vec<mlx_core::tokenizer::ToolDefinition> = serde_json::from_value(serde_json::json!([
        {"type": "function", "function": {"name": "web_search", "description": "Search", "parameters": {"type": "object", "properties": "{\"q\":{\"type\":\"string\"}}"}}}
    ]))
    .unwrap();
    let render = |tokenizer: tokenizers::Tokenizer| {
        mlx_core::tokenizer::Qwen3Tokenizer::from_tokenizer(tokenizer, Some(template.to_string()))
            .unwrap()
            .apply_chat_template_sync(&messages, Some(true), Some(&tools), Some(true), false)
            .unwrap()
    };
    let ours = tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&json).unwrap()).unwrap();
    let tag = ours.token_to_id("<tool_call>").unwrap();
    let think_end = ours.token_to_id("</think>").unwrap();
    let ids = render(ours);
    assert_eq!(ids, render(all_added_special(&json)));
    assert_eq!(ids.iter().filter(|&&id| id == tag).count(), 2);
    assert!(ids.contains(&think_end));
}

#[test]
fn test_parse_minimal_gguf() {
    let data = build_minimal_gguf(
        &[
            (
                "general.architecture",
                GgufMetaValue::String("llama".to_string()),
            ),
            ("llama.block_count", GgufMetaValue::Uint32(32)),
        ],
        &[],
    );

    let tmp = std::env::temp_dir().join("test_minimal.gguf");
    fs::write(&tmp, &data).unwrap();

    let gguf = parse_gguf(&tmp).unwrap();
    assert_eq!(gguf.version, 3);
    assert_eq!(gguf.tensor_count, 0);
    assert_eq!(gguf.metadata.len(), 2);

    if let Some(GgufMetaValue::String(arch)) = gguf.metadata.get("general.architecture") {
        assert_eq!(arch, "llama");
    } else {
        panic!("Missing architecture metadata");
    }

    if let Some(GgufMetaValue::Uint32(count)) = gguf.metadata.get("llama.block_count") {
        assert_eq!(*count, 32);
    } else {
        panic!("Missing block_count metadata");
    }

    fs::remove_file(&tmp).ok();
}

#[test]
fn gguf_architecture_reads_header_without_tensor_payloads() {
    let data = build_minimal_gguf(
        &[(
            "general.architecture",
            GgufMetaValue::String("qwen35".to_string()),
        )],
        &[],
    );
    let tmp = std::env::temp_dir().join(format!(
        "mlx-node-gguf-architecture-{}-{}.gguf",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::write(&tmp, data).unwrap();

    assert_eq!(
        gguf_architecture(tmp.to_string_lossy().into_owned()).unwrap(),
        "qwen35"
    );

    fs::remove_file(tmp).ok();
}

#[tokio::test]
async fn native_qwen35_prepare_synthesizes_config_for_standalone_gguf() {
    let root = std::env::temp_dir().join(format!(
        "mlx-node-standalone-qwen35-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();
    let data = build_minimal_gguf(
        &[
            (
                "general.architecture",
                GgufMetaValue::String("qwen35".to_string()),
            ),
            ("qwen35.embedding_length", GgufMetaValue::Uint32(1)),
            ("qwen35.block_count", GgufMetaValue::Uint32(2)),
            ("qwen35.ssm.state_size", GgufMetaValue::Uint32(2)),
            ("qwen35.ssm.inner_size", GgufMetaValue::Uint32(6)),
            ("qwen35.ssm.time_step_rank", GgufMetaValue::Uint32(3)),
            ("qwen35.ssm.group_count", GgufMetaValue::Uint32(1)),
            ("qwen35.ssm.conv_kernel", GgufMetaValue::Uint32(4)),
            ("qwen35.full_attention_interval", GgufMetaValue::Uint32(2)),
            ("qwen35.nextn_predict_layers", GgufMetaValue::Uint32(1)),
        ],
        &[
            ("output_norm.weight", &[1], GgufTensorType::BF16, &[0, 0]),
            (
                "blk.1.nextn.eh_proj.weight",
                &[1],
                GgufTensorType::BF16,
                &[0, 0],
            ),
            (
                "blk.1.nextn.enorm.weight",
                &[1],
                GgufTensorType::BF16,
                &[0, 0],
            ),
            (
                "blk.1.nextn.hnorm.weight",
                &[1],
                GgufTensorType::BF16,
                &[0, 0],
            ),
            (
                "blk.1.nextn.shared_head_norm.weight",
                &[1],
                GgufTensorType::BF16,
                &[0, 0],
            ),
        ],
    );
    let input = root.join("standalone.gguf");
    fs::write(&input, data).unwrap();
    let cache_root = root.join("native-cache");

    let output = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
        .await
        .unwrap_or_else(|error| {
            panic!(
                "standalone GGUF preparation must synthesize config.json: {}",
                error.reason
            )
        });
    let config: serde_json::Value = serde_json::from_slice(
        &fs::read(output.join("config.json")).expect("synthesized config.json"),
    )
    .unwrap();
    assert_eq!(config["model_type"], serde_json::json!("qwen3_5"));
    assert_eq!(config["num_hidden_layers"], serde_json::json!(1));
    assert_eq!(config["mtp_num_hidden_layers"], serde_json::json!(1));
    assert_eq!(config["num_nextn_predict_layers"], serde_json::json!(1));
    assert_eq!(config["linear_num_value_heads"], serde_json::json!(3));
    assert_eq!(config["linear_num_key_heads"], serde_json::json!(1));
    assert_eq!(config["linear_key_head_dim"], serde_json::json!(2));
    assert_eq!(config["linear_value_head_dim"], serde_json::json!(2));
    assert_eq!(config["linear_conv_kernel_dim"], serde_json::json!(4));
    assert_eq!(config["full_attention_interval"], serde_json::json!(2));
    assert_eq!(
        config["layer_types"],
        serde_json::json!(["linear_attention"])
    );
    assert!(output.join("gguf-source.json").is_file());
    assert!(!output.join("model.safetensors").exists());
    let marker = fs::read_to_string(output.join(".complete")).unwrap();
    assert!(marker.contains(&format!("format={NATIVE_GGUF_ASSETS_FORMAT}\n")));
    assert!(marker.contains("assets_sha256="));

    fs::remove_dir_all(root).ok();
}

/// The MoE tensors of layer 0 in GGUF ne order (reversed from the MLX
/// shape), one entry per rename-table infix.
fn qwen35_moe_layer_zero_tensors() -> Vec<(&'static str, &'static [u64], GgufTensorType, Vec<u8>)> {
    vec![
        (
            "blk.0.ffn_gate_inp.weight",
            &[4, 4],
            GgufTensorType::F32,
            vec![0; 4 * 4 * 4],
        ),
        (
            "blk.0.ffn_gate_inp_shexp.weight",
            &[4],
            GgufTensorType::F32,
            vec![0; 4 * 4],
        ),
        (
            "blk.0.ffn_gate_exps.weight",
            &[4, 8, 4],
            GgufTensorType::BF16,
            vec![0; 4 * 8 * 4 * 2],
        ),
        (
            "blk.0.ffn_up_exps.weight",
            &[4, 8, 4],
            GgufTensorType::BF16,
            vec![0; 4 * 8 * 4 * 2],
        ),
        (
            "blk.0.ffn_down_exps.weight",
            &[8, 4, 4],
            GgufTensorType::BF16,
            vec![0; 8 * 4 * 4 * 2],
        ),
        (
            "blk.0.ffn_gate_shexp.weight",
            &[4, 8],
            GgufTensorType::BF16,
            vec![0; 4 * 8 * 2],
        ),
        (
            "blk.0.ffn_up_shexp.weight",
            &[4, 8],
            GgufTensorType::BF16,
            vec![0; 4 * 8 * 2],
        ),
        (
            "blk.0.ffn_down_shexp.weight",
            &[8, 4],
            GgufTensorType::BF16,
            vec![0; 8 * 4 * 2],
        ),
    ]
}

/// A standalone sparse Qwen3.5 GGUF must synthesize a config the MoE
/// loader accepts (experts, expert width, shared-expert width) and rename
/// every expert infix, including the 1-D shared-expert gate the MLX block
/// holds as a `Linear(hidden, 1)`.
#[tokio::test]
async fn native_qwen35_moe_prepare_synthesizes_config_and_expert_names() {
    let root = std::env::temp_dir().join(format!(
        "mlx-node-standalone-qwen35moe-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();
    let mut tensors = qwen35_moe_layer_zero_tensors();
    tensors.push((
        "output_norm.weight",
        &[4],
        GgufTensorType::BF16,
        vec![0; 4 * 2],
    ));
    let input = root.join("agentworld-UD-Q4_K_XL.gguf");
    fs::write(&input, build_qwen35_moe_fixture(&tensors)).unwrap();
    let cache_root = root.join("native-cache");

    let output_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::Qwen35Moe, &cache_root)
        .await
        .unwrap_or_else(|error| {
            panic!(
                "standalone sparse GGUF preparation must synthesize config.json: {}",
                error.reason
            )
        });
    let output = output_ckpt.asset_dir.clone();

    let config: serde_json::Value =
        serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
    assert_eq!(config["model_type"], serde_json::json!("qwen3_5_moe"));
    assert_eq!(config["num_hidden_layers"], serde_json::json!(2));
    assert_eq!(config["hidden_size"], serde_json::json!(4));
    assert_eq!(config["head_dim"], serde_json::json!(2));
    assert_eq!(config["num_experts"], serde_json::json!(4));
    assert_eq!(config["num_experts_per_tok"], serde_json::json!(2));
    assert_eq!(config["moe_intermediate_size"], serde_json::json!(8));
    assert_eq!(
        config["shared_expert_intermediate_size"],
        serde_json::json!(8)
    );
    assert_eq!(config["linear_num_value_heads"], serde_json::json!(2));
    assert_eq!(config["linear_num_key_heads"], serde_json::json!(1));
    assert_eq!(config["full_attention_interval"], serde_json::json!(2));
    assert_eq!(
        config["layer_types"],
        serde_json::json!(["linear_attention", "full_attention"])
    );
    assert_eq!(config["qwen35_gguf_gdn_layout"], serde_json::json!("tiled"));

    let preload = load_checkpoint_preload(&output_ckpt, false).unwrap();
    let params = preload.main;
    let shape = |key: &str| {
        params
            .get(key)
            .unwrap_or_else(|| panic!("{key} missing from the GGUF preload"))
            .shape()
            .unwrap()
            .to_vec()
    };
    assert_eq!(shape("model.layers.0.mlp.gate.weight"), vec![4, 4]);
    assert_eq!(
        shape("model.layers.0.mlp.switch_mlp.gate_proj.weight"),
        vec![4, 8, 4]
    );
    assert_eq!(
        shape("model.layers.0.mlp.switch_mlp.up_proj.weight"),
        vec![4, 8, 4]
    );
    assert_eq!(
        shape("model.layers.0.mlp.switch_mlp.down_proj.weight"),
        vec![4, 4, 8]
    );
    assert_eq!(
        shape("model.layers.0.mlp.shared_expert.gate_proj.weight"),
        vec![8, 4]
    );
    assert_eq!(
        shape("model.layers.0.mlp.shared_expert.up_proj.weight"),
        vec![8, 4]
    );
    assert_eq!(
        shape("model.layers.0.mlp.shared_expert.down_proj.weight"),
        vec![4, 8]
    );
    // llama.cpp writes a bare `[hidden]` vector; `Linear::set_weight` in
    // the MoE block accepts exactly `[1, hidden]`.
    assert_eq!(
        shape("model.layers.0.mlp.shared_expert_gate.weight"),
        vec![1, 4]
    );

    let marker = fs::read_to_string(output.join(".complete")).unwrap();
    assert!(marker.contains(&format!(
        "layout={}\n",
        NativeGgufFamily::Qwen35Moe.layout()
    )));

    fs::remove_dir_all(root).ok();
}

/// The sparse family keeps its own cache-key layout tag, so the same GGUF
/// converted through the dense and the sparse entry points can never
/// publish into one directory.
#[tokio::test]
async fn qwen35_moe_native_cache_key_does_not_alias_the_dense_family() {
    assert_ne!(
        NativeGgufFamily::Qwen35.layout(),
        NativeGgufFamily::Qwen35Moe.layout()
    );
    let root = std::env::temp_dir().join(format!(
        "mlx-node-qwen35moe-cache-key-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();
    let input = root.join("sparse.gguf");
    fs::write(
        &input,
        build_qwen35_moe_fixture(&qwen35_moe_layer_zero_tensors()),
    )
    .unwrap();
    let cache_root = root.join("native-cache");

    let sparse = prepare_qwen35_moe_asset_dir_for_test(&input, &cache_root)
        .await
        .unwrap();
    // The dense entry point accepts any GGUF path, so this exercises the
    // key itself rather than a header rejection.
    let dense = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
        .await
        .unwrap();
    assert_ne!(
        sparse, dense,
        "the sparse family must not reuse the dense family's cache directory"
    );
    assert!(
        fs::read_to_string(sparse.join(".complete"))
            .unwrap()
            .contains(&format!(
                "layout={}\n",
                NativeGgufFamily::Qwen35Moe.layout()
            ))
    );
    assert!(
        fs::read_to_string(dense.join(".complete"))
            .unwrap()
            .contains("layout=tiled\n")
    );

    fs::remove_dir_all(root).ok();
}

/// A sparse GGUF handed to the dense entry point (or the reverse) fails on
/// the header, before any weight byte is read.
#[tokio::test]
async fn qwen35_moe_prepare_rejects_a_non_sparse_header() {
    let root = std::env::temp_dir().join(format!(
        "mlx-node-qwen35moe-header-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();
    let input = root.join("dense.gguf");
    fs::write(
        &input,
        build_minimal_gguf(
            &[(
                "general.architecture",
                GgufMetaValue::String("qwen35".to_string()),
            )],
            &[("output_norm.weight", &[1], GgufTensorType::BF16, &[0, 0])],
        ),
    )
    .unwrap();

    let error = prepare_qwen35_moe_asset_dir_for_test(&input, &root.join("native-cache"))
        .await
        .expect_err("a dense qwen35 header must not load through the sparse family");
    assert!(error.reason.contains("qwen35moe"));

    fs::remove_dir_all(root).ok();
}

/// Every sparse rename rule, including the quant sidecars that ride the
/// infix replace and the shared-expert gate's `_inp` neighbour.
#[test]
fn qwen35moe_rename_table_covers_experts_shared_experts_and_sidecars() {
    let metadata = HashMap::from([(
        "general.architecture".to_string(),
        GgufMetaValue::String("qwen35moe".to_string()),
    )]);

    for (gguf, hf) in [
        (
            "blk.7.ffn_gate_inp.weight",
            "model.layers.7.mlp.gate.weight",
        ),
        (
            "blk.7.ffn_gate_inp.scales",
            "model.layers.7.mlp.gate.scales",
        ),
        // The shared-expert gate must not be captured by the router rule.
        (
            "blk.7.ffn_gate_inp_shexp.weight",
            "model.layers.7.mlp.shared_expert_gate.weight",
        ),
        (
            "blk.7.ffn_gate_inp_shexp.biases",
            "model.layers.7.mlp.shared_expert_gate.biases",
        ),
        (
            "blk.7.ffn_gate_exps.weight",
            "model.layers.7.mlp.switch_mlp.gate_proj.weight",
        ),
        (
            "blk.7.ffn_up_exps.scales",
            "model.layers.7.mlp.switch_mlp.up_proj.scales",
        ),
        (
            "blk.7.ffn_down_exps.biases",
            "model.layers.7.mlp.switch_mlp.down_proj.biases",
        ),
        (
            "blk.7.ffn_gate_shexp.weight",
            "model.layers.7.mlp.shared_expert.gate_proj.weight",
        ),
        (
            "blk.7.ffn_up_shexp.weight",
            "model.layers.7.mlp.shared_expert.up_proj.weight",
        ),
        (
            "blk.7.ffn_down_shexp.weight",
            "model.layers.7.mlp.shared_expert.down_proj.weight",
        ),
        // Everything the dense mapper already owns stays as it is.
        ("blk.7.ffn_up.weight", "model.layers.7.mlp.up_proj.weight"),
        (
            "blk.0.attn_norm.weight",
            "model.layers.0.input_layernorm.weight",
        ),
        (
            "blk.0.post_attention_norm.weight",
            "model.layers.0.post_attention_layernorm.weight",
        ),
        ("blk.0.ssm_a", "model.layers.0.linear_attn.A_log"),
        (
            "blk.0.attn_qkv.weight",
            "model.layers.0.linear_attn.in_proj_qkv.weight",
        ),
        (
            "blk.0.attn_gate.weight",
            "model.layers.0.linear_attn.in_proj_z.weight",
        ),
        ("token_embd.weight", "model.embed_tokens.weight"),
        ("token_embd.scales", "model.embed_tokens.scales"),
        ("output_norm.weight", "model.norm.weight"),
        ("output.weight", "lm_head.weight"),
    ] {
        assert_eq!(
            gguf_name_to_hf_for_metadata(gguf, &metadata).as_deref(),
            Some(hf),
            "{gguf} must map to {hf}"
        );
    }
}

/// The sparse rename table runs before the shared inline-MTP rewrite, so a
/// sparse draft block lands under `mtp.layers.0` with its experts intact.
#[test]
fn qwen35moe_inline_mtp_rewrites_sparse_expert_names() {
    let mut gguf = source_quant_fixture(&[
        ("blk.1.nextn.eh_proj.weight", GgufTensorType::BF16),
        ("blk.1.nextn.enorm.weight", GgufTensorType::BF16),
        ("blk.1.nextn.hnorm.weight", GgufTensorType::BF16),
        ("blk.1.nextn.shared_head_norm.weight", GgufTensorType::BF16),
        ("blk.1.ffn_up_exps.weight", GgufTensorType::BF16),
        ("blk.1.ffn_gate_inp.weight", GgufTensorType::BF16),
    ]);
    gguf.metadata.insert(
        "general.architecture".into(),
        GgufMetaValue::String("qwen35moe".into()),
    );
    gguf.metadata
        .insert("qwen35moe.block_count".into(), GgufMetaValue::Uint32(2));

    let mtp_index = qwen35_inline_mtp_index(&gguf).unwrap().unwrap();
    gguf.metadata.insert(
        QWEN35_INLINE_MTP_INDEX_METADATA.into(),
        GgufMetaValue::Uint64(mtp_index),
    );

    for (gguf_name, hf) in [
        ("blk.1.nextn.eh_proj.weight", "mtp.fc.weight"),
        (
            "blk.1.ffn_up_exps.weight",
            "mtp.layers.0.mlp.switch_mlp.up_proj.weight",
        ),
        ("blk.1.ffn_gate_inp.weight", "mtp.layers.0.mlp.gate.weight"),
    ] {
        assert_eq!(
            gguf_name_to_hf_for_metadata(gguf_name, &gguf.metadata).as_deref(),
            Some(hf),
            "{gguf_name} must map to {hf}"
        );
    }
}

/// A 3-D K-quant expert stack imports losslessly: the repacker keeps the
/// leading expert axis and reshapes only the innermost one, so one 3-D
/// `ffn_down_exps` tensor becomes the `switch_mlp.down_proj` trio.
#[tokio::test]
async fn qwen35moe_three_dimensional_kquant_experts_keep_their_leading_axis() {
    let root = std::env::temp_dir().join(format!(
        "mlx-node-qwen35moe-kquant-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();

    // MLX [E=2, out=4, in=256] ⇔ GGUF ne order [256, 4, 2]: one Q4_K
    // super-block per row, 8 rows.
    let mut codes = [0u8; 256];
    for (v, c) in codes.iter_mut().enumerate() {
        *c = ((v + 3 * (v / 32)) % 16) as u8;
    }
    let mut sc = [0u8; 8];
    let mut m = [0u8; 8];
    for j in 0..8 {
        sc[j] = ((3 * j + 7) & 63) as u8;
        m[j] = ((61 - 5 * j) & 63) as u8;
    }
    let block = pack_q4k_block(&codes, &sc, &m, 0.5, -0.25);
    let payload: Vec<u8> = (0..8).flat_map(|_| block.iter().copied()).collect();

    let input = root.join("sparse-experts.gguf");
    fs::write(
        &input,
        build_qwen35_moe_fixture(&[
            (
                "blk.0.ffn_down_exps.weight",
                &[256, 4, 2],
                GgufTensorType::Q4K,
                payload,
            ),
            (
                "output_norm.weight",
                &[4],
                GgufTensorType::BF16,
                vec![0; 4 * 2],
            ),
        ]),
    )
    .unwrap();

    let gguf = parse_gguf(&input).unwrap();
    let output_ckpt = prepare_gguf_assets_in(
        &input,
        NativeGgufFamily::Qwen35Moe,
        &root.join("native-cache"),
    )
    .await
    .unwrap();
    let output = output_ckpt.asset_dir.clone();
    let preload = load_checkpoint_preload(&output_ckpt, false).unwrap();
    let params = preload.main;

    let weight = &params["model.layers.0.mlp.switch_mlp.down_proj.weight"];
    assert_eq!(weight.dtype().unwrap(), DType::Uint32);
    assert_eq!(weight.shape().unwrap().to_vec(), vec![2, 4, 32]);
    assert_eq!(
        unpack_lsb_codes(&weight.to_uint32().unwrap(), 4, 256),
        codes.iter().map(|&c| u32::from(c)).collect::<Vec<_>>()
    );
    let scales = &params["model.layers.0.mlp.switch_mlp.down_proj.scales"];
    assert_eq!(scales.dtype().unwrap(), DType::Uint8);
    assert_eq!(scales.shape().unwrap().to_vec(), vec![2, 4, 16]);
    // 8 packed rows, each one super-block's (sc, m) pairs.
    let want_scales: Vec<u8> = (0..8)
        .flat_map(|_| (0..8).flat_map(|j| [sc[j], m[j]]))
        .collect();
    assert_eq!(scales.to_uint8().unwrap(), want_scales);
    let biases = &params["model.layers.0.mlp.switch_mlp.down_proj.biases"];
    assert_eq!(biases.dtype().unwrap(), DType::Float16);
    assert_eq!(biases.shape().unwrap().to_vec(), vec![2, 4, 2]);
    assert_eq!(
        biases.to_uint16_native().unwrap()[..2],
        [
            half::f16::from_f32(0.5).to_bits(),
            half::f16::from_f32(-0.25).to_bits(),
        ]
    );

    let config: serde_json::Value =
        serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
    assert_eq!(
        config["quantization"]["language_model.model.layers.0.mlp.switch_mlp.down_proj"]["mode"],
        serde_json::json!("q4k")
    );

    // The repack is rank-agnostic: the source's own leading axis survives.
    let source = gguf
        .tensors
        .iter()
        .find(|tensor| tensor.name == "blk.0.ffn_down_exps.weight")
        .unwrap();
    assert_eq!(source.mlx_shape(), vec![2, 4, 256]);

    fs::remove_dir_all(root).ok();
}

/// Real-file oracle for `unsloth/Qwen-AgentWorld-35B-A3B-GGUF`
/// (`Qwen-AgentWorld-35B-A3B-UD-Q4_K_XL.gguf`).
///
/// Header only: every one of the 733 descriptors must map into the sparse
/// runtime namespace with no unmapped name, no collision, and no leftover
/// ggml infix; the synthesized config must carry every expert field the MoE
/// loader requires.
#[test]
#[ignore = "requires the official Qwen-AgentWorld-35B-A3B GGUF (MLX_TEST_QWEN35_MOE_GGUF)"]
fn real_qwen35_moe_descriptors_map_into_the_runtime_namespace() {
    let input = std::env::var("MLX_TEST_QWEN35_MOE_GGUF")
        .expect("set MLX_TEST_QWEN35_MOE_GGUF to the UD-Q4_K_XL checkpoint");
    let gguf = parse_gguf(Path::new(&input)).expect("real GGUF header must parse");
    assert!(
        is_qwen35_moe_main_gguf(&gguf.metadata),
        "the real checkpoint must carry the qwen35moe architecture tag"
    );
    assert_eq!(qwen35_inline_mtp_index(&gguf).unwrap(), None);

    validate_qwen35_standalone_geometry(&gguf.metadata)
        .expect("the real header must satisfy the standalone geometry gate");

    let mut mapped = std::collections::BTreeSet::new();
    for tensor in &gguf.tensors {
        let hf = gguf_name_to_hf_for_metadata(&tensor.name, &gguf.metadata)
            .unwrap_or_else(|| panic!("{} has no runtime mapping", tensor.name));
        assert!(
            mapped.insert(hf.clone()),
            "{hf} is produced by two source tensors"
        );
    }
    assert_eq!(mapped.len(), gguf.tensors.len());

    let mut expected = std::collections::BTreeSet::new();
    for name in [
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
    ] {
        expected.insert(name.to_string());
    }
    for layer in 0..gguf
        .metadata
        .get("qwen35moe.block_count")
        .and_then(GgufMetaValue::as_u64)
        .expect("block_count") as usize
    {
        let prefix = format!("model.layers.{layer}");
        for suffix in [
            "mlp.switch_mlp.gate_proj.weight",
            "mlp.switch_mlp.up_proj.weight",
            "mlp.switch_mlp.down_proj.weight",
            "mlp.gate.weight",
            "mlp.shared_expert_gate.weight",
            "mlp.shared_expert.gate_proj.weight",
            "mlp.shared_expert.up_proj.weight",
            "mlp.shared_expert.down_proj.weight",
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
        ] {
            expected.insert(format!("{prefix}.{suffix}"));
        }
        if (layer + 1) % 4 == 0 {
            for suffix in [
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
            ] {
                expected.insert(format!("{prefix}.{suffix}"));
            }
        } else {
            for suffix in [
                "linear_attn.in_proj_qkv.weight",
                "linear_attn.in_proj_z.weight",
                "linear_attn.in_proj_b.weight",
                "linear_attn.in_proj_a.weight",
                "linear_attn.conv1d.weight",
                "linear_attn.dt_bias",
                "linear_attn.A_log",
                "linear_attn.norm.weight",
                "linear_attn.out_proj.weight",
            ] {
                expected.insert(format!("{prefix}.{suffix}"));
            }
        }
    }
    assert_eq!(
        mapped, expected,
        "the rename table must cover the file exactly"
    );

    let config = extract_config(&gguf.metadata).unwrap();
    assert_eq!(config["model_type"], serde_json::json!("qwen3_5_moe"));
    assert_eq!(config["num_hidden_layers"], serde_json::json!(40));
    assert_eq!(config["hidden_size"], serde_json::json!(2048));
    assert_eq!(config["head_dim"], serde_json::json!(256));
    assert_eq!(config["num_attention_heads"], serde_json::json!(16));
    assert_eq!(config["num_key_value_heads"], serde_json::json!(2));
    assert_eq!(config["num_experts"], serde_json::json!(256));
    assert_eq!(config["num_experts_per_tok"], serde_json::json!(8));
    assert_eq!(config["moe_intermediate_size"], serde_json::json!(512));
    assert_eq!(
        config["shared_expert_intermediate_size"],
        serde_json::json!(512)
    );
    assert_eq!(config["linear_num_value_heads"], serde_json::json!(32));
    assert_eq!(config["linear_num_key_heads"], serde_json::json!(16));
    assert_eq!(config["linear_key_head_dim"], serde_json::json!(128));
    assert_eq!(config["linear_value_head_dim"], serde_json::json!(128));
    assert_eq!(config["linear_conv_kernel_dim"], serde_json::json!(4));
    assert_eq!(config["full_attention_interval"], serde_json::json!(4));
    assert_eq!(config["partial_rotary_factor"], serde_json::json!(0.25));
    assert_eq!(config["max_position_embeddings"], serde_json::json!(262144));
    assert_eq!(config["vocab_size"], serde_json::json!(248320));
}

/// Full direct import of the real checkpoint. Slow and only meaningful on
/// the machine that holds the file, hence `#[ignore]`.
#[tokio::test]
#[ignore = "requires the official Qwen-AgentWorld-35B-A3B GGUF (MLX_TEST_QWEN35_MOE_GGUF)"]
async fn real_qwen35_moe_gguf_prepares_assets_and_preload() {
    let input = PathBuf::from(
        std::env::var("MLX_TEST_QWEN35_MOE_GGUF")
            .expect("set MLX_TEST_QWEN35_MOE_GGUF to the UD-Q4_K_XL checkpoint"),
    );
    let cache_root = PathBuf::from(
        std::env::var("MLX_TEST_QWEN35_MOE_CACHE_ROOT")
            .expect("set MLX_TEST_QWEN35_MOE_CACHE_ROOT to a scratch directory"),
    );
    fs::create_dir_all(&cache_root).unwrap();

    let output_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::Qwen35Moe, &cache_root)
        .await
        .unwrap_or_else(|error| panic!("real checkpoint preparation failed: {}", error.reason));
    let output = output_ckpt.asset_dir.clone();

    let marker = fs::read_to_string(output.join(".complete")).unwrap();
    assert!(marker.contains(&format!(
        "layout={}\n",
        NativeGgufFamily::Qwen35Moe.layout()
    )));

    let config: serde_json::Value =
        serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
    assert_eq!(config["model_type"], serde_json::json!("qwen3_5_moe"));
    assert_eq!(config["qwen35_gguf_gdn_layout"], serde_json::json!("tiled"));
    assert_eq!(config["num_experts"], serde_json::json!(256));
    assert_eq!(
        config["quantization"]["language_model.model.layers.0.mlp.switch_mlp.gate_proj"]["mode"],
        serde_json::json!("q4k")
    );

    let gguf = parse_gguf(&input).unwrap();
    // The repack is rank-agnostic: an imported expert stack keeps the
    // source tensor's leading axes and only the innermost one changes to
    // the format's packed width.
    let packed_shape = |source: &str| -> Vec<i64> {
        let tensor = gguf
            .tensors
            .iter()
            .find(|tensor| tensor.name == source)
            .unwrap_or_else(|| panic!("{source} missing from the header"));
        let format = tensor.tensor_type.k_quant_format().expect("K-quant source");
        let mut shape = tensor.mlx_shape();
        let k = *shape.last().unwrap() as usize;
        *shape.last_mut().unwrap() = format.weight_cols(k) as i64;
        shape
    };

    let preload = load_checkpoint_preload(&output_ckpt, false).unwrap();
    let params = preload.main;
    let shape = |key: &str| {
        params
            .get(key)
            .unwrap_or_else(|| panic!("{key} missing from the GGUF preload"))
            .shape()
            .unwrap()
            .to_vec()
    };
    assert_eq!(
        shape("model.layers.0.mlp.switch_mlp.gate_proj.weight"),
        vec![256, 512, 256]
    );
    assert_eq!(
        shape("model.layers.0.mlp.switch_mlp.gate_proj.weight"),
        packed_shape("blk.0.ffn_gate_exps.weight")
    );
    assert_eq!(
        shape("model.layers.0.mlp.switch_mlp.down_proj.weight"),
        packed_shape("blk.0.ffn_down_exps.weight")
    );
    assert_eq!(
        shape("model.layers.0.mlp.gate.weight"),
        gguf.tensors
            .iter()
            .find(|tensor| tensor.name == "blk.0.ffn_gate_inp.weight")
            .unwrap()
            .mlx_shape()
    );
    // llama.cpp's bare `[hidden]` vector lands as the `Linear(hidden, 1)`
    // row the MoE block expects.
    assert_eq!(
        shape("model.layers.0.mlp.shared_expert_gate.weight"),
        vec![1, 2048]
    );
    assert_eq!(
        params["model.layers.0.mlp.switch_mlp.gate_proj.weight"]
            .dtype()
            .unwrap(),
        DType::Uint32
    );
    assert_eq!(
        params["model.layers.0.mlp.switch_mlp.gate_proj.scales"]
            .dtype()
            .unwrap(),
        DType::Uint8
    );
    assert_eq!(
        params["model.layers.0.mlp.switch_mlp.down_proj.scales"]
            .dtype()
            .unwrap(),
        DType::Uint8
    );
    assert!(params.contains_key("model.layers.3.self_attn.q_proj.weight"));
    assert!(params.contains_key("model.layers.0.linear_attn.A_log"));
}

#[test]
fn qwen35_exact_header_geometry_synthesizes_runtime_fields_and_layer_pattern() {
    let metadata = HashMap::from([
        (
            "general.architecture".to_string(),
            GgufMetaValue::String("qwen35".to_string()),
        ),
        ("qwen35.block_count".to_string(), GgufMetaValue::Uint32(65)),
        (
            "qwen35.attention.key_length".to_string(),
            GgufMetaValue::Uint32(256),
        ),
        (
            "qwen35.rope.dimension_count".to_string(),
            GgufMetaValue::Uint32(64),
        ),
        (
            "qwen35.ssm.state_size".to_string(),
            GgufMetaValue::Uint32(128),
        ),
        (
            "qwen35.ssm.inner_size".to_string(),
            GgufMetaValue::Uint32(6144),
        ),
        (
            "qwen35.ssm.time_step_rank".to_string(),
            GgufMetaValue::Uint32(48),
        ),
        (
            "qwen35.ssm.group_count".to_string(),
            GgufMetaValue::Uint32(16),
        ),
        (
            "qwen35.ssm.conv_kernel".to_string(),
            GgufMetaValue::Uint32(4),
        ),
        (
            "qwen35.full_attention_interval".to_string(),
            GgufMetaValue::Uint32(4),
        ),
        (
            "tokenizer.ggml.bos_token_id".to_string(),
            GgufMetaValue::Uint32(151643),
        ),
        (
            "tokenizer.ggml.eos_token_id".to_string(),
            GgufMetaValue::Uint32(151645),
        ),
    ]);

    validate_qwen35_standalone_geometry(&metadata).unwrap();
    let mut config = extract_config(&metadata).unwrap();
    apply_qwen35_inline_mtp_config(&mut config, Some(64));
    assert_eq!(config["num_hidden_layers"], serde_json::json!(64));
    assert_eq!(config["linear_num_value_heads"], serde_json::json!(48));
    assert_eq!(config["linear_num_key_heads"], serde_json::json!(16));
    assert_eq!(config["linear_key_head_dim"], serde_json::json!(128));
    assert_eq!(config["linear_value_head_dim"], serde_json::json!(128));
    assert_eq!(config["linear_conv_kernel_dim"], serde_json::json!(4));
    assert_eq!(config["full_attention_interval"], serde_json::json!(4));
    assert_eq!(config["partial_rotary_factor"], serde_json::json!(0.25));
    assert_eq!(config["bos_token_id"], serde_json::json!(151643));
    assert_eq!(config["eos_token_id"], serde_json::json!(151645));
    let layer_types = config["layer_types"].as_array().unwrap();
    assert_eq!(layer_types.len(), 64);
    assert_eq!(layer_types[0], serde_json::json!("linear_attention"));
    assert_eq!(layer_types[3], serde_json::json!("full_attention"));
    assert_eq!(layer_types[63], serde_json::json!("full_attention"));
}

#[test]
fn qwen35_standalone_geometry_fails_closed_when_missing_or_inconsistent() {
    let mut metadata = HashMap::from([
        (
            "general.architecture".to_string(),
            GgufMetaValue::String("qwen35".to_string()),
        ),
        (
            "qwen35.ssm.state_size".to_string(),
            GgufMetaValue::Uint32(128),
        ),
    ]);
    let missing = validate_qwen35_standalone_geometry(&metadata).unwrap_err();
    assert!(missing.reason.contains("qwen35.ssm.inner_size"));

    metadata.extend([
        (
            "qwen35.ssm.inner_size".to_string(),
            GgufMetaValue::Uint32(6145),
        ),
        (
            "qwen35.ssm.time_step_rank".to_string(),
            GgufMetaValue::Uint32(48),
        ),
        (
            "qwen35.ssm.group_count".to_string(),
            GgufMetaValue::Uint32(16),
        ),
        (
            "qwen35.ssm.conv_kernel".to_string(),
            GgufMetaValue::Uint32(4),
        ),
        (
            "qwen35.full_attention_interval".to_string(),
            GgufMetaValue::Uint32(4),
        ),
    ]);
    let inconsistent = validate_qwen35_standalone_geometry(&metadata).unwrap_err();
    assert!(inconsistent.reason.contains("ssm.inner_size=6145"));
    assert!(
        inconsistent
            .reason
            .contains("128) * ssm.time_step_rank (48) = 6144")
    );

    metadata.insert(
        "qwen35.ssm.inner_size".to_string(),
        GgufMetaValue::Uint32(6144),
    );
    metadata.remove("qwen35.ssm.time_step_rank");
    validate_qwen35_standalone_geometry(&metadata).unwrap();
    let config = extract_config(&metadata).unwrap();
    assert_eq!(config["linear_num_value_heads"], serde_json::json!(48));

    metadata.insert(
        "qwen35.ssm.inner_size".to_string(),
        GgufMetaValue::Uint32(6145),
    );
    let not_divisible = validate_qwen35_standalone_geometry(&metadata).unwrap_err();
    assert!(
        not_divisible
            .reason
            .contains("cannot derive the value-head count")
    );
    assert!(not_divisible.reason.contains("is not divisible"));
}

#[test]
fn native_gguf_cache_root_prefers_override_then_application_cache() {
    let override_root = PathBuf::from("/override");
    let xdg = PathBuf::from("/xdg");
    let home = PathBuf::from("/home/tester");
    let temp = PathBuf::from("/tmp/tester");
    assert_eq!(
        native_gguf_cache_candidates_from(
            Some(override_root.clone()),
            Some(xdg.clone()),
            Some(home.clone()),
            temp.clone(),
        ),
        vec![override_root]
    );
    assert_eq!(
        native_gguf_cache_candidates_from(None, Some(xdg), Some(home.clone()), temp.clone())[0],
        PathBuf::from("/xdg/mlx-node/native-gguf")
    );
    let without_xdg = native_gguf_cache_candidates_from(None, None, Some(home), temp.clone());
    #[cfg(target_os = "macos")]
    assert_eq!(
        without_xdg[0],
        PathBuf::from("/home/tester/Library/Caches/mlx-node/native-gguf")
    );
    #[cfg(not(target_os = "macos"))]
    assert_eq!(
        without_xdg[0],
        PathBuf::from("/home/tester/.cache/mlx-node/native-gguf")
    );
    assert_eq!(without_xdg.last(), Some(&temp.join("mlx-node/native-gguf")));
}

#[cfg(unix)]
#[tokio::test]
async fn qwen35_native_prepare_never_writes_beside_read_only_source() {
    use std::os::unix::fs::PermissionsExt;

    let root = std::env::temp_dir().join(format!(
        "mlx-node-qwen35-read-only-source-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let source = root.join("source");
    let cache_root = root.join("cache");
    fs::create_dir_all(&source).unwrap();
    fs::write(source.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
    let input = source.join("model.gguf");
    fs::write(
        &input,
        build_minimal_gguf(
            &[
                (
                    "general.architecture",
                    GgufMetaValue::String("qwen35".to_string()),
                ),
                ("qwen35.block_count", GgufMetaValue::Uint32(1)),
                ("qwen35.full_attention_interval", GgufMetaValue::Uint32(4)),
            ],
            &[("output_norm.weight", &[1], GgufTensorType::BF16, &[0, 0])],
        ),
    )
    .unwrap();
    fs::set_permissions(&source, fs::Permissions::from_mode(0o555)).unwrap();
    let prepared = prepare_qwen35_asset_dir_for_test(&input, &cache_root).await;
    fs::set_permissions(&source, fs::Permissions::from_mode(0o755)).unwrap();
    let output = prepared.unwrap();

    assert!(output.starts_with(cache_root.canonicalize().unwrap()));
    assert!(!source.join(".mlx-node-native").exists());
    assert!(output.join("gguf-source.json").is_file());
    assert!(!output.join("model.safetensors").exists());
    fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn qwen35_native_cache_tracks_source_asset_presence_and_contents() {
    let root = std::env::temp_dir().join(format!(
        "mlx-node-qwen35-assets-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();
    let input = root.join("model.gguf");
    fs::write(
        &input,
        build_minimal_gguf(
            &[
                (
                    "general.architecture",
                    GgufMetaValue::String("qwen35".to_string()),
                ),
                ("qwen35.block_count", GgufMetaValue::Uint32(1)),
                ("qwen35.ssm.state_size", GgufMetaValue::Uint32(2)),
                ("qwen35.ssm.inner_size", GgufMetaValue::Uint32(4)),
                ("qwen35.ssm.time_step_rank", GgufMetaValue::Uint32(2)),
                ("qwen35.ssm.group_count", GgufMetaValue::Uint32(1)),
                ("qwen35.ssm.conv_kernel", GgufMetaValue::Uint32(4)),
                ("qwen35.full_attention_interval", GgufMetaValue::Uint32(1)),
            ],
            &[("output_norm.weight", &[1], GgufTensorType::BF16, &[0, 0])],
        ),
    )
    .unwrap();
    let cache_root = root.join("native-cache");

    let standalone = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
        .await
        .unwrap();
    fs::write(
        root.join("config.json"),
        r#"{"model_type":"qwen3_5","asset_sentinel":1}"#,
    )
    .unwrap();
    let added = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
        .await
        .unwrap();
    fs::write(
        root.join("config.json"),
        r#"{"model_type":"qwen3_5","asset_sentinel":2}"#,
    )
    .unwrap();
    let edited_same_size = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
        .await
        .unwrap();

    assert_ne!(
        standalone, added,
        "adding config.json must change the cache key"
    );
    assert_ne!(
        added, edited_same_size,
        "same-size asset edits must change the key"
    );
    let config: serde_json::Value =
        serde_json::from_slice(&fs::read(edited_same_size.join("config.json")).unwrap()).unwrap();
    assert_eq!(config["asset_sentinel"], serde_json::json!(2));
    fs::remove_dir_all(root).ok();
}

fn install_post_plan_test_hook(input: &Path, hook: fn(&Path)) -> PathBuf {
    let input = input.canonicalize().unwrap();
    NATIVE_GGUF_POST_PLAN_TEST_HOOKS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(input.clone(), hook);
    input
}

fn remove_post_plan_test_hook(input: &Path) {
    NATIVE_GGUF_POST_PLAN_TEST_HOOKS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(input);
}

fn assert_no_completed_native_entries(cache_root: &Path) {
    let completed: Vec<PathBuf> = fs::read_dir(cache_root)
        .unwrap()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.join(".complete").is_file())
        .collect();
    assert!(
        completed.is_empty(),
        "planning race published completed entries: {completed:?}"
    );
}

#[tokio::test]
async fn qwen35_native_cache_rejects_config_change_during_import_planning() {
    fn replace_config(input: &Path) {
        let path = input.parent().unwrap().join("config.json");
        let mut config: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(config["asset_sentinel"], serde_json::json!(1));
        config["asset_sentinel"] = serde_json::json!(2);
        fs::write(path, serde_json::to_vec_pretty(&config).unwrap()).unwrap();
    }

    let root = std::env::temp_dir().join(format!(
        "mlx-node-qwen35-plan-config-race-{}",
        uuid::Uuid::new_v4()
    ));
    let source = root.join("source");
    let cache_root = root.join("cache");
    let fixture = write_import_fixture("qwen35-dense-tied", &source);
    let config_path = source.join("config.json");
    let mut config_a: serde_json::Value =
        serde_json::from_slice(&fs::read(&config_path).unwrap()).unwrap();
    config_a["asset_sentinel"] = serde_json::json!(1);
    fs::write(&config_path, serde_json::to_vec_pretty(&config_a).unwrap()).unwrap();
    let mut config_b = config_a.clone();
    config_b["asset_sentinel"] = serde_json::json!(2);
    assert_eq!(
        mlx_core::engine::checkpoint_source::t64_prefixes(&config_a),
        mlx_core::engine::checkpoint_source::t64_prefixes(&config_b),
        "the race fixture must not make check_asset_config reject the mismatch"
    );

    let hook_input = install_post_plan_test_hook(&fixture.main, replace_config);
    let outcome =
        prepare_gguf_assets_in(&fixture.main, NativeGgufFamily::Qwen35, &cache_root).await;
    remove_post_plan_test_hook(&hook_input);
    let error = match outcome {
        Ok(checkpoint) => {
            native_gguf_unlease_in_use(&checkpoint.asset_dir);
            fs::remove_dir_all(&root).ok();
            panic!("config replacement during planning must be rejected");
        }
        Err(error) => error,
    };
    assert!(
        error
            .reason
            .contains("changed during native import planning; retry the load"),
        "unexpected error: {}",
        error.reason
    );
    assert_no_completed_native_entries(&cache_root);
    let live_config: serde_json::Value =
        serde_json::from_slice(&fs::read(&config_path).unwrap()).unwrap();
    assert_eq!(live_config, config_b);

    let retried = prepare_gguf_assets_in(&fixture.main, NativeGgufFamily::Qwen35, &cache_root)
        .await
        .unwrap();
    retried.check_asset_config().unwrap();
    let cached_config: serde_json::Value =
        serde_json::from_slice(&fs::read(retried.asset_dir.join("config.json")).unwrap()).unwrap();
    assert_eq!(cached_config["asset_sentinel"], serde_json::json!(2));
    let asset_digest = qwen35_native_asset_digest(&source).unwrap();
    let marker = fs::read_to_string(retried.asset_dir.join(".complete")).unwrap();
    assert!(marker.contains(&format!("assets_sha256={asset_digest}\n")));
    native_gguf_unlease_in_use(&retried.asset_dir);
    fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn qwen35_native_cache_rejects_asset_set_change_during_import_planning() {
    fn add_generation_config(input: &Path) {
        fs::write(
            input.parent().unwrap().join("generation_config.json"),
            r#"{"eos_token_id":17}"#,
        )
        .unwrap();
    }

    let root = std::env::temp_dir().join(format!(
        "mlx-node-qwen35-plan-assets-race-{}",
        uuid::Uuid::new_v4()
    ));
    let source = root.join("source");
    let cache_root = root.join("cache");
    let fixture = write_import_fixture("qwen35-dense-tied", &source);
    assert!(!source.join("generation_config.json").exists());

    let hook_input = install_post_plan_test_hook(&fixture.main, add_generation_config);
    let outcome =
        prepare_gguf_assets_in(&fixture.main, NativeGgufFamily::Qwen35, &cache_root).await;
    remove_post_plan_test_hook(&hook_input);
    let error = match outcome {
        Ok(checkpoint) => {
            native_gguf_unlease_in_use(&checkpoint.asset_dir);
            fs::remove_dir_all(&root).ok();
            panic!("runtime asset discovery changes must be rejected");
        }
        Err(error) => error,
    };
    assert!(
        error
            .reason
            .contains("changed during native import planning; retry the load"),
        "unexpected error: {}",
        error.reason
    );
    assert_no_completed_native_entries(&cache_root);

    let retried = prepare_gguf_assets_in(&fixture.main, NativeGgufFamily::Qwen35, &cache_root)
        .await
        .unwrap();
    assert_eq!(
        fs::read(retried.asset_dir.join("generation_config.json")).unwrap(),
        br#"{"eos_token_id":17}"#
    );
    native_gguf_unlease_in_use(&retried.asset_dir);
    fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn qwen35_native_cache_key_separates_sanitized_source_name_collisions() {
    let root = std::env::temp_dir().join(format!(
        "mlx-node-qwen35-source-key-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
    let metadata = [
        (
            "general.architecture",
            GgufMetaValue::String("qwen35".to_string()),
        ),
        ("qwen35.block_count", GgufMetaValue::Uint32(1)),
        ("qwen35.full_attention_interval", GgufMetaValue::Uint32(4)),
    ];
    let left_input = root.join("model!.gguf");
    let right_input = root.join("model?.gguf");
    fs::write(
        &left_input,
        build_minimal_gguf(
            &metadata,
            &[("output_norm.weight", &[1], GgufTensorType::BF16, &[0, 0])],
        ),
    )
    .unwrap();
    fs::write(
        &right_input,
        build_minimal_gguf(
            &metadata,
            &[("output_norm.weight", &[1], GgufTensorType::BF16, &[1, 0])],
        ),
    )
    .unwrap();
    let shared_modified = fs::metadata(&left_input).unwrap().modified().unwrap();
    OpenOptions::new()
        .write(true)
        .open(&right_input)
        .unwrap()
        .set_times(fs::FileTimes::new().set_modified(shared_modified))
        .unwrap();
    assert_eq!(
        fs::metadata(&left_input).unwrap().len(),
        fs::metadata(&right_input).unwrap().len()
    );
    assert_eq!(
        fs::metadata(&left_input).unwrap().modified().unwrap(),
        fs::metadata(&right_input).unwrap().modified().unwrap()
    );
    let cache_root = root.join("native-cache");

    let left = prepare_qwen35_asset_dir_for_test(&left_input, &cache_root)
        .await
        .unwrap();
    let right = prepare_qwen35_asset_dir_for_test(&right_input, &cache_root)
        .await
        .unwrap();
    assert_ne!(
        left, right,
        "canonical source identity must participate in the key"
    );
    let left_marker = fs::read_to_string(left.join(".complete")).unwrap();
    let right_marker = fs::read_to_string(right.join(".complete")).unwrap();
    let source_line = |marker: &str| {
        marker
            .lines()
            .find(|line| line.starts_with("source_identity_sha256="))
            .unwrap()
            .to_string()
    };
    assert_ne!(source_line(&left_marker), source_line(&right_marker));
    fs::remove_dir_all(root).ok();
}

#[cfg(unix)]
#[tokio::test]
async fn qwen35_native_cache_detects_same_size_same_mtime_source_replacement() {
    let root = std::env::temp_dir().join(format!(
        "mlx-node-qwen35-source-replacement-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
    let metadata = [
        (
            "general.architecture",
            GgufMetaValue::String("qwen35".to_string()),
        ),
        ("qwen35.block_count", GgufMetaValue::Uint32(1)),
        ("qwen35.full_attention_interval", GgufMetaValue::Uint32(4)),
    ];
    let input = root.join("model.gguf");
    let replacement = root.join("replacement.gguf");
    fs::write(
        &input,
        build_minimal_gguf(
            &metadata,
            &[("output_norm.weight", &[1], GgufTensorType::BF16, &[0, 0])],
        ),
    )
    .unwrap();
    fs::write(
        &replacement,
        build_minimal_gguf(
            &metadata,
            &[("output_norm.weight", &[1], GgufTensorType::BF16, &[1, 0])],
        ),
    )
    .unwrap();
    let original_metadata = fs::metadata(&input).unwrap();
    let original_modified = original_metadata.modified().unwrap();
    let cache_root = root.join("native-cache");
    let original = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
        .await
        .unwrap();

    OpenOptions::new()
        .write(true)
        .open(&replacement)
        .unwrap()
        .set_times(fs::FileTimes::new().set_modified(original_modified))
        .unwrap();
    fs::rename(&replacement, &input).unwrap();
    let replacement_metadata = fs::metadata(&input).unwrap();
    assert_eq!(replacement_metadata.len(), original_metadata.len());
    assert_eq!(replacement_metadata.modified().unwrap(), original_modified);

    let replaced = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
        .await
        .unwrap();
    assert_ne!(
        original, replaced,
        "same-size/same-mtime replacement must not reuse the prior cache"
    );
    let original_marker = fs::read_to_string(original.join(".complete")).unwrap();
    let replaced_marker = fs::read_to_string(replaced.join(".complete")).unwrap();
    let source_identity = |marker: &str| {
        marker
            .lines()
            .find(|line| line.starts_with("source_identity_sha256="))
            .unwrap()
            .to_string()
    };
    assert_ne!(
        source_identity(&original_marker),
        source_identity(&replaced_marker)
    );
    fs::remove_dir_all(root).ok();
}

#[cfg(unix)]
#[test]
fn qwen35_native_cache_lock_serializes_separate_processes() {
    let root = std::env::temp_dir().join(format!(
        "mlx-node-qwen35-process-lock-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();
    let lock_path = root.join("cache.lock");
    let started_path = root.join("child.started");
    let acquired_path = root.join("child.acquired");
    let parent_lock = Qwen35NativeCacheLock::acquire(&lock_path).unwrap();

    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .arg("--exact")
        .arg("utils::gguf::tests::qwen35_native_cache_lock_child")
        .arg("--ignored")
        .env("MLX_NODE_QWEN35_LOCK_TEST_PATH", &lock_path)
        .env("MLX_NODE_QWEN35_LOCK_TEST_STARTED", &started_path)
        .env("MLX_NODE_QWEN35_LOCK_TEST_ACQUIRED", &acquired_path)
        .spawn()
        .unwrap();

    for _ in 0..500 {
        if started_path.is_file() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(started_path.is_file(), "child never reached the flock call");
    std::thread::sleep(std::time::Duration::from_millis(100));
    assert!(
        acquired_path.try_exists().is_ok_and(|exists| !exists),
        "child acquired the same cache-key lock while the parent still held it"
    );
    assert!(
        child.try_wait().unwrap().is_none(),
        "child exited instead of blocking on the parent lock"
    );

    drop(parent_lock);
    let status = child.wait().unwrap();
    assert!(status.success(), "lock-test child failed: {status}");
    assert!(acquired_path.is_file());
    fs::remove_dir_all(root).ok();
}

#[cfg(unix)]
#[test]
#[ignore = "helper process for qwen35_native_cache_lock_serializes_separate_processes"]
fn qwen35_native_cache_lock_child() {
    let lock_path = PathBuf::from(
        std::env::var_os("MLX_NODE_QWEN35_LOCK_TEST_PATH").expect("lock-test child path"),
    );
    let started_path = PathBuf::from(
        std::env::var_os("MLX_NODE_QWEN35_LOCK_TEST_STARTED")
            .expect("lock-test child started path"),
    );
    let acquired_path = PathBuf::from(
        std::env::var_os("MLX_NODE_QWEN35_LOCK_TEST_ACQUIRED")
            .expect("lock-test child acquired path"),
    );
    fs::write(started_path, b"started").unwrap();
    let _lock = Qwen35NativeCacheLock::acquire(&lock_path).unwrap();
    fs::write(acquired_path, b"acquired").unwrap();
}

#[test]
fn qwen35_without_nextn_keeps_full_synthesized_decoder_count() {
    let mut gguf = source_quant_fixture(&[("blk.1.attn_norm.weight", GgufTensorType::BF16)]);
    gguf.metadata.insert(
        "general.architecture".into(),
        GgufMetaValue::String("qwen35".into()),
    );
    gguf.metadata
        .insert("qwen35.block_count".into(), GgufMetaValue::Uint32(2));

    let mtp_index = qwen35_inline_mtp_index(&gguf).unwrap();
    assert_eq!(mtp_index, None);
    let mut config = extract_config(&gguf.metadata).unwrap();
    apply_qwen35_inline_mtp_config(&mut config, mtp_index);
    assert_eq!(config["num_hidden_layers"], serde_json::json!(2));
    assert!(config.get("mtp_num_hidden_layers").is_none());
    assert_eq!(
        gguf_name_to_hf_for_metadata("blk.1.attn_norm.weight", &gguf.metadata).as_deref(),
        Some("model.layers.1.input_layernorm.weight"),
        "the final non-MTP block must remain in the main decoder namespace"
    );
}

#[test]
fn incomplete_qwen35_inline_mtp_group_fails_before_conversion() {
    let mut gguf = source_quant_fixture(&[("blk.1.nextn.eh_proj.weight", GgufTensorType::BF16)]);
    gguf.metadata.insert(
        "general.architecture".into(),
        GgufMetaValue::String("qwen35".into()),
    );
    gguf.metadata
        .insert("qwen35.block_count".into(), GgufMetaValue::Uint32(2));

    let error = qwen35_inline_mtp_index(&gguf).unwrap_err();
    assert!(error.reason.contains("inline MTP block 1 is incomplete"));
    assert!(error.reason.contains("nextn.enorm.weight"));
}

#[test]
fn validated_qwen35_inline_mtp_witness_controls_final_block_remap() {
    let mut gguf = source_quant_fixture(&[
        ("blk.1.nextn.eh_proj.weight", GgufTensorType::BF16),
        ("blk.1.nextn.enorm.weight", GgufTensorType::BF16),
        ("blk.1.nextn.hnorm.weight", GgufTensorType::BF16),
        ("blk.1.nextn.shared_head_norm.weight", GgufTensorType::BF16),
        ("blk.1.attn_norm.weight", GgufTensorType::BF16),
    ]);
    gguf.metadata.insert(
        "general.architecture".into(),
        GgufMetaValue::String("qwen35".into()),
    );
    gguf.metadata
        .insert("qwen35.block_count".into(), GgufMetaValue::Uint32(2));

    let mtp_index = qwen35_inline_mtp_index(&gguf).unwrap().unwrap();
    gguf.metadata.insert(
        QWEN35_INLINE_MTP_INDEX_METADATA.into(),
        GgufMetaValue::Uint64(mtp_index),
    );
    assert_eq!(
        gguf_name_to_hf_for_metadata("blk.1.nextn.eh_proj.weight", &gguf.metadata).as_deref(),
        Some("mtp.fc.weight")
    );
    assert_eq!(
        gguf_name_to_hf_for_metadata("blk.1.attn_norm.weight", &gguf.metadata).as_deref(),
        Some("mtp.layers.0.input_layernorm.weight")
    );
}

#[test]
fn test_parse_gguf_with_f32_tensor() {
    // 2x3 F32 tensor = 24 bytes
    let tensor_data: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();

    // GGUF dims are reversed: for a [2, 3] MLX shape, GGUF stores [3, 2]
    let data = build_minimal_gguf(
        &[],
        &[("test.weight", &[3, 2], GgufTensorType::F32, &tensor_data)],
    );

    let tmp = std::env::temp_dir().join("test_f32_tensor.gguf");
    fs::write(&tmp, &data).unwrap();

    let gguf = parse_gguf(&tmp).unwrap();
    assert_eq!(gguf.tensors.len(), 1);
    assert_eq!(gguf.tensors[0].name, "test.weight");
    assert_eq!(gguf.tensors[0].tensor_type, GgufTensorType::F32);
    // MLX shape should be reversed
    assert_eq!(gguf.tensors[0].mlx_shape(), vec![2, 3]);

    let weights = load_gguf_tensors(&tmp, &gguf, GgufLoadOptions::default()).unwrap();
    assert_eq!(weights.len(), 1);

    let arr = weights.get("test.weight").unwrap();
    assert_eq!(arr.ndim().unwrap(), 2);
    assert_eq!(arr.size().unwrap(), 6);
    assert_eq!(arr.shape_at(0).unwrap(), 2);
    assert_eq!(arr.shape_at(1).unwrap(), 3);

    let values = arr.to_float32().unwrap();
    let values_vec: Vec<f32> = values.iter().copied().collect();
    assert_eq!(values_vec, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    fs::remove_file(&tmp).ok();
}

fn pack_q6k_block(q: &[i8; 256], scales: &[i8; 16], d: f32) -> [u8; 210] {
    let mut block = [0u8; 210];
    for (value_idx, &signed) in q.iter().enumerate() {
        assert!((-32..=31).contains(&signed));
        let encoded = (i32::from(signed) + 32) as u8;
        let group32 = value_idx / 32;
        let lane = value_idx % 32;
        let group_in_half = group32 % 4;
        let ql_index = (group32 / 4) * 64 + (group_in_half % 2) * 32 + lane;
        let ql_shift = (group_in_half / 2) * 4;
        block[ql_index] |= (encoded & 0x0f) << ql_shift;

        let qh_index = 128 + (group32 / 4) * 32 + lane;
        let qh_shift = group_in_half * 2;
        block[qh_index] |= ((encoded >> 4) & 0x03) << qh_shift;
    }
    for (i, &scale) in scales.iter().enumerate() {
        block[192 + i] = scale as u8;
    }
    block[208..210].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
    block
}

/// Inverse of `gguf_kquant::get_scale_min_k4` (:173): pack eight 6-bit
/// `(sc, m)` pairs into the 12 bytes ggml stores them in. `j < 4` lands the
/// whole 6-bit value in the low six bits of one byte; `j >= 4` splits it into
/// a low nibble and a two-bit field stolen from the top of an earlier byte.
fn pack_scales_min_k4(sc: &[u8; 8], m: &[u8; 8]) -> [u8; 12] {
    let mut q = [0u8; 12];
    for j in 0..4 {
        q[j] |= sc[j] & 63;
        q[j + 4] |= m[j] & 63;
    }
    for j in 4..8 {
        q[j + 4] |= (sc[j] & 0x0f) | ((m[j] & 0x0f) << 4);
        q[j - 4] |= ((sc[j] >> 4) & 0x03) << 6;
        q[j] |= ((m[j] >> 4) & 0x03) << 6;
    }
    q
}

/// Inverse of `gguf_kquant::q4k_code` (:276): lay 256 four-bit codes into a
/// Q4_K super-block. Byte `bi` of `qs` holds the low nibble of value
/// `64*(bi/32)+(bi%32)` and the high nibble of that value plus 32.
fn pack_q4k_block(codes: &[u8; 256], sc: &[u8; 8], m: &[u8; 8], d: f32, dmin: f32) -> [u8; 144] {
    let mut block = [0u8; 144];
    block[0..2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
    block[2..4].copy_from_slice(&half::f16::from_f32(dmin).to_bits().to_le_bytes());
    block[4..16].copy_from_slice(&pack_scales_min_k4(sc, m));
    for bi in 0..128 {
        let half = bi / 32;
        let lane = bi % 32;
        let lo = codes[64 * half + lane] & 0x0f;
        let hi = codes[64 * half + 32 + lane] & 0x0f;
        block[16 + bi] = lo | (hi << 4);
    }
    block
}

/// Inverse of `gguf_kquant::q5k_code` (:288): Q4_K's low-nibble layout plus a
/// fifth bit plane in `qh`, indexed by lane with bit `2*(v/64) + (v%64>=32)`.
fn pack_q5k_block(codes: &[u8; 256], sc: &[u8; 8], m: &[u8; 8], d: f32, dmin: f32) -> [u8; 176] {
    let mut block = [0u8; 176];
    block[0..2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
    block[2..4].copy_from_slice(&half::f16::from_f32(dmin).to_bits().to_le_bytes());
    block[4..16].copy_from_slice(&pack_scales_min_k4(sc, m));
    for (v, &code) in codes.iter().enumerate() {
        let lane = v % 32;
        let bit = 2 * (v / 64) + usize::from(v % 64 >= 32);
        block[16 + lane] |= ((code >> 4) & 1) << bit;
    }
    for bi in 0..128 {
        let half = bi / 32;
        let lane = bi % 32;
        let lo = codes[64 * half + lane] & 0x0f;
        let hi = codes[64 * half + 32 + lane] & 0x0f;
        block[48 + bi] = lo | (hi << 4);
    }
    block
}

/// Recover `count` codes from MLX's LSB-first `bits`-wide `.weight` stream —
/// the inverse of `gguf_kquant::BitPacker`. Codes straddle uint32 words for
/// bits 5 and 6, so a bit cursor is required; `packed |= code << (i*bits)`
/// would only unpack the 4-bit case.
fn unpack_lsb_codes(weight: &[u32], bits: usize, count: usize) -> Vec<u32> {
    let mask = (1u64 << bits) - 1;
    let mut codes = Vec::with_capacity(count);
    let mut acc = 0u64;
    let mut nbits = 0u32;
    let mut wi = 0usize;
    for _ in 0..count {
        while nbits < bits as u32 {
            acc |= u64::from(weight[wi]) << nbits;
            wi += 1;
            nbits += 32;
        }
        codes.push((acc & mask) as u32);
        acc >>= bits;
        nbits -= bits as u32;
    }
    codes
}

/// Import a single hand-built K-quant super-block through the production
/// loader with the K-quant import on, returning its `.weight`/`.scales`/
/// `.biases` triple.
fn load_single_kquant_block(ty: GgufTensorType, block: &[u8]) -> HashMap<String, MxArray> {
    let data = build_minimal_gguf(&[], &[("blk.0.ffn_down.weight", &[256, 1], ty, block)]);
    let tmp = std::env::temp_dir().join(format!(
        "mlx-node-kquant-roundtrip-{}-{}.gguf",
        ty.name(),
        std::process::id()
    ));
    fs::write(&tmp, data).unwrap();
    let gguf = parse_gguf(&tmp).unwrap();
    let weights = load_gguf_tensors(
        &tmp,
        &gguf,
        GgufLoadOptions {
            verbose: false,
            import_k_quants: true,
        },
    )
    .unwrap();
    fs::remove_file(&tmp).ok();
    weights
}

/// Hand-build one ggml `block_q5_1`: f16 `d`, f16 `m`, 4 high-bit bytes,
/// 16 nibble bytes — the layout Unsloth's UD recipes put the expert down
/// projections in.
fn pack_q5_1_block(codes: &[u8; 32], d: f32, m: f32) -> [u8; 24] {
    let mut block = [0u8; 24];
    block[0..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
    block[2..4].copy_from_slice(&half::f16::from_f32(m).to_le_bytes());
    let mut qh = 0u32;
    for j in 0..16 {
        assert!(codes[j] < 32 && codes[j + 16] < 32, "5-bit codes only");
        // Low nibble of `qs[j]` holds value `j`, its high nibble value
        // `j + 16`; the fifth bit of each lives in `qh` at the same index.
        block[8 + j] = (codes[j] & 0x0F) | ((codes[j + 16] & 0x0F) << 4);
        qh |= u32::from((codes[j] >> 4) & 1) << j;
        qh |= u32::from((codes[j + 16] >> 4) & 1) << (j + 16);
    }
    block[4..8].copy_from_slice(&qh.to_le_bytes());
    block
}

/// A Q5_1 block repacks losslessly: the 5-bit codes survive value-for-value
/// in MLX's LSB-first stream and `d`/`m` become the affine scale/bias, so
/// MLX's affine dequantize at (group 32, 5 bits) reproduces `d*q + m`
/// exactly.
#[test]
fn q5_1_import_round_trips_codes_scales_biases_and_values() {
    let mut codes = [0u8; 32];
    for (v, code) in codes.iter_mut().enumerate() {
        // Spans both nibble halves and both `qh` bit ranges, so a
        // half-swap or a missing fifth bit cannot pass.
        *code = ((v as u32 * 7 + 3) % 32) as u8;
    }
    let block = pack_q5_1_block(&codes, 0.5, -0.25);
    // 256 values is eight 32-value blocks, each a whole number of words.
    let payload: Vec<u8> = (0..8).flat_map(|_| block.iter().copied()).collect();
    let weights = load_single_kquant_block(GgufTensorType::Q5_1, &payload);

    let weight = weights.get("blk.0.ffn_down.weight").expect("packed weight");
    assert_eq!(weight.dtype().unwrap(), DType::Uint32);
    // 256 values at 5 bits = 40 uint32 words.
    assert_eq!(weight.shape().unwrap().to_vec(), vec![1, 40]);
    let packed: Vec<u32> = weight.to_uint32().unwrap().iter().copied().collect();
    let want_codes: Vec<u32> = (0..8)
        .flat_map(|_| codes.iter().map(|&c| u32::from(c)))
        .collect();
    assert_eq!(unpack_lsb_codes(&packed, 5, 256), want_codes);

    let scales = weights.get("blk.0.ffn_down.scales").expect("scales");
    assert_eq!(scales.dtype().unwrap(), DType::Float16);
    assert_eq!(scales.shape().unwrap().to_vec(), vec![1, 8]);
    assert_eq!(
        scales.to_uint16_native().unwrap(),
        vec![half::f16::from_f32(0.5).to_bits(); 8]
    );
    // Q5_1 stores a real per-block minimum, so its group keeps a `.biases`
    // companion (unlike the symmetric Q4_0/Q8_0 forms).
    let biases = weights.get("blk.0.ffn_down.biases").expect("biases");
    assert_eq!(biases.dtype().unwrap(), DType::Float16);
    assert_eq!(
        biases.to_uint16_native().unwrap(),
        vec![half::f16::from_f32(-0.25).to_bits(); 8]
    );

    // The value contract: MLX's own affine dequantize must reproduce
    // `d * q + m` for every code, which is what makes this repack
    // lossless rather than an approximation.
    let dequantized = dequantize_affine(
        &weights["blk.0.ffn_down.weight"],
        &weights["blk.0.ffn_down.scales"],
        &weights["blk.0.ffn_down.biases"],
        5,
        32,
    );
    let want: Vec<f32> = (0..8)
        .flat_map(|_| {
            let d = half::f16::from_f32(0.5).to_f32();
            let m = half::f16::from_f32(-0.25).to_f32();
            codes.iter().map(move |&q| d * f32::from(q) + m)
        })
        .collect();
    assert_eq!(dequantized, want);
}

/// Dequantize an MLX affine group through the same FFI the loaders use.
fn dequantize_affine(
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
    bits: u32,
    group_size: usize,
) -> Vec<f32> {
    let mode = std::ffi::CString::new("affine").unwrap();
    let handle = unsafe {
        mlx_sys::mlx_dequantize(
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases.as_raw_ptr(),
            group_size as i32,
            bits as i32,
            -1,
            mode.as_ptr(),
        )
    };
    assert!(!handle.is_null(), "affine dequantize failed");
    let array = MxArray::from_handle(handle, "q5_1_dequant").unwrap();
    array.eval();
    array.to_float32().unwrap().to_vec()
}

/// llama.cpp's sparse Gemma4 names map onto the router/expert namespace the
/// loader reads, including the two `.scale` buffers whose HF names are not
/// an infix rewrite of their GGUF ones.
#[test]
fn gemma4_sparse_rename_table_covers_router_and_expert_stacks() {
    let metadata = HashMap::from([(
        "general.architecture".to_string(),
        GgufMetaValue::String("gemma4".to_string()),
    )]);

    for (gguf_name, hf) in [
        (
            "blk.0.ffn_gate_inp.weight",
            "model.layers.0.router.proj.weight",
        ),
        ("blk.0.ffn_gate_inp.scale", "model.layers.0.router.scale"),
        (
            "blk.0.ffn_down_exps.scale",
            "model.layers.0.router.per_expert_scale",
        ),
        (
            "blk.0.ffn_gate_up_exps.weight",
            "model.layers.0.experts.gate_up_proj.weight",
        ),
        (
            "blk.0.ffn_gate_up_exps.scales",
            "model.layers.0.experts.gate_up_proj.scales",
        ),
        (
            "blk.0.ffn_down_exps.weight",
            "model.layers.0.experts.down_proj.weight",
        ),
        // The `.scales` sidecar shares its prefix with the `.scale`
        // buffer, so the buffer's rule must not touch it.
        (
            "blk.0.ffn_down_exps.scales",
            "model.layers.0.experts.down_proj.scales",
        ),
        (
            "blk.0.ffn_down_exps.biases",
            "model.layers.0.experts.down_proj.biases",
        ),
        // The dense Gemma4 projections keep their existing mapping.
        (
            "blk.0.ffn_gate.weight",
            "model.layers.0.mlp.gate_proj.weight",
        ),
        (
            "blk.0.ffn_down.weight",
            "model.layers.0.mlp.down_proj.weight",
        ),
    ] {
        assert_eq!(
            gguf_name_to_hf_for_metadata(gguf_name, &metadata).as_deref(),
            Some(hf),
            "{gguf_name} must map to {hf}"
        );
    }
}

/// A 3-D Q5_1 expert stack becomes an affine 5-bit group in the written
/// quantization metadata, and the loader's affine switch builder accepts
/// that group at the real ggml geometry (group 32, 5 bits).
#[test]
fn q5_1_expert_stack_publishes_affine_five_bit_metadata_the_loader_accepts() {
    let mut gguf = source_quant_fixture(&[
        ("blk.0.ffn_down_exps.weight", GgufTensorType::Q5_1),
        // The real UD recipe mixes formats, which is what makes the writer
        // spell out an entry per tensor instead of one top-level triple.
        ("blk.0.ffn_gate_up_exps.weight", GgufTensorType::Q4K),
        ("blk.1.ffn_down_exps.weight", GgufTensorType::Q8_0),
    ]);
    gguf.metadata.insert(
        "general.architecture".into(),
        GgufMetaValue::String("gemma4".into()),
    );
    gguf.metadata
        .insert("gemma4.expert_count".into(), GgufMetaValue::Uint32(2));

    let quant = preserved_source_quantization(&gguf, true, &std::collections::BTreeSet::new())
        .unwrap()
        .expect("a Q5_1 tensor must publish a quantization block");
    let entry = &quant["language_model.model.layers.0.experts.down_proj"];
    assert_eq!(entry["bits"], serde_json::json!(5));
    assert_eq!(entry["group_size"], serde_json::json!(32));
    assert_eq!(entry["mode"], serde_json::json!("affine"));
    assert!(
        entry.get(SYMMETRIC_ZERO_POINT_KEY).is_none(),
        "Q5_1 stores a real per-block minimum; it is not symmetric"
    );

    let (_, _, _, per_layer) =
        mlx_core::models::quant_dispatch::parse_quant_settings(Some(&quant), 4, 64)
            .expect("the published block must parse");
    let plq = per_layer["layers.0.experts.down_proj"];
    assert_eq!(plq.bits, 5);
    assert_eq!(plq.group_size, 32);
    assert_eq!(
        plq.mode,
        mlx_core::models::quant_dispatch::PerLayerMode::Affine
    );

    // Real ggml geometry: K = 256 → 5-bit codes pack into 40 words.
    let mut params: HashMap<String, MxArray> = HashMap::new();
    params.insert(
        "layers.0.experts.down_proj.weight".to_string(),
        MxArray::from_uint32(&[0u32; 2 * 4 * 40], &[2, 4, 40]).expect("packed experts"),
    );
    params.insert(
        "layers.0.experts.down_proj.scales".to_string(),
        MxArray::from_float16(&[half::f16::from_f32(0.5).to_bits(); 2 * 4 * 8], &[2, 4, 8])
            .expect("expert scales"),
    );
    params.insert(
        "layers.0.experts.down_proj.biases".to_string(),
        MxArray::from_float16(&[half::f16::from_f32(-0.25).to_bits(); 2 * 4], &[2, 4, 1])
            .expect("expert biases"),
    );
    // The guards the Gemma4 loader runs before its switch builders must all
    // accept the group the importer wrote: float sidecars for an affine
    // mode, and a `.biases` companion (affine dequantize requires one).
    mlx_core::models::quant_dispatch::ensure_kquant_storage_resolves_kquant(
        &params,
        "layers.0.experts.down_proj",
        plq.mode,
        "gemma4",
    )
    .expect("float-only affine sidecars must not read as K-quant storage");
    mlx_core::models::quant_dispatch::ensure_affine_biases_present(
        &params,
        "layers.0.experts.down_proj",
        plq.mode,
        "gemma4",
    )
    .expect("Q5_1 keeps its stored minimum as the group's .biases");
    let built = mlx_core::models::gemma4::quantized_linear::try_build_quantized_switch_linear(
        &params,
        "layers.0.experts.down_proj",
        plq.group_size,
        plq.bits,
    );
    assert!(
        built.is_some(),
        "an affine 5-bit expert stack must build through the Gemma4 switch builder"
    );
}

/// Real-file oracle for `unsloth/gemma-4-26B-A4B-it-GGUF`
/// (`gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`): the sparse Gemma4 header must map
/// into the router/expert namespace with nothing left behind.
#[test]
#[ignore = "requires the official Gemma4 26B-A4B GGUF (MLX_TEST_GEMMA4_SPARSE_GGUF)"]
fn real_gemma4_sparse_descriptors_map_into_the_runtime_namespace() {
    let input = std::env::var("MLX_TEST_GEMMA4_SPARSE_GGUF")
        .expect("set MLX_TEST_GEMMA4_SPARSE_GGUF to the UD-Q4_K_XL checkpoint");
    let gguf = parse_gguf(Path::new(&input)).expect("real GGUF header must parse");

    let mut mapped = std::collections::BTreeSet::new();
    for tensor in &gguf.tensors {
        let Some(hf) = gguf_name_to_hf_for_metadata(&tensor.name, &gguf.metadata) else {
            continue;
        };
        assert!(
            mapped.insert(hf.clone()),
            "{hf} is produced by two source tensors"
        );
    }
    // Only the derived RoPE frequency table is dropped.
    assert_eq!(mapped.len(), gguf.tensors.len() - 1);

    let block_count = gguf
        .metadata
        .get("gemma4.block_count")
        .and_then(GgufMetaValue::as_u64)
        .expect("block_count") as usize;
    for layer in 0..block_count {
        let prefix = format!("model.layers.{layer}");
        for suffix in [
            "router.proj.weight",
            "router.scale",
            "router.per_expert_scale",
            "experts.gate_up_proj.weight",
            "experts.down_proj.weight",
            "pre_feedforward_layernorm_2.weight",
            "post_feedforward_layernorm_1.weight",
            "post_feedforward_layernorm_2.weight",
        ] {
            assert!(
                mapped.contains(&format!("{prefix}.{suffix}")),
                "{prefix}.{suffix} missing from the mapped namespace"
            );
        }
    }
    for hf in &mapped {
        assert!(
            !hf.contains("_exps")
                && !hf.contains("ffn_gate_inp")
                && !hf.contains("pre_ffw_norm")
                && !hf.contains("post_ffw_norm")
                && !hf.contains("blk."),
            "{hf} still carries a ggml-only name"
        );
    }
    for name in [
        "model.embed_tokens.weight",
        "model.norm.weight",
        "model.layers.0.router.proj.weight",
        "model.layers.29.experts.down_proj.weight",
    ] {
        assert!(
            mapped.contains(name),
            "{name} missing from the mapped namespace"
        );
    }

    // A quantized source tensor's sidecars are derived at import time
    // (`{prefix}.scales`, plus `.biases` for the asymmetric formats) and
    // then renamed by the same table as its `.weight`. A rule that moves
    // the `.scale` buffer but not those (or vice versa) strands the packed
    // weight, and the failure is silent until load.
    for tensor in &gguf.tensors {
        if !tensor.tensor_type.is_quantized() {
            continue;
        }
        let Some(source_prefix) = tensor.name.strip_suffix(".weight") else {
            continue;
        };
        let mapped = gguf_name_to_hf_for_metadata(&tensor.name, &gguf.metadata)
            .expect("a quantized tensor must map");
        let mapped_prefix = mapped.strip_suffix(".weight").unwrap_or(&mapped);
        for suffix in [".scales", ".biases"] {
            let derived = format!("{source_prefix}{suffix}");
            let Some(renamed) = gguf_name_to_hf_for_metadata(&derived, &gguf.metadata) else {
                continue;
            };
            assert_eq!(
                renamed,
                format!("{mapped_prefix}{suffix}"),
                "derived sidecar '{derived}' must follow its packed weight"
            );
        }
    }
}

#[test]
fn q4k_import_round_trips_known_codes_scales_and_biases_bit_exact() {
    // Known-answer round-trip: hand-build a super-block, then assert the
    // repacked arrays reproduce the exact codes and scale bit patterns fed
    // in — independent of the repacker that produced them. Codes vary with
    // the super-block half so a low/high nibble swap cannot pass.
    let mut codes = [0u8; 256];
    for (v, c) in codes.iter_mut().enumerate() {
        *c = ((v + 3 * (v / 32)) % 16) as u8;
    }
    let mut sc = [0u8; 8];
    let mut m = [0u8; 8];
    for j in 0..8 {
        sc[j] = ((3 * j + 7) & 63) as u8; // exercises the j>=4 split field
        m[j] = ((61 - 5 * j) & 63) as u8;
    }
    let block = pack_q4k_block(&codes, &sc, &m, 0.5, -0.25);
    let weights = load_single_kquant_block(GgufTensorType::Q4K, &block);

    let weight = weights.get("blk.0.ffn_down.weight").unwrap();
    assert_eq!(weight.dtype().unwrap(), DType::Uint32);
    let packed: Vec<u32> = weight.to_uint32().unwrap().iter().copied().collect();
    assert_eq!(
        unpack_lsb_codes(&packed, 4, 256),
        codes.iter().map(|&c| u32::from(c)).collect::<Vec<_>>()
    );

    let scales = weights.get("blk.0.ffn_down.scales").unwrap();
    assert_eq!(scales.dtype().unwrap(), DType::Uint8);
    let want_scales: Vec<u8> = (0..8).flat_map(|j| [sc[j], m[j]]).collect();
    assert_eq!(scales.to_uint8().unwrap(), want_scales);

    let biases = weights.get("blk.0.ffn_down.biases").unwrap();
    assert_eq!(biases.dtype().unwrap(), DType::Float16);
    assert_eq!(
        biases.to_uint16_native().unwrap(),
        vec![
            half::f16::from_f32(0.5).to_bits(),
            half::f16::from_f32(-0.25).to_bits(),
        ]
    );
}

#[test]
fn q5k_import_round_trips_known_codes_scales_and_biases_bit_exact() {
    // Same known-answer round-trip for Q5_K. Codes span the full 5-bit range
    // so the `qh` fifth-bit plane is exercised, not just the `qs` nibbles.
    let mut codes = [0u8; 256];
    for (v, c) in codes.iter_mut().enumerate() {
        *c = ((v + 3 * (v / 32)) % 32) as u8;
    }
    let mut sc = [0u8; 8];
    let mut m = [0u8; 8];
    for j in 0..8 {
        sc[j] = ((5 * j + 9) & 63) as u8;
        m[j] = ((58 - 4 * j) & 63) as u8;
    }
    let block = pack_q5k_block(&codes, &sc, &m, 0.125, -0.75);
    let weights = load_single_kquant_block(GgufTensorType::Q5K, &block);

    let weight = weights.get("blk.0.ffn_down.weight").unwrap();
    assert_eq!(weight.dtype().unwrap(), DType::Uint32);
    let packed: Vec<u32> = weight.to_uint32().unwrap().iter().copied().collect();
    assert_eq!(
        unpack_lsb_codes(&packed, 5, 256),
        codes.iter().map(|&c| u32::from(c)).collect::<Vec<_>>()
    );

    let scales = weights.get("blk.0.ffn_down.scales").unwrap();
    assert_eq!(scales.dtype().unwrap(), DType::Uint8);
    let want_scales: Vec<u8> = (0..8).flat_map(|j| [sc[j], m[j]]).collect();
    assert_eq!(scales.to_uint8().unwrap(), want_scales);

    let biases = weights.get("blk.0.ffn_down.biases").unwrap();
    assert_eq!(biases.dtype().unwrap(), DType::Float16);
    assert_eq!(
        biases.to_uint16_native().unwrap(),
        vec![
            half::f16::from_f32(0.125).to_bits(),
            half::f16::from_f32(-0.75).to_bits(),
        ]
    );
}

#[test]
fn q6k_import_round_trips_known_codes_scales_and_biases_bit_exact() {
    // Q6_K keeps ggml's signed sub-scales, so `.scales` stays int8 and the
    // packed code is the ggml value plus 32. Assert the codes survive the
    // ql/qh de-swizzle and the signed scales keep their sign.
    let mut q = [0i8; 256];
    for (v, val) in q.iter_mut().enumerate() {
        *val = (((v + 3 * (v / 16)) % 64) as i32 - 32) as i8;
    }
    let mut scales = [0i8; 16];
    for (j, s) in scales.iter_mut().enumerate() {
        *s = (j as i32 * 4 - 30) as i8;
    }
    let block = pack_q6k_block(&q, &scales, 0.375);
    let weights = load_single_kquant_block(GgufTensorType::Q6K, &block);

    let weight = weights.get("blk.0.ffn_down.weight").unwrap();
    assert_eq!(weight.dtype().unwrap(), DType::Uint32);
    let packed: Vec<u32> = weight.to_uint32().unwrap().iter().copied().collect();
    assert_eq!(
        unpack_lsb_codes(&packed, 6, 256),
        q.iter()
            .map(|&c| (i32::from(c) + 32) as u32)
            .collect::<Vec<_>>()
    );

    let got_scales = weights.get("blk.0.ffn_down.scales").unwrap();
    assert_eq!(got_scales.dtype().unwrap(), DType::Int8);
    assert_eq!(got_scales.to_int8().unwrap(), scales.to_vec());

    let biases = weights.get("blk.0.ffn_down.biases").unwrap();
    assert_eq!(biases.dtype().unwrap(), DType::Float16);
    assert_eq!(
        biases.to_uint16_native().unwrap(),
        vec![half::f16::from_f32(0.375).to_bits()]
    );
}

#[test]
fn gemma4_q6k_token_embedding_dequantizes_to_bf16() {
    let mut q = [0i8; 256];
    for (i, value) in q.iter_mut().enumerate() {
        *value = (i as i32 % 64 - 32) as i8;
    }
    let mut scales = [0i8; 16];
    for (i, scale) in scales.iter_mut().enumerate() {
        *scale = i as i8 - 8;
    }
    let block = pack_q6k_block(&q, &scales, 0.5);
    let data = build_minimal_gguf(
        &[(
            "general.architecture",
            GgufMetaValue::String("gemma4".to_string()),
        )],
        &[("token_embd.weight", &[256, 1], GgufTensorType::Q6K, &block)],
    );
    let tmp = std::env::temp_dir().join(format!(
        "mlx-node-gemma4-q6k-{}-{}.gguf",
        std::process::id(),
        std::thread::current().name().unwrap_or("test")
    ));
    fs::write(&tmp, data).unwrap();

    let gguf = parse_gguf(&tmp).unwrap();
    assert_eq!(gguf.tensors[0].tensor_type, GgufTensorType::Q6K);
    assert_eq!(gguf.tensors[0].data_size().unwrap(), 210);
    let weights = load_gguf_tensors(&tmp, &gguf, GgufLoadOptions::default()).unwrap();
    let embedding = weights.get("token_embd.weight").unwrap();
    assert_eq!(embedding.dtype().unwrap(), DType::BFloat16);
    assert_eq!(embedding.shape().unwrap().as_ref(), &[1, 256]);
    let got = embedding.to_float32().unwrap();
    for i in 0..256 {
        let exact = 0.5 * f32::from(scales[i / 16]) * f32::from(q[i]);
        let expected = half::bf16::from_f32(exact).to_f32();
        assert_eq!(got[i], expected, "Q6_K mismatch at value {i}");
    }

    fs::remove_file(&tmp).ok();
}

#[test]
fn q6k_rejects_non_gemma_embedding_position() {
    let block = pack_q6k_block(&[0; 256], &[1; 16], 1.0);
    let data = build_minimal_gguf(
        &[(
            "general.architecture",
            GgufMetaValue::String("gemma4".to_string()),
        )],
        &[(
            "blk.0.attn_q.weight",
            &[256, 1],
            GgufTensorType::Q6K,
            &block,
        )],
    );
    let tmp =
        std::env::temp_dir().join(format!("mlx-node-invalid-q6k-{}.gguf", std::process::id()));
    fs::write(&tmp, data).unwrap();
    let gguf = parse_gguf(&tmp).unwrap();
    let err = match load_gguf_tensors(&tmp, &gguf, GgufLoadOptions::default()) {
        Ok(_) => panic!("unsupported Q6_K placement unexpectedly loaded"),
        Err(err) => err,
    };
    assert!(format!("{err}").contains("only for Gemma4 token_embd.weight"));
    fs::remove_file(&tmp).ok();
}

#[test]
fn k_quant_geometry_agrees_with_the_repacker() {
    // The tensor-type table and the repacker each carry their own copy of
    // the ggml block geometry. Cross-check them so the two cannot drift.
    for (format, ty) in [
        (KQuantFormat::Q4K, GgufTensorType::Q4K),
        (KQuantFormat::Q5K, GgufTensorType::Q5K),
        (KQuantFormat::Q6K, GgufTensorType::Q6K),
    ] {
        assert_eq!(GgufTensorType::from_u32(format.gguf_type()), Some(ty));
        assert_eq!(ty.type_size(), format.block_bytes(), "{}", ty.name());
        assert_eq!(ty.block_size(), QK_K, "{}", ty.name());
        assert!(ty.is_quantized(), "{}", ty.name());
        // K-quants carry per-16/32-value sub-scales, so they must never be
        // handed to the affine `(weight, scales, biases)` repacker.
        assert!(!ty.is_mlx_affine_quantized(), "{}", ty.name());
    }
}

#[test]
fn data_size_counts_k_quant_super_blocks() {
    // 8 rows of 4096 values = 128 super-blocks. Were `block_size()` to fall
    // through to 1, `data_size()` would take the non-quantized branch and
    // return 32768 * type_size, putting every later tensor in the file at
    // the wrong offset with no error.
    for (ty, block_bytes) in [
        (GgufTensorType::Q4K, 144),
        (GgufTensorType::Q5K, 176),
        (GgufTensorType::Q6K, 210),
    ] {
        let tensor = GgufTensorInfo {
            name: "blk.0.ffn_down.weight".to_string(),
            n_dims: 2,
            dims: vec![4096, 8],
            tensor_type: ty,
            offset: 0,
        };
        assert_eq!(tensor.num_elements().unwrap(), 32768);
        assert_eq!(
            tensor.data_size().unwrap(),
            128 * block_bytes,
            "{}",
            ty.name()
        );
    }
}

/// Deterministic block bytes: fixed-seed LCG, no wall clock and no `rand`.
/// Every byte pattern is a legal K-quant block, so no packer is needed here
/// — the repacker is what these tests compare against, and it is itself
/// gated bitwise against ggml by `tests/kquant_ggml_parity.rs`.
fn lcg_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u8
        })
        .collect()
}

fn k_quant_cases() -> [(KQuantFormat, GgufTensorType); 3] {
    [
        (KQuantFormat::Q4K, GgufTensorType::Q4K),
        (KQuantFormat::Q5K, GgufTensorType::Q5K),
        (KQuantFormat::Q6K, GgufTensorType::Q6K),
    ]
}

#[test]
fn k_quant_import_emits_the_mlx_array_contract() {
    let (rows, k) = (3usize, 512usize);
    for (format, ty) in k_quant_cases() {
        let payload = lcg_bytes(u64::from(format.gguf_type()), rows * format.row_bytes(k));
        // GGUF dims are reversed, so an MLX [rows, k] tensor is stored [k, rows].
        let data = build_minimal_gguf(
            &[],
            &[(
                "blk.0.ffn_down.weight",
                &[k as u64, rows as u64],
                ty,
                &payload,
            )],
        );
        let tmp = std::env::temp_dir().join(format!(
            "mlx-node-kquant-import-{}-{}.gguf",
            ty.name(),
            std::process::id()
        ));
        fs::write(&tmp, data).unwrap();
        let gguf = parse_gguf(&tmp).unwrap();
        let weights = load_gguf_tensors(
            &tmp,
            &gguf,
            GgufLoadOptions {
                verbose: false,
                import_k_quants: true,
            },
        )
        .unwrap();
        fs::remove_file(&tmp).ok();

        assert_eq!(weights.len(), 3, "{}", ty.name());
        let expected = repack_kquant(format, &payload, rows, k).unwrap();

        let weight = weights.get("blk.0.ffn_down.weight").unwrap();
        assert_eq!(weight.dtype().unwrap(), DType::Uint32, "{}", ty.name());
        assert_eq!(
            weight.shape().unwrap().as_ref(),
            &[rows as i64, format.weight_cols(k) as i64],
            "{}",
            ty.name()
        );
        assert_eq!(
            weight
                .to_uint32()
                .unwrap()
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            expected.weight,
            "{} .weight",
            ty.name()
        );

        let scales = weights.get("blk.0.ffn_down.scales").unwrap();
        assert_eq!(
            scales.shape().unwrap().as_ref(),
            &[rows as i64, format.scales_cols(k) as i64],
            "{}",
            ty.name()
        );
        match &expected.scales {
            // Q6_K sub-scales are signed. Landing them in a uint8 array
            // would read -1 back as 255 and every negative-scaled group
            // would decode with the wrong sign.
            KQuantScales::Signed(want) => {
                assert_eq!(scales.dtype().unwrap(), DType::Int8, "{}", ty.name());
                assert_eq!(&scales.to_int8().unwrap(), want, "{} .scales", ty.name());
            }
            KQuantScales::Unsigned(want) => {
                assert_eq!(scales.dtype().unwrap(), DType::Uint8, "{}", ty.name());
                assert_eq!(&scales.to_uint8().unwrap(), want, "{} .scales", ty.name());
            }
        }

        // `.biases` carries ggml's `d` (and `dmin`), which are SCALES. The
        // f16 bit patterns must survive verbatim — no float round-trip.
        let biases = weights.get("blk.0.ffn_down.biases").unwrap();
        assert_eq!(biases.dtype().unwrap(), DType::Float16, "{}", ty.name());
        assert_eq!(
            biases.shape().unwrap().as_ref(),
            &[rows as i64, format.biases_cols(k) as i64],
            "{}",
            ty.name()
        );
        assert_eq!(
            biases.to_uint16_native().unwrap(),
            expected.biases,
            "{} .biases",
            ty.name()
        );
    }
}

#[test]
fn k_quant_import_is_chunk_size_invariant() {
    // A 4 MiB chunk target needs a multi-megabyte tensor to split, so drive
    // the read loop directly at chunk sizes that do split: an off-by-one in
    // the loop would otherwise only ever show up on a real model.
    let (rows, k) = (7usize, 256usize);
    for (format, _) in k_quant_cases() {
        let row_bytes = format.row_bytes(k);
        let payload = lcg_bytes(u64::from(format.gguf_type()) + 99, rows * row_bytes);
        let whole = repack_kquant(format, &payload, rows, k).unwrap();
        for chunk_target in [0, 1, row_bytes, 3 * row_bytes, usize::MAX] {
            let mut cursor = std::io::Cursor::new(&payload);
            let got =
                repack_rows_from_reader(&mut cursor, format, k, rows, chunk_target, "test tensor")
                    .unwrap();
            assert_eq!(
                got,
                whole,
                "{} at chunk target {chunk_target}",
                format.mlx_mode()
            );
            // Every byte of the payload was consumed, and no more.
            assert_eq!(cursor.position() as usize, payload.len());
        }
    }
}

#[test]
fn k_quant_import_off_rejects_q4k_and_q5k() {
    for (format, ty) in [
        (KQuantFormat::Q4K, GgufTensorType::Q4K),
        (KQuantFormat::Q5K, GgufTensorType::Q5K),
    ] {
        let payload = vec![0u8; format.block_bytes()];
        let data = build_minimal_gguf(&[], &[("blk.0.ffn_down.weight", &[256, 1], ty, &payload)]);
        let tmp = std::env::temp_dir().join(format!(
            "mlx-node-kquant-off-{}-{}.gguf",
            ty.name(),
            std::process::id()
        ));
        fs::write(&tmp, data).unwrap();
        let gguf = parse_gguf(&tmp).unwrap();
        let err = match load_gguf_tensors(&tmp, &gguf, GgufLoadOptions::default()) {
            Ok(_) => panic!("{} loaded with the K-quant import off", ty.name()),
            Err(err) => err,
        };
        fs::remove_file(&tmp).ok();
        let text = format!("{err}");
        assert!(text.contains(ty.name()), "{text}");
        assert!(text.contains("K-quant import"), "{text}");
    }
}

#[test]
fn q6k_import_repacks_the_gemma4_embedding_instead_of_dequantizing_it() {
    // Same fixture as `gemma4_q6k_token_embedding_dequantizes_to_bf16`,
    // which pins the flag-off BF16 fallback. With the import on the tensor
    // stays quantized and gains its `.scales` / `.biases`.
    let block = pack_q6k_block(&[0; 256], &[1; 16], 1.0);
    let data = build_minimal_gguf(
        &[(
            "general.architecture",
            GgufMetaValue::String("gemma4".to_string()),
        )],
        &[("token_embd.weight", &[256, 1], GgufTensorType::Q6K, &block)],
    );
    let tmp = std::env::temp_dir().join(format!("mlx-node-q6k-import-{}.gguf", std::process::id()));
    fs::write(&tmp, data).unwrap();
    let gguf = parse_gguf(&tmp).unwrap();
    let weights = load_gguf_tensors(
        &tmp,
        &gguf,
        GgufLoadOptions {
            verbose: false,
            import_k_quants: true,
        },
    )
    .unwrap();
    fs::remove_file(&tmp).ok();

    let weight = weights.get("token_embd.weight").unwrap();
    assert_eq!(weight.dtype().unwrap(), DType::Uint32);
    assert_eq!(weight.shape().unwrap().as_ref(), &[1, 48]);
    assert_eq!(
        weights.get("token_embd.scales").unwrap().dtype().unwrap(),
        DType::Int8
    );
    assert_eq!(
        weights.get("token_embd.biases").unwrap().dtype().unwrap(),
        DType::Float16
    );
}

/// The user-visible bug: a K-quant `token_embd` must survive the key remap as
/// a complete group so the loader's `embed_tokens.scales` probe fires and the
/// embedding takes the PACKED quantized branch. Previously only `.weight` was
/// renamed, so the probe missed, the dense fallback received a uint32
/// `embed_tokens.weight`, and the load died in `ensure_dense_weight_floating`.
///
/// Asserts at the remap + probe boundary (a full model load needs a real
/// checkpoint): post-remap the trio is `model.embed_tokens.*`, and after the
/// `model.` strip the loader applies (`gemma4/persistence.rs`) the probe key
/// `embed_tokens.scales` is present with its K-quant dtypes intact.
#[test]
fn kquant_token_embd_survives_the_remap_as_a_packed_group() {
    let block = pack_q6k_block(&[0; 256], &[1; 16], 1.0);
    let data = build_minimal_gguf(
        &[(
            "general.architecture",
            GgufMetaValue::String("gemma4".to_string()),
        )],
        &[("token_embd.weight", &[256, 1], GgufTensorType::Q6K, &block)],
    );
    let tmp = std::env::temp_dir().join(format!("mlx-node-q6k-remap-{}.gguf", std::process::id()));
    fs::write(&tmp, data).unwrap();
    let gguf = parse_gguf(&tmp).unwrap();
    let weights = load_gguf_tensors(
        &tmp,
        &gguf,
        GgufLoadOptions {
            verbose: false,
            import_k_quants: true,
        },
    )
    .unwrap();
    fs::remove_file(&tmp).ok();

    let remapped = remap_keys(weights, &gguf.metadata).expect("remap must not collide");

    // The whole group lands under the HF embedding name.
    assert_eq!(
        remapped
            .get("model.embed_tokens.weight")
            .expect("packed weight must remap")
            .dtype()
            .unwrap(),
        DType::Uint32
    );
    assert_eq!(
        remapped
            .get("model.embed_tokens.scales")
            .expect("`.scales` sidecar must remap alongside `.weight`")
            .dtype()
            .unwrap(),
        DType::Int8
    );
    assert_eq!(
        remapped
            .get("model.embed_tokens.biases")
            .expect("`.biases` sidecar must remap alongside `.weight`")
            .dtype()
            .unwrap(),
        DType::Float16
    );
    // No sidecar was left stranded under its GGUF name.
    assert!(
        !remapped.contains_key("token_embd.scales") && !remapped.contains_key("token_embd.biases"),
        "sidecars must not survive under their GGUF names"
    );

    // The loader strips `model.` and probes `{base}.scales` to choose the
    // packed quantized branch over the dense fallback.
    let probed: HashMap<String, ()> = remapped
        .keys()
        .map(|k| (k.strip_prefix("model.").unwrap_or(k).to_string(), ()))
        .collect();
    assert!(
        probed.contains_key("embed_tokens.scales"),
        "the packed-embedding probe key must exist after the `model.` strip"
    );
}

#[test]
fn affine_quantized_import_rejects_missing_dimensions() {
    let tensor = GgufTensorInfo {
        name: "blk.0.ffn_down.weight".to_string(),
        n_dims: 0,
        dims: vec![],
        tensor_type: GgufTensorType::Q5_1,
        offset: 0,
    };
    let gguf = GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: 1,
        metadata: HashMap::new(),
        tensors: vec![tensor.clone()],
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    };
    let mut cursor = std::io::Cursor::new(Vec::<u8>::new());
    let error = load_quantized_tensor(&mut cursor, &gguf, &tensor)
        .err()
        .expect("dimensionless quantized tensor must be rejected");
    assert!(error.reason.contains("must have at least one dimension"));
    assert!(error.reason.contains(&tensor.name));
}

#[test]
fn k_quant_import_rejects_a_last_dim_that_is_not_a_super_block_multiple() {
    // A K-quant row is a whole number of 256-value super-blocks. Reject a
    // tensor that is not, rather than repacking a truncated final block.
    let tensor = GgufTensorInfo {
        name: "blk.0.ffn_down.weight".to_string(),
        n_dims: 2,
        dims: vec![128, 4],
        tensor_type: GgufTensorType::Q4K,
        offset: 0,
    };
    let gguf = GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: 1,
        metadata: HashMap::new(),
        tensors: vec![tensor.clone()],
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    };
    let mut cursor = std::io::Cursor::new(vec![0u8; 4 * 144]);
    let err = match load_kquant_repack(&mut cursor, &gguf, &tensor, KQuantFormat::Q4K) {
        Ok(_) => panic!("a 128-wide Q4_K row unexpectedly imported"),
        Err(err) => err,
    };
    let text = format!("{err}");
    assert!(text.contains("last dimension 128"), "{text}");
    assert!(text.contains("multiple of 256"), "{text}");
}

#[test]
fn k_quant_import_names_its_arrays_through_the_shared_helper() {
    // The converter's do-not-dtype-cast set spells out the same three keys
    // via `k_quant_output_keys`. If the importer ever names its arrays by
    // hand again the two drift apart and a `--dtype` request starts casting
    // packed weights; this fails first.
    let (rows, k) = (2usize, 256usize);
    for (format, ty) in k_quant_cases() {
        let payload = lcg_bytes(
            u64::from(format.gguf_type()) + 7,
            rows * format.row_bytes(k),
        );
        let data = build_minimal_gguf(
            &[],
            &[(
                "blk.0.ffn_down.weight",
                &[k as u64, rows as u64],
                ty,
                &payload,
            )],
        );
        let tmp = std::env::temp_dir().join(format!(
            "mlx-node-kquant-keys-{}-{}.gguf",
            ty.name(),
            std::process::id()
        ));
        fs::write(&tmp, data).unwrap();
        let gguf = parse_gguf(&tmp).unwrap();
        let weights = load_gguf_tensors(
            &tmp,
            &gguf,
            GgufLoadOptions {
                verbose: false,
                import_k_quants: true,
            },
        )
        .unwrap();
        fs::remove_file(&tmp).ok();

        let mut got: Vec<String> = weights.into_keys().collect();
        got.sort();
        let mut want = k_quant_output_keys("blk.0.ffn_down.weight").to_vec();
        want.sort();
        assert_eq!(got, want, "{}", ty.name());
    }
}

#[tokio::test]
async fn k_quant_import_survives_a_global_dtype_request() {
    if !mlx_core::test_support::in_own_process(
        "utils::gguf::tests::k_quant_import_survives_a_global_dtype_request",
    ) {
        return;
    }
    // `--dtype` must not touch an imported K-quant triplet: the packed
    // uint32 codes and the int8 / f16 bit patterns beside them are the
    // weights. A float cast would silently rewrite all three.
    let (rows, k) = (2usize, 256usize);
    let format = KQuantFormat::Q6K;
    let payload = lcg_bytes(0xC0FFEE, rows * format.row_bytes(k));
    let norm = 3.25f32.to_le_bytes();
    let data = build_minimal_gguf(
        &[(
            "general.architecture",
            GgufMetaValue::String("llama".to_string()),
        )],
        &[
            (
                "blk.0.ffn_down.weight",
                &[k as u64, rows as u64],
                GgufTensorType::Q6K,
                &payload,
            ),
            ("output_norm.weight", &[1], GgufTensorType::F32, &norm),
        ],
    );
    let root = std::env::temp_dir().join(format!(
        "mlx-node-kquant-dtype-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();
    let input = root.join("model.gguf");
    fs::write(&input, data).unwrap();
    let output = root.join("output");

    convert_gguf_to_safetensors(GgufConversionOptions {
        input_path: input.to_string_lossy().into_owned(),
        output_dir: output.to_string_lossy().into_owned(),
        config_source_dir: None,
        dtype: Some("float32".to_string()),
        verbose: Some(false),
        quantize: Some(false),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: None,
        quant_recipe: None,
        imatrix_path: None,
        output_filename: None,
        vlm_key_prefix: Some(false),
        quant_mxfp: Some(false),
        import_k_quants: Some(true),
        native_qwen35_layout: None,
    })
    .await
    .unwrap();

    let safetensors =
        mlx_core::utils::safetensors::SafeTensorsFile::load(output.join("model.safetensors"))
            .unwrap();
    use mlx_core::utils::safetensors::SafeTensorDType;
    let dtype_of = |key: &str| safetensors.tensors[key].dtype.clone();
    assert!(matches!(
        dtype_of("model.layers.0.mlp.down_proj.weight"),
        SafeTensorDType::U32
    ));
    assert!(matches!(
        dtype_of("model.layers.0.mlp.down_proj.scales"),
        SafeTensorDType::I8
    ));
    assert!(matches!(
        dtype_of("model.layers.0.mlp.down_proj.biases"),
        SafeTensorDType::F16
    ));
    // The dense tensor did take the requested cast, so the skip above is
    // targeted rather than the dtype pass having been a no-op.
    assert!(matches!(
        dtype_of("model.norm.weight"),
        SafeTensorDType::F32
    ));

    let config: serde_json::Value =
        serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
    assert_eq!(
        config["quantization"]["language_model.model.layers.0.mlp.down_proj"],
        serde_json::json!({ "bits": 6, "group_size": 16, "mode": "q6k" })
    );

    fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn qwen35_kquant_linear_attention_rejects_from_header() {
    if !mlx_core::test_support::in_own_process(
        "utils::gguf::tests::qwen35_kquant_linear_attention_rejects_from_header",
    ) {
        return;
    }
    // Qwen3.5's `attn_qkv` maps to `linear_attn.in_proj_qkv`, one of the
    // projections whose value-head rows must be reinterleaved. A packed
    // Q5_K array cannot go through the dense-only fixup independently of
    // its scales/biases. Pin the public conversion boundary so this is a
    // recoverable, precise error instead of an MLX foreign exception.
    let format = KQuantFormat::Q5K;
    let (rows, k) = (2usize, QK_K);
    let payload = lcg_bytes(0x3515, rows * format.row_bytes(k));
    let data = build_minimal_gguf(
        &[(
            "general.architecture",
            GgufMetaValue::String("qwen35".to_string()),
        )],
        &[(
            "blk.0.attn_qkv.weight",
            &[k as u64, rows as u64],
            GgufTensorType::Q5K,
            &payload,
        )],
    );
    let root = std::env::temp_dir().join(format!(
        "mlx-node-qwen35-kquant-linear-attn-reject-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();
    let input = root.join("model.gguf");
    fs::write(&input, data).unwrap();
    let output = root.join("output");

    let result = convert_gguf_to_safetensors(GgufConversionOptions {
        input_path: input.to_string_lossy().into_owned(),
        output_dir: output.to_string_lossy().into_owned(),
        config_source_dir: None,
        dtype: None,
        verbose: Some(false),
        quantize: Some(false),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: None,
        quant_recipe: None,
        imatrix_path: None,
        output_filename: None,
        vlm_key_prefix: Some(false),
        quant_mxfp: Some(false),
        import_k_quants: Some(true),
        native_qwen35_layout: None,
    })
    .await;
    let err = match result {
        Err(err) => err,
        Ok(_) => panic!("packed Qwen3.5 linear attention must fail before dense fixup"),
    };

    let text = err.to_string();
    assert!(text.contains("blk.0.attn_qkv.weight"), "{text}");
    assert!(text.contains("Q5_K"), "{text}");
    assert!(text.contains("linear_attn.in_proj_qkv.weight"), "{text}");
    assert!(text.contains(".scales/.biases"), "{text}");
    assert!(text.contains("before tensor data was loaded"), "{text}");
    assert!(
        !output.exists(),
        "header-only rejection must not create or truncate output"
    );

    fs::remove_dir_all(&root).ok();
}

#[test]
fn plain_qwen3_gguf_routes_to_qwen3_while_legacy_qwen35_hybrid_stays_on_qwen35() {
    let mut plain = source_quant_fixture(&[("blk.0.attn_q.weight", GgufTensorType::Q4_0)]);
    plain.metadata.insert(
        "general.architecture".to_string(),
        GgufMetaValue::String("qwen3".to_string()),
    );
    plain
        .metadata
        .insert("qwen3.block_count".to_string(), GgufMetaValue::Uint32(1));
    assert!(
        is_qwen3_dense_main_gguf(&plain),
        "plain quantized Qwen3 GGUF must match NativeGgufFamily::Qwen3"
    );
    assert!(
        NativeGgufFamily::Qwen3
            .check_main_header(&plain, Path::new("plain.gguf"))
            .is_ok()
    );

    let mut floating = source_quant_fixture(&[("blk.0.attn_q.weight", GgufTensorType::BF16)]);
    floating.metadata = plain.metadata.clone();
    assert!(
        is_qwen3_dense_main_gguf(&floating),
        "floating plain Qwen3 GGUF must match NativeGgufFamily::Qwen3"
    );

    // Old writers can label Qwen3.5 as `qwen3`. Its characteristic full
    // attention + GDN shape (or `qwen3.ssm.*` / `full_attention_interval`)
    // must NOT match dense Qwen3 and must remain accepted by Qwen3.5.
    let hybrid_keys = qwen35_hybrid_test_keys();
    let hybrid_tensors = hybrid_keys
        .iter()
        .enumerate()
        .map(|(index, key)| {
            (
                key.as_str(),
                if index == 0 {
                    GgufTensorType::Q4_0
                } else {
                    GgufTensorType::BF16
                },
            )
        })
        .collect::<Vec<_>>();
    let mut hybrid = source_quant_fixture(&hybrid_tensors);
    hybrid.metadata = plain.metadata.clone();
    assert!(
        !is_qwen3_dense_main_gguf(&hybrid),
        "legacy Qwen3.5 hybrid GGUF tagged 'qwen3' must NOT match dense Qwen3"
    );
    assert!(
        NativeGgufFamily::Qwen3
            .check_main_header(&hybrid, Path::new("hybrid.gguf"))
            .is_err(),
        "NativeGgufFamily::Qwen3 must reject legacy Qwen3.5 hybrid GGUFs"
    );
    assert!(
        NativeGgufFamily::Qwen35
            .check_main_header(&hybrid, Path::new("hybrid.gguf"))
            .is_ok(),
        "legacy Qwen3.5 hybrid GGUFs must remain accepted by NativeGgufFamily::Qwen35"
    );

    // Metadata-only Qwen3.5 hybrid marker (`qwen3.full_attention_interval` / `qwen3.ssm.*`)
    // also excludes the file from dense Qwen3 even before GDN tensors are inspected.
    plain.metadata.insert(
        "qwen3.full_attention_interval".to_string(),
        GgufMetaValue::Uint32(4),
    );
    assert!(!is_qwen3_dense_main_gguf(&plain));
    plain.metadata.remove("qwen3.full_attention_interval");
    assert!(is_qwen3_dense_main_gguf(&plain));

    plain.metadata.insert(
        "qwen3.ssm.conv_kernel".to_string(),
        GgufMetaValue::Uint32(4),
    );
    assert!(!is_qwen3_dense_main_gguf(&plain));
}

#[test]
fn q4_0_repack_keeps_payload_and_scale_exact() {
    let scale_bits = half::f16::from_f32(0.25).to_bits();
    let mut block = [0u8; 18];
    block[..2].copy_from_slice(&scale_bits.to_le_bytes());
    for (i, byte) in block[2..].iter_mut().enumerate() {
        *byte = ((15 - i) as u8) << 4 | i as u8;
    }
    let data = build_minimal_gguf(
        &[],
        &[("test.weight", &[32, 1], GgufTensorType::Q4_0, &block)],
    );
    let tmp = std::env::temp_dir().join(format!("mlx-node-q4-repack-{}.gguf", std::process::id()));
    fs::write(&tmp, data).unwrap();
    let gguf = parse_gguf(&tmp).unwrap();
    let weights = load_gguf_tensors(&tmp, &gguf, GgufLoadOptions::default()).unwrap();

    let packed = weights.get("test.weight").unwrap().to_uint32().unwrap();
    let mut unpacked = [0u8; 32];
    for i in 0..16 {
        unpacked[i] = block[2 + i] & 0x0f;
        unpacked[16 + i] = block[2 + i] >> 4;
    }
    let mut expected = [0u32; 4];
    for (word, out) in expected.iter_mut().enumerate() {
        for lane in 0..8 {
            *out |= u32::from(unpacked[word * 8 + lane]) << (lane * 4);
        }
    }
    assert_eq!(packed.iter().copied().collect::<Vec<_>>(), expected);
    assert_eq!(
        weights
            .get("test.scales")
            .unwrap()
            .to_uint16_native()
            .unwrap(),
        vec![scale_bits]
    );
    // Q4_0 is symmetric: its offset is the constant -8 * scale, so the
    // import writes no `.biases` companion and the loader rebuilds it.
    assert!(
        !weights.contains_key("test.biases"),
        "Q4_0 must not write a derived .biases companion"
    );
    assert_eq!(
        derived_symmetric_bias_bits(scale_bits, 8),
        half::f16::from_f32(-2.0).to_bits()
    );
    fs::remove_file(&tmp).ok();
}

/// Load one 32-weight block of `ty` through the production import path.
fn load_single_affine_block(
    ty: GgufTensorType,
    block: &[u8],
    label: &str,
) -> HashMap<String, MxArray> {
    let data = build_minimal_gguf(&[], &[("test.weight", &[32, 1], ty, block)]);
    let tmp = std::env::temp_dir().join(format!(
        "mlx-node-affine-{label}-{}.gguf",
        std::process::id()
    ));
    fs::write(&tmp, data).unwrap();
    let gguf = parse_gguf(&tmp).unwrap();
    let weights = load_gguf_tensors(&tmp, &gguf, GgufLoadOptions::default()).unwrap();
    fs::remove_file(&tmp).ok();
    weights
}

#[test]
fn q8_0_import_omits_the_derived_bias() {
    let scale_bits = half::f16::from_f32(0.5).to_bits();
    let mut block = [0u8; 34];
    block[..2].copy_from_slice(&scale_bits.to_le_bytes());
    for (i, byte) in block[2..].iter_mut().enumerate() {
        *byte = (i as i8).wrapping_sub(16) as u8;
    }
    let weights = load_single_affine_block(GgufTensorType::Q8_0, &block, "q8");

    assert_eq!(
        weights
            .get("test.scales")
            .unwrap()
            .to_uint16_native()
            .unwrap(),
        vec![scale_bits]
    );
    assert!(
        !weights.contains_key("test.biases"),
        "Q8_0 is `d * (q - 128)` — its offset is derived, not stored"
    );
    assert_eq!(
        derived_symmetric_bias_bits(scale_bits, 128),
        half::f16::from_f32(-64.0).to_bits()
    );
}

/// Q5_0 is Q5_1's container without the minimum: the same 5-bit codes
/// (low nibble + bit `j`, high nibble + bit `j + 16`) land in the LSB-first
/// stream, `d` is the f16 scale, and the offset `-16 * d` is derived like
/// Q4_0's `-8 * d`, so no `.biases` is written.
#[test]
fn q5_0_import_round_trips_codes_and_omits_the_derived_bias() {
    let scale_bits = half::f16::from_f32(0.5).to_bits();
    let codes: Vec<u8> = (0..32u32).map(|v| ((v * 7 + 3) % 32) as u8).collect();
    let mut block = [0u8; 22];
    block[..2].copy_from_slice(&scale_bits.to_le_bytes());
    let mut qh = 0u32;
    for j in 0..16 {
        block[6 + j] = (codes[j] & 0x0F) | ((codes[j + 16] & 0x0F) << 4);
        qh |= u32::from(codes[j] >> 4) << j;
        qh |= u32::from(codes[j + 16] >> 4) << (j + 16);
    }
    block[2..6].copy_from_slice(&qh.to_le_bytes());
    let weights = load_single_affine_block(GgufTensorType::Q5_0, &block, "q50");

    let weight = weights.get("test.weight").expect("packed weight");
    assert_eq!(weight.shape().unwrap().to_vec(), vec![1, 5]);
    let packed: Vec<u32> = weight.to_uint32().unwrap().to_vec();
    let want: Vec<u32> = codes.iter().map(|&c| u32::from(c)).collect();
    assert_eq!(unpack_lsb_codes(&packed, 5, 32), want);
    assert_eq!(
        weights
            .get("test.scales")
            .unwrap()
            .to_uint16_native()
            .unwrap(),
        vec![scale_bits]
    );
    assert!(
        !weights.contains_key("test.biases"),
        "Q5_0 is `d * (q - 16)` — its offset is derived, not stored"
    );
    assert_eq!(symmetric_zero_point(GgufTensorType::Q5_0), Some(16));
    assert_eq!(
        derived_symmetric_bias_bits(scale_bits, 16),
        half::f16::from_f32(-8.0).to_bits()
    );
}

/// MXFP4 lands on MLX's native `mxfp4` mode: the E2M1 codes un-interleaved
/// into the LSB-first stream, the E8M0 exponent as the uint8 `.scales`,
/// and no `.biases` at all.
#[test]
fn mxfp4_import_un_interleaves_codes_and_keeps_the_e8m0_scale() {
    let codes: Vec<u8> = (0..32u32).map(|v| ((v * 5 + 1) % 16) as u8).collect();
    let mut block = [0u8; 17];
    block[0] = 127; // 2^0
    for j in 0..16 {
        block[1 + j] = codes[j] | (codes[j + 16] << 4);
    }
    let weights = load_single_affine_block(GgufTensorType::MXFP4, &block, "mxfp4");

    let weight = weights.get("test.weight").expect("packed weight");
    assert_eq!(weight.shape().unwrap().to_vec(), vec![1, 4]);
    let packed: Vec<u32> = weight.to_uint32().unwrap().to_vec();
    let want: Vec<u32> = codes.iter().map(|&c| u32::from(c)).collect();
    assert_eq!(unpack_lsb_codes(&packed, 4, 32), want);
    let scales = weights.get("test.scales").expect("E8M0 scales");
    assert_eq!(scales.dtype().unwrap(), DType::Uint8);
    assert_eq!(scales.shape().unwrap().to_vec(), vec![1, 1]);
    assert!(!weights.contains_key("test.biases"), "mxfp4 has no biases");

    // The published profile is MLX's pinned mxfp4 triple, named per tensor
    // (`requires_explicit_entry`: the mode is not affine).
    let gguf = source_quant_fixture(&[("blk.0.ffn_down.weight", GgufTensorType::MXFP4)]);
    let quant = preserved_source_quantization(&gguf, false, &std::collections::BTreeSet::new())
        .unwrap()
        .expect("an MXFP4 tensor must publish a quantization block");
    let entry = &quant["language_model.model.layers.0.mlp.down_proj"];
    assert_eq!(entry["bits"], serde_json::json!(4));
    assert_eq!(entry["group_size"], serde_json::json!(32));
    assert_eq!(entry["mode"], serde_json::json!("mxfp4"));
    assert!(entry.get(SYMMETRIC_ZERO_POINT_KEY).is_none());
    let (_, _, _, per_layer) =
        mlx_core::models::quant_dispatch::parse_quant_settings(Some(&quant), 4, 64)
            .expect("the published block must parse");
    assert_eq!(
        per_layer["layers.0.mlp.down_proj"].mode,
        mlx_core::models::quant_dispatch::PerLayerMode::Mxfp4
    );
}

/// Q2_K goes through the K-quant repacker like Q4_K: a `.weight` of 2-bit
/// codes, uint8 `(sc, m)` nibble pairs in `.scales`, `(d, dmin)` in
/// `.biases`, published as the pinned `q2k` 2/16 triple.
#[test]
fn q2_k_import_repacks_through_the_kquant_contract() {
    let mut block = [0u8; 84];
    for (j, byte) in block[..16].iter_mut().enumerate() {
        *byte = (j as u8) | (((15 - j) as u8) << 4); // sc = j, m = 15 - j
    }
    for (i, byte) in block[16..80].iter_mut().enumerate() {
        *byte = (i as u8).wrapping_mul(37);
    }
    block[80..82].copy_from_slice(&half::f16::from_f32(0.25).to_le_bytes());
    block[82..84].copy_from_slice(&half::f16::from_f32(0.125).to_le_bytes());
    let weights = load_single_kquant_block(GgufTensorType::Q2K, &block);

    let weight = weights.get("blk.0.ffn_down.weight").expect("packed weight");
    assert_eq!(weight.shape().unwrap().to_vec(), vec![1, 16]);
    let packed: Vec<u32> = weight.to_uint32().unwrap().to_vec();
    let want: Vec<u32> = (0..256).map(|v| q2k_code(&block, v)).collect();
    assert_eq!(unpack_lsb_codes(&packed, 2, 256), want);
    let scales = weights.get("blk.0.ffn_down.scales").expect("scales");
    assert_eq!(scales.dtype().unwrap(), DType::Uint8);
    assert_eq!(scales.shape().unwrap().to_vec(), vec![1, 32]);
    let pairs = scales.to_uint8().unwrap();
    for j in 0..16 {
        assert_eq!((pairs[2 * j], pairs[2 * j + 1]), (j as u8, 15 - j as u8));
    }
    let biases = weights.get("blk.0.ffn_down.biases").expect("biases");
    assert_eq!(
        biases.to_uint16_native().unwrap(),
        vec![
            half::f16::from_f32(0.25).to_bits(),
            half::f16::from_f32(0.125).to_bits()
        ]
    );

    let gguf = source_quant_fixture(&[("blk.0.ffn_down.weight", GgufTensorType::Q2K)]);
    let quant = preserved_source_quantization(&gguf, true, &std::collections::BTreeSet::new())
        .unwrap()
        .expect("a Q2_K tensor must publish a quantization block");
    let entry = &quant["language_model.model.layers.0.mlp.down_proj"];
    assert_eq!(entry["bits"], serde_json::json!(2));
    assert_eq!(entry["group_size"], serde_json::json!(16));
    assert_eq!(entry["mode"], serde_json::json!("q2k"));
    let (_, _, _, per_layer) =
        mlx_core::models::quant_dispatch::parse_quant_settings(Some(&quant), 4, 64)
            .expect("the published block must parse");
    assert_eq!(
        per_layer["layers.0.mlp.down_proj"].mode,
        mlx_core::models::quant_dispatch::PerLayerMode::Q2K
    );
}

#[test]
fn q4_1_import_keeps_its_own_stored_minimum() {
    // Q4_1 is the asymmetric sibling: its second f16 field is a minimum
    // chosen per block, unrelated to the scale. Deriving it would destroy
    // every weight in the tensor, so the import must keep storing it.
    let scale_bits = half::f16::from_f32(0.25).to_bits();
    let min_bits = half::f16::from_f32(-1.75).to_bits();
    let mut block = [0u8; 20];
    block[..2].copy_from_slice(&scale_bits.to_le_bytes());
    block[2..4].copy_from_slice(&min_bits.to_le_bytes());
    for (i, byte) in block[4..].iter_mut().enumerate() {
        *byte = ((15 - i) as u8) << 4 | i as u8;
    }
    let weights = load_single_affine_block(GgufTensorType::Q4_1, &block, "q41");

    let biases = weights
        .get("test.biases")
        .expect("Q4_1 stores a real minimum and must keep its .biases")
        .to_uint16_native()
        .unwrap();
    assert_eq!(biases, vec![min_bits]);
    assert_ne!(
        biases[0],
        derived_symmetric_bias_bits(scale_bits, 8),
        "the stored minimum must not coincide with the symmetric derivation, \
         or this fixture cannot tell the two apart"
    );
}

#[test]
fn symmetric_zero_point_is_pinned_per_gguf_type() {
    assert_eq!(symmetric_zero_point(GgufTensorType::Q4_0), Some(8));
    assert_eq!(symmetric_zero_point(GgufTensorType::Q8_0), Some(128));
    assert_eq!(symmetric_zero_point(GgufTensorType::Q4_1), None);
    for ty in [
        GgufTensorType::Q4K,
        GgufTensorType::Q5K,
        GgufTensorType::Q6K,
        GgufTensorType::F32,
        GgufTensorType::F16,
        GgufTensorType::BF16,
    ] {
        assert_eq!(symmetric_zero_point(ty), None, "{}", ty.name());
    }

    let profile = |ty| SourceQuantProfile::for_gguf_type(ty).unwrap();
    assert_eq!(profile(GgufTensorType::Q4_0).symmetric_zero_point, Some(8));
    assert_eq!(
        profile(GgufTensorType::Q8_0).symmetric_zero_point,
        Some(128)
    );
    assert_eq!(profile(GgufTensorType::Q4_1).symmetric_zero_point, None);
    // The split is what lets a file holding both name them separately.
    assert_ne!(profile(GgufTensorType::Q4_0), profile(GgufTensorType::Q4_1));
}

#[test]
fn mixed_q4_0_and_q4_1_source_metadata_separates_them() {
    let gguf = source_quant_fixture(&[
        ("blk.0.attn_q.weight", GgufTensorType::Q4_0),
        ("blk.0.attn_k.weight", GgufTensorType::Q4_0),
        ("blk.0.ffn_down.weight", GgufTensorType::Q4_1),
    ]);
    let quant = preserved_source_quantization(&gguf, false, &std::collections::BTreeSet::new())
        .unwrap()
        .unwrap();

    assert_eq!(quant[SYMMETRIC_ZERO_POINT_KEY], 8);
    assert_eq!(
        quant["language_model.model.layers.0.self_attn.q_proj"],
        serde_json::json!({
            "bits": 4, "group_size": 32, "mode": "affine",
            SYMMETRIC_ZERO_POINT_KEY: 8,
        })
    );
    assert_eq!(
        quant["language_model.model.layers.0.mlp.down_proj"],
        serde_json::json!({ "bits": 4, "group_size": 32, "mode": "affine" }),
        "the Q4_1 tensor must be named and must carry no zero point"
    );
}

#[test]
fn gguf_awq_rejects_repacked_body_before_mutating_weight_or_norm() {
    let weight_key = "model.layers.0.mlp.gate_proj.weight";
    let scale_key = "model.layers.0.mlp.gate_proj.scales";
    let norm_key = "model.layers.0.post_attention_layernorm.weight";
    let mut weights = HashMap::from([
        (
            weight_key.to_string(),
            MxArray::from_uint32(&[0x1234_5678, 0x9abc_def0], &[1, 2]).unwrap(),
        ),
        (
            scale_key.to_string(),
            MxArray::ones(&[1, 1], Some(DType::Float16)).unwrap(),
        ),
        (
            norm_key.to_string(),
            MxArray::from_float32(&[1.25, 0.75], &[2])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap(),
        ),
    ]);
    let packed_before = weights[weight_key].to_uint32().unwrap().to_vec();
    let norm_before = weights[norm_key].to_uint16_native().unwrap();
    let imatrix = mlx_core::utils::imatrix::ImatrixData {
        importance: HashMap::from([(weight_key.to_string(), vec![1.0, 4.0])]),
        chunk_count: 1,
        chunk_size: 2,
    };

    let err = apply_gguf_awq_prescaling(&mut weights, &imatrix)
        .expect_err("GGUF AWQ must reject repacked Q4/Q8 storage before mutation");
    let message = err.reason.to_string();
    assert!(message.contains("--imatrix-path"), "{message}");
    assert!(
        message.contains("already-quantized model body"),
        "{message}"
    );
    assert!(message.contains("before mutating tensors"), "{message}");
    assert!(message.contains(scale_key), "{message}");
    assert_eq!(
        weights[weight_key].to_uint32().unwrap().to_vec(),
        packed_before,
        "packed GGUF payload must remain bit-exact"
    );
    assert_eq!(
        weights[norm_key].to_uint16_native().unwrap(),
        norm_before,
        "the norm must not receive a partial AWQ fold"
    );
}

fn gemma4_metadata() -> HashMap<String, GgufMetaValue> {
    HashMap::from([(
        "general.architecture".to_string(),
        GgufMetaValue::String("gemma4".to_string()),
    )])
}

fn gemma4_mmproj_metadata() -> HashMap<String, GgufMetaValue> {
    HashMap::from([
        (
            "general.architecture".to_string(),
            GgufMetaValue::String("clip".to_string()),
        ),
        (
            "clip.vision.projector_type".to_string(),
            GgufMetaValue::String("gemma4uv".to_string()),
        ),
    ])
}

fn gemma4v_mmproj_metadata() -> HashMap<String, GgufMetaValue> {
    HashMap::from([
        (
            "general.architecture".to_string(),
            GgufMetaValue::String("clip".to_string()),
        ),
        (
            "clip.vision.projector_type".to_string(),
            GgufMetaValue::String("gemma4v".to_string()),
        ),
    ])
}

fn muse_glimmer_metadata() -> HashMap<String, GgufMetaValue> {
    HashMap::from([(
        "general.architecture".to_string(),
        GgufMetaValue::String("muse-glimmer".to_string()),
    )])
}

fn muse_glimmer_mmproj_metadata() -> HashMap<String, GgufMetaValue> {
    HashMap::from([
        (
            "general.architecture".to_string(),
            GgufMetaValue::String("clip".to_string()),
        ),
        (
            "clip.projector_type".to_string(),
            GgufMetaValue::String("muse-glimmer".to_string()),
        ),
    ])
}

fn dflash_tensor(name: impl Into<String>, mlx_shape: &[u64]) -> GgufTensorInfo {
    GgufTensorInfo {
        name: name.into(),
        n_dims: mlx_shape.len() as u32,
        dims: mlx_shape.iter().rev().copied().collect(),
        tensor_type: GgufTensorType::F32,
        offset: 0,
    }
}

fn complete_muse_glimmer_dflash_tensors() -> Vec<GgufTensorInfo> {
    const LAYERS: usize = 5;
    const HIDDEN: u64 = 6656;
    const INTERMEDIATE: u64 = 1536;
    const HEAD_DIM: u64 = 64;
    const QUERY_WIDTH: u64 = 8 * HEAD_DIM;
    const KV_WIDTH: u64 = 2 * HEAD_DIM;
    const CONTEXT_WIDTH: u64 = 3 * HIDDEN;

    let mut tensors = Vec::with_capacity(3 + LAYERS * 11);
    tensors.push(dflash_tensor("fc.weight", &[HIDDEN, CONTEXT_WIDTH]));
    tensors.push(dflash_tensor("enc.output_norm.weight", &[HIDDEN]));
    tensors.push(dflash_tensor("output_norm.weight", &[HIDDEN]));
    for index in 0..LAYERS {
        let base = format!("blk.{index}");
        tensors.extend([
            dflash_tensor(format!("{base}.attn_norm.weight"), &[HIDDEN]),
            dflash_tensor(format!("{base}.ffn_norm.weight"), &[HIDDEN]),
            dflash_tensor(format!("{base}.attn_q_norm.weight"), &[HEAD_DIM]),
            dflash_tensor(format!("{base}.attn_k_norm.weight"), &[HEAD_DIM]),
            dflash_tensor(format!("{base}.attn_q.weight"), &[QUERY_WIDTH, HIDDEN]),
            dflash_tensor(format!("{base}.attn_k.weight"), &[KV_WIDTH, HIDDEN]),
            dflash_tensor(format!("{base}.attn_v.weight"), &[KV_WIDTH, HIDDEN]),
            dflash_tensor(format!("{base}.attn_output.weight"), &[HIDDEN, QUERY_WIDTH]),
            dflash_tensor(format!("{base}.ffn_gate.weight"), &[INTERMEDIATE, HIDDEN]),
            dflash_tensor(format!("{base}.ffn_up.weight"), &[INTERMEDIATE, HIDDEN]),
            dflash_tensor(format!("{base}.ffn_down.weight"), &[HIDDEN, INTERMEDIATE]),
        ]);
    }
    tensors
}

#[test]
fn gguf_u32_metadata_conversion_is_checked() {
    assert_eq!(GgufMetaValue::Uint32(u32::MAX).as_u32(), Some(u32::MAX));
    assert_eq!(GgufMetaValue::Int32(i32::MAX).as_u32(), Some(2_147_483_647));
    assert_eq!(GgufMetaValue::Int32(-1).as_u32(), None);
    assert_eq!(
        GgufMetaValue::Uint64(u64::from(u32::MAX)).as_u32(),
        Some(u32::MAX)
    );
    assert_eq!(
        GgufMetaValue::Uint64(u64::from(u32::MAX) + 1).as_u32(),
        None
    );
    assert_eq!(
        GgufMetaValue::Int64(i64::from(u32::MAX)).as_u32(),
        Some(u32::MAX)
    );
    assert_eq!(GgufMetaValue::Int64(-1).as_u32(), None);
    assert_eq!(GgufMetaValue::Int64(i64::from(u32::MAX) + 1).as_u32(), None);
}

#[test]
fn dflash_config_rejects_negative_and_overflowing_integer_metadata() {
    for (label, value) in [
        ("negative i32", GgufMetaValue::Int32(-1)),
        ("negative i64", GgufMetaValue::Int64(-1)),
        (
            "overflowing u64",
            GgufMetaValue::Uint64(u64::from(u32::MAX) + 1),
        ),
        (
            "overflowing i64",
            GgufMetaValue::Int64(i64::from(u32::MAX) + 1),
        ),
    ] {
        let mut metadata = complete_muse_glimmer_dflash_metadata();
        metadata.insert("dflash.block_count".to_string(), value);
        let gguf = GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: 0,
            metadata,
            tensors: Vec::new(),
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        };

        let error =
            muse_dflash_config_value(&gguf).expect_err("out-of-range DFlash metadata must fail");
        assert!(
            error.reason.contains("dflash.block_count") && error.reason.contains("fits u32"),
            "unexpected error for {label}: {}",
            error.reason
        );
    }
}

fn valid_muse_target_config() -> serde_json::Value {
    let text = mlx_core::models::muse_glimmer::config::fixtures::text_config_json(52);
    serde_json::from_str(&mlx_core::models::muse_glimmer::config::fixtures::config_json(&text))
        .expect("parse Muse target fixture")
}

#[test]
fn muse_glimmer_mapping_matches_canonical_text_checkpoint() {
    let metadata = muse_glimmer_metadata();
    let cases = [
        (
            "blk.7.attn_gate.weight",
            Some("model.language_model.layers.7.self_attn.gate_proj.weight"),
        ),
        (
            "blk.7.ffn_norm.weight",
            Some("model.language_model.layers.7.pre_feedforward_layernorm.weight"),
        ),
        (
            "blk.7.post_ffw_norm.weight",
            Some("model.language_model.layers.7.post_feedforward_layernorm.weight"),
        ),
        (
            "token_embd.scales",
            Some("model.language_model.embed_tokens.scales"),
        ),
        ("output.weight", Some("lm_head.weight")),
        (
            "output_norm.weight",
            Some("model.language_model.norm.weight"),
        ),
        ("blk.7.attn_q_norm.weight", None),
        ("blk.7.attn_k_norm.weight", None),
    ];
    for (source, expected) in cases {
        assert_eq!(
            gguf_name_to_hf_for_metadata(source, &metadata).as_deref(),
            expected,
            "mapping mismatch for {source}"
        );
    }
}

#[test]
fn muse_glimmer_mmproj_mapping_matches_canonical_checkpoint() {
    let metadata = muse_glimmer_mmproj_metadata();
    let cases = [
        (
            "v.blk.4.attn_q.weight",
            "model.vision_tower.layers.4.attn.q_proj.weight",
        ),
        (
            "v.blk.4.ffn_down.bias",
            "model.vision_tower.layers.4.mlp.fc2.bias",
        ),
        (
            "v.patch_embd.weight",
            "model.vision_tower.patch_embedder.patch_embedding.weight",
        ),
        ("mm.0.weight", "model.vision_adapter.fc1.weight"),
        ("mm.1.weight", "model.vision_adapter.fc2.weight"),
        ("mm.2.weight", "model.vision_projection.weight"),
    ];
    for (source, expected) in cases {
        assert_eq!(
            gguf_name_to_hf_for_metadata(source, &metadata).as_deref(),
            Some(expected),
            "mapping mismatch for {source}"
        );
    }
}

#[test]
fn muse_glimmer_dflash_mapping_matches_runtime_namespace() {
    let metadata = muse_glimmer_dflash_metadata();
    let cases = [
        ("blk.2.attn_q.weight", "layers.2.self_attn.q_proj.weight"),
        (
            "blk.2.attn_q_norm.weight",
            "layers.2.self_attn.q_norm.weight",
        ),
        ("blk.2.ffn_down.weight", "layers.2.mlp.down_proj.weight"),
        (
            "blk.2.ffn_norm.weight",
            "layers.2.post_attention_layernorm.weight",
        ),
        ("enc.output_norm.weight", "hidden_norm.weight"),
        ("output_norm.weight", "norm.weight"),
        ("fc.weight", "fc.weight"),
    ];
    for (source, expected) in cases {
        assert_eq!(
            gguf_name_to_hf_for_metadata(source, &metadata).as_deref(),
            Some(expected),
            "mapping mismatch for {source}"
        );
    }
}

#[test]
fn muse_glimmer_dflash2_gguf_maps_selector_quant_groups_and_sets_half_split_rope() {
    let metadata = muse_glimmer_dflash_metadata();
    let cases = [
        (
            "selector_predecessor.weight",
            "candidate_selector.predecessor_codebook",
        ),
        (
            "selector_predecessor.scales",
            "candidate_selector.predecessor_codebook.scales",
        ),
        (
            "selector_predecessor.biases",
            "candidate_selector.predecessor_codebook.biases",
        ),
        (
            "selector_successor.weight",
            "candidate_selector.successor_codebook",
        ),
        (
            "selector_successor.scales",
            "candidate_selector.successor_codebook.scales",
        ),
        (
            "selector_successor.biases",
            "candidate_selector.successor_codebook.biases",
        ),
        (
            "selector_hidden.weight",
            "candidate_selector.hidden_projection.weight",
        ),
        (
            "selector_hidden.scales",
            "candidate_selector.hidden_projection.scales",
        ),
        (
            "selector_hidden.biases",
            "candidate_selector.hidden_projection.biases",
        ),
    ];
    for (source, expected) in cases {
        assert_eq!(
            gguf_name_to_hf_for_metadata(source, &metadata).as_deref(),
            Some(expected),
            "DFlash2 selector mapping mismatch for {source}"
        );
    }

    // Muse-Glimmer 1.5 DFlash2 GGUF must set `dflash_config.rope_layout == "half_split"`.
    let mut dflash2_meta = complete_muse_glimmer_dflash_metadata();
    dflash2_meta.insert(
        "dflash.conv_kernel_size".to_string(),
        GgufMetaValue::Uint32(2),
    );
    dflash2_meta.insert(
        "dflash.conv_group_size".to_string(),
        GgufMetaValue::Uint32(16),
    );
    dflash2_meta.insert(
        "dflash.selector_rank".to_string(),
        GgufMetaValue::Uint32(64),
    );
    dflash2_meta.insert(
        "dflash.selector_top_k".to_string(),
        GgufMetaValue::Uint32(4),
    );

    let dflash2_gguf = GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: 0,
        metadata: dflash2_meta,
        tensors: Vec::new(),
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    };
    let dflash2_cfg = muse_dflash_config_value(&dflash2_gguf)
        .expect("Muse-Glimmer 1.5 DFlash2 GGUF config must parse");
    assert_eq!(
        dflash2_cfg["rope_layout"],
        serde_json::json!("half_split"),
        "Muse-Glimmer 1.5 DFlash2 GGUF must declare half_split RoPE layout"
    );
    assert_eq!(dflash2_cfg["conv_kernel_size"], serde_json::json!(2));
    assert_eq!(dflash2_cfg["conv_group_size"], serde_json::json!(16));
    assert_eq!(dflash2_cfg["selector_rank"], serde_json::json!(64));
    assert_eq!(dflash2_cfg["selector_top_k"], serde_json::json!(4));

    // Legacy 1.0 DFlash GGUF (without DFlash2 metadata) must not fabricate `rope_layout`.
    let dflash1_gguf = GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: 0,
        metadata: complete_muse_glimmer_dflash_metadata(),
        tensors: Vec::new(),
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    };
    let dflash1_cfg = muse_dflash_config_value(&dflash1_gguf)
        .expect("Muse-Glimmer 1.0 DFlash GGUF config must parse");
    assert!(
        dflash1_cfg.get("rope_layout").is_none(),
        "legacy 1.0 DFlash GGUF should not inject DFlash2 rope_layout"
    );
}

#[test]
fn floating_point_dflash_still_writes_runtime_metadata() {
    let tensors = complete_muse_glimmer_dflash_tensors();
    let gguf = GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: tensors.len() as u64,
        metadata: complete_muse_glimmer_dflash_metadata(),
        tensors,
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    };
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock after epoch")
        .as_nanos();
    let config_path = std::env::temp_dir().join(format!(
        "mlx-node-muse-dflash-{}-{unique}.json",
        std::process::id()
    ));
    fs::write(
        &config_path,
        serde_json::to_vec(&valid_muse_target_config()).expect("serialize target config"),
    )
    .expect("write primary config");

    let prepared = prepare_muse_secondary_config(&config_path, &gguf, true)
        .expect("prepare floating-point DFlash metadata")
        .expect("DFlash config update");
    let config: serde_json::Value = serde_json::from_str(&prepared).expect("parse prepared config");
    fs::remove_file(&config_path).ok();

    let dflash = config
        .get("dflash_config")
        .expect("floating-point DFlash must still write its config");
    assert_eq!(dflash["block_size"], 16);
    assert_eq!(dflash["target_layers"], serde_json::json!([0, 7, 15]));
    assert_eq!(dflash["mask_token_id"], 201_818);
    assert!(config.get("quantization").is_none());
}

#[test]
fn dflash_preflight_rejects_wrong_architecture_and_target_geometry() {
    let wrong_arch = GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: 0,
        metadata: muse_glimmer_metadata(),
        tensors: Vec::new(),
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    };
    let error = muse_dflash_config_value(&wrong_arch)
        .expect_err("a main-model GGUF cannot be accepted as --draft");
    assert!(error.reason.contains("requires a DFlash GGUF"));

    let mut metadata = complete_muse_glimmer_dflash_metadata();
    metadata.insert(
        "dflash.embedding_length".to_string(),
        GgufMetaValue::Uint32(1),
    );
    let incompatible = GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: 0,
        metadata,
        tensors: Vec::new(),
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    };
    let mut target = valid_muse_target_config();
    target["dflash_config"] =
        muse_dflash_config_value(&incompatible).expect("complete DFlash metadata");
    let error = mlx_core::models::muse_glimmer::config::MuseGlimmerConfig::from_json_str(
        &serde_json::to_string(&target).expect("serialize incompatible target"),
    )
    .expect_err("DFlash hidden size must match the target");
    assert!(error.reason.contains("does not match target hidden_size"));
}

#[test]
fn dflash_descriptor_inventory_matches_runtime_geometry() {
    let config = mlx_core::models::muse_glimmer::config::MuseGlimmerDFlashConfig {
        num_hidden_layers: 5,
        block_size: 16,
        hidden_size: 6656,
        intermediate_size: 1536,
        num_attention_heads: 8,
        num_key_value_heads: 2,
        head_dim: 64,
        sliding_window: 2048,
        max_position_embeddings: 131_072,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        target_layers: vec![0, 7, 15],
        mask_token_id: 201_818,
        causal: false,
        conv_kernel_size: None,
        conv_group_size: None,
        selector_rank: None,
        selector_top_k: None,
        rope_layout: None,
    };
    let gguf_with = |tensors: Vec<GgufTensorInfo>| GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: tensors.len() as u64,
        metadata: complete_muse_glimmer_dflash_metadata(),
        tensors,
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    };

    validate_muse_dflash_tensor_descriptors(
        &gguf_with(complete_muse_glimmer_dflash_tensors()),
        &config,
    )
    .expect("complete descriptor inventory");

    let mut missing = complete_muse_glimmer_dflash_tensors();
    missing.retain(|tensor| tensor.name != "fc.weight");
    let error = validate_muse_dflash_tensor_descriptors(&gguf_with(missing), &config)
        .expect_err("missing context projection must fail");
    assert!(error.reason.contains("missing required tensor 'fc.weight'"));

    let mut wrong_shape = complete_muse_glimmer_dflash_tensors();
    let output = wrong_shape
        .iter_mut()
        .find(|tensor| tensor.name == "blk.2.attn_output.weight")
        .expect("complete descriptor inventory");
    output.dims[0] -= 1;
    let error = validate_muse_dflash_tensor_descriptors(&gguf_with(wrong_shape), &config)
        .expect_err("wrong output projection shape must fail");
    assert!(
        error.reason.contains("blk.2.attn_output.weight")
            && error.reason.contains("expected [6656, 512]"),
        "unexpected shape error: {}",
        error.reason
    );
}

#[test]
#[ignore = "requires the official Muse-Glimmer DFlash GGUF and target config"]
fn real_muse_glimmer_dflash_descriptors_pass_preflight() {
    let input = std::env::var("MLX_TEST_MUSE_GLIMMER_DFLASH_GGUF")
        .expect("set MLX_TEST_MUSE_GLIMMER_DFLASH_GGUF");
    let target = std::env::var("MLX_TEST_MUSE_GLIMMER_MODEL_PATH")
        .expect("set MLX_TEST_MUSE_GLIMMER_MODEL_PATH");
    preflight_muse_dflash_gguf(input, target)
        .expect("official DFlash descriptor inventory must pass preflight");
}

#[test]
fn kquant_dflash_initializes_quantization_for_a_dense_target() {
    let mut tensors = complete_muse_glimmer_dflash_tensors();
    tensors
        .iter_mut()
        .find(|tensor| tensor.name == "blk.0.attn_q.weight")
        .expect("complete DFlash tensor inventory")
        .tensor_type = GgufTensorType::Q4K;
    let gguf = GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: tensors.len() as u64,
        metadata: complete_muse_glimmer_dflash_metadata(),
        tensors,
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    };
    let root = std::env::temp_dir().join(format!(
        "mlx-node-muse-dense-target-quant-draft-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos()
    ));
    fs::create_dir_all(&root).expect("create config directory");
    let config_path = root.join("config.json");
    fs::write(
        &config_path,
        serde_json::to_vec(&valid_muse_target_config()).expect("serialize dense target config"),
    )
    .expect("write dense target config");

    let prepared = prepare_muse_secondary_config(&config_path, &gguf, true)
        .expect("prepare K-quant DFlash with dense target")
        .expect("companion config update");
    let config: serde_json::Value =
        serde_json::from_str(&prepared).expect("parse companion config");
    for block in ["quantization", "quantization_config"] {
        assert_eq!(config[block]["bits"], 4);
        assert_eq!(config[block]["group_size"], 32);
        assert_eq!(config[block]["mode"], "q4k");
        assert_eq!(
            config[block]["language_model.model.layers.0.self_attn.q_proj"]["mode"],
            "q4k"
        );
    }
    assert_eq!(config["dflash_config"]["block_size"], 16);
    fs::remove_dir_all(root).ok();
}

#[test]
fn companion_seed_does_not_rescope_draft_keys_into_the_target_namespace() {
    use mlx_core::models::muse_glimmer::persistence::test_hooks::{
        muse_projection_quant, quant_lookup_prefix,
    };
    use mlx_core::models::quant_dispatch::{
        PerLayerMode, PerLayerQuant, load_quant_settings_from_disk,
    };

    let mut tensors = complete_muse_glimmer_dflash_tensors();
    tensors
        .iter_mut()
        .find(|tensor| tensor.name == "blk.0.attn_q.weight")
        .expect("complete DFlash tensor inventory")
        .tensor_type = GgufTensorType::Q4K;
    let gguf = GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: tensors.len() as u64,
        metadata: complete_muse_glimmer_dflash_metadata(),
        tensors,
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    };
    let root = std::env::temp_dir().join(format!(
        "mlx-node-muse-companion-seed-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos()
    ));
    fs::create_dir_all(&root).expect("create config directory");
    let config_path = root.join("config.json");
    let primary = valid_muse_target_config();
    assert!(
        primary.get("quantization").is_none() && primary.get("quantization_config").is_none(),
        "ANTI-VACUITY: the fixture must carry NEITHER alias, or the companion never seeds \
         the block and nothing below is exercised"
    );
    fs::write(
        &config_path,
        serde_json::to_vec(&primary).expect("serialize dense target config"),
    )
    .expect("write dense target config");

    let prepared = prepare_muse_secondary_config(&config_path, &gguf, true)
        .expect("prepare K-quant DFlash with dense target")
        .expect("companion config update");
    let config: serde_json::Value =
        serde_json::from_str(&prepared).expect("parse companion config");

    assert_eq!(
        config["quantization"], config["quantization_config"],
        "aliases must agree or the loader refuses the checkpoint"
    );
    for block in ["quantization", "quantization_config"] {
        assert_eq!(
            config[block]["language_model.model.layers.0.self_attn.q_proj"]["mode"], "q4k",
            "the draft's own override must survive in '{block}'"
        );
        assert!(
            config[block]
                .get("language_model.model.language_model.layers.0.self_attn.q_proj")
                .is_none(),
            "'{block}' rescoped the draft's own key into the target's namespace: {}",
            config[block]
        );
    }

    fs::write(&config_path, &prepared).expect("write prepared config");
    let (bits, group_size, top_mode, overrides) =
        load_quant_settings_from_disk(&root, 4, 64).expect("load prepared quant settings");
    let default = PerLayerQuant {
        bits,
        group_size,
        mode: top_mode.unwrap_or(PerLayerMode::Affine),
        input_amax: None,
        layout: Default::default(),
    };
    assert_eq!(
        muse_projection_quant("layers.0.self_attn.q_proj", &overrides, default).mode,
        PerLayerMode::Q4K,
        "the draft projection must still resolve to its own K-quant geometry"
    );
    // Spelling-independent: the loader normalizes every config key, so a
    // companion entry under ANY spelling that reduces to a target
    // projection's scoped key silently retypes that projection.
    let layers = config["text_config"]["num_hidden_layers"]
        .as_u64()
        .expect("fixture states the target layer count");
    let mut target_prefixes = vec!["model.language_model.embed_tokens".to_string()];
    for index in 0..layers {
        for projection in [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "self_attn.gate_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ] {
            target_prefixes.push(format!("model.language_model.layers.{index}.{projection}"));
        }
    }
    for prefix in target_prefixes {
        let scoped = quant_lookup_prefix(&prefix);
        assert!(
            !overrides.contains_key(&scoped),
            "a companion profile resolved onto target projection '{prefix}' as '{scoped}'"
        );
    }
    fs::remove_dir_all(root).ok();
}

#[test]
fn a_second_companion_pass_over_a_merged_config_is_refused() {
    let mut tensors = complete_muse_glimmer_dflash_tensors();
    tensors
        .iter_mut()
        .find(|tensor| tensor.name == "blk.0.attn_q.weight")
        .expect("complete DFlash tensor inventory")
        .tensor_type = GgufTensorType::Q4K;
    let gguf = GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: tensors.len() as u64,
        metadata: complete_muse_glimmer_dflash_metadata(),
        tensors,
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    };
    let root = std::env::temp_dir().join(format!(
        "mlx-node-muse-repeat-companion-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos()
    ));
    fs::create_dir_all(&root).expect("create config directory");
    let config_path = root.join("config.json");
    fs::write(
        &config_path,
        serde_json::to_vec(&valid_muse_target_config()).expect("serialize dense target config"),
    )
    .expect("write dense target config");

    let first = prepare_muse_secondary_config(&config_path, &gguf, true)
        .expect("first companion pass")
        .expect("companion config update");
    let merged: serde_json::Value =
        serde_json::from_str(&first).expect("parse merged companion config");
    assert!(
        merged.get("dflash_config").is_some(),
        "ANTI-VACUITY: pass 1 must write the marker the guard keys on"
    );
    for block in ["quantization", "quantization_config"] {
        assert_eq!(
            merged[block]["language_model.model.layers.0.self_attn.q_proj"]["mode"], "q4k",
            "ANTI-VACUITY: pass 1 must record the draft profile in '{block}', or the \
             phantom check below passes on an empty block"
        );
        assert!(
            merged[block]
                .get("language_model.model.language_model.layers.0.self_attn.q_proj")
                .is_none(),
            "ANTI-VACUITY: pass 1 already produced the phantom, so a refused pass 2 \
             would prove nothing: {}",
            merged[block]
        );
    }

    fs::write(&config_path, &first).expect("feed pass 1 output back as the target config");
    let error = prepare_muse_secondary_config(&config_path, &gguf, true)
        .expect_err("a repeated companion merge must be refused");
    assert!(
        error.reason.contains("carries a merged DFlash companion")
            && error
                .reason
                .contains("language_model.model.layers.0.self_attn.q_proj"),
        "unexpected error: {}",
        error.reason
    );
    fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn a_primary_copied_dflash_marker_does_not_refuse_the_draft_pass() {
    if !mlx_core::test_support::in_own_process(
        "utils::gguf::tests::a_primary_copied_dflash_marker_does_not_refuse_the_draft_pass",
    ) {
        return;
    }
    // `--config-dir` at an already converted Muse directory copies that
    // directory's `dflash_config` into the fresh staged output, so the
    // marker on its own does not mean the staged block has been merged.
    let mut tensors = complete_muse_glimmer_dflash_tensors();
    tensors
        .iter_mut()
        .find(|tensor| tensor.name == "blk.0.attn_q.weight")
        .expect("complete DFlash tensor inventory")
        .tensor_type = GgufTensorType::Q4K;
    let draft = GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: tensors.len() as u64,
        metadata: complete_muse_glimmer_dflash_metadata(),
        tensors,
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    };

    let root = std::env::temp_dir().join(format!(
        "mlx-node-muse-copied-marker-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos()
    ));
    let source = root.join("converted");
    let output = root.join("output");
    fs::create_dir_all(&source).expect("create converted source directory");

    // The `--config-dir` directory is a real previous conversion, so its
    // config is exactly what a completed DFlash merge writes.
    let seed = source.join("config.json");
    fs::write(
        &seed,
        serde_json::to_vec(&valid_muse_target_config()).expect("serialize dense target config"),
    )
    .expect("write dense target config");
    let previous = prepare_muse_secondary_config(&seed, &draft, true)
        .expect("previous companion pass")
        .expect("companion config update");
    fs::write(&seed, &previous).expect("install the previous run's merged config");
    let previous: serde_json::Value =
        serde_json::from_str(&previous).expect("parse the previous merged config");
    assert!(
        previous.get("dflash_config").is_some()
            && previous["quantization"]
                .get("language_model.model.layers.0.self_attn.q_proj")
                .is_some(),
        "ANTI-VACUITY: the copied directory must carry both the marker and the previous \
         draft's own override, or nothing below is exercised: {previous}"
    );

    // Two source profiles, so `preserved_source_quantization` names every
    // tensor and the regenerated block is observably in the target
    // namespace rather than merely empty.
    let mut q4_0 = [0u8; 18];
    q4_0[..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
    q4_0[2..].fill(0x87);
    let mut q4_1 = [0u8; 20];
    q4_1[..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
    q4_1[2..4].copy_from_slice(&half::f16::from_f32(-0.25).to_bits().to_le_bytes());
    q4_1[4..].fill(0x87);
    let gguf_data = build_minimal_gguf(
        &[(
            "general.architecture",
            GgufMetaValue::String("muse-glimmer".to_string()),
        )],
        &[
            ("blk.0.attn_q.weight", &[32, 1], GgufTensorType::Q4_0, &q4_0),
            ("blk.1.attn_q.weight", &[32, 1], GgufTensorType::Q4_1, &q4_1),
        ],
    );
    let input = root.join("model.gguf");
    fs::write(&input, gguf_data).expect("write Muse main GGUF");

    convert_gguf_to_safetensors(GgufConversionOptions {
        input_path: input.to_string_lossy().into_owned(),
        output_dir: output.to_string_lossy().into_owned(),
        config_source_dir: Some(source.to_string_lossy().into_owned()),
        dtype: None,
        verbose: Some(false),
        quantize: Some(false),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: None,
        quant_recipe: None,
        imatrix_path: None,
        output_filename: None,
        vlm_key_prefix: Some(false),
        quant_mxfp: Some(false),
        import_k_quants: Some(false),
        native_qwen35_layout: None,
    })
    .await
    .expect("primary Muse conversion");

    let staged_path = output.join("config.json");
    let staged: serde_json::Value =
        serde_json::from_slice(&fs::read(&staged_path).expect("read staged config"))
            .expect("parse staged config");
    assert!(
        staged.get("dflash_config").is_some(),
        "ANTI-VACUITY: the primary pass must copy the marker through, or the draft pass \
         below never reaches the guard: {staged}"
    );
    for block in ["quantization", "quantization_config"] {
        assert!(
            staged[block]
                .as_object()
                .expect("the primary pass rewrites both aliases")
                .keys()
                .all(|key| !key.starts_with("language_model.model.layers.")),
            "the primary pass kept the previous draft's overrides in '{block}': {}",
            staged[block]
        );
        assert_eq!(
            staged[block]["language_model.model.language_model.layers.0.self_attn.q_proj"]["mode"],
            "affine",
            "the regenerated block must describe the new weights in the target namespace"
        );
    }

    let prepared = prepare_muse_secondary_config(&staged_path, &draft, true)
        .expect("a primary-copied marker must not refuse the draft pass")
        .expect("companion config update");
    let merged: serde_json::Value =
        serde_json::from_str(&prepared).expect("parse merged companion config");
    fs::remove_dir_all(root).ok();

    for block in ["quantization", "quantization_config"] {
        assert_eq!(
            merged[block]["language_model.model.layers.0.self_attn.q_proj"]["mode"], "q4k",
            "the draft's own override must land in '{block}'"
        );
        assert_eq!(
            merged[block]["language_model.model.language_model.layers.0.self_attn.q_proj"]["mode"],
            "affine",
            "the target's regenerated override must survive in '{block}'"
        );
    }
}

#[tokio::test]
async fn a_dense_primary_keeps_the_copied_block_so_the_draft_pass_is_refused() {
    if !mlx_core::test_support::in_own_process(
        "utils::gguf::tests::a_dense_primary_keeps_the_copied_block_so_the_draft_pass_is_refused",
    ) {
        return;
    }
    // The sibling test above covers a primary that rebuilds the block. A
    // primary whose GGUF carries no quantized tensor and that is not asked
    // to quantize writes neither alias, so the previous run's block reaches
    // the staged output verbatim — draft overrides included, in the
    // namespace a target override also uses.
    let mut tensors = complete_muse_glimmer_dflash_tensors();
    tensors
        .iter_mut()
        .find(|tensor| tensor.name == "blk.0.attn_q.weight")
        .expect("complete DFlash tensor inventory")
        .tensor_type = GgufTensorType::Q4K;
    let draft = GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: tensors.len() as u64,
        metadata: complete_muse_glimmer_dflash_metadata(),
        tensors,
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    };

    let root = std::env::temp_dir().join(format!(
        "mlx-node-muse-dense-primary-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos()
    ));
    let source = root.join("converted");
    let output = root.join("output");
    fs::create_dir_all(&source).expect("create converted source directory");

    let seed = source.join("config.json");
    fs::write(
        &seed,
        serde_json::to_vec(&valid_muse_target_config()).expect("serialize dense target config"),
    )
    .expect("write dense target config");
    let previous = prepare_muse_secondary_config(&seed, &draft, true)
        .expect("previous companion pass")
        .expect("companion config update");
    fs::write(&seed, &previous).expect("install the previous run's merged config");
    let previous: serde_json::Value =
        serde_json::from_str(&previous).expect("parse the previous merged config");
    assert!(
        previous.get("dflash_config").is_some()
            && previous["quantization"]
                .get("language_model.model.layers.0.self_attn.q_proj")
                .is_some(),
        "ANTI-VACUITY: the copied directory must carry both the marker and the previous \
         draft's own override, or nothing below is exercised: {previous}"
    );

    let f16_weight = vec![0u8; 32 * 2];
    let gguf_data = build_minimal_gguf(
        &[(
            "general.architecture",
            GgufMetaValue::String("muse-glimmer".to_string()),
        )],
        &[(
            "blk.0.attn_q.weight",
            &[32, 1],
            GgufTensorType::F16,
            &f16_weight,
        )],
    );
    let input = root.join("model.gguf");
    fs::write(&input, gguf_data).expect("write Muse main GGUF");

    let primary = parse_gguf(input.to_string_lossy().into_owned()).expect("parse Muse main GGUF");
    assert!(
        preserved_source_quantization(&primary, true, &std::collections::BTreeSet::new())
            .expect("primary source quantization")
            .is_none(),
        "ANTI-VACUITY: the primary GGUF must be entirely dense, or the conversion takes \
         the rebuilding arm the sibling test already covers"
    );

    convert_gguf_to_safetensors(GgufConversionOptions {
        input_path: input.to_string_lossy().into_owned(),
        output_dir: output.to_string_lossy().into_owned(),
        config_source_dir: Some(source.to_string_lossy().into_owned()),
        dtype: None,
        verbose: Some(false),
        quantize: Some(false),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: None,
        quant_recipe: None,
        imatrix_path: None,
        output_filename: None,
        vlm_key_prefix: Some(false),
        quant_mxfp: Some(false),
        import_k_quants: Some(false),
        native_qwen35_layout: None,
    })
    .await
    .expect("primary Muse conversion");

    let staged_path = output.join("config.json");
    let staged: serde_json::Value =
        serde_json::from_slice(&fs::read(&staged_path).expect("read staged config"))
            .expect("parse staged config");
    for block in ["quantization", "quantization_config"] {
        assert_eq!(
            staged[block], previous[block],
            "a dense primary must leave '{block}' exactly as --config-dir wrote it"
        );
    }

    let error = prepare_muse_secondary_config(&staged_path, &draft, true)
        .expect_err("a copied draft override must refuse the draft pass");
    fs::remove_dir_all(root).ok();
    assert!(
        error.reason.contains("carries a merged DFlash companion")
            && error
                .reason
                .contains("language_model.model.layers.0.self_attn.q_proj"),
        "unexpected error: {}",
        error.reason
    );
}

#[test]
fn a_copied_draft_override_refuses_even_a_vision_companion() {
    // The rescope walks the TARGET block, not the companion's own profiles,
    // so a vision pass over a block that still holds the previous draft's
    // entries invents the same phantom a second draft pass would.
    let mut draft_tensors = complete_muse_glimmer_dflash_tensors();
    draft_tensors
        .iter_mut()
        .find(|tensor| tensor.name == "blk.0.attn_q.weight")
        .expect("complete DFlash tensor inventory")
        .tensor_type = GgufTensorType::Q4K;
    let draft = GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: draft_tensors.len() as u64,
        metadata: complete_muse_glimmer_dflash_metadata(),
        tensors: draft_tensors,
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    };
    let vision = GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: 1,
        metadata: muse_glimmer_mmproj_metadata(),
        tensors: vec![GgufTensorInfo {
            name: "v.blk.0.attn_q.weight".to_string(),
            n_dims: 2,
            dims: vec![1536, 1536],
            tensor_type: GgufTensorType::Q4K,
            offset: 0,
        }],
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    };

    let root = std::env::temp_dir().join(format!(
        "mlx-node-muse-vision-after-merge-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos()
    ));
    fs::create_dir_all(&root).expect("create config directory");
    let config_path = root.join("config.json");
    fs::write(
        &config_path,
        serde_json::to_vec(&valid_muse_target_config()).expect("serialize dense target config"),
    )
    .expect("write dense target config");
    let merged = prepare_muse_secondary_config(&config_path, &draft, true)
        .expect("draft pass")
        .expect("companion config update");
    fs::write(&config_path, &merged).expect("install the merged config");
    let on_disk: serde_json::Value =
        serde_json::from_slice(&fs::read(&config_path).expect("read back merged config"))
            .expect("parse merged config");
    assert!(
        on_disk.get("dflash_config").is_some()
            && on_disk["quantization"]
                .get("language_model.model.layers.0.self_attn.q_proj")
                .is_some(),
        "ANTI-VACUITY: the config this pass reads must carry both the marker and an \
         unattributable entry, or the refusal below proves nothing: {on_disk}"
    );

    let error = prepare_muse_secondary_config(&config_path, &vision, true)
        .expect_err("a vision pass must not rescope the previous draft's overrides");
    fs::remove_dir_all(root).ok();
    assert!(
        error.reason.contains("carries a merged DFlash companion")
            && error
                .reason
                .contains("language_model.model.layers.0.self_attn.q_proj"),
        "unexpected error: {}",
        error.reason
    );
}

#[test]
fn a_quantized_mmproj_companion_is_not_refused_by_the_dflash_guard() {
    // The marker alone is not the signal: this block holds no entry under
    // the namespace the rescope walks, so a mixed-quant mmproj must still
    // record its own modes.
    let tensors = vec![
        GgufTensorInfo {
            name: "v.blk.0.attn_q.weight".to_string(),
            n_dims: 2,
            dims: vec![1536, 1536],
            tensor_type: GgufTensorType::Q4K,
            offset: 0,
        },
        GgufTensorInfo {
            name: "v.blk.0.attn_out.weight".to_string(),
            n_dims: 2,
            dims: vec![1536, 1536],
            tensor_type: GgufTensorType::Q6K,
            offset: 0,
        },
    ];
    let gguf = GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: tensors.len() as u64,
        metadata: muse_glimmer_mmproj_metadata(),
        tensors,
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    };
    let root = std::env::temp_dir().join(format!(
        "mlx-node-muse-mmproj-after-dflash-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos()
    ));
    fs::create_dir_all(&root).expect("create config directory");
    let config_path = root.join("config.json");
    let mut primary = valid_muse_target_config();
    primary["dflash_config"] = serde_json::json!({"block_size": 16});
    fs::write(
        &config_path,
        serde_json::to_vec(&primary).expect("serialize merged target config"),
    )
    .expect("write merged target config");
    let on_disk: serde_json::Value =
        serde_json::from_slice(&fs::read(&config_path).expect("read back target config"))
            .expect("parse target config");
    assert!(
        on_disk.get("dflash_config").is_some(),
        "ANTI-VACUITY: the config this pass reads must carry the marker, or the guard is \
         never reached and the 'is_dflash' conjunct goes unobserved"
    );

    let prepared = prepare_muse_secondary_config(&config_path, &gguf, true)
        .expect("a vision companion writes no draft profiles and must not be refused")
        .expect("companion config update");
    let config: serde_json::Value =
        serde_json::from_str(&prepared).expect("parse companion config");
    fs::remove_dir_all(root).ok();

    for block in ["quantization", "quantization_config"] {
        assert_eq!(
            config[block]["language_model.model.vision_tower.layers.0.attn.q_proj"]["mode"],
            "q4k"
        );
        assert_eq!(
            config[block]["language_model.model.vision_tower.layers.0.attn.proj"]["mode"],
            "q6k"
        );
    }
}

#[test]
fn a_null_dflash_marker_does_not_refuse_the_first_companion_pass() {
    // `dflash_config` is optional, so a config may spell its absence out as
    // an explicit null. The loader reads that as no companion, and the
    // guard has to agree: an unscoped target override beside a null marker
    // is the target's own, not a previous draft pass's.
    let mut tensors = complete_muse_glimmer_dflash_tensors();
    tensors
        .iter_mut()
        .find(|tensor| tensor.name == "blk.0.attn_q.weight")
        .expect("complete DFlash tensor inventory")
        .tensor_type = GgufTensorType::Q4K;
    let gguf = GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: tensors.len() as u64,
        metadata: complete_muse_glimmer_dflash_metadata(),
        tensors,
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    };
    let root = std::env::temp_dir().join(format!(
        "mlx-node-muse-null-dflash-marker-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos()
    ));
    fs::create_dir_all(&root).expect("create config directory");
    let config_path = root.join("config.json");
    let target = serde_json::json!({"bits": 6, "group_size": 16, "mode": "q6k"});
    let mut primary = valid_muse_target_config();
    primary["dflash_config"] = serde_json::Value::Null;
    for alias in ["quantization", "quantization_config"] {
        primary[alias] = serde_json::json!({
            "bits": 6,
            "group_size": 16,
            "mode": "q6k",
            "language_model.model.layers.0.self_attn.q_proj": target.clone(),
        });
    }
    fs::write(
        &config_path,
        serde_json::to_vec(&primary).expect("serialize primary config"),
    )
    .expect("write primary config");

    let raw = fs::read_to_string(&config_path).expect("read back primary config");
    let on_disk: serde_json::Value = serde_json::from_str(&raw).expect("parse primary config");
    assert_eq!(
        on_disk.get("dflash_config"),
        Some(&serde_json::Value::Null),
        "ANTI-VACUITY: the config this pass reads must carry the marker key with a null \
         value, or key presence and a real companion are indistinguishable here: {on_disk}"
    );
    assert!(
        on_disk["quantization"]
            .get("language_model.model.layers.0.self_attn.q_proj")
            .is_some(),
        "ANTI-VACUITY: the block must hold an unscoped entry, or the guard's second \
         conjunct is never reached: {on_disk}"
    );
    assert!(
        mlx_core::models::muse_glimmer::config::MuseGlimmerConfig::from_json_str(&raw)
            .expect("the null-marker config must still load")
            .dflash_config
            .is_none(),
        "ANTI-VACUITY: the loader must read the null as absent, or this config does \
         describe a merged companion and refusing it is right"
    );

    let prepared = prepare_muse_secondary_config(&config_path, &gguf, true)
        .expect("a null marker is not a merged companion")
        .expect("companion config update");
    let config: serde_json::Value =
        serde_json::from_str(&prepared).expect("parse companion config");
    fs::remove_dir_all(root).ok();

    assert_eq!(
        config["quantization"], config["quantization_config"],
        "aliases must agree or the loader refuses the checkpoint"
    );
    for block in ["quantization", "quantization_config"] {
        assert_eq!(config[block]["mode"], "q6k");
        assert_eq!(
            config[block]["language_model.model.language_model.layers.0.self_attn.q_proj"]["mode"],
            "q6k",
            "the target override must be rescoped, not dropped"
        );
        assert_eq!(
            config[block]["language_model.model.layers.0.self_attn.q_proj"]["mode"], "q4k",
            "the draft profile owns the unscoped namespace after the rescope"
        );
    }
    assert_eq!(config["dflash_config"]["block_size"], 16);
}

#[test]
fn companion_quantization_keeps_target_and_dflash_layers_distinct() {
    let mut tensors = complete_muse_glimmer_dflash_tensors();
    tensors
        .iter_mut()
        .find(|tensor| tensor.name == "blk.0.attn_q.weight")
        .expect("complete DFlash tensor inventory")
        .tensor_type = GgufTensorType::Q4K;
    let gguf = GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: tensors.len() as u64,
        metadata: complete_muse_glimmer_dflash_metadata(),
        tensors,
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    };
    let root = std::env::temp_dir().join(format!(
        "mlx-node-muse-quant-scope-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos()
    ));
    fs::create_dir_all(&root).expect("create config directory");
    let config_path = root.join("config.json");
    let target = serde_json::json!({"bits": 6, "group_size": 16, "mode": "q6k"});
    let mut primary = valid_muse_target_config();
    primary["quantization"] = serde_json::json!({
        "bits": 6,
        "group_size": 16,
        "mode": "q6k",
        "language_model.model.layers.0.self_attn.q_proj": target.clone(),
    });
    primary["quantization_config"] = serde_json::json!({
        "bits": 6,
        "group_size": 16,
        "mode": "q6k",
        "language_model.model.layers.0.self_attn.q_proj": target,
    });
    fs::write(
        &config_path,
        serde_json::to_vec(&primary).expect("serialize primary config"),
    )
    .expect("write primary config");

    let prepared = prepare_muse_secondary_config(&config_path, &gguf, true)
        .expect("prepare companion quantization")
        .expect("companion config update");
    let config: serde_json::Value =
        serde_json::from_str(&prepared).expect("parse companion config");
    for block in ["quantization", "quantization_config"] {
        assert_eq!(
            config[block]["language_model.model.language_model.layers.0.self_attn.q_proj"]["mode"],
            "q6k"
        );
        assert_eq!(
            config[block]["language_model.model.layers.0.self_attn.q_proj"]["mode"],
            "q4k"
        );
    }
    fs::remove_dir_all(root).ok();
}

#[test]
fn single_alias_target_does_not_produce_disagreeing_companion_aliases() {
    // convert emits only `quantization`. Seeding the absent alias from the
    // companion block instead of the sibling made the two disagree, and
    // `select_quantization_block` rejects that outright — the model would
    // not load at all.
    let mut tensors = complete_muse_glimmer_dflash_tensors();
    tensors
        .iter_mut()
        .find(|tensor| tensor.name == "blk.0.attn_q.weight")
        .expect("complete DFlash tensor inventory")
        .tensor_type = GgufTensorType::Q4K;
    let gguf = GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: tensors.len() as u64,
        metadata: complete_muse_glimmer_dflash_metadata(),
        tensors,
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    };

    let root = std::env::temp_dir().join(format!(
        "mlx-node-muse-single-alias-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos()
    ));
    fs::create_dir_all(&root).expect("create config directory");
    let config_path = root.join("config.json");
    let mut primary = valid_muse_target_config();
    primary["quantization"] = serde_json::json!({
        "bits": 6,
        "group_size": 16,
        "mode": "q6k",
        "language_model.model.layers.0.self_attn.q_proj": {
            "bits": 6, "group_size": 16, "mode": "q6k"
        },
    });
    assert!(
        primary.get("quantization_config").is_none(),
        "ANTI-VACUITY: the fixture must carry exactly ONE alias, or this \
         test cannot observe the divergence"
    );
    fs::write(
        &config_path,
        serde_json::to_vec(&primary).expect("serialize primary config"),
    )
    .expect("write primary config");

    let prepared = prepare_muse_secondary_config(&config_path, &gguf, true)
        .expect("prepare companion quantization")
        .expect("companion config update");
    let config: serde_json::Value =
        serde_json::from_str(&prepared).expect("parse companion config");

    assert_eq!(
        config["quantization"], config["quantization_config"],
        "aliases must agree or the loader refuses the checkpoint"
    );
    // The seed came from the sibling, so the target's own geometry and its
    // rescoped override survive in both.
    for block in ["quantization", "quantization_config"] {
        assert_eq!(config[block]["mode"], "q6k");
        assert_eq!(
            config[block]["language_model.model.language_model.layers.0.self_attn.q_proj"]["mode"],
            "q6k"
        );
        assert_eq!(
            config[block]["language_model.model.layers.0.self_attn.q_proj"]["mode"],
            "q4k"
        );
    }
    fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn invalid_dflash_metadata_does_not_replace_an_existing_sidecar() {
    if !mlx_core::test_support::in_own_process(
        "utils::gguf::tests::invalid_dflash_metadata_does_not_replace_an_existing_sidecar",
    ) {
        return;
    }
    let root = std::env::temp_dir().join(format!(
        "mlx-node-muse-dflash-preflight-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos()
    ));
    let output = root.join("output");
    fs::create_dir_all(&output).expect("create output directory");
    fs::write(output.join("config.json"), "{}").expect("write primary config");
    let sidecar = output.join("draft.safetensors");
    let sentinel = b"previous valid DFlash sidecar";
    fs::write(&sidecar, sentinel).expect("write sidecar sentinel");

    let scalar = 1.0f32.to_le_bytes();
    let gguf = build_minimal_gguf(
        &[(
            "general.architecture",
            GgufMetaValue::String("dflash".to_string()),
        )],
        &[("output_norm.weight", &[1], GgufTensorType::F32, &scalar)],
    );
    let input = root.join("draft.gguf");
    fs::write(&input, gguf).expect("write malformed DFlash GGUF");

    let outcome = convert_gguf_to_safetensors(GgufConversionOptions {
        input_path: input.to_string_lossy().into_owned(),
        output_dir: output.to_string_lossy().into_owned(),
        config_source_dir: None,
        dtype: None,
        verbose: Some(false),
        quantize: Some(false),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: None,
        quant_recipe: None,
        imatrix_path: None,
        output_filename: Some("draft.safetensors".to_string()),
        vlm_key_prefix: Some(false),
        quant_mxfp: Some(false),
        import_k_quants: Some(true),
        native_qwen35_layout: None,
    })
    .await;
    let error = match outcome {
        Ok(_) => panic!("missing DFlash metadata must fail preflight"),
        Err(error) => error,
    };
    assert!(
        error.reason.contains("target_layers"),
        "unexpected preflight error: {}",
        error.reason
    );
    assert_eq!(
        fs::read(&sidecar).expect("read preserved sidecar"),
        sentinel,
        "failed companion validation replaced the existing sidecar"
    );
    fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn incomplete_dflash_inventory_fails_preflight_and_preserves_sidecar() {
    if !mlx_core::test_support::in_own_process(
        "utils::gguf::tests::incomplete_dflash_inventory_fails_preflight_and_preserves_sidecar",
    ) {
        return;
    }
    let root = std::env::temp_dir().join(format!(
        "mlx-node-muse-dflash-inventory-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos()
    ));
    let output = root.join("output");
    fs::create_dir_all(&output).expect("create output directory");
    fs::write(
        output.join("config.json"),
        serde_json::to_vec(&valid_muse_target_config()).expect("serialize target config"),
    )
    .expect("write primary config");
    let sidecar = output.join("draft.safetensors");
    let sentinel = b"previous complete DFlash sidecar";
    fs::write(&sidecar, sentinel).expect("write sidecar sentinel");

    let scalar = 1.0f32.to_le_bytes();
    let gguf = build_minimal_gguf(
        &[
            (
                "general.architecture",
                GgufMetaValue::String("dflash".to_string()),
            ),
            ("dflash.block_count", GgufMetaValue::Uint32(5)),
            ("dflash.block_size", GgufMetaValue::Uint32(16)),
            ("dflash.embedding_length", GgufMetaValue::Uint32(6656)),
            ("dflash.feed_forward_length", GgufMetaValue::Uint32(1536)),
            ("dflash.attention.head_count", GgufMetaValue::Uint32(8)),
            ("dflash.attention.head_count_kv", GgufMetaValue::Uint32(2)),
            ("dflash.attention.key_length", GgufMetaValue::Uint32(64)),
            (
                "dflash.attention.sliding_window",
                GgufMetaValue::Uint32(2048),
            ),
            ("dflash.context_length", GgufMetaValue::Uint32(131_072)),
            (
                "dflash.target_layers",
                GgufMetaValue::ArrayI32(vec![1, 8, 16]),
            ),
            (
                "dflash.attention.layer_norm_rms_epsilon",
                GgufMetaValue::Float32(1e-6),
            ),
            ("dflash.rope.freq_base", GgufMetaValue::Float32(10_000.0)),
            (
                "tokenizer.ggml.mask_token_id",
                GgufMetaValue::Uint32(201_818),
            ),
        ],
        &[("output_norm.weight", &[6656], GgufTensorType::F32, &scalar)],
    );
    let input = root.join("draft.gguf");
    fs::write(&input, gguf).expect("write incomplete DFlash GGUF");

    let error = preflight_muse_dflash_gguf(
        input.to_string_lossy().into_owned(),
        output.to_string_lossy().into_owned(),
    )
    .expect_err("preflight must reject an incomplete tensor inventory");
    assert!(error.reason.contains("missing required tensor 'fc.weight'"));

    let outcome = convert_gguf_to_safetensors(GgufConversionOptions {
        input_path: input.to_string_lossy().into_owned(),
        output_dir: output.to_string_lossy().into_owned(),
        config_source_dir: None,
        dtype: None,
        verbose: Some(false),
        quantize: Some(false),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: None,
        quant_recipe: None,
        imatrix_path: None,
        output_filename: Some("draft.safetensors".to_string()),
        vlm_key_prefix: Some(false),
        quant_mxfp: Some(false),
        import_k_quants: Some(true),
        native_qwen35_layout: None,
    })
    .await;
    let error = match outcome {
        Ok(_) => panic!("direct conversion must reject incomplete DFlash"),
        Err(error) => error,
    };
    assert!(error.reason.contains("missing required tensor 'fc.weight'"));
    assert_eq!(
        fs::read(&sidecar).expect("read preserved sidecar"),
        sentinel,
        "incomplete companion replaced the existing sidecar"
    );
    fs::remove_dir_all(root).ok();
}

#[test]
fn gemma4_mapping_keeps_four_norms_distinct_and_drops_rope_cache() {
    let metadata = gemma4_metadata();
    let cases = [
        (
            "blk.7.attn_norm.weight",
            Some("model.layers.7.input_layernorm.weight"),
        ),
        (
            "blk.7.post_attention_norm.weight",
            Some("model.layers.7.post_attention_layernorm.weight"),
        ),
        (
            "blk.7.ffn_norm.weight",
            Some("model.layers.7.pre_feedforward_layernorm.weight"),
        ),
        (
            "blk.7.post_ffw_norm.weight",
            Some("model.layers.7.post_feedforward_layernorm.weight"),
        ),
        (
            "blk.7.layer_output_scale.weight",
            Some("model.layers.7.layer_scalar"),
        ),
        ("rope_freqs.weight", None),
    ];
    for (source, expected) in cases {
        assert_eq!(
            gguf_name_to_hf_for_metadata(source, &metadata).as_deref(),
            expected,
            "mapping mismatch for {source}"
        );
    }
}

#[test]
fn gemma4_mapping_rejects_destination_collisions() {
    let weights = HashMap::from([
        (
            "blk.0.ffn_norm.weight".to_string(),
            MxArray::from_float32(&[1.0], &[1]).unwrap(),
        ),
        (
            "model.layers.0.pre_feedforward_layernorm.weight".to_string(),
            MxArray::from_float32(&[2.0], &[1]).unwrap(),
        ),
    ]);
    let err = match remap_keys(weights, &gemma4_metadata()) {
        Ok(_) => panic!("colliding Gemma4 keys unexpectedly remapped"),
        Err(err) => err,
    };
    let message = format!("{err}");
    assert!(message.contains("GGUF key remap collision"));
    assert!(message.contains("blk.0.ffn_norm.weight"));
    assert!(message.contains("model.layers.0.pre_feedforward_layernorm.weight"));
    assert!(message.contains("model.layers.0.pre_feedforward_layernorm.weight'"));
}

#[test]
fn gemma4_mmproj_mapping_and_layout_match_unified_checkpoint() {
    let metadata = gemma4_mmproj_metadata();
    let raw = HashMap::from([
        (
            "v.patch_embd.weight".to_string(),
            MxArray::from_float32(&(0..12).map(|v| v as f32).collect::<Vec<_>>(), &[1, 12])
                .unwrap(),
        ),
        (
            "v.patch_norm.1.weight".to_string(),
            MxArray::from_float32(&(0..12).map(|v| v as f32).collect::<Vec<_>>(), &[12]).unwrap(),
        ),
        (
            "v.position_embd.weight".to_string(),
            MxArray::from_float32(&[0.0, 1.0, 2.0, 3.0], &[2, 2, 1]).unwrap(),
        ),
        (
            "mm.input_projection.weight".to_string(),
            MxArray::from_float32(&[5.0], &[1, 1]).unwrap(),
        ),
        (
            "mm.a.input_projection.weight".to_string(),
            MxArray::from_float32(&[6.0], &[1, 1]).unwrap(),
        ),
    ]);

    let mut weights = remap_keys(raw, &metadata).unwrap();
    fixup_gemma4_mmproj_layout(&mut weights, &metadata).unwrap();

    let patch = weights
        .get("model.vision_embedder.patch_dense.weight")
        .unwrap();
    assert_eq!(patch.shape().unwrap().as_ref(), &[1, 12]);
    assert_eq!(
        patch
            .to_float32()
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        vec![0.0, 4.0, 8.0, 1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0]
    );

    assert_eq!(
        weights
            .get("model.vision_embedder.patch_ln1.weight")
            .unwrap()
            .to_float32()
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        vec![0.0, 4.0, 8.0, 1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0]
    );

    let position = weights.get("model.vision_embedder.pos_embedding").unwrap();
    assert_eq!(position.shape().unwrap().as_ref(), &[2, 2, 1]);
    assert_eq!(
        position
            .to_float32()
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        vec![0.0, 2.0, 1.0, 3.0]
    );
    assert!(weights.contains_key("model.embed_vision.embedding_projection.weight"));
    assert!(weights.contains_key("model.embed_audio.embedding_projection.weight"));
}

#[test]
fn gemma4v_mmproj_mapping_covers_the_tower_and_drops_unknown_tensors() {
    let metadata = gemma4v_mmproj_metadata();
    for (suffix, mapped) in [
        ("attn_q.weight", "self_attn.q_proj.weight"),
        ("attn_k.weight", "self_attn.k_proj.weight"),
        ("attn_v.weight", "self_attn.v_proj.weight"),
        ("attn_out.weight", "self_attn.o_proj.weight"),
        ("attn_q_norm.weight", "self_attn.q_norm.weight"),
        ("attn_k_norm.weight", "self_attn.k_norm.weight"),
        ("ln1.weight", "input_layernorm.weight"),
        ("attn_post_norm.weight", "post_attention_layernorm.weight"),
        ("ln2.weight", "pre_feedforward_layernorm.weight"),
        ("ffn_post_norm.weight", "post_feedforward_layernorm.weight"),
        ("ffn_gate.weight", "mlp.gate_proj.weight"),
        ("ffn_up.weight", "mlp.up_proj.weight"),
        ("ffn_down.weight", "mlp.down_proj.weight"),
    ] {
        let source = format!("v.blk.26.{suffix}");
        assert_eq!(
            gguf_name_to_hf_for_metadata(&source, &metadata),
            Some(format!("model.vision_tower.encoder.layers.26.{mapped}")),
            "mapping mismatch for {source}"
        );
    }
    let cases = [
        (
            "v.patch_embd.weight",
            Some("model.vision_tower.patch_embedder.input_proj.weight"),
        ),
        (
            "v.position_embd.weight",
            Some("model.vision_tower.patch_embedder.position_embedding_table"),
        ),
        ("v.std_bias", Some("model.vision_tower.std_bias")),
        ("v.std_scale", Some("model.vision_tower.std_scale")),
        (
            "mm.input_projection.weight",
            Some("model.embed_vision.embedding_projection.weight"),
        ),
        (
            "mm.input_projection.scales",
            Some("model.embed_vision.embedding_projection.scales"),
        ),
        (
            "mm.input_projection.biases",
            Some("model.embed_vision.embedding_projection.biases"),
        ),
        // Outside the tower's fixed inventory: dropped, not mislabeled
        // into the Qwen-VL merger names the generic fallback would emit.
        ("v.blk.0.attn_q.scales", None),
        ("v.blk.0.attn_qkv.weight", None),
        ("v.blk.0", None),
        ("v.pre_ln.weight", None),
        ("v.post_ln.weight", None),
        ("v.patch_embd.bias", None),
        ("mm.0.weight", None),
        ("mm.a.input_projection.weight", None),
        ("token_embd.weight", None),
        ("blk.0.attn_q.weight", None),
    ];
    for (source, expected) in cases {
        assert_eq!(
            gguf_name_to_hf_for_metadata(source, &metadata).as_deref(),
            expected,
            "mapping mismatch for {source}"
        );
    }
}

#[test]
fn gemma4v_mmproj_layout_flattens_the_conv_kernel_and_keeps_positions() {
    let metadata = gemma4v_mmproj_metadata();
    // `parse_gguf` reverses ggml dims (`mlx_shape`), so the file's
    // [2, 2, 3, 1] conv kernel arrives as row-major [1, 3, 2, 2] =
    // [hidden, channels, patch_h, patch_w].
    let mut weights = HashMap::from([
        (
            "model.vision_tower.patch_embedder.input_proj.weight".to_string(),
            MxArray::from_float32(
                &(0..12).map(|v| v as f32).collect::<Vec<_>>(),
                &[1, 3, 2, 2],
            )
            .unwrap(),
        ),
        (
            "model.vision_tower.patch_embedder.position_embedding_table".to_string(),
            MxArray::from_float32(&[0.0, 1.0, 2.0, 3.0], &[2, 2, 1]).unwrap(),
        ),
    ]);
    fixup_gemma4v_mmproj_layout(&mut weights, &metadata).unwrap();

    let patch = weights
        .get("model.vision_tower.patch_embedder.input_proj.weight")
        .unwrap();
    // [out, C, H, W] → [out, H, W, C] → flatten to the HWC-ordered
    // [hidden, patch*patch*channels] Linear contract.
    assert_eq!(patch.shape().unwrap().as_ref(), &[1, 12]);
    assert_eq!(
        patch
            .to_float32()
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        vec![0.0, 4.0, 8.0, 1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0]
    );

    // ggml [hidden, positions, 2] already reverses to the checkpoint's
    // [2, positions, hidden] — value order is a strict passthrough.
    let position = weights
        .get("model.vision_tower.patch_embedder.position_embedding_table")
        .unwrap();
    assert_eq!(position.shape().unwrap().as_ref(), &[2, 2, 1]);
    assert_eq!(
        position
            .to_float32()
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        vec![0.0, 1.0, 2.0, 3.0]
    );
}

#[test]
fn q4_source_metadata_is_affine_four_bit_group_32_without_requantizing() {
    let gguf = GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: 2,
        metadata: gemma4_metadata(),
        tensors: vec![
            GgufTensorInfo {
                name: "blk.0.attn_q.weight".to_string(),
                n_dims: 2,
                dims: vec![32, 1],
                tensor_type: GgufTensorType::Q4_0,
                offset: 0,
            },
            GgufTensorInfo {
                name: "output_norm.weight".to_string(),
                n_dims: 1,
                dims: vec![1],
                tensor_type: GgufTensorType::F32,
                offset: 32,
            },
        ],
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    };
    let quant = preserved_source_quantization(&gguf, false, &std::collections::BTreeSet::new())
        .unwrap()
        .unwrap();
    assert_eq!(quant["bits"], 4);
    assert_eq!(quant["group_size"], 32);
    assert_eq!(quant["mode"], "affine");
    // Q4_0 blocks are `d * (q - 8)`, so the config carries the zero point
    // the loader needs to rebuild the omitted `.biases`.
    assert_eq!(quant[SYMMETRIC_ZERO_POINT_KEY], 8);
    // A file of one profile still needs no per-tensor entries.
    assert_eq!(quant.as_object().unwrap().len(), 4);
}

/// Tensor descriptors only — `preserved_source_quantization` reads names
/// and types, never payload bytes.
fn source_quant_fixture(tensors: &[(&str, GgufTensorType)]) -> GgufFile {
    GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: tensors.len() as u64,
        metadata: HashMap::new(),
        tensors: tensors
            .iter()
            .enumerate()
            .map(|(i, (name, tensor_type))| GgufTensorInfo {
                name: (*name).to_string(),
                n_dims: 2,
                dims: vec![256, 1],
                tensor_type: *tensor_type,
                offset: i as u64 * 256,
            })
            .collect(),
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    }
}

/// The layers a healthy Gemma4 checkpoint of `n` blocks runs as global: KV
/// heads drop to 1 on every sixth layer, matching
/// `gemma-4-12b-it-qat-q4_0.gguf`, whose `head_count_kv` is
/// `[8,8,8,8,8,1, 8,8,8,8,8,1, …]`.
fn healthy_global_layers(n: u32) -> Vec<u32> {
    (0..n).filter(|layer| (layer + 1) % 6 == 0).collect()
}

/// Layer names for `n` decoder layers, where every layer listed in
/// `global` is written without an `attn_v` tensor, paired with the header a
/// healthy `n`-block Gemma4 checkpoint carries.
///
/// The tensor list and the header are supplied independently on purpose:
/// truncation and corruption remove tensors, they do not rewrite the
/// header, so a damaged checkpoint is exactly a `global` that disagrees
/// with `gemma4.attention.head_count_kv`. Tests that need a damaged header
/// instead mutate `metadata` on the returned file.
fn kv_layout_fixture(n: u32, global: &[u32]) -> GgufFile {
    let mut names = Vec::new();
    for layer in 0..n {
        names.push(format!("blk.{layer}.attn_q.weight"));
        names.push(format!("blk.{layer}.attn_k.weight"));
        if !global.contains(&layer) {
            names.push(format!("blk.{layer}.attn_v.weight"));
        }
        names.push(format!("blk.{layer}.attn_output.weight"));
    }
    let refs: Vec<(&str, GgufTensorType)> = names
        .iter()
        .map(|n| (n.as_str(), GgufTensorType::Q4_0))
        .collect();
    let mut gguf = source_quant_fixture(&refs);
    let healthy = healthy_global_layers(n);
    let head_count_kv: Vec<i32> = (0..n)
        .map(|layer| if healthy.contains(&layer) { 1 } else { 8 })
        .collect();
    gguf.metadata = HashMap::from([
        (
            "general.architecture".to_string(),
            GgufMetaValue::String("gemma4".to_string()),
        ),
        ("gemma4.block_count".to_string(), GgufMetaValue::Uint32(n)),
        (
            "gemma4.attention.head_count_kv".to_string(),
            GgufMetaValue::ArrayI32(head_count_kv),
        ),
    ]);
    gguf
}

/// The shape of Google's `gemma-4-12b-it-qat-q4_0-gguf`: 48 layers, every
/// sixth one written without `attn_v` because it takes V from the key
/// projection.
///
/// The positions are the point, not just the count. `attention_k_eq_v` only
/// applies to layers the config calls `full_attention`, and the loader's
/// fallback period of 5 puts those at 4, 9, 14 … — so with the flag set but
/// the array missing, layer 5 reads as sliding, V is demanded anyway, and
/// the load dies on `layers.5.self_attn.v_proj`. That is the exact failure
/// this fixture reproduces.
#[test]
fn gemma4_missing_attn_v_yields_layer_types_at_the_real_period() {
    let global = healthy_global_layers(48);
    assert_eq!(global.len(), 8, "gemma4 publishes 8 global layers of 48");

    let types = gemma4_layer_types_from_missing_v(&kv_layout_fixture(48, &global))
        .expect("a corroborated checkpoint is not an error")
        .expect("a mixed checkpoint yields layer_types");
    assert_eq!(types.len(), 48);

    let full: Vec<usize> = types
        .iter()
        .enumerate()
        .filter(|(_, t)| *t == "full_attention")
        .map(|(i, _)| i)
        .collect();
    assert_eq!(
        full,
        vec![5, 11, 17, 23, 29, 35, 41, 47],
        "period 6, not the loader's default of 5"
    );
}

/// The mutation that matters in the other direction: a detector that always
/// fires would drop `v_proj` on an ordinary checkpoint and feed attention
/// the keys as values — silent corruption rather than a load failure. A
/// checkpoint whose layers all carry `attn_v` must yield nothing, and so
/// must the degenerate all-missing case, which is not the interleave this
/// describes. Neither is an error: they are simply not this layout.
#[test]
fn gemma4_kv_detection_needs_a_genuine_mix() {
    assert!(
        gemma4_layer_types_from_missing_v(&kv_layout_fixture(48, &[]))
            .unwrap()
            .is_none(),
        "every layer has attn_v: this is an ordinary checkpoint"
    );
    let all: Vec<u32> = (0..48).collect();
    assert!(
        gemma4_layer_types_from_missing_v(&kv_layout_fixture(48, &all))
            .unwrap()
            .is_none(),
        "no layer has attn_v: not the sliding/global interleave"
    );
}

/// A partial-V tensor list the header does not corroborate is rejected by
/// name instead of being read as the key-equals-value layout.
///
/// Both cases are damage, not a layout: one `attn_v` lost to a truncated
/// download, and a contiguous run lost to a corrupt one. The old acceptance
/// test was `with_v && without_v`, which is true for every mixture, so both
/// were reclassified as K=V — and that flag suppresses the loader's
/// `Missing required weight: layers.N.self_attn.v_proj` check on exactly the
/// layers whose weights went missing.
///
/// Mutation this catches: drop the `head_count_kv` cross-check (or weaken it
/// to a count/cadence comparison) and both calls return `Ok(Some(..))` at
/// the damaged period, failing the `unwrap_err`.
#[test]
fn gemma4_kv_detection_rejects_a_tensor_list_the_header_contradicts() {
    let stray = gemma4_layer_types_from_missing_v(&kv_layout_fixture(48, &[37]))
        .expect_err("a single stray missing attn_v is damage, not a layout");
    let stray = format!("{stray}");
    assert!(stray.contains("37"), "{stray}");
    assert!(stray.contains("head_count_kv"), "{stray}");

    let block: Vec<u32> = (15..35).collect();
    let contiguous = gemma4_layer_types_from_missing_v(&kv_layout_fixture(48, &block))
        .expect_err("a contiguous V-less run is not the sliding/global cadence");
    let contiguous = format!("{contiguous}");
    assert!(contiguous.contains("head_count_kv"), "{contiguous}");
}

/// The two structural preconditions the set comparison rests on. Without
/// them the comparison is between a set of layer indices and a set of
/// positions in an array that need not describe the same layers.
///
/// Mutation this catches: drop either length/range check and the calls
/// return `Ok(..)` instead of erroring — a 47-entry header would silently
/// corroborate a 48-block file, and a renumbered tensor list would index the
/// array at the wrong layers.
#[test]
fn gemma4_kv_detection_requires_a_header_that_covers_every_block() {
    let global = healthy_global_layers(48);

    let mut short_header = kv_layout_fixture(48, &global);
    short_header.metadata.insert(
        "gemma4.attention.head_count_kv".to_string(),
        GgufMetaValue::ArrayI32(vec![8; 47]),
    );
    let err = format!(
        "{}",
        gemma4_layer_types_from_missing_v(&short_header)
            .expect_err("a header with fewer entries than layers corroborates nothing")
    );
    assert!(err.contains("47 entries"), "{err}");

    let mut wrong_block_count = kv_layout_fixture(48, &global);
    wrong_block_count
        .metadata
        .insert("gemma4.block_count".to_string(), GgufMetaValue::Uint32(47));
    let err = format!(
        "{}",
        gemma4_layer_types_from_missing_v(&wrong_block_count)
            .expect_err("a block count that disagrees with the tensor list is damage")
    );
    assert!(err.contains("block_count"), "{err}");
}

/// A header that says nothing is silence, not a contradiction: the measured
/// layout stands.
///
/// `head_count_kv` is optional and may be written as a scalar, and
/// `block_count` may be missing outright. Erroring on any of those rejects a
/// partial-V checkpoint whose own tensor list is self-consistent — and
/// `apply_gemma4_attention_geometry`, which reads the very same array,
/// degrades gracefully on exactly this input, so refusing here also made the
/// two disagree about how much header they demand. The mistyping this used
/// to guard against still fails loudly downstream, on the 256-vs-512
/// `head_dim` split every published Gemma-4 carries.
///
/// Mutation this catches: restore `kv_per_layer.len() != layers.len()` as an
/// unconditional reject (or require `block_count` to be present) and each of
/// these three calls returns `Err`, failing the `expect`.
#[test]
fn gemma4_kv_detection_accepts_a_header_that_corroborates_nothing() {
    let global = healthy_global_layers(48);
    let expected: Vec<usize> = global.iter().map(|&layer| layer as usize).collect();

    let full_attention = |file: &GgufFile, why: &str| -> Vec<usize> {
        let types = gemma4_layer_types_from_missing_v(file)
            .unwrap_or_else(|e| panic!("{why}: {e}"))
            .unwrap_or_else(|| panic!("{why}: a mixed checkpoint yields layer_types"));
        types
            .iter()
            .enumerate()
            .filter(|(_, t)| *t == "full_attention")
            .map(|(i, _)| i)
            .collect()
    };

    let mut absent = kv_layout_fixture(48, &global);
    absent.metadata.remove("gemma4.attention.head_count_kv");
    assert_eq!(
        full_attention(&absent, "an absent head_count_kv corroborates nothing"),
        expected
    );

    let mut scalar = kv_layout_fixture(48, &global);
    scalar.metadata.insert(
        "gemma4.attention.head_count_kv".to_string(),
        GgufMetaValue::Uint32(8),
    );
    assert_eq!(
        full_attention(&scalar, "a scalar head_count_kv says nothing per layer"),
        expected
    );

    let mut no_block_count = kv_layout_fixture(48, &global);
    no_block_count.metadata.remove("gemma4.block_count");
    assert_eq!(
        full_attention(
            &no_block_count,
            "an absent block_count corroborates nothing"
        ),
        expected
    );
}

/// The positional premise the whole comparison rests on: entry `i` of
/// `head_count_kv` describes block `i`, and `layer_types[i]` is written for
/// block `i`. A tensor list that does not run `0..N` breaks both, and
/// tolerating an absent `block_count` must not tolerate that.
///
/// Mutation this catches: replace the contiguity test with a bare
/// `block_count.is_some_and(...)` check and the renumbered list is accepted,
/// mislabelling every layer by the offset.
#[test]
fn gemma4_kv_detection_rejects_blocks_that_do_not_start_at_zero() {
    let global = healthy_global_layers(48);
    let mut renumbered = kv_layout_fixture(48, &global);
    for tensor in &mut renumbered.tensors {
        if let Some(rest) = tensor.name.strip_prefix("blk.")
            && let Some((idx, tail)) = rest.split_once('.')
            && let Ok(n) = idx.parse::<u32>()
        {
            tensor.name = format!("blk.{}.{tail}", n + 1);
        }
    }
    renumbered.metadata.remove("gemma4.attention.head_count_kv");
    renumbered.metadata.remove("gemma4.block_count");
    let err = format!(
        "{}",
        gemma4_layer_types_from_missing_v(&renumbered)
            .expect_err("blocks that do not start at 0 break the positional mapping")
    );
    assert!(err.contains("truncated or renumbered"), "{err}");
}

/// An authoritative config that already states the layout keeps it; one that
/// says nothing still gets the measured answer.
///
/// `text_config` is checked as well as the top level because that is where
/// `parse_layer_types` looks first — a top-level write beside a
/// `text_config.layer_types` is dead weight the loader never reads.
///
/// Mutation this catches: reverting the call site to an unconditional write
/// makes the first two assertions fail.
#[test]
fn an_authoritative_gemma4_config_keeps_the_layout_it_states() {
    let stated = serde_json::json!({
        "attention_k_eq_v": false,
        "text_config": { "layer_types": ["full_attention"] },
    });
    assert!(gemma4_config_states(&stated, "attention_k_eq_v"));
    assert!(gemma4_config_states(&stated, "layer_types"));

    let nested_flag = serde_json::json!({
        "text_config": { "attention_k_eq_v": true },
    });
    assert!(gemma4_config_states(&nested_flag, "attention_k_eq_v"));

    let silent = serde_json::json!({ "text_config": { "head_dim": 256 } });
    assert!(!gemma4_config_states(&silent, "attention_k_eq_v"));
    assert!(!gemma4_config_states(&silent, "layer_types"));
}

#[test]
fn mixed_q4_0_and_q4_k_source_metadata_names_every_tensor() {
    // Q4_0 and Q4_K are both 4-bit and decode completely differently.
    // Comparing bit-widths alone reports this file as uniform, emits no
    // per-tensor entries, and leaves the Q4_K tensor labelled 4-bit affine
    // group 32 — wrong kernel, wrong group size, no error anywhere.
    let gguf = source_quant_fixture(&[
        ("blk.0.attn_q.weight", GgufTensorType::Q4_0),
        ("blk.0.attn_k.weight", GgufTensorType::Q4_0),
        ("blk.0.ffn_down.weight", GgufTensorType::Q4K),
    ]);
    let quant = preserved_source_quantization(&gguf, true, &std::collections::BTreeSet::new())
        .unwrap()
        .unwrap();

    // The modal profile stays the top-level fallback.
    assert_eq!(quant["bits"], 4);
    assert_eq!(quant["group_size"], 32);
    assert_eq!(quant["mode"], "affine");

    assert_eq!(
        quant["language_model.model.layers.0.mlp.down_proj"],
        serde_json::json!({ "bits": 4, "group_size": 32, "mode": "q4k" })
    );
    assert_eq!(
        quant["language_model.model.layers.0.self_attn.q_proj"],
        serde_json::json!({
            "bits": 4, "group_size": 32, "mode": "affine",
            SYMMETRIC_ZERO_POINT_KEY: 8,
        })
    );
    assert_eq!(
        quant["language_model.model.layers.0.self_attn.k_proj"],
        serde_json::json!({
            "bits": 4, "group_size": 32, "mode": "affine",
            SYMMETRIC_ZERO_POINT_KEY: 8,
        })
    );
}

#[test]
fn merged_gdn_resolves_matching_split_q4k_overrides_not_file_default() {
    // Make Q6_K the modal file-wide profile while both halves of the
    // mergeable GDN projection use Q4_K. `preserved_source_quantization`
    // intentionally records the source names; the runtime's merged-prefix
    // resolver must consume those two split entries rather than Q6_K.
    let gguf = source_quant_fixture(&[
        ("blk.0.attn_q.weight", GgufTensorType::Q6K),
        ("blk.0.attn_k.weight", GgufTensorType::Q6K),
        ("blk.0.ffn_down.weight", GgufTensorType::Q6K),
        ("blk.0.attn_qkv.weight", GgufTensorType::Q4K),
        ("blk.0.attn_gate.weight", GgufTensorType::Q4K),
    ]);
    let quant = preserved_source_quantization(&gguf, true, &std::collections::BTreeSet::new())
        .unwrap()
        .unwrap();
    let (bits, group_size, top_level_mode, per_layer) =
        mlx_core::models::quant_dispatch::parse_quant_settings(Some(&quant), 4, 64).unwrap();
    let default = mlx_core::models::quant_dispatch::default_per_layer_quant(
        bits,
        group_size,
        mlx_core::models::quant_dispatch::resolve_default_mode(top_level_mode, false),
    );
    let merged = mlx_core::models::quant_dispatch::effective_plq_for(
        "layers.0.linear_attn.in_proj_qkvz",
        &per_layer,
        default,
        None,
    );

    assert_eq!(
        default.mode,
        mlx_core::models::quant_dispatch::PerLayerMode::Q6K
    );
    assert_eq!(
        merged.mode,
        mlx_core::models::quant_dispatch::PerLayerMode::Q4K
    );
    assert_eq!(merged.bits, 4);
    assert_eq!(merged.group_size, 32);
}

#[test]
fn k_quant_source_metadata_is_named_even_in_a_uniform_file() {
    // Unsloth Dynamic GGUFs are mixed by construction, so a K-quant tensor
    // is named whether or not this particular file happens to look uniform.
    for (format, tensor_type) in k_quant_cases() {
        let gguf = source_quant_fixture(&[("blk.0.ffn_down.weight", tensor_type)]);
        let quant = preserved_source_quantization(&gguf, true, &std::collections::BTreeSet::new())
            .unwrap()
            .unwrap();
        let expected = serde_json::json!({
            "bits": format.bits(),
            "group_size": format.group_size(),
            "mode": format.mlx_mode(),
        });
        assert_eq!(quant["bits"], expected["bits"], "{}", tensor_type.name());
        assert_eq!(
            quant["group_size"],
            expected["group_size"],
            "{}",
            tensor_type.name()
        );
        assert_eq!(quant["mode"], expected["mode"], "{}", tensor_type.name());
        assert_eq!(
            quant["language_model.model.layers.0.mlp.down_proj"],
            expected,
            "{}",
            tensor_type.name()
        );
    }
}

#[test]
fn tiled_prefixes_are_marked_per_tensor_and_never_promoted_to_the_default() {
    // Two tensors, same q4k profile: one tiled, one not. The tiled one
    // carries `layout: "t64"`, the other does not, and the block default
    // (which a reader that ignores the field falls back to) stays bare.
    let gguf = source_quant_fixture(&[
        ("blk.0.ffn_down.weight", GgufTensorType::Q4K),
        ("blk.0.ffn_up.weight", GgufTensorType::Q4K),
    ]);
    let tiled = std::collections::BTreeSet::from([
        "language_model.model.layers.0.mlp.down_proj".to_string()
    ]);
    let quant = preserved_source_quantization(&gguf, true, &tiled)
        .unwrap()
        .unwrap();
    assert_eq!(
        quant["language_model.model.layers.0.mlp.down_proj"],
        serde_json::json!({ "bits": 4, "group_size": 32, "mode": "q4k", "layout": "t64" })
    );
    assert_eq!(
        quant["language_model.model.layers.0.mlp.up_proj"],
        serde_json::json!({ "bits": 4, "group_size": 32, "mode": "q4k" })
    );
    assert!(quant.get(KQUANT_LAYOUT_KEY).is_none(), "{quant}");
    assert_eq!(quant["mode"], "q4k");
    // The emitted block parses back with the layout on exactly that tensor.
    let (_, per_layer) =
        mlx_core::models::quant_dispatch::parse_quant_block(Some(&quant), 32).unwrap();
    assert_eq!(
        per_layer["layers.0.mlp.down_proj"].layout,
        KQuantLayout::Tiled64
    );
    assert_eq!(
        per_layer["layers.0.mlp.up_proj"].layout,
        KQuantLayout::RowMajor
    );
}

#[test]
fn tiled_disk_candidates_exclude_embeddings_gates_and_tied_heads() {
    for ok in [
        "model.layers.0.self_attn.q_proj",
        "model.layers.3.mlp.down_proj",
        "model.layers.1.linear_attn.in_proj_qkv",
        "model.layers.1.linear_attn.in_proj_z",
        "model.layers.1.linear_attn.out_proj",
        "model.language_model.layers.0.self_attn.gate_proj",
        "per_layer_model_projection",
        "mtp.fc",
    ] {
        assert!(kquant_tiled_disk_candidate(ok, true), "{ok}");
    }
    for excluded in [
        "model.embed_tokens",
        "token_embd",
        "embedding",
        "embed_tokens_per_layer",
        "model.layers.0.mlp.gate",
        "model.layers.0.mlp.shared_expert_gate",
        "model.layers.0.feed_forward.gate",
        "model.layers.1.linear_attn.in_proj_b",
        "model.layers.1.linear_attn.in_proj_a",
        "model.layers.0.mlp.switch_mlp.down_proj.x",
    ] {
        assert!(!kquant_tiled_disk_candidate(excluded, false), "{excluded}");
    }
    assert!(kquant_tiled_disk_candidate("lm_head", false));
    assert!(!kquant_tiled_disk_candidate("lm_head", true));
}

#[test]
fn native_assets_format_is_v10_and_rejects_older_entries() {
    assert_eq!(NATIVE_GGUF_ASSETS_FORMAT, 10);
    let root = std::env::temp_dir().join(format!(
        "mlx-node-native-cache-format-{}",
        std::process::id()
    ));
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("config.json"), "{}").unwrap();
    for format in [5, 6, 7, 8, 9] {
        fs::write(
            root.join(".complete"),
            format!(
                "format={format}\nsource=x\nsource_identity_sha256=abc\nsize=1\nmodified_ns=1\nassets_sha256=def\nlayout=tiled\ncompanion_sha256=none\ndtype=bf16\n"
            ),
        )
        .unwrap();
        assert!(
            !native_gguf_entry_is_current(
                &root,
                NATIVE_GGUF_ASSETS_FORMAT,
                "abc",
                "def",
                "bf16",
                &["config.json"],
            ),
            "v{format} entries must not satisfy the asset reader"
        );
    }
    fs::write(
        root.join(".complete"),
        "format=10\nsource=x\nsource_identity_sha256=abc\nsize=1\nmodified_ns=1\nassets_sha256=def\nlayout=tiled\ncompanion_sha256=none\ndtype=bf16\n",
    )
    .unwrap();
    assert!(native_gguf_entry_is_current(
        &root,
        NATIVE_GGUF_ASSETS_FORMAT,
        "abc",
        "def",
        "bf16",
        &["config.json"],
    ));
    fs::remove_dir_all(&root).ok();
}

/// Convert a Q4_K GGUF with one tileable linear (128 x 512) and one that
/// is not (8 x 256), then prove the on-disk tiled artifact is the same
/// model as the legacy row-major import: config marks exactly the tiled
/// tensor, the stored bytes are `kquant_tile_rows` of the row-major
/// repack, the loader builds the `t64` tensor without permuting, and the
/// forward of (a) the on-disk tiled projection is bit-identical to (b) a
/// row-major import tiled at load, for M in {1, 8, 64}.
#[tokio::test]
async fn k_quant_convert_stores_tileable_linears_tiled_and_loads_them_bit_identically() {
    if !mlx_core::test_support::in_own_process(
        "utils::gguf::tests::k_quant_convert_stores_tileable_linears_tiled_and_loads_them_bit_identically",
    ) {
        return;
    }
    use mlx_core::models::quant_dispatch::{
        KQuantLayout, PerLayerMode, kquant_tile_rows, parse_quant_block,
    };
    use mlx_core::models::quantized_linear::{
        try_build_kquant_quantized_linear, try_build_kquant_quantized_linear_tiled,
    };

    let (down_rows, down_k) = (128usize, 512usize);
    let (q_rows, q_k) = (8usize, 256usize);
    // Finite, well-conditioned blocks: random bytes would put NaN/inf in
    // the f16 `d`/`dmin`, and NaN never compares bit-equal.
    let block_for = |seed: u64| -> [u8; 144] {
        let bytes = lcg_bytes(seed, 256 + 16);
        let mut codes = [0u8; 256];
        for (c, b) in codes.iter_mut().zip(&bytes[..256]) {
            *c = b & 0x0f;
        }
        let mut sc = [0u8; 8];
        let mut m = [0u8; 8];
        for i in 0..8 {
            sc[i] = 1 + (bytes[256 + i] % 60);
            m[i] = bytes[264 + i] % 60;
        }
        pack_q4k_block(&codes, &sc, &m, 0.01 + (seed % 7) as f32 * 0.001, 0.002)
    };
    let payload = |rows: usize, k: usize, seed: u64| -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * k / 256 * 144);
        for i in 0..rows * k / 256 {
            out.extend_from_slice(&block_for(seed.wrapping_add(i as u64 * 7919)));
        }
        out
    };
    let down_payload = payload(down_rows, down_k, 11);
    let q_payload = payload(q_rows, q_k, 23);
    let norm = 1.0f32.to_le_bytes();
    let data = build_minimal_gguf(
        &[(
            "general.architecture",
            GgufMetaValue::String("llama".to_string()),
        )],
        &[
            (
                "blk.0.ffn_down.weight",
                &[down_k as u64, down_rows as u64],
                GgufTensorType::Q4K,
                &down_payload,
            ),
            (
                "blk.0.attn_q.weight",
                &[q_k as u64, q_rows as u64],
                GgufTensorType::Q4K,
                &q_payload,
            ),
            ("output_norm.weight", &[1], GgufTensorType::F32, &norm),
        ],
    );
    let root = std::env::temp_dir().join(format!(
        "mlx-node-kquant-tiled-disk-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();
    let input = root.join("model.gguf");
    fs::write(&input, data).unwrap();
    let output = root.join("output");

    convert_gguf_to_safetensors(GgufConversionOptions {
        input_path: input.to_string_lossy().into_owned(),
        output_dir: output.to_string_lossy().into_owned(),
        config_source_dir: None,
        dtype: Some("bfloat16".to_string()),
        verbose: Some(false),
        quantize: Some(false),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: None,
        quant_recipe: None,
        imatrix_path: None,
        output_filename: None,
        vlm_key_prefix: Some(false),
        quant_mxfp: Some(false),
        import_k_quants: Some(true),
        native_qwen35_layout: None,
    })
    .await
    .unwrap();

    // Config: exactly the tileable tensor is marked.
    let config: serde_json::Value =
        serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
    assert_eq!(
        config["quantization"]["language_model.model.layers.0.mlp.down_proj"],
        serde_json::json!({ "bits": 4, "group_size": 32, "mode": "q4k", "layout": "t64" })
    );
    assert_eq!(
        config["quantization"]["language_model.model.layers.0.self_attn.q_proj"],
        serde_json::json!({ "bits": 4, "group_size": 32, "mode": "q4k" })
    );
    assert_eq!(config["quantization"]["mode"], "q4k");
    assert_eq!(config["quantization"], config["quantization_config"]);
    let (_, per_layer) = parse_quant_block(config.get("quantization"), 32).unwrap();
    assert_eq!(
        per_layer["layers.0.mlp.down_proj"].layout,
        KQuantLayout::Tiled64
    );
    assert_eq!(
        per_layer["layers.0.self_attn.q_proj"].layout,
        KQuantLayout::RowMajor
    );

    // Bytes: the stored arrays are the row-major repack, tile-permuted.
    let gguf = parse_gguf(&input).unwrap();
    let row_major = load_gguf_tensors(
        &input,
        &gguf,
        GgufLoadOptions {
            verbose: false,
            import_k_quants: true,
        },
    )
    .unwrap();
    let on_disk =
        mlx_core::utils::safetensors::load_safetensors_lazy(output.join("model.safetensors"))
            .unwrap();
    let read_u32 = |a: &MxArray| -> Vec<u32> {
        let view = a.astype(DType::Uint32).unwrap();
        view.eval();
        let n = view.size().unwrap();
        (0..n as usize)
            .map(|i| view.item_at_uint32(i).unwrap())
            .collect()
    };
    let read_bits = |a: &MxArray| -> Vec<u32> {
        // Compare companions by their float32 widening (exact for int8 /
        // uint8 / f16 bit patterns that are finite).
        let f = a.to_float32().unwrap();
        f.iter().map(|v| v.to_bits()).collect()
    };
    let disk = |suffix: &str| on_disk[&format!("model.layers.0.mlp.down_proj.{suffix}")].clone();
    let rm = |suffix: &str| row_major[&format!("blk.0.ffn_down.{suffix}")].clone();
    assert_eq!(
        read_u32(&disk("weight")),
        read_u32(&kquant_tile_rows(&rm("weight"), 4).unwrap())
    );
    assert_eq!(
        read_bits(&disk("scales")),
        read_bits(&kquant_tile_rows(&rm("scales"), 8 * 2).unwrap())
    );
    assert_eq!(
        read_bits(&disk("biases")),
        read_bits(&kquant_tile_rows(&rm("biases"), 2).unwrap())
    );
    assert_ne!(
        read_u32(&disk("weight")),
        read_u32(&rm("weight")),
        "the tiled bytes must actually differ from row-major"
    );
    // The non-tileable tensor is stored row-major, untouched.
    assert_eq!(
        read_u32(&on_disk["model.layers.0.self_attn.q_proj.weight"]),
        read_u32(&row_major["blk.0.attn_q.weight"])
    );

    // Loader: (a) on-disk tiled, built under the marker — no permute, but
    // recorded for the map release like (b), the legacy row-major import
    // tiled at load.
    let mut tiled_a = Vec::new();
    let a = try_build_kquant_quantized_linear_tiled(
        &on_disk,
        "model.layers.0.mlp.down_proj",
        PerLayerMode::Q4K,
        KQuantLayout::Tiled64,
        "test",
        &mut tiled_a,
    )
    .unwrap()
    .unwrap();
    assert_eq!(tiled_a, vec!["model.layers.0.mlp.down_proj".to_string()]);
    assert!(a.is_kquant_tiled());
    assert_eq!(a.mode(), "q4k@t64");
    let mut tiled_b = Vec::new();
    let b = try_build_kquant_quantized_linear_tiled(
        &row_major,
        "blk.0.ffn_down",
        PerLayerMode::Q4K,
        KQuantLayout::RowMajor,
        "test",
        &mut tiled_b,
    )
    .unwrap()
    .unwrap();
    // Plain row-major (no tiling at all) as the numeric cross-check.
    let c = try_build_kquant_quantized_linear(
        &row_major,
        "blk.0.ffn_down",
        PerLayerMode::Q4K,
        KQuantLayout::RowMajor,
        "test",
    )
    .unwrap()
    .unwrap();
    assert!(!c.is_kquant_tiled());
    // Misdeclaring the tiled artifact as row-major, or the row-major one
    // as tiled with a non-tileable shape, must fail loud, not decode.
    let Err(misdeclared) = try_build_kquant_quantized_linear(
        &on_disk,
        "model.layers.0.self_attn.q_proj",
        PerLayerMode::Q4K,
        KQuantLayout::Tiled64,
        "test",
    ) else {
        panic!("a non-tileable shape under the marker must be refused");
    };
    assert!(
        misdeclared.reason.contains("layout=t64"),
        "{}",
        misdeclared.reason
    );

    for m in [1i64, 8, 64] {
        let x: Vec<f32> = (0..(m as usize) * down_k)
            .map(|i| ((i * 2654435761usize) % 1000) as f32 / 500.0 - 1.0)
            .collect();
        let x = MxArray::from_float32(&x, &[m, down_k as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let ya = a.forward(&x).unwrap();
        let yb = b.forward(&x).unwrap();
        let yc = c.forward(&x).unwrap();
        MxArray::eval_arrays(&[&ya, &yb, &yc]).unwrap();
        assert_eq!(ya.shape().unwrap().as_ref(), &[m, down_rows as i64]);
        let (va, vb, vc) = (
            ya.to_float32().unwrap(),
            yb.to_float32().unwrap(),
            yc.to_float32().unwrap(),
        );
        assert!(
            va.iter().all(|v| v.is_finite()),
            "M={m}: tiled forward produced non-finite output"
        );
        assert_eq!(
            va.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            vb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "M={m}: on-disk tiled vs load-time tiled must be bit-identical"
        );
        // Different kernels (and accumulation order) on each side; the
        // bf16 outputs agree to about an ulp. Absolute + relative budget.
        let worst = va
            .iter()
            .zip(vc.iter())
            .map(|(p, q)| (p - q).abs() / (0.05 + 0.02 * q.abs()))
            .fold(0f32, f32::max);
        assert!(
            worst <= 1.0,
            "M={m}: tiled vs plain row-major diverge (worst budget ratio {worst})"
        );
    }

    fs::remove_dir_all(&root).ok();
}

#[test]
fn k_quant_source_metadata_is_absent_without_the_import() {
    // With the import off the loader rejected Q4_K / Q5_K and dequantized
    // the Gemma4 Q6_K embedding to BF16, so no K-quant tensor survives to
    // be described.
    for (_, tensor_type) in k_quant_cases() {
        let gguf = source_quant_fixture(&[("blk.0.ffn_down.weight", tensor_type)]);
        assert!(
            preserved_source_quantization(&gguf, false, &std::collections::BTreeSet::new())
                .unwrap()
                .is_none(),
            "{}",
            tensor_type.name()
        );
    }
}

#[test]
fn source_quantization_collision_names_the_full_triple() {
    let gguf = source_quant_fixture(&[
        ("blk.0.ffn_down.weight", GgufTensorType::Q4_0),
        ("blk.0.ffn_down.weight", GgufTensorType::Q4K),
    ]);
    let message = preserved_source_quantization(&gguf, true, &std::collections::BTreeSet::new())
        .unwrap_err()
        .reason
        .clone();
    assert!(
        message.contains("4-bit affine (group_size 32, symmetric zero point 8)"),
        "{message}"
    );
    assert!(message.contains("4-bit q4k (group_size 32)"), "{message}");
}

#[tokio::test]
async fn conversion_uses_authoritative_config_assets_and_preserves_source_dtypes() {
    if !mlx_core::test_support::in_own_process(
        "utils::gguf::tests::conversion_uses_authoritative_config_assets_and_preserves_source_dtypes",
    ) {
        return;
    }
    let unique = format!(
        "mlx-node-gguf-config-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let root = std::env::temp_dir().join(unique);
    let source = root.join("source");
    let output = root.join("output");
    fs::create_dir_all(&source).unwrap();

    let mut q4 = [0u8; 18];
    q4[..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
    q4[2..].fill(0x87);
    let norm = 3.25f32.to_le_bytes();
    let gguf_data = build_minimal_gguf(
        &[(
            "general.architecture",
            GgufMetaValue::String("gemma4".to_string()),
        )],
        &[
            ("blk.0.attn_q.weight", &[32, 1], GgufTensorType::Q4_0, &q4),
            ("output_norm.weight", &[1], GgufTensorType::F32, &norm),
        ],
    );
    let input = root.join("model.gguf");
    fs::write(&input, gguf_data).unwrap();

    let source_config = serde_json::json!({
        "model_type": "gemma4_unified",
        "architectures": ["Gemma4ForConditionalGeneration"],
        "text_config": {
            "head_dim": 256,
            "layer_types": ["full_attention", "sliding_attention"]
        },
        "conversion_test_sentinel": "preserve-me"
    });
    fs::write(
        source.join("config.json"),
        serde_json::to_vec_pretty(&source_config).unwrap(),
    )
    .unwrap();
    let assets = [
        ("tokenizer.json", "tokenizer-exact"),
        ("tokenizer_config.json", "tokenizer-config-exact"),
        ("chat_template.jinja", "chat-template-exact"),
        ("processor_config.json", "processor-config-exact"),
    ];
    for (name, contents) in assets {
        fs::write(source.join(name), contents).unwrap();
    }

    convert_gguf_to_safetensors(GgufConversionOptions {
        input_path: input.to_string_lossy().into_owned(),
        output_dir: output.to_string_lossy().into_owned(),
        config_source_dir: Some(source.to_string_lossy().into_owned()),
        dtype: None,
        verbose: Some(false),
        quantize: Some(false),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: None,
        quant_recipe: None,
        imatrix_path: None,
        output_filename: None,
        vlm_key_prefix: Some(false),
        quant_mxfp: Some(false),
        import_k_quants: Some(false),
        native_qwen35_layout: None,
    })
    .await
    .unwrap();

    let mut expected_config = source_config;
    // The source tensors are ggml Q4_0 (`d * (q - 8)`), so the block carries
    // the zero point that stands in for the `.biases` array the import no
    // longer writes.
    let expected_quant = serde_json::json!({
        "bits": 4,
        "group_size": 32,
        "mode": "affine",
        SYMMETRIC_ZERO_POINT_KEY: 8,
    });
    expected_config["quantization"] = expected_quant.clone();
    expected_config["quantization_config"] = expected_quant;
    let converted_config: serde_json::Value =
        serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
    assert_eq!(converted_config, expected_config);
    for (name, contents) in assets {
        assert_eq!(fs::read_to_string(output.join(name)).unwrap(), contents);
    }

    let safetensors =
        mlx_core::utils::safetensors::SafeTensorsFile::load(output.join("model.safetensors"))
            .unwrap();
    assert!(matches!(
        safetensors.tensors["model.norm.weight"].dtype,
        mlx_core::utils::safetensors::SafeTensorDType::F32
    ));
    assert!(matches!(
        safetensors.tensors["model.layers.0.self_attn.q_proj.weight"].dtype,
        mlx_core::utils::safetensors::SafeTensorDType::U32
    ));

    fs::remove_dir_all(root).ok();
}

/// A miniature of Google's QAT layout on disk: `layers` decoder blocks in
/// Q4_0, `global` written without `attn_v`, and the header that corroborates
/// it — `block_count` plus a `head_count_kv` array whose minimum sits on
/// exactly those layers.
fn write_gemma4_kv_layout_gguf(root: &Path, layers: u32, global: &[u32]) -> PathBuf {
    write_gemma4_kv_layout_gguf_with_header(root, layers, global, global)
}

/// Writes a gemma4 GGUF whose tensor list and `head_count_kv` header can be
/// made to disagree: `tensor_global` picks the layers that omit `attn_v`,
/// `header_global` picks the layers the header marks as low-KV. Passing the
/// same set for both produces a self-consistent file.
fn write_gemma4_kv_layout_gguf_with_header(
    root: &Path,
    layers: u32,
    tensor_global: &[u32],
    header_global: &[u32],
) -> PathBuf {
    let head_count_kv: Vec<i32> = (0..layers)
        .map(|layer| if header_global.contains(&layer) { 1 } else { 8 })
        .collect();
    write_gemma4_kv_layout_gguf_with_kv_meta(
        root,
        layers,
        tensor_global,
        Some(GgufMetaValue::ArrayI32(head_count_kv)),
    )
}

/// The same file with `gemma4.attention.head_count_kv` spelled however the
/// caller likes — `None` omits the key entirely, a scalar states one count
/// for the whole model. Both are legal GGUF and neither says which layers
/// are global.
fn write_gemma4_kv_layout_gguf_with_kv_meta(
    root: &Path,
    layers: u32,
    tensor_global: &[u32],
    head_count_kv: Option<GgufMetaValue>,
) -> PathBuf {
    let global = tensor_global;
    let mut q4 = [0u8; 18];
    q4[..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
    q4[2..].fill(0x87);

    let mut names = Vec::new();
    for layer in 0..layers {
        names.push(format!("blk.{layer}.attn_q.weight"));
        names.push(format!("blk.{layer}.attn_k.weight"));
        if !global.contains(&layer) {
            names.push(format!("blk.{layer}.attn_v.weight"));
        }
        names.push(format!("blk.{layer}.attn_output.weight"));
    }
    let tensors: Vec<(&str, &[u64], GgufTensorType, &[u8])> = names
        .iter()
        .map(|name| {
            (
                name.as_str(),
                &[32u64, 1][..],
                GgufTensorType::Q4_0,
                &q4[..],
            )
        })
        .collect();

    let mut metadata = vec![
        (
            "general.architecture",
            GgufMetaValue::String("gemma4".to_string()),
        ),
        ("gemma4.block_count", GgufMetaValue::Uint32(layers)),
    ];
    if let Some(value) = head_count_kv {
        metadata.push(("gemma4.attention.head_count_kv", value));
    }
    let data = build_minimal_gguf(&metadata, &tensors);
    let input = root.join("model.gguf");
    fs::write(&input, data).unwrap();
    input
}

/// End-to-end at the call site: an authoritative `--config-dir` config that
/// already states the attention layout keeps its own answer, and one that
/// says nothing gets the measured one.
///
/// The helper-level test above cannot see this — the call site could go back
/// to writing both keys unconditionally and `gemma4_config_states` would
/// still behave. `layer_types` is stated under `text_config` because that is
/// where `parse_layer_types` reads it first, so a top-level write beside it
/// is not merely redundant: it is silently ignored while claiming to have
/// corrected the config.
///
/// `save_safetensors` opens the destination with `File::create`, which
/// truncates it before the first byte is written, so a conversion that can
/// still fail afterwards destroys a previously good output on its way to
/// reporting the error. The gemma4 layout check reads nothing but tensor
/// names and metadata, both of which `parse_gguf` has already produced, so
/// it belongs with the other guards that run before any weight is loaded.
///
/// Mutation this catches: move `gemma4_layer_types_from_missing_v` back
/// below `save_safetensors` and the prior `model.safetensors` comes back
/// truncated or replaced, so the byte comparison fails. The conversion
/// still returns `Err` either way — the error is not what is being pinned,
/// the survival of the destination is.
#[tokio::test]
async fn a_contradicted_gemma4_layout_is_rejected_before_the_output_is_touched() {
    if !mlx_core::test_support::in_own_process(
        "utils::gguf::tests::a_contradicted_gemma4_layout_is_rejected_before_the_output_is_touched",
    ) {
        return;
    }
    let unique = format!(
        "mlx-node-gguf-preflight-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let root = std::env::temp_dir().join(unique);
    let output = root.join("out");
    fs::create_dir_all(&output).unwrap();

    // Tensors omit `attn_v` on layer 3; the header marks layer 5 as the
    // low-KV one. Exactly the disagreement the cross-check exists to catch.
    let input = write_gemma4_kv_layout_gguf_with_header(&root, 6, &[3], &[5]);

    let existing = output.join("model.safetensors");
    let sentinel = b"a previously converted model that must survive a failed re-convert";
    fs::write(&existing, sentinel).unwrap();

    let converted = convert_gguf_to_safetensors(GgufConversionOptions {
        input_path: input.to_string_lossy().into_owned(),
        output_dir: output.to_string_lossy().into_owned(),
        config_source_dir: None,
        dtype: None,
        verbose: Some(false),
        quantize: Some(false),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: None,
        quant_recipe: None,
        imatrix_path: None,
        output_filename: None,
        vlm_key_prefix: Some(false),
        quant_mxfp: Some(false),
        import_k_quants: Some(false),
        native_qwen35_layout: None,
    })
    .await;
    let Err(err) = converted else {
        panic!("a header that contradicts the tensor list must be rejected");
    };
    assert!(
        err.reason.contains("head_count_kv"),
        "the error must name the header it disagreed with: {}",
        err.reason
    );

    assert_eq!(
        fs::read(&existing).unwrap(),
        sentinel,
        "the destination was written before the layout was validated"
    );

    fs::remove_dir_all(&root).ok();
}

/// Detecting the K=V layout proves the sliding and the global layers have
/// DIFFERENT KV head counts. A synthesized config can only state the global
/// one when `head_count_kv` is a per-layer array: a scalar leaves
/// `num_global_key_value_heads` unwritten and the loader reuses the sliding
/// count, an absent key leaves both unwritten and it falls back to 2. Either
/// way the conversion and the load both SUCCEED — the quantized path
/// discards `out_features`, so nothing checks the width — and the process
/// aborts inside `mlx_array_reshape` at the first token, across an
/// `extern "C-unwind"` boundary that turns the error into a crash. So the
/// converter refuses, names the header, and points at `--config-dir`, which
/// supplies the counts and converts.
///
/// `apply_gemma4_attention_geometry` has no other test: the whole failure
/// mode is that it degrades quietly.
///
/// Mutations this catches: (1) drop the guard — both conversions return Ok
/// and the sentinel is gone; (2) put the guard at the geometry call site
/// instead, which runs after `save_safetensors` — the Err still comes back
/// but the sentinel assertion fails, exactly the property the pre-write test
/// above pins; (3) weaken it to `head_count_kv` merely being present — the
/// scalar case stops failing.
#[tokio::test]
async fn a_synthesized_gemma4_config_needs_both_kv_head_counts() {
    if !mlx_core::test_support::in_own_process(
        "utils::gguf::tests::a_synthesized_gemma4_config_needs_both_kv_head_counts",
    ) {
        return;
    }
    for (label, header) in [
        ("an absent", None),
        ("a scalar", Some(GgufMetaValue::Uint32(8))),
    ] {
        let unique = format!(
            "mlx-node-gguf-kv-counts-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let root = std::env::temp_dir().join(unique);
        let output = root.join("out");
        fs::create_dir_all(&output).unwrap();

        // Layer 5 omits `attn_v` — the same partial-V tensor list the
        // helper writes for the self-consistent case, with only the header
        // changed.
        let input = write_gemma4_kv_layout_gguf_with_kv_meta(&root, 6, &[5], header);

        let existing = output.join("model.safetensors");
        let sentinel = b"a previously converted model that must survive a failed re-convert";
        fs::write(&existing, sentinel).unwrap();

        let options =
            |output_dir: &Path, config_source_dir: Option<String>| GgufConversionOptions {
                input_path: input.to_string_lossy().into_owned(),
                output_dir: output_dir.to_string_lossy().into_owned(),
                config_source_dir,
                dtype: None,
                verbose: Some(false),
                quantize: Some(false),
                quant_bits: None,
                quant_group_size: None,
                quant_mode: None,
                quant_recipe: None,
                imatrix_path: None,
                output_filename: None,
                vlm_key_prefix: Some(false),
                quant_mxfp: Some(false),
                import_k_quants: Some(false),
                native_qwen35_layout: None,
            };

        let Err(err) = convert_gguf_to_safetensors(options(&output, None)).await else {
            panic!("{label} head_count_kv cannot describe the global layers of a K=V GGUF");
        };
        assert!(
            err.reason.contains("gemma4.attention.head_count_kv"),
            "the error must name the header it needs: {}",
            err.reason
        );
        assert!(
            err.reason.contains("--config-dir"),
            "the error must name the escape hatch: {}",
            err.reason
        );
        assert_eq!(
            fs::read(&existing).unwrap(),
            sentinel,
            "the destination was written before the KV head counts were checked"
        );

        // The escape hatch: an authoritative config states the geometry
        // itself, so the header is never consulted and the same file
        // converts.
        let source = root.join("source");
        fs::create_dir_all(&source).unwrap();
        fs::write(
            source.join("config.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "model_type": "gemma4",
                "num_key_value_heads": 8,
                "num_global_key_value_heads": 1,
            }))
            .unwrap(),
        )
        .unwrap();
        let with_config = root.join("with-config");
        fs::create_dir_all(&with_config).unwrap();
        convert_gguf_to_safetensors(options(
            &with_config,
            Some(source.to_string_lossy().into_owned()),
        ))
        .await
        .unwrap_or_else(|e| panic!("--config-dir must still convert {label}: {}", e.reason));
        assert!(with_config.join("model.safetensors").is_file());

        fs::remove_dir_all(&root).ok();
    }
}

/// Mutation this catches: drop either `gemma4_config_states` check at the
/// call site and the first block's assertions fail — `attention_k_eq_v`
/// flips to `true` and a top-level `layer_types` appears.
#[tokio::test]
async fn an_authoritative_config_outranks_the_measured_gemma4_layout() {
    if !mlx_core::test_support::in_own_process(
        "utils::gguf::tests::an_authoritative_config_outranks_the_measured_gemma4_layout",
    ) {
        return;
    }
    let unique = format!(
        "mlx-node-gguf-k-eq-v-scope-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let root = std::env::temp_dir().join(unique);
    let source = root.join("source");
    fs::create_dir_all(&source).unwrap();
    let input = write_gemma4_kv_layout_gguf(&root, 6, &[5]);

    let convert_with = |config: serde_json::Value, output: PathBuf| {
        fs::write(
            source.join("config.json"),
            serde_json::to_vec_pretty(&config).unwrap(),
        )
        .unwrap();
        let input = input.clone();
        let source = source.clone();
        async move {
            convert_gguf_to_safetensors(GgufConversionOptions {
                input_path: input.to_string_lossy().into_owned(),
                output_dir: output.to_string_lossy().into_owned(),
                config_source_dir: Some(source.to_string_lossy().into_owned()),
                dtype: None,
                verbose: Some(false),
                quantize: Some(false),
                quant_bits: None,
                quant_group_size: None,
                quant_mode: None,
                quant_recipe: None,
                imatrix_path: None,
                output_filename: None,
                vlm_key_prefix: Some(false),
                quant_mxfp: Some(false),
                import_k_quants: Some(false),
                native_qwen35_layout: None,
            })
            .await
            .unwrap();
            let written: serde_json::Value =
                serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
            written
        }
    };

    let stated = convert_with(
        serde_json::json!({
            "model_type": "gemma4",
            "attention_k_eq_v": false,
            "text_config": {
                "layer_types": vec!["sliding_attention"; 6],
            },
        }),
        root.join("stated"),
    )
    .await;
    assert_eq!(stated["attention_k_eq_v"], serde_json::json!(false));
    assert_eq!(
        stated["text_config"]["layer_types"],
        serde_json::json!(vec!["sliding_attention"; 6])
    );
    assert!(
        stated.get("layer_types").is_none(),
        "a top-level layer_types beside text_config.layer_types is never read: {stated}"
    );

    let silent = convert_with(
        serde_json::json!({ "model_type": "gemma4" }),
        root.join("silent"),
    )
    .await;
    assert_eq!(silent["attention_k_eq_v"], serde_json::json!(true));
    assert_eq!(
        silent["layer_types"],
        serde_json::json!([
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ])
    );

    fs::remove_dir_all(&root).ok();
}

/// `--quantize` on a GGUF that already carries symmetric ggml blocks is
/// rejected at convert time, not at load time.
///
/// Q4_0/Q8_0 groups arrive already packed, so `quantize_weights_inner` skips
/// every one of them and records no per-layer override. The config write
/// then takes the `do_quantize` branch, emits a fresh
/// `build_quantization_object`, and never reaches the arm that would carry
/// `preserved_source_quantization` forward — so the `symmetric_zero_point`
/// that `expand_symmetric_affine_biases` needs to rebuild the omitted
/// `.biases` is dropped. Before this guard both conversions succeeded and
/// produced a checkpoint no loader can read.
///
/// Both fixtures are genuine mixtures — a packed symmetric attention
/// projection beside a float FFN tensor the quantizer really does quantize —
/// which is why keeping the top-level marker is not an option: it would
/// claim a derived bias for the freshly quantized tensor that stores a real
/// one.
///
/// Mutation this catches: delete the guard, or narrow it to K-quants only,
/// and both conversions succeed again — the `expect_err` fails.
#[tokio::test]
async fn quantize_is_rejected_for_a_symmetric_gguf_source() {
    if !mlx_core::test_support::in_own_process(
        "utils::gguf::tests::quantize_is_rejected_for_a_symmetric_gguf_source",
    ) {
        return;
    }
    let mut q4 = [0u8; 18];
    q4[..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
    q4[2..].fill(0x87);
    let mut q8 = [0u8; 34];
    q8[..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
    q8[2..].fill(0x11);

    let cases: [(GgufTensorType, &[u8], i32); 2] = [
        (GgufTensorType::Q4_0, &q4, 4),
        (GgufTensorType::Q8_0, &q8, 8),
    ];
    for (tensor_type, block, bits) in cases {
        // A float tensor the quantizer really does quantize, so the output
        // would be a mixture rather than an all-skipped body.
        let ffn = vec![0u8; 64 * 4];
        let norm = 3.25f32.to_le_bytes();
        let data = build_minimal_gguf(
            &[(
                "general.architecture",
                GgufMetaValue::String("llama".to_string()),
            )],
            &[
                ("blk.0.attn_q.weight", &[32, 1], tensor_type, block),
                ("blk.0.ffn_down.weight", &[64, 1], GgufTensorType::F32, &ffn),
                ("output_norm.weight", &[1], GgufTensorType::F32, &norm),
            ],
        );
        let root = std::env::temp_dir().join(format!(
            "mlx-node-gguf-symmetric-requantize-{}-{}-{}",
            tensor_type.name(),
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let input = root.join("model.gguf");
        fs::write(&input, data).unwrap();

        let outcome = convert_gguf_to_safetensors(GgufConversionOptions {
            input_path: input.to_string_lossy().into_owned(),
            output_dir: root.join("output").to_string_lossy().into_owned(),
            config_source_dir: None,
            dtype: None,
            verbose: Some(false),
            quantize: Some(true),
            quant_bits: Some(bits),
            quant_group_size: Some(32),
            quant_mode: None,
            quant_recipe: None,
            imatrix_path: None,
            output_filename: None,
            vlm_key_prefix: Some(false),
            quant_mxfp: Some(false),
            import_k_quants: Some(false),
            native_qwen35_layout: None,
        })
        .await;
        fs::remove_dir_all(&root).ok();

        let Err(err) = outcome else {
            panic!(
                "--quantize on a {} GGUF must be rejected",
                tensor_type.name()
            );
        };
        let message = format!("{err}");
        assert!(message.contains("blk.0.attn_q.weight"), "{message}");
        assert!(message.contains(tensor_type.name()), "{message}");
        assert!(message.contains("without --quantize"), "{message}");
        assert!(message.contains(SYMMETRIC_ZERO_POINT_KEY), "{message}");
    }
}

/// The guard is scoped to the formats whose `.biases` is derived. Q4_1
/// stores a real per-block minimum no scale can reproduce, so it carries no
/// `symmetric_zero_point` and is not what this rejects.
///
/// Mutation this catches: widening the guard to
/// `is_mlx_affine_quantized()` (or to any already-quantized tensor) starts
/// rejecting Q4_1 too and this assertion fails.
#[test]
fn the_symmetric_requantize_guard_does_not_cover_q4_1() {
    assert!(symmetric_zero_point(GgufTensorType::Q4_0).is_some());
    assert!(symmetric_zero_point(GgufTensorType::Q8_0).is_some());
    assert!(symmetric_zero_point(GgufTensorType::Q4_1).is_none());
}

/// A float-only source cannot trip the secondary-output guard, because a
/// float tensor has no quantization metadata to record in the first place.
///
/// This is the blast radius of that guard on the only mmproj Google ships
/// for the QAT checkpoint: `mmproj-gemma-4-12b-it-qat-q4_0.gguf` holds nine
/// F32 tensors and two BF16 ones and nothing else, so neither predicate can
/// fire on it.
#[test]
fn float_gguf_types_carry_no_source_quantization_profile() {
    for ty in [
        GgufTensorType::F32,
        GgufTensorType::F16,
        GgufTensorType::BF16,
    ] {
        assert!(
            SourceQuantProfile::for_gguf_type(ty).is_none(),
            "{}",
            ty.name()
        );
    }
}

/// A secondary output writes no config.json, so a source carrying tensors
/// that can only be decoded with a config entry is rejected upfront.
///
/// `--mmproj` runs a second conversion into `vision.safetensors`, and only
/// the primary `model.safetensors` conversion writes config.json. A
/// symmetric ggml block landing there loses the `symmetric_zero_point` its
/// derived `.biases` is rebuilt from; an imported K-quant loses the
/// mode/bits/group_size that spell out ggml's geometry. Either way the
/// packed bytes are written correctly and then decoded as generic affine.
///
/// Mutation this catches: drop the guard, or narrow it to one of the two
/// predicates, and the corresponding `expect_err` fails. The last two cases
/// are the scope controls — widening the guard to every output breaks the
/// primary case, and dropping its `import_k_quants` exemption breaks the
/// dequantized-Q6_K case.
#[tokio::test]
async fn a_secondary_output_rejects_tensors_that_need_a_config_entry() {
    if !mlx_core::test_support::in_own_process(
        "utils::gguf::tests::a_secondary_output_rejects_tensors_that_need_a_config_entry",
    ) {
        return;
    }
    let mut q4 = [0u8; 18];
    q4[..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
    q4[2..].fill(0x87);
    let q6k = pack_q6k_block(&[0; 256], &[1; 16], 1.0);

    fn run(
        name: &str,
        dims: &[u64],
        tensor_type: GgufTensorType,
        payload: &[u8],
        output_filename: Option<&str>,
        import_k_quants: bool,
    ) -> (std::path::PathBuf, GgufConversionOptions) {
        let norm = 3.25f32.to_le_bytes();
        let data = build_minimal_gguf(
            &[(
                "general.architecture",
                GgufMetaValue::String("gemma4".to_string()),
            )],
            &[
                (name, dims, tensor_type, payload),
                ("output_norm.weight", &[1], GgufTensorType::F32, &norm),
            ],
        );
        let root = std::env::temp_dir().join(format!(
            "mlx-node-gguf-secondary-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let input = root.join("model.gguf");
        fs::write(&input, data).unwrap();
        let options = GgufConversionOptions {
            input_path: input.to_string_lossy().into_owned(),
            output_dir: root.join("output").to_string_lossy().into_owned(),
            config_source_dir: None,
            dtype: None,
            verbose: Some(false),
            quantize: Some(false),
            quant_bits: None,
            quant_group_size: None,
            quant_mode: None,
            quant_recipe: None,
            imatrix_path: None,
            output_filename: output_filename.map(str::to_string),
            vlm_key_prefix: Some(false),
            quant_mxfp: Some(false),
            import_k_quants: Some(import_k_quants),
            native_qwen35_layout: None,
        };
        (root, options)
    }

    // A symmetric ggml block in a secondary output has nowhere to record
    // `symmetric_zero_point`.
    let (root, options) = run(
        "blk.0.attn_q.weight",
        &[32, 1],
        GgufTensorType::Q4_0,
        &q4,
        Some("vision.safetensors"),
        false,
    );
    let outcome = convert_gguf_to_safetensors(options).await;
    fs::remove_dir_all(&root).ok();
    let Err(err) = outcome else {
        panic!("a symmetric block in a secondary output must be rejected");
    };
    let message = format!("{err}");
    assert!(message.contains("blk.0.attn_q.weight"), "{message}");
    assert!(message.contains("Q4_0"), "{message}");
    assert!(message.contains("vision.safetensors"), "{message}");
    assert!(message.contains("config.json"), "{message}");

    // An imported K-quant has nowhere to record its ggml geometry.
    let (root, options) = run(
        "token_embd.weight",
        &[256, 1],
        GgufTensorType::Q6K,
        &q6k,
        Some("vision.safetensors"),
        true,
    );
    let outcome = convert_gguf_to_safetensors(options).await;
    fs::remove_dir_all(&root).ok();
    let Err(err) = outcome else {
        panic!("an imported K-quant in a secondary output must be rejected");
    };
    let message = format!("{err}");
    assert!(message.contains("token_embd.weight"), "{message}");
    assert!(message.contains("Q6_K"), "{message}");
    assert!(message.contains("q6k"), "{message}");

    // Scope control: the primary output records both, so it stays allowed.
    let (root, options) = run(
        "blk.0.attn_q.weight",
        &[32, 1],
        GgufTensorType::Q4_0,
        &q4,
        None,
        false,
    );
    let outcome = convert_gguf_to_safetensors(options).await;
    fs::remove_dir_all(&root).ok();
    outcome.expect("the primary output writes config.json and keeps working");

    // Scope control: without the import, Q6_K is dequantized to BF16 and
    // needs no config entry — so a secondary output may carry it.
    let (root, options) = run(
        "token_embd.weight",
        &[256, 1],
        GgufTensorType::Q6K,
        &q6k,
        Some("vision.safetensors"),
        false,
    );
    let outcome = convert_gguf_to_safetensors(options).await;
    fs::remove_dir_all(&root).ok();
    outcome.expect("a dequantized Q6_K embedding needs no config entry");
}

#[test]
fn test_key_remapping_standard() {
    // Standard LLM tensor names
    assert_eq!(
        gguf_name_to_hf("blk.0.attn_q.weight"),
        "model.layers.0.self_attn.q_proj.weight"
    );
    assert_eq!(
        gguf_name_to_hf("blk.31.attn_k.weight"),
        "model.layers.31.self_attn.k_proj.weight"
    );
    assert_eq!(
        gguf_name_to_hf("blk.0.attn_v.weight"),
        "model.layers.0.self_attn.v_proj.weight"
    );
    assert_eq!(
        gguf_name_to_hf("blk.0.attn_output.weight"),
        "model.layers.0.self_attn.o_proj.weight"
    );
    assert_eq!(
        gguf_name_to_hf("blk.0.ffn_gate.weight"),
        "model.layers.0.mlp.gate_proj.weight"
    );
    assert_eq!(
        gguf_name_to_hf("blk.0.ffn_down.weight"),
        "model.layers.0.mlp.down_proj.weight"
    );
    assert_eq!(
        gguf_name_to_hf("blk.0.ffn_up.weight"),
        "model.layers.0.mlp.up_proj.weight"
    );
    assert_eq!(
        gguf_name_to_hf("blk.0.attn_norm.weight"),
        "model.layers.0.input_layernorm.weight"
    );
    assert_eq!(
        gguf_name_to_hf("blk.0.ffn_norm.weight"),
        "model.layers.0.post_attention_layernorm.weight"
    );
    assert_eq!(
        gguf_name_to_hf("token_embd.weight"),
        "model.embed_tokens.weight"
    );
    assert_eq!(gguf_name_to_hf("output_norm.weight"), "model.norm.weight");
    assert_eq!(gguf_name_to_hf("output.weight"), "lm_head.weight");
}

/// A quantized global tensor ships as a `.weight`/`.scales`/`.biases` trio
/// (both the affine `load_quantized_tensor` repack and the K-quant
/// `load_kquant_repack` emit all three). The global renames are whole-string
/// matches, so before this they moved only `.weight` and stranded the
/// sidecars under their GGUF names — the loaders probe `embed_tokens.scales`
/// / `lm_head.scales` to decide a tensor is quantized, so the group silently
/// degraded to a bare packed weight that then failed the dense dtype guard.
#[test]
fn global_renames_carry_the_whole_quant_group() {
    for (gguf, hf) in [("token_embd", "model.embed_tokens"), ("output", "lm_head")] {
        for suffix in [".weight", ".scales", ".biases"] {
            assert_eq!(
                gguf_name_to_hf(&format!("{gguf}{suffix}")),
                format!("{hf}{suffix}"),
                "generic mapper must carry {suffix} for {gguf}"
            );
            assert_eq!(
                gemma4_name_to_hf(&format!("{gguf}{suffix}")).unwrap(),
                format!("{hf}{suffix}"),
                "gemma4 mapper must carry {suffix} for {gguf}"
            );
        }
    }
}

/// The quant-group carry must not over-generalize: `output_norm` is a norm
/// (never quantized) and only its `.weight` is renamed, and a neighbour that
/// merely shares the `token_embd` / `output` prefix is left alone.
#[test]
fn global_renames_do_not_over_generalize() {
    // output_norm.weight keeps its own destination, NOT lm_head.*.
    assert_eq!(gguf_name_to_hf("output_norm.weight"), "model.norm.weight");
    assert_eq!(
        gemma4_name_to_hf("output_norm.weight").unwrap(),
        "model.norm.weight"
    );
    // A non-canonical suffix on a global tensor is not a quant-group member
    // and must pass through unrenamed.
    assert_eq!(gguf_name_to_hf("token_embd.bias"), "token_embd.bias");
    assert_eq!(gguf_name_to_hf("output.bias"), "output.bias");
    // A longer base that merely starts with the same prefix is untouched.
    assert_eq!(
        gguf_name_to_hf("token_embd_extra.weight"),
        "token_embd_extra.weight"
    );
    assert_eq!(
        rename_global_quant_group("output_norm.weight", "output", "lm_head"),
        None,
        "prefix-only match must not rename"
    );
}

/// A tied model (only `token_embd.*`) and an untied one (`token_embd.*` plus
/// `output.*`) must both remap unambiguously now that three keys map where
/// one did before: the six destinations are pairwise distinct, so
/// `remap_keys`' injectivity check has nothing to trip on.
#[test]
fn tied_and_untied_quant_groups_remap_without_collision() {
    let mut seen = std::collections::HashSet::new();
    for base in ["token_embd", "output"] {
        for suffix in [".weight", ".scales", ".biases"] {
            let dest = gguf_name_to_hf(&format!("{base}{suffix}"));
            assert!(
                seen.insert(dest.clone()),
                "duplicate remap destination '{dest}' would collide in remap_keys"
            );
        }
    }
    assert_eq!(seen.len(), 6);
}

#[test]
fn test_key_remapping_qwen35() {
    // Qwen3.5 full-attention layers
    assert_eq!(
        gguf_name_to_hf("blk.3.attn_q_norm.weight"),
        "model.layers.3.self_attn.q_norm.weight"
    );
    assert_eq!(
        gguf_name_to_hf("blk.3.attn_k_norm.weight"),
        "model.layers.3.self_attn.k_norm.weight"
    );

    // Qwen3.5 post_attention_norm (different from ffn_norm)
    assert_eq!(
        gguf_name_to_hf("blk.0.post_attention_norm.weight"),
        "model.layers.0.post_attention_layernorm.weight"
    );

    // Qwen3.5 GatedDeltaNet / linear attention
    assert_eq!(
        gguf_name_to_hf("blk.0.attn_qkv.weight"),
        "model.layers.0.linear_attn.in_proj_qkv.weight"
    );
    assert_eq!(
        gguf_name_to_hf("blk.0.attn_gate.weight"),
        "model.layers.0.linear_attn.in_proj_z.weight"
    );
    assert_eq!(
        gguf_name_to_hf("blk.0.ssm_beta.weight"),
        "model.layers.0.linear_attn.in_proj_b.weight"
    );
    assert_eq!(
        gguf_name_to_hf("blk.0.ssm_alpha.weight"),
        "model.layers.0.linear_attn.in_proj_a.weight"
    );
    assert_eq!(
        gguf_name_to_hf("blk.0.ssm_out.weight"),
        "model.layers.0.linear_attn.out_proj.weight"
    );
    assert_eq!(
        gguf_name_to_hf("blk.0.ssm_conv1d.weight"),
        "model.layers.0.linear_attn.conv1d.weight"
    );
    assert_eq!(
        gguf_name_to_hf("blk.0.ssm_norm.weight"),
        "model.layers.0.linear_attn.norm.weight"
    );
    assert_eq!(
        gguf_name_to_hf("blk.0.ssm_dt.bias"),
        "model.layers.0.linear_attn.dt_bias"
    );
    assert_eq!(
        gguf_name_to_hf("blk.0.ssm_a"),
        "model.layers.0.linear_attn.A_log"
    );
}

fn qwen35_hybrid_test_keys() -> Vec<String> {
    [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.1.linear_attn.in_proj_qkv.weight",
        "model.layers.1.linear_attn.in_proj_z.weight",
        "model.layers.1.linear_attn.out_proj.weight",
    ]
    .into_iter()
    .map(str::to_string)
    .collect()
}

#[test]
fn official_unsloth_gguf_gate_requires_qwen35_arch_and_hybrid_shape() {
    let keys = qwen35_hybrid_test_keys();
    for arch in ["qwen35", "qwen35moe", "qwen3"] {
        let metadata = HashMap::from([(
            "general.architecture".to_string(),
            GgufMetaValue::String(arch.to_string()),
        )]);
        let is_qwen35_hybrid = is_qwen35_hybrid_gguf(&metadata, &keys);
        assert!(
            is_qwen35_hybrid,
            "{arch} plus the hybrid shape must select the fixed map"
        );
        assert_eq!(
            mlx_core::convert::select_official_unsloth_recipe(
                "unsloth",
                true,
                "affine",
                is_qwen35_hybrid,
            ),
            Some(mlx_core::convert::OfficialUnslothRecipeKind::QwenMxfp)
        );
        assert_eq!(
            mlx_core::convert::select_official_unsloth_recipe(
                "unsloth",
                false,
                "nvfp4",
                is_qwen35_hybrid,
            ),
            Some(mlx_core::convert::OfficialUnslothRecipeKind::QwenNvfp4)
        );
    }

    for arch in ["gemma", "llama", "qwen3next"] {
        let metadata = HashMap::from([(
            "general.architecture".to_string(),
            GgufMetaValue::String(arch.to_string()),
        )]);
        assert!(
            !is_qwen35_hybrid_gguf(&metadata, &keys),
            "non-Qwen3.5 arch {arch} must preserve the legacy upgrader"
        );
    }

    let metadata = HashMap::from([(
        "general.architecture".to_string(),
        GgufMetaValue::String("qwen35".to_string()),
    )]);
    assert!(!is_qwen35_hybrid_gguf(
        &metadata,
        &["model.layers.0.self_attn.q_proj.weight".to_string()]
    ));
}

#[test]
fn test_config_extraction() {
    let mut metadata = HashMap::new();
    metadata.insert(
        "general.architecture".to_string(),
        GgufMetaValue::String("qwen3".to_string()),
    );
    metadata.insert(
        "general.name".to_string(),
        GgufMetaValue::String("Qwen3-0.6B".to_string()),
    );
    metadata.insert(
        "qwen3.embedding_length".to_string(),
        GgufMetaValue::Uint32(1024),
    );
    metadata.insert("qwen3.block_count".to_string(), GgufMetaValue::Uint32(28));
    metadata.insert(
        "qwen3.feed_forward_length".to_string(),
        GgufMetaValue::Uint32(3072),
    );
    metadata.insert(
        "qwen3.attention.head_count".to_string(),
        GgufMetaValue::Uint32(16),
    );
    metadata.insert(
        "qwen3.attention.head_count_kv".to_string(),
        GgufMetaValue::Uint32(8),
    );
    metadata.insert(
        "qwen3.attention.layer_norm_rms_epsilon".to_string(),
        GgufMetaValue::Float32(1e-6),
    );

    let config = extract_config(&metadata).unwrap();
    assert_eq!(config["model_type"], "qwen3");
    assert_eq!(config["hidden_size"], 1024);
    assert_eq!(config["num_hidden_layers"], 28);
    assert_eq!(config["intermediate_size"], 3072);
    assert_eq!(config["num_attention_heads"], 16);
    assert_eq!(config["num_key_value_heads"], 8);
    assert_eq!(config["head_dim"], 64); // 1024/16 — no key_length present
}

/// Qwen3 decouples head_dim from hidden_size / num_attention_heads:
/// Qwen3-0.6B has 16 query heads but head_dim 128 (q_proj is [2048, 1024]).
/// GGUF records this as `attention.key_length`, which must win over the
/// `hidden / heads` derivation — otherwise every Qwen3 GGUF fails to load
/// with `q_norm expected [64], got [128]`.
#[test]
fn test_config_extraction_honors_key_length_head_dim() {
    let mut metadata = HashMap::new();
    metadata.insert(
        "general.architecture".to_string(),
        GgufMetaValue::String("qwen3".to_string()),
    );
    metadata.insert(
        "qwen3.embedding_length".to_string(),
        GgufMetaValue::Uint32(1024),
    );
    metadata.insert("qwen3.block_count".to_string(), GgufMetaValue::Uint32(28));
    metadata.insert(
        "qwen3.attention.head_count".to_string(),
        GgufMetaValue::Uint32(16),
    );
    metadata.insert(
        "qwen3.attention.head_count_kv".to_string(),
        GgufMetaValue::Uint32(8),
    );
    // The decoupled head_dim: 128, not 1024/16 = 64.
    metadata.insert(
        "qwen3.attention.key_length".to_string(),
        GgufMetaValue::Uint32(128),
    );

    let config = extract_config(&metadata).unwrap();
    assert_eq!(config["head_dim"], 128);
}

/// Gemma4 must NOT adopt `attention.key_length` as its top-level head_dim:
/// its sliding-window layers use head_dim 256 and its global layers 512, so
/// the GGUF reports key_length=512 alongside key_length_swa=256 and neither
/// is the single answer. The native Gemma4 loader derives per-layer-type
/// dims itself and ignores this field, which stays `hidden / heads` = 240
/// for 12B. This locks in byte-identity with existing Gemma4 K-quant
/// conversions (the reference artifact carries head_dim 240, not 512).
#[test]
fn test_config_extraction_gemma4_ignores_key_length() {
    let mut metadata = HashMap::new();
    metadata.insert(
        "general.architecture".to_string(),
        GgufMetaValue::String("gemma4".to_string()),
    );
    metadata.insert(
        "gemma4.embedding_length".to_string(),
        GgufMetaValue::Uint32(3840),
    );
    metadata.insert(
        "gemma4.attention.head_count".to_string(),
        GgufMetaValue::Uint32(16),
    );
    metadata.insert(
        "gemma4.attention.key_length".to_string(),
        GgufMetaValue::Uint32(512),
    );

    let config = extract_config(&metadata).unwrap();
    assert_eq!(config["head_dim"], 240); // 3840/16 — key_length ignored
}

#[test]
fn test_align_offset() {
    assert_eq!(align_offset(0, 32), 0);
    assert_eq!(align_offset(1, 32), 32);
    assert_eq!(align_offset(32, 32), 32);
    assert_eq!(align_offset(33, 32), 64);
    assert_eq!(align_offset(63, 32), 64);
    assert_eq!(align_offset(64, 32), 64);
}

#[test]
fn test_tensor_info_shapes() {
    let info = GgufTensorInfo {
        name: "test".to_string(),
        n_dims: 2,
        dims: vec![768, 1024], // GGUF order: [cols, rows]
        tensor_type: GgufTensorType::BF16,
        offset: 0,
    };

    // MLX shape should be reversed
    assert_eq!(info.mlx_shape(), vec![1024, 768]);
    assert_eq!(info.num_elements().unwrap(), 786432);
    assert_eq!(info.data_size().unwrap(), 786432 * 2); // BF16 = 2 bytes
}

fn prism_sign_values(width: usize) -> Vec<i32> {
    (0..width)
        .map(|i| if i % 3 == 0 { -1 } else { 1 })
        .collect()
}

fn prism_metadata() -> Vec<(&'static str, GgufMetaValue)> {
    vec![
        (
            "general.architecture",
            GgufMetaValue::String("qwen35".to_string()),
        ),
        ("general.quantization_version", GgufMetaValue::Uint32(2)),
        ("qwen35.embedding_length", GgufMetaValue::Uint32(64)),
        ("qwen35.block_count", GgufMetaValue::Uint32(1)),
        ("qwen35.ssm.state_size", GgufMetaValue::Uint32(128)),
        ("qwen35.ssm.inner_size", GgufMetaValue::Uint32(6144)),
        ("qwen35.ssm.time_step_rank", GgufMetaValue::Uint32(48)),
        ("qwen35.ssm.group_count", GgufMetaValue::Uint32(16)),
        ("qwen35.ssm.conv_kernel", GgufMetaValue::Uint32(4)),
        ("qwen35.full_attention_interval", GgufMetaValue::Uint32(4)),
        ("prism.hadamard.version", GgufMetaValue::Uint32(1)),
        ("prism.hadamard.block_size", GgufMetaValue::Uint32(1024)),
        (
            "prism.hadamard.transform",
            GgufMetaValue::String("normalized-sylvester-walsh-hadamard".to_string()),
        ),
        (
            "prism.hadamard.axis",
            GgufMetaValue::String("input-last-dimension".to_string()),
        ),
        (
            "prism.hadamard.sign_mode",
            GgufMetaValue::String("explicit".to_string()),
        ),
        (
            "prism.hadamard.weight_names",
            GgufMetaValue::ArrayString(vec!["blk.0.attn_qkv.weight".to_string()]),
        ),
        (
            "prism.hadamard.inverse_weight_names",
            GgufMetaValue::ArrayString(vec!["token_embd.weight".to_string()]),
        ),
        (
            "prism.hadamard.sign_widths",
            GgufMetaValue::ArrayI32(vec![1024]),
        ),
        (
            "prism.hadamard.sign_values",
            GgufMetaValue::ArrayI32(prism_sign_values(1024)),
        ),
        ("prism.hadamard.gdn_v_grouped", GgufMetaValue::Bool(true)),
    ]
}

fn pq2_payload(rows: usize, k: usize, fill: impl Fn(usize, usize) -> u8) -> Vec<u8> {
    let mut payload = Vec::with_capacity(rows * k / 128 * 34);
    for block in 0..rows * k / 128 {
        payload.extend_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
        for j in 0..32 {
            payload.push(fill(block, j));
        }
    }
    payload
}

fn prism_tensors() -> Vec<(&'static str, Vec<u64>, GgufTensorType, Vec<u8>)> {
    vec![
        (
            "blk.0.attn_qkv.weight",
            vec![1024, 2],
            GgufTensorType::PQ2_0,
            pq2_payload(2, 1024, |_, j| j as u8),
        ),
        (
            "token_embd.weight",
            vec![1024, 2],
            GgufTensorType::PQ2_0,
            pq2_payload(2, 1024, |_, j| j as u8),
        ),
        (
            "output_norm.weight",
            vec![64],
            GgufTensorType::BF16,
            vec![0u8; 128],
        ),
        (
            "blk.0.attn_norm.weight",
            vec![64],
            GgufTensorType::F32,
            vec![0u8; 256],
        ),
    ]
}

fn write_prism_gguf(
    root: &Path,
    metadata: &[(&str, GgufMetaValue)],
    tensors: &[(&str, Vec<u64>, GgufTensorType, Vec<u8>)],
) -> PathBuf {
    let refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = tensors
        .iter()
        .map(|(name, dims, ty, data)| (*name, dims.as_slice(), *ty, data.as_slice()))
        .collect();
    let input = root.join("Ternary-Bonsai-2-27B-PQ2_0.gguf");
    fs::write(&input, build_minimal_gguf(metadata, &refs)).unwrap();
    input
}

fn prism_temp_dir(label: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "mlx-node-prism-hadamard-{label}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();
    root
}

fn pq2_blocks(scales: &[f32], code_byte: impl Fn(usize, usize) -> u8) -> Vec<u8> {
    let mut payload = Vec::with_capacity(scales.len() * 34);
    for (block, &d) in scales.iter().enumerate() {
        payload.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        for j in 0..32 {
            payload.push(code_byte(block, j));
        }
    }
    payload
}

fn assert_pq2_dequant_matches_ggml(dims: Vec<u64>, scales: &[f32], payload: &[u8], label: &str) {
    let tensor = GgufTensorInfo {
        name: "blk.0.attn_qkv.weight".to_string(),
        n_dims: 2,
        dims,
        tensor_type: GgufTensorType::PQ2_0,
        offset: 0,
    };
    let gguf = GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: 1,
        metadata: HashMap::new(),
        tensors: vec![tensor.clone()],
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    };
    let mut cursor = std::io::Cursor::new(payload.to_vec());
    let out = load_quantized_tensor(&mut cursor, &gguf, &tensor).unwrap();
    let by_name: HashMap<String, MxArray> = out.into_iter().collect();
    let weight = &by_name["blk.0.attn_qkv.weight"];
    let scale_arr = &by_name["blk.0.attn_qkv.scales"];
    let bias_arr = &by_name["blk.0.attn_qkv.biases"];
    assert_eq!(weight.dtype().unwrap(), DType::Uint32, "{label}");
    assert_eq!(scale_arr.dtype().unwrap(), DType::Float16, "{label}");
    assert_eq!(bias_arr.dtype().unwrap(), DType::Float16, "{label}");

    let dequantized = dequantize_affine(weight, scale_arr, bias_arr, 2, 128);
    assert_eq!(dequantized.len(), scales.len() * 128, "{label}");
    for (i, &got) in dequantized.iter().enumerate() {
        let block = i / 128;
        let n = i % 128;
        let d = half::f16::from_f32(scales[block]).to_f32();
        let code = (payload[block * 34 + 2 + n / 4] >> (2 * (n % 4))) & 0x3;
        let want = d * (f32::from(code) - 1.0);
        assert_eq!(got, want, "{label} element {i} code {code}");
    }

    let scale_host = scale_arr.astype(DType::Float32).unwrap();
    let bias_host = bias_arr.astype(DType::Float32).unwrap();
    for (block, &d) in scales.iter().enumerate() {
        let d = half::f16::from_f32(d).to_f32();
        assert_eq!(scale_host.item_at_float32(block).unwrap(), d, "{label}");
        assert_eq!(bias_host.item_at_float32(block).unwrap(), -d, "{label}");
    }
}

#[test]
fn prism_hadamard_pq2_0_repacks_blocks_with_ggml_exactness() {
    let scales: [f32; 8] = [1.0, -0.5, 0.0, 2.0, -1.5, 0.25, 3.0, -2.0];
    let payload = pq2_blocks(&scales, |block, j| (block * 32 + j) as u8);
    assert_pq2_dequant_matches_ggml(vec![1024, 1], &scales, &payload, "single-row");

    let row_scales: [f32; 8] = [0.75, -1.25, 2.5, 0.125, -3.0, 1.5, -0.625, 4.0];
    let payload = pq2_blocks(&row_scales, |block, j| (block * 97 + j * 13) as u8);
    assert_pq2_dequant_matches_ggml(vec![512, 2], &row_scales, &payload, "two-row");
}

#[test]
fn prism_hadamard_pq2_0_rejects_malformed_payloads() {
    let gguf = |dims: Vec<u64>| GgufFile {
        version: GGUF_VERSION_3,
        tensor_count: 1,
        metadata: HashMap::new(),
        tensors: vec![GgufTensorInfo {
            name: "blk.0.attn_qkv.weight".to_string(),
            n_dims: dims.len() as u32,
            dims,
            tensor_type: GgufTensorType::PQ2_0,
            offset: 0,
        }],
        alignment: GGUF_DEFAULT_ALIGNMENT,
        data_offset: 0,
    };

    for bits in [0x7C00u16, 0x7E00u16] {
        let file = gguf(vec![128, 1]);
        let tensor = file.tensors[0].clone();
        let mut payload = vec![0u8; 34];
        payload[..2].copy_from_slice(&bits.to_le_bytes());
        let mut cursor = std::io::Cursor::new(payload);
        let err = load_quantized_tensor(&mut cursor, &file, &tensor)
            .err()
            .expect("a non-finite PQ2_0 scale must be rejected");
        assert!(err.reason.contains("finite"), "{}", err.reason);
    }

    let file = gguf(vec![127, 1]);
    let tensor = file.tensors[0].clone();
    let mut cursor = std::io::Cursor::new(vec![0u8; 34]);
    let err = load_quantized_tensor(&mut cursor, &file, &tensor)
        .err()
        .expect("a last dim of 127 is not a PQ2_0 block multiple");
    assert!(
        err.reason.contains("multiple of block size 128"),
        "{}",
        err.reason
    );

    let file = gguf(vec![256, 1]);
    let tensor = file.tensors[0].clone();
    let mut cursor = std::io::Cursor::new(vec![0u8; 34]);
    let err = load_quantized_tensor(&mut cursor, &file, &tensor)
        .err()
        .expect("a truncated PQ2_0 payload must be rejected");
    assert!(err.reason.contains("Failed to read"), "{}", err.reason);
}

#[test]
fn prism_hadamard_pq2_0_declares_affine_2_of_128_without_symmetric_marker() {
    let profile = SourceQuantProfile::for_gguf_type(GgufTensorType::PQ2_0)
        .expect("PQ2_0 must carry a source profile");
    assert_eq!(profile.bits, 2);
    assert_eq!(profile.group_size, 128);
    assert_eq!(profile.mode, "affine");
    assert_eq!(profile.symmetric_zero_point, None);
    assert!(profile.requires_explicit_entry());
    assert!(symmetric_zero_point(GgufTensorType::PQ2_0).is_none());
    assert_eq!(GgufTensorType::PQ2_0.type_size(), 34);
    assert_eq!(GgufTensorType::PQ2_0.block_size(), 128);
    assert_eq!(GgufTensorType::PQ2_0.name(), "PQ2_0");
    assert!(GgufTensorType::PQ2_0.is_mlx_affine_quantized());
    assert!(GgufTensorType::PQ2_0.k_quant_format().is_none());
    let json = profile.to_json();
    assert_eq!(json["bits"], serde_json::json!(2));
    assert_eq!(json["group_size"], serde_json::json!(128));
    assert_eq!(json["mode"], serde_json::json!("affine"));
    assert!(json.get(SYMMETRIC_ZERO_POINT_KEY).is_none());
}

#[test]
fn prism_hadamard_gguf_config_parses_normalized_contract() {
    let root = prism_temp_dir("parse");
    let input = write_prism_gguf(&root, &prism_metadata(), &prism_tensors());
    let gguf = parse_gguf(&input).unwrap();
    let contract = prism_hadamard_config(&gguf)
        .unwrap()
        .expect("a prism.hadamard fixture must produce a contract");
    assert_eq!(contract.version, 1);
    assert_eq!(contract.block_size, 1024);
    assert_eq!(contract.transform, "normalized-sylvester-walsh-hadamard");
    assert_eq!(contract.axis, "input-last-dimension");
    assert_eq!(contract.sign_mode, "explicit");
    assert_eq!(
        contract.weight_names,
        vec!["layers.0.linear_attn.in_proj_qkv.weight".to_string()]
    );
    assert_eq!(
        contract.inverse_weight_names,
        vec!["embedding.weight".to_string()]
    );
    assert_eq!(contract.sign_widths, vec![1024]);
    assert_eq!(contract.sign_values.len(), 1024);
    assert!(contract.gdn_v_grouped);
    fs::remove_dir_all(&root).ok();
}

#[test]
fn prism_hadamard_gguf_config_absent_without_marker() {
    let root = prism_temp_dir("absent");
    let metadata = vec![
        (
            "general.architecture",
            GgufMetaValue::String("qwen35".to_string()),
        ),
        ("qwen35.block_count", GgufMetaValue::Uint32(1)),
    ];
    let input = write_prism_gguf(&root, &metadata, &prism_tensors());
    let gguf = parse_gguf(&input).unwrap();
    assert!(prism_hadamard_config(&gguf).unwrap().is_none());
    fs::remove_dir_all(&root).ok();
}

#[test]
fn prism_hadamard_gguf_config_rejects_header_mutations() {
    let cases: Vec<(
        &str,
        Vec<(&'static str, GgufMetaValue)>,
        Vec<(&'static str, Vec<u64>, GgufTensorType, Vec<u8>)>,
    )> = vec![
        (
            "unknown key",
            prism_metadata()
                .into_iter()
                .chain([("prism.hadamard.extra", GgufMetaValue::Uint32(1))])
                .collect(),
            prism_tensors(),
        ),
        (
            "non-qwen35 architecture",
            prism_metadata()
                .into_iter()
                .map(|(k, v)| {
                    if k == "general.architecture" {
                        (k, GgufMetaValue::String("qwen3".to_string()))
                    } else {
                        (k, v)
                    }
                })
                .collect(),
            prism_tensors(),
        ),
        (
            "MTP metadata",
            prism_metadata()
                .into_iter()
                .chain([("qwen35.nextn_predict_layers", GgufMetaValue::Uint32(1))])
                .collect(),
            prism_tensors(),
        ),
        (
            "absent declared weight",
            prism_metadata()
                .into_iter()
                .map(|(k, v)| {
                    if k == "prism.hadamard.weight_names" {
                        (
                            k,
                            GgufMetaValue::ArrayString(vec![
                                "blk.0.attn_qkv.weight".to_string(),
                                "blk.0.ffn_up.weight".to_string(),
                            ]),
                        )
                    } else {
                        (k, v)
                    }
                })
                .collect(),
            prism_tensors(),
        ),
        (
            "dense declared weight",
            prism_metadata()
                .into_iter()
                .map(|(k, v)| {
                    if k == "prism.hadamard.weight_names" {
                        (
                            k,
                            GgufMetaValue::ArrayString(vec![
                                "blk.0.attn_qkv.weight".to_string(),
                                "output_norm.weight".to_string(),
                            ]),
                        )
                    } else {
                        (k, v)
                    }
                })
                .collect(),
            prism_tensors(),
        ),
        (
            "uncovered PQ2_0 tensor",
            prism_metadata(),
            prism_tensors()
                .into_iter()
                .chain([(
                    "blk.0.ffn_down.weight",
                    vec![1024, 2],
                    GgufTensorType::PQ2_0,
                    pq2_payload(2, 1024, |_, j| j as u8),
                )])
                .collect(),
        ),
        (
            "non-PQ2_0 quantized tensor",
            prism_metadata(),
            prism_tensors()
                .into_iter()
                .chain([(
                    "blk.0.ffn_down.weight",
                    vec![32, 2],
                    GgufTensorType::Q4_0,
                    vec![0u8; 36],
                )])
                .collect(),
        ),
        (
            "nonmatching declared width",
            prism_metadata(),
            prism_tensors()
                .into_iter()
                .map(|(name, dims, ty, data)| {
                    if name == "blk.0.attn_qkv.weight" {
                        (
                            name,
                            vec![2048, 1],
                            ty,
                            pq2_payload(1, 2048, |_, j| j as u8),
                        )
                    } else {
                        (name, dims, ty, data)
                    }
                })
                .collect(),
        ),
        (
            "bad version",
            prism_metadata()
                .into_iter()
                .map(|(k, v)| {
                    if k == "prism.hadamard.version" {
                        (k, GgufMetaValue::Uint32(2))
                    } else {
                        (k, v)
                    }
                })
                .collect(),
            prism_tensors(),
        ),
    ];
    for (label, metadata, tensors) in cases {
        let root = prism_temp_dir(&format!("reject-{}", label.replace(' ', "-")));
        let input = write_prism_gguf(&root, &metadata, &tensors);
        let gguf = parse_gguf(&input).unwrap();
        assert!(
            prism_hadamard_config(&gguf).is_err(),
            "mutation '{label}' must be rejected"
        );
        fs::remove_dir_all(&root).ok();
    }
}

#[tokio::test]
async fn prism_hadamard_conversion_rejects_requantization_before_output() {
    if !mlx_core::test_support::in_own_process(
        "utils::gguf::tests::prism_hadamard_conversion_rejects_requantization_before_output",
    ) {
        return;
    }
    for (label, mutate) in [
        (
            "quantize",
            Box::new(|o: &mut GgufConversionOptions| o.quantize = Some(true))
                as Box<dyn Fn(&mut GgufConversionOptions)>,
        ),
        (
            "q-recipe",
            Box::new(|o: &mut GgufConversionOptions| o.quant_recipe = Some("default".to_string())),
        ),
        (
            "mxfp",
            Box::new(|o: &mut GgufConversionOptions| o.quant_mxfp = Some(true)),
        ),
        (
            "imatrix",
            Box::new(|o: &mut GgufConversionOptions| {
                o.imatrix_path = Some("/tmp/imatrix.dat".to_string())
            }),
        ),
        (
            "vlm-key-prefix",
            Box::new(|o: &mut GgufConversionOptions| o.vlm_key_prefix = Some(true)),
        ),
        (
            "secondary output",
            Box::new(|o: &mut GgufConversionOptions| {
                o.output_filename = Some("vision.safetensors".to_string())
            }),
        ),
    ] {
        let root = prism_temp_dir(&format!("preflight-{label}"));
        let input = write_prism_gguf(&root, &prism_metadata(), &prism_tensors());
        let output = root.join("out");
        fs::create_dir_all(&output).unwrap();
        let existing = output.join("model.safetensors");
        let sentinel = b"a previously converted model that must survive a failed re-convert";
        fs::write(&existing, sentinel).unwrap();
        let mut options = GgufConversionOptions {
            input_path: input.to_string_lossy().into_owned(),
            output_dir: output.to_string_lossy().into_owned(),
            config_source_dir: None,
            dtype: None,
            verbose: Some(false),
            quantize: Some(false),
            quant_bits: None,
            quant_group_size: None,
            quant_mode: None,
            quant_recipe: None,
            imatrix_path: None,
            output_filename: None,
            vlm_key_prefix: Some(false),
            quant_mxfp: Some(false),
            import_k_quants: Some(false),
            native_qwen35_layout: None,
        };
        mutate(&mut options);
        assert!(
            convert_gguf_to_safetensors(options).await.is_err(),
            "{label} must be rejected for a prism.hadamard source"
        );
        assert_eq!(
            fs::read(&existing).unwrap(),
            sentinel,
            "{label}: the destination was written before preflight rejected"
        );
        fs::remove_dir_all(&root).ok();
    }
}

#[tokio::test]
async fn prism_hadamard_conversion_writes_contract_and_preserves_dtypes() {
    if !mlx_core::test_support::in_own_process(
        "utils::gguf::tests::prism_hadamard_conversion_writes_contract_and_preserves_dtypes",
    ) {
        return;
    }
    let root = prism_temp_dir("convert");
    let input = write_prism_gguf(&root, &prism_metadata(), &prism_tensors());
    let output = root.join("out");
    fs::create_dir_all(&output).unwrap();
    convert_gguf_to_safetensors(GgufConversionOptions {
        input_path: input.to_string_lossy().into_owned(),
        output_dir: output.to_string_lossy().into_owned(),
        config_source_dir: None,
        dtype: Some("float16".to_string()),
        verbose: Some(false),
        quantize: Some(false),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: None,
        quant_recipe: None,
        imatrix_path: None,
        output_filename: None,
        vlm_key_prefix: Some(false),
        quant_mxfp: Some(false),
        import_k_quants: Some(false),
        native_qwen35_layout: None,
    })
    .await
    .unwrap_or_else(|e| panic!("prism.hadamard conversion must succeed: {}", e.reason));

    let config: serde_json::Value =
        serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
    assert_eq!(config["model_type"], serde_json::json!("qwen3_5"));
    assert_eq!(config["qwen35_gguf_gdn_layout"], serde_json::json!("tiled"));
    let contract = &config["prism_hadamard"];
    assert_eq!(contract["version"], serde_json::json!(1));
    assert_eq!(contract["block_size"], serde_json::json!(1024));
    assert_eq!(
        contract["weight_names"],
        serde_json::json!(["layers.0.linear_attn.in_proj_qkv.weight"])
    );
    assert_eq!(
        contract["inverse_weight_names"],
        serde_json::json!(["embedding.weight"])
    );
    assert_eq!(contract["sign_widths"], serde_json::json!([1024]));
    assert_eq!(contract["sign_mode"], serde_json::json!("explicit"));
    assert_eq!(contract["gdn_v_grouped"], serde_json::json!(true));

    let safetensors =
        mlx_core::utils::safetensors::SafeTensorsFile::load(output.join("model.safetensors"))
            .unwrap();
    use mlx_core::utils::safetensors::SafeTensorDType;
    let dtype_of = |key: &str| safetensors.tensors[key].dtype.clone();
    assert!(matches!(
        dtype_of("model.norm.weight"),
        SafeTensorDType::BF16
    ));
    assert!(matches!(
        dtype_of("model.layers.0.input_layernorm.weight"),
        SafeTensorDType::F32
    ));
    assert!(matches!(
        dtype_of("model.layers.0.linear_attn.in_proj_qkv.weight"),
        SafeTensorDType::U32
    ));
    assert!(matches!(
        dtype_of("model.layers.0.linear_attn.in_proj_qkv.scales"),
        SafeTensorDType::F16
    ));
    assert!(matches!(
        dtype_of("model.embed_tokens.weight"),
        SafeTensorDType::U32
    ));
    fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn prism_hadamard_conversion_rejects_conflicting_supplied_config() {
    if !mlx_core::test_support::in_own_process(
        "utils::gguf::tests::prism_hadamard_conversion_rejects_conflicting_supplied_config",
    ) {
        return;
    }
    let root = prism_temp_dir("supplied");
    let input = write_prism_gguf(&root, &prism_metadata(), &prism_tensors());
    fs::write(
        root.join("config.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "model_type": "qwen3_5",
            "hidden_size": 4096,
        }))
        .unwrap(),
    )
    .unwrap();
    let output = root.join("out");
    fs::create_dir_all(&output).unwrap();
    let existing = output.join("model.safetensors");
    let sentinel = b"a previously converted model that must survive a failed re-convert";
    fs::write(&existing, sentinel).unwrap();
    let err = convert_gguf_to_safetensors(GgufConversionOptions {
        input_path: input.to_string_lossy().into_owned(),
        output_dir: output.to_string_lossy().into_owned(),
        config_source_dir: None,
        dtype: None,
        verbose: Some(false),
        quantize: Some(false),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: None,
        quant_recipe: None,
        imatrix_path: None,
        output_filename: None,
        vlm_key_prefix: Some(false),
        quant_mxfp: Some(false),
        import_k_quants: Some(false),
        native_qwen35_layout: None,
    })
    .await
    .err()
    .expect("a conflicting supplied config must be rejected");
    assert!(err.reason.contains("conflicts"), "{}", err.reason);
    assert_eq!(fs::read(&existing).unwrap(), sentinel);
    fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn prism_hadamard_native_cache_marks_source_dtype_and_contract() {
    let root = prism_temp_dir("native-cache");
    let input = write_prism_gguf(&root, &prism_metadata(), &prism_tensors());
    let cache_root = root.join("native-cache");
    let output = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
        .await
        .unwrap_or_else(|e| panic!("native preparation must succeed: {}", e.reason));
    let marker = fs::read_to_string(output.join(".complete")).unwrap();
    assert!(marker.contains("dtype=source\n"), "{marker}");
    let config: serde_json::Value =
        serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
    assert!(config.get("prism_hadamard").is_some());
    assert_eq!(config["qwen35_gguf_gdn_layout"], serde_json::json!("tiled"));
    assert!(output.join("gguf-source.json").is_file());
    fs::remove_dir_all(&root).ok();
}

// ── Native GGUF cache sweep tests (issue 173) ───────────────────────────

#[cfg(unix)]
struct NativeSweepTestDir(PathBuf);

#[cfg(unix)]
impl NativeSweepTestDir {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "mlx-node-native-sweep-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn path(&self) -> &Path {
        &self.0
    }
    fn source(&self) -> PathBuf {
        let dir = self.0.join("model");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
        fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
        let input = dir.join("model.gguf");
        fs::write(
            &input,
            build_minimal_gguf(
                &[
                    (
                        "general.architecture",
                        GgufMetaValue::String("qwen35".to_string()),
                    ),
                    ("qwen35.block_count", GgufMetaValue::Uint32(1)),
                    ("qwen35.full_attention_interval", GgufMetaValue::Uint32(4)),
                ],
                &[("output_norm.weight", &[1], GgufTensorType::BF16, &[0, 0])],
            ),
        )
        .unwrap();
        input
    }
}

#[cfg(unix)]
impl Drop for NativeSweepTestDir {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).ok();
    }
}

/// Write a `.complete` marker for `source`'s current digests. `format` and
/// `companion` are injectable so stale variants can be produced.
#[cfg(unix)]
fn native_sweep_marker(
    source: &Path,
    format: u32,
    companion: Option<&Path>,
    include_companion: bool,
) -> String {
    let source = source.canonicalize().unwrap();
    let meta = fs::metadata(&source).unwrap();
    let identity = source_file_identity_digest(&source, &meta);
    let assets = qwen35_native_asset_digest(source.parent().unwrap()).unwrap();
    let (companion_path, companion_digest) = match companion {
        Some(path) => {
            let path = path.canonicalize().unwrap();
            let meta = fs::metadata(&path).unwrap();
            (
                path.display().to_string(),
                source_file_identity_digest(&path, &meta),
            )
        }
        None => ("none".to_string(), "none".to_string()),
    };
    format!(
        "format={format}\nsource={}\nsource_identity_sha256={identity}\nsize={}\nmodified_ns=1\nassets_sha256={assets}\nlayout=tiled\n{}companion_sha256={companion_digest}\ndtype=bf16\n",
        source.display(),
        meta.len(),
        if include_companion {
            format!("companion={companion_path}\n")
        } else {
            String::new()
        },
    )
}

/// Entry directories can only be aged through their `.complete` mtime
/// (the dir mtime is just the fallback); temp files age via their own
/// mtime.
#[cfg(unix)]
fn native_sweep_age_file(path: &Path) {
    let past = std::time::SystemTime::now() - std::time::Duration::from_secs(2 * 24 * 3600);
    OpenOptions::new()
        .write(true)
        .open(path)
        .unwrap()
        .set_times(fs::FileTimes::new().set_modified(past))
        .unwrap();
}

/// Age a directory itself (for the tmp leftover whose only witness is the
/// dir mtime). `utimensat` works on a plain path where `File::set_times`
/// needs a writable fd a directory cannot provide.
#[cfg(unix)]
fn native_sweep_age_dir(path: &Path) {
    use std::os::unix::ffi::OsStrExt;
    let seconds = (std::time::SystemTime::now() - std::time::Duration::from_secs(2 * 24 * 3600))
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64;
    let times = [
        libc::timespec {
            tv_sec: seconds,
            tv_nsec: 0,
        },
        libc::timespec {
            tv_sec: seconds,
            tv_nsec: 0,
        },
    ];
    let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
    // SAFETY: `c_path` is a live NUL-terminated string and `times` points
    // at two valid timespecs for the duration of the call.
    let result = unsafe { libc::utimensat(libc::AT_FDCWD, c_path.as_ptr(), times.as_ptr(), 0) };
    assert_eq!(
        result,
        0,
        "utimensat failed: {:?}",
        std::io::Error::last_os_error()
    );
}

/// Largest plausible pid: above the platform pid_max on macOS and Linux,
/// so `kill(pid, 0)` reports ESRCH and the pid reads as dead.
#[cfg(unix)]
fn dead_test_pid() -> u32 {
    i32::MAX as u32
}

/// A syntactically valid cache-entry name (`{stem}-{len}-{modified}-v{fmt}-
/// {64hex}-{64hex}`) so sweep fixtures stay deletion candidates; anything
/// else under the root is foreign and must survive the sweep.
#[cfg(unix)]
fn native_sweep_entry_name(stem: &str) -> String {
    format!(
        "{stem}-1-1-v{NATIVE_GGUF_ASSETS_FORMAT}-{}-{}",
        "a".repeat(64),
        "b".repeat(64)
    )
}

// The std Mutex guard must stay held across the awaits below: it
// serializes sidecar and sweep tests on other threads for the whole test,
// and `#[tokio::test]`'s current-thread runtime cannot deadlock on it.
#[allow(clippy::await_holding_lock)]
#[cfg(unix)]
#[tokio::test]
async fn native_gguf_sweep_removes_stale_orphans_and_keeps_live_entries() {
    let _env_guard = sweep_env_lock().lock().unwrap();
    let root = NativeSweepTestDir::new("mixed");
    let input = root.source();
    let cache_root = root.path().join("cache");

    let live = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
        .await
        .unwrap();

    // Orphan: gone source, aged marker → deleted on the next prepare.
    let orphan = cache_root.join(native_sweep_entry_name("orphan"));
    fs::create_dir_all(&orphan).unwrap();
    fs::write(orphan.join("model.safetensors"), b"x").unwrap();
    let orphan_marker = orphan.join(".complete");
    fs::write(
        &orphan_marker,
        format!(
            "format={NATIVE_GGUF_ASSETS_FORMAT}\nsource={}\nsource_identity_sha256=x\nsize=1\nmodified_ns=1\nassets_sha256=x\nlayout=tiled\ncompanion=none\ncompanion_sha256=none\ndtype=bf16\n",
            root.path().join("missing.gguf").display()
        ),
    )
    .unwrap();
    native_sweep_age_file(&orphan_marker);

    // Orphan whose source is gone but still fresh: the mtime grace keeps it.
    let fresh_orphan = cache_root.join(native_sweep_entry_name("fresh-orphan"));
    fs::create_dir_all(&fresh_orphan).unwrap();
    fs::write(
        fresh_orphan.join(".complete"),
        format!(
            "format={NATIVE_GGUF_ASSETS_FORMAT}\nsource={}\nsource_identity_sha256=x\nsize=1\nmodified_ns=1\nassets_sha256=x\nlayout=tiled\ncompanion=none\ncompanion_sha256=none\ndtype=bf16\n",
            root.path().join("missing-fresh.gguf").display()
        ),
    )
    .unwrap();

    // Legacy v7 weight entries are stale once aged.
    let outdated = cache_root.join(native_sweep_entry_name("outdated").replace(
        &format!("-v{NATIVE_GGUF_ASSETS_FORMAT}-"),
        &format!("-v{}-", NATIVE_GGUF_ASSETS_FORMAT - 1),
    ));
    fs::create_dir_all(&outdated).unwrap();
    let outdated_marker = outdated.join(".complete");
    fs::write(&outdated_marker, native_sweep_marker(&input, 7, None, true)).unwrap();
    native_sweep_age_file(&outdated_marker);

    // Pre-fix marker without `companion=`: unverifiable → stale once aged.
    let unverifiable = cache_root.join(native_sweep_entry_name("unverifiable"));
    fs::create_dir_all(&unverifiable).unwrap();
    let unverifiable_marker = unverifiable.join(".complete");
    fs::write(
        &unverifiable_marker,
        native_sweep_marker(&input, NATIVE_GGUF_ASSETS_FORMAT, None, false),
    )
    .unwrap();
    native_sweep_age_file(&unverifiable_marker);

    // Fully valid aged entry stays: a healthy cache is never swept.
    let healthy = cache_root.join(native_sweep_entry_name("healthy"));
    fs::create_dir_all(&healthy).unwrap();
    let healthy_marker = healthy.join(".complete");
    fs::write(
        &healthy_marker,
        native_sweep_marker(&input, NATIVE_GGUF_ASSETS_FORMAT, None, true),
    )
    .unwrap();
    native_sweep_age_file(&healthy_marker);

    // Marker-less aged entry: stale, and its lock file is free.
    let markerless = cache_root.join(native_sweep_entry_name("markerless"));
    fs::create_dir_all(&markerless).unwrap();
    fs::write(markerless.join("model.safetensors"), b"x").unwrap();
    native_sweep_age_dir(&markerless);

    // Stale entry whose lock is held by a live writer: skipped.
    let held_name = native_sweep_entry_name("held");
    let held = cache_root.join(&held_name);
    fs::create_dir_all(&held).unwrap();
    let held_marker = held.join(".complete");
    fs::write(
        &held_marker,
        format!(
            "format={NATIVE_GGUF_ASSETS_FORMAT}\nsource={}\nsource_identity_sha256=x\nsize=1\nmodified_ns=1\nassets_sha256=x\nlayout=tiled\ncompanion=none\ncompanion_sha256=none\ndtype=bf16\n",
            root.path().join("missing-held.gguf").display()
        ),
    )
    .unwrap();
    native_sweep_age_file(&held_marker);
    let held_lock =
        Qwen35NativeCacheLock::acquire(&cache_root.join(format!(".{held_name}.lock"))).unwrap();

    // Leftovers: dead-pid staging + write probe removed; live-pid and
    // fresh leftovers kept; a finished assets sidecar is never an orphan.
    // Suffixes must be producer-valid v4 simple uuids (version nibble at
    // index 12 = '4', variant nibble at index 16 in 89ab).
    let dead_staging = cache_root.join(format!(
        ".{}.staging-{}-{}",
        native_sweep_entry_name("dead"),
        dead_test_pid(),
        "dddddddddddd4dddaddddddddddddddd"
    ));
    fs::create_dir_all(&dead_staging).unwrap();
    let live_staging = cache_root.join(format!(
        ".{}.staging-{}-{}",
        native_sweep_entry_name("live"),
        std::process::id(),
        "eeeeeeeeeeee4eee8eeeeeeeeeeeeeee"
    ));
    fs::create_dir_all(&live_staging).unwrap();
    // A live-pid staging dir WITH `.complete` is a load output an
    // in-process model reopens later: the registry lease keeps it while
    // the pid lives — once released it is reclaimable debris.
    let live_staging_complete = cache_root.join(format!(
        ".{}.staging-{}-{}",
        native_sweep_entry_name("livedone"),
        std::process::id(),
        "aaaaaaaaaaaa4aaa8aaaaaaaaaaaaaaa"
    ));
    fs::create_dir_all(&live_staging_complete).unwrap();
    fs::write(live_staging_complete.join(".complete"), b"marker").unwrap();
    native_sweep_age_dir(&live_staging_complete);
    native_gguf_lease_in_use(&cache_root, &live_staging_complete, None);
    // A live-pid staging dir WITHOUT `.complete` and older than the
    // grace is mid-write/failed debris: still deleted.
    let live_staging_debris = cache_root.join(format!(
        ".{}.staging-{}-{}",
        native_sweep_entry_name("debris"),
        std::process::id(),
        "bbbbbbbbbbbb4bbb8bbbbbbbbbbbbbbb"
    ));
    fs::create_dir_all(&live_staging_debris).unwrap();
    native_sweep_age_dir(&live_staging_debris);
    // Staging dirs the producer cannot emit are foreign and never
    // removed: a malformed embedded key, a missing uuid suffix, or a
    // dead pid followed by trailing junk after the uuid.
    let foreign_staging = cache_root.join(format!(".mybackup.staging-{}", dead_test_pid()));
    fs::create_dir_all(&foreign_staging).unwrap();
    native_sweep_age_dir(&foreign_staging);
    let foreign_staging_nouuid = cache_root.join(format!(
        ".{}.staging-{}",
        native_sweep_entry_name("nouuid"),
        dead_test_pid()
    ));
    fs::create_dir_all(&foreign_staging_nouuid).unwrap();
    native_sweep_age_dir(&foreign_staging_nouuid);
    let foreign_staging_extra = cache_root.join(format!(
        ".{}.staging-{}-{}-extra",
        native_sweep_entry_name("extra"),
        dead_test_pid(),
        "ffffffffffff4fff8fffffffffffffff"
    ));
    fs::create_dir_all(&foreign_staging_extra).unwrap();
    native_sweep_age_dir(&foreign_staging_extra);
    // pid 0 reads as dead on Unix, and process::id() never emits it (or
    // leading-zero renderings) — both stay foreign, never swept.
    let foreign_staging_pid0 = cache_root.join(format!(
        ".{}.staging-{}",
        native_sweep_entry_name("pidzero"),
        "0-dddddddddddd4dddaddddddddddddddd"
    ));
    fs::create_dir_all(&foreign_staging_pid0).unwrap();
    native_sweep_age_dir(&foreign_staging_pid0);
    let foreign_staging_lead0 = cache_root.join(format!(
        ".{}.staging-0{}-{}",
        native_sweep_entry_name("leadzero"),
        dead_test_pid(),
        "dddddddddddd4dddaddddddddddddddd"
    ));
    fs::create_dir_all(&foreign_staging_lead0).unwrap();
    native_sweep_age_dir(&foreign_staging_lead0);
    // Pids above `pid_t::MAX` are foreign even though they parse as u32:
    // `kill(pid as pid_t, 0)` would probe a process group (negative pid)
    // or ESRCH a value no process can own, misreading a foreign dir as
    // dead writer debris. Neither `pid_t::MAX + 1` nor `u32::MAX` is a
    // writer pid.
    let foreign_staging_pidmax = cache_root.join(format!(
        ".{}.staging-{}-{}",
        native_sweep_entry_name("pidmax"),
        i32::MAX as u32 + 1,
        "cccccccccccc4ccc8ccccccccccccccc"
    ));
    fs::create_dir_all(&foreign_staging_pidmax).unwrap();
    native_sweep_age_dir(&foreign_staging_pidmax);
    let foreign_staging_pidu32max = cache_root.join(format!(
        ".{}.staging-{}-{}",
        native_sweep_entry_name("pidu32max"),
        u32::MAX,
        "bbbbbbbbbbbb4bbb8bbbbbbbbbbbbbbb"
    ));
    fs::create_dir_all(&foreign_staging_pidu32max).unwrap();
    native_sweep_age_dir(&foreign_staging_pidu32max);
    let dead_probe = cache_root.join(format!(
        ".write-probe-{}-{}",
        dead_test_pid(),
        "ffffffffffff4fff8fffffffffffffff"
    ));
    fs::write(&dead_probe, b"p").unwrap();
    let live_probe = cache_root.join(format!(
        ".write-probe-{}-{}",
        std::process::id(),
        "aaaaaaaaaaaa4aaa8aaaaaaaaaaaaaaa"
    ));
    fs::write(&live_probe, b"p").unwrap();
    // A probe whose uuid segment is malformed is foreign even when the
    // pid reads as dead.
    let foreign_probe = cache_root.join(format!(".write-probe-{}-x", dead_test_pid()));
    fs::write(&foreign_probe, b"p").unwrap();
    native_sweep_age_file(&foreign_probe);
    let assets_tmp = cache_root.join(".mlx-qwen4-assets-tmp-12345678-90ab-4def-8012-456789abcdef");
    fs::create_dir_all(&assets_tmp).unwrap();
    native_sweep_age_dir(&assets_tmp);
    // A FRESH assets temp whose v4 uuid starts with an all-decimal
    // segment must survive: that segment is not a pid (the name embeds
    // none) and must not bypass the mtime grace.
    let live_assets_tmp =
        cache_root.join(".mlx-qwen4-assets-tmp-99999999-aaaa-4aaa-8aaa-aaaaaaaaaaaa");
    fs::create_dir_all(&live_assets_tmp).unwrap();
    // Malformed asset-prefixed names are foreign tooling: never deleted
    // and never counted, however old.
    let foreign_assets = cache_root.join(format!("{NATIVE_GGUF_ASSETS_PREFIX}garbage"));
    fs::create_dir_all(&foreign_assets).unwrap();
    native_sweep_age_dir(&foreign_assets);
    let foreign_assets_tmp = cache_root.join(".mlx-qwen4-assets-tmp-not-a-uuid");
    fs::create_dir_all(&foreign_assets_tmp).unwrap();
    native_sweep_age_dir(&foreign_assets_tmp);
    // A hyphenated 8-4-4-4-12 shape that `Uuid::new_v4` cannot emit
    // (version nibble 'c', variant '8' present but version wrong) is
    // foreign too.
    let foreign_assets_tmp_v3 =
        cache_root.join(".mlx-qwen4-assets-tmp-12345678-90ab-cdef-0123-456789abcdef");
    fs::create_dir_all(&foreign_assets_tmp_v3).unwrap();
    native_sweep_age_dir(&foreign_assets_tmp_v3);
    let assets_sidecar = cache_root.join(format!("{NATIVE_GGUF_ASSETS_PREFIX}{}", "c".repeat(64)));
    fs::create_dir_all(&assets_sidecar).unwrap();
    fs::write(assets_sidecar.join("complete"), b"1").unwrap();
    native_sweep_age_file(&assets_sidecar.join("complete"));
    // An `assets-live` fallback is a load output: a live pid keeps it
    // while its lease reference stands, while a dead pid's copy is
    // orphaned debris either way.
    let live_assets = cache_root.join(format!(
        ".mlx-qwen4-assets-live-{}-{}",
        "e".repeat(64),
        std::process::id()
    ));
    fs::create_dir_all(&live_assets).unwrap();
    fs::write(live_assets.join("complete"), b"1").unwrap();
    native_sweep_age_dir(&live_assets);
    native_gguf_lease_in_use(&cache_root, &live_assets, None);
    let dead_assets_live = cache_root.join(format!(
        ".mlx-qwen4-assets-live-{}-{}",
        "f".repeat(64),
        dead_test_pid()
    ));
    fs::create_dir_all(&dead_assets_live).unwrap();
    fs::write(dead_assets_live.join("complete"), b"1").unwrap();
    // A second-generation live dir (`-g{n}`) from a dead pid is swept
    // exactly like the base name; a live-pid generation stays.
    let dead_assets_live_gen = cache_root.join(format!(
        ".mlx-qwen4-assets-live-{}-{}-g3",
        "c".repeat(64),
        dead_test_pid()
    ));
    fs::create_dir_all(&dead_assets_live_gen).unwrap();
    fs::write(dead_assets_live_gen.join("complete"), b"1").unwrap();
    let live_assets_live_gen = cache_root.join(format!(
        ".mlx-qwen4-assets-live-{}-{}-g2",
        "e".repeat(64),
        std::process::id()
    ));
    fs::create_dir_all(&live_assets_live_gen).unwrap();
    fs::write(live_assets_live_gen.join("complete"), b"1").unwrap();
    native_sweep_age_dir(&live_assets_live_gen);
    native_gguf_lease_in_use(&cache_root, &live_assets_live_gen, None);
    // Malformed `assets-live` suffixes are foreign and kept either way.
    let foreign_assets_live = cache_root.join(".mlx-qwen4-assets-live-garbage-123");
    fs::create_dir_all(&foreign_assets_live).unwrap();
    native_sweep_age_dir(&foreign_assets_live);
    // `assets-live` pids beyond `pid_t::MAX` are foreign for the same
    // reason as the staging names above — without the bound the first
    // would read as a dead pid and be removed unconditionally.
    let foreign_assets_live_pidmax = cache_root.join(format!(
        ".mlx-qwen4-assets-live-{}-{}",
        "d".repeat(64),
        i32::MAX as u32 + 1
    ));
    fs::create_dir_all(&foreign_assets_live_pidmax).unwrap();
    fs::write(foreign_assets_live_pidmax.join("complete"), b"1").unwrap();
    let foreign_assets_live_pidu32max = cache_root.join(format!(
        ".mlx-qwen4-assets-live-{}-{}",
        "a".repeat(64),
        u32::MAX
    ));
    fs::create_dir_all(&foreign_assets_live_pidu32max).unwrap();
    fs::write(foreign_assets_live_pidu32max.join("complete"), b"1").unwrap();
    native_sweep_age_dir(&foreign_assets_live_pidu32max);
    // A write probe with an out-of-`pid_t` pid is foreign too.
    let foreign_probe_pidu32max = cache_root.join(format!(
        ".write-probe-{}-{}",
        u32::MAX,
        "9999999999994999899999999999999"
    ));
    fs::write(&foreign_probe_pidu32max, b"p").unwrap();
    native_sweep_age_file(&foreign_probe_pidu32max);
    // Unknown dot-directory: foreign tooling, never touched.
    let foreign = cache_root.join(".unrelated-tooling");
    fs::create_dir_all(&foreign).unwrap();
    native_sweep_age_dir(&foreign);
    // A markerless, aged plain directory whose name is NOT cache-key
    // shaped is foreign data (e.g. MLX_NATIVE_GGUF_CACHE_DIR pointed at
    // a shared dir): never deleted.
    let photos = cache_root.join("my-photos");
    fs::create_dir_all(&photos).unwrap();
    fs::write(photos.join("pic.jpg"), b"x").unwrap();
    native_sweep_age_dir(&photos);

    let prepared = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
        .await
        .unwrap();
    assert_eq!(prepared, live, "the current cache must remain a hit");

    for gone in [
        &orphan,
        &outdated,
        &unverifiable,
        &markerless,
        &live_staging_debris,
        &dead_assets_live,
        &dead_assets_live_gen,
    ] {
        assert!(!gone.exists(), "{} should have been swept", gone.display());
    }
    for kept in [
        &live,
        &fresh_orphan,
        &healthy,
        &held,
        &live_staging,
        &live_staging_complete,
        &foreign_staging,
        &foreign_staging_nouuid,
        &foreign_staging_extra,
        &foreign_staging_pid0,
        &foreign_staging_lead0,
        &foreign_staging_pidmax,
        &foreign_staging_pidu32max,
        &live_probe,
        &foreign_probe,
        &foreign_probe_pidu32max,
        &live_assets_tmp,
        &foreign_assets,
        &foreign_assets_tmp,
        &foreign_assets_tmp_v3,
        &assets_sidecar,
        &live_assets,
        &live_assets_live_gen,
        &foreign_assets_live,
        &foreign_assets_live_pidmax,
        &foreign_assets_live_pidu32max,
        &foreign,
        &photos,
    ] {
        assert!(kept.exists(), "{} should have been kept", kept.display());
    }
    assert!(!dead_staging.exists());
    assert!(!dead_probe.exists());
    assert!(!assets_tmp.exists());
    assert!(
        cache_root.join(format!(".{held_name}.lock")).is_file(),
        "the entry lock file itself is never deleted"
    );
    drop(held_lock);
}

// Hold the sweep/sidecar test lock across awaits to serialize try-lock checks.
#[allow(clippy::await_holding_lock)]
#[cfg(unix)]
#[tokio::test]
async fn native_gguf_sweep_cache_hit_stamps_marker_recency() {
    let _env_guard = sweep_env_lock().lock().unwrap();
    let root = NativeSweepTestDir::new("stamp");
    let input = root.source();
    let cache_root = root.path().join("cache");

    let prepared = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
        .await
        .unwrap();
    let marker = prepared.join(".complete");
    let old = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
    OpenOptions::new()
        .write(true)
        .open(&marker)
        .unwrap()
        .set_times(fs::FileTimes::new().set_modified(old))
        .unwrap();

    let hit = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
        .await
        .unwrap();
    assert_eq!(hit, prepared);
    let stamped = fs::metadata(&marker).unwrap().modified().unwrap();
    assert!(
        stamped > old + std::time::Duration::from_secs(60),
        "a verified hit must refresh the stale-sweep recency grace"
    );
    let contents = fs::read_to_string(&marker).unwrap();
    assert!(contents.contains("companion=none\n"), "{contents}");
}

/// A recency snapshot taken before the entry flock cannot prove the
/// entry is still dead: `native_gguf_locked_remove` must re-derive the
/// verdict after the lock is won, so a `.complete` re-stamp from a
/// concurrent cache hit keeps the entry.
#[cfg(unix)]
#[test]
fn native_gguf_locked_remove_rechecks_recency_under_the_lock() {
    let root = NativeSweepTestDir::new("recheck");
    let cache_root = root.path().join("cache");
    fs::create_dir_all(&cache_root).unwrap();
    let key = native_sweep_entry_name("restamped");
    let entry = cache_root.join(&key);
    fs::create_dir_all(&entry).unwrap();
    // An aged stale-looking dir whose marker is FRESH — the state the
    // sweep would race into when a hit re-stamps between the snapshot
    // and the flock. The post-lock recheck must keep it.
    fs::write(entry.join("model.safetensors"), b"x").unwrap();
    fs::write(entry.join(".complete"), b"stale-shape").unwrap();
    native_sweep_age_dir(&entry);
    assert_eq!(
        native_gguf_locked_remove(&cache_root, &entry, &key, "test", |dir| {
            native_gguf_mtime_older(
                native_gguf_object_recency(dir, ".complete"),
                std::time::SystemTime::now(),
            )
        }),
        0
    );
    assert!(
        entry.exists(),
        "a freshly re-stamped entry survives removal"
    );
    // The same entry with the marker aged out is deletable.
    native_sweep_age_file(&entry.join(".complete"));
    assert!(
        native_gguf_locked_remove(&cache_root, &entry, &key, "test", |dir| {
            native_gguf_mtime_older(
                native_gguf_object_recency(dir, ".complete"),
                std::time::SystemTime::now(),
            )
        }) > 0
    );
    assert!(!entry.exists());
}

/// A published sidecar handed to a loaded model stays in use for the
/// process lifetime because the model can reopen `tokenizer.json` lazily.
#[cfg(unix)]
#[test]
fn native_gguf_in_use_sidecar_survives_locked_remove() {
    let root = NativeSweepTestDir::new("inuse");
    let cache_root = root.path().join("cache");
    fs::create_dir_all(&cache_root).unwrap();
    let name_a = format!("{NATIVE_GGUF_ASSETS_PREFIX}{}", "a".repeat(64));
    let name_b = format!("{NATIVE_GGUF_ASSETS_PREFIX}{}", "b".repeat(64));
    let dir_a = cache_root.join(&name_a);
    let dir_b = cache_root.join(&name_b);
    for (dir, marker) in [(&dir_a, "complete"), (&dir_b, "complete")] {
        fs::create_dir_all(dir).unwrap();
        fs::write(dir.join("tokenizer.json"), vec![0_u8; 1024]).unwrap();
        let marker = dir.join(marker);
        fs::write(&marker, b"1").unwrap();
        native_sweep_age_file(&marker);
    }
    assert!(native_gguf_lease_in_use(&cache_root, &dir_a, Some(&name_a)));
    assert!(native_gguf_in_use(&dir_a));
    assert!(!native_gguf_in_use(&dir_b));
    // locked_remove skips the leased dir before even trying the flock —
    // and on this platform the held LOCK_SH would defeat the EX try too.
    let still_stale = |_: &Path| true;
    assert_eq!(
        native_gguf_locked_remove(&cache_root, &dir_a, &name_a, "test", still_stale),
        0,
        "a leased in-use sidecar is never deleted"
    );
    assert!(dir_a.exists());
    // The unleased twin is deletable through the same path.
    assert!(native_gguf_locked_remove(&cache_root, &dir_b, &name_b, "test", still_stale) > 0);
    assert!(!dir_b.exists());
    // Releasing the lease makes the sidecar deletable.
    native_gguf_unlease_in_use(&dir_a);
    assert!(!native_gguf_in_use(&dir_a));
    assert!(native_gguf_locked_remove(&cache_root, &dir_a, &name_a, "test", still_stale) > 0);
    assert!(!dir_a.exists());
}

#[test]
fn native_gguf_entry_names_require_the_cache_key_shape() {
    let digest_a = "a".repeat(64);
    let digest_b = "b".repeat(64);
    // Stems may contain hyphens; parse-from-the-right must still hold.
    for name in [
        format!("model-4096-1729-v7-{digest_a}-{digest_b}"),
        format!("a-b-c-1-1-v7-{digest_a}-{digest_b}"),
        // Older/newer format digits stay sweepable.
        format!("model-1-1-v3-{digest_a}-{digest_b}"),
        format!("model-1-1-v12-{digest_a}-{digest_b}"),
    ] {
        assert!(native_gguf_is_entry_name(&name), "{name}");
    }
    for name in [
        "my-photos".to_string(),
        String::new(),
        "-1-1-v7-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_string(),
        "model-1-1-v7-abc-def".to_string(),            // short digests
        "model-1-1-v7-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_string(), // uppercase hex
        format!("model-1-1-v-{digest_a}-{digest_b}"), // empty fmt digits
        "model-x-1-v7-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_string(), // non-digit len
        "model-1-x-v7-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_string(), // non-digit modified
        format!("model-1-1-7-{digest_a}-{digest_b}"),  // missing 'v'
        format!("model-1-1-v7-{digest_a}"),            // missing a digest
        // Stems the producer cannot emit: the strict tail still parses,
        // but `.`, unicode, or an overlong stem means foreign data.
        format!("report.txt-1-1-v7-{digest_a}-{digest_b}"),
        format!("mödel-1-1-v7-{digest_a}-{digest_b}"),
        format!("{}-1-1-v7-{digest_a}-{digest_b}", "m".repeat(33)),
    ] {
        assert!(!native_gguf_is_entry_name(&name), "{name}");
    }
}

/// Size accounting must never follow links: a symlink inside a cache
/// object counts only its own link bytes, and a symlinked directory is
/// never recursed — targets outside the cache root are not cache spend.
#[cfg(unix)]
#[test]
fn native_gguf_path_bytes_never_follows_symlinks() {
    let root = NativeSweepTestDir::new("links");
    let outside = root.path().join("outside");
    fs::create_dir_all(&outside).unwrap();
    fs::write(outside.join("big.bin"), vec![0_u8; 1 << 20]).unwrap();
    let dir = root.path().join("entry");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("model.safetensors"), vec![0_u8; 64]).unwrap();
    std::os::unix::fs::symlink(outside.join("big.bin"), dir.join("linked.bin")).unwrap();
    std::os::unix::fs::symlink(&outside, dir.join("linked-dir")).unwrap();
    let link_bytes: u64 = ["linked.bin", "linked-dir"]
        .iter()
        .map(|name| fs::symlink_metadata(dir.join(name)).unwrap().len())
        .sum();
    assert_eq!(native_gguf_path_bytes(&dir), 64 + link_bytes);
    assert!(
        native_gguf_path_bytes(&dir) < 1 << 16,
        "a linked 1 MiB target was counted as cache spend"
    );
}

/// A damaged leased output is not replaced. The fresh staged assets are
/// leased through the post-publish sweep and become reclaimable after the
/// staging reference and the original keyed lease are released.
#[allow(clippy::await_holding_lock)]
#[cfg(unix)]
#[tokio::test]
async fn native_gguf_leased_output_staging_fallback_follows_lease() {
    let _env_guard = sweep_env_lock().lock().unwrap();
    let root = NativeSweepTestDir::new("leased-staging");
    let input = root.source();
    let cache_root = root.path().join("cache");

    let output_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::Qwen35, &cache_root)
        .await
        .unwrap();
    let output = output_ckpt.asset_dir.clone();
    assert!(output_ckpt.leased);
    fs::remove_file(output.join("gguf-source.json")).unwrap();

    let fallback_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::Qwen35, &cache_root)
        .await
        .unwrap();
    let staged = fallback_ckpt.asset_dir.clone();
    assert_ne!(staged, output);
    let name = staged.file_name().unwrap().to_str().unwrap();
    assert!(
        name.starts_with('.') && name.contains(NATIVE_GGUF_STAGING_INFIX),
        "a leased output must fall back to staging, got {}",
        staged.display()
    );
    assert!(staged.join("gguf-source.json").is_file());
    assert!(staged.join(".complete").is_file());
    assert!(output.is_dir());
    assert!(
        !output.join("gguf-source.json").exists(),
        "the damaged but leased output was replaced"
    );

    sweep_native_gguf_cache(&cache_root, "no-such-key");
    assert!(
        staged.join(".complete").is_file(),
        "a leased staging fallback must survive the sweep"
    );
    native_gguf_unlease_in_use(&staged);
    assert!(!native_gguf_in_use_dir(&staged));
    native_gguf_unlease_in_use(&output);
    assert!(
        sweep_until_removed(&cache_root, "no-such-key", &[&staged]),
        "an unleased staging fallback must be reclaimable"
    );
}

/// A task cancelled after provisional leasing but before the post-publish
/// sweep must release that lease through `PreparedDirLease`'s Drop.
#[allow(clippy::await_holding_lock)]
#[cfg(unix)]
#[tokio::test]
async fn native_gguf_aborted_prepare_releases_provisional_lease() {
    let _env_guard = sweep_env_lock().lock().unwrap();
    let root = NativeSweepTestDir::new("abort-lease");
    let input = root.source();
    let cache_root = root.path().join("cache");

    let (at_pause, paused) = std::sync::mpsc::sync_channel::<()>(1);
    fs::create_dir_all(&cache_root).unwrap();
    *POST_LEASE_SWEEP_PAUSE
        .lock()
        .unwrap_or_else(|poison| poison.into_inner()) =
        Some((cache_root.canonicalize().unwrap(), at_pause));

    let prepare_input = input.clone();
    let prepare_root = cache_root.clone();
    let task = tokio::spawn(async move {
        prepare_qwen35_asset_dir_for_test(&prepare_input, &prepare_root).await
    });
    let reached = tokio::task::spawn_blocking(move || {
        paused.recv_timeout(std::time::Duration::from_secs(30))
    })
    .await
    .expect("pause waiter task failed");
    assert!(reached.is_ok(), "prepare must reach the post-lease pause");
    task.abort();
    let outcome = task.await;
    assert!(
        outcome
            .as_ref()
            .err()
            .is_some_and(|error| error.is_cancelled()),
        "the armed-lease abort must surface as a cancelled task: {outcome:?}"
    );

    let dir = fs::read_dir(&cache_root)
        .unwrap()
        .flatten()
        .map(|entry| entry.path())
        .find(|path| path.is_dir())
        .expect("the aborted prepare published or staged an asset dir");
    assert!(
        !native_gguf_in_use_dir(&dir),
        "an aborted prepare must not leave a registered lease"
    );
    assert!(
        native_gguf_in_use_delete_guard(&dir).is_some(),
        "the aborted prepare's delete guard must be winnable"
    );
}

/// Round-11 regression: a concurrent prepare's pre-mutex sweep can reach
/// a completed staging dir while its own prepare has not leased it yet
/// (macOS flock does not exclude same-process fds). The in-flight key
/// registry is the gap's protection: a key mid-conversion keeps its
/// completed-but-unleased staging output, and only disarming makes it
/// reclaimable.
#[allow(clippy::await_holding_lock)]
#[cfg(unix)]
#[tokio::test]
async fn native_gguf_sweep_keeps_staging_of_in_flight_key() {
    let _env_guard = sweep_env_lock().lock().unwrap();
    let root = NativeSweepTestDir::new("in-flight");
    let cache_root = root.path().join("cache");
    fs::create_dir_all(&cache_root).unwrap();

    let entry = native_sweep_entry_name("inflight");
    let staged = cache_root.join(format!(
        ".{entry}.staging-{}-{}",
        std::process::id(),
        "bbbbbbbbbbb24bbb8bbbbbbbbbbbbbbb"
    ));
    fs::create_dir_all(&staged).unwrap();
    fs::write(staged.join(".complete"), b"marker").unwrap();

    let in_flight = InFlightPrepare::arm(entry.to_string());
    sweep_native_gguf_cache(&cache_root, "no-such-key");
    assert!(
        staged.exists(),
        "an in-flight key's completed staging dir must survive a sweep"
    );
    in_flight.disarm();
    assert!(
        sweep_until_removed(&cache_root, "no-such-key", &[&staged]),
        "once disarmed, the unleased staging dir is reclaimable"
    );
}

/// Same gate for the qwen4_exp tokenizer fallback: a live-pid
/// `assets-live` dir whose last lease reference was released is swept;
/// one that is still leased survives however old it is.
#[allow(clippy::await_holding_lock)]
#[cfg(unix)]
#[tokio::test]
async fn native_gguf_sweep_drops_unleased_assets_live_dir() {
    let _env_guard = sweep_env_lock().lock().unwrap();
    let root = NativeSweepTestDir::new("live-unlease");
    let cache_root = root.path().join("cache");
    fs::create_dir_all(&cache_root).unwrap();

    let still_leased = cache_root.join(format!(
        ".mlx-qwen4-assets-live-{}-{}",
        "a".repeat(64),
        std::process::id()
    ));
    fs::create_dir_all(&still_leased).unwrap();
    fs::write(still_leased.join("complete"), b"1").unwrap();
    native_sweep_age_dir(&still_leased);
    native_gguf_lease_in_use(&cache_root, &still_leased, None);

    let released = cache_root.join(format!(
        ".mlx-qwen4-assets-live-{}-{}",
        "b".repeat(64),
        std::process::id()
    ));
    fs::create_dir_all(&released).unwrap();
    fs::write(released.join("complete"), b"1").unwrap();
    native_sweep_age_dir(&released);
    native_gguf_lease_in_use(&cache_root, &released, None);
    native_gguf_unlease_in_use(&released);

    assert!(
        sweep_until_removed(&cache_root, "no-such-key", &[&released]),
        "a live-pid live dir whose lease was released is reclaimable"
    );
    assert!(still_leased.exists(), "a leased live dir must survive");
    native_gguf_unlease_in_use(&still_leased);
}

/// `Path::display` truncates at a newline and lossy-mangles non-UTF-8
/// names, so a `source=` text field can point at a file that does not
/// exist — the sweep would then delete a healthy entry as "source GGUF
/// is gone". The `source_hex=` twin carries the raw bytes; a
/// present-but-malformed hex field is a corrupt marker, not license to
/// trust the lossy text.
#[cfg(unix)]
#[test]
fn native_gguf_marker_hex_paths_survive_newline_source_names() {
    let root = NativeSweepTestDir::new("hex");
    let dir = root.path().join("model");
    fs::create_dir_all(&dir).unwrap();
    // macOS/Linux permit a newline in a filename; the legacy `source=`
    // line then ends mid-path.
    let source = dir.join("multi\nline.gguf");
    fs::write(&source, b"gguf").unwrap();
    let cache_root = root.path().join("cache");
    let entry = cache_root.join(native_sweep_entry_name("hexed"));
    fs::create_dir_all(&entry).unwrap();
    let canonical = source.canonicalize().unwrap();
    let meta = fs::metadata(&canonical).unwrap();
    let identity = source_file_identity_digest(&canonical, &meta);
    let assets = qwen35_native_asset_digest(canonical.parent().unwrap()).unwrap();
    let source_hex = native_gguf_hex_encode(&native_gguf_os_bytes(&canonical));
    let marker = format!(
        "format={NATIVE_GGUF_ASSETS_FORMAT}\nsource={}\nsource_hex={source_hex}\nsource_identity_sha256={identity}\nsize={}\nmodified_ns=1\nassets_sha256={assets}\nlayout=tiled\ncompanion=none\ncompanion_hex=none\ncompanion_sha256=none\ndtype=bf16\n",
        canonical.display(),
        meta.len(),
    );
    fs::write(entry.join(".complete"), &marker).unwrap();

    let mut digests = NativeGgufSweepDigests::default();
    assert_eq!(
        native_gguf_entry_stale_reason(&entry, &mut digests),
        None,
        "the hex field must verify the newline-bearing source path"
    );

    // Drop the hex twins: the truncated text field alone cannot verify.
    let text_only = marker
        .lines()
        .filter(|line| !line.contains("_hex="))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    fs::write(entry.join(".complete"), &text_only).unwrap();
    let mut digests = NativeGgufSweepDigests::default();
    assert_eq!(
        native_gguf_entry_stale_reason(&entry, &mut digests),
        Some("source GGUF is gone"),
        "the lossy text field alone truncates at the newline"
    );

    let corrupt = marker.replace(&format!("source_hex={source_hex}"), "source_hex=zz-not-hex");
    assert_ne!(corrupt, marker);
    fs::write(entry.join(".complete"), corrupt).unwrap();
    let mut digests = NativeGgufSweepDigests::default();
    assert_eq!(
        native_gguf_entry_stale_reason(&entry, &mut digests),
        Some("corrupt source_hex record"),
        "malformed hex fails closed instead of trusting the text field"
    );
}

/// A `source=` line carries raw path bytes, and marker fields are read
/// first-match-wins: a source filename containing
/// `\nsource_identity_sha256=…` would inject an authoritative-looking
/// record ABOVE the real one and shadow it. The writer must omit the raw
/// `source=` line whenever the path bytes contain a newline — the only
/// byte that can forge a record — and order every authoritative field
/// first regardless. The hex twin still verifies the real source.
#[allow(clippy::await_holding_lock)]
#[cfg(unix)]
#[tokio::test]
async fn native_gguf_marker_omits_raw_lines_that_could_inject_records() {
    let _env_guard = sweep_env_lock().lock().unwrap();
    let root = NativeSweepTestDir::new("inject");
    let input = root.source();
    let cache_root = root.path().join("cache");

    // Both a malformed and a valid-looking injected record in one name:
    // `source_hex=zz` (not hex) and a full-width sha256 of zeros.
    let hostile = input.with_file_name(format!(
        "weights\nsource_hex=zz\nsource_identity_sha256={}\ncompanion_hex=00.gguf",
        "0".repeat(64)
    ));
    fs::rename(&input, &hostile).unwrap();

    let prepared = prepare_qwen35_asset_dir_for_test(&hostile, &cache_root)
        .await
        .unwrap();
    let marker = fs::read_to_string(prepared.join(".complete")).unwrap();
    assert!(
        !marker.lines().any(|line| line.starts_with("source=")),
        "a newline-bearing source path must not emit a raw record:\n{marker}"
    );
    assert!(
        !marker.lines().any(|line| line.starts_with("companion="))
            || marker.lines().any(|line| line == "companion=none"),
        "only the `none` sentinel may appear as a raw companion line:\n{marker}"
    );
    // The only `source_hex=` line is the authoritative one — no injected
    // record can sit anywhere in the marker.
    assert_eq!(
        marker
            .lines()
            .filter(|line| line.starts_with("source_hex="))
            .count(),
        1,
        "{marker}"
    );
    let mut digests = NativeGgufSweepDigests::default();
    assert_eq!(
        native_gguf_entry_stale_reason(&prepared, &mut digests),
        None,
        "the real source still verifies through its hex twin"
    );
}

/// A keyed lease whose `.lease` sentinel cannot be opened fails closed:
/// no registry entry, `false`, and the delete guard stays winnable —
/// a registry-only entry would silently claim cross-process protection
/// the model does not have.
#[cfg(unix)]
#[test]
fn native_gguf_keyed_lease_fails_closed_on_unopenable_sentinel() {
    let _env_guard = sweep_env_lock().lock().unwrap();
    let root = NativeSweepTestDir::new("sentinel-fail-closed");
    let cache_root = root.path().join("cache");
    fs::create_dir_all(&cache_root).unwrap();

    let entry_name = native_sweep_entry_name("blocked");
    let output = cache_root.join(&entry_name);
    fs::create_dir_all(&output).unwrap();
    // A directory at the sentinel path: opening it for write fails.
    fs::create_dir_all(cache_root.join(native_gguf_lease_name(&entry_name))).unwrap();

    assert!(!native_gguf_lease_in_use(
        &cache_root,
        &output,
        Some(&entry_name)
    ));
    assert!(
        native_gguf_in_use_delete_guard(&output).is_some(),
        "a failed keyed lease must not leave a registry entry behind"
    );
}

/// Leases are refcounted: a racing second lease survives the first
/// caller's release, so a failed recheck can never unpin a dir another
/// load still owns.
#[cfg(unix)]
#[test]
fn native_gguf_unlease_releases_one_reference_at_a_time() {
    let _env_guard = sweep_env_lock().lock().unwrap();
    let root = NativeSweepTestDir::new("lease-refcount");
    let cache_root = root.path().join("cache");
    fs::create_dir_all(&cache_root).unwrap();

    let entry_name = native_sweep_entry_name("refcounted");
    let output = cache_root.join(&entry_name);
    fs::create_dir_all(&output).unwrap();

    assert!(native_gguf_lease_in_use(
        &cache_root,
        &output,
        Some(&entry_name)
    ));
    assert!(native_gguf_lease_in_use(
        &cache_root,
        &output,
        Some(&entry_name)
    ));

    native_gguf_unlease_in_use(&output);
    assert!(
        native_gguf_in_use_delete_guard(&output).is_none(),
        "one released reference must keep the surviving lease"
    );

    native_gguf_unlease_in_use(&output);
    assert!(
        native_gguf_in_use_delete_guard(&output).is_some(),
        "the last released reference drops the lease"
    );
}

// ── MXFP8 (ggml type 43, llama.cpp PR #30817) ──────────────────────────

unsafe extern "C" {
    fn dequantize_row_mxfp8(x: *const u8, y: *mut f32, k: i64);
    fn ggml_ref_e4m3_to_fp32(x: u8) -> f32;
}

fn mxfp8_c(blocks: &[u8]) -> Vec<f32> {
    let mut y = vec![0f32; blocks.len() / 33 * 32];
    // SAFETY: `blocks` holds whole 33-byte block_mxfp8 structs (alignment 1)
    // and `y` has 32 floats per block.
    unsafe { dequantize_row_mxfp8(blocks.as_ptr(), y.as_mut_ptr(), y.len() as i64) };
    y
}

fn deepseek_v41_fixture(name: &str) -> PathBuf {
    mlx_core_tests::fixture("deepseek-v41").join(name)
}

/// Every E4M3 code under scales e in {0, 1, 120, 127, 134, 254, 255}:
/// Rust == the vendored C reference and the oracle vectors (gguf-py)
/// bit for bit, except NaN, where only NaN-ness is compared. e = 0xFF decodes the whole block to NaN.
#[test]
fn mxfp8_codes_match_c_reference_and_oracle_vectors() {
    let ops: serde_json::Value =
        serde_json::from_slice(&fs::read(deepseek_v41_fixture("ops.json")).unwrap()).unwrap();
    let blocks = ops["mxfp8_blocks"].as_array().unwrap();
    let mut seen: HashMap<u8, HashSet<u8>> = HashMap::new();
    let (mut values, mut nans) = (0usize, 0usize);
    for b in blocks {
        let e = b["e"].as_u64().unwrap() as u8;
        let codes: Vec<u8> = b["codes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c.as_u64().unwrap() as u8)
            .collect();
        let want: Vec<u32> = b["f32_bits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|h| u32::from_str_radix(h.as_str().unwrap(), 16).unwrap())
            .collect();
        assert_eq!((codes.len(), want.len()), (32, 32));
        let mut raw = vec![e];
        raw.extend_from_slice(&codes);
        let mut rust = vec![0f32; 32];
        decode_mxfp8_rows(&raw, &mut rust).unwrap();
        let c = mxfp8_c(&raw);
        for j in 0..32 {
            // NaN sign / payload follows operand order (-NaN * NaN), not a value
            assert!(
                rust[j].to_bits() == c[j].to_bits() || (rust[j].is_nan() && c[j].is_nan()),
                "e {e} code {:#04x}: Rust {:#010x} vs C {:#010x}",
                codes[j],
                rust[j].to_bits(),
                c[j].to_bits()
            );
            let w = f32::from_bits(want[j]);
            if w.is_nan() {
                assert!(rust[j].is_nan(), "e {e} code {:#04x}: want NaN", codes[j]);
                nans += 1;
            } else {
                assert_eq!(rust[j].to_bits(), want[j], "e {e} code {:#04x}", codes[j]);
            }
            if e == 0xFF {
                assert!(rust[j].is_nan(), "scale 0xFF must decode to NaN");
            }
            values += 1;
        }
        seen.entry(e).or_default().extend(codes);
    }
    for e in [0u8, 1, 127, 254, 255] {
        assert_eq!(
            seen.get(&e).map(HashSet::len),
            Some(256),
            "scale {e}: all 256 codes"
        );
    }
    for x in 0..=255u8 {
        let (r, c) = (e4m3_to_f32(x), unsafe { ggml_ref_e4m3_to_fp32(x) });
        assert_eq!(r.to_bits(), c.to_bits(), "e4m3 {x:#04x}");
    }
    assert_eq!(e8m0_to_f32(0).to_bits(), 0x0040_0000);
    assert_eq!(e8m0_to_f32(127), 1.0);
    assert_eq!(e8m0_to_f32(254).to_bits(), 0x7F00_0000);
    println!("mxfp8: {values} values ({nans} NaN) over scales {:?}", {
        let mut k: Vec<_> = seen.keys().copied().collect();
        k.sort_unstable();
        k
    });
}

#[test]
fn mxfp8_type_geometry_and_refusals() {
    let t = GgufTensorType::from_u32(43).unwrap();
    assert_eq!(t, GgufTensorType::MXFP8);
    assert_eq!((t.type_size(), t.block_size(), t.name()), (33, 32, "MXFP8"));
    assert!(t.is_quantized());
    assert!(t.is_mlx_mxfp8_quantized());
    assert!(!t.is_mlx_affine_quantized() && !t.is_mlx_mxfp4_quantized());
    assert!(t.k_quant_format().is_none());
    let profile = SourceQuantProfile::for_gguf_type(t).expect("MXFP8 source quant profile");
    assert_eq!(
        (profile.bits, profile.group_size, profile.mode),
        (8, 32, "mxfp8")
    );
    assert!(symmetric_zero_point(t).is_none());
    assert!(GgufTensorType::recognized_list().contains("MXFP8(43)"));
    // the real engram table: [256, 768,022,850] -> 202,758,032,400 bytes
    let info = GgufTensorInfo {
        name: "per_layer_token_embd.weight".into(),
        n_dims: 2,
        dims: vec![256, 768_022_850],
        tensor_type: t,
        offset: 0,
    };
    assert!(is_gather_only_mxfp8(&info));
    let non_engram = GgufTensorInfo {
        name: "blk.20.ffn_down_exps.weight".into(),
        n_dims: 3,
        dims: vec![64, 64, 4],
        tensor_type: t,
        offset: 0,
    };
    assert!(!is_gather_only_mxfp8(&non_engram));
    assert_eq!(info.data_size().unwrap(), 202_758_032_400);
    let mut out = vec![0f32; 32];
    assert!(
        decode_mxfp8_rows(&[0u8; 32], &mut out).is_err(),
        "partial block"
    );
    assert!(
        decode_mxfp8_rows(&[0u8; 66], &mut out).is_err(),
        "wrong output length"
    );
}

struct NoRead;
impl Read for NoRead {
    fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
        panic!("a gather-only MXFP8 tensor must be refused before any read")
    }
}
impl Seek for NoRead {
    fn seek(&mut self, _: SeekFrom) -> std::io::Result<u64> {
        panic!("a gather-only MXFP8 tensor must be refused before any seek")
    }
}

/// The tiny fixture's engram table: a whole-tensor load is refused before
/// any byte is read, and its rows decode identically in Rust and C.
#[test]
fn mxfp8_tiny_engram_table_gather_only_and_rows_match_c() {
    let path = deepseek_v41_fixture("tiny-q8_0.gguf");
    let gguf = parse_gguf(&path).unwrap();
    let t = gguf
        .tensors
        .iter()
        .find(|t| t.name == "per_layer_token_embd.weight")
        .unwrap();
    assert_eq!(t.tensor_type, GgufTensorType::MXFP8);
    let Err(err) = load_gguf_tensor(&mut NoRead, &gguf, t, GgufLoadOptions::default()) else {
        panic!("a whole MXFP8 load must be refused");
    };
    assert!(err.reason.contains("gather-only"), "{}", err.reason);
    let bytes = fs::read(&path).unwrap();
    let start = (gguf.data_offset + t.offset) as usize;
    let raw = &bytes[start..start + t.data_size().unwrap() as usize];
    let mut rust = vec![0f32; raw.len() / 33 * 32];
    decode_mxfp8_rows(raw, &mut rust).unwrap();
    let c = mxfp8_c(raw);
    assert_eq!(rust.len() as u64, t.num_elements().unwrap());
    assert!(rust.iter().zip(&c).all(|(a, b)| a.to_bits() == b.to_bits()));
    assert!(rust.iter().all(|x| x.is_finite()));
    println!(
        "tiny engram table: {} rows x {} decoded, Rust == C",
        t.dims[1], t.dims[0]
    );
}

/// Real file, shard 1 KV only (F_NOCACHE): the GGUF-embedded `joyai-llm`
/// tokenizer encodes 50 EN/ZH/JA/code/emoji/digit/special strings to the
/// same ids as HF 1017 `tokenizer.json` (`DSV41_HF_TOKENIZER`) and as the
/// python `tokenizers` run that wrote `DSV41_TOK_CASES`; its pre-tokenizer
/// is HF's verbatim.
#[test]
#[ignore = "real DeepSeek-V4.1 shard 1 KV; DSV41_DIR, DSV41_HF_TOKENIZER, DSV41_TOK_CASES"]
fn joyai_tokenizer_matches_hf() {
    let dir = PathBuf::from(std::env::var("DSV41_DIR").unwrap());
    let path = dir.join("DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00001-of-00009.gguf");
    let file = mlx_core::moe_stream::io::open_nocache(&path).unwrap();
    let g = parse_gguf_reader(std::io::BufReader::new(file)).unwrap();
    assert_eq!(
        g.metadata
            .get("tokenizer.ggml.pre")
            .and_then(GgufMetaValue::as_str),
        Some("joyai-llm")
    );
    let ours = embedded_gpt2_tokenizer_json(&g.metadata).unwrap().unwrap();
    let hf_path = std::env::var("DSV41_HF_TOKENIZER").unwrap();
    let hf_json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&hf_path).unwrap()).unwrap();
    assert_eq!(
        ours["pre_tokenizer"], hf_json["pre_tokenizer"],
        "pre_tokenizer"
    );
    let ours = tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&ours).unwrap()).unwrap();
    let hf = tokenizers::Tokenizer::from_file(&hf_path).unwrap();
    let (Some(GgufMetaValue::ArrayString(tokens)), Some(GgufMetaValue::ArrayI32(types))) = (
        g.metadata.get("tokenizer.ggml.tokens"),
        g.metadata.get("tokenizer.ggml.token_type"),
    ) else {
        panic!("tokenizer arrays");
    };
    let mut specials = 0;
    for (id, (t, ty)) in tokens.iter().zip(types).enumerate() {
        if matches!(*ty, 3 | 4) {
            assert_eq!(ours.token_to_id(t), Some(id as u32), "special {t:?}");
            assert_eq!(hf.token_to_id(t), Some(id as u32), "HF special {t:?}");
            specials += 1;
        }
    }
    assert_eq!(ours.get_vocab_size(true), hf.get_vocab_size(true));
    // USER_DEFINED rows decode like HF's (not skipped): the reasoning
    // split finds `</think>` in a skip-special decode.
    for (id, ty) in types.iter().enumerate() {
        if *ty == 4 {
            let ids = [id as u32];
            assert_eq!(
                ours.decode(&ids, true).unwrap(),
                hf.decode(&ids, true).unwrap(),
                "decode {:?}",
                tokens[id]
            );
        }
    }
    let think_end = ours.token_to_id("</think>").unwrap();
    let text = [
        ours.encode("reasoning", false).unwrap().get_ids(),
        &[think_end],
        ours.encode("answer", false).unwrap().get_ids(),
    ]
    .concat();
    assert_eq!(ours.decode(&text, true).unwrap(), "reasoning</think>answer");
    let cases: serde_json::Value =
        serde_json::from_slice(&std::fs::read(std::env::var("DSV41_TOK_CASES").unwrap()).unwrap())
            .unwrap();
    let cases = cases["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 50);
    let mut n = 0;
    for c in cases {
        let text = c["text"].as_str().unwrap();
        let want: Vec<u32> = c["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let a = ours.encode(text, false).unwrap().get_ids().to_vec();
        let b = hf.encode(text, false).unwrap().get_ids().to_vec();
        assert_eq!(b, want, "HF (rust) vs python on {text:?}");
        assert_eq!(a, want, "GGUF-embedded vs HF on {text:?}");
        n += a.len();
    }
    println!("joyai tokenizer: {specials} special ids, 50 strings, {n} ids bitwise == HF 1017");
}

fn tiny_gpt2_metadata(pre: &str) -> HashMap<String, GgufMetaValue> {
    let strings =
        |v: &[&str]| GgufMetaValue::ArrayString(v.iter().map(|s| s.to_string()).collect());
    HashMap::from([
        (
            "tokenizer.ggml.model".to_string(),
            GgufMetaValue::String("gpt2".to_string()),
        ),
        (
            "tokenizer.ggml.pre".to_string(),
            GgufMetaValue::String(pre.to_string()),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            strings(&["a", "b", "ab"]),
        ),
        (
            "tokenizer.ggml.token_type".to_string(),
            GgufMetaValue::ArrayI32(vec![1, 1, 1]),
        ),
        ("tokenizer.ggml.merges".to_string(), strings(&["a b"])),
    ])
}

/// `hy_v4` gets the joyai-llm pre-tokenizer (the same HF JSON); every other
/// field of the synthesized tokenizer equals the joyai-llm one, and an
/// unknown name still gets the GPT-2 default.
#[test]
fn hy_v4_pre_tokenizer_is_joyai() {
    let joyai: serde_json::Value = serde_json::from_str(JOYAI_LLM_PRE_TOKENIZER).unwrap();
    let hy = embedded_gpt2_tokenizer_json(&tiny_gpt2_metadata("hy_v4"))
        .unwrap()
        .unwrap();
    assert_eq!(hy["pre_tokenizer"], joyai);
    let ds = embedded_gpt2_tokenizer_json(&tiny_gpt2_metadata("joyai-llm"))
        .unwrap()
        .unwrap();
    assert_eq!(hy, ds);
    let other = embedded_gpt2_tokenizer_json(&tiny_gpt2_metadata("qwen2"))
        .unwrap()
        .unwrap();
    assert_ne!(other["pre_tokenizer"], joyai);
}

/// Real file, shard 1 KV only (F_NOCACHE): the GGUF-embedded `hy_v4`
/// tokenizer encodes the 50 EN/ZH/JA/code/emoji/digit/special strings of
/// `tests/fixtures/hy-v4-flash/tokenizer-cases.json` to the ids HF
/// `tokenizer.json` gives (python `tokenizers` wrote them). The GGUF's
/// marker rows end in `:6124c78e` where HF's end in `:opensource`, so HF
/// reads every text and token with that suffix swapped.
#[test]
#[ignore = "real Hy4-flash shard 1 KV; HY4_DIR, HY4_HF_TOKENIZER"]
fn hy4_tokenizer_matches_hf() {
    let dir = PathBuf::from(std::env::var("HY4_DIR").unwrap());
    let path = dir.join("Hy4-flash-Q4_K_M-00001-of-00002.gguf");
    let file = mlx_core::moe_stream::io::open_nocache(&path).unwrap();
    let g = parse_gguf_reader(std::io::BufReader::new(file)).unwrap();
    assert_eq!(
        g.metadata
            .get("tokenizer.ggml.pre")
            .and_then(GgufMetaValue::as_str),
        Some("hy_v4")
    );
    let ours = embedded_gpt2_tokenizer_json(&g.metadata).unwrap().unwrap();
    let hf_path = std::env::var("HY4_HF_TOKENIZER").unwrap();
    let hf_json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&hf_path).unwrap()).unwrap();
    assert_eq!(
        ours["pre_tokenizer"], hf_json["pre_tokenizer"],
        "pre_tokenizer"
    );
    let ours = tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&ours).unwrap()).unwrap();
    let hf = tokenizers::Tokenizer::from_file(&hf_path).unwrap();
    let cases: serde_json::Value = serde_json::from_slice(
        &std::fs::read(mlx_core_tests::fixture("hy-v4-flash/tokenizer-cases.json")).unwrap(),
    )
    .unwrap();
    let gguf_suffix = cases["gguf_suffix"].as_str().unwrap();
    let hf_suffix = cases["hf_suffix"].as_str().unwrap();
    let to_hf = |text: &str| text.replace(gguf_suffix, hf_suffix);
    let (Some(GgufMetaValue::ArrayString(tokens)), Some(GgufMetaValue::ArrayI32(types))) = (
        g.metadata.get("tokenizer.ggml.tokens"),
        g.metadata.get("tokenizer.ggml.token_type"),
    ) else {
        panic!("tokenizer arrays");
    };
    let mut specials = 0;
    for (id, (t, ty)) in tokens.iter().zip(types).enumerate() {
        if matches!(*ty, 3 | 4) {
            assert_eq!(ours.token_to_id(t), Some(id as u32), "special {t:?}");
            assert_eq!(
                hf.token_to_id(&to_hf(t)),
                Some(id as u32),
                "HF special {t:?}"
            );
            specials += 1;
        }
    }
    assert_eq!(ours.get_vocab_size(true), hf.get_vocab_size(true));
    for (id, ty) in types.iter().enumerate() {
        if *ty == 4 {
            let ids = [id as u32];
            assert_eq!(
                to_hf(&ours.decode(&ids, true).unwrap()),
                hf.decode(&ids, true).unwrap(),
                "decode {:?}",
                tokens[id]
            );
        }
    }
    let cases = cases["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 50);
    let mut n = 0;
    for c in cases {
        let text = c["text"].as_str().unwrap();
        let want: Vec<u32> = c["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let a = ours.encode(text, false).unwrap().get_ids().to_vec();
        let b = hf.encode(to_hf(text), false).unwrap().get_ids().to_vec();
        assert_eq!(b, want, "HF (rust) vs python on {text:?}");
        assert_eq!(a, want, "GGUF-embedded vs HF on {text:?}");
        n += a.len();
    }
    println!("hy4 tokenizer: {specials} special ids, 50 strings, {n} ids bitwise == HF");
}

/// Real file, shard 1 KV only (F_NOCACHE): the Qwen3.8-Flash-Next
/// (`qwen35` profile) tokenizer keeps every USER_DEFINED row in a
/// skip-special decode (as HF's tokenizer.json does when
/// `QWEN38_HF_TOKENIZER` names one), drops the CONTROL rows, and renders
/// the GGUF's own template with tools to the same ids as the all-special
/// build. HF is compared on USER_DEFINED rows only: llama.cpp's converter
/// types every `<|...|>` row CONTROL, also those HF keeps (`<|fim_*|>`).
#[test]
#[ignore = "real Qwen3.8-Flash-Next shard 1 KV; QWEN4_GGUF_SHARD1, optional QWEN38_HF_TOKENIZER"]
fn qwen4_gguf_tokenizer_keeps_user_defined_tags() {
    let path = PathBuf::from(std::env::var("QWEN4_GGUF_SHARD1").unwrap());
    let file = mlx_core::moe_stream::io::open_nocache(&path).unwrap();
    let g = parse_gguf_reader(std::io::BufReader::new(file)).unwrap();
    assert_eq!(
        g.metadata
            .get("tokenizer.ggml.pre")
            .and_then(GgufMetaValue::as_str),
        Some("qwen35")
    );
    let json = embedded_gpt2_tokenizer_json(&g.metadata).unwrap().unwrap();
    let ours = tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&json).unwrap()).unwrap();
    let (Some(GgufMetaValue::ArrayString(tokens)), Some(GgufMetaValue::ArrayI32(types))) = (
        g.metadata.get("tokenizer.ggml.tokens"),
        g.metadata.get("tokenizer.ggml.token_type"),
    ) else {
        panic!("tokenizer arrays");
    };
    for (tag, id) in [
        ("<tool_call>", 248058),
        ("</tool_call>", 248059),
        ("<think>", 248068),
        ("</think>", 248069),
    ] {
        assert_eq!(ours.token_to_id(tag), Some(id), "{tag}");
        assert_eq!(ours.encode(tag, false).unwrap().get_ids(), &[id], "{tag}");
        assert_eq!(ours.decode(&[id], true).unwrap(), tag);
    }
    assert_eq!(ours.decode(&[248046], true).unwrap(), "");
    let hf = std::env::var("QWEN38_HF_TOKENIZER")
        .ok()
        .map(|p| tokenizers::Tokenizer::from_file(p).unwrap());
    let (mut user_defined, mut control) = (0, 0);
    for (id, ty) in types.iter().enumerate() {
        let ids = [id as u32];
        match *ty {
            4 => {
                assert_eq!(ours.decode(&ids, true).unwrap(), tokens[id]);
                if let Some(hf) = &hf {
                    assert_eq!(
                        hf.decode(&ids, true).unwrap(),
                        tokens[id],
                        "HF decode {:?}",
                        tokens[id]
                    );
                }
                user_defined += 1;
            }
            3 => {
                assert_eq!(ours.decode(&ids, true).unwrap(), "", "{}", tokens[id]);
                control += 1;
            }
            _ => {}
        }
    }
    let Some(GgufMetaValue::String(template)) = g.metadata.get("tokenizer.chat_template") else {
        panic!("chat template");
    };
    let messages: Vec<mlx_core::tokenizer::ChatMessage> = serde_json::from_value(serde_json::json!([
        {"role": "system", "content": "Small helper desk."},
        {"role": "user", "content": "Search the web for the release date of the Foobar 9 phone."},
        {"role": "assistant", "content": "", "reasoning_content": "Search first.",
         "tool_calls": [{"id": "c1", "name": "web_search", "arguments": "{\"query\":\"Foobar 9 release date\"}"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "No results."}
    ]))
    .unwrap();
    let tools: Vec<mlx_core::tokenizer::ToolDefinition> = serde_json::from_value(serde_json::json!([
        {"type": "function", "function": {"name": "web_search", "description": "Search the web.",
         "parameters": {"type": "object", "properties": "{\"query\":{\"type\":\"string\"}}", "required": ["query"]}}}
    ]))
    .unwrap();
    let render = |tokenizer: tokenizers::Tokenizer| {
        mlx_core::tokenizer::Qwen3Tokenizer::from_tokenizer(tokenizer, Some(template.clone()))
            .unwrap()
            .apply_chat_template_sync(&messages, Some(true), Some(&tools), Some(true), false)
            .unwrap()
    };
    let ids = render(ours);
    assert_eq!(ids, render(all_added_special(&json)));
    assert!(ids.contains(&248058) && ids.contains(&248069));
    println!(
        "qwen4 GGUF tokenizer: {user_defined} USER_DEFINED rows kept, {control} CONTROL rows dropped, \
         rendered tool prompt {} ids identical under both flag rules, HF compared: {}",
        ids.len(),
        hf.is_some()
    );
}

#[test]
fn check_gguf_headers_reads_header_only_copies() {
    use mlx_core::utils::gguf_test_fixtures::{GgufParts, split_import_fixture, write_split_gguf};
    let work = std::env::temp_dir().join(format!("gguf-headers-{}", uuid::Uuid::new_v4()));
    let full = write_import_fixture("qwen35-dense-untied", &work.join("full")).main;
    let mut case = 0;
    let mut check = |files: &[PathBuf]| -> Result<()> {
        case += 1;
        let dir = work.join(format!("target-{case}"));
        fs::create_dir_all(&dir).unwrap();
        for file in files {
            let header = parse_gguf(file).unwrap();
            let bytes = fs::read(file).unwrap();
            fs::write(
                dir.join(file.file_name().unwrap()),
                &bytes[..header.data_offset as usize],
            )
            .unwrap();
        }
        check_gguf_headers(dir.to_string_lossy().into_owned())
    };
    let err = |r: Result<()>| match r {
        Ok(()) => panic!("expected a refusal"),
        Err(e) => e.reason,
    };

    check(std::slice::from_ref(&full)).unwrap();
    let parts = split_import_fixture(&full, &work.join("split"), "m", 3);
    check(&parts).unwrap();
    let text = err(check(&[parts[0].clone(), parts[2].clone()]));
    assert!(text.contains("not the parts of one split GGUF"), "{text}");
    let text = err(check(&parts[..1]));
    assert!(text.contains("part 1 of a split GGUF of 3 parts"), "{text}");

    let mut bias = GgufParts::read(&full);
    bias.add_tensor("blk.1.attn_q.bias", &[512], GgufTensorType::F32);
    let biased = work.join("bias.gguf");
    bias.write(&biased);
    let text = err(check(std::slice::from_ref(&biased)));
    assert!(text.contains("attn_q.bias (unused) in 1 layer"), "{text}");

    let text = err(check(&[full.clone(), biased.clone()]));
    assert!(text.contains("holds more than one GGUF"), "{text}");

    let llama = work.join("llama.gguf");
    let tensor = vec![0u8; 32];
    let second = vec![0u8; 64];
    let llama_tensors: [(&str, &[u64], GgufTensorType, &[u8]); 2] = [
        ("a.weight", &[8], GgufTensorType::F32, &tensor),
        ("b.weight", &[16], GgufTensorType::F32, &second),
    ];
    fs::write(
        &llama,
        build_minimal_gguf(
            &[(
                "general.architecture",
                GgufMetaValue::String("llama".into()),
            )],
            &llama_tensors,
        ),
    )
    .unwrap();
    check(std::slice::from_ref(&llama)).unwrap();

    // Alignment 64 over offsets the writer aligned to 32: b.weight sits at 32.
    let misaligned = work.join("misaligned.gguf");
    fs::write(
        &misaligned,
        build_minimal_gguf(
            &[
                (
                    "general.architecture",
                    GgufMetaValue::String("qwen35".into()),
                ),
                ("general.alignment", GgufMetaValue::Uint32(64)),
            ],
            &llama_tensors,
        ),
    )
    .unwrap();
    let dir = work.join("misaligned");
    fs::create_dir_all(&dir).unwrap();
    fs::rename(&misaligned, dir.join("misaligned.gguf")).unwrap();
    let text = err(check_gguf_headers(dir.to_string_lossy().into_owned()));
    assert!(
        text.contains("tensor data is misaligned: b.weight"),
        "{text}"
    );

    let gemma = write_split_gguf(
        &work.join("gemma"),
        "g",
        &[(
            "general.architecture",
            GgufMetaValue::String("gemma4".into()),
        )],
        &[("a.weight", &[4]), ("b.weight", &[4])],
        true,
    );
    let text = err(check(&gemma));
    assert!(text.contains("part 1 of a split GGUF of 2 parts"), "{text}");
    fs::remove_dir_all(&work).ok();
}

#[test]
fn parse_gguf_refuses_what_splash_refuses() {
    let tensor = vec![0u8; 32];
    let parse = |metadata: &[(&str, GgufMetaValue)], dims: &[u64], ty: GgufTensorType| {
        let bytes = build_minimal_gguf(metadata, &[("t.weight", dims, ty, &tensor)]);
        match parse_gguf_reader(std::io::Cursor::new(bytes)) {
            Ok(_) => String::new(),
            Err(e) => e.reason,
        }
    };
    assert_eq!(parse(&[], &[8], GgufTensorType::F32), "");
    assert!(parse(&[], &[0, 8], GgufTensorType::F32).contains("zero tensor dimension"));
    assert!(parse(&[], &[1, 1, 1, 1, 8], GgufTensorType::F32).contains("invalid tensor rank"));
    assert!(parse(&[], &[16], GgufTensorType::Q8_0).contains("not block aligned"));
    for alignment in [0, 48, 131072] {
        let text = parse(
            &[("general.alignment", GgufMetaValue::Uint32(alignment))],
            &[8],
            GgufTensorType::F32,
        );
        assert!(
            text.contains("invalid GGUF alignment"),
            "{alignment}: {text}"
        );
    }
    let twice = parse(
        &[
            ("general.name", GgufMetaValue::String("a".into())),
            ("general.name", GgufMetaValue::String("b".into())),
        ],
        &[8],
        GgufTensorType::F32,
    );
    assert!(
        twice.contains("duplicate GGUF metadata key: general.name"),
        "{twice}"
    );
    let doubled = build_minimal_gguf(
        &[],
        &[
            ("t.weight", &[8], GgufTensorType::F32, &tensor),
            ("t.weight", &[8], GgufTensorType::F32, &tensor),
        ],
    );
    let text = parse_gguf_reader(std::io::Cursor::new(doubled))
        .unwrap_err()
        .reason;
    assert!(text.contains("duplicate GGUF tensor: t.weight"), "{text}");

    let mut many = build_minimal_gguf(&[], &[]);
    many[8..16].copy_from_slice(&16385u64.to_le_bytes());
    let text = parse_gguf_reader(std::io::Cursor::new(many))
        .unwrap_err()
        .reason;
    assert!(text.contains("implausible GGUF header counts"), "{text}");

    // A part of no tensors that ends at its header has its data there.
    let bare = build_minimal_gguf(&[], &[])[..24].to_vec();
    let end = bare.len() as u64;
    let header = parse_gguf_reader(std::io::Cursor::new(bare)).unwrap();
    assert_eq!(header.data_offset, end);
}

#[test]
fn parse_gguf_reads_bool_arrays() {
    let pattern = vec![false, true, true, false, true];
    let bytes = build_minimal_gguf(
        &[
            (
                "test.sliding_window_pattern",
                GgufMetaValue::ArrayBool(pattern.clone()),
            ),
            ("test.empty_bools", GgufMetaValue::ArrayBool(Vec::new())),
            ("test.flag", GgufMetaValue::Bool(true)),
            ("test.ints", GgufMetaValue::ArrayU32(vec![1, 0])),
        ],
        &[],
    );
    let parsed = parse_gguf_reader(std::io::Cursor::new(bytes)).unwrap();
    assert_eq!(
        parsed
            .metadata
            .get("test.sliding_window_pattern")
            .and_then(GgufMetaValue::as_bool_array),
        Some(pattern.as_slice())
    );
    assert_eq!(
        parsed
            .metadata
            .get("test.empty_bools")
            .and_then(GgufMetaValue::as_bool_array),
        Some(&[][..])
    );
    assert_eq!(
        parsed
            .metadata
            .get("test.flag")
            .and_then(GgufMetaValue::as_bool_array),
        None
    );
    assert_eq!(
        parsed
            .metadata
            .get("test.ints")
            .and_then(GgufMetaValue::as_bool_array),
        None
    );

    // Verify non-0/1 payload bytes in a GGUF T_BOOL (7) array decode as `byte != 0`.
    let mut raw = Vec::new();
    raw.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    raw.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
    raw.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
    raw.extend_from_slice(&1u64.to_le_bytes()); // metadata_kv_count
    let key = b"test.raw_bools";
    raw.extend_from_slice(&(key.len() as u64).to_le_bytes());
    raw.extend_from_slice(key);
    raw.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
    raw.extend_from_slice(&(GgufValueType::Bool as u32).to_le_bytes());
    raw.extend_from_slice(&4u64.to_le_bytes());
    raw.extend_from_slice(&[0u8, 1u8, 2u8, 0xffu8]);
    let raw_parsed = parse_gguf_reader(std::io::Cursor::new(raw)).unwrap();
    assert_eq!(
        raw_parsed
            .metadata
            .get("test.raw_bools")
            .and_then(GgufMetaValue::as_bool_array),
        Some(&[false, true, true, true][..])
    );
}

/// The sweep checks every part a split entry's marker lists: a healthy
/// aged split entry stays, and one whose later part is gone is stale.
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn sweep_reads_every_part_of_a_split_entry() {
    use mlx_core::utils::gguf_test_fixtures::split_import_fixture;
    let _env_guard = sweep_env_lock().lock().unwrap();
    let work = std::env::temp_dir().join(format!("gguf-split-sweep-{}", uuid::Uuid::new_v4()));
    let one = write_import_fixture("qwen35-dense-untied", &work.join("one"));
    let parts = split_import_fixture(&one.main, &work.join("split"), "m", 3);
    let ckpt = prepare_gguf_assets_in(&parts[0], NativeGgufFamily::Qwen35, &work.join("cache"))
        .await
        .unwrap_or_else(|e| panic!("{}", e.reason));
    let marker = fs::read_to_string(ckpt.asset_dir.join(".complete")).unwrap();
    assert_eq!(
        marker
            .lines()
            .filter(|l| l.starts_with("part_hex="))
            .count(),
        2,
        "{marker}"
    );
    assert_eq!(
        native_gguf_entry_stale_reason(&ckpt.asset_dir, &mut NativeGgufSweepDigests::default()),
        None,
        "a healthy split entry"
    );
    fs::remove_file(&parts[2]).unwrap();
    assert_eq!(
        native_gguf_entry_stale_reason(&ckpt.asset_dir, &mut NativeGgufSweepDigests::default()),
        Some("source GGUF is gone"),
    );
    native_gguf_unlease_in_use(&ckpt.asset_dir);
    fs::remove_dir_all(&work).ok();
}

#[test]
fn nvfp4_type_geometry_repack_and_profile() {
    let t = GgufTensorType::from_u32(40).expect("GGML type 40 is NVFP4");
    assert_eq!(t, GgufTensorType::NVFP4);
    assert_eq!((t.type_size(), t.block_size(), t.name()), (36, 64, "NVFP4"));
    assert!(t.is_quantized());
    assert!(t.is_mlx_nvfp4_quantized());
    assert!(!t.is_mlx_affine_quantized() && !t.is_mlx_mxfp4_quantized());
    assert!(t.k_quant_format().is_none());
    assert!(symmetric_zero_point(t).is_none());
    assert!(GgufTensorType::recognized_list().contains("NVFP4(40)"));

    let mut block = [0u8; 36];
    block[0..4].copy_from_slice(&[0x38, 0x40, 0x30, 0x48]);
    let mut expected_codes = [0u32; 64];
    for s in 0..4 {
        for j in 0..8 {
            let lo = ((s * 16 + j) * 3 + 1) % 16;
            let hi = ((s * 16 + j + 8) * 3 + 1) % 16;
            expected_codes[s * 16 + j] = lo as u32;
            expected_codes[s * 16 + j + 8] = hi as u32;
            block[4 + s * 8 + j] = (lo as u8) | ((hi as u8) << 4);
        }
    }
    let mut words = [0u32; 8];
    let mut scales = [0u8; 4];
    nvfp4_repack_block(&block, &mut words, &mut scales);
    assert_eq!(scales, [0x38, 0x40, 0x30, 0x48]);
    assert_eq!(unpack_lsb_codes(&words, 4, 64), expected_codes.to_vec());

    // Verify load_quantized_tensor produces weight [1, 8] uint32 + scales [1, 4] uint8, no biases.
    let info = GgufTensorInfo {
        name: "test.weight".to_string(),
        n_dims: 2,
        dims: vec![64, 1],
        tensor_type: GgufTensorType::NVFP4,
        offset: 0,
    };
    let gguf = GgufFile {
        version: 3,
        tensor_count: 1,
        metadata: HashMap::new(),
        tensors: vec![info.clone()],
        alignment: 32,
        data_offset: 0,
    };
    let loaded = load_quantized_tensor(&mut std::io::Cursor::new(&block), &gguf, &info)
        .expect("load NVFP4 block");
    let map: HashMap<String, MxArray> = loaded.into_iter().collect();
    assert_eq!(map.len(), 2);
    assert!(!map.contains_key("test.biases"));
    assert_eq!(map["test.weight"].shape().unwrap().to_vec(), vec![1, 8]);
    assert_eq!(
        map["test.weight"].to_uint32().unwrap().to_vec(),
        words.to_vec()
    );
    assert_eq!(map["test.scales"].shape().unwrap().to_vec(), vec![1, 4]);
    assert_eq!(map["test.scales"].dtype().unwrap(), DType::Uint8);
    assert_eq!(map["test.scales"].to_uint8().unwrap(), scales.to_vec());

    let gguf_q = source_quant_fixture(&[("blk.0.ffn_down_exps.weight", GgufTensorType::NVFP4)]);
    let quant = preserved_source_quantization(&gguf_q, false, &std::collections::BTreeSet::new())
        .unwrap()
        .expect("NVFP4 quantization block");
    assert_eq!(quant["bits"], serde_json::json!(4));
    assert_eq!(quant["group_size"], serde_json::json!(16));
    assert_eq!(quant["mode"], serde_json::json!("nvfp4"));
}

#[test]
fn inkling2_dual_schema_config_predicates_and_tensor_mapping() {
    // 1. Unsloth schema (`inkling2`, block_count=48, num_loops=3, core [6, 18), array head counts)
    let mut unsloth = HashMap::new();
    unsloth.insert(
        "general.architecture".into(),
        GgufMetaValue::String("inkling2".into()),
    );
    unsloth.insert("inkling2.block_count".into(), GgufMetaValue::Uint32(48));
    unsloth.insert(
        "inkling2.embedding_length".into(),
        GgufMetaValue::Uint32(2304),
    );
    unsloth.insert(
        "inkling2.attention.head_count".into(),
        GgufMetaValue::ArrayI32(vec![24; 48]),
    );
    unsloth.insert(
        "inkling2.attention.head_count_kv".into(),
        GgufMetaValue::ArrayI32(vec![8; 48]),
    );
    unsloth.insert(
        "inkling2.attention.key_length".into(),
        GgufMetaValue::Uint32(128),
    );
    unsloth.insert(
        "inkling2.attention.value_length".into(),
        GgufMetaValue::Uint32(128),
    );
    unsloth.insert("inkling2.num_loops".into(), GgufMetaValue::Uint32(3));
    unsloth.insert("inkling2.loop.core_start".into(), GgufMetaValue::Uint32(6));
    unsloth.insert("inkling2.loop.core_end".into(), GgufMetaValue::Uint32(18));
    unsloth.insert("inkling2.loop.gate_rank".into(), GgufMetaValue::Uint32(64));
    unsloth.insert("inkling2.vocab_size".into(), GgufMetaValue::Uint32(201024));
    unsloth.insert(
        "inkling2.vocab_size_unpadded".into(),
        GgufMetaValue::Uint32(200058),
    );
    let mut pat48 = vec![true; 48];
    for g in [5, 11, 17, 23, 29, 35, 41, 47] {
        pat48[g] = false;
    }
    unsloth.insert(
        "inkling2.attention.sliding_window_pattern".into(),
        GgufMetaValue::ArrayBool(pat48.clone()),
    );

    // 2. Mainline schema (`inkling2_loop`, block_count=24, loop.start=6, loop.end=18, loop.count=3)
    let mut mainline = HashMap::new();
    mainline.insert(
        "general.architecture".into(),
        GgufMetaValue::String("inkling2_loop".into()),
    );
    mainline.insert(
        "inkling2_loop.block_count".into(),
        GgufMetaValue::Uint32(24),
    );
    mainline.insert(
        "inkling2_loop.embedding_length".into(),
        GgufMetaValue::Uint32(2304),
    );
    mainline.insert(
        "inkling2_loop.attention.head_count".into(),
        GgufMetaValue::Uint32(24),
    );
    mainline.insert(
        "inkling2_loop.attention.head_count_kv".into(),
        GgufMetaValue::Uint32(8),
    );
    mainline.insert(
        "inkling2_loop.attention.key_length".into(),
        GgufMetaValue::Uint32(128),
    );
    mainline.insert(
        "inkling2_loop.attention.value_length".into(),
        GgufMetaValue::Uint32(128),
    );
    mainline.insert("inkling2_loop.loop.start".into(), GgufMetaValue::Uint32(6));
    mainline.insert("inkling2_loop.loop.end".into(), GgufMetaValue::Uint32(18));
    mainline.insert("inkling2_loop.loop.count".into(), GgufMetaValue::Uint32(3));
    mainline.insert(
        "inkling2_loop.loop.gate_rank".into(),
        GgufMetaValue::Uint32(64),
    );
    mainline.insert(
        "inkling2_loop.loop.varying".into(),
        GgufMetaValue::Bool(false),
    );
    mainline.insert(
        "inkling2_loop.vocab_size".into(),
        GgufMetaValue::Uint32(201024),
    );
    mainline.insert(
        "inkling2_loop.vocab_size_unpadded".into(),
        GgufMetaValue::Uint32(200058),
    );
    let mut pat24 = vec![true; 24];
    for g in [5, 11, 17, 23] {
        pat24[g] = false;
    }
    mainline.insert(
        "inkling2_loop.attention.sliding_window_pattern".into(),
        GgufMetaValue::ArrayBool(pat24),
    );

    assert!(is_inkling2_main_gguf(&unsloth));
    assert!(is_inkling2_main_gguf(&mainline));

    let cfg_u = extract_config(&unsloth).unwrap();
    let cfg_m = extract_config(&mainline).unwrap();
    for field in [
        "model_type",
        "num_hidden_layers",
        "num_physical_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "vocab_size",
        "unpadded_vocab_size",
        "loop_config",
        "sliding_window_pattern",
        "local_layer_ids",
    ] {
        assert_eq!(
            cfg_u[field], cfg_m[field],
            "field '{field}' differs between schemas"
        );
    }
    assert_eq!(cfg_u["num_hidden_layers"], serde_json::json!(48));
    assert_eq!(cfg_u["num_physical_layers"], serde_json::json!(24));
    assert_eq!(cfg_u["head_dim"], serde_json::json!(128));
    assert_eq!(cfg_u["num_attention_heads"], serde_json::json!(24));
    assert_eq!(cfg_u["num_key_value_heads"], serde_json::json!(8));
    assert_eq!(cfg_u["loop_config"]["core_start"], serde_json::json!(6));
    assert_eq!(cfg_u["loop_config"]["core_end"], serde_json::json!(18));
    assert_eq!(cfg_u["loop_config"]["num_passes"], serde_json::json!(3));
    assert_eq!(cfg_u["loop_config"]["gate_rank"], serde_json::json!(64));

    // Controller tensor names unify across Unsloth and mainline.
    for (u_name, m_name, want) in [
        (
            "blk.6.loop_attn_down.weight",
            "blk.6.loop_q_ctrl_down.weight",
            "model.layers.6.loop_ctrl.q.down_proj.weight",
        ),
        (
            "blk.6.loop_k_gain.weight",
            "blk.6.loop_k_ctrl_gain.weight",
            "model.layers.6.loop_ctrl.k.gain_proj.weight",
        ),
        (
            "blk.6.loop_v_forget.weight",
            "blk.6.loop_v_ctrl_forget.weight",
            "model.layers.6.loop_ctrl.v.forget_proj.weight",
        ),
        (
            "blk.6.loop_mlp_forget.weight",
            "blk.6.loop_ffn_ctrl_forget.weight",
            "model.layers.6.loop_ctrl.mlp.forget_proj.weight",
        ),
    ] {
        assert_eq!(
            gguf_name_to_hf_for_metadata(u_name, &unsloth).as_deref(),
            Some(want)
        );
        assert_eq!(
            gguf_name_to_hf_for_metadata(m_name, &mainline).as_deref(),
            Some(want)
        );
    }
    assert_eq!(
        gguf_name_to_hf_for_metadata("blk.6.loop_msg_query.weight", &mainline).as_deref(),
        Some("model.layers.6.loop_msg_query.weight")
    );
    assert_eq!(
        gguf_name_to_hf_for_metadata("loop_res_query.weight", &unsloth).as_deref(),
        Some("model.loop_res_query.weight")
    );
    assert_eq!(
        gguf_name_to_hf_for_metadata("loop_kv_res_query.weight", &unsloth).as_deref(),
        Some("model.loop_kv_res_query.weight")
    );

    // DSpark predicate does NOT collide with Muse-Glimmer DFlash predicate.
    let mut dspark = HashMap::new();
    dspark.insert(
        "general.architecture".into(),
        GgufMetaValue::String("dflash".into()),
    );
    dspark.insert(
        "dflash.dspark.markov_rank".into(),
        GgufMetaValue::Uint32(256),
    );
    dspark.insert(
        "tokenizer.ggml.pre".into(),
        GgufMetaValue::String("inkling2".into()),
    );
    assert!(is_inkling2_dspark_gguf(&dspark));
    assert!(!is_muse_glimmer_dflash_gguf(&dspark));
}

#[test]
fn inkling2_real_gguf_header_plan_and_tokenizer() {
    let dir = PathBuf::from(
        std::env::var("HOME")
            .map(|h| format!("{h}/.mlx-node/models/inkling-2-mini-gguf"))
            .unwrap_or_default(),
    );
    let main_path = dir.join("Inkling-2-Mini-UD-Q4_K_XL.gguf");
    if !main_path.is_file() {
        eprintln!(
            "skipping real Inkling-2-Mini GGUF test ({} not found)",
            main_path.display()
        );
        return;
    }

    // Directory resolution must pick the main GGUF and ignore dspark + mmproj.
    let resolved = resolve_inkling2_gguf_source(&dir)
        .expect("resolve inkling2 dir")
        .expect("main GGUF found");
    assert_eq!(
        resolved.file_name().unwrap(),
        "Inkling-2-Mini-UD-Q4_K_XL.gguf"
    );

    // Preflight resolves main + optional mmproj-BF16.gguf companion.
    let (parts, companion) =
        native_gguf_preflight(&resolved, NativeGgufFamily::Inkling2).expect("preflight inkling2");
    assert_eq!(parts.len(), 1);
    let mmproj_path = companion.expect("mmproj-BF16.gguf companion discovered");
    assert_eq!(mmproj_path.file_name().unwrap(), "mmproj-BF16.gguf");

    // Parse main header and verify NVFP4 tensors + zero remap collisions.
    let gguf = parse_gguf(&main_path).expect("parse real Inkling-2-Mini GGUF header");
    assert!(is_inkling2_main_gguf(&gguf.metadata));
    assert_eq!(gguf.tensors.len(), 734);
    let nvfp4_count = gguf
        .tensors
        .iter()
        .filter(|t| t.tensor_type == GgufTensorType::NVFP4)
        .count();
    assert_eq!(
        nvfp4_count, 40,
        "layers 0..20 have 20*2=40 NVFP4 expert stacks"
    );

    let mut mapped = std::collections::BTreeSet::new();
    for t in &gguf.tensors {
        let hf = gguf_name_to_hf_for_metadata(&t.name, &gguf.metadata)
            .unwrap_or_else(|| panic!("unmapped tensor {}", t.name));
        assert!(
            mapped.insert(hf.clone()),
            "collision on {hf} from {}",
            t.name
        );
    }

    // Import plan + imported_dtypes preserve F32 on `.scale` and Uint8 on NVFP4 `.scales`.
    let mmproj = parse_gguf(&mmproj_path).expect("parse mmproj-BF16.gguf");
    assert!(is_inkling2_mmproj_gguf(&mmproj.metadata));
    let (opts, main_plan, companion_plan) =
        mlx_core::engine::checkpoint_source::native_import_plans(
            NativeGgufFamily::Inkling2,
            (&main_path, &gguf),
            Some((&mmproj_path, &mmproj)),
        )
        .expect("plan Inkling2 import");
    assert!(companion_plan.is_some());
    let cfg = main_plan.config.as_ref().expect("synthesized config");
    assert_eq!(cfg["num_hidden_layers"], serde_json::json!(48));
    assert_eq!(cfg["num_physical_layers"], serde_json::json!(24));
    assert_eq!(cfg["head_dim"], serde_json::json!(128));
    assert_eq!(cfg["num_attention_heads"], serde_json::json!(24));
    assert_eq!(cfg["num_key_value_heads"], serde_json::json!(8));
    assert_eq!(
        cfg["quantization"]["language_model.model.layers.0.mlp.experts.gate_up_proj"]["mode"],
        serde_json::json!("nvfp4")
    );
    assert_eq!(
        cfg["quantization"]["language_model.model.layers.0.mlp.experts.gate_up_proj"]["group_size"],
        serde_json::json!(16)
    );
    let (_, _, _, per_layer) =
        mlx_core::models::quant_dispatch::parse_quant_settings(Some(&cfg["quantization"]), 4, 64)
            .expect("published Inkling2 quantization block must parse");
    assert_eq!(
        per_layer["layers.0.mlp.experts.gate_up_proj"].mode,
        mlx_core::models::quant_dispatch::PerLayerMode::Nvfp4
    );
    assert_eq!(
        per_layer["layers.0.mlp.experts.gate_up_proj"].group_size,
        16
    );
    assert_eq!(
        per_layer["layers.20.mlp.experts.gate_up_proj"].mode,
        mlx_core::models::quant_dispatch::PerLayerMode::Affine
    );
    assert_eq!(per_layer["layers.20.mlp.experts.gate_up_proj"].bits, 8);

    let dtypes: HashMap<String, DType> =
        mlx_core::utils::gguf_import::imported_dtypes(&gguf, &main_plan, &opts)
            .into_iter()
            .collect();
    assert_eq!(
        dtypes.get("model.layers.0.mlp.experts.gate_up_proj.scales"),
        Some(&DType::Uint8)
    );
    assert_eq!(
        dtypes.get("model.layers.0.mlp.experts.gate_up_proj.scale"),
        Some(&DType::Float32),
        "singular .scale outer scale must stay Float32, not downcast to BF16"
    );
    assert_eq!(
        dtypes.get("model.layers.0.mlp.experts.down_proj.scale"),
        Some(&DType::Float32)
    );

    // Verify mmproj and dspark headers also remap cleanly with zero collisions.
    let mut mm_mapped = std::collections::BTreeSet::new();
    for t in &mmproj.tensors {
        let hf = gguf_name_to_hf_for_metadata(&t.name, &mmproj.metadata).unwrap();
        assert!(mm_mapped.insert(hf.clone()), "mmproj collision on {hf}");
    }
    let dspark_path = dir.join("dspark-Inkling-2-Mini-Q8_0.gguf");
    if dspark_path.is_file() {
        let dspark = parse_gguf(&dspark_path).expect("parse dspark GGUF");
        assert!(is_inkling2_dspark_gguf(&dspark.metadata));
        assert!(!is_muse_glimmer_dflash_gguf(&dspark.metadata));
        let mut ds_mapped = std::collections::BTreeSet::new();
        for t in &dspark.tensors {
            let hf = gguf_name_to_hf_for_metadata(&t.name, &dspark.metadata).unwrap();
            assert!(ds_mapped.insert(hf.clone()), "dspark collision on {hf}");
        }
    }

    // Embedded GPT-4o / o200k tokenizer compiles and encodes special tokens & digits.
    let tok_json = embedded_gpt2_tokenizer_json(&gguf.metadata)
        .expect("build embedded tokenizer JSON")
        .expect("inkling2 GGUF embeds gpt2 tokenizer");
    let tok = tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&tok_json).unwrap())
        .expect("compile GPT4O pre-tokenizer");
    assert!(tok.token_to_id("<|message_user|>").is_some());
    assert!(tok.token_to_id("<|content_thinking|>").is_some());
    let enc = tok.encode("Hello world 123456!", false).expect("encode");
    assert!(!enc.get_ids().is_empty());
    assert_eq!(
        tok.decode(enc.get_ids(), true).unwrap(),
        "Hello world 123456!"
    );
}

#[test]
fn inkling2_split_gguf_preflight_and_directory_resolution() {
    use mlx_core::utils::gguf_test_fixtures::build_minimal_gguf;

    let dir = std::env::temp_dir().join(format!("mlx-inkling2-split-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    struct DirGuard(PathBuf);
    impl Drop for DirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _guard = DirGuard(dir.clone());
    let part1 = dir.join("Inkling-2-Mini-00001-of-00002.gguf");
    let part2 = dir.join("Inkling-2-Mini-00002-of-00002.gguf");

    let p1_bytes = build_minimal_gguf(
        &[
            (
                "general.architecture",
                GgufMetaValue::String("inkling2".into()),
            ),
            ("split.no", GgufMetaValue::Uint16(0)),
            ("split.count", GgufMetaValue::Uint16(2)),
            ("split.tensors.count", GgufMetaValue::Int32(2)),
        ],
        &[(
            "token_embd.weight",
            &[4, 2],
            GgufTensorType::F32,
            &[0u8; 32],
        )],
    );
    let p2_bytes = build_minimal_gguf(
        &[
            ("split.no", GgufMetaValue::Uint16(1)),
            ("split.count", GgufMetaValue::Uint16(2)),
        ],
        &[("output_norm.weight", &[4], GgufTensorType::F32, &[0u8; 16])],
    );
    fs::write(&part1, p1_bytes).unwrap();
    fs::write(&part2, p2_bytes).unwrap();

    // Directory resolution finds part 1 cleanly.
    let resolved = resolve_inkling2_gguf_source(&dir)
        .expect("resolve split inkling2 dir")
        .expect("part 1 resolved");
    assert_eq!(
        resolved.file_name().unwrap(),
        "Inkling-2-Mini-00001-of-00002.gguf"
    );

    // Preflight resolves both shards and merges headers cleanly.
    let (parts, companion) = native_gguf_preflight(&part1, NativeGgufFamily::Inkling2)
        .expect("preflight split inkling2");
    assert_eq!(parts.len(), 2);
    assert!(companion.is_none());

    let main = mlx_core::engine::checkpoint_source::open_gguf_main(&parts)
        .expect("open merged split inkling2 main");
    assert_eq!(main.header.tensors.len(), 2);

    // Missing sibling shard fails preflight cleanly.
    fs::remove_file(&part2).unwrap();
    assert!(
        native_gguf_preflight(&part1, NativeGgufFamily::Inkling2).is_err(),
        "incomplete split set must fail preflight"
    );
}

#[test]
fn inkling2_global_quant_group_remapping_and_loop_ctrl_t64_exclusion() {
    // All 7 global Inkling2 tensors must rename `.weight`, `.scales`, `.biases`, `.scale`.
    let global_pairs = [
        ("token_embd", "model.embed_tokens"),
        ("token_embd_norm", "model.embed_norm"),
        ("output", "lm_head"),
        ("output_norm", "model.norm"),
        ("output_res_query", "model.output_res_query"),
        ("loop_res_query", "model.loop_res_query"),
        ("loop_kv_res_query", "model.loop_kv_res_query"),
    ];
    for (src_base, dst_base) in global_pairs {
        for sfx in [".weight", ".scales", ".biases", ".scale"] {
            let got = inkling2_name_to_hf(&format!("{src_base}{sfx}")).unwrap();
            assert_eq!(got, format!("{dst_base}{sfx}"));
        }
    }

    // Loop controller `down_proj` MUST be excluded from Tiled64 disk candidacy,
    // while ordinary `mlp.down_proj` remains eligible.
    for stream in ["q", "k", "v", "mlp"] {
        assert!(
            !kquant_tiled_disk_candidate(
                &format!("model.layers.6.loop_ctrl.{stream}.down_proj"),
                false
            ),
            "loop_ctrl.{stream}.down_proj must be excluded from Tiled64"
        );
    }
    assert!(kquant_tiled_disk_candidate(
        "model.layers.6.mlp.down_proj",
        false
    ));

    // Cross-check `plan_tiled_kquant` agrees on an Inkling2 GGUF header with a 64x4608 K-quant
    // `loop_q_ctrl_down.weight` vs `attn_output.weight`.
    let mut metadata = HashMap::new();
    metadata.insert(
        "general.architecture".to_string(),
        GgufMetaValue::String("inkling2_loop".to_string()),
    );
    let gguf = GgufFile {
        version: 3,
        tensor_count: 2,
        metadata,
        tensors: vec![
            GgufTensorInfo {
                name: "blk.6.loop_q_ctrl_down.weight".to_string(),
                n_dims: 2,
                dims: vec![4608, 64],
                tensor_type: GgufTensorType::Q4K,
                offset: 0,
            },
            GgufTensorInfo {
                name: "blk.6.attn_output.weight".to_string(),
                n_dims: 2,
                dims: vec![256, 64],
                tensor_type: GgufTensorType::Q4K,
                offset: 0,
            },
        ],
        data_offset: 0,
        alignment: 32,
    };
    let profiles = source_quantization_profiles(&gguf, true).unwrap();
    let (tiled_names, tiled_prefixes) =
        mlx_core::utils::gguf_plan::plan_tiled_kquant(&gguf, &profiles, false).unwrap();
    assert!(!tiled_names.contains("blk.6.loop_q_ctrl_down.weight"));
    assert!(!tiled_prefixes.contains("language_model.model.layers.6.loop_ctrl.q.down_proj"));
    assert!(tiled_names.contains("blk.6.attn_output.weight"));
    assert!(tiled_prefixes.contains("language_model.model.layers.6.self_attn.o_proj"));
}

#[tokio::test]
async fn inkling2_unsupported_q4_0_mmproj_drops_companion_before_cache_identity() {
    use mlx_core::utils::gguf_test_fixtures::build_minimal_gguf;

    let dir = std::env::temp_dir().join(format!(
        "mlx-inkling2-q40-mmproj-test-{}-{}",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    let src = dir.join("src");
    let cache = dir.join("cache");
    fs::create_dir_all(&src).expect("create temp src dir");
    struct DirGuard(PathBuf);
    impl Drop for DirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _guard = DirGuard(dir.clone());

    let main_path = src.join("Inkling-2-Mini.gguf");
    let main_bytes = build_minimal_gguf(
        &[
            (
                "general.architecture",
                GgufMetaValue::String("inkling2".into()),
            ),
            ("inkling2.embedding_length", GgufMetaValue::Uint32(64)),
            ("inkling2.block_count", GgufMetaValue::Uint32(1)),
            ("inkling2.attention.head_count", GgufMetaValue::Uint32(2)),
            ("inkling2.attention.head_count_kv", GgufMetaValue::Uint32(2)),
            ("inkling2.attention.key_length", GgufMetaValue::Uint32(32)),
            ("inkling2.feed_forward_length", GgufMetaValue::Uint32(64)),
        ],
        &[(
            "token_embd.weight",
            &[64, 4],
            GgufTensorType::F32,
            &[0u8; 64 * 4 * 4],
        )],
    );
    fs::write(&main_path, &main_bytes).expect("write main gguf");

    // Unsupported Q4_0 Inkling2 vision projector beside the text GGUF.
    let bad_mmproj = src.join("mmproj-Q4_0.gguf");
    let mmproj_bytes = build_minimal_gguf(
        &[
            ("general.architecture", GgufMetaValue::String("clip".into())),
            (
                "clip.vision.projector_type",
                GgufMetaValue::String("inkling2v".into()),
            ),
        ],
        &[(
            "v.blk.0.attn_q.weight",
            &[64, 4],
            GgufTensorType::Q4_0,
            &[0u8; (64 * 4 / 32) * 18],
        )],
    );
    fs::write(&bad_mmproj, &mmproj_bytes).expect("write unsupported Q4_0 mmproj");

    // Startup must succeed in text-only mode and clear the companion before cache identity.
    let ckpt_with_bad = prepare_gguf_assets_in(&main_path, NativeGgufFamily::Inkling2, &cache)
        .await
        .expect("unsupported Q4_0 companion must not abort Inkling2 text startup");
    assert!(ckpt_with_bad.companion.is_none());
    assert!(ckpt_with_bad.plans.1.is_none());
    let source_json: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(ckpt_with_bad.asset_dir.join("gguf-source.json"))
            .expect("read gguf-source.json"),
    )
    .expect("parse gguf-source.json");
    assert!(
        source_json["companion"].is_null(),
        "dropped companion must be recorded as null in gguf-source.json"
    );
    let dir_with_bad = ckpt_with_bad.asset_dir.clone();
    native_gguf_unlease_in_use(&ckpt_with_bad.asset_dir);

    // Removing the unsupported companion must hash to the exact same text-only cache key.
    fs::remove_file(&bad_mmproj).expect("remove unsupported mmproj");
    let ckpt_text_only = prepare_gguf_assets_in(&main_path, NativeGgufFamily::Inkling2, &cache)
        .await
        .expect("text-only Inkling2 prepare");
    assert_eq!(
        ckpt_text_only.asset_dir, dir_with_bad,
        "dropped companion must not pollute companion_digest / cache key"
    );
    native_gguf_unlease_in_use(&ckpt_text_only.asset_dir);
}

#[test]
fn qwen3_moe_leading_dense_block_count_validation_rejects_invalid_and_bounds_allocation() {
    let base_meta = |block_count: Option<GgufMetaValue>, leading_dense: Option<GgufMetaValue>| {
        let mut m = HashMap::new();
        m.insert(
            "general.architecture".to_string(),
            GgufMetaValue::String("qwen3moe".to_string()),
        );
        if let Some(bc) = block_count {
            m.insert("qwen3moe.block_count".to_string(), bc);
        }
        if let Some(ld) = leading_dense {
            m.insert("qwen3moe.leading_dense_block_count".to_string(), ld);
        }
        m
    };

    // 1. Negative signed integers must return Err cleanly (no wrap to u64::MAX / OOM).
    for neg in [
        GgufMetaValue::Int8(-1),
        GgufMetaValue::Int16(-1),
        GgufMetaValue::Int32(-1),
        GgufMetaValue::Int64(-5),
    ] {
        let meta = base_meta(Some(GgufMetaValue::Uint32(4)), Some(neg));
        let err = extract_config(&meta).expect_err("negative leading_dense must fail");
        assert!(
            err.reason.contains("leading_dense_block_count")
                && err.reason.contains("non-negative integer"),
            "unexpected error: {}",
            err.reason
        );
    }

    // 2. Non-integer types must return Err cleanly.
    for bad_type in [
        GgufMetaValue::String("2".to_string()),
        GgufMetaValue::Float32(2.0),
        GgufMetaValue::Bool(true),
    ] {
        let meta = base_meta(Some(GgufMetaValue::Uint32(4)), Some(bad_type));
        let err = extract_config(&meta).expect_err("non-integer leading_dense must fail");
        assert!(
            err.reason.contains("leading_dense_block_count"),
            "unexpected error: {}",
            err.reason
        );
    }

    // 3. Huge unsigned counts (both with small block_count and with huge block_count)
    //    must return Err cleanly without allocating.
    for (bc, ld) in [
        (GgufMetaValue::Uint32(4), GgufMetaValue::Uint32(u32::MAX)),
        (
            GgufMetaValue::Uint32(4),
            GgufMetaValue::Uint64(1_000_000_000),
        ),
        (
            GgufMetaValue::Uint64(1_000_000_000),
            GgufMetaValue::Uint64(1_000_000_000),
        ),
    ] {
        let meta = base_meta(Some(bc), Some(ld));
        assert!(
            extract_config(&meta).is_err(),
            "huge block / leading_dense count must fail cleanly"
        );
    }

    // 4. leading_dense_block_count > block_count must fail.
    let exceeds = base_meta(
        Some(GgufMetaValue::Uint32(4)),
        Some(GgufMetaValue::Uint32(5)),
    );
    let err = extract_config(&exceeds).expect_err("5 > 4 must fail");
    assert!(
        err.reason.contains("leading_dense_block_count") && err.reason.contains("exceeds"),
        "unexpected error: {}",
        err.reason
    );

    // 5. Missing, zero, or negative block_count must fail.
    for bad_bc in [
        None,
        Some(GgufMetaValue::Uint32(0)),
        Some(GgufMetaValue::Int32(-1)),
    ] {
        let meta = base_meta(bad_bc, Some(GgufMetaValue::Uint32(1)));
        let err = extract_config(&meta).expect_err("invalid block_count must fail");
        assert!(
            err.reason.contains("qwen3moe.block_count"),
            "unexpected error: {}",
            err.reason
        );
    }

    // 6. Valid leading_dense_block_count = 2 with block_count = 4 -> mlp_only_layers: [0, 1].
    let valid = base_meta(
        Some(GgufMetaValue::Uint32(4)),
        Some(GgufMetaValue::Uint32(2)),
    );
    let cfg = extract_config(&valid).expect("valid qwen3moe config");
    assert_eq!(cfg["mlp_only_layers"], serde_json::json!([0, 1]));

    // 7. Absent leading_dense_block_count with valid block_count -> mlp_only_layers: [].
    let absent = base_meta(Some(GgufMetaValue::Uint32(4)), None);
    let cfg_absent = extract_config(&absent).expect("absent leading_dense must succeed");
    assert_eq!(cfg_absent["mlp_only_layers"], serde_json::json!([]));

    // 8. End-to-end check_gguf_headers must also reject malformed leading_dense_block_count
    //    on disk before planning/allocation.
    use mlx_core::utils::gguf_test_fixtures::build_minimal_gguf;
    for (tag, bad_ld) in [
        ("neg", GgufMetaValue::Int32(-1)),
        ("huge", GgufMetaValue::Uint32(u32::MAX)),
        ("exceeds", GgufMetaValue::Uint32(5)),
    ] {
        let dir = std::env::temp_dir().join(format!(
            "mlx-qwen3moe-bad-ld-{tag}-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        struct DirGuard(PathBuf);
        impl Drop for DirGuard {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _guard = DirGuard(dir.clone());
        let bytes = build_minimal_gguf(
            &[
                (
                    "general.architecture",
                    GgufMetaValue::String("qwen3moe".into()),
                ),
                ("qwen3moe.block_count", GgufMetaValue::Uint32(4)),
                ("qwen3moe.leading_dense_block_count", bad_ld),
            ],
            &[(
                "token_embd.weight",
                &[16, 4],
                GgufTensorType::F32,
                &[0u8; 16 * 4 * 4],
            )],
        );
        fs::write(dir.join("malformed.gguf"), bytes).expect("write malformed gguf");
        let err = check_gguf_headers(dir.to_string_lossy().into_owned())
            .expect_err("check_gguf_headers must reject malformed leading_dense_block_count");
        assert!(
            err.reason.contains("leading_dense_block_count"),
            "unexpected check_gguf_headers error ({tag}): {}",
            err.reason
        );
    }
}

#[test]
fn qwen3_dense_block_count_validation_rejects_invalid_and_bounds_allocation() {
    let base_meta = |block_count: Option<GgufMetaValue>| {
        let mut m = HashMap::new();
        m.insert(
            "general.architecture".to_string(),
            GgufMetaValue::String("qwen3".to_string()),
        );
        if let Some(bc) = block_count {
            m.insert("qwen3.block_count".to_string(), bc);
        }
        m
    };

    // 1. Missing block_count must fail cleanly.
    let missing = base_meta(None);
    for res in [
        validate_qwen3_dense_block_count(&missing).map(|_| ()),
        extract_config(&missing).map(|_| ()),
    ] {
        let err = res.expect_err("missing qwen3.block_count must fail");
        assert!(
            err.reason.contains("qwen3.block_count") && err.reason.contains("missing"),
            "unexpected error: {}",
            err.reason
        );
    }

    // 2. Negative signed integers must fail cleanly without wrapping to huge u64.
    for neg in [
        GgufMetaValue::Int8(-1),
        GgufMetaValue::Int16(-1),
        GgufMetaValue::Int32(-1),
        GgufMetaValue::Int64(-5),
    ] {
        let meta = base_meta(Some(neg));
        let err = extract_config(&meta).expect_err("negative qwen3.block_count must fail");
        assert!(
            err.reason.contains("qwen3.block_count") && err.reason.contains("non-negative integer"),
            "unexpected error: {}",
            err.reason
        );
    }

    // 3. Non-integer types must fail cleanly.
    for bad_type in [
        GgufMetaValue::String("28".to_string()),
        GgufMetaValue::Float32(28.0),
        GgufMetaValue::Bool(true),
    ] {
        let meta = base_meta(Some(bad_type));
        let err = extract_config(&meta).expect_err("non-integer qwen3.block_count must fail");
        assert!(
            err.reason.contains("qwen3.block_count"),
            "unexpected error: {}",
            err.reason
        );
    }

    // 4. Zero and huge counts (> GGUF_MAX_BLOCK_COUNT) must fail cleanly.
    for out_of_range in [
        GgufMetaValue::Uint32(0),
        GgufMetaValue::Uint64(GGUF_MAX_BLOCK_COUNT + 1),
        GgufMetaValue::Uint32(u32::MAX),
        GgufMetaValue::Uint64(1_000_000_000),
    ] {
        let meta = base_meta(Some(out_of_range));
        let err = extract_config(&meta).expect_err("out-of-range qwen3.block_count must fail");
        assert!(
            err.reason.contains("qwen3.block_count")
                && err.reason.contains(&format!("1..={GGUF_MAX_BLOCK_COUNT}")),
            "unexpected error: {}",
            err.reason
        );
    }

    // 5. Valid block counts (including boundary 1 and GGUF_MAX_BLOCK_COUNT, and Int64/Uint8).
    for (val, expected) in [
        (GgufMetaValue::Uint8(1), 1u64),
        (GgufMetaValue::Int64(28), 28u64),
        (
            GgufMetaValue::Uint64(GGUF_MAX_BLOCK_COUNT),
            GGUF_MAX_BLOCK_COUNT,
        ),
    ] {
        let meta = base_meta(Some(val));
        let cfg = extract_config(&meta).expect("valid qwen3.block_count must succeed");
        assert_eq!(cfg["num_hidden_layers"], serde_json::json!(expected));
    }

    // 6. End-to-end check_gguf_headers and NativeGgufFamily::Qwen3::check_main_header
    //    must reject missing, zero, negative, and huge qwen3.block_count on disk before
    //    planning or weight validation.
    use mlx_core::utils::gguf_test_fixtures::build_minimal_gguf;
    for (tag, bad_bc) in [
        ("missing", None),
        ("zero", Some(GgufMetaValue::Uint32(0))),
        ("neg", Some(GgufMetaValue::Int32(-1))),
        ("u32_max", Some(GgufMetaValue::Uint32(u32::MAX))),
        ("billion", Some(GgufMetaValue::Uint64(1_000_000_000))),
    ] {
        let dir = std::env::temp_dir().join(format!(
            "mlx-qwen3-dense-bad-bc-{tag}-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        struct DirGuard(PathBuf);
        impl Drop for DirGuard {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _guard = DirGuard(dir.clone());
        let mut kvs: Vec<(&str, GgufMetaValue)> = vec![(
            "general.architecture",
            GgufMetaValue::String("qwen3".into()),
        )];
        if let Some(bc) = bad_bc {
            kvs.push(("qwen3.block_count", bc));
        }
        let bytes = build_minimal_gguf(
            &kvs,
            &[(
                "token_embd.weight",
                &[16, 4],
                GgufTensorType::F32,
                &[0u8; 16 * 4 * 4],
            )],
        );
        let file_path = dir.join("malformed.gguf");
        fs::write(&file_path, bytes).expect("write malformed gguf");

        let parsed = parse_gguf(&file_path).expect("parse malformed gguf header");
        let header_err = NativeGgufFamily::Qwen3
            .check_main_header(&parsed, &file_path)
            .expect_err("check_main_header must reject invalid qwen3.block_count");
        assert!(
            header_err.reason.contains("qwen3.block_count"),
            "unexpected check_main_header error ({tag}): {}",
            header_err.reason
        );

        let err = check_gguf_headers(dir.to_string_lossy().into_owned())
            .expect_err("check_gguf_headers must reject invalid qwen3.block_count");
        assert!(
            err.reason.contains("qwen3.block_count"),
            "unexpected check_gguf_headers error ({tag}): {}",
            err.reason
        );
    }
}

#[test]
fn is_gguf_engram_name_matches_expected_filenames() {
    for valid in [
        "Qwen4-35B-A3B-engram-Q8_0.gguf_file",
        "engram-BF16.gguf_file",
        "ENGRAM_Q8_0.GGUF_FILE",
        "model.engram.iq4_nl.gguf_file",
        "engram.gguf_file",
    ] {
        assert!(
            is_gguf_engram_name(valid),
            "expected '{valid}' to match is_gguf_engram_name"
        );
    }
    for invalid in [
        "imatrix_unsloth.gguf_file",
        "README.md",
        "mmproj-BF16.gguf",
        "set_split.py",
        "Qwen4-35B-A3B-engram-Q8_0.gguf",
        "myengram-Q8_0.gguf_file",
        "engram2-Q8_0.gguf_file",
        ".gguf_file",
    ] {
        assert!(
            !is_gguf_engram_name(invalid),
            "expected '{invalid}' NOT to match is_gguf_engram_name"
        );
    }
}

#[test]
fn check_gguf_headers_accepts_qwen4exp_with_engram_sidecar_and_rejects_other_incomplete_splits() {
    use mlx_core::utils::gguf_test_fixtures::build_minimal_gguf;

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    let work = std::env::temp_dir().join(format!(
        "gguf-headers-engram-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let quant_dir = work.join("UD-Q4_K_XL");
    let engram_dir = work.join("engram");
    fs::create_dir_all(&quant_dir).unwrap();
    fs::create_dir_all(&engram_dir).unwrap();
    let _cleanup = Cleanup(work.clone());

    // Write header-only copies (0 payload bytes after data_offset) just like `check_gguf_headers`
    // receives in practice, verifying `check_bounds = false` works for header-only sidecars.
    let write_header_only = |path: &Path, full_bytes: &[u8]| {
        let parsed = parse_gguf_reader(std::io::Cursor::new(full_bytes)).unwrap();
        fs::write(path, &full_bytes[..parsed.data_offset as usize]).unwrap();
    };

    let tok_payload = vec![0u8; 128 * 4 * 4];
    let shard1_full = build_minimal_gguf(
        &[
            (
                "general.architecture",
                GgufMetaValue::String("qwen4exp".into()),
            ),
            ("split.no", GgufMetaValue::Uint16(0)),
            ("split.count", GgufMetaValue::Uint16(2)),
            ("split.tensors.count", GgufMetaValue::Uint32(2)),
            ("qwen4exp.ple.layers", GgufMetaValue::ArrayU32(vec![1])),
            (
                "qwen4exp.embedding_length_per_layer_input",
                GgufMetaValue::Uint32(128),
            ),
            (
                "qwen4exp.ple.head_offsets",
                GgufMetaValue::ArrayU32(vec![0, 200]),
            ),
            (
                "qwen4exp.ple.head_vocab_sizes",
                GgufMetaValue::ArrayU32(vec![200, 300]),
            ),
        ],
        &[(
            "token_embd.weight",
            &[128, 4],
            GgufTensorType::F32,
            &tok_payload,
        )],
    );
    let shard1 = quant_dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
    write_header_only(&shard1, &shard1_full);

    // Without engram sidecar, incomplete qwen4exp split must fail.
    let missing_err = check_gguf_headers(quant_dir.to_string_lossy().into_owned())
        .expect_err("incomplete qwen4exp split without engram sidecar must fail");
    assert!(
        missing_err
            .reason
            .contains("part 1 of a split GGUF of 2 parts"),
        "{}",
        missing_err.reason
    );

    // With header-only parent `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file`, check_gguf_headers succeeds.
    let ple_payload = vec![0u8; (128 / 32) * 34 * 512];
    let engram_full = build_minimal_gguf(
        &[
            ("split.no", GgufMetaValue::Uint16(0)),
            ("split.count", GgufMetaValue::Uint16(1)),
            ("split.tensors.count", GgufMetaValue::Int32(882)),
        ],
        &[(
            "per_layer_token_embd.weight",
            &[128, 512],
            GgufTensorType::Q8_0,
            &ple_payload,
        )],
    );
    let engram_path = engram_dir.join("Qwen4-35B-A3B-engram-Q8_0.gguf_file");
    write_header_only(&engram_path, &engram_full);
    check_gguf_headers(quant_dir.to_string_lossy().into_owned())
        .expect("qwen4exp 1-of-2 + parent engram Q8_0 sidecar must pass check_gguf_headers");

    // Mismatched split.tensors.count on shard 1 must still fail even with valid engram sidecar.
    let bad_count_dir = work.join("bad-count");
    fs::create_dir_all(&bad_count_dir).unwrap();
    let bad_shard1 = build_minimal_gguf(
        &[
            (
                "general.architecture",
                GgufMetaValue::String("qwen4exp".into()),
            ),
            ("split.no", GgufMetaValue::Uint16(0)),
            ("split.count", GgufMetaValue::Uint16(2)),
            ("split.tensors.count", GgufMetaValue::Uint32(99)),
            ("qwen4exp.ple.layers", GgufMetaValue::ArrayU32(vec![1])),
            (
                "qwen4exp.embedding_length_per_layer_input",
                GgufMetaValue::Uint32(128),
            ),
            (
                "qwen4exp.ple.head_offsets",
                GgufMetaValue::ArrayU32(vec![0, 200]),
            ),
            (
                "qwen4exp.ple.head_vocab_sizes",
                GgufMetaValue::ArrayU32(vec![200, 300]),
            ),
        ],
        &[(
            "token_embd.weight",
            &[128, 4],
            GgufTensorType::F32,
            &tok_payload,
        )],
    );
    write_header_only(
        &bad_count_dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
        &bad_shard1,
    );
    let count_err = check_gguf_headers(bad_count_dir.to_string_lossy().into_owned())
        .expect_err("split.tensors.count mismatch must fail");
    assert!(
        count_err.reason.contains("split.tensors.count"),
        "{}",
        count_err.reason
    );

    // Non-qwen4exp incomplete split next to the same parent `engram/` sidecar must still fail!
    let other_dir = work.join("other-arch");
    fs::create_dir_all(&other_dir).unwrap();
    let qwen35_shard1 = build_minimal_gguf(
        &[
            (
                "general.architecture",
                GgufMetaValue::String("qwen35".into()),
            ),
            ("split.no", GgufMetaValue::Uint16(0)),
            ("split.count", GgufMetaValue::Uint16(2)),
            ("split.tensors.count", GgufMetaValue::Uint32(2)),
        ],
        &[(
            "token_embd.weight",
            &[128, 4],
            GgufTensorType::F32,
            &tok_payload,
        )],
    );
    write_header_only(
        &other_dir.join("Qwen35-00001-of-00002.gguf"),
        &qwen35_shard1,
    );
    let non_qwen4_err = check_gguf_headers(other_dir.to_string_lossy().into_owned())
        .expect_err("non-qwen4exp incomplete split must still fail");
    assert!(
        non_qwen4_err
            .reason
            .contains("part 1 of a split GGUF of 2 parts"),
        "{}",
        non_qwen4_err.reason
    );

    // Unknown architecture ("llama") 1-of-2 split next to parent `engram/` must be rejected!
    let llama_dir = work.join("llama-1of2");
    fs::create_dir_all(&llama_dir).unwrap();
    let llama_shard1 = build_minimal_gguf(
        &[
            (
                "general.architecture",
                GgufMetaValue::String("llama".into()),
            ),
            ("split.no", GgufMetaValue::Uint16(0)),
            ("split.count", GgufMetaValue::Uint16(2)),
            ("split.tensors.count", GgufMetaValue::Uint32(2)),
        ],
        &[(
            "token_embd.weight",
            &[128, 4],
            GgufTensorType::F32,
            &tok_payload,
        )],
    );
    write_header_only(&llama_dir.join("Llama-00001-of-00002.gguf"), &llama_shard1);
    let llama_err = check_gguf_headers(llama_dir.to_string_lossy().into_owned())
        .expect_err("llama 1-of-2 split + engram sidecar must be rejected");
    assert!(
        llama_err
            .reason
            .contains("part 1 of a split GGUF of 2 parts"),
        "{}",
        llama_err.reason
    );

    // Unknown architecture ("llama") 2-of-3 split next to parent `engram/` must also be rejected!
    let llama_2of3_dir = work.join("llama-2of3");
    fs::create_dir_all(&llama_2of3_dir).unwrap();
    let llama_3_s1 = build_minimal_gguf(
        &[
            (
                "general.architecture",
                GgufMetaValue::String("llama".into()),
            ),
            ("split.no", GgufMetaValue::Uint16(0)),
            ("split.count", GgufMetaValue::Uint16(3)),
            ("split.tensors.count", GgufMetaValue::Uint32(3)),
        ],
        &[(
            "token_embd.weight",
            &[128, 4],
            GgufTensorType::F32,
            &tok_payload,
        )],
    );
    let llama_3_s2 = build_minimal_gguf(
        &[
            ("split.no", GgufMetaValue::Uint16(1)),
            ("split.count", GgufMetaValue::Uint16(3)),
            ("split.tensors.count", GgufMetaValue::Uint32(3)),
        ],
        &[(
            "output.weight",
            &[128, 4],
            GgufTensorType::F32,
            &tok_payload,
        )],
    );
    write_header_only(
        &llama_2of3_dir.join("Llama-00001-of-00003.gguf"),
        &llama_3_s1,
    );
    write_header_only(
        &llama_2of3_dir.join("Llama-00002-of-00003.gguf"),
        &llama_3_s2,
    );
    let llama_2of3_err = check_gguf_headers(llama_2of3_dir.to_string_lossy().into_owned())
        .expect_err("llama 2-of-3 split + engram sidecar must be rejected");
    assert!(
        llama_2of3_err
            .reason
            .contains("split.count does not match its 2 files"),
        "{}",
        llama_2of3_err.reason
    );

    // 3-part qwen4exp split prefix (00001-of-00003 + 00002-of-00003) + engram Q8_0 sidecar
    // succeeds for BOTH parent `engram/` and sibling `target/engram/`.
    let q4_3_s1 = build_minimal_gguf(
        &[
            (
                "general.architecture",
                GgufMetaValue::String("qwen4exp".into()),
            ),
            ("split.no", GgufMetaValue::Uint16(0)),
            ("split.count", GgufMetaValue::Uint16(3)),
            ("split.tensors.count", GgufMetaValue::Uint32(3)),
            ("qwen4exp.ple.layers", GgufMetaValue::ArrayU32(vec![1])),
            (
                "qwen4exp.embedding_length_per_layer_input",
                GgufMetaValue::Uint32(128),
            ),
            (
                "qwen4exp.ple.head_offsets",
                GgufMetaValue::ArrayU32(vec![0, 200]),
            ),
            (
                "qwen4exp.ple.head_vocab_sizes",
                GgufMetaValue::ArrayU32(vec![200, 300]),
            ),
        ],
        &[(
            "token_embd.weight",
            &[128, 4],
            GgufTensorType::F32,
            &tok_payload,
        )],
    );
    let q4_3_s2 = build_minimal_gguf(
        &[
            ("split.no", GgufMetaValue::Uint16(1)),
            ("split.count", GgufMetaValue::Uint16(3)),
            ("split.tensors.count", GgufMetaValue::Uint32(3)),
        ],
        &[(
            "output.weight",
            &[128, 4],
            GgufTensorType::F32,
            &tok_payload,
        )],
    );

    // (a) Parent `engram/`
    let q4_3_parent_dir = work.join("qwen4-3part-parent");
    fs::create_dir_all(&q4_3_parent_dir).unwrap();
    write_header_only(
        &q4_3_parent_dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00003.gguf"),
        &q4_3_s1,
    );
    write_header_only(
        &q4_3_parent_dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00003.gguf"),
        &q4_3_s2,
    );
    check_gguf_headers(q4_3_parent_dir.to_string_lossy().into_owned())
        .expect("qwen4exp 2-of-3 + parent engram Q8_0 sidecar must pass check_gguf_headers");

    // (b) Sibling `target/engram/` (in an isolated parent with no parent `engram/`).
    let sibling_root = std::env::temp_dir().join(format!(
        "gguf-headers-engram-sibling-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let sibling_target = sibling_root.join("target");
    let sibling_engram = sibling_target.join("engram");
    fs::create_dir_all(&sibling_engram).unwrap();
    let _sibling_cleanup = Cleanup(sibling_root.clone());
    write_header_only(
        &sibling_target.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00003.gguf"),
        &q4_3_s1,
    );
    write_header_only(
        &sibling_target.join("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00003.gguf"),
        &q4_3_s2,
    );
    // Without engram sidecar, 2-of-3 qwen4exp split must fail.
    let no_engram_3_err = check_gguf_headers(sibling_target.to_string_lossy().into_owned())
        .expect_err("qwen4exp 2-of-3 without engram sidecar must fail");
    assert!(
        no_engram_3_err
            .reason
            .contains("split.count does not match its 2 files"),
        "{}",
        no_engram_3_err.reason
    );
    write_header_only(
        &sibling_engram.join("Qwen4-35B-A3B-engram-Q8_0.gguf_file"),
        &engram_full,
    );
    check_gguf_headers(sibling_target.to_string_lossy().into_owned()).expect(
        "qwen4exp 2-of-3 + sibling target/engram Q8_0 sidecar must pass check_gguf_headers",
    );

    // (c) Inconsistent `split.count` on part 2 of 3 must be rejected.
    let bad_part2_dir = work.join("qwen4-3part-bad-part2");
    fs::create_dir_all(&bad_part2_dir).unwrap();
    let bad_s2 = build_minimal_gguf(
        &[
            ("split.no", GgufMetaValue::Uint16(1)),
            ("split.count", GgufMetaValue::Uint16(2)),
            ("split.tensors.count", GgufMetaValue::Uint32(3)),
        ],
        &[(
            "output.weight",
            &[128, 4],
            GgufTensorType::F32,
            &tok_payload,
        )],
    );
    write_header_only(
        &bad_part2_dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00003.gguf"),
        &q4_3_s1,
    );
    write_header_only(
        &bad_part2_dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00003.gguf"),
        &bad_s2,
    );
    let bad_part2_err = check_gguf_headers(bad_part2_dir.to_string_lossy().into_owned())
        .expect_err("part 2 with mismatched split.count must fail");
    assert!(
        bad_part2_err.reason.contains("split.count"),
        "{}",
        bad_part2_err.reason
    );

    // (d) Two Q8_0 engram sidecars in the same `engram/` dir must be rejected as ambiguous.
    write_header_only(
        &sibling_engram.join("engram-custom.gguf_file"),
        &engram_full,
    );
    let ambig_err = check_gguf_headers(sibling_target.to_string_lossy().into_owned())
        .expect_err("two Q8_0 engram sidecars in the same dir must be rejected as ambiguous");
    assert!(
        ambig_err.reason.contains("Ambiguous Qwen4 engram sidecars"),
        "{}",
        ambig_err.reason
    );
}

#[test]
fn gguf_accepts_1d_unquantized_empty_sentinel_and_rejects_quantized_or_2d_zero_dims() {
    let f32_vals = [1.0f32, 2.0, 3.0, 4.0];
    let mut f32_payload = Vec::with_capacity(16);
    for v in f32_vals {
        f32_payload.extend_from_slice(&v.to_le_bytes());
    }

    // 1-D unquantized 0-element sentinel (`__index_timestep_zero__` from Unsloth
    // Qwen-Image-Edit GGUF files) alongside a normal F32 tensor.
    let bytes = build_minimal_gguf(
        &[(
            "general.architecture",
            GgufMetaValue::String("qwen_image".into()),
        )],
        &[
            ("__index_timestep_zero__", &[0], GgufTensorType::F32, &[]),
            ("weight", &[4], GgufTensorType::F32, &f32_payload),
        ],
    );
    let gguf = parse_gguf_reader(std::io::Cursor::new(&bytes))
        .expect("1-D unquantized empty sentinel tensor must parse cleanly");
    assert!(gguf.has_tensor("__index_timestep_zero__"));
    assert!(gguf.has_tensor("weight"));
    assert!(!gguf.has_tensor("nonexistent"));

    let sentinel = gguf
        .tensors
        .iter()
        .find(|t| t.name == "__index_timestep_zero__")
        .expect("sentinel descriptor must be present");
    assert!(sentinel.is_empty_sentinel());
    assert_eq!(sentinel.num_elements().unwrap(), 0);
    assert_eq!(sentinel.data_size().unwrap(), 0);
    assert_eq!(sentinel.mlx_shape(), vec![0]);

    // Single-tensor loader must skip the sentinel cleanly (no 0-byte MxArray or seek error).
    let single = load_gguf_tensor(
        &mut std::io::Cursor::new(&bytes),
        &gguf,
        sentinel,
        GgufLoadOptions::default(),
    )
    .expect("load_gguf_tensor must skip empty sentinel");
    assert!(single.is_empty());

    // Whole-file loader must skip the sentinel while loading normal tensors intact.
    let dir = GemmaNativeTestDir::new();
    let gguf_path = dir.path().join("sentinel.gguf");
    fs::write(&gguf_path, &bytes).unwrap();
    let loaded = load_gguf_tensors(&gguf_path, &gguf, GgufLoadOptions::default())
        .expect("load_gguf_tensors must skip empty sentinel");
    assert!(!loaded.contains_key("__index_timestep_zero__"));
    let weight = loaded
        .get("weight")
        .expect("normal F32 tensor must be loaded");
    assert_eq!(weight.to_float32_vec().unwrap(), f32_vals);

    // 0-dim on quantized tensors must still be rejected.
    for (name, ty) in [
        ("bad_q6k", GgufTensorType::Q6K),
        ("bad_q8_0", GgufTensorType::Q8_0),
    ] {
        let bad = build_minimal_gguf(&[], &[(name, &[0], ty, &[])]);
        let err = parse_gguf_reader(std::io::Cursor::new(bad))
            .expect_err("0-dim quantized tensor must be rejected");
        assert!(
            err.reason.contains("zero tensor dimension"),
            "{name}: unexpected error: {}",
            err.reason
        );
    }

    // 0-dim on multi-dimensional tensors must still be rejected even when unquantized.
    for dims in [&[0u64, 4][..], &[4u64, 0][..]] {
        let bad = build_minimal_gguf(&[], &[("bad_2d", dims, GgufTensorType::F32, &[])]);
        let err = parse_gguf_reader(std::io::Cursor::new(bad))
            .expect_err("0-dim 2-D tensor must be rejected");
        assert!(
            err.reason.contains("zero tensor dimension"),
            "{dims:?}: unexpected error: {}",
            err.reason
        );
    }
}
