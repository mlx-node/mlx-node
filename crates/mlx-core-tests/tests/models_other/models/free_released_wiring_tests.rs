use mlx_core::array::memory::TEST_FREE_RELEASED_SITES;
use mlx_core::engine::checkpoint_source::CheckpointSource;
use mlx_core::utils::gguf::NativeGgufFamily;
use mlx_core::utils::gguf_test_fixtures::write_import_fixture;

fn guard_enabled_in(file: &str) -> bool {
    TEST_FREE_RELEASED_SITES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .any(|site| site.ends_with(file))
}

#[tokio::test]
async fn every_gguf_loader_enables_free_released_sources() {
    let work = std::env::temp_dir().join(format!("mlx-free-released-{}", uuid::Uuid::new_v4()));
    let cases = [
        (
            "qwen35-dense-tied",
            NativeGgufFamily::Qwen35,
            "models/qwen3_5/persistence.rs",
        ),
        (
            "qwen35moe-3d-experts",
            NativeGgufFamily::Qwen35Moe,
            "models/qwen3_5/persistence_moe.rs",
        ),
        (
            "gemma4-mmproj",
            NativeGgufFamily::Gemma4,
            "models/gemma4/persistence.rs",
        ),
        (
            "muse-draft",
            NativeGgufFamily::MuseGlimmer,
            "models/muse_glimmer/persistence.rs",
        ),
        (
            "qwen3moe-minimal",
            NativeGgufFamily::Qwen3Moe,
            "models/qwen3_moe/persistence.rs",
        ),
        (
            "qwen3-minimal",
            NativeGgufFamily::Qwen3,
            "models/qwen3/persistence.rs",
        ),
    ];
    let mut missing = Vec::new();
    for (fixture, family, site) in cases {
        let main_path = if family == NativeGgufFamily::Qwen3 {
            use mlx_core::utils::gguf::{GgufMetaValue, GgufTensorType};
            use mlx_core::utils::gguf_test_fixtures::{build_minimal_gguf, fixture_payload};
            let dir = work.join(fixture);
            std::fs::create_dir_all(&dir).unwrap();
            let main = dir.join("qwen3-minimal.gguf");
            let metadata = vec![
                (
                    "general.architecture",
                    GgufMetaValue::String("qwen3".into()),
                ),
                ("qwen3.vocab_size", GgufMetaValue::Uint32(64)),
                ("qwen3.embedding_length", GgufMetaValue::Uint32(256)),
                ("qwen3.block_count", GgufMetaValue::Uint32(1)),
                ("qwen3.feed_forward_length", GgufMetaValue::Uint32(512)),
                ("qwen3.attention.head_count", GgufMetaValue::Uint32(4)),
                ("qwen3.attention.head_count_kv", GgufMetaValue::Uint32(2)),
                ("qwen3.attention.key_length", GgufMetaValue::Uint32(128)),
                ("qwen3.context_length", GgufMetaValue::Uint32(4096)),
                (
                    "qwen3.attention.layer_norm_rms_epsilon",
                    GgufMetaValue::Float32(1e-6),
                ),
                ("qwen3.rope.freq_base", GgufMetaValue::Float32(1_000_000.0)),
            ];
            let t_emb = fixture_payload(GgufTensorType::Q4K, 256 * 64, 1);
            let t_norm = fixture_payload(GgufTensorType::F32, 256, 2);
            let tensors: Vec<(&str, &[u64], GgufTensorType, &[u8])> = vec![
                ("token_embd.weight", &[256, 64], GgufTensorType::Q4K, &t_emb),
                ("output_norm.weight", &[256], GgufTensorType::F32, &t_norm),
            ];
            std::fs::write(&main, build_minimal_gguf(&metadata, &tensors)).unwrap();
            main
        } else if family == NativeGgufFamily::Qwen3Moe {
            use mlx_core::utils::gguf::{GgufMetaValue, GgufTensorType};
            use mlx_core::utils::gguf_test_fixtures::{build_minimal_gguf, fixture_payload};
            let dir = work.join(fixture);
            std::fs::create_dir_all(&dir).unwrap();
            let main = dir.join("qwen3moe-minimal.gguf");
            let metadata = vec![
                (
                    "general.architecture",
                    GgufMetaValue::String("qwen3moe".into()),
                ),
                ("qwen3moe.vocab_size", GgufMetaValue::Uint32(64)),
                ("qwen3moe.embedding_length", GgufMetaValue::Uint32(256)),
                ("qwen3moe.block_count", GgufMetaValue::Uint32(1)),
                ("qwen3moe.attention.head_count", GgufMetaValue::Uint32(4)),
                ("qwen3moe.attention.head_count_kv", GgufMetaValue::Uint32(2)),
                ("qwen3moe.attention.key_length", GgufMetaValue::Uint32(128)),
                ("qwen3moe.context_length", GgufMetaValue::Uint32(4096)),
                ("qwen3moe.expert_count", GgufMetaValue::Uint32(4)),
                ("qwen3moe.expert_used_count", GgufMetaValue::Uint32(2)),
                (
                    "qwen3moe.expert_feed_forward_length",
                    GgufMetaValue::Uint32(256),
                ),
                (
                    "qwen3moe.attention.layer_norm_rms_epsilon",
                    GgufMetaValue::Float32(1e-6),
                ),
                (
                    "qwen3moe.rope.freq_base",
                    GgufMetaValue::Float32(1_000_000.0),
                ),
            ];
            let t_emb = fixture_payload(GgufTensorType::Q4K, 256 * 64, 1);
            let t_norm = fixture_payload(GgufTensorType::F32, 256, 2);
            let tensors: Vec<(&str, &[u64], GgufTensorType, &[u8])> = vec![
                ("token_embd.weight", &[256, 64], GgufTensorType::Q4K, &t_emb),
                ("output_norm.weight", &[256], GgufTensorType::F32, &t_norm),
            ];
            std::fs::write(&main, build_minimal_gguf(&metadata, &tensors)).unwrap();
            main
        } else {
            let fx = write_import_fixture(fixture, &work.join(fixture));
            if family == NativeGgufFamily::Qwen35 {
                let config = work.join(fixture).join("config.json");
                let mut raw: serde_json::Value =
                    serde_json::from_str(&std::fs::read_to_string(&config).unwrap()).unwrap();
                raw["intermediate_size"] = 512.into();
                std::fs::write(&config, raw.to_string()).unwrap();
            }
            fx.main
        };
        let source = CheckpointSource::resolve_in(&main_path, family, Some(&work.join("cache")))
            .await
            .unwrap();
        assert!(
            matches!(source, CheckpointSource::Gguf(_)),
            "{fixture} resolved to a plain directory"
        );
        let outcome = match family {
            NativeGgufFamily::Qwen35 => mlx_core::models::qwen3_5::persistence::load_with_source(
                &source,
                None,
                None,
                mlx_core::models::qwen3_5::load_plan::default_activations(false, false),
                None,
                None,
                mlx_core::engine::scheduler::DEFAULT_DECODE_SHARE,
                mlx_core::disk_tier::DiskTierOptions::default(),
                mlx_core::engine::load_progress::LoadProgressCell::detached(),
            )
            .await
            .map(drop),
            NativeGgufFamily::Qwen35Moe => {
                mlx_core::models::qwen3_5_moe::persistence::load_with_source(
                    &source,
                    None,
                    None,
                    mlx_core::models::qwen3_5::load_plan::default_activations(true, false),
                    None,
                    None,
                    mlx_core::engine::scheduler::DEFAULT_DECODE_SHARE,
                    mlx_core::disk_tier::DiskTierOptions::default(),
                    mlx_core::engine::load_progress::LoadProgressCell::detached(),
                )
                .await
                .map(drop)
            }
            NativeGgufFamily::Gemma4 => {
                mlx_core::models::gemma4::Gemma4Model::load_with_source(&source, None)
                    .await
                    .map(drop)
            }
            NativeGgufFamily::MuseGlimmer => {
                mlx_core::models::muse_glimmer::persistence::load_with_source(&source)
                    .await
                    .map(drop)
            }
            NativeGgufFamily::Qwen3 => {
                mlx_core::models::qwen3::persistence::load_with_source(&source)
                    .await
                    .map(drop)
            }
            NativeGgufFamily::Qwen3Moe => {
                mlx_core::models::qwen3_moe::persistence::load_with_source(&source)
                    .await
                    .map(drop)
            }
            NativeGgufFamily::Clef | NativeGgufFamily::Inkling2 => unreachable!(),
        };
        if outcome.is_err() {
            source.release_lease();
        }
        if !guard_enabled_in(site) {
            missing.push(format!("{site} (load: {outcome:?})"));
        }
    }
    std::fs::remove_dir_all(&work).ok();
    assert!(
        missing.is_empty(),
        "GGUF loads that never enabled FreeReleasedSources: {missing:?}"
    );
}
