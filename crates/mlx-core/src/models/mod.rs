/**
 * Models Module
 *
 * Contains all model implementations.
 */
pub(crate) mod attention_core;
pub(crate) mod chat_napi;
pub mod clairic;
pub mod clef;
pub mod deepseek_v41;
pub(crate) mod engram_hash;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod forward;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod forward;
pub mod gemma4;
pub(crate) mod gguf_chat;
pub mod harrier;
pub mod hy_v4_flash;
pub mod inkling2;
pub mod int8_gemm;
pub mod jina_reranker;
pub mod k2_horizon;
pub mod lfm2;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod moe_common;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod moe_common;
pub mod mtp_drafter;
pub mod muse_glimmer;
pub mod nemotron_h;
pub mod paddleocr_vl;
pub mod paged_config;
pub mod pp_doc_ori;
pub mod pp_doc_unwarp;
pub mod pp_doclayout_v3;
pub mod pp_text_det;
pub mod pp_text_rec;
pub mod privacy_filter;
pub mod qianfan_ocr;
pub mod quant_dispatch;
pub mod quantized_linear;
pub mod qwen3;
pub mod qwen3_5;
pub mod qwen3_5_moe;
pub mod qwen3_asr;
pub mod qwen3_moe;
pub mod qwen3_tts;
pub mod qwen4_exp;
pub(crate) mod rerank_checkpoint;
pub(crate) mod rerank_runtime;
pub mod xlm_roberta_reranker;

#[cfg(test)]
mod free_released_wiring_tests {
    use crate::array::memory::TEST_FREE_RELEASED_SITES;
    use crate::engine::checkpoint_source::CheckpointSource;
    use crate::utils::gguf::NativeGgufFamily;
    use crate::utils::gguf_test_fixtures::write_import_fixture;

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
                use crate::utils::gguf::{GgufMetaValue, GgufTensorType};
                use crate::utils::gguf_test_fixtures::{build_minimal_gguf, fixture_payload};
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
                use crate::utils::gguf::{GgufMetaValue, GgufTensorType};
                use crate::utils::gguf_test_fixtures::{build_minimal_gguf, fixture_payload};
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
            let source =
                CheckpointSource::resolve_in(&main_path, family, Some(&work.join("cache")))
                    .await
                    .unwrap();
            assert!(
                matches!(source, CheckpointSource::Gguf(_)),
                "{fixture} resolved to a plain directory"
            );
            let outcome = match family {
                NativeGgufFamily::Qwen35 => super::qwen3_5::persistence::load_with_source(
                    &source,
                    None,
                    None,
                    crate::models::qwen3_5::load_plan::default_activations(false, false),
                    None,
                    None,
                    crate::engine::scheduler::DEFAULT_DECODE_SHARE,
                    crate::disk_tier::DiskTierOptions::default(),
                    crate::engine::load_progress::LoadProgressCell::detached(),
                )
                .await
                .map(drop),
                NativeGgufFamily::Qwen35Moe => super::qwen3_5_moe::persistence::load_with_source(
                    &source,
                    None,
                    None,
                    crate::models::qwen3_5::load_plan::default_activations(true, false),
                    None,
                    None,
                    crate::engine::scheduler::DEFAULT_DECODE_SHARE,
                    crate::disk_tier::DiskTierOptions::default(),
                    crate::engine::load_progress::LoadProgressCell::detached(),
                )
                .await
                .map(drop),
                NativeGgufFamily::Gemma4 => {
                    super::gemma4::Gemma4Model::load_with_source(&source, None)
                        .await
                        .map(drop)
                }
                NativeGgufFamily::MuseGlimmer => {
                    super::muse_glimmer::persistence::load_with_source(&source)
                        .await
                        .map(drop)
                }
                NativeGgufFamily::Qwen3 => super::qwen3::persistence::load_with_source(&source)
                    .await
                    .map(drop),
                NativeGgufFamily::Qwen3Moe => {
                    super::qwen3_moe::persistence::load_with_source(&source)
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
}
