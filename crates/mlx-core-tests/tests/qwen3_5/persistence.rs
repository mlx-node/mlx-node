pub(crate) use mlx_core::models::qwen3_5::persistence::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::cold_tier::{CheckpointFiles, CheckpointLoadGuard};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::checkpoint_source::CheckpointSource;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::clef::head::{HeadConfig, JointHead};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::paged_config::PagedCacheConfig;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quant_dispatch::{
    PlainFp8Residency, QslBuildSpec, QslFp8Policy, QslSym8Policy, SymmetricZeroPoints,
    default_per_layer_quant, effective_plq_for, ensure_affine_biases_present,
    ensure_dense_weight_floating, ensure_int8_storage_resolves_sym8,
    ensure_kquant_storage_resolves_kquant, ensure_row_major_kquant_layout, has_kquant_mode,
    has_sym8_mode, is_kquant_mode, merge_per_layer, normalize_per_layer_key, parse_mode_str,
    parse_quant_settings, parse_symmetric_zero_points, resolve_default_mode,
    select_quantization_block,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quantized_linear::{
    DEFAULT_QUANT_BITS, DEFAULT_QUANT_GROUP_SIZE, LinearProj, MLPVariant, PerLayerMode,
    PerLayerQuant, QuantizedSwitchLinear, SYM8_BITS, SYM8_GROUP_SIZE, is_mxfp8_checkpoint,
    is_quantized_checkpoint, release_tiled_kquant_sources, try_build_quantized_linear,
    try_build_sym8_quantized_linear,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::config::Qwen3_5Config;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::decoder_layer::{AttentionType, MLPType};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::model::Qwen35FamilyCommand;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::model::{Qwen3_5Model, Qwen35Inner};
#[allow(unused_imports)]
pub(crate) use mlx_core::moe::SwitchGLU;
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::Linear;
#[allow(unused_imports)]
pub(crate) use mlx_core::tokenizer::Qwen3Tokenizer;
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter;
#[allow(unused_imports)]
pub(crate) use mlx_core::utils::gguf_gpu::CudaDeviceBudget;
#[allow(unused_imports)]
pub(crate) use mlx_core::utils::gguf_import::GgufPreload;
#[allow(unused_imports)]
pub(crate) use mlx_core::utils::safetensors::load_safetensors_lazy;
#[allow(unused_imports)]
pub(crate) use mlx_core::vision::qwen::processing::QwenImageProcessor;
#[allow(unused_imports)]
pub(crate) use serde_json::Value;
#[allow(unused_imports)]
pub(crate) use std::collections::{HashMap, HashSet};
#[allow(unused_imports)]
pub(crate) use std::ffi::CString;
#[allow(unused_imports)]
pub(crate) use std::fs;
#[allow(unused_imports)]
pub(crate) use std::path::{Path, PathBuf};
#[allow(unused_imports)]
pub(crate) use std::sync::Arc;

#[path = "persistence_planes_real_tests.rs"]
mod planes_real_tests;

mod tests {
    use super::*;
    use serde_json::json;

    /// MTP norm tensors with the given means, keyed under `prefix`.
    fn mtp_norms(prefix: &str, means: [f32; 7]) -> HashMap<String, MxArray> {
        let names = [
            "mtp.layers.0.input_layernorm.weight",
            "mtp.layers.0.post_attention_layernorm.weight",
            "mtp.layers.0.self_attn.q_norm.weight",
            "mtp.layers.0.self_attn.k_norm.weight",
            "mtp.norm.weight",
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
        ];
        let mut params = HashMap::new();
        for (name, mean) in names.into_iter().zip(means) {
            // A spread around the mean, as in a real norm vector.
            let values = [mean - 0.3, mean + 0.3, mean - 0.1, mean + 0.1];
            let array = MxArray::from_float32(&values, &[4])
                .and_then(|a| a.astype(DType::BFloat16))
                .expect("norm tensor");
            params.insert(format!("{prefix}{name}"), array);
        }
        params.insert(
            format!("{prefix}layers.0.input_layernorm.weight"),
            MxArray::from_float32(&[0.0; 4], &[4]).expect("body norm"),
        );
        params
    }

    /// Raw MTP norms (γ−1) are shifted and shifted ones are not, decided
    /// once from the hidden-width MTP norms. Means are the tensors' real
    /// means; bf16 rounding moves them by < 0.01. Mutation: decide from
    /// `mtp.layers.0.input_layernorm` alone (`< 0.5`) → the 0.8B case red.
    #[test]
    fn mtp_norm_shift_reads_every_hidden_width_mtp_norm() {
        // [input, post-attention, q, k, mtp.norm, pre-fc embedding, pre-fc hidden]
        let cases: [(&str, &str, [f32; 7], bool); 6] = [
            (
                "Qwen3.5-0.8B: raw, input norm just above 0.5",
                "model.language_model.",
                [0.5052, 0.4270, 0.8228, 0.7820, 3.4390, -0.4334, -0.3436],
                true,
            ),
            (
                "Qwen3.5-4B: raw",
                "",
                [0.3036, 0.3855, 0.7458, 0.7354, 2.5754, -0.4092, -0.2452],
                true,
            ),
            (
                "raw, every norm near 0-0.3",
                "model.",
                [0.0, 0.3, 0.2, 0.1, 0.25, 0.05, 0.15],
                true,
            ),
            (
                "Qwen3.6-35B-A3B converted: shifted, pre-fc norms below 0.5",
                "language_model.model.",
                [0.9049, 1.8685, 1.7670, 1.7418, 2.9253, 0.2734, 0.4937],
                false,
            ),
            (
                "shifted, every norm near 1.1-1.4",
                "",
                [1.1, 1.4, 1.3, 1.2, 1.25, 1.15, 1.35],
                false,
            ),
            (
                "shifted, input norm below the old 0.5 cut",
                "",
                [0.45, 1.3, 1.7, 1.7, 2.5, 1.2, 1.3],
                false,
            ),
        ];
        for (label, prefix, means, expected) in cases {
            let params = mtp_norms(prefix, means);
            assert_eq!(
                mtp_norms_need_shift(&params, "test").expect("probe"),
                expected,
                "{label}"
            );
        }
    }

    /// No MTP norm, or a key whose `mtp.` is not a path segment, decides
    /// nothing.
    #[test]
    fn mtp_norm_shift_needs_an_mtp_norm() {
        let mut params = HashMap::new();
        params.insert(
            "model.layers.0.input_layernorm.weight".to_string(),
            MxArray::from_float32(&[0.0; 4], &[4]).expect("body norm"),
        );
        params.insert(
            "model.notmtp.layers.0.input_layernorm.weight".to_string(),
            MxArray::from_float32(&[0.0; 4], &[4]).expect("odd key"),
        );
        assert!(!mtp_norms_need_shift(&params, "test").expect("probe"));
    }

    /// Splash `validateTextConfig`: `rope_type` when present, else `type`,
    /// must be `default`; an already scaled checkpoint is refused before
    /// any weight. A scaled GGUF header is refused on every load (Splash
    /// `GgufImage`). Mutation: skip the rope-type check in
    /// `parse_config` → red.
    #[test]
    fn scaled_checkpoints_are_refused() {
        let config = |rope: serde_json::Value| {
            json!({
                "model_type": "qwen3_5",
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "num_attention_heads": 2,
                "intermediate_size": 128,
                "rope_parameters": rope,
            })
        };
        let error = parse_config(&config(json!({"rope_type": "yarn", "factor": 4.0}))).unwrap_err();
        assert_eq!(
            error.reason,
            "Qwen3.5 config: rope_parameters.rope_type \"yarn\": the target's RoPE is already scaled"
        );
        let error = parse_config(&config(json!({"type": "yarn"}))).unwrap_err();
        assert!(
            error.reason.contains("rope_parameters.type"),
            "{}",
            error.reason
        );
        for loads in [
            json!({"rope_type": "default"}),
            json!({"rope_type": "default", "type": "yarn"}),
            json!({"rope_theta": 10_000_000}),
        ] {
            assert!(parse_config(&config(loads.clone())).is_ok(), "{loads}");
        }
        assert!(parse_config(&config(serde_json::Value::Null)).is_ok());

        use mlx_core::utils::gguf::GgufMetaValue;
        let header = |scaling: Option<&str>| {
            let mut metadata = HashMap::new();
            metadata.insert(
                "general.architecture".to_string(),
                GgufMetaValue::String("qwen35".to_string()),
            );
            if let Some(scaling) = scaling {
                metadata.insert(
                    "qwen35.rope.scaling.type".to_string(),
                    GgufMetaValue::String(scaling.to_string()),
                );
            }
            metadata
        };
        let path = Path::new("/m.gguf");
        let refuse = mlx_core::engine::checkpoint_source::refuse_scaled_gguf_rope;
        let error = refuse(&header(Some("yarn")), path).unwrap_err();
        assert!(
            error
                .reason
                .contains("rope.scaling.type yarn (expected none)"),
            "{}",
            error.reason
        );
        assert!(refuse(&header(Some("none")), path).is_ok());
        assert!(refuse(&header(None), path).is_ok());
    }

    fn clef_fixture() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../__test__/fixtures/clef")
    }

    fn scratch_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mlx-qwen35-{tag}-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn clef_head_built_from_preload() {
        let fixture = clef_fixture();
        let from_dir = JointHead::load(&fixture, 8).unwrap();
        let weights = load_safetensors_lazy(fixture.join("joint_head.safetensors")).unwrap();
        let config: Value = serde_json::from_str(
            &fs::read_to_string(fixture.join("joint_head_config.json")).unwrap(),
        )
        .unwrap();

        // An asset directory holds no head weights.
        let assets = scratch_dir("clef-assets");
        let built = build_clef_head(&assets, 8, Some(Some((weights.clone(), config.clone()))));
        assert!(
            built.is_ok(),
            "head not built from the preload: {}",
            built
                .as_ref()
                .err()
                .map(|e| e.reason.as_str())
                .unwrap_or_default()
        );
        assert_eq!(built.unwrap().nbytes(), from_dir.nbytes());

        let no_head = build_clef_head(&assets, 8, Some(None));
        assert!(
            no_head
                .as_ref()
                .is_err_and(|e| e.reason.contains("no decision head")),
            "a CLEF GGUF without a head must be refused"
        );
        let mut short = weights;
        short.remove("residual_gate");
        assert!(
            build_clef_head(&assets, 8, Some(Some((short, config)))).is_err(),
            "preload head weights were not validated"
        );
        fs::remove_dir_all(&assets).ok();
    }

    #[test]
    fn clef_dir_still_requires_joint_head() {
        let dir = scratch_dir("clef-dir");
        for name in ["joint_head_config.json", "tokenizer.json"] {
            fs::copy(clef_fixture().join(name), dir.join(name)).unwrap();
        }
        let source = CheckpointSource::Dir(dir.clone());
        let missing = check_clef_assets(&source);
        assert!(
            missing
                .as_ref()
                .is_err_and(|e| e.reason.contains("joint_head.safetensors")),
            "a CLEF directory without joint_head.safetensors was accepted"
        );
        fs::copy(
            clef_fixture().join("joint_head.safetensors"),
            dir.join("joint_head.safetensors"),
        )
        .unwrap();
        assert!(check_clef_assets(&source).is_ok());
        fs::remove_file(dir.join("tokenizer.json")).unwrap();
        assert!(check_clef_assets(&source).is_err());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn clairic_dir_assets_fail_closed() {
        let dir = scratch_dir("clairic-dir");
        let source = CheckpointSource::Dir(dir.clone());

        // Missing all files -> fail closed.
        assert!(check_clairic_assets(&source).is_err());

        // XOR: only clair_head_config.json + tokenizer.json (missing clair_head.safetensors).
        fs::write(dir.join("clair_head_config.json"), "{}").unwrap();
        fs::write(dir.join("tokenizer.json"), "{}").unwrap();
        let err = check_clairic_assets(&source).unwrap_err();
        assert!(
            err.reason.contains("clair_head.safetensors"),
            "unexpected error: {}",
            err.reason
        );

        // XOR reverse: only clair_head.safetensors + tokenizer.json (missing clair_head_config.json).
        fs::remove_file(dir.join("clair_head_config.json")).unwrap();
        fs::write(dir.join("clair_head.safetensors"), b"stub").unwrap();
        let err = check_clairic_assets(&source).unwrap_err();
        assert!(
            err.reason.contains("clair_head_config.json"),
            "unexpected error: {}",
            err.reason
        );

        // Complete valid set -> Ok.
        fs::write(dir.join("clair_head_config.json"), "{}").unwrap();
        assert!(check_clairic_assets(&source).is_ok());

        // Missing tokenizer.json -> fail closed.
        fs::remove_file(dir.join("tokenizer.json")).unwrap();
        assert!(check_clairic_assets(&source).is_err());
        fs::write(dir.join("tokenizer.json"), "{}").unwrap();

        // CLEF collision (joint_head_config.json) -> fail closed.
        fs::write(dir.join("joint_head_config.json"), "{}").unwrap();
        let err = check_clairic_assets(&source).unwrap_err();
        assert!(
            err.reason.contains("joint_head"),
            "expected CLEF collision error, got: {}",
            err.reason
        );
        fs::remove_file(dir.join("joint_head_config.json")).unwrap();

        // CLEF collision (joint_head.safetensors) -> fail closed.
        fs::write(dir.join("joint_head.safetensors"), b"stub").unwrap();
        assert!(check_clairic_assets(&source).is_err());
        fs::remove_file(dir.join("joint_head.safetensors")).unwrap();

        // Clean again -> Ok.
        assert!(check_clairic_assets(&source).is_ok());

        // Image processor config parser caps max_pixels at VISION_MAX_PIXELS.
        fs::write(
            dir.join("preprocessor_config.json"),
            r#"{"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2, "size": {"shortest_edge": 65536, "longest_edge": 9000000}}"#,
        )
        .unwrap();
        let proc_cfg = load_clairic_image_processor_config(&dir);
        assert_eq!(proc_cfg.min_pixels, 65_536);
        assert_eq!(
            proc_cfg.max_pixels,
            mlx_clairic::settings::VISION_MAX_PIXELS as i32
        );

        fs::remove_dir_all(&dir).ok();
    }

    /// Gate: the dense load pins the flat K/V format for the embedding's
    /// compute dtype. A 24 x 4 x 256 checkpoint whose embedding emits f16 (a
    /// dense f16 table, or affine f16 scales) gets BF16 K/V — the int8 verify
    /// needs BF16 queries — and a BF16 one (or a K-quant table, which MLX
    /// dequantizes to BF16) gets int8 on Metal. An explicit int8 (load option
    /// or config.json) still wins over f16 compute.
    /// Mutations: pass `DType::BFloat16` to `pin_kv_format` in
    /// `pin_load_kv_format` → red (f16 gives Int8); apply the compute check
    /// to an explicit format → red (explicit int8 gives Bf16).
    #[test]
    fn dense_load_pins_the_kv_format_for_the_compute_dtype() {
        use mlx_core::transformer::KvFormat;
        let gpu = (unsafe { mlx_sys::mlx_metal_is_available() }
            || unsafe { mlx_sys::mlx_cuda_is_available() })
            && unsafe { mlx_sys::mlx_default_device() } == 1;
        let bf16_default = if gpu { KvFormat::Int8 } else { KvFormat::Bf16 };
        let mut raw = json!({
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "intermediate_size": 128
        });
        let table = |dtype: DType| {
            HashMap::from([(
                "embedding.weight".to_string(),
                MxArray::from_float32(&[0.0f32; 16], &[8, 2])
                    .unwrap()
                    .astype(dtype)
                    .unwrap(),
            )])
        };
        let affine = |scales: DType| {
            HashMap::from([
                (
                    "embedding.weight".to_string(),
                    MxArray::from_uint32(&[0u32; 16], &[8, 2]).unwrap(),
                ),
                (
                    "embedding.scales".to_string(),
                    MxArray::from_float32(&[1.0f32; 16], &[8, 2])
                        .unwrap()
                        .astype(scales)
                        .unwrap(),
                ),
            ])
        };
        let pin = |raw: &serde_json::Value,
                   params: &HashMap<String, MxArray>,
                   requested: Option<KvFormat>| {
            let mut config = parse_config(raw).unwrap();
            let format = pin_load_kv_format(&mut config, requested, params);
            assert_eq!(config.kv_format.as_deref(), Some(format.as_str()));
            assert_eq!(config.kv_format(), format);
            format
        };

        assert_eq!(pin(&raw, &table(DType::Float16), None), KvFormat::Bf16);
        assert_eq!(pin(&raw, &affine(DType::Float16), None), KvFormat::Bf16);
        assert_eq!(pin(&raw, &table(DType::Float32), None), KvFormat::Bf16);
        assert_eq!(pin(&raw, &table(DType::BFloat16), None), bf16_default);
        assert_eq!(pin(&raw, &affine(DType::Uint8), None), bf16_default);
        assert_eq!(
            pin(&raw, &table(DType::Float16), Some(KvFormat::Int8)),
            KvFormat::Int8,
            "load option int8 at f16"
        );
        raw["kv_format"] = json!("int8");
        assert_eq!(
            pin(&raw, &table(DType::Float16), None),
            KvFormat::Int8,
            "config.json int8 at f16"
        );
    }

    #[test]
    fn gguf_q8_0_compute_dtype_resolves_to_bf16_and_int8_kv() {
        use mlx_core::models::qwen3_5::persistence_moe::{
            parse_moe_config, settle_compute_dtype, settled_compute_dtype,
        };
        use mlx_core::transformer::KvFormat;

        let gpu = (unsafe { mlx_sys::mlx_metal_is_available() }
            || unsafe { mlx_sys::mlx_cuda_is_available() })
            && unsafe { mlx_sys::mlx_default_device() } == 1;
        let expected_bf16_kv = if gpu { KvFormat::Int8 } else { KvFormat::Bf16 };

        let q8_params = || {
            let scales = MxArray::ones(&[8, 2], Some(DType::Float16)).unwrap();
            let biases = scales.mul_scalar(-128.0).unwrap();
            HashMap::from([
                (
                    "embedding.weight".to_string(),
                    MxArray::zeros(&[8, 16], Some(DType::Uint32)).unwrap(),
                ),
                ("embedding.scales".to_string(), scales),
                ("embedding.biases".to_string(), biases),
                (
                    "final_norm.weight".to_string(),
                    MxArray::ones(&[64], Some(DType::Float32)).unwrap(),
                ),
                (
                    "layers.0.input_layernorm.weight".to_string(),
                    MxArray::ones(&[64], Some(DType::Float32)).unwrap(),
                ),
            ])
        };

        let base_raw = json!({
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "intermediate_size": 128,
            "moe_intermediate_size": 16,
            "num_experts": 2
        });
        let mut gguf_raw = base_raw.clone();
        gguf_raw["qwen35_gguf_gdn_layout"] = json!("tiled");

        // 1. GGUF-sourced Qwen3.5 config with Float16 embedding.scales -> BFloat16 + Int8 KV.
        let mut gguf_cfg = parse_config(&gguf_raw).unwrap();
        assert_eq!(gguf_cfg.qwen35_gguf_gdn_layout.as_deref(), Some("tiled"));
        let params = q8_params();
        let gguf_compute = qwen35_embedding_compute_dtype(&gguf_cfg, &params);
        assert_eq!(gguf_compute, DType::BFloat16);
        assert_eq!(
            KvFormat::default_for_geometry(
                i64::from(gguf_cfg.head_dim),
                i64::from(gguf_cfg.num_heads),
                i64::from(gguf_cfg.num_kv_heads),
                gguf_compute,
            ),
            expected_bf16_kv
        );
        assert_eq!(
            pin_load_kv_format(&mut gguf_cfg, None, &params),
            expected_bf16_kv
        );

        // MoE GGUF with Float32 norms + Float16 embedding.scales agrees across planning and load.
        let dtype_of = |key: &str| params.get(key).and_then(|arr| arr.dtype().ok());
        assert_eq!(settled_compute_dtype(&gguf_raw, &dtype_of), DType::BFloat16);
        let mut gguf_moe_cfg = parse_moe_config(&gguf_raw).unwrap();
        let mut moe_params = q8_params();
        assert_eq!(
            settle_compute_dtype(&gguf_raw, &mut moe_params, &mut gguf_moe_cfg, None).unwrap(),
            expected_bf16_kv
        );

        // 2. Non-GGUF safetensors FP16 config keeps Float16 + Bf16 KV unchanged.
        let mut safetensors_cfg = parse_config(&base_raw).unwrap();
        assert_eq!(safetensors_cfg.qwen35_gguf_gdn_layout, None);
        let st_compute = qwen35_embedding_compute_dtype(&safetensors_cfg, &params);
        assert_eq!(st_compute, DType::Float16);
        assert_eq!(
            pin_load_kv_format(&mut safetensors_cfg, None, &params),
            KvFormat::Bf16
        );
        assert_eq!(settled_compute_dtype(&base_raw, &dtype_of), DType::Float16);
        let mut st_moe_cfg = parse_moe_config(&base_raw).unwrap();
        let mut st_moe_params = q8_params();
        assert_eq!(
            settle_compute_dtype(&base_raw, &mut st_moe_params, &mut st_moe_cfg, None).unwrap(),
            KvFormat::Bf16
        );

        // 3. Weight installation on a GGUF Q8_0 model emits BFloat16 from embedding.forward()
        //    and folds Float32 norms to BFloat16 (matching compute_dtype == BFloat16).
        let mut install_cfg = parse_config(&gguf_raw).unwrap();
        install_cfg.vocab_size = 8;
        install_cfg.num_layers = 1;
        install_cfg.head_dim = 32;
        install_cfg.num_heads = 2;
        install_cfg.num_kv_heads = 2;
        install_cfg.full_attention_interval = 1;
        install_cfg.tie_word_embeddings = true;
        let mut inner = Qwen35Inner::new(install_cfg.clone()).unwrap();
        let mut install_params = q8_params();
        let _ = apply_weights_inner_with_residency(
            &mut inner,
            &mut install_params,
            &install_cfg,
            8,
            32,
            Some(PerLayerMode::Affine),
            &HashMap::new(),
            false,
            None,
            None,
            None,
            false,
        );
        let embedded = inner
            .embedding
            .forward(&MxArray::from_int32(&[0], &[1, 1]).unwrap())
            .unwrap();
        assert_eq!(
            embedded.dtype().unwrap(),
            DType::BFloat16,
            "GGUF Q8_0 embedding.forward() must emit BFloat16 so paged int8 KV adapter succeeds"
        );
        assert_eq!(
            inner.final_norm.weight().dtype().unwrap(),
            DType::BFloat16,
            "GGUF Q8_0 norms must fold to BFloat16"
        );
    }

    #[test]
    fn paged_config_reads_root_options_without_losing_absence() {
        let mut raw = json!({
            "text_config": {
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "intermediate_size": 128,
                "num_experts": 2,
                "paged_cache_memory_mb": 999,
                "paged_block_size": 999
            }
        });
        let absent = parse_config(&raw).unwrap();
        assert_eq!(absent.paged_cache_memory_mb, None);
        assert_eq!(absent.paged_block_size, None);
        raw["paged_cache_memory_mb"] = json!(4294967360_u64);
        raw["paged_block_size"] = json!(-1);
        raw["pagedBlockSize"] = json!(32);
        raw["use_block_paged_cache"] = json!(false);
        let config = parse_config(&raw).unwrap();
        assert_eq!(config.paged_cache_memory_mb, Some(64));
        assert_eq!(config.paged_block_size, None);
    }

    fn packed_projection(rows: i64, weight_cols: i64) -> (MxArray, MxArray, MxArray) {
        (
            MxArray::zeros(&[rows, weight_cols], Some(DType::Uint32)).unwrap(),
            MxArray::zeros(&[rows, 2], Some(DType::Int8)).unwrap(),
            MxArray::zeros(&[rows, 1], Some(DType::Float16)).unwrap(),
        )
    }

    #[test]
    fn split_gdn_projections_with_different_packed_layouts_stay_split() {
        let prefix = "layers.0.linear_attn";
        let mut params = HashMap::new();
        let (qkv_w, qkv_s, qkv_b) = packed_projection(6, 4);
        let (z_w, z_s, z_b) = packed_projection(2, 5);
        params.insert(format!("{prefix}.in_proj_qkv.weight"), qkv_w);
        params.insert(format!("{prefix}.in_proj_qkv.scales"), qkv_s);
        params.insert(format!("{prefix}.in_proj_qkv.biases"), qkv_b);
        params.insert(format!("{prefix}.in_proj_z.weight"), z_w);
        params.insert(format!("{prefix}.in_proj_z.scales"), z_s);
        params.insert(format!("{prefix}.in_proj_z.biases"), z_b);

        merge_split_projections(&mut params, &HashMap::new()).unwrap();

        assert!(params.contains_key(&format!("{prefix}.in_proj_qkv.weight")));
        assert!(params.contains_key(&format!("{prefix}.in_proj_z.weight")));
        assert!(!params.contains_key(&format!("{prefix}.in_proj_qkvz.weight")));
    }

    #[test]
    fn split_gdn_projections_with_matching_packed_layouts_are_merged() {
        let prefix = "layers.0.linear_attn";
        let mut params = HashMap::new();
        let (qkv_w, qkv_s, qkv_b) = packed_projection(6, 4);
        let (z_w, z_s, z_b) = packed_projection(2, 4);
        params.insert(format!("{prefix}.in_proj_qkv.weight"), qkv_w);
        params.insert(format!("{prefix}.in_proj_qkv.scales"), qkv_s);
        params.insert(format!("{prefix}.in_proj_qkv.biases"), qkv_b);
        params.insert(format!("{prefix}.in_proj_z.weight"), z_w);
        params.insert(format!("{prefix}.in_proj_z.scales"), z_s);
        params.insert(format!("{prefix}.in_proj_z.biases"), z_b);

        merge_split_projections(&mut params, &HashMap::new()).unwrap();

        let merged = params
            .get(&format!("{prefix}.in_proj_qkvz.weight"))
            .expect("compatible packed projections must merge");
        assert_eq!(merged.shape().unwrap().as_ref(), &[8, 4]);
        assert!(!params.contains_key(&format!("{prefix}.in_proj_qkv.weight")));
        assert!(!params.contains_key(&format!("{prefix}.in_proj_z.weight")));
    }

    #[test]
    fn matching_split_buffers_with_different_declared_profiles_stay_split() {
        let prefix = "layers.0.linear_attn";
        let qkv_prefix = format!("{prefix}.in_proj_qkv");
        let z_prefix = format!("{prefix}.in_proj_z");
        let mut params = HashMap::new();
        let (qkv_w, qkv_s, qkv_b) = packed_projection(6, 4);
        let (z_w, z_s, z_b) = packed_projection(2, 4);
        params.insert(format!("{qkv_prefix}.weight"), qkv_w);
        params.insert(format!("{qkv_prefix}.scales"), qkv_s);
        params.insert(format!("{qkv_prefix}.biases"), qkv_b);
        params.insert(format!("{z_prefix}.weight"), z_w);
        params.insert(format!("{z_prefix}.scales"), z_s);
        params.insert(format!("{z_prefix}.biases"), z_b);

        let q4k = PerLayerQuant {
            bits: 4,
            group_size: 32,
            mode: PerLayerMode::Q4K,
            input_amax: None,
            layout: Default::default(),
        };
        let q5k = PerLayerQuant {
            bits: 5,
            mode: PerLayerMode::Q5K,
            ..q4k
        };
        let profiles = HashMap::from([(qkv_prefix.clone(), q4k), (z_prefix.clone(), q5k)]);

        merge_split_projections(&mut params, &profiles).unwrap();

        assert!(params.contains_key(&format!("{qkv_prefix}.weight")));
        assert!(params.contains_key(&format!("{z_prefix}.weight")));
        assert!(!params.contains_key(&format!("{prefix}.in_proj_qkvz.weight")));
    }

    #[test]
    fn mixed_q4k_dense_split_gdn_projections_install_without_dense_dequant() {
        let label = "mixed_q4k_dense_split_gdn_projections_install_without_dense_dequant";
        let cfg = no_mtp_layer_cfg();
        let mut inner = match Qwen35Inner::new(cfg.clone()) {
            Ok(inner) => inner,
            Err(error) => {
                let message = error.reason.to_string();
                if message.contains("Metal")
                    || message.contains("device")
                    || message.contains("LayerKVPool")
                {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {message}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {message}");
            }
        };

        let dense_bf16 = |rows: i64, cols: i64| {
            MxArray::from_float32(&vec![0.01; (rows * cols) as usize], &[rows, cols])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap()
        };
        let insert_q4k = |params: &mut HashMap<String, MxArray>, prefix: &str, rows: i64| {
            params.insert(
                format!("{prefix}.weight"),
                MxArray::from_uint32(&vec![0; (rows * 4) as usize], &[rows, 4]).unwrap(),
            );
            params.insert(
                format!("{prefix}.scales"),
                MxArray::from_float32(&vec![1.0; (rows * 2) as usize], &[rows, 2])
                    .unwrap()
                    .astype(DType::Uint8)
                    .unwrap(),
            );
            params.insert(
                format!("{prefix}.biases"),
                MxArray::from_float16(
                    &vec![half::f16::from_f32(0.5).to_bits(); rows as usize],
                    &[rows, 1],
                )
                .unwrap(),
            );
        };

        let prefix = "layers.0.linear_attn";
        let qkv_prefix = format!("{prefix}.in_proj_qkv");
        let z_prefix = format!("{prefix}.in_proj_z");
        let b_prefix = format!("{prefix}.in_proj_b");
        let a_prefix = format!("{prefix}.in_proj_a");
        let mut params = HashMap::new();
        insert_q4k(&mut params, &qkv_prefix, 128);
        params.insert(format!("{z_prefix}.weight"), dense_bf16(64, 64));
        insert_q4k(&mut params, &b_prefix, 4);
        params.insert(format!("{a_prefix}.weight"), dense_bf16(4, 64));

        let q4k = PerLayerQuant {
            bits: 4,
            group_size: 32,
            mode: PerLayerMode::Q4K,
            input_amax: None,
            layout: Default::default(),
        };
        let per_layer_quant = HashMap::from([(qkv_prefix, q4k), (b_prefix, q4k)]);

        let error = apply_weights_inner(
            &mut inner,
            &params,
            &cfg,
            DEFAULT_QUANT_BITS,
            DEFAULT_QUANT_GROUP_SIZE,
            None,
            &per_layer_quant,
            false,
            None,
        )
        .expect_err("the intentionally partial checkpoint must fail completeness validation");
        assert!(
            error.reason.contains("missing mandatory weights"),
            "mixed split installation must reach the final completeness gate: {}",
            error.reason
        );

        match &inner.layers[0].attn {
            AttentionType::Linear(gdn) => assert_eq!(
                gdn.split_in_proj_quantized_sides(),
                (Some((true, false)), Some((true, false))),
                "each Q4_K half must stay packed while its BF16 peer stays dense"
            ),
            AttentionType::Full(_) => panic!("layer 0 must be a GDN layer"),
        }
    }

    /// A checkpoint may mix K-quant tensors stored in the 64-row tiled layout
    /// (`layout: "t64"`, built tiled as-is) with legacy row-major ones (tiled
    /// at load on Metal). Both end up as the same `q4k@t64` projections with
    /// the same bytes and forwards, and both have their map entries released
    /// once the layer owns them (the `t64` one without a permute).
    #[test]
    fn mixed_t64_and_row_major_q4k_mlp_load_to_identical_tiled_projections() {
        use mlx_core::models::quant_dispatch::{KQuantLayout, kquant_tile_rows};
        use mlx_core::models::quantized_linear::try_build_kquant_quantized_linear_tiled;
        let label = "mixed_t64_and_row_major_q4k_mlp_load_to_identical_tiled_projections";
        let cfg = Qwen3_5Config {
            hidden_size: 256,
            intermediate_size: 256,
            ..no_mtp_layer_cfg()
        };
        let mut inner = match Qwen35Inner::new(cfg.clone()) {
            Ok(inner) => inner,
            Err(error) => {
                let message = error.reason.to_string();
                if message.contains("Metal")
                    || message.contains("device")
                    || message.contains("LayerKVPool")
                {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {message}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {message}");
            }
        };
        let expect_tiled =
            mlx_core::models::quant_dispatch::kquant_mode_tiled_enabled(PerLayerMode::Q4K);

        // A deterministic q4k [256 x 256] group: 32 words, 16 (sc, m) bytes,
        // 2 (d, dmin) halves per row.
        let mut state = 7u32;
        let mut lcg = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        let mut group = |rows: i64| -> (MxArray, MxArray, MxArray) {
            let words: Vec<u32> = (0..rows * 32).map(|_| lcg()).collect();
            let scales: Vec<u8> = (0..rows * 16).map(|_| (lcg() % 48 + 1) as u8).collect();
            let halves = [0x2800u16, 0x2c00, 0x3000, 0x3200];
            let biases: Vec<u16> = (0..rows * 2)
                .map(|_| halves[(lcg() as usize) % halves.len()])
                .collect();
            (
                MxArray::from_uint32(&words, &[rows, 32]).unwrap(),
                MxArray::from_uint8(&scales, &[rows, 16]).unwrap(),
                MxArray::from_float16(&biases, &[rows, 2]).unwrap(),
            )
        };
        let (gate_w, gate_s, gate_b) = group(256);
        let (up_w, up_s, up_b) = group(256);
        let (down_w, down_s, down_b) = group(256);
        let tile = |w: &MxArray, s: &MxArray, b: &MxArray| -> (MxArray, MxArray, MxArray) {
            let t = (
                kquant_tile_rows(w, 4).unwrap(),
                kquant_tile_rows(s, 16).unwrap(),
                kquant_tile_rows(b, 2).unwrap(),
            );
            MxArray::eval_arrays(&[&t.0, &t.1, &t.2]).unwrap();
            t
        };
        let (down_tw, down_ts, down_tb) = tile(&down_w, &down_s, &down_b);

        let p = "layers.0.mlp";
        let mut params = HashMap::new();
        for (name, (w, s, b)) in [
            ("gate_proj", (&gate_w, &gate_s, &gate_b)),
            ("up_proj", (&up_w, &up_s, &up_b)),
            // down_proj is what the converter writes under the marker.
            ("down_proj", (&down_tw, &down_ts, &down_tb)),
        ] {
            params.insert(format!("{p}.{name}.weight"), w.clone());
            params.insert(format!("{p}.{name}.scales"), s.clone());
            params.insert(format!("{p}.{name}.biases"), b.clone());
        }
        let q4k = PerLayerQuant {
            bits: 4,
            group_size: 32,
            mode: PerLayerMode::Q4K,
            input_amax: None,
            layout: KQuantLayout::RowMajor,
        };
        let per_layer_quant = HashMap::from([
            (format!("{p}.gate_proj"), q4k),
            (format!("{p}.up_proj"), q4k),
            (
                format!("{p}.down_proj"),
                q4k.with_layout(KQuantLayout::Tiled64),
            ),
        ]);

        let mut live = params.clone();
        let error = apply_weights_inner_with_residency(
            &mut inner,
            &mut live,
            &cfg,
            DEFAULT_QUANT_BITS,
            DEFAULT_QUANT_GROUP_SIZE,
            Some(PerLayerMode::Q4K),
            &per_layer_quant,
            false,
            None,
            None,
            None,
            false,
        )
        .expect_err("the intentionally partial checkpoint must fail completeness validation");
        assert!(
            error.reason.contains("missing mandatory weights"),
            "must reach the final completeness gate: {}",
            error.reason
        );
        // Release bookkeeping: the merged gate/up sources (and on Metal their
        // load-time-tiled originals) and the on-disk-tiled down_proj entries
        // are dropped from the map on every host (the model owns evaluated
        // copies).
        assert!(!live.contains_key(&format!("{p}.gate_proj.weight")));
        assert!(!live.contains_key(&format!("{p}.up_proj.weight")));
        assert!(!live.contains_key(&format!("{p}.down_proj.weight")));

        let MLPType::Dense(MLPVariant::Quantized {
            gate_proj,
            up_proj,
            down_proj,
            ..
        }) = &inner.layers[0].mlp
        else {
            panic!("layer 0 MLP must be quantized");
        };
        let bits_of = |a: &MxArray| -> Vec<u32> {
            a.eval();
            a.astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };
        // The marker tensor is tiled on every host (the bytes already are);
        // the row-major ones are tiled on Metal and CUDA and stay row-major on CPU.
        assert!(down_proj.is_kquant_tiled());
        assert_eq!(down_proj.mode(), "q4k@t64");
        assert_eq!(bits_of(down_proj.get_weight()), bits_of(&down_tw));
        assert_eq!(gate_proj.is_kquant_tiled(), expect_tiled);
        assert_eq!(up_proj.is_kquant_tiled(), expect_tiled);
        if expect_tiled {
            let (up_tw, _, _) = tile(&up_w, &up_s, &up_b);
            assert_eq!(bits_of(up_proj.get_weight()), bits_of(&up_tw));
        }

        // Same forward as a reference built from the row-major bytes with
        // the load-time tile, for M in {1, 8, 64}.
        let reference_params = HashMap::from([
            ("r.weight".to_string(), down_w.clone()),
            ("r.scales".to_string(), down_s.clone()),
            ("r.biases".to_string(), down_b.clone()),
        ]);
        let reference = try_build_kquant_quantized_linear_tiled(
            &reference_params,
            "r",
            PerLayerMode::Q4K,
            KQuantLayout::RowMajor,
            "test",
            &mut Vec::new(),
        )
        .unwrap()
        .unwrap();
        for m in [1i64, 8, 64] {
            let x: Vec<f32> = (0..(m * 256) as usize)
                .map(|i| ((i * 2654435761usize) % 1000) as f32 / 500.0 - 1.0)
                .collect();
            let x = MxArray::from_float32(&x, &[1, m, 256])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            assert_eq!(
                bits_of(&down_proj.forward(&x).unwrap()),
                bits_of(&reference.forward(&x).unwrap()),
                "M={m}: on-disk tiled down_proj must match the load-time-tiled reference"
            );
        }
    }

    /// On Metal every bf16-companion MLX affine 4/64 and 8/64 projection of
    /// the Qwen3.5-4B widths (`[6144+, 1536]`) loads as `a4g64@t64` /
    /// `a8g64@t64` (its row-major sources released from the map), while f16
    /// companions, a calibrated activation-fp8 site and a projection under
    /// the affine shape rule (`down_proj`, `out_proj`: N = 1536) keep MLX's
    /// `affine` route; the GDN `in_proj_ba` (96 rows here) pads to whole
    /// tiles so it still merges with the tiled `in_proj_qkvz`; the full
    /// attention layer's gated `q_proj` (`[6144, 1536]`, head_dim 128) tiles
    /// and still merges its q/gate block.
    #[test]
    fn affine_bf16_projections_load_tiled_and_calibrated_or_f16_sites_stay_affine() {
        let label = "affine_bf16_projections_load_tiled_and_calibrated_or_f16_sites_stay_affine";
        let cfg = Qwen3_5Config {
            hidden_size: 1536,
            intermediate_size: 6144,
            num_heads: 24,
            num_kv_heads: 2,
            head_dim: 128,
            linear_num_key_heads: 16,
            linear_key_head_dim: 128,
            linear_num_value_heads: 48,
            linear_value_head_dim: 128,
            ..no_mtp_layer_cfg()
        };
        let mut inner = match Qwen35Inner::new(cfg.clone()) {
            Ok(inner) => inner,
            Err(error) => {
                let message = error.reason.to_string();
                if message.contains("Metal")
                    || message.contains("device")
                    || message.contains("LayerKVPool")
                {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {message}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {message}");
            }
        };
        // SAFETY: nullary predicate that catches internally.
        let metal = unsafe { mlx_sys::mlx_metal_is_available() };
        let tiled = |mode: &str| -> String {
            if metal {
                format!("{mode}@t64")
            } else {
                "affine".to_string()
            }
        };

        // A deterministic affine [rows x k] group at `bits`/64 with companions
        // of `dtype` (bf16 as `mlx convert` writes, f16 as a GGUF import).
        let mut state = 11u32;
        let mut lcg = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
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
        // GDN at this config: key_dim 2048, value_dim 6144 -> qkvz 16384
        // rows, ba 96 rows, out_proj [1536, 6144] (N under the shape rule).
        let mut params = HashMap::new();
        for layer in 0..2 {
            let p = format!("layers.{layer}");
            insert(
                &mut params,
                &format!("{p}.linear_attn.in_proj_qkvz"),
                16384,
                1536,
                4,
                DType::BFloat16,
            );
            insert(
                &mut params,
                &format!("{p}.linear_attn.in_proj_ba"),
                96,
                1536,
                4,
                DType::BFloat16,
            );
            insert(
                &mut params,
                &format!("{p}.linear_attn.out_proj"),
                1536,
                6144,
                4,
                DType::BFloat16,
            );
            insert(
                &mut params,
                &format!("{p}.mlp.gate_proj"),
                6144,
                1536,
                4,
                DType::BFloat16,
            );
        }
        // Full attention (layer 3): gated q_proj [2 * 24 * 128, 1536].
        insert(
            &mut params,
            "layers.3.self_attn.q_proj",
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
        insert(
            &mut params,
            "layers.1.mlp.up_proj",
            6144,
            1536,
            4,
            DType::BFloat16,
        );
        insert(
            &mut params,
            "layers.1.mlp.down_proj",
            1536,
            6144,
            4,
            DType::BFloat16,
        );
        let affine = |bits: i32, input_amax: Option<f32>| PerLayerQuant {
            bits,
            group_size: 64,
            mode: PerLayerMode::Affine,
            input_amax,
            layout: Default::default(),
        };
        let per_layer_quant = HashMap::from([
            ("layers.0.mlp.up_proj".to_string(), affine(8, None)),
            // A calibrated activation-fp8 site (the nvidia recipe's
            // `input_amax`): MLX's route honours it, the contract cannot.
            (
                "layers.1.linear_attn.in_proj_qkvz".to_string(),
                affine(4, Some(3.5)),
            ),
        ]);

        let mut live = params.clone();
        let error = apply_weights_inner_with_residency(
            &mut inner,
            &mut live,
            &cfg,
            4,
            64,
            Some(PerLayerMode::Affine),
            &per_layer_quant,
            false,
            None,
            None,
            None,
            false,
        )
        .expect_err("the intentionally partial checkpoint must fail completeness validation");
        assert!(
            error.reason.contains("missing mandatory weights"),
            "must reach the final completeness gate: {}",
            error.reason
        );

        // Release bookkeeping: tiled sources leave the map (Metal only); the
        // untiled ones stay for the materialization pass.
        assert_eq!(live.contains_key("layers.0.mlp.gate_proj.weight"), !metal);
        assert_eq!(live.contains_key("layers.0.mlp.up_proj.weight"), !metal);
        assert!(live.contains_key("layers.0.mlp.down_proj.weight"));
        assert!(live.contains_key("layers.0.linear_attn.out_proj.weight"));
        assert!(live.contains_key("layers.1.linear_attn.in_proj_qkvz.weight"));

        for (layer, decoder) in inner.layers.iter().enumerate().take(2) {
            let MLPType::Dense(MLPVariant::Quantized {
                gate_proj,
                up_proj,
                down_proj,
                ..
            }) = &decoder.mlp
            else {
                panic!("layer {layer} MLP must be quantized");
            };
            assert_eq!(gate_proj.mode(), tiled("a4g64"), "layer {layer} gate_proj");
            if layer == 0 {
                assert_eq!(up_proj.mode(), tiled("a8g64"), "8/64 tiles into a8g64");
                assert_eq!(
                    down_proj.mode(),
                    "affine",
                    "f16 companions keep MLX's route"
                );
                assert_eq!(
                    down_proj.get_scales().dtype().unwrap(),
                    DType::Float32,
                    "f16 companions are still hoisted to f32"
                );
            } else {
                assert_eq!(up_proj.mode(), tiled("a4g64"));
                assert_eq!(
                    down_proj.mode(),
                    "affine",
                    "[1536, 6144] is under the affine shape rule"
                );
            }
            let AttentionType::Linear(gdn) = &inner.layers[layer].attn else {
                panic!("layer {layer} must be a GDN layer");
            };
            let (qkvz, ba, merged) = gdn.in_proj_modes();
            if layer == 0 {
                // qkvz tiles; the 96-row ba pads to 128 rows and tiles so the
                // merge still happens, as one tiled projection.
                assert_eq!(qkvz.as_deref(), Some(tiled("a4g64").as_str()));
                assert_eq!(ba.as_deref(), Some(tiled("a4g64").as_str()));
                assert_eq!(merged.as_deref(), Some(tiled("a4g64").as_str()));
            } else {
                assert_eq!(
                    qkvz.as_deref(),
                    Some("affine"),
                    "calibrated site stays affine"
                );
                assert_eq!(ba.as_deref(), Some("affine"));
                // `concat_rows` refuses halves with unequal `input_amax`, as
                // before this route existed.
                assert_eq!(merged, None);
            }
            assert!(
                gdn.out_proj_mode().is_some_and(|m| m == "affine"),
                "[1536, 6144] is under the affine shape rule"
            );
        }

        let AttentionType::Full(attn) = &inner.layers[3].attn else {
            panic!("layer 3 must be a full-attention layer");
        };
        let (q_mode, q_block) = attn.q_proj_mode_and_block();
        assert_eq!(q_mode.as_deref(), Some(tiled("a4g64").as_str()));
        assert!(
            q_block,
            "the tiled affine q_proj must merge its q/gate block like the row-major one"
        );

        // The tiled MLP computes what the row-major arrays compute.
        if metal {
            let reference = |name: &str, bits: i32| {
                try_build_quantized_linear(&params, name, 64, bits).unwrap()
            };
            let MLPType::Dense(MLPVariant::Quantized {
                gate_proj, up_proj, ..
            }) = &inner.layers[0].mlp
            else {
                unreachable!()
            };
            for (ql, name, bits) in [
                (gate_proj, "layers.0.mlp.gate_proj", 4),
                (up_proj, "layers.0.mlp.up_proj", 8),
            ] {
                let row_major = reference(name, bits);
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

    #[test]
    fn packed_qwen_embedding_fallback_is_explicit_truthy_and_default_on() {
        for value in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some("off"),
        ] {
            assert!(
                packed_qwen_embedding_enabled_from_env(value),
                "{value:?} must keep the packed embedding path enabled"
            );
        }

        for value in [
            Some("1"),
            Some("true"),
            Some("TRUE"),
            Some(" yes "),
            Some("On"),
        ] {
            assert!(
                !packed_qwen_embedding_enabled_from_env(value),
                "{value:?} must force the exact legacy full-dequant load path"
            );
        }
    }

    #[test]
    fn packed_qwen_embedding_covers_sub_byte_affine_and_native_k_iq() {
        for bits in [2, 3, 4, 5, 6] {
            assert!(
                should_load_packed_qwen_embedding(PerLayerMode::Affine, bits, None),
                "{bits}-bit affine embeddings should stay packed"
            );
        }
        assert!(
            !should_load_packed_qwen_embedding(PerLayerMode::Affine, 8, None),
            "8-bit tied heads should use the measured dense path"
        );
        assert!(
            !should_load_packed_qwen_embedding(PerLayerMode::Mxfp4, 4, None),
            "unmeasured non-K/IQ packing modes should stay on the dense path"
        );
        for (mode, bits) in [
            (PerLayerMode::Q3K, 3),
            (PerLayerMode::Q4K, 4),
            (PerLayerMode::Q5K, 5),
            (PerLayerMode::Q6K, 6),
            (PerLayerMode::IQ4NL, 4),
            (PerLayerMode::IQ4XS, 4),
            (PerLayerMode::IQ3S, 3),
            (PerLayerMode::IQ3S, 8),
        ] {
            assert!(
                should_load_packed_qwen_embedding(mode, bits, None),
                "native {mode:?} embeddings must stay packed"
            );
        }
        assert!(
            !should_load_packed_qwen_embedding(PerLayerMode::Sym8, 8, None),
            "sym8 has a separate non-MLX packing contract"
        );
        assert!(
            !should_load_packed_qwen_embedding(PerLayerMode::Fp8E4m3, 8, None),
            "plain E4M3 reconstructs through a separate backend"
        );
        assert!(
            !should_load_packed_qwen_embedding(PerLayerMode::Q4K, 4, Some("1")),
            "the fallback must disable the exact Q4_K embedding route"
        );
    }

    fn qwen36_27b_mtp_config_json() -> Value {
        json!({
            "model_type": "qwen3_5",
            "text_config": {
                "vocab_size": 248320,
                "hidden_size": 5120,
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "num_hidden_layers": 64,
                "intermediate_size": 17408,
                "head_dim": 256,
                "max_position_embeddings": 262144,
                "full_attention_interval": 4,
                "mtp_num_hidden_layers": 1
            }
        })
    }

    /// An absent pool size stays absent (the memory plan sizes the pool);
    /// an explicit one stays the ceiling the plan checks.
    #[test]
    fn dense_mtp_paged_budget_absence_and_explicit_size_parse() {
        let mut raw = qwen36_27b_mtp_config_json();
        let config = parse_config(&raw).expect("Qwen3.6-27B config must parse");
        assert_eq!(config.n_mtp_layers, 1, "fixture must exercise dense MTP");
        assert_eq!(config.paged_cache_memory_mb, None);

        raw["paged_cache_memory_mb"] = json!(2_048);
        let config = parse_config(&raw).expect("Qwen3.6-27B config must parse");
        assert_eq!(config.n_mtp_layers, 1);
        assert_eq!(config.paged_cache_memory_mb, Some(2_048));
    }

    #[test]
    fn mtp_sidecar_candidates_match_mtplx_order() {
        let raw = json!({
            "mlx_lm_extra_tensors": {
                "mtp_file": "custom/mtp-sidecar.safetensors"
            }
        });
        let candidates = mtp_sidecar_candidates(Path::new("/models/qwen"), &raw);
        assert_eq!(
            candidates[0],
            PathBuf::from("/models/qwen/custom/mtp-sidecar.safetensors")
        );
        assert_eq!(candidates[1], PathBuf::from("/models/qwen/mtp.safetensors"));
        assert_eq!(
            candidates[2],
            PathBuf::from("/models/qwen/mtp/weights.safetensors")
        );
        assert_eq!(
            candidates[3],
            PathBuf::from("/models/qwen/model-mtp.safetensors")
        );
    }

    #[test]
    fn normalize_mtp_sidecar_keys_to_runtime_prefix() {
        assert_eq!(
            normalize_mtp_weight_key("mtp.layers.0.mlp.up_proj.weight").as_deref(),
            Some("mtp.layers.0.mlp.up_proj.weight")
        );
        assert_eq!(
            normalize_mtp_weight_key("language_model.mtp.norm.weight").as_deref(),
            Some("mtp.norm.weight")
        );
        assert_eq!(
            normalize_mtp_weight_key("model.language_model.mtp.fc.weight").as_deref(),
            Some("mtp.fc.weight")
        );
        // Triple-wrap (raw, un-converted HF VLM checkpoint with inline MTP):
        // the longest `model.language_model.model.` prefix must be stripped
        // first so the key is NOT silently dropped.
        assert_eq!(
            normalize_mtp_weight_key("model.language_model.model.mtp.fc.weight").as_deref(),
            Some("mtp.fc.weight")
        );
        assert_eq!(
            normalize_mtp_weight_key("language_model.lm_head.weight"),
            None
        );
    }

    #[test]
    fn mtplx_cyankiwi_quant_metadata_targets_layer_linears_only() {
        let raw = json!({
            "mtplx_mtp_quantization": {
                "prequantized": true,
                "policy": "cyankiwi",
                "bits": 4,
                "group_size": 32,
                "mode": "affine"
            }
        });
        let mut overrides = HashMap::new();
        augment_mtplx_mtp_quantization(&raw, 1, &mut overrides)
            .expect("valid cyankiwi MTP metadata");

        assert!(!overrides.contains_key("mtp.fc"));
        assert_eq!(overrides.len(), 7);
        let q_proj = overrides
            .get("mtp.layers.0.self_attn.q_proj")
            .expect("q_proj override");
        assert_eq!(q_proj.bits, 4);
        assert_eq!(q_proj.group_size, 32);
        assert_eq!(q_proj.mode, PerLayerMode::Affine);
        assert!(overrides.contains_key("mtp.layers.0.mlp.down_proj"));
    }

    #[test]
    fn mtplx_all_quant_metadata_includes_fc() {
        let raw = json!({
            "mtplx_mtp_quantization": {
                "prequantized": true,
                "policy": "all",
                "bits": 4,
                "group_size": 64,
                "mode": "affine"
            }
        });
        let mut overrides = HashMap::new();
        augment_mtplx_mtp_quantization(&raw, 1, &mut overrides)
            .expect("valid all-policy MTP metadata");

        assert!(overrides.contains_key("mtp.fc"));
        assert_eq!(overrides.len(), 8);
    }

    #[test]
    fn mtplx_top_level_mode_is_absence_compatible_but_explicit_bad_values_reject() {
        let legacy = json!({
            "mtplx_mtp_quantization": {
                "prequantized": true,
                "bits": 4,
                "group_size": 32
            }
        });
        let (_, legacy_plq) = mtplx_mtp_quant(&legacy)
            .expect("absent mode must remain legacy-compatible")
            .expect("prequantized block");
        assert_eq!(legacy_plq.mode, PerLayerMode::Affine);

        for bad_mode in [json!("nvpf4"), json!(7)] {
            let raw = json!({
                "mtplx_mtp_quantization": {
                    "prequantized": true,
                    "bits": 4,
                    "group_size": 32,
                    "mode": bad_mode
                }
            });
            let err = mtplx_mtp_quant(&raw).unwrap_err();
            let message = err.reason.to_string();
            assert!(message.contains("MTP quantization mode"), "{message}");
        }

        let fp8 = json!({
            "mtplx_mtp_quantization": {
                "prequantized": true,
                "bits": 8,
                "group_size": null,
                "mode": "fp8_e4m3"
            }
        });
        let err = mtplx_mtp_quant(&fp8).unwrap_err();
        assert!(err.reason.contains("not supported"), "{}", err.reason);
        assert!(err.reason.contains("BF16"), "{}", err.reason);

        for malformed in [
            json!({"mtplx_mtp_quantization": "affine"}),
            json!({"mtplx_mtp_quantization": {"prequantized": "yes"}}),
            json!({"mtplx_mtp_quantization": {"prequantized": true, "bits": "4"}}),
            json!({"mtplx_mtp_quantization": {"prequantized": true, "bits": 4, "group_size": 0}}),
            json!({"mtplx_mtp_quantization": {"prequantized": true, "policy": 7}}),
            json!({"mtplx_mtp_quantization": {"prequantized": true, "policy": "mystery"}}),
            json!({"mtplx_mtp_quantization": {"prequantized": true, "mode": "mxfp8", "bits": 4, "group_size": 32}}),
        ] {
            assert!(
                mtplx_mtp_quant(&malformed).is_err(),
                "malformed MTP metadata must reject: {malformed}"
            );
        }
    }

    #[test]
    fn mtplx_draft_lm_head_explicit_bad_mode_rejects_instead_of_inheriting() {
        for bad_mode in [json!("mxfp88"), json!({"not": "a string"})] {
            let raw = json!({
                "mtplx_mtp_quantization": {
                    "prequantized": true,
                    "bits": 4,
                    "group_size": 32,
                    "mode": "affine",
                    "draft_lm_head": {
                        "bits": 4,
                        "group_size": 32,
                        "mode": bad_mode
                    }
                }
            });
            let mut overrides = HashMap::new();
            let err = augment_mtplx_mtp_quantization(&raw, 1, &mut overrides).unwrap_err();
            let message = err.reason.to_string();
            assert!(message.contains("draft_lm_head.mode"), "{message}");
        }

        let inherited = json!({
            "mtplx_mtp_quantization": {
                "prequantized": true,
                "bits": 4,
                "group_size": 32,
                "mode": "mxfp4",
                "draft_lm_head": {"bits": 4, "group_size": 32}
            }
        });
        let mut overrides = HashMap::new();
        augment_mtplx_mtp_quantization(&inherited, 1, &mut overrides)
            .expect("absent draft mode must inherit the top-level MTP mode");
        assert_eq!(overrides["mtp_draft_lm_head"].mode, PerLayerMode::Mxfp4);

        let bad_prefix = json!({
            "mtplx_mtp_quantization": {
                "prequantized": true,
                "bits": 4,
                "group_size": 32,
                "mode": "affine",
                "draft_lm_head": {"bits": 4, "group_size": 32, "prefix": 9}
            }
        });
        assert!(augment_mtplx_mtp_quantization(&bad_prefix, 1, &mut HashMap::new()).is_err());
    }

    /// A MoE-flavored MTP layer augments the per-layer-quant table with the
    /// MoE MLP linear set (experts, router gate, shared expert + gate) in
    /// addition to the shared attention projections — all at the uniform PLQ
    /// from the `mtplx_mtp_quantization` block.
    #[test]
    fn mtplx_all_quant_metadata_moe_flavor_includes_expert_and_gate_linears() {
        use mlx_core::models::mtp_drafter::MTP_MOE_LAYER_LINEAR_SUFFIXES;
        let raw = json!({
            "mtplx_mtp_quantization": {
                "prequantized": true,
                "policy": "all",
                "bits": 4,
                "group_size": 32,
                "mode": "affine"
            }
        });
        let mut overrides = HashMap::new();
        augment_mtplx_mtp_quantization_with_suffixes(
            &raw,
            1,
            &MTP_MOE_LAYER_LINEAR_SUFFIXES,
            &mut overrides,
        )
        .expect("valid MoE MTP metadata");

        let expect_plq = PerLayerQuant {
            bits: 4,
            group_size: 32,
            mode: PerLayerMode::Affine,
            input_amax: None,
            layout: Default::default(),
        };
        for key in [
            "mtp.layers.0.self_attn.o_proj",
            "mtp.layers.0.mlp.switch_mlp.gate_proj",
            "mtp.layers.0.mlp.switch_mlp.up_proj",
            "mtp.layers.0.mlp.switch_mlp.down_proj",
            "mtp.layers.0.mlp.gate",
            "mtp.layers.0.mlp.shared_expert.gate_proj",
            "mtp.layers.0.mlp.shared_expert.up_proj",
            "mtp.layers.0.mlp.shared_expert.down_proj",
            "mtp.layers.0.mlp.shared_expert_gate",
        ] {
            assert_eq!(
                overrides.get(key).copied(),
                Some(expect_plq),
                "missing/incorrect PLQ for MoE MTP linear {key}",
            );
        }
        // `mtp.fc` under policy "all".
        assert_eq!(overrides.get("mtp.fc").copied(), Some(expect_plq));
        // 12 per-layer linears (4 attn + 8 MoE MLP) + mtp.fc = 13.
        assert_eq!(overrides.len(), 13);
        // The router gate is recorded at the uniform 4-bit PLQ, NOT a separate
        // 8-bit gate gate-default — this is what makes the single-PLQ sidecar
        // block sufficient for produce + reload.
        assert_eq!(overrides.get("mtp.layers.0.mlp.gate").unwrap().bits, 4);
    }

    /// A DENSE-flavored MoE MTP layer (sparse step / mlp_only_layers makes the
    /// pinned fa_idx a dense layer) must use the DENSE suffix list: no
    /// `switch_mlp.*`/`mlp.gate`/`shared_expert.*` entries, just attention +
    /// dense MLP — matching what its `apply_weights`/`get_parameters` emit.
    #[test]
    fn mtplx_quant_metadata_dense_flavored_moe_uses_dense_suffixes() {
        let raw = json!({
            "mtplx_mtp_quantization": {
                "prequantized": true,
                "policy": "all",
                "bits": 4,
                "group_size": 32,
                "mode": "affine"
            }
        });
        let mut overrides = HashMap::new();
        // Dense-flavored MoE MTP passes the dense suffix list.
        augment_mtplx_mtp_quantization_with_suffixes(
            &raw,
            1,
            &MTP_LAYER_LINEAR_SUFFIXES,
            &mut overrides,
        )
        .expect("valid dense-flavored MTP metadata");
        assert!(overrides.contains_key("mtp.layers.0.mlp.gate_proj"));
        assert!(overrides.contains_key("mtp.layers.0.mlp.down_proj"));
        assert!(!overrides.contains_key("mtp.layers.0.mlp.switch_mlp.gate_proj"));
        assert!(!overrides.contains_key("mtp.layers.0.mlp.gate"));
        assert!(!overrides.contains_key("mtp.layers.0.mlp.shared_expert.gate_proj"));
        // 7 dense per-layer linears + mtp.fc.
        assert_eq!(overrides.len(), 8);
    }

    /// Config with `n_mtp_layers = 0` so the MTP completeness gate
    /// only exercises the top-level norms + the `mtp.fc` guard (the
    /// per-layer linear loop is empty), keeping the fixture tiny.
    fn no_mtp_layer_cfg() -> Qwen3_5Config {
        Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: 1024,
            hidden_size: 64,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 128,
            rms_norm_eps: 1e-6,
            head_dim: 16,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 1024,
            pad_token_id: 0,
            eos_token_id: 0,
            bos_token_id: 0,
            linear_num_value_heads: 4,
            linear_num_key_heads: 2,
            linear_key_head_dim: 16,
            linear_value_head_dim: 16,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 4,
            partial_rotary_factor: 0.25,
            rope_theta: 100_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
        }
    }

    /// A saved dense-MTP checkpoint must round-trip its MTP layer count.
    /// `parse_config` reads the count ONLY from the HF-convention keys
    /// (`mtp_num_hidden_layers` / `num_nextn_predict_layers`) and ignores the
    /// serde field name `n_mtp_layers`, so `save_model_sync` must inject the
    /// HF key into config.json (mirroring the MoE saver) — without it a
    /// reloaded checkpoint comes back with `n_mtp_layers = 0` and its MTP
    /// head is silently dropped.
    #[test]
    fn save_model_sync_round_trips_mtp_layer_count() {
        let label = "save_model_sync_round_trips_mtp_layer_count";
        let cfg = Qwen3_5Config {
            n_mtp_layers: 1,
            ..no_mtp_layer_cfg()
        };

        let mut inner = match Qwen35Inner::new(cfg) {
            Ok(inner) => inner,
            Err(err) => {
                let msg = err.reason.to_string();
                // Random-init construction needs MLX ops; skip cleanly when
                // the GPU/device is unavailable (CI without Metal).
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {msg}");
            }
        };
        // A random-init MTP head's weights ARE its loaded weights (same
        // rationale as `create_random_qwen35_moe_checkpoint_sync`); the saver
        // only serializes the `mtp.*` tensors when this flag is set.
        inner.mtp_weights_loaded = true;

        let ckpt_dir = std::env::temp_dir().join(format!(
            "mlx-qwen35-dense-mtp-roundtrip-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock before UNIX_EPOCH")
                .as_nanos()
        ));
        struct DirCleanup(std::path::PathBuf);
        impl Drop for DirCleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = DirCleanup(ckpt_dir.clone());
        let ckpt_path = ckpt_dir
            .to_str()
            .expect("temp checkpoint path is not valid UTF-8")
            .to_string();

        inner
            .save_model_sync(&ckpt_path)
            .unwrap_or_else(|err| panic!("save_model_sync failed in {label}: {}", err.reason));

        let config_json = std::fs::read_to_string(ckpt_dir.join("config.json"))
            .expect("saved config.json must be readable");
        let raw: Value = serde_json::from_str(&config_json).expect("saved config.json is JSON");
        assert_eq!(
            raw.get("mtp_num_hidden_layers").and_then(|v| v.as_i64()),
            Some(1),
            "saved config.json must carry the HF-convention MTP key"
        );

        let reparsed = parse_config(&raw).expect("saved config.json must re-parse");
        assert_eq!(
            reparsed.n_mtp_layers, 1,
            "reloaded config must reconstruct the MTP module (n_mtp_layers)"
        );
    }

    /// Persistence-level regression for the tied+quantized lm_head packed
    /// path: a quantized `embedding.*` sidecar must load via
    /// `Embedding::load_quantized_packed`
    /// (packed-resident: `forward()` gather-then-dequants, `as_linear()` runs
    /// `quantized_matmul`) — NOT the legacy `Embedding::load_quantized` (eager
    /// full-table pre-dequant into a dense bf16 `[vocab, hidden]` array). Guards
    /// `apply_weights_inner` directly; the packed-vs-dense
    /// forward/as_linear numerical equivalence itself is already covered by
    /// `mlx_core::nn::embedding::tests::packed_affine_2bit_lookup_byte_identical_to_legacy_dense`
    /// and `packed_affine_as_linear_matches_dense_matmul`.
    #[test]
    fn tied_quantized_embedding_loads_via_packed_path() {
        let label = "tied_quantized_embedding_loads_via_packed_path";
        // Exercise the former exclusions at once: declared
        // MTP module, and VLM checkpoint. The fixture deliberately omits MTP
        // weights, so runtime dispatch must remain gated by `has_mtp_weights()`.
        let mut cfg = no_mtp_layer_cfg(); // tie_word_embeddings: true, vocab 1024
        cfg.n_mtp_layers = 1;

        let mut inner = match Qwen35Inner::new(cfg.clone()) {
            Ok(inner) => inner,
            Err(err) => {
                let msg = err.reason.to_string();
                // Pool allocation (`LayerKVPool`) requires Metal; skip cleanly
                // when the GPU/device is unavailable (CI without Metal).
                if msg.contains("Metal") || msg.contains("device") || msg.contains("LayerKVPool") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {msg}");
            }
        };

        // Affine-quantize a synthetic [vocab, hidden] table exactly like a
        // tied checkpoint's `embedding.{weight,scales,biases}` sidecar
        // (group_size 32, 4-bit — this repo's embed_tokens/lm_head sidecars
        // are always affine regardless of the body recipe).
        let vocab = cfg.vocab_size as i64;
        let hidden = cfg.hidden_size as i64;
        let n = (vocab * hidden) as usize;
        let data: Vec<f32> = (0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect();
        let dense = match MxArray::from_float32(&data, &[vocab, hidden]) {
            Ok(a) => match a.astype(DType::BFloat16) {
                Ok(a) => a,
                Err(err) => panic!("unexpected astype failure in {label}: {}", err.reason),
            },
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return;
                }
                panic!("unexpected MxArray::from_float32 failure in {label}: {msg}");
            }
        };

        let group_size = 32;
        let bits = 4;
        let mut out_q: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_s: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_b: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            mlx_sys::mlx_quantize(
                dense.as_raw_ptr(),
                group_size,
                bits,
                c"affine".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            )
        };
        assert!(ok, "mlx_quantize affine failed");
        let qw = MxArray::from_handle(out_q, "qw").expect("qw");
        let qs = MxArray::from_handle(out_s, "qs").expect("qs");
        let qb = MxArray::from_handle(out_b, "qb").expect("qb");

        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert("embedding.weight".to_string(), qw);
        params.insert("embedding.scales".to_string(), qs);
        params.insert("embedding.biases".to_string(), qb);

        // Explicit per-layer override so the loader's group_size/bits exactly
        // match how this test quantized the tensor above (the DEFAULT_QUANT_*
        // fallback used when no override is present may not match).
        let mut per_layer_quant: HashMap<String, PerLayerQuant> = HashMap::new();
        per_layer_quant.insert(
            "embed_tokens".to_string(),
            PerLayerQuant {
                bits,
                group_size,
                mode: PerLayerMode::Affine,
                input_amax: None,
                layout: Default::default(),
            },
        );

        // The embedding sidecar is the ONLY tensor this fixture provides.
        // `apply_weights_inner` loads the embedding UP FRONT, then runs an
        // end-of-function completeness gate that rejects this deliberately
        // partial checkpoint (no final_norm / attn / mlp). That Err is expected
        // and fires strictly AFTER the embedding backend is installed on
        // `inner`, so the packed-load assertion below still observes the real
        // load decision. Only tolerate that specific completeness error — any
        // other failure means the embedding load path itself broke.
        match apply_weights_inner(
            &mut inner,
            &params,
            &cfg,
            DEFAULT_QUANT_BITS,
            DEFAULT_QUANT_GROUP_SIZE,
            None,
            &per_layer_quant,
            /* has_vision */ true,
            None,
        ) {
            Ok(()) => {}
            Err(err) => {
                let msg = err.reason.to_string();
                assert!(
                    msg.contains("missing mandatory weights"),
                    "unexpected apply_weights_inner error in {label}: {msg}"
                );
            }
        }

        assert!(
            inner.embedding.is_packed_quantized(),
            "tied+quantized embedding.* must stay packed across flat, declared-MTP, and VLM configs"
        );
        assert!(
            !inner.has_mtp_weights(),
            "declaring MTP in config without loading its weights must not enable runtime MTP"
        );
    }

    #[test]
    fn prism_hadamard_loader_attaches_transforms_to_every_projection_kind() {
        use mlx_core::quant::prism_hadamard::PrismHadamardConfig;
        let label = "prism_hadamard_loader_attaches_transforms_to_every_projection_kind";

        let cfg = Qwen3_5Config {
            qwen35_gguf_gdn_layout: Some("tiled".to_string()),
            kv_format: None,
            vocab_size: 256,
            hidden_size: 1024,
            num_layers: 2,
            num_heads: 8,
            num_kv_heads: 2,
            head_dim: 128,
            intermediate_size: 1024,
            linear_num_value_heads: 16,
            linear_num_key_heads: 8,
            linear_key_head_dim: 64,
            linear_value_head_dim: 64,
            full_attention_interval: 2,
            tie_word_embeddings: false,
            ..no_mtp_layer_cfg()
        };
        let mut inner = match Qwen35Inner::new(cfg.clone()) {
            Ok(inner) => inner,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {msg}");
            }
        };

        let hidden = cfg.hidden_size as i64;
        let vocab = cfg.vocab_size as i64;
        let v_rows = (cfg.linear_num_value_heads * cfg.linear_value_head_dim) as i64;
        let qkv_rows = (2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim) as i64 + v_rows;
        let q_rows = (2 * cfg.num_heads * cfg.head_dim) as i64;
        let kv_rows = (cfg.num_kv_heads * cfg.head_dim) as i64;

        let mut params: HashMap<String, MxArray> = HashMap::new();
        let mut insert_packed = |name: &str, n: i64, k: i64| {
            let prefix = name.strip_suffix(".weight").unwrap();
            let weight = MxArray::from_uint32(&vec![0u32; (n * k / 16) as usize], &[n, k / 16])
                .expect("uint32 packed weight");
            let scales =
                MxArray::from_float32(&vec![0.5f32; (n * k / 128) as usize], &[n, k / 128])
                    .expect("scales")
                    .astype(DType::Float16)
                    .expect("f16 scales");
            let biases =
                MxArray::from_float32(&vec![-0.5f32; (n * k / 128) as usize], &[n, k / 128])
                    .expect("biases")
                    .astype(DType::Float16)
                    .expect("f16 biases");
            params.insert(name.to_string(), weight);
            params.insert(format!("{prefix}.scales"), scales);
            params.insert(format!("{prefix}.biases"), biases);
        };

        let rotated = [
            ("layers.0.linear_attn.in_proj_qkv", qkv_rows),
            ("layers.0.linear_attn.in_proj_z", v_rows),
            ("layers.0.linear_attn.out_proj", hidden),
            ("layers.0.mlp.gate_proj", hidden),
            ("layers.0.mlp.up_proj", hidden),
            ("layers.0.mlp.down_proj", hidden),
            ("layers.1.self_attn.q_proj", q_rows),
            ("layers.1.self_attn.k_proj", kv_rows),
            ("layers.1.self_attn.v_proj", kv_rows),
            ("layers.1.self_attn.o_proj", hidden),
            ("layers.1.mlp.gate_proj", hidden),
            ("layers.1.mlp.up_proj", hidden),
            ("layers.1.mlp.down_proj", hidden),
            ("lm_head", vocab),
        ];
        for (prefix, rows) in rotated {
            insert_packed(&format!("{prefix}.weight"), rows, hidden);
        }
        insert_packed("embedding.weight", vocab, hidden);

        let dense_ba = |shape: &[i64]| {
            let n: i64 = shape.iter().product();
            MxArray::from_float32(&vec![0.01f32; n as usize], shape)
                .expect("from_float32")
                .astype(DType::BFloat16)
                .expect("bf16")
        };
        let v_heads = cfg.linear_num_value_heads as i64;
        params.insert(
            "layers.0.linear_attn.in_proj_b.weight".to_string(),
            dense_ba(&[v_heads, hidden]),
        );
        params.insert(
            "layers.0.linear_attn.in_proj_a.weight".to_string(),
            dense_ba(&[v_heads, hidden]),
        );

        let contract = PrismHadamardConfig {
            version: 1,
            block_size: 1024,
            transform: "normalized-sylvester-walsh-hadamard".to_string(),
            axis: "input-last-dimension".to_string(),
            sign_mode: "explicit".to_string(),
            weight_names: rotated
                .iter()
                .map(|(prefix, _)| format!("{prefix}.weight"))
                .collect(),
            inverse_weight_names: vec!["embedding.weight".to_string()],
            sign_widths: vec![1024],
            sign_values: (0..1024).map(|i| if i % 3 == 0 { -1 } else { 1 }).collect(),
            gdn_v_grouped: true,
        };
        let plq = PerLayerQuant {
            bits: 2,
            group_size: 128,
            mode: PerLayerMode::Affine,
            input_amax: None,
            layout: Default::default(),
        };
        let runtime = contract
            .prepare(&params, &cfg, plq, &HashMap::new())
            .expect("prism_hadamard runtime preparation must succeed");

        match apply_weights_inner(
            &mut inner,
            &params,
            &cfg,
            2,
            128,
            None,
            &HashMap::new(),
            false,
            Some(&runtime),
        ) {
            Ok(()) => {}
            Err(err) => {
                let msg = err.reason.to_string();
                assert!(
                    msg.contains("missing mandatory weights"),
                    "unexpected apply_weights_inner error in {label}: {msg}"
                );
            }
        }

        for all_attention_dense in [false, true] {
            let mut mixed_params = params.clone();
            let mut mixed_contract = contract.clone();
            for (projection, rows) in [
                ("q_proj", q_rows),
                ("k_proj", kv_rows),
                ("v_proj", kv_rows),
                ("o_proj", hidden),
            ] {
                if projection != "q_proj" && !all_attention_dense {
                    continue;
                }
                let prefix = format!("layers.1.self_attn.{projection}");
                let name = format!("{prefix}.weight");
                mixed_params.insert(
                    name.clone(),
                    MxArray::zeros(&[rows, hidden], Some(DType::Float32)).unwrap(),
                );
                mixed_params.remove(&format!("{prefix}.scales"));
                mixed_params.remove(&format!("{prefix}.biases"));
                mixed_contract.weight_names.retain(|weight| weight != &name);
            }
            let mixed_runtime = mixed_contract
                .prepare(&mixed_params, &cfg, plq, &HashMap::new())
                .expect("mixed dense/PQ2 contract must be valid");
            let mut mixed_inner = Qwen35Inner::new(cfg.clone()).unwrap();
            if let Err(err) = apply_weights_inner(
                &mut mixed_inner,
                &mixed_params,
                &cfg,
                2,
                128,
                None,
                &HashMap::new(),
                false,
                Some(&mixed_runtime),
            ) {
                assert!(
                    err.reason.contains("missing mandatory weights"),
                    "{}",
                    err.reason
                );
            }
            let AttentionType::Full(attn) = &mixed_inner.layers[1].attn else {
                panic!("mixed layer must use full attention");
            };
            assert!(!attn.prism_hadamard_sites().0);
            assert_eq!(attn.get_q_proj_weight().dtype().unwrap(), DType::Float32);
            if all_attention_dense {
                assert_eq!(attn.prism_hadamard_sites(), (false, false, false, false));
            }
            let operand = MxArray::from_float32(&[0.1, -0.2, 0.3, 0.4], &[1, 1, 4]).unwrap();
            for dtype in [DType::Float16, DType::BFloat16] {
                let actual = attn.paged_attention_operand(&operand, Some(dtype)).unwrap();
                assert_eq!(
                    actual.dtype().unwrap(),
                    dtype,
                    "all_attention_dense={all_attention_dense}"
                );
                assert_eq!(
                    actual.shape().unwrap().as_ref(),
                    operand.shape().unwrap().as_ref()
                );
                assert_eq!(
                    actual
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .as_ref(),
                    operand
                        .astype(dtype)
                        .unwrap()
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .as_ref()
                );
            }
        }

        inner.prism_hadamard = Some(runtime);
        use mlx_core::engine::backend::TrainBackend;
        assert!(
            inner
                .init_training_sync(
                    Box::default(),
                    mlx_core::training_model::ModelType::Qwen35Dense(cfg.clone()),
                )
                .unwrap_err()
                .reason
                .contains("prism_hadamard")
        );
        assert!(
            inner
                .train_step_sft_sync(vec![0], vec![1, 1], vec![0], vec![1, 1], Default::default())
                .err()
                .expect("Prism SFT must be rejected")
                .reason
                .contains("prism_hadamard")
        );
        assert!(
            inner
                .train_step_grpo_sync(vec![0.0], 1, Default::default(), None)
                .err()
                .expect("Prism GRPO must be rejected")
                .reason
                .contains("prism_hadamard")
        );
        assert!(inner.training_state.is_none());
        assert!(inner.embedding.has_hadamard());
        assert!(
            inner.lm_head.as_ref().is_some_and(|h| h.has_hadamard()),
            "lm_head must carry the forward transform"
        );
        match &inner.layers[0].attn {
            AttentionType::Linear(gdn) => {
                assert_eq!(
                    gdn.prism_hadamard_sites(),
                    (true, true, true, false),
                    "split qkv/z/out projections must rotate; dense alpha/beta must not"
                );
            }
            _ => panic!("layer 0 must be a GDN (linear) layer in {label}"),
        }
        assert_eq!(
            inner.layers[0].mlp.has_hadamard(),
            Some((true, true, true)),
            "layer 0 MLP projections must rotate"
        );
        match &inner.layers[1].attn {
            AttentionType::Full(attn) => {
                assert_eq!(
                    attn.prism_hadamard_sites(),
                    (true, true, true, true),
                    "full-attention q/k/v/o projections must rotate"
                );
            }
            _ => panic!("layer 1 must be a full-attention layer in {label}"),
        }
        assert_eq!(
            inner.layers[1].mlp.has_hadamard(),
            Some((true, true, true)),
            "layer 1 MLP projections must rotate"
        );

        let save_dir = std::env::temp_dir().join(format!(
            "mlx-qwen35-prism-save-guard-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock before UNIX_EPOCH")
                .as_nanos()
        ));
        let save_path = save_dir.to_str().expect("temp path is UTF-8").to_string();
        let err = inner
            .save_model_sync(&save_path)
            .expect_err("a prism_hadamard (quantized) checkpoint must reject dense save");
        assert!(
            err.reason.contains("dense/BF16-only"),
            "save guard must cite the dense-only format: {}",
            err.reason
        );
        assert!(
            !save_dir.exists(),
            "the quantized save guard must fire before creating the destination"
        );
    }

    /// The dense `lm_head` must install through the mode-aware `LinearProj`
    /// dispatch (`try_build_ql`): non-affine mxfp8 and plain-E4M3 heads plus an
    /// affine quantized head all install as `LinearProj::Quantized`, a bf16 head
    /// installs as `LinearProj::Standard`, and a tied config leaves the head
    /// `None`.
    ///
    /// Regression guard for `Linear::load_quantized` hardcoding affine dequant:
    /// an mxfp8/nvfp4 head previously crashed ("Biases must be provided for
    /// affine quantization") because the legacy install called
    /// `head.load_quantized(...)` unconditionally. The install-only checks
    /// tolerate the end-of-load completeness gate (this fixture provides only
    /// `lm_head.*`), which fires strictly AFTER the head backend is installed
    /// on `inner`.
    #[test]
    fn dense_lm_head_installs_mode_aware_linearproj() {
        use mlx_core::models::quantized_linear::{
            FP8_E4M3_BITS, FP8_E4M3_GROUP_SIZE, FP8_E4M3_MODE, LinearProj, MXFP8_BITS,
            MXFP8_GROUP_SIZE, MXFP8_MODE,
        };
        let label = "dense_lm_head_installs_mode_aware_linearproj";

        // Construct an untied inner first — this is the op that needs MLX/Metal,
        // so a clean skip here means the fixture builds below never hit a device
        // error.
        let untied_cfg = Qwen3_5Config {
            vocab_size: 8,
            tie_word_embeddings: false,
            ..no_mtp_layer_cfg()
        };
        let vocab = untied_cfg.vocab_size as i64;
        let hidden = untied_cfg.hidden_size as i64;

        let new_inner = || match Qwen35Inner::new(untied_cfg.clone()) {
            Ok(inner) => Some(inner),
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    None
                } else {
                    panic!("unexpected Qwen35Inner::new failure in {label}: {msg}");
                }
            }
        };

        // Array builders. Reachable only after `Qwen35Inner::new` succeeded, so
        // the device is up and `.expect` is safe.
        let u32_arr = |shape: &[i64]| {
            let n: i64 = shape.iter().product();
            MxArray::from_float32(&vec![0.0f32; n as usize], shape)
                .expect("from_float32")
                .astype(DType::Uint32)
                .expect("uint32")
        };
        let u8_arr = |shape: &[i64]| {
            let n: i64 = shape.iter().product();
            MxArray::from_float32(&vec![1.0f32; n as usize], shape)
                .expect("from_float32")
                .astype(DType::Uint8)
                .expect("uint8")
        };
        let bf16_arr = |shape: &[i64], v: f32| {
            let n: i64 = shape.iter().product();
            MxArray::from_float32(&vec![v; n as usize], shape)
                .expect("from_float32")
                .astype(DType::BFloat16)
                .expect("bf16")
        };

        // Run `apply_weights_inner` for an install-only fixture: the partial
        // checkpoint (only `lm_head.*`) is rejected by the completeness gate,
        // which runs AFTER the head install — tolerate only that specific error.
        let apply_install_only =
            |inner: &mut Qwen35Inner,
             params: &HashMap<String, MxArray>,
             plq: &HashMap<String, PerLayerQuant>| {
                match apply_weights_inner(
                    inner,
                    params,
                    &untied_cfg,
                    DEFAULT_QUANT_BITS,
                    DEFAULT_QUANT_GROUP_SIZE,
                    None,
                    plq,
                    /* has_vision */ false,
                    None,
                ) {
                    Ok(()) => {}
                    Err(err) => {
                        let msg = err.reason.to_string();
                        assert!(
                            msg.contains("missing mandatory weights"),
                            "unexpected apply_weights_inner error in {label}: {msg}"
                        );
                    }
                }
            };

        // (a) Non-affine (mxfp8) head → Quantized. This is the case the legacy
        //     `head.load_quantized` (affine-only) crashed on.
        {
            let Some(mut inner) = new_inner() else { return };
            let mut params: HashMap<String, MxArray> = HashMap::new();
            params.insert("lm_head.weight".into(), u8_arr(&[vocab, hidden]));
            params.insert("lm_head.scales".into(), u8_arr(&[vocab, hidden / 32]));
            let mut plq: HashMap<String, PerLayerQuant> = HashMap::new();
            plq.insert(
                "lm_head".into(),
                PerLayerQuant {
                    bits: MXFP8_BITS,
                    group_size: MXFP8_GROUP_SIZE,
                    mode: PerLayerMode::Mxfp8,
                    input_amax: None,
                    layout: Default::default(),
                },
            );
            apply_install_only(&mut inner, &params, &plq);
            assert!(
                matches!(inner.lm_head, Some(LinearProj::Quantized(_))),
                "mxfp8 lm_head must install as LinearProj::Quantized"
            );
            if let Some(LinearProj::Quantized(ref ql)) = inner.lm_head {
                assert_eq!(ql.mode(), MXFP8_MODE, "mxfp8 head must keep mxfp8 mode");
            }
        }

        // (b) Plain per-output E4M3 head → Quantized (mode "fp8_e4m3").
        //     Floating [N,1] scales distinguish this storage from mxfp8's
        //     Uint8 E8M0 block scales and force the strict BF16/A16 fallback.
        {
            let Some(mut inner) = new_inner() else { return };
            let source = bf16_arr(&[vocab, hidden], 0.25);
            let (weight, scales) =
                mlx_core::quant::fp8_weight::quantize_per_output_channel(&source, "lm_head")
                    .expect("plain fp8 lm_head quantization");
            let params = HashMap::from([
                ("lm_head.weight".into(), weight),
                ("lm_head.scales".into(), scales),
            ]);
            let plq = HashMap::from([(
                "lm_head".into(),
                PerLayerQuant {
                    bits: FP8_E4M3_BITS,
                    group_size: FP8_E4M3_GROUP_SIZE,
                    mode: PerLayerMode::Fp8E4m3,
                    input_amax: None,
                    layout: Default::default(),
                },
            )]);
            apply_install_only(&mut inner, &params, &plq);
            assert!(
                matches!(inner.lm_head, Some(LinearProj::Quantized(_))),
                "plain E4M3 lm_head must install as LinearProj::Quantized"
            );
            if let Some(LinearProj::Quantized(ref ql)) = inner.lm_head {
                assert_eq!(
                    ql.mode(),
                    FP8_E4M3_MODE,
                    "plain E4M3 head must keep fp8_e4m3 mode"
                );
            }
        }

        // (c) Affine head → Quantized (mode "affine").
        {
            let Some(mut inner) = new_inner() else { return };
            let mut params: HashMap<String, MxArray> = HashMap::new();
            params.insert("lm_head.weight".into(), u32_arr(&[vocab, hidden / 8]));
            params.insert(
                "lm_head.scales".into(),
                bf16_arr(&[vocab, hidden / 32], 1.0),
            );
            params.insert(
                "lm_head.biases".into(),
                bf16_arr(&[vocab, hidden / 32], 0.0),
            );
            let mut plq: HashMap<String, PerLayerQuant> = HashMap::new();
            plq.insert(
                "lm_head".into(),
                PerLayerQuant {
                    bits: 4,
                    group_size: 32,
                    mode: PerLayerMode::Affine,
                    input_amax: None,
                    layout: Default::default(),
                },
            );
            apply_install_only(&mut inner, &params, &plq);
            assert!(
                matches!(inner.lm_head, Some(LinearProj::Quantized(_))),
                "affine lm_head must install as LinearProj::Quantized"
            );
            if let Some(LinearProj::Quantized(ref ql)) = inner.lm_head {
                assert_eq!(ql.mode(), "affine", "affine head must keep affine mode");
            }
        }

        // (d) bf16 dense head (no `.scales`) → Standard.
        {
            let Some(mut inner) = new_inner() else { return };
            let mut params: HashMap<String, MxArray> = HashMap::new();
            params.insert("lm_head.weight".into(), bf16_arr(&[vocab, hidden], 0.01));
            apply_install_only(&mut inner, &params, &HashMap::new());
            assert!(
                matches!(inner.lm_head, Some(LinearProj::Standard(_))),
                "bf16 lm_head must install as LinearProj::Standard"
            );
        }

        // (e) Tied config → head stays `None` regardless of params.
        {
            let tied_cfg = Qwen3_5Config {
                vocab_size: 8,
                tie_word_embeddings: true,
                ..no_mtp_layer_cfg()
            };
            let mut inner = match Qwen35Inner::new(tied_cfg.clone()) {
                Ok(inner) => inner,
                Err(err) => {
                    let msg = err.reason.to_string();
                    if msg.contains("Metal") || msg.contains("device") {
                        eprintln!("skipping {label} tied case (MLX/Metal unavailable): {msg}");
                        return;
                    }
                    panic!("unexpected Qwen35Inner::new failure in {label}: {msg}");
                }
            };
            let mut params: HashMap<String, MxArray> = HashMap::new();
            params.insert("lm_head.weight".into(), u8_arr(&[vocab, hidden]));
            params.insert("lm_head.scales".into(), u8_arr(&[vocab, hidden / 32]));
            match apply_weights_inner(
                &mut inner,
                &params,
                &tied_cfg,
                DEFAULT_QUANT_BITS,
                DEFAULT_QUANT_GROUP_SIZE,
                None,
                &HashMap::new(),
                false,
                None,
            ) {
                Ok(()) => {}
                Err(err) => {
                    let msg = err.reason.to_string();
                    assert!(
                        msg.contains("missing mandatory weights"),
                        "unexpected apply_weights_inner error in {label} tied case: {msg}"
                    );
                }
            }
            assert!(
                inner.lm_head.is_none(),
                "tied lm_head must remain None when tie_word_embeddings=true"
            );
        }
    }

    /// RED-first regression guard for the FP8-activation loader asymmetry
    /// (codex [high]): the dense `try_build_ql` closure gated the recorded
    /// `amax_key` behind `is_activation_fp8_site` but threaded the CONSUMED
    /// `PerLayerQuant::input_amax` UNCONDITIONALLY. A stale / hand-edited /
    /// future-recipe config that puts `input_amax` on a NON-activation-site
    /// mxfp8 projection would have that amax survive the load and drive FP8
    /// fake-quant in `QuantizedLinear::forward` (`input_amax > 0 && mode ==
    /// MXFP8_MODE`) — violating the contract that only attn/GDN sites carry
    /// activation FP8. The fix gates `input_amax` behind the SAME
    /// `is_activation_fp8_site` predicate as `amax_key`.
    ///
    /// `lm_head` normalizes to `"lm_head"` (NOT in the activation-fp8 site set)
    /// yet installs through the exact `try_build_ql` closure under test. Pre-fix
    /// this observes `Some(2.0)` (RED); post-fix `None` (GREEN).
    #[test]
    fn mxfp8_non_site_lm_head_drops_input_amax_dense_loader() {
        use mlx_core::models::quantized_linear::{LinearProj, MXFP8_BITS, MXFP8_GROUP_SIZE};
        let label = "mxfp8_non_site_lm_head_drops_input_amax_dense_loader";

        let untied_cfg = Qwen3_5Config {
            vocab_size: 8,
            tie_word_embeddings: false,
            ..no_mtp_layer_cfg()
        };
        let vocab = untied_cfg.vocab_size as i64;
        let hidden = untied_cfg.hidden_size as i64;

        let mut inner = match Qwen35Inner::new(untied_cfg.clone()) {
            Ok(inner) => inner,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {msg}");
            }
        };

        let u8_arr = |shape: &[i64]| {
            let n: i64 = shape.iter().product();
            MxArray::from_float32(&vec![1.0f32; n as usize], shape)
                .expect("from_float32")
                .astype(DType::Uint8)
                .expect("uint8")
        };

        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert("lm_head.weight".into(), u8_arr(&[vocab, hidden]));
        params.insert("lm_head.scales".into(), u8_arr(&[vocab, hidden / 32]));

        // Non-activation-site mxfp8 projection carrying a (stale/hand-edited)
        // per-tensor activation amax that must NOT survive the load.
        let mut plq: HashMap<String, PerLayerQuant> = HashMap::new();
        plq.insert(
            "lm_head".into(),
            PerLayerQuant {
                bits: MXFP8_BITS,
                group_size: MXFP8_GROUP_SIZE,
                mode: PerLayerMode::Mxfp8,
                input_amax: Some(2.0),
                layout: Default::default(),
            },
        );

        // Install-only fixture: the partial checkpoint trips the end-of-load
        // completeness gate AFTER lm_head is installed on `inner`.
        match apply_weights_inner(
            &mut inner,
            &params,
            &untied_cfg,
            DEFAULT_QUANT_BITS,
            DEFAULT_QUANT_GROUP_SIZE,
            None,
            &plq,
            /* has_vision */ false,
            None,
        ) {
            Ok(()) => {}
            Err(err) => {
                let msg = err.reason.to_string();
                assert!(
                    msg.contains("missing mandatory weights"),
                    "unexpected apply_weights_inner error in {label}: {msg}"
                );
            }
        }

        assert!(
            matches!(inner.lm_head, Some(LinearProj::Quantized(_))),
            "mxfp8 lm_head must install as LinearProj::Quantized"
        );
        if let Some(LinearProj::Quantized(ref ql)) = inner.lm_head {
            assert_eq!(
                ql.input_amax(),
                None,
                "dense loader must DROP input_amax on a non-activation-fp8-site mxfp8 projection \
                 (lm_head); it was threaded unconditionally before the try_build_ql gate fix"
            );
        }
    }

    /// POSITIVE sibling to the non-site guard (dense) and to
    /// `mxfp8_attention_q_proj_threads_input_amax_through_moe_loader` (MoE): an
    /// activation-fp8 SITE (`self_attn.q_proj`) must KEEP its calibrated
    /// `PerLayerQuant::input_amax` through the dense `try_build_ql` closure. The
    /// symmetric-gate fix drops `input_amax` only on NON-sites, so a real site
    /// must still thread it (over-correction guard). Layer 3 is the
    /// full-attention layer (`full_attention_interval = 4`, `(i + 1) % 4 == 0`).
    #[test]
    fn mxfp8_attention_q_proj_threads_input_amax_dense_loader() {
        use mlx_core::models::quantized_linear::{MXFP8_BITS, MXFP8_GROUP_SIZE};
        const AMAX: f32 = 37.5;
        let label = "mxfp8_attention_q_proj_threads_input_amax_dense_loader";

        let cfg = no_mtp_layer_cfg();
        let hidden = cfg.hidden_size as i64;
        let q_dim = (cfg.num_heads * cfg.head_dim) as i64;

        let mut inner = match Qwen35Inner::new(cfg.clone()) {
            Ok(inner) => inner,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {msg}");
            }
        };

        let u8_arr = |shape: &[i64]| {
            let n: i64 = shape.iter().product();
            MxArray::from_float32(&vec![1.0f32; n as usize], shape)
                .expect("from_float32")
                .astype(DType::Uint8)
                .expect("uint8")
        };

        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert(
            "layers.3.self_attn.q_proj.weight".into(),
            u8_arr(&[q_dim, hidden]),
        );
        params.insert(
            "layers.3.self_attn.q_proj.scales".into(),
            u8_arr(&[q_dim, hidden / 32]),
        );

        let mut plq: HashMap<String, PerLayerQuant> = HashMap::new();
        plq.insert(
            "layers.3.self_attn.q_proj".into(),
            PerLayerQuant {
                bits: MXFP8_BITS,
                group_size: MXFP8_GROUP_SIZE,
                mode: PerLayerMode::Mxfp8,
                input_amax: Some(AMAX),
                layout: Default::default(),
            },
        );

        match apply_weights_inner(
            &mut inner,
            &params,
            &cfg,
            DEFAULT_QUANT_BITS,
            DEFAULT_QUANT_GROUP_SIZE,
            None,
            &plq,
            /* has_vision */ false,
            None,
        ) {
            Ok(()) => {}
            Err(err) => {
                let msg = err.reason.to_string();
                assert!(
                    msg.contains("missing mandatory weights"),
                    "unexpected apply_weights_inner error in {label}: {msg}"
                );
            }
        }

        match &inner.layers[3].attn {
            AttentionType::Full(attn) => {
                assert_eq!(
                    attn.q_proj_input_amax(),
                    Some(AMAX),
                    "dense loader must thread PerLayerQuant::input_amax onto the built q_proj \
                     (activation-fp8 site) after the gate fix"
                );
            }
            AttentionType::Linear(_) => {
                panic!("layers[3] must be Full attention (full_attention_interval = 4)")
            }
        }
    }

    /// Build the three (never-quantized) MTP norms as bf16. Returns `None`
    /// if MLX/Metal is unavailable so the test skips cleanly.
    fn mtp_norms_or_skip(label: &str) -> Option<HashMap<String, MxArray>> {
        let mut params = HashMap::new();
        for key in [
            "mtp.norm.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.pre_fc_norm_embedding.weight",
        ] {
            match MxArray::zeros(&[64], Some(DType::BFloat16)) {
                Ok(arr) => {
                    params.insert(key.to_string(), arr);
                }
                Err(err) => {
                    let msg = err.reason.to_string();
                    if msg.contains("Metal") || msg.contains("device") {
                        eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                        return None;
                    }
                    panic!("unexpected MxArray::zeros failure in {label}: {msg}");
                }
            }
        }
        Some(params)
    }

    #[test]
    fn fc_uint32_weight_missing_scales_flags_gate() {
        let label = "fc_uint32_weight_missing_scales_flags_gate";
        let cfg = no_mtp_layer_cfg();
        let Some(mut params) = mtp_norms_or_skip(label) else {
            return;
        };

        // Packed (affine-quantized) `mtp.fc.weight` as produced by
        // `--q-mtp all`, but WITHOUT the required `mtp.fc.scales`.
        let fc_weight = match MxArray::from_uint32(&[0u32; 8], &[8]) {
            Ok(arr) => arr,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return;
                }
                panic!("unexpected MxArray::from_uint32 failure in {label}: {msg}");
            }
        };
        params.insert("mtp.fc.weight".to_string(), fc_weight);

        // Uint32 fc weight with no scales must be flagged (would otherwise
        // hit the dense `set_weight` branch and corrupt the model).
        let missing = mlx_core::models::mtp_drafter::missing_required_mtp_keys(
            &params,
            mlx_core::models::mtp_drafter::DrafterBodyVariant::Dense,
            cfg.n_mtp_layers,
        );
        assert!(
            missing.iter().any(|k| k == "mtp.fc.scales"),
            "expected mtp.fc.scales to be flagged, got: {missing:?}"
        );

        // Negative control: adding the scales clears the report.
        let scales = match MxArray::zeros(&[1], Some(DType::BFloat16)) {
            Ok(arr) => arr,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return;
                }
                panic!("unexpected MxArray::zeros failure in {label}: {msg}");
            }
        };
        params.insert("mtp.fc.scales".to_string(), scales);
        let missing = mlx_core::models::mtp_drafter::missing_required_mtp_keys(
            &params,
            mlx_core::models::mtp_drafter::DrafterBodyVariant::Dense,
            cfg.n_mtp_layers,
        );
        assert!(
            !missing.iter().any(|k| k == "mtp.fc.scales"),
            "mtp.fc.scales should not be flagged once present, got: {missing:?}"
        );
    }

    #[test]
    fn fc_bf16_weight_without_scales_is_not_flagged() {
        let label = "fc_bf16_weight_without_scales_is_not_flagged";
        let cfg = no_mtp_layer_cfg();
        let Some(mut params) = mtp_norms_or_skip(label) else {
            return;
        };

        // Dense (unquantized) bf16 fc weight: scales are NOT required, so
        // neither `mtp.fc.weight` nor `mtp.fc.scales` should be reported.
        let fc_weight = match MxArray::zeros(&[8, 8], Some(DType::BFloat16)) {
            Ok(arr) => arr,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return;
                }
                panic!("unexpected MxArray::zeros failure in {label}: {msg}");
            }
        };
        params.insert("mtp.fc.weight".to_string(), fc_weight);

        let missing = mlx_core::models::mtp_drafter::missing_required_mtp_keys(
            &params,
            mlx_core::models::mtp_drafter::DrafterBodyVariant::Dense,
            cfg.n_mtp_layers,
        );
        assert!(
            missing.is_empty(),
            "bf16 fc (no scales) must not be flagged, got: {missing:?}"
        );
    }

    #[test]
    fn draft_lm_head_spec_parses_runtime_contract_shape() {
        let raw = json!({
            "bits": 3,
            "group_size": 64,
            "mode": "affine"
        });
        let spec = parse_draft_lm_head_spec(&raw, "test.draft_lm_head")
            .expect("valid draft spec")
            .expect("draft spec");
        assert_eq!(spec.bits, 3);
        assert_eq!(spec.group_size, 64);
        assert_eq!(spec.mode, PerLayerMode::Affine);
    }

    #[test]
    fn draft_lm_head_spec_rejects_explicit_typo_non_string_and_fp8() {
        for bad_mode in [json!("affinee"), json!(false), json!("fp8_e4m3")] {
            let raw = json!({
                "bits": 4,
                "group_size": 64,
                "mode": bad_mode
            });
            let err = parse_draft_lm_head_spec(&raw, "runtime.draft_lm_head").unwrap_err();
            let message = err.reason.to_string();
            assert!(message.contains("runtime.draft_lm_head.mode"), "{message}");
        }

        let legacy = json!({"bits": 4, "group_size": 64});
        let spec = parse_draft_lm_head_spec(&legacy, "legacy.draft_lm_head")
            .expect("absent mode is legacy-compatible")
            .expect("draft spec");
        assert_eq!(spec.mode, PerLayerMode::Affine);
    }

    #[test]
    fn clef_streaming_retains_global_norm_shift_for_unsanitized_conv() {
        use mlx_core::utils::gguf::{GgufFile, GgufMetaValue, GgufTensorInfo, GgufTensorType};
        let mut header = GgufFile {
            version: 3,
            tensor_count: 1,
            alignment: 32,
            data_offset: 0,
            metadata: HashMap::from([(
                "general.architecture".into(),
                GgufMetaValue::String("clef".into()),
            )]),
            tensors: vec![GgufTensorInfo {
                name: "blk.0.ssm_conv1d.weight".into(),
                n_dims: 2,
                dims: vec![4, 128],
                tensor_type: GgufTensorType::F32,
                offset: 0,
            }],
        };
        assert!(
            GgufPreload::clef_layers_sanitize_independently(&header),
            "2-D GGUF conv is normalized by import"
        );
        header.tensors[0].n_dims = 3;
        header.tensors[0].dims = vec![1, 4, 128];
        assert!(
            GgufPreload::clef_layers_sanitize_independently(&header),
            "already-sanitized conv"
        );
        header.tensors[0].dims = vec![4, 1, 128];
        assert!(
            !GgufPreload::clef_layers_sanitize_independently(&header),
            "norm shift must stay global"
        );
    }

    #[test]
    fn clef_residency_defaults_to_sym8_with_nax_or_cuda() {
        use ClefResidency::*;
        assert_eq!(resolve_clef_residency(true, true, false), Sym8);
        assert_eq!(resolve_clef_residency(true, true, true), Sym8);
        // Quantized checkpoint on CUDA takes Sym8 (fused Hadamard-1024 + INT8
        // quant + IMMA GEMM).
        assert_eq!(resolve_clef_residency(true, false, true), Sym8);
        // No NAX and no CUDA (gen < 17, a gen-17 `p` part, a pre-26.2 runtime,
        // or CPU): the int8 kernels cannot run, so the quantized checkpoint
        // stays bf16.
        assert_eq!(resolve_clef_residency(true, false, false), Bf16);
        assert_eq!(resolve_clef_residency(false, true, false), Bf16);
        assert_eq!(resolve_clef_residency(false, false, true), Bf16);
        assert_eq!(resolve_clef_residency(false, false, false), Bf16);

        // `CLEF_RESIDENCY` override applies only on quantized CUDA loads.
        assert_eq!(
            resolve_clef_residency_with_override(true, false, true, true, Some("bf16")),
            Bf16
        );
        assert_eq!(
            resolve_clef_residency_with_override(true, false, true, true, Some("native")),
            NativeQuant
        );
        assert_eq!(
            resolve_clef_residency_with_override(true, false, true, true, Some("NATIVE_QUANT")),
            NativeQuant
        );
        assert_eq!(
            resolve_clef_residency_with_override(true, false, true, true, Some("sym8")),
            Sym8
        );
        assert_eq!(
            resolve_clef_residency_with_override(true, false, true, true, Some("unknown")),
            Sym8
        );
        // Pre-Ampere CUDA (cuda_available=true, cuda_sym8_available=false):
        // default and `CLEF_RESIDENCY=sym8` fall back to Bf16, while
        // `CLEF_RESIDENCY=native` and `bf16` stay available.
        assert_eq!(
            resolve_clef_residency_with_override(true, false, true, false, None),
            Bf16
        );
        assert_eq!(
            resolve_clef_residency_with_override(true, false, true, false, Some("sym8")),
            Bf16
        );
        assert_eq!(
            resolve_clef_residency_with_override(true, false, true, false, Some("native")),
            NativeQuant
        );
        assert_eq!(
            resolve_clef_residency_with_override(true, false, true, false, Some("bf16")),
            Bf16
        );
        // Non-CUDA and unquantized checkpoints ignore the override.
        assert_eq!(
            resolve_clef_residency_with_override(true, true, false, false, Some("native")),
            Sym8
        );
        assert_eq!(
            resolve_clef_residency_with_override(true, false, false, false, Some("sym8")),
            Bf16
        );
        assert_eq!(
            resolve_clef_residency_with_override(false, false, true, true, Some("sym8")),
            Bf16
        );
    }

    /// Deterministic `[n, k]` bf16 weight with per-row outliers; `None` when
    /// MLX/Metal is unavailable (the test then skips).
    fn clef_dense_or_skip(label: &str, n: i64, k: i64, seed: u32) -> Option<MxArray> {
        let mut state = seed;
        let mut lcg = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        };
        let data: Vec<f32> = (0..n * k)
            .map(|i| {
                let v = lcg() * 0.05;
                if i % 97 == 0 { v * 20.0 } else { v }
            })
            .collect();
        match MxArray::from_float32(&data, &[n, k]).and_then(|a| a.astype(DType::BFloat16)) {
            Ok(a) => Some(a),
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return None;
                }
                panic!("unexpected array construction failure in {label}: {msg}");
            }
        }
    }

    /// Affine-quantize `dense` at `bits`/`group_size` and insert the
    /// `{prefix}.{weight,scales,biases}` group as a GGUF/`mlx convert`
    /// checkpoint stores it.
    fn insert_affine_group(
        params: &mut HashMap<String, MxArray>,
        prefix: &str,
        dense: &MxArray,
        bits: i32,
        group_size: i32,
    ) {
        let mut out_q: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_s: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_b: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            mlx_sys::mlx_quantize(
                dense.as_raw_ptr(),
                group_size,
                bits,
                c"affine".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            )
        };
        assert!(ok, "mlx_quantize affine failed for {prefix}");
        params.insert(
            format!("{prefix}.weight"),
            MxArray::from_handle(out_q, "qw").unwrap(),
        );
        params.insert(
            format!("{prefix}.scales"),
            MxArray::from_handle(out_s, "qs").unwrap(),
        );
        params.insert(
            format!("{prefix}.biases"),
            MxArray::from_handle(out_b, "qb").unwrap(),
        );
    }

    /// The published Clef GGUFs import as affine 8-bit g32 everywhere; the
    /// fixture mirrors that for one GDN layer plus the two head tables, and
    /// adds one projection (the GDN `out_proj`) already stored sym8.
    fn clef_affine_fixture(label: &str) -> Option<(HashMap<String, MxArray>, PerLayerQuant)> {
        let mut params = HashMap::new();
        for (prefix, n, k, seed) in [
            ("layers.0.mlp.gate_proj", 64, 128, 1),
            ("layers.0.mlp.up_proj", 64, 128, 8),
            ("layers.0.mlp.down_proj", 128, 64, 7),
            ("layers.0.linear_attn.in_proj_qkvz", 96, 128, 2),
            ("layers.0.linear_attn.in_proj_ba", 8, 128, 3),
            ("embedding", 48, 128, 4),
            ("lm_head", 48, 128, 5),
        ] {
            let dense = clef_dense_or_skip(label, n, k, seed)?;
            insert_affine_group(&mut params, prefix, &dense, 8, 32);
        }
        // A norm (1-D) and a projection already in sym8 storage.
        params.insert(
            "layers.0.input_layernorm.weight".to_string(),
            MxArray::ones(&[128], Some(DType::BFloat16)).unwrap(),
        );
        let (q, s) = mlx_core::convert::sym8_quantize_store(
            &clef_dense_or_skip(label, 64, 128, 6)?,
            "layers.0.linear_attn.out_proj",
        )
        .unwrap();
        params.insert("layers.0.linear_attn.out_proj.weight".to_string(), q);
        params.insert("layers.0.linear_attn.out_proj.scales".to_string(), s);
        let default_plq = PerLayerQuant {
            bits: 8,
            group_size: 32,
            mode: PerLayerMode::Affine,
            input_amax: None,
            layout: Default::default(),
        };
        Some((params, default_plq))
    }

    fn clef_sym8_plq() -> PerLayerQuant {
        PerLayerQuant {
            bits: SYM8_BITS,
            group_size: SYM8_GROUP_SIZE,
            mode: PerLayerMode::Sym8,
            input_amax: None,
            layout: Default::default(),
        }
    }

    fn map_nbytes(params: &HashMap<String, MxArray>) -> i64 {
        params.values().map(|a| a.nbytes() as i64).sum()
    }

    fn assert_dense_bf16(params: &HashMap<String, MxArray>, prefix: &str, shape: &[i64]) {
        let w = params.get(&format!("{prefix}.weight")).expect("weight");
        assert_eq!(w.dtype().unwrap(), DType::BFloat16, "{prefix} dtype");
        assert_eq!(w.shape().unwrap().as_ref(), shape, "{prefix} shape");
        assert!(
            !params.contains_key(&format!("{prefix}.scales")),
            "{prefix} scales"
        );
        assert!(
            !params.contains_key(&format!("{prefix}.biases")),
            "{prefix} biases"
        );
    }

    fn assert_affine_untouched(
        before: &HashMap<String, MxArray>,
        after: &HashMap<String, MxArray>,
        prefix: &str,
    ) {
        for suffix in ["weight", "scales", "biases"] {
            let key = format!("{prefix}.{suffix}");
            let (a, b) = (before.get(&key).expect(&key), after.get(&key).expect(&key));
            assert_eq!(a.dtype().unwrap(), b.dtype().unwrap(), "{key} dtype");
            assert_eq!(
                a.shape().unwrap().as_ref(),
                b.shape().unwrap().as_ref(),
                "{key} shape"
            );
        }
    }

    #[test]
    fn clef_streamed_residency_shares_signs_across_invocations() {
        let label = "clef_streamed_residency_shares_signs_across_invocations";
        let Some(dense) = clef_dense_or_skip(label, 64, 1024, 71) else {
            return;
        };
        let mut source = HashMap::new();
        for prefix in [
            "layers.0.linear_attn.in_proj_qkvz",
            "layers.1.linear_attn.in_proj_qkvz",
        ] {
            insert_affine_group(&mut source, prefix, &dense, 8, 32);
        }
        let default_plq = default_per_layer_quant(8, 32, PerLayerMode::Affine);
        let mut full = source.clone();
        let mut full_quant = HashMap::new();
        let (full_rotations, full_delta) =
            apply_clef_residency(&mut full, &mut full_quant, default_plq, ClefResidency::Sym8)
                .unwrap();

        let mut streamed = source;
        let mut streamed_quant = HashMap::new();
        let mut signs_by_width = HashMap::new();
        let mut rotations = HashMap::new();
        let mut invocation_signs = Vec::new();
        let mut delta = 0;
        for layer in [0, 1] {
            let layer_prefix = format!("layers.{layer}.");
            let keys: Vec<_> = streamed
                .keys()
                .filter(|key| key.starts_with(&layer_prefix))
                .cloned()
                .collect();
            let mut part = keys
                .into_iter()
                .map(|key| {
                    let array = streamed.remove(&key).unwrap();
                    (key, array)
                })
                .collect();
            let prefix = format!("{layer_prefix}linear_attn.in_proj_qkvz");
            let (part_rotations, part_delta) = apply_clef_residency_with_signs(
                &mut part,
                &mut streamed_quant,
                default_plq,
                ClefResidency::Sym8,
                false,
                &mut signs_by_width,
                None,
                None,
                false,
            )
            .unwrap();
            MxArray::eval_arrays_with_context(&part.values().collect::<Vec<_>>(), label).unwrap();
            invocation_signs.push(part_rotations[&prefix].signs.clone());
            rotations.extend(part_rotations);
            delta += part_delta;
            streamed.extend(part);
        }

        assert_eq!(invocation_signs.len(), 2);
        assert_eq!(invocation_signs[0].shape_at(0).unwrap(), 1024);
        assert_eq!(invocation_signs[1].shape_at(0).unwrap(), 1024);
        assert_eq!(signs_by_width.len(), 1);
        assert_eq!(
            invocation_signs[0].as_raw_ptr(),
            invocation_signs[1].as_raw_ptr(),
            "streamed invocations must reuse sign storage for repeated K"
        );
        assert_eq!(streamed_quant, full_quant);
        assert_eq!(delta, full_delta);
        assert_eq!(
            mlx_core::utils::gguf_import::gate::manifest(&streamed),
            mlx_core::utils::gguf_import::gate::manifest(&full)
        );
        assert_eq!(rotations.len(), full_rotations.len());
        for (key, rotation) in rotations {
            assert_eq!(rotation.block_size, full_rotations[&key].block_size);
            assert_eq!(
                rotation.gdn_permutation,
                full_rotations[&key].gdn_permutation
            );
            assert_eq!(
                rotation.signs.to_float32().unwrap().to_vec(),
                full_rotations[&key].signs.to_float32().unwrap().to_vec()
            );
        }
    }

    #[test]
    fn clef_streamed_residency_reuses_buffers_and_matches_full_map() {
        use mlx_core::array::memory::{FreeReleasedSources, TEST_CLEAR_CACHE_CALLS};
        let label = "clef_streamed_residency_reuses_buffers_and_matches_full_map";
        let Some((mut before, default_plq)) = clef_affine_fixture(label) else {
            return;
        };
        // A second complete layer, with one Hadamard-eligible projection.
        for (key, value) in before.clone() {
            if key.starts_with("layers.0.") {
                before.insert(key.replacen("layers.0.", "layers.1.", 1), value);
            }
        }
        let dense = clef_dense_or_skip(label, 64, 1024, 71).unwrap();
        insert_affine_group(
            &mut before,
            "layers.1.linear_attn.in_proj_qkvz",
            &dense,
            8,
            32,
        );
        for residency in [
            ClefResidency::Sym8,
            ClefResidency::NativeQuant,
            ClefResidency::Bf16,
        ] {
            let source_quant = HashMap::from([
                ("layers.0.linear_attn.out_proj".to_string(), clef_sym8_plq()),
                ("layers.1.linear_attn.out_proj".to_string(), clef_sym8_plq()),
            ]);
            let mut full = before.clone();
            let mut full_quant = source_quant.clone();
            let (full_rotations, full_delta) =
                apply_clef_residency(&mut full, &mut full_quant, default_plq, residency).unwrap();
            let mut streamed = before.clone();
            let mut streamed_quant = source_quant;
            let mut rotations = HashMap::new();
            let mut delta = 0;
            {
                let _free = FreeReleasedSources::enable(true);
                let start = TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
                for layer in ["layers.0.", "layers.1."] {
                    let keys: Vec<_> = streamed
                        .keys()
                        .filter(|k| k.starts_with(layer))
                        .cloned()
                        .collect();
                    let mut part = keys
                        .into_iter()
                        .map(|key| {
                            let array = streamed.remove(&key).unwrap();
                            (key, array)
                        })
                        .collect();
                    let (part_rotations, part_delta) = apply_clef_residency_impl(
                        &mut part,
                        &mut streamed_quant,
                        default_plq,
                        residency,
                        false,
                    )
                    .unwrap();
                    MxArray::eval_arrays_with_context(&part.values().collect::<Vec<_>>(), label)
                        .unwrap();
                    rotations.extend(part_rotations);
                    delta += part_delta;
                    streamed.extend(part);
                }
                assert_eq!(
                    TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get),
                    start,
                    "streaming must retain scratch for subsequent source reads"
                );
                mlx_core::array::memory::free_released_sources();
                assert_eq!(
                    TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get),
                    start + 1,
                    "the outer preload guard must still protect installation"
                );
            }
            let start = TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
            mlx_core::array::memory::free_released_sources();
            assert_eq!(
                TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get),
                start,
                "guard leaked"
            );
            assert_eq!(streamed_quant, full_quant);
            assert_eq!(delta, full_delta);
            assert_eq!(
                mlx_core::utils::gguf_import::gate::manifest(&streamed),
                mlx_core::utils::gguf_import::gate::manifest(&full)
            );
            assert_eq!(rotations.len(), full_rotations.len());
            for (key, rotation) in rotations {
                assert_eq!(rotation.block_size, full_rotations[&key].block_size);
                assert_eq!(
                    rotation.signs.to_float32().unwrap().to_vec(),
                    full_rotations[&key].signs.to_float32().unwrap().to_vec()
                );
            }
        }
    }

    #[test]
    fn clef_sym8_residency_requantizes_affine_backbone_and_leaves_head_and_ba() {
        let label = "clef_sym8_residency_requantizes_affine_backbone_and_leaves_head_and_ba";
        let Some((before, default_plq)) = clef_affine_fixture(label) else {
            return;
        };
        let mut params = before.clone();
        let mut per_layer_quant = HashMap::from([
            // A split-key override, as a GGUF import's per-tensor entries.
            ("layers.0.linear_attn.in_proj_qkv".to_string(), default_plq),
            ("layers.0.linear_attn.in_proj_z".to_string(), default_plq),
            ("layers.0.linear_attn.out_proj".to_string(), clef_sym8_plq()),
        ]);

        let (_, byte_delta) = apply_clef_residency(
            &mut params,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
        )
        .unwrap();
        // The returned delta is the map's real byte change (the loader adds
        // it to the count it took before the pre-pass).
        assert_eq!(
            byte_delta,
            map_nbytes(&params) - map_nbytes(&before),
            "byte delta"
        );
        assert!(
            byte_delta != 0,
            "the 8-bit g32 groups do not requantize byte-neutral"
        );

        // (a) the affine groups became sym8 storage with a Sym8 override.
        for (prefix, n, k) in [
            ("layers.0.mlp.gate_proj", 64, 128),
            ("layers.0.mlp.up_proj", 64, 128),
            ("layers.0.mlp.down_proj", 128, 64),
            ("layers.0.linear_attn.in_proj_qkvz", 96, 128),
        ] {
            let w = params.get(&format!("{prefix}.weight")).expect("weight");
            assert_eq!(w.dtype().unwrap(), DType::Int8, "{prefix} weight dtype");
            assert_eq!(
                w.shape().unwrap().as_ref(),
                &[n, k],
                "{prefix} weight shape"
            );
            let s = params.get(&format!("{prefix}.scales")).expect("scales");
            assert_eq!(s.dtype().unwrap(), DType::Float32, "{prefix} scales dtype");
            assert_eq!(s.shape().unwrap().as_ref(), &[n], "{prefix} scales shape");
            assert!(
                !params.contains_key(&format!("{prefix}.biases")),
                "{prefix} biases"
            );
            assert_eq!(
                per_layer_quant.get(prefix),
                Some(&clef_sym8_plq()),
                "{prefix} plq"
            );
            // The merged-key entry wins over the split-key overrides.
            assert_eq!(
                resolve_plq_for(&per_layer_quant, prefix, default_plq).mode,
                PerLayerMode::Sym8
            );
        }
        // (b) in_proj_ba is dense bf16 (the sym8 ladder excludes it); the
        // embedding and lm_head keep their packed groups.
        assert_dense_bf16(&params, "layers.0.linear_attn.in_proj_ba", &[8, 128]);
        assert!(!per_layer_quant.contains_key("layers.0.linear_attn.in_proj_ba"));
        assert_affine_untouched(&before, &params, "embedding");
        assert_affine_untouched(&before, &params, "lm_head");
        // (c) sym8-stored out_proj goes dense bf16 (per-row scale already
        // spent the budget; measured over the gate as stored and rotated);
        // the norm is left as stored.
        assert_dense_bf16(&params, "layers.0.linear_attn.out_proj", &[64, 128]);
        assert!(!per_layer_quant.contains_key("layers.0.linear_attn.out_proj"));
        assert_eq!(
            params["layers.0.input_layernorm.weight"].dtype().unwrap(),
            DType::BFloat16
        );

        // (e) requant error is within int8 rounding of the dequantized
        // affine source: |w - s[n] * q[n,k]| <= s[n] / 2 (+ bf16 half-ULP
        // slack, since `dequantize_source_head` rounds to bf16 whereas CUDA's
        // fused `quantize_weight_q8` dequantizes directly in fp32).
        let prefix = "layers.0.mlp.gate_proj";
        let source = dequantize_source_head(&before, prefix, default_plq)
            .unwrap()
            .expect("affine source dequantizes")
            .astype(DType::Float32)
            .unwrap();
        source.eval();
        let w = source.to_float32().unwrap();
        let q = params[&format!("{prefix}.weight")]
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let s = params[&format!("{prefix}.scales")].to_float32().unwrap();
        let (n, k) = (64usize, 128usize);
        for row in 0..n {
            let scale = s[row];
            assert!(scale > 0.0, "row {row} scale {scale}");
            for col in 0..k {
                let i = row * k + col;
                assert!(q[i].abs() <= 127.0, "q[{row},{col}] = {}", q[i]);
                let err = (w[i] - scale * q[i]).abs();
                let limit = scale / 2.0 + w[i].abs() / 256.0 + 1e-6;
                assert!(
                    err <= limit,
                    "row {row} col {col}: |w - s*q| = {err} > limit = {limit} (s/2 = {}, |w| = {})",
                    scale / 2.0,
                    w[i].abs()
                );
            }
        }

        // The rewritten group builds through the loader's Sym8 arm. The int8
        // kernels need gen >= 17 (`try_build_sym8_quantized_linear` fail-louds
        // below it), so only the storage contract is checked on older GPUs.
        let plq = resolve_plq_for(&per_layer_quant, prefix, default_plq);
        ensure_int8_storage_resolves_sym8(&params, prefix, plq.mode, "qwen3_5").unwrap();
        let gpu_gen = unsafe { mlx_sys::mlx_gpu_architecture_gen() };
        if gpu_gen < 17 && !mlx_core::accelerator::cuda_sym8_available() {
            eprintln!(
                "[{label}] SKIP sym8 build: gpu gen {gpu_gen} < 17 and CUDA SM >= 8.0 unavailable"
            );
            return;
        }
        let ql = try_build_sym8_quantized_linear(&params, prefix)
            .unwrap()
            .expect("sym8 group builds");
        assert_eq!(ql.mode(), mlx_core::models::quantized_linear::SYM8_MODE);
        assert_eq!(ql.bits(), SYM8_BITS);
        assert_eq!(ql.group_size(), SYM8_GROUP_SIZE);
    }

    #[test]
    fn clef_sym8_residency_fails_loud_on_missing_affine_biases() {
        let label = "clef_sym8_residency_fails_loud_on_missing_affine_biases";
        let Some((before, default_plq)) = clef_affine_fixture(label) else {
            return;
        };
        let prefix = "layers.0.linear_attn.in_proj_qkvz";
        let mut params = before;
        assert!(params.remove(&format!("{prefix}.biases")).is_some());

        // `try_cuda_q8_source` must never treat a missing `.biases` tensor as 0.0.
        assert!(
            try_cuda_q8_source(&params, prefix, default_plq)
                .unwrap()
                .is_none(),
            "try_cuda_q8_source must decline an affine Q8_0 group missing .biases"
        );

        for residency in [ClefResidency::Sym8, ClefResidency::Bf16] {
            let mut work = params.clone();
            let mut per_layer_quant =
                HashMap::from([("layers.0.linear_attn.out_proj".to_string(), clef_sym8_plq())]);
            let err =
                match apply_clef_residency(&mut work, &mut per_layer_quant, default_plq, residency)
                {
                    Err(e) => e,
                    Ok(_) => panic!("affine group missing .biases must fail loud"),
                };
            assert!(
                err.reason.contains(prefix) && err.reason.contains(".biases"),
                "{residency:?}: unexpected error: {}",
                err.reason
            );
        }
    }

    #[test]
    fn clef_residency_leaves_unquantized_checkpoint_untouched() {
        let label = "clef_residency_leaves_unquantized_checkpoint_untouched";
        let mut params = HashMap::new();
        for (prefix, n, k, seed) in [
            ("layers.0.mlp.up_proj", 32, 64, 11),
            ("layers.0.mlp.down_proj", 32, 24, 12),
            ("layers.0.linear_attn.in_proj_b", 4, 64, 13),
            ("embedding", 16, 64, 14),
            ("lm_head", 16, 64, 15),
        ] {
            let Some(dense) = clef_dense_or_skip(label, n, k, seed) else {
                return;
            };
            params.insert(format!("{prefix}.weight"), dense);
        }
        params.insert(
            "final_norm.weight".to_string(),
            MxArray::ones(&[64], Some(DType::BFloat16)).unwrap(),
        );
        let default_plq = default_per_layer_quant(
            DEFAULT_QUANT_BITS,
            DEFAULT_QUANT_GROUP_SIZE,
            PerLayerMode::Affine,
        );
        let mut expected: Vec<&String> = params.keys().collect();
        expected.sort();

        for residency in [
            ClefResidency::Sym8,
            ClefResidency::NativeQuant,
            ClefResidency::Bf16,
        ] {
            let mut untouched = params.clone();
            let mut per_layer_quant = HashMap::new();
            let (transforms, byte_delta) =
                apply_clef_residency(&mut untouched, &mut per_layer_quant, default_plq, residency)
                    .unwrap();
            let mut keys: Vec<&String> = untouched.keys().collect();
            keys.sort();
            assert_eq!(keys, expected, "{residency:?}");
            assert!(
                untouched
                    .values()
                    .all(|w| w.dtype().unwrap() == DType::BFloat16),
                "{residency:?}"
            );
            assert!(per_layer_quant.is_empty(), "{residency:?}");
            assert!(transforms.is_empty(), "{residency:?}");
            assert_eq!(byte_delta, 0, "{residency:?}");
        }
    }

    /// The loader-level contract for sym8 residency on a GGUF-shaped layer:
    /// the GDN installs a sym8 `in_proj_qkvz` beside a dense bf16
    /// `in_proj_ba` (unfused pair, the combination a `mlx convert --q-mode
    /// sym8` checkpoint also produces), `out_proj` and the MLP are sym8, and
    /// `finalize_after_load` accepts the mix.
    #[test]
    fn clef_sym8_residency_installs_sym8_projections_beside_dense_in_proj_ba() {
        let label = "clef_sym8_residency_installs_sym8_projections_beside_dense_in_proj_ba";
        if unsafe { mlx_sys::mlx_gpu_architecture_gen() } < 17
            && !mlx_core::accelerator::cuda_sym8_available()
        {
            eprintln!("[{label}] SKIP: gpu gen < 17 and CUDA SM >= 8.0 unavailable");
            return;
        }
        let cfg = no_mtp_layer_cfg(); // hidden 64, intermediate 128, GDN layer 0
        let mut inner = match Qwen35Inner::new(cfg.clone()) {
            Ok(inner) => inner,
            Err(error) => {
                let message = error.reason.to_string();
                if message.contains("Metal")
                    || message.contains("device")
                    || message.contains("LayerKVPool")
                {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {message}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {message}");
            }
        };
        // GDN at this config: key_dim 32, value_dim 64 -> qkvz 192 rows, ba 8.
        let mut params = HashMap::new();
        for (prefix, n, k, seed) in [
            ("layers.0.linear_attn.in_proj_qkvz", 192, 64, 21),
            ("layers.0.linear_attn.in_proj_ba", 8, 64, 22),
            ("layers.0.linear_attn.out_proj", 64, 64, 23),
            ("layers.0.mlp.gate_proj", 128, 64, 24),
            ("layers.0.mlp.up_proj", 128, 64, 25),
            ("layers.0.mlp.down_proj", 64, 128, 26),
        ] {
            let Some(dense) = clef_dense_or_skip(label, n, k, seed) else {
                return;
            };
            insert_affine_group(&mut params, prefix, &dense, 8, 32);
        }

        let error = apply_weights_inner_with_residency(
            &mut inner,
            &mut params,
            &cfg,
            8,
            32,
            Some(PerLayerMode::Affine),
            &HashMap::new(),
            false,
            None,
            Some(ClefResidency::Sym8),
            None,
            false,
        )
        .expect_err("the intentionally partial checkpoint must fail completeness validation");
        assert!(
            error.reason.contains("missing mandatory weights"),
            "must reach the final completeness gate: {}",
            error.reason
        );

        let layer = &inner.layers[0];
        let AttentionType::Linear(gdn) = &layer.attn else {
            panic!("layer 0 must be a GDN layer");
        };
        let sym8 = mlx_core::models::quantized_linear::SYM8_MODE.to_string();
        assert_eq!(gdn.in_proj_modes(), (Some(sym8.clone()), None, None));
        assert_eq!(gdn.out_proj_mode(), Some(sym8.as_str()));
        match &layer.mlp {
            MLPType::Dense(MLPVariant::Quantized {
                gate_proj,
                up_proj,
                down_proj,
                gate_up,
            }) => {
                for ql in [gate_proj, up_proj, down_proj] {
                    assert_eq!(ql.mode(), sym8);
                }
                assert_eq!(
                    gate_up.is_some(),
                    mlx_core::accelerator::cuda_sym8_available(),
                    "sym8 projections row-merge on CUDA SM >= 8.0 and stay separate on Metal"
                );
            }
            _ => panic!("layer 0 MLP must be quantized"),
        }
    }

    /// A mixed MLP (packed `gate|up`, dense `down`) must not come out as sym8
    /// `gate|up` beside a dense `down`: the MLP installs all-or-nothing and
    /// the dense fallback refuses int8 bytes. The pre-pass sends the whole
    /// MLP to bf16 while the GDN projections still requantize.
    #[test]
    fn clef_sym8_residency_keeps_a_mixed_mlp_dense() {
        let label = "clef_sym8_residency_keeps_a_mixed_mlp_dense";
        if unsafe { mlx_sys::mlx_gpu_architecture_gen() } < 17
            && !mlx_core::accelerator::cuda_sym8_available()
        {
            eprintln!("[{label}] SKIP: gpu gen < 17 and CUDA SM >= 8.0 unavailable");
            return;
        }
        let cfg = no_mtp_layer_cfg(); // hidden 64, intermediate 128, GDN layer 0
        let mut inner = match Qwen35Inner::new(cfg.clone()) {
            Ok(inner) => inner,
            Err(error) => {
                let message = error.reason.to_string();
                if message.contains("Metal")
                    || message.contains("device")
                    || message.contains("LayerKVPool")
                {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {message}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {message}");
            }
        };
        let mut params = HashMap::new();
        for (prefix, n, k, seed) in [
            ("layers.0.linear_attn.in_proj_qkvz", 192, 64, 51),
            ("layers.0.linear_attn.in_proj_ba", 8, 64, 52),
            ("layers.0.linear_attn.out_proj", 64, 64, 53),
            ("layers.0.mlp.gate_proj", 128, 64, 54),
            ("layers.0.mlp.up_proj", 128, 64, 55),
        ] {
            let Some(dense) = clef_dense_or_skip(label, n, k, seed) else {
                return;
            };
            insert_affine_group(&mut params, prefix, &dense, 8, 32);
        }
        let Some(down) = clef_dense_or_skip(label, 64, 128, 56) else {
            return;
        };
        params.insert("layers.0.mlp.down_proj.weight".to_string(), down);

        // Unit level: the two packed MLP members dequantize instead.
        let mut check = params.clone();
        let mut per_layer_quant = HashMap::new();
        let default_plq = PerLayerQuant {
            bits: 8,
            group_size: 32,
            mode: PerLayerMode::Affine,
            input_amax: None,
            layout: Default::default(),
        };
        apply_clef_residency(
            &mut check,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
        )
        .unwrap();
        assert_dense_bf16(&check, "layers.0.mlp.gate_proj", &[128, 64]);
        assert_dense_bf16(&check, "layers.0.mlp.up_proj", &[128, 64]);
        assert_dense_bf16(&check, "layers.0.mlp.down_proj", &[64, 128]);
        assert_eq!(
            check["layers.0.linear_attn.out_proj.weight"]
                .dtype()
                .unwrap(),
            DType::Int8
        );

        // All three quantized but one ineligible (plain FP8 is the one
        // packed format with no group constraint, so `down_proj` can have
        // K % 16 != 0): the whole MLP still takes bf16.
        let mut fp8 = HashMap::new();
        for (prefix, n, k, seed) in [
            ("layers.0.mlp.gate_proj", 32, 64, 57),
            ("layers.0.mlp.up_proj", 32, 64, 58),
            ("layers.0.mlp.down_proj", 64, 24, 59),
            ("layers.0.linear_attn.out_proj", 64, 64, 60),
        ] {
            let Some(dense) = clef_dense_or_skip(label, n, k, seed) else {
                return;
            };
            let (w, s) =
                mlx_core::quant::fp8_weight::quantize_per_output_channel(&dense, prefix).unwrap();
            fp8.insert(format!("{prefix}.weight"), w);
            fp8.insert(format!("{prefix}.scales"), s);
        }
        let fp8_plq = PerLayerQuant {
            bits: 8,
            group_size: 1,
            mode: PerLayerMode::Fp8E4m3,
            input_amax: None,
            layout: Default::default(),
        };
        let mut per_layer_quant = HashMap::new();
        apply_clef_residency(&mut fp8, &mut per_layer_quant, fp8_plq, ClefResidency::Sym8).unwrap();
        assert_dense_bf16(&fp8, "layers.0.mlp.gate_proj", &[32, 64]);
        assert_dense_bf16(&fp8, "layers.0.mlp.up_proj", &[32, 64]);
        assert_dense_bf16(&fp8, "layers.0.mlp.down_proj", &[64, 24]);
        assert_eq!(
            fp8["layers.0.linear_attn.out_proj.weight"].dtype().unwrap(),
            DType::Int8,
            "a unit of one still requantizes"
        );

        // One member already stored sym8 (`mlx convert --q-mode sym8` with a
        // per-layer affine fallback beside it): it goes dense, so the whole
        // MLP does.
        let mut mixed = HashMap::new();
        for (prefix, n, k, seed) in [
            ("layers.0.mlp.gate_proj", 32, 64, 61),
            ("layers.0.mlp.down_proj", 64, 32, 62),
        ] {
            let Some(dense) = clef_dense_or_skip(label, n, k, seed) else {
                return;
            };
            insert_affine_group(&mut mixed, prefix, &dense, 8, 32);
        }
        let Some(up) = clef_dense_or_skip(label, 32, 64, 63) else {
            return;
        };
        let (q, s) = mlx_core::convert::sym8_quantize_store(&up, "layers.0.mlp.up_proj").unwrap();
        mixed.insert("layers.0.mlp.up_proj.weight".to_string(), q);
        mixed.insert("layers.0.mlp.up_proj.scales".to_string(), s);
        let mut per_layer_quant =
            HashMap::from([("layers.0.mlp.up_proj".to_string(), clef_sym8_plq())]);
        apply_clef_residency(
            &mut mixed,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
        )
        .unwrap();
        assert_dense_bf16(&mixed, "layers.0.mlp.gate_proj", &[32, 64]);
        assert_dense_bf16(&mixed, "layers.0.mlp.up_proj", &[32, 64]);
        assert_dense_bf16(&mixed, "layers.0.mlp.down_proj", &[64, 32]);
        assert!(per_layer_quant.is_empty());

        // A malformed stored-sym8 pair fails loud instead of decoding into a
        // silently wrong dense weight (the builder this path bypasses would
        // have rejected each of these).
        let (q, s) = mlx_core::convert::sym8_quantize_store(&up, "layers.0.mlp.up_proj").unwrap();
        let sym8_only = HashMap::from([("layers.0.mlp.up_proj".to_string(), clef_sym8_plq())]);
        for (what, weight, scales, biases) in [
            (
                "[1] scale",
                q.clone(),
                MxArray::ones(&[1], Some(DType::Float32)).unwrap(),
                None,
            ),
            (
                "bf16 scales",
                q.clone(),
                s.astype(DType::BFloat16).unwrap(),
                None,
            ),
            (
                "stray biases",
                q.clone(),
                s.clone(),
                Some(MxArray::zeros(&[32], Some(DType::Float32)).unwrap()),
            ),
        ] {
            let mut bad = HashMap::from([
                ("layers.0.mlp.up_proj.weight".to_string(), weight),
                ("layers.0.mlp.up_proj.scales".to_string(), scales),
            ]);
            if let Some(b) = biases {
                bad.insert("layers.0.mlp.up_proj.biases".to_string(), b);
            }
            let Err(err) = apply_clef_residency(
                &mut bad,
                &mut sym8_only.clone(),
                default_plq,
                ClefResidency::Sym8,
            ) else {
                panic!("{what}: a malformed sym8 pair must fail loud");
            };
            assert!(
                err.reason.contains("sym8 layer 'layers.0.mlp.up_proj'"),
                "{what}: {}",
                err.reason
            );
        }

        // Loader level: the layer installs (dense MLP, sym8 GDN) and reaches
        // the completeness gate instead of the dense fallback's dtype guard.
        let error = apply_weights_inner_with_residency(
            &mut inner,
            &mut params,
            &cfg,
            8,
            32,
            Some(PerLayerMode::Affine),
            &HashMap::new(),
            false,
            None,
            Some(ClefResidency::Sym8),
            None,
            false,
        )
        .expect_err("the intentionally partial checkpoint must fail completeness validation");
        assert!(
            error.reason.contains("missing mandatory weights"),
            "must reach the final completeness gate: {}",
            error.reason
        );
        let layer = &inner.layers[0];
        let AttentionType::Linear(gdn) = &layer.attn else {
            panic!("layer 0 must be a GDN layer");
        };
        let sym8 = mlx_core::models::quantized_linear::SYM8_MODE.to_string();
        assert_eq!(gdn.in_proj_modes(), (Some(sym8.clone()), None, None));
        assert_eq!(gdn.out_proj_mode(), Some(sym8.as_str()));
        match &layer.mlp {
            MLPType::Dense(MLPVariant::Standard(mlp)) => {
                assert_eq!(mlp.get_gate_proj_weight().dtype().unwrap(), DType::BFloat16);
                assert_eq!(mlp.get_down_proj_weight().dtype().unwrap(), DType::BFloat16);
            }
            _ => panic!("a mixed MLP must install dense"),
        }
    }

    #[test]
    fn clef_bf16_residency_dequantizes_backbone_and_keeps_tables() {
        let label = "clef_bf16_residency_dequantizes_backbone_and_keeps_tables";
        let Some((before, default_plq)) = clef_affine_fixture(label) else {
            return;
        };
        let overrides = HashMap::from([
            ("layers.0.mlp.gate_proj".to_string(), default_plq),
            ("layers.0.linear_attn.out_proj".to_string(), clef_sym8_plq()),
        ]);

        // bf16: every affine AND sym8 backbone group is decoded to dense
        // bf16 and its override dropped; embedding and lm_head stay.
        let mut params = before.clone();
        let mut per_layer_quant = overrides.clone();
        let (_, byte_delta) = apply_clef_residency(
            &mut params,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Bf16,
        )
        .unwrap();
        assert_eq!(
            byte_delta,
            map_nbytes(&params) - map_nbytes(&before),
            "byte delta"
        );
        assert!(byte_delta > 0, "8-bit packed -> bf16 grows the map");
        assert_dense_bf16(&params, "layers.0.mlp.gate_proj", &[64, 128]);
        assert_dense_bf16(&params, "layers.0.linear_attn.in_proj_qkvz", &[96, 128]);
        assert_dense_bf16(&params, "layers.0.linear_attn.in_proj_ba", &[8, 128]);
        assert!(!per_layer_quant.contains_key("layers.0.mlp.gate_proj"));
        assert_dense_bf16(&params, "layers.0.linear_attn.out_proj", &[64, 128]);
        assert!(!per_layer_quant.contains_key("layers.0.linear_attn.out_proj"));
        assert_affine_untouched(&before, &params, "embedding");
        assert_affine_untouched(&before, &params, "lm_head");
    }

    #[test]
    fn clef_sym8_rotation_signs_are_deterministic_per_width() {
        for k in [1024usize, 2048, 4096] {
            let a = clef_sym8_sign_values(k);
            let b = clef_sym8_sign_values(k);
            assert_eq!(a, b, "K={k} must be deterministic");
            assert_eq!(a.len(), k);
            assert!(a.iter().all(|&v| v == 1.0 || v == -1.0), "K={k} ±1 only");
            let plus = a.iter().filter(|&&v| v == 1.0).count();
            assert!(
                (k * 2 / 5..=k * 3 / 5).contains(&plus),
                "K={k}: {plus} of {k} are +1 — not a sign flip"
            );
        }
        assert_ne!(
            clef_sym8_sign_values(1024),
            clef_sym8_sign_values(2048)[..1024],
            "widths must not share a prefix"
        );

        let Some(_) = clef_dense_or_skip("clef_sym8_rotation_signs", 1, 16, 1) else {
            return;
        };
        let mut cache = HashMap::new();
        let t1 = clef_sym8_transform(1024, &mut cache).unwrap().unwrap();
        let t2 = clef_sym8_transform(1024, &mut cache).unwrap().unwrap();
        assert_eq!(
            t1.signs.as_raw_ptr(),
            t2.signs.as_raw_ptr(),
            "one array per width"
        );
        assert_eq!(t1.block_size, 1024);
        assert!(t1.gdn_permutation.is_none());
        assert_eq!(t1.signs.dtype().unwrap(), DType::Float32);
        assert_eq!(t1.signs.shape().unwrap().as_ref(), &[1024]);
        assert!(
            t1.signs.ensure_cuda_device().unwrap().is_none(),
            "sym8 signs must already be resident in CUDA device memory on CUDA"
        );
        assert_eq!(cache.len(), 1);
        assert_eq!(
            t1.signs.to_float32().unwrap().as_ref(),
            &clef_sym8_sign_values(1024)[..]
        );
        assert!(clef_sym8_transform(1040, &mut cache).unwrap().is_none());
        assert!(clef_sym8_transform(512, &mut cache).unwrap().is_none());
        assert!(clef_sym8_transform(0, &mut cache).unwrap().is_none());
        assert_eq!(cache.len(), 1);
    }

    /// bf16 `[m, k]` activations with per-column outliers (the pattern the
    /// per-token int8 quant suffers from), as the backbone produces.
    fn clef_outlier_x_or_skip(label: &str, m: i64, k: i64, seed: u32) -> Option<MxArray> {
        let mut state = seed;
        let mut lcg = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        };
        let data: Vec<f32> = (0..m * k)
            .map(|i| {
                let v = lcg();
                if i % k % 131 == 0 { v * 40.0 } else { v }
            })
            .collect();
        match MxArray::from_float32(&data, &[m, k]).and_then(|a| a.astype(DType::BFloat16)) {
            Ok(a) => Some(a),
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return None;
                }
                panic!("unexpected array construction failure in {label}: {msg}");
            }
        }
    }

    fn max_abs_f32(a: &MxArray) -> f32 {
        a.eval();
        a.to_float32()
            .unwrap()
            .iter()
            .fold(0f32, |acc, v| acc.max(v.abs()))
    }

    /// A `K % 1024 == 0` projection requantizes from the rotated weight and
    /// its built linear carries the matching transform: (a) the rotation
    /// identity `(x H_s)(W H_s)^T == x W^T` holds on dense matmuls, (b) the
    /// rotated sym8 forward matches the dense bf16 forward of the ORIGINAL
    /// weight within the W8A8 tolerance, (c) `K % 1024 != 0` requantizes
    /// without a transform.
    #[test]
    fn clef_sym8_rotation_requantizes_rotated_weight_and_attaches_transform() {
        let label = "clef_sym8_rotation_requantizes_rotated_weight_and_attaches_transform";
        if unsafe { mlx_sys::mlx_gpu_architecture_gen() } < 17
            && !mlx_core::accelerator::cuda_sym8_available()
        {
            eprintln!("[{label}] SKIP: gpu gen < 17 and CUDA SM >= 8.0 unavailable");
            return;
        }
        // The fixture is stored affine 8-bit g32, as the published Clef
        // GGUFs import; the pre-pass only rewrites quantized checkpoints.
        let default_plq = PerLayerQuant {
            bits: 8,
            group_size: 32,
            mode: PerLayerMode::Affine,
            input_amax: None,
            layout: Default::default(),
        };
        let (m, n) = (8i64, 48i64);
        for k in [1024i64, 2048] {
            let prefix = "layers.0.self_attn.q_proj";
            let Some(source) = clef_dense_or_skip(label, n, k, 31) else {
                return;
            };
            let Some(x) = clef_outlier_x_or_skip(label, m, k, 32) else {
                return;
            };
            let mut params = HashMap::new();
            insert_affine_group(&mut params, prefix, &source, 8, 32);
            // The dense reference is what the pre-pass requantizes from.
            let dense = dequantize_source_head(&params, prefix, default_plq)
                .unwrap()
                .expect("affine source dequantizes");
            let dense_f32 = dense.astype(DType::Float32).unwrap();
            let x_f32 = x.astype(DType::Float32).unwrap();
            let y_ref = x_f32
                .matmul(&dense_f32.transpose(Some(&[1, 0])).unwrap())
                .unwrap();
            let y_scale = max_abs_f32(&y_ref);

            // (a) the rotation identity, in f32 and with a bf16 activation.
            let mut cache = HashMap::new();
            let t = clef_sym8_transform(k, &mut cache).unwrap().unwrap();
            let w_rot = t.apply(&dense_f32, false).unwrap();
            assert_eq!(w_rot.dtype().unwrap(), DType::Float32);
            let y_rot = t
                .apply(&x_f32, false)
                .unwrap()
                .matmul(&w_rot.transpose(Some(&[1, 0])).unwrap())
                .unwrap();
            let identity_err = max_abs_f32(&y_rot.sub(&y_ref).unwrap()) / y_scale;
            // Two f32 GEMMs at the GPU's reduced-precision f32 rate (~1e-3
            // relative on gen 17); a wrong scale or sign would be O(1).
            assert!(
                identity_err < 2e-3,
                "K={k}: f32 identity error {identity_err}"
            );
            let x_rot_bf16 = t.apply(&x, false).unwrap();
            assert_eq!(x_rot_bf16.dtype().unwrap(), DType::BFloat16);
            let y_rot_bf16 = x_rot_bf16
                .astype(DType::Float32)
                .unwrap()
                .matmul(&w_rot.transpose(Some(&[1, 0])).unwrap())
                .unwrap();
            let identity_err_bf16 = max_abs_f32(&y_rot_bf16.sub(&y_ref).unwrap()) / y_scale;
            assert!(
                identity_err_bf16 < 1e-2,
                "K={k}: bf16-activation identity error {identity_err_bf16}"
            );

            // (b) sym8 forwards, unrotated vs rotated, against the dense
            // reference. The unrotated baseline is plain sym8 storage of the
            // same dense weight; the rotated one is what the pre-pass makes.
            let mut errors = Vec::new();
            {
                let (q, s) = mlx_core::convert::sym8_quantize_store(&dense, prefix).unwrap();
                let plain = HashMap::from([
                    (format!("{prefix}.weight"), q),
                    (format!("{prefix}.scales"), s),
                ]);
                let ql = try_build_sym8_quantized_linear(&plain, prefix)
                    .unwrap()
                    .expect("sym8 group builds");
                assert!(!ql.has_hadamard());
                let y = ql.forward(&x).unwrap();
                assert_eq!(y.shape().unwrap().as_ref(), &[m, n]);
                errors.push(
                    max_abs_f32(&y.astype(DType::Float32).unwrap().sub(&y_ref).unwrap()) / y_scale,
                );
            }
            {
                let mut per_layer_quant = HashMap::new();
                let (transforms, _) = apply_clef_residency(
                    &mut params,
                    &mut per_layer_quant,
                    default_plq,
                    ClefResidency::Sym8,
                )
                .unwrap();
                assert_eq!(
                    params[&format!("{prefix}.weight")].dtype().unwrap(),
                    DType::Int8
                );
                assert_eq!(per_layer_quant.get(prefix), Some(&clef_sym8_plq()));
                assert_eq!(transforms.len(), 1, "K={k}: one rotated projection");
                let t = transforms.get(prefix).expect("transform under the prefix");
                assert_eq!(t.signs.shape_at(0).unwrap(), k);
                let ql = try_build_sym8_quantized_linear(&params, prefix)
                    .unwrap()
                    .expect("sym8 group builds")
                    .with_sym8_hadamard(t.clone())
                    .unwrap();
                assert!(ql.has_hadamard());
                let y = ql.forward(&x).unwrap();
                assert_eq!(y.dtype().unwrap(), DType::BFloat16, "forward stays bf16");
                assert_eq!(y.shape().unwrap().as_ref(), &[m, n]);
                errors.push(
                    max_abs_f32(&y.astype(DType::Float32).unwrap().sub(&y_ref).unwrap()) / y_scale,
                );
            }
            eprintln!(
                "[{label}] K={k}: max|Δy|/max|y| unrotated={:.3e} rotated={:.3e}",
                errors[0], errors[1]
            );
            assert!(
                errors[1] < 5e-2,
                "K={k}: rotated sym8 vs dense relative error {}",
                errors[1]
            );
        }

        // (c) K % 1024 != 0 (1056 = 33 affine groups of 32): sym8 without a
        // transform.
        let prefix = "layers.0.self_attn.o_proj";
        let Some(dense) = clef_dense_or_skip(label, n, 1056, 33) else {
            return;
        };
        let mut params = HashMap::new();
        insert_affine_group(&mut params, prefix, &dense, 8, 32);
        let mut per_layer_quant = HashMap::new();
        let (transforms, _) = apply_clef_residency(
            &mut params,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
        )
        .unwrap();
        assert!(transforms.is_empty());
        assert_eq!(
            params[&format!("{prefix}.weight")].dtype().unwrap(),
            DType::Int8
        );
        assert_eq!(per_layer_quant.get(prefix), Some(&clef_sym8_plq()));

        // `with_sym8_hadamard` refuses a width mismatch, a non-1024 block_size,
        // and a non-sym8 linear.
        let mut cache = HashMap::new();
        let t = clef_sym8_transform(1024, &mut cache).unwrap().unwrap();
        let ql = try_build_sym8_quantized_linear(&params, prefix)
            .unwrap()
            .expect("sym8 group builds");
        assert!(ql.with_sym8_hadamard(t.clone()).is_err());
        let Some(affine_src) = clef_dense_or_skip(label, 16, 1024, 34) else {
            return;
        };
        let (sym8_q, sym8_s) =
            mlx_core::convert::sym8_quantize_store(&affine_src, "p_sym8").unwrap();
        let bad_block_t =
            mlx_core::quant::prism_hadamard::HadamardTransform::new(t.signs().clone(), 64, None)
                .unwrap();
        let sym8_1024 =
            mlx_core::models::quantized_linear::QuantizedLinear::new_sym8(sym8_q, sym8_s, None);
        assert!(sym8_1024.with_sym8_hadamard(bad_block_t).is_err());
        let mut affine = HashMap::new();
        insert_affine_group(&mut affine, "p", &affine_src, 8, 32);
        let ql = try_build_quantized_linear(&affine, "p", 32, 8).expect("affine builds");
        assert!(ql.with_sym8_hadamard(t).is_err());
    }

    /// Loader-level: the transforms the pre-pass returns reach the built
    /// projections through `try_build_ql` — `K % 1024 == 0` sites carry one,
    /// the narrower `out_proj` / `down_proj` do not, and `in_proj_ba` stays
    /// dense.
    #[test]
    fn clef_sym8_rotation_reaches_installed_projections() {
        let label = "clef_sym8_rotation_reaches_installed_projections";
        if unsafe { mlx_sys::mlx_gpu_architecture_gen() } < 17
            && !mlx_core::accelerator::cuda_sym8_available()
        {
            eprintln!("[{label}] SKIP: gpu gen < 17 and CUDA SM >= 8.0 unavailable");
            return;
        }
        let mut cfg = no_mtp_layer_cfg();
        cfg.hidden_size = 1024; // GDN layer 0: key_dim 32, value_dim 64
        let mut inner = match Qwen35Inner::new(cfg.clone()) {
            Ok(inner) => inner,
            Err(error) => {
                let message = error.reason.to_string();
                if message.contains("Metal")
                    || message.contains("device")
                    || message.contains("LayerKVPool")
                {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {message}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {message}");
            }
        };
        let mut params = HashMap::new();
        for (prefix, n, k, seed) in [
            ("layers.0.linear_attn.in_proj_qkvz", 192, 1024, 41),
            ("layers.0.linear_attn.in_proj_ba", 8, 1024, 42),
            ("layers.0.linear_attn.out_proj", 1024, 64, 43),
            ("layers.0.mlp.gate_proj", 128, 1024, 44),
            ("layers.0.mlp.up_proj", 128, 1024, 45),
            ("layers.0.mlp.down_proj", 1024, 128, 46),
        ] {
            let Some(dense) = clef_dense_or_skip(label, n, k, seed) else {
                return;
            };
            insert_affine_group(&mut params, prefix, &dense, 8, 32);
        }
        let error = apply_weights_inner_with_residency(
            &mut inner,
            &mut params,
            &cfg,
            8,
            32,
            Some(PerLayerMode::Affine),
            &HashMap::new(),
            false,
            None,
            Some(ClefResidency::Sym8),
            None,
            false,
        )
        .expect_err("the intentionally partial checkpoint must fail completeness validation");
        assert!(
            error.reason.contains("missing mandatory weights"),
            "must reach the final completeness gate: {}",
            error.reason
        );
        let layer = &inner.layers[0];
        let AttentionType::Linear(gdn) = &layer.attn else {
            panic!("layer 0 must be a GDN layer");
        };
        let sym8 = mlx_core::models::quantized_linear::SYM8_MODE.to_string();
        assert_eq!(gdn.in_proj_modes(), (Some(sym8.clone()), None, None));
        assert_eq!(gdn.out_proj_mode(), Some(sym8.as_str()));
        // (qkvz, z, out_proj, ba): qkvz K=1024 rotates; out_proj K=64
        // does not; the dense ba never does.
        assert_eq!(gdn.prism_hadamard_sites(), (true, false, false, false));
        // gate/up K=1024 rotate; down K=128 does not.
        assert_eq!(layer.mlp.has_hadamard(), Some((true, true, false)));
        if let MLPType::Dense(MLPVariant::Quantized { gate_up, .. }) = &layer.mlp {
            assert_eq!(
                gate_up.is_some(),
                mlx_core::accelerator::cuda_sym8_available(),
                "sym8 projections row-merge on CUDA SM >= 8.0 and stay separate on Metal"
            );
        } else {
            panic!("layer 0 MLP must be quantized");
        }
    }

    #[test]
    fn clairic_preserve_fp32_norms_precise_f32_keeps_f32_weights() {
        let cfg = Qwen3_5Config {
            vocab_size: 16,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 2,
            intermediate_size: 64,
            rms_norm_eps: 1e-6,
            head_dim: 16,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 0,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 16,
            linear_value_head_dim: 16,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 2,
            partial_rotary_factor: 0.5,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
            qwen35_gguf_gdn_layout: None,
            kv_format: Some("bf16".to_string()),
            rope_scaling: None,
        };

        // 1. Verify sanitize_weights shifts raw HF BF16 norms in exact Float32 when
        //    preserve_fp32_norms = true.
        let mut raw_hf = HashMap::new();
        // Shape [C, 1, K] with K != 1 signals unsanitized HF checkpoint (`needs_norm_fix = true`).
        raw_hf.insert(
            "model.layers.0.linear_attn.conv1d.weight".to_string(),
            MxArray::zeros(&[96, 1, 4], Some(DType::BFloat16)).unwrap(),
        );
        let raw_vals: Vec<f32> = (0..32).map(|i| 0.003_906_25 * i as f32 - 0.1).collect();
        let raw_bf16 = MxArray::from_float32(&raw_vals, &[32])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        raw_hf.insert("model.norm.weight".to_string(), raw_bf16.clone());
        let sanitized =
            sanitize_weights(raw_hf, &cfg, &HashMap::new(), false, true).expect("sanitize_weights");
        let shifted = &sanitized["final_norm.weight"];
        assert_eq!(shifted.dtype().unwrap(), DType::Float32);
        let expected_shifted = raw_bf16
            .astype(DType::Float32)
            .unwrap()
            .add(&MxArray::scalar_float(1.0).unwrap())
            .unwrap();
        assert_eq!(
            shifted.to_float32().unwrap().to_vec(),
            expected_shifted.to_float32().unwrap().to_vec()
        );

        // 2. Verify apply_weights_inner_with_residency(..., preserve_fp32_norms = true)
        //    preserves Float32 on final_norm, input_layernorm, post_attention_layernorm,
        //    q_norm, and k_norm even when embedding compute_dtype is BFloat16.
        let mut inner = Qwen35Inner::new(cfg.clone()).expect("Qwen35Inner::new");
        let h = cfg.hidden_size as i64;
        let hd = cfg.head_dim as i64;
        let mut params = HashMap::new();
        params.insert(
            "embedding.weight".to_string(),
            MxArray::zeros(&[cfg.vocab_size as i64, h], Some(DType::BFloat16)).unwrap(),
        );
        let f32_norm_h = MxArray::from_float32(
            &(0..h)
                .map(|i| 1.0 + i as f32 * 0.001_234_5)
                .collect::<Vec<_>>(),
            &[h],
        )
        .unwrap();
        let f32_norm_hd = MxArray::from_float32(
            &(0..hd)
                .map(|i| 1.0 + i as f32 * 0.002_345_6)
                .collect::<Vec<_>>(),
            &[hd],
        )
        .unwrap();
        params.insert("final_norm.weight".to_string(), f32_norm_h.clone());
        for layer_idx in 0..2 {
            params.insert(
                format!("layers.{layer_idx}.input_layernorm.weight"),
                f32_norm_h.clone(),
            );
            params.insert(
                format!("layers.{layer_idx}.post_attention_layernorm.weight"),
                f32_norm_h.clone(),
            );
        }
        // Layer 1 is the full-attention layer (`full_attention_interval == 2`).
        params.insert(
            "layers.1.self_attn.q_norm.weight".to_string(),
            f32_norm_hd.clone(),
        );
        params.insert(
            "layers.1.self_attn.k_norm.weight".to_string(),
            f32_norm_hd.clone(),
        );

        assert_eq!(embedding_compute_dtype(&params), DType::BFloat16);

        let err = apply_weights_inner_with_residency(
            &mut inner,
            &mut params,
            &cfg,
            DEFAULT_QUANT_BITS,
            DEFAULT_QUANT_GROUP_SIZE,
            None,
            &HashMap::new(),
            false,
            None,
            None,
            None,
            true,
        )
        .expect_err(
            "partial checkpoint should fail completeness validation after installing norms",
        );
        assert!(
            err.reason.contains("missing mandatory weights"),
            "unexpected error: {}",
            err.reason
        );

        // All 5 norm types must remain Float32 (not downcast to BF16).
        assert_eq!(inner.final_norm.weight().dtype().unwrap(), DType::Float32);
        for (idx, layer) in inner.layers.iter().enumerate() {
            assert_eq!(
                layer.get_input_layernorm_weight().dtype().unwrap(),
                DType::Float32,
                "layer {idx} input_layernorm must stay Float32"
            );
            assert_eq!(
                layer.get_post_attention_layernorm_weight().dtype().unwrap(),
                DType::Float32,
                "layer {idx} post_attention_layernorm must stay Float32"
            );
            if let AttentionType::Full(attn) = &layer.attn {
                assert_eq!(
                    attn.get_q_norm_weight().dtype().unwrap(),
                    DType::Float32,
                    "layer {idx} q_norm must stay Float32"
                );
                assert_eq!(
                    attn.get_k_norm_weight().dtype().unwrap(),
                    DType::Float32,
                    "layer {idx} k_norm must stay Float32"
                );
            }
        }

        // Verify PreciseF32 policy is active on final_norm: BF16 input -> BF16 output,
        // CUDA fused residual-add matches unfused FP32 reference, and non-CUDA declines.
        assert!(inner.final_norm.is_precise_f32());
        let bf16_in = MxArray::from_float32(&vec![0.5f32; h as usize], &[1, h])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let normed = inner.final_norm.forward(&bf16_in).unwrap();
        assert_eq!(normed.dtype().unwrap(), DType::BFloat16);
        if mlx_core::accelerator::cuda_ops_available()
            && std::env::var_os("MLX_DISABLE_FUSED_ADD_RMSNORM").is_none()
        {
            let (h_fused, normed_fused) = inner
                .final_norm
                .forward_residual_add(&bf16_in, &bf16_in)
                .expect("CUDA PreciseF32 fused residual-add declined a valid contract");
            assert_eq!(h_fused.dtype().unwrap(), DType::BFloat16);
            assert_eq!(normed_fused.dtype().unwrap(), DType::BFloat16);
            assert_eq!(h_fused.shape().unwrap().as_ref(), &[1, h]);
            assert_eq!(normed_fused.shape().unwrap().as_ref(), &[1, h]);

            let h_ref = bf16_in.add(&bf16_in).unwrap();
            let h_ref_f32 = h_ref.astype(DType::Float32).unwrap();
            let normed_ref = mlx_core::nn::normalization::rms_norm_scaled(
                &h_ref_f32,
                inner.final_norm.weight(),
                inner.final_norm.eps_f32(),
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            assert_eq!(
                h_fused.to_float32().unwrap().to_vec(),
                h_ref.to_float32().unwrap().to_vec(),
                "PreciseF32 fused residual-add h mismatch"
            );
            for (got, want) in normed_fused
                .to_float32()
                .unwrap()
                .iter()
                .zip(normed_ref.to_float32().unwrap().iter())
            {
                assert!(
                    (got - want).abs() <= 1e-5,
                    "PreciseF32 fused residual-add normed mismatch: got {got}, want {want}"
                );
            }
        } else {
            assert!(
                inner
                    .final_norm
                    .forward_residual_add(&bf16_in, &bf16_in)
                    .is_none()
            );
        }
    }

    #[test]
    fn cuda_q8_g32_preserves_f16_sidecars_without_affecting_other_affine_modes() {
        let cfg = Qwen3_5Config {
            vocab_size: 16,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 2,
            intermediate_size: 64,
            rms_norm_eps: 1e-6,
            head_dim: 32,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 0,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 32,
            linear_value_head_dim: 32,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 2,
            partial_rotary_factor: 0.5,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
            qwen35_gguf_gdn_layout: None,
            kv_format: Some("bf16".to_string()),
            rope_scaling: None,
        };
        let mut inner = Qwen35Inner::new(cfg.clone()).expect("Qwen35Inner::new");
        let mut params = HashMap::new();
        params.insert(
            "embedding.weight".to_string(),
            MxArray::zeros(&[cfg.vocab_size as i64, 64], Some(DType::BFloat16)).unwrap(),
        );
        let insert_f16_affine = |params: &mut HashMap<String, MxArray>,
                                 prefix: &str,
                                 n: i64,
                                 k: i64,
                                 bits: i64,
                                 group_size: i64| {
            let w_cols = k * bits / 32;
            let g_cols = k / group_size;
            params.insert(
                format!("{prefix}.weight"),
                MxArray::zeros(&[n, w_cols], Some(DType::Uint32)).unwrap(),
            );
            params.insert(
                format!("{prefix}.scales"),
                MxArray::ones(&[n, g_cols], Some(DType::Float16)).unwrap(),
            );
            params.insert(
                format!("{prefix}.biases"),
                MxArray::zeros(&[n, g_cols], Some(DType::Float16)).unwrap(),
            );
        };
        insert_f16_affine(&mut params, "layers.0.linear_attn.out_proj", 64, 64, 8, 32);
        insert_f16_affine(&mut params, "layers.0.mlp.gate_proj", 64, 64, 8, 32);
        insert_f16_affine(&mut params, "layers.0.mlp.up_proj", 64, 64, 8, 32);
        insert_f16_affine(&mut params, "layers.0.mlp.down_proj", 64, 64, 4, 64);

        let q8_plq = PerLayerQuant {
            bits: 8,
            group_size: 32,
            mode: PerLayerMode::Affine,
            input_amax: None,
            layout: Default::default(),
        };
        let per_layer_quant = HashMap::from([
            ("layers.0.linear_attn.out_proj".to_string(), q8_plq),
            ("layers.0.mlp.gate_proj".to_string(), q8_plq),
            ("layers.0.mlp.up_proj".to_string(), q8_plq),
        ]);

        let err = apply_weights_inner_with_residency(
            &mut inner,
            &mut params,
            &cfg,
            4,
            64,
            Some(PerLayerMode::Affine),
            &per_layer_quant,
            false,
            None,
            None,
            None,
            false,
        )
        .expect_err("partial checkpoint should fail completeness validation");
        assert!(
            err.reason.contains("missing mandatory weights"),
            "unexpected error: {}",
            err.reason
        );

        let expected_q8 = if mlx_core::accelerator::cuda_ops_available() {
            DType::Float16
        } else {
            DType::Float32
        };
        let AttentionType::Linear(gdn) = &inner.layers[0].attn else {
            panic!("layer 0 must be GDN");
        };
        let LinearProj::Quantized(out_ql) = gdn.out_proj() else {
            panic!("layer 0 linear_attn.out_proj must be quantized");
        };
        assert_eq!(out_ql.get_scales().dtype().unwrap(), expected_q8);
        assert_eq!(out_ql.get_biases().unwrap().dtype().unwrap(), expected_q8);

        let MLPType::Dense(MLPVariant::Quantized {
            gate_proj,
            up_proj,
            down_proj,
            gate_up,
        }) = &inner.layers[0].mlp
        else {
            panic!("layer 0 MLP must be quantized");
        };
        assert_eq!(gate_proj.get_scales().dtype().unwrap(), expected_q8);
        assert_eq!(up_proj.get_scales().dtype().unwrap(), expected_q8);
        let merged = &gate_up.as_ref().expect("Q8_0 gate|up must merge").0;
        assert_eq!(merged.get_scales().dtype().unwrap(), expected_q8);
        assert_eq!(merged.get_biases().unwrap().dtype().unwrap(), expected_q8);
        // Non-Q8_0 affine (4-bit g64) still hoists F16 sidecars to F32 everywhere.
        assert_eq!(down_proj.get_scales().dtype().unwrap(), DType::Float32);
        assert_eq!(
            down_proj.get_biases().unwrap().dtype().unwrap(),
            DType::Float32
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_q8_sym128_retains_f16_prefill_scales_on_in_proj_ba_and_merged_proj() {
        use mlx_core::models::quantized_linear::METAL_SYM_Q8_PREFILL_CALLS;
        use std::sync::atomic::Ordering;

        let cfg = Qwen3_5Config {
            vocab_size: 16,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 2,
            intermediate_size: 64,
            rms_norm_eps: 1e-6,
            head_dim: 32,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 0,
            linear_num_value_heads: 48,
            linear_num_key_heads: 2,
            linear_key_head_dim: 32,
            linear_value_head_dim: 32,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 2,
            partial_rotary_factor: 0.5,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
            qwen35_gguf_gdn_layout: None,
            kv_format: Some("bf16".to_string()),
            rope_scaling: None,
        };
        let mut inner = Qwen35Inner::new(cfg.clone()).expect("Qwen35Inner::new");
        let mut params = HashMap::new();
        params.insert(
            "embedding.weight".to_string(),
            MxArray::zeros(&[cfg.vocab_size as i64, 64], Some(DType::BFloat16)).unwrap(),
        );
        let insert_q8_sym128 =
            |params: &mut HashMap<String, MxArray>, prefix: &str, n: i64, k: i64| {
                let scales = MxArray::ones(&[n, k / 32], Some(DType::Float16)).unwrap();
                let biases = scales.mul_scalar(-128.0).unwrap();
                params.insert(
                    format!("{prefix}.weight"),
                    MxArray::zeros(&[n, k / 4], Some(DType::Uint32)).unwrap(),
                );
                params.insert(format!("{prefix}.scales"), scales);
                params.insert(format!("{prefix}.biases"), biases);
            };
        // Layer 0 (GDN): dense BF16 `in_proj_qkvz`/`out_proj` + Q8_0 `in_proj_ba` (N=96 = 2 * 48 v_heads)
        // matching Qwen3.8-27B's hybrid K-quant/Q8_0 split where `in_proj_ba` runs standalone.
        let key_dim = i64::from(cfg.linear_num_key_heads * cfg.linear_key_head_dim);
        let value_dim = i64::from(cfg.linear_num_value_heads * cfg.linear_value_head_dim);
        let conv_dim = key_dim * 2 + value_dim;
        params.insert(
            "layers.0.linear_attn.in_proj_qkvz.weight".to_string(),
            MxArray::zeros(&[conv_dim + value_dim, 64], Some(DType::BFloat16)).unwrap(),
        );
        insert_q8_sym128(&mut params, "layers.0.linear_attn.in_proj_ba", 96, 64);
        params.insert(
            "layers.0.linear_attn.out_proj.weight".to_string(),
            MxArray::zeros(&[64, value_dim], Some(DType::BFloat16)).unwrap(),
        );
        params.insert(
            "layers.0.linear_attn.conv1d.weight".to_string(),
            MxArray::zeros(&[conv_dim, 4, 1], Some(DType::BFloat16)).unwrap(),
        );
        params.insert(
            "layers.0.linear_attn.norm.weight".to_string(),
            MxArray::ones(&[32], Some(DType::BFloat16)).unwrap(),
        );
        params.insert(
            "layers.0.linear_attn.dt_bias".to_string(),
            MxArray::zeros(&[48], Some(DType::BFloat16)).unwrap(),
        );
        params.insert(
            "layers.0.linear_attn.A_log".to_string(),
            MxArray::zeros(&[48], Some(DType::Float32)).unwrap(),
        );
        // Layer 0 MLP: Q8_0 `gate_proj` + `up_proj` + `down_proj` (`gate|up` merge via `concat_rows` + `slice_rows`).
        insert_q8_sym128(&mut params, "layers.0.mlp.gate_proj", 64, 64);
        insert_q8_sym128(&mut params, "layers.0.mlp.up_proj", 64, 64);
        insert_q8_sym128(&mut params, "layers.0.mlp.down_proj", 64, 64);
        // Layer 1 (FullAttn): Q8_0 `q_proj` (QGateBlock) + `o_proj` (direct) +
        // `k_proj`/`v_proj` (merged `kv_proj`).
        insert_q8_sym128(&mut params, "layers.1.self_attn.q_proj", 128, 64);
        insert_q8_sym128(&mut params, "layers.1.self_attn.k_proj", 64, 64);
        insert_q8_sym128(&mut params, "layers.1.self_attn.v_proj", 64, 64);
        insert_q8_sym128(&mut params, "layers.1.self_attn.o_proj", 64, 64);

        let q8_plq = PerLayerQuant {
            bits: 8,
            group_size: 32,
            mode: PerLayerMode::Affine,
            input_amax: None,
            layout: Default::default(),
        };
        let per_layer_quant = HashMap::from([
            ("layers.0.linear_attn.in_proj_ba".to_string(), q8_plq),
            ("layers.0.mlp.gate_proj".to_string(), q8_plq),
            ("layers.0.mlp.up_proj".to_string(), q8_plq),
            ("layers.0.mlp.down_proj".to_string(), q8_plq),
            ("layers.1.self_attn.q_proj".to_string(), q8_plq),
            ("layers.1.self_attn.k_proj".to_string(), q8_plq),
            ("layers.1.self_attn.v_proj".to_string(), q8_plq),
            ("layers.1.self_attn.o_proj".to_string(), q8_plq),
        ]);
        let sym_zp = SymmetricZeroPoints {
            default: None,
            per_layer: HashMap::from([
                ("layers.0.linear_attn.in_proj_b".to_string(), Some(128)),
                ("layers.0.linear_attn.in_proj_a".to_string(), Some(128)),
                ("layers.0.mlp.gate_proj".to_string(), Some(128)),
                ("layers.0.mlp.up_proj".to_string(), Some(128)),
                ("layers.0.mlp.down_proj".to_string(), Some(128)),
                ("layers.1.self_attn.q_proj".to_string(), Some(128)),
                ("layers.1.self_attn.k_proj".to_string(), Some(128)),
                ("layers.1.self_attn.v_proj".to_string(), Some(128)),
                ("layers.1.self_attn.o_proj".to_string(), Some(128)),
            ]),
        };

        let err = apply_weights_inner_with_residency_and_sym_zp(
            &mut inner,
            &mut params,
            &cfg,
            4,
            64,
            Some(PerLayerMode::Affine),
            &per_layer_quant,
            &sym_zp,
            false,
            None,
            None,
            None,
            false,
        )
        .expect_err("partial checkpoint should fail completeness validation");
        assert!(
            err.reason.contains("missing mandatory weights"),
            "unexpected error: {}",
            err.reason
        );

        // 1. Layer 0 GDN `in_proj_ba` (N=96) routes cleanly through Metal BF16-I/O
        //    Q8_0 matmul on M=32 (both NAX and non-NAX) without FP32 promotion.
        let AttentionType::Linear(gdn) = &inner.layers[0].attn else {
            panic!("layer 0 must be GDN");
        };
        if unsafe { mlx_sys::mlx_metal_is_available() && mlx_sys::mlx_default_device() == 1 } {
            let x = MxArray::ones(&[1, 32, 64], Some(DType::BFloat16)).unwrap();
            let before = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
            let y = gdn.forward(&x, None, None, true).unwrap();
            let after = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
            assert_eq!(y.dtype().unwrap(), DType::BFloat16);
            assert_eq!(y.shape().unwrap().as_ref(), [1, 32, 64]);
            assert!(
                after > before,
                "GDN in_proj_ba (N=96) must hit Metal BF16-I/O symmetric Q8_0 matmul"
            );
        }

        // 2. Merged Q8_0 `gate_proj`/`up_proj` compact on Metal to bias-free Float16
        //    scales (`symmetric_q8 == true`) across `concat_rows` + `slice_rows`.
        let MLPType::Dense(MLPVariant::Quantized {
            gate_proj,
            up_proj,
            down_proj,
            gate_up,
        }) = &inner.layers[0].mlp
        else {
            panic!("layer 0 MLP must be quantized");
        };
        let merged = &gate_up.as_ref().expect("Q8_0 gate|up must merge").0;
        let metal_compacts = !mlx_core::accelerator::cuda_ops_available()
            && mlx_core::accelerator::metal_ops_available();
        for ql in [gate_proj, up_proj, down_proj, merged] {
            assert!(ql.is_q8_symmetric_128());
            if metal_compacts {
                assert!(ql.is_symmetric_q8());
                assert_eq!(ql.get_scales().dtype().unwrap(), DType::Float16);
                assert!(ql.get_biases().is_none());
                assert!(!ql.has_q8_scales_f16());
            } else {
                assert_eq!(ql.get_scales().dtype().unwrap(), DType::Float32);
                assert_eq!(ql.get_biases().unwrap().dtype().unwrap(), DType::Float32);
                assert!(ql.has_q8_scales_f16());
            }
        }

        // 3. FullAttn `q_proj` (QGateBlock), `o_proj`, and merged `kv_proj`.
        let AttentionType::Full(attn) = &inner.layers[1].attn else {
            panic!("layer 1 must be full attention");
        };
        assert!(
            attn.has_q_gate_block_layout(),
            "compacted symmetric Q8_0 q_proj must still finalize QGateBlock"
        );
        assert!(attn.has_merged_kv_proj());
        let LinearProj::Quantized(q_ql) = &attn.q_proj else {
            panic!("layer 1 q_proj must be quantized");
        };
        let LinearProj::Quantized(o_ql) = attn.o_proj() else {
            panic!("layer 1 o_proj must be quantized");
        };
        for ql in [q_ql, o_ql] {
            assert!(ql.is_q8_symmetric_128());
            if metal_compacts {
                assert!(ql.is_symmetric_q8());
                assert_eq!(ql.get_scales().dtype().unwrap(), DType::Float16);
                assert!(ql.get_biases().is_none());
                assert!(!ql.has_q8_scales_f16());
            } else {
                assert_eq!(ql.get_scales().dtype().unwrap(), DType::Float32);
                assert!(ql.has_q8_scales_f16());
            }
        }
        if metal_compacts {
            // Unmerged compacted Q8_0 projections drop `.biases` from `params`
            // before `materialize_weights` while keeping `.weight` and `.scales`.
            for retained in [
                "layers.0.linear_attn.in_proj_ba",
                "layers.0.mlp.down_proj",
                "layers.1.self_attn.o_proj",
            ] {
                assert!(params.contains_key(&format!("{retained}.weight")));
                assert!(params.contains_key(&format!("{retained}.scales")));
                assert!(
                    !params.contains_key(&format!("{retained}.biases")),
                    "compacted symmetric Q8_0 '{retained}.biases' must be released from params"
                );
            }
        }
    }

    #[test]
    fn compact_declared_sym_q8_q_gate_block_and_row_ops_parity() {
        use mlx_core::models::quantized_linear::{DEFAULT_QUANT_MODE, QuantizedLinear};

        let mut rng: u64 = 0xD1B5_4A32_D192_ED03;
        let next_u32 = |s: &mut u64| -> u32 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (*s >> 32) as u32
        };
        let next_f32 = |s: &mut u64| -> f32 {
            let u = (next_u32(s) >> 8) as f32 * (1.0 / ((1u32 << 24) as f32));
            u * 2.0 - 1.0
        };
        let make_pair = |n: i64, k: i64, s: &mut u64| -> (QuantizedLinear, QuantizedLinear) {
            let w_data: Vec<u32> = (0..(n * (k / 4)) as usize).map(|_| next_u32(s)).collect();
            let s_data: Vec<f32> = (0..(n * (k / 32)) as usize)
                .map(|_| 0.004 + next_f32(s).abs() * 0.02)
                .collect();
            let weight = MxArray::from_uint32(&w_data, &[n, k / 4]).unwrap();
            let scales = MxArray::from_float32(&s_data, &[n, k / 32])
                .unwrap()
                .astype(DType::Float16)
                .unwrap();
            let biases = scales
                .mul_scalar(-128.0)
                .unwrap()
                .astype(DType::Float16)
                .unwrap();
            let mut uncompacted = QuantizedLinear::new(
                weight.clone(),
                scales.clone(),
                Some(biases.clone()),
                None,
                32,
                8,
                DEFAULT_QUANT_MODE.to_string(),
            );
            uncompacted
                .promote_affine_sidecars_to_f32(DType::BFloat16)
                .unwrap();

            let mut compacted = QuantizedLinear::new(
                weight,
                scales,
                Some(biases),
                None,
                32,
                8,
                DEFAULT_QUANT_MODE.to_string(),
            );
            assert!(
                !compacted.compact_declared_symmetric_q8_f16().unwrap(),
                "must refuse compaction when q8_symmetric_128 is false"
            );
            assert!(compacted.get_biases().is_some());
            compacted = compacted.with_q8_symmetric_128(true);
            assert!(compacted.compact_declared_symmetric_q8_f16().unwrap());
            assert!(compacted.compact_declared_symmetric_q8_f16().unwrap());
            assert!(compacted.is_symmetric_q8());
            assert!(compacted.is_q8_symmetric_128());
            assert!(compacted.get_biases().is_none());
            assert_eq!(compacted.get_scales().dtype().unwrap(), DType::Float16);

            (compacted, uncompacted)
        };

        let assert_close_nrmse = |got: &MxArray, want: &MxArray, tol: f64, ctx: &str| {
            let a = got.astype(DType::Float32).unwrap().to_float32().unwrap();
            let e = want.astype(DType::Float32).unwrap().to_float32().unwrap();
            assert_eq!(a.len(), e.len(), "{ctx}: length mismatch");
            let mut err_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            for (&av, &ev) in a.iter().zip(e.iter()) {
                assert!(av.is_finite(), "{ctx}: non-finite output");
                let d = f64::from(av - ev);
                err_sq += d * d;
                ref_sq += f64::from(ev) * f64::from(ev);
            }
            let nrmse = (err_sq / ref_sq.max(1e-12)).sqrt();
            assert!(nrmse <= tol, "{ctx}: nrmse={nrmse:.3e} > {tol:.3e}");
        };

        // 1. `compact_declared_symmetric_q8_f16` + `finalize_packed_q_gate_block` parity
        //    vs uncompacted F32-sidecar `QuantizedLinear` at M = 1, 4, 8, 16, 64.
        let (mut qg_comp, mut qg_ref) = make_pair(128, 256, &mut rng);
        assert!(qg_comp.finalize_packed_q_gate_block(2, 32).unwrap());
        assert!(qg_ref.finalize_packed_q_gate_block(2, 32).unwrap());
        assert!(qg_comp.has_q_gate_block_layout());
        assert!(qg_comp.is_symmetric_q8());
        assert!(qg_comp.get_biases().is_none());

        for m in [1i64, 4, 8, 16, 64] {
            let x_vals: Vec<f32> = (0..(m * 256) as usize)
                .map(|_| next_f32(&mut rng) * 0.4)
                .collect();
            let x = MxArray::from_float32(&x_vals, &[1, m, 256])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

            let y_comp = qg_comp.forward(&x).unwrap();
            let y_ref = qg_ref.forward(&x).unwrap();
            assert_eq!(y_comp.dtype().unwrap(), DType::BFloat16);
            assert_eq!(y_comp.shape().unwrap().as_ref(), [1, m, 128]);
            assert_close_nrmse(&y_comp, &y_ref, 3.5e-3, &format!("q_gate forward M={m}"));

            let y_comp_f32 = qg_comp.forward_keep_f32(&x).unwrap();
            let y_ref_f32 = qg_ref.forward_keep_f32(&x).unwrap();
            assert_eq!(y_comp_f32.dtype().unwrap(), DType::Float32);
            assert_eq!(y_comp_f32.shape().unwrap().as_ref(), [1, m, 128]);
            assert_close_nrmse(
                &y_comp_f32,
                &y_ref_f32,
                1.5e-3,
                &format!("q_gate forward_keep_f32 M={m}"),
            );
        }

        // `try_compact_symmetric_q8_f16` also admits an already-QGateBlock projection.
        let w_data: Vec<u32> = (0..(128 * 64)).map(|_| next_u32(&mut rng)).collect();
        let s_data: Vec<f32> = (0..(128 * 8))
            .map(|_| 0.005 + next_f32(&mut rng).abs() * 0.02)
            .collect();
        let weight = MxArray::from_uint32(&w_data, &[128, 64]).unwrap();
        let scales = MxArray::from_float32(&s_data, &[128, 8])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let biases = scales
            .mul_scalar(-128.0)
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let mut qg_then_compact = QuantizedLinear::new(
            weight,
            scales,
            Some(biases),
            None,
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        );
        assert!(qg_then_compact.finalize_packed_q_gate_block(2, 32).unwrap());
        assert!(qg_then_compact.try_compact_symmetric_q8_f16().unwrap());
        assert!(qg_then_compact.is_symmetric_q8());
        assert!(qg_then_compact.get_biases().is_none());

        // `set_scales` clears both `symmetric_q8` and `q8_symmetric_128`.
        qg_then_compact.set_scales(qg_then_compact.get_scales().clone());
        assert!(!qg_then_compact.is_symmetric_q8());
        assert!(!qg_then_compact.is_q8_symmetric_128());

        // 2. `concat_rows_slice` + `slice_rows` + `take_dequantized_rows` + `dequantized_weight`
        //    on compacted `symmetric_q8`.
        let (a_comp, a_ref) = make_pair(32, 128, &mut rng);
        let (b_comp, b_ref) = make_pair(64, 128, &mut rng);
        let (c_comp, c_ref) = make_pair(32, 128, &mut rng);
        let mut pending_comp = Vec::new();
        let merged_comp =
            QuantizedLinear::concat_rows_slice(&[&a_comp, &b_comp, &c_comp], &mut pending_comp)
                .unwrap()
                .expect("compacted sym Q8_0 layers must merge");
        let refs: Vec<&MxArray> = pending_comp.iter().collect();
        MxArray::eval_arrays(&refs).unwrap();
        assert!(merged_comp.is_symmetric_q8());
        assert!(merged_comp.is_q8_symmetric_128());
        assert!(merged_comp.get_biases().is_none());
        assert_eq!(merged_comp.get_scales().dtype().unwrap(), DType::Float16);

        let mut pending_ref = Vec::new();
        let merged_ref =
            QuantizedLinear::concat_rows_slice(&[&a_ref, &b_ref, &c_ref], &mut pending_ref)
                .unwrap()
                .expect("reference F32-sidecar layers must merge");
        let refs_r: Vec<&MxArray> = pending_ref.iter().collect();
        MxArray::eval_arrays(&refs_r).unwrap();

        let sliced_comp = merged_comp.slice_rows(32, 96).unwrap();
        assert!(sliced_comp.is_symmetric_q8());
        assert!(sliced_comp.get_biases().is_none());
        assert_eq!(sliced_comp.get_scales().dtype().unwrap(), DType::Float16);

        let deq_comp = merged_comp
            .dequantized_weight()
            .unwrap()
            .to_float32()
            .unwrap();
        let deq_ref = merged_ref
            .dequantized_weight()
            .unwrap()
            .to_float32()
            .unwrap();
        assert_eq!(
            deq_comp.as_ref(),
            deq_ref.as_ref(),
            "dequantized_weight on compacted sym Q8_0 must match F32-sidecar reference bit-for-bit"
        );

        let row_ids = [0u32, 7, 31, 32, 63, 95, 96, 127];
        let taken_comp = merged_comp
            .take_dequantized_rows(&row_ids)
            .unwrap()
            .to_float32()
            .unwrap();
        let taken_ref = merged_ref
            .take_dequantized_rows(&row_ids)
            .unwrap()
            .to_float32()
            .unwrap();
        assert_eq!(
            taken_comp.as_ref(),
            taken_ref.as_ref(),
            "take_dequantized_rows on compacted sym Q8_0 must match reference bit-for-bit"
        );

        let x8 = MxArray::from_float32(
            &(0..(8 * 128))
                .map(|_| next_f32(&mut rng) * 0.4)
                .collect::<Vec<_>>(),
            &[1, 8, 128],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let y_slice = sliced_comp.forward(&x8).unwrap();
        let y_b_ref = b_ref.forward(&x8).unwrap();
        assert_close_nrmse(&y_slice, &y_b_ref, 3.5e-3, "sliced sym Q8_0 forward M=8");

        // 3. Large-scale F16 fallback guard (`scale = 1024.0` overflows `-128 * scale`
        //    in Float16 to `-inf`; generic fallback must promote to F32 and stay finite).
        let big_w = MxArray::from_uint32(&[0x8181_8181u32; 8], &[1, 8]).unwrap();
        let big_s = MxArray::from_float32(&[1024.0], &[1, 1])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let mut big_ql = QuantizedLinear::new(
            big_w,
            big_s,
            None,
            None,
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        )
        .with_q8_symmetric_128(true);
        assert!(big_ql.compact_declared_symmetric_q8_f16().unwrap());
        let mut x_one = vec![0.0f32; 32];
        x_one[0] = 1.0;
        let x_f32 = MxArray::from_float32(&x_one, &[1, 32]).unwrap();
        let big_out = big_ql.forward(&x_f32).unwrap().to_float32().unwrap();
        assert!(
            big_out[0].is_finite() && (big_out[0] - 1024.0).abs() < 1e-2,
            "large-scale symmetric Q8 fallback must stay finite (expected 1024.0, got {})",
            big_out[0]
        );
    }

    #[test]
    fn compact_declared_sym_q8_metal_and_cpu_fallback_parity() {
        use mlx_core::models::quantized_linear::{
            DEFAULT_QUANT_MODE, METAL_SYM_Q8_PREFILL_CALLS, QuantizedLinear,
        };
        use mlx_core::nn::Embedding;
        use std::sync::atomic::Ordering;

        let check_current_device = |is_cpu_child: bool| {
            let mut rng: u64 = 0x7A4E_1234_99AB_CDEF;
            let next_u32 = |s: &mut u64| -> u32 {
                *s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (*s >> 32) as u32
            };
            let next_f32 = |s: &mut u64| -> f32 {
                let u = (next_u32(s) >> 8) as f32 * (1.0 / ((1u32 << 24) as f32));
                u * 2.0 - 1.0
            };

            let (n, k) = (96i64, 128i64);
            let w_data: Vec<u32> = (0..(n * (k / 4)) as usize)
                .map(|_| next_u32(&mut rng))
                .collect();
            let s_data: Vec<f32> = (0..(n * (k / 32)) as usize)
                .map(|_| 0.004 + next_f32(&mut rng).abs() * 0.02)
                .collect();
            let weight = MxArray::from_uint32(&w_data, &[n, k / 4]).unwrap();
            let scales = MxArray::from_float32(&s_data, &[n, k / 32])
                .unwrap()
                .astype(DType::Float16)
                .unwrap();
            let biases = scales
                .mul_scalar(-128.0)
                .unwrap()
                .astype(DType::Float16)
                .unwrap();

            let mut ql_ref = QuantizedLinear::new(
                weight.clone(),
                scales.clone(),
                Some(biases.clone()),
                None,
                32,
                8,
                DEFAULT_QUANT_MODE.to_string(),
            );
            ql_ref
                .promote_affine_sidecars_to_f32(DType::BFloat16)
                .unwrap();

            let mut ql = QuantizedLinear::new(
                weight.clone(),
                scales.clone(),
                Some(biases),
                None,
                32,
                8,
                DEFAULT_QUANT_MODE.to_string(),
            )
            .with_q8_symmetric_128(true);
            assert!(ql.compact_declared_symmetric_q8_f16().unwrap());

            let mut emb = Embedding::new(n as u32, k as u32).unwrap();
            emb.load_quantized_packed(&weight, &scales, None, 32, 8, DEFAULT_QUANT_MODE)
                .unwrap();
            emb.set_packed_output_dtype(DType::BFloat16);

            let metal_gpu_active = !is_cpu_child
                && cfg!(target_os = "macos")
                && unsafe {
                    mlx_sys::mlx_metal_is_available() && mlx_sys::mlx_default_device() == 1
                };
            let metal_max_rows = if unsafe { mlx_sys::mlx_metal_is_nax_available() } {
                16384i64
            } else {
                32i64
            };

            for m in [1i64, 4, 8, 16, 64] {
                let x = MxArray::from_float32(
                    &(0..(m * k) as usize)
                        .map(|_| next_f32(&mut rng) * 0.4)
                        .collect::<Vec<_>>(),
                    &[1, m, k],
                )
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

                let before_bf16 = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
                let got_bf16 = ql.forward(&x).unwrap();
                let after_bf16 = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
                let ref_bf16 = ql_ref.forward(&x).unwrap();

                let before_f32 = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
                let got_f32 = ql.forward_keep_f32(&x).unwrap();
                let after_f32 = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
                let ref_f32 = ql_ref.forward_keep_f32(&x).unwrap();

                let got_emb = emb.as_linear(&x).unwrap();

                assert_eq!(got_bf16.dtype().unwrap(), DType::BFloat16);
                assert_eq!(got_f32.dtype().unwrap(), DType::Float32);
                assert_eq!(got_emb.dtype().unwrap(), DType::BFloat16);

                if is_cpu_child {
                    assert_eq!(
                        after_bf16, before_bf16,
                        "CPU device must never dispatch Metal Q8_0 kernel (forward M={m})"
                    );
                    assert_eq!(
                        after_f32, before_f32,
                        "CPU device must never dispatch Metal Q8_0 kernel (forward_keep_f32 M={m})"
                    );
                } else if metal_gpu_active && m <= metal_max_rows {
                    assert!(
                        after_bf16 > before_bf16,
                        "Metal GPU must dispatch Q8_0 kernel for forward M={m}"
                    );
                    assert!(
                        after_f32 > before_f32,
                        "Metal GPU must dispatch Q8_0 kernel for forward_keep_f32 M={m}"
                    );
                }

                for (tag, got, want, tol) in [
                    ("forward", &got_bf16, &ref_bf16, 3.5e-3f64),
                    ("forward_keep_f32", &got_f32, &ref_f32, 1.5e-3f64),
                    ("embedding.as_linear", &got_emb, &ref_bf16, 3.5e-3f64),
                ] {
                    let a = got.astype(DType::Float32).unwrap().to_float32().unwrap();
                    let e = want.astype(DType::Float32).unwrap().to_float32().unwrap();
                    let mut err_sq = 0.0f64;
                    let mut ref_sq = 0.0f64;
                    for (&av, &ev) in a.iter().zip(e.iter()) {
                        assert!(av.is_finite(), "{tag} M={m} cpu={is_cpu_child}: non-finite");
                        let d = f64::from(av - ev);
                        err_sq += d * d;
                        ref_sq += f64::from(ev) * f64::from(ev);
                    }
                    let nrmse = (err_sq / ref_sq.max(1e-12)).sqrt();
                    assert!(
                        nrmse <= tol,
                        "{tag} M={m} cpu={is_cpu_child}: nrmse={nrmse:.3e} > {tol:.3e}"
                    );
                }
            }
        };

        if std::env::var_os("MLX_TEST_SYM_Q8_CPU_CHILD").is_some() {
            // SAFETY: isolated child process pins MLX default device/stream to CPU.
            unsafe {
                mlx_sys::mlx_set_default_device(0);
                mlx_sys::mlx_set_default_stream(mlx_sys::mlx_default_stream(0));
            }
            assert_eq!(unsafe { mlx_sys::mlx_default_device() }, 0);
            check_current_device(true);
            return;
        }

        // Verify on default device (Metal GPU on macOS).
        check_current_device(false);

        // Also verify CPU default-device fallback in an isolated child process so
        // sibling parallel tests never observe a mutated global device.
        let exe = std::env::current_exe().expect("locate test binary");
        let output = std::process::Command::new(exe)
            .env("MLX_TEST_SYM_Q8_CPU_CHILD", "1")
            .args([
                "--exact",
                "persistence::tests::compact_declared_sym_q8_metal_and_cpu_fallback_parity",
                "--nocapture",
            ])
            .output()
            .expect("spawn CPU fallback child test");
        assert!(
            output.status.success(),
            "CPU child test failed (status={:?})\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn apply_weights_compacts_metal_sym_q8_and_accounts_released_biases() {
        let cfg = Qwen3_5Config {
            vocab_size: 32,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 2,
            intermediate_size: 64,
            rms_norm_eps: 1e-6,
            head_dim: 32,
            tie_word_embeddings: false,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 0,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 32,
            linear_value_head_dim: 32,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 2,
            partial_rotary_factor: 0.5,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
            qwen35_gguf_gdn_layout: None,
            kv_format: Some("bf16".to_string()),
            rope_scaling: None,
        };
        let mut inner = Qwen35Inner::new(cfg.clone()).expect("Qwen35Inner::new");
        let mut params = HashMap::new();
        params.insert(
            "embedding.weight".to_string(),
            MxArray::zeros(&[cfg.vocab_size as i64, 64], Some(DType::BFloat16)).unwrap(),
        );
        params.insert(
            "final_norm.weight".to_string(),
            MxArray::ones(&[64], Some(DType::BFloat16)).unwrap(),
        );

        let mut expected_bias_bytes: u64 = 0;
        let mut insert_q8_sym128 = |prefix: &str, n: i64, k: i64| {
            let scales = MxArray::ones(&[n, k / 32], Some(DType::Float16)).unwrap();
            let biases = scales.mul_scalar(-128.0).unwrap();
            expected_bias_bytes = expected_bias_bytes.saturating_add(biases.nbytes() as u64);
            params.insert(
                format!("{prefix}.weight"),
                MxArray::zeros(&[n, k / 4], Some(DType::Uint32)).unwrap(),
            );
            params.insert(format!("{prefix}.scales"), scales);
            params.insert(format!("{prefix}.biases"), biases);
        };

        // Untied Q8_0 lm_head
        insert_q8_sym128("lm_head", 32, 64);
        // Layer 0 (GDN)
        insert_q8_sym128("layers.0.linear_attn.in_proj_qkvz", 256, 64);
        insert_q8_sym128("layers.0.linear_attn.in_proj_ba", 4, 64);
        insert_q8_sym128("layers.0.linear_attn.out_proj", 64, 64);
        insert_q8_sym128("layers.0.mlp.gate_proj", 64, 64);
        insert_q8_sym128("layers.0.mlp.up_proj", 64, 64);
        insert_q8_sym128("layers.0.mlp.down_proj", 64, 64);
        // Layer 1 (FullAttn)
        insert_q8_sym128("layers.1.self_attn.q_proj", 128, 64);
        insert_q8_sym128("layers.1.self_attn.k_proj", 64, 64);
        insert_q8_sym128("layers.1.self_attn.v_proj", 64, 64);
        insert_q8_sym128("layers.1.self_attn.o_proj", 64, 64);
        insert_q8_sym128("layers.1.mlp.gate_proj", 64, 64);
        insert_q8_sym128("layers.1.mlp.up_proj", 64, 64);
        insert_q8_sym128("layers.1.mlp.down_proj", 64, 64);

        let sym_zp = SymmetricZeroPoints {
            default: Some(128),
            per_layer: HashMap::new(),
        };
        let (_, byte_delta) = apply_weights_inner_with_residency_and_sym_zp(
            &mut inner,
            &mut params,
            &cfg,
            8,
            32,
            Some(PerLayerMode::Affine),
            &HashMap::new(),
            &sym_zp,
            false,
            None,
            None,
            None,
            false,
        )
        .expect("complete 2-layer checkpoint must install cleanly");

        let metal_compacts = !mlx_core::accelerator::cuda_ops_available()
            && mlx_core::accelerator::metal_ops_available();
        if metal_compacts {
            assert_eq!(
                byte_delta,
                -(expected_bias_bytes as i64),
                "byte_delta must subtract every compacted Q8_0 .biases tensor"
            );
            assert!(
                !params.keys().any(|k| k.ends_with(".biases")),
                "no compacted Q8_0 .biases tensor may remain in params before materialize_weights"
            );
            let Some(LinearProj::Quantized(head_ql)) = inner.lm_head.as_ref() else {
                panic!("lm_head must be quantized");
            };
            assert!(head_ql.is_symmetric_q8());
            assert!(head_ql.get_biases().is_none());
            assert_eq!(head_ql.get_scales().dtype().unwrap(), DType::Float16);

            let AttentionType::Full(attn) = &inner.layers[1].attn else {
                panic!("layer 1 must be full attention");
            };
            assert!(attn.has_q_gate_block_layout());
            assert!(attn.has_merged_kv_proj());
            let LinearProj::Quantized(q_ql) = &attn.q_proj else {
                panic!("q_proj must be quantized");
            };
            assert!(q_ql.is_symmetric_q8());
            assert!(q_ql.get_biases().is_none());
        } else {
            assert_eq!(byte_delta, 0);
        }
    }

    #[test]
    fn resolve_sym_zp_for_handles_direct_default_and_merged_gdn_keys() {
        let mut sym = SymmetricZeroPoints {
            default: Some(128),
            per_layer: HashMap::from([
                ("layers.0.mlp.down_proj".to_string(), None),
                ("layers.0.mlp.up_proj".to_string(), Some(8)),
                ("layers.0.linear_attn.in_proj_z".to_string(), None),
                ("layers.1.linear_attn.in_proj_ba".to_string(), None),
            ]),
        };
        assert_eq!(
            resolve_sym_zp_for(&sym, "layers.0.mlp.gate_proj"),
            Some(128)
        );
        assert_eq!(
            resolve_sym_zp_for(&sym, "model.layers.0.mlp.gate_proj"),
            Some(128)
        );
        assert_eq!(resolve_sym_zp_for(&sym, "layers.0.mlp.down_proj"), None);
        assert_eq!(resolve_sym_zp_for(&sym, "layers.0.mlp.up_proj"), Some(8));
        // Merged in_proj_qkvz: in_proj_qkv inherits 128, but in_proj_z shadows with None -> None.
        assert_eq!(
            resolve_sym_zp_for(&sym, "layers.0.linear_attn.in_proj_qkvz"),
            None
        );
        // Merged in_proj_ba on layer 0: both halves inherit default 128 -> Some(128).
        assert_eq!(
            resolve_sym_zp_for(&sym, "layers.0.linear_attn.in_proj_ba"),
            Some(128)
        );
        // Direct override on merged in_proj_ba shadows default -> None.
        assert_eq!(
            resolve_sym_zp_for(&sym, "layers.1.linear_attn.in_proj_ba"),
            None
        );

        // No top-level default: both split halves must explicitly declare 128.
        sym = SymmetricZeroPoints {
            default: None,
            per_layer: HashMap::from([
                ("layers.0.linear_attn.in_proj_qkv".to_string(), Some(128)),
                ("layers.0.linear_attn.in_proj_z".to_string(), Some(128)),
                ("layers.1.linear_attn.in_proj_qkv".to_string(), Some(128)),
                ("layers.0.linear_attn.in_proj_b".to_string(), Some(128)),
                ("layers.0.linear_attn.in_proj_a".to_string(), Some(128)),
                ("layers.1.linear_attn.in_proj_b".to_string(), Some(128)),
                ("layers.1.linear_attn.in_proj_a".to_string(), Some(8)),
            ]),
        };
        assert_eq!(
            resolve_sym_zp_for(&sym, "layers.0.linear_attn.in_proj_qkvz"),
            Some(128)
        );
        assert_eq!(
            resolve_sym_zp_for(&sym, "layers.1.linear_attn.in_proj_qkvz"),
            None
        );
        assert_eq!(
            resolve_sym_zp_for(&sym, "layers.0.linear_attn.in_proj_ba"),
            Some(128)
        );
        assert_eq!(
            resolve_sym_zp_for(&sym, "layers.1.linear_attn.in_proj_ba"),
            None
        );

        // Embedding aliases HF `embed_tokens` overrides before sanitized `embedding`.
        let sym_emb_shadow = SymmetricZeroPoints {
            default: Some(128),
            per_layer: HashMap::from([("embed_tokens".to_string(), None)]),
        };
        assert_eq!(resolve_sym_zp_for(&sym_emb_shadow, "embedding"), None);
        assert_eq!(
            resolve_sym_zp_for(&sym_emb_shadow, "model.embed_tokens"),
            None
        );

        let sym_emb_only = SymmetricZeroPoints {
            default: None,
            per_layer: HashMap::from([("embed_tokens".to_string(), Some(128))]),
        };
        assert_eq!(resolve_sym_zp_for(&sym_emb_only, "embedding"), Some(128));
    }

    #[test]
    fn compact_sym_q8_embedding_forward_t1_and_t16_matches_f32_reference_bf16() {
        use mlx_core::models::quantized_linear::DEFAULT_QUANT_MODE;
        use mlx_core::nn::Embedding;

        let vocab = 128i64;
        let hidden = 256i64;
        let group_size = 32usize;
        let words_per_row = (hidden as usize) / 4;
        let groups_per_row = (hidden as usize) / group_size;

        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u32 = || -> u32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 32) as u32
        };

        let mut scales_u16 = Vec::with_capacity((vocab as usize) * groups_per_row);
        let mut scales_f32 = Vec::with_capacity((vocab as usize) * groups_per_row);
        for g in 0..((vocab as usize) * groups_per_row) {
            let u01 = (next_u32() >> 8) as f32 * (1.0 / ((1u32 << 24) as f32));
            let raw_scale = match g % 17 {
                0 => 0.0,
                1 => 1.5e-5, // f16 subnormal (2^-24..2^-14) — catches double rounding via F16
                2 => 1e-4 + u01 * 5e-4,
                _ => 0.004 + u01 * 0.02,
            };
            let f16_val = half::f16::from_f32(raw_scale);
            scales_u16.push(f16_val.to_bits());
            scales_f32.push(f16_val.to_f32());
        }

        let mut packed_w = Vec::with_capacity((vocab as usize) * words_per_row);
        let mut ref_bf16_bits = Vec::with_capacity((vocab * hidden) as usize);
        for r in 0..(vocab as usize) {
            for w in 0..words_per_row {
                let raw_bytes = next_u32().to_le_bytes();
                let mut packed_bytes = [0u8; 4];
                for (lane, (&raw_b, dst)) in
                    raw_bytes.iter().zip(packed_bytes.iter_mut()).enumerate()
                {
                    let q_u8 = match (r, w, lane) {
                        (0, 0, 0) => 0u8,
                        (0, 0, 1) => 128u8,
                        (0, 0, 2) => 255u8,
                        _ => raw_b,
                    };
                    *dst = q_u8;
                    let col = w * 4 + lane;
                    let scale = scales_f32[r * groups_per_row + col / group_size];
                    let exact_f32 = (i32::from(q_u8) - 128) as f32 * scale;
                    ref_bf16_bits.push(half::bf16::from_f32(exact_f32).to_bits());
                }
                packed_w.push(u32::from_le_bytes(packed_bytes));
            }
        }

        let weight = MxArray::from_uint32(&packed_w, &[vocab, words_per_row as i64]).unwrap();
        let scales = MxArray::from_float16(&scales_u16, &[vocab, groups_per_row as i64]).unwrap();

        let mut emb = Embedding::new_uninitialized(vocab as u32, hidden as u32).unwrap();
        emb.load_quantized_packed(&weight, &scales, None, 32, 8, DEFAULT_QUANT_MODE)
            .unwrap();
        emb.set_packed_output_dtype(DType::BFloat16);

        assert!(emb.is_packed_quantized());
        assert!(emb.is_symmetric_q8());
        assert_eq!(
            emb.resident_weight_arrays().len(),
            2,
            "compact symmetric Q8_0 embedding must retain only (weight, scales) with zero biases"
        );

        let check_lookup = |label: &str, id_list: &[i32], id_shape: &[i64], out_shape: &[i64]| {
            let ids = MxArray::from_int32(id_list, id_shape).unwrap();
            let got = emb.forward(&ids).unwrap();
            assert_eq!(got.dtype().unwrap(), DType::BFloat16, "{label}: dtype");
            assert_eq!(got.shape().unwrap().as_ref(), out_shape, "{label}: shape");
            assert_eq!(
                emb.packed_full_dequant_calls(),
                0,
                "{label}: forward must never trigger full-table dequantization"
            );
            let canon_zero = |bits: u16| if bits == 0x8000 { 0x0000 } else { bits };
            let got_bits: Vec<u16> = got
                .to_uint16_native()
                .unwrap()
                .into_iter()
                .map(canon_zero)
                .collect();
            let mut expected_bits = Vec::with_capacity(id_list.len() * (hidden as usize));
            for &id in id_list {
                let row = id as usize;
                expected_bits.extend(
                    ref_bf16_bits[row * (hidden as usize)..(row + 1) * (hidden as usize)]
                        .iter()
                        .copied()
                        .map(canon_zero),
                );
            }
            assert_eq!(
                got_bits, expected_bits,
                "{label}: compact symmetric Q8_0 forward must be bit-exact (modulo signed zero) with F32 scale * (u8 - 128) -> BF16"
            );
        };

        // T = 1 (decode: 1D and 2D batch=1)
        check_lookup("t1_1d", &[0], &[1], &[1, hidden]);
        check_lookup("t1_2d", &[73], &[1, 1], &[1, 1, hidden]);
        // T = 16 (prefill: 1D and 2D batch=1)
        let ids_16: Vec<i32> = vec![
            0, 1, 7, 15, 31, 32, 45, 63, 64, 77, 91, 100, 111, 120, 126, 127,
        ];
        check_lookup("t16_1d", &ids_16, &[16], &[16, hidden]);
        check_lookup("t16_2d", &ids_16, &[1, 16], &[1, 16, hidden]);

        // On-demand `get_weight()` must also dequantize cleanly to BF16 without panicking.
        let full = emb.get_weight();
        assert_eq!(full.dtype().unwrap(), DType::BFloat16);
        assert_eq!(full.shape().unwrap().as_ref(), &[vocab, hidden]);
        let canon_zero = |bits: u16| if bits == 0x8000 { 0x0000 } else { bits };
        let full_bits: Vec<u16> = full
            .to_uint16_native()
            .unwrap()
            .into_iter()
            .map(canon_zero)
            .collect();
        let ref_bits: Vec<u16> = ref_bf16_bits.iter().copied().map(canon_zero).collect();
        assert_eq!(full_bits, ref_bits);
        assert_eq!(emb.packed_full_dequant_calls(), 1);
    }

    #[test]
    fn untied_q8_embedding_stays_packed_sym_q8_on_metal_while_tied_stays_dense() {
        let make_cfg = |tie_word_embeddings: bool| Qwen3_5Config {
            vocab_size: 32,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 2,
            intermediate_size: 64,
            rms_norm_eps: 1e-6,
            head_dim: 32,
            tie_word_embeddings,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 0,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 32,
            linear_value_head_dim: 32,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 2,
            partial_rotary_factor: 0.5,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
            qwen35_gguf_gdn_layout: Some("tiled".to_string()),
            kv_format: Some("bf16".to_string()),
            rope_scaling: None,
        };

        // Deterministic Q8_0 embedding with realistic non-trivial uint8 codes and f16 scales.
        let vocab = 32usize;
        let hidden = 64usize;
        let mut emb_w_data = Vec::with_capacity(vocab * (hidden / 4));
        let mut emb_s_u16 = Vec::with_capacity(vocab * (hidden / 32));
        let mut emb_ref_bf16 = Vec::with_capacity(vocab * hidden);
        for r in 0..vocab {
            for g in 0..(hidden / 32) {
                let s = half::f16::from_f32(0.005 + ((r * 2 + g) as f32) * 0.0007);
                emb_s_u16.push(s.to_bits());
            }
            for w in 0..(hidden / 4) {
                let mut bytes = [0u8; 4];
                for (lane, dst) in bytes.iter_mut().enumerate() {
                    let col = w * 4 + lane;
                    let q_u8 = ((r * 37 + col * 13 + 5) % 256) as u8;
                    *dst = q_u8;
                    let s = half::f16::from_bits(emb_s_u16[r * (hidden / 32) + col / 32]).to_f32();
                    emb_ref_bf16
                        .push(half::bf16::from_f32((i32::from(q_u8) - 128) as f32 * s).to_bits());
                }
                emb_w_data.push(u32::from_le_bytes(bytes));
            }
        }
        let emb_weight = MxArray::from_uint32(&emb_w_data, &[vocab as i64, 16]).unwrap();
        let emb_scales = MxArray::from_float16(&emb_s_u16, &[vocab as i64, 2]).unwrap();
        let emb_biases = emb_scales.mul_scalar(-128.0).unwrap();
        let emb_bias_bytes = emb_biases.nbytes() as u64;

        let build_q8_params = |include_lm_head: bool| -> (HashMap<String, MxArray>, u64) {
            let mut params = HashMap::new();
            params.insert("embedding.weight".to_string(), emb_weight.clone());
            params.insert("embedding.scales".to_string(), emb_scales.clone());
            params.insert("embedding.biases".to_string(), emb_biases.clone());
            params.insert(
                "final_norm.weight".to_string(),
                MxArray::ones(&[64], Some(DType::Float32)).unwrap(),
            );

            let mut linear_bias_bytes: u64 = 0;
            let mut insert_q8_sym128 = |prefix: &str, n: i64, k: i64| {
                let scales = MxArray::ones(&[n, k / 32], Some(DType::Float16)).unwrap();
                let biases = scales.mul_scalar(-128.0).unwrap();
                linear_bias_bytes = linear_bias_bytes.saturating_add(biases.nbytes() as u64);
                params.insert(
                    format!("{prefix}.weight"),
                    MxArray::zeros(&[n, k / 4], Some(DType::Uint32)).unwrap(),
                );
                params.insert(format!("{prefix}.scales"), scales);
                params.insert(format!("{prefix}.biases"), biases);
            };
            if include_lm_head {
                insert_q8_sym128("lm_head", 32, 64);
            }
            // Layer 0 (GDN)
            insert_q8_sym128("layers.0.linear_attn.in_proj_qkvz", 256, 64);
            insert_q8_sym128("layers.0.linear_attn.in_proj_ba", 4, 64);
            insert_q8_sym128("layers.0.linear_attn.out_proj", 64, 64);
            insert_q8_sym128("layers.0.mlp.gate_proj", 64, 64);
            insert_q8_sym128("layers.0.mlp.up_proj", 64, 64);
            insert_q8_sym128("layers.0.mlp.down_proj", 64, 64);
            // Layer 1 (FullAttn)
            insert_q8_sym128("layers.1.self_attn.q_proj", 128, 64);
            insert_q8_sym128("layers.1.self_attn.k_proj", 64, 64);
            insert_q8_sym128("layers.1.self_attn.v_proj", 64, 64);
            insert_q8_sym128("layers.1.self_attn.o_proj", 64, 64);
            insert_q8_sym128("layers.1.mlp.gate_proj", 64, 64);
            insert_q8_sym128("layers.1.mlp.up_proj", 64, 64);
            insert_q8_sym128("layers.1.mlp.down_proj", 64, 64);
            (params, linear_bias_bytes)
        };

        let sym_zp = SymmetricZeroPoints {
            default: Some(128),
            per_layer: HashMap::new(),
        };
        let metal_compacts = !mlx_core::accelerator::cuda_ops_available()
            && mlx_core::accelerator::metal_ops_available();

        // 1. Untied Q8_0 checkpoint: Metal keeps `embedding` packed symmetric Q8_0
        //    (`biases == None`, `"embedding.biases"` removed from `params`, negative `byte_delta`).
        let untied_cfg = make_cfg(false);
        let mut untied_inner = Qwen35Inner::new(untied_cfg.clone()).unwrap();
        let (mut untied_params, untied_linear_bias_bytes) = build_q8_params(true);
        let (_, untied_delta) = apply_weights_inner_with_residency_and_sym_zp(
            &mut untied_inner,
            &mut untied_params,
            &untied_cfg,
            8,
            32,
            Some(PerLayerMode::Affine),
            &HashMap::new(),
            &sym_zp,
            false,
            None,
            None,
            None,
            false,
        )
        .expect("untied Q8_0 checkpoint must install cleanly");

        if metal_compacts {
            assert!(
                untied_inner.embedding.is_packed_quantized(),
                "untied Q8_0 embedding on Metal must stay packed"
            );
            assert!(
                untied_inner.embedding.is_symmetric_q8(),
                "untied Q8_0 embedding on Metal must use compact symmetric Q8_0"
            );
            assert_eq!(
                untied_inner.embedding.resident_weight_arrays().len(),
                2,
                "compact symmetric Q8_0 embedding must hold only (weight, scales)"
            );
            assert!(
                untied_params.contains_key("embedding.weight")
                    && untied_params.contains_key("embedding.scales"),
                "packed embedding.weight and embedding.scales must remain for materialize_weights"
            );
            assert!(
                !untied_params.contains_key("embedding.biases"),
                "compacted embedding.biases must be removed from params before materialize_weights"
            );
            let expected_freed = untied_linear_bias_bytes.saturating_add(emb_bias_bytes);
            assert_eq!(
                untied_delta,
                -(expected_freed as i64),
                "untied byte_delta must subtract embedding.biases plus all compacted linear biases"
            );

            // Verify forward accuracy on T=1 and T=16 directly against F32 reference -> BF16.
            for (ids_vec, shape) in [
                (vec![17i32], vec![1i64, 1]),
                (
                    vec![0, 3, 5, 8, 11, 14, 17, 19, 21, 23, 25, 27, 28, 29, 30, 31],
                    vec![1i64, 16],
                ),
            ] {
                let ids = MxArray::from_int32(&ids_vec, &shape).unwrap();
                let out = untied_inner.embedding.forward(&ids).unwrap();
                assert_eq!(out.dtype().unwrap(), DType::BFloat16);
                let got_bits = out.to_uint16_native().unwrap();
                let mut want_bits = Vec::with_capacity(ids_vec.len() * hidden);
                for &id in &ids_vec {
                    let row = id as usize;
                    want_bits.extend_from_slice(&emb_ref_bf16[row * hidden..(row + 1) * hidden]);
                }
                assert_eq!(got_bits, want_bits);
            }
            assert_eq!(untied_inner.embedding.packed_full_dequant_calls(), 0);
        } else {
            assert!(!untied_inner.embedding.is_packed_quantized());
            assert_eq!(untied_delta, 0);
        }

        // 2. Tied Q8_0 checkpoint: preserves existing dense pre-dequantized behavior.
        let tied_cfg = make_cfg(true);
        let mut tied_inner = Qwen35Inner::new(tied_cfg.clone()).unwrap();
        let (mut tied_params, tied_linear_bias_bytes) = build_q8_params(false);
        let (_, tied_delta) = apply_weights_inner_with_residency_and_sym_zp(
            &mut tied_inner,
            &mut tied_params,
            &tied_cfg,
            8,
            32,
            Some(PerLayerMode::Affine),
            &HashMap::new(),
            &sym_zp,
            false,
            None,
            None,
            None,
            false,
        )
        .expect("tied Q8_0 checkpoint must install cleanly");

        assert!(
            !tied_inner.embedding.is_packed_quantized(),
            "tied Q8_0 checkpoint must preserve dense pre-dequantized embedding behavior"
        );
        assert!(!tied_inner.embedding.is_symmetric_q8());
        assert!(
            tied_params.contains_key("embedding.biases"),
            "tied Q8_0 checkpoint must not strip embedding.biases"
        );
        if metal_compacts {
            assert_eq!(
                tied_delta,
                -(tied_linear_bias_bytes as i64),
                "tied byte_delta must only subtract compacted linear biases (not embedding.biases)"
            );
        } else {
            assert_eq!(tied_delta, 0);
        }
        let tied_out = tied_inner
            .embedding
            .forward(&MxArray::from_int32(&[0], &[1, 1]).unwrap())
            .unwrap();
        assert_eq!(tied_out.dtype().unwrap(), DType::BFloat16);

        // 3. Untied checkpoint where `embed_tokens` explicitly shadows `default: Some(128)`
        //    with `None` (asymmetric 8-bit affine embedding): must NOT compact or drop biases.
        let asym_sym_zp = SymmetricZeroPoints {
            default: Some(128),
            per_layer: HashMap::from([("embed_tokens".to_string(), None)]),
        };
        let mut asym_inner = Qwen35Inner::new(untied_cfg.clone()).unwrap();
        let (mut asym_params, asym_linear_bias_bytes) = build_q8_params(true);
        let (_, asym_delta) = apply_weights_inner_with_residency_and_sym_zp(
            &mut asym_inner,
            &mut asym_params,
            &untied_cfg,
            8,
            32,
            Some(PerLayerMode::Affine),
            &HashMap::new(),
            &asym_sym_zp,
            false,
            None,
            None,
            None,
            false,
        )
        .expect("untied asymmetric-embedding checkpoint must install cleanly");

        assert!(
            !asym_inner.embedding.is_packed_quantized(),
            "asymmetric embed_tokens override shadowing default=128 must stay on non-symmetric path"
        );
        assert!(!asym_inner.embedding.is_symmetric_q8());
        assert!(
            asym_params.contains_key("embedding.biases"),
            "asymmetric embed_tokens must retain embedding.biases"
        );
        if metal_compacts {
            assert_eq!(asym_delta, -(asym_linear_bias_bytes as i64));
        } else {
            assert_eq!(asym_delta, 0);
        }
    }

    #[test]
    fn clef_native_quant_residency_keeps_packed_and_decodes_stored_sym8_units() {
        let label = "clef_native_quant_residency_keeps_packed_and_decodes_stored_sym8_units";
        let Some((before, default_plq)) = clef_affine_fixture(label) else {
            return;
        };

        // 1. Checkpoint with NO Sym8 entries: zero dequant work, returns (empty, 0).
        let mut pure_affine = before.clone();
        pure_affine.remove("layers.0.linear_attn.out_proj.weight");
        pure_affine.remove("layers.0.linear_attn.out_proj.scales");
        let pure_before = pure_affine.clone();
        let mut pure_plq = HashMap::new();
        let (transforms, delta) = apply_clef_residency(
            &mut pure_affine,
            &mut pure_plq,
            default_plq,
            ClefResidency::NativeQuant,
        )
        .unwrap();
        assert!(transforms.is_empty());
        assert_eq!(delta, 0);
        for prefix in [
            "layers.0.mlp.gate_proj",
            "layers.0.mlp.up_proj",
            "layers.0.mlp.down_proj",
            "layers.0.linear_attn.in_proj_qkvz",
            "layers.0.linear_attn.in_proj_ba",
            "embedding",
            "lm_head",
        ] {
            assert_affine_untouched(&pure_before, &pure_affine, prefix);
        }

        // 2. Checkpoint with standalone stored-Sym8 out_proj: ONLY out_proj decodes to bf16;
        //    every affine backbone projection and table stays packed.
        let mut params = before.clone();
        let mut per_layer_quant =
            HashMap::from([("layers.0.linear_attn.out_proj".to_string(), clef_sym8_plq())]);
        let (transforms, byte_delta) = apply_clef_residency(
            &mut params,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::NativeQuant,
        )
        .unwrap();
        assert!(transforms.is_empty());
        assert_eq!(byte_delta, map_nbytes(&params) - map_nbytes(&before));
        assert_dense_bf16(&params, "layers.0.linear_attn.out_proj", &[64, 128]);
        assert!(!per_layer_quant.contains_key("layers.0.linear_attn.out_proj"));
        for prefix in [
            "layers.0.mlp.gate_proj",
            "layers.0.mlp.up_proj",
            "layers.0.mlp.down_proj",
            "layers.0.linear_attn.in_proj_qkvz",
            "layers.0.linear_attn.in_proj_ba",
            "embedding",
            "lm_head",
        ] {
            assert_affine_untouched(&before, &params, prefix);
        }

        // 3. MLP unit with one stored-Sym8 member: whole MLP decodes to bf16 while
        //    unrelated affine projections stay packed.
        let mut mixed = HashMap::new();
        for (prefix, n, k, seed) in [
            ("layers.0.mlp.gate_proj", 32, 64, 81),
            ("layers.0.mlp.down_proj", 64, 32, 82),
            ("layers.0.linear_attn.out_proj", 64, 64, 83),
        ] {
            let Some(dense) = clef_dense_or_skip(label, n, k, seed) else {
                return;
            };
            insert_affine_group(&mut mixed, prefix, &dense, 8, 32);
        }
        let Some(up) = clef_dense_or_skip(label, 32, 64, 84) else {
            return;
        };
        let (q, s) = mlx_core::convert::sym8_quantize_store(&up, "layers.0.mlp.up_proj").unwrap();
        mixed.insert("layers.0.mlp.up_proj.weight".to_string(), q.clone());
        mixed.insert("layers.0.mlp.up_proj.scales".to_string(), s);
        let mixed_before = mixed.clone();
        let mut mixed_plq = HashMap::from([("layers.0.mlp.up_proj".to_string(), clef_sym8_plq())]);
        let (transforms, delta) = apply_clef_residency(
            &mut mixed,
            &mut mixed_plq,
            default_plq,
            ClefResidency::NativeQuant,
        )
        .unwrap();
        assert!(transforms.is_empty());
        assert_eq!(delta, map_nbytes(&mixed) - map_nbytes(&mixed_before));
        assert_dense_bf16(&mixed, "layers.0.mlp.gate_proj", &[32, 64]);
        assert_dense_bf16(&mixed, "layers.0.mlp.up_proj", &[32, 64]);
        assert_dense_bf16(&mixed, "layers.0.mlp.down_proj", &[64, 32]);
        assert_affine_untouched(&mixed_before, &mixed, "layers.0.linear_attn.out_proj");
        assert!(mixed_plq.is_empty());

        // 4. Malformed stored-Sym8 pair fails loud under NativeQuant too.
        let mut bad = HashMap::from([
            ("layers.0.mlp.up_proj.weight".to_string(), q),
            (
                "layers.0.mlp.up_proj.scales".to_string(),
                MxArray::ones(&[1], Some(DType::Float32)).unwrap(),
            ),
        ]);
        let mut bad_plq = HashMap::from([("layers.0.mlp.up_proj".to_string(), clef_sym8_plq())]);
        let Err(err) = apply_clef_residency(
            &mut bad,
            &mut bad_plq,
            default_plq,
            ClefResidency::NativeQuant,
        ) else {
            panic!("malformed sym8 pair must fail loud under NativeQuant");
        };
        assert!(
            err.reason.contains("sym8 layer 'layers.0.mlp.up_proj'"),
            "{}",
            err.reason
        );
    }

    #[test]
    fn clef_load_pins_bf16_compute_dtype_packs_q8_embedding_and_plumbs_sym_zp() {
        let cfg = Qwen3_5Config {
            vocab_size: 16,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 2,
            intermediate_size: 64,
            rms_norm_eps: 1e-6,
            head_dim: 32,
            tie_word_embeddings: false,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 0,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 32,
            linear_value_head_dim: 32,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 2,
            partial_rotary_factor: 0.5,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
            qwen35_gguf_gdn_layout: None,
            kv_format: Some("bf16".to_string()),
            rope_scaling: None,
        };
        let mut inner = Qwen35Inner::new(cfg.clone()).expect("Qwen35Inner::new");
        let mut params = HashMap::new();
        let insert_q8_f16 =
            |params: &mut HashMap<String, MxArray>, prefix: &str, n: i64, k: i64| {
                let scales = MxArray::ones(&[n, k / 32], Some(DType::Float16)).unwrap();
                let biases = scales.mul_scalar(-128.0).unwrap();
                params.insert(
                    format!("{prefix}.weight"),
                    MxArray::zeros(&[n, k / 4], Some(DType::Uint32)).unwrap(),
                );
                params.insert(format!("{prefix}.scales"), scales);
                params.insert(format!("{prefix}.biases"), biases);
            };

        // Q8_0 GGUF embedding with Float16 scales makes `embedding_compute_dtype`
        // return Float16 — CLEF must still pin `compute_dtype` to BFloat16 and
        // keep the Q8_0 embedding packed.
        insert_q8_f16(&mut params, "embedding", 16, 64);
        assert_eq!(embedding_compute_dtype(&params), DType::Float16);

        insert_q8_f16(&mut params, "lm_head", 16, 64);
        // GDN layer 0: key_dim = 64, value_dim = 64 -> qkvz has 256 rows (Q8_0),
        // ba has 4 rows (Float16 dense, matching GGUF export).
        insert_q8_f16(&mut params, "layers.0.linear_attn.in_proj_qkvz", 256, 64);
        insert_q8_f16(&mut params, "layers.0.linear_attn.out_proj", 64, 64);
        params.insert(
            "layers.0.linear_attn.in_proj_ba.weight".to_string(),
            MxArray::zeros(&[4, 64], Some(DType::Float16)).unwrap(),
        );
        insert_q8_f16(&mut params, "layers.0.mlp.gate_proj", 64, 64);
        insert_q8_f16(&mut params, "layers.0.mlp.up_proj", 64, 64);
        insert_q8_f16(&mut params, "layers.0.mlp.down_proj", 64, 64);

        // Layer 1 MLP has one pre-existing Sym8 member beside affine siblings:
        // NativeQuant decodes the whole MLP unit to bf16 and the dense fallback
        // calls `mlp.finalize_gate_up()`.
        insert_q8_f16(&mut params, "layers.1.mlp.gate_proj", 64, 64);
        insert_q8_f16(&mut params, "layers.1.mlp.down_proj", 64, 64);
        let sym8_up_src = MxArray::ones(&[64, 64], Some(DType::BFloat16)).unwrap();
        let (sym8_q, sym8_s) =
            mlx_core::convert::sym8_quantize_store(&sym8_up_src, "layers.1.mlp.up_proj").unwrap();
        params.insert("layers.1.mlp.up_proj.weight".to_string(), sym8_q);
        params.insert("layers.1.mlp.up_proj.scales".to_string(), sym8_s);

        // Norms start Float32 (as GGUF imports produce) and must fold to BFloat16.
        let f32_h = MxArray::ones(&[64], Some(DType::Float32)).unwrap();
        let f32_hd = MxArray::ones(&[32], Some(DType::Float32)).unwrap();
        params.insert("final_norm.weight".to_string(), f32_h.clone());
        params.insert("layers.0.input_layernorm.weight".to_string(), f32_h.clone());
        params.insert(
            "layers.0.post_attention_layernorm.weight".to_string(),
            f32_h,
        );
        params.insert(
            "layers.0.linear_attn.norm.weight".to_string(),
            f32_hd.clone(),
        );
        params.insert(
            "layers.1.self_attn.q_norm.weight".to_string(),
            f32_hd.clone(),
        );
        params.insert("layers.1.self_attn.k_norm.weight".to_string(), f32_hd);

        let per_layer_quant =
            HashMap::from([("layers.1.mlp.up_proj".to_string(), clef_sym8_plq())]);
        let symmetric_zero_points = SymmetricZeroPoints {
            default: Some(128),
            per_layer: HashMap::from([("lm_head".to_string(), None)]),
        };

        let err = apply_weights_inner_with_residency_and_sym_zp(
            &mut inner,
            &mut params,
            &cfg,
            8,
            32,
            Some(PerLayerMode::Affine),
            &per_layer_quant,
            &symmetric_zero_points,
            false,
            None,
            Some(ClefResidency::NativeQuant),
            None,
            false,
        )
        .expect_err("partial checkpoint should fail completeness validation");
        assert!(
            err.reason.contains("missing mandatory weights"),
            "unexpected error: {}",
            err.reason
        );

        // 1. Q8_0 embedding stays packed on CLEF.
        assert!(
            inner.embedding.is_packed_quantized(),
            "CLEF must keep Q8_0 embedding packed"
        );

        // 2. Norms stay BFloat16 (never downcast to Float16 by embedding.scales).
        assert_eq!(inner.final_norm.weight().dtype().unwrap(), DType::BFloat16);
        assert_eq!(
            inner.layers[0]
                .get_input_layernorm_weight()
                .dtype()
                .unwrap(),
            DType::BFloat16
        );
        assert_eq!(
            inner.layers[0]
                .get_post_attention_layernorm_weight()
                .dtype()
                .unwrap(),
            DType::BFloat16
        );
        let AttentionType::Linear(gdn) = &inner.layers[0].attn else {
            panic!("layer 0 must be GDN");
        };
        assert_eq!(gdn.get_norm_weight().dtype().unwrap(), DType::BFloat16);
        let AttentionType::Full(attn) = &inner.layers[1].attn else {
            panic!("layer 1 must be full attention");
        };
        assert_eq!(attn.get_q_norm_weight().dtype().unwrap(), DType::BFloat16);
        assert_eq!(attn.get_k_norm_weight().dtype().unwrap(), DType::BFloat16);

        // 3. Sidecar dtype precedence: CUDA Q8_0 keeps F16 for `q8_prefill_cuda`,
        //    non-CUDA CLEF keeps BF16 promotion.
        let expected_sidecar = if mlx_core::accelerator::cuda_ops_available() {
            DType::Float16
        } else {
            DType::BFloat16
        };
        let LinearProj::Quantized(out_ql) = gdn.out_proj() else {
            panic!("layer 0 linear_attn.out_proj must be quantized");
        };
        assert_eq!(out_ql.get_scales().dtype().unwrap(), expected_sidecar);
        assert!(out_ql.is_q8_symmetric_128());
        if mlx_core::accelerator::cuda_ops_available() {
            assert_eq!(
                gdn.get_in_proj_ba_weight().dtype().unwrap(),
                DType::BFloat16,
                "CUDA CLEF must align Float16 dense in_proj_ba to BFloat16"
            );
        }

        // 4. `q8_symmetric_128` plumbing & `lm_head` override shadow.
        let Some(LinearProj::Quantized(head_ql)) = inner.lm_head.as_ref() else {
            panic!("lm_head must be quantized");
        };
        assert_eq!(head_ql.get_scales().dtype().unwrap(), expected_sidecar);
        assert!(
            !head_ql.is_q8_symmetric_128(),
            "lm_head per-layer None must shadow default symmetric_zero_point=128"
        );

        let MLPType::Dense(MLPVariant::Quantized {
            gate_proj,
            up_proj,
            down_proj,
            gate_up,
        }) = &inner.layers[0].mlp
        else {
            panic!("layer 0 MLP must stay quantized under NativeQuant");
        };
        for ql in [gate_proj, up_proj, down_proj] {
            assert_eq!(ql.get_scales().dtype().unwrap(), expected_sidecar);
            assert!(ql.is_q8_symmetric_128());
        }
        let merged = &gate_up.as_ref().expect("Q8_0 gate|up must merge").0;
        assert_eq!(merged.get_scales().dtype().unwrap(), expected_sidecar);
        assert!(merged.is_q8_symmetric_128());

        // 5. Layer 1 MLP decoded to dense BF16 and finalized via `mlp.finalize_gate_up()`.
        let MLPType::Dense(MLPVariant::Standard(dense_mlp)) = &inner.layers[1].mlp else {
            panic!("layer 1 MLP with stored-Sym8 member must install dense under NativeQuant");
        };
        assert_eq!(
            dense_mlp.get_gate_proj_weight().dtype().unwrap(),
            DType::BFloat16
        );
        assert_eq!(
            dense_mlp.get_up_proj_weight().dtype().unwrap(),
            DType::BFloat16
        );
        assert_eq!(
            dense_mlp.get_down_proj_weight().dtype().unwrap(),
            DType::BFloat16
        );
        let x = MxArray::ones(&[1, 2, 64], Some(DType::BFloat16)).unwrap();
        let y = dense_mlp.forward(&x).unwrap();
        assert_eq!(y.dtype().unwrap(), DType::BFloat16);
        assert_eq!(y.shape().unwrap().as_ref(), [1, 2, 64]);
    }

    #[test]
    fn apply_weights_releases_merged_and_reordered_sources_per_layer() {
        use mlx_core::array::memory::{FreeReleasedSources, TEST_CLEAR_CACHE_CALLS};

        let cfg = Qwen3_5Config {
            vocab_size: 16,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 2,
            intermediate_size: 64,
            rms_norm_eps: 1e-6,
            head_dim: 32,
            tie_word_embeddings: false,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 0,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 32,
            linear_value_head_dim: 32,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 2,
            partial_rotary_factor: 0.5,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
            qwen35_gguf_gdn_layout: None,
            kv_format: Some("bf16".to_string()),
            rope_scaling: None,
        };
        let mut inner = Qwen35Inner::new(cfg.clone()).expect("Qwen35Inner::new");
        let mut params = HashMap::new();
        let insert_q8_f16 =
            |params: &mut HashMap<String, MxArray>, prefix: &str, n: i64, k: i64| {
                let scales = MxArray::ones(&[n, k / 32], Some(DType::Float16)).unwrap();
                let biases = scales.mul_scalar(-128.0).unwrap();
                params.insert(
                    format!("{prefix}.weight"),
                    MxArray::zeros(&[n, k / 4], Some(DType::Uint32)).unwrap(),
                );
                params.insert(format!("{prefix}.scales"), scales);
                params.insert(format!("{prefix}.biases"), biases);
            };

        // Layer 0 (GDN): in_proj_qkvz + in_proj_ba merge; gate_proj + up_proj merge.
        insert_q8_f16(&mut params, "layers.0.linear_attn.in_proj_qkvz", 256, 64);
        insert_q8_f16(&mut params, "layers.0.linear_attn.in_proj_ba", 4, 64);
        insert_q8_f16(&mut params, "layers.0.linear_attn.out_proj", 64, 64);
        insert_q8_f16(&mut params, "layers.0.mlp.gate_proj", 64, 64);
        insert_q8_f16(&mut params, "layers.0.mlp.up_proj", 64, 64);
        insert_q8_f16(&mut params, "layers.0.mlp.down_proj", 64, 64);

        // Layer 1 (FullAttn): q_proj reorders to QGateBlock; k_proj + v_proj merge;
        // gate_proj + up_proj merge.
        insert_q8_f16(&mut params, "layers.1.self_attn.q_proj", 128, 64);
        insert_q8_f16(&mut params, "layers.1.self_attn.k_proj", 64, 64);
        insert_q8_f16(&mut params, "layers.1.self_attn.v_proj", 64, 64);
        insert_q8_f16(&mut params, "layers.1.self_attn.o_proj", 64, 64);
        insert_q8_f16(&mut params, "layers.1.mlp.gate_proj", 64, 64);
        insert_q8_f16(&mut params, "layers.1.mlp.up_proj", 64, 64);
        insert_q8_f16(&mut params, "layers.1.mlp.down_proj", 64, 64);

        let before_clears = TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
        let err = {
            let _free = FreeReleasedSources::enable(true);
            apply_weights_inner_with_residency(
                &mut inner,
                &mut params,
                &cfg,
                8,
                32,
                Some(PerLayerMode::Affine),
                &HashMap::new(),
                false,
                None,
                None,
                None,
                false,
            )
            .expect_err("partial checkpoint should fail completeness validation")
        };
        assert!(err.reason.contains("missing mandatory weights"));
        assert!(
            TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get) >= before_clears + 2,
            "each layer with replaced merged/reordered sources must trigger free_released_sources"
        );

        // Replaced sources are dropped from `params`.
        for removed in [
            "layers.0.linear_attn.in_proj_qkvz",
            "layers.0.linear_attn.in_proj_ba",
            "layers.0.mlp.gate_proj",
            "layers.0.mlp.up_proj",
            "layers.1.self_attn.q_proj",
            "layers.1.self_attn.k_proj",
            "layers.1.self_attn.v_proj",
            "layers.1.mlp.gate_proj",
            "layers.1.mlp.up_proj",
        ] {
            for suffix in ["weight", "scales", "biases"] {
                assert!(
                    !params.contains_key(&format!("{removed}.{suffix}")),
                    "replaced source '{removed}.{suffix}' must be dropped from params"
                );
            }
        }
        // Unmerged sources remain in `params` for `materialize_weights`.
        for retained in [
            "layers.0.linear_attn.out_proj",
            "layers.0.mlp.down_proj",
            "layers.1.self_attn.o_proj",
            "layers.1.mlp.down_proj",
        ] {
            assert!(
                params.contains_key(&format!("{retained}.weight")),
                "unmerged source '{retained}.weight' must stay in params"
            );
        }
    }

    /// Evaluate every array in `params` so settled device vs host accounting is deterministic.
    fn eval_param_map(params: &HashMap<String, MxArray>, label: &str) {
        let refs: Vec<&MxArray> = params.values().collect();
        MxArray::eval_arrays_with_context(&refs, label).unwrap();
    }

    /// Copy an evaluated array's bytes into a fresh `MxArray::alloc_uninit` buffer
    /// (CUDA host-backed `device == -1` on CUDA builds).
    fn copy_to_host_uninit(arr: &MxArray) -> MxArray {
        arr.eval();
        let shape = arr.shape().unwrap().to_vec();
        let dtype = arr.dtype().unwrap();
        let (host, ptr, bytes) = MxArray::alloc_uninit(&shape, dtype).unwrap();
        match dtype {
            DType::Uint32 => {
                let vals = arr.to_uint32().unwrap();
                assert_eq!(vals.len() * 4, bytes);
                // SAFETY: `ptr` owns `bytes` writable bytes and `vals` has exact length.
                unsafe {
                    std::ptr::copy_nonoverlapping(vals.as_ptr().cast::<u8>(), ptr.0, bytes);
                }
            }
            DType::Float16 | DType::BFloat16 => {
                let vals = arr.to_uint16_native().unwrap();
                assert_eq!(vals.len() * 2, bytes);
                // SAFETY: `ptr` owns `bytes` writable bytes and `vals` has exact length.
                unsafe {
                    std::ptr::copy_nonoverlapping(vals.as_ptr().cast::<u8>(), ptr.0, bytes);
                }
            }
            DType::Float32 => {
                let vals = arr.to_float32().unwrap();
                assert_eq!(vals.len() * 4, bytes);
                // SAFETY: `ptr` owns `bytes` writable bytes and `vals` has exact length.
                unsafe {
                    std::ptr::copy_nonoverlapping(vals.as_ptr().cast::<u8>(), ptr.0, bytes);
                }
            }
            other => panic!("copy_to_host_uninit: unsupported test dtype {other:?}"),
        }
        host
    }

    fn insert_host_affine_group(
        params: &mut HashMap<String, MxArray>,
        prefix: &str,
        dense: &MxArray,
        bits: i32,
        group_size: i32,
    ) {
        let mut tmp = HashMap::new();
        insert_affine_group(&mut tmp, prefix, dense, bits, group_size);
        eval_param_map(&tmp, "insert_host_affine_group");
        for (k, v) in tmp {
            params.insert(k, copy_to_host_uninit(&v));
        }
    }

    #[test]
    fn clef_residency_budget_unlimited_converts_all_units_to_sym8() {
        let label = "clef_residency_budget_unlimited_converts_all_units_to_sym8";
        let Some((mut before, default_plq)) = clef_affine_fixture(label) else {
            return;
        };
        let Some(wide) = clef_dense_or_skip(label, 64, 1024, 91) else {
            return;
        };
        insert_affine_group(
            &mut before,
            "layers.1.linear_attn.in_proj_qkvz",
            &wide,
            8,
            32,
        );
        eval_param_map(&before, label);

        let initial_quant =
            HashMap::from([("layers.0.linear_attn.out_proj".to_string(), clef_sym8_plq())]);

        let mut baseline = before.clone();
        let mut baseline_quant = initial_quant.clone();
        let (baseline_transforms, baseline_delta) = apply_clef_residency(
            &mut baseline,
            &mut baseline_quant,
            default_plq,
            ClefResidency::Sym8,
        )
        .unwrap();

        let unlimited = CudaDeviceBudget::from_limits_for_test(128 << 30, None, true);
        assert!(unlimited.is_unlimited());
        let mut params = before;
        let mut per_layer_quant = initial_quant;
        let (transforms, byte_delta) = apply_clef_residency_with_budget_for_test(
            &mut params,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
            &unlimited,
        )
        .unwrap();

        assert_eq!(per_layer_quant, baseline_quant);
        assert_eq!(byte_delta, baseline_delta);
        assert_eq!(transforms.len(), baseline_transforms.len());
        assert_eq!(
            mlx_core::utils::gguf_import::gate::manifest(&params),
            mlx_core::utils::gguf_import::gate::manifest(&baseline),
        );
        assert_eq!(
            params["layers.1.linear_attn.in_proj_qkvz.weight"]
                .dtype()
                .unwrap(),
            DType::Int8
        );
        assert!(transforms.contains_key("layers.1.linear_attn.in_proj_qkvz"));
    }

    #[test]
    fn clef_residency_budget_exhausted_keeps_native_quant_without_allocating_sym8() {
        let label = "clef_residency_budget_exhausted_keeps_native_quant_without_allocating_sym8";
        let mut before = HashMap::new();
        let prefixes = [
            ("layers.0.mlp.gate_proj", 64, 128, 11),
            ("layers.0.mlp.up_proj", 64, 128, 12),
            ("layers.0.mlp.down_proj", 128, 64, 13),
            ("layers.0.linear_attn.in_proj_qkvz", 96, 128, 14),
            ("layers.0.linear_attn.in_proj_ba", 8, 128, 15),
            ("layers.0.linear_attn.out_proj", 64, 1024, 16),
            ("embedding", 48, 128, 17),
            ("lm_head", 48, 128, 18),
        ];
        for (prefix, n, k, seed) in prefixes {
            let Some(dense) = clef_dense_or_skip(label, n, k, seed) else {
                return;
            };
            insert_affine_group(&mut before, prefix, &dense, 8, 32);
        }
        eval_param_map(&before, label);
        let default_plq = default_per_layer_quant(8, 32, PerLayerMode::Affine);
        let before_ptrs: HashMap<String, *mut mlx_sys::mlx_array> = before
            .iter()
            .map(|(k, v)| (k.clone(), v.as_raw_ptr()))
            .collect();

        // 8 GiB discrete GPU with 2 GiB free == 2 GiB reserve => 0 remaining bytes.
        let exhausted = CudaDeviceBudget::from_limits_for_test(8 << 30, Some(2 << 30), false);
        assert!(!exhausted.is_unlimited());
        assert_eq!(exhausted.remaining_bytes(), 0);

        let mut params = before.clone();
        let mut per_layer_quant = HashMap::new();
        let (transforms, byte_delta) = apply_clef_residency_with_budget_for_test(
            &mut params,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
            &exhausted,
        )
        .unwrap();

        assert!(
            transforms.is_empty(),
            "exhausted budget must not attach rotations"
        );
        assert_eq!(
            byte_delta, 0,
            "exhausted budget must leave resident bytes unchanged"
        );
        assert!(
            per_layer_quant.is_empty(),
            "exhausted budget must not insert Sym8 overrides"
        );
        for (prefix, _, _, _) in prefixes {
            assert_affine_untouched(&before, &params, prefix);
            for suffix in ["weight", "scales", "biases"] {
                let key = format!("{prefix}.{suffix}");
                assert_eq!(
                    params[&key].as_raw_ptr(),
                    before_ptrs[&key],
                    "exhausted budget must not reallocate '{key}'"
                );
            }
        }
    }

    #[test]
    fn clef_residency_budget_releases_replaced_device_source_and_falls_back_on_overflow() {
        let label =
            "clef_residency_budget_releases_replaced_device_source_and_falls_back_on_overflow";
        let mut before = HashMap::new();
        for (prefix, n, k, seed) in [
            ("layers.0.linear_attn.in_proj_qkvz", 256, 512, 31),
            ("layers.1.linear_attn.in_proj_qkvz", 256, 512, 32),
            ("layers.2.linear_attn.in_proj_qkvz", 512, 512, 33),
        ] {
            let Some(dense) = clef_dense_or_skip(label, n, k, seed) else {
                return;
            };
            insert_affine_group(&mut before, prefix, &dense, 8, 32);
        }
        eval_param_map(&before, label);
        let default_plq = default_per_layer_quant(8, 32, PerLayerMode::Affine);

        let align = |b: u64| CudaDeviceBudget::align_bytes(b).unwrap();
        let unit0_output = align(256 * 512) + align(256 * 4);
        let unit0_scratch = if mlx_core::accelerator::cuda_sym8_available() {
            0
        } else {
            align(256 * 512 * 2)
        };
        let unit0_peak = unit0_output + unit0_scratch;
        let source0_freed: u64 = ["weight", "scales", "biases"]
            .iter()
            .map(|s| {
                align(before[&format!("layers.0.linear_attn.in_proj_qkvz.{s}")].nbytes() as u64)
            })
            .sum();
        assert!(
            source0_freed > unit0_output,
            "Q8_0 source ({source0_freed}) should exceed Sym8 output ({unit0_output})"
        );

        // Give the budget room for exactly ONE unit's peak (not two without source release).
        let budget =
            CudaDeviceBudget::from_limits_for_test(8 << 30, Some((2 << 30) + unit0_peak), false);
        assert_eq!(budget.remaining_bytes(), unit0_peak);

        let mut params = before.clone();
        let mut per_layer_quant = HashMap::new();
        let (_, byte_delta) = apply_clef_residency_with_budget_for_test(
            &mut params,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
            &budget,
        )
        .unwrap();

        // Both Unit 0 and Unit 1 convert because Unit 0 released its replaced device source.
        for converted in [
            "layers.0.linear_attn.in_proj_qkvz",
            "layers.1.linear_attn.in_proj_qkvz",
        ] {
            assert_eq!(
                params[&format!("{converted}.weight")].dtype().unwrap(),
                DType::Int8,
                "{converted} must convert to Sym8"
            );
            assert!(!params.contains_key(&format!("{converted}.biases")));
            assert_eq!(per_layer_quant.get(converted), Some(&clef_sym8_plq()));
        }
        // Larger Unit 2 exceeds the remaining budget and stays in native packed Q8_0.
        assert_affine_untouched(&before, &params, "layers.2.linear_attn.in_proj_qkvz");
        assert!(
            !per_layer_quant.contains_key("layers.2.linear_attn.in_proj_qkvz"),
            "overflow unit must not get a Sym8 override"
        );
        assert_eq!(
            params["layers.2.linear_attn.in_proj_qkvz.weight"].as_raw_ptr(),
            before["layers.2.linear_attn.in_proj_qkvz.weight"].as_raw_ptr(),
        );
        assert_eq!(byte_delta, map_nbytes(&params) - map_nbytes(&before));
        assert_eq!(
            budget.remaining_bytes(),
            unit0_peak + 2 * (source0_freed - unit0_output),
            "budget must reflect released device source bytes without double-charging"
        );

        // On CUDA, host-backed sources must NOT credit freed VRAM when converted:
        // with budget == unit0_peak, Unit 0 consumes unit0_output permanently and Unit 1 overflows.
        if mlx_core::accelerator::cuda_ops_available() {
            let mut host_before = HashMap::new();
            for (prefix, seed) in [
                ("layers.0.linear_attn.in_proj_qkvz", 41),
                ("layers.1.linear_attn.in_proj_qkvz", 42),
            ] {
                let dense = clef_dense_or_skip(label, 256, 512, seed).unwrap();
                insert_host_affine_group(&mut host_before, prefix, &dense, 8, 32);
                assert!(
                    host_before[&format!("{prefix}.weight")].cuda_host_bytes() > 0,
                    "{prefix} must start host-backed on CUDA"
                );
            }
            let host_budget = CudaDeviceBudget::from_limits_for_test(
                8 << 30,
                Some((2 << 30) + unit0_peak),
                false,
            );
            let mut host_params = host_before.clone();
            let mut host_plq = HashMap::new();
            apply_clef_residency_with_budget_for_test(
                &mut host_params,
                &mut host_plq,
                default_plq,
                ClefResidency::Sym8,
                &host_budget,
            )
            .unwrap();
            assert_eq!(
                host_params["layers.0.linear_attn.in_proj_qkvz.weight"]
                    .dtype()
                    .unwrap(),
                DType::Int8
            );
            assert_eq!(
                host_budget.remaining_bytes(),
                unit0_scratch,
                "host-backed source drop must not credit freed VRAM"
            );
            assert_affine_untouched(
                &host_before,
                &host_params,
                "layers.1.linear_attn.in_proj_qkvz",
            );
            assert!(
                host_params["layers.1.linear_attn.in_proj_qkvz.weight"].cuda_host_bytes() > 0,
                "overflow unit must remain host-backed"
            );
        }
    }

    #[test]
    fn clef_residency_budget_accounts_for_q4_to_sym8_expansion_and_bf16_scratch() {
        let label = "clef_residency_budget_accounts_for_q4_to_sym8_expansion_and_bf16_scratch";
        let Some(dense) = clef_dense_or_skip(label, 256, 1024, 51) else {
            return;
        };
        let prefix = "layers.0.linear_attn.in_proj_qkvz";
        let mut before = HashMap::new();
        insert_affine_group(&mut before, prefix, &dense, 4, 32);
        eval_param_map(&before, label);
        let default_plq = default_per_layer_quant(4, 32, PerLayerMode::Affine);

        let align = |b: u64| CudaDeviceBudget::align_bytes(b).unwrap();
        let q4_source_bytes: u64 = ["weight", "scales", "biases"]
            .iter()
            .map(|s| align(before[&format!("{prefix}.{s}")].nbytes() as u64))
            .sum();
        let sym8_output = align(256 * 1024) + align(256 * 4) + align(1024 * 4);
        let bf16_scratch = align(256 * 1024 * 2);
        let peak_need = sym8_output + bf16_scratch;

        // Budget > Sym8 output (and > Q4 source) but < Sym8 output + BF16 dequant scratch:
        // must deny conversion and preserve native Q4_0.
        let tight_remaining = sym8_output + bf16_scratch / 2;
        assert!(tight_remaining > sym8_output && tight_remaining > q4_source_bytes);
        assert!(tight_remaining < peak_need);
        let tight_budget = CudaDeviceBudget::from_limits_for_test(
            8 << 30,
            Some((2 << 30) + tight_remaining),
            false,
        );
        let mut tight_params = before.clone();
        let mut tight_plq = HashMap::new();
        let (tight_transforms, tight_delta) = apply_clef_residency_with_budget_for_test(
            &mut tight_params,
            &mut tight_plq,
            default_plq,
            ClefResidency::Sym8,
            &tight_budget,
        )
        .unwrap();
        assert!(tight_transforms.is_empty());
        assert_eq!(tight_delta, 0);
        assert!(tight_plq.is_empty());
        assert_affine_untouched(&before, &tight_params, prefix);
        assert_eq!(tight_budget.remaining_bytes(), tight_remaining);

        // Budget == exact peak_need (Sym8 output + Hadamard signs + BF16 scratch):
        // must admit conversion, release BF16 scratch + freed Q4 source, and retain net expansion.
        let exact_budget =
            CudaDeviceBudget::from_limits_for_test(8 << 30, Some((2 << 30) + peak_need), false);
        let mut exact_params = before.clone();
        let mut exact_plq = HashMap::new();
        let (exact_transforms, exact_delta) = apply_clef_residency_with_budget_for_test(
            &mut exact_params,
            &mut exact_plq,
            default_plq,
            ClefResidency::Sym8,
            &exact_budget,
        )
        .unwrap();
        assert_eq!(
            exact_params[&format!("{prefix}.weight")].dtype().unwrap(),
            DType::Int8
        );
        assert_eq!(
            exact_params[&format!("{prefix}.weight")]
                .shape()
                .unwrap()
                .as_ref(),
            [256, 1024]
        );
        assert!(!exact_params.contains_key(&format!("{prefix}.biases")));
        assert_eq!(exact_plq.get(prefix), Some(&clef_sym8_plq()));
        assert!(exact_transforms.contains_key(prefix));
        assert_eq!(exact_delta, map_nbytes(&exact_params) - map_nbytes(&before));
        assert_eq!(
            exact_budget.remaining_bytes(),
            peak_need - sym8_output + q4_source_bytes,
            "BF16 scratch and freed Q4 source must be released while Sym8 output + signs stay charged"
        );
    }

    #[test]
    fn clef_mixed_sym8_and_native_quant_layers_install_and_forward() {
        let label = "clef_mixed_sym8_and_native_quant_layers_install_and_forward";
        if unsafe { mlx_sys::mlx_gpu_architecture_gen() } < 17
            && !mlx_core::accelerator::cuda_sym8_available()
        {
            eprintln!("[{label}] SKIP: gpu gen < 17 and CUDA SM >= 8.0 unavailable");
            return;
        }
        // Full-attention layers only (`full_attention_interval = 1`) so forward
        // exercises full attention + MLP cleanly without touching cuDNN Conv1d.
        let cfg = Qwen3_5Config {
            vocab_size: 16,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 2,
            intermediate_size: 64,
            rms_norm_eps: 1e-6,
            head_dim: 32,
            tie_word_embeddings: false,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 0,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 32,
            linear_value_head_dim: 32,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 1,
            partial_rotary_factor: 0.5,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
            qwen35_gguf_gdn_layout: None,
            kv_format: Some("bf16".to_string()),
            rope_scaling: None,
        };
        let mut inner = match Qwen35Inner::new(cfg.clone()) {
            Ok(inner) => inner,
            Err(error) => {
                let message = error.reason.to_string();
                if message.contains("Metal")
                    || message.contains("device")
                    || message.contains("LayerKVPool")
                {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {message}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {message}");
            }
        };

        let default_plq = default_per_layer_quant(8, 32, PerLayerMode::Affine);
        let layer_specs = [
            ("self_attn.q_proj", 128, 64, 1),
            ("self_attn.k_proj", 64, 64, 2),
            ("self_attn.v_proj", 64, 64, 3),
            ("self_attn.o_proj", 64, 64, 4),
            ("mlp.gate_proj", 64, 64, 5),
            ("mlp.up_proj", 64, 64, 6),
            ("mlp.down_proj", 64, 64, 7),
        ];

        // Layer 0: device-resident Q8_0 converted to Sym8 under an unlimited budget.
        let mut layer0 = HashMap::new();
        for (suffix, n, k, seed) in layer_specs {
            let Some(dense) = clef_dense_or_skip(label, n, k, seed) else {
                return;
            };
            insert_affine_group(&mut layer0, &format!("layers.0.{suffix}"), &dense, 8, 32);
        }
        eval_param_map(&layer0, "layer0");
        let mut per_layer_quant = HashMap::new();
        let unlimited = CudaDeviceBudget::from_limits_for_test(128 << 30, None, true);
        let (prepared_transforms, _) = apply_clef_residency_with_budget_for_test(
            &mut layer0,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
            &unlimited,
        )
        .unwrap();

        // Layer 1: host-backed Q8_0 kept in native packed format under an exhausted discrete budget.
        let mut layer1 = HashMap::new();
        for (suffix, n, k, seed) in layer_specs {
            let Some(dense) = clef_dense_or_skip(label, n, k, seed + 100) else {
                return;
            };
            insert_host_affine_group(&mut layer1, &format!("layers.1.{suffix}"), &dense, 8, 32);
        }
        let exhausted = CudaDeviceBudget::from_limits_for_test(8 << 30, Some(2 << 30), false);
        let (layer1_transforms, layer1_delta) = apply_clef_residency_with_budget_for_test(
            &mut layer1,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
            &exhausted,
        )
        .unwrap();
        assert!(layer1_transforms.is_empty());
        assert_eq!(layer1_delta, 0);

        // Combine complete checkpoint with embedding, lm_head, and layer norms.
        let mut params = layer0;
        params.extend(layer1);
        for (prefix, n, k, seed) in [("embedding", 16, 64, 201), ("lm_head", 16, 64, 202)] {
            let dense = clef_dense_or_skip(label, n, k, seed).unwrap();
            insert_affine_group(&mut params, prefix, &dense, 8, 32);
        }
        let norm_h = MxArray::ones(&[64], Some(DType::BFloat16)).unwrap();
        let norm_hd = MxArray::ones(&[32], Some(DType::BFloat16)).unwrap();
        params.insert("final_norm.weight".to_string(), norm_h.clone());
        for layer_idx in 0..2 {
            params.insert(
                format!("layers.{layer_idx}.input_layernorm.weight"),
                norm_h.clone(),
            );
            params.insert(
                format!("layers.{layer_idx}.post_attention_layernorm.weight"),
                norm_h.clone(),
            );
            params.insert(
                format!("layers.{layer_idx}.self_attn.q_norm.weight"),
                norm_hd.clone(),
            );
            params.insert(
                format!("layers.{layer_idx}.self_attn.k_norm.weight"),
                norm_hd.clone(),
            );
        }

        apply_weights_inner_with_residency_with_cuda_ctx(
            &mut inner,
            &mut params,
            &cfg,
            8,
            32,
            Some(PerLayerMode::Affine),
            &per_layer_quant,
            &SymmetricZeroPoints::default(),
            false,
            None,
            Some(ClefResidency::Sym8),
            Some(prepared_transforms),
            false,
            CudaLoadBudgetCtx {
                budget: Some(&exhausted),
                pre_merge_device_bytes: None,
                preserve_host_backed: true,
                clef_explicit_override: false,
            },
        )
        .expect("mixed Sym8 + host-backed NativeQuant checkpoint must install cleanly");

        let sym8 = mlx_core::models::quantized_linear::SYM8_MODE.to_string();
        let affine = mlx_core::models::quantized_linear::DEFAULT_QUANT_MODE.to_string();

        // Layer 0: Sym8 everywhere; merged on CUDA SM >= 8.0.
        let AttentionType::Full(attn0) = &inner.layers[0].attn else {
            panic!("layer 0 must be full attention");
        };
        assert_eq!(attn0.q_proj_mode_and_block().0, Some(sym8.clone()));
        if mlx_core::accelerator::cuda_sym8_available() {
            assert!(attn0.has_q_gate_block_layout());
            assert!(attn0.has_merged_kv_proj());
        }
        match &inner.layers[0].mlp {
            MLPType::Dense(MLPVariant::Quantized {
                gate_proj,
                up_proj,
                down_proj,
                gate_up,
            }) => {
                for ql in [gate_proj, up_proj, down_proj] {
                    assert_eq!(ql.mode(), sym8);
                }
                assert_eq!(
                    gate_up.is_some(),
                    mlx_core::accelerator::cuda_sym8_available()
                );
            }
            MLPType::Dense(MLPVariant::Standard(_)) | MLPType::MoE(_) => {
                panic!("layer 0 MLP must be quantized Sym8")
            }
        }

        // Layer 1: NativeQuant affine everywhere; host-backed tensors stay host-backed
        // and skip GPU merges/reorders when preserve_host_backed is active.
        let AttentionType::Full(attn1) = &inner.layers[1].attn else {
            panic!("layer 1 must be full attention");
        };
        assert_eq!(attn1.q_proj_mode_and_block().0, Some(affine.clone()));
        if mlx_core::accelerator::cuda_ops_available() {
            assert!(
                attn1.get_q_proj_weight().cuda_host_bytes() > 0,
                "layer 1 q_proj must stay host-backed"
            );
            assert!(
                attn1.get_k_proj_weight().cuda_host_bytes() > 0,
                "layer 1 k_proj must stay host-backed"
            );
            assert!(
                attn1.get_v_proj_weight().cuda_host_bytes() > 0,
                "layer 1 v_proj must stay host-backed"
            );
            assert!(
                attn1.get_o_proj_weight().cuda_host_bytes() > 0,
                "layer 1 o_proj must stay host-backed"
            );
            assert!(
                !attn1.has_q_gate_block_layout(),
                "host-backed q_proj must skip GPU q/gate reorder"
            );
            assert!(
                !attn1.has_merged_kv_proj(),
                "host-backed k/v must skip GPU kv_proj merge"
            );
        }
        match &inner.layers[1].mlp {
            MLPType::Dense(MLPVariant::Quantized {
                gate_proj,
                up_proj,
                down_proj,
                gate_up,
            }) => {
                for ql in [gate_proj, up_proj, down_proj] {
                    assert_eq!(ql.mode(), affine);
                    if mlx_core::accelerator::cuda_ops_available() {
                        assert!(
                            ql.get_weight().cuda_host_bytes() > 0,
                            "layer 1 MLP weight must stay host-backed"
                        );
                    }
                }
                if mlx_core::accelerator::cuda_ops_available() {
                    assert!(
                        gate_up.is_none(),
                        "host-backed MLP must skip GPU gate_up concat_rows merge"
                    );
                }
            }
            MLPType::Dense(MLPVariant::Standard(_)) | MLPType::MoE(_) => {
                panic!("layer 1 MLP must stay native quantized")
            }
        }

        // Real forward pass across all installed attention + MLP projections of
        // Layer 0 (Sym8: merged q/gate block, merged kv_proj, merged gate_up) and
        // Layer 1 (host-backed NativeQuant: unmerged q/k/v/o and gate/up/down),
        // skipping cuDNN SDPA so the Windows test harness exits cleanly.
        let x = MxArray::ones(&[1, 2, 64], Some(DType::BFloat16)).unwrap();
        let (q0, g0, k0, v0, o0) = attn0
            .forward_projections_no_sdpa(&x)
            .expect("layer 0 Sym8 attention projections forward");
        let mlp0 = inner.layers[0]
            .mlp
            .forward(&x)
            .expect("layer 0 Sym8 MLP forward");
        let (q1, g1, k1, v1, o1) = attn1
            .forward_projections_no_sdpa(&mlp0)
            .expect("layer 1 host-backed NativeQuant attention projections forward");
        let mlp1 = inner.layers[1]
            .mlp
            .forward(&mlp0)
            .expect("layer 1 host-backed NativeQuant MLP forward");
        MxArray::eval_arrays_with_context(
            &[
                &q0, &g0, &k0, &v0, &o0, &mlp0, &q1, &g1, &k1, &v1, &o1, &mlp1,
            ],
            label,
        )
        .unwrap();
        for (name, out, expected_shape) in [
            ("layer 0 q", &q0, &[1i64, 2, 2, 32][..]),
            ("layer 0 gate", &g0, &[1, 2, 64][..]),
            ("layer 0 k", &k0, &[1, 2, 64][..]),
            ("layer 0 v", &v0, &[1, 2, 64][..]),
            ("layer 0 o", &o0, &[1, 2, 64][..]),
            ("layer 0 mlp", &mlp0, &[1, 2, 64][..]),
            ("layer 1 q", &q1, &[1, 2, 2, 32][..]),
            ("layer 1 gate", &g1, &[1, 2, 64][..]),
            ("layer 1 k", &k1, &[1, 2, 64][..]),
            ("layer 1 v", &v1, &[1, 2, 64][..]),
            ("layer 1 o", &o1, &[1, 2, 64][..]),
            ("layer 1 mlp", &mlp1, &[1, 2, 64][..]),
        ] {
            assert_eq!(out.dtype().unwrap(), DType::BFloat16, "{name} dtype");
            assert_eq!(
                out.shape().unwrap().as_ref(),
                expected_shape,
                "{name} shape"
            );
            let vals = out.astype(DType::Float32).unwrap().to_float32().unwrap();
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "{name} forward produced non-finite values"
            );
        }
    }

    #[test]
    fn clef_residency_budget_denies_mixed_dense_packed_mlp_with_error() {
        let label = "clef_residency_budget_denies_mixed_dense_packed_mlp_with_error";
        let Some(gate) = clef_dense_or_skip(label, 64, 128, 71) else {
            return;
        };
        let Some(up) = clef_dense_or_skip(label, 64, 128, 72) else {
            return;
        };
        let Some(down) = clef_dense_or_skip(label, 128, 64, 73) else {
            return;
        };

        let mut before = HashMap::new();
        insert_affine_group(&mut before, "layers.0.mlp.gate_proj", &gate, 8, 32);
        insert_affine_group(&mut before, "layers.0.mlp.up_proj", &up, 8, 32);
        before.insert("layers.0.mlp.down_proj.weight".to_string(), down);
        eval_param_map(&before, label);

        let before_ptrs: HashMap<String, *mut mlx_sys::mlx_array> = before
            .iter()
            .map(|(k, v)| (k.clone(), v.as_raw_ptr()))
            .collect();
        let default_plq = default_per_layer_quant(8, 32, PerLayerMode::Affine);
        let exhausted = CudaDeviceBudget::from_limits_for_test(16 << 30, Some(0), false);
        assert!(!exhausted.is_unlimited());
        assert_eq!(exhausted.remaining_bytes(), 0);

        let mut params = before.clone();
        let mut per_layer_quant = HashMap::new();
        let err = apply_clef_residency_with_budget_for_test(
            &mut params,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
            &exhausted,
        )
        .err()
        .expect("exhausted discrete budget must reject mixed dense+packed MLP conversion");

        assert!(
            err.reason.contains("CLEF discrete-GPU VRAM budget denied"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains("mixed dense+quantized MLP"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            per_layer_quant.is_empty(),
            "denied conversion must not mutate per_layer_quant"
        );
        assert_eq!(params.len(), before.len());
        assert_affine_untouched(&before, &params, "layers.0.mlp.gate_proj");
        assert_affine_untouched(&before, &params, "layers.0.mlp.up_proj");
        assert_dense_bf16(&params, "layers.0.mlp.down_proj", &[128, 64]);
        for (key, before_ptr) in &before_ptrs {
            assert_eq!(
                params[key].as_raw_ptr(),
                *before_ptr,
                "denied mixed MLP conversion must not reallocate '{key}'"
            );
        }
    }

    #[test]
    fn clef_residency_budget_denies_plain_fp8_e4m3_with_error() {
        let label = "clef_residency_budget_denies_plain_fp8_e4m3_with_error";
        let Some(dense) = clef_dense_or_skip(label, 64, 128, 81) else {
            return;
        };
        let prefix = "layers.0.linear_attn.out_proj";
        let (w, s_bf16) =
            mlx_core::quant::fp8_weight::quantize_per_output_channel(&dense, prefix).unwrap();
        let s = s_bf16.astype(DType::Float32).unwrap();

        let mut before = HashMap::new();
        before.insert(format!("{prefix}.weight"), w);
        before.insert(format!("{prefix}.scales"), s);
        eval_param_map(&before, label);
        assert_eq!(
            before[&format!("{prefix}.weight")].dtype().unwrap(),
            DType::Uint8
        );
        assert_eq!(
            before[&format!("{prefix}.scales")].dtype().unwrap(),
            DType::Float32
        );
        assert_eq!(
            before[&format!("{prefix}.scales")]
                .shape()
                .unwrap()
                .as_ref(),
            [64, 1]
        );

        let before_ptrs: HashMap<String, *mut mlx_sys::mlx_array> = before
            .iter()
            .map(|(k, v)| (k.clone(), v.as_raw_ptr()))
            .collect();
        let fp8_plq = PerLayerQuant {
            bits: mlx_core::quant::fp8_weight::FP8_E4M3_BITS,
            group_size: mlx_core::quant::fp8_weight::FP8_E4M3_GROUP_SIZE,
            mode: PerLayerMode::Fp8E4m3,
            input_amax: None,
            layout: Default::default(),
        };
        let initial_quant = HashMap::from([(prefix.to_string(), fp8_plq)]);
        let default_plq = default_per_layer_quant(8, 32, PerLayerMode::Affine);
        let exhausted = CudaDeviceBudget::from_limits_for_test(16 << 30, Some(0), false);
        assert!(!exhausted.is_unlimited());
        assert_eq!(exhausted.remaining_bytes(), 0);

        let mut params = before.clone();
        let mut per_layer_quant = initial_quant.clone();
        let err = apply_clef_residency_with_budget_for_test(
            &mut params,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
            &exhausted,
        )
        .err()
        .expect("exhausted discrete budget must reject plain FP8 E4M3 conversion");

        assert!(
            err.reason.contains("CLEF discrete-GPU VRAM budget denied"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains("plain FP8 E4M3"),
            "unexpected error reason: {}",
            err.reason
        );
        assert_eq!(
            per_layer_quant, initial_quant,
            "denied FP8 conversion must not mutate per_layer_quant"
        );
        assert_eq!(params.len(), before.len());
        assert_eq!(
            params[&format!("{prefix}.weight")].dtype().unwrap(),
            DType::Uint8
        );
        assert_eq!(
            params[&format!("{prefix}.scales")].dtype().unwrap(),
            DType::Float32
        );
        for (key, before_ptr) in &before_ptrs {
            assert_eq!(
                params[key].as_raw_ptr(),
                *before_ptr,
                "denied FP8 conversion must not reallocate '{key}'"
            );
        }
    }

    #[test]
    fn clef_residency_budget_admits_plain_fp8_e4m3_when_headroom_suffices() {
        let label = "clef_residency_budget_admits_plain_fp8_e4m3_when_headroom_suffices";
        let sym8_prefix = "layers.0.linear_attn.out_proj";
        let bf16_prefix = "layers.0.linear_attn.in_proj_ba";
        let Some(sym8_dense) = clef_dense_or_skip(label, 64, 1024, 91) else {
            return;
        };
        let Some(bf16_dense) = clef_dense_or_skip(label, 128, 256, 92) else {
            return;
        };

        let mut before = HashMap::new();
        for (prefix, dense) in [(sym8_prefix, &sym8_dense), (bf16_prefix, &bf16_dense)] {
            let (w, s) =
                mlx_core::quant::fp8_weight::quantize_per_output_channel(dense, prefix).unwrap();
            before.insert(format!("{prefix}.weight"), w);
            before.insert(format!("{prefix}.scales"), s);
        }
        eval_param_map(&before, label);

        let fp8_plq = PerLayerQuant {
            bits: mlx_core::quant::fp8_weight::FP8_E4M3_BITS,
            group_size: mlx_core::quant::fp8_weight::FP8_E4M3_GROUP_SIZE,
            mode: PerLayerMode::Fp8E4m3,
            input_amax: None,
            layout: Default::default(),
        };
        let budget = CudaDeviceBudget::from_limits_for_test(16 << 30, Some(16 << 30), false);
        assert!(!budget.is_unlimited());
        let initial_remaining = budget.remaining_bytes();

        let align = |b: u64| CudaDeviceBudget::align_bytes(b).unwrap();
        let sym8_source_freed = align(before[&format!("{sym8_prefix}.weight")].nbytes() as u64)
            + align(before[&format!("{sym8_prefix}.scales")].nbytes() as u64);
        let sym8_output = align(64 * 1024) + align(64 * 4) + align(1024 * 4);
        let bf16_source_freed = align(before[&format!("{bf16_prefix}.weight")].nbytes() as u64)
            + align(before[&format!("{bf16_prefix}.scales")].nbytes() as u64);
        let bf16_output = align(128 * 256 * 2);
        let expected_net_charge =
            (sym8_output - sym8_source_freed) + (bf16_output - bf16_source_freed);
        assert!(expected_net_charge > 0);

        let mut params = before.clone();
        let mut per_layer_quant = HashMap::from([
            (sym8_prefix.to_string(), fp8_plq),
            (bf16_prefix.to_string(), fp8_plq),
        ]);
        let (transforms, byte_delta) = apply_clef_residency_with_budget_for_test(
            &mut params,
            &mut per_layer_quant,
            fp8_plq,
            ClefResidency::Sym8,
            &budget,
        )
        .unwrap();

        assert_eq!(
            params[&format!("{sym8_prefix}.weight")].dtype().unwrap(),
            DType::Int8
        );
        assert_eq!(
            params[&format!("{sym8_prefix}.weight")]
                .shape()
                .unwrap()
                .as_ref(),
            [64, 1024]
        );
        assert_eq!(
            params[&format!("{sym8_prefix}.scales")].dtype().unwrap(),
            DType::Float32
        );
        assert_eq!(
            params[&format!("{sym8_prefix}.scales")]
                .shape()
                .unwrap()
                .as_ref(),
            [64]
        );
        assert!(!params.contains_key(&format!("{sym8_prefix}.biases")));
        assert_eq!(per_layer_quant.get(sym8_prefix), Some(&clef_sym8_plq()));
        assert!(transforms.contains_key(sym8_prefix));

        assert_dense_bf16(&params, bf16_prefix, &[128, 256]);
        assert!(!per_layer_quant.contains_key(bf16_prefix));
        assert!(!transforms.contains_key(bf16_prefix));

        assert_eq!(byte_delta, map_nbytes(&params) - map_nbytes(&before));
        assert_eq!(
            budget.remaining_bytes(),
            initial_remaining - expected_net_charge,
            "admitted plain FP8 conversions must account for output + freed source VRAM"
        );
    }

    #[test]
    fn clef_residency_explicit_bf16_override_fails_loud_when_budget_denies() {
        use mlx_core::models::quant_dispatch::KQuantLayout;

        let label = "clef_residency_explicit_bf16_override_fails_loud_when_budget_denies";
        let exhausted = CudaDeviceBudget::from_limits_for_test(16 << 30, Some(0), false);
        assert!(!exhausted.is_unlimited());
        assert_eq!(exhausted.remaining_bytes(), 0);

        // Case 1: Q8_0 (Affine 8-bit, g=32) unit denied under explicit CLEF_RESIDENCY=bf16.
        let prefix = "layers.0.linear_attn.out_proj";
        let Some(dense) = clef_dense_or_skip(label, 64, 128, 91) else {
            return;
        };
        let mut before_q8 = HashMap::new();
        insert_affine_group(&mut before_q8, prefix, &dense, 8, 32);
        eval_param_map(&before_q8, label);
        let q8_ptrs: HashMap<String, *mut mlx_sys::mlx_array> = before_q8
            .iter()
            .map(|(k, v)| (k.clone(), v.as_raw_ptr()))
            .collect();
        let q8_default_plq = default_per_layer_quant(8, 32, PerLayerMode::Affine);

        let mut params_q8 = before_q8.clone();
        let mut plq_q8 = HashMap::new();
        let err = apply_clef_residency_with_budget_and_override_for_test(
            &mut params_q8,
            &mut plq_q8,
            q8_default_plq,
            ClefResidency::Bf16,
            &exhausted,
            true,
        )
        .err()
        .expect("explicit CLEF_RESIDENCY=bf16 must fail loud on Q8_0 when budget denies");
        assert!(
            err.reason.contains("CLEF discrete-GPU VRAM budget denied"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains("explicit CLEF_RESIDENCY=bf16"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains(prefix),
            "error must name denied unit prefix '{prefix}': {}",
            err.reason
        );
        assert!(
            plq_q8.is_empty(),
            "denied bf16 override must not mutate per_layer_quant"
        );
        assert_eq!(params_q8.len(), before_q8.len());
        assert_affine_untouched(&before_q8, &params_q8, prefix);
        for (key, before_ptr) in &q8_ptrs {
            assert_eq!(
                params_q8[key].as_raw_ptr(),
                *before_ptr,
                "denied bf16 override must not reallocate '{key}'"
            );
        }

        // Case 2: Q4_K (Tiled64) unit denied under explicit CLEF_RESIDENCY=bf16.
        let mut before_q4k = HashMap::new();
        let Some(q4k_plq) = insert_synthetic_kquant_group(
            label,
            &mut before_q4k,
            prefix,
            PerLayerMode::Q4K,
            KQuantLayout::Tiled64,
            64,
            256,
            92,
        ) else {
            return;
        };
        let q4k_ptrs: HashMap<String, *mut mlx_sys::mlx_array> = before_q4k
            .iter()
            .map(|(k, v)| (k.clone(), v.as_raw_ptr()))
            .collect();
        let mut params_q4k = before_q4k.clone();
        let mut plq_q4k = HashMap::from([(prefix.to_string(), q4k_plq)]);
        let plq_q4k_before = plq_q4k.clone();
        let err = apply_clef_residency_with_budget_and_override_for_test(
            &mut params_q4k,
            &mut plq_q4k,
            q8_default_plq,
            ClefResidency::Bf16,
            &exhausted,
            true,
        )
        .err()
        .expect("explicit CLEF_RESIDENCY=bf16 must fail loud on Q4_K when budget denies");
        assert!(
            err.reason.contains("CLEF discrete-GPU VRAM budget denied"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains("explicit CLEF_RESIDENCY=bf16"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains(prefix),
            "error must name denied unit prefix '{prefix}': {}",
            err.reason
        );
        assert_eq!(plq_q4k, plq_q4k_before);
        assert_eq!(params_q4k.len(), before_q4k.len());
        assert_affine_untouched(&before_q4k, &params_q4k, prefix);
        for (key, before_ptr) in &q4k_ptrs {
            assert_eq!(
                params_q4k[key].as_raw_ptr(),
                *before_ptr,
                "denied bf16 override on Q4_K must not reallocate '{key}'"
            );
        }
    }

    #[test]
    fn clef_residency_explicit_sym8_override_fails_loud_when_budget_denies() {
        use mlx_core::models::quant_dispatch::KQuantLayout;

        let label = "clef_residency_explicit_sym8_override_fails_loud_when_budget_denies";
        let exhausted = CudaDeviceBudget::from_limits_for_test(16 << 30, Some(0), false);
        assert!(!exhausted.is_unlimited());
        assert_eq!(exhausted.remaining_bytes(), 0);
        let prefix = "layers.0.linear_attn.out_proj";

        // Case 1: Direct-CUDA Q8_0 unit (hits direct CUDA Sym8 budget denial when cuda_sym8_available).
        let Some(dense_q8) = clef_dense_or_skip(label, 64, 128, 93) else {
            return;
        };
        let mut before_q8 = HashMap::new();
        insert_affine_group(&mut before_q8, prefix, &dense_q8, 8, 32);
        eval_param_map(&before_q8, label);
        let q8_plq = default_per_layer_quant(8, 32, PerLayerMode::Affine);
        assert!(
            try_cuda_direct_sym8_source(&before_q8, prefix, q8_plq)
                .unwrap()
                .is_some(),
            "Q8_0 fixture must exercise the direct CUDA Sym8 path"
        );
        let q8_ptrs: HashMap<String, *mut mlx_sys::mlx_array> = before_q8
            .iter()
            .map(|(k, v)| (k.clone(), v.as_raw_ptr()))
            .collect();
        let mut params_q8 = before_q8.clone();
        let mut plq_q8 = HashMap::new();
        let err = apply_clef_residency_with_budget_and_override_for_test(
            &mut params_q8,
            &mut plq_q8,
            q8_plq,
            ClefResidency::Sym8,
            &exhausted,
            true,
        )
        .err()
        .expect("explicit CLEF_RESIDENCY=sym8 must fail loud on Q8_0 when budget denies");
        assert!(
            err.reason.contains("CLEF discrete-GPU VRAM budget denied"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains("explicit CLEF_RESIDENCY=sym8"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains(prefix),
            "error must name denied unit prefix '{prefix}': {}",
            err.reason
        );
        assert!(plq_q8.is_empty());
        assert_eq!(params_q8.len(), before_q8.len());
        assert_affine_untouched(&before_q8, &params_q8, prefix);
        for (key, before_ptr) in &q8_ptrs {
            assert_eq!(
                params_q8[key].as_raw_ptr(),
                *before_ptr,
                "denied sym8 override on Q8_0 must not reallocate '{key}'"
            );
        }

        // Case 2: Direct-CUDA Q4_K unit (Tiled64).
        let mut before_q4k = HashMap::new();
        let Some(q4k_plq) = insert_synthetic_kquant_group(
            label,
            &mut before_q4k,
            prefix,
            PerLayerMode::Q4K,
            KQuantLayout::Tiled64,
            64,
            256,
            94,
        ) else {
            return;
        };
        assert!(
            try_cuda_direct_sym8_source(&before_q4k, prefix, q4k_plq)
                .unwrap()
                .is_some(),
            "Q4_K fixture must exercise the direct CUDA Sym8 path"
        );
        let q4k_ptrs: HashMap<String, *mut mlx_sys::mlx_array> = before_q4k
            .iter()
            .map(|(k, v)| (k.clone(), v.as_raw_ptr()))
            .collect();
        let mut params_q4k = before_q4k.clone();
        let mut plq_q4k = HashMap::from([(prefix.to_string(), q4k_plq)]);
        let plq_q4k_before = plq_q4k.clone();
        let err = apply_clef_residency_with_budget_and_override_for_test(
            &mut params_q4k,
            &mut plq_q4k,
            q8_plq,
            ClefResidency::Sym8,
            &exhausted,
            true,
        )
        .err()
        .expect("explicit CLEF_RESIDENCY=sym8 must fail loud on Q4_K when budget denies");
        assert!(
            err.reason.contains("CLEF discrete-GPU VRAM budget denied"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains("explicit CLEF_RESIDENCY=sym8"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains(prefix),
            "error must name denied unit prefix '{prefix}': {}",
            err.reason
        );
        assert_eq!(plq_q4k, plq_q4k_before);
        assert_eq!(params_q4k.len(), before_q4k.len());
        assert_affine_untouched(&before_q4k, &params_q4k, prefix);
        for (key, before_ptr) in &q4k_ptrs {
            assert_eq!(
                params_q4k[key].as_raw_ptr(),
                *before_ptr,
                "denied sym8 override on Q4_K must not reallocate '{key}'"
            );
        }

        // Case 3: Non-direct Affine 4-bit (Q4_0) unit (hits general budgeted denial path).
        let Some(dense_q4) = clef_dense_or_skip(label, 64, 128, 95) else {
            return;
        };
        let mut before_q4 = HashMap::new();
        insert_affine_group(&mut before_q4, prefix, &dense_q4, 4, 32);
        eval_param_map(&before_q4, label);
        let q4_plq = default_per_layer_quant(4, 32, PerLayerMode::Affine);
        assert!(
            try_cuda_direct_sym8_source(&before_q4, prefix, q4_plq)
                .unwrap()
                .is_none(),
            "Affine 4-bit fixture must exercise the general budgeted Sym8 path"
        );
        let q4_ptrs: HashMap<String, *mut mlx_sys::mlx_array> = before_q4
            .iter()
            .map(|(k, v)| (k.clone(), v.as_raw_ptr()))
            .collect();
        let mut params_q4 = before_q4.clone();
        let mut plq_q4 = HashMap::new();
        let err = apply_clef_residency_with_budget_and_override_for_test(
            &mut params_q4,
            &mut plq_q4,
            q4_plq,
            ClefResidency::Sym8,
            &exhausted,
            true,
        )
        .err()
        .expect("explicit CLEF_RESIDENCY=sym8 must fail loud on Affine 4-bit when budget denies");
        assert!(
            err.reason.contains("CLEF discrete-GPU VRAM budget denied"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains("explicit CLEF_RESIDENCY=sym8"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains(prefix),
            "error must name denied unit prefix '{prefix}': {}",
            err.reason
        );
        assert!(plq_q4.is_empty());
        assert_eq!(params_q4.len(), before_q4.len());
        assert_affine_untouched(&before_q4, &params_q4, prefix);
        for (key, before_ptr) in &q4_ptrs {
            assert_eq!(
                params_q4[key].as_raw_ptr(),
                *before_ptr,
                "denied sym8 override on Affine 4-bit must not reallocate '{key}'"
            );
        }
    }

    #[test]
    fn clef_residency_discrete_gpu_auto_selects_native_when_kquant_fits_but_sym8_overflows() {
        use ClefResidency::*;
        use mlx_core::utils::gguf::{GgufFile, GgufMetaValue, GgufTensorInfo, GgufTensorType};
        use mlx_core::utils::gguf_plan::{ImportPlan, OutputRole};
        use std::collections::BTreeSet;

        const GIB: u64 = 1u64 << 30;
        const MIB: u64 = 1u64 << 20;

        // 1. 9B Q4_K_M on 16 GB discrete GPU: sym8_peak <= budget -> Sym8.
        let fit_9b_16gb = DiscreteGpuMemoryFit {
            native_bytes: 6_500 * MIB,
            sym8_bytes: 9_200 * MIB,
            sym8_peak_bytes: 9_400 * MIB,
            budget_bytes: 14 * GIB,
            native_executable: true,
        };
        assert_eq!(
            resolve_clef_residency_for_load(true, false, true, true, None, Some(fit_9b_16gb)),
            Sym8
        );

        // 2. 27B Q4_K_M on 24 GB discrete GPU: native 19.4 GiB <= 21 GiB < sym8_peak 25.8 GiB -> NativeQuant.
        let fit_27b_24gb = DiscreteGpuMemoryFit {
            native_bytes: 19_865 * MIB,
            sym8_bytes: 26_112 * MIB,
            sym8_peak_bytes: 26_419 * MIB,
            budget_bytes: 21 * GIB,
            native_executable: true,
        };
        assert_eq!(
            resolve_clef_residency_for_load(true, false, true, true, None, Some(fit_27b_24gb)),
            NativeQuant
        );

        // 3. 27B Q4_K_M on 16 GB discrete GPU: 14 GiB < native 19.4 GiB < sym8_peak 25.8 GiB -> NativeQuant (less PCIe spill).
        let fit_27b_16gb = DiscreteGpuMemoryFit {
            budget_bytes: 14 * GIB,
            ..fit_27b_24gb
        };
        assert_eq!(
            resolve_clef_residency_for_load(true, false, true, true, None, Some(fit_27b_16gb)),
            NativeQuant
        );

        // 4. 27B Q8_0 on 24 GB discrete GPU: native 28 GiB >= sym8 26 GiB -> Sym8 (smaller and faster).
        let fit_27b_q8_24gb = DiscreteGpuMemoryFit {
            native_bytes: 28 * GIB,
            sym8_bytes: 26 * GIB,
            sym8_peak_bytes: 26 * GIB + 300 * MIB,
            budget_bytes: 21 * GIB,
            native_executable: true,
        };
        assert_eq!(
            resolve_clef_residency_for_load(true, false, true, true, None, Some(fit_27b_q8_24gb)),
            Sym8
        );

        // 5. Non-native-executable quant -> Sym8 even when sym8_peak > budget.
        let fit_non_exec = DiscreteGpuMemoryFit {
            native_executable: false,
            ..fit_27b_24gb
        };
        assert_eq!(
            resolve_clef_residency_for_load(true, false, true, true, None, Some(fit_non_exec)),
            Sym8
        );

        // 6. Explicit CLEF_RESIDENCY override ALWAYS wins over discrete-GPU auto-selection
        //    and records `explicit_override = true` only when active on this host.
        assert_eq!(
            resolve_clef_residency_for_load_detailed(
                true,
                false,
                true,
                true,
                Some("sym8"),
                Some(fit_27b_24gb),
            ),
            ResolvedClefResidency {
                residency: Sym8,
                explicit_override: true,
            }
        );
        assert_eq!(
            resolve_clef_residency_for_load_detailed(
                true,
                false,
                true,
                true,
                Some("native"),
                Some(fit_9b_16gb),
            ),
            ResolvedClefResidency {
                residency: NativeQuant,
                explicit_override: true,
            }
        );
        assert_eq!(
            resolve_clef_residency_for_load_detailed(
                true,
                false,
                true,
                true,
                Some("NATIVE_QUANT"),
                Some(fit_9b_16gb),
            ),
            ResolvedClefResidency {
                residency: NativeQuant,
                explicit_override: true,
            }
        );
        assert_eq!(
            resolve_clef_residency_for_load_detailed(
                true,
                false,
                true,
                true,
                Some("bf16"),
                Some(fit_27b_24gb),
            ),
            ResolvedClefResidency {
                residency: Bf16,
                explicit_override: true,
            }
        );
        // Unrecognized override (`bogus`), whitespace-only, ignored pre-Ampere `sym8`,
        // non-CUDA, unquantized, and unset MUST keep `explicit_override = false`.
        assert_eq!(
            resolve_clef_residency_for_load_detailed(
                true,
                false,
                true,
                true,
                Some("bogus"),
                Some(fit_27b_24gb),
            ),
            ResolvedClefResidency {
                residency: NativeQuant,
                explicit_override: false,
            }
        );
        assert_eq!(
            resolve_clef_residency_for_load_detailed(true, false, true, true, Some("bogus"), None),
            ResolvedClefResidency {
                residency: Sym8,
                explicit_override: false,
            }
        );
        assert_eq!(
            resolve_clef_residency_for_load_detailed(
                true,
                false,
                true,
                true,
                Some("   "),
                Some(fit_27b_24gb),
            ),
            ResolvedClefResidency {
                residency: NativeQuant,
                explicit_override: false,
            }
        );
        assert_eq!(
            resolve_clef_residency_for_load_detailed(
                true,
                false,
                true,
                false,
                Some("sym8"),
                Some(fit_27b_24gb),
            ),
            ResolvedClefResidency {
                residency: Bf16,
                explicit_override: false,
            }
        );
        assert_eq!(
            resolve_clef_residency_for_load_detailed(
                true,
                true,
                false,
                false,
                Some("bf16"),
                Some(fit_27b_24gb),
            ),
            ResolvedClefResidency {
                residency: Sym8,
                explicit_override: false,
            }
        );
        assert_eq!(
            resolve_clef_residency_for_load_detailed(
                false,
                false,
                true,
                true,
                Some("bf16"),
                Some(fit_27b_24gb),
            ),
            ResolvedClefResidency {
                residency: Bf16,
                explicit_override: false,
            }
        );
        assert_eq!(
            resolve_clef_residency_for_load(
                true,
                false,
                true,
                true,
                Some("sym8"),
                Some(fit_27b_24gb),
            ),
            Sym8
        );
        assert_eq!(
            resolve_clef_residency_for_load(
                true,
                false,
                true,
                true,
                Some("native"),
                Some(fit_9b_16gb),
            ),
            NativeQuant
        );
        assert_eq!(
            resolve_clef_residency_for_load(
                true,
                false,
                true,
                true,
                Some("bf16"),
                Some(fit_27b_24gb),
            ),
            Bf16
        );
        // Non-CUDA Metal ignores discrete-GPU CUDA fit.
        assert_eq!(
            resolve_clef_residency_for_load(true, true, false, false, None, Some(fit_27b_24gb)),
            Sym8
        );

        // 7. Verify GGUF header + ImportPlan estimator distinguishes tiled KQuantPrefill
        //    checkpoints (`native_executable = true`, `native < sym8 < sym8_peak`) from
        //    untiled checkpoints (`native_executable = false`).
        let mut cfg = no_mtp_layer_cfg();
        cfg.tie_word_embeddings = false;
        let mut header = GgufFile {
            version: 3,
            tensor_count: 6,
            alignment: 32,
            data_offset: 0,
            metadata: HashMap::from([(
                "general.architecture".into(),
                GgufMetaValue::String("clef".into()),
            )]),
            tensors: vec![
                // GGUF dims are reversed from MLX [N, K]: dims = [K, N].
                GgufTensorInfo {
                    name: "token_embd.weight".into(),
                    n_dims: 2,
                    dims: vec![2048, 1024],
                    tensor_type: GgufTensorType::Q6K,
                    offset: 0,
                },
                GgufTensorInfo {
                    name: "output.weight".into(),
                    n_dims: 2,
                    dims: vec![2048, 1024],
                    tensor_type: GgufTensorType::Q6K,
                    offset: 0,
                },
                GgufTensorInfo {
                    name: "blk.0.ffn_gate.weight".into(),
                    n_dims: 2,
                    dims: vec![2048, 4096],
                    tensor_type: GgufTensorType::Q4K,
                    offset: 0,
                },
                GgufTensorInfo {
                    name: "blk.0.ffn_up.weight".into(),
                    n_dims: 2,
                    dims: vec![2048, 4096],
                    tensor_type: GgufTensorType::Q4K,
                    offset: 0,
                },
                GgufTensorInfo {
                    name: "blk.0.ffn_down.weight".into(),
                    n_dims: 2,
                    dims: vec![4096, 2048],
                    tensor_type: GgufTensorType::Q6K,
                    offset: 0,
                },
                GgufTensorInfo {
                    name: "blk.0.ssm_beta.weight".into(),
                    n_dims: 2,
                    dims: vec![2048, 32],
                    tensor_type: GgufTensorType::F16,
                    offset: 0,
                },
            ],
        };
        let make_plan = |tiled: &[&str]| ImportPlan {
            role: OutputRole::Primary,
            import_k_quants: true,
            native_qwen35_layout: true,
            prism: false,
            tie_word_embeddings: false,
            preserve_dtype_keys: HashSet::new(),
            tiled_gguf_names: tiled.iter().map(|s| (*s).to_string()).collect(),
            tiled_prefixes: BTreeSet::new(),
            config: None,
            clef_head_config: None,
            asset_copies: Vec::new(),
            strict_asset_copies: false,
            muse_secondary: false,
            ple_shard: None,
            stop_token_ids: Vec::new(),
        };

        let tiled_plan = make_plan(&[
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
        ]);
        let fit_tiled = estimate_clef_gguf_discrete_fit(&header, &tiled_plan, &cfg, 16 * MIB)
            .expect("quantized GGUF produces memory fit");
        assert!(fit_tiled.native_executable);
        assert!(fit_tiled.native_bytes < fit_tiled.sym8_bytes);
        assert!(fit_tiled.sym8_bytes < fit_tiled.sym8_peak_bytes);
        assert_eq!(
            resolve_clef_residency_for_load(true, false, true, true, None, Some(fit_tiled)),
            NativeQuant
        );

        let untiled_plan = make_plan(&[]);
        let fit_untiled = estimate_clef_gguf_discrete_fit(&header, &untiled_plan, &cfg, 16 * MIB)
            .expect("quantized GGUF produces memory fit");
        assert!(!fit_untiled.native_executable);
        assert_eq!(
            resolve_clef_residency_for_load(true, false, true, true, None, Some(fit_untiled)),
            Sym8
        );

        // Mixed dense+quantized MLP (Q4_K gate/up + dense BF16 down) cannot install
        // as NativeQuant; both GGUF and params estimators must set native_executable=false.
        header.tensors[4].tensor_type = GgufTensorType::BF16;
        let mixed_plan = make_plan(&["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"]);
        let fit_mixed_gguf = estimate_clef_gguf_discrete_fit(&header, &mixed_plan, &cfg, 16 * MIB)
            .expect("mixed MLP GGUF produces memory fit");
        assert!(!fit_mixed_gguf.native_executable);
        assert_eq!(
            resolve_clef_residency_for_load(true, false, true, true, None, Some(fit_mixed_gguf)),
            Sym8
        );

        let mut mixed_params: HashMap<String, MxArray> = HashMap::new();
        let mut mixed_plq: HashMap<String, PerLayerQuant> = HashMap::new();
        let plq_gate = insert_synthetic_kquant_group(
            "mixed_fit_gate",
            &mut mixed_params,
            "layers.0.mlp.gate_proj",
            PerLayerMode::Q4K,
            mlx_core::models::quant_dispatch::KQuantLayout::Tiled64,
            64,
            2048,
            1,
        )
        .expect("q4k plq");
        let plq_up = insert_synthetic_kquant_group(
            "mixed_fit_up",
            &mut mixed_params,
            "layers.0.mlp.up_proj",
            PerLayerMode::Q4K,
            mlx_core::models::quant_dispatch::KQuantLayout::Tiled64,
            64,
            2048,
            2,
        )
        .expect("q4k plq");
        mixed_plq.insert("layers.0.mlp.gate_proj".to_string(), plq_gate);
        mixed_plq.insert("layers.0.mlp.up_proj".to_string(), plq_up);
        mixed_params.insert(
            "layers.0.mlp.down_proj.weight".to_string(),
            MxArray::zeros(&[2048, 64], Some(DType::BFloat16)).expect("dense down"),
        );
        let budget = mlx_core::utils::gguf_gpu::CudaDeviceBudget::from_limits_for_test(
            16 * GIB,
            Some(16 * GIB),
            false,
        );
        let empty_pre_merge = HashMap::new();
        let fit_mixed_params = estimate_clef_params_discrete_fit(
            &mixed_params,
            &mixed_plq,
            plq_gate,
            &budget,
            &empty_pre_merge,
        )
        .expect("mixed MLP params produces memory fit");
        assert!(!fit_mixed_params.native_executable);
        assert_eq!(
            resolve_clef_residency_for_load(true, false, true, true, None, Some(fit_mixed_params)),
            Sym8
        );
    }

    fn insert_synthetic_kquant_group(
        label: &str,
        params: &mut HashMap<String, MxArray>,
        prefix: &str,
        mode: PerLayerMode,
        layout: mlx_core::models::quant_dispatch::KQuantLayout,
        n: i64,
        k: i64,
        seed: u32,
    ) -> Option<PerLayerQuant> {
        use mlx_core::models::quant_dispatch::{
            KQuantLayout, kquant_mode_params, kquant_tile_rows,
        };

        let kq = kquant_mode_params(mode).expect("kquant mode");
        let is_q6k = matches!(mode, PerLayerMode::Q6K);
        assert!(matches!(mode, PerLayerMode::Q4K | PerLayerMode::Q6K));
        assert!(k >= 256 && k % 256 == 0);
        if layout == KQuantLayout::Tiled64 {
            assert_eq!(n % 64, 0);
        }

        let mut state = seed;
        let mut next_u32 = move || -> u32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };

        let w_cols = (k * i64::from(kq.bits)) / 32;
        let s_cols = k / 16;
        let b_cols = if is_q6k { k / 256 } else { k / 128 };

        let w_data: Vec<u32> = (0..(n * w_cols) as usize).map(|_| next_u32()).collect();
        let mut w = match MxArray::from_uint32(&w_data, &[n, w_cols]) {
            Ok(a) => a,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return None;
                }
                panic!("unexpected array construction failure in {label}: {msg}");
            }
        };
        let mut s = if is_q6k {
            let s_data: Vec<i8> = (0..(n * s_cols) as usize)
                .map(|_| ((next_u32() >> 24) % 48) as i8 - 24)
                .collect();
            MxArray::from_int8(&s_data, &[n, s_cols]).unwrap()
        } else {
            let s_data: Vec<u8> = (0..(n * s_cols) as usize)
                .map(|_| ((next_u32() >> 24) % 31 + 1) as u8)
                .collect();
            MxArray::from_uint8(&s_data, &[n, s_cols]).unwrap()
        };
        let b_data: Vec<f32> = (0..(n * b_cols) as usize)
            .map(|_| 0.002 + ((next_u32() >> 8) as f32 / (1u32 << 24) as f32) * 0.006)
            .collect();
        let mut b = MxArray::from_float32(&b_data, &[n, b_cols])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();

        if layout == KQuantLayout::Tiled64 {
            w = kquant_tile_rows(&w, i64::from(kq.bits)).unwrap();
            s = kquant_tile_rows(&s, i64::from(kq.scale_entries_per_super_block())).unwrap();
            b = kquant_tile_rows(&b, i64::from(kq.bias_entries_per_super_block)).unwrap();
        }
        MxArray::eval_arrays_with_context(&[&w, &s, &b], label).unwrap();
        if mlx_core::accelerator::cuda_ops_available() {
            if let Some(dev) = w.ensure_cuda_device().unwrap() {
                w = dev;
            }
            if let Some(dev) = s.ensure_cuda_device().unwrap() {
                s = dev;
            }
            if let Some(dev) = b.ensure_cuda_device().unwrap() {
                b = dev;
            }
        }
        params.insert(format!("{prefix}.weight"), w);
        params.insert(format!("{prefix}.scales"), s);
        params.insert(format!("{prefix}.biases"), b);

        Some(PerLayerQuant {
            bits: kq.bits,
            group_size: kq.group_size,
            mode,
            input_amax: None,
            layout,
        })
    }

    #[test]
    fn clef_sym8_fused_kquant_residency_converts_q4k_and_q6k_tiled64_and_rowmajor() {
        use mlx_core::models::quant_dispatch::KQuantLayout;

        let label = "clef_sym8_fused_kquant_residency_converts_q4k_and_q6k_tiled64_and_rowmajor";
        let specs = [
            // Mixed Q4_K gate/up + Q6_K down MLP unit (Tiled64, rotated K=1024).
            (
                "layers.0.mlp.gate_proj",
                PerLayerMode::Q4K,
                KQuantLayout::Tiled64,
                256i64,
                1024i64,
                101u32,
            ),
            (
                "layers.0.mlp.up_proj",
                PerLayerMode::Q4K,
                KQuantLayout::Tiled64,
                256,
                1024,
                102,
            ),
            (
                "layers.0.mlp.down_proj",
                PerLayerMode::Q6K,
                KQuantLayout::Tiled64,
                256,
                1024,
                103,
            ),
            // Standalone RowMajor Q4_K (N % 64 != 0, unrotated K=512).
            (
                "layers.0.self_attn.o_proj",
                PerLayerMode::Q4K,
                KQuantLayout::RowMajor,
                96,
                512,
                104,
            ),
            // Standalone RowMajor Q6_K (N % 64 != 0, unrotated K=512).
            (
                "layers.0.linear_attn.out_proj",
                PerLayerMode::Q6K,
                KQuantLayout::RowMajor,
                96,
                512,
                105,
            ),
        ];

        let mut before = HashMap::new();
        let mut initial_plq = HashMap::new();
        for &(prefix, mode, layout, n, k, seed) in &specs {
            let Some(plq) =
                insert_synthetic_kquant_group(label, &mut before, prefix, mode, layout, n, k, seed)
            else {
                return;
            };
            initial_plq.insert(prefix.to_string(), plq);
        }
        eval_param_map(&before, label);

        // Verify direct source extractor recognizes every Q4_K / Q6_K RowMajor & Tiled64 entry.
        for &(prefix, mode, layout, _, k, _) in &specs {
            let plq = initial_plq[prefix];
            let src = try_cuda_direct_sym8_source(&before, prefix, plq)
                .unwrap()
                .unwrap_or_else(|| panic!("{prefix} must match CudaDirectSym8Source"));
            match src {
                CudaDirectSym8Source::KQuant(kq) => {
                    assert_eq!(kq.is_q6k, mode == PerLayerMode::Q6K, "{prefix} is_q6k");
                    assert_eq!(kq.tiled, layout == KQuantLayout::Tiled64, "{prefix} tiled");
                    assert_eq!(kq.k, k, "{prefix} k");
                }
                CudaDirectSym8Source::Q8(_) => panic!("{prefix} must resolve as KQuant, not Q8"),
            }
        }

        let align = |b: u64| CudaDeviceBudget::align_bytes(b).unwrap();
        let mlp_sym8_output = 3 * (align(256 * 1024) + align(256 * 4)) + align(1024 * 4);
        let mlp_bf16_scratch = 3 * align(256 * 1024 * 2);
        let standalone_sym8_output = 2 * (align(96 * 512) + align(96 * 4));
        // Tight discrete budget: strictly larger than Sym8 output alone, yet strictly
        // smaller than Sym8 + BF16 dequant scratch (which the unfused fallback requires).
        let tight_remaining = mlp_sym8_output + standalone_sym8_output;
        assert!(tight_remaining > mlp_sym8_output);
        assert!(tight_remaining < mlp_sym8_output + mlp_bf16_scratch);

        let tight_budget = CudaDeviceBudget::from_limits_for_test(
            8 << 30,
            Some((2 << 30) + tight_remaining),
            false,
        );
        let default_plq = default_per_layer_quant(8, 32, PerLayerMode::Affine);
        let mut params = before.clone();
        let mut per_layer_quant = initial_plq.clone();
        let (transforms, byte_delta) = apply_clef_residency_with_budget_for_test(
            &mut params,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
            &tight_budget,
        )
        .unwrap();

        if mlx_core::accelerator::cuda_sym8_available() {
            assert_eq!(byte_delta, map_nbytes(&params) - map_nbytes(&before));
            for &(prefix, _, _, n, k, _) in &specs {
                let w = params.get(&format!("{prefix}.weight")).expect("weight");
                let s = params.get(&format!("{prefix}.scales")).expect("scales");
                assert_eq!(w.dtype().unwrap(), DType::Int8, "{prefix} weight dtype");
                assert_eq!(
                    w.shape().unwrap().as_ref(),
                    &[n, k],
                    "{prefix} weight shape"
                );
                assert_eq!(s.dtype().unwrap(), DType::Float32, "{prefix} scales dtype");
                assert_eq!(s.shape().unwrap().as_ref(), &[n], "{prefix} scales shape");
                assert!(
                    !params.contains_key(&format!("{prefix}.biases")),
                    "{prefix} .biases must be removed after Sym8 conversion"
                );
                assert_eq!(
                    per_layer_quant.get(prefix),
                    Some(&clef_sym8_plq()),
                    "{prefix} per_layer_quant"
                );
                let expect_rotated = k % CLEF_SYM8_HADAMARD_BLOCK == 0;
                assert_eq!(
                    transforms.contains_key(prefix),
                    expect_rotated,
                    "{prefix} rotation presence"
                );

                // Verify dequantized numeric parity against reference dequant (+ rotation).
                let ref_dense = dequantize_source_head(&before, prefix, initial_plq[prefix])
                    .unwrap()
                    .expect("kquant source dequantizes")
                    .astype(DType::Float32)
                    .unwrap();
                let ref_target = match transforms.get(prefix) {
                    Some(t) => t.apply(&ref_dense, false).unwrap(),
                    None => ref_dense,
                };
                ref_target.eval();
                let ref_vals = ref_target.to_float32().unwrap();
                let q_vals = w.astype(DType::Float32).unwrap().to_float32().unwrap();
                let s_vals = s.to_float32().unwrap();
                let (nu, ku) = (n as usize, k as usize);
                for row in 0..nu {
                    let scale = s_vals[row];
                    assert!(
                        scale.is_finite() && scale > 0.0,
                        "{prefix} row {row} scale {scale}"
                    );
                    let row_ref = &ref_vals[row * ku..(row + 1) * ku];
                    let row_max = row_ref.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    let mut sum_sq_err = 0.0f64;
                    let mut sum_sq_ref = 0.0f64;
                    for col in 0..ku {
                        let idx = row * ku + col;
                        let diff = ref_vals[idx] - scale * q_vals[idx];
                        let err = diff.abs();
                        sum_sq_err += f64::from(diff) * f64::from(diff);
                        sum_sq_ref += f64::from(ref_vals[idx]) * f64::from(ref_vals[idx]);
                        // Unrotated: per-element BF16 half-ULP slack from `dequantize_source_head`.
                        // Rotated: BF16 pre-rounding mixes across the 1024-wide FWHT block, so
                        // per-entry slack scales with `row_max` rather than local `|ref|`.
                        let limit = if expect_rotated {
                            scale / 2.0 + row_max / 64.0 + 1e-4
                        } else {
                            scale / 2.0 + ref_vals[idx].abs() / 256.0 + 1e-5
                        };
                        assert!(
                            err <= limit,
                            "{prefix} [{row},{col}]: |ref - s*q| = {err} > {limit} \
                             (ref={}, row_max={row_max}, s={scale}, q={})",
                            ref_vals[idx],
                            q_vals[idx]
                        );
                    }
                    let nrmse = (sum_sq_err / sum_sq_ref.max(1e-12)).sqrt();
                    assert!(
                        nrmse < 2e-2,
                        "{prefix} row {row}: nrmse = {nrmse:.4} >= 2e-2"
                    );
                }
            }
        } else {
            // Without CUDA SM >= 8.0 fused kernels, the MLP unit requires BF16 + untile
            // scratch exceeding `tight_remaining` and must stay untouched in native K-quant.
            for mlp_prefix in [
                "layers.0.mlp.gate_proj",
                "layers.0.mlp.up_proj",
                "layers.0.mlp.down_proj",
            ] {
                assert_eq!(
                    per_layer_quant.get(mlp_prefix),
                    initial_plq.get(mlp_prefix),
                    "{mlp_prefix} must stay native when tight budget denies fallback scratch"
                );
                assert!(
                    params.contains_key(&format!("{mlp_prefix}.biases")),
                    "{mlp_prefix} .biases must remain intact"
                );
            }
        }
    }

    #[test]
    fn clef_post_sym8_gdn_merges_split_qkv_and_z_to_enable_fused_norm() {
        let label = "clef_post_sym8_gdn_merges_split_qkv_and_z_to_enable_fused_norm";
        if unsafe { mlx_sys::mlx_gpu_architecture_gen() } < 17
            && !mlx_core::accelerator::cuda_sym8_available()
        {
            eprintln!("[{label}] SKIP: gpu gen < 17 and CUDA SM >= 8.0 unavailable");
            return;
        }
        let mut cfg = no_mtp_layer_cfg();
        cfg.hidden_size = 1024;
        // GDN layer 0: linear_conv_dim = 128, linear_value_dim = 64, hidden_size = 1024.
        let conv_dim = i64::from(cfg.linear_conv_dim());
        let value_dim = i64::from(cfg.linear_value_dim());
        assert_eq!(conv_dim, 128);
        assert_eq!(value_dim, 64);

        let build_fixture = || -> Option<(
            HashMap<String, MxArray>,
            HashMap<String, PerLayerQuant>,
            ClefTransforms,
        )> {
            let mut params = HashMap::new();
            let mut per_layer_quant = HashMap::new();
            let mut transforms = HashMap::new();
            let mut sign_cache = HashMap::new();
            let rot = clef_sym8_transform(1024, &mut sign_cache).unwrap().unwrap();

            for (prefix, n, k, seed, rotated) in [
                ("layers.0.linear_attn.in_proj_qkv", conv_dim, 1024i64, 201u32, true),
                ("layers.0.linear_attn.in_proj_z", value_dim, 1024, 202, true),
                ("layers.0.linear_attn.out_proj", 1024, value_dim, 203, false),
            ] {
                let dense = clef_dense_or_skip(label, n, k, seed)?;
                let (q, s) = mlx_core::convert::sym8_quantize_store(&dense, prefix).unwrap();
                params.insert(format!("{prefix}.weight"), q);
                params.insert(format!("{prefix}.scales"), s);
                per_layer_quant.insert(prefix.to_string(), clef_sym8_plq());
                if rotated {
                    transforms.insert(prefix.to_string(), rot.clone());
                }
            }
            let ba = clef_dense_or_skip(label, 8, 1024, 204)?;
            params.insert("layers.0.linear_attn.in_proj_ba.weight".to_string(), ba);
            eval_param_map(&params, label);
            Some((params, per_layer_quant, transforms))
        };

        let Some((mut params, per_layer_quant, transforms)) = build_fixture() else {
            return;
        };
        let mut inner = match Qwen35Inner::new(cfg.clone()) {
            Ok(inner) => inner,
            Err(error) => {
                let message = error.reason.to_string();
                if message.contains("Metal")
                    || message.contains("device")
                    || message.contains("LayerKVPool")
                {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {message}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {message}");
            }
        };

        let err = apply_weights_inner_with_residency(
            &mut inner,
            &mut params,
            &cfg,
            8,
            32,
            Some(PerLayerMode::Affine),
            &per_layer_quant,
            false,
            None,
            Some(ClefResidency::Sym8),
            Some(transforms),
            false,
        )
        .expect_err("partial checkpoint must hit completeness validation after layer 0 install");
        assert!(
            err.reason.contains("missing mandatory weights"),
            "unexpected error: {}",
            err.reason
        );

        let AttentionType::Linear(gdn) = &inner.layers[0].attn else {
            panic!("layer 0 must be a GDN layer");
        };
        let sym8 = mlx_core::models::quantized_linear::SYM8_MODE.to_string();
        if mlx_core::accelerator::cuda_sym8_available() {
            assert_eq!(gdn.in_proj_modes(), (Some(sym8), None, None));
            assert_eq!(
                gdn.split_in_proj_quantized_sides().0,
                None,
                "post-Sym8 merge must clear split_in_proj_qkv_z"
            );
            assert_eq!(
                gdn.get_in_proj_qkvz_weight().shape().unwrap().as_ref(),
                &[conv_dim + value_dim, 1024]
            );
            let fused_signs = gdn
                .can_fuse_norm_sym8_cuda()
                .expect("merged Sym8 in_proj_qkvz must enable fused norm+hadamard+quant on CUDA");
            assert_eq!(
                fused_signs
                    .expect("K=1024 rotation signs must be preserved through concat_rows")
                    .shape_at(0)
                    .unwrap(),
                1024
            );
            for dropped in [
                "layers.0.linear_attn.in_proj_qkv.weight",
                "layers.0.linear_attn.in_proj_qkv.scales",
                "layers.0.linear_attn.in_proj_z.weight",
                "layers.0.linear_attn.in_proj_z.scales",
            ] {
                assert!(
                    !params.contains_key(dropped),
                    "replaced split key '{dropped}' must be dropped from params"
                );
            }
        } else {
            assert_eq!(gdn.split_in_proj_quantized_sides().0, Some((true, true)));
            assert!(gdn.can_fuse_norm_sym8_cuda().is_none());
        }

        // Constrained discrete budget with 0 remaining bytes must skip the transient
        // concatenation peak and retain split in_proj_qkv + in_proj_z intact.
        let Some((mut constrained_params, constrained_plq, constrained_transforms)) =
            build_fixture()
        else {
            return;
        };
        let mut constrained_inner = Qwen35Inner::new(cfg.clone()).unwrap();
        let exhausted = CudaDeviceBudget::from_limits_for_test(8 << 30, Some(2 << 30), false);
        assert_eq!(exhausted.remaining_bytes(), 0);
        let err = apply_weights_inner_with_residency_with_cuda_ctx(
            &mut constrained_inner,
            &mut constrained_params,
            &cfg,
            8,
            32,
            Some(PerLayerMode::Affine),
            &constrained_plq,
            &SymmetricZeroPoints::default(),
            false,
            None,
            Some(ClefResidency::Sym8),
            Some(constrained_transforms),
            false,
            CudaLoadBudgetCtx {
                budget: Some(&exhausted),
                pre_merge_device_bytes: None,
                preserve_host_backed: false,
                clef_explicit_override: false,
            },
        )
        .expect_err("partial checkpoint must hit completeness validation");
        assert!(err.reason.contains("missing mandatory weights"));
        let AttentionType::Linear(constrained_gdn) = &constrained_inner.layers[0].attn else {
            panic!("layer 0 must be a GDN layer");
        };
        assert_eq!(
            constrained_gdn.split_in_proj_quantized_sides().0,
            Some((true, true)),
            "exhausted discrete budget must skip post-Sym8 concat_rows merge"
        );
        assert!(constrained_gdn.can_fuse_norm_sym8_cuda().is_none());
        assert!(constrained_params.contains_key("layers.0.linear_attn.in_proj_qkv.weight"));
        assert!(constrained_params.contains_key("layers.0.linear_attn.in_proj_z.weight"));
    }

    #[test]
    fn qwen35_image_kv_semantics_tracks_metal_bf16_vision_fast_path() {
        use mlx_core::engine::cache::{
            IMAGE_BLOCK_EXTRA_KEYS_FORMAT_V1, IMAGE_KV_PREPROCESSING_SEMANTICS_METAL_BF16_V1,
            IMAGE_KV_PREPROCESSING_SEMANTICS_V1, compute_image_cache_keys,
            map_expanded_image_token_positions,
        };
        use mlx_core::vision::qwen::encoder::{QwenVisionConfig, QwenVisionEncoder};

        let mut cfg = no_mtp_layer_cfg();
        cfg.num_layers = 1;
        cfg.vocab_size = 32;
        let mut inner = match Qwen35Inner::new(cfg) {
            Ok(inner) => inner,
            Err(error) => {
                let message = error.reason.to_string();
                if message.contains("Metal") || message.contains("device") {
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure: {message}");
            }
        };

        // No vision encoder attached -> FP32 baseline semantics.
        assert_eq!(
            inner.image_kv_semantics(),
            IMAGE_KV_PREPROCESSING_SEMANTICS_V1
        );

        let vcfg = QwenVisionConfig {
            hidden_size: 8,
            intermediate_size: 16,
            num_heads: 2,
            num_layers: 0,
            patch_size: 2,
            spatial_merge_size: 2,
            image_size: 4,
            out_hidden_size: 8,
        };
        let weight_shape = [
            vcfg.hidden_size as i64,
            vcfg.patch_size as i64,
            vcfg.patch_size as i64,
            3,
        ];

        // Vision encoder with BF16 patch_embed but fast path disabled (e.g. Clairic / default).
        let mut enc_disabled = QwenVisionEncoder::new(vcfg.clone()).unwrap();
        let bf16_w = MxArray::zeros(&weight_shape, Some(DType::BFloat16)).unwrap();
        enc_disabled.set_patch_embed(&bf16_w, None).unwrap();
        assert!(!enc_disabled.metal_bf16_fast_path_active());
        inner.set_vision_encoder(enc_disabled).unwrap();
        assert_eq!(
            inner.image_kv_semantics(),
            IMAGE_KV_PREPROCESSING_SEMANTICS_V1
        );

        // Fast path enabled on F32 patch_embed -> still inactive.
        let mut enc_f32 = QwenVisionEncoder::new(vcfg.clone()).unwrap();
        let f32_w = MxArray::zeros(&weight_shape, Some(DType::Float32)).unwrap();
        enc_f32.set_patch_embed(&f32_w, None).unwrap();
        enc_f32.set_metal_bf16_fast_path(true);
        assert!(!enc_f32.metal_bf16_fast_path_active());
        inner.set_vision_encoder(enc_f32).unwrap();
        assert_eq!(
            inner.image_kv_semantics(),
            IMAGE_KV_PREPROCESSING_SEMANTICS_V1
        );

        // Fast path enabled on BF16 patch_embed -> active iff Metal ops are available.
        let mut enc_bf16 = QwenVisionEncoder::new(vcfg).unwrap();
        enc_bf16.set_patch_embed(&bf16_w, None).unwrap();
        enc_bf16.set_metal_bf16_fast_path(true);
        let metal = mlx_core::accelerator::metal_ops_available();
        assert_eq!(enc_bf16.metal_bf16_fast_path_active(), metal);
        inner.set_vision_encoder(enc_bf16).unwrap();

        let expected_sem = if metal {
            IMAGE_KV_PREPROCESSING_SEMANTICS_METAL_BF16_V1
        } else {
            IMAGE_KV_PREPROCESSING_SEMANTICS_V1
        };
        assert_eq!(inner.image_kv_semantics(), expected_sem);

        let image_token_id = 248_056u32;
        let (_, digests) = compute_image_cache_keys(&[&[1, 2, 3, 4][..]]);
        let mut tokens: Vec<u32> = (10..42).collect();
        tokens[18] = image_token_id;
        let positions =
            map_expanded_image_token_positions(&tokens, image_token_id, &[1], &digests).unwrap();
        let keys = inner.build_image_paged_extra_keys(tokens.len(), 16, &positions);
        assert!(keys[0].is_empty(), "pre-image text block stays empty");
        assert_eq!(
            &keys[1][..2],
            &[IMAGE_BLOCK_EXTRA_KEYS_FORMAT_V1, expected_sem]
        );
    }
}
