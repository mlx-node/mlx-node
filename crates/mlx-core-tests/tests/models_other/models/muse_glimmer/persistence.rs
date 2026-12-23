mod tests {
    use mlx_core::array::MxArray;
    use mlx_core::models::muse_glimmer::persistence::test_hooks::{
        canonicalize_target_weights, draft_params, load_dflash_is_some, load_lm_head,
        load_target_weights, muse_projection_quant, primary_safetensor_is_mlx, quant_lookup_prefix,
        requires_row_exact_decode_projections, row_exact_decode_projections_from_env,
    };
    use mlx_core::models::quant_dispatch::{PerLayerMode, PerLayerQuant};
    use mlx_core::utils::safetensors::save_safetensors;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn save_one(path: &std::path::Path, key: &str, value: f32) {
        let mut tensors = HashMap::from([(
            key.to_string(),
            MxArray::from_float32(&[value], &[1]).expect("create test tensor"),
        )]);
        save_safetensors(path, &mut tensors, None).expect("save test safetensors");
    }

    #[test]
    fn target_and_dflash_quantization_namespaces_stay_distinct() {
        assert_eq!(
            quant_lookup_prefix("model.language_model.layers.0.self_attn.q_proj"),
            "language_model.layers.0.self_attn.q_proj"
        );
        assert_eq!(
            quant_lookup_prefix("layers.0.self_attn.q_proj"),
            "layers.0.self_attn.q_proj"
        );
        assert_eq!(
            quant_lookup_prefix("model.language_model.embed_tokens"),
            "language_model.embed_tokens"
        );
        assert_eq!(quant_lookup_prefix("lm_head"), "lm_head");

        let fallback = PerLayerQuant {
            bits: 6,
            group_size: 16,
            mode: PerLayerMode::Q6K,
            input_amax: None,
            layout: Default::default(),
        };
        let overrides = HashMap::from([(
            "layers.0.self_attn.q_proj".to_string(),
            PerLayerQuant {
                bits: 4,
                group_size: 32,
                mode: PerLayerMode::Q4K,
                input_amax: None,
                layout: Default::default(),
            },
        )]);
        assert_eq!(
            muse_projection_quant(
                "model.language_model.layers.0.self_attn.q_proj",
                &overrides,
                fallback
            )
            .mode,
            PerLayerMode::Q4K,
            "SafeTensors-converter overrides use the bare target namespace"
        );
    }

    #[test]
    fn converter_namespace_and_centered_hf_norms_reach_one_runtime_form() {
        let converter = HashMap::from([
            (
                "language_model.model.layers.0.input_layernorm.weight".to_string(),
                MxArray::from_float32(&[1.25], &[1]).expect("direct norm"),
            ),
            (
                "language_model.model.lm_head.weight".to_string(),
                MxArray::from_float32(&[2.0], &[1]).expect("lm head"),
            ),
        ]);
        let converter = canonicalize_target_weights(converter, true).expect("converter namespace");
        assert_eq!(
            converter["model.language_model.layers.0.input_layernorm.weight"]
                .item_at_float32(0)
                .expect("direct value"),
            1.25
        );
        assert!(converter.contains_key("lm_head.weight"));

        let mut raw_hf = HashMap::from([(
            "model.language_model.norm.weight".to_string(),
            MxArray::from_float32(&[0.5], &[1]).expect("final norm"),
        )]);
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            raw_hf.insert(
                format!("model.language_model.layers.0.{norm}.weight"),
                MxArray::from_float32(&[0.25], &[1]).expect("centered norm"),
            );
        }
        let raw_hf = canonicalize_target_weights(raw_hf, false).expect("raw HF namespace");
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            assert_eq!(
                raw_hf[&format!("model.language_model.layers.0.{norm}.weight")]
                    .item_at_float32(0)
                    .expect("shifted sandwich norm"),
                1.25
            );
        }
        assert_eq!(
            raw_hf["model.language_model.norm.weight"]
                .item_at_float32(0)
                .expect("unchanged final norm"),
            0.5
        );
    }

    #[test]
    fn mlx_metadata_marks_direct_norm_weights() {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "muse_glimmer_norm_metadata_{}_{}",
            std::process::id(),
            id
        ));
        std::fs::create_dir_all(&dir).expect("create model directory");
        let mut tensors = HashMap::from([(
            "weight".to_string(),
            MxArray::from_float32(&[1.0], &[1]).expect("weight"),
        )]);
        save_safetensors(
            dir.join("model.safetensors"),
            &mut tensors,
            Some(serde_json::json!({"format": "mlx"})),
        )
        .expect("save MLX checkpoint");
        assert!(primary_safetensor_is_mlx(&dir).expect("read metadata"));
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn text_runtime_excludes_unused_weights_before_residency() {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "muse_glimmer_text_weights_{}_{}",
            std::process::id(),
            id
        ));
        std::fs::create_dir_all(&dir).expect("create model directory");
        let mut primary = HashMap::from([
            (
                "language_model.model.embed_tokens.weight".to_string(),
                MxArray::from_float32(&[1.0], &[1]).expect("create text tensor"),
            ),
            (
                "vision_tower.layers.0.attn.q_proj.weight".to_string(),
                MxArray::from_float32(&[2.0], &[1]).expect("create vision tensor"),
            ),
            (
                "vision_adapter.fc1.weight".to_string(),
                MxArray::from_float32(&[3.0], &[1]).expect("create adapter tensor"),
            ),
            (
                "language_model.model.lm_head.weight".to_string(),
                MxArray::from_float32(&[4.0], &[1]).expect("create lm head weight"),
            ),
            (
                "language_model.model.lm_head.scales".to_string(),
                MxArray::from_float32(&[5.0], &[1]).expect("create lm head scales"),
            ),
            (
                "language_model.model.lm_head.biases".to_string(),
                MxArray::from_float32(&[6.0], &[1]).expect("create lm head biases"),
            ),
        ]);
        save_safetensors(
            dir.join("model.safetensors"),
            &mut primary,
            Some(serde_json::json!({"format": "mlx"})),
        )
        .expect("save mixed Muse safetensors");
        save_one(&dir.join("vision.safetensors"), "vision.weight", 2.0);

        let untied = load_target_weights(&dir, false, None).expect("load untied Muse weights");
        assert!(untied.contains_key("model.language_model.embed_tokens.weight"));
        assert!(untied.contains_key("lm_head.weight"));
        assert!(untied.contains_key("lm_head.scales"));
        assert!(untied.contains_key("lm_head.biases"));
        assert!(!untied.contains_key("vision_tower.layers.0.attn.q_proj.weight"));
        assert!(!untied.contains_key("vision_adapter.fc1.weight"));
        assert!(!untied.contains_key("vision.weight"));

        let tied = load_target_weights(&dir, true, None).expect("load tied Muse weights");
        assert!(tied.contains_key("model.language_model.embed_tokens.weight"));
        assert!(!tied.keys().any(|key| key.starts_with("lm_head.")));
        assert!(!tied.contains_key("vision_tower.layers.0.attn.q_proj.weight"));
        assert!(!tied.contains_key("vision_adapter.fc1.weight"));
        assert!(!tied.contains_key("vision.weight"));

        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn packed_checkpoints_enable_row_exact_concurrent_decode() {
        let mut overrides = HashMap::new();
        assert!(requires_row_exact_decode_projections(
            Some(PerLayerMode::Q4K),
            &overrides
        ));
        assert!(requires_row_exact_decode_projections(
            Some(PerLayerMode::Affine),
            &overrides
        ));
        assert!(!requires_row_exact_decode_projections(
            Some(PerLayerMode::Mxfp4),
            &overrides
        ));

        overrides.insert(
            "language_model.layers.0.self_attn.q_proj".to_string(),
            PerLayerQuant {
                bits: 5,
                group_size: 32,
                mode: PerLayerMode::Q5K,
                input_amax: None,
                layout: Default::default(),
            },
        );
        assert!(requires_row_exact_decode_projections(None, &overrides));
    }

    #[test]
    fn tied_embeddings_do_not_require_an_lm_head_tensor() {
        let params = HashMap::<String, MxArray>::new();
        let overrides = HashMap::new();
        let default = PerLayerQuant {
            bits: 4,
            group_size: 64,
            mode: PerLayerMode::Affine,
            input_amax: None,
            layout: Default::default(),
        };

        assert!(
            load_lm_head(&params, true, default, &overrides)
                .expect("tied embedding head")
                .is_none()
        );
        let error = match load_lm_head(&params, false, default, &overrides) {
            Ok(_) => panic!("untied checkpoint must still require lm_head.weight"),
            Err(error) => error,
        };
        assert!(error.reason.contains("lm_head.weight"), "{error}");
    }

    async fn resolve_muse_gguf(
        gguf: &std::path::Path,
        cache: &std::path::Path,
    ) -> mlx_core::engine::checkpoint_source::CheckpointSource {
        use mlx_core::engine::checkpoint_source::CheckpointSource;
        let source = CheckpointSource::resolve_in(
            gguf,
            mlx_core::utils::gguf::NativeGgufFamily::MuseGlimmer,
            Some(cache),
        )
        .await
        .unwrap();
        let CheckpointSource::Gguf(ckpt) = &source else {
            panic!("the Muse GGUF resolved to a plain directory");
        };
        ckpt.check_asset_config().unwrap();
        let weight_files: Vec<_> = std::fs::read_dir(&ckpt.asset_dir)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with(".safetensors"))
            .collect();
        assert!(
            weight_files.is_empty(),
            "the asset directory holds weight files: {weight_files:?}"
        );
        source
    }

    fn gguf_checkpoint(
        source: &mlx_core::engine::checkpoint_source::CheckpointSource,
    ) -> &mlx_core::engine::checkpoint_source::GgufCheckpoint {
        match source {
            mlx_core::engine::checkpoint_source::CheckpointSource::Gguf(ckpt) => ckpt,
            mlx_core::engine::checkpoint_source::CheckpointSource::Dir(_) => unreachable!(),
        }
    }

    #[tokio::test]
    async fn muse_norms_direct_for_gguf() {
        if !mlx_core::test_support::in_own_process(
            "models::muse_glimmer::persistence::tests::muse_norms_direct_for_gguf",
        ) {
            return;
        }
        use mlx_core::models::muse_glimmer::config::MuseGlimmerConfig;
        use mlx_core::utils::gguf_import::GgufPreload;
        use mlx_core::utils::gguf_import::gate::manifest;
        use mlx_core::utils::gguf_test_fixtures::{convert_import_fixture, write_import_fixture};

        let work = std::env::temp_dir().join(format!("mlx-muse-norms-{}", uuid::Uuid::new_v4()));
        let fx = write_import_fixture("muse-draft", &work.join("src"));
        let converted = convert_import_fixture(&fx, &work.join("converted")).await;
        let tie = MuseGlimmerConfig::from_path(&converted)
            .unwrap()
            .text_config
            .tie_word_embeddings;
        let want = manifest(&load_target_weights(&converted, tie, None).unwrap());
        assert!(
            want.keys()
                .any(|key| key.starts_with("model.language_model.layers.")
                    && key.ends_with("layernorm.weight")),
            "the fixture carries no sandwich norm: {:?}",
            want.keys()
        );

        let source = resolve_muse_gguf(&fx.main, &work.join("cache")).await;
        let ckpt = gguf_checkpoint(&source);
        let mut preload = GgufPreload::load(&ckpt.preload_input(true)).unwrap();
        let got = manifest(&load_target_weights(&ckpt.asset_dir, tie, Some(&mut preload)).unwrap());
        assert!(
            !preload.companion.is_empty(),
            "the target load consumed the draft companion"
        );
        assert_eq!(
            got.keys().collect::<Vec<_>>(),
            want.keys().collect::<Vec<_>>(),
            "tensor names"
        );
        for (name, entry) in &want {
            assert_eq!(
                got.get(name),
                Some(entry),
                "tensor {name} differs from the converted checkpoint"
            );
        }
        source.release_lease();
        std::fs::remove_dir_all(&work).ok();
    }

    #[tokio::test]
    async fn dflash_draft_releases_tiled_sources_per_layer_only_under_the_guard() {
        use mlx_core::array::memory::{FreeReleasedSources, TEST_CLEAR_CACHE_CALLS};
        use mlx_core::models::muse_glimmer::config::MuseGlimmerConfig;
        use mlx_core::models::quant_dispatch::{
            kquant_tiled_enabled, load_quant_settings_from_disk,
        };
        use mlx_core::utils::gguf_import::GgufPreload;
        use mlx_core::utils::gguf_test_fixtures::write_import_fixture;

        if !kquant_tiled_enabled() {
            return;
        }
        let work =
            std::env::temp_dir().join(format!("mlx-muse-draft-free-{}", uuid::Uuid::new_v4()));
        let fx = write_import_fixture("muse-draft", &work.join("src"));
        let source = resolve_muse_gguf(&fx.main, &work.join("cache")).await;
        let ckpt = gguf_checkpoint(&source);
        let config = MuseGlimmerConfig::from_path(&ckpt.asset_dir).unwrap();
        let (bits, group_size, mode, overrides) =
            load_quant_settings_from_disk(&ckpt.asset_dir, 4, 64).unwrap();
        let default = PerLayerQuant {
            bits,
            group_size,
            mode: mode.unwrap(),
            input_amax: None,
            layout: Default::default(),
        };
        let clears = |guard: bool| {
            let mut preload = GgufPreload::load(&ckpt.preload_input(true)).unwrap();
            let tie = config.text_config.tie_word_embeddings;
            load_target_weights(&ckpt.asset_dir, tie, Some(&mut preload)).unwrap();
            let draft = draft_params(
                &ckpt.asset_dir,
                Some(std::mem::take(&mut preload.companion)),
            )
            .unwrap();
            let _free = guard.then(|| FreeReleasedSources::enable(true));
            let start = TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
            let built = load_dflash_is_some(&config, draft, default, &overrides).unwrap();
            assert!(built, "draft not built");
            TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get) - start
        };
        let (dir, preload) = (clears(false), clears(true));
        source.release_lease();
        std::fs::remove_dir_all(&work).ok();
        assert_eq!(dir, 0, "lazy-map draft build cleared the cache");
        assert_eq!(
            preload, 2,
            "preload draft build must clear after fc and after its one layer"
        );
    }

    #[tokio::test]
    async fn muse_draft_from_preload() {
        if !mlx_core::test_support::in_own_process(
            "models::muse_glimmer::persistence::tests::muse_draft_from_preload",
        ) {
            return;
        }
        use mlx_core::models::muse_glimmer::config::MuseGlimmerConfig;
        use mlx_core::utils::gguf_import::GgufPreload;
        use mlx_core::utils::gguf_import::gate::manifest;
        use mlx_core::utils::gguf_test_fixtures::{convert_import_fixture, write_import_fixture};

        let work = std::env::temp_dir().join(format!("mlx-muse-draft-{}", uuid::Uuid::new_v4()));
        let fx = write_import_fixture("muse-draft", &work.join("src"));
        let converted = convert_import_fixture(&fx, &work.join("converted")).await;
        let want = manifest(
            &draft_params(&converted, None)
                .unwrap()
                .expect("the converted entry has no draft.safetensors"),
        );
        assert!(!want.is_empty());

        let source = resolve_muse_gguf(&fx.main, &work.join("cache")).await;
        let ckpt = gguf_checkpoint(&source);
        assert!(ckpt.companion.is_some(), "the DFlash sibling was not found");
        let tie = MuseGlimmerConfig::from_path(&ckpt.asset_dir)
            .unwrap()
            .text_config
            .tie_word_embeddings;
        let mut preload = GgufPreload::load(&ckpt.preload_input(true)).unwrap();
        load_target_weights(&ckpt.asset_dir, tie, Some(&mut preload)).unwrap();
        let draft = draft_params(
            &ckpt.asset_dir,
            Some(std::mem::take(&mut preload.companion)),
        )
        .unwrap();
        assert!(
            draft.is_some(),
            "the DFlash draft was not taken from the preload companion"
        );
        let got = manifest(&draft.unwrap());
        assert_eq!(
            got.keys().collect::<Vec<_>>(),
            want.keys().collect::<Vec<_>>(),
            "draft tensor names"
        );
        for (name, entry) in &want {
            assert_eq!(got.get(name), Some(entry), "draft tensor {name} differs");
        }
        source.release_lease();

        let lone = write_import_fixture("muse-draft", &work.join("lone"));
        std::fs::remove_file(lone.companion.as_ref().unwrap()).unwrap();
        let source = resolve_muse_gguf(&lone.main, &work.join("cache")).await;
        let ckpt = gguf_checkpoint(&source);
        assert!(ckpt.companion.is_none());
        let mut preload = GgufPreload::load(&ckpt.preload_input(true)).unwrap();
        load_target_weights(&ckpt.asset_dir, tie, Some(&mut preload)).unwrap();
        assert!(
            draft_params(
                &ckpt.asset_dir,
                Some(std::mem::take(&mut preload.companion))
            )
            .unwrap()
            .is_none(),
            "a GGUF without a DFlash companion produced a draft"
        );
        source.release_lease();
        std::fs::remove_dir_all(&work).ok();
    }

    #[test]
    fn row_exact_decode_projections_defaults_off_and_honors_env_toggle() {
        assert!(!row_exact_decode_projections_from_env(None));
        assert!(!row_exact_decode_projections_from_env(Some("")));
        assert!(!row_exact_decode_projections_from_env(Some("0")));
        assert!(!row_exact_decode_projections_from_env(Some("false")));
        assert!(row_exact_decode_projections_from_env(Some("1")));
        assert!(row_exact_decode_projections_from_env(Some("true")));
        assert!(row_exact_decode_projections_from_env(Some("ON")));
        assert!(row_exact_decode_projections_from_env(Some("yes")));
    }

    #[test]
    fn muse_1_5_qat_config_detectors_match_fractional_q4_and_modelopt_nvfp4() {
        use mlx_core::models::quant_dispatch::{is_fractional_q4_config, is_modelopt_nvfp4_config};

        let fq4 = serde_json::json!({
            "model_type": "muse_glimmer",
            "quantization_config": { "quant_method": "fractional_q4" }
        });
        assert!(is_fractional_q4_config(&fq4));
        assert!(!is_modelopt_nvfp4_config(&fq4));

        let nvfp4 = serde_json::json!({
            "model_type": "muse_glimmer",
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION"
            }
        });
        assert!(is_modelopt_nvfp4_config(&nvfp4));
        assert!(!is_fractional_q4_config(&nvfp4));

        let bf16 = serde_json::json!({ "model_type": "muse_glimmer" });
        assert!(!is_fractional_q4_config(&bf16));
        assert!(!is_modelopt_nvfp4_config(&bf16));
    }

    #[test]
    fn expand_symmetric_affine_biases_distinguishes_scoped_target_q4k_from_bare_draft_affine() {
        use mlx_core::engine::persistence::expand_symmetric_affine_biases;

        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "muse_glimmer_sym_bias_scope_{}_{}",
            std::process::id(),
            id
        ));
        std::fs::create_dir_all(&dir).expect("create model directory");

        // Companion GGUF config layout: Q4_K Muse-Glimmer target overrides are scoped
        // one wrapper deeper (`language_model.model.language_model.layers.4.*`) while the
        // Q8_0 DFlash2 draft overrides live at `language_model.model.layers.4.*` with
        // `symmetric_zero_point: 128`.
        let config = serde_json::json!({
            "model_type": "muse_glimmer",
            "quantization": {
                "bits": 4,
                "group_size": 32,
                "mode": "q4k",
                "language_model.model.language_model.layers.4.self_attn.q_proj": {
                    "bits": 4,
                    "group_size": 32,
                    "mode": "q4k"
                },
                "language_model.model.layers.4.self_attn.q_proj": {
                    "bits": 8,
                    "group_size": 32,
                    "mode": "affine",
                    "symmetric_zero_point": 128
                }
            }
        });
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&config).expect("serialize config"),
        )
        .expect("write config.json");

        let mut params = HashMap::from([
            // Scoped Q4_K target projection (already stores `.biases`).
            (
                "language_model.model.language_model.layers.4.self_attn.q_proj.scales".to_string(),
                MxArray::from_float32(&[0.5, 1.0], &[2]).expect("target scales"),
            ),
            (
                "language_model.model.language_model.layers.4.self_attn.q_proj.biases".to_string(),
                MxArray::from_float32(&[-3.5, -7.25], &[2]).expect("target biases"),
            ),
            // Runtime-canonicalized target projection (`model.language_model.layers.4.*`)
            // also maps to the same scoped override and must not be shadowed by the bare draft.
            (
                "model.language_model.layers.4.self_attn.q_proj.scales".to_string(),
                MxArray::from_float32(&[0.25, 0.75], &[2]).expect("canon target scales"),
            ),
            (
                "model.language_model.layers.4.self_attn.q_proj.biases".to_string(),
                MxArray::from_float32(&[-1.5, -2.5], &[2]).expect("canon target biases"),
            ),
            // Bare Q8_0 DFlash2 draft projection (no stored `.biases`; must synthesize `-128 * scales`).
            (
                "layers.4.self_attn.q_proj.scales".to_string(),
                MxArray::from_float32(&[0.5, 2.0], &[2]).expect("draft scales"),
            ),
        ]);

        let expanded = expand_symmetric_affine_biases(&dir, &mut params).expect(
            "scoped Q4_K target with stored .biases must coexist with bare symmetric draft",
        );
        std::fs::remove_dir_all(&dir).ok();

        assert_eq!(
            expanded, 1,
            "only the bare draft projection should synthesize symmetric affine .biases"
        );
        let target_biases =
            params["language_model.model.language_model.layers.4.self_attn.q_proj.biases"]
                .to_float32()
                .expect("read target biases");
        assert_eq!(target_biases.as_ref(), &[-3.5, -7.25]);
        let canon_target_biases = params["model.language_model.layers.4.self_attn.q_proj.biases"]
            .to_float32()
            .expect("read canonical target biases");
        assert_eq!(canon_target_biases.as_ref(), &[-1.5, -2.5]);

        let draft_biases = params
            .get("layers.4.self_attn.q_proj.biases")
            .expect("draft .biases must be synthesized")
            .to_float32()
            .expect("read draft biases");
        assert_eq!(draft_biases.as_ref(), &[-64.0, -256.0]);
    }

    #[tokio::test]
    async fn soft_auto_draft_falls_back_to_target_only_on_malformed_or_ambiguous_gguf_companion() {
        use mlx_core::engine::checkpoint_source::CheckpointSource;
        use mlx_core::models::muse_glimmer::MuseGlimmerLoadOptions;
        use mlx_core::models::muse_glimmer::persistence::test_hooks::resolve_muse_checkpoint_source_in;
        use mlx_core::utils::gguf_test_fixtures::write_import_fixture;

        let work = std::env::temp_dir().join(format!(
            "mlx-muse-soft-companion-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let src = work.join("src");
        let cache = work.join("cache");
        let fx = write_import_fixture("muse-draft", &src);
        let companion_path = fx.companion.as_ref().expect("fixture companion").clone();
        let valid_companion_bytes = std::fs::read(&companion_path).unwrap();

        // 1. Corrupt sibling `dflash-*.gguf` with soft auto-draft enabled (including an
        //    `auto_draft_model_path` fallback candidate): resolution MUST fall back to a
        //    target-only GGUF checkpoint instead of aborting startup.
        std::fs::write(&companion_path, b"corrupt non-gguf sibling bytes").unwrap();
        let soft_opts = MuseGlimmerLoadOptions {
            auto_draft_model_path: Some(work.join("fallback-dflash2").display().to_string()),
            ..Default::default()
        };
        for target_input in [src.as_path(), fx.main.as_path()] {
            let source = resolve_muse_checkpoint_source_in(target_input, Some(&cache), &soft_opts)
                .await
                .expect("soft auto-draft must fall back to target-only on corrupt sibling");
            match &source {
                CheckpointSource::Gguf(ckpt) => {
                    assert!(
                        ckpt.companion.is_none(),
                        "corrupt sibling must not attach companion for {}",
                        target_input.display()
                    );
                    assert!(ckpt.plans.1.is_none());
                }
                CheckpointSource::Dir(_) => panic!("expected GGUF checkpoint source"),
            }
            source.release_lease();
        }

        // 2. Ambiguous `dflash-*.gguf` siblings (without the exact/shared canonical
        //    filename) with soft auto-draft enabled: also falls back cleanly to
        //    target-only resolution.
        std::fs::remove_file(&companion_path).unwrap();
        let ambig_a = src.join("dflash-ambiguous-a.gguf");
        let ambig_b = src.join("dflash-ambiguous-b.gguf");
        std::fs::write(&ambig_a, &valid_companion_bytes).unwrap();
        std::fs::write(&ambig_b, &valid_companion_bytes).unwrap();
        let ambig_source = resolve_muse_checkpoint_source_in(
            &fx.main,
            Some(&cache),
            &MuseGlimmerLoadOptions::default(),
        )
        .await
        .expect("soft auto-draft must fall back to target-only on ambiguous siblings");
        match &ambig_source {
            CheckpointSource::Gguf(ckpt) => {
                assert!(ckpt.companion.is_none());
                assert!(ckpt.plans.1.is_none());
            }
            CheckpointSource::Dir(_) => panic!("expected GGUF checkpoint source"),
        }
        ambig_source.release_lease();
        std::fs::remove_file(&ambig_a).unwrap();
        std::fs::remove_file(&ambig_b).unwrap();

        // 3. Valid single companion with soft auto-draft enabled still attaches companion.
        std::fs::write(&companion_path, &valid_companion_bytes).unwrap();
        let good_source = resolve_muse_checkpoint_source_in(
            &fx.main,
            Some(&cache),
            &MuseGlimmerLoadOptions::default(),
        )
        .await
        .expect("valid companion must still resolve with soft auto-draft");
        match &good_source {
            CheckpointSource::Gguf(ckpt) => {
                assert!(ckpt.companion.is_some());
                assert!(ckpt.plans.1.is_some());
            }
            CheckpointSource::Dir(_) => panic!("expected GGUF checkpoint source"),
        }
        good_source.release_lease();

        // 4. Corrupt main GGUF itself MUST still fail (target-only retry also fails).
        let bad_main = work.join("bad-main.gguf");
        std::fs::write(&bad_main, b"not a valid main gguf").unwrap();
        assert!(
            resolve_muse_checkpoint_source_in(
                &bad_main,
                Some(&cache),
                &MuseGlimmerLoadOptions::default(),
            )
            .await
            .is_err(),
            "corrupt main GGUF must still fail resolution"
        );

        std::fs::remove_dir_all(&work).ok();
    }
}
