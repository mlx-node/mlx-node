mod tests {
    use std::collections::HashMap;

    use mlx_core::models::quant_dispatch::select_quantization_block;
    use mlx_core::models::qwen3::Qwen3Config;
    use mlx_core::models::qwen3::config::MAX_NUM_LAYERS;
    use mlx_core::models::qwen3::persistence::{parse_config, validate_inference_weights};
    use serde_json::json;

    #[test]
    fn paged_config_keeps_qwen3_alias_and_signed_reads() {
        let config = parse_config(&json!({
            "paged_cache_memory_mb": -1,
            "pagedCacheMemoryMb": 64,
            "paged_block_size": "invalid",
            "pagedBlockSize": 32,
            "use_block_paged_cache": false,
            "useBlockPagedCache": true,
            "persist_paged_cache": null,
            "persistPagedCache": false
        }))
        .unwrap();
        assert_eq!(config.paged_cache_memory_mb, Some(u32::MAX));
        assert_eq!(config.paged_block_size, Some(32));
        assert_eq!(config.use_block_paged_cache, Some(false));
        assert_eq!(config.persist_paged_cache, Some(false));
        let absent = parse_config(&json!({})).unwrap();
        assert_eq!(absent.paged_cache_memory_mb, None);
        assert_eq!(absent.paged_block_size, None);
        assert_eq!(absent.use_block_paged_cache, None);
        assert_eq!(absent.persist_paged_cache, None);
    }

    #[test]
    fn parse_config_handles_array_eos_attention_bias_and_yarn() {
        let cfg = parse_config(&json!({
            "vocab_size": 151936,
            "hidden_size": 1024,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 3072,
            "eos_token_id": [151645, 151643],
            "bos_token_id": [151643],
            "qkv_bias": true,
            "rope_parameters": {
                "rope_theta": 500000.0,
                "rope_type": "yarn",
                "factor": 2.0,
                "original_max_position_embeddings": 32768
            }
        }))
        .unwrap();
        assert_eq!(cfg.eos_token_id, 151645);
        assert_eq!(cfg.bos_token_id, 151643);
        assert_eq!(cfg.attention_bias, Some(true));
        assert!((cfg.rope_theta - 500_000.0).abs() < 1e-3);
        let yarn = cfg
            .parsed_yarn_scaling_for_test()
            .unwrap()
            .expect("yarn scaling");
        assert_eq!(yarn.factor, 2.0);
        assert_eq!(yarn.original_max_position_embeddings, 32768);
    }

    /// Malformed or conflicting `quantization` / `quantization_config` alias
    /// pairs must still fail closed before any tensor I/O, while valid affine,
    /// K-quant, MXFP, and dense configs are accepted.
    #[test]
    fn quantization_block_validation_fails_closed_on_malformed_and_accepts_valid() {
        // Conflicting alias pair -> Err
        let conflict = json!({
            "model_type": "qwen3",
            "quantization": { "bits": 4, "group_size": 32, "mode": "q4k" },
            "quantization_config": { "bits": 8, "group_size": 64, "mode": "affine" },
        });
        assert!(select_quantization_block(&conflict).is_err());

        // Non-object quantization -> Err
        let non_object = json!({
            "model_type": "qwen3",
            "quantization": "q4k",
        });
        assert!(select_quantization_block(&non_object).is_err());

        // Valid matching K-quant, affine, MXFP, dense, and empty blocks -> Ok
        for valid in [
            json!({
                "model_type": "qwen3",
                "quantization": { "bits": 4, "group_size": 32, "mode": "q4k" },
                "quantization_config": { "bits": 4, "group_size": 32, "mode": "q4k" },
            }),
            json!({
                "model_type": "qwen3",
                "quantization": { "bits": 4, "group_size": 64, "mode": "affine" },
            }),
            json!({
                "model_type": "qwen3",
                "quantization": { "bits": 4, "group_size": 32, "mode": "mxfp4" },
            }),
            json!({ "model_type": "qwen3", "hidden_size": 1024 }),
            json!({ "model_type": "qwen3", "quantization": {} }),
        ] {
            assert!(
                select_quantization_block(&valid).is_ok(),
                "expected valid quantization config to pass: {valid}"
            );
        }
    }

    #[test]
    fn parse_config_and_validate_inference_weights_reject_unbounded_num_layers() {
        // parse_config must reject negative, non-integer, and huge layer counts
        // without silently truncating via `as i32`.
        for bad in [
            json!({ "num_hidden_layers": -1 }),
            json!({ "num_hidden_layers": MAX_NUM_LAYERS + 1 }),
            json!({ "num_hidden_layers": 1_000_000_000i64 }),
            json!({ "num_hidden_layers": u32::MAX }),
            json!({ "num_hidden_layers": (u64::from(u32::MAX)) + 3 }),
            json!({ "num_hidden_layers": "28" }),
        ] {
            let err = parse_config(&bad).expect_err("invalid num_hidden_layers must fail");
            assert!(
                err.reason.contains("num_hidden_layers"),
                "unexpected error for {bad}: {}",
                err.reason
            );
        }

        // validate_inference_weights must bound num_layers before iterating 0..num_layers
        // so a malformed config cannot OOM accumulating missing tensor names.
        let empty = HashMap::new();
        for bad_layers in [-1i32, 0, MAX_NUM_LAYERS + 1, 1_000_000_000, i32::MAX] {
            let cfg = Qwen3Config {
                vocab_size: 128,
                hidden_size: 256,
                num_layers: bad_layers,
                num_heads: 4,
                num_kv_heads: 2,
                intermediate_size: 256,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                max_position_embeddings: 4096,
                head_dim: 128,
                use_qk_norm: true,
                tie_word_embeddings: true,
                pad_token_id: 0,
                eos_token_id: 1,
                bos_token_id: 0,
                paged_cache_memory_mb: None,
                paged_block_size: None,
                use_block_paged_cache: None,
                persist_paged_cache: None,
                attention_bias: None,
                rope_scaling: None,
                rope_parameters: None,
            };
            let err = validate_inference_weights(&empty, &cfg)
                .expect_err("out-of-range num_layers must fail immediately");
            assert!(
                err.reason.contains("num_layers")
                    && err.reason.contains(&format!("1..={MAX_NUM_LAYERS}")),
                "unexpected error for num_layers={bad_layers}: {}",
                err.reason
            );
        }
    }
}

mod persist_cold_resolution_tests {
    use mlx_core::cold_tier::resolve_persist_cold;
    use mlx_core::models::qwen3::persistence::parse_bool_env_for_test as parse_bool_env;

    #[test]
    fn explicit_config_wins_over_env() {
        assert!(
            !resolve_persist_cold("qwen3", Some("1"), Some(false)),
            "explicit config disable must win over env=1"
        );
        assert!(
            resolve_persist_cold("qwen3", Some("0"), Some(true)),
            "explicit config enable must win over env=0"
        );
        assert!(resolve_persist_cold("qwen3", Some("off"), Some(true)));
        assert!(
            resolve_persist_cold("qwen3", Some("1"), None),
            "env fills the default when config is unset"
        );
        assert!(resolve_persist_cold("qwen3", Some("true"), None));
        assert!(!resolve_persist_cold("qwen3", Some("0"), None));
    }

    #[test]
    fn allowlist_gate_beats_every_persist_signal() {
        for family in ["harrier", "not-a-family"] {
            assert!(
                !resolve_persist_cold(family, Some("1"), Some(true)),
                "{family} is off the allowlist and must never persist a cold tier"
            );
        }
        assert!(resolve_persist_cold("qwen3", Some("0"), Some(true)));
        assert!(!resolve_persist_cold("qwen3_5", None, Some(true)));
        assert!(!resolve_persist_cold("qwen3_5_moe", Some("1"), None));
        assert!(resolve_persist_cold("gemma4", Some("1"), None));
        assert!(resolve_persist_cold("lfm2", Some("1"), None));
        assert!(resolve_persist_cold("lfm2_moe", Some("1"), None));
    }

    #[test]
    fn env_parsing_is_lenient_and_case_insensitive() {
        for on in ["1", "true", "TRUE", "on", "On", "yes", "  yes  "] {
            assert_eq!(parse_bool_env(on), Some(true), "{on:?} must parse as true");
        }
        for off in ["0", "false", "FALSE", "off", "Off", "no", "  no  "] {
            assert_eq!(
                parse_bool_env(off),
                Some(false),
                "{off:?} must parse as false"
            );
        }
    }

    #[test]
    fn invalid_or_unset_env_falls_through_to_config() {
        assert_eq!(parse_bool_env("maybe"), None);
        assert!(resolve_persist_cold("qwen3", Some("maybe"), Some(true)));
        assert!(!resolve_persist_cold("qwen3", Some("garbage"), Some(false)));
        assert!(!resolve_persist_cold("qwen3", Some("garbage"), None));
        assert!(resolve_persist_cold("qwen3", None, Some(true)));
        assert!(!resolve_persist_cold("qwen3", None, Some(false)));
    }

    #[test]
    fn default_is_off_at_library_level() {
        assert!(!resolve_persist_cold("qwen3", None, None));
    }
}
