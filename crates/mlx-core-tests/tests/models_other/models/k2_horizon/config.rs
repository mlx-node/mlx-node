use mlx_core::models::k2_horizon::config::{K2HorizonConfig, K2RopeParameters};

mod tests {
    use super::*;

    /// Mirror of the shipped `k2-horizon-7b-fp8` config.json (geometry +
    /// grouped-norm fields; quant block omitted — it is ignored by serde).
    #[test]
    fn test_deserialize_shipped_config() {
        let json = r#"{
            "model_type": "k2_horizon",
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "num_hidden_layers": 36,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 250624,
            "max_position_embeddings": 524288,
            "layernorm_num_groups": 4,
            "rms_norm_eps": 1e-6,
            "rope_head_dim": 128,
            "rope_parameters": {"rope_theta": 10000000.0, "rope_type": "default"},
            "query_key_norm": false,
            "tie_word_embeddings": false,
            "eos_token_id": 1,
            "bos_token_id": 0
        }"#;
        let cfg: K2HorizonConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.hidden_size, 4096);
        assert_eq!(cfg.num_hidden_layers, 36);
        assert_eq!(cfg.num_attention_heads, 32);
        assert_eq!(cfg.num_key_value_heads, 8);
        assert_eq!(cfg.head_dim(), 128);
        assert_eq!(cfg.layernorm_num_groups, 4);
        assert!((cfg.norm_eps - 1e-6).abs() < 1e-12);
        assert!((cfg.rope_theta() - 10_000_000.0).abs() < 1e-3);
        assert!(!cfg.tie_word_embeddings);
        cfg.validate().unwrap();
    }

    #[test]
    fn test_rope_theta_resolution_order() {
        // Nested wins over flat; flat wins over the 1e7 default.
        let mut cfg: K2HorizonConfig = serde_json::from_str(
            r#"{"vocab_size": 8, "hidden_size": 8, "num_hidden_layers": 1,
                "num_attention_heads": 1, "num_key_value_heads": 1,
                "intermediate_size": 8, "max_position_embeddings": 8,
                "rope_theta": 500000.0}"#,
        )
        .unwrap();
        assert!((cfg.rope_theta() - 500_000.0).abs() < 1e-3);
        cfg.rope_parameters = Some(K2RopeParameters {
            rope_theta: 10_000_000.0,
            rope_type: None,
        });
        assert!((cfg.rope_theta() - 10_000_000.0).abs() < 1e-3);
    }

    #[test]
    fn test_validate_rejects_indivisible_groups() {
        let cfg: K2HorizonConfig = serde_json::from_str(
            r#"{"vocab_size": 8, "hidden_size": 10, "num_hidden_layers": 1,
                "num_attention_heads": 1, "num_key_value_heads": 1,
                "intermediate_size": 8, "max_position_embeddings": 8,
                "layernorm_num_groups": 4}"#,
        )
        .unwrap();
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn test_validate_rejects_non_positive_head_dim() {
        let mut cfg: K2HorizonConfig = serde_json::from_str(
            r#"{"vocab_size": 8, "hidden_size": 8, "num_hidden_layers": 1,
                "num_attention_heads": 1, "num_key_value_heads": 1,
                "intermediate_size": 8, "max_position_embeddings": 8}"#,
        )
        .unwrap();
        for enabled in [None, Some(true), Some(false)] {
            cfg.use_block_paged_cache = enabled;
            for head_dim in [0, -1, i32::MIN] {
                cfg.head_dim = Some(head_dim);
                assert_eq!(
                    cfg.validate().unwrap_err().reason,
                    format!("k2_horizon config: head_dim ({head_dim}) must be positive")
                );
            }
        }
    }

    #[test]
    fn test_validate_rejects_zero_inferred_head_dim() {
        let mut cfg: K2HorizonConfig = serde_json::from_str(
            r#"{"vocab_size": 8, "hidden_size": 8, "num_hidden_layers": 1,
                "num_attention_heads": 16, "num_key_value_heads": 1,
                "intermediate_size": 8, "max_position_embeddings": 8}"#,
        )
        .unwrap();
        assert_eq!(cfg.head_dim(), 0);
        for enabled in [None, Some(true), Some(false)] {
            cfg.use_block_paged_cache = enabled;
            assert_eq!(
                cfg.validate().unwrap_err().reason,
                "k2_horizon config: head_dim (0) must be positive"
            );
        }
    }

    #[test]
    fn test_validate_preserves_head_dim_resolution_and_geometry_guard() {
        let mut cfg: K2HorizonConfig = serde_json::from_str(
            r#"{"vocab_size": 8, "hidden_size": 8, "num_hidden_layers": 1,
                "num_attention_heads": 1, "num_key_value_heads": 1,
                "intermediate_size": 8, "max_position_embeddings": 8}"#,
        )
        .unwrap();
        for enabled in [None, Some(true), Some(false)] {
            cfg.use_block_paged_cache = enabled;
            cfg.num_attention_heads = 1;
            cfg.head_dim = None;
            assert_eq!(cfg.head_dim(), 8);
            cfg.validate().unwrap();
            cfg.num_attention_heads = 16;
            cfg.head_dim = Some(128);
            assert_eq!(cfg.head_dim(), 128);
            cfg.validate().unwrap();
            for head_dim in [None, Some(128)] {
                cfg.head_dim = head_dim;
                for heads in [0, -1] {
                    cfg.num_attention_heads = heads;
                    assert!(
                        cfg.validate()
                            .unwrap_err()
                            .reason
                            .contains("non-positive geometry")
                    );
                }
            }
        }
    }

    #[test]
    fn test_validate_paged_block_size_before_pool_sizing() {
        let mut cfg: K2HorizonConfig = serde_json::from_str(
            r#"{"vocab_size": 8, "hidden_size": 8, "num_hidden_layers": 1,
                "num_attention_heads": 1, "num_key_value_heads": 1,
                "intermediate_size": 8, "max_position_embeddings": 8}"#,
        )
        .unwrap();
        for enabled in [None, Some(true), Some(false)] {
            cfg.use_block_paged_cache = enabled;
            for size in [None, Some(8), Some(16), Some(32)] {
                cfg.paged_block_size = size;
                cfg.validate().unwrap();
            }
            for size in [0, 1, 7, 64] {
                cfg.paged_block_size = Some(size);
                if enabled == Some(false) {
                    cfg.validate().unwrap();
                } else {
                    assert!(
                        cfg.validate()
                            .unwrap_err()
                            .reason
                            .contains("paged_block_size")
                    );
                }
            }
        }
    }

    #[test]
    fn test_resolve_use_block_paged_default() {
        assert_eq!(
            K2HorizonConfig::resolve_use_block_paged_default(None),
            Some(true)
        );
        assert_eq!(
            K2HorizonConfig::resolve_use_block_paged_default(Some(false)),
            Some(false)
        );
    }
}
