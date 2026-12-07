use mlx_core::models::qwen3_moe::config::{MAX_NUM_LAYERS, Qwen3MoeConfig};

mod tests {
    use super::*;

    #[test]
    fn deserialize_qwen3_30b_a3b_config() {
        let json = r#"{
            "model_type": "qwen3_moe",
            "vocab_size": 151936,
            "hidden_size": 2048,
            "num_hidden_layers": 48,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "intermediate_size": 6144,
            "moe_intermediate_size": 768,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [],
            "norm_topk_prob": true,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000000.0,
            "rope_scaling": null,
            "max_position_embeddings": 262144,
            "tie_word_embeddings": false,
            "attention_bias": false,
            "eos_token_id": [151645, 151643],
            "bos_token_id": 151643
        }"#;
        let cfg = Qwen3MoeConfig::from_json_str(json).unwrap();
        assert_eq!(cfg.head_dim(), 128);
        assert_eq!(cfg.num_experts, 128);
        assert_eq!(cfg.num_experts_per_tok, 8);
        assert!(cfg.norm_topk_prob);
        assert_eq!(cfg.eos_token_id, Some(151645));
        assert_eq!(cfg.bos_token_id, Some(151643));
        assert!((cfg.effective_rope_theta() - 10_000_000.0).abs() < 1e-3);
        assert!(cfg.is_moe_layer(0));
        assert!(cfg.is_moe_layer(47));
        assert!(!cfg.has_dense_layers());
        assert!(cfg.parsed_yarn_scaling().unwrap().is_none());
    }

    #[test]
    fn nested_rope_parameters_and_aliases() {
        let json = r#"{
            "vocab_size": 1024,
            "hidden_size": 256,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "intermediate_size": 512,
            "moe_intermediate_size": 256,
            "num_local_experts": 8,
            "num_experts_per_tok": 2,
            "decoder_sparse_step": 2,
            "mlp_only_layers": [1],
            "qkv_bias": true,
            "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
            "max_position_embeddings": 4096
        }"#;
        let cfg = Qwen3MoeConfig::from_json_str(json).unwrap();
        assert_eq!(cfg.num_experts, 8);
        assert!(cfg.attention_bias);
        assert!((cfg.rope_theta - 500_000.0).abs() < 1e-3);
        // decoder_sparse_step=2 -> odd indices (1, 3) are sparse, minus mlp_only_layers=[1] -> only 3
        assert!(!cfg.is_moe_layer(0));
        assert!(!cfg.is_moe_layer(1));
        assert!(!cfg.is_moe_layer(2));
        assert!(cfg.is_moe_layer(3));
        assert!(cfg.has_dense_layers());
        assert!(cfg.has_moe_layers());
    }

    #[test]
    fn pure_moe_allows_omitted_dense_intermediate_size() {
        let json = r#"{
            "vocab_size": 1024,
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "moe_intermediate_size": 256,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "max_position_embeddings": 4096
        }"#;
        let cfg = Qwen3MoeConfig::from_json_str(json).unwrap();
        assert_eq!(cfg.intermediate_size, 0);
        assert!(!cfg.has_dense_layers());
        assert!(cfg.has_moe_layers());
    }

    #[test]
    fn yarn_rope_scaling_parses_and_rejects_unknown_types() {
        let yarn_json = r#"{
            "vocab_size": 1024,
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "moe_intermediate_size": 256,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "max_position_embeddings": 131072,
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 32768
            }
        }"#;
        let cfg = Qwen3MoeConfig::from_json_str(yarn_json).unwrap();
        let yarn = cfg.parsed_yarn_scaling().unwrap().expect("yarn scaling");
        assert_eq!(yarn.factor, 4.0);
        assert_eq!(yarn.original_max_position_embeddings, 32768);

        let bad_json = yarn_json.replace("\"yarn\"", "\"linear\"");
        assert!(Qwen3MoeConfig::from_json_str(&bad_json).is_err());
    }

    #[test]
    fn rejects_unbounded_num_hidden_layers() {
        for bad_layers in [0i32, -1, MAX_NUM_LAYERS + 1, 1_000_000_000, i32::MAX] {
            let json = format!(
                r#"{{
                    "vocab_size": 1024,
                    "hidden_size": 256,
                    "num_hidden_layers": {bad_layers},
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 128,
                    "moe_intermediate_size": 256,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "max_position_embeddings": 4096
                }}"#
            );
            assert!(
                Qwen3MoeConfig::from_json_str(&json).is_err(),
                "num_hidden_layers={bad_layers} must be rejected"
            );
        }
    }
}
