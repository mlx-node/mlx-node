use mlx_core::models::lfm2::config::Lfm2Config;

mod tests {
    use super::*;

    fn test_config() -> Lfm2Config {
        Lfm2Config {
            vocab_size: 65536,
            hidden_size: 2048,
            num_hidden_layers: 16,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            max_position_embeddings: 128000,
            norm_eps: 1e-5,
            conv_bias: false,
            conv_l_cache: 3,
            block_dim: 2048,
            block_ff_dim: 12288,
            block_multiple_of: 256,
            block_ffn_dim_multiplier: 1.0,
            block_auto_adjust_ff_dim: true,
            rope_theta: 1_000_000.0,
            layer_types: vec![
                "conv".into(),
                "conv".into(),
                "full_attention".into(),
                "conv".into(),
                "conv".into(),
                "full_attention".into(),
                "conv".into(),
                "conv".into(),
                "full_attention".into(),
                "conv".into(),
                "full_attention".into(),
                "conv".into(),
                "full_attention".into(),
                "conv".into(),
                "full_attention".into(),
                "conv".into(),
            ],
            tie_embedding: true,
            eos_token_id: 7,
            bos_token_id: 1,
            pad_token_id: 0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            use_block_paged_cache: None,
            persist_paged_cache: None,
            intermediate_size: None,
            moe_intermediate_size: None,
            num_experts: None,
            num_experts_per_tok: None,
            num_dense_layers: None,
            norm_topk_prob: Some(true),
            use_expert_bias: Some(true),
            routed_scaling_factor: None,
        }
    }

    #[test]
    fn test_is_attention_layer() {
        let cfg = test_config();
        assert!(!cfg.is_attention_layer(0)); // conv
        assert!(!cfg.is_attention_layer(1)); // conv
        assert!(cfg.is_attention_layer(2)); // full_attention
        assert!(!cfg.is_attention_layer(3)); // conv
        assert!(cfg.is_attention_layer(5)); // full_attention
    }

    #[test]
    fn test_computed_ff_dim() {
        let cfg = test_config();
        // int(2 * 12288 / 3) = 8192
        // 8192 * 1.0 = 8192
        // 256 * ((8192 + 255) / 256) = 256 * 33 = 8448? No:
        // (8192 + 256 - 1) / 256 = 8447 / 256 = 32 (integer division)
        // 256 * 32 = 8192
        assert_eq!(cfg.computed_ff_dim(), 8192);
    }

    #[test]
    fn test_head_dim() {
        let cfg = test_config();
        assert_eq!(cfg.head_dim(), 64); // 2048 / 32
    }

    #[test]
    fn test_full_attn_idxs() {
        let cfg = test_config();
        assert_eq!(cfg.full_attn_idxs(), vec![2, 5, 8, 10, 12, 14]);
    }

    #[test]
    fn test_deserialize_config() {
        let json = r#"{
            "vocab_size": 65536,
            "hidden_size": 2048,
            "num_hidden_layers": 16,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "max_position_embeddings": 128000,
            "norm_eps": 1e-5,
            "conv_bias": false,
            "conv_L_cache": 3,
            "block_dim": 2048,
            "block_ff_dim": 12288,
            "block_multiple_of": 256,
            "block_ffn_dim_multiplier": 1.0,
            "block_auto_adjust_ff_dim": true,
            "rope_theta": 1000000.0,
            "layer_types": ["conv","conv","full_attention","conv","conv","full_attention","conv","conv","full_attention","conv","full_attention","conv","full_attention","conv","full_attention","conv"],
            "tie_embedding": true,
            "eos_token_id": 7,
            "bos_token_id": 1,
            "pad_token_id": 0
        }"#;
        let cfg: Lfm2Config = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.conv_l_cache, 3);
        assert_eq!(cfg.vocab_size, 65536);
        assert_eq!(cfg.layer_types.len(), 16);
    }

    /// `use_block_paged_cache` defaults to `None` when absent from the JSON
    /// config — guards against silently switching the storage backend on
    /// existing LFM2 checkpoints.
    #[test]
    fn test_use_block_paged_cache_defaults_to_none_via_serde() {
        let json = r#"{
            "vocab_size": 100,
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "max_position_embeddings": 128,
            "norm_eps": 1e-5,
            "conv_bias": false,
            "conv_L_cache": 3,
            "block_dim": 64,
            "block_ff_dim": 64,
            "layer_types": ["conv", "full_attention"]
        }"#;
        let cfg: Lfm2Config = serde_json::from_str(json).unwrap();
        assert_eq!(
            cfg.use_block_paged_cache, None,
            "use_block_paged_cache must default to None on JSON without the key"
        );
        assert_eq!(cfg.paged_block_size, None);
        assert_eq!(cfg.paged_cache_memory_mb, None);
    }

    /// `use_block_paged_cache: true` round-trips through serde.
    #[test]
    fn test_use_block_paged_cache_round_trips_true() {
        let json = r#"{
            "vocab_size": 100,
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "max_position_embeddings": 128,
            "norm_eps": 1e-5,
            "conv_bias": false,
            "conv_L_cache": 3,
            "block_dim": 64,
            "block_ff_dim": 64,
            "layer_types": ["conv", "full_attention"],
            "use_block_paged_cache": true,
            "paged_block_size": 16,
            "paged_cache_memory_mb": 256
        }"#;
        let cfg: Lfm2Config = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.use_block_paged_cache, Some(true));
        assert_eq!(cfg.paged_block_size, Some(16));
        assert_eq!(cfg.paged_cache_memory_mb, Some(256));
    }

    /// A dense LFM2 config (no MoE keys) must keep `is_moe()` false thanks to
    /// serde defaults, and every layer must be non-MoE.
    #[test]
    fn test_dense_config_is_not_moe() {
        let cfg = test_config();
        assert!(!cfg.is_moe());
        for i in 0..(cfg.num_hidden_layers as usize) {
            assert!(!cfg.is_moe_layer(i));
        }
        // serde defaults preserved (None reads as true via unwrap_or(true))
        assert!(cfg.norm_topk_prob.unwrap_or(true));
        assert!(cfg.use_expert_bias.unwrap_or(true));
        assert_eq!(cfg.num_experts, None);
    }

    /// A MoE config.json with all 7 new fields deserializes and the
    /// `is_moe()`/`is_moe_layer()` predicates split dense vs MoE layers at
    /// `num_dense_layers`.
    #[test]
    fn test_moe_config_deserialize_and_predicates() {
        let json = r#"{
            "model_type": "lfm2_moe",
            "vocab_size": 65536,
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "max_position_embeddings": 128000,
            "norm_eps": 1e-5,
            "conv_bias": false,
            "conv_L_cache": 3,
            "block_dim": 2048,
            "block_ff_dim": 12288,
            "layer_types": ["conv","conv","full_attention","conv"],
            "intermediate_size": 8192,
            "moe_intermediate_size": 1024,
            "num_experts": 32,
            "num_experts_per_tok": 4,
            "num_dense_layers": 2,
            "norm_topk_prob": true,
            "use_expert_bias": true
        }"#;
        let cfg: Lfm2Config = serde_json::from_str(json).unwrap();
        assert!(cfg.is_moe());
        assert_eq!(cfg.intermediate_size, Some(8192));
        assert_eq!(cfg.moe_intermediate_size, Some(1024));
        assert_eq!(cfg.num_experts, Some(32));
        assert_eq!(cfg.num_experts_per_tok, Some(4));
        assert_eq!(cfg.num_dense_layers, Some(2));
        // layers 0,1 dense; 2,3 MoE
        assert!(!cfg.is_moe_layer(0));
        assert!(!cfg.is_moe_layer(1));
        assert!(cfg.is_moe_layer(2));
        assert!(cfg.is_moe_layer(3));
    }

    /// `resolve_use_block_paged_default` policy: unset -> paged for every
    /// supported storage format; explicit Some(_) always wins.
    #[test]
    fn test_resolve_use_block_paged_default_unset_goes_paged() {
        assert_eq!(
            Lfm2Config::resolve_use_block_paged_default(None, true),
            Some(true),
            "quantized checkpoint with use_block_paged_cache unset must default to paged"
        );
        assert_eq!(
            Lfm2Config::resolve_use_block_paged_default(None, false),
            Some(true),
            "bf16 checkpoint with use_block_paged_cache unset must default to paged"
        );
        // Explicit paged honored even on a quantized checkpoint.
        assert_eq!(
            Lfm2Config::resolve_use_block_paged_default(Some(true), true),
            Some(true),
            "explicit use_block_paged_cache:true must win on quantized"
        );
        assert_eq!(
            Lfm2Config::resolve_use_block_paged_default(Some(true), false),
            Some(true),
            "explicit use_block_paged_cache:true must win on bf16"
        );
        // Explicit flat honored on both.
        assert_eq!(
            Lfm2Config::resolve_use_block_paged_default(Some(false), true),
            Some(false),
            "explicit use_block_paged_cache:false must win on quantized"
        );
        assert_eq!(
            Lfm2Config::resolve_use_block_paged_default(Some(false), false),
            Some(false),
            "explicit use_block_paged_cache:false must win on bf16"
        );

        assert!(
            Lfm2Config::resolve_use_block_paged_default(None, false).unwrap_or(true),
            "bf16 unset must resolve to paged"
        );
        assert!(
            Lfm2Config::resolve_use_block_paged_default(None, true).unwrap_or(true),
            "quantized unset must resolve to paged"
        );
    }

    /// `norm_topk_prob` / `use_expert_bias` round-trip false through serde.
    #[test]
    fn test_moe_bool_flags_round_trip_false() {
        let json = r#"{
            "vocab_size": 100,
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "max_position_embeddings": 128,
            "norm_eps": 1e-5,
            "conv_bias": false,
            "conv_L_cache": 3,
            "block_dim": 64,
            "block_ff_dim": 64,
            "layer_types": ["conv", "full_attention"],
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "num_dense_layers": 0,
            "moe_intermediate_size": 32,
            "intermediate_size": 64,
            "norm_topk_prob": false,
            "use_expert_bias": false
        }"#;
        let cfg: Lfm2Config = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.norm_topk_prob, Some(false));
        assert_eq!(cfg.use_expert_bias, Some(false));
        // num_dense_layers=0 → every layer is MoE
        assert!(cfg.is_moe_layer(0));
        assert!(cfg.is_moe_layer(1));
    }

    /// A MoE checkpoint that omits `num_dense_layers` resolves to the HF
    /// default of 2 (`configuration_lfm2_moe.py`), NOT 0 — guarding against
    /// an all-MoE mis-parse. `routed_scaling_factor` deserializes when set.
    #[test]
    fn test_moe_missing_num_dense_layers_defaults_to_hf_two() {
        let json = r#"{
            "vocab_size": 100,
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "max_position_embeddings": 128,
            "norm_eps": 1e-5,
            "conv_bias": false,
            "conv_L_cache": 3,
            "block_dim": 64,
            "block_ff_dim": 64,
            "layer_types": ["conv", "conv", "full_attention", "conv"],
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "intermediate_size": 64,
            "routed_scaling_factor": 2.5
        }"#;
        let cfg: Lfm2Config = serde_json::from_str(json).unwrap();
        assert!(cfg.is_moe());
        assert_eq!(cfg.num_dense_layers_effective(), 2);
        assert!(!cfg.is_moe_layer(0));
        assert!(!cfg.is_moe_layer(1));
        assert!(cfg.is_moe_layer(2));
        assert!(cfg.is_moe_layer(3));
        assert_eq!(cfg.routed_scaling_factor, Some(2.5));
    }
}
