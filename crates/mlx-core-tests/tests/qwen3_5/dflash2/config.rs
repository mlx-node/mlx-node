pub(crate) use mlx_core::models::qwen3_5::dflash2::config::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::{
    DFLASH2_DRAFT_PROPOSALS, DFLASH2_VERIFY_ROWS, DFlash2TargetShape,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::draft_context::{
    DRAFT_CONTEXT_GROUP, DraftContextWindow,
};
#[allow(unused_imports)]
pub(crate) use mlx_sys as sys;
#[allow(unused_imports)]
pub(crate) use serde::Deserialize;

mod default_policy_tests {
    use super::*;

    #[test]
    fn dense_qwen38_geometry_auto_enables_metal_compile_and_nax_defaults() {
        if std::env::var_os("MLX_DFLASH2_COMPILE_DRAFT").is_some()
            || std::env::var_os("MLX_DFLASH2_ATTENTION_NAX").is_some()
        {
            return;
        }
        let qwen38 = DFlash2Config {
            block_size: DFLASH2_DRAFT_PROPOSALS,
            mask_token_id: 248_070,
            target_layers: vec![1, 16, 31, 46, 61],
            target_num_layers: Some(64),
            hidden_size: 5120,
            intermediate_size: 17_408,
            num_hidden_layers: 5,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            vocab_size: 248_320,
            rms_norm_eps: 1e-6,
            max_position_embeddings: 262_144,
            sliding_window: 2048,
            is_causal: false,
            conv_group_size: 16,
            conv_kernel_size: 2,
            selector_rank: 256,
            selector_top_k: 16,
            rope_theta: 10_000_000.0,
            final_logit_softcapping: None,
            selector_softcap_mode: None,
            valid_vocab_size: None,
            capture_final_norm: None,
            embedding_normalization: None,
        };
        let policy = DraftExecutionPolicy::default_for_config(&qwen38);
        let metal = unsafe { sys::mlx_metal_is_available() };
        let nax = metal && unsafe { sys::mlx_metal_is_nax_available() };
        assert_eq!(policy.compile_draft(), metal);
        assert_eq!(policy.tensor_attention(), nax);
    }

    #[test]
    fn radixark_qwen4_35b_dflash2_json_config_parses_and_enables_metal_defaults() {
        let json = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "attention_bias": false,
            "attention_dropout": 0.0,
            "attention_value_scale": null,
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 248_070,
                "num_target_layers": null,
                "selector_rank": 256,
                "selector_top_k": 16,
                "target_layer_ids": [1, 8, 16, 24, 32]
            },
            "dtype": "bfloat16",
            "head_dim": 128,
            "hidden_act": "silu",
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "is_causal": true,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention"
            ],
            "max_position_embeddings": 262_144,
            "model_type": "qwen3",
            "num_attention_heads": 16,
            "num_hidden_layers": 5,
            "num_key_value_heads": 2,
            "num_target_layers": null,
            "projector_type": null,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10_000_000, "rope_type": "default"},
            "sliding_window": 2048,
            "vocab_size": 248_320
        });
        let raw: RawConfig = serde_json::from_value(json.clone()).unwrap();
        let cfg = DFlash2Config::from_raw(raw).unwrap();
        assert_eq!(cfg.target_num_layers, None);
        assert!(cfg.is_causal);
        assert_eq!(cfg.num_attention_heads, 16);
        assert_eq!(cfg.num_key_value_heads, 2);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.target_layers, vec![1, 8, 16, 24, 32]);
        assert!(cfg.supports_inkling2_execution_defaults());
        cfg.validate_target(DFlash2TargetShape::new(2048, 248_320, 40))
            .unwrap();
        // Out-of-range layer still fails even when `target_num_layers` is `None`.
        assert!(
            cfg.validate_target(DFlash2TargetShape::new(2048, 248_320, 32))
                .is_err()
        );
        assert!(
            cfg.validate_target(DFlash2TargetShape::new(2560, 248_320, 40))
                .is_err()
        );

        if std::env::var_os("MLX_DFLASH2_COMPILE_DRAFT").is_none()
            && std::env::var_os("MLX_DFLASH2_ATTENTION_NAX").is_none()
        {
            let policy = DraftExecutionPolicy::default_for_config(&cfg);
            let metal = unsafe { sys::mlx_metal_is_available() };
            let nax = metal && unsafe { sys::mlx_metal_is_nax_available() };
            assert_eq!(policy.compile_draft(), metal);
            assert_eq!(policy.tensor_attention(), nax);
        }

        // Non-null `projector_type` and `attention_value_scale` must fail loudly.
        let mut bad_proj = json.clone();
        bad_proj["projector_type"] = serde_json::json!("mlp");
        let err = DFlash2Config::from_raw(serde_json::from_value(bad_proj).unwrap()).unwrap_err();
        assert!(err.reason.contains("projector_type"), "{}", err.reason);

        let mut bad_scale = json.clone();
        bad_scale["attention_value_scale"] = serde_json::json!(0.5);
        let err = DFlash2Config::from_raw(serde_json::from_value(bad_scale).unwrap()).unwrap_err();
        assert!(
            err.reason.contains("attention_value_scale"),
            "{}",
            err.reason
        );

        // Conflicting `num_target_layers` must be rejected.
        let mut conflict = json;
        conflict["num_target_layers"] = serde_json::json!(40);
        conflict["dflash_config"]["num_target_layers"] = serde_json::json!(48);
        let err = DFlash2Config::from_raw(serde_json::from_value(conflict).unwrap()).unwrap_err();
        assert!(err.reason.contains("conflicting"), "{}", err.reason);
    }
}
