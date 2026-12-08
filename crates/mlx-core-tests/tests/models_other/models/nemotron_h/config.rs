use mlx_core::models::nemotron_h::config::parse_config;
use serde_json::{Value, json};

mod tests {
    use super::*;

    fn lightning_json() -> Value {
        let block: Vec<Value> = (0..52)
            .map(|i| {
                json!(match i {
                    5 | 12 | 19 | 26 | 33 | 42 => "attention",
                    i if i % 2 == 0 => "mamba",
                    _ => "moe",
                })
            })
            .collect();
        json!({
            "model_type": "nemotron_h",
            "architectures": ["NemotronHForCausalLM"],
            "vocab_size": 131072,
            "hidden_size": 2688,
            "num_hidden_layers": 52,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "max_position_embeddings": 1048576,
            "layer_norm_epsilon": 1e-5,
            "layers_block_type": block,
            "mamba_num_heads": 64,
            "mamba_head_dim": 64,
            "ssm_state_size": 128,
            "n_groups": 8,
            "conv_kernel": 4,
            "chunk_size": 128,
            "time_step_min": 0.001,
            "n_routed_experts": 128,
            "num_experts_per_tok": 6,
            "routed_scaling_factor": 2.5,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": true,
            "intermediate_size": 1856,
            "moe_shared_expert_intermediate_size": 3712,
            "tie_word_embeddings": false,
            "eos_token_id": 2,
            "mtp_layers_block_type": ["attention", "moe"],
            "num_nextn_predict_layers": 1,
        })
    }

    /// An absent `time_step_limit` must resolve to `(0.0, +inf)`.
    ///
    /// Mutation caught: deriving it from `time_step_min`, which silently
    /// bounds real SSM heads.
    #[test]
    fn absent_time_step_limit_is_unbounded() {
        let raw = lightning_json();
        assert!(
            raw.get("time_step_limit").is_none(),
            "the released config declares no time_step_limit"
        );
        let cfg = parse_config(&raw).expect("lightning config parses");
        assert_eq!(cfg.time_step_min, 0.001, "still parsed, just unused");
        assert_eq!(cfg.time_step_limit, None);
        assert_eq!(cfg.time_step_limit_pair(), (0.0, f64::INFINITY));
    }

    /// A declared `time_step_limit` pair is honoured verbatim.
    #[test]
    fn declared_time_step_limit_is_parsed() {
        let mut raw = lightning_json();
        raw.as_object_mut()
            .unwrap()
            .insert("time_step_limit".into(), json!([0.0, 0.1]));
        let cfg = parse_config(&raw).expect("config with time_step_limit parses");
        assert_eq!(cfg.time_step_limit, Some(vec![0.0, 0.1]));
        assert_eq!(cfg.time_step_limit_pair(), (0.0, 0.1));
    }

    /// A mis-shaped `time_step_limit` must fail the load, not be ignored.
    #[test]
    fn malformed_time_step_limit_is_rejected() {
        for bad in [
            json!([0.1]),
            json!([0.0, 0.1, 0.2]),
            json!(0.1),
            json!(["a", "b"]),
        ] {
            let mut raw = lightning_json();
            raw.as_object_mut()
                .unwrap()
                .insert("time_step_limit".into(), bad.clone());
            assert!(
                parse_config(&raw).is_err(),
                "time_step_limit {bad} must be rejected"
            );
        }
        // min > max is nonsense too.
        let mut raw = lightning_json();
        raw.as_object_mut()
            .unwrap()
            .insert("time_step_limit".into(), json!([1.0, 0.5]));
        assert!(parse_config(&raw).is_err(), "min > max must be rejected");
    }

    /// Nothing reads `time_step_min`, so a checkpoint that omits it must still
    /// load. Regression against parsing it with `req_f64`.
    #[test]
    fn time_step_min_is_optional() {
        let mut raw = lightning_json();
        raw.as_object_mut().unwrap().remove("time_step_min");
        let cfg = parse_config(&raw).expect("config without time_step_min parses");
        assert_eq!(cfg.time_step_min, 0.001);
        assert_eq!(cfg.time_step_limit_pair(), (0.0, f64::INFINITY));
    }

    #[test]
    fn parses_lightning_checkpoint_config() {
        let cfg = parse_config(&lightning_json()).expect("lightning config parses");
        assert_eq!(cfg.vocab_size, 131072);
        assert_eq!(cfg.hidden_size, 2688);
        assert_eq!(cfg.num_hidden_layers, 52);
        assert_eq!(cfg.mamba_intermediate_size(), 4096);
        assert_eq!(cfg.mamba_conv_dim(), 4096 + 2 * 8 * 128);
        assert_eq!(cfg.mamba_in_proj_size(), 4096 + 6144 + 64);
        assert_eq!(cfg.eos_token_ids, vec![2]);
        assert_eq!(cfg.n_mtp_layers, 1);
        assert_eq!(cfg.mtp_layers_block_type, vec!["full_attention", "moe"]);
        assert_eq!(cfg.layers_block_type.len(), 52);
        assert_eq!(
            cfg.layers_block_type
                .iter()
                .filter(|k| k.as_str() == "linear_attention")
                .count(),
            23
        );
        assert_eq!(
            cfg.layers_block_type
                .iter()
                .filter(|k| k.as_str() == "moe")
                .count(),
            23
        );
        assert_eq!(
            cfg.layers_block_type
                .iter()
                .filter(|k| k.as_str() == "full_attention")
                .count(),
            6
        );
        assert!(cfg.is_mamba_layer(0));
        assert!(cfg.is_moe_layer(1));
        assert!(cfg.is_attention_layer(5));
        assert_eq!(cfg.attention_layer_idxs(), vec![5, 12, 19, 26, 33, 42]);
    }

    #[test]
    fn eos_token_id_array_parses() {
        let mut v = lightning_json();
        v["eos_token_id"] = json!([2, 11]);
        let cfg = parse_config(&v).unwrap();
        assert_eq!(cfg.eos_token_ids, vec![2, 11]);
    }

    #[test]
    fn architecture_is_authoritative_over_wrong_model_type() {
        // The TS registry's architecture probe selects this family for such a
        // config, so the native loader must agree.
        let mut v = lightning_json();
        v["model_type"] = json!("qwen3");
        assert!(parse_config(&v).is_ok());
    }

    #[test]
    fn accepts_bare_string_architecture_form() {
        // TS `normalizeConfig` blesses this form, so the native parser must
        // agree or `detectModelType()` picks a family `load()` rejects.
        let mut v = lightning_json();
        v.as_object_mut().unwrap().remove("model_type");
        v["architectures"] = json!("NemotronHForCausalLM");
        assert!(parse_config(&v).is_ok());
    }

    #[test]
    fn rejects_wrong_model_type_without_architecture() {
        let mut v = lightning_json();
        v["model_type"] = json!("qwen3");
        v.as_object_mut().unwrap().remove("architectures");
        let err = parse_config(&v).unwrap_err();
        assert!(err.reason.contains("model_type"), "{}", err.reason);
    }

    #[test]
    fn rejects_missing_required_field() {
        let mut v = lightning_json();
        v.as_object_mut().unwrap().remove("hidden_size");
        let err = parse_config(&v).unwrap_err();
        assert!(err.reason.contains("hidden_size"), "{}", err.reason);
    }

    #[test]
    fn rejects_unknown_block_type() {
        let mut v = lightning_json();
        v["layers_block_type"][0] = json!("ssm");
        let err = parse_config(&v).unwrap_err();
        assert!(err.reason.contains("ssm"), "{}", err.reason);
    }

    #[test]
    fn rejects_block_count_mismatch() {
        let mut v = lightning_json();
        v["layers_block_type"] = json!(["mamba", "moe"]);
        let err = parse_config(&v).unwrap_err();
        assert!(err.reason.contains("num_hidden_layers"), "{}", err.reason);
    }

    #[test]
    fn rejects_zero_chunk_size() {
        let mut v = lightning_json();
        v["chunk_size"] = json!(0);
        let err = parse_config(&v).unwrap_err();
        assert!(err.reason.contains("chunk_size"), "{}", err.reason);
    }

    #[test]
    fn rejects_non_degenerate_grouping() {
        let mut v = lightning_json();
        v["n_group"] = json!(2);
        v["topk_group"] = json!(1);
        let err = parse_config(&v).unwrap_err();
        assert!(err.reason.contains("n_group"), "{}", err.reason);
    }

    #[test]
    fn rejects_moe_latent_size() {
        let mut v = lightning_json();
        v["moe_latent_size"] = json!(512);
        let err = parse_config(&v).unwrap_err();
        assert!(err.reason.contains("moe_latent_size"), "{}", err.reason);
    }

    /// A tied-head checkpoint must be rejected AT PARSE TIME, or the failure
    /// only defers to a missing-tensor error that reads like a bad download.
    ///
    /// Mutation caught: dropping the guard for a bare `req_bool`.
    #[test]
    fn rejects_tied_word_embeddings() {
        let mut v = lightning_json();
        v["tie_word_embeddings"] = json!(true);
        let err = parse_config(&v).unwrap_err();
        assert!(
            err.reason.contains("tie_word_embeddings"),
            "the message must name the field: {}",
            err.reason
        );
        assert!(
            err.reason.contains("lm_head.weight"),
            "the message must name the tensor the loader would have failed on: {}",
            err.reason
        );
        // ...and the field is still REQUIRED, not a silent `false`.
        let mut missing = lightning_json();
        missing
            .as_object_mut()
            .unwrap()
            .remove("tie_word_embeddings");
        let err = parse_config(&missing).unwrap_err();
        assert!(err.reason.contains("tie_word_embeddings"), "{}", err.reason);
    }

    #[test]
    fn rejects_multi_step_mtp() {
        let mut v = lightning_json();
        v["num_nextn_predict_layers"] = json!(2);
        let err = parse_config(&v).unwrap_err();
        assert!(err.reason.contains("single-step"), "{}", err.reason);
    }

    #[test]
    fn mtp_absent_when_no_predict_layers() {
        let mut v = lightning_json();
        v.as_object_mut()
            .unwrap()
            .remove("num_nextn_predict_layers");
        v.as_object_mut().unwrap().remove("mtp_layers_block_type");
        let cfg = parse_config(&v).unwrap();
        assert_eq!(cfg.n_mtp_layers, 0);
        assert!(cfg.mtp_layers_block_type.is_empty());
    }
}
