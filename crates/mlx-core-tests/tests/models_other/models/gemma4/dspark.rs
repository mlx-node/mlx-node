mod tests {
    use std::fs;
    use std::path::Path;

    use mlx_core::array::{DType, MxArray};
    use mlx_core::models::gemma4::attention::Gemma4ProportionalRoPE;
    use mlx_core::models::gemma4::dspark::*;
    use mlx_core::nn::Linear;
    use mlx_core::sampling::{self, SamplingConfig};

    // ── Config guard rails ─────────────────────────────────────────────

    /// Serialize a valid draft config JSON matching the real
    /// dspark_gemma4_12b_block7 checkpoint, with per-test overrides applied
    /// by string replacement on distinct sub-strings.
    fn base_config_json() -> String {
        r#"{
            "architectures": ["Gemma4DSparkModel"],
            "model_type": "gemma4_text",
            "block_size": 7,
            "mask_token_id": 4,
            "hidden_size": 3840,
            "intermediate_size": 15360,
            "num_hidden_layers": 5,
            "num_attention_heads": 16,
            "global_head_dim": 512,
            "num_global_key_value_heads": 1,
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "vocab_size": 262144,
            "target_layer_ids": [5, 17, 29, 41, 46],
            "num_target_layers": 48,
            "markov_rank": 256,
            "markov_head_type": "vanilla",
            "enable_confidence_head": true,
            "attention_k_eq_v": true,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional"
                }
            }
        }"#
        .to_string()
    }

    fn parse(json: &str) -> DsparkConfig {
        serde_json::from_str(json).expect("test config JSON must parse")
    }

    const TARGET_HIDDEN: i64 = 3840;
    const TARGET_VOCAB: i64 = 262144;
    const TARGET_LAYERS: usize = 48;

    fn expect_err(cfg: &DsparkConfig, needle: &str) -> String {
        let err = cfg
            .validate(TARGET_HIDDEN, TARGET_VOCAB, TARGET_LAYERS)
            .expect_err("config must be rejected");
        assert!(
            err.reason.contains(needle),
            "error {:?} must mention {:?}",
            err.reason,
            needle
        );
        err.reason.to_string()
    }

    #[test]
    fn valid_config_passes() {
        let cfg = parse(&base_config_json());
        cfg.validate(TARGET_HIDDEN, TARGET_VOCAB, TARGET_LAYERS)
            .expect("real checkpoint config must validate");
    }

    #[test]
    fn wrong_architecture_rejected() {
        let json = base_config_json().replace("Gemma4DSparkModel", "Gemma4Model");
        expect_err(&parse(&json), "architectures");
    }

    #[test]
    fn hidden_size_mismatch_rejected() {
        let cfg = parse(&base_config_json());
        let err = cfg
            .validate(5120, TARGET_VOCAB, TARGET_LAYERS)
            .expect_err("hidden mismatch must be rejected");
        assert!(err.reason.contains("hidden_size"), "got: {}", err.reason);
        assert!(err.reason.contains("3840"), "got: {}", err.reason);
        assert!(err.reason.contains("5120"), "got: {}", err.reason);
    }

    #[test]
    fn vocab_size_mismatch_rejected() {
        let cfg = parse(&base_config_json());
        let err = cfg
            .validate(TARGET_HIDDEN, 151936, TARGET_LAYERS)
            .expect_err("vocab mismatch must be rejected");
        assert!(err.reason.contains("vocab_size"), "got: {}", err.reason);
    }

    #[test]
    fn unsorted_target_layer_ids_rejected() {
        let json = base_config_json().replace("[5, 17, 29, 41, 46]", "[17, 5, 29, 41, 46]");
        expect_err(&parse(&json), "ascending");
    }

    #[test]
    fn duplicate_target_layer_ids_rejected() {
        let json = base_config_json().replace("[5, 17, 29, 41, 46]", "[5, 17, 17, 41, 46]");
        expect_err(&parse(&json), "ascending");
    }

    #[test]
    fn empty_target_layer_ids_rejected() {
        let json = base_config_json().replace("[5, 17, 29, 41, 46]", "[]");
        expect_err(&parse(&json), "target_layer_ids");
    }

    #[test]
    fn final_target_layer_id_rejected() {
        // id 47 == num_layers - 1 (the final layer) must be rejected; only
        // ids strictly below the final layer are tappable.
        let json = base_config_json().replace("[5, 17, 29, 41, 46]", "[5, 17, 29, 41, 47]");
        expect_err(&parse(&json), "47");
    }

    #[test]
    fn negative_target_layer_id_rejected() {
        let json = base_config_json().replace("[5, 17, 29, 41, 46]", "[-1, 17, 29, 41, 46]");
        expect_err(&parse(&json), "-1");
    }

    #[test]
    fn num_target_layers_mismatch_rejected() {
        let cfg = parse(&base_config_json());
        let err = cfg
            .validate(TARGET_HIDDEN, TARGET_VOCAB, 40)
            .expect_err("num_target_layers mismatch must be rejected");
        assert!(
            err.reason.contains("num_target_layers"),
            "got: {}",
            err.reason
        );
    }

    #[test]
    fn missing_num_target_layers_tolerated() {
        // num_target_layers is optional; when absent, target_layer_ids range
        // is still checked against the caller-provided layer count.
        let json = base_config_json().replace("\"num_target_layers\": 48,", "");
        let cfg = parse(&json);
        assert!(cfg.num_target_layers.is_none());
        cfg.validate(TARGET_HIDDEN, TARGET_VOCAB, TARGET_LAYERS)
            .expect("config without num_target_layers must validate");
    }

    #[test]
    fn k_eq_v_false_rejected() {
        let json =
            base_config_json().replace("\"attention_k_eq_v\": true", "\"attention_k_eq_v\": false");
        expect_err(&parse(&json), "attention_k_eq_v");
    }

    #[test]
    fn non_proportional_rope_rejected() {
        let json = base_config_json().replace(
            "\"rope_type\": \"proportional\"",
            "\"rope_type\": \"default\"",
        );
        expect_err(&parse(&json), "rope_type");
    }

    #[test]
    fn non_vanilla_markov_head_rejected() {
        let json = base_config_json().replace(
            "\"markov_head_type\": \"vanilla\"",
            "\"markov_head_type\": \"gated\"",
        );
        expect_err(&parse(&json), "markov_head_type");
    }

    #[test]
    fn unpinned_block_size_rejected() {
        // block_size is a PINNED v1 constant, not a free knob: it becomes the
        // default mtp_depth and sizes every [1, 1+L, vocab] verify forward,
        // so a corrupted config with real weights and block_size=1000 would
        // otherwise drive the first request into OOM/abort territory.
        let json = base_config_json().replace("\"block_size\": 7", "\"block_size\": 1000");
        let reason = expect_err(&parse(&json), "block_size");
        assert!(reason.contains("pins 7"), "got: {reason}");
        // 0 is rejected by the same pin (the old >= 1 floor is subsumed).
        let json = base_config_json().replace("\"block_size\": 7", "\"block_size\": 0");
        expect_err(&parse(&json), "block_size");
    }

    #[test]
    fn out_of_vocab_mask_token_rejected() {
        // mask_token_id indexes the draft's embedding table on every propose;
        // out-of-range values must fail the load, not the first forward.
        let json = base_config_json().replace("\"mask_token_id\": 4", "\"mask_token_id\": 262144");
        let reason = expect_err(&parse(&json), "mask_token_id");
        assert!(reason.contains("262144"), "got: {reason}");
        let json = base_config_json().replace("\"mask_token_id\": 4", "\"mask_token_id\": -1");
        expect_err(&parse(&json), "mask_token_id");
    }

    #[test]
    fn zero_markov_rank_rejected() {
        let json = base_config_json().replace("\"markov_rank\": 256", "\"markov_rank\": 0");
        expect_err(&parse(&json), "markov_rank");
    }

    // Pinned-geometry guards: the loader's expected-key/shape contract is
    // derived from the config, so any geometry other than the fixed v1
    // 74-tensor layout must be rejected at validation.

    #[test]
    fn wrong_num_hidden_layers_rejected() {
        let json =
            base_config_json().replace("\"num_hidden_layers\": 5", "\"num_hidden_layers\": 4");
        expect_err(&parse(&json), "num_hidden_layers");
    }

    #[test]
    fn wrong_num_attention_heads_rejected() {
        let json =
            base_config_json().replace("\"num_attention_heads\": 16", "\"num_attention_heads\": 8");
        expect_err(&parse(&json), "num_attention_heads");
    }

    #[test]
    fn wrong_num_global_key_value_heads_rejected() {
        let json = base_config_json().replace(
            "\"num_global_key_value_heads\": 1",
            "\"num_global_key_value_heads\": 2",
        );
        expect_err(&parse(&json), "num_global_key_value_heads");
    }

    #[test]
    fn wrong_global_head_dim_rejected() {
        let json =
            base_config_json().replace("\"global_head_dim\": 512", "\"global_head_dim\": 256");
        expect_err(&parse(&json), "global_head_dim");
    }

    #[test]
    fn confidence_head_disabled_rejected() {
        let json = base_config_json().replace(
            "\"enable_confidence_head\": true",
            "\"enable_confidence_head\": false",
        );
        expect_err(&parse(&json), "enable_confidence_head");
    }

    #[test]
    fn wrong_partial_rotary_factor_rejected() {
        let json = base_config_json().replace(
            "\"partial_rotary_factor\": 0.25",
            "\"partial_rotary_factor\": 0.5",
        );
        expect_err(&parse(&json), "partial_rotary_factor");
    }

    #[test]
    fn wrong_rope_theta_rejected() {
        let json =
            base_config_json().replace("\"rope_theta\": 1000000.0", "\"rope_theta\": 10000.0");
        expect_err(&parse(&json), "rope_theta");
    }

    // ── Confidence truncation ──────────────────────────────────────────

    #[test]
    fn truncate_zero_threshold_keeps_all() {
        assert_eq!(truncate_by_confidence(&[0.1, 0.2, 0.05], 0.0), 3);
        assert_eq!(truncate_by_confidence(&[0.1, 0.2, 0.05], -1.0), 3);
    }

    #[test]
    fn truncate_cuts_at_first_below() {
        assert_eq!(truncate_by_confidence(&[0.9, 0.8, 0.2, 0.9], 0.5), 2);
        assert_eq!(truncate_by_confidence(&[0.9, 0.8, 0.7], 0.5), 3);
    }

    #[test]
    fn truncate_all_below_keeps_none() {
        assert_eq!(truncate_by_confidence(&[0.1, 0.2, 0.3], 0.5), 0);
    }

    #[test]
    fn truncate_exact_threshold_is_kept() {
        // prob == threshold satisfies `>= threshold` and is kept.
        assert_eq!(truncate_by_confidence(&[0.5, 0.5, 0.4], 0.5), 2);
    }

    #[test]
    fn truncate_empty_probs() {
        assert_eq!(truncate_by_confidence(&[], 0.5), 0);
        assert_eq!(truncate_by_confidence(&[], 0.0), 0);
    }

    // ── Proportional RoPE fixture ──────────────────────────────────────

    /// Hand-rolled cos/sin reference for the draft's RoPE geometry
    /// (dims=512, partial_rotary_factor=0.25, base=1e6): pair (j, j+256)
    /// rotates by `pos / 1e6^(2j/512)` for j < 64 and is identity for
    /// j >= 64.
    #[test]
    fn proportional_rope_matches_hand_rolled_reference() {
        let dims = 512usize;
        let half = dims / 2;
        let rope = Gemma4ProportionalRoPE::new(dims as i32, 0.25, 1e6).unwrap();

        let seq_len = 2usize;
        let mut data = vec![0f32; seq_len * dims];
        for (i, v) in data.iter_mut().enumerate() {
            *v = ((i as f32) * 0.37).sin();
        }
        let x = MxArray::from_float32(&data, &[1, 1, seq_len as i64, dims as i64]).unwrap();

        for &offset in &[0i32, 5] {
            let out = rope.forward(&x, offset).unwrap();
            out.eval();
            let got = out.to_float32().unwrap().to_vec();
            for pos in 0..seq_len {
                let p = (offset as usize + pos) as f64;
                for &j in &[0usize, 63, 64, 255] {
                    let x1 = data[pos * dims + j] as f64;
                    let x2 = data[pos * dims + j + half] as f64;
                    let (e1, e2) = if j < 64 {
                        let freq = 1e6f64.powf((2 * j) as f64 / dims as f64);
                        let theta = p / freq;
                        (
                            x1 * theta.cos() - x2 * theta.sin(),
                            x1 * theta.sin() + x2 * theta.cos(),
                        )
                    } else {
                        // Non-rotated dims (inf frequency) must be identity.
                        (x1, x2)
                    };
                    let g1 = got[pos * dims + j] as f64;
                    let g2 = got[pos * dims + j + half] as f64;
                    assert!(
                        (g1 - e1).abs() < 1e-4 && (g2 - e2).abs() < 1e-4,
                        "offset={offset} pos={pos} pair={j}: got ({g1}, {g2}), expected ({e1}, {e2})"
                    );
                }
            }
        }
    }

    // ── Tiny-model fixtures ────────────────────────────────────────────

    /// Sized-down config exercising the same code paths as the real draft:
    /// 2 layers, 2 heads x head_dim 4 with 1 shared KV head, live partial
    /// rotation (factor 0.5 -> pair 0 rotated, pair 1 identity).
    /// A raw `&str` so the checkpoint-dir tests can write it verbatim as a
    /// `config.json`.
    const TINY_CONFIG_JSON: &str = r#"{
                "architectures": ["Gemma4DSparkModel"],
                "model_type": "gemma4_text",
                "block_size": 3,
                "mask_token_id": 4,
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "global_head_dim": 4,
                "num_global_key_value_heads": 1,
                "rms_norm_eps": 1e-6,
                "final_logit_softcapping": 30.0,
                "vocab_size": 16,
                "target_layer_ids": [0, 1],
                "num_target_layers": 4,
                "markov_rank": 2,
                "markov_head_type": "vanilla",
                "enable_confidence_head": true,
                "attention_k_eq_v": true,
                "rope_parameters": {
                    "full_attention": {
                        "partial_rotary_factor": 0.5,
                        "rope_theta": 10000.0,
                        "rope_type": "proportional"
                    }
                }
            }"#;

    fn tiny_config() -> DsparkConfig {
        parse(TINY_CONFIG_JSON)
    }

    fn rand_array(shape: &[i64]) -> MxArray {
        MxArray::random_uniform(shape, -1.0, 1.0, None).unwrap()
    }

    fn to_vec_f32(a: &MxArray) -> Vec<f32> {
        a.eval();
        a.to_float32().unwrap().to_vec()
    }

    // ── Weight-install gate (apply_weights seam) ───────────────────────

    /// Complete bf16 tensor map matching `tiny_config()`'s expected keys and
    /// shapes. Tests mutate it to simulate broken checkpoints.
    fn synthetic_tiny_tensors() -> std::collections::HashMap<String, MxArray> {
        let mut specs: Vec<(String, Vec<i64>)> = vec![
            ("embed_tokens.weight".into(), vec![16, 8]),
            ("lm_head.weight".into(), vec![16, 8]),
            ("norm.weight".into(), vec![8]),
            ("fc.weight".into(), vec![8, 16]),
            ("hidden_norm.weight".into(), vec![8]),
            ("markov_head.markov_w1.weight".into(), vec![16, 2]),
            ("markov_head.markov_w2.weight".into(), vec![16, 2]),
            ("confidence_head.proj.weight".into(), vec![1, 10]),
            ("confidence_head.proj.bias".into(), vec![1]),
        ];
        for i in 0..2 {
            for (suffix, shape) in [
                ("input_layernorm.weight", vec![8]),
                ("post_attention_layernorm.weight", vec![8]),
                ("pre_feedforward_layernorm.weight", vec![8]),
                ("post_feedforward_layernorm.weight", vec![8]),
                ("self_attn.q_norm.weight", vec![4]),
                ("self_attn.k_norm.weight", vec![4]),
                ("layer_scalar", vec![1]),
                ("self_attn.q_proj.weight", vec![8, 8]),
                ("self_attn.k_proj.weight", vec![4, 8]),
                ("self_attn.o_proj.weight", vec![8, 8]),
                ("mlp.gate_proj.weight", vec![16, 8]),
                ("mlp.up_proj.weight", vec![16, 8]),
                ("mlp.down_proj.weight", vec![8, 16]),
            ] {
                specs.push((format!("layers.{i}.{suffix}"), shape));
            }
        }
        specs
            .into_iter()
            .map(|(key, shape)| {
                let arr = MxArray::zeros(&shape, Some(DType::BFloat16)).unwrap();
                (key, arr)
            })
            .collect()
    }

    #[test]
    fn apply_weights_accepts_complete_bf16_set() {
        let mut model = DsparkDraftModel::new(tiny_config()).unwrap();
        let mut tensors = synthetic_tiny_tensors();
        model.apply_weights(&mut tensors).unwrap();
        assert!(tensors.is_empty(), "all tensors must be consumed");
    }

    #[test]
    fn apply_weights_rejects_non_bf16_tensor() {
        let mut model = DsparkDraftModel::new(tiny_config()).unwrap();
        let mut tensors = synthetic_tiny_tensors();
        tensors.insert(
            "fc.weight".to_string(),
            MxArray::zeros(&[8, 16], Some(DType::Float32)).unwrap(),
        );
        let err = model
            .apply_weights(&mut tensors)
            .expect_err("an f32 weight must be rejected");
        assert!(err.reason.contains("fc.weight"), "got: {}", err.reason);
        assert!(err.reason.contains("bf16"), "got: {}", err.reason);
    }

    #[test]
    fn apply_weights_reports_missing_and_leftover_keys() {
        let mut model = DsparkDraftModel::new(tiny_config()).unwrap();
        let mut tensors = synthetic_tiny_tensors();
        tensors.remove("layers.1.mlp.up_proj.weight");
        tensors.insert(
            "layers.0.self_attn.v_proj.weight".to_string(),
            MxArray::zeros(&[4, 8], Some(DType::BFloat16)).unwrap(),
        );
        let err = model
            .apply_weights(&mut tensors)
            .expect_err("missing + stray keys must be rejected");
        assert!(err.reason.contains("missing"), "got: {}", err.reason);
        assert!(
            err.reason.contains("layers.1.mlp.up_proj.weight"),
            "got: {}",
            err.reason
        );
        assert!(err.reason.contains("unexpected"), "got: {}", err.reason);
        assert!(
            err.reason.contains("layers.0.self_attn.v_proj.weight"),
            "got: {}",
            err.reason
        );
    }

    // ── Cache-limit weight accounting ──────────────────────────────────

    /// Smallest config that passes `DsparkConfig::validate`'s v1 pins
    /// (5 layers, 16 heads x head_dim 512, 1 KV head, block 7, rope
    /// 0.25/1e6) while keeping the FREE dimensions tiny (hidden 8, vocab
    /// 16) — for tests that must go through the full `load_draft_model`
    /// checkpoint path.
    const V1_MINI_CONFIG_JSON: &str = r#"{
                "architectures": ["Gemma4DSparkModel"],
                "model_type": "gemma4_text",
                "block_size": 7,
                "mask_token_id": 4,
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_hidden_layers": 5,
                "num_attention_heads": 16,
                "global_head_dim": 512,
                "num_global_key_value_heads": 1,
                "rms_norm_eps": 1e-6,
                "final_logit_softcapping": 30.0,
                "vocab_size": 16,
                "target_layer_ids": [0, 1],
                "num_target_layers": 4,
                "markov_rank": 2,
                "markov_head_type": "vanilla",
                "enable_confidence_head": true,
                "attention_k_eq_v": true,
                "rope_parameters": {
                    "full_attention": {
                        "partial_rotary_factor": 0.25,
                        "rope_theta": 1000000.0,
                        "rope_type": "proportional"
                    }
                }
            }"#;

    /// Complete bf16 tensor map for [`V1_MINI_CONFIG_JSON`] (the
    /// `synthetic_tiny_tensors` key template at the v1-pinned attention
    /// geometry: 5 layers, q/o over 16*512 dims, q/k norms over 512).
    fn synthetic_v1_mini_tensors() -> std::collections::HashMap<String, MxArray> {
        let mut specs: Vec<(String, Vec<i64>)> = vec![
            ("embed_tokens.weight".into(), vec![16, 8]),
            ("lm_head.weight".into(), vec![16, 8]),
            ("norm.weight".into(), vec![8]),
            ("fc.weight".into(), vec![8, 16]),
            ("hidden_norm.weight".into(), vec![8]),
            ("markov_head.markov_w1.weight".into(), vec![16, 2]),
            ("markov_head.markov_w2.weight".into(), vec![16, 2]),
            ("confidence_head.proj.weight".into(), vec![1, 10]),
            ("confidence_head.proj.bias".into(), vec![1]),
        ];
        for i in 0..5 {
            for (suffix, shape) in [
                ("input_layernorm.weight", vec![8]),
                ("post_attention_layernorm.weight", vec![8]),
                ("pre_feedforward_layernorm.weight", vec![8]),
                ("post_feedforward_layernorm.weight", vec![8]),
                ("self_attn.q_norm.weight", vec![512]),
                ("self_attn.k_norm.weight", vec![512]),
                ("layer_scalar", vec![1]),
                ("self_attn.q_proj.weight", vec![16 * 512, 8]),
                ("self_attn.k_proj.weight", vec![512, 8]),
                ("self_attn.o_proj.weight", vec![8, 16 * 512]),
                ("mlp.gate_proj.weight", vec![16, 8]),
                ("mlp.up_proj.weight", vec![16, 8]),
                ("mlp.down_proj.weight", vec![8, 16]),
            ] {
                specs.push((format!("layers.{i}.{suffix}"), shape));
            }
        }
        specs
            .into_iter()
            .map(|(key, shape)| {
                let arr = MxArray::zeros(&shape, Some(DType::BFloat16)).unwrap();
                (key, arr)
            })
            .collect()
    }

    /// Write the v1-mini checkpoint (config + zero-filled bf16 tensors) to a
    /// fresh temp dir; returns `(dir, checkpoint_byte_total)`.
    fn write_v1_mini_checkpoint() -> (std::path::PathBuf, u64) {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gemma4_dspark_v1_mini_checkpoint_{}_{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).expect("create temp checkpoint dir");
        fs::write(dir.join("config.json"), V1_MINI_CONFIG_JSON).expect("write config.json");
        let mut tensors = synthetic_v1_mini_tensors();
        let total: u64 = tensors.values().map(|t| t.nbytes() as u64).sum();
        assert!(total > 0, "the mini checkpoint must have nonzero bytes");
        mlx_core::utils::safetensors::save_safetensors(
            dir.join("model.safetensors"),
            &mut tensors,
            None,
        )
        .expect("write model.safetensors");
        (dir, total)
    }

    /// `load_draft_model` must report the checkpoint's exact total tensor
    /// bytes (summed BEFORE `apply_weights` drains the map): the gemma4
    /// loader folds this into the weight-byte total it registers with the
    /// cache-limit coordinator, so a silent 0 would over-grant cache by
    /// the draft's full resident size (~GBs of bf16 on the real draft).
    #[test]
    fn load_draft_model_reports_checkpoint_weight_bytes() {
        let (dir, expected) = write_v1_mini_checkpoint();
        let model = load_draft_model(&dir, 8, 16, 4).expect("mini v1 checkpoint must load");
        assert_eq!(
            model.weight_bytes(),
            expected,
            "weight_bytes must equal the exact checkpoint tensor byte total"
        );
        // A placeholder-weight model (no checkpoint) reports 0.
        assert_eq!(
            DsparkDraftModel::new(tiny_config()).unwrap().weight_bytes(),
            0
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// The loader's post-load materialization pass must cover EVERY
    /// checkpoint tensor: `collect_weight_arrays` yields exactly the v1
    /// contract's 74 tensors and their byte total equals `weight_bytes`
    /// (i.e. nothing the checkpoint shipped stays behind as a lazy mmap
    /// reference the first speculative forward would page-fault in). Also
    /// exercises the `materialize_weights` pass itself over the collected
    /// handles — the exact call the gemma4 loader makes after
    /// `load_draft_model`.
    #[test]
    fn collect_weight_arrays_covers_every_checkpoint_tensor() {
        let (dir, checkpoint_bytes) = write_v1_mini_checkpoint();
        let model = load_draft_model(&dir, 8, 16, 4).expect("mini v1 checkpoint must load");

        let arrays = model.collect_weight_arrays();
        assert_eq!(
            arrays.len(),
            74,
            "v1 contract: 9 top-level + 13 x {} layers",
            DSPARK_NUM_LAYERS
        );
        let total: u64 = arrays.iter().map(|a| a.nbytes() as u64).sum();
        assert_eq!(
            total, checkpoint_bytes,
            "collected arrays must cover every checkpoint byte (a gap here \
             means the loader's materialization pass leaves lazy mmap refs)"
        );

        let refs: Vec<&MxArray> = arrays.iter().collect();
        mlx_core::array::memory::materialize_weights(&refs)
            .expect("the loader's materialization pass must succeed on the collected handles");
        let _ = fs::remove_dir_all(&dir);
    }

    // ── Context cache invariants ───────────────────────────────────────

    #[test]
    fn context_cache_split_appends_match_single_shot() {
        let model = DsparkDraftModel::new(tiny_config()).unwrap();
        let h1 = rand_array(&[1, 3, 8]);
        let h2 = rand_array(&[1, 2, 8]);
        let h_full = MxArray::concatenate(&h1, &h2, 1).unwrap();

        let mut split = DsparkContextCache::new(model.num_layers());
        split.append(&model, &h1, 0).unwrap();
        assert_eq!(split.len(), 3);
        split.append(&model, &h2, 3).unwrap();
        assert_eq!(split.len(), 5);

        let mut single = DsparkContextCache::new(model.num_layers());
        single.append(&model, &h_full, 0).unwrap();
        assert_eq!(single.len(), 5);

        for layer in 0..model.num_layers() {
            let (k_split, v_split) = split.layer_kv(layer).unwrap().unwrap();
            let (k_single, v_single) = single.layer_kv(layer).unwrap().unwrap();
            assert_eq!(k_split.shape().unwrap().to_vec(), vec![1, 1, 5, 4]);
            assert_eq!(k_single.shape().unwrap().to_vec(), vec![1, 1, 5, 4]);
            let (ks, kf) = (to_vec_f32(&k_split), to_vec_f32(&k_single));
            let (vs, vf) = (to_vec_f32(&v_split), to_vec_f32(&v_single));
            for (i, (a, b)) in ks.iter().zip(kf.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "layer {layer} K[{i}]: split={a} single={b}"
                );
            }
            for (i, (a, b)) in vs.iter().zip(vf.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "layer {layer} V[{i}]: split={a} single={b}"
                );
            }
        }

        // Negative control: appending h2 at the WRONG base position must
        // produce different roped K rows (proves rope actually keys off
        // base_pos rather than the parity above holding vacuously).
        let mut wrong = DsparkContextCache::new(model.num_layers());
        wrong.append(&model, &h1, 0).unwrap();
        wrong.append(&model, &h2, 0).unwrap();
        let (k_wrong, _) = wrong.layer_kv(0).unwrap().unwrap();
        let (k_single, _) = single.layer_kv(0).unwrap().unwrap();
        let (kw, kf) = (to_vec_f32(&k_wrong), to_vec_f32(&k_single));
        let tail_differs = kw[3 * 4..]
            .iter()
            .zip(kf[3 * 4..].iter())
            .any(|(a, b)| (a - b).abs() > 1e-6);
        assert!(
            tail_differs,
            "K rows appended at base_pos=0 must differ from rows roped at base_pos=3"
        );

        // trim() passthrough restores length; reset() empties.
        split.trim(3);
        assert_eq!(split.len(), 3);
        let (k_trimmed, _) = split.layer_kv(0).unwrap().unwrap();
        assert_eq!(k_trimmed.shape().unwrap().to_vec(), vec![1, 1, 3, 4]);
        split.reset();
        assert_eq!(split.len(), 0);
        assert!(split.is_empty());
        assert!(split.layer_kv(0).unwrap().is_none());
    }

    // ── forward_block ──────────────────────────────────────────────────

    #[test]
    fn forward_block_shapes_finite_softcapped_and_non_causal() {
        let model = DsparkDraftModel::new(tiny_config()).unwrap();
        let tapped = vec![rand_array(&[1, 4, 8]), rand_array(&[1, 4, 8])];
        let h_ctx = model.fuse_context(&tapped).unwrap();
        assert_eq!(h_ctx.shape().unwrap().to_vec(), vec![1, 4, 8]);

        let mut ctx = DsparkContextCache::new(model.num_layers());
        ctx.append(&model, &h_ctx, 0).unwrap();

        let block_ids = MxArray::from_int32(&[7, 4, 4], &[1, 3]).unwrap();
        let (hidden, logits) = model.forward_block(&block_ids, 4, &ctx).unwrap();
        assert_eq!(hidden.shape().unwrap().to_vec(), vec![1, 3, 8]);
        assert_eq!(logits.shape().unwrap().to_vec(), vec![1, 3, 16]);
        assert!(!hidden.has_nan_or_inf().unwrap(), "hidden must be finite");
        assert!(!logits.has_nan_or_inf().unwrap(), "logits must be finite");

        // Softcap bound: tanh(x/30)*30 keeps every logit within ±30.
        for (i, v) in to_vec_f32(&logits).iter().enumerate() {
            assert!(v.abs() <= 30.0 + 1e-3, "logit[{i}]={v} exceeds softcap");
        }

        // Non-causality: changing the LAST block token must change the FIRST
        // position's hidden state (mask is None over ctx + block).
        let block_ids_alt = MxArray::from_int32(&[7, 4, 9], &[1, 3]).unwrap();
        let (hidden_alt, _) = model.forward_block(&block_ids_alt, 4, &ctx).unwrap();
        let first = &to_vec_f32(&hidden)[..8];
        let first_alt = &to_vec_f32(&hidden_alt)[..8];
        assert!(
            first
                .iter()
                .zip(first_alt.iter())
                .any(|(a, b)| (a - b).abs() > 1e-6),
            "changing a later block token must affect an earlier position (non-causal attention)"
        );

        // An empty context cache is also a valid forward (block-only attention).
        let empty_ctx = DsparkContextCache::new(model.num_layers());
        let (hidden_empty, logits_empty) = model.forward_block(&block_ids, 0, &empty_ctx).unwrap();
        assert_eq!(hidden_empty.shape().unwrap().to_vec(), vec![1, 3, 8]);
        assert!(!logits_empty.has_nan_or_inf().unwrap());
    }

    // ── Sequential block sampling ──────────────────────────────────────

    /// Markov fixture for the sequential sampler: w1[t] = [t, 0],
    /// w2[v] = [v % 2, 0] -> correction[v] = (v % 2) * prev. Base logits are
    /// crafted so greedy argmax picks 5 -> 7 -> 2, where step 1 only picks 7
    /// if prev correctly chained to the just-sampled 5 (an un-chained prev=3
    /// would pick 8 instead).
    fn chained_markov_model() -> (DsparkDraftModel, MxArray) {
        let mut model = DsparkDraftModel::new(tiny_config()).unwrap();
        let mut w1_data = Vec::new();
        for t in 0..16 {
            w1_data.push(t as f32);
            w1_data.push(0.0f32);
        }
        let mut w2_data = Vec::new();
        for v in 0..16 {
            w2_data.push((v % 2) as f32);
            w2_data.push(0.0f32);
        }
        model.markov_w1 = MxArray::from_float32(&w1_data, &[16, 2]).unwrap();
        model.markov_w2 = MxArray::from_float32(&w2_data, &[16, 2]).unwrap();

        let mut base = vec![0f32; 3 * 16];
        base[5] = 2.5; // step 0: 2.5 + 3 (odd corr, prev=3) = 5.5 beats 6 at 4.0
        base[6] = 4.0;
        base[16 + 8] = 6.0; // step 1: 7 at 2.0 + 5 = 7.0 beats 8 at 6.0 IF prev==5
        base[16 + 7] = 2.0;
        base[2 * 16 + 2] = 8.0; // step 2: even 2 at 8.0 beats odd corr 7.0
        let base_logits = MxArray::from_float32(&base, &[1, 3, 16]).unwrap();
        (model, base_logits)
    }

    #[test]
    fn sample_block_sequential_greedy_chains_prev_token() {
        let (model, base_logits) = chained_markov_model();
        let cfg = SamplingConfig {
            temperature: Some(0.0),
            top_k: Some(0),
            top_p: Some(1.0),
            min_p: Some(0.0),
        };
        let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(7);
        let (tokens, dists) = model
            .sample_block_sequential(&base_logits, 3, 3, &cfg, &mut rng)
            .unwrap();
        assert_eq!(tokens, vec![5, 7, 2]);
        assert!(dists.is_empty(), "greedy sampling returns no distributions");
    }

    #[test]
    fn sample_block_sequential_stochastic_returns_distributions() {
        let (model, base_logits) = chained_markov_model();
        let cfg = SamplingConfig {
            temperature: Some(1.0),
            top_k: Some(0),
            top_p: Some(1.0),
            min_p: Some(0.0),
        };
        let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(42);
        let (tokens, dists) = model
            .sample_block_sequential(&base_logits, 3, 3, &cfg, &mut rng)
            .unwrap();
        assert_eq!(tokens.len(), 3);
        assert_eq!(dists.len(), 3, "one f32 distribution row per position");
        for (k, dist) in dists.iter().enumerate() {
            assert_eq!(dist.shape().unwrap().to_vec(), vec![16]);
            assert!(matches!(dist.dtype().unwrap(), DType::Float32));
            let probs = to_vec_f32(dist);
            let total: f32 = probs.iter().sum();
            assert!(
                (total - 1.0).abs() < 1e-4,
                "position {k} distribution sums to {total}"
            );
            let token = tokens[k];
            assert!((0..16).contains(&token), "token {token} out of range");
            assert!(
                probs[token as usize] > 0.0,
                "position {k}: sampled token {token} must have positive probability"
            );
        }
    }

    /// The greedy/sampled switch must follow the ENGINE predicate
    /// (`sampling::is_greedy_temperature`, f32 `<= 1e-6`), not the DeepSpec
    /// reference threshold (`< 1e-5`): a temperature in (1e-6, 1e-5) is
    /// SAMPLED to the engine's accept loop, which then requires one proposal
    /// distribution per drafted token — an empty `dists` there would
    /// hard-error the sampled accept path.
    #[test]
    fn sample_block_sequential_greedy_predicate_matches_engine() {
        let (model, base_logits) = chained_markov_model();
        let temp = 5e-6f64;
        assert!(
            !sampling::is_greedy_temperature(temp),
            "fixture temperature must be sampled per the engine predicate"
        );
        let cfg = SamplingConfig {
            temperature: Some(temp),
            top_k: Some(0),
            top_p: Some(1.0),
            min_p: Some(0.0),
        };
        let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(7);
        let (tokens, dists) = model
            .sample_block_sequential(&base_logits, 3, 3, &cfg, &mut rng)
            .unwrap();
        assert_eq!(tokens.len(), 3);
        assert_eq!(
            dists.len(),
            3,
            "engine-sampled temperature must ship one proposal distribution per token"
        );
    }

    #[test]
    fn sample_block_sequential_rejects_oversized_len() {
        let (model, base_logits) = chained_markov_model();
        let cfg = SamplingConfig {
            temperature: Some(0.0),
            top_k: Some(0),
            top_p: Some(1.0),
            min_p: Some(0.0),
        };
        let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(7);
        let err = match model.sample_block_sequential(&base_logits, 3, 4, &cfg, &mut rng) {
            Ok(_) => panic!("len beyond the block must be rejected"),
            Err(err) => err,
        };
        assert!(err.reason.contains("exceeds"), "got: {}", err.reason);
    }

    // ── Confidence head ────────────────────────────────────────────────

    /// With proj weight zero except a 1.0 on the LAST markov-embedding
    /// feature and w1[t] = [t, 1], every position's keep-prob is
    /// sigmoid(1) regardless of the hidden state.
    #[test]
    fn confidence_keep_probs_uses_prev_token_embeddings() {
        let mut model = DsparkDraftModel::new(tiny_config()).unwrap();
        let mut w1_data = Vec::new();
        for t in 0..16 {
            w1_data.push(t as f32);
            w1_data.push(1.0f32);
        }
        model.markov_w1 = MxArray::from_float32(&w1_data, &[16, 2]).unwrap();
        let mut proj_w = vec![0f32; 10];
        proj_w[9] = 1.0;
        let w = MxArray::from_float32(&proj_w, &[1, 10]).unwrap();
        let b = MxArray::from_float32(&[0.0], &[1]).unwrap();
        model.confidence_proj = Some(Linear::from_weights(&w, Some(&b)).unwrap());

        let block_hidden = rand_array(&[1, 3, 8]);
        let probs = model
            .confidence_keep_probs(&block_hidden, &[3, 5, 7])
            .unwrap();
        assert_eq!(probs.len(), 3);
        let expected = 1.0 / (1.0 + (-1.0f32).exp());
        for (k, p) in probs.iter().enumerate() {
            assert!(
                (p - expected).abs() < 1e-4,
                "position {k}: got {p}, expected sigmoid(1)={expected}"
            );
        }

        let err = model
            .confidence_keep_probs(&block_hidden, &[3, 5])
            .expect_err("prev token count mismatch must be rejected");
        assert!(err.reason.contains("prev tokens"), "got: {}", err.reason);
    }

    // ── Real checkpoint (gated) ────────────────────────────────────────

    /// Full-size load + forward over the real bf16 draft checkpoint.
    /// Loader success implies all 74 tensors mapped (the completeness gate
    /// rejects any missing/unexpected key).
    #[test]
    #[ignore = "requires a local DSpark draft checkpoint; set MLX_TEST_GEMMA4_DSPARK_PATH and run with --ignored"]
    fn real_checkpoint_loads_and_forwards() {
        let Ok(dir) = std::env::var("MLX_TEST_GEMMA4_DSPARK_PATH") else {
            eprintln!("skipping: MLX_TEST_GEMMA4_DSPARK_PATH not set");
            return;
        };
        let model = load_draft_model(Path::new(&dir), 3840, 262144, 48)
            .expect("real draft checkpoint must load with all 74 tensors mapped");
        assert_eq!(model.num_layers(), 5);
        assert_eq!(model.config.block_size, 7);

        // fuse_context accepts 5 x [1, 4, 3840] bf16 tapped hiddens.
        let tapped: Vec<MxArray> = (0..5)
            .map(|_| {
                MxArray::random_uniform(&[1, 4, 3840], -1.0, 1.0, None)
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap()
            })
            .collect();
        let h_ctx = model.fuse_context(&tapped).expect("fuse_context");
        assert_eq!(h_ctx.shape().unwrap().to_vec(), vec![1, 4, 3840]);

        let mut ctx = DsparkContextCache::new(model.num_layers());
        ctx.append(&model, &h_ctx, 0).expect("context append");
        assert_eq!(ctx.len(), 4);

        // Anchor token + 6 mask tokens at positions 4..11.
        let block_ids = MxArray::from_int32(&[2, 4, 4, 4, 4, 4, 4], &[1, 7]).unwrap();
        let (hidden, logits) = model
            .forward_block(&block_ids, 4, &ctx)
            .expect("forward_block");
        assert_eq!(hidden.shape().unwrap().to_vec(), vec![1, 7, 3840]);
        assert_eq!(logits.shape().unwrap().to_vec(), vec![1, 7, 262144]);
        assert!(!hidden.has_nan_or_inf().unwrap(), "hidden must be finite");
        assert!(!logits.has_nan_or_inf().unwrap(), "logits must be finite");

        // Greedy block sampling + confidence over the drafted block.
        let cfg = SamplingConfig {
            temperature: Some(0.0),
            top_k: Some(0),
            top_p: Some(1.0),
            min_p: Some(0.0),
        };
        let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(0);
        let (tokens, dists) = model
            .sample_block_sequential(&logits, 2, 7, &cfg, &mut rng)
            .expect("sample_block_sequential");
        assert_eq!(tokens.len(), 7);
        assert!(dists.is_empty());
        let mut prev_tokens = vec![2i32];
        prev_tokens.extend_from_slice(&tokens[..6]);
        let probs = model
            .confidence_keep_probs(&hidden, &prev_tokens)
            .expect("confidence_keep_probs");
        assert_eq!(probs.len(), 7);
        assert!(
            probs
                .iter()
                .all(|p| (0.0..=1.0).contains(p) && p.is_finite())
        );
    }
}
