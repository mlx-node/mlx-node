mod tests {
    use std::collections::HashMap;
    use std::fs;
    use std::path::Path;

    use mlx_core::array::{DType, MxArray};
    use mlx_core::models::gemma4::assistant::*;
    use mlx_core::models::gemma4::config::Gemma4Config;
    use serde_json::json;

    // ── Config guard rails ─────────────────────────────────────────────

    /// Serialize a valid draft config JSON matching the real
    /// google/gemma-4-12B-it-assistant checkpoint, with per-test overrides
    /// applied by string replacement on distinct sub-strings. `layer_types`
    /// is kept on one line so the whole array is a replaceable unit
    /// (`"sliding_attention"` alone also matches a rope_parameters key).
    fn base_config_json() -> String {
        r#"{
            "architectures": ["Gemma4UnifiedAssistantForCausalLM"],
            "model_type": "gemma4_unified_assistant",
            "backbone_hidden_size": 3840,
            "use_ordered_embeddings": false,
            "tie_word_embeddings": true,
            "num_centroids": 2048,
            "text_config": {
                "hidden_size": 1024,
                "intermediate_size": 8192,
                "num_hidden_layers": 4,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "num_global_key_value_heads": 1,
                "head_dim": 256,
                "global_head_dim": 512,
                "attention_k_eq_v": true,
                "sliding_window": 1024,
                "rms_norm_eps": 1e-06,
                "vocab_size": 262144,
                "final_logit_softcapping": null,
                "num_kv_shared_layers": 4,
                "rope_parameters": {
                    "full_attention": {
                        "partial_rotary_factor": 0.25,
                        "rope_theta": 1000000.0,
                        "rope_type": "proportional"
                    },
                    "sliding_attention": {
                        "rope_theta": 10000.0,
                        "rope_type": "default"
                    }
                }
            }
        }"#
        .to_string()
    }

    fn parse(json: &str) -> AssistantConfig {
        serde_json::from_str(json).expect("test config JSON must parse")
    }

    /// Gemma-4-12B target geometry (the fields `validate` reads).
    fn target_12b_value() -> serde_json::Value {
        json!({
            "vocab_size": 262144,
            "hidden_size": 3840,
            "num_hidden_layers": 48,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 256,
            "intermediate_size": 15360,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true,
            "max_position_embeddings": 131072,
            "sliding_window": 1024,
            "global_head_dim": 512,
            "global_num_key_value_heads": 1,
            "attention_k_eq_v": true,
            "rope_theta": 1000000.0,
            "rope_local_base_freq": 10000.0,
            "partial_rotary_factor": 0.25,
            "eos_token_ids": []
        })
    }

    fn target_12b() -> Gemma4Config {
        serde_json::from_value(target_12b_value()).expect("target config must deserialize")
    }

    fn expect_err(cfg: &AssistantConfig, target: &Gemma4Config, needle: &str) -> String {
        let err = cfg.validate(target).expect_err("config must be rejected");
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
        cfg.validate(&target_12b())
            .expect("real checkpoint config must validate");
    }

    #[test]
    fn dense_assistant_model_type_accepted() {
        let json = base_config_json().replace("gemma4_unified_assistant", "gemma4_assistant");
        parse(&json)
            .validate(&target_12b())
            .expect("gemma4_assistant must also validate");
    }

    #[test]
    fn wrong_model_type_rejected() {
        let json = base_config_json().replace("gemma4_unified_assistant", "gemma4_text");
        expect_err(&parse(&json), &target_12b(), "model_type");
    }

    #[test]
    fn ordered_embeddings_rejected() {
        let json = base_config_json().replace(
            "\"use_ordered_embeddings\": false",
            "\"use_ordered_embeddings\": true",
        );
        expect_err(
            &parse(&json),
            &target_12b(),
            "ordered/centroid masked-embedding assistant heads (E2B/E4B) are not yet supported",
        );
    }

    #[test]
    fn backbone_hidden_size_mismatch_rejected() {
        let json = base_config_json().replace(
            "\"backbone_hidden_size\": 3840",
            "\"backbone_hidden_size\": 2816",
        );
        let reason = expect_err(&parse(&json), &target_12b(), "backbone_hidden_size");
        assert!(reason.contains("2816"), "got: {reason}");
        assert!(reason.contains("3840"), "got: {reason}");
    }

    #[test]
    fn vocab_size_mismatch_rejected() {
        let json = base_config_json().replace("\"vocab_size\": 262144", "\"vocab_size\": 151936");
        expect_err(&parse(&json), &target_12b(), "vocab_size");
    }

    #[test]
    fn layer_types_length_mismatch_rejected() {
        let json = base_config_json().replace(
            "[\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", \"full_attention\"]",
            "[\"sliding_attention\", \"sliding_attention\", \"full_attention\"]",
        );
        expect_err(&parse(&json), &target_12b(), "layer_types has 3 entries");
    }

    #[test]
    fn unknown_layer_type_rejected() {
        let json = base_config_json().replace(
            "[\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", \"full_attention\"]",
            "[\"sliding_attention\", \"sliding_attention\", \"cross_attention\", \"full_attention\"]",
        );
        expect_err(&parse(&json), &target_12b(), "unrecognized layer_types");
    }

    #[test]
    fn missing_full_attention_layer_rejected() {
        let json = base_config_json().replace(
            "[\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", \"full_attention\"]",
            "[\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", \"sliding_attention\"]",
        );
        expect_err(&parse(&json), &target_12b(), "at least one full_attention");
    }

    #[test]
    fn missing_sliding_attention_layer_rejected() {
        let json = base_config_json().replace(
            "[\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", \"full_attention\"]",
            "[\"full_attention\", \"full_attention\", \"full_attention\", \"full_attention\"]",
        );
        expect_err(
            &parse(&json),
            &target_12b(),
            "at least one sliding_attention",
        );
    }

    #[test]
    fn head_dim_mismatch_rejected() {
        let json = base_config_json().replace("\"head_dim\": 256", "\"head_dim\": 128");
        let reason = expect_err(&parse(&json), &target_12b(), "draft head_dim=128");
        assert!(reason.contains("256"), "got: {reason}");
    }

    #[test]
    fn global_head_dim_mismatch_rejected() {
        let json =
            base_config_json().replace("\"global_head_dim\": 512", "\"global_head_dim\": 256");
        expect_err(&parse(&json), &target_12b(), "global_head_dim=256");
    }

    #[test]
    fn sliding_kv_heads_mismatch_rejected() {
        let json =
            base_config_json().replace("\"num_key_value_heads\": 8", "\"num_key_value_heads\": 4");
        expect_err(&parse(&json), &target_12b(), "num_key_value_heads=4");
    }

    #[test]
    fn full_kv_heads_mismatch_rejected() {
        let json = base_config_json().replace(
            "\"num_global_key_value_heads\": 1",
            "\"num_global_key_value_heads\": 2",
        );
        expect_err(&parse(&json), &target_12b(), "num_global_key_value_heads=2");
    }

    #[test]
    fn attention_k_eq_v_mismatch_rejected() {
        // Target keeps attention_k_eq_v=true, so its full-attention KV heads
        // stay at global_num_key_value_heads=1 and the k_eq_v arm is the
        // first to fire.
        let json =
            base_config_json().replace("\"attention_k_eq_v\": true", "\"attention_k_eq_v\": false");
        expect_err(&parse(&json), &target_12b(), "attention_k_eq_v");
    }

    #[test]
    fn heads_not_divisible_by_sliding_kv_heads_rejected() {
        // 6 query heads over the (matching) 8 sliding KV heads.
        let json =
            base_config_json().replace("\"num_attention_heads\": 16", "\"num_attention_heads\": 6");
        let reason = expect_err(&parse(&json), &target_12b(), "not divisible");
        assert!(reason.contains(SLIDING_ATTENTION), "got: {reason}");
    }

    #[test]
    fn heads_not_divisible_by_full_kv_heads_rejected() {
        // Both sides agree on 3 full-attention KV heads (16 % 3 != 0);
        // sliding stays at 8 (16 % 8 == 0) so only the full arm fires.
        let mut target_value = target_12b_value();
        target_value["global_num_key_value_heads"] = json!(3);
        let target: Gemma4Config =
            serde_json::from_value(target_value).expect("target config must deserialize");
        let json = base_config_json().replace(
            "\"num_global_key_value_heads\": 1",
            "\"num_global_key_value_heads\": 3",
        );
        let reason = expect_err(&parse(&json), &target, "not divisible");
        assert!(reason.contains(FULL_ATTENTION), "got: {reason}");
    }

    #[test]
    fn full_rope_type_rejected() {
        let json = base_config_json().replace(
            "\"rope_type\": \"proportional\"",
            "\"rope_type\": \"linear\"",
        );
        expect_err(&parse(&json), &target_12b(), "proportional");
    }

    #[test]
    fn sliding_rope_type_rejected() {
        let json =
            base_config_json().replace("\"rope_type\": \"default\"", "\"rope_type\": \"yarn\"");
        expect_err(&parse(&json), &target_12b(), "default");
    }

    #[test]
    fn full_rope_theta_mismatch_rejected() {
        let json =
            base_config_json().replace("\"rope_theta\": 1000000.0", "\"rope_theta\": 500000.0");
        expect_err(&parse(&json), &target_12b(), "full_attention rope_theta");
    }

    #[test]
    fn sliding_rope_theta_mismatch_rejected() {
        let json = base_config_json().replace("\"rope_theta\": 10000.0", "\"rope_theta\": 20000.0");
        expect_err(&parse(&json), &target_12b(), "sliding_attention rope_theta");
    }

    #[test]
    fn partial_rotary_factor_mismatch_rejected() {
        let json = base_config_json().replace(
            "\"partial_rotary_factor\": 0.25",
            "\"partial_rotary_factor\": 0.5",
        );
        expect_err(&parse(&json), &target_12b(), "partial_rotary_factor");
    }

    #[test]
    fn sliding_window_mismatch_rejected() {
        let json =
            base_config_json().replace("\"sliding_window\": 1024", "\"sliding_window\": 512");
        expect_err(&parse(&json), &target_12b(), "sliding_window");
    }

    #[test]
    fn nonpositive_softcap_rejected() {
        let json = base_config_json().replace(
            "\"final_logit_softcapping\": null",
            "\"final_logit_softcapping\": -3.0",
        );
        expect_err(&parse(&json), &target_12b(), "final_logit_softcapping");
        let json = base_config_json().replace(
            "\"final_logit_softcapping\": null",
            "\"final_logit_softcapping\": 0.0",
        );
        expect_err(&parse(&json), &target_12b(), "final_logit_softcapping");
    }

    /// Draft-local dimension sanity must fire BEFORE any target-compat arm:
    /// zero/negative or out-of-bound geometry would otherwise reach the
    /// `as u32`/`as i32`/`as usize` casts in module construction and wrap
    /// into absurd allocations.
    #[test]
    fn negative_hidden_size_rejected() {
        let json = base_config_json().replace("\"hidden_size\": 1024", "\"hidden_size\": -1024");
        expect_err(
            &parse(&json),
            &target_12b(),
            "hidden_size=-1024 must be positive",
        );
    }

    #[test]
    fn zero_intermediate_size_rejected() {
        let json =
            base_config_json().replace("\"intermediate_size\": 8192", "\"intermediate_size\": 0");
        expect_err(
            &parse(&json),
            &target_12b(),
            "intermediate_size=0 must be positive",
        );
    }

    #[test]
    fn zero_num_hidden_layers_rejected() {
        let json =
            base_config_json().replace("\"num_hidden_layers\": 4", "\"num_hidden_layers\": 0");
        expect_err(
            &parse(&json),
            &target_12b(),
            "num_hidden_layers=0 must be at least 1",
        );
    }

    #[test]
    fn negative_head_dim_rejected() {
        let json = base_config_json().replace("\"head_dim\": 256", "\"head_dim\": -256");
        expect_err(
            &parse(&json),
            &target_12b(),
            "head_dim=-256 must be positive",
        );
    }

    #[test]
    fn negative_num_attention_heads_rejected() {
        // -16 % 8 == 0, so the existing divisibility arm alone would let a
        // negative head count through to the (num_heads * head_dim) cast.
        let json = base_config_json().replace(
            "\"num_attention_heads\": 16",
            "\"num_attention_heads\": -16",
        );
        expect_err(
            &parse(&json),
            &target_12b(),
            "num_attention_heads=-16 must be positive",
        );
    }

    #[test]
    fn nonpositive_rms_norm_eps_rejected() {
        let json = base_config_json().replace("\"rms_norm_eps\": 1e-06", "\"rms_norm_eps\": 0.0");
        expect_err(
            &parse(&json),
            &target_12b(),
            "rms_norm_eps=0 must be positive",
        );
    }

    /// POSITIVE out-of-range dimensions must be rejected too: without the
    /// upper bound they reach the wrapping `as u32`/`as i32` casts (and the
    /// placeholder allocations) in module construction.
    #[test]
    fn oversized_hidden_size_rejected() {
        let json = base_config_json().replace("\"hidden_size\": 1024", "\"hidden_size\": 17000000");
        expect_err(
            &parse(&json),
            &target_12b(),
            "hidden_size=17000000 exceeds sane bound",
        );
    }

    #[test]
    fn oversized_intermediate_size_rejected() {
        // 2^40: positive, so the positivity arm alone would wave it through
        // to the wrapping `as u32` cast in GemmaMLP construction.
        let json = base_config_json().replace(
            "\"intermediate_size\": 8192",
            "\"intermediate_size\": 1099511627776",
        );
        expect_err(
            &parse(&json),
            &target_12b(),
            "intermediate_size=1099511627776 exceeds sane bound",
        );
    }

    #[test]
    fn oversized_attention_width_product_rejected() {
        // Each factor is individually within ASSISTANT_MAX_DIM, but the q/o
        // projection width num_attention_heads * head_dim = 2^25 exceeds it.
        let json = base_config_json()
            .replace(
                "\"num_attention_heads\": 16",
                "\"num_attention_heads\": 16384",
            )
            .replace("\"head_dim\": 256", "\"head_dim\": 2048");
        expect_err(&parse(&json), &target_12b(), "num_attention_heads*head_dim");
    }

    // ── Tiny-model fixtures ────────────────────────────────────────────

    /// Sized-down draft config exercising the same code paths as the real
    /// assistant: one sliding + one full layer, 2 heads over head_dim 4 / 8,
    /// 1 KV head each, live partial rotation on the full layer. A raw `&str`
    /// so the checkpoint-dir tests can write it verbatim as `config.json`;
    /// `layer_types` stays on one line for string-replacement overrides.
    const TINY_DRAFT_JSON: &str = r#"{
                "architectures": ["Gemma4UnifiedAssistantForCausalLM"],
                "model_type": "gemma4_unified_assistant",
                "backbone_hidden_size": 8,
                "use_ordered_embeddings": false,
                "tie_word_embeddings": true,
                "text_config": {
                    "hidden_size": 4,
                    "intermediate_size": 8,
                    "num_hidden_layers": 2,
                    "layer_types": ["sliding_attention", "full_attention"],
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "num_global_key_value_heads": 1,
                    "head_dim": 4,
                    "global_head_dim": 8,
                    "attention_k_eq_v": true,
                    "sliding_window": 4,
                    "rms_norm_eps": 1e-6,
                    "vocab_size": 16,
                    "final_logit_softcapping": null,
                    "rope_parameters": {
                        "full_attention": {
                            "partial_rotary_factor": 0.25,
                            "rope_theta": 1000000.0,
                            "rope_type": "proportional"
                        },
                        "sliding_attention": {
                            "rope_theta": 10000.0,
                            "rope_type": "default"
                        }
                    }
                }
            }"#;

    fn tiny_draft_config() -> AssistantConfig {
        parse(TINY_DRAFT_JSON)
    }

    /// Target geometry the tiny draft pairs with (hidden 8, vocab 16,
    /// head_dim 4 / global 8, one KV head per type, window 4).
    fn tiny_target() -> Gemma4Config {
        serde_json::from_value(json!({
            "vocab_size": 16,
            "hidden_size": 8,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "intermediate_size": 16,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true,
            "max_position_embeddings": 128,
            "sliding_window": 4,
            "layer_types": [
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention"
            ],
            "global_head_dim": 8,
            "global_num_key_value_heads": 1,
            "attention_k_eq_v": true,
            "rope_theta": 1000000.0,
            "rope_local_base_freq": 10000.0,
            "partial_rotary_factor": 0.25,
            "use_block_paged_cache": false,
            "eos_token_ids": []
        }))
        .expect("tiny target config must deserialize")
    }

    /// The tiny fixtures must be a VALID pair — everything downstream
    /// assumes it.
    #[test]
    fn tiny_fixture_pair_validates() {
        tiny_draft_config()
            .validate(&tiny_target())
            .expect("tiny draft/target pair must validate");
    }

    fn tiny_model() -> AssistantDraftModel {
        AssistantDraftModel::new(tiny_draft_config()).expect("tiny model must build")
    }

    fn rand_array(shape: &[i64]) -> MxArray {
        MxArray::random_uniform(shape, -1.0, 1.0, None).unwrap()
    }

    /// Random target K/V pairs at the tiny geometry: sliding `[1, 1, s, 4]`,
    /// full `[1, 1, s, 8]`.
    fn tiny_shared_kv(s: i64) -> AssistantSharedKv {
        AssistantSharedKv {
            sliding: (rand_array(&[1, 1, s, 4]), rand_array(&[1, 1, s, 4])),
            full: (rand_array(&[1, 1, s, 8]), rand_array(&[1, 1, s, 8])),
        }
    }

    fn to_vec_f32(a: &MxArray) -> Vec<f32> {
        a.eval();
        a.to_float32().unwrap().to_vec()
    }

    // ── Pre/post projection order ──────────────────────────────────────

    /// `forward_step` concatenates `[token_embed, h_prev]` with token_embed
    /// FIRST. With a crafted `pre_projection = [P | 0]` (right B columns
    /// zero) the whole step is a function of token_embed only; a reversed
    /// concat would route h_prev through P and break the equality. The
    /// mirrored `[0 | P]` weight pins the complement.
    #[test]
    fn forward_step_concat_puts_token_embed_first() {
        let mut model = tiny_model();
        let mut left = vec![0f32; 4 * 16];
        for r in 0..4 {
            for c in 0..8 {
                left[r * 16 + c] = ((r * 8 + c) as f32 * 0.13).sin() + 0.1;
            }
        }
        let w = MxArray::from_float32(&left, &[4, 16]).unwrap();
        model
            .pre_projection
            .set_weight(&w, "pre_projection")
            .unwrap();

        let kv = tiny_shared_kv(3);
        let token_embed = rand_array(&[1, 1, 8]);
        let token_embed_alt = rand_array(&[1, 1, 8]);
        let h_prev_a = rand_array(&[1, 1, 8]);
        let h_prev_b = rand_array(&[1, 1, 8]);

        let out_a = model.forward_step(&token_embed, &h_prev_a, &kv, 3).unwrap();
        assert_eq!(out_a.logits.shape().unwrap().to_vec(), vec![1, 1, 16]);
        assert_eq!(out_a.h_prev_next.shape().unwrap().to_vec(), vec![1, 1, 8]);

        let out_b = model.forward_step(&token_embed, &h_prev_b, &kv, 3).unwrap();
        assert_eq!(
            to_vec_f32(&out_a.logits),
            to_vec_f32(&out_b.logits),
            "with the h_prev columns zeroed, changing h_prev must not reach the logits"
        );
        assert_eq!(
            to_vec_f32(&out_a.h_prev_next),
            to_vec_f32(&out_b.h_prev_next),
            "with the h_prev columns zeroed, changing h_prev must not reach h_prev_next"
        );
        let out_c = model
            .forward_step(&token_embed_alt, &h_prev_a, &kv, 3)
            .unwrap();
        assert_ne!(
            to_vec_f32(&out_a.logits),
            to_vec_f32(&out_c.logits),
            "token_embed must drive the step through the FIRST B columns"
        );

        // Mirror: [0 | P] makes the step a function of h_prev only.
        let mut right = vec![0f32; 4 * 16];
        for r in 0..4 {
            for c in 0..8 {
                right[r * 16 + 8 + c] = ((r * 8 + c) as f32 * 0.13).sin() + 0.1;
            }
        }
        let w = MxArray::from_float32(&right, &[4, 16]).unwrap();
        model
            .pre_projection
            .set_weight(&w, "pre_projection")
            .unwrap();
        let out_d = model.forward_step(&token_embed, &h_prev_a, &kv, 3).unwrap();
        let out_e = model
            .forward_step(&token_embed_alt, &h_prev_a, &kv, 3)
            .unwrap();
        assert_eq!(
            to_vec_f32(&out_d.logits),
            to_vec_f32(&out_e.logits),
            "with the token columns zeroed, changing token_embed must not reach the logits"
        );
        let out_f = model.forward_step(&token_embed, &h_prev_b, &kv, 3).unwrap();
        assert_ne!(
            to_vec_f32(&out_d.logits),
            to_vec_f32(&out_f.logits),
            "h_prev must drive the step through the LAST B columns"
        );
    }

    #[test]
    fn forward_step_rejects_wrong_input_shapes() {
        let model = tiny_model();
        let kv = tiny_shared_kv(3);
        let good = rand_array(&[1, 1, 8]);
        let bad = rand_array(&[1, 1, 4]);
        let err = match model.forward_step(&bad, &good, &kv, 0) {
            Ok(_) => panic!("wrong token_embed width must be rejected"),
            Err(err) => err,
        };
        assert!(err.reason.contains("token_embed"), "got: {}", err.reason);
        let err = match model.forward_step(&good, &bad, &kv, 0) {
            Ok(_) => panic!("wrong h_prev width must be rejected"),
            Err(err) => err,
        };
        assert!(err.reason.contains("h_prev"), "got: {}", err.reason);
    }

    /// A swapped sliding/full K/V pair must fail the attention shape guard,
    /// not silently mis-attend.
    #[test]
    fn forward_step_rejects_swapped_kv_pair() {
        let model = tiny_model();
        let kv = tiny_shared_kv(3);
        let swapped = AssistantSharedKv {
            sliding: kv.full,
            full: kv.sliding,
        };
        let err = match model.forward_step(
            &rand_array(&[1, 1, 8]),
            &rand_array(&[1, 1, 8]),
            &swapped,
            0,
        ) {
            Ok(_) => panic!("swapped K/V pair must be rejected"),
            Err(err) => err,
        };
        assert!(err.reason.contains("K/V"), "got: {}", err.reason);
    }

    // ── RoPE at a round-constant position ──────────────────────────────

    /// The draft queries are RoPE'd at a CONSTANT `q_pos` — repeated calls
    /// at the same position are bitwise identical (no per-step drift), and
    /// a shifted position changes the output. Exercised on both rope arms.
    fn assert_rope_constant_position(is_sliding: bool) {
        let config = tiny_draft_config();
        let attn = AssistantAttention::new(&config, is_sliding).expect("attention must build");
        let head_dim = if is_sliding { 4 } else { 8 };
        let x = rand_array(&[1, 1, 4]);
        let kv = (
            rand_array(&[1, 1, 5, head_dim]),
            rand_array(&[1, 1, 5, head_dim]),
        );

        let y1 = attn.forward(&x, &kv, 7).unwrap();
        assert_eq!(y1.shape().unwrap().to_vec(), vec![1, 1, 4]);
        let y2 = attn.forward(&x, &kv, 7).unwrap();
        assert_eq!(
            to_vec_f32(&y1),
            to_vec_f32(&y2),
            "same q_pos must be bitwise identical across calls"
        );
        let y3 = attn.forward(&x, &kv, 8).unwrap();
        assert_ne!(
            to_vec_f32(&y1),
            to_vec_f32(&y3),
            "q_pos must actually reach the query rope"
        );
    }

    #[test]
    fn sliding_attention_query_rope_held_constant() {
        assert_rope_constant_position(true);
    }

    #[test]
    fn full_attention_query_rope_held_constant() {
        assert_rope_constant_position(false);
    }

    // ── Logit softcap ──────────────────────────────────────────────────

    /// lm_head `[16, 4]` with `W[v][j] = 100 if j == v % 4`: the post-norm
    /// hidden has RMS 1, so some `|h_j| >= 1` and the hottest raw logit is
    /// `>= 100` — far past the 30.0 cap.
    fn install_hot_lm_head(model: &mut AssistantDraftModel) {
        let mut w = vec![0f32; 16 * 4];
        for v in 0..16 {
            w[v * 4 + (v % 4)] = 100.0;
        }
        let w = MxArray::from_float32(&w, &[16, 4]).unwrap();
        model.lm_head.set_weight(&w, "lm_head").unwrap();
    }

    #[test]
    fn softcap_bounds_logits_when_configured() {
        let json = TINY_DRAFT_JSON.replace(
            "\"final_logit_softcapping\": null",
            "\"final_logit_softcapping\": 30.0",
        );
        let mut model = AssistantDraftModel::new(parse(&json)).unwrap();
        install_hot_lm_head(&mut model);
        let kv = tiny_shared_kv(3);
        let out = model
            .forward_step(&rand_array(&[1, 1, 8]), &rand_array(&[1, 1, 8]), &kv, 2)
            .unwrap();
        let logits = to_vec_f32(&out.logits);
        for (i, v) in logits.iter().enumerate() {
            assert!(v.abs() <= 30.0 + 1e-3, "logit[{i}]={v} exceeds softcap");
        }
        assert!(
            logits.iter().any(|v| v.abs() > 25.0),
            "the cap must actually engage (raw magnitude is >= 100): {logits:?}"
        );
    }

    #[test]
    fn no_softcap_when_null() {
        let mut model = tiny_model();
        install_hot_lm_head(&mut model);
        let kv = tiny_shared_kv(3);
        let out = model
            .forward_step(&rand_array(&[1, 1, 8]), &rand_array(&[1, 1, 8]), &kv, 2)
            .unwrap();
        let logits = to_vec_f32(&out.logits);
        assert!(
            logits.iter().any(|v| v.abs() > 30.0),
            "a null softcap must leave the raw logits uncapped: {logits:?}"
        );
    }

    // ── Weight-install gate (apply_weights seam) ───────────────────────

    /// Complete bf16 tensor map matching `tiny_draft_config()`'s expected
    /// keys and shapes — the checkpoint's EXACT naming (bare projections,
    /// `model.` prefix elsewhere, `layer_scalar` without `.weight`).
    fn synthetic_tiny_tensors() -> HashMap<String, MxArray> {
        let mut specs: Vec<(String, Vec<i64>)> = vec![
            ("pre_projection.weight".into(), vec![4, 16]),
            ("post_projection.weight".into(), vec![8, 4]),
            ("model.embed_tokens.weight".into(), vec![16, 4]),
            ("model.norm.weight".into(), vec![4]),
        ];
        for (i, head_dim) in [(0i64, 4i64), (1, 8)] {
            for (suffix, shape) in [
                ("input_layernorm.weight", vec![4]),
                ("post_attention_layernorm.weight", vec![4]),
                ("pre_feedforward_layernorm.weight", vec![4]),
                ("post_feedforward_layernorm.weight", vec![4]),
                ("self_attn.q_norm.weight", vec![head_dim]),
                ("layer_scalar", vec![1]),
                ("self_attn.q_proj.weight", vec![2 * head_dim, 4]),
                ("self_attn.o_proj.weight", vec![4, 2 * head_dim]),
                ("mlp.gate_proj.weight", vec![8, 4]),
                ("mlp.up_proj.weight", vec![8, 4]),
                ("mlp.down_proj.weight", vec![4, 8]),
            ] {
                specs.push((format!("model.layers.{i}.{suffix}"), shape));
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
        let mut model = tiny_model();
        let mut tensors = synthetic_tiny_tensors();
        model.apply_weights(&mut tensors).unwrap();
        assert!(tensors.is_empty(), "all tensors must be consumed");
    }

    #[test]
    fn apply_weights_rejects_non_bf16_tensor() {
        let mut model = tiny_model();
        let mut tensors = synthetic_tiny_tensors();
        tensors.insert(
            "pre_projection.weight".to_string(),
            MxArray::zeros(&[4, 16], Some(DType::Float32)).unwrap(),
        );
        let err = model
            .apply_weights(&mut tensors)
            .expect_err("an f32 weight must be rejected");
        assert!(
            err.reason.contains("pre_projection.weight"),
            "got: {}",
            err.reason
        );
        assert!(err.reason.contains("bf16"), "got: {}", err.reason);
    }

    #[test]
    fn apply_weights_reports_missing_and_leftover_keys() {
        let mut model = tiny_model();
        let mut tensors = synthetic_tiny_tensors();
        tensors.remove("model.layers.1.mlp.up_proj.weight");
        tensors.insert(
            "model.layers.0.self_attn.k_proj.weight".to_string(),
            MxArray::zeros(&[4, 4], Some(DType::BFloat16)).unwrap(),
        );
        let err = model
            .apply_weights(&mut tensors)
            .expect_err("missing + stray keys must be rejected");
        assert!(err.reason.contains("missing"), "got: {}", err.reason);
        assert!(
            err.reason.contains("model.layers.1.mlp.up_proj.weight"),
            "got: {}",
            err.reason
        );
        assert!(err.reason.contains("unexpected"), "got: {}", err.reason);
        assert!(
            err.reason
                .contains("model.layers.0.self_attn.k_proj.weight"),
            "got: {}",
            err.reason
        );
    }

    // ── Loader + cache-limit weight accounting ─────────────────────────

    /// Write the tiny checkpoint (config + zero-filled bf16 tensors) to a
    /// fresh temp dir; returns `(dir, checkpoint_byte_total)`.
    fn write_tiny_checkpoint() -> (std::path::PathBuf, u64) {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gemma4_assistant_tiny_checkpoint_{}_{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).expect("create temp checkpoint dir");
        fs::write(dir.join("config.json"), TINY_DRAFT_JSON).expect("write config.json");
        let mut tensors = synthetic_tiny_tensors();
        let total: u64 = tensors.values().map(|t| t.nbytes() as u64).sum();
        assert!(total > 0, "the tiny checkpoint must have nonzero bytes");
        mlx_core::utils::safetensors::save_safetensors(
            dir.join("model.safetensors"),
            &mut tensors,
            None,
        )
        .expect("write model.safetensors");
        (dir, total)
    }

    /// `load_draft_model` must report the checkpoint's exact total tensor
    /// bytes (summed BEFORE `apply_weights` drains the map) — same
    /// cache-limit contract as the DSpark loader.
    #[test]
    fn load_draft_model_reports_checkpoint_weight_bytes() {
        let (dir, expected) = write_tiny_checkpoint();
        let model = load_draft_model(&dir, &tiny_target()).expect("tiny checkpoint must load");
        assert_eq!(
            model.weight_bytes(),
            expected,
            "weight_bytes must equal the exact checkpoint tensor byte total"
        );
        // A placeholder-weight model (no checkpoint) reports 0.
        assert_eq!(tiny_model().weight_bytes(), 0);
        let _ = fs::remove_dir_all(&dir);
    }

    /// The post-load materialization pass must cover EVERY checkpoint
    /// tensor: `collect_weight_arrays` yields exactly `4 + 11 * num_layers`
    /// tensors whose byte total equals `weight_bytes` (nothing the
    /// checkpoint shipped stays behind as a lazy mmap reference the first
    /// speculative forward would page-fault in). Also exercises the
    /// `materialize_weights` pass itself over the collected handles.
    #[test]
    fn collect_weight_arrays_covers_every_checkpoint_tensor() {
        let (dir, checkpoint_bytes) = write_tiny_checkpoint();
        let model = load_draft_model(&dir, &tiny_target()).expect("tiny checkpoint must load");

        let arrays = model.collect_weight_arrays();
        assert_eq!(
            arrays.len(),
            4 + 11 * model.num_layers(),
            "assistant contract: 4 top-level + 11 x {} layers",
            model.num_layers()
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

    // ── Real checkpoint (gated) ────────────────────────────────────────

    /// Full-size load + chained forward_step over the real bf16 assistant
    /// checkpoint. Loader success implies all 48 tensors mapped (the
    /// completeness gate rejects any missing/unexpected key).
    #[test]
    #[ignore = "requires a local assistant draft checkpoint; set MLX_TEST_GEMMA4_ASSISTANT_PATH and run with --ignored"]
    fn real_checkpoint_loads_and_forwards() {
        let Ok(dir) = std::env::var("MLX_TEST_GEMMA4_ASSISTANT_PATH") else {
            eprintln!("skipping: MLX_TEST_GEMMA4_ASSISTANT_PATH not set");
            return;
        };
        let target = target_12b();
        let model = load_draft_model(Path::new(&dir), &target)
            .expect("real draft checkpoint must load with all 48 tensors mapped");
        assert_eq!(model.num_layers(), 4);
        assert_eq!(model.collect_weight_arrays().len(), 48);
        assert!(model.weight_bytes() > 0);

        let rand_bf16 = |shape: &[i64]| {
            MxArray::random_uniform(shape, -1.0, 1.0, None)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap()
        };
        let kv = AssistantSharedKv {
            sliding: (rand_bf16(&[1, 8, 6, 256]), rand_bf16(&[1, 8, 6, 256])),
            full: (rand_bf16(&[1, 1, 6, 512]), rand_bf16(&[1, 1, 6, 512])),
        };
        let token_embed = rand_bf16(&[1, 1, 3840])
            .mul_scalar((3840f64).sqrt())
            .unwrap();
        let mut h_prev = rand_bf16(&[1, 1, 3840]);
        // Two chained steps at the SAME q_pos (the round-constant contract).
        for _ in 0..2 {
            let out = model
                .forward_step(&token_embed, &h_prev, &kv, 5)
                .expect("forward_step");
            assert_eq!(out.logits.shape().unwrap().to_vec(), vec![1, 1, 262144]);
            assert_eq!(out.h_prev_next.shape().unwrap().to_vec(), vec![1, 1, 3840]);
            assert!(
                !out.logits.has_nan_or_inf().unwrap(),
                "logits must be finite"
            );
            assert!(
                !out.h_prev_next.has_nan_or_inf().unwrap(),
                "h_prev_next must be finite"
            );
            h_prev = out.h_prev_next;
        }
    }
}
