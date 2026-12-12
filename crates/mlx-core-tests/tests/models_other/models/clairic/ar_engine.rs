use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use mlx_clairic::grammar::{GrammarEngine, GrammarSpec};
use mlx_clairic::profile::ClairicProfile;
use mlx_clairic::settings::SEGMENT_TOKENS;
use mlx_clairic::typed_prompt::{EncodeRecordOptions, encode_record};
use mlx_core::accelerator;
use mlx_core::array::{DType, MxArray, fail_native_call_at};
use mlx_core::models::clairic::ar_engine::{
    ArGenTask, BatchCacheState, ClairicEngine, EngineOptions, FinishReason, arm_gdn_inplace_state,
    async_eval_decode_state, batch_cost, check_selected_token_finite, cuda_async_kick_decode,
    disarm_gdn_inplace_state, shares_array_handle,
};
use mlx_core::models::clairic::head::{self, ClairicHead, ClairicHeadConfig};
use mlx_core::models::quantized_linear::MLPVariant;
use mlx_core::models::qwen3_5::arrays_cache::ArraysCache;
use mlx_core::models::qwen3_5::attention::RopeMode;
use mlx_core::models::qwen3_5::config::{Qwen3_5Config, Qwen3_5MultimodalTokens};
use mlx_core::models::qwen3_5::decoder_layer::{AttentionType, MLPType};
use mlx_core::models::qwen3_5::layer_cache::Qwen3_5LayerCache;
use mlx_core::models::qwen3_5::model::Qwen35Inner;
use mlx_core::tokenizer::Qwen3Tokenizer;
use napi::bindgen_prelude::Either;
use napi::{Error, Result};
use serde_json::{Value, json};

mod tests {
    use super::*;

    fn clef_tokenizer_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../__test__/fixtures/clef/tokenizer.json")
    }

    fn det_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
        let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
            out.push((u * 2.0 - 1.0) * scale);
        }
        out
    }

    fn det_arr(seed: u64, shape: &[i64], scale: f32) -> MxArray {
        let n: usize = shape.iter().map(|&d| d as usize).product::<usize>().max(1);
        MxArray::from_float32(&det_vec(seed, n, scale), shape).unwrap()
    }

    fn det_arr_dtype(seed: u64, shape: &[i64], scale: f32, dtype: DType) -> MxArray {
        let arr = det_arr(seed, shape, scale);
        if dtype == DType::Float32 {
            arr
        } else {
            arr.astype(dtype).unwrap()
        }
    }

    fn synthetic_clairic_head(hidden_size: i64, bins: i64) -> ClairicHead {
        let cfg = ClairicHeadConfig {
            hidden_size,
            bins,
            pointer_width: 16,
            readout: "lexical".to_string(),
            route_width: 32,
            route_layers: 1,
            route_heads: 4,
            slot_rank: 8,
            estimate_lexical: true,
            span_trim: true,
            loop_feedback: false,
            answer_slots: true,
            answer_slot_routing: true,
            number_groups: true,
            number_pointer: true,
        };
        let mut weights = HashMap::new();
        let h = cfg.hidden_size;
        let w = cfg.route_width;
        let p = cfg.pointer_width;
        let r = cfg.slot_rank;
        let mut seed = 101u64;

        fn add(weights: &mut HashMap<String, MxArray>, seed: &mut u64, name: &str, shape: &[i64]) {
            let numel: usize = shape.iter().map(|&d| d as usize).product::<usize>().max(1);
            let data = if name.ends_with(".weight") && shape.len() == 1 {
                vec![1.0f32; numel]
            } else if name == "lexical_scale" {
                vec![2.0, 2.0, 1.5]
            } else {
                det_vec(*seed, numel, 0.2)
            };
            *seed += 1;
            weights.insert(
                name.to_string(),
                MxArray::from_float32(&data, shape).unwrap(),
            );
        }
        fn norm(weights: &mut HashMap<String, MxArray>, seed: &mut u64, prefix: &str, width: i64) {
            add(weights, seed, &format!("{prefix}.weight"), &[width]);
            add(weights, seed, &format!("{prefix}.bias"), &[width]);
        }
        fn linear(
            weights: &mut HashMap<String, MxArray>,
            seed: &mut u64,
            prefix: &str,
            inp: i64,
            out: i64,
            bias: bool,
        ) {
            add(weights, seed, &format!("{prefix}.weight"), &[out, inp]);
            if bias {
                add(weights, seed, &format!("{prefix}.bias"), &[out]);
            }
        }
        fn attn(weights: &mut HashMap<String, MxArray>, seed: &mut u64, prefix: &str, width: i64) {
            add(
                weights,
                seed,
                &format!("{prefix}.in_proj_weight"),
                &[3 * width, width],
            );
            add(
                weights,
                seed,
                &format!("{prefix}.in_proj_bias"),
                &[3 * width],
            );
            linear(
                weights,
                seed,
                &format!("{prefix}.out_proj"),
                width,
                width,
                true,
            );
        }

        add(&mut weights, &mut seed, "slot_route_scale", &[8]);
        norm(&mut weights, &mut seed, "norm", h);
        norm(&mut weights, &mut seed, "token_norm", h);
        linear(&mut weights, &mut seed, "null", h, 1, true);
        linear(&mut weights, &mut seed, "span_query", h, 2 * p, true);
        linear(&mut weights, &mut seed, "span_key", h, 2 * p, true);
        add(&mut weights, &mut seed, "length_bias", &[head::MAX_SPAN]);
        linear(&mut weights, &mut seed, "tag_query", h, 2 * p, true);
        linear(&mut weights, &mut seed, "tag_key", h, p, true);
        add(&mut weights, &mut seed, "tag_bias", &[2]);
        linear(
            &mut weights,
            &mut seed,
            "trim",
            h,
            2 * head::TRIM_CLASSES,
            true,
        );
        linear(&mut weights, &mut seed, "route_in", h, w, false);
        add(
            &mut weights,
            &mut seed,
            "kind_embedding.weight",
            &[head::KIND_EMBEDDING_ROWS, w],
        );
        linear(&mut weights, &mut seed, "memory_in", h, w, false);
        for n in ["norm1", "norm2", "norm3"] {
            norm(&mut weights, &mut seed, &format!("route_layers.0.{n}"), w);
        }
        attn(&mut weights, &mut seed, "route_layers.0.self_attn", w);
        attn(&mut weights, &mut seed, "route_layers.0.multihead_attn", w);
        linear(
            &mut weights,
            &mut seed,
            "route_layers.0.linear1",
            w,
            4 * w,
            true,
        );
        linear(
            &mut weights,
            &mut seed,
            "route_layers.0.linear2",
            4 * w,
            w,
            true,
        );
        norm(&mut weights, &mut seed, "route_norm", w);
        linear(&mut weights, &mut seed, "route_out", w, h, true);
        add(&mut weights, &mut seed, "route_gate", &[]);
        add(&mut weights, &mut seed, "digit_rows", &[10, h]);
        add(&mut weights, &mut seed, "month_rows", &[12, h]);
        add(&mut weights, &mut seed, "sign_rows", &[2, h]);
        add(&mut weights, &mut seed, "lexical_scale", &[3]);
        linear(
            &mut weights,
            &mut seed,
            "slot_down",
            h,
            (head::DIGIT_SLOTS + 2) * r,
            false,
        );
        add(
            &mut weights,
            &mut seed,
            "slot_up",
            &[head::DIGIT_SLOTS, r, 10],
        );
        add(&mut weights, &mut seed, "month_up", &[r, 12]);
        add(&mut weights, &mut seed, "sign_up", &[r, 2]);
        linear(
            &mut weights,
            &mut seed,
            "slot_residual",
            w,
            head::DIGIT_SLOTS * 10 + 12 + 2,
            true,
        );
        add(&mut weights, &mut seed, "residual_gate", &[]);
        linear(
            &mut weights,
            &mut seed,
            "exponent",
            h,
            head::EXPONENT_CLASSES,
            true,
        );
        linear(&mut weights, &mut seed, "item_end", h, 1, true);
        linear(&mut weights, &mut seed, "bins", h, cfg.bins, true);
        linear(&mut weights, &mut seed, "offset", h, cfg.bins, true);
        linear(&mut weights, &mut seed, "overflow", h, 2, true);
        linear(&mut weights, &mut seed, "estimate_gate", h, 1, true);
        linear(
            &mut weights,
            &mut seed,
            "estimate_spread",
            h,
            1 + head::LEXICAL_DIGITS,
            true,
        );
        linear(
            &mut weights,
            &mut seed,
            "number_group_down",
            h,
            head::GROUP_RANK,
            true,
        );
        linear(
            &mut weights,
            &mut seed,
            "number_group_up",
            head::GROUP_RANK,
            head::NUMBER_GROUPS * head::GROUP_CLASSES,
            true,
        );
        linear(&mut weights, &mut seed, "copy_query", h, 2 * p, true);
        linear(&mut weights, &mut seed, "copy_gate", h, 1, true);

        ClairicHead::from_weights(cfg, weights, hidden_size, false).expect("build synthetic head")
    }

    /// Build a deterministic 2-layer synthetic `Qwen35Inner` (1 GDN + 1 full
    /// attention, `hidden=64`, real `GrammarEngine` & `Qwen3Tokenizer` from the
    /// CLEF fixture, synthetic `ClairicHead`, `RopeMode::Temporal`).
    fn synthetic_clairic_inner() -> (Qwen35Inner, u32, u32) {
        synthetic_clairic_inner_with(16, 16, DType::Float32)
    }

    fn synthetic_clairic_inner_with(
        linear_key_head_dim: i32,
        linear_value_head_dim: i32,
        weight_dtype: DType,
    ) -> (Qwen35Inner, u32, u32) {
        let tok_path = clef_tokenizer_path();
        let tokenizer = Arc::new(
            Qwen3Tokenizer::load_from_file_sync(tok_path.to_str().unwrap())
                .expect("load clef fixture tokenizer"),
        );
        let vocab_size = tokenizer.vocab_size() as i32;
        let eos_id = tokenizer
            .token_to_id("<|im_end|>".to_string())
            .filter(|&id| (id as i32) < vocab_size)
            .unwrap_or_else(|| {
                let candidate = tokenizer.get_eos_token_id();
                if (candidate as i32) < vocab_size {
                    candidate
                } else {
                    (vocab_size - 1).max(0) as u32
                }
            });
        let pad_id = {
            let candidate = tokenizer.get_pad_token_id();
            if (candidate as i32) < vocab_size {
                candidate
            } else {
                0
            }
        };
        // Use a valid in-vocab token as synthetic vision_end_token_id.
        let vision_end_id: i32 = 7.min(vocab_size - 1);
        let image_token_id: i32 = 8.min(vocab_size - 1);

        let config = Qwen3_5Config {
            vocab_size,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 128,
            rms_norm_eps: 1e-6,
            head_dim: 16,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 512,
            pad_token_id: pad_id as i32,
            eos_token_id: eos_id as i32,
            bos_token_id: 0,
            linear_num_value_heads: 4,
            linear_num_key_heads: 2,
            linear_key_head_dim,
            linear_value_head_dim,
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

        let mut inner = Qwen35Inner::new(config.clone()).expect("Qwen35Inner::new");
        let h = config.hidden_size as i64;
        let v = config.vocab_size as i64;
        inner
            .embedding
            .set_weight(&det_arr_dtype(11, &[v, h], 0.15, weight_dtype))
            .unwrap();
        inner
            .final_norm
            .set_weight(&MxArray::ones(&[h], Some(weight_dtype)).unwrap())
            .unwrap();

        let key_dim = config.linear_key_dim() as i64;
        let val_dim = config.linear_value_dim() as i64;
        let conv_dim = config.linear_conv_dim() as i64;
        let hv = config.linear_num_value_heads as i64;
        let dv = config.linear_value_head_dim as i64;
        let nh = config.num_heads as i64;
        let nkv = config.num_kv_heads as i64;
        let hd = config.head_dim as i64;
        let inter = config.intermediate_size as i64;

        for (i, layer) in inner.layers.iter_mut().enumerate() {
            let s = (i as u64 + 1) * 31;
            if weight_dtype != DType::Float32 {
                let ones_h = MxArray::ones(&[h], Some(weight_dtype)).unwrap();
                layer
                    .set_input_layernorm_weight(&ones_h, weight_dtype)
                    .unwrap();
                layer
                    .set_post_attention_layernorm_weight(&ones_h, weight_dtype)
                    .unwrap();
            }
            match &mut layer.attn {
                AttentionType::Linear(gdn) => {
                    gdn.set_in_proj_qkvz_weight(&det_arr_dtype(
                        s + 1,
                        &[2 * key_dim + 2 * val_dim, h],
                        0.1,
                        weight_dtype,
                    ))
                    .unwrap();
                    gdn.set_in_proj_ba_weight(&det_arr_dtype(
                        s + 2,
                        &[2 * hv, h],
                        0.1,
                        weight_dtype,
                    ))
                    .unwrap();
                    gdn.set_conv1d_weight(&det_arr(s + 3, &[conv_dim, 4, 1], 0.15), weight_dtype)
                        .unwrap();
                    if weight_dtype != DType::Float32 {
                        gdn.set_norm_weight(
                            &MxArray::ones(&[dv], Some(weight_dtype)).unwrap(),
                            weight_dtype,
                        )
                        .unwrap();
                    }
                    gdn.set_out_proj_weight(&det_arr_dtype(
                        s + 4,
                        &[h, val_dim],
                        0.1,
                        weight_dtype,
                    ))
                    .unwrap();
                }
                AttentionType::Full(attn) => {
                    attn.set_q_proj_weight(&det_arr_dtype(
                        s + 5,
                        &[2 * nh * hd, h],
                        0.1,
                        weight_dtype,
                    ))
                    .unwrap();
                    attn.set_k_proj_weight(&det_arr_dtype(
                        s + 6,
                        &[nkv * hd, h],
                        0.1,
                        weight_dtype,
                    ))
                    .unwrap();
                    attn.set_v_proj_weight(&det_arr_dtype(
                        s + 7,
                        &[nkv * hd, h],
                        0.1,
                        weight_dtype,
                    ))
                    .unwrap();
                    if weight_dtype != DType::Float32 {
                        let ones_hd = MxArray::ones(&[hd], Some(weight_dtype)).unwrap();
                        attn.set_q_norm_weight(&ones_hd, weight_dtype).unwrap();
                        attn.set_k_norm_weight(&ones_hd, weight_dtype).unwrap();
                    }
                    attn.set_o_proj_weight(&det_arr_dtype(s + 8, &[h, nh * hd], 0.1, weight_dtype))
                        .unwrap();
                }
            }
            if let MLPType::Dense(MLPVariant::Standard(mlp)) = &mut layer.mlp {
                mlp.set_gate_proj_weight(&det_arr_dtype(s + 9, &[inter, h], 0.08, weight_dtype))
                    .unwrap();
                mlp.set_up_proj_weight(&det_arr_dtype(s + 10, &[inter, h], 0.08, weight_dtype))
                    .unwrap();
                mlp.set_down_proj_weight(&det_arr_dtype(s + 11, &[h, inter], 0.08, weight_dtype))
                    .unwrap();
            }
        }

        // rope_dims = 16 * 0.5 = 8 -> half_dim = 4, mrope_section sums to 4.
        inner
            .init_mrope_layers(
                vec![2, 1, 1],
                config.rope_theta,
                config.max_position_embeddings,
            )
            .unwrap();
        inner.set_rope_mode_layers(RopeMode::Temporal);

        inner.clairic_multimodal = Qwen3_5MultimodalTokens {
            image_token_id,
            vision_end_token_id: vision_end_id,
            mrope_section: vec![2, 1, 1],
        };
        let grammar_engine = GrammarEngine::new(
            tokenizer.test_inner_arc(),
            vocab_size as usize,
            eos_id,
            vec![eos_id],
        )
        .expect("build GrammarEngine");
        let head = synthetic_clairic_head(h, 256);
        inner.clairic_profile = Some(ClairicProfile::from_head_config(head.config()));
        inner.clairic_head = Some(head);
        inner.clairic_grammar = Some(Arc::new(grammar_engine));
        inner.set_tokenizer(tokenizer);

        (inner, eos_id, vision_end_id as u32)
    }

    #[test]
    fn ar_engine_constrained_batch_and_p_null() {
        let (mut inner, eos_id, _) = synthetic_clairic_inner();
        let grammar_engine = inner.clairic_grammar.as_ref().unwrap().clone();

        // Find a token id to score at step 0 (e.g. token for "null" or fallback).
        let null_toks = grammar_engine.tok_env().tokenize("null");
        let score_ids = vec![null_toks[0], eos_id];

        let tasks = vec![
            ArGenTask {
                id: "bool-field".to_string(),
                input_ids: vec![10, 11, 12, 13, 14], // len 5
                media: None,
                media_key: None,
                grammar: GrammarSpec::JsonSchema(json!({ "type": "boolean" })),
                max_new_tokens: 8,
                stop_token_ids: vec![eos_id],
            },
            ArGenTask {
                id: "num-field".to_string(),
                input_ids: vec![20, 21, 22, 23, 24, 25, 26, 27, 28], // len 9
                media: None,
                media_key: None,
                grammar: GrammarSpec::JsonSchema(json!({ "type": "number" })),
                max_new_tokens: 8,
                stop_token_ids: vec![eos_id],
            },
            ArGenTask {
                id: "grounded-field".to_string(),
                input_ids: vec![30, 31, 32, 33], // len 4
                media: None,
                media_key: None,
                grammar: GrammarSpec::GroundedText {
                    source: "Acme Corp Invoice".to_string(),
                    normalized_source: Some("Acme Corp Invoice".to_string()),
                    nullable: true,
                },
                max_new_tokens: 8,
                stop_token_ids: vec![eos_id],
            },
        ];

        // 1. Run as a single right-padded batch (B=3).
        let batched = {
            let mut engine = ClairicEngine::with_defaults(&mut inner);
            engine
                .generate_batch(&tasks, &score_ids, None)
                .expect("batched generate_batch")
        };
        assert_eq!(batched.len(), 3);

        // 2. Run each task independently (B=1) and assert bit-for-bit token parity
        //    and close logprob parity.
        for (i, task) in tasks.iter().enumerate() {
            let single = {
                let mut engine = ClairicEngine::with_defaults(&mut inner);
                engine
                    .generate_batch(std::slice::from_ref(task), &score_ids, None)
                    .expect("single generate_batch")
            };
            assert_eq!(batched[i].id, task.id);
            assert_eq!(
                batched[i].output_ids, single[0].output_ids,
                "row {i} ({}) output_ids diverged between B=3 and B=1",
                task.id
            );
            assert_eq!(batched[i].text, single[0].text);
            assert_eq!(batched[i].finish_reason, single[0].finish_reason);

            // Verify every step logprob is finite and matches B=1.
            assert_eq!(
                batched[i].output_token_logprobs.len(),
                batched[i].output_ids.len()
            );
            for ((blp, btok), (slp, stok)) in batched[i]
                .output_token_logprobs
                .iter()
                .zip(single[0].output_token_logprobs.iter())
            {
                assert_eq!(btok, stok);
                assert!(blp.is_finite(), "non-finite token logprob for row {i}");
                // B=1 takes the BF16 fused `mlx_qwen4_gdn_prepare` path while B>1 uses FP32 ops,
                // allowing ~1 BF16 ULP (~3e-3) logprob delta while emitted token IDs stay identical.
                assert!(
                    (blp - slp).abs() < 5e-3,
                    "row {i} logprob diff too large: {blp} vs {slp}"
                );
            }

            // Verify step-0 score_token_ids logprobs match B=1.
            assert_eq!(batched[i].first_step_token_logprobs.len(), score_ids.len());
            for ((blp, btok), (slp, stok)) in batched[i]
                .first_step_token_logprobs
                .iter()
                .zip(single[0].first_step_token_logprobs.iter())
            {
                assert_eq!(btok, stok);
                if blp.is_finite() || slp.is_finite() {
                    assert!(
                        (blp - slp).abs() < 5e-3,
                        "row {i} step-0 logprob diff: {blp} vs {slp}"
                    );
                }
            }

            // Verify emitted sequence obeys its grammar!
            let mut matcher = grammar_engine.compile(&task.grammar).unwrap();
            let mut allowed = vec![false; grammar_engine.vocab_size()];
            for &tok in &batched[i].output_ids {
                matcher.fill_allowed_mask(&mut allowed).unwrap();
                assert!(
                    allowed[tok as usize],
                    "row {i} emitted token {tok} disallowed by grammar"
                );
                assert!(matcher.accept_token(tok).unwrap());
            }
        }
        // For nullable GroundedText, step-0 p_null token ("null") must be finite.
        assert!(
            batched[2].first_step_token_logprobs[0].0.is_finite(),
            "expected finite step-0 p_null logprob for nullable GroundedText"
        );
    }

    #[test]
    fn ar_engine_shared_prefix_matches_uncached() {
        let (mut inner, eos_id, vision_end_id) = synthetic_clairic_inner();
        let score_ids = vec![eos_id];

        // 3 prompts sharing a 6-token prefix ending at `vision_end_id`, with
        // divergent suffixes of varying lengths (3, 6, 2).
        let shared = [10u32, 11, 12, 13, 14, vision_end_id];
        let mk_seq = |suf: &[u32]| {
            let mut v = shared.to_vec();
            v.extend_from_slice(suf);
            v
        };
        let tasks = vec![
            ArGenTask {
                id: "p0".to_string(),
                input_ids: mk_seq(&[21, 22, 23]),
                media: None,
                media_key: Some("doc-page-1".to_string()),
                grammar: GrammarSpec::JsonSchema(json!({ "type": "boolean" })),
                max_new_tokens: 6,
                stop_token_ids: vec![eos_id],
            },
            ArGenTask {
                id: "p1".to_string(),
                input_ids: mk_seq(&[24, 25, 26, 27, 28, 29]),
                media: None,
                media_key: Some("doc-page-1".to_string()),
                grammar: GrammarSpec::JsonSchema(json!({ "type": "number" })),
                max_new_tokens: 6,
                stop_token_ids: vec![eos_id],
            },
            ArGenTask {
                id: "p2".to_string(),
                input_ids: mk_seq(&[31, 32]),
                media: None,
                media_key: Some("doc-page-1".to_string()),
                grammar: GrammarSpec::JsonSchema(json!({ "type": "string" })),
                max_new_tokens: 6,
                stop_token_ids: vec![eos_id],
            },
        ];

        let cached = {
            let mut engine = ClairicEngine::new(
                &mut inner,
                EngineOptions {
                    prefix_cache: true,
                    ..EngineOptions::default()
                },
            );
            let out = engine
                .generate_batch(&tasks, &score_ids, None)
                .expect("cached generate_batch");
            assert_eq!(
                engine.test_prefix_cache_len(),
                1,
                "expected 1 cached shared prefix snapshot"
            );
            out
        };

        let uncached = {
            let mut engine = ClairicEngine::new(
                &mut inner,
                EngineOptions {
                    prefix_cache: false,
                    ..EngineOptions::default()
                },
            );
            let out = engine
                .generate_batch(&tasks, &score_ids, None)
                .expect("uncached generate_batch");
            assert_eq!(engine.test_prefix_cache_len(), 0);
            out
        };

        for i in 0..tasks.len() {
            assert_eq!(
                cached[i].output_ids, uncached[i].output_ids,
                "row {i} cached vs uncached tokens diverged"
            );
            assert_eq!(cached[i].text, uncached[i].text);
            assert_eq!(cached[i].finish_reason, uncached[i].finish_reason);
            for ((clp, ctok), (ulp, utok)) in cached[i]
                .output_token_logprobs
                .iter()
                .zip(uncached[i].output_token_logprobs.iter())
            {
                assert_eq!(ctok, utok);
                assert!(
                    (clp - ulp).abs() < 1e-4,
                    "row {i} logprob diff cached={clp} vs uncached={ulp}"
                );
            }
        }
    }

    #[test]
    fn batch_cost_discounts_shared_text_prefix() {
        let shared: Vec<u32> = (0..80u32).map(|i| 20 + (i % 40)).collect();
        let mut s1 = shared.clone();
        s1.extend_from_slice(&[70, 71, 72]);
        let mut s2 = shared;
        s2.extend_from_slice(&[73, 74, 75, 76, 77]);
        let seqs = [s1.as_slice(), s2.as_slice()];

        // Shared 80-token text prefix (>= MIN_TEXT_PREFIX_TOKENS) is discounted
        // when prefix caching is enabled: (85 - 80) * 2 = 10.
        assert_eq!(batch_cost(&seqs, false, true, 7), 10);
        // Disabled prefix caching keeps full padded token cost: 85 * 2 = 170.
        assert_eq!(batch_cost(&seqs, false, false, 7), 170);

        // Short common prefix (< MIN_TEXT_PREFIX_TOKENS) is not discounted.
        let short_a = [10u32, 11, 12, 13, 14];
        let short_b = [10u32, 11, 12, 15, 16, 17];
        assert_eq!(
            batch_cost(&[short_a.as_slice(), short_b.as_slice()], false, true, 7),
            12
        );
    }

    #[test]
    fn ar_engine_shared_text_prefix_matches_uncached_and_reuses_waves() -> Result<()> {
        let (mut inner, eos_id, _) = synthetic_clairic_inner();
        let score_ids = vec![eos_id];

        let shared: Vec<u32> = (0..72u32).map(|i| 20 + (i % 40)).collect();
        let mk_seq = |suf: &[u32]| {
            let mut v = shared.clone();
            v.extend_from_slice(suf);
            v
        };

        let wave1 = vec![
            ArGenTask {
                id: "w1-0".to_string(),
                input_ids: mk_seq(&[70, 71, 72]),
                media: None,
                media_key: None,
                grammar: GrammarSpec::JsonSchema(json!({ "type": "boolean" })),
                max_new_tokens: 6,
                stop_token_ids: vec![eos_id],
            },
            ArGenTask {
                id: "w1-1".to_string(),
                input_ids: mk_seq(&[73, 74, 75, 76, 77, 78]),
                media: None,
                media_key: None,
                grammar: GrammarSpec::JsonSchema(json!({ "type": "number" })),
                max_new_tokens: 6,
                stop_token_ids: vec![eos_id],
            },
            ArGenTask {
                id: "w1-2".to_string(),
                input_ids: mk_seq(&[79, 80]),
                media: None,
                media_key: None,
                grammar: GrammarSpec::JsonSchema(json!({ "type": "string" })),
                max_new_tokens: 6,
                stop_token_ids: vec![eos_id],
            },
        ];

        // Wave 2 shares an extra 8-token header (cut = 80), where
        // 72 * 4 = 288 >= 80 * 3 = 240, so it must reuse Wave 1's cached prefix.
        let wave2 = vec![
            ArGenTask {
                id: "w2-0".to_string(),
                input_ids: mk_seq(&[90, 91, 92, 93, 94, 95, 96, 97, 101, 102]),
                media: None,
                media_key: None,
                grammar: GrammarSpec::JsonSchema(json!({ "type": "boolean" })),
                max_new_tokens: 6,
                stop_token_ids: vec![eos_id],
            },
            ArGenTask {
                id: "w2-1".to_string(),
                input_ids: mk_seq(&[90, 91, 92, 93, 94, 95, 96, 97, 103, 104, 105]),
                media: None,
                media_key: None,
                grammar: GrammarSpec::JsonSchema(json!({ "type": "number" })),
                max_new_tokens: 6,
                stop_token_ids: vec![eos_id],
            },
        ];

        // Wave 3 is a single B=1 recovery task sharing Wave 1's cached prefix.
        let wave3 = vec![ArGenTask {
            id: "w3-0".to_string(),
            input_ids: mk_seq(&[110, 111, 112, 113]),
            media: None,
            media_key: None,
            grammar: GrammarSpec::JsonSchema(json!({ "type": "boolean" })),
            max_new_tokens: 6,
            stop_token_ids: vec![eos_id],
        }];

        // An isolated B=1 text task on a fresh engine must not create a new entry.
        {
            let mut engine = ClairicEngine::new(
                &mut inner,
                EngineOptions {
                    prefix_cache: true,
                    ..EngineOptions::default()
                },
            );
            let _ = engine.generate_batch(&wave3, &score_ids, None)?;
            assert_eq!(engine.test_prefix_cache_len(), 0);
            assert_eq!(engine.test_text_prefix_tokens_len(), 0);
        }

        let (c1, c2, c3) = {
            let mut engine = ClairicEngine::new(
                &mut inner,
                EngineOptions {
                    prefix_cache: true,
                    ..EngineOptions::default()
                },
            );
            let o1 = engine.generate_batch(&wave1, &score_ids, None)?;
            assert_eq!(engine.test_prefix_cache_len(), 1);
            assert_eq!(engine.test_text_prefix_tokens_len(), 1);
            assert_eq!(engine.test_prefix_misses(), 1);
            assert_eq!(engine.test_prefix_hits(), 0);

            let o2 = engine.generate_batch(&wave2, &score_ids, None)?;
            assert_eq!(engine.test_prefix_cache_len(), 1);
            assert_eq!(engine.test_text_prefix_tokens_len(), 1);
            assert_eq!(engine.test_prefix_misses(), 1);
            assert_eq!(engine.test_prefix_hits(), 1);

            let o3 = engine.generate_batch(&wave3, &score_ids, None)?;
            assert_eq!(engine.test_prefix_cache_len(), 1);
            assert_eq!(engine.test_prefix_misses(), 1);
            assert_eq!(engine.test_prefix_hits(), 2);

            engine.clear_request_caches();
            assert_eq!(engine.test_prefix_cache_len(), 0);
            assert_eq!(engine.test_text_prefix_tokens_len(), 0);
            (o1, o2, o3)
        };

        let (u1, u2, u3) = {
            let mut engine = ClairicEngine::new(
                &mut inner,
                EngineOptions {
                    prefix_cache: false,
                    ..EngineOptions::default()
                },
            );
            let o1 = engine.generate_batch(&wave1, &score_ids, None)?;
            let o2 = engine.generate_batch(&wave2, &score_ids, None)?;
            let o3 = engine.generate_batch(&wave3, &score_ids, None)?;
            assert_eq!(engine.test_prefix_cache_len(), 0);
            assert_eq!(engine.test_text_prefix_tokens_len(), 0);
            (o1, o2, o3)
        };

        for (label, cached, uncached) in [
            ("wave1", &c1, &u1),
            ("wave2", &c2, &u2),
            ("wave3", &c3, &u3),
        ] {
            assert_eq!(
                cached.len(),
                uncached.len(),
                "{label} batch length mismatch"
            );
            for (i, (c, u)) in cached.iter().zip(uncached.iter()).enumerate() {
                assert_eq!(
                    c.output_ids, u.output_ids,
                    "{label} row {i} cached vs uncached tokens diverged"
                );
                assert_eq!(c.text, u.text);
                assert_eq!(c.finish_reason, u.finish_reason);
                for ((clp, ctok), (ulp, utok)) in c
                    .output_token_logprobs
                    .iter()
                    .zip(u.output_token_logprobs.iter())
                {
                    assert_eq!(ctok, utok);
                    assert!(
                        (clp - ulp).abs() < 5e-3,
                        "{label} row {i} logprob diff cached={clp} vs uncached={ulp}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn ar_engine_read_typed_end_to_end() {
        let (mut inner, _, _) = synthetic_clairic_inner();
        let tok = inner.tokenizer.as_ref().unwrap().inner().clone();

        let record = json!({
            "input": "Invoice #42 dated 2025-05-01 at 14:30:00 for Acme Corp. Total: $123.45.",
            "fields": {
                "vendor": {"type": "text", "instructions": "Company name"},
                "total": {"type": "number", "decimals": 2},
                "date": {"type": "date"},
                "clock": {"type": "time"},
                "eta": {"type": "estimate", "min": 0, "max": 500},
                "tags": {"type": "list", "items": "text"}
            },
            "_meta": {"construction": "evidence-v1"}
        });
        let opts = EncodeRecordOptions {
            max_length: 4096,
            answer_slots: true,
            text_answer_slots: true,
            ..EncodeRecordOptions::default()
        };
        let encoded = encode_record(&tok, &record, &opts)
            .expect("encode_record")
            .expect("record fits");
        assert!(
            encoded.fields.iter().any(|f| !f.answer_slots.is_empty()),
            "test record must exercise answer_slots -> lm_head"
        );

        let preds = {
            let mut engine = ClairicEngine::new(
                &mut inner,
                EngineOptions {
                    // Use a small segment size to also exercise multi-segment prefill.
                    segment_tokens: 64,
                    ..EngineOptions::default()
                },
            );
            engine
                .read_typed(&encoded, None, None)
                .expect("read_typed succeeded")
        };

        for field in ["vendor", "total", "date", "clock", "eta", "tags"] {
            let obj = preds
                .get(field)
                .and_then(Value::as_object)
                .unwrap_or_else(|| panic!("missing decoded prediction object for field {field}"));
            assert!(
                obj.contains_key("value"),
                "field {field} missing 'value': {obj:?}"
            );
            if field == "eta" {
                assert!(
                    obj.contains_key("p10")
                        && obj.contains_key("p90")
                        && obj.contains_key("quantiles"),
                    "estimate field {field} missing distribution keys: {obj:?}"
                );
            } else {
                assert!(
                    obj.contains_key("confidence"),
                    "field {field} missing 'confidence': {obj:?}"
                );
            }
        }
    }

    #[test]
    fn default_segment_tokens_respects_backend_and_memory() {
        let seg = EngineOptions::default().segment_tokens;
        if accelerator::cuda_ops_available() {
            let caps = accelerator::caps();
            let expected = if caps.is_unified_memory
                || caps.total_device_bytes >= 24u64 * 1024 * 1024 * 1024
            {
                4096
            } else {
                2048
            };
            assert_eq!(seg, expected);
        } else {
            assert_eq!(seg, SEGMENT_TOKENS);
        }
        assert_eq!(SEGMENT_TOKENS, 1024);
    }

    #[test]
    fn gdn_inplace_state_arm_and_disarm_invariants() -> Result<()> {
        let conv = MxArray::zeros(&[2, 3, 64], Some(DType::BFloat16))?;
        let state = MxArray::zeros(&[2, 2, 128, 128], Some(DType::Float32))?;
        MxArray::eval_arrays(&[&conv, &state])?;

        let mut ac = ArraysCache::new(2);
        ac.set(0, conv)?;
        ac.set(1, state)?;
        let mut layers = vec![
            Qwen3_5LayerCache::Linear(ac),
            Qwen3_5LayerCache::new_full_attention(),
        ];

        arm_gdn_inplace_state(&mut layers)?;
        let Qwen3_5LayerCache::Linear(ac) = &layers[0] else {
            unreachable!()
        };
        if accelerator::cuda_ops_available() {
            assert_eq!(ac.len(), 3);
            let s1 = ac
                .get(1)
                .ok_or_else(|| Error::from_reason("missing slot 1 after arm"))?;
            let s2 = ac
                .get(2)
                .ok_or_else(|| Error::from_reason("missing slot 2 after arm"))?;
            assert!(shares_array_handle(s1, s2));

            // Idempotent re-arm keeps the same 3-slot alias.
            arm_gdn_inplace_state(&mut layers)?;
            let Qwen3_5LayerCache::Linear(ac) = &layers[0] else {
                unreachable!()
            };
            assert_eq!(ac.len(), 3);

            // Disarm restores the 2-slot layout without losing slots 0/1.
            disarm_gdn_inplace_state(&mut layers)?;
            let Qwen3_5LayerCache::Linear(ac) = &layers[0] else {
                unreachable!()
            };
            assert_eq!(ac.len(), 2);
            assert!(ac.get(0).is_some());
            assert!(ac.get(1).is_some());
            assert!(ac.get(2).is_none());

            // External alias (`strong_count > 1`) prevents arming in-place reuse.
            let external_alias = ac.get(1).cloned();
            arm_gdn_inplace_state(&mut layers)?;
            let Qwen3_5LayerCache::Linear(ac) = &layers[0] else {
                unreachable!()
            };
            assert_eq!(ac.len(), 2);
            assert!(ac.get(2).is_none());
            drop(external_alias);
        } else {
            assert_eq!(ac.len(), 2);
            assert!(ac.get(2).is_none());
        }
        Ok(())
    }

    #[test]
    fn cuda_async_kick_decode_propagates_native_errors() -> Result<()> {
        let base_logits = MxArray::from_float32(&[1.0, 2.0], &[1, 2])?;
        let logits = base_logits.add(&base_logits)?;
        let base_conv = MxArray::from_float32(&[0.5, 1.5], &[1, 2])?;
        let conv = base_conv.add(&base_conv)?;
        let base_state = MxArray::from_float32(&[2.0, 3.0], &[1, 2])?;
        let state = base_state.add(&base_state)?;
        assert!(!logits.is_available());
        assert!(!conv.is_available());
        assert!(!state.is_available());

        let mut ac = ArraysCache::new(2);
        ac.set(0, conv)?;
        ac.set(1, state)?;
        let cache = BatchCacheState {
            layers: vec![
                Qwen3_5LayerCache::Linear(ac),
                Qwen3_5LayerCache::new_full_attention(),
            ],
            valid: None,
            cache_len: 1,
            next_positions: vec![1],
        };

        for context in ["clairic::prefill_async_eval", "clairic::decode_async_eval"] {
            let injected = format!("synthetic native failure at {context}");
            let _armed = fail_native_call_at(context, &injected);
            let err = async_eval_decode_state(&logits, &cache, context)
                .expect_err("async_eval_decode_state must propagate native failure");
            assert_eq!(
                err.reason,
                format!("MLX async_eval failed in {context} while submitting 3 arrays: {injected}")
            );
        }

        for context in ["clairic::prefill_async_eval", "clairic::decode_async_eval"] {
            let injected = format!("synthetic cuda kick failure at {context}");
            let _armed = fail_native_call_at(context, &injected);
            let res = cuda_async_kick_decode(&logits, &cache, context);
            if accelerator::cuda_ops_available() {
                let err =
                    res.expect_err("cuda_async_kick_decode must propagate native failure on CUDA");
                assert_eq!(
                    err.reason,
                    format!(
                        "MLX async_eval failed in {context} while submitting 3 arrays: {injected}"
                    )
                );
            } else {
                res.expect("cuda_async_kick_decode is a no-op off CUDA");
            }
        }

        async_eval_decode_state(&logits, &cache, "clairic::decode_async_eval")?;
        assert_eq!(logits.to_float32()?.to_vec(), vec![2.0, 4.0]);
        Ok(())
    }

    #[test]
    fn ar_engine_propagates_cuda_async_eval_failures_and_recovers() {
        if !accelerator::cuda_ops_available() {
            return;
        }

        let (mut inner, eos_id, vision_end_id) = synthetic_clairic_inner();
        let score_ids = vec![eos_id];

        let shared = [10u32, 11, 12, 13, 14, vision_end_id];
        let mk_seq = |suf: &[u32]| {
            let mut v = shared.to_vec();
            v.extend_from_slice(suf);
            v
        };
        let tasks = vec![
            ArGenTask {
                id: "p0".to_string(),
                input_ids: mk_seq(&[21, 22, 23, 24, 25, 26, 27, 28, 29, 30]),
                media: None,
                media_key: Some("doc-page-async-err".to_string()),
                grammar: GrammarSpec::JsonSchema(json!({ "enum": ["alpha-beta-gamma-delta"] })),
                max_new_tokens: 32,
                stop_token_ids: vec![eos_id],
            },
            ArGenTask {
                id: "p1".to_string(),
                input_ids: mk_seq(&[31, 32, 33, 34, 35, 36, 37, 38, 39, 40]),
                media: None,
                media_key: Some("doc-page-async-err".to_string()),
                grammar: GrammarSpec::JsonSchema(json!({ "enum": ["alpha-beta-gamma-delta"] })),
                max_new_tokens: 32,
                stop_token_ids: vec![eos_id],
            },
        ];

        let mut engine = ClairicEngine::new(
            &mut inner,
            EngineOptions {
                prefix_cache: true,
                ..EngineOptions::default()
            },
        );

        {
            let _armed = fail_native_call_at(
                "clairic::prefill_async_eval",
                "synthetic prefill async failure",
            );
            let err = engine
                .generate_batch(&tasks, &score_ids, None)
                .expect_err("prefill async_eval failure must propagate");
            assert!(
                err.reason.contains("clairic::prefill_async_eval")
                    && err.reason.contains("synthetic prefill async failure"),
                "unexpected prefill error: {}",
                err.reason
            );
            assert_eq!(engine.test_prefix_cache_len(), 1);
        }

        {
            let _armed = fail_native_call_at(
                "clairic::decode_async_eval",
                "synthetic decode async failure",
            );
            let err = engine
                .generate_batch(&tasks, &score_ids, None)
                .expect_err("decode async_eval failure must propagate");
            assert!(
                err.reason.contains("clairic::decode_async_eval")
                    && err.reason.contains("synthetic decode async failure"),
                "unexpected decode error: {}",
                err.reason
            );
            assert_eq!(engine.test_prefix_cache_len(), 1);
        }

        let recovered = engine
            .generate_batch(&tasks, &score_ids, None)
            .expect("recovered generate_batch");
        drop(engine);

        let mut baseline_engine = ClairicEngine::new(
            &mut inner,
            EngineOptions {
                prefix_cache: false,
                ..EngineOptions::default()
            },
        );
        let baseline = baseline_engine
            .generate_batch(&tasks, &score_ids, None)
            .expect("baseline generate_batch");
        assert_eq!(recovered.len(), baseline.len());
        for (rec, base) in recovered.iter().zip(baseline.iter()) {
            assert!(!rec.output_ids.is_empty());
            assert_eq!(rec.output_ids, base.output_ids);
            assert_eq!(rec.text, base.text);
            assert_eq!(rec.finish_reason, FinishReason::Stop(eos_id));
            assert_eq!(rec.finish_reason, base.finish_reason);
        }
    }

    /// Regression test for the Metal right-padded NaN bug: with BF16 weights,
    /// `linear_key_head_dim = linear_value_head_dim = 32` (hitting the custom
    /// Metal `gated_delta_step.metal.inc` `HAS_MASK=1` kernel), and differing
    /// prompt lengths with `max_len > 8` (also hitting Metal SDPA `q_len > 8`),
    /// priming the allocator pool with `NaN`-filled `[B, T, Hv, Dv]` BF16
    /// buffers must not corrupt the shorter right-padded row.
    #[test]
    fn ar_engine_right_padded_bf16_gdn32_matches_single() {
        let (mut inner, eos_id, _) = synthetic_clairic_inner_with(32, 32, DType::BFloat16);
        let score_ids = vec![eos_id];

        let tasks = vec![
            ArGenTask {
                id: "ar-short-bool".to_string(),
                input_ids: vec![10, 11, 12, 13, 14], // len 5 (right-padded to 12)
                media: None,
                media_key: None,
                grammar: GrammarSpec::JsonSchema(json!({ "type": "boolean" })),
                max_new_tokens: 8,
                stop_token_ids: vec![eos_id],
            },
            ArGenTask {
                id: "ar-long-num".to_string(),
                input_ids: vec![20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31], // len 12 (> 8)
                media: None,
                media_key: None,
                grammar: GrammarSpec::JsonSchema(json!({ "type": "number" })),
                max_new_tokens: 8,
                stop_token_ids: vec![eos_id],
            },
        ];

        // Prime the Metal allocator free pool with evaluated NaN-filled BF16
        // tensors of exact GDN `y` shape `[B=2, T=12, Hv=4, Dv=32]`.
        {
            let nan_poison: Vec<MxArray> = (0..8)
                .map(|_| {
                    MxArray::full(&[2, 12, 4, 32], Either::A(f64::NAN), Some(DType::BFloat16))
                        .unwrap()
                })
                .collect();
            let refs: Vec<&MxArray> = nan_poison.iter().collect();
            MxArray::eval_arrays(&refs).unwrap();
        }

        let batched = {
            let mut engine = ClairicEngine::with_defaults(&mut inner);
            engine
                .generate_batch(&tasks, &score_ids, None)
                .expect("right-padded BF16 B=2 generate_batch must succeed")
        };
        assert_eq!(batched.len(), 2);

        for (i, task) in tasks.iter().enumerate() {
            let single = {
                let mut engine = ClairicEngine::with_defaults(&mut inner);
                engine
                    .generate_batch(std::slice::from_ref(task), &score_ids, None)
                    .expect("single BF16 B=1 generate_batch")
            };
            assert_eq!(
                batched[i].output_ids, single[0].output_ids,
                "row {i} ({}) output_ids diverged between B=2 and B=1",
                task.id
            );
            assert_eq!(batched[i].text, single[0].text);
            assert_eq!(batched[i].finish_reason, single[0].finish_reason);
            assert_eq!(
                batched[i].output_token_logprobs.len(),
                batched[i].output_ids.len()
            );
            for ((blp, btok), (slp, stok)) in batched[i]
                .output_token_logprobs
                .iter()
                .zip(single[0].output_token_logprobs.iter())
            {
                assert_eq!(btok, stok);
                assert!(blp.is_finite(), "non-finite logprob for row {i}");
                assert!(
                    (blp - slp).abs() < 2e-2,
                    "row {i} BF16 logprob diff too large: {blp} vs {slp}"
                );
            }
        }
    }

    /// When model logits are non-finite (e.g. `NaN`), `ClairicEngine::generate_batch`
    /// must fail explicitly with `"No grammar-allowed token had a finite logit"`
    /// rather than passing sentinel token `0` to grammar acceptance or silently
    /// emitting token `0` when token `0` is accepted/stopped.
    #[test]
    fn ar_engine_nan_logits_fail_loudly_instead_of_sentinel_token_zero() {
        let (mut inner, eos_id, _) = synthetic_clairic_inner();
        let h = inner.config.hidden_size as i64;
        inner
            .final_norm
            .set_weight(&MxArray::full(&[h], Either::A(f64::NAN), Some(DType::Float32)).unwrap())
            .unwrap();

        // 1. Constrained grammar (token 0 disallowed): must NOT blame grammar rejection.
        let constrained_task = ArGenTask {
            id: "nan-bool".to_string(),
            input_ids: vec![10, 11, 12, 13],
            media: None,
            media_key: None,
            grammar: GrammarSpec::JsonSchema(json!({ "type": "boolean" })),
            max_new_tokens: 4,
            stop_token_ids: vec![eos_id],
        };
        let err = {
            let mut engine = ClairicEngine::with_defaults(&mut inner);
            engine
                .generate_batch(&[constrained_task], &[], None)
                .expect_err("NaN logits must fail loudly for constrained grammar")
        };
        assert!(
            err.reason
                .contains("No grammar-allowed token had a finite logit")
                && err.reason.contains("\"nan-bool\""),
            "unexpected error for constrained NaN logits: {}",
            err.reason
        );
        assert!(
            !err.reason.contains("rejected by grammar"),
            "NaN logits must not report sentinel token 0 grammar rejection: {}",
            err.reason
        );

        // 2. Permissive grammar + stop_token_ids containing 0: must still fail
        //    loudly and never silently emit sentinel token 0.
        let permissive_task = ArGenTask {
            id: "nan-free".to_string(),
            input_ids: vec![10, 11, 12, 13],
            media: None,
            media_key: None,
            grammar: GrammarSpec::Lark(r"start: /[\s\S]*/".to_string()),
            max_new_tokens: 4,
            stop_token_ids: vec![0, eos_id],
        };
        let err = {
            let mut engine = ClairicEngine::with_defaults(&mut inner);
            engine
                .generate_batch(&[permissive_task], &[], None)
                .expect_err("NaN logits must fail loudly even when token 0 is a stop token")
        };
        assert!(
            err.reason
                .contains("No grammar-allowed token had a finite logit")
                && err.reason.contains("\"nan-free\""),
            "unexpected error for permissive NaN logits: {}",
            err.reason
        );

        // 3. Direct edge-case checks on `check_selected_token_finite`:
        //    empty mask and trailing out-of-vocab bits report empty mask.
        let err = check_selected_token_finite(f32::NEG_INFINITY, &[0, 0], 50, 2, "empty-mask")
            .expect_err("empty bitmask must fail");
        assert!(
            err.reason
                .contains("Grammar produced an empty allowed-token mask")
                && err.reason.contains("step 2")
                && err.reason.contains("\"empty-mask\""),
            "unexpected empty-mask error: {}",
            err.reason
        );

        // vocab_size = 33 -> word 1 only has bit 0 in range; bit 1 is trailing garbage.
        let err = check_selected_token_finite(f32::NEG_INFINITY, &[0, 0b10], 33, 0, "tail-bits")
            .expect_err("trailing out-of-vocab bits must count as empty mask");
        assert!(
            err.reason
                .contains("Grammar produced an empty allowed-token mask"),
            "trailing out-of-vocab bits should report empty mask: {}",
            err.reason
        );

        // Bit 0 of word 1 is token 32 (< 33), so mask is non-empty -> non-finite logit error.
        let err = check_selected_token_finite(f32::NEG_INFINITY, &[0, 0b01], 33, 1, "last-tok")
            .expect_err("non-empty bitmask with -inf logprob must fail");
        assert!(
            err.reason
                .contains("No grammar-allowed token had a finite logit"),
            "expected non-finite logit error: {}",
            err.reason
        );

        check_selected_token_finite(-0.25, &[0, 0b01], 33, 0, "ok-task")
            .expect("finite choice_lp must succeed");
    }
}
