use mlx_core::{
    array::{DType, MxArray},
    models::qwen3_tts::{
        config::{CodecConfig, ModelConfig, TransformerConfig, read_json},
        model::*,
        transformer::{AttentionState, Decoder, FastLinear},
        weights::{Weights, eval_chunks},
    },
    nn::Linear,
    sampling::dense_draw::explicit_keys_batch,
};
use napi::Result;
use std::{
    ffi::CString,
    path::Path,
    ptr,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

mod sampling_tests {
    use super::*;
    #[test]
    fn qwen3_tts_sampling_preserves_checkpoint_greedy_and_explicit_override() {
        let mut config: GenerationConfig = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../mlx-core/src/models/qwen3_tts/fixtures/generation.json"
        )))
        .unwrap();
        assert_eq!(
            sampling_temperature(None, config.temperature, config.do_sample),
            0.9
        );
        config.do_sample = false;
        assert_eq!(
            sampling_temperature(None, config.temperature, config.do_sample),
            0.
        );
        assert_eq!(
            sampling_temperature(Some(0.7), config.temperature, config.do_sample),
            0.7
        );
    }
}

mod bootstrap_silence_tests {
    use super::*;

    const FRAME: usize = 1920;

    #[test]
    fn qwen3_tts_silent_frame_rule() {
        assert!(silent_frame(&[0.; FRAME]));
        assert!(silent_frame(&[1.68e-5; FRAME]));
        assert!(!silent_frame(&[0.05; FRAME]));
        let mut nan = [0.; FRAME];
        nan[7] = f32::NAN;
        assert!(!silent_frame(&nan));
    }

    #[test]
    fn qwen3_tts_silent_frame_boundaries() {
        assert!(silent_frame(&[0.000999; FRAME]));
        assert!(!silent_frame(&[0.001001; FRAME]));
        let spike = |value: f32| {
            let mut frame = [0.; FRAME];
            frame[FRAME / 2] = value;
            frame
        };
        assert!(silent_frame(&spike(0.0031999)));
        assert!(silent_frame(&spike(-0.0031999)));
        assert!(!silent_frame(&spike(0.0032001)));
        assert!(!silent_frame(&spike(-0.0032001)));
    }

    #[test]
    fn qwen3_tts_bootstrap_silence_eligibility() {
        let parsed: Options = serde_json::from_str("{}").unwrap();
        assert!(!parsed.suppress_bootstrap_silence);
        let parsed: Options =
            serde_json::from_str(r#"{"suppress_bootstrap_silence":true}"#).unwrap();
        assert!(parsed.suppress_bootstrap_silence);
        let eligible = Options {
            voice: Some("ryan".into()),
            language: Some("english".into()),
            seed: Some(42),
            max_frames: Some(512),
            suppress_bootstrap_silence: true,
            ..Default::default()
        };
        assert!(bootstrap_silence_eligible(&eligible));
        assert!(bootstrap_silence_eligible(&Options {
            voice: Some("Ryan".into()),
            language: Some("English".into()),
            instruct: Some("  ".into()),
            ..eligible.clone()
        }));
        for ineligible in [
            Options {
                suppress_bootstrap_silence: false,
                ..eligible.clone()
            },
            Options {
                voice: Some("vivian".into()),
                ..eligible.clone()
            },
            Options {
                voice: None,
                ..eligible.clone()
            },
            Options {
                language: Some("auto".into()),
                ..eligible.clone()
            },
            Options {
                language: None,
                ..eligible.clone()
            },
            Options {
                language: Some("chinese".into()),
                ..eligible.clone()
            },
            Options {
                instruct: Some("Whisper softly.".into()),
                ..eligible.clone()
            },
            Options {
                voice_description: Some("A warm voice.".into()),
                ..eligible.clone()
            },
            Options {
                prepared_voice_id: Some("voice-1".into()),
                ..eligible.clone()
            },
            Options {
                temperature: Some(0.9),
                ..eligible.clone()
            },
            Options {
                top_k: Some(50),
                ..eligible.clone()
            },
            Options {
                top_p: Some(1.),
                ..eligible.clone()
            },
            Options {
                repetition_penalty: Some(1.05),
                ..eligible.clone()
            },
        ] {
            assert!(!bootstrap_silence_eligible(&ineligible));
        }
    }

    /// Runs `emit_pcm` over `chunks` in order and returns what was sent.
    fn sent(bootstrap_frame: Option<usize>, chunks: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let mut out = Vec::new();
        let mut first_pcm_ms = None;
        let mut blocked = 0.;
        let started = Instant::now();
        for chunk in chunks {
            emit_pcm(
                chunk.clone(),
                bootstrap_frame,
                &started,
                &mut first_pcm_ms,
                &mut blocked,
                &mut |audio| {
                    out.push(audio);
                    Ok(())
                },
            )
            .unwrap();
        }
        assert_eq!(first_pcm_ms.is_some(), !chunks.is_empty());
        out
    }

    fn frames(values: &[f32]) -> Vec<f32> {
        values
            .iter()
            .flat_map(|&value| [value; FRAME])
            .collect::<Vec<_>>()
    }

    #[test]
    fn qwen3_tts_bootstrap_frame_dropped_only_from_a_silent_two_frame_first_chunk() {
        let silent = frames(&[0., 0.25]);
        let loud = frames(&[0.25, 0.25]);
        // [f0 f1] with a silent f0: only f1 is sent.
        assert_eq!(
            sent(Some(FRAME), std::slice::from_ref(&silent)),
            vec![frames(&[0.25])]
        );
        // A loud f0 is sent with f1.
        assert_eq!(
            sent(Some(FRAME), std::slice::from_ref(&loud)),
            vec![loud.clone()]
        );
        // A first chunk of one frame (f1 = EOS, max_frames 1) is sent unchanged.
        assert_eq!(sent(Some(FRAME), &[frames(&[0.])]), vec![frames(&[0.])]);
        // Only the first chunk is checked.
        assert_eq!(
            sent(Some(FRAME), &[loud.clone(), silent.clone()]),
            vec![loud.clone(), silent.clone()]
        );
        // Not eligible: nothing is dropped.
        assert_eq!(
            sent(None, std::slice::from_ref(&silent)),
            vec![silent.clone()]
        );
        // A NaN in f0 keeps it.
        let mut nan = silent.clone();
        nan[3] = f32::NAN;
        let kept = sent(Some(FRAME), &[nan]);
        assert_eq!(kept[0].len(), 2 * FRAME);
        assert!(kept[0][3].is_nan());
    }
}

mod instruction_tests {
    use super::*;
    use mlx_core::models::qwen3_tts::prefix::{CachePolicy, PrefixCache};
    fn compare(a: &MxArray, b: &MxArray, label: &str) {
        assert_eq!(a.shape().unwrap().to_vec(), b.shape().unwrap().to_vec());
        let a = a.to_float32().unwrap();
        let b = b.to_float32().unwrap();
        let rms = (a
            .iter()
            .zip(b.iter())
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / a.len() as f64)
            .sqrt();
        let scale = (b.iter().map(|b| f64::from(*b).powi(2)).sum::<f64>() / b.len() as f64).sqrt();
        eprintln!("{label}: rms={rms}, normalized={}", rms / scale.max(1e-6));
        // bf16 execution graphs may round differently; normalized RMS is bounded.
        assert!(rms / scale.max(1e-6) < 0.025, "{label}");
    }
    #[test]
    #[ignore = "Requires pinned 1.7B checkpoint and external instruction fixtures; see docs/tts.md"]
    fn qwen3_tts_instruction_prompt_and_cache_parity() {
        instruction_parity(true);
    }
    #[test]
    #[ignore = "Requires 1.7B checkpoint (any supported precision) and instruction cases"]
    fn qwen3_tts_instruction_cache_parity() {
        instruction_parity(false);
    }
    fn instruction_parity(compare_reference: bool) {
        let root = std::env::var("TTS_TEST_MODEL").unwrap();
        let fixture_dir = std::env::var("TTS_TEST_GOLDENS").unwrap();
        let (model, _) = NativeModel::load(Path::new(&root)).unwrap();
        let cases: Vec<serde_json::Value> =
            read_json(&Path::new(&fixture_dir).join("cases.json")).unwrap();
        let fixtures =
            mlx_core::engine::persistence::load_all_safetensors(Path::new(&fixture_dir), false)
                .unwrap();
        let cancelled = AtomicBool::new(false);
        let mut cache = PrefixCache::new(CachePolicy {
            enabled: true,
            max_entries: 1,
            ..Default::default()
        });
        // A/A/B/A covers a hit and eviction, with two continuations of each prefix.
        for index in [0, 0, 1, 0] {
            let c = &cases[index];
            let mut options = Options {
                voice: c["voice"].as_str().map(str::to_owned),
                language: c["language"].as_str().map(str::to_owned),
                ..Default::default()
            };
            if model.config.tts_model_type == "voice_design" {
                options.voice_description = c["instruct"].as_str().map(str::to_owned);
            } else {
                options.instruct = c["instruct"].as_str().map(str::to_owned);
            }
            let ids = model.instruction_tokens(&options).unwrap();
            let expected_ids: Vec<i32> = serde_json::from_value(c["tokens"].clone()).unwrap();
            assert_eq!(ids, expected_ids);
            let text = c["text"].as_str().unwrap();
            let (prompt, trailing, pad) = model.prepare(text, &options).unwrap();
            if compare_reference {
                // Reference fixtures and checkpoint must use the same precision.
                // Quantization error is not an instruction-cache tolerance.
                for (name, value) in [("prompt", &prompt), ("trailing", &trailing), ("pad", &pad)] {
                    compare(value, &fixtures[&format!("{index}.{name}")], name);
                }
            }
            let (_full_hidden, logits) = model
                .talker
                .forward_step_with_logits(
                    &prompt,
                    &mut model.talker.state(),
                    model.head.as_ref(),
                    false,
                )
                .unwrap();
            if compare_reference {
                compare(
                    &logits,
                    &fixtures[&format!("{index}.logits")],
                    "teacher logits",
                );
            }
            let (body, _, _) = model.prepare_body(text, &options).unwrap();
            let mut state = cache
                .prepare(&ids, &model.talker, || model.text_embed(&ids), &cancelled)
                .unwrap();
            assert_eq!(cache.usage().0, 1);
            assert!(cache.usage().1 <= 64 * 1024 * 1024);
            let (hidden, body_logits) = model
                .talker
                .forward_step_with_logits(&body, &mut state, model.head.as_ref(), false)
                .unwrap();
            let actual = last(&body_logits).unwrap();
            compare(&actual, &last(&logits).unwrap(), "cached logits");
            // A continuation cannot change the snapshot or its absolute positions.
            model.talker.forward(&pad, &mut state).unwrap().eval();
            let mut next = cache
                .prepare(&ids, &model.talker, || model.text_embed(&ids), &cancelled)
                .unwrap();
            let second = model.talker.forward(&body, &mut next).unwrap();
            compare(&second, &hidden, "independent cache continuation");
        }
        let ids = model
            .tokenizer
            .encode("<|im_start|>user\nAnother style.<|im_end|>\n")
            .unwrap();
        let mut bounded = PrefixCache::new(CachePolicy {
            enabled: true,
            max_bytes: 1,
            max_entries: 1,
        });
        bounded
            .prepare(&ids, &model.talker, || model.text_embed(&ids), &cancelled)
            .unwrap();
        assert_eq!(bounded.usage(), (0, 0));
        let mut disabled = PrefixCache::new(CachePolicy {
            enabled: true,
            max_entries: 0,
            ..Default::default()
        });
        assert!(!disabled.enabled());
        disabled
            .prepare(&ids, &model.talker, || model.text_embed(&ids), &cancelled)
            .unwrap();
        assert_eq!(disabled.usage(), (0, 0));
        cancelled.store(true, Ordering::Release);
        assert!(
            cache
                .prepare(&ids, &model.talker, || model.text_embed(&ids), &cancelled)
                .is_err()
        );
        cancelled.store(false, Ordering::Release);
        cache
            .prepare(&ids, &model.talker, || model.text_embed(&ids), &cancelled)
            .unwrap();
    }
}

mod decode_limit_tests {
    use super::*;
    use mlx_core::cache_limit::DECODE_CACHE_LIMIT_FLOOR;

    #[test]
    fn qwen3_tts_step_transient_scales_with_chunk_geometry() {
        let model: ModelConfig = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../mlx-core/src/models/qwen3_tts/fixtures/base.json"
        )))
        .unwrap();
        let codec: CodecConfig = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../mlx-core/src/models/qwen3_tts/fixtures/codec.json"
        )))
        .unwrap();
        // Default chunk geometry stays inside the floor: the repriced estimate
        // (codec f32 scratch + widest conv-stack map) is ~24 MiB at cf=2.
        for chunk_frames in [1usize, 2, 4] {
            let transient = tts_step_transient(&model, &codec, chunk_frames);
            assert!(
                transient > 0 && transient < DECODE_CACHE_LIMIT_FLOOR,
                "chunk_frames={chunk_frames}: {transient}"
            );
            assert_eq!(
                mlx_core::cache_limit::decode_cache_limit(transient),
                DECODE_CACHE_LIMIT_FLOOR
            );
        }
        // A large chunk prices the ~11.3 MiB/frame conv-stack map honestly, so
        // the estimate crosses the 2x binding point instead of never binding.
        let wide = tts_step_transient(&model, &codec, 8);
        assert!(wide.saturating_mul(2) > DECODE_CACHE_LIMIT_FLOOR);
        assert!(mlx_core::cache_limit::decode_cache_limit(wide) > DECODE_CACHE_LIMIT_FLOOR);
        // The estimate must track the codec chunk it prices.
        assert!(wide > tts_step_transient(&model, &codec, 1));
    }
}

mod compiled_predictor_tests {
    use super::*;
    use mlx_core::models::qwen3_tts::config::PredictorConfig;
    use std::collections::HashMap;

    fn build_synthetic_predictor(
        talker_hidden: i64,
        pred_hidden: i64,
        num_code_groups: usize,
        vocab_size: usize,
    ) -> Result<(CodePredictor, CodePredictor)> {
        let head_dim = 128i64;
        let num_heads = 2i64;
        let num_kv_heads = 1i64;
        let intermediate_size = pred_hidden * 2;
        let num_layers = 2usize;
        let p_cfg = PredictorConfig {
            transformer: TransformerConfig {
                hidden_size: pred_hidden,
                intermediate_size,
                num_hidden_layers: num_layers,
                num_attention_heads: num_heads,
                num_key_value_heads: num_kv_heads,
                head_dim,
                hidden_act: "silu".to_string(),
                rms_norm_eps: 1e-6,
                rope_theta: 1e6,
                max_position_embeddings: 64,
                attention_bias: false,
                sliding_window: None,
            },
            vocab_size,
            num_code_groups,
        };
        let make_bf16 = |shape: &[i64], seed: f32| -> MxArray {
            let n: i64 = shape.iter().product();
            let vals: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + seed) * 0.137).sin() * 0.12)
                .collect();
            let a = MxArray::from_float32(&vals, shape)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            a.eval();
            a
        };
        let make_norm = |dim: i64, seed: f32| -> MxArray {
            let vals: Vec<f32> = (0..dim)
                .map(|i| 0.9 + ((i as f32 + seed) * 0.09).cos() * 0.1)
                .collect();
            let a = MxArray::from_float32(&vals, &[dim])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            a.eval();
            a
        };
        let mut tensors = HashMap::new();
        tensors.insert(
            "talker.model.codec_embedding.weight".into(),
            make_bf16(&[vocab_size as i64 + 16, talker_hidden], 1.0),
        );
        for l in 0..num_layers {
            let p = format!("talker.code_predictor.model.layers.{l}");
            let s = (l as f32 + 1.0) * 11.0;
            tensors.insert(
                format!("{p}.input_layernorm.weight"),
                make_norm(pred_hidden, s),
            );
            tensors.insert(
                format!("{p}.post_attention_layernorm.weight"),
                make_norm(pred_hidden, s + 1.0),
            );
            tensors.insert(
                format!("{p}.self_attn.q_proj.weight"),
                make_bf16(&[num_heads * head_dim, pred_hidden], s + 2.0),
            );
            tensors.insert(
                format!("{p}.self_attn.k_proj.weight"),
                make_bf16(&[num_kv_heads * head_dim, pred_hidden], s + 3.0),
            );
            tensors.insert(
                format!("{p}.self_attn.v_proj.weight"),
                make_bf16(&[num_kv_heads * head_dim, pred_hidden], s + 4.0),
            );
            tensors.insert(
                format!("{p}.self_attn.o_proj.weight"),
                make_bf16(&[pred_hidden, num_heads * head_dim], s + 5.0),
            );
            tensors.insert(
                format!("{p}.self_attn.q_norm.weight"),
                make_norm(head_dim, s + 6.0),
            );
            tensors.insert(
                format!("{p}.self_attn.k_norm.weight"),
                make_norm(head_dim, s + 7.0),
            );
            tensors.insert(
                format!("{p}.mlp.gate_proj.weight"),
                make_bf16(&[intermediate_size, pred_hidden], s + 8.0),
            );
            tensors.insert(
                format!("{p}.mlp.up_proj.weight"),
                make_bf16(&[intermediate_size, pred_hidden], s + 9.0),
            );
            tensors.insert(
                format!("{p}.mlp.down_proj.weight"),
                make_bf16(&[pred_hidden, intermediate_size], s + 10.0),
            );
        }
        tensors.insert(
            "talker.code_predictor.model.norm.weight".into(),
            make_norm(pred_hidden, 50.0),
        );
        if talker_hidden != pred_hidden {
            tensors.insert(
                "talker.code_predictor.small_to_mtp_projection.weight".into(),
                make_bf16(&[pred_hidden, talker_hidden], 60.0),
            );
            tensors.insert(
                "talker.code_predictor.small_to_mtp_projection.bias".into(),
                make_bf16(&[pred_hidden], 61.0),
            );
        }
        for i in 0..num_code_groups - 1 {
            let s = 100.0 + i as f32 * 3.0;
            tensors.insert(
                format!("talker.code_predictor.model.codec_embedding.{i}.weight"),
                make_bf16(&[vocab_size as i64, talker_hidden], s),
            );
            tensors.insert(
                format!("talker.code_predictor.lm_head.{i}.weight"),
                make_bf16(&[vocab_size as i64, pred_hidden], s + 1.5),
            );
        }
        let weights = Weights::from_tensors_for_test(tensors);
        let (fused, fused_tables) = CodePredictor::load_deferred(
            &weights,
            talker_hidden,
            DType::BFloat16,
            num_code_groups,
            &p_cfg,
        )?;
        let (eager, eager_tables) = CodePredictor::load_deferred_with_backend(
            &weights,
            talker_hidden,
            DType::BFloat16,
            num_code_groups,
            &p_cfg,
            false,
        )?;
        let mut to_eval: Vec<&MxArray> = Vec::new();
        to_eval.extend(weights.tensors.values());
        fused.collect_derived(&mut to_eval);
        eager.collect_derived(&mut to_eval);
        to_eval.extend(fused_tables.iter());
        to_eval.extend(eager_tables.iter());
        eval_chunks(&to_eval)?;
        for arr in &to_eval {
            assert!(
                arr.is_available(),
                "captured predictor weight must be materialized"
            );
        }
        Ok((fused, eager))
    }

    #[test]
    fn qwen3_tts_fused_15_step_predictor_parity_and_zero_input_free_ops() -> Result<()> {
        // Cover both 0.6B (no projection) and 1.7B (F32 pre-projected small_to_mtp_projection).
        for (label, talker_hidden, pred_hidden) in [("0.6b", 128i64, 128i64), ("1.7b", 256, 128)] {
            let (fused, eager) = build_synthetic_predictor(talker_hidden, pred_hidden, 16, 64)?;
            assert!(
                fused.has_fused_plan(),
                "{label}: fused predictor plan must activate"
            );
            assert!(
                !fused.has_eager_fallback(),
                "{label}: fused predictor must not retain eager fallback weights"
            );
            let eager_ref = eager
                .eager()
                .expect("eager predictor must use eager backend");
            assert_eq!(
                eager_ref.projected_codec_embedding.is_some(),
                talker_hidden != pred_hidden
            );
            assert_eq!(
                eager_ref.projected_residual_embeddings.len(),
                if talker_hidden != pred_hidden { 14 } else { 0 }
            );

            // On 1.7B, verify F32-accumulated pre-projected lookup rounds the matmul
            // output to BF16 before adding bias (matching single-row F32 GEMV->BF16 + bias
            // bit-for-bit) and stays within 1 BF16 ULP of M=1 BF16 GEMV + bias.
            if let (Some(proj), Some(proj_codec)) =
                (&eager_ref.projection, &eager_ref.projected_codec_embedding)
            {
                let idx = MxArray::from_int32(&[7], &[1, 1])?;
                let from_table = proj_codec.forward(&idx)?.to_float32_vec()?;
                let row = eager.codec_embedding.forward(&idx)?;
                let mut ref_row = row
                    .astype(DType::Float32)?
                    .matmul(
                        &proj
                            .get_weight()
                            .astype(DType::Float32)?
                            .transpose(Some(&[1, 0]))?,
                    )?
                    .astype(DType::BFloat16)?;
                if let Some(b) = proj.get_bias() {
                    ref_row = ref_row.add(&b)?;
                }
                let from_f32_row = ref_row.astype(DType::BFloat16)?.to_float32_vec()?;
                assert_eq!(
                    from_table, from_f32_row,
                    "1.7B pre-projected codec embedding must match single-row F32 GEMV->BF16+bias bit-for-bit"
                );
                let from_gemv = proj.forward(&row)?.to_float32_vec()?;
                let max_diff = from_table
                    .iter()
                    .zip(&from_gemv)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff <= 1e-2,
                    "1.7B F32 pre-projected codec embedding drifted from M=1 GEMV: max_diff={max_diff}"
                );
            }

            // Verify both greedy and stochastic (with top_k + top_p), including
            // in-place KV buffer reuse across frames and zero lazy constants on
            // steady-state frames.
            for (temp, top_k, top_p) in [(0.0, 0, 1.0), (0.9, 32, 0.9)] {
                let mut fused_state: Option<Vec<AttentionState>> = None;
                let mut eager_state = None;
                for call in 0..3 {
                    let h_vals: Vec<f32> = (0..talker_hidden)
                        .map(|i| ((i as f32 + call as f32 * 5.0) * 0.23).sin() * 0.5)
                        .collect();
                    let hidden = MxArray::from_float32(&h_vals, &[1, 1, talker_hidden])?
                        .astype(DType::BFloat16)?;
                    hidden.eval();
                    let tok0 = MxArray::from_int32(&[3 + call * 7], &[1, 1])?;
                    tok0.eval();
                    let seeds: Vec<u64> = (0..15)
                        .map(|i| 1000 + call as u64 * 100 + i as u64)
                        .collect();
                    let keys = explicit_keys_batch(&seeds)?;
                    keys.eval();

                    let prev_kv: Vec<MxArray> = fused_state
                        .as_ref()
                        .map(|states| {
                            states
                                .iter()
                                .flat_map(|s| {
                                    [s.kv.keys_ref().cloned(), s.kv.values_ref().cloned()]
                                })
                                .flatten()
                                .collect()
                        })
                        .unwrap_or_default();

                    let (c_all, c_embed) = fused.predict(
                        &hidden,
                        &tok0,
                        &keys,
                        temp,
                        top_k,
                        top_p,
                        &mut fused_state,
                    )?;
                    if call >= 1 {
                        let mut inputs: Vec<&MxArray> = vec![&hidden, &tok0, &keys];
                        inputs.extend(prev_kv.iter());
                        let (free_count, free_names) =
                            mlx_core::compiled_graph::input_free_ops(&[&c_all, &c_embed], &inputs);
                        assert_eq!(
                            free_count, 0,
                            "{label} temp={temp} call={call} recomputes lazy constants or allocates KV buffers: {free_names}"
                        );
                    }

                    let (e_all, e_embed) = eager.predict(
                        &hidden,
                        &tok0,
                        &keys,
                        temp,
                        top_k,
                        top_p,
                        &mut eager_state,
                    )?;
                    assert_eq!(c_all.shape()?.as_ref(), &[1, 1, 16]);
                    assert_eq!(c_embed.shape()?.as_ref(), &[1, 1, talker_hidden]);
                    assert_eq!(
                        c_all.to_int32()?.as_ref(),
                        e_all.to_int32()?.as_ref(),
                        "{label} temp={temp} call={call}: fused vs eager tokens diverged"
                    );
                    let cv = c_embed.astype(DType::Float32)?.to_float32_vec()?;
                    let ev = e_embed.astype(DType::Float32)?.to_float32_vec()?;
                    let max_diff = cv
                        .iter()
                        .zip(&ev)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_diff < 0.05,
                        "{label} temp={temp} call={call}: fused vs eager embed max_diff={max_diff}"
                    );
                }
            }

            // Prove stochastic replay does not freeze RNG keys.
            let h = MxArray::from_float32(
                &vec![0.1f32; talker_hidden as usize],
                &[1, 1, talker_hidden],
            )?
            .astype(DType::BFloat16)?;
            let tok0 = MxArray::from_int32(&[5], &[1, 1])?;
            let mut distinct_code1 = std::collections::HashSet::new();
            let mut rng_state = None;
            for draw_idx in 0..16u64 {
                let seeds: Vec<u64> = (0..15).map(|i| 9000 + draw_idx * 31 + i as u64).collect();
                let keys = explicit_keys_batch(&seeds)?;
                let (all, _) = fused.predict(&h, &tok0, &keys, 1.0, 0, 1.0, &mut rng_state)?;
                distinct_code1.insert(all.to_int32()?[1]);
            }
            assert!(
                distinct_code1.len() >= 4,
                "{label}: fused predictor froze RNG keys ({distinct_code1:?})"
            );
        }
        Ok(())
    }

    #[test]
    fn qwen3_tts_fused_predictor_quantized_biased_fp16_sidecar_parity() -> Result<()> {
        use mlx_core::models::qwen3_tts::weights::Quantization;

        let quantize_affine_f16 = |w_f16: &MxArray, group_size: i32, bits: i32| {
            let mode_c = CString::new("affine").unwrap();
            let mut w_ptr = ptr::null_mut();
            let mut s_ptr = ptr::null_mut();
            let mut b_ptr = ptr::null_mut();
            let ok = unsafe {
                mlx_sys::mlx_quantize(
                    w_f16.as_raw_ptr(),
                    group_size,
                    bits,
                    mode_c.as_ptr(),
                    &mut w_ptr,
                    &mut s_ptr,
                    &mut b_ptr,
                )
            };
            assert!(ok, "mlx_quantize failed");
            let w = MxArray::from_handle(w_ptr, "test_quant_w").unwrap();
            let s = MxArray::from_handle(s_ptr, "test_quant_s").unwrap();
            let b = MxArray::from_handle(b_ptr, "test_quant_b").unwrap();
            assert_eq!(s.dtype().unwrap(), DType::Float16);
            assert_eq!(b.dtype().unwrap(), DType::Float16);
            (w, s, b)
        };

        let talker_hidden = 256i64;
        let pred_hidden = 128i64;
        let head_dim = 128i64;
        let num_heads = 2i64;
        let num_kv_heads = 1i64;
        let intermediate_size = 256i64;
        let num_layers = 1usize;
        let num_code_groups = 3usize;
        let vocab_size = 64usize;

        for (group_size, bits) in [(64i32, 4i32), (32, 8), (64, 8)] {
            let p_cfg = PredictorConfig {
                transformer: TransformerConfig {
                    hidden_size: pred_hidden,
                    intermediate_size,
                    num_hidden_layers: num_layers,
                    num_attention_heads: num_heads,
                    num_key_value_heads: num_kv_heads,
                    head_dim,
                    hidden_act: "silu".to_string(),
                    rms_norm_eps: 1e-6,
                    rope_theta: 1e6,
                    max_position_embeddings: 64,
                    attention_bias: false,
                    sliding_window: None,
                },
                vocab_size,
                num_code_groups,
            };

            let ones_bf16 = |shape: &[i64]| -> MxArray {
                let n: usize = shape.iter().product::<i64>() as usize;
                MxArray::from_float32(&vec![1.0f32; n], shape)
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap()
            };
            let zeros_bf16 = |shape: &[i64]| -> MxArray {
                let n: usize = shape.iter().product::<i64>() as usize;
                MxArray::from_float32(&vec![0.0f32; n], shape)
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap()
            };
            let eye_bf16 = |rows: i64, cols: i64| -> MxArray {
                let mut v = vec![0.0f32; (rows * cols) as usize];
                for i in 0..rows.min(cols) {
                    v[(i * cols + i) as usize] = 1.0;
                }
                MxArray::from_float32(&v, &[rows, cols])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap()
            };

            let mut tensors = HashMap::new();
            // Embeddings near +1.0 so projected & RMS-normed activations stay near +1.0.
            let emb_vals: Vec<f32> = (0..(vocab_size as i64 + 16) * talker_hidden)
                .map(|i| 1.0 + ((i % 13) as f32 - 6.0) * 0.002)
                .collect();
            tensors.insert(
                "talker.model.codec_embedding.weight".into(),
                MxArray::from_float32(&emb_vals, &[vocab_size as i64 + 16, talker_hidden])?
                    .astype(DType::BFloat16)?,
            );

            // Single pass-through-friendly layer (q=k=0 -> uniform attention over
            // [h_proj, e0_proj]; v=I, o=[I, 0], mlp=0) so every dot product has <=1
            // nonzero term and any difference comes solely from quantized biased linears.
            let lp = "talker.code_predictor.model.layers.0";
            tensors.insert(
                format!("{lp}.input_layernorm.weight"),
                ones_bf16(&[pred_hidden]),
            );
            tensors.insert(
                format!("{lp}.post_attention_layernorm.weight"),
                ones_bf16(&[pred_hidden]),
            );
            tensors.insert(
                format!("{lp}.self_attn.q_proj.weight"),
                zeros_bf16(&[num_heads * head_dim, pred_hidden]),
            );
            tensors.insert(
                format!("{lp}.self_attn.k_proj.weight"),
                zeros_bf16(&[num_kv_heads * head_dim, pred_hidden]),
            );
            tensors.insert(
                format!("{lp}.self_attn.v_proj.weight"),
                eye_bf16(num_kv_heads * head_dim, pred_hidden),
            );
            tensors.insert(
                format!("{lp}.self_attn.o_proj.weight"),
                eye_bf16(pred_hidden, num_heads * head_dim),
            );
            tensors.insert(
                format!("{lp}.self_attn.q_norm.weight"),
                ones_bf16(&[head_dim]),
            );
            tensors.insert(
                format!("{lp}.self_attn.k_norm.weight"),
                ones_bf16(&[head_dim]),
            );
            tensors.insert(
                format!("{lp}.mlp.gate_proj.weight"),
                zeros_bf16(&[intermediate_size, pred_hidden]),
            );
            tensors.insert(
                format!("{lp}.mlp.up_proj.weight"),
                zeros_bf16(&[intermediate_size, pred_hidden]),
            );
            tensors.insert(
                format!("{lp}.mlp.down_proj.weight"),
                zeros_bf16(&[pred_hidden, intermediate_size]),
            );
            tensors.insert(
                "talker.code_predictor.model.norm.weight".into(),
                ones_bf16(&[pred_hidden]),
            );

            // Biased affine quantized small_to_mtp_projection with FP16 scales/biases.
            // For hidden ≈ +1.0, QMM produces FP32 ~64.0 + small_delta (< 0.25, i.e.
            // < 0.5 BF16 ULP at 64.0) and linear bias cancels -64.0. Casting QMM to
            // BF16 before adding bias would collapse every channel to 0.0.
            let mut proj_w_vals = Vec::with_capacity((pred_hidden * talker_hidden) as usize);
            for r in 0..pred_hidden {
                let delta = 0.0001 + (r as f32 / pred_hidden as f32) * 0.0004;
                for c in 0..talker_hidden {
                    let jitter = if c % 2 == 0 { 0.0 } else { 0.00005 };
                    proj_w_vals.push(0.25 + delta + jitter);
                }
            }
            let proj_w_f16 = MxArray::from_float32(&proj_w_vals, &[pred_hidden, talker_hidden])?
                .astype(DType::Float16)?;
            let (proj_qw, proj_qs, proj_qb) = quantize_affine_f16(&proj_w_f16, group_size, bits);
            let proj_linear_bias =
                MxArray::from_float32(&vec![-64.0f32; pred_hidden as usize], &[pred_hidden])?
                    .astype(DType::BFloat16)?;
            tensors.insert(
                "talker.code_predictor.small_to_mtp_projection.weight".into(),
                proj_qw.clone(),
            );
            tensors.insert(
                "talker.code_predictor.small_to_mtp_projection.scales".into(),
                proj_qs.clone(),
            );
            tensors.insert(
                "talker.code_predictor.small_to_mtp_projection.biases".into(),
                proj_qb.clone(),
            );
            tensors.insert(
                "talker.code_predictor.small_to_mtp_projection.bias".into(),
                proj_linear_bias.clone(),
            );

            // Residual embeddings and biased affine quantized lm_heads with FP16
            // scales/biases, each crafted with a distinct winning row whose margin
            // (~0.15) is < 0.5 BF16 ULP at 64.0 and cancelled by linear bias -64.0.
            let expected_winners = [41i32, 29i32];
            for (step_idx, &winner) in expected_winners.iter().enumerate() {
                let res_vals: Vec<f32> = (0..(vocab_size as i64) * talker_hidden)
                    .map(|i| 1.0 + ((i + step_idx as i64 * 17) % 11) as f32 * 0.001)
                    .collect();
                tensors.insert(
                    format!("talker.code_predictor.model.codec_embedding.{step_idx}.weight"),
                    MxArray::from_float32(&res_vals, &[vocab_size as i64, talker_hidden])?
                        .astype(DType::BFloat16)?,
                );

                let mut head_w_vals = Vec::with_capacity(vocab_size * pred_hidden as usize);
                for r in 0..vocab_size {
                    let row_delta = if r as i32 == winner {
                        0.0012
                    } else {
                        (r as f32 / vocab_size as f32) * 0.0006
                    };
                    for c in 0..pred_hidden {
                        let jitter = if c % 2 == 0 { 0.0 } else { 0.00005 };
                        head_w_vals.push(0.5 + row_delta + jitter);
                    }
                }
                let head_w_f16 =
                    MxArray::from_float32(&head_w_vals, &[vocab_size as i64, pred_hidden])?
                        .astype(DType::Float16)?;
                let (hw, hs, hb) = quantize_affine_f16(&head_w_f16, group_size, bits);
                let head_linear_bias =
                    MxArray::from_float32(&vec![-64.0f32; vocab_size], &[vocab_size as i64])?
                        .astype(DType::BFloat16)?;
                tensors.insert(
                    format!("talker.code_predictor.lm_head.{step_idx}.weight"),
                    hw,
                );
                tensors.insert(
                    format!("talker.code_predictor.lm_head.{step_idx}.scales"),
                    hs,
                );
                tensors.insert(
                    format!("talker.code_predictor.lm_head.{step_idx}.biases"),
                    hb,
                );
                tensors.insert(
                    format!("talker.code_predictor.lm_head.{step_idx}.bias"),
                    head_linear_bias,
                );
            }

            let weights = Weights::from_tensors_with_quant_for_test(
                tensors,
                Some(Quantization {
                    group_size,
                    bits,
                    mode: "affine".into(),
                }),
            );
            let (fused, fused_tables) = CodePredictor::load_deferred(
                &weights,
                talker_hidden,
                DType::BFloat16,
                num_code_groups,
                &p_cfg,
            )?;
            let (eager, eager_tables) = CodePredictor::load_deferred_with_backend(
                &weights,
                talker_hidden,
                DType::BFloat16,
                num_code_groups,
                &p_cfg,
                false,
            )?;
            assert!(
                fused.has_fused_plan() && !fused.has_eager_fallback(),
                "quantized biased predictor must activate PredictorFusedPlan without retaining eager fallback"
            );
            let mut to_eval: Vec<&MxArray> = Vec::new();
            to_eval.extend(weights.tensors.values());
            fused.collect_derived(&mut to_eval);
            eager.collect_derived(&mut to_eval);
            to_eval.extend(fused_tables.iter());
            to_eval.extend(eager_tables.iter());
            eval_chunks(&to_eval)?;

            let hidden = ones_bf16(&[1, 1, talker_hidden]);
            hidden.eval();
            let tok0 = MxArray::from_int32(&[5], &[1, 1])?;
            tok0.eval();
            let keys = explicit_keys_batch(&[0, 0])?;
            keys.eval();

            // Self-check that this fixture genuinely distinguishes FP32-bias-then-cast
            // (`Linear::forward`) from premature BF16-cast-then-bias.
            let mode_c = CString::new("affine").unwrap();
            let raw_qmm = MxArray::from_handle(
                unsafe {
                    mlx_sys::mlx_quantized_matmul(
                        hidden.as_raw_ptr(),
                        proj_qw.as_raw_ptr(),
                        proj_qs.as_raw_ptr(),
                        proj_qb.as_raw_ptr(),
                        true,
                        group_size,
                        bits,
                        mode_c.as_ptr(),
                    )
                },
                "test_raw_qmm",
            )?;
            assert_eq!(raw_qmm.dtype()?, DType::Float32);
            let early_cast_proj = raw_qmm
                .astype(DType::BFloat16)?
                .add(&proj_linear_bias)?
                .to_float32_vec()?;
            assert!(
                early_cast_proj.iter().all(|&v| v == 0.0),
                "fixture must collapse under premature BF16 cast before bias add"
            );
            let eager_proj = eager
                .eager()
                .unwrap()
                .projection
                .as_ref()
                .unwrap()
                .forward(&hidden)?
                .to_float32_vec()?;
            assert!(
                eager_proj.iter().all(|&v| v > 0.01),
                "Linear::forward must preserve FP32 precision across linear bias"
            );

            let mut fused_state = None;
            let mut eager_state = None;
            let (c_all, c_embed) =
                fused.predict(&hidden, &tok0, &keys, 0.0, 0, 1.0, &mut fused_state)?;
            let (e_all, e_embed) =
                eager.predict(&hidden, &tok0, &keys, 0.0, 0, 1.0, &mut eager_state)?;

            let c_codes = c_all.to_int32()?.to_vec();
            let e_codes = e_all.to_int32()?.to_vec();
            assert_eq!(
                e_codes,
                vec![5, expected_winners[0], expected_winners[1]],
                "eager Linear::forward must select the FP32-bias-resolved winners"
            );
            assert_eq!(
                c_codes, e_codes,
                "PredictorFusedPlan (g={group_size}, b={bits}) must match eager Linear::forward bit-for-bit on biased quantized FP16-sidecar linears"
            );
            assert_eq!(
                c_embed.astype(DType::Float32)?.to_float32_vec()?,
                e_embed.astype(DType::Float32)?.to_float32_vec()?,
                "PredictorFusedPlan (g={group_size}, b={bits}) summed_embed must match eager bit-for-bit"
            );
        }
        Ok(())
    }

    #[test]
    fn qwen3_tts_precomputed_dense_projection_rounds_matmul_before_bias() -> Result<()> {
        // In BF16, 4.0 has ULP = 2^-5, so 4.0 + 2^-6 ties to even -> 4.0.
        // Adding bias -4.0 AFTER rounding matmul to BF16 yields exact 0.0 (matching
        // `FastLinear::forward`), whereas adding -4.0 in FP32 before casting to BF16
        // would leave 2^-6 = 0.015625.
        let half_ulp_at_4 = 2.0_f32.powi(-6);
        let weight_bf16 = MxArray::from_float32(
            &[
                1.0, 1.0, // lane 0: dot([4.0, 2^-6], [1, 1]) = 4.0 + 2^-6 -> BF16 4.0
                1.0, -1.0, // lane 1: normal values
                0.5, 2.0, // lane 2: normal values
                -1.0, -1.0, // lane 3: dot([4.0, 2^-6], [-1, -1]) = -4.0 - 2^-6 -> BF16 -4.0
            ],
            &[4, 2],
        )?
        .astype(DType::BFloat16)?;
        let table_bf16 = MxArray::from_float32(
            &[
                4.0,
                half_ulp_at_4, // row 0: BF16 cancellation at lanes 0 and 3
                1.5,
                -0.75, // row 1: non-cancellation lanes
                -4.0,
                -half_ulp_at_4, // row 2: opposite sign
            ],
            &[3, 2],
        )?
        .astype(DType::BFloat16)?;

        // Case 1: BF16 bias (standard 1.7B dense checkpoint).
        let bias_bf16 =
            MxArray::from_float32(&[-4.0, 0.5, -0.25, 4.0], &[4])?.astype(DType::BFloat16)?;
        let proj_bf16 =
            FastLinear::from_linear(Linear::from_weights(&weight_bf16, Some(&bias_bf16))?)?;
        let wt_f32 = dense_projection_wt_f32(&proj_bf16)?;
        let precomputed =
            project_embedding_table(&table_bf16, &proj_bf16, Some(&wt_f32), DType::BFloat16)?;
        let precomputed_no_cache =
            project_embedding_table(&table_bf16, &proj_bf16, None, DType::BFloat16)?;
        assert_eq!(precomputed.dtype()?, DType::BFloat16);
        assert_eq!(
            precomputed.to_uint16_native()?,
            precomputed_no_cache.to_uint16_native()?
        );

        let precomputed_vals = precomputed.to_float32_vec()?;
        assert_eq!(
            precomputed_vals[0], 0.0,
            "BF16 matmul must round 4.0 + 2^-6 to 4.0 before adding -4.0 bias"
        );
        assert_eq!(
            precomputed_vals[3], 0.0,
            "BF16 matmul must round -4.0 - 2^-6 to -4.0 before adding +4.0 bias"
        );

        for row_idx in 0..3i64 {
            let single_row = table_bf16.slice_axis(0, row_idx, row_idx + 1)?;
            let pre_row = precomputed.slice_axis(0, row_idx, row_idx + 1)?;
            let eager_row = proj_bf16.forward(&single_row)?;
            assert_eq!(eager_row.dtype()?, DType::BFloat16);
            assert_eq!(
                pre_row.to_uint16_native()?,
                eager_row.to_uint16_native()?,
                "BF16 precomputed row {row_idx} must match FastLinear::forward bit-for-bit"
            );
        }

        // Case 2: mixed-dtype FP32 bias on BF16 weight/table.
        // Matmul rounds to BF16 (4.0) first, then adding FP32 bias (-4.0 + 2^-10)
        // promotes to FP32 and yields exact 2^-10 (neither 2^-6 + 2^-10 nor 0.0).
        let small_f32 = 2.0_f32.powi(-10);
        let bias_f32 = MxArray::from_float32(
            &[-4.0 + small_f32, 0.5 + small_f32, -0.25, 4.0 - small_f32],
            &[4],
        )?;
        let proj_mixed =
            FastLinear::from_linear(Linear::from_weights(&weight_bf16, Some(&bias_f32))?)?;
        let wt_mixed = dense_projection_wt_f32(&proj_mixed)?;

        for decoder_dtype in [DType::Float32, DType::BFloat16] {
            let pre_mixed =
                project_embedding_table(&table_bf16, &proj_mixed, Some(&wt_mixed), decoder_dtype)?;
            assert_eq!(pre_mixed.dtype()?, decoder_dtype);
            let pre_vals = pre_mixed.to_float32_vec()?;
            assert_eq!(
                pre_vals[0], small_f32,
                "mixed FP32 bias lane 0 must yield exact 2^-10 for decoder_dtype={decoder_dtype:?}"
            );
            for row_idx in 0..3i64 {
                let single_row = table_bf16.slice_axis(0, row_idx, row_idx + 1)?;
                let pre_row = pre_mixed.slice_axis(0, row_idx, row_idx + 1)?;
                let mut eager_row = proj_mixed.forward(&single_row)?;
                assert_eq!(eager_row.dtype()?, DType::Float32);
                if decoder_dtype != DType::Float32 {
                    eager_row = eager_row.astype(decoder_dtype)?;
                }
                assert_eq!(
                    pre_row
                        .to_float32_vec()?
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    eager_row
                        .to_float32_vec()?
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    "mixed FP32 bias row {row_idx} decoder_dtype={decoder_dtype:?} must match FastLinear::forward bit-for-bit"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn qwen3_tts_step0_dtype_promotion_preprojected_codec_table_matches_cat_projection()
    -> Result<()> {
        // In BF16, 4.0 + 2^-6 rounds to 4.0, so adding bias -4.0 after BF16
        // matmul collapses lane 0 to 0.0. When step 0 concatenates an FP32
        // `hidden` with a BF16 `codec_embedding` (or vice versa), MLX promotes
        // both rows to FP32 BEFORE `projection`, preserving exact 2^-6 = 0.015625
        // both before and after casting to `decoder_dtype` (BF16 or FP32).
        let half_ulp_at_4 = 2.0_f32.powi(-6);
        let weight_bf16 = MxArray::from_float32(
            &[
                1.0, 1.0, // lane 0: dot([4.0, 2^-6], [1, 1]) = 4.0 + 2^-6
                1.0, -1.0, // lane 1: non-cancellation
                0.5, 2.0, // lane 2: non-cancellation
                -1.0, -1.0, // lane 3: dot([4.0, 2^-6], [-1, -1]) = -4.0 - 2^-6
            ],
            &[4, 2],
        )?
        .astype(DType::BFloat16)?;
        let bias_bf16 =
            MxArray::from_float32(&[-4.0, 0.5, -0.25, 4.0], &[4])?.astype(DType::BFloat16)?;
        let proj_bf16 =
            FastLinear::from_linear(Linear::from_weights(&weight_bf16, Some(&bias_bf16))?)?;
        let wt_f32 = dense_projection_wt_f32(&proj_bf16)?;

        let codec_table_bf16 = MxArray::from_float32(
            &[
                4.0,
                half_ulp_at_4, // token 0: cancellation at lanes 0 and 3
                1.5,
                -0.75, // token 1: general row
                -4.0,
                -half_ulp_at_4, // token 2: opposite-sign cancellation
            ],
            &[3, 2],
        )?
        .astype(DType::BFloat16)?;
        let hidden_f32 = MxArray::from_float32(&[0.25, -0.5], &[1, 1, 2])?;

        // Step 0 promotion dtype: FP32 hidden + BF16 codec_embedding -> FP32.
        let step0_dtype = dense_matmul_dtype(hidden_f32.dtype()?, codec_table_bf16.dtype()?);
        assert_eq!(step0_dtype, DType::Float32);
        let promoted_table = codec_table_bf16.astype(step0_dtype)?;

        for decoder_dtype in [DType::Float32, DType::BFloat16] {
            let preprojected =
                project_embedding_table(&promoted_table, &proj_bf16, Some(&wt_f32), decoder_dtype)?;
            assert_eq!(preprojected.dtype()?, decoder_dtype);
            // Token 0 must retain exact 2^-6 and -2^-6 (NOT collapse to 0.0).
            let tok0_vals = preprojected.slice_axis(0, 0, 1)?.to_float32_vec()?;
            assert_eq!(
                tok0_vals[0], half_ulp_at_4,
                "decoder_dtype={decoder_dtype:?}: lane 0 must preserve 2^-6 under FP32 step-0 promotion"
            );
            assert_eq!(
                tok0_vals[3], -half_ulp_at_4,
                "decoder_dtype={decoder_dtype:?}: lane 3 must preserve -2^-6 under FP32 step-0 promotion"
            );

            for tok_idx in 0..3i64 {
                let embed = codec_table_bf16
                    .slice_axis(0, tok_idx, tok_idx + 1)?
                    .reshape(&[1, 1, 2])?;
                let combined = cat(&[&hidden_f32, &embed], 1)?;
                assert_eq!(combined.dtype()?, DType::Float32);
                let mut ref_proj = proj_bf16.forward(&combined)?;
                assert_eq!(ref_proj.dtype()?, DType::Float32);
                if decoder_dtype != DType::Float32 {
                    ref_proj = ref_proj.astype(decoder_dtype)?;
                }
                let ref_row = ref_proj.slice_axis(1, 1, 2)?.reshape(&[4])?;
                let pre_row = preprojected
                    .slice_axis(0, tok_idx, tok_idx + 1)?
                    .reshape(&[4])?;
                assert_eq!(
                    pre_row
                        .to_float32_vec()?
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    ref_row
                        .to_float32_vec()?
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    "tok={tok_idx} decoder_dtype={decoder_dtype:?}: preprojected codec row must match projection(cat([hidden, embed])) bit-for-bit"
                );
            }
        }

        // End-to-end CodePredictor verification (both fused C++ plan and eager
        // Rust fallback) in both mixed-dtype directions:
        //   (a) FP32 talker hidden + BF16 codec_embedding -> promotes codec table
        //   (b) BF16 talker hidden + FP32 codec_embedding -> promotes hidden
        let talker_hidden = 128i64;
        let pred_hidden = 64i64;
        let head_dim = 64i64;
        let num_heads = 1i64;
        let num_kv_heads = 1i64;
        let intermediate_size = 64i64;
        let vocab_size = 16usize;
        let num_code_groups = 2usize;
        let p_cfg = PredictorConfig {
            transformer: TransformerConfig {
                hidden_size: pred_hidden,
                intermediate_size,
                num_hidden_layers: 1,
                num_attention_heads: num_heads,
                num_key_value_heads: num_kv_heads,
                head_dim,
                hidden_act: "silu".to_string(),
                rms_norm_eps: 1e-6,
                rope_theta: 1e6,
                max_position_embeddings: 32,
                attention_bias: false,
                sliding_window: None,
            },
            vocab_size,
            num_code_groups,
        };

        let make_const = |val: f32, shape: &[i64], dt: DType| -> MxArray {
            let n: usize = shape.iter().product::<i64>() as usize;
            let a = MxArray::from_float32(&vec![val; n], shape).unwrap();
            if dt == DType::Float32 {
                a
            } else {
                a.astype(dt).unwrap()
            }
        };
        let make_eye = |rows: i64, cols: i64, dt: DType| -> MxArray {
            let mut v = vec![0.0f32; (rows * cols) as usize];
            for i in 0..rows.min(cols) {
                v[(i * cols + i) as usize] = 1.0;
            }
            let a = MxArray::from_float32(&v, &[rows, cols]).unwrap();
            if dt == DType::Float32 {
                a
            } else {
                a.astype(dt).unwrap()
            }
        };

        for (label, talker_dtype, codec_dtype, decoder_dtype) in [
            (
                "fp32_hidden_bf16_codec_bf16_dec",
                DType::Float32,
                DType::BFloat16,
                DType::BFloat16,
            ),
            (
                "fp32_hidden_bf16_codec_fp32_dec",
                DType::Float32,
                DType::BFloat16,
                DType::Float32,
            ),
            (
                "bf16_hidden_fp32_codec_bf16_dec",
                DType::BFloat16,
                DType::Float32,
                DType::BFloat16,
            ),
        ] {
            let mut tensors = HashMap::new();
            // Projection (BF16 weight + BF16 bias):
            //   lane 0 = x[0] + x[1] - 4.0  (4.0 + 2^-6 - 4.0 = 2^-6 in FP32, 0.0 in BF16)
            //   lane 1 = x[2]               (anchor = 2^-6 so RMSNorm stays bounded)
            let mut proj_w = vec![0.0f32; (pred_hidden * talker_hidden) as usize];
            proj_w[0] = 1.0;
            proj_w[1] = 1.0;
            proj_w[talker_hidden as usize + 2] = 1.0;
            let mut proj_b = vec![0.0f32; pred_hidden as usize];
            proj_b[0] = -4.0;
            tensors.insert(
                "talker.code_predictor.small_to_mtp_projection.weight".into(),
                MxArray::from_float32(&proj_w, &[pred_hidden, talker_hidden])?
                    .astype(DType::BFloat16)?,
            );
            tensors.insert(
                "talker.code_predictor.small_to_mtp_projection.bias".into(),
                MxArray::from_float32(&proj_b, &[pred_hidden])?.astype(DType::BFloat16)?,
            );

            // Put the cancellation triple [4.0, 2^-6, 2^-6] on whichever side
            // is BF16 (so forgetting FP32 promotion collapses lane 0 to 0.0),
            // and [4.0, 0.0, 2^-6] (cancelling to 0.0 on lane 0) on the other.
            let mut codec_vals = vec![0.0f32; (vocab_size as i64 * talker_hidden) as usize];
            let mut hidden_vals = vec![0.0f32; talker_hidden as usize];
            let (bf16_in_codec, bf16_in_hidden) = (
                codec_dtype == DType::BFloat16,
                talker_dtype == DType::BFloat16,
            );
            for tok in 0..vocab_size {
                let row = tok * talker_hidden as usize;
                codec_vals[row] = 4.0;
                codec_vals[row + 1] = if bf16_in_codec { half_ulp_at_4 } else { 0.0 };
                codec_vals[row + 2] = half_ulp_at_4;
            }
            hidden_vals[0] = 4.0;
            hidden_vals[1] = if bf16_in_hidden { half_ulp_at_4 } else { 0.0 };
            hidden_vals[2] = half_ulp_at_4;

            let codec_w = MxArray::from_float32(&codec_vals, &[vocab_size as i64, talker_hidden])?;
            tensors.insert(
                "talker.model.codec_embedding.weight".into(),
                if codec_dtype == DType::Float32 {
                    codec_w
                } else {
                    codec_w.astype(codec_dtype)?
                },
            );

            // Uniform-attention pass-through layer (q=k=0, v=I, o=I, mlp=0) so
            // token 1 output sums both hidden (via uniform attention) and
            // codec_embedding (via residual + attention), exposing lane 0 on
            // either row.
            let lp = "talker.code_predictor.model.layers.0";
            tensors.insert(
                format!("{lp}.input_layernorm.weight"),
                make_const(1.0, &[pred_hidden], decoder_dtype),
            );
            tensors.insert(
                format!("{lp}.post_attention_layernorm.weight"),
                make_const(1.0, &[pred_hidden], decoder_dtype),
            );
            tensors.insert(
                format!("{lp}.self_attn.q_proj.weight"),
                make_const(0.0, &[num_heads * head_dim, pred_hidden], decoder_dtype),
            );
            tensors.insert(
                format!("{lp}.self_attn.k_proj.weight"),
                make_const(0.0, &[num_kv_heads * head_dim, pred_hidden], decoder_dtype),
            );
            tensors.insert(
                format!("{lp}.self_attn.v_proj.weight"),
                make_eye(num_kv_heads * head_dim, pred_hidden, decoder_dtype),
            );
            tensors.insert(
                format!("{lp}.self_attn.o_proj.weight"),
                make_eye(pred_hidden, num_heads * head_dim, decoder_dtype),
            );
            tensors.insert(
                format!("{lp}.self_attn.q_norm.weight"),
                make_const(1.0, &[head_dim], decoder_dtype),
            );
            tensors.insert(
                format!("{lp}.self_attn.k_norm.weight"),
                make_const(1.0, &[head_dim], decoder_dtype),
            );
            tensors.insert(
                format!("{lp}.mlp.gate_proj.weight"),
                make_const(0.0, &[intermediate_size, pred_hidden], decoder_dtype),
            );
            tensors.insert(
                format!("{lp}.mlp.up_proj.weight"),
                make_const(0.0, &[intermediate_size, pred_hidden], decoder_dtype),
            );
            tensors.insert(
                format!("{lp}.mlp.down_proj.weight"),
                make_const(0.0, &[pred_hidden, intermediate_size], decoder_dtype),
            );
            tensors.insert(
                "talker.code_predictor.model.norm.weight".into(),
                make_const(1.0, &[pred_hidden], decoder_dtype),
            );
            tensors.insert(
                "talker.code_predictor.model.codec_embedding.0.weight".into(),
                make_const(0.0, &[vocab_size as i64, talker_hidden], codec_dtype),
            );
            // lm_head.0: row 7 reads lane 0 (wins when FP32 promotion keeps 2^-6),
            // row 3 reads 0.25 * lane 1 (wins if lane 0 collapsed to 0.0).
            let mut head_w = vec![0.0f32; vocab_size * pred_hidden as usize];
            head_w[7 * pred_hidden as usize] = 1.0;
            head_w[3 * pred_hidden as usize + 1] = 0.25;
            let head_arr = MxArray::from_float32(&head_w, &[vocab_size as i64, pred_hidden])?;
            tensors.insert(
                "talker.code_predictor.lm_head.0.weight".into(),
                if decoder_dtype == DType::Float32 {
                    head_arr
                } else {
                    head_arr.astype(decoder_dtype)?
                },
            );

            let weights = Weights::from_tensors_for_test(tensors);
            let (fused, fused_tables) = CodePredictor::load_deferred(
                &weights,
                talker_hidden,
                talker_dtype,
                num_code_groups,
                &p_cfg,
            )?;
            let (eager, eager_tables) = CodePredictor::load_deferred_with_backend(
                &weights,
                talker_hidden,
                talker_dtype,
                num_code_groups,
                &p_cfg,
                false,
            )?;
            let mut to_eval: Vec<&MxArray> = Vec::new();
            to_eval.extend(weights.tensors.values());
            fused.collect_derived(&mut to_eval);
            eager.collect_derived(&mut to_eval);
            to_eval.extend(fused_tables.iter());
            to_eval.extend(eager_tables.iter());
            eval_chunks(&to_eval)?;

            let hidden_raw = MxArray::from_float32(&hidden_vals, &[1, 1, talker_hidden])?;
            let hidden = if talker_dtype == DType::Float32 {
                hidden_raw
            } else {
                hidden_raw.astype(talker_dtype)?
            };
            hidden.eval();
            let tok0 = MxArray::from_int32(&[2], &[1, 1])?;
            tok0.eval();
            let keys = explicit_keys_batch(&[0])?;
            keys.eval();

            let mut f_state = None;
            let mut e_state = None;
            let (f_all, _) = fused.predict(&hidden, &tok0, &keys, 0.0, 0, 1.0, &mut f_state)?;
            let (e_all, _) = eager.predict(&hidden, &tok0, &keys, 0.0, 0, 1.0, &mut e_state)?;
            assert_eq!(
                f_all.to_int32()?.to_vec(),
                vec![2, 7],
                "{label}: fused predictor must preserve 2^-6 under step-0 dtype promotion and pick token 7"
            );
            assert_eq!(
                e_all.to_int32()?.to_vec(),
                vec![2, 7],
                "{label}: eager predictor must preserve 2^-6 under step-0 dtype promotion and pick token 7"
            );
        }
        Ok(())
    }

    #[test]
    fn qwen3_tts_fused_talker_and_predictor_drop_eager_weights_dense_and_quantized() -> Result<()> {
        use mlx_core::models::qwen3_tts::weights::Quantization;

        let quantize_affine = |w_bf16: &MxArray, group_size: i32, bits: i32| {
            let mode_c = CString::new("affine").unwrap();
            let mut w_ptr = ptr::null_mut();
            let mut s_ptr = ptr::null_mut();
            let mut b_ptr = ptr::null_mut();
            let ok = unsafe {
                mlx_sys::mlx_quantize(
                    w_bf16.as_raw_ptr(),
                    group_size,
                    bits,
                    mode_c.as_ptr(),
                    &mut w_ptr,
                    &mut s_ptr,
                    &mut b_ptr,
                )
            };
            assert!(ok, "mlx_quantize failed");
            (
                MxArray::from_handle(w_ptr, "test_q_w").unwrap(),
                MxArray::from_handle(s_ptr, "test_q_s").unwrap(),
                MxArray::from_handle(b_ptr, "test_q_b").unwrap(),
            )
        };

        let talker_hidden = 256i64;
        let pred_hidden = 128i64;
        let num_layers = 2usize;
        let num_code_groups = 4usize;
        let talker_vocab = 80i64;
        let pred_vocab = 64usize;
        let group_size = 64i32;
        let bits = 4i32;

        let talker_cfg = TransformerConfig {
            hidden_size: talker_hidden,
            intermediate_size: 256,
            num_hidden_layers: num_layers,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            hidden_act: "silu".to_string(),
            rms_norm_eps: 1e-6,
            rope_theta: 1e6,
            max_position_embeddings: 128,
            attention_bias: false,
            sliding_window: None,
        };
        let pred_cfg = PredictorConfig {
            transformer: TransformerConfig {
                hidden_size: pred_hidden,
                intermediate_size: 256,
                num_hidden_layers: num_layers,
                num_attention_heads: 2,
                num_key_value_heads: 1,
                head_dim: 128,
                hidden_act: "silu".to_string(),
                rms_norm_eps: 1e-6,
                rope_theta: 1e6,
                max_position_embeddings: 64,
                attention_bias: false,
                sliding_window: None,
            },
            vocab_size: pred_vocab,
            num_code_groups,
        };

        let make_bf16 = |shape: &[i64], seed: f32| -> MxArray {
            let n: i64 = shape.iter().product();
            let vals: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + seed) * 0.131).sin() * 0.12)
                .collect();
            let a = MxArray::from_float32(&vals, shape)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            a.eval();
            a
        };
        let make_norm = |dim: i64, seed: f32| -> MxArray {
            let vals: Vec<f32> = (0..dim)
                .map(|i| 0.9 + ((i as f32 + seed) * 0.07).cos() * 0.1)
                .collect();
            let a = MxArray::from_float32(&vals, &[dim])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            a.eval();
            a
        };

        for quantized in [false, true] {
            let label = if quantized { "quant4" } else { "dense_bf16" };
            let mut tensors = HashMap::new();
            let insert_linear = |tensors: &mut HashMap<String, MxArray>,
                                 prefix: &str,
                                 out_dim: i64,
                                 in_dim: i64,
                                 seed: f32| {
                let w = make_bf16(&[out_dim, in_dim], seed);
                if quantized {
                    let (qw, qs, qb) = quantize_affine(&w, group_size, bits);
                    tensors.insert(format!("{prefix}.weight"), qw);
                    tensors.insert(format!("{prefix}.scales"), qs);
                    tensors.insert(format!("{prefix}.biases"), qb);
                } else {
                    tensors.insert(format!("{prefix}.weight"), w);
                }
            };

            // Talker weights
            for l in 0..num_layers {
                let p = format!("talker.model.layers.{l}");
                let s = (l as f32 + 1.0) * 10.0;
                tensors.insert(
                    format!("{p}.input_layernorm.weight"),
                    make_norm(talker_cfg.hidden_size, s),
                );
                tensors.insert(
                    format!("{p}.post_attention_layernorm.weight"),
                    make_norm(talker_cfg.hidden_size, s + 1.0),
                );
                insert_linear(
                    &mut tensors,
                    &format!("{p}.self_attn.q_proj"),
                    talker_cfg.num_attention_heads * talker_cfg.head_dim,
                    talker_cfg.hidden_size,
                    s + 2.0,
                );
                insert_linear(
                    &mut tensors,
                    &format!("{p}.self_attn.k_proj"),
                    talker_cfg.num_key_value_heads * talker_cfg.head_dim,
                    talker_cfg.hidden_size,
                    s + 3.0,
                );
                insert_linear(
                    &mut tensors,
                    &format!("{p}.self_attn.v_proj"),
                    talker_cfg.num_key_value_heads * talker_cfg.head_dim,
                    talker_cfg.hidden_size,
                    s + 4.0,
                );
                insert_linear(
                    &mut tensors,
                    &format!("{p}.self_attn.o_proj"),
                    talker_cfg.hidden_size,
                    talker_cfg.num_attention_heads * talker_cfg.head_dim,
                    s + 5.0,
                );
                tensors.insert(
                    format!("{p}.self_attn.q_norm.weight"),
                    make_norm(talker_cfg.head_dim, s + 6.0),
                );
                tensors.insert(
                    format!("{p}.self_attn.k_norm.weight"),
                    make_norm(talker_cfg.head_dim, s + 7.0),
                );
                insert_linear(
                    &mut tensors,
                    &format!("{p}.mlp.gate_proj"),
                    talker_cfg.intermediate_size,
                    talker_cfg.hidden_size,
                    s + 8.0,
                );
                insert_linear(
                    &mut tensors,
                    &format!("{p}.mlp.up_proj"),
                    talker_cfg.intermediate_size,
                    talker_cfg.hidden_size,
                    s + 9.0,
                );
                insert_linear(
                    &mut tensors,
                    &format!("{p}.mlp.down_proj"),
                    talker_cfg.hidden_size,
                    talker_cfg.intermediate_size,
                    s + 10.0,
                );
            }
            tensors.insert(
                "talker.model.norm.weight".into(),
                make_norm(talker_cfg.hidden_size, 50.0),
            );
            insert_linear(
                &mut tensors,
                "talker.codec_head",
                talker_vocab,
                talker_cfg.hidden_size,
                55.0,
            );

            // CodePredictor weights (1.7B projection)
            tensors.insert(
                "talker.model.codec_embedding.weight".into(),
                make_bf16(&[talker_vocab, talker_hidden], 60.0),
            );
            for l in 0..num_layers {
                let p = format!("talker.code_predictor.model.layers.{l}");
                let s = 100.0 + (l as f32 + 1.0) * 10.0;
                tensors.insert(
                    format!("{p}.input_layernorm.weight"),
                    make_norm(pred_hidden, s),
                );
                tensors.insert(
                    format!("{p}.post_attention_layernorm.weight"),
                    make_norm(pred_hidden, s + 1.0),
                );
                insert_linear(
                    &mut tensors,
                    &format!("{p}.self_attn.q_proj"),
                    pred_cfg.transformer.num_attention_heads * pred_cfg.transformer.head_dim,
                    pred_hidden,
                    s + 2.0,
                );
                insert_linear(
                    &mut tensors,
                    &format!("{p}.self_attn.k_proj"),
                    pred_cfg.transformer.num_key_value_heads * pred_cfg.transformer.head_dim,
                    pred_hidden,
                    s + 3.0,
                );
                insert_linear(
                    &mut tensors,
                    &format!("{p}.self_attn.v_proj"),
                    pred_cfg.transformer.num_key_value_heads * pred_cfg.transformer.head_dim,
                    pred_hidden,
                    s + 4.0,
                );
                insert_linear(
                    &mut tensors,
                    &format!("{p}.self_attn.o_proj"),
                    pred_hidden,
                    pred_cfg.transformer.num_attention_heads * pred_cfg.transformer.head_dim,
                    s + 5.0,
                );
                tensors.insert(
                    format!("{p}.self_attn.q_norm.weight"),
                    make_norm(pred_cfg.transformer.head_dim, s + 6.0),
                );
                tensors.insert(
                    format!("{p}.self_attn.k_norm.weight"),
                    make_norm(pred_cfg.transformer.head_dim, s + 7.0),
                );
                insert_linear(
                    &mut tensors,
                    &format!("{p}.mlp.gate_proj"),
                    pred_cfg.transformer.intermediate_size,
                    pred_hidden,
                    s + 8.0,
                );
                insert_linear(
                    &mut tensors,
                    &format!("{p}.mlp.up_proj"),
                    pred_cfg.transformer.intermediate_size,
                    pred_hidden,
                    s + 9.0,
                );
                insert_linear(
                    &mut tensors,
                    &format!("{p}.mlp.down_proj"),
                    pred_hidden,
                    pred_cfg.transformer.intermediate_size,
                    s + 10.0,
                );
            }
            tensors.insert(
                "talker.code_predictor.model.norm.weight".into(),
                make_norm(pred_hidden, 150.0),
            );
            insert_linear(
                &mut tensors,
                "talker.code_predictor.small_to_mtp_projection",
                pred_hidden,
                talker_hidden,
                160.0,
            );
            tensors.insert(
                "talker.code_predictor.small_to_mtp_projection.bias".into(),
                make_bf16(&[pred_hidden], 161.0),
            );
            for i in 0..num_code_groups - 1 {
                let s = 200.0 + i as f32 * 3.0;
                tensors.insert(
                    format!("talker.code_predictor.model.codec_embedding.{i}.weight"),
                    make_bf16(&[pred_vocab as i64, talker_hidden], s),
                );
                insert_linear(
                    &mut tensors,
                    &format!("talker.code_predictor.lm_head.{i}"),
                    pred_vocab as i64,
                    pred_hidden,
                    s + 1.5,
                );
            }

            let quant = quantized.then(|| Quantization {
                group_size,
                bits,
                mode: "affine".into(),
            });
            let weights = Weights::from_tensors_with_quant_for_test(tensors.clone(), quant.clone());

            let talker_fused = Decoder::load_talker_deferred(
                &weights,
                "talker.model",
                "talker.codec_head",
                &talker_cfg,
            )?;
            let talker_eager = Decoder::load(&weights, "talker.model", &talker_cfg, true, false)?;
            let talker_head = weights.linear("talker.codec_head")?;

            let (pred_fused, projected_tables) = CodePredictor::load_deferred(
                &weights,
                talker_hidden,
                talker_fused.dtype,
                num_code_groups,
                &pred_cfg,
            )?;
            let (pred_eager, eager_tables) = CodePredictor::load_deferred_with_backend(
                &weights,
                talker_hidden,
                talker_fused.dtype,
                num_code_groups,
                &pred_cfg,
                false,
            )?;
            let mut to_eval: Vec<&MxArray> = Vec::new();
            talker_fused.collect_derived(&mut to_eval);
            talker_eager.collect_derived(&mut to_eval);
            pred_fused.collect_derived(&mut to_eval);
            pred_eager.collect_derived(&mut to_eval);
            to_eval.extend(projected_tables.iter());
            to_eval.extend(eager_tables.iter());
            eval_chunks(&to_eval)?;

            // Verify zero duplicate eager weights retained on both fused models.
            assert!(
                talker_fused.has_fused_plan(),
                "{label}: talker must activate TalkerFusedPlan"
            );
            assert_eq!(
                talker_fused.eager_layer_count(),
                0,
                "{label}: fused talker must not retain eager DecoderLayers"
            );
            assert_eq!(talker_fused.extra_weight_bytes()?, 0);
            assert_eq!(talker_fused.state().len(), num_layers);

            assert!(
                pred_fused.has_fused_plan(),
                "{label}: code_predictor must activate PredictorFusedPlan"
            );
            assert!(
                !pred_fused.has_eager_fallback(),
                "{label}: fused code_predictor must not retain eager fallback weights"
            );
            assert_eq!(pred_fused.extra_weight_bytes()?, 0);

            // Verify memory accounting for newly owned projected embedding tables.
            let expected_proj_bytes = ((talker_vocab * pred_hidden)
                + (num_code_groups as i64 - 2) * (pred_vocab as i64 * pred_hidden))
                as u64
                * DType::BFloat16.byte_size() as u64;
            assert_eq!(
                arrays_nbytes(&projected_tables)?,
                expected_proj_bytes,
                "{label}: projected_tables byte accounting must match exact table sizes"
            );

            // Verify both fused Talker (with `head = None`) and fused CodePredictor
            // execute accurately against eager references.
            let prompt = make_bf16(&[1, 3, talker_hidden], 300.0);
            let mut tf_state = talker_fused.state();
            let mut te_state = talker_eager.state();
            let (fh, fl) =
                talker_fused.forward_step_with_logits(&prompt, &mut tf_state, None, true)?;
            let (eh, el) = talker_eager.forward_step_with_logits(
                &prompt,
                &mut te_state,
                Some(&talker_head),
                true,
            )?;
            for (tag, a, b) in [("hidden", &fh, &eh), ("logits", &fl, &el)] {
                let av = a.astype(DType::Float32)?.to_float32_vec()?;
                let bv = b.astype(DType::Float32)?.to_float32_vec()?;
                let max_diff = av
                    .iter()
                    .zip(&bv)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 0.05,
                    "{label} talker {tag}: fused vs eager max_diff={max_diff}"
                );
            }

            let tok0 = MxArray::from_int32(&[5], &[1, 1])?;
            let keys = explicit_keys_batch(&[0, 0, 0])?;
            let mut pf_state = None;
            let mut pe_state = None;
            let (f_codes, f_emb) =
                pred_fused.predict(&fh, &tok0, &keys, 0.0, 0, 1.0, &mut pf_state)?;
            let (e_codes, e_emb) =
                pred_eager.predict(&fh, &tok0, &keys, 0.0, 0, 1.0, &mut pe_state)?;
            assert_eq!(
                f_codes.to_int32()?.as_ref(),
                e_codes.to_int32()?.as_ref(),
                "{label}: fused vs eager predictor tokens diverged"
            );
            let fv = f_emb.astype(DType::Float32)?.to_float32_vec()?;
            let ev = e_emb.astype(DType::Float32)?.to_float32_vec()?;
            let max_diff = fv
                .iter()
                .zip(&ev)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-3,
                "{label}: fused vs eager predictor embed max_diff={max_diff}"
            );

            // Verify bad checkpoint shapes still fail validation even when fused
            // plans would otherwise skip building eager layers.
            if !quantized {
                let mut bad_talker = tensors.clone();
                bad_talker.insert(
                    "talker.model.layers.0.self_attn.q_proj.weight".into(),
                    make_bf16(&[8, 8], 1.0),
                );
                let bad_w = Weights::from_tensors_for_test(bad_talker);
                assert!(
                    Decoder::load_talker_deferred(
                        &bad_w,
                        "talker.model",
                        "talker.codec_head",
                        &talker_cfg,
                    )
                    .is_err(),
                    "fused talker loader must still reject malformed layer shapes"
                );

                let mut bad_pred = tensors;
                bad_pred.insert(
                    "talker.code_predictor.model.layers.0.self_attn.q_proj.weight".into(),
                    make_bf16(&[8, 8], 1.0),
                );
                let bad_pw = Weights::from_tensors_for_test(bad_pred);
                assert!(
                    CodePredictor::load_deferred(
                        &bad_pw,
                        talker_hidden,
                        DType::BFloat16,
                        num_code_groups,
                        &pred_cfg,
                    )
                    .is_err(),
                    "fused code_predictor loader must still reject malformed layer shapes"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn qwen3_tts_quantized_loader_rejects_missing_or_malformed_sidecars() -> Result<()> {
        use mlx_core::models::qwen3_tts::weights::Quantization;

        let quantize_affine = |w_bf16: &MxArray, group_size: i32, bits: i32| {
            let mode_c = CString::new("affine").unwrap();
            let mut w_ptr = ptr::null_mut();
            let mut s_ptr = ptr::null_mut();
            let mut b_ptr = ptr::null_mut();
            let ok = unsafe {
                mlx_sys::mlx_quantize(
                    w_bf16.as_raw_ptr(),
                    group_size,
                    bits,
                    mode_c.as_ptr(),
                    &mut w_ptr,
                    &mut s_ptr,
                    &mut b_ptr,
                )
            };
            assert!(ok, "mlx_quantize failed");
            (
                MxArray::from_handle(w_ptr, "test_q_w").unwrap(),
                MxArray::from_handle(s_ptr, "test_q_s").unwrap(),
                MxArray::from_handle(b_ptr, "test_q_b").unwrap(),
            )
        };

        let talker_hidden = 128i64;
        let pred_hidden = 64i64;
        let talker_vocab = 64i64;
        let pred_vocab = 64usize;
        let num_code_groups = 2usize;
        let group_size = 64i32;
        let bits = 4i32;

        let talker_cfg = TransformerConfig {
            hidden_size: talker_hidden,
            intermediate_size: 128,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 64,
            hidden_act: "silu".to_string(),
            rms_norm_eps: 1e-6,
            rope_theta: 1e6,
            max_position_embeddings: 64,
            attention_bias: false,
            sliding_window: None,
        };
        let pred_cfg = PredictorConfig {
            transformer: TransformerConfig {
                hidden_size: pred_hidden,
                intermediate_size: 128,
                num_hidden_layers: 1,
                num_attention_heads: 1,
                num_key_value_heads: 1,
                head_dim: 64,
                hidden_act: "silu".to_string(),
                rms_norm_eps: 1e-6,
                rope_theta: 1e6,
                max_position_embeddings: 32,
                attention_bias: false,
                sliding_window: None,
            },
            vocab_size: pred_vocab,
            num_code_groups,
        };

        let make_bf16 = |shape: &[i64], seed: f32| -> MxArray {
            let n: i64 = shape.iter().product();
            let vals: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + seed) * 0.131).sin() * 0.12)
                .collect();
            let a = MxArray::from_float32(&vals, shape)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            a.eval();
            a
        };

        let mut base = HashMap::new();
        let insert_q = |map: &mut HashMap<String, MxArray>,
                        prefix: &str,
                        out_dim: i64,
                        in_dim: i64,
                        seed: f32| {
            let w = make_bf16(&[out_dim, in_dim], seed);
            let (qw, qs, qb) = quantize_affine(&w, group_size, bits);
            map.insert(format!("{prefix}.weight"), qw);
            map.insert(format!("{prefix}.scales"), qs);
            map.insert(format!("{prefix}.biases"), qb);
        };

        // Valid Talker layer + norm + codec_head
        let tp = "talker.model.layers.0";
        base.insert(
            format!("{tp}.input_layernorm.weight"),
            make_bf16(&[talker_hidden], 1.0),
        );
        base.insert(
            format!("{tp}.post_attention_layernorm.weight"),
            make_bf16(&[talker_hidden], 2.0),
        );
        for (name, out_d, in_d, s) in [
            ("self_attn.q_proj", talker_hidden, talker_hidden, 3.0),
            ("self_attn.k_proj", talker_hidden, talker_hidden, 4.0),
            ("self_attn.v_proj", talker_hidden, talker_hidden, 5.0),
            ("self_attn.o_proj", talker_hidden, talker_hidden, 6.0),
            (
                "mlp.gate_proj",
                talker_cfg.intermediate_size,
                talker_hidden,
                7.0,
            ),
            (
                "mlp.up_proj",
                talker_cfg.intermediate_size,
                talker_hidden,
                8.0,
            ),
            (
                "mlp.down_proj",
                talker_hidden,
                talker_cfg.intermediate_size,
                9.0,
            ),
        ] {
            insert_q(&mut base, &format!("{tp}.{name}"), out_d, in_d, s);
        }
        base.insert(
            format!("{tp}.self_attn.q_norm.weight"),
            make_bf16(&[talker_cfg.head_dim], 10.0),
        );
        base.insert(
            format!("{tp}.self_attn.k_norm.weight"),
            make_bf16(&[talker_cfg.head_dim], 11.0),
        );
        base.insert(
            "talker.model.norm.weight".into(),
            make_bf16(&[talker_hidden], 12.0),
        );
        insert_q(
            &mut base,
            "talker.codec_head",
            talker_vocab,
            talker_hidden,
            13.0,
        );

        // Valid CodePredictor layer + norm + projection + lm_head.0 + embeddings
        base.insert(
            "talker.model.codec_embedding.weight".into(),
            make_bf16(&[talker_vocab, talker_hidden], 14.0),
        );
        base.insert(
            "talker.code_predictor.model.codec_embedding.0.weight".into(),
            make_bf16(&[pred_vocab as i64, talker_hidden], 15.0),
        );
        let pp = "talker.code_predictor.model.layers.0";
        base.insert(
            format!("{pp}.input_layernorm.weight"),
            make_bf16(&[pred_hidden], 20.0),
        );
        base.insert(
            format!("{pp}.post_attention_layernorm.weight"),
            make_bf16(&[pred_hidden], 21.0),
        );
        for (name, out_d, in_d, s) in [
            ("self_attn.q_proj", pred_hidden, pred_hidden, 22.0),
            ("self_attn.k_proj", pred_hidden, pred_hidden, 23.0),
            ("self_attn.v_proj", pred_hidden, pred_hidden, 24.0),
            ("self_attn.o_proj", pred_hidden, pred_hidden, 25.0),
            (
                "mlp.gate_proj",
                pred_cfg.transformer.intermediate_size,
                pred_hidden,
                26.0,
            ),
            (
                "mlp.up_proj",
                pred_cfg.transformer.intermediate_size,
                pred_hidden,
                27.0,
            ),
            (
                "mlp.down_proj",
                pred_hidden,
                pred_cfg.transformer.intermediate_size,
                28.0,
            ),
        ] {
            insert_q(&mut base, &format!("{pp}.{name}"), out_d, in_d, s);
        }
        base.insert(
            format!("{pp}.self_attn.q_norm.weight"),
            make_bf16(&[pred_cfg.transformer.head_dim], 29.0),
        );
        base.insert(
            format!("{pp}.self_attn.k_norm.weight"),
            make_bf16(&[pred_cfg.transformer.head_dim], 30.0),
        );
        base.insert(
            "talker.code_predictor.model.norm.weight".into(),
            make_bf16(&[pred_hidden], 31.0),
        );
        insert_q(
            &mut base,
            "talker.code_predictor.small_to_mtp_projection",
            pred_hidden,
            talker_hidden,
            32.0,
        );
        insert_q(
            &mut base,
            "talker.code_predictor.lm_head.0",
            pred_vocab as i64,
            pred_hidden,
            33.0,
        );

        let quant = Some(Quantization {
            group_size,
            bits,
            mode: "affine".into(),
        });

        // Baseline valid quantized checkpoint loads cleanly on both fused loaders.
        let valid_w = Weights::from_tensors_with_quant_for_test(base.clone(), quant.clone());
        let talker = Decoder::load_talker_deferred(
            &valid_w,
            "talker.model",
            "talker.codec_head",
            &talker_cfg,
        )?;
        assert!(talker.has_fused_plan());
        let (pred, _) = CodePredictor::load_deferred(
            &valid_w,
            talker_hidden,
            DType::BFloat16,
            num_code_groups,
            &pred_cfg,
        )?;
        assert!(pred.has_fused_plan());

        // 1. Missing talker.codec_head.biases fails both expect_linear and load_talker_deferred.
        {
            let mut t = base.clone();
            t.remove("talker.codec_head.biases");
            let w = Weights::from_tensors_with_quant_for_test(t, quant.clone());
            assert!(
                w.expect_linear("talker.codec_head", talker_vocab, talker_hidden)
                    .is_err(),
                "expect_linear must reject missing affine .biases on codec_head"
            );
            assert!(
                Decoder::load_talker_deferred(&w, "talker.model", "talker.codec_head", &talker_cfg)
                    .is_err(),
                "load_talker_deferred must reject missing affine .biases on codec_head"
            );
        }

        // 2. Talker layer q_proj: missing .biases, wrong .biases shape, wrong .biases dtype, non-uint32 weight.
        let talker_q_biases_key = format!("{tp}.self_attn.q_proj.biases");
        for (label, mutate) in [
            (
                "missing q_proj.biases",
                Box::new(|t: &mut HashMap<String, MxArray>| {
                    t.remove(&format!("{tp}.self_attn.q_proj.biases"));
                }) as Box<dyn Fn(&mut HashMap<String, MxArray>)>,
            ),
            (
                "wrong q_proj.biases shape",
                Box::new(|t: &mut HashMap<String, MxArray>| {
                    t.insert(
                        talker_q_biases_key.clone(),
                        MxArray::zeros(&[talker_hidden, 1], Some(DType::BFloat16)).unwrap(),
                    );
                }),
            ),
            (
                "non-floating q_proj.biases dtype",
                Box::new(|t: &mut HashMap<String, MxArray>| {
                    t.insert(
                        talker_q_biases_key.clone(),
                        MxArray::zeros(
                            &[talker_hidden, talker_hidden / i64::from(group_size)],
                            Some(DType::Int32),
                        )
                        .unwrap(),
                    );
                }),
            ),
            (
                "non-uint32 q_proj.weight",
                Box::new(|t: &mut HashMap<String, MxArray>| {
                    t.insert(
                        format!("{tp}.self_attn.q_proj.weight"),
                        MxArray::zeros(
                            &[talker_hidden, talker_hidden * i64::from(bits) / 32],
                            Some(DType::Int32),
                        )
                        .unwrap(),
                    );
                }),
            ),
        ] {
            let mut t = base.clone();
            mutate(&mut t);
            let w = Weights::from_tensors_with_quant_for_test(t, quant.clone());
            assert!(
                Decoder::load_talker_deferred(&w, "talker.model", "talker.codec_head", &talker_cfg)
                    .is_err(),
                "load_talker_deferred must reject {label}"
            );
        }

        // 3. CodePredictor: missing/malformed layer q_proj.biases, missing lm_head.0.biases,
        //    and missing small_to_mtp_projection.biases all fail at load time.
        let pred_q_biases_key = format!("{pp}.self_attn.q_proj.biases");
        for (label, mutate) in [
            (
                "missing predictor q_proj.biases",
                Box::new(|t: &mut HashMap<String, MxArray>| {
                    t.remove(&pred_q_biases_key);
                }) as Box<dyn Fn(&mut HashMap<String, MxArray>)>,
            ),
            (
                "wrong predictor q_proj.biases shape",
                Box::new(|t: &mut HashMap<String, MxArray>| {
                    t.insert(
                        pred_q_biases_key.clone(),
                        MxArray::zeros(&[pred_hidden, 2], Some(DType::BFloat16)).unwrap(),
                    );
                }),
            ),
            (
                "non-floating predictor q_proj.biases dtype",
                Box::new(|t: &mut HashMap<String, MxArray>| {
                    t.insert(
                        pred_q_biases_key.clone(),
                        MxArray::zeros(
                            &[pred_hidden, pred_hidden / i64::from(group_size)],
                            Some(DType::Int32),
                        )
                        .unwrap(),
                    );
                }),
            ),
            (
                "missing predictor lm_head.0.biases",
                Box::new(|t: &mut HashMap<String, MxArray>| {
                    t.remove("talker.code_predictor.lm_head.0.biases");
                }),
            ),
            (
                "missing predictor small_to_mtp_projection.biases",
                Box::new(|t: &mut HashMap<String, MxArray>| {
                    t.remove("talker.code_predictor.small_to_mtp_projection.biases");
                }),
            ),
        ] {
            let mut t = base.clone();
            mutate(&mut t);
            let w = Weights::from_tensors_with_quant_for_test(t, quant.clone());
            assert!(
                CodePredictor::load_deferred(
                    &w,
                    talker_hidden,
                    DType::BFloat16,
                    num_code_groups,
                    &pred_cfg,
                )
                .is_err(),
                "CodePredictor::load_deferred must reject {label}"
            );
        }

        // 4. Non-affine (mxfp4) mode rejects unexpected .biases and non-uint8 scales.
        {
            let mxfp4_quant = Some(Quantization {
                group_size: 32,
                bits: 4,
                mode: "mxfp4".into(),
            });
            let mut t = HashMap::new();
            t.insert(
                "p.weight".into(),
                MxArray::zeros(&[64, 8], Some(DType::Uint32))?,
            );
            t.insert(
                "p.scales".into(),
                MxArray::zeros(&[64, 2], Some(DType::Uint8))?,
            );
            // Valid mxfp4 passes expect_linear.
            let ok_w = Weights::from_tensors_with_quant_for_test(t.clone(), mxfp4_quant.clone());
            ok_w.expect_linear("p", 64, 64)?;

            // Adding unexpected .biases fails.
            let mut with_bias = t.clone();
            with_bias.insert(
                "p.biases".into(),
                MxArray::zeros(&[64, 2], Some(DType::BFloat16))?,
            );
            let bad_bias_w =
                Weights::from_tensors_with_quant_for_test(with_bias, mxfp4_quant.clone());
            assert!(bad_bias_w.expect_linear("p", 64, 64).is_err());

            // Wrong scales dtype fails.
            let mut bad_scales = t;
            bad_scales.insert(
                "p.scales".into(),
                MxArray::zeros(&[64, 2], Some(DType::BFloat16))?,
            );
            let bad_scales_w = Weights::from_tensors_with_quant_for_test(bad_scales, mxfp4_quant);
            assert!(bad_scales_w.expect_linear("p", 64, 64).is_err());
        }

        // 5. Valid mixed-dtype affine sidecars (BF16 scales + FP32 biases) are accepted
        //    across `Weights::expect_linear`, `Decoder::load_talker_deferred`, and
        //    `CodePredictor::load_deferred` (both partial per-projection mixing that
        //    disables QKV stacking and uniform BF16-scales/FP32-biases stacking), and
        //    execute accurately against eager references.
        for (case_label, promote_all_biases) in [
            ("partial_q_proj_fp32_biases", false),
            ("all_linears_fp32_biases", true),
        ] {
            let mut mixed = base.clone();
            if promote_all_biases {
                for (k, v) in mixed.iter_mut() {
                    if k.ends_with(".biases") {
                        *v = v.astype(DType::Float32)?;
                    }
                }
            } else {
                for key in [
                    format!("{tp}.self_attn.q_proj.biases"),
                    format!("{pp}.self_attn.q_proj.biases"),
                    "talker.codec_head.biases".to_string(),
                    "talker.code_predictor.lm_head.0.biases".to_string(),
                    "talker.code_predictor.small_to_mtp_projection.biases".to_string(),
                ] {
                    let b = mixed.get(&key).unwrap().astype(DType::Float32)?;
                    mixed.insert(key, b);
                }
            }
            let mw = Weights::from_tensors_with_quant_for_test(mixed, quant.clone());
            mw.expect_linear(
                &format!("{tp}.self_attn.q_proj"),
                talker_hidden,
                talker_hidden,
            )?;
            mw.expect_linear("talker.codec_head", talker_vocab, talker_hidden)?;
            mw.expect_linear(
                "talker.code_predictor.small_to_mtp_projection",
                pred_hidden,
                talker_hidden,
            )?;

            let talker_fused = Decoder::load_talker_deferred(
                &mw,
                "talker.model",
                "talker.codec_head",
                &talker_cfg,
            )?;
            assert!(
                talker_fused.has_fused_plan(),
                "{case_label}: talker must build fused plan with mixed floating affine sidecars"
            );
            let talker_eager =
                Decoder::load_deferred(&mw, "talker.model", &talker_cfg, true, false, false)?;
            let talker_head = mw.linear("talker.codec_head")?;

            let (pred_fused, _) = CodePredictor::load_deferred(
                &mw,
                talker_hidden,
                DType::BFloat16,
                num_code_groups,
                &pred_cfg,
            )?;
            assert!(
                pred_fused.has_fused_plan(),
                "{case_label}: code_predictor must build fused plan with mixed floating affine sidecars"
            );
            let (pred_eager, _) = CodePredictor::load_deferred_with_backend(
                &mw,
                talker_hidden,
                DType::BFloat16,
                num_code_groups,
                &pred_cfg,
                false,
            )?;

            let prompt = make_bf16(&[1, 2, talker_hidden], 77.0);
            let mut tf_st = talker_fused.state();
            let mut te_st = talker_eager.state();
            let (fh, fl) =
                talker_fused.forward_step_with_logits(&prompt, &mut tf_st, None, true)?;
            let (eh, el) = talker_eager.forward_step_with_logits(
                &prompt,
                &mut te_st,
                Some(&talker_head),
                true,
            )?;
            for (tag, a, b) in [("hidden", &fh, &eh), ("logits", &fl, &el)] {
                let av = a.astype(DType::Float32)?.to_float32_vec()?;
                let bv = b.astype(DType::Float32)?.to_float32_vec()?;
                assert!(
                    av.iter().all(|v| v.is_finite()),
                    "{case_label} {tag} non-finite"
                );
                let max_diff = av
                    .iter()
                    .zip(&bv)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 0.05,
                    "{case_label} talker {tag}: fused vs eager max_diff={max_diff}"
                );
            }

            let tok0 = MxArray::from_int32(&[3], &[1, 1])?;
            let keys = explicit_keys_batch(&[0])?;
            let mut pf_st = None;
            let mut pe_st = None;
            let (f_codes, f_emb) =
                pred_fused.predict(&fh, &tok0, &keys, 0.0, 0, 1.0, &mut pf_st)?;
            let (e_codes, e_emb) =
                pred_eager.predict(&fh, &tok0, &keys, 0.0, 0, 1.0, &mut pe_st)?;
            assert_eq!(
                f_codes.to_int32()?.as_ref(),
                e_codes.to_int32()?.as_ref(),
                "{case_label}: fused vs eager predictor codes diverged"
            );
            let fv = f_emb.astype(DType::Float32)?.to_float32_vec()?;
            let ev = e_emb.astype(DType::Float32)?.to_float32_vec()?;
            let max_diff = fv
                .iter()
                .zip(&ev)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-3,
                "{case_label}: fused vs eager predictor embed max_diff={max_diff}"
            );
        }

        Ok(())
    }

    #[test]
    fn native_model_load_defers_prewarm_past_validation_failures() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!(
            "qwen3_tts_deferred_prewarm_load_{}",
            std::process::id()
        ));
        let speech_dir = dir.join("speech_tokenizer");
        std::fs::create_dir_all(&speech_dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../mlx-core/src/models/qwen3_tts/fixtures/base.json"
            )),
        )
        .unwrap();
        std::fs::write(
            speech_dir.join("config.json"),
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../mlx-core/src/models/qwen3_tts/fixtures/codec.json"
            )),
        )
        .unwrap();
        let write_st = |path: &Path, key: &str| {
            let hdr = serde_json::json!({
                key: {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
            });
            let hdr_bytes = serde_json::to_vec(&hdr).unwrap();
            let mut f = std::fs::File::create(path).unwrap();
            f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
                .unwrap();
            f.write_all(&hdr_bytes).unwrap();
            f.write_all(&[0u8; 16]).unwrap();
        };
        write_st(
            &dir.join("model.safetensors"),
            "talker.model.text_embedding.weight",
        );
        write_st(&speech_dir.join("model.safetensors"), "decoder.dummy");

        let _ = mlx_core::models::qwen3_tts::weights::take_prewarm_log_for_test();
        assert!(
            NativeModel::load(&dir).is_err(),
            "incompatible checkpoint must fail NativeModel::load"
        );
        assert!(
            mlx_core::models::qwen3_tts::weights::take_prewarm_log_for_test().is_empty(),
            "NativeModel::load must not prewarm checkpoints when metadata/shape checks fail"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn affine_q8_g64_few_cuda_matches_quantized_matmul() -> Result<()> {
        if !mlx_core::accelerator::cuda_ops_available() {
            return Ok(());
        }
        let make_bf16 = |shape: &[i64], seed: f32, freq: f32, scale: f32| -> Result<MxArray> {
            let n: i64 = shape.iter().product();
            let vals: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + seed) * freq).sin() * scale)
                .collect();
            let a = MxArray::from_float32(&vals, shape)?.astype(DType::BFloat16)?;
            a.eval();
            Ok(a)
        };

        // Cover both kernel families (`u4_1warp`: N>=128, K>=512; `u4_1row`: narrow N / short K),
        // M in {1, 2, 3, 4, 8}, all 3 sidecar dtypes, and both affine & symmetric modes.
        let shapes = [(64i64, 64i64), (128, 512), (256, 1024)];
        for &(n, k) in &shapes {
            let w_dense = make_bf16(&[n, k], 7.0 + n as f32, 0.137, 0.2)?;
            let mut out_q: *mut mlx_sys::mlx_array = std::ptr::null_mut();
            let mut out_s: *mut mlx_sys::mlx_array = std::ptr::null_mut();
            let mut out_b: *mut mlx_sys::mlx_array = std::ptr::null_mut();
            let ok = unsafe {
                mlx_sys::mlx_quantize(
                    w_dense.as_raw_ptr(),
                    64,
                    8,
                    c"affine".as_ptr(),
                    &mut out_q,
                    &mut out_s,
                    &mut out_b,
                )
            };
            assert!(ok, "mlx_quantize affine 8/64 failed");
            let wq = MxArray::from_handle(out_q, "q8_g64_w")?;
            let s_bf16 = MxArray::from_handle(out_s, "q8_g64_s")?;
            let b_bf16 = MxArray::from_handle(out_b, "q8_g64_b")?;
            wq.eval();
            s_bf16.eval();
            b_bf16.eval();

            for &m in &[1i64, 2, 3, 4, 8] {
                let x = make_bf16(&[1, m, k], 3.0 + m as f32, 0.317, 0.35)?;
                for &(dtype, symmetric) in &[
                    (DType::BFloat16, false),
                    (DType::Float16, false),
                    (DType::Float32, false),
                    (DType::BFloat16, true),
                ] {
                    let s = if dtype == DType::BFloat16 {
                        s_bf16.clone()
                    } else {
                        let c = s_bf16.astype(dtype)?;
                        c.eval();
                        c
                    };
                    let b = if symmetric {
                        None
                    } else if dtype == DType::BFloat16 {
                        Some(b_bf16.clone())
                    } else {
                        let c = b_bf16.astype(dtype)?;
                        c.eval();
                        Some(c)
                    };

                    // Reference via MLX's `mlx_quantized_matmul`:
                    // Symmetric XOR-0x80 signed int8 (`(q_u8 - 128) * s`) equals affine
                    // with `bias = -128 * s`.
                    let x_in = if dtype == DType::BFloat16 {
                        x.clone()
                    } else {
                        x.astype(dtype)?
                    };
                    let ref_bias = if symmetric {
                        let c = s.mul_scalar(-128.0)?.astype(dtype)?;
                        c.eval();
                        c
                    } else {
                        b.as_ref().unwrap().clone()
                    };
                    let ref_ptr = unsafe {
                        mlx_sys::mlx_quantized_matmul(
                            x_in.as_raw_ptr(),
                            wq.as_raw_ptr(),
                            s.as_raw_ptr(),
                            ref_bias.as_raw_ptr(),
                            true,
                            64,
                            8,
                            c"affine".as_ptr(),
                        )
                    };
                    assert!(!ref_ptr.is_null(), "mlx_quantized_matmul returned null");
                    let raw_ref =
                        MxArray::from_handle(ref_ptr, "q8_g64_ref")?.astype(DType::BFloat16)?;

                    let b_ptr = b
                        .as_ref()
                        .map_or(std::ptr::null_mut(), |arr| arr.as_raw_ptr());
                    let got_ptr = unsafe {
                        mlx_sys::mlx_affine_q8_g64_few_cuda(
                            x.as_raw_ptr(),
                            wq.as_raw_ptr(),
                            s.as_raw_ptr(),
                            b_ptr,
                        )
                    };
                    assert!(
                        !got_ptr.is_null(),
                        "mlx_affine_q8_g64_few_cuda returned null for M={m} N={n} K={k} dtype={dtype:?} sym={symmetric}"
                    );
                    let got = MxArray::from_handle(got_ptr, "affine_q8_g64_few_cuda_test")?;
                    let gv = got.astype(DType::Float32)?.to_float32_vec()?;
                    let rv = raw_ref.astype(DType::Float32)?.to_float32_vec()?;
                    assert_eq!(gv.len(), rv.len());
                    let mut max_diff = 0.0f32;
                    let mut worst_ref = 0.0f32;
                    for (&a, &b_ref) in gv.iter().zip(&rv) {
                        let d = (a - b_ref).abs();
                        // Allow up to 1 BF16 ULP (~1/128 of magnitude) + tiny reduction noise
                        let tol = (b_ref.abs() * (1.0 / 64.0)).max(2e-2);
                        assert!(
                            d <= tol,
                            "affine_q8_g64_few_cuda mismatch M={m} N={n} K={k} dtype={dtype:?} sym={symmetric}: got={a} ref={b_ref} diff={d} tol={tol}"
                        );
                        if d > max_diff {
                            max_diff = d;
                            worst_ref = b_ref;
                        }
                    }
                    let _ = (max_diff, worst_ref);
                }
            }
        }
        Ok(())
    }
}
