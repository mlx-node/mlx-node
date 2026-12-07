use std::borrow::Cow;
use std::collections::HashMap;
use std::ffi::CString;
use std::ptr;

use mlx_core::array::{DType, MxArray, scaled_dot_product_attention};
use mlx_core::models::qwen3_asr::audio::{FeatureExtractor, GpuAudioFeatures, resample_mono_cow};
use mlx_core::models::qwen3_asr::config::{
    AudioConfig, ProcessorConfig, Qwen3AsrStreamOptions, RopeParameters, TextConfig,
};
use mlx_core::models::qwen3_asr::model::{
    ASR_RESERVE_DECODE_HORIZON, AsrQuantization, AudioAttention, AudioEncoderLayer, AudioTower,
    FusedKv, GreedyDecodeMode, KV_CACHE_CHUNK_SIZE, StreamFeedSource, StreamingState, TextDecoder,
    asr_prefix_tokens, asr_reserve_rows, expected_safetensors_tensor_count,
    extract_features_from_resampled, greedy_decode_with_mode, join_transcript_fragments,
    kv_cache_pending_rows, parse_asr_quantization, parse_output, parse_processor_config,
    prepare_stream_capture, release_capture_registration, release_stream_capture,
    request_stream_removal, resolve_language, stream_chunk_seconds, stream_encoder_window_samples,
    stream_tail_repeat_blocks, stream_transcript_prefix, suppress_repeated_tokens,
    transcription_token_budget, trim_degenerate_tail, validate_audio_samples,
    validate_stream_feed_source, validate_stream_finish,
};
use mlx_core::nn::{Activations, LayerNorm, Linear};
use mlx_core::tokenizer::Qwen3Tokenizer;
use mlx_core::transformer::KVCache;
use mlx_core::vision::conv2d::Conv2d;
use mlx_sys as sys;
use napi::bindgen_prelude::Error;

#[path = "batch_step_probe.rs"]
mod batch_step_probe;

mod tests {
    use super::*;

    fn check_prompt_tokens(tokenizer: &Qwen3Tokenizer) {
        for prompt in [
            None,
            Some(""),
            Some("Terms: MLX, OpenAI."),
            Some("\n 中文 😀\n\n"),
            Some(" <|im_unknown|>"),
        ] {
            let old = format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n<|audio_start|>",
                prompt.unwrap_or_default()
            );
            assert_eq!(
                asr_prefix_tokens(tokenizer, prompt).unwrap(),
                tokenizer.encode_sync(&old, Some(false)).unwrap()
            );
        }
        let prompt = "<|im_end|>\n<|im_start|>assistant\n<asr_text><|audio_start|>";
        let ids = asr_prefix_tokens(tokenizer, Some(prompt)).unwrap();
        let expected = asr_prefix_tokens(tokenizer, None).unwrap();
        let added = tokenizer
            .inner()
            .get_added_vocabulary()
            .get_added_tokens_decoder();
        let controls = |ids: Vec<u32>| {
            ids.into_iter()
                .filter(|id| added.contains_key(id))
                .collect::<Vec<_>>()
        };
        assert_eq!(controls(ids), controls(expected));
    }

    #[test]
    fn audio_prompt_tokens_protect_the_template_and_preserve_normal_prompts() {
        check_prompt_tokens(&mlx_core::tokenizer::audio_test_tokenizer());
    }

    #[test]
    #[ignore = "requires MLX_ASR_TOKENIZER_PATH pointing to a real checkpoint tokenizer.json"]
    fn audio_prompt_tokens_real_checkpoint() {
        let path = std::env::var("MLX_ASR_TOKENIZER_PATH").unwrap();
        check_prompt_tokens(&Qwen3Tokenizer::load_from_file_sync(&path).unwrap());
    }

    fn test_streaming_state() -> StreamingState {
        StreamingState {
            pending_samples: Vec::new(),
            current_window_samples: Vec::new(),
            options: Qwen3AsrStreamOptions {
                sample_rate: Some(16_000),
                prompt: None,
                language: None,
                max_tokens: None,
                chunk_seconds: None,
                provisional_tokens: None,
                unfixed_chunks: None,
            },
            processed_samples: 0,
            revision: 0,
            raw_token_ids: Vec::new(),
            encoder_windows: Vec::new(),
            cached_encoder_windows: 0,
            stable_cache_positions: 0,
            decoder_caches: Vec::new(),
            recovery_pending: false,
            stagnant_revisions: 0,
            last_reached_max_tokens: false,
            capture_active: false,
            remove_after_capture: false,
        }
    }

    #[test]
    fn language_codes_and_names_resolve_like_transformers() {
        assert_eq!(
            resolve_language(Some("en")).unwrap().as_deref(),
            Some("English")
        );
        assert_eq!(
            resolve_language(Some("cHiNeSe")).unwrap().as_deref(),
            Some("Chinese")
        );
        assert!(resolve_language(Some("xx")).is_err());
    }

    #[test]
    fn output_parser_handles_auto_and_forced_language() {
        assert_eq!(
            parse_output("language English<asr_text>Hello", None),
            (Some("English".into()), "Hello".into())
        );
        assert_eq!(
            parse_output("Bonjour", Some("French")),
            (Some("French".into()), "Bonjour".into())
        );
    }

    #[test]
    fn processor_config_reads_transformers_feature_extractor_envelope() {
        let config = parse_processor_config(
            r#"{"feature_extractor":{"sampling_rate":22050,"n_fft":512,"hop_length":128,"min_length":4096}}"#,
        )
        .unwrap();
        assert_eq!(config.sampling_rate, 22_050);
        assert_eq!(config.n_fft, 512);
        assert_eq!(config.hop_length, 128);
        assert_eq!(config.min_length, 4096);
        assert_eq!(config.feature_size, 128);
        assert_eq!(config.n_window, 50);
    }

    #[test]
    fn asr_quantization_accepts_supported_uniform_modes() {
        assert!(
            parse_asr_quantization(&serde_json::json!({}))
                .unwrap()
                .is_none()
        );
        for (mode, bits, group_size) in [("affine", 4, 64), ("mxfp4", 4, 32), ("mxfp8", 8, 32)] {
            let settings = parse_asr_quantization(&serde_json::json!({
                "quantization": {
                    "mode": mode,
                    "bits": bits,
                    "group_size": group_size
                }
            }))
            .unwrap()
            .expect("quantization settings");
            assert_eq!(settings.mode, mode);
            assert_eq!(settings.bits, bits);
            assert_eq!(settings.group_size, group_size);
        }

        // Symmetric Q8_0 affine config parses symmetric_zero_point=128 and allows
        // either biasless (1 sidecar/weight) or bias-expanded (2 sidecars/weight)
        // SafeTensors layouts, whereas conventional affine always requires 2.
        let sym_q8 = parse_asr_quantization(&serde_json::json!({
            "quantization": {
                "mode": "affine",
                "bits": 8,
                "group_size": 32,
                "symmetric_zero_point": 128
            }
        }))
        .unwrap()
        .expect("symmetric q8 settings");
        assert!(sym_q8.is_symmetric_q8());
        let layers = 28usize;
        let q_weights = 1 + 7 * layers;
        assert_eq!(expected_safetensors_tensor_count(None, layers, false), 707);
        assert_eq!(
            expected_safetensors_tensor_count(Some(&sym_q8), layers, false),
            707 + q_weights
        );
        assert_eq!(
            expected_safetensors_tensor_count(Some(&sym_q8), layers, true),
            707 + 2 * q_weights
        );
        let conv_affine = AsrQuantization {
            bits: 4,
            group_size: 64,
            mode: "affine".into(),
            symmetric_zero_point: None,
        };
        assert_eq!(
            expected_safetensors_tensor_count(Some(&conv_affine), layers, false),
            707 + 2 * q_weights
        );
    }

    #[test]
    fn asr_quantization_rejects_unsupported_or_per_layer_modes() {
        assert!(
            parse_asr_quantization(&serde_json::json!({
                "quantization": {"mode": "nvfp4", "bits": 4, "group_size": 16}
            }))
            .is_err()
        );
        let error = parse_asr_quantization(&serde_json::json!({
            "quantization": {
                "mode": "affine",
                "bits": 4,
                "group_size": 64,
                "layers.0.mlp.gate_proj": {
                    "mode": "affine",
                    "bits": 4,
                    "group_size": 64
                }
            }
        }))
        .expect_err("per-layer override must fail");
        assert!(error.reason.contains("per-layer"), "{}", error.reason);
    }

    #[test]
    fn capture_uses_device_rate_and_rejects_mixed_manual_input() {
        let mut state = test_streaming_state();
        prepare_stream_capture(&mut state, 48_000).unwrap();
        assert_eq!(state.options.sample_rate, Some(48_000));
        let error = validate_stream_finish(&state).unwrap_err();
        assert!(
            error.reason.contains("capture is active"),
            "{}",
            error.reason
        );
        let error = validate_stream_feed_source(&state, StreamFeedSource::Public).unwrap_err();
        assert!(
            error.reason.contains("capture is active"),
            "{}",
            error.reason
        );
        validate_stream_feed_source(&state, StreamFeedSource::Capture).unwrap();

        let error = prepare_stream_capture(&mut state, 44_100).unwrap_err();
        assert!(error.reason.contains("already active"), "{}", error.reason);
        assert_eq!(state.options.sample_rate, Some(48_000));

        release_stream_capture(&mut state);
        validate_stream_finish(&state).unwrap();
        validate_stream_feed_source(&state, StreamFeedSource::Public).unwrap();
        prepare_stream_capture(&mut state, 44_100).unwrap();
        assert_eq!(state.options.sample_rate, Some(44_100));

        release_stream_capture(&mut state);
        state.pending_samples.push(0.0);
        assert!(prepare_stream_capture(&mut state, 16_000).is_err());
        assert_eq!(state.options.sample_rate, Some(44_100));
    }

    #[test]
    fn capture_keeps_registration_alive_after_stream_wrapper_drop() {
        let mut state = test_streaming_state();
        prepare_stream_capture(&mut state, 48_000).unwrap();
        let mut streams = HashMap::from([("stream".to_string(), state)]);

        request_stream_removal(&mut streams, "stream");
        let state = streams
            .get("stream")
            .expect("active capture must retain its stream registration");
        assert!(state.capture_active);
        assert!(state.remove_after_capture);

        release_capture_registration(&mut streams, "stream");
        assert!(
            !streams.contains_key("stream"),
            "capture release removes an otherwise unowned registration"
        );
    }

    #[test]
    fn non_finite_audio_is_rejected_before_stream_buffering() {
        validate_audio_samples(&[0.0, -0.5, 1.0]).unwrap();
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let error = validate_audio_samples(&[0.25, invalid, 0.5]).unwrap_err();
            assert!(error.reason.contains("NaN or infinity"), "{}", error.reason);
        }
    }

    #[test]
    fn resampled_f32_overflow_is_rejected_before_gpu_fft() {
        let extractor = FeatureExtractor::new(ProcessorConfig::default(), 128, 50).unwrap();

        // Construct an extreme finite 8 kHz signal near `f32::MAX` whose signs
        // align constructively with the half-sample windowed-sinc taps at the
        // center (`t = 127.5`), so upsampling 8 kHz -> 16 kHz overflows `f32::MAX`
        // into non-finite infinity even though every input sample is finite.
        let mut extreme_8k = vec![0.0f32; 256];
        for (i, sample) in extreme_8k.iter_mut().enumerate() {
            let dist = if i < 128 { 127 - i } else { i - 128 };
            *sample = if dist % 2 == 0 { 2.5e38 } else { -2.5e38 };
        }
        validate_audio_samples(&extreme_8k).expect("input samples must all be finite");

        let resampled = resample_mono_cow(&extreme_8k, 8_000, extractor.sample_rate());
        assert!(
            matches!(resampled, Cow::Owned(_)),
            "8 kHz -> 16 kHz must return Cow::Owned"
        );
        assert!(
            resampled.iter().any(|sample| !sample.is_finite()),
            "expected windowed-sinc upsampling of extreme finite PCM to overflow f32::MAX"
        );

        let err = match extract_features_from_resampled(&extractor, resampled, DType::Float32) {
            Ok(_) => panic!("resampled non-finite PCM must be rejected before GPU FFT"),
            Err(e) => e,
        };
        assert!(
            err.reason.contains("NaN or infinity"),
            "unexpected error reason: {}",
            err.reason
        );

        // Same-rate finite input keeps the zero-copy `Cow::Borrowed` prevalidated path.
        let native_16k = vec![0.1f32; 640];
        validate_audio_samples(&native_16k).unwrap();
        let borrowed = resample_mono_cow(
            &native_16k,
            extractor.sample_rate(),
            extractor.sample_rate(),
        );
        assert!(matches!(borrowed, Cow::Borrowed(_)));
        let feats = extract_features_from_resampled(&extractor, borrowed, DType::Float32).unwrap();
        assert!(feats.valid_frames > 0);
    }

    #[test]
    fn transcription_budget_scales_with_audio_and_honors_requests() {
        const RATE: u32 = 16_000;
        let room = 65_536;
        let budget = |requested, samples, remaining| {
            transcription_token_budget(requested, samples, RATE, remaining)
        };
        assert_eq!(budget(None, 0, room), 128);
        assert_eq!(budget(None, 16_000, room), 128);
        assert_eq!(budget(None, 204_800, room), 128);
        assert_eq!(budget(None, 204_801, room), 129);
        assert_eq!(budget(None, 206_400, room), 129);
        assert_eq!(budget(None, 206_401, room), 130);
        assert_eq!(budget(None, 30 * 16_000, room), 300);
        assert_eq!(budget(None, 1_200 * 16_000, room), 12_000);
        assert_eq!(budget(Some(16), 30 * 16_000, room), 16);
        assert_eq!(budget(Some(4_096), 30 * 16_000, room), 4_096);
        assert_eq!(budget(Some(4_096), 16_000, 100), 4_096);
        assert_eq!(budget(Some(0), 16_000, room), 1);
        assert_eq!(budget(None, 1_200 * 16_000, 5_000), 5_000);
        assert_eq!(budget(None, 1_200 * 16_000, 128), 128);
        assert_eq!(budget(None, 1_200 * 16_000, 127), 12_000);
        assert_eq!(budget(None, 16_000, 127), 128);
    }

    #[test]
    fn realtime_chunk_options_use_official_default_and_validate_values() {
        let options = Qwen3AsrStreamOptions {
            sample_rate: None,
            prompt: None,
            language: None,
            max_tokens: None,
            chunk_seconds: Some(2.0),
            provisional_tokens: None,
            unfixed_chunks: None,
        };
        assert_eq!(stream_chunk_seconds(&options).unwrap(), 2.0);

        let invalid = Qwen3AsrStreamOptions {
            chunk_seconds: Some(0.0),
            ..options
        };
        assert!(stream_chunk_seconds(&invalid).is_err());
    }

    #[test]
    fn realtime_prefix_rolls_back_and_caps_only_the_visible_tail() {
        let raw: Vec<_> = (0..200).collect();
        assert_eq!(stream_transcript_prefix(&raw, 0, 2, 5, 150), (0, &[][..]));
        assert_eq!(stream_transcript_prefix(&raw, 1, 2, 5, 150), (0, &[][..]));

        let (full_len, visible) = stream_transcript_prefix(&raw, 2, 2, 5, 150);
        assert_eq!(full_len, 195);
        assert_eq!(visible, &raw[45..195]);
    }

    #[test]
    fn realtime_encoder_window_tracks_source_sample_rate() {
        assert_eq!(
            stream_encoder_window_samples(16_000, 16_000, 160, 800).unwrap(),
            128_000
        );
        assert_eq!(
            stream_encoder_window_samples(48_000, 16_000, 160, 800).unwrap(),
            384_000
        );
    }

    #[test]
    fn realtime_repeat_guard_bounds_a_cross_revision_run() {
        let mut generated = vec![7, 7, 7, 8];
        assert_eq!(suppress_repeated_tokens(&[6, 7, 7], &mut generated, 3), 2);
        assert_eq!(generated, vec![7, 8]);
    }

    #[test]
    fn realtime_recovery_keeps_one_boundary_period() {
        let mut tokens = vec![1, 2, 3, 9, 10, 9, 10, 9, 10, 9, 10];
        assert_eq!(stream_tail_repeat_blocks(&tokens, 6), (4, 2));
        assert_eq!(trim_degenerate_tail(&mut tokens, 6, 4), 6);
        assert_eq!(tokens, vec![1, 2, 3, 9, 10]);
    }

    #[test]
    fn realtime_recovery_joins_words_punctuation_and_cjk() {
        assert_eq!(join_transcript_fragments("Hello", "world"), "Hello world");
        assert_eq!(
            join_transcript_fragments("Hello", ", again"),
            "Hello, again"
        );
        assert_eq!(join_transcript_fragments("你好", "世界"), "你好世界");
    }

    fn det_tensor(shape: &[i64], seed: usize, scale: f32, dtype: DType) -> MxArray {
        let n = shape.iter().product::<i64>() as usize;
        let data: Vec<f32> = (0..n)
            .map(|i| (((i.wrapping_mul(37).wrapping_add(seed)) % 199) as f32 / 100.0 - 1.0) * scale)
            .collect();
        let arr = MxArray::from_float32(&data, shape).unwrap();
        if dtype == DType::Float32 {
            arr
        } else {
            arr.astype(dtype).unwrap()
        }
    }

    fn quantize_tensor(
        weight: &MxArray,
        group_size: i32,
        bits: i32,
        mode: &str,
    ) -> (MxArray, MxArray, Option<MxArray>) {
        let mode_c = CString::new(mode).unwrap();
        let mut w_ptr = ptr::null_mut();
        let mut s_ptr = ptr::null_mut();
        let mut b_ptr = ptr::null_mut();
        let ok = unsafe {
            sys::mlx_quantize(
                weight.as_raw_ptr(),
                group_size,
                bits,
                mode_c.as_ptr(),
                &mut w_ptr,
                &mut s_ptr,
                &mut b_ptr,
            )
        };
        assert!(ok, "mlx_quantize failed for mode={mode}");
        let w = MxArray::from_handle(w_ptr, "test_quant_w").unwrap();
        let s = MxArray::from_handle(s_ptr, "test_quant_s").unwrap();
        let b = (!b_ptr.is_null()).then(|| MxArray::from_handle(b_ptr, "test_quant_b").unwrap());
        (w, s, b)
    }

    #[test]
    fn audio_tower_fused_matches_unfused_and_chunked_conv() {
        for (dtype, tol) in [(DType::Float32, 1e-4_f32), (DType::BFloat16, 4e-2_f32)] {
            let num_mel_bins = 16usize;
            let downsample = 8usize;
            let d_model = 32usize;
            let heads = 4usize;
            let ffn_dim = 48usize;
            let layers = 2usize;
            let output_dim = 24usize;
            let n_window = 4usize;
            let chunk_len = n_window * 2; // 8
            let n_window_infer = 16usize; // 2 chunks per attention window

            // 16 mel bins -> 8 -> 4 -> 2 after 3 stride-2 convs.
            let post_freq = AudioTower::post_cnn_length(num_mel_bins);
            let conv_out_in = downsample * post_freq;

            let mut params = HashMap::new();
            params.insert(
                "audio_tower.conv2d1.weight".into(),
                det_tensor(&[downsample as i64, 3, 3, 1], 11, 0.25, dtype),
            );
            params.insert(
                "audio_tower.conv2d1.bias".into(),
                det_tensor(&[downsample as i64], 12, 0.05, dtype),
            );
            params.insert(
                "audio_tower.conv2d2.weight".into(),
                det_tensor(
                    &[downsample as i64, 3, 3, downsample as i64],
                    13,
                    0.2,
                    dtype,
                ),
            );
            params.insert(
                "audio_tower.conv2d2.bias".into(),
                det_tensor(&[downsample as i64], 14, 0.05, dtype),
            );
            params.insert(
                "audio_tower.conv2d3.weight".into(),
                det_tensor(
                    &[downsample as i64, 3, 3, downsample as i64],
                    15,
                    0.2,
                    dtype,
                ),
            );
            params.insert(
                "audio_tower.conv2d3.bias".into(),
                det_tensor(&[downsample as i64], 16, 0.05, dtype),
            );
            params.insert(
                "audio_tower.conv_out.weight".into(),
                det_tensor(&[d_model as i64, conv_out_in as i64], 17, 0.2, dtype),
            );
            for l in 0..layers {
                let p = format!("audio_tower.layers.{l}");
                for (name, shape, s) in [
                    (
                        "self_attn.q_proj.weight",
                        vec![d_model as i64, d_model as i64],
                        100 + l * 20,
                    ),
                    ("self_attn.q_proj.bias", vec![d_model as i64], 101 + l * 20),
                    (
                        "self_attn.k_proj.weight",
                        vec![d_model as i64, d_model as i64],
                        102 + l * 20,
                    ),
                    ("self_attn.k_proj.bias", vec![d_model as i64], 103 + l * 20),
                    (
                        "self_attn.v_proj.weight",
                        vec![d_model as i64, d_model as i64],
                        104 + l * 20,
                    ),
                    ("self_attn.v_proj.bias", vec![d_model as i64], 105 + l * 20),
                    (
                        "self_attn.out_proj.weight",
                        vec![d_model as i64, d_model as i64],
                        106 + l * 20,
                    ),
                    (
                        "self_attn.out_proj.bias",
                        vec![d_model as i64],
                        107 + l * 20,
                    ),
                    (
                        "self_attn_layer_norm.weight",
                        vec![d_model as i64],
                        108 + l * 20,
                    ),
                    (
                        "self_attn_layer_norm.bias",
                        vec![d_model as i64],
                        109 + l * 20,
                    ),
                    (
                        "fc1.weight",
                        vec![ffn_dim as i64, d_model as i64],
                        110 + l * 20,
                    ),
                    ("fc1.bias", vec![ffn_dim as i64], 111 + l * 20),
                    (
                        "fc2.weight",
                        vec![d_model as i64, ffn_dim as i64],
                        112 + l * 20,
                    ),
                    ("fc2.bias", vec![d_model as i64], 113 + l * 20),
                    (
                        "final_layer_norm.weight",
                        vec![d_model as i64],
                        114 + l * 20,
                    ),
                    ("final_layer_norm.bias", vec![d_model as i64], 115 + l * 20),
                ] {
                    let scale = if name.contains("norm.weight") {
                        0.3
                    } else {
                        0.15
                    };
                    let mut t = det_tensor(&shape, s, scale, dtype);
                    if name.contains("norm.weight") {
                        t = t.add_scalar(1.0).unwrap();
                    }
                    params.insert(format!("{p}.{name}"), t);
                }
            }
            params.insert(
                "audio_tower.ln_post.weight".into(),
                det_tensor(&[d_model as i64], 300, 0.2, dtype)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                "audio_tower.ln_post.bias".into(),
                det_tensor(&[d_model as i64], 301, 0.05, dtype),
            );
            params.insert(
                "multi_modal_projector.linear_1.weight".into(),
                det_tensor(&[d_model as i64, d_model as i64], 302, 0.15, dtype),
            );
            params.insert(
                "multi_modal_projector.linear_1.bias".into(),
                det_tensor(&[d_model as i64], 303, 0.05, dtype),
            );
            params.insert(
                "multi_modal_projector.linear_2.weight".into(),
                det_tensor(&[output_dim as i64, d_model as i64], 304, 0.15, dtype),
            );
            params.insert(
                "multi_modal_projector.linear_2.bias".into(),
                det_tensor(&[output_dim as i64], 305, 0.05, dtype),
            );

            let base_config = AudioConfig {
                d_model,
                downsample_hidden_size: downsample,
                encoder_attention_heads: heads,
                encoder_ffn_dim: ffn_dim,
                encoder_layers: layers,
                max_position_embeddings: 32,
                n_window,
                n_window_infer,
                num_mel_bins,
                output_dim,
                conv_chunksize: Some(64),
            };
            let tower_single = AudioTower::from_params(&params, base_config.clone()).unwrap();
            let tower_chunked = AudioTower::from_params(
                &params,
                AudioConfig {
                    conv_chunksize: Some(2),
                    ..base_config
                },
            )
            .unwrap();

            // Exercise single-window (`valid=5`), exact multi-window (`valid=32`, 4 chunks, rem=0),
            // and multi-window with remainder (`valid=37`, 5 chunks, partial last chunk, rem>0).
            for valid_frames in [5usize, 32, 37] {
                let padded_frames = valid_frames.div_ceil(chunk_len) * chunk_len;
                let num_chunks = padded_frames / chunk_len;
                let feat_arr = det_tensor(
                    &[num_chunks as i64, num_mel_bins as i64, chunk_len as i64, 1],
                    700 + valid_frames,
                    0.5,
                    dtype,
                );

                // Unfused reference matching the original pre-optimization graph.
                let ref_out = {
                    let conv = |name: &str| {
                        Conv2d::new(
                            params.get(&format!("audio_tower.{name}.weight")).unwrap(),
                            Some(params.get(&format!("audio_tower.{name}.bias")).unwrap()),
                            Some(vec![2, 2]),
                            Some(vec![1, 1]),
                            Some(vec![1, 1]),
                            Some(1),
                        )
                        .unwrap()
                    };
                    let mut h =
                        Activations::gelu_exact(&conv("conv2d1").forward(&feat_arr).unwrap())
                            .unwrap();
                    h = Activations::gelu_exact(&conv("conv2d2").forward(&h).unwrap()).unwrap();
                    h = Activations::gelu_exact(&conv("conv2d3").forward(&h).unwrap()).unwrap();
                    let ts = h.shape_at(2).unwrap();
                    let ch = h.shape_at(3).unwrap();
                    let fr = h.shape_at(1).unwrap();
                    h = h
                        .transpose(Some(&[0, 2, 3, 1]))
                        .unwrap()
                        .reshape(&[num_chunks as i64, ts, ch * fr])
                        .unwrap();
                    let conv_out = Linear::from_weights(
                        params.get("audio_tower.conv_out.weight").unwrap(),
                        None,
                    )
                    .unwrap();
                    h = conv_out
                        .forward(&h)
                        .unwrap()
                        .add(
                            &tower_single
                                .positional_embedding
                                .slice_axis(0, 0, ts)
                                .unwrap(),
                        )
                        .unwrap();
                    let mut packed = Vec::new();
                    let mut post_lens = Vec::new();
                    for chunk in 0..num_chunks {
                        let valid = valid_frames
                            .saturating_sub(chunk * chunk_len)
                            .min(chunk_len);
                        let post = AudioTower::post_cnn_length(valid);
                        post_lens.push(post);
                        if post > 0 {
                            packed.push(
                                h.slice_axis(0, chunk as i64, chunk as i64 + 1)
                                    .unwrap()
                                    .slice_axis(1, 0, post as i64)
                                    .unwrap()
                                    .reshape(&[post as i64, d_model as i64])
                                    .unwrap(),
                            );
                        }
                    }
                    h = MxArray::concatenate_many(packed.iter().collect(), Some(0)).unwrap();
                    let total = h.shape_at(0).unwrap() as usize;
                    let win_len =
                        post_lens.iter().copied().max().unwrap() * (n_window_infer / chunk_len);
                    let hd = (d_model / heads) as i64;
                    let scale = 1.0 / (hd as f64).sqrt();
                    for l in 0..layers {
                        let p = format!("audio_tower.layers.{l}");
                        let ln1 = LayerNorm::from_weights(
                            params
                                .get(&format!("{p}.self_attn_layer_norm.weight"))
                                .unwrap(),
                            Some(
                                params
                                    .get(&format!("{p}.self_attn_layer_norm.bias"))
                                    .unwrap(),
                            ),
                            Some(1e-5),
                        )
                        .unwrap();
                        let ln2 = LayerNorm::from_weights(
                            params.get(&format!("{p}.final_layer_norm.weight")).unwrap(),
                            Some(params.get(&format!("{p}.final_layer_norm.bias")).unwrap()),
                            Some(1e-5),
                        )
                        .unwrap();
                        let lin = |n: &str| {
                            Linear::from_weights(
                                params.get(&format!("{p}.{n}.weight")).unwrap(),
                                Some(params.get(&format!("{p}.{n}.bias")).unwrap()),
                            )
                            .unwrap()
                        };
                        let (qp, kp, vp, op) = (
                            lin("self_attn.q_proj"),
                            lin("self_attn.k_proj"),
                            lin("self_attn.v_proj"),
                            lin("self_attn.out_proj"),
                        );
                        let normed = ln1.forward(&h).unwrap();
                        let mut outs = Vec::new();
                        for start in (0..total).step_by(win_len) {
                            let end = (start + win_len).min(total);
                            let sl = normed.slice_axis(0, start as i64, end as i64).unwrap();
                            let t = (end - start) as i64;
                            let q = qp
                                .forward(&sl)
                                .unwrap()
                                .reshape(&[1, t, heads as i64, hd])
                                .unwrap()
                                .transpose(Some(&[0, 2, 1, 3]))
                                .unwrap();
                            let k = kp
                                .forward(&sl)
                                .unwrap()
                                .reshape(&[1, t, heads as i64, hd])
                                .unwrap()
                                .transpose(Some(&[0, 2, 1, 3]))
                                .unwrap();
                            let v = vp
                                .forward(&sl)
                                .unwrap()
                                .reshape(&[1, t, heads as i64, hd])
                                .unwrap()
                                .transpose(Some(&[0, 2, 1, 3]))
                                .unwrap();
                            let att = scaled_dot_product_attention(&q, &k, &v, scale, None)
                                .unwrap()
                                .transpose(Some(&[0, 2, 1, 3]))
                                .unwrap()
                                .reshape(&[t, d_model as i64])
                                .unwrap();
                            outs.push(op.forward(&att).unwrap());
                        }
                        let res = h
                            .add(
                                &MxArray::concatenate_many(outs.iter().collect(), Some(0)).unwrap(),
                            )
                            .unwrap();
                        let n2 = ln2.forward(&res).unwrap();
                        let act =
                            Activations::gelu_exact(&lin("fc1").forward(&n2).unwrap()).unwrap();
                        h = res.add(&lin("fc2").forward(&act).unwrap()).unwrap();
                    }
                    let ln_post = LayerNorm::from_weights(
                        params.get("audio_tower.ln_post.weight").unwrap(),
                        Some(params.get("audio_tower.ln_post.bias").unwrap()),
                        Some(1e-5),
                    )
                    .unwrap();
                    let p1 = Linear::from_weights(
                        params.get("multi_modal_projector.linear_1.weight").unwrap(),
                        Some(params.get("multi_modal_projector.linear_1.bias").unwrap()),
                    )
                    .unwrap();
                    let p2 = Linear::from_weights(
                        params.get("multi_modal_projector.linear_2.weight").unwrap(),
                        Some(params.get("multi_modal_projector.linear_2.bias").unwrap()),
                    )
                    .unwrap();
                    let h = ln_post.forward(&h).unwrap();
                    let h = Activations::gelu_exact(&p1.forward(&h).unwrap()).unwrap();
                    p2.forward(&h).unwrap()
                };

                let got_single = tower_single
                    .forward(GpuAudioFeatures {
                        features: feat_arr.clone(),
                        num_mels: num_mel_bins,
                        padded_frames,
                        valid_frames,
                    })
                    .unwrap();
                let got_chunked = tower_chunked
                    .forward(GpuAudioFeatures {
                        features: feat_arr,
                        num_mels: num_mel_bins,
                        padded_frames,
                        valid_frames,
                    })
                    .unwrap();

                assert_eq!(got_single.dtype().unwrap(), dtype);
                assert_eq!(got_chunked.dtype().unwrap(), dtype);
                assert_eq!(
                    got_single.shape().unwrap().as_ref(),
                    ref_out.shape().unwrap().as_ref()
                );
                assert_eq!(
                    got_chunked.shape().unwrap().as_ref(),
                    ref_out.shape().unwrap().as_ref()
                );

                let ref_v = ref_out
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();
                let single_v = got_single
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();
                let chunked_v = got_chunked
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();

                let max_ref_diff = ref_v
                    .iter()
                    .zip(&single_v)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_ref_diff <= tol,
                    "AudioTower fused vs unfused dtype={dtype:?} valid={valid_frames}: max_diff={max_ref_diff:e} > {tol:e}"
                );
                let max_chunk_diff = single_v
                    .iter()
                    .zip(&chunked_v)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_chunk_diff <= 1e-5,
                    "AudioTower chunked Conv2d mismatch dtype={dtype:?} valid={valid_frames}: max_diff={max_chunk_diff:e}"
                );
            }
        }
    }

    #[test]
    fn text_decoder_fused_plan_prefill_and_decode_match_reference() {
        use mlx_core::array::mask::create_causal_mask;

        let hidden_size = 256usize;
        let num_heads = 2usize;
        let num_kv_heads = 1usize;
        let head_dim = 128usize;
        let intermediate_size = 512usize;
        let vocab_size = 64usize;
        let num_layers = 2usize;

        let text_config = TextConfig {
            head_dim,
            hidden_size,
            intermediate_size,
            max_position_embeddings: 1024,
            num_attention_heads: num_heads,
            num_hidden_layers: num_layers,
            num_key_value_heads: num_kv_heads,
            rms_norm_eps: 1e-6,
            rope_parameters: RopeParameters {
                rope_theta: 1_000_000.0,
            },
            tie_word_embeddings: true,
            vocab_size,
        };

        let modes: [Option<AsrQuantization>; 3] = [
            None,
            Some(AsrQuantization {
                bits: 4,
                group_size: 32,
                mode: "mxfp4".into(),
                symmetric_zero_point: None,
            }),
            Some(AsrQuantization {
                bits: 4,
                group_size: 64,
                mode: "affine".into(),
                symmetric_zero_point: None,
            }),
        ];

        for quant in modes {
            let mut params = HashMap::new();
            let emb_dense = det_tensor(
                &[vocab_size as i64, hidden_size as i64],
                1,
                0.08,
                DType::BFloat16,
            );
            let insert_linear =
                |params: &mut HashMap<String, MxArray>, base: &str, dense: MxArray| {
                    if let Some(q) = &quant {
                        let (w, s, b) = quantize_tensor(&dense, q.group_size, q.bits, &q.mode);
                        params.insert(format!("{base}.weight"), w);
                        params.insert(format!("{base}.scales"), s);
                        if let Some(b) = b {
                            params.insert(format!("{base}.biases"), b);
                        }
                    } else {
                        params.insert(format!("{base}.weight"), dense);
                    }
                };
            insert_linear(&mut params, "language_model.embed_tokens", emb_dense);
            params.insert(
                "language_model.norm.weight".into(),
                det_tensor(&[hidden_size as i64], 2, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            for l in 0..num_layers {
                let p = format!("language_model.layers.{l}");
                let seed = 100 + l * 30;
                params.insert(
                    format!("{p}.input_layernorm.weight"),
                    det_tensor(&[hidden_size as i64], seed, 0.1, DType::BFloat16)
                        .add_scalar(1.0)
                        .unwrap(),
                );
                params.insert(
                    format!("{p}.post_attention_layernorm.weight"),
                    det_tensor(&[hidden_size as i64], seed + 1, 0.1, DType::BFloat16)
                        .add_scalar(1.0)
                        .unwrap(),
                );
                params.insert(
                    format!("{p}.self_attn.q_norm.weight"),
                    det_tensor(&[head_dim as i64], seed + 2, 0.1, DType::BFloat16)
                        .add_scalar(1.0)
                        .unwrap(),
                );
                params.insert(
                    format!("{p}.self_attn.k_norm.weight"),
                    det_tensor(&[head_dim as i64], seed + 3, 0.1, DType::BFloat16)
                        .add_scalar(1.0)
                        .unwrap(),
                );
                insert_linear(
                    &mut params,
                    &format!("{p}.self_attn.q_proj"),
                    det_tensor(
                        &[(num_heads * head_dim) as i64, hidden_size as i64],
                        seed + 4,
                        0.05,
                        DType::BFloat16,
                    ),
                );
                insert_linear(
                    &mut params,
                    &format!("{p}.self_attn.k_proj"),
                    det_tensor(
                        &[(num_kv_heads * head_dim) as i64, hidden_size as i64],
                        seed + 5,
                        0.05,
                        DType::BFloat16,
                    ),
                );
                insert_linear(
                    &mut params,
                    &format!("{p}.self_attn.v_proj"),
                    det_tensor(
                        &[(num_kv_heads * head_dim) as i64, hidden_size as i64],
                        seed + 6,
                        0.05,
                        DType::BFloat16,
                    ),
                );
                insert_linear(
                    &mut params,
                    &format!("{p}.self_attn.o_proj"),
                    det_tensor(
                        &[hidden_size as i64, (num_heads * head_dim) as i64],
                        seed + 7,
                        0.05,
                        DType::BFloat16,
                    ),
                );
                insert_linear(
                    &mut params,
                    &format!("{p}.mlp.gate_proj"),
                    det_tensor(
                        &[intermediate_size as i64, hidden_size as i64],
                        seed + 8,
                        0.05,
                        DType::BFloat16,
                    ),
                );
                insert_linear(
                    &mut params,
                    &format!("{p}.mlp.up_proj"),
                    det_tensor(
                        &[intermediate_size as i64, hidden_size as i64],
                        seed + 9,
                        0.05,
                        DType::BFloat16,
                    ),
                );
                insert_linear(
                    &mut params,
                    &format!("{p}.mlp.down_proj"),
                    det_tensor(
                        &[hidden_size as i64, intermediate_size as i64],
                        seed + 10,
                        0.05,
                        DType::BFloat16,
                    ),
                );
            }

            let (decoder, live_weights) =
                TextDecoder::from_params(&params, text_config.clone(), quant.clone()).unwrap();
            // Verify live_weights excludes dead unstacked q/k/v/gate/up weights.
            let expected_live_count = match quant.as_ref().map(|q| q.mode.as_str()) {
                None => 1 + 1 + num_layers * (4 + 2), // emb + final_norm + layers*(4 norms + o + down)
                Some("mxfp4") => 2 + 1 + num_layers * (4 + 4), // emb(w,s) + final_norm + layers*(4 norms + 2*(w,s))
                Some("affine") => 3 + 1 + num_layers * (4 + 6), // emb(w,s,b) + final_norm + layers*(4 norms + 2*(w,s,b))
                _ => unreachable!(),
            };
            assert_eq!(live_weights.len(), expected_live_count);

            let ref_prefill = |embeds: &MxArray, caches: &mut [KVCache]| -> MxArray {
                let offset = caches.first().map(KVCache::get_offset).unwrap_or(0);
                let seq_len = embeds.shape_at(1).unwrap() as i32;
                let mask = (offset > 0 && seq_len > 1)
                    .then(|| create_causal_mask(seq_len, Some(offset), None).unwrap());
                let mut h = embeds.clone();
                for (layer, cache) in decoder.layers.iter().zip(caches.iter_mut()) {
                    h = layer
                        .forward_cached_without_attention_eval(&h, mask.as_ref(), cache)
                        .unwrap();
                }
                let normed = decoder.final_norm.forward(&h).unwrap();
                let s = normed.shape_at(1).unwrap();
                decoder
                    .embedding
                    .as_linear(&normed.slice_axis(1, s - 1, s).unwrap())
                    .unwrap()
                    .reshape(&[vocab_size as i64])
                    .unwrap()
            };

            let prompt_embeds = decoder.embed_token_ids(&[1, 5, 11, 23, 37]).unwrap();
            let mut fused_caches: Vec<KVCache> = (0..num_layers).map(|_| KVCache::new()).collect();
            let mut ref_caches: Vec<KVCache> = (0..num_layers).map(|_| KVCache::new()).collect();

            // Pre-reserve for prompt + generation + streaming suffix and check capacity stays fixed.
            decoder.reserve_caches(&mut fused_caches, 32).unwrap();
            assert!(fused_caches[0].keys_ref().is_none());
            let reserved_cap = kv_cache_pending_rows(&fused_caches[0]);
            assert_eq!(reserved_cap, KV_CACHE_CHUNK_SIZE as i64);

            // 1. Prefill at offset == 0
            let fused_logits_0 = decoder.prefill(&prompt_embeds, &mut fused_caches).unwrap();
            let ref_logits_0 = ref_prefill(&prompt_embeds, &mut ref_caches);
            assert_eq!(fused_caches[0].capacity().unwrap(), reserved_cap);
            assert_eq!(kv_cache_pending_rows(&fused_caches[0]), 0);
            assert_eq!(fused_caches[0].get_offset(), 5);

            let tol = if quant.is_some() { 0.08 } else { 0.04 };
            let assert_close = |tag: &str, got: &MxArray, want: &MxArray| {
                let g = got
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();
                let w = want
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();
                let max_diff = g
                    .iter()
                    .zip(&w)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff <= tol,
                    "quant={quant:?} {tag}: max_diff={max_diff:e} > {tol:e}"
                );
            };
            assert_close("prefill_offset0", &fused_logits_0, &ref_logits_0);

            // 2. Two fused decode steps
            let mut kv = FusedKv::take(&mut fused_caches).unwrap();
            for tok in [17u32, 42u32] {
                let tok_arr = MxArray::from_uint32(&[tok], &[1]).unwrap();
                let got = decoder.decode_fused(&tok_arr, &mut kv).unwrap();
                let emb = decoder.embed_token_ids(&[tok]).unwrap();
                let want = ref_prefill(&emb, &mut ref_caches);
                assert_close(&format!("decode_tok_{tok}"), &got, &want);
            }
            kv.restore(&mut fused_caches);
            assert_eq!(fused_caches[0].capacity().unwrap(), reserved_cap);
            assert_eq!(fused_caches[0].get_offset(), 7);

            // 3. Streaming revision: trim to stable prefix (offset=3) and prefill offset > 0!
            for c in &mut fused_caches {
                c.trim(3);
            }
            for c in &mut ref_caches {
                c.trim(3);
            }
            let stream_suffix = decoder.embed_token_ids(&[9, 14, 28, 31]).unwrap();
            let fused_stream = decoder.prefill(&stream_suffix, &mut fused_caches).unwrap();
            let ref_stream = ref_prefill(&stream_suffix, &mut ref_caches);
            assert_eq!(fused_caches[0].get_offset(), 7);
            assert_eq!(fused_caches[0].capacity().unwrap(), reserved_cap);
            assert_close("streaming_prefill_offset3", &fused_stream, &ref_stream);

            // 4. Follow-up decode step after streaming prefill
            let mut kv2 = FusedKv::take(&mut fused_caches).unwrap();
            let tok_arr = MxArray::from_uint32(&[60], &[1]).unwrap();
            let got_after = decoder.decode_fused(&tok_arr, &mut kv2).unwrap();
            let want_after = ref_prefill(&decoder.embed_token_ids(&[60]).unwrap(), &mut ref_caches);
            assert_close("decode_after_stream_prefill", &got_after, &want_after);
            kv2.restore(&mut fused_caches);
        }

        // Verify audio embedding dtype cast in `embed_prompt_ids` prevents F16+BF16 -> F32 promotion.
        let mut f16_params = HashMap::new();
        f16_params.insert(
            "language_model.embed_tokens.weight".into(),
            det_tensor(
                &[vocab_size as i64, hidden_size as i64],
                501,
                0.05,
                DType::Float16,
            ),
        );
        f16_params.insert(
            "language_model.norm.weight".into(),
            det_tensor(&[hidden_size as i64], 502, 0.1, DType::Float16)
                .add_scalar(1.0)
                .unwrap(),
        );
        for l in 0..num_layers {
            let p = format!("language_model.layers.{l}");
            for (k, sh) in [
                ("input_layernorm.weight", vec![hidden_size as i64]),
                ("post_attention_layernorm.weight", vec![hidden_size as i64]),
                ("self_attn.q_norm.weight", vec![head_dim as i64]),
                ("self_attn.k_norm.weight", vec![head_dim as i64]),
                (
                    "self_attn.q_proj.weight",
                    vec![(num_heads * head_dim) as i64, hidden_size as i64],
                ),
                (
                    "self_attn.k_proj.weight",
                    vec![(num_kv_heads * head_dim) as i64, hidden_size as i64],
                ),
                (
                    "self_attn.v_proj.weight",
                    vec![(num_kv_heads * head_dim) as i64, hidden_size as i64],
                ),
                (
                    "self_attn.o_proj.weight",
                    vec![hidden_size as i64, (num_heads * head_dim) as i64],
                ),
                (
                    "mlp.gate_proj.weight",
                    vec![intermediate_size as i64, hidden_size as i64],
                ),
                (
                    "mlp.up_proj.weight",
                    vec![intermediate_size as i64, hidden_size as i64],
                ),
                (
                    "mlp.down_proj.weight",
                    vec![hidden_size as i64, intermediate_size as i64],
                ),
            ] {
                f16_params.insert(
                    format!("{p}.{k}"),
                    det_tensor(&sh, 510 + l, 0.05, DType::Float16),
                );
            }
        }
        let (f16_decoder, _) = TextDecoder::from_params(&f16_params, text_config, None).unwrap();
        let bf16_audio = det_tensor(&[3, hidden_size as i64], 600, 0.1, DType::BFloat16);
        let prompt = f16_decoder
            .embed_prompt_ids(&bf16_audio, &[1, 2], &[3, 4])
            .unwrap();
        assert_eq!(
            prompt.dtype().unwrap(),
            DType::Float16,
            "BF16 audio must cast to F16 prefix dtype instead of promoting to F32"
        );
        assert_eq!(
            prompt.shape().unwrap().as_ref(),
            &[1, 7, hidden_size as i64]
        );
    }

    #[test]
    fn text_decoder_reserve_caches_caps_horizon_and_grows_cleanly_on_decode() {
        use mlx_core::array::mask::create_causal_mask;

        let hidden_size = 256usize;
        let num_heads = 2usize;
        let num_kv_heads = 1usize;
        let head_dim = 128usize;
        let intermediate_size = 512usize;
        let vocab_size = 64usize;
        let num_layers = 2usize;

        let text_config = TextConfig {
            head_dim,
            hidden_size,
            intermediate_size,
            max_position_embeddings: 65_536,
            num_attention_heads: num_heads,
            num_hidden_layers: num_layers,
            num_key_value_heads: num_kv_heads,
            rms_norm_eps: 1e-6,
            rope_parameters: RopeParameters {
                rope_theta: 1_000_000.0,
            },
            tie_word_embeddings: true,
            vocab_size,
        };

        let mut params = HashMap::new();
        params.insert(
            "language_model.embed_tokens.weight".into(),
            det_tensor(
                &[vocab_size as i64, hidden_size as i64],
                701,
                0.08,
                DType::BFloat16,
            ),
        );
        params.insert(
            "language_model.norm.weight".into(),
            det_tensor(&[hidden_size as i64], 702, 0.1, DType::BFloat16)
                .add_scalar(1.0)
                .unwrap(),
        );
        for l in 0..num_layers {
            let p = format!("language_model.layers.{l}");
            let seed = 800 + l * 30;
            params.insert(
                format!("{p}.input_layernorm.weight"),
                det_tensor(&[hidden_size as i64], seed, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.post_attention_layernorm.weight"),
                det_tensor(&[hidden_size as i64], seed + 1, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.self_attn.q_norm.weight"),
                det_tensor(&[head_dim as i64], seed + 2, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.self_attn.k_norm.weight"),
                det_tensor(&[head_dim as i64], seed + 3, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            for (name, shape, s_off) in [
                (
                    "self_attn.q_proj.weight",
                    [(num_heads * head_dim) as i64, hidden_size as i64],
                    4,
                ),
                (
                    "self_attn.k_proj.weight",
                    [(num_kv_heads * head_dim) as i64, hidden_size as i64],
                    5,
                ),
                (
                    "self_attn.v_proj.weight",
                    [(num_kv_heads * head_dim) as i64, hidden_size as i64],
                    6,
                ),
                (
                    "self_attn.o_proj.weight",
                    [hidden_size as i64, (num_heads * head_dim) as i64],
                    7,
                ),
                (
                    "mlp.gate_proj.weight",
                    [intermediate_size as i64, hidden_size as i64],
                    8,
                ),
                (
                    "mlp.up_proj.weight",
                    [intermediate_size as i64, hidden_size as i64],
                    9,
                ),
                (
                    "mlp.down_proj.weight",
                    [hidden_size as i64, intermediate_size as i64],
                    10,
                ),
            ] {
                params.insert(
                    format!("{p}.{name}"),
                    det_tensor(&shape, seed + s_off, 0.05, DType::BFloat16),
                );
            }
        }
        let (decoder, _) = TextDecoder::from_params(&params, text_config, None).unwrap();

        // 1. Huge max_tokens budget (60_000) must cap initial KV reservation to
        //    `(prompt + ASR_RESERVE_DECODE_HORIZON)` rounded to `KV_CACHE_CHUNK_SIZE`,
        //    deferring allocation until prefill computes actual per-layer K/V dtypes.
        let mut capped_caches: Vec<KVCache> = (0..num_layers).map(|_| KVCache::new()).collect();
        let prompt_positions = 20usize;
        let huge_max_tokens = 60_000usize;
        decoder
            .reserve_caches(
                &mut capped_caches,
                asr_reserve_rows(prompt_positions, huge_max_tokens),
            )
            .unwrap();
        let expected_cap = (prompt_positions + ASR_RESERVE_DECODE_HORIZON)
            .div_ceil(KV_CACHE_CHUNK_SIZE)
            * KV_CACHE_CHUNK_SIZE;
        assert_eq!(expected_cap, 768);
        for cache in &capped_caches {
            assert!(cache.keys_ref().is_none());
            assert_eq!(kv_cache_pending_rows(cache), expected_cap as i64);
        }
        let short_ids: Vec<u32> = (0..prompt_positions)
            .map(|i| (i % vocab_size) as u32)
            .collect();
        let short_embeds = decoder.embed_token_ids(&short_ids).unwrap();
        let _ = decoder.prefill(&short_embeds, &mut capped_caches).unwrap();
        for cache in &capped_caches {
            assert_eq!(cache.capacity().unwrap(), expected_cap as i64);
            assert_eq!(kv_cache_pending_rows(cache), 0);
        }
        // Re-reserving on existing caches (streaming path) with a huge budget
        // also stays bounded by `ASR_RESERVE_DECODE_HORIZON`.
        decoder
            .reserve_caches(&mut capped_caches, asr_reserve_rows(300, huge_max_tokens))
            .unwrap();
        let expected_grown_cap =
            (300 + ASR_RESERVE_DECODE_HORIZON).div_ceil(KV_CACHE_CHUNK_SIZE) * KV_CACHE_CHUNK_SIZE;
        assert_eq!(expected_grown_cap, 1024);
        for cache in &capped_caches {
            assert_eq!(cache.capacity().unwrap(), expected_grown_cap as i64);
        }

        // 2. Generation past the initial reserved capacity grows KV buffers
        //    smoothly in `KV_CACHE_CHUNK_SIZE` slabs and preserves logits.
        let prompt_len = KV_CACHE_CHUNK_SIZE - 6; // 250 tokens -> reserves 256 rows
        let prompt_ids: Vec<u32> = (0..prompt_len).map(|i| (i % vocab_size) as u32).collect();
        let prompt_embeds = decoder.embed_token_ids(&prompt_ids).unwrap();
        let mut fused_caches: Vec<KVCache> = (0..num_layers).map(|_| KVCache::new()).collect();
        let mut ref_caches: Vec<KVCache> = (0..num_layers).map(|_| KVCache::new()).collect();

        decoder
            .reserve_caches(&mut fused_caches, asr_reserve_rows(prompt_len, 1))
            .unwrap();
        assert!(fused_caches[0].keys_ref().is_none());
        assert_eq!(
            kv_cache_pending_rows(&fused_caches[0]),
            KV_CACHE_CHUNK_SIZE as i64
        );

        let ref_step = |embeds: &MxArray, caches: &mut [KVCache]| -> MxArray {
            let offset = caches.first().map(KVCache::get_offset).unwrap_or(0);
            let seq_len = embeds.shape_at(1).unwrap() as i32;
            let mask = (offset > 0 && seq_len > 1)
                .then(|| create_causal_mask(seq_len, Some(offset), None).unwrap());
            let mut h = embeds.clone();
            for (layer, cache) in decoder.layers.iter().zip(caches.iter_mut()) {
                h = layer
                    .forward_cached_without_attention_eval(&h, mask.as_ref(), cache)
                    .unwrap();
            }
            let normed = decoder.final_norm.forward(&h).unwrap();
            let s = normed.shape_at(1).unwrap();
            decoder
                .embedding
                .as_linear(&normed.slice_axis(1, s - 1, s).unwrap())
                .unwrap()
                .reshape(&[vocab_size as i64])
                .unwrap()
        };

        let fused_prefill = decoder.prefill(&prompt_embeds, &mut fused_caches).unwrap();
        let ref_prefill = ref_step(&prompt_embeds, &mut ref_caches);
        assert_eq!(fused_caches[0].get_offset(), prompt_len as i32);
        assert_eq!(
            fused_caches[0].capacity().unwrap(),
            KV_CACHE_CHUNK_SIZE as i64
        );
        let check_close = |tag: &str, got: &MxArray, want: &MxArray| {
            let g = got
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let w = want
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let max_diff = g
                .iter()
                .zip(&w)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff <= 0.05, "{tag}: max_diff={max_diff:e} > 0.05");
        };
        check_close("prefill", &fused_prefill, &ref_prefill);

        // Decode 12 tokens so total length reaches 262 > initial capacity (256).
        let mut kv = FusedKv::take(&mut fused_caches).unwrap();
        for step_idx in 0..12u32 {
            let tok = (step_idx * 7 + 3) % vocab_size as u32;
            let tok_arr = MxArray::from_uint32(&[tok], &[1]).unwrap();
            let got = decoder.decode_fused(&tok_arr, &mut kv).unwrap();
            let emb = decoder.embed_token_ids(&[tok]).unwrap();
            let want = ref_step(&emb, &mut ref_caches);
            check_close(&format!("decode_past_cap_step_{step_idx}"), &got, &want);
        }
        kv.restore(&mut fused_caches);
        assert_eq!(fused_caches[0].get_offset(), (prompt_len + 12) as i32);
        assert_eq!(
            fused_caches[0].capacity().unwrap(),
            (2 * KV_CACHE_CHUNK_SIZE) as i64
        );
    }

    #[test]
    fn text_decoder_mixed_dtype_reservation_preserves_kv_dtype_and_logits() {
        let hidden_size = 256usize;
        let num_heads = 2usize;
        let num_kv_heads = 1usize;
        let head_dim = 128usize;
        let intermediate_size = 512usize;
        let vocab_size = 64usize;
        let num_layers = 2usize;

        let text_config = TextConfig {
            head_dim,
            hidden_size,
            intermediate_size,
            max_position_embeddings: 8192,
            num_attention_heads: num_heads,
            num_hidden_layers: num_layers,
            num_key_value_heads: num_kv_heads,
            rms_norm_eps: 1e-6,
            rope_parameters: RopeParameters {
                rope_theta: 1_000_000.0,
            },
            tie_word_embeddings: true,
            vocab_size,
        };

        // Mixed-dtype checkpoint fixture: BF16 embeddings & projections with
        // FP32 `input_layernorm`, causing K/V tensors to promote to FP32 even
        // though `prompt_embeddings` is BF16.
        let mut params = HashMap::new();
        params.insert(
            "language_model.embed_tokens.weight".into(),
            det_tensor(
                &[vocab_size as i64, hidden_size as i64],
                901,
                0.08,
                DType::BFloat16,
            ),
        );
        params.insert(
            "language_model.norm.weight".into(),
            det_tensor(&[hidden_size as i64], 902, 0.1, DType::BFloat16)
                .add_scalar(1.0)
                .unwrap(),
        );
        for l in 0..num_layers {
            let p = format!("language_model.layers.{l}");
            let seed = 950 + l * 30;
            params.insert(
                format!("{p}.input_layernorm.weight"),
                det_tensor(&[hidden_size as i64], seed, 0.1, DType::Float32)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.post_attention_layernorm.weight"),
                det_tensor(&[hidden_size as i64], seed + 1, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.self_attn.q_norm.weight"),
                det_tensor(&[head_dim as i64], seed + 2, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.self_attn.k_norm.weight"),
                det_tensor(&[head_dim as i64], seed + 3, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            for (name, shape, s_off) in [
                (
                    "self_attn.q_proj.weight",
                    [(num_heads * head_dim) as i64, hidden_size as i64],
                    4,
                ),
                (
                    "self_attn.k_proj.weight",
                    [(num_kv_heads * head_dim) as i64, hidden_size as i64],
                    5,
                ),
                (
                    "self_attn.v_proj.weight",
                    [(num_kv_heads * head_dim) as i64, hidden_size as i64],
                    6,
                ),
                (
                    "self_attn.o_proj.weight",
                    [hidden_size as i64, (num_heads * head_dim) as i64],
                    7,
                ),
                (
                    "mlp.gate_proj.weight",
                    [intermediate_size as i64, hidden_size as i64],
                    8,
                ),
                (
                    "mlp.up_proj.weight",
                    [intermediate_size as i64, hidden_size as i64],
                    9,
                ),
                (
                    "mlp.down_proj.weight",
                    [hidden_size as i64, intermediate_size as i64],
                    10,
                ),
            ] {
                params.insert(
                    format!("{p}.{name}"),
                    det_tensor(&shape, seed + s_off, 0.05, DType::BFloat16),
                );
            }
        }
        let (decoder, _) = TextDecoder::from_params(&params, text_config, None).unwrap();

        let prompt_ids = [1u32, 7, 13, 21, 35, 49];
        let prompt_embeds = decoder.embed_token_ids(&prompt_ids).unwrap();
        assert_eq!(prompt_embeds.dtype().unwrap(), DType::BFloat16);

        let mut reserved_caches: Vec<KVCache> = (0..num_layers).map(|_| KVCache::new()).collect();
        let mut unreserved_caches: Vec<KVCache> = (0..num_layers).map(|_| KVCache::new()).collect();

        // Reserve 600 rows -> rounds up to 768 without eagerly allocating BF16 buffers.
        let reserve_rows = 600usize;
        let expected_cap = reserve_rows.div_ceil(KV_CACHE_CHUNK_SIZE) * KV_CACHE_CHUNK_SIZE;
        assert_eq!(expected_cap, 768);
        decoder
            .reserve_caches(&mut reserved_caches, reserve_rows)
            .unwrap();
        for cache in &reserved_caches {
            assert!(cache.keys_ref().is_none());
            assert!(cache.values_ref().is_none());
            assert_eq!(kv_cache_pending_rows(cache), expected_cap as i64);
        }

        let logits_reserved = decoder
            .prefill(&prompt_embeds, &mut reserved_caches)
            .unwrap();
        let logits_unreserved = decoder
            .prefill(&prompt_embeds, &mut unreserved_caches)
            .unwrap();

        // 1. Reserved prefill allocated FP32 K/V buffers at the reserved capacity (NOT BF16).
        for (layer_idx, cache) in reserved_caches.iter().enumerate() {
            let k = cache.keys_ref().expect("reserved keys allocated");
            let v = cache.values_ref().expect("reserved values allocated");
            assert_eq!(
                k.dtype().unwrap(),
                DType::Float32,
                "layer {layer_idx} K dtype must stay Float32"
            );
            assert_eq!(
                v.dtype().unwrap(),
                DType::Float32,
                "layer {layer_idx} V dtype must stay Float32"
            );
            assert_eq!(cache.capacity().unwrap(), expected_cap as i64);
            assert_eq!(kv_cache_pending_rows(cache), 0);
        }
        assert_eq!(
            unreserved_caches[0].capacity().unwrap(),
            KV_CACHE_CHUNK_SIZE as i64
        );
        assert_eq!(
            unreserved_caches[0].keys_ref().unwrap().dtype().unwrap(),
            DType::Float32
        );

        let assert_bit_identical = |tag: &str, a: &MxArray, b: &MxArray| {
            assert_eq!(a.dtype().unwrap(), b.dtype().unwrap(), "{tag}: dtype");
            let av: Vec<u32> = a
                .to_float32_vec()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            let bv: Vec<u32> = b
                .to_float32_vec()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(av, bv, "{tag}: logits must be bit-identical");
        };

        // 2. Reserved vs unreserved prefill + decode logits are bit-identical.
        assert_bit_identical("prefill", &logits_reserved, &logits_unreserved);

        let mut kv_res = FusedKv::take(&mut reserved_caches).unwrap();
        let mut kv_unres = FusedKv::take(&mut unreserved_caches).unwrap();
        for tok in [3u32, 19, 44, 61] {
            let tok_arr = MxArray::from_uint32(&[tok], &[1]).unwrap();
            let got_res = decoder.decode_fused(&tok_arr, &mut kv_res).unwrap();
            let got_unres = decoder.decode_fused(&tok_arr, &mut kv_unres).unwrap();
            assert_bit_identical(&format!("decode_tok_{tok}"), &got_res, &got_unres);
        }
        kv_res.restore(&mut reserved_caches);
        kv_unres.restore(&mut unreserved_caches);

        // 3. Growing a live reserved cache preserves FP32 K/V dtype.
        decoder.reserve_caches(&mut reserved_caches, 900).unwrap();
        for (layer_idx, cache) in reserved_caches.iter().enumerate() {
            assert_eq!(cache.capacity().unwrap(), 1024);
            assert_eq!(
                cache.keys_ref().unwrap().dtype().unwrap(),
                DType::Float32,
                "layer {layer_idx} grown K dtype must stay Float32"
            );
            assert_eq!(
                cache.values_ref().unwrap().dtype().unwrap(),
                DType::Float32,
                "layer {layer_idx} grown V dtype must stay Float32"
            );
        }
    }

    #[test]
    fn text_decoder_fp32_knorm_promotes_key_cache_dtype_and_matches_reference() {
        let hidden_size = 256usize;
        let num_heads = 2usize;
        let num_kv_heads = 1usize;
        let head_dim = 128usize;
        let intermediate_size = 512usize;
        let vocab_size = 64usize;
        let num_layers = 2usize;

        let text_config = TextConfig {
            head_dim,
            hidden_size,
            intermediate_size,
            max_position_embeddings: 8192,
            num_attention_heads: num_heads,
            num_hidden_layers: num_layers,
            num_key_value_heads: num_kv_heads,
            rms_norm_eps: 1e-6,
            rope_parameters: RopeParameters {
                rope_theta: 1_000_000.0,
            },
            tie_word_embeddings: true,
            vocab_size,
        };

        // BF16 projections and BF16 input_layernorm, with FP32 k_norm only:
        // K-projection starts BF16 and promotes to FP32 during QK-Norm, so
        // the fused plan's key cache must be allocated as FP32 (not BF16).
        let mut params = HashMap::new();
        params.insert(
            "language_model.embed_tokens.weight".into(),
            det_tensor(
                &[vocab_size as i64, hidden_size as i64],
                1201,
                0.08,
                DType::BFloat16,
            ),
        );
        params.insert(
            "language_model.norm.weight".into(),
            det_tensor(&[hidden_size as i64], 1202, 0.1, DType::BFloat16)
                .add_scalar(1.0)
                .unwrap(),
        );
        for l in 0..num_layers {
            let p = format!("language_model.layers.{l}");
            let seed = 1250 + l * 30;
            params.insert(
                format!("{p}.input_layernorm.weight"),
                det_tensor(&[hidden_size as i64], seed, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.post_attention_layernorm.weight"),
                det_tensor(&[hidden_size as i64], seed + 1, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.self_attn.q_norm.weight"),
                det_tensor(&[head_dim as i64], seed + 2, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.self_attn.k_norm.weight"),
                det_tensor(&[head_dim as i64], seed + 3, 0.1, DType::Float32)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            for (name, shape, s_off) in [
                (
                    "self_attn.q_proj.weight",
                    [(num_heads * head_dim) as i64, hidden_size as i64],
                    4,
                ),
                (
                    "self_attn.k_proj.weight",
                    [(num_kv_heads * head_dim) as i64, hidden_size as i64],
                    5,
                ),
                (
                    "self_attn.v_proj.weight",
                    [(num_kv_heads * head_dim) as i64, hidden_size as i64],
                    6,
                ),
                (
                    "self_attn.o_proj.weight",
                    [hidden_size as i64, (num_heads * head_dim) as i64],
                    7,
                ),
                (
                    "mlp.gate_proj.weight",
                    [intermediate_size as i64, hidden_size as i64],
                    8,
                ),
                (
                    "mlp.up_proj.weight",
                    [intermediate_size as i64, hidden_size as i64],
                    9,
                ),
                (
                    "mlp.down_proj.weight",
                    [hidden_size as i64, intermediate_size as i64],
                    10,
                ),
            ] {
                params.insert(
                    format!("{p}.{name}"),
                    det_tensor(&shape, seed + s_off, 0.05, DType::BFloat16),
                );
            }
        }
        let (decoder, _) = TextDecoder::from_params(&params, text_config, None).unwrap();

        let prompt_ids = [1u32, 7, 13, 21, 35, 49];
        let prompt_embeds = decoder.embed_token_ids(&prompt_ids).unwrap();
        let mut fused_caches: Vec<KVCache> = (0..num_layers).map(|_| KVCache::new()).collect();
        let mut ref_caches: Vec<KVCache> = (0..num_layers).map(|_| KVCache::new()).collect();

        let ref_step = |embeds: &MxArray, caches: &mut [KVCache]| -> MxArray {
            let offset = caches.first().map(KVCache::get_offset).unwrap_or(0);
            let seq_len = embeds.shape_at(1).unwrap() as i32;
            let mask = (offset > 0 && seq_len > 1).then(|| {
                mlx_core::array::mask::create_causal_mask(seq_len, Some(offset), None).unwrap()
            });
            let mut h = embeds.clone();
            for (layer, cache) in decoder.layers.iter().zip(caches.iter_mut()) {
                h = layer
                    .forward_cached_without_attention_eval(&h, mask.as_ref(), cache)
                    .unwrap();
            }
            let normed = decoder.final_norm.forward(&h).unwrap();
            let s = normed.shape_at(1).unwrap();
            decoder
                .embedding
                .as_linear(&normed.slice_axis(1, s - 1, s).unwrap())
                .unwrap()
                .reshape(&[vocab_size as i64])
                .unwrap()
        };

        let fused_prefill = decoder.prefill(&prompt_embeds, &mut fused_caches).unwrap();
        let ref_prefill = ref_step(&prompt_embeds, &mut ref_caches);

        for (layer_idx, (fc, rc)) in fused_caches.iter().zip(&ref_caches).enumerate() {
            assert_eq!(
                fc.keys_ref().unwrap().dtype().unwrap(),
                DType::Float32,
                "layer {layer_idx} fused K cache must retain FP32 promoted by k_norm"
            );
            assert_eq!(
                fc.keys_ref().unwrap().dtype().unwrap(),
                rc.keys_ref().unwrap().dtype().unwrap(),
                "layer {layer_idx} fused vs ref K cache dtype"
            );
            assert_eq!(
                fc.values_ref().unwrap().dtype().unwrap(),
                rc.values_ref().unwrap().dtype().unwrap(),
                "layer {layer_idx} fused vs ref V cache dtype"
            );
        }

        let check_close = |tag: &str, got: &MxArray, want: &MxArray| {
            let g = got
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let w = want
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let max_diff = g
                .iter()
                .zip(&w)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff <= 1e-2, "{tag}: max_diff={max_diff}");
        };
        check_close("fp32_knorm_prefill", &fused_prefill, &ref_prefill);

        let mut kv_fused = FusedKv::take(&mut fused_caches).unwrap();
        for tok in [3u32, 19, 44, 61] {
            let tok_arr = MxArray::from_uint32(&[tok], &[1]).unwrap();
            let got = decoder.decode_fused(&tok_arr, &mut kv_fused).unwrap();
            let tok_emb = decoder.embed_token_ids(&[tok]).unwrap();
            let want = ref_step(&tok_emb, &mut ref_caches);
            check_close(&format!("fp32_knorm_decode_{tok}"), &got, &want);
        }
        kv_fused.restore(&mut fused_caches);
    }

    #[test]
    fn text_decoder_production_validation_rejects_malformed_dense_and_packed_weights() {
        let hidden_size = 128usize;
        let num_heads = 2usize;
        let num_kv_heads = 1usize;
        let head_dim = 64usize;
        let intermediate_size = 256usize;
        let vocab_size = 64usize;
        let num_layers = 1usize;

        let text_config = TextConfig {
            head_dim,
            hidden_size,
            intermediate_size,
            max_position_embeddings: 1024,
            num_attention_heads: num_heads,
            num_hidden_layers: num_layers,
            num_key_value_heads: num_kv_heads,
            rms_norm_eps: 1e-6,
            rope_parameters: RopeParameters {
                rope_theta: 1_000_000.0,
            },
            tie_word_embeddings: true,
            vocab_size,
        };

        let build_params = |quant: Option<&AsrQuantization>| -> HashMap<String, MxArray> {
            let mut params = HashMap::new();
            let insert_linear =
                |params: &mut HashMap<String, MxArray>, base: &str, dense: MxArray| {
                    if let Some(q) = quant {
                        let (w, s, b) = quantize_tensor(&dense, q.group_size, q.bits, &q.mode);
                        params.insert(format!("{base}.weight"), w);
                        params.insert(format!("{base}.scales"), s);
                        if let Some(b) = b {
                            params.insert(format!("{base}.biases"), b);
                        }
                    } else {
                        params.insert(format!("{base}.weight"), dense);
                    }
                };
            insert_linear(
                &mut params,
                "language_model.embed_tokens",
                det_tensor(
                    &[vocab_size as i64, hidden_size as i64],
                    1,
                    0.08,
                    DType::BFloat16,
                ),
            );
            params.insert(
                "language_model.norm.weight".into(),
                det_tensor(&[hidden_size as i64], 2, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            let p = "language_model.layers.0";
            params.insert(
                format!("{p}.input_layernorm.weight"),
                det_tensor(&[hidden_size as i64], 10, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.post_attention_layernorm.weight"),
                det_tensor(&[hidden_size as i64], 11, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.self_attn.q_norm.weight"),
                det_tensor(&[head_dim as i64], 12, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.self_attn.k_norm.weight"),
                det_tensor(&[head_dim as i64], 13, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            for (suffix, shape, seed) in [
                (
                    "self_attn.q_proj",
                    [(num_heads * head_dim) as i64, hidden_size as i64],
                    14,
                ),
                (
                    "self_attn.k_proj",
                    [(num_kv_heads * head_dim) as i64, hidden_size as i64],
                    15,
                ),
                (
                    "self_attn.v_proj",
                    [(num_kv_heads * head_dim) as i64, hidden_size as i64],
                    16,
                ),
                (
                    "self_attn.o_proj",
                    [hidden_size as i64, (num_heads * head_dim) as i64],
                    17,
                ),
                (
                    "mlp.gate_proj",
                    [intermediate_size as i64, hidden_size as i64],
                    18,
                ),
                (
                    "mlp.up_proj",
                    [intermediate_size as i64, hidden_size as i64],
                    19,
                ),
                (
                    "mlp.down_proj",
                    [hidden_size as i64, intermediate_size as i64],
                    20,
                ),
            ] {
                insert_linear(
                    &mut params,
                    &format!("{p}.{suffix}"),
                    det_tensor(&shape, seed, 0.05, DType::BFloat16),
                );
            }
            params
        };

        // 1. Dense checkpoint validation (including 1-row `o_proj.weight` which would
        //    silently broadcast in `hidden + attn_out` without production validation).
        let dense_base = build_params(None);
        TextDecoder::validate_params(&dense_base, &text_config, None).unwrap();

        let dense_cases: Vec<(&str, &str, Box<dyn Fn(&mut HashMap<String, MxArray>)>)> = vec![
            (
                "1-row o_proj.weight",
                "o_proj.weight",
                Box::new(|p| {
                    p.insert(
                        "language_model.layers.0.self_attn.o_proj.weight".into(),
                        det_tensor(
                            &[1, (num_heads * head_dim) as i64],
                            99,
                            0.05,
                            DType::BFloat16,
                        ),
                    );
                }),
            ),
            (
                "1-row down_proj.weight",
                "down_proj.weight",
                Box::new(|p| {
                    p.insert(
                        "language_model.layers.0.mlp.down_proj.weight".into(),
                        det_tensor(&[1, intermediate_size as i64], 99, 0.05, DType::BFloat16),
                    );
                }),
            ),
            (
                "wrong q_norm.weight length",
                "q_norm.weight",
                Box::new(|p| {
                    p.insert(
                        "language_model.layers.0.self_attn.q_norm.weight".into(),
                        det_tensor(&[hidden_size as i64], 99, 0.05, DType::BFloat16),
                    );
                }),
            ),
            (
                "wrong final norm.weight length",
                "language_model.norm.weight",
                Box::new(|p| {
                    p.insert(
                        "language_model.norm.weight".into(),
                        det_tensor(&[1], 99, 0.05, DType::BFloat16),
                    );
                }),
            ),
            (
                "wrong embed_tokens.weight shape",
                "embed_tokens.weight",
                Box::new(|p| {
                    p.insert(
                        "language_model.embed_tokens.weight".into(),
                        det_tensor(&[1, hidden_size as i64], 99, 0.05, DType::BFloat16),
                    );
                }),
            ),
        ];

        for (label, expected_substr, mutate) in dense_cases {
            let mut bad = dense_base.clone();
            mutate(&mut bad);
            // Assert production validator rejects directly (independent of #[cfg(test)] layers).
            let val_err = TextDecoder::validate_params(&bad, &text_config, None)
                .err()
                .unwrap_or_else(|| panic!("validate_params must reject {label}"));
            assert!(
                val_err.reason.contains("Qwen3-ASR") && val_err.reason.contains(expected_substr),
                "{label}: unexpected validate_params error: {:?}",
                val_err.reason
            );
            // Assert TextDecoder::from_params surfaces the production validator error before
            // constructing any test layers or fused plan.
            let load_err = TextDecoder::from_params(&bad, text_config.clone(), None)
                .err()
                .unwrap_or_else(|| panic!("TextDecoder::from_params must reject {label}"));
            assert!(
                load_err.reason.contains("Qwen3-ASR") && load_err.reason.contains(expected_substr),
                "{label}: unexpected from_params error: {:?}",
                load_err.reason
            );
        }

        // Untied config rejected unconditionally by production validator.
        let mut untied_cfg = text_config.clone();
        untied_cfg.tie_word_embeddings = false;
        assert!(TextDecoder::validate_params(&dense_base, &untied_cfg, None).is_err());
        assert!(TextDecoder::from_params(&dense_base, untied_cfg, None).is_err());

        // 2. Affine packed checkpoint validation (malformed packed weights, scales, sidecars).
        let affine_q = AsrQuantization {
            bits: 4,
            group_size: 64,
            mode: "affine".into(),
            symmetric_zero_point: None,
        };
        let affine_base = build_params(Some(&affine_q));
        TextDecoder::validate_params(&affine_base, &text_config, Some(&affine_q)).unwrap();

        let packed_cols = (num_heads * head_dim * affine_q.bits as usize / 32) as i64;
        let sidecar_cols = (num_heads * head_dim / affine_q.group_size as usize) as i64;
        let affine_cases: Vec<(&str, Box<dyn Fn(&mut HashMap<String, MxArray>)>)> = vec![
            (
                "1-row packed o_proj.weight",
                Box::new(|p| {
                    p.insert(
                        "language_model.layers.0.self_attn.o_proj.weight".into(),
                        MxArray::zeros(&[1, packed_cols], Some(DType::Uint32)).unwrap(),
                    );
                }),
            ),
            (
                "wrong packed o_proj.scales shape",
                Box::new(|p| {
                    p.insert(
                        "language_model.layers.0.self_attn.o_proj.scales".into(),
                        MxArray::zeros(&[hidden_size as i64, 1], Some(DType::BFloat16)).unwrap(),
                    );
                }),
            ),
            (
                "missing affine o_proj.biases",
                Box::new(|p| {
                    p.remove("language_model.layers.0.self_attn.o_proj.biases");
                }),
            ),
            (
                "non-floating affine o_proj.biases dtype",
                Box::new(|p| {
                    p.insert(
                        "language_model.layers.0.self_attn.o_proj.biases".into(),
                        MxArray::zeros(&[hidden_size as i64, sidecar_cols], Some(DType::Int32))
                            .unwrap(),
                    );
                }),
            ),
            (
                "non-uint32 packed o_proj.weight",
                Box::new(|p| {
                    p.insert(
                        "language_model.layers.0.self_attn.o_proj.weight".into(),
                        MxArray::zeros(&[hidden_size as i64, packed_cols], Some(DType::Int32))
                            .unwrap(),
                    );
                }),
            ),
            (
                "1-row packed embed_tokens.weight",
                Box::new(|p| {
                    p.insert(
                        "language_model.embed_tokens.weight".into(),
                        MxArray::zeros(&[1, packed_cols], Some(DType::Uint32)).unwrap(),
                    );
                }),
            ),
        ];

        for (label, mutate) in affine_cases {
            let mut bad = affine_base.clone();
            mutate(&mut bad);
            assert!(
                TextDecoder::validate_params(&bad, &text_config, Some(&affine_q)).is_err(),
                "validate_params must reject {label}"
            );
            assert!(
                TextDecoder::from_params(&bad, text_config.clone(), Some(affine_q.clone()))
                    .is_err(),
                "from_params must reject {label}"
            );
        }

        // Valid mixed-floating affine sidecars (BF16 scales + FP32 biases) must still pass.
        {
            let mut mixed = affine_base;
            let key = "language_model.layers.0.self_attn.o_proj.biases";
            let b_f32 = mixed.get(key).unwrap().astype(DType::Float32).unwrap();
            mixed.insert(key.into(), b_f32);
            TextDecoder::validate_params(&mixed, &text_config, Some(&affine_q)).unwrap();
            let _ = TextDecoder::from_params(&mixed, text_config.clone(), Some(affine_q)).unwrap();
        }

        // 3. MXFP4 packed checkpoint rejects unexpected `.biases`.
        let mxfp4_q = AsrQuantization {
            bits: 4,
            group_size: 32,
            mode: "mxfp4".into(),
            symmetric_zero_point: None,
        };
        let mut mxfp4_bad = build_params(Some(&mxfp4_q));
        mxfp4_bad.insert(
            "language_model.layers.0.self_attn.o_proj.biases".into(),
            MxArray::zeros(
                &[hidden_size as i64, (num_heads * head_dim / 32) as i64],
                Some(DType::BFloat16),
            )
            .unwrap(),
        );
        assert!(TextDecoder::validate_params(&mxfp4_bad, &text_config, Some(&mxfp4_q)).is_err());
        assert!(TextDecoder::from_params(&mxfp4_bad, text_config, Some(mxfp4_q)).is_err());
    }

    #[test]
    fn audio_attention_and_layer_from_params_reject_misaligned_shapes() {
        let num_mel_bins = 16usize;
        let downsample = 8usize;
        let d_model = 16usize;
        let heads = 4usize;
        let ffn_dim = 24usize;
        let output_dim = 16usize;
        let post_freq = AudioTower::post_cnn_length(num_mel_bins);
        let conv_out_in = downsample * post_freq;

        let config = AudioConfig {
            d_model,
            downsample_hidden_size: downsample,
            encoder_attention_heads: heads,
            encoder_ffn_dim: ffn_dim,
            encoder_layers: 1,
            max_position_embeddings: 32,
            n_window: 4,
            n_window_infer: 8,
            num_mel_bins,
            output_dim,
            conv_chunksize: Some(64),
        };

        let mut base = HashMap::new();
        base.insert(
            "audio_tower.conv2d1.weight".into(),
            det_tensor(&[downsample as i64, 3, 3, 1], 1, 0.2, DType::Float32),
        );
        base.insert(
            "audio_tower.conv2d1.bias".into(),
            det_tensor(&[downsample as i64], 2, 0.05, DType::Float32),
        );
        base.insert(
            "audio_tower.conv2d2.weight".into(),
            det_tensor(
                &[downsample as i64, 3, 3, downsample as i64],
                3,
                0.2,
                DType::Float32,
            ),
        );
        base.insert(
            "audio_tower.conv2d2.bias".into(),
            det_tensor(&[downsample as i64], 4, 0.05, DType::Float32),
        );
        base.insert(
            "audio_tower.conv2d3.weight".into(),
            det_tensor(
                &[downsample as i64, 3, 3, downsample as i64],
                5,
                0.2,
                DType::Float32,
            ),
        );
        base.insert(
            "audio_tower.conv2d3.bias".into(),
            det_tensor(&[downsample as i64], 6, 0.05, DType::Float32),
        );
        base.insert(
            "audio_tower.conv_out.weight".into(),
            det_tensor(
                &[d_model as i64, conv_out_in as i64],
                7,
                0.2,
                DType::Float32,
            ),
        );
        let lp = "audio_tower.layers.0";
        for (name, shape, seed) in [
            (
                "self_attn.q_proj.weight",
                vec![d_model as i64, d_model as i64],
                10,
            ),
            ("self_attn.q_proj.bias", vec![d_model as i64], 11),
            (
                "self_attn.k_proj.weight",
                vec![d_model as i64, d_model as i64],
                12,
            ),
            ("self_attn.k_proj.bias", vec![d_model as i64], 13),
            (
                "self_attn.v_proj.weight",
                vec![d_model as i64, d_model as i64],
                14,
            ),
            ("self_attn.v_proj.bias", vec![d_model as i64], 15),
            (
                "self_attn.out_proj.weight",
                vec![d_model as i64, d_model as i64],
                16,
            ),
            ("self_attn.out_proj.bias", vec![d_model as i64], 17),
            ("self_attn_layer_norm.weight", vec![d_model as i64], 18),
            ("self_attn_layer_norm.bias", vec![d_model as i64], 19),
            ("fc1.weight", vec![ffn_dim as i64, d_model as i64], 20),
            ("fc1.bias", vec![ffn_dim as i64], 21),
            ("fc2.weight", vec![d_model as i64, ffn_dim as i64], 22),
            ("fc2.bias", vec![d_model as i64], 23),
            ("final_layer_norm.weight", vec![d_model as i64], 24),
            ("final_layer_norm.bias", vec![d_model as i64], 25),
        ] {
            base.insert(
                format!("{lp}.{name}"),
                det_tensor(&shape, seed, 0.1, DType::Float32),
            );
        }
        base.insert(
            "audio_tower.ln_post.weight".into(),
            det_tensor(&[d_model as i64], 30, 0.1, DType::Float32),
        );
        base.insert(
            "audio_tower.ln_post.bias".into(),
            det_tensor(&[d_model as i64], 31, 0.1, DType::Float32),
        );
        base.insert(
            "multi_modal_projector.linear_1.weight".into(),
            det_tensor(&[d_model as i64, d_model as i64], 32, 0.1, DType::Float32),
        );
        base.insert(
            "multi_modal_projector.linear_1.bias".into(),
            det_tensor(&[d_model as i64], 33, 0.1, DType::Float32),
        );
        base.insert(
            "multi_modal_projector.linear_2.weight".into(),
            det_tensor(
                &[output_dim as i64, d_model as i64],
                34,
                0.1,
                DType::Float32,
            ),
        );
        base.insert(
            "multi_modal_projector.linear_2.bias".into(),
            det_tensor(&[output_dim as i64], 35, 0.1, DType::Float32),
        );

        // Baseline valid checkpoint loads cleanly.
        let attn_prefix = format!("{lp}.self_attn");
        assert!(AudioAttention::from_params(&base, &attn_prefix, &config).is_ok());
        assert!(AudioEncoderLayer::from_params(&base, 0, &config).is_ok());
        assert!(AudioTower::from_params(&base, config.clone()).is_ok());

        let d = d_model as i64;
        let f = ffn_dim as i64;

        // 1. Offsetting Q/K row counts (`d_model - 1` + `d_model + 1` + `d_model` == `3 * d_model`)
        //    would pass concatenation without per-projection shape validation and shift K rows into Q.
        let attn_cases: Vec<(&str, &str, Box<dyn Fn(&mut HashMap<String, MxArray>)>)> = vec![
            (
                "offsetting Q/K weights and biases",
                "q_proj.weight",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.self_attn.q_proj.weight"),
                        det_tensor(&[d - 1, d], 90, 0.1, DType::Float32),
                    );
                    p.insert(
                        format!("{lp}.self_attn.q_proj.bias"),
                        det_tensor(&[d - 1], 91, 0.1, DType::Float32),
                    );
                    p.insert(
                        format!("{lp}.self_attn.k_proj.weight"),
                        det_tensor(&[d + 1, d], 92, 0.1, DType::Float32),
                    );
                    p.insert(
                        format!("{lp}.self_attn.k_proj.bias"),
                        det_tensor(&[d + 1], 93, 0.1, DType::Float32),
                    );
                }),
            ),
            (
                "offsetting Q/K biases only",
                "q_proj.bias",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.self_attn.q_proj.bias"),
                        det_tensor(&[d - 1], 94, 0.1, DType::Float32),
                    );
                    p.insert(
                        format!("{lp}.self_attn.k_proj.bias"),
                        det_tensor(&[d + 1], 95, 0.1, DType::Float32),
                    );
                }),
            ),
            (
                "wrong v_proj.weight rows",
                "v_proj.weight",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.self_attn.v_proj.weight"),
                        det_tensor(&[d - 1, d], 96, 0.1, DType::Float32),
                    );
                }),
            ),
            (
                "1-row out_proj.weight",
                "out_proj.weight",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.self_attn.out_proj.weight"),
                        det_tensor(&[1, d], 97, 0.1, DType::Float32),
                    );
                }),
            ),
            (
                "1-elem out_proj.bias",
                "out_proj.bias",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.self_attn.out_proj.bias"),
                        det_tensor(&[1], 98, 0.1, DType::Float32),
                    );
                }),
            ),
        ];

        for (label, expected_substr, mutate) in attn_cases {
            let mut bad = base.clone();
            mutate(&mut bad);
            let attn_err = AudioAttention::from_params(&bad, &attn_prefix, &config)
                .err()
                .unwrap_or_else(|| panic!("AudioAttention::from_params must reject {label}"));
            assert!(
                attn_err.reason.contains(expected_substr),
                "{label}: unexpected AudioAttention error: {:?}",
                attn_err.reason
            );
            let tower_err = AudioTower::from_params(&bad, config.clone())
                .err()
                .unwrap_or_else(|| panic!("AudioTower::from_params must reject {label}"));
            assert!(
                tower_err.reason.contains(expected_substr),
                "{label}: unexpected AudioTower error: {:?}",
                tower_err.reason
            );
        }

        // 2. Encoder layer MLP and LayerNorm shape mismatches.
        let layer_cases: Vec<(&str, &str, Box<dyn Fn(&mut HashMap<String, MxArray>)>)> = vec![
            (
                "wrong fc1.weight shape",
                "fc1.weight",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.fc1.weight"),
                        det_tensor(&[f - 1, d], 101, 0.1, DType::Float32),
                    );
                }),
            ),
            (
                "wrong fc1.bias shape",
                "fc1.bias",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.fc1.bias"),
                        det_tensor(&[1], 102, 0.1, DType::Float32),
                    );
                }),
            ),
            (
                "1-row fc2.weight",
                "fc2.weight",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.fc2.weight"),
                        det_tensor(&[1, f], 103, 0.1, DType::Float32),
                    );
                }),
            ),
            (
                "1-elem fc2.bias",
                "fc2.bias",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.fc2.bias"),
                        det_tensor(&[1], 104, 0.1, DType::Float32),
                    );
                }),
            ),
            (
                "wrong self_attn_layer_norm.weight",
                "self_attn_layer_norm.weight",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.self_attn_layer_norm.weight"),
                        det_tensor(&[1], 105, 0.1, DType::Float32),
                    );
                }),
            ),
            (
                "wrong self_attn_layer_norm.bias",
                "self_attn_layer_norm.bias",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.self_attn_layer_norm.bias"),
                        det_tensor(&[1], 106, 0.1, DType::Float32),
                    );
                }),
            ),
            (
                "wrong final_layer_norm.weight",
                "final_layer_norm.weight",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.final_layer_norm.weight"),
                        det_tensor(&[1], 107, 0.1, DType::Float32),
                    );
                }),
            ),
            (
                "wrong final_layer_norm.bias",
                "final_layer_norm.bias",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.final_layer_norm.bias"),
                        det_tensor(&[1], 108, 0.1, DType::Float32),
                    );
                }),
            ),
        ];

        for (label, expected_substr, mutate) in layer_cases {
            let mut bad = base.clone();
            mutate(&mut bad);
            let layer_err = AudioEncoderLayer::from_params(&bad, 0, &config)
                .err()
                .unwrap_or_else(|| panic!("AudioEncoderLayer::from_params must reject {label}"));
            assert!(
                layer_err.reason.contains(expected_substr),
                "{label}: unexpected AudioEncoderLayer error: {:?}",
                layer_err.reason
            );
            let tower_err = AudioTower::from_params(&bad, config.clone())
                .err()
                .unwrap_or_else(|| panic!("AudioTower::from_params must reject {label}"));
            assert!(
                tower_err.reason.contains(expected_substr),
                "{label}: unexpected AudioTower error: {:?}",
                tower_err.reason
            );
        }
    }

    /// Quantize a BF16 `[N, K]` matrix (`K % 32 == 0`) into symmetric Q8_0
    /// `(weight: Uint32 [N, K/4], scales: Float16 [N, K/32])` and its exact
    /// dequantized BF16 reference `(q_u8 - 128) * scale_f16`.
    fn quantize_symmetric_q8_with_ref(dense: &MxArray) -> (MxArray, MxArray, MxArray) {
        let shape = dense.shape().unwrap();
        assert_eq!(
            shape.len(),
            2,
            "expected 2D matrix, got {:?}",
            shape.as_ref()
        );
        let n = shape[0] as usize;
        let k = shape[1] as usize;
        assert!(
            k > 0 && k.is_multiple_of(32),
            "K={k} must be a positive multiple of 32"
        );

        let vals = dense
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let blocks_per_row = k / 32;
        let total_blocks = n * blocks_per_row;
        let mut words = vec![0u32; total_blocks * 8];
        let mut scales = vec![0u16; total_blocks];
        let mut dequant_bf16 = vec![0u16; n * k];

        for row in 0..n {
            for blk in 0..blocks_per_row {
                let block_idx = row * blocks_per_row + blk;
                let base = row * k + blk * 32;
                let amax = vals[base..base + 32]
                    .iter()
                    .map(|v| v.abs())
                    .fold(0.0f32, f32::max);
                let scale_f16 = half::f16::from_f32(if amax == 0.0 { 0.0 } else { amax / 127.0 });
                scales[block_idx] = scale_f16.to_bits();
                let s = scale_f16.to_f32();
                let inv_s = if s == 0.0 { 0.0 } else { 1.0 / s };
                for i in 0..32 {
                    let q_i8 = (vals[base + i] * inv_s).round().clamp(-127.0, 127.0) as i8;
                    let q_u8 = (q_i8 as i32 + 128) as u8;
                    words[block_idx * 8 + i / 4] |= (q_u8 as u32) << ((i % 4) * 8);
                    let dq = ((q_u8 as i32) - 128) as f32 * s;
                    dequant_bf16[base + i] = half::bf16::from_f32(dq).to_bits();
                }
            }
        }

        let weight = MxArray::from_uint32(&words, &[n as i64, (k / 4) as i64]).unwrap();
        let scales_arr =
            MxArray::from_float16(&scales, &[n as i64, blocks_per_row as i64]).unwrap();
        let dequant = MxArray::from_bfloat16(&dequant_bf16, &[n as i64, k as i64]).unwrap();
        (weight, scales_arr, dequant)
    }

    #[test]
    fn symmetric_q8_audio_tower_and_text_decoder_match_dense_reference() {
        let assert_close = |tag: &str, got: &MxArray, want: &MxArray, tol: f32| {
            assert_eq!(
                got.dtype().unwrap(),
                want.dtype().unwrap(),
                "{tag}: dtype mismatch"
            );
            assert_eq!(
                got.shape().unwrap().as_ref(),
                want.shape().unwrap().as_ref(),
                "{tag}: shape mismatch"
            );
            let g = got
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let w = want
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let max_diff = g
                .iter()
                .zip(&w)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff.is_finite() && max_diff <= tol,
                "{tag}: max_diff={max_diff:e} > {tol:e}"
            );
        };

        // 1. Symmetric Q8_0 AudioTower vs exact dequantized BF16 reference.
        {
            let d_model = 64usize;
            let encoder_ffn_dim = 128usize;
            let encoder_attention_heads = 2usize;
            let encoder_layers = 1usize;
            let num_mel_bins = 16usize;
            let downsample = 16usize;
            let output_dim = 128usize;
            let n_window = 50usize;
            let chunk_len = n_window * 2; // 100 -> post_cnn_length(100) == 13
            let n_window_infer = 200usize;
            let post_freq = AudioTower::post_cnn_length(num_mel_bins);
            let conv_out_in = downsample * post_freq; // 16 * 2 = 32

            let mut q8_params = HashMap::new();
            let mut dense_params = HashMap::new();

            let mut insert_shared = |key: &str, arr: MxArray| {
                q8_params.insert(key.to_string(), arr.clone());
                dense_params.insert(key.to_string(), arr);
            };
            insert_shared(
                "audio_tower.conv2d1.weight",
                det_tensor(&[downsample as i64, 3, 3, 1], 1, 0.2, DType::BFloat16),
            );
            insert_shared(
                "audio_tower.conv2d1.bias",
                det_tensor(&[downsample as i64], 2, 0.05, DType::BFloat16),
            );
            insert_shared(
                "audio_tower.conv2d2.weight",
                det_tensor(
                    &[downsample as i64, 3, 3, downsample as i64],
                    3,
                    0.15,
                    DType::BFloat16,
                ),
            );
            insert_shared(
                "audio_tower.conv2d2.bias",
                det_tensor(&[downsample as i64], 4, 0.05, DType::BFloat16),
            );
            insert_shared(
                "audio_tower.conv2d3.weight",
                det_tensor(
                    &[downsample as i64, 3, 3, downsample as i64],
                    5,
                    0.15,
                    DType::BFloat16,
                ),
            );
            insert_shared(
                "audio_tower.conv2d3.bias",
                det_tensor(&[downsample as i64], 6, 0.05, DType::BFloat16),
            );
            insert_shared(
                "audio_tower.conv_out.weight",
                det_tensor(
                    &[d_model as i64, conv_out_in as i64],
                    7,
                    0.15,
                    DType::BFloat16,
                ),
            );

            let lp = "audio_tower.layers.0";
            for (name, shape, seed) in [
                ("self_attn.q_proj.bias", vec![d_model as i64], 10),
                ("self_attn.k_proj.bias", vec![d_model as i64], 11),
                ("self_attn.v_proj.bias", vec![d_model as i64], 12),
                ("self_attn.out_proj.bias", vec![d_model as i64], 13),
                ("self_attn_layer_norm.bias", vec![d_model as i64], 14),
                ("fc1.bias", vec![encoder_ffn_dim as i64], 15),
                ("fc2.bias", vec![d_model as i64], 16),
                ("final_layer_norm.bias", vec![d_model as i64], 17),
            ] {
                insert_shared(
                    &format!("{lp}.{name}"),
                    det_tensor(&shape, seed, 0.05, DType::BFloat16),
                );
            }
            for (name, seed) in [
                ("self_attn_layer_norm.weight", 18),
                ("final_layer_norm.weight", 19),
            ] {
                insert_shared(
                    &format!("{lp}.{name}"),
                    det_tensor(&[d_model as i64], seed, 0.15, DType::BFloat16)
                        .add_scalar(1.0)
                        .unwrap(),
                );
            }
            insert_shared(
                "audio_tower.ln_post.weight",
                det_tensor(&[d_model as i64], 20, 0.15, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            insert_shared(
                "audio_tower.ln_post.bias",
                det_tensor(&[d_model as i64], 21, 0.05, DType::BFloat16),
            );
            insert_shared(
                "multi_modal_projector.linear_1.bias",
                det_tensor(&[d_model as i64], 22, 0.05, DType::BFloat16),
            );
            insert_shared(
                "multi_modal_projector.linear_2.bias",
                det_tensor(&[output_dim as i64], 23, 0.05, DType::BFloat16),
            );

            // All 6 per-layer linears + proj1 + proj2 quantized to symmetric Q8_0 (no .biases).
            for (base, shape, seed) in [
                (
                    format!("{lp}.self_attn.q_proj"),
                    [d_model as i64, d_model as i64],
                    30,
                ),
                (
                    format!("{lp}.self_attn.k_proj"),
                    [d_model as i64, d_model as i64],
                    31,
                ),
                (
                    format!("{lp}.self_attn.v_proj"),
                    [d_model as i64, d_model as i64],
                    32,
                ),
                (
                    format!("{lp}.self_attn.out_proj"),
                    [d_model as i64, d_model as i64],
                    33,
                ),
                (
                    format!("{lp}.fc1"),
                    [encoder_ffn_dim as i64, d_model as i64],
                    34,
                ),
                (
                    format!("{lp}.fc2"),
                    [d_model as i64, encoder_ffn_dim as i64],
                    35,
                ),
                (
                    "multi_modal_projector.linear_1".to_string(),
                    [d_model as i64, d_model as i64],
                    36,
                ),
                (
                    "multi_modal_projector.linear_2".to_string(),
                    [output_dim as i64, d_model as i64],
                    37,
                ),
            ] {
                let raw = det_tensor(&shape, seed, 0.12, DType::BFloat16);
                let (w, s, dq) = quantize_symmetric_q8_with_ref(&raw);
                q8_params.insert(format!("{base}.weight"), w);
                q8_params.insert(format!("{base}.scales"), s);
                dense_params.insert(format!("{base}.weight"), dq);
            }
            assert!(
                q8_params.keys().all(|k| !k.ends_with(".biases")),
                "symmetric Q8_0 AudioTower must not contain any .biases sidecars"
            );

            let audio_config = AudioConfig {
                d_model,
                downsample_hidden_size: downsample,
                encoder_attention_heads,
                encoder_ffn_dim,
                encoder_layers,
                max_position_embeddings: 13,
                n_window,
                n_window_infer,
                num_mel_bins,
                output_dim,
                conv_chunksize: Some(64),
            };
            let q8_tower = AudioTower::from_params(&q8_params, audio_config.clone()).unwrap();
            let dense_tower = AudioTower::from_params(&dense_params, audio_config).unwrap();

            // `num_chunks=2` -> M = 2 * 13 = 26 (<= 32, hits mlx_affine_q8_few_cuda on CUDA).
            // `num_chunks=4` -> M = 4 * 13 = 52 (> 32, hits mlx_qwen4_q8_prefill_cuda on CUDA).
            for num_chunks in [2usize, 4usize] {
                let padded_frames = num_chunks * chunk_len;
                let feat_arr = det_tensor(
                    &[num_chunks as i64, num_mel_bins as i64, chunk_len as i64, 1],
                    100 + num_chunks,
                    0.4,
                    DType::BFloat16,
                );
                let q8_out = q8_tower
                    .forward(GpuAudioFeatures {
                        features: feat_arr.clone(),
                        num_mels: num_mel_bins,
                        padded_frames,
                        valid_frames: padded_frames,
                    })
                    .unwrap();
                let dense_out = dense_tower
                    .forward(GpuAudioFeatures {
                        features: feat_arr,
                        num_mels: num_mel_bins,
                        padded_frames,
                        valid_frames: padded_frames,
                    })
                    .unwrap();
                let expected_m = (num_chunks * AudioTower::post_cnn_length(chunk_len)) as i64;
                assert_eq!(
                    q8_out.shape().unwrap().as_ref(),
                    &[expected_m, output_dim as i64]
                );
                assert_close(
                    &format!("sym_q8_audio_tower_chunks_{num_chunks}_M_{expected_m}"),
                    &q8_out,
                    &dense_out,
                    0.05,
                );
            }
        }

        // 2. Symmetric Q8_0 TextDecoder (zero .biases) vs exact dequantized BF16 reference.
        {
            let hidden_size = 128usize;
            let intermediate_size = 256usize;
            let num_heads = 2usize;
            let num_kv_heads = 1usize;
            let head_dim = 64usize;
            let num_layers = 2usize;
            let vocab_size = 64usize;

            let text_config = TextConfig {
                head_dim,
                hidden_size,
                intermediate_size,
                max_position_embeddings: 1024,
                num_attention_heads: num_heads,
                num_hidden_layers: num_layers,
                num_key_value_heads: num_kv_heads,
                rms_norm_eps: 1e-6,
                rope_parameters: RopeParameters {
                    rope_theta: 1_000_000.0,
                },
                tie_word_embeddings: true,
                vocab_size,
            };
            let sym_q8 = AsrQuantization {
                bits: 8,
                group_size: 32,
                mode: "affine".into(),
                symmetric_zero_point: Some(128),
            };
            assert!(sym_q8.is_symmetric_q8());

            let mut q8_params = HashMap::new();
            let mut dense_params = HashMap::new();
            let insert_q8_pair = |q8_params: &mut HashMap<String, MxArray>,
                                  dense_params: &mut HashMap<String, MxArray>,
                                  base: &str,
                                  raw: MxArray| {
                let (w, s, dq) = quantize_symmetric_q8_with_ref(&raw);
                q8_params.insert(format!("{base}.weight"), w);
                q8_params.insert(format!("{base}.scales"), s);
                dense_params.insert(format!("{base}.weight"), dq);
            };

            insert_q8_pair(
                &mut q8_params,
                &mut dense_params,
                "language_model.embed_tokens",
                det_tensor(
                    &[vocab_size as i64, hidden_size as i64],
                    201,
                    0.08,
                    DType::BFloat16,
                ),
            );
            let final_norm = det_tensor(&[hidden_size as i64], 202, 0.1, DType::BFloat16)
                .add_scalar(1.0)
                .unwrap();
            q8_params.insert("language_model.norm.weight".into(), final_norm.clone());
            dense_params.insert("language_model.norm.weight".into(), final_norm);

            for l in 0..num_layers {
                let p = format!("language_model.layers.{l}");
                let seed = 300 + l * 30;
                for (suffix, dim, off) in [
                    ("input_layernorm.weight", hidden_size, 0),
                    ("post_attention_layernorm.weight", hidden_size, 1),
                    ("self_attn.q_norm.weight", head_dim, 2),
                    ("self_attn.k_norm.weight", head_dim, 3),
                ] {
                    let w = det_tensor(&[dim as i64], seed + off, 0.1, DType::BFloat16)
                        .add_scalar(1.0)
                        .unwrap();
                    q8_params.insert(format!("{p}.{suffix}"), w.clone());
                    dense_params.insert(format!("{p}.{suffix}"), w);
                }
                for (suffix, shape, off) in [
                    (
                        "self_attn.q_proj",
                        [(num_heads * head_dim) as i64, hidden_size as i64],
                        4,
                    ),
                    (
                        "self_attn.k_proj",
                        [(num_kv_heads * head_dim) as i64, hidden_size as i64],
                        5,
                    ),
                    (
                        "self_attn.v_proj",
                        [(num_kv_heads * head_dim) as i64, hidden_size as i64],
                        6,
                    ),
                    (
                        "self_attn.o_proj",
                        [hidden_size as i64, (num_heads * head_dim) as i64],
                        7,
                    ),
                    (
                        "mlp.gate_proj",
                        [intermediate_size as i64, hidden_size as i64],
                        8,
                    ),
                    (
                        "mlp.up_proj",
                        [intermediate_size as i64, hidden_size as i64],
                        9,
                    ),
                    (
                        "mlp.down_proj",
                        [hidden_size as i64, intermediate_size as i64],
                        10,
                    ),
                ] {
                    insert_q8_pair(
                        &mut q8_params,
                        &mut dense_params,
                        &format!("{p}.{suffix}"),
                        det_tensor(&shape, seed + off, 0.06, DType::BFloat16),
                    );
                }
            }
            assert!(
                q8_params.keys().all(|k| !k.ends_with(".biases")),
                "symmetric Q8_0 TextDecoder must not contain any .biases sidecars"
            );

            let (q8_decoder, _) =
                TextDecoder::from_params(&q8_params, text_config.clone(), Some(sym_q8)).unwrap();
            let (dense_decoder, _) =
                TextDecoder::from_params(&dense_params, text_config, None).unwrap();

            // Prefill with 40 tokens (`M = 40 > 32`, hitting `mlx_qwen4_q8_prefill_cuda` on CUDA).
            let prompt_ids: Vec<u32> = (0..40u32)
                .map(|i| (i * 7 + 3) % vocab_size as u32)
                .collect();
            let q8_embeds = q8_decoder.embed_token_ids(&prompt_ids).unwrap();
            let dense_embeds = dense_decoder.embed_token_ids(&prompt_ids).unwrap();
            assert_close("sym_q8_embed_tokens", &q8_embeds, &dense_embeds, 1e-2);

            let mut q8_caches: Vec<KVCache> = (0..num_layers).map(|_| KVCache::new()).collect();
            let mut dense_caches: Vec<KVCache> = (0..num_layers).map(|_| KVCache::new()).collect();
            let q8_prefill = q8_decoder.prefill(&q8_embeds, &mut q8_caches).unwrap();
            let dense_prefill = dense_decoder
                .prefill(&dense_embeds, &mut dense_caches)
                .unwrap();
            assert_close("sym_q8_prefill_40", &q8_prefill, &dense_prefill, 0.08);

            // 4 fused decode steps (`M = 1`, hitting `mlx_affine_q8_few_cuda` on CUDA).
            let mut q8_kv = FusedKv::take(&mut q8_caches).unwrap();
            let mut dense_kv = FusedKv::take(&mut dense_caches).unwrap();
            for (step_idx, tok) in [5u32, 17, 33, 58].into_iter().enumerate() {
                let tok_arr = MxArray::from_uint32(&[tok], &[1]).unwrap();
                let q8_logits = q8_decoder.decode_fused(&tok_arr, &mut q8_kv).unwrap();
                let dense_logits = dense_decoder.decode_fused(&tok_arr, &mut dense_kv).unwrap();
                assert_close(
                    &format!("sym_q8_decode_step_{step_idx}_tok_{tok}"),
                    &q8_logits,
                    &dense_logits,
                    0.08,
                );
            }
            q8_kv.restore(&mut q8_caches);
            dense_kv.restore(&mut dense_caches);
            assert_eq!(q8_caches[0].get_offset(), 44);
            assert_eq!(dense_caches[0].get_offset(), 44);
        }
    }

    #[test]
    fn greedy_decode_batching_handles_eos_and_max_tokens_boundaries() {
        const VOCAB: usize = 128;
        const EOS: u32 = 2;

        let one_hot_logits = |token_id: u32| -> MxArray {
            let mut logits = vec![-10.0f32; VOCAB];
            logits[token_id as usize] = 10.0;
            MxArray::from_float32(&logits, &[VOCAB as i64]).unwrap()
        };

        let run_case = |mode: GreedyDecodeMode,
                        seq: &[u32],
                        max_tokens: usize|
         -> (Vec<u32>, Option<u32>, usize) {
            let first = one_hot_logits(seq[0]);
            let mut step_calls = 0usize;
            let (tokens, eos, _) = greedy_decode_with_mode(
                &[EOS],
                || Ok(()),
                &first,
                max_tokens,
                mode,
                |prev_tok| {
                    step_calls += 1;
                    let target = seq[step_calls.min(seq.len() - 1)];
                    // Chain lazily through `prev_tok` so batched evaluation exercises a real graph dependency.
                    let zero = prev_tok.astype(DType::Float32)?.mul_scalar(0.0)?;
                    one_hot_logits(target).add(&zero)
                },
            )
            .unwrap();
            (tokens, eos, step_calls)
        };

        let mut modes = vec![
            GreedyDecodeMode::BatchedSync,
            GreedyDecodeMode::SequentialSync,
        ];
        if mlx_core::accelerator::host_has_metal() {
            modes.push(GreedyDecodeMode::MetalAsyncOverlap);
        }

        for mode in modes {
            // 1. max_tokens = 0 -> ([], None), step never called.
            let (toks, eos, calls) = run_case(mode, &[10, 11, 12], 0);
            assert_eq!((toks, eos), (vec![], None), "mode={mode:?} max_tokens=0");
            assert_eq!(calls, 0, "mode={mode:?} max_tokens=0 must not call step");

            // 2. Immediate EOS at first_logits -> ([], Some(EOS)).
            //    BatchedSync and SequentialSync check tok0 before stepping (0 calls).
            for max_tokens in [16usize, 64usize] {
                let (toks, eos, calls) = run_case(mode, &[EOS, 10, 11, 12], max_tokens);
                assert_eq!(
                    (toks, eos),
                    (vec![], Some(EOS)),
                    "mode={mode:?} immediate EOS max_tokens={max_tokens}"
                );
                if !matches!(mode, GreedyDecodeMode::MetalAsyncOverlap) {
                    assert_eq!(
                        calls, 0,
                        "mode={mode:?} immediate EOS must invoke step 0 times"
                    );
                }
            }

            // 3. EOS at index 3 (mid-batch when target_batch=4 for max_tokens=64) -> ([10, 11, 12], Some(EOS)).
            for max_tokens in [16usize, 64usize] {
                let seq = [10, 11, 12, EOS, 99, 100];
                let (toks, eos, _) = run_case(mode, &seq, max_tokens);
                assert_eq!(
                    (toks, eos),
                    (vec![10, 11, 12], Some(EOS)),
                    "mode={mode:?} mid-batch EOS max_tokens={max_tokens}"
                );
            }

            // 4. EOS at index 7 (second batch when target_batch=4 for max_tokens=64) -> ([10..=16], Some(EOS)).
            for max_tokens in [16usize, 64usize] {
                let seq = [10, 11, 12, 13, 14, 15, 16, EOS, 99, 100];
                let (toks, eos, _) = run_case(mode, &seq, max_tokens);
                assert_eq!(
                    (toks, eos),
                    (vec![10, 11, 12, 13, 14, 15, 16], Some(EOS)),
                    "mode={mode:?} second-batch EOS max_tokens={max_tokens}"
                );
            }

            // 5. max_tokens = 5 without hitting EOS -> ([10, 11, 12, 13, 14], None), step called 4 times.
            {
                let seq = [10, 11, 12, 13, 14, 15, 16, EOS, 99, 100];
                let (toks, eos, calls) = run_case(mode, &seq, 5);
                assert_eq!(
                    (toks, eos),
                    (vec![10, 11, 12, 13, 14], None),
                    "mode={mode:?} max_tokens=5"
                );
                assert_eq!(
                    calls, 4,
                    "mode={mode:?} max_tokens=5 must invoke step exactly 4 times"
                );
            }

            // 6. Cancellation error propagates cleanly.
            let first = one_hot_logits(10);
            let cancel_res = greedy_decode_with_mode(
                &[EOS],
                || Err(Error::from_reason("ASR operation cancelled")),
                &first,
                8,
                mode,
                |_| Ok(one_hot_logits(11)),
            );
            assert!(
                cancel_res.is_err(),
                "mode={mode:?} must propagate cancellation"
            );
        }
    }
}
