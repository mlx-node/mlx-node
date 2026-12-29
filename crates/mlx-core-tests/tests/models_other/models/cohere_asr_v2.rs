use std::path::Path;

use mlx_core::array::{DType, MxArray};
use mlx_core::models::cohere_asr_v2::alignment::{
    PreparedChunkCtc, WordTimestampHead, align_prepared_chunk_words, ctc_forced_align,
    is_cjk_script, nfkc_casefold, place_word_boundaries, prepare_chunk_ctc_alignment,
};
use mlx_core::models::cohere_asr_v2::audio::{
    CohereFeatureExtractor, apply_deterministic_dither, slaney_mel_filter_bank_f64,
    split_audio_chunks_energy, symmetric_hann_window_padded,
};
use mlx_core::models::cohere_asr_v2::config::{
    CohereAsrV2Config, CohereAsrV2DecoderConfig, CohereAsrV2EncoderConfig,
    CohereAsrV2ProcessorConfig, SUPPORTED_LANGUAGES, TimestampMode, TranscriptMode,
    resolve_language,
};
use mlx_core::models::cohere_asr_v2::decoder::{
    CohereDecodeMode, CohereSelfKvCache, FusedCohereDecoder,
};
use mlx_core::models::cohere_asr_v2::encoder::FusedCohereEncoder;
use mlx_core::models::cohere_asr_v2::weights::{
    LoadedCohereWeights, QuantParams, canonicalize_key, fold_depthwise_batchnorm,
    parse_quant_params, squeeze_k1_weight,
};
use mlx_core::models::cohere_asr_v2::{
    argmax_2stage_metal_for_test, bf16_add_rmsnorm_gate_up_swiglu_m1_metal_for_test,
    bf16_add_rmsnorm_linear_m1_metal_for_test, bf16_add_rmsnorm_lm_head_argmax_m1_metal_for_test,
    bf16_embed_rmsnorm_linear_m1_metal_for_test, bf16_linear_m1_metal_for_test,
    bias_silu_metal_for_test, bias_silu_nchw_flat_metal_for_test,
    dither_preemph_pad_f32_metal_for_test, dwconv1d_bias_silu_metal_for_test,
    fused_add_scaled_bias_rmsnorm_for_test, glu_dwconv1d_bias_silu_metal_for_test,
    head_rmsnorm_bhtd_metal_for_test, qk_norm_rope_kv_store_metal_for_test,
    qk_norm_rope_metal_for_test, sdpa_d160_metal_for_test, sdpa_m1_bf16_metal_for_test,
    stacked_gate_bias_for_test,
};

#[test]
fn test_language_resolution_and_modes() {
    assert_eq!(resolve_language(None).unwrap(), None);
    assert_eq!(resolve_language(Some("")).unwrap(), None);
    assert_eq!(resolve_language(Some("auto")).unwrap(), None);
    assert_eq!(resolve_language(Some("AUTO")).unwrap(), None);
    for code in SUPPORTED_LANGUAGES {
        assert_eq!(resolve_language(Some(code)).unwrap(), Some(code));
    }
    assert_eq!(resolve_language(Some("English")).unwrap(), Some("en"));
    assert_eq!(resolve_language(Some("mandarin")).unwrap(), Some("zh"));
    assert_eq!(resolve_language(Some("Japanese")).unwrap(), Some("ja"));
    assert!(resolve_language(Some("klingon")).is_err());

    assert_eq!(
        TranscriptMode::from_str_opt(None).unwrap(),
        TranscriptMode::Verbatim
    );
    assert_eq!(
        TranscriptMode::from_str_opt(Some("clean")).unwrap(),
        TranscriptMode::Clean
    );
    assert!(TranscriptMode::from_str_opt(Some("raw")).is_err());

    assert_eq!(
        TimestampMode::from_str_opt(None).unwrap(),
        TimestampMode::None
    );
    assert_eq!(
        TimestampMode::from_str_opt(Some("ctc")).unwrap(),
        TimestampMode::Ctc
    );
    assert_eq!(
        TimestampMode::from_str_opt(Some("word")).unwrap(),
        TimestampMode::Word
    );
    assert!(TimestampMode::from_str_opt(Some("segment")).is_err());
}

#[test]
fn test_energy_chunking_short_and_long() {
    let sr = 16_000;
    // <= 30s stays single chunk
    let short = vec![0.1_f32; sr * 20];
    assert_eq!(
        split_audio_chunks_energy(&short, sr, 35.0, 5.0, 1600),
        vec![(0, sr * 20)]
    );

    // 45s clip with a quiet valley at 32.0s (sample 512_000..513_600)
    let mut long = vec![0.5_f32; sr * 45];
    for s in &mut long[512_000..513_600] {
        *s = 0.001;
    }
    let chunks = split_audio_chunks_energy(&long, sr, 35.0, 5.0, 1600);
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0], (0, 512_000));
    assert_eq!(chunks[1], (512_000, sr * 45));
    // Non-overlapping & exact coverage
    assert_eq!(chunks[0].1, chunks[1].0);
}

#[test]
fn test_gpu_vs_cpu_feature_extractor_parity_and_zero_host_wait() {
    mlx_core::array::set_thread_tf32(Some(false));
    let proc_cfg = CohereAsrV2ProcessorConfig::default();
    let fe = CohereFeatureExtractor::new(proc_cfg).unwrap();

    // Verify window symmetry & Slaney filterbank dimensions
    let win = symmetric_hann_window_padded(400, 512);
    assert_eq!(win.len(), 512);
    assert_eq!(win[0], 0.0);
    assert_eq!(win[55], 0.0);
    assert!((win[56] - win[455]).abs() < 1e-6);
    assert_eq!(win[456], 0.0);
    let fb = slaney_mel_filter_bank_f64(257, 128, 0.0, 8000.0, 16_000.0);
    assert_eq!(fb.len(), 257 * 128);

    // 1.25s synthetic multi-tone waveform
    let n = 20_000;
    let audio: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            0.3 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                + 0.2 * (2.0 * std::f32::consts::PI * 1200.0 * t).cos()
        })
        .collect();

    // Assert zero GPU->CPU sync bubbles and < 1e-3 parity for both dither=0.0 and dither=1e-5!
    for dither in [0.0_f32, 1e-5_f32] {
        mlx_core::array::host_waits::start();
        let gpu_feat = fe.extract_gpu(&audio, dither).unwrap();
        let waits = mlx_core::array::host_waits::take();
        assert_eq!(
            waits.len(),
            0,
            "extract_gpu(dither={dither}) must be 100% lazy with zero host waits, got: {waits:?}"
        );
        assert_eq!(gpu_feat.mel_len, n / 160);

        let (cpu_mel, cpu_len) = fe.extract_cpu(&audio, dither).unwrap();
        assert_eq!(cpu_len, gpu_feat.mel_len);

        let gpu_mel = gpu_feat.mel_f32.to_float32().unwrap();
        assert_eq!(gpu_mel.len(), cpu_mel.len());
        let mut max_abs = 0.0_f32;
        for (&g, &c) in gpu_mel.iter().zip(cpu_mel.iter()) {
            max_abs = max_abs.max((g - c).abs());
        }
        assert!(
            max_abs < 1e-3,
            "GPU vs CPU log-mel (dither={dither}) max abs diff too large: {max_abs}"
        );
    }
}

#[test]
fn test_cohere_asr_dither_preemph_pad_f32_parity() {
    for &n in &[1_usize, 17, 1024, 20_001] {
        let pcm: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                0.35 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    - 0.15 * (2.0 * std::f32::consts::PI * 1320.0 * t).cos()
            })
            .collect();
        let pcm_mx = MxArray::from_float32(&pcm, &[n as i64]).unwrap();

        for &(pad, dither, preemph) in &[
            (256_i32, 0.0_f32, 0.97_f32),
            (256_i32, 1e-5_f32, 0.97_f32),
            (0_i32, 1e-5_f32, 0.0_f32),
            (128_i32, 1e-3_f32, 0.97_f32),
        ] {
            let Some(got_mx) =
                dither_preemph_pad_f32_metal_for_test(&pcm_mx, pad, dither, preemph).unwrap()
            else {
                return;
            };
            let got = got_mx.to_float32_vec().unwrap();

            let dithered = apply_deterministic_dither(&pcm, dither);
            let pad_u = pad as usize;
            let mut expected = vec![0.0_f32; n + 2 * pad_u];
            if preemph > 0.0 && n > 1 {
                expected[pad_u] = dithered[0];
                for i in 1..n {
                    expected[pad_u + i] = dithered[i] - preemph * dithered[i - 1];
                }
            } else {
                expected[pad_u..pad_u + n].copy_from_slice(dithered.as_ref());
            }

            assert_eq!(got.len(), expected.len());
            // Verify zero-padded borders are exact zeros.
            assert!(got[..pad_u].iter().all(|&v| v == 0.0));
            assert!(got[pad_u + n..].iter().all(|&v| v == 0.0));

            let max_diff = got
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-6,
                "dither_preemph_pad_f32(n={n}, pad={pad}, dither={dither}, preemph={preemph}) max_diff={max_diff}"
            );
        }
    }
}

#[test]
fn test_canonicalize_key_nemo_transformers_and_idempotency() {
    assert_eq!(canonicalize_key("preprocessor.featurizer.fb"), None);
    assert_eq!(
        canonicalize_key("encoder.layers.0.conv.batch_norm.num_batches_tracked"),
        None
    );
    let cases = [
        (
            "encoder.pre_encode.conv.0.weight",
            "model.encoder.subsampler.layers.0.weight",
        ),
        (
            "encoder.pre_encode.out.bias",
            "model.encoder.subsampler.linear.bias",
        ),
        (
            "encoder.layers.3.self_attn.linear_out.bias",
            "model.encoder.layers.3.self_attn.o_proj.bias",
        ),
        (
            "encoder.layers.3.conv.batch_norm.running_var",
            "model.encoder.layers.3.conv.norm.running_var",
        ),
        ("encoder.final_norm.weight", "model.encoder.out_norm.weight"),
        (
            "transf_decoder._decoder.encoder_bridge.weight",
            "model.decoder.proj.weight",
        ),
        (
            "model.multi_modal_projector.linear.weight",
            "model.decoder.proj.weight",
        ),
        (
            "transf_decoder._decoder.embedding.token_embedding.weight",
            "model.decoder.embed_tokens.weight",
        ),
        (
            "transf_decoder._decoder.layers.2.cross_attention.k_norm.weight",
            "model.decoder.layers.2.encoder_attn.k_norm.weight",
        ),
        (
            "aux_ctc.heads.8.net.1.weight",
            "word_timestamp_head.8.weight",
        ),
        (
            "aux_ctc.boundary_head.sub",
            "word_boundary_head.subframe_embeddings",
        ),
        (
            "aux_ctc.boundary_head.blocks.1.pw.weight",
            "word_boundary_head.blocks.1.pointwise_conv.weight",
        ),
        (
            "aux_ctc.boundary_head.out.bias",
            "word_boundary_head.classifier.bias",
        ),
    ];
    for (raw, expected) in cases {
        let mapped = canonicalize_key(raw).unwrap();
        assert_eq!(mapped, expected, "mapping failed for {raw}");
        // Idempotent!
        assert_eq!(canonicalize_key(&mapped).unwrap(), expected);
    }
}

#[test]
fn test_batchnorm_folding_matches_unfolded_conv_plus_bn() {
    let c = 16_i64;
    let k = 9_i64;
    let t = 24_i64;
    let x = MxArray::random_normal(&[1, t, c], 0.0, 1.0, Some(DType::Float32)).unwrap();
    let dw_w = MxArray::random_normal(&[c, k, 1], 0.0, 0.2, Some(DType::Float32)).unwrap();
    let dw_b = MxArray::random_normal(&[c], 0.0, 0.1, Some(DType::Float32)).unwrap();
    let bn_w = MxArray::random_normal(&[c], 1.0, 0.2, Some(DType::Float32)).unwrap();
    let bn_b = MxArray::random_normal(&[c], 0.0, 0.1, Some(DType::Float32)).unwrap();
    let bn_mean = MxArray::random_normal(&[c], 0.0, 0.3, Some(DType::Float32)).unwrap();
    let bn_var = MxArray::random_uniform(&[c], 0.2, 2.0, Some(DType::Float32)).unwrap();

    // Unfolded: conv1d(x, dw_w) + dw_b -> batch_norm
    let conv_unfolded = mlx_core::nn::Conv1d::from_weights(
        &dw_w,
        Some(&dw_b),
        Some(1),
        Some(4),
        Some(1),
        Some(c as u32),
    )
    .unwrap();
    let y_conv = conv_unfolded.forward(&x).unwrap();
    let y_ref = y_conv
        .sub(&bn_mean)
        .unwrap()
        .div(&bn_var.add_scalar(1e-5).unwrap().sqrt().unwrap())
        .unwrap()
        .mul(&bn_w)
        .unwrap()
        .add(&bn_b)
        .unwrap();

    // Folded
    let (fw, fb) = fold_depthwise_batchnorm(
        &dw_w,
        &dw_b,
        &bn_w,
        &bn_b,
        &bn_mean,
        &bn_var,
        DType::Float32,
    )
    .unwrap();
    let conv_folded = mlx_core::nn::Conv1d::from_weights(
        &fw,
        Some(&fb),
        Some(1),
        Some(4),
        Some(1),
        Some(c as u32),
    )
    .unwrap();
    let y_folded = conv_folded.forward(&x).unwrap();

    let ref_v = y_ref.to_float32().unwrap();
    let fold_v = y_folded.to_float32().unwrap();
    let max_diff = ref_v
        .iter()
        .zip(fold_v.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff < 1e-5, "BN folding max diff too high: {max_diff}");
}

#[test]
fn test_fused_scaled_bias_rmsnorm_and_stacked_gate_bias_parity() {
    let eps = 2.441_406_2e-10_f32;

    for dtype in [DType::Float32, DType::Float16, DType::BFloat16] {
        let tol = match dtype {
            DType::Float32 => 1e-5_f32,
            DType::Float16 => 5e-3_f32,
            DType::BFloat16 => 2e-2_f32,
            _ => unreachable!(),
        };

        // Cover vec4 (axis=1280), scalar fallback (axis=130), bias Some/None,
        // res_scale 0.5 / 1.0, and rows=4100 (> 4096!).
        let cases: &[(i64, i64, bool, f32)] = &[
            (12, 1280, true, 0.5),
            (12, 1280, false, 1.0),
            (12, 1280, false, 0.5),
            (12, 1280, true, 1.0),
            (9, 130, true, 0.5),
            (4100, 128, false, 1.0),
        ];
        for &(rows, axis, with_bias, res_scale) in cases {
            let x = MxArray::random_normal(&[1, rows, axis], 0.0, 0.5, Some(dtype)).unwrap();
            let delta = MxArray::random_normal(&[1, rows, axis], 0.0, 0.5, Some(dtype)).unwrap();
            let bias = if with_bias {
                Some(MxArray::random_normal(&[axis], 0.0, 0.1, Some(dtype)).unwrap())
            } else {
                None
            };
            let w = MxArray::random_normal(&[axis], 1.0, 0.1, Some(dtype)).unwrap();

            let (fused_h, fused_n) = fused_add_scaled_bias_rmsnorm_for_test(
                &x,
                &delta,
                bias.as_ref(),
                &w,
                eps,
                res_scale,
            )
            .unwrap();

            let ref_d = match bias.as_ref() {
                Some(b) => delta.add(b).unwrap(),
                None => delta.clone(),
            };
            let ref_s = if res_scale != 1.0 {
                ref_d
                    .mul(
                        &MxArray::from_float32(&[res_scale], &[])
                            .unwrap()
                            .astype(dtype)
                            .unwrap(),
                    )
                    .unwrap()
            } else {
                ref_d
            };
            let ref_h = x.add(&ref_s).unwrap();
            let ref_n = mlx_core::nn::rms_norm_scaled(&ref_h, &w, eps).unwrap();

            let fh_v = fused_h
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            let rh_v = ref_h.astype(DType::Float32).unwrap().to_float32().unwrap();
            let h_diff = fh_v
                .iter()
                .zip(rh_v.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let fn_v = fused_n
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            let rn_v = ref_n.astype(DType::Float32).unwrap().to_float32().unwrap();
            let n_diff = fn_v
                .iter()
                .zip(rn_v.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                h_diff <= tol,
                "h diff {h_diff} > {tol} ({dtype:?}, rows={rows}, axis={axis}, bias={with_bias}, scale={res_scale})"
            );
            assert!(
                n_diff <= tol,
                "normed diff {n_diff} > {tol} ({dtype:?}, rows={rows}, axis={axis}, bias={with_bias}, scale={res_scale})"
            );
        }

        // Test stacked SwiGLU + PyTorch GLU across vec4 (inter=256) & scalar (inter=131),
        // with and without bias.
        for &(rows, inter, with_bias) in &[
            (12_i64, 256_i64, true),
            (12, 256, false),
            (7, 131, true),
            (7, 131, false),
        ] {
            let stacked =
                MxArray::random_normal(&[1, rows, inter * 2], 0.0, 0.5, Some(dtype)).unwrap();
            let gbias = if with_bias {
                Some(MxArray::random_normal(&[inter * 2], 0.0, 0.1, Some(dtype)).unwrap())
            } else {
                None
            };
            for is_swiglu in [true, false] {
                let fused =
                    stacked_gate_bias_for_test(&stacked, gbias.as_ref(), is_swiglu).unwrap();
                let added = match gbias.as_ref() {
                    Some(b) => stacked.add(b).unwrap(),
                    None => stacked.clone(),
                };
                let a = added.slice_axis(2, 0, inter).unwrap();
                let b = added.slice_axis(2, inter, inter * 2).unwrap();
                let expected = if is_swiglu {
                    mlx_core::nn::Activations::silu(&a)
                        .unwrap()
                        .mul(&b)
                        .unwrap()
                } else {
                    // PyTorch GLU: first_half * sigmoid(second_half)
                    a.mul(&mlx_core::nn::Activations::sigmoid(&b).unwrap())
                        .unwrap()
                };
                let fv = fused.astype(DType::Float32).unwrap().to_float32().unwrap();
                let ev = expected
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                let diff = fv
                    .iter()
                    .zip(ev.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    diff <= tol,
                    "stacked_gate_bias(is_swiglu={is_swiglu}, bias={with_bias}, inter={inter}, {dtype:?}) diff {diff} > {tol}"
                );
            }
        }
    }
}

#[test]
fn test_cohere_asr_sdpa_d160_metal_parity() {
    let head_dim = 160_i64;
    let num_heads = 8_i64;
    let scale = (head_dim as f32).sqrt().recip();

    for dtype in [DType::Float32, DType::Float16, DType::BFloat16] {
        // On Apple10/NAX GPUs, MLX defaults to TF32 for FP32 GEMMs/SDPA (~1e-4 vs IEEE FP32
        // used by the non-NAX Steel kernel).
        let tol = match dtype {
            DType::Float32 => 5e-4_f32,
            DType::Float16 => 5e-3_f32,
            DType::BFloat16 => 3e-2_f32,
            _ => unreachable!(),
        };
        for &seq_len in &[64_i64, 125_i64] {
            // Build strided Q/K/V slices from stacked QKV [1, T, 3 * H * D] to mirror encoder path.
            let q_dim = num_heads * head_dim;
            let qkv =
                MxArray::random_normal(&[1, seq_len, 3 * q_dim], 0.0, 0.3, Some(dtype)).unwrap();
            let q = qkv
                .slice_axis(2, 0, q_dim)
                .unwrap()
                .reshape(&[1, seq_len, num_heads, head_dim])
                .unwrap()
                .transpose(Some(&[0, 2, 1, 3]))
                .unwrap();
            let k = qkv
                .slice_axis(2, q_dim, 2 * q_dim)
                .unwrap()
                .reshape(&[1, seq_len, num_heads, head_dim])
                .unwrap()
                .transpose(Some(&[0, 2, 1, 3]))
                .unwrap();
            let v = qkv
                .slice_axis(2, 2 * q_dim, 3 * q_dim)
                .unwrap()
                .reshape(&[1, seq_len, num_heads, head_dim])
                .unwrap()
                .transpose(Some(&[0, 2, 1, 3]))
                .unwrap();

            let ref_4d =
                mlx_core::array::scaled_dot_product_attention(&q, &k, &v, f64::from(scale), None)
                    .unwrap();
            let ref_btd = ref_4d
                .transpose(Some(&[0, 2, 1, 3]))
                .unwrap()
                .reshape(&[1, seq_len, q_dim])
                .unwrap();
            let ref_4d_v = ref_4d.astype(DType::Float32).unwrap().to_float32().unwrap();
            let ref_btd_v = ref_btd
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();

            for force_non_nax in [false, true] {
                for emit_btd in [true, false] {
                    let Some(got) =
                        sdpa_d160_metal_for_test(&q, &k, &v, scale, emit_btd, force_non_nax)
                            .unwrap()
                    else {
                        // Non-Metal platform: skip Metal-only check cleanly.
                        return;
                    };
                    let got_v = got.astype(DType::Float32).unwrap().to_float32().unwrap();
                    let expected_v = if emit_btd { &ref_btd_v } else { &ref_4d_v };
                    assert_eq!(got_v.len(), expected_v.len());
                    let max_diff = got_v
                        .iter()
                        .zip(expected_v.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(
                        max_diff <= tol,
                        "sdpa_d160({dtype:?}, T={seq_len}, non_nax={force_non_nax}, btd={emit_btd}) max_diff {max_diff} > {tol}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_cohere_asr_qk_norm_rope_parity() {
    let eps = 1e-6_f32;
    let base = 10_000.0_f32;
    let scale = 1.0_f32;

    for dtype in [DType::Float32, DType::Float16, DType::BFloat16] {
        let tol = match dtype {
            DType::Float32 => 1e-5_f32,
            DType::Float16 => 5e-3_f32,
            DType::BFloat16 => 3e-2_f32,
            _ => unreachable!(),
        };
        // Cover D=96 (nano enc), D=128 (dec GQA 8/4), D=160 (2.0 enc), plus partial RoPE.
        let configs: &[(i64, i64, i64, i64, i64, i32, i32)] = &[
            (1, 23, 8, 8, 96, 96, 0),
            (1, 17, 8, 4, 128, 128, 7),
            (2, 19, 8, 8, 160, 160, 3),
            (1, 11, 4, 4, 128, 64, 5),
        ];
        for &(b, t, hq, hk, d, rope_dims, off0) in configs {
            let q_dim = hq * d;
            let k_dim = hk * d;
            // Slice strided Q and K out of a single stacked QKV buffer.
            let qkv =
                MxArray::random_normal(&[b, t, q_dim + 2 * k_dim], 0.0, 0.5, Some(dtype)).unwrap();
            let q_in = qkv
                .slice_axis(2, 0, q_dim)
                .unwrap()
                .reshape(&[b, t, hq, d])
                .unwrap();
            let k_in = qkv
                .slice_axis(2, q_dim, q_dim + k_dim)
                .unwrap()
                .reshape(&[b, t, hk, d])
                .unwrap();
            let wq = MxArray::random_normal(&[d], 1.0, 0.1, Some(dtype)).unwrap();
            let wk = MxArray::random_normal(&[d], 1.0, 0.1, Some(dtype)).unwrap();
            let off_vals: Vec<i32> = (0..b).map(|i| off0 + i as i32 * 4).collect();
            let offsets = MxArray::from_int32(&off_vals, &[b]).unwrap();

            let Some((got_q, got_k)) = qk_norm_rope_metal_for_test(
                &q_in, &k_in, &wq, &wk, &offsets, eps, base, scale, rope_dims,
            )
            .unwrap() else {
                return;
            };

            // Reference unfused: rms_norm -> transpose -> fast::rope
            let ref_q_n = mlx_core::nn::rms_norm_scaled(&q_in, &wq, eps)
                .unwrap()
                .transpose(Some(&[0, 2, 1, 3]))
                .unwrap();
            let ref_k_n = mlx_core::nn::rms_norm_scaled(&k_in, &wk, eps)
                .unwrap()
                .transpose(Some(&[0, 2, 1, 3]))
                .unwrap();
            let rope = mlx_core::nn::RoPE::new(
                rope_dims,
                Some(false),
                Some(f64::from(base)),
                Some(f64::from(scale)),
            );
            let ref_q = rope.forward_with_offsets(&ref_q_n, &offsets).unwrap();
            let ref_k = rope.forward_with_offsets(&ref_k_n, &offsets).unwrap();

            for (label, got, exp) in [("Q", &got_q, &ref_q), ("K", &got_k, &ref_k)] {
                let gv = got.astype(DType::Float32).unwrap().to_float32().unwrap();
                let ev = exp.astype(DType::Float32).unwrap().to_float32().unwrap();
                let diff = gv
                    .iter()
                    .zip(ev.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    diff <= tol,
                    "cohere_asr_qk_norm_rope {label}({dtype:?}, B={b}, T={t}, HQ={hq}, HK={hk}, D={d}, rot={rope_dims}) diff {diff} > {tol}"
                );
            }

            // Also cross-check against JIT `mlx_qk_norm_rope` for exact parity.
            let mut jit_q: *mut mlx_sys::mlx_array = std::ptr::null_mut();
            let mut jit_k: *mut mlx_sys::mlx_array = std::ptr::null_mut();
            let jit_ok = unsafe {
                mlx_sys::mlx_qk_norm_rope(
                    q_in.as_raw_ptr(),
                    k_in.as_raw_ptr(),
                    wq.as_raw_ptr(),
                    wk.as_raw_ptr(),
                    offsets.as_raw_ptr(),
                    eps,
                    base,
                    scale,
                    rope_dims,
                    &mut jit_q,
                    &mut jit_k,
                )
            };
            if jit_ok && !jit_q.is_null() && !jit_k.is_null() {
                let jq = MxArray::from_handle(jit_q, "jit_q").unwrap();
                let jk = MxArray::from_handle(jit_k, "jit_k").unwrap();
                for (label, got, jit) in [("Q", &got_q, &jq), ("K", &got_k, &jk)] {
                    let gv = got.astype(DType::Float32).unwrap().to_float32().unwrap();
                    let jv = jit.astype(DType::Float32).unwrap().to_float32().unwrap();
                    let diff = gv
                        .iter()
                        .zip(jv.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(
                        diff <= tol,
                        "cohere_asr_qk_norm_rope vs JIT {label}({dtype:?}, D={d}, rot={rope_dims}) diff {diff} > {tol}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_cohere_asr_glu_dwconv1d_bias_silu_and_subsampler_parity() {
    for dtype in [DType::Float32, DType::Float16, DType::BFloat16] {
        let tol = match dtype {
            DType::Float32 => 1e-4_f32,
            DType::Float16 => 1e-2_f32,
            DType::BFloat16 => 4e-2_f32,
            _ => unreachable!(),
        };
        let c = 128_i64;
        let dw_w = MxArray::random_normal(&[c, 9, 1], 0.0, 0.15, Some(dtype)).unwrap();
        let dw_w_kc = dw_w
            .reshape(&[c, 9])
            .unwrap()
            .transpose(Some(&[1, 0]))
            .unwrap();
        let dw_b = MxArray::random_normal(&[c], 0.0, 0.1, Some(dtype)).unwrap();
        let conv_ref = mlx_core::nn::Conv1d::from_weights(
            &dw_w,
            Some(&dw_b),
            Some(1),
            Some(4),
            Some(1),
            Some(c as u32),
        )
        .unwrap();

        // Cover both short T=5 (< K=9!) and normal T=125, with and without pw1_bias.
        for &t in &[5_i64, 125_i64] {
            let pw1_out = MxArray::random_normal(&[1, t, 2 * c], 0.0, 0.5, Some(dtype)).unwrap();
            for with_pw1_bias in [true, false] {
                let pw1_bias = if with_pw1_bias {
                    Some(MxArray::random_normal(&[2 * c], 0.0, 0.1, Some(dtype)).unwrap())
                } else {
                    None
                };

                let Some(fused) = glu_dwconv1d_bias_silu_metal_for_test(
                    &pw1_out,
                    pw1_bias.as_ref(),
                    &dw_w_kc,
                    &dw_b,
                )
                .unwrap() else {
                    return;
                };

                // Unfused reference: GLU -> Conv1d(K=9, pad=4, groups=C) + dw_bias -> SiLU
                let added = match pw1_bias.as_ref() {
                    Some(b) => pw1_out.add(b).unwrap(),
                    None => pw1_out.clone(),
                };
                let a = added.slice_axis(2, 0, c).unwrap();
                let b = added.slice_axis(2, c, 2 * c).unwrap();
                let glu = a
                    .mul(&mlx_core::nn::Activations::sigmoid(&b).unwrap())
                    .unwrap();
                let conv_y = conv_ref.forward(&glu).unwrap();
                let expected = mlx_core::nn::Activations::silu(&conv_y).unwrap();

                let fv = fused.astype(DType::Float32).unwrap().to_float32().unwrap();
                let ev = expected
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                let diff = fv
                    .iter()
                    .zip(ev.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    diff <= tol,
                    "glu_dwconv1d_bias_silu({dtype:?}, T={t}, pw1_bias={with_pw1_bias}) diff {diff} > {tol}"
                );

                // Also test standalone dwconv1d_bias_silu on the GLU output.
                let standalone = dwconv1d_bias_silu_metal_for_test(&glu, &dw_w_kc, &dw_b)
                    .unwrap()
                    .unwrap();
                let sv = standalone
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                let sdiff = sv
                    .iter()
                    .zip(ev.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    sdiff <= tol,
                    "dwconv1d_bias_silu({dtype:?}, T={t}) diff {sdiff} > {tol}"
                );
            }
        }

        // Test subsampler fused bias+SiLU and conv6 bias+SiLU+NCHW-flatten.
        let sub_x = MxArray::random_normal(&[1, 19, 16, 256], 0.0, 0.5, Some(dtype)).unwrap();
        let sub_b = MxArray::random_normal(&[256], 0.0, 0.1, Some(dtype)).unwrap();
        let ref_act = mlx_core::nn::Activations::silu(&sub_x.add(&sub_b).unwrap()).unwrap();

        let got_bs = bias_silu_metal_for_test(&sub_x, &sub_b).unwrap().unwrap();
        let bs_diff = got_bs
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .iter()
            .zip(
                ref_act
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap()
                    .iter(),
            )
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            bs_diff <= tol,
            "bias_silu({dtype:?}) diff {bs_diff} > {tol}"
        );

        let ref_flat = ref_act
            .transpose(Some(&[0, 1, 3, 2]))
            .unwrap()
            .reshape(&[1, 19, 256 * 16])
            .unwrap();
        let got_flat = bias_silu_nchw_flat_metal_for_test(&sub_x, &sub_b)
            .unwrap()
            .unwrap();
        let flat_diff = got_flat
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .iter()
            .zip(
                ref_flat
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap()
                    .iter(),
            )
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            flat_diff <= tol,
            "bias_silu_nchw_flat({dtype:?}) diff {flat_diff} > {tol}"
        );
    }
}

#[test]
fn test_ctc_forced_align_and_boundary_dp() {
    // 6 encoder frames, vocab=5, blank=4, labels=[1, 2, 2] (needs repeat blank -> 4 frames min, fits split=1!)
    let t_enc = 6;
    let vocab = 5;
    let blank = 4_u32;
    let mut lp = vec![-10.0_f32; t_enc * vocab];
    // Peak schedule: t0=blank, t1=1, t2=2, t3=blank, t4=2, t5=blank
    let peaks = [4usize, 1, 2, 4, 2, 4];
    for (t, &tok) in peaks.iter().enumerate() {
        lp[t * vocab + tok] = -0.01;
    }
    let spans = ctc_forced_align(&lp, t_enc, vocab, &[1, 2, 2], blank, 8).unwrap();
    assert_eq!(spans, vec![(8, 16), (16, 24), (32, 40)]);

    // split=2 fallback when num_frames < labels.len() + repeats
    let lp_short = vec![-1.0_f32; 3 * vocab];
    let spans_short = ctc_forced_align(&lp_short, 3, vocab, &[1, 2, 2], blank, 8).unwrap();
    assert_eq!(spans_short.len(), 3);

    // Boundary DP: 2 words in 40 mel frames, min_duration=6, prefer exact high-score boundaries
    let mel_len = 40;
    let mut bnd = vec![-5.0_f32; mel_len * 2];
    bnd[5 * 2] = -0.01; // word 0 start at 5
    bnd[14 * 2 + 1] = -0.01; // word 0 end at 14 (dur 9 >= 6)
    bnd[18 * 2] = -0.01; // word 1 start at 18
    bnd[30 * 2 + 1] = -0.01; // word 1 end at 30 (dur 12 >= 6)
    let placed = place_word_boundaries(&bnd, mel_len, &[(6, 15), (17, 29)], 48, 0.05, 6).unwrap();
    assert_eq!(placed, vec![(5, 14), (18, 30)]);

    // CJK script & NFKC casefold checks
    assert!(is_cjk_script("很多人认为它们并非恐龙。"));
    assert!(!is_cjk_script("Hello world 123"));
    assert_eq!(nfkc_casefold("Straße"), "strasse");
    assert_eq!(nfkc_casefold("ＡＢＣ"), "abc");

    // Squeeze k=1 helper
    let w3 = MxArray::zeros(&[8, 1, 4], Some(DType::Float32)).unwrap();
    let w2 = squeeze_k1_weight(&w3, "test").unwrap();
    assert_eq!(w2.shape().unwrap().as_ref(), &[8, 4]);

    // WordTimestampHead::forward_selected must match forward().take(unique_ids, 1) bit-for-bit,
    // and compact CTC Viterbi must produce identical spans to full-vocab CTC Viterbi.
    let d_enc = 16_i64;
    let full_vocab = 64_i64;
    let t_enc = 12_i64;
    let w_ctc =
        MxArray::random_normal(&[full_vocab, 1, d_enc], 0.0, 0.2, Some(DType::Float32)).unwrap();
    let b_ctc = MxArray::random_normal(&[full_vocab], 0.0, 0.1, Some(DType::Float32)).unwrap();
    let head = WordTimestampHead::from_weights(&w_ctc, &b_ctc).unwrap();
    let tap = MxArray::random_normal(&[1, t_enc, d_enc], 0.0, 0.5, Some(DType::Float32)).unwrap();

    let full_lp = head.forward(&tap).unwrap();
    let unique_ids = [63_i32, 3, 7, 19, 42];
    let unique_ids_mx = MxArray::from_int32(&unique_ids, &[unique_ids.len() as i64]).unwrap();
    let selected_lp = head.forward_selected(&tap, &unique_ids_mx).unwrap();
    let expected_selected = full_lp.take(&unique_ids_mx, 1).unwrap();

    let sel_vec = selected_lp.to_float32_vec().unwrap();
    let exp_vec = expected_selected.to_float32_vec().unwrap();
    assert_eq!(sel_vec.len(), exp_vec.len());
    let max_sel_diff = sel_vec
        .iter()
        .zip(exp_vec.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_sel_diff < 1e-6,
        "WordTimestampHead::forward_selected max_diff={max_sel_diff}"
    );

    let full_vec = full_lp.to_float32_vec().unwrap();
    let orig_labels = [19_u32, 3, 3, 42, 7];
    let compact_labels = [3_u32, 1, 1, 4, 2]; // indices into [63(blank), 3, 7, 19, 42]
    let spans_full = ctc_forced_align(
        &full_vec,
        t_enc as usize,
        full_vocab as usize,
        &orig_labels,
        63,
        8,
    )
    .unwrap();
    let spans_compact = ctc_forced_align(
        &sel_vec,
        t_enc as usize,
        unique_ids.len(),
        &compact_labels,
        0,
        8,
    )
    .unwrap();
    assert_eq!(spans_full, spans_compact);

    // Also verify prepare_chunk_ctc_alignment + align_prepared_chunk_words when local model tokenizer exists.
    let tok_path = Path::new("../../.cache/models/cohere-transcribe-2.0-nano/tokenizer.json");
    let align_tok_path = Path::new(
        "../../.cache/models/cohere-transcribe-2.0-nano/alignment_tokenizer/tokenizer.json",
    );
    if tok_path.is_file() && align_tok_path.is_file() {
        let tok = mlx_tokenizer::Tokenizer::from_file(tok_path).unwrap();
        let align_tok = mlx_tokenizer::Tokenizer::from_file(align_tok_path).unwrap();
        assert_eq!(
            prepare_chunk_ctc_alignment(&tok, &align_tok, "", Some("en"), 10, 14_965).unwrap(),
            PreparedChunkCtc::Empty
        );
        // Too few frames -> Pre-flight Error without needing GPU eval.
        assert!(matches!(
            prepare_chunk_ctc_alignment(
                &tok,
                &align_tok,
                "one two three four five six seven",
                Some("en"),
                1,
                14_965
            )
            .unwrap(),
            PreparedChunkCtc::Error(_)
        ));
        let PreparedChunkCtc::Ready(prepared) =
            prepare_chunk_ctc_alignment(&tok, &align_tok, "hello world", Some("en"), 20, 14_965)
                .unwrap()
        else {
            panic!("expected PreparedChunkCtc::Ready");
        };
        let compact_lp = vec![-1.0_f32; 20 * prepared.unique_ids.len()];
        let out = align_prepared_chunk_words(
            &prepared,
            &compact_lp,
            20,
            None,
            160,
            8,
            0.01,
            0.0,
            48,
            0.05,
            6,
        )
        .unwrap();
        assert_eq!(out.words.len(), 2);
        assert!(out.alignment_error.is_none());
    }
}

#[test]
fn test_quantization_validation_guards() {
    // Converter gate rejects sym8 and mixed recipes for cohere_asr_v2
    assert!(
        mlx_core::convert::test_hooks::validate_qwen3_packed_quantization(
            Some("cohere_asr_v2"),
            true,
            "affine",
            None,
        )
        .is_ok()
    );
    assert!(
        mlx_core::convert::test_hooks::validate_qwen3_packed_quantization(
            Some("cohere_asr_v2"),
            true,
            "sym8",
            None,
        )
        .is_err()
    );
    assert!(
        mlx_core::convert::test_hooks::validate_qwen3_packed_quantization(
            Some("cohere_asr_v2"),
            true,
            "affine",
            Some("mixed_4_6"),
        )
        .is_err()
    );

    // Runtime loader accepts uniform affine + boolean false dense-skip entries
    let ok_cfg: CohereAsrV2Config = serde_json::from_str(
        r#"{
            "model_type": "cohere_asr_v2",
            "quantization": {
                "group_size": 64,
                "bits": 8,
                "mode": "affine",
                "word_timestamp_head.8": false
            }
        }"#,
    )
    .unwrap();
    let qp = parse_quant_params(&ok_cfg).unwrap();
    assert_eq!(qp.bits, 8);
    assert_eq!(qp.group_size, 64);
    assert_eq!(qp.mode, "affine");

    // Runtime loader rejects sym8
    let sym8_cfg: CohereAsrV2Config = serde_json::from_str(
        r#"{
            "model_type": "cohere_asr_v2",
            "quantization": { "group_size": 32, "bits": 8, "mode": "sym8" }
        }"#,
    )
    .unwrap();
    assert!(parse_quant_params(&sym8_cfg).is_err());

    // Runtime loader rejects mixed-bit per-layer overrides
    let mixed_cfg: CohereAsrV2Config = serde_json::from_str(
        r#"{
            "model_type": "cohere_asr_v2",
            "quantization": {
                "group_size": 64,
                "bits": 4,
                "mode": "affine",
                "model.decoder.layers.0.self_attn.q_proj": { "bits": 6, "group_size": 64 }
            }
        }"#,
    )
    .unwrap();
    assert!(parse_quant_params(&mixed_cfg).is_err());

    // Shared validator rejects unsupported affine bit widths (e.g. bits=5) and config-inferred recipe works when modelType is omitted
    assert!(
        mlx_core::models::cohere_asr_v2::weights::validate_cohere_quant_params("affine", 5, 64)
            .is_err()
    );
    assert!(
        mlx_core::models::cohere_asr_v2::weights::validate_cohere_quant_params("affine", 8, 64)
            .is_ok()
    );
    let inferred = mlx_core::convert::test_hooks::effective_recipe_model_type(
        None,
        &serde_json::json!({ "model_type": "cohere_asr_v2" }),
    );
    assert_eq!(inferred.as_deref(), Some("cohere_asr_v2"));
}

#[test]
fn test_config_parses_real_downloaded_configs_if_present() {
    for rel in [
        "../../.cache/models/cohere-transcribe-2.0-nano/config.json",
        "../../.cache/models/cohere-transcribe-2.0/config.json",
    ] {
        let p = Path::new(rel);
        if p.is_file() {
            let cfg = CohereAsrV2Config::from_file(p).unwrap();
            assert_eq!(cfg.model_type, "cohere_asr_v2");
            assert!(cfg.alignment_head_config.is_some());
        }
    }
}

#[test]
fn test_multi_chunk_token_budget_and_safe_alignment_tokenizer_sync() {
    use mlx_core::convert::test_hooks::sync_cohere_alignment_tokenizer;
    use mlx_core::models::cohere_asr_v2::model::next_chunk_token_budget;

    // Explicit request-wide token budget vs default per-chunk limit
    assert_eq!(next_chunk_token_budget(None, 1024, 512), Some(512));
    assert_eq!(next_chunk_token_budget(None, 1024, 2048), Some(1024));
    assert_eq!(next_chunk_token_budget(Some(1), 1024, 512), Some(1));
    assert_eq!(next_chunk_token_budget(Some(1024), 1024, 512), Some(512));
    assert_eq!(next_chunk_token_budget(Some(0), 1024, 512), None);
    assert_eq!(next_chunk_token_budget(Some(10), 1024, 0), None);

    // Safe staged sync of alignment_tokenizer/
    let root = std::env::temp_dir().join(format!("cohere_align_sync_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let src = root.join("src");
    let dst = root.join("dst");
    std::fs::create_dir_all(src.join("alignment_tokenizer")).unwrap();
    std::fs::create_dir_all(dst.join("alignment_tokenizer")).unwrap();

    // Populate source with tokenizer.json + tokenizer_config.json (no special_tokens_map.json)
    std::fs::write(
        src.join("alignment_tokenizer/tokenizer.json"),
        r#"{"model":{"type":"BPE"}}"#,
    )
    .unwrap();
    std::fs::write(
        src.join("alignment_tokenizer/tokenizer_config.json"),
        r#"{"version":2}"#,
    )
    .unwrap();

    // Populate reused dst with stale owned files + unrelated user file
    std::fs::write(dst.join("alignment_tokenizer/tokenizer.json"), "OLD").unwrap();
    std::fs::write(
        dst.join("alignment_tokenizer/special_tokens_map.json"),
        "STALE",
    )
    .unwrap();
    std::fs::write(dst.join("alignment_tokenizer/user_notes.txt"), "KEEP_ME").unwrap();

    sync_cohere_alignment_tokenizer(&src, &dst, false).unwrap();

    assert_eq!(
        std::fs::read_to_string(dst.join("alignment_tokenizer/tokenizer.json")).unwrap(),
        r#"{"model":{"type":"BPE"}}"#
    );
    assert_eq!(
        std::fs::read_to_string(dst.join("alignment_tokenizer/tokenizer_config.json")).unwrap(),
        r#"{"version":2}"#
    );
    assert!(
        !dst.join("alignment_tokenizer/special_tokens_map.json")
            .exists()
    );
    assert_eq!(
        std::fs::read_to_string(dst.join("alignment_tokenizer/user_notes.txt")).unwrap(),
        "KEEP_ME"
    );

    // In-place sync must be a safe no-op
    sync_cohere_alignment_tokenizer(&dst, &dst, false).unwrap();
    assert!(dst.join("alignment_tokenizer/tokenizer.json").is_file());

    // Source without alignment_tokenizer/ removes only stale owned files, keeps user_notes.txt
    let empty_src = root.join("empty_src");
    std::fs::create_dir_all(&empty_src).unwrap();
    sync_cohere_alignment_tokenizer(&empty_src, &dst, false).unwrap();
    assert!(!dst.join("alignment_tokenizer/tokenizer.json").exists());
    assert!(
        !dst.join("alignment_tokenizer/tokenizer_config.json")
            .exists()
    );
    assert!(dst.join("alignment_tokenizer/user_notes.txt").is_file());

    // Once user file is gone, empty alignment_tokenizer/ dir is cleaned up
    std::fs::remove_file(dst.join("alignment_tokenizer/user_notes.txt")).unwrap();
    sync_cohere_alignment_tokenizer(&empty_src, &dst, false).unwrap();
    assert!(!dst.join("alignment_tokenizer").exists());

    // Linked/junction destination alignment_tokenizer/ must be refused without touching target
    let shared_target = root.join("shared_tok_target");
    std::fs::create_dir_all(&shared_target).unwrap();
    std::fs::write(shared_target.join("tokenizer.json"), "SHARED_KEEP").unwrap();
    let linked_dst_dir = dst.join("alignment_tokenizer");
    let link_created = {
        #[cfg(windows)]
        {
            std::process::Command::new("cmd")
                .args([
                    "/C",
                    "mklink",
                    "/J",
                    linked_dst_dir.to_str().unwrap(),
                    shared_target.to_str().unwrap(),
                ])
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&shared_target, &linked_dst_dir).is_ok()
        }
    };
    if link_created {
        let res = sync_cohere_alignment_tokenizer(&empty_src, &dst, false);
        assert!(
            res.is_err(),
            "sync_cohere_alignment_tokenizer must refuse linked/junction destination"
        );
        assert_eq!(
            std::fs::read_to_string(shared_target.join("tokenizer.json")).unwrap(),
            "SHARED_KEEP"
        );
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn test_cohere_asr_qk_norm_rope_kv_store_parity() {
    let eps = 1e-6_f32;
    let base = 10_000.0_f32;
    let scale = 1.0_f32;

    for dtype in [DType::Float32, DType::Float16, DType::BFloat16] {
        let tol = match dtype {
            DType::Float32 => 1e-5_f32,
            DType::Float16 => 5e-3_f32,
            DType::BFloat16 => 3e-2_f32,
            _ => unreachable!(),
        };

        for &b in &[1_i64, 2_i64] {
            let hq = 8_i64;
            let hkv = 4_i64;
            let d = 128_i64;
            let cap = 16_i64;
            let q_dim = hq * d;
            let kv_dim = hkv * d;

            let wq = MxArray::random_normal(&[d], 1.0, 0.1, Some(dtype)).unwrap();
            let wk = MxArray::random_normal(&[d], 1.0, 0.1, Some(dtype)).unwrap();
            let mut kc = MxArray::zeros(&[b, hkv, cap, d], Some(dtype)).unwrap();
            let mut vc = MxArray::zeros(&[b, hkv, cap, d], Some(dtype)).unwrap();
            kc.eval();
            vc.eval();

            let mut expected_k_chunks: Vec<Vec<f32>> = Vec::new();
            let mut expected_v_chunks: Vec<Vec<f32>> = Vec::new();

            // Step 1: Prefill T=6 at cache_offset=0, then Step 2: Decode T=1 at cache_offset=6 in-place.
            for &(t, cache_off) in &[(6_i64, 0_i32), (1_i64, 6_i32)] {
                let qkv =
                    MxArray::random_normal(&[b, t, q_dim + 2 * kv_dim], 0.0, 0.5, Some(dtype))
                        .unwrap();
                let q_in = qkv
                    .slice_axis(2, 0, q_dim)
                    .unwrap()
                    .reshape(&[b, t, hq, d])
                    .unwrap();
                let k_in = qkv
                    .slice_axis(2, q_dim, q_dim + kv_dim)
                    .unwrap()
                    .reshape(&[b, t, hkv, d])
                    .unwrap();
                let v_in = qkv
                    .slice_axis(2, q_dim + kv_dim, q_dim + 2 * kv_dim)
                    .unwrap()
                    .reshape(&[b, t, hkv, d])
                    .unwrap();
                let off_vals: Vec<i32> = (0..b).map(|bi| cache_off + bi as i32 * 2).collect();
                let offsets = MxArray::from_int32(&off_vals, &[b]).unwrap();

                let Some((got_q, next_kc, next_vc)) = qk_norm_rope_kv_store_metal_for_test(
                    &q_in, &k_in, &v_in, &wq, &wk, &kc, &vc, &offsets, cache_off, eps, base, scale,
                    d as i32,
                )
                .unwrap() else {
                    return;
                };

                // Reference: rms_norm -> transpose -> rope, plus V transpose.
                let ref_q_n = mlx_core::nn::rms_norm_scaled(&q_in, &wq, eps)
                    .unwrap()
                    .transpose(Some(&[0, 2, 1, 3]))
                    .unwrap();
                let ref_k_n = mlx_core::nn::rms_norm_scaled(&k_in, &wk, eps)
                    .unwrap()
                    .transpose(Some(&[0, 2, 1, 3]))
                    .unwrap();
                let rope = mlx_core::nn::RoPE::new(
                    d as i32,
                    Some(false),
                    Some(f64::from(base)),
                    Some(f64::from(scale)),
                );
                let ref_q = rope.forward_with_offsets(&ref_q_n, &offsets).unwrap();
                let ref_k = rope.forward_with_offsets(&ref_k_n, &offsets).unwrap();
                let ref_v = v_in.transpose(Some(&[0, 2, 1, 3])).unwrap();

                let q_diff = got_q
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap()
                    .iter()
                    .zip(
                        ref_q
                            .astype(DType::Float32)
                            .unwrap()
                            .to_float32()
                            .unwrap()
                            .iter(),
                    )
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    q_diff <= tol,
                    "qk_norm_rope_kv_store Q({dtype:?}, B={b}, T={t}, off={cache_off}) diff {q_diff} > {tol}"
                );

                let ref_kv_f = ref_k.astype(DType::Float32).unwrap().to_float32().unwrap();
                let ref_vv_f = ref_v.astype(DType::Float32).unwrap().to_float32().unwrap();
                expected_k_chunks.push(ref_kv_f.to_vec());
                expected_v_chunks.push(ref_vv_f.to_vec());

                kc = next_kc;
                vc = next_vc;

                // Verify the newly written slice AND previously written prefix + untouched tail.
                let k_written = kc
                    .slice_axis(2, i64::from(cache_off), i64::from(cache_off) + t)
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                let v_written = vc
                    .slice_axis(2, i64::from(cache_off), i64::from(cache_off) + t)
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                let k_diff = k_written
                    .iter()
                    .zip(expected_k_chunks.last().unwrap().iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                let v_diff = v_written
                    .iter()
                    .zip(expected_v_chunks.last().unwrap().iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    k_diff <= tol,
                    "qk_norm_rope_kv_store K({dtype:?}, B={b}, T={t}, off={cache_off}) diff {k_diff} > {tol}"
                );
                assert!(
                    v_diff <= 1e-6,
                    "qk_norm_rope_kv_store V({dtype:?}, B={b}, T={t}, off={cache_off}) diff {v_diff} > 1e-6"
                );
            }

            // Confirm Step 1 prefix [0..6) was preserved untouched after Step 2 in-place write at slot 6.
            let k_prefix = kc
                .slice_axis(2, 0, 6)
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            let prefix_diff = k_prefix
                .iter()
                .zip(expected_k_chunks[0].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                prefix_diff <= tol,
                "qk_norm_rope_kv_store prefix corrupted({dtype:?}, B={b}) diff {prefix_diff}"
            );
            let k_tail = kc
                .slice_axis(2, 7, cap)
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            assert!(
                k_tail.iter().all(|&x| x == 0.0),
                "qk_norm_rope_kv_store touched unread tail ({dtype:?}, B={b})"
            );
        }
    }
}

#[test]
fn test_cohere_asr_head_rmsnorm_bhtd_parity() {
    let eps = 1e-6_f32;
    for dtype in [DType::Float32, DType::Float16, DType::BFloat16] {
        let tol = match dtype {
            DType::Float32 => 1e-5_f32,
            DType::Float16 => 5e-3_f32,
            DType::BFloat16 => 2e-2_f32,
            _ => unreachable!(),
        };
        // Cover D=128 (D4<=32), D=160 (D4<=64), and D=320 (general loop D4>64), T=1 & T=6.
        for &(b, t, h, d) in &[
            (1_i64, 1_i64, 8_i64, 128_i64),
            (1, 6, 8, 128),
            (2, 5, 4, 160),
            (1, 3, 2, 320),
        ] {
            let x = MxArray::random_normal(&[b, t, h * d], 0.0, 0.5, Some(dtype)).unwrap();
            let w = MxArray::random_normal(&[d], 1.0, 0.1, Some(dtype)).unwrap();

            let Some(got) =
                head_rmsnorm_bhtd_metal_for_test(&x, &w, h as i32, d as i32, eps).unwrap()
            else {
                return;
            };
            let expected =
                mlx_core::nn::rms_norm_scaled(&x.reshape(&[b, t, h, d]).unwrap(), &w, eps)
                    .unwrap()
                    .transpose(Some(&[0, 2, 1, 3]))
                    .unwrap();

            assert_eq!(got.shape().unwrap().as_ref(), &[b, h, t, d]);
            let gv = got.astype(DType::Float32).unwrap().to_float32().unwrap();
            let ev = expected
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            let diff = gv
                .iter()
                .zip(ev.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                diff <= tol,
                "head_rmsnorm_bhtd({dtype:?}, B={b}, T={t}, H={h}, D={d}) diff {diff} > {tol}"
            );
        }
    }
}

#[test]
fn test_cohere_asr_bf16_decoder_sram_kernels_parity() {
    let eps = 1e-6_f32;
    let bf16 = DType::BFloat16;
    let lin_tol = 4e-2_f32;

    // 1. bf16_linear_m1 (K=1024 exact 1 unroll, K=3072 3 unrolls, K=536 + tail N=13).
    for &(k, n, three_d) in &[
        (1024_i64, 1024_i64, true),
        (3072, 1024, true),
        (536, 13, false),
    ] {
        let shape: Vec<i64> = if three_d { vec![1, 1, k] } else { vec![1, k] };
        let x = MxArray::random_normal(&shape, 0.0, 0.25, Some(bf16)).unwrap();
        let w = MxArray::random_normal(&[n, k], 0.0, 0.05, Some(bf16)).unwrap();
        let Some(got) = bf16_linear_m1_metal_for_test(&x, &w).unwrap() else {
            return;
        };
        let expected = x.matmul(&w.transpose(Some(&[1, 0])).unwrap()).unwrap();
        let gv = got.astype(DType::Float32).unwrap().to_float32().unwrap();
        let ev = expected
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let diff = gv
            .iter()
            .zip(ev.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            diff <= lin_tol,
            "bf16_linear_m1(K={k}, N={n}) diff {diff} > {lin_tol}"
        );
    }

    // 2. bf16_add_rmsnorm_linear_m1 (K=1024 single-pass + K=2048 2-pass + tail N=259).
    for &(k, n) in &[(1024_i64, 2048_i64), (2048, 259)] {
        let h_in = MxArray::random_normal(&[1, 1, k], 0.0, 0.5, Some(bf16)).unwrap();
        let delta = MxArray::random_normal(&[1, 1, k], 0.0, 0.5, Some(bf16)).unwrap();
        let norm_w = MxArray::random_normal(&[k], 1.0, 0.1, Some(bf16)).unwrap();
        let w_nk = MxArray::random_normal(&[n, k], 0.0, 0.05, Some(bf16)).unwrap();

        let (got_h, got_y) =
            bf16_add_rmsnorm_linear_m1_metal_for_test(&h_in, &delta, &norm_w, &w_nk, eps)
                .unwrap()
                .unwrap();

        let ref_h = h_in.add(&delta).unwrap();
        let ref_n = mlx_core::nn::rms_norm_scaled(&ref_h, &norm_w, eps).unwrap();
        let ref_y = ref_n
            .matmul(&w_nk.transpose(Some(&[1, 0])).unwrap())
            .unwrap();

        let h_diff = got_h
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .iter()
            .zip(
                ref_h
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap()
                    .iter(),
            )
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let y_diff = got_y
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .iter()
            .zip(
                ref_y
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap()
                    .iter(),
            )
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            h_diff <= 1e-6,
            "bf16_add_rmsnorm_linear_m1 h(K={k}, N={n}) diff {h_diff}"
        );
        assert!(
            y_diff <= lin_tol,
            "bf16_add_rmsnorm_linear_m1 y(K={k}, N={n}) diff {y_diff} > {lin_tol}"
        );
    }

    // 3. bf16_embed_rmsnorm_linear_m1 (uint32 + int32 positive & negative index, K=1024 & K=1536).
    for &(k, n, v_size) in &[(1024_i64, 2048_i64, 512_i64), (1536, 131, 64)] {
        let emb_w = MxArray::random_normal(&[v_size, k], 0.0, 0.5, Some(bf16)).unwrap();
        let norm_w = MxArray::random_normal(&[k], 1.0, 0.1, Some(bf16)).unwrap();
        let w_nk = MxArray::random_normal(&[n, k], 0.0, 0.05, Some(bf16)).unwrap();

        let tok_cases = [
            MxArray::from_uint32(&[17], &[1, 1]).unwrap(),
            MxArray::from_int32(&[5], &[1, 1]).unwrap(),
            MxArray::from_int32(&[-1], &[1, 1]).unwrap(),
        ];
        for tok in &tok_cases {
            let (got_h0, got_y) =
                bf16_embed_rmsnorm_linear_m1_metal_for_test(tok, &emb_w, &norm_w, &w_nk, eps)
                    .unwrap()
                    .unwrap();
            let ref_h0 = emb_w.take(tok, 0).unwrap();
            let ref_n = mlx_core::nn::rms_norm_scaled(&ref_h0, &norm_w, eps).unwrap();
            let ref_y = ref_n
                .matmul(&w_nk.transpose(Some(&[1, 0])).unwrap())
                .unwrap();

            let h_diff = got_h0
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .iter()
                .zip(
                    ref_h0
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .iter(),
                )
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let y_diff = got_y
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .iter()
                .zip(
                    ref_y
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .iter(),
                )
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                h_diff <= 1e-6,
                "bf16_embed_rmsnorm_linear_m1 h0(K={k}, N={n}) diff {h_diff}"
            );
            assert!(
                y_diff <= lin_tol,
                "bf16_embed_rmsnorm_linear_m1 y(K={k}, N={n}) diff {y_diff} > {lin_tol}"
            );
        }
    }

    // 4. bf16_add_rmsnorm_gate_up_swiglu_m1 (Cohere K=1024, I=3072 + 2-pass K=1536, I=131).
    for &(k, inter) in &[(1024_i64, 3072_i64), (1536, 131)] {
        let h_in = MxArray::random_normal(&[1, 1, k], 0.0, 0.5, Some(bf16)).unwrap();
        let delta = MxArray::random_normal(&[1, 1, k], 0.0, 0.5, Some(bf16)).unwrap();
        let norm_w = MxArray::random_normal(&[k], 1.0, 0.1, Some(bf16)).unwrap();
        let w_gu = MxArray::random_normal(&[2 * inter, k], 0.0, 0.05, Some(bf16)).unwrap();

        let (got_h, got_act) =
            bf16_add_rmsnorm_gate_up_swiglu_m1_metal_for_test(&h_in, &delta, &norm_w, &w_gu, eps)
                .unwrap()
                .unwrap();

        let ref_h = h_in.add(&delta).unwrap();
        let ref_n = mlx_core::nn::rms_norm_scaled(&ref_h, &norm_w, eps).unwrap();
        let ref_gu = ref_n
            .matmul(&w_gu.transpose(Some(&[1, 0])).unwrap())
            .unwrap();
        let ref_g = ref_gu.slice_axis(2, 0, inter).unwrap();
        let ref_u = ref_gu.slice_axis(2, inter, 2 * inter).unwrap();
        let ref_act = mlx_core::nn::Activations::silu(&ref_g)
            .unwrap()
            .mul(&ref_u)
            .unwrap();

        let h_diff = got_h
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .iter()
            .zip(
                ref_h
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap()
                    .iter(),
            )
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let got_act_v = got_act
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let ref_act_v = ref_act
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        // Compare against exact FP32 SwiGLU on the BF16-rounded normed input: fused kernel keeps
        // gate & up in FP32 before SwiGLU so it avoids intermediate BF16 quantization error.
        let ref_gu_f32 = ref_n
            .astype(DType::Float32)
            .unwrap()
            .matmul(
                &w_gu
                    .astype(DType::Float32)
                    .unwrap()
                    .transpose(Some(&[1, 0]))
                    .unwrap(),
            )
            .unwrap();
        let ref_g_f32 = ref_gu_f32.slice_axis(2, 0, inter).unwrap();
        let ref_u_f32 = ref_gu_f32.slice_axis(2, inter, 2 * inter).unwrap();
        let ref_act_f32 = mlx_core::nn::Activations::silu(&ref_g_f32)
            .unwrap()
            .mul(&ref_u_f32)
            .unwrap()
            .astype(bf16)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        assert!(
            h_diff <= 1e-6,
            "bf16_add_rmsnorm_gate_up_swiglu_m1 h(K={k}, I={inter}) diff {h_diff}"
        );
        for (&g, (&ef32, &ebf16)) in got_act_v
            .iter()
            .zip(ref_act_f32.iter().zip(ref_act_v.iter()))
        {
            let tol_f32 = 2e-2_f32 + 1.5e-2_f32 * ef32.abs();
            assert!(
                (g - ef32).abs() <= tol_f32,
                "bf16_add_rmsnorm_gate_up_swiglu_m1 vs f32(K={k}, I={inter}): got={g}, exp={ef32}"
            );
            let tol_bf16 = 3e-2_f32 + 3e-2_f32 * ebf16.abs();
            assert!(
                (g - ebf16).abs() <= tol_bf16,
                "bf16_add_rmsnorm_gate_up_swiglu_m1 vs bf16(K={k}, I={inter}): got={g}, exp={ebf16}"
            );
        }
    }
}

#[test]
fn test_cohere_asr_lm_head_argmax_and_argmax_2stage_parity() {
    let eps = 1e-6_f32;
    let bf16 = DType::BFloat16;

    // 1. Fused add_rmsnorm + lm_head + 2-stage argmax: exact parity vs fused linear + argmax.
    for &(v_size, k) in &[
        (16_384_i64, 1024_i64),
        (1, 1024),
        (33, 1024),
        (16_385, 1536),
    ] {
        let h_in = MxArray::random_normal(&[1, 1, k], 0.0, 0.5, Some(bf16)).unwrap();
        let delta = MxArray::random_normal(&[1, 1, k], 0.0, 0.5, Some(bf16)).unwrap();
        let norm_w = MxArray::random_normal(&[k], 1.0, 0.1, Some(bf16)).unwrap();
        let emb_w = MxArray::random_normal(&[v_size, k], 0.0, 0.05, Some(bf16)).unwrap();

        let Some(got_tok) =
            bf16_add_rmsnorm_lm_head_argmax_m1_metal_for_test(&h_in, &delta, &norm_w, &emb_w, eps)
                .unwrap()
        else {
            return;
        };
        assert_eq!(got_tok.shape().unwrap().as_ref(), &[1, 1]);
        assert_eq!(got_tok.dtype().unwrap(), DType::Uint32);

        let (_, fused_logits) =
            bf16_add_rmsnorm_linear_m1_metal_for_test(&h_in, &delta, &norm_w, &emb_w, eps)
                .unwrap()
                .unwrap();
        let exp_tok = fused_logits.argmax(-1, Some(false)).unwrap();
        assert_eq!(
            got_tok.item_at_uint32(0).unwrap(),
            exp_tok.item_at_uint32(0).unwrap(),
            "lm_head_argmax mismatch for V={v_size}, K={k}"
        );
    }

    // 2. Deterministic smallest-index tie-breaking in fused lm_head_argmax (both cross-split & same-split).
    {
        let k = 1024_usize;
        let v_size = 16_384_usize;
        let h_data = vec![1.0_f32; k];
        let d_data = vec![0.0_f32; k];
        let nw_data = vec![1.0_f32; k];
        let mut emb_data = vec![-0.5_f32; v_size * k];
        // Cross-split tie: rows 37, 500, 4096, 16383 all tie at the strict maximum -> must pick 37.
        for &winner in &[37_usize, 500, 4096, 16_383] {
            for j in 0..k {
                emb_data[winner * k + j] = 2.0_f32;
            }
        }
        let h_in = MxArray::from_float32(&h_data, &[1, 1, k as i64])
            .unwrap()
            .astype(bf16)
            .unwrap();
        let delta = MxArray::from_float32(&d_data, &[1, 1, k as i64])
            .unwrap()
            .astype(bf16)
            .unwrap();
        let norm_w = MxArray::from_float32(&nw_data, &[k as i64])
            .unwrap()
            .astype(bf16)
            .unwrap();
        let emb_w = MxArray::from_float32(&emb_data, &[v_size as i64, k as i64])
            .unwrap()
            .astype(bf16)
            .unwrap();
        let tok =
            bf16_add_rmsnorm_lm_head_argmax_m1_metal_for_test(&h_in, &delta, &norm_w, &emb_w, eps)
                .unwrap()
                .unwrap();
        assert_eq!(
            tok.item_at_uint32(0).unwrap(),
            37,
            "lm_head_argmax cross-split tie-break must pick smallest index"
        );

        // Same-split tie (within split 1, rows 32..64): rows 33, 35, 37 tie -> must pick 33.
        for &winner in &[33_usize, 35] {
            for j in 0..k {
                emb_data[winner * k + j] = 2.0_f32;
            }
        }
        let emb_w2 = MxArray::from_float32(&emb_data, &[v_size as i64, k as i64])
            .unwrap()
            .astype(bf16)
            .unwrap();
        let tok2 =
            bf16_add_rmsnorm_lm_head_argmax_m1_metal_for_test(&h_in, &delta, &norm_w, &emb_w2, eps)
                .unwrap()
                .unwrap();
        assert_eq!(
            tok2.item_at_uint32(0).unwrap(),
            33,
            "lm_head_argmax same-split tie-break must pick smallest index"
        );
    }

    // 3. Standalone 2-stage parallel argmax across BF16 / FP16 / FP32 + tie-breaking.
    for dtype in [DType::Float32, DType::Float16, DType::BFloat16] {
        for shape in [
            vec![1_i64, 1, 16_384],
            vec![3, 1, 517],
            vec![2, 1],
            vec![4, 16_385],
        ] {
            let x = MxArray::random_normal(&shape, 0.0, 1.0, Some(dtype)).unwrap();
            let got = argmax_2stage_metal_for_test(&x).unwrap().unwrap();
            let exp = x.argmax(-1, Some(false)).unwrap();
            assert_eq!(got.dtype().unwrap(), DType::Uint32);
            assert_eq!(got.shape().unwrap().as_ref(), exp.shape().unwrap().as_ref());
            assert_eq!(
                got.to_uint32().unwrap().as_ref(),
                exp.to_uint32().unwrap().as_ref(),
                "argmax_2stage mismatch ({dtype:?}, shape={shape:?})"
            );
        }

        // Tie-break & all-negative check for standalone argmax_2stage.
        let v = 16_384_usize;
        let mut vals = vec![-100.0_f32; 2 * v];
        for &idx in &[19_usize, 256, 512, 16_383] {
            vals[idx] = -5.0_f32;
        }
        // Row 1: all equal (-100.0) -> smallest index 0.
        let x = MxArray::from_float32(&vals, &[2, 1, v as i64])
            .unwrap()
            .astype(dtype)
            .unwrap();
        let got = argmax_2stage_metal_for_test(&x).unwrap().unwrap();
        assert_eq!(
            got.to_uint32().unwrap().as_ref(),
            &[19_u32, 0_u32],
            "argmax_2stage tie-break failed ({dtype:?})"
        );
    }
}

#[test]
fn test_cohere_asr_sdpa_m1_bf16_parity() {
    let bf16 = DType::BFloat16;
    let head_dim = 128_i64;
    let scale = (head_dim as f32).sqrt().recip();
    let eps = 1e-6_f32;
    let tol = 3e-2_f32;

    // 1. Self-attention mode (has_q_norm = false): GQA 8Q / 4KV on preallocated KV slabs
    //    with cap > k_len (tail filled with huge poison values to prove k_len bound is exact).
    {
        let h = 8_i64;
        let kv_h = 4_i64;
        let cap = 320_i64;
        for &k_len in &[1_i64, 6, 7, 8, 9, 31, 64, 65, 125, 256, 313] {
            let q_4d = MxArray::random_normal(&[1, h, 1, head_dim], 0.0, 0.5, Some(bf16)).unwrap();
            let q_3d = q_4d.reshape(&[1, 1, h * head_dim]).unwrap();

            // Build [1, kv_h, cap, 128] slab with valid prefix [0..k_len) and large tail [k_len..cap).
            let k_valid =
                MxArray::random_normal(&[1, kv_h, k_len, head_dim], 0.0, 0.5, Some(bf16)).unwrap();
            let v_valid =
                MxArray::random_normal(&[1, kv_h, k_len, head_dim], 0.0, 0.5, Some(bf16)).unwrap();
            let (k_slab, v_slab) = if k_len < cap {
                let poison_k = MxArray::full(
                    &[1, kv_h, cap - k_len, head_dim],
                    napi::Either::A(1e4),
                    Some(bf16),
                )
                .unwrap();
                let poison_v = MxArray::full(
                    &[1, kv_h, cap - k_len, head_dim],
                    napi::Either::A(-1e4),
                    Some(bf16),
                )
                .unwrap();
                (
                    MxArray::concatenate(&k_valid, &poison_k, 2).unwrap(),
                    MxArray::concatenate(&v_valid, &poison_v, 2).unwrap(),
                )
            } else {
                (k_valid.clone(), v_valid.clone())
            };

            let Some(got_4d) = sdpa_m1_bf16_metal_for_test(
                &q_4d,
                &k_slab,
                &v_slab,
                k_len as i32,
                scale,
                None,
                0.0,
            )
            .unwrap() else {
                return;
            };
            let got_3d = sdpa_m1_bf16_metal_for_test(
                &q_3d,
                &k_slab,
                &v_slab,
                k_len as i32,
                scale,
                None,
                0.0,
            )
            .unwrap()
            .unwrap();

            let expected = mlx_core::array::scaled_dot_product_attention(
                &q_4d,
                &k_valid,
                &v_valid,
                f64::from(scale),
                None,
            )
            .unwrap()
            .reshape(&[1, 1, h * head_dim])
            .unwrap();

            assert_eq!(got_4d.shape().unwrap().as_ref(), &[1, 1, h * head_dim]);
            assert_eq!(got_3d.shape().unwrap().as_ref(), &[1, 1, h * head_dim]);
            assert_eq!(got_4d.dtype().unwrap(), bf16);

            let g4 = got_4d.astype(DType::Float32).unwrap().to_float32().unwrap();
            let g3 = got_3d.astype(DType::Float32).unwrap().to_float32().unwrap();
            let ev = expected
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            assert_eq!(g4.as_ref(), g3.as_ref());
            let max_diff = g4
                .iter()
                .zip(ev.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff <= tol,
                "sdpa_m1_bf16(GQA 8/4, k_len={k_len}, cap={cap}) max_diff {max_diff} > {tol}"
            );
        }
    }

    // 2. Cross-attention mode (has_q_norm = true): MHA 8Q / 8KV with fused per-head Q RMSNorm
    //    across k_len in {1, 7, 125, 313}, plus a non-zero offset KV slice check.
    {
        let h = 8_i64;
        for &k_len in &[1_i64, 7, 64, 65, 125, 313] {
            let q_raw =
                MxArray::random_normal(&[1, 1, h * head_dim], 0.0, 0.5, Some(bf16)).unwrap();
            let q_norm_w = MxArray::random_normal(&[head_dim], 1.0, 0.1, Some(bf16)).unwrap();
            let k = MxArray::random_normal(&[1, h, k_len, head_dim], 0.0, 0.5, Some(bf16)).unwrap();
            let v = MxArray::random_normal(&[1, h, k_len, head_dim], 0.0, 0.5, Some(bf16)).unwrap();

            let got = sdpa_m1_bf16_metal_for_test(
                &q_raw,
                &k,
                &v,
                k_len as i32,
                scale,
                Some(&q_norm_w),
                eps,
            )
            .unwrap()
            .unwrap();

            let ref_q = head_rmsnorm_bhtd_metal_for_test(&q_raw, &q_norm_w, h as i32, 128, eps)
                .unwrap()
                .unwrap();
            let expected = mlx_core::array::scaled_dot_product_attention(
                &ref_q,
                &k,
                &v,
                f64::from(scale),
                None,
            )
            .unwrap()
            .reshape(&[1, 1, h * head_dim])
            .unwrap();

            assert_eq!(got.shape().unwrap().as_ref(), &[1, 1, h * head_dim]);
            let gv = got.astype(DType::Float32).unwrap().to_float32().unwrap();
            let ev = expected
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            let max_diff = gv
                .iter()
                .zip(ev.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff <= tol,
                "sdpa_m1_bf16(MHA 8/8 + q_norm, k_len={k_len}) max_diff {max_diff} > {tol}"
            );
        }

        // Verify non-zero buffer offset on sliced K/V (zero_budget_alias must preserve offset).
        let big_k = MxArray::random_normal(&[2, h, 32, head_dim], 0.0, 0.5, Some(bf16)).unwrap();
        let big_v = MxArray::random_normal(&[2, h, 32, head_dim], 0.0, 0.5, Some(bf16)).unwrap();
        let k_off = big_k.slice_axis(0, 1, 2).unwrap();
        let v_off = big_v.slice_axis(0, 1, 2).unwrap();
        let q_raw = MxArray::random_normal(&[1, 1, h * head_dim], 0.0, 0.5, Some(bf16)).unwrap();
        let q_norm_w = MxArray::random_normal(&[head_dim], 1.0, 0.1, Some(bf16)).unwrap();
        let got_off =
            sdpa_m1_bf16_metal_for_test(&q_raw, &k_off, &v_off, 19, scale, Some(&q_norm_w), eps)
                .unwrap()
                .unwrap();
        let ref_q = head_rmsnorm_bhtd_metal_for_test(&q_raw, &q_norm_w, h as i32, 128, eps)
            .unwrap()
            .unwrap();
        let expected_off = mlx_core::array::scaled_dot_product_attention(
            &ref_q,
            &k_off.slice_axis(2, 0, 19).unwrap(),
            &v_off.slice_axis(2, 0, 19).unwrap(),
            f64::from(scale),
            None,
        )
        .unwrap()
        .reshape(&[1, 1, h * head_dim])
        .unwrap();
        let gv = got_off
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let ev = expected_off
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let max_diff = gv
            .iter()
            .zip(ev.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff <= tol,
            "sdpa_m1_bf16(non-zero offset slice) max_diff {max_diff} > {tol}"
        );
    }
}

#[test]
fn test_cohere_asr_decoder_decode_steps_parity() {
    use std::collections::HashMap;

    let bf16 = DType::BFloat16;
    let num_layers = 2_usize;
    let hidden = 1024_usize;
    let num_heads = 8_usize;
    let num_kv_heads = 4_usize;
    let head_dim = 128_usize;
    let inter = 2048_usize;
    let vocab = 64_usize;
    let cross_len = 23_i64;

    let cfg = CohereAsrV2Config {
        vocab_size: vocab,
        decoder_config: CohereAsrV2DecoderConfig {
            hidden_size: hidden,
            num_hidden_layers: num_layers,
            num_attention_heads: num_heads,
            num_key_value_heads: num_kv_heads,
            head_dim,
            intermediate_size: inter,
            vocab_size: vocab,
            ..CohereAsrV2DecoderConfig::default()
        },
        ..CohereAsrV2Config::default()
    };

    let mut params = HashMap::new();
    params.insert(
        "model.decoder.embed_tokens.weight".to_owned(),
        MxArray::random_normal(&[vocab as i64, hidden as i64], 0.0, 0.2, Some(bf16)).unwrap(),
    );
    params.insert(
        "model.decoder.norm.weight".to_owned(),
        MxArray::random_normal(&[hidden as i64], 1.0, 0.05, Some(bf16)).unwrap(),
    );

    let q_dim = (num_heads * head_dim) as i64;
    let kv_dim = (num_kv_heads * head_dim) as i64;
    for i in 0..num_layers {
        let p = format!("model.decoder.layers.{i}");
        for nm in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "final_layernorm.weight",
        ] {
            params.insert(
                format!("{p}.{nm}"),
                MxArray::random_normal(&[hidden as i64], 1.0, 0.05, Some(bf16)).unwrap(),
            );
        }
        for nm in [
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "encoder_attn.q_norm.weight",
        ] {
            params.insert(
                format!("{p}.{nm}"),
                MxArray::random_normal(&[head_dim as i64], 1.0, 0.05, Some(bf16)).unwrap(),
            );
        }
        let lin_shapes: [(&str, [i64; 2]); 9] = [
            ("self_attn.q_proj.weight", [q_dim, hidden as i64]),
            ("self_attn.k_proj.weight", [kv_dim, hidden as i64]),
            ("self_attn.v_proj.weight", [kv_dim, hidden as i64]),
            ("self_attn.o_proj.weight", [hidden as i64, q_dim]),
            ("encoder_attn.q_proj.weight", [q_dim, hidden as i64]),
            ("encoder_attn.o_proj.weight", [hidden as i64, q_dim]),
            ("mlp.gate_proj.weight", [inter as i64, hidden as i64]),
            ("mlp.up_proj.weight", [inter as i64, hidden as i64]),
            ("mlp.down_proj.weight", [hidden as i64, inter as i64]),
        ];
        for (suffix, shape) in lin_shapes {
            params.insert(
                format!("{p}.{suffix}"),
                MxArray::random_normal(&shape, 0.0, 0.04, Some(bf16)).unwrap(),
            );
        }
    }

    let loaded = LoadedCohereWeights {
        model_dtype: bf16,
        quant: QuantParams::default(),
        params,
        folded_dw_conv: Vec::new(),
        word_timestamp_head: None,
        word_boundary_head: None,
        weight_bytes: 0,
    };

    let decoder = FusedCohereDecoder::from_loaded(&cfg, &loaded).unwrap();
    let cross_k: Vec<MxArray> = (0..num_layers)
        .map(|_| {
            MxArray::random_normal(
                &[1, num_heads as i64, cross_len, head_dim as i64],
                0.0,
                0.3,
                Some(bf16),
            )
            .unwrap()
        })
        .collect();
    let cross_v: Vec<MxArray> = (0..num_layers)
        .map(|_| {
            MxArray::random_normal(
                &[1, num_heads as i64, cross_len, head_dim as i64],
                0.0,
                0.3,
                Some(bf16),
            )
            .unwrap()
        })
        .collect();
    for (k, v) in cross_k.iter().zip(cross_v.iter()) {
        k.eval();
        v.eval();
    }

    let prompt = [1_u32, 2, 3, 4, 5, 6];
    let eos = 9999_u32; // Force full length generation to check every single step.
    let max_tokens = 19_usize;

    // Reference: 1-step SequentialSync.
    let (seq_toks, seq_eos, _) = decoder
        .greedy_decode(
            &prompt,
            eos,
            max_tokens,
            &cross_k,
            &cross_v,
            CohereDecodeMode::SequentialSync,
            || Ok(()),
        )
        .unwrap();
    assert!(!seq_eos);
    assert_eq!(seq_toks.len(), max_tokens);

    // MetalAsyncOverlap (multi-step double-buffered waves) must be bit-identical.
    let (metal_toks, metal_eos, _) = decoder
        .greedy_decode(
            &prompt,
            eos,
            max_tokens,
            &cross_k,
            &cross_v,
            CohereDecodeMode::MetalAsyncOverlap,
            || Ok(()),
        )
        .unwrap();
    assert!(!metal_eos);
    assert_eq!(
        metal_toks, seq_toks,
        "MetalAsyncOverlap diverged from SequentialSync"
    );

    // BatchedSync (multi-step synchronous waves) must also be bit-identical.
    let (batched_toks, batched_eos, _) = decoder
        .greedy_decode(
            &prompt,
            eos,
            max_tokens,
            &cross_k,
            &cross_v,
            CohereDecodeMode::BatchedSync,
            || Ok(()),
        )
        .unwrap();
    assert!(!batched_eos);
    assert_eq!(
        batched_toks, seq_toks,
        "BatchedSync diverged from SequentialSync"
    );

    // Direct step_many with mixed wave sizes (1, 2, 3, 4, 8) + exact EOS truncation check.
    let mut kv = CohereSelfKvCache::new(num_layers);
    let prompt_i32: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
    let prompt_arr = MxArray::from_int32(&prompt_i32, &[1, prompt_i32.len() as i64]).unwrap();
    let tok0 = decoder
        .step(&prompt_arr, &mut kv, &cross_k, &cross_v, 256, true)
        .unwrap();
    let mut mixed_toks = vec![tok0.item_at_uint32(0).unwrap()];
    let mut last_tok = tok0;
    for chunk in [1_usize, 2, 3, 4, 8] {
        let wave = decoder
            .step_many(&last_tok, chunk, &mut kv, &cross_k, &cross_v, 256)
            .unwrap();
        let vals = wave.to_uint32().unwrap();
        assert_eq!(vals.len(), chunk);
        mixed_toks.extend_from_slice(&vals);
        last_tok = wave
            .slice_axis(1, (chunk - 1) as i64, chunk as i64)
            .unwrap();
    }
    assert_eq!(kv.offset(), prompt.len() + 18);
    assert_eq!(
        mixed_toks, seq_toks,
        "step_many mixed wave sizes diverged from 1-step SequentialSync"
    );

    // EOS in the middle of a wave must stop at the exact same token index across all modes.
    let mid_eos = seq_toks[7];
    let expected_prefix: Vec<u32> = seq_toks
        .iter()
        .copied()
        .take_while(|&t| t != mid_eos)
        .collect();
    for mode in [
        CohereDecodeMode::SequentialSync,
        CohereDecodeMode::MetalAsyncOverlap,
        CohereDecodeMode::BatchedSync,
    ] {
        let (toks, hit_eos, _) = decoder
            .greedy_decode(
                &prompt,
                mid_eos,
                max_tokens,
                &cross_k,
                &cross_v,
                mode,
                || Ok(()),
            )
            .unwrap();
        assert!(hit_eos, "{mode:?} missed EOS");
        assert_eq!(toks, expected_prefix, "{mode:?} EOS prefix mismatch");
    }
}

#[test]
fn test_cohere_asr_decoder_huge_max_position_embeddings_is_bounded() {
    use std::collections::HashMap;

    // A checkpoint advertising an arbitrarily huge `max_position_embeddings`
    // must NOT trigger unbounded eager scalar allocation during load.
    let bf16 = DType::BFloat16;
    let hidden = 128_usize;
    let num_heads = 2_usize;
    let num_kv_heads = 1_usize;
    let head_dim = 64_usize;
    let inter = 256_usize;
    let vocab = 32_usize;

    let cfg = CohereAsrV2Config {
        vocab_size: vocab,
        decoder_config: CohereAsrV2DecoderConfig {
            hidden_size: hidden,
            num_hidden_layers: 1,
            num_attention_heads: num_heads,
            num_key_value_heads: num_kv_heads,
            head_dim,
            intermediate_size: inter,
            vocab_size: vocab,
            max_position_embeddings: 100_000_000,
            ..CohereAsrV2DecoderConfig::default()
        },
        ..CohereAsrV2Config::default()
    };

    let mut params = HashMap::new();
    params.insert(
        "model.decoder.embed_tokens.weight".to_owned(),
        MxArray::zeros(&[vocab as i64, hidden as i64], Some(bf16)).unwrap(),
    );
    params.insert(
        "model.decoder.norm.weight".to_owned(),
        MxArray::ones(&[hidden as i64], Some(bf16)).unwrap(),
    );
    let q_dim = (num_heads * head_dim) as i64;
    let kv_dim = (num_kv_heads * head_dim) as i64;
    let p = "model.decoder.layers.0";
    for nm in [
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "final_layernorm.weight",
    ] {
        params.insert(
            format!("{p}.{nm}"),
            MxArray::ones(&[hidden as i64], Some(bf16)).unwrap(),
        );
    }
    for nm in [
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "encoder_attn.q_norm.weight",
    ] {
        params.insert(
            format!("{p}.{nm}"),
            MxArray::ones(&[head_dim as i64], Some(bf16)).unwrap(),
        );
    }
    for (suffix, shape) in [
        ("self_attn.q_proj.weight", [q_dim, hidden as i64]),
        ("self_attn.k_proj.weight", [kv_dim, hidden as i64]),
        ("self_attn.v_proj.weight", [kv_dim, hidden as i64]),
        ("self_attn.o_proj.weight", [hidden as i64, q_dim]),
        ("encoder_attn.q_proj.weight", [q_dim, hidden as i64]),
        ("encoder_attn.o_proj.weight", [hidden as i64, q_dim]),
        ("mlp.gate_proj.weight", [inter as i64, hidden as i64]),
        ("mlp.up_proj.weight", [inter as i64, hidden as i64]),
        ("mlp.down_proj.weight", [hidden as i64, inter as i64]),
    ] {
        params.insert(
            format!("{p}.{suffix}"),
            MxArray::zeros(&shape, Some(bf16)).unwrap(),
        );
    }

    let loaded = LoadedCohereWeights {
        model_dtype: bf16,
        quant: QuantParams::default(),
        params,
        folded_dw_conv: Vec::new(),
        word_timestamp_head: None,
        word_boundary_head: None,
        weight_bytes: 0,
    };

    let decoder = FusedCohereDecoder::from_loaded(&cfg, &loaded).unwrap();
    let cross_k =
        vec![MxArray::zeros(&[1, num_heads as i64, 4, head_dim as i64], Some(bf16)).unwrap()];
    let cross_v =
        vec![MxArray::zeros(&[1, num_heads as i64, 4, head_dim as i64], Some(bf16)).unwrap()];
    let (toks, _, _) = decoder
        .greedy_decode(
            &[1, 2],
            9999,
            2,
            &cross_k,
            &cross_v,
            CohereDecodeMode::SequentialSync,
            || Ok(()),
        )
        .unwrap();
    assert_eq!(toks.len(), 2);
}

#[test]
fn test_cohere_asr_metallib_and_disable_fused_rmsnorm_fallbacks() {
    use std::collections::HashMap;

    // Child mode 1: stale/corrupt metallib — every Metal-only hook returns None
    // cleanly while high-level feature extractor, encoder, fused ops, and decoder
    // fall back transparently without crashing.
    if std::env::var_os("COHERE_ASR_TEST_STALE_METALLIB_CHILD").is_some() {
        let bf16 = DType::BFloat16;
        // 1. Direct Metal-only hooks must return None (never throw in eval_gpu).
        let q160 = MxArray::zeros(&[1, 1, 8, 160], Some(bf16)).unwrap();
        assert!(
            sdpa_d160_metal_for_test(&q160, &q160, &q160, 1.0 / 160.0_f32.sqrt(), true, false)
                .unwrap()
                .is_none(),
            "sdpa_d160_metal must return None when metallib is invalid"
        );
        let qk_in = MxArray::zeros(&[1, 4, 2, 128], Some(bf16)).unwrap();
        let w128 = MxArray::ones(&[128], Some(bf16)).unwrap();
        let off0 = MxArray::from_int32(&[0], &[1]).unwrap();
        assert!(
            qk_norm_rope_metal_for_test(
                &qk_in, &qk_in, &w128, &w128, &off0, 1e-6, 10_000.0, 1.0, 128,
            )
            .unwrap()
            .is_none(),
            "qk_norm_rope_metal must return None when metallib is invalid"
        );
        let kc = MxArray::zeros(&[1, 2, 16, 128], Some(bf16)).unwrap();
        let vc = MxArray::zeros(&[1, 2, 16, 128], Some(bf16)).unwrap();
        assert!(
            qk_norm_rope_kv_store_metal_for_test(
                &qk_in, &qk_in, &qk_in, &w128, &w128, &kc, &vc, &off0, 0, 1e-6, 10_000.0, 1.0, 128,
            )
            .unwrap()
            .is_none(),
            "qk_norm_rope_kv_store_metal must return None when metallib is invalid"
        );
        let x256 = MxArray::zeros(&[1, 2, 256], Some(bf16)).unwrap();
        assert!(
            head_rmsnorm_bhtd_metal_for_test(&x256, &w128, 2, 128, 1e-6)
                .unwrap()
                .is_none(),
            "head_rmsnorm_bhtd_metal must return None when metallib is invalid"
        );
        let pw1 = MxArray::zeros(&[1, 8, 32], Some(bf16)).unwrap();
        let dw_kc = MxArray::zeros(&[9, 16], Some(bf16)).unwrap();
        let b16 = MxArray::zeros(&[16], Some(bf16)).unwrap();
        assert!(
            glu_dwconv1d_bias_silu_metal_for_test(&pw1, None, &dw_kc, &b16)
                .unwrap()
                .is_none(),
            "glu_dwconv1d_bias_silu_metal must return None when metallib is invalid"
        );
        let x16 = MxArray::zeros(&[1, 8, 16], Some(bf16)).unwrap();
        assert!(
            dwconv1d_bias_silu_metal_for_test(&x16, &dw_kc, &b16)
                .unwrap()
                .is_none(),
            "dwconv1d_bias_silu_metal must return None when metallib is invalid"
        );
        assert!(
            bias_silu_metal_for_test(&x16, &b16).unwrap().is_none(),
            "bias_silu_metal must return None when metallib is invalid"
        );
        let sub4d = MxArray::zeros(&[1, 4, 8, 16], Some(bf16)).unwrap();
        assert!(
            bias_silu_nchw_flat_metal_for_test(&sub4d, &b16)
                .unwrap()
                .is_none(),
            "bias_silu_nchw_flat_metal must return None when metallib is invalid"
        );
        let x1024 = MxArray::zeros(&[1, 1, 1024], Some(bf16)).unwrap();
        let nw1024 = MxArray::ones(&[1024], Some(bf16)).unwrap();
        let w1024 = MxArray::zeros(&[16, 1024], Some(bf16)).unwrap();
        let tok0 = MxArray::from_uint32(&[0], &[1, 1]).unwrap();
        assert!(
            bf16_linear_m1_metal_for_test(&x1024, &w1024)
                .unwrap()
                .is_none(),
            "bf16_linear_m1_metal must return None when metallib is invalid"
        );
        assert!(
            bf16_add_rmsnorm_linear_m1_metal_for_test(&x1024, &x1024, &nw1024, &w1024, 1e-6)
                .unwrap()
                .is_none(),
            "bf16_add_rmsnorm_linear_m1_metal must return None when metallib is invalid"
        );
        assert!(
            bf16_embed_rmsnorm_linear_m1_metal_for_test(&tok0, &w1024, &nw1024, &w1024, 1e-6)
                .unwrap()
                .is_none(),
            "bf16_embed_rmsnorm_linear_m1_metal must return None when metallib is invalid"
        );
        assert!(
            bf16_add_rmsnorm_gate_up_swiglu_m1_metal_for_test(
                &x1024, &x1024, &nw1024, &w1024, 1e-6,
            )
            .unwrap()
            .is_none(),
            "bf16_add_rmsnorm_gate_up_swiglu_m1_metal must return None when metallib is invalid"
        );
        assert!(
            bf16_add_rmsnorm_lm_head_argmax_m1_metal_for_test(
                &x1024, &x1024, &nw1024, &w1024, 1e-6,
            )
            .unwrap()
            .is_none(),
            "bf16_add_rmsnorm_lm_head_argmax_m1_metal must return None when metallib is invalid"
        );
        let qm1 = MxArray::zeros(&[1, 1, 256], Some(bf16)).unwrap();
        assert!(
            sdpa_m1_bf16_metal_for_test(&qm1, &kc, &vc, 4, 1.0 / 128.0_f32.sqrt(), None, 0.0)
                .unwrap()
                .is_none(),
            "sdpa_m1_bf16_metal must return None when metallib is invalid"
        );
        let logits = MxArray::zeros(&[1, 1, 64], Some(bf16)).unwrap();
        assert!(
            argmax_2stage_metal_for_test(&logits).unwrap().is_none(),
            "argmax_2stage_metal must return None when metallib is invalid"
        );
        let pcm = MxArray::zeros(&[1600], Some(DType::Float32)).unwrap();
        assert!(
            dither_preemph_pad_f32_metal_for_test(&pcm, 256, 1e-5, 0.97)
                .unwrap()
                .is_none(),
            "dither_preemph_pad_f32_metal must return None when metallib is invalid"
        );

        // 2. Feature extractor, fused_add_scaled_bias_rmsnorm (incl. rows=4100),
        //    stacked_gate_bias, and FusedCohereDecoder must fall back cleanly.
        test_gpu_vs_cpu_feature_extractor_parity_and_zero_host_wait();
        test_fused_scaled_bias_rmsnorm_and_stacked_gate_bias_parity();
        test_cohere_asr_decoder_decode_steps_parity();

        // 3. Synthetic FusedCohereEncoder (head_dim=160, conv_kernel_size=9) must
        //    also fall back cleanly across subsampler, SDPA d160, DWConv1d, and cross-KV split.
        let sub_c = 16_usize;
        let enc_h = 160_usize;
        let enc_inter = 320_usize;
        let dec_h = 128_usize;
        let enc_cfg = CohereAsrV2Config {
            vocab_size: 32,
            encoder_config: CohereAsrV2EncoderConfig {
                hidden_size: enc_h,
                num_hidden_layers: 1,
                num_attention_heads: 1,
                intermediate_size: enc_inter,
                conv_kernel_size: 9,
                subsampling_conv_channels: sub_c,
                ..CohereAsrV2EncoderConfig::default()
            },
            decoder_config: CohereAsrV2DecoderConfig {
                hidden_size: dec_h,
                num_hidden_layers: 1,
                num_attention_heads: 1,
                num_key_value_heads: 1,
                head_dim: 128,
                intermediate_size: 256,
                vocab_size: 32,
                ..CohereAsrV2DecoderConfig::default()
            },
            ..CohereAsrV2Config::default()
        };
        let mut params = HashMap::new();
        params.insert(
            "model.encoder.subsampler.layers.0.weight".to_owned(),
            MxArray::random_normal(&[sub_c as i64, 3, 3, 1], 0.0, 0.05, Some(bf16)).unwrap(),
        );
        params.insert(
            "model.encoder.subsampler.layers.0.bias".to_owned(),
            MxArray::zeros(&[sub_c as i64], Some(bf16)).unwrap(),
        );
        for idx in [2, 5] {
            params.insert(
                format!("model.encoder.subsampler.layers.{idx}.weight"),
                MxArray::random_normal(&[sub_c as i64, 3, 3, 1], 0.0, 0.05, Some(bf16)).unwrap(),
            );
            params.insert(
                format!("model.encoder.subsampler.layers.{idx}.bias"),
                MxArray::zeros(&[sub_c as i64], Some(bf16)).unwrap(),
            );
        }
        for idx in [3, 6] {
            params.insert(
                format!("model.encoder.subsampler.layers.{idx}.weight"),
                MxArray::random_normal(&[sub_c as i64, 1, 1, sub_c as i64], 0.0, 0.05, Some(bf16))
                    .unwrap(),
            );
            params.insert(
                format!("model.encoder.subsampler.layers.{idx}.bias"),
                MxArray::zeros(&[sub_c as i64], Some(bf16)).unwrap(),
            );
        }
        params.insert(
            "model.encoder.subsampler.linear.weight".to_owned(),
            MxArray::random_normal(&[enc_h as i64, (sub_c * 16) as i64], 0.0, 0.05, Some(bf16))
                .unwrap(),
        );
        params.insert(
            "model.encoder.subsampler.linear.bias".to_owned(),
            MxArray::zeros(&[enc_h as i64], Some(bf16)).unwrap(),
        );
        let p = "model.encoder.layers.0";
        for nm in [
            "norm_feed_forward1.weight",
            "norm_self_att.weight",
            "norm_conv.weight",
            "norm_feed_forward2.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
        ] {
            params.insert(
                format!("{p}.{nm}"),
                MxArray::ones(&[enc_h as i64], Some(bf16)).unwrap(),
            );
        }
        for (suffix, shape) in [
            (
                "feed_forward1.gate_proj.weight",
                [enc_inter as i64, enc_h as i64],
            ),
            (
                "feed_forward1.up_proj.weight",
                [enc_inter as i64, enc_h as i64],
            ),
            (
                "feed_forward1.down_proj.weight",
                [enc_h as i64, enc_inter as i64],
            ),
            ("self_attn.q_proj.weight", [enc_h as i64, enc_h as i64]),
            ("self_attn.k_proj.weight", [enc_h as i64, enc_h as i64]),
            ("self_attn.v_proj.weight", [enc_h as i64, enc_h as i64]),
            ("self_attn.o_proj.weight", [enc_h as i64, enc_h as i64]),
            (
                "conv.pointwise_conv1.weight",
                [(2 * enc_h) as i64, enc_h as i64],
            ),
            ("conv.pointwise_conv2.weight", [enc_h as i64, enc_h as i64]),
            (
                "feed_forward2.gate_proj.weight",
                [enc_inter as i64, enc_h as i64],
            ),
            (
                "feed_forward2.up_proj.weight",
                [enc_inter as i64, enc_h as i64],
            ),
            (
                "feed_forward2.down_proj.weight",
                [enc_h as i64, enc_inter as i64],
            ),
        ] {
            params.insert(
                format!("{p}.{suffix}"),
                MxArray::random_normal(&shape, 0.0, 0.04, Some(bf16)).unwrap(),
            );
        }
        params.insert(
            "model.encoder.out_norm.weight".to_owned(),
            MxArray::ones(&[enc_h as i64], Some(bf16)).unwrap(),
        );
        params.insert(
            "model.decoder.proj.weight".to_owned(),
            MxArray::random_normal(&[dec_h as i64, enc_h as i64], 0.0, 0.04, Some(bf16)).unwrap(),
        );
        params.insert(
            "model.decoder.layers.0.encoder_attn.k_proj.weight".to_owned(),
            MxArray::random_normal(&[dec_h as i64, dec_h as i64], 0.0, 0.04, Some(bf16)).unwrap(),
        );
        params.insert(
            "model.decoder.layers.0.encoder_attn.v_proj.weight".to_owned(),
            MxArray::random_normal(&[dec_h as i64, dec_h as i64], 0.0, 0.04, Some(bf16)).unwrap(),
        );
        params.insert(
            "model.decoder.layers.0.encoder_attn.k_norm.weight".to_owned(),
            MxArray::ones(&[dec_h as i64], Some(bf16)).unwrap(),
        );
        let folded_dw_conv = vec![(
            MxArray::random_normal(&[enc_h as i64, 9, 1], 0.0, 0.05, Some(bf16)).unwrap(),
            MxArray::zeros(&[enc_h as i64], Some(bf16)).unwrap(),
        )];
        let loaded = LoadedCohereWeights {
            model_dtype: bf16,
            quant: QuantParams::default(),
            params,
            folded_dw_conv,
            word_timestamp_head: None,
            word_boundary_head: None,
            weight_bytes: 0,
        };
        let encoder = FusedCohereEncoder::from_loaded(&enc_cfg, &loaded).unwrap();
        let mel = MxArray::random_normal(&[1, 32, 128], 0.0, 0.5, Some(DType::Float32)).unwrap();
        let out = encoder.forward(&mel, false, false).unwrap();
        assert_eq!(out.cross_k.len(), 1);
        assert_eq!(out.cross_v.len(), 1);
        let ck = out.cross_k[0]
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        assert!(ck.iter().all(|v| v.is_finite()));
        return;
    }

    // Child mode 2: MLX_DISABLE_FUSED_ADD_RMSNORM=1 parity check.
    if std::env::var_os("COHERE_ASR_TEST_DISABLE_FUSED_RMSNORM_CHILD").is_some() {
        test_fused_scaled_bias_rmsnorm_and_stacked_gate_bias_parity();
        test_cohere_asr_decoder_decode_steps_parity();
        return;
    }

    let exe = std::env::current_exe().expect("current_exe");

    // Verify MLX_DISABLE_FUSED_ADD_RMSNORM=1 disables fusion across both standalone
    // fused_add_scaled_bias_rmsnorm and dense BF16 M=1 decoder while keeping parity.
    let out_disable = std::process::Command::new(&exe)
        .args([
            "--exact",
            "models::cohere_asr_v2::test_cohere_asr_metallib_and_disable_fused_rmsnorm_fallbacks",
            "--nocapture",
        ])
        .env("COHERE_ASR_TEST_DISABLE_FUSED_RMSNORM_CHILD", "1")
        .env("MLX_DISABLE_FUSED_ADD_RMSNORM", "1")
        .output()
        .expect("spawn disable-fused-rmsnorm child");
    assert!(
        out_disable.status.success(),
        "MLX_DISABLE_FUSED_ADD_RMSNORM=1 child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out_disable.stdout),
        String::from_utf8_lossy(&out_disable.stderr)
    );

    // On macOS, verify an invalid/stale `MLX_PAGED_ATTN_METALLIB` falls back cleanly
    // across every Metal dispatcher without throwing inside `eval_gpu`.
    #[cfg(target_os = "macos")]
    {
        let out_stale = std::process::Command::new(&exe)
            .args([
                "--exact",
                "models::cohere_asr_v2::test_cohere_asr_metallib_and_disable_fused_rmsnorm_fallbacks",
                "--nocapture",
            ])
            .env("COHERE_ASR_TEST_STALE_METALLIB_CHILD", "1")
            .env("MLX_PAGED_ATTN_METALLIB", "/dev/null")
            .output()
            .expect("spawn stale-metallib child");
        assert!(
            out_stale.status.success(),
            "stale MLX_PAGED_ATTN_METALLIB child failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out_stale.stdout),
            String::from_utf8_lossy(&out_stale.stderr)
        );
    }
}

/// Build a deterministic 1-layer BF16 `FusedCohereDecoder` (hitting the fused
/// Metal BF16 `M=1` path on Apple Silicon) whose greedy decode deterministically
/// cycles `t -> (t + 1) % vocab`, so tests can place EOS at any exact wave slot.
fn build_cycling_bf16_decoder() -> (FusedCohereDecoder, Vec<MxArray>, Vec<MxArray>) {
    use std::collections::HashMap;

    let bf16 = DType::BFloat16;
    let num_layers = 1_usize;
    let hidden = 1024_usize;
    let num_heads = 8_usize;
    let num_kv_heads = 4_usize;
    let head_dim = 128_usize;
    let inter = 2048_usize;
    let vocab = 64_usize;
    let cross_len = 8_i64;

    let cfg = CohereAsrV2Config {
        vocab_size: vocab,
        decoder_config: CohereAsrV2DecoderConfig {
            hidden_size: hidden,
            num_hidden_layers: num_layers,
            num_attention_heads: num_heads,
            num_key_value_heads: num_kv_heads,
            head_dim,
            intermediate_size: inter,
            vocab_size: vocab,
            ..CohereAsrV2DecoderConfig::default()
        },
        ..CohereAsrV2Config::default()
    };

    // Row `k` of `embed_tokens` is unit basis vector `e_k`.
    let mut emb_f32 = vec![0.0_f32; vocab * hidden];
    for k in 0..vocab {
        emb_f32[k * hidden + k] = 1.0;
    }
    let emb_w = MxArray::from_float32(&emb_f32, &[vocab as i64, hidden as i64])
        .unwrap()
        .astype(bf16)
        .unwrap();

    // `gate_proj` and `up_proj` pick coordinate `k`, and `down_proj` maps
    // coordinate `k` strongly onto coordinate `(k + 1) % vocab`.
    let mut gate_up_f32 = vec![0.0_f32; inter * hidden];
    let mut down_f32 = vec![0.0_f32; hidden * inter];
    for k in 0..vocab {
        gate_up_f32[k * hidden + k] = 1.0;
        let next = (k + 1) % vocab;
        down_f32[next * inter + k] = 1.0;
    }
    let gate_w = MxArray::from_float32(&gate_up_f32, &[inter as i64, hidden as i64])
        .unwrap()
        .astype(bf16)
        .unwrap();
    let up_w = gate_w.copy().unwrap();
    let down_w = MxArray::from_float32(&down_f32, &[hidden as i64, inter as i64])
        .unwrap()
        .astype(bf16)
        .unwrap();

    let mut params = HashMap::new();
    params.insert("model.decoder.embed_tokens.weight".to_owned(), emb_w);
    params.insert(
        "model.decoder.norm.weight".to_owned(),
        MxArray::ones(&[hidden as i64], Some(bf16)).unwrap(),
    );

    let q_dim = (num_heads * head_dim) as i64;
    let kv_dim = (num_kv_heads * head_dim) as i64;
    let p = "model.decoder.layers.0";
    for nm in [
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "final_layernorm.weight",
    ] {
        params.insert(
            format!("{p}.{nm}"),
            MxArray::ones(&[hidden as i64], Some(bf16)).unwrap(),
        );
    }
    for nm in [
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "encoder_attn.q_norm.weight",
    ] {
        params.insert(
            format!("{p}.{nm}"),
            MxArray::ones(&[head_dim as i64], Some(bf16)).unwrap(),
        );
    }
    for (suffix, shape) in [
        ("self_attn.q_proj.weight", [q_dim, hidden as i64]),
        ("self_attn.k_proj.weight", [kv_dim, hidden as i64]),
        ("self_attn.v_proj.weight", [kv_dim, hidden as i64]),
        ("self_attn.o_proj.weight", [hidden as i64, q_dim]),
        ("encoder_attn.q_proj.weight", [q_dim, hidden as i64]),
        ("encoder_attn.o_proj.weight", [hidden as i64, q_dim]),
    ] {
        params.insert(
            format!("{p}.{suffix}"),
            MxArray::zeros(&shape, Some(bf16)).unwrap(),
        );
    }
    params.insert(format!("{p}.mlp.gate_proj.weight"), gate_w);
    params.insert(format!("{p}.mlp.up_proj.weight"), up_w);
    params.insert(format!("{p}.mlp.down_proj.weight"), down_w);

    for arr in params.values() {
        arr.eval();
    }

    let loaded = LoadedCohereWeights {
        model_dtype: bf16,
        quant: QuantParams::default(),
        params,
        folded_dw_conv: Vec::new(),
        word_timestamp_head: None,
        word_boundary_head: None,
        weight_bytes: 0,
    };

    let decoder = FusedCohereDecoder::from_loaded(&cfg, &loaded).unwrap();
    let cross_k = vec![
        MxArray::zeros(
            &[1, num_heads as i64, cross_len, head_dim as i64],
            Some(bf16),
        )
        .unwrap(),
    ];
    let cross_v = vec![
        MxArray::zeros(
            &[1, num_heads as i64, cross_len, head_dim as i64],
            Some(bf16),
        )
        .unwrap(),
    ];
    cross_k[0].eval();
    cross_v[0].eval();
    (decoder, cross_k, cross_v)
}

#[test]
fn test_cohere_asr_decoder_kv_capacity_overflow_rejected() {
    let (decoder, cross_k, cross_v) = build_cycling_bf16_decoder();
    let tok0 = MxArray::from_int32(&[0], &[1, 1]).unwrap();

    // 1. Fresh KV cache: `step()` and `step_many()` must cleanly reject
    //    `min_kv_capacity` values that overflow `i32` directly or after 256-rounding.
    let overflow_caps = [
        (i32::MAX as usize) - 10, // <= i32::MAX, but rounds up to 2^31 > i32::MAX
        i32::MAX as usize,
        usize::MAX,
    ];
    for &bad_cap in &overflow_caps {
        let mut kv = CohereSelfKvCache::new(decoder.num_layers());
        assert!(
            decoder
                .step(&tok0, &mut kv, &cross_k, &cross_v, bad_cap, true)
                .is_err(),
            "step() must reject min_kv_capacity={bad_cap}"
        );
        assert_eq!(kv.offset(), 0, "failed step() must not advance kv.offset");

        assert!(
            decoder
                .step_many(&tok0, 2, &mut kv, &cross_k, &cross_v, bad_cap)
                .is_err(),
            "step_many() must reject min_kv_capacity={bad_cap}"
        );
        assert_eq!(
            kv.offset(),
            0,
            "failed step_many() must not advance kv.offset"
        );
    }

    // 2. Existing allocated KV slabs: overflow checks must still reject cleanly
    //    before entering either the Metal BF16 M=1 path or the standard path.
    let mut kv = CohereSelfKvCache::new(decoder.num_layers());
    let first = decoder
        .step(&tok0, &mut kv, &cross_k, &cross_v, 256, true)
        .unwrap();
    MxArray::eval_arrays_with_context(&[&first], "test_prefill").unwrap();
    assert_eq!(kv.offset(), 1);
    assert_eq!(first.item_at_uint32(0).unwrap(), 1);

    for &bad_cap in &overflow_caps {
        assert!(
            decoder
                .step(&first, &mut kv, &cross_k, &cross_v, bad_cap, true)
                .is_err(),
            "post-prefill step() must reject min_kv_capacity={bad_cap}"
        );
        assert_eq!(kv.offset(), 1);

        assert!(
            decoder
                .step_many(&first, 2, &mut kv, &cross_k, &cross_v, bad_cap)
                .is_err(),
            "post-prefill step_many() must reject min_kv_capacity={bad_cap}"
        );
        assert_eq!(kv.offset(), 1);
    }

    // 3. Invalid `num_steps` (0 or > i32::MAX) must also be rejected cleanly.
    assert!(
        decoder
            .step_many(&first, 0, &mut kv, &cross_k, &cross_v, 256)
            .is_err()
    );
    assert!(
        decoder
            .step_many(&first, usize::MAX, &mut kv, &cross_k, &cross_v, 256)
            .is_err()
    );
    assert_eq!(kv.offset(), 1);
}

#[test]
fn test_cohere_asr_decoder_metal_async_overlap_early_exit_cancel_and_errors() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let (decoder, cross_k, cross_v) = build_cycling_bf16_decoder();
    let prompt = [0_u32];
    let full_expected: Vec<u32> = (1..=10).collect();

    // Sanity check: deterministic sequence is 1..=10 across all modes.
    for mode in [
        CohereDecodeMode::SequentialSync,
        CohereDecodeMode::MetalAsyncOverlap,
        CohereDecodeMode::BatchedSync,
    ] {
        let (toks, hit_eos, _) = decoder
            .greedy_decode(&prompt, 999, 10, &cross_k, &cross_v, mode, || Ok(()))
            .unwrap();
        assert!(!hit_eos);
        assert_eq!(toks, full_expected, "cycling decoder mismatch in {mode:?}");
    }

    // 1. `max_tokens == 1` (both non-EOS and immediate EOS).
    let (t1, eos1, _) = decoder
        .greedy_decode(
            &prompt,
            999,
            1,
            &cross_k,
            &cross_v,
            CohereDecodeMode::MetalAsyncOverlap,
            || Ok(()),
        )
        .unwrap();
    assert!(!eos1);
    assert_eq!(t1, vec![1]);
    let (t1_eos, hit1, _) = decoder
        .greedy_decode(
            &prompt,
            1,
            1,
            &cross_k,
            &cross_v,
            CohereDecodeMode::MetalAsyncOverlap,
            || Ok(()),
        )
        .unwrap();
    assert!(hit1);
    assert!(t1_eos.is_empty());

    // 2. EOS on `tok0` (Wave 1 in flight), Wave 1 slot 0 (Wave 2 in flight),
    //    Wave 1 slot 1 (Wave 2 in flight), and Wave 2 slot 0 (Wave 3 in flight).
    for &(eos_tok, expected_prefix) in &[
        (1_u32, &[][..]),
        (2_u32, &[1_u32][..]),
        (3_u32, &[1_u32, 2][..]),
        (4_u32, &[1_u32, 2, 3][..]),
    ] {
        let (toks, hit_eos, _) = decoder
            .greedy_decode(
                &prompt,
                eos_tok,
                10,
                &cross_k,
                &cross_v,
                CohereDecodeMode::MetalAsyncOverlap,
                || Ok(()),
            )
            .unwrap();
        assert!(hit_eos, "missed EOS for eos_tok={eos_tok}");
        assert_eq!(
            toks, expected_prefix,
            "prefix mismatch for eos_tok={eos_tok}"
        );
    }

    // 3. Cancellation mid-decode at every check_cancelled() point:
    //    - call 1: before prefill
    //    - call 2: after prefill submitted, before Wave 1
    //    - call 3: with Wave 1 in flight (loop iteration 1)
    //    - call 4: with Wave 2 in flight (loop iteration 2)
    for cancel_at in 1..=4 {
        let calls = AtomicUsize::new(0);
        let err = decoder
            .greedy_decode(
                &prompt,
                999,
                10,
                &cross_k,
                &cross_v,
                CohereDecodeMode::MetalAsyncOverlap,
                || {
                    let n = calls.fetch_add(1, Ordering::Relaxed) + 1;
                    if n >= cancel_at {
                        Err(napi::Error::from_reason(format!(
                            "cancelled at checkpoint {n}"
                        )))
                    } else {
                        Ok(())
                    }
                },
            )
            .expect_err("expected cancellation error");
        assert!(
            err.reason
                .contains(&format!("cancelled at checkpoint {cancel_at}")),
            "unexpected error for cancel_at={cancel_at}: {}",
            err.reason
        );
    }

    // 4. Native eval / async_eval errors on prefill and decode waves must propagate
    //    (never silently swallowed) and drain any other in-flight wave cleanly.
    for context in ["cohere_asr_v2_prefill", "cohere_asr_v2_decode_wave"] {
        let _fail = mlx_core::array::fail_native_call_at(context, "synthetic metal failure");
        let err = decoder
            .greedy_decode(
                &prompt,
                999,
                10,
                &cross_k,
                &cross_v,
                CohereDecodeMode::MetalAsyncOverlap,
                || Ok(()),
            )
            .expect_err("expected injected native failure to propagate");
        assert!(
            err.reason.contains("synthetic metal failure"),
            "missing injected failure detail for {context}: {}",
            err.reason
        );
    }

    // 5. After early EOS, cancellations, and injected errors, subsequent decode
    //    on the same decoder + cross-KV remains clean and bit-identical.
    let (after_toks, after_eos, _) = decoder
        .greedy_decode(
            &prompt,
            999,
            10,
            &cross_k,
            &cross_v,
            CohereDecodeMode::MetalAsyncOverlap,
            || Ok(()),
        )
        .unwrap();
    assert!(!after_eos);
    assert_eq!(after_toks, full_expected);
}
