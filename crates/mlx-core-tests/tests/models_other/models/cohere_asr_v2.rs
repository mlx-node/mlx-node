use std::path::Path;

use mlx_core::array::{DType, MxArray};
use mlx_core::models::cohere_asr_v2::alignment::{
    ctc_forced_align, is_cjk_script, nfkc_casefold, place_word_boundaries,
};
use mlx_core::models::cohere_asr_v2::audio::{
    CohereFeatureExtractor, slaney_mel_filter_bank_f64, split_audio_chunks_energy,
    symmetric_hann_window_padded,
};
use mlx_core::models::cohere_asr_v2::config::{
    CohereAsrV2Config, CohereAsrV2ProcessorConfig, SUPPORTED_LANGUAGES, TimestampMode,
    TranscriptMode, resolve_language,
};
use mlx_core::models::cohere_asr_v2::weights::{
    canonicalize_key, fold_depthwise_batchnorm, parse_quant_params, squeeze_k1_weight,
};
use mlx_core::models::cohere_asr_v2::{
    fused_add_scaled_bias_rmsnorm_for_test, stacked_gate_bias_for_test,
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

    // Assert zero GPU->CPU sync bubbles during lazy GPU feature extraction!
    mlx_core::array::host_waits::start();
    let gpu_feat = fe.extract_gpu(&audio, 0.0).unwrap();
    let waits = mlx_core::array::host_waits::take();
    assert_eq!(
        waits.len(),
        0,
        "extract_gpu must be 100% lazy with zero host waits, got: {waits:?}"
    );
    assert_eq!(gpu_feat.mel_len, n / 160);

    let (cpu_mel, cpu_len) = fe.extract_cpu(&audio, 0.0).unwrap();
    assert_eq!(cpu_len, gpu_feat.mel_len);

    let gpu_mel = gpu_feat.mel_f32.to_float32().unwrap();
    assert_eq!(gpu_mel.len(), cpu_mel.len());
    let mut max_abs = 0.0_f32;
    for (&g, &c) in gpu_mel.iter().zip(cpu_mel.iter()) {
        max_abs = max_abs.max((g - c).abs());
    }
    assert!(
        max_abs < 1e-3,
        "GPU vs CPU log-mel max abs diff too large: {max_abs}"
    );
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
    let rows = 12_i64;
    let axis = 1280_i64;
    let eps = 2.441_406_2e-10_f32;
    let res_scale = 0.5_f32;

    for dtype in [DType::Float32, DType::BFloat16] {
        let x = MxArray::random_normal(&[1, rows, axis], 0.0, 0.5, Some(dtype)).unwrap();
        let delta = MxArray::random_normal(&[1, rows, axis], 0.0, 0.5, Some(dtype)).unwrap();
        let bias = MxArray::random_normal(&[axis], 0.0, 0.1, Some(dtype)).unwrap();
        let w = MxArray::random_normal(&[axis], 1.0, 0.1, Some(dtype)).unwrap();

        let (fused_h, fused_n) =
            fused_add_scaled_bias_rmsnorm_for_test(&x, &delta, Some(&bias), &w, eps, res_scale)
                .unwrap();

        // Reference unfused
        let ref_d = delta.add(&bias).unwrap();
        let ref_s = ref_d
            .mul(
                &MxArray::from_float32(&[res_scale], &[])
                    .unwrap()
                    .astype(dtype)
                    .unwrap(),
            )
            .unwrap();
        let ref_h = x.add(&ref_s).unwrap();
        let ref_n = mlx_core::nn::rms_norm_scaled(&ref_h, &w, eps).unwrap();

        let tol = if dtype == DType::Float32 { 1e-5 } else { 2e-2 };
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
        assert!(h_diff <= tol, "h diff {h_diff} > {tol} ({dtype:?})");
        assert!(n_diff <= tol, "normed diff {n_diff} > {tol} ({dtype:?})");

        // Test stacked SwiGLU + bias & PyTorch GLU + bias
        let inter = 256_i64;
        let stacked = MxArray::random_normal(&[1, rows, inter * 2], 0.0, 0.5, Some(dtype)).unwrap();
        let gbias = MxArray::random_normal(&[inter * 2], 0.0, 0.1, Some(dtype)).unwrap();
        for is_swiglu in [true, false] {
            let fused = stacked_gate_bias_for_test(&stacked, Some(&gbias), is_swiglu).unwrap();
            let added = stacked.add(&gbias).unwrap();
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
                "stacked_gate_bias(is_swiglu={is_swiglu}, {dtype:?}) diff {diff} > {tol}"
            );
        }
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
