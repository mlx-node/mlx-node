use std::collections::HashMap;

use mlx_core::array::{
    DType, MxArray, scaled_dot_product_attention, scaled_dot_product_attention_windowed,
    set_thread_tf32,
};
use mlx_core::models::fish_audio::{
    CHUNK_FRAMES, DEFAULT_ATD_FLOOR, FishAudioEncoderConfig, FishAudioFrontendConfig,
    FishCausalAudioEncoder, FishMelExtractor, HOP_LENGTH, MelNormMode, StreamingLogMel, WIN_LENGTH,
    chunk_available_at_samples, frames_available, get_feat_extract_output_lengths, samples_needed,
};

/// Disable TF32 on Apple NAX GPUs for exact IEEE F32 parity assertions,
/// restoring thread-local default on drop (matching `qwen3_asr` tests).
struct DisableTf32Guard;

impl DisableTf32Guard {
    fn new() -> Self {
        set_thread_tf32(Some(false));
        Self
    }
}

impl Drop for DisableTf32Guard {
    fn drop(&mut self) {
        set_thread_tf32(None);
    }
}

fn deterministic_tensor(shape: &[i64], seed: u64, scale: f32) -> MxArray {
    let total: usize = shape.iter().map(|&d| d as usize).product();
    let mut state = seed | 1;
    let data: Vec<f32> = (0..total)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = ((state >> 40) as f32 / (1u64 << 23) as f32) - 1.0;
            unit * scale
        })
        .collect();
    MxArray::from_float32(&data, shape).unwrap()
}

fn deterministic_ones_perturbed(shape: &[i64], seed: u64, jitter: f32) -> MxArray {
    let total: usize = shape.iter().map(|&d| d as usize).product();
    let mut state = seed | 1;
    let data: Vec<f32> = (0..total)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = ((state >> 40) as f32 / (1u64 << 23) as f32) - 1.0;
            1.0 + unit * jitter
        })
        .collect();
    MxArray::from_float32(&data, shape).unwrap()
}

fn max_abs_diff(a: &MxArray, b: &MxArray) -> f32 {
    MxArray::eval_arrays(&[a, b]).unwrap();
    let a_vals = a.to_float32().unwrap();
    let b_vals = b.to_float32().unwrap();
    assert_eq!(a_vals.len(), b_vals.len());
    a_vals
        .iter()
        .zip(b_vals.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn build_synthetic_encoder_weights(
    cfg: &FishAudioEncoderConfig,
    prefix: &str,
    pytorch_oihw: bool,
) -> HashMap<String, MxArray> {
    let mut w = HashMap::new();
    let ds = cfg.downsample_hidden_size as i64;
    let d_model = cfg.d_model as i64;
    let ffn = cfg.encoder_ffn_dim as i64;
    let conv_in = cfg.conv_out_in_features() as i64;
    let proj_hidden = cfg.proj_hidden_size() as i64;
    let out_dim = cfg.output_dim as i64;

    let mut insert_conv = |name: &str, out_ch: i64, in_ch: i64, seed: u64| {
        // Generate in OIHW first, then transpose for OHWI so both layouts hold identical values.
        let oihw = deterministic_tensor(&[out_ch, in_ch, 3, 3], seed, 0.15);
        let weight = if pytorch_oihw {
            oihw
        } else {
            oihw.transpose(Some(&[0, 2, 3, 1])).unwrap()
        };
        // Non-zero conv bias ensures sub-100-frame tail padding boundary is exercised.
        let bias = deterministic_tensor(&[out_ch], seed + 1, 0.2);
        w.insert(format!("{prefix}{name}.weight"), weight);
        w.insert(format!("{prefix}{name}.bias"), bias);
    };

    insert_conv("conv2d1", ds, 1, 101);
    insert_conv("conv2d2", ds, ds, 201);
    insert_conv("conv2d3", ds, ds, 301);

    w.insert(
        format!("{prefix}conv_out.weight"),
        deterministic_tensor(&[d_model, conv_in], 401, 0.1),
    );

    for layer in 0..cfg.encoder_layers {
        let lp = format!("{prefix}layers.{layer}.");
        let base = 1000 + (layer as u64) * 100;
        w.insert(
            format!("{lp}self_attn_layer_norm.weight"),
            deterministic_ones_perturbed(&[d_model], base + 1, 0.1),
        );
        w.insert(
            format!("{lp}self_attn_layer_norm.bias"),
            deterministic_tensor(&[d_model], base + 2, 0.05),
        );
        for (i, proj) in ["q_proj", "k_proj", "v_proj", "out_proj"]
            .iter()
            .enumerate()
        {
            let s = base + 10 + (i as u64) * 4;
            w.insert(
                format!("{lp}self_attn.{proj}.weight"),
                deterministic_tensor(&[d_model, d_model], s, 0.12),
            );
            w.insert(
                format!("{lp}self_attn.{proj}.bias"),
                deterministic_tensor(&[d_model], s + 1, 0.05),
            );
        }
        w.insert(
            format!("{lp}final_layer_norm.weight"),
            deterministic_ones_perturbed(&[d_model], base + 40, 0.1),
        );
        w.insert(
            format!("{lp}final_layer_norm.bias"),
            deterministic_tensor(&[d_model], base + 41, 0.05),
        );
        w.insert(
            format!("{lp}fc1.weight"),
            deterministic_tensor(&[ffn, d_model], base + 50, 0.1),
        );
        w.insert(
            format!("{lp}fc1.bias"),
            deterministic_tensor(&[ffn], base + 51, 0.05),
        );
        w.insert(
            format!("{lp}fc2.weight"),
            deterministic_tensor(&[d_model, ffn], base + 60, 0.1),
        );
        w.insert(
            format!("{lp}fc2.bias"),
            deterministic_tensor(&[d_model], base + 61, 0.05),
        );
    }

    w.insert(
        format!("{prefix}ln_post.weight"),
        deterministic_ones_perturbed(&[d_model], 9001, 0.1),
    );
    w.insert(
        format!("{prefix}ln_post.bias"),
        deterministic_tensor(&[d_model], 9002, 0.05),
    );
    w.insert(
        format!("{prefix}proj1.weight"),
        deterministic_tensor(&[proj_hidden, d_model], 9010, 0.1),
    );
    w.insert(
        format!("{prefix}proj1.bias"),
        deterministic_tensor(&[proj_hidden], 9011, 0.05),
    );
    w.insert(
        format!("{prefix}proj2.weight"),
        deterministic_tensor(&[out_dim, proj_hidden], 9020, 0.1),
    );
    w.insert(
        format!("{prefix}proj2.bias"),
        deterministic_tensor(&[out_dim], 9021, 0.05),
    );

    w
}

/// Direct f64 CPU port of `_slaney_mel_fbanks_pure` + `torch.hann_window` + `center=False` DFT
/// from `audio_mel.py`, used to verify the GPU pipeline's exact formula.
fn reference_cpu_raw_log10_frame(pcm_frame: &[f32]) -> Vec<f32> {
    let n_fft = 400usize;
    let n_freqs = n_fft / 2 + 1;
    let n_mels = 128usize;
    let sr = 16_000.0_f64;
    assert_eq!(pcm_frame.len(), n_fft);

    // Periodic Hann window + exact DFT power spectrum.
    let windowed: Vec<f64> = pcm_frame
        .iter()
        .enumerate()
        .map(|(k, &s)| {
            let w = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * k as f64 / n_fft as f64).cos());
            s as f64 * w
        })
        .collect();
    let mut power = vec![0.0_f64; n_freqs];
    for (bin, slot) in power.iter_mut().enumerate() {
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        let step = -2.0 * std::f64::consts::PI * (bin as f64) / (n_fft as f64);
        for (n, &x) in windowed.iter().enumerate() {
            let angle = step * (n as f64);
            re += x * angle.cos();
            im += x * angle.sin();
        }
        *slot = re * re + im * im;
    }

    // Slaney mel filterbank matching `_slaney_mel_fbanks_pure`.
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1_000.0_f64;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4_f64.ln() / 27.0;
    let hz_to_mel = |f: f64| {
        if f >= min_log_hz {
            min_log_mel + (f / min_log_hz).ln() / logstep
        } else {
            f / f_sp
        }
    };
    let mel_lo = hz_to_mel(0.0);
    let mel_hi = hz_to_mel(8_000.0);
    let f_pts: Vec<f64> = (0..n_mels + 2)
        .map(|i| {
            let m = mel_lo + (mel_hi - mel_lo) * (i as f64) / ((n_mels + 1) as f64);
            if m >= min_log_mel {
                min_log_hz * (logstep * (m - min_log_mel)).exp()
            } else {
                f_sp * m
            }
        })
        .collect();

    let mut out = vec![0.0_f32; n_mels];
    for m in 0..n_mels {
        let left = f_pts[m];
        let center = f_pts[m + 1];
        let right = f_pts[m + 2];
        let enorm = 2.0 / (right - left);
        let mut acc = 0.0_f64;
        for (f_idx, &p) in power.iter().enumerate() {
            let freq = (f_idx as f64) * (sr / 2.0) / ((n_freqs - 1) as f64);
            let down = (freq - left) / (center - left);
            let up = (right - freq) / (right - center);
            let weight = down.min(up).max(0.0) * enorm;
            acc += weight * p;
        }
        out[m] = acc.max(1e-10).log10() as f32;
    }
    out
}

#[test]
fn test_feat_extract_output_lengths_and_streaming_clock_helpers() {
    let expected = [
        (0usize, 0usize),
        (1, 1),
        (8, 1),
        (9, 2),
        (96, 12),
        (97, 13),
        (98, 13),
        (99, 13),
        (100, 13),
        (101, 14),
        (198, 26),
        (300, 39),
        (350, 46),
    ];
    for (frames, tokens) in expected {
        assert_eq!(
            get_feat_extract_output_lengths(frames),
            tokens,
            "frames={frames}"
        );
    }

    assert_eq!(frames_available(0, WIN_LENGTH, HOP_LENGTH), 0);
    assert_eq!(frames_available(399, WIN_LENGTH, HOP_LENGTH), 0);
    assert_eq!(frames_available(400, WIN_LENGTH, HOP_LENGTH), 1);
    assert_eq!(frames_available(559, WIN_LENGTH, HOP_LENGTH), 1);
    assert_eq!(frames_available(560, WIN_LENGTH, HOP_LENGTH), 2);
    assert_eq!(frames_available(16_000, WIN_LENGTH, HOP_LENGTH), 98);
    assert_eq!(frames_available(16_240, WIN_LENGTH, HOP_LENGTH), 100);

    assert_eq!(samples_needed(0, WIN_LENGTH, HOP_LENGTH), 0);
    assert_eq!(samples_needed(1, WIN_LENGTH, HOP_LENGTH), 400);
    assert_eq!(samples_needed(32, WIN_LENGTH, HOP_LENGTH), 5_360);
    assert_eq!(samples_needed(100, WIN_LENGTH, HOP_LENGTH), 16_240);

    for n_frames in [1usize, 2, 32, 64, 100, 300] {
        let needed = samples_needed(n_frames, WIN_LENGTH, HOP_LENGTH);
        assert_eq!(frames_available(needed, WIN_LENGTH, HOP_LENGTH), n_frames);
        assert_eq!(
            frames_available(needed - 1, WIN_LENGTH, HOP_LENGTH),
            n_frames - 1
        );
    }

    assert_eq!(chunk_available_at_samples(0), 5_360);
    assert_eq!(chunk_available_at_samples(1), 10_480);
    assert_eq!(chunk_available_at_samples(2), 15_600);
}

#[test]
fn test_config_deserialization_and_validation() {
    // ATD mel_calibration.json schema (`center` alias + fixed `floor`).
    let atd_mel_json = r#"{
        "sample_rate": 16000,
        "n_fft": 400,
        "win_length": 400,
        "hop_length": 160,
        "n_mels": 128,
        "f_min": 0.0,
        "f_max": 8000.0,
        "center": false,
        "floor": -6.558402478694916,
        "norm_offset": 4.0,
        "norm_scale": 4.0
    }"#;
    let atd_cfg: FishAudioFrontendConfig = serde_json::from_str(atd_mel_json).unwrap();
    atd_cfg.validate().unwrap();
    assert!(!atd_cfg.mel_center);
    assert_eq!(atd_cfg.floor, Some(DEFAULT_ATD_FLOOR));
    assert_eq!(atd_cfg.pad_multiple, 640);

    // Thinker fish_audio_frontend schema (`mel_center`, no `floor`).
    let thinker_mel_json = r#"{
        "sample_rate": 16000,
        "n_fft": 400,
        "win_length": 400,
        "hop_length": 160,
        "n_mels": 128,
        "pad_multiple": 640,
        "mel_center": false
    }"#;
    let thinker_cfg: FishAudioFrontendConfig = serde_json::from_str(thinker_mel_json).unwrap();
    thinker_cfg.validate().unwrap();
    assert_eq!(thinker_cfg.floor, None);
    assert_eq!(thinker_cfg.f_max, 8_000.0);

    let mut invalid_mel = thinker_cfg.clone();
    invalid_mel.mel_center = true;
    assert!(invalid_mel.validate().is_err());

    // ATD audio_encoder_config (`conv_block_limit` alias, `output_dim = 2560`).
    let atd_enc_json = r#"{
        "model_type": "fish_atd_audio_encoder",
        "num_mel_bins": 128,
        "d_model": 1280,
        "encoder_layers": 32,
        "encoder_attention_heads": 20,
        "encoder_ffn_dim": 5120,
        "output_dim": 2560,
        "downsample_hidden_size": 480,
        "max_source_positions": 32000,
        "n_window": 50,
        "n_window_infer": 800,
        "conv_block_limit": 256,
        "pe_mode": "rope",
        "rope_base": 10000.0,
        "attention_segment_mode": "sample",
        "attention_window_size": [255, 0],
        "first_layer_attention_window_size": [15, 0],
        "proj_hidden_dim": 1280
    }"#;
    let atd_enc: FishAudioEncoderConfig = serde_json::from_str(atd_enc_json).unwrap();
    atd_enc.validate().unwrap();
    assert_eq!(atd_enc.conv_chunksize, 256);
    assert_eq!(atd_enc.output_dim, 2560);
    assert_eq!(atd_enc.conv_out_in_features(), 480 * 16);
    assert_eq!(atd_enc.window_for_layer(0), Some((15, 0)));
    assert_eq!(atd_enc.window_for_layer(1), Some((255, 0)));

    // Thinker defaults + `[-1, -1]` -> `None`.
    let thinker_enc: FishAudioEncoderConfig = serde_json::from_str("{}").unwrap();
    thinker_enc.validate().unwrap();
    assert_eq!(thinker_enc.output_dim, 2048);
    assert_eq!(thinker_enc.window_for_layer(0), Some((255, 0)));

    let full_attn: FishAudioEncoderConfig =
        serde_json::from_str(r#"{"attention_window_size": [-1, -1]}"#).unwrap();
    full_attn.validate().unwrap();
    assert_eq!(full_attn.window_for_layer(0), None);
}

#[test]
fn test_mel_extractor_matches_cpu_slaney_reference() {
    let _tf32 = DisableTf32Guard::new();
    let extractor = FishMelExtractor::new(FishAudioFrontendConfig::atd_default()).unwrap();

    // Broadband + tonal waveform spanning 4 frames (880 samples).
    let mut state = 0xCAFE_BABEu64;
    let pcm: Vec<f32> = (0..880)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let noise = ((state >> 40) as f32 / (1u64 << 23) as f32) - 1.0;
            let t = i as f32 / 16_000.0;
            0.15 * noise + 0.35 * (2.0 * std::f32::consts::PI * 520.0 * t).sin()
        })
        .collect();

    let gpu_raw = extractor.extract_raw_log10(&pcm).unwrap();
    assert_eq!(gpu_raw.shape().unwrap().as_ref(), &[128, 4]);
    let gpu_vals = gpu_raw.to_float32().unwrap();

    for frame in 0..4usize {
        let start = frame * HOP_LENGTH;
        let cpu_frame = reference_cpu_raw_log10_frame(&pcm[start..start + WIN_LENGTH]);
        for (mel_idx, &want) in cpu_frame.iter().enumerate() {
            let got = gpu_vals[mel_idx * 4 + frame];
            assert!(
                (got - want).abs() < 2e-4,
                "frame={frame} mel={mel_idx}: gpu={got} cpu={want}"
            );
        }
    }
}

#[test]
fn test_streaming_log_mel_parity_and_history_window() {
    let _tf32 = DisableTf32Guard::new();
    let cfg = FishAudioFrontendConfig::atd_default();
    let extractor = FishMelExtractor::new(cfg.clone()).unwrap();

    // ~2.5 s broadband + tonal 16 kHz waveform.
    let total_samples = 40_000usize;
    let mut state = 0x1234_5678u64;
    let pcm: Vec<f32> = (0..total_samples)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let noise = ((state >> 40) as f32 / (1u64 << 23) as f32) - 1.0;
            let t = i as f32 / 16_000.0;
            0.15 * noise
                + 0.35 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                + 0.2 * (2.0 * std::f32::consts::PI * 1_230.0 * t).cos()
        })
        .collect();

    // Whole-clip raw log10 reference.
    let whole_raw = extractor.extract_raw_log10(&pcm).unwrap();
    let expected_frames = frames_available(total_samples, WIN_LENGTH, HOP_LENGTH);
    assert_eq!(
        whole_raw.shape().unwrap().as_ref(),
        &[128, expected_frames as i64]
    );

    // Short clip < win_length produces 0 frames.
    let empty_raw = extractor.extract_raw_log10(&pcm[..399]).unwrap();
    assert_eq!(empty_raw.shape().unwrap().as_ref(), &[128, 0]);

    // 1. Exact ATD 320 ms (32-frame) streaming cadence matches whole-clip bit-tightly (< 1e-5).
    let mut atd_stream = StreamingLogMel::new(cfg.clone()).unwrap();
    atd_stream.append(&pcm[..5_360]).unwrap();
    let mut p = 5_360;
    while p < total_samples {
        let e = (p + 5_120).min(total_samples);
        atd_stream.append(&pcm[p..e]).unwrap();
        p = e;
    }
    let atd_raw = atd_stream.raw_log10(0, expected_frames).unwrap();
    let atd_diff = max_abs_diff(&whole_raw, &atd_raw);
    assert!(
        atd_diff < 1e-5,
        "ATD 32-frame streaming cadence diverged from whole-clip by {atd_diff}"
    );

    // 2. Arbitrary irregular chunk sizes crossing frame and overhang boundaries.
    let mut streamer = StreamingLogMel::new(cfg.clone()).unwrap();
    let chunk_sizes = [100, 299, 1, 17, 159, 4_783, 1, 5_120, 333, 16_240, 2_000];
    let mut pos = 0usize;
    let mut idx = 0usize;
    while pos < total_samples {
        let step = chunk_sizes[idx % chunk_sizes.len()].min(total_samples - pos);
        let prev = streamer.frames_final();
        let added = streamer.append(&pcm[pos..pos + step]).unwrap();
        assert_eq!(streamer.frames_final(), prev + added);
        pos += step;
        idx += 1;
        assert_eq!(streamer.samples_seen(), pos);

        // Before chunk 0 reaches 5360 samples, history_window(0, ..) must return None.
        if pos < chunk_available_at_samples(0) {
            assert!(streamer.history_window(0, 300, 0).unwrap().is_none());
        }
    }

    assert_eq!(streamer.frames_final(), expected_frames);
    assert_eq!(streamer.chunks_final(), expected_frames / CHUNK_FRAMES);

    let streamed_raw = streamer.raw_log10(0, expected_frames).unwrap();
    let whole_norm = extractor
        .normalize_log10(&whole_raw, MelNormMode::atd_default())
        .unwrap();
    let streamed_norm = extractor
        .normalize_log10(&streamed_raw, MelNormMode::atd_default())
        .unwrap();
    // MLX Metal rfft pairs adjacent rows into complex FFTs, so odd vs even batching
    // differs at fp32 FFT cancellation precision (~1e-4 in log10 / ~2e-5 normalized).
    let norm_diff = max_abs_diff(&whole_norm, &streamed_norm);
    assert!(
        norm_diff < 2e-4,
        "Irregular StreamingLogMel normalized output diverged by {norm_diff}"
    );

    // Check history_window left zero-padding for chunk 0 (32 real frames, 268 leading zeros).
    let win0 = streamer.history_window(0, 300, 0).unwrap().unwrap();
    assert_eq!(win0.shape().unwrap().as_ref(), &[128, 300]);
    let pad_part = win0.slice_axis(1, 0, 268).unwrap();
    let zeros = MxArray::zeros(&[128, 268], Some(DType::Float32)).unwrap();
    assert_eq!(max_abs_diff(&pad_part, &zeros), 0.0);

    let real_part = win0.slice_axis(1, 268, 300).unwrap();
    let ref_slice = whole_raw.slice_axis(1, 0, 32).unwrap();
    let ref_norm = extractor
        .normalize_log10(&ref_slice, MelNormMode::atd_default())
        .unwrap();
    assert!(max_abs_diff(&real_part, &ref_norm) < 2e-4);

    // Check history_window with non-zero start_frame and discard_before.
    streamer.discard_before(64);
    assert_eq!(streamer.frame_offset(), 64);
    assert!(streamer.raw_log10(0, 64).is_err());
    let win3 = streamer.history_window(3, 300, 64).unwrap().unwrap();
    assert_eq!(win3.shape().unwrap().as_ref(), &[128, 300]);
    // Chunk 3 covers [0..128); start_frame=64 -> 64 real frames [64..128), 236 left zeros.
    let pad3 = win3.slice_axis(1, 0, 236).unwrap();
    let zeros3 = MxArray::zeros(&[128, 236], Some(DType::Float32)).unwrap();
    assert_eq!(max_abs_diff(&pad3, &zeros3), 0.0);
    let real3 = win3.slice_axis(1, 236, 300).unwrap();
    let ref_norm3 = extractor
        .normalize_log10(
            &whole_raw.slice_axis(1, 64, 128).unwrap(),
            MelNormMode::atd_default(),
        )
        .unwrap();
    assert!(max_abs_diff(&real3, &ref_norm3) < 2e-4);

    // Check extract_clip (drop_last_frame = true -> 97 frames for 1.0 s) and extract_streaming_block.
    let clip_drop = extractor
        .extract_clip(&pcm[..16_000], MelNormMode::thinker_default(), true)
        .unwrap();
    assert_eq!(clip_drop.shape().unwrap().as_ref(), &[128, 97]);
    let clip_keep = extractor
        .extract_clip(&pcm[..16_000], MelNormMode::thinker_default(), false)
        .unwrap();
    assert_eq!(clip_keep.shape().unwrap().as_ref(), &[128, 98]);
    let empty_clip = extractor
        .extract_clip(&[], MelNormMode::thinker_default(), false)
        .unwrap();
    assert_eq!(empty_clip.shape().unwrap().as_ref(), &[128, 2]);
    let streaming_100 = extractor
        .extract_streaming_block(&pcm[..16_240], MelNormMode::atd_default())
        .unwrap();
    assert_eq!(streaming_100.shape().unwrap().as_ref(), &[128, 100]);
    let ref_100 = extractor
        .normalize_log10(
            &whole_raw.slice_axis(1, 0, 100).unwrap(),
            MelNormMode::atd_default(),
        )
        .unwrap();
    assert!(max_abs_diff(&streaming_100, &ref_100) < 1e-5);

    // Reset clears all state and replays identically.
    streamer.reset();
    assert_eq!(streamer.frames_final(), 0);
    assert_eq!(streamer.samples_seen(), 0);
    assert_eq!(streamer.frame_offset(), 0);
    streamer.append(&pcm[..5_360]).unwrap();
    let win0_replay = streamer.history_window(0, 300, 0).unwrap().unwrap();
    assert!(max_abs_diff(&win0, &win0_replay) < 2e-4);
}

#[test]
fn test_causal_audio_encoder_streaming_parity_and_advance_cache_false() {
    let _tf32 = DisableTf32Guard::new();
    let cfg = FishAudioEncoderConfig {
        num_mel_bins: 16,
        d_model: 32,
        encoder_layers: 3,
        encoder_attention_heads: 4,
        encoder_ffn_dim: 64,
        output_dim: 24,
        downsample_hidden_size: 8,
        max_source_positions: 256,
        n_window: 50,
        n_window_infer: 800,
        conv_chunksize: 2,
        scale_embedding: false,
        pe_mode: "rope".to_owned(),
        rope_base: 10_000.0,
        attention_segment_mode: "sample".to_owned(),
        attention_window_size: Some([4, 0]),
        first_layer_attention_window_size: None,
        proj_hidden_dim: Some(40),
    };

    // Load from PyTorch OIHW Conv2d weights under "audio_encoder." prefix.
    let weights_oihw = build_synthetic_encoder_weights(&cfg, "audio_encoder.", true);
    let encoder =
        FishCausalAudioEncoder::from_weights(cfg.clone(), &weights_oihw, "audio_encoder.").unwrap();

    // Load identical weights in MLX OHWI layout under empty prefix and confirm bit-level parity.
    let weights_ohwi = build_synthetic_encoder_weights(&cfg, "", false);
    let encoder_ohwi =
        FishCausalAudioEncoder::from_weights(cfg.clone(), &weights_ohwi, "").unwrap();

    // 250 frames -> blocks [100, 100, 50] -> 13 + 13 + 7 = 33 tokens (crosses window_left = 4).
    let mel = deterministic_tensor(&[16, 250], 777, 0.5);
    let offline = encoder.forward(&mel).unwrap();
    let offline_ohwi = encoder_ohwi.forward(&mel).unwrap();
    assert_eq!(offline.shape().unwrap().as_ref(), &[33, 24]);
    assert!(
        max_abs_diff(&offline, &offline_ohwi) < 1e-6,
        "OIHW auto-transpose did not match MLX OHWI weights"
    );

    // Stream blocks [0..100), [100..200), [200..250).
    let block0 = mel.slice_axis(1, 0, 100).unwrap();
    let block1 = mel.slice_axis(1, 100, 200).unwrap();
    let block2 = mel.slice_axis(1, 200, 250).unwrap();

    let mut cache = encoder.create_streaming_cache();
    assert_eq!(cache.position(), 0);
    assert_eq!(cache.max_window(), 4);

    let out0 = encoder
        .forward_streaming(&block0, &mut cache, true)
        .unwrap();
    assert_eq!(out0.shape().unwrap().as_ref(), &[13, 24]);
    assert_eq!(cache.position(), 13);
    for layer_idx in 0..cfg.encoder_layers {
        assert_eq!(cache.valid_len(layer_idx).unwrap(), 4);
    }

    let out1 = encoder
        .forward_streaming(&block1, &mut cache, true)
        .unwrap();
    assert_eq!(out1.shape().unwrap().as_ref(), &[13, 24]);
    assert_eq!(cache.position(), 26);

    // Speculative tail with `advance_cache = false`: must match offline tail AND leave cache untouched.
    let spec_out2 = encoder
        .forward_streaming(&block2, &mut cache, false)
        .unwrap();
    assert_eq!(spec_out2.shape().unwrap().as_ref(), &[7, 24]);
    assert_eq!(cache.position(), 26);
    for layer_idx in 0..cfg.encoder_layers {
        assert_eq!(cache.valid_len(layer_idx).unwrap(), 4);
    }

    // Committing the tail afterwards must reproduce `spec_out2` and advance cache to 33.
    let out2 = encoder
        .forward_streaming(&block2, &mut cache, true)
        .unwrap();
    assert_eq!(out2.shape().unwrap().as_ref(), &[7, 24]);
    assert_eq!(cache.position(), 33);
    assert!(max_abs_diff(&spec_out2, &out2) < 1e-6);

    let streamed = MxArray::concatenate_many(vec![&out0, &out1, &out2], Some(0)).unwrap();
    assert_eq!(streamed.shape().unwrap().as_ref(), &[33, 24]);

    let diff = max_abs_diff(&offline, &streamed);
    assert!(
        diff < 1e-5,
        "Streaming [100, 100, 50] diverged from offline forward(250) by {diff}"
    );

    // Cache reset restores position 0 and replays chunk 0 identically.
    cache.reset();
    assert_eq!(cache.position(), 0);
    assert_eq!(cache.valid_len(0).unwrap(), 0);
    let out0_replay = encoder
        .forward_streaming(&block0, &mut cache, true)
        .unwrap();
    assert!(max_abs_diff(&out0, &out0_replay) < 1e-6);
}

#[test]
fn test_causal_audio_encoder_per_layer_window_override_and_short_clip() {
    let _tf32 = DisableTf32Guard::new();
    let cfg = FishAudioEncoderConfig {
        num_mel_bins: 16,
        d_model: 32,
        encoder_layers: 2,
        encoder_attention_heads: 4,
        encoder_ffn_dim: 64,
        output_dim: 16,
        downsample_hidden_size: 8,
        max_source_positions: 256,
        n_window: 50,
        n_window_infer: 800,
        conv_chunksize: 4,
        scale_embedding: false,
        pe_mode: "rope".to_owned(),
        rope_base: 10_000.0,
        attention_segment_mode: "sample".to_owned(),
        attention_window_size: Some([6, 0]),
        first_layer_attention_window_size: Some([2, 0]),
        proj_hidden_dim: None,
    };
    let weights = build_synthetic_encoder_weights(&cfg, "", true);
    let encoder = FishCausalAudioEncoder::from_weights(cfg, &weights, "").unwrap();

    // Short clip (< 100 frames) offline == streaming from position 0 (`pad_width = 50`).
    let short_mel = deterministic_tensor(&[16, 50], 888, 0.4);
    let short_offline = encoder.forward(&short_mel).unwrap();
    let mut short_cache = encoder.create_streaming_cache();
    let short_stream = encoder
        .forward_streaming(&short_mel, &mut short_cache, true)
        .unwrap();
    assert_eq!(short_offline.shape().unwrap().as_ref(), &[7, 16]);
    assert!(max_abs_diff(&short_offline, &short_stream) < 1e-5);
    assert_eq!(short_cache.valid_len(0).unwrap(), 2);
    assert_eq!(short_cache.valid_len(1).unwrap(), 6);

    // Mixed per-layer windows across 250 frames ([100, 100, 50]).
    let mel = deterministic_tensor(&[16, 250], 999, 0.4);
    let offline = encoder.forward(&mel).unwrap();
    let mut cache = encoder.create_streaming_cache();
    let o0 = encoder
        .forward_streaming(&mel.slice_axis(1, 0, 100).unwrap(), &mut cache, true)
        .unwrap();
    let o1 = encoder
        .forward_streaming(&mel.slice_axis(1, 100, 200).unwrap(), &mut cache, true)
        .unwrap();
    let o2 = encoder
        .forward_streaming(&mel.slice_axis(1, 200, 250).unwrap(), &mut cache, true)
        .unwrap();
    let streamed = MxArray::concatenate_many(vec![&o0, &o1, &o2], Some(0)).unwrap();
    assert!(max_abs_diff(&offline, &streamed) < 1e-5);
}

#[test]
fn test_causal_audio_encoder_uses_interleaved_traditional_rope() {
    let _tf32 = DisableTf32Guard::new();
    // 1-layer, 1-head, d_model=4 encoder verifying interleaved (traditional=true) RoPE
    // against a direct Rust port of `audio_encoder_fish_atd.py::apply_rotary_emb`.
    let cfg = FishAudioEncoderConfig {
        num_mel_bins: 8,
        d_model: 4,
        encoder_layers: 1,
        encoder_attention_heads: 1,
        encoder_ffn_dim: 4,
        output_dim: 4,
        downsample_hidden_size: 1,
        max_source_positions: 64,
        n_window: 50,
        n_window_infer: 800,
        conv_chunksize: 4,
        scale_embedding: false,
        pe_mode: "rope".to_owned(),
        rope_base: 10_000.0,
        attention_segment_mode: "sample".to_owned(),
        attention_window_size: Some([255, 0]),
        first_layer_attention_window_size: None,
        proj_hidden_dim: None,
    };

    let eye4 = MxArray::from_float32(
        &[
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ],
        &[4, 4],
    )
    .unwrap();
    let zeros4 = MxArray::zeros(&[4], Some(DType::Float32)).unwrap();
    let ones4 = MxArray::ones(&[4], Some(DType::Float32)).unwrap();
    let zeros4x4 = MxArray::zeros(&[4, 4], Some(DType::Float32)).unwrap();

    // Pass through distinct per-token stem vectors via conv2d1..3 center tap = 1.
    let mut center_tap = vec![0.0_f32; 9];
    center_tap[4] = 1.0;
    let conv_w = MxArray::from_float32(&center_tap, &[1, 3, 3, 1]).unwrap();
    let conv_b = MxArray::zeros(&[1], Some(DType::Float32)).unwrap();
    let conv_out_w = MxArray::from_float32(&[1.0, -0.5, 0.25, 2.0], &[4, 1]).unwrap();

    let mut w = HashMap::new();
    for name in ["conv2d1", "conv2d2", "conv2d3"] {
        w.insert(format!("{name}.weight"), conv_w.clone());
        w.insert(format!("{name}.bias"), conv_b.clone());
    }
    w.insert("conv_out.weight".to_owned(), conv_out_w);
    w.insert(
        "layers.0.self_attn_layer_norm.weight".to_owned(),
        ones4.clone(),
    );
    w.insert(
        "layers.0.self_attn_layer_norm.bias".to_owned(),
        zeros4.clone(),
    );
    // Distinct q_proj/k_proj/v_proj weights so interleaved vs split-half RoPE diverge strongly.
    let q_w = MxArray::from_float32(
        &[
            1.0, 0.4, -0.3, 0.2, //
            -0.5, 0.9, 0.6, -0.1, //
            0.3, -0.7, 1.1, 0.5, //
            0.2, 0.6, -0.4, 0.8,
        ],
        &[4, 4],
    )
    .unwrap();
    let k_w = MxArray::from_float32(
        &[
            0.8, -0.2, 0.5, -0.6, //
            0.4, 1.0, -0.3, 0.7, //
            -0.6, 0.3, 0.9, 0.1, //
            0.5, -0.4, 0.2, 1.1,
        ],
        &[4, 4],
    )
    .unwrap();
    let v_w = MxArray::from_float32(
        &[
            1.0, 0.0, 0.2, -0.3, //
            0.0, 1.0, -0.1, 0.4, //
            0.3, -0.2, 1.0, 0.0, //
            -0.2, 0.5, 0.0, 1.0,
        ],
        &[4, 4],
    )
    .unwrap();
    w.insert("layers.0.self_attn.q_proj.weight".to_owned(), q_w.clone());
    w.insert("layers.0.self_attn.q_proj.bias".to_owned(), zeros4.clone());
    w.insert("layers.0.self_attn.k_proj.weight".to_owned(), k_w.clone());
    w.insert("layers.0.self_attn.k_proj.bias".to_owned(), zeros4.clone());
    w.insert("layers.0.self_attn.v_proj.weight".to_owned(), v_w.clone());
    w.insert("layers.0.self_attn.v_proj.bias".to_owned(), zeros4.clone());
    w.insert(
        "layers.0.self_attn.out_proj.weight".to_owned(),
        eye4.clone(),
    );
    w.insert(
        "layers.0.self_attn.out_proj.bias".to_owned(),
        zeros4.clone(),
    );
    w.insert("layers.0.final_layer_norm.weight".to_owned(), ones4.clone());
    w.insert("layers.0.final_layer_norm.bias".to_owned(), zeros4.clone());
    // Zero FFN so output reflects attention + RoPE cleanly.
    w.insert("layers.0.fc1.weight".to_owned(), zeros4x4.clone());
    w.insert("layers.0.fc1.bias".to_owned(), zeros4.clone());
    w.insert("layers.0.fc2.weight".to_owned(), zeros4x4.clone());
    w.insert("layers.0.fc2.bias".to_owned(), zeros4.clone());
    w.insert("ln_post.weight".to_owned(), ones4.clone());
    w.insert("ln_post.bias".to_owned(), zeros4.clone());
    w.insert("proj1.weight".to_owned(), eye4.clone());
    w.insert("proj1.bias".to_owned(), zeros4.clone());
    w.insert("proj2.weight".to_owned(), eye4);
    w.insert("proj2.bias".to_owned(), zeros4);

    let encoder = FishCausalAudioEncoder::from_weights(cfg.clone(), &w, "").unwrap();
    // 16 frames -> 2 tokens (positions 0 and 1).
    let mel = deterministic_tensor(&[8, 16], 42, 1.2);
    let actual = encoder.forward(&mel).unwrap();
    assert_eq!(actual.shape().unwrap().as_ref(), &[2, 4]);

    // Build exact 0-layer stem output to feed our hand-written interleaved RoPE reference.
    let mut cfg0 = cfg;
    cfg0.encoder_layers = 0;
    let mut w0 = w.clone();
    w0.insert("ln_post.weight".to_owned(), ones4);
    // Extract raw stem via conv2d1..3 + conv_out directly.
    let enc0 = FishCausalAudioEncoder::from_weights(cfg0, &w0, "").unwrap();
    // Note: enc0 applies ln_post -> gelu(eye) -> eye; compute exact stem manually instead
    // by testing RoPE directly via a 0-bias identity conv: here compare against exact formula.
    let _ = enc0;

    // Manually compute the conv stem output: [1, 8, 16, 1] through 3x center-tap conv+gelu.
    let gelu = |x: f64| 0.5 * x * (1.0 + libm_erf(x / std::f64::consts::SQRT_2));
    let mel_vals = mel.to_float32().unwrap();
    // Stride-2 center-tap 3x3 with padding=1 samples even indices (0, 8) along time and 0 along freq.
    let mut stem = [[0.0_f64; 4]; 2];
    let conv_out_vals = [1.0_f64, -0.5, 0.25, 2.0];
    for t in 0..2usize {
        let raw = mel_vals[t * 8] as f64;
        let s = gelu(gelu(gelu(raw)));
        for c in 0..4 {
            stem[t][c] = s * conv_out_vals[c];
        }
    }

    let ln = |x: [f64; 4]| -> [f64; 4] {
        let mean = (x[0] + x[1] + x[2] + x[3]) / 4.0;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / 4.0;
        let inv = 1.0 / (var + 1e-5).sqrt();
        [
            (x[0] - mean) * inv,
            (x[1] - mean) * inv,
            (x[2] - mean) * inv,
            (x[3] - mean) * inv,
        ]
    };
    let matvec = |mat: &[f32], x: [f64; 4]| -> [f64; 4] {
        let mut out = [0.0_f64; 4];
        for r in 0..4 {
            for c in 0..4 {
                out[r] += mat[r * 4 + c] as f64 * x[c];
            }
        }
        out
    };
    let rope_interleaved = |x: [f64; 4], pos: usize| -> [f64; 4] {
        let p = pos as f64;
        let f0 = 1.0_f64;
        let f1 = 10_000.0_f64.powf(-2.0 / 4.0);
        let (s0, c0) = (p * f0).sin_cos();
        let (s1, c1) = (p * f1).sin_cos();
        [
            x[0] * c0 - x[1] * s0,
            x[1] * c0 + x[0] * s0,
            x[2] * c1 - x[3] * s1,
            x[3] * c1 + x[2] * s1,
        ]
    };

    let q_mat = q_w.to_float32().unwrap();
    let k_mat = k_w.to_float32().unwrap();
    let v_mat = v_w.to_float32().unwrap();
    let n0 = ln(stem[0]);
    let n1 = ln(stem[1]);
    let q0 = rope_interleaved(matvec(&q_mat, n0), 0);
    let q1 = rope_interleaved(matvec(&q_mat, n1), 1);
    let k0 = rope_interleaved(matvec(&k_mat, n0), 0);
    let k1 = rope_interleaved(matvec(&k_mat, n1), 1);
    let v0 = matvec(&v_mat, n0);
    let v1 = matvec(&v_mat, n1);

    let dot = |a: [f64; 4], b: [f64; 4]| (0..4).map(|i| a[i] * b[i]).sum::<f64>();
    let scale = 0.5_f64; // 1 / sqrt(4)
    let _ = q0;
    // Causal token 0 attends only to token 0 -> v0; token 1 attends to (0, 1).
    let s10 = dot(q1, k0) * scale;
    let s11 = dot(q1, k1) * scale;
    let m = s10.max(s11);
    let e0 = (s10 - m).exp();
    let e1 = (s11 - m).exp();
    let w0_attn = e0 / (e0 + e1);
    let w1_attn = e1 / (e0 + e1);

    let mut expected = Vec::with_capacity(8);
    for (t, attn_out) in [
        v0,
        [
            w0_attn * v0[0] + w1_attn * v1[0],
            w0_attn * v0[1] + w1_attn * v1[1],
            w0_attn * v0[2] + w1_attn * v1[2],
            w0_attn * v0[3] + w1_attn * v1[3],
        ],
    ]
    .iter()
    .enumerate()
    {
        let h = [
            stem[t][0] + attn_out[0],
            stem[t][1] + attn_out[1],
            stem[t][2] + attn_out[2],
            stem[t][3] + attn_out[3],
        ];
        let post = ln(h);
        for c in 0..4 {
            expected.push(gelu(post[c]) as f32);
        }
    }

    let expected_arr = MxArray::from_float32(&expected, &[2, 4]).unwrap();
    let diff = max_abs_diff(&actual, &expected_arr);
    assert!(
        diff < 1e-4,
        "Encoder output diverged from interleaved (traditional=true) RoPE reference by {diff}"
    );
}

/// Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7) for test reference.
fn libm_erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

#[test]
fn test_causal_audio_encoder_forward_slice_tail_parity() {
    let _tf32 = DisableTf32Guard::new();

    // 1. ATD-like wide causal window ([255, 0]) over 300 mel frames -> 39 tokens, slicing [35..39).
    let cfg_wide = FishAudioEncoderConfig {
        num_mel_bins: 16,
        d_model: 32,
        encoder_layers: 3,
        encoder_attention_heads: 4,
        encoder_ffn_dim: 64,
        output_dim: 24,
        downsample_hidden_size: 8,
        max_source_positions: 256,
        n_window: 50,
        n_window_infer: 800,
        conv_chunksize: 4,
        scale_embedding: false,
        pe_mode: "rope".to_owned(),
        rope_base: 10_000.0,
        attention_segment_mode: "sample".to_owned(),
        attention_window_size: Some([255, 0]),
        first_layer_attention_window_size: None,
        proj_hidden_dim: Some(40),
    };
    let weights_wide = build_synthetic_encoder_weights(&cfg_wide, "", true);
    let enc_wide = FishCausalAudioEncoder::from_weights(cfg_wide, &weights_wide, "").unwrap();

    let mel = deterministic_tensor(&[16, 300], 31415, 0.5);
    let full = enc_wide.forward(&mel).unwrap();
    assert_eq!(full.shape().unwrap().as_ref(), &[39, 24]);

    // ATD tail slice [35..39), mid-sequence slice [10..14), single-token tail [38..39), full [0..39).
    for (start, end) in [(35usize, 39usize), (10, 14), (38, 39), (0, 39)] {
        let tail = enc_wide.forward_slice_tail(&mel, start, end).unwrap();
        let expected = full.slice_axis(0, start as i64, end as i64).unwrap();
        assert_eq!(tail.shape().unwrap().as_ref(), &[(end - start) as i64, 24]);
        let diff = max_abs_diff(&tail, &expected);
        assert!(
            diff < 1e-5,
            "wide-window forward_slice_tail({start}, {end}) diverged from forward().slice_axis by {diff}"
        );
    }

    // Empty slice and invalid bounds.
    let empty = enc_wide.forward_slice_tail(&mel, 35, 35).unwrap();
    assert_eq!(empty.shape().unwrap().as_ref(), &[0, 24]);
    assert!(enc_wide.forward_slice_tail(&mel, 39, 35).is_err());
    assert!(enc_wide.forward_slice_tail(&mel, 35, 40).is_err());

    // 2. Narrow sliding window ([4, 0]) where final-layer tail uses explicit window mask.
    let cfg_narrow = FishAudioEncoderConfig {
        num_mel_bins: 16,
        d_model: 32,
        encoder_layers: 2,
        encoder_attention_heads: 4,
        encoder_ffn_dim: 64,
        output_dim: 24,
        downsample_hidden_size: 8,
        max_source_positions: 256,
        n_window: 50,
        n_window_infer: 800,
        conv_chunksize: 4,
        scale_embedding: false,
        pe_mode: "rope".to_owned(),
        rope_base: 10_000.0,
        attention_segment_mode: "sample".to_owned(),
        attention_window_size: Some([4, 0]),
        first_layer_attention_window_size: Some([2, 0]),
        proj_hidden_dim: None,
    };
    let weights_narrow = build_synthetic_encoder_weights(&cfg_narrow, "", false);
    let enc_narrow = FishCausalAudioEncoder::from_weights(cfg_narrow, &weights_narrow, "").unwrap();
    let full_narrow = enc_narrow.forward(&mel).unwrap();
    let tail_narrow = enc_narrow.forward_slice_tail(&mel, 35, 39).unwrap();
    let expected_narrow = full_narrow.slice_axis(0, 35, 39).unwrap();
    let diff_narrow = max_abs_diff(&tail_narrow, &expected_narrow);
    assert!(
        diff_narrow < 1e-5,
        "narrow-window forward_slice_tail(35, 39) diverged by {diff_narrow}"
    );
}

#[test]
fn test_causal_audio_encoder_rolling_cache_compaction_and_clone_isolation() {
    let _tf32 = DisableTf32Guard::new();
    let cfg = FishAudioEncoderConfig {
        num_mel_bins: 16,
        d_model: 32,
        encoder_layers: 2,
        encoder_attention_heads: 4,
        encoder_ffn_dim: 64,
        output_dim: 16,
        downsample_hidden_size: 8,
        max_source_positions: 512,
        n_window: 50,
        n_window_infer: 800,
        conv_chunksize: 8,
        scale_embedding: false,
        pe_mode: "rope".to_owned(),
        rope_base: 10_000.0,
        attention_segment_mode: "sample".to_owned(),
        attention_window_size: Some([4, 0]),
        first_layer_attention_window_size: None,
        proj_hidden_dim: None,
    };
    let weights = build_synthetic_encoder_weights(&cfg, "", false);
    let encoder = FishCausalAudioEncoder::from_weights(cfg, &weights, "").unwrap();

    // 25 blocks x 100 frames = 2500 frames -> 325 tokens, crossing the rolling buffer capacity
    // (~260 tokens) so amortized compaction is exercised mid-stream.
    let num_blocks = 25usize;
    let total_frames = (num_blocks * 100) as i64;
    let mel = deterministic_tensor(&[16, total_frames], 202604, 0.45);
    let offline = encoder.forward(&mel).unwrap();
    assert_eq!(offline.shape().unwrap().as_ref(), &[325, 16]);

    let mut cache = encoder.create_streaming_cache();
    let mut streamed_parts = Vec::with_capacity(num_blocks);

    // Stream first 10 blocks (130 tokens), then clone cache to simulate `draft()`.
    for b in 0..10usize {
        let start = (b * 100) as i64;
        let block = mel.slice_axis(1, start, start + 100).unwrap();
        let out = encoder.forward_streaming(&block, &mut cache, true).unwrap();
        streamed_parts.push(out);
    }
    assert_eq!(cache.position(), 130);
    assert_eq!(cache.valid_len(0).unwrap(), 4);

    // Clone cache and advance branch with an unrelated mel tail (must NOT mutate parent cache).
    let mut branch_cache = cache.clone();
    let branch_tail = deterministic_tensor(&[16, 50], 999_999, 0.9);
    let branch_out = encoder
        .forward_streaming(&branch_tail, &mut branch_cache, true)
        .unwrap();
    assert_eq!(branch_cache.position(), 137);
    assert_eq!(cache.position(), 130);
    assert_eq!(cache.valid_len(0).unwrap(), 4);

    // Verify branch matches offline forward over [mel[:, 0..1000], branch_tail].
    let branch_full_mel =
        MxArray::concatenate(&mel.slice_axis(1, 0, 1000).unwrap(), &branch_tail, 1).unwrap();
    let branch_offline = encoder.forward(&branch_full_mel).unwrap();
    let branch_expected = branch_offline.slice_axis(0, 130, 137).unwrap();
    let branch_diff = max_abs_diff(&branch_out, &branch_expected);
    assert!(
        branch_diff < 1e-5,
        "cloned draft cache branch diverged from offline by {branch_diff}"
    );

    // Continue parent stream through compaction (blocks 10..25 -> tokens 130..325).
    for b in 10..num_blocks {
        let start = (b * 100) as i64;
        let block = mel.slice_axis(1, start, start + 100).unwrap();
        let out = encoder.forward_streaming(&block, &mut cache, true).unwrap();
        streamed_parts.push(out);
    }
    assert_eq!(cache.position(), 325);
    for layer_idx in 0..2 {
        assert_eq!(cache.valid_len(layer_idx).unwrap(), 4);
    }

    let refs: Vec<&MxArray> = streamed_parts.iter().collect();
    let streamed = MxArray::concatenate_many(refs, Some(0)).unwrap();
    let diff = max_abs_diff(&offline, &streamed);
    assert!(
        diff < 1e-5,
        "rolling compacted cache stream diverged from offline forward by {diff}"
    );
}

#[test]
fn test_windowed_sdpa_matches_explicit_bool_mask_offline_and_streaming() {
    let _tf32 = DisableTf32Guard::new();
    let head_dim = 64i64;
    let num_heads = 4i64;
    let scale = 1.0 / (head_dim as f64).sqrt();

    let build_bool_mask = |q_len: i64, k_len: i64, left: i32| -> MxArray {
        let offset = k_len - q_len;
        let q_pos = MxArray::arange(offset as f64, k_len as f64, Some(1.0), Some(DType::Int32))
            .unwrap()
            .reshape(&[q_len, 1])
            .unwrap();
        let k_pos = MxArray::arange(0.0, k_len as f64, Some(1.0), Some(DType::Int32))
            .unwrap()
            .reshape(&[1, k_len])
            .unwrap();
        let causal = k_pos.less_equal(&q_pos).unwrap();
        let min_k = q_pos.sub(&MxArray::scalar_int(left).unwrap()).unwrap();
        let in_win = k_pos.greater_equal(&min_k).unwrap();
        causal.logical_and(&in_win).unwrap()
    };

    // (label, q_len, k_len, left)
    let cases = [
        ("offline_w4", 300i64, 300i64, 4i32),
        ("offline_w255", 300, 300, 255),
        ("streaming_q13_h255_w255", 13, 255 + 13, 255),
        ("streaming_q1_h255_w255", 1, 255 + 1, 255),
        ("streaming_q4_h255_w15", 4, 255 + 4, 15),
    ];

    for (idx, &(label, q_len, k_len, left)) in cases.iter().enumerate() {
        let seed_base = 50_000 + (idx as u64) * 100;
        let q_f32 = deterministic_tensor(&[1, num_heads, q_len, head_dim], seed_base + 1, 0.4);
        let k_f32 = deterministic_tensor(&[1, num_heads, k_len, head_dim], seed_base + 2, 0.4);
        let v_f32 = deterministic_tensor(&[1, num_heads, k_len, head_dim], seed_base + 3, 0.4);
        let mask = build_bool_mask(q_len, k_len, left);
        let window_size = left + 1;

        // F32 parity (< 1e-5)
        let ref_f32 =
            scaled_dot_product_attention(&q_f32, &k_f32, &v_f32, scale, Some(&mask)).unwrap();
        let win_f32 = scaled_dot_product_attention_windowed(
            &q_f32,
            &k_f32,
            &v_f32,
            scale,
            window_size,
            "causal",
            None,
        )
        .unwrap();
        let diff_f32 = max_abs_diff(&ref_f32, &win_f32);
        assert!(
            diff_f32 < 1e-5,
            "{label} F32 windowed SDPA (window_size={window_size}) diverged from bool mask by {diff_f32}"
        );

        // BF16 parity (< 1e-3)
        let q_bf16 = q_f32.astype(DType::BFloat16).unwrap();
        let k_bf16 = k_f32.astype(DType::BFloat16).unwrap();
        let v_bf16 = v_f32.astype(DType::BFloat16).unwrap();
        let ref_bf16 = scaled_dot_product_attention(&q_bf16, &k_bf16, &v_bf16, scale, Some(&mask))
            .unwrap()
            .astype(DType::Float32)
            .unwrap();
        let win_bf16 = scaled_dot_product_attention_windowed(
            &q_bf16,
            &k_bf16,
            &v_bf16,
            scale,
            window_size,
            "causal",
            None,
        )
        .unwrap()
        .astype(DType::Float32)
        .unwrap();
        let diff_bf16 = max_abs_diff(&ref_bf16, &win_bf16);
        assert!(
            diff_bf16 < 1e-3,
            "{label} BF16 windowed SDPA (window_size={window_size}) diverged from bool mask by {diff_bf16}"
        );
    }
}

#[test]
fn test_causal_audio_encoder_block_segmented_streaming_parity() {
    let _tf32 = DisableTf32Guard::new();
    // `n_window = 50` (conv_block_frames = 100, block_t_dim = 13) and `n_window_infer = 200`
    // gives `ratio = 2` -> `seg_cap = 26` tokens per block segment. With `attention_window_size =
    // [16, 0]` (`13 < 16 < 26`), tokens in segment 1+ would wrongly attend across the segment
    // boundary and use global RoPE positions unless streaming splits & resets at `seg_cap`.
    let cfg = FishAudioEncoderConfig {
        num_mel_bins: 16,
        d_model: 32,
        encoder_layers: 3,
        encoder_attention_heads: 4,
        encoder_ffn_dim: 64,
        output_dim: 24,
        downsample_hidden_size: 8,
        max_source_positions: 256,
        n_window: 50,
        n_window_infer: 200,
        conv_chunksize: 4,
        scale_embedding: false,
        pe_mode: "rope".to_owned(),
        rope_base: 10_000.0,
        attention_segment_mode: "block".to_owned(),
        attention_window_size: Some([16, 0]),
        first_layer_attention_window_size: None,
        proj_hidden_dim: Some(40),
    };
    let weights = build_synthetic_encoder_weights(&cfg, "", false);
    let encoder = FishCausalAudioEncoder::from_weights(cfg.clone(), &weights, "").unwrap();

    // 550 frames = 5 full 100-frame blocks + 50-frame tail -> 5 * 13 + 7 = 72 tokens,
    // spanning 3 block segments: [0..26), [26..52), [52..72).
    let full_mel = deterministic_tensor(&[16, 550], 202612, 0.5);
    let offline = encoder.forward(&full_mel).unwrap();
    assert_eq!(offline.shape().unwrap().as_ref(), &[72, 24]);

    // Sanity check: confirm `"block"` mode genuinely differs from `"sample"` mode on this input
    // so the parity assertions below catch any regression to continuous streaming.
    let mut sample_cfg = cfg.clone();
    sample_cfg.attention_segment_mode = "sample".to_owned();
    let sample_encoder = FishCausalAudioEncoder::from_weights(sample_cfg, &weights, "").unwrap();
    let offline_sample = sample_encoder.forward(&full_mel).unwrap();
    assert!(
        max_abs_diff(&offline, &offline_sample) > 1e-3,
        "block and sample modes should diverge across segment boundaries"
    );

    // (a) Single-block chunks crossing both segment boundaries (26 and 52) plus a 50-frame tail.
    let mut cache_single = encoder.create_streaming_cache();
    let single_ranges = [
        (0i64, 100i64, 13usize, 13usize),
        (100, 200, 26, 0),  // exact segment 0 boundary -> KV cache cleared
        (200, 300, 39, 13), // segment 1 starts fresh at local_pos = 0
        (300, 400, 52, 0),  // exact segment 1 boundary -> KV cache cleared
        (400, 500, 65, 13), // segment 2 starts fresh at local_pos = 0
        (500, 550, 72, 16), // 20 tokens in segment 2, truncated to window_left = 16
    ];
    let mut single_parts = Vec::with_capacity(single_ranges.len());
    for &(start, end, want_pos, want_valid) in &single_ranges {
        let chunk = full_mel.slice_axis(1, start, end).unwrap();
        let out = encoder
            .forward_streaming(&chunk, &mut cache_single, true)
            .unwrap();
        assert_eq!(cache_single.position(), want_pos);
        for layer_idx in 0..cfg.encoder_layers {
            assert_eq!(
                cache_single.valid_len(layer_idx).unwrap(),
                want_valid,
                "range [{start}..{end}) layer={layer_idx}"
            );
        }
        single_parts.push(out);
    }
    let single_refs: Vec<&MxArray> = single_parts.iter().collect();
    let streamed_single = MxArray::concatenate_many(single_refs, Some(0)).unwrap();
    let diff_single = max_abs_diff(&offline, &streamed_single);
    assert!(
        diff_single < 1e-4,
        "block-segmented single-block streaming diverged from offline by {diff_single}"
    );

    // (b) Batched multi-block chunks straddling block boundaries in one call, including
    //     `advance_cache = false` previews straddling boundaries before committing.
    let mut cache_batched = encoder.create_streaming_cache();
    let b0 = full_mel.slice_axis(1, 0, 100).unwrap();
    let out_b0 = encoder
        .forward_streaming(&b0, &mut cache_batched, true)
        .unwrap();
    assert_eq!(cache_batched.position(), 13);
    for layer_idx in 0..cfg.encoder_layers {
        assert_eq!(cache_batched.valid_len(layer_idx).unwrap(), 13);
    }

    // Straddle boundary 26 in a single 200-frame call ([13..26) of seg 0 + [0..13) of seg 1).
    let straddle1 = full_mel.slice_axis(1, 100, 300).unwrap();
    let preview1 = encoder
        .forward_streaming(&straddle1, &mut cache_batched, false)
        .unwrap();
    assert_eq!(preview1.shape().unwrap().as_ref(), &[26, 24]);
    assert_eq!(cache_batched.position(), 13);
    for layer_idx in 0..cfg.encoder_layers {
        assert_eq!(cache_batched.valid_len(layer_idx).unwrap(), 13);
    }
    let commit1 = encoder
        .forward_streaming(&straddle1, &mut cache_batched, true)
        .unwrap();
    assert!(max_abs_diff(&preview1, &commit1) < 1e-6);
    assert_eq!(cache_batched.position(), 39);
    for layer_idx in 0..cfg.encoder_layers {
        assert_eq!(cache_batched.valid_len(layer_idx).unwrap(), 13);
    }

    // Straddle boundary 52 with a trailing sub-100-frame tail ([13..26) of seg 1 + [0..20) of seg 2).
    let straddle2 = full_mel.slice_axis(1, 300, 550).unwrap();
    let preview2 = encoder
        .forward_streaming(&straddle2, &mut cache_batched, false)
        .unwrap();
    assert_eq!(preview2.shape().unwrap().as_ref(), &[33, 24]);
    assert_eq!(cache_batched.position(), 39);
    for layer_idx in 0..cfg.encoder_layers {
        assert_eq!(cache_batched.valid_len(layer_idx).unwrap(), 13);
    }
    let commit2 = encoder
        .forward_streaming(&straddle2, &mut cache_batched, true)
        .unwrap();
    assert!(max_abs_diff(&preview2, &commit2) < 1e-6);
    assert_eq!(cache_batched.position(), 72);
    for layer_idx in 0..cfg.encoder_layers {
        assert_eq!(cache_batched.valid_len(layer_idx).unwrap(), 16);
    }

    let streamed_batched =
        MxArray::concatenate_many(vec![&out_b0, &commit1, &commit2], Some(0)).unwrap();
    let diff_batched = max_abs_diff(&offline, &streamed_batched);
    assert!(
        diff_batched < 1e-4,
        "block-segmented straddling batched streaming diverged from offline by {diff_batched}"
    );

    // (c) Single multi-segment call from position 0 spanning all 3 segments, both preview & commit.
    let mut cache_whole = encoder.create_streaming_cache();
    let whole_preview = encoder
        .forward_streaming(&full_mel, &mut cache_whole, false)
        .unwrap();
    assert_eq!(cache_whole.position(), 0);
    for layer_idx in 0..cfg.encoder_layers {
        assert_eq!(cache_whole.valid_len(layer_idx).unwrap(), 0);
    }
    let whole_commit = encoder
        .forward_streaming(&full_mel, &mut cache_whole, true)
        .unwrap();
    assert_eq!(cache_whole.position(), 72);
    for layer_idx in 0..cfg.encoder_layers {
        assert_eq!(cache_whole.valid_len(layer_idx).unwrap(), 16);
    }
    assert!(max_abs_diff(&whole_preview, &whole_commit) < 1e-6);
    let diff_whole = max_abs_diff(&offline, &whole_commit);
    assert!(
        diff_whole < 1e-4,
        "block-segmented whole-clip streaming diverged from offline by {diff_whole}"
    );
}

#[test]
fn test_causal_audio_encoder_streaming_rejects_non_causal_windows() {
    let _tf32 = DisableTf32Guard::new();

    let base_cfg = FishAudioEncoderConfig {
        num_mel_bins: 16,
        d_model: 32,
        encoder_layers: 2,
        encoder_attention_heads: 4,
        encoder_ffn_dim: 64,
        output_dim: 16,
        downsample_hidden_size: 8,
        max_source_positions: 256,
        n_window: 50,
        n_window_infer: 800,
        conv_chunksize: 4,
        scale_embedding: false,
        pe_mode: "rope".to_owned(),
        rope_base: 10_000.0,
        attention_segment_mode: "sample".to_owned(),
        attention_window_size: Some([15, 0]),
        first_layer_attention_window_size: None,
        proj_hidden_dim: None,
    };
    let weights = build_synthetic_encoder_weights(&base_cfg, "", false);
    let mel = deterministic_tensor(&[16, 200], 202613, 0.5);
    let block0 = mel.slice_axis(1, 0, 100).unwrap();
    let block1 = mel.slice_axis(1, 100, 200).unwrap();

    // 1. `first_layer_attention_window_size = Some([-1, -1])` normalizes layer 0 to `None`
    //    (full bidirectional attention): offline `forward()` accepts it, while
    //    `forward_streaming()` must reject it cleanly without mutating cache.
    let mut cfg_first_bidir = base_cfg.clone();
    cfg_first_bidir.first_layer_attention_window_size = Some([-1, -1]);
    assert_eq!(cfg_first_bidir.window_for_layer(0), None);
    assert_eq!(cfg_first_bidir.window_for_layer(1), Some((15, 0)));
    let enc_first_bidir =
        FishCausalAudioEncoder::from_weights(cfg_first_bidir, &weights, "").unwrap();

    let offline_first_bidir = enc_first_bidir.forward(&mel).unwrap();
    assert_eq!(offline_first_bidir.shape().unwrap().as_ref(), &[26, 16]);

    let mut cache = enc_first_bidir.create_streaming_cache();
    for advance_cache in [true, false] {
        let err = match enc_first_bidir.forward_streaming(&block0, &mut cache, advance_cache) {
            Ok(_) => panic!("streaming must reject full bidirectional layer 0 (window_size=None)"),
            Err(e) => e,
        };
        assert!(
            err.reason.contains("bidirectional") || err.reason.contains("causal"),
            "unexpected error for window_size=None: {}",
            err.reason
        );
        assert_eq!(cache.position(), 0);
        assert_eq!(cache.valid_len(0).unwrap(), 0);
        assert_eq!(cache.valid_len(1).unwrap(), 0);
    }

    // 2. Global full bidirectional (`Some([-1, -1])` and `None`) and non-zero right lookahead
    //    (`Some([4, 1])`, `Some([4, -1])`) are accepted offline and rejected in streaming.
    let non_causal_cases: &[(&str, Option<[i32; 2]>, Option<[i32; 2]>)] = &[
        ("global_neg_one", Some([-1, -1]), None),
        ("global_none", None, None),
        ("first_right_pos", Some([15, 0]), Some([4, 1])),
        ("first_right_unbounded", Some([15, 0]), Some([4, -1])),
    ];
    for &(label, global_win, first_win) in non_causal_cases {
        let mut cfg = base_cfg.clone();
        cfg.attention_window_size = global_win;
        cfg.first_layer_attention_window_size = first_win;
        let enc = FishCausalAudioEncoder::from_weights(cfg, &weights, "").unwrap();
        let offline = enc.forward(&mel).unwrap();
        assert_eq!(offline.shape().unwrap().as_ref(), &[26, 16], "{label}");
        let mut c = enc.create_streaming_cache();
        let err = match enc.forward_streaming(&block0, &mut c, true) {
            Ok(_) => panic!("streaming must reject {label}"),
            Err(e) => e,
        };
        assert!(
            err.reason.contains("causal"),
            "{label}: unexpected error: {}",
            err.reason
        );
        assert_eq!(c.position(), 0, "{label}");
    }

    // 3. Valid causal checkpoints (`[255, 0]` with `first_layer = None`, and unbounded-left
    //    causal `[-1, 0]`) continue to stream cleanly and match offline `forward()`.
    let causal_cases: &[(&str, Option<[i32; 2]>, Option<[i32; 2]>)] = &[
        ("thinker_255_0", Some([255, 0]), None),
        ("unbounded_left_causal", Some([-1, 0]), None),
    ];
    for &(label, global_win, first_win) in causal_cases {
        let mut cfg = base_cfg.clone();
        cfg.attention_window_size = global_win;
        cfg.first_layer_attention_window_size = first_win;
        let enc = FishCausalAudioEncoder::from_weights(cfg, &weights, "").unwrap();
        let offline = enc.forward(&mel).unwrap();
        let mut c = enc.create_streaming_cache();
        let o0 = enc.forward_streaming(&block0, &mut c, true).unwrap();
        let o1 = enc.forward_streaming(&block1, &mut c, true).unwrap();
        assert_eq!(c.position(), 26, "{label}");
        let streamed = MxArray::concatenate_many(vec![&o0, &o1], Some(0)).unwrap();
        let diff = max_abs_diff(&offline, &streamed);
        assert!(
            diff < 1e-5,
            "{label}: causal streaming diverged from offline by {diff}"
        );
    }
}
