use mlx_audio::dsp::{mel_filter_bank, reflect_index};
use mlx_core::models::qwen3_tts::{
    config::SpeakerConfig,
    speaker::{speaker_geometry, speaker_mel},
};

mod tests {
    use super::*;
    #[test]
    fn qwen3_tts_speaker_frontend_rejects_short_and_invalid_geometry() {
        let mut c = SpeakerConfig::default();
        assert_eq!(
            speaker_geometry(100, &c).unwrap_err().status,
            napi::Status::InvalidArg
        );
        c.hop_size = c.fft_size;
        assert_eq!(
            speaker_geometry(100, &c).unwrap_err().status,
            napi::Status::InvalidArg
        );
        assert_eq!(speaker_geometry(c.fft_size, &c).unwrap(), (0, 1));
        c.fft_size = 1;
        c.hop_size = 1;
        assert_eq!(
            speaker_geometry(100, &c).unwrap_err().status,
            napi::Status::GenericFailure
        );
        c.fft_size = 1023;
        assert!(speaker_geometry(10000, &c).is_err());
    }

    fn speaker_mel_cpu_reference(audio: &[f32], config: &SpeakerConfig) -> Vec<f32> {
        use rustfft::{FftPlanner, num_complex::Complex32};
        let (fft_size, hop_size, sample_rate, mels) = (
            config.fft_size,
            config.hop_size,
            config.sample_rate,
            config.mel_dim,
        );
        let (padding, frames) = speaker_geometry(audio.len(), config).unwrap();
        let filters = mel_filter_bank(
            fft_size / 2 + 1,
            mels,
            0.,
            sample_rate as f32 / 2.,
            sample_rate as f32,
        );
        let fft = FftPlanner::<f32>::new().plan_fft_forward(fft_size);
        let mut buf = vec![Complex32::default(); fft_size];
        let window: Vec<f32> = (0..fft_size)
            .map(|i| {
                (0.5 - 0.5 * (2. * std::f64::consts::PI * i as f64 / fft_size as f64).cos()) as f32
            })
            .collect();
        let mut magnitude = vec![0f32; fft_size / 2 + 1];
        let mut features = vec![0f32; frames * mels];
        for frame in 0..frames {
            for (i, x) in buf.iter_mut().enumerate() {
                let idx = reflect_index(
                    (frame * hop_size + i) as isize - padding as isize,
                    audio.len(),
                );
                *x = Complex32::new(audio[idx] * window[i], 0.);
            }
            fft.process(&mut buf);
            for (value, bin) in magnitude.iter_mut().zip(&buf) {
                *value = (bin.norm_sqr() + 1e-9).sqrt();
            }
            for m in 0..mels {
                let value: f32 = (0..fft_size / 2 + 1)
                    .map(|f| filters[f * mels + m] * magnitude[f])
                    .sum();
                features[frame * mels + m] = value.max(1e-5).ln();
            }
        }
        features
    }

    #[test]
    fn qwen3_tts_speaker_mel_gpu_matches_cpu_reference() {
        struct ResetTf32;
        impl Drop for ResetTf32 {
            fn drop(&mut self) {
                mlx_core::array::set_thread_tf32(None);
            }
        }
        let _reset = ResetTf32;

        let mut configs = vec![SpeakerConfig::default()];
        let mut no_pad = SpeakerConfig::default();
        no_pad.hop_size = no_pad.fft_size;
        configs.push(no_pad);

        // 1. Broadband signal (deterministic LCG noise + tones across 0..12 kHz)
        //    keeps all 128 mel bins above the 1e-5 log floor so log-mel parity
        //    is tight (< 1e-4 in IEEE FP32).
        let mut lcg = 0x9e37_79b9_7f4a_7c15u64;
        let broadband: Vec<f32> = (0..12_345)
            .map(|i| {
                lcg = lcg
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let noise = ((lcg >> 33) as f32 / (u32::MAX >> 1) as f32) * 2.0 - 1.0;
                let t = i as f32 / 24_000.0;
                0.25 * noise + 0.35 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
            })
            .collect();
        // 2. Band-limited tonal signal places high-frequency bins near the 1e-5
        //    log floor, exercising floor clipping and boundary padding.
        let tonal: Vec<f32> = (0..12_345)
            .map(|i| {
                let t = i as f32 / 24_000.0;
                0.4 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.25 * (2.0 * std::f32::consts::PI * (1200.0 + 300.0 * t) * t).cos()
            })
            .collect();
        let min_broadband = broadband[..1024].to_vec();

        // Exercise both exact IEEE FP32 (matching production `prepare_voice`)
        // and default thread TF32 (verifying TF32 stays bounded even if a
        // caller evaluates `speaker_mel` without disabling TF32).
        let modes: [(&str, Option<bool>, f32, f64, Option<f32>); 2] = [
            ("fp32", Some(false), 1e-4, 1e-3, Some(5e-5)),
            ("default_tf32", None, 0.005, 0.001, None),
        ];

        for (mode_label, tf32_mode, broadband_log_tol, broadband_rms_tol, lin_tol) in modes {
            mlx_core::array::set_thread_tf32(tf32_mode);
            for (cfg_idx, cfg) in configs.iter().enumerate() {
                for (label, audio, max_log_tol, rms_log_tol) in [
                    (
                        "broadband",
                        &broadband,
                        broadband_log_tol,
                        broadband_rms_tol,
                    ),
                    (
                        "min_broadband",
                        &min_broadband,
                        broadband_log_tol,
                        broadband_rms_tol,
                    ),
                    // Tonal signals put empty HF bins near the 1e-5 log floor where
                    // ~1e-7 FFT butterfly roundoff amplifies in ln(x) across Apple
                    // GPU generations (M1/M2 vs M5), while linear error stays < 5e-5.
                    ("tonal", &tonal, 3e-2f32, 2e-3f64),
                ] {
                    let gpu = speaker_mel(audio, cfg).unwrap();
                    let (_, frames) = speaker_geometry(audio.len(), cfg).unwrap();
                    assert_eq!(
                        gpu.shape().unwrap().as_ref(),
                        &[1, frames as i64, cfg.mel_dim as i64]
                    );
                    let got = gpu.to_float32_vec().unwrap();
                    let want = speaker_mel_cpu_reference(audio, cfg);
                    assert_eq!(got.len(), want.len());
                    let mut max_log_diff = 0.0f32;
                    let mut max_lin_diff = 0.0f32;
                    let mut sum_sq = 0.0f64;
                    for (&a, &b) in got.iter().zip(&want) {
                        let d = (a - b).abs();
                        max_log_diff = max_log_diff.max(d);
                        max_lin_diff = max_lin_diff.max((a.exp() - b.exp()).abs());
                        sum_sq += f64::from(d) * f64::from(d);
                    }
                    let rms_log = (sum_sq / got.len() as f64).sqrt();
                    if let Some(max_lin_tol) = lin_tol {
                        assert!(
                            max_lin_diff < max_lin_tol,
                            "mode={mode_label} cfg={cfg_idx} {label}: GPU speaker_mel max_lin_diff={max_lin_diff} >= {max_lin_tol}"
                        );
                    }
                    assert!(
                        max_log_diff < max_log_tol && rms_log < rms_log_tol,
                        "mode={mode_label} cfg={cfg_idx} {label}: GPU speaker_mel max_log_diff={max_log_diff} (tol={max_log_tol}) rms_log={rms_log} (tol={rms_log_tol})"
                    );
                }
            }
        }
    }
}
