use mlx_audio::dsp::{reflect_index, resample_mono};
use mlx_core::array::DType;
use mlx_core::models::qwen3_asr::audio::FeatureExtractor;
use mlx_core::models::qwen3_asr::config::ProcessorConfig;

mod tests {
    use super::*;

    #[test]
    fn reflection_padding_excludes_endpoints() {
        let got: Vec<_> = (-4..9).map(|i| reflect_index(i, 5)).collect();
        assert_eq!(got, vec![4, 3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1, 0]);
    }

    #[test]
    fn feature_shapes_follow_qwen3_asr_padding_contract() {
        let extractor = FeatureExtractor::new(ProcessorConfig::default(), 128, 50).unwrap();
        let short = extractor.extract(&vec![0.0; 1_600]).unwrap();
        assert_eq!(
            (short.num_mels, short.valid_frames, short.padded_frames),
            (128, 50, 100)
        );
        let uneven = extractor.extract(&vec![0.0; 16_159]).unwrap();
        assert_eq!((uneven.valid_frames, uneven.padded_frames), (100, 100));
    }

    #[test]
    fn feature_values_match_refreshed_transformers_fixture() {
        let extractor = FeatureExtractor::new(ProcessorConfig::default(), 128, 50).unwrap();
        let audio: Vec<_> = (0..8_000)
            .map(|sample| {
                0.25 * (2.0 * std::f32::consts::PI * 440.0 * sample as f32 / 16_000.0).sin()
            })
            .collect();
        let features = extractor.extract(&audio).unwrap();
        // Generated from the updated local Transformers checkout's
        // Qwen3ASRFeatureExtractor._torch_extract_fbank_features.
        let expected = [
            (0, 0, 0.757_004_56),
            (1, 1, 0.342_560_77),
            (10, 2, -0.665_160_4),
            (20, 10, 1.136_878_1),
            (40, 20, -0.665_160_4),
            (64, 25, -0.665_160_4),
            (80, 30, -0.665_160_4),
            (100, 40, -0.665_160_4),
            (127, 49, -0.665_160_4),
        ];
        for (mel, frame, want) in expected {
            let got = features.values[mel * features.padded_frames + frame];
            assert!(
                (got - want).abs() < 5e-4,
                "mel={mel} frame={frame}: got {got}, expected {want}"
            );
        }
    }

    #[test]
    fn gpu_features_match_cpu_and_refreshed_transformers_fixture() {
        // Match the ASR model thread's exact IEEE F32 policy on Apple NAX GPUs
        // (restored on drop so test-thread state never leaks).
        struct ResetTf32;
        impl Drop for ResetTf32 {
            fn drop(&mut self) {
                mlx_core::array::set_thread_tf32(None);
            }
        }
        mlx_core::array::set_thread_tf32(Some(false));
        let _reset_tf32 = ResetTf32;

        let extractor = FeatureExtractor::new(ProcessorConfig::default(), 128, 50).unwrap();
        let chunk_size = 100usize;

        let check_parity = |label: &str, ext: &FeatureExtractor, audio: &[f32]| {
            let cpu = ext.extract(audio).unwrap();
            let gpu = ext.extract_gpu(audio, DType::Float32).unwrap();
            assert_eq!(
                (gpu.num_mels, gpu.valid_frames, gpu.padded_frames),
                (cpu.num_mels, cpu.valid_frames, cpu.padded_frames),
                "{label}: metadata mismatch"
            );
            let num_chunks = cpu.padded_frames / chunk_size;
            assert_eq!(
                gpu.features.shape().unwrap().as_ref(),
                &[num_chunks as i64, cpu.num_mels as i64, chunk_size as i64, 1],
                "{label}: GPU shape mismatch"
            );
            assert_eq!(gpu.features.dtype().unwrap(), DType::Float32);

            let gpu_vals = gpu.features.to_float32_vec().unwrap();
            let mut max_diff = 0.0f32;
            let mut worst = (0usize, 0usize, 0.0f32, 0.0f32);
            for chunk in 0..num_chunks {
                for mel in 0..cpu.num_mels {
                    for frame_in_chunk in 0..chunk_size {
                        let frame = chunk * chunk_size + frame_in_chunk;
                        let cpu_v = cpu.values[mel * cpu.padded_frames + frame];
                        let gpu_idx = ((chunk * cpu.num_mels + mel) * chunk_size) + frame_in_chunk;
                        let gpu_v = gpu_vals[gpu_idx];
                        let diff = (gpu_v - cpu_v).abs();
                        if diff > max_diff {
                            max_diff = diff;
                            worst = (mel, frame, cpu_v, gpu_v);
                        }
                    }
                }
            }
            // Cross-generation Metal 400-point rfft butterfly trig rounding vs
            // CPU rustfft reaches ~1.23e-4 on tonal bins (still well under the
            // 5e-4 Transformers fixture tolerance).
            assert!(
                max_diff < 2.5e-4,
                "{label}: GPU vs CPU max_diff={max_diff:e} >= 2.5e-4 at mel={} frame={} cpu={} gpu={}",
                worst.0,
                worst.1,
                worst.2,
                worst.3
            );
            (gpu, gpu_vals)
        };

        // 1. Refreshed Transformers fixture (0.5 s 440 Hz sine -> 50 valid, 100 padded).
        let fixture_audio: Vec<f32> = (0..8_000)
            .map(|sample| {
                0.25 * (2.0 * std::f32::consts::PI * 440.0 * sample as f32 / 16_000.0).sin()
            })
            .collect();
        let (_, fixture_gpu) = check_parity("fixture_440hz", &extractor, &fixture_audio);
        let expected = [
            (0, 0, 0.757_004_56),
            (1, 1, 0.342_560_77),
            (10, 2, -0.665_160_4),
            (20, 10, 1.136_878_1),
            (40, 20, -0.665_160_4),
            (64, 25, -0.665_160_4),
            (80, 30, -0.665_160_4),
            (100, 40, -0.665_160_4),
            (127, 49, -0.665_160_4),
        ];
        for (mel, frame, want) in expected {
            let got = fixture_gpu[mel * chunk_size + frame];
            assert!(
                (got - want).abs() < 1e-4,
                "GPU fixture mel={mel} frame={frame}: got {got}, expected {want}"
            );
        }

        // 2. Short clip (< min_length, exercises GPU zero-padding of waveform + padded mel tail).
        let short_audio: Vec<f32> = (0..1_600)
            .map(|i| {
                0.3 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / 16_000.0).sin()
                    + 0.15 * (2.0 * std::f32::consts::PI * 1_100.0 * i as f32 / 16_000.0).cos()
            })
            .collect();
        check_parity("short_1600", &extractor, &short_audio);

        // 3. Uneven clip (exact 100 valid frames, no trailing zero-padding on mel axis).
        let uneven_audio: Vec<f32> = (0..16_159)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                0.2 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                    + 0.1 * (2.0 * std::f32::consts::PI * 1_760.0 * t).sin()
            })
            .collect();
        check_parity("uneven_16159", &extractor, &uneven_audio);

        // 4. Multi-second multi-chunk clip (2.5 s -> 250 valid frames, 300 padded -> 3 chunks)
        // with multi-harmonic speech-like spectrum + subtle broadband floor.
        let mut lcg = 0x1234_5678_9abc_def1u64;
        let multi_sec: Vec<f32> = (0..40_123)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                lcg = lcg.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let noise = (((lcg >> 40) as f32 / (1u32 << 24) as f32) - 0.5) * 0.01;
                0.25 * (2.0 * std::f32::consts::PI * (330.0 + 120.0 * t) * t).sin()
                    + 0.12 * (2.0 * std::f32::consts::PI * 2_400.0 * t).cos()
                    + noise
            })
            .collect();
        check_parity("multi_sec_40123", &extractor, &multi_sec);

        // 5. Rare tiny clip fallback (`signal_len <= center + 1`).
        let tiny_cfg = ProcessorConfig {
            min_length: 160,
            ..ProcessorConfig::default()
        };
        let tiny_extractor = FeatureExtractor::new(tiny_cfg, 128, 50).unwrap();
        let tiny_audio: Vec<f32> = (0..180)
            .map(|i| 0.4 * (2.0 * std::f32::consts::PI * 660.0 * i as f32 / 16_000.0).sin())
            .collect();
        check_parity("tiny_reflect_fallback", &tiny_extractor, &tiny_audio);

        // 6. BF16 target_dtype preserves target dtype (no silent F32 promotion from pad).
        let bf16 = extractor.extract_gpu(&multi_sec, DType::BFloat16).unwrap();
        assert_eq!(bf16.features.dtype().unwrap(), DType::BFloat16);
        assert_eq!(bf16.features.shape().unwrap().as_ref(), &[3, 128, 100, 1]);

        // 7. Validation parity: empty and non-finite inputs fail cleanly.
        assert!(extractor.extract_gpu(&[], DType::Float32).is_err());
        assert!(
            extractor
                .extract_gpu(&[0.0, f32::NAN, 0.0], DType::Float32)
                .is_err()
        );
        assert!(
            extractor
                .extract_gpu(&[0.0, f32::INFINITY, 0.0], DType::Float32)
                .is_err()
        );
    }

    #[test]
    fn resampler_preserves_constant_signal() {
        let source = vec![0.25; 4_800];
        let output = resample_mono(&source, 48_000, 16_000);
        assert_eq!(output.len(), 1_600);
        assert!(
            output[64..output.len() - 64]
                .iter()
                .all(|value| (*value - 0.25).abs() < 1e-5)
        );
    }
}
