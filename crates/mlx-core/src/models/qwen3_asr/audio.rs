#[cfg(test)]
use mlx_audio::dsp::resample_mono;
pub(crate) use mlx_audio::dsp::resample_mono_cow;
use mlx_audio::dsp::{mel_filter_bank, reflect_index};
use std::sync::Arc;

use rustfft::{Fft, FftPlanner, num_complex::Complex32};

use crate::array::{DType, MxArray};

use super::config::ProcessorConfig;

/// CPU-side features ready for the MLX audio tower.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct AudioFeatures {
    /// Mel-major `[num_mels, padded_frames]` buffer.
    pub values: Vec<f32>,
    pub num_mels: usize,
    pub padded_frames: usize,
    pub valid_frames: usize,
}

/// Lazy GPU-resident features ready for the MLX audio tower.
pub(crate) struct GpuAudioFeatures {
    /// `[num_chunks, num_mels, chunk_size, 1]` in the audio tower's compute dtype.
    pub features: MxArray,
    pub num_mels: usize,
    pub padded_frames: usize,
    pub valid_frames: usize,
}

/// Numerically matches Transformers' `Qwen3ASRFeatureExtractor` for a mono
/// signal: centered `torch.stft`, periodic Hann, squared magnitude, Slaney
/// mel filters, log10/dynamic-range normalization, then mel-time padding.
pub(crate) struct FeatureExtractor {
    config: ProcessorConfig,
    num_mels: usize,
    n_window: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    window: Vec<f32>,
    /// One contiguous non-zero span per Slaney filter. Summing only that span
    /// in ascending frequency order gives the dense result bit for bit while
    /// skipping the ~95% of the bank that is zero.
    #[cfg_attr(not(test), allow(dead_code))]
    mel_spans: Vec<MelSpan>,
    #[cfg_attr(not(test), allow(dead_code))]
    fft: Arc<dyn Fft<f32>>,
    /// Pre-materialized `[1, n_fft]` F32 periodic Hann window.
    gpu_window: MxArray,
    /// Pre-materialized `[n_freqs, num_mels]` F32 Slaney mel filter bank.
    gpu_mel_filters: MxArray,
    /// Pre-materialized `[center]` Int32 indices `[center, center - 1, ..., 1]`
    /// for left reflection padding on GPU.
    gpu_head_reflect_idx: MxArray,
    /// Pre-materialized `[center]` Int32 indices `[center - 1, ..., 0]`
    /// to reverse the sliced tail for right reflection padding on GPU.
    gpu_tail_reverse_idx: MxArray,
    /// Pre-materialized F32 scalar `1e-10` floor for `log10(max(mel, 1e-10))`.
    gpu_eps_1e10: MxArray,
}

#[cfg_attr(not(test), allow(dead_code))]
struct MelSpan {
    first_freq: usize,
    weights: Vec<f32>,
}

#[cfg_attr(not(test), allow(dead_code))]
fn mel_spans(mel_filters: &[f32], n_freqs: usize, num_mels: usize) -> Vec<MelSpan> {
    (0..num_mels)
        .map(|mel| {
            let column = (0..n_freqs).map(|freq| mel_filters[freq * num_mels + mel]);
            let first_freq = column.clone().position(|w| w != 0.0).unwrap_or(0);
            let last_freq = column.clone().rposition(|w| w != 0.0).unwrap_or(0);
            MelSpan {
                first_freq,
                weights: column
                    .skip(first_freq)
                    .take(last_freq + 1 - first_freq)
                    .collect(),
            }
        })
        .collect()
}

fn mlx_err(error: napi::Error) -> String {
    error.reason
}

impl FeatureExtractor {
    pub(crate) fn new(
        config: ProcessorConfig,
        num_mels: usize,
        n_window: usize,
    ) -> Result<Self, String> {
        if config.n_fft == 0 || config.hop_length == 0 || !config.n_fft.is_multiple_of(2) {
            return Err(
                "n_fft must be a non-zero even number and hop_length must be non-zero".into(),
            );
        }
        if config.sampling_rate != 16_000 {
            return Err(format!(
                "Qwen3-ASR checkpoint expects a 16 kHz processor, got {} Hz",
                config.sampling_rate
            ));
        }
        if n_window == 0 {
            return Err("n_window must be non-zero".into());
        }
        if config.feature_size != num_mels || config.n_window != n_window {
            return Err(format!(
                "processor feature_size/n_window ({}/{}) must match audio config ({num_mels}/{n_window})",
                config.feature_size, config.n_window
            ));
        }
        if config.dither != 0.0 || config.padding_value != 0.0 {
            return Err(
                "Only zero dither and zero waveform padding are supported for Qwen3-ASR".into(),
            );
        }

        // `torch.hann_window(n_fft)` is periodic by default.
        let window: Vec<f32> = (0..config.n_fft)
            .map(|i| {
                0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / config.n_fft as f32).cos()
            })
            .collect();
        let n_freqs = config.n_fft / 2 + 1;
        let center = config.n_fft / 2;
        let center_i32 =
            i32::try_from(center).map_err(|_| "n_fft is too large for reflection indices")?;
        let mel_filters = mel_filter_bank(
            n_freqs,
            num_mels,
            0.0,
            config.sampling_rate as f32 / 2.0,
            config.sampling_rate as f32,
        );
        let fft = FftPlanner::<f32>::new().plan_fft_forward(config.n_fft);

        let gpu_window =
            MxArray::from_float32(&window, &[1, config.n_fft as i64]).map_err(mlx_err)?;
        let gpu_mel_filters =
            MxArray::from_float32(&mel_filters, &[n_freqs as i64, num_mels as i64])
                .map_err(mlx_err)?;
        let head_idx: Vec<i32> = (1..=center_i32).rev().collect();
        let tail_rev_idx: Vec<i32> = (0..center_i32).rev().collect();
        let gpu_head_reflect_idx =
            MxArray::from_int32(&head_idx, &[center as i64]).map_err(mlx_err)?;
        let gpu_tail_reverse_idx =
            MxArray::from_int32(&tail_rev_idx, &[center as i64]).map_err(mlx_err)?;
        let gpu_eps_1e10 = MxArray::scalar_float(1e-10).map_err(mlx_err)?;
        MxArray::eval_arrays(&[
            &gpu_window,
            &gpu_mel_filters,
            &gpu_head_reflect_idx,
            &gpu_tail_reverse_idx,
            &gpu_eps_1e10,
        ])
        .map_err(mlx_err)?;

        Ok(Self {
            config,
            num_mels,
            n_window,
            window,
            mel_spans: mel_spans(&mel_filters, n_freqs, num_mels),
            fft,
            gpu_window,
            gpu_mel_filters,
            gpu_head_reflect_idx,
            gpu_tail_reverse_idx,
            gpu_eps_1e10,
        })
    }

    pub(crate) fn sample_rate(&self) -> u32 {
        self.config.sampling_rate
    }

    pub(crate) fn hop_length(&self) -> usize {
        self.config.hop_length
    }

    pub(crate) fn output_frames(&self, samples: usize) -> usize {
        samples.max(self.config.min_length) / self.config.hop_length
    }

    /// Lazy GPU STFT + Slaney log-mel frontend returning `[num_chunks, num_mels, chunk_size, 1]`
    /// in `target_dtype` with zero CPU<->GPU syncs.
    pub(crate) fn extract_gpu(
        &self,
        audio: &[f32],
        target_dtype: DType,
    ) -> Result<GpuAudioFeatures, String> {
        if audio.is_empty() {
            return Err("audio must contain at least one sample".into());
        }
        if audio.iter().any(|sample| !sample.is_finite()) {
            return Err("audio contains NaN or infinity".into());
        }
        self.extract_gpu_prevalidated(audio, target_dtype)
    }

    /// Same as [`Self::extract_gpu`] when the caller has already verified that
    /// every input sample is finite (avoids a second full-PCM scan).
    pub(crate) fn extract_gpu_prevalidated(
        &self,
        audio: &[f32],
        target_dtype: DType,
    ) -> Result<GpuAudioFeatures, String> {
        if audio.is_empty() {
            return Err("audio must contain at least one sample".into());
        }

        let signal_len = audio.len().max(self.config.min_length);
        let valid_frames = signal_len / self.config.hop_length;
        if valid_frames == 0 {
            return Err("audio is too short to produce a feature frame".into());
        }
        let chunk_size = self.n_window * 2;
        let padded_frames = valid_frames.div_ceil(chunk_size) * chunk_size;
        let num_chunks = padded_frames / chunk_size;
        let n_fft = self.config.n_fft;
        let center = n_fft / 2;

        let padded = if signal_len > center + 1 {
            // Avoid copying `audio` on the CPU; when shorter than `min_length`,
            // pad trailing zeros directly on the GPU.
            let raw = MxArray::from_float32(audio, &[audio.len() as i64]).map_err(mlx_err)?;
            let signal_gpu = if audio.len() < signal_len {
                let pad_right = i32::try_from(signal_len - audio.len())
                    .map_err(|_| "audio padding length overflows i32")?;
                raw.pad(&[0, pad_right], 0.0).map_err(mlx_err)?
            } else {
                raw
            };
            let head = signal_gpu
                .take(&self.gpu_head_reflect_idx, 0)
                .map_err(mlx_err)?;
            let tail = signal_gpu
                .slice_axis(0, (signal_len - 1 - center) as i64, (signal_len - 1) as i64)
                .map_err(mlx_err)?
                .take(&self.gpu_tail_reverse_idx, 0)
                .map_err(mlx_err)?;
            MxArray::concatenate_many(vec![&head, &signal_gpu, &tail], Some(0)).map_err(mlx_err)?
        } else {
            // Rare tiny clip (`signal_len <= center + 1`): build the <= 600-float
            // reflected waveform on CPU and upload once.
            let total_len = signal_len + 2 * center;
            let mut reflected = Vec::with_capacity(total_len);
            for p in 0..total_len {
                let idx = reflect_index(p as isize - center as isize, signal_len);
                reflected.push(audio.get(idx).copied().unwrap_or(0.0));
            }
            MxArray::from_float32(&reflected, &[total_len as i64]).map_err(mlx_err)?
        };

        let frames = padded
            .as_strided(
                &[valid_frames as i64, n_fft as i64],
                &[self.config.hop_length as i64, 1],
                0,
            )
            .map_err(mlx_err)?;
        let power = frames
            .mul(&self.gpu_window)
            .map_err(mlx_err)?
            .rfft_power(1)
            .map_err(mlx_err)?;
        let mel = power.matmul(&self.gpu_mel_filters).map_err(mlx_err)?;
        let log_mel = mel
            .maximum(&self.gpu_eps_1e10)
            .map_err(mlx_err)?
            .log10()
            .map_err(mlx_err)?;
        let floor = log_mel
            .max(None, Some(false))
            .map_err(mlx_err)?
            .sub_scalar(8.0)
            .map_err(mlx_err)?;
        let norm = log_mel
            .maximum(&floor)
            .map_err(mlx_err)?
            .add_scalar(4.0)
            .map_err(mlx_err)?
            .div_scalar(4.0)
            .map_err(mlx_err)?;

        // Pad in Float32 BEFORE casting to `target_dtype` because `MxArray::pad`
        // uses a Float32 constant (which would promote BF16/F16 back to F32).
        let padded_mel = if padded_frames > valid_frames {
            let pad_frames = i32::try_from(padded_frames - valid_frames)
                .map_err(|_| "mel frame padding overflows i32")?;
            norm.pad(&[0, pad_frames, 0, 0], 0.0).map_err(mlx_err)?
        } else {
            norm
        };

        let typed = if target_dtype == DType::Float32 {
            padded_mel
        } else {
            padded_mel.astype(target_dtype).map_err(mlx_err)?
        };
        let features = typed
            .reshape(&[num_chunks as i64, chunk_size as i64, self.num_mels as i64])
            .map_err(mlx_err)?
            .transpose(Some(&[0, 2, 1]))
            .map_err(mlx_err)?
            .reshape(&[
                num_chunks as i64,
                self.num_mels as i64,
                chunk_size as i64,
                1,
            ])
            .map_err(mlx_err)?;

        Ok(GpuAudioFeatures {
            features,
            num_mels: self.num_mels,
            padded_frames,
            valid_frames,
        })
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn extract(&self, audio: &[f32]) -> Result<AudioFeatures, String> {
        if audio.is_empty() {
            return Err("audio must contain at least one sample".into());
        }
        if audio.iter().any(|sample| !sample.is_finite()) {
            return Err("audio contains NaN or infinity".into());
        }

        let signal_len = audio.len().max(self.config.min_length);
        let mut signal = vec![0.0f32; signal_len];
        signal[..audio.len()].copy_from_slice(audio);

        let valid_frames = signal_len / self.config.hop_length;
        if valid_frames == 0 {
            return Err("audio is too short to produce a feature frame".into());
        }
        let padded_frames = valid_frames.div_ceil(self.n_window * 2) * self.n_window * 2;
        let n_freqs = self.config.n_fft / 2 + 1;
        let center = self.config.n_fft / 2;
        let mut fft_buf = vec![Complex32::new(0.0, 0.0); self.config.n_fft];
        let mut power = vec![0.0f32; n_freqs];
        let mut mel = vec![0.0f32; self.num_mels * padded_frames];

        // Torch returns one more centered frame and the HF extractor drops
        // its final frame. The remaining count is floor(samples / hop).
        for frame in 0..valid_frames {
            let start = frame as isize * self.config.hop_length as isize - center as isize;
            if start >= 0 && start as usize + self.config.n_fft <= signal_len {
                // Interior frame: no reflection, one contiguous read.
                let source = &signal[start as usize..start as usize + self.config.n_fft];
                for ((slot, sample), weight) in fft_buf.iter_mut().zip(source).zip(&self.window) {
                    *slot = Complex32::new(sample * weight, 0.0);
                }
            } else {
                for (i, slot) in fft_buf.iter_mut().enumerate() {
                    let source = reflect_index(start + i as isize, signal_len);
                    *slot = Complex32::new(signal[source] * self.window[i], 0.0);
                }
            }
            self.fft.process(&mut fft_buf);
            for (power_value, bin) in power.iter_mut().zip(&fft_buf) {
                *power_value = bin.norm_sqr();
            }
            for (mel_idx, span) in self.mel_spans.iter().enumerate() {
                let value = span
                    .weights
                    .iter()
                    .zip(&power[span.first_freq..])
                    .fold(0.0f32, |acc, (weight, power_value)| {
                        acc + weight * power_value
                    });
                mel[mel_idx * padded_frames + frame] = value.max(1e-10).log10();
            }
        }

        let max_log = mel
            .iter()
            .enumerate()
            .filter(|(i, _)| i % padded_frames < valid_frames)
            .map(|(_, value)| *value)
            .fold(f32::NEG_INFINITY, f32::max);
        let floor = max_log - 8.0;
        for mel_idx in 0..self.num_mels {
            for frame in 0..valid_frames {
                let value = &mut mel[mel_idx * padded_frames + frame];
                *value = (value.max(floor) + 4.0) / 4.0;
            }
        }

        Ok(AudioFeatures {
            values: mel,
            num_mels: self.num_mels,
            padded_frames,
            valid_frames,
        })
    }
}

#[cfg(test)]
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
                crate::array::set_thread_tf32(None);
            }
        }
        crate::array::set_thread_tf32(Some(false));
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
