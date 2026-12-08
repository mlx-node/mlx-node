pub use mlx_audio::dsp::resample_mono_cow;
use mlx_audio::dsp::{mel_filter_bank, reflect_index};
use std::sync::Arc;

use rustfft::{Fft, FftPlanner, num_complex::Complex32};

use crate::array::{DType, MxArray};

use super::config::ProcessorConfig;

/// CPU-side features ready for the MLX audio tower.
#[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
pub struct AudioFeatures {
    /// Mel-major `[num_mels, padded_frames]` buffer.
    pub values: Vec<f32>,
    pub num_mels: usize,
    pub padded_frames: usize,
    pub valid_frames: usize,
}

/// Lazy GPU-resident features ready for the MLX audio tower.
pub struct GpuAudioFeatures {
    /// `[num_chunks, num_mels, chunk_size, 1]` in the audio tower's compute dtype.
    pub features: MxArray,
    pub num_mels: usize,
    pub padded_frames: usize,
    pub valid_frames: usize,
}

/// Numerically matches Transformers' `Qwen3ASRFeatureExtractor` for a mono
/// signal: centered `torch.stft`, periodic Hann, squared magnitude, Slaney
/// mel filters, log10/dynamic-range normalization, then mel-time padding.
pub struct FeatureExtractor {
    config: ProcessorConfig,
    num_mels: usize,
    n_window: usize,
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    window: Vec<f32>,
    /// One contiguous non-zero span per Slaney filter. Summing only that span
    /// in ascending frequency order gives the dense result bit for bit while
    /// skipping the ~95% of the bank that is zero.
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    mel_spans: Vec<MelSpan>,
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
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

#[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
struct MelSpan {
    first_freq: usize,
    weights: Vec<f32>,
}

#[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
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
    pub fn new(config: ProcessorConfig, num_mels: usize, n_window: usize) -> Result<Self, String> {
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

    pub fn sample_rate(&self) -> u32 {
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
    pub fn extract_gpu(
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

    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    pub fn extract(&self, audio: &[f32]) -> Result<AudioFeatures, String> {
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
