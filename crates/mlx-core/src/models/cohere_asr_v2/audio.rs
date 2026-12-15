use std::borrow::Cow;
use std::sync::Arc;

pub use mlx_audio::dsp::resample_mono_cow;
use napi::bindgen_prelude::{Error, Result};
use rustfft::{Fft, FftPlanner, num_complex::Complex32};

use crate::array::{DType, MxArray};

use super::config::CohereAsrV2ProcessorConfig;

/// Log zero guard (`2^-24`), matching `CohereAsrFeatureExtractor.LOG_ZERO_GUARD_VALUE`.
pub const LOG_ZERO_GUARD_F32: f32 = 5.960_464_5e-8; // 2.0_f32.powi(-24), exact bit pattern 0x3380_0000
/// Per-feature normalization epsilon (`1e-5`), matching `CohereAsrFeatureExtractor.EPSILON`.
pub const NORM_EPSILON_F32: f32 = 1e-5;

/// Lazy GPU-resident log-mel features for a single audio chunk.
pub struct CohereGpuFeatures {
    /// `[1, mel_len, feature_size]` in `Float32`.
    /// Kept in FP32 so the alignment word-boundary head consumes it directly
    /// without casting, while the encoder casts lazily to its compute dtype.
    pub mel_f32: MxArray,
    /// Number of valid 10 ms spectrogram frames (`audio.len() / hop_length`).
    pub mel_len: usize,
}

/// Split a mono waveform into `(start_sample, end_sample)` chunks at quiet
/// energy boundaries, matching Transformers' `CohereAsrFeatureExtractor`.
pub fn split_audio_chunks_energy(
    waveform: &[f32],
    sample_rate: usize,
    max_audio_clip_s: f64,
    overlap_chunk_second: f64,
    min_energy_window_samples: usize,
) -> Vec<(usize, usize)> {
    let total = waveform.len();
    if total == 0 {
        return Vec::new();
    }

    let chunk_size = ((max_audio_clip_s * sample_rate as f64).round() as usize).max(1);
    let boundary_context = ((overlap_chunk_second * sample_rate as f64).round() as usize).max(1);
    let fast_path_threshold_s = (max_audio_clip_s - overlap_chunk_second).max(0.0);

    if (sample_rate > 0 && (total as f64 / sample_rate as f64) <= fast_path_threshold_s)
        || total <= chunk_size
    {
        return vec![(0, total)];
    }

    let mut chunks = Vec::new();
    let mut idx = 0usize;
    while idx < total {
        if idx.saturating_add(chunk_size) >= total {
            chunks.push((idx, total));
            break;
        }

        let search_start = (idx + chunk_size).saturating_sub(boundary_context).max(idx);
        let search_end = (idx + chunk_size).min(total);
        let split_point = if search_end <= search_start {
            idx + chunk_size
        } else {
            find_split_point_energy(
                waveform,
                search_start,
                search_end,
                min_energy_window_samples,
            )
        };

        let split_point = split_point.clamp(idx + 1, total);
        chunks.push((idx, split_point));
        idx = split_point;
    }

    chunks
}

fn find_split_point_energy(
    waveform: &[f32],
    start_idx: usize,
    end_idx: usize,
    min_energy_window_samples: usize,
) -> usize {
    let segment = &waveform[start_idx..end_idx];
    let win = min_energy_window_samples.max(1);
    if segment.len() <= win {
        return (start_idx + end_idx) / 2;
    }

    let mut min_energy = f64::INFINITY;
    let mut quietest_idx = start_idx;
    // Matches Python `range(0, len(segment) - win, win)` (exclusive upper bound).
    let upper = segment.len() - win;
    let mut i = 0usize;
    while i < upper {
        let window = &segment[i..i + win];
        let sum_sq: f64 = window
            .iter()
            .map(|&s| {
                let v = f64::from(s);
                v * v
            })
            .sum();
        let rms = (sum_sq / win as f64).sqrt();
        if rms < min_energy {
            min_energy = rms;
            quietest_idx = start_idx + i;
        }
        i += win;
    }

    quietest_idx
}

fn hertz_to_mel_slaney_f64(freq: f64) -> f64 {
    const MIN_LOG_HERTZ: f64 = 1_000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    let logstep = 27.0 / 6.4_f64.ln();
    if freq >= MIN_LOG_HERTZ {
        MIN_LOG_MEL + (freq / MIN_LOG_HERTZ).ln() * logstep
    } else {
        3.0 * freq / 200.0
    }
}

fn mel_to_hertz_slaney_f64(mel: f64) -> f64 {
    const MIN_LOG_HERTZ: f64 = 1_000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    let logstep = 6.4_f64.ln() / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HERTZ * (logstep * (mel - MIN_LOG_MEL)).exp()
    } else {
        200.0 * mel / 3.0
    }
}

/// Exact `f64 -> f32` Slaney-scale, Slaney-normalized triangular mel filterbank.
///
/// Returned in frequency-major layout `[n_freqs, n_mels]` so GPU power spectra
/// `[valid_frames, n_freqs]` project directly via `power.matmul(&mel_filters)`.
pub fn slaney_mel_filter_bank_f64(
    n_freqs: usize,
    n_mels: usize,
    min_frequency: f64,
    max_frequency: f64,
    sample_rate: f64,
) -> Vec<f32> {
    if n_freqs < 2 || n_mels == 0 {
        return vec![0.0; n_freqs.saturating_mul(n_mels)];
    }

    let mel_min = hertz_to_mel_slaney_f64(min_frequency);
    let mel_max = hertz_to_mel_slaney_f64(max_frequency);
    let num_points = n_mels + 2;
    let denom_mel = (num_points - 1) as f64;
    let filter_freqs: Vec<f64> = (0..num_points)
        .map(|i| {
            let mel = mel_min + (mel_max - mel_min) * (i as f64) / denom_mel;
            mel_to_hertz_slaney_f64(mel)
        })
        .collect();

    let nyquist = (sample_rate / 2.0).floor();
    let denom_fft = (n_freqs - 1) as f64;
    let fft_freqs: Vec<f64> = (0..n_freqs)
        .map(|i| nyquist * (i as f64) / denom_fft)
        .collect();

    let mut filters = vec![0.0_f32; n_freqs * n_mels];
    for mel in 0..n_mels {
        let left = filter_freqs[mel];
        let center = filter_freqs[mel + 1];
        let right = filter_freqs[mel + 2];
        let lower_width = center - left;
        let upper_width = right - center;
        let band_width = right - left;
        if lower_width <= 0.0 || upper_width <= 0.0 || band_width <= 0.0 {
            continue;
        }
        let enorm = 2.0 / band_width;
        for (freq_idx, &freq) in fft_freqs.iter().enumerate() {
            let down = (freq - left) / lower_width;
            let up = (right - freq) / upper_width;
            let tri = down.min(up).max(0.0);
            filters[freq_idx * n_mels + mel] = (tri * enorm) as f32;
        }
    }

    filters
}

/// Symmetric (`periodic = false`) Hann window of length `win_length`, centered
/// and zero-padded to `n_fft` (`left_pad = (n_fft - win_length) / 2`).
pub fn symmetric_hann_window_padded(win_length: usize, n_fft: usize) -> Vec<f32> {
    let mut padded = vec![0.0_f32; n_fft];
    if win_length == 0 || n_fft == 0 {
        return padded;
    }
    let effective_win = win_length.min(n_fft);
    let left_pad = (n_fft - effective_win) / 2;
    if effective_win == 1 {
        padded[left_pad] = 1.0;
        return padded;
    }
    let denom = (effective_win - 1) as f64;
    for k in 0..effective_win {
        let val = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * (k as f64) / denom).cos());
        padded[left_pad + k] = val as f32;
    }
    padded
}

/// Deterministic Gaussian dither seeded solely by `audio.len() as u64`
/// (batch-composition invariant). Returns `Cow::Borrowed` when `dither <= 0.0`.
pub fn apply_deterministic_dither<'a>(audio: &'a [f32], dither: f32) -> Cow<'a, [f32]> {
    if dither <= 0.0 || audio.is_empty() {
        return Cow::Borrowed(audio);
    }

    // SplitMix64 + Box-Muller transform in f64 -> f32.
    let mut state = (audio.len() as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    const INV_2_53: f64 = 1.0 / ((1u64 << 53) as f64);

    let mut out = Vec::with_capacity(audio.len());
    let dither_f64 = f64::from(dither);
    let mut i = 0usize;
    while i < audio.len() {
        // u1 strictly in (0, 1] so ln(u1) is always finite.
        let u1 = (((next_u64() >> 11) + 1) as f64) * INV_2_53;
        let u2 = ((next_u64() >> 11) as f64) * INV_2_53;
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        let z0 = (r * theta.cos() * dither_f64) as f32;
        out.push(audio[i] + z0);
        i += 1;
        if i < audio.len() {
            let z1 = (r * theta.sin() * dither_f64) as f32;
            out.push(audio[i] + z1);
            i += 1;
        }
    }
    Cow::Owned(out)
}

struct MelSpan {
    first_freq: usize,
    weights: Vec<f32>,
}

fn build_mel_spans(mel_filters: &[f32], n_freqs: usize, n_mels: usize) -> Vec<MelSpan> {
    (0..n_mels)
        .map(|mel| {
            let mut first = None;
            let mut last = 0usize;
            for freq in 0..n_freqs {
                if mel_filters[freq * n_mels + mel] != 0.0 {
                    if first.is_none() {
                        first = Some(freq);
                    }
                    last = freq;
                }
            }
            match first {
                Some(first_freq) => {
                    let weights = (first_freq..=last)
                        .map(|freq| mel_filters[freq * n_mels + mel])
                        .collect();
                    MelSpan {
                        first_freq,
                        weights,
                    }
                }
                None => MelSpan {
                    first_freq: 0,
                    weights: Vec::new(),
                },
            }
        })
        .collect()
}

/// Zero-sync GPU log-mel feature extractor for Cohere-ASR v2, plus a pure-CPU
/// `rustfft` reference path for numerical parity verification.
pub struct CohereFeatureExtractor {
    config: CohereAsrV2ProcessorConfig,
    window: Vec<f32>,
    mel_spans: Vec<MelSpan>,
    fft: Arc<dyn Fft<f32>>,
    /// `[1, n_fft]` F32 zero-padded symmetric Hann window.
    gpu_window: MxArray,
    /// `[n_freqs, feature_size]` F32 Slaney mel filterbank.
    gpu_mel_filters: MxArray,
    /// Scalar F32 `2^-24` log guard.
    gpu_log_guard: MxArray,
    /// Scalar F32 `1e-5` normalization epsilon.
    gpu_eps_norm: MxArray,
    /// Scalar F32 pre-emphasis coefficient (`0.97`).
    gpu_preemph: MxArray,
}

impl CohereFeatureExtractor {
    pub fn new(config: CohereAsrV2ProcessorConfig) -> Result<Self> {
        if config.n_fft == 0 || !config.n_fft.is_multiple_of(2) {
            return Err(Error::from_reason(
                "CohereFeatureExtractor: n_fft must be a positive even integer",
            ));
        }
        if config.win_length == 0 || config.win_length > config.n_fft {
            return Err(Error::from_reason(format!(
                "CohereFeatureExtractor: win_length ({}) must be in 1..={}",
                config.win_length, config.n_fft
            )));
        }
        if config.hop_length == 0 || config.feature_size == 0 || config.sampling_rate == 0 {
            return Err(Error::from_reason(
                "CohereFeatureExtractor: hop_length, feature_size, and sampling_rate must be non-zero",
            ));
        }

        let n_freqs = config.n_fft / 2 + 1;
        let window = symmetric_hann_window_padded(config.win_length, config.n_fft);
        let mel_filters = slaney_mel_filter_bank_f64(
            n_freqs,
            config.feature_size,
            0.0,
            f64::from(config.sampling_rate) / 2.0,
            f64::from(config.sampling_rate),
        );
        let mel_spans = build_mel_spans(&mel_filters, n_freqs, config.feature_size);
        let fft = FftPlanner::<f32>::new().plan_fft_forward(config.n_fft);

        let gpu_window = MxArray::from_float32(&window, &[1, config.n_fft as i64])?;
        let gpu_mel_filters =
            MxArray::from_float32(&mel_filters, &[n_freqs as i64, config.feature_size as i64])?;
        let gpu_log_guard = MxArray::from_float32(&[LOG_ZERO_GUARD_F32], &[])?;
        let gpu_eps_norm = MxArray::from_float32(&[NORM_EPSILON_F32], &[])?;
        let gpu_preemph = MxArray::from_float32(&[config.preemphasis as f32], &[])?;

        MxArray::eval_arrays(&[
            &gpu_window,
            &gpu_mel_filters,
            &gpu_log_guard,
            &gpu_eps_norm,
            &gpu_preemph,
        ])?;

        Ok(Self {
            config,
            window,
            mel_spans,
            fft,
            gpu_window,
            gpu_mel_filters,
            gpu_log_guard,
            gpu_eps_norm,
            gpu_preemph,
        })
    }

    pub fn config(&self) -> &CohereAsrV2ProcessorConfig {
        &self.config
    }

    pub fn sample_rate(&self) -> u32 {
        self.config.sampling_rate
    }

    pub fn hop_length(&self) -> usize {
        self.config.hop_length
    }

    /// Lazy zero-sync GPU log-mel extraction returning `[1, mel_len, feature_size]` in `Float32`.
    pub fn extract_gpu(&self, audio: &[f32], dither: f32) -> Result<CohereGpuFeatures> {
        if audio.is_empty() {
            return Err(Error::from_reason(
                "CohereFeatureExtractor: audio must contain at least one sample",
            ));
        }
        if audio.iter().any(|s| !s.is_finite()) {
            return Err(Error::from_reason(
                "CohereFeatureExtractor: audio contains NaN or infinity",
            ));
        }
        self.extract_gpu_prevalidated(audio, dither)
    }

    /// Same as [`Self::extract_gpu`] when the caller has already verified that all samples are finite.
    pub fn extract_gpu_prevalidated(
        &self,
        audio: &[f32],
        dither: f32,
    ) -> Result<CohereGpuFeatures> {
        if audio.is_empty() {
            return Err(Error::from_reason(
                "CohereFeatureExtractor: audio must contain at least one sample",
            ));
        }

        let valid_frames = audio.len() / self.config.hop_length;
        if valid_frames == 0 {
            return Err(Error::from_reason(
                "CohereFeatureExtractor: audio is too short to produce a feature frame",
            ));
        }

        let len_i64 = i64::try_from(audio.len())
            .map_err(|_| Error::from_reason("audio length overflows i64"))?;
        let pad = i32::try_from(self.config.n_fft / 2)
            .map_err(|_| Error::from_reason("n_fft / 2 overflows i32"))?;
        let preemph = self.config.preemphasis as f32;

        // Upload raw PCM directly and run fused AOT Metal dither + pre-emphasis + pad
        // in 1 lazy kernel (zero CPU Box-Muller loop, zero host waits).
        // Non-Metal platforms (CUDA/CPU) return null and fall back transparently.
        let raw_x = MxArray::from_float32(audio, &[len_i64])?;
        let fused_ptr = unsafe {
            mlx_sys::mlx_cohere_asr_dither_preemph_pad_f32(raw_x.handle.0, pad, dither, preemph)
        };
        let padded = if !fused_ptr.is_null() {
            MxArray::from_handle(fused_ptr, "cohere_dither_preemph_pad")?
        } else {
            let mut x = if dither > 0.0 {
                let samples = apply_deterministic_dither(audio, dither);
                MxArray::from_float32(samples.as_ref(), &[len_i64])?
            } else {
                raw_x
            };
            if self.config.preemphasis > 0.0 && audio.len() > 1 {
                let first = x.slice_axis(0, 0, 1)?;
                let tail = x.slice_axis(0, 1, len_i64)?;
                let prev = x.slice_axis(0, 0, len_i64 - 1)?;
                let diff = tail.sub(&prev.mul(&self.gpu_preemph)?)?;
                x = MxArray::concatenate(&first, &diff, 0)?;
            }
            x.pad(&[pad, pad], 0.0)?
        };

        // Frame ONLY the `valid_frames = audio.len() / hop_length` frames,
        // automatically dropping the trailing invalid centered STFT frame.
        let frames = padded.as_strided(
            &[valid_frames as i64, self.config.n_fft as i64],
            &[self.config.hop_length as i64, 1],
            0,
        )?;
        let power = frames.mul(&self.gpu_window)?.rfft_power(1)?;
        let mel = power.matmul(&self.gpu_mel_filters)?;
        let log_mel = mel.add(&self.gpu_log_guard)?.log()?;

        let mean = log_mel.mean(Some(&[0]), Some(true))?;
        let std = if valid_frames > 1 {
            log_mel.std(Some(&[0]), Some(true), Some(1))?
        } else {
            MxArray::zeros(&[1, self.config.feature_size as i64], Some(DType::Float32))?
        };
        let norm = log_mel.sub(&mean)?.div(&std.add(&self.gpu_eps_norm)?)?;
        let mel_f32 = norm.reshape(&[1, valid_frames as i64, self.config.feature_size as i64])?;

        Ok(CohereGpuFeatures {
            mel_f32,
            mel_len: valid_frames,
        })
    }

    /// Pure-CPU `rustfft` reference implementation matching [`Self::extract_gpu`].
    /// Returns `(values, valid_frames)` where `values` is row-major `[valid_frames, feature_size]`.
    pub fn extract_cpu(&self, audio: &[f32], dither: f32) -> Result<(Vec<f32>, usize)> {
        if audio.is_empty() {
            return Err(Error::from_reason(
                "CohereFeatureExtractor: audio must contain at least one sample",
            ));
        }
        if audio.iter().any(|s| !s.is_finite()) {
            return Err(Error::from_reason(
                "CohereFeatureExtractor: audio contains NaN or infinity",
            ));
        }

        let valid_frames = audio.len() / self.config.hop_length;
        if valid_frames == 0 {
            return Err(Error::from_reason(
                "CohereFeatureExtractor: audio is too short to produce a feature frame",
            ));
        }

        let dithered = apply_deterministic_dither(audio, dither);
        let n_fft = self.config.n_fft;
        let pad = n_fft / 2;
        let preemph = self.config.preemphasis as f32;

        // Build zero-padded pre-emphasized signal `[pad + len + pad]`.
        let mut padded = vec![0.0_f32; dithered.len() + 2 * pad];
        if preemph > 0.0 && dithered.len() > 1 {
            padded[pad] = dithered[0];
            for i in 1..dithered.len() {
                padded[pad + i] = dithered[i] - preemph * dithered[i - 1];
            }
        } else {
            padded[pad..pad + dithered.len()].copy_from_slice(dithered.as_ref());
        }

        let n_freqs = n_fft / 2 + 1;
        let n_mels = self.config.feature_size;
        let mut fft_buf = vec![Complex32::new(0.0, 0.0); n_fft];
        let mut power = vec![0.0_f32; n_freqs];
        let mut log_mel = vec![0.0_f32; valid_frames * n_mels];

        for frame in 0..valid_frames {
            let start = frame * self.config.hop_length;
            let slice = &padded[start..start + n_fft];
            for ((slot, &sample), &w) in fft_buf.iter_mut().zip(slice).zip(&self.window) {
                *slot = Complex32::new(sample * w, 0.0);
            }
            self.fft.process(&mut fft_buf);
            for (p, bin) in power.iter_mut().zip(fft_buf.iter().take(n_freqs)) {
                *p = bin.norm_sqr();
            }
            let row = &mut log_mel[frame * n_mels..(frame + 1) * n_mels];
            for (mel_idx, span) in self.mel_spans.iter().enumerate() {
                let energy = span
                    .weights
                    .iter()
                    .zip(&power[span.first_freq..])
                    .fold(0.0_f32, |acc, (&w, &p)| acc + w * p);
                row[mel_idx] = (energy + LOG_ZERO_GUARD_F32).ln();
            }
        }

        // Per-feature normalization across `valid_frames` (ddof = 1).
        for mel_idx in 0..n_mels {
            let mut sum = 0.0_f64;
            for frame in 0..valid_frames {
                sum += f64::from(log_mel[frame * n_mels + mel_idx]);
            }
            let mean = sum / valid_frames as f64;
            let std = if valid_frames > 1 {
                let mut var_sum = 0.0_f64;
                for frame in 0..valid_frames {
                    let diff = f64::from(log_mel[frame * n_mels + mel_idx]) - mean;
                    var_sum += diff * diff;
                }
                (var_sum / (valid_frames - 1) as f64).sqrt()
            } else {
                0.0_f64
            };
            let mean_f32 = mean as f32;
            let denom_f32 = (std as f32) + NORM_EPSILON_F32;
            for frame in 0..valid_frames {
                let cell = &mut log_mel[frame * n_mels + mel_idx];
                *cell = (*cell - mean_f32) / denom_f32;
            }
        }

        Ok((log_mel, valid_frames))
    }
}
