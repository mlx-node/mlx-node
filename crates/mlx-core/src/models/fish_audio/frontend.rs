use std::collections::VecDeque;

use mlx_audio::dsp::mel_filter_bank;
use mlx_sys as sys;
use napi::bindgen_prelude::{Error, Result};

use crate::array::{DType, MxArray};

use super::config::{
    CHUNK_FRAMES, DEFAULT_ATD_FLOOR, DEFAULT_DYNAMIC_RANGE, DEFAULT_NORM_OFFSET,
    DEFAULT_NORM_SCALE, FishAudioFrontendConfig, frames_available,
};

/// Normalization mode applied to raw `log10` mel power spectrograms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MelNormMode {
    /// Fixed log10 floor and affine normalization: `(max(log_spec, floor) + offset) / scale`.
    ///
    /// Used by Realtime1-Mini-ATD streaming (default `floor = -6.558402478694916`,
    /// `offset = 4.0`, `scale = 4.0`).
    FixedFloor { floor: f32, offset: f32, scale: f32 },
    /// Clip-relative dynamic-range floor: `(max(log_spec, max(log_spec) - range) + offset) / scale`.
    ///
    /// Used by Realtime1-Mini-Thinker (default `range = 8.0`, `offset = 4.0`, `scale = 4.0`).
    DynamicRange { range: f32, offset: f32, scale: f32 },
}

impl MelNormMode {
    /// Default fixed-floor normalization for Realtime1-Mini-ATD.
    pub fn atd_default() -> Self {
        Self::FixedFloor {
            floor: DEFAULT_ATD_FLOOR,
            offset: DEFAULT_NORM_OFFSET,
            scale: DEFAULT_NORM_SCALE,
        }
    }

    /// Default dynamic-range normalization for Realtime1-Mini-Thinker.
    pub fn thinker_default() -> Self {
        Self::DynamicRange {
            range: DEFAULT_DYNAMIC_RANGE,
            offset: DEFAULT_NORM_OFFSET,
            scale: DEFAULT_NORM_SCALE,
        }
    }

    /// Build normalization mode from `FishAudioFrontendConfig` (`FixedFloor` if `floor` is set,
    /// otherwise `DynamicRange` with `range = 8.0`).
    pub fn from_config(config: &FishAudioFrontendConfig) -> Self {
        match config.floor {
            Some(floor) => Self::FixedFloor {
                floor,
                offset: config.norm_offset,
                scale: config.norm_scale,
            },
            None => Self::DynamicRange {
                range: DEFAULT_DYNAMIC_RANGE,
                offset: config.norm_offset,
                scale: config.norm_scale,
            },
        }
    }
}

/// GPU-accelerated non-centered (`center=false`) Slaney log10-mel extractor shared by
/// Fish Audio Realtime1-Mini Thinker and ATD.
pub struct FishMelExtractor {
    config: FishAudioFrontendConfig,
    /// Pre-materialized `[1, n_fft]` Float32 periodic Hann window.
    gpu_window: MxArray,
    /// Pre-materialized `[n_freqs, n_mels]` Float32 Slaney area-normalized mel filterbank.
    gpu_mel_filters: MxArray,
    /// Pre-materialized Float32 scalar `1e-10` floor for `log10(max(mel, 1e-10))`.
    gpu_eps_1e10: MxArray,
    /// Value cached in `gpu_cached_floor` (`config.floor.unwrap_or(DEFAULT_ATD_FLOOR)`).
    cached_floor_value: f32,
    /// Pre-materialized Float32 scalar for the configured fixed floor (or `DEFAULT_ATD_FLOOR`).
    gpu_cached_floor: MxArray,
}

impl FishMelExtractor {
    /// Construct a new `FishMelExtractor` from a validated `FishAudioFrontendConfig`.
    pub fn new(config: FishAudioFrontendConfig) -> Result<Self> {
        config.validate()?;

        // Periodic Hann window matching `torch.hann_window(win_length)`:
        // 0.5 * (1 - cos(2 * pi * k / win_length)).
        let window: Vec<f32> = (0..config.win_length)
            .map(|k| {
                let phase = 2.0 * std::f64::consts::PI * (k as f64) / (config.win_length as f64);
                (0.5 * (1.0 - phase.cos())) as f32
            })
            .collect();

        let n_freqs = config.n_fft / 2 + 1;
        let mel_filters = mel_filter_bank(
            n_freqs,
            config.n_mels,
            config.f_min,
            config.f_max,
            config.sample_rate as f32,
        );

        let gpu_window = MxArray::from_float32(&window, &[1, config.n_fft as i64])?;
        let gpu_mel_filters =
            MxArray::from_float32(&mel_filters, &[n_freqs as i64, config.n_mels as i64])?;
        let gpu_eps_1e10 = MxArray::scalar_float(1e-10)?;
        let cached_floor_value = config.floor.unwrap_or(DEFAULT_ATD_FLOOR);
        let gpu_cached_floor = MxArray::scalar_float(f64::from(cached_floor_value))?;
        MxArray::eval_arrays(&[
            &gpu_window,
            &gpu_mel_filters,
            &gpu_eps_1e10,
            &gpu_cached_floor,
        ])?;

        Ok(Self {
            config,
            gpu_window,
            gpu_mel_filters,
            gpu_eps_1e10,
            cached_floor_value,
            gpu_cached_floor,
        })
    }

    /// Underlying frontend configuration.
    pub fn config(&self) -> &FishAudioFrontendConfig {
        &self.config
    }

    /// Compute raw (unnormalized) `center=false` `log10` mel spectrogram `[n_mels, n_frames]` (f32).
    ///
    /// Returns `[n_mels, 0]` when `pcm.len() < config.win_length`.
    pub fn extract_raw_log10(&self, pcm: &[f32]) -> Result<MxArray> {
        if pcm.iter().any(|s| !s.is_finite()) {
            return Err(Error::from_reason(
                "FishMelExtractor: input PCM contains NaN or infinity",
            ));
        }
        self.extract_raw_log10_validated(pcm)
    }

    fn extract_raw_log10_validated(&self, pcm: &[f32]) -> Result<MxArray> {
        let n_frames = frames_available(pcm.len(), self.config.win_length, self.config.hop_length);
        if n_frames == 0 {
            return MxArray::zeros(&[self.config.n_mels as i64, 0], Some(DType::Float32));
        }
        let signal = MxArray::from_float32(pcm, &[pcm.len() as i64])?;
        self.extract_raw_log10_from_signal(&signal, n_frames)
    }

    fn extract_mel_power_from_signal(&self, signal: &MxArray, n_frames: usize) -> Result<MxArray> {
        let frames = signal.as_strided(
            &[n_frames as i64, self.config.n_fft as i64],
            &[self.config.hop_length as i64, 1],
            0,
        )?;
        let power = frames.mul(&self.gpu_window)?.rfft_power(1)?;
        power.matmul(&self.gpu_mel_filters)
    }

    fn mel_power_to_raw_log10(&self, mel: &MxArray) -> Result<MxArray> {
        let log_spec = mel.maximum(&self.gpu_eps_1e10)?.log10()?;
        log_spec.transpose(Some(&[1, 0]))
    }

    fn extract_raw_log10_from_signal(&self, signal: &MxArray, n_frames: usize) -> Result<MxArray> {
        let mel = self.extract_mel_power_from_signal(signal, n_frames)?;
        self.mel_power_to_raw_log10(&mel)
    }

    /// Fused `maximum(1e-10) -> log10 -> maximum(floor) -> (+ offset) * (1 / scale)`
    /// + `[n_frames, n_mels] -> [n_mels, n_frames]` transpose for `MelNormMode::FixedFloor`.
    fn mel_power_to_fixed_floor(
        &self,
        mel: &MxArray,
        floor: f32,
        offset: f32,
        scale: f32,
    ) -> Result<MxArray> {
        if !floor.is_finite() || !offset.is_finite() || !scale.is_finite() || scale <= 0.0 {
            return Err(Error::from_reason(format!(
                "FishMelExtractor: invalid FixedFloor params (floor={floor}, offset={offset}, scale={scale})"
            )));
        }
        let inv_scale = (1.0f64 / f64::from(scale)) as f32;
        if inv_scale.is_finite() {
            let handle = unsafe {
                sys::mlx_mel_log_norm_transpose(mel.as_raw_ptr(), floor, offset, inv_scale)
            };
            if !handle.is_null() {
                return MxArray::from_handle(handle, "mel_log_norm_transpose");
            }
        }
        let log_spec = self.mel_power_to_raw_log10(mel)?;
        self.normalize_log10(
            &log_spec,
            MelNormMode::FixedFloor {
                floor,
                offset,
                scale,
            },
        )
    }

    /// Apply fixed-floor or dynamic-range affine normalization to a raw `log10` spectrogram.
    pub fn normalize_log10(&self, log_spec: &MxArray, mode: MelNormMode) -> Result<MxArray> {
        let log_f32 = if log_spec.dtype()? == DType::Float32 {
            log_spec.clone()
        } else {
            log_spec.astype(DType::Float32)?
        };
        if log_f32.size()? == 0 {
            return Ok(log_f32);
        }

        match mode {
            MelNormMode::FixedFloor {
                floor,
                offset,
                scale,
            } => {
                if !floor.is_finite() || !offset.is_finite() || !scale.is_finite() || scale <= 0.0 {
                    return Err(Error::from_reason(format!(
                        "FishMelExtractor: invalid FixedFloor params (floor={floor}, offset={offset}, scale={scale})"
                    )));
                }
                let floored = if floor.to_bits() == self.cached_floor_value.to_bits() {
                    log_f32.maximum(&self.gpu_cached_floor)?
                } else {
                    let floor_arr = MxArray::scalar_float(f64::from(floor))?;
                    log_f32.maximum(&floor_arr)?
                };
                floored
                    .add_scalar(f64::from(offset))?
                    .div_scalar(f64::from(scale))
            }
            MelNormMode::DynamicRange {
                range,
                offset,
                scale,
            } => {
                if !range.is_finite()
                    || range < 0.0
                    || !offset.is_finite()
                    || !scale.is_finite()
                    || scale <= 0.0
                {
                    return Err(Error::from_reason(format!(
                        "FishMelExtractor: invalid DynamicRange params (range={range}, offset={offset}, scale={scale})"
                    )));
                }
                let floor_arr = log_f32
                    .max(None, Some(false))?
                    .sub_scalar(f64::from(range))?;
                log_f32
                    .maximum(&floor_arr)?
                    .add_scalar(f64::from(offset))?
                    .div_scalar(f64::from(scale))
            }
        }
    }

    /// Extract normalized `[n_mels, n_frames]` f32 features for a complete clip or final tail.
    ///
    /// Right-pads the waveform with zeros to a multiple of `pad_multiple` (at least `n_fft`),
    /// runs `center=false` STFT, optionally drops the trailing frame when `drop_last_frame`
    /// is true and `n_frames > 1` (matching Thinker training: 97 frames for a 1.0 s clip),
    /// then applies `norm`.
    pub fn extract_clip(
        &self,
        pcm: &[f32],
        norm: MelNormMode,
        drop_last_frame: bool,
    ) -> Result<MxArray> {
        if pcm.iter().any(|s| !s.is_finite()) {
            return Err(Error::from_reason(
                "FishMelExtractor: input PCM contains NaN or infinity",
            ));
        }

        let target_len = if pcm.is_empty() {
            self.config.n_fft.max(self.config.pad_multiple)
        } else {
            let mut n = pcm.len();
            if self.config.pad_multiple > 1 {
                let rem = n % self.config.pad_multiple;
                if rem != 0 {
                    n += self.config.pad_multiple - rem;
                }
            }
            n.max(self.config.n_fft)
        };

        let signal = if pcm.is_empty() {
            MxArray::zeros(&[target_len as i64], Some(DType::Float32))?
        } else {
            let raw = MxArray::from_float32(pcm, &[pcm.len() as i64])?;
            if target_len > pcm.len() {
                let pad_right = i32::try_from(target_len - pcm.len()).map_err(|_| {
                    Error::from_reason("FishMelExtractor: waveform padding overflows i32")
                })?;
                raw.pad(&[0, pad_right], 0.0)?
            } else {
                raw
            }
        };

        let n_frames = frames_available(target_len, self.config.win_length, self.config.hop_length);
        match norm {
            MelNormMode::FixedFloor {
                floor,
                offset,
                scale,
            } if n_frames > 0 => {
                let mut mel = self.extract_mel_power_from_signal(&signal, n_frames)?;
                if drop_last_frame && n_frames > 1 {
                    mel = mel.slice_axis(0, 0, (n_frames - 1) as i64)?;
                }
                self.mel_power_to_fixed_floor(&mel, floor, offset, scale)
            }
            _ => {
                let mut log_spec = self.extract_raw_log10_from_signal(&signal, n_frames)?;
                if drop_last_frame && n_frames > 1 {
                    log_spec = log_spec.slice_axis(1, 0, (n_frames - 1) as i64)?;
                }
                self.normalize_log10(&log_spec, norm)
            }
        }
    }

    /// Extract normalized `[n_mels, n_frames]` f32 features for a streaming block with no
    /// trailing zero-padding and no last-frame drop (e.g. 16,240 samples -> 100 frames).
    pub fn extract_streaming_block(&self, pcm: &[f32], norm: MelNormMode) -> Result<MxArray> {
        if pcm.iter().any(|s| !s.is_finite()) {
            return Err(Error::from_reason(
                "FishMelExtractor: input PCM contains NaN or infinity",
            ));
        }
        let n_frames = frames_available(pcm.len(), self.config.win_length, self.config.hop_length);
        if n_frames == 0 {
            return MxArray::zeros(&[self.config.n_mels as i64, 0], Some(DType::Float32));
        }
        let signal = MxArray::from_float32(pcm, &[pcm.len() as i64])?;
        match norm {
            MelNormMode::FixedFloor {
                floor,
                offset,
                scale,
            } => {
                let mel = self.extract_mel_power_from_signal(&signal, n_frames)?;
                self.mel_power_to_fixed_floor(&mel, floor, offset, scale)
            }
            MelNormMode::DynamicRange { .. } => {
                let log_spec = self.extract_raw_log10_from_signal(&signal, n_frames)?;
                self.normalize_log10(&log_spec, norm)
            }
        }
    }
}

struct FrameQueue {
    /// Finalized chunks `(n_chunk_frames, [n_mels, n_chunk_frames])`.
    chunks: VecDeque<(usize, MxArray)>,
    /// Absolute frame index of frame 0 in `chunks.front()`.
    start_frame: usize,
}

impl FrameQueue {
    fn new() -> Self {
        Self {
            chunks: VecDeque::new(),
            start_frame: 0,
        }
    }

    fn push(&mut self, n_frames_before: usize, count: usize, arr: MxArray) {
        if self.chunks.is_empty() {
            self.start_frame = n_frames_before;
        }
        self.chunks.push_back((count, arr));
    }

    fn discard_before(&mut self, target: usize) {
        while let Some(&(len, _)) = self.chunks.front() {
            if self.start_frame + len <= target {
                self.chunks.pop_front();
                self.start_frame += len;
            } else {
                break;
            }
        }
        if self.chunks.is_empty() {
            self.start_frame = target;
        }
    }

    fn slice_range(
        &mut self,
        lo: usize,
        hi: usize,
        frame_offset: usize,
        n_frames: usize,
        n_mels: usize,
    ) -> Result<MxArray> {
        if lo < frame_offset || hi > n_frames || lo > hi {
            return Err(Error::from_reason(format!(
                "StreamingLogMel: frames [{lo}, {hi}) unavailable (retained [{frame_offset}, {n_frames}))"
            )));
        }
        if lo == hi || self.chunks.is_empty() {
            return MxArray::zeros(&[n_mels as i64, 0], Some(DType::Float32));
        }

        // Compact accumulated chunks and trim any partially discarded prefix once.
        if self.chunks.len() > 1 || self.start_frame < frame_offset {
            let merged = if self.chunks.len() == 1 {
                self.chunks[0].1.clone()
            } else {
                let refs: Vec<&MxArray> = self.chunks.iter().map(|(_, arr)| arr).collect();
                MxArray::concatenate_many(refs, Some(1))?
            };
            let trimmed = if frame_offset > self.start_frame {
                let start = (frame_offset - self.start_frame) as i64;
                let end = (n_frames - self.start_frame) as i64;
                merged.slice_axis(1, start, end)?
            } else {
                merged
            };
            let retained_len = n_frames - frame_offset;
            self.chunks.clear();
            self.chunks.push_back((retained_len, trimmed));
            self.start_frame = frame_offset;
        }

        let start = (lo - frame_offset) as i64;
        let end = (hi - frame_offset) as i64;
        if lo == frame_offset && hi == n_frames {
            Ok(self.chunks[0].1.clone())
        } else {
            self.chunks[0].1.slice_axis(1, start, end)
        }
    }

    fn clear(&mut self) {
        self.chunks.clear();
        self.start_frame = 0;
    }
}

/// Continuous `center=false` streaming log-mel extractor over a 16 kHz sample clock.
///
/// Exact Rust port of Fish Audio's `StreamingLogMel` (`audio_mel.py` / `vllm/audio_frontend.py`):
/// every finalized frame is immutable and matches whole-clip `extract_raw_log10`.
pub struct StreamingLogMel {
    extractor: FishMelExtractor,
    norm_mode: MelNormMode,
    /// Pending unconsumed PCM tail starting at absolute sample index `pcm_offset`.
    pcm_buf: Vec<f32>,
    pcm_offset: usize,
    /// Finalized raw `log10` frames retained for `raw_log10()` and `DynamicRange` windows.
    raw_frames: FrameQueue,
    /// Pre-normalized frames for element-wise `FixedFloor` mode so `history_window()`
    /// avoids re-normalizing the entire 300-frame window on every 320 ms chunk.
    norm_frames: Option<FrameQueue>,
    /// Logical earliest retained frame index (advanced by `discard_before`).
    frame_offset: usize,
    /// Total finalized frames since stream start or last `reset()`.
    n_frames: usize,
    /// Total PCM samples appended since stream start or last `reset()`.
    samples_seen: usize,
}

impl StreamingLogMel {
    /// Create a new streaming log-mel extractor using fixed-floor normalization from `config`
    /// (defaulting to `DEFAULT_ATD_FLOOR` when `config.floor` is `None`).
    pub fn new(config: FishAudioFrontendConfig) -> Result<Self> {
        let norm_mode = MelNormMode::FixedFloor {
            floor: config.floor.unwrap_or(DEFAULT_ATD_FLOOR),
            offset: config.norm_offset,
            scale: config.norm_scale,
        };
        Self::with_norm_mode(config, norm_mode)
    }

    /// Create a new streaming log-mel extractor with an explicit normalization mode.
    pub fn with_norm_mode(config: FishAudioFrontendConfig, norm_mode: MelNormMode) -> Result<Self> {
        let extractor = FishMelExtractor::new(config)?;
        let norm_frames = matches!(norm_mode, MelNormMode::FixedFloor { .. }).then(FrameQueue::new);
        Ok(Self {
            extractor,
            norm_mode,
            pcm_buf: Vec::new(),
            pcm_offset: 0,
            raw_frames: FrameQueue::new(),
            norm_frames,
            frame_offset: 0,
            n_frames: 0,
            samples_seen: 0,
        })
    }

    /// Underlying frontend configuration.
    pub fn config(&self) -> &FishAudioFrontendConfig {
        self.extractor.config()
    }

    /// Total number of finalized frames since stream start or last `reset()`.
    pub fn frames_final(&self) -> usize {
        self.n_frames
    }

    /// Total number of complete 32-frame (320 ms) chunks finalized so far.
    pub fn chunks_final(&self) -> usize {
        self.n_frames / CHUNK_FRAMES
    }

    /// Earliest frame index still retained in memory (advanced by [`Self::discard_before`]).
    pub fn frame_offset(&self) -> usize {
        self.frame_offset
    }

    /// Total number of PCM samples appended since stream start or last `reset()`.
    pub fn samples_seen(&self) -> usize {
        self.samples_seen
    }

    /// Append mono float32 PCM samples and return the number of newly finalized STFT frames.
    pub fn append(&mut self, pcm: &[f32]) -> Result<usize> {
        if pcm.iter().any(|s| !s.is_finite()) {
            return Err(Error::from_reason(
                "StreamingLogMel::append: input PCM contains NaN or infinity",
            ));
        }
        self.append_validated(pcm)
    }

    /// Append PCM samples whose finiteness has already been validated by the caller.
    pub(crate) fn append_validated(&mut self, pcm: &[f32]) -> Result<usize> {
        if pcm.is_empty() {
            return Ok(0);
        }

        let win_length = self.extractor.config().win_length;
        let hop_length = self.extractor.config().hop_length;

        let new_samples_seen = self
            .samples_seen
            .checked_add(pcm.len())
            .ok_or_else(|| Error::from_reason("StreamingLogMel: sample clock overflow"))?;
        let n_avail = frames_available(new_samples_seen, win_length, hop_length);
        let new_count = n_avail.saturating_sub(self.n_frames);

        if new_count == 0 {
            self.pcm_buf.extend_from_slice(pcm);
            self.samples_seen = new_samples_seen;
            return Ok(0);
        }

        self.pcm_buf.extend_from_slice(pcm);
        self.samples_seen = new_samples_seen;

        let lo = self.n_frames * hop_length - self.pcm_offset;
        let hi = (n_avail - 1) * hop_length + win_length - self.pcm_offset;
        let slice = &self.pcm_buf[lo..hi];
        let produced = frames_available(slice.len(), win_length, hop_length);
        if produced != new_count {
            return Err(Error::from_reason(format!(
                "StreamingLogMel: streaming STFT produced {produced} frames, expected {new_count}"
            )));
        }
        let signal = MxArray::from_float32(slice, &[slice.len() as i64])?;
        let mel_power = self
            .extractor
            .extract_mel_power_from_signal(&signal, produced)?;

        let (log_spec, norm_spec) = match (self.norm_frames.is_some(), self.norm_mode) {
            (
                true,
                MelNormMode::FixedFloor {
                    floor,
                    offset,
                    scale,
                },
            ) => {
                // Fuse the FixedFloor mel tail directly from `mel_power` so
                // `history_window()` runs a single kernel instead of 6 ops;
                // `log_spec` remains lazy unless `raw_log10()` is requested.
                let norm_spec = self
                    .extractor
                    .mel_power_to_fixed_floor(&mel_power, floor, offset, scale)?;
                let log_spec = self.extractor.mel_power_to_raw_log10(&mel_power)?;
                (log_spec, Some(norm_spec))
            }
            _ => {
                let log_spec = self.extractor.mel_power_to_raw_log10(&mel_power)?;
                let norm_spec = if self.norm_frames.is_some() {
                    Some(self.extractor.normalize_log10(&log_spec, self.norm_mode)?)
                } else {
                    None
                };
                (log_spec, norm_spec)
            }
        };

        self.raw_frames.push(self.n_frames, new_count, log_spec);
        if let (Some(norm_q), Some(norm_arr)) = (self.norm_frames.as_mut(), norm_spec) {
            norm_q.push(self.n_frames, new_count, norm_arr);
        }
        self.n_frames = n_avail;

        let keep_from = (n_avail * hop_length).saturating_sub(self.pcm_offset);
        let drop_count = keep_from.min(self.pcm_buf.len());
        if drop_count > 0 {
            self.pcm_buf.drain(..drop_count);
            self.pcm_offset += drop_count;
        }
        Ok(new_count)
    }

    /// Release finalized frames strictly before `frame` without moving the absolute STFT clock.
    pub fn discard_before(&mut self, frame: usize) {
        let target = frame.min(self.n_frames);
        if target <= self.frame_offset {
            return;
        }
        self.frame_offset = target;
        self.raw_frames.discard_before(target);
        if let Some(norm_q) = self.norm_frames.as_mut() {
            norm_q.discard_before(target);
        }
    }

    /// Slice finalized raw `log10` frames `[lo, hi)` with shape `[n_mels, hi - lo]` (f32).
    pub fn raw_log10(&mut self, lo: usize, hi: usize) -> Result<MxArray> {
        self.raw_frames.slice_range(
            lo,
            hi,
            self.frame_offset,
            self.n_frames,
            self.extractor.config().n_mels,
        )
    }

    /// Return a normalized `[n_mels, frames]` f32 causal window ending at 0-based chunk `chunk`,
    /// left zero-padded whenever fewer than `frames` frames exist since `start_frame`.
    ///
    /// Returns `Ok(None)` if chunk `chunk` has not finished finalizing yet.
    pub fn history_window(
        &mut self,
        chunk: usize,
        frames: usize,
        start_frame: usize,
    ) -> Result<Option<MxArray>> {
        let chunk_start = chunk
            .checked_mul(CHUNK_FRAMES)
            .ok_or_else(|| Error::from_reason("StreamingLogMel: chunk index overflow"))?;
        if start_frame > chunk_start {
            return Err(Error::from_reason(format!(
                "StreamingLogMel: start_frame {start_frame} outside [0, {chunk_start}] for chunk {chunk}"
            )));
        }
        let hi = chunk_start
            .checked_add(CHUNK_FRAMES)
            .ok_or_else(|| Error::from_reason("StreamingLogMel: chunk end frame overflow"))?;
        if hi > self.n_frames {
            return Ok(None);
        }
        if frames == 0 {
            return Ok(Some(MxArray::zeros(
                &[self.extractor.config().n_mels as i64, 0],
                Some(DType::Float32),
            )?));
        }

        let first = hi.saturating_sub(frames).max(start_frame);
        let real_frames = hi - first;
        let left_pad = frames - real_frames;

        let n_mels = self.extractor.config().n_mels;
        let norm = if let Some(norm_q) = self.norm_frames.as_mut() {
            norm_q.slice_range(first, hi, self.frame_offset, self.n_frames, n_mels)?
        } else {
            let raw = self.raw_log10(first, hi)?;
            self.extractor.normalize_log10(&raw, self.norm_mode)?
        };
        if left_pad > 0 {
            let zeros = MxArray::zeros(&[n_mels as i64, left_pad as i64], Some(DType::Float32))?;
            Ok(Some(MxArray::concatenate(&zeros, &norm, 1)?))
        } else {
            Ok(Some(norm))
        }
    }

    /// Clear all buffered PCM samples, finalized frames, and sample/frame clocks.
    pub fn reset(&mut self) {
        self.pcm_buf.clear();
        self.pcm_offset = 0;
        self.raw_frames.clear();
        if let Some(norm_q) = self.norm_frames.as_mut() {
            norm_q.clear();
        }
        self.frame_offset = 0;
        self.n_frames = 0;
        self.samples_seen = 0;
    }
}
