//! Encoder-free audio feature extraction for unified Gemma 4.
//!
//! Ports the raw-window path of mlx-vlm
//! `processing_gemma4_unified.py::Gemma4UnifiedAudioFeatureExtractor`. The
//! unified audio model has NO mel/FFT/spectrogram front-end: a decoded mono
//! float32 PCM waveform (already 16 kHz) is zero-padded to a multiple of
//! `audio_samples_per_token` (640) and reshaped into `[n_frames, 640]` raw
//! windows. One frame = one audio token = 40 ms @ 16 kHz. No scaling, no
//! normalization, no preemphasis — samples pass through untouched.

use napi::bindgen_prelude::*;

use crate::array::MxArray;

/// Sample rate the unified Gemma 4 audio front-end requires (16 kHz mono).
pub const REQUIRED_AUDIO_SAMPLE_RATE: u32 = 16_000;

/// Decode a RIFF/WAVE byte stream into a mono float32 PCM waveform at 16 kHz.
///
/// Delegates container chunk-walking, format decoding, and multi-channel mono
/// downmixing to [`mlx_audio::wav::decode_wav_mono_f32`], then enforces
/// Gemma 4's strict 16 kHz sample-rate contract (resampling is deliberately
/// deferred to a higher layer).
pub fn decode_wav_to_pcm(bytes: &[u8]) -> Result<Vec<f32>> {
    let (pcm, sample_rate) = mlx_audio::wav::decode_wav_mono_f32(bytes)
        .map_err(|e| Error::from_reason(format!("decode_wav_to_pcm: {e}")))?;
    if sample_rate != REQUIRED_AUDIO_SAMPLE_RATE {
        return Err(Error::from_reason(format!(
            "gemma4 audio expects 16 kHz mono; got {sample_rate} Hz (resampling is not supported)"
        )));
    }
    Ok(pcm)
}

/// Build the encoder-free audio frame tensor from a mono float32 PCM waveform.
///
/// Steps (mlx-vlm `_extract_waveform_features`):
/// 1. zero-pad right to a multiple of `samples_per_token`,
/// 2. reshape to `[n_frames, samples_per_token]`,
/// 3. NO scaling/normalization — samples pass through as f32.
///
/// `n_frames = ceil(pcm.len() / samples_per_token)`. An empty waveform yields a
/// `[0, samples_per_token]` tensor (no frames). Returns the `[n_frames, S]` f32
/// `MxArray`.
pub fn frames_from_pcm(pcm: &[f32], samples_per_token: usize) -> Result<MxArray> {
    if samples_per_token == 0 {
        return Err(Error::from_reason(
            "frames_from_pcm: samples_per_token must be > 0",
        ));
    }

    let n = pcm.len();
    let pad = (samples_per_token - (n % samples_per_token)) % samples_per_token;
    let n_frames = (n + pad) / samples_per_token;

    // Pad-right with zeros to a whole number of frames. A zero-length waveform
    // produces zero frames (no padding needed).
    let mut data = Vec::with_capacity(n + pad);
    data.extend_from_slice(pcm);
    data.resize(n + pad, 0.0);

    MxArray::from_float32(&data, &[n_frames as i64, samples_per_token as i64])
}

/// Expand each audio placeholder token into the full audio span the merge
/// expects: `boa + audio_token × n_frames + eoa`.
///
/// Mirrors `expand_image_tokens` (BOI + N×image + EOI). `n_frames_per_audio`
/// supplies the frame count for each placeholder in order. Non-placeholder
/// tokens pass through unchanged.
///
/// The placeholder count must exactly match the supplied clips. Prompt
/// structure belongs to the checkpoint template, so this processor never
/// inserts fallback spans at an invented position.
pub fn expand_audio_tokens(
    tokens: &[u32],
    n_frames_per_audio: &[usize],
    audio_token_id: u32,
    boa_token_id: u32,
    eoa_token_id: u32,
) -> Result<Vec<u32>> {
    let placeholder_count = tokens.iter().filter(|&&t| t == audio_token_id).count();

    if placeholder_count != n_frames_per_audio.len() {
        return Err(Error::from_reason(format!(
            "expand_audio_tokens: {} audio placeholder(s) but {} frame count(s) supplied",
            placeholder_count,
            n_frames_per_audio.len()
        )));
    }

    let total_frames: usize = n_frames_per_audio.iter().sum();
    let mut result = Vec::with_capacity(tokens.len() + total_frames + 2 * placeholder_count);
    let mut audio_idx = 0usize;
    for &t in tokens {
        if t == audio_token_id {
            let n_frames = n_frames_per_audio[audio_idx];
            result.push(boa_token_id);
            for _ in 0..n_frames {
                result.push(audio_token_id);
            }
            result.push(eoa_token_id);
            audio_idx += 1;
        } else {
            result.push(t);
        }
    }
    Ok(result)
}
