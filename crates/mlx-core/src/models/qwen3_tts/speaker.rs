use super::config::SpeakerConfig;
use super::weights::Weights;
use crate::{
    array::{DType, MxArray},
    nn::{Activations, Conv1d},
};
use mlx_audio::dsp::{mel_filter_bank, reflect_index};
use napi::{Error, Result};

struct Tdnn {
    conv: Conv1d,
    pad: usize,
}
impl Tdnn {
    fn load(w: &Weights, p: &str, dilation: u32) -> Result<Self> {
        let (weight, bias) = w.conv(&format!("{p}.conv"), false)?;
        let pad = (weight.shape()?[1] as usize - 1) * dilation as usize / 2;
        Ok(Self {
            conv: Conv1d::from_weights(
                &weight,
                bias.as_ref(),
                Some(1),
                Some(0),
                Some(dilation),
                Some(1),
            )?,
            pad,
        })
    }
    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let n = x.shape()?[1] as usize;
        let x = if self.pad > 0 {
            let indices: Vec<i32> = (0..n + 2 * self.pad)
                .map(|i| reflect_index(i as isize - self.pad as isize, n) as i32)
                .collect();
            x.take(&MxArray::from_int32(&indices, &[indices.len() as i64])?, 1)?
        } else {
            x.clone()
        };
        Activations::relu(&self.conv.forward(&x)?)
    }
}
struct Res2 {
    first: Tdnn,
    second: Tdnn,
    parts: Vec<Tdnn>,
    se1: Conv1d,
    se2: Conv1d,
    scale: usize,
}
impl Res2 {
    fn load(w: &Weights, p: &str, dilation: u32, scale: usize) -> Result<Self> {
        Ok(Self {
            first: Tdnn::load(w, &format!("{p}.tdnn1"), 1)?,
            second: Tdnn::load(w, &format!("{p}.tdnn2"), 1)?,
            parts: (0..scale - 1)
                .map(|i| Tdnn::load(w, &format!("{p}.res2net_block.blocks.{i}"), dilation))
                .collect::<Result<_>>()?,
            se1: super::codec::conv(w, &format!("{p}.se_block.conv1"), 1, 1, 1)?,
            se2: super::codec::conv(w, &format!("{p}.se_block.conv2"), 1, 1, 1)?,
            scale,
        })
    }
    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let h = self.first.forward(x)?;
        let width = h.shape()?[2] / self.scale as i64;
        let mut chunks = vec![h.slice_axis(2, 0, width)?];
        for (i, layer) in self.parts.iter().enumerate() {
            let mut part = h.slice_axis(2, (i as i64 + 1) * width, (i as i64 + 2) * width)?;
            if i > 0 {
                part = part.add(&chunks[i])?;
            }
            chunks.push(layer.forward(&part)?);
        }
        let h = self
            .second
            .forward(&super::model::cat(&chunks.iter().collect::<Vec<_>>(), 2)?)?;
        let mean = h.mean(Some(&[1]), Some(true))?;
        let se = Activations::sigmoid(
            &self
                .se2
                .forward(&Activations::relu(&self.se1.forward(&mean)?)?)?,
        )?;
        x.add(&h.mul(&se)?)
    }
}
pub struct SpeakerEncoder {
    pub config: SpeakerConfig,
    first: Tdnn,
    blocks: Vec<Res2>,
    mfa: Tdnn,
    attention: Tdnn,
    attention_out: Conv1d,
    output: Conv1d,
    gpu_window: MxArray,
    gpu_mel_filters: MxArray,
    dtype: DType,
}
impl SpeakerEncoder {
    #[cfg(test)]
    pub fn load(w: &Weights, value: serde_json::Value) -> Result<Self> {
        let speaker = Self::load_deferred(w, value)?;
        let mut derived = Vec::new();
        speaker.collect_derived(&mut derived);
        super::weights::eval_chunks(&derived)?;
        Ok(speaker)
    }

    pub(super) fn load_deferred(w: &Weights, value: serde_json::Value) -> Result<Self> {
        let c: SpeakerConfig =
            serde_json::from_value(value).map_err(|e| Error::from_reason(e.to_string()))?;
        if c.enc_channels.len() < 3
            || c.enc_dilations.len() != c.enc_channels.len()
            || c.enc_kernel_sizes.len() != c.enc_channels.len()
            || c.enc_res2net_scale < 2
            || c.mel_dim == 0
            || c.sample_rate == 0
            || c.fft_size < 2
            || !c.fft_size.is_multiple_of(2)
            || c.hop_size == 0
            || c.hop_size > c.fft_size
            || c.enc_channels.contains(&0)
            || c.enc_kernel_sizes.contains(&0)
            || c.enc_dilations.contains(&0)
        {
            return Err(Error::from_reason("Invalid speaker encoder configuration"));
        }
        let (first_weight, _) = w.conv("speaker_encoder.blocks.0.conv", false)?;
        let (output_weight, _) = w.conv("speaker_encoder.fc", false)?;
        if first_weight.shape()?.as_ref()
            != [
                c.enc_channels[0] as i64,
                c.enc_kernel_sizes[0] as i64,
                c.mel_dim as i64,
            ]
            || output_weight.shape()?.as_ref()
                != [
                    c.enc_dim as i64,
                    1,
                    (2 * c.enc_channels[c.enc_channels.len() - 1]) as i64,
                ]
        {
            return Err(Error::from_reason(
                "Speaker encoder weights differ from configuration",
            ));
        }
        let first = Tdnn::load(w, "speaker_encoder.blocks.0", c.enc_dilations[0])?;
        let blocks = (1..c.enc_channels.len() - 1)
            .map(|i| {
                Res2::load(
                    w,
                    &format!("speaker_encoder.blocks.{i}"),
                    c.enc_dilations[i],
                    c.enc_res2net_scale,
                )
            })
            .collect::<Result<_>>()?;
        let (gpu_window, gpu_mel_filters) = speaker_mel_tables(&c)?;
        Ok(Self {
            config: c,
            first,
            blocks,
            mfa: Tdnn::load(w, "speaker_encoder.mfa", 1)?,
            attention: Tdnn::load(w, "speaker_encoder.asp.tdnn", 1)?,
            attention_out: super::codec::conv(w, "speaker_encoder.asp.conv", 1, 1, 1)?,
            output: super::codec::conv(w, "speaker_encoder.fc", 1, 1, 1)?,
            gpu_window,
            gpu_mel_filters,
            dtype: w.get("speaker_encoder.blocks.0.conv.weight")?.dtype()?,
        })
    }

    pub(super) fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        out.push(&self.gpu_window);
        out.push(&self.gpu_mel_filters);
    }

    pub fn encode(&self, audio: &[f32]) -> Result<MxArray> {
        let mel =
            speaker_mel_with_tables(audio, &self.config, &self.gpu_window, &self.gpu_mel_filters)?;
        let mut x = self.first.forward(&mel.astype(self.dtype)?)?;
        let mut stages = Vec::new();
        for block in &self.blocks {
            x = block.forward(&x)?;
            stages.push(x.clone());
        }
        x = self
            .mfa
            .forward(&super::model::cat(&stages.iter().collect::<Vec<_>>(), 2)?)?;
        let shape = x.shape()?;
        let mean = x.mean(Some(&[1]), Some(true))?;
        let std = x
            .sub(&mean)?
            .square()?
            .mean(Some(&[1]), Some(true))?
            .add_scalar(1e-12)?
            .sqrt()?;
        let context = super::model::cat(
            &[&x, &mean.broadcast_to(&shape)?, &std.broadcast_to(&shape)?],
            2,
        )?;
        let attn = Activations::softmax(
            &self
                .attention_out
                .forward(&self.attention.forward(&context)?.tanh()?)?,
            Some(1),
        )?;
        let mean = attn.mul(&x)?.sum(Some(&[1]), Some(true))?;
        let std = attn
            .mul(&x.sub(&mean)?.square()?)?
            .sum(Some(&[1]), Some(true))?
            .clip(Some(1e-12), None)?
            .sqrt()?;
        self.output.forward(&super::model::cat(&[&mean, &std], 2)?)
    }
}

fn speaker_mel_tables(config: &SpeakerConfig) -> Result<(MxArray, MxArray)> {
    let (fft_size, sample_rate, mels) = (config.fft_size, config.sample_rate, config.mel_dim);
    let n_freqs = fft_size / 2 + 1;
    let window: Vec<f32> = (0..fft_size)
        .map(|i| {
            (0.5 - 0.5 * (2. * std::f64::consts::PI * i as f64 / fft_size as f64).cos()) as f32
        })
        .collect();
    let filters = mel_filter_bank(
        n_freqs,
        mels,
        0.,
        sample_rate as f32 / 2.,
        sample_rate as f32,
    );
    Ok((
        MxArray::from_float32(&window, &[1, fft_size as i64])?,
        MxArray::from_float32(&filters, &[n_freqs as i64, mels as i64])?,
    ))
}

fn speaker_mel_with_tables(
    audio: &[f32],
    config: &SpeakerConfig,
    window: &MxArray,
    mel_filters: &MxArray,
) -> Result<MxArray> {
    let (fft_size, hop_size, mels) = (config.fft_size, config.hop_size, config.mel_dim);
    let (padding, frames) = speaker_geometry(audio.len(), config)?;
    if audio.iter().any(|x| !x.is_finite()) {
        return Err(Error::new(
            napi::Status::InvalidArg,
            "Reference audio is too short or contains non-finite samples",
        ));
    }
    let padded_arr = if padding == 0 {
        MxArray::from_float32(audio, &[audio.len() as i64])?
    } else {
        // `speaker_geometry` guarantees `audio.len() > padding`, so left and
        // right reflections mirror `reflect_index(i - padding, audio.len())`
        // exactly without repeated modular indexing on the GPU.
        let len = audio.len();
        let mut padded = Vec::with_capacity(len + 2 * padding);
        for k in (1..=padding).rev() {
            padded.push(audio[k]);
        }
        padded.extend_from_slice(audio);
        for r in 0..padding {
            padded.push(audio[len - 2 - r]);
        }
        MxArray::from_float32(&padded, &[padded.len() as i64])?
    };
    let framed =
        padded_arr.as_strided(&[frames as i64, fft_size as i64], &[hop_size as i64, 1], 0)?;
    let windowed = framed.mul(window)?;
    let magnitude = windowed.rfft_power(-1)?.add_scalar(1e-9)?.sqrt()?;
    let mel = magnitude.matmul(mel_filters)?;
    mel.clip(Some(1e-5), None)?
        .log()?
        .reshape(&[1, frames as i64, mels as i64])
}

/// Speaker encoder training frontend: periodic Hann, manual reflect padding,
/// magnitude spectrum, Slaney filters, natural log. ASR uses a different policy.
#[cfg(test)]
pub(super) fn speaker_mel(audio: &[f32], config: &SpeakerConfig) -> Result<MxArray> {
    let _ = speaker_geometry(audio.len(), config)?;
    let (window, mel_filters) = speaker_mel_tables(config)?;
    speaker_mel_with_tables(audio, config, &window, &mel_filters)
}

fn speaker_geometry(length: usize, c: &SpeakerConfig) -> Result<(usize, usize)> {
    if c.fft_size < 2
        || !c.fft_size.is_multiple_of(2)
        || c.hop_size == 0
        || c.hop_size > c.fft_size
        || c.mel_dim == 0
        || c.sample_rate == 0
    {
        return Err(Error::from_reason("Invalid speaker frontend geometry"));
    }
    let padding = (c.fft_size - c.hop_size) / 2;
    let available = length
        .checked_add(2 * padding)
        .and_then(|n| n.checked_sub(c.fft_size));
    let Some(available) = available.filter(|_| length > padding) else {
        return Err(Error::new(
            napi::Status::InvalidArg,
            "Reference audio is too short for the speaker frontend",
        ));
    };
    Ok((padding, available / c.hop_size + 1))
}

#[cfg(test)]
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
                crate::array::set_thread_tf32(None);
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
            crate::array::set_thread_tf32(tf32_mode);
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
