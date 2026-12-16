//! Pure-MLX F32 Fish DAC audio codec (44.1 kHz, hop=512, frame_length=2048).
//!
//! Supports lazy-loaded waveform encoding (`encode` / `encode_mono`), full batch
//! decoding (`decode`), and exact stateful streaming decoding (`streaming_step`)
//! whose concatenated chunks match batch `decode` numerically.

use std::path::Path;
use std::sync::Mutex;

use napi::{Error, Result};
use serde::{Deserialize, Serialize};

use crate::{
    array::{
        DType, MxArray, scaled_dot_product_attention, scaled_dot_product_attention_causal,
        scaled_dot_product_attention_windowed,
    },
    nn::{
        Activations, Conv1d, LayerNorm, Linear, RMSNorm, RoPE,
        causal_conv::{CausalConv1d, CausalTransposeConv1d, ConvState},
    },
    transformer::{KVCache, kv_cache::KvBlock},
};

use super::weights::{CodecWeights, PinnedCodecArchive, eval_chunks};

/// Extra frames tolerated in `WindowLimitedTransformer`'s rolling KV buffer
/// before amortizing a `retain_recent(window - 1)` compaction copy.
const SLIDING_TRIM_SLACK: usize = 128;

/// Geometry configuration for [`FishDacCodec`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct FishDacConfig {
    pub sample_rate: u32,
    pub encoder_dim: i64,
    pub encoder_rates: Vec<i64>,
    pub encoder_transformer_layers: Vec<usize>,
    pub encoder_transformer_window: usize,
    pub latent_dim: i64,
    pub decoder_dim: i64,
    pub decoder_rates: Vec<i64>,
    pub n_residual_codebooks: usize,
    pub semantic_codebook_size: usize,
    pub residual_codebook_size: usize,
    pub codebook_dim: i64,
    pub downsample_factor: Vec<i64>,
    pub pre_post_n_layer: usize,
    pub pre_post_n_head: usize,
    pub pre_post_head_dim: i64,
    pub pre_post_intermediate: i64,
    pub pre_post_window: usize,
    pub transformer_rope_base: f64,
    pub transformer_norm_eps: f64,
}

impl Default for FishDacConfig {
    fn default() -> Self {
        Self::s2_pro()
    }
}

impl FishDacConfig {
    /// Exact geometry of the official `fishaudio/s2-pro` (`codec.pth`) Fish DAC codec.
    pub fn s2_pro() -> Self {
        Self {
            sample_rate: 44100,
            encoder_dim: 64,
            encoder_rates: vec![2, 4, 8, 8],
            encoder_transformer_layers: vec![0, 0, 0, 4],
            encoder_transformer_window: 512,
            latent_dim: 1024,
            decoder_dim: 1536,
            decoder_rates: vec![8, 8, 4, 2],
            n_residual_codebooks: 9,
            semantic_codebook_size: 4096,
            residual_codebook_size: 1024,
            codebook_dim: 8,
            downsample_factor: vec![2, 2],
            pre_post_n_layer: 8,
            pre_post_n_head: 16,
            pre_post_head_dim: 64,
            pre_post_intermediate: 3072,
            pre_post_window: 128,
            transformer_rope_base: 10_000.0,
            transformer_norm_eps: 1e-5,
        }
    }

    pub fn hop_length(&self) -> usize {
        self.encoder_rates.iter().map(|&r| r as usize).product()
    }

    pub fn downsample_product(&self) -> usize {
        self.downsample_factor.iter().map(|&r| r as usize).product()
    }

    pub fn frame_length(&self) -> usize {
        self.hop_length() * self.downsample_product()
    }

    pub fn num_codebooks(&self) -> usize {
        1 + self.n_residual_codebooks
    }

    /// Resolve the Fish DAC codec geometry from a parsed `config.json`.
    ///
    /// Official `fishaudio/s2-pro` checkpoints omit `codec_config` and always
    /// use [`Self::s2_pro()`] with `sample_rate` synced to the top-level
    /// `sample_rate` (defaulting to `44100`). Synthetic checkpoints may specify
    /// an explicit `codec_config` object.
    pub fn from_config_value(raw: &serde_json::Value) -> Result<Self> {
        let mut cfg = match raw.get("codec_config") {
            Some(v) if !v.is_null() => serde_json::from_value::<Self>(v.clone()).map_err(|e| {
                Error::from_reason(format!("Invalid Fish S2-Pro codec_config: {e}"))
            })?,
            _ => Self::s2_pro(),
        };
        let top_level_sr = match raw.get("sample_rate") {
            None | Some(serde_json::Value::Null) => 44100u32,
            Some(v) => {
                let sr_u64 = v.as_u64().ok_or_else(|| {
                    Error::from_reason("Fish S2-Pro sample_rate must be a positive integer")
                })?;
                u32::try_from(sr_u64)
                    .map_err(|_| Error::from_reason("Fish S2-Pro sample_rate exceeds u32"))?
            }
        };
        cfg.sample_rate = top_level_sr;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Load and validate the resolved Fish DAC codec geometry from `dir/config.json`.
    pub fn load_from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let bytes = std::fs::read(&path)
            .map_err(|e| Error::from_reason(format!("{}: {e}", path.display())))?;
        let raw: serde_json::Value = serde_json::from_slice(&bytes)
            .map_err(|e| Error::from_reason(format!("{}: {e}", path.display())))?;
        Self::from_config_value(&raw)
    }

    pub fn validate(&self) -> Result<()> {
        if self.sample_rate == 0
            || self.encoder_dim <= 0
            || self.encoder_rates.is_empty()
            || self.encoder_rates.len() != self.encoder_transformer_layers.len()
            || self.encoder_rates.iter().any(|&r| r <= 0)
            || self.latent_dim <= 0
            || self.decoder_dim <= 0
            || self.decoder_rates.is_empty()
            || self.decoder_rates.iter().any(|&r| r <= 0)
            || self.semantic_codebook_size == 0
            || (self.n_residual_codebooks > 0 && self.residual_codebook_size == 0)
            || self.codebook_dim <= 0
            || self.downsample_factor.is_empty()
            || self.downsample_factor.iter().any(|&r| r <= 0)
            || self.pre_post_n_head == 0
            || self.pre_post_head_dim <= 0
            || self.pre_post_head_dim % 2 != 0
            || self.pre_post_intermediate <= 0
            || self.pre_post_window == 0
            || self.encoder_transformer_window == 0
            || !self.transformer_rope_base.is_finite()
            || self.transformer_rope_base <= 0.0
            || !self.transformer_norm_eps.is_finite()
            || self.transformer_norm_eps <= 0.0
        {
            return Err(Error::from_reason("Invalid FishDacConfig geometry"));
        }

        let mut enc_dim = self.encoder_dim;
        for &n_t_layer in &self.encoder_transformer_layers {
            enc_dim = enc_dim
                .checked_mul(2)
                .ok_or_else(|| Error::from_reason("Invalid FishDacConfig encoder_dim overflow"))?;
            if n_t_layer > 0 {
                let head_dim = if enc_dim >= 64 && enc_dim % 64 == 0 {
                    64
                } else {
                    (enc_dim / 2).max(2)
                };
                if head_dim <= 0 || head_dim % 2 != 0 || enc_dim % head_dim != 0 {
                    return Err(Error::from_reason(
                        "Invalid FishDacConfig encoder transformer head geometry",
                    ));
                }
            }
        }

        let mut dec_dim = self.decoder_dim;
        for _ in &self.decoder_rates {
            if dec_dim <= 1 || dec_dim % 2 != 0 {
                return Err(Error::from_reason(
                    "Invalid FishDacConfig decoder_dim for decoder_rates",
                ));
            }
            dec_dim /= 2;
        }

        Ok(())
    }
}

fn extra_padding_for_conv1d(length: i64, eff_kernel: i64, stride: i64, pad_total: i64) -> i64 {
    let n_frames = (length - eff_kernel + pad_total) as f64 / (stride as f64) + 1.0;
    let ideal_length = (n_frames.ceil() as i64 - 1) * stride + (eff_kernel - pad_total);
    (ideal_length - length).max(0)
}

#[inline]
fn rms_residual_add(norm: &RMSNorm, x: &MxArray, res: &MxArray) -> Result<(MxArray, MxArray)> {
    if let Some(pair) = norm.forward_residual_add(x, res) {
        return Ok(pair);
    }
    let h = x.add(res)?;
    let normed = norm.forward(&h)?;
    Ok((h, normed))
}

fn build_sliding_window_mask_f32(seqlen: i64, visible_prev: i64, window: usize) -> Result<MxArray> {
    let total = visible_prev + seqlen;
    let win = window as i64;
    let mut data = vec![0.0f32; (seqlen * total) as usize];
    for row in 0..seqlen {
        let q_pos = visible_prev + row;
        let row_base = (row * total) as usize;
        for col in 0..total {
            if col > q_pos || col + win <= q_pos {
                data[row_base + col as usize] = f32::NEG_INFINITY;
            }
        }
    }
    MxArray::from_float32(&data, &[1, 1, seqlen, total])
}

/// Fused F32 Snake1d: `x + (1 / (alpha + 1e-9)) * sin(alpha * x)^2`.
pub struct Snake1d {
    alpha: MxArray,
    inv_alpha: MxArray,
}

impl Snake1d {
    fn load(w: &CodecWeights, prefix: &str, channels: i64) -> Result<Self> {
        let raw = w.get_f32(&format!("{prefix}.alpha"))?;
        let alpha = raw.reshape(&[channels])?;
        let inv_alpha = alpha.add_scalar(1e-9)?.reciprocal()?;
        Ok(Self { alpha, inv_alpha })
    }

    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        Activations::snake_beta(x, &self.alpha, &self.inv_alpha)
    }

    fn forward_with_bias(&self, x: &MxArray, bias: Option<&MxArray>) -> Result<MxArray> {
        match bias {
            Some(b) => Activations::bias_snake_beta(x, b, &self.alpha, &self.inv_alpha),
            None => self.forward(x),
        }
    }

    fn forward_with_bias_residual(
        &self,
        x: &MxArray,
        bias: Option<&MxArray>,
        residual: &MxArray,
    ) -> Result<(MxArray, MxArray)> {
        Activations::add_bias_residual_snake_beta(x, bias, residual, &self.alpha, &self.inv_alpha)
    }

    fn forward_with_bias_residual_only(
        &self,
        x: &MxArray,
        bias: Option<&MxArray>,
        residual: &MxArray,
    ) -> Result<MxArray> {
        Activations::add_bias_residual_snake_beta_only(
            x,
            bias,
            residual,
            &self.alpha,
            &self.inv_alpha,
        )
    }

    fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        out.push(&self.alpha);
        out.push(&self.inv_alpha);
    }
}

/// Strided causal 1D convolution (NLC layout `[B, T, C]`) used for batch encoding.
struct StridedCausalConv1d {
    conv: Conv1d,
    eff_kernel: i64,
    stride: i64,
    pad_left: i64,
    weight_ref: MxArray,
    bias_ref: Option<MxArray>,
}

impl StridedCausalConv1d {
    #[allow(clippy::too_many_arguments)]
    fn load(
        w: &CodecWeights,
        prefix: &str,
        in_channels: i64,
        out_channels: i64,
        kernel_size: i64,
        stride: i64,
        dilation: i64,
        groups: i64,
    ) -> Result<Self> {
        let (weight, bias) = w.conv1d(
            prefix,
            false,
            out_channels,
            kernel_size,
            in_channels / groups,
        )?;
        let conv = Conv1d::from_weights(
            &weight,
            bias.as_ref(),
            Some(stride as u32),
            Some(0),
            Some(dilation as u32),
            Some(groups as u32),
        )?;
        let eff_kernel = (kernel_size - 1) * dilation + 1;
        let pad_left = eff_kernel - stride;
        Ok(Self {
            conv,
            eff_kernel,
            stride,
            pad_left,
            weight_ref: weight,
            bias_ref: bias,
        })
    }

    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let length = x.shape_at(1)?;
        let extra = extra_padding_for_conv1d(length, self.eff_kernel, self.stride, self.pad_left);
        let padded = if self.pad_left > 0 || extra > 0 {
            x.pad(&[0, 0, self.pad_left as i32, extra as i32, 0, 0], 0.0)?
        } else {
            x.clone()
        };
        self.conv.forward(&padded)
    }

    fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        out.push(&self.weight_ref);
        if let Some(b) = &self.bias_ref {
            out.push(b);
        }
    }
}

/// Streaming-capable stride-1 causal residual unit (`Snake -> k=7 dil -> Snake -> k=1`).
struct ResidualUnit {
    snake1: Snake1d,
    conv1: CausalConv1d,
    snake2: Snake1d,
    conv2: CausalConv1d,
}

#[derive(Default, Clone)]
pub struct ResidualUnitState {
    conv1: ConvState,
    conv2: ConvState,
}

impl ResidualUnit {
    fn load(w: &CodecWeights, prefix: &str, dim: i64, dilation: u32) -> Result<Self> {
        let snake1 = Snake1d::load(w, &format!("{prefix}.block.0"), dim)?;
        let (w1, b1) = w.conv1d(&format!("{prefix}.block.1"), false, dim, 7, dim)?;
        let conv1 = CausalConv1d::new_deferred(&w1, b1.as_ref(), dilation, 1)?;
        let snake2 = Snake1d::load(w, &format!("{prefix}.block.2"), dim)?;
        let (w2, b2) = w.conv1d(&format!("{prefix}.block.3"), false, dim, 1, dim)?;
        let conv2 = CausalConv1d::new_deferred(&w2, b2.as_ref(), 1, 1)?;
        Ok(Self {
            snake1,
            conv1,
            snake2,
            conv2,
        })
    }

    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let mut state = ResidualUnitState::default();
        self.step(x, &mut state)
    }

    fn step(&self, x: &MxArray, state: &mut ResidualUnitState) -> Result<MxArray> {
        let y = self.snake1.forward(x)?;
        let y = self.conv1.step_without_bias(&y, &mut state.conv1)?;
        let y = self.snake2.forward_with_bias(&y, self.conv1.bias())?;
        let y = self.conv2.step(&y, &mut state.conv2)?;
        x.add(&y)
    }

    fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        self.snake1.collect_derived(out);
        if let Some(w) = self.conv1.gemm_weight_ref() {
            out.push(w);
        }
        if let Some(b) = self.conv1.bias() {
            out.push(b);
        }
        self.snake2.collect_derived(out);
        if let Some(w) = self.conv2.gemm_weight_ref() {
            out.push(w);
        }
        if let Some(b) = self.conv2.bias() {
            out.push(b);
        }
    }
}

/// Fold an output-channel scale vector `[dim]` into a dense F32 `Linear`
/// layer's weight (`W * scale[:, None]`) and optional bias (`b * scale`) at
/// load time: `(x @ W^T + b) * scale == x @ (W * scale[:, None])^T + b * scale`.
fn fold_linear_output_scale(linear: &Linear, scale: &MxArray, dim: i64) -> Result<Linear> {
    let scale_col = scale.reshape(&[dim, 1])?;
    let folded_w = linear.weight_ref().mul(&scale_col)?;
    let folded_b = linear.bias_ref().map(|b| b.mul(scale)).transpose()?;
    Linear::from_weights(&folded_w, folded_b.as_ref())
}

/// ConvNeXt block (`CausalConv1d(k=7, dw) -> LayerNorm(1e-6) -> pw1+bias_gelu -> pw2_folded + x`),
/// with LayerScale `gamma` folded into `pwconv2` weight and bias at load time.
struct ConvNeXtBlock {
    dwconv: CausalConv1d,
    dw_weight: MxArray,
    norm: LayerNorm,
    norm_weight: MxArray,
    norm_bias: MxArray,
    pwconv1: Linear,
    pwconv2: Linear,
}

impl ConvNeXtBlock {
    fn load(w: &CodecWeights, prefix: &str, dim: i64) -> Result<Self> {
        let (dw_w, dw_b) = w.conv1d(&format!("{prefix}.dwconv"), false, dim, 7, 1)?;
        let dwconv = CausalConv1d::new_deferred(&dw_w, dw_b.as_ref(), 1, dim as u32)?;
        let norm = w.layer_norm_f32(&format!("{prefix}.norm"), dim, 1e-6)?;
        let norm_weight = norm.get_weight();
        let norm_bias = norm.get_bias();
        let pwconv1 = w.linear_f32(&format!("{prefix}.pwconv1"), dim * 4, dim)?;
        let pwconv2_raw = w.linear_f32(&format!("{prefix}.pwconv2"), dim, dim * 4)?;
        let gamma = w.get_f32(&format!("{prefix}.gamma"))?;
        if gamma.shape()?.as_ref() != [dim] {
            return Err(Error::from_reason(format!(
                "Fish DAC ConvNeXt '{prefix}.gamma': expected [{dim}], got {:?}",
                gamma.shape()?.as_ref()
            )));
        }
        let pwconv2 = fold_linear_output_scale(&pwconv2_raw, &gamma, dim)?;
        Ok(Self {
            dwconv,
            dw_weight: dw_w,
            norm,
            norm_weight,
            norm_bias,
            pwconv1,
            pwconv2,
        })
    }

    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let mut state = ConvState::default();
        self.step(x, &mut state)
    }

    fn step(&self, x: &MxArray, state: &mut ConvState) -> Result<MxArray> {
        let h = self.dwconv.step(x, state)?;
        let h = self.norm.forward(&h)?;
        let pw1_mm = h.matmul(self.pwconv1.weight_t_ref())?;
        let h = match self.pwconv1.bias_ref() {
            Some(bias) => Activations::bias_gelu_exact(&pw1_mm, bias)?,
            None => Activations::gelu_exact(&pw1_mm)?,
        };
        let h = self.pwconv2.forward(&h)?;
        x.add(&h)
    }

    fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        out.push(&self.dw_weight);
        if let Some(b) = self.dwconv.bias() {
            out.push(b);
        }
        out.push(&self.norm_weight);
        out.push(&self.norm_bias);
        self.pwconv1.collect_resident(out, true);
        self.pwconv2.collect_resident(out, true);
    }
}

struct DacTransformerBlock {
    wqkv: Linear,
    /// Attention output projection with `attention_layer_scale.gamma` folded at load time.
    wo: Linear,
    w13: Linear,
    /// FFN down projection with `ffn_layer_scale.gamma` folded at load time.
    w2: Linear,
    attention_norm: RMSNorm,
    ffn_norm: RMSNorm,
    n_head: i64,
    head_dim: i64,
    scale: f64,
    rope: RoPE,
}

impl DacTransformerBlock {
    #[allow(clippy::too_many_arguments)]
    fn load(
        w: &CodecWeights,
        prefix: &str,
        dim: i64,
        n_head: usize,
        head_dim: i64,
        intermediate: i64,
        norm_eps: f64,
        rope_base: f64,
    ) -> Result<Self> {
        let q_size = (n_head as i64) * head_dim;
        let total_qkv = 3 * q_size;
        let wqkv = w.linear_f32(&format!("{prefix}.attention.wqkv"), total_qkv, dim)?;
        let wo_raw = w.linear_f32(&format!("{prefix}.attention.wo"), dim, q_size)?;
        let w1 = w.linear_f32(&format!("{prefix}.feed_forward.w1"), intermediate, dim)?;
        let w2_raw = w.linear_f32(&format!("{prefix}.feed_forward.w2"), dim, intermediate)?;
        let w3 = w.linear_f32(&format!("{prefix}.feed_forward.w3"), intermediate, dim)?;
        let w13 = Linear::try_stack_output(&w1, &w3)?.ok_or_else(|| {
            Error::from_reason(format!(
                "Fish DAC transformer '{prefix}' w1/w3 cannot be stacked"
            ))
        })?;
        let attention_norm = w.rms_norm_f32(&format!("{prefix}.attention_norm"), dim, norm_eps)?;
        let ffn_norm = w.rms_norm_f32(&format!("{prefix}.ffn_norm"), dim, norm_eps)?;
        let attention_layer_scale = w.get_f32(&format!("{prefix}.attention_layer_scale.gamma"))?;
        let ffn_layer_scale = w.get_f32(&format!("{prefix}.ffn_layer_scale.gamma"))?;
        if attention_layer_scale.shape()?.as_ref() != [dim]
            || ffn_layer_scale.shape()?.as_ref() != [dim]
        {
            return Err(Error::from_reason(format!(
                "Fish DAC LayerScale '{prefix}': expected [{dim}]"
            )));
        }
        let wo = fold_linear_output_scale(&wo_raw, &attention_layer_scale, dim)?;
        let w2 = fold_linear_output_scale(&w2_raw, &ffn_layer_scale, dim)?;
        // CRITICAL: Fish DAC uses traditional/interleaved RoPE (base=10000.0).
        let rope = RoPE::new(head_dim as i32, Some(true), Some(rope_base), None);
        Ok(Self {
            wqkv,
            wo,
            w13,
            w2,
            attention_norm,
            ffn_norm,
            n_head: n_head as i64,
            head_dim,
            scale: 1.0 / (head_dim as f64).sqrt(),
            rope,
        })
    }

    fn project_qkv_rope(
        &self,
        x: &MxArray,
        position: i32,
        hoisted_offsets: Option<&MxArray>,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        let shape = x.shape()?;
        let (bsz, seqlen) = (shape[0], shape[1]);
        let q_size = self.n_head * self.head_dim;
        let qkv = self.wqkv.forward(x)?;
        let q_bthd =
            qkv.slice_axis(2, 0, q_size)?
                .reshape(&[bsz, seqlen, self.n_head, self.head_dim])?;
        let k_bthd = qkv.slice_axis(2, q_size, 2 * q_size)?.reshape(&[
            bsz,
            seqlen,
            self.n_head,
            self.head_dim,
        ])?;
        let v_bthd = qkv.slice_axis(2, 2 * q_size, 3 * q_size)?.reshape(&[
            bsz,
            seqlen,
            self.n_head,
            self.head_dim,
        ])?;
        self.finish_qkv_rope_from_bthd(q_bthd, k_bthd, v_bthd, bsz, position, hoisted_offsets)
    }

    fn finish_qkv_rope_from_bthd(
        &self,
        q_bthd: MxArray,
        k_bthd: MxArray,
        v_bthd: MxArray,
        bsz: i64,
        position: i32,
        hoisted_offsets: Option<&MxArray>,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        let v = v_bthd.transpose(Some(&[0, 2, 1, 3]))?;

        if self.head_dim % 32 == 0
            && (crate::accelerator::metal_ops_available()
                || crate::accelerator::cuda_ops_available())
        {
            let owned_offsets;
            let offsets = match hoisted_offsets {
                Some(arr) => arr,
                None => {
                    let bsz_usize = usize::try_from(bsz).map_err(|_| {
                        Error::from_reason("Fish DAC transformer: negative batch size")
                    })?;
                    owned_offsets = MxArray::from_int32(&vec![position; bsz_usize], &[bsz])?;
                    &owned_offsets
                }
            };
            if let Some((q, k)) = self
                .rope
                .fused_qk_norm_rope(&q_bthd, &k_bthd, None, None, offsets)?
            {
                return Ok((q, k, v));
            }
        }

        let q = self
            .rope
            .forward(&q_bthd.transpose(Some(&[0, 2, 1, 3]))?, Some(position))?;
        let k = self
            .rope
            .forward(&k_bthd.transpose(Some(&[0, 2, 1, 3]))?, Some(position))?;
        Ok((q, k, v))
    }

    fn ffn_delta(&self, h_stream: &MxArray, attn_delta: &MxArray) -> Result<(MxArray, MxArray)> {
        let (h, normed) = rms_residual_add(&self.ffn_norm, h_stream, attn_delta)?;
        let gate_up = self.w13.forward(&normed)?;
        let ffn_delta = self
            .w2
            .forward(&Activations::swiglu_from_stacked(&gate_up)?)?;
        Ok((h, ffn_delta))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_batch_residual(
        &self,
        x: &MxArray,
        pending_delta: Option<&MxArray>,
        rope_offsets: Option<&MxArray>,
        mask: Option<&MxArray>,
        use_causal_fast: bool,
        use_cuda_windowed: bool,
        window_size: usize,
    ) -> Result<(MxArray, MxArray)> {
        let shape = x.shape()?;
        let (bsz, seqlen) = (shape[0], shape[1]);
        let (stream, normed) = match pending_delta {
            Some(delta) => rms_residual_add(&self.attention_norm, x, delta)?,
            None => (x.clone(), self.attention_norm.forward(x)?),
        };
        let (q, k, v) = self.project_qkv_rope(&normed, 0, rope_offsets)?;
        let attn = if use_cuda_windowed {
            scaled_dot_product_attention_windowed(
                &q,
                &k,
                &v,
                self.scale,
                window_size as i32,
                "causal",
                None,
            )?
        } else if use_causal_fast {
            scaled_dot_product_attention_causal(&q, &k, &v, self.scale)?
        } else {
            scaled_dot_product_attention(&q, &k, &v, self.scale, mask)?
        };
        let attn = attn.transpose(Some(&[0, 2, 1, 3]))?.reshape(&[
            bsz,
            seqlen,
            self.n_head * self.head_dim,
        ])?;
        let attn_delta = self.wo.forward(&attn)?;
        self.ffn_delta(&stream, &attn_delta)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_residual(
        &self,
        x: &MxArray,
        pending_delta: Option<&MxArray>,
        position: i32,
        rope_offsets: Option<&MxArray>,
        mask: Option<&MxArray>,
        cache: &mut KVCache,
        window_size: usize,
        use_cuda_windowed: bool,
    ) -> Result<(MxArray, MxArray)> {
        let shape = x.shape()?;
        let (bsz, seqlen) = (shape[0], shape[1]);
        let (stream, normed) = match pending_delta {
            Some(delta) => rms_residual_add(&self.attention_norm, x, delta)?,
            None => (x.clone(), self.attention_norm.forward(x)?),
        };
        let prev = i64::from(cache.get_offset());
        let key_start = (prev - window_size.saturating_sub(1) as i64).max(0);
        let visible_prev = prev - key_start;
        let total = visible_prev + seqlen;

        let (q, k_vis, v_vis) = if crate::accelerator::cuda_ops_available()
            && !self.rope.has_custom_freqs()
            && self.head_dim % 32 == 0
        {
            let q_size = self.n_head * self.head_dim;
            let qkv = self.wqkv.forward(&normed)?;
            let q_bthd = qkv.slice_axis(2, 0, q_size)?.reshape(&[
                bsz,
                seqlen,
                self.n_head,
                self.head_dim,
            ])?;
            let k_bthd = qkv.slice_axis(2, q_size, 2 * q_size)?.reshape(&[
                bsz,
                seqlen,
                self.n_head,
                self.head_dim,
            ])?;
            let v_bthd = qkv.slice_axis(2, 2 * q_size, 3 * q_size)?.reshape(&[
                bsz,
                seqlen,
                self.n_head,
                self.head_dim,
            ])?;
            if let Some((q, k_all, v_all)) = cache.qk_norm_rope_update_and_fetch_ext(
                &q_bthd,
                &k_bthd,
                &v_bthd,
                None,
                None,
                position,
                0.0,
                self.rope.base(),
                self.rope.scale(),
                self.rope.dims(),
                self.rope.traditional(),
                false,
            )? {
                let new_offset = i64::from(cache.get_offset());
                let (k_vis, v_vis) = if key_start == 0 {
                    (k_all, v_all)
                } else {
                    (
                        k_all.slice_axis(2, key_start, new_offset)?,
                        v_all.slice_axis(2, key_start, new_offset)?,
                    )
                };
                (q, k_vis, v_vis)
            } else {
                let (q, k, v) = self.finish_qkv_rope_from_bthd(
                    q_bthd,
                    k_bthd,
                    v_bthd,
                    bsz,
                    position,
                    rope_offsets,
                )?;
                cache.store_block(&KvBlock::Bf16 { keys: k, values: v })?;
                let new_offset = i64::from(cache.get_offset());
                let k_vis = cache
                    .keys_ref()
                    .ok_or_else(|| Error::from_reason("Fish DAC KV keys missing after store"))?
                    .slice_axis(2, key_start, new_offset)?;
                let v_vis = cache
                    .values_ref()
                    .ok_or_else(|| Error::from_reason("Fish DAC KV values missing after store"))?
                    .slice_axis(2, key_start, new_offset)?;
                (q, k_vis, v_vis)
            }
        } else {
            let (q, k, v) = self.project_qkv_rope(&normed, position, rope_offsets)?;
            cache.store_block(&KvBlock::Bf16 { keys: k, values: v })?;
            let new_offset = i64::from(cache.get_offset());
            let k_vis = cache
                .keys_ref()
                .ok_or_else(|| Error::from_reason("Fish DAC KV keys missing after store"))?
                .slice_axis(2, key_start, new_offset)?;
            let v_vis = cache
                .values_ref()
                .ok_or_else(|| Error::from_reason("Fish DAC KV values missing after store"))?
                .slice_axis(2, key_start, new_offset)?;
            (q, k_vis, v_vis)
        };

        let attn = if use_cuda_windowed {
            scaled_dot_product_attention_windowed(
                &q,
                &k_vis,
                &v_vis,
                self.scale,
                window_size as i32,
                "causal",
                None,
            )?
        } else if total <= window_size as i64 {
            if seqlen == 1 {
                scaled_dot_product_attention(&q, &k_vis, &v_vis, self.scale, None)?
            } else {
                scaled_dot_product_attention_causal(&q, &k_vis, &v_vis, self.scale)?
            }
        } else {
            scaled_dot_product_attention(&q, &k_vis, &v_vis, self.scale, mask)?
        };

        if cache.get_offset() as usize >= window_size.saturating_add(SLIDING_TRIM_SLACK) {
            cache.retain_recent(window_size.saturating_sub(1))?;
        }

        let attn = attn.transpose(Some(&[0, 2, 1, 3]))?.reshape(&[
            bsz,
            seqlen,
            self.n_head * self.head_dim,
        ])?;
        let attn_delta = self.wo.forward(&attn)?;
        self.ffn_delta(&stream, &attn_delta)
    }

    fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        self.wqkv.collect_resident(out, true);
        self.wo.collect_resident(out, true);
        self.w13.collect_resident(out, true);
        self.w2.collect_resident(out, true);
        out.push(self.attention_norm.weight_ref());
        out.push(self.ffn_norm.weight_ref());
    }
}

/// Sliding-window causal transformer with interleaved RoPE and rolling KV cache.
pub struct WindowLimitedTransformer {
    layers: Vec<DacTransformerBlock>,
    norm: RMSNorm,
    window_size: usize,
}

pub struct WindowTransformerState {
    caches: Vec<KVCache>,
    position: i32,
    /// Cached `[1, 1, seqlen, visible_prev + seqlen]` F32 sliding-window mask
    /// keyed by `(seqlen, visible_prev)` to avoid rebuilding identical steady-state
    /// masks on every streaming chunk.
    cached_mask: Option<(i64, i64, MxArray)>,
}

impl WindowTransformerState {
    fn new(n_layers: usize, window_size: usize) -> Self {
        let initial_cap = window_size.saturating_add(SLIDING_TRIM_SLACK) as i64;
        let mut caches = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let mut cache =
                KVCache::with_growth_step(SLIDING_TRIM_SLACK).unwrap_or_else(|_| KVCache::new());
            let _ = cache.reserve(initial_cap);
            caches.push(cache);
        }
        Self {
            caches,
            position: 0,
            cached_mask: None,
        }
    }

    fn retained_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        for cache in &self.caches {
            if let Some(k) = cache.keys_ref() {
                out.push(k);
            }
            if let Some(v) = cache.values_ref() {
                out.push(v);
            }
        }
    }
}

impl WindowLimitedTransformer {
    #[allow(clippy::too_many_arguments)]
    fn load(
        w: &CodecWeights,
        prefix: &str,
        n_layer: usize,
        dim: i64,
        n_head: usize,
        head_dim: i64,
        intermediate: i64,
        window_size: usize,
        norm_eps: f64,
        rope_base: f64,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            layers.push(DacTransformerBlock::load(
                w,
                &format!("{prefix}.layers.{i}"),
                dim,
                n_head,
                head_dim,
                intermediate,
                norm_eps,
                rope_base,
            )?);
        }
        let norm = w.rms_norm_f32(&format!("{prefix}.norm"), dim, norm_eps)?;
        Ok(Self {
            layers,
            norm,
            window_size,
        })
    }

    fn new_state(&self) -> WindowTransformerState {
        WindowTransformerState::new(self.layers.len(), self.window_size)
    }

    fn use_cuda_windowed_sdpa(&self) -> bool {
        crate::accelerator::cuda_ops_available()
            && self.window_size >= 1
            && self.window_size <= i32::MAX as usize
            && self
                .layers
                .first()
                .is_some_and(|l| l.head_dim == 64 || l.head_dim == 128)
    }

    fn hoist_rope_offsets(&self, bsz: i64, position: i32) -> Result<Option<MxArray>> {
        if !(crate::accelerator::metal_ops_available() || crate::accelerator::cuda_ops_available())
            || !self.layers.first().is_some_and(|l| l.head_dim % 32 == 0)
        {
            return Ok(None);
        }
        let bsz_usize = usize::try_from(bsz)
            .map_err(|_| Error::from_reason("WindowLimitedTransformer: negative batch size"))?;
        Ok(Some(MxArray::from_int32(
            &vec![position; bsz_usize],
            &[bsz],
        )?))
    }

    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let shape = x.shape()?;
        let (bsz, seqlen) = (shape[0], shape[1]);
        if seqlen == 0 {
            return Err(Error::from_reason(
                "WindowLimitedTransformer requires non-empty sequence",
            ));
        }
        let use_cuda_windowed = self.use_cuda_windowed_sdpa();
        let use_causal_fast = seqlen <= self.window_size as i64;
        let mask = if use_cuda_windowed || use_causal_fast {
            None
        } else {
            Some(build_sliding_window_mask_f32(seqlen, 0, self.window_size)?)
        };
        let rope_offsets = self.hoist_rope_offsets(bsz, 0)?;
        let mut stream = x.clone();
        let mut pending: Option<MxArray> = None;
        for layer in &self.layers {
            let (next_stream, next_delta) = layer.forward_batch_residual(
                &stream,
                pending.as_ref(),
                rope_offsets.as_ref(),
                mask.as_ref(),
                use_causal_fast,
                use_cuda_windowed,
                self.window_size,
            )?;
            stream = next_stream;
            pending = Some(next_delta);
        }
        match pending {
            Some(delta) => Ok(rms_residual_add(&self.norm, &stream, &delta)?.1),
            None => self.norm.forward(&stream),
        }
    }

    fn step(&self, x: &MxArray, state: &mut WindowTransformerState) -> Result<MxArray> {
        if state.caches.len() != self.layers.len() {
            return Err(Error::from_reason(
                "WindowTransformerState layer count mismatch",
            ));
        }
        let shape = x.shape()?;
        let (bsz, seqlen) = (shape[0], shape[1]);
        if seqlen == 0 {
            return Err(Error::from_reason(
                "WindowLimitedTransformer::step requires non-empty sequence",
            ));
        }
        let prev = state
            .caches
            .first()
            .map_or(0, |c| i64::from(c.get_offset()));
        let key_start = (prev - self.window_size.saturating_sub(1) as i64).max(0);
        let visible_prev = prev - key_start;
        let total = visible_prev + seqlen;

        let use_cuda_windowed = self.use_cuda_windowed_sdpa();
        let mask: Option<MxArray> = if use_cuda_windowed || total <= self.window_size as i64 {
            None
        } else if let Some((m_seq, m_prev, cached)) = &state.cached_mask
            && *m_seq == seqlen
            && *m_prev == visible_prev
        {
            Some(cached.clone())
        } else {
            let built = build_sliding_window_mask_f32(seqlen, visible_prev, self.window_size)?;
            if visible_prev == self.window_size.saturating_sub(1) as i64 {
                state.cached_mask = Some((seqlen, visible_prev, built.clone()));
            }
            Some(built)
        };

        let pos = state.position;
        let rope_offsets = if crate::accelerator::cuda_ops_available()
            && self
                .layers
                .first()
                .is_some_and(|l| !l.rope.has_custom_freqs() && l.head_dim % 32 == 0)
        {
            None
        } else {
            self.hoist_rope_offsets(bsz, pos)?
        };
        let mut stream = x.clone();
        let mut pending: Option<MxArray> = None;
        for (layer, cache) in self.layers.iter().zip(state.caches.iter_mut()) {
            let (next_stream, next_delta) = layer.step_residual(
                &stream,
                pending.as_ref(),
                pos,
                rope_offsets.as_ref(),
                mask.as_ref(),
                cache,
                self.window_size,
                use_cuda_windowed,
            )?;
            stream = next_stream;
            pending = Some(next_delta);
        }
        state.position = state
            .position
            .checked_add(seqlen as i32)
            .ok_or_else(|| Error::from_reason("Fish DAC transformer position overflow"))?;
        match pending {
            Some(delta) => Ok(rms_residual_add(&self.norm, &stream, &delta)?.1),
            None => self.norm.forward(&stream),
        }
    }

    fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        for layer in &self.layers {
            layer.collect_derived(out);
        }
        out.push(self.norm.weight_ref());
    }
}

/// Encode-only side of a single codebook vector quantizer (`in_proj` + normalized
/// codebook distance terms). Reuses `QuantizerDecode`'s pre-projected tables for
/// residual subtraction so `out_proj` is never duplicated.
struct VectorQuantizeEncoder {
    in_proj: Linear,
    codebook_norm_t: MxArray,
    codebook_norm_sq: MxArray,
    codebook_dim: i64,
}

impl VectorQuantizeEncoder {
    fn load(
        w: &CodecWeights,
        prefix: &str,
        input_dim: i64,
        codebook_size: usize,
        codebook_dim: i64,
    ) -> Result<Self> {
        let (in_w, in_b) = w.conv1d(
            &format!("{prefix}.in_proj"),
            false,
            codebook_dim,
            1,
            input_dim,
        )?;
        let in_proj =
            Linear::from_weights(&in_w.reshape(&[codebook_dim, input_dim])?, in_b.as_ref())?;

        let codebook = w.get_f32(&format!("{prefix}.codebook.weight"))?;
        if codebook.shape()?.as_ref() != [codebook_size as i64, codebook_dim] {
            return Err(Error::from_reason(format!(
                "Fish DAC codebook '{prefix}': expected [{codebook_size}, {codebook_dim}], got {:?}",
                codebook.shape()?.as_ref()
            )));
        }
        let eps = MxArray::scalar_float(1e-12)?;
        let cb_l2 = codebook
            .square()?
            .sum(Some(&[1]), Some(true))?
            .sqrt()?
            .maximum(&eps)?;
        let codebook_norm = codebook.div(&cb_l2)?;
        let codebook_norm_sq = codebook_norm
            .square()?
            .sum(Some(&[1]), Some(true))?
            .transpose(Some(&[1, 0]))?;
        let codebook_norm_t = codebook_norm.transpose(Some(&[1, 0]))?;

        Ok(Self {
            in_proj,
            codebook_norm_t,
            codebook_norm_sq,
            codebook_dim,
        })
    }

    /// Encode `[B, T, input_dim]` -> `indices [B, T]` i32.
    fn encode_indices(&self, z: &MxArray) -> Result<MxArray> {
        let shape = z.shape()?;
        let (bsz, seqlen) = (shape[0], shape[1]);
        let z_e = self.in_proj.forward(z)?;
        let flat = z_e.reshape(&[bsz * seqlen, self.codebook_dim])?;
        let eps = MxArray::scalar_float(1e-12)?;
        let enc_l2 = flat
            .square()?
            .sum(Some(&[1]), Some(true))?
            .sqrt()?
            .maximum(&eps)?;
        let enc_norm = flat.div(&enc_l2)?;
        let enc_sq = enc_norm.square()?.sum(Some(&[1]), Some(true))?;
        let cross = enc_norm.matmul(&self.codebook_norm_t)?.mul_scalar(2.0)?;
        let dist = enc_sq.sub(&cross)?.add(&self.codebook_norm_sq)?;
        dist.argmin(1, Some(false))?
            .astype(DType::Int32)?
            .reshape(&[bsz, seqlen])
    }

    fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        self.in_proj.collect_resident(out, true);
        out.push(&self.codebook_norm_t);
        out.push(&self.codebook_norm_sq);
    }
}

/// Load a single codebook's pre-projected decode table (`codebook @ out_proj.weight^T`
/// of shape `[codebook_size, input_dim]`) plus its optional `out_proj.bias` (`[input_dim]`).
fn load_preprojected_codebook(
    w: &CodecWeights,
    prefix: &str,
    input_dim: i64,
    codebook_size: usize,
    codebook_dim: i64,
) -> Result<(MxArray, Option<MxArray>)> {
    let (out_w, out_b) = w.conv1d(
        &format!("{prefix}.out_proj"),
        false,
        input_dim,
        1,
        codebook_dim,
    )?;
    let out_w_t = out_w
        .reshape(&[input_dim, codebook_dim])?
        .transpose(Some(&[1, 0]))?;
    let codebook = w.get_f32(&format!("{prefix}.codebook.weight"))?;
    if codebook.shape()?.as_ref() != [codebook_size as i64, codebook_dim] {
        return Err(Error::from_reason(format!(
            "Fish DAC codebook '{prefix}': expected [{codebook_size}, {codebook_dim}], got {:?}",
            codebook.shape()?.as_ref()
        )));
    }
    let projected = codebook.matmul(&out_w_t)?;
    Ok((projected, out_b))
}

struct StackedResidualTables {
    /// `[n_residual * res_codebook_size, latent_dim]` pre-projected F32 table.
    table: MxArray,
    /// `[1, n_residual, 1]` i32 offsets (`0, res_size, 2 * res_size, ...`).
    offsets: MxArray,
    /// Per-book `out_proj` bias (used only during lazy `encode()` residual subtraction).
    biases: Vec<Option<MxArray>>,
    codebook_size: usize,
    n_residual: usize,
}

struct DownsampleStage {
    conv: StridedCausalConv1d,
    convnext: ConvNeXtBlock,
}

struct UpsampleStage {
    trans_conv: CausalTransposeConv1d,
    convnext: ConvNeXtBlock,
}

#[derive(Default, Clone)]
pub struct UpsampleStageState {
    trans_conv: ConvState,
    convnext: ConvState,
}

/// Decode side of `DownsampleResidualVectorQuantize`: pre-projected F32 RVQ
/// lookup tables + `post_module` + `upsample`. Loaded eagerly at model startup.
struct QuantizerDecode {
    sem_table: MxArray,
    sem_bias: Option<MxArray>,
    sem_codebook_size: usize,
    res_stacked: Option<StackedResidualTables>,
    /// `bias_prefix_sums[k]` holds the summed `out_proj.bias` of codebooks `0..=k`.
    bias_prefix_sums: Vec<Option<MxArray>>,
    upsample: Vec<UpsampleStage>,
    post_module: WindowLimitedTransformer,
}

pub struct QuantizerDecodeState {
    post_module: WindowTransformerState,
    upsample: Vec<UpsampleStageState>,
}

impl QuantizerDecodeState {
    fn retained_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        self.post_module.retained_arrays(out);
        for stage in &self.upsample {
            if let Some(h) = &stage.trans_conv.history {
                out.push(h);
            }
            if let Some(h) = &stage.convnext.history {
                out.push(h);
            }
        }
    }
}

impl QuantizerDecode {
    fn load(w: &CodecWeights, cfg: &FishDacConfig) -> Result<Self> {
        let (sem_table, sem_bias) = load_preprojected_codebook(
            w,
            "quantizer.semantic_quantizer.quantizers.0",
            cfg.latent_dim,
            cfg.semantic_codebook_size,
            cfg.codebook_dim,
        )?;

        let mut bias_prefix_sums: Vec<Option<MxArray>> =
            Vec::with_capacity(1 + cfg.n_residual_codebooks);
        let mut running_bias: Option<MxArray> = sem_bias.clone();
        bias_prefix_sums.push(running_bias.clone());

        let res_stacked = if cfg.n_residual_codebooks > 0 {
            let mut tables = Vec::with_capacity(cfg.n_residual_codebooks);
            let mut biases = Vec::with_capacity(cfg.n_residual_codebooks);
            for i in 0..cfg.n_residual_codebooks {
                let (tbl, bias) = load_preprojected_codebook(
                    w,
                    &format!("quantizer.quantizer.quantizers.{i}"),
                    cfg.latent_dim,
                    cfg.residual_codebook_size,
                    cfg.codebook_dim,
                )?;
                if let Some(b) = &bias {
                    running_bias = Some(match &running_bias {
                        Some(acc) => acc.add(b)?,
                        None => b.clone(),
                    });
                }
                bias_prefix_sums.push(running_bias.clone());
                tables.push(tbl);
                biases.push(bias);
            }
            let table = MxArray::concatenate_many(tables.iter().collect(), Some(0))?;
            let offset_vals: Vec<i32> = (0..cfg.n_residual_codebooks)
                .map(|i| (i * cfg.residual_codebook_size) as i32)
                .collect();
            let offsets =
                MxArray::from_int32(&offset_vals, &[1, cfg.n_residual_codebooks as i64, 1])?;
            Some(StackedResidualTables {
                table,
                offsets,
                biases,
                codebook_size: cfg.residual_codebook_size,
                n_residual: cfg.n_residual_codebooks,
            })
        } else {
            None
        };

        let mut upsample = Vec::with_capacity(cfg.downsample_factor.len());
        for (idx, &factor) in cfg.downsample_factor.iter().rev().enumerate() {
            let (tw, tb) = w.conv1d(
                &format!("quantizer.upsample.{idx}.0"),
                true,
                cfg.latent_dim,
                factor,
                cfg.latent_dim,
            )?;
            let trans_conv = CausalTransposeConv1d::new_deferred(tw, tb, factor as i32)?;
            let convnext =
                ConvNeXtBlock::load(w, &format!("quantizer.upsample.{idx}.1"), cfg.latent_dim)?;
            upsample.push(UpsampleStage {
                trans_conv,
                convnext,
            });
        }

        let post_module = WindowLimitedTransformer::load(
            w,
            "quantizer.post_module",
            cfg.pre_post_n_layer,
            cfg.latent_dim,
            cfg.pre_post_n_head,
            cfg.pre_post_head_dim,
            cfg.pre_post_intermediate,
            cfg.pre_post_window,
            cfg.transformer_norm_eps,
            cfg.transformer_rope_base,
        )?;

        Ok(Self {
            sem_table,
            sem_bias,
            sem_codebook_size: cfg.semantic_codebook_size,
            res_stacked,
            bias_prefix_sums,
            upsample,
            post_module,
        })
    }

    fn new_decode_state(&self) -> QuantizerDecodeState {
        QuantizerDecodeState {
            post_module: self.post_module.new_state(),
            upsample: vec![UpsampleStageState::default(); self.upsample.len()],
        }
    }

    /// Decode a single semantic codebook (`[B, T]` i32 -> `[B, T, latent_dim]` f32)
    /// for residual subtraction during lazy `encode()`.
    fn decode_single_semantic(&self, indices: &MxArray) -> Result<MxArray> {
        let z = self.sem_table.take(indices, 0)?;
        match &self.sem_bias {
            Some(b) => z.add(b),
            None => Ok(z),
        }
    }

    /// Decode a single residual codebook `book_idx` (`[B, T]` i32 -> `[B, T, latent_dim]` f32)
    /// for residual subtraction during lazy `encode()`.
    fn decode_single_residual(&self, book_idx: usize, indices: &MxArray) -> Result<MxArray> {
        let res = self
            .res_stacked
            .as_ref()
            .ok_or_else(|| Error::from_reason("Fish DAC has no residual codebooks"))?;
        let offset = (book_idx * res.codebook_size) as i32;
        let shifted = if offset == 0 {
            indices.clone()
        } else {
            indices.add(&MxArray::scalar_int(offset)?)?
        };
        let z = res.table.take(&shifted, 0)?;
        match res.biases.get(book_idx).and_then(Option::as_ref) {
            Some(b) => z.add(b),
            None => Ok(z),
        }
    }

    /// Map `[B, num_codebooks, T]` i32 codes -> `[B, T, latent_dim]` f32 sum
    /// using pre-projected F32 lookup tables and a single summed bias addition.
    fn codes_to_latents(&self, indices: &MxArray) -> Result<MxArray> {
        let shape = indices.shape()?;
        if shape.len() != 3 {
            return Err(Error::from_reason(format!(
                "Fish DAC decode expects 3D codes [B, C, T], got {:?}",
                shape.as_ref()
            )));
        }
        let (bsz, n_books, seqlen) = (shape[0], shape[1] as usize, shape[2]);
        let max_books = 1 + self.res_stacked.as_ref().map_or(0, |r| r.n_residual);
        if n_books == 0 || n_books > max_books {
            return Err(Error::from_reason(format!(
                "Fish DAC decode: codebooks count {n_books} out of range 1..={max_books}"
            )));
        }
        let sem_max = (self.sem_codebook_size.saturating_sub(1)) as f64;
        let sem_ids = indices
            .slice_axis(1, 0, 1)?
            .reshape(&[bsz, seqlen])?
            .clip(Some(0.0), Some(sem_max))?
            .astype(DType::Int32)?;
        let mut z_q = self.sem_table.take(&sem_ids, 0)?;

        if n_books > 1 {
            let res = self
                .res_stacked
                .as_ref()
                .ok_or_else(|| Error::from_reason("Fish DAC residual codebooks missing"))?;
            let n_res = n_books - 1;
            let res_max = (res.codebook_size.saturating_sub(1)) as f64;
            let res_ids = indices
                .slice_axis(1, 1, n_books as i64)?
                .clip(Some(0.0), Some(res_max))?
                .astype(DType::Int32)?;
            let offsets = if n_res == res.n_residual {
                res.offsets.clone()
            } else {
                res.offsets.slice_axis(1, 0, n_res as i64)?
            };
            let shifted = res_ids.add(&offsets)?;
            let res_sum = res.table.take(&shifted, 0)?.sum(Some(&[1]), Some(false))?;
            z_q = z_q.add(&res_sum)?;
        }

        if let Some(bias) = self
            .bias_prefix_sums
            .get(n_books - 1)
            .and_then(Option::as_ref)
        {
            z_q = z_q.add(bias)?;
        }
        Ok(z_q)
    }

    fn decode(&self, indices: &MxArray) -> Result<MxArray> {
        let mut z = self.post_module.forward(&self.codes_to_latents(indices)?)?;
        for stage in &self.upsample {
            let mut conv_state = ConvState::default();
            z = stage.trans_conv.step(&z, &mut conv_state)?;
            z = stage.convnext.forward(&z)?;
        }
        Ok(z)
    }

    fn decode_step(&self, indices: &MxArray, state: &mut QuantizerDecodeState) -> Result<MxArray> {
        let mut z = self
            .post_module
            .step(&self.codes_to_latents(indices)?, &mut state.post_module)?;
        for (stage, stage_state) in self.upsample.iter().zip(state.upsample.iter_mut()) {
            z = stage.trans_conv.step(&z, &mut stage_state.trans_conv)?;
            z = stage.convnext.step(&z, &mut stage_state.convnext)?;
        }
        Ok(z)
    }

    fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        out.push(&self.sem_table);
        if let Some(b) = &self.sem_bias {
            out.push(b);
        }
        if let Some(res) = &self.res_stacked {
            out.push(&res.table);
            out.push(&res.offsets);
            for b in res.biases.iter().flatten() {
                out.push(b);
            }
        }
        for b in self.bias_prefix_sums.iter().flatten() {
            out.push(b);
        }
        for stage in &self.upsample {
            if let Some(w) = stage.trans_conv.gemm_weight_ref() {
                out.push(w);
            }
            if let Some(b) = stage.trans_conv.bias() {
                out.push(b);
            }
            stage.convnext.collect_derived(out);
        }
        self.post_module.collect_derived(out);
    }
}

struct EncoderBlock {
    residuals: Vec<ResidualUnit>,
    snake: Snake1d,
    downsample_conv: StridedCausalConv1d,
    transformer: Option<WindowLimitedTransformer>,
}

impl EncoderBlock {
    #[allow(clippy::too_many_arguments)]
    fn load(
        w: &CodecWeights,
        prefix: &str,
        out_dim: i64,
        stride: i64,
        n_t_layer: usize,
        window_size: usize,
        norm_eps: f64,
        rope_base: f64,
    ) -> Result<Self> {
        let in_dim = out_dim / 2;
        let dilations = [1u32, 3, 9];
        let mut residuals = Vec::with_capacity(3);
        for (i, &dil) in dilations.iter().enumerate() {
            residuals.push(ResidualUnit::load(
                w,
                &format!("{prefix}.block.{i}"),
                in_dim,
                dil,
            )?);
        }
        let snake = Snake1d::load(w, &format!("{prefix}.block.3"), in_dim)?;
        let downsample_conv = StridedCausalConv1d::load(
            w,
            &format!("{prefix}.block.4"),
            in_dim,
            out_dim,
            2 * stride,
            stride,
            1,
            1,
        )?;
        let transformer = if n_t_layer > 0 {
            let head_dim = if out_dim >= 64 && out_dim % 64 == 0 {
                64
            } else {
                // Small synthetic test fallback.
                (out_dim / 2).max(2)
            };
            let n_head = (out_dim / head_dim) as usize;
            Some(WindowLimitedTransformer::load(
                w,
                &format!("{prefix}.block.5"),
                n_t_layer,
                out_dim,
                n_head,
                head_dim,
                out_dim * 3,
                window_size,
                norm_eps,
                rope_base,
            )?)
        } else {
            None
        };
        Ok(Self {
            residuals,
            snake,
            downsample_conv,
            transformer,
        })
    }

    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let mut h = x.clone();
        for res in &self.residuals {
            h = res.forward(&h)?;
        }
        h = self.snake.forward(&h)?;
        h = self.downsample_conv.forward(&h)?;
        if let Some(tf) = &self.transformer {
            h = tf.forward(&h)?;
        }
        Ok(h)
    }

    fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        for res in &self.residuals {
            res.collect_derived(out);
        }
        self.snake.collect_derived(out);
        self.downsample_conv.collect_derived(out);
        if let Some(tf) = &self.transformer {
            tf.collect_derived(out);
        }
    }
}

struct Encoder {
    first_conv: CausalConv1d,
    blocks: Vec<EncoderBlock>,
    final_snake: Snake1d,
    final_conv: CausalConv1d,
}

impl Encoder {
    fn load(w: &CodecWeights, cfg: &FishDacConfig) -> Result<Self> {
        let (w0, b0) = w.conv1d("encoder.block.0", false, cfg.encoder_dim, 7, 1)?;
        let first_conv = CausalConv1d::new_deferred(&w0, b0.as_ref(), 1, 1)?;

        let mut blocks = Vec::with_capacity(cfg.encoder_rates.len());
        let mut d_model = cfg.encoder_dim;
        for (i, (&stride, &n_t_layer)) in cfg
            .encoder_rates
            .iter()
            .zip(cfg.encoder_transformer_layers.iter())
            .enumerate()
        {
            d_model *= 2;
            blocks.push(EncoderBlock::load(
                w,
                &format!("encoder.block.{}", i + 1),
                d_model,
                stride,
                n_t_layer,
                cfg.encoder_transformer_window,
                cfg.transformer_norm_eps,
                cfg.transformer_rope_base,
            )?);
        }
        let snake_idx = cfg.encoder_rates.len() + 1;
        let final_conv_idx = cfg.encoder_rates.len() + 2;
        let final_snake = Snake1d::load(w, &format!("encoder.block.{snake_idx}"), d_model)?;
        let (wf, bf) = w.conv1d(
            &format!("encoder.block.{final_conv_idx}"),
            false,
            cfg.latent_dim,
            3,
            d_model,
        )?;
        let final_conv = CausalConv1d::new_deferred(&wf, bf.as_ref(), 1, 1)?;
        Ok(Self {
            first_conv,
            blocks,
            final_snake,
            final_conv,
        })
    }

    fn forward(&self, audio_nlc: &MxArray) -> Result<MxArray> {
        let mut c0 = ConvState::default();
        let mut h = self.first_conv.step(audio_nlc, &mut c0)?;
        for block in &self.blocks {
            h = block.forward(&h)?;
        }
        h = self.final_snake.forward(&h)?;
        let mut cf = ConvState::default();
        self.final_conv.step(&h, &mut cf)
    }

    fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        if let Some(w) = self.first_conv.gemm_weight_ref() {
            out.push(w);
        }
        if let Some(b) = self.first_conv.bias() {
            out.push(b);
        }
        for block in &self.blocks {
            block.collect_derived(out);
        }
        self.final_snake.collect_derived(out);
        if let Some(w) = self.final_conv.gemm_weight_ref() {
            out.push(w);
        }
        if let Some(b) = self.final_conv.bias() {
            out.push(b);
        }
    }
}

/// Complete encode-path bundle loaded lazily on first `prepare_voice()` / `encode_mono()`.
struct DacEncoderBundle {
    encoder: Encoder,
    downsample: Vec<DownsampleStage>,
    pre_module: WindowLimitedTransformer,
    semantic_vq: VectorQuantizeEncoder,
    residual_vqs: Vec<VectorQuantizeEncoder>,
}

impl DacEncoderBundle {
    fn load(w: &CodecWeights, cfg: &FishDacConfig) -> Result<Self> {
        let encoder = Encoder::load(w, cfg)?;
        let mut downsample = Vec::with_capacity(cfg.downsample_factor.len());
        for (idx, &factor) in cfg.downsample_factor.iter().enumerate() {
            let conv = StridedCausalConv1d::load(
                w,
                &format!("quantizer.downsample.{idx}.0"),
                cfg.latent_dim,
                cfg.latent_dim,
                factor,
                factor,
                1,
                1,
            )?;
            let convnext =
                ConvNeXtBlock::load(w, &format!("quantizer.downsample.{idx}.1"), cfg.latent_dim)?;
            downsample.push(DownsampleStage { conv, convnext });
        }
        let pre_module = WindowLimitedTransformer::load(
            w,
            "quantizer.pre_module",
            cfg.pre_post_n_layer,
            cfg.latent_dim,
            cfg.pre_post_n_head,
            cfg.pre_post_head_dim,
            cfg.pre_post_intermediate,
            cfg.pre_post_window,
            cfg.transformer_norm_eps,
            cfg.transformer_rope_base,
        )?;
        let semantic_vq = VectorQuantizeEncoder::load(
            w,
            "quantizer.semantic_quantizer.quantizers.0",
            cfg.latent_dim,
            cfg.semantic_codebook_size,
            cfg.codebook_dim,
        )?;
        let mut residual_vqs = Vec::with_capacity(cfg.n_residual_codebooks);
        for i in 0..cfg.n_residual_codebooks {
            residual_vqs.push(VectorQuantizeEncoder::load(
                w,
                &format!("quantizer.quantizer.quantizers.{i}"),
                cfg.latent_dim,
                cfg.residual_codebook_size,
                cfg.codebook_dim,
            )?);
        }
        Ok(Self {
            encoder,
            downsample,
            pre_module,
            semantic_vq,
            residual_vqs,
        })
    }

    fn encode(&self, padded_audio_nlc: &MxArray, q_decode: &QuantizerDecode) -> Result<MxArray> {
        let mut h = self.encoder.forward(padded_audio_nlc)?;
        for stage in &self.downsample {
            h = stage.conv.forward(&h)?;
            h = stage.convnext.forward(&h)?;
        }
        h = self.pre_module.forward(&h)?;

        let sem_codes = self.semantic_vq.encode_indices(&h)?;
        let mut all_codes = Vec::with_capacity(1 + self.residual_vqs.len());
        all_codes.push(sem_codes.clone());

        if !self.residual_vqs.is_empty() {
            let sem_z = q_decode.decode_single_semantic(&sem_codes)?;
            let mut residual = h.sub(&sem_z)?;
            let last_idx = self.residual_vqs.len() - 1;
            for (i, vq) in self.residual_vqs.iter().enumerate() {
                let idx = vq.encode_indices(&residual)?;
                if i < last_idx {
                    let z_q = q_decode.decode_single_residual(i, &idx)?;
                    residual = residual.sub(&z_q)?;
                }
                all_codes.push(idx);
            }
        }
        let refs: Vec<&MxArray> = all_codes.iter().collect();
        MxArray::stack(refs, Some(1))
    }

    fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        self.encoder.collect_derived(out);
        for stage in &self.downsample {
            stage.conv.collect_derived(out);
            stage.convnext.collect_derived(out);
        }
        self.pre_module.collect_derived(out);
        self.semantic_vq.collect_derived(out);
        for vq in &self.residual_vqs {
            vq.collect_derived(out);
        }
    }
}

struct DecoderBlock {
    act: Snake1d,
    up: CausalTransposeConv1d,
    residuals: Vec<ResidualUnit>,
}

#[derive(Clone)]
pub struct DecoderBlockState {
    up: ConvState,
    residuals: Vec<ResidualUnitState>,
}

impl DecoderBlock {
    fn load(
        w: &CodecWeights,
        prefix: &str,
        input_dim: i64,
        output_dim: i64,
        stride: i64,
    ) -> Result<Self> {
        let act = Snake1d::load(w, &format!("{prefix}.block.0"), input_dim)?;
        let (uw, ub) = w.conv1d(
            &format!("{prefix}.block.1"),
            true,
            output_dim,
            2 * stride,
            input_dim,
        )?;
        let up = CausalTransposeConv1d::new_deferred(uw, ub, stride as i32)?;
        let dilations = [1u32, 3, 9];
        let mut residuals = Vec::with_capacity(3);
        for (i, &dil) in dilations.iter().enumerate() {
            residuals.push(ResidualUnit::load(
                w,
                &format!("{prefix}.block.{}", i + 2),
                output_dim,
                dil,
            )?);
        }
        Ok(Self { act, up, residuals })
    }

    fn new_state(&self) -> DecoderBlockState {
        DecoderBlockState {
            up: ConvState::default(),
            residuals: vec![ResidualUnitState::default(); self.residuals.len()],
        }
    }

    /// Run one decoder block taking `act_in = self.act(prev_x)` and fusing every
    /// residual's `conv1.bias + snake2` and `conv2.bias + residual + next_snake`
    /// into single GPU dispatches, returning `next_snake(block_output)`.
    fn step_fused(
        &self,
        act_in: &MxArray,
        state: &mut DecoderBlockState,
        next_snake: &Snake1d,
    ) -> Result<MxArray> {
        if self.residuals.is_empty() {
            let x = self.up.step(act_in, &mut state.up)?;
            return next_snake.forward(&x);
        }
        let (mut x, mut res_act) = self.up.step_fused_snake(
            act_in,
            &mut state.up,
            &self.residuals[0].snake1.alpha,
            &self.residuals[0].snake1.inv_alpha,
        )?;
        let last_idx = self.residuals.len() - 1;
        for (idx, (res, res_state)) in self
            .residuals
            .iter()
            .zip(state.residuals.iter_mut())
            .enumerate()
        {
            let h1 = res
                .conv1
                .step_without_bias(&res_act, &mut res_state.conv1)?;
            let a2 = res.snake2.forward_with_bias(&h1, res.conv1.bias())?;
            let h2 = res.conv2.step_without_bias(&a2, &mut res_state.conv2)?;
            if idx < last_idx {
                let (next_x, fused_act) = self.residuals[idx + 1]
                    .snake1
                    .forward_with_bias_residual(&h2, res.conv2.bias(), &x)?;
                x = next_x;
                res_act = fused_act;
            } else {
                return next_snake.forward_with_bias_residual_only(&h2, res.conv2.bias(), &x);
            }
        }
        next_snake.forward(&x)
    }

    fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        self.act.collect_derived(out);
        if let Some(w) = self.up.gemm_weight_ref() {
            out.push(w);
        }
        if let Some(b) = self.up.bias() {
            out.push(b);
        }
        for res in &self.residuals {
            res.collect_derived(out);
        }
    }
}

struct Decoder {
    first_conv: CausalConv1d,
    blocks: Vec<DecoderBlock>,
    final_snake: Snake1d,
    final_conv: CausalConv1d,
}

#[derive(Clone)]
pub struct DecoderState {
    first_conv: ConvState,
    blocks: Vec<DecoderBlockState>,
    final_conv: ConvState,
}

impl DecoderState {
    fn retained_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        if let Some(h) = &self.first_conv.history {
            out.push(h);
        }
        for block in &self.blocks {
            if let Some(h) = &block.up.history {
                out.push(h);
            }
            for res in &block.residuals {
                if let Some(h) = &res.conv1.history {
                    out.push(h);
                }
                if let Some(h) = &res.conv2.history {
                    out.push(h);
                }
            }
        }
        if let Some(h) = &self.final_conv.history {
            out.push(h);
        }
    }
}

impl Decoder {
    fn load(w: &CodecWeights, cfg: &FishDacConfig) -> Result<Self> {
        let (w0, b0) = w.conv1d("decoder.model.0", false, cfg.decoder_dim, 7, cfg.latent_dim)?;
        let first_conv = CausalConv1d::new_deferred(&w0, b0.as_ref(), 1, 1)?;

        let mut blocks = Vec::with_capacity(cfg.decoder_rates.len());
        let mut input_dim = cfg.decoder_dim;
        for (i, &stride) in cfg.decoder_rates.iter().enumerate() {
            let output_dim = input_dim / 2;
            blocks.push(DecoderBlock::load(
                w,
                &format!("decoder.model.{}", i + 1),
                input_dim,
                output_dim,
                stride,
            )?);
            input_dim = output_dim;
        }
        let snake_idx = cfg.decoder_rates.len() + 1;
        let final_conv_idx = cfg.decoder_rates.len() + 2;
        let final_snake = Snake1d::load(w, &format!("decoder.model.{snake_idx}"), input_dim)?;
        let (wf, bf) = w.conv1d(
            &format!("decoder.model.{final_conv_idx}"),
            false,
            1,
            7,
            input_dim,
        )?;
        let final_conv = CausalConv1d::new_deferred(&wf, bf.as_ref(), 1, 1)?;
        Ok(Self {
            first_conv,
            blocks,
            final_snake,
            final_conv,
        })
    }

    fn new_state(&self) -> DecoderState {
        DecoderState {
            first_conv: ConvState::default(),
            blocks: self.blocks.iter().map(DecoderBlock::new_state).collect(),
            final_conv: ConvState::default(),
        }
    }

    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let mut state = self.new_state();
        self.step(x, &mut state)
    }

    fn step(&self, x: &MxArray, state: &mut DecoderState) -> Result<MxArray> {
        let init_nobias = self
            .first_conv
            .step_without_bias(x, &mut state.first_conv)?;
        let first_snake = self
            .blocks
            .first()
            .map_or(&self.final_snake, |block| &block.act);
        let mut next_act = first_snake.forward_with_bias(&init_nobias, self.first_conv.bias())?;
        for (idx, (block, block_state)) in
            self.blocks.iter().zip(state.blocks.iter_mut()).enumerate()
        {
            let after_block_snake = self
                .blocks
                .get(idx + 1)
                .map_or(&self.final_snake, |next_block| &next_block.act);
            next_act = block.step_fused(&next_act, block_state, after_block_snake)?;
        }
        let h = self.final_conv.step(&next_act, &mut state.final_conv)?;
        h.tanh()
    }

    fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        if let Some(w) = self.first_conv.gemm_weight_ref() {
            out.push(w);
        }
        if let Some(b) = self.first_conv.bias() {
            out.push(b);
        }
        for block in &self.blocks {
            block.collect_derived(out);
        }
        self.final_snake.collect_derived(out);
        if let Some(w) = self.final_conv.gemm_weight_ref() {
            out.push(w);
        }
        if let Some(b) = self.final_conv.bias() {
            out.push(b);
        }
    }
}

/// Explicit per-utterance streaming decode state for [`FishDacCodec`].
pub struct FishDacDecodeState {
    quantizer: QuantizerDecodeState,
    decoder: DecoderState,
}

impl FishDacDecodeState {
    /// Borrow all mutable conv histories and KV cache buffers so async DAC
    /// evaluation materializes state updates alongside PCM and prevents lazy
    /// graph growth across long streams.
    pub fn retained_arrays(&self) -> Vec<&MxArray> {
        let mut out = Vec::with_capacity(64);
        self.quantizer.retained_arrays(&mut out);
        self.decoder.retained_arrays(&mut out);
        out
    }
}

enum EncoderSource {
    PinnedArchive(PinnedCodecArchive),
    Weights(CodecWeights),
}

enum LazyEncoder {
    Unloaded(EncoderSource),
    Loaded(Box<DacEncoderBundle>),
}

/// Complete Fish DAC 44.1 kHz neural audio codec (`encode`, `decode`, `streaming_step`).
///
/// The decode path (`quantizer` decode tables + `post_module` + `upsample` + `decoder`)
/// is loaded and materialized eagerly at startup, while the encode path (`encoder` +
/// `downsample` + `pre_module` + quantizer `in_proj`) is loaded lazily on first
/// `prepare_voice()` / `encode()` / `encode_mono()` call.
pub struct FishDacCodec {
    pub config: FishDacConfig,
    encoder: Mutex<LazyEncoder>,
    quantizer_decode: QuantizerDecode,
    decoder: Decoder,
}

impl FishDacCodec {
    /// Validate that `w` contains every required Fish DAC encoder, quantizer,
    /// and decoder tensor with shapes and conv1d layout compatible with `config`.
    ///
    /// Runs the exact same layer construction checks as eager loading without
    /// evaluating derived weights, so conversion preflight stays fast and low-memory.
    pub fn validate_weights(w: &CodecWeights, config: &FishDacConfig) -> Result<()> {
        config.validate()?;
        let _ = QuantizerDecode::load(w, config)?;
        let _ = Decoder::load(w, config)?;
        let _ = DacEncoderBundle::load(w, config)?;
        Ok(())
    }

    /// Load decode-side Fish DAC weights eagerly from an in-memory [`CodecWeights`]
    /// and retain encode-side lazy handles for on-demand encoder initialization.
    pub fn load(w: &CodecWeights, config: FishDacConfig) -> Result<Self> {
        config.validate()?;
        let quantizer_decode = QuantizerDecode::load(w, &config)?;
        let decoder = Decoder::load(w, &config)?;
        let enc_weights = w.clone_encoder_only();
        let codec = Self {
            config,
            encoder: Mutex::new(LazyEncoder::Unloaded(EncoderSource::Weights(enc_weights))),
            quantizer_decode,
            decoder,
        };
        let mut derived = Vec::new();
        codec.collect_derived(&mut derived);
        eval_chunks(&derived)?;
        Ok(codec)
    }

    /// Load ONLY decode-side Fish DAC weights from `dir` (`codec.safetensors` or
    /// `codec.pth`), materialize all decode parameters in byte-budgeted chunks,
    /// and retain a pinned open file handle so lazy encoder initialization on
    /// the first `encode()` / `prepare_voice()` reads the exact same checkpoint.
    pub fn load_from_dir(
        dir: &Path,
        mlx_layout: bool,
        config: FishDacConfig,
    ) -> Result<(Self, u64)> {
        config.validate()?;
        let (decode_weights, archive) = CodecWeights::open_and_load_decoder_only(dir, mlx_layout)?;
        let decode_bytes = decode_weights.bytes()?;
        let quantizer_decode = QuantizerDecode::load(&decode_weights, &config)?;
        let decoder = Decoder::load(&decode_weights, &config)?;
        // Drop raw weight-norm sources before materializing so temporary
        // weight_g / weight_v buffers free immediately after each chunk.
        drop(decode_weights);
        let codec = Self {
            config,
            encoder: Mutex::new(LazyEncoder::Unloaded(EncoderSource::PinnedArchive(archive))),
            quantizer_decode,
            decoder,
        };
        let mut derived = Vec::new();
        codec.collect_derived(&mut derived);
        eval_chunks(&derived)?;
        Ok((codec, decode_bytes))
    }

    /// Whether the lazy Fish DAC encoder has been initialized.
    pub fn is_encoder_loaded(&self) -> bool {
        let guard = self.encoder.lock().unwrap_or_else(|e| e.into_inner());
        matches!(*guard, LazyEncoder::Loaded(_))
    }

    pub fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        self.quantizer_decode.collect_derived(out);
        self.decoder.collect_derived(out);
    }

    pub fn new_decode_state(&self) -> FishDacDecodeState {
        FishDacDecodeState {
            quantizer: self.quantizer_decode.new_decode_state(),
            decoder: self.decoder.new_state(),
        }
    }

    pub fn sample_rate(&self) -> u32 {
        self.config.sample_rate
    }

    pub fn frame_length(&self) -> usize {
        self.config.frame_length()
    }

    pub fn hop_length(&self) -> usize {
        self.config.hop_length()
    }

    /// Encode a mono waveform (`&[f32]` at `self.config.sample_rate`) to `[num_codebooks, T_frames]` i32 codes.
    pub fn encode_mono(&self, samples: &[f32]) -> Result<MxArray> {
        if samples.is_empty() {
            return Err(Error::from_reason(
                "FishDacCodec::encode_mono requires non-empty audio",
            ));
        }
        let audio = MxArray::from_float32(samples, &[1, samples.len() as i64, 1])?;
        let codes_3d = self.encode(&audio)?;
        let shape = codes_3d.shape()?;
        codes_3d.reshape(&[shape[1], shape[2]])
    }

    /// Encode audio (`[B, T, 1]` or `[B, T]` or `[T]`) to `[B, num_codebooks, T_frames]` i32 codes.
    pub fn encode(&self, audio: &MxArray) -> Result<MxArray> {
        let shape = audio.shape()?;
        let audio_nlc = match shape.len() {
            1 => audio.reshape(&[1, shape[0], 1])?,
            2 => audio.reshape(&[shape[0], shape[1], 1])?,
            3 => {
                if shape[2] == 1 {
                    audio.clone()
                } else if shape[1] == 1 {
                    audio.transpose(Some(&[0, 2, 1]))?
                } else {
                    return Err(Error::from_reason(format!(
                        "FishDacCodec::encode expects mono audio, got {:?}",
                        shape.as_ref()
                    )));
                }
            }
            _ => {
                return Err(Error::from_reason(format!(
                    "FishDacCodec::encode expects 1D..3D audio, got {:?}",
                    shape.as_ref()
                )));
            }
        };
        let audio_f32 = if audio_nlc.dtype()? == DType::Float32 {
            audio_nlc
        } else {
            audio_nlc.astype(DType::Float32)?
        };
        let length = audio_f32.shape_at(1)?;
        if length <= 0 {
            return Err(Error::from_reason(
                "FishDacCodec::encode requires non-empty audio",
            ));
        }
        let frame_len = self.config.frame_length() as i64;
        let rem = length % frame_len;
        let right_pad = if rem == 0 { 0 } else { frame_len - rem };
        let padded = if right_pad > 0 {
            audio_f32.pad(&[0, 0, 0, right_pad as i32, 0, 0], 0.0)?
        } else {
            audio_f32
        };

        let mut guard = self.encoder.lock().unwrap_or_else(|e| e.into_inner());
        if let LazyEncoder::Unloaded(source) = &*guard {
            let bundle = match source {
                EncoderSource::PinnedArchive(archive) => {
                    let enc_weights = CodecWeights::load_encoder_only_from_archive(archive)?;
                    let bundle = DacEncoderBundle::load(&enc_weights, &self.config)?;
                    drop(enc_weights);
                    let mut derived = Vec::new();
                    bundle.collect_derived(&mut derived);
                    eval_chunks(&derived)?;
                    bundle
                }
                EncoderSource::Weights(enc_weights) => {
                    let bundle = DacEncoderBundle::load(enc_weights, &self.config)?;
                    let mut derived = Vec::new();
                    bundle.collect_derived(&mut derived);
                    eval_chunks(&derived)?;
                    bundle
                }
            };
            *guard = LazyEncoder::Loaded(Box::new(bundle));
        }
        match &*guard {
            LazyEncoder::Loaded(bundle) => bundle.encode(&padded, &self.quantizer_decode),
            LazyEncoder::Unloaded(_) => {
                Err(Error::from_reason("Fish DAC encoder failed to initialize"))
            }
        }
    }

    /// Stateless full decode of `[B, C, T]` or `[C, T]` i32 codes -> `[B, T * frame_length]` f32 audio.
    pub fn decode(&self, codes: &MxArray) -> Result<MxArray> {
        let codes_3d = normalize_codes_3d(codes)?;
        let z = self.quantizer_decode.decode(&codes_3d)?;
        let audio = self.decoder.forward(&z)?;
        let shape = audio.shape()?;
        audio.reshape(&[shape[0], shape[1]])
    }

    /// Stateful incremental streaming decode of `[B, C, T_new]` or `[C, T_new]` i32 codes
    /// -> `[B, T_new * frame_length]` f32 audio.
    pub fn streaming_step(
        &self,
        codes: &MxArray,
        state: &mut FishDacDecodeState,
    ) -> Result<MxArray> {
        let codes_3d = normalize_codes_3d(codes)?;
        let z = self
            .quantizer_decode
            .decode_step(&codes_3d, &mut state.quantizer)?;
        let audio = self.decoder.step(&z, &mut state.decoder)?;
        let shape = audio.shape()?;
        audio.reshape(&[shape[0], shape[1]])
    }
}

fn normalize_codes_3d(codes: &MxArray) -> Result<MxArray> {
    let shape = codes.shape()?;
    match shape.len() {
        2 => codes.reshape(&[1, shape[0], shape[1]]),
        3 => Ok(codes.clone()),
        _ => Err(Error::from_reason(format!(
            "Fish DAC expects 2D [C, T] or 3D [B, C, T] codes, got {:?}",
            shape.as_ref()
        ))),
    }
}
