//! `AutoencoderKLQwenImage21` — RGBA 4-channel 16× spatial VAE for Qwen-Image 2.1 (`T = 1`).
//!
//! Operates natively in MLX **NHWC** layout (`[B, H, W, C]`) for single-frame images:
//! - Asymmetric encoder/decoder widths: `base_dim = 96` (`[96, 192, 384, 768, 768]`) and
//!   `decoder_base_dim = 144` (`[1152, 1152, 576, 288, 144]`), `z_dim = 64`, `in/out_channels = 4`
//!   (RGBA), `scale_factor_spatial = 16`.
//! - Every convolution weight in Qwen-Image 2.1 VAE checkpoints is 4D `[O, I, kH, kW]`
//!   (`QwenImage21CausalConv3d` inherits from `nn.Conv2d`) and is transposed once at load time
//!   to MLX OHWI `[O, kH, kW, I]`; `1×1` convs (`quant_conv`, `post_quant_conv`, `conv_shortcut`,
//!   `attentions.0.to_qkv`, `attentions.0.proj`) run as pre-transposed GEMMs storing only `weight_t`.
//! - Temporal `time_conv` weights are ignored because `T = 1` never invokes them.
//! - Residual down/up block shortcuts implement exact `T = 1` NHWC equivalents of
//!   `QwenImage21AvgDown3D` and `QwenImage21DupUp3D(first_chunk=True)`.
//! - Metal / Metal 4 NAX acceleration:
//!   - Fuses `conv1`/`conv2`/`conv_in` bias + residual add + downstream `RMSNorm` + `SiLU` via
//!     `mlx_qwen_image_vae_rmsnorm_silu` (saving two full-resolution passes per ResBlock, fusing
//!     `decoder.mid_block -> up_blocks[0]`, and eliminating the final full-res residual buffer
//!     before `decoder.norm_out`).
//!   - Routes encoder stage 0 (`96 -> 96`, `C_in + C_out < 256`), decoder stage 4
//!     (`288 -> 144`, `144 -> 144`, non-32-aligned channels), and `< 1K` / preview spatial feature
//!     maps (`N * H * W < 4096`, below MLX Winograd's threshold) to `mlx_qwen_image_conv2d_3x3_nax`;
//!     all wider 32-aligned stages with `N * H * W >= 4096` hit MLX Winograd NAX automatically.
//!   - Pre-folds 4-phase `[4, C_out, 2, 2, C_in]` weights (dropping the unfolded 3×3 weight) for
//!     BF16 decoder upsamplers (including `up_blocks[3]` in `Hybrid` mode) to hit
//!     `mlx_qwen_image_upsample2x_conv2d_3x3_nax`.
//!   - Routes `decoder.conv_out` (`144 -> 4`) to `mlx_qwen_image_conv2d_3x3_small_out_nax` for both
//!     untiled (`clamp_unit = true`) and tiled (`clamp_unit = false`) decodes.
//!   - Routes mid-block single-head self-attention (`D = 768` encoder, `D = 1152` decoder — in BF16
//!     on O(1) `norm_x` activations in `Hybrid` mode while keeping the residual highway FP32) to
//!     `mlx_qwen_image_sdpa_nax` on NAX, with portable `scaled_dot_product_attention` fallback.

use std::collections::HashMap;
use std::path::Path;

use mlx_sys as sys;
use napi::bindgen_prelude::*;
use serde::{Deserialize, Deserializer, Serialize};
use tracing::info;

use crate::accelerator::{caps, cuda_ops_available, metal_ops_available};
use crate::array::{DType, MxArray, clear_cache, scaled_dot_product_attention};
use crate::nn::Activations;
use crate::nn::normalization::rms_norm_scaled;
use crate::utils::safetensors::{SafeTensorsFile, load_safetensors_lazy};
use crate::vision::conv2d::conv2d_forward;

use super::transformer_21::qwen_image_cuda_fast_enabled;

const RMS_NORM_EPS: f64 = 1e-12;
/// Spatial token threshold above which non-NAX VAE mid-block attention uses exact O(N) chunked
/// online-softmax SDPA (`<= 1024×1024` has `H_lat * W_lat <= 4096` and keeps single-dispatch speed).
const CHUNKED_SDPA_THRESHOLD: i64 = 4096;
const CHUNKED_SDPA_BQ: i64 = 512;
const CHUNKED_SDPA_BK: i64 = 1024;
/// Default spatial tiling geometry in latent units (at `scale_factor_spatial = 16`:
/// `64` latents = `1024 px` tile, `48` latents = `768 px` stride, `16` latents = `256 px` blend).
const TILE_LATENT_MIN: i64 = 64;
const TILE_LATENT_STRIDE: i64 = 48;

fn default_decoder_base_dim() -> i32 {
    144
}

fn default_scale_factor_spatial() -> usize {
    16
}

fn deserialize_decoder_base_dim<'de, D>(deserializer: D) -> std::result::Result<i32, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<i32>::deserialize(deserializer)?.unwrap_or_else(default_decoder_base_dim))
}

fn deserialize_scale_factor_spatial<'de, D>(deserializer: D) -> std::result::Result<usize, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<usize>::deserialize(deserializer)?.unwrap_or_else(default_scale_factor_spatial))
}

/// Configuration for `AutoencoderKLQwenImage21` (`Qwen/Qwen-Image-2.1/vae/config.json`).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct QwenImage21VaeConfig {
    /// Latent channel count (`64`).
    pub z_dim: i32,
    /// Encoder base channel width (`96`).
    pub base_dim: i32,
    /// Decoder base channel width (`144`).
    #[serde(
        default = "default_decoder_base_dim",
        deserialize_with = "deserialize_decoder_base_dim"
    )]
    pub decoder_base_dim: i32,
    /// Number of input image channels (`4` for RGBA).
    pub in_channels: i32,
    /// Number of output image channels (`4` for RGBA).
    pub out_channels: i32,
    /// Per-stage channel multipliers (`[1, 2, 4, 8, 8]`).
    pub dim_mult: Vec<i32>,
    /// Number of residual blocks per encoder stage (`2`; decoder uses `num_res_blocks + 1 = 3`).
    pub num_res_blocks: usize,
    /// Whether `AvgDown3D` / `DupUp3D` block-level residual shortcuts are enabled (`true`).
    pub is_residual: bool,
    /// Spatial compression factor (`16`).
    #[serde(
        default = "default_scale_factor_spatial",
        deserialize_with = "deserialize_scale_factor_spatial"
    )]
    pub scale_factor_spatial: usize,
    /// Temporal downsampling flags per stage (exact HF key spelling `temperal_downsample`).
    #[serde(alias = "temporal_downsample")]
    pub temperal_downsample: Vec<bool>,
    /// Optional spatial patch size (`None` for Qwen-Image 2.1).
    pub patch_size: Option<usize>,
    /// Per-channel latent mean (`64` floats).
    pub latents_mean: Vec<f32>,
    /// Per-channel latent standard deviation (`64` floats).
    pub latents_std: Vec<f32>,
}

#[allow(clippy::approx_constant)] // Empirical VAE latent channel mean (-0.5236) from vae/config.json
impl Default for QwenImage21VaeConfig {
    fn default() -> Self {
        Self {
            z_dim: 64,
            base_dim: 96,
            decoder_base_dim: 144,
            in_channels: 4,
            out_channels: 4,
            dim_mult: vec![1, 2, 4, 8, 8],
            num_res_blocks: 2,
            is_residual: true,
            scale_factor_spatial: 16,
            temperal_downsample: vec![false, true, true, true],
            patch_size: None,
            latents_mean: vec![
                0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722, 1.8873,
                -1.7177, -0.6510, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363, 2.0210, 0.0472, 0.9320,
                2.0087, 2.4954, -0.1391, -1.4249, 1.8464, -0.5236, 1.2826, 3.7046, -1.3035, 2.7286,
                -1.4518, -1.9036, -1.9955, -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751,
                -0.1076, 1.7376, -1.0914, -1.9435, -0.2784, -1.3680, 0.4809, -0.4433, 0.3764,
                0.5729, -2.0595, 1.0960, -1.3260, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505, 0.3026,
                1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
            ],
            latents_std: vec![
                3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910, 3.0785, 3.6500,
                3.9308, 3.0904, 2.8778, 3.7675, 3.7320, 5.0756, 3.2864, 4.0397, 3.1317, 4.0443,
                2.9249, 3.9454, 3.0988, 4.2489, 3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.2830,
                3.5694, 4.2467, 3.9037, 3.2947, 5.0770, 3.5075, 3.2700, 3.4767, 2.8063, 5.1125,
                3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875, 3.9624, 4.0168,
                3.5643, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959, 3.8747, 3.7608, 3.5735, 3.1490,
                3.7662, 3.6746, 3.4563, 3.8161,
            ],
        }
    }
}

impl QwenImage21VaeConfig {
    /// Load Qwen-Image 2.1 VAE configuration from a HuggingFace `vae/config.json` file.
    pub fn from_json_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let content = std::fs::read_to_string(path.as_ref()).map_err(|e| {
            Error::from_reason(format!(
                "Failed to read Qwen-Image 2.1 VAE config {}: {}",
                path.as_ref().display(),
                e
            ))
        })?;
        serde_json::from_str(&content).map_err(|e| {
            Error::from_reason(format!(
                "Failed to parse Qwen-Image 2.1 VAE config {}: {}",
                path.as_ref().display(),
                e
            ))
        })
    }
}

/// Inspect a SafeTensors header without loading tensor payloads to detect whether `path`
/// is a Qwen-Image 2.1 VAE checkpoint (`AutoencoderKLQwenImage21`).
///
/// Returns `true` when `decoder.conv_in.weight` is 4D with `shape[1] == 64` (`z_dim = 64`),
/// or when `decoder.conv_out.weight` is 4D with `shape[0] == 4` (RGBA output channels).
/// Also checks the optional `vae.` prefix.
pub fn is_qwen_image_21_vae_safetensors(path: &Path) -> Result<bool> {
    let sf = SafeTensorsFile::load(path)?;
    for prefix in ["", "vae."] {
        let conv_in_key = format!("{prefix}decoder.conv_in.weight");
        if let Some(info) = sf.tensors.get(&conv_in_key)
            && info.shape.len() == 4
            && info.shape[1] == 64
        {
            return Ok(true);
        }
        let conv_out_key = format!("{prefix}decoder.conv_out.weight");
        if let Some(info) = sf.tensors.get(&conv_out_key)
            && info.shape.len() == 4
            && info.shape[0] == 4
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Channel-wise L2 RMS normalization matching `diffusers` `QwenImage21RMS_norm`:
/// `F.normalize(x, p=2, dim=channel_axis, eps=1e-12) * sqrt(C) * gamma`.
///
/// Uses the exact algebraic identity
/// `F.normalize(x, dim=-1, eps=1e-12) * sqrt(C) * gamma == rms_norm(x, gamma_1d, eps = 1e-24 / C)`.
struct QwenVae21RmsNorm {
    /// Learnable per-channel scale reshaped to 1D `[C]` in compute dtype.
    gamma: MxArray,
    /// Equivalent RMS epsilon `1e-24 / C` (matching L2 `eps = 1e-12`).
    eps_rms: f32,
}

impl QwenVae21RmsNorm {
    fn new(gamma: &MxArray, channels: usize) -> Result<Self> {
        if channels == 0 {
            return Err(Error::new(
                Status::InvalidArg,
                "QwenVae21RmsNorm: channels must be > 0",
            ));
        }
        let size = gamma.size()? as usize;
        if size != channels {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenVae21RmsNorm: expected gamma with {} elements, got {}",
                    channels, size
                ),
            ));
        }
        let gamma_1d = gamma.reshape(&[channels as i64])?;
        let eps_rms = ((RMS_NORM_EPS * RMS_NORM_EPS) / channels as f64) as f32;
        Ok(Self {
            gamma: gamma_1d,
            eps_rms,
        })
    }

    /// Try AOT Metal/CUDA fused `h = x + bias? + residual?; out_norm = silu?(RMSNorm(h))` in one pass.
    fn try_gpu_fused(
        &self,
        x: &MxArray,
        bias: Option<&MxArray>,
        residual: Option<&MxArray>,
        apply_silu: bool,
        emit_h: bool,
    ) -> Result<Option<(Option<MxArray>, MxArray)>> {
        let dtype = x.dtype()?;
        if !(metal_ops_available() || qwen_image_cuda_fast_enabled())
            || dtype != self.gamma.dtype()?
        {
            return Ok(None);
        }
        if let Some(b) = bias
            && b.dtype()? != dtype
        {
            return Ok(None);
        }
        if let Some(r) = residual
            && r.dtype()? != dtype
        {
            return Ok(None);
        }

        let bias_ptr = bias.map_or(std::ptr::null(), |b| b.as_raw_ptr().cast_const());
        let residual_ptr = residual.map_or(std::ptr::null(), |r| r.as_raw_ptr().cast_const());
        let mut out_h_raw: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_norm_raw: *mut sys::mlx_array = std::ptr::null_mut();
        let out_h_ptr = if emit_h {
            &mut out_h_raw as *mut *mut sys::mlx_array
        } else {
            std::ptr::null_mut()
        };

        // SAFETY: `x`, `self.gamma`, and optional `bias`/`residual` are live `MxArray` handles;
        // `out_h_ptr` is either null or points to `out_h_raw` distinct from `out_norm_raw`.
        let ok = unsafe {
            sys::mlx_qwen_image_vae_rmsnorm_silu(
                x.as_raw_ptr().cast_const(),
                self.gamma.as_raw_ptr().cast_const(),
                bias_ptr,
                residual_ptr,
                self.eps_rms,
                apply_silu,
                out_h_ptr,
                &mut out_norm_raw,
            )
        };
        if !ok || out_norm_raw.is_null() || (emit_h && out_h_raw.is_null()) {
            if !out_h_raw.is_null() {
                unsafe { sys::mlx_array_delete(out_h_raw) };
            }
            if !out_norm_raw.is_null() {
                unsafe { sys::mlx_array_delete(out_norm_raw) };
            }
            return Ok(None);
        }
        let h_out = if emit_h {
            Some(MxArray::from_handle(
                out_h_raw,
                "qwen_image_21_vae_rmsnorm_silu_h",
            )?)
        } else {
            None
        };
        let norm_out = MxArray::from_handle(out_norm_raw, "qwen_image_21_vae_rmsnorm_silu")?;
        Ok(Some((h_out, norm_out)))
    }

    /// Fused `h = x + bias? + residual?; norm = silu?(RMSNorm(h))` with exact portable fallback.
    fn forward_fused(
        &self,
        x: &MxArray,
        bias: Option<&MxArray>,
        residual: Option<&MxArray>,
        apply_silu: bool,
        emit_h: bool,
    ) -> Result<(Option<MxArray>, MxArray)> {
        if let Some(outs) = self.try_gpu_fused(x, bias, residual, apply_silu, emit_h)? {
            return Ok(outs);
        }
        let mut h = x.clone();
        if let Some(b) = bias {
            h = h.add(b)?;
        }
        if let Some(r) = residual {
            h = h.add(r)?;
        }
        let y = rms_norm_scaled(&h, &self.gamma, self.eps_rms)?;
        let out_norm = if apply_silu {
            Activations::sigmoid_mul_compiled(&y, &y)?
        } else {
            y
        };
        let h_out = if emit_h { Some(h) } else { None };
        Ok((h_out, out_norm))
    }

    /// Forward pass on `x: [B, H, W, C]`.
    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let (_, out) = self.forward_fused(x, None, None, false, false)?;
        Ok(out)
    }

    /// `RMSNorm(x) -> SiLU` forward pass on `x: [B, H, W, C]`.
    fn forward_silu(&self, x: &MxArray) -> Result<MxArray> {
        let (_, out) = self.forward_fused(x, None, None, true, false)?;
        Ok(out)
    }
}

/// Try AOT Metal 4 NAX 3×3 NHWC BF16 Conv2d (`stride = (1, 1)`, `padding = (1, 1)`)
/// with optional fused 1D `[C_out]` bias and optional fused `[B, H, W, C_out]` residual add.
///
/// Routed whenever MLX Winograd would fall off its 32-aligned NAX path to legacy non-NAX BlockMMA:
/// - `C_in + C_out < 256` (encoder stage 0 `96 -> 96`),
/// - non-32-aligned channel widths `C_in % 32 != 0 || C_out % 32 != 0` (decoder stage 4 `288 -> 144`
///   and `144 -> 144`, avoiding ~2.4 GB workspace at 1024×1024), OR
/// - small spatial feature maps `B * H * W < 4096` (multi-image edit refs `< 1024×1024` and
///   previews, where `conv.cpp` drops Winograd because `N * iH * iW < 4096`).
///
/// Wider 32-aligned stages with `B * H * W >= 4096` hit MLX Winograd NAX automatically.
fn try_metal_conv2d_3x3_nax(
    x_nhwc: &MxArray,
    weight: &MxArray,
    bias: Option<&MxArray>,
    residual: Option<&MxArray>,
    stride: (u32, u32),
    padding: (u32, u32),
) -> Result<Option<MxArray>> {
    if !metal_ops_available()
        || !caps().metal_nax
        || stride != (1, 1)
        || padding != (1, 1)
        || x_nhwc.dtype()? != DType::BFloat16
        || weight.dtype()? != DType::BFloat16
    {
        return Ok(None);
    }
    let x_shape = x_nhwc.shape()?;
    let w_shape = weight.shape()?;
    if x_shape.len() != 4
        || w_shape.len() != 4
        || x_shape[0] < 1
        || x_shape[1] < 1
        || x_shape[2] < 1
        || w_shape[1] != 3
        || w_shape[2] != 3
    {
        return Ok(None);
    }
    let (c_out, c_in) = (w_shape[0], w_shape[3]);
    let spatial_elems = x_shape[0]
        .saturating_mul(x_shape[1])
        .saturating_mul(x_shape[2]);
    let route_nax = c_in + c_out < 256 || c_in % 32 != 0 || c_out % 32 != 0 || spatial_elems < 4096;
    if c_in < 16
        || c_in % 16 != 0
        || c_out < 16
        || c_out % 16 != 0
        || !route_nax
        || x_shape[3] != c_in
    {
        return Ok(None);
    }
    if let Some(b) = bias
        && (b.dtype()? != DType::BFloat16 || b.ndim()? != 1 || b.shape_at(0)? != c_out)
    {
        return Ok(None);
    }
    if let Some(r) = residual
        && (r.dtype()? != DType::BFloat16
            || r.shape()?.as_ref() != [x_shape[0], x_shape[1], x_shape[2], c_out])
    {
        return Ok(None);
    }
    let bias_ptr = bias.map_or(std::ptr::null(), |b| b.as_raw_ptr().cast_const());
    let residual_ptr = residual.map_or(std::ptr::null(), |r| r.as_raw_ptr().cast_const());
    // SAFETY: live `MxArray` handles; optional bias/residual pointers are null when absent.
    let handle = unsafe {
        sys::mlx_qwen_image_conv2d_3x3_nax(
            x_nhwc.as_raw_ptr().cast_const(),
            weight.as_raw_ptr().cast_const(),
            bias_ptr,
            residual_ptr,
        )
    };
    if handle.is_null() {
        return Ok(None);
    }
    Ok(Some(MxArray::from_handle(
        handle,
        "qwen_image_21_conv2d_3x3_nax",
    )?))
}

/// Pre-fold a 3×3 OHWI convolution weight `[C_out, 3, 3, C_in]` into the 4 exact
/// 2×2 `Float32` phase kernels `[p0, p1, p2, p3]` (each `[C_out, 2, 2, C_in]`) for
/// algebraic fusion of `Conv3x3(Nearest2x(x), W, pad=1)`.
fn fold_upsample2x_conv3x3_phases_f32(weight_ohwi: &MxArray) -> Result<[MxArray; 4]> {
    let shape = weight_ohwi.shape()?;
    if shape.len() != 4 || shape[1] != 3 || shape[2] != 3 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "fold_upsample2x_conv3x3_phases_f32: expected [C_out, 3, 3, C_in], got {:?}",
                shape.as_ref()
            ),
        ));
    }
    let (c_out, c_in) = (shape[0], shape[3]);
    let w_f32 = if weight_ohwi.dtype()? != DType::Float32 {
        weight_ohwi.astype(DType::Float32)?
    } else {
        weight_ohwi.clone()
    };

    let tap = |ky: i64, kx: i64| -> Result<MxArray> {
        w_f32
            .slice_axis(1, ky, ky + 1)?
            .slice_axis(2, kx, kx + 1)?
            .reshape(&[c_out, c_in])
    };
    let w00 = tap(0, 0)?;
    let w01 = tap(0, 1)?;
    let w02 = tap(0, 2)?;
    let w10 = tap(1, 0)?;
    let w11 = tap(1, 1)?;
    let w12 = tap(1, 2)?;
    let w20 = tap(2, 0)?;
    let w21 = tap(2, 1)?;
    let w22 = tap(2, 2)?;

    let w0_01 = w00.add(&w01)?;
    let w0_12 = w01.add(&w02)?;
    let w1_01 = w10.add(&w11)?;
    let w1_12 = w11.add(&w12)?;
    let w2_01 = w20.add(&w21)?;
    let w2_12 = w21.add(&w22)?;

    let build_phase =
        |t00: &MxArray, t01: &MxArray, t10: &MxArray, t11: &MxArray| -> Result<MxArray> {
            MxArray::stack(vec![t00, t01, t10, t11], Some(1))?.reshape(&[c_out, 2, 2, c_in])
        };

    let p0 = build_phase(&w00, &w0_12, &w10.add(&w20)?, &w1_12.add(&w2_12)?)?;
    let p1 = build_phase(&w0_01, &w02, &w1_01.add(&w2_01)?, &w12.add(&w22)?)?;
    let p2 = build_phase(&w00.add(&w10)?, &w0_12.add(&w1_12)?, &w20, &w2_12)?;
    let p3 = build_phase(&w0_01.add(&w1_01)?, &w02.add(&w12)?, &w2_01, &w22)?;
    Ok([p0, p1, p2, p3])
}

/// Pre-fold a 3×3 OHWI convolution weight `[C_out, 3, 3, C_in]` into the exact
/// 4-phase 2×2 BF16 kernel `[4, C_out, 2, 2, C_in]` for algebraic fusion of
/// `Conv3x3(Nearest2x(x), W, pad=1)` (matching `qwen_image_upsample2x_conv2d_3x3_nax_bf16`).
fn fold_upsample2x_conv3x3_phases(weight_ohwi: &MxArray) -> Result<MxArray> {
    let [p0, p1, p2, p3] = fold_upsample2x_conv3x3_phases_f32(weight_ohwi)?;
    MxArray::stack(vec![&p0, &p1, &p2, &p3], Some(0))?.astype(DType::BFloat16)
}

/// Try AOT Metal 4 NAX fused 2× nearest-neighbor upsample + 3×3 NHWC BF16 Conv2d
/// (`stride = (1, 1)`, `padding = (1, 1)`) using pre-folded `[4, C_out, 2, 2, C_in]` weights.
fn try_metal_upsample2x_conv2d_3x3_nax(
    x_nhwc: &MxArray,
    w_phases: &MxArray,
    bias: Option<&MxArray>,
) -> Result<Option<MxArray>> {
    if !metal_ops_available()
        || !caps().metal_nax
        || x_nhwc.dtype()? != DType::BFloat16
        || w_phases.dtype()? != DType::BFloat16
    {
        return Ok(None);
    }
    let x_shape = x_nhwc.shape()?;
    let w_shape = w_phases.shape()?;
    if x_shape.len() != 4
        || w_shape.len() != 5
        || w_shape[0] != 4
        || w_shape[2] != 2
        || w_shape[3] != 2
    {
        return Ok(None);
    }
    let (c_out, c_in) = (w_shape[1], w_shape[4]);
    if c_in < 32 || c_in % 32 != 0 || c_out < 32 || c_out % 32 != 0 || x_shape[3] != c_in {
        return Ok(None);
    }
    if let Some(b) = bias
        && (b.dtype()? != DType::BFloat16 || b.ndim()? != 1 || b.shape_at(0)? != c_out)
    {
        return Ok(None);
    }
    let bias_ptr = bias.map_or(std::ptr::null(), |b| b.as_raw_ptr().cast_const());
    // SAFETY: live `MxArray` handles; optional bias pointer is null when absent.
    let handle = unsafe {
        sys::mlx_qwen_image_upsample2x_conv2d_3x3_nax(
            x_nhwc.as_raw_ptr().cast_const(),
            w_phases.as_raw_ptr().cast_const(),
            bias_ptr,
        )
    };
    if handle.is_null() {
        return Ok(None);
    }
    Ok(Some(MxArray::from_handle(
        handle,
        "qwen_image_21_upsample2x_conv2d_3x3_nax",
    )?))
}

/// Try AOT Metal 4 NAX 3×3 NHWC BF16 Conv2d for small output channels (`1 <= C_out <= 32`,
/// `C_in % 16 == 0`, e.g. Qwen-Image 2.1 decoder `conv_out` `144 -> 4`) with optional 1D bias
/// and optional fused `clamp(-1.0, 1.0)`.
fn try_metal_conv2d_3x3_small_out_nax(
    x_nhwc: &MxArray,
    weight: &MxArray,
    bias: Option<&MxArray>,
    stride: (u32, u32),
    padding: (u32, u32),
    clamp_unit: bool,
) -> Result<Option<MxArray>> {
    if !metal_ops_available()
        || !caps().metal_nax
        || stride != (1, 1)
        || padding != (1, 1)
        || x_nhwc.dtype()? != DType::BFloat16
        || weight.dtype()? != DType::BFloat16
    {
        return Ok(None);
    }
    let x_shape = x_nhwc.shape()?;
    let w_shape = weight.shape()?;
    if x_shape.len() != 4 || w_shape.len() != 4 || w_shape[1] != 3 || w_shape[2] != 3 {
        return Ok(None);
    }
    let (c_out, c_in) = (w_shape[0], w_shape[3]);
    if c_in < 16 || c_in % 16 != 0 || !(1..=32).contains(&c_out) || x_shape[3] != c_in {
        return Ok(None);
    }
    if let Some(b) = bias
        && (b.dtype()? != DType::BFloat16 || b.ndim()? != 1 || b.shape_at(0)? != c_out)
    {
        return Ok(None);
    }
    let bias_ptr = bias.map_or(std::ptr::null(), |b| b.as_raw_ptr().cast_const());
    // SAFETY: live `MxArray` handles; optional bias pointer is null when absent.
    let handle = unsafe {
        sys::mlx_qwen_image_conv2d_3x3_small_out_nax(
            x_nhwc.as_raw_ptr().cast_const(),
            weight.as_raw_ptr().cast_const(),
            bias_ptr,
            clamp_unit,
        )
    };
    if handle.is_null() {
        return Ok(None);
    }
    Ok(Some(MxArray::from_handle(
        handle,
        "qwen_image_21_conv2d_3x3_small_out_nax",
    )?))
}

/// Whether custom CUDA SM80+ Qwen-Image 2.1 VAE BF16 NHWC Conv2d kernels are enabled.
#[inline]
fn qwen_image_vae_cuda_fast_enabled() -> bool {
    cuda_ops_available()
        && qwen_image_cuda_fast_enabled()
        && caps().cuda_sm.is_some_and(|(maj, _)| maj >= 8)
}

/// Try custom CUDA SM80+ 3×3 NHWC BF16 Tensor-Core Conv2d (`stride = (1, 1)`, `padding = (1, 1)`)
/// with optional fused 1D `[C_out]` bias and optional fused `[B, H, W, C_out]` residual add.
fn try_cuda_conv2d_3x3_bf16(
    x_nhwc: &MxArray,
    weight: &MxArray,
    bias: Option<&MxArray>,
    residual: Option<&MxArray>,
    stride: (u32, u32),
    padding: (u32, u32),
) -> Result<Option<MxArray>> {
    if !qwen_image_vae_cuda_fast_enabled()
        || stride != (1, 1)
        || padding != (1, 1)
        || x_nhwc.dtype()? != DType::BFloat16
        || weight.dtype()? != DType::BFloat16
    {
        return Ok(None);
    }
    let x_shape = x_nhwc.shape()?;
    let w_shape = weight.shape()?;
    if x_shape.len() != 4
        || w_shape.len() != 4
        || x_shape[0] < 1
        || x_shape[1] < 1
        || x_shape[2] < 1
        || w_shape[1] != 3
        || w_shape[2] != 3
    {
        return Ok(None);
    }
    let (c_out, c_in) = (w_shape[0], w_shape[3]);
    if c_in < 16 || c_in % 16 != 0 || c_out < 16 || c_out % 16 != 0 || x_shape[3] != c_in {
        return Ok(None);
    }
    if let Some(b) = bias
        && (b.dtype()? != DType::BFloat16 || b.ndim()? != 1 || b.shape_at(0)? != c_out)
    {
        return Ok(None);
    }
    if let Some(r) = residual
        && (r.dtype()? != DType::BFloat16
            || r.shape()?.as_ref() != [x_shape[0], x_shape[1], x_shape[2], c_out])
    {
        return Ok(None);
    }
    let bias_ptr = bias.map_or(std::ptr::null(), |b| b.as_raw_ptr().cast_const());
    let residual_ptr = residual.map_or(std::ptr::null(), |r| r.as_raw_ptr().cast_const());
    // SAFETY: live `MxArray` handles; optional bias/residual pointers are null when absent.
    let handle = unsafe {
        sys::mlx_qwen_image_vae_conv2d_3x3_cuda(
            x_nhwc.as_raw_ptr().cast_const(),
            weight.as_raw_ptr().cast_const(),
            bias_ptr,
            residual_ptr,
        )
    };
    if handle.is_null() {
        return Ok(None);
    }
    Ok(Some(MxArray::from_handle(
        handle,
        "qwen_image_21_vae_conv2d_3x3_cuda",
    )?))
}

/// Try backend-accelerated 3×3 NHWC BF16 Conv2d (Metal 4 NAX or custom CUDA SM80+).
fn try_gpu_conv2d_3x3_bf16(
    x_nhwc: &MxArray,
    weight: &MxArray,
    bias: Option<&MxArray>,
    residual: Option<&MxArray>,
    stride: (u32, u32),
    padding: (u32, u32),
) -> Result<Option<MxArray>> {
    if let Some(out) = try_metal_conv2d_3x3_nax(x_nhwc, weight, bias, residual, stride, padding)? {
        return Ok(Some(out));
    }
    try_cuda_conv2d_3x3_bf16(x_nhwc, weight, bias, residual, stride, padding)
}

/// Try custom CUDA SM80+ fused 2× nearest-neighbor upsample + 3×3 NHWC BF16 Conv2d
/// (`stride = (1, 1)`, `padding = (1, 1)`) using standard 3×3 OHWI weights (on-the-fly 4-phase
/// folding, zero intermediate 2× upsampled tensor).
fn try_cuda_upsample2x_conv2d_3x3_bf16(
    x_nhwc: &MxArray,
    weight: &MxArray,
    bias: Option<&MxArray>,
    stride: (u32, u32),
    padding: (u32, u32),
) -> Result<Option<MxArray>> {
    if !qwen_image_vae_cuda_fast_enabled()
        || stride != (1, 1)
        || padding != (1, 1)
        || x_nhwc.dtype()? != DType::BFloat16
        || weight.dtype()? != DType::BFloat16
    {
        return Ok(None);
    }
    let x_shape = x_nhwc.shape()?;
    let w_shape = weight.shape()?;
    if x_shape.len() != 4
        || w_shape.len() != 4
        || x_shape[0] < 1
        || x_shape[1] < 1
        || x_shape[2] < 1
        || w_shape[1] != 3
        || w_shape[2] != 3
    {
        return Ok(None);
    }
    let (c_out, c_in) = (w_shape[0], w_shape[3]);
    if c_in < 16 || c_in % 16 != 0 || c_out < 16 || c_out % 16 != 0 || x_shape[3] != c_in {
        return Ok(None);
    }
    if let Some(b) = bias
        && (b.dtype()? != DType::BFloat16 || b.ndim()? != 1 || b.shape_at(0)? != c_out)
    {
        return Ok(None);
    }
    let bias_ptr = bias.map_or(std::ptr::null(), |b| b.as_raw_ptr().cast_const());
    // SAFETY: live `MxArray` handles; optional bias pointer is null when absent.
    let handle = unsafe {
        sys::mlx_qwen_image_vae_upsample2x_conv2d_3x3_cuda(
            x_nhwc.as_raw_ptr().cast_const(),
            weight.as_raw_ptr().cast_const(),
            bias_ptr,
        )
    };
    if handle.is_null() {
        return Ok(None);
    }
    Ok(Some(MxArray::from_handle(
        handle,
        "qwen_image_21_vae_upsample2x_conv2d_3x3_cuda",
    )?))
}

/// Try custom CUDA SM80+ 3×3 NHWC BF16 Conv2d for small output channels (`1 <= C_out <= 16`,
/// `C_in % 8 == 0`, e.g. Qwen-Image 2.1 decoder `conv_out` `144 -> 4`) with optional 1D bias
/// and optional fused `clamp(-1.0, 1.0)`.
fn try_cuda_conv2d_3x3_small_out_bf16(
    x_nhwc: &MxArray,
    weight: &MxArray,
    bias: Option<&MxArray>,
    stride: (u32, u32),
    padding: (u32, u32),
    clamp_unit: bool,
) -> Result<Option<MxArray>> {
    if !qwen_image_vae_cuda_fast_enabled()
        || stride != (1, 1)
        || padding != (1, 1)
        || x_nhwc.dtype()? != DType::BFloat16
        || weight.dtype()? != DType::BFloat16
    {
        return Ok(None);
    }
    let x_shape = x_nhwc.shape()?;
    let w_shape = weight.shape()?;
    if x_shape.len() != 4
        || w_shape.len() != 4
        || x_shape[0] < 1
        || x_shape[1] < 1
        || x_shape[2] < 1
        || w_shape[1] != 3
        || w_shape[2] != 3
    {
        return Ok(None);
    }
    let (c_out, c_in) = (w_shape[0], w_shape[3]);
    if c_in < 8 || c_in % 8 != 0 || !(1..=16).contains(&c_out) || x_shape[3] != c_in {
        return Ok(None);
    }
    if let Some(b) = bias
        && (b.dtype()? != DType::BFloat16 || b.ndim()? != 1 || b.shape_at(0)? != c_out)
    {
        return Ok(None);
    }
    let bias_ptr = bias.map_or(std::ptr::null(), |b| b.as_raw_ptr().cast_const());
    // SAFETY: live `MxArray` handles; optional bias pointer is null when absent.
    let handle = unsafe {
        sys::mlx_qwen_image_vae_conv2d_3x3_small_out_cuda(
            x_nhwc.as_raw_ptr().cast_const(),
            weight.as_raw_ptr().cast_const(),
            bias_ptr,
            clamp_unit,
        )
    };
    if handle.is_null() {
        return Ok(None);
    }
    Ok(Some(MxArray::from_handle(
        handle,
        "qwen_image_21_vae_conv2d_3x3_small_out_cuda",
    )?))
}

/// Pointwise 1×1 convolution stored strictly in pre-transposed `[in_c, out_c]` orientation
/// (dropping the unused `[out_c, in_c]` handle to minimize resident VAE weight memory).
struct Vae21Linear {
    weight_t: MxArray,
    bias: MxArray,
}

impl Vae21Linear {
    fn forward(&self, input: &MxArray) -> Result<MxArray> {
        input.addmm(&self.bias, &self.weight_t, None, None)
    }
}

/// 2D convolution in MLX OHWI weight layout `[O, kH, kW, I]`.
struct Vae21Conv2d {
    weight: MxArray,
    bias: Option<MxArray>,
    stride: (u32, u32),
    padding: (u32, u32),
}

impl Vae21Conv2d {
    /// Build from a PyTorch 4D weight `[O, I, kH, kW]` and optional 1D bias `[O]`.
    fn from_pytorch_4d(
        weight_oihw: &MxArray,
        bias: Option<&MxArray>,
        expected_in: Option<usize>,
        expected_out: Option<usize>,
        stride: (u32, u32),
        padding: (u32, u32),
        target_dtype: DType,
    ) -> Result<Self> {
        let shape = weight_oihw.shape()?;
        if shape.len() != 4 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "Vae21Conv2d: expected 4D weight [O, I, kH, kW], got {:?}",
                    shape.as_ref()
                ),
            ));
        }
        let (out_c, in_c) = (shape[0], shape[1]);
        if let Some(exp_out) = expected_out
            && out_c as usize != exp_out
        {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "Vae21Conv2d: expected out_channels={}, got {} (shape {:?})",
                    exp_out,
                    out_c,
                    shape.as_ref()
                ),
            ));
        }
        if let Some(exp_in) = expected_in
            && in_c as usize != exp_in
        {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "Vae21Conv2d: expected in_channels={}, got {} (shape {:?})",
                    exp_in,
                    in_c,
                    shape.as_ref()
                ),
            ));
        }

        let mut weight_ohwi = weight_oihw.transpose(Some(&[0, 2, 3, 1]))?;
        if weight_ohwi.dtype()? != target_dtype {
            weight_ohwi = weight_ohwi.astype(target_dtype)?;
        }

        let bias = match bias {
            Some(b) => {
                let b_shape = b.shape()?;
                if b_shape.len() != 1 || b_shape[0] != out_c {
                    return Err(Error::new(
                        Status::InvalidArg,
                        format!(
                            "Vae21Conv2d: expected bias [{}], got {:?}",
                            out_c,
                            b_shape.as_ref()
                        ),
                    ));
                }
                let b_cast = if b.dtype()? != target_dtype {
                    b.astype(target_dtype)?
                } else {
                    b.clone()
                };
                Some(b_cast)
            }
            None => None,
        };

        Ok(Self {
            weight: weight_ohwi,
            bias,
            stride,
            padding,
        })
    }

    fn forward(&self, x_nhwc: &MxArray) -> Result<MxArray> {
        if let Some(out) = try_gpu_conv2d_3x3_bf16(
            x_nhwc,
            &self.weight,
            self.bias.as_ref(),
            None,
            self.stride,
            self.padding,
        )? {
            return Ok(out);
        }
        conv2d_forward(
            x_nhwc,
            &self.weight,
            self.bias.as_ref(),
            self.stride,
            self.padding,
            (1, 1),
            1,
        )
    }

    /// Forward pass without adding bias (for callers fusing bias into `QwenVae21RmsNorm`).
    fn forward_without_bias(&self, x_nhwc: &MxArray) -> Result<MxArray> {
        conv2d_forward(
            x_nhwc,
            &self.weight,
            None,
            self.stride,
            self.padding,
            (1, 1),
            1,
        )
    }

    /// Forward pass for small output-channel 3×3 convs (e.g. decoder `conv_out` `144 -> 4`)
    /// via AOT Metal 4 NAX or custom CUDA SM80+ with optional fused `clamp(-1.0, 1.0)`.
    fn forward_small_out(&self, x_nhwc: &MxArray, clamp_unit: bool) -> Result<MxArray> {
        if let Some(out) = try_metal_conv2d_3x3_small_out_nax(
            x_nhwc,
            &self.weight,
            self.bias.as_ref(),
            self.stride,
            self.padding,
            clamp_unit,
        )? {
            return Ok(out);
        }
        if let Some(out) = try_cuda_conv2d_3x3_small_out_bf16(
            x_nhwc,
            &self.weight,
            self.bias.as_ref(),
            self.stride,
            self.padding,
            clamp_unit,
        )? {
            return Ok(out);
        }
        let out = self.forward(x_nhwc)?;
        if clamp_unit {
            out.clip(Some(-1.0), Some(1.0))
        } else {
            Ok(out)
        }
    }
}

/// Exact `T = 1` NHWC equivalent of `QwenImage21AvgDown3D(in_channels, out_channels, factor_t, factor_s)`.
///
/// Matches `diffusers` `QwenImage21AvgDown3D` bit-for-bit on `[B, C_in, T=1, H, W]`:
/// - `factor_t = 1, factor_s = 1, in_c == out_c`: identity (`down_blocks.4`: `768 -> 768`).
/// - `factor_t = 1, factor_s = 2, in_c == out_c`: exact 2×2 spatial average pool
///   (`down_blocks.0`: `96 -> 96`).
/// - `factor_t = 2, factor_s = 2, out_c == 2 * in_c`: left temporal zero-pad (`pad_t = 1`)
///   places zeros in every even output channel `2*c` and the 2×2 spatial mean of input channel `c`
///   in every odd output channel `2*c + 1` (`down_blocks.1..3`: `96->192`, `192->384`, `384->768`).
/// - General fallback for any other valid `(in_c, out_c, factor_t, factor_s)`.
#[derive(Debug, Clone, Copy)]
struct QwenVae21AvgDown3D {
    in_channels: usize,
    out_channels: usize,
    factor_t: usize,
    factor_s: usize,
}

impl QwenVae21AvgDown3D {
    fn new(
        in_channels: usize,
        out_channels: usize,
        factor_t: usize,
        factor_s: usize,
    ) -> Result<Self> {
        if in_channels == 0 || out_channels == 0 || factor_t == 0 || factor_s == 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenVae21AvgDown3D: dimensions and factors must be > 0 (in={in_channels}, out={out_channels}, ft={factor_t}, fs={factor_s})"
                ),
            ));
        }
        let factor = factor_t
            .checked_mul(factor_s)
            .and_then(|v| v.checked_mul(factor_s))
            .ok_or_else(|| Error::new(Status::InvalidArg, "QwenVae21AvgDown3D: factor overflow"))?;
        let total = in_channels.checked_mul(factor).ok_or_else(|| {
            Error::new(Status::InvalidArg, "QwenVae21AvgDown3D: channel overflow")
        })?;
        if !total.is_multiple_of(out_channels) {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenVae21AvgDown3D: in_channels ({in_channels}) * factor ({factor}) must be divisible by out_channels ({out_channels})"
                ),
            ));
        }
        Ok(Self {
            in_channels,
            out_channels,
            factor_t,
            factor_s,
        })
    }

    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let shape = x.shape()?;
        if shape.len() != 4 || shape[3] as usize != self.in_channels {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenVae21AvgDown3D: expected [B, H, W, {}], got {:?}",
                    self.in_channels,
                    shape.as_ref()
                ),
            ));
        }
        let (b, h, w, in_c) = (shape[0], shape[1], shape[2], shape[3]);
        let fs = self.factor_s as i64;
        if h <= 0 || w <= 0 || h % fs != 0 || w % fs != 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenVae21AvgDown3D: spatial dims ({h}, {w}) must be positive multiples of factor_s={fs}"
                ),
            ));
        }

        // Fast path 1: identity (`down_blocks.4`: 768 -> 768, ft=1, fs=1)
        if self.factor_t == 1 && self.factor_s == 1 && self.in_channels == self.out_channels {
            return Ok(x.clone());
        }

        // Fast path 2: 2x2 spatial average (`down_blocks.0`: 96 -> 96, ft=1, fs=2)
        if self.factor_t == 1 && self.factor_s == 2 && self.in_channels == self.out_channels {
            return x
                .reshape(&[b, h / 2, 2, w / 2, 2, in_c])?
                .mean(Some(&[2, 4]), Some(false));
        }

        // Fast path 3: temporal zero-pad + 2x2 spatial average interleaved into odd channels
        // (`down_blocks.1..3`: 96->192, 192->384, 384->768, ft=2, fs=2, out_c = 2 * in_c).
        // Zero-pads axis -1 directly (avoiding a separate `zeros` allocation + 2-input `stack`).
        if self.factor_t == 2 && self.factor_s == 2 && self.out_channels == 2 * self.in_channels {
            let avg = x
                .reshape(&[b, h / 2, 2, w / 2, 2, in_c])?
                .mean(Some(&[2, 4]), Some(false))?;
            return avg
                .reshape(&[b, h / 2, w / 2, in_c, 1])?
                .pad(&[0, 0, 0, 0, 0, 0, 0, 0, 1, 0], 0.0)?
                .reshape(&[b, h / 2, w / 2, self.out_channels as i64]);
        }

        // General exact NHWC fallback for arbitrary valid (in_c, out_c, factor_t, factor_s).
        let ft = self.factor_t as i64;
        let out_c = self.out_channels as i64;
        let factor = (self.factor_t * self.factor_s * self.factor_s) as i64;
        let group_size = (in_c * factor) / out_c;

        let x_5d = x.reshape(&[b, 1, h, w, in_c])?;
        let x_padded = if self.factor_t > 1 {
            x_5d.pad(
                &[0, 0, (self.factor_t - 1) as i32, 0, 0, 0, 0, 0, 0, 0],
                0.0,
            )?
        } else {
            x_5d
        };
        x_padded
            .reshape(&[b, ft, h / fs, fs, w / fs, fs, in_c])?
            .transpose(Some(&[0, 2, 4, 6, 1, 3, 5]))?
            .reshape(&[b, h / fs, w / fs, out_c, group_size])?
            .mean(Some(&[4]), Some(false))
    }
}

/// Exact `T = 1` (`first_chunk = true`) NHWC equivalent of
/// `QwenImage21DupUp3D(in_channels, out_channels, factor_t, factor_s)`.
///
/// Matches `diffusers` `QwenImage21DupUp3D(..., first_chunk=True)` bit-for-bit on `[B, C_in, T=1, H, W]`:
/// - `factor_t = 2, factor_s = 2, in_c == out_c`: exact 2×2 spatial nearest-neighbor upsample
///   (`up_blocks.0, 1`: `1152 -> 1152`).
/// - `factor_t = 2, factor_s = 2, in_c == 2 * out_c`: select odd input channels `x[..., 1::2]`,
///   then 2×2 spatial nearest-neighbor upsample (`up_blocks.2`: `1152 -> 576`).
/// - `factor_t = 1, factor_s = 2, in_c == 2 * out_c`: top row (`fh = 0`) of each 2×2 block
///   receives even channel `2*c`, bottom row (`fh = 1`) receives odd channel `2*c + 1`,
///   duplicated horizontally (`fw = 0, 1`) (`up_blocks.3`: `576 -> 288`).
/// - General fallback for any other valid `(in_c, out_c, factor_t, factor_s)`.
#[derive(Debug, Clone, Copy)]
struct QwenVae21DupUp3D {
    in_channels: usize,
    out_channels: usize,
    factor_t: usize,
    factor_s: usize,
}

impl QwenVae21DupUp3D {
    fn new(
        in_channels: usize,
        out_channels: usize,
        factor_t: usize,
        factor_s: usize,
    ) -> Result<Self> {
        if in_channels == 0 || out_channels == 0 || factor_t == 0 || factor_s == 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenVae21DupUp3D: dimensions and factors must be > 0 (in={in_channels}, out={out_channels}, ft={factor_t}, fs={factor_s})"
                ),
            ));
        }
        let factor = factor_t
            .checked_mul(factor_s)
            .and_then(|v| v.checked_mul(factor_s))
            .ok_or_else(|| Error::new(Status::InvalidArg, "QwenVae21DupUp3D: factor overflow"))?;
        let total = out_channels
            .checked_mul(factor)
            .ok_or_else(|| Error::new(Status::InvalidArg, "QwenVae21DupUp3D: channel overflow"))?;
        if !total.is_multiple_of(in_channels) {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenVae21DupUp3D: out_channels ({out_channels}) * factor ({factor}) must be divisible by in_channels ({in_channels})"
                ),
            ));
        }
        Ok(Self {
            in_channels,
            out_channels,
            factor_t,
            factor_s,
        })
    }

    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let shape = x.shape()?;
        if shape.len() != 4 || shape[3] as usize != self.in_channels {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenVae21DupUp3D: expected [B, H, W, {}], got {:?}",
                    self.in_channels,
                    shape.as_ref()
                ),
            ));
        }
        let (b, h, w, in_c) = (shape[0], shape[1], shape[2], shape[3]);
        if h <= 0 || w <= 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!("QwenVae21DupUp3D: spatial dims must be > 0, got ({h}, {w})"),
            ));
        }
        let out_c = self.out_channels as i64;

        // Fast path 1: 2x2 nearest-neighbor upsample (`up_blocks.0, 1`: 1152 -> 1152, ft=2, fs=2)
        if self.factor_t == 2 && self.factor_s == 2 && self.in_channels == self.out_channels {
            return x
                .reshape(&[b, h, 1, w, 1, out_c])?
                .broadcast_to(&[b, h, 2, w, 2, out_c])?
                .reshape(&[b, 2 * h, 2 * w, out_c]);
        }

        // Fast path 2: odd channels `x[..., 1::2]` + 2x2 nearest-neighbor upsample
        // (`up_blocks.2`: 1152 -> 576, ft=2, fs=2, in_c = 2 * out_c).
        if self.factor_t == 2 && self.factor_s == 2 && self.in_channels == 2 * self.out_channels {
            let odd = x.reshape(&[b, h, w, out_c, 2])?.slice_axis(4, 1, 2)?;
            return odd
                .reshape(&[b, h, 1, w, 1, out_c])?
                .broadcast_to(&[b, h, 2, w, 2, out_c])?
                .reshape(&[b, 2 * h, 2 * w, out_c]);
        }

        // Fast path 3: even channels -> top row (fh=0), odd channels -> bottom row (fh=1),
        // duplicated horizontally across (fw=0, 1) (`up_blocks.3`: 576 -> 288, ft=1, fs=2).
        if self.factor_t == 1 && self.factor_s == 2 && self.in_channels == 2 * self.out_channels {
            return x
                .reshape(&[b, h, w, out_c, 2])?
                .transpose(Some(&[0, 1, 4, 2, 3]))?
                .reshape(&[b, 2 * h, w, 1, out_c])?
                .broadcast_to(&[b, 2 * h, w, 2, out_c])?
                .reshape(&[b, 2 * h, 2 * w, out_c]);
        }

        // General exact NHWC fallback for arbitrary valid (in_c, out_c, factor_t, factor_s)
        // with `first_chunk = true` (keeps temporal slice `t_k = factor_t - 1`).
        let ft = self.factor_t as i64;
        let fs = self.factor_s as i64;
        let factor = (self.factor_t * self.factor_s * self.factor_s) as i64;
        let repeats = (out_c * factor) / in_c;

        x.reshape(&[b, h, w, in_c, 1])?
            .broadcast_to(&[b, h, w, in_c, repeats])?
            .reshape(&[b, h, w, out_c, ft, fs, fs])?
            .slice_axis(4, ft - 1, ft)?
            .reshape(&[b, h, w, out_c, fs, fs])?
            .transpose(Some(&[0, 1, 4, 2, 5, 3]))?
            .reshape(&[b, h * fs, w * fs, out_c])
    }
}

/// Residual block: `norm1 -> silu -> conv1 -> norm2 -> silu -> conv2 + shortcut(x)`.
struct QwenVae21ResBlock {
    norm1: QwenVae21RmsNorm,
    conv1: Vae21Conv2d,
    norm2: QwenVae21RmsNorm,
    conv2: Vae21Conv2d,
    shortcut: Option<Vae21Linear>,
}

impl QwenVae21ResBlock {
    /// Forward pass with optional precomputed `pre_act = silu(norm1(x))` and optional fusion of
    /// `conv2` bias + residual add into a downstream `QwenVae21RmsNorm` (`(norm, apply_silu, emit_h)`).
    fn forward_with_next(
        &self,
        x: &MxArray,
        pre_act: Option<&MxArray>,
        next_norm: Option<(&QwenVae21RmsNorm, bool, bool)>,
    ) -> Result<(Option<MxArray>, Option<MxArray>)> {
        let shortcut_owned;
        let residual = match &self.shortcut {
            Some(sc) => {
                shortcut_owned = sc.forward(x)?;
                &shortcut_owned
            }
            None => x,
        };

        let h1_owned;
        let h1 = match pre_act {
            Some(pa) => pa,
            None => {
                h1_owned = self.norm1.forward_silu(x)?;
                &h1_owned
            }
        };

        // conv1 -> norm2 -> SiLU:
        // On Metal 4 NAX routed convs (96->96, 288->144, 144->144) or custom CUDA SM80+ BF16
        // convs, fuse bias inside the conv epilogue; otherwise fuse conv1 bias into norm2.
        let h2 = if let Some(c1) = try_gpu_conv2d_3x3_bf16(
            h1,
            &self.conv1.weight,
            self.conv1.bias.as_ref(),
            None,
            self.conv1.stride,
            self.conv1.padding,
        )? {
            self.norm2.forward_silu(&c1)?
        } else {
            let c1_raw = self.conv1.forward_without_bias(h1)?;
            let (_, activated) =
                self.norm2
                    .forward_fused(&c1_raw, self.conv1.bias.as_ref(), None, true, false)?;
            activated
        };

        // conv2 + residual (+ optional fused downstream norm/SiLU):
        if let Some(h) = try_gpu_conv2d_3x3_bf16(
            &h2,
            &self.conv2.weight,
            self.conv2.bias.as_ref(),
            Some(residual),
            self.conv2.stride,
            self.conv2.padding,
        )? {
            return match next_norm {
                None => Ok((Some(h), None)),
                Some((norm, apply_silu, emit_h)) => {
                    let next_act = if apply_silu {
                        norm.forward_silu(&h)?
                    } else {
                        norm.forward(&h)?
                    };
                    Ok((if emit_h { Some(h) } else { None }, Some(next_act)))
                }
            };
        }

        match next_norm {
            None => {
                let c2 = self.conv2.forward(&h2)?;
                Ok((Some(c2.add(residual)?), None))
            }
            Some((norm, apply_silu, emit_h)) => {
                let c2_raw = self.conv2.forward_without_bias(&h2)?;
                let (h_out, next_act) = norm.forward_fused(
                    &c2_raw,
                    self.conv2.bias.as_ref(),
                    Some(residual),
                    apply_silu,
                    emit_h,
                )?;
                Ok((h_out, Some(next_act)))
            }
        }
    }

    #[cfg(test)]
    fn forward_unfused(&self, x: &MxArray) -> Result<MxArray> {
        let residual = match &self.shortcut {
            Some(sc) => sc.forward(x)?,
            None => x.clone(),
        };
        let h = self.norm1.forward_silu(x)?;
        let h = self.conv1.forward(&h)?;
        let h = self.norm2.forward_silu(&h)?;
        let h = self.conv2.forward(&h)?;
        h.add(&residual)
    }
}

/// Exact O(N)-memory chunked online-softmax scaled dot-product attention for `[B, H, N, C]`.
///
/// Streams over query chunks of size `bq` and key/value chunks of size `bk`, accumulating
/// running log-sum-exp state `(m, l, acc)` in `Float32` and casting each completed query chunk
/// back to `q.dtype()`. Peak score buffer is `[B, H, bq, bk]` FP32 (2 MiB at
/// `B=1, H=1, bq=512, bk=1024`) regardless of `N`.
fn chunked_sdpa_exact(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    scale: f64,
    bq: i64,
    bk: i64,
) -> Result<MxArray> {
    let q_shape = q.shape()?;
    let k_shape = k.shape()?;
    let v_shape = v.shape()?;
    if q_shape.len() != 4 || k_shape.len() != 4 || v_shape.len() != 4 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "chunked_sdpa_exact: expected 4D [B, H, N, C] tensors, got q={:?}, k={:?}, v={:?}",
                q_shape.as_ref(),
                k_shape.as_ref(),
                v_shape.as_ref()
            ),
        ));
    }
    if bq <= 0 || bk <= 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("chunked_sdpa_exact: block sizes must be > 0, got bq={bq}, bk={bk}"),
        ));
    }
    let n_q = q_shape[2];
    let n_kv = k_shape[2];
    if v_shape[2] != n_kv {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "chunked_sdpa_exact: K ({n_kv}) and V ({}) sequence lengths mismatch",
                v_shape[2]
            ),
        ));
    }
    let orig_dtype = q.dtype()?;
    if n_q == 0 {
        return MxArray::zeros(&[q_shape[0], q_shape[1], 0, v_shape[3]], Some(orig_dtype));
    }
    if n_kv == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "chunked_sdpa_exact: key/value sequence length must be > 0",
        ));
    }

    let k_dtype = k.dtype()?;
    let v_dtype = v.dtype()?;
    let num_q_chunks = ((n_q + bq - 1) / bq) as usize;
    let mut out_chunks: Vec<MxArray> = Vec::with_capacity(num_q_chunks);

    let mut q_start = 0i64;
    while q_start < n_q {
        let q_end = (q_start + bq).min(n_q);
        let q_i = q.slice_axis(2, q_start, q_end)?;
        let q_i_f32 = if orig_dtype != DType::Float32 {
            q_i.astype(DType::Float32)?
        } else {
            q_i
        };

        let mut m_opt: Option<MxArray> = None;
        let mut l_opt: Option<MxArray> = None;
        let mut acc_opt: Option<MxArray> = None;

        let mut k_start = 0i64;
        while k_start < n_kv {
            let k_end = (k_start + bk).min(n_kv);
            let k_j = k.slice_axis(2, k_start, k_end)?;
            let k_j_f32 = if k_dtype != DType::Float32 {
                k_j.astype(DType::Float32)?
            } else {
                k_j
            };
            let v_j = v.slice_axis(2, k_start, k_end)?;
            let v_j_f32 = if v_dtype != DType::Float32 {
                v_j.astype(DType::Float32)?
            } else {
                v_j
            };

            let k_j_t_f32 = k_j_f32.transpose(Some(&[0, 1, 3, 2]))?;
            let scores = q_i_f32.matmul(&k_j_t_f32)?.mul_scalar(scale)?;
            let block_max = scores.max(Some(&[-1]), Some(true))?;

            match (m_opt.take(), l_opt.take(), acc_opt.take()) {
                (None, _, _) => {
                    let p = scores.sub(&block_max)?.exp()?;
                    let l = p.sum(Some(&[-1]), Some(true))?;
                    let acc = p.matmul(&v_j_f32)?;
                    m_opt = Some(block_max);
                    l_opt = Some(l);
                    acc_opt = Some(acc);
                }
                (Some(m), Some(l), Some(acc)) => {
                    let m_new = m.maximum(&block_max)?;
                    let alpha = m.sub(&m_new)?.exp()?;
                    let p = scores.sub(&m_new)?.exp()?;
                    let l_new = l.mul(&alpha)?.add(&p.sum(Some(&[-1]), Some(true))?)?;
                    let acc_new = acc.mul(&alpha)?.add(&p.matmul(&v_j_f32)?)?;
                    m_opt = Some(m_new);
                    l_opt = Some(l_new);
                    acc_opt = Some(acc_new);
                }
                _ => unreachable!("(m, l, acc) are always initialized together"),
            }

            k_start = k_end;
        }

        let l = l_opt.ok_or_else(|| {
            Error::from_reason("QwenImage21Vae: online SDPA missing normalizer l")
        })?;
        let acc = acc_opt.ok_or_else(|| {
            Error::from_reason("QwenImage21Vae: online SDPA missing accumulator acc")
        })?;
        let out_i_f32 = acc.div(&l)?;
        let out_i = if orig_dtype != DType::Float32 {
            out_i_f32.astype(orig_dtype)?
        } else {
            out_i_f32
        };
        MxArray::async_eval_arrays_with_context(&[&out_i], "qwen_image_21_vae_sdpa_chunk")?;
        out_chunks.push(out_i);

        q_start = q_end;
    }

    if out_chunks.len() == 1 {
        return out_chunks
            .pop()
            .ok_or_else(|| Error::from_reason("QwenImage21Vae: missing single SDPA output chunk"));
    }
    let refs: Vec<&MxArray> = out_chunks.iter().collect();
    MxArray::concatenate_many(refs, Some(2))
}

/// Single-head spatial self-attention block used in encoder (`D = 768`) and decoder (`D = 1152`) mid blocks.
struct QwenVae21AttentionBlock {
    norm: QwenVae21RmsNorm,
    to_qkv: Vae21Linear,
    proj: Vae21Linear,
    channels: i64,
    /// Compute dtype for `to_qkv -> SDPA -> proj`. In `Vae21Precision::Hybrid`, decoder mid-block
    /// attention runs in `BFloat16` (unlocking `qwen_image_sdpa_d1152_nax_bf16`) on the O(1)
    /// `RMSNorm` activations while `norm` and the residual highway remain `Float32`.
    compute_dtype: DType,
}

impl QwenVae21AttentionBlock {
    /// Run QKV projection + single-head SDPA + output projection on an already-normalized input `norm_x`.
    /// Does not add the residual connection so callers can fuse `proj + x + next_norm + SiLU`.
    fn forward_from_norm(&self, norm_x: &MxArray) -> Result<MxArray> {
        let shape = norm_x.shape()?;
        if shape.len() != 4 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenVae21AttentionBlock: expected 4D [B, H, W, C], got {:?}",
                    shape.as_ref()
                ),
            ));
        }
        let (b, h, w, c) = (shape[0], shape[1], shape[2], shape[3]);
        if c != self.channels {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenVae21AttentionBlock: expected {} channels, got {}",
                    self.channels, c
                ),
            ));
        }

        let orig_dtype = norm_x.dtype()?;
        let attn_in_owned;
        let attn_in = if orig_dtype != self.compute_dtype {
            attn_in_owned = norm_x.astype(self.compute_dtype)?;
            &attn_in_owned
        } else {
            norm_x
        };

        let qkv = self.to_qkv.forward(attn_in)?; // [B, H, W, 3 * C]
        let n = h * w;
        let qkv_flat = qkv.reshape(&[b, 1, n, 3 * c])?;
        let parts = qkv_flat.split(3, Some(-1))?;
        let (q, k, v) = (&parts[0], &parts[1], &parts[2]);

        let scale = 1.0 / (c as f64).sqrt();
        // Metal 4 NAX / CUDA SM >= 8.0 FlashAttention for 1-head spatial self-attention
        // (D in {384, 768, 1152}, BF16).
        let fast_attn = if metal_ops_available()
            && caps().metal_nax
            && matches!(c, 384 | 768 | 1152)
            && q.dtype()? == DType::BFloat16
        {
            // SAFETY: `q`, `k`, `v` are live `MxArray` handles; `out_bshd = false` returns `[B, 1, H*W, C]`.
            let handle = unsafe {
                sys::mlx_qwen_image_sdpa_nax(
                    q.as_raw_ptr().cast_const(),
                    k.as_raw_ptr().cast_const(),
                    v.as_raw_ptr().cast_const(),
                    scale as f32,
                    false,
                )
            };
            if !handle.is_null() {
                Some(MxArray::from_handle(handle, "qwen_image_21_vae_sdpa_nax")?)
            } else {
                None
            }
        } else if qwen_image_cuda_fast_enabled()
            && caps().cuda_sm.is_some_and(|(maj, _)| maj >= 8)
            && matches!(c, 384 | 768 | 1152)
            && q.dtype()? == DType::BFloat16
        {
            // SAFETY: `q`, `k`, `v` are live `MxArray` handles; `out_bshd = false` returns `[B, 1, H*W, C]`.
            let handle = unsafe {
                sys::mlx_qwen_image_vae_sdpa_cuda(
                    q.as_raw_ptr().cast_const(),
                    k.as_raw_ptr().cast_const(),
                    v.as_raw_ptr().cast_const(),
                    scale as f32,
                    false,
                )
            };
            if !handle.is_null() {
                Some(MxArray::from_handle(handle, "qwen_image_21_vae_sdpa_cuda")?)
            } else {
                None
            }
        } else {
            None
        };
        let attn = match fast_attn {
            Some(a) => a,
            None if n > CHUNKED_SDPA_THRESHOLD => {
                chunked_sdpa_exact(q, k, v, scale, CHUNKED_SDPA_BQ, CHUNKED_SDPA_BK)?
            }
            None => scaled_dot_product_attention(q, k, v, scale, None)?,
        };

        let attn_nhwc = attn.reshape(&[b, h, w, c])?;
        let out = self.proj.forward(&attn_nhwc)?;
        if out.dtype()? != orig_dtype {
            out.astype(orig_dtype)
        } else {
            Ok(out)
        }
    }

    #[cfg(test)]
    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let norm_x = self.norm.forward(x)?;
        let out = self.forward_from_norm(&norm_x)?;
        out.add(x)
    }
}

/// Shared 4-phase 2×2 direct convolution helper for exact `Conv3x3(Nearest2x(x), W, pad=1) + bias`.
/// Avoids both the 4×-larger nearest-neighbor buffer and MLX's 3×3 Winograd transform.
fn forward_upsample2x_4phase(
    x: &MxArray,
    phases: [&MxArray; 4],
    bias: Option<&MxArray>,
) -> Result<MxArray> {
    let shape = x.shape()?;
    let (b, h, w, c) = (shape[0], shape[1], shape[2], shape[3]);
    let c_out = phases[0].shape_at(0)?;
    let xp = x.pad(&[0, 0, 1, 1, 1, 1, 0, 0], 0.0)?;
    let x00 = xp.slice(&[0, 0, 0, 0], &[b, h + 1, w + 1, c])?;
    let x01 = xp.slice(&[0, 0, 1, 0], &[b, h + 1, w + 2, c])?;
    let x10 = xp.slice(&[0, 1, 0, 0], &[b, h + 2, w + 1, c])?;
    let x11 = xp.slice(&[0, 1, 1, 0], &[b, h + 2, w + 2, c])?;
    let y0 = conv2d_forward(&x00, phases[0], None, (1, 1), (0, 0), (1, 1), 1)?;
    let y1 = conv2d_forward(&x01, phases[1], None, (1, 1), (0, 0), (1, 1), 1)?;
    let y2 = conv2d_forward(&x10, phases[2], None, (1, 1), (0, 0), (1, 1), 1)?;
    let y3 = conv2d_forward(&x11, phases[3], None, (1, 1), (0, 0), (1, 1), 1)?;
    let top = MxArray::stack(vec![&y0, &y1], Some(3))?.reshape(&[b, h, 2 * w, c_out])?;
    let bot = MxArray::stack(vec![&y2, &y3], Some(3))?.reshape(&[b, h, 2 * w, c_out])?;
    let out = MxArray::stack(vec![&top, &bot], Some(2))?.reshape(&[b, 2 * h, 2 * w, c_out])?;
    match bias {
        Some(b_arr) => out.add(b_arr),
        None => Ok(out),
    }
}

/// Resident weight representation for [`QwenVae21Resample::Upsample`].
/// Drops the unfolded 3×3 `conv.weight` whenever 4-phase weights are populated to save VAE RAM.
enum UpsampleWeights {
    /// Standard Nearest2x + 3×3 OHWI conv (fallback when neither NAX nor 4-phase folding applies).
    Conv(Vae21Conv2d),
    /// Pre-folded 4-phase `[4, C_out, 2, 2, C_in]` BF16 weights for Metal 4 NAX
    /// (`qwen_image_upsample2x_conv2d_3x3_nax_bf16`), with 4-phase direct conv fallback.
    NaxBf16 {
        w_phases: MxArray,
        bias: Option<MxArray>,
    },
    /// Pre-folded 4-phase `[C_out, 2, 2, C_in]` weights (FP32 or BF16) for large-resolution
    /// upsamplers (`up_blocks[3]`, `H/2 -> H`), avoiding MLX's 3×3 Winograd scratch and error.
    FourPhase {
        phases: [MxArray; 4],
        bias: Option<MxArray>,
    },
}

/// Spatial downsampling or upsampling block for `T = 1` (temporal `time_conv` ignored).
enum QwenVae21Resample {
    /// Asymmetric zero-pad `(bottom=1, right=1)` + `Conv2d(C, C, k=3, stride=2, pad=0)`.
    Downsample(Vae21Conv2d),
    /// Nearest-neighbor 2× upsample + `Conv2d(C, C, k=3, stride=1, pad=1)`.
    Upsample(UpsampleWeights),
}

impl QwenVae21Resample {
    fn upsample(conv: Vae21Conv2d, use_4phase: bool) -> Result<Self> {
        let w_dtype = conv.weight.dtype()?;
        let w_shape = conv.weight.shape()?;
        let is_3x3_s1_p1 = conv.stride == (1, 1)
            && conv.padding == (1, 1)
            && w_shape.len() == 4
            && w_shape[1] == 3
            && w_shape[2] == 3;
        if metal_ops_available()
            && caps().metal_nax
            && is_3x3_s1_p1
            && w_dtype == DType::BFloat16
            && w_shape[0] >= 32
            && w_shape[0] % 32 == 0
            && w_shape[3] >= 32
            && w_shape[3] % 32 == 0
        {
            let w_phases = fold_upsample2x_conv3x3_phases(&conv.weight)?;
            return Ok(QwenVae21Resample::Upsample(UpsampleWeights::NaxBf16 {
                w_phases,
                bias: conv.bias,
            }));
        }
        // 4-phase 2x2 folding avoids MLX's Metal 3x3 Winograd scratch/precision loss; on CUDA,
        // cuDNN already executes native NHWC implicit-GEMM 3x3 Tensor Core convs in a single launch.
        if use_4phase && is_3x3_s1_p1 && !cuda_ops_available() {
            let phases_f32 = fold_upsample2x_conv3x3_phases_f32(&conv.weight)?;
            let phases = if w_dtype == DType::Float32 {
                phases_f32
            } else {
                let [p0, p1, p2, p3] = phases_f32;
                [
                    p0.astype(w_dtype)?,
                    p1.astype(w_dtype)?,
                    p2.astype(w_dtype)?,
                    p3.astype(w_dtype)?,
                ]
            };
            return Ok(QwenVae21Resample::Upsample(UpsampleWeights::FourPhase {
                phases,
                bias: conv.bias,
            }));
        }
        Ok(QwenVae21Resample::Upsample(UpsampleWeights::Conv(conv)))
    }

    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        match self {
            QwenVae21Resample::Downsample(conv) => {
                // NHWC [B, H, W, C]: pad 1 at bottom of H and 1 at right of W (preserves BF16).
                let padded = x.pad(&[0, 0, 0, 1, 0, 1, 0, 0], 0.0)?;
                conv.forward(&padded)
            }
            QwenVae21Resample::Upsample(weights) => {
                let shape = x.shape()?;
                if shape.len() != 4 {
                    return Err(Error::new(
                        Status::InvalidArg,
                        format!(
                            "QwenVae21Resample::Upsample: expected 4D [B, H, W, C], got {:?}",
                            shape.as_ref()
                        ),
                    ));
                }
                match weights {
                    UpsampleWeights::NaxBf16 { w_phases, bias } => {
                        if let Some(out) =
                            try_metal_upsample2x_conv2d_3x3_nax(x, w_phases, bias.as_ref())?
                        {
                            return Ok(out);
                        }
                        // Exact 4-phase direct conv fallback sliced from `w_phases [4, C_out, 2, 2, C_in]`.
                        let wp_shape = w_phases.shape()?;
                        let phase_shape = [wp_shape[1], wp_shape[2], wp_shape[3], wp_shape[4]];
                        let p0 = w_phases.slice_axis(0, 0, 1)?.reshape(&phase_shape)?;
                        let p1 = w_phases.slice_axis(0, 1, 2)?.reshape(&phase_shape)?;
                        let p2 = w_phases.slice_axis(0, 2, 3)?.reshape(&phase_shape)?;
                        let p3 = w_phases.slice_axis(0, 3, 4)?.reshape(&phase_shape)?;
                        forward_upsample2x_4phase(x, [&p0, &p1, &p2, &p3], bias.as_ref())
                    }
                    UpsampleWeights::FourPhase { phases, bias } => forward_upsample2x_4phase(
                        x,
                        [&phases[0], &phases[1], &phases[2], &phases[3]],
                        bias.as_ref(),
                    ),
                    UpsampleWeights::Conv(conv) => {
                        if let Some(out) = try_cuda_upsample2x_conv2d_3x3_bf16(
                            x,
                            &conv.weight,
                            conv.bias.as_ref(),
                            conv.stride,
                            conv.padding,
                        )? {
                            return Ok(out);
                        }
                        let (b, h, w, c) = (shape[0], shape[1], shape[2], shape[3]);
                        let up = x
                            .reshape(&[b, h, 1, w, 1, c])?
                            .broadcast_to(&[b, h, 2, w, 2, c])?
                            .reshape(&[b, 2 * h, 2 * w, c])?;
                        conv.forward(&up)
                    }
                }
            }
        }
    }
}

/// Mid block shared by encoder (`D = 768`) and decoder (`D = 1152`): `ResBlock -> Attention -> ResBlock`.
struct QwenVae21MidBlock {
    res0: QwenVae21ResBlock,
    attn: QwenVae21AttentionBlock,
    res1: QwenVae21ResBlock,
}

impl QwenVae21MidBlock {
    fn forward_with_next(
        &self,
        x: &MxArray,
        pre_act: Option<&MxArray>,
        next_norm: Option<(&QwenVae21RmsNorm, bool, bool)>,
    ) -> Result<(Option<MxArray>, Option<MxArray>)> {
        // res0 -> fused into attn.norm (no SiLU, emit h0 for attention residual)
        let (h0_opt, norm_x_opt) =
            self.res0
                .forward_with_next(x, pre_act, Some((&self.attn.norm, false, true)))?;
        let h0 = h0_opt.ok_or_else(|| Error::from_reason("QwenVae21MidBlock: missing h0"))?;
        let norm_x =
            norm_x_opt.ok_or_else(|| Error::from_reason("QwenVae21MidBlock: missing norm_x"))?;

        // attn -> fused residual add + res1.norm1 + SiLU (emit h1 for res1 residual)
        let attn_proj = self.attn.forward_from_norm(&norm_x)?;
        let (h1_opt, res1_pre_act) =
            self.res1
                .norm1
                .forward_fused(&attn_proj, None, Some(&h0), true, true)?;
        let h1 = h1_opt.ok_or_else(|| Error::from_reason("QwenVae21MidBlock: missing h1"))?;

        self.res1
            .forward_with_next(&h1, Some(&res1_pre_act), next_norm)
    }
}

/// Encoder residual downsampling stage (`QwenImage21ResidualDownBlock`).
struct QwenVae21ResidualDownBlock {
    resnets: Vec<QwenVae21ResBlock>,
    downsampler: Option<QwenVae21Resample>,
    avg_shortcut: QwenVae21AvgDown3D,
}

impl QwenVae21ResidualDownBlock {
    fn forward(&self, x: &MxArray, pre_act: Option<&MxArray>) -> Result<MxArray> {
        let mut h = x.clone();
        let mut cur_pre_act = pre_act.cloned();
        for (i, res) in self.resnets.iter().enumerate() {
            let next_norm = self
                .resnets
                .get(i + 1)
                .map(|next| (&next.norm1, true, true));
            let (h_out, next_pa) = res.forward_with_next(&h, cur_pre_act.as_ref(), next_norm)?;
            h = h_out.ok_or_else(|| {
                Error::from_reason("QwenVae21ResidualDownBlock: missing intermediate h")
            })?;
            cur_pre_act = next_pa;
        }
        if let Some(ref ds) = self.downsampler {
            h = ds.forward(&h)?;
        }
        let shortcut = self.avg_shortcut.forward(x)?;
        h.add(&shortcut)
    }
}

struct QwenVae21Encoder {
    conv_in: Vae21Conv2d,
    down_blocks: Vec<QwenVae21ResidualDownBlock>,
    mid_block: QwenVae21MidBlock,
    norm_out: QwenVae21RmsNorm,
    conv_out: Vae21Conv2d,
}

impl QwenVae21Encoder {
    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        // Fuse conv_in bias + down_blocks[0].resnets[0].norm1 + SiLU when stage 0 exists.
        let (mut h, mut first_pre_act) = if let Some(first_stage) = self.down_blocks.first()
            && let Some(first_res) = first_stage.resnets.first()
        {
            let c_in_raw = self.conv_in.forward_without_bias(x)?;
            let (h0_opt, pre_act) = first_res.norm1.forward_fused(
                &c_in_raw,
                self.conv_in.bias.as_ref(),
                None,
                true,
                true,
            )?;
            let h0 =
                h0_opt.ok_or_else(|| Error::from_reason("QwenVae21Encoder: missing conv_in h0"))?;
            (h0, Some(pre_act))
        } else {
            (self.conv_in.forward(x)?, None)
        };

        for stage in &self.down_blocks {
            let pre_act = first_pre_act.take();
            h = stage.forward(&h, pre_act.as_ref())?;
            // Flush each completed downsampling stage asynchronously so MLX can recycle
            // high-resolution activation buffers without blocking the host.
            MxArray::async_eval_arrays_with_context(&[&h], "qwen_image_21_vae_enc_stage")?;
        }

        // Fuse mid_block.res1 conv2 bias + residual + encoder.norm_out + SiLU (emit_h = false).
        let (_, pre_out_opt) =
            self.mid_block
                .forward_with_next(&h, None, Some((&self.norm_out, true, false)))?;
        let pre_out =
            pre_out_opt.ok_or_else(|| Error::from_reason("QwenVae21Encoder: missing pre_out"))?;
        self.conv_out.forward(&pre_out)
    }
}

/// Decoder residual upsampling stage (`QwenImage21ResidualUpBlock`).
struct QwenVae21ResidualUpBlock {
    resnets: Vec<QwenVae21ResBlock>,
    upsampler: Option<QwenVae21Resample>,
    avg_shortcut: Option<QwenVae21DupUp3D>,
    /// Optional dtype transition right before `upsampler` + `avg_shortcut`. In `Hybrid` mode,
    /// `up_blocks[3]` casts `h` and `x` from `Float32 -> BFloat16` before the 2× spatial upsample
    /// (4× smaller cast) so `up_blocks[3].upsampler` runs on `qwen_image_upsample2x_conv2d_3x3_nax_bf16`
    /// and `DupUp3D` + add stay in `BFloat16`, halving full-resolution activation RAM.
    post_dtype: Option<DType>,
}

impl QwenVae21ResidualUpBlock {
    fn forward_with_next(
        &self,
        x: &MxArray,
        pre_act: Option<&MxArray>,
        next_norm: Option<(&QwenVae21RmsNorm, bool, bool)>,
    ) -> Result<(Option<MxArray>, Option<MxArray>)> {
        let has_post_op = self.upsampler.is_some() || self.avg_shortcut.is_some();
        let mut h_opt = Some(x.clone());
        let mut cur_pre_act: Option<MxArray> = pre_act.cloned();

        for (i, res) in self.resnets.iter().enumerate() {
            let is_last = i + 1 == self.resnets.len();
            let target_next = if !is_last {
                Some((&self.resnets[i + 1].norm1, true, true))
            } else if !has_post_op {
                next_norm
            } else {
                None
            };
            let h_in = h_opt
                .as_ref()
                .ok_or_else(|| Error::from_reason("QwenVae21ResidualUpBlock: missing h_in"))?;
            let (next_h, next_pa) =
                res.forward_with_next(h_in, cur_pre_act.as_ref(), target_next)?;
            h_opt = next_h;
            cur_pre_act = next_pa;
        }

        if has_post_op {
            let mut h = h_opt.ok_or_else(|| {
                Error::from_reason("QwenVae21ResidualUpBlock: missing h before upsampler")
            })?;
            let x_post_owned;
            let x_post = if let Some(target_dt) = self.post_dtype {
                if h.dtype()? != target_dt {
                    h = h.astype(target_dt)?;
                }
                if x.dtype()? != target_dt {
                    x_post_owned = x.astype(target_dt)?;
                    &x_post_owned
                } else {
                    x
                }
            } else {
                x
            };
            if let Some(ref up) = self.upsampler {
                h = up.forward(&h)?;
            }
            let shortcut_opt = match self.avg_shortcut {
                Some(ref sc) => Some(sc.forward(x_post)?),
                None => None,
            };
            match next_norm {
                None => {
                    if let Some(ref shortcut) = shortcut_opt {
                        h = h.add(shortcut)?;
                    }
                    Ok((Some(h), None))
                }
                Some((norm, apply_silu, emit_h)) => {
                    let (h_out, norm_out) =
                        norm.forward_fused(&h, None, shortcut_opt.as_ref(), apply_silu, emit_h)?;
                    Ok((h_out, Some(norm_out)))
                }
            }
        } else {
            Ok((h_opt, cur_pre_act))
        }
    }
}

struct QwenVae21Decoder {
    conv_in: Vae21Conv2d,
    mid_block: QwenVae21MidBlock,
    up_blocks: Vec<QwenVae21ResidualUpBlock>,
    norm_out: QwenVae21RmsNorm,
    conv_out: Vae21Conv2d,
    /// Compute dtype for the final full-resolution stage (`up_blocks[3].upsampler`,
    /// `up_blocks[last]`, `norm_out`, `conv_out`). In hybrid precision mode this is `BFloat16`
    /// while `conv_in..up_blocks[last-1]` resnets run in `Float32`.
    final_stage_dtype: DType,
}

impl QwenVae21Decoder {
    fn forward(&self, z: &MxArray, clamp_unit: bool) -> Result<MxArray> {
        // Fuse conv_in bias + mid_block.res0.norm1 + SiLU (emit h0 for res0 residual).
        // When `conv_in` routes through Metal 4 NAX or custom CUDA SM80+ BF16, fuse bias
        // directly in the conv epilogue so `h0 = c_in` avoids an extra copy inside RMSNorm.
        let (h0, mid_pre_act) = if let Some(c_in) = try_gpu_conv2d_3x3_bf16(
            z,
            &self.conv_in.weight,
            self.conv_in.bias.as_ref(),
            None,
            self.conv_in.stride,
            self.conv_in.padding,
        )? {
            let pre_act = self.mid_block.res0.norm1.forward_silu(&c_in)?;
            (c_in, pre_act)
        } else {
            let c_in_raw = self.conv_in.forward_without_bias(z)?;
            let (h0_opt, pre_act) = self.mid_block.res0.norm1.forward_fused(
                &c_in_raw,
                self.conv_in.bias.as_ref(),
                None,
                true,
                true,
            )?;
            let h0 =
                h0_opt.ok_or_else(|| Error::from_reason("QwenVae21Decoder: missing conv_in h0"))?;
            (h0, pre_act)
        };

        // Fuse `decoder.mid_block.res1` conv2 bias + residual into `up_blocks[0].resnets[0].norm1`
        // + SiLU when `up_blocks[0]` runs in the same dtype as `mid_block`.
        let first_up_norm = self
            .up_blocks
            .first()
            .filter(|_| self.up_blocks.len() > 1 || h0.dtype().ok() == Some(self.final_stage_dtype))
            .and_then(|stage| stage.resnets.first())
            .map(|res| (&res.norm1, true, true));
        let (mut h_opt, mut first_up_pre_act) =
            self.mid_block
                .forward_with_next(&h0, Some(&mid_pre_act), first_up_norm)?;
        drop(h0);
        drop(mid_pre_act);

        let mut pre_out_opt: Option<MxArray> = None;
        for (i, stage) in self.up_blocks.iter().enumerate() {
            let is_last_stage = i + 1 == self.up_blocks.len();
            let stage_pre_act = first_up_pre_act.take();
            let h_in = h_opt
                .take()
                .ok_or_else(|| Error::from_reason("QwenVae21Decoder: missing stage input"))?;
            if is_last_stage {
                let h_cast;
                let stage_in = if h_in.dtype()? != self.final_stage_dtype {
                    h_cast = h_in.astype(self.final_stage_dtype)?;
                    &h_cast
                } else {
                    &h_in
                };
                // Final stage (`up_blocks[4]`, 288->144, no upsampler/shortcut):
                // fuse last ResBlock conv2 bias + residual + decoder.norm_out + SiLU (emit_h = false)
                // to skip materializing the full-resolution residual tensor!
                let (_, pre_out) = stage.forward_with_next(
                    stage_in,
                    stage_pre_act.as_ref(),
                    Some((&self.norm_out, true, false)),
                )?;
                pre_out_opt = pre_out;
            } else {
                let (next_h, _) = stage.forward_with_next(&h_in, stage_pre_act.as_ref(), None)?;
                drop(h_in);
                drop(stage_pre_act);
                let mut next_h = next_h.ok_or_else(|| {
                    Error::from_reason("QwenVae21Decoder: missing upsample stage output")
                })?;
                // If the next stage is the final full-res BF16 stage and `stage` did not already
                // transition via `post_dtype`, cast before flushing to recycle the FP32 buffer.
                if i + 2 == self.up_blocks.len() && next_h.dtype()? != self.final_stage_dtype {
                    next_h = next_h.astype(self.final_stage_dtype)?;
                }
                // Flush each completed upsampling stage so MLX can recycle intermediate buffers
                // before allocating the next 4× larger feature map. On CUDA, evaluate synchronously
                // so `cudaLaunchHostFunc` returns each 288–576 MiB stage buffer to `buffer_cache_`
                // BEFORE the next stage allocates (avoiding multi-GiB WDDM commit spikes).
                if cuda_ops_available() {
                    MxArray::eval_arrays_with_context(&[&next_h], "vae21_decode_up_stage")?;
                } else {
                    MxArray::async_eval_arrays_with_context(
                        &[&next_h],
                        "qwen_image_21_vae_dec_stage",
                    )?;
                }
                h_opt = Some(next_h);
            }
        }

        let pre_out = match pre_out_opt {
            Some(po) => po,
            None => {
                let h = h_opt.ok_or_else(|| {
                    Error::from_reason("QwenVae21Decoder: missing final decoder tensor")
                })?;
                let h_cast;
                let norm_in = if h.dtype()? != self.final_stage_dtype {
                    h_cast = h.astype(self.final_stage_dtype)?;
                    &h_cast
                } else {
                    &h
                };
                self.norm_out.forward_silu(norm_in)?
            }
        };

        self.conv_out.forward_small_out(&pre_out, clamp_unit)
    }
}

/// Weight precision policy for [`AutoencoderKLQwenImage21`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vae21Precision {
    /// Preserve the checkpoint's native dtype everywhere.
    Native,
    /// Force a uniform dtype (`Float32`, `BFloat16`, or `Float16`) everywhere.
    Uniform(DType),
    /// Optimal mixed precision for official FP32 checkpoints:
    /// - Encoder + `quant_conv`: `BFloat16` (activations <= ~160, cos > 0.9998 vs FP32; unlocks NAX).
    /// - Decoder `post_quant_conv`, `conv_in`, `mid_block` resnets + `attn.norm`, and
    ///   `up_blocks[0..last-1]` resnets: `Float32` (preserves the high-magnitude residual highway).
    /// - Decoder `mid_block.attn` (`to_qkv -> SDPA -> proj`): `BFloat16` on the O(1) `RMSNorm`
    ///   output (unlocks `qwen_image_sdpa_d1152_nax_bf16`, eliminating the 64 MiB score matrix at 1K
    ///   and 6,000-op chunked SDPA at 2K untiled, while keeping `h0` FP32).
    /// - Decoder `up_blocks[last-1].upsampler` + `avg_shortcut` (`512->1024`, 288ch) +
    ///   `up_blocks[last]` (full-res `H×W`, `288->144`, `144->144`) + `norm_out` + `conv_out`:
    ///   `BFloat16` direct 4-phase / NAX (58+ dB PSNR, 0 alpha specks vs FP32; unlocks full-res
    ///   Metal 4 NAX kernels and halves full-res activation RAM).
    ///
    /// For non-FP32 checkpoints (e.g. pre-cast BF16 SafeTensors), falls back to native dtype.
    Hybrid,
}

struct WeightLoader21 {
    tensors: HashMap<String, MxArray>,
    prefix: &'static str,
    src_dtype: DType,
    dtype: DType,
    pending_eval: Vec<MxArray>,
}

impl WeightLoader21 {
    fn new(tensors: HashMap<String, MxArray>, initial_dtype: Option<DType>) -> Result<Self> {
        let prefix = if tensors.contains_key("quant_conv.weight") {
            ""
        } else if tensors.contains_key("vae.quant_conv.weight") {
            "vae."
        } else {
            return Err(Error::from_reason(
                "Unrecognized Qwen-Image 2.1 VAE safetensors key layout: expected 'quant_conv.weight'",
            ));
        };

        let probe_key = format!("{prefix}quant_conv.weight");
        let probe = tensors
            .get(&probe_key)
            .ok_or_else(|| Error::from_reason(format!("Missing probe tensor '{probe_key}'")))?;
        if probe.ndim()? != 4 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "Qwen-Image 2.1 VAE expects 4D conv weights ('{probe_key}' has {}D shape {:?}); \
                     use AutoencoderKLQwenImage for 5D v1 checkpoints",
                    probe.ndim()?,
                    probe.shape()?.as_ref()
                ),
            ));
        }

        let src_dtype = probe.dtype()?;
        if !matches!(src_dtype, DType::Float32 | DType::Float16 | DType::BFloat16) {
            return Err(Error::from_reason(format!(
                "Unsupported Qwen-Image 2.1 VAE weight dtype: {:?}",
                src_dtype
            )));
        }
        let dtype = match initial_dtype {
            Some(dt) if matches!(dt, DType::Float32 | DType::Float16 | DType::BFloat16) => dt,
            Some(dt) => {
                return Err(Error::from_reason(format!(
                    "Unsupported Qwen-Image 2.1 VAE target dtype: {:?}",
                    dt
                )));
            }
            None => src_dtype,
        };

        let pending_eval = Vec::with_capacity(tensors.len());
        Ok(Self {
            tensors,
            prefix,
            src_dtype,
            dtype,
            pending_eval,
        })
    }

    fn set_dtype(&mut self, dtype: DType) {
        self.dtype = dtype;
    }

    fn flush_eval(&mut self) -> Result<()> {
        if !self.pending_eval.is_empty() {
            let refs: Vec<&MxArray> = self.pending_eval.iter().collect();
            MxArray::eval_arrays_with_context(&refs, "qwen_image_21_vae_weights")?;
            self.pending_eval.clear();
        }
        Ok(())
    }

    fn finish_eval(mut self) -> Result<()> {
        self.tensors.clear();
        self.tensors.shrink_to_fit();
        self.flush_eval()?;
        crate::array::memory::synchronize_checked("qwen_image_21_vae_weights")?;
        // On CUDA, keep freed weight-loading staging blocks warm in the CUDA mempool instead of
        // calling `cudaMemPoolTrimTo(pool, 0)` (which re-triggers WDDM cold-alloc stalls).
        if !cuda_ops_available() {
            clear_cache();
        }
        Ok(())
    }

    fn take(&mut self, key: &str) -> Result<MxArray> {
        let full_key = if self.prefix.is_empty() {
            key.to_string()
        } else {
            format!("{}{}", self.prefix, key)
        };
        self.tensors.remove(&full_key).ok_or_else(|| {
            Error::from_reason(format!(
                "Missing Qwen-Image 2.1 VAE weight tensor '{full_key}'"
            ))
        })
    }

    fn load_rms_norm(&mut self, key: &str, channels: usize) -> Result<QwenVae21RmsNorm> {
        let mut gamma = self.take(key)?;
        if gamma.dtype()? != self.dtype {
            gamma = gamma.astype(self.dtype)?;
        }
        let norm = QwenVae21RmsNorm::new(&gamma, channels)?;
        self.pending_eval.push(norm.gamma.clone());
        Ok(norm)
    }

    fn load_conv2d(
        &mut self,
        prefix: &str,
        expected_in: usize,
        expected_out: usize,
        stride: (u32, u32),
        padding: (u32, u32),
    ) -> Result<Vae21Conv2d> {
        let w = self.take(&format!("{prefix}.weight"))?;
        let b = self.take(&format!("{prefix}.bias"))?;
        let conv = Vae21Conv2d::from_pytorch_4d(
            &w,
            Some(&b),
            Some(expected_in),
            Some(expected_out),
            stride,
            padding,
            self.dtype,
        )?;
        self.pending_eval.push(conv.weight.clone());
        if let Some(ref bias) = conv.bias {
            self.pending_eval.push(bias.clone());
        }
        Ok(conv)
    }

    /// Load a decoder 2× upsampler 3×3 convolution, folding 4-phase weights directly from FP32
    /// precision when applicable and dropping the unfolded 3×3 weight so only the surviving
    /// resident weight tensor(s) are materialized.
    fn load_upsampler(
        &mut self,
        prefix: &str,
        channels: usize,
        use_4phase: bool,
    ) -> Result<QwenVae21Resample> {
        let w = self.take(&format!("{prefix}.weight"))?;
        let b = self.take(&format!("{prefix}.bias"))?;
        let src_is_f32 = w.dtype()? == DType::Float32;
        let conv = Vae21Conv2d::from_pytorch_4d(
            &w,
            Some(&b),
            Some(channels),
            Some(channels),
            (1, 1),
            (1, 1),
            if src_is_f32 && self.dtype == DType::BFloat16 {
                DType::Float32
            } else {
                self.dtype
            },
        )?;
        let resample = if src_is_f32 && self.dtype == DType::BFloat16 {
            let bias_bf16 = conv
                .bias
                .map(|b_arr| b_arr.astype(DType::BFloat16))
                .transpose()?;
            let w_shape = conv.weight.shape()?;
            let is_3x3 = w_shape.len() == 4 && w_shape[1] == 3 && w_shape[2] == 3;
            if metal_ops_available()
                && caps().metal_nax
                && is_3x3
                && w_shape[0] >= 32
                && w_shape[0] % 32 == 0
                && w_shape[3] >= 32
                && w_shape[3] % 32 == 0
            {
                let w_phases = fold_upsample2x_conv3x3_phases(&conv.weight)?;
                QwenVae21Resample::Upsample(UpsampleWeights::NaxBf16 {
                    w_phases,
                    bias: bias_bf16,
                })
            } else if use_4phase && is_3x3 && !cuda_ops_available() {
                let [p0, p1, p2, p3] = fold_upsample2x_conv3x3_phases_f32(&conv.weight)?;
                QwenVae21Resample::Upsample(UpsampleWeights::FourPhase {
                    phases: [
                        p0.astype(DType::BFloat16)?,
                        p1.astype(DType::BFloat16)?,
                        p2.astype(DType::BFloat16)?,
                        p3.astype(DType::BFloat16)?,
                    ],
                    bias: bias_bf16,
                })
            } else {
                let conv_bf16 = Vae21Conv2d {
                    weight: conv.weight.astype(DType::BFloat16)?,
                    bias: bias_bf16,
                    stride: conv.stride,
                    padding: conv.padding,
                };
                QwenVae21Resample::Upsample(UpsampleWeights::Conv(conv_bf16))
            }
        } else {
            QwenVae21Resample::upsample(conv, use_4phase)?
        };

        if let QwenVae21Resample::Upsample(ref weights) = resample {
            match weights {
                UpsampleWeights::Conv(c) => {
                    self.pending_eval.push(c.weight.clone());
                    if let Some(ref bias) = c.bias {
                        self.pending_eval.push(bias.clone());
                    }
                }
                UpsampleWeights::NaxBf16 { w_phases, bias } => {
                    self.pending_eval.push(w_phases.clone());
                    if let Some(b_arr) = bias {
                        self.pending_eval.push(b_arr.clone());
                    }
                }
                UpsampleWeights::FourPhase { phases, bias } => {
                    for p in phases {
                        self.pending_eval.push(p.clone());
                    }
                    if let Some(b_arr) = bias {
                        self.pending_eval.push(b_arr.clone());
                    }
                }
            }
        }
        Ok(resample)
    }

    /// Load a PyTorch 4D 1×1 convolution (`[O, I, 1, 1]`, bias `[O]`) directly as a
    /// pre-transposed [`Vae21Linear`] layer (storing only `weight_t` + `bias`).
    fn load_conv1x1_as_linear(
        &mut self,
        prefix: &str,
        expected_in: usize,
        expected_out: usize,
    ) -> Result<Vae21Linear> {
        let w = self.take(&format!("{prefix}.weight"))?;
        let b = self.take(&format!("{prefix}.bias"))?;
        let shape = w.shape()?;
        if shape.len() != 4 || shape[2] != 1 || shape[3] != 1 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "load_conv1x1_as_linear({prefix}): expected 4D [O, I, 1, 1] weight, got {:?}",
                    shape.as_ref()
                ),
            ));
        }
        let (out_c, in_c) = (shape[0], shape[1]);
        if out_c as usize != expected_out || in_c as usize != expected_in {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "load_conv1x1_as_linear({prefix}): expected [{expected_out}, {expected_in}, 1, 1], got {:?}",
                    shape.as_ref()
                ),
            ));
        }
        let mut w_2d = w.reshape(&[out_c, in_c])?;
        if w_2d.dtype()? != self.dtype {
            w_2d = w_2d.astype(self.dtype)?;
        }
        let weight_t = w_2d.transpose(Some(&[1, 0]))?;
        let b_shape = b.shape()?;
        if b_shape.len() != 1 || b_shape[0] != out_c {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "load_conv1x1_as_linear({prefix}): expected bias [{}], got {:?}",
                    out_c,
                    b_shape.as_ref()
                ),
            ));
        }
        let b_cast = if b.dtype()? != self.dtype {
            b.astype(self.dtype)?
        } else {
            b
        };
        let linear = Vae21Linear {
            weight_t,
            bias: b_cast,
        };
        self.pending_eval.push(linear.weight_t.clone());
        self.pending_eval.push(linear.bias.clone());
        Ok(linear)
    }

    fn load_res_block(
        &mut self,
        prefix: &str,
        in_ch: usize,
        out_ch: usize,
    ) -> Result<QwenVae21ResBlock> {
        let norm1 = self.load_rms_norm(&format!("{prefix}.norm1.gamma"), in_ch)?;
        let conv1 = self.load_conv2d(&format!("{prefix}.conv1"), in_ch, out_ch, (1, 1), (1, 1))?;
        let norm2 = self.load_rms_norm(&format!("{prefix}.norm2.gamma"), out_ch)?;
        let conv2 = self.load_conv2d(&format!("{prefix}.conv2"), out_ch, out_ch, (1, 1), (1, 1))?;
        let shortcut = if in_ch != out_ch {
            Some(self.load_conv1x1_as_linear(&format!("{prefix}.conv_shortcut"), in_ch, out_ch)?)
        } else {
            None
        };
        Ok(QwenVae21ResBlock {
            norm1,
            conv1,
            norm2,
            conv2,
            shortcut,
        })
    }

    fn load_attention_block(
        &mut self,
        prefix: &str,
        channels: usize,
        compute_dtype: DType,
    ) -> Result<QwenVae21AttentionBlock> {
        let norm = self.load_rms_norm(&format!("{prefix}.norm.gamma"), channels)?;
        let prev_dtype = self.dtype;
        self.dtype = compute_dtype;
        let to_qkv =
            self.load_conv1x1_as_linear(&format!("{prefix}.to_qkv"), channels, channels * 3)?;
        let proj = self.load_conv1x1_as_linear(&format!("{prefix}.proj"), channels, channels)?;
        self.dtype = prev_dtype;
        Ok(QwenVae21AttentionBlock {
            norm,
            to_qkv,
            proj,
            channels: channels as i64,
            compute_dtype,
        })
    }

    fn load_mid_block(
        &mut self,
        prefix: &str,
        channels: usize,
        attn_compute_dtype: DType,
    ) -> Result<QwenVae21MidBlock> {
        let res0 = self.load_res_block(&format!("{prefix}.resnets.0"), channels, channels)?;
        let attn = self.load_attention_block(
            &format!("{prefix}.attentions.0"),
            channels,
            attn_compute_dtype,
        )?;
        let res1 = self.load_res_block(&format!("{prefix}.resnets.1"), channels, channels)?;
        Ok(QwenVae21MidBlock { res0, attn, res1 })
    }
}

/// Qwen-Image 2.1 RGBA 4-channel 16× spatial VAE (`AutoencoderKLQwenImage21`) for still images (`T = 1`).
pub struct AutoencoderKLQwenImage21 {
    config: QwenImage21VaeConfig,
    encoder_dtype: DType,
    decoder_in_dtype: DType,
    encoder: QwenVae21Encoder,
    decoder: QwenVae21Decoder,
    quant_conv: Vae21Linear,
    post_quant_conv: Vae21Linear,
    /// Per-channel latent mean `[1, 1, 1, z_dim]` in `Float32`.
    latents_mean: MxArray,
    /// Per-channel latent std `[1, 1, 1, z_dim]` in `Float32`.
    latents_std: MxArray,
}

impl AutoencoderKLQwenImage21 {
    /// Load `AutoencoderKLQwenImage21` weights from a Diffusers/Unsloth SafeTensors file.
    ///
    /// Defaults FP32 checkpoints (`Qwen/Qwen-Image-2.1/vae/diffusion_pytorch_model.safetensors`) to:
    /// - CUDA: [`Vae21Precision::Uniform(DType::BFloat16)`] (unlocks custom SM80+ BF16 NHWC Conv2d /
    ///   fused Upsample2x+Conv3x3 / SmallOut kernels with higher RGB & Alpha PSNR and zero workspace).
    /// - Metal/CPU: [`Vae21Precision::Hybrid`] (BF16 encoder, FP32 decoder residual highway through
    ///   `up_blocks[3]` resnets, BF16 `decoder.mid_block.attn` unlocking `qwen_image_sdpa_d1152_nax_bf16`,
    ///   and BF16 4-phase/NAX `up_blocks[3].upsampler` + full-resolution `up_blocks[4] + norm_out + conv_out`).
    ///
    /// Override with `MLX_QWEN_IMAGE_VAE_FP32=1` (full FP32), `MLX_QWEN_IMAGE_VAE_HYBRID=1` (or
    /// `MLX_QWEN_IMAGE_VAE_BF16=0` for hybrid), or `MLX_QWEN_IMAGE_VAE_BF16=1` (full BF16).
    pub fn from_safetensors<P: AsRef<Path>>(path: P, config: QwenImage21VaeConfig) -> Result<Self> {
        if cuda_ops_available() {
            // SAFETY: idempotent CUDA default-mempool configuration (safe no-op off CUDA).
            unsafe {
                sys::mlx_cuda_configure_mempool_for_inference();
            }
        }
        let tensors = load_safetensors_lazy(path.as_ref())?;
        let env_truthy = |name: &str| {
            std::env::var(name)
                .ok()
                .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
        };
        let env_falsy = |name: &str| {
            std::env::var(name)
                .ok()
                .is_some_and(|v| matches!(v.trim(), "0" | "false" | "FALSE" | "no" | "NO"))
        };
        let precision = if env_truthy("MLX_QWEN_IMAGE_VAE_FP32") {
            Vae21Precision::Uniform(DType::Float32)
        } else if env_truthy("MLX_QWEN_IMAGE_VAE_HYBRID") {
            Vae21Precision::Hybrid
        } else if env_truthy("MLX_QWEN_IMAGE_VAE_BF16") {
            Vae21Precision::Uniform(DType::BFloat16)
        } else if env_falsy("MLX_QWEN_IMAGE_VAE_BF16") {
            Vae21Precision::Hybrid
        } else if cuda_ops_available() {
            Vae21Precision::Uniform(DType::BFloat16)
        } else {
            Vae21Precision::Hybrid
        };
        Self::from_tensors_with_precision(tensors, config, precision)
    }

    /// Build `AutoencoderKLQwenImage21` from an in-memory map of SafeTensors tensors,
    /// preserving the tensors' native dtype.
    pub fn from_tensors(
        tensors: HashMap<String, MxArray>,
        config: QwenImage21VaeConfig,
    ) -> Result<Self> {
        Self::from_tensors_with_precision(tensors, config, Vae21Precision::Native)
    }

    /// Build `AutoencoderKLQwenImage21` from an in-memory map of SafeTensors tensors,
    /// optionally casting weights to `target_dtype`.
    pub fn from_tensors_with_dtype(
        tensors: HashMap<String, MxArray>,
        config: QwenImage21VaeConfig,
        target_dtype: Option<DType>,
    ) -> Result<Self> {
        let precision = match target_dtype {
            Some(dt) => Vae21Precision::Uniform(dt),
            None => Vae21Precision::Native,
        };
        Self::from_tensors_with_precision(tensors, config, precision)
    }

    /// Build `AutoencoderKLQwenImage21` from an in-memory map of SafeTensors tensors with an
    /// explicit [`Vae21Precision`] policy.
    pub fn from_tensors_with_precision(
        tensors: HashMap<String, MxArray>,
        config: QwenImage21VaeConfig,
        precision: Vae21Precision,
    ) -> Result<Self> {
        Self::validate_config(&config)?;

        let z_dim = config.z_dim as usize;
        let base_dim = config.base_dim as usize;
        let dec_base_dim = config.decoder_base_dim as usize;
        let in_channels = config.in_channels as usize;
        let out_channels = config.out_channels as usize;
        let num_res_blocks = config.num_res_blocks;
        let num_stages = config.dim_mult.len();

        let initial_dtype = match precision {
            Vae21Precision::Uniform(dt) => Some(dt),
            Vae21Precision::Native | Vae21Precision::Hybrid => None,
        };
        let mut loader = WeightLoader21::new(tensors, initial_dtype)?;
        let (encoder_dtype, decoder_in_dtype, decoder_attn_dtype, final_stage_dtype) =
            match precision {
                Vae21Precision::Native => (
                    loader.src_dtype,
                    loader.src_dtype,
                    loader.src_dtype,
                    loader.src_dtype,
                ),
                Vae21Precision::Uniform(dt) => (dt, dt, dt, dt),
                Vae21Precision::Hybrid if loader.src_dtype == DType::Float32 => (
                    DType::BFloat16,
                    DType::Float32,
                    DType::BFloat16,
                    DType::BFloat16,
                ),
                Vae21Precision::Hybrid => (
                    loader.src_dtype,
                    loader.src_dtype,
                    loader.src_dtype,
                    loader.src_dtype,
                ),
            };

        // ---------------- Encoder ----------------
        // dims = [base_dim * u for u in [1] + dim_mult] = [96, 96, 192, 384, 768, 768]
        loader.set_dtype(encoder_dtype);
        let quant_conv = loader.load_conv1x1_as_linear("quant_conv", z_dim * 2, z_dim * 2)?;

        let mut enc_dims = Vec::with_capacity(num_stages + 1);
        enc_dims.push(base_dim);
        for &m in &config.dim_mult {
            enc_dims.push(base_dim * (m as usize));
        }

        let enc_conv_in =
            loader.load_conv2d("encoder.conv_in", in_channels, enc_dims[0], (1, 1), (1, 1))?;
        let mut down_blocks = Vec::with_capacity(num_stages);
        for i in 0..num_stages {
            let stage_in = enc_dims[i];
            let stage_out = enc_dims[i + 1];
            let down_flag = i + 1 < num_stages;
            let temporal_down = if down_flag {
                config.temperal_downsample[i]
            } else {
                false
            };

            let avg_shortcut = QwenVae21AvgDown3D::new(
                stage_in,
                stage_out,
                if temporal_down { 2 } else { 1 },
                if down_flag { 2 } else { 1 },
            )?;

            let mut resnets = Vec::with_capacity(num_res_blocks);
            let mut cur_in = stage_in;
            for r in 0..num_res_blocks {
                let prefix = format!("encoder.down_blocks.{i}.resnets.{r}");
                resnets.push(loader.load_res_block(&prefix, cur_in, stage_out)?);
                cur_in = stage_out;
            }

            let downsampler = if down_flag {
                let ds_prefix = format!("encoder.down_blocks.{i}.downsampler.resample.1");
                let conv = loader.load_conv2d(&ds_prefix, stage_out, stage_out, (2, 2), (0, 0))?;
                Some(QwenVae21Resample::Downsample(conv))
            } else {
                None
            };

            down_blocks.push(QwenVae21ResidualDownBlock {
                resnets,
                downsampler,
                avg_shortcut,
            });
        }

        let enc_last_dim = *enc_dims
            .last()
            .ok_or_else(|| Error::from_reason("Encoder dims unexpectedly empty"))?;
        let enc_mid_block =
            loader.load_mid_block("encoder.mid_block", enc_last_dim, encoder_dtype)?;
        let enc_norm_out = loader.load_rms_norm("encoder.norm_out.gamma", enc_last_dim)?;
        let enc_conv_out =
            loader.load_conv2d("encoder.conv_out", enc_last_dim, z_dim * 2, (1, 1), (1, 1))?;

        let encoder = QwenVae21Encoder {
            conv_in: enc_conv_in,
            down_blocks,
            mid_block: enc_mid_block,
            norm_out: enc_norm_out,
            conv_out: enc_conv_out,
        };
        // Materialize encoder weights before decoder so raw FP32 safetensors buffers recycle.
        loader.flush_eval()?;

        // ---------------- Decoder ----------------
        // dims = [decoder_base_dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        //      = [1152, 1152, 1152, 576, 288, 144]
        loader.set_dtype(decoder_in_dtype);
        let post_quant_conv = loader.load_conv1x1_as_linear("post_quant_conv", z_dim, z_dim)?;

        let mut dec_dims = Vec::with_capacity(num_stages + 1);
        let top_mult = *config
            .dim_mult
            .last()
            .ok_or_else(|| Error::from_reason("dim_mult unexpectedly empty"))?
            as usize;
        dec_dims.push(dec_base_dim * top_mult);
        for &m in config.dim_mult.iter().rev() {
            dec_dims.push(dec_base_dim * (m as usize));
        }

        let dec_conv_in =
            loader.load_conv2d("decoder.conv_in", z_dim, dec_dims[0], (1, 1), (1, 1))?;
        let dec_mid_block =
            loader.load_mid_block("decoder.mid_block", dec_dims[0], decoder_attn_dtype)?;
        loader.flush_eval()?;

        // temperal_upsample = temperal_downsample[::-1] = [true, true, true, false]
        let temperal_upsample: Vec<bool> =
            config.temperal_downsample.iter().copied().rev().collect();

        let mut up_blocks = Vec::with_capacity(num_stages);
        for i in 0..num_stages {
            let is_last_stage = i + 1 == num_stages;
            let stage_dtype = if is_last_stage {
                final_stage_dtype
            } else {
                decoder_in_dtype
            };
            loader.set_dtype(stage_dtype);

            let stage_in = dec_dims[i];
            let stage_out = dec_dims[i + 1];
            let up_flag = !is_last_stage;
            let temporal_up = if up_flag { temperal_upsample[i] } else { false };

            let avg_shortcut = if up_flag {
                Some(QwenVae21DupUp3D::new(
                    stage_in,
                    stage_out,
                    if temporal_up { 2 } else { 1 },
                    2,
                )?)
            } else {
                None
            };

            let mut resnets = Vec::with_capacity(num_res_blocks + 1);
            let mut cur_in = stage_in;
            for r in 0..=num_res_blocks {
                let prefix = format!("decoder.up_blocks.{i}.resnets.{r}");
                resnets.push(loader.load_res_block(&prefix, cur_in, stage_out)?);
                cur_in = stage_out;
            }

            // For the penultimate stage (`up_blocks[last-1]`, e.g. `512->1024` @ 288ch) whose output
            // feeds straight into `final_stage_dtype`, transition before the 2× spatial upsample so
            // it hits `qwen_image_upsample2x_conv2d_3x3_nax_bf16` (or 4-phase direct BF16/FP32 conv
            // without Winograd) and halves full-resolution activation RAM.
            let is_penultimate = i + 2 == num_stages;
            let upsampler_dtype = if is_penultimate {
                final_stage_dtype
            } else {
                stage_dtype
            };
            let post_dtype = if up_flag && upsampler_dtype != stage_dtype {
                Some(upsampler_dtype)
            } else {
                None
            };

            let upsampler = if up_flag {
                loader.set_dtype(upsampler_dtype);
                let up_prefix = format!("decoder.up_blocks.{i}.upsampler.resample.1");
                let resample = loader.load_upsampler(&up_prefix, stage_out, is_penultimate)?;
                loader.set_dtype(stage_dtype);
                Some(resample)
            } else {
                None
            };

            up_blocks.push(QwenVae21ResidualUpBlock {
                resnets,
                upsampler,
                avg_shortcut,
                post_dtype,
            });
            loader.flush_eval()?;
        }

        loader.set_dtype(final_stage_dtype);
        let dec_last_dim = *dec_dims
            .last()
            .ok_or_else(|| Error::from_reason("Decoder dims unexpectedly empty"))?;
        let dec_norm_out = loader.load_rms_norm("decoder.norm_out.gamma", dec_last_dim)?;
        let dec_conv_out = loader.load_conv2d(
            "decoder.conv_out",
            dec_last_dim,
            out_channels,
            (1, 1),
            (1, 1),
        )?;

        let decoder = QwenVae21Decoder {
            conv_in: dec_conv_in,
            mid_block: dec_mid_block,
            up_blocks,
            norm_out: dec_norm_out,
            conv_out: dec_conv_out,
            final_stage_dtype,
        };

        loader.finish_eval()?;

        let latents_mean = MxArray::from_float32(&config.latents_mean, &[1, 1, 1, z_dim as i64])?;
        let latents_std = MxArray::from_float32(&config.latents_std, &[1, 1, 1, z_dim as i64])?;

        Ok(Self {
            config,
            encoder_dtype,
            decoder_in_dtype,
            encoder,
            decoder,
            quant_conv,
            post_quant_conv,
            latents_mean,
            latents_std,
        })
    }

    fn validate_config(config: &QwenImage21VaeConfig) -> Result<()> {
        if config.z_dim <= 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21VaeConfig: z_dim must be > 0, got {}",
                    config.z_dim
                ),
            ));
        }
        if config.base_dim <= 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21VaeConfig: base_dim must be > 0, got {}",
                    config.base_dim
                ),
            ));
        }
        if config.decoder_base_dim <= 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21VaeConfig: decoder_base_dim must be > 0, got {}",
                    config.decoder_base_dim
                ),
            ));
        }
        if config.in_channels <= 0 || config.out_channels <= 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21VaeConfig: in_channels ({}) and out_channels ({}) must be > 0",
                    config.in_channels, config.out_channels
                ),
            ));
        }
        if config.dim_mult.is_empty() || config.dim_mult.iter().any(|&m| m <= 0) {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21VaeConfig: dim_mult must be non-empty positive integers, got {:?}",
                    config.dim_mult
                ),
            ));
        }
        if config.num_res_blocks == 0 {
            return Err(Error::new(
                Status::InvalidArg,
                "QwenImage21VaeConfig: num_res_blocks must be > 0",
            ));
        }
        if !config.is_residual {
            return Err(Error::new(
                Status::InvalidArg,
                "QwenImage21VaeConfig: Qwen-Image 2.1 VAE requires is_residual = true",
            ));
        }
        if let Some(p) = config.patch_size
            && p != 1
        {
            return Err(Error::new(
                Status::InvalidArg,
                format!("QwenImage21VaeConfig: unsupported patch_size={p}; expected None or 1"),
            ));
        }
        let expected_down_stages = config.dim_mult.len().saturating_sub(1);
        if config.temperal_downsample.len() != expected_down_stages {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21VaeConfig: temperal_downsample length ({}) must match dim_mult.len() - 1 ({})",
                    config.temperal_downsample.len(),
                    expected_down_stages
                ),
            ));
        }
        let expected_spatial =
            1usize
                .checked_shl(expected_down_stages as u32)
                .ok_or_else(|| {
                    Error::new(
                        Status::InvalidArg,
                        "QwenImage21VaeConfig: dim_mult has too many stages",
                    )
                })?;
        if config.scale_factor_spatial != expected_spatial {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21VaeConfig: scale_factor_spatial ({}) must equal 2^(dim_mult.len()-1) ({})",
                    config.scale_factor_spatial, expected_spatial
                ),
            ));
        }
        let z_dim = config.z_dim as usize;
        if config.latents_mean.len() != z_dim {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21VaeConfig: latents_mean length ({}) must match z_dim ({})",
                    config.latents_mean.len(),
                    z_dim
                ),
            ));
        }
        if config.latents_std.len() != z_dim {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21VaeConfig: latents_std length ({}) must match z_dim ({})",
                    config.latents_std.len(),
                    z_dim
                ),
            ));
        }
        if config.latents_mean.iter().any(|&m| !m.is_finite()) {
            return Err(Error::new(
                Status::InvalidArg,
                "QwenImage21VaeConfig: latents_mean entries must be finite",
            ));
        }
        if config
            .latents_std
            .iter()
            .any(|&s| !s.is_finite() || s == 0.0)
        {
            return Err(Error::new(
                Status::InvalidArg,
                "QwenImage21VaeConfig: latents_std entries must be finite and non-zero",
            ));
        }
        Ok(())
    }

    /// Return the VAE configuration.
    pub fn config(&self) -> &QwenImage21VaeConfig {
        &self.config
    }

    /// Return the primary decoder compute dtype (typically `DType::Float32` in hybrid/FP32 mode
    /// or `DType::BFloat16` for native BF16 checkpoints).
    pub fn dtype(&self) -> DType {
        self.decoder_in_dtype
    }

    /// Return the encoder compute dtype.
    pub fn encoder_dtype(&self) -> DType {
        self.encoder_dtype
    }

    /// Return the final full-resolution decoder stage compute dtype.
    pub fn final_stage_dtype(&self) -> DType {
        self.decoder.final_stage_dtype
    }

    /// Encode an NHWC RGBA image `[B, H, W, 4]` in `[-1.0, 1.0]` to **unnormalized** deterministic
    /// mode latents `[B, H/16, W/16, z_dim]` (`mean = quant_conv(encoder(x))[..., :z_dim]`).
    pub fn encode_unnormalized(&self, rgba_nhwc: &MxArray) -> Result<MxArray> {
        let shape = rgba_nhwc.shape()?;
        let expected_c = self.config.in_channels as i64;
        if shape.len() != 4 || shape[3] != expected_c {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "AutoencoderKLQwenImage21::encode: expected 4D NHWC [B, H, W, {}], got {:?}",
                    expected_c,
                    shape.as_ref()
                ),
            ));
        }
        let factor = self.config.scale_factor_spatial as i64;
        let (h, w) = (shape[1], shape[2]);
        if h <= 0 || w <= 0 || h % factor != 0 || w % factor != 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "AutoencoderKLQwenImage21::encode: height ({h}) and width ({w}) must be positive multiples of {factor}"
                ),
            ));
        }

        let x = if rgba_nhwc.dtype()? != self.encoder_dtype {
            rgba_nhwc.astype(self.encoder_dtype)?
        } else {
            rgba_nhwc.clone()
        };

        let h = self.encoder.forward(&x)?;
        let moments = self.quant_conv.forward(&h)?;
        // First `z_dim` channels are the posterior mean (`DiagonalGaussianDistribution::mode()`).
        moments.slice_axis(3, 0, self.config.z_dim as i64)
    }

    /// Encode an NHWC RGBA image `[B, H, W, 4]` in `[-1.0, 1.0]` to **normalized** latents
    /// `[B, H/16, W/16, 64]` in `Float32`: `(mean - latents_mean) / latents_std`.
    pub fn encode(&self, rgba_nhwc: &MxArray) -> Result<MxArray> {
        let mean = self.encode_unnormalized(rgba_nhwc)?;
        let mean_f32 = if mean.dtype()? != DType::Float32 {
            mean.astype(DType::Float32)?
        } else {
            mean
        };
        mean_f32.sub(&self.latents_mean)?.div(&self.latents_std)
    }

    /// Decode **unnormalized** NHWC latents `[B, H_lat, W_lat, 64]` to an RGBA image
    /// `[B, H_lat*16, W_lat*16, 4]` clipped to `[-1.0, 1.0]`.
    pub fn decode_unnormalized(&self, latents_nhwc: &MxArray) -> Result<MxArray> {
        if cuda_ops_available() {
            // SAFETY: idempotent CUDA default-mempool configuration (safe no-op off CUDA).
            unsafe {
                sys::mlx_cuda_configure_mempool_for_inference();
            }
        }
        let shape = latents_nhwc.shape()?;
        let z_dim = self.config.z_dim as i64;
        if shape.len() != 4 || shape[3] != z_dim {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "AutoencoderKLQwenImage21::decode: expected 4D NHWC [B, H_lat, W_lat, {}], got {:?}",
                    z_dim,
                    shape.as_ref()
                ),
            ));
        }
        let (h_lat, w_lat) = (shape[1], shape[2]);
        if h_lat <= 0 || w_lat <= 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "AutoencoderKLQwenImage21::decode: spatial dims must be > 0, got {}x{}",
                    h_lat, w_lat
                ),
            ));
        }

        let z = if latents_nhwc.dtype()? != self.decoder_in_dtype {
            latents_nhwc.astype(self.decoder_in_dtype)?
        } else {
            latents_nhwc.clone()
        };

        let mem_limit = crate::array::memory::memory_limit_bytes();
        let active_bytes = crate::array::memory::active_memory_bytes();
        if should_use_tiled_decode(h_lat, w_lat, self.decoder_in_dtype, mem_limit, active_bytes) {
            let scale = self.config.scale_factor_spatial as i64;
            info!(
                out_height = h_lat * scale,
                out_width = w_lat * scale,
                tile_latent_min = TILE_LATENT_MIN,
                tile_latent_stride = TILE_LATENT_STRIDE,
                active_mib = active_bytes / (1 << 20),
                mem_limit_mib = mem_limit / (1 << 20),
                "AutoencoderKLQwenImage21: enabling spatial tiled decode to bound peak VAE memory"
            );
            return self.tiled_decode_unnormalized(&z, TILE_LATENT_MIN, TILE_LATENT_STRIDE);
        }

        let z = self.post_quant_conv.forward(&z)?;
        self.decoder.forward(&z, true)
    }

    /// Decode **unnormalized** NHWC latents `[B, H_lat, W_lat, z_dim]` using overlapping spatial
    /// tiles (`tile_latent_min` with stride `tile_latent_stride`, linearly feathered across the
    /// `(tile_latent_min - tile_latent_stride) * scale_factor_spatial` pixel overlap) and clamp
    /// the stitched RGBA output to `[-1.0, 1.0]`.
    ///
    /// Matches `diffusers` `AutoencoderKLQwenImage21.tiled_decode` (`blend_v` + `blend_h` + final
    /// `[-1, 1]` clamp) while streaming row-by-row and clearing MLX's buffer cache after each tile
    /// row so peak GPU memory stays bounded to a single tile even at `4096×4096`.
    pub(crate) fn tiled_decode_unnormalized(
        &self,
        latents_nhwc: &MxArray,
        tile_latent_min: i64,
        tile_latent_stride: i64,
    ) -> Result<MxArray> {
        let shape = latents_nhwc.shape()?;
        let z_dim = self.config.z_dim as i64;
        if shape.len() != 4 || shape[3] != z_dim {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "AutoencoderKLQwenImage21::tiled_decode_unnormalized: expected 4D NHWC [B, H_lat, W_lat, {}], got {:?}",
                    z_dim,
                    shape.as_ref()
                ),
            ));
        }
        let (h_lat, w_lat) = (shape[1], shape[2]);
        if h_lat <= 0 || w_lat <= 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "AutoencoderKLQwenImage21::tiled_decode_unnormalized: spatial dims must be > 0, got {}x{}",
                    h_lat, w_lat
                ),
            ));
        }
        if tile_latent_min <= 0 || tile_latent_stride <= 0 || tile_latent_stride > tile_latent_min {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "AutoencoderKLQwenImage21::tiled_decode_unnormalized: invalid tile params min={tile_latent_min}, stride={tile_latent_stride}"
                ),
            ));
        }

        let z = if latents_nhwc.dtype()? != self.decoder_in_dtype {
            latents_nhwc.astype(self.decoder_in_dtype)?
        } else {
            latents_nhwc.clone()
        };
        // `post_quant_conv` is a pointwise 1×1 projection: run it once on the full latent before
        // tiling instead of recomputing it per tile with overlap duplication.
        let z = self.post_quant_conv.forward(&z)?;
        MxArray::eval_arrays_with_context(&[&z], "qwen_image_21_vae_tiled_post_quant")?;

        let scale = self.config.scale_factor_spatial as i64;
        let sample_h = h_lat * scale;
        let sample_w = w_lat * scale;
        let tile_sample_stride = tile_latent_stride * scale;
        let blend_px = (tile_latent_min - tile_latent_stride) * scale;
        let num_rows = ((h_lat + tile_latent_stride - 1) / tile_latent_stride) as usize;
        let num_cols = ((w_lat + tile_latent_stride - 1) / tile_latent_stride) as usize;

        // Precompute and cache vertical/horizontal feather ramps once outside the tile loop.
        let v_ramps = if blend_px > 0 && num_rows > 1 {
            Some(build_blend_ramps(blend_px, &[1, blend_px, 1, 1])?)
        } else {
            None
        };
        let h_ramps = if blend_px > 0 && num_cols > 1 {
            Some(build_blend_ramps(blend_px, &[1, 1, blend_px, 1])?)
        } else {
            None
        };
        let v_ramps_ref = v_ramps.as_ref().map(|(wa, wb)| (wa, wb));
        let h_ramps_ref = h_ramps.as_ref().map(|(wa, wb)| (wa, wb));
        let clamp_in_conv_out = blend_px == 0;

        let mut prev_row: Option<Vec<MxArray>> = None;
        let mut result_rows: Vec<MxArray> = Vec::with_capacity(num_rows);

        let mut i = 0i64;
        while i < h_lat {
            let i_end = (i + tile_latent_min).min(h_lat);
            let z_row = z.slice_axis(1, i, i_end)?;
            let mut cur_row: Vec<MxArray> = Vec::with_capacity(num_cols);
            let mut result_row: Vec<MxArray> = Vec::with_capacity(num_cols);

            let mut j = 0i64;
            let mut col_idx = 0usize;
            while j < w_lat {
                let j_end = (j + tile_latent_min).min(w_lat);
                let tile_z = z_row.slice_axis(2, j, j_end)?;
                let mut tile = self.decoder.forward(&tile_z, clamp_in_conv_out)?;

                if blend_px > 0 {
                    if let Some(ref prev) = prev_row {
                        tile = blend_v_with_ramps(&prev[col_idx], &tile, blend_px, v_ramps_ref)?;
                    }
                    if col_idx > 0 {
                        tile = blend_h_with_ramps(
                            &cur_row[col_idx - 1],
                            &tile,
                            blend_px,
                            h_ramps_ref,
                        )?;
                    }
                }

                // Evaluate each tile synchronously so only one tile's upsampling activations are
                // live on the GPU at once.
                MxArray::eval_arrays_with_context(&[&tile], "qwen_image_21_vae_tile")?;

                let t_shape = tile.shape()?;
                let keep_h = t_shape[1].min(tile_sample_stride);
                let keep_w = t_shape[2].min(tile_sample_stride);
                let kept = tile.slice_axis(1, 0, keep_h)?.slice_axis(2, 0, keep_w)?;
                result_row.push(kept);
                if blend_px > 0 {
                    cur_row.push(tile);
                }

                j += tile_latent_stride;
                col_idx += 1;
            }

            let mut row_img = if result_row.len() == 1 {
                result_row.pop().ok_or_else(|| {
                    Error::from_reason("QwenImage21Vae: missing single decoded tile in row")
                })?
            } else {
                let refs: Vec<&MxArray> = result_row.iter().collect();
                MxArray::concatenate_many(refs, Some(2))?
            };
            // Clamp each finalized tile row before freeing row scratch so the stitched full-image
            // output is already strictly in `[-1.0, 1.0]` without an extra full-image `clip` pass
            // and full-image buffer allocation at the end.
            if !clamp_in_conv_out {
                row_img = row_img.clip(Some(-1.0), Some(1.0))?;
            }
            MxArray::eval_arrays_with_context(&[&row_img], "qwen_image_21_vae_tile_row")?;
            result_rows.push(row_img);
            if blend_px > 0 {
                prev_row = Some(cur_row);
            }
            if !cuda_ops_available() {
                clear_cache();
            } else {
                let limit = crate::array::memory::memory_limit_bytes();
                let active = crate::array::memory::active_memory_bytes();
                if limit > 0 && active > (limit / 4).saturating_mul(3) {
                    clear_cache();
                }
            }

            i += tile_latent_stride;
        }
        drop(prev_row);

        let mut dec = if result_rows.len() == 1 {
            result_rows.pop().ok_or_else(|| {
                Error::from_reason("QwenImage21Vae: missing single decoded tile row")
            })?
        } else {
            let refs: Vec<&MxArray> = result_rows.iter().collect();
            MxArray::concatenate_many(refs, Some(1))?
        };
        let dec_shape = dec.shape()?;
        if dec_shape[1] != sample_h {
            dec = dec.slice_axis(1, 0, sample_h)?;
        }
        if dec_shape[2] != sample_w {
            dec = dec.slice_axis(2, 0, sample_w)?;
        }
        Ok(dec)
    }

    /// Decode **normalized** NHWC latents `[B, H_lat, W_lat, 64]` to an RGBA image
    /// `[B, H_lat*16, W_lat*16, 4]` clipped to `[-1.0, 1.0]`.
    ///
    /// Denormalizes via `latents * latents_std + latents_mean` in `Float32`, then runs
    /// `post_quant_conv` and the decoder in the VAE's weight dtype.
    pub fn decode(&self, latents_nhwc: &MxArray) -> Result<MxArray> {
        if cuda_ops_available() {
            // SAFETY: idempotent CUDA default-mempool configuration (safe no-op off CUDA).
            unsafe {
                sys::mlx_cuda_configure_mempool_for_inference();
            }
        }
        let latents_f32 = if latents_nhwc.dtype()? != DType::Float32 {
            latents_nhwc.astype(DType::Float32)?
        } else {
            latents_nhwc.clone()
        };
        let denorm = latents_f32
            .mul(&self.latents_std)?
            .add(&self.latents_mean)?;
        self.decode_unnormalized(&denorm)
    }
}

/// Build linear feather ramp pair `(wa, wb)` for `extent` rows/cols:
/// `wa[k] = 1 - k / extent`, `wb[k] = k / extent`.
fn build_blend_ramps(extent: i64, shape: &[i64]) -> Result<(MxArray, MxArray)> {
    let denom = extent as f32;
    let weights_b: Vec<f32> = (0..extent).map(|k| (k as f32) / denom).collect();
    let weights_a: Vec<f32> = (0..extent).map(|k| 1.0 - (k as f32) / denom).collect();
    let wa = MxArray::from_float32(&weights_a, shape)?;
    let wb = MxArray::from_float32(&weights_b, shape)?;
    Ok((wa, wb))
}

/// Vectorized NHWC vertical feather blend (`diffusers` `AutoencoderKLQwenImage21.blend_v`),
/// reusing precomputed `(wa, wb)` ramps when `extent == blend_extent`.
///
/// Linearly blends the bottom `extent` rows of `above` (`[B, H_a, W, C]`) into the top `extent`
/// rows of `below` (`[B, H_b, W, C]`), where `extent = min(H_a, H_b, blend_extent)`.
/// At row `y in 0..extent`: `out[y] = above[-extent + y] * (1 - y / extent) + below[y] * (y / extent)`.
fn blend_v_with_ramps(
    above: &MxArray,
    below: &MxArray,
    blend_extent: i64,
    cached_ramps: Option<(&MxArray, &MxArray)>,
) -> Result<MxArray> {
    let a_shape = above.shape()?;
    let b_shape = below.shape()?;
    let h_a = a_shape[1];
    let h_b = b_shape[1];
    let extent = h_a.min(h_b).min(blend_extent);
    if extent <= 0 {
        return Ok(below.clone());
    }

    let orig_dtype = below.dtype()?;
    let a_tail = above.slice_axis(1, h_a - extent, h_a)?;
    let b_head = below.slice_axis(1, 0, extent)?;

    let a_f32 = if a_tail.dtype()? != DType::Float32 {
        a_tail.astype(DType::Float32)?
    } else {
        a_tail
    };
    let b_f32 = if b_head.dtype()? != DType::Float32 {
        b_head.astype(DType::Float32)?
    } else {
        b_head
    };

    let owned_ramps;
    let (wa, wb) = match cached_ramps {
        Some(ramps) if extent == blend_extent => ramps,
        _ => {
            owned_ramps = build_blend_ramps(extent, &[1, extent, 1, 1])?;
            (&owned_ramps.0, &owned_ramps.1)
        }
    };

    let blended_f32 = a_f32.mul(wa)?.add(&b_f32.mul(wb)?)?;
    let blended = if orig_dtype != DType::Float32 {
        blended_f32.astype(orig_dtype)?
    } else {
        blended_f32
    };

    if extent < h_b {
        let rest = below.slice_axis(1, extent, h_b)?;
        MxArray::concatenate_many(vec![&blended, &rest], Some(1))
    } else {
        Ok(blended)
    }
}

#[cfg(test)]
fn blend_v(above: &MxArray, below: &MxArray, blend_extent: i64) -> Result<MxArray> {
    blend_v_with_ramps(above, below, blend_extent, None)
}

/// Vectorized NHWC horizontal feather blend (`diffusers` `AutoencoderKLQwenImage21.blend_h`),
/// reusing precomputed `(wa, wb)` ramps when `extent == blend_extent`.
///
/// Linearly blends the right `extent` columns of `left` (`[B, H, W_a, C]`) into the left `extent`
/// columns of `right` (`[B, H, W_b, C]`), where `extent = min(W_a, W_b, blend_extent)`.
/// At col `x in 0..extent`: `out[x] = left[-extent + x] * (1 - x / extent) + right[x] * (x / extent)`.
fn blend_h_with_ramps(
    left: &MxArray,
    right: &MxArray,
    blend_extent: i64,
    cached_ramps: Option<(&MxArray, &MxArray)>,
) -> Result<MxArray> {
    let a_shape = left.shape()?;
    let b_shape = right.shape()?;
    let w_a = a_shape[2];
    let w_b = b_shape[2];
    let extent = w_a.min(w_b).min(blend_extent);
    if extent <= 0 {
        return Ok(right.clone());
    }

    let orig_dtype = right.dtype()?;
    let a_tail = left.slice_axis(2, w_a - extent, w_a)?;
    let b_head = right.slice_axis(2, 0, extent)?;

    let a_f32 = if a_tail.dtype()? != DType::Float32 {
        a_tail.astype(DType::Float32)?
    } else {
        a_tail
    };
    let b_f32 = if b_head.dtype()? != DType::Float32 {
        b_head.astype(DType::Float32)?
    } else {
        b_head
    };

    let owned_ramps;
    let (wa, wb) = match cached_ramps {
        Some(ramps) if extent == blend_extent => ramps,
        _ => {
            owned_ramps = build_blend_ramps(extent, &[1, 1, extent, 1])?;
            (&owned_ramps.0, &owned_ramps.1)
        }
    };

    let blended_f32 = a_f32.mul(wa)?.add(&b_f32.mul(wb)?)?;
    let blended = if orig_dtype != DType::Float32 {
        blended_f32.astype(orig_dtype)?
    } else {
        blended_f32
    };

    if extent < w_b {
        let rest = right.slice_axis(2, extent, w_b)?;
        MxArray::concatenate_many(vec![&blended, &rest], Some(2))
    } else {
        Ok(blended)
    }
}

#[cfg(test)]
fn blend_h(left: &MxArray, right: &MxArray, blend_extent: i64) -> Result<MxArray> {
    blend_h_with_ramps(left, right, blend_extent, None)
}

/// Decide whether `AutoencoderKLQwenImage21::decode_unnormalized` should use automatic spatial
/// tiled decoding (`TILE_LATENT_MIN = 64`, `TILE_LATENT_STRIDE = 48`) to keep peak decoder
/// working memory bounded.
///
/// - `<= 1024×1024` (`h_lat <= 64 && w_lat <= 64`): always returns `false`.
/// - `> 2048×2048` output pixels (e.g. `4096×4096`): always returns `true`.
/// - Intermediate resolutions (`> 1024×1024` up to `2048×2048`): returns `true` when estimated
///   untiled peak working memory (`~5 * out_pixels * 288 * elem_bytes`) exceeds 75% of remaining
///   GPU memory (`mem_limit_bytes - active_bytes`). When `mem_limit_bytes == 0`, returns `false`.
pub(crate) fn should_use_tiled_decode(
    h_lat: i64,
    w_lat: i64,
    decoder_in_dtype: DType,
    mem_limit_bytes: u64,
    active_bytes: u64,
) -> bool {
    if h_lat <= TILE_LATENT_MIN && w_lat <= TILE_LATENT_MIN {
        return false;
    }
    let elem_bytes: u64 = match decoder_in_dtype {
        DType::Float32 => 4,
        _ => 2,
    };
    let out_h = u64::try_from(h_lat).unwrap_or(0).saturating_mul(16);
    let out_w = u64::try_from(w_lat).unwrap_or(0).saturating_mul(16);
    let out_pixels = out_h.saturating_mul(out_w);
    const MAX_UNTILED_PIXELS: u64 = 2048 * 2048;
    if out_pixels > MAX_UNTILED_PIXELS {
        return true;
    }
    if mem_limit_bytes == 0 {
        return false;
    }
    let est_untiled_bytes = out_pixels
        .saturating_mul(288)
        .saturating_mul(elem_bytes)
        .saturating_mul(5);
    let avail = mem_limit_bytes.saturating_sub(active_bytes);
    let budget = (avail / 4)
        .saturating_mul(3)
        .saturating_add(((avail % 4) * 3) / 4);
    est_untiled_bytes > budget
}

/// Pack Qwen-Image 2.1 NHWC latents `[B, H_lat, W_lat, C]` into DiT sequence tokens
/// `[B, H_lat * W_lat, C]`.
///
/// Qwen-Image 2.1 consumes latents unpatched (`patch_size = 1`), so packing is a plain
/// row-major spatial flatten matching `diffusers` `QwenImage21Pipeline._pack_latents`.
pub fn pack_latents_21_nhwc(latents_nhwc: &MxArray) -> Result<MxArray> {
    let shape = latents_nhwc.shape()?;
    if shape.len() != 4 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "pack_latents_21_nhwc: expected 4D [B, H_lat, W_lat, C], got {:?}",
                shape.as_ref()
            ),
        ));
    }
    let (b, h_lat, w_lat, c) = (shape[0], shape[1], shape[2], shape[3]);
    if h_lat <= 0 || w_lat <= 0 || c <= 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "pack_latents_21_nhwc: H_lat ({h_lat}), W_lat ({w_lat}), and C ({c}) must be > 0"
            ),
        ));
    }
    latents_nhwc.reshape(&[b, h_lat * w_lat, c])
}

/// Unpack Qwen-Image 2.1 DiT sequence tokens `[B, H_lat * W_lat, C]` back to NHWC VAE latents
/// `[B, H_lat, W_lat, C]`, where `H_lat = height_px / 16` and `W_lat = width_px / 16`.
///
/// Exact inverse of [`pack_latents_21_nhwc`].
pub fn unpack_latents_21_nhwc(packed: &MxArray, h_lat: usize, w_lat: usize) -> Result<MxArray> {
    let shape = packed.shape()?;
    if shape.len() != 3 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "unpack_latents_21_nhwc: expected 3D [B, seq_len, C], got {:?}",
                shape.as_ref()
            ),
        ));
    }
    if h_lat == 0 || w_lat == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("unpack_latents_21_nhwc: h_lat ({h_lat}) and w_lat ({w_lat}) must be > 0"),
        ));
    }
    let (b, seq_len, c) = (shape[0], shape[1], shape[2]);
    if c <= 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("unpack_latents_21_nhwc: channel dim ({c}) must be > 0"),
        ));
    }
    let expected_seq = (h_lat as i64)
        .checked_mul(w_lat as i64)
        .ok_or_else(|| Error::new(Status::InvalidArg, "unpack_latents_21_nhwc: grid overflow"))?;
    if seq_len != expected_seq {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "unpack_latents_21_nhwc: seq_len ({seq_len}) does not match h_lat * w_lat = {h_lat} * {w_lat} = {expected_seq}"
            ),
        ));
    }
    packed.reshape(&[b, h_lat as i64, w_lat as i64, c])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Literal CPU port of `diffusers` `QwenImage21AvgDown3D.forward` on `T = 1`
    /// (`autoencoder_kl_qwenimage21.py:57-89`), converting NHWC `[B, H, W, C_in]` -> `[B, H/fs, W/fs, C_out]`.
    fn reference_avg_down_3d_t1(
        nhwc: &[f32],
        b: usize,
        h: usize,
        w: usize,
        in_c: usize,
        out_c: usize,
        ft: usize,
        fs: usize,
    ) -> Vec<f32> {
        let factor = ft * fs * fs;
        let group_size = (in_c * factor) / out_c;
        let out_h = h / fs;
        let out_w = w / fs;
        let pad_t = (ft - (1 % ft)) % ft; // ft - 1 for T = 1
        let t_padded = 1 + pad_t;
        assert_eq!(t_padded, ft);

        let mut out = vec![0.0f32; b * out_h * out_w * out_c];
        for bi in 0..b {
            for oh in 0..out_h {
                for ow in 0..out_w {
                    // Build flat vector of length `in_c * factor` matching
                    // PyTorch `permute(0, 1, 3, 5, 7, 2, 4, 6)` -> `(in_c, ft, fs_h, fs_w)`.
                    let mut flat = Vec::with_capacity(in_c * factor);
                    for ci in 0..in_c {
                        for tk in 0..ft {
                            for sy in 0..fs {
                                for sx in 0..fs {
                                    let val = if tk < pad_t {
                                        0.0f32
                                    } else {
                                        let iy = oh * fs + sy;
                                        let ix = ow * fs + sx;
                                        nhwc[((bi * h + iy) * w + ix) * in_c + ci]
                                    };
                                    flat.push(val);
                                }
                            }
                        }
                    }
                    // Reshape `(out_c, group_size)` and take mean along `group_size`.
                    for co in 0..out_c {
                        let start = co * group_size;
                        let sum: f32 = flat[start..start + group_size].iter().sum();
                        out[((bi * out_h + oh) * out_w + ow) * out_c + co] =
                            sum / (group_size as f32);
                    }
                }
            }
        }
        out
    }

    /// Literal CPU port of `diffusers` `QwenImage21DupUp3D.forward(..., first_chunk=True)` on `T = 1`
    /// (`autoencoder_kl_qwenimage21.py:112-134`), converting NHWC `[B, H, W, C_in]` -> `[B, H*fs, W*fs, C_out]`.
    fn reference_dup_up_3d_t1_first_chunk(
        nhwc: &[f32],
        b: usize,
        h: usize,
        w: usize,
        in_c: usize,
        out_c: usize,
        ft: usize,
        fs: usize,
    ) -> Vec<f32> {
        let factor = ft * fs * fs;
        let repeats = (out_c * factor) / in_c;
        let out_h = h * fs;
        let out_w = w * fs;
        let tk = ft - 1; // `first_chunk = True` slices `t[:, :, ft - 1 :, :, :]`

        let mut out = vec![0.0f32; b * out_h * out_w * out_c];
        for bi in 0..b {
            for iy in 0..h {
                for ix in 0..w {
                    for co in 0..out_c {
                        for fh in 0..fs {
                            for fw in 0..fs {
                                let flat_idx = ((co * ft + tk) * fs + fh) * fs + fw;
                                let ci = flat_idx / repeats;
                                let val = nhwc[((bi * h + iy) * w + ix) * in_c + ci];
                                let oy = iy * fs + fh;
                                let ox = ix * fs + fw;
                                out[((bi * out_h + oy) * out_w + ox) * out_c + co] = val;
                            }
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn test_avg_down_3d_all_encoder_stages_exact() {
        // Test all 5 Qwen-Image 2.1 encoder stage configurations (scaled down by 12x for fast test):
        // - stage 0: in=8,  out=8,  ft=1, fs=2 (represents 96 -> 96)
        // - stage 1: in=8,  out=16, ft=2, fs=2 (represents 96 -> 192)
        // - stage 2: in=16, out=32, ft=2, fs=2 (represents 192 -> 384)
        // - stage 3: in=32, out=64, ft=2, fs=2 (represents 384 -> 768)
        // - stage 4: in=64, out=64, ft=1, fs=1 (represents 768 -> 768)
        // Plus a general-fallback case (in=16, out=16, ft=2, fs=2).
        let cases = [
            (2usize, 4usize, 6usize, 8usize, 8usize, 1usize, 2usize),
            (2, 4, 6, 8, 16, 2, 2),
            (1, 4, 4, 16, 32, 2, 2),
            (1, 2, 4, 32, 64, 2, 2),
            (1, 3, 5, 64, 64, 1, 1),
            (1, 4, 4, 16, 16, 2, 2),
        ];

        for &(b, h, w, in_c, out_c, ft, fs) in &cases {
            let n = b * h * w * in_c;
            let data: Vec<f32> = (0..n)
                .map(|i| ((i as f32) * 0.173 + 0.5).sin() * 3.0)
                .collect();
            let x =
                MxArray::from_float32(&data, &[b as i64, h as i64, w as i64, in_c as i64]).unwrap();

            let op = QwenVae21AvgDown3D::new(in_c, out_c, ft, fs).unwrap();
            let got = op.forward(&x).unwrap();
            assert_eq!(
                got.shape().unwrap().as_ref(),
                &[b as i64, (h / fs) as i64, (w / fs) as i64, out_c as i64]
            );
            let got_v = got.to_float32_vec().unwrap();
            let ref_v = reference_avg_down_3d_t1(&data, b, h, w, in_c, out_c, ft, fs);

            assert_eq!(got_v.len(), ref_v.len());
            for (idx, (&g, &r)) in got_v.iter().zip(ref_v.iter()).enumerate() {
                assert!(
                    (g - r).abs() < 1e-5,
                    "AvgDown3D({in_c}->{out_c}, ft={ft}, fs={fs}) mismatch at {idx}: got {g}, expected {r}"
                );
            }

            // Explicitly verify even-zero / odd-mean property for ft=2, fs=2, out=2*in.
            if ft == 2 && fs == 2 && out_c == 2 * in_c {
                for px in 0..(b * (h / 2) * (w / 2)) {
                    for ci in 0..in_c {
                        assert_eq!(
                            got_v[px * out_c + 2 * ci],
                            0.0,
                            "even channel {} must be strictly zero",
                            2 * ci
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_dup_up_3d_all_decoder_stages_exact() {
        // Test all 4 Qwen-Image 2.1 decoder upsampling stage configurations (scaled down):
        // - stage 0: in=16, out=16, ft=2, fs=2 (represents 1152 -> 1152)
        // - stage 1: in=16, out=16, ft=2, fs=2 (represents 1152 -> 1152)
        // - stage 2: in=16, out=8,  ft=2, fs=2 (represents 1152 -> 576)
        // - stage 3: in=8,  out=4,  ft=1, fs=2 (represents 576 -> 288)
        // Plus a general-fallback case (in=8, out=8, ft=1, fs=2).
        let cases = [
            (2usize, 3usize, 4usize, 16usize, 16usize, 2usize, 2usize),
            (1, 2, 5, 16, 16, 2, 2),
            (2, 3, 4, 16, 8, 2, 2),
            (2, 3, 5, 8, 4, 1, 2),
            (1, 2, 3, 8, 8, 1, 2),
        ];

        for &(b, h, w, in_c, out_c, ft, fs) in &cases {
            let n = b * h * w * in_c;
            // Unique value per element so any channel/row/col permutation bug is caught immediately.
            let data: Vec<f32> = (0..n).map(|i| (i as f32) + 1.0).collect();
            let x =
                MxArray::from_float32(&data, &[b as i64, h as i64, w as i64, in_c as i64]).unwrap();

            let op = QwenVae21DupUp3D::new(in_c, out_c, ft, fs).unwrap();
            let got = op.forward(&x).unwrap();
            assert_eq!(
                got.shape().unwrap().as_ref(),
                &[b as i64, (h * fs) as i64, (w * fs) as i64, out_c as i64]
            );
            let got_v = got.to_float32_vec().unwrap();
            let ref_v = reference_dup_up_3d_t1_first_chunk(&data, b, h, w, in_c, out_c, ft, fs);

            assert_eq!(
                got_v, ref_v,
                "DupUp3D({in_c}->{out_c}, ft={ft}, fs={fs}) must match reference bit-for-bit"
            );
        }
    }

    #[test]
    fn test_pack_unpack_21_roundtrip() {
        let batch = 2usize;
        let h_lat = 6usize;
        let w_lat = 8usize;
        let channels = 64usize;

        let mut data = vec![0.0f32; batch * h_lat * w_lat * channels];
        for b in 0..batch {
            for y in 0..h_lat {
                for x in 0..w_lat {
                    for c in 0..channels {
                        let idx = ((b * h_lat + y) * w_lat + x) * channels + c;
                        data[idx] = (b * 100_000 + y * 1_000 + x * 100 + c) as f32;
                    }
                }
            }
        }
        let latents = MxArray::from_float32(
            &data,
            &[batch as i64, h_lat as i64, w_lat as i64, channels as i64],
        )
        .unwrap();

        let packed = pack_latents_21_nhwc(&latents).unwrap();
        assert_eq!(
            packed.shape().unwrap().as_ref(),
            &[batch as i64, (h_lat * w_lat) as i64, channels as i64]
        );
        // Token `y * w_lat + x` must hold the exact channel vector at `(y, x)`.
        let packed_v = packed.to_float32_vec().unwrap();
        for b in 0..batch {
            for y in 0..h_lat {
                for x in 0..w_lat {
                    let tok = y * w_lat + x;
                    for c in 0..channels {
                        let got = packed_v[(b * h_lat * w_lat + tok) * channels + c];
                        let exp = (b * 100_000 + y * 1_000 + x * 100 + c) as f32;
                        assert_eq!(got, exp);
                    }
                }
            }
        }

        let unpacked = unpack_latents_21_nhwc(&packed, h_lat, w_lat).unwrap();
        assert_eq!(
            unpacked.shape().unwrap().as_ref(),
            &[batch as i64, h_lat as i64, w_lat as i64, channels as i64]
        );
        assert_eq!(unpacked.to_float32_vec().unwrap(), data);

        // Mismatched dimensions must be rejected.
        assert!(unpack_latents_21_nhwc(&packed, h_lat + 1, w_lat).is_err());
        assert!(unpack_latents_21_nhwc(&packed, 0, w_lat).is_err());
    }

    #[test]
    fn test_config_defaults_and_json_aliases() {
        let cfg = QwenImage21VaeConfig::default();
        assert_eq!(cfg.z_dim, 64);
        assert_eq!(cfg.base_dim, 96);
        assert_eq!(cfg.decoder_base_dim, 144);
        assert_eq!(cfg.in_channels, 4);
        assert_eq!(cfg.out_channels, 4);
        assert_eq!(cfg.dim_mult, vec![1, 2, 4, 8, 8]);
        assert_eq!(cfg.num_res_blocks, 2);
        assert!(cfg.is_residual);
        assert_eq!(cfg.scale_factor_spatial, 16);
        assert_eq!(cfg.temperal_downsample, vec![false, true, true, true]);
        assert_eq!(cfg.latents_mean.len(), 64);
        assert_eq!(cfg.latents_std.len(), 64);
        assert!((cfg.latents_mean[0] - 0.5126).abs() < 1e-6);
        assert!((cfg.latents_mean[63] - 0.0304).abs() < 1e-6);
        assert!((cfg.latents_std[0] - 3.2001).abs() < 1e-6);
        assert!((cfg.latents_std[63] - 3.8161).abs() < 1e-6);
        AutoencoderKLQwenImage21::validate_config(&cfg).unwrap();

        // Check `temporal_downsample` alias and null `decoder_base_dim` handling.
        let parsed: QwenImage21VaeConfig = serde_json::from_str(
            r#"{"decoder_base_dim": null, "temporal_downsample": [false, true, true, true]}"#,
        )
        .unwrap();
        assert_eq!(parsed.decoder_base_dim, 144);
        assert_eq!(parsed.temperal_downsample, vec![false, true, true, true]);
    }

    /// Helper for building a compact in-memory Qwen-Image 2.1 VAE tensor map.
    struct SyntheticVae21Builder {
        tensors: HashMap<String, MxArray>,
        dtype: DType,
        seed: u64,
    }

    impl SyntheticVae21Builder {
        fn new(dtype: DType) -> Self {
            Self {
                tensors: HashMap::new(),
                dtype,
                seed: 42,
            }
        }

        fn add_conv(&mut self, prefix: &str, out_c: usize, in_c: usize, k: usize) {
            self.seed += 1;
            let w = MxArray::random_normal_seeded(
                &[out_c as i64, in_c as i64, k as i64, k as i64],
                0.0,
                0.02,
                Some(self.dtype),
                self.seed,
            )
            .unwrap();
            self.seed += 1;
            let b = MxArray::random_normal_seeded(
                &[out_c as i64],
                0.0,
                0.01,
                Some(self.dtype),
                self.seed,
            )
            .unwrap();
            self.tensors.insert(format!("{prefix}.weight"), w);
            self.tensors.insert(format!("{prefix}.bias"), b);
        }

        fn add_gamma(&mut self, key: &str, c: usize, shape_4d: bool) {
            let shape: Vec<i64> = if shape_4d {
                vec![c as i64, 1, 1, 1]
            } else {
                vec![c as i64, 1, 1]
            };
            let g = MxArray::ones(&shape, Some(self.dtype)).unwrap();
            self.tensors.insert(key.to_string(), g);
        }

        fn add_res(&mut self, prefix: &str, in_c: usize, out_c: usize) {
            self.add_gamma(&format!("{prefix}.norm1.gamma"), in_c, true);
            self.add_conv(&format!("{prefix}.conv1"), out_c, in_c, 3);
            self.add_gamma(&format!("{prefix}.norm2.gamma"), out_c, true);
            self.add_conv(&format!("{prefix}.conv2"), out_c, out_c, 3);
            if in_c != out_c {
                self.add_conv(&format!("{prefix}.conv_shortcut"), out_c, in_c, 1);
            }
        }

        fn add_mid(&mut self, prefix: &str, c: usize) {
            self.add_res(&format!("{prefix}.resnets.0"), c, c);
            self.add_gamma(&format!("{prefix}.attentions.0.norm.gamma"), c, false);
            self.add_conv(&format!("{prefix}.attentions.0.to_qkv"), c * 3, c, 1);
            self.add_conv(&format!("{prefix}.attentions.0.proj"), c, c, 1);
            self.add_res(&format!("{prefix}.resnets.1"), c, c);
        }
    }

    /// Build a small synthetic in-memory tensor map matching all 238 Qwen-Image 2.1 VAE keys
    /// (including ignored `time_conv` tensors) for a compact `dim_mult = [1, 2, 4, 8, 8]` config.
    fn build_synthetic_vae_21(dtype: DType) -> (AutoencoderKLQwenImage21, usize) {
        let cfg = QwenImage21VaeConfig {
            z_dim: 4,
            base_dim: 4,
            decoder_base_dim: 4,
            in_channels: 4,
            out_channels: 4,
            dim_mult: vec![1, 2, 4, 8, 8],
            num_res_blocks: 2,
            is_residual: true,
            scale_factor_spatial: 16,
            temperal_downsample: vec![false, true, true, true],
            patch_size: None,
            latents_mean: vec![0.1, -0.2, 0.3, -0.4],
            latents_std: vec![1.5, 2.0, 2.5, 3.0],
        };

        let mut builder = SyntheticVae21Builder::new(dtype);

        let z = cfg.z_dim as usize;
        builder.add_conv("quant_conv", z * 2, z * 2, 1);
        builder.add_conv("post_quant_conv", z, z, 1);

        // Encoder
        let enc_dims: Vec<usize> = std::iter::once(cfg.base_dim as usize)
            .chain(cfg.dim_mult.iter().map(|&m| (cfg.base_dim * m) as usize))
            .collect();
        builder.add_conv("encoder.conv_in", enc_dims[0], cfg.in_channels as usize, 3);
        for i in 0..cfg.dim_mult.len() {
            let mut cur = enc_dims[i];
            let out_c = enc_dims[i + 1];
            for r in 0..cfg.num_res_blocks {
                builder.add_res(&format!("encoder.down_blocks.{i}.resnets.{r}"), cur, out_c);
                cur = out_c;
            }
            if i + 1 < cfg.dim_mult.len() {
                builder.add_conv(
                    &format!("encoder.down_blocks.{i}.downsampler.resample.1"),
                    out_c,
                    out_c,
                    3,
                );
                if cfg.temperal_downsample[i] {
                    // Included to verify time_conv weights are safely ignored.
                    builder.add_conv(
                        &format!("encoder.down_blocks.{i}.downsampler.time_conv"),
                        out_c,
                        out_c,
                        1,
                    );
                }
            }
        }
        let enc_last = *enc_dims.last().unwrap();
        builder.add_mid("encoder.mid_block", enc_last);
        builder.add_gamma("encoder.norm_out.gamma", enc_last, true);
        builder.add_conv("encoder.conv_out", z * 2, enc_last, 3);

        // Decoder
        let dec_dims: Vec<usize> =
            std::iter::once((cfg.decoder_base_dim * *cfg.dim_mult.last().unwrap()) as usize)
                .chain(
                    cfg.dim_mult
                        .iter()
                        .rev()
                        .map(|&m| (cfg.decoder_base_dim * m) as usize),
                )
                .collect();
        builder.add_conv("decoder.conv_in", dec_dims[0], z, 3);
        builder.add_mid("decoder.mid_block", dec_dims[0]);
        let temp_up: Vec<bool> = cfg.temperal_downsample.iter().copied().rev().collect();
        for i in 0..cfg.dim_mult.len() {
            let mut cur = dec_dims[i];
            let out_c = dec_dims[i + 1];
            for r in 0..=cfg.num_res_blocks {
                builder.add_res(&format!("decoder.up_blocks.{i}.resnets.{r}"), cur, out_c);
                cur = out_c;
            }
            if i + 1 < cfg.dim_mult.len() {
                builder.add_conv(
                    &format!("decoder.up_blocks.{i}.upsampler.resample.1"),
                    out_c,
                    out_c,
                    3,
                );
                if temp_up[i] {
                    builder.add_conv(
                        &format!("decoder.up_blocks.{i}.upsampler.time_conv"),
                        out_c * 2,
                        out_c,
                        1,
                    );
                }
            }
        }
        let dec_last = *dec_dims.last().unwrap();
        builder.add_gamma("decoder.norm_out.gamma", dec_last, true);
        builder.add_conv("decoder.conv_out", cfg.out_channels as usize, dec_last, 3);

        let total_tensors = builder.tensors.len();
        let vae = AutoencoderKLQwenImage21::from_tensors(builder.tensors, cfg).unwrap();
        (vae, total_tensors)
    }

    #[test]
    fn test_synthetic_vae_21_238_keys_and_encode_decode_shapes() {
        let (vae, total_tensors) = build_synthetic_vae_21(DType::BFloat16);
        assert_eq!(
            total_tensors, 238,
            "Qwen-Image 2.1 VAE must have exactly 238 SafeTensors weights"
        );

        // Encode 32×48 RGBA image -> 2×3×4 normalized Float32 latents.
        let rgba =
            MxArray::random_normal_seeded(&[1, 32, 48, 4], 0.0, 0.4, Some(DType::Float32), 701)
                .unwrap()
                .clip(Some(-1.0), Some(1.0))
                .unwrap();

        let latents = vae.encode(&rgba).unwrap();
        assert_eq!(latents.shape().unwrap().as_ref(), &[1, 2, 3, 4]);
        assert_eq!(latents.dtype().unwrap(), DType::Float32);

        let packed = pack_latents_21_nhwc(&latents).unwrap();
        assert_eq!(packed.shape().unwrap().as_ref(), &[1, 6, 4]);
        let unpacked = unpack_latents_21_nhwc(&packed, 2, 3).unwrap();

        let decoded = vae.decode(&unpacked).unwrap();
        assert_eq!(decoded.shape().unwrap().as_ref(), &[1, 32, 48, 4]);
        assert_eq!(decoded.dtype().unwrap(), DType::BFloat16);

        let vals = decoded
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        for &v in &vals {
            assert!(
                v.is_finite() && (-1.0001..=1.0001).contains(&v),
                "decoded RGBA pixel out of [-1, 1]: {v}"
            );
        }

        // Non-multiple-of-16 spatial input and wrong channel count must fail cleanly.
        let bad_hw = MxArray::zeros(&[1, 24, 32, 4], Some(DType::Float32)).unwrap();
        assert!(vae.encode(&bad_hw).is_err());
        let bad_ch = MxArray::zeros(&[1, 32, 32, 3], Some(DType::Float32)).unwrap();
        assert!(vae.encode(&bad_ch).is_err());
    }

    #[test]
    fn test_fused_resblock_and_midblock_match_unfused() {
        let (vae, _) = build_synthetic_vae_21(DType::Float32);

        // Compare two chained ResBlocks (fused conv2+residual+next_norm1+SiLU) against unfused.
        let stage = &vae.decoder.up_blocks[4]; // 288->144 (scaled: 8->4)
        let x = MxArray::random_normal_seeded(&[1, 6, 8, 8], 0.0, 0.5, Some(DType::Float32), 801)
            .unwrap();

        let (h0, pa1) = stage.resnets[0]
            .forward_with_next(&x, None, Some((&stage.resnets[1].norm1, true, true)))
            .unwrap();
        let (h1_fused, _) = stage.resnets[1]
            .forward_with_next(h0.as_ref().unwrap(), pa1.as_ref(), None)
            .unwrap();

        let ref0 = stage.resnets[0].forward_unfused(&x).unwrap();
        let ref1 = stage.resnets[1].forward_unfused(&ref0).unwrap();

        let got_v = h1_fused.unwrap().to_float32_vec().unwrap();
        let ref_v = ref1.to_float32_vec().unwrap();
        let max_diff = got_v
            .iter()
            .zip(ref_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "fused ResBlock chain diverged from unfused: max_diff={max_diff}"
        );

        // Compare MidBlock fused path against unfused sequential execution.
        let mid = &vae.encoder.mid_block;
        let xm = MxArray::random_normal_seeded(&[1, 4, 4, 32], 0.0, 0.5, Some(DType::Float32), 802)
            .unwrap();
        let (mid_fused, _) = mid.forward_with_next(&xm, None, None).unwrap();
        let m0 = mid.res0.forward_unfused(&xm).unwrap();
        let ma = mid.attn.forward(&m0).unwrap();
        let m1 = mid.res1.forward_unfused(&ma).unwrap();

        let mf_v = mid_fused.unwrap().to_float32_vec().unwrap();
        let mr_v = m1.to_float32_vec().unwrap();
        let mid_diff = mf_v
            .iter()
            .zip(mr_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            mid_diff < 1e-5,
            "fused MidBlock diverged from unfused: max_diff={mid_diff}"
        );
    }

    #[test]
    fn test_is_qwen_image_21_vae_safetensors_header_detection() {
        fn write_minimal_safetensors(path: &Path, header_json: &str, data_len: usize) {
            let header_bytes = header_json.as_bytes();
            let mut buf = Vec::with_capacity(8 + header_bytes.len() + data_len);
            buf.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
            buf.extend_from_slice(header_bytes);
            buf.resize(8 + header_bytes.len() + data_len, 0u8);
            std::fs::write(path, buf).unwrap();
        }

        let dir =
            std::env::temp_dir().join(format!("mlx_node_vae21_detect_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // 2.1 VAE: 4D decoder.conv_in [1152, 64, 3, 3] (or small 4D decoder.conv_out [4, 4, 3, 3])
        let p21 = dir.join("vae_21.safetensors");
        // [4, 64, 1, 1] BF16 -> 256 elements * 2 bytes = 512 bytes
        write_minimal_safetensors(
            &p21,
            r#"{"decoder.conv_in.weight":{"dtype":"BF16","shape":[4,64,1,1],"data_offsets":[0,512]}}"#,
            512,
        );
        assert!(is_qwen_image_21_vae_safetensors(&p21).unwrap());

        // 2.1 VAE detected via 4D RGBA decoder.conv_out [4, 16, 1, 1]
        let p21_rgba = dir.join("vae_21_rgba.safetensors");
        write_minimal_safetensors(
            &p21_rgba,
            r#"{"decoder.conv_out.weight":{"dtype":"BF16","shape":[4,16,1,1],"data_offsets":[0,128]}}"#,
            128,
        );
        assert!(is_qwen_image_21_vae_safetensors(&p21_rgba).unwrap());

        // v1 VAE: 5D decoder.conv_in [4, 16, 1, 1, 1] and 5D decoder.conv_out [3, 4, 1, 1, 1]
        let pv1 = dir.join("vae_v1.safetensors");
        write_minimal_safetensors(
            &pv1,
            r#"{"decoder.conv_in.weight":{"dtype":"BF16","shape":[4,16,1,1,1],"data_offsets":[0,128]},"decoder.conv_out.weight":{"dtype":"BF16","shape":[3,4,1,1,1],"data_offsets":[128,152]}}"#,
            152,
        );
        assert!(!is_qwen_image_21_vae_safetensors(&pv1).unwrap());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_f32_4phase_upsampler_matches_nearest_conv3x3() {
        let (h, w_dim, c) = (6usize, 8usize, 12usize);
        let x = MxArray::random_normal_seeded(
            &[1, h as i64, w_dim as i64, c as i64],
            0.0,
            0.7,
            Some(DType::Float32),
            901,
        )
        .unwrap();
        let w = MxArray::random_normal_seeded(
            &[c as i64, c as i64, 3, 3],
            0.0,
            0.1,
            Some(DType::Float32),
            902,
        )
        .unwrap();
        let b = MxArray::random_normal_seeded(&[c as i64], 0.0, 0.05, Some(DType::Float32), 903)
            .unwrap();

        let conv_ref = Vae21Conv2d::from_pytorch_4d(
            &w,
            Some(&b),
            Some(c),
            Some(c),
            (1, 1),
            (1, 1),
            DType::Float32,
        )
        .unwrap();
        let conv_4p = Vae21Conv2d::from_pytorch_4d(
            &w,
            Some(&b),
            Some(c),
            Some(c),
            (1, 1),
            (1, 1),
            DType::Float32,
        )
        .unwrap();
        let up_ref = QwenVae21Resample::upsample(conv_ref, false).unwrap();
        let up_4p = QwenVae21Resample::upsample(conv_4p, true).unwrap();

        let y_ref = up_ref.forward(&x).unwrap().to_float32_vec().unwrap();
        let y_4p = up_4p.forward(&x).unwrap().to_float32_vec().unwrap();
        assert_eq!(y_ref.len(), y_4p.len());

        // Compare 4-phase direct 2x2 conv against an exact CPU Nearest2x + Conv3x3 reference
        // (MLX's 3x3 FP32 Winograd path has ~1e-3 polynomial transform error, whereas 4-phase
        // 2x2 direct conv is exact to ~1e-6).
        let x_v = x.to_float32_vec().unwrap();
        let w_v = w.to_float32_vec().unwrap(); // [O, I, 3, 3]
        let b_v = b.to_float32_vec().unwrap();
        let (oh, ow) = (2 * h, 2 * w_dim);
        let mut dot = 0.0f64;
        let mut norm_got = 0.0f64;
        let mut norm_ref = 0.0f64;
        let mut max_diff_exact = 0.0f32;
        for oy in 0..oh {
            for ox in 0..ow {
                for co in 0..c {
                    let mut acc = b_v[co];
                    for ky in 0..3isize {
                        let uy = oy as isize + ky - 1;
                        if uy < 0 || uy >= oh as isize {
                            continue;
                        }
                        let iy = (uy / 2) as usize;
                        for kx in 0..3isize {
                            let ux = ox as isize + kx - 1;
                            if ux < 0 || ux >= ow as isize {
                                continue;
                            }
                            let ix = (ux / 2) as usize;
                            for ci in 0..c {
                                let xv = x_v[(iy * w_dim + ix) * c + ci];
                                let wv = w_v[((co * c + ci) * 3 + ky as usize) * 3 + kx as usize];
                                acc += xv * wv;
                            }
                        }
                    }
                    let got = y_4p[(oy * ow + ox) * c + co];
                    max_diff_exact = max_diff_exact.max((got - acc).abs());
                    dot += (got as f64) * (acc as f64);
                    norm_got += (got as f64) * (got as f64);
                    norm_ref += (acc as f64) * (acc as f64);
                }
            }
        }
        let cos = dot / (norm_got.sqrt() * norm_ref.sqrt());
        // MLX FP32 conv2d uses TF32 (10-bit mantissa) MMA on Metal 4 NAX (~1-2e-3 abs diff),
        // so check both tight absolute tolerance and >0.99999 cosine similarity.
        assert!(
            max_diff_exact < 5e-3 && cos > 0.99999,
            "4-phase FP32 upsampler diverged from exact CPU reference: max_diff={max_diff_exact}, cos={cos}"
        );

        let max_diff_winograd = y_ref
            .iter()
            .zip(y_4p.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_winograd < 5e-3,
            "4-phase FP32 upsampler diverged from MLX 3x3 conv2d: max_diff={max_diff_winograd}"
        );
    }

    #[test]
    fn test_hybrid_precision_matches_f32_synthetic_vae_21() {
        let cfg = QwenImage21VaeConfig {
            z_dim: 4,
            base_dim: 4,
            decoder_base_dim: 4,
            in_channels: 4,
            out_channels: 4,
            dim_mult: vec![1, 2, 4, 8, 8],
            num_res_blocks: 2,
            is_residual: true,
            scale_factor_spatial: 16,
            temperal_downsample: vec![false, true, true, true],
            patch_size: None,
            latents_mean: vec![0.1, -0.2, 0.3, -0.4],
            latents_std: vec![1.5, 2.0, 2.5, 3.0],
        };
        // Rebuild identical FP32 tensor maps twice using the same deterministic seed.
        let build_tensors = || {
            let mut builder = SyntheticVae21Builder::new(DType::Float32);
            let z = cfg.z_dim as usize;
            builder.add_conv("quant_conv", z * 2, z * 2, 1);
            builder.add_conv("post_quant_conv", z, z, 1);
            let enc_dims: Vec<usize> = std::iter::once(cfg.base_dim as usize)
                .chain(cfg.dim_mult.iter().map(|&m| (cfg.base_dim * m) as usize))
                .collect();
            builder.add_conv("encoder.conv_in", enc_dims[0], cfg.in_channels as usize, 3);
            for i in 0..cfg.dim_mult.len() {
                let mut cur = enc_dims[i];
                let out_c = enc_dims[i + 1];
                for r in 0..cfg.num_res_blocks {
                    builder.add_res(&format!("encoder.down_blocks.{i}.resnets.{r}"), cur, out_c);
                    cur = out_c;
                }
                if i + 1 < cfg.dim_mult.len() {
                    builder.add_conv(
                        &format!("encoder.down_blocks.{i}.downsampler.resample.1"),
                        out_c,
                        out_c,
                        3,
                    );
                }
            }
            let enc_last = *enc_dims.last().unwrap();
            builder.add_mid("encoder.mid_block", enc_last);
            builder.add_gamma("encoder.norm_out.gamma", enc_last, true);
            builder.add_conv("encoder.conv_out", z * 2, enc_last, 3);

            let dec_dims: Vec<usize> =
                std::iter::once((cfg.decoder_base_dim * *cfg.dim_mult.last().unwrap()) as usize)
                    .chain(
                        cfg.dim_mult
                            .iter()
                            .rev()
                            .map(|&m| (cfg.decoder_base_dim * m) as usize),
                    )
                    .collect();
            builder.add_conv("decoder.conv_in", dec_dims[0], z, 3);
            builder.add_mid("decoder.mid_block", dec_dims[0]);
            for i in 0..cfg.dim_mult.len() {
                let mut cur = dec_dims[i];
                let out_c = dec_dims[i + 1];
                for r in 0..=cfg.num_res_blocks {
                    builder.add_res(&format!("decoder.up_blocks.{i}.resnets.{r}"), cur, out_c);
                    cur = out_c;
                }
                if i + 1 < cfg.dim_mult.len() {
                    builder.add_conv(
                        &format!("decoder.up_blocks.{i}.upsampler.resample.1"),
                        out_c,
                        out_c,
                        3,
                    );
                }
            }
            let dec_last = *dec_dims.last().unwrap();
            builder.add_gamma("decoder.norm_out.gamma", dec_last, true);
            builder.add_conv("decoder.conv_out", cfg.out_channels as usize, dec_last, 3);
            builder.tensors
        };

        let vae_f32 = AutoencoderKLQwenImage21::from_tensors_with_precision(
            build_tensors(),
            cfg.clone(),
            Vae21Precision::Uniform(DType::Float32),
        )
        .unwrap();
        let vae_hybrid = AutoencoderKLQwenImage21::from_tensors_with_precision(
            build_tensors(),
            cfg,
            Vae21Precision::Hybrid,
        )
        .unwrap();
        assert_eq!(vae_hybrid.encoder_dtype(), DType::BFloat16);
        assert_eq!(vae_hybrid.dtype(), DType::Float32);
        assert_eq!(vae_hybrid.final_stage_dtype(), DType::BFloat16);
        assert_eq!(
            vae_hybrid.decoder.mid_block.attn.compute_dtype,
            DType::BFloat16
        );
        assert_eq!(
            vae_hybrid
                .decoder
                .mid_block
                .attn
                .norm
                .gamma
                .dtype()
                .unwrap(),
            DType::Float32
        );
        assert_eq!(
            vae_hybrid.decoder.up_blocks[3].post_dtype,
            Some(DType::BFloat16)
        );
        if cuda_ops_available() {
            assert!(matches!(
                vae_hybrid.decoder.up_blocks[3].upsampler,
                Some(QwenVae21Resample::Upsample(UpsampleWeights::Conv(_)))
            ));
        } else {
            assert!(matches!(
                vae_hybrid.decoder.up_blocks[3].upsampler,
                Some(QwenVae21Resample::Upsample(
                    UpsampleWeights::NaxBf16 { .. } | UpsampleWeights::FourPhase { .. }
                ))
            ));
        }

        let rgba =
            MxArray::random_normal_seeded(&[1, 32, 32, 4], 0.0, 0.4, Some(DType::Float32), 910)
                .unwrap()
                .clip(Some(-1.0), Some(1.0))
                .unwrap();
        let lat_f32 = vae_f32.encode(&rgba).unwrap();
        let lat_hyb = vae_hybrid.encode(&rgba).unwrap();
        let dec_f32 = vae_f32.decode(&lat_f32).unwrap().to_float32_vec().unwrap();
        let dec_hyb = vae_hybrid
            .decode(&lat_hyb)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let max_diff = dec_f32
            .iter()
            .zip(dec_hyb.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 0.05,
            "hybrid VAE diverged from FP32 on synthetic roundtrip: max_diff={max_diff}"
        );
    }

    #[test]
    fn test_chunked_sdpa_exact_matches_materialized() {
        struct Tf32Guard(Option<bool>);
        impl Drop for Tf32Guard {
            fn drop(&mut self) {
                crate::array::set_thread_tf32(self.0);
            }
        }
        // Disable TF32 on Metal 4 NAX so FP32 matmul matches true-FP32 SDPA to < 1e-4
        // (proving exact online-softmax equivalence rather than TF32 10-bit rounding).
        let prev_tf32 = crate::array::memory::thread_tf32_override();
        let _tf32_guard = Tf32Guard(prev_tf32);
        crate::array::set_thread_tf32(Some(false));

        let c = 32i64;
        let scale = 1.0 / (c as f64).sqrt();

        // Test non-divisible N = 37 with bq = 12, bk = 16 in FP32 and BF16, plus single-chunk N = 5.
        for &(n, bq, bk) in &[(37i64, 12i64, 16i64), (5i64, 12i64, 16i64)] {
            let q_f32 =
                MxArray::random_normal_seeded(&[1, 1, n, c], 0.0, 0.8, Some(DType::Float32), 1101)
                    .unwrap();
            let k_f32 =
                MxArray::random_normal_seeded(&[1, 1, n, c], 0.0, 0.8, Some(DType::Float32), 1102)
                    .unwrap();
            let v_f32 =
                MxArray::random_normal_seeded(&[1, 1, n, c], 0.0, 0.8, Some(DType::Float32), 1103)
                    .unwrap();

            let ref_f32 =
                scaled_dot_product_attention(&q_f32, &k_f32, &v_f32, scale, None).unwrap();
            let got_f32 = chunked_sdpa_exact(&q_f32, &k_f32, &v_f32, scale, bq, bk).unwrap();
            assert_eq!(got_f32.shape().unwrap().as_ref(), &[1, 1, n, c]);
            assert_eq!(got_f32.dtype().unwrap(), DType::Float32);

            let ref_v = ref_f32.to_float32_vec().unwrap();
            let got_v = got_f32.to_float32_vec().unwrap();
            let (mut max_diff, mut dot, mut nr, mut ng) = (0.0f32, 0.0f64, 0.0f64, 0.0f64);
            for (&r, &g) in ref_v.iter().zip(got_v.iter()) {
                assert!(r.is_finite() && g.is_finite());
                max_diff = max_diff.max((r - g).abs());
                dot += f64::from(r) * f64::from(g);
                nr += f64::from(r) * f64::from(r);
                ng += f64::from(g) * f64::from(g);
            }
            let cos = dot / (nr.sqrt() * ng.sqrt());
            assert!(
                max_diff < 1e-4 && cos > 0.99999,
                "FP32 chunked_sdpa_exact (N={n}) mismatch: max_diff={max_diff}, cos={cos}"
            );

            // BF16 parity against materialized BF16 SDPA.
            let q_bf16 = q_f32.astype(DType::BFloat16).unwrap();
            let k_bf16 = k_f32.astype(DType::BFloat16).unwrap();
            let v_bf16 = v_f32.astype(DType::BFloat16).unwrap();

            let ref_bf16 =
                scaled_dot_product_attention(&q_bf16, &k_bf16, &v_bf16, scale, None).unwrap();
            let got_bf16 = chunked_sdpa_exact(&q_bf16, &k_bf16, &v_bf16, scale, bq, bk).unwrap();
            assert_eq!(got_bf16.shape().unwrap().as_ref(), &[1, 1, n, c]);
            assert_eq!(got_bf16.dtype().unwrap(), DType::BFloat16);

            let ref_bv = ref_bf16
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let got_bv = got_bf16
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let (mut max_diff_b, mut dot_b, mut nrb, mut ngb) = (0.0f32, 0.0f64, 0.0f64, 0.0f64);
            for (&r, &g) in ref_bv.iter().zip(got_bv.iter()) {
                assert!(r.is_finite() && g.is_finite());
                max_diff_b = max_diff_b.max((r - g).abs());
                dot_b += f64::from(r) * f64::from(g);
                nrb += f64::from(r) * f64::from(r);
                ngb += f64::from(g) * f64::from(g);
            }
            let cos_b = dot_b / (nrb.sqrt() * ngb.sqrt());
            assert!(
                max_diff_b < 5e-2 && cos_b > 0.999,
                "BF16 chunked_sdpa_exact (N={n}) mismatch: max_diff={max_diff_b}, cos={cos_b}"
            );
        }
    }

    #[test]
    fn test_tiled_decode_shapes_and_blend_consistency() {
        // Verify exact linear feather ramps for blend_v and blend_h.
        let a_v = MxArray::zeros(&[1, 6, 3, 2], Some(DType::Float32)).unwrap();
        let b_v = MxArray::ones(&[1, 6, 3, 2], Some(DType::Float32)).unwrap();
        let bv = blend_v(&a_v, &b_v, 4).unwrap().to_float32_vec().unwrap();
        // Rows 0..4 have values 0.0, 0.25, 0.5, 0.75; rows 4..6 stay 1.0.
        for y in 0..6usize {
            let expected = if y < 4 { (y as f32) / 4.0 } else { 1.0 };
            for x in 0..3usize {
                for ch in 0..2usize {
                    let got = bv[(y * 3 + x) * 2 + ch];
                    assert!(
                        (got - expected).abs() < 1e-6,
                        "blend_v mismatch at y={y}: got {got}, expected {expected}"
                    );
                }
            }
        }

        let a_h = MxArray::zeros(&[1, 3, 6, 2], Some(DType::Float32)).unwrap();
        let b_h = MxArray::ones(&[1, 3, 6, 2], Some(DType::Float32)).unwrap();
        let bh = blend_h(&a_h, &b_h, 4).unwrap().to_float32_vec().unwrap();
        for y in 0..3usize {
            for x in 0..6usize {
                let expected = if x < 4 { (x as f32) / 4.0 } else { 1.0 };
                for ch in 0..2usize {
                    let got = bh[(y * 6 + x) * 2 + ch];
                    assert!(
                        (got - expected).abs() < 1e-6,
                        "blend_h mismatch at x={x}: got {got}, expected {expected}"
                    );
                }
            }
        }

        // Synthetic tiled decode on [1, 4, 5, 4] latent with tile_min=2, stride=1 -> [1, 64, 80, 4].
        let (vae, _) = build_synthetic_vae_21(DType::Float32);
        let z = MxArray::random_normal_seeded(&[1, 4, 5, 4], 0.0, 0.5, Some(DType::Float32), 1201)
            .unwrap();
        let tiled = vae.tiled_decode_unnormalized(&z, 2, 1).unwrap();
        assert_eq!(tiled.shape().unwrap().as_ref(), &[1, 64, 80, 4]);
        assert_eq!(tiled.dtype().unwrap(), DType::Float32);
        let vals = tiled.to_float32_vec().unwrap();
        for &v in &vals {
            assert!(
                v.is_finite() && (-1.0..=1.0).contains(&v),
                "tiled decoded value out of [-1, 1]: {v}"
            );
        }

        // Non-overlapping tiled decode (`blend_px == 0`) fuses clamp in `conv_out`.
        let tiled_no_overlap = vae.tiled_decode_unnormalized(&z, 2, 2).unwrap();
        assert_eq!(tiled_no_overlap.shape().unwrap().as_ref(), &[1, 64, 80, 4]);
        for &v in &tiled_no_overlap.to_float32_vec().unwrap() {
            assert!(
                v.is_finite() && (-1.0..=1.0).contains(&v),
                "non-overlapping tiled decoded value out of [-1, 1]: {v}"
            );
        }

        // Verify should_use_tiled_decode policy for 1024x1024, 2048x2048, and 4096x4096.
        const GIB: u64 = 1u64 << 30;
        let limit_16 = 11 * GIB;
        let active_16 = GIB;
        let limit_128 = 96 * GIB;
        let active_128 = 16 * GIB;

        // 1024x1024 (64x64 latents): NEVER tile regardless of memory limit or dtype.
        assert!(!should_use_tiled_decode(
            64,
            64,
            DType::Float32,
            limit_16,
            active_16
        ));
        assert!(!should_use_tiled_decode(
            64,
            64,
            DType::Float32,
            limit_16,
            10 * GIB
        ));
        assert!(!should_use_tiled_decode(
            64,
            64,
            DType::Float32,
            limit_128,
            active_128
        ));
        assert!(!should_use_tiled_decode(64, 64, DType::BFloat16, 0, 0));

        // 2048x2048 (128x128 latents): tile on 16 GiB Mac, stay untiled on 128 GiB Mac.
        assert!(should_use_tiled_decode(
            128,
            128,
            DType::Float32,
            limit_16,
            active_16
        ));
        assert!(should_use_tiled_decode(
            128,
            128,
            DType::BFloat16,
            limit_16,
            active_16
        ));
        assert!(!should_use_tiled_decode(
            128,
            128,
            DType::Float32,
            limit_128,
            active_128
        ));
        assert!(!should_use_tiled_decode(
            128,
            128,
            DType::BFloat16,
            limit_128,
            active_128
        ));
        assert!(!should_use_tiled_decode(128, 128, DType::Float32, 0, 0));

        // 4096x4096 (256x256 latents): ALWAYS tile on 16 GiB, 128 GiB, and unknown limit (0).
        assert!(should_use_tiled_decode(
            256,
            256,
            DType::Float32,
            limit_16,
            active_16
        ));
        assert!(should_use_tiled_decode(
            256,
            256,
            DType::Float32,
            limit_128,
            active_128
        ));
        assert!(should_use_tiled_decode(
            256,
            256,
            DType::BFloat16,
            limit_128,
            active_128
        ));
        assert!(should_use_tiled_decode(256, 256, DType::Float32, 0, 0));
    }
}
