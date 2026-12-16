//! `AutoencoderKLQwenImage` — Wan2.1-style 3D Causal VAE for Qwen-Image still images (`T = 1`).
//!
//! Operates internally in MLX **NHWC** layout (`[B, H, W, C]`) for single-frame images,
//! avoiding per-layer NCHW <-> NHWC transposes:
//! - Every `QwenImageCausalConv3d` with `T = 1` and `feat_cache = None` left-pads `(2, 0)` zeros
//!   along the temporal axis, making `conv3d([0, 0, x_0], W)` mathematically identical to
//!   `conv2d(x_0, W[:, :, kT - 1, :, :]) + bias`.
//! - Temporal resampling (`time_conv`) is unused for `T = 1` still images (matching `diffusers`
//!   `AutoencoderKLQwenImage` when `feat_cache is None`).
//! - Supports both Diffusers (`quant_conv`, `post_quant_conv`, `encoder.down_blocks.*`,
//!   `decoder.up_blocks.*`) and ComfyUI / Wan2.1 (`conv1`, `conv2`, `encoder.downsamples.*`,
//!   `decoder.upsamples.*`, `*.middle.*`, `*.head.*`) SafeTensors weight layouts automatically.

use std::collections::HashMap;
use std::path::Path;

use mlx_sys as sys;
use napi::bindgen_prelude::*;

use crate::accelerator::{caps, metal_ops_available};
use crate::array::{DType, MxArray, scaled_dot_product_attention};
use crate::nn::normalization::rms_norm_scaled;
use crate::nn::{Activations, Linear};
use crate::utils::safetensors::load_safetensors_lazy;
use crate::vision::conv2d::conv2d_forward;

use super::config::QwenImageVaeConfig;

const RMS_NORM_EPS: f64 = 1e-12;

/// Channel-wise L2 RMS normalization matching `diffusers` `QwenImageRMS_norm`:
/// `F.normalize(x, p=2, dim=channel_axis, eps=1e-12) * sqrt(C) * gamma`.
///
/// Uses the algebraic identity
/// `F.normalize(x, dim=-1, eps=1e-12) * sqrt(C) * gamma == rms_norm(x, gamma_1d, eps = 1e-24 / C)`
/// to execute as a single fused `mlx_fast_rms_norm` kernel with FP32 internal
/// accumulation and native compute-dtype I/O (zero FP32 casts).
struct QwenVaeRmsNorm {
    /// Learnable per-channel scale reshaped to 1D `[C]` in compute dtype.
    gamma: MxArray,
    /// Equivalent RMS epsilon `1e-24 / C` (matching L2 `eps = 1e-12`).
    eps_rms: f32,
}

impl QwenVaeRmsNorm {
    fn new(gamma: &MxArray, channels: usize) -> Result<Self> {
        if channels == 0 {
            return Err(Error::new(
                Status::InvalidArg,
                "QwenVaeRmsNorm: channels must be > 0",
            ));
        }
        let size = gamma.size()? as usize;
        if size != channels {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenVaeRmsNorm: expected gamma with {} elements, got {}",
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

    /// Try AOT Metal fused `QwenVaeRmsNorm` (+ optional `SiLU`) in one register-cached pass.
    fn try_metal_vae_rmsnorm(&self, x: &MxArray, apply_silu: bool) -> Result<Option<MxArray>> {
        if !metal_ops_available() || x.dtype()? != self.gamma.dtype()? {
            return Ok(None);
        }
        let mut out_norm = std::ptr::null_mut();
        // SAFETY: `x` and `self.gamma` are live `MxArray` handles; optional inputs/out_h are null.
        let ok = unsafe {
            sys::mlx_qwen_image_vae_rmsnorm_silu(
                x.as_raw_ptr().cast_const(),
                self.gamma.as_raw_ptr().cast_const(),
                std::ptr::null(),
                std::ptr::null(),
                self.eps_rms,
                apply_silu,
                std::ptr::null_mut(),
                &mut out_norm,
            )
        };
        if !ok || out_norm.is_null() {
            if !out_norm.is_null() {
                unsafe { sys::mlx_array_delete(out_norm) };
            }
            return Ok(None);
        }
        Ok(Some(MxArray::from_handle(
            out_norm,
            "qwen_image_vae_rmsnorm_silu",
        )?))
    }

    /// Forward pass on `x: [B, H, W, C]`.
    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        if let Some(out) = self.try_metal_vae_rmsnorm(x, false)? {
            return Ok(out);
        }
        rms_norm_scaled(x, &self.gamma, self.eps_rms)
    }

    /// `RMSNorm(x) -> SiLU` forward pass on `x: [B, H, W, C]`.
    ///
    /// Dispatches to the AOT Metal fused `mlx_qwen_image_vae_rmsnorm_silu` kernel on Metal
    /// with exact portable `rms_norm_scaled` + `SiLU` fallback.
    fn forward_silu(&self, x: &MxArray) -> Result<MxArray> {
        if let Some(out) = self.try_metal_vae_rmsnorm(x, true)? {
            return Ok(out);
        }
        let h = self.forward(x)?;
        Activations::sigmoid_mul_compiled(&h, &h)
    }
}

/// Try AOT Metal 4 NAX 3×3 NHWC BF16 Conv2d (`stride = (1, 1)`, `padding = (1, 1)`)
/// with optional fused 1D `[C_out]` bias and optional fused `[B, H, W, C_out]` residual add.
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
    if x_shape.len() != 4 || w_shape.len() != 4 || w_shape[1] != 3 || w_shape[2] != 3 {
        return Ok(None);
    }
    let (c_out, c_in) = (w_shape[0], w_shape[3]);
    // Stock MLX Winograd NAX (`C + O >= 256`) uses 2.25x fewer FLOPs on 192->192 and 384->384;
    // route `C_in + C_out < 256` (e.g. Stage 3 decoder & Stage 0 encoder 96->96, where MLX drops
    // to legacy non-NAX BlockMMA) to our 9x faster Metal 4 NAX 3x3 conv kernel.
    if c_in < 32
        || c_in % 32 != 0
        || c_out < 32
        || c_out % 32 != 0
        || c_in + c_out >= 256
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
        "qwen_image_conv2d_3x3_nax",
    )?))
}

/// Pre-fold a 3×3 OHWI convolution weight `[C_out, 3, 3, C_in]` into the exact
/// 4-phase 2×2 BF16 kernel `[4, C_out, 2, 2, C_in]` for algebraic fusion of
/// `Conv3x3(Nearest2x(x), W, pad=1)` (matching `qwen_image_upsample2x_conv2d_3x3_nax_bf16`).
///
/// Phase indexing `(p, oc, dy, dx, ic)` where `p = py * 2 + px`:
/// - `p = 0 (py=0, px=0)`: `[W00, W01+W02; W10+W20, W11+W12+W21+W22]`
/// - `p = 1 (py=0, px=1)`: `[W00+W01, W02; W10+W11+W20+W21, W12+W22]`
/// - `p = 2 (py=1, px=0)`: `[W00+W10, W01+W02+W11+W12; W20, W21+W22]`
/// - `p = 3 (py=1, px=1)`: `[W00+W01+W10+W11, W02+W12; W20+W21, W22]`
fn fold_upsample2x_conv3x3_phases(weight_ohwi: &MxArray) -> Result<MxArray> {
    let shape = weight_ohwi.shape()?;
    if shape.len() != 4 || shape[1] != 3 || shape[2] != 3 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "fold_upsample2x_conv3x3_phases: expected [C_out, 3, 3, C_in], got {:?}",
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
        "qwen_image_upsample2x_conv2d_3x3_nax",
    )?))
}

/// Try AOT Metal 4 NAX 3×3 NHWC BF16 Conv2d for small output channels (`1 <= C_out <= 32`,
/// e.g. decoder `conv_out` `96 -> 3`) with optional 1D bias and optional fused `clamp(-1.0, 1.0)`.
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
    if c_in < 32 || c_in % 32 != 0 || !(1..=32).contains(&c_out) || x_shape[3] != c_in {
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
        "qwen_image_conv2d_3x3_small_out_nax",
    )?))
}

/// Shared 2D convolution dispatch for `CausalConv3dT1` and `VaeConv2d`.
///
/// Uses Metal 4 NAX `mlx_qwen_image_conv2d_3x3_nax` on Apple10+ for BF16 3×3
/// (`stride = (1, 1)`, `padding = (1, 1)`, `C_in/C_out % 32 == 0`), with portable fallback.
#[inline]
fn vae_conv2d_forward(
    x_nhwc: &MxArray,
    weight: &MxArray,
    bias: Option<&MxArray>,
    stride: (u32, u32),
    padding: (u32, u32),
) -> Result<MxArray> {
    if let Some(out) = try_metal_conv2d_3x3_nax(x_nhwc, weight, bias, None, stride, padding)? {
        return Ok(out);
    }
    conv2d_forward(x_nhwc, weight, bias, stride, padding, (1, 1), 1)
}

/// Shared 2D convolution + residual add dispatch for `QwenVaeResBlock::conv2`.
///
/// On Metal 4 NAX BF16 3×3 (`stride = (1, 1)`, `padding = (1, 1)`), fuses
/// `conv2d + bias + residual` in a single NAX kernel pass.
#[inline]
fn vae_conv2d_3x3_residual_forward(
    x_nhwc: &MxArray,
    weight: &MxArray,
    bias: Option<&MxArray>,
    residual: &MxArray,
    stride: (u32, u32),
    padding: (u32, u32),
) -> Result<MxArray> {
    if let Some(out) =
        try_metal_conv2d_3x3_nax(x_nhwc, weight, bias, Some(residual), stride, padding)?
    {
        return Ok(out);
    }
    let h = conv2d_forward(x_nhwc, weight, bias, stride, padding, (1, 1), 1)?;
    h.add(residual)
}

/// 3D causal convolution specialized for `T = 1` still images without temporal cache.
///
/// For `T = 1` with left causal padding `(kT - 1, 0)` of zeros, only the last temporal
/// slice `W[:, :, kT - 1, :, :]` contributes, reducing the 3D conv to an exact 2D conv
/// in MLX OHWI weight layout `[O, kH, kW, I]`.
struct CausalConv3dT1 {
    weight: MxArray,
    bias: Option<MxArray>,
    padding: (u32, u32),
}

impl CausalConv3dT1 {
    /// Build from a PyTorch 5D weight `[O, I, kT, kH, kW]` and optional 1D bias `[O]`.
    fn from_pytorch_5d(
        weight_ncdhw: &MxArray,
        bias: Option<&MxArray>,
        padding: (u32, u32),
        target_dtype: DType,
    ) -> Result<Self> {
        let shape = weight_ncdhw.shape()?;
        if shape.len() != 5 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "CausalConv3dT1: expected 5D weight [O, I, kT, kH, kW], got {:?}",
                    shape.as_ref()
                ),
            ));
        }
        let (out_c, in_c, kt, kh, kw) = (shape[0], shape[1], shape[2], shape[3], shape[4]);
        if kt <= 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!("CausalConv3dT1: kT must be > 0, got {}", kt),
            ));
        }

        // Last temporal slice: [O, I, 1, kH, kW] -> [O, I, kH, kW] -> [O, kH, kW, I]
        let last_t = weight_ncdhw.slice_axis(2, kt - 1, kt)?;
        let weight_oihw = last_t.reshape(&[out_c, in_c, kh, kw])?;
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
                            "CausalConv3dT1: expected bias [{}], got {:?}",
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
            padding,
        })
    }

    fn forward(&self, x_nhwc: &MxArray) -> Result<MxArray> {
        vae_conv2d_forward(
            x_nhwc,
            &self.weight,
            self.bias.as_ref(),
            (1, 1),
            self.padding,
        )
    }

    fn forward_with_residual(&self, x_nhwc: &MxArray, residual: &MxArray) -> Result<MxArray> {
        vae_conv2d_3x3_residual_forward(
            x_nhwc,
            &self.weight,
            self.bias.as_ref(),
            residual,
            (1, 1),
            self.padding,
        )
    }

    /// Forward pass fused with `clamp(-1.0, 1.0)` (used by decoder `conv_out` `96 -> 3`).
    fn forward_clamped_unit(&self, x_nhwc: &MxArray) -> Result<MxArray> {
        if let Some(out) = try_metal_conv2d_3x3_small_out_nax(
            x_nhwc,
            &self.weight,
            self.bias.as_ref(),
            (1, 1),
            self.padding,
            true,
        )? {
            return Ok(out);
        }
        self.forward(x_nhwc)?.clip(Some(-1.0), Some(1.0))
    }
}

/// 2D convolution in MLX OHWI weight layout `[O, kH, kW, I]`.
struct VaeConv2d {
    weight: MxArray,
    bias: Option<MxArray>,
    stride: (u32, u32),
    padding: (u32, u32),
}

impl VaeConv2d {
    /// Build from a PyTorch 4D weight `[O, I, kH, kW]` and optional 1D bias `[O]`.
    fn from_pytorch_4d(
        weight_oihw: &MxArray,
        bias: Option<&MxArray>,
        stride: (u32, u32),
        padding: (u32, u32),
        target_dtype: DType,
    ) -> Result<Self> {
        let shape = weight_oihw.shape()?;
        if shape.len() != 4 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "VaeConv2d: expected 4D weight [O, I, kH, kW], got {:?}",
                    shape.as_ref()
                ),
            ));
        }
        let out_c = shape[0];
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
                            "VaeConv2d: expected bias [{}], got {:?}",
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
        vae_conv2d_forward(
            x_nhwc,
            &self.weight,
            self.bias.as_ref(),
            self.stride,
            self.padding,
        )
    }
}

/// Residual block: `norm1 -> silu -> conv1 -> norm2 -> silu -> conv2 + shortcut(x)`.
struct QwenVaeResBlock {
    norm1: QwenVaeRmsNorm,
    conv1: CausalConv3dT1,
    norm2: QwenVaeRmsNorm,
    conv2: CausalConv3dT1,
    shortcut: Option<Linear>,
}

impl QwenVaeResBlock {
    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let shortcut_owned;
        let residual = match &self.shortcut {
            Some(sc) => {
                shortcut_owned = sc.forward(x)?;
                &shortcut_owned
            }
            None => x,
        };
        let h = self.norm1.forward_silu(x)?;
        let h = self.conv1.forward(&h)?;
        let h = self.norm2.forward_silu(&h)?;
        self.conv2.forward_with_residual(&h, residual)
    }
}

/// Single-head spatial self-attention block used in encoder and decoder mid blocks.
struct QwenVaeAttentionBlock {
    norm: QwenVaeRmsNorm,
    to_qkv: Linear,
    proj: Linear,
    channels: i64,
}

impl QwenVaeAttentionBlock {
    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let shape = x.shape()?;
        if shape.len() != 4 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenVaeAttentionBlock: expected 4D [B, H, W, C], got {:?}",
                    shape.as_ref()
                ),
            ));
        }
        let (b, h, w, c) = (shape[0], shape[1], shape[2], shape[3]);
        if c != self.channels {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenVaeAttentionBlock: expected {} channels, got {}",
                    self.channels, c
                ),
            ));
        }

        let norm_x = self.norm.forward(x)?;
        let qkv = self.to_qkv.forward(&norm_x)?; // [B, H, W, 3 * C]
        let qkv_flat = qkv.reshape(&[b, 1, h * w, 3 * c])?;
        let parts = qkv_flat.split(3, Some(-1))?;
        let (q, k, v) = (&parts[0], &parts[1], &parts[2]);

        let scale = 1.0 / (c as f64).sqrt();
        // Metal 4 NAX FlashAttention for 1-head spatial self-attention (D = 384, BF16),
        // eliminating the O(N^2) score matrix (537 MB at 1024^2, 1.52 GB at 1328^2).
        let attn = if metal_ops_available()
            && caps().metal_nax
            && c == 384
            && q.dtype()? == DType::BFloat16
        {
            // SAFETY: `q`, `k`, `v` are live `MxArray` handles; `out_bshd = false` returns `[B, 1, H*W, 384]`.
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
                MxArray::from_handle(handle, "qwen_image_vae_sdpa_nax")?
            } else {
                scaled_dot_product_attention(q, k, v, scale, None)?
            }
        } else {
            scaled_dot_product_attention(q, k, v, scale, None)?
        };
        let attn_nhwc = attn.reshape(&[b, h, w, c])?;
        let out = self.proj.forward(&attn_nhwc)?;
        out.add(x)
    }
}

/// Spatial downsampling or upsampling block for `T = 1` (temporal `time_conv` ignored).
enum QwenVaeResample {
    /// Asymmetric zero-pad `(bottom=1, right=1)` + `Conv2d(C, C, k=3, stride=2, pad=0)`.
    Downsample(VaeConv2d),
    /// Nearest-neighbor 2× upsample + `Conv2d(C, C/2, k=3, stride=1, pad=1)`.
    Upsample {
        conv: VaeConv2d,
        /// Pre-folded 4-phase `[4, C_out, 2, 2, C_in]` BF16 weights on Metal 4 NAX
        /// (computed once at load time to fuse `Nearest2x + Conv3x3` into 4 MMAs/pixel).
        w_phases: Option<MxArray>,
    },
}

impl QwenVaeResample {
    fn upsample(conv: VaeConv2d) -> Result<Self> {
        let w_phases = if metal_ops_available()
            && caps().metal_nax
            && conv.stride == (1, 1)
            && conv.padding == (1, 1)
            && conv.weight.dtype()? == DType::BFloat16
        {
            let w_shape = conv.weight.shape()?;
            if w_shape.len() == 4
                && w_shape[1] == 3
                && w_shape[2] == 3
                && w_shape[0] >= 32
                && w_shape[0] % 32 == 0
                && w_shape[3] >= 32
                && w_shape[3] % 32 == 0
            {
                Some(fold_upsample2x_conv3x3_phases(&conv.weight)?)
            } else {
                None
            }
        } else {
            None
        };
        Ok(QwenVaeResample::Upsample { conv, w_phases })
    }

    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        match self {
            QwenVaeResample::Downsample(conv) => {
                // NHWC [B, H, W, C]: pad 1 at bottom of H and 1 at right of W.
                // `mlx_array_pad` constructs the constant scalar in `x.dtype()` and
                // `mlx::core::pad` preserves `x.dtype()` natively (no BF16 -> F32 promotion).
                let padded = x.pad(&[0, 0, 0, 1, 0, 1, 0, 0], 0.0)?;
                conv.forward(&padded)
            }
            QwenVaeResample::Upsample { conv, w_phases } => {
                let shape = x.shape()?;
                if shape.len() != 4 {
                    return Err(Error::new(
                        Status::InvalidArg,
                        format!(
                            "QwenVaeResample::Upsample: expected 4D [B, H, W, C], got {:?}",
                            shape.as_ref()
                        ),
                    ));
                }
                if let Some(wp) = w_phases
                    && let Some(out) =
                        try_metal_upsample2x_conv2d_3x3_nax(x, wp, conv.bias.as_ref())?
                {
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

/// Mid block shared by encoder and decoder: `ResBlock -> Attention -> ResBlock`.
struct QwenVaeMidBlock {
    res0: QwenVaeResBlock,
    attn: QwenVaeAttentionBlock,
    res1: QwenVaeResBlock,
}

impl QwenVaeMidBlock {
    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let h = self.res0.forward(x)?;
        let h = self.attn.forward(&h)?;
        self.res1.forward(&h)
    }
}

enum QwenVaeDownBlock {
    Res(QwenVaeResBlock),
    Downsample(QwenVaeResample),
}

struct QwenVaeEncoder {
    conv_in: CausalConv3dT1,
    down_blocks: Vec<QwenVaeDownBlock>,
    mid_block: QwenVaeMidBlock,
    norm_out: QwenVaeRmsNorm,
    conv_out: CausalConv3dT1,
}

impl QwenVaeEncoder {
    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let mut h = self.conv_in.forward(x)?;
        for block in &self.down_blocks {
            match block {
                QwenVaeDownBlock::Res(res) => {
                    h = res.forward(&h)?;
                }
                QwenVaeDownBlock::Downsample(ds) => {
                    h = ds.forward(&h)?;
                    // Flush each completed downsampling stage asynchronously so MLX can
                    // recycle high-resolution activation buffers without blocking the host.
                    MxArray::async_eval_arrays_with_context(&[&h], "qwen_image_vae_enc_stage")?;
                }
            }
        }
        MxArray::async_eval_arrays_with_context(&[&h], "qwen_image_vae_enc_stage")?;
        h = self.mid_block.forward(&h)?;
        h = self.norm_out.forward_silu(&h)?;
        self.conv_out.forward(&h)
    }
}

struct QwenVaeUpStage {
    resnets: Vec<QwenVaeResBlock>,
    upsampler: Option<QwenVaeResample>,
}

struct QwenVaeDecoder {
    conv_in: CausalConv3dT1,
    mid_block: QwenVaeMidBlock,
    up_blocks: Vec<QwenVaeUpStage>,
    norm_out: QwenVaeRmsNorm,
    conv_out: CausalConv3dT1,
}

impl QwenVaeDecoder {
    fn forward(&self, z: &MxArray, clamp_unit: bool) -> Result<MxArray> {
        let mut h = self.conv_in.forward(z)?;
        h = self.mid_block.forward(&h)?;
        for stage in &self.up_blocks {
            for res in &stage.resnets {
                h = res.forward(&h)?;
            }
            if let Some(ref up) = stage.upsampler {
                h = up.forward(&h)?;
            }
            // Flush each completed resolution stage asynchronously so MLX can
            // recycle intermediate activation buffers between stages without
            // blocking the host.
            MxArray::async_eval_arrays_with_context(&[&h], "qwen_image_vae_dec_stage")?;
        }
        h = self.norm_out.forward_silu(&h)?;
        if clamp_unit {
            self.conv_out.forward_clamped_unit(&h)
        } else {
            self.conv_out.forward(&h)
        }
    }
}

/// Detected checkpoint weight key convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeyLayout {
    /// HuggingFace `diffusers` `AutoencoderKLQwenImage` (`quant_conv`, `encoder.down_blocks.*`,
    /// `decoder.up_blocks.*`).
    Diffusers,
    /// ComfyUI / Wan2.1 original layout (`conv1`, `conv2`, `encoder.downsamples.*`,
    /// `decoder.upsamples.*`, `*.middle.*`, `*.head.*`).
    ComfyUi,
}

struct WeightLoader {
    tensors: HashMap<String, MxArray>,
    layout: KeyLayout,
    dtype: DType,
    pending_eval: Vec<MxArray>,
}

impl WeightLoader {
    fn new(tensors: HashMap<String, MxArray>) -> Result<Self> {
        let (layout, probe_key) = if tensors.contains_key("quant_conv.weight") {
            (KeyLayout::Diffusers, "quant_conv.weight")
        } else if tensors.contains_key("conv1.weight") {
            (KeyLayout::ComfyUi, "conv1.weight")
        } else {
            return Err(Error::from_reason(
                "Unrecognized Qwen-Image VAE safetensors key layout: expected either \
                 'quant_conv.weight' (Diffusers) or 'conv1.weight' (ComfyUI)",
            ));
        };

        let dtype = tensors
            .get(probe_key)
            .ok_or_else(|| Error::from_reason(format!("Missing probe tensor '{probe_key}'")))?
            .dtype()?;
        if !matches!(dtype, DType::Float32 | DType::Float16 | DType::BFloat16) {
            return Err(Error::from_reason(format!(
                "Unsupported Qwen-Image VAE weight dtype: {:?}",
                dtype
            )));
        }

        let pending_eval = Vec::with_capacity(tensors.len());
        Ok(Self {
            tensors,
            layout,
            dtype,
            pending_eval,
        })
    }

    /// Materialize all transformed VAE weights/biases in a single batched GPU
    /// evaluation pass at load time so the first encode/decode incurs zero
    /// lazy disk-read / slice / transpose stall.
    fn finish_eval(self) -> Result<()> {
        drop(self.tensors);
        if !self.pending_eval.is_empty() {
            let refs: Vec<&MxArray> = self.pending_eval.iter().collect();
            MxArray::eval_arrays_with_context(&refs, "qwen_image_vae_weights")?;
            crate::array::memory::synchronize_checked("qwen_image_vae_weights")?;
        }
        Ok(())
    }

    fn take(&mut self, diffusers_key: &str, comfy_key: &str) -> Result<MxArray> {
        let key = match self.layout {
            KeyLayout::Diffusers => diffusers_key,
            KeyLayout::ComfyUi => comfy_key,
        };
        self.tensors.remove(key).ok_or_else(|| {
            Error::from_reason(format!(
                "Missing VAE weight tensor '{}' (layout={:?})",
                key, self.layout
            ))
        })
    }

    fn load_rms_norm(
        &mut self,
        d_key: &str,
        c_key: &str,
        channels: usize,
    ) -> Result<QwenVaeRmsNorm> {
        let mut gamma = self.take(d_key, c_key)?;
        if gamma.dtype()? != self.dtype {
            gamma = gamma.astype(self.dtype)?;
        }
        let norm = QwenVaeRmsNorm::new(&gamma, channels)?;
        self.pending_eval.push(norm.gamma.clone());
        Ok(norm)
    }

    fn load_causal_conv3d_t1(
        &mut self,
        d_prefix: &str,
        c_prefix: &str,
        padding: (u32, u32),
    ) -> Result<CausalConv3dT1> {
        let w = self.take(&format!("{d_prefix}.weight"), &format!("{c_prefix}.weight"))?;
        let b = self.take(&format!("{d_prefix}.bias"), &format!("{c_prefix}.bias"))?;
        let conv = CausalConv3dT1::from_pytorch_5d(&w, Some(&b), padding, self.dtype)?;
        self.pending_eval.push(conv.weight.clone());
        if let Some(ref bias) = conv.bias {
            self.pending_eval.push(bias.clone());
        }
        Ok(conv)
    }

    fn load_conv2d(
        &mut self,
        d_prefix: &str,
        c_prefix: &str,
        stride: (u32, u32),
        padding: (u32, u32),
    ) -> Result<VaeConv2d> {
        let w = self.take(&format!("{d_prefix}.weight"), &format!("{c_prefix}.weight"))?;
        let b = self.take(&format!("{d_prefix}.bias"), &format!("{c_prefix}.bias"))?;
        let conv = VaeConv2d::from_pytorch_4d(&w, Some(&b), stride, padding, self.dtype)?;
        self.pending_eval.push(conv.weight.clone());
        if let Some(ref bias) = conv.bias {
            self.pending_eval.push(bias.clone());
        }
        Ok(conv)
    }

    /// Load a PyTorch 5D 1×1×1 convolution (`[O, I, 1, 1, 1]`, bias `[O]`) directly as a
    /// pre-transposed [`Linear`] layer (avoiding per-call transpose and 6D patch-conv reshape).
    fn load_conv1x1x1_as_linear(&mut self, d_prefix: &str, c_prefix: &str) -> Result<Linear> {
        let w = self.take(&format!("{d_prefix}.weight"), &format!("{c_prefix}.weight"))?;
        let b = self.take(&format!("{d_prefix}.bias"), &format!("{c_prefix}.bias"))?;
        let shape = w.shape()?;
        if shape.len() != 5 || shape[2] <= 0 || shape[3] != 1 || shape[4] != 1 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "load_conv1x1x1_as_linear({d_prefix}): expected 5D [O, I, kT, 1, 1] weight, got {:?}",
                    shape.as_ref()
                ),
            ));
        }
        let (out_c, in_c, kt) = (shape[0], shape[1], shape[2]);
        let mut w_2d = if kt == 1 {
            w.reshape(&[out_c, in_c])?
        } else {
            w.slice_axis(2, kt - 1, kt)?.reshape(&[out_c, in_c])?
        };
        if w_2d.dtype()? != self.dtype {
            w_2d = w_2d.astype(self.dtype)?;
        }
        let b_shape = b.shape()?;
        if b_shape.len() != 1 || b_shape[0] != out_c {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "load_conv1x1x1_as_linear({d_prefix}): expected bias [{}], got {:?}",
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
        let linear = Linear::from_weights(&w_2d, Some(&b_cast))?;
        self.pending_eval.push(linear.weight_ref().clone());
        self.pending_eval.push(linear.weight_t_ref().clone());
        if let Some(bias) = linear.bias_ref() {
            self.pending_eval.push(bias.clone());
        }
        Ok(linear)
    }

    /// Load a PyTorch 4D 1×1 convolution (`[O, I, 1, 1]`, bias `[O]`) directly as a
    /// pre-transposed [`Linear`] layer.
    fn load_conv1x1_as_linear(&mut self, d_prefix: &str, c_prefix: &str) -> Result<Linear> {
        let w = self.take(&format!("{d_prefix}.weight"), &format!("{c_prefix}.weight"))?;
        let b = self.take(&format!("{d_prefix}.bias"), &format!("{c_prefix}.bias"))?;
        let shape = w.shape()?;
        if shape.len() != 4 || shape[2] != 1 || shape[3] != 1 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "load_conv1x1_as_linear({d_prefix}): expected 4D [O, I, 1, 1] weight, got {:?}",
                    shape.as_ref()
                ),
            ));
        }
        let (out_c, in_c) = (shape[0], shape[1]);
        let mut w_2d = w.reshape(&[out_c, in_c])?;
        if w_2d.dtype()? != self.dtype {
            w_2d = w_2d.astype(self.dtype)?;
        }
        let b_shape = b.shape()?;
        if b_shape.len() != 1 || b_shape[0] != out_c {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "load_conv1x1_as_linear({d_prefix}): expected bias [{}], got {:?}",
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
        let linear = Linear::from_weights(&w_2d, Some(&b_cast))?;
        self.pending_eval.push(linear.weight_ref().clone());
        self.pending_eval.push(linear.weight_t_ref().clone());
        if let Some(bias) = linear.bias_ref() {
            self.pending_eval.push(bias.clone());
        }
        Ok(linear)
    }

    fn load_res_block(
        &mut self,
        d_prefix: &str,
        c_prefix: &str,
        in_ch: usize,
        out_ch: usize,
    ) -> Result<QwenVaeResBlock> {
        let norm1 = self.load_rms_norm(
            &format!("{d_prefix}.norm1.gamma"),
            &format!("{c_prefix}.residual.0.gamma"),
            in_ch,
        )?;
        let conv1 = self.load_causal_conv3d_t1(
            &format!("{d_prefix}.conv1"),
            &format!("{c_prefix}.residual.2"),
            (1, 1),
        )?;
        let norm2 = self.load_rms_norm(
            &format!("{d_prefix}.norm2.gamma"),
            &format!("{c_prefix}.residual.3.gamma"),
            out_ch,
        )?;
        let conv2 = self.load_causal_conv3d_t1(
            &format!("{d_prefix}.conv2"),
            &format!("{c_prefix}.residual.6"),
            (1, 1),
        )?;
        let shortcut = if in_ch != out_ch {
            Some(self.load_conv1x1x1_as_linear(
                &format!("{d_prefix}.conv_shortcut"),
                &format!("{c_prefix}.shortcut"),
            )?)
        } else {
            None
        };
        Ok(QwenVaeResBlock {
            norm1,
            conv1,
            norm2,
            conv2,
            shortcut,
        })
    }

    fn load_attention_block(
        &mut self,
        d_prefix: &str,
        c_prefix: &str,
        channels: usize,
    ) -> Result<QwenVaeAttentionBlock> {
        let norm = self.load_rms_norm(
            &format!("{d_prefix}.norm.gamma"),
            &format!("{c_prefix}.norm.gamma"),
            channels,
        )?;
        let to_qkv = self
            .load_conv1x1_as_linear(&format!("{d_prefix}.to_qkv"), &format!("{c_prefix}.to_qkv"))?;
        let proj =
            self.load_conv1x1_as_linear(&format!("{d_prefix}.proj"), &format!("{c_prefix}.proj"))?;
        Ok(QwenVaeAttentionBlock {
            norm,
            to_qkv,
            proj,
            channels: channels as i64,
        })
    }

    fn load_mid_block(
        &mut self,
        d_prefix: &str,
        c_prefix: &str,
        channels: usize,
    ) -> Result<QwenVaeMidBlock> {
        let res0 = self.load_res_block(
            &format!("{d_prefix}.resnets.0"),
            &format!("{c_prefix}.0"),
            channels,
            channels,
        )?;
        let attn = self.load_attention_block(
            &format!("{d_prefix}.attentions.0"),
            &format!("{c_prefix}.1"),
            channels,
        )?;
        let res1 = self.load_res_block(
            &format!("{d_prefix}.resnets.1"),
            &format!("{c_prefix}.2"),
            channels,
            channels,
        )?;
        Ok(QwenVaeMidBlock { res0, attn, res1 })
    }
}

/// Wan2.1-style 3D Causal VAE (`AutoencoderKLQwenImage`) for Qwen-Image still images (`T = 1`).
pub struct AutoencoderKLQwenImage {
    config: QwenImageVaeConfig,
    dtype: DType,
    encoder: QwenVaeEncoder,
    decoder: QwenVaeDecoder,
    quant_conv: Linear,
    post_quant_conv: Linear,
    /// Per-channel latent mean `[1, 1, 1, z_dim]` in `Float32`.
    latents_mean: MxArray,
    /// Per-channel latent std `[1, 1, 1, z_dim]` in `Float32`.
    latents_std: MxArray,
}

impl AutoencoderKLQwenImage {
    /// Load `AutoencoderKLQwenImage` weights from either a Diffusers or ComfyUI SafeTensors file.
    pub fn from_safetensors<P: AsRef<Path>>(path: P, config: QwenImageVaeConfig) -> Result<Self> {
        Self::validate_config(&config)?;

        let z_dim = config.z_dim as usize;
        let base_dim = config.base_dim as usize;
        let num_res_blocks = config.num_res_blocks;
        let num_stages = config.dim_mult.len();

        let tensors = load_safetensors_lazy(path.as_ref())?;
        let mut loader = WeightLoader::new(tensors)?;
        let dtype = loader.dtype;

        // Quantization / post-quantization 1x1x1 convs (pre-transposed Linear)
        let quant_conv = loader.load_conv1x1x1_as_linear("quant_conv", "conv1")?;
        let post_quant_conv = loader.load_conv1x1x1_as_linear("post_quant_conv", "conv2")?;

        // ---------------- Encoder ----------------
        let mut enc_dims = Vec::with_capacity(num_stages + 1);
        enc_dims.push(base_dim);
        for &m in &config.dim_mult {
            enc_dims.push(base_dim * (m as usize));
        }

        let enc_conv_in =
            loader.load_causal_conv3d_t1("encoder.conv_in", "encoder.conv1", (1, 1))?;
        let mut down_blocks = Vec::new();
        let mut down_idx = 0usize;
        for i in 0..num_stages {
            let mut in_ch = enc_dims[i];
            let out_ch = enc_dims[i + 1];
            for _ in 0..num_res_blocks {
                let d_prefix = format!("encoder.down_blocks.{down_idx}");
                let c_prefix = format!("encoder.downsamples.{down_idx}");
                down_blocks.push(QwenVaeDownBlock::Res(
                    loader.load_res_block(&d_prefix, &c_prefix, in_ch, out_ch)?,
                ));
                in_ch = out_ch;
                down_idx += 1;
            }
            if i + 1 < num_stages {
                let d_prefix = format!("encoder.down_blocks.{down_idx}.resample.1");
                let c_prefix = format!("encoder.downsamples.{down_idx}.resample.1");
                let conv = loader.load_conv2d(&d_prefix, &c_prefix, (2, 2), (0, 0))?;
                down_blocks.push(QwenVaeDownBlock::Downsample(QwenVaeResample::Downsample(
                    conv,
                )));
                down_idx += 1;
            }
        }
        let enc_last_dim = *enc_dims
            .last()
            .ok_or_else(|| Error::from_reason("Encoder dims unexpectedly empty"))?;
        let enc_mid_block =
            loader.load_mid_block("encoder.mid_block", "encoder.middle", enc_last_dim)?;
        let enc_norm_out = loader.load_rms_norm(
            "encoder.norm_out.gamma",
            "encoder.head.0.gamma",
            enc_last_dim,
        )?;
        let enc_conv_out =
            loader.load_causal_conv3d_t1("encoder.conv_out", "encoder.head.2", (1, 1))?;

        let encoder = QwenVaeEncoder {
            conv_in: enc_conv_in,
            down_blocks,
            mid_block: enc_mid_block,
            norm_out: enc_norm_out,
            conv_out: enc_conv_out,
        };

        // ---------------- Decoder ----------------
        let mut dec_dims = Vec::with_capacity(num_stages + 1);
        let top_mult = *config
            .dim_mult
            .last()
            .ok_or_else(|| Error::from_reason("dim_mult unexpectedly empty"))?
            as usize;
        dec_dims.push(base_dim * top_mult);
        for &m in config.dim_mult.iter().rev() {
            dec_dims.push(base_dim * (m as usize));
        }

        let dec_conv_in =
            loader.load_causal_conv3d_t1("decoder.conv_in", "decoder.conv1", (1, 1))?;
        let dec_mid_block =
            loader.load_mid_block("decoder.mid_block", "decoder.middle", dec_dims[0])?;

        let mut up_blocks = Vec::with_capacity(num_stages);
        let mut comfy_up_idx = 0usize;
        for i in 0..num_stages {
            // Each upsampler halves the channel count (`out_dim -> out_dim / 2`),
            // so stage `i > 0` receives `dec_dims[i] / 2` input channels.
            let mut in_ch = if i > 0 { dec_dims[i] / 2 } else { dec_dims[i] };
            let out_ch = dec_dims[i + 1];

            let mut resnets = Vec::with_capacity(num_res_blocks + 1);
            for r in 0..=num_res_blocks {
                let d_prefix = format!("decoder.up_blocks.{i}.resnets.{r}");
                let c_prefix = format!("decoder.upsamples.{comfy_up_idx}");
                resnets.push(loader.load_res_block(&d_prefix, &c_prefix, in_ch, out_ch)?);
                in_ch = out_ch;
                comfy_up_idx += 1;
            }

            let upsampler = if i + 1 < num_stages {
                let d_prefix = format!("decoder.up_blocks.{i}.upsamplers.0.resample.1");
                let c_prefix = format!("decoder.upsamples.{comfy_up_idx}.resample.1");
                let conv = loader.load_conv2d(&d_prefix, &c_prefix, (1, 1), (1, 1))?;
                comfy_up_idx += 1;
                let resample = QwenVaeResample::upsample(conv)?;
                if let QwenVaeResample::Upsample {
                    w_phases: Some(ref wp),
                    ..
                } = resample
                {
                    loader.pending_eval.push(wp.clone());
                }
                Some(resample)
            } else {
                None
            };

            up_blocks.push(QwenVaeUpStage { resnets, upsampler });
        }

        let dec_last_dim = *dec_dims
            .last()
            .ok_or_else(|| Error::from_reason("Decoder dims unexpectedly empty"))?;
        let dec_norm_out = loader.load_rms_norm(
            "decoder.norm_out.gamma",
            "decoder.head.0.gamma",
            dec_last_dim,
        )?;
        let dec_conv_out =
            loader.load_causal_conv3d_t1("decoder.conv_out", "decoder.head.2", (1, 1))?;

        let decoder = QwenVaeDecoder {
            conv_in: dec_conv_in,
            mid_block: dec_mid_block,
            up_blocks,
            norm_out: dec_norm_out,
            conv_out: dec_conv_out,
        };

        loader.finish_eval()?;

        let latents_mean = MxArray::from_float32(&config.latents_mean, &[1, 1, 1, z_dim as i64])?;
        let latents_std = MxArray::from_float32(&config.latents_std, &[1, 1, 1, z_dim as i64])?;

        Ok(Self {
            config,
            dtype,
            encoder,
            decoder,
            quant_conv,
            post_quant_conv,
            latents_mean,
            latents_std,
        })
    }

    fn validate_config(config: &QwenImageVaeConfig) -> Result<()> {
        if config.z_dim <= 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImageVaeConfig: z_dim must be > 0, got {}",
                    config.z_dim
                ),
            ));
        }
        if config.base_dim <= 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImageVaeConfig: base_dim must be > 0, got {}",
                    config.base_dim
                ),
            ));
        }
        if config.dim_mult.is_empty() || config.dim_mult.iter().any(|&m| m <= 0) {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImageVaeConfig: dim_mult must be non-empty positive integers, got {:?}",
                    config.dim_mult
                ),
            ));
        }
        if config.num_res_blocks == 0 {
            return Err(Error::new(
                Status::InvalidArg,
                "QwenImageVaeConfig: num_res_blocks must be > 0",
            ));
        }
        let z_dim = config.z_dim as usize;
        if config.latents_mean.len() != z_dim {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImageVaeConfig: latents_mean length ({}) must match z_dim ({})",
                    config.latents_mean.len(),
                    z_dim
                ),
            ));
        }
        if config.latents_std.len() != z_dim {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImageVaeConfig: latents_std length ({}) must match z_dim ({})",
                    config.latents_std.len(),
                    z_dim
                ),
            ));
        }
        if config
            .latents_std
            .iter()
            .any(|&s| !s.is_finite() || s == 0.0)
        {
            return Err(Error::new(
                Status::InvalidArg,
                "QwenImageVaeConfig: latents_std entries must be finite and non-zero",
            ));
        }
        Ok(())
    }

    /// Return the VAE configuration.
    pub fn config(&self) -> &QwenImageVaeConfig {
        &self.config
    }

    /// Return the weight compute dtype (typically `DType::BFloat16` or `DType::Float32`).
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Encode an NHWC image `[B, H, W, 3]` in `[-1.0, 1.0]` to **unnormalized** deterministic
    /// mode latents `[B, H/8, W/8, z_dim]` (`mean = quant_conv(encoder(x))[..., :z_dim]`).
    pub fn encode_unnormalized(&self, image_nhwc: &MxArray) -> Result<MxArray> {
        let shape = image_nhwc.shape()?;
        if shape.len() != 4 || shape[3] != 3 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "AutoencoderKLQwenImage::encode: expected 4D NHWC [B, H, W, 3], got {:?}",
                    shape.as_ref()
                ),
            ));
        }
        let factor = 1i64 << (self.config.dim_mult.len().saturating_sub(1));
        let (h, w) = (shape[1], shape[2]);
        if h <= 0 || w <= 0 || h % factor != 0 || w % factor != 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "AutoencoderKLQwenImage::encode: height ({}) and width ({}) must be positive multiples of {}",
                    h, w, factor
                ),
            ));
        }

        let x = if image_nhwc.dtype()? != self.dtype {
            image_nhwc.astype(self.dtype)?
        } else {
            image_nhwc.clone()
        };

        let h = self.encoder.forward(&x)?;
        let moments = self.quant_conv.forward(&h)?;
        // First `z_dim` channels are the posterior mean (`DiagonalGaussianDistribution::mode()`).
        moments.slice_axis(3, 0, self.config.z_dim as i64)
    }

    /// Encode an NHWC image `[B, H, W, 3]` in `[-1.0, 1.0]` to **normalized** latents
    /// `[B, H/8, W/8, z_dim]` in `Float32`: `(mean - latents_mean) / latents_std`.
    pub fn encode(&self, image_nhwc: &MxArray) -> Result<MxArray> {
        let mean = self.encode_unnormalized(image_nhwc)?;
        let mean_f32 = if mean.dtype()? != DType::Float32 {
            mean.astype(DType::Float32)?
        } else {
            mean
        };
        mean_f32.sub(&self.latents_mean)?.div(&self.latents_std)
    }

    /// Decode **unnormalized** NHWC latents `[B, H_lat, W_lat, z_dim]` to an image
    /// `[B, H_lat*8, W_lat*8, 3]` clipped to `[-1.0, 1.0]`.
    pub fn decode_unnormalized(&self, latents_nhwc: &MxArray) -> Result<MxArray> {
        let shape = latents_nhwc.shape()?;
        let z_dim = self.config.z_dim as i64;
        if shape.len() != 4 || shape[3] != z_dim {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "AutoencoderKLQwenImage::decode: expected 4D NHWC [B, H_lat, W_lat, {}], got {:?}",
                    z_dim,
                    shape.as_ref()
                ),
            ));
        }
        if shape[1] <= 0 || shape[2] <= 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "AutoencoderKLQwenImage::decode: spatial dims must be > 0, got {}x{}",
                    shape[1], shape[2]
                ),
            ));
        }

        let z = if latents_nhwc.dtype()? != self.dtype {
            latents_nhwc.astype(self.dtype)?
        } else {
            latents_nhwc.clone()
        };

        let z = self.post_quant_conv.forward(&z)?;
        self.decoder.forward(&z, true)
    }

    /// Decode **normalized** NHWC latents `[B, H_lat, W_lat, z_dim]` to an image
    /// `[B, H_lat*8, W_lat*8, 3]` clipped to `[-1.0, 1.0]`.
    ///
    /// Denormalizes via `latents * latents_std + latents_mean` in `Float32`, then runs
    /// `post_quant_conv` and the decoder in the VAE's weight dtype.
    pub fn decode(&self, latents_nhwc: &MxArray) -> Result<MxArray> {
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

/// Pack NHWC latents `[B, H_lat, W_lat, C]` (with even `H_lat, W_lat`) into DiT patch tokens
/// `[B, (H_lat / 2) * (W_lat / 2), C * 4]`.
///
/// Exact match to `diffusers` `QwenImagePipeline._pack_latents` on NCHW `[B, C, H_lat, W_lat]`:
/// for each spatial patch `(py, px)` and sub-pixel `(ry, rx) in {0, 1}^2`, feature index is
/// `c * 4 + ry * 2 + rx` (`[B, H_lat/2, W_lat/2, C, 2, 2]`).
pub fn pack_latents_nhwc(latents_nhwc: &MxArray) -> Result<MxArray> {
    let shape = latents_nhwc.shape()?;
    if shape.len() != 4 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "pack_latents_nhwc: expected 4D [B, H_lat, W_lat, C], got {:?}",
                shape.as_ref()
            ),
        ));
    }
    let (b, h_lat, w_lat, c) = (shape[0], shape[1], shape[2], shape[3]);
    if h_lat <= 0 || w_lat <= 0 || h_lat % 2 != 0 || w_lat % 2 != 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "pack_latents_nhwc: H_lat ({}) and W_lat ({}) must be positive even integers",
                h_lat, w_lat
            ),
        ));
    }
    let ph = h_lat / 2;
    let pw = w_lat / 2;
    latents_nhwc
        .reshape(&[b, ph, 2, pw, 2, c])?
        .transpose(Some(&[0, 1, 3, 5, 2, 4]))?
        .reshape(&[b, ph * pw, c * 4])
}

/// Unpack DiT patch tokens `[B, (H_lat / 2) * (W_lat / 2), C * 4]` back to NHWC VAE latents
/// `[B, H_lat, W_lat, C]`, where `H_lat = 2 * (height_px / 16)` and `W_lat = 2 * (width_px / 16)`.
///
/// Exact inverse of [`pack_latents_nhwc`].
pub fn unpack_latents_nhwc(packed: &MxArray, height_px: usize, width_px: usize) -> Result<MxArray> {
    let shape = packed.shape()?;
    if shape.len() != 3 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "unpack_latents_nhwc: expected 3D [B, seq_len, C*4], got {:?}",
                shape.as_ref()
            ),
        ));
    }
    if height_px == 0
        || width_px == 0
        || !height_px.is_multiple_of(16)
        || !width_px.is_multiple_of(16)
    {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "unpack_latents_nhwc: height_px ({}) and width_px ({}) must be positive multiples of 16",
                height_px, width_px
            ),
        ));
    }
    let (b, seq_len, c_packed) = (shape[0], shape[1], shape[2]);
    if c_packed <= 0 || c_packed % 4 != 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "unpack_latents_nhwc: packed channel dim ({}) must be a positive multiple of 4",
                c_packed
            ),
        ));
    }
    let h_lat = (2 * (height_px / 16)) as i64;
    let w_lat = (2 * (width_px / 16)) as i64;
    let ph = h_lat / 2;
    let pw = w_lat / 2;
    let expected_seq = ph * pw;
    if seq_len != expected_seq {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "unpack_latents_nhwc: seq_len ({}) does not match (H_lat/2)*(W_lat/2) = {}*{} = {}",
                seq_len, ph, pw, expected_seq
            ),
        ));
    }
    let c = c_packed / 4;
    packed
        .reshape(&[b, ph, pw, c, 2, 2])?
        .transpose(Some(&[0, 1, 4, 2, 5, 3]))?
        .reshape(&[b, h_lat, w_lat, c])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pack_unpack_roundtrip() {
        let batch = 2usize;
        let h_lat = 8usize;
        let w_lat = 10usize;
        let channels = 16usize;

        // Unique value encoding (b, y, x, c) so any transposition bug is caught immediately.
        let mut nhwc_data = vec![0.0f32; batch * h_lat * w_lat * channels];
        for b in 0..batch {
            for y in 0..h_lat {
                for x in 0..w_lat {
                    for c in 0..channels {
                        let idx = ((b * h_lat + y) * w_lat + x) * channels + c;
                        nhwc_data[idx] = (b * 100_000 + y * 1_000 + x * 100 + c) as f32;
                    }
                }
            }
        }

        let latents = MxArray::from_float32(
            &nhwc_data,
            &[batch as i64, h_lat as i64, w_lat as i64, channels as i64],
        )
        .unwrap();

        let packed = pack_latents_nhwc(&latents).unwrap();
        let ph = h_lat / 2;
        let pw = w_lat / 2;
        assert_eq!(
            packed.shape().unwrap().as_ref(),
            &[batch as i64, (ph * pw) as i64, (channels * 4) as i64]
        );

        // Verify exact match against diffusers NCHW formula:
        // [B, C, ph, 2, pw, 2] -> permute(0, 2, 4, 1, 3, 5) -> [B, ph * pw, C * 4]
        let packed_vals = packed.to_float32_vec().unwrap();
        for b in 0..batch {
            for py in 0..ph {
                for px in 0..pw {
                    let token = py * pw + px;
                    for c in 0..channels {
                        for ry in 0..2 {
                            for rx in 0..2 {
                                let feat = c * 4 + ry * 2 + rx;
                                let packed_idx = (b * (ph * pw) + token) * (channels * 4) + feat;
                                let y = py * 2 + ry;
                                let x = px * 2 + rx;
                                let expected = (b * 100_000 + y * 1_000 + x * 100 + c) as f32;
                                assert_eq!(
                                    packed_vals[packed_idx], expected,
                                    "layout mismatch at (b={}, py={}, px={}, c={}, ry={}, rx={})",
                                    b, py, px, c, ry, rx
                                );
                            }
                        }
                    }
                }
            }
        }

        let unpacked = unpack_latents_nhwc(&packed, h_lat * 8, w_lat * 8).unwrap();
        assert_eq!(
            unpacked.shape().unwrap().as_ref(),
            &[batch as i64, h_lat as i64, w_lat as i64, channels as i64]
        );
        let unpacked_vals = unpacked.to_float32_vec().unwrap();
        assert_eq!(unpacked_vals, nhwc_data);
    }

    #[test]
    fn test_rms_norm_matches_l2_normalize_formula() {
        let gamma_vals = [0.5f32, 1.25, -0.75, 2.0];
        let gamma = MxArray::from_float32(&gamma_vals, &[4, 1, 1, 1]).unwrap();
        let norm = QwenVaeRmsNorm::new(&gamma, 4).unwrap();

        // Include both non-zero vectors and an all-zero vector (tests eps=1e-12 stability).
        let x_vals = [
            3.0f32, 4.0, 0.0, 0.0, // norm = 5.0
            0.0, 0.0, 0.0, 0.0, // norm = 0.0 -> clamped to 1e-12
            -1.0, 2.0, -2.0, 4.0, // norm = 5.0
        ];
        let x = MxArray::from_float32(&x_vals, &[1, 1, 3, 4]).unwrap();
        let y = norm.forward(&x).unwrap();
        assert_eq!(y.shape().unwrap().as_ref(), &[1, 1, 3, 4]);
        let y_vals = y.to_float32_vec().unwrap();

        let scale = (4.0f64).sqrt() as f32;
        for px in 0..3 {
            let base = px * 4;
            let l2 = (0..4)
                .map(|c| x_vals[base + c] * x_vals[base + c])
                .sum::<f32>()
                .sqrt()
                .max(1e-12);
            for c in 0..4 {
                let expected = (x_vals[base + c] / l2) * scale * gamma_vals[c];
                let got = y_vals[base + c];
                assert!(
                    got.is_finite() && (got - expected).abs() < 1e-5,
                    "mismatch at px={}, c={}: got {}, expected {}",
                    px,
                    c,
                    got,
                    expected
                );
            }
        }
    }

    #[test]
    fn test_downsample_pad_preserves_bf16() {
        let x = MxArray::ones(&[1, 4, 4, 8], Some(DType::BFloat16)).unwrap();
        let padded = x.pad(&[0, 0, 0, 1, 0, 1, 0, 0], 0.0).unwrap();
        assert_eq!(padded.dtype().unwrap(), DType::BFloat16);
        assert_eq!(padded.shape().unwrap().as_ref(), &[1, 5, 5, 8]);

        let weight = MxArray::ones(&[8, 8, 3, 3], Some(DType::BFloat16)).unwrap();
        let conv =
            VaeConv2d::from_pytorch_4d(&weight, None, (2, 2), (0, 0), DType::BFloat16).unwrap();
        let ds = QwenVaeResample::Downsample(conv);
        let out = ds.forward(&x).unwrap();
        assert_eq!(out.dtype().unwrap(), DType::BFloat16);
        assert_eq!(out.shape().unwrap().as_ref(), &[1, 2, 2, 8]);
    }

    #[test]
    fn test_upsample2x_nax_and_conv_out_clamped_unit_match_reference() {
        // 1. QwenVaeResample::upsample (fused 4-phase NAX on Apple10+, fallback elsewhere)
        for &(h, w, c_in, c_out) in &[(7i64, 9i64, 192i64, 96i64), (1, 1, 64, 32)] {
            let x = MxArray::random_normal_seeded(
                &[1, h, w, c_in],
                0.0,
                0.35,
                Some(DType::BFloat16),
                1101 + h as u64,
            )
            .unwrap();
            let weight_oihw = MxArray::random_normal_seeded(
                &[c_out, c_in, 3, 3],
                0.0,
                0.06,
                Some(DType::BFloat16),
                1201 + h as u64,
            )
            .unwrap();
            let bias = MxArray::random_normal_seeded(
                &[c_out],
                0.0,
                0.2,
                Some(DType::BFloat16),
                1301 + h as u64,
            )
            .unwrap();

            let conv = VaeConv2d::from_pytorch_4d(
                &weight_oihw,
                Some(&bias),
                (1, 1),
                (1, 1),
                DType::BFloat16,
            )
            .unwrap();
            let weight_ohwi = conv.weight.clone();
            let resample = QwenVaeResample::upsample(conv).unwrap();
            let got = resample.forward(&x).unwrap();

            let up = x
                .reshape(&[1, h, 1, w, 1, c_in])
                .unwrap()
                .broadcast_to(&[1, h, 2, w, 2, c_in])
                .unwrap()
                .reshape(&[1, 2 * h, 2 * w, c_in])
                .unwrap();
            let expected =
                conv2d_forward(&up, &weight_ohwi, Some(&bias), (1, 1), (1, 1), (1, 1), 1).unwrap();

            assert_eq!(got.shape().unwrap().as_ref(), &[1, 2 * h, 2 * w, c_out]);
            assert_eq!(got.dtype().unwrap(), DType::BFloat16);
            let got_v = got
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let ref_v = expected
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let max_diff = got_v
                .iter()
                .zip(ref_v.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 0.05,
                "upsample2x ({h}x{w}, {c_in}->{c_out}) mismatch: max_diff={max_diff}"
            );
        }

        // 2. CausalConv3dT1::forward_clamped_unit (96->3 + clamp(-1, 1))
        {
            let (h, w, c_in, c_out) = (13i64, 35i64, 96i64, 3i64);
            let x = MxArray::random_normal_seeded(
                &[1, h, w, c_in],
                0.0,
                0.5,
                Some(DType::BFloat16),
                1401,
            )
            .unwrap();
            let w5d = MxArray::random_normal_seeded(
                &[c_out, c_in, 3, 3, 3],
                0.0,
                0.06,
                Some(DType::BFloat16),
                1402,
            )
            .unwrap();
            let bias = MxArray::from_float32(&[-1.2, 0.25, 1.3], &[c_out])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let conv = CausalConv3dT1::from_pytorch_5d(&w5d, Some(&bias), (1, 1), DType::BFloat16)
                .unwrap();
            let got = conv.forward_clamped_unit(&x).unwrap();
            let expected = conv
                .forward(&x)
                .unwrap()
                .clip(Some(-1.0), Some(1.0))
                .unwrap();

            assert_eq!(got.shape().unwrap().as_ref(), &[1, h, w, c_out]);
            assert_eq!(got.dtype().unwrap(), DType::BFloat16);
            let got_v = got
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let ref_v = expected
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let max_diff = got_v
                .iter()
                .zip(ref_v.iter())
                .map(|(a, b)| {
                    assert!(
                        (-1.0..=1.0).contains(a),
                        "forward_clamped_unit output outside [-1, 1]: {a}"
                    );
                    (a - b).abs()
                })
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 0.05,
                "forward_clamped_unit (96->3) mismatch: max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn test_vae_load_and_roundtrip_real_weights() {
        let vae_dir = Path::new(r"D:\mlx-node\models\qwen-image-shared\vae");
        let diffusers_path = vae_dir.join("diffusion_pytorch_model.safetensors");
        let comfy_path = vae_dir.join("qwen_image_vae.safetensors");
        if !diffusers_path.exists() || !comfy_path.exists() {
            eprintln!(
                "skipping test_vae_load_and_roundtrip_real_weights: weights not found in {}",
                vae_dir.display()
            );
            return;
        }

        let config_path = vae_dir.join("config.json");
        let config = if config_path.exists() {
            QwenImageVaeConfig::from_json_file(&config_path).unwrap()
        } else {
            QwenImageVaeConfig::default()
        };

        let vae_diffusers =
            AutoencoderKLQwenImage::from_safetensors(&diffusers_path, config.clone()).unwrap();
        let vae_comfy = AutoencoderKLQwenImage::from_safetensors(&comfy_path, config).unwrap();

        // Synthetic 64x64 RGB image in [-1.0, 1.0] with smooth gradients
        let h = 64usize;
        let w = 64usize;
        let mut img_data = vec![0.0f32; h * w * 3];
        for y in 0..h {
            let fy = (y as f32) / ((h - 1) as f32) * 2.0 - 1.0;
            for x in 0..w {
                let fx = (x as f32) / ((w - 1) as f32) * 2.0 - 1.0;
                let base = (y * w + x) * 3;
                img_data[base] = (fx * 1.5).sin() * 0.8;
                img_data[base + 1] = (fy * 1.5).cos() * 0.8;
                img_data[base + 2] = (fx * fy) * 0.7;
            }
        }
        let img = MxArray::from_float32(&img_data, &[1, h as i64, w as i64, 3]).unwrap();

        let lat_diffusers = vae_diffusers.encode(&img).unwrap();
        let lat_comfy = vae_comfy.encode(&img).unwrap();
        assert_eq!(lat_diffusers.shape().unwrap().as_ref(), &[1, 8, 8, 16]);
        assert_eq!(lat_comfy.shape().unwrap().as_ref(), &[1, 8, 8, 16]);

        let vals_d = lat_diffusers.to_float32_vec().unwrap();
        let vals_c = lat_comfy.to_float32_vec().unwrap();
        assert_eq!(vals_d.len(), vals_c.len());

        let mut max_diff = 0.0f32;
        for (&a, &b) in vals_d.iter().zip(vals_c.iter()) {
            assert!(a.is_finite() && b.is_finite(), "non-finite latent value");
            max_diff = max_diff.max((a - b).abs());
        }
        assert!(
            max_diff < 1e-4,
            "Diffusers vs ComfyUI VAE latent mismatch: max_diff={}",
            max_diff
        );

        // Verify pack -> unpack roundtrip on real encoded latents
        let packed = pack_latents_nhwc(&lat_diffusers).unwrap();
        assert_eq!(packed.shape().unwrap().as_ref(), &[1, 16, 64]);
        let unpacked = unpack_latents_nhwc(&packed, h, w).unwrap();
        assert_eq!(unpacked.shape().unwrap().as_ref(), &[1, 8, 8, 16]);

        // Decode back to 64x64x3 and verify finite values in [-1, 1] + reasonable reconstruction
        let recon = vae_diffusers.decode(&unpacked).unwrap();
        assert_eq!(recon.shape().unwrap().as_ref(), &[1, h as i64, w as i64, 3]);
        let recon_vals = recon.to_float32_vec().unwrap();
        assert_eq!(recon_vals.len(), img_data.len());

        let mut sum_abs_err = 0.0f64;
        for (&orig, &rec) in img_data.iter().zip(recon_vals.iter()) {
            assert!(
                rec.is_finite() && (-1.0001..=1.0001).contains(&rec),
                "reconstructed pixel out of [-1, 1]: {}",
                rec
            );
            sum_abs_err += (orig as f64 - rec as f64).abs();
        }
        let mae = sum_abs_err / (img_data.len() as f64);
        assert!(
            mae < 0.25,
            "VAE reconstruction MAE too large for smooth synthetic image: mae={:.4}",
            mae
        );
    }
}
