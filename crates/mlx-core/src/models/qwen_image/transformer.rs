//! Qwen-Image 2D Dual-Stream MMDiT Transformer (`QwenImageTransformer2DModel`).
//!
//! Implements the 60-block 20.4B double-stream diffusion transformer shared by:
//! - `Qwen-Image-2512` (text-to-image, `zero_cond_t = false`)
//! - `Qwen-Image-Edit-2511` (multi-image editing, `zero_cond_t = true` for reference tokens)
//! - LightX2V Lightning 4-step / 8-step LoRAs via dynamic [`LoraLinear`] attachment
//!
//! Weights load via [`crate::utils::gguf_import::read_gguf_tensors_consuming`] with
//! parallel aligned window reads, GPU K-quant / affine repacking straight into
//! device memory, batched dtype/bias finalization, and backend-aware K-quant tiling
//! (`Tiled64` on CUDA and Metal NAX; `RowMajor` on non-NAX Apple Silicon so
//! `portable_kquant_matmul` fires on large image-token GEMMs).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;

use mlx_sys as sys;
use napi::bindgen_prelude::*;
use tracing::info;

use crate::accelerator::{HostGpuBackend, caps, cuda_ops_available, metal_ops_available};
use crate::array::{DType, MxArray, clear_cache, scaled_dot_product_attention};
use crate::cold_tier::ShardIdentity;
use crate::models::quant_dispatch::{kquant_mode_tiled_enabled, kquant_tileable};
use crate::models::quantized_linear::{
    DEFAULT_QUANT_MODE, KQuantLayout, LinearProj, MXFP4_BITS, MXFP4_GROUP_SIZE, MXFP4_MODE,
    MXFP8_BITS, MXFP8_GROUP_SIZE, MXFP8_MODE, NVFP4_BITS, NVFP4_GROUP_SIZE, NVFP4_MODE,
    PerLayerMode, QuantizedLinear, SplashTiled64Q8Linear, splash_q8_int8_prefill_available,
    splash_q8_int8_prefill_caps, try_build_kquant_quantized_linear, try_prepare_splash_q8_int8,
};
use crate::nn::{Activations, Linear, RMSNorm, layer_norm_no_affine};
use crate::utils::gguf::{
    GgufFile, GgufTensorInfo, GgufTensorType, parse_gguf_reader, source_file_identity_digest,
    symmetric_zero_point,
};
use crate::utils::gguf_gpu::CudaDeviceBudget;
use crate::utils::gguf_import::{
    ImportProbe, ReadConfig, RepackBackend, read_gguf_tensors_consuming,
};
use crate::utils::gguf_plan::{ImportPlan, OutputRole};
use crate::utils::gguf_read::{PageCacheMode, open_file};
use crate::utils::gguf_source::{GgufFileHandle, GgufFileIdentity, check_tensor_bounds};

use super::config::QwenImageTransformerConfig;
use super::lora::{LoraCollection, LoraLinear, LoraWeights, try_int8_lora_down_nax};
use super::rope::{QwenEmbedRope, QwenRopeEmbeddings, apply_qwen_rope_5d};

/// Epsilon for RMSNorm (`txt_norm`, `norm_q`, `norm_k`, `norm_added_q`, `norm_added_k`)
/// and elementwise-affine-free LayerNorm (`img_norm1/2`, `txt_norm1/2`, `norm_out`).
const NORM_EPS: f32 = 1e-6;
const NORM_EPS_F64: f64 = 1e-6;

/// RoPE base frequency used by Qwen-Image.
const ROPE_THETA: f64 = 10000.0;

/// Timestep sinusoidal embedding dimensionality (matches `Timesteps(num_channels=256)`).
const TIMESTEP_EMBED_DIM: usize = 256;

/// Timestep scaling factor applied to `sigma in [0.0, 1.0]` inside `QwenTimestepProjEmbeddings`.
const TIMESTEP_SCALE: f64 = 1000.0;

/// Sinusoidal frequency period (`max_period = 10000`).
const TIMESTEP_MAX_PERIOD: f64 = 10000.0;

/// Sentinel tensor present in Qwen-Image-Edit-2511 GGUF files to indicate `zero_cond_t = true`.
const ZERO_COND_T_SENTINEL: &str = "__index_timestep_zero__";

/// Asynchronously flush `(img, txt)` every N transformer blocks so the CPU graph builder
/// stays ahead of the GPU without stalling across 60 layers of a 20.4B DiT.
const EVAL_BLOCK_INTERVAL: usize = 6;

/// Maximum lazy output bytes per batched eval chunk during GGUF finalization (512 MiB).
const LOAD_EVAL_BATCH_BYTES: usize = 512 << 20;

/// Promoted CUDA byte threshold before clearing MLX's host buffer cache during GGUF load (256 MiB).
const CUDA_PROMOTE_FLUSH_BYTES: usize = 256 << 20;

/// Six AdaLN modulation vectors `(shift1, scale1, gate1, shift2, scale2, gate2)`
/// unpacked from a `[1, 6 * inner_dim]` modulation projection, each shaped `[1, 1, inner_dim]`.
///
/// When `scale_plus_one == true` (Metal AOT path), `scale1`/`scale2` hold raw modulation scales
/// without `add_scalar(1.0)` (eliminating 240 dispatches/step) and the Metal `ln_mod` /
/// `gated_add_ln_mod` kernels add `+ 1.0` in-register. When `false` (non-Metal backends),
/// `+ 1.0` is pre-added once during [`split_mod6`].
#[derive(Clone)]
struct Mod6Params {
    shift1: MxArray,
    scale1: MxArray,
    gate1: MxArray,
    shift2: MxArray,
    scale2: MxArray,
    gate2: MxArray,
    scale_plus_one: bool,
}

/// Borrowed `(scale, shift)` AdaLN modulation pair.
#[derive(Clone, Copy)]
struct ModPair<'a> {
    scale: &'a MxArray,
    shift: &'a MxArray,
    scale_plus_one: bool,
}

/// Optional next-stage image modulation parameters (for next block's pre-attention
/// or the final output-head `norm_out`), with optional `zero_cond_t` (`t = 0`) pair.
#[derive(Clone, Copy)]
struct NextImgMod<'a> {
    mod_t: ModPair<'a>,
    mod_0: Option<ModPair<'a>>,
}

/// Execution mode for a transformer block's attention and tail streams.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockTailMode {
    /// Intermediate block: compute full image & text outputs (including `h_out`).
    Full,
    /// Final block returning all image tokens: skip dead text post-attn/MLP and omit the
    /// unused `h_out` buffer on the final `gated_add_ln_mod` (emitting only `norm_out`).
    LastFullImg,
    /// Final block returning only `[0..target_len]` target image tokens: skip `add_q_proj`,
    /// trim `to_q` / SDPA queries / `to_out` / `img_mlp` / `norm_out` to `target_len`,
    /// skip dead text post-attn/MLP, and omit the unused `h_out` buffer.
    LastTargetOnly,
}

/// Emission policy for fused LayerNorm + AdaLN modulation stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ModEmitMode {
    /// Emit BF16 modulated activations only (no downstream Splash Tiled64 Q8 consumer).
    Bf16Only,
    /// Emit BOTH BF16 and Splash Tiled64 INT8 `(xq, x_sa)` in one fused pass.
    Bf16AndI8,
    /// Emit Splash Tiled64 INT8 `(xq, x_sa)` ONLY, skipping BF16 allocation/write.
    I8Only,
}

/// Pre-modulated stream activation carrying optional BF16 `m` and/or pre-quantized
/// Splash Tiled64 INT8 `(xq, x_sa, rows, out_ndim)` emitted by a fused `*_ln_mod_i8` pass.
struct ModulatedAct {
    m: Option<MxArray>,
    q8: Option<(MxArray, MxArray, i32, i32)>,
}

impl ModulatedAct {
    #[inline]
    fn from_bf16(m: MxArray) -> Self {
        Self {
            m: Some(m),
            q8: None,
        }
    }

    #[inline]
    fn push_eval_refs<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        if let Some(ref m) = self.m {
            out.push(m);
        }
        if let Some((ref xq, ref x_sa, _, _)) = self.q8 {
            out.push(xq);
            out.push(x_sa);
        }
    }
}

/// Outputs produced by a single [`QwenImageTransformerBlock::forward_pre_modulated`] call.
struct BlockStepOutputs {
    img: Option<MxArray>,
    next_img_m1: Option<ModulatedAct>,
    txt: Option<MxArray>,
    next_txt_m1: Option<ModulatedAct>,
}

impl Mod6Params {
    #[inline]
    fn m1(&self) -> ModPair<'_> {
        ModPair {
            scale: &self.scale1,
            shift: &self.shift1,
            scale_plus_one: self.scale_plus_one,
        }
    }

    #[inline]
    fn m2(&self) -> ModPair<'_> {
        ModPair {
            scale: &self.scale2,
            shift: &self.shift2,
            scale_plus_one: self.scale_plus_one,
        }
    }
}

fn split_mod6(mod_params: &MxArray, inner_dim: i64) -> Result<Mod6Params> {
    let chunks = mod_params.split(6, Some(-1))?;
    if chunks.len() != 6 {
        return Err(Error::from_reason(format!(
            "Expected 6 AdaLN modulation chunks, got {}",
            chunks.len()
        )));
    }
    let batch = mod_params.shape_at(0)?;
    let target_shape = [batch, 1, inner_dim];
    let scale_plus_one = metal_ops_available();
    let scale1_raw = chunks[1].reshape(&target_shape)?;
    let scale2_raw = chunks[4].reshape(&target_shape)?;
    let (scale1, scale2) = if scale_plus_one {
        (scale1_raw, scale2_raw)
    } else {
        (scale1_raw.add_scalar(1.0)?, scale2_raw.add_scalar(1.0)?)
    };
    Ok(Mod6Params {
        shift1: chunks[0].reshape(&target_shape)?,
        scale1,
        gate1: chunks[2].reshape(&target_shape)?,
        shift2: chunks[3].reshape(&target_shape)?,
        scale2,
        gate2: chunks[5].reshape(&target_shape)?,
        scale_plus_one,
    })
}

/// Cached `t = 0.0` image AdaLN modulation parameters (`Mod6Params`) for all blocks,
/// keyed by the compute `DType` in which they were materialized.
///
/// In `Qwen-Image-Edit-2511` (`zero_cond_t = true`), conditioning image tokens always
/// use `t = 0.0`, which depends only on the weights and attached LoRA. Caching the
/// 60 × 6 × 3072 vectors (~2.2 MiB in BF16) eliminates 3.4B weight reads per pass.
struct ImgMod0Cache {
    dtype: DType,
    mods: Vec<Mod6Params>,
}

/// Precomputed per-denoising-step tensors shared across both conditional and unconditional
/// (CFG) passes of [`QwenImageTransformer::forward_prepared`].
///
/// Computing `img_in`, timestep embeddings, all 60 blocks' AdaLN modulations (`txt_mod`
/// and `img_mod` for `t`), and `norm_out` scale/shift once per step eliminates 50% of all
/// `M = 1` AdaLN weight reads (~6.8B weights/step) during CFG inference.
pub struct StepSharedContext {
    img_in_hidden: MxArray,
    #[allow(dead_code)]
    temb_t_silu: MxArray,
    block_txt_mods: Vec<Mod6Params>,
    block_img_mods_t: Vec<Mod6Params>,
    norm_out_scale: MxArray,
    norm_out_shift: MxArray,
    norm_out_scale_plus_one: bool,
    batch: i64,
    s_img: i64,
    compute_dtype: DType,
}

/// Apply standard AdaLN modulation: `normed * scale_plus_1 + shift`.
#[inline]
fn modulate_stream(normed: &MxArray, shift: &MxArray, scale_plus_1: &MxArray) -> Result<MxArray> {
    normed.mul(scale_plus_1)?.add(shift)
}

/// Apply AdaLN modulation to the image stream, optionally modulating conditioning tokens
/// `[target_len..total_len]` with `t = 0` parameters (`zero_cond_t` for Edit-2511).
fn modulate_img(
    normed: &MxArray,
    shift_t: &MxArray,
    scale_t_plus_1: &MxArray,
    mod_0: Option<(&MxArray, &MxArray)>,
    target_len: i64,
    total_len: i64,
) -> Result<MxArray> {
    if let Some((shift_0, scale_0_plus_1)) = mod_0 {
        let target = normed.slice_axis(1, 0, target_len)?;
        let cond = normed.slice_axis(1, target_len, total_len)?;
        let target_mod = modulate_stream(&target, shift_t, scale_t_plus_1)?;
        let cond_mod = modulate_stream(&cond, shift_0, scale_0_plus_1)?;
        MxArray::concatenate(&target_mod, &cond_mod, 1)
    } else {
        modulate_stream(normed, shift_t, scale_t_plus_1)
    }
}

/// Apply AdaLN residual gating to the image stream, optionally gating conditioning tokens
/// `[target_len..total_len]` with `t = 0` gate (`zero_cond_t` for Edit-2511).
fn gate_img(
    delta: &MxArray,
    gate_t: &MxArray,
    gate_0: Option<&MxArray>,
    target_len: i64,
    total_len: i64,
) -> Result<MxArray> {
    if let Some(g0) = gate_0 {
        let target = delta.slice_axis(1, 0, target_len)?.mul(gate_t)?;
        let cond = delta.slice_axis(1, target_len, total_len)?.mul(g0)?;
        MxArray::concatenate(&target, &cond, 1)
    } else {
        delta.mul(gate_t)
    }
}

/// Try AOT Metal fused affine-free LayerNorm + AdaLN modulation with optional `zero_cond_t`.
///
/// Computes `LayerNorm(x, eps) * (scale + scale_plus_one) + shift`, selecting `(scale_0, shift_0)`
/// for sequence positions `s >= target_len` when `mod_0` is `Some((scale_0, shift_0))`.
#[allow(clippy::too_many_arguments)]
fn try_metal_ln_mod(
    x: &MxArray,
    scale_t: &MxArray,
    shift_t: &MxArray,
    mod_0: Option<(&MxArray, &MxArray)>,
    target_len: i64,
    eps: f32,
    scale_plus_one: bool,
) -> Result<Option<MxArray>> {
    if !metal_ops_available() {
        return Ok(None);
    }
    let (scale_0_ptr, shift_0_ptr) = match mod_0 {
        Some((s0, sh0)) => (s0.as_raw_ptr().cast_const(), sh0.as_raw_ptr().cast_const()),
        None => (std::ptr::null(), std::ptr::null()),
    };
    // SAFETY: all non-null pointers are live `MxArray` handles; C++ validates all contracts
    // and returns nullptr on unsupported devices/dtypes/shapes.
    let handle = unsafe {
        sys::mlx_qwen_image_ln_mod(
            x.as_raw_ptr().cast_const(),
            scale_t.as_raw_ptr().cast_const(),
            shift_t.as_raw_ptr().cast_const(),
            scale_0_ptr,
            shift_0_ptr,
            target_len,
            eps,
            scale_plus_one,
        )
    };
    if handle.is_null() {
        return Ok(None);
    }
    Ok(Some(MxArray::from_handle(handle, "qwen_image_ln_mod")?))
}

/// Try AOT Metal fused gated residual add + optional affine-free LayerNorm + AdaLN modulation
/// (with built-in `zero_cond_t`) in a single register-cached pass.
///
/// Computes `h_out = x + delta * gate` (emitted only when `emit_h == true`) and, when
/// `next_scale_t`/`next_shift_t` are provided, `norm_out = LayerNorm(h_out, eps) * (scale + scale_plus_one) + shift`.
#[allow(clippy::too_many_arguments)]
fn try_metal_gated_add_ln_mod(
    x: &MxArray,
    delta: &MxArray,
    gate_t: &MxArray,
    gate_0: Option<&MxArray>,
    next_scale_t: Option<&MxArray>,
    next_shift_t: Option<&MxArray>,
    next_scale_0: Option<&MxArray>,
    next_shift_0: Option<&MxArray>,
    target_len: i64,
    eps: f32,
    scale_plus_one: bool,
    emit_h: bool,
) -> Result<Option<(Option<MxArray>, Option<MxArray>)>> {
    if !metal_ops_available() {
        return Ok(None);
    }
    let emit_norm = next_scale_t.is_some() && next_shift_t.is_some();
    if next_scale_t.is_some() != next_shift_t.is_some() || (!emit_h && !emit_norm) {
        return Ok(None);
    }
    let ptr_opt =
        |opt: Option<&MxArray>| opt.map_or(std::ptr::null(), |a| a.as_raw_ptr().cast_const());
    let mut h_out = std::ptr::null_mut();
    let mut norm_out = std::ptr::null_mut();
    // SAFETY: all non-null inputs are live `MxArray` handles; `bias` is null because
    // projection biases are already included in `delta`. `out_h` may be null to skip emitting `h_out`.
    let ok = unsafe {
        sys::mlx_qwen_image_gated_add_ln_mod(
            x.as_raw_ptr().cast_const(),
            delta.as_raw_ptr().cast_const(),
            std::ptr::null(),
            gate_t.as_raw_ptr().cast_const(),
            ptr_opt(gate_0),
            ptr_opt(next_scale_t),
            ptr_opt(next_shift_t),
            ptr_opt(next_scale_0),
            ptr_opt(next_shift_0),
            target_len,
            eps,
            scale_plus_one,
            if emit_h {
                &mut h_out
            } else {
                std::ptr::null_mut()
            },
            if emit_norm {
                &mut norm_out
            } else {
                std::ptr::null_mut()
            },
        )
    };
    if !ok || (emit_h && h_out.is_null()) || (emit_norm && norm_out.is_null()) {
        if !h_out.is_null() {
            unsafe { sys::mlx_array_delete(h_out) };
        }
        if !norm_out.is_null() {
            unsafe { sys::mlx_array_delete(norm_out) };
        }
        return Ok(None);
    }
    if !emit_h && !h_out.is_null() {
        unsafe { sys::mlx_array_delete(h_out) };
    }
    if !emit_norm && !norm_out.is_null() {
        unsafe { sys::mlx_array_delete(norm_out) };
    }
    let h = if emit_h {
        Some(MxArray::from_handle(
            h_out,
            "qwen_image_gated_add_ln_mod:h",
        )?)
    } else {
        None
    };
    let norm = if emit_norm {
        Some(MxArray::from_handle(
            norm_out,
            "qwen_image_gated_add_ln_mod:norm",
        )?)
    } else {
        None
    };
    Ok(Some((h, norm)))
}

/// Whether the active stream shape/dtype and hardware can emit Splash Tiled64 INT8 `(xq, x_sa)`
/// directly from `mlx_qwen_image_ln_mod_i8` / `mlx_qwen_image_gated_add_ln_mod_i8` (`D == 3072`,
/// `B == 1`, `64 < S <= 65536`, BF16, Metal 4 NAX INT8 prefill enabled).
#[inline]
fn can_emit_ln_mod_i8(batch: i64, seq_len: i64, inner_dim: i64, dtype: DType) -> bool {
    batch == 1
        && inner_dim == 3072
        && seq_len > 64
        && seq_len <= 65_536
        && dtype == DType::BFloat16
        && splash_q8_int8_prefill_available()
}

/// Try AOT Metal fused `D == 3072` BF16 affine-free LayerNorm + AdaLN modulation +
/// Splash Tiled64 INT8 `(xq, x_sa)` emission (`out_m` is skipped when `emit_m == false`).
#[allow(clippy::too_many_arguments)]
fn try_metal_ln_mod_i8(
    x: &MxArray,
    scale_t: &MxArray,
    shift_t: &MxArray,
    mod_0: Option<(&MxArray, &MxArray)>,
    target_len: i64,
    eps: f32,
    scale_plus_one: bool,
    emit_m: bool,
) -> Result<Option<(Option<MxArray>, MxArray, MxArray)>> {
    if !splash_q8_int8_prefill_available() {
        return Ok(None);
    }
    let (scale_0_ptr, shift_0_ptr) = match mod_0 {
        Some((s0, sh0)) => (s0.as_raw_ptr().cast_const(), sh0.as_raw_ptr().cast_const()),
        None => (std::ptr::null(), std::ptr::null()),
    };
    let mut m_out = std::ptr::null_mut();
    let mut xq_out = std::ptr::null_mut();
    let mut x_sa_out = std::ptr::null_mut();
    // SAFETY: all non-null input pointers are live `MxArray` handles; `out_m` may be null
    // to skip allocating/writing the BF16 modulated output buffer.
    let ok = unsafe {
        sys::mlx_qwen_image_ln_mod_i8(
            x.as_raw_ptr().cast_const(),
            scale_t.as_raw_ptr().cast_const(),
            shift_t.as_raw_ptr().cast_const(),
            scale_0_ptr,
            shift_0_ptr,
            target_len,
            eps,
            scale_plus_one,
            if emit_m {
                &mut m_out
            } else {
                std::ptr::null_mut()
            },
            &mut xq_out,
            &mut x_sa_out,
        )
    };
    if !ok || (emit_m && m_out.is_null()) || xq_out.is_null() || x_sa_out.is_null() {
        if !m_out.is_null() {
            unsafe { sys::mlx_array_delete(m_out) };
        }
        if !xq_out.is_null() {
            unsafe { sys::mlx_array_delete(xq_out) };
        }
        if !x_sa_out.is_null() {
            unsafe { sys::mlx_array_delete(x_sa_out) };
        }
        return Ok(None);
    }
    if !emit_m && !m_out.is_null() {
        unsafe { sys::mlx_array_delete(m_out) };
    }
    let m_res = if emit_m {
        Some(MxArray::from_handle(m_out, "qwen_image_ln_mod_i8:m"))
    } else {
        None
    };
    let xq_res = MxArray::from_handle(xq_out, "qwen_image_ln_mod_i8:xq");
    let x_sa_res = MxArray::from_handle(x_sa_out, "qwen_image_ln_mod_i8:x_sa");
    let m = match m_res {
        Some(r) => Some(r?),
        None => None,
    };
    Ok(Some((m, xq_res?, x_sa_res?)))
}

/// Try AOT Metal fused `D == 3072` BF16 gated residual add + affine-free LayerNorm +
/// AdaLN modulation + Splash Tiled64 INT8 `(xq, x_sa)` emission (`bias` is always null;
/// `out_h` and `out_m` are both nullable).
#[allow(clippy::too_many_arguments)]
fn try_metal_gated_add_ln_mod_i8(
    x: &MxArray,
    delta: &MxArray,
    gate_t: &MxArray,
    gate_0: Option<&MxArray>,
    next_scale_t: &MxArray,
    next_shift_t: &MxArray,
    next_scale_0: Option<&MxArray>,
    next_shift_0: Option<&MxArray>,
    target_len: i64,
    eps: f32,
    scale_plus_one: bool,
    emit_h: bool,
    emit_m: bool,
) -> Result<Option<(Option<MxArray>, Option<MxArray>, MxArray, MxArray)>> {
    if !splash_q8_int8_prefill_available() {
        return Ok(None);
    }
    let ptr_opt =
        |opt: Option<&MxArray>| opt.map_or(std::ptr::null(), |a| a.as_raw_ptr().cast_const());
    let mut h_out = std::ptr::null_mut();
    let mut m_out = std::ptr::null_mut();
    let mut xq_out = std::ptr::null_mut();
    let mut x_sa_out = std::ptr::null_mut();
    // SAFETY: all non-null inputs are live `MxArray` handles; `bias` is null because
    // projection biases are already included in `delta`.
    let ok = unsafe {
        sys::mlx_qwen_image_gated_add_ln_mod_i8(
            x.as_raw_ptr().cast_const(),
            delta.as_raw_ptr().cast_const(),
            std::ptr::null(),
            gate_t.as_raw_ptr().cast_const(),
            ptr_opt(gate_0),
            next_scale_t.as_raw_ptr().cast_const(),
            next_shift_t.as_raw_ptr().cast_const(),
            ptr_opt(next_scale_0),
            ptr_opt(next_shift_0),
            target_len,
            eps,
            scale_plus_one,
            if emit_h {
                &mut h_out
            } else {
                std::ptr::null_mut()
            },
            if emit_m {
                &mut m_out
            } else {
                std::ptr::null_mut()
            },
            &mut xq_out,
            &mut x_sa_out,
        )
    };
    if !ok
        || (emit_h && h_out.is_null())
        || (emit_m && m_out.is_null())
        || xq_out.is_null()
        || x_sa_out.is_null()
    {
        if !h_out.is_null() {
            unsafe { sys::mlx_array_delete(h_out) };
        }
        if !m_out.is_null() {
            unsafe { sys::mlx_array_delete(m_out) };
        }
        if !xq_out.is_null() {
            unsafe { sys::mlx_array_delete(xq_out) };
        }
        if !x_sa_out.is_null() {
            unsafe { sys::mlx_array_delete(x_sa_out) };
        }
        return Ok(None);
    }
    if !emit_h && !h_out.is_null() {
        unsafe { sys::mlx_array_delete(h_out) };
    }
    if !emit_m && !m_out.is_null() {
        unsafe { sys::mlx_array_delete(m_out) };
    }
    let h_res = if emit_h {
        Some(MxArray::from_handle(
            h_out,
            "qwen_image_gated_add_ln_mod_i8:h",
        ))
    } else {
        None
    };
    let m_res = if emit_m {
        Some(MxArray::from_handle(
            m_out,
            "qwen_image_gated_add_ln_mod_i8:m",
        ))
    } else {
        None
    };
    let xq_res = MxArray::from_handle(xq_out, "qwen_image_gated_add_ln_mod_i8:xq");
    let x_sa_res = MxArray::from_handle(x_sa_out, "qwen_image_gated_add_ln_mod_i8:x_sa");
    let h = match h_res {
        Some(r) => Some(r?),
        None => None,
    };
    let m = match m_res {
        Some(r) => Some(r?),
        None => None,
    };
    Ok(Some((h, m, xq_res?, x_sa_res?)))
}

/// Try AOT Metal 0-barrier fused dual-stream `[txt, img]` QK RMSNorm + interleaved FP32 3D RoPE +
/// layout transpose to contiguous `[B, H, S_txt + S_img, D]`.
#[allow(clippy::too_many_arguments)]
fn try_metal_joint_qkv_norm_rope(
    img_q: &MxArray,
    img_k: &MxArray,
    img_v: &MxArray,
    txt_q: &MxArray,
    txt_k: &MxArray,
    txt_v: &MxArray,
    norm_q_w: &MxArray,
    norm_k_w: &MxArray,
    norm_added_q_w: &MxArray,
    norm_added_k_w: &MxArray,
    rope: &QwenRopeEmbeddings,
    num_heads: i64,
    eps: f32,
) -> Result<Option<(MxArray, MxArray, MxArray)>> {
    if !crate::accelerator::metal_ops_available() {
        return Ok(None);
    }
    let Ok(num_heads_i32) = i32::try_from(num_heads) else {
        return Ok(None);
    };
    let mut out_q = std::ptr::null_mut();
    let mut out_k = std::ptr::null_mut();
    let mut out_v = std::ptr::null_mut();
    // SAFETY: all input pointers are live `MxArray` handles and output slots are writable.
    let ok = unsafe {
        sys::mlx_qwen_image_joint_qkv_norm_rope(
            img_q.as_raw_ptr().cast_const(),
            img_k.as_raw_ptr().cast_const(),
            img_v.as_raw_ptr().cast_const(),
            txt_q.as_raw_ptr().cast_const(),
            txt_k.as_raw_ptr().cast_const(),
            txt_v.as_raw_ptr().cast_const(),
            norm_q_w.as_raw_ptr().cast_const(),
            norm_k_w.as_raw_ptr().cast_const(),
            norm_added_q_w.as_raw_ptr().cast_const(),
            norm_added_k_w.as_raw_ptr().cast_const(),
            rope.img_cos.as_raw_ptr().cast_const(),
            rope.img_sin.as_raw_ptr().cast_const(),
            rope.txt_cos.as_raw_ptr().cast_const(),
            rope.txt_sin.as_raw_ptr().cast_const(),
            num_heads_i32,
            eps,
            &mut out_q,
            &mut out_k,
            &mut out_v,
        )
    };
    if !ok || out_q.is_null() || out_k.is_null() || out_v.is_null() {
        if !out_q.is_null() {
            unsafe { sys::mlx_array_delete(out_q) };
        }
        if !out_k.is_null() {
            unsafe { sys::mlx_array_delete(out_k) };
        }
        if !out_v.is_null() {
            unsafe { sys::mlx_array_delete(out_v) };
        }
        return Ok(None);
    }
    let q = MxArray::from_handle(out_q, "qwen_image_joint_qkv_norm_rope:q")?;
    let k = MxArray::from_handle(out_k, "qwen_image_joint_qkv_norm_rope:k")?;
    let v = MxArray::from_handle(out_v, "qwen_image_joint_qkv_norm_rope:v")?;
    Ok(Some((q, k, v)))
}

/// Apply portable `modulate_img` honoring each `ModPair`'s `scale_plus_one` flag so non-Metal
/// and Metal fallback paths remain 100% exact even when `scale` is stored raw.
fn modulate_img_pair(
    normed: &MxArray,
    mod_t: ModPair<'_>,
    mod_0: Option<ModPair<'_>>,
    target_len: i64,
    total_len: i64,
) -> Result<MxArray> {
    let scale_t_owned;
    let scale_t = if mod_t.scale_plus_one {
        scale_t_owned = mod_t.scale.add_scalar(1.0)?;
        &scale_t_owned
    } else {
        mod_t.scale
    };
    let scale_0_owned;
    let resolved_0 = match mod_0 {
        Some(m0) => {
            let s0 = if m0.scale_plus_one {
                scale_0_owned = m0.scale.add_scalar(1.0)?;
                &scale_0_owned
            } else {
                m0.scale
            };
            Some((m0.shift, s0))
        }
        None => None,
    };
    modulate_img(
        normed,
        mod_t.shift,
        scale_t,
        resolved_0,
        target_len,
        total_len,
    )
}

/// Affine-free LayerNorm + AdaLN modulation (with optional `zero_cond_t`),
/// dispatching to AOT Metal `ln_mod` with exact portable MLX fallback.
fn ln_mod_stream(
    x: &MxArray,
    mod_t: ModPair<'_>,
    mod_0: Option<ModPair<'_>>,
    target_len: i64,
    total_len: i64,
) -> Result<MxArray> {
    if mod_0.is_none_or(|m0| m0.scale_plus_one == mod_t.scale_plus_one)
        && let Some(out) = try_metal_ln_mod(
            x,
            mod_t.scale,
            mod_t.shift,
            mod_0.map(|m| (m.scale, m.shift)),
            target_len,
            NORM_EPS,
            mod_t.scale_plus_one,
        )?
    {
        return Ok(out);
    }
    let normed = layer_norm_no_affine(x, NORM_EPS)?;
    modulate_img_pair(&normed, mod_t, mod_0, target_len, total_len)
}

/// Affine-free LayerNorm + AdaLN modulation optionally emitting Splash Tiled64 INT8 `(xq, x_sa)`
/// directly (and skipping BF16 `m` when `emit_mode == ModEmitMode::I8Only`), falling back cleanly
/// to [`ln_mod_stream`] whenever off-contract.
fn ln_mod_stream_with_i8(
    x: &MxArray,
    mod_t: ModPair<'_>,
    mod_0: Option<ModPair<'_>>,
    target_len: i64,
    total_len: i64,
    emit_mode: ModEmitMode,
) -> Result<ModulatedAct> {
    if emit_mode != ModEmitMode::Bf16Only
        && total_len > 64
        && total_len <= 65_536
        && mod_0.is_none_or(|m0| m0.scale_plus_one == mod_t.scale_plus_one)
        && let Some((m, xq, x_sa)) = try_metal_ln_mod_i8(
            x,
            mod_t.scale,
            mod_t.shift,
            mod_0.map(|m| (m.scale, m.shift)),
            target_len,
            NORM_EPS,
            mod_t.scale_plus_one,
            emit_mode == ModEmitMode::Bf16AndI8,
        )?
    {
        return Ok(ModulatedAct {
            m,
            q8: Some((xq, x_sa, total_len as i32, 3)),
        });
    }
    let m = ln_mod_stream(x, mod_t, mod_0, target_len, total_len)?;
    Ok(ModulatedAct::from_bf16(m))
}

/// Gated residual add + optional affine-free LayerNorm + AdaLN modulation
/// (with optional `zero_cond_t`), dispatching to AOT Metal `gated_add_ln_mod`
/// with exact portable MLX fallback.
#[allow(clippy::too_many_arguments)]
fn gated_add_ln_mod_stream(
    x: &MxArray,
    delta: &MxArray,
    gate_t: &MxArray,
    gate_0: Option<&MxArray>,
    next_mod_t: Option<ModPair<'_>>,
    next_mod_0: Option<ModPair<'_>>,
    target_len: i64,
    total_len: i64,
) -> Result<(MxArray, Option<MxArray>)> {
    let scale_plus_one = next_mod_t.is_some_and(|m| m.scale_plus_one);
    let flags_aligned = next_mod_0.is_none_or(|m0| m0.scale_plus_one == scale_plus_one);
    if flags_aligned
        && let Some((Some(h), norm)) = try_metal_gated_add_ln_mod(
            x,
            delta,
            gate_t,
            gate_0,
            next_mod_t.map(|m| m.scale),
            next_mod_t.map(|m| m.shift),
            next_mod_0.map(|m| m.scale),
            next_mod_0.map(|m| m.shift),
            target_len,
            NORM_EPS,
            scale_plus_one,
            true,
        )?
    {
        return Ok((h, norm));
    }
    let gated = gate_img(delta, gate_t, gate_0, target_len, total_len)?;
    let h = x.add(&gated)?;
    let normed = match next_mod_t {
        Some(mt) => {
            let n = layer_norm_no_affine(&h, NORM_EPS)?;
            // Avoid redundant slice+concat in fallback when `next_mod_0` aliases `next_mod_t`
            // (used on the final block so `gate2` honors `zero_cond_t` while `norm_out` is uniform).
            let distinct_m0 = next_mod_0.filter(|m0| {
                !std::ptr::eq(m0.scale, mt.scale)
                    || !std::ptr::eq(m0.shift, mt.shift)
                    || m0.scale_plus_one != mt.scale_plus_one
            });
            Some(modulate_img_pair(
                &n,
                mt,
                distinct_m0,
                target_len,
                total_len,
            )?)
        }
        None => None,
    };
    Ok((h, normed))
}

/// Gated residual add + optional affine-free LayerNorm + AdaLN modulation optionally emitting
/// Splash Tiled64 INT8 `(xq, x_sa)` directly (and skipping BF16 `m` when `emit_mode == I8Only`),
/// falling back cleanly to [`gated_add_ln_mod_stream`] whenever off-contract.
#[allow(clippy::too_many_arguments)]
fn gated_add_ln_mod_stream_with_i8(
    x: &MxArray,
    delta: &MxArray,
    gate_t: &MxArray,
    gate_0: Option<&MxArray>,
    next_mod_t: Option<ModPair<'_>>,
    next_mod_0: Option<ModPair<'_>>,
    target_len: i64,
    total_len: i64,
    emit_mode: ModEmitMode,
) -> Result<(MxArray, Option<ModulatedAct>)> {
    if emit_mode != ModEmitMode::Bf16Only
        && total_len > 64
        && total_len <= 65_536
        && let Some(mt) = next_mod_t
        && next_mod_0.is_none_or(|m0| m0.scale_plus_one == mt.scale_plus_one)
        && let Some((Some(h), m, xq, x_sa)) = try_metal_gated_add_ln_mod_i8(
            x,
            delta,
            gate_t,
            gate_0,
            mt.scale,
            mt.shift,
            next_mod_0.map(|m0| m0.scale),
            next_mod_0.map(|m0| m0.shift),
            target_len,
            NORM_EPS,
            mt.scale_plus_one,
            true,
            emit_mode == ModEmitMode::Bf16AndI8,
        )?
    {
        return Ok((
            h,
            Some(ModulatedAct {
                m,
                q8: Some((xq, x_sa, total_len as i32, 3)),
            }),
        ));
    }
    let (h, norm) = gated_add_ln_mod_stream(
        x, delta, gate_t, gate_0, next_mod_t, next_mod_0, target_len, total_len,
    )?;
    Ok((h, norm.map(ModulatedAct::from_bf16)))
}

/// Gated residual add + affine-free LayerNorm + AdaLN modulation that omits emitting
/// the intermediate `h_out` buffer (used on the final DiT block where `h_out` is dead
/// and only `norm_out` feeds `proj_out`).
#[allow(clippy::too_many_arguments)]
fn gated_add_ln_mod_norm_only(
    x: &MxArray,
    delta: &MxArray,
    gate_t: &MxArray,
    gate_0: Option<&MxArray>,
    next_mod_t: ModPair<'_>,
    next_mod_0: Option<ModPair<'_>>,
    target_len: i64,
    total_len: i64,
) -> Result<MxArray> {
    let scale_plus_one = next_mod_t.scale_plus_one;
    if next_mod_0.is_none_or(|m0| m0.scale_plus_one == scale_plus_one)
        && let Some((_, Some(norm))) = try_metal_gated_add_ln_mod(
            x,
            delta,
            gate_t,
            gate_0,
            Some(next_mod_t.scale),
            Some(next_mod_t.shift),
            next_mod_0.map(|m| m.scale),
            next_mod_0.map(|m| m.shift),
            target_len,
            NORM_EPS,
            scale_plus_one,
            false,
        )?
    {
        return Ok(norm);
    }
    let gated = gate_img(delta, gate_t, gate_0, target_len, total_len)?;
    let h = x.add(&gated)?;
    let n = layer_norm_no_affine(&h, NORM_EPS)?;
    let distinct_m0 = next_mod_0.filter(|m0| {
        !std::ptr::eq(m0.scale, next_mod_t.scale)
            || !std::ptr::eq(m0.shift, next_mod_t.shift)
            || m0.scale_plus_one != next_mod_t.scale_plus_one
    });
    modulate_img_pair(&n, next_mod_t, distinct_m0, target_len, total_len)
}

/// Bidirectional SDPA returning `[B, Q_len, H * D]` in BSHD layout.
///
/// MLX's `steel_attention_nax` (`D = 128`, 0 B TG mem) writes output directly in physical BSHD
/// strides, so `transpose([0, 2, 1, 3]).reshape([batch, q_len, inner_dim])` is zero-copy at `B = 1`.
fn sdpa_bshd(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    attn_scale: f64,
    batch: i64,
    q_len: i64,
    inner_dim: i64,
) -> Result<MxArray> {
    let attn_out = scaled_dot_product_attention(q, k, v, attn_scale, None)?;
    attn_out
        .transpose(Some(&[0, 2, 1, 3]))?
        .reshape(&[batch, q_len, inner_dim])
}

/// Build a concatenated `[in_features, r_q + r_k + r_v]` LoRA down-projection matrix
/// when all three Q/K/V projections have active LoRAs with matching dtype and `in_features`.
fn build_fused_qkv_down_t(
    q: &LoraLinear,
    k: &LoraLinear,
    v: &LoraLinear,
) -> Result<Option<(MxArray, [i64; 3])>> {
    let (Some(lq), Some(lk), Some(lv)) = (q.lora(), k.lora(), v.lora()) else {
        return Ok(None);
    };
    if lq.scale() == 0.0 || lk.scale() == 0.0 || lv.scale() == 0.0 {
        return Ok(None);
    }
    if lq.dtype() != lk.dtype() || lq.dtype() != lv.dtype() {
        return Ok(None);
    }
    let (Some(dq), Some(dk), Some(dv)) = (q.lora_down_t(), k.lora_down_t(), v.lora_down_t()) else {
        return Ok(None);
    };
    let (Some(rq), Some(rk), Some(rv)) = (q.lora_rank(), k.lora_rank(), v.lora_rank()) else {
        return Ok(None);
    };
    if dq.shape_at(0)? != dk.shape_at(0)? || dq.shape_at(0)? != dv.shape_at(0)? {
        return Ok(None);
    }
    let fused = MxArray::concatenate_many(vec![dq, dk, dv], Some(1))?;
    Ok(Some((fused, [rq, rk, rv])))
}

/// Project Q/K/V from a pre-modulated input `act`, reusing pre-quantized Splash Tiled64 INT8
/// `(xq, x_sa)` from `ln_mod_i8` / `gated_add_ln_mod_i8` (and running directly from INT8 without
/// BF16 whenever all 3 projections are `SplashTiled64Q8` with no LoRA or NAX-eligible BF16 LoRA),
/// fusing the three LoRA down-projections into one `down_qkv_t` GEMM (`try_int8_lora_down_nax`
/// in INT8-only mode or `x @ down_qkv_t` otherwise) when `fused_down_t` is populated, and routing
/// each projection through 1-pass fused Base + LoRA (`bm64_lora` / `p128_lora`).
fn project_qkv(
    act: &ModulatedAct,
    q_proj: &LoraLinear,
    k_proj: &LoraLinear,
    v_proj: &LoraLinear,
    fused_down_t: Option<&(MxArray, [i64; 3])>,
) -> Result<(MxArray, MxArray, MxArray)> {
    let Some(x) = act.m.as_ref() else {
        let Some((xq, x_sa, rows, out_ndim)) = act.q8.as_ref() else {
            return Err(Error::from_reason(
                "Internal error: project_qkv received ModulatedAct with neither BF16 nor INT8",
            ));
        };
        if let Some((down_qkv_t, [rq, rk, rv])) = fused_down_t
            && let Some(total_r) = rq
                .checked_add(*rk)
                .and_then(|s| s.checked_add(*rv))
                .and_then(|s| i32::try_from(s).ok())
        {
            let h_all_shape: ([i32; 3], usize) = match *out_ndim {
                2 => ([*rows, total_r, 0], 2),
                3 => ([1, *rows, total_r], 3),
                _ => ([0, 0, 0], 0),
            };
            if h_all_shape.1 > 0
                && let Some(h_all) = try_int8_lora_down_nax(
                    xq,
                    x_sa,
                    down_qkv_t,
                    *rows,
                    &h_all_shape.0[..h_all_shape.1],
                )?
            {
                let last_axis = h_all_shape.1 - 1;
                let h_q = h_all.slice_axis(last_axis, 0, *rq)?;
                let h_k = h_all.slice_axis(last_axis, *rq, *rq + *rk)?;
                let h_v = h_all.slice_axis(last_axis, *rq + *rk, *rq + *rk + *rv)?;
                let q = q_proj
                    .forward_with_precomputed_h_and_q8_only(
                        xq, x_sa, *rows, *out_ndim, &h_q, false,
                    )?
                    .ok_or_else(|| {
                        Error::from_reason(
                            "Internal error: SplashTiled64Q8 q_proj declined INT8-only fused-LoRA activation",
                        )
                    })?;
                let k = k_proj
                    .forward_with_precomputed_h_and_q8_only(
                        xq, x_sa, *rows, *out_ndim, &h_k, false,
                    )?
                    .ok_or_else(|| {
                        Error::from_reason(
                            "Internal error: SplashTiled64Q8 k_proj declined INT8-only fused-LoRA activation",
                        )
                    })?;
                let v = v_proj
                    .forward_with_precomputed_h_and_q8_only(
                        xq, x_sa, *rows, *out_ndim, &h_v, false,
                    )?
                    .ok_or_else(|| {
                        Error::from_reason(
                            "Internal error: SplashTiled64Q8 v_proj declined INT8-only fused-LoRA activation",
                        )
                    })?;
                return Ok((q, k, v));
            }
        }
        let q = q_proj
            .forward_with_q8_only(xq, x_sa, *rows, *out_ndim, false)?
            .ok_or_else(|| {
                Error::from_reason(
                    "Internal error: SplashTiled64Q8 q_proj declined INT8-only activation",
                )
            })?;
        let k = k_proj
            .forward_with_q8_only(xq, x_sa, *rows, *out_ndim, false)?
            .ok_or_else(|| {
                Error::from_reason(
                    "Internal error: SplashTiled64Q8 k_proj declined INT8-only activation",
                )
            })?;
        let v = v_proj
            .forward_with_q8_only(xq, x_sa, *rows, *out_ndim, false)?
            .ok_or_else(|| {
                Error::from_reason(
                    "Internal error: SplashTiled64Q8 v_proj declined INT8-only activation",
                )
            })?;
        return Ok((q, k, v));
    };

    let owned_q8_act;
    let q8_act = if act.q8.is_some() {
        act.q8.as_ref()
    } else {
        let splash_q8_count = usize::from(q_proj.is_splash_tiled64_q8())
            + usize::from(k_proj.is_splash_tiled64_q8())
            + usize::from(v_proj.is_splash_tiled64_q8());
        owned_q8_act = if splash_q8_count >= 2 {
            try_prepare_splash_q8_int8(x)?
        } else {
            None
        };
        owned_q8_act.as_ref()
    };

    if let Some((down_qkv_t, [rq, rk, rv])) = fused_down_t {
        let lora_dtype = q_proj
            .lora()
            .map_or_else(|| down_qkv_t.dtype(), |l| Ok(l.dtype()))?;
        let x_cast;
        let x_lora = if x.dtype()? == lora_dtype {
            x
        } else {
            x_cast = x.astype(lora_dtype)?;
            &x_cast
        };
        let h_all = x_lora.matmul(down_qkv_t)?;
        let last_axis = (h_all.ndim()? as usize)
            .checked_sub(1)
            .ok_or_else(|| Error::from_reason("project_qkv: expected >= 1D activation"))?;
        let h_q = h_all.slice_axis(last_axis, 0, *rq)?;
        let h_k = h_all.slice_axis(last_axis, *rq, *rq + *rk)?;
        let h_v = h_all.slice_axis(last_axis, *rq + *rk, *rq + *rk + *rv)?;
        let q = q_proj.forward_with_precomputed_h_and_q8(x, &h_q, q8_act, false)?;
        let k = k_proj.forward_with_precomputed_h_and_q8(x, &h_k, q8_act, false)?;
        let v = v_proj.forward_with_precomputed_h_and_q8(x, &h_v, q8_act, false)?;
        return Ok((q, k, v));
    }
    let q = q_proj.forward_with_q8(x, q8_act)?;
    let k = k_proj.forward_with_q8(x, q8_act)?;
    let v = v_proj.forward_with_q8(x, q8_act)?;
    Ok((q, k, v))
}

/// Project K/V only (used on the final block when Q is trimmed or skipped), reusing
/// pre-quantized Splash Tiled64 INT8 `(xq, x_sa)` when supplied or quantizing once
/// whenever both K and V are `SplashTiled64Q8`.
fn project_kv(
    act: &ModulatedAct,
    k_proj: &LoraLinear,
    v_proj: &LoraLinear,
) -> Result<(MxArray, MxArray)> {
    let Some(x) = act.m.as_ref() else {
        let Some((xq, x_sa, rows, out_ndim)) = act.q8.as_ref() else {
            return Err(Error::from_reason(
                "Internal error: project_kv received ModulatedAct with neither BF16 nor INT8",
            ));
        };
        let k = k_proj
            .forward_with_q8_only(xq, x_sa, *rows, *out_ndim, false)?
            .ok_or_else(|| {
                Error::from_reason(
                    "Internal error: SplashTiled64Q8 k_proj declined INT8-only activation",
                )
            })?;
        let v = v_proj
            .forward_with_q8_only(xq, x_sa, *rows, *out_ndim, false)?
            .ok_or_else(|| {
                Error::from_reason(
                    "Internal error: SplashTiled64Q8 v_proj declined INT8-only activation",
                )
            })?;
        return Ok((k, v));
    };

    let owned_q8_act;
    let q8_act = if act.q8.is_some() {
        act.q8.as_ref()
    } else {
        owned_q8_act = if k_proj.is_splash_tiled64_q8() && v_proj.is_splash_tiled64_q8() {
            try_prepare_splash_q8_int8(x)?
        } else {
            None
        };
        owned_q8_act.as_ref()
    };
    let k = k_proj.forward_with_q8(x, q8_act)?;
    let v = v_proj.forward_with_q8(x, q8_act)?;
    Ok((k, v))
}

/// Execute `fc2(gelu_approx(fc1(m2)))` with Wave 3 / 3.5 Metal 4 NAX fusions:
/// - When `fc2` is `SplashTiled64Q8` (`B == 1`, `64 < rows <= 65536`), fuses `fc1`'s GELU +
///   Splash Tiled64 INT8 `(xq, x_sa)` emission (`bm64_[lora_]gelu_i8out` or `p128_[lora_]gelu_i8out`),
///   skipping the 12k-wide BF16 intermediate buffer completely whenever `fc2` can consume INT8-only
///   activations (both without LoRA and with NAX-eligible BF16 LoRA via `int8_lora_down_nax` +
///   `bm64_lora`) and eliminating `qwen4_tiled64_int8_quantize(12k)` in all cases.
/// - Consumes pre-quantized `(xq, x_sa)` from `gated_add_ln_mod_i8` directly (including when
///   BF16 `m2` was omitted for `SplashTiled64Q8` `fc1`, with or without NAX-eligible LoRA).
/// - Falls back cleanly on non-Splash `fc2`, `rows <= 64`, `rows > 65536`, `B > 1`, or non-NAX.
fn run_mlp_stream(
    m2: &ModulatedAct,
    fc1: &LoraLinear,
    fc2: &LoraLinear,
    batch: i64,
    seq_len: i64,
    inner_dim: i64,
) -> Result<MxArray> {
    let rows = batch * seq_len;
    let in_shape = [batch, seq_len, inner_dim];
    let fc1_has_active_lora = fc1.lora().is_some_and(|l| l.scale() != 0.0);
    let fc2_wants_i8 = batch == 1
        && rows > 64
        && rows <= 65_536
        && fc2.is_splash_tiled64_q8()
        && if fc1.is_splash_tiled64_q8() {
            splash_q8_int8_prefill_caps(fc1_has_active_lora, true)
        } else {
            splash_q8_int8_prefill_available()
        };

    if fc2_wants_i8 {
        let fc2_can_i8_only = fc2.can_run_q8_only_with_lora(batch, rows);
        let emit_bf16 = !fc2_can_i8_only;
        let q8_in = m2
            .q8
            .as_ref()
            .map(|(xq, x_sa, r, _)| (xq, x_sa, i64::from(*r), in_shape.as_slice()));
        if let Some((y_opt, xq_mid, x_sa_mid)) =
            fc1.forward_gelu_with_i8out(m2.m.as_ref(), q8_in, emit_bf16)?
        {
            let mid_q8 = (xq_mid, x_sa_mid, rows as i32, 3i32);
            if emit_bf16 {
                let y = y_opt.ok_or_else(|| {
                    Error::from_reason(
                        "Internal error: missing BF16 intermediate from forward_gelu_with_i8out",
                    )
                })?;
                return fc2.forward_with_q8_and_epilogue(&y, Some(&mid_q8), false);
            }
            if let Some(out) =
                fc2.forward_with_q8_only(&mid_q8.0, &mid_q8.1, mid_q8.2, mid_q8.3, false)?
            {
                return Ok(out);
            }
            return Err(Error::from_reason(
                "Internal error: SplashTiled64Q8 fc2 declined prequantized INT8 input after gelu_i8out(emit_bf16=false)",
            ));
        }
    }

    let hidden = match (&m2.m, &m2.q8) {
        (Some(m), q8) => fc1.forward_with_q8_and_epilogue(m, q8.as_ref(), true)?,
        (None, Some((xq, x_sa, r, out_ndim))) => fc1
            .forward_with_q8_only(xq, x_sa, *r, *out_ndim, true)?
            .ok_or_else(|| {
                Error::from_reason(
                    "Internal error: SplashTiled64Q8 fc1 declined prequantized INT8 input when BF16 m2 was omitted",
                )
            })?,
        (None, None) => {
            return Err(Error::from_reason(
                "Internal error: ModulatedAct has neither BF16 nor INT8 activation",
            ));
        }
    };
    fc2.forward(&hidden)
}

/// Compute raw 256-dim sinusoidal timestep embedding in FP32 matching `diffusers`
/// `Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0, scale=1000)`.
///
/// `t_scalar` is `sigma` in `[0.0, 1.0]` (i.e. `timestep / 1000.0`).
/// First 128 elements are `cos(emb_i)`, next 128 elements are `sin(emb_i)`.
fn sinusoidal_timestep_embedding_f32(t_scalar: f32) -> [f32; TIMESTEP_EMBED_DIM] {
    const HALF: usize = TIMESTEP_EMBED_DIM / 2;
    let scaled_t = TIMESTEP_SCALE * f64::from(t_scalar);
    let neg_log_max_period = -TIMESTEP_MAX_PERIOD.ln();

    let mut emb = [0.0_f32; TIMESTEP_EMBED_DIM];
    for i in 0..HALF {
        let freq = (neg_log_max_period * (i as f64) / (HALF as f64)).exp();
        let angle = scaled_t * freq;
        emb[i] = angle.cos() as f32;
        emb[HALF + i] = angle.sin() as f32;
    }
    emb
}

/// Single double-stream MMDiT block (`QwenImageTransformerBlock`).
///
/// Processes parallel image and text token streams with separate AdaLN modulations,
/// joint dual-stream attention over `[txt, img]` with per-head QK RMSNorm + 3D RoPE,
/// and separate GELU-tanh feed-forward MLPs.
pub struct QwenImageTransformerBlock {
    num_heads: i64,
    head_dim: i64,
    // AdaLN-Zero modulations (`3072 -> 18432`)
    img_mod: LoraLinear,
    txt_mod: LoraLinear,
    // Image stream attention projections + QK RMSNorm
    to_q: LoraLinear,
    to_k: LoraLinear,
    to_v: LoraLinear,
    to_out: LoraLinear,
    norm_q: RMSNorm,
    norm_k: RMSNorm,
    // Text stream attention projections + QK RMSNorm
    add_q_proj: LoraLinear,
    add_k_proj: LoraLinear,
    add_v_proj: LoraLinear,
    to_add_out: LoraLinear,
    norm_added_q: RMSNorm,
    norm_added_k: RMSNorm,
    // Image and text GELU-tanh MLPs (`3072 -> 12288 -> 3072`)
    img_mlp_fc1: LoraLinear,
    img_mlp_fc2: LoraLinear,
    txt_mlp_fc1: LoraLinear,
    txt_mlp_fc2: LoraLinear,
    // Fused QKV LoRA down-projections `[inner_dim, r_q + r_k + r_v]` + `[r_q, r_k, r_v]`
    img_qkv_lora_down_t: Option<(MxArray, [i64; 3])>,
    txt_qkv_lora_down_t: Option<(MxArray, [i64; 3])>,
}

/// Snapshot of a block's attached LoRA adapters and fused QKV down-projection caches
/// (O(1) `MxArray` handle clones for atomic rollback on `apply_lora` errors).
struct BlockLoraSnapshot {
    layers: [Option<LoraWeights>; 14],
    img_qkv_lora_down_t: Option<(MxArray, [i64; 3])>,
    txt_qkv_lora_down_t: Option<(MxArray, [i64; 3])>,
}

impl QwenImageTransformerBlock {
    #[inline]
    fn is_q8_for_dim(layer: &LoraLinear, inner_dim: i64) -> bool {
        layer
            .base()
            .as_splash_tiled64_q8()
            .is_some_and(|s| s.in_features() == inner_dim)
    }

    #[inline]
    fn projections_emit_mode(
        layers: &[&LoraLinear],
        require_bf16: bool,
        batch: i64,
        seq_len: i64,
        inner_dim: i64,
        dtype: DType,
    ) -> ModEmitMode {
        if !can_emit_ln_mod_i8(batch, seq_len, inner_dim, dtype) {
            return ModEmitMode::Bf16Only;
        }
        if !layers.iter().any(|l| Self::is_q8_for_dim(l, inner_dim)) {
            return ModEmitMode::Bf16Only;
        }
        if !require_bf16
            && layers
                .iter()
                .all(|l| Self::is_q8_for_dim(l, inner_dim) && l.supports_int8_lora_down())
        {
            ModEmitMode::I8Only
        } else {
            ModEmitMode::Bf16AndI8
        }
    }

    /// Determine whether pre-attention `img_m1` feeding this block should emit Splash INT8
    /// `(xq, x_sa)` and whether BF16 `m` can be omitted.
    ///
    /// On the final block in `LastTargetOnly` mode with `target_len < s_img` (Edit-2511),
    /// `to_q` slices BF16 `img_m1[0..target_len]` while `to_k`/`to_v` run on full `s_img`,
    /// so BF16 is always kept (`Bf16AndI8` when `to_k`/`to_v` use `SplashTiled64Q8`).
    #[allow(clippy::too_many_arguments)]
    fn img_m1_emit_mode(
        &self,
        is_last: bool,
        target_only: bool,
        batch: i64,
        s_img: i64,
        target_len: i64,
        inner_dim: i64,
        dtype: DType,
    ) -> ModEmitMode {
        if is_last && target_only && target_len < s_img {
            Self::projections_emit_mode(
                &[&self.to_k, &self.to_v],
                true,
                batch,
                s_img,
                inner_dim,
                dtype,
            )
        } else {
            Self::projections_emit_mode(
                &[&self.to_q, &self.to_k, &self.to_v],
                false,
                batch,
                s_img,
                inner_dim,
                dtype,
            )
        }
    }

    /// Determine whether pre-attention `txt_m1` feeding this block should emit Splash INT8
    /// `(xq, x_sa)` and whether BF16 `m` can be omitted.
    #[allow(clippy::too_many_arguments)]
    fn txt_m1_emit_mode(
        &self,
        is_last: bool,
        target_only: bool,
        batch: i64,
        s_txt: i64,
        inner_dim: i64,
        dtype: DType,
    ) -> ModEmitMode {
        if is_last && target_only {
            Self::projections_emit_mode(
                &[&self.add_k_proj, &self.add_v_proj],
                false,
                batch,
                s_txt,
                inner_dim,
                dtype,
            )
        } else {
            Self::projections_emit_mode(
                &[&self.add_q_proj, &self.add_k_proj, &self.add_v_proj],
                false,
                batch,
                s_txt,
                inner_dim,
                dtype,
            )
        }
    }

    /// Determine whether pre-MLP `m2` feeding `fc1` should emit Splash INT8 `(xq, x_sa)`
    /// and whether BF16 `m` can be omitted.
    #[inline]
    fn mlp_m2_emit_mode(
        fc1: &LoraLinear,
        batch: i64,
        seq_len: i64,
        inner_dim: i64,
        dtype: DType,
    ) -> ModEmitMode {
        Self::projections_emit_mode(&[fc1], false, batch, seq_len, inner_dim, dtype)
    }

    /// Forward pass taking raw timestep embeddings `(temb_t, temb_0)` before `SiLU`.
    pub fn forward(
        &self,
        img: &MxArray,
        txt: &MxArray,
        temb_t: &MxArray,
        temb_0: Option<&MxArray>,
        rope: &QwenRopeEmbeddings,
        target_img_tokens: usize,
    ) -> Result<(MxArray, MxArray)> {
        let batch = img.shape_at(0)?;
        let s_img = img.shape_at(1)?;
        let s_txt = txt.shape_at(1)?;
        let inner_dim = self.num_heads * self.head_dim;
        let target_len = target_img_tokens as i64;
        let use_zero_cond = temb_0.is_some() && target_len > 0 && target_len < s_img;

        let temb_t_silu = Activations::silu(temb_t)?;
        let txt_mod = split_mod6(&self.txt_mod.forward(&temb_t_silu)?, inner_dim)?;
        let img_mod_t = split_mod6(&self.img_mod.forward(&temb_t_silu)?, inner_dim)?;
        let img_mod_0 = if let Some(t0) = temb_0.filter(|_| use_zero_cond) {
            let temb_0_silu = Activations::silu(t0)?;
            Some(split_mod6(&self.img_mod.forward(&temb_0_silu)?, inner_dim)?)
        } else {
            None
        };

        let active_mod_0 = img_mod_0.as_ref().filter(|_| use_zero_cond);
        let img_m1_emit = self.img_m1_emit_mode(
            false,
            false,
            batch,
            s_img,
            target_len,
            inner_dim,
            img.dtype()?,
        );
        let txt_m1_emit =
            self.txt_m1_emit_mode(false, false, batch, s_txt, inner_dim, txt.dtype()?);
        let img_m1 = ln_mod_stream_with_i8(
            img,
            img_mod_t.m1(),
            active_mod_0.map(Mod6Params::m1),
            target_len,
            s_img,
            img_m1_emit,
        )?;
        let txt_m1 = ln_mod_stream_with_i8(txt, txt_mod.m1(), None, 0, s_txt, txt_m1_emit)?;

        let out = self.forward_pre_modulated(
            img,
            &img_m1,
            txt,
            &txt_m1,
            &txt_mod,
            &img_mod_t,
            active_mod_0,
            None,
            None,
            ModEmitMode::Bf16Only,
            ModEmitMode::Bf16Only,
            BlockTailMode::Full,
            rope,
            batch,
            s_img,
            s_txt,
            target_len,
        )?;
        let next_img = out.img.ok_or_else(|| {
            Error::from_reason("Internal error: standalone block forward missing next_img")
        })?;
        let next_txt = out.txt.ok_or_else(|| {
            Error::from_reason("Internal error: standalone block forward missing next_txt")
        })?;
        Ok((next_img, next_txt))
    }

    /// Forward pass using pre-modulated `(img_m1, txt_m1)` inputs and precomputed AdaLN
    /// parameters, fusing post-attention residual add with pre-MLP norm+mod (+ INT8 emission),
    /// fusing MLP `fc1 -> fc2` Base+LoRA+GELU+INT8 emission, and fusing post-MLP residual add
    /// with optional `next_img_mod` / `next_txt_mod` (+ INT8 emission for next block's QKV).
    ///
    /// On the final DiT block:
    /// - [`BlockTailMode::LastFullImg`] skips dead `txt` post-attn/MLP and omits the unused
    ///   `h_out` buffer on the final `gated_add_ln_mod`.
    /// - [`BlockTailMode::LastTargetOnly`] additionally skips `add_q_proj` and trims `to_q`,
    ///   SDPA queries, `to_out`, `img_mlp`, and `norm_out` to `[0..target_len]`.
    #[allow(clippy::too_many_arguments)]
    fn forward_pre_modulated(
        &self,
        img: &MxArray,
        img_m1: &ModulatedAct,
        txt: &MxArray,
        txt_m1: &ModulatedAct,
        txt_mod: &Mod6Params,
        img_mod_t: &Mod6Params,
        img_mod_0: Option<&Mod6Params>,
        next_img_mod: Option<NextImgMod<'_>>,
        next_txt_mod: Option<ModPair<'_>>,
        next_img_emit: ModEmitMode,
        next_txt_emit: ModEmitMode,
        tail_mode: BlockTailMode,
        rope: &QwenRopeEmbeddings,
        batch: i64,
        s_img: i64,
        s_txt: i64,
        target_len: i64,
    ) -> Result<BlockStepOutputs> {
        let inner_dim = self.num_heads * self.head_dim;
        let attn_scale = 1.0 / (self.head_dim as f64).sqrt();

        if tail_mode == BlockTailMode::LastTargetOnly {
            // Final block trimmed to target image tokens `[0..target_len]`:
            // - Skip `add_q_proj` completely (text queries are dead).
            // - Trim `to_q` input to `[0..target_len]` when `target_len < s_img` (Edit-2511).
            // - Keep full `[txt, img]` keys and values so target tokens attend to all context.
            let (img_q, img_k, img_v) = if target_len < s_img {
                let img_m1_bf16 = img_m1.m.as_ref().ok_or_else(|| {
                    Error::from_reason(
                        "Internal error: missing BF16 img_m1 for trimmed LastTargetOnly to_q",
                    )
                })?;
                let img_q_in = img_m1_bf16.slice_axis(1, 0, target_len)?;
                let img_q = self.to_q.forward(&img_q_in)?;
                let (img_k, img_v) = project_kv(img_m1, &self.to_k, &self.to_v)?;
                (img_q, img_k, img_v)
            } else {
                project_qkv(
                    img_m1,
                    &self.to_q,
                    &self.to_k,
                    &self.to_v,
                    self.img_qkv_lora_down_t.as_ref(),
                )?
            };
            let (txt_k, txt_v) = project_kv(txt_m1, &self.add_k_proj, &self.add_v_proj)?;

            let (img_q_cos_owned, img_q_sin_owned);
            let (img_q_cos_5d, img_q_sin_5d) = if target_len < s_img {
                img_q_cos_owned = rope.img_cos_5d.slice_axis(1, 0, target_len)?;
                img_q_sin_owned = rope.img_sin_5d.slice_axis(1, 0, target_len)?;
                (&img_q_cos_owned, &img_q_sin_owned)
            } else {
                (&rope.img_cos_5d, &rope.img_sin_5d)
            };

            let img_q = img_q.reshape(&[batch, target_len, self.num_heads, self.head_dim])?;
            let img_q = self.norm_q.forward(&img_q)?;
            let img_q = apply_qwen_rope_5d(
                &img_q,
                img_q_cos_5d,
                img_q_sin_5d,
                batch,
                target_len,
                self.num_heads,
                self.head_dim,
            )?;
            let q = img_q.transpose(Some(&[0, 2, 1, 3]))?;

            let img_k = img_k.reshape(&[batch, s_img, self.num_heads, self.head_dim])?;
            let img_k = self.norm_k.forward(&img_k)?;
            let img_k = apply_qwen_rope_5d(
                &img_k,
                &rope.img_cos_5d,
                &rope.img_sin_5d,
                batch,
                s_img,
                self.num_heads,
                self.head_dim,
            )?;
            let txt_k = txt_k.reshape(&[batch, s_txt, self.num_heads, self.head_dim])?;
            let txt_k = self.norm_added_k.forward(&txt_k)?;
            let txt_k = apply_qwen_rope_5d(
                &txt_k,
                &rope.txt_cos_5d,
                &rope.txt_sin_5d,
                batch,
                s_txt,
                self.num_heads,
                self.head_dim,
            )?;
            let k = MxArray::concatenate(&txt_k, &img_k, 1)?.transpose(Some(&[0, 2, 1, 3]))?;

            let txt_v = txt_v.reshape(&[batch, s_txt, self.num_heads, self.head_dim])?;
            let img_v = img_v.reshape(&[batch, s_img, self.num_heads, self.head_dim])?;
            let v = MxArray::concatenate(&txt_v, &img_v, 1)?.transpose(Some(&[0, 2, 1, 3]))?;

            // Asymmetric SDPA: Q `[B, H, target_len, D]`, K/V `[B, H, S_txt + S_img, D]` -> `[B, target_len, C]`.
            let img_attn = sdpa_bshd(&q, &k, &v, attn_scale, batch, target_len, inner_dim)?;

            let img_target_owned;
            let img_target = if target_len < s_img {
                img_target_owned = img.slice_axis(1, 0, target_len)?;
                &img_target_owned
            } else {
                img
            };

            // All tokens in `img_target` have index `< target_len`, so only `t`-modulation applies.
            let img_attn_proj = self.to_out.forward(&img_attn)?;
            let img_m2_emit = Self::mlp_m2_emit_mode(
                &self.img_mlp_fc1,
                batch,
                target_len,
                inner_dim,
                img_target.dtype()?,
            );
            let (img_h, img_m2) = gated_add_ln_mod_stream_with_i8(
                img_target,
                &img_attn_proj,
                &img_mod_t.gate1,
                None,
                Some(img_mod_t.m2()),
                None,
                target_len,
                target_len,
                img_m2_emit,
            )?;
            let img_m2 = img_m2.ok_or_else(|| {
                Error::from_reason("Internal error: missing fused img_m2 from gated_add_ln_mod")
            })?;
            let img_mlp_out = run_mlp_stream(
                &img_m2,
                &self.img_mlp_fc1,
                &self.img_mlp_fc2,
                batch,
                target_len,
                inner_dim,
            )?;

            let (next_img, next_img_m1) = match next_img_mod {
                Some(nm) => (
                    None,
                    Some(ModulatedAct::from_bf16(gated_add_ln_mod_norm_only(
                        &img_h,
                        &img_mlp_out,
                        &img_mod_t.gate2,
                        None,
                        nm.mod_t,
                        None,
                        target_len,
                        target_len,
                    )?)),
                ),
                None => {
                    let (h, n) = gated_add_ln_mod_stream(
                        &img_h,
                        &img_mlp_out,
                        &img_mod_t.gate2,
                        None,
                        None,
                        None,
                        target_len,
                        target_len,
                    )?;
                    (Some(h), n.map(ModulatedAct::from_bf16))
                }
            };

            return Ok(BlockStepOutputs {
                img: next_img,
                next_img_m1,
                txt: None,
                next_txt_m1: None,
            });
        }

        let active_mod_0 = img_mod_0.filter(|_| target_len > 0 && target_len < s_img);

        // 1. QKV projections (1 fused LoRA down_qkv_t GEMM + fused Base+LoRA / prequant INT8)
        let (img_q, img_k, img_v) = project_qkv(
            img_m1,
            &self.to_q,
            &self.to_k,
            &self.to_v,
            self.img_qkv_lora_down_t.as_ref(),
        )?;
        let (txt_q, txt_k, txt_v) = project_qkv(
            txt_m1,
            &self.add_q_proj,
            &self.add_k_proj,
            &self.add_v_proj,
            self.txt_qkv_lora_down_t.as_ref(),
        )?;

        // 2. Joint Dual-Stream QK RMSNorm + 3D Interleaved RoPE + [txt, img] Concat + BHSD Transpose
        let all_native_qk_norms = self.norm_q.is_native_policy()
            && self.norm_k.is_native_policy()
            && self.norm_added_q.is_native_policy()
            && self.norm_added_k.is_native_policy();
        let (q, k, v) = if all_native_qk_norms
            && let Some(qkv) = try_metal_joint_qkv_norm_rope(
                &img_q,
                &img_k,
                &img_v,
                &txt_q,
                &txt_k,
                &txt_v,
                self.norm_q.weight(),
                self.norm_k.weight(),
                self.norm_added_q.weight(),
                self.norm_added_k.weight(),
                rope,
                self.num_heads,
                NORM_EPS,
            )? {
            qkv
        } else {
            let img_q = img_q.reshape(&[batch, s_img, self.num_heads, self.head_dim])?;
            let img_k = img_k.reshape(&[batch, s_img, self.num_heads, self.head_dim])?;
            let img_v = img_v.reshape(&[batch, s_img, self.num_heads, self.head_dim])?;
            let img_q = self.norm_q.forward(&img_q)?;
            let img_k = self.norm_k.forward(&img_k)?;
            let img_q = apply_qwen_rope_5d(
                &img_q,
                &rope.img_cos_5d,
                &rope.img_sin_5d,
                batch,
                s_img,
                self.num_heads,
                self.head_dim,
            )?;
            let img_k = apply_qwen_rope_5d(
                &img_k,
                &rope.img_cos_5d,
                &rope.img_sin_5d,
                batch,
                s_img,
                self.num_heads,
                self.head_dim,
            )?;

            let txt_q = txt_q.reshape(&[batch, s_txt, self.num_heads, self.head_dim])?;
            let txt_k = txt_k.reshape(&[batch, s_txt, self.num_heads, self.head_dim])?;
            let txt_v = txt_v.reshape(&[batch, s_txt, self.num_heads, self.head_dim])?;
            let txt_q = self.norm_added_q.forward(&txt_q)?;
            let txt_k = self.norm_added_k.forward(&txt_k)?;
            let txt_q = apply_qwen_rope_5d(
                &txt_q,
                &rope.txt_cos_5d,
                &rope.txt_sin_5d,
                batch,
                s_txt,
                self.num_heads,
                self.head_dim,
            )?;
            let txt_k = apply_qwen_rope_5d(
                &txt_k,
                &rope.txt_cos_5d,
                &rope.txt_sin_5d,
                batch,
                s_txt,
                self.num_heads,
                self.head_dim,
            )?;

            // Concatenate [txt, img] along sequence axis 1, then transpose [B, S, H, D] -> [B, H, S, D].
            let q = MxArray::concatenate(&txt_q, &img_q, 1)?.transpose(Some(&[0, 2, 1, 3]))?;
            let k = MxArray::concatenate(&txt_k, &img_k, 1)?.transpose(Some(&[0, 2, 1, 3]))?;
            let v = MxArray::concatenate(&txt_v, &img_v, 1)?.transpose(Some(&[0, 2, 1, 3]))?;
            (q, k, v)
        };

        let s_total = s_txt + s_img;
        let attn_out = sdpa_bshd(&q, &k, &v, attn_scale, batch, s_total, inner_dim)?;

        // 3. Image stream: out proj -> fused (gated residual + pre-MLP LN+AdaLN [+ INT8]) ->
        //    MLP (with fused fc1->fc2 GELU+INT8 emission) ->
        //    fused (gated residual + next pre-attn [+ INT8] or final norm_out).
        let img_attn = attn_out.slice_axis(1, s_txt, s_total)?;
        let img_attn_proj = self.to_out.forward(&img_attn)?;
        let img_m2_emit =
            Self::mlp_m2_emit_mode(&self.img_mlp_fc1, batch, s_img, inner_dim, img.dtype()?);
        let (img, img_m2) = gated_add_ln_mod_stream_with_i8(
            img,
            &img_attn_proj,
            &img_mod_t.gate1,
            active_mod_0.map(|m| &m.gate1),
            Some(img_mod_t.m2()),
            active_mod_0.map(Mod6Params::m2),
            target_len,
            s_img,
            img_m2_emit,
        )?;
        let img_m2 = img_m2.ok_or_else(|| {
            Error::from_reason("Internal error: missing fused img_m2 from gated_add_ln_mod")
        })?;
        let img_mlp_out = run_mlp_stream(
            &img_m2,
            &self.img_mlp_fc1,
            &self.img_mlp_fc2,
            batch,
            s_img,
            inner_dim,
        )?;
        let (next_img, next_img_m1) = if tail_mode == BlockTailMode::LastFullImg
            && let Some(nm) = next_img_mod
        {
            (
                None,
                Some(ModulatedAct::from_bf16(gated_add_ln_mod_norm_only(
                    &img,
                    &img_mlp_out,
                    &img_mod_t.gate2,
                    active_mod_0.map(|m| &m.gate2),
                    nm.mod_t,
                    nm.mod_0,
                    target_len,
                    s_img,
                )?)),
            )
        } else {
            let (h, n) = gated_add_ln_mod_stream_with_i8(
                &img,
                &img_mlp_out,
                &img_mod_t.gate2,
                active_mod_0.map(|m| &m.gate2),
                next_img_mod.map(|m| m.mod_t),
                next_img_mod.and_then(|m| m.mod_0),
                target_len,
                s_img,
                next_img_emit,
            )?;
            (Some(h), n)
        };

        // 4. Text stream (skipped completely on the last block where `txt` is dead).
        let (next_txt, next_txt_m1) = if tail_mode != BlockTailMode::Full {
            (None, None)
        } else {
            let txt_attn = attn_out.slice_axis(1, 0, s_txt)?;
            let txt_attn_proj = self.to_add_out.forward(&txt_attn)?;
            let txt_m2_emit =
                Self::mlp_m2_emit_mode(&self.txt_mlp_fc1, batch, s_txt, inner_dim, txt.dtype()?);
            let (txt, txt_m2) = gated_add_ln_mod_stream_with_i8(
                txt,
                &txt_attn_proj,
                &txt_mod.gate1,
                None,
                Some(txt_mod.m2()),
                None,
                0,
                s_txt,
                txt_m2_emit,
            )?;
            let txt_m2 = txt_m2.ok_or_else(|| {
                Error::from_reason("Internal error: missing fused txt_m2 from gated_add_ln_mod")
            })?;
            let txt_mlp_out = run_mlp_stream(
                &txt_m2,
                &self.txt_mlp_fc1,
                &self.txt_mlp_fc2,
                batch,
                s_txt,
                inner_dim,
            )?;
            let (txt, next_txt_m1) = gated_add_ln_mod_stream_with_i8(
                &txt,
                &txt_mlp_out,
                &txt_mod.gate2,
                None,
                next_txt_mod,
                None,
                0,
                s_txt,
                next_txt_emit,
            )?;
            (Some(txt), next_txt_m1)
        };

        Ok(BlockStepOutputs {
            img: next_img,
            next_img_m1,
            txt: next_txt,
            next_txt_m1,
        })
    }

    /// Rebuild lazy fused QKV LoRA down-projection matrices for both image and text streams.
    fn rebuild_qkv_lora_down_t(&mut self) -> Result<()> {
        self.img_qkv_lora_down_t = build_fused_qkv_down_t(&self.to_q, &self.to_k, &self.to_v)?;
        self.txt_qkv_lora_down_t =
            build_fused_qkv_down_t(&self.add_q_proj, &self.add_k_proj, &self.add_v_proj)?;
        Ok(())
    }

    /// Attach matching LoRA adapters for block `block_idx` from `lora`, returning the count attached.
    fn apply_lora(&mut self, block_idx: usize, lora: &LoraCollection) -> usize {
        let prefix = format!("transformer_blocks.{block_idx}");
        let targets: [(&str, &mut LoraLinear); 14] = [
            ("img_mod.1", &mut self.img_mod),
            ("txt_mod.1", &mut self.txt_mod),
            ("attn.to_q", &mut self.to_q),
            ("attn.to_k", &mut self.to_k),
            ("attn.to_v", &mut self.to_v),
            ("attn.to_out.0", &mut self.to_out),
            ("attn.add_q_proj", &mut self.add_q_proj),
            ("attn.add_k_proj", &mut self.add_k_proj),
            ("attn.add_v_proj", &mut self.add_v_proj),
            ("attn.to_add_out", &mut self.to_add_out),
            ("img_mlp.net.0.proj", &mut self.img_mlp_fc1),
            ("img_mlp.net.2", &mut self.img_mlp_fc2),
            ("txt_mlp.net.0.proj", &mut self.txt_mlp_fc1),
            ("txt_mlp.net.2", &mut self.txt_mlp_fc2),
        ];

        let mut attached = 0usize;
        for (suffix, layer) in targets {
            let key = format!("{prefix}.{suffix}");
            if let Some(weights) = lora.get(&key) {
                layer.attach_lora(weights.clone());
                attached += 1;
            }
        }
        attached
    }

    /// Clear all LoRA adapters attached to this block.
    fn clear_lora(&mut self) {
        self.img_mod.clear_lora();
        self.txt_mod.clear_lora();
        self.to_q.clear_lora();
        self.to_k.clear_lora();
        self.to_v.clear_lora();
        self.to_out.clear_lora();
        self.add_q_proj.clear_lora();
        self.add_k_proj.clear_lora();
        self.add_v_proj.clear_lora();
        self.to_add_out.clear_lora();
        self.img_mlp_fc1.clear_lora();
        self.img_mlp_fc2.clear_lora();
        self.txt_mlp_fc1.clear_lora();
        self.txt_mlp_fc2.clear_lora();
        self.img_qkv_lora_down_t = None;
        self.txt_qkv_lora_down_t = None;
    }

    /// Snapshot the currently attached `Option<LoraWeights>` for all 14 projections
    /// plus cached fused QKV LoRA down-projections (O(1) `MxArray` handle clones).
    fn snapshot_lora(&self) -> BlockLoraSnapshot {
        BlockLoraSnapshot {
            layers: [
                self.img_mod.lora().cloned(),
                self.txt_mod.lora().cloned(),
                self.to_q.lora().cloned(),
                self.to_k.lora().cloned(),
                self.to_v.lora().cloned(),
                self.to_out.lora().cloned(),
                self.add_q_proj.lora().cloned(),
                self.add_k_proj.lora().cloned(),
                self.add_v_proj.lora().cloned(),
                self.to_add_out.lora().cloned(),
                self.img_mlp_fc1.lora().cloned(),
                self.img_mlp_fc2.lora().cloned(),
                self.txt_mlp_fc1.lora().cloned(),
                self.txt_mlp_fc2.lora().cloned(),
            ],
            img_qkv_lora_down_t: self.img_qkv_lora_down_t.clone(),
            txt_qkv_lora_down_t: self.txt_qkv_lora_down_t.clone(),
        }
    }

    /// Restore previously snapshotted `Option<LoraWeights>` and fused QKV caches onto this block.
    fn restore_lora(&mut self, snapshot: BlockLoraSnapshot) {
        let [
            img_mod,
            txt_mod,
            to_q,
            to_k,
            to_v,
            to_out,
            add_q_proj,
            add_k_proj,
            add_v_proj,
            to_add_out,
            img_mlp_fc1,
            img_mlp_fc2,
            txt_mlp_fc1,
            txt_mlp_fc2,
        ] = snapshot.layers;
        let pairs: [(&mut LoraLinear, Option<LoraWeights>); 14] = [
            (&mut self.img_mod, img_mod),
            (&mut self.txt_mod, txt_mod),
            (&mut self.to_q, to_q),
            (&mut self.to_k, to_k),
            (&mut self.to_v, to_v),
            (&mut self.to_out, to_out),
            (&mut self.add_q_proj, add_q_proj),
            (&mut self.add_k_proj, add_k_proj),
            (&mut self.add_v_proj, add_v_proj),
            (&mut self.to_add_out, to_add_out),
            (&mut self.img_mlp_fc1, img_mlp_fc1),
            (&mut self.img_mlp_fc2, img_mlp_fc2),
            (&mut self.txt_mlp_fc1, txt_mlp_fc1),
            (&mut self.txt_mlp_fc2, txt_mlp_fc2),
        ];
        for (layer, adapter) in pairs {
            match adapter {
                Some(weights) => layer.attach_lora(weights),
                None => layer.clear_lora(),
            }
        }
        self.img_qkv_lora_down_t = snapshot.img_qkv_lora_down_t;
        self.txt_qkv_lora_down_t = snapshot.txt_qkv_lora_down_t;
    }
}

/// Top-level 60-block Dual-Stream MMDiT transformer (`QwenImageTransformer2DModel`).
pub struct QwenImageTransformer {
    config: QwenImageTransformerConfig,
    img_in: LoraLinear,
    txt_norm: RMSNorm,
    txt_in: LoraLinear,
    time_linear_1: LoraLinear,
    time_linear_2: LoraLinear,
    pos_embed: QwenEmbedRope,
    blocks: Vec<QwenImageTransformerBlock>,
    norm_out_linear: LoraLinear,
    proj_out: LoraLinear,
    /// Cached `t = 0.0` `img_mod` parameters across all blocks when `config.zero_cond_t == true`.
    img_mod_0_cache: Option<ImgMod0Cache>,
}

impl QwenImageTransformer {
    /// Borrow the transformer configuration.
    pub fn config(&self) -> &QwenImageTransformerConfig {
        &self.config
    }

    /// Number of loaded MMDiT transformer blocks.
    pub fn num_layers(&self) -> usize {
        self.blocks.len()
    }

    /// Borrow the 3D multi-axis RoPE generator.
    pub fn pos_embed(&self) -> &QwenEmbedRope {
        &self.pos_embed
    }

    /// Precompute 3D multi-axis RoPE tables for `img_shapes` and `txt_seq_len`.
    pub fn compute_rope(
        &self,
        img_shapes: &[(usize, usize, usize)],
        txt_seq_len: usize,
    ) -> Result<QwenRopeEmbeddings> {
        self.pos_embed.forward(img_shapes, txt_seq_len)
    }

    /// Compute timestep conditioning embedding `[1, inner_dim]` from `t_scalar = sigma in [0.0, 1.0]`.
    pub fn embed_timestep(&self, t_scalar: f32, compute_dtype: DType) -> Result<MxArray> {
        let sin_cos = sinusoidal_timestep_embedding_f32(t_scalar);
        let emb_f32 = MxArray::from_float32(&sin_cos, &[1, TIMESTEP_EMBED_DIM as i64])?;
        let emb = if compute_dtype == DType::Float32 {
            emb_f32
        } else {
            emb_f32.astype(compute_dtype)?
        };
        let h = self.time_linear_1.forward(&emb)?;
        let h = Activations::silu(&h)?;
        self.time_linear_2.forward(&h)
    }

    /// Build and materialize the cached `t = 0.0` image AdaLN modulation table for all blocks
    /// in a single batched `eval_arrays_with_context`.
    fn build_img_mod_0_cache(&self, compute_dtype: DType) -> Result<ImgMod0Cache> {
        let inner_dim = i64::from(self.config.inner_dim());
        let temb_0 = self.embed_timestep(0.0, compute_dtype)?;
        let temb_0_silu = Activations::silu(&temb_0)?;

        let mut mods = Vec::with_capacity(self.blocks.len());
        let mut to_eval: Vec<MxArray> = Vec::with_capacity(self.blocks.len() * 6);
        for block in &self.blocks {
            let raw_0 = block.img_mod.forward(&temb_0_silu)?;
            let mod6 = split_mod6(&raw_0, inner_dim)?;
            to_eval.push(mod6.shift1.clone());
            to_eval.push(mod6.scale1.clone());
            to_eval.push(mod6.gate1.clone());
            to_eval.push(mod6.shift2.clone());
            to_eval.push(mod6.scale2.clone());
            to_eval.push(mod6.gate2.clone());
            mods.push(mod6);
        }

        let refs: Vec<&MxArray> = to_eval.iter().collect();
        MxArray::eval_arrays_with_context(&refs, "qwen_image_img_mod_0_cache")?;

        Ok(ImgMod0Cache {
            dtype: compute_dtype,
            mods,
        })
    }

    /// Project Qwen2.5-VL prompt embeddings through `txt_norm` + `txt_in` ONCE before the
    /// denoising step loop (`[B, S_txt, joint_attention_dim] -> [B, S_txt, inner_dim]`).
    pub fn prepare_text(&self, encoder_hidden_states: &MxArray) -> Result<MxArray> {
        let txt_shape = encoder_hidden_states.shape()?;
        if txt_shape.len() != 3 {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: encoder_hidden_states must be 3D [B, S_txt, C_txt], got {:?}",
                txt_shape.as_ref()
            )));
        }
        let (_b_txt, s_txt, c_txt) = (txt_shape[0], txt_shape[1], txt_shape[2]);
        if s_txt <= 0 {
            return Err(Error::from_reason(
                "QwenImageTransformer: encoder_hidden_states must have non-zero sequence length",
            ));
        }
        if c_txt != i64::from(self.config.joint_attention_dim) {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: encoder_hidden_states dim {c_txt} != config.joint_attention_dim {}",
                self.config.joint_attention_dim
            )));
        }
        let txt_normed = self.txt_norm.forward(encoder_hidden_states)?;
        self.txt_in.forward(&txt_normed)
    }

    /// Precompute all step-level tensors (`img_in`, timestep embedding, all 60 blocks'
    /// AdaLN `txt_mod` & `img_mod(t)` projections, and `norm_out` scale/shift) ONCE per
    /// denoising step so they can be shared across both conditional and unconditional (CFG)
    /// calls to [`Self::forward_prepared`].
    pub fn prepare_step_context(
        &self,
        hidden_states: &MxArray,
        timestep_sigma: f32,
    ) -> Result<StepSharedContext> {
        let img_shape = hidden_states.shape()?;
        if img_shape.len() != 3 {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: hidden_states must be 3D [B, S_img, C], got {:?}",
                img_shape.as_ref()
            )));
        }
        let (batch, s_img, c_in) = (img_shape[0], img_shape[1], img_shape[2]);
        if s_img <= 0 {
            return Err(Error::from_reason(
                "QwenImageTransformer: hidden_states must have non-zero sequence length",
            ));
        }
        if c_in != i64::from(self.config.in_channels) {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: hidden_states channel dim {c_in} != config.in_channels {}",
                self.config.in_channels
            )));
        }

        let compute_dtype = hidden_states.dtype()?;
        let inner_dim = i64::from(self.config.inner_dim());

        let img_in_hidden = self.img_in.forward(hidden_states)?;
        let temb_t = self.embed_timestep(timestep_sigma, compute_dtype)?;
        let temb_t_silu = Activations::silu(&temb_t)?;

        let mut block_txt_mods = Vec::with_capacity(self.blocks.len());
        let mut block_img_mods_t = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            let txt_mod_raw = block.txt_mod.forward(&temb_t_silu)?;
            block_txt_mods.push(split_mod6(&txt_mod_raw, inner_dim)?);
            let img_mod_t_raw = block.img_mod.forward(&temb_t_silu)?;
            block_img_mods_t.push(split_mod6(&img_mod_t_raw, inner_dim)?);
        }

        // CRITICAL: in `norm_out`, `scale` is the FIRST half (0..inner_dim) and `shift` is
        // the SECOND half (inner_dim..2*inner_dim).
        let norm_out_params = self.norm_out_linear.forward(&temb_t_silu)?;
        let norm_out_chunks = norm_out_params.split(2, Some(-1))?;
        if norm_out_chunks.len() != 2 {
            return Err(Error::from_reason(format!(
                "Expected 2 norm_out modulation chunks, got {}",
                norm_out_chunks.len()
            )));
        }
        let norm_out_scale_plus_one = metal_ops_available();
        let norm_out_scale_raw = norm_out_chunks[0].reshape(&[1, 1, inner_dim])?;
        let norm_out_scale = if norm_out_scale_plus_one {
            norm_out_scale_raw
        } else {
            norm_out_scale_raw.add_scalar(1.0)?
        };
        let norm_out_shift = norm_out_chunks[1].reshape(&[1, 1, inner_dim])?;

        Ok(StepSharedContext {
            img_in_hidden,
            temb_t_silu,
            block_txt_mods,
            block_img_mods_t,
            norm_out_scale,
            norm_out_shift,
            norm_out_scale_plus_one,
            batch,
            s_img,
            compute_dtype,
        })
    }

    /// Run the 60-block Dual-Stream MMDiT backbone and output head using precomputed
    /// `step_ctx` ([`Self::prepare_step_context`]), pre-projected text embeddings
    /// `txt_projected` ([`Self::prepare_text`]), and precomputed 3D RoPE tables `rope`
    /// ([`Self::compute_rope`]), returning predictions for all `s_img` tokens.
    pub fn forward_prepared(
        &self,
        step_ctx: &StepSharedContext,
        txt_projected: &MxArray,
        rope: &QwenRopeEmbeddings,
        target_img_tokens: usize,
    ) -> Result<MxArray> {
        self.forward_prepared_impl(step_ctx, txt_projected, rope, target_img_tokens, false)
    }

    /// Like [`Self::forward_prepared`], but trims the final DiT block and `proj_out` head
    /// strictly to `[0..target_img_tokens]` target tokens (skipping dead `add_q_proj`,
    /// dead reference-token queries in SDPA, and dead reference-token MLP/output work on
    /// `Qwen-Image-Edit-2511`).
    pub fn forward_prepared_target_only(
        &self,
        step_ctx: &StepSharedContext,
        txt_projected: &MxArray,
        rope: &QwenRopeEmbeddings,
        target_img_tokens: usize,
    ) -> Result<MxArray> {
        self.forward_prepared_impl(step_ctx, txt_projected, rope, target_img_tokens, true)
    }

    fn forward_prepared_impl(
        &self,
        step_ctx: &StepSharedContext,
        txt_projected: &MxArray,
        rope: &QwenRopeEmbeddings,
        target_img_tokens: usize,
        target_only: bool,
    ) -> Result<MxArray> {
        let inner_dim = i64::from(self.config.inner_dim());
        let s_img = step_ctx.s_img;
        if target_img_tokens == 0 || target_img_tokens > s_img as usize {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: target_img_tokens {target_img_tokens} out of range 1..={s_img}"
            )));
        }

        let txt_shape = txt_projected.shape()?;
        if txt_shape.len() != 3 {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: txt_projected must be 3D [B, S_txt, inner_dim], got {:?}",
                txt_shape.as_ref()
            )));
        }
        let (b_txt, s_txt, c_txt) = (txt_shape[0], txt_shape[1], txt_shape[2]);
        if b_txt != step_ctx.batch {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: batch mismatch between hidden_states ({}) and txt_projected ({b_txt})",
                step_ctx.batch
            )));
        }
        if s_txt <= 0 {
            return Err(Error::from_reason(
                "QwenImageTransformer: txt_projected must have non-zero sequence length",
            ));
        }
        if c_txt != inner_dim {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: txt_projected dim {c_txt} != inner_dim {inner_dim}"
            )));
        }
        if rope.img_cos.shape_at(1)? != s_img {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: rope.img_cos seq_len {} != hidden_states seq_len {s_img}",
                rope.img_cos.shape_at(1)?
            )));
        }
        if rope.txt_cos.shape_at(1)? != s_txt {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: rope.txt_cos seq_len {} != txt_projected seq_len {s_txt}",
                rope.txt_cos.shape_at(1)?
            )));
        }

        let use_zero_cond_t = self.config.zero_cond_t && target_img_tokens < s_img as usize;
        let fallback_img_mod_0: Option<Vec<Mod6Params>> = if use_zero_cond_t
            && !self.img_mod_0_cache.as_ref().is_some_and(|cache| {
                cache.dtype == step_ctx.compute_dtype && cache.mods.len() == self.blocks.len()
            }) {
            let temb_0 = self.embed_timestep(0.0, step_ctx.compute_dtype)?;
            let temb_0_silu = Activations::silu(&temb_0)?;
            let mut mods = Vec::with_capacity(self.blocks.len());
            for block in &self.blocks {
                let raw_0 = block.img_mod.forward(&temb_0_silu)?;
                mods.push(split_mod6(&raw_0, inner_dim)?);
            }
            Some(mods)
        } else {
            None
        };
        let img_mod_0_slice: Option<&[Mod6Params]> = if use_zero_cond_t {
            if let Some(ref mods) = fallback_img_mod_0 {
                Some(mods.as_slice())
            } else {
                self.img_mod_0_cache.as_ref().map(|c| c.mods.as_slice())
            }
        } else {
            None
        };

        let mut img = step_ctx.img_in_hidden.clone();
        let mut txt = if txt_projected.dtype()? == step_ctx.compute_dtype {
            txt_projected.clone()
        } else {
            txt_projected.astype(step_ctx.compute_dtype)?
        };
        let target_len = target_img_tokens as i64;
        let norm_out_pair = ModPair {
            scale: &step_ctx.norm_out_scale,
            shift: &step_ctx.norm_out_shift,
            scale_plus_one: step_ctx.norm_out_scale_plus_one,
        };

        let img_modulated = if self.blocks.is_empty() {
            if target_only && target_len < s_img {
                let img_target = img.slice_axis(1, 0, target_len)?;
                ln_mod_stream(&img_target, norm_out_pair, None, target_len, target_len)?
            } else {
                ln_mod_stream(&img, norm_out_pair, None, target_len, s_img)?
            }
        } else {
            let num_layers = self.blocks.len();
            let first_is_last = num_layers == 1;
            let first_mod_0 = img_mod_0_slice
                .map(|s| &s[0])
                .filter(|_| target_len > 0 && target_len < s_img);
            let first_img_emit = self.blocks[0].img_m1_emit_mode(
                first_is_last,
                target_only,
                step_ctx.batch,
                s_img,
                target_len,
                inner_dim,
                img.dtype()?,
            );
            let first_txt_emit = self.blocks[0].txt_m1_emit_mode(
                first_is_last,
                target_only,
                step_ctx.batch,
                s_txt,
                inner_dim,
                txt.dtype()?,
            );
            let mut img_m1 = ln_mod_stream_with_i8(
                &img,
                step_ctx.block_img_mods_t[0].m1(),
                first_mod_0.map(Mod6Params::m1),
                target_len,
                s_img,
                first_img_emit,
            )?;
            let mut txt_m1 = ln_mod_stream_with_i8(
                &txt,
                step_ctx.block_txt_mods[0].m1(),
                None,
                0,
                s_txt,
                first_txt_emit,
            )?;

            let mut final_img_modulated: Option<MxArray> = None;

            for (i, block) in self.blocks.iter().enumerate() {
                let is_last = i + 1 == num_layers;
                let tail_mode = if !is_last {
                    BlockTailMode::Full
                } else if target_only {
                    BlockTailMode::LastTargetOnly
                } else {
                    BlockTailMode::LastFullImg
                };
                let cur_mod_0 = img_mod_0_slice
                    .map(|s| &s[i])
                    .filter(|_| target_len > 0 && target_len < s_img);

                let (next_img_mod, next_txt_mod, next_img_emit, next_txt_emit) = if is_last {
                    // On the final block, fuse `img = img + img_mlp_out * gate2` directly with
                    // output-head `norm_out`. When `zero_cond_t` is active for `gate2` in full
                    // mode, pass `norm_out_pair` for both `t` and `0` slots so `gate2` applies
                    // `zero_cond_t` while `norm_out` stays uniform across all tokens.
                    (
                        Some(NextImgMod {
                            mod_t: norm_out_pair,
                            mod_0: if target_only {
                                None
                            } else {
                                cur_mod_0.map(|_| norm_out_pair)
                            },
                        }),
                        None,
                        ModEmitMode::Bf16Only,
                        ModEmitMode::Bf16Only,
                    )
                } else {
                    let next_is_last = i + 2 == num_layers;
                    let next_mod_0 = img_mod_0_slice
                        .map(|s| &s[i + 1])
                        .filter(|_| target_len > 0 && target_len < s_img);
                    let next_img_emit = self.blocks[i + 1].img_m1_emit_mode(
                        next_is_last,
                        target_only,
                        step_ctx.batch,
                        s_img,
                        target_len,
                        inner_dim,
                        step_ctx.compute_dtype,
                    );
                    let next_txt_emit = self.blocks[i + 1].txt_m1_emit_mode(
                        next_is_last,
                        target_only,
                        step_ctx.batch,
                        s_txt,
                        inner_dim,
                        step_ctx.compute_dtype,
                    );
                    (
                        Some(NextImgMod {
                            mod_t: step_ctx.block_img_mods_t[i + 1].m1(),
                            mod_0: next_mod_0.map(Mod6Params::m1),
                        }),
                        Some(step_ctx.block_txt_mods[i + 1].m1()),
                        next_img_emit,
                        next_txt_emit,
                    )
                };

                let step_out = block.forward_pre_modulated(
                    &img,
                    &img_m1,
                    &txt,
                    &txt_m1,
                    &step_ctx.block_txt_mods[i],
                    &step_ctx.block_img_mods_t[i],
                    cur_mod_0,
                    next_img_mod,
                    next_txt_mod,
                    next_img_emit,
                    next_txt_emit,
                    tail_mode,
                    rope,
                    step_ctx.batch,
                    s_img,
                    s_txt,
                    target_len,
                )?;

                if is_last {
                    final_img_modulated = step_out.next_img_m1.and_then(|act| act.m);
                } else {
                    img = step_out
                        .img
                        .ok_or_else(|| Error::from_reason("Internal error: missing next_img"))?;
                    img_m1 = step_out.next_img_m1.ok_or_else(|| {
                        Error::from_reason("Internal error: missing fused next_img_m1")
                    })?;
                    txt = step_out
                        .txt
                        .ok_or_else(|| Error::from_reason("Internal error: missing next_txt"))?;
                    txt_m1 = step_out.next_txt_m1.ok_or_else(|| {
                        Error::from_reason("Internal error: missing fused next_txt_m1")
                    })?;

                    if (i + 1) % EVAL_BLOCK_INTERVAL == 0 {
                        let mut eval_refs: Vec<&MxArray> = Vec::with_capacity(8);
                        eval_refs.push(&img);
                        img_m1.push_eval_refs(&mut eval_refs);
                        eval_refs.push(&txt);
                        txt_m1.push_eval_refs(&mut eval_refs);
                        MxArray::async_eval_arrays_with_context(
                            &eval_refs,
                            "qwen_image_transformer_block",
                        )?;
                    }
                }
            }

            final_img_modulated
                .ok_or_else(|| Error::from_reason("Internal error: missing final_img_modulated"))?
        };

        // Output head (`proj_out`; `AdaLayerNormContinuous` already fused into last block)
        self.proj_out.forward(&img_modulated)
    }

    /// Run a single denoising velocity prediction through the 60-block Dual-Stream MMDiT.
    ///
    /// # Arguments
    /// * `hidden_states` - Patchified noisy latent tokens `[B, S_img_total, in_channels]` (BF16).
    ///   For Edit-2511 with reference images, target image tokens occupy `[:target_img_tokens]`
    ///   followed by reference image tokens `[target_img_tokens:]`.
    /// * `encoder_hidden_states` - Qwen2.5-VL prompt embeddings `[B, S_txt, joint_attention_dim]` (BF16).
    /// * `timestep_sigma` - Diffusion sigma in `[0.0, 1.0]` (`timestep / 1000.0`).
    /// * `img_shapes` - Per-image `(frames, height_patches, width_patches)` tuples;
    ///   `img_shapes[0]` is the target image being denoised.
    pub fn forward(
        &self,
        hidden_states: &MxArray,
        encoder_hidden_states: &MxArray,
        timestep_sigma: f32,
        img_shapes: &[(usize, usize, usize)],
    ) -> Result<MxArray> {
        if img_shapes.is_empty() {
            return Err(Error::from_reason(
                "QwenImageTransformer::forward requires at least one entry in img_shapes",
            ));
        }

        let target_img_tokens = img_shapes[0]
            .0
            .checked_mul(img_shapes[0].1)
            .and_then(|fh| fh.checked_mul(img_shapes[0].2))
            .ok_or_else(|| {
                Error::from_reason("QwenImageTransformer: target_img_tokens overflow")
            })?;
        if target_img_tokens == 0 {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: target img_shapes[0] {:?} has zero tokens",
                img_shapes[0]
            )));
        }

        let expected_img_tokens: usize = img_shapes
            .iter()
            .try_fold(0usize, |acc, &(f, h, w)| {
                f.checked_mul(h)
                    .and_then(|fh| fh.checked_mul(w))
                    .and_then(|n| acc.checked_add(n))
            })
            .ok_or_else(|| {
                Error::from_reason("QwenImageTransformer: total image token count overflow")
            })?;

        let step_ctx = self.prepare_step_context(hidden_states, timestep_sigma)?;
        if step_ctx.s_img as usize != expected_img_tokens {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: hidden_states seq_len {} does not match img_shapes total tokens {expected_img_tokens}",
                step_ctx.s_img
            )));
        }

        let txt_shape = encoder_hidden_states.shape()?;
        if txt_shape.len() != 3 {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: encoder_hidden_states must be 3D [B, S_txt, C_txt], got {:?}",
                txt_shape.as_ref()
            )));
        }
        let (b_txt, s_txt) = (txt_shape[0], txt_shape[1]);
        if b_txt != step_ctx.batch {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: batch mismatch between hidden_states ({}) and encoder_hidden_states ({b_txt})",
                step_ctx.batch
            )));
        }

        let enc_owned;
        let enc_in = if encoder_hidden_states.dtype()? == step_ctx.compute_dtype {
            encoder_hidden_states
        } else {
            enc_owned = encoder_hidden_states.astype(step_ctx.compute_dtype)?;
            &enc_owned
        };

        let txt_projected = self.prepare_text(enc_in)?;
        let rope = self.compute_rope(img_shapes, s_txt as usize)?;
        self.forward_prepared(&step_ctx, &txt_projected, &rope, target_img_tokens)
    }

    /// Detach LoRA adapters from every linear layer without rebuilding `img_mod_0_cache`.
    fn clear_lora_layers(&mut self) {
        self.img_in.clear_lora();
        self.txt_in.clear_lora();
        self.time_linear_1.clear_lora();
        self.time_linear_2.clear_lora();
        self.norm_out_linear.clear_lora();
        self.proj_out.clear_lora();
        for block in &mut self.blocks {
            block.clear_lora();
        }
    }

    /// Rebuild and batch-evaluate all blocks' fused QKV LoRA `down_t` matrices in a single eval.
    fn rebuild_qkv_lora_down_caches(&mut self) -> Result<()> {
        let mut to_eval: Vec<MxArray> = Vec::with_capacity(self.blocks.len() * 2);
        for block in &mut self.blocks {
            block.rebuild_qkv_lora_down_t()?;
            if let Some((ref m, _)) = block.img_qkv_lora_down_t {
                to_eval.push(m.clone());
            }
            if let Some((ref m, _)) = block.txt_qkv_lora_down_t {
                to_eval.push(m.clone());
            }
        }
        if !to_eval.is_empty() {
            let refs: Vec<&MxArray> = to_eval.iter().collect();
            MxArray::eval_arrays_with_context(&refs, "qwen_image_qkv_lora_down_cache")?;
            crate::array::memory::synchronize_checked("qwen_image_qkv_lora_down_cache")?;
        }
        Ok(())
    }

    /// Validate and attach LoRA adapters to every matching layer without touching `img_mod_0_cache`.
    fn apply_lora_layers(&mut self, lora: &LoraCollection) -> Result<usize> {
        let validated = validate_lora_collection(&self.config, lora)?;
        self.clear_lora_layers();

        let mut attached = 0usize;
        let top_level: [(&str, &mut LoraLinear); 6] = [
            ("img_in", &mut self.img_in),
            ("txt_in", &mut self.txt_in),
            (
                "time_text_embed.timestep_embedder.linear_1",
                &mut self.time_linear_1,
            ),
            (
                "time_text_embed.timestep_embedder.linear_2",
                &mut self.time_linear_2,
            ),
            ("norm_out.linear", &mut self.norm_out_linear),
            ("proj_out", &mut self.proj_out),
        ];
        for (key, layer) in top_level {
            if let Some(weights) = lora.get(key) {
                layer.attach_lora(weights.clone());
                attached += 1;
            }
        }

        for (i, block) in self.blocks.iter_mut().enumerate() {
            attached += block.apply_lora(i, lora);
        }

        if attached == 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "No LoRA adapters matched QwenImageTransformer ({} available in collection)",
                    lora.len()
                ),
            ));
        }
        debug_assert_eq!(attached, validated);
        self.rebuild_qkv_lora_down_caches()?;
        Ok(attached)
    }

    /// Snapshot every layer's currently attached `Option<LoraWeights>` (O(1) handle clones).
    fn snapshot_lora_layers(&self) -> ([Option<LoraWeights>; 6], Vec<BlockLoraSnapshot>) {
        let top = [
            self.img_in.lora().cloned(),
            self.txt_in.lora().cloned(),
            self.time_linear_1.lora().cloned(),
            self.time_linear_2.lora().cloned(),
            self.norm_out_linear.lora().cloned(),
            self.proj_out.lora().cloned(),
        ];
        let blocks = self.blocks.iter().map(|b| b.snapshot_lora()).collect();
        (top, blocks)
    }

    /// Restore a previously snapshotted set of per-layer `Option<LoraWeights>`.
    fn restore_lora_layers(
        &mut self,
        snapshot: ([Option<LoraWeights>; 6], Vec<BlockLoraSnapshot>),
    ) {
        let (
            [
                img_in,
                txt_in,
                time_linear_1,
                time_linear_2,
                norm_out_linear,
                proj_out,
            ],
            block_snapshots,
        ) = snapshot;
        let top: [(&mut LoraLinear, Option<LoraWeights>); 6] = [
            (&mut self.img_in, img_in),
            (&mut self.txt_in, txt_in),
            (&mut self.time_linear_1, time_linear_1),
            (&mut self.time_linear_2, time_linear_2),
            (&mut self.norm_out_linear, norm_out_linear),
            (&mut self.proj_out, proj_out),
        ];
        for (layer, adapter) in top {
            match adapter {
                Some(weights) => layer.attach_lora(weights),
                None => layer.clear_lora(),
            }
        }
        for (block, snap) in self.blocks.iter_mut().zip(block_snapshots) {
            block.restore_lora(snap);
        }
    }

    /// Attach all matching LoRA adapters from `lora` across the transformer, replacing any
    /// previously attached LoRA and refreshing the cached `img_mod_0` table if active.
    ///
    /// Validates every matching adapter's `(out_features, in_features)` dimensions against
    /// `self.config` and is atomic on failure: if validation, layer attachment, or rebuilding
    /// `img_mod_0_cache` returns an error, the previous layer adapters and `img_mod_0_cache`
    /// are restored untouched before returning `Err`.
    ///
    /// Returns the number of linear projections that received an adapter (e.g. `720` for
    /// LightX2V Lightning 4-step / 8-step LoRAs).
    pub fn apply_lora(&mut self, lora: &LoraCollection) -> Result<usize> {
        validate_lora_collection(&self.config, lora)?;

        let prev_cache_dtype = self.img_mod_0_cache.as_ref().map(|c| c.dtype);
        let prev_lora = self.snapshot_lora_layers();

        let attached = match self.apply_lora_layers(lora) {
            Ok(attached) => attached,
            Err(err) => {
                self.restore_lora_layers(prev_lora);
                return Err(err);
            }
        };

        if self.config.zero_cond_t {
            if let Some(dtype) = prev_cache_dtype {
                match self.build_img_mod_0_cache(dtype) {
                    Ok(new_cache) => self.img_mod_0_cache = Some(new_cache),
                    Err(err) => {
                        self.restore_lora_layers(prev_lora);
                        return Err(err);
                    }
                }
            } else {
                self.img_mod_0_cache = None;
            }
        }

        info!(
            "Attached {attached} LoRA adapters to QwenImageTransformer ({} available in collection)",
            lora.len()
        );
        Ok(attached)
    }

    /// Detach all active LoRA adapters from every linear projection in the transformer
    /// and refresh the cached `img_mod_0` table if active.
    pub fn clear_lora(&mut self) {
        self.clear_lora_layers();
        if self.config.zero_cond_t
            && let Some(prev) = self.img_mod_0_cache.take()
        {
            self.img_mod_0_cache = self.build_img_mod_0_cache(prev.dtype).ok();
        }
    }

    /// Load a `QwenImageTransformer` directly from a `.gguf` checkpoint file.
    ///
    /// Supports mixed-precision Unsloth / llama.cpp GGUFs containing `Q5_K`, `Q6_K`, `Q8_0`,
    /// `Q4_K`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `BF16`, `F16`, `F32`, and other MLX-supported
    /// GGUF quantization formats. Automatically enables `config.zero_cond_t = true` when the
    /// `__index_timestep_zero__` sentinel tensor is present (Qwen-Image-Edit-2511).
    pub fn from_gguf<P: AsRef<Path>>(
        gguf_path: P,
        config: Option<QwenImageTransformerConfig>,
    ) -> Result<Self> {
        Self::from_gguf_with_lora(gguf_path.as_ref(), config, None)
    }

    /// Load a `QwenImageTransformer` from a `.gguf` checkpoint file and attach an optional
    /// [`LoraCollection`] before computing the cached `img_mod_0` (`t = 0.0`) table.
    ///
    /// Opens the GGUF file once via `gguf_read::open_file`, parses its header and validates
    /// tensor bounds against that exact open handle, then reads all tensors from the same
    /// handle (no reopen TOCTOU window).
    pub(crate) fn from_gguf_with_lora(
        gguf_path: &Path,
        config: Option<QwenImageTransformerConfig>,
        lora: Option<&LoraCollection>,
    ) -> Result<Self> {
        let file = open_file(gguf_path).map_err(|e| {
            Error::from_reason(format!(
                "Failed to open Qwen-Image GGUF {}: {e}",
                gguf_path.display()
            ))
        })?;
        let meta = file.metadata().map_err(|e| {
            Error::from_reason(format!(
                "Failed to stat Qwen-Image GGUF {}: {e}",
                gguf_path.display()
            ))
        })?;
        let file_len = meta.len();
        let mut gguf = parse_gguf_reader(BufReader::with_capacity(64 * 1024, &file))?;

        // Detect `zero_cond_t` from the 0-dim `__index_timestep_zero__` sentinel tensor
        // BEFORE filtering out empty sentinel descriptors.
        let has_zero_cond_t = gguf.tensors.iter().any(|t| t.name == ZERO_COND_T_SENTINEL);

        let mut cfg = config.unwrap_or_else(|| {
            let mut default_cfg = QwenImageTransformerConfig::default();
            if let Some(inferred_layers) = infer_num_layers_from_gguf(&gguf) {
                default_cfg.num_layers = inferred_layers;
            }
            default_cfg
        });
        if has_zero_cond_t {
            cfg.zero_cond_t = true;
        }

        // Validate optional LoRA up front before reading 14–17 GB of transformer weights.
        if let Some(lora_collection) = lora {
            validate_lora_collection(&cfg, lora_collection)?;
        }

        let compute_dtype = DType::BFloat16;

        // Filter out zero-element sentinel tensors (e.g. `__index_timestep_zero__`) so
        // `read_gguf_tensors_consuming` only plans non-empty tensor bands.
        gguf.tensors.retain(|t| !t.is_empty_sentinel());
        gguf.tensor_count = gguf.tensors.len() as u64;
        check_tensor_bounds(&gguf, file_len, gguf_path)?;

        // Plan backend-optimal K-quant Tiled64 layout:
        // - CUDA (6 native K-quant modes) & Metal NAX (M5+): Tiled64
        // - Non-NAX Apple Silicon (M1–M4) & CPU: RowMajor (`portable_kquant_matmul` 64x64x32 MMA)
        let mut tiled_gguf_names = BTreeSet::new();
        for t in &gguf.tensors {
            if t.name.ends_with(".weight")
                && let Some(mode) = gguf_kquant_per_layer_mode(t.tensor_type)
                && should_tile_kquant_for_dit(mode)
            {
                let shape = t.mlx_shape();
                if shape.len() == 2 && kquant_tileable(shape[0], shape[1]) {
                    tiled_gguf_names.insert(t.name.clone());
                }
            }
        }

        let handle = GgufFileHandle {
            path: gguf_path.to_path_buf(),
            file,
            header: Arc::new(gguf),
            len: file_len,
            stat: ShardIdentity::from_metadata(&meta),
            identity: GgufFileIdentity {
                path: gguf_path.to_path_buf(),
                source_identity: source_file_identity_digest(gguf_path, &meta),
                header_digest: [0u8; 32],
            },
        };

        let plan = ImportPlan {
            role: OutputRole::Primary,
            import_k_quants: true,
            native_qwen35_layout: false,
            prism: false,
            tie_word_embeddings: false,
            preserve_dtype_keys: HashSet::new(),
            tiled_gguf_names,
            tiled_prefixes: BTreeSet::new(),
            config: None,
            clef_head_config: None,
            asset_copies: Vec::new(),
            strict_asset_copies: false,
            muse_secondary: false,
            ple_shard: None,
            stop_token_ids: Vec::new(),
        };

        let page_cache_mode = PageCacheMode::from_env()?;
        let budget = CudaDeviceBudget::for_current_device();

        info!(
            "Loading QwenImageTransformer from {} ({} tensors, {} layers, zero_cond_t={}, tiled_kquants={})",
            gguf_path.display(),
            handle.header.tensors.len(),
            cfg.num_layers,
            cfg.zero_cond_t,
            plan.tiled_gguf_names.len()
        );

        let raw = read_gguf_tensors_consuming(
            &handle.file,
            &handle,
            &plan,
            RepackBackend::Auto,
            page_cache_mode,
            &ReadConfig::default(),
            &ImportProbe::default(),
            None,
            &budget,
        )?;
        let mut raw_map = raw.map;

        info!(
            "Read QwenImageTransformer GGUF in {:.2}s (gpu_tensors={}, cpu_tensors={}, read_secs={:.2}s)",
            raw.stats.preload_secs,
            raw.stats.gpu_tensors,
            raw.stats.cpu_tensors,
            raw.stats.read_secs
        );

        // Batch-prepare all dense F32/F16 -> BF16 casts and symmetric affine (`Q8_0`/`Q4_0`/`Q5_0`)
        // `-zero_point * scales` bias derivations lazily, then evaluate everything in one batched
        // GPU submission instead of ~1,087 individual syncs. On Metal NAX, skip deriving
        // `{prefix}.biases = -128 * scales` for tileable `Q8_0` weights (`N % 64 == 0 && K % 64 == 0`)
        // because they are repacked into `SplashTiled64Q8` with symmetric zero-point baked in.
        let splash_q8_nax = !cuda_ops_available() && caps().metal_nax;
        let header = &handle.header;
        for t in &header.tensors {
            if matches!(
                t.tensor_type,
                GgufTensorType::BF16 | GgufTensorType::F16 | GgufTensorType::F32
            ) {
                if let Some(arr) = raw_map.get(&t.name)
                    && arr.dtype()? != compute_dtype
                {
                    let cast = arr.astype(compute_dtype)?;
                    raw_map.insert(t.name.clone(), cast);
                }
            } else if t.tensor_type.is_mlx_affine_quantized()
                && let Some(zp) = symmetric_zero_point(t.tensor_type)
            {
                if splash_q8_nax && t.tensor_type == GgufTensorType::Q8_0 {
                    let shape = t.mlx_shape();
                    if shape.len() == 2
                        && shape[0] >= 64
                        && shape[0] % 64 == 0
                        && shape[1] >= 64
                        && shape[1] % 64 == 0
                    {
                        continue;
                    }
                }
                let prefix = t.name.strip_suffix(".weight").unwrap_or(&t.name);
                let biases_key = format!("{prefix}.biases");
                if !raw_map.contains_key(&biases_key)
                    && let Some(scales) = raw_map.get(&format!("{prefix}.scales"))
                {
                    let s_dtype = scales.dtype()?;
                    let derived = scales
                        .astype(DType::Float32)?
                        .mul_scalar(-f64::from(zp))?
                        .astype(s_dtype)?;
                    raw_map.insert(biases_key, derived);
                }
            }
        }

        eval_lazy_batched(&raw_map, "qwen_image_gguf_finalize")?;

        // On CUDA, promote any remaining settled pinned-host arrays (e.g. already-BF16 dense
        // weights/biases/norms from `Route::Dense` that did not require a GPU cast) into
        // CUDA device memory so zero weights stay stuck in host-pinned storage.
        if cuda_ops_available() {
            budget.refresh_from_free();
            let mut promoted_bytes = 0usize;
            for arr in raw_map.values_mut() {
                if !promote_array_with_budget(arr, &mut promoted_bytes, &budget)? {
                    break;
                }
            }
        }

        let tensor_map: HashMap<&str, &GgufTensorInfo> = header
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t))
            .collect();
        let mut pending_splash_eval: Vec<MxArray> = Vec::new();

        // Top-level input & conditioning projections
        let img_in = take_gguf_lora_linear(
            &mut raw_map,
            &tensor_map,
            &plan.tiled_gguf_names,
            "img_in",
            &mut pending_splash_eval,
        )?;
        let txt_norm = take_gguf_rmsnorm(&mut raw_map, "txt_norm.weight", NORM_EPS_F64)?;
        let txt_in = take_gguf_lora_linear(
            &mut raw_map,
            &tensor_map,
            &plan.tiled_gguf_names,
            "txt_in",
            &mut pending_splash_eval,
        )?;
        let time_linear_1 = take_gguf_lora_linear(
            &mut raw_map,
            &tensor_map,
            &plan.tiled_gguf_names,
            "time_text_embed.timestep_embedder.linear_1",
            &mut pending_splash_eval,
        )?;
        let time_linear_2 = take_gguf_lora_linear(
            &mut raw_map,
            &tensor_map,
            &plan.tiled_gguf_names,
            "time_text_embed.timestep_embedder.linear_2",
            &mut pending_splash_eval,
        )?;

        // 60 double-stream MMDiT blocks
        let num_heads = i64::from(cfg.num_attention_heads);
        let head_dim = i64::from(cfg.attention_head_dim);
        let mut blocks = Vec::with_capacity(cfg.num_layers);

        for i in 0..cfg.num_layers {
            let p = format!("transformer_blocks.{i}");
            let block = QwenImageTransformerBlock {
                num_heads,
                head_dim,
                img_mod: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.img_mod.1"),
                    &mut pending_splash_eval,
                )?,
                txt_mod: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.txt_mod.1"),
                    &mut pending_splash_eval,
                )?,
                to_q: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.attn.to_q"),
                    &mut pending_splash_eval,
                )?,
                to_k: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.attn.to_k"),
                    &mut pending_splash_eval,
                )?,
                to_v: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.attn.to_v"),
                    &mut pending_splash_eval,
                )?,
                to_out: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.attn.to_out.0"),
                    &mut pending_splash_eval,
                )?,
                norm_q: take_gguf_rmsnorm(
                    &mut raw_map,
                    &format!("{p}.attn.norm_q.weight"),
                    NORM_EPS_F64,
                )?,
                norm_k: take_gguf_rmsnorm(
                    &mut raw_map,
                    &format!("{p}.attn.norm_k.weight"),
                    NORM_EPS_F64,
                )?,
                add_q_proj: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.attn.add_q_proj"),
                    &mut pending_splash_eval,
                )?,
                add_k_proj: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.attn.add_k_proj"),
                    &mut pending_splash_eval,
                )?,
                add_v_proj: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.attn.add_v_proj"),
                    &mut pending_splash_eval,
                )?,
                to_add_out: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.attn.to_add_out"),
                    &mut pending_splash_eval,
                )?,
                norm_added_q: take_gguf_rmsnorm(
                    &mut raw_map,
                    &format!("{p}.attn.norm_added_q.weight"),
                    NORM_EPS_F64,
                )?,
                norm_added_k: take_gguf_rmsnorm(
                    &mut raw_map,
                    &format!("{p}.attn.norm_added_k.weight"),
                    NORM_EPS_F64,
                )?,
                img_mlp_fc1: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.img_mlp.net.0.proj"),
                    &mut pending_splash_eval,
                )?,
                img_mlp_fc2: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.img_mlp.net.2"),
                    &mut pending_splash_eval,
                )?,
                txt_mlp_fc1: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.txt_mlp.net.0.proj"),
                    &mut pending_splash_eval,
                )?,
                txt_mlp_fc2: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.txt_mlp.net.2"),
                    &mut pending_splash_eval,
                )?,
                img_qkv_lora_down_t: None,
                txt_qkv_lora_down_t: None,
            };
            blocks.push(block);
        }

        // Output head
        let norm_out_linear = take_gguf_lora_linear(
            &mut raw_map,
            &tensor_map,
            &plan.tiled_gguf_names,
            "norm_out.linear",
            &mut pending_splash_eval,
        )?;
        let proj_out = take_gguf_lora_linear(
            &mut raw_map,
            &tensor_map,
            &plan.tiled_gguf_names,
            "proj_out",
            &mut pending_splash_eval,
        )?;

        drop(raw_map);
        if !pending_splash_eval.is_empty() {
            let refs: Vec<&MxArray> = pending_splash_eval.iter().collect();
            MxArray::eval_arrays_with_context(&refs, "qwen_image splash tiled64 q8 repack")?;
            crate::array::memory::synchronize_checked("qwen_image splash tiled64 q8 repack")?;
            drop(pending_splash_eval);
        }
        clear_cache();

        let pos_embed = QwenEmbedRope::new(ROPE_THETA, cfg.axes_dims_rope, true);

        let mut model = Self {
            config: cfg,
            img_in,
            txt_norm,
            txt_in,
            time_linear_1,
            time_linear_2,
            pos_embed,
            blocks,
            norm_out_linear,
            proj_out,
            img_mod_0_cache: None,
        };

        if let Some(lora_collection) = lora {
            let attached = model.apply_lora_layers(lora_collection)?;
            info!(
                "Attached {attached} LoRA adapters during QwenImageTransformer load ({} available)",
                lora_collection.len()
            );
        }

        if model.config.zero_cond_t {
            model.img_mod_0_cache = Some(model.build_img_mod_0_cache(compute_dtype)?);
        }

        Ok(model)
    }
}

// ── LoRA Target Introspection & Validation ──────────────────────────────────

/// Return the map of every LoRA-attachable linear projection name in [`QwenImageTransformer`]
/// to its expected `(out_features, in_features)` weight shape.
pub fn known_lora_target_dims(config: &QwenImageTransformerConfig) -> HashMap<String, (i64, i64)> {
    let inner = i64::from(config.inner_dim());
    let in_ch = i64::from(config.in_channels);
    let out_ch = i64::from(config.out_channels)
        * i64::from(config.patch_size)
        * i64::from(config.patch_size);
    let txt_dim = i64::from(config.joint_attention_dim);
    let mlp_hidden = inner * 4;

    let mut dims = HashMap::with_capacity(6 + config.num_layers * 14);
    dims.insert("img_in".to_string(), (inner, in_ch));
    dims.insert("txt_in".to_string(), (inner, txt_dim));
    dims.insert(
        "time_text_embed.timestep_embedder.linear_1".to_string(),
        (inner, TIMESTEP_EMBED_DIM as i64),
    );
    dims.insert(
        "time_text_embed.timestep_embedder.linear_2".to_string(),
        (inner, inner),
    );
    dims.insert("norm_out.linear".to_string(), (inner * 2, inner));
    dims.insert("proj_out".to_string(), (out_ch, inner));

    for i in 0..config.num_layers {
        let p = format!("transformer_blocks.{i}");
        dims.insert(format!("{p}.img_mod.1"), (inner * 6, inner));
        dims.insert(format!("{p}.txt_mod.1"), (inner * 6, inner));
        dims.insert(format!("{p}.attn.to_q"), (inner, inner));
        dims.insert(format!("{p}.attn.to_k"), (inner, inner));
        dims.insert(format!("{p}.attn.to_v"), (inner, inner));
        dims.insert(format!("{p}.attn.to_out.0"), (inner, inner));
        dims.insert(format!("{p}.attn.add_q_proj"), (inner, inner));
        dims.insert(format!("{p}.attn.add_k_proj"), (inner, inner));
        dims.insert(format!("{p}.attn.add_v_proj"), (inner, inner));
        dims.insert(format!("{p}.attn.to_add_out"), (inner, inner));
        dims.insert(format!("{p}.img_mlp.net.0.proj"), (mlp_hidden, inner));
        dims.insert(format!("{p}.img_mlp.net.2"), (inner, mlp_hidden));
        dims.insert(format!("{p}.txt_mlp.net.0.proj"), (mlp_hidden, inner));
        dims.insert(format!("{p}.txt_mlp.net.2"), (inner, mlp_hidden));
    }

    dims
}

/// Validate a [`LoraCollection`] against a [`QwenImageTransformerConfig`].
///
/// Checks that:
/// - Every adapter has valid 2D `down` `[rank, in_features]` and `up` `[out_features, rank]`
///   matrices with matching positive `rank`.
/// - Every adapter targets a known transformer projection (unknown/misspelled keys are rejected).
/// - Every adapter has exact `(out_features, in_features)` dimensions matching the transformer
///   configuration (`up.shape[0] == out_features` and `down.shape[1] == in_features`).
/// - At least one adapter matches a known projection in the transformer (`matched > 0`).
pub fn validate_lora_collection(
    config: &QwenImageTransformerConfig,
    lora: &LoraCollection,
) -> Result<usize> {
    if lora.is_empty() {
        return Err(Error::new(
            Status::InvalidArg,
            "LoRA collection contains no adapters",
        ));
    }

    let target_dims = known_lora_target_dims(config);
    let mut matched = 0usize;
    let mut unknown_keys: Vec<&str> = Vec::new();

    for (key, weights) in &lora.adapters {
        let down_shape = weights.down.shape()?;
        let up_shape = weights.up.shape()?;
        if down_shape.len() != 2 || up_shape.len() != 2 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "LoRA adapter '{key}' expects 2D down/up matrices, got down={:?}, up={:?}",
                    down_shape.as_ref(),
                    up_shape.as_ref()
                ),
            ));
        }
        if down_shape[0] <= 0 || down_shape[0] != up_shape[1] {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "LoRA adapter '{key}' has invalid rank: down={:?}, up={:?}",
                    down_shape.as_ref(),
                    up_shape.as_ref()
                ),
            ));
        }

        if let Some(&(expected_out, expected_in)) = target_dims.get(key) {
            if up_shape[0] != expected_out || down_shape[1] != expected_in {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "LoRA adapter '{key}' shape mismatch: expected out={expected_out}, in={expected_in}, got up={:?}, down={:?}",
                        up_shape.as_ref(),
                        down_shape.as_ref()
                    ),
                ));
            }
            matched += 1;
        } else {
            unknown_keys.push(key.as_str());
        }
    }

    if !unknown_keys.is_empty() {
        unknown_keys.sort_unstable();
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "LoRA collection contains {} unknown projection(s) not present in QwenImageTransformer (first unknown: '{}')",
                unknown_keys.len(),
                unknown_keys[0]
            ),
        ));
    }

    if matched == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "LoRA collection matched 0 projections in QwenImageTransformer ({} adapters present)",
                lora.len()
            ),
        ));
    }

    Ok(matched)
}

// ── GGUF Parallel Loader Helpers ────────────────────────────────────────────

/// Infer `num_layers` by scanning `transformer_blocks.<idx>.*` names in the GGUF header.
pub(crate) fn infer_num_layers_from_gguf(gguf: &GgufFile) -> Option<usize> {
    let mut max_idx: Option<usize> = None;
    for tensor in &gguf.tensors {
        if let Some(rest) = tensor.name.strip_prefix("transformer_blocks.")
            && let Some((idx_str, _)) = rest.split_once('.')
            && let Ok(idx) = idx_str.parse::<usize>()
        {
            max_idx = Some(max_idx.map_or(idx, |m| m.max(idx)));
        }
    }
    max_idx.map(|m| m + 1)
}

/// Map a ggml K/IQ tensor type to its corresponding MLX [`PerLayerMode`].
fn gguf_kquant_per_layer_mode(ty: GgufTensorType) -> Option<PerLayerMode> {
    match ty {
        GgufTensorType::Q2K => Some(PerLayerMode::Q2K),
        GgufTensorType::Q3K => Some(PerLayerMode::Q3K),
        GgufTensorType::Q4K => Some(PerLayerMode::Q4K),
        GgufTensorType::Q5K => Some(PerLayerMode::Q5K),
        GgufTensorType::Q6K => Some(PerLayerMode::Q6K),
        GgufTensorType::IQ4NL => Some(PerLayerMode::IQ4NL),
        GgufTensorType::IQ4XS => Some(PerLayerMode::IQ4XS),
        GgufTensorType::IQ3S => Some(PerLayerMode::IQ3S),
        GgufTensorType::IQ2XXS => Some(PerLayerMode::IQ2XXS),
        GgufTensorType::IQ2XS => Some(PerLayerMode::IQ2XS),
        GgufTensorType::IQ2S => Some(PerLayerMode::IQ2S),
        GgufTensorType::IQ3XXS => Some(PerLayerMode::IQ3XXS),
        GgufTensorType::IQ1S => Some(PerLayerMode::IQ1S),
        GgufTensorType::IQ1M => Some(PerLayerMode::IQ1M),
        _ => None,
    }
}

/// Whether a 2-D K-quant linear weight in Qwen-Image DiT should be repacked to `Tiled64`.
///
/// - On CUDA: tiles the 6 native K-quant modes (`q3k`, `q4k`, `q5k`, `q6k`, `iq4nl`, `iq4xs`)
///   backed by CUDA Tensor-Core `Tiled64` kernels.
/// - On Metal NAX (M5+): tiles all K-quant modes for the NAX `Tiled64` kernels.
/// - On non-NAX Apple Silicon (M1–M4) and CPU: keeps `RowMajor` so `portable_kquant_matmul`
///   (64×64×32 16-bit MMA) fires for image-token GEMMs (`M = 1024..8192`).
#[inline]
fn should_tile_kquant_for_dit(mode: PerLayerMode) -> bool {
    let c = caps();
    match c.host_gpu {
        HostGpuBackend::Cuda => kquant_mode_tiled_enabled(mode),
        HostGpuBackend::Metal => c.metal_nax,
        HostGpuBackend::None => false,
    }
}

/// Evaluate all unevaluated arrays in `map` in bounded batches (`<= 512 MiB` output per batch).
fn eval_lazy_batched(map: &HashMap<String, MxArray>, context: &str) -> Result<()> {
    let mut batch: Vec<&MxArray> = Vec::new();
    let mut bytes = 0usize;
    for arr in map.values() {
        if arr.is_available() {
            continue;
        }
        bytes = bytes.saturating_add(arr.nbytes());
        batch.push(arr);
        if bytes >= LOAD_EVAL_BATCH_BYTES {
            MxArray::eval_arrays_with_context(&batch, context)?;
            batch.clear();
            bytes = 0;
        }
    }
    if !batch.is_empty() {
        MxArray::eval_arrays_with_context(&batch, context)?;
    }
    Ok(())
}

/// Promote a settled `device < 0` CUDA pinned-host array into GPU device memory (`device >= 0`)
/// within `budget`, clearing MLX's host buffer cache every 256 MiB promoted.
fn promote_array_with_budget(
    arr: &mut MxArray,
    promoted_bytes: &mut usize,
    budget: &CudaDeviceBudget,
) -> Result<bool> {
    if budget.is_exhausted() {
        return Ok(false);
    }
    let host_bytes = arr.cuda_host_bytes();
    if host_bytes == 0 {
        return Ok(true);
    }
    let host_bytes_u64 = host_bytes as u64;
    if !budget.try_reserve(host_bytes_u64) {
        return Ok(!budget.is_exhausted());
    }
    match arr.ensure_cuda_device() {
        Ok(Some(dev)) => {
            *arr = dev;
            *promoted_bytes = promoted_bytes.saturating_add(host_bytes);
            if *promoted_bytes >= CUDA_PROMOTE_FLUSH_BYTES {
                clear_cache();
                *promoted_bytes = 0;
                budget.refresh_from_free();
            }
            Ok(!budget.is_exhausted())
        }
        Ok(None) => {
            budget.mark_exhausted();
            Ok(false)
        }
        Err(err) => {
            budget.release(host_bytes_u64);
            Err(err)
        }
    }
}

/// Extract an already-cast [`RMSNorm`] weight from the preloaded GGUF tensor map.
fn take_gguf_rmsnorm(
    raw_map: &mut HashMap<String, MxArray>,
    weight_key: &str,
    eps: f64,
) -> Result<RMSNorm> {
    let weight = raw_map.remove(weight_key).ok_or_else(|| {
        Error::from_reason(format!(
            "Qwen-Image GGUF is missing required RMSNorm tensor '{weight_key}'"
        ))
    })?;
    RMSNorm::from_weight(&weight, Some(eps))
}

/// Assemble a linear projection (`{prefix}.weight` + optional `{prefix}.bias`) from the
/// preloaded GGUF tensor map into a [`LoraLinear`].
fn take_gguf_lora_linear(
    raw_map: &mut HashMap<String, MxArray>,
    tensor_map: &HashMap<&str, &GgufTensorInfo>,
    tiled_gguf_names: &BTreeSet<String>,
    prefix: &str,
    pending_splash_eval: &mut Vec<MxArray>,
) -> Result<LoraLinear> {
    let weight_key = format!("{prefix}.weight");
    let bias_key = format!("{prefix}.bias");

    let w_info = tensor_map.get(weight_key.as_str()).ok_or_else(|| {
        Error::from_reason(format!(
            "Qwen-Image GGUF is missing required linear weight '{weight_key}'"
        ))
    })?;

    let bias_opt = raw_map.remove(&bias_key);

    // 1. K-quant / IQ-quant (`Q5_K`, `Q6_K`, `Q4_K`, `Q3_K`, `Q2_K`, `IQ*`)
    if let Some(mode) = gguf_kquant_per_layer_mode(w_info.tensor_type) {
        let layout = if tiled_gguf_names.contains(&weight_key) {
            KQuantLayout::Tiled64
        } else {
            KQuantLayout::RowMajor
        };
        let mut ql =
            try_build_kquant_quantized_linear(raw_map, prefix, mode, layout, "qwen_image")?
                .ok_or_else(|| {
                    Error::from_reason(format!(
                        "Failed to build K-quant QuantizedLinear for '{prefix}' ({})",
                        w_info.tensor_type.name()
                    ))
                })?;
        raw_map.remove(&weight_key);
        raw_map.remove(&format!("{prefix}.scales"));
        raw_map.remove(&format!("{prefix}.biases"));
        ql.set_bias(bias_opt);
        return Ok(LoraLinear::from_quantized(ql));
    }

    // 2. MLX affine block quantization (`Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`)
    if w_info.tensor_type.is_mlx_affine_quantized() {
        let (bits, group_size) = match w_info.tensor_type {
            GgufTensorType::Q4_0 | GgufTensorType::Q4_1 => (4, 32),
            GgufTensorType::Q5_0 | GgufTensorType::Q5_1 => (5, 32),
            GgufTensorType::Q8_0 => (8, 32),
            other => {
                return Err(Error::from_reason(format!(
                    "Unsupported affine GGUF type {} for '{weight_key}'",
                    other.name()
                )));
            }
        };

        let weight = raw_map.remove(&weight_key).ok_or_else(|| {
            Error::from_reason(format!(
                "GGUF affine load for '{weight_key}' missing weight array"
            ))
        })?;
        let scales = raw_map.remove(&format!("{prefix}.scales")).ok_or_else(|| {
            Error::from_reason(format!(
                "GGUF affine load for '{weight_key}' missing scales array"
            ))
        })?;

        // On Metal 4 NAX, repack tileable symmetric `Q8_0` weights directly into Splash Tiled64 Q8
        // (dropping row-major `weight` and `scales` once the batched repack eval finishes).
        if w_info.tensor_type == GgufTensorType::Q8_0
            && let Some(sq8) = SplashTiled64Q8Linear::try_repack_from_q8_deferred(
                &weight,
                &scales,
                bias_opt.clone(),
                pending_splash_eval,
            )?
        {
            raw_map.remove(&format!("{prefix}.biases"));
            return Ok(LoraLinear::from_proj(LinearProj::SplashTiled64Q8(sq8)));
        }

        let quant_biases = match raw_map.remove(&format!("{prefix}.biases")) {
            Some(b) => b,
            None if w_info.tensor_type == GgufTensorType::Q8_0 => {
                let s_dtype = scales.dtype()?;
                let derived = scales
                    .astype(DType::Float32)?
                    .mul_scalar(-128.0)?
                    .astype(s_dtype)?;
                pending_splash_eval.push(derived.clone());
                derived
            }
            None => {
                return Err(Error::from_reason(format!(
                    "GGUF affine load for '{weight_key}' missing biases sidecar"
                )));
            }
        };

        let mut ql = QuantizedLinear::new(
            weight,
            scales,
            Some(quant_biases),
            bias_opt,
            group_size,
            bits,
            DEFAULT_QUANT_MODE.to_string(),
        );
        // GGUF Q8_0 is strictly symmetric with zero-point 128 (`biases == -128 * scales`).
        // Set the flag directly instead of running GPU reductions + CPU readbacks per layer.
        if w_info.tensor_type == GgufTensorType::Q8_0 {
            ql = ql.with_q8_symmetric_128(true);
        }
        return Ok(LoraLinear::from_quantized(ql));
    }

    // 3. Microscaling block quantization (`MXFP4`, `NVFP4`, `MXFP8`)
    if w_info.tensor_type.is_mlx_mxfp4_quantized()
        || w_info.tensor_type.is_mlx_nvfp4_quantized()
        || w_info.tensor_type.is_mlx_mxfp8_quantized()
    {
        let (bits, group_size, mode) = match w_info.tensor_type {
            GgufTensorType::MXFP4 => (MXFP4_BITS, MXFP4_GROUP_SIZE, MXFP4_MODE),
            GgufTensorType::NVFP4 => (NVFP4_BITS, NVFP4_GROUP_SIZE, NVFP4_MODE),
            GgufTensorType::MXFP8 => (MXFP8_BITS, MXFP8_GROUP_SIZE, MXFP8_MODE),
            _ => unreachable!(),
        };
        let weight = raw_map.remove(&weight_key).ok_or_else(|| {
            Error::from_reason(format!(
                "GGUF microscaling load for '{weight_key}' missing weight array"
            ))
        })?;
        let scales = raw_map.remove(&format!("{prefix}.scales")).ok_or_else(|| {
            Error::from_reason(format!(
                "GGUF microscaling load for '{weight_key}' missing scales array"
            ))
        })?;
        let ql = QuantizedLinear::new(
            weight,
            scales,
            None,
            bias_opt,
            group_size,
            bits,
            mode.to_string(),
        );
        return Ok(LoraLinear::from_quantized(ql));
    }

    // 4. Unquantized dense weights (`BF16`, `F16`, `F32` — already cast to `compute_dtype`)
    match w_info.tensor_type {
        GgufTensorType::BF16 | GgufTensorType::F16 | GgufTensorType::F32 => {
            let weight = raw_map.remove(&weight_key).ok_or_else(|| {
                Error::from_reason(format!(
                    "GGUF dense load for '{weight_key}' missing weight array"
                ))
            })?;
            let linear = Linear::from_weights(&weight, bias_opt.as_ref())?;
            Ok(LoraLinear::from_linear(linear))
        }
        other => Err(Error::from_reason(format!(
            "Unsupported GGUF tensor type {} for Qwen-Image linear '{weight_key}'",
            other.name()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_deterministic_linear(out_dim: i64, in_dim: i64, seed: f32) -> LoraLinear {
        let w_len = (out_dim * in_dim) as usize;
        let w_data: Vec<f32> = (0..w_len)
            .map(|i| ((i as f32 * 0.037 + seed).sin()) * 0.05)
            .collect();
        let b_data: Vec<f32> = (0..out_dim as usize)
            .map(|i| ((i as f32 * 0.11 + seed).cos()) * 0.01)
            .collect();
        let w = MxArray::from_float32(&w_data, &[out_dim, in_dim]).unwrap();
        let b = MxArray::from_float32(&b_data, &[out_dim]).unwrap();
        LoraLinear::from_linear(Linear::from_weights(&w, Some(&b)).unwrap())
    }

    fn make_tiny_transformer(zero_cond_t: bool) -> QwenImageTransformer {
        let config = QwenImageTransformerConfig {
            in_channels: 8,
            out_channels: 2,
            patch_size: 2,
            num_layers: 2,
            num_attention_heads: 2,
            attention_head_dim: 16,
            joint_attention_dim: 12,
            axes_dims_rope: [4, 6, 6],
            guidance_embeds: false,
            zero_cond_t,
        };
        let inner = i64::from(config.inner_dim()); // 32
        let head_dim = i64::from(config.attention_head_dim); // 16
        let num_heads = i64::from(config.num_attention_heads); // 2
        let txt_dim = i64::from(config.joint_attention_dim); // 12
        let in_ch = i64::from(config.in_channels); // 8
        let mlp_hidden = inner * 4; // 128

        let mut blocks = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let s = (i as f32 + 1.0) * 1.7;
            blocks.push(QwenImageTransformerBlock {
                num_heads,
                head_dim,
                img_mod: make_deterministic_linear(inner * 6, inner, s + 0.1),
                txt_mod: make_deterministic_linear(inner * 6, inner, s + 0.2),
                to_q: make_deterministic_linear(inner, inner, s + 0.3),
                to_k: make_deterministic_linear(inner, inner, s + 0.4),
                to_v: make_deterministic_linear(inner, inner, s + 0.5),
                to_out: make_deterministic_linear(inner, inner, s + 0.6),
                norm_q: RMSNorm::new(head_dim as u32, Some(NORM_EPS_F64)).unwrap(),
                norm_k: RMSNorm::new(head_dim as u32, Some(NORM_EPS_F64)).unwrap(),
                add_q_proj: make_deterministic_linear(inner, inner, s + 0.7),
                add_k_proj: make_deterministic_linear(inner, inner, s + 0.8),
                add_v_proj: make_deterministic_linear(inner, inner, s + 0.9),
                to_add_out: make_deterministic_linear(inner, inner, s + 1.0),
                norm_added_q: RMSNorm::new(head_dim as u32, Some(NORM_EPS_F64)).unwrap(),
                norm_added_k: RMSNorm::new(head_dim as u32, Some(NORM_EPS_F64)).unwrap(),
                img_mlp_fc1: make_deterministic_linear(mlp_hidden, inner, s + 1.1),
                img_mlp_fc2: make_deterministic_linear(inner, mlp_hidden, s + 1.2),
                txt_mlp_fc1: make_deterministic_linear(mlp_hidden, inner, s + 1.3),
                txt_mlp_fc2: make_deterministic_linear(inner, mlp_hidden, s + 1.4),
                img_qkv_lora_down_t: None,
                txt_qkv_lora_down_t: None,
            });
        }

        let mut model = QwenImageTransformer {
            pos_embed: QwenEmbedRope::new(ROPE_THETA, config.axes_dims_rope, true),
            img_in: make_deterministic_linear(inner, in_ch, 0.1),
            txt_norm: RMSNorm::new(txt_dim as u32, Some(NORM_EPS_F64)).unwrap(),
            txt_in: make_deterministic_linear(inner, txt_dim, 0.2),
            time_linear_1: make_deterministic_linear(inner, TIMESTEP_EMBED_DIM as i64, 0.3),
            time_linear_2: make_deterministic_linear(inner, inner, 0.4),
            blocks,
            norm_out_linear: make_deterministic_linear(inner * 2, inner, 0.5),
            proj_out: make_deterministic_linear(in_ch, inner, 0.6),
            img_mod_0_cache: None,
            config,
        };
        if zero_cond_t {
            model.img_mod_0_cache = Some(model.build_img_mod_0_cache(DType::Float32).unwrap());
        }
        model
    }

    #[test]
    fn test_sinusoidal_timestep_embedding_matches_diffusers() {
        // t = 0 -> cos(0) = 1 for first 128, sin(0) = 0 for last 128.
        let emb0 = sinusoidal_timestep_embedding_f32(0.0);
        for i in 0..128 {
            assert!((emb0[i] - 1.0).abs() < 1e-6);
            assert!(emb0[128 + i].abs() < 1e-6);
        }

        // t = 0.5 -> scaled_t = 500.0
        let emb = sinusoidal_timestep_embedding_f32(0.5);
        for &i in &[0usize, 1, 17, 64, 127] {
            let expected_angle = 500.0_f64 * (-(10000.0_f64.ln()) * (i as f64) / 128.0).exp();
            assert!((emb[i] - expected_angle.cos() as f32).abs() < 1e-5);
            assert!((emb[128 + i] - expected_angle.sin() as f32).abs() < 1e-5);
        }
    }

    #[test]
    fn test_tiny_transformer_forward_and_zero_cond_t() {
        let model_standard = make_tiny_transformer(false);
        let model_zero_cond = make_tiny_transformer(true);

        // Single image (1, 2, 2) -> 4 tokens
        let img_single = MxArray::from_float32(
            &(0..4 * 8)
                .map(|i| (i as f32 * 0.17).sin())
                .collect::<Vec<_>>(),
            &[1, 4, 8],
        )
        .unwrap();
        let txt = MxArray::from_float32(
            &(0..5 * 12)
                .map(|i| (i as f32 * 0.23).cos())
                .collect::<Vec<_>>(),
            &[1, 5, 12],
        )
        .unwrap();

        let out_single = model_standard
            .forward(&img_single, &txt, 0.5, &[(1, 2, 2)])
            .unwrap();
        assert_eq!(out_single.shape().unwrap().as_ref(), &[1, 4, 8]);
        let vals = out_single.to_float32_vec().unwrap();
        assert!(vals.iter().all(|v| v.is_finite()));

        // Multi-image (target + reference) -> 8 tokens; zero_cond_t should alter output vs false.
        let img_multi = MxArray::from_float32(
            &(0..8 * 8)
                .map(|i| (i as f32 * 0.13).sin())
                .collect::<Vec<_>>(),
            &[1, 8, 8],
        )
        .unwrap();
        let shapes = [(1, 2, 2), (1, 2, 2)];

        let out_no_zct = model_standard
            .forward(&img_multi, &txt, 0.75, &shapes)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let out_zct = model_zero_cond
            .forward(&img_multi, &txt, 0.75, &shapes)
            .unwrap()
            .to_float32_vec()
            .unwrap();

        assert_eq!(out_zct.len(), 8 * 8);
        assert!(out_zct.iter().all(|v| v.is_finite()));
        let max_diff = out_no_zct
            .iter()
            .zip(out_zct.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff > 1e-4,
            "zero_cond_t=true with ref image should diverge from zero_cond_t=false, got max_diff={max_diff}"
        );
    }

    #[test]
    fn test_prepared_step_context_shared_across_cfg_matches_forward() {
        let model = make_tiny_transformer(true);
        let img = MxArray::from_float32(
            &(0..8 * 8)
                .map(|i| (i as f32 * 0.13).sin())
                .collect::<Vec<_>>(),
            &[1, 8, 8],
        )
        .unwrap();
        let txt_cond = MxArray::from_float32(
            &(0..5 * 12)
                .map(|i| (i as f32 * 0.23).cos())
                .collect::<Vec<_>>(),
            &[1, 5, 12],
        )
        .unwrap();
        let txt_neg = MxArray::from_float32(
            &(0..3 * 12)
                .map(|i| (i as f32 * 0.31).sin())
                .collect::<Vec<_>>(),
            &[1, 3, 12],
        )
        .unwrap();
        let shapes = [(1, 2, 2), (1, 2, 2)];

        let ref_cond = model
            .forward(&img, &txt_cond, 0.6, &shapes)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let ref_neg = model
            .forward(&img, &txt_neg, 0.6, &shapes)
            .unwrap()
            .to_float32_vec()
            .unwrap();

        let prepared_cond = model.prepare_text(&txt_cond).unwrap();
        let prepared_neg = model.prepare_text(&txt_neg).unwrap();
        let rope_cond = model.compute_rope(&shapes, 5).unwrap();
        let rope_neg = model.compute_rope(&shapes, 3).unwrap();
        let step_ctx = model.prepare_step_context(&img, 0.6).unwrap();

        let got_cond = model
            .forward_prepared(&step_ctx, &prepared_cond, &rope_cond, 4)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let got_neg = model
            .forward_prepared(&step_ctx, &prepared_neg, &rope_neg, 4)
            .unwrap()
            .to_float32_vec()
            .unwrap();

        for (a, b) in ref_cond.iter().zip(got_cond.iter()) {
            assert!((a - b).abs() < 1e-6, "cond mismatch: {a} vs {b}");
        }
        for (a, b) in ref_neg.iter().zip(got_neg.iter()) {
            assert!((a - b).abs() < 1e-6, "neg mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn test_apply_and_clear_lora() {
        let mut model = make_tiny_transformer(true);
        let img = MxArray::from_float32(
            &(0..8 * 8)
                .map(|i| (i as f32 * 0.19).sin())
                .collect::<Vec<_>>(),
            &[1, 8, 8],
        )
        .unwrap();
        let txt = MxArray::from_float32(
            &(0..3 * 12)
                .map(|i| (i as f32 * 0.29).cos())
                .collect::<Vec<_>>(),
            &[1, 3, 12],
        )
        .unwrap();
        let shapes = [(1, 2, 2), (1, 2, 2)];

        let base_out = model
            .forward(&img, &txt, 0.5, &shapes)
            .unwrap()
            .to_float32_vec()
            .unwrap();

        let down = MxArray::from_float32(&vec![0.25_f32; 4 * 32], &[4, 32]).unwrap();
        let up = MxArray::from_float32(&vec![0.25_f32; 32 * 4], &[32, 4]).unwrap();
        let adapter = LoraWeights::new(down, up, 1.0).unwrap();

        let mod_down = MxArray::from_float32(&vec![0.1_f32; 4 * 32], &[4, 32]).unwrap();
        let mod_up = MxArray::from_float32(&vec![0.1_f32; 192 * 4], &[192, 4]).unwrap();
        let mod_adapter = LoraWeights::new(mod_down, mod_up, 1.0).unwrap();

        let mut adapters = HashMap::new();
        adapters.insert(
            "transformer_blocks.0.attn.to_q".to_string(),
            adapter.clone(),
        );
        adapters.insert("transformer_blocks.0.img_mod.1".to_string(), mod_adapter);
        adapters.insert("transformer_blocks.1.attn.to_out.0".to_string(), adapter);
        let collection = LoraCollection { adapters };

        let count = model.apply_lora(&collection).unwrap();
        assert_eq!(count, 3);

        // Unmatched LoRA keys must be rejected without clobbering attached LoRA.
        let mut unmatched_map = HashMap::new();
        unmatched_map.insert(
            "nonexistent.layer.proj".to_string(),
            LoraWeights::new(
                MxArray::from_float32(&vec![0.1_f32; 4 * 32], &[4, 32]).unwrap(),
                MxArray::from_float32(&vec![0.1_f32; 32 * 4], &[32, 4]).unwrap(),
                1.0,
            )
            .unwrap(),
        );
        assert!(
            model
                .apply_lora(&LoraCollection {
                    adapters: unmatched_map
                })
                .is_err()
        );

        // Wrong projection shape must be rejected.
        let mut wrong_shape_map = HashMap::new();
        wrong_shape_map.insert(
            "transformer_blocks.0.attn.to_q".to_string(),
            LoraWeights::new(
                MxArray::from_float32(&vec![0.1_f32; 4 * 16], &[4, 16]).unwrap(),
                MxArray::from_float32(&vec![0.1_f32; 32 * 4], &[32, 4]).unwrap(),
                1.0,
            )
            .unwrap(),
        );
        assert!(
            model
                .apply_lora(&LoraCollection {
                    adapters: wrong_shape_map
                })
                .is_err()
        );

        let lora_out = model
            .forward(&img, &txt, 0.5, &shapes)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let diff_with_lora = base_out
            .iter()
            .zip(lora_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            diff_with_lora > 1e-4,
            "LoRA should affect transformer output, got max_diff={diff_with_lora}"
        );

        // Cached img_mod_0 after apply_lora must match uncached computation exactly.
        let saved_cache = model.img_mod_0_cache.take();
        let uncached_lora_out = model
            .forward(&img, &txt, 0.5, &shapes)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        model.img_mod_0_cache = saved_cache;
        for (a, b) in lora_out.iter().zip(uncached_lora_out.iter()) {
            assert!(
                (a - b).abs() < 1e-6,
                "Cached vs uncached img_mod_0 mismatch with LoRA: {a} vs {b}"
            );
        }

        model.clear_lora();
        let cleared_out = model
            .forward(&img, &txt, 0.5, &shapes)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        for (a, b) in base_out.iter().zip(cleared_out.iter()) {
            assert!(
                (a - b).abs() < 1e-6,
                "Cleared LoRA output mismatch: {a} vs {b}"
            );
        }
    }

    #[test]
    fn test_fused_qkv_lora_down_matches_separate_and_tracks_lifecycle() {
        let mut model = make_tiny_transformer(true);
        let img = MxArray::from_float32(
            &(0..8 * 8)
                .map(|i| (i as f32 * 0.17).sin())
                .collect::<Vec<_>>(),
            &[1, 8, 8],
        )
        .unwrap();
        let txt = MxArray::from_float32(
            &(0..4 * 12)
                .map(|i| (i as f32 * 0.23).cos())
                .collect::<Vec<_>>(),
            &[1, 4, 12],
        )
        .unwrap();
        let shapes = [(1, 2, 2), (1, 2, 2)];

        let make_adapter = |rank: i64, seed: f32| {
            let down = MxArray::from_float32(
                &(0..(rank * 32) as usize)
                    .map(|i| ((i as f32 * 0.031 + seed).sin()) * 0.15)
                    .collect::<Vec<_>>(),
                &[rank, 32],
            )
            .unwrap();
            let up = MxArray::from_float32(
                &(0..(32 * rank) as usize)
                    .map(|i| ((i as f32 * 0.043 + seed).cos()) * 0.15)
                    .collect::<Vec<_>>(),
                &[32, rank],
            )
            .unwrap();
            LoraWeights::new(down, up, 0.5).unwrap()
        };

        let mut adapters = HashMap::new();
        // Distinct ranks per Q/K/V to verify heterogeneous slicing offsets `[rq, rk, rv]`.
        for blk in 0..2 {
            let s = blk as f32 * 3.0;
            adapters.insert(
                format!("transformer_blocks.{blk}.attn.to_q"),
                make_adapter(4, s + 0.1),
            );
            adapters.insert(
                format!("transformer_blocks.{blk}.attn.to_k"),
                make_adapter(6, s + 0.2),
            );
            adapters.insert(
                format!("transformer_blocks.{blk}.attn.to_v"),
                make_adapter(2, s + 0.3),
            );
            adapters.insert(
                format!("transformer_blocks.{blk}.attn.add_q_proj"),
                make_adapter(2, s + 0.4),
            );
            adapters.insert(
                format!("transformer_blocks.{blk}.attn.add_k_proj"),
                make_adapter(4, s + 0.5),
            );
            adapters.insert(
                format!("transformer_blocks.{blk}.attn.add_v_proj"),
                make_adapter(6, s + 0.6),
            );
        }

        let attached = model.apply_lora(&LoraCollection { adapters }).unwrap();
        assert_eq!(attached, 12);
        for block in &model.blocks {
            assert_eq!(block.img_qkv_lora_down_t.as_ref().unwrap().1, [4, 6, 2]);
            assert_eq!(block.txt_qkv_lora_down_t.as_ref().unwrap().1, [2, 4, 6]);
        }

        let fused_out = model
            .forward(&img, &txt, 0.5, &shapes)
            .unwrap()
            .to_float32_vec()
            .unwrap();

        // Compare against separate per-projection Q/K/V LoRA path by clearing only the fused caches.
        let saved: Vec<_> = model
            .blocks
            .iter_mut()
            .map(|b| (b.img_qkv_lora_down_t.take(), b.txt_qkv_lora_down_t.take()))
            .collect();
        let separate_out = model
            .forward(&img, &txt, 0.5, &shapes)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        for (block, (im, tm)) in model.blocks.iter_mut().zip(saved) {
            block.img_qkv_lora_down_t = im;
            block.txt_qkv_lora_down_t = tm;
        }

        for (i, (&f, &s)) in fused_out.iter().zip(separate_out.iter()).enumerate() {
            assert!(
                (f - s).abs() < 1e-5,
                "fused vs separate QKV LoRA mismatch at {i}: {f} vs {s}"
            );
        }

        // Failed apply_lora must preserve fused QKV caches untouched.
        let mut bad = HashMap::new();
        bad.insert("unknown.proj".to_string(), make_adapter(4, 9.0));
        assert!(model.apply_lora(&LoraCollection { adapters: bad }).is_err());
        for block in &model.blocks {
            assert!(block.img_qkv_lora_down_t.is_some());
            assert!(block.txt_qkv_lora_down_t.is_some());
        }

        // clear_lora must clear fused QKV caches.
        model.clear_lora();
        for block in &model.blocks {
            assert!(block.img_qkv_lora_down_t.is_none());
            assert!(block.txt_qkv_lora_down_t.is_none());
        }
    }

    #[test]
    fn test_forward_prepared_target_only_matches_sliced_forward_prepared() {
        let make_adapter = |rank: i64, seed: f32, dtype: DType| {
            let mut down = MxArray::from_float32(
                &(0..(rank * 32) as usize)
                    .map(|i| ((i as f32 * 0.031 + seed).sin()) * 0.12)
                    .collect::<Vec<_>>(),
                &[rank, 32],
            )
            .unwrap();
            let mut up = MxArray::from_float32(
                &(0..(32 * rank) as usize)
                    .map(|i| ((i as f32 * 0.043 + seed).cos()) * 0.12)
                    .collect::<Vec<_>>(),
                &[32, rank],
            )
            .unwrap();
            if dtype != DType::Float32 {
                down = down.astype(dtype).unwrap();
                up = up.astype(dtype).unwrap();
            }
            LoraWeights::new(down, up, 0.5).unwrap()
        };

        let make_model_with_dtype = |zero_cond_t: bool, dtype: DType| {
            let make_lin = |out_dim: i64, in_dim: i64, seed: f32| {
                let w_len = (out_dim * in_dim) as usize;
                let w_data: Vec<f32> = (0..w_len)
                    .map(|i| ((i as f32 * 0.037 + seed).sin()) * 0.05)
                    .collect();
                let b_data: Vec<f32> = (0..out_dim as usize)
                    .map(|i| ((i as f32 * 0.11 + seed).cos()) * 0.01)
                    .collect();
                let mut w = MxArray::from_float32(&w_data, &[out_dim, in_dim]).unwrap();
                let mut b = MxArray::from_float32(&b_data, &[out_dim]).unwrap();
                if dtype != DType::Float32 {
                    w = w.astype(dtype).unwrap();
                    b = b.astype(dtype).unwrap();
                }
                LoraLinear::from_linear(Linear::from_weights(&w, Some(&b)).unwrap())
            };
            let make_norm = |dim: i64| {
                let mut w = MxArray::ones(&[dim], Some(DType::Float32)).unwrap();
                if dtype != DType::Float32 {
                    w = w.astype(dtype).unwrap();
                }
                RMSNorm::from_weight(&w, Some(NORM_EPS_F64)).unwrap()
            };

            let config = QwenImageTransformerConfig {
                in_channels: 8,
                out_channels: 2,
                patch_size: 2,
                num_layers: 2,
                num_attention_heads: 2,
                attention_head_dim: 16,
                joint_attention_dim: 12,
                axes_dims_rope: [4, 6, 6],
                guidance_embeds: false,
                zero_cond_t,
            };
            let inner = i64::from(config.inner_dim());
            let head_dim = i64::from(config.attention_head_dim);
            let num_heads = i64::from(config.num_attention_heads);
            let txt_dim = i64::from(config.joint_attention_dim);
            let in_ch = i64::from(config.in_channels);
            let mlp_hidden = inner * 4;

            let mut blocks = Vec::with_capacity(config.num_layers);
            for i in 0..config.num_layers {
                let s = (i as f32 + 1.0) * 1.7;
                blocks.push(QwenImageTransformerBlock {
                    num_heads,
                    head_dim,
                    img_mod: make_lin(inner * 6, inner, s + 0.1),
                    txt_mod: make_lin(inner * 6, inner, s + 0.2),
                    to_q: make_lin(inner, inner, s + 0.3),
                    to_k: make_lin(inner, inner, s + 0.4),
                    to_v: make_lin(inner, inner, s + 0.5),
                    to_out: make_lin(inner, inner, s + 0.6),
                    norm_q: make_norm(head_dim),
                    norm_k: make_norm(head_dim),
                    add_q_proj: make_lin(inner, inner, s + 0.7),
                    add_k_proj: make_lin(inner, inner, s + 0.8),
                    add_v_proj: make_lin(inner, inner, s + 0.9),
                    to_add_out: make_lin(inner, inner, s + 1.0),
                    norm_added_q: make_norm(head_dim),
                    norm_added_k: make_norm(head_dim),
                    img_mlp_fc1: make_lin(mlp_hidden, inner, s + 1.1),
                    img_mlp_fc2: make_lin(inner, mlp_hidden, s + 1.2),
                    txt_mlp_fc1: make_lin(mlp_hidden, inner, s + 1.3),
                    txt_mlp_fc2: make_lin(inner, mlp_hidden, s + 1.4),
                    img_qkv_lora_down_t: None,
                    txt_qkv_lora_down_t: None,
                });
            }

            let mut model = QwenImageTransformer {
                pos_embed: QwenEmbedRope::new(ROPE_THETA, config.axes_dims_rope, true),
                img_in: make_lin(inner, in_ch, 0.1),
                txt_norm: make_norm(txt_dim),
                txt_in: make_lin(inner, txt_dim, 0.2),
                time_linear_1: make_lin(inner, TIMESTEP_EMBED_DIM as i64, 0.3),
                time_linear_2: make_lin(inner, inner, 0.4),
                blocks,
                norm_out_linear: make_lin(inner * 2, inner, 0.5),
                proj_out: make_lin(in_ch, inner, 0.6),
                img_mod_0_cache: None,
                config,
            };
            if zero_cond_t {
                model.img_mod_0_cache = Some(model.build_img_mod_0_cache(dtype).unwrap());
            }
            model
        };

        for dtype in [DType::Float32, DType::BFloat16] {
            let tol = if dtype == DType::Float32 { 1e-5 } else { 2e-2 };
            for zero_cond_t in [false, true] {
                let mut model = make_model_with_dtype(zero_cond_t, dtype);

                for with_lora in [false, true] {
                    if with_lora {
                        let mut adapters = HashMap::new();
                        for blk in 0..2 {
                            let s = blk as f32 * 2.5;
                            adapters.insert(
                                format!("transformer_blocks.{blk}.attn.to_q"),
                                make_adapter(4, s + 0.1, dtype),
                            );
                            adapters.insert(
                                format!("transformer_blocks.{blk}.attn.to_k"),
                                make_adapter(4, s + 0.2, dtype),
                            );
                            adapters.insert(
                                format!("transformer_blocks.{blk}.attn.to_v"),
                                make_adapter(4, s + 0.3, dtype),
                            );
                            adapters.insert(
                                format!("transformer_blocks.{blk}.attn.to_out.0"),
                                make_adapter(4, s + 0.4, dtype),
                            );
                            adapters.insert(
                                format!("transformer_blocks.{blk}.attn.add_q_proj"),
                                make_adapter(4, s + 0.5, dtype),
                            );
                            adapters.insert(
                                format!("transformer_blocks.{blk}.attn.add_k_proj"),
                                make_adapter(4, s + 0.6, dtype),
                            );
                            adapters.insert(
                                format!("transformer_blocks.{blk}.attn.add_v_proj"),
                                make_adapter(4, s + 0.7, dtype),
                            );
                        }
                        model.apply_lora(&LoraCollection { adapters }).unwrap();
                    } else {
                        model.clear_lora();
                    }

                    // Test both Edit-2511 (target_len=4 < s_img=8) and T2I (target_len=4 == s_img=4).
                    let edit_shapes: &[(usize, usize, usize)] = &[(1, 2, 2), (1, 2, 2)];
                    let t2i_shapes: &[(usize, usize, usize)] = &[(1, 2, 2)];
                    for &(s_img, shapes) in &[(8usize, edit_shapes), (4usize, t2i_shapes)] {
                        let mut img = MxArray::from_float32(
                            &(0..s_img * 8)
                                .map(|i| (i as f32 * 0.17).sin())
                                .collect::<Vec<_>>(),
                            &[1, s_img as i64, 8],
                        )
                        .unwrap();
                        let mut txt = MxArray::from_float32(
                            &(0..5 * 12)
                                .map(|i| (i as f32 * 0.23).cos())
                                .collect::<Vec<_>>(),
                            &[1, 5, 12],
                        )
                        .unwrap();
                        if dtype != DType::Float32 {
                            img = img.astype(dtype).unwrap();
                            txt = txt.astype(dtype).unwrap();
                        }

                        let step_ctx = model.prepare_step_context(&img, 0.6).unwrap();
                        let txt_proj = model.prepare_text(&txt).unwrap();
                        let rope = model.compute_rope(shapes, 5).unwrap();

                        let full_sliced = model
                            .forward_prepared(&step_ctx, &txt_proj, &rope, 4)
                            .unwrap()
                            .slice_axis(1, 0, 4)
                            .unwrap();
                        let target_only = model
                            .forward_prepared_target_only(&step_ctx, &txt_proj, &rope, 4)
                            .unwrap();

                        assert_eq!(target_only.shape().unwrap().as_ref(), &[1, 4, 8]);
                        let ref_v = full_sliced
                            .astype(DType::Float32)
                            .unwrap()
                            .to_float32_vec()
                            .unwrap();
                        let got_v = target_only
                            .astype(DType::Float32)
                            .unwrap()
                            .to_float32_vec()
                            .unwrap();
                        assert_eq!(ref_v.len(), got_v.len());
                        let max_diff = ref_v
                            .iter()
                            .zip(got_v.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0_f32, f32::max);
                        assert!(
                            max_diff <= tol,
                            "target_only mismatch (dtype={dtype:?}, zero_cond_t={zero_cond_t}, with_lora={with_lora}, s_img={s_img}): max_diff={max_diff} > {tol}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_splash_q8_lora_block_int8_disabled_precision_plan_falls_back_to_bf16() {
        use crate::models::quantized_linear::qwen_image_q8_int8_act_enabled;
        use crate::models::qwen4_exp::precision::{
            Plan, cpp_int8_prefill_disabled, cpp_nax_disabled, with_plan,
        };

        if !metal_ops_available()
            || !caps().metal_nax
            || !unsafe { sys::mlx_qwen4_tiled64_q8_bias_epilogue_supported() }
        {
            return;
        }

        let make_lora = |out_f: usize, in_f: usize, rank: usize, seed: f32| -> LoraWeights {
            let s_d = 0.12 / (in_f as f32).sqrt();
            let s_u = 0.12 / (rank as f32).sqrt();
            let down = MxArray::from_float32(
                &(0..rank * in_f)
                    .map(|i| ((i as f32 * 0.017 + seed).sin()) * s_d)
                    .collect::<Vec<_>>(),
                &[rank as i64, in_f as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let up = MxArray::from_float32(
                &(0..out_f * rank)
                    .map(|i| ((i as f32 * 0.029 + seed).cos()) * s_u)
                    .collect::<Vec<_>>(),
                &[out_f as i64, rank as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            LoraWeights::new(down, up, 0.25).unwrap()
        };

        let mut pending = Vec::new();
        let mut make_q8_pair =
            |out_f: usize, in_f: usize, rank: usize, seed: u32| -> (LoraLinear, LoraLinear) {
                let groups = in_f / 32;
                let mut w_u32 = vec![0u32; out_f * (in_f / 4)];
                let mut sc_f32 = vec![0.0_f32; out_f * groups];
                for row in 0..out_f {
                    for g in 0..groups {
                        sc_f32[row * groups + g] =
                            0.0005 + 0.0001 * (((row * 7 + g * 13 + seed as usize) % 5) as f32);
                        for j in 0..32 {
                            let col = g * 32 + j;
                            let q_i8 =
                                (((row * 31 + col * 17 + seed as usize) % 101) as i32 - 50) as i8;
                            let q_u8 = (q_i8 as u8) ^ 0x80;
                            let word_idx = row * (in_f / 4) + (col / 4);
                            w_u32[word_idx] |= (q_u8 as u32) << ((col % 4) * 8);
                        }
                    }
                }
                let bias_f32: Vec<f32> = (0..out_f)
                    .map(|i| ((i as f32 * 0.13 + seed as f32).sin()) * 0.02)
                    .collect();
                let w = MxArray::from_uint32(&w_u32, &[out_f as i64, (in_f / 4) as i64]).unwrap();
                let sc = MxArray::from_float32(&sc_f32, &[out_f as i64, groups as i64])
                    .unwrap()
                    .astype(DType::Float16)
                    .unwrap();
                let b = MxArray::from_float32(&bias_f32, &[out_f as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let sq8 = SplashTiled64Q8Linear::try_repack_from_q8_deferred(
                    &w,
                    &sc,
                    Some(b.clone()),
                    &mut pending,
                )
                .unwrap()
                .expect("Metal NAX should repack tileable Q8_0");
                let w_dense = sq8
                    .dequantized_weight()
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let adapter = make_lora(out_f, in_f, rank, seed as f32 * 0.37);
                let q8_lin =
                    LoraLinear::with_lora(LinearProj::SplashTiled64Q8(sq8), Some(adapter.clone()));
                let ref_lin = LoraLinear::with_lora(
                    LinearProj::Standard(Linear::from_weights(&w_dense, Some(&b)).unwrap()),
                    Some(adapter),
                );
                (q8_lin, ref_lin)
            };

        let make_dense_bf16 = |out_f: i64, in_f: i64, seed: f32| -> LoraLinear {
            let w = MxArray::from_float32(
                &(0..(out_f * in_f) as usize)
                    .map(|i| ((i as f32 * 0.023 + seed).sin()) * 0.03)
                    .collect::<Vec<_>>(),
                &[out_f, in_f],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let b = MxArray::from_float32(
                &(0..out_f as usize)
                    .map(|i| ((i as f32 * 0.11 + seed).cos()) * 0.01)
                    .collect::<Vec<_>>(),
                &[out_f],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            LoraLinear::from_linear(Linear::from_weights(&w, Some(&b)).unwrap())
        };
        let make_norm = |dim: i64| -> RMSNorm {
            let w = MxArray::ones(&[dim], Some(DType::BFloat16)).unwrap();
            RMSNorm::from_weight(&w, Some(NORM_EPS_F64)).unwrap()
        };

        let (num_heads, head_dim, inner_dim, mlp_hidden, rank) =
            (1i64, 128i64, 128usize, 256usize, 16usize);
        let (to_q_q8, to_q_ref) = make_q8_pair(inner_dim, inner_dim, rank, 1);
        let (to_k_q8, to_k_ref) = make_q8_pair(inner_dim, inner_dim, rank, 2);
        let (to_v_q8, to_v_ref) = make_q8_pair(inner_dim, inner_dim, rank, 3);
        let (to_out_q8, to_out_ref) = make_q8_pair(inner_dim, inner_dim, rank, 4);
        let (add_q_q8, add_q_ref) = make_q8_pair(inner_dim, inner_dim, rank, 5);
        let (add_k_q8, add_k_ref) = make_q8_pair(inner_dim, inner_dim, rank, 6);
        let (add_v_q8, add_v_ref) = make_q8_pair(inner_dim, inner_dim, rank, 7);
        let (to_add_out_q8, to_add_out_ref) = make_q8_pair(inner_dim, inner_dim, rank, 8);
        let (img_fc1_q8, img_fc1_ref) = make_q8_pair(mlp_hidden, inner_dim, rank, 9);
        let (img_fc2_q8, img_fc2_ref) = make_q8_pair(inner_dim, mlp_hidden, rank, 10);
        let (txt_fc1_q8, txt_fc1_ref) = make_q8_pair(mlp_hidden, inner_dim, rank, 11);
        let (txt_fc2_q8, txt_fc2_ref) = make_q8_pair(inner_dim, mlp_hidden, rank, 12);
        // Compact D=3072 projection to also exercise `can_emit_ln_mod_i8` + `projections_emit_mode`.
        let (proj_3072_q8, _) = make_q8_pair(64, 3072, rank, 13);

        let pending_refs: Vec<&MxArray> = pending.iter().collect();
        MxArray::eval_arrays_with_context(&pending_refs, "test_splash_q8_plan_fallback").unwrap();

        let img_qkv_q8 = build_fused_qkv_down_t(&to_q_q8, &to_k_q8, &to_v_q8).unwrap();
        let txt_qkv_q8 = build_fused_qkv_down_t(&add_q_q8, &add_k_q8, &add_v_q8).unwrap();
        let img_qkv_ref = build_fused_qkv_down_t(&to_q_ref, &to_k_ref, &to_v_ref).unwrap();
        let txt_qkv_ref = build_fused_qkv_down_t(&add_q_ref, &add_k_ref, &add_v_ref).unwrap();

        let q8_block = QwenImageTransformerBlock {
            num_heads,
            head_dim,
            img_mod: make_dense_bf16((inner_dim * 6) as i64, inner_dim as i64, 0.1),
            txt_mod: make_dense_bf16((inner_dim * 6) as i64, inner_dim as i64, 0.2),
            to_q: to_q_q8,
            to_k: to_k_q8,
            to_v: to_v_q8,
            to_out: to_out_q8,
            norm_q: make_norm(head_dim),
            norm_k: make_norm(head_dim),
            add_q_proj: add_q_q8,
            add_k_proj: add_k_q8,
            add_v_proj: add_v_q8,
            to_add_out: to_add_out_q8,
            norm_added_q: make_norm(head_dim),
            norm_added_k: make_norm(head_dim),
            img_mlp_fc1: img_fc1_q8,
            img_mlp_fc2: img_fc2_q8,
            txt_mlp_fc1: txt_fc1_q8,
            txt_mlp_fc2: txt_fc2_q8,
            img_qkv_lora_down_t: img_qkv_q8,
            txt_qkv_lora_down_t: txt_qkv_q8,
        };
        let ref_block = QwenImageTransformerBlock {
            num_heads,
            head_dim,
            img_mod: make_dense_bf16((inner_dim * 6) as i64, inner_dim as i64, 0.1),
            txt_mod: make_dense_bf16((inner_dim * 6) as i64, inner_dim as i64, 0.2),
            to_q: to_q_ref,
            to_k: to_k_ref,
            to_v: to_v_ref,
            to_out: to_out_ref,
            norm_q: make_norm(head_dim),
            norm_k: make_norm(head_dim),
            add_q_proj: add_q_ref,
            add_k_proj: add_k_ref,
            add_v_proj: add_v_ref,
            to_add_out: to_add_out_ref,
            norm_added_q: make_norm(head_dim),
            norm_added_k: make_norm(head_dim),
            img_mlp_fc1: img_fc1_ref,
            img_mlp_fc2: img_fc2_ref,
            txt_mlp_fc1: txt_fc1_ref,
            txt_mlp_fc2: txt_fc2_ref,
            img_qkv_lora_down_t: img_qkv_ref,
            txt_qkv_lora_down_t: txt_qkv_ref,
        };

        let (m_img, m_txt) = (77usize, 70usize);
        let img = MxArray::from_float32(
            &(0..m_img * inner_dim)
                .map(|i| ((i as f32 * 0.041).sin()) * 0.5)
                .collect::<Vec<_>>(),
            &[1, m_img as i64, inner_dim as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let txt = MxArray::from_float32(
            &(0..m_txt * inner_dim)
                .map(|i| ((i as f32 * 0.059).cos()) * 0.5)
                .collect::<Vec<_>>(),
            &[1, m_txt as i64, inner_dim as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let temb_t = MxArray::from_float32(
            &(0..inner_dim)
                .map(|i| ((i as f32 * 0.073).sin()) * 0.4)
                .collect::<Vec<_>>(),
            &[1, inner_dim as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let rope = QwenEmbedRope::new(ROPE_THETA, [16, 56, 56], true)
            .forward(&[(1, 7, 11)], m_txt)
            .unwrap();

        let x3072 = MxArray::from_float32(
            &(0..m_img * 3072)
                .map(|i| ((i as f32 * 0.013).sin()) * 0.4)
                .collect::<Vec<_>>(),
            &[1, m_img as i64, 3072],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let sc3072 = MxArray::zeros(&[1, 1, 3072], Some(DType::BFloat16)).unwrap();
        let sh3072 = MxArray::zeros(&[1, 1, 3072], Some(DType::BFloat16)).unwrap();
        let mod3072 = ModPair {
            scale: &sc3072,
            shift: &sh3072,
            scale_plus_one: true,
        };

        let (ref_img, ref_txt) = ref_block
            .forward(&img, &txt, &temb_t, None, &rope, m_img)
            .unwrap();
        let ref_img_v = ref_img
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let ref_txt_v = ref_txt
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();

        // Precision plan keeping NAX enabled while disabling INT8 prefill activations:
        // every INT8 capability query and prequant helper must decline cleanly, and the
        // SplashTiled64Q8 + LoRA transformer block must succeed via BF16 NAX fallback.
        let nax_no_int8 = Plan::DEFAULT_FAST.without(Plan::INT8_PREFILL_ACT);
        let (no_i8_img_v, no_i8_txt_v) = with_plan(nax_no_int8, || {
            assert!(!cpp_nax_disabled(), "NAX must remain enabled under plan");
            assert!(
                cpp_int8_prefill_disabled(),
                "INT8 prefill must be disabled under plan"
            );
            assert!(!splash_q8_int8_prefill_available());
            assert!(!splash_q8_int8_prefill_caps(false, false));
            assert!(!splash_q8_int8_prefill_caps(true, false));
            assert!(!splash_q8_int8_prefill_caps(true, true));
            assert!(try_prepare_splash_q8_int8(&img).unwrap().is_none());
            assert!(!can_emit_ln_mod_i8(1, m_img as i64, 3072, DType::BFloat16));
            assert_eq!(
                QwenImageTransformerBlock::projections_emit_mode(
                    &[&proj_3072_q8],
                    false,
                    1,
                    m_img as i64,
                    3072,
                    DType::BFloat16,
                ),
                ModEmitMode::Bf16Only
            );
            let act3072 =
                ln_mod_stream_with_i8(&x3072, mod3072, None, 0, m_img as i64, ModEmitMode::I8Only)
                    .unwrap();
            assert!(act3072.m.is_some() && act3072.q8.is_none());
            assert!(!q8_block.to_q.supports_int8_lora_down());
            assert!(!q8_block.to_q.can_run_q8_only_with_lora(1, m_img as i64));

            let (out_img, out_txt) = q8_block
                .forward(&img, &txt, &temb_t, None, &rope, m_img)
                .unwrap();
            assert_eq!(
                out_img.shape().unwrap().as_ref(),
                &[1, m_img as i64, inner_dim as i64]
            );
            assert_eq!(
                out_txt.shape().unwrap().as_ref(),
                &[1, m_txt as i64, inner_dim as i64]
            );
            (
                out_img
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap(),
                out_txt
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap(),
            )
        });

        let max_diff_img = ref_img_v
            .iter()
            .zip(no_i8_img_v.iter())
            .map(|(a, b)| {
                assert!(a.is_finite() && b.is_finite(), "non-finite img output");
                (a - b).abs()
            })
            .fold(0.0_f32, f32::max);
        let max_diff_txt = ref_txt_v
            .iter()
            .zip(no_i8_txt_v.iter())
            .map(|(a, b)| {
                assert!(a.is_finite() && b.is_finite(), "non-finite txt output");
                (a - b).abs()
            })
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff_img < 5e-2 && max_diff_txt < 5e-2,
            "INT8-disabled BF16 fallback diverged from dense reference: img={max_diff_img}, txt={max_diff_txt}"
        );

        // Verify the thread-local plan guard restored cleanly and DEFAULT_FAST re-enables INT8.
        with_plan(Plan::DEFAULT_FAST, || {
            if qwen_image_q8_int8_act_enabled()
                && unsafe { sys::mlx_qwen4_tiled64_q8_prefill_int8_supported(true, true) }
            {
                assert!(splash_q8_int8_prefill_available());
                assert!(try_prepare_splash_q8_int8(&img).unwrap().is_some());
                assert!(can_emit_ln_mod_i8(1, m_img as i64, 3072, DType::BFloat16));
                if unsafe {
                    sys::mlx_qwen_image_int8_lora_down_nax_supported()
                        && sys::mlx_qwen_image_lora_addmm_nax_supported()
                } {
                    assert_eq!(
                        QwenImageTransformerBlock::projections_emit_mode(
                            &[&proj_3072_q8],
                            false,
                            1,
                            m_img as i64,
                            3072,
                            DType::BFloat16,
                        ),
                        ModEmitMode::I8Only
                    );
                    let act3072 = ln_mod_stream_with_i8(
                        &x3072,
                        mod3072,
                        None,
                        0,
                        m_img as i64,
                        ModEmitMode::I8Only,
                    )
                    .unwrap();
                    assert!(act3072.m.is_none() && act3072.q8.is_some());
                    assert!(q8_block.to_q.supports_int8_lora_down());
                    assert!(q8_block.to_q.can_run_q8_only_with_lora(1, m_img as i64));
                }
                let (fast_img, fast_txt) = q8_block
                    .forward(&img, &txt, &temb_t, None, &rope, m_img)
                    .unwrap();
                let fast_img_v = fast_img
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();
                let fast_txt_v = fast_txt
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();
                let fast_diff_img = fast_img_v
                    .iter()
                    .zip(no_i8_img_v.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                let fast_diff_txt = fast_txt_v
                    .iter()
                    .zip(no_i8_txt_v.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    fast_diff_img < 1.5e-1 && fast_diff_txt < 1.5e-1,
                    "DEFAULT_FAST INT8 vs BF16 fallback diverged: img={fast_diff_img}, txt={fast_diff_txt}"
                );
            }
        });
    }
}
