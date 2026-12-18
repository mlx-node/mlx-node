//! Qwen-Image 2.1 Single-Stream DiT Transformer (`QwenImage21Transformer`).
//!
//! Implements the 32-layer single-stream diffusion transformer with:
//! - Shared timestep modulation (`modulation.1` -> `(scale1, gate1, scale2, gate2)`) and
//!   scale-only `AdaLayerNormContinuous` (`norm_out.linear`)
//! - Zero-centered FP32 RMSNorm text projection (`txt_in`: `ZeroCenterRMSNorm -> in_layer -> gelu_approx -> out_layer`)
//! - Step-invariant prefix KV cache (`prefill_prefix` + `forward_step_cached` / `forward_step_cached_emb`)
//!   with block-causal segment attention (splitting adjacent condition images strictly by `img_shapes`)
//!   and final-layer prefill early-exit right after saving `(K_prefix, V_prefix)`
//! - Backend-aware linear dispatch (`DiT21Proj`):
//!   - Metal 4 NAX: `SplashQ8` (`SplashTiled64Q8Linear`) with INT8-only activation flow
//!     (`ln_mod_4096_i8` -> `qkv` -> `qkv_norm_rope` -> SDPA -> `bhsd_to_i8` -> `to_out` ->
//!     `tanh_gated_add_ln_mod_4096_i8` -> `mlp_gate` -> `mlp_up.swiglu_i8out` -> `mlp_out`)
//!   - Non-NAX Metal (M1–M4, or `MLX_QWEN_IMAGE_FORCE_NON_NAX=1`): `SymQ8Simd` BF16
//!     `simdgroup_matrix` symmetric Q8_0 GEMM + fused SwiGLU (zero `biases` sidecar)
//!   - K-quants (`Q4_K`/`Q5_K`/`Q6_K`/etc.): `QuantizedLinear` (`Tiled64` on CUDA/NAX, `RowMajor` on non-NAX)
//!   - Dense weights (`img_in`, `txt_in`, `norm_out.linear`): `Standard(Linear)`
//! - Zero-bubble `flush_graph_barrier_with_context` pipelining every 4 blocks

use std::collections::{BTreeSet, HashMap, HashSet};
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;

use mlx_sys as sys;
use napi::bindgen_prelude::*;
use tracing::info;

use crate::accelerator::{HostGpuBackend, caps, cuda_ops_available, metal_ops_available};
use crate::array::{
    DType, MxArray, clear_cache, scaled_dot_product_attention, scaled_dot_product_attention_causal,
};
use crate::cold_tier::ShardIdentity;
use crate::models::quant_dispatch::{kquant_mode_tiled_enabled, kquant_tileable};
use crate::models::quantized_linear::{
    DEFAULT_QUANT_MODE, KQuantLayout, MXFP4_BITS, MXFP4_GROUP_SIZE, MXFP4_MODE, MXFP8_BITS,
    MXFP8_GROUP_SIZE, MXFP8_MODE, NVFP4_BITS, NVFP4_GROUP_SIZE, NVFP4_MODE, PerLayerMode,
    QuantizedLinear, SplashTiled64Q8Linear, qwen_image_q8_int8_act_enabled,
    splash_q8_int8_prefill_caps, try_build_kquant_quantized_linear,
};
use crate::nn::normalization::{layer_norm_no_affine, rms_norm_scaled};
use crate::nn::{Activations, Linear, RMSNorm};
use crate::utils::gguf::{
    GgufFile, GgufTensorInfo, GgufTensorType, parse_gguf_reader, source_file_identity_digest,
    symmetric_zero_point,
};
use crate::utils::gguf_gpu::CudaDeviceBudget;
use crate::utils::gguf_import::{
    ConsumeGroups, ImportProbe, ReadConfig, RepackBackend, read_gguf_tensors_consuming,
};
use crate::utils::gguf_plan::{ImportPlan, OutputRole};
use crate::utils::gguf_read::{PageCacheMode, open_file};
use crate::utils::gguf_source::{GgufFileHandle, GgufFileIdentity, check_tensor_bounds};

use super::config::QwenImage21TransformerConfig;
use super::rope_21::{
    QWEN_IMAGE_21_ROPE_THETA, QwenImage21EmbedRope, VLM_IMG_TOKENS_PER_SLOT,
    apply_qwen_image_21_rope,
};

/// Sinusoidal timestep embedding dimensionality (`Timesteps(256)`).
const TIMESTEP_EMBED_DIM: usize = 256;

/// Scaling factor applied to flow-matching `sigma in [0.0, 1.0]`.
const TIMESTEP_SCALE: f64 = 1000.0;

/// Sinusoidal frequency period (`max_period = 10000`).
const TIMESTEP_MAX_PERIOD: f64 = 10_000.0;

/// Interval (in transformer blocks) between non-blocking async pipeline flushes.
const EVAL_BLOCK_INTERVAL: usize = 4;

/// Maximum lazy output bytes per batched eval chunk during GGUF finalization (512 MiB).
const LOAD_EVAL_BATCH_BYTES: usize = 512 << 20;

/// Optional GGUF tensor name prefix emitted by ComfyUI / sd.cpp converters.
const DIFFUSION_MODEL_PREFIX: &str = "model.diffusion_model.";

#[inline]
fn strip_diffusion_prefix(name: &str) -> &str {
    name.strip_prefix(DIFFUSION_MODEL_PREFIX).unwrap_or(name)
}

/// Check the `MLX_QWEN_IMAGE_FORCE_NON_NAX` environment override dynamically (no `OnceLock`)
/// so callers and A/B benchmarks can force the universal non-NAX Metal path (`SymQ8Simd` +
/// BF16 fused kernels) on Metal 4 NAX hardware.
pub fn qwen_image_force_non_nax_env() -> bool {
    match std::env::var("MLX_QWEN_IMAGE_FORCE_NON_NAX") {
        Ok(val) => {
            let trimmed = val.trim();
            trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
        }
        Err(_) => false,
    }
}

/// Whether the optimized CUDA backend for Qwen-Image 2.1 / Qwen3-VL is enabled
/// (`cuda_ops_available()` and `MLX_QWEN_IMAGE_CUDA_FAST != "0"`).
///
/// Evaluated dynamically (no `OnceLock`) so A/B benchmarks can toggle `MLX_QWEN_IMAGE_CUDA_FAST=0`
/// cleanly.
#[inline]
pub(crate) fn qwen_image_cuda_fast_enabled() -> bool {
    if !cuda_ops_available() {
        return false;
    }
    match std::env::var("MLX_QWEN_IMAGE_CUDA_FAST") {
        Ok(val) => {
            let trimmed = val.trim();
            !(trimmed == "0" || trimmed.eq_ignore_ascii_case("false"))
        }
        Err(_) => true,
    }
}

/// Whether shared AOT GPU fused kernels (`mlx_qwen_image_21_*`) are available on the active
/// backend (Metal or fast CUDA).
#[inline]
fn gpu_fused_ops_available() -> bool {
    metal_ops_available() || qwen_image_cuda_fast_enabled()
}

/// Whether the Blackwell native MXFP8 (`cuBLASLt VEC32_UE8M0`) fast path is enabled.
///
/// Defaults to `true` on Blackwell+ (`mlx_qwen_image_21_cuda_mxfp8_supported()`) when
/// `MLX_QWEN_IMAGE_CUDA_FAST != "0"`. Set `MLX_QWEN_IMAGE_CUDA_MXFP8=0` to force exact
/// signed `Q8_0` IMMA for A/B benchmarking.
#[inline]
pub(crate) fn qwen_image_cuda_mxfp8_enabled() -> bool {
    if !qwen_image_cuda_fast_enabled() {
        return false;
    }
    // SAFETY: pure capability query with no pointer inputs.
    if !unsafe { sys::mlx_qwen_image_21_cuda_mxfp8_supported() } {
        return false;
    }
    match std::env::var("MLX_QWEN_IMAGE_CUDA_MXFP8") {
        Ok(val) => {
            let trimmed = val.trim();
            !(trimmed == "0" || trimmed.eq_ignore_ascii_case("false"))
        }
        Err(_) => true,
    }
}

/// CUDA DiT21 attention kernel selection (`MLX_QWEN_IMAGE_CUDA_SDPA`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CudaDitSdpaMode {
    /// Split-KV SageAttention2 (`INT8 QK + FP8 V`, SM >= 8.9).
    Sage2,
    /// Split-KV SageAttention1 (`INT8 QK + BF16 V`, SM >= 8.0).
    Sage1,
    /// Split-KV BF16 FlashAttention-2 (`SM >= 8.0`).
    Bf16,
    /// Portable MLX / cuDNN SDPA (`scaled_dot_product_attention`).
    Cudnn,
}

/// Resolve the active CUDA DiT21 SDPA mode from hardware capabilities, `force_non_nax`, and
/// `MLX_QWEN_IMAGE_CUDA_SDPA` (`"sage2"` | `"sage1"` | `"bf16"` | `"cudnn"`).
///
/// When `force_non_nax` is `true`, NEVER selects `Sage1` or `Sage2` so exact BF16 parity paths
/// remain strictly unquantized in attention.
#[inline]
fn resolve_cuda_dit_sdpa_mode(force_non_nax: bool) -> CudaDitSdpaMode {
    if !qwen_image_cuda_fast_enabled() {
        return CudaDitSdpaMode::Cudnn;
    }
    let sm80 = caps().cuda_sm.is_some_and(|(maj, _)| maj >= 8);
    if !sm80 {
        return CudaDitSdpaMode::Cudnn;
    }
    let env_val = std::env::var("MLX_QWEN_IMAGE_CUDA_SDPA").ok();
    let env_str = env_val.as_deref().map(str::trim);

    if force_non_nax {
        return match env_str {
            Some(s) if s.eq_ignore_ascii_case("cudnn") => CudaDitSdpaMode::Cudnn,
            _ => CudaDitSdpaMode::Bf16,
        };
    }

    // SAFETY: pure capability queries with no pointer inputs.
    let sage2_ok = unsafe { sys::mlx_qwen_image_21_cuda_sage2_supported() };
    let i8_ok = unsafe { sys::mlx_qwen_image_21_cuda_i8_chain_supported() };

    match env_str {
        Some(s) if s.eq_ignore_ascii_case("cudnn") => CudaDitSdpaMode::Cudnn,
        Some(s) if s.eq_ignore_ascii_case("bf16") => CudaDitSdpaMode::Bf16,
        Some(s) if s.eq_ignore_ascii_case("sage1") => CudaDitSdpaMode::Sage1,
        Some(s) if s.eq_ignore_ascii_case("sage2") => {
            if sage2_ok {
                CudaDitSdpaMode::Sage2
            } else {
                CudaDitSdpaMode::Sage1
            }
        }
        _ => {
            if sage2_ok {
                CudaDitSdpaMode::Sage2
            } else if i8_ok {
                CudaDitSdpaMode::Sage1
            } else {
                CudaDitSdpaMode::Bf16
            }
        }
    }
}

/// Inspect a GGUF header (without reading tensor payloads) to detect whether `path` is a
/// Qwen-Image 2.1 single-stream DiT checkpoint (`QwenImage21Transformer2DModel`).
///
/// Returns `true` iff `modulation.1.weight` (with or without `model.diffusion_model.`)
/// exists AND `transformer_blocks.0.img_mod.1.weight` does NOT exist.
pub fn is_qwen_image_21_transformer_gguf(path: &Path) -> Result<bool> {
    let file = open_file(path).map_err(|e| {
        Error::from_reason(format!(
            "Failed to open GGUF {} for Qwen-Image 2.1 detection: {e}",
            path.display()
        ))
    })?;
    let gguf = parse_gguf_reader(BufReader::with_capacity(64 * 1024, &file))?;
    let has_shared_mod = gguf
        .tensors
        .iter()
        .any(|t| strip_diffusion_prefix(&t.name) == "modulation.1.weight");
    let has_v1_block_mod = gguf
        .tensors
        .iter()
        .any(|t| strip_diffusion_prefix(&t.name) == "transformer_blocks.0.img_mod.1.weight");
    Ok(has_shared_mod && !has_v1_block_mod)
}

// ── Backend-Aware Linear Projection (`DiT21Proj`) ───────────────────────────

/// Backend-aware bias-free linear projection for Qwen-Image 2.1 DiT layers.
#[allow(clippy::large_enum_variant)]
pub enum DiT21Proj {
    /// Metal 4 NAX Splash Tiled64 symmetric `Q8_0` (`N % 64 == 0 && K % 64 == 0`).
    SplashQ8(SplashTiled64Q8Linear),
    /// Universal non-NAX Metal `simdgroup_matrix` BF16 symmetric `Q8_0`
    /// (`N % 64 == 0 && K % 32 == 0`). Stores zero `biases` sidecar.
    SymQ8Simd {
        weight_u32: MxArray,
        scales_f16: MxArray,
        out_features: i64,
        in_features: i64,
    },
    /// CUDA SM >= 8.0 symmetric `Q8_0` (`N % 2 == 0 && K % 32 == 0`). Stores zero `biases`
    /// sidecar and dispatches to `mlx_affine_q8_few_cuda` (`1..=32` rows) or the fused Q8_0
    /// Tensor Core prefill / INT8 / SwiGLU kernels (`33..=65_535` rows).
    CudaQ8 {
        weight_u32: MxArray,
        scales_f16: MxArray,
        out_features: i64,
        in_features: i64,
        /// `true` when `weight_u32` has been XOR'd with `0x80808080` at load time so IMMA
        /// kernels consume signed INT8 bytes directly without per-tile XOR.
        w_is_signed: bool,
    },
    /// Blackwell (`SM >= 10`) native MXFP8 (`cuBLASLt VEC32_UE8M0`) projection repacked from
    /// symmetric `Q8_0` (`N >= 16 && N % 16 == 0 && K >= 128 && K % 128 == 0`).
    CudaMxfp8 {
        w_u32: MxArray,
        s_swz_u8: MxArray,
        out_features: i64,
        in_features: i64,
    },
    /// K-quants (`Q4_K`/`Q5_K`/`Q6_K`/etc.), microscaling quants, or non-Metal / unaligned `Q8_0`.
    Quantized(QuantizedLinear),
    /// Dense unquantized weights (`BF16`/`F32`).
    Standard(Linear),
}

impl DiT21Proj {
    /// Construct from a standard dense [`Linear`] layer.
    pub fn from_linear(linear: Linear) -> Self {
        Self::Standard(linear)
    }

    /// Construct from a [`QuantizedLinear`] layer.
    pub fn from_quantized(ql: QuantizedLinear) -> Self {
        Self::Quantized(ql)
    }

    /// Construct from a [`SplashTiled64Q8Linear`] layer.
    pub fn from_splash_q8(sq8: SplashTiled64Q8Linear) -> Self {
        Self::SplashQ8(sq8)
    }

    /// Construct a symmetric `Q8_0` projection for universal non-NAX `simdgroup_matrix` GEMM
    /// (`weight_u32: [N, K/4] u32`, `scales_f16: [N, K/32] f16`, zero `biases`).
    pub fn from_q8_sym_simd(weight_u32: MxArray, scales_f16: MxArray) -> Result<Self> {
        let w_shape = weight_u32.shape()?;
        let s_shape = scales_f16.shape()?;
        if w_shape.len() != 2 || s_shape.len() != 2 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "DiT21Proj::from_q8_sym_simd: expected 2D weight & scales, got {:?} and {:?}",
                    w_shape.as_ref(),
                    s_shape.as_ref()
                ),
            ));
        }
        if weight_u32.dtype()? != DType::Uint32 || scales_f16.dtype()? != DType::Float16 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "DiT21Proj::from_q8_sym_simd: expected Uint32 weight & Float16 scales, got {:?} and {:?}",
                    weight_u32.dtype()?,
                    scales_f16.dtype()?
                ),
            ));
        }
        let out_features = w_shape[0];
        let in_features = w_shape[1] * 4;
        if out_features < 64
            || out_features % 64 != 0
            || in_features < 32
            || in_features % 32 != 0
            || s_shape[0] != out_features
            || s_shape[1] != in_features / 32
        {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "DiT21Proj::from_q8_sym_simd: invalid dimensions out={out_features}, in={in_features}, scales={:?}",
                    s_shape.as_ref()
                ),
            ));
        }
        Ok(Self::SymQ8Simd {
            weight_u32,
            scales_f16,
            out_features,
            in_features,
        })
    }

    /// Construct a symmetric `Q8_0` projection for CUDA SM >= 8.0
    /// (`weight_u32: [N, K/4] u32`, `scales_f16: [N, K/32] f16`, zero `biases`).
    pub fn from_cuda_q8(weight_u32: MxArray, scales_f16: MxArray) -> Result<Self> {
        let w_shape = weight_u32.shape()?;
        let s_shape = scales_f16.shape()?;
        if w_shape.len() != 2 || s_shape.len() != 2 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "DiT21Proj::from_cuda_q8: expected 2D weight & scales, got {:?} and {:?}",
                    w_shape.as_ref(),
                    s_shape.as_ref()
                ),
            ));
        }
        if weight_u32.dtype()? != DType::Uint32 || scales_f16.dtype()? != DType::Float16 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "DiT21Proj::from_cuda_q8: expected Uint32 weight & Float16 scales, got {:?} and {:?}",
                    weight_u32.dtype()?,
                    scales_f16.dtype()?
                ),
            ));
        }
        let out_features = w_shape[0];
        let in_features = w_shape[1] * 4;
        if out_features < 2
            || out_features % 2 != 0
            || in_features < 32
            || in_features % 32 != 0
            || s_shape[0] != out_features
            || s_shape[1] != in_features / 32
        {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "DiT21Proj::from_cuda_q8: invalid dimensions out={out_features}, in={in_features}, scales={:?}",
                    s_shape.as_ref()
                ),
            ));
        }
        Ok(Self::CudaQ8 {
            weight_u32,
            scales_f16,
            out_features,
            in_features,
            w_is_signed: false,
        })
    }

    /// Convert a biased `CudaQ8` projection into a pre-signed INT8 `CudaQ8` projection once on
    /// GPU via `mlx_qwen_image_21_q8_xor_sign_cuda` (`^ 0x80808080u`). No-op if already signed,
    /// non-`CudaQ8`, or if CUDA fast ops are disabled.
    pub fn into_cuda_signed_q8(self) -> Result<Self> {
        match self {
            Self::CudaQ8 {
                weight_u32,
                scales_f16,
                out_features,
                in_features,
                w_is_signed: false,
            } if qwen_image_cuda_fast_enabled() => {
                // SAFETY: live `MxArray` handle; C++ returns a new uint32 array or null.
                let raw = unsafe {
                    sys::mlx_qwen_image_21_q8_xor_sign_cuda(weight_u32.as_raw_ptr().cast_const())
                };
                if raw.is_null() {
                    Ok(Self::CudaQ8 {
                        weight_u32,
                        scales_f16,
                        out_features,
                        in_features,
                        w_is_signed: false,
                    })
                } else {
                    let signed_w = MxArray::from_handle(raw, "qwen_image_21_q8_xor_sign_cuda")?;
                    Ok(Self::CudaQ8 {
                        weight_u32: signed_w,
                        scales_f16,
                        out_features,
                        in_features,
                        w_is_signed: true,
                    })
                }
            }
            other => Ok(other),
        }
    }

    /// Construct a Blackwell native MXFP8 projection from repacked `E4M3` packed `uint32` weights
    /// (`[N, K/4]`) and `F8_128x4`-swizzled `UE8M0` scales (`[pad_128(N), K/32]`).
    pub fn from_cuda_mxfp8(w_u32: MxArray, s_swz_u8: MxArray) -> Result<Self> {
        let w_shape = w_u32.shape()?;
        let s_shape = s_swz_u8.shape()?;
        if w_shape.len() != 2 || s_shape.len() != 2 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "DiT21Proj::from_cuda_mxfp8: expected 2D weight & scales, got {:?} and {:?}",
                    w_shape.as_ref(),
                    s_shape.as_ref()
                ),
            ));
        }
        if w_u32.dtype()? != DType::Uint32 || s_swz_u8.dtype()? != DType::Uint8 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "DiT21Proj::from_cuda_mxfp8: expected Uint32 weight & Uint8 scales, got {:?} and {:?}",
                    w_u32.dtype()?,
                    s_swz_u8.dtype()?
                ),
            ));
        }
        let out_features = w_shape[0];
        let in_features = w_shape[1] * 4;
        if out_features < 16
            || out_features % 16 != 0
            || in_features < 128
            || in_features % 128 != 0
            || s_shape[0] != (out_features as u64).next_multiple_of(128) as i64
            || s_shape[1] != in_features / 32
        {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "DiT21Proj::from_cuda_mxfp8: invalid dimensions out={out_features}, in={in_features}, scales={:?}",
                    s_shape.as_ref()
                ),
            ));
        }
        Ok(Self::CudaMxfp8 {
            w_u32,
            s_swz_u8,
            out_features,
            in_features,
        })
    }

    /// Repack a symmetric `Q8_0` projection (`weight_u32: [N, K/4] u32`, `scales_f16: [N, K/32] f16`)
    /// into a Blackwell (`SM >= 10`) native MXFP8 (`DiT21Proj::CudaMxfp8`) projection on CUDA.
    ///
    /// Returns `Ok(None)` when MXFP8 is unsupported on the active device or dimensions are ineligible.
    pub fn try_repack_q8_cuda_mxfp8(
        weight_u32: &MxArray,
        scales_f16: &MxArray,
        w_is_signed: bool,
    ) -> Result<Option<Self>> {
        // SAFETY: pure capability query with no pointer inputs.
        if !cuda_ops_available() || !unsafe { sys::mlx_qwen_image_21_cuda_mxfp8_supported() } {
            return Ok(None);
        }
        let mut pending = Vec::new();
        let mut pending_bytes = 0usize;
        let Some(proj) = try_repack_q8_to_mxfp8_deferred(
            weight_u32,
            scales_f16,
            w_is_signed,
            &mut pending,
            &mut pending_bytes,
        )?
        else {
            return Ok(None);
        };
        if !pending.is_empty() {
            let refs: Vec<&MxArray> = pending.iter().collect();
            MxArray::eval_arrays_with_context(&refs, "dit21_repack_q8_cuda_mxfp8")?;
        }
        Ok(Some(proj))
    }

    #[inline]
    pub fn is_splash_q8(&self) -> bool {
        matches!(self, Self::SplashQ8(_))
    }

    #[inline]
    pub fn is_sym_q8_simd(&self) -> bool {
        matches!(self, Self::SymQ8Simd { .. })
    }

    #[inline]
    pub fn is_cuda_q8(&self) -> bool {
        matches!(self, Self::CudaQ8 { .. })
    }

    #[inline]
    pub fn is_cuda_mxfp8(&self) -> bool {
        matches!(self, Self::CudaMxfp8 { .. })
    }

    #[inline]
    pub fn as_splash_q8(&self) -> Option<&SplashTiled64Q8Linear> {
        match self {
            Self::SplashQ8(s) => Some(s),
            _ => None,
        }
    }

    pub fn out_features(&self) -> Result<i64> {
        match self {
            Self::SplashQ8(s) => Ok(s.out_features()),
            Self::SymQ8Simd { out_features, .. }
            | Self::CudaQ8 { out_features, .. }
            | Self::CudaMxfp8 { out_features, .. } => Ok(*out_features),
            Self::Quantized(q) => q.get_weight().shape_at(0),
            Self::Standard(l) => l.weight_ref().shape_at(0),
        }
    }

    /// Standard forward pass: `x @ W^T`.
    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        match self {
            Self::SplashQ8(s) => s.forward(x),
            Self::SymQ8Simd {
                weight_u32,
                scales_f16,
                out_features,
                in_features,
            } => sym_q8_simd_forward(x, weight_u32, scales_f16, None, *out_features, *in_features),
            Self::CudaQ8 {
                weight_u32,
                scales_f16,
                out_features,
                in_features,
                w_is_signed,
            } => cuda_q8_forward(
                x,
                weight_u32,
                scales_f16,
                *out_features,
                *in_features,
                *w_is_signed,
            ),
            Self::CudaMxfp8 {
                w_u32,
                s_swz_u8,
                out_features,
                in_features,
            } => cuda_mxfp8_forward(x, w_u32, s_swz_u8, *out_features, *in_features),
            Self::Quantized(q) => q.forward(x),
            Self::Standard(l) => l.forward(x),
        }
    }

    /// Forward pass with fused SwiGLU epilogue: `silu(gate) * (x @ W^T)`.
    pub fn forward_swiglu(&self, x: &MxArray, gate: &MxArray) -> Result<MxArray> {
        match self {
            Self::SplashQ8(s) => s.forward_swiglu(x, gate),
            Self::SymQ8Simd {
                weight_u32,
                scales_f16,
                out_features,
                in_features,
            } => sym_q8_simd_forward(
                x,
                weight_u32,
                scales_f16,
                Some(gate),
                *out_features,
                *in_features,
            ),
            Self::CudaQ8 {
                weight_u32,
                scales_f16,
                out_features,
                in_features,
                w_is_signed,
            } => {
                let up = cuda_q8_forward(
                    x,
                    weight_u32,
                    scales_f16,
                    *out_features,
                    *in_features,
                    *w_is_signed,
                )?;
                Activations::swiglu_compiled(gate, &up)
            }
            Self::CudaMxfp8 {
                w_u32,
                s_swz_u8,
                out_features,
                in_features,
            } => {
                let up = cuda_mxfp8_forward(x, w_u32, s_swz_u8, *out_features, *in_features)?;
                Activations::swiglu_compiled(gate, &up)
            }
            Self::Quantized(q) => {
                let up = q.forward(x)?;
                Activations::swiglu_compiled(gate, &up)
            }
            Self::Standard(l) => {
                let up = l.forward(x)?;
                Activations::swiglu_compiled(gate, &up)
            }
        }
    }

    /// Forward pass consuming pre-quantized per-64 symmetric INT8 `(xq, x_sa)` on Metal 4 NAX
    /// (`SplashQ8`) or CUDA SM >= 8.0 (`CudaQ8`).
    pub fn forward_prequantized(
        &self,
        xq: &MxArray,
        x_sa: &MxArray,
        rows: i32,
        out_ndim: i32,
    ) -> Result<Option<MxArray>> {
        match self {
            Self::SplashQ8(s) => s.forward_prequantized(xq, x_sa, rows, out_ndim, false),
            Self::CudaQ8 { out_features, .. } => {
                if (out_ndim != 2 && out_ndim != 3) || rows <= 0 || !qwen_image_cuda_fast_enabled()
                {
                    return Ok(None);
                }
                let Ok(n_i32) = i32::try_from(*out_features) else {
                    return Ok(None);
                };
                if n_i32 <= 0 {
                    return Ok(None);
                }
                if out_ndim == 3 {
                    self.forward_prequantized_shape(xq, x_sa, &[1, rows, n_i32])
                } else {
                    self.forward_prequantized_shape(xq, x_sa, &[rows, n_i32])
                }
            }
            _ => Ok(None),
        }
    }

    /// Forward pass consuming pre-quantized per-64 symmetric INT8 `(xq, x_sa)` on CUDA SM >= 8.0
    /// (`CudaQ8`) with an arbitrary explicit output shape (`[B, S, N]` or `[M, N]`), passing
    /// `w_is_signed` directly and avoiding post-GEMM reshapes.
    fn forward_prequantized_shape(
        &self,
        xq: &MxArray,
        x_sa: &MxArray,
        out_shape: &[i32],
    ) -> Result<Option<MxArray>> {
        match self {
            Self::CudaQ8 {
                weight_u32,
                scales_f16,
                w_is_signed,
                ..
            } => {
                if out_shape.len() < 2
                    || out_shape.len() > 8
                    || out_shape.iter().any(|&d| d <= 0)
                    || !qwen_image_cuda_fast_enabled()
                {
                    return Ok(None);
                }
                // SAFETY: live `MxArray` handles; `out_shape` has `out_shape.len()` positive dims.
                let raw = unsafe {
                    sys::mlx_qwen_image_21_q8_prefill_int8_signed_cuda(
                        xq.as_raw_ptr().cast_const(),
                        x_sa.as_raw_ptr().cast_const(),
                        weight_u32.as_raw_ptr().cast_const(),
                        scales_f16.as_raw_ptr().cast_const(),
                        out_shape.as_ptr(),
                        out_shape.len() as i32,
                        *w_is_signed,
                    )
                };
                if raw.is_null() {
                    Ok(None)
                } else {
                    Ok(Some(MxArray::from_handle(
                        raw,
                        "qwen_image_21_q8_prefill_int8_signed_cuda",
                    )?))
                }
            }
            _ => Ok(None),
        }
    }

    /// CUDA SM >= 8.0 `CudaQ8` INT8 prefill GEMM with fused tanh-gated residual add
    /// (`residual + tanh_gate * (xq @ W^T)`) directly in the GEMM epilogue.
    #[allow(clippy::too_many_arguments)]
    fn forward_prequantized_gated_add(
        &self,
        xq: &MxArray,
        x_sa: &MxArray,
        residual: &MxArray,
        tanh_gate_t: &MxArray,
        tanh_gate_0: Option<&MxArray>,
        prefix_len: i64,
        seq_len: i64,
        out_shape: &[i32],
    ) -> Result<Option<MxArray>> {
        match self {
            Self::CudaQ8 {
                weight_u32,
                scales_f16,
                w_is_signed,
                ..
            } => {
                if out_shape.len() < 2
                    || out_shape.len() > 8
                    || out_shape.iter().any(|&d| d <= 0)
                    || !qwen_image_cuda_fast_enabled()
                {
                    return Ok(None);
                }
                let Ok(seq_i32) = i32::try_from(seq_len) else {
                    return Ok(None);
                };
                if seq_i32 <= 0 {
                    return Ok(None);
                }
                // SAFETY: live `MxArray` handles; `tanh_gate_0` may be null; `out_shape` is valid.
                let raw = unsafe {
                    sys::mlx_qwen_image_21_q8_prefill_int8_gated_add_cuda(
                        xq.as_raw_ptr().cast_const(),
                        x_sa.as_raw_ptr().cast_const(),
                        weight_u32.as_raw_ptr().cast_const(),
                        scales_f16.as_raw_ptr().cast_const(),
                        residual.as_raw_ptr().cast_const(),
                        tanh_gate_t.as_raw_ptr().cast_const(),
                        opt_ptr(tanh_gate_0),
                        prefix_len,
                        seq_i32,
                        out_shape.as_ptr(),
                        out_shape.len() as i32,
                        *w_is_signed,
                    )
                };
                if raw.is_null() {
                    Ok(None)
                } else {
                    Ok(Some(MxArray::from_handle(
                        raw,
                        "qwen_image_21_q8_prefill_int8_gated_add_cuda",
                    )?))
                }
            }
            _ => Ok(None),
        }
    }

    /// Blackwell (`SM >= 10`) native MXFP8 pre-quantized GEMM -> BF16 with explicit output shape.
    ///
    /// A loaded `CudaMxfp8` projection only stores MXFP8 weights, so this dispatches whenever
    /// CUDA is active regardless of `MLX_QWEN_IMAGE_CUDA_FAST` / `MLX_QWEN_IMAGE_CUDA_MXFP8`.
    fn forward_mxfp8_prequantized(
        &self,
        xq_u32: &MxArray,
        xs_swz_u8: &MxArray,
        out_shape: &[i32],
    ) -> Result<Option<MxArray>> {
        match self {
            Self::CudaMxfp8 {
                w_u32, s_swz_u8, ..
            } => {
                if out_shape.len() < 2
                    || out_shape.len() > 8
                    || out_shape.iter().any(|&d| d <= 0)
                    || !cuda_ops_available()
                {
                    return Ok(None);
                }
                // SAFETY: live `MxArray` handles; `out_shape` has `out_shape.len()` positive dims.
                let raw = unsafe {
                    sys::mlx_qwen_image_21_mxfp8_prefill_cuda(
                        xq_u32.as_raw_ptr().cast_const(),
                        xs_swz_u8.as_raw_ptr().cast_const(),
                        w_u32.as_raw_ptr().cast_const(),
                        s_swz_u8.as_raw_ptr().cast_const(),
                        out_shape.as_ptr(),
                        out_shape.len() as i32,
                    )
                };
                if raw.is_null() {
                    Ok(None)
                } else {
                    Ok(Some(MxArray::from_handle(
                        raw,
                        "qwen_image_21_mxfp8_prefill_cuda",
                    )?))
                }
            }
            _ => Ok(None),
        }
    }

    /// Forward pass consuming pre-quantized Splash Tiled64 INT8 `(xq, x_sa)` with fused SwiGLU
    /// epilogue and direct INT8 `(xq_out, x_sa_out)` emission (`emit_bf16 = false`).
    pub fn forward_prequantized_swiglu_i8out(
        &self,
        xq: &MxArray,
        x_sa: &MxArray,
        gate: &MxArray,
        rows: i32,
        out_shape: &[i32],
    ) -> Result<Option<(MxArray, MxArray)>> {
        match self {
            Self::SplashQ8(s) => {
                s.forward_prequantized_swiglu_i8out(xq, x_sa, gate, rows, out_shape)
            }
            _ => Ok(None),
        }
    }
}

/// Dispatch `mlx_qwen_image_21_q8_gemm_simd` (with optional fused SwiGLU `gate`) on BF16 Metal,
/// falling back cleanly to MLX affine `quantized_matmul` on non-BF16 / non-Metal inputs.
fn sym_q8_simd_forward(
    x: &MxArray,
    weight_u32: &MxArray,
    scales_f16: &MxArray,
    gate: Option<&MxArray>,
    out_features: i64,
    in_features: i64,
) -> Result<MxArray> {
    let orig_dtype = x.dtype()?;
    let x_shape = x.shape()?;
    let x_ndim = x_shape.len();
    if x_ndim == 0 || x_shape[x_ndim - 1] != in_features {
        return Err(Error::from_reason(format!(
            "DiT21Proj::SymQ8Simd: expected trailing dim {in_features}, got {:?}",
            x_shape.as_ref()
        )));
    }

    let can_simd = metal_ops_available()
        && orig_dtype == DType::BFloat16
        && gate.is_none_or(|g| g.dtype().ok() == Some(DType::BFloat16));

    if can_simd {
        let (x_in, gate_in, squeeze_1d) = if x_ndim == 1 {
            let x2 = x.reshape(&[1, in_features])?;
            let g2 = match gate {
                Some(g) => Some(g.reshape(&[1, out_features])?),
                None => None,
            };
            (x2, g2, true)
        } else {
            (x.clone(), gate.cloned(), false)
        };
        let gate_ptr = gate_in
            .as_ref()
            .map_or(std::ptr::null(), |g| g.as_raw_ptr().cast_const());
        // SAFETY: live `MxArray` handles; `gate_ptr` is null for plain GEMM or points to BF16 gate.
        let raw = unsafe {
            sys::mlx_qwen_image_21_q8_gemm_simd(
                x_in.as_raw_ptr().cast_const(),
                weight_u32.as_raw_ptr().cast_const(),
                scales_f16.as_raw_ptr().cast_const(),
                gate_ptr,
            )
        };
        if !raw.is_null() {
            let out = MxArray::from_handle(raw, "qwen_image_21_q8_gemm_simd")?;
            return if squeeze_1d {
                out.reshape(&[out_features])
            } else {
                Ok(out)
            };
        }
    }

    // Portable / non-BF16 fallback via MLX affine quantized_matmul with symmetric -128 * scales.
    let biases = scales_f16
        .astype(DType::Float32)?
        .mul_scalar(-128.0)?
        .astype(DType::Float16)?;
    let handle = unsafe {
        sys::mlx_quantized_matmul(
            x.as_raw_ptr(),
            weight_u32.as_raw_ptr(),
            scales_f16.as_raw_ptr(),
            biases.as_raw_ptr(),
            true,
            32,
            8,
            c"affine".as_ptr(),
        )
    };
    let mut y = MxArray::from_handle(handle, "dit21_sym_q8_affine_fallback")?;
    if y.dtype()? != orig_dtype {
        y = y.astype(orig_dtype)?;
    }
    if let Some(g) = gate {
        y = Activations::swiglu_compiled(g, &y)?;
    }
    Ok(y)
}

/// Dispatch CUDA symmetric `Q8_0` linear projection without a persistent `.biases` sidecar:
/// - `1..=32` rows (`K % 32 == 0`): `mlx_affine_q8_few_cuda(..., biases = null)`
/// - `33..=65_535` rows (`K % 64 == 0, N % 2 == 0`): `mlx_qwen_image_21_q8_prefill_cuda`
/// - Otherwise / non-BF16: synthesize `-128 * scales` lazily and call `mlx_quantized_matmul`.
fn cuda_q8_forward(
    x: &MxArray,
    weight_u32: &MxArray,
    scales_f16: &MxArray,
    out_features: i64,
    in_features: i64,
    w_is_signed: bool,
) -> Result<MxArray> {
    let orig_dtype = x.dtype()?;
    let x_shape = x.shape()?;
    let x_ndim = x_shape.len();
    if x_ndim == 0 || x_shape[x_ndim - 1] != in_features {
        return Err(Error::from_reason(format!(
            "DiT21Proj::CudaQ8: expected trailing dim {in_features}, got {:?}",
            x_shape.as_ref()
        )));
    }

    // `mlx_affine_q8_few_cuda`, `mlx_qwen_image_21_q8_prefill_cuda(..., false)`, and MLX affine
    // `quantized_matmul` all expect biased `[0..255]` Q8_0 nibbles. If `weight_u32` was pre-XOR'd
    // to signed INT8 at load time, XOR it back once for this BF16 / fallback call.
    let biased_weight_owned = if w_is_signed {
        // SAFETY: live `MxArray` handle; returns a new uint32 array with `^ 0x80808080`.
        let raw = unsafe {
            sys::mlx_qwen_image_21_q8_xor_sign_cuda(weight_u32.as_raw_ptr().cast_const())
        };
        if raw.is_null() {
            return Err(Error::from_reason(
                "DiT21Proj::CudaQ8: failed to restore biased Q8_0 weights for BF16/fallback path",
            ));
        }
        Some(MxArray::from_handle(raw, "qwen_image_21_q8_xor_sign_cuda")?)
    } else {
        None
    };
    let w_biased = biased_weight_owned.as_ref().unwrap_or(weight_u32);

    if cuda_ops_available() && orig_dtype == DType::BFloat16 {
        let (x_in, squeeze_1d) = if x_ndim == 1 {
            (x.reshape(&[1, in_features])?, true)
        } else {
            (x.clone(), false)
        };
        let total_rows = (x_in.size()? as i64) / in_features;

        if (1..=32).contains(&total_rows) && in_features >= 32 && in_features % 32 == 0 {
            // SAFETY: live `MxArray` handles; null biases selects exact symmetric Q8_0 (`-128 * scales`).
            let raw = unsafe {
                sys::mlx_affine_q8_few_cuda(
                    x_in.as_raw_ptr(),
                    w_biased.as_raw_ptr(),
                    scales_f16.as_raw_ptr(),
                    std::ptr::null_mut(),
                )
            };
            if !raw.is_null() {
                let out = MxArray::from_handle(raw, "dit21_cuda_q8_few")?;
                return if squeeze_1d {
                    out.reshape(&[out_features])
                } else {
                    Ok(out)
                };
            }
        } else if qwen_image_cuda_fast_enabled()
            && (33..=65_535).contains(&total_rows)
            && in_features >= 32
            && in_features % 32 == 0
            && out_features >= 2
            && out_features % 2 == 0
        {
            // Direct BF16-activation path (`forward()`): use exact BF16 TC MMA so one-shot
            // boundary projections (`img_in`, `txt_in`, `proj_out`) and `with_force_non_nax(true)`
            // stay exact BF16 without activation-quantization noise; the 32-block INT8 TC chain
            // enters through `forward_prequantized` and `forward_prequantized_gate_up_swiglu_i8out`.
            // SAFETY: live `MxArray` handles; C++ validates SM >= 8.0, shapes, and dtypes.
            let raw = unsafe {
                sys::mlx_qwen_image_21_q8_prefill_cuda(
                    x_in.as_raw_ptr().cast_const(),
                    w_biased.as_raw_ptr().cast_const(),
                    scales_f16.as_raw_ptr().cast_const(),
                    false,
                )
            };
            if !raw.is_null() {
                let out = MxArray::from_handle(raw, "dit21_cuda_q8_prefill")?;
                return if squeeze_1d {
                    out.reshape(&[out_features])
                } else {
                    Ok(out)
                };
            }
        }
    }

    // Portable / non-BF16 / >65535-row fallback via MLX affine quantized_matmul with symmetric -128 * scales.
    let biases = scales_f16
        .astype(DType::Float32)?
        .mul_scalar(-128.0)?
        .astype(DType::Float16)?;
    let handle = unsafe {
        sys::mlx_quantized_matmul(
            x.as_raw_ptr(),
            w_biased.as_raw_ptr(),
            scales_f16.as_raw_ptr(),
            biases.as_raw_ptr(),
            true,
            32,
            8,
            c"affine".as_ptr(),
        )
    };
    let mut y = MxArray::from_handle(handle, "dit21_cuda_q8_affine_fallback")?;
    if y.dtype()? != orig_dtype {
        y = y.astype(orig_dtype)?;
    }
    Ok(y)
}

/// Dispatch Blackwell native MXFP8 linear projection from a dense activation tensor `x [..., K]`
/// (`K >= 128 && K % 128 == 0`, `N >= 16 && N % 16 == 0`) by viewing `x` as zero-copy physical
/// BSHD `[1, K/128, M, 128]` into `mlx_qwen_image_21_bhsd_to_mxfp8_cuda` followed by
/// `mlx_qwen_image_21_mxfp8_prefill_cuda`.
fn cuda_mxfp8_forward(
    x: &MxArray,
    w_u32: &MxArray,
    s_swz_u8: &MxArray,
    out_features: i64,
    in_features: i64,
) -> Result<MxArray> {
    let orig_dtype = x.dtype()?;
    let x_shape = x.shape()?;
    let x_ndim = x_shape.len();
    if x_ndim == 0 || x_shape[x_ndim - 1] != in_features {
        return Err(Error::from_reason(format!(
            "DiT21Proj::CudaMxfp8: expected trailing dim {in_features}, got {:?}",
            x_shape.as_ref()
        )));
    }
    if in_features < 128 || in_features % 128 != 0 {
        return Err(Error::from_reason(format!(
            "DiT21Proj::CudaMxfp8: in_features ({in_features}) must be a positive multiple of 128"
        )));
    }
    let x_bf16 = if orig_dtype == DType::BFloat16 {
        x.clone()
    } else {
        x.astype(DType::BFloat16)?
    };
    let total_rows = (x_bf16.size()? as i64) / in_features;
    let h_blocks = in_features / 128;
    // View `[M, K]` as physically-BSHD `[1, H, M, 128]` so `bhsd_to_mxfp8_cuda` quantizes zero-copy.
    let x_4d = x_bf16
        .reshape(&[1, total_rows, h_blocks, 128])?
        .transpose(Some(&[0, 2, 1, 3]))?;
    let (xq_u32, xs_swz_u8) = try_bhsd_to_mxfp8(&x_4d)?.ok_or_else(|| {
        Error::from_reason("DiT21Proj::CudaMxfp8: bhsd_to_mxfp8_cuda declined dense activation")
    })?;

    let n_i32 = i32::try_from(out_features).map_err(|_| {
        Error::from_reason(format!(
            "DiT21Proj::CudaMxfp8: out_features overflow ({out_features})"
        ))
    })?;
    let mut out_shape_i32 = Vec::with_capacity(x_ndim.max(2));
    if x_ndim == 1 {
        out_shape_i32.push(1);
        out_shape_i32.push(n_i32);
    } else {
        for &dim in &x_shape[..x_ndim - 1] {
            let d = i32::try_from(dim).map_err(|_| {
                Error::from_reason(format!("DiT21Proj::CudaMxfp8: shape dim overflow ({dim})"))
            })?;
            out_shape_i32.push(d);
        }
        out_shape_i32.push(n_i32);
    }

    // SAFETY: live `MxArray` handles; `out_shape_i32` has valid positive dimensions.
    let raw = unsafe {
        sys::mlx_qwen_image_21_mxfp8_prefill_cuda(
            xq_u32.as_raw_ptr().cast_const(),
            xs_swz_u8.as_raw_ptr().cast_const(),
            w_u32.as_raw_ptr().cast_const(),
            s_swz_u8.as_raw_ptr().cast_const(),
            out_shape_i32.as_ptr(),
            out_shape_i32.len() as i32,
        )
    };
    if raw.is_null() {
        return Err(Error::from_reason(
            "DiT21Proj::CudaMxfp8: mlx_qwen_image_21_mxfp8_prefill_cuda declined",
        ));
    }
    let mut y = MxArray::from_handle(raw, "qwen_image_21_mxfp8_prefill_cuda")?;
    if x_ndim == 1 {
        y = y.reshape(&[out_features])?;
    }
    if orig_dtype != DType::BFloat16 {
        y = y.astype(orig_dtype)?;
    }
    Ok(y)
}

/// Attention QKV projection: single fused `[3 * inner_dim, inner_dim]` GEMM by default,
/// with a `Split` fallback only for mixed-quant checkpoints whose Q/K/V quant types differ.
#[allow(clippy::large_enum_variant)]
pub enum DiT21QkvProj {
    Fused(DiT21Proj),
    Split {
        q: DiT21Proj,
        k: DiT21Proj,
        v: DiT21Proj,
    },
}

// ── Fused Metal Primitives & Exact Portable Fallbacks ───────────────────────

#[inline]
fn opt_ptr(a: Option<&MxArray>) -> *const sys::mlx_array {
    a.map_or(std::ptr::null(), |x| x.as_raw_ptr().cast_const())
}

/// Portable scale-only AdaLN modulation `normed * scale_plus_one`, where `scale_t_p1` (and
/// optional `scale_0_p1`) are precomputed FP32 `(scale + 1.0)` tensors. Selects `scale_0_p1` for
/// `[0..prefix_len]` and `scale_t_p1` for `[prefix_len..seq_len]` when `scale_0_p1` is present.
fn scale_modulate_portable(
    normed: &MxArray,
    scale_t_p1: &MxArray,
    scale_0_p1: Option<&MxArray>,
    prefix_len: i64,
) -> Result<MxArray> {
    let orig_dtype = normed.dtype()?;
    let seq_len = normed.shape_at(1)?;
    let res = if let Some(s0) = scale_0_p1
        && prefix_len > 0
    {
        if prefix_len >= seq_len {
            normed.mul(s0)?
        } else {
            let prefix = normed.slice_axis(1, 0, prefix_len)?;
            let target = normed.slice_axis(1, prefix_len, seq_len)?;
            let p_mod = prefix.mul(s0)?;
            let t_mod = target.mul(scale_t_p1)?;
            MxArray::concatenate(&p_mod, &t_mod, 1)?
        }
    } else {
        normed.mul(scale_t_p1)?
    };
    if res.dtype()? == orig_dtype {
        Ok(res)
    } else {
        res.astype(orig_dtype)
    }
}

/// Portable tanh-gated residual add `x + tanh_gate * delta`, where `tanh_gate_t` (and optional
/// `tanh_gate_0`) are precomputed FP32 `tanh(gate)` tensors. Selects `tanh_gate_0` for
/// `[0..prefix_len]` and `tanh_gate_t` for `[prefix_len..seq_len]` when `tanh_gate_0` is present.
fn tanh_gated_add_portable(
    x: &MxArray,
    delta: &MxArray,
    tanh_gate_t: &MxArray,
    tanh_gate_0: Option<&MxArray>,
    prefix_len: i64,
) -> Result<MxArray> {
    let orig_dtype = x.dtype()?;
    let seq_len = x.shape_at(1)?;
    let gated = if let Some(g0) = tanh_gate_0
        && prefix_len > 0
    {
        if prefix_len >= seq_len {
            delta.mul(g0)?
        } else {
            let p_d = delta.slice_axis(1, 0, prefix_len)?;
            let t_d = delta.slice_axis(1, prefix_len, seq_len)?;
            let p_g = p_d.mul(g0)?;
            let t_g = t_d.mul(tanh_gate_t)?;
            MxArray::concatenate(&p_g, &t_g, 1)?
        }
    } else {
        delta.mul(tanh_gate_t)?
    };
    let sum = x.add(&gated)?;
    if sum.dtype()? == orig_dtype {
        Ok(sum)
    } else {
        sum.astype(orig_dtype)
    }
}

/// Affine-free LayerNorm + scale-only AdaLN modulation `LayerNorm(x, eps) * scale_plus_one`,
/// dispatching to Metal `mlx_qwen_image_21_ln_mod_precomputed` with exact portable MLX fallback.
fn ln_mod_21(
    x: &MxArray,
    scale_t_p1: &MxArray,
    scale_0_p1: Option<&MxArray>,
    prefix_len: i64,
    eps: f32,
) -> Result<MxArray> {
    if gpu_fused_ops_available() {
        // SAFETY: live `MxArray` handles; `scale_0_p1` may be null.
        let handle = unsafe {
            sys::mlx_qwen_image_21_ln_mod_precomputed(
                x.as_raw_ptr().cast_const(),
                scale_t_p1.as_raw_ptr().cast_const(),
                opt_ptr(scale_0_p1),
                prefix_len,
                eps,
            )
        };
        if !handle.is_null() {
            return MxArray::from_handle(handle, "qwen_image_21_ln_mod_precomputed");
        }
    }
    let normed = layer_norm_no_affine(x, eps)?;
    scale_modulate_portable(&normed, scale_t_p1, scale_0_p1, prefix_len)
}

/// Try fused `B >= 1, C == 4096` BF16 affine-free LayerNorm + precomputed scale-only AdaLN
/// modulation + per-64 symmetric INT8 quantization (`out_m` skipped when `emit_m == false`).
fn try_ln_mod_4096_i8(
    x: &MxArray,
    scale_t_p1: &MxArray,
    scale_0_p1: Option<&MxArray>,
    prefix_len: i64,
    eps: f32,
    emit_m: bool,
) -> Result<Option<(Option<MxArray>, MxArray, MxArray)>> {
    if !gpu_fused_ops_available() {
        return Ok(None);
    }
    let mut m_out = std::ptr::null_mut();
    let mut xq_out = std::ptr::null_mut();
    let mut x_sa_out = std::ptr::null_mut();
    // SAFETY: live `MxArray` handles; `out_m` is null when `emit_m == false`.
    let ok = unsafe {
        sys::mlx_qwen_image_21_ln_mod_4096_i8_precomputed(
            x.as_raw_ptr().cast_const(),
            scale_t_p1.as_raw_ptr().cast_const(),
            opt_ptr(scale_0_p1),
            prefix_len,
            eps,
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
        Some(MxArray::from_handle(
            m_out,
            "qwen_image_21_ln_mod_4096_i8_precomputed:m",
        ))
    } else {
        None
    };
    let xq_res = MxArray::from_handle(xq_out, "qwen_image_21_ln_mod_4096_i8_precomputed:xq");
    let sa_res = MxArray::from_handle(x_sa_out, "qwen_image_21_ln_mod_4096_i8_precomputed:x_sa");
    let m = match m_res {
        Some(r) => Some(r?),
        None => None,
    };
    Ok(Some((m, xq_res?, sa_res?)))
}

/// Tanh-gated residual add (`x + tanh_gate * delta`) + optional affine-free LayerNorm +
/// scale-only AdaLN modulation using precomputed FP32 `tanh(gate)` and `(scale + 1.0)`,
/// dispatching to Metal `mlx_qwen_image_21_tanh_gated_add_ln_mod_precomputed` with exact
/// portable fallback.
#[allow(clippy::too_many_arguments)]
fn tanh_gated_add_ln_mod_21(
    x: &MxArray,
    delta: &MxArray,
    tanh_gate_t: &MxArray,
    tanh_gate_0: Option<&MxArray>,
    scale_t_p1: Option<&MxArray>,
    scale_0_p1: Option<&MxArray>,
    prefix_len: i64,
    eps: f32,
    emit_h: bool,
) -> Result<(Option<MxArray>, Option<MxArray>)> {
    let emit_norm = scale_t_p1.is_some();
    if gpu_fused_ops_available() && (emit_h || emit_norm) {
        let mut h_out = std::ptr::null_mut();
        let mut norm_out = std::ptr::null_mut();
        // SAFETY: live `MxArray` handles; optional output slots are null when disabled.
        let ok = unsafe {
            sys::mlx_qwen_image_21_tanh_gated_add_ln_mod_precomputed(
                x.as_raw_ptr().cast_const(),
                delta.as_raw_ptr().cast_const(),
                tanh_gate_t.as_raw_ptr().cast_const(),
                opt_ptr(tanh_gate_0),
                opt_ptr(scale_t_p1),
                opt_ptr(scale_0_p1),
                prefix_len,
                eps,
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
        if ok && (!emit_h || !h_out.is_null()) && (!emit_norm || !norm_out.is_null()) {
            if !emit_h && !h_out.is_null() {
                unsafe { sys::mlx_array_delete(h_out) };
            }
            if !emit_norm && !norm_out.is_null() {
                unsafe { sys::mlx_array_delete(norm_out) };
            }
            let h_res = if emit_h {
                Some(MxArray::from_handle(
                    h_out,
                    "qwen_image_21_tanh_gated_add_ln_mod_precomputed:h",
                ))
            } else {
                None
            };
            let n_res = if emit_norm {
                Some(MxArray::from_handle(
                    norm_out,
                    "qwen_image_21_tanh_gated_add_ln_mod_precomputed:norm",
                ))
            } else {
                None
            };
            let h = match h_res {
                Some(r) => Some(r?),
                None => None,
            };
            let norm = match n_res {
                Some(r) => Some(r?),
                None => None,
            };
            return Ok((h, norm));
        }
        if !h_out.is_null() {
            unsafe { sys::mlx_array_delete(h_out) };
        }
        if !norm_out.is_null() {
            unsafe { sys::mlx_array_delete(norm_out) };
        }
    }

    let h = tanh_gated_add_portable(x, delta, tanh_gate_t, tanh_gate_0, prefix_len)?;
    let norm = match scale_t_p1 {
        Some(st) => {
            let ln = layer_norm_no_affine(&h, eps)?;
            Some(scale_modulate_portable(&ln, st, scale_0_p1, prefix_len)?)
        }
        None => None,
    };
    Ok((if emit_h { Some(h) } else { None }, norm))
}

/// Try fused `B >= 1, C == 4096` BF16 tanh-gated residual add + affine-free LayerNorm +
/// precomputed scale-only AdaLN modulation + per-64 symmetric INT8 quantization
/// (`out_h` and `out_m` both optional).
#[allow(clippy::too_many_arguments)]
fn try_tanh_gated_add_ln_mod_4096_i8(
    x: &MxArray,
    delta: &MxArray,
    tanh_gate_t: &MxArray,
    tanh_gate_0: Option<&MxArray>,
    scale_t_p1: &MxArray,
    scale_0_p1: Option<&MxArray>,
    prefix_len: i64,
    eps: f32,
    emit_h: bool,
    emit_m: bool,
) -> Result<Option<(Option<MxArray>, Option<MxArray>, MxArray, MxArray)>> {
    if !gpu_fused_ops_available() {
        return Ok(None);
    }
    let mut h_out = std::ptr::null_mut();
    let mut m_out = std::ptr::null_mut();
    let mut xq_out = std::ptr::null_mut();
    let mut x_sa_out = std::ptr::null_mut();
    // SAFETY: live `MxArray` handles; optional slots are null when disabled.
    let ok = unsafe {
        sys::mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_i8_precomputed(
            x.as_raw_ptr().cast_const(),
            delta.as_raw_ptr().cast_const(),
            tanh_gate_t.as_raw_ptr().cast_const(),
            opt_ptr(tanh_gate_0),
            scale_t_p1.as_raw_ptr().cast_const(),
            opt_ptr(scale_0_p1),
            prefix_len,
            eps,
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
            "qwen_image_21_tanh_gated_add_ln_mod_4096_i8_precomputed:h",
        ))
    } else {
        None
    };
    let m_res = if emit_m {
        Some(MxArray::from_handle(
            m_out,
            "qwen_image_21_tanh_gated_add_ln_mod_4096_i8_precomputed:m",
        ))
    } else {
        None
    };
    let xq_res = MxArray::from_handle(
        xq_out,
        "qwen_image_21_tanh_gated_add_ln_mod_4096_i8_precomputed:xq",
    );
    let sa_res = MxArray::from_handle(
        x_sa_out,
        "qwen_image_21_tanh_gated_add_ln_mod_4096_i8_precomputed:x_sa",
    );
    let h = match h_res {
        Some(r) => Some(r?),
        None => None,
    };
    let m = match m_res {
        Some(r) => Some(r?),
        None => None,
    };
    Ok(Some((h, m, xq_res?, sa_res?)))
}

/// Single-stream QKV split + per-head QK RMSNorm + interleaved FP32 3D RoPE + BHSD + optional
/// prefix KV splice, dispatching to 0-barrier Metal `mlx_qwen_image_21_qkv_norm_rope` with exact
/// portable MLX fallback.
#[allow(clippy::too_many_arguments)]
fn qkv_norm_rope_21(
    qkv: &MxArray,
    norm_q_w: &MxArray,
    norm_k_w: &MxArray,
    cos: &MxArray,
    sin: &MxArray,
    prefix_k: Option<&MxArray>,
    prefix_v: Option<&MxArray>,
    num_heads: i64,
    eps: f32,
) -> Result<(MxArray, MxArray, MxArray)> {
    let active_prefix = match (prefix_k, prefix_v) {
        (Some(pk), Some(pv)) if pk.shape_at(2)? > 0 => Some((pk, pv)),
        _ => None,
    };
    if gpu_fused_ops_available()
        && let Ok(h_i32) = i32::try_from(num_heads)
    {
        let mut out_q = std::ptr::null_mut();
        let mut out_k = std::ptr::null_mut();
        let mut out_v = std::ptr::null_mut();
        let (pk_ptr, pv_ptr) = match active_prefix {
            Some((pk, pv)) => (pk.as_raw_ptr().cast_const(), pv.as_raw_ptr().cast_const()),
            None => (std::ptr::null(), std::ptr::null()),
        };
        // SAFETY: live `MxArray` handles; optional prefix KV pointers are either both non-null or both null.
        let ok = unsafe {
            sys::mlx_qwen_image_21_qkv_norm_rope(
                qkv.as_raw_ptr().cast_const(),
                norm_q_w.as_raw_ptr().cast_const(),
                norm_k_w.as_raw_ptr().cast_const(),
                cos.as_raw_ptr().cast_const(),
                sin.as_raw_ptr().cast_const(),
                pk_ptr,
                pv_ptr,
                h_i32,
                eps,
                &mut out_q,
                &mut out_k,
                &mut out_v,
            )
        };
        if ok && !out_q.is_null() && !out_k.is_null() && !out_v.is_null() {
            let q_res = MxArray::from_handle(out_q, "qwen_image_21_qkv_norm_rope:q");
            let k_res = MxArray::from_handle(out_k, "qwen_image_21_qkv_norm_rope:k");
            let v_res = MxArray::from_handle(out_v, "qwen_image_21_qkv_norm_rope:v");
            return Ok((q_res?, k_res?, v_res?));
        }
        if !out_q.is_null() {
            unsafe { sys::mlx_array_delete(out_q) };
        }
        if !out_k.is_null() {
            unsafe { sys::mlx_array_delete(out_k) };
        }
        if !out_v.is_null() {
            unsafe { sys::mlx_array_delete(out_v) };
        }
    }

    // Portable fallback.
    let shape = qkv.shape()?;
    let (b, s, qkv_dim) = (shape[0], shape[1], shape[2]);
    let inner_dim = qkv_dim / 3;
    let head_dim = inner_dim / num_heads;
    let mut parts = qkv.split(3, Some(-1))?;
    let v_flat = parts
        .pop()
        .ok_or_else(|| Error::from_reason("qkv_norm_rope_21: missing V"))?;
    let k_flat = parts
        .pop()
        .ok_or_else(|| Error::from_reason("qkv_norm_rope_21: missing K"))?;
    let q_flat = parts
        .pop()
        .ok_or_else(|| Error::from_reason("qkv_norm_rope_21: missing Q"))?;

    let q_4d = q_flat.reshape(&[b, s, num_heads, head_dim])?;
    let k_4d = k_flat.reshape(&[b, s, num_heads, head_dim])?;
    let v_4d = v_flat.reshape(&[b, s, num_heads, head_dim])?;

    let q_norm = rms_norm_scaled(&q_4d, norm_q_w, eps)?.transpose(Some(&[0, 2, 1, 3]))?;
    let k_norm = rms_norm_scaled(&k_4d, norm_k_w, eps)?.transpose(Some(&[0, 2, 1, 3]))?;
    let mut v_bhsd = v_4d.transpose(Some(&[0, 2, 1, 3]))?;

    let q_rot = apply_qwen_image_21_rope(&q_norm, cos, sin)?;
    let mut k_rot = apply_qwen_image_21_rope(&k_norm, cos, sin)?;

    if let Some((pk, pv)) = active_prefix {
        k_rot = MxArray::concatenate(pk, &k_rot, 2)?;
        v_bhsd = MxArray::concatenate(pv, &v_bhsd, 2)?;
    }
    Ok((q_rot, k_rot, v_bhsd))
}

/// Separate Q/K/V fallback path (used only when mixed quant types prevent QKV fusion).
#[allow(clippy::too_many_arguments)]
fn split_qkv_norm_rope_21(
    q_flat: &MxArray,
    k_flat: &MxArray,
    v_flat: &MxArray,
    norm_q: &RMSNorm,
    norm_k: &RMSNorm,
    cos: &MxArray,
    sin: &MxArray,
    prefix_k: Option<&MxArray>,
    prefix_v: Option<&MxArray>,
    num_heads: i64,
    head_dim: i64,
) -> Result<(MxArray, MxArray, MxArray)> {
    let b = q_flat.shape_at(0)?;
    let s = q_flat.shape_at(1)?;
    let q_norm = norm_q
        .forward(&q_flat.reshape(&[b, s, num_heads, head_dim])?)?
        .transpose(Some(&[0, 2, 1, 3]))?;
    let k_norm = norm_k
        .forward(&k_flat.reshape(&[b, s, num_heads, head_dim])?)?
        .transpose(Some(&[0, 2, 1, 3]))?;
    let mut v_bhsd = v_flat
        .reshape(&[b, s, num_heads, head_dim])?
        .transpose(Some(&[0, 2, 1, 3]))?;
    let q_rot = apply_qwen_image_21_rope(&q_norm, cos, sin)?;
    let mut k_rot = apply_qwen_image_21_rope(&k_norm, cos, sin)?;
    if let (Some(pk), Some(pv)) = (prefix_k, prefix_v)
        && pk.shape_at(2)? > 0
    {
        k_rot = MxArray::concatenate(pk, &k_rot, 2)?;
        v_bhsd = MxArray::concatenate(pv, &v_bhsd, 2)?;
    }
    Ok((q_rot, k_rot, v_bhsd))
}

/// Try 0-barrier Metal/CUDA SDPA BHSD/BSHD `[B, H, S, 128]` BF16 -> per-64 symmetric INT8 `(xq, x_sa)`.
fn try_bhsd_to_i8(attn_bhsd: &MxArray) -> Result<Option<(MxArray, MxArray)>> {
    if !gpu_fused_ops_available() {
        return Ok(None);
    }
    let mut xq_out = std::ptr::null_mut();
    let mut sa_out = std::ptr::null_mut();
    // SAFETY: live `MxArray` handle and writable output slots.
    let ok = unsafe {
        sys::mlx_qwen_image_21_bhsd_to_i8(
            attn_bhsd.as_raw_ptr().cast_const(),
            &mut xq_out,
            &mut sa_out,
        )
    };
    if !ok || xq_out.is_null() || sa_out.is_null() {
        if !xq_out.is_null() {
            unsafe { sys::mlx_array_delete(xq_out) };
        }
        if !sa_out.is_null() {
            unsafe { sys::mlx_array_delete(sa_out) };
        }
        return Ok(None);
    }
    let xq_res = MxArray::from_handle(xq_out, "qwen_image_21_bhsd_to_i8:xq");
    let sa_res = MxArray::from_handle(sa_out, "qwen_image_21_bhsd_to_i8:x_sa");
    Ok(Some((xq_res?, sa_res?)))
}

/// Try 0-barrier Metal/CUDA pair mode for batched `B = 2` CFG: quantizes two `[1, H, S, 128]` SDPA
/// outputs directly into `(xq [M_pad, H*128], x_sa [H*2, M_pad])` (`M = 2 * S`, zero-copy BSHD).
fn try_bhsd_pair_to_i8(x0: &MxArray, x1: &MxArray) -> Result<Option<(MxArray, MxArray)>> {
    if !gpu_fused_ops_available() {
        return Ok(None);
    }
    let mut xq_out = std::ptr::null_mut();
    let mut sa_out = std::ptr::null_mut();
    // SAFETY: live `MxArray` handles and writable output slots.
    let ok = unsafe {
        sys::mlx_qwen_image_21_bhsd_pair_to_i8(
            x0.as_raw_ptr().cast_const(),
            x1.as_raw_ptr().cast_const(),
            &mut xq_out,
            &mut sa_out,
        )
    };
    if !ok || xq_out.is_null() || sa_out.is_null() {
        if !xq_out.is_null() {
            unsafe { sys::mlx_array_delete(xq_out) };
        }
        if !sa_out.is_null() {
            unsafe { sys::mlx_array_delete(sa_out) };
        }
        return Ok(None);
    }
    let xq_res = MxArray::from_handle(xq_out, "qwen_image_21_bhsd_pair_to_i8:xq");
    let sa_res = MxArray::from_handle(sa_out, "qwen_image_21_bhsd_pair_to_i8:x_sa");
    Ok(Some((xq_res?, sa_res?)))
}

/// Dispatch a pre-quantized INT8 projection (`SplashQ8` or `CudaQ8`) and return
/// `[batch, seq_len, out_features]`. On `CudaQ8`, passes the exact 3D shape directly to the
/// signed IMMA GEMM (zero reshape even for `batch == 2`); on Metal `SplashQ8`, preserves exact
/// existing behavior.
fn prequant_3d(
    proj: &DiT21Proj,
    xq: &MxArray,
    x_sa: &MxArray,
    batch: i64,
    seq_len: i64,
    ctx: &str,
) -> Result<MxArray> {
    if proj.is_cuda_q8() {
        let b_i32 = i32::try_from(batch)
            .map_err(|_| Error::from_reason(format!("{ctx}: batch overflow ({batch})")))?;
        let s_i32 = i32::try_from(seq_len)
            .map_err(|_| Error::from_reason(format!("{ctx}: seq_len overflow ({seq_len})")))?;
        let n_i32 = i32::try_from(proj.out_features()?)
            .map_err(|_| Error::from_reason(format!("{ctx}: out_features overflow")))?;
        return proj
            .forward_prequantized_shape(xq, x_sa, &[b_i32, s_i32, n_i32])?
            .ok_or_else(|| {
                Error::from_reason(format!("{ctx}: CudaQ8 declined prequantized INT8"))
            });
    }
    let rows_i32 = (batch * seq_len) as i32;
    let out_ndim = if batch == 1 { 3 } else { 2 };
    let y = proj
        .forward_prequantized(xq, x_sa, rows_i32, out_ndim)?
        .ok_or_else(|| Error::from_reason(format!("{ctx}: SplashQ8 declined prequantized INT8")))?;
    if batch == 1 {
        Ok(y)
    } else {
        let out_features = proj.out_features()?;
        y.reshape(&[batch, seq_len, out_features])
    }
}

/// Dispatch a CUDA `CudaQ8` INT8 GEMM with fused tanh-gated residual add (`residual + tanh_gate * y`)
/// returning `[batch, seq_len, out_features]` directly (zero reshape, zero intermediate delta).
#[allow(clippy::too_many_arguments)]
fn prequant_3d_gated_add(
    proj: &DiT21Proj,
    xq: &MxArray,
    x_sa: &MxArray,
    residual: &MxArray,
    tanh_gate_t: &MxArray,
    tanh_gate_0: Option<&MxArray>,
    prefix_len: i64,
    batch: i64,
    seq_len: i64,
    ctx: &str,
) -> Result<MxArray> {
    let b_i32 = i32::try_from(batch)
        .map_err(|_| Error::from_reason(format!("{ctx}: batch overflow ({batch})")))?;
    let s_i32 = i32::try_from(seq_len)
        .map_err(|_| Error::from_reason(format!("{ctx}: seq_len overflow ({seq_len})")))?;
    let n_i32 = i32::try_from(proj.out_features()?)
        .map_err(|_| Error::from_reason(format!("{ctx}: out_features overflow")))?;
    proj.forward_prequantized_gated_add(
        xq,
        x_sa,
        residual,
        tanh_gate_t,
        tanh_gate_0,
        prefix_len,
        seq_len,
        &[b_i32, s_i32, n_i32],
    )?
    .ok_or_else(|| Error::from_reason(format!("{ctx}: CudaQ8 gated_add declined")))
}

/// Dispatch a Blackwell native MXFP8 pre-quantized GEMM returning `[batch, seq_len, out_features]`
/// directly (zero reshape).
fn mxfp8_prequant_3d(
    proj: &DiT21Proj,
    xq_u32: &MxArray,
    xs_swz_u8: &MxArray,
    batch: i64,
    seq_len: i64,
    ctx: &str,
) -> Result<MxArray> {
    let b_i32 = i32::try_from(batch)
        .map_err(|_| Error::from_reason(format!("{ctx}: batch overflow ({batch})")))?;
    let s_i32 = i32::try_from(seq_len)
        .map_err(|_| Error::from_reason(format!("{ctx}: seq_len overflow ({seq_len})")))?;
    let n_i32 = i32::try_from(proj.out_features()?)
        .map_err(|_| Error::from_reason(format!("{ctx}: out_features overflow")))?;
    proj.forward_mxfp8_prequantized(xq_u32, xs_swz_u8, &[b_i32, s_i32, n_i32])?
        .ok_or_else(|| Error::from_reason(format!("{ctx}: CudaMxfp8 prefill declined")))
}

// ── Blackwell MXFP8 & Split-KV FlashAttention / SageAttention2 Wrappers ─────

/// Try CUDA `C == 4096` BF16 affine-free LayerNorm + precomputed scale-only AdaLN modulation +
/// MXFP8 (`E4M3` packed `uint32` + `F8_128x4` swizzled `UE8M0` `uint8`) quantization.
fn try_ln_mod_4096_mxfp8(
    x: &MxArray,
    scale_t_p1: &MxArray,
    scale_0_p1: Option<&MxArray>,
    prefix_len: i64,
    eps: f32,
    emit_m: bool,
) -> Result<Option<(Option<MxArray>, MxArray, MxArray)>> {
    if !qwen_image_cuda_fast_enabled() {
        return Ok(None);
    }
    let mut m_out = std::ptr::null_mut();
    let mut xq_out = std::ptr::null_mut();
    let mut xs_out = std::ptr::null_mut();
    // SAFETY: live `MxArray` handles; `out_m_opt` is null when `emit_m == false`.
    let ok = unsafe {
        sys::mlx_qwen_image_21_ln_mod_4096_mxfp8_precomputed_cuda(
            x.as_raw_ptr().cast_const(),
            scale_t_p1.as_raw_ptr().cast_const(),
            opt_ptr(scale_0_p1),
            prefix_len,
            eps,
            if emit_m {
                &mut m_out
            } else {
                std::ptr::null_mut()
            },
            &mut xq_out,
            &mut xs_out,
        )
    };
    if !ok || (emit_m && m_out.is_null()) || xq_out.is_null() || xs_out.is_null() {
        if !m_out.is_null() {
            unsafe { sys::mlx_array_delete(m_out) };
        }
        if !xq_out.is_null() {
            unsafe { sys::mlx_array_delete(xq_out) };
        }
        if !xs_out.is_null() {
            unsafe { sys::mlx_array_delete(xs_out) };
        }
        return Ok(None);
    }
    if !emit_m && !m_out.is_null() {
        unsafe { sys::mlx_array_delete(m_out) };
    }
    let m_res = if emit_m {
        Some(MxArray::from_handle(
            m_out,
            "qwen_image_21_ln_mod_4096_mxfp8_precomputed_cuda:m",
        ))
    } else {
        None
    };
    let xq_res = MxArray::from_handle(
        xq_out,
        "qwen_image_21_ln_mod_4096_mxfp8_precomputed_cuda:xq",
    );
    let xs_res = MxArray::from_handle(
        xs_out,
        "qwen_image_21_ln_mod_4096_mxfp8_precomputed_cuda:xs",
    );
    let m = match m_res {
        Some(r) => Some(r?),
        None => None,
    };
    Ok(Some((m, xq_res?, xs_res?)))
}

/// Try CUDA `C == 4096` BF16 tanh-gated residual add + affine-free LayerNorm + precomputed
/// scale-only AdaLN modulation + MXFP8 quantization (`out_h` and `out_m` both optional).
#[allow(clippy::too_many_arguments)]
fn try_tanh_gated_add_ln_mod_4096_mxfp8(
    x: &MxArray,
    delta: &MxArray,
    tanh_gate_t: &MxArray,
    tanh_gate_0: Option<&MxArray>,
    scale_t_p1: &MxArray,
    scale_0_p1: Option<&MxArray>,
    prefix_len: i64,
    eps: f32,
    emit_h: bool,
    emit_m: bool,
) -> Result<Option<(Option<MxArray>, Option<MxArray>, MxArray, MxArray)>> {
    if !qwen_image_cuda_fast_enabled() {
        return Ok(None);
    }
    let mut h_out = std::ptr::null_mut();
    let mut m_out = std::ptr::null_mut();
    let mut xq_out = std::ptr::null_mut();
    let mut xs_out = std::ptr::null_mut();
    // SAFETY: live `MxArray` handles; optional slots are null when disabled.
    let ok = unsafe {
        sys::mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_mxfp8_precomputed_cuda(
            x.as_raw_ptr().cast_const(),
            delta.as_raw_ptr().cast_const(),
            tanh_gate_t.as_raw_ptr().cast_const(),
            opt_ptr(tanh_gate_0),
            scale_t_p1.as_raw_ptr().cast_const(),
            opt_ptr(scale_0_p1),
            prefix_len,
            eps,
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
            &mut xs_out,
        )
    };
    if !ok
        || (emit_h && h_out.is_null())
        || (emit_m && m_out.is_null())
        || xq_out.is_null()
        || xs_out.is_null()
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
        if !xs_out.is_null() {
            unsafe { sys::mlx_array_delete(xs_out) };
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
            "qwen_image_21_tanh_gated_add_ln_mod_4096_mxfp8_precomputed_cuda:h",
        ))
    } else {
        None
    };
    let m_res = if emit_m {
        Some(MxArray::from_handle(
            m_out,
            "qwen_image_21_tanh_gated_add_ln_mod_4096_mxfp8_precomputed_cuda:m",
        ))
    } else {
        None
    };
    let xq_res = MxArray::from_handle(
        xq_out,
        "qwen_image_21_tanh_gated_add_ln_mod_4096_mxfp8_precomputed_cuda:xq",
    );
    let xs_res = MxArray::from_handle(
        xs_out,
        "qwen_image_21_tanh_gated_add_ln_mod_4096_mxfp8_precomputed_cuda:xs",
    );
    let h = match h_res {
        Some(r) => Some(r?),
        None => None,
    };
    let m = match m_res {
        Some(r) => Some(r?),
        None => None,
    };
    Ok(Some((h, m, xq_res?, xs_res?)))
}

/// Try CUDA SDPA BHSD/BSHD `[B, H, S, 128]` BF16 -> MXFP8 `(xq_u32 [M, H*32], xs_swz_u8 [pad_128(M), H*4])`.
///
/// Gated only on `cuda_ops_available()` (not `MLX_QWEN_IMAGE_CUDA_FAST`) because loaded
/// `DiT21Proj::CudaMxfp8` projections depend on this helper for dense `forward()`.
fn try_bhsd_to_mxfp8(x: &MxArray) -> Result<Option<(MxArray, MxArray)>> {
    if !cuda_ops_available() {
        return Ok(None);
    }
    let mut xq_out = std::ptr::null_mut();
    let mut xs_out = std::ptr::null_mut();
    // SAFETY: live `MxArray` handle and writable output slots.
    let ok = unsafe {
        sys::mlx_qwen_image_21_bhsd_to_mxfp8_cuda(
            x.as_raw_ptr().cast_const(),
            &mut xq_out,
            &mut xs_out,
        )
    };
    if !ok || xq_out.is_null() || xs_out.is_null() {
        if !xq_out.is_null() {
            unsafe { sys::mlx_array_delete(xq_out) };
        }
        if !xs_out.is_null() {
            unsafe { sys::mlx_array_delete(xs_out) };
        }
        return Ok(None);
    }
    let xq_res = MxArray::from_handle(xq_out, "qwen_image_21_bhsd_to_mxfp8_cuda:xq");
    let xs_res = MxArray::from_handle(xs_out, "qwen_image_21_bhsd_to_mxfp8_cuda:xs");
    Ok(Some((xq_res?, xs_res?)))
}

/// Try CUDA paired `[1, H, S, 128]` BF16 -> MXFP8 `(xq_u32 [2*S, H*32], xs_swz_u8 [pad_128(2*S), H*4])`.
fn try_bhsd_pair_to_mxfp8(x0: &MxArray, x1: &MxArray) -> Result<Option<(MxArray, MxArray)>> {
    if !qwen_image_cuda_fast_enabled() {
        return Ok(None);
    }
    let mut xq_out = std::ptr::null_mut();
    let mut xs_out = std::ptr::null_mut();
    // SAFETY: live `MxArray` handles and writable output slots.
    let ok = unsafe {
        sys::mlx_qwen_image_21_bhsd_pair_to_mxfp8_cuda(
            x0.as_raw_ptr().cast_const(),
            x1.as_raw_ptr().cast_const(),
            &mut xq_out,
            &mut xs_out,
        )
    };
    if !ok || xq_out.is_null() || xs_out.is_null() {
        if !xq_out.is_null() {
            unsafe { sys::mlx_array_delete(xq_out) };
        }
        if !xs_out.is_null() {
            unsafe { sys::mlx_array_delete(xs_out) };
        }
        return Ok(None);
    }
    let xq_res = MxArray::from_handle(xq_out, "qwen_image_21_bhsd_pair_to_mxfp8_cuda:xq");
    let xs_res = MxArray::from_handle(xs_out, "qwen_image_21_bhsd_pair_to_mxfp8_cuda:xs");
    Ok(Some((xq_res?, xs_res?)))
}

/// Try CUDA fused SwiGLU (`[..., 2*N]` BF16, `N % 128 == 0`) -> MXFP8 `(xq_u32, xs_swz_u8)`.
///
/// Gated only on `cuda_ops_available()` (not `MLX_QWEN_IMAGE_CUDA_FAST`) so loaded
/// `DiT21MlpGateUp::FusedMxfp8` blocks remain functional even when fast chains are bypassed.
fn try_swiglu_to_mxfp8(gu_bf16: &MxArray) -> Result<Option<(MxArray, MxArray)>> {
    if !cuda_ops_available() {
        return Ok(None);
    }
    let mut xq_out = std::ptr::null_mut();
    let mut xs_out = std::ptr::null_mut();
    // SAFETY: live `MxArray` handle and writable output slots.
    let ok = unsafe {
        sys::mlx_qwen_image_21_swiglu_to_mxfp8_cuda(
            gu_bf16.as_raw_ptr().cast_const(),
            &mut xq_out,
            &mut xs_out,
        )
    };
    if !ok || xq_out.is_null() || xs_out.is_null() {
        if !xq_out.is_null() {
            unsafe { sys::mlx_array_delete(xq_out) };
        }
        if !xs_out.is_null() {
            unsafe { sys::mlx_array_delete(xs_out) };
        }
        return Ok(None);
    }
    let xq_res = MxArray::from_handle(xq_out, "qwen_image_21_swiglu_to_mxfp8_cuda:xq");
    let xs_res = MxArray::from_handle(xs_out, "qwen_image_21_swiglu_to_mxfp8_cuda:xs");
    Ok(Some((xq_res?, xs_res?)))
}

/// Pre-quantized prefix KV cache entry for one transformer block on CUDA SageAttention1/2.
#[derive(Clone)]
struct CudaSageKvLayer {
    /// Handle clones of the original BF16 `(K_prefix, V_prefix)` arrays this entry was quantized
    /// from (zero extra GPU memory; keeping the `Arc<MxHandle>` clones alive guarantees ABA-proof
    /// raw-pointer identity if a caller mutates `QwenImage21PrefixKvCache::layers[i]` in place).
    source_k: MxArray,
    source_v: MxArray,
    k_i8: MxArray,
    k_sc: MxArray,
    k_mean: MxArray,
    v: MxArray,
    v_sc: Option<MxArray>,
    s_pre: i64,
    sage_mode: i32,
}

impl CudaSageKvLayer {
    #[inline]
    fn matches_source(&self, layer_k: &MxArray, layer_v: &MxArray) -> bool {
        self.source_k.as_raw_ptr() == layer_k.as_raw_ptr()
            && self.source_v.as_raw_ptr() == layer_v.as_raw_ptr()
    }
}

/// Per-step quantized target `(Q, K, V)` tensors produced by `mlx_qwen_image_21_qkv_norm_rope_sage_cuda`.
struct CudaSageQkvOut {
    q_i8: MxArray,
    q_sc: MxArray,
    k_i8: MxArray,
    k_sc: MxArray,
    k_mean: MxArray,
    v: MxArray,
    v_sc: Option<MxArray>,
}

/// Try CUDA batched Split-KV QKV split + QK RMSNorm + 3D RoPE (`[B, S, 3*H*D]` -> `(Q, K, V)` `[B, H, S, D]`).
#[allow(clippy::too_many_arguments)]
fn try_qkv_norm_rope_split_cuda(
    qkv: &MxArray,
    norm_q_w: &MxArray,
    norm_k_w: &MxArray,
    cos: &MxArray,
    sin: &MxArray,
    num_heads: i64,
    eps: f32,
) -> Result<Option<(MxArray, MxArray, MxArray)>> {
    if !qwen_image_cuda_fast_enabled() {
        return Ok(None);
    }
    let Ok(h_i32) = i32::try_from(num_heads) else {
        return Ok(None);
    };
    let mut out_q = std::ptr::null_mut();
    let mut out_k = std::ptr::null_mut();
    let mut out_v = std::ptr::null_mut();
    // SAFETY: live `MxArray` handles and distinct writable output slots.
    let ok = unsafe {
        sys::mlx_qwen_image_21_qkv_norm_rope_split_cuda(
            qkv.as_raw_ptr().cast_const(),
            norm_q_w.as_raw_ptr().cast_const(),
            norm_k_w.as_raw_ptr().cast_const(),
            cos.as_raw_ptr().cast_const(),
            sin.as_raw_ptr().cast_const(),
            h_i32,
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
    let q_res = MxArray::from_handle(out_q, "qwen_image_21_qkv_norm_rope_split_cuda:q");
    let k_res = MxArray::from_handle(out_k, "qwen_image_21_qkv_norm_rope_split_cuda:k");
    let v_res = MxArray::from_handle(out_v, "qwen_image_21_qkv_norm_rope_split_cuda:v");
    Ok(Some((q_res?, k_res?, v_res?)))
}

/// Try CUDA fused Split-KV QKV split + QK RMSNorm + RoPE + Sage1/Sage2 quantization.
#[allow(clippy::too_many_arguments)]
fn try_qkv_norm_rope_sage_cuda(
    qkv: &MxArray,
    norm_q_w: &MxArray,
    norm_k_w: &MxArray,
    cos: &MxArray,
    sin: &MxArray,
    num_heads: i64,
    eps: f32,
    sage_mode: i32,
) -> Result<Option<CudaSageQkvOut>> {
    if !qwen_image_cuda_fast_enabled() || (sage_mode != 1 && sage_mode != 2) {
        return Ok(None);
    }
    let Ok(h_i32) = i32::try_from(num_heads) else {
        return Ok(None);
    };
    let mut out_q_i8 = std::ptr::null_mut();
    let mut out_q_sc = std::ptr::null_mut();
    let mut out_k_i8 = std::ptr::null_mut();
    let mut out_k_sc = std::ptr::null_mut();
    let mut out_k_mean = std::ptr::null_mut();
    let mut out_v = std::ptr::null_mut();
    let mut out_v_sc = std::ptr::null_mut();
    // SAFETY: live `MxArray` handles and distinct writable output slots.
    let ok = unsafe {
        sys::mlx_qwen_image_21_qkv_norm_rope_sage_cuda(
            qkv.as_raw_ptr().cast_const(),
            norm_q_w.as_raw_ptr().cast_const(),
            norm_k_w.as_raw_ptr().cast_const(),
            cos.as_raw_ptr().cast_const(),
            sin.as_raw_ptr().cast_const(),
            h_i32,
            eps,
            sage_mode,
            &mut out_q_i8,
            &mut out_q_sc,
            &mut out_k_i8,
            &mut out_k_sc,
            &mut out_k_mean,
            &mut out_v,
            if sage_mode == 2 {
                &mut out_v_sc
            } else {
                std::ptr::null_mut()
            },
        )
    };
    if !ok
        || out_q_i8.is_null()
        || out_q_sc.is_null()
        || out_k_i8.is_null()
        || out_k_sc.is_null()
        || out_k_mean.is_null()
        || out_v.is_null()
        || (sage_mode == 2 && out_v_sc.is_null())
    {
        for ptr in [
            out_q_i8, out_q_sc, out_k_i8, out_k_sc, out_k_mean, out_v, out_v_sc,
        ] {
            if !ptr.is_null() {
                unsafe { sys::mlx_array_delete(ptr) };
            }
        }
        return Ok(None);
    }
    let q_i8 = MxArray::from_handle(out_q_i8, "qkv_norm_rope_sage_cuda:q_i8");
    let q_sc = MxArray::from_handle(out_q_sc, "qkv_norm_rope_sage_cuda:q_sc");
    let k_i8 = MxArray::from_handle(out_k_i8, "qkv_norm_rope_sage_cuda:k_i8");
    let k_sc = MxArray::from_handle(out_k_sc, "qkv_norm_rope_sage_cuda:k_sc");
    let k_mean = MxArray::from_handle(out_k_mean, "qkv_norm_rope_sage_cuda:k_mean");
    let v = MxArray::from_handle(out_v, "qkv_norm_rope_sage_cuda:v");
    let v_sc = if sage_mode == 2 {
        Some(MxArray::from_handle(
            out_v_sc,
            "qkv_norm_rope_sage_cuda:v_sc",
        ))
    } else {
        None
    };
    Ok(Some(CudaSageQkvOut {
        q_i8: q_i8?,
        q_sc: q_sc?,
        k_i8: k_i8?,
        k_sc: k_sc?,
        k_mean: k_mean?,
        v: v?,
        v_sc: match v_sc {
            Some(r) => Some(r?),
            None => None,
        },
    }))
}

/// Try one-shot CUDA conversion of cached prefix KV `[1, H, S_pre, 128]` BF16 -> Sage1/Sage2 buffers.
fn try_kv_prefix_to_sage_cuda(
    prefix_k: &MxArray,
    prefix_v: &MxArray,
    sage_mode: i32,
    s_pre: i64,
) -> Result<Option<CudaSageKvLayer>> {
    if !qwen_image_cuda_fast_enabled() || s_pre <= 0 || (sage_mode != 1 && sage_mode != 2) {
        return Ok(None);
    }
    let mut out_k_i8 = std::ptr::null_mut();
    let mut out_k_sc = std::ptr::null_mut();
    let mut out_k_mean = std::ptr::null_mut();
    let mut out_v = std::ptr::null_mut();
    let mut out_v_sc = std::ptr::null_mut();
    // SAFETY: live `MxArray` handles and distinct writable output slots.
    let ok = unsafe {
        sys::mlx_qwen_image_21_kv_prefix_to_sage_cuda(
            prefix_k.as_raw_ptr().cast_const(),
            prefix_v.as_raw_ptr().cast_const(),
            sage_mode,
            &mut out_k_i8,
            &mut out_k_sc,
            &mut out_k_mean,
            &mut out_v,
            if sage_mode == 2 {
                &mut out_v_sc
            } else {
                std::ptr::null_mut()
            },
        )
    };
    if !ok
        || out_k_i8.is_null()
        || out_k_sc.is_null()
        || out_k_mean.is_null()
        || out_v.is_null()
        || (sage_mode == 2 && out_v_sc.is_null())
    {
        for ptr in [out_k_i8, out_k_sc, out_k_mean, out_v, out_v_sc] {
            if !ptr.is_null() {
                unsafe { sys::mlx_array_delete(ptr) };
            }
        }
        return Ok(None);
    }
    let k_i8 = MxArray::from_handle(out_k_i8, "kv_prefix_to_sage_cuda:k_i8");
    let k_sc = MxArray::from_handle(out_k_sc, "kv_prefix_to_sage_cuda:k_sc");
    let k_mean = MxArray::from_handle(out_k_mean, "kv_prefix_to_sage_cuda:k_mean");
    let v = MxArray::from_handle(out_v, "kv_prefix_to_sage_cuda:v");
    let v_sc = if sage_mode == 2 {
        Some(MxArray::from_handle(
            out_v_sc,
            "kv_prefix_to_sage_cuda:v_sc",
        ))
    } else {
        None
    };
    Ok(Some(CudaSageKvLayer {
        source_k: prefix_k.clone(),
        source_v: prefix_v.clone(),
        k_i8: k_i8?,
        k_sc: k_sc?,
        k_mean: k_mean?,
        v: v?,
        v_sc: match v_sc {
            Some(r) => Some(r?),
            None => None,
        },
        s_pre,
        sage_mode,
    }))
}

/// Try CUDA SM80+ Split-KV BF16 FlashAttention-2 (`out_mode`: `0=BF16`, `1=INT8`, `2=MXFP8`).
#[allow(clippy::too_many_arguments)]
fn try_dit_sdpa_bf16_cuda(
    q: &MxArray,
    cur_k: &MxArray,
    cur_v: &MxArray,
    pre0: Option<(&MxArray, &MxArray)>,
    pre1: Option<(&MxArray, &MxArray)>,
    scale: f32,
    out_mode: i32,
) -> Result<Option<(MxArray, Option<MxArray>)>> {
    if !qwen_image_cuda_fast_enabled() || !(0..=2).contains(&out_mode) {
        return Ok(None);
    }
    let (pk0, pv0) = match pre0 {
        Some((k, v)) if k.shape_at(2)? > 0 => {
            (k.as_raw_ptr().cast_const(), v.as_raw_ptr().cast_const())
        }
        _ => (std::ptr::null(), std::ptr::null()),
    };
    let (pk1, pv1) = match pre1 {
        Some((k, v)) if k.shape_at(2)? > 0 => {
            (k.as_raw_ptr().cast_const(), v.as_raw_ptr().cast_const())
        }
        _ => (std::ptr::null(), std::ptr::null()),
    };
    let mut out_a = std::ptr::null_mut();
    let mut out_b = std::ptr::null_mut();
    // SAFETY: live `MxArray` handles; optional prefix KV pointers are paired non-null or both null.
    let ok = unsafe {
        sys::mlx_qwen_image_21_dit_sdpa_bf16_cuda(
            q.as_raw_ptr().cast_const(),
            cur_k.as_raw_ptr().cast_const(),
            cur_v.as_raw_ptr().cast_const(),
            pk0,
            pv0,
            pk1,
            pv1,
            scale,
            out_mode,
            &mut out_a,
            if out_mode == 0 {
                std::ptr::null_mut()
            } else {
                &mut out_b
            },
        )
    };
    if !ok || out_a.is_null() || (out_mode != 0 && out_b.is_null()) {
        if !out_a.is_null() {
            unsafe { sys::mlx_array_delete(out_a) };
        }
        if !out_b.is_null() {
            unsafe { sys::mlx_array_delete(out_b) };
        }
        return Ok(None);
    }
    let a_res = MxArray::from_handle(out_a, "dit_sdpa_bf16_cuda:out_a");
    let b_res = if out_mode != 0 {
        Some(MxArray::from_handle(out_b, "dit_sdpa_bf16_cuda:out_b"))
    } else {
        None
    };
    Ok(Some((
        a_res?,
        match b_res {
            Some(r) => Some(r?),
            None => None,
        },
    )))
}

/// Try CUDA DiT21 Split-KV SageAttention1 (`sage_mode=1`) / SageAttention2 (`sage_mode=2`)
/// (`out_mode`: `0=BF16`, `1=INT8`, `2=MXFP8`).
fn try_dit_sdpa_sage_cuda(
    sage_mode: i32,
    cur: &CudaSageQkvOut,
    pre0: Option<&CudaSageKvLayer>,
    pre1: Option<&CudaSageKvLayer>,
    scale: f32,
    out_mode: i32,
) -> Result<Option<(MxArray, Option<MxArray>)>> {
    if !qwen_image_cuda_fast_enabled()
        || (sage_mode != 1 && sage_mode != 2)
        || !(0..=2).contains(&out_mode)
    {
        return Ok(None);
    }
    let (p0_k, p0_sc, p0_mean, p0_v, p0_vsc, s_pre0) = match pre0 {
        Some(p) if p.s_pre > 0 => (
            p.k_i8.as_raw_ptr().cast_const(),
            p.k_sc.as_raw_ptr().cast_const(),
            p.k_mean.as_raw_ptr().cast_const(),
            p.v.as_raw_ptr().cast_const(),
            opt_ptr(p.v_sc.as_ref()),
            p.s_pre,
        ),
        _ => (
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            0i64,
        ),
    };
    let (p1_k, p1_sc, p1_mean, p1_v, p1_vsc, s_pre1) = match pre1 {
        Some(p) if p.s_pre > 0 => (
            p.k_i8.as_raw_ptr().cast_const(),
            p.k_sc.as_raw_ptr().cast_const(),
            p.k_mean.as_raw_ptr().cast_const(),
            p.v.as_raw_ptr().cast_const(),
            opt_ptr(p.v_sc.as_ref()),
            p.s_pre,
        ),
        _ => (
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            0i64,
        ),
    };
    let mut out_a = std::ptr::null_mut();
    let mut out_b = std::ptr::null_mut();
    // SAFETY: live `MxArray` handles; prefix slots are populated iff `s_pre > 0`.
    let ok = unsafe {
        sys::mlx_qwen_image_21_dit_sdpa_sage_cuda(
            sage_mode,
            cur.q_i8.as_raw_ptr().cast_const(),
            cur.q_sc.as_raw_ptr().cast_const(),
            cur.k_i8.as_raw_ptr().cast_const(),
            cur.k_sc.as_raw_ptr().cast_const(),
            cur.k_mean.as_raw_ptr().cast_const(),
            cur.v.as_raw_ptr().cast_const(),
            opt_ptr(cur.v_sc.as_ref()),
            p0_k,
            p0_sc,
            p0_mean,
            p0_v,
            p0_vsc,
            s_pre0,
            p1_k,
            p1_sc,
            p1_mean,
            p1_v,
            p1_vsc,
            s_pre1,
            scale,
            out_mode,
            &mut out_a,
            if out_mode == 0 {
                std::ptr::null_mut()
            } else {
                &mut out_b
            },
        )
    };
    if !ok || out_a.is_null() || (out_mode != 0 && out_b.is_null()) {
        if !out_a.is_null() {
            unsafe { sys::mlx_array_delete(out_a) };
        }
        if !out_b.is_null() {
            unsafe { sys::mlx_array_delete(out_b) };
        }
        return Ok(None);
    }
    let a_res = MxArray::from_handle(out_a, "dit_sdpa_sage_cuda:out_a");
    let b_res = if out_mode != 0 {
        Some(MxArray::from_handle(out_b, "dit_sdpa_sage_cuda:out_b"))
    } else {
        None
    };
    Ok(Some((
        a_res?,
        match b_res {
            Some(r) => Some(r?),
            None => None,
        },
    )))
}

/// Shared CUDA Split-KV attention dispatch (`B = 1` or ragged `B = 2` CFG) with fused quantized
/// epilogue (`out_mode = 1` INT8 `(xq, x_sc)` or `out_mode = 2` MXFP8 `(xq_u32, xs_swz)`).
///
/// Dispatches SageAttention2 -> SageAttention1 -> Split-KV BF16 FlashAttention-2 according to
/// `sdpa_mode`, returning `Ok(None)` if `sdpa_mode == Cudnn` or if the CUDA kernels decline.
#[allow(clippy::too_many_arguments)]
fn run_cuda_split_kv_attn_quantized(
    block: &QwenImage21TransformerBlock,
    qkv: &MxArray,
    cos: &MxArray,
    sin: &MxArray,
    pre0_bf16: Option<(&MxArray, &MxArray)>,
    pre1_bf16: Option<(&MxArray, &MxArray)>,
    pre0_sage: Option<&CudaSageKvLayer>,
    pre1_sage: Option<&CudaSageKvLayer>,
    attn_scale: f32,
    sdpa_mode: CudaDitSdpaMode,
    out_mode: i32,
) -> Result<Option<(MxArray, MxArray)>> {
    if sdpa_mode == CudaDitSdpaMode::Cudnn || !qwen_image_cuda_fast_enabled() {
        return Ok(None);
    }
    let batch = qkv.shape_at(0)?;
    if batch < 1 || ((pre0_bf16.is_some() || pre1_bf16.is_some()) && batch > 2) {
        return Ok(None);
    }

    if matches!(sdpa_mode, CudaDitSdpaMode::Sage2 | CudaDitSdpaMode::Sage1) {
        let sage_mode = if sdpa_mode == CudaDitSdpaMode::Sage2 {
            2
        } else {
            1
        };
        // Never quantize prefixes on the fly inside the denoising step: if prefill declined Sage
        // buffers (budget / ineligible) or a caller mutated `cache.layers[i]`, fall back cleanly
        // to BF16 Split-KV SDPA without per-step prefix quantization overhead.
        let p0_ready = match pre0_bf16 {
            Some((pk, pv)) => {
                pre0_sage.is_some_and(|p| p.sage_mode == sage_mode && p.matches_source(pk, pv))
            }
            None => true,
        };
        let p1_ready = match pre1_bf16 {
            Some((pk, pv)) => {
                pre1_sage.is_some_and(|p| p.sage_mode == sage_mode && p.matches_source(pk, pv))
            }
            None => true,
        };
        if p0_ready && p1_ready {
            let p0_ref = if pre0_bf16.is_some() { pre0_sage } else { None };
            let p1_ref = if pre1_bf16.is_some() { pre1_sage } else { None };
            if let Some(cur_sage) = try_qkv_norm_rope_sage_cuda(
                qkv,
                block.norm_q.weight(),
                block.norm_k.weight(),
                cos,
                sin,
                block.num_heads,
                block.eps,
                sage_mode,
            )? && let Some((out_a, Some(out_b))) =
                try_dit_sdpa_sage_cuda(sage_mode, &cur_sage, p0_ref, p1_ref, attn_scale, out_mode)?
            {
                return Ok(Some((out_a, out_b)));
            }
        }
    }

    // Split-KV BF16 FlashAttention-2 with fused INT8/MXFP8 epilogue (zero prefix copy).
    if let Some((q, cur_k, cur_v)) = try_qkv_norm_rope_split_cuda(
        qkv,
        block.norm_q.weight(),
        block.norm_k.weight(),
        cos,
        sin,
        block.num_heads,
        block.eps,
    )? && let Some((out_a, Some(out_b))) = try_dit_sdpa_bf16_cuda(
        &q, &cur_k, &cur_v, pre0_bf16, pre1_bf16, attn_scale, out_mode,
    )? {
        return Ok(Some((out_a, out_b)));
    }

    Ok(None)
}

/// Shared CUDA Split-KV BF16 FlashAttention-2 (`out_mode = 0`, returning BHSD `[B, H, S, 128]`
/// BF16 with zero prefix KV copy and zero cuDNN graph instantiation) for exact BF16 / `force_non_nax` paths.
#[allow(clippy::too_many_arguments)]
fn try_cuda_split_kv_attn_bf16(
    block: &QwenImage21TransformerBlock,
    qkv: &MxArray,
    cos: &MxArray,
    sin: &MxArray,
    pre0_bf16: Option<(&MxArray, &MxArray)>,
    pre1_bf16: Option<(&MxArray, &MxArray)>,
    attn_scale: f32,
    sdpa_mode: CudaDitSdpaMode,
) -> Result<Option<MxArray>> {
    if sdpa_mode == CudaDitSdpaMode::Cudnn || !qwen_image_cuda_fast_enabled() {
        return Ok(None);
    }
    let batch = qkv.shape_at(0)?;
    if batch < 1 || ((pre0_bf16.is_some() || pre1_bf16.is_some()) && batch > 2) {
        return Ok(None);
    }
    if let Some((q, cur_k, cur_v)) = try_qkv_norm_rope_split_cuda(
        qkv,
        block.norm_q.weight(),
        block.norm_k.weight(),
        cos,
        sin,
        block.num_heads,
        block.eps,
    )? && let Some((attn_bhsd, _)) =
        try_dit_sdpa_bf16_cuda(&q, &cur_k, &cur_v, pre0_bf16, pre1_bf16, attn_scale, 0)?
    {
        return Ok(Some(attn_bhsd));
    }
    Ok(None)
}

// ── Timestep & Text Projection Submodules ───────────────────────────────────

/// Compute raw 256-dim sinusoidal timestep embedding in FP32 matching `diffusers`
/// `QwenImage21TemporalTimesteps(timestep_dim=256, max_period=10000, time_factor=1000.0)`.
///
/// `t_scalar` is `sigma` in `[0.0, 1.0]`: first 128 channels are `cos(args)`, last 128 `sin(args)`.
pub fn sinusoidal_timestep_embedding_21_f32(t_scalar: f32) -> [f32; TIMESTEP_EMBED_DIM] {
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

/// Text conditioning projection (`txt_in`):
/// `ZeroCenterRMSNorm(context_in_dim, eps) -> in_layer -> gelu_approx -> out_layer`.
///
/// Precomputes `w_plus_one_f32 = weight.astype(Float32) + 1.0` at load time so the forward
/// pass executes zero-centered FP32 RMSNorm in a single fused `mlx_fast_rms_norm` dispatch.
pub struct QwenImage21TextProjection {
    text_norm_w_plus_one_f32: MxArray,
    eps: f32,
    in_layer: DiT21Proj,
    out_layer: DiT21Proj,
}

impl QwenImage21TextProjection {
    /// Construct from raw zero-centered checkpoint `text_norm.weight` (stores `scale - 1`)
    /// and bias-free `in_layer` / `out_layer` projections.
    pub fn new(
        text_norm_weight: &MxArray,
        in_layer: DiT21Proj,
        out_layer: DiT21Proj,
        eps: f64,
    ) -> Result<Self> {
        let w_plus_one_f32 = text_norm_weight.astype(DType::Float32)?.add_scalar(1.0)?;
        Ok(Self {
            text_norm_w_plus_one_f32: w_plus_one_f32,
            eps: eps as f32,
            in_layer,
            out_layer,
        })
    }

    /// Construct directly from a pre-evaluated FP32 `weight + 1.0` scale vector.
    fn from_precomputed_norm(
        text_norm_w_plus_one_f32: MxArray,
        in_layer: DiT21Proj,
        out_layer: DiT21Proj,
        eps: f64,
    ) -> Self {
        Self {
            text_norm_w_plus_one_f32,
            eps: eps as f32,
            in_layer,
            out_layer,
        }
    }

    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let orig_dtype = x.dtype()?;
        let x_f32 = if orig_dtype == DType::Float32 {
            x.clone()
        } else {
            x.astype(DType::Float32)?
        };
        let normed_f32 = rms_norm_scaled(&x_f32, &self.text_norm_w_plus_one_f32, self.eps)?;
        let normed = if orig_dtype == DType::Float32 {
            normed_f32
        } else {
            normed_f32.astype(orig_dtype)?
        };
        let h = self.in_layer.forward(&normed)?;
        let act = Activations::gelu(&h)?;
        self.out_layer.forward(&act)
    }
}

/// Shared per-step timestep modulation parameters computed ONCE per denoising step and
/// shareable across conditional and unconditional CFG passes.
///
/// Every tensor has shape `[1, 1, inner_dim]` in `Float32` and stores precomputed
/// `(scale + 1.0)` and `tanh(gate)`, eliminating redundant per-token `tanh` and `+ 1.0` work
/// across all 32 transformer blocks while remaining 0-ULP bit-exact.
#[derive(Clone)]
pub struct StepMod21 {
    pub scale1: MxArray,
    pub gate1: MxArray,
    pub scale2: MxArray,
    pub gate2: MxArray,
    pub norm_out_scale: MxArray,
}

impl StepMod21 {
    /// Borrow all 5 precomputed modulation tensors for eager evaluation before a step.
    pub fn eval_arrays(&self) -> [&MxArray; 5] {
        [
            &self.scale1,
            &self.gate1,
            &self.scale2,
            &self.gate2,
            &self.norm_out_scale,
        ]
    }
}

/// Step-invariant context prepared ONCE per image for uncached joint denoising
/// (`causal_condition == false`), hoisting RoPE tables, projected prefix hidden states,
/// `t = 0.0` modulation, and block-causal segment masks out of the denoising loop.
#[derive(Clone)]
pub struct PreparedUncachedContext21 {
    rope_joint_cos: MxArray,
    rope_joint_sin: MxArray,
    prefix_hidden: Option<MxArray>,
    segments: Vec<PrefixSegment>,
    seg_masks: Vec<Option<MxArray>>,
    mod_0: Option<StepMod21>,
    prefix_len: usize,
    target_tokens: usize,
}

impl PreparedUncachedContext21 {
    /// Number of prefix tokens (`text_tokens + sum(ref_image_tokens)`).
    pub fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    /// Number of target image latent tokens.
    pub fn target_tokens(&self) -> usize {
        self.target_tokens
    }

    /// Borrow all lazily built arrays inside this context for eager evaluation once before the
    /// denoising loop starts.
    pub fn eval_arrays(&self) -> Vec<&MxArray> {
        let mut refs = Vec::with_capacity(8 + self.seg_masks.len());
        refs.push(&self.rope_joint_cos);
        refs.push(&self.rope_joint_sin);
        if let Some(p) = &self.prefix_hidden {
            refs.push(p);
        }
        for mask in self.seg_masks.iter().flatten() {
            refs.push(mask);
        }
        if let Some(m0) = &self.mod_0 {
            refs.extend(m0.eval_arrays());
        }
        refs
    }
}

/// Precomputed per-layer `(K_prefix, V_prefix)` cache (post-QK-norm, post-RoPE, `[1, H, S_prefix, D]`)
/// plus target-image RoPE tables `[S_target, 64]` (`Float32`) produced by [`QwenImage21Transformer::prefill_prefix`].
#[derive(Clone)]
pub struct QwenImage21PrefixKvCache {
    /// One `(K_prefix, V_prefix)` pair per transformer block (`[1, num_heads, prefix_len, head_dim]`).
    pub layers: Vec<(MxArray, MxArray)>,
    /// Number of cached prefix tokens (`text_tokens + sum(ref_image_tokens)`).
    pub prefix_len: usize,
    /// Target image RoPE cosines (`[target_len, head_dim / 2]`, `Float32`).
    pub target_cos: MxArray,
    /// Target image RoPE sines (`[target_len, head_dim / 2]`, `Float32`).
    pub target_sin: MxArray,
    /// Optional one-shot CUDA SageAttention1/2 quantized prefix KV buffers (`[num_layers]`).
    cuda_sage_layers: Option<Vec<CudaSageKvLayer>>,
}

impl QwenImage21PrefixKvCache {
    /// Look up the pre-quantized CUDA SageAttention entry for `layer_idx` and verify its
    /// retained `source_k` / `source_v` handle pointers still match `self.layers[layer_idx]`.
    ///
    /// Returns `(Some(entry), false)` on a valid hit, `(None, true)` if `self.layers[layer_idx]`
    /// was mutated after `prefill_prefix` (signaling callers to fall back to BF16 Split-KV SDPA),
    /// or `(None, false)` when no pre-quantized Sage cache was allocated.
    #[inline]
    fn lookup_cuda_sage_layer(&self, layer_idx: usize) -> (Option<&CudaSageKvLayer>, bool) {
        let Some(sage_layers) = &self.cuda_sage_layers else {
            return (None, false);
        };
        let Some(sage) = sage_layers.get(layer_idx) else {
            return (None, true);
        };
        let Some((layer_k, layer_v)) = self.layers.get(layer_idx) else {
            return (None, true);
        };
        if sage.matches_source(layer_k, layer_v) {
            (Some(sage), false)
        } else {
            (None, true)
        }
    }
}

// ── Single-Stream Transformer Block ─────────────────────────────────────────

/// MLP Gate + Up projection storage: separate `gate` and `up` projections by default, or a
/// single concatenated `[2 * mlp_hidden, inner_dim]` Blackwell `CudaMxfp8` weight built directly
/// from Q8_0 at load time (discarding the source Q8_0 tensors immediately).
#[allow(clippy::large_enum_variant)]
enum DiT21MlpGateUp {
    Split { gate: DiT21Proj, up: DiT21Proj },
    FusedMxfp8 { proj: DiT21Proj, mlp_hidden: i64 },
}

/// Single-stream Qwen-Image 2.1 DiT block (`QwenImage21TransformerBlock`).
///
/// Holds no modulation weights of its own: all 32 blocks share [`StepMod21`] produced by
/// the parent model's `modulation.1` projection.
pub struct QwenImage21TransformerBlock {
    num_heads: i64,
    head_dim: i64,
    eps: f32,
    qkv: DiT21QkvProj,
    norm_q: RMSNorm,
    norm_k: RMSNorm,
    to_out: DiT21Proj,
    mlp_gate_up: DiT21MlpGateUp,
    mlp_out: DiT21Proj,
}

impl QwenImage21TransformerBlock {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_heads: i64,
        head_dim: i64,
        eps: f32,
        qkv: DiT21QkvProj,
        norm_q: RMSNorm,
        norm_k: RMSNorm,
        to_out: DiT21Proj,
        mlp_gate: DiT21Proj,
        mlp_up: DiT21Proj,
        mlp_out: DiT21Proj,
    ) -> Self {
        Self {
            num_heads,
            head_dim,
            eps,
            qkv,
            norm_q,
            norm_k,
            to_out,
            mlp_gate_up: DiT21MlpGateUp::Split {
                gate: mlp_gate,
                up: mlp_up,
            },
            mlp_out,
        }
    }

    /// Construct a transformer block with a concatenated `[2 * mlp_hidden, inner_dim]` Blackwell
    /// `CudaMxfp8` MLP gate+up projection.
    #[allow(clippy::too_many_arguments)]
    pub fn new_fused_mxfp8(
        num_heads: i64,
        head_dim: i64,
        eps: f32,
        qkv: DiT21QkvProj,
        norm_q: RMSNorm,
        norm_k: RMSNorm,
        to_out: DiT21Proj,
        mlp_gate_up: DiT21Proj,
        mlp_hidden: i64,
        mlp_out: DiT21Proj,
    ) -> Self {
        Self {
            num_heads,
            head_dim,
            eps,
            qkv,
            norm_q,
            norm_k,
            to_out,
            mlp_gate_up: DiT21MlpGateUp::FusedMxfp8 {
                proj: mlp_gate_up,
                mlp_hidden,
            },
            mlp_out,
        }
    }

    /// Whether every linear projection in this block is a `SplashQ8` projection with `head_dim == 128`.
    #[inline]
    fn is_all_splash_q8(&self) -> bool {
        self.head_dim == 128
            && matches!(&self.qkv, DiT21QkvProj::Fused(DiT21Proj::SplashQ8(_)))
            && self.to_out.is_splash_q8()
            && matches!(
                &self.mlp_gate_up,
                DiT21MlpGateUp::Split { gate, up } if gate.is_splash_q8() && up.is_splash_q8()
            )
            && self.mlp_out.is_splash_q8()
    }

    /// Whether every linear projection in this block is a `CudaQ8` projection with `head_dim == 128`.
    #[inline]
    fn is_all_cuda_q8(&self) -> bool {
        self.head_dim == 128
            && matches!(&self.qkv, DiT21QkvProj::Fused(DiT21Proj::CudaQ8 { .. }))
            && self.to_out.is_cuda_q8()
            && matches!(
                &self.mlp_gate_up,
                DiT21MlpGateUp::Split { gate, up } if gate.is_cuda_q8() && up.is_cuda_q8()
            )
            && self.mlp_out.is_cuda_q8()
    }

    /// Whether every linear projection in this block is a Blackwell `CudaMxfp8` projection with
    /// `head_dim == 128`.
    #[inline]
    fn is_all_cuda_mxfp8(&self) -> bool {
        self.head_dim == 128
            && matches!(&self.qkv, DiT21QkvProj::Fused(DiT21Proj::CudaMxfp8 { .. }))
            && self.to_out.is_cuda_mxfp8()
            && matches!(
                &self.mlp_gate_up,
                DiT21MlpGateUp::FusedMxfp8 {
                    proj: DiT21Proj::CudaMxfp8 { .. },
                    ..
                }
            )
            && self.mlp_out.is_cuda_mxfp8()
    }

    /// Whether every `CudaMxfp8` projection in this block satisfies the exact dimension alignment
    /// required by the Blackwell MXFP8 chain (`head_dim == 128`, `inner_dim == 4096`, and
    /// `mlp_hidden >= 128 && mlp_hidden % 128 == 0` for `swiglu_to_mxfp8_cuda`).
    #[inline]
    fn supports_cuda_mxfp8_chain(&self) -> bool {
        if self.head_dim != 128 || self.num_heads * self.head_dim != 4096 {
            return false;
        }
        let DiT21QkvProj::Fused(DiT21Proj::CudaMxfp8 {
            out_features: qkv_n,
            in_features: qkv_k,
            ..
        }) = &self.qkv
        else {
            return false;
        };
        let (
            DiT21Proj::CudaMxfp8 {
                out_features: to_out_n,
                in_features: to_out_k,
                ..
            },
            DiT21MlpGateUp::FusedMxfp8 {
                proj:
                    DiT21Proj::CudaMxfp8 {
                        out_features: gu_n,
                        in_features: gu_k,
                        ..
                    },
                mlp_hidden,
            },
            DiT21Proj::CudaMxfp8 {
                out_features: down_n,
                in_features: down_k,
                ..
            },
        ) = (&self.to_out, &self.mlp_gate_up, &self.mlp_out)
        else {
            return false;
        };
        *qkv_n == 3 * 4096
            && *qkv_k == 4096
            && *to_out_n == 4096
            && *to_out_k == 4096
            && *gu_k == 4096
            && *gu_n == 2 * *mlp_hidden
            && *down_n == 4096
            && *down_k == *mlp_hidden
            && *mlp_hidden >= 128
            && *mlp_hidden % 128 == 0
    }

    /// Whether every `CudaQ8` projection in this block satisfies the exact dimension alignment
    /// required by the fused CUDA INT8 TC chain (`head_dim == 128`, `inner_dim == 4096`, and
    /// `mlp_hidden >= 64 && mlp_hidden % 64 == 0` for `q8_prefill_int8_gate_up_swiglu_signed_cuda`).
    #[inline]
    fn supports_cuda_i8_chain(&self) -> bool {
        if self.head_dim != 128 || self.num_heads * self.head_dim != 4096 {
            return false;
        }
        let DiT21QkvProj::Fused(DiT21Proj::CudaQ8 {
            out_features: qkv_n,
            in_features: qkv_k,
            ..
        }) = &self.qkv
        else {
            return false;
        };
        let (
            DiT21Proj::CudaQ8 {
                out_features: to_out_n,
                in_features: to_out_k,
                ..
            },
            DiT21MlpGateUp::Split {
                gate:
                    DiT21Proj::CudaQ8 {
                        out_features: gate_n,
                        in_features: gate_k,
                        w_is_signed: gate_signed,
                        ..
                    },
                up:
                    DiT21Proj::CudaQ8 {
                        out_features: up_n,
                        in_features: up_k,
                        w_is_signed: up_signed,
                        ..
                    },
            },
            DiT21Proj::CudaQ8 {
                out_features: down_n,
                in_features: down_k,
                ..
            },
        ) = (&self.to_out, &self.mlp_gate_up, &self.mlp_out)
        else {
            return false;
        };
        *qkv_n == 3 * 4096
            && *qkv_k == 4096
            && *to_out_n == 4096
            && *to_out_k == 4096
            && *gate_k == 4096
            && *up_k == 4096
            && *down_n == 4096
            && *gate_n == *up_n
            && *gate_n == *down_k
            && *gate_signed == *up_signed
            && *gate_n >= 64
            && *gate_n % 64 == 0
    }

    /// Whether every linear projection in this block is a `SplashQ8` (Metal 4 NAX) or `CudaQ8`
    /// (CUDA SM >= 8.0) projection with `head_dim == 128`, enabling the full INT8-only activation
    /// flow without intermediate BF16 buffers.
    #[inline]
    #[allow(dead_code)]
    fn supports_i8_only(&self) -> bool {
        self.is_all_splash_q8() || self.is_all_cuda_q8()
    }

    /// Fused Blackwell MXFP8 Gate+Up GEMM (`[B, S, 2*mlp_hidden]`) + fused `swiglu_to_mxfp8`
    /// returning `(xq_sw, xs_sw)` ready for `self.mlp_out.forward_mxfp8_prequantized`.
    fn forward_mxfp8_gate_up_swiglu(
        &self,
        xq: &MxArray,
        xs: &MxArray,
        batch: i64,
        seq_len: i64,
        ctx: &str,
    ) -> Result<(MxArray, MxArray)> {
        let DiT21MlpGateUp::FusedMxfp8 { proj, .. } = &self.mlp_gate_up else {
            return Err(Error::from_reason(format!(
                "{ctx}: expected FusedMxfp8 gate_up projection"
            )));
        };
        let gu_bf16 = mxfp8_prequant_3d(proj, xq, xs, batch, seq_len, ctx)?;
        try_swiglu_to_mxfp8(&gu_bf16)?
            .ok_or_else(|| Error::from_reason(format!("{ctx}: swiglu_to_mxfp8_cuda declined")))
    }

    /// Fused pre-quantized INT8 SwiGLU MLP gate+up -> direct INT8 `(xq_sw, x_sa_sw)`:
    /// - On CUDA (`CudaQ8`): ONE single kernel `mlx_qwen_image_21_q8_prefill_int8_gate_up_swiglu_signed_cuda`
    ///   with `emit_i8 = true` (zero `[M, mlp_hidden]` BF16 intermediate).
    /// - On Metal 4 NAX (`SplashQ8`): exact 2-step `mlp_gate` + `mlp_up.forward_prequantized_swiglu_i8out`.
    ///
    /// Builds the SwiGLU output shape from this block's actual `mlp_gate` output width rather than
    /// `config.mlp_hidden_dim()` so blocks with custom 64-aligned MLP widths never pass a
    /// conflicting width to the SwiGLU kernel.
    fn forward_prequantized_gate_up_swiglu_i8out(
        &self,
        xq: &MxArray,
        x_sa: &MxArray,
        batch: i64,
        seq_len: i64,
        ctx: &str,
    ) -> Result<(MxArray, MxArray)> {
        let batch_i32 = i32::try_from(batch)
            .map_err(|_| Error::from_reason(format!("{ctx}: batch overflow ({batch})")))?;
        let seq_i32 = i32::try_from(seq_len)
            .map_err(|_| Error::from_reason(format!("{ctx}: seq_len overflow ({seq_len})")))?;
        let DiT21MlpGateUp::Split {
            gate: mlp_gate,
            up: mlp_up,
        } = &self.mlp_gate_up
        else {
            return Err(Error::from_reason(format!(
                "{ctx}: INT8 gate_up_swiglu called on FusedMxfp8 block"
            )));
        };
        if let (
            DiT21Proj::CudaQ8 {
                weight_u32: w_gate,
                scales_f16: ws_gate,
                out_features: gate_n,
                w_is_signed: gate_signed,
                ..
            },
            DiT21Proj::CudaQ8 {
                weight_u32: w_up,
                scales_f16: ws_up,
                w_is_signed: up_signed,
                ..
            },
        ) = (mlp_gate, mlp_up)
            && *gate_signed == *up_signed
        {
            let gate_n_i32 = i32::try_from(*gate_n).map_err(|_| {
                Error::from_reason(format!(
                    "{ctx}: CudaQ8 gate out_features overflow ({gate_n})"
                ))
            })?;
            let block_mlp_shape = [batch_i32, seq_i32, gate_n_i32];
            let mut out_xq = std::ptr::null_mut();
            let mut out_x_sc = std::ptr::null_mut();
            // SAFETY: live `MxArray` handles; `emit_i8 = true` writes `(out_xq, out_x_sc)` to
            // `(out_a, out_b)` and never allocates a BF16 intermediate.
            let ok = unsafe {
                sys::mlx_qwen_image_21_q8_prefill_int8_gate_up_swiglu_signed_cuda(
                    xq.as_raw_ptr().cast_const(),
                    x_sa.as_raw_ptr().cast_const(),
                    w_gate.as_raw_ptr().cast_const(),
                    ws_gate.as_raw_ptr().cast_const(),
                    w_up.as_raw_ptr().cast_const(),
                    ws_up.as_raw_ptr().cast_const(),
                    true,
                    *gate_signed,
                    block_mlp_shape.as_ptr(),
                    block_mlp_shape.len() as i32,
                    &mut out_xq,
                    &mut out_x_sc,
                )
            };
            if !ok || out_xq.is_null() || out_x_sc.is_null() {
                if !out_xq.is_null() {
                    unsafe { sys::mlx_array_delete(out_xq) };
                }
                if !out_x_sc.is_null() {
                    unsafe { sys::mlx_array_delete(out_x_sc) };
                }
                return Err(Error::from_reason(format!(
                    "{ctx}: CudaQ8 gate_up_swiglu_signed_i8out declined"
                )));
            }
            let xq_res = MxArray::from_handle(
                out_xq,
                "qwen_image_21_q8_prefill_int8_gate_up_swiglu_signed_cuda:xq",
            );
            let sc_res = MxArray::from_handle(
                out_x_sc,
                "qwen_image_21_q8_prefill_int8_gate_up_swiglu_signed_cuda:x_sc",
            );
            return Ok((xq_res?, sc_res?));
        }

        // Metal 4 NAX SplashQ8 path: exact 2-step `mlp_gate` + `mlp_up.forward_prequantized_swiglu_i8out`.
        let gate_n = mlp_gate.out_features()?;
        let gate_n_i32 = i32::try_from(gate_n).map_err(|_| {
            Error::from_reason(format!(
                "{ctx}: SplashQ8 gate out_features overflow ({gate_n})"
            ))
        })?;
        let block_mlp_shape = [batch_i32, seq_i32, gate_n_i32];
        let total_rows_i32 = (batch * seq_len) as i32;
        let gate = prequant_3d(mlp_gate, xq, x_sa, batch, seq_len, ctx)?;
        mlp_up
            .forward_prequantized_swiglu_i8out(xq, x_sa, &gate, total_rows_i32, &block_mlp_shape)?
            .ok_or_else(|| {
                Error::from_reason(format!("{ctx}: SplashQ8 mlp_up swiglu_i8out declined"))
            })
    }

    /// Compute post-QK-norm, post-RoPE `(Q, K, V)` in BHSD `[B, H, S, D]` (with optional prefix
    /// KV splice) from a BF16/FP16/FP32 modulated activation `m`.
    fn project_qkv_norm_rope(
        &self,
        m: &MxArray,
        cos: &MxArray,
        sin: &MxArray,
        prefix_k: Option<&MxArray>,
        prefix_v: Option<&MxArray>,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        match &self.qkv {
            DiT21QkvProj::Fused(qkv_proj) => {
                let qkv = qkv_proj.forward(m)?;
                qkv_norm_rope_21(
                    &qkv,
                    self.norm_q.weight(),
                    self.norm_k.weight(),
                    cos,
                    sin,
                    prefix_k,
                    prefix_v,
                    self.num_heads,
                    self.eps,
                )
            }
            DiT21QkvProj::Split { q, k, v } => {
                let q_flat = q.forward(m)?;
                let k_flat = k.forward(m)?;
                let v_flat = v.forward(m)?;
                split_qkv_norm_rope_21(
                    &q_flat,
                    &k_flat,
                    &v_flat,
                    &self.norm_q,
                    &self.norm_k,
                    cos,
                    sin,
                    prefix_k,
                    prefix_v,
                    self.num_heads,
                    self.head_dim,
                )
            }
        }
    }

    /// Compute SwiGLU MLP `mlp_out(silu(mlp_gate(m2)) * mlp_up(m2))` on the BF16 / general path,
    /// using the single-kernel fused BF16 TC SwiGLU on CUDA (`CudaQ8`), fused SwiGLU->MXFP8 on
    /// Blackwell (`FusedMxfp8`), or scoping `gate` tightly so `SymQ8Simd` can donate `gate`'s
    /// buffer in-place.
    fn forward_mlp(&self, m2: &MxArray) -> Result<MxArray> {
        match &self.mlp_gate_up {
            DiT21MlpGateUp::FusedMxfp8 { proj, mlp_hidden } => {
                let gu = proj.forward(m2)?;
                if self.mlp_out.is_cuda_mxfp8()
                    && gu.dtype()? == DType::BFloat16
                    && let Some((xq_sw, xs_sw)) = try_swiglu_to_mxfp8(&gu)?
                {
                    let batch = m2.shape_at(0)?;
                    let seq_len = m2.shape_at(1)?;
                    return mxfp8_prequant_3d(
                        &self.mlp_out,
                        &xq_sw,
                        &xs_sw,
                        batch,
                        seq_len,
                        "QwenImage21TransformerBlock::forward_mlp_mxfp8",
                    );
                }
                let last_axis = (gu.ndim()? as usize).saturating_sub(1);
                let gate = gu.slice_axis(last_axis, 0, *mlp_hidden)?;
                let up = gu.slice_axis(last_axis, *mlp_hidden, 2 * *mlp_hidden)?;
                let act = Activations::swiglu_compiled(&gate, &up)?;
                self.mlp_out.forward(&act)
            }
            DiT21MlpGateUp::Split {
                gate: mlp_gate,
                up: mlp_up,
            } => {
                if let (
                    DiT21Proj::CudaQ8 {
                        weight_u32: w_gate,
                        scales_f16: ws_gate,
                        in_features,
                        w_is_signed: gate_signed,
                        ..
                    },
                    DiT21Proj::CudaQ8 {
                        weight_u32: w_up,
                        scales_f16: ws_up,
                        w_is_signed: up_signed,
                        ..
                    },
                ) = (mlp_gate, mlp_up)
                    && *gate_signed == *up_signed
                    && qwen_image_cuda_fast_enabled()
                    && m2.dtype()? == DType::BFloat16
                    && *in_features >= 64
                    && *in_features % 64 == 0
                {
                    let total_rows = (m2.size()? as i64) / *in_features;
                    if (33..=65_535).contains(&total_rows) {
                        // SAFETY: live `MxArray` handles; C++ validates SM >= 8.0, shapes, and dtypes.
                        let raw = unsafe {
                            sys::mlx_qwen_image_21_q8_prefill_bf16_gate_up_swiglu_signed_cuda(
                                m2.as_raw_ptr().cast_const(),
                                w_gate.as_raw_ptr().cast_const(),
                                ws_gate.as_raw_ptr().cast_const(),
                                w_up.as_raw_ptr().cast_const(),
                                ws_up.as_raw_ptr().cast_const(),
                                *gate_signed,
                            )
                        };
                        if !raw.is_null() {
                            let act = MxArray::from_handle(
                                raw,
                                "qwen_image_21_q8_prefill_bf16_gate_up_swiglu_signed_cuda",
                            )?;
                            return self.mlp_out.forward(&act);
                        }
                    }
                }
                let act = {
                    let gate = mlp_gate.forward(m2)?;
                    mlp_up.forward_swiglu(m2, &gate)?
                };
                self.mlp_out.forward(&act)
            }
        }
    }
}

// ── Prefix Layout & Block-Causal Attention Helpers ──────────────────────────

/// A single contiguous segment `(start, end, is_text)` in the expanded prefix sequence.
///
/// Adjacent condition images stay separate segments (delimited strictly by `img_shapes`)
/// so earlier condition images never attend bidirectionally to later condition images.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PrefixSegment {
    start: usize,
    end: usize,
    is_text: bool,
}

/// Build an additive causal mask `[1, 1, seg_len, end]` (`0.0` for `k <= start + row`,
/// `-inf` for `k > start + row`) in `dtype` for a text segment with `start > 0 && seg_len > 1`.
fn build_prefix_text_causal_mask(start: usize, end: usize, dtype: DType) -> Result<MxArray> {
    let seg_len = end - start;
    let mut data = vec![0.0_f32; seg_len * end];
    for row in 0..seg_len {
        let cutoff = start + row + 1;
        let row_base = row * end;
        for col in cutoff..end {
            data[row_base + col] = f32::NEG_INFINITY;
        }
    }
    let mask = MxArray::from_float32(&data, &[1, 1, seg_len as i64, end as i64])?;
    if dtype == DType::Float32 {
        Ok(mask)
    } else {
        mask.astype(dtype)
    }
}

/// Precompute additive causal masks ONCE for all prefix segments that require an explicit mask
/// (`is_text && start > 0 && (end - start) > 1`). Segments with `start == 0` use native
/// `scaled_dot_product_attention_causal` with zero mask allocation.
fn precompute_segment_masks(
    segments: &[PrefixSegment],
    dtype: DType,
) -> Result<Vec<Option<MxArray>>> {
    let mut masks = Vec::with_capacity(segments.len());
    for seg in segments {
        let seg_len = seg.end - seg.start;
        if seg.is_text && seg.start > 0 && seg_len > 1 {
            masks.push(Some(build_prefix_text_causal_mask(
                seg.start, seg.end, dtype,
            )?));
        } else {
            masks.push(None);
        }
    }
    Ok(masks)
}

/// Run exact block-causal multi-segment SDPA over `q, k, v` (`[B, H, S, D]`), optionally
/// appending a trailing bidirectional target segment `[prefix_len..total_len]` when
/// `include_target_tail` is `true`.
fn run_segmented_block_causal_sdpa(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    segments: &[PrefixSegment],
    seg_masks: &[Option<MxArray>],
    attn_scale: f64,
    include_target_tail: bool,
) -> Result<MxArray> {
    let total_len = q.shape_at(2)? as usize;
    let prefix_len = segments.last().map_or(0, |s| s.end);

    // Fast path: single text-only prefix segment (common T2I prefill).
    if !include_target_tail && segments.len() == 1 {
        let seg = segments[0];
        let seg_len = seg.end - seg.start;
        if seg.is_text && seg_len > 1 {
            return scaled_dot_product_attention_causal(q, k, v, attn_scale);
        }
        return scaled_dot_product_attention(q, k, v, attn_scale, None);
    }

    // Fast path: empty prefix with target tail only.
    if include_target_tail && segments.is_empty() {
        return scaled_dot_product_attention(q, k, v, attn_scale, None);
    }

    let mut seg_outs = Vec::with_capacity(segments.len() + usize::from(include_target_tail));
    for (idx, seg) in segments.iter().enumerate() {
        let seg_len = seg.end - seg.start;
        let sq = q.slice_axis(2, seg.start as i64, seg.end as i64)?;
        let sk = k.slice_axis(2, 0, seg.end as i64)?;
        let sv = v.slice_axis(2, 0, seg.end as i64)?;
        let out = if seg.is_text && seg_len > 1 {
            if seg.start == 0 {
                scaled_dot_product_attention_causal(&sq, &sk, &sv, attn_scale)?
            } else {
                scaled_dot_product_attention(&sq, &sk, &sv, attn_scale, seg_masks[idx].as_ref())?
            }
        } else {
            scaled_dot_product_attention(&sq, &sk, &sv, attn_scale, None)?
        };
        seg_outs.push(out);
    }

    if include_target_tail && total_len > prefix_len {
        let sq = q.slice_axis(2, prefix_len as i64, total_len as i64)?;
        let out = scaled_dot_product_attention(&sq, k, v, attn_scale, None)?;
        seg_outs.push(out);
    }

    if seg_outs.len() == 1 {
        return seg_outs.pop().ok_or_else(|| {
            Error::from_reason("run_segmented_block_causal_sdpa: missing single segment output")
        });
    }
    let refs: Vec<&MxArray> = seg_outs.iter().collect();
    MxArray::concatenate_many(refs, Some(2))
}

// ── Main Transformer Model (`QwenImage21Transformer`) ───────────────────────

/// Qwen-Image 2.1 32-layer single-stream diffusion transformer with step-invariant prefix KV cache.
pub struct QwenImage21Transformer {
    config: QwenImage21TransformerConfig,
    compute_dtype: DType,
    force_non_nax: bool,
    img_in: DiT21Proj,
    txt_in: QwenImage21TextProjection,
    time_linear_1: DiT21Proj,
    time_linear_2: DiT21Proj,
    modulation_proj: DiT21Proj,
    pos_embed: QwenImage21EmbedRope,
    blocks: Vec<QwenImage21TransformerBlock>,
    norm_out_linear: DiT21Proj,
    proj_out: DiT21Proj,
}

impl QwenImage21Transformer {
    /// Construct a `QwenImage21Transformer` directly from pre-built components (for synthetic
    /// parity tests and custom loaders).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: QwenImage21TransformerConfig,
        compute_dtype: DType,
        img_in: DiT21Proj,
        txt_in: QwenImage21TextProjection,
        time_linear_1: DiT21Proj,
        time_linear_2: DiT21Proj,
        modulation_proj: DiT21Proj,
        blocks: Vec<QwenImage21TransformerBlock>,
        norm_out_linear: DiT21Proj,
        proj_out: DiT21Proj,
    ) -> Result<Self> {
        if blocks.len() != config.num_layers {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21Transformer::new: expected {} blocks, got {}",
                    config.num_layers,
                    blocks.len()
                ),
            ));
        }
        let pos_embed = QwenImage21EmbedRope::new(QWEN_IMAGE_21_ROPE_THETA, config.axes_dims_rope);
        Ok(Self {
            config,
            compute_dtype,
            force_non_nax: qwen_image_force_non_nax_env(),
            img_in,
            txt_in,
            time_linear_1,
            time_linear_2,
            modulation_proj,
            pos_embed,
            blocks,
            norm_out_linear,
            proj_out,
        })
    }

    /// Override the non-NAX execution flag on this instance (for deterministic NAX vs non-NAX
    /// A/B parity tests without mutating process-global environment variables).
    pub fn with_force_non_nax(mut self, force_non_nax: bool) -> Self {
        self.force_non_nax = force_non_nax;
        self
    }

    pub fn config(&self) -> &QwenImage21TransformerConfig {
        &self.config
    }

    pub fn compute_dtype(&self) -> DType {
        self.compute_dtype
    }

    pub fn num_layers(&self) -> usize {
        self.blocks.len()
    }

    /// Whether every block's linear projections are stored in `SplashQ8` (Metal 4 NAX).
    pub fn is_using_nax_splash(&self) -> bool {
        !self.blocks.is_empty() && self.blocks.iter().all(|b| b.is_all_splash_q8())
    }

    /// Whether every block's linear projections are stored in fast CUDA quantized format
    /// (`CudaQ8` on SM >= 8.0 or Blackwell `CudaMxfp8` on SM >= 10.0).
    pub fn is_using_cuda_q8(&self) -> bool {
        !self.blocks.is_empty()
            && self
                .blocks
                .iter()
                .all(|b| b.is_all_cuda_q8() || b.is_all_cuda_mxfp8())
    }

    /// Whether every block's linear projections are stored in Blackwell `CudaMxfp8`.
    pub fn is_using_cuda_mxfp8(&self) -> bool {
        !self.blocks.is_empty() && self.blocks.iter().all(|b| b.is_all_cuda_mxfp8())
    }

    /// Whether block projections are stored in `SymQ8Simd` (universal non-NAX Metal).
    pub fn is_using_sym_q8_simd(&self) -> bool {
        !self.blocks.is_empty()
            && self.blocks.iter().all(|b| {
                b.to_out.is_sym_q8_simd()
                    && matches!(
                        &b.mlp_gate_up,
                        DiT21MlpGateUp::Split { up, .. } if up.is_sym_q8_simd()
                    )
            })
    }

    #[inline]
    fn effective_force_non_nax(&self) -> bool {
        self.force_non_nax || qwen_image_force_non_nax_env()
    }

    #[inline]
    fn can_use_cuda_mxfp8_flow(&self, batch: i64, seq_len: i64, dtype: DType) -> bool {
        let inner_dim = i64::from(self.config.inner_dim());
        let total_rows = batch.checked_mul(seq_len).unwrap_or(0);
        if self.effective_force_non_nax()
            || batch < 1
            || seq_len < 1
            || total_rows < 1
            || total_rows > i64::from(i32::MAX - 256)
            || inner_dim != 4096
            || dtype != DType::BFloat16
            || self.blocks.is_empty()
        {
            return false;
        }
        qwen_image_cuda_mxfp8_enabled() && self.blocks.iter().all(|b| b.supports_cuda_mxfp8_chain())
    }

    /// Resolve the CUDA SageAttention mode (`Sage2` or `Sage1`) ONLY when this transformer will
    /// actually consume CUDA Sage prefix KV buffers during cached denoising (i.e. CUDA BF16
    /// `head_dim == 128`, `inner_dim == 4096`, `resolve_cuda_dit_sdpa_mode` is `Sage1` or `Sage2`,
    /// and either the CUDA MXFP8 or CUDA INT8 denoising chain is eligible).
    fn resolve_active_cuda_sage_mode(
        &self,
        target_tokens: Option<(usize, Option<i64>)>,
    ) -> Option<CudaDitSdpaMode> {
        if !cuda_ops_available()
            || self.compute_dtype != DType::BFloat16
            || self.config.attention_head_dim != 128
            || self.config.inner_dim() != 4096
            || self.blocks.is_empty()
        {
            return None;
        }
        let mode = resolve_cuda_dit_sdpa_mode(self.effective_force_non_nax());
        if !matches!(mode, CudaDitSdpaMode::Sage2 | CudaDitSdpaMode::Sage1) {
            return None;
        }
        let chain_eligible = match target_tokens {
            Some((s, Some(batch))) => {
                let s_i64 = s as i64;
                self.can_use_cuda_mxfp8_flow(batch, s_i64, self.compute_dtype)
                    || self.can_use_nax_i8_flow(batch, s_i64, self.compute_dtype)
            }
            Some((s, None)) => {
                let s_i64 = s as i64;
                self.can_use_cuda_mxfp8_flow(1, s_i64, self.compute_dtype)
                    || self.can_use_cuda_mxfp8_flow(2, s_i64, self.compute_dtype)
                    || self.can_use_nax_i8_flow(1, s_i64, self.compute_dtype)
                    || self.can_use_nax_i8_flow(2, s_i64, self.compute_dtype)
            }
            None => {
                self.can_use_cuda_mxfp8_flow(1, 64, self.compute_dtype)
                    || self.can_use_nax_i8_flow(1, 64, self.compute_dtype)
            }
        };
        chain_eligible.then_some(mode)
    }

    fn cuda_sage_prefix_cache_bytes_for_mode(
        mode: CudaDitSdpaMode,
        num_layers: usize,
        num_heads: usize,
        prefix_len: usize,
    ) -> usize {
        if prefix_len == 0 || num_layers == 0 || num_heads == 0 {
            return 0;
        }
        let (align, has_v_fp8) = match mode {
            CudaDitSdpaMode::Sage2 => (128usize, true),
            CudaDitSdpaMode::Sage1 => (64usize, false),
            CudaDitSdpaMode::Bf16 | CudaDitSdpaMode::Cudnn => return 0,
        };
        let Some(s_pad) = prefix_len.checked_next_multiple_of(align) else {
            return usize::MAX;
        };
        // Exact per-layer allocations in `mlx_qwen_image_21_kv_prefix_to_sage_cuda`:
        // - k_i8:   [1, H, S_pad, 128] int8    (1 B)
        // - k_sc:   [1, H, S_pad / 64] float32 (4 B)
        // - k_mean: [1, H, 128] float32        (4 B)
        // - v:      Sage2 -> [1, H, 128, S_pad] uint8 (1 B); Sage1 -> zero-copy alias of BF16 V (0 B)
        // - v_sc:   Sage2 -> [1, H, 128] float32 (4 B);      Sage1 -> None (0 B)
        let k_i8 = s_pad.saturating_mul(128);
        let k_sc = (s_pad / 64).saturating_mul(4);
        let k_mean = 128usize * 4;
        let v_extra = if has_v_fp8 {
            s_pad.saturating_mul(128).saturating_add(128 * 4)
        } else {
            0
        };
        let per_head = k_i8
            .saturating_add(k_sc)
            .saturating_add(k_mean)
            .saturating_add(v_extra);
        num_layers
            .saturating_mul(num_heads)
            .saturating_mul(per_head)
    }

    /// Estimate the exact padded CUDA SageAttention1/2 prefix KV cache bytes for one branch of
    /// length `prefix_len`. Returns `0` when `prefix_len == 0` or when Sage prefix buffers will
    /// not be allocated for this model.
    /// Estimate additional padded CUDA SageAttention1/2 prefix cache bytes for one branch of
    /// `prefix_len` tokens given the request's `(target_tokens, batch_size)` denoising shape.
    /// Returns `0` when Sage prefix quantization will not be allocated for this request/model.
    pub fn estimate_cuda_sage_prefix_cache_bytes_for_shape(
        &self,
        prefix_len: usize,
        target_tokens: usize,
        batch_size: i64,
    ) -> usize {
        if prefix_len == 0 {
            return 0;
        }
        let Some(mode) =
            self.resolve_active_cuda_sage_mode(Some((target_tokens, Some(batch_size))))
        else {
            return 0;
        };
        Self::cuda_sage_prefix_cache_bytes_for_mode(
            mode,
            self.blocks.len(),
            usize::try_from(self.config.num_attention_heads).unwrap_or(0),
            prefix_len,
        )
    }

    pub fn estimate_cuda_sage_prefix_cache_bytes(&self, prefix_len: usize) -> usize {
        self.estimate_cuda_sage_prefix_cache_bytes_for_shape(prefix_len, 64, 1)
    }

    #[inline]
    fn can_use_nax_i8_flow(&self, batch: i64, seq_len: i64, dtype: DType) -> bool {
        let inner_dim = i64::from(self.config.inner_dim());
        let total_rows = batch.checked_mul(seq_len).unwrap_or(0);
        if self.effective_force_non_nax()
            || batch < 1
            || seq_len < 1
            || inner_dim != 4096
            || dtype != DType::BFloat16
            || self.blocks.is_empty()
        {
            return false;
        }
        if cuda_ops_available() {
            return qwen_image_cuda_fast_enabled()
                && caps().cuda_sm.is_some_and(|(maj, _)| maj >= 8)
                && (33..=65_535).contains(&total_rows)
                && qwen_image_q8_int8_act_enabled()
                && self.blocks.iter().all(|b| b.supports_cuda_i8_chain())
                && unsafe { sys::mlx_qwen_image_21_cuda_i8_chain_supported() };
        }
        caps().metal_nax
            && metal_ops_available()
            && (65..=65_536).contains(&total_rows)
            && splash_q8_int8_prefill_caps(false, true)
            && self.is_using_nax_splash()
    }

    fn cast_to_compute_dtype(&self, x: &MxArray) -> Result<MxArray> {
        if x.dtype()? == self.compute_dtype {
            Ok(x.clone())
        } else {
            x.astype(self.compute_dtype)
        }
    }

    /// Project noisy or reference latent tokens `[B, S, in_channels]` via `img_in` into
    /// `[B, S, inner_dim]` in `self.compute_dtype`.
    ///
    /// Call once per denoising step and pass to [`Self::forward_step_cached_emb`] so CFG
    /// conditional and unconditional passes share `img_in`.
    pub fn project_image_latents(&self, latents: &MxArray) -> Result<MxArray> {
        let x = self.cast_to_compute_dtype(latents)?;
        self.img_in.forward(&x)
    }

    /// Project Qwen3-VL prompt hidden states `[B, L_vlm, context_in_dim]` via `txt_in`
    /// (`ZeroCenterRMSNorm -> in_layer -> gelu_approx -> out_layer`).
    pub fn project_text(&self, encoder_hidden_states: &MxArray) -> Result<MxArray> {
        let x = self.cast_to_compute_dtype(encoder_hidden_states)?;
        self.txt_in.forward(&x)
    }

    /// Compute `temb_silu = SiLU(linear_2(SiLU(linear_1(sinusoidal(sigma * 1000)))))` (`[1, inner_dim]`).
    pub fn compute_temb_silu(&self, timestep_sigma: f32) -> Result<MxArray> {
        let raw = sinusoidal_timestep_embedding_21_f32(timestep_sigma);
        let t_f32 = MxArray::from_float32(&raw, &[1, TIMESTEP_EMBED_DIM as i64])?;
        let t_in = self.cast_to_compute_dtype(&t_f32)?;
        let h1 = self.time_linear_1.forward(&t_in)?;
        let h1_act = Activations::silu(&h1)?;
        let temb = self.time_linear_2.forward(&h1_act)?;
        Activations::silu(&temb)
    }

    /// Compute shared per-step modulation [`StepMod21`] for `timestep_sigma in [0.0, 1.0]`,
    /// precomputing FP32 `(scale + 1.0)` and `tanh(gate)` once per step.
    ///
    /// Call ONCE per denoising step and share across CFG conditional and unconditional passes.
    pub fn prepare_step_modulation(&self, timestep_sigma: f32) -> Result<StepMod21> {
        let inner_dim = i64::from(self.config.inner_dim());
        let temb_silu = self.compute_temb_silu(timestep_sigma)?;
        let mod4 = self.modulation_proj.forward(&temb_silu)?;
        let chunks = mod4.split(4, Some(-1))?;
        if chunks.len() != 4 {
            return Err(Error::from_reason(format!(
                "QwenImage21Transformer: expected 4 shared modulation chunks, got {}",
                chunks.len()
            )));
        }
        let target_shape = [1, 1, inner_dim];
        let scale1 = chunks[0]
            .reshape(&target_shape)?
            .astype(DType::Float32)?
            .add_scalar(1.0)?;
        let gate1 = chunks[1]
            .reshape(&target_shape)?
            .astype(DType::Float32)?
            .tanh()?;
        let scale2 = chunks[2]
            .reshape(&target_shape)?
            .astype(DType::Float32)?
            .add_scalar(1.0)?;
        let gate2 = chunks[3]
            .reshape(&target_shape)?
            .astype(DType::Float32)?
            .tanh()?;
        let norm_out_scale = self
            .norm_out_linear
            .forward(&temb_silu)?
            .reshape(&target_shape)?
            .astype(DType::Float32)?
            .add_scalar(1.0)?;
        Ok(StepMod21 {
            scale1,
            gate1,
            scale2,
            gate2,
            norm_out_scale,
        })
    }

    /// Validate layout and build the spliced prefix hidden state (`Option<MxArray>`, `None` when
    /// `prefix_len == 0`) plus the exact block-causal [`PrefixSegment`] schedule.
    fn build_prefix_hidden_and_segments(
        &self,
        encoder_hidden_states: &MxArray,
        ref_latents: Option<&MxArray>,
        img_shapes: &[(usize, usize)],
        img_mask_vlm: &[bool],
    ) -> Result<(Option<MxArray>, Vec<PrefixSegment>, usize, usize)> {
        if img_shapes.is_empty() {
            return Err(Error::new(
                Status::InvalidArg,
                "QwenImage21Transformer: img_shapes must contain at least the target image shape",
            ));
        }

        let enc_shape = encoder_hidden_states.shape()?;
        if enc_shape.len() != 3 || enc_shape[0] != 1 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21Transformer: encoder_hidden_states must have shape [1, L_vlm, context_in_dim], got {:?}",
                    enc_shape.as_ref()
                ),
            ));
        }
        let l_vlm = enc_shape[1] as usize;
        let enc_dim = enc_shape[2];
        if enc_dim != i64::from(self.config.context_in_dim) {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21Transformer: encoder_hidden_states dim ({enc_dim}) != context_in_dim ({})",
                    self.config.context_in_dim
                ),
            ));
        }

        let &(target_h, target_w) = img_shapes.last().ok_or_else(|| {
            Error::new(
                Status::InvalidArg,
                "QwenImage21Transformer: img_shapes must contain at least the target image shape",
            )
        })?;
        let target_tokens = target_h
            .checked_mul(target_w)
            .ok_or_else(|| Error::new(Status::InvalidArg, "target image token count overflow"))?;
        if target_tokens == 0 || !target_tokens.is_multiple_of(VLM_IMG_TOKENS_PER_SLOT) {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21Transformer: target image ({target_h}x{target_w} = {target_tokens} tokens) \
                     must be a positive multiple of {VLM_IMG_TOKENS_PER_SLOT}"
                ),
            ));
        }
        let target_vlm_slots = target_tokens / VLM_IMG_TOKENS_PER_SLOT;
        let expected_vlm_mask_len = l_vlm + target_vlm_slots;
        if img_mask_vlm.len() != expected_vlm_mask_len {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21Transformer: img_mask_vlm length ({}) != L_vlm ({l_vlm}) + target_tokens / 4 ({target_vlm_slots})",
                    img_mask_vlm.len()
                ),
            ));
        }
        if !img_mask_vlm[l_vlm..].iter().all(|&b| b) {
            return Err(Error::new(
                Status::InvalidArg,
                "QwenImage21Transformer: trailing target slots in img_mask_vlm[L_vlm..] must all be true",
            ));
        }

        let cond_shapes = &img_shapes[..img_shapes.len() - 1];
        let mut expected_ref_tokens = 0usize;
        for (idx, &(h, w)) in cond_shapes.iter().enumerate() {
            let block_len = h.checked_mul(w).ok_or_else(|| {
                Error::new(Status::InvalidArg, "condition image token count overflow")
            })?;
            if block_len == 0 || !block_len.is_multiple_of(VLM_IMG_TOKENS_PER_SLOT) {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "QwenImage21Transformer: condition image {idx} ({h}x{w} = {block_len} tokens) \
                         must be a positive multiple of {VLM_IMG_TOKENS_PER_SLOT}"
                    ),
                ));
            }
            expected_ref_tokens += block_len;
        }

        let ref_emb = match ref_latents {
            Some(r) if expected_ref_tokens > 0 => {
                let r_shape = r.shape()?;
                if r_shape.len() != 3
                    || r_shape[0] != 1
                    || r_shape[1] as usize != expected_ref_tokens
                    || r_shape[2] != i64::from(self.config.in_channels)
                {
                    return Err(Error::new(
                        Status::InvalidArg,
                        format!(
                            "QwenImage21Transformer: expected ref_latents [1, {expected_ref_tokens}, {}], got {:?}",
                            self.config.in_channels,
                            r_shape.as_ref()
                        ),
                    ));
                }
                Some(self.project_image_latents(r)?)
            }
            Some(r) => {
                let r_shape = r.shape()?;
                if r_shape.len() != 3 || r_shape[1] != 0 {
                    return Err(Error::new(
                        Status::InvalidArg,
                        format!(
                            "QwenImage21Transformer: unexpected non-empty ref_latents {:?} when img_shapes has no condition images",
                            r_shape.as_ref()
                        ),
                    ));
                }
                None
            }
            None if expected_ref_tokens > 0 => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "QwenImage21Transformer: img_shapes specifies {} condition image(s) ({expected_ref_tokens} tokens), \
                         but ref_latents is None",
                        cond_shapes.len()
                    ),
                ));
            }
            None => None,
        };

        // Fast path: T2I (no condition images)
        let prefix_mask = &img_mask_vlm[..l_vlm];
        if cond_shapes.is_empty() {
            if prefix_mask.iter().any(|&b| b) {
                return Err(Error::new(
                    Status::InvalidArg,
                    "QwenImage21Transformer: img_mask_vlm[..L_vlm] contains image slot(s) but no condition images in img_shapes",
                ));
            }
            if l_vlm == 0 {
                return Ok((None, Vec::new(), 0, target_tokens));
            }
            let txt_emb = self.project_text(encoder_hidden_states)?;
            let segments = vec![PrefixSegment {
                start: 0,
                end: l_vlm,
                is_text: true,
            }];
            return Ok((Some(txt_emb), segments, l_vlm, target_tokens));
        }

        // General Edit path: project text + splice text runs and condition-image blocks in order,
        // splitting adjacent condition images strictly by `cond_shapes`.
        let txt_emb = self.project_text(encoder_hidden_states)?;
        let ref_emb = ref_emb.ok_or_else(|| {
            Error::from_reason(
                "QwenImage21Transformer: missing projected ref_emb despite expected_ref_tokens > 0",
            )
        })?;

        let mut pieces: Vec<MxArray> = Vec::with_capacity(cond_shapes.len() * 2 + 1);
        let mut segments: Vec<PrefixSegment> = Vec::with_capacity(cond_shapes.len() * 2 + 1);
        let mut vlm_idx = 0usize;
        let mut seq_cursor = 0usize;
        let mut ref_cursor = 0usize;
        let mut cond_idx = 0usize;

        while vlm_idx < l_vlm {
            if !prefix_mask[vlm_idx] {
                let run_start = vlm_idx;
                while vlm_idx < l_vlm && !prefix_mask[vlm_idx] {
                    vlm_idx += 1;
                }
                let run_len = vlm_idx - run_start;
                pieces.push(txt_emb.slice_axis(1, run_start as i64, vlm_idx as i64)?);
                segments.push(PrefixSegment {
                    start: seq_cursor,
                    end: seq_cursor + run_len,
                    is_text: true,
                });
                seq_cursor += run_len;
            } else {
                if cond_idx >= cond_shapes.len() {
                    return Err(Error::new(
                        Status::InvalidArg,
                        format!(
                            "QwenImage21Transformer: extra image slot at vlm_idx={vlm_idx} beyond {} condition image(s)",
                            cond_shapes.len()
                        ),
                    ));
                }
                let (h, w) = cond_shapes[cond_idx];
                let block_len = h * w;
                let vlm_slots = block_len / VLM_IMG_TOKENS_PER_SLOT;
                if vlm_idx + vlm_slots > l_vlm
                    || !prefix_mask[vlm_idx..vlm_idx + vlm_slots].iter().all(|&b| b)
                {
                    return Err(Error::new(
                        Status::InvalidArg,
                        format!(
                            "QwenImage21Transformer: condition image {cond_idx} ({h}x{w}, {vlm_slots} VLM slots) \
                             does not align with contiguous true slots in img_mask_vlm at vlm_idx={vlm_idx}"
                        ),
                    ));
                }
                pieces.push(ref_emb.slice_axis(
                    1,
                    ref_cursor as i64,
                    (ref_cursor + block_len) as i64,
                )?);
                segments.push(PrefixSegment {
                    start: seq_cursor,
                    end: seq_cursor + block_len,
                    is_text: false,
                });
                vlm_idx += vlm_slots;
                ref_cursor += block_len;
                seq_cursor += block_len;
                cond_idx += 1;
            }
        }

        if cond_idx != cond_shapes.len() || ref_cursor != expected_ref_tokens {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21Transformer: matched {cond_idx}/{} condition images ({ref_cursor}/{expected_ref_tokens} ref tokens)",
                    cond_shapes.len()
                ),
            ));
        }

        let prefix_hidden = if pieces.len() == 1 {
            pieces.pop().ok_or_else(|| {
                Error::from_reason("QwenImage21Transformer: missing single prefix piece")
            })?
        } else {
            let refs: Vec<&MxArray> = pieces.iter().collect();
            MxArray::concatenate_many(refs, Some(1))?
        };
        Ok((Some(prefix_hidden), segments, seq_cursor, target_tokens))
    }

    /// Prefill the step-invariant prefix KV cache (`t = 0.0` modulation) across all 32 blocks.
    ///
    /// Computes 3D RoPE once, projects text (`txt_in`) and any condition images (`img_in`),
    /// runs block-causal segment attention across blocks `0..num_layers`, stores post-QK-norm,
    /// post-RoPE `(K_prefix, V_prefix)` (`[1, num_heads, prefix_len, head_dim]`) for every block,
    /// and skips SDPA / `to_out` / `img_mlp` on the final block (`num_layers - 1`).
    pub fn prefill_prefix(
        &self,
        encoder_hidden_states: &MxArray,
        ref_latents: Option<&MxArray>,
        img_shapes: &[(usize, usize)],
        img_mask_vlm: &[bool],
    ) -> Result<QwenImage21PrefixKvCache> {
        if !self.config.causal_condition {
            return Err(Error::new(
                Status::InvalidArg,
                "QwenImage21Transformer::prefill_prefix requires config.causal_condition = true",
            ));
        }

        let rope = self.pos_embed.forward(img_shapes, img_mask_vlm)?;
        let (prefix_hidden_opt, segments, prefix_len, target_tokens) = self
            .build_prefix_hidden_and_segments(
                encoder_hidden_states,
                ref_latents,
                img_shapes,
                img_mask_vlm,
            )?;

        if prefix_len != rope.prefix_len || target_tokens != rope.target_len {
            return Err(Error::from_reason(format!(
                "QwenImage21Transformer::prefill_prefix: layout mismatch (built prefix={prefix_len}, target={target_tokens}; \
                 rope prefix={}, target={})",
                rope.prefix_len, rope.target_len
            )));
        }

        let num_layers = self.blocks.len();
        let num_heads = i64::from(self.config.num_attention_heads);
        let head_dim = i64::from(self.config.attention_head_dim);
        let inner_dim = i64::from(self.config.inner_dim());
        let eps = self.config.eps as f32;
        let attn_scale = 1.0 / (head_dim as f64).sqrt();

        let Some(mut x) = prefix_hidden_opt else {
            let mut layers = Vec::with_capacity(num_layers);
            for _ in 0..num_layers {
                let empty_k =
                    MxArray::zeros(&[1, num_heads, 0, head_dim], Some(self.compute_dtype))?;
                let empty_v =
                    MxArray::zeros(&[1, num_heads, 0, head_dim], Some(self.compute_dtype))?;
                layers.push((empty_k, empty_v));
            }
            return Ok(QwenImage21PrefixKvCache {
                layers,
                prefix_len: 0,
                target_cos: rope.target_cos,
                target_sin: rope.target_sin,
                cuda_sage_layers: None,
            });
        };

        let mod_0 = self.prepare_step_modulation(0.0)?;
        let seg_masks = precompute_segment_masks(&segments, self.compute_dtype)?;
        let mut layers: Vec<(MxArray, MxArray)> = Vec::with_capacity(num_layers);
        let mut flushed_up_to = 0usize;

        let prefix_len_i64 = prefix_len as i64;
        let use_mxfp8 = self.can_use_cuda_mxfp8_flow(1, prefix_len_i64, self.compute_dtype);
        let use_i8 = !use_mxfp8 && self.can_use_nax_i8_flow(1, prefix_len_i64, self.compute_dtype);
        let is_cuda_i8 = use_i8 && cuda_ops_available() && qwen_image_cuda_fast_enabled();

        if use_mxfp8
            && let Some((_, mut xq, mut xs)) =
                try_ln_mod_4096_mxfp8(&x, &mod_0.scale1, None, 0, eps, false)?
        {
            for (layer_idx, block) in self.blocks.iter().enumerate() {
                let DiT21QkvProj::Fused(qkv_proj) = &block.qkv else {
                    unreachable!("supports_cuda_mxfp8_chain guarantees fused CudaMxfp8 QKV");
                };
                let qkv = mxfp8_prequant_3d(
                    qkv_proj,
                    &xq,
                    &xs,
                    1,
                    prefix_len_i64,
                    "QwenImage21Transformer::prefill_prefix_mxfp8_qkv",
                )?;
                let (q, k, v) = qkv_norm_rope_21(
                    &qkv,
                    block.norm_q.weight(),
                    block.norm_k.weight(),
                    &rope.prefix_cos,
                    &rope.prefix_sin,
                    None,
                    None,
                    block.num_heads,
                    block.eps,
                )?;
                layers.push((k.clone(), v.clone()));

                // Final block: stop right after saving (K_prefix, V_prefix) — skip SDPA, to_out, MLP.
                if layer_idx + 1 == num_layers {
                    break;
                }

                let attn_bhsd = run_segmented_block_causal_sdpa(
                    &q, &k, &v, &segments, &seg_masks, attn_scale, false,
                )?;
                let (xq_a, xs_a) = try_bhsd_to_mxfp8(&attn_bhsd)?.ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::prefill_prefix: bhsd_to_mxfp8 declined SDPA output",
                    )
                })?;
                let attn_out = mxfp8_prequant_3d(
                    &block.to_out,
                    &xq_a,
                    &xs_a,
                    1,
                    prefix_len_i64,
                    "QwenImage21Transformer::prefill_prefix_mxfp8_to_out",
                )?;

                let (x_mid_opt, _, xq_m, xs_m) = try_tanh_gated_add_ln_mod_4096_mxfp8(
                    &x,
                    &attn_out,
                    &mod_0.gate1,
                    None,
                    &mod_0.scale2,
                    None,
                    0,
                    eps,
                    true,
                    false,
                )?
                .ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::prefill_prefix: tanh_gated_add_ln_mod_4096_mxfp8 declined",
                    )
                })?;
                let x_mid = x_mid_opt.ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::prefill_prefix: emit_h=true did not produce x_mid",
                    )
                })?;

                let (xq_sw, xs_sw) = block.forward_mxfp8_gate_up_swiglu(
                    &xq_m,
                    &xs_m,
                    1,
                    prefix_len_i64,
                    "QwenImage21Transformer::prefill_prefix_mxfp8_mlp",
                )?;
                let mlp_out = mxfp8_prequant_3d(
                    &block.mlp_out,
                    &xq_sw,
                    &xs_sw,
                    1,
                    prefix_len_i64,
                    "QwenImage21Transformer::prefill_prefix_mxfp8_mlp_out",
                )?;

                let (next_x_opt, _, next_xq, next_xs) = try_tanh_gated_add_ln_mod_4096_mxfp8(
                    &x_mid,
                    &mlp_out,
                    &mod_0.gate2,
                    None,
                    &mod_0.scale1,
                    None,
                    0,
                    eps,
                    true,
                    false,
                )?
                .ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::prefill_prefix: post-MLP tanh_gated_add_ln_mod_4096_mxfp8 declined",
                    )
                })?;
                x = next_x_opt.ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::prefill_prefix: emit_h=true did not produce next_x",
                    )
                })?;
                xq = next_xq;
                xs = next_xs;

                if (layer_idx + 1).is_multiple_of(EVAL_BLOCK_INTERVAL) {
                    let mut eval_refs: Vec<&MxArray> =
                        Vec::with_capacity(3 + EVAL_BLOCK_INTERVAL * 2);
                    eval_refs.push(&x);
                    eval_refs.push(&xq);
                    eval_refs.push(&xs);
                    for (ck, cv) in &layers[flushed_up_to..] {
                        eval_refs.push(ck);
                        eval_refs.push(cv);
                    }
                    MxArray::flush_single_stream_gpu_barrier_with_context(
                        &eval_refs,
                        "qwen_image_21_prefix_prefill_mxfp8",
                    )?;
                    flushed_up_to = layers.len();
                }
            }
        } else if use_i8
            && let Some((_, mut xq, mut x_sa)) =
                try_ln_mod_4096_i8(&x, &mod_0.scale1, None, 0, eps, false)?
        {
            for (layer_idx, block) in self.blocks.iter().enumerate() {
                let DiT21QkvProj::Fused(qkv_proj) = &block.qkv else {
                    unreachable!("supports_i8_only guarantees fused SplashQ8/CudaQ8 QKV");
                };
                let qkv = prequant_3d(
                    qkv_proj,
                    &xq,
                    &x_sa,
                    1,
                    prefix_len_i64,
                    "QwenImage21Transformer::prefill_prefix_qkv",
                )?;
                let (q, k, v) = qkv_norm_rope_21(
                    &qkv,
                    block.norm_q.weight(),
                    block.norm_k.weight(),
                    &rope.prefix_cos,
                    &rope.prefix_sin,
                    None,
                    None,
                    block.num_heads,
                    block.eps,
                )?;
                layers.push((k.clone(), v.clone()));

                // Final block: stop right after saving (K_prefix, V_prefix) — skip SDPA, to_out, MLP.
                if layer_idx + 1 == num_layers {
                    break;
                }

                let attn_bhsd = run_segmented_block_causal_sdpa(
                    &q, &k, &v, &segments, &seg_masks, attn_scale, false,
                )?;
                let (xq_a, x_sa_a) = try_bhsd_to_i8(&attn_bhsd)?.ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::prefill_prefix: bhsd_to_i8 declined BF16 SDPA output",
                    )
                })?;

                let (x_mid, xq_m, x_sa_m) = if is_cuda_i8 {
                    let x_mid = prequant_3d_gated_add(
                        &block.to_out,
                        &xq_a,
                        &x_sa_a,
                        &x,
                        &mod_0.gate1,
                        None,
                        0,
                        1,
                        prefix_len_i64,
                        "QwenImage21Transformer::prefill_prefix_to_out",
                    )?;
                    let (_, xq_m, x_sa_m) = try_ln_mod_4096_i8(
                        &x_mid,
                        &mod_0.scale2,
                        None,
                        0,
                        eps,
                        false,
                    )?
                    .ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::prefill_prefix: ln_mod_4096_i8 declined",
                        )
                    })?;
                    (x_mid, xq_m, x_sa_m)
                } else {
                    let attn_out = prequant_3d(
                        &block.to_out,
                        &xq_a,
                        &x_sa_a,
                        1,
                        prefix_len_i64,
                        "QwenImage21Transformer::prefill_prefix_to_out",
                    )?;
                    let (x_mid_opt, _, xq_m, x_sa_m) = try_tanh_gated_add_ln_mod_4096_i8(
                        &x,
                        &attn_out,
                        &mod_0.gate1,
                        None,
                        &mod_0.scale2,
                        None,
                        0,
                        eps,
                        true,
                        false,
                    )?
                    .ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::prefill_prefix: tanh_gated_add_ln_mod_4096_i8 declined",
                        )
                    })?;
                    let x_mid = x_mid_opt.ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::prefill_prefix: emit_h=true did not produce x_mid",
                        )
                    })?;
                    (x_mid, xq_m, x_sa_m)
                };

                let (xq_sw, x_sa_sw) = block.forward_prequantized_gate_up_swiglu_i8out(
                    &xq_m,
                    &x_sa_m,
                    1,
                    prefix_len_i64,
                    "QwenImage21Transformer::prefill_prefix",
                )?;

                if is_cuda_i8 {
                    x = prequant_3d_gated_add(
                        &block.mlp_out,
                        &xq_sw,
                        &x_sa_sw,
                        &x_mid,
                        &mod_0.gate2,
                        None,
                        0,
                        1,
                        prefix_len_i64,
                        "QwenImage21Transformer::prefill_prefix_mlp_out",
                    )?;
                    let (_, next_xq, next_x_sa) =
                        try_ln_mod_4096_i8(&x, &mod_0.scale1, None, 0, eps, false)?
                            .ok_or_else(|| {
                                Error::from_reason(
                                    "QwenImage21Transformer::prefill_prefix: post-MLP ln_mod_4096_i8 declined",
                                )
                            })?;
                    xq = next_xq;
                    x_sa = next_x_sa;
                } else {
                    let mlp_out = prequant_3d(
                        &block.mlp_out,
                        &xq_sw,
                        &x_sa_sw,
                        1,
                        prefix_len_i64,
                        "QwenImage21Transformer::prefill_prefix_mlp_out",
                    )?;
                    let (next_x_opt, _, next_xq, next_x_sa) = try_tanh_gated_add_ln_mod_4096_i8(
                        &x_mid,
                        &mlp_out,
                        &mod_0.gate2,
                        None,
                        &mod_0.scale1,
                        None,
                        0,
                        eps,
                        true,
                        false,
                    )?
                    .ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::prefill_prefix: post-MLP tanh_gated_add_ln_mod_4096_i8 declined",
                        )
                    })?;
                    x = next_x_opt.ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::prefill_prefix: emit_h=true did not produce next_x",
                        )
                    })?;
                    xq = next_xq;
                    x_sa = next_x_sa;
                }

                if (layer_idx + 1).is_multiple_of(EVAL_BLOCK_INTERVAL) {
                    let mut eval_refs: Vec<&MxArray> =
                        Vec::with_capacity(3 + EVAL_BLOCK_INTERVAL * 2);
                    eval_refs.push(&x);
                    eval_refs.push(&xq);
                    eval_refs.push(&x_sa);
                    for (ck, cv) in &layers[flushed_up_to..] {
                        eval_refs.push(ck);
                        eval_refs.push(cv);
                    }
                    MxArray::flush_single_stream_gpu_barrier_with_context(
                        &eval_refs,
                        "qwen_image_21_prefix_prefill_i8",
                    )?;
                    flushed_up_to = layers.len();
                }
            }
        } else {
            let mut m = ln_mod_21(&x, &mod_0.scale1, None, 0, eps)?;

            for (layer_idx, block) in self.blocks.iter().enumerate() {
                let (q, k, v) = block.project_qkv_norm_rope(
                    &m,
                    &rope.prefix_cos,
                    &rope.prefix_sin,
                    None,
                    None,
                )?;
                layers.push((k.clone(), v.clone()));

                // Final block: stop right after saving (K_prefix, V_prefix) — skip SDPA, to_out, MLP.
                if layer_idx + 1 == num_layers {
                    break;
                }

                let attn_bhsd = run_segmented_block_causal_sdpa(
                    &q, &k, &v, &segments, &seg_masks, attn_scale, false,
                )?;
                let attn_flat = attn_bhsd.transpose(Some(&[0, 2, 1, 3]))?.reshape(&[
                    1,
                    prefix_len_i64,
                    inner_dim,
                ])?;
                let attn_out = block.to_out.forward(&attn_flat)?;

                let (x_mid_opt, m2_opt) = tanh_gated_add_ln_mod_21(
                    &x,
                    &attn_out,
                    &mod_0.gate1,
                    None,
                    Some(&mod_0.scale2),
                    None,
                    0,
                    eps,
                    true,
                )?;
                let x_mid = x_mid_opt.ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::prefill_prefix: emit_h=true did not produce x_mid",
                    )
                })?;
                let m2 = m2_opt.ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::prefill_prefix: scale2 did not produce m2",
                    )
                })?;

                let mlp_out = block.forward_mlp(&m2)?;

                let (next_x_opt, next_m_opt) = tanh_gated_add_ln_mod_21(
                    &x_mid,
                    &mlp_out,
                    &mod_0.gate2,
                    None,
                    Some(&mod_0.scale1),
                    None,
                    0,
                    eps,
                    true,
                )?;
                x = next_x_opt.ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::prefill_prefix: emit_h=true did not produce next_x",
                    )
                })?;
                m = next_m_opt.ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::prefill_prefix: scale1 did not produce next_m",
                    )
                })?;

                if (layer_idx + 1).is_multiple_of(EVAL_BLOCK_INTERVAL) {
                    let mut eval_refs: Vec<&MxArray> =
                        Vec::with_capacity(2 + EVAL_BLOCK_INTERVAL * 2);
                    eval_refs.push(&x);
                    eval_refs.push(&m);
                    for (ck, cv) in &layers[flushed_up_to..] {
                        eval_refs.push(ck);
                        eval_refs.push(cv);
                    }
                    MxArray::flush_single_stream_gpu_barrier_with_context(
                        &eval_refs,
                        "qwen_image_21_prefix_prefill",
                    )?;
                    flushed_up_to = layers.len();
                }
            }
        }

        // One-shot quantization of cached prefix KV into SageAttention1/2 format ONLY when the
        // denoising step will actually consume it (CUDA MXFP8 or INT8 chain + Sage1/Sage2 mode)
        // and the padded Sage buffers fit within the prefix cache memory admission budget.
        let cuda_sage_layers = if prefix_len > 0
            && let Some(mode) = self.resolve_active_cuda_sage_mode(Some((target_tokens, None)))
        {
            let sage_bytes = Self::cuda_sage_prefix_cache_bytes_for_mode(
                mode,
                layers.len(),
                usize::try_from(num_heads).unwrap_or(0),
                prefix_len,
            ) as u64;
            let mem_limit = crate::array::memory::memory_limit_bytes();
            let active_bytes = crate::array::memory::active_memory_bytes();
            let fits_budget = if mem_limit == 0 {
                true
            } else {
                let avail = mem_limit.saturating_sub(active_bytes);
                sage_bytes <= avail / 3
            };
            if fits_budget {
                let sage_mode = if mode == CudaDitSdpaMode::Sage2 { 2 } else { 1 };
                let mut quantized = Vec::with_capacity(layers.len());
                let mut all_ok = true;
                for (ck, cv) in &layers {
                    match try_kv_prefix_to_sage_cuda(ck, cv, sage_mode, prefix_len_i64)? {
                        Some(entry) => quantized.push(entry),
                        None => {
                            all_ok = false;
                            break;
                        }
                    }
                }
                all_ok.then_some(quantized)
            } else {
                None
            }
        } else {
            None
        };

        // Flush any remaining cached prefix (K, V) layers and one-shot Sage buffers asynchronously
        // so the GPU immediately starts executing the tail while the caller prepares step 0.
        if flushed_up_to < layers.len() || cuda_sage_layers.is_some() {
            let mut tail_refs: Vec<&MxArray> = Vec::with_capacity(
                (layers.len() - flushed_up_to) * 2
                    + cuda_sage_layers.as_ref().map_or(0, |s| s.len() * 5),
            );
            for (ck, cv) in &layers[flushed_up_to..] {
                tail_refs.push(ck);
                tail_refs.push(cv);
            }
            if let Some(sage_layers) = &cuda_sage_layers {
                for sl in sage_layers {
                    tail_refs.push(&sl.k_i8);
                    tail_refs.push(&sl.k_sc);
                    tail_refs.push(&sl.k_mean);
                    tail_refs.push(&sl.v);
                    if let Some(v_sc) = &sl.v_sc {
                        tail_refs.push(v_sc);
                    }
                }
            }
            MxArray::flush_single_stream_gpu_barrier_with_context(
                &tail_refs,
                "qwen_image_21_prefix_prefill_tail",
            )?;
        }

        Ok(QwenImage21PrefixKvCache {
            layers,
            prefix_len,
            target_cos: rope.target_cos,
            target_sin: rope.target_sin,
            cuda_sage_layers,
        })
    }

    /// Final block post-MLP gated residual add + `norm_out_scale` + `proj_out` for the Blackwell
    /// MXFP8 chain (routing `proj_out` cleanly whether it is `CudaMxfp8`, signed `CudaQ8`, or dense).
    #[allow(clippy::too_many_arguments)]
    fn finish_mxfp8_final_proj_out(
        &self,
        x_mid: &MxArray,
        mlp_out: &MxArray,
        step_mod: &StepMod21,
        batch: i64,
        seq_len: i64,
        eps: f32,
        ctx: &str,
    ) -> Result<MxArray> {
        let total_rows = batch.checked_mul(seq_len).unwrap_or(0);
        if self.proj_out.is_cuda_mxfp8() {
            let (_, _, xq_out, xs_out) = try_tanh_gated_add_ln_mod_4096_mxfp8(
                x_mid,
                mlp_out,
                &step_mod.gate2,
                None,
                &step_mod.norm_out_scale,
                None,
                0,
                eps,
                false,
                false,
            )?
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "{ctx}: final tanh_gated_add_ln_mod_4096_mxfp8 declined"
                ))
            })?;
            return mxfp8_prequant_3d(&self.proj_out, &xq_out, &xs_out, batch, seq_len, ctx);
        }
        if self.proj_out.is_cuda_q8()
            && !self.effective_force_non_nax()
            && (33..=65_535).contains(&total_rows)
            && qwen_image_q8_int8_act_enabled()
        {
            let (_, _, xq_out, x_sa_out) = try_tanh_gated_add_ln_mod_4096_i8(
                x_mid,
                mlp_out,
                &step_mod.gate2,
                None,
                &step_mod.norm_out_scale,
                None,
                0,
                eps,
                false,
                false,
            )?
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "{ctx}: final tanh_gated_add_ln_mod_4096_i8 declined"
                ))
            })?;
            return prequant_3d(&self.proj_out, &xq_out, &x_sa_out, batch, seq_len, ctx);
        }
        let (_, norm_out_opt) = tanh_gated_add_ln_mod_21(
            x_mid,
            mlp_out,
            &step_mod.gate2,
            None,
            Some(&step_mod.norm_out_scale),
            None,
            0,
            eps,
            false,
        )?;
        let normed_out = norm_out_opt.ok_or_else(|| {
            Error::from_reason(format!("{ctx}: norm_out_scale did not produce norm"))
        })?;
        self.proj_out.forward(&normed_out)
    }

    /// Run a single cached denoising step on noisy target latents `[1, S_target, in_channels]`,
    /// reusing precomputed [`StepMod21`] and [`QwenImage21PrefixKvCache`].
    pub fn forward_step_cached(
        &self,
        target_latents: &MxArray,
        step_mod: &StepMod21,
        kv_cache: &QwenImage21PrefixKvCache,
    ) -> Result<MxArray> {
        let target_emb = self.project_image_latents(target_latents)?;
        self.forward_step_cached_emb(&target_emb, step_mod, kv_cache)
    }

    /// Run a single cached denoising step on pre-projected `target_emb = img_in(target_latents)`
    /// (`[1, S_target, inner_dim]`), allowing CFG conditional and unconditional passes to share
    /// both `img_in` and [`StepMod21`].
    pub fn forward_step_cached_emb(
        &self,
        target_emb: &MxArray,
        step_mod: &StepMod21,
        kv_cache: &QwenImage21PrefixKvCache,
    ) -> Result<MxArray> {
        let num_layers = self.blocks.len();
        if kv_cache.layers.len() != num_layers {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21Transformer::forward_step_cached_emb: kv_cache has {} layers, expected {num_layers}",
                    kv_cache.layers.len()
                ),
            ));
        }
        let shape = target_emb.shape()?;
        let inner_dim = i64::from(self.config.inner_dim());
        if shape.len() != 3 || shape[2] != inner_dim {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21Transformer::forward_step_cached_emb: expected [B, S_target, {inner_dim}], got {:?}",
                    shape.as_ref()
                ),
            ));
        }
        let (batch, seq_len) = (shape[0], shape[1]);
        let expected_seq = kv_cache.target_cos.shape_at(0)?;
        if seq_len != expected_seq {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21Transformer::forward_step_cached_emb: target_emb seq_len ({seq_len}) != kv_cache target_cos ({expected_seq})"
                ),
            ));
        }

        let mut x = self.cast_to_compute_dtype(target_emb)?;
        let head_dim = i64::from(self.config.attention_head_dim);
        let eps = self.config.eps as f32;
        let attn_scale = 1.0 / (head_dim as f64).sqrt();
        let has_prefix = kv_cache.prefix_len > 0;
        let sdpa_mode = resolve_cuda_dit_sdpa_mode(self.effective_force_non_nax());

        let use_mxfp8 = self.can_use_cuda_mxfp8_flow(batch, seq_len, self.compute_dtype);
        if use_mxfp8
            && let Some((_, mut xq, mut xs)) =
                try_ln_mod_4096_mxfp8(&x, &step_mod.scale1, None, 0, eps, false)?
        {
            for (layer_idx, block) in self.blocks.iter().enumerate() {
                let DiT21QkvProj::Fused(qkv_proj) = &block.qkv else {
                    unreachable!("supports_cuda_mxfp8_chain guarantees fused CudaMxfp8 QKV");
                };
                let (pre0_bf16, pre1_bf16) = if has_prefix {
                    let (ck, cv) = &kv_cache.layers[layer_idx];
                    if batch == 2 {
                        (Some((ck, cv)), Some((ck, cv)))
                    } else {
                        (Some((ck, cv)), None)
                    }
                } else {
                    (None, None)
                };
                let (pre0_sage, pre1_sage, layer_sdpa_mode) = if has_prefix {
                    let (sl, mutated) = kv_cache.lookup_cuda_sage_layer(layer_idx);
                    let mode = if mutated
                        && matches!(sdpa_mode, CudaDitSdpaMode::Sage1 | CudaDitSdpaMode::Sage2)
                    {
                        CudaDitSdpaMode::Bf16
                    } else {
                        sdpa_mode
                    };
                    if batch == 2 {
                        (sl, sl, mode)
                    } else {
                        (sl, None, mode)
                    }
                } else {
                    (None, None, sdpa_mode)
                };

                // 1. QKV GEMM directly from pre-quantized MXFP8 `(xq, xs)` -> `[B, S, 12288]`
                let qkv = mxfp8_prequant_3d(
                    qkv_proj,
                    &xq,
                    &xs,
                    batch,
                    seq_len,
                    "QwenImage21Transformer::mxfp8_qkv",
                )?;

                // 2. Split-KV FlashAttention / SageAttention2 with fused MXFP8 epilogue (`out_mode = 2`)
                let (xq_a, xs_a) = if let Some(pair) = run_cuda_split_kv_attn_quantized(
                    block,
                    &qkv,
                    &kv_cache.target_cos,
                    &kv_cache.target_sin,
                    pre0_bf16,
                    pre1_bf16,
                    pre0_sage,
                    pre1_sage,
                    attn_scale as f32,
                    layer_sdpa_mode,
                    2,
                )? {
                    pair
                } else {
                    let cached_kv_owned = if has_prefix {
                        let (ck, cv) = &kv_cache.layers[layer_idx];
                        if batch > 1 && ck.shape_at(0)? == 1 {
                            let ks = ck.shape()?;
                            let target = [batch, ks[1], ks[2], ks[3]];
                            Some((ck.broadcast_to(&target)?, cv.broadcast_to(&target)?))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let (cached_k, cached_v) = if !has_prefix {
                        (None, None)
                    } else if let Some((ck, cv)) = &cached_kv_owned {
                        (Some(ck), Some(cv))
                    } else {
                        let (ck, cv) = &kv_cache.layers[layer_idx];
                        (Some(ck), Some(cv))
                    };
                    let (q, k_full, v_full) = qkv_norm_rope_21(
                        &qkv,
                        block.norm_q.weight(),
                        block.norm_k.weight(),
                        &kv_cache.target_cos,
                        &kv_cache.target_sin,
                        cached_k,
                        cached_v,
                        block.num_heads,
                        block.eps,
                    )?;
                    let attn_bhsd =
                        scaled_dot_product_attention(&q, &k_full, &v_full, attn_scale, None)?;
                    try_bhsd_to_mxfp8(&attn_bhsd)?.ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::mxfp8: bhsd_to_mxfp8 declined SDPA output",
                        )
                    })?
                };

                // 3. `to_out` MXFP8 GEMM -> `[B, S, 4096]`
                let attn_out = mxfp8_prequant_3d(
                    &block.to_out,
                    &xq_a,
                    &xs_a,
                    batch,
                    seq_len,
                    "QwenImage21Transformer::mxfp8_to_out",
                )?;

                // 4. Fused tanh-gated residual add + LayerNorm + scale2 mod + MXFP8 quantize
                let (x_mid_opt, _, xq_m, xs_m) = try_tanh_gated_add_ln_mod_4096_mxfp8(
                    &x,
                    &attn_out,
                    &step_mod.gate1,
                    None,
                    &step_mod.scale2,
                    None,
                    0,
                    eps,
                    true,
                    false,
                )?
                .ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::mxfp8: tanh_gated_add_ln_mod_4096_mxfp8 declined",
                    )
                })?;
                let x_mid = x_mid_opt.ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::mxfp8: emit_h=true did not produce x_mid",
                    )
                })?;

                // 5. Concatenated Gate+Up MXFP8 GEMM -> fused SwiGLU->MXFP8 -> down_proj MXFP8 GEMM
                let (xq_sw, xs_sw) = block.forward_mxfp8_gate_up_swiglu(
                    &xq_m,
                    &xs_m,
                    batch,
                    seq_len,
                    "QwenImage21Transformer::mxfp8_mlp",
                )?;
                let mlp_out = mxfp8_prequant_3d(
                    &block.mlp_out,
                    &xq_sw,
                    &xs_sw,
                    batch,
                    seq_len,
                    "QwenImage21Transformer::mxfp8_mlp_out",
                )?;

                // 6. Fused post-MLP tanh-gated add + next norm (or final `norm_out` -> `proj_out`)
                if layer_idx + 1 < num_layers {
                    let (next_x_opt, _, next_xq, next_xs) = try_tanh_gated_add_ln_mod_4096_mxfp8(
                        &x_mid,
                        &mlp_out,
                        &step_mod.gate2,
                        None,
                        &step_mod.scale1,
                        None,
                        0,
                        eps,
                        true,
                        false,
                    )?
                    .ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::mxfp8: post-MLP tanh_gated_add_ln_mod_4096_mxfp8 declined",
                        )
                    })?;
                    x = next_x_opt.ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::mxfp8: emit_h=true did not produce next_x",
                        )
                    })?;
                    xq = next_xq;
                    xs = next_xs;

                    if (layer_idx + 1).is_multiple_of(EVAL_BLOCK_INTERVAL) {
                        MxArray::flush_single_stream_gpu_barrier_with_context(
                            &[&x, &xq, &xs],
                            "qwen_image_21_dit_step_mxfp8",
                        )?;
                    }
                } else {
                    return self.finish_mxfp8_final_proj_out(
                        &x_mid,
                        &mlp_out,
                        step_mod,
                        batch,
                        seq_len,
                        eps,
                        "QwenImage21Transformer::mxfp8_proj_out",
                    );
                }
            }
            unreachable!("num_layers > 0 exits on final block");
        }

        let use_i8 = self.can_use_nax_i8_flow(batch, seq_len, self.compute_dtype);
        let is_cuda_i8 = use_i8 && cuda_ops_available() && qwen_image_cuda_fast_enabled();
        if use_i8
            && let Some((_, mut xq, mut x_sa)) =
                try_ln_mod_4096_i8(&x, &step_mod.scale1, None, 0, eps, false)?
        {
            for (layer_idx, block) in self.blocks.iter().enumerate() {
                let DiT21QkvProj::Fused(qkv_proj) = &block.qkv else {
                    unreachable!("supports_i8_only guarantees fused SplashQ8/CudaQ8 QKV");
                };

                // 1. QKV GEMM directly from pre-quantized INT8 `(xq, x_sa)`
                let qkv = prequant_3d(
                    qkv_proj,
                    &xq,
                    &x_sa,
                    batch,
                    seq_len,
                    "QwenImage21Transformer::qkv",
                )?;

                // 2. Attention -> pre-quantized INT8 `(xq_a, x_sa_a)`
                let (xq_a, x_sa_a) = if is_cuda_i8 {
                    let (pre0_bf16, pre1_bf16) = if has_prefix {
                        let (ck, cv) = &kv_cache.layers[layer_idx];
                        if batch == 2 {
                            (Some((ck, cv)), Some((ck, cv)))
                        } else {
                            (Some((ck, cv)), None)
                        }
                    } else {
                        (None, None)
                    };
                    let (pre0_sage, pre1_sage, layer_sdpa_mode) = if has_prefix {
                        let (sl, mutated) = kv_cache.lookup_cuda_sage_layer(layer_idx);
                        let mode = if mutated
                            && matches!(sdpa_mode, CudaDitSdpaMode::Sage1 | CudaDitSdpaMode::Sage2)
                        {
                            CudaDitSdpaMode::Bf16
                        } else {
                            sdpa_mode
                        };
                        if batch == 2 {
                            (sl, sl, mode)
                        } else {
                            (sl, None, mode)
                        }
                    } else {
                        (None, None, sdpa_mode)
                    };
                    if let Some(pair) = run_cuda_split_kv_attn_quantized(
                        block,
                        &qkv,
                        &kv_cache.target_cos,
                        &kv_cache.target_sin,
                        pre0_bf16,
                        pre1_bf16,
                        pre0_sage,
                        pre1_sage,
                        attn_scale as f32,
                        layer_sdpa_mode,
                        1,
                    )? {
                        pair
                    } else {
                        let cached_kv_owned = if has_prefix {
                            let (ck, cv) = &kv_cache.layers[layer_idx];
                            if batch > 1 && ck.shape_at(0)? == 1 {
                                let ks = ck.shape()?;
                                let target = [batch, ks[1], ks[2], ks[3]];
                                Some((ck.broadcast_to(&target)?, cv.broadcast_to(&target)?))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        let (cached_k, cached_v) = if !has_prefix {
                            (None, None)
                        } else if let Some((ck, cv)) = &cached_kv_owned {
                            (Some(ck), Some(cv))
                        } else {
                            let (ck, cv) = &kv_cache.layers[layer_idx];
                            (Some(ck), Some(cv))
                        };
                        let (q, k_full, v_full) = qkv_norm_rope_21(
                            &qkv,
                            block.norm_q.weight(),
                            block.norm_k.weight(),
                            &kv_cache.target_cos,
                            &kv_cache.target_sin,
                            cached_k,
                            cached_v,
                            block.num_heads,
                            block.eps,
                        )?;
                        let attn_bhsd =
                            scaled_dot_product_attention(&q, &k_full, &v_full, attn_scale, None)?;
                        try_bhsd_to_i8(&attn_bhsd)?.ok_or_else(|| {
                            Error::from_reason(
                                "QwenImage21Transformer: bhsd_to_i8 declined SDPA output",
                            )
                        })?
                    }
                } else {
                    let cached_kv_owned = if has_prefix {
                        let (ck, cv) = &kv_cache.layers[layer_idx];
                        if batch > 1 && ck.shape_at(0)? == 1 {
                            let ks = ck.shape()?;
                            let target = [batch, ks[1], ks[2], ks[3]];
                            Some((ck.broadcast_to(&target)?, cv.broadcast_to(&target)?))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let (cached_k, cached_v) = if !has_prefix {
                        (None, None)
                    } else if let Some((ck, cv)) = &cached_kv_owned {
                        (Some(ck), Some(cv))
                    } else {
                        let (ck, cv) = &kv_cache.layers[layer_idx];
                        (Some(ck), Some(cv))
                    };
                    let (q, k_full, v_full) = qkv_norm_rope_21(
                        &qkv,
                        block.norm_q.weight(),
                        block.norm_k.weight(),
                        &kv_cache.target_cos,
                        &kv_cache.target_sin,
                        cached_k,
                        cached_v,
                        block.num_heads,
                        block.eps,
                    )?;
                    let attn_bhsd =
                        scaled_dot_product_attention(&q, &k_full, &v_full, attn_scale, None)?;
                    try_bhsd_to_i8(&attn_bhsd)?.ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer: bhsd_to_i8 declined SDPA output",
                        )
                    })?
                };

                // 3. `to_out` + tanh-gated residual add + LayerNorm + scale2 mod + INT8 quantize
                let (x_mid, xq_m, x_sa_m) = if is_cuda_i8 {
                    let x_mid = prequant_3d_gated_add(
                        &block.to_out,
                        &xq_a,
                        &x_sa_a,
                        &x,
                        &step_mod.gate1,
                        None,
                        0,
                        batch,
                        seq_len,
                        "QwenImage21Transformer::to_out",
                    )?;
                    let (_, xq_m, x_sa_m) =
                        try_ln_mod_4096_i8(&x_mid, &step_mod.scale2, None, 0, eps, false)?
                            .ok_or_else(|| {
                                Error::from_reason(
                                    "QwenImage21Transformer: ln_mod_4096_i8 declined",
                                )
                            })?;
                    (x_mid, xq_m, x_sa_m)
                } else {
                    let attn_out = prequant_3d(
                        &block.to_out,
                        &xq_a,
                        &x_sa_a,
                        batch,
                        seq_len,
                        "QwenImage21Transformer::to_out",
                    )?;
                    let (x_mid_opt, _, xq_m, x_sa_m) = try_tanh_gated_add_ln_mod_4096_i8(
                        &x,
                        &attn_out,
                        &step_mod.gate1,
                        None,
                        &step_mod.scale2,
                        None,
                        0,
                        eps,
                        true,
                        false,
                    )?
                    .ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer: tanh_gated_add_ln_mod_4096_i8 declined",
                        )
                    })?;
                    let x_mid = x_mid_opt.ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer: emit_h=true did not produce x_mid",
                        )
                    })?;
                    (x_mid, xq_m, x_sa_m)
                };

                // 4. SwiGLU MLP: fused gate+up -> direct INT8 -> mlp_out (zero 12288-wide BF16 intermediate)
                let (xq_sw, x_sa_sw) = block.forward_prequantized_gate_up_swiglu_i8out(
                    &xq_m,
                    &x_sa_m,
                    batch,
                    seq_len,
                    "QwenImage21Transformer::mlp",
                )?;

                // 5. Post-MLP `mlp_out` + tanh-gated add + next norm (or final `norm_out` -> `proj_out`)
                if is_cuda_i8 {
                    let next_x = prequant_3d_gated_add(
                        &block.mlp_out,
                        &xq_sw,
                        &x_sa_sw,
                        &x_mid,
                        &step_mod.gate2,
                        None,
                        0,
                        batch,
                        seq_len,
                        "QwenImage21Transformer::mlp_out",
                    )?;
                    if layer_idx + 1 < num_layers {
                        let (_, next_xq, next_x_sa) =
                            try_ln_mod_4096_i8(&next_x, &step_mod.scale1, None, 0, eps, false)?
                                .ok_or_else(|| {
                                    Error::from_reason(
                                        "QwenImage21Transformer: post-MLP ln_mod_4096_i8 declined",
                                    )
                                })?;
                        x = next_x;
                        xq = next_xq;
                        x_sa = next_x_sa;

                        if (layer_idx + 1).is_multiple_of(EVAL_BLOCK_INTERVAL) {
                            MxArray::flush_single_stream_gpu_barrier_with_context(
                                &[&x, &xq, &x_sa],
                                "qwen_image_21_dit_step_i8",
                            )?;
                        }
                    } else if self.proj_out.is_cuda_q8() {
                        let (_, xq_out, x_sa_out) = try_ln_mod_4096_i8(
                            &next_x,
                            &step_mod.norm_out_scale,
                            None,
                            0,
                            eps,
                            false,
                        )?
                        .ok_or_else(|| {
                            Error::from_reason(
                                "QwenImage21Transformer: final ln_mod_4096_i8 declined",
                            )
                        })?;
                        return prequant_3d(
                            &self.proj_out,
                            &xq_out,
                            &x_sa_out,
                            batch,
                            seq_len,
                            "QwenImage21Transformer::proj_out",
                        );
                    } else {
                        let normed_out =
                            ln_mod_21(&next_x, &step_mod.norm_out_scale, None, 0, eps)?;
                        return self.proj_out.forward(&normed_out);
                    }
                } else {
                    let mlp_out = prequant_3d(
                        &block.mlp_out,
                        &xq_sw,
                        &x_sa_sw,
                        batch,
                        seq_len,
                        "QwenImage21Transformer::mlp_out",
                    )?;
                    if layer_idx + 1 < num_layers {
                        let (next_x_opt, _, next_xq, next_x_sa) =
                            try_tanh_gated_add_ln_mod_4096_i8(
                                &x_mid,
                                &mlp_out,
                                &step_mod.gate2,
                                None,
                                &step_mod.scale1,
                                None,
                                0,
                                eps,
                                true,
                                false,
                            )?
                            .ok_or_else(|| {
                                Error::from_reason(
                                    "QwenImage21Transformer: post-MLP tanh_gated_add_ln_mod_4096_i8 declined",
                                )
                            })?;
                        x = next_x_opt.ok_or_else(|| {
                            Error::from_reason(
                                "QwenImage21Transformer: emit_h=true did not produce next_x",
                            )
                        })?;
                        xq = next_xq;
                        x_sa = next_x_sa;

                        if (layer_idx + 1).is_multiple_of(EVAL_BLOCK_INTERVAL) {
                            MxArray::flush_single_stream_gpu_barrier_with_context(
                                &[&x, &xq, &x_sa],
                                "qwen_image_21_dit_step_i8",
                            )?;
                        }
                    } else if self.proj_out.is_splash_q8() || self.proj_out.is_cuda_q8() {
                        let (_, _, xq_out, x_sa_out) = try_tanh_gated_add_ln_mod_4096_i8(
                            &x_mid,
                            &mlp_out,
                            &step_mod.gate2,
                            None,
                            &step_mod.norm_out_scale,
                            None,
                            0,
                            eps,
                            false,
                            false,
                        )?
                        .ok_or_else(|| {
                            Error::from_reason(
                                "QwenImage21Transformer: final tanh_gated_add_ln_mod_4096_i8 declined",
                            )
                        })?;
                        return prequant_3d(
                            &self.proj_out,
                            &xq_out,
                            &x_sa_out,
                            batch,
                            seq_len,
                            "QwenImage21Transformer::proj_out",
                        );
                    } else {
                        let (_, norm_out_opt) = tanh_gated_add_ln_mod_21(
                            &x_mid,
                            &mlp_out,
                            &step_mod.gate2,
                            None,
                            Some(&step_mod.norm_out_scale),
                            None,
                            0,
                            eps,
                            false,
                        )?;
                        let normed_out = norm_out_opt.ok_or_else(|| {
                            Error::from_reason(
                                "QwenImage21Transformer: norm_out_scale did not produce norm",
                            )
                        })?;
                        return self.proj_out.forward(&normed_out);
                    }
                }
            }
            unreachable!("num_layers > 0 exits on final block");
        }

        // Universal non-NAX / BF16 / general path (`SymQ8Simd`, `Quantized`, `Standard`, or `M <= 64`).
        let mut m = ln_mod_21(&x, &step_mod.scale1, None, 0, eps)?;

        for (layer_idx, block) in self.blocks.iter().enumerate() {
            let attn_bhsd = if cuda_ops_available()
                && sdpa_mode != CudaDitSdpaMode::Cudnn
                && self.compute_dtype == DType::BFloat16
                && head_dim == 128
                && batch <= 2
                && let DiT21QkvProj::Fused(qkv_proj) = &block.qkv
            {
                let qkv = qkv_proj.forward(&m)?;
                let (pre0_bf16, pre1_bf16) = if has_prefix {
                    let (ck, cv) = &kv_cache.layers[layer_idx];
                    if batch == 2 {
                        (Some((ck, cv)), Some((ck, cv)))
                    } else {
                        (Some((ck, cv)), None)
                    }
                } else {
                    (None, None)
                };
                if let Some(out) = try_cuda_split_kv_attn_bf16(
                    block,
                    &qkv,
                    &kv_cache.target_cos,
                    &kv_cache.target_sin,
                    pre0_bf16,
                    pre1_bf16,
                    attn_scale as f32,
                    sdpa_mode,
                )? {
                    out
                } else {
                    let cached_kv_owned = if has_prefix {
                        let (ck, cv) = &kv_cache.layers[layer_idx];
                        if batch > 1 && ck.shape_at(0)? == 1 {
                            let ks = ck.shape()?;
                            let target = [batch, ks[1], ks[2], ks[3]];
                            Some((ck.broadcast_to(&target)?, cv.broadcast_to(&target)?))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let (cached_k, cached_v) = if !has_prefix {
                        (None, None)
                    } else if let Some((ck, cv)) = &cached_kv_owned {
                        (Some(ck), Some(cv))
                    } else {
                        let (ck, cv) = &kv_cache.layers[layer_idx];
                        (Some(ck), Some(cv))
                    };
                    let (q, k_full, v_full) = qkv_norm_rope_21(
                        &qkv,
                        block.norm_q.weight(),
                        block.norm_k.weight(),
                        &kv_cache.target_cos,
                        &kv_cache.target_sin,
                        cached_k,
                        cached_v,
                        block.num_heads,
                        block.eps,
                    )?;
                    scaled_dot_product_attention(&q, &k_full, &v_full, attn_scale, None)?
                }
            } else {
                let cached_kv_owned = if has_prefix {
                    let (ck, cv) = &kv_cache.layers[layer_idx];
                    if batch > 1 && ck.shape_at(0)? == 1 {
                        let ks = ck.shape()?;
                        let target = [batch, ks[1], ks[2], ks[3]];
                        Some((ck.broadcast_to(&target)?, cv.broadcast_to(&target)?))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let (cached_k, cached_v) = if !has_prefix {
                    (None, None)
                } else if let Some((ck, cv)) = &cached_kv_owned {
                    (Some(ck), Some(cv))
                } else {
                    let (ck, cv) = &kv_cache.layers[layer_idx];
                    (Some(ck), Some(cv))
                };

                let (q, k_full, v_full) = block.project_qkv_norm_rope(
                    &m,
                    &kv_cache.target_cos,
                    &kv_cache.target_sin,
                    cached_k,
                    cached_v,
                )?;
                scaled_dot_product_attention(&q, &k_full, &v_full, attn_scale, None)?
            };
            let attn_flat = attn_bhsd
                .transpose(Some(&[0, 2, 1, 3]))?
                .reshape(&[batch, seq_len, inner_dim])?;
            let attn_out = block.to_out.forward(&attn_flat)?;

            let (x_mid_opt, m2_opt) = tanh_gated_add_ln_mod_21(
                &x,
                &attn_out,
                &step_mod.gate1,
                None,
                Some(&step_mod.scale2),
                None,
                0,
                eps,
                true,
            )?;
            let x_mid = x_mid_opt.ok_or_else(|| {
                Error::from_reason("QwenImage21Transformer: emit_h=true did not produce x_mid")
            })?;
            let m2 = m2_opt.ok_or_else(|| {
                Error::from_reason("QwenImage21Transformer: scale2 did not produce m2")
            })?;

            let mlp_out = block.forward_mlp(&m2)?;

            if layer_idx + 1 < num_layers {
                let (next_x_opt, next_m_opt) = tanh_gated_add_ln_mod_21(
                    &x_mid,
                    &mlp_out,
                    &step_mod.gate2,
                    None,
                    Some(&step_mod.scale1),
                    None,
                    0,
                    eps,
                    true,
                )?;
                x = next_x_opt.ok_or_else(|| {
                    Error::from_reason("QwenImage21Transformer: emit_h=true did not produce next_x")
                })?;
                m = next_m_opt.ok_or_else(|| {
                    Error::from_reason("QwenImage21Transformer: scale1 did not produce next_m")
                })?;

                if (layer_idx + 1).is_multiple_of(EVAL_BLOCK_INTERVAL) {
                    MxArray::flush_single_stream_gpu_barrier_with_context(
                        &[&x, &m],
                        "qwen_image_21_dit_step",
                    )?;
                }
            } else {
                let (_, norm_out_opt) = tanh_gated_add_ln_mod_21(
                    &x_mid,
                    &mlp_out,
                    &step_mod.gate2,
                    None,
                    Some(&step_mod.norm_out_scale),
                    None,
                    0,
                    eps,
                    false,
                )?;
                let normed_out = norm_out_opt.ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer: norm_out_scale did not produce norm",
                    )
                })?;
                return self.proj_out.forward(&normed_out);
            }
        }

        unreachable!("QwenImage21Transformer requires num_layers > 0")
    }

    /// Run conditional and unconditional cached CFG passes together in a single `B = 2` batch,
    /// reading all DiT weights from memory ONCE per step instead of twice, sharing block-0 QKV
    /// at `B = 1`, and splitting only around `qkv_norm_rope_21` + SDPA so arbitrary unequal
    /// `cond_kv.prefix_len != neg_kv.prefix_len` work with zero padding.
    ///
    /// Returns `(cond_pred [1, S_target, out_channels], neg_pred [1, S_target, out_channels])`.
    pub fn forward_cached_step_batched_cfg(
        &self,
        target_emb: &MxArray,
        step_mod: &StepMod21,
        cond_kv: &QwenImage21PrefixKvCache,
        neg_kv: &QwenImage21PrefixKvCache,
    ) -> Result<(MxArray, MxArray)> {
        let num_layers = self.blocks.len();
        if num_layers == 0 {
            return Err(Error::new(
                Status::InvalidArg,
                "QwenImage21Transformer::forward_cached_step_batched_cfg requires num_layers > 0",
            ));
        }
        if cond_kv.layers.len() != num_layers || neg_kv.layers.len() != num_layers {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21Transformer::forward_cached_step_batched_cfg: kv_cache layers ({}, {}) != {num_layers}",
                    cond_kv.layers.len(),
                    neg_kv.layers.len()
                ),
            ));
        }
        let shape = target_emb.shape()?;
        let inner_dim = i64::from(self.config.inner_dim());
        if shape.len() != 3 || shape[0] != 1 || shape[2] != inner_dim {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21Transformer::forward_cached_step_batched_cfg: expected target_emb [1, S_target, {inner_dim}], got {:?}",
                    shape.as_ref()
                ),
            ));
        }
        let seq_len = shape[1];
        if cond_kv.target_cos.shape_at(0)? != seq_len || neg_kv.target_cos.shape_at(0)? != seq_len {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21Transformer::forward_cached_step_batched_cfg: target_emb seq_len ({seq_len}) != kv_cache target_cos ({}, {})",
                    cond_kv.target_cos.shape_at(0)?,
                    neg_kv.target_cos.shape_at(0)?
                ),
            ));
        }

        // Guard extreme resolutions (> 32,768 tokens) where B=1 fits NAX INT8 (<= 65,536 rows)
        // but B=2 would exceed the INT8 prefill row limit, OR where doubling live per-block
        // activations for B=2 would exceed half of remaining MLX device memory headroom.
        let nax_row_overflow = (self.can_use_cuda_mxfp8_flow(1, seq_len, self.compute_dtype)
            && !self.can_use_cuda_mxfp8_flow(2, seq_len, self.compute_dtype))
            || (self.can_use_nax_i8_flow(1, seq_len, self.compute_dtype)
                && !self.can_use_nax_i8_flow(2, seq_len, self.compute_dtype));
        let elem_bytes = match self.compute_dtype {
            DType::Float32 => 4u64,
            _ => 2u64,
        };
        let fits_batched_memory = should_use_batched_cfg_step(
            seq_len,
            inner_dim,
            i64::from(self.config.mlp_hidden_dim()),
            elem_bytes,
            crate::array::memory::memory_limit_bytes(),
            crate::array::memory::active_memory_bytes(),
        );
        if nax_row_overflow || !fits_batched_memory {
            let cond = self.forward_step_cached_emb(target_emb, step_mod, cond_kv)?;
            let neg = self.forward_step_cached_emb(target_emb, step_mod, neg_kv)?;
            return Ok((cond, neg));
        }

        let x_single = self.cast_to_compute_dtype(target_emb)?;
        let head_dim = i64::from(self.config.attention_head_dim);
        let eps = self.config.eps as f32;
        let attn_scale = 1.0 / (head_dim as f64).sqrt();
        let cond_has_prefix = cond_kv.prefix_len > 0;
        let neg_has_prefix = neg_kv.prefix_len > 0;
        let sdpa_mode = resolve_cuda_dit_sdpa_mode(self.effective_force_non_nax());

        // Pre-stack `[2, S, head_dim/2]` RoPE tables ONCE before the 32-block loop for ragged B=2
        // CUDA Split-KV QKV-Norm-RoPE + FlashAttention / SageAttention2.
        let half_d = head_dim / 2;
        let rope_pair = if cuda_ops_available()
            && sdpa_mode != CudaDitSdpaMode::Cudnn
            && self.compute_dtype == DType::BFloat16
            && head_dim == 128
        {
            let cos_pair = MxArray::concatenate(
                &cond_kv.target_cos.reshape(&[1, seq_len, half_d])?,
                &neg_kv.target_cos.reshape(&[1, seq_len, half_d])?,
                0,
            )?;
            let sin_pair = MxArray::concatenate(
                &cond_kv.target_sin.reshape(&[1, seq_len, half_d])?,
                &neg_kv.target_sin.reshape(&[1, seq_len, half_d])?,
                0,
            )?;
            Some((cos_pair, sin_pair))
        } else {
            None
        };

        let use_mxfp8_b2 = self.can_use_cuda_mxfp8_flow(2, seq_len, self.compute_dtype);
        if use_mxfp8_b2 {
            let mut x = MxArray::concatenate(&x_single, &x_single, 0)?;
            let mut xq_next: Option<MxArray> = None;
            let mut xs_next: Option<MxArray> = None;

            for (layer_idx, block) in self.blocks.iter().enumerate() {
                let DiT21QkvProj::Fused(qkv_proj) = &block.qkv else {
                    unreachable!("supports_cuda_mxfp8_chain guarantees fused CudaMxfp8 QKV");
                };
                let cond_pre = if cond_has_prefix {
                    let (ck, cv) = &cond_kv.layers[layer_idx];
                    Some((ck, cv))
                } else {
                    None
                };
                let neg_pre = if neg_has_prefix {
                    let (ck, cv) = &neg_kv.layers[layer_idx];
                    Some((ck, cv))
                } else {
                    None
                };
                let (cond_sage, cond_mutated) = if cond_has_prefix {
                    cond_kv.lookup_cuda_sage_layer(layer_idx)
                } else {
                    (None, false)
                };
                let (neg_sage, neg_mutated) = if neg_has_prefix {
                    neg_kv.lookup_cuda_sage_layer(layer_idx)
                } else {
                    (None, false)
                };
                let layer_sdpa_mode = if (cond_mutated || neg_mutated)
                    && matches!(sdpa_mode, CudaDitSdpaMode::Sage1 | CudaDitSdpaMode::Sage2)
                {
                    CudaDitSdpaMode::Bf16
                } else {
                    sdpa_mode
                };

                // Block 0 shares identical `target_emb` & `step_mod.scale1`: compute QKV once at B=1.
                // Blocks 1.. run one B=2 MXFP8 QKV GEMM directly into `[2, S, 12288]`.
                let qkv_both = if layer_idx == 0 {
                    let (_, xq0, xs0) = try_ln_mod_4096_mxfp8(
                        &x_single,
                        &step_mod.scale1,
                        None,
                        0,
                        eps,
                        false,
                    )?
                    .ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::batched_cfg_mxfp8: ln_mod_4096_mxfp8 declined",
                        )
                    })?;
                    let qkv0 = mxfp8_prequant_3d(
                        qkv_proj,
                        &xq0,
                        &xs0,
                        1,
                        seq_len,
                        "QwenImage21Transformer::batched_cfg_mxfp8_qkv0",
                    )?;
                    MxArray::concatenate(&qkv0, &qkv0, 0)?
                } else {
                    let xq = xq_next.take().ok_or_else(|| {
                        Error::from_reason("QwenImage21Transformer::batched_cfg_mxfp8 missing xq")
                    })?;
                    let xs = xs_next.take().ok_or_else(|| {
                        Error::from_reason("QwenImage21Transformer::batched_cfg_mxfp8 missing xs")
                    })?;
                    mxfp8_prequant_3d(
                        qkv_proj,
                        &xq,
                        &xs,
                        2,
                        seq_len,
                        "QwenImage21Transformer::batched_cfg_mxfp8_qkv",
                    )?
                };

                let (xq_a, xs_a) = if let Some((cos_pair, sin_pair)) = &rope_pair
                    && let Some(pair) = run_cuda_split_kv_attn_quantized(
                        block,
                        &qkv_both,
                        cos_pair,
                        sin_pair,
                        cond_pre,
                        neg_pre,
                        cond_sage,
                        neg_sage,
                        attn_scale as f32,
                        layer_sdpa_mode,
                        2,
                    )? {
                    pair
                } else {
                    let qkv_c = qkv_both.slice_axis(0, 0, 1)?;
                    let qkv_n = qkv_both.slice_axis(0, 1, 2)?;
                    let (cond_ck, cond_cv) = match cond_pre {
                        Some((ck, cv)) => (Some(ck), Some(cv)),
                        None => (None, None),
                    };
                    let (neg_ck, neg_cv) = match neg_pre {
                        Some((ck, cv)) => (Some(ck), Some(cv)),
                        None => (None, None),
                    };
                    let (qc, kc, vc) = qkv_norm_rope_21(
                        &qkv_c,
                        block.norm_q.weight(),
                        block.norm_k.weight(),
                        &cond_kv.target_cos,
                        &cond_kv.target_sin,
                        cond_ck,
                        cond_cv,
                        block.num_heads,
                        block.eps,
                    )?;
                    let attn_c = scaled_dot_product_attention(&qc, &kc, &vc, attn_scale, None)?;
                    let (qn, kn, vn) = qkv_norm_rope_21(
                        &qkv_n,
                        block.norm_q.weight(),
                        block.norm_k.weight(),
                        &neg_kv.target_cos,
                        &neg_kv.target_sin,
                        neg_ck,
                        neg_cv,
                        block.num_heads,
                        block.eps,
                    )?;
                    let attn_n = scaled_dot_product_attention(&qn, &kn, &vn, attn_scale, None)?;
                    try_bhsd_pair_to_mxfp8(&attn_c, &attn_n)?.ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::batched_cfg_mxfp8: bhsd_pair_to_mxfp8 declined",
                        )
                    })?
                };

                let attn_out = mxfp8_prequant_3d(
                    &block.to_out,
                    &xq_a,
                    &xs_a,
                    2,
                    seq_len,
                    "QwenImage21Transformer::batched_cfg_mxfp8_to_out",
                )?;

                let (x_mid_opt, _, xq_m, xs_m) = try_tanh_gated_add_ln_mod_4096_mxfp8(
                    &x,
                    &attn_out,
                    &step_mod.gate1,
                    None,
                    &step_mod.scale2,
                    None,
                    0,
                    eps,
                    true,
                    false,
                )?
                .ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::batched_cfg_mxfp8: tanh_gated_add_ln_mod_4096_mxfp8 declined",
                    )
                })?;
                let x_mid = x_mid_opt.ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::batched_cfg_mxfp8: emit_h=true did not produce x_mid",
                    )
                })?;

                let (xq_sw, xs_sw) = block.forward_mxfp8_gate_up_swiglu(
                    &xq_m,
                    &xs_m,
                    2,
                    seq_len,
                    "QwenImage21Transformer::batched_cfg_mxfp8_mlp",
                )?;
                let mlp_out = mxfp8_prequant_3d(
                    &block.mlp_out,
                    &xq_sw,
                    &xs_sw,
                    2,
                    seq_len,
                    "QwenImage21Transformer::batched_cfg_mxfp8_mlp_out",
                )?;

                if layer_idx + 1 < num_layers {
                    let (next_x_opt, _, next_xq, next_xs) = try_tanh_gated_add_ln_mod_4096_mxfp8(
                        &x_mid,
                        &mlp_out,
                        &step_mod.gate2,
                        None,
                        &step_mod.scale1,
                        None,
                        0,
                        eps,
                        true,
                        false,
                    )?
                    .ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::batched_cfg_mxfp8: post-MLP tanh_gated_add_ln_mod_4096_mxfp8 declined",
                        )
                    })?;
                    x = next_x_opt.ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::batched_cfg_mxfp8: emit_h=true did not produce next_x",
                        )
                    })?;
                    if (layer_idx + 1).is_multiple_of(EVAL_BLOCK_INTERVAL) {
                        MxArray::flush_single_stream_gpu_barrier_with_context(
                            &[&x, &next_xq, &next_xs],
                            "qwen_image_21_dit_cfg_mxfp8",
                        )?;
                    }
                    xq_next = Some(next_xq);
                    xs_next = Some(next_xs);
                } else {
                    let out = self.finish_mxfp8_final_proj_out(
                        &x_mid,
                        &mlp_out,
                        step_mod,
                        2,
                        seq_len,
                        eps,
                        "QwenImage21Transformer::batched_cfg_mxfp8_proj_out",
                    )?;
                    return Ok((out.slice_axis(0, 0, 1)?, out.slice_axis(0, 1, 2)?));
                }
            }
            unreachable!("num_layers > 0 exits on final block");
        }

        let use_i8_b2 = self.can_use_nax_i8_flow(2, seq_len, self.compute_dtype);
        let is_cuda_i8 = use_i8_b2 && cuda_ops_available() && qwen_image_cuda_fast_enabled();
        if use_i8_b2 {
            let mut x = MxArray::concatenate(&x_single, &x_single, 0)?;
            let mut xq_next: Option<MxArray> = None;
            let mut x_sa_next: Option<MxArray> = None;

            for (layer_idx, block) in self.blocks.iter().enumerate() {
                let DiT21QkvProj::Fused(qkv_proj) = &block.qkv else {
                    unreachable!("supports_i8_only guarantees fused SplashQ8/CudaQ8 QKV");
                };
                let (cond_ck, cond_cv) = if cond_has_prefix {
                    let (ck, cv) = &cond_kv.layers[layer_idx];
                    (Some(ck), Some(cv))
                } else {
                    (None, None)
                };
                let (neg_ck, neg_cv) = if neg_has_prefix {
                    let (ck, cv) = &neg_kv.layers[layer_idx];
                    (Some(ck), Some(cv))
                } else {
                    (None, None)
                };

                // 1 + 2. QKV GEMM + Attention -> pre-quantized INT8 `(xq_a, x_sa_a)`
                let (xq_a, x_sa_a) = if is_cuda_i8 && let Some((cos_pair, sin_pair)) = &rope_pair {
                    let qkv_both = if layer_idx == 0 {
                        let qkv0 = if seq_len >= 33
                            && let Some((_, xq0, x_sa0)) = try_ln_mod_4096_i8(
                                &x_single,
                                &step_mod.scale1,
                                None,
                                0,
                                eps,
                                false,
                            )? {
                            prequant_3d(
                                qkv_proj,
                                &xq0,
                                &x_sa0,
                                1,
                                seq_len,
                                "QwenImage21Transformer::batched_cfg_qkv0",
                            )?
                        } else {
                            let m0 = ln_mod_21(&x_single, &step_mod.scale1, None, 0, eps)?;
                            qkv_proj.forward(&m0)?
                        };
                        MxArray::concatenate(&qkv0, &qkv0, 0)?
                    } else {
                        let xq = xq_next.take().ok_or_else(|| {
                            Error::from_reason("QwenImage21Transformer::batched_cfg missing xq")
                        })?;
                        let x_sa = x_sa_next.take().ok_or_else(|| {
                            Error::from_reason("QwenImage21Transformer::batched_cfg missing x_sa")
                        })?;
                        prequant_3d(
                            qkv_proj,
                            &xq,
                            &x_sa,
                            2,
                            seq_len,
                            "QwenImage21Transformer::batched_cfg_qkv",
                        )?
                    };
                    let cond_pre = match (cond_ck, cond_cv) {
                        (Some(ck), Some(cv)) => Some((ck, cv)),
                        _ => None,
                    };
                    let neg_pre = match (neg_ck, neg_cv) {
                        (Some(ck), Some(cv)) => Some((ck, cv)),
                        _ => None,
                    };
                    let (cond_sage, cond_mutated) = if cond_has_prefix {
                        cond_kv.lookup_cuda_sage_layer(layer_idx)
                    } else {
                        (None, false)
                    };
                    let (neg_sage, neg_mutated) = if neg_has_prefix {
                        neg_kv.lookup_cuda_sage_layer(layer_idx)
                    } else {
                        (None, false)
                    };
                    let layer_sdpa_mode = if (cond_mutated || neg_mutated)
                        && matches!(sdpa_mode, CudaDitSdpaMode::Sage1 | CudaDitSdpaMode::Sage2)
                    {
                        CudaDitSdpaMode::Bf16
                    } else {
                        sdpa_mode
                    };
                    if let Some(pair) = run_cuda_split_kv_attn_quantized(
                        block,
                        &qkv_both,
                        cos_pair,
                        sin_pair,
                        cond_pre,
                        neg_pre,
                        cond_sage,
                        neg_sage,
                        attn_scale as f32,
                        layer_sdpa_mode,
                        1,
                    )? {
                        pair
                    } else {
                        let qkv_c = qkv_both.slice_axis(0, 0, 1)?;
                        let qkv_n = qkv_both.slice_axis(0, 1, 2)?;
                        let (qc, kc, vc) = qkv_norm_rope_21(
                            &qkv_c,
                            block.norm_q.weight(),
                            block.norm_k.weight(),
                            &cond_kv.target_cos,
                            &cond_kv.target_sin,
                            cond_ck,
                            cond_cv,
                            block.num_heads,
                            block.eps,
                        )?;
                        let attn_c = scaled_dot_product_attention(&qc, &kc, &vc, attn_scale, None)?;
                        let (qn, kn, vn) = qkv_norm_rope_21(
                            &qkv_n,
                            block.norm_q.weight(),
                            block.norm_k.weight(),
                            &neg_kv.target_cos,
                            &neg_kv.target_sin,
                            neg_ck,
                            neg_cv,
                            block.num_heads,
                            block.eps,
                        )?;
                        let attn_n = scaled_dot_product_attention(&qn, &kn, &vn, attn_scale, None)?;
                        try_bhsd_pair_to_i8(&attn_c, &attn_n)?.ok_or_else(|| {
                            Error::from_reason(
                                "QwenImage21Transformer::batched_cfg: bhsd_pair_to_i8 declined SDPA outputs",
                            )
                        })?
                    }
                } else {
                    // Metal 4 NAX or CUDA cuDNN fallback path: unchanged split QKV-Norm-RoPE + SDPA + pair quant.
                    let (qkv_c, qkv_n) = if layer_idx == 0 {
                        let min_i8_rows = if cuda_ops_available() { 33 } else { 65 };
                        let qkv0 = if seq_len >= min_i8_rows
                            && let Some((_, xq0, x_sa0)) = try_ln_mod_4096_i8(
                                &x_single,
                                &step_mod.scale1,
                                None,
                                0,
                                eps,
                                false,
                            )? {
                            prequant_3d(
                                qkv_proj,
                                &xq0,
                                &x_sa0,
                                1,
                                seq_len,
                                "QwenImage21Transformer::batched_cfg_qkv0",
                            )?
                        } else {
                            let m0 = ln_mod_21(&x_single, &step_mod.scale1, None, 0, eps)?;
                            qkv_proj.forward(&m0)?
                        };
                        (qkv0.clone(), qkv0)
                    } else {
                        let xq = xq_next.take().ok_or_else(|| {
                            Error::from_reason("QwenImage21Transformer::batched_cfg missing xq")
                        })?;
                        let x_sa = x_sa_next.take().ok_or_else(|| {
                            Error::from_reason("QwenImage21Transformer::batched_cfg missing x_sa")
                        })?;
                        let qkv_both = prequant_3d(
                            qkv_proj,
                            &xq,
                            &x_sa,
                            2,
                            seq_len,
                            "QwenImage21Transformer::batched_cfg_qkv",
                        )?;
                        (qkv_both.slice_axis(0, 0, 1)?, qkv_both.slice_axis(0, 1, 2)?)
                    };

                    let (qc, kc, vc) = qkv_norm_rope_21(
                        &qkv_c,
                        block.norm_q.weight(),
                        block.norm_k.weight(),
                        &cond_kv.target_cos,
                        &cond_kv.target_sin,
                        cond_ck,
                        cond_cv,
                        block.num_heads,
                        block.eps,
                    )?;
                    let attn_c = scaled_dot_product_attention(&qc, &kc, &vc, attn_scale, None)?;

                    let (qn, kn, vn) = qkv_norm_rope_21(
                        &qkv_n,
                        block.norm_q.weight(),
                        block.norm_k.weight(),
                        &neg_kv.target_cos,
                        &neg_kv.target_sin,
                        neg_ck,
                        neg_cv,
                        block.num_heads,
                        block.eps,
                    )?;
                    let attn_n = scaled_dot_product_attention(&qn, &kn, &vn, attn_scale, None)?;

                    // Zero-copy pair quantization directly from both BSHD/BHSD SDPA outputs into B=2 INT8.
                    try_bhsd_pair_to_i8(&attn_c, &attn_n)?.ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::batched_cfg: bhsd_pair_to_i8 declined SDPA outputs",
                        )
                    })?
                };

                // 3. `to_out` + tanh-gated residual add + LayerNorm + scale2 mod + INT8 quantize
                let (x_mid, xq_m, x_sa_m) = if is_cuda_i8 {
                    let x_mid = prequant_3d_gated_add(
                        &block.to_out,
                        &xq_a,
                        &x_sa_a,
                        &x,
                        &step_mod.gate1,
                        None,
                        0,
                        2,
                        seq_len,
                        "QwenImage21Transformer::batched_cfg_to_out",
                    )?;
                    let (_, xq_m, x_sa_m) =
                        try_ln_mod_4096_i8(&x_mid, &step_mod.scale2, None, 0, eps, false)?
                            .ok_or_else(|| {
                                Error::from_reason(
                                    "QwenImage21Transformer::batched_cfg: ln_mod_4096_i8 declined",
                                )
                            })?;
                    (x_mid, xq_m, x_sa_m)
                } else {
                    let attn_out = prequant_3d(
                        &block.to_out,
                        &xq_a,
                        &x_sa_a,
                        2,
                        seq_len,
                        "QwenImage21Transformer::batched_cfg_to_out",
                    )?;
                    let (x_mid_opt, _, xq_m, x_sa_m) = try_tanh_gated_add_ln_mod_4096_i8(
                        &x,
                        &attn_out,
                        &step_mod.gate1,
                        None,
                        &step_mod.scale2,
                        None,
                        0,
                        eps,
                        true,
                        false,
                    )?
                    .ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::batched_cfg: tanh_gated_add_ln_mod_4096_i8 declined",
                        )
                    })?;
                    let x_mid = x_mid_opt.ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::batched_cfg: emit_h=true did not produce x_mid",
                        )
                    })?;
                    (x_mid, xq_m, x_sa_m)
                };

                // 4. Fused Gate+Up SwiGLU -> INT8
                let (xq_sw, x_sa_sw) = block.forward_prequantized_gate_up_swiglu_i8out(
                    &xq_m,
                    &x_sa_m,
                    2,
                    seq_len,
                    "QwenImage21Transformer::batched_cfg_mlp",
                )?;

                // 5. Post-MLP `mlp_out` + tanh-gated add + next norm / final `proj_out`
                if is_cuda_i8 {
                    let next_x = prequant_3d_gated_add(
                        &block.mlp_out,
                        &xq_sw,
                        &x_sa_sw,
                        &x_mid,
                        &step_mod.gate2,
                        None,
                        0,
                        2,
                        seq_len,
                        "QwenImage21Transformer::batched_cfg_mlp_out",
                    )?;
                    if layer_idx + 1 < num_layers {
                        let (_, next_xq, next_x_sa) =
                            try_ln_mod_4096_i8(&next_x, &step_mod.scale1, None, 0, eps, false)?
                                .ok_or_else(|| {
                                    Error::from_reason(
                                        "QwenImage21Transformer::batched_cfg: post-MLP ln_mod_4096_i8 declined",
                                    )
                                })?;
                        x = next_x;
                        if (layer_idx + 1).is_multiple_of(EVAL_BLOCK_INTERVAL) {
                            MxArray::flush_single_stream_gpu_barrier_with_context(
                                &[&x, &next_xq, &next_x_sa],
                                "qwen_image_21_dit_cfg_i8",
                            )?;
                        }
                        xq_next = Some(next_xq);
                        x_sa_next = Some(next_x_sa);
                    } else {
                        let out = if self.proj_out.is_cuda_q8() {
                            let (_, xq_out, x_sa_out) = try_ln_mod_4096_i8(
                                &next_x,
                                &step_mod.norm_out_scale,
                                None,
                                0,
                                eps,
                                false,
                            )?
                            .ok_or_else(|| {
                                Error::from_reason(
                                    "QwenImage21Transformer::batched_cfg: final ln_mod_4096_i8 declined",
                                )
                            })?;
                            prequant_3d(
                                &self.proj_out,
                                &xq_out,
                                &x_sa_out,
                                2,
                                seq_len,
                                "QwenImage21Transformer::batched_cfg_proj_out",
                            )?
                        } else {
                            let normed_out =
                                ln_mod_21(&next_x, &step_mod.norm_out_scale, None, 0, eps)?;
                            self.proj_out.forward(&normed_out)?
                        };
                        return Ok((out.slice_axis(0, 0, 1)?, out.slice_axis(0, 1, 2)?));
                    }
                } else {
                    let mlp_out = prequant_3d(
                        &block.mlp_out,
                        &xq_sw,
                        &x_sa_sw,
                        2,
                        seq_len,
                        "QwenImage21Transformer::batched_cfg_mlp_out",
                    )?;

                    if layer_idx + 1 < num_layers {
                        let (next_x_opt, _, next_xq, next_x_sa) =
                            try_tanh_gated_add_ln_mod_4096_i8(
                                &x_mid,
                                &mlp_out,
                                &step_mod.gate2,
                                None,
                                &step_mod.scale1,
                                None,
                                0,
                                eps,
                                true,
                                false,
                            )?
                            .ok_or_else(|| {
                                Error::from_reason(
                                    "QwenImage21Transformer::batched_cfg: post-MLP tanh_gated_add_ln_mod_4096_i8 declined",
                                )
                            })?;
                        x = next_x_opt.ok_or_else(|| {
                            Error::from_reason(
                                "QwenImage21Transformer::batched_cfg: emit_h=true did not produce next_x",
                            )
                        })?;
                        if (layer_idx + 1).is_multiple_of(EVAL_BLOCK_INTERVAL) {
                            MxArray::flush_single_stream_gpu_barrier_with_context(
                                &[&x, &next_xq, &next_x_sa],
                                "qwen_image_21_dit_cfg_i8",
                            )?;
                        }
                        xq_next = Some(next_xq);
                        x_sa_next = Some(next_x_sa);
                    } else {
                        let out = if self.proj_out.is_splash_q8() || self.proj_out.is_cuda_q8() {
                            let (_, _, xq_out, x_sa_out) = try_tanh_gated_add_ln_mod_4096_i8(
                                &x_mid,
                                &mlp_out,
                                &step_mod.gate2,
                                None,
                                &step_mod.norm_out_scale,
                                None,
                                0,
                                eps,
                                false,
                                false,
                            )?
                            .ok_or_else(|| {
                                Error::from_reason(
                                    "QwenImage21Transformer::batched_cfg: final tanh_gated_add_ln_mod_4096_i8 declined",
                                )
                            })?;
                            prequant_3d(
                                &self.proj_out,
                                &xq_out,
                                &x_sa_out,
                                2,
                                seq_len,
                                "QwenImage21Transformer::batched_cfg_proj_out",
                            )?
                        } else {
                            let (_, norm_out_opt) = tanh_gated_add_ln_mod_21(
                                &x_mid,
                                &mlp_out,
                                &step_mod.gate2,
                                None,
                                Some(&step_mod.norm_out_scale),
                                None,
                                0,
                                eps,
                                false,
                            )?;
                            let normed_out = norm_out_opt.ok_or_else(|| {
                                Error::from_reason(
                                    "QwenImage21Transformer::batched_cfg: norm_out_scale did not produce norm",
                                )
                            })?;
                            self.proj_out.forward(&normed_out)?
                        };
                        return Ok((out.slice_axis(0, 0, 1)?, out.slice_axis(0, 1, 2)?));
                    }
                }
            }
            unreachable!("num_layers > 0 exits on final block");
        }

        // Universal non-NAX / BF16 / SymQ8Simd batched B=2 CFG path.
        let mut x = MxArray::concatenate(&x_single, &x_single, 0)?;
        let mut m_next: Option<MxArray> = None;

        for (layer_idx, block) in self.blocks.iter().enumerate() {
            let (cond_ck, cond_cv) = if cond_has_prefix {
                let (ck, cv) = &cond_kv.layers[layer_idx];
                (Some(ck), Some(cv))
            } else {
                (None, None)
            };
            let (neg_ck, neg_cv) = if neg_has_prefix {
                let (ck, cv) = &neg_kv.layers[layer_idx];
                (Some(ck), Some(cv))
            } else {
                (None, None)
            };

            // On CUDA with fused QKV and Split-KV BF16 FlashAttention-2 enabled, run ONE ragged
            // B=2 QKV-Norm-RoPE + Split-KV BF16 SDPA (zero prefix KV copy, exact BF16).
            let attn_flat = if let Some((cos_pair, sin_pair)) = &rope_pair
                && let DiT21QkvProj::Fused(qkv_proj) = &block.qkv
            {
                let qkv_both = if layer_idx == 0 {
                    let m0 = ln_mod_21(&x_single, &step_mod.scale1, None, 0, eps)?;
                    let qkv0 = qkv_proj.forward(&m0)?;
                    MxArray::concatenate(&qkv0, &qkv0, 0)?
                } else {
                    let m = m_next.take().ok_or_else(|| {
                        Error::from_reason("QwenImage21Transformer::batched_cfg missing m")
                    })?;
                    qkv_proj.forward(&m)?
                };
                let cond_pre = match (cond_ck, cond_cv) {
                    (Some(ck), Some(cv)) => Some((ck, cv)),
                    _ => None,
                };
                let neg_pre = match (neg_ck, neg_cv) {
                    (Some(ck), Some(cv)) => Some((ck, cv)),
                    _ => None,
                };
                if let Some(attn_bhsd) = try_cuda_split_kv_attn_bf16(
                    block,
                    &qkv_both,
                    cos_pair,
                    sin_pair,
                    cond_pre,
                    neg_pre,
                    attn_scale as f32,
                    sdpa_mode,
                )? {
                    attn_bhsd
                        .transpose(Some(&[0, 2, 1, 3]))?
                        .reshape(&[2, seq_len, inner_dim])?
                } else {
                    let qkv_c = qkv_both.slice_axis(0, 0, 1)?;
                    let qkv_n = qkv_both.slice_axis(0, 1, 2)?;
                    let (qc, kc, vc) = qkv_norm_rope_21(
                        &qkv_c,
                        block.norm_q.weight(),
                        block.norm_k.weight(),
                        &cond_kv.target_cos,
                        &cond_kv.target_sin,
                        cond_ck,
                        cond_cv,
                        block.num_heads,
                        block.eps,
                    )?;
                    let (qn, kn, vn) = qkv_norm_rope_21(
                        &qkv_n,
                        block.norm_q.weight(),
                        block.norm_k.weight(),
                        &neg_kv.target_cos,
                        &neg_kv.target_sin,
                        neg_ck,
                        neg_cv,
                        block.num_heads,
                        block.eps,
                    )?;
                    let attn_c = scaled_dot_product_attention(&qc, &kc, &vc, attn_scale, None)?
                        .transpose(Some(&[0, 2, 1, 3]))?
                        .reshape(&[1, seq_len, inner_dim])?;
                    let attn_n = scaled_dot_product_attention(&qn, &kn, &vn, attn_scale, None)?
                        .transpose(Some(&[0, 2, 1, 3]))?
                        .reshape(&[1, seq_len, inner_dim])?;
                    MxArray::concatenate(&attn_c, &attn_n, 0)?
                }
            } else {
                let ((qc, kc, vc), (qn, kn, vn)) = if layer_idx == 0 {
                    let m0 = ln_mod_21(&x_single, &step_mod.scale1, None, 0, eps)?;
                    match &block.qkv {
                        DiT21QkvProj::Fused(qkv_proj) => {
                            let qkv0 = qkv_proj.forward(&m0)?;
                            let c = qkv_norm_rope_21(
                                &qkv0,
                                block.norm_q.weight(),
                                block.norm_k.weight(),
                                &cond_kv.target_cos,
                                &cond_kv.target_sin,
                                cond_ck,
                                cond_cv,
                                block.num_heads,
                                block.eps,
                            )?;
                            let n = qkv_norm_rope_21(
                                &qkv0,
                                block.norm_q.weight(),
                                block.norm_k.weight(),
                                &neg_kv.target_cos,
                                &neg_kv.target_sin,
                                neg_ck,
                                neg_cv,
                                block.num_heads,
                                block.eps,
                            )?;
                            (c, n)
                        }
                        DiT21QkvProj::Split { q, k, v } => {
                            let q0 = q.forward(&m0)?;
                            let k0 = k.forward(&m0)?;
                            let v0 = v.forward(&m0)?;
                            let c = split_qkv_norm_rope_21(
                                &q0,
                                &k0,
                                &v0,
                                &block.norm_q,
                                &block.norm_k,
                                &cond_kv.target_cos,
                                &cond_kv.target_sin,
                                cond_ck,
                                cond_cv,
                                block.num_heads,
                                block.head_dim,
                            )?;
                            let n = split_qkv_norm_rope_21(
                                &q0,
                                &k0,
                                &v0,
                                &block.norm_q,
                                &block.norm_k,
                                &neg_kv.target_cos,
                                &neg_kv.target_sin,
                                neg_ck,
                                neg_cv,
                                block.num_heads,
                                block.head_dim,
                            )?;
                            (c, n)
                        }
                    }
                } else {
                    let m = m_next.take().ok_or_else(|| {
                        Error::from_reason("QwenImage21Transformer::batched_cfg missing m")
                    })?;
                    match &block.qkv {
                        DiT21QkvProj::Fused(qkv_proj) => {
                            let qkv_both = qkv_proj.forward(&m)?;
                            let qkv_c = qkv_both.slice_axis(0, 0, 1)?;
                            let qkv_n = qkv_both.slice_axis(0, 1, 2)?;
                            let c = qkv_norm_rope_21(
                                &qkv_c,
                                block.norm_q.weight(),
                                block.norm_k.weight(),
                                &cond_kv.target_cos,
                                &cond_kv.target_sin,
                                cond_ck,
                                cond_cv,
                                block.num_heads,
                                block.eps,
                            )?;
                            let n = qkv_norm_rope_21(
                                &qkv_n,
                                block.norm_q.weight(),
                                block.norm_k.weight(),
                                &neg_kv.target_cos,
                                &neg_kv.target_sin,
                                neg_ck,
                                neg_cv,
                                block.num_heads,
                                block.eps,
                            )?;
                            (c, n)
                        }
                        DiT21QkvProj::Split { q, k, v } => {
                            let q_all = q.forward(&m)?;
                            let k_all = k.forward(&m)?;
                            let v_all = v.forward(&m)?;
                            let c = split_qkv_norm_rope_21(
                                &q_all.slice_axis(0, 0, 1)?,
                                &k_all.slice_axis(0, 0, 1)?,
                                &v_all.slice_axis(0, 0, 1)?,
                                &block.norm_q,
                                &block.norm_k,
                                &cond_kv.target_cos,
                                &cond_kv.target_sin,
                                cond_ck,
                                cond_cv,
                                block.num_heads,
                                block.head_dim,
                            )?;
                            let n = split_qkv_norm_rope_21(
                                &q_all.slice_axis(0, 1, 2)?,
                                &k_all.slice_axis(0, 1, 2)?,
                                &v_all.slice_axis(0, 1, 2)?,
                                &block.norm_q,
                                &block.norm_k,
                                &neg_kv.target_cos,
                                &neg_kv.target_sin,
                                neg_ck,
                                neg_cv,
                                block.num_heads,
                                block.head_dim,
                            )?;
                            (c, n)
                        }
                    }
                };

                let attn_c = scaled_dot_product_attention(&qc, &kc, &vc, attn_scale, None)?
                    .transpose(Some(&[0, 2, 1, 3]))?
                    .reshape(&[1, seq_len, inner_dim])?;
                let attn_n = scaled_dot_product_attention(&qn, &kn, &vn, attn_scale, None)?
                    .transpose(Some(&[0, 2, 1, 3]))?
                    .reshape(&[1, seq_len, inner_dim])?;
                MxArray::concatenate(&attn_c, &attn_n, 0)?
            };
            let attn_out = block.to_out.forward(&attn_flat)?;

            let (x_mid_opt, m2_opt) = tanh_gated_add_ln_mod_21(
                &x,
                &attn_out,
                &step_mod.gate1,
                None,
                Some(&step_mod.scale2),
                None,
                0,
                eps,
                true,
            )?;
            let x_mid = x_mid_opt.ok_or_else(|| {
                Error::from_reason(
                    "QwenImage21Transformer::batched_cfg: emit_h=true did not produce x_mid",
                )
            })?;
            let m2 = m2_opt.ok_or_else(|| {
                Error::from_reason("QwenImage21Transformer::batched_cfg: scale2 did not produce m2")
            })?;

            let mlp_out = block.forward_mlp(&m2)?;

            if layer_idx + 1 < num_layers {
                let (next_x_opt, next_m_opt) = tanh_gated_add_ln_mod_21(
                    &x_mid,
                    &mlp_out,
                    &step_mod.gate2,
                    None,
                    Some(&step_mod.scale1),
                    None,
                    0,
                    eps,
                    true,
                )?;
                x = next_x_opt.ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::batched_cfg: emit_h=true did not produce next_x",
                    )
                })?;
                let next_m = next_m_opt.ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::batched_cfg: scale1 did not produce next_m",
                    )
                })?;

                if (layer_idx + 1).is_multiple_of(EVAL_BLOCK_INTERVAL) {
                    MxArray::flush_single_stream_gpu_barrier_with_context(
                        &[&x, &next_m],
                        "qwen_image_21_dit_cfg",
                    )?;
                }
                m_next = Some(next_m);
            } else {
                let (_, norm_out_opt) = tanh_gated_add_ln_mod_21(
                    &x_mid,
                    &mlp_out,
                    &step_mod.gate2,
                    None,
                    Some(&step_mod.norm_out_scale),
                    None,
                    0,
                    eps,
                    false,
                )?;
                let normed_out = norm_out_opt.ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::batched_cfg: norm_out_scale did not produce norm",
                    )
                })?;
                let out = self.proj_out.forward(&normed_out)?;
                return Ok((out.slice_axis(0, 0, 1)?, out.slice_axis(0, 1, 2)?));
            }
        }

        unreachable!("QwenImage21Transformer requires num_layers > 0")
    }

    /// Prepare step-invariant context for uncached joint denoising (`causal_condition == false`),
    /// hoisting 3D RoPE tables, projected prefix hidden states, `t = 0.0` modulation, and
    /// block-causal segment masks ONCE out of the denoising loop.
    pub fn prepare_uncached_context(
        &self,
        encoder_hidden_states: &MxArray,
        ref_latents: Option<&MxArray>,
        img_shapes: &[(usize, usize)],
        img_mask_vlm: &[bool],
    ) -> Result<PreparedUncachedContext21> {
        let rope = self.pos_embed.forward(img_shapes, img_mask_vlm)?;
        let (prefix_hidden, segments, prefix_len, target_tokens) = self
            .build_prefix_hidden_and_segments(
                encoder_hidden_states,
                ref_latents,
                img_shapes,
                img_mask_vlm,
            )?;

        if prefix_len != rope.prefix_len || target_tokens != rope.target_len {
            return Err(Error::from_reason(format!(
                "QwenImage21Transformer::prepare_uncached_context: layout mismatch (prefix={prefix_len}/{}, target={target_tokens}/{})",
                rope.prefix_len, rope.target_len
            )));
        }

        let mod_0 = if self.config.causal_condition && prefix_len > 0 {
            Some(self.prepare_step_modulation(0.0)?)
        } else {
            None
        };
        let seg_masks = precompute_segment_masks(&segments, self.compute_dtype)?;

        Ok(PreparedUncachedContext21 {
            rope_joint_cos: rope.joint_cos,
            rope_joint_sin: rope.joint_sin,
            prefix_hidden,
            segments,
            seg_masks,
            mod_0,
            prefix_len,
            target_tokens,
        })
    }

    /// Run a single uncached joint denoising step reusing precomputed [`StepMod21`] and
    /// [`PreparedUncachedContext21`] on raw `target_latents` `[1, S_target, in_channels]`.
    pub fn forward_joint_uncached_prepared(
        &self,
        target_latents: &MxArray,
        step_mod: &StepMod21,
        ctx: &PreparedUncachedContext21,
    ) -> Result<MxArray> {
        let target_shape = target_latents.shape()?;
        if target_shape.len() != 3
            || target_shape[0] != 1
            || target_shape[1] as usize != ctx.target_tokens
            || target_shape[2] != i64::from(self.config.in_channels)
        {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21Transformer::forward_joint_uncached_prepared: expected target_latents [1, {}, {}], got {:?}",
                    ctx.target_tokens,
                    self.config.in_channels,
                    target_shape.as_ref()
                ),
            ));
        }
        let target_emb = self.project_image_latents(target_latents)?;
        self.forward_joint_uncached_prepared_emb(&target_emb, step_mod, ctx)
    }

    /// Run a single uncached joint denoising step reusing pre-projected `target_emb = img_in(latents)`,
    /// [`StepMod21`], and [`PreparedUncachedContext21`].
    ///
    /// Uses the Metal 4 NAX INT8-only activation flow when available and slices the final block
    /// (`num_layers - 1`) to target tokens right before SDPA (avoiding wasted prefix attention,
    /// `to_out`, norms, and MLP work on discarded prefix tokens).
    pub fn forward_joint_uncached_prepared_emb(
        &self,
        target_emb: &MxArray,
        step_mod: &StepMod21,
        ctx: &PreparedUncachedContext21,
    ) -> Result<MxArray> {
        let inner_dim = i64::from(self.config.inner_dim());
        let emb_shape = target_emb.shape()?;
        if emb_shape.len() != 3
            || emb_shape[0] != 1
            || emb_shape[1] as usize != ctx.target_tokens
            || emb_shape[2] != inner_dim
        {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21Transformer::forward_joint_uncached_prepared_emb: expected target_emb [1, {}, {inner_dim}], got {:?}",
                    ctx.target_tokens,
                    emb_shape.as_ref()
                ),
            ));
        }

        let target_emb_cast = self.cast_to_compute_dtype(target_emb)?;
        let mut x = match &ctx.prefix_hidden {
            Some(prefix_hidden) => MxArray::concatenate(prefix_hidden, &target_emb_cast, 1)?,
            None => target_emb_cast,
        };

        let prefix_len = ctx.prefix_len;
        let prefix_len_i64 = prefix_len as i64;
        let target_tokens_i64 = ctx.target_tokens as i64;
        let total_len = prefix_len_i64 + target_tokens_i64;
        let head_dim = i64::from(self.config.attention_head_dim);
        let eps = self.config.eps as f32;
        let attn_scale = 1.0 / (head_dim as f64).sqrt();
        let num_layers = self.blocks.len();

        let mod_0 = ctx.mod_0.as_ref();
        let use_mxfp8 = self.can_use_cuda_mxfp8_flow(1, total_len, self.compute_dtype);
        if use_mxfp8
            && let Some((_, mut xq, mut xs)) = try_ln_mod_4096_mxfp8(
                &x,
                &step_mod.scale1,
                mod_0.map(|m0| &m0.scale1),
                prefix_len_i64,
                eps,
                false,
            )?
        {
            for (layer_idx, block) in self.blocks.iter().enumerate() {
                let DiT21QkvProj::Fused(qkv_proj) = &block.qkv else {
                    unreachable!("supports_cuda_mxfp8_chain guarantees fused CudaMxfp8 QKV");
                };
                let qkv = mxfp8_prequant_3d(
                    qkv_proj,
                    &xq,
                    &xs,
                    1,
                    total_len,
                    "QwenImage21Transformer::joint_mxfp8_qkv",
                )?;
                let (q, k, v) = qkv_norm_rope_21(
                    &qkv,
                    block.norm_q.weight(),
                    block.norm_k.weight(),
                    &ctx.rope_joint_cos,
                    &ctx.rope_joint_sin,
                    None,
                    None,
                    block.num_heads,
                    block.eps,
                )?;

                if layer_idx + 1 < num_layers {
                    let attn_bhsd = run_segmented_block_causal_sdpa(
                        &q,
                        &k,
                        &v,
                        &ctx.segments,
                        &ctx.seg_masks,
                        attn_scale,
                        true,
                    )?;
                    let (xq_a, xs_a) = try_bhsd_to_mxfp8(&attn_bhsd)?.ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::joint_mxfp8: bhsd_to_mxfp8 declined SDPA output",
                        )
                    })?;
                    let attn_out = mxfp8_prequant_3d(
                        &block.to_out,
                        &xq_a,
                        &xs_a,
                        1,
                        total_len,
                        "QwenImage21Transformer::joint_mxfp8_to_out",
                    )?;
                    let (x_mid_opt, _, xq_m, xs_m) = try_tanh_gated_add_ln_mod_4096_mxfp8(
                        &x,
                        &attn_out,
                        &step_mod.gate1,
                        mod_0.map(|m0| &m0.gate1),
                        &step_mod.scale2,
                        mod_0.map(|m0| &m0.scale2),
                        prefix_len_i64,
                        eps,
                        true,
                        false,
                    )?
                    .ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::joint_mxfp8: tanh_gated_add_ln_mod_4096_mxfp8 declined",
                        )
                    })?;
                    let x_mid = x_mid_opt.ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::joint_mxfp8: emit_h=true did not produce x_mid",
                        )
                    })?;
                    let (xq_sw, xs_sw) = block.forward_mxfp8_gate_up_swiglu(
                        &xq_m,
                        &xs_m,
                        1,
                        total_len,
                        "QwenImage21Transformer::joint_mxfp8_mlp",
                    )?;
                    let mlp_out = mxfp8_prequant_3d(
                        &block.mlp_out,
                        &xq_sw,
                        &xs_sw,
                        1,
                        total_len,
                        "QwenImage21Transformer::joint_mxfp8_mlp_out",
                    )?;
                    let (next_x_opt, _, next_xq, next_xs) = try_tanh_gated_add_ln_mod_4096_mxfp8(
                        &x_mid,
                        &mlp_out,
                        &step_mod.gate2,
                        mod_0.map(|m0| &m0.gate2),
                        &step_mod.scale1,
                        mod_0.map(|m0| &m0.scale1),
                        prefix_len_i64,
                        eps,
                        true,
                        false,
                    )?
                    .ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::joint_mxfp8: post-MLP tanh_gated_add_ln_mod_4096_mxfp8 declined",
                        )
                    })?;
                    x = next_x_opt.ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::joint_mxfp8: emit_h=true did not produce next_x",
                        )
                    })?;
                    xq = next_xq;
                    xs = next_xs;

                    if (layer_idx + 1).is_multiple_of(EVAL_BLOCK_INTERVAL) {
                        MxArray::flush_single_stream_gpu_barrier_with_context(
                            &[&x, &xq, &xs],
                            "qwen_image_21_dit_joint_mxfp8",
                        )?;
                    }
                } else {
                    let (q_target, x_target) = if prefix_len > 0 {
                        (
                            q.slice_axis(2, prefix_len_i64, total_len)?,
                            x.slice_axis(1, prefix_len_i64, total_len)?,
                        )
                    } else {
                        (q, x)
                    };
                    let attn_bhsd =
                        scaled_dot_product_attention(&q_target, &k, &v, attn_scale, None)?;
                    let (xq_a, xs_a) = try_bhsd_to_mxfp8(&attn_bhsd)?.ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::joint_mxfp8: final bhsd_to_mxfp8 declined",
                        )
                    })?;
                    let attn_out = mxfp8_prequant_3d(
                        &block.to_out,
                        &xq_a,
                        &xs_a,
                        1,
                        target_tokens_i64,
                        "QwenImage21Transformer::joint_mxfp8_final_to_out",
                    )?;
                    let (x_mid_opt, _, xq_m, xs_m) = try_tanh_gated_add_ln_mod_4096_mxfp8(
                        &x_target,
                        &attn_out,
                        &step_mod.gate1,
                        None,
                        &step_mod.scale2,
                        None,
                        0,
                        eps,
                        true,
                        false,
                    )?
                    .ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::joint_mxfp8: final attn tanh_gated_add_ln_mod_4096_mxfp8 declined",
                        )
                    })?;
                    let x_mid = x_mid_opt.ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::joint_mxfp8: final emit_h=true did not produce x_mid",
                        )
                    })?;
                    let (xq_sw, xs_sw) = block.forward_mxfp8_gate_up_swiglu(
                        &xq_m,
                        &xs_m,
                        1,
                        target_tokens_i64,
                        "QwenImage21Transformer::joint_mxfp8_final_mlp",
                    )?;
                    let mlp_out = mxfp8_prequant_3d(
                        &block.mlp_out,
                        &xq_sw,
                        &xs_sw,
                        1,
                        target_tokens_i64,
                        "QwenImage21Transformer::joint_mxfp8_final_mlp_out",
                    )?;
                    return self.finish_mxfp8_final_proj_out(
                        &x_mid,
                        &mlp_out,
                        step_mod,
                        1,
                        target_tokens_i64,
                        eps,
                        "QwenImage21Transformer::joint_mxfp8_proj_out",
                    );
                }
            }
            unreachable!("num_layers > 0 exits on final block");
        }

        let use_i8 = self.can_use_nax_i8_flow(1, total_len, self.compute_dtype);
        let is_cuda_i8 = use_i8 && cuda_ops_available() && qwen_image_cuda_fast_enabled();
        if use_i8
            && let Some((_, mut xq, mut x_sa)) = try_ln_mod_4096_i8(
                &x,
                &step_mod.scale1,
                mod_0.map(|m0| &m0.scale1),
                prefix_len_i64,
                eps,
                false,
            )?
        {
            for (layer_idx, block) in self.blocks.iter().enumerate() {
                let DiT21QkvProj::Fused(qkv_proj) = &block.qkv else {
                    unreachable!("supports_i8_only guarantees fused SplashQ8/CudaQ8 QKV");
                };
                let qkv = prequant_3d(
                    qkv_proj,
                    &xq,
                    &x_sa,
                    1,
                    total_len,
                    "QwenImage21Transformer::joint_i8_qkv",
                )?;
                let (q, k, v) = qkv_norm_rope_21(
                    &qkv,
                    block.norm_q.weight(),
                    block.norm_k.weight(),
                    &ctx.rope_joint_cos,
                    &ctx.rope_joint_sin,
                    None,
                    None,
                    block.num_heads,
                    block.eps,
                )?;

                if layer_idx + 1 < num_layers {
                    let attn_bhsd = run_segmented_block_causal_sdpa(
                        &q,
                        &k,
                        &v,
                        &ctx.segments,
                        &ctx.seg_masks,
                        attn_scale,
                        true,
                    )?;
                    let (xq_a, x_sa_a) = try_bhsd_to_i8(&attn_bhsd)?.ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::joint_i8: bhsd_to_i8 declined SDPA output",
                        )
                    })?;
                    let (x_mid, xq_m, x_sa_m) = if is_cuda_i8 {
                        let x_mid = prequant_3d_gated_add(
                            &block.to_out,
                            &xq_a,
                            &x_sa_a,
                            &x,
                            &step_mod.gate1,
                            mod_0.map(|m0| &m0.gate1),
                            prefix_len_i64,
                            1,
                            total_len,
                            "QwenImage21Transformer::joint_i8_to_out",
                        )?;
                        let (_, xq_m, x_sa_m) = try_ln_mod_4096_i8(
                            &x_mid,
                            &step_mod.scale2,
                            mod_0.map(|m0| &m0.scale2),
                            prefix_len_i64,
                            eps,
                            false,
                        )?
                        .ok_or_else(|| {
                            Error::from_reason(
                                "QwenImage21Transformer::joint_i8: ln_mod_4096_i8 declined",
                            )
                        })?;
                        (x_mid, xq_m, x_sa_m)
                    } else {
                        let attn_out = prequant_3d(
                            &block.to_out,
                            &xq_a,
                            &x_sa_a,
                            1,
                            total_len,
                            "QwenImage21Transformer::joint_i8_to_out",
                        )?;
                        let (x_mid_opt, _, xq_m, x_sa_m) = try_tanh_gated_add_ln_mod_4096_i8(
                            &x,
                            &attn_out,
                            &step_mod.gate1,
                            mod_0.map(|m0| &m0.gate1),
                            &step_mod.scale2,
                            mod_0.map(|m0| &m0.scale2),
                            prefix_len_i64,
                            eps,
                            true,
                            false,
                        )?
                        .ok_or_else(|| {
                            Error::from_reason(
                                "QwenImage21Transformer::joint_i8: tanh_gated_add_ln_mod_4096_i8 declined",
                            )
                        })?;
                        let x_mid = x_mid_opt.ok_or_else(|| {
                            Error::from_reason(
                                "QwenImage21Transformer::joint_i8: emit_h=true did not produce x_mid",
                            )
                        })?;
                        (x_mid, xq_m, x_sa_m)
                    };

                    let (xq_sw, x_sa_sw) = block.forward_prequantized_gate_up_swiglu_i8out(
                        &xq_m,
                        &x_sa_m,
                        1,
                        total_len,
                        "QwenImage21Transformer::joint_i8_mlp",
                    )?;

                    if is_cuda_i8 {
                        x = prequant_3d_gated_add(
                            &block.mlp_out,
                            &xq_sw,
                            &x_sa_sw,
                            &x_mid,
                            &step_mod.gate2,
                            mod_0.map(|m0| &m0.gate2),
                            prefix_len_i64,
                            1,
                            total_len,
                            "QwenImage21Transformer::joint_i8_mlp_out",
                        )?;
                        let (_, next_xq, next_x_sa) = try_ln_mod_4096_i8(
                            &x,
                            &step_mod.scale1,
                            mod_0.map(|m0| &m0.scale1),
                            prefix_len_i64,
                            eps,
                            false,
                        )?
                        .ok_or_else(|| {
                            Error::from_reason(
                                "QwenImage21Transformer::joint_i8: post-MLP ln_mod_4096_i8 declined",
                            )
                        })?;
                        xq = next_xq;
                        x_sa = next_x_sa;
                    } else {
                        let mlp_out = prequant_3d(
                            &block.mlp_out,
                            &xq_sw,
                            &x_sa_sw,
                            1,
                            total_len,
                            "QwenImage21Transformer::joint_i8_mlp_out",
                        )?;

                        let (next_x_opt, _, next_xq, next_x_sa) =
                            try_tanh_gated_add_ln_mod_4096_i8(
                                &x_mid,
                                &mlp_out,
                                &step_mod.gate2,
                                mod_0.map(|m0| &m0.gate2),
                                &step_mod.scale1,
                                mod_0.map(|m0| &m0.scale1),
                                prefix_len_i64,
                                eps,
                                true,
                                false,
                            )?
                            .ok_or_else(|| {
                                Error::from_reason(
                                    "QwenImage21Transformer::joint_i8: post-MLP tanh_gated_add_ln_mod_4096_i8 declined",
                                )
                            })?;
                        x = next_x_opt.ok_or_else(|| {
                            Error::from_reason(
                                "QwenImage21Transformer::joint_i8: emit_h=true did not produce next_x",
                            )
                        })?;
                        xq = next_xq;
                        x_sa = next_x_sa;
                    }

                    if (layer_idx + 1).is_multiple_of(EVAL_BLOCK_INTERVAL) {
                        MxArray::flush_single_stream_gpu_barrier_with_context(
                            &[&x, &xq, &x_sa],
                            "qwen_image_21_dit_joint_i8",
                        )?;
                    }
                } else {
                    // Final block: prefix tokens are discarded right after this layer, so attend
                    // only target queries against full [prefix, target] KV and run to_out/MLP/proj_out
                    // strictly on `target_tokens`.
                    let (q_target, x_target) = if prefix_len > 0 {
                        (
                            q.slice_axis(2, prefix_len_i64, total_len)?,
                            x.slice_axis(1, prefix_len_i64, total_len)?,
                        )
                    } else {
                        (q, x)
                    };
                    let attn_bhsd =
                        scaled_dot_product_attention(&q_target, &k, &v, attn_scale, None)?;

                    let min_i8_rows = if cuda_ops_available() { 33 } else { 65 };
                    if target_tokens_i64 >= min_i8_rows {
                        let (xq_a, x_sa_a) = try_bhsd_to_i8(&attn_bhsd)?.ok_or_else(|| {
                            Error::from_reason(
                                "QwenImage21Transformer::joint_i8: final bhsd_to_i8 declined",
                            )
                        })?;
                        let attn_out = prequant_3d(
                            &block.to_out,
                            &xq_a,
                            &x_sa_a,
                            1,
                            target_tokens_i64,
                            "QwenImage21Transformer::joint_i8_final_to_out",
                        )?;
                        let (x_mid_opt, _, xq_m, x_sa_m) = try_tanh_gated_add_ln_mod_4096_i8(
                            &x_target,
                            &attn_out,
                            &step_mod.gate1,
                            None,
                            &step_mod.scale2,
                            None,
                            0,
                            eps,
                            true,
                            false,
                        )?
                        .ok_or_else(|| {
                            Error::from_reason(
                                "QwenImage21Transformer::joint_i8: final attn tanh_gated_add_ln_mod_4096_i8 declined",
                            )
                        })?;
                        let x_mid = x_mid_opt.ok_or_else(|| {
                            Error::from_reason(
                                "QwenImage21Transformer::joint_i8: final emit_h=true did not produce x_mid",
                            )
                        })?;
                        let (xq_sw, x_sa_sw) = block.forward_prequantized_gate_up_swiglu_i8out(
                            &xq_m,
                            &x_sa_m,
                            1,
                            target_tokens_i64,
                            "QwenImage21Transformer::joint_i8_final_mlp",
                        )?;
                        let mlp_out = prequant_3d(
                            &block.mlp_out,
                            &xq_sw,
                            &x_sa_sw,
                            1,
                            target_tokens_i64,
                            "QwenImage21Transformer::joint_i8_final_mlp_out",
                        )?;
                        if self.proj_out.is_splash_q8() || self.proj_out.is_cuda_q8() {
                            let (_, _, xq_out, x_sa_out) = try_tanh_gated_add_ln_mod_4096_i8(
                                &x_mid,
                                &mlp_out,
                                &step_mod.gate2,
                                None,
                                &step_mod.norm_out_scale,
                                None,
                                0,
                                eps,
                                false,
                                false,
                            )?
                            .ok_or_else(|| {
                                Error::from_reason(
                                    "QwenImage21Transformer::joint_i8: final norm_out i8 declined",
                                )
                            })?;
                            return prequant_3d(
                                &self.proj_out,
                                &xq_out,
                                &x_sa_out,
                                1,
                                target_tokens_i64,
                                "QwenImage21Transformer::joint_i8_proj_out",
                            );
                        }
                        let (_, norm_out_opt) = tanh_gated_add_ln_mod_21(
                            &x_mid,
                            &mlp_out,
                            &step_mod.gate2,
                            None,
                            Some(&step_mod.norm_out_scale),
                            None,
                            0,
                            eps,
                            false,
                        )?;
                        let target_normed = norm_out_opt.ok_or_else(|| {
                            Error::from_reason(
                                "QwenImage21Transformer::joint_i8: norm_out_scale did not produce norm",
                            )
                        })?;
                        return self.proj_out.forward(&target_normed);
                    }

                    // Fallback when `total_len >= 65` but `target_tokens <= 64` (below INT8 prefill threshold).
                    let attn_flat = attn_bhsd.transpose(Some(&[0, 2, 1, 3]))?.reshape(&[
                        1,
                        target_tokens_i64,
                        inner_dim,
                    ])?;
                    let attn_out = block.to_out.forward(&attn_flat)?;
                    let (x_mid_opt, m2_opt) = tanh_gated_add_ln_mod_21(
                        &x_target,
                        &attn_out,
                        &step_mod.gate1,
                        None,
                        Some(&step_mod.scale2),
                        None,
                        0,
                        eps,
                        true,
                    )?;
                    let x_mid = x_mid_opt.ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::joint_i8: final BF16 emit_h=true missing x_mid",
                        )
                    })?;
                    let m2 = m2_opt.ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::joint_i8: final BF16 scale2 missing m2",
                        )
                    })?;
                    let mlp_out = block.forward_mlp(&m2)?;
                    let (_, norm_out_opt) = tanh_gated_add_ln_mod_21(
                        &x_mid,
                        &mlp_out,
                        &step_mod.gate2,
                        None,
                        Some(&step_mod.norm_out_scale),
                        None,
                        0,
                        eps,
                        false,
                    )?;
                    let target_normed = norm_out_opt.ok_or_else(|| {
                        Error::from_reason(
                            "QwenImage21Transformer::joint_i8: final BF16 norm_out missing",
                        )
                    })?;
                    return self.proj_out.forward(&target_normed);
                }
            }
            unreachable!("num_layers > 0 exits on final block");
        }

        // Universal non-NAX / BF16 / general path.
        let mut m = ln_mod_21(
            &x,
            &step_mod.scale1,
            mod_0.map(|m0| &m0.scale1),
            prefix_len_i64,
            eps,
        )?;

        for (layer_idx, block) in self.blocks.iter().enumerate() {
            let (q, k, v) = block.project_qkv_norm_rope(
                &m,
                &ctx.rope_joint_cos,
                &ctx.rope_joint_sin,
                None,
                None,
            )?;

            if layer_idx + 1 < num_layers {
                let attn_bhsd = run_segmented_block_causal_sdpa(
                    &q,
                    &k,
                    &v,
                    &ctx.segments,
                    &ctx.seg_masks,
                    attn_scale,
                    true,
                )?;
                let attn_flat = attn_bhsd
                    .transpose(Some(&[0, 2, 1, 3]))?
                    .reshape(&[1, total_len, inner_dim])?;
                let attn_out = block.to_out.forward(&attn_flat)?;

                let (x_mid_opt, m2_opt) = tanh_gated_add_ln_mod_21(
                    &x,
                    &attn_out,
                    &step_mod.gate1,
                    mod_0.map(|m0| &m0.gate1),
                    Some(&step_mod.scale2),
                    mod_0.map(|m0| &m0.scale2),
                    prefix_len_i64,
                    eps,
                    true,
                )?;
                let x_mid = x_mid_opt.ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::forward_joint_uncached: emit_h=true did not produce x_mid",
                    )
                })?;
                let m2 = m2_opt.ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::forward_joint_uncached: scale2 did not produce m2",
                    )
                })?;

                let mlp_out = block.forward_mlp(&m2)?;

                let (next_x_opt, next_m_opt) = tanh_gated_add_ln_mod_21(
                    &x_mid,
                    &mlp_out,
                    &step_mod.gate2,
                    mod_0.map(|m0| &m0.gate2),
                    Some(&step_mod.scale1),
                    mod_0.map(|m0| &m0.scale1),
                    prefix_len_i64,
                    eps,
                    true,
                )?;
                x = next_x_opt.ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::forward_joint_uncached: emit_h=true did not produce next_x",
                    )
                })?;
                m = next_m_opt.ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::forward_joint_uncached: scale1 did not produce next_m",
                    )
                })?;

                if (layer_idx + 1).is_multiple_of(EVAL_BLOCK_INTERVAL) {
                    MxArray::flush_single_stream_gpu_barrier_with_context(
                        &[&x, &m],
                        "qwen_image_21_dit_joint",
                    )?;
                }
            } else {
                // Final block: slice to target tokens before SDPA so prefix tokens skip attention,
                // to_out, norms, and MLP completely.
                let (q_target, x_target) = if prefix_len > 0 {
                    (
                        q.slice_axis(2, prefix_len_i64, total_len)?,
                        x.slice_axis(1, prefix_len_i64, total_len)?,
                    )
                } else {
                    (q, x)
                };
                let attn_bhsd = scaled_dot_product_attention(&q_target, &k, &v, attn_scale, None)?;
                let attn_flat = attn_bhsd.transpose(Some(&[0, 2, 1, 3]))?.reshape(&[
                    1,
                    target_tokens_i64,
                    inner_dim,
                ])?;
                let attn_out = block.to_out.forward(&attn_flat)?;

                let (x_mid_opt, m2_opt) = tanh_gated_add_ln_mod_21(
                    &x_target,
                    &attn_out,
                    &step_mod.gate1,
                    None,
                    Some(&step_mod.scale2),
                    None,
                    0,
                    eps,
                    true,
                )?;
                let x_mid = x_mid_opt.ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::forward_joint_uncached: final emit_h=true did not produce x_mid",
                    )
                })?;
                let m2 = m2_opt.ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::forward_joint_uncached: final scale2 did not produce m2",
                    )
                })?;

                let mlp_out = block.forward_mlp(&m2)?;

                let (_, norm_out_opt) = tanh_gated_add_ln_mod_21(
                    &x_mid,
                    &mlp_out,
                    &step_mod.gate2,
                    None,
                    Some(&step_mod.norm_out_scale),
                    None,
                    0,
                    eps,
                    false,
                )?;
                let target_normed = norm_out_opt.ok_or_else(|| {
                    Error::from_reason(
                        "QwenImage21Transformer::forward_joint_uncached: norm_out_scale did not produce norm",
                    )
                })?;
                return self.proj_out.forward(&target_normed);
            }
        }

        unreachable!("QwenImage21Transformer requires num_layers > 0")
    }

    /// Reference uncached joint forward pass running `[prefix, target]` together with
    /// `prefix_len` modulation cutoff (`t = 0.0` on prefix when `causal_condition == true`)
    /// and exact block-causal multi-segment attention.
    ///
    /// Returns only the denoised target latent velocity `[1, S_target, out_channels]`.
    pub fn forward_joint_uncached(
        &self,
        target_latents: &MxArray,
        encoder_hidden_states: &MxArray,
        ref_latents: Option<&MxArray>,
        timestep_sigma: f32,
        img_shapes: &[(usize, usize)],
        img_mask_vlm: &[bool],
    ) -> Result<MxArray> {
        let ctx = self.prepare_uncached_context(
            encoder_hidden_states,
            ref_latents,
            img_shapes,
            img_mask_vlm,
        )?;
        let step_mod = self.prepare_step_modulation(timestep_sigma)?;
        self.forward_joint_uncached_prepared(target_latents, &step_mod, &ctx)
    }

    // ── Streaming GGUF Loader ───────────────────────────────────────────────

    /// Load a `QwenImage21Transformer` directly from a `.gguf` checkpoint file using the
    /// default backend policy (honoring `MLX_QWEN_IMAGE_FORCE_NON_NAX=1`).
    pub fn from_gguf<P: AsRef<Path>>(
        gguf_path: P,
        config: Option<QwenImage21TransformerConfig>,
    ) -> Result<Self> {
        Self::from_gguf_with_force_non_nax(gguf_path, config, qwen_image_force_non_nax_env())
    }

    /// Load a `QwenImage21Transformer` directly from a `.gguf` checkpoint file with an
    /// explicit `force_non_nax` override (for deterministic NAX vs non-NAX A/B testing).
    pub fn from_gguf_with_force_non_nax<P: AsRef<Path>>(
        gguf_path: P,
        config: Option<QwenImage21TransformerConfig>,
        force_non_nax: bool,
    ) -> Result<Self> {
        let gguf_path = gguf_path.as_ref();
        let file = open_file(gguf_path).map_err(|e| {
            Error::from_reason(format!(
                "Failed to open Qwen-Image 2.1 GGUF {}: {e}",
                gguf_path.display()
            ))
        })?;
        let meta = file.metadata().map_err(|e| {
            Error::from_reason(format!(
                "Failed to stat Qwen-Image 2.1 GGUF {}: {e}",
                gguf_path.display()
            ))
        })?;
        let file_len = meta.len();
        let mut gguf = parse_gguf_reader(BufReader::with_capacity(64 * 1024, &file))?;

        let cfg = config.unwrap_or_else(|| infer_config_21_from_gguf(&gguf));
        let compute_dtype = DType::BFloat16;

        gguf.tensors.retain(|t| !t.is_empty_sentinel());
        gguf.tensor_count = gguf.tensors.len() as u64;
        check_tensor_bounds(&gguf, file_len, gguf_path)?;

        // Plan backend-optimal K-quant layout: Tiled64 on CUDA & Metal NAX (when not forced
        // non-NAX); RowMajor on non-NAX Apple Silicon so `portable_kquant_matmul` fires.
        let mut tiled_gguf_names = BTreeSet::new();
        for t in &gguf.tensors {
            if t.name.ends_with(".weight")
                && let Some(mode) = gguf_kquant_per_layer_mode(t.tensor_type)
                && should_tile_kquant_for_dit21(mode, force_non_nax)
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
        let use_splash_q8 = !force_non_nax && !cuda_ops_available() && caps().metal_nax;
        let use_sym_q8_simd = !use_splash_q8 && !cuda_ops_available() && metal_ops_available();
        let use_cuda_q8 =
            qwen_image_cuda_fast_enabled() && caps().cuda_sm.is_some_and(|(maj, _)| maj >= 8);
        let use_cuda_mxfp8 = !force_non_nax
            && use_cuda_q8
            && qwen_image_cuda_mxfp8_enabled()
            && cfg.inner_dim() == 4096
            && cfg.attention_head_dim == 128
            && cfg.mlp_hidden_dim() >= 128
            && cfg.mlp_hidden_dim() % 128 == 0;
        let use_cuda_signed_q8 = !force_non_nax && use_cuda_q8 && !use_cuda_mxfp8;

        info!(
            "Loading QwenImage21Transformer from {} ({} tensors, {} layers, mode={}, tiled_kquants={})",
            gguf_path.display(),
            handle.header.tensors.len(),
            cfg.num_layers,
            if use_splash_q8 {
                "nax_splash_q8"
            } else if use_sym_q8_simd {
                "metal_sym_q8_simd"
            } else if use_cuda_mxfp8 {
                "cuda_mxfp8"
            } else if use_cuda_signed_q8 {
                "cuda_q8_signed"
            } else if use_cuda_q8 {
                "cuda_q8"
            } else {
                "portable"
            },
            plan.tiled_gguf_names.len()
        );

        let header = &handle.header;
        let tensor_map: HashMap<&str, &GgufTensorInfo> = header
            .tensors
            .iter()
            .map(|t| (strip_diffusion_prefix(&t.name), t))
            .collect();
        let tiled_names: BTreeSet<String> = plan
            .tiled_gguf_names
            .iter()
            .map(|k| strip_diffusion_prefix(k).to_string())
            .collect();
        // Top-level projections (`img_in`, `txt_in`, `t1`, `t2`, `modulation.1`, `norm_out.linear`)
        // stay in biased `CudaQ8` so `M=1` `mlx_affine_q8_few_cuda` and BF16 TC calls avoid sign XOR.
        let top_level_ctx = ProjLoadCtx {
            use_splash_q8,
            use_sym_q8_simd,
            use_cuda_q8,
            use_cuda_mxfp8: false,
            use_cuda_signed_q8: false,
        };
        // `proj_out` stays in signed `CudaQ8` (exact Q8_0 output, fast `128x64_g64` kernel).
        let proj_out_ctx = ProjLoadCtx {
            use_cuda_signed_q8: !force_non_nax && use_cuda_q8,
            ..top_level_ctx
        };
        // Transformer blocks repack to Blackwell `CudaMxfp8` when eligible, else signed `CudaQ8`.
        let block_load_ctx = ProjLoadCtx {
            use_cuda_mxfp8,
            use_cuda_signed_q8,
            ..top_level_ctx
        };

        // Group each `transformer_blocks.{i}.*` into its own streaming consumer group so every
        // block is finalized, repacked, evaluated, and its raw source buffers dropped as soon as
        // its read windows finish — overlapping disk I/O with GPU repacking and cutting peak load
        // memory from ~2x model size to ~1x + 1-2 blocks.
        let mut block_groups: Vec<Vec<usize>> = vec![Vec::new(); cfg.num_layers];
        for (idx, t) in header.tensors.iter().enumerate() {
            let norm_name = strip_diffusion_prefix(&t.name);
            if let Some(layer_idx) = parse_transformer_block_idx(norm_name)
                && layer_idx < cfg.num_layers
            {
                block_groups[layer_idx].push(idx);
            }
        }
        let groups: Vec<Vec<usize>> = block_groups.into_iter().filter(|g| !g.is_empty()).collect();
        let has_groups = !groups.is_empty();

        let mut built_blocks: Vec<Option<QwenImage21TransformerBlock>> =
            (0..cfg.num_layers).map(|_| None).collect();

        let raw = {
            let mut blocks_built = 0usize;
            let clear_interval = if use_splash_q8 { 2usize } else { 4usize };
            let mut consume_block = |raw_block: HashMap<String, MxArray>| -> Result<()> {
                let mut block_raw: HashMap<String, MxArray> =
                    HashMap::with_capacity(raw_block.len());
                for (k, v) in raw_block {
                    block_raw.insert(strip_diffusion_prefix(&k).to_string(), v);
                }
                let layer_idx = block_raw
                    .keys()
                    .find_map(|k| parse_transformer_block_idx(k))
                    .ok_or_else(|| {
                        Error::from_reason(
                            "Qwen-Image 2.1 streaming GGUF consumer received group without transformer_blocks.<idx>",
                        )
                    })?;
                if layer_idx >= cfg.num_layers || built_blocks[layer_idx].is_some() {
                    return Err(Error::from_reason(format!(
                        "Qwen-Image 2.1 streaming GGUF consumer received invalid/duplicate block {layer_idx}"
                    )));
                }

                prepare_gguf_tensors_map(
                    &mut block_raw,
                    &tensor_map,
                    compute_dtype,
                    block_load_ctx,
                    &budget,
                    "qwen_image_21_block_finalize",
                )?;

                let mut block_pending: Vec<MxArray> = Vec::new();
                let mut block_pending_bytes: usize = 0;
                let block = build_transformer_block_from_map(
                    layer_idx,
                    &mut block_raw,
                    &tensor_map,
                    &tiled_names,
                    &cfg,
                    block_load_ctx,
                    &mut block_pending,
                    &mut block_pending_bytes,
                )?;
                if !block_pending.is_empty() {
                    let refs: Vec<&MxArray> = block_pending.iter().collect();
                    MxArray::eval_arrays_with_context(&refs, "qwen_image_21_block_repack")?;
                }
                drop(block_pending);
                drop(block_raw);

                built_blocks[layer_idx] = Some(block);
                blocks_built += 1;
                if blocks_built.is_multiple_of(clear_interval) {
                    if cuda_ops_available() {
                        if !budget.is_unlimited()
                            && crate::array::memory::cache_memory_bytes() > (1 << 30)
                        {
                            clear_cache();
                        }
                    } else {
                        clear_cache();
                    }
                }
                Ok(())
            };
            let mut consumer = ConsumeGroups {
                groups,
                ready: Vec::new(),
                consume: &mut consume_block,
            };
            let consumer_opt = has_groups.then_some(&mut consumer);
            read_gguf_tensors_consuming(
                &handle.file,
                &handle,
                &plan,
                RepackBackend::Auto,
                page_cache_mode,
                &ReadConfig::default(),
                &ImportProbe::default(),
                consumer_opt,
                &budget,
            )?
        };

        info!(
            "Read QwenImage21Transformer GGUF in {:.2}s (gpu_tensors={}, cpu_tensors={}, read_secs={:.2}s)",
            raw.stats.preload_secs,
            raw.stats.gpu_tensors,
            raw.stats.cpu_tensors,
            raw.stats.read_secs
        );

        // Remaining tensors in `raw.map` are top-level weights (not in any block consumer group).
        let mut raw_map: HashMap<String, MxArray> = HashMap::with_capacity(raw.map.len());
        for (k, v) in raw.map {
            let norm_k = strip_diffusion_prefix(&k).to_string();
            raw_map.insert(norm_k, v);
        }
        prepare_gguf_tensors_map(
            &mut raw_map,
            &tensor_map,
            compute_dtype,
            top_level_ctx,
            &budget,
            "qwen_image_21_gguf_finalize",
        )?;

        let mut pending_eval: Vec<MxArray> = Vec::new();
        let mut pending_bytes: usize = 0;

        let flush_pending_if_needed =
            |pending: &mut Vec<MxArray>, bytes: &mut usize, force: bool| -> Result<()> {
                if pending.is_empty() || (!force && *bytes < LOAD_EVAL_BATCH_BYTES) {
                    return Ok(());
                }
                let refs: Vec<&MxArray> = pending.iter().collect();
                MxArray::eval_arrays_with_context(&refs, "qwen_image_21_weight_repack")?;
                pending.clear();
                *bytes = 0;
                Ok(())
            };

        // Top-level projections
        let img_in = take_gguf_proj(
            &mut raw_map,
            &tensor_map,
            &tiled_names,
            "img_in",
            top_level_ctx,
            &mut pending_eval,
            &mut pending_bytes,
        )?;
        let txt_norm_w_plus_one = raw_map.remove("txt_in.text_norm.weight").ok_or_else(|| {
            Error::from_reason("Qwen-Image 2.1 GGUF missing 'txt_in.text_norm.weight'")
        })?;
        let txt_in_layer = take_gguf_proj(
            &mut raw_map,
            &tensor_map,
            &tiled_names,
            "txt_in.in_layer",
            top_level_ctx,
            &mut pending_eval,
            &mut pending_bytes,
        )?;
        let txt_out_layer = take_gguf_proj(
            &mut raw_map,
            &tensor_map,
            &tiled_names,
            "txt_in.out_layer",
            top_level_ctx,
            &mut pending_eval,
            &mut pending_bytes,
        )?;
        let txt_in = QwenImage21TextProjection::from_precomputed_norm(
            txt_norm_w_plus_one,
            txt_in_layer,
            txt_out_layer,
            cfg.eps,
        );
        let time_linear_1 = take_gguf_proj(
            &mut raw_map,
            &tensor_map,
            &tiled_names,
            "time_text_embed.timestep_embedder.linear_1",
            top_level_ctx,
            &mut pending_eval,
            &mut pending_bytes,
        )?;
        let time_linear_2 = take_gguf_proj(
            &mut raw_map,
            &tensor_map,
            &tiled_names,
            "time_text_embed.timestep_embedder.linear_2",
            top_level_ctx,
            &mut pending_eval,
            &mut pending_bytes,
        )?;
        let modulation_proj = take_gguf_proj(
            &mut raw_map,
            &tensor_map,
            &tiled_names,
            "modulation.1",
            top_level_ctx,
            &mut pending_eval,
            &mut pending_bytes,
        )?;
        let norm_out_linear = take_gguf_proj(
            &mut raw_map,
            &tensor_map,
            &tiled_names,
            "norm_out.linear",
            top_level_ctx,
            &mut pending_eval,
            &mut pending_bytes,
        )?;
        let proj_out = take_gguf_proj(
            &mut raw_map,
            &tensor_map,
            &tiled_names,
            "proj_out",
            proj_out_ctx,
            &mut pending_eval,
            &mut pending_bytes,
        )?;

        // Collect all streamed transformer blocks in order.
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for (i, slot) in built_blocks.into_iter().enumerate() {
            let block = slot.ok_or_else(|| {
                Error::from_reason(format!(
                    "Qwen-Image 2.1 GGUF missing required transformer_blocks.{i}"
                ))
            })?;
            blocks.push(block);
        }

        drop(raw_map);
        flush_pending_if_needed(&mut pending_eval, &mut pending_bytes, true)?;
        crate::array::memory::synchronize_checked("qwen_image_21_gguf_load")?;
        clear_cache();

        let pos_embed = QwenImage21EmbedRope::new(QWEN_IMAGE_21_ROPE_THETA, cfg.axes_dims_rope);
        Ok(Self {
            config: cfg,
            compute_dtype,
            force_non_nax,
            img_in,
            txt_in,
            time_linear_1,
            time_linear_2,
            modulation_proj,
            pos_embed,
            blocks,
            norm_out_linear,
            proj_out,
        })
    }
}

// ── GGUF Loader Helpers ─────────────────────────────────────────────────────

#[derive(Clone, Copy)]
struct ProjLoadCtx {
    use_splash_q8: bool,
    use_sym_q8_simd: bool,
    use_cuda_q8: bool,
    use_cuda_mxfp8: bool,
    use_cuda_signed_q8: bool,
}

#[inline]
fn parse_transformer_block_idx(norm_name: &str) -> Option<usize> {
    let rest = norm_name.strip_prefix("transformer_blocks.")?;
    let (idx_str, _) = rest.split_once('.')?;
    idx_str.parse::<usize>().ok()
}

/// Finalize dense casts (BF16 except FP32 `txt_in.text_norm.weight + 1.0`), derive symmetric
/// affine biases ONLY for weights not using `SplashQ8` or `SymQ8Simd`, evaluate lazy transforms,
/// and promote settled arrays to CUDA device memory when running on CUDA.
fn prepare_gguf_tensors_map(
    raw_map: &mut HashMap<String, MxArray>,
    tensor_map: &HashMap<&str, &GgufTensorInfo>,
    compute_dtype: DType,
    load_ctx: ProjLoadCtx,
    budget: &CudaDeviceBudget,
    context: &str,
) -> Result<()> {
    let keys: Vec<String> = raw_map.keys().cloned().collect();
    for norm_name in &keys {
        let Some(&t) = tensor_map.get(norm_name.as_str()) else {
            continue;
        };
        if norm_name == "txt_in.text_norm.weight" {
            if let Some(arr) = raw_map.get(norm_name) {
                let w_plus_one_f32 = arr.astype(DType::Float32)?.add_scalar(1.0)?;
                raw_map.insert(norm_name.clone(), w_plus_one_f32);
            }
        } else if matches!(
            t.tensor_type,
            GgufTensorType::BF16 | GgufTensorType::F16 | GgufTensorType::F32
        ) {
            if let Some(arr) = raw_map.get(norm_name)
                && arr.dtype()? != compute_dtype
            {
                let cast = arr.astype(compute_dtype)?;
                raw_map.insert(norm_name.clone(), cast);
            }
        } else if t.tensor_type.is_mlx_affine_quantized()
            && let Some(zp) = symmetric_zero_point(t.tensor_type)
        {
            if t.tensor_type == GgufTensorType::Q8_0 {
                let shape = t.mlx_shape();
                if shape.len() == 2 {
                    let (n, k) = (shape[0], shape[1]);
                    let splash_ok =
                        load_ctx.use_splash_q8 && n >= 64 && n % 64 == 0 && k >= 64 && k % 64 == 0;
                    let simd_ok = load_ctx.use_sym_q8_simd
                        && n >= 64
                        && n % 64 == 0
                        && k >= 32
                        && k % 32 == 0;
                    let cuda_q8_ok =
                        load_ctx.use_cuda_q8 && n >= 2 && n % 2 == 0 && k >= 32 && k % 32 == 0;
                    if splash_ok || simd_ok || cuda_q8_ok {
                        continue;
                    }
                }
            }
            let prefix = norm_name.strip_suffix(".weight").unwrap_or(norm_name);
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

    eval_lazy_batched(raw_map, context)?;

    if cuda_ops_available() {
        budget.refresh_from_free();
        let mut arr_refs: Vec<&mut MxArray> = raw_map.values_mut().collect();
        let _ = MxArray::ensure_cuda_device_batch(&mut arr_refs, budget);
    }
    Ok(())
}

/// Build a single [`QwenImage21TransformerBlock`] from its finalized block tensor map.
#[allow(clippy::too_many_arguments)]
fn build_transformer_block_from_map(
    layer_idx: usize,
    raw_map: &mut HashMap<String, MxArray>,
    tensor_map: &HashMap<&str, &GgufTensorInfo>,
    tiled_names: &BTreeSet<String>,
    cfg: &QwenImage21TransformerConfig,
    load_ctx: ProjLoadCtx,
    pending_eval: &mut Vec<MxArray>,
    pending_bytes: &mut usize,
) -> Result<QwenImage21TransformerBlock> {
    let p = format!("transformer_blocks.{layer_idx}");
    let gate_up_key = format!("{p}.img_mlp.gate_up.weight");
    let has_fused_gate_up = tensor_map.contains_key(gate_up_key.as_str());

    let is_q8 = |key: &str| {
        tensor_map
            .get(key)
            .is_some_and(|t| t.tensor_type == GgufTensorType::Q8_0)
    };
    let mlp_gate_up_q8 = if has_fused_gate_up {
        is_q8(&gate_up_key)
    } else {
        is_q8(&format!("{p}.img_mlp.gate_layer.weight"))
            && is_q8(&format!("{p}.img_mlp.proj.weight"))
    };
    let block_all_q8 = is_q8(&format!("{p}.attn.to_q.weight"))
        && is_q8(&format!("{p}.attn.to_k.weight"))
        && is_q8(&format!("{p}.attn.to_v.weight"))
        && is_q8(&format!("{p}.attn.to_out.0.weight"))
        && mlp_gate_up_q8
        && is_q8(&format!("{p}.img_mlp.out.weight"));
    let block_ctx = ProjLoadCtx {
        use_cuda_mxfp8: load_ctx.use_cuda_mxfp8 && block_all_q8,
        use_cuda_signed_q8: if load_ctx.use_cuda_mxfp8 && !block_all_q8 {
            load_ctx.use_cuda_q8
        } else {
            load_ctx.use_cuda_signed_q8
        },
        ..load_ctx
    };

    let qkv = take_gguf_fused_qkv(
        raw_map,
        tensor_map,
        tiled_names,
        &format!("{p}.attn.to_q"),
        &format!("{p}.attn.to_k"),
        &format!("{p}.attn.to_v"),
        block_ctx,
        pending_eval,
        pending_bytes,
    )?;
    let norm_q = take_gguf_rmsnorm(raw_map, &format!("{p}.attn.norm_q.weight"), cfg.eps)?;
    let norm_k = take_gguf_rmsnorm(raw_map, &format!("{p}.attn.norm_k.weight"), cfg.eps)?;
    let to_out = take_gguf_proj(
        raw_map,
        tensor_map,
        tiled_names,
        &format!("{p}.attn.to_out.0"),
        block_ctx,
        pending_eval,
        pending_bytes,
    )?;

    // Auto-detect fused `img_mlp.gate_up.weight` vs unfused `gate_layer` + `proj`.
    // On Blackwell MXFP8, repack both into ONE concatenated `[2 * mlp_hidden, 4096]` MXFP8
    // projection directly from Q8_0 (discarding the source Q8_0 tensors immediately).
    let mlp_gate_up = if block_ctx.use_cuda_mxfp8 {
        if has_fused_gate_up {
            let prefix = format!("{p}.img_mlp.gate_up");
            let weight = raw_map
                .remove(&gate_up_key)
                .ok_or_else(|| Error::from_reason(format!("Missing '{gate_up_key}'")))?;
            let scales = raw_map
                .remove(&format!("{prefix}.scales"))
                .ok_or_else(|| Error::from_reason(format!("Missing '{prefix}.scales'")))?;
            let _ = raw_map.remove(&format!("{prefix}.biases"));
            let total_rows = weight.shape_at(0)?;
            let in_features = weight.shape_at(1)? * 4;
            if total_rows >= 256
                && total_rows % 256 == 0
                && in_features >= 128
                && in_features % 128 == 0
                && let Some(proj) = try_repack_q8_to_mxfp8_deferred(
                    &weight,
                    &scales,
                    false,
                    pending_eval,
                    pending_bytes,
                )?
            {
                DiT21MlpGateUp::FusedMxfp8 {
                    proj,
                    mlp_hidden: total_rows / 2,
                }
            } else {
                let half = total_rows / 2;
                let gate_w = weight.slice_axis(0, 0, half)?;
                let up_w = weight.slice_axis(0, half, total_rows)?;
                let gate_s = scales.slice_axis(0, 0, half)?;
                let up_s = scales.slice_axis(0, half, total_rows)?;
                let fallback_ctx = ProjLoadCtx {
                    use_cuda_mxfp8: false,
                    use_cuda_signed_q8: block_ctx.use_cuda_q8,
                    ..block_ctx
                };
                let gate = build_q8_proj(
                    gate_w,
                    gate_s,
                    None,
                    fallback_ctx,
                    pending_eval,
                    pending_bytes,
                )?;
                let up =
                    build_q8_proj(up_w, up_s, None, fallback_ctx, pending_eval, pending_bytes)?;
                DiT21MlpGateUp::Split { gate, up }
            }
        } else {
            let gate_prefix = format!("{p}.img_mlp.gate_layer");
            let up_prefix = format!("{p}.img_mlp.proj");
            let w_gate = raw_map
                .remove(&format!("{gate_prefix}.weight"))
                .ok_or_else(|| Error::from_reason(format!("Missing '{gate_prefix}.weight'")))?;
            let s_gate = raw_map
                .remove(&format!("{gate_prefix}.scales"))
                .ok_or_else(|| Error::from_reason(format!("Missing '{gate_prefix}.scales'")))?;
            let _ = raw_map.remove(&format!("{gate_prefix}.biases"));
            let w_up = raw_map
                .remove(&format!("{up_prefix}.weight"))
                .ok_or_else(|| Error::from_reason(format!("Missing '{up_prefix}.weight'")))?;
            let s_up = raw_map
                .remove(&format!("{up_prefix}.scales"))
                .ok_or_else(|| Error::from_reason(format!("Missing '{up_prefix}.scales'")))?;
            let _ = raw_map.remove(&format!("{up_prefix}.biases"));
            let gate_n = w_gate.shape_at(0)?;
            let up_n = w_up.shape_at(0)?;
            let gate_k = w_gate.shape_at(1)? * 4;
            let up_k = w_up.shape_at(1)? * 4;
            if gate_n == up_n
                && gate_n >= 128
                && gate_n % 128 == 0
                && gate_k == up_k
                && gate_k >= 128
                && gate_k % 128 == 0
                && let Some(proj) = try_repack_q8_pair_to_mxfp8_deferred(
                    &w_gate,
                    &s_gate,
                    &w_up,
                    &s_up,
                    false,
                    pending_eval,
                    pending_bytes,
                )?
            {
                DiT21MlpGateUp::FusedMxfp8 {
                    proj,
                    mlp_hidden: gate_n,
                }
            } else {
                let fallback_ctx = ProjLoadCtx {
                    use_cuda_mxfp8: false,
                    use_cuda_signed_q8: block_ctx.use_cuda_q8,
                    ..block_ctx
                };
                let gate = build_q8_proj(
                    w_gate,
                    s_gate,
                    None,
                    fallback_ctx,
                    pending_eval,
                    pending_bytes,
                )?;
                let up =
                    build_q8_proj(w_up, s_up, None, fallback_ctx, pending_eval, pending_bytes)?;
                DiT21MlpGateUp::Split { gate, up }
            }
        }
    } else if has_fused_gate_up {
        let (gate, up) = take_gguf_split_gate_up(
            raw_map,
            tensor_map,
            tiled_names,
            &format!("{p}.img_mlp.gate_up"),
            block_ctx,
            pending_eval,
            pending_bytes,
        )?;
        DiT21MlpGateUp::Split { gate, up }
    } else {
        let gate = take_gguf_proj(
            raw_map,
            tensor_map,
            tiled_names,
            &format!("{p}.img_mlp.gate_layer"),
            block_ctx,
            pending_eval,
            pending_bytes,
        )?;
        let up = take_gguf_proj(
            raw_map,
            tensor_map,
            tiled_names,
            &format!("{p}.img_mlp.proj"),
            block_ctx,
            pending_eval,
            pending_bytes,
        )?;
        DiT21MlpGateUp::Split { gate, up }
    };

    let mlp_out = take_gguf_proj(
        raw_map,
        tensor_map,
        tiled_names,
        &format!("{p}.img_mlp.out"),
        block_ctx,
        pending_eval,
        pending_bytes,
    )?;

    Ok(QwenImage21TransformerBlock {
        num_heads: i64::from(cfg.num_attention_heads),
        head_dim: i64::from(cfg.attention_head_dim),
        eps: cfg.eps as f32,
        qkv,
        norm_q,
        norm_k,
        to_out,
        mlp_gate_up,
        mlp_out,
    })
}

fn infer_config_21_from_gguf(gguf: &GgufFile) -> QwenImage21TransformerConfig {
    let mut cfg = QwenImage21TransformerConfig::default();
    let mut max_layer: Option<usize> = None;
    let mut inner_dim: Option<i32> = None;
    let mut head_dim: Option<i32> = None;
    let mut mlp_hidden: Option<i32> = None;

    for t in &gguf.tensors {
        let name = strip_diffusion_prefix(&t.name);
        let shape = t.mlx_shape();
        if name == "img_in.weight" && shape.len() == 2 {
            inner_dim = Some(shape[0] as i32);
            cfg.in_channels = shape[1] as i32;
        } else if name == "proj_out.weight" && shape.len() == 2 {
            cfg.out_channels = shape[0] as i32;
        } else if name == "txt_in.in_layer.weight" && shape.len() == 2 {
            cfg.context_in_dim = shape[1] as i32;
        } else if name == "transformer_blocks.0.attn.norm_q.weight" && shape.len() == 1 {
            head_dim = Some(shape[0] as i32);
        } else if name == "transformer_blocks.0.img_mlp.gate_up.weight" && shape.len() == 2 {
            mlp_hidden = Some((shape[0] / 2) as i32);
        } else if name == "transformer_blocks.0.img_mlp.proj.weight" && shape.len() == 2 {
            mlp_hidden = Some(shape[0] as i32);
        }

        if let Some(rest) = name.strip_prefix("transformer_blocks.")
            && let Some((idx_str, _)) = rest.split_once('.')
            && let Ok(idx) = idx_str.parse::<usize>()
        {
            max_layer = Some(max_layer.map_or(idx, |m| m.max(idx)));
        }
    }

    if let Some(m) = max_layer {
        cfg.num_layers = m + 1;
    }
    if let Some(hd) = head_dim
        && hd > 0
    {
        cfg.attention_head_dim = hd;
    }
    if let Some(inner) = inner_dim
        && inner > 0
        && cfg.attention_head_dim > 0
        && inner % cfg.attention_head_dim == 0
    {
        cfg.num_attention_heads = inner / cfg.attention_head_dim;
        if let Some(mh) = mlp_hidden
            && mh > 0
            && mh % inner == 0
        {
            cfg.mlp_ratio = mh / inner;
        }
    }
    cfg
}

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

#[inline]
fn should_tile_kquant_for_dit21(mode: PerLayerMode, force_non_nax: bool) -> bool {
    let c = caps();
    match c.host_gpu {
        HostGpuBackend::Cuda => kquant_mode_tiled_enabled(mode),
        HostGpuBackend::Metal => !force_non_nax && c.metal_nax,
        HostGpuBackend::None => false,
    }
}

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

fn push_pending(arr: &MxArray, pending: &mut Vec<MxArray>, bytes: &mut usize) {
    if !arr.is_available() {
        *bytes = bytes.saturating_add(arr.nbytes());
        pending.push(arr.clone());
    }
}

/// Queue a lazy GPU repack of a single symmetric `Q8_0` weight `(w_u32, scales_f16)` into
/// Blackwell native MXFP8 (`DiT21Proj::CudaMxfp8`), pushing the outputs onto `pending_eval`
/// so all block repacks execute in a single batched eval with zero extra syncs.
fn try_repack_q8_to_mxfp8_deferred(
    weight_u32: &MxArray,
    scales_f16: &MxArray,
    w_is_signed: bool,
    pending_eval: &mut Vec<MxArray>,
    pending_bytes: &mut usize,
) -> Result<Option<DiT21Proj>> {
    let mut out_w = std::ptr::null_mut();
    let mut out_s = std::ptr::null_mut();
    // SAFETY: live `MxArray` handles and distinct writable output slots.
    let ok = unsafe {
        sys::mlx_qwen_image_21_q8_to_mxfp8_repack_cuda(
            weight_u32.as_raw_ptr().cast_const(),
            scales_f16.as_raw_ptr().cast_const(),
            w_is_signed,
            &mut out_w,
            &mut out_s,
        )
    };
    if !ok || out_w.is_null() || out_s.is_null() {
        if !out_w.is_null() {
            unsafe { sys::mlx_array_delete(out_w) };
        }
        if !out_s.is_null() {
            unsafe { sys::mlx_array_delete(out_s) };
        }
        return Ok(None);
    }
    let w_arr = MxArray::from_handle(out_w, "q8_to_mxfp8_repack_cuda:w")?;
    let s_arr = MxArray::from_handle(out_s, "q8_to_mxfp8_repack_cuda:s")?;
    push_pending(&w_arr, pending_eval, pending_bytes);
    push_pending(&s_arr, pending_eval, pending_bytes);
    Ok(Some(DiT21Proj::from_cuda_mxfp8(w_arr, s_arr)?))
}

/// Queue a lazy GPU repack of a paired symmetric `Q8_0` `(w0, s0, w1, s1)` into a single
/// concatenated `[N0 + N1, K/4]` Blackwell native MXFP8 (`DiT21Proj::CudaMxfp8`).
#[allow(clippy::too_many_arguments)]
fn try_repack_q8_pair_to_mxfp8_deferred(
    w0_u32: &MxArray,
    s0_f16: &MxArray,
    w1_u32: &MxArray,
    s1_f16: &MxArray,
    w_is_signed: bool,
    pending_eval: &mut Vec<MxArray>,
    pending_bytes: &mut usize,
) -> Result<Option<DiT21Proj>> {
    let mut out_w = std::ptr::null_mut();
    let mut out_s = std::ptr::null_mut();
    // SAFETY: live `MxArray` handles and distinct writable output slots.
    let ok = unsafe {
        sys::mlx_qwen_image_21_q8_pair_to_mxfp8_repack_cuda(
            w0_u32.as_raw_ptr().cast_const(),
            s0_f16.as_raw_ptr().cast_const(),
            w1_u32.as_raw_ptr().cast_const(),
            s1_f16.as_raw_ptr().cast_const(),
            w_is_signed,
            &mut out_w,
            &mut out_s,
        )
    };
    if !ok || out_w.is_null() || out_s.is_null() {
        if !out_w.is_null() {
            unsafe { sys::mlx_array_delete(out_w) };
        }
        if !out_s.is_null() {
            unsafe { sys::mlx_array_delete(out_s) };
        }
        return Ok(None);
    }
    let w_arr = MxArray::from_handle(out_w, "q8_pair_to_mxfp8_repack_cuda:w")?;
    let s_arr = MxArray::from_handle(out_s, "q8_pair_to_mxfp8_repack_cuda:s")?;
    push_pending(&w_arr, pending_eval, pending_bytes);
    push_pending(&s_arr, pending_eval, pending_bytes);
    Ok(Some(DiT21Proj::from_cuda_mxfp8(w_arr, s_arr)?))
}

fn take_gguf_rmsnorm(
    raw_map: &mut HashMap<String, MxArray>,
    weight_key: &str,
    eps: f64,
) -> Result<RMSNorm> {
    let weight = raw_map.remove(weight_key).ok_or_else(|| {
        Error::from_reason(format!(
            "Qwen-Image 2.1 GGUF missing required RMSNorm tensor '{weight_key}'"
        ))
    })?;
    RMSNorm::from_weight(&weight, Some(eps))
}

/// Build a `DiT21Proj` from row-major symmetric `Q8_0` `(weight [N, K/4] u32, scales [N, K/32] f16)`.
fn build_q8_proj(
    weight: MxArray,
    scales: MxArray,
    biases_opt: Option<MxArray>,
    ctx: ProjLoadCtx,
    pending_eval: &mut Vec<MxArray>,
    pending_bytes: &mut usize,
) -> Result<DiT21Proj> {
    let out_features = weight.shape_at(0)?;
    let in_features = weight.shape_at(1)? * 4;

    if ctx.use_splash_q8 {
        let prev_len = pending_eval.len();
        if let Some(sq8) = SplashTiled64Q8Linear::try_repack_from_q8_deferred(
            &weight,
            &scales,
            None,
            pending_eval,
        )? {
            for arr in &pending_eval[prev_len..] {
                *pending_bytes = pending_bytes.saturating_add(arr.nbytes());
            }
            return Ok(DiT21Proj::SplashQ8(sq8));
        }
    }

    if ctx.use_sym_q8_simd
        && out_features >= 64
        && out_features % 64 == 0
        && in_features >= 32
        && in_features % 32 == 0
        && weight.dtype()? == DType::Uint32
        && scales.dtype()? == DType::Float16
    {
        push_pending(&weight, pending_eval, pending_bytes);
        push_pending(&scales, pending_eval, pending_bytes);
        return Ok(DiT21Proj::SymQ8Simd {
            weight_u32: weight,
            scales_f16: scales,
            out_features,
            in_features,
        });
    }

    if ctx.use_cuda_mxfp8
        && out_features >= 16
        && out_features % 16 == 0
        && in_features >= 128
        && in_features % 128 == 0
        && weight.dtype()? == DType::Uint32
        && scales.dtype()? == DType::Float16
        && let Some(mxfp8_proj) =
            try_repack_q8_to_mxfp8_deferred(&weight, &scales, false, pending_eval, pending_bytes)?
    {
        return Ok(mxfp8_proj);
    }

    if ctx.use_cuda_q8
        && out_features >= 2
        && out_features % 2 == 0
        && in_features >= 32
        && in_features % 32 == 0
        && weight.dtype()? == DType::Uint32
        && scales.dtype()? == DType::Float16
    {
        let mut proj = DiT21Proj::CudaQ8 {
            weight_u32: weight,
            scales_f16: scales,
            out_features,
            in_features,
            w_is_signed: false,
        };
        if ctx.use_cuda_signed_q8 {
            proj = proj.into_cuda_signed_q8()?;
        }
        if let DiT21Proj::CudaQ8 {
            weight_u32,
            scales_f16,
            ..
        } = &proj
        {
            push_pending(weight_u32, pending_eval, pending_bytes);
            push_pending(scales_f16, pending_eval, pending_bytes);
        }
        return Ok(proj);
    }

    let quant_biases = match biases_opt {
        Some(b) => b,
        None => {
            let s_dtype = scales.dtype()?;
            let derived = scales
                .astype(DType::Float32)?
                .mul_scalar(-128.0)?
                .astype(s_dtype)?;
            push_pending(&derived, pending_eval, pending_bytes);
            derived
        }
    };
    push_pending(&weight, pending_eval, pending_bytes);
    push_pending(&scales, pending_eval, pending_bytes);
    let ql = QuantizedLinear::new(
        weight,
        scales,
        Some(quant_biases),
        None,
        32,
        8,
        DEFAULT_QUANT_MODE.to_string(),
    )
    .with_q8_symmetric_128(true);
    Ok(DiT21Proj::Quantized(ql))
}

/// Take a single bias-free linear projection `{prefix}.weight` from `raw_map`.
fn take_gguf_proj(
    raw_map: &mut HashMap<String, MxArray>,
    tensor_map: &HashMap<&str, &GgufTensorInfo>,
    tiled_names: &BTreeSet<String>,
    prefix: &str,
    ctx: ProjLoadCtx,
    pending_eval: &mut Vec<MxArray>,
    pending_bytes: &mut usize,
) -> Result<DiT21Proj> {
    let weight_key = format!("{prefix}.weight");
    let w_info = tensor_map.get(weight_key.as_str()).ok_or_else(|| {
        Error::from_reason(format!(
            "Qwen-Image 2.1 GGUF missing required linear weight '{weight_key}'"
        ))
    })?;

    // 1. K-quant / IQ-quant
    if let Some(mode) = gguf_kquant_per_layer_mode(w_info.tensor_type) {
        let layout = if tiled_names.contains(&weight_key) {
            KQuantLayout::Tiled64
        } else {
            KQuantLayout::RowMajor
        };
        let ql = try_build_kquant_quantized_linear(raw_map, prefix, mode, layout, "qwen_image_21")?
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "Failed to build K-quant QuantizedLinear for '{prefix}' ({})",
                    w_info.tensor_type.name()
                ))
            })?;
        raw_map.remove(&weight_key);
        raw_map.remove(&format!("{prefix}.scales"));
        raw_map.remove(&format!("{prefix}.biases"));
        return Ok(DiT21Proj::Quantized(ql));
    }

    // 2. MLX affine block quantization (`Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`)
    if w_info.tensor_type.is_mlx_affine_quantized() {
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
        let biases_opt = raw_map.remove(&format!("{prefix}.biases"));

        if w_info.tensor_type == GgufTensorType::Q8_0 {
            return build_q8_proj(weight, scales, biases_opt, ctx, pending_eval, pending_bytes);
        }

        let (bits, group_size) = match w_info.tensor_type {
            GgufTensorType::Q4_0 | GgufTensorType::Q4_1 => (4, 32),
            GgufTensorType::Q5_0 | GgufTensorType::Q5_1 => (5, 32),
            other => {
                return Err(Error::from_reason(format!(
                    "Unsupported affine GGUF type {} for '{weight_key}'",
                    other.name()
                )));
            }
        };
        let quant_biases = biases_opt.ok_or_else(|| {
            Error::from_reason(format!(
                "GGUF affine load for '{weight_key}' missing biases sidecar"
            ))
        })?;
        let ql = QuantizedLinear::new(
            weight,
            scales,
            Some(quant_biases),
            None,
            group_size,
            bits,
            DEFAULT_QUANT_MODE.to_string(),
        );
        return Ok(DiT21Proj::Quantized(ql));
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
            None,
            group_size,
            bits,
            mode.to_string(),
        );
        return Ok(DiT21Proj::Quantized(ql));
    }

    // 4. Dense unquantized (`BF16`/`F16`/`F32`, already cast to `compute_dtype`)
    match w_info.tensor_type {
        GgufTensorType::BF16 | GgufTensorType::F16 | GgufTensorType::F32 => {
            let weight = raw_map.remove(&weight_key).ok_or_else(|| {
                Error::from_reason(format!(
                    "GGUF dense load for '{weight_key}' missing weight array"
                ))
            })?;
            Ok(DiT21Proj::Standard(Linear::from_weights(&weight, None)?))
        }
        other => Err(Error::from_reason(format!(
            "Unsupported GGUF tensor type {} for Qwen-Image 2.1 linear '{weight_key}'",
            other.name()
        ))),
    }
}

/// Load and row-fuse `to_q`, `to_k`, `to_v` along axis 0 into ONE `[3 * inner_dim, inner_dim]`
/// projection before repacking (falling back to `Split` only if quant types differ across Q/K/V).
#[allow(clippy::too_many_arguments)]
fn take_gguf_fused_qkv(
    raw_map: &mut HashMap<String, MxArray>,
    tensor_map: &HashMap<&str, &GgufTensorInfo>,
    tiled_names: &BTreeSet<String>,
    q_prefix: &str,
    k_prefix: &str,
    v_prefix: &str,
    ctx: ProjLoadCtx,
    pending_eval: &mut Vec<MxArray>,
    pending_bytes: &mut usize,
) -> Result<DiT21QkvProj> {
    let q_key = format!("{q_prefix}.weight");
    let k_key = format!("{k_prefix}.weight");
    let v_key = format!("{v_prefix}.weight");
    let q_ty = tensor_map
        .get(q_key.as_str())
        .ok_or_else(|| Error::from_reason(format!("Qwen-Image 2.1 GGUF missing '{q_key}'")))?
        .tensor_type;
    let k_ty = tensor_map
        .get(k_key.as_str())
        .ok_or_else(|| Error::from_reason(format!("Qwen-Image 2.1 GGUF missing '{k_key}'")))?
        .tensor_type;
    let v_ty = tensor_map
        .get(v_key.as_str())
        .ok_or_else(|| Error::from_reason(format!("Qwen-Image 2.1 GGUF missing '{v_key}'")))?
        .tensor_type;

    // Fast path 1: Uniform Q8_0 -> concat raw (weight_u32, scales_f16) BEFORE repacking to
    // SplashTiled64Q8 or wrapping in SymQ8Simd.
    if q_ty == GgufTensorType::Q8_0 && k_ty == GgufTensorType::Q8_0 && v_ty == GgufTensorType::Q8_0
    {
        let w_q = raw_map
            .remove(&q_key)
            .ok_or_else(|| Error::from_reason(format!("Missing '{q_key}'")))?;
        let w_k = raw_map
            .remove(&k_key)
            .ok_or_else(|| Error::from_reason(format!("Missing '{k_key}'")))?;
        let w_v = raw_map
            .remove(&v_key)
            .ok_or_else(|| Error::from_reason(format!("Missing '{v_key}'")))?;
        let s_q = raw_map
            .remove(&format!("{q_prefix}.scales"))
            .ok_or_else(|| Error::from_reason(format!("Missing '{q_prefix}.scales'")))?;
        let s_k = raw_map
            .remove(&format!("{k_prefix}.scales"))
            .ok_or_else(|| Error::from_reason(format!("Missing '{k_prefix}.scales'")))?;
        let s_v = raw_map
            .remove(&format!("{v_prefix}.scales"))
            .ok_or_else(|| Error::from_reason(format!("Missing '{v_prefix}.scales'")))?;
        let b_q = raw_map.remove(&format!("{q_prefix}.biases"));
        let b_k = raw_map.remove(&format!("{k_prefix}.biases"));
        let b_v = raw_map.remove(&format!("{v_prefix}.biases"));

        let w_cat = MxArray::concatenate_many(vec![&w_q, &w_k, &w_v], Some(0))?;
        let s_cat = MxArray::concatenate_many(vec![&s_q, &s_k, &s_v], Some(0))?;
        let b_cat = match (b_q, b_k, b_v) {
            (Some(bq), Some(bk), Some(bv)) => {
                Some(MxArray::concatenate_many(vec![&bq, &bk, &bv], Some(0))?)
            }
            _ => None,
        };
        let fused = build_q8_proj(w_cat, s_cat, b_cat, ctx, pending_eval, pending_bytes)?;
        return Ok(DiT21QkvProj::Fused(fused));
    }

    // Fast path 2: Uniform dense (`BF16`/`F16`/`F32`, all already cast to `compute_dtype`).
    let is_dense = |t: GgufTensorType| {
        matches!(
            t,
            GgufTensorType::BF16 | GgufTensorType::F16 | GgufTensorType::F32
        )
    };
    if is_dense(q_ty) && is_dense(k_ty) && is_dense(v_ty) {
        let w_q = raw_map
            .remove(&q_key)
            .ok_or_else(|| Error::from_reason(format!("Missing '{q_key}'")))?;
        let w_k = raw_map
            .remove(&k_key)
            .ok_or_else(|| Error::from_reason(format!("Missing '{k_key}'")))?;
        let w_v = raw_map
            .remove(&v_key)
            .ok_or_else(|| Error::from_reason(format!("Missing '{v_key}'")))?;
        let w_cat = MxArray::concatenate_many(vec![&w_q, &w_k, &w_v], Some(0))?;
        push_pending(&w_cat, pending_eval, pending_bytes);
        return Ok(DiT21QkvProj::Fused(DiT21Proj::Standard(
            Linear::from_weights(&w_cat, None)?,
        )));
    }

    // General path: load Q, K, V individually; merge via `QuantizedLinear::concat_rows_slice`
    // whenever all three share a compatible quantized format, else keep `Split`.
    let q = take_gguf_proj(
        raw_map,
        tensor_map,
        tiled_names,
        q_prefix,
        ctx,
        pending_eval,
        pending_bytes,
    )?;
    let k = take_gguf_proj(
        raw_map,
        tensor_map,
        tiled_names,
        k_prefix,
        ctx,
        pending_eval,
        pending_bytes,
    )?;
    let v = take_gguf_proj(
        raw_map,
        tensor_map,
        tiled_names,
        v_prefix,
        ctx,
        pending_eval,
        pending_bytes,
    )?;

    if q_ty == k_ty
        && k_ty == v_ty
        && let (DiT21Proj::Quantized(qq), DiT21Proj::Quantized(qk), DiT21Proj::Quantized(qv)) =
            (&q, &k, &v)
    {
        let prev_len = pending_eval.len();
        if let Some(merged) = QuantizedLinear::concat_rows_slice(&[qq, qk, qv], pending_eval)? {
            for arr in &pending_eval[prev_len..] {
                *pending_bytes = pending_bytes.saturating_add(arr.nbytes());
            }
            return Ok(DiT21QkvProj::Fused(DiT21Proj::Quantized(merged)));
        }
    }

    Ok(DiT21QkvProj::Split { q, k, v })
}

/// Split a fused `img_mlp.gate_up` (`[2 * mlp_hidden, inner_dim]`, rows `[0..mlp_hidden]` = `gate`,
/// rows `[mlp_hidden..2 * mlp_hidden]` = `up`) BEFORE repacking so `mlp_up` can use fused SwiGLU
/// (`forward_prequantized_swiglu_i8out` on NAX or `mlx_qwen_image_21_q8_gemm_simd(..., Some(&gate))`
/// on non-NAX Metal).
fn take_gguf_split_gate_up(
    raw_map: &mut HashMap<String, MxArray>,
    tensor_map: &HashMap<&str, &GgufTensorInfo>,
    tiled_names: &BTreeSet<String>,
    prefix: &str,
    ctx: ProjLoadCtx,
    pending_eval: &mut Vec<MxArray>,
    pending_bytes: &mut usize,
) -> Result<(DiT21Proj, DiT21Proj)> {
    let weight_key = format!("{prefix}.weight");
    let w_info = tensor_map
        .get(weight_key.as_str())
        .ok_or_else(|| Error::from_reason(format!("Qwen-Image 2.1 GGUF missing '{weight_key}'")))?;

    // Fast path 1: Q8_0 -> slice (weight_u32, scales_f16) BEFORE repacking to SplashQ8 / SymQ8Simd.
    if w_info.tensor_type == GgufTensorType::Q8_0 {
        let weight = raw_map
            .remove(&weight_key)
            .ok_or_else(|| Error::from_reason(format!("Missing '{weight_key}'")))?;
        let scales = raw_map
            .remove(&format!("{prefix}.scales"))
            .ok_or_else(|| Error::from_reason(format!("Missing '{prefix}.scales'")))?;
        let biases_opt = raw_map.remove(&format!("{prefix}.biases"));

        let total_rows = weight.shape_at(0)?;
        if total_rows <= 0 || total_rows % 2 != 0 {
            return Err(Error::from_reason(format!(
                "Qwen-Image 2.1 GGUF '{weight_key}' expected even row count, got {total_rows}"
            )));
        }
        let half = total_rows / 2;

        let gate_w = weight.slice_axis(0, 0, half)?;
        let up_w = weight.slice_axis(0, half, total_rows)?;
        let gate_s = scales.slice_axis(0, 0, half)?;
        let up_s = scales.slice_axis(0, half, total_rows)?;
        let (gate_b, up_b) = match biases_opt {
            Some(b) => (
                Some(b.slice_axis(0, 0, half)?),
                Some(b.slice_axis(0, half, total_rows)?),
            ),
            None => (None, None),
        };

        let mlp_gate = build_q8_proj(gate_w, gate_s, gate_b, ctx, pending_eval, pending_bytes)?;
        let mlp_up = build_q8_proj(up_w, up_s, up_b, ctx, pending_eval, pending_bytes)?;
        return Ok((mlp_gate, mlp_up));
    }

    // Fast path 2: Dense (`BF16`/`F16`/`F32`).
    if matches!(
        w_info.tensor_type,
        GgufTensorType::BF16 | GgufTensorType::F16 | GgufTensorType::F32
    ) {
        let weight = raw_map
            .remove(&weight_key)
            .ok_or_else(|| Error::from_reason(format!("Missing '{weight_key}'")))?;
        let total_rows = weight.shape_at(0)?;
        if total_rows <= 0 || total_rows % 2 != 0 {
            return Err(Error::from_reason(format!(
                "Qwen-Image 2.1 GGUF '{weight_key}' expected even row count, got {total_rows}"
            )));
        }
        let half = total_rows / 2;
        let gate_w = weight.slice_axis(0, 0, half)?;
        let up_w = weight.slice_axis(0, half, total_rows)?;
        return Ok((
            DiT21Proj::Standard(Linear::from_weights(&gate_w, None)?),
            DiT21Proj::Standard(Linear::from_weights(&up_w, None)?),
        ));
    }

    // General quantized path (K-quants / non-Q8_0 affine / microscaling): slice via `QuantizedLinear::slice_rows`.
    let combined = take_gguf_proj(
        raw_map,
        tensor_map,
        tiled_names,
        prefix,
        ctx,
        pending_eval,
        pending_bytes,
    )?;
    let DiT21Proj::Quantized(ql) = combined else {
        return Err(Error::from_reason(format!(
            "Unexpected non-quantized projection while splitting '{weight_key}'"
        )));
    };
    let total_rows = ql.get_weight().shape_at(0)?;
    if total_rows <= 0 || total_rows % 2 != 0 {
        return Err(Error::from_reason(format!(
            "Qwen-Image 2.1 GGUF '{weight_key}' expected even row count, got {total_rows}"
        )));
    }
    let half = total_rows / 2;
    let gate_ql = ql.slice_rows(0, half)?;
    let up_ql = ql.slice_rows(half, total_rows)?;
    Ok((DiT21Proj::Quantized(gate_ql), DiT21Proj::Quantized(up_ql)))
}

/// Whether doubling live transformer block activations for `B = 2` batched CFG fits safely within
/// half of the remaining MLX device memory headroom.
///
/// Estimates the extra per-layer live activation + scratch footprint (`x`, `x_mid`, `qkv`,
/// `mlp_gate`, `mlp_up` across a 2× graph working-buffer margin). When `memory_limit_bytes == 0`
/// (limit unavailable), preserves the fast batched path.
fn should_use_batched_cfg_step(
    seq_len: i64,
    inner_dim: i64,
    mlp_hidden: i64,
    elem_bytes: u64,
    memory_limit_bytes: u64,
    active_bytes: u64,
) -> bool {
    if memory_limit_bytes == 0 {
        return true;
    }
    if seq_len <= 0 || inner_dim <= 0 || mlp_hidden <= 0 || elem_bytes == 0 {
        return false;
    }
    let elems_per_token = (inner_dim as u64)
        .saturating_mul(5)
        .saturating_add((mlp_hidden as u64).saturating_mul(2));
    let extra_b2_bytes = (seq_len as u64)
        .saturating_mul(elems_per_token)
        .saturating_mul(elem_bytes)
        .saturating_mul(2);
    let avail = memory_limit_bytes.saturating_sub(active_bytes);
    extra_b2_bytes <= avail / 2
}

#[cfg(test)]
mod batched_cfg_budget_tests {
    use super::should_use_batched_cfg_step;

    #[test]
    fn test_should_use_batched_cfg_step_memory_guard() {
        const GIB: u64 = 1024 * 1024 * 1024;
        // Unknown device limit preserves fast batched path.
        assert!(should_use_batched_cfg_step(4096, 4096, 12288, 2, 0, 0));
        // 1024x1024 (S=4096, ~738 MiB extra): fits easily with 4 GiB headroom.
        assert!(should_use_batched_cfg_step(
            4096,
            4096,
            12288,
            2,
            16 * GIB,
            12 * GIB
        ));
        // 4096x4096 (S=65536, ~11.8 GiB extra): falls back to sequential B=1 on 24 GiB limit.
        assert!(!should_use_batched_cfg_step(
            65536,
            4096,
            12288,
            2,
            24 * GIB,
            8 * GIB
        ));
        // 4096x4096 fits when plenty of headroom remains (e.g. 64 GiB free).
        assert!(should_use_batched_cfg_step(
            65536,
            4096,
            12288,
            2,
            96 * GIB,
            16 * GIB
        ));
    }
}
