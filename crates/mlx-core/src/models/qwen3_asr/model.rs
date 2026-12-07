use std::borrow::Cow;
use std::collections::HashMap;
use std::ffi::CString;
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use mlx_sys as sys;
use napi::bindgen_prelude::*;
use napi::threadsafe_function::ThreadsafeFunction;
use napi_derive::napi;
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};
use uuid::Uuid;

use crate::array::{DType, MxArray, scaled_dot_product_attention};
use crate::engine::persistence::load_all_safetensors;
use crate::model_thread::{ModelThread, ResponseTx};
use crate::nn::{Activations, Embedding, LayerNorm};
#[cfg(test)]
use crate::nn::{Linear, RMSNorm};
use crate::tokenizer::{Qwen3Tokenizer, encode_literal_text};
use crate::transformer::KVCache;
#[cfg(test)]
use crate::transformer::TransformerBlock;
use crate::vision::conv2d::Conv2d;

use super::audio::{FeatureExtractor, GpuAudioFeatures, resample_mono_cow};
use super::config::{
    AudioConfig, ProcessorConfig, Qwen3AsrCaptureOptions, Qwen3AsrCheckpointConfig, Qwen3AsrResult,
    Qwen3AsrStreamOptions, Qwen3AsrTranscribeOptions, TextConfig,
};

const MIN_OUTPUT_TOKENS: usize = 128;
const OUTPUT_TOKENS_PER_AUDIO_SECOND: u64 = 10;
const DEFAULT_STREAM_CHUNK_SECONDS: f64 = 2.0;
const DEFAULT_PROVISIONAL_TOKENS: u32 = 5;
const DEFAULT_UNFIXED_CHUNKS: u32 = 2;
const DEFAULT_STREAM_MAX_TOKENS: u32 = 32;
const MAX_STREAM_AUDIO_WINDOWS: usize = 4;
const MAX_STREAM_PREFIX_TOKENS: usize = 150;
const MAX_STREAM_REPEAT_TOKEN_RUN: usize = 12;
const STREAM_DEGEN_MAX_PERIOD: usize = 6;
const STREAM_DEGEN_MIN_REPEATS: usize = 4;
const STREAM_STALE_REVISIONS: u32 = 4;
const MAX_CONV_CHUNK_BLOCK: usize = 64;
#[cfg(test)]
const KV_CACHE_CHUNK_SIZE: usize = 256;
/// Cap up-front KV decode pre-allocation so a large `max_tokens` budget on a
/// short utterance never eagerly reserves gigabytes of KV buffers.
/// `mlx_qwen3_fused_decode_step` grows KV in `KV_CACHE_CHUNK_SIZE`-row slabs
/// whenever generation exceeds this initial horizon.
const ASR_RESERVE_DECODE_HORIZON: usize = 512;
const FUSED_KV_STACK_CAP: usize = 64;

fn asr_reserve_rows(prompt_positions: usize, max_tokens: usize) -> usize {
    prompt_positions.saturating_add(max_tokens.min(ASR_RESERVE_DECODE_HORIZON))
}

#[derive(Clone, Debug)]
pub(super) struct AsrQuantization {
    pub(super) bits: i32,
    pub(super) group_size: i32,
    pub(super) mode: String,
    pub(super) symmetric_zero_point: Option<i32>,
}

impl AsrQuantization {
    pub(super) fn is_symmetric_q8(&self) -> bool {
        self.mode == "affine"
            && self.bits == 8
            && self.group_size == 32
            && self.symmetric_zero_point == Some(128)
    }
}

#[derive(Clone)]
struct PackedProjection {
    weight: MxArray,
    scales: MxArray,
    biases: Option<MxArray>,
}

impl PackedProjection {
    fn load(
        params: &HashMap<String, MxArray>,
        base: &str,
        quantization: &AsrQuantization,
    ) -> Result<Self> {
        let biases = params.get(&format!("{base}.biases")).cloned();
        if quantization.mode == "affine" && biases.is_none() && !quantization.is_symmetric_q8() {
            return Err(Error::from_reason(
                "Affine Qwen3-ASR packed weight is missing its mandatory biases sidecar",
            ));
        }
        Ok(Self {
            weight: required(params, &format!("{base}.weight"))?.clone(),
            scales: required(params, &format!("{base}.scales"))?.clone(),
            biases,
        })
    }

    fn validate(
        &self,
        base: &str,
        out_features: i64,
        in_features: i64,
        quantization: &AsrQuantization,
    ) -> Result<()> {
        if quantization.group_size <= 0 || quantization.bits <= 0 {
            return Err(Error::from_reason(format!(
                "Qwen3-ASR packed linear {base}: invalid quantization geometry (group_size={}, bits={})",
                quantization.group_size, quantization.bits
            )));
        }
        let group_size = i64::from(quantization.group_size);
        let bits = i64::from(quantization.bits);
        if in_features % group_size != 0 {
            return Err(Error::from_reason(format!(
                "Qwen3-ASR packed linear {base}: input width {in_features} is not divisible by group_size {group_size}"
            )));
        }
        if (in_features * bits) % 32 != 0 {
            return Err(Error::from_reason(format!(
                "Qwen3-ASR packed linear {base}: input width {in_features} is not packable at {bits} bits"
            )));
        }
        let expected_weight = [out_features, in_features * bits / 32];
        let actual_weight = self.weight.shape()?;
        if actual_weight.as_ref() != expected_weight {
            return Err(Error::from_reason(format!(
                "Qwen3-ASR packed linear {base}.weight: expected {expected_weight:?}, got {:?}",
                actual_weight.as_ref()
            )));
        }
        let expected_sidecar = [out_features, in_features / group_size];
        let actual_scales = self.scales.shape()?;
        if actual_scales.as_ref() != expected_sidecar {
            return Err(Error::from_reason(format!(
                "Qwen3-ASR packed linear {base}.scales: expected {expected_sidecar:?}, got {:?}",
                actual_scales.as_ref()
            )));
        }
        match quantization.mode.as_str() {
            "affine" => {
                let scales_dt = self.scales.dtype()?;
                let is_float = |dt| matches!(dt, DType::Float16 | DType::BFloat16 | DType::Float32);
                if let Some(biases) = self.biases.as_ref() {
                    let actual_biases = biases.shape()?;
                    if actual_biases.as_ref() != expected_sidecar {
                        return Err(Error::from_reason(format!(
                            "Qwen3-ASR packed linear {base}.biases: expected {expected_sidecar:?}, got {:?}",
                            actual_biases.as_ref()
                        )));
                    }
                    let biases_dt = biases.dtype()?;
                    if !is_float(scales_dt) || !is_float(biases_dt) {
                        return Err(Error::from_reason(format!(
                            "Qwen3-ASR packed linear {base}: quantized scales ({scales_dt:?}) and biases ({biases_dt:?}) must have floating dtypes"
                        )));
                    }
                } else if quantization.is_symmetric_q8() {
                    if !is_float(scales_dt) {
                        return Err(Error::from_reason(format!(
                            "Qwen3-ASR packed linear {base}: symmetric Q8_0 scales ({scales_dt:?}) must have a floating dtype"
                        )));
                    }
                } else {
                    return Err(Error::from_reason(format!(
                        "Qwen3-ASR packed linear {base}: affine quantized weight is missing .biases"
                    )));
                }
            }
            "mxfp4" | "mxfp8" => {
                if self.biases.is_some() {
                    return Err(Error::from_reason(format!(
                        "Qwen3-ASR packed linear {base}: quantization mode '{}' must not provide .biases",
                        quantization.mode
                    )));
                }
                let scales_dt = self.scales.dtype()?;
                if scales_dt != DType::Uint8 {
                    return Err(Error::from_reason(format!(
                        "Qwen3-ASR packed linear {base}: quantization mode '{}' requires uint8 scales, got {scales_dt:?}",
                        quantization.mode
                    )));
                }
            }
            other => {
                return Err(Error::from_reason(format!(
                    "Qwen3-ASR packed linear {base}: unsupported quantization mode '{other}'"
                )));
            }
        }
        // Construct and immediately drop a lazy dequantize node (zero GPU eval,
        // zero dense copy stored) so pinned MLX's exact mode/dtype/packing
        // guards run unconditionally at load time. For symmetric Q8_0 without
        // stored `.biases`, validate a single-row slice with derived `-128 * s`
        // so we never allocate a full `[vocab, K/32]` bias buffer at load time.
        let mode_c = CString::new(quantization.mode.as_str())
            .map_err(|_| Error::from_reason("Invalid Qwen3-ASR quantization mode"))?;
        let handle = if self.biases.is_none() && quantization.is_symmetric_q8() {
            let w_row = self.weight.slice_axis(0, 0, 1)?;
            let s_row = self.scales.slice_axis(0, 0, 1)?.astype(DType::Float32)?;
            let b_row = s_row.mul_scalar(-128.0)?.astype(DType::Float32)?;
            unsafe {
                sys::mlx_dequantize(
                    w_row.as_raw_ptr(),
                    s_row.as_raw_ptr(),
                    b_row.as_raw_ptr(),
                    quantization.group_size,
                    quantization.bits,
                    -1,
                    mode_c.as_ptr(),
                )
            }
        } else {
            let biases_ptr = self
                .biases
                .as_ref()
                .map_or(ptr::null_mut(), MxArray::as_raw_ptr);
            unsafe {
                sys::mlx_dequantize(
                    self.weight.as_raw_ptr(),
                    self.scales.as_raw_ptr(),
                    biases_ptr,
                    quantization.group_size,
                    quantization.bits,
                    -1,
                    mode_c.as_ptr(),
                )
            }
        };
        let _ = MxArray::from_handle(handle, "qwen3_asr_packed_validate:dequantize")?;
        Ok(())
    }

    fn push_resident(&self, out: &mut Vec<MxArray>) {
        out.push(self.weight.clone());
        out.push(self.scales.clone());
        if let Some(biases) = &self.biases {
            out.push(biases.clone());
        }
    }

    #[cfg(test)]
    fn install(&self, linear: &mut Linear, quantization: &AsrQuantization) -> Result<()> {
        if self.biases.is_none() && quantization.is_symmetric_q8() {
            let s_f32 = self.scales.astype(DType::Float32)?;
            let b_f32 = s_f32.mul_scalar(-128.0)?.astype(DType::Float32)?;
            return linear.load_quantized_mode(
                &self.weight,
                &s_f32,
                Some(&b_f32),
                quantization.group_size,
                quantization.bits,
                &quantization.mode,
            );
        }
        linear.load_quantized_mode(
            &self.weight,
            &self.scales,
            self.biases.as_ref(),
            quantization.group_size,
            quantization.bits,
            &quantization.mode,
        )
    }
}

fn validate_norm_weight(name: &str, weight: &MxArray, expected: i64) -> Result<()> {
    let shape = weight.shape()?;
    if shape.as_ref() != [expected] {
        return Err(Error::from_reason(format!(
            "Qwen3-ASR norm weight {name}: expected [{expected}], got {:?}",
            shape.as_ref()
        )));
    }
    Ok(())
}

fn validate_vector(name: &str, vec: &MxArray, expected: i64) -> Result<()> {
    let shape = vec.shape()?;
    if shape.as_ref() != [expected] {
        return Err(Error::from_reason(format!(
            "Qwen3-ASR vector {name}: expected [{expected}], got {:?}",
            shape.as_ref()
        )));
    }
    Ok(())
}

fn validate_dense_matrix(name: &str, weight: &MxArray, rows: i64, cols: i64) -> Result<()> {
    let shape = weight.shape()?;
    if shape.as_ref() != [rows, cols] {
        return Err(Error::from_reason(format!(
            "Qwen3-ASR matrix {name}: expected [{rows}, {cols}], got {:?}",
            shape.as_ref()
        )));
    }
    Ok(())
}

fn required<'a>(params: &'a HashMap<String, MxArray>, name: &str) -> Result<&'a MxArray> {
    params.get(name).ok_or_else(|| {
        Error::from_reason(format!(
            "Qwen3-ASR checkpoint is missing required tensor {name}"
        ))
    })
}

fn validated_transposed_weight(
    params: &HashMap<String, MxArray>,
    name: &str,
    rows: i64,
    cols: i64,
) -> Result<MxArray> {
    let weight = required(params, name)?;
    validate_dense_matrix(name, weight, rows, cols)?;
    weight.transpose(Some(&[1, 0]))
}

fn validated_vector(
    params: &HashMap<String, MxArray>,
    name: &str,
    expected: i64,
) -> Result<MxArray> {
    let vec = required(params, name)?;
    validate_vector(name, vec, expected)?;
    Ok(vec.clone())
}

fn transposed_weight(params: &HashMap<String, MxArray>, name: &str) -> Result<MxArray> {
    let weight = required(params, name)?;
    if weight.ndim()? != 2 {
        return Err(Error::from_reason(format!(
            "Expected 2D weight for {name}, got shape {:?}",
            weight.shape()?.as_ref()
        )));
    }
    weight.transpose(Some(&[1, 0]))
}

fn conv_gelu(conv: &Conv2d, input: &MxArray) -> Result<MxArray> {
    if let Some(bias) = conv.bias_ref() {
        let out = conv.forward_without_bias(input)?;
        Activations::bias_gelu_exact(&out, bias)
    } else {
        Activations::gelu_exact(&conv.forward(input)?)
    }
}

fn add_bias_residual_layer_norm(
    norm: &LayerNorm,
    x: &MxArray,
    bias: Option<&MxArray>,
    residual: &MxArray,
) -> Result<(MxArray, MxArray)> {
    if let Some(pair) = norm.forward_bias_residual_add(x, bias, residual) {
        return Ok(pair);
    }
    let with_bias = match bias {
        Some(b) => x.add(b)?,
        None => x.clone(),
    };
    let h = residual.add(&with_bias)?;
    let normed = norm.forward(&h)?;
    Ok((h, normed))
}

enum AudioProj {
    Dense(MxArray),
    SymmetricQ8 { weight: MxArray, scales: MxArray },
}

impl AudioProj {
    fn validate_q8_pair<'a>(
        params: &'a HashMap<String, MxArray>,
        base: &str,
        out_features: i64,
        in_features: i64,
    ) -> Result<(&'a MxArray, &'a MxArray)> {
        if params.contains_key(&format!("{base}.biases")) {
            return Err(Error::from_reason(format!(
                "Qwen3-ASR symmetric Q8 audio projection {base} must not provide .biases"
            )));
        }
        if out_features <= 0 || in_features <= 0 || in_features % 32 != 0 {
            return Err(Error::from_reason(format!(
                "Qwen3-ASR symmetric Q8 audio projection {base}: invalid dimensions [{out_features}, {in_features}]"
            )));
        }
        let weight_name = format!("{base}.weight");
        let scales_name = format!("{base}.scales");
        let weight = required(params, &weight_name)?;
        let scales = required(params, &scales_name)?;
        if weight.dtype()? != DType::Uint32 {
            return Err(Error::from_reason(format!(
                "Qwen3-ASR symmetric Q8 audio projection {weight_name}: expected Uint32, got {:?}",
                weight.dtype()?
            )));
        }
        let expected_w = [out_features, in_features / 4];
        let actual_w = weight.shape()?;
        if actual_w.as_ref() != expected_w {
            return Err(Error::from_reason(format!(
                "Qwen3-ASR symmetric Q8 audio projection {weight_name}: expected {expected_w:?}, got {:?}",
                actual_w.as_ref()
            )));
        }
        if scales.dtype()? != DType::Float16 {
            return Err(Error::from_reason(format!(
                "Qwen3-ASR symmetric Q8 audio projection {scales_name}: expected Float16, got {:?}",
                scales.dtype()?
            )));
        }
        let expected_s = [out_features, in_features / 32];
        let actual_s = scales.shape()?;
        if actual_s.as_ref() != expected_s {
            return Err(Error::from_reason(format!(
                "Qwen3-ASR symmetric Q8 audio projection {scales_name}: expected {expected_s:?}, got {:?}",
                actual_s.as_ref()
            )));
        }
        Ok((weight, scales))
    }

    fn load(
        params: &HashMap<String, MxArray>,
        base: &str,
        out_features: i64,
        in_features: i64,
    ) -> Result<Self> {
        if params.contains_key(&format!("{base}.scales")) {
            let (weight, scales) = Self::validate_q8_pair(params, base, out_features, in_features)?;
            return Ok(Self::SymmetricQ8 {
                weight: weight.clone(),
                scales: scales.clone(),
            });
        }
        if params.contains_key(&format!("{base}.biases")) {
            return Err(Error::from_reason(format!(
                "Qwen3-ASR dense audio projection {base} has unexpected .biases sidecar"
            )));
        }
        let weight_t = validated_transposed_weight(
            params,
            &format!("{base}.weight"),
            out_features,
            in_features,
        )?;
        Ok(Self::Dense(weight_t))
    }

    fn load_stacked_qkv(
        params: &HashMap<String, MxArray>,
        prefix: &str,
        d_model: i64,
    ) -> Result<Self> {
        let q_base = format!("{prefix}.q_proj");
        let k_base = format!("{prefix}.k_proj");
        let v_base = format!("{prefix}.v_proj");
        let has_q = params.contains_key(&format!("{q_base}.scales"));
        let has_k = params.contains_key(&format!("{k_base}.scales"));
        let has_v = params.contains_key(&format!("{v_base}.scales"));
        if has_q && has_k && has_v {
            let (q_w, q_s) = Self::validate_q8_pair(params, &q_base, d_model, d_model)?;
            let (k_w, k_s) = Self::validate_q8_pair(params, &k_base, d_model, d_model)?;
            let (v_w, v_s) = Self::validate_q8_pair(params, &v_base, d_model, d_model)?;
            let weight = MxArray::concatenate_many(vec![q_w, k_w, v_w], Some(0))?;
            let scales = MxArray::concatenate_many(vec![q_s, k_s, v_s], Some(0))?;
            return Ok(Self::SymmetricQ8 { weight, scales });
        }
        if has_q || has_k || has_v {
            return Err(Error::from_reason(format!(
                "Qwen3-ASR audio attention {prefix}: mixed quantized and dense Q/K/V projections are not supported"
            )));
        }
        let q_w_name = format!("{q_base}.weight");
        let k_w_name = format!("{k_base}.weight");
        let v_w_name = format!("{v_base}.weight");
        let q_w = required(params, &q_w_name)?;
        let k_w = required(params, &k_w_name)?;
        let v_w = required(params, &v_w_name)?;
        validate_dense_matrix(&q_w_name, q_w, d_model, d_model)?;
        validate_dense_matrix(&k_w_name, k_w, d_model, d_model)?;
        validate_dense_matrix(&v_w_name, v_w, d_model, d_model)?;
        let qkv_weight_t =
            MxArray::concatenate_many(vec![q_w, k_w, v_w], Some(0))?.transpose(Some(&[1, 0]))?;
        Ok(Self::Dense(qkv_weight_t))
    }

    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        match self {
            Self::Dense(weight_t) => x.matmul(weight_t),
            Self::SymmetricQ8 { weight, scales } => {
                let x_dtype = x.dtype()?;
                if x_dtype == DType::BFloat16 {
                    let ndim = x.ndim()?;
                    if ndim >= 2 {
                        let k = x.shape_at(ndim - 1)?;
                        let m = if k > 0 { x.size()? as i64 / k } else { 0 };
                        if crate::accelerator::cuda_ops_available() {
                            if (1..=32).contains(&m) && k >= 32 && k % 32 == 0 {
                                let raw = unsafe {
                                    sys::mlx_affine_q8_few_cuda(
                                        x.as_raw_ptr(),
                                        weight.as_raw_ptr(),
                                        scales.as_raw_ptr(),
                                        ptr::null_mut(),
                                    )
                                };
                                if !raw.is_null() {
                                    return MxArray::from_handle(raw, "audio_proj_q8_few_cuda");
                                }
                            }
                            if (17..=65535).contains(&m)
                                && scales.dtype()? == DType::Float16
                                && k >= 32
                                && k % 32 == 0
                            {
                                let raw = unsafe {
                                    sys::mlx_qwen4_q8_prefill_cuda(
                                        x.as_raw_ptr(),
                                        weight.as_raw_ptr(),
                                        scales.as_raw_ptr(),
                                        ptr::null_mut(),
                                        -1,
                                        false,
                                    )
                                };
                                if !raw.is_null() {
                                    return MxArray::from_handle(raw, "audio_proj_q8_prefill_cuda");
                                }
                            }
                        } else if crate::accelerator::host_has_metal()
                            && (9..=2048).contains(&m)
                            && scales.dtype()? == DType::Float16
                            && k >= 32
                            && k % 32 == 0
                            && unsafe {
                                sys::mlx_metal_is_available() && sys::mlx_metal_is_nax_available()
                            }
                        {
                            let x_2d = if ndim == 2 {
                                x.clone()
                            } else {
                                x.reshape(&[m, k])?
                            };
                            let raw = unsafe {
                                sys::mlx_inkling2_q8_sym_matmul_bf16(
                                    x_2d.as_raw_ptr(),
                                    weight.as_raw_ptr(),
                                    scales.as_raw_ptr(),
                                    false,
                                )
                            };
                            if !raw.is_null() {
                                let out_2d =
                                    MxArray::from_handle(raw, "audio_proj_q8_sym_metal_bf16")?;
                                if ndim == 2 {
                                    return Ok(out_2d);
                                }
                                let mut out_shape = x.shape()?.as_ref().to_vec();
                                out_shape[ndim as usize - 1] = weight.shape_at(0)?;
                                return out_2d.reshape(&out_shape);
                            }
                        }
                    }
                }
                let s_f32 = scales.astype(DType::Float32)?;
                let syn_b = s_f32.mul_scalar(-128.0)?.astype(DType::Float32)?;
                let raw = unsafe {
                    sys::mlx_quantized_matmul(
                        x.as_raw_ptr(),
                        weight.as_raw_ptr(),
                        s_f32.as_raw_ptr(),
                        syn_b.as_raw_ptr(),
                        true,
                        32,
                        8,
                        c"affine".as_ptr(),
                    )
                };
                let out = MxArray::from_handle(raw, "audio_proj_sym_q8_qmm")?;
                if out.dtype()? != x_dtype {
                    out.astype(x_dtype)
                } else {
                    Ok(out)
                }
            }
        }
    }

    fn push_resident(&self, out: &mut Vec<MxArray>) {
        match self {
            Self::Dense(weight_t) => out.push(weight_t.clone()),
            Self::SymmetricQ8 { weight, scales } => {
                out.push(weight.clone());
                out.push(scales.clone());
            }
        }
    }
}

struct AudioAttention {
    /// Pre-stacked QKV projection (dense `[d_model, 3 * d_model]` or symmetric Q8_0).
    qkv_proj: AudioProj,
    /// Pre-stacked `[3 * d_model]` QKV bias.
    qkv_bias: MxArray,
    /// Output projection (dense `[d_model, d_model]` or symmetric Q8_0).
    out_proj: AudioProj,
    /// `[d_model]` output projection bias (fused into downstream LayerNorm).
    out_bias: MxArray,
    num_heads: usize,
    head_dim: usize,
    d_model: usize,
}

impl AudioAttention {
    fn from_params(
        params: &HashMap<String, MxArray>,
        prefix: &str,
        config: &AudioConfig,
    ) -> Result<Self> {
        let d_model = config.d_model as i64;
        let qkv_proj = AudioProj::load_stacked_qkv(params, prefix, d_model)?;
        let q_b_name = format!("{prefix}.q_proj.bias");
        let k_b_name = format!("{prefix}.k_proj.bias");
        let v_b_name = format!("{prefix}.v_proj.bias");
        let q_b = required(params, &q_b_name)?;
        let k_b = required(params, &k_b_name)?;
        let v_b = required(params, &v_b_name)?;
        validate_vector(&q_b_name, q_b, d_model)?;
        validate_vector(&k_b_name, k_b, d_model)?;
        validate_vector(&v_b_name, v_b, d_model)?;
        let qkv_bias = MxArray::concatenate_many(vec![q_b, k_b, v_b], Some(0))?;
        let out_proj = AudioProj::load(params, &format!("{prefix}.out_proj"), d_model, d_model)?;
        let out_bias = validated_vector(params, &format!("{prefix}.out_proj.bias"), d_model)?;
        Ok(Self {
            qkv_proj,
            qkv_bias,
            out_proj,
            out_bias,
            num_heads: config.encoder_attention_heads,
            head_dim: config.d_model / config.encoder_attention_heads,
            d_model: config.d_model,
        })
    }

    fn push_resident(&self, out: &mut Vec<MxArray>) {
        self.qkv_proj.push_resident(out);
        out.push(self.qkv_bias.clone());
        self.out_proj.push_resident(out);
        out.push(self.out_bias.clone());
    }

    /// Hoisted QKV matmul + batched window SDPA + hoisted `out_proj` matmul
    /// (without `out_bias`, which the caller fuses into `final_layer_norm`).
    fn forward_without_out_bias(&self, hidden: &MxArray, window_len: usize) -> Result<MxArray> {
        let total = hidden.shape_at(0)? as usize;
        let d = self.d_model as i64;
        let h = self.num_heads as i64;
        let hd = self.head_dim as i64;
        let scale = 1.0 / (self.head_dim as f64).sqrt();

        let qkv = self.qkv_proj.forward(hidden)?.add(&self.qkv_bias)?;
        let parts = qkv.split_sections(&[d, 2 * d], -1)?;
        let (q, k, v) = (&parts[0], &parts[1], &parts[2]);

        let attended = if total <= window_len {
            let t = total as i64;
            let q = q.reshape(&[1, t, h, hd])?.transpose(Some(&[0, 2, 1, 3]))?;
            let k = k.reshape(&[1, t, h, hd])?.transpose(Some(&[0, 2, 1, 3]))?;
            let v = v.reshape(&[1, t, h, hd])?.transpose(Some(&[0, 2, 1, 3]))?;
            scaled_dot_product_attention(&q, &k, &v, scale, None)?
                .transpose(Some(&[0, 2, 1, 3]))?
                .reshape(&[t, d])?
        } else {
            let full_count = total / window_len;
            let rem = total % window_len;
            let full_tokens = (full_count * window_len) as i64;
            let fc = full_count as i64;
            let wl = window_len as i64;

            if rem == 0 {
                let q_full = q
                    .reshape(&[fc, wl, h, hd])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let k_full = k
                    .reshape(&[fc, wl, h, hd])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let v_full = v
                    .reshape(&[fc, wl, h, hd])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                scaled_dot_product_attention(&q_full, &k_full, &v_full, scale, None)?
                    .transpose(Some(&[0, 2, 1, 3]))?
                    .reshape(&[full_tokens, d])?
            } else {
                let q_full = q
                    .slice_axis(0, 0, full_tokens)?
                    .reshape(&[fc, wl, h, hd])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let k_full = k
                    .slice_axis(0, 0, full_tokens)?
                    .reshape(&[fc, wl, h, hd])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let v_full = v
                    .slice_axis(0, 0, full_tokens)?
                    .reshape(&[fc, wl, h, hd])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let out_full =
                    scaled_dot_product_attention(&q_full, &k_full, &v_full, scale, None)?
                        .transpose(Some(&[0, 2, 1, 3]))?
                        .reshape(&[full_tokens, d])?;

                let t = total as i64;
                let r = rem as i64;
                let q_rem = q
                    .slice_axis(0, full_tokens, t)?
                    .reshape(&[1, r, h, hd])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let k_rem = k
                    .slice_axis(0, full_tokens, t)?
                    .reshape(&[1, r, h, hd])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let v_rem = v
                    .slice_axis(0, full_tokens, t)?
                    .reshape(&[1, r, h, hd])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let out_rem = scaled_dot_product_attention(&q_rem, &k_rem, &v_rem, scale, None)?
                    .transpose(Some(&[0, 2, 1, 3]))?
                    .reshape(&[r, d])?;

                MxArray::concatenate(&out_full, &out_rem, 0)?
            }
        };
        self.out_proj.forward(&attended)
    }
}

struct AudioEncoderLayer {
    self_attn: AudioAttention,
    self_attn_layer_norm: LayerNorm,
    fc1: AudioProj,
    fc1_bias: MxArray,
    fc2: AudioProj,
    fc2_bias: MxArray,
    final_layer_norm: LayerNorm,
}

impl AudioEncoderLayer {
    fn from_params(
        params: &HashMap<String, MxArray>,
        layer: usize,
        config: &AudioConfig,
    ) -> Result<Self> {
        let prefix = format!("audio_tower.layers.{layer}");
        let d_model = config.d_model as i64;
        let ffn_dim = config.encoder_ffn_dim as i64;
        let layer_norm = |name: &str| -> Result<LayerNorm> {
            let w_name = format!("{prefix}.{name}.weight");
            let b_name = format!("{prefix}.{name}.bias");
            let weight = required(params, &w_name)?;
            let bias = required(params, &b_name)?;
            validate_norm_weight(&w_name, weight, d_model)?;
            validate_vector(&b_name, bias, d_model)?;
            LayerNorm::from_weights(weight, Some(bias), Some(1e-5))
        };
        Ok(Self {
            self_attn: AudioAttention::from_params(params, &format!("{prefix}.self_attn"), config)?,
            self_attn_layer_norm: layer_norm("self_attn_layer_norm")?,
            fc1: AudioProj::load(params, &format!("{prefix}.fc1"), ffn_dim, d_model)?,
            fc1_bias: validated_vector(params, &format!("{prefix}.fc1.bias"), ffn_dim)?,
            fc2: AudioProj::load(params, &format!("{prefix}.fc2"), d_model, ffn_dim)?,
            fc2_bias: validated_vector(params, &format!("{prefix}.fc2.bias"), d_model)?,
            final_layer_norm: layer_norm("final_layer_norm")?,
        })
    }

    fn push_resident(&self, out: &mut Vec<MxArray>) {
        self.self_attn.push_resident(out);
        out.push(self.self_attn_layer_norm.get_weight());
        out.push(self.self_attn_layer_norm.get_bias());
        self.fc1.push_resident(out);
        out.push(self.fc1_bias.clone());
        self.fc2.push_resident(out);
        out.push(self.fc2_bias.clone());
        out.push(self.final_layer_norm.get_weight());
        out.push(self.final_layer_norm.get_bias());
    }
}

pub(super) struct AudioTower {
    conv2d1: Conv2d,
    conv2d2: Conv2d,
    conv2d3: Conv2d,
    conv_out_weight_t: MxArray,
    layers: Vec<AudioEncoderLayer>,
    ln_post: LayerNorm,
    proj1: AudioProj,
    proj1_bias: MxArray,
    proj2: AudioProj,
    proj2_bias: MxArray,
    positional_embedding: MxArray,
    dtype: DType,
    config: AudioConfig,
}

impl AudioTower {
    pub(super) fn from_params(
        params: &HashMap<String, MxArray>,
        config: AudioConfig,
    ) -> Result<Self> {
        let conv = |name: &str| -> Result<Conv2d> {
            Conv2d::new(
                required(params, &format!("audio_tower.{name}.weight"))?,
                Some(required(params, &format!("audio_tower.{name}.bias"))?),
                Some(vec![2, 2]),
                Some(vec![1, 1]),
                Some(vec![1, 1]),
                Some(1),
            )
        };
        let layers = (0..config.encoder_layers)
            .map(|layer| AudioEncoderLayer::from_params(params, layer, &config))
            .collect::<Result<Vec<_>>>()?;
        let ln_post = LayerNorm::from_weights(
            required(params, "audio_tower.ln_post.weight")?,
            Some(required(params, "audio_tower.ln_post.bias")?),
            Some(1e-5),
        )?;

        let half = config.d_model / 2;
        let increment = (10_000.0f32).ln() / (half - 1) as f32;
        let mut position = Vec::with_capacity(config.max_position_embeddings * config.d_model);
        for pos in 0..config.max_position_embeddings {
            for channel in 0..half {
                position.push((pos as f32 * (-increment * channel as f32).exp()).sin());
            }
            for channel in 0..half {
                position.push((pos as f32 * (-increment * channel as f32).exp()).cos());
            }
        }
        let dtype = required(params, "audio_tower.conv2d1.weight")?.dtype()?;
        let positional_embedding = MxArray::from_float32(
            &position,
            &[config.max_position_embeddings as i64, config.d_model as i64],
        )?
        .astype(dtype)?;

        let d_model = config.d_model as i64;
        let output_dim = config.output_dim as i64;
        Ok(Self {
            conv2d1: conv("conv2d1")?,
            conv2d2: conv("conv2d2")?,
            conv2d3: conv("conv2d3")?,
            conv_out_weight_t: transposed_weight(params, "audio_tower.conv_out.weight")?,
            layers,
            ln_post,
            proj1: AudioProj::load(params, "multi_modal_projector.linear_1", d_model, d_model)?,
            proj1_bias: validated_vector(params, "multi_modal_projector.linear_1.bias", d_model)?,
            proj2: AudioProj::load(
                params,
                "multi_modal_projector.linear_2",
                output_dim,
                d_model,
            )?,
            proj2_bias: validated_vector(
                params,
                "multi_modal_projector.linear_2.bias",
                output_dim,
            )?,
            positional_embedding,
            dtype,
            config,
        })
    }

    fn input_dtype(&self) -> DType {
        self.dtype
    }

    fn resident_weight_arrays(&self) -> Vec<MxArray> {
        let mut out = Vec::with_capacity(18 + self.layers.len() * 16);
        for conv in [&self.conv2d1, &self.conv2d2, &self.conv2d3] {
            out.push(conv.weight());
            if let Some(bias) = conv.bias() {
                out.push(bias);
            }
        }
        out.push(self.conv_out_weight_t.clone());
        out.push(self.positional_embedding.clone());
        for layer in &self.layers {
            layer.push_resident(&mut out);
        }
        out.push(self.ln_post.get_weight());
        out.push(self.ln_post.get_bias());
        self.proj1.push_resident(&mut out);
        out.push(self.proj1_bias.clone());
        self.proj2.push_resident(&mut out);
        out.push(self.proj2_bias.clone());
        out
    }

    fn post_cnn_length(mut length: usize) -> usize {
        for _ in 0..3 {
            length = if length == 0 { 0 } else { (length - 1) / 2 + 1 };
        }
        length
    }

    /// Conv2d stem + `conv_out` + sinusoidal positional embeddings for one chunk block.
    fn run_conv_block(&self, block: &MxArray) -> Result<(MxArray, usize)> {
        let block_chunks = block.shape_at(0)?;
        let hidden = conv_gelu(&self.conv2d1, block)?;
        let hidden = conv_gelu(&self.conv2d2, &hidden)?;
        let hidden = conv_gelu(&self.conv2d3, &hidden)?;
        let time_steps = hidden.shape_at(2)?;
        if time_steps as usize > self.config.max_position_embeddings {
            return Err(Error::from_reason(format!(
                "CNN produced {time_steps} positions, above configured maximum {}",
                self.config.max_position_embeddings
            )));
        }
        let channels = hidden.shape_at(3)?;
        let frequencies = hidden.shape_at(1)?;
        let hidden = hidden.transpose(Some(&[0, 2, 3, 1]))?.reshape(&[
            block_chunks,
            time_steps,
            channels * frequencies,
        ])?;
        let projected = hidden
            .matmul(&self.conv_out_weight_t)?
            .add(&self.positional_embedding.slice_axis(0, 0, time_steps)?)?;
        Ok((projected, time_steps as usize))
    }

    fn forward(&self, features: GpuAudioFeatures) -> Result<MxArray> {
        let chunk_len = self.config.n_window * 2;
        if features.num_mels != self.config.num_mel_bins
            || !features.padded_frames.is_multiple_of(chunk_len)
        {
            return Err(Error::from_reason(
                "Feature shape does not satisfy the Qwen3-ASR audio tower contract",
            ));
        }
        let num_chunks = features.padded_frames / chunk_len;
        if num_chunks == 0 || features.valid_frames == 0 {
            return Err(Error::from_reason(
                "Audio produced no valid encoder positions",
            ));
        }
        let input = if features.features.dtype()? == self.dtype {
            features.features
        } else {
            features.features.astype(self.dtype)?
        };

        // Run Conv2d in bounded blocks for long audio (> 64s) with 1-block async
        // pipelining on Metal; short clips (<= 64s) take a single zero-sync pass.
        let conv_block = self
            .config
            .conv_chunksize
            .unwrap_or(MAX_CONV_CHUNK_BLOCK)
            .clamp(1, MAX_CONV_CHUNK_BLOCK);
        let (mut hidden, post_chunk) = if num_chunks <= conv_block {
            self.run_conv_block(&input)?
        } else {
            let use_metal_pipe = crate::accelerator::host_has_metal();
            let mut blocks = Vec::with_capacity(num_chunks.div_ceil(conv_block));
            let mut post_chunk = 0usize;
            let mut in_flight: Option<MxArray> = None;
            for start in (0..num_chunks).step_by(conv_block) {
                let end = (start + conv_block).min(num_chunks);
                let slice = input.slice_axis(0, start as i64, end as i64)?;
                let (cur, steps) = self.run_conv_block(&slice)?;
                post_chunk = steps;
                if use_metal_pipe {
                    MxArray::async_eval_arrays(&[&cur]);
                    if let Some(prev) = in_flight.replace(cur) {
                        prev.eval();
                        blocks.push(prev);
                    }
                } else {
                    cur.eval();
                    blocks.push(cur);
                }
            }
            if let Some(last) = in_flight {
                blocks.push(last);
            }
            let refs: Vec<&MxArray> = blocks.iter().collect();
            (MxArray::concatenate_many(refs, Some(0))?, post_chunk)
        };

        // Zero-copy chunk packing: every chunk before the final active chunk
        // has full `post_chunk` valid positions, so reshaping `[num_chunks,
        // post_chunk, d_model]` -> `[num_chunks * post_chunk, d_model]` and
        // slicing the trailing padded frames is identical to per-chunk concat.
        let used_chunks = features.valid_frames.div_ceil(chunk_len).min(num_chunks);
        let last_valid = features
            .valid_frames
            .saturating_sub((used_chunks - 1) * chunk_len)
            .min(chunk_len);
        let last_post = Self::post_cnn_length(last_valid).min(post_chunk);
        let total_valid = (used_chunks - 1) * post_chunk + last_post;
        if total_valid == 0 {
            return Err(Error::from_reason(
                "Audio produced no valid encoder positions",
            ));
        }
        let flat_total = num_chunks * post_chunk;
        hidden = hidden.reshape(&[flat_total as i64, self.config.d_model as i64])?;
        if total_valid < flat_total {
            hidden = hidden.slice_axis(0, 0, total_valid as i64)?;
        }

        let ratio = self.config.n_window_infer / chunk_len;
        let window_len = post_chunk * ratio;
        if window_len == 0 {
            return Err(Error::from_reason(
                "Audio attention window resolved to zero",
            ));
        }

        let post = if self.layers.is_empty() {
            self.ln_post.forward(&hidden)?
        } else {
            let mut normed = self.layers[0].self_attn_layer_norm.forward(&hidden)?;
            for (index, layer) in self.layers.iter().enumerate() {
                let attn_mm = layer
                    .self_attn
                    .forward_without_out_bias(&normed, window_len)?;
                let (h_mid, mlp_in) = add_bias_residual_layer_norm(
                    &layer.final_layer_norm,
                    &attn_mm,
                    Some(&layer.self_attn.out_bias),
                    &hidden,
                )?;
                let fc1_mm = layer.fc1.forward(&mlp_in)?;
                let activated = Activations::bias_gelu_exact(&fc1_mm, &layer.fc1_bias)?;
                let fc2_mm = layer.fc2.forward(&activated)?;
                let next_norm = if index + 1 < self.layers.len() {
                    &self.layers[index + 1].self_attn_layer_norm
                } else {
                    &self.ln_post
                };
                let (h_next, normed_next) = add_bias_residual_layer_norm(
                    next_norm,
                    &fc2_mm,
                    Some(&layer.fc2_bias),
                    &h_mid,
                )?;
                hidden = h_next;
                normed = normed_next;
            }
            normed
        };

        let p1_mm = self.proj1.forward(&post)?;
        let p1_act = Activations::bias_gelu_exact(&p1_mm, &self.proj1_bias)?;
        self.proj2.forward(&p1_act)?.add(&self.proj2_bias)
    }
}

fn asr_prefix_tokens(tokenizer: &Qwen3Tokenizer, prompt: Option<&str>) -> Result<Vec<u32>> {
    let mut ids = tokenizer.encode_sync("<|im_start|>", Some(false))?;
    // Keep the role and newline in the same ordinary-text fragment so whitespace
    // merges remain identical to the original template for normal prompts.
    ids.extend(encode_literal_text(
        tokenizer.inner(),
        &format!("system\n{}", prompt.unwrap_or_default()),
    )?);
    ids.extend(
        tokenizer.encode_sync("<|im_end|>\n<|im_start|>user\n<|audio_start|>", Some(false))?,
    );
    Ok(ids)
}

fn asr_suffix_text(language: Option<&str>) -> String {
    let mut suffix = "<|audio_end|><|im_end|>\n<|im_start|>assistant\n".to_string();
    if let Some(language) = language {
        suffix.push_str("language ");
        suffix.push_str(language);
        suffix.push_str("<asr_text>");
    }
    suffix
}

/// Decode rate over the tokens read after the first one: `decode_ms` starts
/// at the first read, which waits for the prefill.
fn tokens_after_first_per_second(tokens_read: usize, decode_ms: f64) -> f64 {
    if decode_ms > 0.0 {
        tokens_read.saturating_sub(1) as f64 * 1_000.0 / decode_ms
    } else {
        0.0
    }
}

/// Owned handle to a prebuilt C++ fused Qwen3 decoder plan (pre-stacked QKV &
/// Gate+Up weights, pre-transposed dense weights, cached norm epsilon).
struct Qwen3FusedPlan {
    raw: *mut sys::mlx_qwen3_fused_plan,
}

// SAFETY: `mlx_qwen3_fused_plan` is immutable after creation and owned solely
// by the ASR model thread; destruction runs on drop via `mlx_qwen3_fused_plan_destroy`.
unsafe impl Send for Qwen3FusedPlan {}

impl Drop for Qwen3FusedPlan {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { sys::mlx_qwen3_fused_plan_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

pub(super) struct TextDecoder {
    embedding: Embedding,
    fused_plan: Qwen3FusedPlan,
    config: TextConfig,
    #[cfg_attr(not(test), allow(dead_code))]
    is_quantized: bool,
    #[cfg(test)]
    layers: Vec<TransformerBlock>,
    #[cfg(test)]
    final_norm: RMSNorm,
}

impl TextDecoder {
    fn num_layers(&self) -> usize {
        self.config.num_hidden_layers
    }

    /// Unconditional production validation of every `TextDecoder` norm, dense
    /// projection, packed projection, and embedding/tied `lm_head` tensor
    /// before building `mlx_qwen3_fused_plan`.
    fn validate_params(
        params: &HashMap<String, MxArray>,
        config: &TextConfig,
        quantization: Option<&AsrQuantization>,
    ) -> Result<()> {
        if !config.tie_word_embeddings {
            return Err(Error::from_reason(
                "Only tied Qwen3-ASR text embeddings are currently supported",
            ));
        }
        let vocab_size = config.vocab_size as i64;
        let hidden_size = config.hidden_size as i64;
        let q_dim = (config.num_attention_heads * config.head_dim) as i64;
        let kv_dim = (config.num_key_value_heads * config.head_dim) as i64;
        let head_dim = config.head_dim as i64;
        let intermediate_size = config.intermediate_size as i64;

        if let Some(q) = quantization {
            let emb = PackedProjection::load(params, "language_model.embed_tokens", q)?;
            emb.validate("language_model.embed_tokens", vocab_size, hidden_size, q)?;
        } else {
            let emb = required(params, "language_model.embed_tokens.weight")?;
            validate_dense_matrix(
                "language_model.embed_tokens.weight",
                emb,
                vocab_size,
                hidden_size,
            )?;
        }
        validate_norm_weight(
            "language_model.norm.weight",
            required(params, "language_model.norm.weight")?,
            hidden_size,
        )?;

        for index in 0..config.num_hidden_layers {
            let prefix = format!("language_model.layers.{index}");
            for (suffix, dim) in [
                ("input_layernorm.weight", hidden_size),
                ("post_attention_layernorm.weight", hidden_size),
                ("self_attn.q_norm.weight", head_dim),
                ("self_attn.k_norm.weight", head_dim),
            ] {
                let name = format!("{prefix}.{suffix}");
                validate_norm_weight(&name, required(params, &name)?, dim)?;
            }
            for (suffix, out_dim, in_dim) in [
                ("self_attn.q_proj", q_dim, hidden_size),
                ("self_attn.k_proj", kv_dim, hidden_size),
                ("self_attn.v_proj", kv_dim, hidden_size),
                ("self_attn.o_proj", hidden_size, q_dim),
                ("mlp.gate_proj", intermediate_size, hidden_size),
                ("mlp.up_proj", intermediate_size, hidden_size),
                ("mlp.down_proj", hidden_size, intermediate_size),
            ] {
                let base = format!("{prefix}.{suffix}");
                if let Some(q) = quantization {
                    let packed = PackedProjection::load(params, &base, q)?;
                    packed.validate(&base, out_dim, in_dim, q)?;
                } else {
                    let weight_name = format!("{base}.weight");
                    validate_dense_matrix(
                        &weight_name,
                        required(params, &weight_name)?,
                        out_dim,
                        in_dim,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn from_params(
        params: &HashMap<String, MxArray>,
        config: TextConfig,
        quantization: Option<AsrQuantization>,
    ) -> Result<(Self, Vec<MxArray>)> {
        Self::validate_params(params, &config, quantization.as_ref())?;
        let num_layers = config.num_hidden_layers;
        let is_quantized = quantization.is_some();
        let mut live_weights = Vec::with_capacity(4 + num_layers * 10);

        let final_norm_weight = required(params, "language_model.norm.weight")?;
        let final_norm_dtype = final_norm_weight.dtype()?;

        let packed_embedding = quantization
            .as_ref()
            .map(|q| PackedProjection::load(params, "language_model.embed_tokens", q))
            .transpose()?;
        let embedding = if let (Some(quantization), Some(packed)) =
            (quantization.as_ref(), packed_embedding.as_ref())
        {
            let mut embedding =
                Embedding::new_uninitialized(config.vocab_size as u32, config.hidden_size as u32)?;
            embedding.load_quantized_packed(
                &packed.weight,
                &packed.scales,
                packed.biases.as_ref(),
                quantization.group_size,
                quantization.bits,
                &quantization.mode,
            )?;
            if quantization.is_symmetric_q8() && packed.biases.is_none() {
                embedding.set_packed_output_dtype(final_norm_dtype);
            }
            embedding
        } else {
            Embedding::from_weight(required(params, "language_model.embed_tokens.weight")?)?
        };
        live_weights.extend(embedding.resident_weight_arrays());
        live_weights.push(final_norm_weight.clone());

        let mut layer_weight_ptrs: Vec<*mut sys::mlx_array> = Vec::with_capacity(num_layers * 11);
        let mut quant_scale_ptrs: Vec<*mut sys::mlx_array> =
            Vec::with_capacity(if is_quantized { num_layers * 7 } else { 0 });
        let mut quant_bias_ptrs: Vec<*mut sys::mlx_array> =
            Vec::with_capacity(if is_quantized { num_layers * 7 } else { 0 });
        // Keep packed projections alive until `mlx_qwen3_fused_plan_create` returns.
        let mut owned_packed: Vec<PackedProjection> =
            Vec::with_capacity(if is_quantized { num_layers * 7 } else { 0 });

        #[cfg(test)]
        let mut test_layers = Vec::with_capacity(num_layers);

        for index in 0..num_layers {
            let prefix = format!("language_model.layers.{index}");
            let input_norm_w = required(params, &format!("{prefix}.input_layernorm.weight"))?;
            let post_attn_norm_w =
                required(params, &format!("{prefix}.post_attention_layernorm.weight"))?;
            let q_norm_w = required(params, &format!("{prefix}.self_attn.q_norm.weight"))?;
            let k_norm_w = required(params, &format!("{prefix}.self_attn.k_norm.weight"))?;

            live_weights.push(input_norm_w.clone());
            live_weights.push(post_attn_norm_w.clone());
            live_weights.push(q_norm_w.clone());
            live_weights.push(k_norm_w.clone());

            #[cfg(test)]
            let mut test_layer = TransformerBlock::new(
                config.hidden_size as u32,
                config.num_attention_heads as u32,
                config.num_key_value_heads as u32,
                config.intermediate_size as u32,
                config.rms_norm_eps,
                Some(config.rope_parameters.rope_theta),
                Some(true),
                Some(config.head_dim as u32),
            )?;

            if let Some(quantization) = quantization.as_ref() {
                let q = PackedProjection::load(
                    params,
                    &format!("{prefix}.self_attn.q_proj"),
                    quantization,
                )?;
                let k = PackedProjection::load(
                    params,
                    &format!("{prefix}.self_attn.k_proj"),
                    quantization,
                )?;
                let v = PackedProjection::load(
                    params,
                    &format!("{prefix}.self_attn.v_proj"),
                    quantization,
                )?;
                let o = PackedProjection::load(
                    params,
                    &format!("{prefix}.self_attn.o_proj"),
                    quantization,
                )?;
                let gate = PackedProjection::load(
                    params,
                    &format!("{prefix}.mlp.gate_proj"),
                    quantization,
                )?;
                let up =
                    PackedProjection::load(params, &format!("{prefix}.mlp.up_proj"), quantization)?;
                let down = PackedProjection::load(
                    params,
                    &format!("{prefix}.mlp.down_proj"),
                    quantization,
                )?;

                // `mlx_qwen3_fused_plan_create` stacks & evaluates q/k/v and gate/up;
                // only `o` and `down` stay unstacked and need explicit materialization.
                o.push_resident(&mut live_weights);
                down.push_resident(&mut live_weights);

                #[cfg(test)]
                {
                    q.install(test_layer.self_attn.q_proj_mut(), quantization)?;
                    k.install(test_layer.self_attn.k_proj_mut(), quantization)?;
                    v.install(test_layer.self_attn.v_proj_mut(), quantization)?;
                    o.install(test_layer.self_attn.o_proj_mut(), quantization)?;
                    gate.install(test_layer.mlp.gate_proj_mut(), quantization)?;
                    up.install(test_layer.mlp.up_proj_mut(), quantization)?;
                    down.install(test_layer.mlp.down_proj_mut(), quantization)?;
                }

                let base = owned_packed.len();
                owned_packed.extend([q, k, v, o, gate, up, down]);
                let projs = &owned_packed[base..base + 7];

                layer_weight_ptrs.extend([
                    input_norm_w.handle.0,
                    post_attn_norm_w.handle.0,
                    projs[0].weight.handle.0,
                    projs[1].weight.handle.0,
                    projs[2].weight.handle.0,
                    projs[3].weight.handle.0,
                    q_norm_w.handle.0,
                    k_norm_w.handle.0,
                    projs[4].weight.handle.0,
                    projs[5].weight.handle.0,
                    projs[6].weight.handle.0,
                ]);
                for proj in projs {
                    quant_scale_ptrs.push(proj.scales.handle.0);
                    quant_bias_ptrs
                        .push(proj.biases.as_ref().map_or(ptr::null_mut(), |b| b.handle.0));
                }
            } else {
                let w_q = required(params, &format!("{prefix}.self_attn.q_proj.weight"))?;
                let w_k = required(params, &format!("{prefix}.self_attn.k_proj.weight"))?;
                let w_v = required(params, &format!("{prefix}.self_attn.v_proj.weight"))?;
                let w_o = required(params, &format!("{prefix}.self_attn.o_proj.weight"))?;
                let w_gate = required(params, &format!("{prefix}.mlp.gate_proj.weight"))?;
                let w_up = required(params, &format!("{prefix}.mlp.up_proj.weight"))?;
                let w_down = required(params, &format!("{prefix}.mlp.down_proj.weight"))?;

                // `w_q/k/v` and `w_gate/up` are stacked & materialized inside
                // `mlx_qwen3_fused_plan_create`; only `w_o` and `w_down` remain
                // direct references to the checkpoint tensors.
                live_weights.push(w_o.clone());
                live_weights.push(w_down.clone());

                layer_weight_ptrs.extend([
                    input_norm_w.handle.0,
                    post_attn_norm_w.handle.0,
                    w_q.handle.0,
                    w_k.handle.0,
                    w_v.handle.0,
                    w_o.handle.0,
                    q_norm_w.handle.0,
                    k_norm_w.handle.0,
                    w_gate.handle.0,
                    w_up.handle.0,
                    w_down.handle.0,
                ]);

                #[cfg(test)]
                {
                    test_layer.self_attn.set_q_proj_weight(w_q)?;
                    test_layer.self_attn.set_k_proj_weight(w_k)?;
                    test_layer.self_attn.set_v_proj_weight(w_v)?;
                    test_layer.self_attn.set_o_proj_weight(w_o)?;
                    test_layer.mlp.set_gate_proj_weight(w_gate)?;
                    test_layer.mlp.set_up_proj_weight(w_up)?;
                    test_layer.mlp.set_down_proj_weight(w_down)?;
                    test_layer.mlp.finalize_gate_up()?;
                }
            }

            #[cfg(test)]
            {
                test_layer.self_attn.set_q_norm_weight(q_norm_w)?;
                test_layer.self_attn.set_k_norm_weight(k_norm_w)?;
                test_layer.set_input_layernorm_weight(input_norm_w)?;
                test_layer.set_post_attention_layernorm_weight(post_attn_norm_w)?;
                test_layers.push(test_layer);
            }
        }

        let mode_cstr = quantization
            .as_ref()
            .map(|q| {
                CString::new(q.mode.as_str())
                    .map_err(|_| Error::from_reason("Invalid Qwen3-ASR quantization mode"))
            })
            .transpose()?;
        let (emb_w_ptr, emb_s_ptr, emb_b_ptr, group_size, bits) =
            if let (Some(q), Some(packed)) = (quantization.as_ref(), packed_embedding.as_ref()) {
                (
                    packed.weight.handle.0,
                    packed.scales.handle.0,
                    packed
                        .biases
                        .as_ref()
                        .map_or(ptr::null_mut(), |b| b.handle.0),
                    q.group_size,
                    q.bits,
                )
            } else {
                let dense_emb = required(params, "language_model.embed_tokens.weight")?;
                (dense_emb.handle.0, ptr::null_mut(), ptr::null_mut(), 0, 0)
            };

        let raw_plan = unsafe {
            sys::mlx_qwen3_fused_plan_create(
                emb_w_ptr,
                emb_s_ptr,
                emb_b_ptr,
                layer_weight_ptrs.as_ptr(),
                if quant_scale_ptrs.is_empty() {
                    ptr::null()
                } else {
                    quant_scale_ptrs.as_ptr()
                },
                if quant_bias_ptrs.is_empty() {
                    ptr::null()
                } else {
                    quant_bias_ptrs.as_ptr()
                },
                group_size,
                bits,
                mode_cstr.as_ref().map_or(ptr::null(), |m| m.as_ptr()),
                num_layers as i32,
                final_norm_weight.handle.0,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                config.tie_word_embeddings,
                config.hidden_size as i32,
                config.num_attention_heads as i32,
                config.num_key_value_heads as i32,
                config.head_dim as i32,
                config.intermediate_size as i32,
                config.rope_parameters.rope_theta as f32,
                config.rms_norm_eps as f32,
            )
        };
        drop(owned_packed);
        drop(packed_embedding);
        if raw_plan.is_null() {
            return Err(Error::from_reason(
                "Failed to construct fused Qwen3-ASR decoder plan",
            ));
        }

        #[cfg(test)]
        let final_norm = RMSNorm::from_weight(final_norm_weight, Some(config.rms_norm_eps))?;

        Ok((
            Self {
                embedding,
                fused_plan: Qwen3FusedPlan { raw: raw_plan },
                config,
                is_quantized,
                #[cfg(test)]
                layers: test_layers,
                #[cfg(test)]
                final_norm,
            },
            live_weights,
        ))
    }

    #[cfg(test)]
    fn embed_prompt(
        &self,
        tokenizer: &Qwen3Tokenizer,
        audio: &MxArray,
        prompt: Option<&str>,
        language: Option<&str>,
    ) -> Result<MxArray> {
        let prefix_ids = asr_prefix_tokens(tokenizer, prompt)?;
        let suffix_ids = tokenizer.encode_sync(&asr_suffix_text(language), Some(false))?;
        self.embed_prompt_ids(audio, &prefix_ids, &suffix_ids)
    }

    fn embed_prompt_ids(
        &self,
        audio: &MxArray,
        prefix_ids: &[u32],
        suffix_ids: &[u32],
    ) -> Result<MxArray> {
        let prefix_embed = self.embed_token_ids(prefix_ids)?;
        let embed_dtype = prefix_embed.dtype()?;
        let audio_embed = self.reshape_audio_matching(audio, embed_dtype)?;
        let suffix_embed = self.embed_token_ids(suffix_ids)?;
        MxArray::concatenate_many(vec![&prefix_embed, &audio_embed, &suffix_embed], Some(1))
    }

    fn embed_token_ids(&self, ids: &[u32]) -> Result<MxArray> {
        if ids.is_empty() {
            return Err(Error::from_reason(
                "Qwen3-ASR cannot embed an empty token sequence",
            ));
        }
        let array = MxArray::from_uint32(ids, &[1, ids.len() as i64])?;
        self.embedding.forward(&array)
    }

    fn reshape_audio_matching(&self, audio: &MxArray, target_dtype: DType) -> Result<MxArray> {
        let reshaped = audio.reshape(&[1, audio.shape_at(0)?, self.config.hidden_size as i64])?;
        if reshaped.dtype()? != target_dtype {
            reshaped.astype(target_dtype)
        } else {
            Ok(reshaped)
        }
    }

    fn embed_stream_prefix(
        &self,
        tokenizer: &Qwen3Tokenizer,
        prompt: Option<&str>,
    ) -> Result<MxArray> {
        self.embed_token_ids(&asr_prefix_tokens(tokenizer, prompt)?)
    }

    fn embed_stream_suffix(
        &self,
        tokenizer: &Qwen3Tokenizer,
        language: Option<&str>,
        transcript_prefix: &[u32],
    ) -> Result<MxArray> {
        let suffix = asr_suffix_text(language);
        let mut ids = tokenizer.encode_sync(&suffix, Some(false))?;
        ids.extend_from_slice(transcript_prefix);
        self.embed_token_ids(&ids)
    }

    /// Record or pre-size KV capacity for `total_rows` (prompt + expected
    /// generation) rounded up to `KVCache`'s 256-row slab size so neither
    /// prefill nor decode triggers a mid-utterance KV reallocation. Empty
    /// caches defer buffer allocation until prefill computes each layer's
    /// actual K/V dtypes; already-allocated streaming caches grow immediately
    /// in their own existing dtype.
    fn reserve_caches(&self, caches: &mut [KVCache], total_rows: usize) -> Result<()> {
        let rows_i64 = i64::try_from(total_rows)
            .map_err(|_| Error::from_reason("KV cache reservation overflows i64"))?;
        for cache in caches.iter_mut() {
            cache.reserve(rows_i64)?;
        }
        Ok(())
    }

    /// Single-FFI fused Qwen3 step over the prebuilt `Qwen3FusedPlan` (both
    /// dense BF16 and packed quantized checkpoints, for prefill and decode).
    fn run_fused_step(
        &self,
        input_ids: Option<&MxArray>,
        input_embeds: Option<&MxArray>,
        kv: &mut FusedKv,
    ) -> Result<MxArray> {
        let num_layers = self.num_layers();
        if kv.keys.len() != num_layers || kv.values.len() != num_layers {
            return Err(Error::from_reason(format!(
                "Qwen3-ASR KV cache layer count ({}/{}) does not match decoder ({num_layers})",
                kv.keys.len(),
                kv.values.len()
            )));
        }
        let rope_offsets = MxArray::from_int32(&[kv.cache_idx], &[1])?;
        let kv_buffers_exclusive = kv
            .keys
            .iter()
            .chain(kv.values.iter())
            .flatten()
            .all(|arr| Arc::strong_count(&arr.handle) == 1);

        let mut stack_k_in = [ptr::null_mut(); FUSED_KV_STACK_CAP];
        let mut stack_v_in = [ptr::null_mut(); FUSED_KV_STACK_CAP];
        let mut stack_k_out = [ptr::null_mut(); FUSED_KV_STACK_CAP];
        let mut stack_v_out = [ptr::null_mut(); FUSED_KV_STACK_CAP];
        let mut heap_k_in;
        let mut heap_v_in;
        let mut heap_k_out;
        let mut heap_v_out;
        let (k_in, v_in, k_out, v_out): (
            &mut [*mut sys::mlx_array],
            &mut [*mut sys::mlx_array],
            &mut [*mut sys::mlx_array],
            &mut [*mut sys::mlx_array],
        ) = if num_layers <= FUSED_KV_STACK_CAP {
            (
                &mut stack_k_in[..num_layers],
                &mut stack_v_in[..num_layers],
                &mut stack_k_out[..num_layers],
                &mut stack_v_out[..num_layers],
            )
        } else {
            heap_k_in = vec![ptr::null_mut(); num_layers];
            heap_v_in = vec![ptr::null_mut(); num_layers];
            heap_k_out = vec![ptr::null_mut(); num_layers];
            heap_v_out = vec![ptr::null_mut(); num_layers];
            (
                &mut heap_k_in,
                &mut heap_v_in,
                &mut heap_k_out,
                &mut heap_v_out,
            )
        };

        for i in 0..num_layers {
            k_in[i] = kv.keys[i]
                .as_ref()
                .map_or(ptr::null_mut(), |arr| arr.handle.0);
            v_in[i] = kv.values[i]
                .as_ref()
                .map_or(ptr::null_mut(), |arr| arr.handle.0);
        }

        let mut out_logits = ptr::null_mut();
        let mut next_cache_idx = 0i32;
        let ok = unsafe {
            sys::mlx_qwen3_fused_decode_step(
                self.fused_plan.raw,
                input_ids.map_or(ptr::null_mut(), |arr| arr.handle.0),
                input_embeds.map_or(ptr::null_mut(), |arr| arr.handle.0),
                k_in.as_ptr(),
                v_in.as_ptr(),
                kv.cache_idx,
                rope_offsets.handle.0,
                ptr::null_mut(),
                /*last_token_only=*/ true,
                kv_buffers_exclusive,
                kv.min_kv_capacity,
                ptr::null_mut(),
                &mut out_logits,
                k_out.as_mut_ptr(),
                v_out.as_mut_ptr(),
                &mut next_cache_idx,
            )
        };

        if !ok
            || out_logits.is_null()
            || k_out.iter().any(|p| p.is_null())
            || v_out.iter().any(|p| p.is_null())
        {
            unsafe {
                if !out_logits.is_null() {
                    sys::mlx_array_delete(out_logits);
                }
                for &p in k_out.iter().chain(v_out.iter()) {
                    if !p.is_null() {
                        sys::mlx_array_delete(p);
                    }
                }
            }
            return Err(Error::from_reason(
                "Fused Qwen3-ASR decoder step returned an error or null output",
            ));
        }

        for (slot, &pointer) in kv.keys.iter_mut().zip(k_out.iter()) {
            if let Some(array) = slot
                && let Some(handle) = Arc::get_mut(&mut array.handle)
            {
                // SAFETY: `pointer` is a freshly allocated, non-null MLX array
                // handle owned by this call and `handle` is uniquely owned.
                unsafe { handle.overwrite(pointer) };
                continue;
            }
            *slot = Some(MxArray::from_handle(pointer, "qwen3_asr_fused_kv_key")?);
        }
        for (slot, &pointer) in kv.values.iter_mut().zip(v_out.iter()) {
            if let Some(array) = slot
                && let Some(handle) = Arc::get_mut(&mut array.handle)
            {
                // SAFETY: `pointer` is a freshly allocated, non-null MLX array
                // handle owned by this call and `handle` is uniquely owned.
                unsafe { handle.overwrite(pointer) };
                continue;
            }
            *slot = Some(MxArray::from_handle(pointer, "qwen3_asr_fused_kv_value")?);
        }
        kv.cache_idx = next_cache_idx;
        kv.min_kv_capacity = 0;
        MxArray::from_handle(out_logits, "qwen3_asr_fused_logits")?
            .reshape(&[self.config.vocab_size as i64])
    }

    /// Fused prefill for both one-shot (`offset == 0`) and streaming
    /// (`offset > 0`) revisions using native `"causal"` SDPA and last-token
    /// slicing before `final_norm` in a single FFI call.
    fn prefill(&self, embeddings: &MxArray, caches: &mut [KVCache]) -> Result<MxArray> {
        if caches.len() != self.num_layers() {
            return Err(Error::from_reason(format!(
                "Qwen3-ASR decoder cache count ({}) does not match layer count ({})",
                caches.len(),
                self.num_layers()
            )));
        }
        let mut kv = FusedKv::take(caches)?;
        let result = self.run_fused_step(None, Some(embeddings), &mut kv);
        kv.restore(caches);
        result
    }

    /// One C++ graph-construction call for the entire decoder token using the
    /// prebuilt `Qwen3FusedPlan` (zero weight-pointer packing or `Arc` clones).
    fn decode_fused(&self, token: &MxArray, kv: &mut FusedKv) -> Result<MxArray> {
        let input_ids = token.reshape(&[1, 1])?;
        self.run_fused_step(Some(&input_ids), None, kv)
    }
}

/// Decoder KV state in the layout the fused C++ token step reads and writes.
/// Taken from the dense prefill's `KVCache`s and handed back afterwards so
/// streaming revisions can keep trimming the same buffers.
struct FusedKv {
    keys: Vec<Option<MxArray>>,
    values: Vec<Option<MxArray>>,
    cache_idx: i32,
    min_kv_capacity: i32,
}

impl FusedKv {
    fn take(caches: &mut [KVCache]) -> Result<Self> {
        let mut keys = Vec::with_capacity(caches.len());
        let mut values = Vec::with_capacity(caches.len());
        let mut offset = None;
        let mut min_kv_capacity = 0i32;
        for cache in caches.iter_mut() {
            let pending = i32::try_from(cache.pending_rows())
                .map_err(|_| Error::from_reason("KV cache reservation overflows i32"))?;
            let (key, value, cache_offset) = std::mem::take(cache).into_parts();
            if offset.is_some_and(|expected| expected != cache_offset) {
                return Err(Error::from_reason(
                    "Qwen3-ASR prefill produced inconsistent layer cache offsets",
                ));
            }
            offset = Some(cache_offset);
            if key.is_none() || value.is_none() {
                min_kv_capacity = min_kv_capacity.max(pending);
            }
            keys.push(key);
            values.push(value);
        }
        Ok(Self {
            keys,
            values,
            cache_idx: offset.unwrap_or(0),
            min_kv_capacity,
        })
    }

    fn restore(self, caches: &mut [KVCache]) {
        for ((cache, key), value) in caches.iter_mut().zip(self.keys).zip(self.values) {
            if let Some(key) = key {
                cache.set_keys(key);
            }
            if let Some(value) = value {
                cache.set_values(value);
            }
            cache.set_offset(self.cache_idx);
            if cache.keys_ref().is_none() && self.min_kv_capacity > 0 {
                let _ = cache.reserve(i64::from(self.min_kv_capacity));
            }
        }
    }
}

#[derive(Clone)]
struct EncodedAudioWindow {
    embeddings: MxArray,
    positions: usize,
}

struct StreamingState {
    /// Samples waiting for the next public streaming revision.
    pending_samples: Vec<f32>,
    /// Samples in the current incomplete encoder-local-attention window.
    current_window_samples: Vec<f32>,
    options: Qwen3AsrStreamOptions,
    processed_samples: usize,
    revision: u32,
    /// Complete raw decoder history, including the detected-language prefix.
    raw_token_ids: Vec<u32>,
    /// Materialized outputs for completed 8-second audio encoder windows.
    encoder_windows: Vec<EncodedAudioWindow>,
    /// Completed windows already represented by `stable_cache_positions`.
    cached_encoder_windows: usize,
    /// Longest decoder prefix that is unchanged at the next revision.
    stable_cache_positions: i32,
    decoder_caches: Vec<KVCache>,
    /// A fresh audio/text anchor is required after a degenerate decode.
    recovery_pending: bool,
    stagnant_revisions: u32,
    /// Whether the most recent rolling decode exhausted its token budget.
    last_reached_max_tokens: bool,
    /// At most one native capture worker may feed a streaming session at a time.
    capture_active: bool,
    /// Dropping the public stream wrapper must wait for its capture worker.
    remove_after_capture: bool,
}

impl StreamingState {
    /// Build an isolated final-decode transaction. Encoder outputs are
    /// immutable MLX arrays and can share handles, while decoder caches use
    /// in-place buffers and must be rebuilt from the stable audio/text state.
    fn finalization_copy(&self, decoder_layers: usize) -> Self {
        Self {
            pending_samples: self.pending_samples.clone(),
            current_window_samples: self.current_window_samples.clone(),
            options: self.options.clone(),
            processed_samples: self.processed_samples,
            revision: self.revision,
            raw_token_ids: self.raw_token_ids.clone(),
            encoder_windows: self.encoder_windows.clone(),
            cached_encoder_windows: 0,
            stable_cache_positions: 0,
            decoder_caches: (0..decoder_layers).map(|_| KVCache::new()).collect(),
            recovery_pending: self.recovery_pending,
            stagnant_revisions: self.stagnant_revisions,
            last_reached_max_tokens: self.last_reached_max_tokens,
            capture_active: false,
            remove_after_capture: self.remove_after_capture,
        }
    }
}

struct Qwen3AsrInner {
    config: Qwen3AsrCheckpointConfig,
    feature_extractor: FeatureExtractor,
    audio_tower: AudioTower,
    text_decoder: TextDecoder,
    tokenizer: Arc<Qwen3Tokenizer>,
    asr_text_marker_ids: Vec<u32>,
    streams: HashMap<String, StreamingState>,
    stream_cancellations: HashMap<String, Arc<AtomicBool>>,
    cancelled: Arc<AtomicBool>,
    shutdown: Arc<AtomicBool>,
}

/// Everything whose lifetime must match the model thread rather than the
/// JavaScript model wrapper. A `Qwen3AsrStream` owns a cloned command sender,
/// so it can intentionally keep the thread and its multi-gigabyte weights
/// alive after `Qwen3AsrModel` is collected. Keep the cache-limit registration
/// here as well so the process-wide budget accounts for those resident weights
/// until the final model/stream/capture sender closes.
struct Qwen3AsrThreadState {
    inner: Option<Qwen3AsrInner>,
    _cache_limit_guard: Option<crate::cache_limit::CacheLimitGuard>,
}

#[derive(Clone, Copy, Debug)]
enum GreedyDecodeMode {
    MetalAsyncOverlap,
    BatchedSync,
    SequentialSync,
}

fn greedy_decode_with_mode(
    eos_token_id: &[u32],
    check_cancelled: impl Fn() -> Result<()>,
    first_logits: &MxArray,
    max_tokens: usize,
    mode: GreedyDecodeMode,
    mut step: impl FnMut(&MxArray) -> Result<MxArray>,
) -> Result<(Vec<u32>, Option<u32>, Instant)> {
    let mut generated = Vec::with_capacity(max_tokens);
    if max_tokens == 0 {
        return Ok((generated, None, Instant::now()));
    }
    let mut next = Qwen3AsrInner::argmax_token_id(first_logits)?;
    match mode {
        GreedyDecodeMode::MetalAsyncOverlap => {
            MxArray::async_eval_arrays(&[&next]);
            let mut first_token_at = None;
            for index in 0..max_tokens {
                check_cancelled()?;
                let scheduled = if index + 1 < max_tokens {
                    let logits = step(&next)?;
                    let following = Qwen3AsrInner::argmax_token_id(&logits)?;
                    MxArray::async_eval_arrays(&[&following]);
                    Some(following)
                } else {
                    next.eval();
                    None
                };
                let token = next.item_at_uint32(0)?;
                let first_token_at = *first_token_at.get_or_insert_with(Instant::now);
                if eos_token_id.contains(&token) {
                    return Ok((generated, Some(token), first_token_at));
                }
                generated.push(token);
                match scheduled {
                    Some(following) => next = following,
                    None => break,
                }
            }
            Ok((generated, None, first_token_at.unwrap_or_else(Instant::now)))
        }
        GreedyDecodeMode::BatchedSync => {
            // Read token 0 immediately so TTFT (`prefill_ms`) stays exact and
            // immediate EOS pays zero extra steps.
            check_cancelled()?;
            let tok0 = next.item_at_uint32(0)?;
            let first_token_at = Instant::now();
            if eos_token_id.contains(&tok0) {
                return Ok((generated, Some(tok0), first_token_at));
            }
            generated.push(tok0);

            let target_batch = if max_tokens <= 32 { 2 } else { 4 };
            while generated.len() < max_tokens {
                check_cancelled()?;
                let remaining = max_tokens - generated.len();
                let batch = remaining.min(target_batch);
                let mut pending = Vec::with_capacity(batch);
                for _ in 0..batch {
                    let logits = step(&next)?;
                    next = Qwen3AsrInner::argmax_token_id(&logits)?;
                    pending.push(next.clone());
                }
                let refs: Vec<&MxArray> = pending.iter().collect();
                MxArray::eval_arrays_with_context(&refs, "qwen3_asr_greedy_decode_batch")?;
                for tok_arr in pending {
                    let token = tok_arr.item_at_uint32(0)?;
                    if eos_token_id.contains(&token) {
                        return Ok((generated, Some(token), first_token_at));
                    }
                    generated.push(token);
                }
            }
            Ok((generated, None, first_token_at))
        }
        GreedyDecodeMode::SequentialSync => {
            let mut first_token_at = None;
            for index in 0..max_tokens {
                check_cancelled()?;
                let token = next.item_at_uint32(0)?;
                let first_token_at = *first_token_at.get_or_insert_with(Instant::now);
                if eos_token_id.contains(&token) {
                    return Ok((generated, Some(token), first_token_at));
                }
                generated.push(token);
                if index + 1 < max_tokens {
                    let logits = step(&next)?;
                    next = Qwen3AsrInner::argmax_token_id(&logits)?;
                }
            }
            Ok((generated, None, first_token_at.unwrap_or_else(Instant::now)))
        }
    }
}

impl Qwen3AsrInner {
    fn check_cancelled(&self) -> Result<()> {
        if self.shutdown.load(Ordering::Acquire) || self.cancelled.load(Ordering::Acquire) {
            Err(Error::from_reason("ASR operation cancelled"))
        } else {
            Ok(())
        }
    }

    fn argmax_token_id(logits: &MxArray) -> Result<MxArray> {
        let idx = logits.argmax(-1, Some(false))?;
        if idx.dtype()? == DType::Uint32 {
            Ok(idx)
        } else {
            idx.astype(DType::Uint32)
        }
    }

    /// Greedy decode with one token of GPU/CPU overlap on Metal, and adaptive
    /// multi-step synchronous batching on CUDA.
    ///
    /// - On Metal (`host_has_metal()`), the graph for token `t+1` is built from
    ///   the lazy argmax of token `t` and submitted via `async_eval_arrays`
    ///   before reading token `t`, hiding host dispatch behind GPU execution.
    /// - On CUDA (`cuda_ops_available()`), reading each token one-by-one forces
    ///   a `cudaEventSynchronize` + ~3 ms CPU graph-record/update bubble per
    ///   token while the GPU sits idle. After reading token 0 immediately (to
    ///   keep TTFT / `prefill_ms` exact and catch immediate EOS), we chain
    ///   4–8 greedy steps into a single synchronous `eval_arrays_with_context`
    ///   call: MLX's CUDA command encoder flushes every ~100 ops, overlapping
    ///   graph recording and `cudaGraphExecUpdate` for later tokens in the
    ///   batch with GPU execution of earlier tokens without using cross-stream
    ///   `async_eval`.
    /// - On CPU, tokens are evaluated one-by-one synchronously.
    ///
    /// Returns the generated tokens (EOS excluded), the EOS token that ended
    /// generation, if any, and when the first token was read.
    fn greedy_decode(
        &self,
        first_logits: &MxArray,
        max_tokens: usize,
        step: impl FnMut(&MxArray) -> Result<MxArray>,
    ) -> Result<(Vec<u32>, Option<u32>, Instant)> {
        let mode = if crate::accelerator::host_has_metal() {
            GreedyDecodeMode::MetalAsyncOverlap
        } else if crate::accelerator::cuda_ops_available() {
            GreedyDecodeMode::BatchedSync
        } else {
            GreedyDecodeMode::SequentialSync
        };
        greedy_decode_with_mode(
            &self.config.eos_token_id,
            || self.check_cancelled(),
            first_logits,
            max_tokens,
            mode,
            step,
        )
    }

    fn transcribe(
        &mut self,
        audio: Vec<f32>,
        options: Qwen3AsrTranscribeOptions,
        revision: u32,
        is_final: bool,
        provisional_tokens: u32,
    ) -> Result<Qwen3AsrResult> {
        self.check_cancelled()?;
        let total_start = Instant::now();
        let source_rate = options
            .sample_rate
            .unwrap_or(self.feature_extractor.sample_rate());
        if source_rate == 0 {
            return Err(Error::from_reason("sample_rate must be greater than zero"));
        }
        let audio_seconds = audio.len() as f64 / source_rate as f64;
        let feature_start = Instant::now();
        validate_audio_samples(&audio)?;
        let language = resolve_language(options.language.as_deref())?;
        let native_samples = (audio.len() as u64 * self.feature_extractor.sample_rate() as u64
            / source_rate as u64) as usize;
        let valid_frames = self.feature_extractor.output_frames(native_samples);
        let chunk_len = self.audio_tower.config.n_window * 2;
        let audio_positions = (valid_frames / chunk_len) * AudioTower::post_cnn_length(chunk_len)
            + AudioTower::post_cnn_length(valid_frames % chunk_len);
        let prefix_ids = asr_prefix_tokens(&self.tokenizer, options.prompt.as_deref())?;
        let suffix_ids = self
            .tokenizer
            .encode_sync(&asr_suffix_text(language.as_deref()), Some(false))?;
        let prompt_positions = audio_positions + prefix_ids.len() + suffix_ids.len();
        let max_tokens = transcription_token_budget(
            options.max_tokens,
            native_samples,
            self.feature_extractor.sample_rate(),
            self.text_decoder
                .config
                .max_position_embeddings
                .saturating_sub(prompt_positions),
        );
        if prompt_positions + max_tokens > self.text_decoder.config.max_position_embeddings {
            return Err(Error::from_reason(
                "ASR input plus output budget exceeds context capacity",
            ));
        }
        let native_audio =
            resample_mono_cow(&audio, source_rate, self.feature_extractor.sample_rate());
        self.check_cancelled()?;
        let features = extract_features_from_resampled(
            &self.feature_extractor,
            native_audio,
            self.audio_tower.input_dtype(),
        )?;
        let feature_ms = feature_start.elapsed().as_secs_f64() * 1_000.0;
        self.check_cancelled()?;
        let prefill_start = Instant::now();
        let audio_embeddings = self.audio_tower.forward(features)?;

        let prompt_embeddings =
            self.text_decoder
                .embed_prompt_ids(&audio_embeddings, &prefix_ids, &suffix_ids)?;
        let actual_prompt_positions = prompt_embeddings.shape_at(1)? as usize;
        if actual_prompt_positions + max_tokens > self.text_decoder.config.max_position_embeddings {
            return Err(Error::from_reason(format!(
                "ASR input plus output budget exceeds context capacity (prompt {}, maximum {})",
                actual_prompt_positions, self.text_decoder.config.max_position_embeddings
            )));
        }
        let mut caches: Vec<_> = (0..self.text_decoder.num_layers())
            .map(|_| KVCache::new())
            .collect();
        self.text_decoder.reserve_caches(
            &mut caches,
            asr_reserve_rows(actual_prompt_positions, max_tokens),
        )?;

        self.check_cancelled()?;
        let logits = self.text_decoder.prefill(&prompt_embeddings, &mut caches)?;

        let decoder = &self.text_decoder;
        let mut kv = FusedKv::take(&mut caches)?;
        let (mut generated, eos, first_token_at) =
            self.greedy_decode(&logits, max_tokens, |token| {
                decoder.decode_fused(token, &mut kv)
            })?;
        self.check_cancelled()?;
        let prefill_ms = first_token_at.duration_since(prefill_start).as_secs_f64() * 1_000.0;
        let decode_ms = first_token_at.elapsed().as_secs_f64() * 1_000.0;
        // `token_ids` keeps the terminating EOS, as before the overlap rewrite.
        let reached_max_tokens = eos.is_none() && generated.len() == max_tokens;
        generated.extend(eos);

        let raw = self.tokenizer.decode_sync(&generated, true)?;
        let (detected_language, text) = parse_output(&raw, language.as_deref());
        let (stable_text, provisional_text) = if is_final || provisional_tokens == 0 {
            (text.clone(), String::new())
        } else {
            stable_and_provisional(
                &self.tokenizer,
                &generated,
                provisional_tokens as usize,
                language.as_deref(),
                &text,
            )?
        };
        let total_ms = total_start.elapsed().as_secs_f64() * 1_000.0;
        let tokens_per_second = tokens_after_first_per_second(generated.len(), decode_ms);
        Ok(Qwen3AsrResult {
            text,
            stable_text,
            provisional_text,
            language: detected_language,
            token_ids: generated,
            reached_max_tokens,
            audio_seconds,
            segment_audio_seconds: audio_seconds,
            feature_ms,
            prefill_ms,
            decode_ms,
            total_ms,
            tokens_per_second,
            real_time_factor: if audio_seconds > 0.0 {
                total_ms / 1_000.0 / audio_seconds
            } else {
                0.0
            },
            revision,
            is_final,
        })
    }

    fn encode_stream_span(
        &self,
        audio: &[f32],
        source_rate: u32,
        cache_output: bool,
    ) -> Result<(MxArray, f64, f64)> {
        let feature_start = Instant::now();
        let native_audio =
            resample_mono_cow(audio, source_rate, self.feature_extractor.sample_rate());
        let features = extract_features_from_resampled(
            &self.feature_extractor,
            native_audio,
            self.audio_tower.input_dtype(),
        )?;
        let feature_ms = feature_start.elapsed().as_secs_f64() * 1_000.0;

        self.check_cancelled()?;
        let encoder_start = Instant::now();
        let embeddings = self.audio_tower.forward(features)?;
        if cache_output {
            // Completed windows stay cached across revisions: schedule async
            // materialization (non-blocking on Metal) so upstream feature/Conv2d
            // graphs are released without stalling the CPU. Partial windows are
            // never cached and chain straight into decoder prefill lazily.
            MxArray::async_eval_arrays(&[&embeddings]);
        }
        let encoder_ms = encoder_start.elapsed().as_secs_f64() * 1_000.0;
        Ok((embeddings, feature_ms, encoder_ms))
    }

    fn transcribe_stream_revision(
        &mut self,
        state: &mut StreamingState,
        audio: Vec<f32>,
        is_final: bool,
    ) -> Result<Qwen3AsrResult> {
        self.check_cancelled()?;
        let total_start = Instant::now();
        let source_rate = state
            .options
            .sample_rate
            .unwrap_or(self.feature_extractor.sample_rate());
        if source_rate == 0 {
            return Err(Error::from_reason("sample_rate must be greater than zero"));
        }
        let sample_count = audio.len();
        if sample_count == 0 {
            return Err(Error::from_reason(
                "A Qwen3-ASR streaming revision must contain audio",
            ));
        }
        let segment_audio_seconds = sample_count as f64 / source_rate as f64;
        let language = resolve_language(state.options.language.as_deref())?;
        let encoder_window_samples = stream_encoder_window_samples(
            source_rate,
            self.feature_extractor.sample_rate(),
            self.feature_extractor.hop_length(),
            self.audio_tower.config.n_window_infer,
        )?;

        state.current_window_samples.extend(audio);
        let mut feature_ms = 0.0;
        let mut encoder_ms = 0.0;
        while state.current_window_samples.len() >= encoder_window_samples {
            self.check_cancelled()?;
            let remainder = state
                .current_window_samples
                .split_off(encoder_window_samples);
            let complete = std::mem::replace(&mut state.current_window_samples, remainder);
            let (embeddings, span_feature_ms, span_encoder_ms) =
                self.encode_stream_span(&complete, source_rate, true)?;
            let positions = embeddings.shape_at(0)? as usize;
            state.encoder_windows.push(EncodedAudioWindow {
                embeddings,
                positions,
            });
            feature_ms += span_feature_ms;
            encoder_ms += span_encoder_ms;
        }

        let partial_embeddings = if state.current_window_samples.is_empty() {
            None
        } else {
            let (embeddings, span_feature_ms, span_encoder_ms) =
                self.encode_stream_span(&state.current_window_samples, source_rate, false)?;
            feature_ms += span_feature_ms;
            encoder_ms += span_encoder_ms;
            Some(embeddings)
        };

        if state.encoder_windows.len() > MAX_STREAM_AUDIO_WINDOWS {
            let evicted = state.encoder_windows.len() - MAX_STREAM_AUDIO_WINDOWS;
            state.encoder_windows.drain(..evicted);
            for cache in &mut state.decoder_caches {
                cache.reset();
            }
            state.cached_encoder_windows = 0;
            state.stable_cache_positions = 0;
        }

        for cache in &mut state.decoder_caches {
            cache.trim(state.stable_cache_positions);
        }
        if state
            .decoder_caches
            .iter()
            .any(|cache| cache.get_offset() != state.stable_cache_positions)
        {
            return Err(Error::from_reason(
                "Qwen3-ASR streaming cache could not rewind to its stable prefix",
            ));
        }

        let chunk_index = state.revision;
        let provisional_tokens = state
            .options
            .provisional_tokens
            .unwrap_or(DEFAULT_PROVISIONAL_TOKENS) as usize;
        let unfixed_chunks = state
            .options
            .unfixed_chunks
            .unwrap_or(DEFAULT_UNFIXED_CHUNKS);
        let recovering = state.recovery_pending;
        let (raw_prefix_len, transcript_prefix) = if recovering {
            (state.raw_token_ids.len(), &[][..])
        } else {
            stream_transcript_prefix(
                &state.raw_token_ids,
                chunk_index,
                unfixed_chunks,
                provisional_tokens,
                MAX_STREAM_PREFIX_TOKENS,
            )
        };

        let suffix = self.text_decoder.embed_stream_suffix(
            &self.tokenizer,
            language.as_deref(),
            transcript_prefix,
        )?;
        let embed_dtype = suffix.dtype()?;
        let mut pieces = Vec::new();
        let mut next_stable_cache_positions = state.stable_cache_positions;
        if next_stable_cache_positions == 0 {
            let prefix = self
                .text_decoder
                .embed_stream_prefix(&self.tokenizer, state.options.prompt.as_deref())?;
            next_stable_cache_positions += prefix.shape_at(1)? as i32;
            pieces.push(prefix);
        }
        for window in &state.encoder_windows[state.cached_encoder_windows..] {
            pieces.push(
                self.text_decoder
                    .reshape_audio_matching(&window.embeddings, embed_dtype)?,
            );
            next_stable_cache_positions += window.positions as i32;
        }
        if let Some(partial) = &partial_embeddings {
            pieces.push(
                self.text_decoder
                    .reshape_audio_matching(partial, embed_dtype)?,
            );
        }
        pieces.push(suffix);
        let piece_refs = pieces.iter().collect();
        let input_embeddings = MxArray::concatenate_many(piece_refs, Some(1))?;
        let total_positions =
            state.stable_cache_positions as usize + input_embeddings.shape_at(1)? as usize;
        let max_tokens = state
            .options
            .max_tokens
            .unwrap_or(DEFAULT_STREAM_MAX_TOKENS)
            .max(1);
        if total_positions.saturating_add(max_tokens as usize)
            > self.text_decoder.config.max_position_embeddings
        {
            return Err(Error::from_reason(format!(
                "ASR input plus output budget ({total_positions} + {max_tokens}) exceeds model maximum {}",
                self.text_decoder.config.max_position_embeddings
            )));
        }

        self.check_cancelled()?;
        self.text_decoder.reserve_caches(
            &mut state.decoder_caches,
            asr_reserve_rows(total_positions, max_tokens as usize),
        )?;
        let prefill_start = Instant::now();
        let logits = self
            .text_decoder
            .prefill(&input_embeddings, &mut state.decoder_caches)?;

        let max_tokens = max_tokens as usize;
        let decoder = &self.text_decoder;
        // Rows written past `stable_cache_positions` (suffix, transcript
        // prefix, generated tokens, one speculative step) are trimmed at the
        // start of the next revision, so the fused step may write freely.
        let mut kv = FusedKv::take(&mut state.decoder_caches)?;
        let decoded = self.greedy_decode(&logits, max_tokens, |token| {
            decoder.decode_fused(token, &mut kv)
        });
        kv.restore(&mut state.decoder_caches);
        let (mut generated, eos, first_token_at) = decoded?;
        self.check_cancelled()?;
        let prefill_ms =
            encoder_ms + first_token_at.duration_since(prefill_start).as_secs_f64() * 1_000.0;
        let decode_ms = first_token_at.elapsed().as_secs_f64() * 1_000.0;
        let decoded_tokens = generated.len() + usize::from(eos.is_some());
        let reached_max_tokens = eos.is_none() && generated.len() == max_tokens;
        let (repeated_tail, _) = stream_tail_repeat_blocks(&generated, STREAM_DEGEN_MAX_PERIOD);
        let repeat_prefix = if recovering {
            &[][..]
        } else {
            &state.raw_token_ids[..raw_prefix_len]
        };
        let dropped_repeats =
            suppress_repeated_tokens(repeat_prefix, &mut generated, MAX_STREAM_REPEAT_TOKEN_RUN);

        let raw_len_before = state.raw_token_ids.len();
        if recovering {
            state.raw_token_ids = recover_stream_history(
                &self.tokenizer,
                &state.raw_token_ids,
                &generated,
                language.as_deref(),
            )?;
            state.recovery_pending = false;
        } else {
            state.raw_token_ids.truncate(raw_prefix_len);
            state.raw_token_ids.extend_from_slice(&generated);
        }
        let continuation_advance = state.raw_token_ids.len().saturating_sub(raw_len_before);
        if reached_max_tokens && continuation_advance <= 1 {
            state.stagnant_revisions += 1;
        } else {
            state.stagnant_revisions = 0;
        }
        let degenerate = repeated_tail >= STREAM_DEGEN_MIN_REPEATS
            || dropped_repeats >= 8
            || state.stagnant_revisions >= STREAM_STALE_REVISIONS;
        if degenerate && !is_final {
            trim_degenerate_tail(
                &mut state.raw_token_ids,
                STREAM_DEGEN_MAX_PERIOD,
                STREAM_DEGEN_MIN_REPEATS,
            );
            state.encoder_windows.clear();
            state.current_window_samples.clear();
            for cache in &mut state.decoder_caches {
                cache.reset();
            }
            state.cached_encoder_windows = 0;
            state.stable_cache_positions = 0;
            state.recovery_pending = true;
            state.stagnant_revisions = 0;
        }
        state.processed_samples += sample_count;
        state.revision += 1;
        if !state.recovery_pending {
            state.stable_cache_positions = next_stable_cache_positions;
            state.cached_encoder_windows = state.encoder_windows.len();
        }

        let raw = self.tokenizer.decode_sync(&state.raw_token_ids, true)?;
        let (detected_language, text) = parse_output(&raw, language.as_deref());
        let (stable_text, provisional_text) = stream_stable_and_provisional(
            &self.tokenizer,
            &self.asr_text_marker_ids,
            &state.raw_token_ids,
            provisional_tokens,
            chunk_index,
            unfixed_chunks,
            is_final,
            language.as_deref(),
            &text,
        )?;
        let total_ms = total_start.elapsed().as_secs_f64() * 1_000.0;
        state.last_reached_max_tokens = reached_max_tokens;
        Ok(Qwen3AsrResult {
            text,
            stable_text,
            provisional_text,
            language: detected_language,
            token_ids: state.raw_token_ids.clone(),
            reached_max_tokens,
            audio_seconds: state.processed_samples as f64 / source_rate as f64,
            segment_audio_seconds,
            feature_ms,
            prefill_ms,
            decode_ms,
            total_ms,
            tokens_per_second: tokens_after_first_per_second(decoded_tokens, decode_ms),
            real_time_factor: total_ms / 1_000.0 / segment_audio_seconds,
            revision: state.revision,
            is_final,
        })
    }

    fn feed_stream(
        &mut self,
        id: &str,
        samples: Vec<f32>,
        source: StreamFeedSource,
    ) -> Result<Option<Qwen3AsrResult>> {
        self.check_cancelled()?;
        validate_audio_samples(&samples)?;
        let mut state = self
            .streams
            .remove(id)
            .ok_or_else(|| Error::from_reason(format!("Unknown or finished ASR stream {id}")))?;
        let result = (|| {
            validate_stream_feed_source(&state, source)?;
            state.pending_samples.extend(samples);
            let sample_rate = state
                .options
                .sample_rate
                .unwrap_or(self.feature_extractor.sample_rate());
            let chunk_samples = ((stream_chunk_seconds(&state.options)? * sample_rate as f64)
                .round() as usize)
                .max(1);
            let mut latest = None;
            while state.pending_samples.len() >= chunk_samples {
                self.check_cancelled()?;
                let remainder = state.pending_samples.split_off(chunk_samples);
                let audio = std::mem::replace(&mut state.pending_samples, remainder);
                let result = self.transcribe_stream_revision(&mut state, audio, false)?;
                latest = Some(result);
            }
            Ok(latest)
        })();
        self.streams.insert(id.to_string(), state);
        result
    }

    fn prepare_capture(&mut self, id: &str, sample_rate: u32) -> Result<()> {
        let state = self
            .streams
            .get_mut(id)
            .ok_or_else(|| Error::from_reason(format!("Unknown or finished ASR stream {id}")))?;
        prepare_stream_capture(state, sample_rate)
    }

    fn release_capture(&mut self, id: &str) {
        release_capture_registration(&mut self.streams, id);
    }

    fn finish_stream(&mut self, id: &str) -> Result<Qwen3AsrResult> {
        let state = self.streams.get(id).ok_or_else(|| {
            Error::from_reason(format!("Unknown or already finished ASR stream {id}"))
        })?;
        validate_stream_finish(state)?;
        let mut state = self.streams.remove(id).ok_or_else(|| {
            Error::from_reason("stream registration was validated immediately before removal")
        })?;
        let result = if !state.pending_samples.is_empty() {
            let mut transaction = state.finalization_copy(self.text_decoder.num_layers());
            let audio = std::mem::take(&mut transaction.pending_samples);
            self.transcribe_stream_revision(&mut transaction, audio, true)
        } else {
            (|| {
                if state.processed_samples == 0 {
                    return Err(Error::from_reason(
                        "Cannot finish a Qwen3-ASR stream before feeding audio",
                    ));
                }
                let sample_rate = state
                    .options
                    .sample_rate
                    .unwrap_or(self.feature_extractor.sample_rate());
                let language = resolve_language(state.options.language.as_deref())?;
                let raw = self.tokenizer.decode_sync(&state.raw_token_ids, true)?;
                let (detected_language, text) = parse_output(&raw, language.as_deref());
                state.revision += 1;
                Ok(Qwen3AsrResult {
                    stable_text: text.clone(),
                    text,
                    provisional_text: String::new(),
                    language: detected_language,
                    token_ids: state.raw_token_ids.clone(),
                    reached_max_tokens: state.last_reached_max_tokens,
                    audio_seconds: state.processed_samples as f64 / sample_rate as f64,
                    segment_audio_seconds: 0.0,
                    feature_ms: 0.0,
                    prefill_ms: 0.0,
                    decode_ms: 0.0,
                    total_ms: 0.0,
                    tokens_per_second: 0.0,
                    real_time_factor: 0.0,
                    revision: state.revision,
                    is_final: true,
                })
            })()
        };
        if result.is_err() {
            self.streams.insert(id.to_string(), state);
        }
        result
    }
}

fn prepare_stream_capture(state: &mut StreamingState, sample_rate: u32) -> Result<()> {
    if sample_rate == 0 {
        return Err(Error::from_reason(
            "capture sample rate must be greater than zero",
        ));
    }
    if state.capture_active {
        return Err(Error::from_reason(
            "An audio capture is already active for this Qwen3-ASR stream",
        ));
    }
    if !state.pending_samples.is_empty()
        || !state.current_window_samples.is_empty()
        || state.processed_samples != 0
    {
        return Err(Error::from_reason(
            "Audio capture must start before manually feeding an ASR stream",
        ));
    }
    // Core Audio chooses the device's native configuration. Treat that rate as
    // authoritative so the feature extractor resamples the actual signal
    // rather than interpreting (typically) 48 kHz capture as 16 kHz.
    state.options.sample_rate = Some(sample_rate);
    state.capture_active = true;
    Ok(())
}

fn release_stream_capture(state: &mut StreamingState) {
    state.capture_active = false;
}

fn request_stream_removal(streams: &mut HashMap<String, StreamingState>, id: &str) {
    let remove_now = match streams.get_mut(id) {
        Some(state) if state.capture_active => {
            state.remove_after_capture = true;
            false
        }
        Some(_) => true,
        None => false,
    };
    if remove_now {
        streams.remove(id);
    }
}

fn release_capture_registration(streams: &mut HashMap<String, StreamingState>, id: &str) {
    let remove_now = streams.get_mut(id).is_some_and(|state| {
        release_stream_capture(state);
        state.remove_after_capture
    });
    if remove_now {
        streams.remove(id);
    }
}

#[derive(Clone, Copy)]
pub(super) enum StreamFeedSource {
    Public,
    Capture,
}

fn validate_stream_feed_source(state: &StreamingState, source: StreamFeedSource) -> Result<()> {
    if state.capture_active && matches!(source, StreamFeedSource::Public) {
        return Err(Error::from_reason(
            "Cannot manually feed a Qwen3-ASR stream while audio capture is active",
        ));
    }
    Ok(())
}

fn validate_stream_finish(state: &StreamingState) -> Result<()> {
    if state.capture_active {
        return Err(Error::from_reason(
            "Cannot finish a Qwen3-ASR stream while audio capture is active; stop and await the capture before finishing",
        ));
    }
    Ok(())
}

fn validate_audio_samples(samples: &[f32]) -> Result<()> {
    if samples.iter().any(|sample| !sample.is_finite()) {
        return Err(Error::from_reason("audio contains NaN or infinity"));
    }
    Ok(())
}

/// Extract GPU mel features from `resample_mono_cow` output: when the sample
/// rate matched (`Cow::Borrowed`), inputs were already validated by
/// `validate_audio_samples` at entry; when resampling ran (`Cow::Owned`),
/// windowed-sinc gain on extreme finite inputs can overflow `f32::MAX`, so run
/// `extract_gpu`'s finite check before submitting to GPU FFT.
fn extract_features_from_resampled(
    extractor: &FeatureExtractor,
    native_audio: Cow<'_, [f32]>,
    target_dtype: DType,
) -> Result<GpuAudioFeatures> {
    match native_audio {
        Cow::Borrowed(slice) => extractor.extract_gpu_prevalidated(slice, target_dtype),
        Cow::Owned(resampled) => extractor.extract_gpu(&resampled, target_dtype),
    }
    .map_err(Error::from_reason)
}

/// The remaining context caps the scaled budget only while it still allows the
/// 128 floor. Below that the budget stays uncut, so the caller's context check
/// rejects the request instead of returning a few tokens of a long clip.
fn transcription_token_budget(
    requested: Option<u32>,
    native_samples: usize,
    native_rate: u32,
    remaining_context: usize,
) -> usize {
    if let Some(requested) = requested {
        return requested.max(1) as usize;
    }
    let scaled = (native_samples as u64 * OUTPUT_TOKENS_PER_AUDIO_SECOND)
        .div_ceil(u64::from(native_rate)) as usize;
    let budget = scaled.max(MIN_OUTPUT_TOKENS);
    if remaining_context >= MIN_OUTPUT_TOKENS {
        budget.min(remaining_context)
    } else {
        budget
    }
}

fn stream_chunk_seconds(options: &Qwen3AsrStreamOptions) -> Result<f64> {
    let seconds = options
        .chunk_seconds
        .unwrap_or(DEFAULT_STREAM_CHUNK_SECONDS);
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err(Error::from_reason(
            "chunk_seconds must be finite and positive",
        ));
    }
    Ok(seconds)
}

fn stream_encoder_window_samples(
    source_rate: u32,
    native_rate: u32,
    hop_length: usize,
    window_frames: usize,
) -> Result<usize> {
    if source_rate == 0 || native_rate == 0 || hop_length == 0 || window_frames == 0 {
        return Err(Error::from_reason(
            "Qwen3-ASR streaming encoder window configuration must be non-zero",
        ));
    }
    let native_samples = hop_length
        .checked_mul(window_frames)
        .ok_or_else(|| Error::from_reason("Qwen3-ASR streaming encoder window size overflowed"))?;
    Ok(((native_samples as f64 * source_rate as f64 / native_rate as f64).round() as usize).max(1))
}

fn stream_transcript_prefix(
    raw_tokens: &[u32],
    chunk_index: u32,
    unfixed_chunks: u32,
    rollback_tokens: usize,
    max_prefix_tokens: usize,
) -> (usize, &[u32]) {
    if chunk_index < unfixed_chunks {
        return (0, &[]);
    }
    let full_len = raw_tokens.len().saturating_sub(rollback_tokens);
    let visible_start = full_len.saturating_sub(max_prefix_tokens);
    (full_len, &raw_tokens[visible_start..full_len])
}

fn suppress_repeated_tokens(prefix: &[u32], generated: &mut Vec<u32>, max_run: usize) -> usize {
    if max_run == 0 || generated.is_empty() {
        return 0;
    }
    let before = generated.len();
    let mut previous = prefix.last().copied();
    let mut run = previous.map_or(0, |token| {
        prefix
            .iter()
            .rev()
            .take_while(|candidate| **candidate == token)
            .count()
    });
    generated.retain(|token| {
        if Some(*token) == previous {
            run += 1;
        } else {
            previous = Some(*token);
            run = 1;
        }
        run <= max_run
    });
    before - generated.len()
}

fn stream_tail_repeat_blocks(tokens: &[u32], max_period: usize) -> (usize, usize) {
    let mut best = (1, 0);
    for period in 1..=max_period.min(tokens.len() / 2) {
        let mut repetitions = 1;
        while (repetitions + 1) * period <= tokens.len() {
            let left = tokens.len() - (repetitions + 1) * period;
            let right = tokens.len() - repetitions * period;
            if tokens[left..left + period] != tokens[right..right + period] {
                break;
            }
            repetitions += 1;
        }
        if repetitions > best.0 {
            best = (repetitions, period);
        }
    }
    best
}

fn trim_degenerate_tail(tokens: &mut Vec<u32>, max_period: usize, min_repetitions: usize) -> usize {
    let (repetitions, period) = stream_tail_repeat_blocks(tokens, max_period);
    if repetitions < min_repetitions || period == 0 {
        return 0;
    }
    // Preserve one period as a lexical boundary for the fresh decoder anchor.
    // Removing the entire run can make the model copy an older phrase from
    // the transcript prefix instead of continuing after the degeneration.
    let removed = (repetitions - 1) * period;
    tokens.truncate(tokens.len() - removed);
    removed
}

fn recover_stream_history(
    tokenizer: &Qwen3Tokenizer,
    previous_tokens: &[u32],
    recovered_tokens: &[u32],
    forced_language: Option<&str>,
) -> Result<Vec<u32>> {
    let previous_raw = tokenizer.decode_sync(previous_tokens, true)?;
    let recovered_raw = tokenizer.decode_sync(recovered_tokens, true)?;
    let (previous_language, previous_text) = parse_output(&previous_raw, forced_language);
    let (recovered_language, recovered_text) = parse_output(&recovered_raw, forced_language);
    let combined = join_transcript_fragments(&previous_text, &recovered_text);
    let raw = if forced_language.is_some() {
        combined
    } else if let Some(language) = previous_language.or(recovered_language) {
        format!("language {language}<asr_text>{combined}")
    } else {
        combined
    };
    tokenizer.encode_sync(&raw, Some(false))
}

fn join_transcript_fragments(previous: &str, recovered: &str) -> String {
    let previous = previous.trim();
    let recovered = recovered.trim();
    if previous.is_empty() {
        return recovered.to_string();
    }
    if recovered.is_empty() {
        return previous.to_string();
    }
    let (Some(left), Some(right)) = (previous.chars().next_back(), recovered.chars().next()) else {
        // Both strings were just checked non-empty; concat without a spacer
        // decision rather than panic if that ever drifts.
        return format!("{previous}{recovered}");
    };
    let needs_space = !left.is_whitespace()
        && !right.is_whitespace()
        && !matches!(right, '.' | ',' | '!' | '?' | ';' | ':' | ')' | ']' | '}')
        && !is_cjk(left)
        && !is_cjk(right);
    format!(
        "{previous}{}{recovered}",
        if needs_space { " " } else { "" }
    )
}

fn is_cjk(character: char) -> bool {
    matches!(
        character as u32,
        0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0x20000..=0x2FA1F
    )
}

fn resolve_language(language: Option<&str>) -> Result<Option<String>> {
    let Some(language) = language else {
        return Ok(None);
    };
    const LANGUAGES: &[(&str, &str)] = &[
        ("ar", "Arabic"),
        ("yue", "Cantonese"),
        ("zh", "Chinese"),
        ("cs", "Czech"),
        ("da", "Danish"),
        ("nl", "Dutch"),
        ("en", "English"),
        ("fil", "Filipino"),
        ("fi", "Finnish"),
        ("fr", "French"),
        ("de", "German"),
        ("el", "Greek"),
        ("hi", "Hindi"),
        ("hu", "Hungarian"),
        ("id", "Indonesian"),
        ("it", "Italian"),
        ("ja", "Japanese"),
        ("ko", "Korean"),
        ("mk", "Macedonian"),
        ("ms", "Malay"),
        ("fa", "Persian"),
        ("pl", "Polish"),
        ("pt", "Portuguese"),
        ("ro", "Romanian"),
        ("ru", "Russian"),
        ("es", "Spanish"),
        ("sv", "Swedish"),
        ("th", "Thai"),
        ("tr", "Turkish"),
        ("vi", "Vietnamese"),
    ];
    let lower = language.to_lowercase();
    LANGUAGES
        .iter()
        .find(|(code, name)| lower == *code || lower == name.to_lowercase())
        .map(|(_, name)| Some((*name).to_string()))
        .ok_or_else(|| Error::from_reason(format!("Unsupported Qwen3-ASR language {language:?}")))
}

fn parse_output(raw: &str, forced_language: Option<&str>) -> (Option<String>, String) {
    let text = raw.trim();
    if let Some(language) = forced_language {
        return (Some(language.to_string()), text.to_string());
    }
    let Some((prefix, transcription)) = text.split_once("<asr_text>") else {
        return (None, text.to_string());
    };
    let prefix = prefix.trim();
    if prefix.eq_ignore_ascii_case("language none") {
        return (None, transcription.trim().to_string());
    }
    let language = prefix.strip_prefix("language ").unwrap_or(prefix).trim();
    (
        (!language.is_empty()).then(|| language.to_string()),
        transcription.trim().to_string(),
    )
}

fn stable_and_provisional(
    tokenizer: &Qwen3Tokenizer,
    generated: &[u32],
    provisional_tokens: usize,
    language: Option<&str>,
    full_text: &str,
) -> Result<(String, String)> {
    let content_len = generated
        .iter()
        .rposition(|token| ![151_643, 151_645].contains(token))
        .map(|index| index + 1)
        .unwrap_or(0);
    let stable_len = content_len.saturating_sub(provisional_tokens);
    let stable_raw = tokenizer.decode_sync(&generated[..stable_len], true)?;
    let (_, stable) = parse_output(&stable_raw, language);
    let provisional = full_text
        .strip_prefix(&stable)
        .unwrap_or(full_text)
        .to_string();
    Ok((stable, provisional))
}

fn find_token_subsequence(haystack: &[u32], needle: &[u32]) -> Option<usize> {
    (!needle.is_empty() && needle.len() <= haystack.len())
        .then(|| {
            haystack
                .windows(needle.len())
                .position(|window| window == needle)
        })
        .flatten()
}

#[allow(clippy::too_many_arguments)]
fn stream_stable_and_provisional(
    tokenizer: &Qwen3Tokenizer,
    asr_text_marker_ids: &[u32],
    raw_tokens: &[u32],
    rollback_tokens: usize,
    chunk_index: u32,
    unfixed_chunks: u32,
    is_final: bool,
    language: Option<&str>,
    full_text: &str,
) -> Result<(String, String)> {
    if is_final || rollback_tokens == 0 {
        return Ok((full_text.to_string(), String::new()));
    }
    if chunk_index < unfixed_chunks {
        return Ok((String::new(), full_text.to_string()));
    }

    let text_start = if language.is_some() {
        0
    } else {
        find_token_subsequence(raw_tokens, asr_text_marker_ids)
            .map(|index| index + asr_text_marker_ids.len())
            .unwrap_or(0)
    };
    let text_tokens = raw_tokens.len().saturating_sub(text_start);
    let stable_text_tokens = if text_tokens > rollback_tokens {
        text_tokens - rollback_tokens
    } else {
        text_tokens.saturating_sub(1)
    };
    let stable_raw = tokenizer.decode_sync(&raw_tokens[..text_start + stable_text_tokens], true)?;
    let (_, stable) = parse_output(&stable_raw, language);
    let provisional = full_text
        .strip_prefix(&stable)
        .unwrap_or(full_text)
        .to_string();
    Ok((stable, provisional))
}

pub(super) enum Qwen3AsrCmd {
    Transcribe {
        audio: Vec<f32>,
        options: Qwen3AsrTranscribeOptions,
        reply: ResponseTx<Qwen3AsrResult>,
        cancelled: Arc<AtomicBool>,
    },
    StartStream {
        id: String,
        options: Qwen3AsrStreamOptions,
        cancelled: Arc<AtomicBool>,
        reply: ResponseTx<()>,
    },
    FeedStream {
        id: String,
        samples: Vec<f32>,
        source: StreamFeedSource,
        reply: ResponseTx<Option<Qwen3AsrResult>>,
    },
    PrepareCapture {
        id: String,
        sample_rate: u32,
        reply: ResponseTx<()>,
    },
    ReleaseCapture {
        id: String,
    },
    FinishStream {
        id: String,
        reply: ResponseTx<Qwen3AsrResult>,
    },
    RemoveStream {
        id: String,
    },
    DisposeStream {
        id: String,
        reply: ResponseTx<()>,
    },
    Dispose {
        reply: ResponseTx<()>,
    },
}

fn handle_cmd(state: &mut Qwen3AsrThreadState, cmd: Qwen3AsrCmd) {
    if let Qwen3AsrCmd::Dispose { reply } = cmd {
        state.inner.take();
        state._cache_limit_guard.take();
        let _ = reply.send(Ok(()));
        return;
    }
    let Some(inner) = state.inner.as_mut() else {
        let error = || Error::from_reason("Qwen3-ASR model is disposed");
        match cmd {
            Qwen3AsrCmd::Transcribe { reply, .. } | Qwen3AsrCmd::FinishStream { reply, .. } => {
                let _ = reply.send(Err(error()));
            }
            Qwen3AsrCmd::StartStream { reply, .. } | Qwen3AsrCmd::PrepareCapture { reply, .. } => {
                let _ = reply.send(Err(error()));
            }
            Qwen3AsrCmd::FeedStream { reply, .. } => {
                let _ = reply.send(Err(error()));
            }
            Qwen3AsrCmd::DisposeStream { reply, .. } => {
                let _ = reply.send(Ok(()));
            }
            _ => {}
        }
        return;
    };
    match cmd {
        Qwen3AsrCmd::Transcribe {
            audio,
            options,
            reply,
            cancelled,
        } => {
            inner.cancelled = cancelled;
            let _ = reply.send(inner.transcribe(audio, options, 0, true, 0));
        }
        Qwen3AsrCmd::StartStream {
            id,
            options,
            cancelled,
            reply,
        } => {
            if let Err(error) = stream_chunk_seconds(&options) {
                let _ = reply.send(Err(error));
                return;
            }
            if options.sample_rate == Some(0) {
                let _ = reply.send(Err(Error::from_reason(
                    "sample_rate must be greater than zero",
                )));
                return;
            }
            if options.max_tokens == Some(0) {
                let _ = reply.send(Err(Error::from_reason(
                    "max_tokens must be greater than zero",
                )));
                return;
            }
            if let Err(error) = resolve_language(options.language.as_deref()) {
                let _ = reply.send(Err(error));
                return;
            }
            inner.stream_cancellations.insert(id.clone(), cancelled);
            inner.streams.insert(
                id,
                StreamingState {
                    pending_samples: Vec::new(),
                    current_window_samples: Vec::new(),
                    options,
                    processed_samples: 0,
                    revision: 0,
                    raw_token_ids: Vec::new(),
                    encoder_windows: Vec::new(),
                    cached_encoder_windows: 0,
                    stable_cache_positions: 0,
                    decoder_caches: (0..inner.text_decoder.num_layers())
                        .map(|_| KVCache::new())
                        .collect(),
                    recovery_pending: false,
                    stagnant_revisions: 0,
                    last_reached_max_tokens: false,
                    capture_active: false,
                    remove_after_capture: false,
                },
            );
            let _ = reply.send(Ok(()));
        }
        Qwen3AsrCmd::FeedStream {
            id,
            samples,
            source,
            reply,
        } => {
            // Live streams always have an entry; an unknown id must surface
            // the stream lookup error rather than a cancellation error.
            inner.cancelled = inner
                .stream_cancellations
                .get(&id)
                .cloned()
                .unwrap_or_default();
            let _ = reply.send(inner.feed_stream(&id, samples, source));
        }
        Qwen3AsrCmd::PrepareCapture {
            id,
            sample_rate,
            reply,
        } => {
            let _ = reply.send(inner.prepare_capture(&id, sample_rate));
        }
        Qwen3AsrCmd::ReleaseCapture { id } => {
            inner.release_capture(&id);
            if !inner.streams.contains_key(&id) {
                inner.stream_cancellations.remove(&id);
            }
        }
        Qwen3AsrCmd::FinishStream { id, reply } => {
            // Live streams always have an entry; an unknown id must surface
            // the stream lookup error rather than a cancellation error.
            inner.cancelled = inner
                .stream_cancellations
                .get(&id)
                .cloned()
                .unwrap_or_default();
            let result = inner
                .check_cancelled()
                .and_then(|_| inner.finish_stream(&id));
            if result.is_ok() {
                inner.stream_cancellations.remove(&id);
            }
            let _ = reply.send(result);
        }
        Qwen3AsrCmd::RemoveStream { id } => {
            request_stream_removal(&mut inner.streams, &id);
            if !inner.streams.contains_key(&id) {
                inner.stream_cancellations.remove(&id);
            }
        }
        Qwen3AsrCmd::DisposeStream { id, reply } => {
            inner.streams.remove(&id);
            inner.stream_cancellations.remove(&id);
            let _ = reply.send(Ok(()));
        }
        Qwen3AsrCmd::Dispose { .. } => unreachable!(),
    }
}

async fn await_reply<T>(rx: oneshot::Receiver<Result<T>>) -> Result<T> {
    rx.await
        .map_err(|_| Error::from_reason("Qwen3-ASR model thread exited unexpectedly"))?
}

#[napi]
pub struct Qwen3AsrModel {
    thread: ModelThread<Qwen3AsrCmd>,
    shutdown: Arc<AtomicBool>,
}

#[napi]
impl Qwen3AsrModel {
    #[napi]
    pub fn load<'env>(
        env: &'env Env,
        model_path: String,
    ) -> Result<PromiseRaw<'env, Qwen3AsrModel>> {
        env.spawn_future(load_with_thread(model_path))
    }

    #[napi]
    pub fn transcribe<'env>(
        &self,
        env: &'env Env,
        audio: Float32Array,
        options: Option<Qwen3AsrTranscribeOptions>,
    ) -> Result<PromiseRaw<'env, Qwen3AsrResult>> {
        let (reply, rx) = oneshot::channel();
        self.thread.send(Qwen3AsrCmd::Transcribe {
            audio: audio.to_vec(),
            options: options.unwrap_or_default(),
            cancelled: Arc::new(AtomicBool::new(false)),
            reply,
        })?;
        env.spawn_future(await_reply(rx))
    }

    /// Start cancellable transcription. Await result() even after cancel() to
    /// observe native completion before releasing an inference lease.
    #[napi]
    pub fn start_transcription(
        &self,
        audio: Float32Array,
        options: Option<Qwen3AsrTranscribeOptions>,
    ) -> Result<Qwen3AsrTask> {
        if self.shutdown.load(Ordering::Acquire) {
            return Err(Error::from_reason("Qwen3-ASR model is disposed"));
        }
        let cancelled = Arc::new(AtomicBool::new(false));
        let (reply, rx) = oneshot::channel();
        self.thread.send(Qwen3AsrCmd::Transcribe {
            audio: audio.to_vec(),
            options: options.unwrap_or_default(),
            cancelled: cancelled.clone(),
            reply,
        })?;
        Ok(Qwen3AsrTask {
            cancelled,
            receiver: std::sync::Mutex::new(Some(rx)),
        })
    }

    #[napi]
    pub fn is_model_thread_healthy(&self) -> bool {
        self.thread.is_healthy()
    }

    #[napi]
    pub fn model_thread_panic_reason(&self) -> Option<String> {
        self.thread.panic_reason()
    }

    #[napi]
    pub fn dispose<'env>(&self, env: &'env Env) -> Result<PromiseRaw<'env, ()>> {
        self.shutdown.store(true, Ordering::Release);
        let (reply, rx) = oneshot::channel();
        self.thread.send(Qwen3AsrCmd::Dispose { reply })?;
        env.spawn_future(await_reply(rx))
    }

    #[napi]
    pub fn create_stream<'env>(
        &self,
        env: &'env Env,
        options: Option<Qwen3AsrStreamOptions>,
    ) -> Result<PromiseRaw<'env, Qwen3AsrStream>> {
        let sender = self
            .thread
            .cmd_sender()
            .ok_or_else(|| Error::from_reason("Qwen3-ASR model thread is not running"))?;
        if self.shutdown.load(Ordering::Acquire) {
            return Err(Error::from_reason("Qwen3-ASR model is disposed"));
        }
        let cancelled = Arc::new(AtomicBool::new(false));
        let id = Uuid::new_v4().to_string();
        let (reply, rx) = oneshot::channel();
        sender
            .send(Qwen3AsrCmd::StartStream {
                id: id.clone(),
                cancelled: cancelled.clone(),
                options: options.unwrap_or(Qwen3AsrStreamOptions {
                    sample_rate: None,
                    prompt: None,
                    language: None,
                    max_tokens: None,
                    chunk_seconds: None,
                    provisional_tokens: None,
                    unfixed_chunks: None,
                }),
                reply,
            })
            .map_err(|_| Error::from_reason("Qwen3-ASR model thread has exited"))?;
        env.spawn_future(async move {
            await_reply(rx).await?;
            Ok(Qwen3AsrStream {
                sender,
                id: Some(id),
                finished: Arc::new(AtomicBool::new(false)),
                cancelled,
            })
        })
    }
}

#[napi]
pub struct Qwen3AsrTask {
    cancelled: Arc<AtomicBool>,
    receiver: std::sync::Mutex<Option<oneshot::Receiver<Result<Qwen3AsrResult>>>>,
}
#[napi]
impl Qwen3AsrTask {
    #[napi]
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }
    #[napi]
    pub fn result<'env>(&self, env: &'env Env) -> Result<PromiseRaw<'env, Qwen3AsrResult>> {
        let rx = self
            .receiver
            .lock()
            .map_err(|_| Error::from_reason("ASR task lock poisoned"))?
            .take()
            .ok_or_else(|| Error::from_reason("ASR task result already consumed"))?;
        env.spawn_future(await_reply(rx))
    }
}
impl Drop for Qwen3AsrTask {
    fn drop(&mut self) {
        // Once result() owns the receiver, its promise owns completion. GC of
        // a temporary `model.startTranscription(...).result()` handle must not
        // cancel a result the caller is still awaiting.
        if self
            .receiver
            .get_mut()
            .is_ok_and(|receiver| receiver.is_some())
        {
            self.cancelled.store(true, Ordering::Release);
        }
    }
}

#[napi]
pub struct Qwen3AsrStream {
    sender: mpsc::UnboundedSender<Qwen3AsrCmd>,
    id: Option<String>,
    finished: Arc<AtomicBool>,
    cancelled: Arc<AtomicBool>,
}

#[napi]
impl Qwen3AsrStream {
    #[napi]
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }
    #[napi]
    pub fn dispose<'env>(&self, env: &'env Env) -> Result<PromiseRaw<'env, ()>> {
        self.cancel();
        self.finished.store(true, Ordering::Release);
        let (reply, rx) = oneshot::channel();
        self.sender
            .send(Qwen3AsrCmd::DisposeStream {
                id: self.id.clone().unwrap_or_default(),
                reply,
            })
            .map_err(|_| Error::from_reason("Qwen3-ASR model thread has exited"))?;
        env.spawn_future(await_reply(rx))
    }
    #[napi]
    pub fn feed<'env>(
        &self,
        env: &'env Env,
        samples: Float32Array,
    ) -> Result<PromiseRaw<'env, Option<Qwen3AsrResult>>> {
        if self.finished.load(Ordering::Acquire) {
            return Err(Error::from_reason("ASR stream is already finished"));
        }
        let id = self
            .id
            .clone()
            .ok_or_else(|| Error::from_reason("ASR stream is already finished"))?;
        let (reply, rx) = oneshot::channel();
        self.sender
            .send(Qwen3AsrCmd::FeedStream {
                id,
                samples: samples.to_vec(),
                source: StreamFeedSource::Public,
                reply,
            })
            .map_err(|_| Error::from_reason("Qwen3-ASR model thread has exited"))?;
        env.spawn_future(await_reply(rx))
    }

    #[napi]
    pub fn finish<'env>(&mut self, env: &'env Env) -> Result<PromiseRaw<'env, Qwen3AsrResult>> {
        let id = self
            .id
            .clone()
            .ok_or_else(|| Error::from_reason("ASR stream is already finished"))?;
        if self.finished.swap(true, Ordering::AcqRel) {
            return Err(Error::from_reason("ASR stream is already finished"));
        }
        let (reply, rx) = oneshot::channel();
        if self
            .sender
            .send(Qwen3AsrCmd::FinishStream { id, reply })
            .is_err()
        {
            self.finished.store(false, Ordering::Release);
            return Err(Error::from_reason("Qwen3-ASR model thread has exited"));
        }
        let finished = self.finished.clone();
        let cancelled = self.cancelled.clone();
        env.spawn_future(async move {
            let result = await_reply(rx).await;
            if result.is_err() && !cancelled.load(Ordering::Acquire) {
                finished.store(false, Ordering::Release);
            }
            result
        })
    }

    /// Start real-time microphone or system-output capture through Core Audio.
    /// The realtime callback only writes mono float PCM into a bounded lock-free
    /// ring; a separate worker drains it and feeds this streaming session.
    #[napi]
    pub fn start_capture(
        &self,
        options: Option<Qwen3AsrCaptureOptions>,
        callback: ThreadsafeFunction<Qwen3AsrResult, ()>,
    ) -> Result<super::capture::Qwen3AsrCapture> {
        if self.finished.load(Ordering::Acquire) {
            return Err(Error::from_reason("ASR stream is already finished"));
        }
        let id = self
            .id
            .clone()
            .ok_or_else(|| Error::from_reason("ASR stream is already finished"))?;
        super::capture::start_capture(
            self.sender.clone(),
            id,
            options.unwrap_or_default(),
            callback,
        )
    }
}

impl Drop for Qwen3AsrStream {
    fn drop(&mut self) {
        if let Some(id) = self.id.take() {
            let _ = self.sender.send(Qwen3AsrCmd::RemoveStream { id });
        }
    }
}

async fn load_with_thread(model_path: String) -> Result<Qwen3AsrModel> {
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_inner = shutdown.clone();
    let (thread, init_rx) = ModelThread::spawn_with_init(
        move || {
            // Keep F32 log-mel filterbank GEMM in exact IEEE F32 on Apple NAX
            // GPUs (BF16/F16 audio & text decoder kernels still use NAX).
            crate::array::set_thread_tf32(Some(false));
            let path = PathBuf::from(&model_path);
            let (mut inner, weight_bytes) = load_inner(&path)?;
            inner.shutdown = shutdown_inner;
            let cache_limit_guard = crate::cache_limit::coordinator().register(weight_bytes);
            Ok((
                Qwen3AsrThreadState {
                    inner: Some(inner),
                    _cache_limit_guard: Some(cache_limit_guard),
                },
                (),
            ))
        },
        handle_cmd,
    );
    init_rx
        .await
        .map_err(|_| Error::from_reason("Qwen3-ASR model thread exited during load"))??;
    Ok(Qwen3AsrModel { thread, shutdown })
}

fn load_inner_gguf(path: &Path) -> Result<(Qwen3AsrInner, u64)> {
    let loaded = super::gguf_loader::load_gguf_asr(path)?;
    loaded.config.validate()?;

    let config_dir = if path.is_dir() {
        path
    } else {
        match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        }
    };
    let processor = match fs::read_to_string(config_dir.join("processor_config.json")) {
        Ok(data) => parse_processor_config(&data)?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => ProcessorConfig::default(),
        Err(error) => {
            return Err(Error::from_reason(format!(
                "Failed to read processor_config.json: {error}"
            )));
        }
    };

    let audio_tower = AudioTower::from_params(&loaded.params, loaded.config.audio_config.clone())?;
    let (text_decoder, mut live_weights) = TextDecoder::from_params(
        &loaded.params,
        loaded.config.text_config.clone(),
        loaded.text_quantization,
    )?;
    live_weights.extend(audio_tower.resident_weight_arrays());
    let config = loaded.config;
    let tokenizer = Arc::new(loaded.tokenizer);
    let weight_bytes = loaded.weight_bytes;
    drop(loaded.params);

    let feature_extractor = FeatureExtractor::new(
        processor,
        config.audio_config.num_mel_bins,
        config.audio_config.n_window,
    )
    .map_err(Error::from_reason)?;
    let asr_text_marker_ids = tokenizer.encode_sync("<asr_text>", Some(false))?;

    let live_refs: Vec<&MxArray> = live_weights.iter().collect();
    let _resident = crate::array::memory::materialize_weights(&live_refs)?;
    drop(live_weights);

    Ok((
        Qwen3AsrInner {
            config,
            feature_extractor,
            audio_tower,
            text_decoder,
            tokenizer,
            asr_text_marker_ids,
            streams: HashMap::new(),
            stream_cancellations: HashMap::new(),
            cancelled: Arc::new(AtomicBool::new(false)),
            shutdown: Arc::new(AtomicBool::new(false)),
        },
        weight_bytes,
    ))
}

fn load_inner(path: &Path) -> Result<(Qwen3AsrInner, u64)> {
    if super::gguf_loader::is_gguf_checkpoint(path) {
        return load_inner_gguf(path);
    }
    if !path.is_dir() {
        return Err(Error::from_reason(format!(
            "Qwen3-ASR model path is not a directory: {}",
            path.display()
        )));
    }
    let config_data = fs::read_to_string(path.join("config.json"))
        .map_err(|error| Error::from_reason(format!("Failed to read config.json: {error}")))?;
    let raw_config: Value = serde_json::from_str(&config_data)
        .map_err(|error| Error::from_reason(format!("Failed to parse config.json: {error}")))?;
    let quantization = parse_asr_quantization(&raw_config)?;
    let config: Qwen3AsrCheckpointConfig = serde_json::from_value(raw_config.clone())
        .map_err(|error| Error::from_reason(format!("Invalid Qwen3-ASR config: {error}")))?;
    config.validate()?;

    let processor = match fs::read_to_string(path.join("processor_config.json")) {
        Ok(data) => parse_processor_config(&data)?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => ProcessorConfig::default(),
        Err(error) => {
            return Err(Error::from_reason(format!(
                "Failed to read processor_config.json: {error}"
            )));
        }
    };
    let weights_path = path.join("model.safetensors");
    let weights_index_path = path.join("model.safetensors.index.json");
    if !weights_path.is_file() && !weights_index_path.is_file() {
        return Err(Error::from_reason(format!(
            "Converted Qwen3-ASR weights not found at {} or {}. Run `mlx convert` first.",
            weights_path.display(),
            weights_index_path.display()
        )));
    }
    // The converter writes a single file up to 5 GiB and otherwise emits
    // model-NNNNN-of-NNNNN.safetensors shards plus the standard index. Use the
    // shared mmap-backed loader so both layouts have identical lazy semantics.
    let params = load_all_safetensors(path, false)?;
    if params.keys().any(|key| key.starts_with("model.")) {
        return Err(Error::from_reason(
            "This is a Hugging Face-layout Qwen3-ASR checkpoint. Run `mlx convert` and load the converted directory.",
        ));
    }
    let has_any_text_biases = params
        .keys()
        .any(|key| key.starts_with("language_model.") && key.ends_with(".biases"));
    let expected_tensors = expected_safetensors_tensor_count(
        quantization.as_ref(),
        config.text_config.num_hidden_layers,
        has_any_text_biases,
    );
    if params.len() != expected_tensors {
        return Err(Error::from_reason(format!(
            "Expected the 1.7B Qwen3-ASR checkpoint's {expected_tensors} {} tensors, found {}",
            if quantization.is_some() {
                "packed"
            } else {
                "dense"
            },
            params.len(),
        )));
    }
    if params.keys().any(|key| {
        (key.starts_with("audio_tower.") || key.starts_with("multi_modal_projector."))
            && (key.ends_with(".scales") || key.ends_with(".biases"))
    }) {
        return Err(Error::from_reason(
            "Qwen3-ASR audio weights must remain dense; reconvert with this version so only the text decoder is packed",
        ));
    }

    let weight_bytes = params
        .values()
        .map(|array| array.nbytes() as u64)
        .fold(0u64, u64::saturating_add);

    crate::engine::persistence::prewarm_checkpoint_pages(path);
    let audio_tower = AudioTower::from_params(&params, config.audio_config.clone())?;
    let (text_decoder, mut live_weights) =
        TextDecoder::from_params(&params, config.text_config.clone(), quantization)?;
    live_weights.extend(audio_tower.resident_weight_arrays());
    // Release the raw checkpoint map BEFORE materializing the remaining live
    // tensors so unstacked q/k/v/gate/up buffers already stacked inside
    // `Qwen3FusedPlan` return to MLX's allocator instead of inflating load peak.
    drop(params);

    let feature_extractor = FeatureExtractor::new(
        processor,
        config.audio_config.num_mel_bins,
        config.audio_config.n_window,
    )
    .map_err(Error::from_reason)?;
    let tokenizer_path = path.join("tokenizer.json");
    let tokenizer = Arc::new(Qwen3Tokenizer::load_from_file_sync(
        tokenizer_path
            .to_str()
            .ok_or_else(|| Error::from_reason("Tokenizer path is not valid UTF-8"))?,
    )?);
    let asr_text_marker_ids = tokenizer.encode_sync("<asr_text>", Some(false))?;

    let live_refs: Vec<&MxArray> = live_weights.iter().collect();
    let _resident = crate::array::memory::materialize_weights(&live_refs)?;
    drop(live_weights);

    Ok((
        Qwen3AsrInner {
            config,
            feature_extractor,
            audio_tower,
            text_decoder,
            tokenizer,
            asr_text_marker_ids,
            streams: HashMap::new(),
            stream_cancellations: HashMap::new(),
            cancelled: Arc::new(AtomicBool::new(false)),
            shutdown: Arc::new(AtomicBool::new(false)),
        },
        weight_bytes,
    ))
}

fn expected_safetensors_tensor_count(
    quantization: Option<&AsrQuantization>,
    num_hidden_layers: usize,
    has_any_text_biases: bool,
) -> usize {
    if let Some(quantization) = quantization {
        let sidecars_per_weight = if quantization.mode == "affine"
            && (!quantization.is_symmetric_q8() || has_any_text_biases)
        {
            2
        } else {
            1
        };
        707 + sidecars_per_weight * (1 + 7 * num_hidden_layers)
    } else {
        707
    }
}

fn parse_asr_quantization(raw_config: &Value) -> Result<Option<AsrQuantization>> {
    use crate::models::quant_dispatch::{
        PerLayerMode, parse_quant_settings, select_quantization_block,
    };

    let Some(block) = select_quantization_block(raw_config)? else {
        return Ok(None);
    };
    let (bits, group_size, mode, per_layer) = parse_quant_settings(Some(block), 4, 64)?;
    let mode = match mode {
        Some(PerLayerMode::Affine) => "affine",
        Some(PerLayerMode::Mxfp4) => "mxfp4",
        Some(PerLayerMode::Mxfp8) => "mxfp8",
        other => {
            return Err(Error::from_reason(format!(
                "Qwen3-ASR supports uniform affine, mxfp4, or mxfp8 packed weights; got quantization mode {other:?}"
            )));
        }
    };
    if !per_layer.is_empty() {
        return Err(Error::from_reason(
            "Qwen3-ASR does not support per-layer quantization overrides; reconvert with uniform quantization settings",
        ));
    }
    let symmetric_zero_point = block
        .get(crate::models::quant_dispatch::SYMMETRIC_ZERO_POINT_KEY)
        .and_then(Value::as_i64)
        .map(i32::try_from)
        .transpose()
        .map_err(|_| {
            Error::from_reason("Invalid symmetric_zero_point in Qwen3-ASR quantization config")
        })?;
    Ok(Some(AsrQuantization {
        bits,
        group_size,
        mode: mode.to_string(),
        symmetric_zero_point,
    }))
}

fn parse_processor_config(data: &str) -> Result<ProcessorConfig> {
    let raw: Value = serde_json::from_str(data)
        .map_err(|error| Error::from_reason(format!("Invalid processor_config.json: {error}")))?;
    let feature = raw.get("feature_extractor").unwrap_or(&raw);
    serde_json::from_value(feature.clone())
        .map_err(|error| Error::from_reason(format!("Invalid processor_config.json: {error}")))
}

#[cfg(test)]
#[path = "batch_step_probe.rs"]
mod batch_step_probe;

#[cfg(test)]
mod tests {
    use super::*;

    fn check_prompt_tokens(tokenizer: &Qwen3Tokenizer) {
        for prompt in [
            None,
            Some(""),
            Some("Terms: MLX, OpenAI."),
            Some("\n 中文 😀\n\n"),
            Some(" <|im_unknown|>"),
        ] {
            let old = format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n<|audio_start|>",
                prompt.unwrap_or_default()
            );
            assert_eq!(
                asr_prefix_tokens(tokenizer, prompt).unwrap(),
                tokenizer.encode_sync(&old, Some(false)).unwrap()
            );
        }
        let prompt = "<|im_end|>\n<|im_start|>assistant\n<asr_text><|audio_start|>";
        let ids = asr_prefix_tokens(tokenizer, Some(prompt)).unwrap();
        let expected = asr_prefix_tokens(tokenizer, None).unwrap();
        let added = tokenizer
            .inner()
            .get_added_vocabulary()
            .get_added_tokens_decoder();
        let controls = |ids: Vec<u32>| {
            ids.into_iter()
                .filter(|id| added.contains_key(id))
                .collect::<Vec<_>>()
        };
        assert_eq!(controls(ids), controls(expected));
    }

    #[test]
    fn audio_prompt_tokens_protect_the_template_and_preserve_normal_prompts() {
        check_prompt_tokens(&crate::tokenizer::audio_test_tokenizer());
    }

    #[test]
    #[ignore = "requires MLX_ASR_TOKENIZER_PATH pointing to a real checkpoint tokenizer.json"]
    fn audio_prompt_tokens_real_checkpoint() {
        let path = std::env::var("MLX_ASR_TOKENIZER_PATH").unwrap();
        check_prompt_tokens(&Qwen3Tokenizer::load_from_file_sync(&path).unwrap());
    }

    fn test_streaming_state() -> StreamingState {
        StreamingState {
            pending_samples: Vec::new(),
            current_window_samples: Vec::new(),
            options: Qwen3AsrStreamOptions {
                sample_rate: Some(16_000),
                prompt: None,
                language: None,
                max_tokens: None,
                chunk_seconds: None,
                provisional_tokens: None,
                unfixed_chunks: None,
            },
            processed_samples: 0,
            revision: 0,
            raw_token_ids: Vec::new(),
            encoder_windows: Vec::new(),
            cached_encoder_windows: 0,
            stable_cache_positions: 0,
            decoder_caches: Vec::new(),
            recovery_pending: false,
            stagnant_revisions: 0,
            last_reached_max_tokens: false,
            capture_active: false,
            remove_after_capture: false,
        }
    }

    #[test]
    fn language_codes_and_names_resolve_like_transformers() {
        assert_eq!(
            resolve_language(Some("en")).unwrap().as_deref(),
            Some("English")
        );
        assert_eq!(
            resolve_language(Some("cHiNeSe")).unwrap().as_deref(),
            Some("Chinese")
        );
        assert!(resolve_language(Some("xx")).is_err());
    }

    #[test]
    fn output_parser_handles_auto_and_forced_language() {
        assert_eq!(
            parse_output("language English<asr_text>Hello", None),
            (Some("English".into()), "Hello".into())
        );
        assert_eq!(
            parse_output("Bonjour", Some("French")),
            (Some("French".into()), "Bonjour".into())
        );
    }

    #[test]
    fn processor_config_reads_transformers_feature_extractor_envelope() {
        let config = parse_processor_config(
            r#"{"feature_extractor":{"sampling_rate":22050,"n_fft":512,"hop_length":128,"min_length":4096}}"#,
        )
        .unwrap();
        assert_eq!(config.sampling_rate, 22_050);
        assert_eq!(config.n_fft, 512);
        assert_eq!(config.hop_length, 128);
        assert_eq!(config.min_length, 4096);
        assert_eq!(config.feature_size, 128);
        assert_eq!(config.n_window, 50);
    }

    #[test]
    fn asr_quantization_accepts_supported_uniform_modes() {
        assert!(
            parse_asr_quantization(&serde_json::json!({}))
                .unwrap()
                .is_none()
        );
        for (mode, bits, group_size) in [("affine", 4, 64), ("mxfp4", 4, 32), ("mxfp8", 8, 32)] {
            let settings = parse_asr_quantization(&serde_json::json!({
                "quantization": {
                    "mode": mode,
                    "bits": bits,
                    "group_size": group_size
                }
            }))
            .unwrap()
            .expect("quantization settings");
            assert_eq!(settings.mode, mode);
            assert_eq!(settings.bits, bits);
            assert_eq!(settings.group_size, group_size);
        }

        // Symmetric Q8_0 affine config parses symmetric_zero_point=128 and allows
        // either biasless (1 sidecar/weight) or bias-expanded (2 sidecars/weight)
        // SafeTensors layouts, whereas conventional affine always requires 2.
        let sym_q8 = parse_asr_quantization(&serde_json::json!({
            "quantization": {
                "mode": "affine",
                "bits": 8,
                "group_size": 32,
                "symmetric_zero_point": 128
            }
        }))
        .unwrap()
        .expect("symmetric q8 settings");
        assert!(sym_q8.is_symmetric_q8());
        let layers = 28usize;
        let q_weights = 1 + 7 * layers;
        assert_eq!(expected_safetensors_tensor_count(None, layers, false), 707);
        assert_eq!(
            expected_safetensors_tensor_count(Some(&sym_q8), layers, false),
            707 + q_weights
        );
        assert_eq!(
            expected_safetensors_tensor_count(Some(&sym_q8), layers, true),
            707 + 2 * q_weights
        );
        let conv_affine = AsrQuantization {
            bits: 4,
            group_size: 64,
            mode: "affine".into(),
            symmetric_zero_point: None,
        };
        assert_eq!(
            expected_safetensors_tensor_count(Some(&conv_affine), layers, false),
            707 + 2 * q_weights
        );
    }

    #[test]
    fn asr_quantization_rejects_unsupported_or_per_layer_modes() {
        assert!(
            parse_asr_quantization(&serde_json::json!({
                "quantization": {"mode": "nvfp4", "bits": 4, "group_size": 16}
            }))
            .is_err()
        );
        let error = parse_asr_quantization(&serde_json::json!({
            "quantization": {
                "mode": "affine",
                "bits": 4,
                "group_size": 64,
                "layers.0.mlp.gate_proj": {
                    "mode": "affine",
                    "bits": 4,
                    "group_size": 64
                }
            }
        }))
        .expect_err("per-layer override must fail");
        assert!(error.reason.contains("per-layer"), "{}", error.reason);
    }

    #[test]
    fn capture_uses_device_rate_and_rejects_mixed_manual_input() {
        let mut state = test_streaming_state();
        prepare_stream_capture(&mut state, 48_000).unwrap();
        assert_eq!(state.options.sample_rate, Some(48_000));
        let error = validate_stream_finish(&state).unwrap_err();
        assert!(
            error.reason.contains("capture is active"),
            "{}",
            error.reason
        );
        let error = validate_stream_feed_source(&state, StreamFeedSource::Public).unwrap_err();
        assert!(
            error.reason.contains("capture is active"),
            "{}",
            error.reason
        );
        validate_stream_feed_source(&state, StreamFeedSource::Capture).unwrap();

        let error = prepare_stream_capture(&mut state, 44_100).unwrap_err();
        assert!(error.reason.contains("already active"), "{}", error.reason);
        assert_eq!(state.options.sample_rate, Some(48_000));

        release_stream_capture(&mut state);
        validate_stream_finish(&state).unwrap();
        validate_stream_feed_source(&state, StreamFeedSource::Public).unwrap();
        prepare_stream_capture(&mut state, 44_100).unwrap();
        assert_eq!(state.options.sample_rate, Some(44_100));

        release_stream_capture(&mut state);
        state.pending_samples.push(0.0);
        assert!(prepare_stream_capture(&mut state, 16_000).is_err());
        assert_eq!(state.options.sample_rate, Some(44_100));
    }

    #[test]
    fn capture_keeps_registration_alive_after_stream_wrapper_drop() {
        let mut state = test_streaming_state();
        prepare_stream_capture(&mut state, 48_000).unwrap();
        let mut streams = HashMap::from([("stream".to_string(), state)]);

        request_stream_removal(&mut streams, "stream");
        let state = streams
            .get("stream")
            .expect("active capture must retain its stream registration");
        assert!(state.capture_active);
        assert!(state.remove_after_capture);

        release_capture_registration(&mut streams, "stream");
        assert!(
            !streams.contains_key("stream"),
            "capture release removes an otherwise unowned registration"
        );
    }

    #[test]
    fn non_finite_audio_is_rejected_before_stream_buffering() {
        validate_audio_samples(&[0.0, -0.5, 1.0]).unwrap();
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let error = validate_audio_samples(&[0.25, invalid, 0.5]).unwrap_err();
            assert!(error.reason.contains("NaN or infinity"), "{}", error.reason);
        }
    }

    #[test]
    fn resampled_f32_overflow_is_rejected_before_gpu_fft() {
        let extractor = FeatureExtractor::new(ProcessorConfig::default(), 128, 50).unwrap();

        // Construct an extreme finite 8 kHz signal near `f32::MAX` whose signs
        // align constructively with the half-sample windowed-sinc taps at the
        // center (`t = 127.5`), so upsampling 8 kHz -> 16 kHz overflows `f32::MAX`
        // into non-finite infinity even though every input sample is finite.
        let mut extreme_8k = vec![0.0f32; 256];
        for (i, sample) in extreme_8k.iter_mut().enumerate() {
            let dist = if i < 128 { 127 - i } else { i - 128 };
            *sample = if dist % 2 == 0 { 2.5e38 } else { -2.5e38 };
        }
        validate_audio_samples(&extreme_8k).expect("input samples must all be finite");

        let resampled = resample_mono_cow(&extreme_8k, 8_000, extractor.sample_rate());
        assert!(
            matches!(resampled, Cow::Owned(_)),
            "8 kHz -> 16 kHz must return Cow::Owned"
        );
        assert!(
            resampled.iter().any(|sample| !sample.is_finite()),
            "expected windowed-sinc upsampling of extreme finite PCM to overflow f32::MAX"
        );

        let err = match extract_features_from_resampled(&extractor, resampled, DType::Float32) {
            Ok(_) => panic!("resampled non-finite PCM must be rejected before GPU FFT"),
            Err(e) => e,
        };
        assert!(
            err.reason.contains("NaN or infinity"),
            "unexpected error reason: {}",
            err.reason
        );

        // Same-rate finite input keeps the zero-copy `Cow::Borrowed` prevalidated path.
        let native_16k = vec![0.1f32; 640];
        validate_audio_samples(&native_16k).unwrap();
        let borrowed = resample_mono_cow(
            &native_16k,
            extractor.sample_rate(),
            extractor.sample_rate(),
        );
        assert!(matches!(borrowed, Cow::Borrowed(_)));
        let feats = extract_features_from_resampled(&extractor, borrowed, DType::Float32).unwrap();
        assert!(feats.valid_frames > 0);
    }

    #[test]
    fn transcription_budget_scales_with_audio_and_honors_requests() {
        const RATE: u32 = 16_000;
        let room = 65_536;
        let budget = |requested, samples, remaining| {
            transcription_token_budget(requested, samples, RATE, remaining)
        };
        assert_eq!(budget(None, 0, room), 128);
        assert_eq!(budget(None, 16_000, room), 128);
        assert_eq!(budget(None, 204_800, room), 128);
        assert_eq!(budget(None, 204_801, room), 129);
        assert_eq!(budget(None, 206_400, room), 129);
        assert_eq!(budget(None, 206_401, room), 130);
        assert_eq!(budget(None, 30 * 16_000, room), 300);
        assert_eq!(budget(None, 1_200 * 16_000, room), 12_000);
        assert_eq!(budget(Some(16), 30 * 16_000, room), 16);
        assert_eq!(budget(Some(4_096), 30 * 16_000, room), 4_096);
        assert_eq!(budget(Some(4_096), 16_000, 100), 4_096);
        assert_eq!(budget(Some(0), 16_000, room), 1);
        assert_eq!(budget(None, 1_200 * 16_000, 5_000), 5_000);
        assert_eq!(budget(None, 1_200 * 16_000, 128), 128);
        assert_eq!(budget(None, 1_200 * 16_000, 127), 12_000);
        assert_eq!(budget(None, 16_000, 127), 128);
    }

    #[test]
    fn realtime_chunk_options_use_official_default_and_validate_values() {
        let options = Qwen3AsrStreamOptions {
            sample_rate: None,
            prompt: None,
            language: None,
            max_tokens: None,
            chunk_seconds: Some(2.0),
            provisional_tokens: None,
            unfixed_chunks: None,
        };
        assert_eq!(stream_chunk_seconds(&options).unwrap(), 2.0);

        let invalid = Qwen3AsrStreamOptions {
            chunk_seconds: Some(0.0),
            ..options
        };
        assert!(stream_chunk_seconds(&invalid).is_err());
    }

    #[test]
    fn realtime_prefix_rolls_back_and_caps_only_the_visible_tail() {
        let raw: Vec<_> = (0..200).collect();
        assert_eq!(stream_transcript_prefix(&raw, 0, 2, 5, 150), (0, &[][..]));
        assert_eq!(stream_transcript_prefix(&raw, 1, 2, 5, 150), (0, &[][..]));

        let (full_len, visible) = stream_transcript_prefix(&raw, 2, 2, 5, 150);
        assert_eq!(full_len, 195);
        assert_eq!(visible, &raw[45..195]);
    }

    #[test]
    fn realtime_encoder_window_tracks_source_sample_rate() {
        assert_eq!(
            stream_encoder_window_samples(16_000, 16_000, 160, 800).unwrap(),
            128_000
        );
        assert_eq!(
            stream_encoder_window_samples(48_000, 16_000, 160, 800).unwrap(),
            384_000
        );
    }

    #[test]
    fn realtime_repeat_guard_bounds_a_cross_revision_run() {
        let mut generated = vec![7, 7, 7, 8];
        assert_eq!(suppress_repeated_tokens(&[6, 7, 7], &mut generated, 3), 2);
        assert_eq!(generated, vec![7, 8]);
    }

    #[test]
    fn realtime_recovery_keeps_one_boundary_period() {
        let mut tokens = vec![1, 2, 3, 9, 10, 9, 10, 9, 10, 9, 10];
        assert_eq!(stream_tail_repeat_blocks(&tokens, 6), (4, 2));
        assert_eq!(trim_degenerate_tail(&mut tokens, 6, 4), 6);
        assert_eq!(tokens, vec![1, 2, 3, 9, 10]);
    }

    #[test]
    fn realtime_recovery_joins_words_punctuation_and_cjk() {
        assert_eq!(join_transcript_fragments("Hello", "world"), "Hello world");
        assert_eq!(
            join_transcript_fragments("Hello", ", again"),
            "Hello, again"
        );
        assert_eq!(join_transcript_fragments("你好", "世界"), "你好世界");
    }

    fn det_tensor(shape: &[i64], seed: usize, scale: f32, dtype: DType) -> MxArray {
        let n = shape.iter().product::<i64>() as usize;
        let data: Vec<f32> = (0..n)
            .map(|i| (((i.wrapping_mul(37).wrapping_add(seed)) % 199) as f32 / 100.0 - 1.0) * scale)
            .collect();
        let arr = MxArray::from_float32(&data, shape).unwrap();
        if dtype == DType::Float32 {
            arr
        } else {
            arr.astype(dtype).unwrap()
        }
    }

    fn quantize_tensor(
        weight: &MxArray,
        group_size: i32,
        bits: i32,
        mode: &str,
    ) -> (MxArray, MxArray, Option<MxArray>) {
        let mode_c = CString::new(mode).unwrap();
        let mut w_ptr = ptr::null_mut();
        let mut s_ptr = ptr::null_mut();
        let mut b_ptr = ptr::null_mut();
        let ok = unsafe {
            sys::mlx_quantize(
                weight.as_raw_ptr(),
                group_size,
                bits,
                mode_c.as_ptr(),
                &mut w_ptr,
                &mut s_ptr,
                &mut b_ptr,
            )
        };
        assert!(ok, "mlx_quantize failed for mode={mode}");
        let w = MxArray::from_handle(w_ptr, "test_quant_w").unwrap();
        let s = MxArray::from_handle(s_ptr, "test_quant_s").unwrap();
        let b = (!b_ptr.is_null()).then(|| MxArray::from_handle(b_ptr, "test_quant_b").unwrap());
        (w, s, b)
    }

    #[test]
    fn audio_tower_fused_matches_unfused_and_chunked_conv() {
        for (dtype, tol) in [(DType::Float32, 1e-4_f32), (DType::BFloat16, 4e-2_f32)] {
            let num_mel_bins = 16usize;
            let downsample = 8usize;
            let d_model = 32usize;
            let heads = 4usize;
            let ffn_dim = 48usize;
            let layers = 2usize;
            let output_dim = 24usize;
            let n_window = 4usize;
            let chunk_len = n_window * 2; // 8
            let n_window_infer = 16usize; // 2 chunks per attention window

            // 16 mel bins -> 8 -> 4 -> 2 after 3 stride-2 convs.
            let post_freq = AudioTower::post_cnn_length(num_mel_bins);
            let conv_out_in = downsample * post_freq;

            let mut params = HashMap::new();
            params.insert(
                "audio_tower.conv2d1.weight".into(),
                det_tensor(&[downsample as i64, 3, 3, 1], 11, 0.25, dtype),
            );
            params.insert(
                "audio_tower.conv2d1.bias".into(),
                det_tensor(&[downsample as i64], 12, 0.05, dtype),
            );
            params.insert(
                "audio_tower.conv2d2.weight".into(),
                det_tensor(
                    &[downsample as i64, 3, 3, downsample as i64],
                    13,
                    0.2,
                    dtype,
                ),
            );
            params.insert(
                "audio_tower.conv2d2.bias".into(),
                det_tensor(&[downsample as i64], 14, 0.05, dtype),
            );
            params.insert(
                "audio_tower.conv2d3.weight".into(),
                det_tensor(
                    &[downsample as i64, 3, 3, downsample as i64],
                    15,
                    0.2,
                    dtype,
                ),
            );
            params.insert(
                "audio_tower.conv2d3.bias".into(),
                det_tensor(&[downsample as i64], 16, 0.05, dtype),
            );
            params.insert(
                "audio_tower.conv_out.weight".into(),
                det_tensor(&[d_model as i64, conv_out_in as i64], 17, 0.2, dtype),
            );
            for l in 0..layers {
                let p = format!("audio_tower.layers.{l}");
                for (name, shape, s) in [
                    (
                        "self_attn.q_proj.weight",
                        vec![d_model as i64, d_model as i64],
                        100 + l * 20,
                    ),
                    ("self_attn.q_proj.bias", vec![d_model as i64], 101 + l * 20),
                    (
                        "self_attn.k_proj.weight",
                        vec![d_model as i64, d_model as i64],
                        102 + l * 20,
                    ),
                    ("self_attn.k_proj.bias", vec![d_model as i64], 103 + l * 20),
                    (
                        "self_attn.v_proj.weight",
                        vec![d_model as i64, d_model as i64],
                        104 + l * 20,
                    ),
                    ("self_attn.v_proj.bias", vec![d_model as i64], 105 + l * 20),
                    (
                        "self_attn.out_proj.weight",
                        vec![d_model as i64, d_model as i64],
                        106 + l * 20,
                    ),
                    (
                        "self_attn.out_proj.bias",
                        vec![d_model as i64],
                        107 + l * 20,
                    ),
                    (
                        "self_attn_layer_norm.weight",
                        vec![d_model as i64],
                        108 + l * 20,
                    ),
                    (
                        "self_attn_layer_norm.bias",
                        vec![d_model as i64],
                        109 + l * 20,
                    ),
                    (
                        "fc1.weight",
                        vec![ffn_dim as i64, d_model as i64],
                        110 + l * 20,
                    ),
                    ("fc1.bias", vec![ffn_dim as i64], 111 + l * 20),
                    (
                        "fc2.weight",
                        vec![d_model as i64, ffn_dim as i64],
                        112 + l * 20,
                    ),
                    ("fc2.bias", vec![d_model as i64], 113 + l * 20),
                    (
                        "final_layer_norm.weight",
                        vec![d_model as i64],
                        114 + l * 20,
                    ),
                    ("final_layer_norm.bias", vec![d_model as i64], 115 + l * 20),
                ] {
                    let scale = if name.contains("norm.weight") {
                        0.3
                    } else {
                        0.15
                    };
                    let mut t = det_tensor(&shape, s, scale, dtype);
                    if name.contains("norm.weight") {
                        t = t.add_scalar(1.0).unwrap();
                    }
                    params.insert(format!("{p}.{name}"), t);
                }
            }
            params.insert(
                "audio_tower.ln_post.weight".into(),
                det_tensor(&[d_model as i64], 300, 0.2, dtype)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                "audio_tower.ln_post.bias".into(),
                det_tensor(&[d_model as i64], 301, 0.05, dtype),
            );
            params.insert(
                "multi_modal_projector.linear_1.weight".into(),
                det_tensor(&[d_model as i64, d_model as i64], 302, 0.15, dtype),
            );
            params.insert(
                "multi_modal_projector.linear_1.bias".into(),
                det_tensor(&[d_model as i64], 303, 0.05, dtype),
            );
            params.insert(
                "multi_modal_projector.linear_2.weight".into(),
                det_tensor(&[output_dim as i64, d_model as i64], 304, 0.15, dtype),
            );
            params.insert(
                "multi_modal_projector.linear_2.bias".into(),
                det_tensor(&[output_dim as i64], 305, 0.05, dtype),
            );

            let base_config = AudioConfig {
                d_model,
                downsample_hidden_size: downsample,
                encoder_attention_heads: heads,
                encoder_ffn_dim: ffn_dim,
                encoder_layers: layers,
                max_position_embeddings: 32,
                n_window,
                n_window_infer,
                num_mel_bins,
                output_dim,
                conv_chunksize: Some(64),
            };
            let tower_single = AudioTower::from_params(&params, base_config.clone()).unwrap();
            let tower_chunked = AudioTower::from_params(
                &params,
                AudioConfig {
                    conv_chunksize: Some(2),
                    ..base_config
                },
            )
            .unwrap();

            // Exercise single-window (`valid=5`), exact multi-window (`valid=32`, 4 chunks, rem=0),
            // and multi-window with remainder (`valid=37`, 5 chunks, partial last chunk, rem>0).
            for valid_frames in [5usize, 32, 37] {
                let padded_frames = valid_frames.div_ceil(chunk_len) * chunk_len;
                let num_chunks = padded_frames / chunk_len;
                let feat_arr = det_tensor(
                    &[num_chunks as i64, num_mel_bins as i64, chunk_len as i64, 1],
                    700 + valid_frames,
                    0.5,
                    dtype,
                );

                // Unfused reference matching the original pre-optimization graph.
                let ref_out = {
                    let conv = |name: &str| {
                        Conv2d::new(
                            params.get(&format!("audio_tower.{name}.weight")).unwrap(),
                            Some(params.get(&format!("audio_tower.{name}.bias")).unwrap()),
                            Some(vec![2, 2]),
                            Some(vec![1, 1]),
                            Some(vec![1, 1]),
                            Some(1),
                        )
                        .unwrap()
                    };
                    let mut h =
                        Activations::gelu_exact(&conv("conv2d1").forward(&feat_arr).unwrap())
                            .unwrap();
                    h = Activations::gelu_exact(&conv("conv2d2").forward(&h).unwrap()).unwrap();
                    h = Activations::gelu_exact(&conv("conv2d3").forward(&h).unwrap()).unwrap();
                    let ts = h.shape_at(2).unwrap();
                    let ch = h.shape_at(3).unwrap();
                    let fr = h.shape_at(1).unwrap();
                    h = h
                        .transpose(Some(&[0, 2, 3, 1]))
                        .unwrap()
                        .reshape(&[num_chunks as i64, ts, ch * fr])
                        .unwrap();
                    let conv_out = Linear::from_weights(
                        params.get("audio_tower.conv_out.weight").unwrap(),
                        None,
                    )
                    .unwrap();
                    h = conv_out
                        .forward(&h)
                        .unwrap()
                        .add(
                            &tower_single
                                .positional_embedding
                                .slice_axis(0, 0, ts)
                                .unwrap(),
                        )
                        .unwrap();
                    let mut packed = Vec::new();
                    let mut post_lens = Vec::new();
                    for chunk in 0..num_chunks {
                        let valid = valid_frames
                            .saturating_sub(chunk * chunk_len)
                            .min(chunk_len);
                        let post = AudioTower::post_cnn_length(valid);
                        post_lens.push(post);
                        if post > 0 {
                            packed.push(
                                h.slice_axis(0, chunk as i64, chunk as i64 + 1)
                                    .unwrap()
                                    .slice_axis(1, 0, post as i64)
                                    .unwrap()
                                    .reshape(&[post as i64, d_model as i64])
                                    .unwrap(),
                            );
                        }
                    }
                    h = MxArray::concatenate_many(packed.iter().collect(), Some(0)).unwrap();
                    let total = h.shape_at(0).unwrap() as usize;
                    let win_len =
                        post_lens.iter().copied().max().unwrap() * (n_window_infer / chunk_len);
                    let hd = (d_model / heads) as i64;
                    let scale = 1.0 / (hd as f64).sqrt();
                    for l in 0..layers {
                        let p = format!("audio_tower.layers.{l}");
                        let ln1 = LayerNorm::from_weights(
                            params
                                .get(&format!("{p}.self_attn_layer_norm.weight"))
                                .unwrap(),
                            Some(
                                params
                                    .get(&format!("{p}.self_attn_layer_norm.bias"))
                                    .unwrap(),
                            ),
                            Some(1e-5),
                        )
                        .unwrap();
                        let ln2 = LayerNorm::from_weights(
                            params.get(&format!("{p}.final_layer_norm.weight")).unwrap(),
                            Some(params.get(&format!("{p}.final_layer_norm.bias")).unwrap()),
                            Some(1e-5),
                        )
                        .unwrap();
                        let lin = |n: &str| {
                            Linear::from_weights(
                                params.get(&format!("{p}.{n}.weight")).unwrap(),
                                Some(params.get(&format!("{p}.{n}.bias")).unwrap()),
                            )
                            .unwrap()
                        };
                        let (qp, kp, vp, op) = (
                            lin("self_attn.q_proj"),
                            lin("self_attn.k_proj"),
                            lin("self_attn.v_proj"),
                            lin("self_attn.out_proj"),
                        );
                        let normed = ln1.forward(&h).unwrap();
                        let mut outs = Vec::new();
                        for start in (0..total).step_by(win_len) {
                            let end = (start + win_len).min(total);
                            let sl = normed.slice_axis(0, start as i64, end as i64).unwrap();
                            let t = (end - start) as i64;
                            let q = qp
                                .forward(&sl)
                                .unwrap()
                                .reshape(&[1, t, heads as i64, hd])
                                .unwrap()
                                .transpose(Some(&[0, 2, 1, 3]))
                                .unwrap();
                            let k = kp
                                .forward(&sl)
                                .unwrap()
                                .reshape(&[1, t, heads as i64, hd])
                                .unwrap()
                                .transpose(Some(&[0, 2, 1, 3]))
                                .unwrap();
                            let v = vp
                                .forward(&sl)
                                .unwrap()
                                .reshape(&[1, t, heads as i64, hd])
                                .unwrap()
                                .transpose(Some(&[0, 2, 1, 3]))
                                .unwrap();
                            let att = scaled_dot_product_attention(&q, &k, &v, scale, None)
                                .unwrap()
                                .transpose(Some(&[0, 2, 1, 3]))
                                .unwrap()
                                .reshape(&[t, d_model as i64])
                                .unwrap();
                            outs.push(op.forward(&att).unwrap());
                        }
                        let res = h
                            .add(
                                &MxArray::concatenate_many(outs.iter().collect(), Some(0)).unwrap(),
                            )
                            .unwrap();
                        let n2 = ln2.forward(&res).unwrap();
                        let act =
                            Activations::gelu_exact(&lin("fc1").forward(&n2).unwrap()).unwrap();
                        h = res.add(&lin("fc2").forward(&act).unwrap()).unwrap();
                    }
                    let ln_post = LayerNorm::from_weights(
                        params.get("audio_tower.ln_post.weight").unwrap(),
                        Some(params.get("audio_tower.ln_post.bias").unwrap()),
                        Some(1e-5),
                    )
                    .unwrap();
                    let p1 = Linear::from_weights(
                        params.get("multi_modal_projector.linear_1.weight").unwrap(),
                        Some(params.get("multi_modal_projector.linear_1.bias").unwrap()),
                    )
                    .unwrap();
                    let p2 = Linear::from_weights(
                        params.get("multi_modal_projector.linear_2.weight").unwrap(),
                        Some(params.get("multi_modal_projector.linear_2.bias").unwrap()),
                    )
                    .unwrap();
                    let h = ln_post.forward(&h).unwrap();
                    let h = Activations::gelu_exact(&p1.forward(&h).unwrap()).unwrap();
                    p2.forward(&h).unwrap()
                };

                let got_single = tower_single
                    .forward(GpuAudioFeatures {
                        features: feat_arr.clone(),
                        num_mels: num_mel_bins,
                        padded_frames,
                        valid_frames,
                    })
                    .unwrap();
                let got_chunked = tower_chunked
                    .forward(GpuAudioFeatures {
                        features: feat_arr,
                        num_mels: num_mel_bins,
                        padded_frames,
                        valid_frames,
                    })
                    .unwrap();

                assert_eq!(got_single.dtype().unwrap(), dtype);
                assert_eq!(got_chunked.dtype().unwrap(), dtype);
                assert_eq!(
                    got_single.shape().unwrap().as_ref(),
                    ref_out.shape().unwrap().as_ref()
                );
                assert_eq!(
                    got_chunked.shape().unwrap().as_ref(),
                    ref_out.shape().unwrap().as_ref()
                );

                let ref_v = ref_out
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();
                let single_v = got_single
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();
                let chunked_v = got_chunked
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();

                let max_ref_diff = ref_v
                    .iter()
                    .zip(&single_v)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_ref_diff <= tol,
                    "AudioTower fused vs unfused dtype={dtype:?} valid={valid_frames}: max_diff={max_ref_diff:e} > {tol:e}"
                );
                let max_chunk_diff = single_v
                    .iter()
                    .zip(&chunked_v)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_chunk_diff <= 1e-5,
                    "AudioTower chunked Conv2d mismatch dtype={dtype:?} valid={valid_frames}: max_diff={max_chunk_diff:e}"
                );
            }
        }
    }

    #[test]
    fn text_decoder_fused_plan_prefill_and_decode_match_reference() {
        use crate::array::mask::create_causal_mask;

        let hidden_size = 256usize;
        let num_heads = 2usize;
        let num_kv_heads = 1usize;
        let head_dim = 128usize;
        let intermediate_size = 512usize;
        let vocab_size = 64usize;
        let num_layers = 2usize;

        let text_config = TextConfig {
            head_dim,
            hidden_size,
            intermediate_size,
            max_position_embeddings: 1024,
            num_attention_heads: num_heads,
            num_hidden_layers: num_layers,
            num_key_value_heads: num_kv_heads,
            rms_norm_eps: 1e-6,
            rope_parameters: super::super::config::RopeParameters {
                rope_theta: 1_000_000.0,
            },
            tie_word_embeddings: true,
            vocab_size,
        };

        let modes: [Option<AsrQuantization>; 3] = [
            None,
            Some(AsrQuantization {
                bits: 4,
                group_size: 32,
                mode: "mxfp4".into(),
                symmetric_zero_point: None,
            }),
            Some(AsrQuantization {
                bits: 4,
                group_size: 64,
                mode: "affine".into(),
                symmetric_zero_point: None,
            }),
        ];

        for quant in modes {
            let mut params = HashMap::new();
            let emb_dense = det_tensor(
                &[vocab_size as i64, hidden_size as i64],
                1,
                0.08,
                DType::BFloat16,
            );
            let insert_linear =
                |params: &mut HashMap<String, MxArray>, base: &str, dense: MxArray| {
                    if let Some(q) = &quant {
                        let (w, s, b) = quantize_tensor(&dense, q.group_size, q.bits, &q.mode);
                        params.insert(format!("{base}.weight"), w);
                        params.insert(format!("{base}.scales"), s);
                        if let Some(b) = b {
                            params.insert(format!("{base}.biases"), b);
                        }
                    } else {
                        params.insert(format!("{base}.weight"), dense);
                    }
                };
            insert_linear(&mut params, "language_model.embed_tokens", emb_dense);
            params.insert(
                "language_model.norm.weight".into(),
                det_tensor(&[hidden_size as i64], 2, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            for l in 0..num_layers {
                let p = format!("language_model.layers.{l}");
                let seed = 100 + l * 30;
                params.insert(
                    format!("{p}.input_layernorm.weight"),
                    det_tensor(&[hidden_size as i64], seed, 0.1, DType::BFloat16)
                        .add_scalar(1.0)
                        .unwrap(),
                );
                params.insert(
                    format!("{p}.post_attention_layernorm.weight"),
                    det_tensor(&[hidden_size as i64], seed + 1, 0.1, DType::BFloat16)
                        .add_scalar(1.0)
                        .unwrap(),
                );
                params.insert(
                    format!("{p}.self_attn.q_norm.weight"),
                    det_tensor(&[head_dim as i64], seed + 2, 0.1, DType::BFloat16)
                        .add_scalar(1.0)
                        .unwrap(),
                );
                params.insert(
                    format!("{p}.self_attn.k_norm.weight"),
                    det_tensor(&[head_dim as i64], seed + 3, 0.1, DType::BFloat16)
                        .add_scalar(1.0)
                        .unwrap(),
                );
                insert_linear(
                    &mut params,
                    &format!("{p}.self_attn.q_proj"),
                    det_tensor(
                        &[(num_heads * head_dim) as i64, hidden_size as i64],
                        seed + 4,
                        0.05,
                        DType::BFloat16,
                    ),
                );
                insert_linear(
                    &mut params,
                    &format!("{p}.self_attn.k_proj"),
                    det_tensor(
                        &[(num_kv_heads * head_dim) as i64, hidden_size as i64],
                        seed + 5,
                        0.05,
                        DType::BFloat16,
                    ),
                );
                insert_linear(
                    &mut params,
                    &format!("{p}.self_attn.v_proj"),
                    det_tensor(
                        &[(num_kv_heads * head_dim) as i64, hidden_size as i64],
                        seed + 6,
                        0.05,
                        DType::BFloat16,
                    ),
                );
                insert_linear(
                    &mut params,
                    &format!("{p}.self_attn.o_proj"),
                    det_tensor(
                        &[hidden_size as i64, (num_heads * head_dim) as i64],
                        seed + 7,
                        0.05,
                        DType::BFloat16,
                    ),
                );
                insert_linear(
                    &mut params,
                    &format!("{p}.mlp.gate_proj"),
                    det_tensor(
                        &[intermediate_size as i64, hidden_size as i64],
                        seed + 8,
                        0.05,
                        DType::BFloat16,
                    ),
                );
                insert_linear(
                    &mut params,
                    &format!("{p}.mlp.up_proj"),
                    det_tensor(
                        &[intermediate_size as i64, hidden_size as i64],
                        seed + 9,
                        0.05,
                        DType::BFloat16,
                    ),
                );
                insert_linear(
                    &mut params,
                    &format!("{p}.mlp.down_proj"),
                    det_tensor(
                        &[hidden_size as i64, intermediate_size as i64],
                        seed + 10,
                        0.05,
                        DType::BFloat16,
                    ),
                );
            }

            let (decoder, live_weights) =
                TextDecoder::from_params(&params, text_config.clone(), quant.clone()).unwrap();
            // Verify live_weights excludes dead unstacked q/k/v/gate/up weights.
            let expected_live_count = match quant.as_ref().map(|q| q.mode.as_str()) {
                None => 1 + 1 + num_layers * (4 + 2), // emb + final_norm + layers*(4 norms + o + down)
                Some("mxfp4") => 2 + 1 + num_layers * (4 + 4), // emb(w,s) + final_norm + layers*(4 norms + 2*(w,s))
                Some("affine") => 3 + 1 + num_layers * (4 + 6), // emb(w,s,b) + final_norm + layers*(4 norms + 2*(w,s,b))
                _ => unreachable!(),
            };
            assert_eq!(live_weights.len(), expected_live_count);

            let ref_prefill = |embeds: &MxArray, caches: &mut [KVCache]| -> MxArray {
                let offset = caches.first().map(KVCache::get_offset).unwrap_or(0);
                let seq_len = embeds.shape_at(1).unwrap() as i32;
                let mask = (offset > 0 && seq_len > 1)
                    .then(|| create_causal_mask(seq_len, Some(offset), None).unwrap());
                let mut h = embeds.clone();
                for (layer, cache) in decoder.layers.iter().zip(caches.iter_mut()) {
                    h = layer
                        .forward_cached_without_attention_eval(&h, mask.as_ref(), cache)
                        .unwrap();
                }
                let normed = decoder.final_norm.forward(&h).unwrap();
                let s = normed.shape_at(1).unwrap();
                decoder
                    .embedding
                    .as_linear(&normed.slice_axis(1, s - 1, s).unwrap())
                    .unwrap()
                    .reshape(&[vocab_size as i64])
                    .unwrap()
            };

            let prompt_embeds = decoder.embed_token_ids(&[1, 5, 11, 23, 37]).unwrap();
            let mut fused_caches: Vec<KVCache> = (0..num_layers).map(|_| KVCache::new()).collect();
            let mut ref_caches: Vec<KVCache> = (0..num_layers).map(|_| KVCache::new()).collect();

            // Pre-reserve for prompt + generation + streaming suffix and check capacity stays fixed.
            decoder.reserve_caches(&mut fused_caches, 32).unwrap();
            assert!(fused_caches[0].keys_ref().is_none());
            let reserved_cap = fused_caches[0].pending_rows();
            assert_eq!(reserved_cap, KV_CACHE_CHUNK_SIZE as i64);

            // 1. Prefill at offset == 0
            let fused_logits_0 = decoder.prefill(&prompt_embeds, &mut fused_caches).unwrap();
            let ref_logits_0 = ref_prefill(&prompt_embeds, &mut ref_caches);
            assert_eq!(fused_caches[0].capacity().unwrap(), reserved_cap);
            assert_eq!(fused_caches[0].pending_rows(), 0);
            assert_eq!(fused_caches[0].get_offset(), 5);

            let tol = if quant.is_some() { 0.08 } else { 0.04 };
            let assert_close = |tag: &str, got: &MxArray, want: &MxArray| {
                let g = got
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();
                let w = want
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();
                let max_diff = g
                    .iter()
                    .zip(&w)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff <= tol,
                    "quant={quant:?} {tag}: max_diff={max_diff:e} > {tol:e}"
                );
            };
            assert_close("prefill_offset0", &fused_logits_0, &ref_logits_0);

            // 2. Two fused decode steps
            let mut kv = FusedKv::take(&mut fused_caches).unwrap();
            for tok in [17u32, 42u32] {
                let tok_arr = MxArray::from_uint32(&[tok], &[1]).unwrap();
                let got = decoder.decode_fused(&tok_arr, &mut kv).unwrap();
                let emb = decoder.embed_token_ids(&[tok]).unwrap();
                let want = ref_prefill(&emb, &mut ref_caches);
                assert_close(&format!("decode_tok_{tok}"), &got, &want);
            }
            kv.restore(&mut fused_caches);
            assert_eq!(fused_caches[0].capacity().unwrap(), reserved_cap);
            assert_eq!(fused_caches[0].get_offset(), 7);

            // 3. Streaming revision: trim to stable prefix (offset=3) and prefill offset > 0!
            for c in &mut fused_caches {
                c.trim(3);
            }
            for c in &mut ref_caches {
                c.trim(3);
            }
            let stream_suffix = decoder.embed_token_ids(&[9, 14, 28, 31]).unwrap();
            let fused_stream = decoder.prefill(&stream_suffix, &mut fused_caches).unwrap();
            let ref_stream = ref_prefill(&stream_suffix, &mut ref_caches);
            assert_eq!(fused_caches[0].get_offset(), 7);
            assert_eq!(fused_caches[0].capacity().unwrap(), reserved_cap);
            assert_close("streaming_prefill_offset3", &fused_stream, &ref_stream);

            // 4. Follow-up decode step after streaming prefill
            let mut kv2 = FusedKv::take(&mut fused_caches).unwrap();
            let tok_arr = MxArray::from_uint32(&[60], &[1]).unwrap();
            let got_after = decoder.decode_fused(&tok_arr, &mut kv2).unwrap();
            let want_after = ref_prefill(&decoder.embed_token_ids(&[60]).unwrap(), &mut ref_caches);
            assert_close("decode_after_stream_prefill", &got_after, &want_after);
            kv2.restore(&mut fused_caches);
        }

        // Verify audio embedding dtype cast in `embed_prompt_ids` prevents F16+BF16 -> F32 promotion.
        let mut f16_params = HashMap::new();
        f16_params.insert(
            "language_model.embed_tokens.weight".into(),
            det_tensor(
                &[vocab_size as i64, hidden_size as i64],
                501,
                0.05,
                DType::Float16,
            ),
        );
        f16_params.insert(
            "language_model.norm.weight".into(),
            det_tensor(&[hidden_size as i64], 502, 0.1, DType::Float16)
                .add_scalar(1.0)
                .unwrap(),
        );
        for l in 0..num_layers {
            let p = format!("language_model.layers.{l}");
            for (k, sh) in [
                ("input_layernorm.weight", vec![hidden_size as i64]),
                ("post_attention_layernorm.weight", vec![hidden_size as i64]),
                ("self_attn.q_norm.weight", vec![head_dim as i64]),
                ("self_attn.k_norm.weight", vec![head_dim as i64]),
                (
                    "self_attn.q_proj.weight",
                    vec![(num_heads * head_dim) as i64, hidden_size as i64],
                ),
                (
                    "self_attn.k_proj.weight",
                    vec![(num_kv_heads * head_dim) as i64, hidden_size as i64],
                ),
                (
                    "self_attn.v_proj.weight",
                    vec![(num_kv_heads * head_dim) as i64, hidden_size as i64],
                ),
                (
                    "self_attn.o_proj.weight",
                    vec![hidden_size as i64, (num_heads * head_dim) as i64],
                ),
                (
                    "mlp.gate_proj.weight",
                    vec![intermediate_size as i64, hidden_size as i64],
                ),
                (
                    "mlp.up_proj.weight",
                    vec![intermediate_size as i64, hidden_size as i64],
                ),
                (
                    "mlp.down_proj.weight",
                    vec![hidden_size as i64, intermediate_size as i64],
                ),
            ] {
                f16_params.insert(
                    format!("{p}.{k}"),
                    det_tensor(&sh, 510 + l, 0.05, DType::Float16),
                );
            }
        }
        let (f16_decoder, _) = TextDecoder::from_params(&f16_params, text_config, None).unwrap();
        let bf16_audio = det_tensor(&[3, hidden_size as i64], 600, 0.1, DType::BFloat16);
        let prompt = f16_decoder
            .embed_prompt_ids(&bf16_audio, &[1, 2], &[3, 4])
            .unwrap();
        assert_eq!(
            prompt.dtype().unwrap(),
            DType::Float16,
            "BF16 audio must cast to F16 prefix dtype instead of promoting to F32"
        );
        assert_eq!(
            prompt.shape().unwrap().as_ref(),
            &[1, 7, hidden_size as i64]
        );
    }

    #[test]
    fn text_decoder_reserve_caches_caps_horizon_and_grows_cleanly_on_decode() {
        use crate::array::mask::create_causal_mask;

        let hidden_size = 256usize;
        let num_heads = 2usize;
        let num_kv_heads = 1usize;
        let head_dim = 128usize;
        let intermediate_size = 512usize;
        let vocab_size = 64usize;
        let num_layers = 2usize;

        let text_config = TextConfig {
            head_dim,
            hidden_size,
            intermediate_size,
            max_position_embeddings: 65_536,
            num_attention_heads: num_heads,
            num_hidden_layers: num_layers,
            num_key_value_heads: num_kv_heads,
            rms_norm_eps: 1e-6,
            rope_parameters: super::super::config::RopeParameters {
                rope_theta: 1_000_000.0,
            },
            tie_word_embeddings: true,
            vocab_size,
        };

        let mut params = HashMap::new();
        params.insert(
            "language_model.embed_tokens.weight".into(),
            det_tensor(
                &[vocab_size as i64, hidden_size as i64],
                701,
                0.08,
                DType::BFloat16,
            ),
        );
        params.insert(
            "language_model.norm.weight".into(),
            det_tensor(&[hidden_size as i64], 702, 0.1, DType::BFloat16)
                .add_scalar(1.0)
                .unwrap(),
        );
        for l in 0..num_layers {
            let p = format!("language_model.layers.{l}");
            let seed = 800 + l * 30;
            params.insert(
                format!("{p}.input_layernorm.weight"),
                det_tensor(&[hidden_size as i64], seed, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.post_attention_layernorm.weight"),
                det_tensor(&[hidden_size as i64], seed + 1, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.self_attn.q_norm.weight"),
                det_tensor(&[head_dim as i64], seed + 2, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.self_attn.k_norm.weight"),
                det_tensor(&[head_dim as i64], seed + 3, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            for (name, shape, s_off) in [
                (
                    "self_attn.q_proj.weight",
                    [(num_heads * head_dim) as i64, hidden_size as i64],
                    4,
                ),
                (
                    "self_attn.k_proj.weight",
                    [(num_kv_heads * head_dim) as i64, hidden_size as i64],
                    5,
                ),
                (
                    "self_attn.v_proj.weight",
                    [(num_kv_heads * head_dim) as i64, hidden_size as i64],
                    6,
                ),
                (
                    "self_attn.o_proj.weight",
                    [hidden_size as i64, (num_heads * head_dim) as i64],
                    7,
                ),
                (
                    "mlp.gate_proj.weight",
                    [intermediate_size as i64, hidden_size as i64],
                    8,
                ),
                (
                    "mlp.up_proj.weight",
                    [intermediate_size as i64, hidden_size as i64],
                    9,
                ),
                (
                    "mlp.down_proj.weight",
                    [hidden_size as i64, intermediate_size as i64],
                    10,
                ),
            ] {
                params.insert(
                    format!("{p}.{name}"),
                    det_tensor(&shape, seed + s_off, 0.05, DType::BFloat16),
                );
            }
        }
        let (decoder, _) = TextDecoder::from_params(&params, text_config, None).unwrap();

        // 1. Huge max_tokens budget (60_000) must cap initial KV reservation to
        //    `(prompt + ASR_RESERVE_DECODE_HORIZON)` rounded to `KV_CACHE_CHUNK_SIZE`,
        //    deferring allocation until prefill computes actual per-layer K/V dtypes.
        let mut capped_caches: Vec<KVCache> = (0..num_layers).map(|_| KVCache::new()).collect();
        let prompt_positions = 20usize;
        let huge_max_tokens = 60_000usize;
        decoder
            .reserve_caches(
                &mut capped_caches,
                asr_reserve_rows(prompt_positions, huge_max_tokens),
            )
            .unwrap();
        let expected_cap = (prompt_positions + ASR_RESERVE_DECODE_HORIZON)
            .div_ceil(KV_CACHE_CHUNK_SIZE)
            * KV_CACHE_CHUNK_SIZE;
        assert_eq!(expected_cap, 768);
        for cache in &capped_caches {
            assert!(cache.keys_ref().is_none());
            assert_eq!(cache.pending_rows(), expected_cap as i64);
        }
        let short_ids: Vec<u32> = (0..prompt_positions)
            .map(|i| (i % vocab_size) as u32)
            .collect();
        let short_embeds = decoder.embed_token_ids(&short_ids).unwrap();
        let _ = decoder.prefill(&short_embeds, &mut capped_caches).unwrap();
        for cache in &capped_caches {
            assert_eq!(cache.capacity().unwrap(), expected_cap as i64);
            assert_eq!(cache.pending_rows(), 0);
        }
        // Re-reserving on existing caches (streaming path) with a huge budget
        // also stays bounded by `ASR_RESERVE_DECODE_HORIZON`.
        decoder
            .reserve_caches(&mut capped_caches, asr_reserve_rows(300, huge_max_tokens))
            .unwrap();
        let expected_grown_cap =
            (300 + ASR_RESERVE_DECODE_HORIZON).div_ceil(KV_CACHE_CHUNK_SIZE) * KV_CACHE_CHUNK_SIZE;
        assert_eq!(expected_grown_cap, 1024);
        for cache in &capped_caches {
            assert_eq!(cache.capacity().unwrap(), expected_grown_cap as i64);
        }

        // 2. Generation past the initial reserved capacity grows KV buffers
        //    smoothly in `KV_CACHE_CHUNK_SIZE` slabs and preserves logits.
        let prompt_len = KV_CACHE_CHUNK_SIZE - 6; // 250 tokens -> reserves 256 rows
        let prompt_ids: Vec<u32> = (0..prompt_len).map(|i| (i % vocab_size) as u32).collect();
        let prompt_embeds = decoder.embed_token_ids(&prompt_ids).unwrap();
        let mut fused_caches: Vec<KVCache> = (0..num_layers).map(|_| KVCache::new()).collect();
        let mut ref_caches: Vec<KVCache> = (0..num_layers).map(|_| KVCache::new()).collect();

        decoder
            .reserve_caches(&mut fused_caches, asr_reserve_rows(prompt_len, 1))
            .unwrap();
        assert!(fused_caches[0].keys_ref().is_none());
        assert_eq!(fused_caches[0].pending_rows(), KV_CACHE_CHUNK_SIZE as i64);

        let ref_step = |embeds: &MxArray, caches: &mut [KVCache]| -> MxArray {
            let offset = caches.first().map(KVCache::get_offset).unwrap_or(0);
            let seq_len = embeds.shape_at(1).unwrap() as i32;
            let mask = (offset > 0 && seq_len > 1)
                .then(|| create_causal_mask(seq_len, Some(offset), None).unwrap());
            let mut h = embeds.clone();
            for (layer, cache) in decoder.layers.iter().zip(caches.iter_mut()) {
                h = layer
                    .forward_cached_without_attention_eval(&h, mask.as_ref(), cache)
                    .unwrap();
            }
            let normed = decoder.final_norm.forward(&h).unwrap();
            let s = normed.shape_at(1).unwrap();
            decoder
                .embedding
                .as_linear(&normed.slice_axis(1, s - 1, s).unwrap())
                .unwrap()
                .reshape(&[vocab_size as i64])
                .unwrap()
        };

        let fused_prefill = decoder.prefill(&prompt_embeds, &mut fused_caches).unwrap();
        let ref_prefill = ref_step(&prompt_embeds, &mut ref_caches);
        assert_eq!(fused_caches[0].get_offset(), prompt_len as i32);
        assert_eq!(
            fused_caches[0].capacity().unwrap(),
            KV_CACHE_CHUNK_SIZE as i64
        );
        let check_close = |tag: &str, got: &MxArray, want: &MxArray| {
            let g = got
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let w = want
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let max_diff = g
                .iter()
                .zip(&w)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff <= 0.05, "{tag}: max_diff={max_diff:e} > 0.05");
        };
        check_close("prefill", &fused_prefill, &ref_prefill);

        // Decode 12 tokens so total length reaches 262 > initial capacity (256).
        let mut kv = FusedKv::take(&mut fused_caches).unwrap();
        for step_idx in 0..12u32 {
            let tok = (step_idx * 7 + 3) % vocab_size as u32;
            let tok_arr = MxArray::from_uint32(&[tok], &[1]).unwrap();
            let got = decoder.decode_fused(&tok_arr, &mut kv).unwrap();
            let emb = decoder.embed_token_ids(&[tok]).unwrap();
            let want = ref_step(&emb, &mut ref_caches);
            check_close(&format!("decode_past_cap_step_{step_idx}"), &got, &want);
        }
        kv.restore(&mut fused_caches);
        assert_eq!(fused_caches[0].get_offset(), (prompt_len + 12) as i32);
        assert_eq!(
            fused_caches[0].capacity().unwrap(),
            (2 * KV_CACHE_CHUNK_SIZE) as i64
        );
    }

    #[test]
    fn text_decoder_mixed_dtype_reservation_preserves_kv_dtype_and_logits() {
        let hidden_size = 256usize;
        let num_heads = 2usize;
        let num_kv_heads = 1usize;
        let head_dim = 128usize;
        let intermediate_size = 512usize;
        let vocab_size = 64usize;
        let num_layers = 2usize;

        let text_config = TextConfig {
            head_dim,
            hidden_size,
            intermediate_size,
            max_position_embeddings: 8192,
            num_attention_heads: num_heads,
            num_hidden_layers: num_layers,
            num_key_value_heads: num_kv_heads,
            rms_norm_eps: 1e-6,
            rope_parameters: super::super::config::RopeParameters {
                rope_theta: 1_000_000.0,
            },
            tie_word_embeddings: true,
            vocab_size,
        };

        // Mixed-dtype checkpoint fixture: BF16 embeddings & projections with
        // FP32 `input_layernorm`, causing K/V tensors to promote to FP32 even
        // though `prompt_embeddings` is BF16.
        let mut params = HashMap::new();
        params.insert(
            "language_model.embed_tokens.weight".into(),
            det_tensor(
                &[vocab_size as i64, hidden_size as i64],
                901,
                0.08,
                DType::BFloat16,
            ),
        );
        params.insert(
            "language_model.norm.weight".into(),
            det_tensor(&[hidden_size as i64], 902, 0.1, DType::BFloat16)
                .add_scalar(1.0)
                .unwrap(),
        );
        for l in 0..num_layers {
            let p = format!("language_model.layers.{l}");
            let seed = 950 + l * 30;
            params.insert(
                format!("{p}.input_layernorm.weight"),
                det_tensor(&[hidden_size as i64], seed, 0.1, DType::Float32)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.post_attention_layernorm.weight"),
                det_tensor(&[hidden_size as i64], seed + 1, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.self_attn.q_norm.weight"),
                det_tensor(&[head_dim as i64], seed + 2, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.self_attn.k_norm.weight"),
                det_tensor(&[head_dim as i64], seed + 3, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            for (name, shape, s_off) in [
                (
                    "self_attn.q_proj.weight",
                    [(num_heads * head_dim) as i64, hidden_size as i64],
                    4,
                ),
                (
                    "self_attn.k_proj.weight",
                    [(num_kv_heads * head_dim) as i64, hidden_size as i64],
                    5,
                ),
                (
                    "self_attn.v_proj.weight",
                    [(num_kv_heads * head_dim) as i64, hidden_size as i64],
                    6,
                ),
                (
                    "self_attn.o_proj.weight",
                    [hidden_size as i64, (num_heads * head_dim) as i64],
                    7,
                ),
                (
                    "mlp.gate_proj.weight",
                    [intermediate_size as i64, hidden_size as i64],
                    8,
                ),
                (
                    "mlp.up_proj.weight",
                    [intermediate_size as i64, hidden_size as i64],
                    9,
                ),
                (
                    "mlp.down_proj.weight",
                    [hidden_size as i64, intermediate_size as i64],
                    10,
                ),
            ] {
                params.insert(
                    format!("{p}.{name}"),
                    det_tensor(&shape, seed + s_off, 0.05, DType::BFloat16),
                );
            }
        }
        let (decoder, _) = TextDecoder::from_params(&params, text_config, None).unwrap();

        let prompt_ids = [1u32, 7, 13, 21, 35, 49];
        let prompt_embeds = decoder.embed_token_ids(&prompt_ids).unwrap();
        assert_eq!(prompt_embeds.dtype().unwrap(), DType::BFloat16);

        let mut reserved_caches: Vec<KVCache> = (0..num_layers).map(|_| KVCache::new()).collect();
        let mut unreserved_caches: Vec<KVCache> = (0..num_layers).map(|_| KVCache::new()).collect();

        // Reserve 600 rows -> rounds up to 768 without eagerly allocating BF16 buffers.
        let reserve_rows = 600usize;
        let expected_cap = reserve_rows.div_ceil(KV_CACHE_CHUNK_SIZE) * KV_CACHE_CHUNK_SIZE;
        assert_eq!(expected_cap, 768);
        decoder
            .reserve_caches(&mut reserved_caches, reserve_rows)
            .unwrap();
        for cache in &reserved_caches {
            assert!(cache.keys_ref().is_none());
            assert!(cache.values_ref().is_none());
            assert_eq!(cache.pending_rows(), expected_cap as i64);
        }

        let logits_reserved = decoder
            .prefill(&prompt_embeds, &mut reserved_caches)
            .unwrap();
        let logits_unreserved = decoder
            .prefill(&prompt_embeds, &mut unreserved_caches)
            .unwrap();

        // 1. Reserved prefill allocated FP32 K/V buffers at the reserved capacity (NOT BF16).
        for (layer_idx, cache) in reserved_caches.iter().enumerate() {
            let k = cache.keys_ref().expect("reserved keys allocated");
            let v = cache.values_ref().expect("reserved values allocated");
            assert_eq!(
                k.dtype().unwrap(),
                DType::Float32,
                "layer {layer_idx} K dtype must stay Float32"
            );
            assert_eq!(
                v.dtype().unwrap(),
                DType::Float32,
                "layer {layer_idx} V dtype must stay Float32"
            );
            assert_eq!(cache.capacity().unwrap(), expected_cap as i64);
            assert_eq!(cache.pending_rows(), 0);
        }
        assert_eq!(
            unreserved_caches[0].capacity().unwrap(),
            KV_CACHE_CHUNK_SIZE as i64
        );
        assert_eq!(
            unreserved_caches[0].keys_ref().unwrap().dtype().unwrap(),
            DType::Float32
        );

        let assert_bit_identical = |tag: &str, a: &MxArray, b: &MxArray| {
            assert_eq!(a.dtype().unwrap(), b.dtype().unwrap(), "{tag}: dtype");
            let av: Vec<u32> = a
                .to_float32_vec()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            let bv: Vec<u32> = b
                .to_float32_vec()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(av, bv, "{tag}: logits must be bit-identical");
        };

        // 2. Reserved vs unreserved prefill + decode logits are bit-identical.
        assert_bit_identical("prefill", &logits_reserved, &logits_unreserved);

        let mut kv_res = FusedKv::take(&mut reserved_caches).unwrap();
        let mut kv_unres = FusedKv::take(&mut unreserved_caches).unwrap();
        for tok in [3u32, 19, 44, 61] {
            let tok_arr = MxArray::from_uint32(&[tok], &[1]).unwrap();
            let got_res = decoder.decode_fused(&tok_arr, &mut kv_res).unwrap();
            let got_unres = decoder.decode_fused(&tok_arr, &mut kv_unres).unwrap();
            assert_bit_identical(&format!("decode_tok_{tok}"), &got_res, &got_unres);
        }
        kv_res.restore(&mut reserved_caches);
        kv_unres.restore(&mut unreserved_caches);

        // 3. Growing a live reserved cache preserves FP32 K/V dtype.
        decoder.reserve_caches(&mut reserved_caches, 900).unwrap();
        for (layer_idx, cache) in reserved_caches.iter().enumerate() {
            assert_eq!(cache.capacity().unwrap(), 1024);
            assert_eq!(
                cache.keys_ref().unwrap().dtype().unwrap(),
                DType::Float32,
                "layer {layer_idx} grown K dtype must stay Float32"
            );
            assert_eq!(
                cache.values_ref().unwrap().dtype().unwrap(),
                DType::Float32,
                "layer {layer_idx} grown V dtype must stay Float32"
            );
        }
    }

    #[test]
    fn text_decoder_fp32_knorm_promotes_key_cache_dtype_and_matches_reference() {
        let hidden_size = 256usize;
        let num_heads = 2usize;
        let num_kv_heads = 1usize;
        let head_dim = 128usize;
        let intermediate_size = 512usize;
        let vocab_size = 64usize;
        let num_layers = 2usize;

        let text_config = TextConfig {
            head_dim,
            hidden_size,
            intermediate_size,
            max_position_embeddings: 8192,
            num_attention_heads: num_heads,
            num_hidden_layers: num_layers,
            num_key_value_heads: num_kv_heads,
            rms_norm_eps: 1e-6,
            rope_parameters: super::super::config::RopeParameters {
                rope_theta: 1_000_000.0,
            },
            tie_word_embeddings: true,
            vocab_size,
        };

        // BF16 projections and BF16 input_layernorm, with FP32 k_norm only:
        // K-projection starts BF16 and promotes to FP32 during QK-Norm, so
        // the fused plan's key cache must be allocated as FP32 (not BF16).
        let mut params = HashMap::new();
        params.insert(
            "language_model.embed_tokens.weight".into(),
            det_tensor(
                &[vocab_size as i64, hidden_size as i64],
                1201,
                0.08,
                DType::BFloat16,
            ),
        );
        params.insert(
            "language_model.norm.weight".into(),
            det_tensor(&[hidden_size as i64], 1202, 0.1, DType::BFloat16)
                .add_scalar(1.0)
                .unwrap(),
        );
        for l in 0..num_layers {
            let p = format!("language_model.layers.{l}");
            let seed = 1250 + l * 30;
            params.insert(
                format!("{p}.input_layernorm.weight"),
                det_tensor(&[hidden_size as i64], seed, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.post_attention_layernorm.weight"),
                det_tensor(&[hidden_size as i64], seed + 1, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.self_attn.q_norm.weight"),
                det_tensor(&[head_dim as i64], seed + 2, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.self_attn.k_norm.weight"),
                det_tensor(&[head_dim as i64], seed + 3, 0.1, DType::Float32)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            for (name, shape, s_off) in [
                (
                    "self_attn.q_proj.weight",
                    [(num_heads * head_dim) as i64, hidden_size as i64],
                    4,
                ),
                (
                    "self_attn.k_proj.weight",
                    [(num_kv_heads * head_dim) as i64, hidden_size as i64],
                    5,
                ),
                (
                    "self_attn.v_proj.weight",
                    [(num_kv_heads * head_dim) as i64, hidden_size as i64],
                    6,
                ),
                (
                    "self_attn.o_proj.weight",
                    [hidden_size as i64, (num_heads * head_dim) as i64],
                    7,
                ),
                (
                    "mlp.gate_proj.weight",
                    [intermediate_size as i64, hidden_size as i64],
                    8,
                ),
                (
                    "mlp.up_proj.weight",
                    [intermediate_size as i64, hidden_size as i64],
                    9,
                ),
                (
                    "mlp.down_proj.weight",
                    [hidden_size as i64, intermediate_size as i64],
                    10,
                ),
            ] {
                params.insert(
                    format!("{p}.{name}"),
                    det_tensor(&shape, seed + s_off, 0.05, DType::BFloat16),
                );
            }
        }
        let (decoder, _) = TextDecoder::from_params(&params, text_config, None).unwrap();

        let prompt_ids = [1u32, 7, 13, 21, 35, 49];
        let prompt_embeds = decoder.embed_token_ids(&prompt_ids).unwrap();
        let mut fused_caches: Vec<KVCache> = (0..num_layers).map(|_| KVCache::new()).collect();
        let mut ref_caches: Vec<KVCache> = (0..num_layers).map(|_| KVCache::new()).collect();

        let ref_step = |embeds: &MxArray, caches: &mut [KVCache]| -> MxArray {
            let offset = caches.first().map(KVCache::get_offset).unwrap_or(0);
            let seq_len = embeds.shape_at(1).unwrap() as i32;
            let mask = (offset > 0 && seq_len > 1).then(|| {
                crate::array::mask::create_causal_mask(seq_len, Some(offset), None).unwrap()
            });
            let mut h = embeds.clone();
            for (layer, cache) in decoder.layers.iter().zip(caches.iter_mut()) {
                h = layer
                    .forward_cached_without_attention_eval(&h, mask.as_ref(), cache)
                    .unwrap();
            }
            let normed = decoder.final_norm.forward(&h).unwrap();
            let s = normed.shape_at(1).unwrap();
            decoder
                .embedding
                .as_linear(&normed.slice_axis(1, s - 1, s).unwrap())
                .unwrap()
                .reshape(&[vocab_size as i64])
                .unwrap()
        };

        let fused_prefill = decoder.prefill(&prompt_embeds, &mut fused_caches).unwrap();
        let ref_prefill = ref_step(&prompt_embeds, &mut ref_caches);

        for (layer_idx, (fc, rc)) in fused_caches.iter().zip(&ref_caches).enumerate() {
            assert_eq!(
                fc.keys_ref().unwrap().dtype().unwrap(),
                DType::Float32,
                "layer {layer_idx} fused K cache must retain FP32 promoted by k_norm"
            );
            assert_eq!(
                fc.keys_ref().unwrap().dtype().unwrap(),
                rc.keys_ref().unwrap().dtype().unwrap(),
                "layer {layer_idx} fused vs ref K cache dtype"
            );
            assert_eq!(
                fc.values_ref().unwrap().dtype().unwrap(),
                rc.values_ref().unwrap().dtype().unwrap(),
                "layer {layer_idx} fused vs ref V cache dtype"
            );
        }

        let check_close = |tag: &str, got: &MxArray, want: &MxArray| {
            let g = got
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let w = want
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let max_diff = g
                .iter()
                .zip(&w)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff <= 1e-2, "{tag}: max_diff={max_diff}");
        };
        check_close("fp32_knorm_prefill", &fused_prefill, &ref_prefill);

        let mut kv_fused = FusedKv::take(&mut fused_caches).unwrap();
        for tok in [3u32, 19, 44, 61] {
            let tok_arr = MxArray::from_uint32(&[tok], &[1]).unwrap();
            let got = decoder.decode_fused(&tok_arr, &mut kv_fused).unwrap();
            let tok_emb = decoder.embed_token_ids(&[tok]).unwrap();
            let want = ref_step(&tok_emb, &mut ref_caches);
            check_close(&format!("fp32_knorm_decode_{tok}"), &got, &want);
        }
        kv_fused.restore(&mut fused_caches);
    }

    #[test]
    fn text_decoder_production_validation_rejects_malformed_dense_and_packed_weights() {
        let hidden_size = 128usize;
        let num_heads = 2usize;
        let num_kv_heads = 1usize;
        let head_dim = 64usize;
        let intermediate_size = 256usize;
        let vocab_size = 64usize;
        let num_layers = 1usize;

        let text_config = TextConfig {
            head_dim,
            hidden_size,
            intermediate_size,
            max_position_embeddings: 1024,
            num_attention_heads: num_heads,
            num_hidden_layers: num_layers,
            num_key_value_heads: num_kv_heads,
            rms_norm_eps: 1e-6,
            rope_parameters: super::super::config::RopeParameters {
                rope_theta: 1_000_000.0,
            },
            tie_word_embeddings: true,
            vocab_size,
        };

        let build_params = |quant: Option<&AsrQuantization>| -> HashMap<String, MxArray> {
            let mut params = HashMap::new();
            let insert_linear =
                |params: &mut HashMap<String, MxArray>, base: &str, dense: MxArray| {
                    if let Some(q) = quant {
                        let (w, s, b) = quantize_tensor(&dense, q.group_size, q.bits, &q.mode);
                        params.insert(format!("{base}.weight"), w);
                        params.insert(format!("{base}.scales"), s);
                        if let Some(b) = b {
                            params.insert(format!("{base}.biases"), b);
                        }
                    } else {
                        params.insert(format!("{base}.weight"), dense);
                    }
                };
            insert_linear(
                &mut params,
                "language_model.embed_tokens",
                det_tensor(
                    &[vocab_size as i64, hidden_size as i64],
                    1,
                    0.08,
                    DType::BFloat16,
                ),
            );
            params.insert(
                "language_model.norm.weight".into(),
                det_tensor(&[hidden_size as i64], 2, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            let p = "language_model.layers.0";
            params.insert(
                format!("{p}.input_layernorm.weight"),
                det_tensor(&[hidden_size as i64], 10, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.post_attention_layernorm.weight"),
                det_tensor(&[hidden_size as i64], 11, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.self_attn.q_norm.weight"),
                det_tensor(&[head_dim as i64], 12, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            params.insert(
                format!("{p}.self_attn.k_norm.weight"),
                det_tensor(&[head_dim as i64], 13, 0.1, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            for (suffix, shape, seed) in [
                (
                    "self_attn.q_proj",
                    [(num_heads * head_dim) as i64, hidden_size as i64],
                    14,
                ),
                (
                    "self_attn.k_proj",
                    [(num_kv_heads * head_dim) as i64, hidden_size as i64],
                    15,
                ),
                (
                    "self_attn.v_proj",
                    [(num_kv_heads * head_dim) as i64, hidden_size as i64],
                    16,
                ),
                (
                    "self_attn.o_proj",
                    [hidden_size as i64, (num_heads * head_dim) as i64],
                    17,
                ),
                (
                    "mlp.gate_proj",
                    [intermediate_size as i64, hidden_size as i64],
                    18,
                ),
                (
                    "mlp.up_proj",
                    [intermediate_size as i64, hidden_size as i64],
                    19,
                ),
                (
                    "mlp.down_proj",
                    [hidden_size as i64, intermediate_size as i64],
                    20,
                ),
            ] {
                insert_linear(
                    &mut params,
                    &format!("{p}.{suffix}"),
                    det_tensor(&shape, seed, 0.05, DType::BFloat16),
                );
            }
            params
        };

        // 1. Dense checkpoint validation (including 1-row `o_proj.weight` which would
        //    silently broadcast in `hidden + attn_out` without production validation).
        let dense_base = build_params(None);
        TextDecoder::validate_params(&dense_base, &text_config, None).unwrap();

        let dense_cases: Vec<(&str, &str, Box<dyn Fn(&mut HashMap<String, MxArray>)>)> = vec![
            (
                "1-row o_proj.weight",
                "o_proj.weight",
                Box::new(|p| {
                    p.insert(
                        "language_model.layers.0.self_attn.o_proj.weight".into(),
                        det_tensor(
                            &[1, (num_heads * head_dim) as i64],
                            99,
                            0.05,
                            DType::BFloat16,
                        ),
                    );
                }),
            ),
            (
                "1-row down_proj.weight",
                "down_proj.weight",
                Box::new(|p| {
                    p.insert(
                        "language_model.layers.0.mlp.down_proj.weight".into(),
                        det_tensor(&[1, intermediate_size as i64], 99, 0.05, DType::BFloat16),
                    );
                }),
            ),
            (
                "wrong q_norm.weight length",
                "q_norm.weight",
                Box::new(|p| {
                    p.insert(
                        "language_model.layers.0.self_attn.q_norm.weight".into(),
                        det_tensor(&[hidden_size as i64], 99, 0.05, DType::BFloat16),
                    );
                }),
            ),
            (
                "wrong final norm.weight length",
                "language_model.norm.weight",
                Box::new(|p| {
                    p.insert(
                        "language_model.norm.weight".into(),
                        det_tensor(&[1], 99, 0.05, DType::BFloat16),
                    );
                }),
            ),
            (
                "wrong embed_tokens.weight shape",
                "embed_tokens.weight",
                Box::new(|p| {
                    p.insert(
                        "language_model.embed_tokens.weight".into(),
                        det_tensor(&[1, hidden_size as i64], 99, 0.05, DType::BFloat16),
                    );
                }),
            ),
        ];

        for (label, expected_substr, mutate) in dense_cases {
            let mut bad = dense_base.clone();
            mutate(&mut bad);
            // Assert production validator rejects directly (independent of #[cfg(test)] layers).
            let val_err = TextDecoder::validate_params(&bad, &text_config, None)
                .err()
                .unwrap_or_else(|| panic!("validate_params must reject {label}"));
            assert!(
                val_err.reason.contains("Qwen3-ASR") && val_err.reason.contains(expected_substr),
                "{label}: unexpected validate_params error: {:?}",
                val_err.reason
            );
            // Assert TextDecoder::from_params surfaces the production validator error before
            // constructing any test layers or fused plan.
            let load_err = TextDecoder::from_params(&bad, text_config.clone(), None)
                .err()
                .unwrap_or_else(|| panic!("TextDecoder::from_params must reject {label}"));
            assert!(
                load_err.reason.contains("Qwen3-ASR") && load_err.reason.contains(expected_substr),
                "{label}: unexpected from_params error: {:?}",
                load_err.reason
            );
        }

        // Untied config rejected unconditionally by production validator.
        let mut untied_cfg = text_config.clone();
        untied_cfg.tie_word_embeddings = false;
        assert!(TextDecoder::validate_params(&dense_base, &untied_cfg, None).is_err());
        assert!(TextDecoder::from_params(&dense_base, untied_cfg, None).is_err());

        // 2. Affine packed checkpoint validation (malformed packed weights, scales, sidecars).
        let affine_q = AsrQuantization {
            bits: 4,
            group_size: 64,
            mode: "affine".into(),
            symmetric_zero_point: None,
        };
        let affine_base = build_params(Some(&affine_q));
        TextDecoder::validate_params(&affine_base, &text_config, Some(&affine_q)).unwrap();

        let packed_cols = (num_heads * head_dim * affine_q.bits as usize / 32) as i64;
        let sidecar_cols = (num_heads * head_dim / affine_q.group_size as usize) as i64;
        let affine_cases: Vec<(&str, Box<dyn Fn(&mut HashMap<String, MxArray>)>)> = vec![
            (
                "1-row packed o_proj.weight",
                Box::new(|p| {
                    p.insert(
                        "language_model.layers.0.self_attn.o_proj.weight".into(),
                        MxArray::zeros(&[1, packed_cols], Some(DType::Uint32)).unwrap(),
                    );
                }),
            ),
            (
                "wrong packed o_proj.scales shape",
                Box::new(|p| {
                    p.insert(
                        "language_model.layers.0.self_attn.o_proj.scales".into(),
                        MxArray::zeros(&[hidden_size as i64, 1], Some(DType::BFloat16)).unwrap(),
                    );
                }),
            ),
            (
                "missing affine o_proj.biases",
                Box::new(|p| {
                    p.remove("language_model.layers.0.self_attn.o_proj.biases");
                }),
            ),
            (
                "non-floating affine o_proj.biases dtype",
                Box::new(|p| {
                    p.insert(
                        "language_model.layers.0.self_attn.o_proj.biases".into(),
                        MxArray::zeros(&[hidden_size as i64, sidecar_cols], Some(DType::Int32))
                            .unwrap(),
                    );
                }),
            ),
            (
                "non-uint32 packed o_proj.weight",
                Box::new(|p| {
                    p.insert(
                        "language_model.layers.0.self_attn.o_proj.weight".into(),
                        MxArray::zeros(&[hidden_size as i64, packed_cols], Some(DType::Int32))
                            .unwrap(),
                    );
                }),
            ),
            (
                "1-row packed embed_tokens.weight",
                Box::new(|p| {
                    p.insert(
                        "language_model.embed_tokens.weight".into(),
                        MxArray::zeros(&[1, packed_cols], Some(DType::Uint32)).unwrap(),
                    );
                }),
            ),
        ];

        for (label, mutate) in affine_cases {
            let mut bad = affine_base.clone();
            mutate(&mut bad);
            assert!(
                TextDecoder::validate_params(&bad, &text_config, Some(&affine_q)).is_err(),
                "validate_params must reject {label}"
            );
            assert!(
                TextDecoder::from_params(&bad, text_config.clone(), Some(affine_q.clone()))
                    .is_err(),
                "from_params must reject {label}"
            );
        }

        // Valid mixed-floating affine sidecars (BF16 scales + FP32 biases) must still pass.
        {
            let mut mixed = affine_base;
            let key = "language_model.layers.0.self_attn.o_proj.biases";
            let b_f32 = mixed.get(key).unwrap().astype(DType::Float32).unwrap();
            mixed.insert(key.into(), b_f32);
            TextDecoder::validate_params(&mixed, &text_config, Some(&affine_q)).unwrap();
            let _ = TextDecoder::from_params(&mixed, text_config.clone(), Some(affine_q)).unwrap();
        }

        // 3. MXFP4 packed checkpoint rejects unexpected `.biases`.
        let mxfp4_q = AsrQuantization {
            bits: 4,
            group_size: 32,
            mode: "mxfp4".into(),
            symmetric_zero_point: None,
        };
        let mut mxfp4_bad = build_params(Some(&mxfp4_q));
        mxfp4_bad.insert(
            "language_model.layers.0.self_attn.o_proj.biases".into(),
            MxArray::zeros(
                &[hidden_size as i64, (num_heads * head_dim / 32) as i64],
                Some(DType::BFloat16),
            )
            .unwrap(),
        );
        assert!(TextDecoder::validate_params(&mxfp4_bad, &text_config, Some(&mxfp4_q)).is_err());
        assert!(TextDecoder::from_params(&mxfp4_bad, text_config, Some(mxfp4_q)).is_err());
    }

    #[test]
    fn audio_attention_and_layer_from_params_reject_misaligned_shapes() {
        let num_mel_bins = 16usize;
        let downsample = 8usize;
        let d_model = 16usize;
        let heads = 4usize;
        let ffn_dim = 24usize;
        let output_dim = 16usize;
        let post_freq = AudioTower::post_cnn_length(num_mel_bins);
        let conv_out_in = downsample * post_freq;

        let config = AudioConfig {
            d_model,
            downsample_hidden_size: downsample,
            encoder_attention_heads: heads,
            encoder_ffn_dim: ffn_dim,
            encoder_layers: 1,
            max_position_embeddings: 32,
            n_window: 4,
            n_window_infer: 8,
            num_mel_bins,
            output_dim,
            conv_chunksize: Some(64),
        };

        let mut base = HashMap::new();
        base.insert(
            "audio_tower.conv2d1.weight".into(),
            det_tensor(&[downsample as i64, 3, 3, 1], 1, 0.2, DType::Float32),
        );
        base.insert(
            "audio_tower.conv2d1.bias".into(),
            det_tensor(&[downsample as i64], 2, 0.05, DType::Float32),
        );
        base.insert(
            "audio_tower.conv2d2.weight".into(),
            det_tensor(
                &[downsample as i64, 3, 3, downsample as i64],
                3,
                0.2,
                DType::Float32,
            ),
        );
        base.insert(
            "audio_tower.conv2d2.bias".into(),
            det_tensor(&[downsample as i64], 4, 0.05, DType::Float32),
        );
        base.insert(
            "audio_tower.conv2d3.weight".into(),
            det_tensor(
                &[downsample as i64, 3, 3, downsample as i64],
                5,
                0.2,
                DType::Float32,
            ),
        );
        base.insert(
            "audio_tower.conv2d3.bias".into(),
            det_tensor(&[downsample as i64], 6, 0.05, DType::Float32),
        );
        base.insert(
            "audio_tower.conv_out.weight".into(),
            det_tensor(
                &[d_model as i64, conv_out_in as i64],
                7,
                0.2,
                DType::Float32,
            ),
        );
        let lp = "audio_tower.layers.0";
        for (name, shape, seed) in [
            (
                "self_attn.q_proj.weight",
                vec![d_model as i64, d_model as i64],
                10,
            ),
            ("self_attn.q_proj.bias", vec![d_model as i64], 11),
            (
                "self_attn.k_proj.weight",
                vec![d_model as i64, d_model as i64],
                12,
            ),
            ("self_attn.k_proj.bias", vec![d_model as i64], 13),
            (
                "self_attn.v_proj.weight",
                vec![d_model as i64, d_model as i64],
                14,
            ),
            ("self_attn.v_proj.bias", vec![d_model as i64], 15),
            (
                "self_attn.out_proj.weight",
                vec![d_model as i64, d_model as i64],
                16,
            ),
            ("self_attn.out_proj.bias", vec![d_model as i64], 17),
            ("self_attn_layer_norm.weight", vec![d_model as i64], 18),
            ("self_attn_layer_norm.bias", vec![d_model as i64], 19),
            ("fc1.weight", vec![ffn_dim as i64, d_model as i64], 20),
            ("fc1.bias", vec![ffn_dim as i64], 21),
            ("fc2.weight", vec![d_model as i64, ffn_dim as i64], 22),
            ("fc2.bias", vec![d_model as i64], 23),
            ("final_layer_norm.weight", vec![d_model as i64], 24),
            ("final_layer_norm.bias", vec![d_model as i64], 25),
        ] {
            base.insert(
                format!("{lp}.{name}"),
                det_tensor(&shape, seed, 0.1, DType::Float32),
            );
        }
        base.insert(
            "audio_tower.ln_post.weight".into(),
            det_tensor(&[d_model as i64], 30, 0.1, DType::Float32),
        );
        base.insert(
            "audio_tower.ln_post.bias".into(),
            det_tensor(&[d_model as i64], 31, 0.1, DType::Float32),
        );
        base.insert(
            "multi_modal_projector.linear_1.weight".into(),
            det_tensor(&[d_model as i64, d_model as i64], 32, 0.1, DType::Float32),
        );
        base.insert(
            "multi_modal_projector.linear_1.bias".into(),
            det_tensor(&[d_model as i64], 33, 0.1, DType::Float32),
        );
        base.insert(
            "multi_modal_projector.linear_2.weight".into(),
            det_tensor(
                &[output_dim as i64, d_model as i64],
                34,
                0.1,
                DType::Float32,
            ),
        );
        base.insert(
            "multi_modal_projector.linear_2.bias".into(),
            det_tensor(&[output_dim as i64], 35, 0.1, DType::Float32),
        );

        // Baseline valid checkpoint loads cleanly.
        let attn_prefix = format!("{lp}.self_attn");
        assert!(AudioAttention::from_params(&base, &attn_prefix, &config).is_ok());
        assert!(AudioEncoderLayer::from_params(&base, 0, &config).is_ok());
        assert!(AudioTower::from_params(&base, config.clone()).is_ok());

        let d = d_model as i64;
        let f = ffn_dim as i64;

        // 1. Offsetting Q/K row counts (`d_model - 1` + `d_model + 1` + `d_model` == `3 * d_model`)
        //    would pass concatenation without per-projection shape validation and shift K rows into Q.
        let attn_cases: Vec<(&str, &str, Box<dyn Fn(&mut HashMap<String, MxArray>)>)> = vec![
            (
                "offsetting Q/K weights and biases",
                "q_proj.weight",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.self_attn.q_proj.weight"),
                        det_tensor(&[d - 1, d], 90, 0.1, DType::Float32),
                    );
                    p.insert(
                        format!("{lp}.self_attn.q_proj.bias"),
                        det_tensor(&[d - 1], 91, 0.1, DType::Float32),
                    );
                    p.insert(
                        format!("{lp}.self_attn.k_proj.weight"),
                        det_tensor(&[d + 1, d], 92, 0.1, DType::Float32),
                    );
                    p.insert(
                        format!("{lp}.self_attn.k_proj.bias"),
                        det_tensor(&[d + 1], 93, 0.1, DType::Float32),
                    );
                }),
            ),
            (
                "offsetting Q/K biases only",
                "q_proj.bias",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.self_attn.q_proj.bias"),
                        det_tensor(&[d - 1], 94, 0.1, DType::Float32),
                    );
                    p.insert(
                        format!("{lp}.self_attn.k_proj.bias"),
                        det_tensor(&[d + 1], 95, 0.1, DType::Float32),
                    );
                }),
            ),
            (
                "wrong v_proj.weight rows",
                "v_proj.weight",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.self_attn.v_proj.weight"),
                        det_tensor(&[d - 1, d], 96, 0.1, DType::Float32),
                    );
                }),
            ),
            (
                "1-row out_proj.weight",
                "out_proj.weight",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.self_attn.out_proj.weight"),
                        det_tensor(&[1, d], 97, 0.1, DType::Float32),
                    );
                }),
            ),
            (
                "1-elem out_proj.bias",
                "out_proj.bias",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.self_attn.out_proj.bias"),
                        det_tensor(&[1], 98, 0.1, DType::Float32),
                    );
                }),
            ),
        ];

        for (label, expected_substr, mutate) in attn_cases {
            let mut bad = base.clone();
            mutate(&mut bad);
            let attn_err = AudioAttention::from_params(&bad, &attn_prefix, &config)
                .err()
                .unwrap_or_else(|| panic!("AudioAttention::from_params must reject {label}"));
            assert!(
                attn_err.reason.contains(expected_substr),
                "{label}: unexpected AudioAttention error: {:?}",
                attn_err.reason
            );
            let tower_err = AudioTower::from_params(&bad, config.clone())
                .err()
                .unwrap_or_else(|| panic!("AudioTower::from_params must reject {label}"));
            assert!(
                tower_err.reason.contains(expected_substr),
                "{label}: unexpected AudioTower error: {:?}",
                tower_err.reason
            );
        }

        // 2. Encoder layer MLP and LayerNorm shape mismatches.
        let layer_cases: Vec<(&str, &str, Box<dyn Fn(&mut HashMap<String, MxArray>)>)> = vec![
            (
                "wrong fc1.weight shape",
                "fc1.weight",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.fc1.weight"),
                        det_tensor(&[f - 1, d], 101, 0.1, DType::Float32),
                    );
                }),
            ),
            (
                "wrong fc1.bias shape",
                "fc1.bias",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.fc1.bias"),
                        det_tensor(&[1], 102, 0.1, DType::Float32),
                    );
                }),
            ),
            (
                "1-row fc2.weight",
                "fc2.weight",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.fc2.weight"),
                        det_tensor(&[1, f], 103, 0.1, DType::Float32),
                    );
                }),
            ),
            (
                "1-elem fc2.bias",
                "fc2.bias",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.fc2.bias"),
                        det_tensor(&[1], 104, 0.1, DType::Float32),
                    );
                }),
            ),
            (
                "wrong self_attn_layer_norm.weight",
                "self_attn_layer_norm.weight",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.self_attn_layer_norm.weight"),
                        det_tensor(&[1], 105, 0.1, DType::Float32),
                    );
                }),
            ),
            (
                "wrong self_attn_layer_norm.bias",
                "self_attn_layer_norm.bias",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.self_attn_layer_norm.bias"),
                        det_tensor(&[1], 106, 0.1, DType::Float32),
                    );
                }),
            ),
            (
                "wrong final_layer_norm.weight",
                "final_layer_norm.weight",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.final_layer_norm.weight"),
                        det_tensor(&[1], 107, 0.1, DType::Float32),
                    );
                }),
            ),
            (
                "wrong final_layer_norm.bias",
                "final_layer_norm.bias",
                Box::new(move |p| {
                    p.insert(
                        format!("{lp}.final_layer_norm.bias"),
                        det_tensor(&[1], 108, 0.1, DType::Float32),
                    );
                }),
            ),
        ];

        for (label, expected_substr, mutate) in layer_cases {
            let mut bad = base.clone();
            mutate(&mut bad);
            let layer_err = AudioEncoderLayer::from_params(&bad, 0, &config)
                .err()
                .unwrap_or_else(|| panic!("AudioEncoderLayer::from_params must reject {label}"));
            assert!(
                layer_err.reason.contains(expected_substr),
                "{label}: unexpected AudioEncoderLayer error: {:?}",
                layer_err.reason
            );
            let tower_err = AudioTower::from_params(&bad, config.clone())
                .err()
                .unwrap_or_else(|| panic!("AudioTower::from_params must reject {label}"));
            assert!(
                tower_err.reason.contains(expected_substr),
                "{label}: unexpected AudioTower error: {:?}",
                tower_err.reason
            );
        }
    }

    /// Quantize a BF16 `[N, K]` matrix (`K % 32 == 0`) into symmetric Q8_0
    /// `(weight: Uint32 [N, K/4], scales: Float16 [N, K/32])` and its exact
    /// dequantized BF16 reference `(q_u8 - 128) * scale_f16`.
    fn quantize_symmetric_q8_with_ref(dense: &MxArray) -> (MxArray, MxArray, MxArray) {
        let shape = dense.shape().unwrap();
        assert_eq!(
            shape.len(),
            2,
            "expected 2D matrix, got {:?}",
            shape.as_ref()
        );
        let n = shape[0] as usize;
        let k = shape[1] as usize;
        assert!(
            k > 0 && k.is_multiple_of(32),
            "K={k} must be a positive multiple of 32"
        );

        let vals = dense
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let blocks_per_row = k / 32;
        let total_blocks = n * blocks_per_row;
        let mut words = vec![0u32; total_blocks * 8];
        let mut scales = vec![0u16; total_blocks];
        let mut dequant_bf16 = vec![0u16; n * k];

        for row in 0..n {
            for blk in 0..blocks_per_row {
                let block_idx = row * blocks_per_row + blk;
                let base = row * k + blk * 32;
                let amax = vals[base..base + 32]
                    .iter()
                    .map(|v| v.abs())
                    .fold(0.0f32, f32::max);
                let scale_f16 = half::f16::from_f32(if amax == 0.0 { 0.0 } else { amax / 127.0 });
                scales[block_idx] = scale_f16.to_bits();
                let s = scale_f16.to_f32();
                let inv_s = if s == 0.0 { 0.0 } else { 1.0 / s };
                for i in 0..32 {
                    let q_i8 = (vals[base + i] * inv_s).round().clamp(-127.0, 127.0) as i8;
                    let q_u8 = (q_i8 as i32 + 128) as u8;
                    words[block_idx * 8 + i / 4] |= (q_u8 as u32) << ((i % 4) * 8);
                    let dq = ((q_u8 as i32) - 128) as f32 * s;
                    dequant_bf16[base + i] = half::bf16::from_f32(dq).to_bits();
                }
            }
        }

        let weight = MxArray::from_uint32(&words, &[n as i64, (k / 4) as i64]).unwrap();
        let scales_arr =
            MxArray::from_float16(&scales, &[n as i64, blocks_per_row as i64]).unwrap();
        let dequant = MxArray::from_bfloat16(&dequant_bf16, &[n as i64, k as i64]).unwrap();
        (weight, scales_arr, dequant)
    }

    #[test]
    fn symmetric_q8_audio_tower_and_text_decoder_match_dense_reference() {
        let assert_close = |tag: &str, got: &MxArray, want: &MxArray, tol: f32| {
            assert_eq!(
                got.dtype().unwrap(),
                want.dtype().unwrap(),
                "{tag}: dtype mismatch"
            );
            assert_eq!(
                got.shape().unwrap().as_ref(),
                want.shape().unwrap().as_ref(),
                "{tag}: shape mismatch"
            );
            let g = got
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let w = want
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let max_diff = g
                .iter()
                .zip(&w)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff.is_finite() && max_diff <= tol,
                "{tag}: max_diff={max_diff:e} > {tol:e}"
            );
        };

        // 1. Symmetric Q8_0 AudioTower vs exact dequantized BF16 reference.
        {
            let d_model = 64usize;
            let encoder_ffn_dim = 128usize;
            let encoder_attention_heads = 2usize;
            let encoder_layers = 1usize;
            let num_mel_bins = 16usize;
            let downsample = 16usize;
            let output_dim = 128usize;
            let n_window = 50usize;
            let chunk_len = n_window * 2; // 100 -> post_cnn_length(100) == 13
            let n_window_infer = 200usize;
            let post_freq = AudioTower::post_cnn_length(num_mel_bins);
            let conv_out_in = downsample * post_freq; // 16 * 2 = 32

            let mut q8_params = HashMap::new();
            let mut dense_params = HashMap::new();

            let mut insert_shared = |key: &str, arr: MxArray| {
                q8_params.insert(key.to_string(), arr.clone());
                dense_params.insert(key.to_string(), arr);
            };
            insert_shared(
                "audio_tower.conv2d1.weight",
                det_tensor(&[downsample as i64, 3, 3, 1], 1, 0.2, DType::BFloat16),
            );
            insert_shared(
                "audio_tower.conv2d1.bias",
                det_tensor(&[downsample as i64], 2, 0.05, DType::BFloat16),
            );
            insert_shared(
                "audio_tower.conv2d2.weight",
                det_tensor(
                    &[downsample as i64, 3, 3, downsample as i64],
                    3,
                    0.15,
                    DType::BFloat16,
                ),
            );
            insert_shared(
                "audio_tower.conv2d2.bias",
                det_tensor(&[downsample as i64], 4, 0.05, DType::BFloat16),
            );
            insert_shared(
                "audio_tower.conv2d3.weight",
                det_tensor(
                    &[downsample as i64, 3, 3, downsample as i64],
                    5,
                    0.15,
                    DType::BFloat16,
                ),
            );
            insert_shared(
                "audio_tower.conv2d3.bias",
                det_tensor(&[downsample as i64], 6, 0.05, DType::BFloat16),
            );
            insert_shared(
                "audio_tower.conv_out.weight",
                det_tensor(
                    &[d_model as i64, conv_out_in as i64],
                    7,
                    0.15,
                    DType::BFloat16,
                ),
            );

            let lp = "audio_tower.layers.0";
            for (name, shape, seed) in [
                ("self_attn.q_proj.bias", vec![d_model as i64], 10),
                ("self_attn.k_proj.bias", vec![d_model as i64], 11),
                ("self_attn.v_proj.bias", vec![d_model as i64], 12),
                ("self_attn.out_proj.bias", vec![d_model as i64], 13),
                ("self_attn_layer_norm.bias", vec![d_model as i64], 14),
                ("fc1.bias", vec![encoder_ffn_dim as i64], 15),
                ("fc2.bias", vec![d_model as i64], 16),
                ("final_layer_norm.bias", vec![d_model as i64], 17),
            ] {
                insert_shared(
                    &format!("{lp}.{name}"),
                    det_tensor(&shape, seed, 0.05, DType::BFloat16),
                );
            }
            for (name, seed) in [
                ("self_attn_layer_norm.weight", 18),
                ("final_layer_norm.weight", 19),
            ] {
                insert_shared(
                    &format!("{lp}.{name}"),
                    det_tensor(&[d_model as i64], seed, 0.15, DType::BFloat16)
                        .add_scalar(1.0)
                        .unwrap(),
                );
            }
            insert_shared(
                "audio_tower.ln_post.weight",
                det_tensor(&[d_model as i64], 20, 0.15, DType::BFloat16)
                    .add_scalar(1.0)
                    .unwrap(),
            );
            insert_shared(
                "audio_tower.ln_post.bias",
                det_tensor(&[d_model as i64], 21, 0.05, DType::BFloat16),
            );
            insert_shared(
                "multi_modal_projector.linear_1.bias",
                det_tensor(&[d_model as i64], 22, 0.05, DType::BFloat16),
            );
            insert_shared(
                "multi_modal_projector.linear_2.bias",
                det_tensor(&[output_dim as i64], 23, 0.05, DType::BFloat16),
            );

            // All 6 per-layer linears + proj1 + proj2 quantized to symmetric Q8_0 (no .biases).
            for (base, shape, seed) in [
                (
                    format!("{lp}.self_attn.q_proj"),
                    [d_model as i64, d_model as i64],
                    30,
                ),
                (
                    format!("{lp}.self_attn.k_proj"),
                    [d_model as i64, d_model as i64],
                    31,
                ),
                (
                    format!("{lp}.self_attn.v_proj"),
                    [d_model as i64, d_model as i64],
                    32,
                ),
                (
                    format!("{lp}.self_attn.out_proj"),
                    [d_model as i64, d_model as i64],
                    33,
                ),
                (
                    format!("{lp}.fc1"),
                    [encoder_ffn_dim as i64, d_model as i64],
                    34,
                ),
                (
                    format!("{lp}.fc2"),
                    [d_model as i64, encoder_ffn_dim as i64],
                    35,
                ),
                (
                    "multi_modal_projector.linear_1".to_string(),
                    [d_model as i64, d_model as i64],
                    36,
                ),
                (
                    "multi_modal_projector.linear_2".to_string(),
                    [output_dim as i64, d_model as i64],
                    37,
                ),
            ] {
                let raw = det_tensor(&shape, seed, 0.12, DType::BFloat16);
                let (w, s, dq) = quantize_symmetric_q8_with_ref(&raw);
                q8_params.insert(format!("{base}.weight"), w);
                q8_params.insert(format!("{base}.scales"), s);
                dense_params.insert(format!("{base}.weight"), dq);
            }
            assert!(
                q8_params.keys().all(|k| !k.ends_with(".biases")),
                "symmetric Q8_0 AudioTower must not contain any .biases sidecars"
            );

            let audio_config = AudioConfig {
                d_model,
                downsample_hidden_size: downsample,
                encoder_attention_heads,
                encoder_ffn_dim,
                encoder_layers,
                max_position_embeddings: 13,
                n_window,
                n_window_infer,
                num_mel_bins,
                output_dim,
                conv_chunksize: Some(64),
            };
            let q8_tower = AudioTower::from_params(&q8_params, audio_config.clone()).unwrap();
            let dense_tower = AudioTower::from_params(&dense_params, audio_config).unwrap();

            // `num_chunks=2` -> M = 2 * 13 = 26 (<= 32, hits mlx_affine_q8_few_cuda on CUDA).
            // `num_chunks=4` -> M = 4 * 13 = 52 (> 32, hits mlx_qwen4_q8_prefill_cuda on CUDA).
            for num_chunks in [2usize, 4usize] {
                let padded_frames = num_chunks * chunk_len;
                let feat_arr = det_tensor(
                    &[num_chunks as i64, num_mel_bins as i64, chunk_len as i64, 1],
                    100 + num_chunks,
                    0.4,
                    DType::BFloat16,
                );
                let q8_out = q8_tower
                    .forward(GpuAudioFeatures {
                        features: feat_arr.clone(),
                        num_mels: num_mel_bins,
                        padded_frames,
                        valid_frames: padded_frames,
                    })
                    .unwrap();
                let dense_out = dense_tower
                    .forward(GpuAudioFeatures {
                        features: feat_arr,
                        num_mels: num_mel_bins,
                        padded_frames,
                        valid_frames: padded_frames,
                    })
                    .unwrap();
                let expected_m = (num_chunks * AudioTower::post_cnn_length(chunk_len)) as i64;
                assert_eq!(
                    q8_out.shape().unwrap().as_ref(),
                    &[expected_m, output_dim as i64]
                );
                assert_close(
                    &format!("sym_q8_audio_tower_chunks_{num_chunks}_M_{expected_m}"),
                    &q8_out,
                    &dense_out,
                    0.05,
                );
            }
        }

        // 2. Symmetric Q8_0 TextDecoder (zero .biases) vs exact dequantized BF16 reference.
        {
            let hidden_size = 128usize;
            let intermediate_size = 256usize;
            let num_heads = 2usize;
            let num_kv_heads = 1usize;
            let head_dim = 64usize;
            let num_layers = 2usize;
            let vocab_size = 64usize;

            let text_config = TextConfig {
                head_dim,
                hidden_size,
                intermediate_size,
                max_position_embeddings: 1024,
                num_attention_heads: num_heads,
                num_hidden_layers: num_layers,
                num_key_value_heads: num_kv_heads,
                rms_norm_eps: 1e-6,
                rope_parameters: super::super::config::RopeParameters {
                    rope_theta: 1_000_000.0,
                },
                tie_word_embeddings: true,
                vocab_size,
            };
            let sym_q8 = AsrQuantization {
                bits: 8,
                group_size: 32,
                mode: "affine".into(),
                symmetric_zero_point: Some(128),
            };
            assert!(sym_q8.is_symmetric_q8());

            let mut q8_params = HashMap::new();
            let mut dense_params = HashMap::new();
            let insert_q8_pair = |q8_params: &mut HashMap<String, MxArray>,
                                  dense_params: &mut HashMap<String, MxArray>,
                                  base: &str,
                                  raw: MxArray| {
                let (w, s, dq) = quantize_symmetric_q8_with_ref(&raw);
                q8_params.insert(format!("{base}.weight"), w);
                q8_params.insert(format!("{base}.scales"), s);
                dense_params.insert(format!("{base}.weight"), dq);
            };

            insert_q8_pair(
                &mut q8_params,
                &mut dense_params,
                "language_model.embed_tokens",
                det_tensor(
                    &[vocab_size as i64, hidden_size as i64],
                    201,
                    0.08,
                    DType::BFloat16,
                ),
            );
            let final_norm = det_tensor(&[hidden_size as i64], 202, 0.1, DType::BFloat16)
                .add_scalar(1.0)
                .unwrap();
            q8_params.insert("language_model.norm.weight".into(), final_norm.clone());
            dense_params.insert("language_model.norm.weight".into(), final_norm);

            for l in 0..num_layers {
                let p = format!("language_model.layers.{l}");
                let seed = 300 + l * 30;
                for (suffix, dim, off) in [
                    ("input_layernorm.weight", hidden_size, 0),
                    ("post_attention_layernorm.weight", hidden_size, 1),
                    ("self_attn.q_norm.weight", head_dim, 2),
                    ("self_attn.k_norm.weight", head_dim, 3),
                ] {
                    let w = det_tensor(&[dim as i64], seed + off, 0.1, DType::BFloat16)
                        .add_scalar(1.0)
                        .unwrap();
                    q8_params.insert(format!("{p}.{suffix}"), w.clone());
                    dense_params.insert(format!("{p}.{suffix}"), w);
                }
                for (suffix, shape, off) in [
                    (
                        "self_attn.q_proj",
                        [(num_heads * head_dim) as i64, hidden_size as i64],
                        4,
                    ),
                    (
                        "self_attn.k_proj",
                        [(num_kv_heads * head_dim) as i64, hidden_size as i64],
                        5,
                    ),
                    (
                        "self_attn.v_proj",
                        [(num_kv_heads * head_dim) as i64, hidden_size as i64],
                        6,
                    ),
                    (
                        "self_attn.o_proj",
                        [hidden_size as i64, (num_heads * head_dim) as i64],
                        7,
                    ),
                    (
                        "mlp.gate_proj",
                        [intermediate_size as i64, hidden_size as i64],
                        8,
                    ),
                    (
                        "mlp.up_proj",
                        [intermediate_size as i64, hidden_size as i64],
                        9,
                    ),
                    (
                        "mlp.down_proj",
                        [hidden_size as i64, intermediate_size as i64],
                        10,
                    ),
                ] {
                    insert_q8_pair(
                        &mut q8_params,
                        &mut dense_params,
                        &format!("{p}.{suffix}"),
                        det_tensor(&shape, seed + off, 0.06, DType::BFloat16),
                    );
                }
            }
            assert!(
                q8_params.keys().all(|k| !k.ends_with(".biases")),
                "symmetric Q8_0 TextDecoder must not contain any .biases sidecars"
            );

            let (q8_decoder, _) =
                TextDecoder::from_params(&q8_params, text_config.clone(), Some(sym_q8)).unwrap();
            let (dense_decoder, _) =
                TextDecoder::from_params(&dense_params, text_config, None).unwrap();

            // Prefill with 40 tokens (`M = 40 > 32`, hitting `mlx_qwen4_q8_prefill_cuda` on CUDA).
            let prompt_ids: Vec<u32> = (0..40u32)
                .map(|i| (i * 7 + 3) % vocab_size as u32)
                .collect();
            let q8_embeds = q8_decoder.embed_token_ids(&prompt_ids).unwrap();
            let dense_embeds = dense_decoder.embed_token_ids(&prompt_ids).unwrap();
            assert_close("sym_q8_embed_tokens", &q8_embeds, &dense_embeds, 1e-2);

            let mut q8_caches: Vec<KVCache> = (0..num_layers).map(|_| KVCache::new()).collect();
            let mut dense_caches: Vec<KVCache> = (0..num_layers).map(|_| KVCache::new()).collect();
            let q8_prefill = q8_decoder.prefill(&q8_embeds, &mut q8_caches).unwrap();
            let dense_prefill = dense_decoder
                .prefill(&dense_embeds, &mut dense_caches)
                .unwrap();
            assert_close("sym_q8_prefill_40", &q8_prefill, &dense_prefill, 0.08);

            // 4 fused decode steps (`M = 1`, hitting `mlx_affine_q8_few_cuda` on CUDA).
            let mut q8_kv = FusedKv::take(&mut q8_caches).unwrap();
            let mut dense_kv = FusedKv::take(&mut dense_caches).unwrap();
            for (step_idx, tok) in [5u32, 17, 33, 58].into_iter().enumerate() {
                let tok_arr = MxArray::from_uint32(&[tok], &[1]).unwrap();
                let q8_logits = q8_decoder.decode_fused(&tok_arr, &mut q8_kv).unwrap();
                let dense_logits = dense_decoder.decode_fused(&tok_arr, &mut dense_kv).unwrap();
                assert_close(
                    &format!("sym_q8_decode_step_{step_idx}_tok_{tok}"),
                    &q8_logits,
                    &dense_logits,
                    0.08,
                );
            }
            q8_kv.restore(&mut q8_caches);
            dense_kv.restore(&mut dense_caches);
            assert_eq!(q8_caches[0].get_offset(), 44);
            assert_eq!(dense_caches[0].get_offset(), 44);
        }
    }

    #[test]
    fn greedy_decode_batching_handles_eos_and_max_tokens_boundaries() {
        const VOCAB: usize = 128;
        const EOS: u32 = 2;

        let one_hot_logits = |token_id: u32| -> MxArray {
            let mut logits = vec![-10.0f32; VOCAB];
            logits[token_id as usize] = 10.0;
            MxArray::from_float32(&logits, &[VOCAB as i64]).unwrap()
        };

        let run_case = |mode: GreedyDecodeMode,
                        seq: &[u32],
                        max_tokens: usize|
         -> (Vec<u32>, Option<u32>, usize) {
            let first = one_hot_logits(seq[0]);
            let mut step_calls = 0usize;
            let (tokens, eos, _) = greedy_decode_with_mode(
                &[EOS],
                || Ok(()),
                &first,
                max_tokens,
                mode,
                |prev_tok| {
                    step_calls += 1;
                    let target = seq[step_calls.min(seq.len() - 1)];
                    // Chain lazily through `prev_tok` so batched evaluation exercises a real graph dependency.
                    let zero = prev_tok.astype(DType::Float32)?.mul_scalar(0.0)?;
                    one_hot_logits(target).add(&zero)
                },
            )
            .unwrap();
            (tokens, eos, step_calls)
        };

        let mut modes = vec![
            GreedyDecodeMode::BatchedSync,
            GreedyDecodeMode::SequentialSync,
        ];
        if crate::accelerator::host_has_metal() {
            modes.push(GreedyDecodeMode::MetalAsyncOverlap);
        }

        for mode in modes {
            // 1. max_tokens = 0 -> ([], None), step never called.
            let (toks, eos, calls) = run_case(mode, &[10, 11, 12], 0);
            assert_eq!((toks, eos), (vec![], None), "mode={mode:?} max_tokens=0");
            assert_eq!(calls, 0, "mode={mode:?} max_tokens=0 must not call step");

            // 2. Immediate EOS at first_logits -> ([], Some(EOS)).
            //    BatchedSync and SequentialSync check tok0 before stepping (0 calls).
            for max_tokens in [16usize, 64usize] {
                let (toks, eos, calls) = run_case(mode, &[EOS, 10, 11, 12], max_tokens);
                assert_eq!(
                    (toks, eos),
                    (vec![], Some(EOS)),
                    "mode={mode:?} immediate EOS max_tokens={max_tokens}"
                );
                if !matches!(mode, GreedyDecodeMode::MetalAsyncOverlap) {
                    assert_eq!(
                        calls, 0,
                        "mode={mode:?} immediate EOS must invoke step 0 times"
                    );
                }
            }

            // 3. EOS at index 3 (mid-batch when target_batch=4 for max_tokens=64) -> ([10, 11, 12], Some(EOS)).
            for max_tokens in [16usize, 64usize] {
                let seq = [10, 11, 12, EOS, 99, 100];
                let (toks, eos, _) = run_case(mode, &seq, max_tokens);
                assert_eq!(
                    (toks, eos),
                    (vec![10, 11, 12], Some(EOS)),
                    "mode={mode:?} mid-batch EOS max_tokens={max_tokens}"
                );
            }

            // 4. EOS at index 7 (second batch when target_batch=4 for max_tokens=64) -> ([10..=16], Some(EOS)).
            for max_tokens in [16usize, 64usize] {
                let seq = [10, 11, 12, 13, 14, 15, 16, EOS, 99, 100];
                let (toks, eos, _) = run_case(mode, &seq, max_tokens);
                assert_eq!(
                    (toks, eos),
                    (vec![10, 11, 12, 13, 14, 15, 16], Some(EOS)),
                    "mode={mode:?} second-batch EOS max_tokens={max_tokens}"
                );
            }

            // 5. max_tokens = 5 without hitting EOS -> ([10, 11, 12, 13, 14], None), step called 4 times.
            {
                let seq = [10, 11, 12, 13, 14, 15, 16, EOS, 99, 100];
                let (toks, eos, calls) = run_case(mode, &seq, 5);
                assert_eq!(
                    (toks, eos),
                    (vec![10, 11, 12, 13, 14], None),
                    "mode={mode:?} max_tokens=5"
                );
                assert_eq!(
                    calls, 4,
                    "mode={mode:?} max_tokens=5 must invoke step exactly 4 times"
                );
            }

            // 6. Cancellation error propagates cleanly.
            let first = one_hot_logits(10);
            let cancel_res = greedy_decode_with_mode(
                &[EOS],
                || Err(Error::from_reason("ASR operation cancelled")),
                &first,
                8,
                mode,
                |_| Ok(one_hot_logits(11)),
            );
            assert!(
                cancel_res.is_err(),
                "mode={mode:?} must propagate cancellation"
            );
        }
    }
}
