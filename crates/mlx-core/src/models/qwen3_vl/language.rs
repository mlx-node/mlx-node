//! Slim reusable `Qwen3-VL-8B-Instruct` text + vision encoder (no KV-cache, no generation loop,
//! no `lm_head`), supporting:
//! - Interleaved 3D M-RoPE (`mrope_section = [24, 20, 20]`, `rope_theta = 5_000_000.0`)
//! - Per-head QK-Norm (`RMSNorm(128, eps=1e-6)`) applied before M-RoPE
//! - `FusedQkv`, `FusedQk` (matches `UD-Q4_K_XL` where Q/K share quant and V is `Q6_K`), and `Split`
//! - DeepStack visual feature injection after LM layers `0..deepstack_embeds.len()` (`0, 1, 2`)
//! - `apply_final_norm: bool` bypass for pre-norm layer-35 hidden-state extraction (`Qwen-Image-2.1`)
//! - Periodic `flush_graph_barrier_with_context` pipelining every 6 layers

use image::DynamicImage;
use mlx_sys as sys;
use napi::bindgen_prelude::*;

use crate::accelerator::metal_ops_available;
use crate::array::{
    DType, MxArray, scaled_dot_product_attention, scaled_dot_product_attention_causal,
};
use crate::models::quantized_linear::{
    LinearProj, MixerResidual, PreparedInt8Prefill, StoreEpilogue,
};
use crate::nn::{Activations, Embedding, RMSNorm};
use crate::vision::rope_vision::rotate_half;

use super::config::Qwen3VlConfig;
use super::processing::{
    ProcessedImage, compute_mrope_position_ids, compute_mrope_position_ids_with_next_st,
    expand_image_tokens, preprocess_condition_images_packed,
};
use super::vision::Qwen3VlVisionModel;

/// Build the stride-3 interleaved M-RoPE axis selector of length `half_dim`:
/// - `selector[idx] = 1` (height) for `idx in 1, 4, 7, ... < min(mrope_section[1] * 3, half_dim)`
/// - `selector[idx] = 2` (width)  for `idx in 2, 5, 8, ... < min(mrope_section[2] * 3, half_dim)`
/// - `selector[idx] = 0` (temporal) everywhere else
///
/// For `mrope_section = [24, 20, 20]` and `half_dim = 64`:
/// `[0, 1, 2, 0, 1, 2, ... (20 triplets), 0, 0, 0, 0]` (64 entries).
pub fn interleaved_mrope_selector(mrope_section: [usize; 3], half_dim: usize) -> Result<Vec<i32>> {
    if half_dim == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "interleaved_mrope_selector: half_dim must be positive",
        ));
    }
    let section_sum = mrope_section[0] + mrope_section[1] + mrope_section[2];
    if section_sum != half_dim {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "interleaved_mrope_selector: mrope_section {mrope_section:?} sums to {section_sum}, expected half_dim ({half_dim})"
            ),
        ));
    }
    let mut selector = vec![0i32; half_dim];
    for (dim, offset) in [(1usize, 1usize), (2usize, 2usize)] {
        let limit = (mrope_section[dim] * 3).min(half_dim);
        let mut idx = offset;
        while idx < limit {
            selector[idx] = dim as i32;
            idx += 3;
        }
    }
    Ok(selector)
}

/// Compute half-dim FP32 interleaved M-RoPE `(cos, sin)` of shape `[B, S, head_dim / 2]`.
///
/// Uses pure elementwise broadcast multiplication (`pos_sel.astype(Float32) * inv_freq_f32`)
/// instead of a `K=1` FP32 `matmul`, avoiding Apple M5 Metal NAX TF32 mantissa truncation.
pub fn compute_mrope_cos_sin_half_f32(
    position_ids: &MxArray,
    head_dim: usize,
    rope_theta: f64,
    mrope_section: [usize; 3],
) -> Result<(MxArray, MxArray)> {
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "compute_mrope_cos_sin_half_f32: head_dim ({head_dim}) must be a positive even integer"
            ),
        ));
    }
    let half_dim = head_dim / 2;
    let selector = interleaved_mrope_selector(mrope_section, half_dim)?;

    let pos_shape = position_ids.shape()?;
    if pos_shape.len() != 3 || pos_shape[0] != 3 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "compute_mrope_cos_sin_half_f32: position_ids must have shape [3, B, S], got {:?}",
                pos_shape.as_ref()
            ),
        ));
    }
    let half_dim_i64 = half_dim as i64;

    let inv_freq_data: Vec<f32> = (0..half_dim)
        .map(|i| {
            let exp = (2 * i) as f64 / (head_dim as f64);
            (1.0 / rope_theta.powf(exp)) as f32
        })
        .collect();
    let inv_freq = MxArray::from_float32(&inv_freq_data, &[1, 1, half_dim_i64])?;

    // Select axis per half-dim frequency slot:
    // position_ids: [3, B, S] -> take(selector, axis=0) -> [half_dim, B, S] -> transpose -> [B, S, half_dim]
    let sel_arr = MxArray::from_int32(&selector, &[half_dim_i64])?;
    let pos_sel = position_ids
        .take(&sel_arr, 0)?
        .transpose(Some(&[1, 2, 0]))?
        .astype(DType::Float32)?;

    // Elementwise multiply in FP32 (no K=1 matmul).
    let freqs = pos_sel.mul(&inv_freq)?;
    Ok((freqs.cos()?, freqs.sin()?))
}

/// Mirror `[B, S, head_dim / 2]` FP32 `(cos, sin)` into `[B, 1, S, head_dim]` in `target_dtype`.
fn expand_mrope_half_to_full(
    cos_half: &MxArray,
    sin_half: &MxArray,
    target_dtype: DType,
) -> Result<(MxArray, MxArray)> {
    let shape = cos_half.shape()?;
    let (b, s, half_dim) = (shape[0], shape[1], shape[2]);
    let head_dim = half_dim * 2;
    let mut cos = MxArray::concatenate(cos_half, cos_half, -1)?.reshape(&[b, 1, s, head_dim])?;
    let mut sin = MxArray::concatenate(sin_half, sin_half, -1)?.reshape(&[b, 1, s, head_dim])?;
    if target_dtype != DType::Float32 {
        cos = cos.astype(target_dtype)?;
        sin = sin.astype(target_dtype)?;
    }
    Ok((cos, sin))
}

/// Compute interleaved M-RoPE `(cos, sin)` of shape `[B, 1, S, head_dim]` in `target_dtype`,
/// matching `Qwen3VLTextRotaryEmbedding` with `mrope_section = [24, 20, 20]` and
/// `rope_theta = 5_000_000.0`.
pub fn compute_mrope_cos_sin(
    position_ids: &MxArray,
    head_dim: usize,
    rope_theta: f64,
    mrope_section: [usize; 3],
    target_dtype: DType,
) -> Result<(MxArray, MxArray)> {
    let (cos_half, sin_half) =
        compute_mrope_cos_sin_half_f32(position_ids, head_dim, rope_theta, mrope_section)?;
    expand_mrope_half_to_full(&cos_half, &sin_half, target_dtype)
}

/// Try the 0-barrier fused Metal/CUDA kernel `mlx_qwen_image_21_lm_qk_norm_mrope` that combines
/// split Q/K/V reshape, per-head QK-RMSNorm, half-split FP32 M-RoPE, and `[B, S, H, D] -> [B, H, S, D]`
/// transpose into a single GPU dispatch.
#[allow(clippy::too_many_arguments)]
fn try_metal_lm_qk_norm_mrope(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    q_norm_w: &MxArray,
    k_norm_w: &MxArray,
    cos_f32: &MxArray,
    sin_f32: &MxArray,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    eps: f32,
) -> Result<Option<(MxArray, MxArray, MxArray)>> {
    if !(metal_ops_available()
        || crate::models::qwen_image::transformer_21::qwen_image_cuda_fast_enabled())
    {
        return Ok(None);
    }
    let (Ok(h_q), Ok(h_kv), Ok(d)) = (
        i32::try_from(num_heads),
        i32::try_from(num_kv_heads),
        i32::try_from(head_dim),
    ) else {
        return Ok(None);
    };
    let mut out_q = std::ptr::null_mut();
    let mut out_k = std::ptr::null_mut();
    let mut out_v = std::ptr::null_mut();
    // SAFETY: all input pointers are live `MxArray` handles; C++ validates all contracts
    // (device, dtype, rank, shapes, alignment) and returns false on any mismatch.
    let ok = unsafe {
        sys::mlx_qwen_image_21_lm_qk_norm_mrope(
            q.as_raw_ptr().cast_const(),
            k.as_raw_ptr().cast_const(),
            v.as_raw_ptr().cast_const(),
            q_norm_w.as_raw_ptr().cast_const(),
            k_norm_w.as_raw_ptr().cast_const(),
            cos_f32.as_raw_ptr().cast_const(),
            sin_f32.as_raw_ptr().cast_const(),
            h_q,
            h_kv,
            d,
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
    let q_res = MxArray::from_handle(out_q, "qwen_image_21_lm_qk_norm_mrope:q");
    let k_res = MxArray::from_handle(out_k, "qwen_image_21_lm_qk_norm_mrope:k");
    let v_res = MxArray::from_handle(out_v, "qwen_image_21_lm_qk_norm_mrope:v");
    Ok(Some((q_res?, k_res?, v_res?)))
}

/// Apply precomputed `(cos, sin)` (`[B, 1, S, head_dim]`) to `q` and `k`
/// (`[B, n_heads, S, head_dim]`) using `x * cos + rotate_half(x) * sin`.
pub fn apply_rotary_pos_emb(
    q: &MxArray,
    k: &MxArray,
    cos: &MxArray,
    sin: &MxArray,
) -> Result<(MxArray, MxArray)> {
    let q_rot = q.mul(cos)?.add(&rotate_half(q)?.mul(sin)?)?;
    let k_rot = k.mul(cos)?.add(&rotate_half(k)?.mul(sin)?)?;
    Ok((q_rot, k_rot))
}

/// Q/K/V projection for a Qwen3-VL language layer (no biases):
/// - `FusedQkv`: single `[q_dim + 2 * kv_dim, hidden_size]` projection (uniform quants e.g. Q8_0/Q6_K/BF16)
/// - `FusedQk`: row-merged `q + k` `[q_dim + kv_dim, hidden_size]` + separate `v` (matches `UD-Q4_K_XL`
///   where `q` and `k` share quant type across all 36 layers while `v` is `Q6_K`)
/// - `Split`: three separate projections when `q`, `k`, `v` have incompatible quant formats.
#[allow(clippy::large_enum_variant)]
pub enum Qwen3VlQkvProj {
    FusedQkv(LinearProj),
    FusedQk {
        qk: LinearProj,
        v: LinearProj,
    },
    Split {
        q: LinearProj,
        k: LinearProj,
        v: LinearProj,
    },
}

/// Grouped-query causal self-attention for a Qwen3-VL language layer
/// (no Q/K/V biases; per-head `q_norm` and `k_norm` applied before M-RoPE).
pub struct Qwen3VlAttention {
    pub qkv: Qwen3VlQkvProj,
    pub q_norm: RMSNorm,
    pub k_norm: RMSNorm,
    pub o_proj: LinearProj,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub scale: f64,
}

impl Qwen3VlAttention {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        q_proj: LinearProj,
        k_proj: LinearProj,
        v_proj: LinearProj,
        q_norm: RMSNorm,
        k_norm: RMSNorm,
        o_proj: LinearProj,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        Self {
            qkv: Qwen3VlQkvProj::Split {
                q: q_proj,
                k: k_proj,
                v: v_proj,
            },
            q_norm,
            k_norm,
            o_proj,
            num_heads,
            num_kv_heads,
            head_dim,
            scale: 1.0 / (head_dim as f64).sqrt(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_fused_qk(
        qk_proj: LinearProj,
        v_proj: LinearProj,
        q_norm: RMSNorm,
        k_norm: RMSNorm,
        o_proj: LinearProj,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        Self {
            qkv: Qwen3VlQkvProj::FusedQk {
                qk: qk_proj,
                v: v_proj,
            },
            q_norm,
            k_norm,
            o_proj,
            num_heads,
            num_kv_heads,
            head_dim,
            scale: 1.0 / (head_dim as f64).sqrt(),
        }
    }

    pub fn new_fused_qkv(
        qkv_proj: LinearProj,
        q_norm: RMSNorm,
        k_norm: RMSNorm,
        o_proj: LinearProj,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        Self {
            qkv: Qwen3VlQkvProj::FusedQkv(qkv_proj),
            q_norm,
            k_norm,
            o_proj,
            num_heads,
            num_kv_heads,
            head_dim,
            scale: 1.0 / (head_dim as f64).sqrt(),
        }
    }

    /// Forward pass with optional precomputed 3D FP32 `(cos_half, sin_half)` M-RoPE,
    /// optional prefix `(K, V)` cache (`[1 or B, n_kv_heads, prefix_len, head_dim]`), and
    /// optional KV capture for shared-prefix CFG encoding.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_with_mrope_f32_kv(
        &self,
        x: &MxArray,
        cos: &MxArray,
        sin: &MxArray,
        cos_sin_f32_3d: Option<(&MxArray, &MxArray)>,
        past_kv: Option<&(MxArray, MxArray)>,
        capture_kv: bool,
    ) -> Result<(MxArray, Option<(MxArray, MxArray)>)> {
        let b = x.shape_at(0)?;
        let s = x.shape_at(1)?;
        let n_heads = self.num_heads as i64;
        let n_kv_heads = self.num_kv_heads as i64;
        let head_dim = self.head_dim as i64;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;

        let qkv_any_i8 = match &self.qkv {
            Qwen3VlQkvProj::FusedQkv(qkv_proj) => qkv_proj.supports_int8_prefill(),
            Qwen3VlQkvProj::FusedQk { qk, v } => {
                qk.supports_int8_prefill() || v.supports_int8_prefill()
            }
            Qwen3VlQkvProj::Split { q, k, v } => {
                q.supports_int8_prefill() || k.supports_int8_prefill() || v.supports_int8_prefill()
            }
        };
        let pre_qkv = if qkv_any_i8 {
            PreparedInt8Prefill::try_new(x)?
        } else {
            None
        };

        let (q_flat, k_flat, v_flat) = match &self.qkv {
            Qwen3VlQkvProj::FusedQkv(qkv_proj) => {
                let combined = qkv_proj.forward_int8_prefill_or(x, pre_qkv.as_ref())?;
                let mut parts = combined.split_sections(&[q_dim, q_dim + kv_dim], -1)?;
                let v = parts.pop().ok_or_else(|| {
                    Error::from_reason("Qwen3VlAttention: QKV split missing V section")
                })?;
                let k = parts.pop().ok_or_else(|| {
                    Error::from_reason("Qwen3VlAttention: QKV split missing K section")
                })?;
                let q = parts.pop().ok_or_else(|| {
                    Error::from_reason("Qwen3VlAttention: QKV split missing Q section")
                })?;
                (q, k, v)
            }
            Qwen3VlQkvProj::FusedQk { qk, v } => {
                let qk_combined = qk.forward_int8_prefill_or(x, pre_qkv.as_ref())?;
                let mut parts = qk_combined.split_sections(&[q_dim], -1)?;
                let k = parts.pop().ok_or_else(|| {
                    Error::from_reason("Qwen3VlAttention: QK split missing K section")
                })?;
                let q = parts.pop().ok_or_else(|| {
                    Error::from_reason("Qwen3VlAttention: QK split missing Q section")
                })?;
                let v = v.forward_int8_prefill_or(x, pre_qkv.as_ref())?;
                (q, k, v)
            }
            Qwen3VlQkvProj::Split { q, k, v } => (
                q.forward_int8_prefill_or(x, pre_qkv.as_ref())?,
                k.forward_int8_prefill_or(x, pre_qkv.as_ref())?,
                v.forward_int8_prefill_or(x, pre_qkv.as_ref())?,
            ),
        };

        let fused_qkv = if let Some((cos_f32, sin_f32)) = cos_sin_f32_3d
            && self.q_norm.is_native_policy()
            && self.k_norm.is_native_policy()
            && self.q_norm.eps_f32() == self.k_norm.eps_f32()
        {
            try_metal_lm_qk_norm_mrope(
                &q_flat,
                &k_flat,
                &v_flat,
                self.q_norm.weight(),
                self.k_norm.weight(),
                cos_f32,
                sin_f32,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.q_norm.eps_f32(),
            )?
        } else {
            None
        };

        let (q, k, v) = match fused_qkv {
            Some(qkv) => qkv,
            None => {
                // Portable fallback: per-head QK RMSNorm BEFORE M-RoPE, then [B, S, H, D] -> [B, H, S, D].
                let q = self
                    .q_norm
                    .forward(&q_flat.reshape(&[b, s, n_heads, head_dim])?)?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let k = self
                    .k_norm
                    .forward(&k_flat.reshape(&[b, s, n_kv_heads, head_dim])?)?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let v = v_flat
                    .reshape(&[b, s, n_kv_heads, head_dim])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let (q, k) = apply_rotary_pos_emb(&q, &k, cos, sin)?;
                (q, k, v)
            }
        };

        let (attended, captured_kv) = if let Some((pk, pv)) = past_kv {
            let pk_b = if pk.shape_at(0)? == b {
                pk.clone()
            } else {
                let pk_len = pk.shape_at(2)?;
                MxArray::broadcast_to(pk, &[b, n_kv_heads, pk_len, head_dim])?
            };
            let pv_b = if pv.shape_at(0)? == b {
                pv.clone()
            } else {
                let pv_len = pv.shape_at(2)?;
                MxArray::broadcast_to(pv, &[b, n_kv_heads, pv_len, head_dim])?
            };
            let k_full = MxArray::concatenate(&pk_b, &k, 2)?;
            let v_full = MxArray::concatenate(&pv_b, &v, 2)?;
            // MLX causal SDPA is bottom-right aligned (`offset = kL - qL = prefix_len`),
            // so `s > 1` applies exact causal masking over `[prefix | suffix]`, while `s == 1`
            // attends to all `prefix_len + 1` keys unmasked.
            let att = if s > 1 {
                scaled_dot_product_attention_causal(&q, &k_full, &v_full, self.scale)?
            } else {
                scaled_dot_product_attention(&q, &k_full, &v_full, self.scale, None)?
            };
            let cap = if capture_kv {
                Some((k_full, v_full))
            } else {
                None
            };
            (att, cap)
        } else {
            let att = if s > 1 {
                scaled_dot_product_attention_causal(&q, &k, &v, self.scale)?
            } else {
                scaled_dot_product_attention(&q, &k, &v, self.scale, None)?
            };
            let cap = if capture_kv { Some((k, v)) } else { None };
            (att, cap)
        };

        let out = attended
            .transpose(Some(&[0, 2, 1, 3]))?
            .reshape(&[b, s, q_dim])?;

        let proj_out = self
            .o_proj
            .forward_mixer_output_int8_prefill(&out, None, true)?;
        Ok((proj_out, captured_kv))
    }

    /// Forward pass accepting an optional precomputed 3D FP32 `(cos_half, sin_half)` table
    /// (`[B, S, head_dim / 2]`) to dispatch the 0-barrier fused Metal QK-Norm + M-RoPE kernel
    /// (`mlx_qwen_image_21_lm_qk_norm_mrope`), falling back cleanly to portable MLX ops when
    /// unavailable or off-contract.
    pub fn forward_with_mrope_f32(
        &self,
        x: &MxArray,
        cos: &MxArray,
        sin: &MxArray,
        cos_sin_f32_3d: Option<(&MxArray, &MxArray)>,
    ) -> Result<MxArray> {
        let (out, _) = self.forward_with_mrope_f32_kv(x, cos, sin, cos_sin_f32_3d, None, false)?;
        Ok(out)
    }

    pub fn forward(&self, x: &MxArray, cos: &MxArray, sin: &MxArray) -> Result<MxArray> {
        self.forward_with_mrope_f32(x, cos, sin, None)
    }
}

/// Gate + Up projection for a Qwen3-VL language MLP: either row-merged
/// `[2 * intermediate_size, hidden_size]` (paired with `swiglu_from_stacked`)
/// or split `gate` / `up` (paired with `swiglu_compiled`) when quant modes differ.
pub enum LmGateUpProj {
    Fused(LinearProj),
    Split { gate: LinearProj, up: LinearProj },
}

/// SwiGLU feed-forward network for a Qwen3-VL language layer (no biases).
pub struct Qwen3VlMlp {
    pub gate_up: LmGateUpProj,
    pub down_proj: LinearProj,
}

impl Qwen3VlMlp {
    pub fn new(gate_proj: LinearProj, up_proj: LinearProj, down_proj: LinearProj) -> Self {
        Self {
            gate_up: LmGateUpProj::Split {
                gate: gate_proj,
                up: up_proj,
            },
            down_proj,
        }
    }

    pub fn new_fused(gate_up: LinearProj, down_proj: LinearProj) -> Self {
        Self {
            gate_up: LmGateUpProj::Fused(gate_up),
            down_proj,
        }
    }

    fn forward_activated(&self, x: &MxArray) -> Result<MxArray> {
        match &self.gate_up {
            LmGateUpProj::Fused(gate_up) => {
                let pre = if gate_up.supports_int8_prefill() {
                    PreparedInt8Prefill::try_new(x)?
                } else {
                    None
                };
                let stacked = gate_up.forward_int8_prefill_or(x, pre.as_ref())?;
                Activations::swiglu_from_stacked(&stacked)
            }
            LmGateUpProj::Split { gate, up } => {
                let pre = if gate.supports_int8_prefill() || up.supports_int8_prefill() {
                    PreparedInt8Prefill::try_new(x)?
                } else {
                    None
                };
                let g = gate.forward_int8_prefill_or(x, pre.as_ref())?;
                if let LinearProj::Quantized(up_q) = up {
                    if let Some(ref pre) = pre
                        && let Some(act) =
                            up_q.try_store_epilogue_int8_prefill(pre, &g, StoreEpilogue::Swiglu)?
                    {
                        return Ok(act);
                    }
                    if let Some(act) = up_q.try_store_epilogue(x, &g, StoreEpilogue::Swiglu)? {
                        return Ok(act);
                    }
                }
                let u = up.forward_int8_prefill_or(x, pre.as_ref())?;
                Activations::swiglu_compiled(&g, &u)
            }
        }
    }

    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let act = self.forward_activated(x)?;
        self.down_proj
            .forward_mixer_output_int8_prefill(&act, None, true)
    }

    /// Forward MLP and fuse `residual + down_proj(act)` into the quantized GEMM store epilogue
    /// when supported, falling back to `residual + down_proj(act)`.
    pub(crate) fn forward_with_residual(&self, x: &MxArray, residual: &MxArray) -> Result<MxArray> {
        let act = self.forward_activated(x)?;
        self.down_proj.forward_mixer_output_int8_prefill(
            &act,
            Some(MixerResidual::Store(residual)),
            true,
        )
    }
}

/// Single Qwen3-VL transformer encoder layer.
pub struct Qwen3VlLayer {
    pub input_layernorm: RMSNorm,
    pub self_attn: Qwen3VlAttention,
    pub post_attention_layernorm: RMSNorm,
    pub mlp: Qwen3VlMlp,
}

impl Qwen3VlLayer {
    /// Execute a layer whose `input_layernorm(hidden_states)` was already computed,
    /// optionally reusing/capturing prefix KV and optionally fusing the trailing residual add
    /// into `down_proj`'s quantized store epilogue when no subsequent `AddRMSNorm` runs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_pre_normed_with_kv(
        &self,
        hidden_states: &MxArray,
        normed_input: &MxArray,
        cos: &MxArray,
        sin: &MxArray,
        cos_sin_f32_3d: Option<(&MxArray, &MxArray)>,
        past_kv: Option<&(MxArray, MxArray)>,
        capture_kv: bool,
        fuse_mlp_residual: bool,
    ) -> Result<(LayerState, Option<(MxArray, MxArray)>)> {
        let (attn_out, captured_kv) = self.self_attn.forward_with_mrope_f32_kv(
            normed_input,
            cos,
            sin,
            cos_sin_f32_3d,
            past_kv,
            capture_kv,
        )?;
        let (hidden_after_attn, normed) = match self
            .post_attention_layernorm
            .forward_residual_add(hidden_states, &attn_out)
        {
            Some(pair) => pair,
            None => {
                let h = hidden_states.add(&attn_out)?;
                let n = self.post_attention_layernorm.forward(&h)?;
                (h, n)
            }
        };
        let state = if fuse_mlp_residual {
            let h_out = self
                .mlp
                .forward_with_residual(&normed, &hidden_after_attn)?;
            LayerState::Materialized(h_out)
        } else {
            let mlp_out = self.mlp.forward(&normed)?;
            LayerState::PendingResidual {
                hidden: hidden_after_attn,
                mlp_out,
            }
        };
        Ok((state, captured_kv))
    }

    pub fn forward(
        &self,
        hidden_states: &MxArray,
        cos: &MxArray,
        sin: &MxArray,
    ) -> Result<MxArray> {
        let normed = self.input_layernorm.forward(hidden_states)?;
        let (state, _) = self.forward_pre_normed_with_kv(
            hidden_states,
            &normed,
            cos,
            sin,
            None,
            None,
            false,
            true,
        )?;
        match state {
            LayerState::Materialized(h) => Ok(h),
            LayerState::PendingResidual { hidden, mlp_out } => hidden.add(&mlp_out),
        }
    }
}

/// Precomputed Qwen3-VL vision tower output reusable across multiple prompts
/// (e.g. positive + negative CFG passes over the same reference images).
pub struct Qwen3VlPrecomputedVision {
    /// Final merged vision embeddings `[total_merged_tokens, out_hidden_size]` (`BFloat16`).
    pub image_embeds: MxArray,
    /// DeepStack vision embeddings (each `[total_merged_tokens, out_hidden_size]`, `BFloat16`),
    /// injected after LM layers `0..deepstack_embeds.len()` (`0, 1, 2`).
    pub deepstack_embeds: Vec<MxArray>,
    /// Per-image patch grids `[grid_t, grid_h, grid_w]`.
    pub image_grids: Vec<[i32; 3]>,
}

/// Internal per-layer residual state used to fuse `hidden + mlp_out` into the next layer's
/// `input_layernorm` whenever DeepStack is NOT injected after the current layer.
pub(crate) enum LayerState {
    Materialized(MxArray),
    PendingResidual { hidden: MxArray, mlp_out: MxArray },
}

/// Interval (in LM layers) between non-blocking async pipeline flushes (`flush_graph_barrier_with_context`).
const LM_PIPELINE_FLUSH_INTERVAL: usize = 6;

/// Maximum contiguous text/vision segments before falling back from slice+concat to masked scatter.
const MAX_CONTIGUOUS_SEGMENTS: usize = 64;

enum EmbedSegment {
    Text { start: i64, end: i64 },
    Vision { start: i64, end: i64 },
}

enum DeepStackSegment {
    Text {
        seq_start: i64,
        seq_end: i64,
    },
    Vision {
        seq_start: i64,
        seq_end: i64,
        vis_start: i64,
        vis_end: i64,
    },
}

enum DeepStackPlan {
    /// Contiguous segments along axis 1 for `B == 1`: adds DeepStack ONLY on visual slices
    /// (zero full-sequence `take` / `where_` allocations).
    ContiguousRuns {
        segments: Vec<DeepStackSegment>,
        num_visual: i64,
    },
    /// General fallback for `B > 1` or highly fragmented visual masks.
    MaskedScatter { idx_arr: MxArray, mask_b: MxArray },
}

fn build_deepstack_plan(
    mask: &[bool],
    b: i64,
    s: i64,
    hidden_size: i64,
) -> Result<(usize, Option<DeepStackPlan>)> {
    if b == 1 {
        let mut segments: Vec<DeepStackSegment> = Vec::new();
        let mut num_visual = 0usize;
        let mut idx = 0usize;
        while idx < mask.len() {
            let is_vis = mask[idx];
            let start = idx;
            while idx < mask.len() && mask[idx] == is_vis {
                idx += 1;
            }
            if is_vis {
                let count = idx - start;
                let vis_start = num_visual as i64;
                num_visual += count;
                segments.push(DeepStackSegment::Vision {
                    seq_start: start as i64,
                    seq_end: idx as i64,
                    vis_start,
                    vis_end: num_visual as i64,
                });
            } else {
                segments.push(DeepStackSegment::Text {
                    seq_start: start as i64,
                    seq_end: idx as i64,
                });
            }
        }
        if num_visual == 0 {
            return Ok((0, None));
        }
        if segments.len() <= MAX_CONTIGUOUS_SEGMENTS {
            return Ok((
                num_visual,
                Some(DeepStackPlan::ContiguousRuns {
                    segments,
                    num_visual: num_visual as i64,
                }),
            ));
        }
    }

    let mut feat_idx = Vec::with_capacity(mask.len());
    let mut num_visual = 0usize;
    for &is_vis in mask {
        if is_vis {
            feat_idx.push(num_visual as i32);
            num_visual += 1;
        } else {
            feat_idx.push(0);
        }
    }
    if num_visual == 0 {
        return Ok((0, None));
    }
    let idx_arr = MxArray::from_int32(&feat_idx, &[mask.len() as i64])?;
    let mask_arr = MxArray::from_bool(mask, &[b, s, 1])?;
    let mask_b = MxArray::broadcast_to(&mask_arr, &[b, s, hidden_size])?;
    Ok((
        num_visual,
        Some(DeepStackPlan::MaskedScatter { idx_arr, mask_b }),
    ))
}

/// Add DeepStack visual features `ds_embed` (`[num_visual, H]`) onto `h` (`[B, S, H]`)
/// strictly at visual positions, leaving non-visual positions bit-identical.
fn inject_deepstack_at_positions(
    h: &MxArray,
    ds_embed: &MxArray,
    plan: &DeepStackPlan,
    b: i64,
    s: i64,
    hidden_size: i64,
    compute_dtype: DType,
) -> Result<MxArray> {
    let ds_cast = if ds_embed.dtype()? == compute_dtype {
        ds_embed.clone()
    } else {
        ds_embed.astype(compute_dtype)?
    };
    match plan {
        DeepStackPlan::ContiguousRuns {
            segments,
            num_visual,
        } => {
            let ds_3d = ds_cast.reshape(&[1, *num_visual, hidden_size])?;
            if segments.len() == 1 {
                return match &segments[0] {
                    DeepStackSegment::Vision { .. } => h.add(&ds_3d),
                    DeepStackSegment::Text { .. } => Ok(h.clone()),
                };
            }
            let mut parts: Vec<MxArray> = Vec::with_capacity(segments.len());
            for seg in segments {
                match *seg {
                    DeepStackSegment::Text { seq_start, seq_end } => {
                        parts.push(h.slice_axis(1, seq_start, seq_end)?);
                    }
                    DeepStackSegment::Vision {
                        seq_start,
                        seq_end,
                        vis_start,
                        vis_end,
                    } => {
                        let h_vis = h.slice_axis(1, seq_start, seq_end)?;
                        let ds_vis = ds_3d.slice_axis(1, vis_start, vis_end)?;
                        parts.push(h_vis.add(&ds_vis)?);
                    }
                }
            }
            let refs: Vec<&MxArray> = parts.iter().collect();
            MxArray::concatenate_many(refs, Some(1))
        }
        DeepStackPlan::MaskedScatter { idx_arr, mask_b } => {
            let gathered = ds_cast.take(idx_arr, 0)?.reshape(&[b, s, hidden_size])?;
            let h_plus = h.add(&gathered)?;
            mask_b.where_(&h_plus, h)
        }
    }
}

/// Build `[3, batch, seq_len]` 1D text M-RoPE `position_ids` starting at `start_pos`.
fn build_1d_position_ids(batch: usize, start_pos: i32, seq_len: usize) -> Result<MxArray> {
    let pos: Vec<i32> = (0..seq_len).map(|i| start_pos + i as i32).collect();
    let mut flat = Vec::with_capacity(3 * batch * seq_len);
    for _ in 0..(3 * batch) {
        flat.extend_from_slice(&pos);
    }
    MxArray::from_int32(&flat, &[3, batch as i64, seq_len as i64])
}

/// Slim reusable `Qwen3-VL-8B-Instruct` text + optional vision encoder (with DeepStack and
/// optional final-norm bypass for pre-norm hidden-state extraction).
pub struct Qwen3VlEncoder {
    pub(crate) config: Qwen3VlConfig,
    pub(crate) embed_tokens: Embedding,
    pub(crate) layers: Vec<Qwen3VlLayer>,
    pub(crate) norm: Option<RMSNorm>,
    pub(crate) vision: Option<Qwen3VlVisionModel>,
}

impl Qwen3VlEncoder {
    pub fn new(
        config: Qwen3VlConfig,
        embed_tokens: Embedding,
        layers: Vec<Qwen3VlLayer>,
        norm: Option<RMSNorm>,
        vision: Option<Qwen3VlVisionModel>,
    ) -> Self {
        Self {
            config,
            embed_tokens,
            layers,
            norm,
            vision,
        }
    }

    pub fn config(&self) -> &Qwen3VlConfig {
        &self.config
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn vision(&self) -> Option<&Qwen3VlVisionModel> {
        self.vision.as_ref()
    }

    pub fn has_output_norm(&self) -> bool {
        self.norm.is_some()
    }

    /// Look up token embeddings for `[1, S]` IDs and guarantee `BFloat16` output.
    fn embed_ids(&self, input_ids: &[u32]) -> Result<MxArray> {
        self.embed_ids_batch(&[input_ids], input_ids.len())
    }

    /// Look up token embeddings for `[B, max_len]` right-padded IDs (`0` pad) and guarantee `BFloat16`.
    fn embed_ids_batch(&self, rows: &[&[u32]], max_len: usize) -> Result<MxArray> {
        let vocab_size = self.config.vocab_size as u32;
        let mut ids_i32 = Vec::with_capacity(rows.len() * max_len);
        for row in rows {
            for &tok in *row {
                if tok >= vocab_size {
                    return Err(Error::new(
                        Status::InvalidArg,
                        format!("Qwen3-VL token ID {tok} out of range for vocab_size {vocab_size}"),
                    ));
                }
                ids_i32.push(tok as i32);
            }
            ids_i32.extend(std::iter::repeat_n(0i32, max_len - row.len()));
        }
        let ids_arr = MxArray::from_int32(&ids_i32, &[rows.len() as i64, max_len as i64])?;
        let embeds = self.embed_tokens.forward(&ids_arr)?;
        if embeds.dtype()? == DType::BFloat16 {
            Ok(embeds)
        } else {
            embeds.astype(DType::BFloat16)
        }
    }

    /// Assemble `[1, expanded_ids.len(), H]` multimodal embeddings by embedding ONLY non-image
    /// text tokens and splicing precomputed `image_embeds` (`[total_merged_tokens, H]` BF16)
    /// into `<|image_pad|>` runs without dequantizing unused `<|image_pad|>` rows from `embed_tokens`.
    fn assemble_multimodal_embeds(
        &self,
        expanded_ids: &[u32],
        image_embeds: &MxArray,
        total_merged_tokens: usize,
    ) -> Result<(MxArray, Vec<bool>)> {
        let seq_len = expanded_ids.len();
        let vocab_size = self.config.vocab_size as u32;
        let image_token_id = self.config.image_token_id;
        let hidden_size_i64 = self.config.hidden_size as i64;

        let mut mask_bool = Vec::with_capacity(seq_len);
        let mut text_only_ids: Vec<u32> =
            Vec::with_capacity(seq_len.saturating_sub(total_merged_tokens));
        let mut segments: Vec<EmbedSegment> = Vec::new();
        let mut next_img_feat = 0usize;
        let mut idx = 0usize;

        while idx < seq_len {
            let is_vis = expanded_ids[idx] == image_token_id;
            let run_start = idx;
            while idx < seq_len && (expanded_ids[idx] == image_token_id) == is_vis {
                let tok = expanded_ids[idx];
                if tok >= vocab_size {
                    return Err(Error::new(
                        Status::InvalidArg,
                        format!("Qwen3-VL token ID {tok} out of range for vocab_size {vocab_size}"),
                    ));
                }
                mask_bool.push(is_vis);
                if !is_vis {
                    text_only_ids.push(tok);
                }
                idx += 1;
            }
            let count = idx - run_start;
            if is_vis {
                let start = next_img_feat as i64;
                next_img_feat += count;
                segments.push(EmbedSegment::Vision {
                    start,
                    end: next_img_feat as i64,
                });
            } else {
                let end = text_only_ids.len() as i64;
                let start = end - count as i64;
                segments.push(EmbedSegment::Text { start, end });
            }
        }

        if next_img_feat != total_merged_tokens {
            return Err(Error::from_reason(format!(
                "Qwen3VlEncoder::encode_multimodal_with_vision_and_mask: expanded <|image_pad|> count ({next_img_feat}) != vision token count ({total_merged_tokens})"
            )));
        }

        if segments.len() <= MAX_CONTIGUOUS_SEGMENTS {
            let text_embeds_3d = if text_only_ids.is_empty() {
                None
            } else {
                Some(self.embed_ids(&text_only_ids)?)
            };
            let vision_embeds_3d =
                image_embeds.reshape(&[1, total_merged_tokens as i64, hidden_size_i64])?;
            if segments.len() == 1 {
                let embeds = match segments[0] {
                    EmbedSegment::Vision { .. } => vision_embeds_3d,
                    EmbedSegment::Text { .. } => text_embeds_3d.ok_or_else(|| {
                        Error::from_reason("Qwen3VlEncoder: missing text embeddings")
                    })?,
                };
                return Ok((embeds, mask_bool));
            }
            let mut parts: Vec<MxArray> = Vec::with_capacity(segments.len());
            for seg in segments {
                match seg {
                    EmbedSegment::Text { start, end } => {
                        let t = text_embeds_3d.as_ref().ok_or_else(|| {
                            Error::from_reason("Qwen3VlEncoder: missing text embeddings")
                        })?;
                        parts.push(t.slice_axis(1, start, end)?);
                    }
                    EmbedSegment::Vision { start, end } => {
                        parts.push(vision_embeds_3d.slice_axis(1, start, end)?);
                    }
                }
            }
            let refs: Vec<&MxArray> = parts.iter().collect();
            let inputs_embeds = MxArray::concatenate_many(refs, Some(1))?;
            return Ok((inputs_embeds, mask_bool));
        }

        // Fallback for highly fragmented masks (>64 segments).
        let seq_len_i64 = seq_len as i64;
        let text_embeds = self.embed_ids(expanded_ids)?;
        let mut feat_idx = Vec::with_capacity(seq_len);
        let mut vis_i = 0i32;
        for &is_vis in &mask_bool {
            if is_vis {
                feat_idx.push(vis_i);
                vis_i += 1;
            } else {
                feat_idx.push(0);
            }
        }
        let idx_arr = MxArray::from_int32(&feat_idx, &[seq_len_i64])?;
        let gathered_vision =
            image_embeds
                .take(&idx_arr, 0)?
                .reshape(&[1, seq_len_i64, hidden_size_i64])?;
        let mask_arr = MxArray::from_bool(&mask_bool, &[1, seq_len_i64, 1])?;
        let mask_b = MxArray::broadcast_to(&mask_arr, &[1, seq_len_i64, hidden_size_i64])?;
        let inputs_embeds = mask_b.where_(&gathered_vision, &text_embeds)?;
        Ok((inputs_embeds, mask_bool))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_embeds_with_kv(
        &self,
        inputs_embeds: &MxArray,
        position_ids: &MxArray,
        visual_pos_mask: Option<&[bool]>,
        deepstack_visual_embeds: Option<&[MxArray]>,
        apply_final_norm: bool,
        past_kv: Option<&[(MxArray, MxArray)]>,
        capture_kv: bool,
    ) -> Result<(MxArray, Vec<(MxArray, MxArray)>)> {
        let emb_shape = inputs_embeds.shape()?;
        if emb_shape.len() != 3 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "Qwen3VlEncoder::forward_embeds: inputs_embeds must have shape [B, S, H], got {:?}",
                    emb_shape.as_ref()
                ),
            ));
        }
        if let Some(pkv) = past_kv
            && pkv.len() != self.layers.len()
        {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "Qwen3VlEncoder::forward_embeds: past_kv len ({}) != num_layers ({})",
                    pkv.len(),
                    self.layers.len()
                ),
            ));
        }
        let (b, s, hidden_size) = (emb_shape[0], emb_shape[1], emb_shape[2]);
        let compute_dtype = inputs_embeds.dtype()?;

        // Prepare DeepStack injection plan (if active).
        let deepstack_ctx: Option<(&[MxArray], DeepStackPlan)> = match deepstack_visual_embeds {
            Some(ds_list) if !ds_list.is_empty() => {
                if ds_list.len() > self.layers.len() {
                    return Err(Error::new(
                        Status::InvalidArg,
                        format!(
                            "Qwen3VlEncoder::forward_embeds: deepstack_visual_embeds.len() ({}) exceeds num_layers ({})",
                            ds_list.len(),
                            self.layers.len()
                        ),
                    ));
                }
                let mask = visual_pos_mask.ok_or_else(|| {
                    Error::new(
                        Status::InvalidArg,
                        "Qwen3VlEncoder::forward_embeds: deepstack_visual_embeds requires visual_pos_mask",
                    )
                })?;
                let expected_mask_len = usize::try_from(b.checked_mul(s).ok_or_else(|| {
                    Error::from_reason("Qwen3VlEncoder::forward_embeds: B * S overflow")
                })?)
                .map_err(|_| Error::from_reason("Qwen3VlEncoder::forward_embeds: invalid B * S"))?;
                if mask.len() != expected_mask_len {
                    return Err(Error::new(
                        Status::InvalidArg,
                        format!(
                            "Qwen3VlEncoder::forward_embeds: visual_pos_mask length ({}) != B * S ({expected_mask_len})",
                            mask.len()
                        ),
                    ));
                }
                let (num_visual, plan_opt) = build_deepstack_plan(mask, b, s, hidden_size)?;
                for (k, ds) in ds_list.iter().enumerate() {
                    let ds_shape = ds.shape()?;
                    if ds_shape.len() != 2
                        || ds_shape[0] != num_visual as i64
                        || ds_shape[1] != hidden_size
                    {
                        return Err(Error::new(
                            Status::InvalidArg,
                            format!(
                                "Qwen3VlEncoder::forward_embeds: deepstack_visual_embeds[{k}] shape {:?} != [{num_visual}, {hidden_size}]",
                                ds_shape.as_ref()
                            ),
                        ));
                    }
                }
                plan_opt.map(|plan| (ds_list, plan))
            }
            _ => None,
        };

        let (cos_half_f32, sin_half_f32) = compute_mrope_cos_sin_half_f32(
            position_ids,
            self.config.head_dim,
            self.config.rope_theta,
            self.config.mrope_section,
        )?;
        let (cos, sin) = expand_mrope_half_to_full(&cos_half_f32, &sin_half_f32, compute_dtype)?;
        let mrope_f32 = Some((&cos_half_f32, &sin_half_f32));

        let ds_layers = deepstack_ctx.as_ref().map_or(0, |(ds, _)| ds.len());
        let num_layers = self.layers.len();
        let mut state = LayerState::Materialized(inputs_embeds.clone());
        let mut captured_kv: Vec<(MxArray, MxArray)> = if capture_kv {
            Vec::with_capacity(num_layers)
        } else {
            Vec::new()
        };
        let mut flushed_kv_upto = 0usize;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let (h, normed) = match state {
                LayerState::Materialized(h) => {
                    let n = layer.input_layernorm.forward(&h)?;
                    (h, n)
                }
                LayerState::PendingResidual { hidden, mlp_out } => {
                    match layer
                        .input_layernorm
                        .forward_residual_add(&hidden, &mlp_out)
                    {
                        Some(pair) => pair,
                        None => {
                            let h = hidden.add(&mlp_out)?;
                            let n = layer.input_layernorm.forward(&h)?;
                            (h, n)
                        }
                    }
                }
            };

            let layer_past_kv = past_kv.map(|pkv| &pkv[layer_idx]);
            // Fuse `hidden_after_attn + down_proj(act)` into the quantized GEMM store epilogue
            // on layers where no subsequent `AddRMSNorm` runs (DeepStack layers and final layer
            // when `apply_final_norm == false`).
            let fuse_mlp_residual =
                layer_idx < ds_layers || (layer_idx + 1 == num_layers && !apply_final_norm);

            let (next_state, layer_kv) = layer.forward_pre_normed_with_kv(
                &h,
                &normed,
                &cos,
                &sin,
                mrope_f32,
                layer_past_kv,
                capture_kv,
                fuse_mlp_residual,
            )?;
            if let Some(kv) = layer_kv {
                captured_kv.push(kv);
            }

            // When DeepStack is active on `layer_idx` (`0..ds_layers`), inject
            // `deepstack_visual_embeds[layer_idx]` at `<|image_pad|>` positions.
            if layer_idx < ds_layers {
                let (ds_list, plan) = deepstack_ctx.as_ref().ok_or_else(|| {
                    Error::from_reason("Qwen3VlLanguageModel: missing DeepStack context")
                })?;
                let h_layer_out = match next_state {
                    LayerState::Materialized(h_out) => h_out,
                    LayerState::PendingResidual { hidden, mlp_out } => hidden.add(&mlp_out)?,
                };
                let h_injected = inject_deepstack_at_positions(
                    &h_layer_out,
                    &ds_list[layer_idx],
                    plan,
                    b,
                    s,
                    hidden_size,
                    compute_dtype,
                )?;
                state = LayerState::Materialized(h_injected);
            } else {
                state = next_state;
            }

            // Periodic non-blocking async eval pipelining every 6 layers so Metal stays fed
            // with zero CPU<=>GPU stalls during prompt encoding (also materializing captured
            // prefix KV tensors so suffix passes never recompute the prefix graph).
            if (layer_idx + 1).is_multiple_of(LM_PIPELINE_FLUSH_INTERVAL)
                && layer_idx + 1 < num_layers
            {
                let mut flush_refs: Vec<&MxArray> =
                    Vec::with_capacity(2 + 2 * (captured_kv.len() - flushed_kv_upto));
                match &state {
                    LayerState::Materialized(h) => flush_refs.push(h),
                    LayerState::PendingResidual { hidden, mlp_out } => {
                        flush_refs.push(hidden);
                        flush_refs.push(mlp_out);
                    }
                }
                for (k, v) in &captured_kv[flushed_kv_upto..] {
                    flush_refs.push(k);
                    flush_refs.push(v);
                }
                MxArray::flush_single_stream_gpu_barrier_with_context(
                    &flush_refs,
                    "qwen3_vl_lm_pipeline",
                )?;
                flushed_kv_upto = captured_kv.len();
            }
        }

        let final_out = if apply_final_norm {
            let norm = self.norm.as_ref().ok_or_else(|| {
                Error::from_reason(
                    "Qwen3VlEncoder::forward_embeds: apply_final_norm=true requested, but output_norm is not loaded",
                )
            })?;
            match state {
                LayerState::PendingResidual { hidden, mlp_out } => {
                    match norm.forward_residual_add(&hidden, &mlp_out) {
                        Some((_, normed_out)) => normed_out,
                        None => {
                            let h = hidden.add(&mlp_out)?;
                            norm.forward(&h)?
                        }
                    }
                }
                LayerState::Materialized(h) => norm.forward(&h)?,
            }
        } else {
            match state {
                LayerState::PendingResidual { hidden, mlp_out } => hidden.add(&mlp_out)?,
                LayerState::Materialized(h) => h,
            }
        };

        if capture_kv {
            let mut flush_refs: Vec<&MxArray> =
                Vec::with_capacity(1 + 2 * (captured_kv.len() - flushed_kv_upto));
            flush_refs.push(&final_out);
            for (k, v) in &captured_kv[flushed_kv_upto..] {
                flush_refs.push(k);
                flush_refs.push(v);
            }
            MxArray::flush_single_stream_gpu_barrier_with_context(
                &flush_refs,
                "qwen3_vl_lm_prefix_kv",
            )?;
        }

        Ok((final_out, captured_kv))
    }

    /// Run pre-built embeddings `[B, S, hidden_size]` and 3D `position_ids` `[3, B, S]`
    /// through all transformer layers, optional DeepStack visual injection on layers
    /// `0..deepstack_visual_embeds.len()`, and optional final `RMSNorm`.
    ///
    /// - When `apply_final_norm == false` (e.g. `Qwen-Image-2.1`), returns the raw final-layer
    ///   hidden state BEFORE `output_norm`.
    /// - When `apply_final_norm == true`, applies `self.norm` (returning an error if `output_norm`
    ///   was not loaded).
    /// - `visual_pos_mask` (when DeepStack is supplied) is a row-major `[B, S]` boolean mask of
    ///   length `B * S` whose `true` count must equal each `deepstack_visual_embeds[k].shape()[0]`.
    pub fn forward_embeds(
        &self,
        inputs_embeds: &MxArray,
        position_ids: &MxArray,
        visual_pos_mask: Option<&[bool]>,
        deepstack_visual_embeds: Option<&[MxArray]>,
        apply_final_norm: bool,
    ) -> Result<MxArray> {
        let (hidden, _) = self.forward_embeds_with_kv(
            inputs_embeds,
            position_ids,
            visual_pos_mask,
            deepstack_visual_embeds,
            apply_final_norm,
            None,
            false,
        )?;
        Ok(hidden)
    }

    /// Encode a text-only prompt (`input_ids`) with 1D positions `[0..S]` across all
    /// 3 M-RoPE axes, returning `[1, S - drop_prefix, hidden_size]` (`BFloat16`).
    ///
    /// Pass `apply_final_norm = false` for `Qwen-Image-2.1` pre-norm layer-35 hidden states.
    pub fn encode_text(
        &self,
        input_ids: &[u32],
        drop_prefix: usize,
        apply_final_norm: bool,
    ) -> Result<MxArray> {
        let seq_len = input_ids.len();
        if seq_len == 0 {
            return Err(Error::new(
                Status::InvalidArg,
                "Qwen3VlEncoder::encode_text: input_ids cannot be empty",
            ));
        }
        if drop_prefix >= seq_len {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "Qwen3VlEncoder::encode_text: drop_prefix ({drop_prefix}) must be < seq_len ({seq_len})"
                ),
            ));
        }

        let inputs_embeds = self.embed_ids(input_ids)?;
        let position_ids = build_1d_position_ids(1, 0, seq_len)?;

        let hidden =
            self.forward_embeds(&inputs_embeds, &position_ids, None, None, apply_final_norm)?;
        let hidden = if hidden.dtype()? == DType::BFloat16 {
            hidden
        } else {
            hidden.astype(DType::BFloat16)?
        };
        if drop_prefix > 0 {
            hidden.slice_axis(1, drop_prefix as i64, seq_len as i64)
        } else {
            Ok(hidden)
        }
    }

    /// Encode a `(positive, negative)` text-only prompt pair for CFG in a single `B = 2`
    /// right-padded causal forward pass, slicing each row to its exact valid length after
    /// `drop_prefix`. Under causal attention, right-padding sits strictly after the shorter
    /// sequence's last valid token, so outputs are mathematically exact while reading all
    /// 36 LM layers' weights once instead of twice.
    pub fn encode_text_pair(
        &self,
        pos_ids: &[u32],
        neg_ids: &[u32],
        drop_prefix: usize,
        apply_final_norm: bool,
    ) -> Result<(MxArray, MxArray)> {
        let pos_len = pos_ids.len();
        let neg_len = neg_ids.len();
        if pos_len == 0 || neg_len == 0 {
            return Err(Error::new(
                Status::InvalidArg,
                "Qwen3VlEncoder::encode_text_pair: input_ids cannot be empty",
            ));
        }
        if drop_prefix >= pos_len || drop_prefix >= neg_len {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "Qwen3VlEncoder::encode_text_pair: drop_prefix ({drop_prefix}) must be < pos_len ({pos_len}) and neg_len ({neg_len})"
                ),
            ));
        }
        if pos_ids == neg_ids {
            let h = self.encode_text(pos_ids, drop_prefix, apply_final_norm)?;
            return Ok((h.clone(), h));
        }

        let max_len = pos_len.max(neg_len);
        let min_len = pos_len.min(neg_len);
        // Guard against extreme padding waste on huge asymmetric prompts.
        if max_len > 1024 && max_len > 2 * min_len {
            let pos = self.encode_text(pos_ids, drop_prefix, apply_final_norm)?;
            let neg = self.encode_text(neg_ids, drop_prefix, apply_final_norm)?;
            return Ok((pos, neg));
        }

        let inputs_embeds = self.embed_ids_batch(&[pos_ids, neg_ids], max_len)?;
        let position_ids = build_1d_position_ids(2, 0, max_len)?;
        let hidden =
            self.forward_embeds(&inputs_embeds, &position_ids, None, None, apply_final_norm)?;
        let hidden = if hidden.dtype()? == DType::BFloat16 {
            hidden
        } else {
            hidden.astype(DType::BFloat16)?
        };
        let pos_hidden =
            hidden
                .slice_axis(0, 0, 1)?
                .slice_axis(1, drop_prefix as i64, pos_len as i64)?;
        let neg_hidden =
            hidden
                .slice_axis(0, 1, 2)?
                .slice_axis(1, drop_prefix as i64, neg_len as i64)?;
        Ok((pos_hidden, neg_hidden))
    }

    fn encode_vision_packed(
        &self,
        pixel_values: &MxArray,
        image_grids: Vec<[i32; 3]>,
        async_eval: bool,
    ) -> Result<Qwen3VlPrecomputedVision> {
        let vision = self.vision.as_ref().ok_or_else(|| {
            Error::from_reason(
                "Qwen3VlEncoder::encode_vision_processed requires a loaded vision tower (mmproj GGUF)",
            )
        })?;

        let (image_embeds, deepstack_raw) = vision.forward(pixel_values, &image_grids)?;
        let image_embeds = if image_embeds.dtype()? == DType::BFloat16 {
            image_embeds
        } else {
            image_embeds.astype(DType::BFloat16)?
        };
        let mut deepstack_embeds = Vec::with_capacity(deepstack_raw.len());
        for ds in deepstack_raw {
            let ds_bf16 = if ds.dtype()? == DType::BFloat16 {
                ds
            } else {
                ds.astype(DType::BFloat16)?
            };
            deepstack_embeds.push(ds_bf16);
        }

        let mut eval_refs: Vec<&MxArray> = Vec::with_capacity(1 + deepstack_embeds.len());
        eval_refs.push(&image_embeds);
        for ds in &deepstack_embeds {
            eval_refs.push(ds);
        }
        if async_eval {
            MxArray::flush_single_stream_gpu_barrier_with_context(
                &eval_refs,
                "qwen3_vl vision encode",
            )?;
        } else {
            MxArray::eval_arrays_with_context(&eval_refs, "qwen3_vl vision encode")?;
            crate::array::memory::synchronize_checked("qwen3_vl vision encode")?;
        }

        Ok(Qwen3VlPrecomputedVision {
            image_embeds,
            deepstack_embeds,
            image_grids,
        })
    }

    /// Encode already-preprocessed [`ProcessedImage`] slices through the vision tower,
    /// returning [`Qwen3VlPrecomputedVision`] (image embeddings + DeepStack embeddings + grids).
    pub fn encode_vision_processed(
        &self,
        processed: &[ProcessedImage],
        async_eval: bool,
    ) -> Result<Qwen3VlPrecomputedVision> {
        if processed.is_empty() {
            let empty =
                MxArray::zeros(&[0, self.config.hidden_size as i64], Some(DType::BFloat16))?;
            return Ok(Qwen3VlPrecomputedVision {
                image_embeds: empty,
                deepstack_embeds: Vec::new(),
                image_grids: Vec::new(),
            });
        }

        let mut image_grids = Vec::with_capacity(processed.len());
        let pixel_values = if processed.len() == 1 {
            image_grids.push(processed[0].grid_thw);
            processed[0].pixel_values.clone()
        } else {
            let mut refs = Vec::with_capacity(processed.len());
            for p in processed {
                refs.push(&p.pixel_values);
                image_grids.push(p.grid_thw);
            }
            MxArray::concatenate_many(refs, Some(0))?
        };

        self.encode_vision_packed(&pixel_values, image_grids, async_eval)
    }

    fn encode_vision_images_impl(
        &self,
        images: &[DynamicImage],
        exact_size: bool,
        async_eval: bool,
    ) -> Result<Qwen3VlPrecomputedVision> {
        if images.is_empty() {
            return self.encode_vision_processed(&[], async_eval);
        }
        let vision = self.vision.as_ref().ok_or_else(|| {
            Error::from_reason(
                "Qwen3VlEncoder::encode_vision_images requires a loaded vision tower (mmproj GGUF)",
            )
        })?;
        // Pack patches directly into a single contiguous BF16 buffer when the vision tower
        // computes in BF16 (skips per-image GPU concat and FP32->BF16 cast).
        let as_bf16 = vision.patch_embed.weight_ref().dtype()? == DType::BFloat16;
        let (pixel_values, image_grids) = preprocess_condition_images_packed(
            images,
            exact_size,
            as_bf16,
            &self.config.vision_config,
        )?;
        self.encode_vision_packed(&pixel_values, image_grids, async_eval)
    }

    /// Preprocess (using `smart_resize`) and encode condition images through the vision tower,
    /// evaluating synchronously and checking stream completion.
    pub fn encode_vision_images(
        &self,
        images: &[DynamicImage],
    ) -> Result<Qwen3VlPrecomputedVision> {
        self.encode_vision_images_impl(images, false, false)
    }

    /// Preprocess at EXACT input dimensions (multiple of 32, no `smart_resize`) and encode
    /// condition images through the vision tower synchronously.
    ///
    /// Used by `QwenImage21Pipeline` when condition images have already been resized to
    /// `(input_width, input_height)` multiples of 32 so `<|image_pad|>` count matches
    /// `(H / 32) * (W / 32) == (H_lat * W_lat) / 4`.
    pub fn encode_vision_images_exact(
        &self,
        images: &[DynamicImage],
    ) -> Result<Qwen3VlPrecomputedVision> {
        self.encode_vision_images_impl(images, true, false)
    }

    /// Async-submitted variant of [`Self::encode_vision_images_exact`].
    pub(crate) fn encode_vision_images_exact_async(
        &self,
        images: &[DynamicImage],
    ) -> Result<Qwen3VlPrecomputedVision> {
        self.encode_vision_images_impl(images, true, true)
    }

    fn validate_vision_for_multimodal(
        &self,
        vision: &Qwen3VlPrecomputedVision,
    ) -> Result<(i32, usize, MxArray)> {
        let merge_size = self.config.vision_config.spatial_merge_size as i32;
        if merge_size <= 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "Qwen3VlEncoder::encode_multimodal_with_vision_and_mask: invalid spatial_merge_size ({merge_size})"
                ),
            ));
        }

        let mut total_merged_tokens = 0usize;
        for &[t, h, w] in &vision.image_grids {
            if t <= 0 || h <= 0 || w <= 0 || h % merge_size != 0 || w % merge_size != 0 {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "Qwen3VlEncoder::encode_multimodal_with_vision_and_mask: invalid image grid [{t}, {h}, {w}] for merge_size ({merge_size})"
                    ),
                ));
            }
            let count = (t as usize)
                .checked_mul((h / merge_size) as usize)
                .and_then(|n| n.checked_mul((w / merge_size) as usize))
                .ok_or_else(|| Error::from_reason("merged vision token count overflow"))?;
            total_merged_tokens = total_merged_tokens
                .checked_add(count)
                .ok_or_else(|| Error::from_reason("total merged vision token count overflow"))?;
        }

        let emb_shape = vision.image_embeds.shape()?;
        let hidden_size_i64 = self.config.hidden_size as i64;
        if emb_shape.len() != 2
            || emb_shape[0] != total_merged_tokens as i64
            || emb_shape[1] != hidden_size_i64
        {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "Qwen3VlEncoder::encode_multimodal_with_vision_and_mask: image_embeds shape {:?} does not match expected [{total_merged_tokens}, {hidden_size_i64}]",
                    emb_shape.as_ref()
                ),
            ));
        }

        let image_embeds = if vision.image_embeds.dtype()? == DType::BFloat16 {
            vision.image_embeds.clone()
        } else {
            vision.image_embeds.astype(DType::BFloat16)?
        };
        Ok((merge_size, total_merged_tokens, image_embeds))
    }

    /// Encode a multimodal prompt using precomputed vision embeddings (including DeepStack)
    /// and return BOTH:
    /// - `hidden_states`: `[1, expanded_len - drop_prefix, hidden_size]` (`BFloat16`)
    /// - `image_pad_mask`: `Vec<bool>` of length `expanded_len - drop_prefix` (`true` at `<|image_pad|>` positions)
    ///
    /// When `vision.image_grids` is empty, delegates to [`Self::encode_text`] and returns an
    /// all-`false` mask of length `input_ids.len() - drop_prefix`.
    pub fn encode_multimodal_with_vision_and_mask(
        &self,
        input_ids: &[u32],
        vision: &Qwen3VlPrecomputedVision,
        drop_prefix: usize,
        apply_final_norm: bool,
    ) -> Result<(MxArray, Vec<bool>)> {
        if vision.image_grids.is_empty() {
            let hidden = self.encode_text(input_ids, drop_prefix, apply_final_norm)?;
            let post_len = input_ids.len() - drop_prefix;
            return Ok((hidden, vec![false; post_len]));
        }

        let (merge_size, total_merged_tokens, image_embeds) =
            self.validate_vision_for_multimodal(vision)?;

        // 1. Expand <|image_pad|> tokens to match merged vision grid counts.
        let expanded_ids = expand_image_tokens(
            input_ids,
            &vision.image_grids,
            self.config.image_token_id,
            merge_size,
        )?;
        let seq_len = expanded_ids.len();
        if drop_prefix >= seq_len {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "Qwen3VlEncoder::encode_multimodal_with_vision_and_mask: drop_prefix ({drop_prefix}) must be < expanded seq_len ({seq_len})"
                ),
            ));
        }

        // 2. Embed ONLY non-image text tokens and splice vision embeddings into <|image_pad|> runs.
        let (inputs_embeds, mask_bool) =
            self.assemble_multimodal_embeds(&expanded_ids, &image_embeds, total_merged_tokens)?;

        // 3. Compute 3D M-RoPE position_ids [3, 1, seq_len] and run transformer layers
        //    with DeepStack injection on layers 0..deepstack_embeds.len().
        let position_ids = compute_mrope_position_ids(
            &expanded_ids,
            &vision.image_grids,
            self.config.vision_start_token_id,
            self.config.image_token_id,
            merge_size,
        )?;
        let deepstack_opt = if vision.deepstack_embeds.is_empty() {
            None
        } else {
            Some(vision.deepstack_embeds.as_slice())
        };
        let hidden = self.forward_embeds(
            &inputs_embeds,
            &position_ids,
            Some(&mask_bool),
            deepstack_opt,
            apply_final_norm,
        )?;
        let hidden = if hidden.dtype()? == DType::BFloat16 {
            hidden
        } else {
            hidden.astype(DType::BFloat16)?
        };

        let post_drop_mask = mask_bool[drop_prefix..].to_vec();
        let hidden = if drop_prefix > 0 {
            hidden.slice_axis(1, drop_prefix as i64, seq_len as i64)?
        } else {
            hidden
        };
        Ok((hidden, post_drop_mask))
    }

    /// Encode a `(positive, negative)` multimodal prompt pair for Edit CFG sharing a common
    /// prefix covering all `<|image_pad|>` tokens (and DeepStack layers):
    /// 1. Runs the shared causal prefix `0..prefix_len` ONCE with temporary per-layer `(K, V)`.
    /// 2. Runs ONLY the short `pos_suffix` and `neg_suffix` against that prefix KV cache
    ///    (batched at `B = 2` when suffix lengths are balanced), then immediately drops the cache.
    ///
    /// Bit-exact under causal attention and falls back cleanly to two independent passes if the
    /// prompts do not share a visual prefix or if the temporary KV cache would exceed memory budget.
    pub fn encode_multimodal_pair_with_vision_and_mask(
        &self,
        pos_ids: &[u32],
        neg_ids: &[u32],
        vision: &Qwen3VlPrecomputedVision,
        drop_prefix: usize,
        apply_final_norm: bool,
    ) -> Result<((MxArray, Vec<bool>), (MxArray, Vec<bool>))> {
        if vision.image_grids.is_empty() {
            let (pos_h, neg_h) =
                self.encode_text_pair(pos_ids, neg_ids, drop_prefix, apply_final_norm)?;
            return Ok((
                (pos_h, vec![false; pos_ids.len() - drop_prefix]),
                (neg_h, vec![false; neg_ids.len() - drop_prefix]),
            ));
        }

        let (merge_size, total_merged_tokens, image_embeds) =
            self.validate_vision_for_multimodal(vision)?;

        let pos_expanded = expand_image_tokens(
            pos_ids,
            &vision.image_grids,
            self.config.image_token_id,
            merge_size,
        )?;
        let neg_expanded = expand_image_tokens(
            neg_ids,
            &vision.image_grids,
            self.config.image_token_id,
            merge_size,
        )?;
        let pos_len = pos_expanded.len();
        let neg_len = neg_expanded.len();
        if drop_prefix >= pos_len || drop_prefix >= neg_len {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "Qwen3VlEncoder::encode_multimodal_pair_with_vision_and_mask: drop_prefix ({drop_prefix}) must be < pos_len ({pos_len}) and neg_len ({neg_len})"
                ),
            ));
        }

        if pos_expanded == neg_expanded {
            let (h, mask) = self.encode_multimodal_with_vision_and_mask(
                pos_ids,
                vision,
                drop_prefix,
                apply_final_norm,
            )?;
            return Ok(((h.clone(), mask.clone()), (h, mask)));
        }

        let common_len = pos_expanded
            .iter()
            .zip(neg_expanded.iter())
            .take_while(|(a, b)| a == b)
            .count();
        // Keep at least 1 suffix token on each side so the suffix pass is always non-empty.
        let prefix_len = common_len.min(pos_len - 1).min(neg_len - 1);
        let image_token_id = self.config.image_token_id;
        let last_pos_vis = pos_expanded.iter().rposition(|&t| t == image_token_id);
        let last_neg_vis = neg_expanded.iter().rposition(|&t| t == image_token_id);
        let all_visual_in_prefix = prefix_len >= 16
            && last_pos_vis.is_none_or(|i| i < prefix_len)
            && last_neg_vis.is_none_or(|i| i < prefix_len);

        // Estimate temporary BF16 prefix KV bytes: layers * 2(K,V) * kv_heads * prefix_len * head_dim * 2.
        let kv_bytes_per_tok = (self.layers.len() as u64)
            .saturating_mul(2)
            .saturating_mul(self.config.num_key_value_heads as u64)
            .saturating_mul(self.config.head_dim as u64)
            .saturating_mul(2);
        let prefix_kv_bytes = kv_bytes_per_tok.saturating_mul(prefix_len as u64);
        let mem_limit = crate::array::memory::memory_limit_bytes();
        let kv_budget = if mem_limit > 0 {
            mem_limit / 4
        } else {
            2u64 << 30
        };

        if !all_visual_in_prefix || prefix_kv_bytes > kv_budget {
            let pos = self.encode_multimodal_with_vision_and_mask(
                pos_ids,
                vision,
                drop_prefix,
                apply_final_norm,
            )?;
            let neg = self.encode_multimodal_with_vision_and_mask(
                neg_ids,
                vision,
                drop_prefix,
                apply_final_norm,
            )?;
            return Ok((pos, neg));
        }

        // 1. Run shared prefix `0..prefix_len` ONCE and capture per-layer `(K, V)`.
        let prefix_ids = &pos_expanded[..prefix_len];
        let (prefix_embeds, prefix_mask) =
            self.assemble_multimodal_embeds(prefix_ids, &image_embeds, total_merged_tokens)?;
        let (prefix_pos_ids, st_after_prefix) = compute_mrope_position_ids_with_next_st(
            prefix_ids,
            &vision.image_grids,
            self.config.vision_start_token_id,
            self.config.image_token_id,
            merge_size,
        )?;
        let deepstack_opt = if vision.deepstack_embeds.is_empty() {
            None
        } else {
            Some(vision.deepstack_embeds.as_slice())
        };
        let (prefix_hidden, prefix_kv) = self.forward_embeds_with_kv(
            &prefix_embeds,
            &prefix_pos_ids,
            Some(&prefix_mask),
            deepstack_opt,
            apply_final_norm,
            None,
            true,
        )?;
        let prefix_hidden = if prefix_hidden.dtype()? == DType::BFloat16 {
            prefix_hidden
        } else {
            prefix_hidden.astype(DType::BFloat16)?
        };
        let prefix_kept = if drop_prefix < prefix_len {
            Some(prefix_hidden.slice_axis(1, drop_prefix as i64, prefix_len as i64)?)
        } else {
            None
        };
        drop(prefix_hidden);

        // 2. Run ONLY the short text-only suffixes against `prefix_kv` (no DeepStack needed
        //    since every `<|image_pad|>` token lies strictly inside `0..prefix_len`).
        let pos_suffix = &pos_expanded[prefix_len..];
        let neg_suffix = &neg_expanded[prefix_len..];
        let pos_suf_len = pos_suffix.len();
        let neg_suf_len = neg_suffix.len();
        let max_suf = pos_suf_len.max(neg_suf_len);
        let min_suf = pos_suf_len.min(neg_suf_len);

        let (pos_suf_h, neg_suf_h) = if max_suf > 512 && max_suf > 2 * min_suf {
            let pos_emb = self.embed_ids(pos_suffix)?;
            let pos_pos = build_1d_position_ids(1, st_after_prefix, pos_suf_len)?;
            let (p_h, _) = self.forward_embeds_with_kv(
                &pos_emb,
                &pos_pos,
                None,
                None,
                apply_final_norm,
                Some(&prefix_kv),
                false,
            )?;
            let neg_emb = self.embed_ids(neg_suffix)?;
            let neg_pos = build_1d_position_ids(1, st_after_prefix, neg_suf_len)?;
            let (n_h, _) = self.forward_embeds_with_kv(
                &neg_emb,
                &neg_pos,
                None,
                None,
                apply_final_norm,
                Some(&prefix_kv),
                false,
            )?;
            let p_h = if p_h.dtype()? == DType::BFloat16 {
                p_h
            } else {
                p_h.astype(DType::BFloat16)?
            };
            let n_h = if n_h.dtype()? == DType::BFloat16 {
                n_h
            } else {
                n_h.astype(DType::BFloat16)?
            };
            (p_h, n_h)
        } else {
            let suf_embeds = self.embed_ids_batch(&[pos_suffix, neg_suffix], max_suf)?;
            let suf_pos = build_1d_position_ids(2, st_after_prefix, max_suf)?;
            let (suf_h, _) = self.forward_embeds_with_kv(
                &suf_embeds,
                &suf_pos,
                None,
                None,
                apply_final_norm,
                Some(&prefix_kv),
                false,
            )?;
            let suf_h = if suf_h.dtype()? == DType::BFloat16 {
                suf_h
            } else {
                suf_h.astype(DType::BFloat16)?
            };
            let p_h = suf_h
                .slice_axis(0, 0, 1)?
                .slice_axis(1, 0, pos_suf_len as i64)?;
            let n_h = suf_h
                .slice_axis(0, 1, 2)?
                .slice_axis(1, 0, neg_suf_len as i64)?;
            (p_h, n_h)
        };

        // Release temporary prefix KV immediately so Metal buffers can be reclaimed.
        drop(prefix_kv);

        // 3. Reassemble post-`drop_prefix` hidden states and `<|image_pad|>` masks.
        if let Some(prefix_kept) = prefix_kept {
            let pos_hidden = MxArray::concatenate(&prefix_kept, &pos_suf_h, 1)?;
            let neg_hidden = MxArray::concatenate(&prefix_kept, &neg_suf_h, 1)?;
            let kept_prefix_mask = &prefix_mask[drop_prefix..];
            let mut pos_mask = Vec::with_capacity(kept_prefix_mask.len() + pos_suf_len);
            pos_mask.extend_from_slice(kept_prefix_mask);
            pos_mask.extend(std::iter::repeat_n(false, pos_suf_len));
            let mut neg_mask = Vec::with_capacity(kept_prefix_mask.len() + neg_suf_len);
            neg_mask.extend_from_slice(kept_prefix_mask);
            neg_mask.extend(std::iter::repeat_n(false, neg_suf_len));
            Ok(((pos_hidden, pos_mask), (neg_hidden, neg_mask)))
        } else {
            let suf_drop = (drop_prefix - prefix_len) as i64;
            let pos_hidden = pos_suf_h.slice_axis(1, suf_drop, pos_suf_len as i64)?;
            let neg_hidden = neg_suf_h.slice_axis(1, suf_drop, neg_suf_len as i64)?;
            Ok((
                (pos_hidden, vec![false; pos_len - drop_prefix]),
                (neg_hidden, vec![false; neg_len - drop_prefix]),
            ))
        }
    }

    /// Encode a multimodal prompt using precomputed vision embeddings (including DeepStack),
    /// returning `[1, expanded_len - drop_prefix, hidden_size]` (`BFloat16`).
    pub fn encode_multimodal_with_vision(
        &self,
        input_ids: &[u32],
        vision: &Qwen3VlPrecomputedVision,
        drop_prefix: usize,
        apply_final_norm: bool,
    ) -> Result<MxArray> {
        let (hidden, _) = self.encode_multimodal_with_vision_and_mask(
            input_ids,
            vision,
            drop_prefix,
            apply_final_norm,
        )?;
        Ok(hidden)
    }

    /// Encode a multimodal prompt with condition images, returning BOTH hidden states and
    /// post-`drop_prefix` `<|image_pad|>` mask.
    pub fn encode_multimodal_and_mask(
        &self,
        input_ids: &[u32],
        images: &[DynamicImage],
        drop_prefix: usize,
        apply_final_norm: bool,
    ) -> Result<(MxArray, Vec<bool>)> {
        if images.is_empty() {
            let hidden = self.encode_text(input_ids, drop_prefix, apply_final_norm)?;
            return Ok((hidden, vec![false; input_ids.len() - drop_prefix]));
        }
        let vision = self.encode_vision_images(images)?;
        self.encode_multimodal_with_vision_and_mask(
            input_ids,
            &vision,
            drop_prefix,
            apply_final_norm,
        )
    }

    /// Encode a multimodal prompt with condition images, returning
    /// `[1, expanded_len - drop_prefix, hidden_size]` (`BFloat16`).
    pub fn encode_multimodal(
        &self,
        input_ids: &[u32],
        images: &[DynamicImage],
        drop_prefix: usize,
        apply_final_norm: bool,
    ) -> Result<MxArray> {
        let (hidden, _) =
            self.encode_multimodal_and_mask(input_ids, images, drop_prefix, apply_final_norm)?;
        Ok(hidden)
    }
}
