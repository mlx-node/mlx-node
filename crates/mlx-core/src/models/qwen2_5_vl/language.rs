//! Slim reusable `Qwen2.5-VL-7B` encoder (no KV-cache, no generation loop, no `lm_head`).
//!
//! Supports:
//! - Text-only encoding (`encode_text`, e.g. Qwen-Image-2512 with `drop_prefix = 34`)
//! - Multimodal image + text encoding (`encode_multimodal`, e.g. Qwen-Image-Edit-2511
//!   with `drop_prefix = 64`, 3D M-RoPE `mrope_section = [16, 24, 24]`)

use image::DynamicImage;
use mlx_sys as sys;
use napi::bindgen_prelude::*;

use crate::array::{
    DType, MxArray, scaled_dot_product_attention, scaled_dot_product_attention_causal,
};
use crate::models::quantized_linear::LinearProj;
use crate::nn::{Activations, Embedding, RMSNorm};
use crate::vision::rope_vision::rotate_half;

use super::config::Qwen2_5VlConfig;
use super::processing::{
    compute_mrope_position_ids, expand_image_tokens, preprocess_condition_image,
};
use super::vision::Qwen2_5VlVisionModel;

/// Compute half-dim FP32 M-RoPE `(cos, sin)` of shape `[B, S, head_dim / 2]` by stitching
/// per-axis frequencies `[t: 0..s0, h: s0..s0+s1, w: s0+s1..half_dim]`.
fn compute_mrope_cos_sin_half_f32(
    position_ids: &MxArray,
    head_dim: usize,
    rope_theta: f64,
    mrope_section: [usize; 3],
) -> Result<(MxArray, MxArray)> {
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(Error::new(
            Status::InvalidArg,
            format!("compute_mrope_cos_sin: head_dim ({head_dim}) must be a positive even integer"),
        ));
    }
    let half_dim = head_dim / 2;
    let section_sum = mrope_section[0] + mrope_section[1] + mrope_section[2];
    if section_sum != half_dim {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "compute_mrope_cos_sin: mrope_section {mrope_section:?} sums to {section_sum}, expected head_dim/2 ({half_dim})"
            ),
        ));
    }

    let pos_shape = position_ids.shape()?;
    if pos_shape.len() != 3 || pos_shape[0] != 3 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "compute_mrope_cos_sin: position_ids must have shape [3, B, S], got {:?}",
                pos_shape.as_ref()
            ),
        ));
    }
    let b = pos_shape[1];
    let s = pos_shape[2];
    let half_dim_i64 = half_dim as i64;

    let inv_freq_data: Vec<f32> = (0..half_dim)
        .map(|i| {
            let exp = (2 * i) as f64 / (head_dim as f64);
            (1.0 / rope_theta.powf(exp)) as f32
        })
        .collect();
    // Use elementwise broadcast multiply rather than a K=1 `matmul` so Apple M5
    // Metal NAX (which computes FP32 matmul via TF32 10-bit mantissas) does not
    // truncate RoPE phase angles before `cos`/`sin`.
    let inv_freq = MxArray::from_float32(&inv_freq_data, &[1, 1, 1, half_dim_i64])?;
    let pos_f32 = position_ids
        .reshape(&[3, b, s, 1])?
        .astype(DType::Float32)?;

    // [3, B, S, half_dim]
    let freqs = pos_f32.mul(&inv_freq)?;

    let s0 = mrope_section[0] as i64;
    let s1 = mrope_section[1] as i64;

    let f_t = freqs
        .slice_axis(0, 0, 1)?
        .reshape(&[b, s, half_dim_i64])?
        .slice_axis(2, 0, s0)?;
    let f_h = freqs
        .slice_axis(0, 1, 2)?
        .reshape(&[b, s, half_dim_i64])?
        .slice_axis(2, s0, s0 + s1)?;
    let f_w = freqs
        .slice_axis(0, 2, 3)?
        .reshape(&[b, s, half_dim_i64])?
        .slice_axis(2, s0 + s1, half_dim_i64)?;

    let merged = MxArray::concatenate_many(vec![&f_t, &f_h, &f_w], Some(-1))?;
    Ok((merged.cos()?, merged.sin()?))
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

/// Compute mirrored contiguous M-RoPE `(cos, sin)` of shape `[B, 1, S, head_dim]`
/// in `target_dtype`, matching `Qwen2_5_VLRotaryEmbedding` +
/// `apply_multimodal_rotary_pos_emb` with `mrope_section = [16, 24, 24]`.
///
/// Half-dim frequencies (`[3, B, S, head_dim/2]`, computed in FP32) are stitched
/// from `[t: 0..s0, h: s0..s0+s1, w: s0+s1..half_dim]`, doubled to `[B, S, head_dim]`
/// (`[merged, merged]`), and passed through `cos`/`sin` before casting to `target_dtype`.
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

/// Q/K/V projection for a Qwen2.5-VL language layer: either a single row-merged
/// `[q_dim + k_dim + v_dim, hidden_size]` projection (1 GEMM) or 3 separate projections
/// when their quantization modes differ.
#[allow(clippy::large_enum_variant)]
pub enum LmQkvProj {
    Fused(LinearProj),
    Split {
        q: LinearProj,
        k: LinearProj,
        v: LinearProj,
    },
}

/// Grouped-query causal self-attention for a Qwen2.5-VL language layer (with Q/K/V bias).
pub struct Qwen2_5VlAttention {
    pub qkv: LmQkvProj,
    pub o_proj: LinearProj,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub scale: f64,
}

impl Qwen2_5VlAttention {
    pub fn new(
        q_proj: LinearProj,
        k_proj: LinearProj,
        v_proj: LinearProj,
        o_proj: LinearProj,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        Self {
            qkv: LmQkvProj::Split {
                q: q_proj,
                k: k_proj,
                v: v_proj,
            },
            o_proj,
            num_heads,
            num_kv_heads,
            head_dim,
            scale: 1.0 / (head_dim as f64).sqrt(),
        }
    }

    pub fn new_fused(
        qkv_proj: LinearProj,
        o_proj: LinearProj,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        Self {
            qkv: LmQkvProj::Fused(qkv_proj),
            o_proj,
            num_heads,
            num_kv_heads,
            head_dim,
            scale: 1.0 / (head_dim as f64).sqrt(),
        }
    }

    /// Try AOT Metal fused GQA LM QKV split + split-half FP32 M-RoPE + BHSD transpose:
    /// `[B, L, (Hq + 2*Hkv)*D] -> (q [B, Hq, L, D], k [B, Hkv, L, D], v [B, Hkv, L, D])`.
    fn try_metal_lm_qkv_mrope_split(
        &self,
        combined: &MxArray,
        cos_f32_3d: &MxArray,
        sin_f32_3d: &MxArray,
    ) -> Result<Option<(MxArray, MxArray, MxArray)>> {
        if !crate::accelerator::metal_ops_available() {
            return Ok(None);
        }
        let (Ok(h_q), Ok(h_kv), Ok(head_dim)) = (
            i32::try_from(self.num_heads),
            i32::try_from(self.num_kv_heads),
            i32::try_from(self.head_dim),
        ) else {
            return Ok(None);
        };
        let mut out_q = std::ptr::null_mut();
        let mut out_k = std::ptr::null_mut();
        let mut out_v = std::ptr::null_mut();
        // SAFETY: live `MxArray` handles and writable output slots; C++ validates all contracts.
        let ok = unsafe {
            sys::mlx_qwen_image_lm_qkv_mrope_split(
                combined.as_raw_ptr().cast_const(),
                cos_f32_3d.as_raw_ptr().cast_const(),
                sin_f32_3d.as_raw_ptr().cast_const(),
                h_q,
                h_kv,
                head_dim,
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
        let q = MxArray::from_handle(out_q, "qwen_image_lm_qkv_mrope_split:q")?;
        let k = MxArray::from_handle(out_k, "qwen_image_lm_qkv_mrope_split:k")?;
        let v = MxArray::from_handle(out_v, "qwen_image_lm_qkv_mrope_split:v")?;
        Ok(Some((q, k, v)))
    }

    /// Forward pass accepting an optional precomputed 3D FP32 `(cos, sin)` (`[B or 1, L, D/2 or D]`)
    /// so 28-layer encoder passes share one FP32 M-RoPE table with zero per-layer casts/squeezes.
    pub(crate) fn forward_with_mrope_f32(
        &self,
        x: &MxArray,
        cos: &MxArray,
        sin: &MxArray,
        cos_sin_f32_3d: Option<(&MxArray, &MxArray)>,
    ) -> Result<MxArray> {
        let b = x.shape_at(0)?;
        let s = x.shape_at(1)?;
        let n_heads = self.num_heads as i64;
        let n_kv_heads = self.num_kv_heads as i64;
        let head_dim = self.head_dim as i64;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;

        let (q, k, v) = match &self.qkv {
            LmQkvProj::Fused(qkv_proj) => {
                let combined = qkv_proj.forward(x)?;
                let metal_qkv = if crate::accelerator::metal_ops_available() {
                    if let Some((c32, s32)) = cos_sin_f32_3d {
                        self.try_metal_lm_qkv_mrope_split(&combined, c32, s32)?
                    } else if cos.dtype()? == combined.dtype()?
                        && sin.dtype()? == combined.dtype()?
                    {
                        let c_ndim = cos.ndim()?;
                        let s_ndim = sin.ndim()?;
                        let cos_3d_owned;
                        let sin_3d_owned;
                        let pair_3d = if c_ndim == 4
                            && s_ndim == 4
                            && cos.shape_at(1)? == 1
                            && sin.shape_at(1)? == 1
                        {
                            cos_3d_owned = cos.squeeze(Some(&[1]))?;
                            sin_3d_owned = sin.squeeze(Some(&[1]))?;
                            Some((&cos_3d_owned, &sin_3d_owned))
                        } else if c_ndim == 3
                            && s_ndim == 3
                            && cos.shape_at(0)? == 1
                            && sin.shape_at(0)? == 1
                        {
                            Some((cos, sin))
                        } else {
                            None
                        };
                        if let Some((c3, s3)) = pair_3d {
                            let c_f32_owned;
                            let s_f32_owned;
                            let c_f32 = if c3.dtype()? == DType::Float32 {
                                c3
                            } else {
                                c_f32_owned = c3.astype(DType::Float32)?;
                                &c_f32_owned
                            };
                            let s_f32 = if s3.dtype()? == DType::Float32 {
                                s3
                            } else {
                                s_f32_owned = s3.astype(DType::Float32)?;
                                &s_f32_owned
                            };
                            self.try_metal_lm_qkv_mrope_split(&combined, c_f32, s_f32)?
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };

                if let Some((q, k, v)) = metal_qkv {
                    (q, k, v)
                } else {
                    let parts = combined.split_sections(&[q_dim, q_dim + kv_dim], -1)?;
                    let q = parts[0]
                        .reshape(&[b, s, n_heads, head_dim])?
                        .transpose(Some(&[0, 2, 1, 3]))?;
                    let k = parts[1]
                        .reshape(&[b, s, n_kv_heads, head_dim])?
                        .transpose(Some(&[0, 2, 1, 3]))?;
                    let v = parts[2]
                        .reshape(&[b, s, n_kv_heads, head_dim])?
                        .transpose(Some(&[0, 2, 1, 3]))?;
                    let (q, k) = apply_rotary_pos_emb(&q, &k, cos, sin)?;
                    (q, k, v)
                }
            }
            LmQkvProj::Split { q, k, v } => {
                let q = q
                    .forward(x)?
                    .reshape(&[b, s, n_heads, head_dim])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let k = k
                    .forward(x)?
                    .reshape(&[b, s, n_kv_heads, head_dim])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let v = v
                    .forward(x)?
                    .reshape(&[b, s, n_kv_heads, head_dim])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let (q, k) = apply_rotary_pos_emb(&q, &k, cos, sin)?;
                (q, k, v)
            }
        };

        let attended = if s > 1 {
            scaled_dot_product_attention_causal(&q, &k, &v, self.scale)?
        } else {
            scaled_dot_product_attention(&q, &k, &v, self.scale, None)?
        };

        let out = attended
            .transpose(Some(&[0, 2, 1, 3]))?
            .reshape(&[b, s, q_dim])?;

        self.o_proj.forward(&out)
    }

    pub fn forward(&self, x: &MxArray, cos: &MxArray, sin: &MxArray) -> Result<MxArray> {
        self.forward_with_mrope_f32(x, cos, sin, None)
    }
}

/// Gate + Up projection for a Qwen2.5-VL language MLP: either row-merged
/// `[2 * intermediate_size, hidden_size]` (paired with `swiglu_from_stacked`)
/// or split `gate` / `up` (paired with `swiglu_compiled`) when quant modes differ.
pub enum LmGateUpProj {
    Fused(LinearProj),
    Split { gate: LinearProj, up: LinearProj },
}

/// SwiGLU feed-forward network for a Qwen2.5-VL language layer (no biases).
pub struct Qwen2_5VlMlp {
    pub gate_up: LmGateUpProj,
    pub down_proj: LinearProj,
}

impl Qwen2_5VlMlp {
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

    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let act = match &self.gate_up {
            LmGateUpProj::Fused(gate_up) => {
                let stacked = gate_up.forward(x)?;
                Activations::swiglu_from_stacked(&stacked)?
            }
            LmGateUpProj::Split { gate, up } => {
                let g = gate.forward(x)?;
                let u = up.forward(x)?;
                Activations::swiglu_compiled(&g, &u)?
            }
        };
        self.down_proj.forward(&act)
    }
}

/// Single Qwen2.5-VL transformer encoder layer.
pub struct Qwen2_5VlLayer {
    pub input_layernorm: RMSNorm,
    pub self_attn: Qwen2_5VlAttention,
    pub post_attention_layernorm: RMSNorm,
    pub mlp: Qwen2_5VlMlp,
}

impl Qwen2_5VlLayer {
    /// Execute a layer whose `input_layernorm(hidden_states)` was already computed
    /// (e.g. via the previous layer's fused `forward_residual_add`), returning
    /// `(hidden_after_attn, mlp_out)` so the caller can fuse the residual add with
    /// the next layer's `input_layernorm` or the final `RMSNorm`.
    pub(crate) fn forward_pre_normed(
        &self,
        hidden_states: &MxArray,
        normed_input: &MxArray,
        cos: &MxArray,
        sin: &MxArray,
        cos_sin_f32_3d: Option<(&MxArray, &MxArray)>,
    ) -> Result<(MxArray, MxArray)> {
        let attn_out =
            self.self_attn
                .forward_with_mrope_f32(normed_input, cos, sin, cos_sin_f32_3d)?;
        let (hidden_states, normed) = match self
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
        let mlp_out = self.mlp.forward(&normed)?;
        Ok((hidden_states, mlp_out))
    }

    pub fn forward(
        &self,
        hidden_states: &MxArray,
        cos: &MxArray,
        sin: &MxArray,
    ) -> Result<MxArray> {
        let normed = self.input_layernorm.forward(hidden_states)?;
        let (hidden_states, mlp_out) =
            self.forward_pre_normed(hidden_states, &normed, cos, sin, None)?;
        hidden_states.add(&mlp_out)
    }
}

/// Precomputed vision tower output reusable across multiple prompts
/// (e.g. positive + negative Edit CFG passes over the same reference images).
pub struct PrecomputedVision {
    pub image_embeds: MxArray,
    pub image_grids: Vec<[i32; 3]>,
}

/// Slim reusable `Qwen2.5-VL-7B` text + optional vision encoder.
///
/// Produces final-norm hidden states `[1, S - drop_prefix, hidden_size]` (`BFloat16`)
/// for conditioning diffusion models (`Qwen-Image-2512` and `Qwen-Image-Edit-2511`).
pub struct Qwen2_5VlEncoder {
    pub(crate) config: Qwen2_5VlConfig,
    pub(crate) embed_tokens: Embedding,
    pub(crate) layers: Vec<Qwen2_5VlLayer>,
    pub(crate) norm: RMSNorm,
    pub(crate) vision: Option<Qwen2_5VlVisionModel>,
}

impl Qwen2_5VlEncoder {
    pub fn new(
        config: Qwen2_5VlConfig,
        embed_tokens: Embedding,
        layers: Vec<Qwen2_5VlLayer>,
        norm: RMSNorm,
        vision: Option<Qwen2_5VlVisionModel>,
    ) -> Self {
        Self {
            config,
            embed_tokens,
            layers,
            norm,
            vision,
        }
    }

    pub fn config(&self) -> &Qwen2_5VlConfig {
        &self.config
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn vision(&self) -> Option<&Qwen2_5VlVisionModel> {
        self.vision.as_ref()
    }

    /// Look up token embeddings for `[1, S]` IDs and guarantee `BFloat16` output.
    fn embed_ids(&self, input_ids: &[u32]) -> Result<MxArray> {
        let vocab_size = self.config.vocab_size as u32;
        let mut ids_i32 = Vec::with_capacity(input_ids.len());
        for &tok in input_ids {
            if tok >= vocab_size {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("Qwen2.5-VL token ID {tok} out of range for vocab_size {vocab_size}"),
                ));
            }
            ids_i32.push(tok as i32);
        }
        let ids_arr = MxArray::from_int32(&ids_i32, &[1, input_ids.len() as i64])?;
        let embeds = self.embed_tokens.forward(&ids_arr)?;
        if embeds.dtype()? == DType::BFloat16 {
            Ok(embeds)
        } else {
            embeds.astype(DType::BFloat16)
        }
    }

    /// Run pre-built embeddings `[1, S, hidden_size]` and 3D `position_ids` `[3, 1, S]`
    /// through all transformer layers and the final `RMSNorm`.
    pub fn forward_embeds(
        &self,
        inputs_embeds: &MxArray,
        position_ids: &MxArray,
    ) -> Result<MxArray> {
        let compute_dtype = inputs_embeds.dtype()?;
        let (cos_half_f32, sin_half_f32) = compute_mrope_cos_sin_half_f32(
            position_ids,
            self.config.head_dim,
            self.config.rope_theta,
            self.config.mrope_section,
        )?;
        // Lazy mirrored full-dim tables for Split QKV / non-Metal fallback (never evaluated
        // on Metal when all layers execute `mlx_qwen_image_lm_qkv_mrope_split`).
        let (cos, sin) = expand_mrope_half_to_full(&cos_half_f32, &sin_half_f32, compute_dtype)?;
        let mrope_f32 = Some((&cos_half_f32, &sin_half_f32));

        let out = if let Some((first, rest)) = self.layers.split_first() {
            let normed = first.input_layernorm.forward(inputs_embeds)?;
            let (mut hidden, mut mlp_out) =
                first.forward_pre_normed(inputs_embeds, &normed, &cos, &sin, mrope_f32)?;
            for layer in rest {
                let (h, n) = match layer
                    .input_layernorm
                    .forward_residual_add(&hidden, &mlp_out)
                {
                    Some(pair) => pair,
                    None => {
                        let h = hidden.add(&mlp_out)?;
                        let n = layer.input_layernorm.forward(&h)?;
                        (h, n)
                    }
                };
                let (next_h, next_mlp) = layer.forward_pre_normed(&h, &n, &cos, &sin, mrope_f32)?;
                hidden = next_h;
                mlp_out = next_mlp;
            }
            match self.norm.forward_residual_add(&hidden, &mlp_out) {
                Some((_, normed_out)) => normed_out,
                None => {
                    let h = hidden.add(&mlp_out)?;
                    self.norm.forward(&h)?
                }
            }
        } else {
            self.norm.forward(inputs_embeds)?
        };
        if out.dtype()? == DType::BFloat16 {
            Ok(out)
        } else {
            out.astype(DType::BFloat16)
        }
    }

    /// Encode a text-only prompt (`input_ids`) with 1D positions `[0..S]` across all
    /// 3 M-RoPE axes, returning `[1, S - drop_prefix, hidden_size]` (`BFloat16`).
    ///
    /// For `Qwen-Image-2512`, pass `drop_prefix = 34`.
    pub fn encode_text(&self, input_ids: &[u32], drop_prefix: usize) -> Result<MxArray> {
        let seq_len = input_ids.len();
        if seq_len == 0 {
            return Err(Error::new(
                Status::InvalidArg,
                "Qwen2_5VlEncoder::encode_text: input_ids cannot be empty",
            ));
        }
        if drop_prefix >= seq_len {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "Qwen2_5VlEncoder::encode_text: drop_prefix ({drop_prefix}) must be < seq_len ({seq_len})"
                ),
            ));
        }

        let inputs_embeds = self.embed_ids(input_ids)?;
        let pos: Vec<i32> = (0..seq_len as i32).collect();
        let mut flat = Vec::with_capacity(3 * seq_len);
        flat.extend_from_slice(&pos);
        flat.extend_from_slice(&pos);
        flat.extend_from_slice(&pos);
        let position_ids = MxArray::from_int32(&flat, &[3, 1, seq_len as i64])?;

        let hidden = self.forward_embeds(&inputs_embeds, &position_ids)?;
        if drop_prefix > 0 {
            hidden.slice_axis(1, drop_prefix as i64, seq_len as i64)
        } else {
            Ok(hidden)
        }
    }

    /// Preprocess and encode one or more condition images through the vision tower once,
    /// returning [`PrecomputedVision`] that can be reused across positive and negative
    /// prompts in [`Self::encode_multimodal_with_vision`].
    ///
    /// Evaluates synchronously and verifies stream completion so standalone callers never
    /// observe unwritten embeddings after a GPU execution failure.
    pub fn encode_vision_images(&self, images: &[DynamicImage]) -> Result<PrecomputedVision> {
        let vision = self.encode_vision_images_impl(images, false)?;
        if !vision.image_grids.is_empty() {
            crate::array::memory::synchronize_checked("qwen2_5_vl vision encode")?;
        }
        Ok(vision)
    }

    /// Internal async variant for callers (e.g. `QwenImagePipeline::edit`) that immediately
    /// build the LM graph on the same stream and perform checked synchronization before
    /// returning to the caller.
    pub(crate) fn encode_vision_images_async(
        &self,
        images: &[DynamicImage],
    ) -> Result<PrecomputedVision> {
        self.encode_vision_images_impl(images, true)
    }

    fn encode_vision_images_impl(
        &self,
        images: &[DynamicImage],
        async_eval: bool,
    ) -> Result<PrecomputedVision> {
        if images.is_empty() {
            let empty =
                MxArray::zeros(&[0, self.config.hidden_size as i64], Some(DType::BFloat16))?;
            return Ok(PrecomputedVision {
                image_embeds: empty,
                image_grids: Vec::new(),
            });
        }

        let vision = self.vision.as_ref().ok_or_else(|| {
            Error::from_reason(
                "Qwen2_5VlEncoder::encode_vision_images requires a loaded vision tower (mmproj GGUF)",
            )
        })?;

        // 1. Preprocess all condition images and concatenate patch tensors.
        let mut pixel_batches = Vec::with_capacity(images.len());
        let mut image_grids = Vec::with_capacity(images.len());
        for img in images {
            let processed = preprocess_condition_image(img, &self.config.vision_config)?;
            pixel_batches.push(processed.pixel_values);
            image_grids.push(processed.grid_thw);
        }
        let pixel_values = if pixel_batches.len() == 1 {
            pixel_batches.remove(0)
        } else {
            let refs: Vec<&MxArray> = pixel_batches.iter().collect();
            MxArray::concatenate_many(refs, Some(0))?
        };

        // 2. Run vision encoder -> [total_merged_tokens, hidden_size] (BF16).
        let image_embeds = vision.forward(&pixel_values, &image_grids)?;
        let image_embeds = if image_embeds.dtype()? == DType::BFloat16 {
            image_embeds
        } else {
            image_embeds.astype(DType::BFloat16)?
        };
        if async_eval {
            MxArray::async_eval_arrays_with_context(&[&image_embeds], "qwen2_5_vl vision encode")?;
        } else {
            MxArray::eval_arrays_with_context(&[&image_embeds], "qwen2_5_vl vision encode")?;
        }

        Ok(PrecomputedVision {
            image_embeds,
            image_grids,
        })
    }

    /// Encode a multimodal prompt using precomputed vision embeddings from
    /// [`Self::encode_vision_images`], returning
    /// `[1, expanded_len - drop_prefix, hidden_size]` (`BFloat16`).
    ///
    /// When `vision.image_grids` is empty, delegates to [`Self::encode_text`].
    pub fn encode_multimodal_with_vision(
        &self,
        input_ids: &[u32],
        vision: &PrecomputedVision,
        drop_prefix: usize,
    ) -> Result<MxArray> {
        if vision.image_grids.is_empty() {
            return self.encode_text(input_ids, drop_prefix);
        }

        let merge_size = self.config.vision_config.spatial_merge_size as i32;
        if merge_size <= 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "Qwen2_5VlEncoder::encode_multimodal_with_vision: invalid spatial_merge_size ({merge_size})"
                ),
            ));
        }

        let mut total_merged_tokens = 0usize;
        for &[t, h, w] in &vision.image_grids {
            if t <= 0 || h <= 0 || w <= 0 || h % merge_size != 0 || w % merge_size != 0 {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "Qwen2_5VlEncoder::encode_multimodal_with_vision: invalid image grid [{t}, {h}, {w}] for merge_size ({merge_size})"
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
                    "Qwen2_5VlEncoder::encode_multimodal_with_vision: image_embeds shape {:?} does not match expected [{total_merged_tokens}, {hidden_size_i64}]",
                    emb_shape.as_ref()
                ),
            ));
        }

        let image_embeds = if vision.image_embeds.dtype()? == DType::BFloat16 {
            vision.image_embeds.clone()
        } else {
            vision.image_embeds.astype(DType::BFloat16)?
        };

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
                    "Qwen2_5VlEncoder::encode_multimodal_with_vision: drop_prefix ({drop_prefix}) must be < expanded seq_len ({seq_len})"
                ),
            ));
        }

        // 2. Embed text tokens and scatter vision embeddings into <|image_pad|> positions.
        let text_embeds = self.embed_ids(&expanded_ids)?;
        let image_token_id = self.config.image_token_id;
        let mut mask_bool = Vec::with_capacity(seq_len);
        let mut feat_idx = Vec::with_capacity(seq_len);
        let mut next_img_feat = 0usize;
        for &tok in &expanded_ids {
            if tok == image_token_id {
                mask_bool.push(true);
                feat_idx.push(next_img_feat as i32);
                next_img_feat += 1;
            } else {
                mask_bool.push(false);
                feat_idx.push(0);
            }
        }
        if next_img_feat != total_merged_tokens {
            return Err(Error::from_reason(format!(
                "Qwen2_5VlEncoder::encode_multimodal_with_vision: expanded <|image_pad|> count ({next_img_feat}) != vision token count ({total_merged_tokens})"
            )));
        }

        let seq_len_i64 = seq_len as i64;
        let idx_arr = MxArray::from_int32(&feat_idx, &[seq_len_i64])?;
        let gathered_vision =
            image_embeds
                .take(&idx_arr, 0)?
                .reshape(&[1, seq_len_i64, hidden_size_i64])?;

        let mask_arr = MxArray::from_bool(&mask_bool, &[1, seq_len_i64, 1])?;
        let mask_b = MxArray::broadcast_to(&mask_arr, &[1, seq_len_i64, hidden_size_i64])?;
        let inputs_embeds = mask_b.where_(&gathered_vision, &text_embeds)?;

        // 3. Compute 3D M-RoPE position_ids [3, 1, seq_len] and run transformer layers + norm.
        let position_ids = compute_mrope_position_ids(
            &expanded_ids,
            &vision.image_grids,
            self.config.vision_start_token_id,
            self.config.image_token_id,
            merge_size,
        )?;
        let hidden = self.forward_embeds(&inputs_embeds, &position_ids)?;

        if drop_prefix > 0 {
            hidden.slice_axis(1, drop_prefix as i64, seq_len_i64)
        } else {
            Ok(hidden)
        }
    }

    /// Encode a multimodal prompt with one or more condition images, returning
    /// `[1, expanded_len - drop_prefix, hidden_size]` (`BFloat16`).
    ///
    /// For `Qwen-Image-Edit-2511`, pass `drop_prefix = 64`.
    /// When `images` is empty, delegates to [`Self::encode_text`].
    pub fn encode_multimodal(
        &self,
        input_ids: &[u32],
        images: &[DynamicImage],
        drop_prefix: usize,
    ) -> Result<MxArray> {
        if images.is_empty() {
            return self.encode_text(input_ids, drop_prefix);
        }
        let vision = self.encode_vision_images(images)?;
        self.encode_multimodal_with_vision(input_ids, &vision, drop_prefix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mirrored_mrope_sections_and_symmetry() {
        // Construct distinct (t, h, w) positions for seq_len = 2:
        //   token 0: (t=2, h=5, w=9)
        //   token 1: (t=3, h=7, w=11)
        let pos_data = [
            2i32, 3, // t
            5, 7, // h
            9, 11, // w
        ];
        let pos_ids = MxArray::from_int32(&pos_data, &[3, 1, 2]).unwrap();
        let head_dim = 128usize;
        let theta = 1_000_000.0f64;
        let sections = [16usize, 24, 24];

        let (cos, sin) =
            compute_mrope_cos_sin(&pos_ids, head_dim, theta, sections, DType::Float32).unwrap();
        assert_eq!(cos.shape().unwrap().as_ref(), &[1, 1, 2, 128]);
        assert_eq!(sin.shape().unwrap().as_ref(), &[1, 1, 2, 128]);

        let cos_v = cos.to_float32().unwrap();
        let sin_v = sin.to_float32().unwrap();

        let expected_axis_pos = [[2.0f64, 5.0, 9.0], [3.0, 7.0, 11.0]];
        for (tok, axis_pos) in expected_axis_pos.iter().enumerate() {
            let base = tok * head_dim;
            for i in 0..64 {
                let axis = if i < 16 {
                    0
                } else if i < 40 {
                    1
                } else {
                    2
                };
                let inv_freq = 1.0 / theta.powf((2 * i) as f64 / head_dim as f64);
                let angle = axis_pos[axis] * inv_freq;
                let exp_c = angle.cos() as f32;
                let exp_s = angle.sin() as f32;

                // First half [0..64]
                assert!(
                    (cos_v[base + i] - exp_c).abs() < 1e-5,
                    "cos mismatch at tok={tok} dim={i}: got {}, expected {exp_c}",
                    cos_v[base + i]
                );
                assert!(
                    (sin_v[base + i] - exp_s).abs() < 1e-5,
                    "sin mismatch at tok={tok} dim={i}: got {}, expected {exp_s}",
                    sin_v[base + i]
                );
                // Mirrored second half [64..128] must match first half identically.
                assert_eq!(cos_v[base + i], cos_v[base + 64 + i]);
                assert_eq!(sin_v[base + i], sin_v[base + 64 + i]);
            }
        }
    }

    #[test]
    fn test_mirrored_mrope_1d_matches_standard_rope() {
        // When t == h == w == [0, 1, 2, 3], mirrored M-RoPE reduces to exact 1D RoPE.
        let pos_data = [0i32, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
        let pos_ids = MxArray::from_int32(&pos_data, &[3, 1, 4]).unwrap();
        let (cos, sin) =
            compute_mrope_cos_sin(&pos_ids, 128, 1_000_000.0, [16, 24, 24], DType::Float32)
                .unwrap();
        let cos_v = cos.to_float32().unwrap();
        let sin_v = sin.to_float32().unwrap();

        // Position 0 must have cos = 1, sin = 0 everywhere.
        for d in 0..128 {
            assert!((cos_v[d] - 1.0).abs() < 1e-6);
            assert!(sin_v[d].abs() < 1e-6);
        }
        // Check orthogonality: cos^2 + sin^2 == 1 everywhere.
        for idx in 0..(4 * 128) {
            let norm_sq = cos_v[idx] * cos_v[idx] + sin_v[idx] * sin_v[idx];
            assert!((norm_sq - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn test_fused_lm_qkv_mrope_split_matches_split_attention() {
        use crate::nn::Linear;

        let hidden = 64i64;
        let num_heads = 4usize;
        let num_kv_heads = 2usize;
        let head_dim = 128usize;
        let q_dim = (num_heads * head_dim) as i64;
        let kv_dim = (num_kv_heads * head_dim) as i64;
        let seq_len = 5i64;

        let make_mat = |rows: i64, cols: i64, seed: f32, dtype: DType| {
            let vals: Vec<f32> = (0..(rows * cols) as usize)
                .map(|i| ((i as f32 * 0.031 + seed).sin()) * 0.08)
                .collect();
            let arr = MxArray::from_float32(&vals, &[rows, cols]).unwrap();
            if dtype == DType::Float32 {
                arr
            } else {
                arr.astype(dtype).unwrap()
            }
        };
        let make_bias = |rows: i64, seed: f32, dtype: DType| {
            let vals: Vec<f32> = (0..rows as usize)
                .map(|i| ((i as f32 * 0.13 + seed).cos()) * 0.02)
                .collect();
            let arr = MxArray::from_float32(&vals, &[rows]).unwrap();
            if dtype == DType::Float32 {
                arr
            } else {
                arr.astype(dtype).unwrap()
            }
        };

        let pos_data = [
            0i32, 1, 2, 5, 6, // t
            0, 1, 3, 5, 7, // h
            0, 2, 4, 6, 8, // w
        ];
        let pos_ids = MxArray::from_int32(&pos_data, &[3, 1, seq_len]).unwrap();

        for dtype in [DType::Float32, DType::BFloat16] {
            let tol = if dtype == DType::Float32 { 1e-4 } else { 2e-2 };
            let wq = make_mat(q_dim, hidden, 0.1, dtype);
            let wk = make_mat(kv_dim, hidden, 0.2, dtype);
            let wv = make_mat(kv_dim, hidden, 0.3, dtype);
            let bq = make_bias(q_dim, 0.4, dtype);
            let bk = make_bias(kv_dim, 0.5, dtype);
            let bv = make_bias(kv_dim, 0.6, dtype);
            let wo = make_mat(hidden, q_dim, 0.7, dtype);

            let wqkv = MxArray::concatenate_many(vec![&wq, &wk, &wv], Some(0)).unwrap();
            let bqkv = MxArray::concatenate_many(vec![&bq, &bk, &bv], Some(0)).unwrap();

            let attn_split = Qwen2_5VlAttention::new(
                LinearProj::Standard(Linear::from_weights(&wq, Some(&bq)).unwrap()),
                LinearProj::Standard(Linear::from_weights(&wk, Some(&bk)).unwrap()),
                LinearProj::Standard(Linear::from_weights(&wv, Some(&bv)).unwrap()),
                LinearProj::Standard(Linear::from_weights(&wo, None).unwrap()),
                num_heads,
                num_kv_heads,
                head_dim,
            );
            let attn_fused = Qwen2_5VlAttention::new_fused(
                LinearProj::Standard(Linear::from_weights(&wqkv, Some(&bqkv)).unwrap()),
                LinearProj::Standard(Linear::from_weights(&wo, None).unwrap()),
                num_heads,
                num_kv_heads,
                head_dim,
            );

            let mut x = MxArray::from_float32(
                &(0..(seq_len * hidden) as usize)
                    .map(|i| ((i as f32 * 0.19).sin()) * 0.5)
                    .collect::<Vec<_>>(),
                &[1, seq_len, hidden],
            )
            .unwrap();
            if dtype != DType::Float32 {
                x = x.astype(dtype).unwrap();
            }

            let (cos_half_f32, sin_half_f32) =
                compute_mrope_cos_sin_half_f32(&pos_ids, head_dim, 1_000_000.0, [16, 24, 24])
                    .unwrap();
            let (cos_full, sin_full) =
                expand_mrope_half_to_full(&cos_half_f32, &sin_half_f32, dtype).unwrap();

            let expected = attn_split
                .forward(&x, &cos_full, &sin_full)
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let got_public = attn_fused
                .forward(&x, &cos_full, &sin_full)
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let got_pre = attn_fused
                .forward_with_mrope_f32(
                    &x,
                    &cos_full,
                    &sin_full,
                    Some((&cos_half_f32, &sin_half_f32)),
                )
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();

            for (label, got) in [("public", got_public), ("precomputed_f32", got_pre)] {
                assert_eq!(expected.len(), got.len());
                let max_diff = expected
                    .iter()
                    .zip(got.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_diff <= tol,
                    "fused LM QKV M-RoPE ({label}, dtype={dtype:?}) mismatch: max_diff={max_diff} > {tol}"
                );
            }
        }
    }

    #[test]
    fn test_non_mirrored_full_width_mrope_matches_portable_vectorized_and_scalar() {
        use crate::nn::Linear;

        let batch = 2i64;
        let seq_len = 5i64;
        let hidden = 32i64;
        let num_heads = 4usize;
        let num_kv_heads = 2usize;

        let make_mat = |rows: i64, cols: i64, seed: f32, dtype: DType| {
            let vals: Vec<f32> = (0..(rows * cols) as usize)
                .map(|i| ((i as f32 * 0.031 + seed).sin()) * 0.08)
                .collect();
            let arr = MxArray::from_float32(&vals, &[rows, cols]).unwrap();
            if dtype == DType::Float32 {
                arr
            } else {
                arr.astype(dtype).unwrap()
            }
        };
        let make_bias = |rows: i64, seed: f32, dtype: DType| {
            let vals: Vec<f32> = (0..rows as usize)
                .map(|i| ((i as f32 * 0.13 + seed).cos()) * 0.02)
                .collect();
            let arr = MxArray::from_float32(&vals, &[rows]).unwrap();
            if dtype == DType::Float32 {
                arr
            } else {
                arr.astype(dtype).unwrap()
            }
        };
        let max_abs_diff = |a: &MxArray, b: &MxArray| -> f32 {
            let va = a.astype(DType::Float32).unwrap().to_float32_vec().unwrap();
            let vb = b.astype(DType::Float32).unwrap().to_float32_vec().unwrap();
            assert_eq!(va.len(), vb.len());
            va.iter()
                .zip(vb.iter())
                .map(|(x, y)| {
                    assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
                    (x - y).abs()
                })
                .fold(0.0_f32, f32::max)
        };

        // Exercise both the vectorized float4 path (D=128 -> half_d=64 % 4 == 0) and
        // the scalar fallback path (D=10 -> half_d=5 % 4 != 0).
        for head_dim in [128usize, 10usize] {
            let half_dim = head_dim / 2;
            let q_dim = (num_heads * head_dim) as i64;
            let kv_dim = (num_kv_heads * head_dim) as i64;

            // Explicitly non-mirrored full-width [B, S, head_dim] cos/sin table where
            // first half [0..D/2] and second half [D/2..D] carry independent angles.
            let mut cos_vals = vec![0.0_f32; (batch * seq_len) as usize * head_dim];
            let mut sin_vals = vec![0.0_f32; (batch * seq_len) as usize * head_dim];
            for b in 0..batch as usize {
                for s in 0..seq_len as usize {
                    let row = (b * seq_len as usize + s) * head_dim;
                    for d in 0..half_dim {
                        let angle_lo = ((b * 7 + s * 3 + d) as f32) * 0.13 + 0.25;
                        let angle_hi = ((b * 11 + s * 5 + d) as f32) * 0.29 + 1.45;
                        cos_vals[row + d] = angle_lo.cos();
                        sin_vals[row + d] = angle_lo.sin();
                        cos_vals[row + half_dim + d] = angle_hi.cos();
                        sin_vals[row + half_dim + d] = angle_hi.sin();
                    }
                }
            }
            assert!(
                (cos_vals[0] - cos_vals[half_dim]).abs() > 0.2
                    && (sin_vals[0] - sin_vals[half_dim]).abs() > 0.2,
                "test table must be non-mirrored across halves"
            );

            let cos_f32_3d =
                MxArray::from_float32(&cos_vals, &[batch, seq_len, head_dim as i64]).unwrap();
            let sin_f32_3d =
                MxArray::from_float32(&sin_vals, &[batch, seq_len, head_dim as i64]).unwrap();
            let cos_f32_4d = cos_f32_3d
                .reshape(&[batch, 1, seq_len, head_dim as i64])
                .unwrap();
            let sin_f32_4d = sin_f32_3d
                .reshape(&[batch, 1, seq_len, head_dim as i64])
                .unwrap();

            for dtype in [DType::Float32, DType::BFloat16] {
                let tol = if dtype == DType::Float32 { 1e-4 } else { 2e-2 };
                let wq = make_mat(q_dim, hidden, 0.11, dtype);
                let wk = make_mat(kv_dim, hidden, 0.22, dtype);
                let wv = make_mat(kv_dim, hidden, 0.33, dtype);
                let bq = make_bias(q_dim, 0.44, dtype);
                let bk = make_bias(kv_dim, 0.55, dtype);
                let bv = make_bias(kv_dim, 0.66, dtype);
                let wo = make_mat(hidden, q_dim, 0.77, dtype);

                let wqkv = MxArray::concatenate_many(vec![&wq, &wk, &wv], Some(0)).unwrap();
                let bqkv = MxArray::concatenate_many(vec![&bq, &bk, &bv], Some(0)).unwrap();

                let attn_split = Qwen2_5VlAttention::new(
                    LinearProj::Standard(Linear::from_weights(&wq, Some(&bq)).unwrap()),
                    LinearProj::Standard(Linear::from_weights(&wk, Some(&bk)).unwrap()),
                    LinearProj::Standard(Linear::from_weights(&wv, Some(&bv)).unwrap()),
                    LinearProj::Standard(Linear::from_weights(&wo, None).unwrap()),
                    num_heads,
                    num_kv_heads,
                    head_dim,
                );
                let qkv_lin = Linear::from_weights(&wqkv, Some(&bqkv)).unwrap();
                let mut x = MxArray::from_float32(
                    &(0..(batch * seq_len * hidden) as usize)
                        .map(|i| ((i as f32 * 0.17).sin()) * 0.5)
                        .collect::<Vec<_>>(),
                    &[batch, seq_len, hidden],
                )
                .unwrap();
                if dtype != DType::Float32 {
                    x = x.astype(dtype).unwrap();
                }
                let combined = qkv_lin.forward(&x).unwrap();

                let attn_fused = Qwen2_5VlAttention::new_fused(
                    LinearProj::Standard(qkv_lin),
                    LinearProj::Standard(Linear::from_weights(&wo, None).unwrap()),
                    num_heads,
                    num_kv_heads,
                    head_dim,
                );

                // 1. Direct kernel check against portable `q * cos + rotate_half(q) * sin`.
                if crate::accelerator::metal_ops_available() {
                    let (q_m, k_m, v_m) = attn_fused
                        .try_metal_lm_qkv_mrope_split(&combined, &cos_f32_3d, &sin_f32_3d)
                        .unwrap()
                        .expect("Metal lm_qkv_mrope_split must accept full-width [B, S, D] table");
                    let parts = combined
                        .split_sections(&[q_dim, q_dim + kv_dim], -1)
                        .unwrap();
                    let q_raw = parts[0]
                        .reshape(&[batch, seq_len, num_heads as i64, head_dim as i64])
                        .unwrap()
                        .transpose(Some(&[0, 2, 1, 3]))
                        .unwrap();
                    let k_raw = parts[1]
                        .reshape(&[batch, seq_len, num_kv_heads as i64, head_dim as i64])
                        .unwrap()
                        .transpose(Some(&[0, 2, 1, 3]))
                        .unwrap();
                    let v_ref = parts[2]
                        .reshape(&[batch, seq_len, num_kv_heads as i64, head_dim as i64])
                        .unwrap()
                        .transpose(Some(&[0, 2, 1, 3]))
                        .unwrap();
                    let (q_ref, k_ref) = apply_rotary_pos_emb(
                        &q_raw.astype(DType::Float32).unwrap(),
                        &k_raw.astype(DType::Float32).unwrap(),
                        &cos_f32_4d,
                        &sin_f32_4d,
                    )
                    .unwrap();
                    let dq = max_abs_diff(&q_m, &q_ref);
                    let dk = max_abs_diff(&k_m, &k_ref);
                    let dv = max_abs_diff(&v_m, &v_ref);
                    assert!(
                        dq <= tol && dk <= tol && dv <= tol,
                        "non-mirrored lm_qkv_mrope_split direct mismatch (D={head_dim}, dtype={dtype:?}): dq={dq}, dk={dk}, dv={dv}"
                    );
                }

                // 2. Full `Qwen2_5VlAttention::forward` and `forward_with_mrope_f32` parity.
                let (cos_4d, sin_4d) = if dtype == DType::Float32 {
                    (cos_f32_4d.clone(), sin_f32_4d.clone())
                } else {
                    (
                        cos_f32_4d.astype(dtype).unwrap(),
                        sin_f32_4d.astype(dtype).unwrap(),
                    )
                };
                let expected = attn_split.forward(&x, &cos_4d, &sin_4d).unwrap();
                let got_public = attn_fused.forward(&x, &cos_4d, &sin_4d).unwrap();
                let got_pre = attn_fused
                    .forward_with_mrope_f32(&x, &cos_4d, &sin_4d, Some((&cos_f32_3d, &sin_f32_3d)))
                    .unwrap();
                for (label, got) in [("public", &got_public), ("precomputed_f32", &got_pre)] {
                    let diff = max_abs_diff(&expected, got);
                    assert!(
                        diff <= tol,
                        "non-mirrored attention forward mismatch ({label}, D={head_dim}, dtype={dtype:?}): diff={diff} > {tol}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_public_attention_bf16_qkv_fp32_rope_preserves_fp32_dtype_and_values() {
        use crate::nn::Linear;

        let batch = 2i64;
        let seq_len = 5i64;
        let hidden = 32i64;
        let num_heads = 4usize;
        let num_kv_heads = 2usize;
        let head_dim = 128usize;
        let q_dim = (num_heads * head_dim) as i64;
        let kv_dim = (num_kv_heads * head_dim) as i64;

        let make_bf16_mat = |rows: i64, cols: i64, seed: f32| {
            let vals: Vec<f32> = (0..(rows * cols) as usize)
                .map(|i| ((i as f32 * 0.037 + seed).sin()) * 0.09)
                .collect();
            MxArray::from_float32(&vals, &[rows, cols])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap()
        };
        let make_bf16_bias = |rows: i64, seed: f32| {
            let vals: Vec<f32> = (0..rows as usize)
                .map(|i| ((i as f32 * 0.11 + seed).cos()) * 0.02)
                .collect();
            MxArray::from_float32(&vals, &[rows])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap()
        };

        let wq = make_bf16_mat(q_dim, hidden, 0.1);
        let wk = make_bf16_mat(kv_dim, hidden, 0.2);
        let wv = make_bf16_mat(kv_dim, hidden, 0.3);
        let bq = make_bf16_bias(q_dim, 0.4);
        let bk = make_bf16_bias(kv_dim, 0.5);
        let bv = make_bf16_bias(kv_dim, 0.6);
        let wo = make_bf16_mat(hidden, q_dim, 0.7);

        let wqkv = MxArray::concatenate_many(vec![&wq, &wk, &wv], Some(0)).unwrap();
        let bqkv = MxArray::concatenate_many(vec![&bq, &bk, &bv], Some(0)).unwrap();

        let qkv_lin = Linear::from_weights(&wqkv, Some(&bqkv)).unwrap();
        let o_lin_ref = Linear::from_weights(&wo, None).unwrap();

        let x = MxArray::from_float32(
            &(0..(batch * seq_len * hidden) as usize)
                .map(|i| ((i as f32 * 0.17).sin()) * 0.5)
                .collect::<Vec<_>>(),
            &[batch, seq_len, hidden],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

        let mut pos_data = Vec::with_capacity((3 * batch * seq_len) as usize);
        for axis in 0..3 {
            for b in 0..batch {
                for s in 0..seq_len {
                    pos_data.push((b * 7 + s * (axis + 1)) as i32);
                }
            }
        }
        let pos_ids = MxArray::from_int32(&pos_data, &[3, batch, seq_len]).unwrap();
        let (cos_f32_4d, sin_f32_4d) = compute_mrope_cos_sin(
            &pos_ids,
            head_dim,
            1_000_000.0,
            [16, 24, 24],
            DType::Float32,
        )
        .unwrap();

        // Exact portable FP32-promoted reference from the same fused BF16 QKV projection.
        let combined = qkv_lin.forward(&x).unwrap();
        let parts = combined
            .split_sections(&[q_dim, q_dim + kv_dim], -1)
            .unwrap();
        let q_raw = parts[0]
            .reshape(&[batch, seq_len, num_heads as i64, head_dim as i64])
            .unwrap()
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap();
        let k_raw = parts[1]
            .reshape(&[batch, seq_len, num_kv_heads as i64, head_dim as i64])
            .unwrap()
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap();
        let v_raw = parts[2]
            .reshape(&[batch, seq_len, num_kv_heads as i64, head_dim as i64])
            .unwrap()
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap();
        let (q_ref, k_ref) =
            apply_rotary_pos_emb(&q_raw, &k_raw, &cos_f32_4d, &sin_f32_4d).unwrap();
        let scale = 1.0 / (head_dim as f64).sqrt();
        let att_ref = scaled_dot_product_attention_causal(&q_ref, &k_ref, &v_raw, scale)
            .unwrap()
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap()
            .reshape(&[batch, seq_len, q_dim])
            .unwrap();
        let ref_out = o_lin_ref.forward(&att_ref).unwrap();

        let attn_split = Qwen2_5VlAttention::new(
            LinearProj::Standard(Linear::from_weights(&wq, Some(&bq)).unwrap()),
            LinearProj::Standard(Linear::from_weights(&wk, Some(&bk)).unwrap()),
            LinearProj::Standard(Linear::from_weights(&wv, Some(&bv)).unwrap()),
            LinearProj::Standard(Linear::from_weights(&wo, None).unwrap()),
            num_heads,
            num_kv_heads,
            head_dim,
        );
        let attn_fused = Qwen2_5VlAttention::new_fused(
            LinearProj::Standard(qkv_lin),
            LinearProj::Standard(Linear::from_weights(&wo, None).unwrap()),
            num_heads,
            num_kv_heads,
            head_dim,
        );

        let split_out = attn_split.forward(&x, &cos_f32_4d, &sin_f32_4d).unwrap();
        let fused_out = attn_fused.forward(&x, &cos_f32_4d, &sin_f32_4d).unwrap();

        assert_eq!(ref_out.dtype().unwrap(), DType::Float32);
        assert_eq!(split_out.dtype().unwrap(), DType::Float32);
        assert_eq!(
            fused_out.dtype().unwrap(),
            DType::Float32,
            "public Qwen2_5VlAttention::forward must preserve FP32 promotion when cos/sin are FP32"
        );

        let ref_v = ref_out.to_float32_vec().unwrap();
        let fused_v = fused_out.to_float32_vec().unwrap();
        let split_v = split_out.to_float32_vec().unwrap();
        assert_eq!(ref_v.len(), fused_v.len());
        let max_diff_ref = ref_v
            .iter()
            .zip(fused_v.iter())
            .map(|(a, b)| {
                assert!(a.is_finite() && b.is_finite(), "non-finite: {a} vs {b}");
                (a - b).abs()
            })
            .fold(0.0_f32, f32::max);
        let max_diff_split = split_v
            .iter()
            .zip(fused_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff_ref <= 1e-5,
            "BF16 QKV + FP32 RoPE portable reference mismatch: max_diff_ref={max_diff_ref}"
        );
        assert!(
            max_diff_split <= 2e-2,
            "BF16 QKV + FP32 RoPE split attention mismatch: max_diff_split={max_diff_split}"
        );
    }

    #[test]
    fn test_public_attention_rank3_per_head_rope_broadcasts_along_heads() {
        use crate::nn::Linear;
        let batch = 2i64;
        let seq_len = 5i64;
        let num_heads = 2usize;
        let num_kv_heads = 2usize;
        let head_dim = 16usize;
        let hidden = (num_heads * head_dim) as i64;
        let q_dim = (num_heads * head_dim) as i64;
        let kv_dim = (num_kv_heads * head_dim) as i64;

        let x = MxArray::random_normal_seeded(
            &[batch, seq_len, hidden],
            0.0,
            0.4,
            Some(DType::Float32),
            941,
        )
        .unwrap();
        let wq =
            MxArray::random_normal_seeded(&[q_dim, hidden], 0.0, 0.25, Some(DType::Float32), 942)
                .unwrap();
        let wk =
            MxArray::random_normal_seeded(&[kv_dim, hidden], 0.0, 0.25, Some(DType::Float32), 943)
                .unwrap();
        let wv =
            MxArray::random_normal_seeded(&[kv_dim, hidden], 0.0, 0.25, Some(DType::Float32), 944)
                .unwrap();
        let bq =
            MxArray::random_normal_seeded(&[q_dim], 0.0, 0.1, Some(DType::Float32), 945).unwrap();
        let bk =
            MxArray::random_normal_seeded(&[kv_dim], 0.0, 0.1, Some(DType::Float32), 946).unwrap();
        let bv =
            MxArray::random_normal_seeded(&[kv_dim], 0.0, 0.1, Some(DType::Float32), 947).unwrap();
        let wo =
            MxArray::random_normal_seeded(&[hidden, q_dim], 0.0, 0.25, Some(DType::Float32), 948)
                .unwrap();

        // Rank-3 [H=2, S, D] with strongly distinct per-head phases: portable MLX
        // broadcasts axis 0 along heads (dim 1 of [B, H, S, D]), NOT along batch.
        let mut cos_data =
            Vec::with_capacity((num_heads as i64 * seq_len * head_dim as i64) as usize);
        let mut sin_data =
            Vec::with_capacity((num_heads as i64 * seq_len * head_dim as i64) as usize);
        for h in 0..num_heads {
            for s in 0..seq_len as usize {
                for d in 0..head_dim {
                    let angle = if h == 0 {
                        0.05 * (s as f32 + 1.0) + 0.01 * (d as f32)
                    } else {
                        1.7 + 0.63 * (s as f32 + 1.0) - 0.19 * (d as f32)
                    };
                    cos_data.push(angle.cos());
                    sin_data.push(angle.sin());
                }
            }
        }
        let cos_3d =
            MxArray::from_float32(&cos_data, &[num_heads as i64, seq_len, head_dim as i64])
                .unwrap();
        let sin_3d =
            MxArray::from_float32(&sin_data, &[num_heads as i64, seq_len, head_dim as i64])
                .unwrap();

        let w_qkv = MxArray::concatenate_many(vec![&wq, &wk, &wv], Some(0)).unwrap();
        let b_qkv = MxArray::concatenate_many(vec![&bq, &bk, &bv], Some(0)).unwrap();
        let attn_split = Qwen2_5VlAttention::new(
            LinearProj::Standard(Linear::from_weights(&wq, Some(&bq)).unwrap()),
            LinearProj::Standard(Linear::from_weights(&wk, Some(&bk)).unwrap()),
            LinearProj::Standard(Linear::from_weights(&wv, Some(&bv)).unwrap()),
            LinearProj::Standard(Linear::from_weights(&wo, None).unwrap()),
            num_heads,
            num_kv_heads,
            head_dim,
        );
        let attn_fused = Qwen2_5VlAttention::new_fused(
            LinearProj::Standard(Linear::from_weights(&w_qkv, Some(&b_qkv)).unwrap()),
            LinearProj::Standard(Linear::from_weights(&wo, None).unwrap()),
            num_heads,
            num_kv_heads,
            head_dim,
        );

        let split_out = attn_split.forward(&x, &cos_3d, &sin_3d).unwrap();
        let fused_out = attn_fused.forward(&x, &cos_3d, &sin_3d).unwrap();
        let split_v = split_out.to_float32_vec().unwrap();
        let fused_v = fused_out.to_float32_vec().unwrap();
        let max_diff = split_v
            .iter()
            .zip(fused_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff <= 1e-4,
            "public rank-3 [H, S, D] RoPE must broadcast along heads, got max_diff={max_diff}"
        );
    }
}
