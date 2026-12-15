//! Slim reusable `Qwen2.5-VL-7B` encoder (no KV-cache, no generation loop, no `lm_head`).
//!
//! Supports:
//! - Text-only encoding (`encode_text`, e.g. Qwen-Image-2512 with `drop_prefix = 34`)
//! - Multimodal image + text encoding (`encode_multimodal`, e.g. Qwen-Image-Edit-2511
//!   with `drop_prefix = 64`, 3D M-RoPE `mrope_section = [16, 24, 24]`)

use image::DynamicImage;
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
    let head_dim_i64 = head_dim as i64;

    let inv_freq_data: Vec<f32> = (0..half_dim)
        .map(|i| {
            let exp = (2 * i) as f64 / (head_dim as f64);
            (1.0 / rope_theta.powf(exp)) as f32
        })
        .collect();
    let inv_freq = MxArray::from_float32(&inv_freq_data, &[1, 1, half_dim_i64, 1])?;
    let inv_freq_b = MxArray::broadcast_to(&inv_freq, &[3, b, half_dim_i64, 1])?;

    let pos_f32 = position_ids
        .reshape(&[3, b, 1, s])?
        .astype(DType::Float32)?;

    // [3, B, half_dim, S] -> [3, B, S, half_dim]
    let freqs = inv_freq_b
        .matmul(&pos_f32)?
        .transpose(Some(&[0, 1, 3, 2]))?;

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
    let emb = MxArray::concatenate(&merged, &merged, -1)?;

    let mut cos = emb.cos()?.reshape(&[b, 1, s, head_dim_i64])?;
    let mut sin = emb.sin()?.reshape(&[b, 1, s, head_dim_i64])?;

    if target_dtype != DType::Float32 {
        cos = cos.astype(target_dtype)?;
        sin = sin.astype(target_dtype)?;
    }
    Ok((cos, sin))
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

    pub fn forward(&self, x: &MxArray, cos: &MxArray, sin: &MxArray) -> Result<MxArray> {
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
                (q, k, v)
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
                (q, k, v)
            }
        };

        let (q, k) = apply_rotary_pos_emb(&q, &k, cos, sin)?;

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
    ) -> Result<(MxArray, MxArray)> {
        let attn_out = self.self_attn.forward(normed_input, cos, sin)?;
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
        let (hidden_states, mlp_out) = self.forward_pre_normed(hidden_states, &normed, cos, sin)?;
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
        let (cos, sin) = compute_mrope_cos_sin(
            position_ids,
            self.config.head_dim,
            self.config.rope_theta,
            self.config.mrope_section,
            compute_dtype,
        )?;

        let out = if let Some((first, rest)) = self.layers.split_first() {
            let normed = first.input_layernorm.forward(inputs_embeds)?;
            let (mut hidden, mut mlp_out) =
                first.forward_pre_normed(inputs_embeds, &normed, &cos, &sin)?;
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
                let (next_h, next_mlp) = layer.forward_pre_normed(&h, &n, &cos, &sin)?;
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
    pub fn encode_vision_images(&self, images: &[DynamicImage]) -> Result<PrecomputedVision> {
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
        MxArray::eval_arrays_with_context(&[&image_embeds], "qwen2_5_vl vision encode")?;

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
}
