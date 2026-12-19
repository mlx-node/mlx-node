//! Pixtral vision preprocessing (matching `mistral-common` / OpenCV `INTER_AREA`),
//! 30-layer ViT encoder with 2D interleaved RoPE, channel-major `PatchMerger`,
//! `VisionLanguageAdapter`, and multimodal `[IMG]` embedding merge.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use image::{DynamicImage, GenericImageView};
use napi::{Error, Result};

use crate::array::attention::scaled_dot_product_attention;
use crate::array::{DType, MxArray};
use crate::kernels::nemochonk as nc_kernels;
use crate::nn::{Activations, normalization::rms_norm_scaled};

use super::config::VisionEncoderConfig;
use super::weights::NemoChonkVisionWeights;

/// CLIP normalization mean/std used by `mistral-common`.
pub const MISTRAL_IMAGE_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
#[allow(clippy::excessive_precision)]
pub const MISTRAL_IMAGE_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Decode raw image bytes (PNG/JPEG/WebP/etc.) and preprocess into `[1, 3, H, W]` Float32
/// matching `mistral_common.tokens.tokenizers.image.ImageEncoder`, returning
/// `(pixel_tensor, width_tokens, height_tokens)`.
pub fn preprocess_mistral_image(
    bytes: &[u8],
    cfg: &VisionEncoderConfig,
) -> Result<(MxArray, usize, usize)> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| Error::from_reason(format!("Failed to decode image bytes: {e}")))?;
    preprocess_mistral_dynamic_image(&img, cfg)
}

/// Preprocess an already-decoded [`DynamicImage`] into `[1, 3, H, W]` Float32
/// plus `(width_tokens, height_tokens)`.
pub fn preprocess_mistral_dynamic_image(
    img: &DynamicImage,
    cfg: &VisionEncoderConfig,
) -> Result<(MxArray, usize, usize)> {
    let (src_w_u32, src_h_u32) = img.dimensions();
    let (width_tokens, height_tokens) = cfg.image_grid_size(src_w_u32, src_h_u32)?;
    let stride = cfg.patch_size * cfg.spatial_merge_size;
    let dst_w = width_tokens * stride;
    let dst_h = height_tokens * stride;
    let src_w = src_w_u32 as usize;
    let src_h = src_h_u32 as usize;

    // 1. Convert to RGB compositing alpha over solid white (255, 255, 255).
    let rgb_f32 = convert_to_rgb_white_bg_f32(img);

    // 2. Resize with exact area-averaging downscale / bilinear upscale in F32 [0, 255].
    let resized = resize_rgb_f32(&rgb_f32, src_w, src_h, dst_w, dst_h);

    // 3. Rescale `/ 255.0`, CLIP normalize, and transpose HWC -> CHW [1, 3, dst_h, dst_w].
    let hw = dst_h * dst_w;
    let mut chw = vec![0.0f32; 3 * hw];
    for y in 0..dst_h {
        for x in 0..dst_w {
            let src_off = (y * dst_w + x) * 3;
            let pix = y * dst_w + x;
            for c in 0..3 {
                let v = resized[src_off + c] / 255.0;
                chw[c * hw + pix] = (v - MISTRAL_IMAGE_MEAN[c]) / MISTRAL_IMAGE_STD[c];
            }
        }
    }

    let tensor = MxArray::from_float32(&chw, &[1, 3, dst_h as i64, dst_w as i64])?;
    Ok((tensor, width_tokens, height_tokens))
}

fn convert_to_rgb_white_bg_f32(img: &DynamicImage) -> Vec<f32> {
    if let DynamicImage::ImageRgb8(rgb) = img {
        return rgb.as_raw().iter().map(|&b| f32::from(b)).collect();
    }
    let rgba = img.to_rgba8();
    let raw = rgba.as_raw();
    let mut out = Vec::with_capacity((raw.len() / 4) * 3);
    for px in raw.as_chunks::<4>().0 {
        let a = u32::from(px[3]);
        if a == 255 {
            out.push(f32::from(px[0]));
            out.push(f32::from(px[1]));
            out.push(f32::from(px[2]));
        } else if a == 0 {
            out.push(255.0);
            out.push(255.0);
            out.push(255.0);
        } else {
            let inv_a = 255 - a;
            for &ch in &px[..3] {
                let blended = (u32::from(ch) * a + 255 * inv_a + 127) / 255;
                out.push(blended as f32);
            }
        }
    }
    out
}

fn resize_rgb_f32(src: &[f32], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> Vec<f32> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }

    // Horizontal pass: [src_h, src_w, 3] -> [src_h, dst_w, 3]
    let tmp = if src_w == dst_w {
        src.to_vec()
    } else {
        let mut h_out = vec![0.0f32; src_h * dst_w * 3];
        if dst_w < src_w {
            let scale = src_w as f64 / dst_w as f64;
            let inv_scale = 1.0 / scale;
            for dx in 0..dst_w {
                let s0 = dx as f64 * scale;
                let s1 = (dx + 1) as f64 * scale;
                let i_start = s0.floor() as usize;
                let i_end = (s1.ceil() as usize).min(src_w);
                for y in 0..src_h {
                    let row_src = y * src_w * 3;
                    let dst_off = (y * dst_w + dx) * 3;
                    let mut acc = [0.0f64; 3];
                    for sx in i_start..i_end {
                        let w = (s1.min((sx + 1) as f64) - s0.max(sx as f64)).max(0.0);
                        let p = row_src + sx * 3;
                        acc[0] += f64::from(src[p]) * w;
                        acc[1] += f64::from(src[p + 1]) * w;
                        acc[2] += f64::from(src[p + 2]) * w;
                    }
                    h_out[dst_off] = (acc[0] * inv_scale) as f32;
                    h_out[dst_off + 1] = (acc[1] * inv_scale) as f32;
                    h_out[dst_off + 2] = (acc[2] * inv_scale) as f32;
                }
            }
        } else {
            let scale = src_w as f64 / dst_w as f64;
            for dx in 0..dst_w {
                let fx = ((dx as f64 + 0.5) * scale - 0.5).clamp(0.0, (src_w - 1) as f64);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(src_w - 1);
                let t = (fx - x0 as f64) as f32;
                let one_minus_t = 1.0 - t;
                for y in 0..src_h {
                    let p0 = (y * src_w + x0) * 3;
                    let p1 = (y * src_w + x1) * 3;
                    let dst_off = (y * dst_w + dx) * 3;
                    for c in 0..3 {
                        h_out[dst_off + c] = src[p0 + c] * one_minus_t + src[p1 + c] * t;
                    }
                }
            }
        }
        h_out
    };

    if src_h == dst_h {
        return tmp;
    }

    // Vertical pass: [src_h, dst_w, 3] -> [dst_h, dst_w, 3]
    let mut out = vec![0.0f32; dst_h * dst_w * 3];
    let row_elems = dst_w * 3;
    if dst_h < src_h {
        let scale = src_h as f64 / dst_h as f64;
        let inv_scale = 1.0 / scale;
        for dy in 0..dst_h {
            let s0 = dy as f64 * scale;
            let s1 = (dy + 1) as f64 * scale;
            let j_start = s0.floor() as usize;
            let j_end = (s1.ceil() as usize).min(src_h);
            let dst_row = dy * row_elems;
            let mut acc = vec![0.0f64; row_elems];
            for sy in j_start..j_end {
                let w = (s1.min((sy + 1) as f64) - s0.max(sy as f64)).max(0.0);
                let src_row = &tmp[sy * row_elems..(sy + 1) * row_elems];
                for (a, &v) in acc.iter_mut().zip(src_row.iter()) {
                    *a += f64::from(v) * w;
                }
            }
            for (d, &a) in out[dst_row..dst_row + row_elems].iter_mut().zip(acc.iter()) {
                *d = (a * inv_scale) as f32;
            }
        }
    } else {
        let scale = src_h as f64 / dst_h as f64;
        for dy in 0..dst_h {
            let fy = ((dy as f64 + 0.5) * scale - 0.5).clamp(0.0, (src_h - 1) as f64);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(src_h - 1);
            let t = (fy - y0 as f64) as f32;
            let one_minus_t = 1.0 - t;
            let r0 = &tmp[y0 * row_elems..(y0 + 1) * row_elems];
            let r1 = &tmp[y1 * row_elems..(y1 + 1) * row_elems];
            let dst_row = &mut out[dy * row_elems..(dy + 1) * row_elems];
            for i in 0..row_elems {
                dst_row[i] = r0[i] * one_minus_t + r1[i] * t;
            }
        }
    }
    out
}

/// Encode a batch of preprocessed images (`[1, 3, H, W]` or `[3, H, W]` Float32/BFloat16)
/// through Pixtral ViT + channel-major `PatchMerger` + `VisionLanguageAdapter`,
/// returning one `[num_merged_tokens, dim_text]` BFloat16 tensor per image.
pub fn encode_images(
    weights: &NemoChonkVisionWeights,
    vcfg: &VisionEncoderConfig,
    text_norm_eps: f32,
    images: &[MxArray],
) -> Result<Vec<MxArray>> {
    let mut outputs = Vec::with_capacity(images.len());
    for img in images {
        outputs.push(encode_single_image(weights, vcfg, text_norm_eps, img)?);
    }
    Ok(outputs)
}

fn encode_single_image(
    weights: &NemoChonkVisionWeights,
    vcfg: &VisionEncoderConfig,
    text_norm_eps: f32,
    img: &MxArray,
) -> Result<MxArray> {
    let shape = img.shape()?;
    let (chw, c, h_px, w_px) = match shape.as_ref() {
        [1, c, h, w] => (
            img.squeeze(Some(&[0]))?,
            *c as usize,
            *h as usize,
            *w as usize,
        ),
        [c, h, w] => (img.clone(), *c as usize, *h as usize, *w as usize),
        other => {
            return Err(Error::from_reason(format!(
                "encode_images: expected [1, C, H, W] or [C, H, W], got {other:?}"
            )));
        }
    };
    if c != vcfg.num_channels {
        return Err(Error::from_reason(format!(
            "encode_images: expected {} channels, got {c}",
            vcfg.num_channels
        )));
    }
    let p = vcfg.patch_size;
    let merge = vcfg.spatial_merge_size;
    let stride = p * merge;
    if p == 0 || merge == 0 || !h_px.is_multiple_of(stride) || !w_px.is_multiple_of(stride) {
        return Err(Error::from_reason(format!(
            "encode_images: image ({h_px}x{w_px}) must be divisible by patch_size*spatial_merge_size ({stride})"
        )));
    }

    let hp = h_px / p;
    let wp = w_px / p;
    let n_patches = hp * wp;
    let dv = vcfg.hidden_size as i64;
    let n_heads = vcfg.num_attention_heads as i64;
    let hd = vcfg.head_dim() as i64;
    let half_hd = hd / 2;

    // 1. Patch convolution: [C, H_px, W_px] -> [H_px, W_px, C] -> [Hp, P, Wp, P, C]
    //    -> [Hp, Wp, P, P, C] -> [N, P*P*C] @ patch_conv_w_flat^T -> [N, D_v] BF16.
    let nhwc = chw.astype(DType::Float32)?.transpose(Some(&[1, 2, 0]))?;
    let patches = nhwc
        .reshape(&[hp as i64, p as i64, wp as i64, p as i64, c as i64])?
        .transpose(Some(&[0, 2, 1, 3, 4]))?
        .reshape(&[n_patches as i64, (p * p * c) as i64])?;
    let w_conv_t = weights
        .patch_conv_w_flat
        .astype(DType::Float32)?
        .transpose(None)?;
    let mut x = patches.matmul(&w_conv_t)?.astype(DType::BFloat16)?;

    // 2. Pre-norm (`ln_pre`, eps=1e-5).
    x = rms_norm_scaled(&x, &weights.ln_pre_w, 1e-5)?;

    // 3. Precompute 2D interleaved RoPE cos/sin [N, 1, hd/2] in F32.
    let (cos_a, sin_a) = build_pixtral_2d_rope(hp, wp, hd as usize, vcfg.rope_theta)?;
    let scale = (hd as f64).sqrt().recip();

    // 4. Pixtral ViT transformer layers (bidirectional SDPA per image).
    let iv = vcfg.intermediate_size as i64;
    let n_i64 = n_patches as i64;
    for layer in &weights.layers {
        let xn = rms_norm_scaled(&x, &layer.attention_norm_w, 1e-5)?;
        let qkv = nc_kernels::bf16_linear(&xn, &layer.wqkv, 0.0)?; // [N, 3 * D_v]
        let q_raw = qkv
            .slice(&[0, 0], &[n_i64, dv])?
            .reshape(&[n_i64, n_heads, hd])?;
        let k_raw = qkv
            .slice(&[0, dv], &[n_i64, 2 * dv])?
            .reshape(&[n_i64, n_heads, hd])?;
        let v_raw = qkv
            .slice(&[0, 2 * dv], &[n_i64, 3 * dv])?
            .reshape(&[n_i64, n_heads, hd])?;

        let q_rot = apply_2d_interleaved_rope(&q_raw, &cos_a, &sin_a, n_i64, n_heads, half_hd)?;
        let k_rot = apply_2d_interleaved_rope(&k_raw, &cos_a, &sin_a, n_i64, n_heads, half_hd)?;

        // [1, H, N, hd] for fast SDPA (bidirectional -> mask=None).
        let q_sdpa = q_rot.transpose(Some(&[1, 0, 2]))?.expand_dims(0)?;
        let k_sdpa = k_rot.transpose(Some(&[1, 0, 2]))?.expand_dims(0)?;
        let v_sdpa = v_raw.transpose(Some(&[1, 0, 2]))?.expand_dims(0)?;
        let attn = scaled_dot_product_attention(&q_sdpa, &k_sdpa, &v_sdpa, scale, None)?
            .squeeze(Some(&[0]))?
            .transpose(Some(&[1, 0, 2]))?
            .reshape(&[n_i64, dv])?;

        let attn_out = nc_kernels::bf16_linear(&attn, &layer.wo, 0.0)?;
        let h = x.add(&attn_out)?;

        let fn_in = rms_norm_scaled(&h, &layer.ffn_norm_w, 1e-5)?;
        let g13 = nc_kernels::bf16_linear(&fn_in, &layer.w13, 0.0)?; // [N, 2 * I_v]
        let w1_out = g13.slice(&[0, 0], &[n_i64, iv])?;
        let w3_out = g13.slice(&[0, iv], &[n_i64, 2 * iv])?;
        let act = Activations::swiglu_compiled(&w1_out, &w3_out)?;
        let ffn = nc_kernels::bf16_linear(&act, &layer.w2, 0.0)?;
        x = h.add(&ffn)?;
    }

    // 5. Optional pre-projector RMSNorm (`eps = text_norm_eps`).
    if let Some(ref pre_w) = weights.pre_mm_projector_norm_w {
        x = rms_norm_scaled(&x, pre_w, text_norm_eps)?;
    }

    // 6. Channel-major `PatchMerger`: matches `F.unfold([1, D, Hp, Wp], merge, merge)`:
    //    `[Hp, Wp, D]` -> `[Hp/m, m, Wp/m, m, D]` -> transpose `(0, 2, 4, 1, 3)`
    //    -> `[Hp/m * Wp/m, D * m * m]` -> linear `patch_merger_w`.
    let m = merge as i64;
    let hm = (hp as i64) / m;
    let wm = (wp as i64) / m;
    let unfolded = x
        .reshape(&[hm, m, wm, m, dv])?
        .transpose(Some(&[0, 2, 4, 1, 3]))?
        .reshape(&[hm * wm, dv * m * m])?;
    let merged = nc_kernels::bf16_linear(&unfolded, &weights.patch_merger_w, 0.0)?;

    // 7. Vision-language adapter: `w_in` -> `GELU(tanh)` -> `w_out`.
    let mut a1 = nc_kernels::bf16_linear(&merged, &weights.adapter_w_in, 0.0)?;
    if let Some(ref b) = weights.adapter_w_in_b {
        a1 = a1.add(b)?;
    }
    let a1_act = if vcfg.projector_gelu_tanh_approximate {
        Activations::gelu(&a1)?
    } else {
        Activations::gelu_exact(&a1)?
    };
    let mut out = nc_kernels::bf16_linear(&a1_act, &weights.adapter_w_out, 0.0)?;
    if let Some(ref b) = weights.adapter_w_out_b {
        out = out.add(b)?;
    }
    Ok(out)
}

fn build_pixtral_2d_rope(
    hp: usize,
    wp: usize,
    hd: usize,
    rope_theta: f64,
) -> Result<(MxArray, MxArray)> {
    let half = hd / 2;
    let qtr = half / 2;
    let freqs: Vec<f64> = (0..half)
        .map(|i| 1.0 / rope_theta.powf((2 * i) as f64 / hd as f64))
        .collect();
    let n = hp * wp;
    let mut cos_vals = Vec::with_capacity(n * half);
    let mut sin_vals = Vec::with_capacity(n * half);
    for r in 0..hp {
        let rf = r as f64;
        for c in 0..wp {
            let cf = c as f64;
            for i in 0..qtr {
                let angle = rf * freqs[2 * i];
                cos_vals.push(angle.cos() as f32);
                sin_vals.push(angle.sin() as f32);
            }
            for i in 0..qtr {
                let angle = cf * freqs[2 * i + 1];
                cos_vals.push(angle.cos() as f32);
                sin_vals.push(angle.sin() as f32);
            }
        }
    }
    let shape = [n as i64, 1, half as i64];
    Ok((
        MxArray::from_float32(&cos_vals, &shape)?,
        MxArray::from_float32(&sin_vals, &shape)?,
    ))
}

fn apply_2d_interleaved_rope(
    t: &MxArray,
    cos_a: &MxArray,
    sin_a: &MxArray,
    n: i64,
    n_heads: i64,
    half_hd: i64,
) -> Result<MxArray> {
    let tf = t
        .astype(DType::Float32)?
        .reshape(&[n, n_heads, half_hd, 2])?;
    let t0 = tf
        .slice(&[0, 0, 0, 0], &[n, n_heads, half_hd, 1])?
        .squeeze(Some(&[3]))?;
    let t1 = tf
        .slice(&[0, 0, 0, 1], &[n, n_heads, half_hd, 2])?
        .squeeze(Some(&[3]))?;
    let o0 = t0.mul(cos_a)?.sub(&t1.mul(sin_a)?)?.expand_dims(-1)?;
    let o1 = t0.mul(sin_a)?.add(&t1.mul(cos_a)?)?.expand_dims(-1)?;
    MxArray::concatenate(&o0, &o1, -1)?
        .reshape(&[n, n_heads, half_hd * 2])?
        .astype(DType::BFloat16)
}

/// Overwrite `[IMG]` (`image_token_id`) positions in `text_embeds [T, D]` with the
/// concatenated rows of `vision_embeds`, with zero CPU sync.
pub fn merge_image_embeddings(
    token_ids: &[u32],
    text_embeds: &MxArray,
    vision_embeds: &[MxArray],
    image_token_id: u32,
) -> Result<MxArray> {
    if vision_embeds.is_empty() {
        return Ok(text_embeds.clone());
    }
    let t = token_ids.len();
    let vis_refs: Vec<&MxArray> = vision_embeds.iter().collect();
    let all_vis = if vis_refs.len() == 1 {
        vision_embeds[0].clone()
    } else {
        MxArray::concatenate_many(vis_refs, Some(0))?
    };
    let total_vis = all_vis.shape_at(0)? as usize;

    let mut is_img = vec![false; t];
    let mut vis_idx = vec![0i32; t];
    let mut cursor = 0usize;
    for (i, &tok) in token_ids.iter().enumerate() {
        if tok == image_token_id {
            is_img[i] = true;
            vis_idx[i] = i32::try_from(cursor).map_err(|_| {
                Error::from_reason("merge_image_embeddings: vision token count overflows i32")
            })?;
            cursor += 1;
        }
    }
    if cursor != total_vis {
        return Err(Error::from_reason(format!(
            "merge_image_embeddings: found {cursor} [IMG] tokens (id={image_token_id}) in prompt, \
             but vision encoder produced {total_vis} embeddings"
        )));
    }
    if cursor == 0 {
        return Ok(text_embeds.clone());
    }

    let idx_arr = MxArray::from_int32(&vis_idx, &[t as i64])?;
    let gathered_vis = all_vis.take(&idx_arr, 0)?;
    let mask = MxArray::from_bool(&is_img, &[t as i64, 1])?;
    let vis_matched = if gathered_vis.dtype()? == text_embeds.dtype()? {
        gathered_vis
    } else {
        gathered_vis.astype(text_embeds.dtype()?)?
    };
    mask.where_(&vis_matched, text_embeds)
}
