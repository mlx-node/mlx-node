//! Comprehensive synthetic and real-weight tests for Qwen-Image 2.1:
//! - `rope_21`: 3D single-stream RoPE (T2I, non-square edit, 2 adjacent condition images, symmetry)
//! - `vae_21`: `AutoencoderKLQwenImage21` config, pack/unpack, synthetic 238-key encode/decode
//! - `transformer_21`:
//!   - `QwenImage21TransformerConfig`, sinusoidal timestep embedding, zero-centered `txt_in.text_norm`
//!   - Synthetic T2I & multi-image Edit (2 adjacent condition images!) comparing
//!     `prefill_prefix + forward_step_cached` vs `forward_joint_uncached` in FP32 & BF16,
//!     plus adjacent-image causal isolation, shared `forward_step_cached_emb`, and Fused vs Split QKV
//!   - Synthetic `inner_dim = 4096` Q8_0 NAX (`SplashQ8` + `I8Only` + `swiglu_i8out` + `bhsd_to_i8`)
//!     vs Non-NAX (`SymQ8Simd` + `ln_mod` + `tanh_gated_add_ln_mod`) vs Dense BF16 reference parity
//! - `qwen3_vl`: fused Metal `mlx_qwen_image_21_lm_qk_norm_mrope` vs portable parity
//! - `#[ignore]` real-weight smoke tests for 2.1 RGBA VAE (256×256) and 2.1 Q8_0 DiT (1024×1024 NAX vs Non-NAX)

use std::collections::HashMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::Instant;

use image::codecs::png::PngEncoder;
use image::{ColorType, DynamicImage, ExtendedColorType, ImageEncoder, Rgba, RgbaImage};
use mlx_core::accelerator::{caps, cuda_ops_available, metal_ops_available};
use mlx_core::array::{DType, MxArray, synchronize_and_clear_cache};
use mlx_core::models::quantized_linear::{LinearProj, SplashTiled64Q8Linear};
use mlx_core::models::qwen_image::{
    AutoencoderKLQwenImage21, DiT21Proj, DiT21QkvProj, PREVIEW_LATENT_SIDE_21,
    QWEN_21_SYSTEM_PREFIX, QWEN_21_SYSTEM_PROMPT, QwenImage21EmbedRope, QwenImage21Pipeline,
    QwenImage21TextProjection, QwenImage21Transformer, QwenImage21TransformerBlock,
    QwenImage21TransformerConfig, QwenImage21VaeConfig, QwenImageEditParams,
    QwenImageGenerateParams, QwenImagePipeline, QwenImagePipelineConfig, apply_cfg_21,
    apply_qwen_image_21_rope, build_preview_21, compute_drop_prefix_21, compute_position_ids,
    encode_preview, encode_rgba_or_rgb_png, encode_rgba_png_and_thumbnail, expand_vlm_image_mask,
    format_edit_prompt_21, format_t2i_prompt_21, image_to_vae_21_nhwc,
    is_qwen_image_21_transformer_gguf, is_qwen_image_21_vae_safetensors, pack_latents_21_nhwc,
    preview_latent_dims_21, preview_latent_dims_with_max, sinusoidal_timestep_embedding_21_f32,
    unpack_latents_21_nhwc, vae_21_nhwc_to_png, vae_21_nhwc_to_rgba, validate_edit_params_21,
    validate_generate_params_21, validate_output_dimensions_21,
};
use mlx_core::models::qwen3_vl::{
    Qwen3VlAttention, Qwen3VlEncoder, Qwen3VlVisionConfig, compute_mrope_cos_sin,
    compute_mrope_cos_sin_half_f32, load_vision_from_gguf,
};
use mlx_core::nn::{Linear, RMSNorm};
use mlx_core::tokenizer::load_hf_tokenizer_from_dir;
use mlx_core::utils::safetensors::save_safetensors;

fn to_f32(a: &MxArray) -> Vec<f32> {
    a.astype(DType::Float32).unwrap().to_float32_vec().unwrap()
}

fn max_abs_diff(a: &MxArray, b: &MxArray) -> f32 {
    let va = to_f32(a);
    let vb = to_f32(b);
    assert_eq!(
        va.len(),
        vb.len(),
        "length mismatch: {} vs {}",
        va.len(),
        vb.len()
    );
    va.iter()
        .zip(vb.iter())
        .map(|(&x, &y)| {
            assert!(
                x.is_finite() && y.is_finite(),
                "non-finite value: {x} vs {y}"
            );
            (x - y).abs()
        })
        .fold(0.0_f32, f32::max)
}

fn diff_stats(a: &[f32], b: &[f32]) -> (f32, f32, f64) {
    assert_eq!(a.len(), b.len());
    let mut max_d = 0.0_f32;
    let mut sum_d = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite value: {x} vs {y}"
        );
        let d = (x - y).abs();
        if d > max_d {
            max_d = d;
        }
        sum_d += f64::from(d);
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    let mean_d = (sum_d / a.len().max(1) as f64) as f32;
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    (max_d, mean_d, cos)
}

fn make_f32_mat(rows: i64, cols: i64, seed: f32, scale: f32) -> MxArray {
    let vals: Vec<f32> = (0..(rows * cols) as usize)
        .map(|i| ((i as f32 * 0.037 + seed).sin()) * scale)
        .collect();
    MxArray::from_float32(&vals, &[rows, cols]).unwrap()
}

fn make_f32_vec(len: i64, seed: f32, scale: f32, bias: f32) -> MxArray {
    let vals: Vec<f32> = (0..len as usize)
        .map(|i| bias + ((i as f32 * 0.13 + seed).cos()) * scale)
        .collect();
    MxArray::from_float32(&vals, &[len]).unwrap()
}

fn cast_if_needed(a: MxArray, dtype: DType) -> MxArray {
    if dtype == DType::Float32 {
        a
    } else {
        a.astype(dtype).unwrap()
    }
}

/// Build symmetric Q8_0 `(w_u32 [N, K/4], scales_f16 [N, K/32], w_deq_bf16 [N, K])`
/// where `w_deq = (int(byte) - 128) * half(scale)`.
fn make_sym_q8_weight(
    n: usize,
    k: usize,
    seed: u64,
    scale_range: f32,
) -> (MxArray, MxArray, MxArray) {
    assert_eq!(k % 32, 0);
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut next_u32 = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };

    let groups = k / 32;
    let mut scales_f32 = vec![0.0_f32; n * groups];
    for s in &mut scales_f32 {
        let u = (next_u32() as f32) / (u32::MAX as f32);
        *s = scale_range * (0.2 + 0.8 * u);
    }
    let scales_f16 = MxArray::from_float32(&scales_f32, &[n as i64, groups as i64])
        .unwrap()
        .astype(DType::Float16)
        .unwrap();
    let scales_f16_f32 = to_f32(&scales_f16);

    let mut w_u32 = vec![0u32; n * (k / 4)];
    let mut w_deq = vec![0.0_f32; n * k];
    for row in 0..n {
        for blk in 0..groups {
            let sc = scales_f16_f32[row * groups + blk];
            for u4 in 0..8 {
                let mut packed = 0u32;
                for lane in 0..4 {
                    let q = ((next_u32() % 255) as i32) - 127;
                    let byte = (q + 128) as u8;
                    packed |= (byte as u32) << (lane * 8);
                    w_deq[row * k + blk * 32 + u4 * 4 + lane] = (q as f32) * sc;
                }
                w_u32[row * (k / 4) + blk * 8 + u4] = packed;
            }
        }
    }

    let w_u32_arr = MxArray::from_uint32(&w_u32, &[n as i64, (k / 4) as i64]).unwrap();
    let w_deq_bf16 = MxArray::from_float32(&w_deq, &[n as i64, k as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    (w_u32_arr, scales_f16, w_deq_bf16)
}

// ============================================================================
// 1. `rope_21` Tests
// ============================================================================

#[test]
fn test_rope_21_t2i_edit_adjacent_and_rotation_norm() {
    // Adjacent condition images (2x4) and (4x2) with NO text between them + trailing text + target (2x2)
    let img_shapes = [(2usize, 4usize), (4usize, 2usize), (2usize, 2usize)];
    let img_mask_vlm = [
        false, false, // 2 text tokens -> pos 0, 1
        true, true, // cond 0 (2x4 = 8 tokens): frame=2, pos += max(2,4) = 6
        true, true,  // cond 1 (4x2 = 8 tokens): frame=6, pos += max(4,2) = 10
        false, // 1 text token -> pos 10
        true,  // target (2x2 = 4 tokens): frame=11
    ];
    let expanded = expand_vlm_image_mask(&img_mask_vlm);
    let pos = compute_position_ids(&img_shapes, &expanded).unwrap();
    assert_eq!(pos.len(), 2 + 8 + 8 + 1 + 4);
    assert_eq!(pos[2], [2, -1, -2]);
    assert_eq!(pos[9], [2, 0, 1]);
    assert_eq!(pos[10], [6, -2, -1]);
    assert_eq!(pos[17], [6, 1, 0]);
    assert_eq!(pos[18], [10, 10, 10]);
    assert_eq!(pos[19], [11, -1, -1]);
    assert_eq!(pos[22], [11, 0, 0]);

    let rope = QwenImage21EmbedRope::default();
    let emb = rope.forward(&img_shapes, &img_mask_vlm).unwrap();
    assert_eq!(emb.prefix_len, 19);
    assert_eq!(emb.target_len, 4);
    assert_eq!(emb.prefix_cos.shape().unwrap().as_ref(), &[19, 64]);
    assert_eq!(emb.target_cos.shape().unwrap().as_ref(), &[4, 64]);
    assert_eq!(emb.joint_cos.shape().unwrap().as_ref(), &[23, 64]);

    // Verify interleaved complex rotation preserves L2 norm per head & token.
    let x = MxArray::random_normal_seeded(&[1, 4, 23, 128], 0.0, 1.0, Some(DType::Float32), 77)
        .unwrap();
    let y = apply_qwen_image_21_rope(&x, &emb.joint_cos, &emb.joint_sin).unwrap();
    let xv = to_f32(&x);
    let yv = to_f32(&y);
    for h in 0..4 {
        for s in 0..23 {
            let base = (h * 23 + s) * 128;
            let nx: f64 = xv[base..base + 128]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum();
            let ny: f64 = yv[base..base + 128]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum();
            assert!((nx.sqrt() - ny.sqrt()).abs() < 1e-4);
        }
    }
}

// ============================================================================
// 2. `vae_21` Synthetic Tests
// ============================================================================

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
            seed: 101,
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
        let b =
            MxArray::random_normal_seeded(&[out_c as i64], 0.0, 0.01, Some(self.dtype), self.seed)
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
        self.tensors.insert(
            key.to_string(),
            MxArray::ones(&shape, Some(self.dtype)).unwrap(),
        );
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

#[test]
fn test_vae_21_pack_unpack_and_synthetic_238_keys_encode_decode() {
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

    let mut b = SyntheticVae21Builder::new(DType::BFloat16);
    let z = cfg.z_dim as usize;
    b.add_conv("quant_conv", z * 2, z * 2, 1);
    b.add_conv("post_quant_conv", z, z, 1);

    let enc_dims: Vec<usize> = std::iter::once(cfg.base_dim as usize)
        .chain(cfg.dim_mult.iter().map(|&m| (cfg.base_dim * m) as usize))
        .collect();
    b.add_conv("encoder.conv_in", enc_dims[0], cfg.in_channels as usize, 3);
    for i in 0..cfg.dim_mult.len() {
        let mut cur = enc_dims[i];
        let out_c = enc_dims[i + 1];
        for r in 0..cfg.num_res_blocks {
            b.add_res(&format!("encoder.down_blocks.{i}.resnets.{r}"), cur, out_c);
            cur = out_c;
        }
        if i + 1 < cfg.dim_mult.len() {
            b.add_conv(
                &format!("encoder.down_blocks.{i}.downsampler.resample.1"),
                out_c,
                out_c,
                3,
            );
            if cfg.temperal_downsample[i] {
                b.add_conv(
                    &format!("encoder.down_blocks.{i}.downsampler.time_conv"),
                    out_c,
                    out_c,
                    1,
                );
            }
        }
    }
    let enc_last = *enc_dims.last().unwrap();
    b.add_mid("encoder.mid_block", enc_last);
    b.add_gamma("encoder.norm_out.gamma", enc_last, true);
    b.add_conv("encoder.conv_out", z * 2, enc_last, 3);

    let dec_dims: Vec<usize> =
        std::iter::once((cfg.decoder_base_dim * *cfg.dim_mult.last().unwrap()) as usize)
            .chain(
                cfg.dim_mult
                    .iter()
                    .rev()
                    .map(|&m| (cfg.decoder_base_dim * m) as usize),
            )
            .collect();
    b.add_conv("decoder.conv_in", dec_dims[0], z, 3);
    b.add_mid("decoder.mid_block", dec_dims[0]);
    let temp_up: Vec<bool> = cfg.temperal_downsample.iter().copied().rev().collect();
    for i in 0..cfg.dim_mult.len() {
        let mut cur = dec_dims[i];
        let out_c = dec_dims[i + 1];
        for r in 0..=cfg.num_res_blocks {
            b.add_res(&format!("decoder.up_blocks.{i}.resnets.{r}"), cur, out_c);
            cur = out_c;
        }
        if i + 1 < cfg.dim_mult.len() {
            b.add_conv(
                &format!("decoder.up_blocks.{i}.upsampler.resample.1"),
                out_c,
                out_c,
                3,
            );
            if temp_up[i] {
                b.add_conv(
                    &format!("decoder.up_blocks.{i}.upsampler.time_conv"),
                    out_c * 2,
                    out_c,
                    1,
                );
            }
        }
    }
    let dec_last = *dec_dims.last().unwrap();
    b.add_gamma("decoder.norm_out.gamma", dec_last, true);
    b.add_conv("decoder.conv_out", cfg.out_channels as usize, dec_last, 3);

    assert_eq!(b.tensors.len(), 238);
    let vae = AutoencoderKLQwenImage21::from_tensors(b.tensors, cfg).unwrap();

    let rgba = MxArray::random_normal_seeded(&[1, 32, 48, 4], 0.0, 0.4, Some(DType::Float32), 303)
        .unwrap()
        .clip(Some(-1.0), Some(1.0))
        .unwrap();
    let latents = vae.encode(&rgba).unwrap();
    assert_eq!(latents.shape().unwrap().as_ref(), &[1, 2, 3, 4]);
    let packed = pack_latents_21_nhwc(&latents).unwrap();
    assert_eq!(packed.shape().unwrap().as_ref(), &[1, 6, 4]);
    let unpacked = unpack_latents_21_nhwc(&packed, 2, 3).unwrap();
    assert!(max_abs_diff(&latents, &unpacked) == 0.0);

    let decoded = vae.decode(&unpacked).unwrap();
    assert_eq!(decoded.shape().unwrap().as_ref(), &[1, 32, 48, 4]);
    let dv = to_f32(&decoded);
    assert!(dv.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));
}

// ============================================================================
// 3. `transformer_21` Synthetic Tests
// ============================================================================

#[test]
fn test_transformer_21_config_timestep_and_zero_center_text_norm() {
    let cfg = QwenImage21TransformerConfig::default();
    assert_eq!(cfg.in_channels, 64);
    assert_eq!(cfg.out_channels, 64);
    assert_eq!(cfg.patch_size, 1);
    assert_eq!(cfg.num_layers, 32);
    assert_eq!(cfg.num_attention_heads, 32);
    assert_eq!(cfg.attention_head_dim, 128);
    assert_eq!(cfg.inner_dim(), 4096);
    assert_eq!(cfg.mlp_hidden_dim(), 12288);
    assert_eq!(cfg.context_in_dim, 4096);
    assert_eq!(cfg.mlp_ratio, 3);
    assert_eq!(cfg.axes_dims_rope, [16, 56, 56]);
    assert!((cfg.eps - 1e-6).abs() < 1e-12);
    assert!(cfg.causal_condition);

    // Verify sinusoidal timestep embedding matches diffusers `QwenImage21TemporalTimesteps`.
    let emb0 = sinusoidal_timestep_embedding_21_f32(0.0);
    for i in 0..128 {
        assert!((emb0[i] - 1.0).abs() < 1e-6);
        assert!(emb0[128 + i].abs() < 1e-6);
    }
    let emb_half = sinusoidal_timestep_embedding_21_f32(0.5);
    for &k in &[0usize, 1, 13, 63, 127] {
        let angle = 500.0_f64 * (-(10_000.0_f64.ln()) * (k as f64) / 128.0).exp();
        assert!((emb_half[k] - angle.cos() as f32).abs() < 1e-5);
        assert!((emb_half[128 + k] - angle.sin() as f32).abs() < 1e-5);
    }

    // Verify `txt_in.text_norm` is ZERO-CENTERED (`weight + 1`, NOT raw `weight`):
    // With weight = 0 and identity in_layer / out_layer, output must equal gelu_approx(RMSNorm(x, scale=1)),
    // NOT zeros!
    let dim = 16i64;
    let zero_w = MxArray::zeros(&[dim], Some(DType::BFloat16)).unwrap();
    let eye = MxArray::eye(dim as i32, None, None, Some(DType::BFloat16)).unwrap();
    let txt_in = QwenImage21TextProjection::new(
        &zero_w,
        DiT21Proj::from_linear(Linear::from_weights(&eye, None).unwrap()),
        DiT21Proj::from_linear(Linear::from_weights(&eye, None).unwrap()),
        1e-6,
    )
    .unwrap();
    let x =
        MxArray::random_normal_seeded(&[1, 5, dim], 0.0, 1.5, Some(DType::BFloat16), 99).unwrap();
    let out = txt_in.forward(&x).unwrap();
    let out_v = to_f32(&out);
    let max_abs = out_v.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    assert!(
        max_abs > 0.5,
        "ZeroCenterRMSNorm with weight=0 must use scale=(weight+1)=1, got max_abs={max_abs}"
    );
}

fn make_tiny_dit_21(dtype: DType, split_qkv: bool) -> QwenImage21Transformer {
    let cfg = QwenImage21TransformerConfig {
        in_channels: 8,
        out_channels: 8,
        patch_size: 1,
        num_layers: 3,
        num_attention_heads: 2,
        attention_head_dim: 16, // inner_dim = 32
        context_in_dim: 24,
        mlp_ratio: 3, // mlp_hidden = 96
        axes_dims_rope: [4, 6, 6],
        eps: 1e-6,
        causal_condition: true,
    };
    let inner = i64::from(cfg.inner_dim());
    let head_dim = i64::from(cfg.attention_head_dim);
    let num_heads = i64::from(cfg.num_attention_heads);
    let mlp_hidden = i64::from(cfg.mlp_hidden_dim());
    let in_ch = i64::from(cfg.in_channels);
    let out_ch = i64::from(cfg.out_channels);
    let ctx_dim = i64::from(cfg.context_in_dim);

    let make_lin = |rows: i64, cols: i64, seed: f32| {
        let w = cast_if_needed(make_f32_mat(rows, cols, seed, 0.08), dtype);
        DiT21Proj::from_linear(Linear::from_weights(&w, None).unwrap())
    };
    let make_norm = |dim: i64, seed: f32| {
        let w = cast_if_needed(make_f32_vec(dim, seed, 0.15, 1.0), dtype);
        RMSNorm::from_weight(&w, Some(cfg.eps)).unwrap()
    };

    let mut blocks = Vec::with_capacity(cfg.num_layers);
    for i in 0..cfg.num_layers {
        let s = (i as f32 + 1.0) * 1.9;
        let wq = cast_if_needed(make_f32_mat(inner, inner, s + 0.1, 0.08), dtype);
        let wk = cast_if_needed(make_f32_mat(inner, inner, s + 0.2, 0.08), dtype);
        let wv = cast_if_needed(make_f32_mat(inner, inner, s + 0.3, 0.08), dtype);
        let qkv = if split_qkv {
            DiT21QkvProj::Split {
                q: DiT21Proj::from_linear(Linear::from_weights(&wq, None).unwrap()),
                k: DiT21Proj::from_linear(Linear::from_weights(&wk, None).unwrap()),
                v: DiT21Proj::from_linear(Linear::from_weights(&wv, None).unwrap()),
            }
        } else {
            let wqkv = MxArray::concatenate_many(vec![&wq, &wk, &wv], Some(0)).unwrap();
            DiT21QkvProj::Fused(DiT21Proj::from_linear(
                Linear::from_weights(&wqkv, None).unwrap(),
            ))
        };
        blocks.push(QwenImage21TransformerBlock::new(
            num_heads,
            head_dim,
            cfg.eps as f32,
            qkv,
            make_norm(head_dim, s + 0.4),
            make_norm(head_dim, s + 0.5),
            make_lin(inner, inner, s + 0.6),
            make_lin(mlp_hidden, inner, s + 0.7),
            make_lin(mlp_hidden, inner, s + 0.8),
            make_lin(inner, mlp_hidden, s + 0.9),
        ));
    }

    let text_norm_w = cast_if_needed(make_f32_vec(ctx_dim, 0.25, 0.2, 0.0), dtype);
    let txt_in = QwenImage21TextProjection::new(
        &text_norm_w,
        make_lin(inner, ctx_dim, 0.3),
        make_lin(inner, inner, 0.4),
        cfg.eps,
    )
    .unwrap();

    QwenImage21Transformer::new(
        cfg,
        dtype,
        make_lin(inner, in_ch, 0.1),
        txt_in,
        make_lin(inner, 256, 0.5),
        make_lin(inner, inner, 0.6),
        make_lin(inner * 4, inner, 0.7),
        blocks,
        make_lin(inner, inner, 0.8),
        make_lin(out_ch, inner, 0.9),
    )
    .unwrap()
}

struct CudaTf32DisableGuard(bool);

impl CudaTf32DisableGuard {
    fn new(disable: bool) -> Self {
        if disable {
            unsafe {
                mlx_sys::mlx_set_thread_tf32(0);
            }
        }
        Self(disable)
    }
}

impl Drop for CudaTf32DisableGuard {
    fn drop(&mut self) {
        if self.0 {
            unsafe {
                mlx_sys::mlx_set_thread_tf32(-1);
            }
        }
    }
}

fn candidate_qwen_image_21_models_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(env_dir) = std::env::var("MLX_IMAGE_MODELS_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            dirs.push(PathBuf::from(trimmed));
        }
    }
    let home_var = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    if let Ok(home) = std::env::var(home_var)
        && !home.trim().is_empty()
    {
        dirs.push(PathBuf::from(home).join(".mlx-node").join("models"));
    }
    dirs.push(PathBuf::from("/Volumes/P4510/.cache/models"));
    dirs
}

fn find_qwen_image_21_model_path(rel_path: &str) -> Option<PathBuf> {
    candidate_qwen_image_21_models_dirs()
        .into_iter()
        .map(|root| root.join(rel_path))
        .find(|p| p.exists())
}

fn qwen_image_21_out_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("MLX_IMAGE_OUT_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    std::env::temp_dir().join("mlx_qwen_image_21_e2e")
}

#[test]
fn test_transformer_21_t2i_and_multi_image_edit_cached_vs_uncached_parity() {
    // Strict < 1e-5 FP32 check with total_len <= 8 (avoids M5 Metal NAX switching from IEEE FP32
    // at M <= 8 to 10-bit-mantissa TF32 at M > 8 across split vs joint matmuls, and disables cuBLAS
    // TF32 on CUDA so FP32 parity isn't polluted by ~1.2e-4 TF32 rounding noise).
    {
        let _tf32_guard = CudaTf32DisableGuard::new(cuda_ops_available());
        let model_f32 = make_tiny_dit_21(DType::Float32, false);
        let enc_small = make_f32_mat(2, 24, 1.5, 0.5).reshape(&[1, 2, 24]).unwrap();
        let target_small = make_f32_mat(4, 8, 1.6, 0.5).reshape(&[1, 4, 8]).unwrap();
        let shapes_small = [(2usize, 2usize)];
        let mask_small = [false, false, true];
        let kv_small = model_f32
            .prefill_prefix(&enc_small, None, &shapes_small, &mask_small)
            .unwrap();
        let sm_small = model_f32.prepare_step_modulation(0.65).unwrap();
        let cached_small = model_f32
            .forward_step_cached(&target_small, &sm_small, &kv_small)
            .unwrap();
        let joint_small = model_f32
            .forward_joint_uncached(
                &target_small,
                &enc_small,
                None,
                0.65,
                &shapes_small,
                &mask_small,
            )
            .unwrap();
        let d_small = max_abs_diff(&cached_small, &joint_small);
        assert!(
            d_small < 1e-5,
            "Strict FP32 (M<=8) cached vs joint mismatch: {d_small} >= 1e-5"
        );
    }

    let f32_tol = if caps().metal_nax { 5e-4_f32 } else { 1e-5_f32 };
    for (dtype, tol) in [(DType::Float32, f32_tol), (DType::BFloat16, 1e-3_f32)] {
        let _tf32_guard =
            CudaTf32DisableGuard::new(cuda_ops_available() && dtype == DType::Float32);
        let model = make_tiny_dit_21(dtype, false);
        let model_split = make_tiny_dit_21(dtype, true);

        // --- Case 1: T2I (5 text tokens + 2x4 target image = 8 tokens -> 2 VLM slots) ---
        let enc_t2i = cast_if_needed(
            make_f32_mat(5, 24, 2.1, 0.5).reshape(&[1, 5, 24]).unwrap(),
            dtype,
        );
        let target_t2i = cast_if_needed(
            make_f32_mat(8, 8, 2.2, 0.5).reshape(&[1, 8, 8]).unwrap(),
            dtype,
        );
        let shapes_t2i = [(2usize, 4usize)];
        let mask_t2i = [false, false, false, false, false, true, true];

        let kv_t2i = model
            .prefill_prefix(&enc_t2i, None, &shapes_t2i, &mask_t2i)
            .unwrap();
        assert_eq!(kv_t2i.prefix_len, 5);
        assert_eq!(kv_t2i.layers.len(), 3);
        let step_mod = model.prepare_step_modulation(0.65).unwrap();
        let out_cached = model
            .forward_step_cached(&target_t2i, &step_mod, &kv_t2i)
            .unwrap();
        let target_emb = model.project_image_latents(&target_t2i).unwrap();
        let out_cached_emb = model
            .forward_step_cached_emb(&target_emb, &step_mod, &kv_t2i)
            .unwrap();
        let out_joint = model
            .forward_joint_uncached(&target_t2i, &enc_t2i, None, 0.65, &shapes_t2i, &mask_t2i)
            .unwrap();
        let out_split = model_split
            .forward_joint_uncached(&target_t2i, &enc_t2i, None, 0.65, &shapes_t2i, &mask_t2i)
            .unwrap();

        assert_eq!(out_cached.shape().unwrap().as_ref(), &[1, 8, 8]);
        assert_eq!(out_cached.dtype().unwrap(), dtype);
        let d_t2i = max_abs_diff(&out_cached, &out_joint);
        eprintln!("[parity:{dtype:?}] T2I cached vs joint max_diff = {d_t2i:.6e}");
        assert!(
            d_t2i < tol,
            "T2I cached vs joint mismatch ({dtype:?}): {d_t2i} >= {tol}"
        );
        assert!(
            max_abs_diff(&out_cached, &out_cached_emb) == 0.0,
            "forward_step_cached_emb must match forward_step_cached bit-for-bit"
        );
        let d_split = max_abs_diff(&out_joint, &out_split);
        assert!(
            d_split < tol * 2.0,
            "Fused vs Split QKV mismatch ({dtype:?}): {d_split}"
        );

        // --- Case 2: Multi-Image Edit with 2 ADJACENT condition images + interleaved text ---
        // Layout: text(2) + cond0(2x4=8 -> 2 slots) + cond1(4x2=8 -> 2 slots) + text(3) + target(2x2=4 -> 1 slot)
        // L_vlm = 2 + 2 + 2 + 3 = 9; expanded prefix = 2 + 8 + 8 + 3 = 21; target = 4
        let enc_edit = cast_if_needed(
            make_f32_mat(9, 24, 3.1, 0.5).reshape(&[1, 9, 24]).unwrap(),
            dtype,
        );
        let ref_edit = cast_if_needed(
            make_f32_mat(16, 8, 3.2, 0.5).reshape(&[1, 16, 8]).unwrap(),
            dtype,
        );
        let target_edit = cast_if_needed(
            make_f32_mat(4, 8, 3.3, 0.5).reshape(&[1, 4, 8]).unwrap(),
            dtype,
        );
        let shapes_edit = [(2usize, 4usize), (4usize, 2usize), (2usize, 2usize)];
        let mask_edit = [
            false, false, // text0 (len 2, start 0 -> native causal)
            true, true, // cond0 (2x4 = 8)
            true, true, // cond1 (4x2 = 8, directly adjacent to cond0!)
            false, false, false, // text1 (len 3, start 18 -> explicit additive causal mask!)
            true,  // target (2x2 = 4)
        ];

        let kv_edit = model
            .prefill_prefix(&enc_edit, Some(&ref_edit), &shapes_edit, &mask_edit)
            .unwrap();
        assert_eq!(kv_edit.prefix_len, 21);

        // Test 2 distinct timesteps reusing the EXACT SAME prefix KV cache!
        for &sigma in &[0.85_f32, 0.25_f32] {
            let sm = model.prepare_step_modulation(sigma).unwrap();
            let cached = model
                .forward_step_cached(&target_edit, &sm, &kv_edit)
                .unwrap();
            let joint = model
                .forward_joint_uncached(
                    &target_edit,
                    &enc_edit,
                    Some(&ref_edit),
                    sigma,
                    &shapes_edit,
                    &mask_edit,
                )
                .unwrap();
            let d = max_abs_diff(&cached, &joint);
            eprintln!(
                "[parity:{dtype:?}] Edit(2-adj, sigma={sigma}) cached vs joint max_diff = {d:.6e}"
            );
            assert!(
                d < tol,
                "2-adjacent-image Edit cached vs joint mismatch ({dtype:?}, sigma={sigma}): {d} >= {tol}"
            );
        }

        // Verify strict block-causal isolation between adjacent cond0 [2..10] and cond1 [10..18]:
        // Perturbing cond1 (tokens [8..16] of ref_edit) MUST NOT alter cond0's cached K/V [2..10]
        // in ANY layer, while it MUST alter cond1's [10..18] and text1's [18..21] cached K/V!
        let ref_cond0 = ref_edit.slice_axis(1, 0, 8).unwrap();
        let ref_cond1_pert = ref_edit
            .slice_axis(1, 8, 16)
            .unwrap()
            .add_scalar(2.5)
            .unwrap();
        let ref_edit_pert = MxArray::concatenate(&ref_cond0, &ref_cond1_pert, 1).unwrap();
        let kv_pert = model
            .prefill_prefix(&enc_edit, Some(&ref_edit_pert), &shapes_edit, &mask_edit)
            .unwrap();

        for l in 0..3 {
            let k0_orig = kv_edit.layers[l].0.slice_axis(2, 0, 10).unwrap();
            let k0_pert = kv_pert.layers[l].0.slice_axis(2, 0, 10).unwrap();
            let d0 = max_abs_diff(&k0_orig, &k0_pert);
            assert!(
                d0 < tol,
                "Causal leak from adjacent cond1 into text0/cond0 at layer {l} ({dtype:?}): diff={d0}"
            );

            let k1_orig = kv_edit.layers[l].0.slice_axis(2, 10, 18).unwrap();
            let k1_pert = kv_pert.layers[l].0.slice_axis(2, 10, 18).unwrap();
            let d1 = max_abs_diff(&k1_orig, &k1_pert);
            assert!(
                d1 > 1e-2,
                "Perturbing cond1 must affect cond1 KV cache at layer {l}, got diff={d1}"
            );
        }
    }
}

#[test]
fn test_transformer_21_q8_nax_vs_sym_q8_simd_vs_dense_bf16_parity() {
    if !metal_ops_available() || cuda_ops_available() {
        eprintln!("skipping Metal Q8 NAX vs SymQ8Simd parity test on non-Metal host");
        return;
    }

    // Use real `inner_dim = 4096` (`32 * 128`) and `seq_len = 80` (`>= 65`) with 2 layers and
    // `mlp_ratio = 1` (`mlp_hidden = 4096`) so NAX hits the full `I8Only` path
    // (`ln_mod_4096_i8` + `SplashQ8` + `qkv_norm_rope` + `bhsd_to_i8` + `tanh_gated_add_ln_mod_4096_i8`
    // + `swiglu_i8out` + `proj_out.forward_prequantized`) while Non-NAX hits `SymQ8Simd`!
    let cfg = QwenImage21TransformerConfig {
        in_channels: 64,
        out_channels: 64,
        patch_size: 1,
        num_layers: 2,
        num_attention_heads: 32,
        attention_head_dim: 128,
        context_in_dim: 64,
        mlp_ratio: 1,
        axes_dims_rope: [16, 56, 56],
        eps: 1e-6,
        causal_condition: true,
    };
    let inner = cfg.inner_dim() as usize; // 4096
    let mlp_h = cfg.mlp_hidden_dim() as usize; // 4096
    let head_dim = cfg.attention_head_dim as i64;
    let num_heads = cfg.num_attention_heads as i64;
    let has_nax = caps().metal_nax;

    let mut pending_nax: Vec<MxArray> = Vec::new();
    let mut make_q8_triplet =
        |n: usize, k: usize, seed: u64| -> (Option<DiT21Proj>, DiT21Proj, DiT21Proj) {
            let scale = 0.0005 / ((k as f32) / 4096.0).sqrt().max(0.25);
            let (w_u32, scales_f16, w_deq_bf16) = make_sym_q8_weight(n, k, seed, scale);
            let nax_proj = if has_nax {
                SplashTiled64Q8Linear::try_repack_from_q8_deferred(
                    &w_u32,
                    &scales_f16,
                    None,
                    &mut pending_nax,
                )
                .unwrap()
                .map(DiT21Proj::from_splash_q8)
            } else {
                None
            };
            let simd_proj = DiT21Proj::from_q8_sym_simd(w_u32, scales_f16).unwrap();
            let dense_proj =
                DiT21Proj::from_linear(Linear::from_weights(&w_deq_bf16, None).unwrap());
            (nax_proj, simd_proj, dense_proj)
        };

    let make_dense_bf16 = |rows: i64, cols: i64, seed: f32| -> DiT21Proj {
        let w = make_f32_mat(rows, cols, seed, 0.02)
            .astype(DType::BFloat16)
            .unwrap();
        DiT21Proj::from_linear(Linear::from_weights(&w, None).unwrap())
    };
    let make_norm_bf16 = |dim: i64, seed: f32| -> RMSNorm {
        let w = make_f32_vec(dim, seed, 0.1, 1.0)
            .astype(DType::BFloat16)
            .unwrap();
        RMSNorm::from_weight(&w, Some(cfg.eps)).unwrap()
    };

    let mut nax_blocks = Vec::new();
    let mut simd_blocks = Vec::new();
    let mut dense_blocks = Vec::new();

    for i in 0..cfg.num_layers {
        let base_seed = 1000 + (i as u64) * 100;
        let (qkv_nax, qkv_simd, qkv_dense) = make_q8_triplet(inner * 3, inner, base_seed + 1);
        let (out_nax, out_simd, out_dense) = make_q8_triplet(inner, inner, base_seed + 2);
        let (gate_nax, gate_simd, gate_dense) = make_q8_triplet(mlp_h, inner, base_seed + 3);
        let (up_nax, up_simd, up_dense) = make_q8_triplet(mlp_h, inner, base_seed + 4);
        let (down_nax, down_simd, down_dense) = make_q8_triplet(inner, mlp_h, base_seed + 5);

        let nq = make_norm_bf16(head_dim, (i as f32) + 0.1);
        let nk = make_norm_bf16(head_dim, (i as f32) + 0.2);

        if let (Some(qkv_n), Some(out_n), Some(gate_n), Some(up_n), Some(down_n)) =
            (qkv_nax, out_nax, gate_nax, up_nax, down_nax)
        {
            nax_blocks.push(QwenImage21TransformerBlock::new(
                num_heads,
                head_dim,
                cfg.eps as f32,
                DiT21QkvProj::Fused(qkv_n),
                RMSNorm::from_weight(nq.weight(), Some(cfg.eps)).unwrap(),
                RMSNorm::from_weight(nk.weight(), Some(cfg.eps)).unwrap(),
                out_n,
                gate_n,
                up_n,
                down_n,
            ));
        }
        simd_blocks.push(QwenImage21TransformerBlock::new(
            num_heads,
            head_dim,
            cfg.eps as f32,
            DiT21QkvProj::Fused(qkv_simd),
            RMSNorm::from_weight(nq.weight(), Some(cfg.eps)).unwrap(),
            RMSNorm::from_weight(nk.weight(), Some(cfg.eps)).unwrap(),
            out_simd,
            gate_simd,
            up_simd,
            down_simd,
        ));
        dense_blocks.push(QwenImage21TransformerBlock::new(
            num_heads,
            head_dim,
            cfg.eps as f32,
            DiT21QkvProj::Fused(qkv_dense),
            nq,
            nk,
            out_dense,
            gate_dense,
            up_dense,
            down_dense,
        ));
    }

    let (proj_out_nax, proj_out_simd, proj_out_dense) = make_q8_triplet(64, inner, 5001);
    let (mod_nax, mod_simd, mod_dense) = make_q8_triplet(inner * 4, inner, 5002);
    let (t1_nax, t1_simd, t1_dense) = make_q8_triplet(inner, 256, 5003);
    let (t2_nax, t2_simd, t2_dense) = make_q8_triplet(inner, inner, 5004);

    if !pending_nax.is_empty() {
        let refs: Vec<&MxArray> = pending_nax.iter().collect();
        MxArray::eval_arrays_with_context(&refs, "test_dit21_nax_repack").unwrap();
    }

    let text_norm_w = make_f32_vec(64, 0.5, 0.1, 0.0)
        .astype(DType::BFloat16)
        .unwrap();
    let cfg_eps = cfg.eps;
    let make_txt_in = || {
        QwenImage21TextProjection::new(
            &text_norm_w,
            make_dense_bf16(inner as i64, 64, 0.3),
            make_dense_bf16(inner as i64, inner as i64, 0.4),
            cfg_eps,
        )
        .unwrap()
    };

    let simd_model = QwenImage21Transformer::new(
        cfg.clone(),
        DType::BFloat16,
        make_dense_bf16(inner as i64, 64, 0.1),
        make_txt_in(),
        t1_simd,
        t2_simd,
        mod_simd,
        simd_blocks,
        make_dense_bf16(inner as i64, inner as i64, 0.8),
        proj_out_simd,
    )
    .unwrap()
    .with_force_non_nax(true);
    assert!(simd_model.is_using_sym_q8_simd());

    let dense_model = QwenImage21Transformer::new(
        cfg.clone(),
        DType::BFloat16,
        make_dense_bf16(inner as i64, 64, 0.1),
        make_txt_in(),
        t1_dense,
        t2_dense,
        mod_dense,
        dense_blocks,
        make_dense_bf16(inner as i64, inner as i64, 0.8),
        proj_out_dense,
    )
    .unwrap()
    .with_force_non_nax(true);

    // Prefix len = 80 (>= 65), target shape = (10, 8) = 80 tokens (>= 65) -> 20 VLM slots.
    let enc =
        MxArray::random_normal_seeded(&[1, 80, 64], 0.0, 0.5, Some(DType::BFloat16), 801).unwrap();
    let target =
        MxArray::random_normal_seeded(&[1, 80, 64], 0.0, 0.5, Some(DType::BFloat16), 802).unwrap();
    let img_shapes = [(10usize, 8usize)];
    let mut img_mask_vlm = vec![false; 80];
    img_mask_vlm.extend(std::iter::repeat_n(true, 20));

    let kv_dense = dense_model
        .prefill_prefix(&enc, None, &img_shapes, &img_mask_vlm)
        .unwrap();
    let sm_dense = dense_model.prepare_step_modulation(0.5).unwrap();
    let out_dense = dense_model
        .forward_step_cached(&target, &sm_dense, &kv_dense)
        .unwrap();
    let out_dense_v = to_f32(&out_dense);

    let kv_simd = simd_model
        .prefill_prefix(&enc, None, &img_shapes, &img_mask_vlm)
        .unwrap();
    let sm_simd = simd_model.prepare_step_modulation(0.5).unwrap();
    let out_simd = simd_model
        .forward_step_cached(&target, &sm_simd, &kv_simd)
        .unwrap();
    let out_simd_joint = simd_model
        .forward_joint_uncached(&target, &enc, None, 0.5, &img_shapes, &img_mask_vlm)
        .unwrap();
    let out_simd_v = to_f32(&out_simd);

    let (simd_vs_dense_max, simd_vs_dense_mean, simd_vs_dense_cos) =
        diff_stats(&out_simd_v, &out_dense_v);
    // `M <= 4` projections (`time_linear_{1,2}`, `modulation_proj`) use the FP32-accumulating
    // `q8_gemv_simd` path (no intermediate BF16 weight rounding, matching NAX `sm_nax` at
    // cos=1.000000 and strictly closer to FP32 ground truth than `dense_model`'s BF16-rounded
    // `w_deq_bf16`), so allow `max < 0.18` against BF16-dequantized `dense_model` while keeping
    // tight mean/cosine and exact `cached vs joint` parity.
    assert!(
        simd_vs_dense_max < 0.18 && simd_vs_dense_mean < 0.03 && simd_vs_dense_cos > 0.999,
        "SymQ8Simd vs Dense BF16 diverged: max={simd_vs_dense_max}, mean={simd_vs_dense_mean}, cos={simd_vs_dense_cos}"
    );
    let d_simd_cached_joint = max_abs_diff(&out_simd, &out_simd_joint);
    assert!(
        d_simd_cached_joint < 5e-3,
        "SymQ8Simd cached vs joint mismatch: {d_simd_cached_joint}"
    );

    if has_nax && nax_blocks.len() == cfg.num_layers {
        let nax_model = QwenImage21Transformer::new(
            cfg,
            DType::BFloat16,
            make_dense_bf16(inner as i64, 64, 0.1),
            make_txt_in(),
            t1_nax.unwrap(),
            t2_nax.unwrap(),
            mod_nax.unwrap(),
            nax_blocks,
            make_dense_bf16(inner as i64, inner as i64, 0.8),
            proj_out_nax.unwrap(),
        )
        .unwrap()
        .with_force_non_nax(false);
        assert!(nax_model.is_using_nax_splash());

        let kv_nax = nax_model
            .prefill_prefix(&enc, None, &img_shapes, &img_mask_vlm)
            .unwrap();
        let sm_nax = nax_model.prepare_step_modulation(0.5).unwrap();
        let out_nax = nax_model
            .forward_step_cached(&target, &sm_nax, &kv_nax)
            .unwrap();
        let out_nax_v = to_f32(&out_nax);

        let (nax_vs_simd_max, nax_vs_simd_mean, nax_vs_simd_cos) =
            diff_stats(&out_nax_v, &out_simd_v);
        let (nax_vs_dense_max, nax_vs_dense_mean, nax_vs_dense_cos) =
            diff_stats(&out_nax_v, &out_dense_v);
        eprintln!(
            "[dit21_q8_parity] SymQ8Simd vs Dense: max={simd_vs_dense_max:.5} mean={simd_vs_dense_mean:.5} cos={simd_vs_dense_cos:.6} | \
             NAX(I8Only) vs SymQ8Simd: max={nax_vs_simd_max:.5} mean={nax_vs_simd_mean:.5} cos={nax_vs_simd_cos:.6} | \
             NAX(I8Only) vs Dense: max={nax_vs_dense_max:.5} mean={nax_vs_dense_mean:.5} cos={nax_vs_dense_cos:.6}"
        );
        assert!(
            nax_vs_simd_cos > 0.99 && nax_vs_dense_cos > 0.99,
            "NAX I8Only diverged from SymQ8Simd/Dense: cos_simd={nax_vs_simd_cos}, cos_dense={nax_vs_dense_cos}"
        );
    }
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite value in rel_l2: {x} vs {y}"
        );
        let d = f64::from(x) - f64::from(y);
        num += d * d;
        den += f64::from(y) * f64::from(y);
    }
    (num / den.max(1e-24)).sqrt()
}

#[test]
fn test_transformer_21_cuda_q8_int8_vs_bf16_vs_dense_parity() {
    if !cuda_ops_available() {
        return;
    }
    if !caps().cuda_sm.is_some_and(|(maj, _)| maj >= 8) {
        eprintln!("skipping CUDA Q8 parity test on SM < 8.0");
        return;
    }

    // `inner_dim = 4096` (`32 * 128`), 1 layer, `mlp_ratio = 1`, `S = 128` (`>= 33`) so `CudaQ8`
    // hits the FULL INT8 TC chain (`can_use_nax_i8_flow`: `ln_mod_4096_i8_precomputed` ->
    // `q8_prefill_int8_cuda` -> `qkv_norm_rope` -> SDPA -> `bhsd_to_i8` / `bhsd_pair_to_i8` ->
    // `tanh_gated_add_ln_mod_4096_i8_precomputed` -> `q8_prefill_int8_gate_up_swiglu_cuda` ->
    // `q8_prefill_int8_cuda`) vs `force_non_nax = true` exact BF16 TC path vs Dense BF16 reference!
    let cfg = QwenImage21TransformerConfig {
        in_channels: 64,
        out_channels: 64,
        patch_size: 1,
        num_layers: 1,
        num_attention_heads: 32,
        attention_head_dim: 128,
        context_in_dim: 64,
        mlp_ratio: 1,
        axes_dims_rope: [16, 56, 56],
        eps: 1e-6,
        causal_condition: true,
    };
    let inner = cfg.inner_dim() as usize; // 4096
    let mlp_h = cfg.mlp_hidden_dim() as usize; // 4096
    let head_dim = cfg.attention_head_dim as i64;
    let num_heads = cfg.num_attention_heads as i64;

    let make_q8_triplet = |n: usize, k: usize, seed: u64| -> (DiT21Proj, DiT21Proj, DiT21Proj) {
        let scale = 0.0005 / ((k as f32) / 4096.0).sqrt().max(0.25);
        let (w_u32, scales_f16, w_deq_bf16) = make_sym_q8_weight(n, k, seed, scale);
        let cuda_i8 = DiT21Proj::from_cuda_q8(w_u32.clone(), scales_f16.clone()).unwrap();
        let cuda_bf16 = DiT21Proj::from_cuda_q8(w_u32, scales_f16).unwrap();
        let dense = DiT21Proj::from_linear(Linear::from_weights(&w_deq_bf16, None).unwrap());
        (cuda_i8, cuda_bf16, dense)
    };

    let make_dense_bf16 = |rows: i64, cols: i64, seed: f32| -> DiT21Proj {
        let w = make_f32_mat(rows, cols, seed, 0.02)
            .astype(DType::BFloat16)
            .unwrap();
        DiT21Proj::from_linear(Linear::from_weights(&w, None).unwrap())
    };
    let make_norm_bf16 = |dim: i64, seed: f32| -> RMSNorm {
        let w = make_f32_vec(dim, seed, 0.1, 1.0)
            .astype(DType::BFloat16)
            .unwrap();
        RMSNorm::from_weight(&w, Some(cfg.eps)).unwrap()
    };

    let mut i8_blocks = Vec::new();
    let mut bf16_blocks = Vec::new();
    let mut dense_blocks = Vec::new();
    for i in 0..cfg.num_layers {
        let base_seed = 7000 + (i as u64) * 100;
        let (qkv_i8, qkv_bf16, qkv_dense) = make_q8_triplet(inner * 3, inner, base_seed + 1);
        let (out_i8, out_bf16, out_dense) = make_q8_triplet(inner, inner, base_seed + 2);
        let (gate_i8, gate_bf16, gate_dense) = make_q8_triplet(mlp_h, inner, base_seed + 3);
        let (up_i8, up_bf16, up_dense) = make_q8_triplet(mlp_h, inner, base_seed + 4);
        let (down_i8, down_bf16, down_dense) = make_q8_triplet(inner, mlp_h, base_seed + 5);

        let nq = make_norm_bf16(head_dim, (i as f32) + 0.1);
        let nk = make_norm_bf16(head_dim, (i as f32) + 0.2);

        i8_blocks.push(QwenImage21TransformerBlock::new(
            num_heads,
            head_dim,
            cfg.eps as f32,
            DiT21QkvProj::Fused(qkv_i8),
            RMSNorm::from_weight(nq.weight(), Some(cfg.eps)).unwrap(),
            RMSNorm::from_weight(nk.weight(), Some(cfg.eps)).unwrap(),
            out_i8,
            gate_i8,
            up_i8,
            down_i8,
        ));
        bf16_blocks.push(QwenImage21TransformerBlock::new(
            num_heads,
            head_dim,
            cfg.eps as f32,
            DiT21QkvProj::Fused(qkv_bf16),
            RMSNorm::from_weight(nq.weight(), Some(cfg.eps)).unwrap(),
            RMSNorm::from_weight(nk.weight(), Some(cfg.eps)).unwrap(),
            out_bf16,
            gate_bf16,
            up_bf16,
            down_bf16,
        ));
        dense_blocks.push(QwenImage21TransformerBlock::new(
            num_heads,
            head_dim,
            cfg.eps as f32,
            DiT21QkvProj::Fused(qkv_dense),
            nq,
            nk,
            out_dense,
            gate_dense,
            up_dense,
            down_dense,
        ));
    }

    let (proj_out_i8, proj_out_bf16, proj_out_dense) = make_q8_triplet(64, inner, 9001);
    let (mod_i8, mod_bf16, mod_dense) = make_q8_triplet(inner * 4, inner, 9002);
    let (t1_i8, t1_bf16, t1_dense) = make_q8_triplet(inner, 256, 9003);
    let (t2_i8, t2_bf16, t2_dense) = make_q8_triplet(inner, inner, 9004);

    let text_norm_w = make_f32_vec(64, 0.5, 0.1, 0.0)
        .astype(DType::BFloat16)
        .unwrap();
    let cfg_eps = cfg.eps;
    let make_txt_in = || {
        QwenImage21TextProjection::new(
            &text_norm_w,
            make_dense_bf16(inner as i64, 64, 0.3),
            make_dense_bf16(inner as i64, inner as i64, 0.4),
            cfg_eps,
        )
        .unwrap()
    };

    let cuda_i8_model = QwenImage21Transformer::new(
        cfg.clone(),
        DType::BFloat16,
        make_dense_bf16(inner as i64, 64, 0.1),
        make_txt_in(),
        t1_i8,
        t2_i8,
        mod_i8,
        i8_blocks,
        make_dense_bf16(inner as i64, inner as i64, 0.8),
        proj_out_i8,
    )
    .unwrap()
    .with_force_non_nax(false);
    assert!(cuda_i8_model.is_using_cuda_q8());

    let cuda_bf16_model = QwenImage21Transformer::new(
        cfg.clone(),
        DType::BFloat16,
        make_dense_bf16(inner as i64, 64, 0.1),
        make_txt_in(),
        t1_bf16,
        t2_bf16,
        mod_bf16,
        bf16_blocks,
        make_dense_bf16(inner as i64, inner as i64, 0.8),
        proj_out_bf16,
    )
    .unwrap()
    .with_force_non_nax(true);
    assert!(cuda_bf16_model.is_using_cuda_q8());

    let dense_model = QwenImage21Transformer::new(
        cfg,
        DType::BFloat16,
        make_dense_bf16(inner as i64, 64, 0.1),
        make_txt_in(),
        t1_dense,
        t2_dense,
        mod_dense,
        dense_blocks,
        make_dense_bf16(inner as i64, inner as i64, 0.8),
        proj_out_dense,
    )
    .unwrap()
    .with_force_non_nax(true);

    // Target: 16x8 = 128 tokens (32 VLM slots). Cond prefix: 64 text tokens. Neg prefix: 48 text tokens.
    let enc_cond =
        MxArray::random_normal_seeded(&[1, 64, 64], 0.0, 0.5, Some(DType::BFloat16), 9101).unwrap();
    let enc_neg =
        MxArray::random_normal_seeded(&[1, 48, 64], 0.0, 0.5, Some(DType::BFloat16), 9102).unwrap();
    let target =
        MxArray::random_normal_seeded(&[1, 128, 64], 0.0, 0.5, Some(DType::BFloat16), 9103)
            .unwrap();
    let img_shapes = [(16usize, 8usize)];
    let mut mask_cond = vec![false; 64];
    mask_cond.extend(std::iter::repeat_n(true, 32));
    let mut mask_neg = vec![false; 48];
    mask_neg.extend(std::iter::repeat_n(true, 32));

    let run_both = |model: &QwenImage21Transformer| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let kv_cond = model
            .prefill_prefix(&enc_cond, None, &img_shapes, &mask_cond)
            .unwrap();
        let kv_neg = model
            .prefill_prefix(&enc_neg, None, &img_shapes, &mask_neg)
            .unwrap();
        let sm = model.prepare_step_modulation(0.55).unwrap();
        let single = model.forward_step_cached(&target, &sm, &kv_cond).unwrap();
        let target_emb = model.project_image_latents(&target).unwrap();
        let (cfg_cond, cfg_neg) = model
            .forward_cached_step_batched_cfg(&target_emb, &sm, &kv_cond, &kv_neg)
            .unwrap();
        (to_f32(&single), to_f32(&cfg_cond), to_f32(&cfg_neg))
    };

    let (i8_b1, i8_cfg_c, i8_cfg_n) = run_both(&cuda_i8_model);
    let (bf16_b1, bf16_cfg_c, bf16_cfg_n) = run_both(&cuda_bf16_model);
    let (dense_b1, dense_cfg_c, dense_cfg_n) = run_both(&dense_model);

    for (tag, a, b, max_rel_l2, max_abs) in [
        ("B=1 CudaQ8(BF16) vs Dense", &bf16_b1, &dense_b1, 0.02, 0.15),
        (
            "B=1 CudaQ8(INT8) vs CudaQ8(BF16)",
            &i8_b1,
            &bf16_b1,
            0.05,
            0.25,
        ),
        ("B=1 CudaQ8(INT8) vs Dense", &i8_b1, &dense_b1, 0.05, 0.25),
        (
            "B=2 CFG cond CudaQ8(BF16) vs Dense",
            &bf16_cfg_c,
            &dense_cfg_c,
            0.02,
            0.15,
        ),
        (
            "B=2 CFG cond CudaQ8(INT8) vs CudaQ8(BF16)",
            &i8_cfg_c,
            &bf16_cfg_c,
            0.05,
            0.25,
        ),
        (
            "B=2 CFG cond CudaQ8(INT8) vs Dense",
            &i8_cfg_c,
            &dense_cfg_c,
            0.05,
            0.25,
        ),
        (
            "B=2 CFG neg CudaQ8(BF16) vs Dense",
            &bf16_cfg_n,
            &dense_cfg_n,
            0.02,
            0.15,
        ),
        (
            "B=2 CFG neg CudaQ8(INT8) vs CudaQ8(BF16)",
            &i8_cfg_n,
            &bf16_cfg_n,
            0.05,
            0.25,
        ),
        (
            "B=2 CFG neg CudaQ8(INT8) vs Dense",
            &i8_cfg_n,
            &dense_cfg_n,
            0.05,
            0.25,
        ),
        (
            "B=2 CFG cond vs B=1 CudaQ8(INT8)",
            &i8_cfg_c,
            &i8_b1,
            0.01,
            0.05,
        ),
        (
            "B=2 CFG cond vs B=1 CudaQ8(BF16)",
            &bf16_cfg_c,
            &bf16_b1,
            0.01,
            0.05,
        ),
    ] {
        let (max_d, mean_d, cos) = diff_stats(a, b);
        let rl2 = rel_l2(a, b);
        eprintln!(
            "[cuda_dit21_q8_parity] {tag}: rel_l2={rl2:.5} max_diff={max_d:.5} mean={mean_d:.5} cos={cos:.6}"
        );
        assert!(
            rl2 < max_rel_l2 && max_d < max_abs && cos > 0.995,
            "{tag} diverged: rel_l2={rl2:.5} (limit {max_rel_l2}), max_diff={max_d:.5} (limit {max_abs}), cos={cos:.6}"
        );
    }
}

#[test]
fn test_dit21_proj_forward_prequantized_rejects_unsupported_rank() {
    let (w_u32, scales_f16, _) = make_sym_q8_weight(64, 128, 9201, 0.01);
    let proj = DiT21Proj::from_cuda_q8(w_u32, scales_f16).unwrap();
    let xq = MxArray::zeros(&[16, 128], Some(DType::Int8)).unwrap();
    let x_sa = MxArray::ones(&[16, 2], Some(DType::Float32)).unwrap();

    // Unsupported ranks (especially `out_ndim >= 4`, which previously over-read the 3-element
    // stack shape buffer before entering FFI) and non-positive row counts must cleanly decline
    // with `Ok(None)` without UB or errors.
    for out_ndim in [-1i32, 0, 1, 4, 5] {
        let out = proj
            .forward_prequantized(&xq, &x_sa, 16, out_ndim)
            .expect("unsupported out_ndim should decline cleanly");
        assert!(
            out.is_none(),
            "expected Ok(None) for unsupported out_ndim={out_ndim}"
        );
    }
    for rows in [-4i32, 0] {
        for out_ndim in [2i32, 3] {
            let out = proj
                .forward_prequantized(&xq, &x_sa, rows, out_ndim)
                .expect("non-positive rows should decline cleanly");
            assert!(
                out.is_none(),
                "expected Ok(None) for rows={rows}, out_ndim={out_ndim}"
            );
        }
    }
}

#[test]
fn test_transformer_21_cuda_q8_mlp_hidden_96_bf16_fallback() {
    if !cuda_ops_available() {
        return;
    }
    if !caps().cuda_sm.is_some_and(|(maj, _)| maj >= 8) {
        eprintln!("skipping CUDA Q8 mlp_hidden=96 fallback test on SM < 8.0");
        return;
    }

    // `inner_dim = 4096` with `mlp_hidden = 96` (32-aligned, NOT 64-aligned) and `S >= 33` with
    // `force_non_nax = false`: the INT8 gate+up+SwiGLU kernel requires `mlp_hidden >= 64` and
    // `mlp_hidden % 64 == 0`, so `can_use_nax_i8_flow` must decline the INT8 chain and fall back
    // cleanly to the BF16 path instead of throwing inside the first block MLP.
    let cfg = QwenImage21TransformerConfig {
        in_channels: 64,
        out_channels: 64,
        patch_size: 1,
        num_layers: 1,
        num_attention_heads: 32,
        attention_head_dim: 128,
        context_in_dim: 64,
        mlp_ratio: 1,
        axes_dims_rope: [16, 56, 56],
        eps: 1e-6,
        causal_condition: true,
    };
    let inner = cfg.inner_dim() as usize; // 4096
    let mlp_h = 96usize; // 32-aligned, NOT 64-aligned
    let head_dim = cfg.attention_head_dim as i64;
    let num_heads = cfg.num_attention_heads as i64;

    let make_q8_pair = |n: usize, k: usize, seed: u64| -> (DiT21Proj, DiT21Proj) {
        let scale = 0.0005 / ((k as f32) / 4096.0).sqrt().max(0.25);
        let (w_u32, scales_f16, w_deq_bf16) = make_sym_q8_weight(n, k, seed, scale);
        let cuda = DiT21Proj::from_cuda_q8(w_u32, scales_f16).unwrap();
        let dense = DiT21Proj::from_linear(Linear::from_weights(&w_deq_bf16, None).unwrap());
        (cuda, dense)
    };
    let make_dense_bf16 = |rows: i64, cols: i64, seed: f32| -> DiT21Proj {
        let w = make_f32_mat(rows, cols, seed, 0.02)
            .astype(DType::BFloat16)
            .unwrap();
        DiT21Proj::from_linear(Linear::from_weights(&w, None).unwrap())
    };
    let make_norm_bf16 = |dim: i64, seed: f32| -> RMSNorm {
        let w = make_f32_vec(dim, seed, 0.1, 1.0)
            .astype(DType::BFloat16)
            .unwrap();
        RMSNorm::from_weight(&w, Some(cfg.eps)).unwrap()
    };

    let (qkv_c, qkv_d) = make_q8_pair(inner * 3, inner, 9301);
    let (out_c, out_d) = make_q8_pair(inner, inner, 9302);
    let (gate_c, gate_d) = make_q8_pair(mlp_h, inner, 9303);
    let (up_c, up_d) = make_q8_pair(mlp_h, inner, 9304);
    let (down_c, down_d) = make_q8_pair(inner, mlp_h, 9305);

    let nq = make_norm_bf16(head_dim, 0.1);
    let nk = make_norm_bf16(head_dim, 0.2);

    let cuda_block = QwenImage21TransformerBlock::new(
        num_heads,
        head_dim,
        cfg.eps as f32,
        DiT21QkvProj::Fused(qkv_c),
        RMSNorm::from_weight(nq.weight(), Some(cfg.eps)).unwrap(),
        RMSNorm::from_weight(nk.weight(), Some(cfg.eps)).unwrap(),
        out_c,
        gate_c,
        up_c,
        down_c,
    );
    let dense_block = QwenImage21TransformerBlock::new(
        num_heads,
        head_dim,
        cfg.eps as f32,
        DiT21QkvProj::Fused(qkv_d),
        nq,
        nk,
        out_d,
        gate_d,
        up_d,
        down_d,
    );

    let (proj_out_c, proj_out_d) = make_q8_pair(64, inner, 9311);
    let (mod_c, mod_d) = make_q8_pair(inner * 4, inner, 9312);
    let (t1_c, t1_d) = make_q8_pair(inner, 256, 9313);
    let (t2_c, t2_d) = make_q8_pair(inner, inner, 9314);

    let text_norm_w = make_f32_vec(64, 0.5, 0.1, 0.0)
        .astype(DType::BFloat16)
        .unwrap();
    let cfg_eps = cfg.eps;
    let make_txt_in = || {
        QwenImage21TextProjection::new(
            &text_norm_w,
            make_dense_bf16(inner as i64, 64, 0.3),
            make_dense_bf16(inner as i64, inner as i64, 0.4),
            cfg_eps,
        )
        .unwrap()
    };

    let cuda_model = QwenImage21Transformer::new(
        cfg.clone(),
        DType::BFloat16,
        make_dense_bf16(inner as i64, 64, 0.1),
        make_txt_in(),
        t1_c,
        t2_c,
        mod_c,
        vec![cuda_block],
        make_dense_bf16(inner as i64, inner as i64, 0.8),
        proj_out_c,
    )
    .unwrap()
    .with_force_non_nax(false);
    assert!(cuda_model.is_using_cuda_q8());

    let dense_model = QwenImage21Transformer::new(
        cfg,
        DType::BFloat16,
        make_dense_bf16(inner as i64, 64, 0.1),
        make_txt_in(),
        t1_d,
        t2_d,
        mod_d,
        vec![dense_block],
        make_dense_bf16(inner as i64, inner as i64, 0.8),
        proj_out_d,
    )
    .unwrap()
    .with_force_non_nax(true);

    // Target: 8x8 = 64 tokens (>= 33, 16 VLM slots). Prefix: 48 text tokens (>= 33).
    let enc =
        MxArray::random_normal_seeded(&[1, 48, 64], 0.0, 0.5, Some(DType::BFloat16), 9321).unwrap();
    let target =
        MxArray::random_normal_seeded(&[1, 64, 64], 0.0, 0.5, Some(DType::BFloat16), 9322).unwrap();
    let img_shapes = [(8usize, 8usize)];
    let mut mask = vec![false; 48];
    mask.extend(std::iter::repeat_n(true, 16));

    let run = |model: &QwenImage21Transformer| -> Vec<f32> {
        let kv = model
            .prefill_prefix(&enc, None, &img_shapes, &mask)
            .expect("prefill_prefix should fall back cleanly to BF16 when mlp_hidden=96");
        let sm = model.prepare_step_modulation(0.55).unwrap();
        let out = model
            .forward_step_cached(&target, &sm, &kv)
            .expect("forward_step_cached should fall back cleanly to BF16 when mlp_hidden=96");
        assert_eq!(out.shape().unwrap().as_ref(), &[1, 64, 64]);
        to_f32(&out)
    };

    let cuda_out = run(&cuda_model);
    let dense_out = run(&dense_model);
    assert!(cuda_out.iter().all(|v| v.is_finite()));

    let (max_d, mean_d, cos) = diff_stats(&cuda_out, &dense_out);
    let rl2 = rel_l2(&cuda_out, &dense_out);
    eprintln!(
        "[cuda_dit21_mlp96_fallback] rel_l2={rl2:.5} max_diff={max_d:.5} mean={mean_d:.5} cos={cos:.6}"
    );
    assert!(
        rl2 < 0.03 && cos > 0.995,
        "mlp_hidden=96 BF16 fallback diverged from dense: rel_l2={rl2:.5}, max_diff={max_d:.5}, cos={cos:.6}"
    );
}

#[test]
fn test_transformer_21_cuda_q8_mlp_hidden_128_differs_from_config() {
    if !cuda_ops_available() {
        return;
    }
    if !caps().cuda_sm.is_some_and(|(maj, _)| maj >= 8) {
        eprintln!("skipping CUDA Q8 mlp_hidden=128 custom-width test on SM < 8.0");
        return;
    }

    // `inner_dim = 4096`, `config.mlp_hidden_dim() = 4096`, while each block's actual MLP projections
    // have 64-aligned `mlp_hidden = 128` (`!= config.mlp_hidden_dim()`). With `num_layers = 2` and
    // `S >= 33`, `prefill_prefix`, `forward_step_cached`, `forward_cached_step_batched_cfg`, and
    // `forward_joint_uncached` all enter the CUDA INT8 chain and must derive the SwiGLU output shape
    // from the block's actual `gate_n` (128) and match dense BF16 output.
    let cfg = QwenImage21TransformerConfig {
        in_channels: 64,
        out_channels: 64,
        patch_size: 1,
        num_layers: 2,
        num_attention_heads: 32,
        attention_head_dim: 128,
        context_in_dim: 64,
        mlp_ratio: 1,
        axes_dims_rope: [16, 56, 56],
        eps: 1e-6,
        causal_condition: true,
    };
    assert_eq!(cfg.mlp_hidden_dim(), 4096);
    let inner = cfg.inner_dim() as usize; // 4096
    let mlp_h = 128usize; // 64-aligned, differs from config.mlp_hidden_dim() (4096)
    let head_dim = cfg.attention_head_dim as i64;
    let num_heads = cfg.num_attention_heads as i64;

    let make_q8_pair = |n: usize, k: usize, seed: u64| -> (DiT21Proj, DiT21Proj) {
        let scale = 0.0005 / ((k as f32) / 4096.0).sqrt().max(0.25);
        let (w_u32, scales_f16, w_deq_bf16) = make_sym_q8_weight(n, k, seed, scale);
        let cuda = DiT21Proj::from_cuda_q8(w_u32, scales_f16).unwrap();
        let dense = DiT21Proj::from_linear(Linear::from_weights(&w_deq_bf16, None).unwrap());
        (cuda, dense)
    };
    let make_dense_bf16 = |rows: i64, cols: i64, seed: f32| -> DiT21Proj {
        let w = make_f32_mat(rows, cols, seed, 0.02)
            .astype(DType::BFloat16)
            .unwrap();
        DiT21Proj::from_linear(Linear::from_weights(&w, None).unwrap())
    };
    let make_norm_bf16 = |dim: i64, seed: f32| -> RMSNorm {
        let w = make_f32_vec(dim, seed, 0.1, 1.0)
            .astype(DType::BFloat16)
            .unwrap();
        RMSNorm::from_weight(&w, Some(cfg.eps)).unwrap()
    };

    let mut cuda_blocks = Vec::with_capacity(cfg.num_layers);
    let mut dense_blocks = Vec::with_capacity(cfg.num_layers);
    for i in 0..cfg.num_layers {
        let base = 9400 + (i as u64) * 20;
        let (qkv_c, qkv_d) = make_q8_pair(inner * 3, inner, base + 1);
        let (out_c, out_d) = make_q8_pair(inner, inner, base + 2);
        let (gate_c, gate_d) = make_q8_pair(mlp_h, inner, base + 3);
        let (up_c, up_d) = make_q8_pair(mlp_h, inner, base + 4);
        let (down_c, down_d) = make_q8_pair(inner, mlp_h, base + 5);
        let nq = make_norm_bf16(head_dim, (i as f32) + 0.1);
        let nk = make_norm_bf16(head_dim, (i as f32) + 0.2);

        cuda_blocks.push(QwenImage21TransformerBlock::new(
            num_heads,
            head_dim,
            cfg.eps as f32,
            DiT21QkvProj::Fused(qkv_c),
            RMSNorm::from_weight(nq.weight(), Some(cfg.eps)).unwrap(),
            RMSNorm::from_weight(nk.weight(), Some(cfg.eps)).unwrap(),
            out_c,
            gate_c,
            up_c,
            down_c,
        ));
        dense_blocks.push(QwenImage21TransformerBlock::new(
            num_heads,
            head_dim,
            cfg.eps as f32,
            DiT21QkvProj::Fused(qkv_d),
            nq,
            nk,
            out_d,
            gate_d,
            up_d,
            down_d,
        ));
    }

    let (proj_out_c, proj_out_d) = make_q8_pair(64, inner, 9451);
    let (mod_c, mod_d) = make_q8_pair(inner * 4, inner, 9452);
    let (t1_c, t1_d) = make_q8_pair(inner, 256, 9453);
    let (t2_c, t2_d) = make_q8_pair(inner, inner, 9454);

    let text_norm_w = make_f32_vec(64, 0.5, 0.1, 0.0)
        .astype(DType::BFloat16)
        .unwrap();
    let cfg_eps = cfg.eps;
    let make_txt_in = || {
        QwenImage21TextProjection::new(
            &text_norm_w,
            make_dense_bf16(inner as i64, 64, 0.3),
            make_dense_bf16(inner as i64, inner as i64, 0.4),
            cfg_eps,
        )
        .unwrap()
    };

    let cuda_model = QwenImage21Transformer::new(
        cfg.clone(),
        DType::BFloat16,
        make_dense_bf16(inner as i64, 64, 0.1),
        make_txt_in(),
        t1_c,
        t2_c,
        mod_c,
        cuda_blocks,
        make_dense_bf16(inner as i64, inner as i64, 0.8),
        proj_out_c,
    )
    .unwrap()
    .with_force_non_nax(false);
    assert!(cuda_model.is_using_cuda_q8());

    let dense_model = QwenImage21Transformer::new(
        cfg,
        DType::BFloat16,
        make_dense_bf16(inner as i64, 64, 0.1),
        make_txt_in(),
        t1_d,
        t2_d,
        mod_d,
        dense_blocks,
        make_dense_bf16(inner as i64, inner as i64, 0.8),
        proj_out_d,
    )
    .unwrap()
    .with_force_non_nax(true);

    let enc_cond =
        MxArray::random_normal_seeded(&[1, 48, 64], 0.0, 0.5, Some(DType::BFloat16), 9461).unwrap();
    let enc_neg =
        MxArray::random_normal_seeded(&[1, 40, 64], 0.0, 0.5, Some(DType::BFloat16), 9462).unwrap();
    let target =
        MxArray::random_normal_seeded(&[1, 64, 64], 0.0, 0.5, Some(DType::BFloat16), 9463).unwrap();
    let img_shapes = [(8usize, 8usize)];
    let mut mask_cond = vec![false; 48];
    mask_cond.extend(std::iter::repeat_n(true, 16));
    let mut mask_neg = vec![false; 40];
    mask_neg.extend(std::iter::repeat_n(true, 16));

    let run_all = |model: &QwenImage21Transformer| -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let kv_cond = model
            .prefill_prefix(&enc_cond, None, &img_shapes, &mask_cond)
            .expect("prefill_prefix should succeed with 64-aligned block mlp_hidden=128");
        let kv_neg = model
            .prefill_prefix(&enc_neg, None, &img_shapes, &mask_neg)
            .expect("prefill_prefix(neg) should succeed with 64-aligned block mlp_hidden=128");
        let sm = model.prepare_step_modulation(0.55).unwrap();
        let single = model
            .forward_step_cached(&target, &sm, &kv_cond)
            .expect("forward_step_cached should succeed with block mlp_hidden=128");
        let target_emb = model.project_image_latents(&target).unwrap();
        let (cfg_cond, cfg_neg) = model
            .forward_cached_step_batched_cfg(&target_emb, &sm, &kv_cond, &kv_neg)
            .expect("forward_cached_step_batched_cfg should succeed with block mlp_hidden=128");
        let joint = model
            .forward_joint_uncached(&target, &enc_cond, None, 0.55, &img_shapes, &mask_cond)
            .expect("forward_joint_uncached should succeed with block mlp_hidden=128");
        assert_eq!(single.shape().unwrap().as_ref(), &[1, 64, 64]);
        assert_eq!(cfg_cond.shape().unwrap().as_ref(), &[1, 64, 64]);
        assert_eq!(cfg_neg.shape().unwrap().as_ref(), &[1, 64, 64]);
        assert_eq!(joint.shape().unwrap().as_ref(), &[1, 64, 64]);
        (
            to_f32(&single),
            to_f32(&cfg_cond),
            to_f32(&cfg_neg),
            to_f32(&joint),
        )
    };

    let (c_single, c_cfg_c, c_cfg_n, c_joint) = run_all(&cuda_model);
    let (d_single, d_cfg_c, d_cfg_n, d_joint) = run_all(&dense_model);

    for (tag, a, b) in [
        ("cached B=1", &c_single, &d_single),
        ("batched CFG cond", &c_cfg_c, &d_cfg_c),
        ("batched CFG neg", &c_cfg_n, &d_cfg_n),
        ("joint uncached", &c_joint, &d_joint),
    ] {
        assert!(
            a.iter().all(|v| v.is_finite()),
            "{tag}: non-finite CUDA output"
        );
        let (max_d, mean_d, cos) = diff_stats(a, b);
        let rl2 = rel_l2(a, b);
        eprintln!(
            "[cuda_dit21_mlp128_custom] {tag}: rel_l2={rl2:.5} max_diff={max_d:.5} mean={mean_d:.5} cos={cos:.6}"
        );
        assert!(
            rl2 < 0.05 && cos > 0.995,
            "mlp_hidden=128 custom-width {tag} diverged from dense: rel_l2={rl2:.5}, max_diff={max_d:.5}, cos={cos:.6}"
        );
    }
}

static QWEN_21_CUDA_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Qwen21EnvVarGuard {
    key: &'static str,
    prev: Option<std::ffi::OsString>,
}

impl Qwen21EnvVarGuard {
    fn set(key: &'static str, val: &str) -> Self {
        let prev = std::env::var_os(key);
        // SAFETY: callers hold `QWEN_21_CUDA_ENV_LOCK` for the lifetime of this guard.
        unsafe { std::env::set_var(key, val) };
        Self { key, prev }
    }
}

impl Drop for Qwen21EnvVarGuard {
    fn drop(&mut self) {
        // SAFETY: callers hold `QWEN_21_CUDA_ENV_LOCK` for the lifetime of this guard.
        unsafe {
            match &self.prev {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

#[test]
fn test_cuda_sage_prefix_kv_cache_detects_mutated_layer() {
    if !cuda_ops_available() || !caps().cuda_sm.is_some_and(|(maj, _)| maj >= 8) {
        eprintln!("skipping CUDA Sage mutated-layer test on non-CUDA / SM < 8.0 host");
        return;
    }

    let _env_lock = QWEN_21_CUDA_ENV_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _fast_guard = Qwen21EnvVarGuard::set("MLX_QWEN_IMAGE_CUDA_FAST", "1");
    let _sdpa_guard = Qwen21EnvVarGuard::set("MLX_QWEN_IMAGE_CUDA_SDPA", "sage2");

    let cfg = QwenImage21TransformerConfig {
        in_channels: 64,
        out_channels: 64,
        patch_size: 1,
        num_layers: 1,
        num_attention_heads: 32,
        attention_head_dim: 128,
        context_in_dim: 64,
        mlp_ratio: 1,
        axes_dims_rope: [16, 56, 56],
        eps: 1e-6,
        causal_condition: true,
    };
    let inner = cfg.inner_dim() as usize; // 4096
    let mlp_h = 128usize; // 64-aligned for fast CUDA INT8 chain
    let head_dim = cfg.attention_head_dim as i64;
    let num_heads = cfg.num_attention_heads as i64;

    let make_q8_pair = |n: usize, k: usize, seed: u64| -> (DiT21Proj, DiT21Proj) {
        let scale = 0.0005 / ((k as f32) / 4096.0).sqrt().max(0.25);
        let (w_u32, scales_f16, _) = make_sym_q8_weight(n, k, seed, scale);
        let a = DiT21Proj::from_cuda_q8(w_u32.clone(), scales_f16.clone()).unwrap();
        let b = DiT21Proj::from_cuda_q8(w_u32, scales_f16).unwrap();
        (a, b)
    };
    let make_dense_bf16 = |rows: i64, cols: i64, seed: f32| -> DiT21Proj {
        let w = make_f32_mat(rows, cols, seed, 0.02)
            .astype(DType::BFloat16)
            .unwrap();
        DiT21Proj::from_linear(Linear::from_weights(&w, None).unwrap())
    };
    let make_norm_bf16 = |dim: i64, seed: f32| -> RMSNorm {
        let w = make_f32_vec(dim, seed, 0.1, 1.0)
            .astype(DType::BFloat16)
            .unwrap();
        RMSNorm::from_weight(&w, Some(cfg.eps)).unwrap()
    };

    let (qkv_a, qkv_b) = make_q8_pair(inner * 3, inner, 9601);
    let (out_a, out_b) = make_q8_pair(inner, inner, 9602);
    let (gate_a, gate_b) = make_q8_pair(mlp_h, inner, 9603);
    let (up_a, up_b) = make_q8_pair(mlp_h, inner, 9604);
    let (down_a, down_b) = make_q8_pair(inner, mlp_h, 9605);
    let nq = make_norm_bf16(head_dim, 0.1);
    let nk = make_norm_bf16(head_dim, 0.2);

    let sage_block = QwenImage21TransformerBlock::new(
        num_heads,
        head_dim,
        cfg.eps as f32,
        DiT21QkvProj::Fused(qkv_a),
        RMSNorm::from_weight(nq.weight(), Some(cfg.eps)).unwrap(),
        RMSNorm::from_weight(nk.weight(), Some(cfg.eps)).unwrap(),
        out_a,
        gate_a,
        up_a,
        down_a,
    );
    let bf16_block = QwenImage21TransformerBlock::new(
        num_heads,
        head_dim,
        cfg.eps as f32,
        DiT21QkvProj::Fused(qkv_b),
        nq,
        nk,
        out_b,
        gate_b,
        up_b,
        down_b,
    );

    let (proj_out_a, proj_out_b) = make_q8_pair(64, inner, 9611);
    let (mod_a, mod_b) = make_q8_pair(inner * 4, inner, 9612);
    let (t1_a, t1_b) = make_q8_pair(inner, 256, 9613);
    let (t2_a, t2_b) = make_q8_pair(inner, inner, 9614);

    let text_norm_w = make_f32_vec(64, 0.5, 0.1, 0.0)
        .astype(DType::BFloat16)
        .unwrap();
    let cfg_eps = cfg.eps;
    let make_txt_in = || {
        QwenImage21TextProjection::new(
            &text_norm_w,
            make_dense_bf16(inner as i64, 64, 0.3),
            make_dense_bf16(inner as i64, inner as i64, 0.4),
            cfg_eps,
        )
        .unwrap()
    };

    let sage_model = QwenImage21Transformer::new(
        cfg.clone(),
        DType::BFloat16,
        make_dense_bf16(inner as i64, 64, 0.1),
        make_txt_in(),
        t1_a,
        t2_a,
        mod_a,
        vec![sage_block],
        make_dense_bf16(inner as i64, inner as i64, 0.8),
        proj_out_a,
    )
    .unwrap()
    .with_force_non_nax(false);

    let bf16_ref_model = QwenImage21Transformer::new(
        cfg,
        DType::BFloat16,
        make_dense_bf16(inner as i64, 64, 0.1),
        make_txt_in(),
        t1_b,
        t2_b,
        mod_b,
        vec![bf16_block],
        make_dense_bf16(inner as i64, inner as i64, 0.8),
        proj_out_b,
    )
    .unwrap()
    .with_force_non_nax(true);

    // Budget estimator must report non-zero padded Sage KV bytes for active Sage models
    // and 0 for empty prefixes or `force_non_nax` models.
    assert_eq!(sage_model.estimate_cuda_sage_prefix_cache_bytes(0), 0);
    assert!(
        sage_model.estimate_cuda_sage_prefix_cache_bytes(64) > 0,
        "active CUDA Q8 Sage model must report positive Sage prefix cache estimate"
    );
    assert_eq!(bf16_ref_model.estimate_cuda_sage_prefix_cache_bytes(64), 0);

    let enc_a = MxArray::random_normal_seeded(&[1, 64, 64], -1.0, 0.7, Some(DType::BFloat16), 9621)
        .unwrap();
    let enc_b =
        MxArray::random_normal_seeded(&[1, 64, 64], 2.5, 1.2, Some(DType::BFloat16), 9622).unwrap();
    let enc_neg_a =
        MxArray::random_normal_seeded(&[1, 48, 64], -0.8, 0.6, Some(DType::BFloat16), 9623)
            .unwrap();
    let enc_neg_b =
        MxArray::random_normal_seeded(&[1, 48, 64], 2.2, 1.1, Some(DType::BFloat16), 9624).unwrap();
    let target =
        MxArray::random_normal_seeded(&[1, 64, 64], 0.0, 0.5, Some(DType::BFloat16), 9625).unwrap();
    let img_shapes = [(8usize, 8usize)];
    let mut mask_cond = vec![false; 64];
    mask_cond.extend(std::iter::repeat_n(true, 16));
    let mut mask_neg = vec![false; 48];
    mask_neg.extend(std::iter::repeat_n(true, 16));

    let mut kv_cond = sage_model
        .prefill_prefix(&enc_a, None, &img_shapes, &mask_cond)
        .unwrap();
    let kv_cond_new = sage_model
        .prefill_prefix(&enc_b, None, &img_shapes, &mask_cond)
        .unwrap();
    let mut kv_neg = sage_model
        .prefill_prefix(&enc_neg_a, None, &img_shapes, &mask_neg)
        .unwrap();
    let kv_neg_new = sage_model
        .prefill_prefix(&enc_neg_b, None, &img_shapes, &mask_neg)
        .unwrap();

    // Synthesize strongly distinct same-shape `(K, V)` replacement tensors so the mutated
    // prefix has a large, unmistakable effect on attention output.
    let rep_cond_k = MxArray::random_normal_seeded(
        &[1, num_heads, 64, head_dim],
        3.0,
        2.0,
        Some(DType::BFloat16),
        9631,
    )
    .unwrap();
    let rep_cond_v = MxArray::random_normal_seeded(
        &[1, num_heads, 64, head_dim],
        -3.0,
        2.0,
        Some(DType::BFloat16),
        9632,
    )
    .unwrap();
    let rep_neg_k = MxArray::random_normal_seeded(
        &[1, num_heads, 48, head_dim],
        -2.5,
        2.0,
        Some(DType::BFloat16),
        9633,
    )
    .unwrap();
    let rep_neg_v = MxArray::random_normal_seeded(
        &[1, num_heads, 48, head_dim],
        3.5,
        2.0,
        Some(DType::BFloat16),
        9634,
    )
    .unwrap();

    let sm_sage = sage_model.prepare_step_modulation(0.55).unwrap();
    let target_emb_sage = sage_model.project_image_latents(&target).unwrap();
    let sm_bf16 = bf16_ref_model.prepare_step_modulation(0.55).unwrap();
    let target_emb_bf16 = bf16_ref_model.project_image_latents(&target).unwrap();

    // Baseline outputs BEFORE mutation (using original `enc_a` / `enc_neg_a` prefixes).
    let stale_b1 = to_f32(
        &sage_model
            .forward_step_cached(&target, &sm_sage, &kv_cond)
            .unwrap(),
    );
    let (stale_cfg_c_arr, stale_cfg_n_arr) = sage_model
        .forward_cached_step_batched_cfg(&target_emb_sage, &sm_sage, &kv_cond, &kv_neg)
        .unwrap();
    let stale_cfg_c = to_f32(&stale_cfg_c_arr);
    let stale_cfg_n = to_f32(&stale_cfg_n_arr);

    // Reference BF16 outputs conditioned on the NEW replacement `(K, V)` tensors.
    let mut kv_cond_bf16_ref = bf16_ref_model
        .prefill_prefix(&enc_b, None, &img_shapes, &mask_cond)
        .unwrap();
    kv_cond_bf16_ref.layers[0] = (rep_cond_k.clone(), rep_cond_v.clone());
    let mut kv_neg_bf16_ref = bf16_ref_model
        .prefill_prefix(&enc_neg_b, None, &img_shapes, &mask_neg)
        .unwrap();
    kv_neg_bf16_ref.layers[0] = (rep_neg_k.clone(), rep_neg_v.clone());

    let ref_new_b1 = to_f32(
        &bf16_ref_model
            .forward_step_cached(&target, &sm_bf16, &kv_cond_bf16_ref)
            .unwrap(),
    );
    let (ref_new_cfg_c_arr, ref_new_cfg_n_arr) = bf16_ref_model
        .forward_cached_step_batched_cfg(
            &target_emb_bf16,
            &sm_bf16,
            &kv_cond_bf16_ref,
            &kv_neg_bf16_ref,
        )
        .unwrap();
    let ref_new_cfg_c = to_f32(&ref_new_cfg_c_arr);
    let ref_new_cfg_n = to_f32(&ref_new_cfg_n_arr);

    // Sanity-check that the replacement prefix meaningfully changes the output.
    let stale_vs_new_b1 = rel_l2(&stale_b1, &ref_new_b1);
    let stale_vs_new_cfg_c = rel_l2(&stale_cfg_c, &ref_new_cfg_c);
    let stale_vs_new_cfg_n = rel_l2(&stale_cfg_n, &ref_new_cfg_n);
    assert!(
        stale_vs_new_b1 > 0.05 && stale_vs_new_cfg_c > 0.05 && stale_vs_new_cfg_n > 0.05,
        "test setup must produce distinct prefix outputs (b1={stale_vs_new_b1:.4}, cfg_c={stale_vs_new_cfg_c:.4}, cfg_n={stale_vs_new_cfg_n:.4})"
    );

    // Mutate `kv_cond.layers[0]` in-place (same shape, different `(k, v)` handles).
    // `kv_cond` still holds its stale `cuda_sage_layers` from `enc_a`, which MUST be detected
    // via pointer identity so `forward_step_cached` and `forward_cached_step_batched_cfg`
    // fall back to BF16 Split-KV SDPA using the updated `(rep_cond_k, rep_cond_v)`.
    kv_cond.layers[0] = (rep_cond_k, rep_cond_v);

    let mut_b1 = to_f32(
        &sage_model
            .forward_step_cached(&target, &sm_sage, &kv_cond)
            .unwrap(),
    );
    let (mut_cfg_c_arr, mut_cfg_n_unchanged_arr) = sage_model
        .forward_cached_step_batched_cfg(&target_emb_sage, &sm_sage, &kv_cond, &kv_neg)
        .unwrap();
    let mut_cfg_c = to_f32(&mut_cfg_c_arr);
    let mut_cfg_n_unchanged = to_f32(&mut_cfg_n_unchanged_arr);

    let rl2_b1_new = rel_l2(&mut_b1, &ref_new_b1);
    let rl2_b1_stale = rel_l2(&mut_b1, &stale_b1);
    let (_, _, cos_b1_new) = diff_stats(&mut_b1, &ref_new_b1);
    assert!(
        rl2_b1_new < 0.05 && cos_b1_new > 0.995 && rl2_b1_new < rl2_b1_stale * 0.25,
        "B=1 forward_step_cached read stale Sage KV after in-place mutation: \
         vs_new={rl2_b1_new:.5} (cos={cos_b1_new:.6}), vs_stale={rl2_b1_stale:.5}"
    );

    let rl2_cfg_c_new = rel_l2(&mut_cfg_c, &ref_new_cfg_c);
    let rl2_cfg_c_stale = rel_l2(&mut_cfg_c, &stale_cfg_c);
    let (_, _, cos_cfg_c_new) = diff_stats(&mut_cfg_c, &ref_new_cfg_c);
    assert!(
        rl2_cfg_c_new < 0.05 && cos_cfg_c_new > 0.995 && rl2_cfg_c_new < rl2_cfg_c_stale * 0.25,
        "B=2 CFG cond read stale Sage KV after in-place mutation: \
         vs_new={rl2_cfg_c_new:.5} (cos={cos_cfg_c_new:.6}), vs_stale={rl2_cfg_c_stale:.5}"
    );
    assert!(
        rel_l2(&mut_cfg_n_unchanged, &stale_cfg_n) < 0.05,
        "unmutated neg branch should still match its original prefix"
    );

    // Now also mutate `kv_neg.layers[0]` in-place and verify CFG neg reflects the NEW prefix too.
    kv_neg.layers[0] = (rep_neg_k, rep_neg_v);
    let (_mut_cfg_c2_arr, mut_cfg_n_arr) = sage_model
        .forward_cached_step_batched_cfg(&target_emb_sage, &sm_sage, &kv_cond, &kv_neg)
        .unwrap();
    let mut_cfg_n = to_f32(&mut_cfg_n_arr);
    let rl2_cfg_n_new = rel_l2(&mut_cfg_n, &ref_new_cfg_n);
    let rl2_cfg_n_stale = rel_l2(&mut_cfg_n, &stale_cfg_n);
    let (_, _, cos_cfg_n_new) = diff_stats(&mut_cfg_n, &ref_new_cfg_n);
    assert!(
        rl2_cfg_n_new < 0.05 && cos_cfg_n_new > 0.995 && rl2_cfg_n_new < rl2_cfg_n_stale * 0.25,
        "B=2 CFG neg read stale Sage KV after in-place mutation: \
         vs_new={rl2_cfg_n_new:.5} (cos={cos_cfg_n_new:.6}), vs_stale={rl2_cfg_n_stale:.5}"
    );

    // Also verify mutating `kv_cond.layers[0]` to a fresh `prefill_prefix` layer matches it.
    kv_cond.layers[0] = kv_cond_new.layers[0].clone();
    let out_fresh_prefill = to_f32(
        &sage_model
            .forward_step_cached(&target, &sm_sage, &kv_cond_new)
            .unwrap(),
    );
    let out_mut_to_fresh = to_f32(
        &sage_model
            .forward_step_cached(&target, &sm_sage, &kv_cond)
            .unwrap(),
    );
    let rl2_fresh = rel_l2(&out_mut_to_fresh, &out_fresh_prefill);
    assert!(
        rl2_fresh < 0.05,
        "mutated layer matching fresh prefill_prefix diverged: rel_l2={rl2_fresh:.5}"
    );
    let _ = kv_neg_new;
}

#[test]
fn test_cuda_mxfp8_proj_works_under_force_non_nax_and_fast_disabled() {
    if !cuda_ops_available() || !unsafe { mlx_sys::mlx_qwen_image_21_cuda_mxfp8_supported() } {
        eprintln!("skipping CUDA MXFP8 test: SM >= 10 MXFP8 not supported on this device");
        return;
    }

    let _env_lock = QWEN_21_CUDA_ENV_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _fast_on = Qwen21EnvVarGuard::set("MLX_QWEN_IMAGE_CUDA_FAST", "1");
    let _mxfp8_on = Qwen21EnvVarGuard::set("MLX_QWEN_IMAGE_CUDA_MXFP8", "1");

    let cfg = QwenImage21TransformerConfig {
        in_channels: 64,
        out_channels: 64,
        patch_size: 1,
        num_layers: 1,
        num_attention_heads: 32,
        attention_head_dim: 128,
        context_in_dim: 64,
        mlp_ratio: 1,
        axes_dims_rope: [16, 56, 56],
        eps: 1e-6,
        causal_condition: true,
    };
    let inner = cfg.inner_dim() as usize; // 4096
    let mlp_h = 128usize; // 128-aligned for Blackwell MXFP8 SwiGLU
    let head_dim = cfg.attention_head_dim as i64;
    let num_heads = cfg.num_attention_heads as i64;

    let make_mxfp8_pair = |n: usize, k: usize, seed: u64| -> (DiT21Proj, DiT21Proj) {
        let scale = 0.0005 / ((k as f32) / 4096.0).sqrt().max(0.25);
        let (w_u32, scales_f16, w_deq_bf16) = make_sym_q8_weight(n, k, seed, scale);
        let mxfp8 = DiT21Proj::try_repack_q8_cuda_mxfp8(&w_u32, &scales_f16, false)
            .unwrap()
            .expect("SM >= 10 must repack Q8_0 to CudaMxfp8");
        assert!(mxfp8.is_cuda_mxfp8());
        let dense = DiT21Proj::from_linear(Linear::from_weights(&w_deq_bf16, None).unwrap());
        (mxfp8, dense)
    };
    let make_dense_bf16 = |rows: i64, cols: i64, seed: f32| -> DiT21Proj {
        let w = make_f32_mat(rows, cols, seed, 0.02)
            .astype(DType::BFloat16)
            .unwrap();
        DiT21Proj::from_linear(Linear::from_weights(&w, None).unwrap())
    };
    let make_norm_bf16 = |dim: i64, seed: f32| -> RMSNorm {
        let w = make_f32_vec(dim, seed, 0.1, 1.0)
            .astype(DType::BFloat16)
            .unwrap();
        RMSNorm::from_weight(&w, Some(cfg.eps)).unwrap()
    };

    let (qkv_mx, qkv_dense) = make_mxfp8_pair(inner * 3, inner, 9701);
    let (out_mx, out_dense) = make_mxfp8_pair(inner, inner, 9702);
    // Concatenated `[2 * mlp_h, inner]` gate+up weight for `FusedMxfp8`, sliced into split dense gate/up.
    let (gu_w_u32, gu_s_f16, gu_deq_bf16) = make_sym_q8_weight(mlp_h * 2, inner, 9703, 0.0005);
    let gu_mx = DiT21Proj::try_repack_q8_cuda_mxfp8(&gu_w_u32, &gu_s_f16, false)
        .unwrap()
        .expect("SM >= 10 must repack fused gate+up Q8_0 to CudaMxfp8");
    let gate_dense = DiT21Proj::from_linear(
        Linear::from_weights(&gu_deq_bf16.slice_axis(0, 0, mlp_h as i64).unwrap(), None).unwrap(),
    );
    let up_dense = DiT21Proj::from_linear(
        Linear::from_weights(
            &gu_deq_bf16
                .slice_axis(0, mlp_h as i64, (mlp_h * 2) as i64)
                .unwrap(),
            None,
        )
        .unwrap(),
    );
    let (down_mx, down_dense) = make_mxfp8_pair(inner, mlp_h, 9705);
    let (standalone_mx, standalone_dense) = make_mxfp8_pair(256, inner, 9706);

    let nq = make_norm_bf16(head_dim, 0.1);
    let nk = make_norm_bf16(head_dim, 0.2);

    let mxfp8_block = QwenImage21TransformerBlock::new_fused_mxfp8(
        num_heads,
        head_dim,
        cfg.eps as f32,
        DiT21QkvProj::Fused(qkv_mx),
        RMSNorm::from_weight(nq.weight(), Some(cfg.eps)).unwrap(),
        RMSNorm::from_weight(nk.weight(), Some(cfg.eps)).unwrap(),
        out_mx,
        gu_mx,
        mlp_h as i64,
        down_mx,
    );
    let dense_block = QwenImage21TransformerBlock::new(
        num_heads,
        head_dim,
        cfg.eps as f32,
        DiT21QkvProj::Fused(qkv_dense),
        nq,
        nk,
        out_dense,
        gate_dense,
        up_dense,
        down_dense,
    );

    let text_norm_w = make_f32_vec(64, 0.5, 0.1, 0.0)
        .astype(DType::BFloat16)
        .unwrap();
    let cfg_eps = cfg.eps;
    let make_txt_in = || {
        QwenImage21TextProjection::new(
            &text_norm_w,
            make_dense_bf16(inner as i64, 64, 0.3),
            make_dense_bf16(inner as i64, inner as i64, 0.4),
            cfg_eps,
        )
        .unwrap()
    };

    let mxfp8_model = QwenImage21Transformer::new(
        cfg.clone(),
        DType::BFloat16,
        make_dense_bf16(inner as i64, 64, 0.1),
        make_txt_in(),
        make_dense_bf16(inner as i64, 256, 0.5),
        make_dense_bf16(inner as i64, inner as i64, 0.6),
        make_dense_bf16((inner * 4) as i64, inner as i64, 0.7),
        vec![mxfp8_block],
        make_dense_bf16(inner as i64, inner as i64, 0.8),
        make_dense_bf16(64, inner as i64, 0.9),
    )
    .unwrap()
    .with_force_non_nax(false);
    assert!(mxfp8_model.is_using_cuda_mxfp8());

    let dense_model = QwenImage21Transformer::new(
        cfg,
        DType::BFloat16,
        make_dense_bf16(inner as i64, 64, 0.1),
        make_txt_in(),
        make_dense_bf16(inner as i64, 256, 0.5),
        make_dense_bf16(inner as i64, inner as i64, 0.6),
        make_dense_bf16((inner * 4) as i64, inner as i64, 0.7),
        vec![dense_block],
        make_dense_bf16(inner as i64, inner as i64, 0.8),
        make_dense_bf16(64, inner as i64, 0.9),
    )
    .unwrap()
    .with_force_non_nax(true);

    let enc =
        MxArray::random_normal_seeded(&[1, 48, 64], 0.0, 0.5, Some(DType::BFloat16), 9721).unwrap();
    let target =
        MxArray::random_normal_seeded(&[1, 64, 64], 0.0, 0.5, Some(DType::BFloat16), 9722).unwrap();
    let img_shapes = [(8usize, 8usize)];
    let mut mask = vec![false; 48];
    mask.extend(std::iter::repeat_n(true, 16));

    let kv_dense = dense_model
        .prefill_prefix(&enc, None, &img_shapes, &mask)
        .unwrap();
    let sm_dense = dense_model.prepare_step_modulation(0.55).unwrap();
    let dense_out = to_f32(
        &dense_model
            .forward_step_cached(&target, &sm_dense, &kv_dense)
            .unwrap(),
    );

    let check_close = |tag: &str, got: &[f32], expected: &[f32]| {
        assert!(
            got.iter().all(|v| v.is_finite()),
            "{tag}: non-finite output"
        );
        let (max_d, mean_d, cos) = diff_stats(got, expected);
        let rl2 = rel_l2(got, expected);
        eprintln!(
            "[cuda_mxfp8_consistency] {tag}: rel_l2={rl2:.5} max_diff={max_d:.5} mean={mean_d:.5} cos={cos:.6}"
        );
        assert!(
            rl2 < 0.12 && cos > 0.99,
            "{tag} diverged from dense BF16 reference: rel_l2={rl2:.5}, max_diff={max_d:.5}, cos={cos:.6}"
        );
    };

    // 1. Default fast MXFP8 chain (`force_non_nax = false`, `CUDA_FAST=1`, `CUDA_MXFP8=1`).
    {
        let kv = mxfp8_model
            .prefill_prefix(&enc, None, &img_shapes, &mask)
            .unwrap();
        let sm = mxfp8_model.prepare_step_modulation(0.55).unwrap();
        let out = to_f32(&mxfp8_model.forward_step_cached(&target, &sm, &kv).unwrap());
        check_close("fast MXFP8 chain", &out, &dense_out);
    }

    // 2. `with_force_non_nax(true)` on a loaded `CudaMxfp8` model must bypass the fast chain,
    //    skip Sage prefix allocation, and still execute `CudaMxfp8` projections cleanly.
    let mxfp8_non_nax = mxfp8_model.with_force_non_nax(true);
    assert_eq!(mxfp8_non_nax.estimate_cuda_sage_prefix_cache_bytes(48), 0);
    {
        let kv = mxfp8_non_nax
            .prefill_prefix(&enc, None, &img_shapes, &mask)
            .expect("CudaMxfp8 prefill_prefix must succeed under with_force_non_nax(true)");
        let sm = mxfp8_non_nax.prepare_step_modulation(0.55).unwrap();
        let out = to_f32(
            &mxfp8_non_nax.forward_step_cached(&target, &sm, &kv).expect(
                "CudaMxfp8 forward_step_cached must succeed under with_force_non_nax(true)",
            ),
        );
        check_close("with_force_non_nax(true)", &out, &dense_out);
    }

    // 3. Disabling `MLX_QWEN_IMAGE_CUDA_FAST=0` and `MLX_QWEN_IMAGE_CUDA_MXFP8=0` AFTER weights
    //    are already loaded as `CudaMxfp8` must NOT break `DiT21Proj::CudaMxfp8::forward` or
    //    `forward_step_cached` (the loaded weights only exist in MXFP8 format).
    let _fast_off = Qwen21EnvVarGuard::set("MLX_QWEN_IMAGE_CUDA_FAST", "0");
    let _mxfp8_off = Qwen21EnvVarGuard::set("MLX_QWEN_IMAGE_CUDA_MXFP8", "0");
    {
        let x_3d = MxArray::random_normal_seeded(
            &[1, 17, inner as i64],
            0.0,
            0.5,
            Some(DType::BFloat16),
            9731,
        )
        .unwrap();
        let y_mx =
            to_f32(&standalone_mx.forward(&x_3d).expect(
                "DiT21Proj::CudaMxfp8::forward must succeed with MLX_QWEN_IMAGE_CUDA_FAST=0",
            ));
        let y_ref = to_f32(&standalone_dense.forward(&x_3d).unwrap());
        check_close("DiT21Proj::CudaMxfp8::forward (CUDA_FAST=0)", &y_mx, &y_ref);

        let kv = mxfp8_non_nax
            .prefill_prefix(&enc, None, &img_shapes, &mask)
            .expect("CudaMxfp8 prefill_prefix must succeed with MLX_QWEN_IMAGE_CUDA_FAST=0");
        let sm = mxfp8_non_nax.prepare_step_modulation(0.55).unwrap();
        let out = to_f32(
            &mxfp8_non_nax.forward_step_cached(&target, &sm, &kv).expect(
                "CudaMxfp8 forward_step_cached must succeed with MLX_QWEN_IMAGE_CUDA_FAST=0",
            ),
        );
        check_close(
            "forward_step_cached (CUDA_FAST=0, force_non_nax=true)",
            &out,
            &dense_out,
        );

        let mxfp8_fast_flag_false = mxfp8_non_nax.with_force_non_nax(false);
        let out_b = to_f32(
            &mxfp8_fast_flag_false
                .forward_step_cached(&target, &sm, &kv)
                .expect("CudaMxfp8 forward_step_cached must succeed with CUDA_FAST=0 & force_non_nax=false"),
        );
        check_close(
            "forward_step_cached (CUDA_FAST=0, force_non_nax=false)",
            &out_b,
            &dense_out,
        );
    }
}

// ============================================================================
// 4. `qwen3_vl` Fused `mlx_qwen_image_21_lm_qk_norm_mrope` Parity Test
// ============================================================================

#[test]
fn test_qwen3_vl_fused_lm_qk_norm_mrope_parity() {
    let cases = [
        // (batch, seq_len, hidden, num_heads, num_kv_heads, head_dim, mrope_section)
        (
            1i64,
            17i64,
            256i64,
            32usize,
            8usize,
            128usize,
            [24usize, 20, 20],
        ),
        (2, 13, 128, 8, 2, 64, [12, 10, 10]),
    ];

    for &(b, s, hidden, num_heads, num_kv_heads, head_dim, mrope_section) in &cases {
        let q_dim = (num_heads * head_dim) as i64;
        let kv_dim = (num_kv_heads * head_dim) as i64;

        let mut pos_data = Vec::with_capacity((3 * b * s) as usize);
        for axis in 0..3 {
            for bi in 0..b {
                for si in 0..s {
                    pos_data.push((si + axis * 3 + bi * 7) as i32);
                }
            }
        }
        let pos_ids = MxArray::from_int32(&pos_data, &[3, b, s]).unwrap();
        let (cos_half_f32, sin_half_f32) =
            compute_mrope_cos_sin_half_f32(&pos_ids, head_dim, 5_000_000.0, mrope_section).unwrap();

        for (dtype, tol) in [(DType::Float32, 1e-4_f32), (DType::BFloat16, 2.5e-2_f32)] {
            let (cos, sin) =
                compute_mrope_cos_sin(&pos_ids, head_dim, 5_000_000.0, mrope_section, dtype)
                    .unwrap();

            let wq = cast_if_needed(make_f32_mat(q_dim, hidden, 0.1, 0.04), dtype);
            let wk = cast_if_needed(make_f32_mat(kv_dim, hidden, 0.2, 0.04), dtype);
            let wv = cast_if_needed(make_f32_mat(kv_dim, hidden, 0.3, 0.04), dtype);
            let wo = cast_if_needed(make_f32_mat(hidden, q_dim, 0.4, 0.04), dtype);
            let w_qnorm = cast_if_needed(make_f32_vec(head_dim as i64, 0.5, 0.25, 1.2), dtype);
            let w_knorm = cast_if_needed(make_f32_vec(head_dim as i64, 0.6, 0.25, 0.8), dtype);
            let wqk = MxArray::concatenate(&wq, &wk, 0).unwrap();
            let wqkv = MxArray::concatenate_many(vec![&wq, &wk, &wv], Some(0)).unwrap();

            let attns = [
                (
                    "Split",
                    Qwen3VlAttention::new(
                        LinearProj::Standard(Linear::from_weights(&wq, None).unwrap()),
                        LinearProj::Standard(Linear::from_weights(&wk, None).unwrap()),
                        LinearProj::Standard(Linear::from_weights(&wv, None).unwrap()),
                        RMSNorm::from_weight(&w_qnorm, Some(1e-6)).unwrap(),
                        RMSNorm::from_weight(&w_knorm, Some(1e-6)).unwrap(),
                        LinearProj::Standard(Linear::from_weights(&wo, None).unwrap()),
                        num_heads,
                        num_kv_heads,
                        head_dim,
                    ),
                ),
                (
                    "FusedQk",
                    Qwen3VlAttention::new_fused_qk(
                        LinearProj::Standard(Linear::from_weights(&wqk, None).unwrap()),
                        LinearProj::Standard(Linear::from_weights(&wv, None).unwrap()),
                        RMSNorm::from_weight(&w_qnorm, Some(1e-6)).unwrap(),
                        RMSNorm::from_weight(&w_knorm, Some(1e-6)).unwrap(),
                        LinearProj::Standard(Linear::from_weights(&wo, None).unwrap()),
                        num_heads,
                        num_kv_heads,
                        head_dim,
                    ),
                ),
                (
                    "FusedQkv",
                    Qwen3VlAttention::new_fused_qkv(
                        LinearProj::Standard(Linear::from_weights(&wqkv, None).unwrap()),
                        RMSNorm::from_weight(&w_qnorm, Some(1e-6)).unwrap(),
                        RMSNorm::from_weight(&w_knorm, Some(1e-6)).unwrap(),
                        LinearProj::Standard(Linear::from_weights(&wo, None).unwrap()),
                        num_heads,
                        num_kv_heads,
                        head_dim,
                    ),
                ),
            ];

            let x = cast_if_needed(
                make_f32_mat(b * s, hidden, 0.9, 0.5)
                    .reshape(&[b, s, hidden])
                    .unwrap(),
                dtype,
            );

            for (label, attn) in &attns {
                let portable = attn.forward(&x, &cos, &sin).unwrap();
                let fused = attn
                    .forward_with_mrope_f32(&x, &cos, &sin, Some((&cos_half_f32, &sin_half_f32)))
                    .unwrap();
                let d = max_abs_diff(&portable, &fused);
                assert!(
                    d <= tol,
                    "Qwen3VlAttention fused vs portable mismatch ({label}, B={b}, S={s}, D={head_dim}, {dtype:?}): {d} > {tol}"
                );
            }
        }
    }
}

// ============================================================================
// 5. Real-Weight Smoke Tests (`#[ignore]`)
// ============================================================================

#[test]
#[ignore]
fn test_real_vae_21_rgba_256_encode_decode_smoke() {
    let Some(vae_path) =
        find_qwen_image_21_model_path("qwen-image-2.1/vae/diffusion_pytorch_model.safetensors")
    else {
        eprintln!(
            "skipping real VAE 2.1 test: qwen-image-2.1/vae/diffusion_pytorch_model.safetensors not found"
        );
        return;
    };
    let cfg_path = vae_path.parent().unwrap().join("config.json");

    assert!(
        is_qwen_image_21_vae_safetensors(&vae_path).unwrap(),
        "is_qwen_image_21_vae_safetensors must detect real 2.1 VAE"
    );
    let cfg = if cfg_path.exists() {
        QwenImage21VaeConfig::from_json_file(&cfg_path).unwrap()
    } else {
        QwenImage21VaeConfig::default()
    };

    let t_load = Instant::now();
    let vae = AutoencoderKLQwenImage21::from_safetensors(&vae_path, cfg).unwrap();
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    // Build a smooth 256×256 RGBA test image in [-1, 1] with distinct R, G, B gradients
    // and structured alpha (opaque center disc + smooth fade + transparent corners).
    let (h, w) = (256usize, 256usize);
    let mut img = vec![0.0_f32; h * w * 4];
    for y in 0..h {
        let fy = (y as f32) / ((h - 1) as f32);
        for x in 0..w {
            let fx = (x as f32) / ((w - 1) as f32);
            let dx = fx - 0.5;
            let dy = fy - 0.5;
            let dist = (dx * dx + dy * dy).sqrt();
            let r = (fx * 2.0 - 1.0) * 0.85;
            let g = (fy * 2.0 - 1.0) * 0.85;
            let b = ((fx + fy - 1.0) * 0.75).clamp(-1.0, 1.0);
            let a = if dist < 0.25 {
                1.0
            } else if dist > 0.45 {
                -1.0
            } else {
                1.0 - 2.0 * ((dist - 0.25) / 0.20)
            };
            let base = (y * w + x) * 4;
            img[base] = r;
            img[base + 1] = g;
            img[base + 2] = b;
            img[base + 3] = a;
        }
    }
    let rgba = MxArray::from_float32(&img, &[1, h as i64, w as i64, 4]).unwrap();

    let t_enc = Instant::now();
    let latents = vae.encode(&rgba).unwrap();
    latents.eval();
    let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(latents.shape().unwrap().as_ref(), &[1, 16, 16, 64]);

    let packed = pack_latents_21_nhwc(&latents).unwrap();
    assert_eq!(packed.shape().unwrap().as_ref(), &[1, 256, 64]);
    let unpacked = unpack_latents_21_nhwc(&packed, 16, 16).unwrap();

    let t_dec = Instant::now();
    let decoded = vae.decode(&unpacked).unwrap();
    decoded.eval();
    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(
        decoded.shape().unwrap().as_ref(),
        &[1, h as i64, w as i64, 4]
    );

    let dec_v = to_f32(&decoded);
    assert!(
        dec_v
            .iter()
            .all(|v| v.is_finite() && (-1.0..=1.0).contains(v))
    );

    let mut mse_rgb_opaque = 0.0_f64;
    let mut n_opaque = 0usize;
    let mut mse_rgb_trans = 0.0_f64;
    let mut n_trans = 0usize;
    let mut mse_rgb_all = 0.0_f64;
    let mut mse_alpha = 0.0_f64;
    for px in 0..(h * w) {
        let base = px * 4;
        let a_in = img[base + 3];
        let mut px_rgb_err = 0.0_f64;
        for c in 0..3 {
            let d = f64::from(dec_v[base + c] - img[base + c]);
            px_rgb_err += d * d;
        }
        mse_rgb_all += px_rgb_err;
        if a_in > 0.99 {
            mse_rgb_opaque += px_rgb_err;
            n_opaque += 1;
        } else if a_in < -0.99 {
            mse_rgb_trans += px_rgb_err;
            n_trans += 1;
        }
        let da = f64::from(dec_v[base + 3] - a_in);
        mse_alpha += da * da;
    }
    mse_rgb_all /= (h * w * 3) as f64;
    mse_rgb_opaque /= (n_opaque.max(1) * 3) as f64;
    mse_rgb_trans /= (n_trans.max(1) * 3) as f64;
    mse_alpha /= (h * w) as f64;
    // Dynamic range of [-1, 1] is 2.0 -> peak^2 = 4.0.
    let psnr_rgb_all = 10.0 * (4.0 / mse_rgb_all.max(1e-12)).log10();
    let psnr_rgb_opaque = 10.0 * (4.0 / mse_rgb_opaque.max(1e-12)).log10();
    let psnr_rgb_trans = 10.0 * (4.0 / mse_rgb_trans.max(1e-12)).log10();
    let psnr_alpha = 10.0 * (4.0 / mse_alpha.max(1e-12)).log10();

    let center_px = ((h / 2) * w + (w / 2)) * 4;
    let corner_px = 0usize;
    eprintln!(
        "[real_vae_21_smoke] load={load_ms:.1}ms, encode(256x256)={enc_ms:.1}ms, decode(256x256)={dec_ms:.1}ms, \
         PSNR_RGB(all={psnr_rgb_all:.2}dB, opaque={psnr_rgb_opaque:.2}dB, trans={psnr_rgb_trans:.2}dB), \
         PSNR_Alpha={psnr_alpha:.2}dB"
    );
    eprintln!(
        "[real_vae_21_smoke] center_in={:?} center_out={:?} | corner_in={:?} corner_out={:?}",
        &img[center_px..center_px + 4],
        &dec_v[center_px..center_px + 4],
        &img[corner_px..corner_px + 4],
        &dec_v[corner_px..corner_px + 4],
    );
    assert!(
        psnr_rgb_opaque > 28.0,
        "VAE 2.1 opaque RGB roundtrip PSNR too low: {psnr_rgb_opaque:.2}dB"
    );
    assert!(
        psnr_alpha > 25.0,
        "VAE 2.1 Alpha roundtrip PSNR too low: {psnr_alpha:.2}dB"
    );

    drop(vae);
    synchronize_and_clear_cache();
}

#[test]
#[ignore]
fn test_real_dit_21_q8_0_nax_vs_non_nax_1024_smoke() {
    let Some(gguf_path) =
        find_qwen_image_21_model_path("qwen-image-2.1-gguf/qwen-image-2.1-Q8_0.gguf")
    else {
        eprintln!(
            "skipping real DiT 2.1 Q8_0 test: qwen-image-2.1-gguf/qwen-image-2.1-Q8_0.gguf not found"
        );
        return;
    };

    assert!(
        is_qwen_image_21_transformer_gguf(&gguf_path).unwrap(),
        "is_qwen_image_21_transformer_gguf must detect real Qwen-Image 2.1 GGUF"
    );

    // 1024×1024 target -> 64×64 = 4096 latent tokens (1024 VLM slots); 64-token text prompt.
    let prompt_len = 64usize;
    let img_shapes = [(64usize, 64usize)];
    let target_tokens = 64 * 64;
    let mut img_mask_vlm = vec![false; prompt_len];
    img_mask_vlm.extend(std::iter::repeat_n(true, target_tokens / 4));

    let enc = MxArray::random_normal_seeded(
        &[1, prompt_len as i64, 4096],
        0.0,
        0.35,
        Some(DType::BFloat16),
        20261,
    )
    .unwrap();
    let latents_0 = MxArray::random_normal_seeded(
        &[1, target_tokens as i64, 64],
        0.0,
        1.0,
        Some(DType::BFloat16),
        20262,
    )
    .unwrap();
    let latents_1 = MxArray::random_normal_seeded(
        &[1, target_tokens as i64, 64],
        0.0,
        1.0,
        Some(DType::BFloat16),
        20263,
    )
    .unwrap();
    enc.eval();
    latents_0.eval();
    latents_1.eval();

    let run_mode = |label: &str, force_non_nax: bool| -> (Vec<f32>, Vec<f32>) {
        let t_load = Instant::now();
        let model =
            QwenImage21Transformer::from_gguf_with_force_non_nax(&gguf_path, None, force_non_nax)
                .unwrap();
        let load_secs = t_load.elapsed().as_secs_f64();
        assert_eq!(model.num_layers(), 32);
        if !force_non_nax && caps().metal_nax && !cuda_ops_available() {
            assert!(model.is_using_nax_splash(), "NAX mode must use SplashQ8");
        }
        if force_non_nax && metal_ops_available() && !cuda_ops_available() {
            assert!(
                model.is_using_sym_q8_simd(),
                "Non-NAX Metal mode must use SymQ8Simd"
            );
        }

        let t_prefill = Instant::now();
        let kv = model
            .prefill_prefix(&enc, None, &img_shapes, &img_mask_vlm)
            .unwrap();
        let kv_refs: Vec<&MxArray> = kv.layers.iter().flat_map(|(k, v)| [k, v]).collect();
        MxArray::eval_arrays_with_context(&kv_refs, "real_dit21_prefill_sync").unwrap();
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let t_s0 = Instant::now();
        let sm0 = model.prepare_step_modulation(1.0).unwrap();
        let out0 = model.forward_step_cached(&latents_0, &sm0, &kv).unwrap();
        out0.eval();
        let s0_ms = t_s0.elapsed().as_secs_f64() * 1000.0;

        let t_s1 = Instant::now();
        let sm1 = model.prepare_step_modulation(0.5).unwrap();
        let out1 = model.forward_step_cached(&latents_1, &sm1, &kv).unwrap();
        out1.eval();
        let s1_ms = t_s1.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(
            out0.shape().unwrap().as_ref(),
            &[1, target_tokens as i64, 64]
        );
        assert_eq!(
            out1.shape().unwrap().as_ref(),
            &[1, target_tokens as i64, 64]
        );
        let v0 = to_f32(&out0);
        let v1 = to_f32(&out1);
        assert!(
            v0.iter().all(|v| v.is_finite()),
            "{label} step0 has non-finite"
        );
        assert!(
            v1.iter().all(|v| v.is_finite()),
            "{label} step1 has non-finite"
        );

        eprintln!(
            "[real_dit_21_smoke:{label}] load={load_secs:.2}s, prefill(64)={prefill_ms:.1}ms, \
             step0(1024x1024)={s0_ms:.1}ms, step1(1024x1024)={s1_ms:.1}ms"
        );

        drop(kv);
        drop(model);
        synchronize_and_clear_cache();
        (v0, v1)
    };

    let (nax_v0, nax_v1) = run_mode("NAX", false);
    let (simd_v0, simd_v1) = run_mode("NonNAX_SymQ8Simd", true);

    let (max0, mean0, cos0) = diff_stats(&nax_v0, &simd_v0);
    let (max1, mean1, cos1) = diff_stats(&nax_v1, &simd_v1);
    eprintln!(
        "[real_dit_21_smoke:NAX_vs_NonNAX] step0: max={max0:.4} mean={mean0:.5} cos={cos0:.6} | \
         step1: max={max1:.4} mean={mean1:.5} cos={cos1:.6}"
    );
    assert!(
        cos0 > 0.98 && cos1 > 0.98,
        "NAX vs Non-NAX real DiT 2.1 outputs diverged: cos0={cos0:.6}, cos1={cos1:.6}"
    );
}

// ============================================================================
// 6. `pipeline_21`, `build_preview_21`, RGBA PNG/Thumbnail & Auto-Detection Tests
// ============================================================================

/// Write a minimal valid GGUF v3 file with string metadata KVs and optional F32 tensor headers
/// (padded with zero bytes for tensor payloads) for header-level pipeline auto-detection tests.
fn write_synthetic_gguf(path: &Path, string_kvs: &[(&str, &str)], f32_tensors: &[(&str, &[u64])]) {
    let mut buf = Vec::new();
    // Magic "GGUF", version 3, tensor_count, kv_count
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(f32_tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(string_kvs.len() as u64).to_le_bytes());

    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };

    for &(k, v) in string_kvs {
        push_str(&mut buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING = 8
        push_str(&mut buf, v);
    }

    let mut data_offset = 0u64;
    for &(name, dims) in f32_tensors {
        push_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32 = 0
        buf.extend_from_slice(&data_offset.to_le_bytes());
        let nbytes: u64 = dims.iter().product::<u64>() * 4;
        data_offset += nbytes.div_ceil(32) * 32;
    }

    // Align tensor data start to 32 bytes and append zero payload bytes.
    let pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + pad + data_offset as usize, 0u8);
    std::fs::write(path, buf).unwrap();
}

/// Write a tiny valid HuggingFace `tokenizer.json` WordLevel tokenizer into `dir`.
fn write_synthetic_tokenizer_dir(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let tok_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 3, "content": "<|vision_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 4, "content": "<|image_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 5, "content": "<|vision_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {
            "type": "WhitespaceSplit"
        },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": {
                "[UNK]": 0,
                "<|im_start|>": 1,
                "<|im_end|>": 2,
                "<|vision_start|>": 3,
                "<|image_pad|>": 4,
                "<|vision_end|>": 5,
                "system": 6,
                "Comprehend": 7,
                "and": 8,
                "analyze": 9,
                "the": 10,
                "provided": 11,
                "prompt.": 12,
                "user": 13,
                "assistant": 14
            },
            "unk_token": "[UNK]"
        }
    });
    std::fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_string_pretty(&tok_json).unwrap(),
    )
    .unwrap();
}

#[test]
fn test_pipeline_21_prompt_formatting_and_drop_prefix() {
    assert_eq!(
        QWEN_21_SYSTEM_PROMPT,
        "Comprehend and analyze the provided prompt."
    );
    assert_eq!(
        QWEN_21_SYSTEM_PREFIX,
        "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
    );

    // T2I formatting: normal prompt and empty prompt "" -> " ".
    assert_eq!(
        format_t2i_prompt_21("A neon dragon"),
        "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\nA neon dragon<|im_end|>\n<|im_start|>assistant\n"
    );
    assert_eq!(
        format_t2i_prompt_21(""),
        "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n <|im_end|>\n<|im_start|>assistant\n"
    );

    // Edit formatting: 1 image, 2 images (single space between tags, NO space before prompt), empty prompt, 0 images error.
    assert!(format_edit_prompt_21("edit", 0).is_err());
    assert_eq!(
        format_edit_prompt_21("Make it green", 1).unwrap(),
        "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n<image1><|vision_start|><|image_pad|><|vision_end|>Make it green<|im_end|>\n<|im_start|>assistant\n"
    );
    assert_eq!(
        format_edit_prompt_21("Combine both", 2).unwrap(),
        "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n<image1><|vision_start|><|image_pad|><|vision_end|> <image2><|vision_start|><|image_pad|><|vision_end|>Combine both<|im_end|>\n<|im_start|>assistant\n"
    );
    assert_eq!(
        format_edit_prompt_21("", 2).unwrap(),
        "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n<image1><|vision_start|><|image_pad|><|vision_end|> <image2><|vision_start|><|image_pad|><|vision_end|> <|im_end|>\n<|im_start|>assistant\n"
    );

    // Always test `compute_drop_prefix_21` on a synthetic WordLevel tokenizer.
    let tmp = std::env::temp_dir().join(format!("qwen21_tok_test_{}", uuid::Uuid::new_v4()));
    write_synthetic_tokenizer_dir(&tmp);
    let syn_tok = load_hf_tokenizer_from_dir(&tmp).unwrap();
    let syn_drop = compute_drop_prefix_21(&syn_tok).unwrap();
    assert!(syn_drop > 0, "drop_prefix must be > 0");
    let syn_full = syn_tok
        .encode(format_t2i_prompt_21("hello"), false)
        .unwrap();
    assert_eq!(
        syn_full.get_ids()[syn_drop],
        1,
        "first kept token after drop_prefix must be <|im_start|>"
    );
    let _ = std::fs::remove_dir_all(&tmp);

    // If the real Qwen3-VL processor tokenizer is present, verify the exact 14-token drop count.
    if let Some(real_tok_dir) = find_qwen_image_21_model_path("qwen-image-2.1/processor")
        && real_tok_dir.is_dir()
    {
        let tok = load_hf_tokenizer_from_dir(&real_tok_dir).unwrap();
        let drop_prefix = compute_drop_prefix_21(&tok).unwrap();
        assert_eq!(
            drop_prefix, 14,
            "official Qwen3-VL tokenizer must tokenize QWEN_21_SYSTEM_PREFIX to 14 tokens"
        );
        let full = tok.encode(format_t2i_prompt_21("test"), false).unwrap();
        assert_eq!(
            full.get_ids()[drop_prefix],
            151_644,
            "token at index 14 must be <|im_start|> (starting <|im_start|>user\\n)"
        );
    }
}

#[test]
fn test_pipeline_21_validation_and_cfg_no_norm_rescale() {
    // Dimensions must be multiples of 32 in 32..=4096.
    assert!(validate_output_dimensions_21(32, 32).is_ok());
    assert!(validate_output_dimensions_21(512, 768).is_ok());
    assert!(validate_output_dimensions_21(1024, 1024).is_ok());
    assert!(validate_output_dimensions_21(4096, 4096).is_ok());

    assert!(validate_output_dimensions_21(16, 32).is_err());
    assert!(validate_output_dimensions_21(32, 16).is_err());
    assert!(validate_output_dimensions_21(48, 32).is_err());
    assert!(validate_output_dimensions_21(32, 48).is_err());
    assert!(validate_output_dimensions_21(4128, 32).is_err());

    let gen_ok = QwenImageGenerateParams {
        prompt: "a test".to_string(),
        negative_prompt: None,
        width: 512,
        height: 512,
        steps: 20,
        true_cfg_scale: 1.0,
        seed: Some(42),
    };
    assert!(validate_generate_params_21(&gen_ok).is_ok());
    assert!(
        validate_generate_params_21(&QwenImageGenerateParams {
            width: 528, // multiple of 16, NOT 32 -> rejected for v2.1!
            ..gen_ok.clone()
        })
        .is_err()
    );

    let edit_ok = QwenImageEditParams {
        images: vec![vec![1, 2, 3, 4]],
        prompt: "edit".to_string(),
        negative_prompt: None,
        width: None,
        height: None,
        ref_image_area: None,
        steps: 20,
        true_cfg_scale: 1.0,
        seed: Some(42),
    };
    assert!(validate_edit_params_21(&edit_ok).is_ok());
    assert!(
        validate_edit_params_21(&QwenImageEditParams {
            width: Some(512),
            height: None,
            ..edit_ok.clone()
        })
        .is_ok()
    );
    assert!(
        validate_edit_params_21(&QwenImageEditParams {
            width: Some(500),
            height: None,
            ..edit_ok.clone()
        })
        .is_err()
    );
    assert!(
        validate_edit_params_21(&QwenImageEditParams {
            width: None,
            height: Some(528),
            ..edit_ok
        })
        .is_err()
    );

    // `apply_cfg_21`: exact `neg + scale * (pos - neg)` with NO guidance norm rescaling.
    let cond = MxArray::from_float32(&[3.0, 4.0, 0.0, 0.0], &[1, 1, 4]).unwrap();
    let neg = MxArray::from_float32(&[1.0, 0.0, 0.0, 0.0], &[1, 1, 4]).unwrap();
    let out = apply_cfg_21(&cond, &neg, 3.0).unwrap();
    let vals = out.to_float32_vec().unwrap();
    // Expected: [1 + 3*(3-1), 0 + 3*(4-0), 0, 0] = [7.0, 12.0, 0.0, 0.0]
    let expected = [7.0_f32, 12.0, 0.0, 0.0];
    for (g, e) in vals.iter().zip(expected.iter()) {
        assert!(
            (g - e).abs() < 1e-5,
            "apply_cfg_21 mismatch: got {g}, exp {e}"
        );
    }
}

#[test]
fn test_pipeline_21_rgba_png_and_thumbnail_encoding() {
    // 1. Transparent image (contains alpha = 0 and alpha = 128 < 245):
    //    PNG must be RGBA8; JPEG thumbnail must composite over white (255, 255, 255).
    let mut trans = RgbaImage::new(32, 32);
    for (x, y, px) in trans.enumerate_pixels_mut() {
        *px = if x < 16 && y < 16 {
            Rgba([255, 0, 0, 0]) // fully transparent red -> white in JPEG thumbnail
        } else if x >= 16 && y < 16 {
            Rgba([0, 0, 255, 255]) // opaque blue
        } else {
            Rgba([0, 200, 0, 128]) // ~50% green -> light green over white in JPEG thumbnail
        };
    }

    // Verify NHWC upload -> decode roundtrip preserves alpha.
    let nhwc = image_to_vae_21_nhwc(&DynamicImage::ImageRgba8(trans.clone())).unwrap();
    assert_eq!(nhwc.dtype().unwrap(), DType::Float32);
    assert_eq!(nhwc.shape().unwrap().as_ref(), &[1, 32, 32, 4]);
    let roundtrip_rgba = vae_21_nhwc_to_rgba(&nhwc).unwrap();
    assert_eq!(roundtrip_rgba.dimensions(), (32, 32));
    for (a, b) in trans.as_raw().iter().zip(roundtrip_rgba.as_raw().iter()) {
        assert!(a.abs_diff(*b) <= 1, "RGBA roundtrip drift > 1: {a} vs {b}");
    }

    let (png_trans, is_rgba) = encode_rgba_or_rgb_png(&trans).unwrap();
    assert!(is_rgba, "image with alpha < 245 must encode as RGBA8");
    let decoded_trans = image::load_from_memory(&png_trans).unwrap();
    assert_eq!(decoded_trans.color(), ColorType::Rgba8);
    assert_eq!(decoded_trans.to_rgba8().get_pixel(4, 4)[3], 0);
    assert_eq!(decoded_trans.to_rgba8().get_pixel(24, 4)[3], 255);
    assert_eq!(decoded_trans.to_rgba8().get_pixel(8, 24)[3], 128);

    // Also test `vae_21_nhwc_to_png` convenience wrapper.
    let png_from_nhwc = vae_21_nhwc_to_png(&nhwc).unwrap();
    assert_eq!(
        image::load_from_memory(&png_from_nhwc).unwrap().color(),
        ColorType::Rgba8
    );

    // Verify JPEG thumbnail composites transparent pixels over pure white.
    let (png2, thumb_trans) = encode_rgba_png_and_thumbnail(&trans).unwrap();
    assert_eq!(
        image::load_from_memory(&png2).unwrap().color(),
        ColorType::Rgba8
    );
    let thumb_img = image::load_from_memory(&thumb_trans).unwrap().to_rgb8();
    assert_eq!(thumb_img.dimensions(), (32, 32));
    let tl = thumb_img.get_pixel(4, 4);
    assert!(
        tl[0] > 240 && tl[1] > 240 && tl[2] > 240,
        "transparent top-left must composite over white in JPEG thumbnail, got {tl:?}"
    );
    let tr = thumb_img.get_pixel(24, 4);
    assert!(
        tr[0] < 20 && tr[1] < 20 && tr[2] > 230,
        "opaque blue top-right must stay blue in JPEG thumbnail, got {tr:?}"
    );

    // 2. Opaque image with near-255 alpha (245..=255):
    //    Must strip alpha and encode crisp RGB8 PNG (NO alpha channel, NO white blending).
    let mut opaque = RgbaImage::new(32, 32);
    for (x, _y, px) in opaque.enumerate_pixels_mut() {
        let a = if x < 16 { 245 } else { 255 };
        *px = Rgba([20, 40, 60, a]);
    }
    let (png_opaque, is_rgba_opaque) = encode_rgba_or_rgb_png(&opaque).unwrap();
    assert!(!is_rgba_opaque, "all alpha >= 245 must encode as RGB8");
    let decoded_opaque = image::load_from_memory(&png_opaque).unwrap();
    assert_eq!(decoded_opaque.color(), ColorType::Rgb8);
    let px = decoded_opaque.to_rgb8().get_pixel(4, 4).0;
    assert_eq!(
        px,
        [20, 40, 60],
        "opaque RGB8 encoding must keep exact RGB without white-blending"
    );
}

#[test]
fn test_pipeline_21_transparent_thumbnail_has_zero_alpha0_rgb_bleed() {
    // Regression test for transparent thumbnail halo: downscaling straight-alpha RGBA before
    // white-compositing leaks arbitrary RGB values stored under `alpha == 0` pixels across
    // opaque boundaries when the image exceeds 768px (triggering thumbnail downscaling).
    let build_1024 = |transparent_rgb: [u8; 3]| -> RgbaImage {
        let mut img = RgbaImage::new(1024, 1024);
        for (x, y, px) in img.enumerate_pixels_mut() {
            let in_fg = (256..768).contains(&x) && (256..768).contains(&y);
            *px = if in_fg {
                Rgba([20, 60, 220, 255])
            } else {
                Rgba([
                    transparent_rgb[0],
                    transparent_rgb[1],
                    transparent_rgb[2],
                    0,
                ])
            };
        }
        img
    };

    let img_red_bg = build_1024([255, 0, 0]);
    let img_green_bg = build_1024([0, 255, 0]);
    let img_black_bg = build_1024([0, 0, 0]);

    let (_png_r, thumb_r) = encode_rgba_png_and_thumbnail(&img_red_bg).unwrap();
    let (_png_g, thumb_g) = encode_rgba_png_and_thumbnail(&img_green_bg).unwrap();
    let (_png_k, thumb_k) = encode_rgba_png_and_thumbnail(&img_black_bg).unwrap();

    assert_eq!(
        thumb_r, thumb_g,
        "changing RGB under alpha==0 pixels must not alter the downscaled JPEG thumbnail"
    );
    assert_eq!(
        thumb_r, thumb_k,
        "changing RGB under alpha==0 pixels must produce 100% identical JPEG thumbnail bytes"
    );

    let decoded = image::load_from_memory(&thumb_r).unwrap();
    assert_eq!((decoded.width(), decoded.height()), (768, 768));
}

#[test]
fn test_build_preview_21_dimensions_and_white_compositing() {
    assert_eq!(PREVIEW_LATENT_SIDE_21, 24);
    assert_eq!(preview_latent_dims_with_max(64, 64, 24), (24, 24));
    assert_eq!(preview_latent_dims_21(64, 64), (24, 24));
    assert_eq!(preview_latent_dims_21(32, 64), (12, 24));
    assert_eq!(preview_latent_dims_21(64, 32), (24, 12));
    assert_eq!(preview_latent_dims_21(16, 16), (16, 16));

    // Build a tiny synthetic AutoencoderKLQwenImage21 (z_dim=4, 16x spatial) and run `build_preview_21`.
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
        latents_mean: vec![0.0; 4],
        latents_std: vec![1.0; 4],
    };
    let mut b = SyntheticVae21Builder::new(DType::Float32);
    let z = cfg.z_dim as usize;
    b.add_conv("quant_conv", z * 2, z * 2, 1);
    b.add_conv("post_quant_conv", z, z, 1);
    let enc_dims: Vec<usize> = std::iter::once(cfg.base_dim as usize)
        .chain(cfg.dim_mult.iter().map(|&m| (cfg.base_dim * m) as usize))
        .collect();
    b.add_conv("encoder.conv_in", enc_dims[0], 4, 3);
    for i in 0..cfg.dim_mult.len() {
        let mut cur = enc_dims[i];
        let out_c = enc_dims[i + 1];
        for r in 0..cfg.num_res_blocks {
            b.add_res(&format!("encoder.down_blocks.{i}.resnets.{r}"), cur, out_c);
            cur = out_c;
        }
        if i + 1 < cfg.dim_mult.len() {
            b.add_conv(
                &format!("encoder.down_blocks.{i}.downsampler.resample.1"),
                out_c,
                out_c,
                3,
            );
        }
    }
    let enc_last = *enc_dims.last().unwrap();
    b.add_mid("encoder.mid_block", enc_last);
    b.add_gamma("encoder.norm_out.gamma", enc_last, true);
    b.add_conv("encoder.conv_out", z * 2, enc_last, 3);

    let dec_dims: Vec<usize> =
        std::iter::once((cfg.decoder_base_dim * *cfg.dim_mult.last().unwrap()) as usize)
            .chain(
                cfg.dim_mult
                    .iter()
                    .rev()
                    .map(|&m| (cfg.decoder_base_dim * m) as usize),
            )
            .collect();
    b.add_conv("decoder.conv_in", dec_dims[0], z, 3);
    b.add_mid("decoder.mid_block", dec_dims[0]);
    for i in 0..cfg.dim_mult.len() {
        let mut cur = dec_dims[i];
        let out_c = dec_dims[i + 1];
        for r in 0..=cfg.num_res_blocks {
            b.add_res(&format!("decoder.up_blocks.{i}.resnets.{r}"), cur, out_c);
            cur = out_c;
        }
        if i + 1 < cfg.dim_mult.len() {
            b.add_conv(
                &format!("decoder.up_blocks.{i}.upsampler.resample.1"),
                out_c,
                out_c,
                3,
            );
        }
    }
    let dec_last = *dec_dims.last().unwrap();
    b.add_gamma("decoder.norm_out.gamma", dec_last, true);
    b.add_conv("decoder.conv_out", 4, dec_last, 3);

    let vae = AutoencoderKLQwenImage21::from_tensors(b.tensors, cfg).unwrap();

    // Source 512x512 -> 32x32 latents (> 24), downsampled to 24x24 latents -> 384x384 RGB preview!
    let latents =
        MxArray::random_normal_seeded(&[1, 32 * 32, 4], 0.0, 0.5, Some(DType::Float32), 1).unwrap();
    let pred =
        MxArray::random_normal_seeded(&[1, 32 * 32, 4], 0.0, 0.5, Some(DType::Float32), 2).unwrap();
    let preview_arr = build_preview_21(&vae, &latents, &pred, 0.5, 512, 512).unwrap();
    assert_eq!(preview_arr.dtype().unwrap(), DType::Uint8);
    assert_eq!(preview_arr.shape().unwrap().as_ref(), &[1, 384, 384, 3]);

    let preview = encode_preview(&preview_arr).unwrap();
    assert_eq!((preview.width, preview.height), (384, 384));
    let decoded = image::load_from_memory(&preview.jpeg).unwrap();
    assert_eq!((decoded.width(), decoded.height()), (384, 384));
}

#[test]
fn test_pipeline_21_auto_detection_and_mismatch_errors() {
    let tmp = std::env::temp_dir().join(format!("qwen21_autodetect_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&tmp).unwrap();

    let tok_dir = tmp.join("processor");
    write_synthetic_tokenizer_dir(&tok_dir);

    let dit_21_gguf = tmp.join("dit_21.gguf");
    write_synthetic_gguf(&dit_21_gguf, &[], &[("modulation.1.weight", &[8, 8])]);

    let dit_v1_gguf = tmp.join("dit_v1.gguf");
    write_synthetic_gguf(
        &dit_v1_gguf,
        &[],
        &[("transformer_blocks.0.img_mod.1.weight", &[8, 8])],
    );

    let te_qwen3_vl = tmp.join("qwen3vl.gguf");
    write_synthetic_gguf(&te_qwen3_vl, &[("general.architecture", "qwen3vl")], &[]);

    let te_qwen2 = tmp.join("qwen2.gguf");
    write_synthetic_gguf(&te_qwen2, &[("general.architecture", "qwen2")], &[]);

    let vae_21_st = tmp.join("vae_21.safetensors");
    {
        let mut map = HashMap::new();
        map.insert(
            "decoder.conv_in.weight".to_string(),
            MxArray::zeros(&[4, 64, 3, 3], Some(DType::Float32)).unwrap(),
        );
        map.insert(
            "decoder.conv_out.weight".to_string(),
            MxArray::zeros(&[4, 4, 3, 3], Some(DType::Float32)).unwrap(),
        );
        save_safetensors(&vae_21_st, &mut map, None).unwrap();
    }

    let vae_v1_st = tmp.join("vae_v1.safetensors");
    {
        let mut map = HashMap::new();
        map.insert(
            "decoder.conv_in.weight".to_string(),
            MxArray::zeros(&[4, 16, 1, 3, 3], Some(DType::Float32)).unwrap(),
        );
        map.insert(
            "decoder.conv_out.weight".to_string(),
            MxArray::zeros(&[3, 4, 1, 3, 3], Some(DType::Float32)).unwrap(),
        );
        save_safetensors(&vae_v1_st, &mut map, None).unwrap();
    }

    let dummy_lora = tmp.join("dummy_lora.safetensors");
    std::fs::write(&dummy_lora, b"placeholder").unwrap();

    let base_cfg = QwenImagePipelineConfig {
        transformer_path: dit_21_gguf.clone(),
        text_encoder_path: te_qwen3_vl.clone(),
        mmproj_path: None,
        vae_path: vae_21_st.clone(),
        tokenizer_dir: tok_dir.clone(),
        lora_path: None,
        lora_strength: 1.0,
        lightning: false,
        offload: true,
        transformer_config_path: None,
        vae_config_path: None,
        scheduler_config_path: None,
    };

    // 1. Valid v2.1 bundle in offload mode auto-detects v2.1 and succeeds!
    let pipe_21 = QwenImagePipeline::load(base_cfg.clone()).unwrap();
    assert!(pipe_21.is_v21());
    assert!(pipe_21.is_edit_model());
    assert!(!pipe_21.has_lora());
    assert!(!pipe_21.is_lightning());

    // 2. Valid v1 bundle in offload mode auto-detects v1 (`is_v21() == false`).
    let pipe_v1 = QwenImagePipeline::load(QwenImagePipelineConfig {
        transformer_path: dit_v1_gguf,
        text_encoder_path: te_qwen2.clone(),
        vae_path: vae_v1_st.clone(),
        ..base_cfg.clone()
    })
    .unwrap();
    assert!(!pipe_v1.is_v21());
    assert!(!pipe_v1.is_edit_model());

    // 3. v2.1 transformer + non-Qwen3-VL text encoder -> descriptive InvalidArg.
    let err_te = QwenImagePipeline::load(QwenImagePipelineConfig {
        text_encoder_path: te_qwen2,
        ..base_cfg.clone()
    })
    .err()
    .expect("must reject non-Qwen3-VL text encoder for v2.1");
    assert_eq!(err_te.status, napi::Status::InvalidArg);
    assert!(
        err_te.reason.contains("Qwen3-VL"),
        "unexpected error message: {}",
        err_te.reason
    );

    // 4. v2.1 transformer + v1 VAE -> descriptive InvalidArg.
    let err_vae = QwenImagePipeline::load(QwenImagePipelineConfig {
        vae_path: vae_v1_st,
        ..base_cfg.clone()
    })
    .err()
    .expect("must reject v1 VAE for v2.1");
    assert_eq!(err_vae.status, napi::Status::InvalidArg);
    assert!(
        err_vae.reason.contains("RGBA VAE"),
        "unexpected error message: {}",
        err_vae.reason
    );

    // 5. v2.1 + LoRA -> descriptive InvalidArg.
    let err_lora = QwenImagePipeline::load(QwenImagePipelineConfig {
        lora_path: Some(dummy_lora),
        ..base_cfg.clone()
    })
    .err()
    .expect("must reject lora_path for v2.1");
    assert_eq!(err_lora.status, napi::Status::InvalidArg);
    assert!(
        err_lora.reason.contains("LoRA"),
        "unexpected error message: {}",
        err_lora.reason
    );

    // 6. v2.1 + lightning: true -> descriptive InvalidArg.
    let err_lightning = QwenImagePipeline::load(QwenImagePipelineConfig {
        lightning: true,
        ..base_cfg.clone()
    })
    .err()
    .expect("must reject lightning=true for v2.1");
    assert_eq!(err_lightning.status, napi::Status::InvalidArg);
    assert!(
        err_lightning.reason.contains("lightning"),
        "unexpected error message: {}",
        err_lightning.reason
    );

    // 7. Offload mode validates mmproj family, required tensor descriptors, and tensor payload bounds
    //    so a truncated download triggers the server's create-only fallback instead of advertising
    //    broken edit support.
    let write_mmproj =
        |path: &Path, projector_type: &str, include_mm2: bool, truncate_tail: usize| {
            let mut buf = Vec::new();
            let mut tensors: Vec<(&str, &[u64])> = vec![
                ("v.patch_embd.weight", &[4, 4]),
                ("v.position_embd.weight", &[4, 4]),
                ("v.blk.0.ln1.weight", &[4]),
                ("v.blk.0.ln2.weight", &[4]),
                ("v.blk.0.attn_qkv.weight", &[12, 4]),
                ("v.blk.0.attn_out.weight", &[4, 4]),
                ("v.blk.0.ffn_up.weight", &[8, 4]),
                ("v.blk.0.ffn_down.weight", &[4, 8]),
                ("v.post_ln.weight", &[4]),
                ("mm.0.weight", &[4, 4]),
            ];
            if include_mm2 {
                tensors.push(("mm.2.weight", &[4, 4]));
            }
            buf.extend_from_slice(b"GGUF");
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
            buf.extend_from_slice(&5u64.to_le_bytes()); // 5 metadata KVs
            let push_str = |b: &mut Vec<u8>, s: &str| {
                b.extend_from_slice(&(s.len() as u64).to_le_bytes());
                b.extend_from_slice(s.as_bytes());
            };
            // 1. general.architecture = "clip"
            push_str(&mut buf, "general.architecture");
            buf.extend_from_slice(&8u32.to_le_bytes());
            push_str(&mut buf, "clip");
            // 2. clip.has_vision_encoder = true
            push_str(&mut buf, "clip.has_vision_encoder");
            buf.extend_from_slice(&7u32.to_le_bytes());
            buf.push(1u8);
            // 3. clip.projector_type
            push_str(&mut buf, "clip.projector_type");
            buf.extend_from_slice(&8u32.to_le_bytes());
            push_str(&mut buf, projector_type);
            // 4. clip.vision.block_count = 1
            push_str(&mut buf, "clip.vision.block_count");
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&1u32.to_le_bytes());
            // 5. clip.vision.is_deepstack_layers = [false]
            push_str(&mut buf, "clip.vision.is_deepstack_layers");
            buf.extend_from_slice(&9u32.to_le_bytes()); // GGUF_TYPE_ARRAY
            buf.extend_from_slice(&7u32.to_le_bytes()); // elem = BOOL
            buf.extend_from_slice(&1u64.to_le_bytes()); // len = 1
            buf.push(0u8);

            let mut data_offset = 0u64;
            for &(name, dims) in &tensors {
                push_str(&mut buf, name);
                buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for &d in dims {
                    buf.extend_from_slice(&d.to_le_bytes());
                }
                buf.extend_from_slice(&0u32.to_le_bytes()); // F32
                buf.extend_from_slice(&data_offset.to_le_bytes());
                let nbytes: u64 = dims.iter().product::<u64>() * 4;
                data_offset += nbytes.div_ceil(32) * 32;
            }
            let pad = (32 - (buf.len() % 32)) % 32;
            let full_len = buf.len() + pad + data_offset as usize;
            buf.resize(full_len.saturating_sub(truncate_tail), 0u8);
            std::fs::write(path, buf).unwrap();
        };

    let valid_mmproj = tmp.join("mmproj-valid.gguf");
    write_mmproj(&valid_mmproj, "qwen3vl_merger", true, 0);
    let pipe_with_mmproj = QwenImagePipeline::load(QwenImagePipelineConfig {
        mmproj_path: Some(valid_mmproj.clone()),
        ..base_cfg.clone()
    })
    .unwrap();
    assert!(pipe_with_mmproj.is_v21());

    // Complete header + tensor table, payload truncated by 16 bytes -> must fail offload load.
    let truncated_mmproj = tmp.join("mmproj-truncated-payload.gguf");
    write_mmproj(&truncated_mmproj, "qwen3vl_merger", true, 16);
    assert!(
        QwenImagePipeline::load(QwenImagePipelineConfig {
            mmproj_path: Some(truncated_mmproj),
            ..base_cfg.clone()
        })
        .is_err(),
        "offload load must reject mmproj with truncated tensor payload"
    );

    // Missing required tensor -> must fail offload load.
    let missing_tensor_mmproj = tmp.join("mmproj-missing-mm2.gguf");
    write_mmproj(&missing_tensor_mmproj, "qwen3vl_merger", false, 0);
    assert!(
        QwenImagePipeline::load(QwenImagePipelineConfig {
            mmproj_path: Some(missing_tensor_mmproj),
            ..base_cfg.clone()
        })
        .is_err(),
        "offload load must reject mmproj missing required tensors"
    );

    // Legacy Qwen2.5-VL projector -> must fail offload load.
    let legacy_mmproj = tmp.join("mmproj-legacy.gguf");
    write_mmproj(&legacy_mmproj, "qwen2.5vl_merger", true, 0);
    let err_legacy = QwenImagePipeline::load(QwenImagePipelineConfig {
        mmproj_path: Some(legacy_mmproj),
        ..base_cfg.clone()
    })
    .err()
    .expect("offload load must reject incompatible clip.projector_type");
    assert!(
        err_legacy.reason.contains("vision projector") && err_legacy.reason.contains("mmproj"),
        "expected vision projector + mmproj context, got: {}",
        err_legacy.reason
    );

    // 8. Intact CLIP metadata (`general.architecture = "clip"`, `clip.has_vision_encoder = true`,
    //    `tensor_count = 1`) whose tensor descriptors end early (EOF before tensor name):
    //    `QwenImage21Pipeline::load` (offload) and `load_vision_from_gguf` MUST wrap the parse
    //    error with explicit `"vision projector"` and `"mmproj"` context so the server's
    //    create-only fallback triggers, while text-encoder errors MUST NOT be tagged as projector.
    let truncated_desc_mmproj = tmp.join("mmproj-truncated-descriptors.gguf");
    {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count = 1
        buf.extend_from_slice(&2u64.to_le_bytes()); // metadata_kv_count = 2
        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "clip");
        push_str(&mut buf, "clip.has_vision_encoder");
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(1u8);
        // EOF immediately before the 1st tensor descriptor's name.
        std::fs::write(&truncated_desc_mmproj, buf).unwrap();
    }

    let err_trunc_desc = QwenImage21Pipeline::load(QwenImagePipelineConfig {
        mmproj_path: Some(truncated_desc_mmproj.clone()),
        ..base_cfg.clone()
    })
    .err()
    .expect("offload load must reject mmproj with truncated tensor descriptors");
    assert!(
        err_trunc_desc.reason.contains("vision projector")
            && err_trunc_desc.reason.contains("mmproj"),
        "mmproj truncated tensor descriptor error must include vision projector + mmproj context, got: {}",
        err_trunc_desc.reason
    );

    let err_load_vision =
        load_vision_from_gguf(&truncated_desc_mmproj, &Qwen3VlVisionConfig::default())
            .err()
            .expect("load_vision_from_gguf must fail on truncated tensor descriptors");
    assert!(
        err_load_vision.reason.contains("vision projector")
            && err_load_vision.reason.contains("mmproj"),
        "load_vision_from_gguf error must include vision projector + mmproj context, got: {}",
        err_load_vision.reason
    );

    // Text encoder GGUF error MUST NOT be misclassified as a vision projector error.
    let truncated_lm = tmp.join("lm-truncated-descriptors.gguf");
    {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count = 1
        buf.extend_from_slice(&1u64.to_le_bytes()); // metadata_kv_count = 1
        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "qwen3vl");
        std::fs::write(&truncated_lm, buf).unwrap();
    }
    let err_lm = Qwen3VlEncoder::from_gguf(&truncated_lm, Some(&valid_mmproj))
        .err()
        .expect("Qwen3VlEncoder::from_gguf must fail on truncated LM GGUF");
    let lm_reason_lower = err_lm.reason.to_ascii_lowercase();
    assert!(
        !lm_reason_lower.contains("vision projector") && !lm_reason_lower.contains("mmproj"),
        "text encoder load error must NOT be tagged as vision projector / mmproj, got: {}",
        err_lm.reason
    );

    // Offload pipeline initialization must also reject a text encoder truncated after
    // `general.architecture == "qwen3vl"` rather than deferring the failure to inference.
    let err_lm_offload = QwenImage21Pipeline::load(QwenImagePipelineConfig {
        text_encoder_path: truncated_lm.clone(),
        ..base_cfg
    })
    .err()
    .expect("offload load must reject text encoder with truncated GGUF tensor descriptors");
    let lm_offload_lower = err_lm_offload.reason.to_ascii_lowercase();
    assert!(
        !lm_offload_lower.contains("vision projector") && !lm_offload_lower.contains("mmproj"),
        "offload text encoder error must NOT be tagged as vision projector / mmproj, got: {}",
        err_lm_offload.reason
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_edit_preflight_rejects_over_128mp_before_decode_in_v21_and_v1() {
    let png_crc32 = |bytes: &[u8]| -> u32 {
        let mut crc: u32 = 0xFFFF_FFFF;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if (crc & 1) != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    };
    let craft_header_only_png = |width: u32, height: u32| -> Vec<u8> {
        let mut out = Vec::with_capacity(45);
        out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        out.extend_from_slice(&13u32.to_be_bytes());
        let mut ihdr = Vec::with_capacity(17);
        ihdr.extend_from_slice(b"IHDR");
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.push(8);
        ihdr.push(2);
        ihdr.push(0);
        ihdr.push(0);
        ihdr.push(0);
        let crc = png_crc32(&ihdr);
        out.extend_from_slice(&ihdr);
        out.extend_from_slice(&crc.to_be_bytes());
        out.extend_from_slice(&4u32.to_be_bytes());
        out.extend_from_slice(b"IDAT");
        out
    };

    let tmp = std::env::temp_dir().join(format!("qwen_edit_preflight_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&tmp).unwrap();

    let tok_dir = tmp.join("processor");
    write_synthetic_tokenizer_dir(&tok_dir);

    let dit_21_gguf = tmp.join("dit_21.gguf");
    write_synthetic_gguf(&dit_21_gguf, &[], &[("modulation.1.weight", &[8, 8])]);

    let dit_v1_gguf = tmp.join("dit_v1.gguf");
    write_synthetic_gguf(
        &dit_v1_gguf,
        &[],
        &[("transformer_blocks.0.img_mod.1.weight", &[8, 8])],
    );

    let te_qwen3_vl = tmp.join("qwen3vl.gguf");
    write_synthetic_gguf(&te_qwen3_vl, &[("general.architecture", "qwen3vl")], &[]);

    let te_qwen2 = tmp.join("qwen2.gguf");
    write_synthetic_gguf(&te_qwen2, &[("general.architecture", "qwen2")], &[]);

    let vae_21_st = tmp.join("vae_21.safetensors");
    {
        let mut map = HashMap::new();
        map.insert(
            "decoder.conv_in.weight".to_string(),
            MxArray::zeros(&[4, 64, 3, 3], Some(DType::Float32)).unwrap(),
        );
        map.insert(
            "decoder.conv_out.weight".to_string(),
            MxArray::zeros(&[4, 4, 3, 3], Some(DType::Float32)).unwrap(),
        );
        save_safetensors(&vae_21_st, &mut map, None).unwrap();
    }

    let vae_v1_st = tmp.join("vae_v1.safetensors");
    {
        let mut map = HashMap::new();
        map.insert(
            "decoder.conv_in.weight".to_string(),
            MxArray::zeros(&[4, 16, 1, 3, 3], Some(DType::Float32)).unwrap(),
        );
        map.insert(
            "decoder.conv_out.weight".to_string(),
            MxArray::zeros(&[3, 4, 1, 3, 3], Some(DType::Float32)).unwrap(),
        );
        save_safetensors(&vae_v1_st, &mut map, None).unwrap();
    }

    // Minimal valid Qwen3-VL mmproj GGUF (passes offload load validation).
    let valid_mmproj = tmp.join("mmproj-valid.gguf");
    {
        let mut buf = Vec::new();
        let tensors: Vec<(&str, &[u64])> = vec![
            ("v.patch_embd.weight", &[4, 4]),
            ("v.position_embd.weight", &[4, 4]),
            ("v.blk.0.ln1.weight", &[4]),
            ("v.blk.0.ln2.weight", &[4]),
            ("v.blk.0.attn_qkv.weight", &[12, 4]),
            ("v.blk.0.attn_out.weight", &[4, 4]),
            ("v.blk.0.ffn_up.weight", &[8, 4]),
            ("v.blk.0.ffn_down.weight", &[4, 8]),
            ("v.post_ln.weight", &[4]),
            ("mm.0.weight", &[4, 4]),
            ("mm.2.weight", &[4, 4]),
        ];
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&5u64.to_le_bytes());
        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "clip");
        push_str(&mut buf, "clip.has_vision_encoder");
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(1u8);
        push_str(&mut buf, "clip.projector_type");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "qwen3vl_merger");
        push_str(&mut buf, "clip.vision.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        push_str(&mut buf, "clip.vision.is_deepstack_layers");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.push(0u8);
        let mut data_offset = 0u64;
        for &(name, dims) in &tensors {
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&data_offset.to_le_bytes());
            let nbytes: u64 = dims.iter().product::<u64>() * 4;
            data_offset += nbytes.div_ceil(32) * 32;
        }
        let pad = (32 - (buf.len() % 32)) % 32;
        buf.resize(buf.len() + pad + data_offset as usize, 0u8);
        std::fs::write(&valid_mmproj, buf).unwrap();
    }

    let mut pipe_21 = QwenImagePipeline::load(QwenImagePipelineConfig {
        transformer_path: dit_21_gguf,
        text_encoder_path: te_qwen3_vl,
        mmproj_path: Some(valid_mmproj.clone()),
        vae_path: vae_21_st,
        tokenizer_dir: tok_dir.clone(),
        lora_path: None,
        lora_strength: 1.0,
        lightning: false,
        offload: true,
        transformer_config_path: None,
        vae_config_path: None,
        scheduler_config_path: None,
    })
    .unwrap();
    assert!(pipe_21.is_v21());

    let mut pipe_v1 = QwenImagePipeline::load(QwenImagePipelineConfig {
        transformer_path: dit_v1_gguf,
        text_encoder_path: te_qwen2,
        mmproj_path: Some(valid_mmproj),
        vae_path: vae_v1_st,
        tokenizer_dir: tok_dir,
        lora_path: None,
        lora_strength: 1.0,
        lightning: false,
        offload: true,
        transformer_config_path: None,
        vae_config_path: None,
        scheduler_config_path: None,
    })
    .unwrap();
    assert!(!pipe_v1.is_v21());

    // 5 x 6000x5000 = 150 MP > 128 MP (each is 30 MP <= 32 MP, header-only with NO pixel body).
    // If either pipeline attempted full pixel decode before the cumulative budget check, it would
    // fail on image 0 with `image_processing_error:` instead of `cumulative decoded pixels exceed max`.
    let over_budget_images = vec![craft_header_only_png(6000, 5000); 5];
    let params = QwenImageEditParams {
        images: over_budget_images,
        prompt: "edit".to_string(),
        negative_prompt: None,
        width: Some(512),
        height: Some(512),
        ref_image_area: None,
        steps: 1,
        true_cfg_scale: 1.0,
        seed: Some(1),
    };

    let err_21 = pipe_21
        .edit(params.clone())
        .expect_err("v2.1 edit must reject >128 MP in header preflight");
    assert_eq!(err_21.status, napi::Status::InvalidArg);
    assert!(
        err_21
            .reason
            .contains("cumulative decoded pixels exceed max"),
        "v2.1 edit should reject cumulative pixels before decoding body, got: {}",
        err_21.reason
    );

    let err_v1 = pipe_v1
        .edit(params)
        .expect_err("v1 edit must reject >128 MP in header preflight");
    assert_eq!(err_v1.status, napi::Status::InvalidArg);
    assert!(
        err_v1
            .reason
            .contains("cumulative decoded pixels exceed max"),
        "v1 edit should reject cumulative pixels before decoding body, got: {}",
        err_v1.reason
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

// ============================================================================
// 7. End-to-End Real-Weight Tests (`#[ignore]`)
// ============================================================================

fn real_qwen_image_21_config(with_mmproj: bool) -> Option<QwenImagePipelineConfig> {
    for root in candidate_qwen_image_21_models_dirs() {
        let transformer_path = root.join("qwen-image-2.1-gguf/qwen-image-2.1-Q8_0.gguf");
        let text_encoder_path =
            root.join("qwen3-vl-8b-instruct-gguf/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf");
        let mmproj_path = root.join("qwen3-vl-8b-instruct-gguf/mmproj-BF16.gguf");
        let vae_path = root.join("qwen-image-2.1/vae/diffusion_pytorch_model.safetensors");
        let tokenizer_dir = root.join("qwen-image-2.1/processor");

        if transformer_path.is_file()
            && text_encoder_path.is_file()
            && vae_path.is_file()
            && tokenizer_dir.is_dir()
            && (!with_mmproj || mmproj_path.is_file())
        {
            return Some(QwenImagePipelineConfig {
                transformer_path,
                text_encoder_path,
                mmproj_path: with_mmproj.then_some(mmproj_path),
                vae_path,
                tokenizer_dir,
                lora_path: None,
                lora_strength: 1.0,
                lightning: false,
                offload: false,
                transformer_config_path: None,
                vae_config_path: None,
                scheduler_config_path: None,
            });
        }
    }
    None
}

fn assert_non_degenerate_rgb(img: &image::RgbImage, label: &str) {
    let raw = img.as_raw();
    assert!(!raw.is_empty(), "{label}: empty pixel buffer");
    let mean = raw.iter().map(|&b| f64::from(b)).sum::<f64>() / (raw.len() as f64);
    let var = raw
        .iter()
        .map(|&b| {
            let d = f64::from(b) - mean;
            d * d
        })
        .sum::<f64>()
        / (raw.len() as f64);
    let std_dev = var.sqrt();
    assert!(
        std_dev > 8.0,
        "{label}: output image looks degenerate (mean={mean:.2}, std={std_dev:.2})"
    );
}

#[test]
#[ignore]
fn test_real_qwen_image_21_t2i_e2e() {
    let Some(cfg) = real_qwen_image_21_config(true) else {
        eprintln!("skipping test_real_qwen_image_21_t2i_e2e: model files not found");
        return;
    };

    let t_load = Instant::now();
    let mut pipe = QwenImagePipeline::load(cfg).unwrap();
    let load_s = t_load.elapsed().as_secs_f64();
    assert!(pipe.is_v21());
    assert!(pipe.is_edit_model());

    let out = pipe
        .generate(QwenImageGenerateParams {
            prompt:
                "A neon shop sign that reads \"QWEN 2.1\", rainy night, reflections on wet pavement"
                    .to_string(),
            negative_prompt: None,
            width: 1024,
            height: 1024,
            steps: 20,
            true_cfg_scale: 1.0,
            seed: Some(42),
        })
        .unwrap();

    let out_path = qwen_image_21_out_dir().join("t2i_test.png");
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(&out_path, &out.png).unwrap();

    let ms_per_step = out.denoise_ms / f64::from(out.steps);
    eprintln!(
        "[real_qwen_image_21_t2i_e2e] load={load_s:.2}s, encode={:.1}ms, denoise={:.1}ms ({ms_per_step:.1}ms/step x {}), decode={:.1}ms, png={}KB, saved={}",
        out.encode_ms,
        out.denoise_ms,
        out.steps,
        out.decode_ms,
        out.png.len() / 1024,
        out_path.display()
    );

    let decoded = image::load_from_memory(&out.png).unwrap();
    assert_eq!((decoded.width(), decoded.height()), (1024, 1024));
    assert_non_degenerate_rgb(&decoded.to_rgb8(), "t2i_e2e");

    let thumb = image::load_from_memory(&out.thumbnail).unwrap();
    assert_eq!((thumb.width(), thumb.height()), (768, 768));

    drop(pipe);
    synchronize_and_clear_cache();
}

#[test]
#[ignore]
fn test_real_qwen_image_21_rgba_e2e() {
    let Some(cfg) = real_qwen_image_21_config(false) else {
        eprintln!("skipping test_real_qwen_image_21_rgba_e2e: model files not found");
        return;
    };

    let t_load = Instant::now();
    let mut pipe = QwenImagePipeline::load(cfg).unwrap();
    let load_s = t_load.elapsed().as_secs_f64();
    assert!(pipe.is_v21());

    let out = pipe
        .generate(QwenImageGenerateParams {
            prompt: "This is an RGBA image with transparency. A cute cartoon red dragon sticker. The image has alpha channel and the background is transparent."
                .to_string(),
            negative_prompt: None,
            width: 512,
            height: 512,
            steps: 20,
            true_cfg_scale: 1.0,
            seed: Some(42),
        })
        .unwrap();

    let out_path = qwen_image_21_out_dir().join("rgba_test.png");
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(&out_path, &out.png).unwrap();

    let decoded = image::load_from_memory(&out.png).unwrap();
    assert_eq!((decoded.width(), decoded.height()), (512, 512));
    assert_eq!(
        decoded.color(),
        ColorType::Rgba8,
        "transparent generation must be saved as RGBA8 PNG"
    );

    let rgba = decoded.to_rgba8();
    let mut min_alpha = u8::MAX;
    let mut max_alpha = u8::MIN;
    let mut trans_pixels = 0usize;
    for px in rgba.as_raw().as_chunks::<4>().0 {
        let a = px[3];
        min_alpha = min_alpha.min(a);
        max_alpha = max_alpha.max(a);
        if a < 50 {
            trans_pixels += 1;
        }
    }

    let ms_per_step = out.denoise_ms / f64::from(out.steps);
    eprintln!(
        "[real_qwen_image_21_rgba_e2e] load={load_s:.2}s, encode={:.1}ms, denoise={:.1}ms ({ms_per_step:.1}ms/step x {}), decode={:.1}ms, alpha=[{min_alpha}..{max_alpha}], trans_px={trans_pixels}/{}, saved={}",
        out.encode_ms,
        out.denoise_ms,
        out.steps,
        out.decode_ms,
        512 * 512,
        out_path.display()
    );

    assert!(
        min_alpha < 50 && max_alpha > 200,
        "expected real transparent and opaque pixels, got alpha range [{min_alpha}..{max_alpha}]"
    );

    drop(pipe);
    synchronize_and_clear_cache();
}

#[test]
#[ignore]
fn test_real_qwen_image_21_edit_e2e() {
    let Some(cfg) = real_qwen_image_21_config(true) else {
        eprintln!("skipping test_real_qwen_image_21_edit_e2e: model files not found");
        return;
    };

    let t2i_path = qwen_image_21_out_dir().join("t2i_test.png");
    let input_png = if t2i_path.is_file() {
        std::fs::read(&t2i_path).unwrap()
    } else {
        // Synthesize a crisp 512x512 dark scene with a bright magenta neon rectangle.
        let mut img = RgbaImage::new(512, 512);
        for (x, y, px) in img.enumerate_pixels_mut() {
            let on_border = ((120..=392).contains(&x)
                && ((180..=200).contains(&y) || (312..=332).contains(&y)))
                || ((180..=332).contains(&y)
                    && ((120..=140).contains(&x) || (372..=392).contains(&x)));
            *px = if on_border {
                Rgba([255, 40, 220, 255])
            } else {
                Rgba([15, 18, 30, 255])
            };
        }
        let mut bytes = Vec::new();
        PngEncoder::new(Cursor::new(&mut bytes))
            .write_image(img.as_raw(), 512, 512, ExtendedColorType::Rgba8)
            .unwrap();
        bytes
    };

    let t_load = Instant::now();
    let mut pipe = QwenImagePipeline::load(cfg).unwrap();
    let load_s = t_load.elapsed().as_secs_f64();
    assert!(pipe.is_v21());

    let out = pipe
        .edit(QwenImageEditParams {
            images: vec![input_png],
            prompt: "Change the neon sign color to bright emerald green".to_string(),
            negative_prompt: None,
            width: Some(512),
            height: Some(512),
            ref_image_area: None,
            steps: 20,
            true_cfg_scale: 1.0,
            seed: Some(42),
        })
        .unwrap();

    let out_path = qwen_image_21_out_dir().join("edit_test.png");
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(&out_path, &out.png).unwrap();

    let ms_per_step = out.denoise_ms / f64::from(out.steps);
    eprintln!(
        "[real_qwen_image_21_edit_e2e] load={load_s:.2}s, encode={:.1}ms, denoise={:.1}ms ({ms_per_step:.1}ms/step x {}), decode={:.1}ms, png={}KB, saved={}",
        out.encode_ms,
        out.denoise_ms,
        out.steps,
        out.decode_ms,
        out.png.len() / 1024,
        out_path.display()
    );

    let decoded = image::load_from_memory(&out.png).unwrap();
    assert_eq!((decoded.width(), decoded.height()), (512, 512));
    assert_non_degenerate_rgb(&decoded.to_rgb8(), "edit_e2e");

    drop(pipe);
    synchronize_and_clear_cache();
}
