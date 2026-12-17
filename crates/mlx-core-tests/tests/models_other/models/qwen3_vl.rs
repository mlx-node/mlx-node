//! Unit and smoke tests for the slim reusable `Qwen3-VL-8B-Instruct` text + vision encoder
//! (`mlx_core::models::qwen3_vl`):
//! - Config defaults
//! - RGBA-on-white flattening & exact-size vs `smart_resize` preprocessing
//! - `fast_pos_embed_interpolate` (`align_corners = true`, merge-block order)
//! - Interleaved M-RoPE selector (`[24, 20, 20]`) & FP32 frequencies (`theta = 5_000_000`)
//! - `Qwen3VlVisionModel` with `LayerNorm`, `gelu_pytorch_tanh`, and DeepStack post-shuffle mergers
//! - `Qwen3VlAttention` `FusedQkv` / `FusedQk` / `Split` parity with per-head QK-Norm
//! - DeepStack LM injection at layers 0, 1, 2 + `apply_final_norm = false` vs `true`
//! - `#[ignore]` real-weight smoke test on `Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf` + `mmproj-BF16.gguf`

use std::path::PathBuf;

use image::{DynamicImage, GrayAlphaImage, LumaA, RgbImage, Rgba, RgbaImage};
use mlx_core::array::{DType, MxArray, synchronize_and_clear_cache};
use mlx_core::models::quantized_linear::LinearProj;
use mlx_core::models::qwen3_vl::{
    Qwen3VlAttention, Qwen3VlConfig, Qwen3VlEncoder, Qwen3VlLayer, Qwen3VlMlp, Qwen3VlPatchMerger,
    Qwen3VlPrecomputedVision, Qwen3VlVisionAttention, Qwen3VlVisionBlock, Qwen3VlVisionConfig,
    Qwen3VlVisionMlp, Qwen3VlVisionModel, VisionQkvProj, compute_mrope_cos_sin,
    compute_mrope_position_ids, compute_vision_rotary_pos_emb, expand_image_tokens,
    fast_pos_embed_interpolate, flatten_rgba_on_white, interleaved_mrope_selector,
    is_qwen3_vl_gguf, preprocess_condition_image, preprocess_condition_image_exact, smart_resize,
};
use mlx_core::nn::{Embedding, LayerNorm, Linear, RMSNorm};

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

fn max_abs_diff(a: &MxArray, b: &MxArray) -> f32 {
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
}

#[test]
fn test_config_defaults_match_qwen3_vl_8b() {
    let cfg = Qwen3VlConfig::default();
    assert_eq!(cfg.vocab_size, 151_936);
    assert_eq!(cfg.hidden_size, 4096);
    assert_eq!(cfg.intermediate_size, 12_288);
    assert_eq!(cfg.num_hidden_layers, 36);
    assert_eq!(cfg.num_attention_heads, 32);
    assert_eq!(cfg.num_key_value_heads, 8);
    assert_eq!(cfg.head_dim, 128);
    assert!((cfg.rms_norm_eps - 1e-6).abs() < 1e-12);
    assert_eq!(cfg.rope_theta, 5_000_000.0);
    assert_eq!(cfg.mrope_section, [24, 20, 20]);
    assert_eq!(cfg.vision_start_token_id, 151_652);
    assert_eq!(cfg.vision_end_token_id, 151_653);
    assert_eq!(cfg.image_token_id, 151_655);

    let vcfg = &cfg.vision_config;
    assert_eq!(vcfg.depth, 27);
    assert_eq!(vcfg.hidden_size, 1152);
    assert_eq!(vcfg.num_heads, 16);
    assert_eq!(vcfg.head_dim(), 72);
    assert_eq!(vcfg.intermediate_size, 4304);
    assert_eq!(vcfg.out_hidden_size, 4096);
    assert_eq!(vcfg.patch_size, 16);
    assert_eq!(vcfg.temporal_patch_size, 2);
    assert_eq!(vcfg.spatial_merge_size, 2);
    assert_eq!(vcfg.spatial_merge_unit(), 4);
    assert_eq!(vcfg.merged_hidden_size(), 4608);
    assert_eq!(vcfg.resize_factor(), 32);
    assert_eq!(vcfg.patch_input_dim(), 1536);
    assert_eq!(vcfg.num_position_embeddings, 2304);
    assert_eq!(vcfg.num_grid_per_side(), 48);
    assert!((vcfg.layer_norm_eps - 1e-6).abs() < 1e-12);
    assert_eq!(vcfg.rope_theta, 10_000.0);
    assert_eq!(vcfg.deepstack_visual_indexes, vec![8, 16, 24]);
    assert_eq!(vcfg.image_mean, [0.5, 0.5, 0.5]);
    assert_eq!(vcfg.image_std, [0.5, 0.5, 0.5]);
    assert_eq!(vcfg.min_pixels, 65_536);
    assert_eq!(vcfg.max_pixels, 16_777_216);
}

#[test]
fn test_flatten_rgba_on_white_exact_compositing() {
    // Exhaustively test representative (fg, alpha) pairs against exact floating-point rounding.
    let fgs = [0u8, 1, 17, 64, 127, 128, 200, 254, 255];
    let alphas = [0u8, 1, 31, 64, 127, 128, 192, 254, 255];
    let mut rgba = RgbaImage::new(fgs.len() as u32, alphas.len() as u32);
    for (y, &a) in alphas.iter().enumerate() {
        for (x, &fg) in fgs.iter().enumerate() {
            rgba.put_pixel(
                x as u32,
                y as u32,
                Rgba([fg, fg.wrapping_add(37), 255 - fg, a]),
            );
        }
    }

    let flat = flatten_rgba_on_white(&DynamicImage::ImageRgba8(rgba.clone()));
    for (y, &a) in alphas.iter().enumerate() {
        for (x, &_fg) in fgs.iter().enumerate() {
            let src = rgba.get_pixel(x as u32, y as u32).0;
            let got = flat.get_pixel(x as u32, y as u32).0;
            for c in 0..3 {
                let expected = ((f64::from(src[c]) * f64::from(a) + 255.0 * f64::from(255u8 - a))
                    / 255.0)
                    .round() as u8;
                assert_eq!(
                    got[c], expected,
                    "RGBA flatten mismatch at fg={}, a={a}, ch={c}",
                    src[c]
                );
            }
            if a == 0 {
                assert_eq!(got, [255, 255, 255]);
            } else if a == 255 {
                assert_eq!(got, [src[0], src[1], src[2]]);
            }
        }
    }

    // LumaA8 (grayscale + alpha) must also composite onto white instead of dropping alpha.
    let mut la = GrayAlphaImage::new(2, 1);
    la.put_pixel(0, 0, LumaA([0, 0])); // fully transparent black -> white (255, 255, 255)
    la.put_pixel(1, 0, LumaA([0, 255])); // opaque black -> black (0, 0, 0)
    let flat_la = flatten_rgba_on_white(&DynamicImage::ImageLumaA8(la));
    assert_eq!(flat_la.get_pixel(0, 0).0, [255, 255, 255]);
    assert_eq!(flat_la.get_pixel(1, 0).0, [0, 0, 0]);
}

#[test]
fn test_preprocess_exact_vs_smart_resize_and_layout() {
    let cfg = Qwen3VlVisionConfig::default();

    // smart_resize with factor=32, min_pixels=65536 (256x256):
    // 100x100 grows to 256x256 to satisfy min_pixels.
    assert_eq!(
        smart_resize(
            100,
            100,
            cfg.resize_factor(),
            cfg.min_pixels,
            cfg.max_pixels
        )
        .unwrap(),
        (256, 256)
    );
    // 512x768 is already an exact multiple of 32 within bounds.
    assert_eq!(
        smart_resize(
            512,
            768,
            cfg.resize_factor(),
            cfg.min_pixels,
            cfg.max_pixels
        )
        .unwrap(),
        (512, 768)
    );

    // Exact-size preprocessing preserves small multiples of 32 WITHOUT smart_resize upscaling:
    // 96x64 RGBA image (all transparent black -> flattened to pure white -> normalized = +1.0).
    let mut rgba = RgbaImage::new(96, 64);
    for (x, y, px) in rgba.enumerate_pixels_mut() {
        if x < 16 && y < 16 {
            // Top-left patch (mh=0, mw=0, sh=0, sw=0): opaque black (0,0,0,255) -> normalized = -1.0
            *px = Rgba([0, 0, 0, 255]);
        } else {
            // Everything else: fully transparent (0,0,0,0) -> flattened to white -> normalized = +1.0
            *px = Rgba([0, 0, 0, 0]);
        }
    }
    let processed =
        preprocess_condition_image_exact(&DynamicImage::ImageRgba8(rgba), &cfg).unwrap();
    assert_eq!(processed.grid_thw, [1, 4, 6]);
    assert_eq!(processed.num_merged_tokens, 6);
    assert_eq!(
        processed.pixel_values.shape().unwrap().as_ref(),
        &[24, 1536]
    );

    let vals = processed.pixel_values.to_float32_vec().unwrap();
    // Patch 0 (mh=0, mw=0, sh=0, sw=0) must be all -1.0; patches 1..24 must be all +1.0.
    for &v in &vals[0..1536] {
        assert!(
            (v - (-1.0)).abs() < 1e-6,
            "expected -1.0 in patch 0, got {v}"
        );
    }
    for &v in &vals[1536..] {
        assert!(
            (v - 1.0).abs() < 1e-6,
            "expected +1.0 in transparent patch, got {v}"
        );
    }

    // Temporal slice 0 and temporal slice 1 must match across all patches & channels.
    let patch_area = 16 * 16;
    for p in 0..24 {
        let base = p * 1536;
        for c in 0..3 {
            let off = base + c * 2 * patch_area;
            assert_eq!(
                &vals[off..off + patch_area],
                &vals[off + patch_area..off + 2 * patch_area]
            );
        }
    }

    // Non-multiple-of-32 image must fail exact preprocessing, but succeed with smart_resize.
    let odd_img = DynamicImage::ImageRgb8(RgbImage::new(100, 64));
    assert!(preprocess_condition_image_exact(&odd_img, &cfg).is_err());
    let smart = preprocess_condition_image(&odd_img, &cfg).unwrap();
    assert_eq!(smart.grid_thw[0], 1);
    assert_eq!(smart.grid_thw[1] % 2, 0);
    assert_eq!(smart.grid_thw[2] % 2, 0);
}

#[test]
fn test_fast_pos_embed_interpolate_align_corners_and_merge_order() {
    // Construct a 4x4 learned 2D position table with exact linear coordinates:
    //   pos_embed[r * 4 + c] = [r as f32, c as f32, (r * 10 + c) as f32]
    // Bilinear interpolation of any linear function of (r, c) is exact.
    let side = 4usize;
    let dim = 3usize;
    let mut table = Vec::with_capacity(side * side * dim);
    for r in 0..side {
        for c in 0..side {
            table.push(r as f32);
            table.push(c as f32);
            table.push((r * 10 + c) as f32);
        }
    }
    let pos_embed = MxArray::from_float32(&table, &[(side * side) as i64, dim as i64]).unwrap();

    // 1. Identity size [1, 4, 4] with merge=2: verify exact spatial-merge-block ordering.
    let id_out = fast_pos_embed_interpolate(&pos_embed, &[[1, 4, 4]], side, 2).unwrap();
    assert_eq!(id_out.dtype().unwrap(), DType::Float32);
    assert_eq!(id_out.shape().unwrap().as_ref(), &[16, 3]);
    let id_vals = id_out.to_float32_vec().unwrap();
    let expected_coords: Vec<(usize, usize)> = vec![
        // mh=0, mw=0
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
        // mh=0, mw=1
        (0, 2),
        (0, 3),
        (1, 2),
        (1, 3),
        // mh=1, mw=0
        (2, 0),
        (2, 1),
        (3, 0),
        (3, 1),
        // mh=1, mw=1
        (2, 2),
        (2, 3),
        (3, 2),
        (3, 3),
    ];
    for (p, &(r, c)) in expected_coords.iter().enumerate() {
        let got_r = id_vals[p * dim];
        let got_c = id_vals[p * dim + 1];
        let got_lin = id_vals[p * dim + 2];
        assert!((got_r - r as f32).abs() < 1e-6);
        assert!((got_c - c as f32).abs() < 1e-6);
        assert!((got_lin - (r * 10 + c) as f32).abs() < 1e-6);
    }

    // 2. Non-square grid [1, 2, 6] with align_corners=true:
    //    h=2 -> src_h in [0.0, 3.0] (endpoints map to 0 and side-1=3, NOT 0.5 and 2.5!)
    //    w=6 -> src_w in [0.0, 0.6, 1.2, 1.8, 2.4, 3.0]
    let rect_out = fast_pos_embed_interpolate(&pos_embed, &[[1, 2, 6]], side, 2).unwrap();
    assert_eq!(rect_out.shape().unwrap().as_ref(), &[12, 3]);
    let rect_vals = rect_out.to_float32_vec().unwrap();
    let mut patch_idx = 0usize;
    for mw in 0..3 {
        for sh in 0..2 {
            let exp_h = (sh as f32) * 3.0;
            for sw in 0..2 {
                let col = mw * 2 + sw;
                let exp_w = (col as f32) * 3.0 / 5.0;
                let exp_lin = exp_h * 10.0 + exp_w;
                let base = patch_idx * dim;
                assert!(
                    (rect_vals[base] - exp_h).abs() < 1e-5,
                    "align_corners h mismatch at patch {patch_idx}: got {}, exp {exp_h}",
                    rect_vals[base]
                );
                assert!(
                    (rect_vals[base + 1] - exp_w).abs() < 1e-5,
                    "align_corners w mismatch at patch {patch_idx}: got {}, exp {exp_w}",
                    rect_vals[base + 1]
                );
                assert!(
                    (rect_vals[base + 2] - exp_lin).abs() < 1e-4,
                    "align_corners combined mismatch at patch {patch_idx}: got {}, exp {exp_lin}",
                    rect_vals[base + 2]
                );
                patch_idx += 1;
            }
        }
    }

    // 3. Multi-image batch + temporal repetition [[1, 2, 4], [2, 4, 2]] -> 8 + 16 = 24 patches.
    let multi_out =
        fast_pos_embed_interpolate(&pos_embed, &[[1, 2, 4], [2, 4, 2]], side, 2).unwrap();
    assert_eq!(multi_out.shape().unwrap().as_ref(), &[24, 3]);
    let multi_vals = multi_out.to_float32_vec().unwrap();
    // Second image has t=2 frames of 8 patches each: frames 0 and 1 must be identical.
    assert_eq!(
        &multi_vals[8 * dim..16 * dim],
        &multi_vals[16 * dim..24 * dim]
    );
}

#[test]
fn test_interleaved_mrope_selector_and_frequencies() {
    // Verify exact selector pattern for Qwen3-VL: [24, 20, 20] over half_dim=64.
    let sel = interleaved_mrope_selector([24, 20, 20], 64).unwrap();
    assert_eq!(sel.len(), 64);
    for triplet in 0..20 {
        assert_eq!(sel[triplet * 3], 0, "triplet {triplet} slot 0 must be T");
        assert_eq!(
            sel[triplet * 3 + 1],
            1,
            "triplet {triplet} slot 1 must be H"
        );
        assert_eq!(
            sel[triplet * 3 + 2],
            2,
            "triplet {triplet} slot 2 must be W"
        );
    }
    assert_eq!(&sel[60..64], &[0, 0, 0, 0]);
    assert_eq!(sel.iter().filter(|&&x| x == 0).count(), 24);
    assert_eq!(sel.iter().filter(|&&x| x == 1).count(), 20);
    assert_eq!(sel.iter().filter(|&&x| x == 2).count(), 20);

    // Distinct (t, h, w) positions for 2 tokens:
    //   tok 0: (t=2, h=5, w=9)
    //   tok 1: (t=3, h=7, w=11)
    let pos_data = [2i32, 3, 5, 7, 9, 11];
    let pos_ids = MxArray::from_int32(&pos_data, &[3, 1, 2]).unwrap();
    let head_dim = 128usize;
    let theta = 5_000_000.0_f64;
    let sections = [24usize, 20, 20];

    let (cos, sin) =
        compute_mrope_cos_sin(&pos_ids, head_dim, theta, sections, DType::Float32).unwrap();
    assert_eq!(cos.shape().unwrap().as_ref(), &[1, 1, 2, 128]);
    assert_eq!(sin.shape().unwrap().as_ref(), &[1, 1, 2, 128]);

    let cos_v = cos.to_float32_vec().unwrap();
    let sin_v = sin.to_float32_vec().unwrap();
    let expected_axis_pos = [[2.0_f64, 5.0, 9.0], [3.0, 7.0, 11.0]];

    for (tok, axis_pos) in expected_axis_pos.iter().enumerate() {
        let base = tok * head_dim;
        for i in 0..64 {
            let axis = sel[i] as usize;
            let inv_freq = 1.0 / theta.powf((2 * i) as f64 / head_dim as f64);
            let angle = axis_pos[axis] * inv_freq;
            let exp_c = angle.cos() as f32;
            let exp_s = angle.sin() as f32;

            assert!(
                (cos_v[base + i] - exp_c).abs() < 1e-5,
                "cos mismatch at tok={tok} dim={i}: got {}, exp {exp_c}",
                cos_v[base + i]
            );
            assert!(
                (sin_v[base + i] - exp_s).abs() < 1e-5,
                "sin mismatch at tok={tok} dim={i}: got {}, exp {exp_s}",
                sin_v[base + i]
            );
            // Mirrored second half [64..128] must match [0..64].
            assert_eq!(cos_v[base + i], cos_v[base + 64 + i]);
            assert_eq!(sin_v[base + i], sin_v[base + 64 + i]);
        }
    }
}

#[test]
fn test_vision_model_deepstack_and_postshuffle_norm() {
    let vcfg = Qwen3VlVisionConfig {
        depth: 4,
        hidden_size: 16,
        num_heads: 2, // head_dim = 8, half_d = 4 (% 4 == 0)
        intermediate_size: 32,
        out_hidden_size: 24,
        patch_size: 4,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        num_position_embeddings: 16, // 4x4
        layer_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        deepstack_visual_indexes: vec![1, 2],
        image_mean: [0.5, 0.5, 0.5],
        image_std: [0.5, 0.5, 0.5],
        min_pixels: 256,
        max_pixels: 4096,
    };

    let patch_in = vcfg.patch_input_dim() as i64; // 3 * 2 * 4 * 4 = 96
    let h = vcfg.hidden_size as i64;
    let inter = vcfg.intermediate_size as i64;
    let merged = vcfg.merged_hidden_size() as i64; // 64
    let out_h = vcfg.out_hidden_size as i64;

    let patch_embed = Linear::from_weights(
        &make_f32_mat(h, patch_in, 0.1, 0.1),
        Some(&make_f32_vec(h, 0.2, 0.05, 0.0)),
    )
    .unwrap();
    let pos_embed = make_f32_mat(16, h, 0.3, 0.1);

    let make_block = |idx: usize, fused: bool| {
        let s = (idx as f32 + 1.0) * 0.7;
        let ln1 = LayerNorm::from_weights(
            &make_f32_vec(h, s + 0.1, 0.1, 1.0),
            Some(&make_f32_vec(h, s + 0.2, 0.05, 0.0)),
            Some(vcfg.layer_norm_eps),
        )
        .unwrap();
        let ln2 = LayerNorm::from_weights(
            &make_f32_vec(h, s + 0.3, 0.1, 1.0),
            Some(&make_f32_vec(h, s + 0.4, 0.05, 0.0)),
            Some(vcfg.layer_norm_eps),
        )
        .unwrap();
        let wq = make_f32_mat(h, h, s + 0.5, 0.15);
        let wk = make_f32_mat(h, h, s + 0.6, 0.15);
        let wv = make_f32_mat(h, h, s + 0.7, 0.15);
        let bq = make_f32_vec(h, s + 0.8, 0.05, 0.0);
        let bk = make_f32_vec(h, s + 0.9, 0.05, 0.0);
        let bv = make_f32_vec(h, s + 1.0, 0.05, 0.0);
        let qkv = if fused {
            let wqkv = MxArray::concatenate_many(vec![&wq, &wk, &wv], Some(0)).unwrap();
            let bqkv = MxArray::concatenate_many(vec![&bq, &bk, &bv], Some(0)).unwrap();
            VisionQkvProj::Fused(Linear::from_weights(&wqkv, Some(&bqkv)).unwrap())
        } else {
            VisionQkvProj::Split {
                q: Linear::from_weights(&wq, Some(&bq)).unwrap(),
                k: Linear::from_weights(&wk, Some(&bk)).unwrap(),
                v: Linear::from_weights(&wv, Some(&bv)).unwrap(),
            }
        };
        let proj = Linear::from_weights(
            &make_f32_mat(h, h, s + 1.1, 0.15),
            Some(&make_f32_vec(h, s + 1.2, 0.05, 0.0)),
        )
        .unwrap();
        let attn = Qwen3VlVisionAttention::new(qkv, proj, vcfg.num_heads, vcfg.head_dim());
        let fc1 = Linear::from_weights(
            &make_f32_mat(inter, h, s + 1.3, 0.15),
            Some(&make_f32_vec(inter, s + 1.4, 0.05, 0.0)),
        )
        .unwrap();
        let fc2 = Linear::from_weights(
            &make_f32_mat(h, inter, s + 1.5, 0.15),
            Some(&make_f32_vec(h, s + 1.6, 0.05, 0.0)),
        )
        .unwrap();
        Qwen3VlVisionBlock {
            norm1: ln1,
            attn,
            norm2: ln2,
            mlp: Qwen3VlVisionMlp::new(fc1, fc2),
        }
    };

    let make_merger = |seed: f32, postshuffle: bool| {
        let norm_dim = if postshuffle { merged } else { h };
        let norm = LayerNorm::from_weights(
            &make_f32_vec(norm_dim, seed + 0.1, 0.2, 1.0),
            Some(&make_f32_vec(norm_dim, seed + 0.2, 0.05, 0.0)),
            Some(vcfg.layer_norm_eps),
        )
        .unwrap();
        let fc1 = Linear::from_weights(
            &make_f32_mat(merged, merged, seed + 0.3, 0.1),
            Some(&make_f32_vec(merged, seed + 0.4, 0.05, 0.0)),
        )
        .unwrap();
        let fc2 = Linear::from_weights(
            &make_f32_mat(out_h, merged, seed + 0.5, 0.1),
            Some(&make_f32_vec(out_h, seed + 0.6, 0.05, 0.0)),
        )
        .unwrap();
        Qwen3VlPatchMerger::new(norm, fc1, fc2, merged as usize, postshuffle)
    };

    let blocks_fused: Vec<_> = (0..vcfg.depth).map(|i| make_block(i, true)).collect();
    let blocks_split: Vec<_> = (0..vcfg.depth).map(|i| make_block(i, false)).collect();

    let model_fused = Qwen3VlVisionModel::new(
        vcfg.clone(),
        Linear::from_weights(patch_embed.weight_ref(), patch_embed.bias_ref()).unwrap(),
        pos_embed.clone(),
        blocks_fused,
        make_merger(5.0, false),
        vec![make_merger(6.0, true), make_merger(7.0, true)],
    )
    .unwrap();
    let model_split = Qwen3VlVisionModel::new(
        vcfg.clone(),
        patch_embed,
        pos_embed,
        blocks_split,
        make_merger(5.0, false),
        vec![make_merger(6.0, true), make_merger(7.0, true)],
    )
    .unwrap();

    // 2 images: [1, 4, 4] (16 patches -> 4 merged) + [1, 2, 4] (8 patches -> 2 merged) = 24 patches, 6 merged.
    let pv = make_f32_mat(24, patch_in, 9.1, 0.5);
    let grids = [[1, 4, 4], [1, 2, 4]];

    let (img_fused, ds_fused) = model_fused.forward(&pv, &grids).unwrap();
    let (img_split, ds_split) = model_split.forward(&pv, &grids).unwrap();

    assert_eq!(img_fused.shape().unwrap().as_ref(), &[6, out_h]);
    assert_eq!(ds_fused.len(), 2);
    assert_eq!(ds_fused[0].shape().unwrap().as_ref(), &[6, out_h]);
    assert_eq!(ds_fused[1].shape().unwrap().as_ref(), &[6, out_h]);

    assert!(max_abs_diff(&img_fused, &img_split) < 1e-4);
    assert!(max_abs_diff(&ds_fused[0], &ds_split[0]) < 1e-4);
    assert!(max_abs_diff(&ds_fused[1], &ds_split[1]) < 1e-4);
    // DeepStack outputs from different blocks & mergers must be distinct from each other and final output.
    assert!(max_abs_diff(&ds_fused[0], &ds_fused[1]) > 1e-2);
    assert!(max_abs_diff(&ds_fused[1], &img_fused) > 1e-2);

    // Also verify 2D vision RoPE shape for Qwen3-VL head_dim=72 -> rotary_dim=36.
    let rope72 = compute_vision_rotary_pos_emb(&grids, 72, 2, 10_000.0).unwrap();
    assert_eq!(rope72.shape().unwrap().as_ref(), &[24, 36]);
}

#[test]
fn test_attention_fused_qkv_and_fused_qk_match_split_with_qk_norm() {
    let hidden = 32i64;
    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let head_dim = 16usize;
    let q_dim = (num_heads * head_dim) as i64;
    let kv_dim = (num_kv_heads * head_dim) as i64;
    let seq_len = 5i64;

    let pos_data = [0i32, 1, 2, 5, 6, 0, 1, 3, 5, 7, 0, 2, 4, 6, 8];
    let pos_ids = MxArray::from_int32(&pos_data, &[3, 1, seq_len]).unwrap();

    for dtype in [DType::Float32, DType::BFloat16] {
        let tol = if dtype == DType::Float32 { 1e-4 } else { 2e-2 };
        let cast = |a: MxArray| {
            if dtype == DType::Float32 {
                a
            } else {
                a.astype(dtype).unwrap()
            }
        };

        let wq = cast(make_f32_mat(q_dim, hidden, 0.1, 0.12));
        let wk = cast(make_f32_mat(kv_dim, hidden, 0.2, 0.12));
        let wv = cast(make_f32_mat(kv_dim, hidden, 0.3, 0.12));
        let wo = cast(make_f32_mat(hidden, q_dim, 0.4, 0.12));
        let w_qnorm = cast(make_f32_vec(head_dim as i64, 0.5, 0.3, 1.5));
        let w_knorm = cast(make_f32_vec(head_dim as i64, 0.6, 0.3, 0.7));

        let wqk = MxArray::concatenate(&wq, &wk, 0).unwrap();
        let wqkv = MxArray::concatenate_many(vec![&wq, &wk, &wv], Some(0)).unwrap();

        let attn_split = Qwen3VlAttention::new(
            LinearProj::Standard(Linear::from_weights(&wq, None).unwrap()),
            LinearProj::Standard(Linear::from_weights(&wk, None).unwrap()),
            LinearProj::Standard(Linear::from_weights(&wv, None).unwrap()),
            RMSNorm::from_weight(&w_qnorm, Some(1e-6)).unwrap(),
            RMSNorm::from_weight(&w_knorm, Some(1e-6)).unwrap(),
            LinearProj::Standard(Linear::from_weights(&wo, None).unwrap()),
            num_heads,
            num_kv_heads,
            head_dim,
        );
        let attn_fused_qk = Qwen3VlAttention::new_fused_qk(
            LinearProj::Standard(Linear::from_weights(&wqk, None).unwrap()),
            LinearProj::Standard(Linear::from_weights(&wv, None).unwrap()),
            RMSNorm::from_weight(&w_qnorm, Some(1e-6)).unwrap(),
            RMSNorm::from_weight(&w_knorm, Some(1e-6)).unwrap(),
            LinearProj::Standard(Linear::from_weights(&wo, None).unwrap()),
            num_heads,
            num_kv_heads,
            head_dim,
        );
        let attn_fused_qkv = Qwen3VlAttention::new_fused_qkv(
            LinearProj::Standard(Linear::from_weights(&wqkv, None).unwrap()),
            RMSNorm::from_weight(&w_qnorm, Some(1e-6)).unwrap(),
            RMSNorm::from_weight(&w_knorm, Some(1e-6)).unwrap(),
            LinearProj::Standard(Linear::from_weights(&wo, None).unwrap()),
            num_heads,
            num_kv_heads,
            head_dim,
        );

        let x = cast(
            make_f32_mat(seq_len, hidden, 0.9, 0.6)
                .reshape(&[1, seq_len, hidden])
                .unwrap(),
        );
        let (cos, sin) =
            compute_mrope_cos_sin(&pos_ids, head_dim, 5_000_000.0, [4, 2, 2], dtype).unwrap();

        let out_split = attn_split.forward(&x, &cos, &sin).unwrap();
        let out_qk = attn_fused_qk.forward(&x, &cos, &sin).unwrap();
        let out_qkv = attn_fused_qkv.forward(&x, &cos, &sin).unwrap();

        let d_qk = max_abs_diff(&out_split, &out_qk);
        let d_qkv = max_abs_diff(&out_split, &out_qkv);
        assert!(
            d_qk <= tol,
            "FusedQk vs Split mismatch ({dtype:?}): {d_qk} > {tol}"
        );
        assert!(
            d_qkv <= tol,
            "FusedQkv vs Split mismatch ({dtype:?}): {d_qkv} > {tol}"
        );
    }
}

#[test]
fn test_lm_deepstack_injection_at_layers_0_1_2_and_final_norm_bypass() {
    let hidden = 32usize;
    let inter = 64usize;
    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let head_dim = 8usize;
    let num_layers = 5usize;
    let vocab_size = 256usize;
    let q_dim = (num_heads * head_dim) as i64;
    let kv_dim = (num_kv_heads * head_dim) as i64;
    let h_i64 = hidden as i64;
    let inter_i64 = inter as i64;

    let cfg = Qwen3VlConfig {
        vocab_size,
        hidden_size: hidden,
        intermediate_size: inter,
        num_hidden_layers: num_layers,
        num_attention_heads: num_heads,
        num_key_value_heads: num_kv_heads,
        head_dim,
        rms_norm_eps: 1e-6,
        rope_theta: 5_000_000.0,
        mrope_section: [2, 1, 1],
        vision_start_token_id: 200,
        vision_end_token_id: 201,
        image_token_id: 202,
        vision_config: Qwen3VlVisionConfig {
            spatial_merge_size: 2,
            ..Qwen3VlVisionConfig::default()
        },
    };

    let make_layer = |idx: usize| {
        let s = (idx as f32 + 1.0) * 1.1;
        let in_norm =
            RMSNorm::from_weight(&make_f32_vec(h_i64, s + 0.1, 0.2, 1.0), Some(1e-6)).unwrap();
        let post_norm =
            RMSNorm::from_weight(&make_f32_vec(h_i64, s + 0.2, 0.2, 1.0), Some(1e-6)).unwrap();
        let q_norm = RMSNorm::from_weight(
            &make_f32_vec(head_dim as i64, s + 0.3, 0.2, 1.0),
            Some(1e-6),
        )
        .unwrap();
        let k_norm = RMSNorm::from_weight(
            &make_f32_vec(head_dim as i64, s + 0.4, 0.2, 1.0),
            Some(1e-6),
        )
        .unwrap();

        let wq = make_f32_mat(q_dim, h_i64, s + 0.5, 0.15);
        let wk = make_f32_mat(kv_dim, h_i64, s + 0.6, 0.15);
        let wv = make_f32_mat(kv_dim, h_i64, s + 0.7, 0.15);
        let wo = make_f32_mat(h_i64, q_dim, s + 0.8, 0.15);
        let wqk = MxArray::concatenate(&wq, &wk, 0).unwrap();

        let self_attn = Qwen3VlAttention::new_fused_qk(
            LinearProj::Standard(Linear::from_weights(&wqk, None).unwrap()),
            LinearProj::Standard(Linear::from_weights(&wv, None).unwrap()),
            q_norm,
            k_norm,
            LinearProj::Standard(Linear::from_weights(&wo, None).unwrap()),
            num_heads,
            num_kv_heads,
            head_dim,
        );

        let wg = make_f32_mat(inter_i64, h_i64, s + 0.9, 0.12);
        let wu = make_f32_mat(inter_i64, h_i64, s + 1.0, 0.12);
        let wd = make_f32_mat(h_i64, inter_i64, s + 1.1, 0.12);
        let wgu = MxArray::concatenate(&wg, &wu, 0).unwrap();
        let mlp = Qwen3VlMlp::new_fused(
            LinearProj::Standard(Linear::from_weights(&wgu, None).unwrap()),
            LinearProj::Standard(Linear::from_weights(&wd, None).unwrap()),
        );

        Qwen3VlLayer {
            input_layernorm: in_norm,
            self_attn,
            post_attention_layernorm: post_norm,
            mlp,
        }
    };

    let mut emb = Embedding::new_uninitialized(vocab_size as u32, hidden as u32).unwrap();
    emb.load_weight(&make_f32_mat(vocab_size as i64, h_i64, 0.05, 0.3))
        .unwrap();

    // Non-trivial output_norm weight so pre-norm and post-norm outputs are unmistakably distinct.
    let out_norm_w = make_f32_vec(h_i64, 4.2, 0.7, 2.2);
    let out_norm_ref = RMSNorm::from_weight(&out_norm_w, Some(1e-6)).unwrap();

    let layers: Vec<_> = (0..num_layers).map(make_layer).collect();
    let ref_layers: Vec<_> = (0..num_layers).map(make_layer).collect();

    let encoder = Qwen3VlEncoder::new(
        cfg.clone(),
        emb,
        layers,
        Some(RMSNorm::from_weight(&out_norm_w, Some(1e-6)).unwrap()),
        None,
    );

    // 6-token sequence: [text0, vis0, vis1, text1, vis2, text2]
    let seq_len = 6i64;
    let inputs_embeds = make_f32_mat(seq_len, h_i64, 3.3, 0.5)
        .reshape(&[1, seq_len, h_i64])
        .unwrap();
    let pos_data = [
        0i32, 1, 1, 3, 4, 5, // t
        0, 1, 1, 3, 4, 5, // h
        0, 1, 2, 3, 4, 5, // w
    ];
    let pos_ids = MxArray::from_int32(&pos_data, &[3, 1, seq_len]).unwrap();
    let visual_mask = [false, true, true, false, true, false];
    let ds0 = make_f32_mat(3, h_i64, 10.1, 0.8);
    let ds1 = make_f32_mat(3, h_i64, 11.2, 0.8);
    let ds2 = make_f32_mat(3, h_i64, 12.3, 0.8);
    let ds_list = [ds0.clone(), ds1.clone(), ds2.clone()];

    // 1. Pre-norm vs post-norm comparison (with DeepStack active on layers 0, 1, 2).
    let raw_out = encoder
        .forward_embeds(
            &inputs_embeds,
            &pos_ids,
            Some(&visual_mask),
            Some(&ds_list),
            false,
        )
        .unwrap();
    let normed_out = encoder
        .forward_embeds(
            &inputs_embeds,
            &pos_ids,
            Some(&visual_mask),
            Some(&ds_list),
            true,
        )
        .unwrap();
    let manual_normed = out_norm_ref.forward(&raw_out).unwrap();
    assert!(
        max_abs_diff(&normed_out, &manual_normed) < 1e-4,
        "apply_final_norm=true must match output_norm(apply_final_norm=false)"
    );
    assert!(
        max_abs_diff(&raw_out, &normed_out) > 0.2,
        "pre-norm and post-norm outputs must differ significantly"
    );

    // 2. Compare against a manual layer-by-layer reference with explicit DeepStack adds on layers 0, 1, 2.
    let (cos, sin) = compute_mrope_cos_sin(
        &pos_ids,
        cfg.head_dim,
        cfg.rope_theta,
        cfg.mrope_section,
        DType::Float32,
    )
    .unwrap();
    let mut h_ref = inputs_embeds.clone();
    let ds_refs = [&ds0, &ds1, &ds2];
    for (layer_idx, layer) in ref_layers.iter().enumerate() {
        h_ref = layer.forward(&h_ref, &cos, &sin).unwrap();
        if layer_idx < 3 {
            let mut h_vec = h_ref.to_float32_vec().unwrap();
            let ds_vec = ds_refs[layer_idx].to_float32_vec().unwrap();
            let mut vis_i = 0usize;
            for (pos, &is_vis) in visual_mask.iter().enumerate() {
                if is_vis {
                    for d in 0..hidden {
                        h_vec[pos * hidden + d] += ds_vec[vis_i * hidden + d];
                    }
                    vis_i += 1;
                }
            }
            h_ref = MxArray::from_float32(&h_vec, &[1, seq_len, h_i64]).unwrap();
        }
    }
    assert!(
        max_abs_diff(&raw_out, &h_ref) < 1e-4,
        "encoder forward_embeds with DeepStack at layers 0/1/2 must match manual reference"
    );

    // 3. Compare with no-DeepStack run: token 0 (strictly before any visual token under causal mask)
    //    must be unchanged, while visual tokens and downstream token 5 must change!
    let no_ds_out = encoder
        .forward_embeds(&inputs_embeds, &pos_ids, None, None, false)
        .unwrap();
    let tok0_ds = raw_out.slice_axis(1, 0, 1).unwrap();
    let tok0_nods = no_ds_out.slice_axis(1, 0, 1).unwrap();
    let tok5_ds = raw_out.slice_axis(1, 5, 6).unwrap();
    let tok5_nods = no_ds_out.slice_axis(1, 5, 6).unwrap();
    assert!(
        max_abs_diff(&tok0_ds, &tok0_nods) < 1e-5,
        "causal prefix token 0 must be unaffected by later DeepStack visual tokens"
    );
    assert!(
        max_abs_diff(&tok5_ds, &tok5_nods) > 1e-2,
        "downstream text token 5 must reflect DeepStack visual injection"
    );

    // 4. Test `encode_multimodal_with_vision_and_mask` + `drop_prefix`:
    //    Input IDs: [10, 11, 200 (<|vision_start|>), 202 (<|image_pad|>), 201 (<|vision_end|>), 12]
    //    With grid [1, 2, 4] (merge=2 -> 2 merged tokens), expanded IDs are:
    //      [10, 11, 200, 202, 202, 201, 12] (len 7)
    //    With drop_prefix = 2, output len = 5 and mask = [false, true, true, false, false].
    let fake_vision = Qwen3VlPrecomputedVision {
        image_embeds: make_f32_mat(2, h_i64, 20.0, 0.4)
            .astype(DType::BFloat16)
            .unwrap(),
        deepstack_embeds: vec![
            make_f32_mat(2, h_i64, 21.0, 0.4)
                .astype(DType::BFloat16)
                .unwrap(),
            make_f32_mat(2, h_i64, 22.0, 0.4)
                .astype(DType::BFloat16)
                .unwrap(),
            make_f32_mat(2, h_i64, 23.0, 0.4)
                .astype(DType::BFloat16)
                .unwrap(),
        ],
        image_grids: vec![[1, 2, 4]],
    };
    let ids = [10u32, 11, 200, 202, 201, 12];
    let (mm_hidden, mm_mask) = encoder
        .encode_multimodal_with_vision_and_mask(&ids, &fake_vision, 2, false)
        .unwrap();
    assert_eq!(mm_hidden.dtype().unwrap(), DType::BFloat16);
    assert_eq!(mm_hidden.shape().unwrap().as_ref(), &[1, 5, h_i64]);
    assert_eq!(mm_mask, vec![false, true, true, false, false]);

    // Verify expand_image_tokens & compute_mrope_position_ids agreement.
    let expanded = expand_image_tokens(&ids, &[[1, 2, 4]], 202, 2).unwrap();
    assert_eq!(expanded, vec![10, 11, 200, 202, 202, 201, 12]);
    let mrope_pos = compute_mrope_position_ids(&expanded, &[[1, 2, 4]], 200, 202, 2).unwrap();
    assert_eq!(mrope_pos.shape().unwrap().as_ref(), &[3, 1, 7]);
}

#[test]
#[ignore = "requires local Qwen3-VL-8B-Instruct GGUF weights (~6.3 GB)"]
fn test_real_qwen3_vl_8b_ud_q4_k_xl_and_mmproj_smoke() {
    let dir = std::env::var_os("MLX_QWEN3_VL_GGUF_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/Volumes/P4510/.cache/models/qwen3-vl-8b-instruct-gguf"));
    let lm_path = dir.join("Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf");
    let mmproj_path = dir.join("mmproj-BF16.gguf");
    assert!(
        lm_path.is_file(),
        "missing Qwen3-VL LM GGUF at {}",
        lm_path.display()
    );
    assert!(
        mmproj_path.is_file(),
        "missing Qwen3-VL mmproj GGUF at {}",
        mmproj_path.display()
    );

    assert!(is_qwen3_vl_gguf(&lm_path).unwrap());
    assert!(!is_qwen3_vl_gguf(&mmproj_path).unwrap());

    let encoder = Qwen3VlEncoder::from_gguf(&lm_path, Some(&mmproj_path)).unwrap();
    assert!(encoder.has_vision());
    assert!(encoder.has_output_norm());
    assert_eq!(encoder.config().num_hidden_layers, 36);
    assert_eq!(encoder.config().hidden_size, 4096);
    assert_eq!(encoder.config().mrope_section, [24, 20, 20]);
    assert_eq!(encoder.config().vision_config.depth, 27);
    assert_eq!(
        encoder.config().vision_config.deepstack_visual_indexes,
        vec![8, 16, 24]
    );

    // 1. Text-only encoding: compare pre-norm (apply_final_norm=false) vs post-norm (true).
    let text_ids = [151_644u32, 872, 198, 9707, 11, 1879, 0, 151_645, 198];
    let pre_norm = encoder.encode_text(&text_ids, 3, false).unwrap();
    let post_norm = encoder.encode_text(&text_ids, 3, true).unwrap();
    assert_eq!(pre_norm.dtype().unwrap(), DType::BFloat16);
    assert_eq!(pre_norm.shape().unwrap().as_ref(), &[1, 6, 4096]);
    assert_eq!(post_norm.shape().unwrap().as_ref(), &[1, 6, 4096]);

    let pre_vals = pre_norm
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    let post_vals = post_norm
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    assert!(pre_vals.iter().all(|v| v.is_finite()));
    assert!(post_vals.iter().all(|v| v.is_finite()));
    let pre_rms = (pre_vals
        .iter()
        .map(|v| f64::from(*v) * f64::from(*v))
        .sum::<f64>()
        / pre_vals.len() as f64)
        .sqrt();
    let post_rms = (post_vals
        .iter()
        .map(|v| f64::from(*v) * f64::from(*v))
        .sum::<f64>()
        / post_vals.len() as f64)
        .sqrt();
    assert!(
        pre_rms > 0.1,
        "pre-norm hidden states unexpectedly near zero: rms={pre_rms}"
    );
    assert!(
        post_rms > 0.1,
        "post-norm hidden states unexpectedly near zero: rms={post_rms}"
    );
    assert!(
        max_abs_diff(&pre_norm, &post_norm) > 0.5,
        "pre-norm and post-norm layer-35 states should differ"
    );

    // 2. Multimodal vision + DeepStack LM encoding on a 128x128 RGBA image (exact multiple of 32).
    let mut img = RgbaImage::new(128, 128);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let a = if (x + y) % 8 == 0 { 128 } else { 255 };
        *px = Rgba([(x * 2) as u8, (y * 2) as u8, ((x ^ y) * 2) as u8, a]);
    }
    let vision = encoder
        .encode_vision_images_exact(&[DynamicImage::ImageRgba8(img)])
        .unwrap();
    assert_eq!(vision.image_grids, vec![[1, 8, 8]]);
    assert_eq!(vision.image_embeds.shape().unwrap().as_ref(), &[16, 4096]);
    assert_eq!(vision.deepstack_embeds.len(), 3);
    for (k, ds) in vision.deepstack_embeds.iter().enumerate() {
        assert_eq!(ds.shape().unwrap().as_ref(), &[16, 4096]);
        let vals = ds.astype(DType::Float32).unwrap().to_float32_vec().unwrap();
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "non-finite in deepstack[{k}]"
        );
        let rms = (vals
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>()
            / vals.len() as f64)
            .sqrt();
        assert!(
            rms > 1e-3,
            "deepstack[{k}] unexpectedly near zero: rms={rms}"
        );
    }

    let mm_ids = [
        151_644u32,
        872,
        198,
        encoder.config().vision_start_token_id,
        encoder.config().image_token_id,
        encoder.config().vision_end_token_id,
        9707,
        151_645,
        198,
    ];
    let (mm_hidden, mm_mask) = encoder
        .encode_multimodal_with_vision_and_mask(&mm_ids, &vision, 3, false)
        .unwrap();
    // 9 original tokens - 1 placeholder + 16 expanded = 24 total; drop 3 -> 21 tokens.
    assert_eq!(mm_hidden.dtype().unwrap(), DType::BFloat16);
    assert_eq!(mm_hidden.shape().unwrap().as_ref(), &[1, 21, 4096]);
    assert_eq!(mm_mask.len(), 21);
    assert_eq!(mm_mask.iter().filter(|&&m| m).count(), 16);
    assert!(!mm_mask[0]); // <|vision_start|>
    assert!(mm_mask[1..17].iter().all(|&m| m)); // 16 <|image_pad|> tokens
    assert!(mm_mask[17..].iter().all(|&m| !m)); // <|vision_end|> + text

    let mm_vals = mm_hidden
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    assert!(mm_vals.iter().all(|v| v.is_finite()));
    let mm_rms = (mm_vals
        .iter()
        .map(|v| f64::from(*v) * f64::from(*v))
        .sum::<f64>()
        / mm_vals.len() as f64)
        .sqrt();
    assert!(
        mm_rms > 0.1,
        "multimodal pre-norm hidden states unexpectedly near zero: rms={mm_rms}"
    );

    drop(encoder);
    synchronize_and_clear_cache();
}
