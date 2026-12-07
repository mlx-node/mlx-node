#[allow(unused_imports)]
pub(crate) use image::metadata::Orientation;
#[allow(unused_imports)]
pub(crate) use image::{
    DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits, RgbImage, Rgba, RgbaImage,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::array::attention::scaled_dot_product_attention;
#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::config::Inkling2VisionConfig;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::vision::*;
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::{Activations, LayerNorm, Linear};
#[allow(unused_imports)]
pub(crate) use mlx_core::tools::inkling::{CONTENT_IMAGE_ID, IMAGE_PAD_ID};
#[allow(unused_imports)]
pub(crate) use mlx_core::vision::validate::{
    MAX_IMAGE_BYTES, MAX_IMAGE_PIXELS, image_processing_error,
};
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};
#[allow(unused_imports)]
pub(crate) use std::collections::VecDeque;
#[allow(unused_imports)]
pub(crate) use std::io::Cursor;

mod tests {
    use super::*;

    #[test]
    fn preprocess_pads_to_40_with_minus_one_and_expands_tokens() {
        // 30×50 solid red image -> pads to 40×80 -> grid_rows=1, grid_cols=2 -> 2 image tokens
        let img = image::RgbImage::from_pixel(50, 30, image::Rgb([255, 0, 0]));
        let dyn_img = DynamicImage::ImageRgb8(img);
        let cfg = Inkling2VisionConfig::default();
        let prep = preprocess_dynamic_image(&dyn_img, &cfg).unwrap();
        assert_eq!(prep.grid_rows, 1);
        assert_eq!(prep.grid_cols, 2);
        assert_eq!(prep.num_tokens(), 2);
        assert_eq!(prep.pixels.shape().unwrap().as_ref(), &[40, 80, 3]);

        let vals = prep.pixels.to_float32().unwrap();
        // Top-left (0, 0) is red [255, 0, 0] -> [+1.0, -1.0, -1.0]
        assert!((vals[0] - 1.0).abs() < 1e-5);
        assert!((vals[1] - (-1.0)).abs() < 1e-5);
        assert!((vals[2] - (-1.0)).abs() < 1e-5);
        // Bottom-right padded pixel (39, 79) has -1 -> 2*(-1/255) - 1 = -257/255
        let pad_idx = (39 * 80 + 79) * 3;
        let expected_pad = -257.0_f32 / 255.0;
        assert!((vals[pad_idx] - expected_pad).abs() < 1e-5);

        let expanded = expand_image_tokens(&[200000, CONTENT_IMAGE_ID, 200010], &[2]).unwrap();
        assert_eq!(
            expanded,
            vec![200000, CONTENT_IMAGE_ID, IMAGE_PAD_ID, IMAGE_PAD_ID, 200010]
        );
    }

    #[test]
    fn rope_2d_keeps_cls_identity() {
        let (cos, sin) = build_2d_rope_tables(2, 2, 64, 10_000.0).unwrap();
        let x_vals: Vec<f32> = (0..(5 * 2 * 64)).map(|i| (i as f32) * 0.01).collect();
        let x = MxArray::from_float32(&x_vals, &[5, 2, 64]).unwrap();
        let rot = apply_2d_interleaved_rope(&x, &cos, &sin)
            .unwrap()
            .to_float32()
            .unwrap();
        // Row 0 (CLS) must be unchanged
        for i in 0..(2 * 64) {
            assert!((rot[i] - x_vals[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn fit_vision_dimensions_respects_padded_token_cap_without_upscaling() {
        let align = 40;
        let cases = [
            (200_000, 1),
            (1, 200_000),
            (2600, 2561),
            (2561, 2521),
            (2560, 2560),
            (5000, 3000),
        ];
        for (w, h) in cases {
            let (nw, nh) = fit_vision_dimensions(w, h, align, MAX_VISION_TOKENS);
            assert!(nw >= 1 && nw <= w, "upscaled width for {w}x{h}: {nw}");
            assert!(nh >= 1 && nh <= h, "upscaled height for {w}x{h}: {nh}");
            let tokens = nw.div_ceil(align) * nh.div_ceil(align);
            assert!(
                tokens <= MAX_VISION_TOKENS,
                "padded tokens {tokens} > {MAX_VISION_TOKENS} for {w}x{h} -> {nw}x{nh}"
            );
        }
        // End-to-end check on an extreme 200,000x1 strip: must not upscale or exceed 4096 tokens.
        let strip = image::RgbImage::from_pixel(200_000, 1, image::Rgb([128, 64, 32]));
        let prep = preprocess_dynamic_image(
            &DynamicImage::ImageRgb8(strip),
            &Inkling2VisionConfig::default(),
        )
        .unwrap();
        assert_eq!(prep.grid_rows, 1);
        assert!(prep.grid_cols <= MAX_VISION_TOKENS);
        assert!(prep.num_tokens() <= MAX_VISION_TOKENS);
    }

    #[test]
    fn preprocess_applies_exif_orientation_6_before_grid_and_pixels() {
        // Stored landscape 80x40 JPEG: left half [0..40) bright red, right half [40..80) bright blue.
        let mut stored = image::RgbImage::new(80, 40);
        for y in 0..40 {
            for x in 0..80 {
                let px = if x < 40 {
                    image::Rgb([255, 0, 0])
                } else {
                    image::Rgb([0, 0, 255])
                };
                stored.put_pixel(x, y, px);
            }
        }
        let mut raw_jpeg = Vec::new();
        DynamicImage::ImageRgb8(stored)
            .write_to(&mut Cursor::new(&mut raw_jpeg), image::ImageFormat::Jpeg)
            .unwrap();
        assert_eq!(&raw_jpeg[..2], &[0xFF, 0xD8]);

        // Splice minimal EXIF APP1 segment with Orientation = 6 (90° CW).
        let exif_app1: [u8; 36] = [
            0xFF, 0xE1, 0x00, 0x22, // APP1 marker + length (34 bytes)
            b'E', b'x', b'i', b'f', 0x00, 0x00, // Exif header
            b'I', b'I', 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00, // Little-endian TIFF header
            0x01, 0x00, // 1 IFD0 entry
            0x12, 0x01, // Tag 0x0112 (Orientation)
            0x03, 0x00, // Type SHORT (3)
            0x01, 0x00, 0x00, 0x00, // Count = 1
            0x06, 0x00, 0x00, 0x00, // Value = 6 (Rotate90 CW)
            0x00, 0x00, 0x00, 0x00, // Next IFD = 0
        ];
        let mut oriented_jpeg = Vec::with_capacity(raw_jpeg.len() + exif_app1.len());
        oriented_jpeg.extend_from_slice(&raw_jpeg[..2]);
        oriented_jpeg.extend_from_slice(&exif_app1);
        oriented_jpeg.extend_from_slice(&raw_jpeg[2..]);

        let cfg = Inkling2VisionConfig::default();
        let prep = preprocess_image_bytes(&oriented_jpeg, &cfg).unwrap();
        // After 90° CW rotation: 40 wide x 80 tall -> grid_rows = 2, grid_cols = 1.
        assert_eq!(prep.grid_rows, 2);
        assert_eq!(prep.grid_cols, 1);
        assert_eq!(prep.pixels.shape().unwrap().as_ref(), &[80, 40, 3]);

        // Top half (y=10, x=20) should be red (~[+1, -1, -1]), bottom half (y=60, x=20) blue (~[-1, -1, +1]).
        let vals = prep.pixels.to_float32().unwrap();
        let top_idx = (10 * 40 + 20) * 3;
        assert!(
            vals[top_idx] > 0.7 && vals[top_idx + 2] < -0.7,
            "expected red top half after 90° CW EXIF rotate, got {:?}",
            &vals[top_idx..top_idx + 3]
        );
        let bot_idx = (60 * 40 + 20) * 3;
        assert!(
            vals[bot_idx] < -0.7 && vals[bot_idx + 2] > 0.7,
            "expected blue bottom half after 90° CW EXIF rotate, got {:?}",
            &vals[bot_idx..bot_idx + 3]
        );
    }

    #[test]
    fn preprocess_oversized_transparent_rgba_preserves_8x8_checkerboard() {
        // 5000x3000 fully transparent image -> downscales first, then composites onto 8x8 checkerboard.
        let rgba = RgbaImage::from_pixel(5000, 3000, Rgba([0, 0, 0, 0]));
        let cfg = Inkling2VisionConfig::default();
        let prep = preprocess_dynamic_image(&DynamicImage::ImageRgba8(rgba), &cfg).unwrap();
        assert!(prep.num_tokens() <= MAX_VISION_TOKENS);

        let shape = prep.pixels.shape().unwrap();
        let w_pad = shape[1] as usize;
        let vals = prep.pixels.to_float32().unwrap();
        let norm = |u: u8| 2.0_f32 * (f32::from(u) / 255.0) - 1.0;
        let check_px = |x: usize, y: usize, expected_u8: u8| {
            let idx = (y * w_pad + x) * 3;
            let want = norm(expected_u8);
            for c in 0..3 {
                assert!(
                    (vals[idx + c] - want).abs() < 1e-5,
                    "pixel ({x},{y}) ch {c}: got {}, expected {want} (u8={expected_u8})",
                    vals[idx + c]
                );
            }
        };
        check_px(0, 0, 204);
        check_px(7, 7, 204);
        check_px(8, 0, 153);
        check_px(0, 8, 153);
        check_px(8, 8, 204);
    }

    #[test]
    fn preprocess_premultiplied_rgba_resize_avoids_halo_and_blends_semitransparent_exact() {
        // 1) Oversized RGBA (3200x3200 -> resizes down): left half hidden red under alpha=0,
        // right half opaque white. Premultiplied resize must produce zero red tint on the seam.
        let mut rgba = RgbaImage::new(3200, 3200);
        for y in 0..3200 {
            for x in 0..3200 {
                let px = if x < 1600 {
                    Rgba([255, 0, 0, 0])
                } else {
                    Rgba([255, 255, 255, 255])
                };
                rgba.put_pixel(x, y, px);
            }
        }
        let cfg = Inkling2VisionConfig::default();
        let prep = preprocess_dynamic_image(&DynamicImage::ImageRgba8(rgba), &cfg).unwrap();
        let shape = prep.pixels.shape().unwrap();
        let (h_pad, w_pad) = (shape[0] as usize, shape[1] as usize);
        let vals = prep.pixels.to_float32().unwrap();
        // Every non-padded pixel must be neutral grey/white (`r == g == b`); red bleed would make r > g.
        let (target_w, target_h) =
            fit_vision_dimensions(3200, 3200, cfg.alignment(), MAX_VISION_TOKENS);
        assert!(target_w < 3200 && target_h < 3200);
        assert!(h_pad >= target_h && w_pad >= target_w);
        for y in 0..target_h.min(32) {
            for x in 0..target_w {
                let idx = (y * w_pad + x) * 3;
                assert!(
                    (vals[idx] - vals[idx + 1]).abs() < 1e-5
                        && (vals[idx + 1] - vals[idx + 2]).abs() < 1e-5,
                    "red halo leaked at ({x},{y}): {:?}",
                    &vals[idx..idx + 3]
                );
            }
        }

        // 2) Exact integer blend formula on semi-transparent pixel (a = 128) without resize.
        let semi = RgbaImage::from_pixel(16, 16, Rgba([100, 200, 50, 128]));
        let prep_semi = preprocess_dynamic_image(&DynamicImage::ImageRgba8(semi), &cfg).unwrap();
        let s_vals = prep_semi.pixels.to_float32().unwrap();
        let s_w = prep_semi.pixels.shape().unwrap()[1] as usize;
        let expected_u8 = |c: u16, bg: u16| ((c * 128 + bg * 127 + 127) / 255) as u8;
        let norm = |u: u8| 2.0_f32 * (f32::from(u) / 255.0) - 1.0;
        // (0, 0) sits on 204 square; (8, 0) sits on 153 square.
        for (x, bg) in [(0usize, 204u16), (8usize, 153u16)] {
            let idx = x * 3;
            let want = [
                norm(expected_u8(100, bg)),
                norm(expected_u8(200, bg)),
                norm(expected_u8(50, bg)),
            ];
            for c in 0..3 {
                assert!(
                    (s_vals[idx + c] - want[c]).abs() < 1e-5,
                    "semi-transparent blend mismatch at x={x} ch={c}: got {}, want {}",
                    s_vals[idx + c],
                    want[c]
                );
            }
        }
        // Verify padded region at y=20 is still -257/255.
        let pad_idx = (20 * s_w) * 3;
        assert!((s_vals[pad_idx] - (-257.0_f32 / 255.0)).abs() < 1e-5);
    }

    #[test]
    fn preprocess_oversized_rgb_uses_bilinear_without_catmull_rom_ringing() {
        // 3200x3200 high-contrast 2-stripe image (20 vs 235) where CatmullRom overshoots below 20 / above 235.
        let mut rgb = RgbImage::new(3200, 3200);
        for y in 0..3200 {
            for x in 0..3200 {
                let v = if x < 1600 { 20 } else { 235 };
                rgb.put_pixel(x, y, image::Rgb([v, v, v]));
            }
        }
        let cfg = Inkling2VisionConfig::default();
        let (target_w, target_h) =
            fit_vision_dimensions(3200, 3200, cfg.alignment(), MAX_VISION_TOKENS);
        let expected_rgb = image::imageops::resize(
            &rgb,
            target_w as u32,
            target_h as u32,
            image::imageops::FilterType::Triangle,
        );
        let prep = preprocess_dynamic_image(&DynamicImage::ImageRgb8(rgb), &cfg).unwrap();
        let w_pad = prep.pixels.shape().unwrap()[1] as usize;
        let vals = prep.pixels.to_float32().unwrap();
        let lo = 2.0_f32 * (20.0 / 255.0) - 1.0 - 1e-5;
        let hi = 2.0_f32 * (235.0 / 255.0) - 1.0 + 1e-5;
        for y in 0..target_h.min(8) {
            for x in 0..target_w {
                let idx = (y * w_pad + x) * 3;
                let exp_v = 2.0_f32
                    * (f32::from(expected_rgb.get_pixel(x as u32, y as u32).0[0]) / 255.0)
                    - 1.0;
                assert!(
                    (vals[idx] - exp_v).abs() < 1e-5,
                    "bilinear mismatch at ({x},{y}): got {}, want {exp_v}",
                    vals[idx]
                );
                assert!(
                    vals[idx] >= lo && vals[idx] <= hi,
                    "ringing/overshoot detected at ({x},{y}): {}",
                    vals[idx]
                );
            }
        }
    }

    #[test]
    fn vit_fp32_residual_stream_preserves_small_layerscale_updates_and_returns_bf16() {
        // Synthetic 23-block ViT with hidden_size=16, num_heads=4 (head_dim=4), patch_size=4,
        // spatial_merge_size=2, image_size=8 (posemb_grid_size=2), projection_dim=16.
        // With `hidden ~ 2.0`, BF16 ULP is `2^-6 = 0.015625`, so `ls1 = ls2 = 1e-4` updates of
        // `~1e-4` per sublayer (46 updates total -> delta ~ 0.0046) would be rounded to ZERO in
        // a BF16 residual stream, whereas an FP32 residual stream accumulates all 46 updates!
        let cfg = Inkling2VisionConfig {
            hidden_size: 16,
            intermediate_size: 16,
            num_hidden_layers: 23,
            num_attention_heads: 4,
            image_size: 8,
            patch_size: 4,
            spatial_merge_size: 2,
            projection_dim: 16,
            layer_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
        };
        let d = 16i64;
        let ones_d = MxArray::from_float32(&[1.0f32; 16], &[d]).unwrap();
        let zeros_d = MxArray::from_float32(&[0.0f32; 16], &[d]).unwrap();
        // Pre-LN bias = 2.0 pushes every hidden channel to ~2.0 (BF16 ULP = 0.015625).
        let pre_ln_bias = MxArray::from_float32(&[2.0f32; 16], &[d]).unwrap();
        let zeros_mat_bf16 = MxArray::zeros(&[d, d], Some(DType::BFloat16)).unwrap();
        // Constant +1.0 bias on o_proj and fc2 ensures each sublayer contributes `+1.0 * 1e-4` in FP32.
        let one_bias_f32 = MxArray::from_float32(&[1.0f32; 16], &[d]).unwrap();
        let ls_small = MxArray::from_float32(&[1e-4_f32; 16], &[d]).unwrap();

        let make_block = |ls: &MxArray| -> Inkling2VisionBlock {
            Inkling2VisionBlock {
                norm1: LayerNorm::from_weights(&ones_d, Some(&zeros_d), Some(1e-5)).unwrap(),
                q_proj: VisionLinear::from_weights(&zeros_mat_bf16, Some(&zeros_d)).unwrap(),
                k_proj: VisionLinear::from_weights(&zeros_mat_bf16, Some(&zeros_d)).unwrap(),
                v_proj: VisionLinear::from_weights(&zeros_mat_bf16, Some(&zeros_d)).unwrap(),
                o_proj: VisionLinear::from_weights(&zeros_mat_bf16, Some(&one_bias_f32)).unwrap(),
                ls1: ls.clone(),
                norm2: LayerNorm::from_weights(&ones_d, Some(&zeros_d), Some(1e-5)).unwrap(),
                fc1: VisionLinear::from_weights(&zeros_mat_bf16, Some(&zeros_d)).unwrap(),
                fc2: VisionLinear::from_weights(&zeros_mat_bf16, Some(&one_bias_f32)).unwrap(),
                ls2: ls.clone(),
            }
        };

        // Identity-like projector that reads the first 16 channels directly (`fc1` = [64, 64] I,
        // `fc2` = [16, 64] selecting first 16 channels) so the final hidden shift is observable.
        let mut fc1_w = vec![0.0f32; 64 * 64];
        for i in 0..64 {
            fc1_w[i * 64 + i] = 1.0;
        }
        let mut fc2_w = vec![0.0f32; 16 * 64];
        for i in 0..16 {
            fc2_w[i * 64 + i] = 1.0;
        }
        let build_enc = |ls: &MxArray| Inkling2VisionEncoder {
            config: cfg.clone(),
            class_embedding: zeros_d.clone(),
            class_position_embedding: zeros_d.clone(),
            patch_weight_flat: MxArray::zeros(&[d, 3 * 4 * 4], Some(DType::Float32)).unwrap(),
            position_embedding: MxArray::zeros(&[4, d], Some(DType::Float32)).unwrap(),
            pre_ln: LayerNorm::from_weights(&ones_d, Some(&pre_ln_bias), Some(1e-5)).unwrap(),
            blocks: (0..23).map(|_| make_block(ls)).collect(),
            proj_fc1: VisionLinear::from_weights(
                &MxArray::from_float32(&fc1_w, &[64, 64]).unwrap(),
                None,
            )
            .unwrap(),
            proj_fc2: VisionLinear::from_weights(
                &MxArray::from_float32(&fc2_w, &[16, 64]).unwrap(),
                None,
            )
            .unwrap(),
        };

        let img = RgbImage::from_pixel(8, 8, image::Rgb([128, 128, 128]));
        let prep = preprocess_dynamic_image(&DynamicImage::ImageRgb8(img), &cfg).unwrap();

        let enc_small = build_enc(&ls_small);
        let enc_zero = build_enc(&zeros_d);
        let out_small = enc_small.encode(&prep).unwrap();
        let out_zero = enc_zero.encode(&prep).unwrap();
        assert_eq!(out_small.dtype().unwrap(), DType::BFloat16);
        assert_eq!(out_small.shape().unwrap().as_ref(), &[1, 16]);

        // Directly run the 23 blocks on FP32 `hidden` to verify the exact FP32 residual delta = 46 * 1e-4 = 0.0046.
        let (cos_t, sin_t) = build_2d_rope_tables(2, 2, 4, 10_000.0).unwrap();
        let mut h_small = MxArray::from_float32(&vec![2.0f32; 5 * 16], &[5, 16]).unwrap();
        let mut h_zero = h_small.clone();
        for (bs, bz) in enc_small.blocks.iter().zip(enc_zero.blocks.iter()) {
            h_small = bs.forward(&h_small, &cos_t, &sin_t, 4, 4).unwrap();
            h_zero = bz.forward(&h_zero, &cos_t, &sin_t, 4, 4).unwrap();
        }
        assert_eq!(h_small.dtype().unwrap(), DType::Float32);
        let v_small = h_small.to_float32().unwrap();
        let v_zero = h_zero.to_float32().unwrap();
        let delta = v_small[16] - v_zero[16];
        assert!(
            (delta - 0.0046).abs() < 1e-5,
            "FP32 residual stream must accumulate 46 * 1e-4 = 0.0046 (BF16 would round to 0), got {delta}"
        );
        // Also verify `encode` output matches BF16 projection cleanly with finite values.
        assert!(!out_small.has_nan_or_inf().unwrap());
        assert!(!out_zero.has_nan_or_inf().unwrap());
    }

    #[test]
    fn preprocess_image_bytes_enforces_byte_pixel_format_and_alloc_limits_before_decode() {
        let cfg = Inkling2VisionConfig::default();

        // 1. Empty payload rejected with structured prefix.
        let err = preprocess_image_bytes(&[], &cfg)
            .err()
            .expect("empty bytes must fail");
        assert!(
            err.reason
                .starts_with(mlx_core::vision::validate::IMAGE_PROCESSING_ERROR_PREFIX),
            "missing image_processing_error prefix: {}",
            err.reason
        );

        // 2. > 32 MiB encoded payload rejected before decoding.
        let oversized = vec![0u8; MAX_IMAGE_BYTES + 1];
        let err = preprocess_image_bytes(&oversized, &cfg)
            .err()
            .expect("oversized bytes must fail");
        assert!(
            err.reason
                .starts_with(mlx_core::vision::validate::IMAGE_PROCESSING_ERROR_PREFIX),
            "missing image_processing_error prefix: {}",
            err.reason
        );

        // 3. > 32 MP PNG IHDR (8000x5000 = 40 MP) rejected before decoding body.
        let mut png = Vec::new();
        DynamicImage::ImageRgb8(RgbImage::from_pixel(1, 1, image::Rgb([10, 20, 30])))
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();
        let mut over_32mp = png.clone();
        over_32mp[16..20].copy_from_slice(&8000u32.to_be_bytes());
        over_32mp[20..24].copy_from_slice(&5000u32.to_be_bytes());
        let err = preprocess_image_bytes(&over_32mp, &cfg)
            .err()
            .expect("40 MP PNG header must be rejected before decode");
        assert!(
            err.reason
                .starts_with(mlx_core::vision::validate::IMAGE_PROCESSING_ERROR_PREFIX),
            "missing image_processing_error prefix: {}",
            err.reason
        );

        // 4. Zero-dimension PNG IHDR rejected before decoding.
        let mut zero_dim = png;
        zero_dim[16..20].copy_from_slice(&0u32.to_be_bytes());
        let err = preprocess_image_bytes(&zero_dim, &cfg)
            .err()
            .expect("0-width PNG header must be rejected before decode");
        assert!(
            err.reason
                .starts_with(mlx_core::vision::validate::IMAGE_PROCESSING_ERROR_PREFIX),
            "missing image_processing_error prefix: {}",
            err.reason
        );

        // 5. Unsupported BMP format rejected with structured prefix.
        let bmp: &[u8] = &[
            0x42, 0x4d, 0x3a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x36, 0x00, 0x00, 0x00,
            0x28, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00,
            0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00,
            0x00, 0x00,
        ];
        let err = preprocess_image_bytes(bmp, &cfg)
            .err()
            .expect("BMP payload must be rejected");
        assert!(
            err.reason
                .starts_with(mlx_core::vision::validate::IMAGE_PROCESSING_ERROR_PREFIX),
            "missing image_processing_error prefix: {}",
            err.reason
        );
    }

    #[test]
    fn resize_rgba_premultiplied_bilinear_matches_rgba32f_reference() {
        use image::Rgba32FImage;

        let reference_resize = |rgba: &RgbaImage, tw: u32, th: u32| -> RgbaImage {
            let (w, h) = rgba.dimensions();
            let mut premul = Rgba32FImage::new(w, h);
            for (src, dst) in rgba.pixels().zip(premul.pixels_mut()) {
                let a = f32::from(src[3]) / 255.0;
                *dst = Rgba([
                    (f32::from(src[0]) / 255.0) * a,
                    (f32::from(src[1]) / 255.0) * a,
                    (f32::from(src[2]) / 255.0) * a,
                    a,
                ]);
            }
            let resized =
                image::imageops::resize(&premul, tw, th, image::imageops::FilterType::Triangle);
            let mut out = RgbaImage::new(tw, th);
            for (src, dst) in resized.pixels().zip(out.pixels_mut()) {
                *dst = unpremultiply_rgba_pixel(src.0);
            }
            out
        };

        // Test downscale (square + non-square), 1:1, extreme aspect downscale, and vertical upscale.
        let cases = [
            (97u32, 83u32, 37u32, 29u32),
            (120, 45, 51, 19),
            (64, 64, 64, 64),
            (40, 128, 40, 1),
            (31, 17, 19, 37),
        ];
        for (w, h, tw, th) in cases {
            let mut img = RgbaImage::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    let px = if x < w / 3 {
                        // Hidden bright red under alpha=0 to catch any premultiplication bug.
                        Rgba([255, 0, 0, 0])
                    } else if x < (2 * w) / 3 {
                        // Semi-transparent gradient.
                        Rgba([
                            ((x * 19 + y * 7) % 256) as u8,
                            ((x * 11 + y * 23) % 256) as u8,
                            ((x * 5 + y * 31) % 256) as u8,
                            (((x + y) * 13) % 255 + 1) as u8,
                        ])
                    } else {
                        // Opaque pattern.
                        Rgba([
                            ((x * 37 + y * 3) % 256) as u8,
                            ((x * 13 + y * 41) % 256) as u8,
                            ((x * 29 + y * 17) % 256) as u8,
                            255,
                        ])
                    };
                    img.put_pixel(x, y, px);
                }
            }
            let got = resize_rgba_premultiplied_bilinear(&img, tw, th);
            let want = reference_resize(&img, tw, th);
            assert_eq!(got.dimensions(), want.dimensions());
            for y in 0..th {
                for x in 0..tw {
                    let g = got.get_pixel(x, y).0;
                    let e = want.get_pixel(x, y).0;
                    for c in 0..4 {
                        let diff = g[c].abs_diff(e[c]);
                        assert!(
                            diff <= 1,
                            "({w}x{h}->{tw}x{th}) mismatch at ({x},{y}) ch {c}: got {g:?}, ref {e:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn resize_rgba_premultiplied_bilinear_tall_strip_is_linear_and_exact() {
        use image::Rgba32FImage;

        // 1. Tall narrow strip `2 x 200_000 -> 2 x 40` (v_ratio = 5000):
        // Recomputing `triangle_axis_span` on every intervening source row would perform
        // ~2 billion vertical weight evaluations; caching `pending_span` must stay strictly
        // `O(h + target_h)` (`<= 4*h + 6*target_h`, ~800k evaluations).
        let (w, h, tw, th) = (2u32, 200_000u32, 2u32, 40u32);
        let mut strip = RgbaImage::new(w, h);
        for y in 0..h {
            let band = y / 50_000;
            let px0 = match band {
                0 => Rgba([255, 0, 0, 0]),     // hidden red under alpha=0
                1 => Rgba([40, 180, 90, 128]), // semi-transparent green
                2 => Rgba([20, 60, 220, 255]), // opaque blue
                _ => Rgba([240, 210, 30, 192]),
            };
            let px1 = Rgba([
                ((y * 7) % 256) as u8,
                ((y * 13) % 256) as u8,
                ((y * 29) % 256) as u8,
                if y % 3 == 0 { 0 } else { 200 },
            ]);
            strip.put_pixel(0, y, px0);
            strip.put_pixel(1, y, px1);
        }

        let mut v_evals = 0u64;
        let got = resize_rgba_premultiplied_bilinear_inner(&strip, tw, th, Some(&mut v_evals));
        let max_linear_evals = 4 * u64::from(h) + 6 * u64::from(th);
        assert!(
            v_evals <= max_linear_evals,
            "tall strip downscale exceeded O(h + target_h) vertical weight evals: got {v_evals}, cap {max_linear_evals}"
        );

        let mut premul = Rgba32FImage::new(w, h);
        for (src, dst) in strip.pixels().zip(premul.pixels_mut()) {
            let a = f32::from(src[3]) / 255.0;
            *dst = Rgba([
                (f32::from(src[0]) / 255.0) * a,
                (f32::from(src[1]) / 255.0) * a,
                (f32::from(src[2]) / 255.0) * a,
                a,
            ]);
        }
        let resized_ref =
            image::imageops::resize(&premul, tw, th, image::imageops::FilterType::Triangle);
        for y in 0..th {
            for x in 0..tw {
                let g = got.get_pixel(x, y).0;
                let e = unpremultiply_rgba_pixel(resized_ref.get_pixel(x, y).0).0;
                for c in 0..4 {
                    assert!(
                        g[c].abs_diff(e[c]) <= 1,
                        "tall strip mismatch at ({x},{y}) ch {c}: got {g:?}, ref {e:?}"
                    );
                }
            }
        }

        // 2. Extreme 100,000:1 downscale `1 x 200_000 -> 1 x 2` must also remain strictly linear.
        let extreme = RgbaImage::from_pixel(1, 200_000, Rgba([100, 150, 200, 128]));
        let mut extreme_evals = 0u64;
        let extreme_out =
            resize_rgba_premultiplied_bilinear_inner(&extreme, 1, 2, Some(&mut extreme_evals));
        assert!(
            extreme_evals <= 4 * 200_000 + 6 * 2,
            "extreme 1x200_000 -> 1x2 exceeded linear vertical weight evals: got {extreme_evals}"
        );
        for y in 0..2 {
            assert_eq!(extreme_out.get_pixel(0, y).0, [100, 150, 200, 128]);
        }

        // 3. Vertical upscale branch `2 x 40 -> 2 x 400` must remain O(target_h).
        let small = RgbaImage::from_pixel(2, 40, Rgba([64, 128, 192, 255]));
        let mut up_evals = 0u64;
        let up_out = resize_rgba_premultiplied_bilinear_inner(&small, 2, 400, Some(&mut up_evals));
        assert!(
            up_evals <= 6 * 400,
            "upscale exceeded O(target_h) vertical weight evals: got {up_evals}"
        );
        assert_eq!(up_out.get_pixel(0, 200).0, [64, 128, 192, 255]);
    }

    #[test]
    fn probe_image_grid_bytes_matches_preprocess_across_orientations_and_limits() {
        let cfg = Inkling2VisionConfig::default();

        // 1. Normal PNG (50x30 -> grid 1x2)
        let mut png_bytes = Vec::new();
        DynamicImage::ImageRgb8(RgbImage::from_pixel(50, 30, image::Rgb([255, 0, 0])))
            .write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
            .unwrap();
        let prep_png = preprocess_image_bytes(&png_bytes, &cfg).unwrap();
        assert_eq!(
            probe_image_grid_bytes(&png_bytes, &cfg).unwrap(),
            (prep_png.grid_rows, prep_png.grid_cols)
        );

        // 2. EXIF Orientation 6 (90° CW) JPEG: stored 80x40 -> rotated 40x80 -> grid (2, 1)
        let mut raw_jpeg = Vec::new();
        DynamicImage::ImageRgb8(RgbImage::from_pixel(80, 40, image::Rgb([10, 20, 30])))
            .write_to(&mut Cursor::new(&mut raw_jpeg), ImageFormat::Jpeg)
            .unwrap();
        let exif_app1: [u8; 36] = [
            0xFF, 0xE1, 0x00, 0x22, b'E', b'x', b'i', b'f', 0x00, 0x00, b'I', b'I', 0x2A, 0x00,
            0x08, 0x00, 0x00, 0x00, 0x01, 0x00, 0x12, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00,
            0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ];
        let mut oriented_jpeg = Vec::with_capacity(raw_jpeg.len() + exif_app1.len());
        oriented_jpeg.extend_from_slice(&raw_jpeg[..2]);
        oriented_jpeg.extend_from_slice(&exif_app1);
        oriented_jpeg.extend_from_slice(&raw_jpeg[2..]);
        let prep_orient = preprocess_image_bytes(&oriented_jpeg, &cfg).unwrap();
        assert_eq!(
            probe_image_grid_bytes(&oriented_jpeg, &cfg).unwrap(),
            (prep_orient.grid_rows, prep_orient.grid_cols)
        );
        assert_eq!(
            probe_image_grid_bytes(&oriented_jpeg, &cfg).unwrap(),
            (2, 1)
        );

        // 3. Oversized image (3200x3200 -> fit_vision_dimensions downscale)
        let mut big_png = Vec::new();
        DynamicImage::ImageRgb8(RgbImage::from_pixel(
            3200,
            3200,
            image::Rgb([100, 150, 200]),
        ))
        .write_to(&mut Cursor::new(&mut big_png), ImageFormat::Png)
        .unwrap();
        let prep_big = preprocess_image_bytes(&big_png, &cfg).unwrap();
        assert_eq!(
            probe_image_grid_bytes(&big_png, &cfg).unwrap(),
            (prep_big.grid_rows, prep_big.grid_cols)
        );

        // 4. Error validation matches preprocess_image_bytes (empty, >32 MiB, >32 MP, 0-dim, BMP)
        assert!(
            probe_image_grid_bytes(&[], &cfg)
                .unwrap_err()
                .reason
                .starts_with(mlx_core::vision::validate::IMAGE_PROCESSING_ERROR_PREFIX)
        );
        assert!(
            probe_image_grid_bytes(&vec![0u8; MAX_IMAGE_BYTES + 1], &cfg)
                .unwrap_err()
                .reason
                .starts_with(mlx_core::vision::validate::IMAGE_PROCESSING_ERROR_PREFIX)
        );
        let mut over_32mp = png_bytes.clone();
        over_32mp[16..20].copy_from_slice(&8000u32.to_be_bytes());
        over_32mp[20..24].copy_from_slice(&5000u32.to_be_bytes());
        assert!(
            probe_image_grid_bytes(&over_32mp, &cfg)
                .unwrap_err()
                .reason
                .starts_with(mlx_core::vision::validate::IMAGE_PROCESSING_ERROR_PREFIX)
        );
        let mut zero_dim = png_bytes;
        zero_dim[16..20].copy_from_slice(&0u32.to_be_bytes());
        assert!(
            probe_image_grid_bytes(&zero_dim, &cfg)
                .unwrap_err()
                .reason
                .starts_with(mlx_core::vision::validate::IMAGE_PROCESSING_ERROR_PREFIX)
        );
    }
}
