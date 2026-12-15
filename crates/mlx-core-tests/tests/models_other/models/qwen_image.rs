//! Comprehensive integration test suite for the Qwen-Image diffusion stack
//! (`Conv3d`, `layer_norm_no_affine`, `FlowMatchEulerDiscreteScheduler`,
//! `QwenEmbedRope`, `LoraCollection`/`LoraLinear`, `AutoencoderKLQwenImage`,
//! `Qwen2_5VlEncoder`, and `QwenImagePipeline` for 2512 T2I & Edit-2511).
//!
//! Layout:
//! - Fast synthetic unit tests (always run, <5s).
//! - Real-weight component tests (guarded by `D:\mlx-node\models\qwen-image-shared`).
//! - Full E2E image generation & editing tests (`#[ignore]`, runnable via
//!   `cargo test -p mlx-core-tests --test models_other models::qwen_image -- --ignored --nocapture`).

use std::collections::HashMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use image::{DynamicImage, GenericImageView, ImageFormat, Rgb, RgbImage};
use mlx_core::array::{DType, MxArray, synchronize_and_clear_cache};
use mlx_core::models::qwen_image::{
    AutoencoderKLQwenImage, CONDITION_IMAGE_AREA, EDIT_DROP_PREFIX, EDIT_PROMPT_TEMPLATE,
    FlowMatchEulerDiscreteScheduler, FlowMatchSchedulerConfig, LoraCollection, LoraLinear,
    LoraWeights, MAX_DENOISER_IMAGE_TOKENS, MAX_EDIT_IMAGES, MAX_IMAGE_DIM, MAX_INFERENCE_STEPS,
    MAX_PROMPT_BYTES, MAX_REF_IMAGE_AREA, MIN_IMAGE_DIM, MIN_REF_IMAGE_AREA, QwenEmbedRope,
    QwenImageEditParams, QwenImageGenerateParams, QwenImagePipeline, QwenImagePipelineConfig,
    QwenImageTransformerConfig, QwenImageVaeConfig, T2I_DROP_PREFIX, T2I_PROMPT_TEMPLATE,
    VAE_IMAGE_AREA, apply_cfg_norm_rescale, apply_qwen_rope, calculate_dimensions, calculate_shift,
    image_to_vae_nhwc, known_lora_target_dims, pack_latents_nhwc, unpack_latents_nhwc,
    vae_nhwc_to_png, validate_edit_image_buffers, validate_edit_params, validate_generate_params,
    validate_inference_steps, validate_lora_collection, validate_output_dimensions,
    validate_ref_image_area, validate_true_cfg_scale,
};
use mlx_core::models::qwen2_5_vl::{
    Qwen2_5VlEncoder, Qwen2_5VlVisionConfig, compute_mrope_cos_sin, compute_mrope_position_ids,
    compute_window_index, expand_image_tokens, preprocess_condition_image, reverse_window_index,
    smart_resize,
};
use mlx_core::nn::{Conv3d, Linear, conv3d, layer_norm_no_affine};
use mlx_core::tokenizer::load_hf_tokenizer_from_dir;
use mlx_core::utils::gguf::parse_gguf;
use mlx_core::vision::conv2d::conv2d_forward;

const SHARED_MODEL_DIR: &str = r"D:\mlx-node\models\qwen-image-shared";
const MODEL_2512_DIR: &str = r"D:\mlx-node\models\qwen-image-2512-gguf";
const MODEL_EDIT_2511_DIR: &str = r"D:\mlx-node\models\qwen-image-edit-2511-gguf";

const PNG_MAGIC: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

fn workspace_target_output_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/ directory")
        .parent()
        .expect("workspace root")
        .join("target")
        .join("qwen_image_test_outputs")
}

fn pixel_stddev(rgb: &RgbImage) -> f64 {
    let raw = rgb.as_raw();
    assert!(!raw.is_empty(), "decoded image must have pixels");
    let n = raw.len() as f64;
    let mean = raw.iter().map(|&b| f64::from(b)).sum::<f64>() / n;
    let var = raw
        .iter()
        .map(|&b| {
            let d = f64::from(b) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    var.sqrt()
}

fn build_synthetic_mug_png(width: u32, height: u32) -> Vec<u8> {
    let mut img = RgbImage::new(width, height);
    let w_f = width as f32;
    let h_f = height as f32;

    for (x, y, px) in img.enumerate_pixels_mut() {
        let nx = (x as f32) / w_f;
        let ny = (y as f32) / h_f;

        // Warm morning sunlight backdrop above a wooden table surface.
        let mut r;
        let mut g;
        let mut b;
        if ny > 0.62 {
            // Wooden table with horizontal grain streaks.
            let grain = (ny * 45.0).sin() * 14.0 + (nx * 18.0).cos() * 6.0;
            r = (145.0 + grain).clamp(0.0, 255.0);
            g = (95.0 + grain * 0.7).clamp(0.0, 255.0);
            b = (55.0 + grain * 0.4).clamp(0.0, 255.0);
        } else {
            // Warm sunlit wall gradient.
            r = (235.0 - ny * 40.0 + nx * 15.0).clamp(0.0, 255.0);
            g = (205.0 - ny * 45.0 + nx * 10.0).clamp(0.0, 255.0);
            b = (165.0 - ny * 55.0).clamp(0.0, 255.0);
        }

        // Crisp red ceramic mug body in the center.
        let in_body = (0.34..=0.66).contains(&nx) && (0.35..=0.74).contains(&ny);
        let dx_handle = nx - 0.66;
        let dy_handle = (ny - 0.54) * 1.1;
        let handle_dist = (dx_handle * dx_handle + dy_handle * dy_handle).sqrt();
        let in_handle = nx > 0.65 && (0.065..=0.105).contains(&handle_dist);

        if in_body || in_handle {
            let shade = 1.0 - ((nx - 0.44).abs() * 1.1).min(0.45);
            r = (215.0 * shade + 25.0).clamp(0.0, 255.0);
            g = (32.0 * shade + 8.0).clamp(0.0, 255.0);
            b = (28.0 * shade + 8.0).clamp(0.0, 255.0);
        }

        *px = Rgb([r as u8, g as u8, b as u8]);
    }

    let mut bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png)
        .expect("encode synthetic mug PNG");
    bytes
}

// ============================================================================
// 1. Fast synthetic unit tests (always run, <5s)
// ============================================================================

#[test]
fn conv3d_hand_computed_and_t1_causal_matches_conv2d() {
    // Part A: Exact 1x3x3x3x1 dot product with functional `conv3d`.
    // sum_{k=1}^{27} 0.5 * k^2 = 0.5 * (27 * 28 * 55 / 6) = 3465.0.
    let input_data: Vec<f32> = (1..=27).map(|v| v as f32).collect();
    let weight_data: Vec<f32> = (1..=27).map(|v| (v as f32) * 0.5).collect();

    let input = MxArray::from_float32(&input_data, &[1, 3, 3, 3, 1]).unwrap();
    let weight = MxArray::from_float32(&weight_data, &[1, 3, 3, 3, 1]).unwrap();

    let out = conv3d(&input, &weight, [1, 1, 1], [0, 0, 0], [1, 1, 1], 1).unwrap();
    assert_eq!(out.shape().unwrap().as_ref(), &[1, 1, 1, 1, 1]);
    let vals = out.to_float32_vec().unwrap();
    assert_eq!(vals.len(), 1);
    assert!(
        (vals[0] - 3465.0).abs() < 1e-3,
        "expected 3465.0, got {}",
        vals[0]
    );

    // Part B: Asymmetric PyTorch [O, I, kD, kH, kW] -> MLX [O, kD, kH, kW, I] + bias.
    let mut asym_input = vec![0.0f32; 27];
    for d in 0..3 {
        for h in 0..3 {
            for w in 0..3 {
                asym_input[d * 9 + h * 3 + w] = (100 * d + 10 * h + w + 1) as f32;
            }
        }
    }
    let x = MxArray::from_float32(&asym_input, &[1, 3, 3, 3, 1]).unwrap();

    let mut w_ncdhw = vec![0.0f32; 2 * 27];
    let idx = |o: usize, d: usize, h: usize, w: usize| o * 27 + d * 9 + h * 3 + w;
    // out channel 0 selects (d=0, h=1, w=2) = 13.0 -> +0.5 = 13.5
    w_ncdhw[idx(0, 0, 1, 2)] = 1.0;
    // out channel 1: 2*(d=2,h=0,w=1)=404 - 1*(d=1,h=2,w=0)=121 => 283.0 - 3.0 = 280.0
    w_ncdhw[idx(1, 2, 0, 1)] = 2.0;
    w_ncdhw[idx(1, 1, 2, 0)] = -1.0;

    let w_pt = MxArray::from_float32(&w_ncdhw, &[2, 1, 3, 3, 3]).unwrap();
    let bias = MxArray::from_float32(&[0.5, -3.0], &[2]).unwrap();
    let layer =
        Conv3d::from_pytorch_weights(&w_pt, Some(&bias), [1, 1, 1], [0, 0, 0], [1, 1, 1], 1)
            .unwrap();
    let y = layer.forward(&x).unwrap();
    assert_eq!(y.shape().unwrap().as_ref(), &[1, 1, 1, 1, 2]);
    let y_vals = y.to_float32_vec().unwrap();
    assert!((y_vals[0] - 13.5).abs() < 1e-4, "got {}", y_vals[0]);
    assert!((y_vals[1] - 280.0).abs() < 1e-4, "got {}", y_vals[1]);

    // Part C: T=1 with causal left-padding (2, 0) and kT=3 matches Conv2d on W[:, 2, :, :, :].
    let (batch, h, w, c_in, c_out) = (1i64, 4i64, 5i64, 3i64, 4i64);
    let (kt, kh, kw) = (3i64, 3i64, 3i64);

    let x_data: Vec<f32> = (0..(batch * h * w * c_in))
        .map(|i| ((i as f32) * 0.17 - 1.3).sin())
        .collect();
    let w_data: Vec<f32> = (0..(c_out * kt * kh * kw * c_in))
        .map(|i| ((i as f32) * 0.11 + 0.5).cos() * 0.3)
        .collect();
    let b_data: Vec<f32> = (0..c_out).map(|i| (i as f32) * 0.25 - 0.5).collect();

    let x_ndhwc = MxArray::from_float32(&x_data, &[batch, 1, h, w, c_in]).unwrap();
    let w_3d = MxArray::from_float32(&w_data, &[c_out, kt, kh, kw, c_in]).unwrap();
    let b_3d = MxArray::from_float32(&b_data, &[c_out]).unwrap();

    let x_padded = x_ndhwc.pad(&[0, 0, 2, 0, 0, 0, 0, 0, 0, 0], 0.0).unwrap();
    let conv3d_layer =
        Conv3d::from_weights(&w_3d, Some(&b_3d), [1, 1, 1], [0, 1, 1], [1, 1, 1], 1).unwrap();
    let out_3d = conv3d_layer.forward(&x_padded).unwrap();
    assert_eq!(out_3d.shape().unwrap().as_ref(), &[batch, 1, h, w, c_out]);

    let x_nhwc = x_ndhwc.reshape(&[batch, h, w, c_in]).unwrap();
    let w_2d = w_3d
        .slice_axis(1, 2, 3)
        .unwrap()
        .reshape(&[c_out, kh, kw, c_in])
        .unwrap();
    let out_2d = conv2d_forward(&x_nhwc, &w_2d, Some(&b_3d), (1, 1), (1, 1), (1, 1), 1).unwrap();
    assert_eq!(out_2d.shape().unwrap().as_ref(), &[batch, h, w, c_out]);

    let vals_3d = out_3d
        .reshape(&[batch, h, w, c_out])
        .unwrap()
        .to_float32_vec()
        .unwrap();
    let vals_2d = out_2d.to_float32_vec().unwrap();
    assert_eq!(vals_3d.len(), vals_2d.len());
    for (i, (&a, &b)) in vals_3d.iter().zip(vals_2d.iter()).enumerate() {
        // cuDNN may dispatch TF32 Tensor Cores for 3D conv (~1e-3 mantissa step).
        assert!(
            (a - b).abs() < 2e-3,
            "T=1 causal Conv3d vs Conv2d mismatch at {i}: {a} vs {b}"
        );
    }
}

#[test]
fn layer_norm_no_affine_matches_formula() {
    let eps = 1e-6_f32;
    let shape = [2i64, 3, 5];
    let last_dim = shape[2] as usize;
    let data: Vec<f32> = (0..(2 * 3 * 5))
        .map(|i| {
            let x = i as f32;
            (x * 0.37 - 4.2) + (x * 0.73).sin() * 2.5
        })
        .collect();

    let x = MxArray::from_float32(&data, &shape).unwrap();
    let out = layer_norm_no_affine(&x, eps).unwrap();
    assert_eq!(out.shape().unwrap().as_ref(), &shape);
    assert_eq!(out.dtype().unwrap(), DType::Float32);

    let actual = out.to_float32_vec().unwrap();
    assert_eq!(actual.len(), data.len());

    for (row_idx, (in_row, out_row)) in data
        .chunks_exact(last_dim)
        .zip(actual.chunks_exact(last_dim))
        .enumerate()
    {
        let mean = in_row.iter().map(|&v| f64::from(v)).sum::<f64>() / (last_dim as f64);
        let var = in_row
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            / (last_dim as f64);
        let inv_std = 1.0 / (var + f64::from(eps)).sqrt();

        for (col_idx, (&v, &got)) in in_row.iter().zip(out_row.iter()).enumerate() {
            let expected = ((f64::from(v) - mean) * inv_std) as f32;
            assert!(
                (got - expected).abs() < 1e-5,
                "row {row_idx} col {col_idx}: got {got} vs expected {expected}"
            );
        }
    }

    // Also verify BF16 input preserves BF16 dtype and stays close to FP32 reference.
    let x_bf16 = x.astype(DType::BFloat16).unwrap();
    let out_bf16 = layer_norm_no_affine(&x_bf16, eps).unwrap();
    assert_eq!(out_bf16.dtype().unwrap(), DType::BFloat16);
    let bf16_vals = out_bf16
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    for (i, (&got, &ref_val)) in bf16_vals.iter().zip(actual.iter()).enumerate() {
        assert!(
            got.is_finite() && (got - ref_val).abs() < 3e-2,
            "bf16 layer_norm_no_affine mismatch at {i}: {got} vs {ref_val}"
        );
    }
}

#[test]
fn flow_match_scheduler_base_and_lightning() {
    // 1. Base 50-step dynamic-shifting schedule with terminal stretch to 0.02.
    let mut base_sched = FlowMatchEulerDiscreteScheduler::new(FlowMatchSchedulerConfig::default());
    base_sched.set_timesteps(50, 4096);

    let base_sigmas = base_sched.sigmas();
    let base_timesteps = base_sched.timesteps();
    assert_eq!(base_sigmas.len(), 51);
    assert_eq!(base_timesteps.len(), 50);
    assert!((base_sigmas[0] - 1.0).abs() < 1e-12);
    assert!((base_sigmas[49] - 0.02).abs() < 1e-12);
    assert_eq!(base_sigmas[50], 0.0);
    assert!((base_timesteps[0] - 1000.0).abs() < 1e-9);
    assert!((base_timesteps[49] - 20.0).abs() < 1e-9);
    for pair in base_sigmas.windows(2) {
        assert!(pair[0] > pair[1], "base sigmas must strictly decrease");
    }

    let mu_base = calculate_shift(4096, 256, 8192, 0.5, 0.9);
    let expected_mu = 0.5 + (0.9 - 0.5) * (4096.0 - 256.0) / (8192.0 - 256.0);
    assert!((mu_base - expected_mu).abs() < 1e-12);

    // 2. 4-step Lightning schedule: mu = ln(3), shift_terminal = None,
    //    exact sigmas = [1.0, 0.9, 0.75, 0.5, 0.0].
    let ln3 = 3.0_f64.ln();
    let lightning_cfg = FlowMatchSchedulerConfig::lightning();
    assert!((lightning_cfg.base_shift - ln3).abs() < 1e-12);
    assert!((lightning_cfg.max_shift - ln3).abs() < 1e-12);
    assert_eq!(lightning_cfg.shift_terminal, None);
    assert_eq!(calculate_shift(1024, 256, 8192, ln3, ln3), ln3);

    let mut lightning_sched = FlowMatchEulerDiscreteScheduler::new(lightning_cfg);
    lightning_sched.set_timesteps(4, 4096);

    let expected_sigmas = [1.0, 0.9, 0.75, 0.5, 0.0];
    assert_eq!(lightning_sched.sigmas().len(), 5);
    assert_eq!(lightning_sched.timesteps().len(), 4);
    for (got, exp) in lightning_sched.sigmas().iter().zip(expected_sigmas.iter()) {
        assert!(
            (got - exp).abs() < 1e-12,
            "lightning sigma mismatch: got {got}, expected {exp}"
        );
    }
    for (got, exp) in lightning_sched
        .timesteps()
        .iter()
        .zip(expected_sigmas[..4].iter())
    {
        assert!(
            (got - exp * 1000.0).abs() < 1e-9,
            "lightning timestep mismatch: got {got}, expected {}",
            exp * 1000.0
        );
    }

    // 3. FP32 Euler step: sample + (sigmas[1] - sigmas[0]) * velocity, dt = -0.1.
    let sample = MxArray::from_float32(&[1.0, -2.0, 3.5, 0.25], &[1, 4]).unwrap();
    let velocity = MxArray::from_float32(&[2.0, 4.0, -5.0, 1.0], &[1, 4]).unwrap();

    let next_f32 = lightning_sched.step(&velocity, 0, &sample).unwrap();
    assert_eq!(next_f32.dtype().unwrap(), DType::Float32);
    let got_f32 = next_f32.to_float32_vec().unwrap();
    let expected_next = [0.8_f32, -2.4, 4.0, 0.15];
    for (&g, &e) in got_f32.iter().zip(expected_next.iter()) {
        assert!((g - e).abs() < 1e-6, "Euler step got {g}, expected {e}");
    }

    // BF16 input runs arithmetic in FP32 and casts back to BF16.
    let sample_bf16 = sample.astype(DType::BFloat16).unwrap();
    let velocity_bf16 = velocity.astype(DType::BFloat16).unwrap();
    let next_bf16 = lightning_sched
        .step(&velocity_bf16, 0, &sample_bf16)
        .unwrap();
    assert_eq!(next_bf16.dtype().unwrap(), DType::BFloat16);
    let got_bf16 = next_bf16
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    for (&g, &e) in got_bf16.iter().zip(expected_next.iter()) {
        assert!(
            (g - e).abs() < 2e-2,
            "BF16 Euler step got {g}, expected {e}"
        );
    }

    // Out-of-range step index must return an error.
    assert!(lightning_sched.step(&velocity, 4, &sample).is_err());
}

#[test]
fn qwen_rope_norm_identity_centered_hw_and_multi_image() {
    let rope = QwenEmbedRope::new(10000.0, [16, 56, 56], true);
    assert_eq!(rope.half_dim(), 64);

    // 1. Norm preservation on [B=1, S=16, H=2, D=128].
    let emb = rope.forward(&[(1, 4, 4)], 6).unwrap();
    assert_eq!(emb.img_cos.shape().unwrap().as_ref(), &[1, 16, 1, 64]);
    assert_eq!(emb.img_sin.shape().unwrap().as_ref(), &[1, 16, 1, 64]);
    assert_eq!(emb.txt_cos.shape().unwrap().as_ref(), &[1, 6, 1, 64]);
    assert_eq!(emb.txt_sin.shape().unwrap().as_ref(), &[1, 6, 1, 64]);

    let n = 16 * 2 * 128;
    let data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.137).sin() * 2.0).collect();
    let x = MxArray::from_float32(&data, &[1, 16, 2, 128]).unwrap();
    let y = apply_qwen_rope(&x, &emb.img_cos, &emb.img_sin).unwrap();
    let y_data = y.to_float32_vec().unwrap();

    for tok in 0..16 {
        for head in 0..2 {
            let off = (tok * 2 + head) * 128;
            let norm_x = data[off..off + 128]
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                .sqrt();
            let norm_y = y_data[off..off + 128]
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                .sqrt();
            assert!(
                (norm_x - norm_y).abs() < 1e-5,
                "norm drift at tok={tok} head={head}: {norm_x} vs {norm_y}"
            );
        }
    }

    // 2. Zero position (f=0, h=0, w=0) is an exact identity rotation.
    // For (1, 2, 2) with scale_rope=true: h = [-1, 0], w = [-1, 0], so token 3 is (0, 0, 0).
    let emb_id = rope.forward(&[(1, 2, 2)], 1).unwrap();
    let cos_id = emb_id.img_cos.to_float32_vec().unwrap();
    let sin_id = emb_id.img_sin.to_float32_vec().unwrap();
    for k in 0..64 {
        assert!((cos_id[3 * 64 + k] - 1.0).abs() < 1e-7);
        assert!(sin_id[3 * 64 + k].abs() < 1e-7);
    }

    let x_id_data: Vec<f32> = (0..4 * 128).map(|i| (i as f32) * 0.01 - 1.5).collect();
    let x_id = MxArray::from_float32(&x_id_data, &[1, 4, 1, 128]).unwrap();
    let y_id = apply_qwen_rope(&x_id, &emb_id.img_cos, &emb_id.img_sin)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    for d in 0..128 {
        assert!(
            (x_id_data[3 * 128 + d] - y_id[3 * 128 + d]).abs() < 1e-6,
            "zero-position identity failed at dim {d}"
        );
    }

    // 3. Centered H/W ranges for even and odd patch counts.
    assert_eq!(rope.spatial_axis_start(64), -32);
    assert_eq!(rope.spatial_axis_start(64) + 64 - 1, 31);
    assert_eq!(rope.spatial_axis_start(65), -33);
    assert_eq!(rope.spatial_axis_start(65) + 65 - 1, 31);

    // 4. Multi-image Edit-2511 frames: image 0 -> frame=0, image 1 -> frame=1,
    //    text positions start at max_vid_index = max(h/2, w/2) = 1 across all 3 axes.
    let emb_multi = rope.forward(&[(1, 2, 2), (1, 2, 2)], 2).unwrap();
    assert_eq!(emb_multi.img_cos.shape().unwrap().as_ref(), &[1, 8, 1, 64]);
    let m_cos = emb_multi.img_cos.to_float32_vec().unwrap();
    let m_sin = emb_multi.img_sin.to_float32_vec().unwrap();
    for k in 0..8 {
        assert!((m_cos[k] - 1.0).abs() < 1e-7);
        assert!(m_sin[k].abs() < 1e-7);
    }
    let img1_off = 4 * 64;
    assert!((m_cos[img1_off] - 1.0_f64.cos() as f32).abs() < 1e-6);
    assert!((m_sin[img1_off] - 1.0_f64.sin() as f32).abs() < 1e-6);

    let txt_cos = emb_multi.txt_cos.to_float32_vec().unwrap();
    let txt_sin = emb_multi.txt_sin.to_float32_vec().unwrap();
    for &axis_off in &[0usize, 8, 36] {
        assert!((txt_cos[axis_off] - 1.0_f64.cos() as f32).abs() < 1e-6);
        assert!((txt_sin[axis_off] - 1.0_f64.sin() as f32).abs() < 1e-6);
        assert!((txt_cos[64 + axis_off] - 2.0_f64.cos() as f32).abs() < 1e-6);
        assert!((txt_sin[64 + axis_off] - 2.0_f64.sin() as f32).abs() < 1e-6);
    }
}

#[test]
fn lora_linear_matches_base_plus_low_rank_delta() {
    let w = MxArray::from_float32(
        &[
            1.0, 0.5, -0.25, 0.75, //
            -0.5, 1.0, 0.25, -0.5, //
            0.25, -0.75, 1.0, 0.5,
        ],
        &[3, 4],
    )
    .unwrap();
    let b = MxArray::from_float32(&[0.1, -0.2, 0.3], &[3]).unwrap();
    let linear = Linear::from_weights(&w, Some(&b)).unwrap();

    let down = MxArray::from_float32(
        &[
            0.5, -0.5, 1.0, 0.25, //
            -0.25, 0.75, -0.5, 1.0,
        ],
        &[2, 4],
    )
    .unwrap();
    let up = MxArray::from_float32(
        &[
            1.0, -0.5, //
            0.25, 0.75, //
            -0.75, 0.5,
        ],
        &[3, 2],
    )
    .unwrap();
    let scale = 0.25_f32; // (alpha = 1.0 / rank = 2) * strength = 0.5

    let x = MxArray::from_float32(&[1.0, 2.0, -1.0, 0.5, -0.5, 1.5, 2.0, -1.0], &[2, 4]).unwrap();

    let mut layer = LoraLinear::from_linear(linear);
    assert!(!layer.has_lora());
    let base_out = layer.forward(&x).unwrap();

    let adapter = LoraWeights::new(down.clone(), up.clone(), scale).unwrap();
    assert_eq!(adapter.rank().unwrap(), 2);
    layer.attach_lora(adapter);
    assert!(layer.has_lora());

    let lora_out = layer.forward(&x).unwrap();
    let expected = base_out
        .add(
            &x.matmul(&down.transpose(None).unwrap())
                .unwrap()
                .matmul(&up.transpose(None).unwrap())
                .unwrap()
                .mul_scalar(f64::from(scale))
                .unwrap(),
        )
        .unwrap();

    let got_vec = lora_out.to_float32_vec().unwrap();
    let exp_vec = expected.to_float32_vec().unwrap();
    assert_eq!(got_vec.len(), exp_vec.len());
    for (&g, &e) in got_vec.iter().zip(exp_vec.iter()) {
        assert!((g - e).abs() < 1e-5, "LoRA output mismatch: {g} vs {e}");
    }

    // Detaching LoRA restores exact base output.
    layer.clear_lora();
    assert!(!layer.has_lora());
    let restored = layer.forward(&x).unwrap().to_float32_vec().unwrap();
    let base_vec = base_out.to_float32_vec().unwrap();
    for (&r, &bv) in restored.iter().zip(base_vec.iter()) {
        assert!((r - bv).abs() < 1e-6);
    }
}

#[test]
fn vae_pack_unpack_roundtrip() {
    let (batch, h_lat, w_lat, channels) = (2usize, 8usize, 10usize, 16usize);
    let mut nhwc_data = vec![0.0f32; batch * h_lat * w_lat * channels];
    for b in 0..batch {
        for y in 0..h_lat {
            for x in 0..w_lat {
                for c in 0..channels {
                    let idx = ((b * h_lat + y) * w_lat + x) * channels + c;
                    nhwc_data[idx] = (b * 100_000 + y * 1_000 + x * 100 + c) as f32;
                }
            }
        }
    }

    let latents = MxArray::from_float32(
        &nhwc_data,
        &[batch as i64, h_lat as i64, w_lat as i64, channels as i64],
    )
    .unwrap();

    let packed = pack_latents_nhwc(&latents).unwrap();
    let (ph, pw) = (h_lat / 2, w_lat / 2);
    assert_eq!(
        packed.shape().unwrap().as_ref(),
        &[batch as i64, (ph * pw) as i64, (channels * 4) as i64]
    );

    // Verify exact diffusers feature layout: c * 4 + ry * 2 + rx.
    let packed_vals = packed.to_float32_vec().unwrap();
    for b in 0..batch {
        for py in 0..ph {
            for px in 0..pw {
                let tok = py * pw + px;
                for c in 0..channels {
                    for ry in 0..2 {
                        for rx in 0..2 {
                            let feat = c * 4 + ry * 2 + rx;
                            let p_idx = (b * (ph * pw) + tok) * (channels * 4) + feat;
                            let y = py * 2 + ry;
                            let x = px * 2 + rx;
                            let expected = (b * 100_000 + y * 1_000 + x * 100 + c) as f32;
                            assert_eq!(packed_vals[p_idx], expected);
                        }
                    }
                }
            }
        }
    }

    let unpacked = unpack_latents_nhwc(&packed, h_lat * 8, w_lat * 8).unwrap();
    assert_eq!(
        unpacked.shape().unwrap().as_ref(),
        &[batch as i64, h_lat as i64, w_lat as i64, channels as i64]
    );
    assert_eq!(unpacked.to_float32_vec().unwrap(), nhwc_data);

    // Mismatched pixel size must return an error.
    assert!(unpack_latents_nhwc(&packed, h_lat * 8 + 16, w_lat * 8).is_err());
}

#[test]
fn qwen2_5_vl_processing_and_mirrored_mrope_and_window_index() {
    // 1. smart_resize rounding and pixel bounds.
    assert_eq!(
        smart_resize(384, 384, 28, 3136, 12_845_056).unwrap(),
        (392, 392)
    );
    assert_eq!(
        smart_resize(384, 512, 28, 3136, 12_845_056).unwrap(),
        (392, 504)
    );
    let (h_hi, w_hi) = smart_resize(4000, 4000, 28, 3136, 1_000_000).unwrap();
    assert_eq!(h_hi % 28, 0);
    assert_eq!(w_hi % 28, 0);
    assert!(u64::from(h_hi) * u64::from(w_hi) <= 1_000_000);
    assert_eq!(
        smart_resize(28, 28, 28, 3136, 12_845_056).unwrap(),
        (56, 56)
    );

    // 2. preprocess_condition_image shape + temporal frame duplication.
    let vis_cfg = Qwen2_5VlVisionConfig::default();
    let mut rgb = RgbImage::new(84, 56);
    for (x, y, px) in rgb.enumerate_pixels_mut() {
        *px = Rgb([(x * 3) as u8, (y * 4) as u8, ((x + y) % 256) as u8]);
    }
    let processed = preprocess_condition_image(&DynamicImage::ImageRgb8(rgb), &vis_cfg).unwrap();
    assert_eq!(processed.grid_thw, [1, 4, 6]);
    assert_eq!(processed.num_merged_tokens, 6);
    assert_eq!(
        processed.pixel_values.shape().unwrap().as_ref(),
        &[24, 1176]
    );
    let pv = processed.pixel_values.to_float32_vec().unwrap();
    let patch_area = 14 * 14;
    for p in 0..24 {
        for c in 0..3 {
            let off = p * 1176 + c * 2 * patch_area;
            assert_eq!(
                &pv[off..off + patch_area],
                &pv[off + patch_area..off + 2 * patch_area]
            );
        }
    }

    // 3. expand_image_tokens & compute_mrope_position_ids.
    let (vs, ve, img_tok) = (151_652u32, 151_653u32, 151_655u32);
    let raw_ids = vec![10, vs, img_tok, ve, 20];
    let expanded = expand_image_tokens(&raw_ids, &[[1, 4, 6]], img_tok, 2).unwrap();
    assert_eq!(
        expanded,
        vec![
            10, vs, img_tok, img_tok, img_tok, img_tok, img_tok, img_tok, ve, 20
        ]
    );
    assert_eq!(
        expand_image_tokens(&expanded, &[[1, 4, 6]], img_tok, 2).unwrap(),
        expanded
    );

    let pos_ids = compute_mrope_position_ids(&expanded, &[[1, 4, 6]], vs, img_tok, 2).unwrap();
    assert_eq!(pos_ids.shape().unwrap().as_ref(), &[3, 1, 10]);
    let pos_flat = pos_ids.to_int32().unwrap();
    assert_eq!(&pos_flat[0..10], &[0, 1, 2, 2, 2, 2, 2, 2, 5, 6]);
    assert_eq!(&pos_flat[10..20], &[0, 1, 2, 2, 2, 3, 3, 3, 5, 6]);
    assert_eq!(&pos_flat[20..30], &[0, 1, 2, 3, 4, 2, 3, 4, 5, 6]);

    // 4. Mirrored contiguous M-RoPE [16, 24, 24] sections + half-dim symmetry.
    let mrope_pos = MxArray::from_int32(&[2, 3, 5, 7, 9, 11], &[3, 1, 2]).unwrap();
    let (cos, sin) =
        compute_mrope_cos_sin(&mrope_pos, 128, 1_000_000.0, [16, 24, 24], DType::Float32).unwrap();
    assert_eq!(cos.shape().unwrap().as_ref(), &[1, 1, 2, 128]);
    assert_eq!(sin.shape().unwrap().as_ref(), &[1, 1, 2, 128]);
    let cos_v = cos.to_float32_vec().unwrap();
    let sin_v = sin.to_float32_vec().unwrap();
    let expected_axes = [[2.0_f64, 5.0, 9.0], [3.0, 7.0, 11.0]];
    for (tok, axis_vals) in expected_axes.iter().enumerate() {
        let base = tok * 128;
        for i in 0..64 {
            let axis = if i < 16 {
                0
            } else if i < 40 {
                1
            } else {
                2
            };
            let inv_freq = 1.0 / 1_000_000.0_f64.powf((2 * i) as f64 / 128.0);
            let angle = axis_vals[axis] * inv_freq;
            assert!((cos_v[base + i] - angle.cos() as f32).abs() < 1e-5);
            assert!((sin_v[base + i] - angle.sin() as f32).abs() < 1e-5);
            assert_eq!(cos_v[base + i], cos_v[base + 64 + i]);
            assert_eq!(sin_v[base + i], sin_v[base + 64 + i]);
        }
    }

    // 5. Window index permutation + reverse_window_index bijection.
    let (win_small, cu_small) = compute_window_index(&[[1, 12, 10]], 112, 2, 14).unwrap();
    assert_eq!(cu_small, vec![0, 64, 80, 112, 120]);
    assert_eq!(win_small.len(), 30);
    assert_eq!(&win_small[0..8], &[0, 1, 2, 3, 5, 6, 7, 8]);
    assert_eq!(&win_small[16..20], &[4, 9, 14, 19]);
    assert_eq!(&win_small[28..30], &[24, 29]);

    let (win_multi, cu_multi) =
        compute_window_index(&[[1, 28, 28], [1, 16, 24]], 112, 2, 14).unwrap();
    let total_merged = 14 * 14 + 8 * 12;
    assert_eq!(win_multi.len(), total_merged);
    assert_eq!(*cu_multi.first().unwrap(), 0);
    assert_eq!(*cu_multi.last().unwrap(), (total_merged * 4) as i64);
    assert_eq!(cu_multi.len(), 1 + 16 + 6);
    let rev = reverse_window_index(&win_multi);
    let orig: Vec<i32> = (0..total_merged as i32).collect();
    let permuted: Vec<i32> = win_multi.iter().map(|&idx| orig[idx as usize]).collect();
    let restored: Vec<i32> = rev.iter().map(|&idx| permuted[idx as usize]).collect();
    assert_eq!(restored, orig);
}

#[test]
fn pipeline_helpers_calculate_dimensions_png_roundtrip_and_cfg_rescale() {
    // 1. calculate_dimensions (aspect-preserving, rounded to multiple of 32, >= 32).
    assert_eq!(calculate_dimensions(VAE_IMAGE_AREA, 1.0), (1024, 1024));
    assert_eq!(calculate_dimensions(CONDITION_IMAGE_AREA, 1.0), (384, 384));
    assert_eq!(
        calculate_dimensions(VAE_IMAGE_AREA, 16.0 / 9.0),
        (1376, 768)
    );
    let (w_ext, h_ext) = calculate_dimensions(CONDITION_IMAGE_AREA, 1000.0);
    assert!(w_ext >= 32 && w_ext % 32 == 0);
    assert_eq!(h_ext, 32);

    // 2. image_to_vae_nhwc -> vae_nhwc_to_png -> PNG decode roundtrip.
    let mut src = RgbImage::new(32, 16);
    for (x, y, px) in src.enumerate_pixels_mut() {
        *px = Rgb([(x * 8) as u8, (y * 16) as u8, ((x + y) * 5) as u8]);
    }
    let nhwc = image_to_vae_nhwc(&DynamicImage::ImageRgb8(src.clone())).unwrap();
    assert_eq!(nhwc.shape().unwrap().as_ref(), &[1, 16, 32, 3]);

    let png = vae_nhwc_to_png(&nhwc).unwrap();
    assert!(png.len() > 8 && png[..8] == PNG_MAGIC);
    let decoded = image::load_from_memory(&png).unwrap().to_rgb8();
    assert_eq!(decoded.dimensions(), (32, 16));
    for (&a, &b) in src.as_raw().iter().zip(decoded.as_raw().iter()) {
        assert!(a.abs_diff(b) <= 1, "RGB roundtrip drift > 1: {a} vs {b}");
    }

    // 3. apply_cfg_norm_rescale: preserves per-token channel L2 norm of cond_pred
    //    along the direction of neg + scale * (cond - neg).
    let cond =
        MxArray::from_float32(&[3.0, 4.0, 0.0, 0.0, 0.0, 5.0, 12.0, 0.0], &[1, 2, 4]).unwrap();
    let neg =
        MxArray::from_float32(&[1.0, 1.0, 1.0, 1.0, -1.0, 2.0, 3.0, 4.0], &[1, 2, 4]).unwrap();

    let rescaled = apply_cfg_norm_rescale(&cond, &neg, 4.0).unwrap();
    assert_eq!(rescaled.shape().unwrap().as_ref(), &[1, 2, 4]);
    let vals = rescaled.to_float32_vec().unwrap();

    let n0 = vals[0..4].iter().map(|v| v * v).sum::<f32>().sqrt();
    let n1 = vals[4..8].iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((n0 - 5.0).abs() < 1e-4, "token 0 norm mismatch: {n0}");
    assert!((n1 - 13.0).abs() < 1e-4, "token 1 norm mismatch: {n1}");

    // Verify exact direction matches comb = neg + 4 * (cond - neg) normalized to cond's norm.
    let comb0 = [9.0_f32, 13.0, -3.0, -3.0];
    let comb0_norm = comb0.iter().map(|v| v * v).sum::<f32>().sqrt();
    for c in 0..4 {
        let expected = comb0[c] * (5.0 / comb0_norm);
        assert!(
            (vals[c] - expected).abs() < 1e-4,
            "CFG rescale direction mismatch at ch {c}: {} vs {expected}",
            vals[c]
        );
    }
}

#[test]
fn lora_rejects_out_of_bounds_and_shape_mismatched_safetensors() {
    struct TempFileGuard(PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let make_safetensors = |header_json: &str, payload: &[u8]| -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + header_json.len() + payload.len());
        out.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
        out.extend_from_slice(header_json.as_bytes());
        out.extend_from_slice(payload);
        out
    };

    let write_case = |suffix: &str, bytes: &[u8]| -> TempFileGuard {
        let path = std::env::temp_dir().join(format!(
            "mlx_qwen_image_lora_test_{}_{suffix}.safetensors",
            std::process::id()
        ));
        std::fs::write(&path, bytes).expect("write synthetic safetensors");
        TempFileGuard(path)
    };

    // 1. data_offsets past EOF (both slightly past EOF and absurdly huge offset).
    let oob_header = r#"{"transformer_blocks.0.attn.to_q.lora_down.weight":{"dtype":"F32","shape":[2,4],"data_offsets":[0,32]},"transformer_blocks.0.attn.to_q.lora_up.weight":{"dtype":"F32","shape":[4,2],"data_offsets":[32,64]}}"#;
    let oob_file = write_case("oob", &make_safetensors(oob_header, &[0u8; 8]));
    assert!(
        LoraCollection::from_safetensors(&oob_file.0, 1.0, DType::Float32).is_err(),
        "must reject data_offsets past EOF"
    );

    let huge_oob_header = r#"{"transformer_blocks.0.attn.to_q.lora_down.weight":{"dtype":"F32","shape":[2,4],"data_offsets":[0,100000000000]}}"#;
    let huge_oob_file = write_case("huge_oob", &make_safetensors(huge_oob_header, &[0u8; 8]));
    assert!(
        LoraCollection::from_safetensors(&huge_oob_file.0, 1.0, DType::Float32).is_err(),
        "must reject huge out-of-bounds offset without allocating"
    );

    // 2. Byte length != shape * dtype element size (shape [2,4] F32 needs 32 bytes, offsets span 16).
    let mismatch_header = r#"{"transformer_blocks.0.attn.to_q.lora_down.weight":{"dtype":"F32","shape":[2,4],"data_offsets":[0,16]},"transformer_blocks.0.attn.to_q.lora_up.weight":{"dtype":"F32","shape":[4,2],"data_offsets":[16,48]}}"#;
    let mismatch_file = write_case(
        "byte_mismatch",
        &make_safetensors(mismatch_header, &[0u8; 64]),
    );
    assert!(
        LoraCollection::from_safetensors(&mismatch_file.0, 1.0, DType::Float32).is_err(),
        "must reject byte length != shape * dtype"
    );

    // 3. Inverted data_offsets (start > end).
    let inverted_header = r#"{"transformer_blocks.0.attn.to_q.lora_down.weight":{"dtype":"F32","shape":[2,4],"data_offsets":[32,16]}}"#;
    let inverted_file = write_case("inverted", &make_safetensors(inverted_header, &[0u8; 64]));
    assert!(
        LoraCollection::from_safetensors(&inverted_file.0, 1.0, DType::Float32).is_err(),
        "must reject inverted data_offsets"
    );

    // 4. Oversized header length (> 64 MiB).
    let mut bad_header_len = Vec::new();
    bad_header_len.extend_from_slice(&(128u64 * 1024 * 1024).to_le_bytes());
    bad_header_len.extend_from_slice(b"{}");
    let oversized_hdr_file = write_case("oversized_hdr", &bad_header_len);
    assert!(
        LoraCollection::from_safetensors(&oversized_hdr_file.0, 1.0, DType::Float32).is_err(),
        "must reject oversized header length"
    );

    // 5. Rank mismatch between down [4,8] and up [8,2].
    let rank_mismatch_header = r#"{"transformer_blocks.0.attn.to_q.lora_down.weight":{"dtype":"F32","shape":[4,8],"data_offsets":[0,128]},"transformer_blocks.0.attn.to_q.lora_up.weight":{"dtype":"F32","shape":[8,2],"data_offsets":[128,192]}}"#;
    let rank_mismatch_file = write_case(
        "rank_mismatch",
        &make_safetensors(rank_mismatch_header, &[0u8; 192]),
    );
    assert!(
        LoraCollection::from_safetensors(&rank_mismatch_file.0, 1.0, DType::Float32).is_err(),
        "must reject mismatched down/up ranks"
    );

    // 5b. Overlapping / aliased data_offsets rejected before reading payload bytes.
    let overlap_header = r#"{"transformer_blocks.0.attn.to_q.lora_down.weight":{"dtype":"F32","shape":[2,4],"data_offsets":[0,32]},"transformer_blocks.0.attn.to_q.lora_up.weight":{"dtype":"F32","shape":[4,2],"data_offsets":[16,48]}}"#;
    let overlap_file = write_case("overlap", &make_safetensors(overlap_header, &[0u8; 64]));
    assert!(
        LoraCollection::from_safetensors(&overlap_file.0, 1.0, DType::Float32).is_err(),
        "must reject partially overlapping safetensors data_offsets"
    );

    let alias_header = r#"{"transformer_blocks.0.attn.to_q.lora_down.weight":{"dtype":"F32","shape":[2,4],"data_offsets":[0,32]},"transformer_blocks.0.attn.to_q.lora_up.weight":{"dtype":"F32","shape":[4,2],"data_offsets":[0,32]}}"#;
    let alias_file = write_case("alias", &make_safetensors(alias_header, &[0u8; 64]));
    assert!(
        LoraCollection::from_safetensors(&alias_file.0, 1.0, DType::Float32).is_err(),
        "must reject aliased safetensors data_offsets"
    );

    // 6. Control: valid minimal safetensors loads cleanly.
    let valid_file = write_case("valid", &make_safetensors(oob_header, &[0u8; 64]));
    let loaded = LoraCollection::from_safetensors(&valid_file.0, 1.0, DType::Float32).unwrap();
    assert_eq!(loaded.len(), 1);
    assert!(!loaded.is_empty());
    let keys: Vec<&str> = loaded.keys().collect();
    assert_eq!(keys, vec!["transformer_blocks.0.attn.to_q"]);
}

#[test]
fn lora_rejects_unmatched_keys_and_wrong_projection_shape() {
    let cfg = QwenImageTransformerConfig {
        in_channels: 8,
        out_channels: 2,
        patch_size: 2,
        num_layers: 2,
        num_attention_heads: 2,
        attention_head_dim: 16,
        joint_attention_dim: 12,
        axes_dims_rope: [4, 6, 6],
        guidance_embeds: false,
        zero_cond_t: false,
    };

    let target_dims = known_lora_target_dims(&cfg);
    assert_eq!(target_dims.len(), 6 + 2 * 14);
    assert_eq!(
        target_dims.get("transformer_blocks.0.attn.to_q"),
        Some(&(32, 32))
    );
    assert_eq!(target_dims.get("img_in"), Some(&(32, 8)));
    assert_eq!(target_dims.get("txt_in"), Some(&(32, 12)));
    assert_eq!(target_dims.get("proj_out"), Some(&(8, 32)));

    // 1. Empty collection rejected.
    let empty = LoraCollection {
        adapters: HashMap::new(),
    };
    assert!(validate_lora_collection(&cfg, &empty).is_err());

    // 2. Unmatched keys (0 matches) rejected.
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
    let unmatched = LoraCollection {
        adapters: unmatched_map,
    };
    assert!(validate_lora_collection(&cfg, &unmatched).is_err());

    // 3. Wrong in_features for transformer_blocks.0.attn.to_q (expected in=32, got 16).
    let mut wrong_in_map = HashMap::new();
    wrong_in_map.insert(
        "transformer_blocks.0.attn.to_q".to_string(),
        LoraWeights::new(
            MxArray::from_float32(&vec![0.1_f32; 4 * 16], &[4, 16]).unwrap(),
            MxArray::from_float32(&vec![0.1_f32; 32 * 4], &[32, 4]).unwrap(),
            1.0,
        )
        .unwrap(),
    );
    assert!(
        validate_lora_collection(
            &cfg,
            &LoraCollection {
                adapters: wrong_in_map
            }
        )
        .is_err()
    );

    // 4. Wrong out_features for transformer_blocks.0.attn.to_q (expected out=32, got 16).
    let mut wrong_out_map = HashMap::new();
    wrong_out_map.insert(
        "transformer_blocks.0.attn.to_q".to_string(),
        LoraWeights::new(
            MxArray::from_float32(&vec![0.1_f32; 4 * 32], &[4, 32]).unwrap(),
            MxArray::from_float32(&vec![0.1_f32; 16 * 4], &[16, 4]).unwrap(),
            1.0,
        )
        .unwrap(),
    );
    assert!(
        validate_lora_collection(
            &cfg,
            &LoraCollection {
                adapters: wrong_out_map
            }
        )
        .is_err()
    );

    // 4b. Partially incompatible LoRA (1 valid key + 1 unknown/misspelled key) must be rejected.
    let mut partial_map = HashMap::new();
    partial_map.insert(
        "transformer_blocks.0.attn.to_q".to_string(),
        LoraWeights::new(
            MxArray::from_float32(&vec![0.1_f32; 4 * 32], &[4, 32]).unwrap(),
            MxArray::from_float32(&vec![0.1_f32; 32 * 4], &[32, 4]).unwrap(),
            1.0,
        )
        .unwrap(),
    );
    partial_map.insert(
        "transformer_blocks.0.attn.to_q_misspelled".to_string(),
        LoraWeights::new(
            MxArray::from_float32(&vec![0.1_f32; 4 * 32], &[4, 32]).unwrap(),
            MxArray::from_float32(&vec![0.1_f32; 32 * 4], &[32, 4]).unwrap(),
            1.0,
        )
        .unwrap(),
    );
    let partial_err = validate_lora_collection(
        &cfg,
        &LoraCollection {
            adapters: partial_map,
        },
    )
    .expect_err("must reject partially incompatible LoRA containing unknown keys");
    assert!(
        partial_err
            .reason
            .contains("transformer_blocks.0.attn.to_q_misspelled"),
        "error should name unknown LoRA key, got: {}",
        partial_err.reason
    );

    // 5. Exact matching shape succeeds and reports matched count.
    let mut valid_map = HashMap::new();
    valid_map.insert(
        "transformer_blocks.0.attn.to_q".to_string(),
        LoraWeights::new(
            MxArray::from_float32(&vec![0.1_f32; 4 * 32], &[4, 32]).unwrap(),
            MxArray::from_float32(&vec![0.1_f32; 32 * 4], &[32, 4]).unwrap(),
            1.0,
        )
        .unwrap(),
    );
    let matched = validate_lora_collection(
        &cfg,
        &LoraCollection {
            adapters: valid_map,
        },
    )
    .unwrap();
    assert_eq!(matched, 1);
}

#[test]
fn pipeline_validation_rejects_unbounded_steps_dims_and_images() {
    // Steps bounds
    assert!(validate_inference_steps(0).is_err());
    assert!(validate_inference_steps(500).is_err());
    assert!(validate_inference_steps(1).is_ok());
    assert!(validate_inference_steps(MAX_INFERENCE_STEPS).is_ok());

    // Dimension bounds
    assert!(validate_output_dimensions(8192, 1024, true).is_err());
    assert!(validate_output_dimensions(1024, 8, true).is_err());
    assert!(validate_output_dimensions(520, 512, true).is_err());
    assert!(validate_output_dimensions(MIN_IMAGE_DIM, MAX_IMAGE_DIM, true).is_ok());
    assert!(validate_output_dimensions(1024, 1024, true).is_ok());

    // CFG scale bounds
    assert!(validate_true_cfg_scale(f32::NAN).is_err());
    assert!(validate_true_cfg_scale(f32::INFINITY).is_err());
    assert!(validate_true_cfg_scale(-1.0).is_err());
    assert!(validate_true_cfg_scale(0.0).is_ok());
    assert!(validate_true_cfg_scale(4.0).is_ok());

    // Edit image buffer count & non-empty bounds
    assert!(validate_edit_image_buffers(&[]).is_err());
    assert!(validate_edit_image_buffers(&vec![vec![1u8; 4]; 17]).is_err());
    assert!(validate_edit_image_buffers(&[vec![]]).is_err());
    assert!(validate_edit_image_buffers(&vec![vec![1u8; 4]; MAX_EDIT_IMAGES]).is_ok());

    // Full generate param validation
    let valid_gen = QwenImageGenerateParams {
        prompt: "test".to_string(),
        negative_prompt: None,
        width: 1024,
        height: 1024,
        steps: 4,
        true_cfg_scale: 1.0,
        seed: Some(42),
    };
    assert!(validate_generate_params(&valid_gen).is_ok());

    assert!(
        validate_generate_params(&QwenImageGenerateParams {
            steps: 0,
            ..valid_gen.clone()
        })
        .is_err()
    );
    assert!(
        validate_generate_params(&QwenImageGenerateParams {
            steps: 500,
            ..valid_gen.clone()
        })
        .is_err()
    );
    assert!(
        validate_generate_params(&QwenImageGenerateParams {
            width: 8192,
            ..valid_gen.clone()
        })
        .is_err()
    );
    assert!(
        validate_generate_params(&QwenImageGenerateParams {
            height: 8,
            ..valid_gen.clone()
        })
        .is_err()
    );
    assert!(
        validate_generate_params(&QwenImageGenerateParams {
            true_cfg_scale: f32::NAN,
            ..valid_gen.clone()
        })
        .is_err()
    );
    assert!(
        validate_generate_params(&QwenImageGenerateParams {
            prompt: "a".repeat(MAX_PROMPT_BYTES + 1),
            ..valid_gen.clone()
        })
        .is_err()
    );
    assert!(
        validate_generate_params(&QwenImageGenerateParams {
            negative_prompt: Some("b".repeat(MAX_PROMPT_BYTES + 1)),
            ..valid_gen
        })
        .is_err()
    );

    // Reference image area bounds (safe downscale range 32^2..=1024^2)
    assert_eq!(MAX_REF_IMAGE_AREA, 1024 * 1024);
    assert_eq!(MAX_DENOISER_IMAGE_TOKENS, 32_768);
    assert!(validate_ref_image_area(16).is_err());
    assert!(validate_ref_image_area(MIN_REF_IMAGE_AREA - 1).is_err());
    assert!(validate_ref_image_area(1024 * 1024 + 1).is_err());
    assert!(validate_ref_image_area(MAX_REF_IMAGE_AREA + 1).is_err());
    assert!(validate_ref_image_area(MIN_REF_IMAGE_AREA).is_ok());
    assert!(validate_ref_image_area(512 * 512).is_ok());
    assert!(validate_ref_image_area(1024 * 1024).is_ok());
    assert!(validate_ref_image_area(MAX_REF_IMAGE_AREA).is_ok());

    // Full edit param validation
    let valid_edit = QwenImageEditParams {
        images: vec![vec![0x89, b'P', b'N', b'G']],
        prompt: "edit".to_string(),
        negative_prompt: None,
        width: Some(1024),
        height: Some(1024),
        ref_image_area: None,
        steps: 4,
        true_cfg_scale: 1.0,
        seed: Some(42),
    };
    assert!(validate_edit_params(&valid_edit).is_ok());
    assert!(
        validate_edit_params(&QwenImageEditParams {
            ref_image_area: Some(512 * 512),
            ..valid_edit.clone()
        })
        .is_ok()
    );
    assert!(
        validate_edit_params(&QwenImageEditParams {
            ref_image_area: Some(16),
            ..valid_edit.clone()
        })
        .is_err()
    );
    assert!(
        validate_edit_params(&QwenImageEditParams {
            ref_image_area: Some(MAX_REF_IMAGE_AREA + 1),
            ..valid_edit.clone()
        })
        .is_err()
    );

    assert!(
        validate_edit_params(&QwenImageEditParams {
            images: vec![],
            ..valid_edit.clone()
        })
        .is_err()
    );
    assert!(
        validate_edit_params(&QwenImageEditParams {
            images: vec![vec![1u8; 4]; 17],
            ..valid_edit.clone()
        })
        .is_err()
    );
    assert!(
        validate_edit_params(&QwenImageEditParams {
            steps: 0,
            ..valid_edit.clone()
        })
        .is_err()
    );
    assert!(
        validate_edit_params(&QwenImageEditParams {
            steps: 500,
            ..valid_edit.clone()
        })
        .is_err()
    );
    assert!(
        validate_edit_params(&QwenImageEditParams {
            width: Some(8192),
            ..valid_edit.clone()
        })
        .is_err()
    );
    assert!(
        validate_edit_params(&QwenImageEditParams {
            height: Some(8),
            ..valid_edit.clone()
        })
        .is_err()
    );
    assert!(
        validate_edit_params(&QwenImageEditParams {
            true_cfg_scale: f32::NAN,
            ..valid_edit.clone()
        })
        .is_err()
    );
    assert!(
        validate_edit_params(&QwenImageEditParams {
            prompt: "a".repeat(MAX_PROMPT_BYTES + 1),
            ..valid_edit.clone()
        })
        .is_err()
    );
    assert!(
        validate_edit_params(&QwenImageEditParams {
            negative_prompt: Some("b".repeat(MAX_PROMPT_BYTES + 1)),
            ..valid_edit
        })
        .is_err()
    );
}

#[test]
fn lora_validate_safetensors_metadata_matches_full_loader() {
    struct TempFileGuard(PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let make_safetensors = |header_json: &str, payload: &[u8]| -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + header_json.len() + payload.len());
        out.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
        out.extend_from_slice(header_json.as_bytes());
        out.extend_from_slice(payload);
        out
    };

    let write_case = |suffix: &str, bytes: &[u8]| -> TempFileGuard {
        let path = std::env::temp_dir().join(format!(
            "mlx_qwen_image_lora_meta_parity_{}_{suffix}.safetensors",
            std::process::id()
        ));
        std::fs::write(&path, bytes).expect("write synthetic safetensors");
        TempFileGuard(path)
    };

    let mut known_targets = HashMap::new();
    known_targets.insert("transformer_blocks.0.attn.to_q".to_string(), (3, 4));

    // 1. Valid LoRA with explicit F32 scalar alpha: both metadata validator and full loader agree.
    let valid_header = r#"{"transformer_blocks.0.attn.to_q.lora_down.weight":{"dtype":"F32","shape":[2,4],"data_offsets":[0,32]},"transformer_blocks.0.attn.to_q.lora_up.weight":{"dtype":"F32","shape":[3,2],"data_offsets":[32,56]},"transformer_blocks.0.attn.to_q.alpha":{"dtype":"F32","shape":[],"data_offsets":[56,60]}}"#;
    let mut valid_payload = vec![0u8; 56];
    valid_payload.extend_from_slice(&4.0_f32.to_le_bytes());
    let valid_file = write_case("valid", &make_safetensors(valid_header, &valid_payload));

    let meta_count =
        LoraCollection::validate_safetensors_metadata(&valid_file.0, 0.5, Some(&known_targets))
            .expect("metadata validator must accept valid LoRA");
    let loaded = LoraCollection::from_safetensors_validated(
        &valid_file.0,
        0.5,
        DType::Float32,
        Some(&known_targets),
    )
    .expect("full loader must accept valid LoRA");
    assert_eq!(meta_count, 1);
    assert_eq!(loaded.len(), meta_count);

    // 2. Wrong target dimensions: both reject.
    let mut wrong_targets = HashMap::new();
    wrong_targets.insert("transformer_blocks.0.attn.to_q".to_string(), (8, 4));
    assert!(
        LoraCollection::validate_safetensors_metadata(&valid_file.0, 0.5, Some(&wrong_targets))
            .is_err()
    );
    assert!(
        LoraCollection::from_safetensors_validated(
            &valid_file.0,
            0.5,
            DType::Float32,
            Some(&wrong_targets),
        )
        .is_err()
    );

    // 3. Unknown target key: both reject.
    let mut unrelated_targets = HashMap::new();
    unrelated_targets.insert("transformer_blocks.0.attn.to_k".to_string(), (3, 4));
    assert!(
        LoraCollection::validate_safetensors_metadata(&valid_file.0, 0.5, Some(&unrelated_targets))
            .is_err()
    );
    assert!(
        LoraCollection::from_safetensors_validated(
            &valid_file.0,
            0.5,
            DType::Float32,
            Some(&unrelated_targets),
        )
        .is_err()
    );

    // 4. Out-of-bounds offsets past EOF: both reject.
    let oob_file = write_case("oob", &make_safetensors(valid_header, &[0u8; 8]));
    assert!(
        LoraCollection::validate_safetensors_metadata(&oob_file.0, 1.0, Some(&known_targets))
            .is_err()
    );
    assert!(
        LoraCollection::from_safetensors_validated(
            &oob_file.0,
            1.0,
            DType::Float32,
            Some(&known_targets),
        )
        .is_err()
    );

    // 5. Overlapping spans: both reject.
    let overlap_header = r#"{"transformer_blocks.0.attn.to_q.lora_down.weight":{"dtype":"F32","shape":[2,4],"data_offsets":[0,32]},"transformer_blocks.0.attn.to_q.lora_up.weight":{"dtype":"F32","shape":[3,2],"data_offsets":[16,40]}}"#;
    let overlap_file = write_case("overlap", &make_safetensors(overlap_header, &[0u8; 64]));
    assert!(
        LoraCollection::validate_safetensors_metadata(&overlap_file.0, 1.0, Some(&known_targets))
            .is_err()
    );
    assert!(
        LoraCollection::from_safetensors_validated(
            &overlap_file.0,
            1.0,
            DType::Float32,
            Some(&known_targets),
        )
        .is_err()
    );

    // 6. Duplicate normalized key via different wrapper prefixes: both reject.
    let dup_header = r#"{"transformer.transformer_blocks.0.attn.to_q.lora_down.weight":{"dtype":"F32","shape":[2,4],"data_offsets":[0,32]},"diffusion_model.transformer_blocks.0.attn.to_q.lora_down.weight":{"dtype":"F32","shape":[2,4],"data_offsets":[32,64]},"transformer_blocks.0.attn.to_q.lora_up.weight":{"dtype":"F32","shape":[3,2],"data_offsets":[64,88]}}"#;
    let dup_file = write_case("dup", &make_safetensors(dup_header, &[0u8; 88]));
    assert!(
        LoraCollection::validate_safetensors_metadata(&dup_file.0, 1.0, Some(&known_targets))
            .is_err()
    );
    assert!(
        LoraCollection::from_safetensors_validated(
            &dup_file.0,
            1.0,
            DType::Float32,
            Some(&known_targets),
        )
        .is_err()
    );

    // 7. Non-finite scalar alpha (NaN): both reject.
    let mut nan_payload = vec![0u8; 56];
    nan_payload.extend_from_slice(&f32::NAN.to_le_bytes());
    let nan_file = write_case("nan_alpha", &make_safetensors(valid_header, &nan_payload));
    assert!(
        LoraCollection::validate_safetensors_metadata(&nan_file.0, 1.0, Some(&known_targets))
            .is_err()
    );
    assert!(
        LoraCollection::from_safetensors_validated(
            &nan_file.0,
            1.0,
            DType::Float32,
            Some(&known_targets),
        )
        .is_err()
    );
}

// ============================================================================
// 2. Real-weight component tests (guarded by local model directory)
// ============================================================================

#[test]
fn real_lightning_lora_loads_720_adapters() {
    if !Path::new(SHARED_MODEL_DIR).exists() {
        return;
    }
    let lora_path =
        Path::new(MODEL_2512_DIR).join("Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors");
    if !lora_path.is_file() {
        return;
    }

    let collection = LoraCollection::from_safetensors(&lora_path, 1.0, DType::BFloat16).unwrap();
    assert_eq!(collection.len(), 720);

    let sample = collection
        .get("transformer_blocks.0.attn.to_q")
        .expect("expected transformer_blocks.0.attn.to_q adapter");
    assert_eq!(sample.rank().unwrap(), 64);
    assert!(
        (sample.scale - 0.125).abs() < 1e-6,
        "expected scale 0.125 (alpha=8 / rank=64), got {}",
        sample.scale
    );
    assert_eq!(sample.down.dtype().unwrap(), DType::BFloat16);
    assert_eq!(sample.up.dtype().unwrap(), DType::BFloat16);

    for (name, weights) in &collection.adapters {
        assert_eq!(weights.rank().unwrap(), 64, "unexpected rank on {name}");
        assert!(
            (weights.scale - 0.125).abs() < 1e-6,
            "unexpected scale {} on {name}",
            weights.scale
        );
    }

    drop(collection);
    synchronize_and_clear_cache();
}

#[test]
fn real_vae_diffusers_and_comfyui_match_and_roundtrip() {
    let shared = Path::new(SHARED_MODEL_DIR);
    if !shared.exists() {
        return;
    }
    let vae_dir = shared.join("vae");
    let diffusers_path = vae_dir.join("diffusion_pytorch_model.safetensors");
    let comfy_path = vae_dir.join("qwen_image_vae.safetensors");
    if !diffusers_path.is_file() || !comfy_path.is_file() {
        return;
    }

    let config_path = vae_dir.join("config.json");
    let config = if config_path.is_file() {
        QwenImageVaeConfig::from_json_file(&config_path).unwrap()
    } else {
        QwenImageVaeConfig::default()
    };

    let vae_diffusers =
        AutoencoderKLQwenImage::from_safetensors(&diffusers_path, config.clone()).unwrap();
    let vae_comfy = AutoencoderKLQwenImage::from_safetensors(&comfy_path, config).unwrap();

    // Synthetic 128x128 RGB test pattern in [-1.0, 1.0].
    let (h, w) = (128usize, 128usize);
    let mut img_data = vec![0.0f32; h * w * 3];
    for y in 0..h {
        let fy = (y as f32) / ((h - 1) as f32) * 2.0 - 1.0;
        for x in 0..w {
            let fx = (x as f32) / ((w - 1) as f32) * 2.0 - 1.0;
            let base = (y * w + x) * 3;
            img_data[base] = (fx * 2.0).sin() * 0.8;
            img_data[base + 1] = (fy * 2.0).cos() * 0.8;
            img_data[base + 2] = (fx * fy) * 0.7;
        }
    }
    let img = MxArray::from_float32(&img_data, &[1, h as i64, w as i64, 3]).unwrap();

    let lat_diffusers = vae_diffusers.encode(&img).unwrap();
    let lat_comfy = vae_comfy.encode(&img).unwrap();
    assert_eq!(lat_diffusers.shape().unwrap().as_ref(), &[1, 16, 16, 16]);
    assert_eq!(lat_comfy.shape().unwrap().as_ref(), &[1, 16, 16, 16]);

    let vals_d = lat_diffusers.to_float32_vec().unwrap();
    let vals_c = lat_comfy.to_float32_vec().unwrap();
    assert_eq!(vals_d.len(), vals_c.len());

    let mut max_diff = 0.0_f32;
    for (&a, &b) in vals_d.iter().zip(vals_c.iter()) {
        assert!(a.is_finite() && b.is_finite(), "non-finite latent value");
        max_diff = max_diff.max((a - b).abs());
    }
    assert!(
        max_diff < 1e-3,
        "Diffusers vs ComfyUI VAE latent mismatch: max_diff={max_diff}"
    );

    // Decode back to 128x128x3 and verify finite pixels in [-1, 1].
    let recon = vae_diffusers.decode(&lat_diffusers).unwrap();
    assert_eq!(recon.shape().unwrap().as_ref(), &[1, h as i64, w as i64, 3]);
    let recon_vals = recon
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    assert_eq!(recon_vals.len(), img_data.len());

    let mut sum_abs_err = 0.0_f64;
    for (&orig, &rec) in img_data.iter().zip(recon_vals.iter()) {
        assert!(
            rec.is_finite() && (-1.0001..=1.0001).contains(&rec),
            "decoded pixel out of [-1, 1]: {rec}"
        );
        sum_abs_err += (f64::from(orig) - f64::from(rec)).abs();
    }
    let mae = sum_abs_err / (img_data.len() as f64);
    assert!(
        mae < 0.25,
        "VAE 128x128 roundtrip MAE unexpectedly large: {mae:.4}"
    );

    drop(vae_diffusers);
    drop(vae_comfy);
    synchronize_and_clear_cache();
}

#[test]
fn real_qwen2_5_vl_q6k_and_mmproj_encode_text_and_image() {
    let shared = Path::new(SHARED_MODEL_DIR);
    if !shared.exists() {
        return;
    }
    let text_encoder_path = shared
        .join("text_encoder")
        .join("Qwen2.5-VL-7B-Instruct-Q6_K.gguf");
    let mmproj_path = shared.join("text_encoder").join("mmproj-BF16.gguf");
    let processor_dir = shared.join("processor");
    if !text_encoder_path.is_file() || !mmproj_path.is_file() || !processor_dir.is_dir() {
        return;
    }

    let tokenizer = load_hf_tokenizer_from_dir(&processor_dir).unwrap();

    // Sanity-check template prefix drop lengths against the real tokenizer.
    let t2i_prefix = T2I_PROMPT_TEMPLATE.split("{}").next().unwrap();
    assert_eq!(
        tokenizer.encode(t2i_prefix, false).unwrap().get_ids().len(),
        T2I_DROP_PREFIX
    );
    let edit_prefix = EDIT_PROMPT_TEMPLATE.split("{}").next().unwrap();
    assert_eq!(
        tokenizer
            .encode(edit_prefix, false)
            .unwrap()
            .get_ids()
            .len(),
        EDIT_DROP_PREFIX
    );

    let encoder =
        Qwen2_5VlEncoder::from_gguf(&text_encoder_path, Some(mmproj_path.as_path())).unwrap();
    assert!(encoder.has_vision());

    // 1. Text-only encoding with 34-token prefix drop.
    let t2i_formatted = T2I_PROMPT_TEMPLATE.replacen(
        "{}",
        "A red ceramic coffee mug on a wooden table in warm morning sunlight",
        1,
    );
    let t2i_ids = tokenizer
        .encode(t2i_formatted.as_str(), false)
        .unwrap()
        .get_ids()
        .to_vec();
    let expected_t2i_len = (t2i_ids.len() - T2I_DROP_PREFIX) as i64;
    let text_embeds = encoder.encode_text(&t2i_ids, T2I_DROP_PREFIX).unwrap();
    assert_eq!(
        text_embeds.shape().unwrap().as_ref(),
        &[1, expected_t2i_len, 3584]
    );
    assert_eq!(text_embeds.dtype().unwrap(), DType::BFloat16);

    let text_vals = text_embeds
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    let mut text_max_abs = 0.0_f32;
    for &v in &text_vals {
        assert!(v.is_finite(), "NaN/Inf in Qwen2.5-VL text embeddings");
        text_max_abs = text_max_abs.max(v.abs());
    }
    assert!(
        text_max_abs > 1e-3,
        "Qwen2.5-VL text embeddings unexpectedly near zero: max_abs={text_max_abs}"
    );

    // 2. Multimodal encoding with a 256x256 synthetic RGB image + 64-token prefix drop.
    let mut synth = RgbImage::new(256, 256);
    for (x, y, px) in synth.enumerate_pixels_mut() {
        *px = Rgb([x as u8, y as u8, ((x ^ y) & 0xFF) as u8]);
    }
    let dyn_img = DynamicImage::ImageRgb8(synth);
    let processed_meta =
        preprocess_condition_image(&dyn_img, &encoder.config().vision_config).unwrap();

    let edit_user =
        "Picture 1: <|vision_start|><|image_pad|><|vision_end|>Change the mug color to cobalt blue";
    let edit_formatted = EDIT_PROMPT_TEMPLATE.replacen("{}", edit_user, 1);
    let edit_ids = tokenizer
        .encode(edit_formatted.as_str(), false)
        .unwrap()
        .get_ids()
        .to_vec();
    let expected_edit_len =
        (edit_ids.len() - 1 + processed_meta.num_merged_tokens - EDIT_DROP_PREFIX) as i64;

    let mm_embeds = encoder
        .encode_multimodal(&edit_ids, &[dyn_img], EDIT_DROP_PREFIX)
        .unwrap();
    assert_eq!(
        mm_embeds.shape().unwrap().as_ref(),
        &[1, expected_edit_len, 3584]
    );
    assert_eq!(mm_embeds.dtype().unwrap(), DType::BFloat16);

    let mm_vals = mm_embeds
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    let mut mm_max_abs = 0.0_f32;
    for &v in &mm_vals {
        assert!(v.is_finite(), "NaN/Inf in Qwen2.5-VL multimodal embeddings");
        mm_max_abs = mm_max_abs.max(v.abs());
    }
    assert!(
        mm_max_abs > 1e-3,
        "Qwen2.5-VL multimodal embeddings unexpectedly near zero: max_abs={mm_max_abs}"
    );

    drop(encoder);
    synchronize_and_clear_cache();
}

#[test]
fn real_gguf_headers_detect_zero_cond_t() {
    if !Path::new(SHARED_MODEL_DIR).exists() {
        return;
    }
    let path_2512 = Path::new(MODEL_2512_DIR).join("qwen-image-2512-Q6_K.gguf");
    let path_2511 = Path::new(MODEL_EDIT_2511_DIR).join("qwen-image-edit-2511-Q6_K.gguf");
    if !path_2512.is_file() || !path_2511.is_file() {
        return;
    }

    let gguf_2512 = parse_gguf(&path_2512).unwrap();
    assert!(gguf_2512.tensor_count > 0);
    assert!(
        !gguf_2512.has_tensor("__index_timestep_zero__"),
        "Qwen-Image-2512 should NOT contain __index_timestep_zero__"
    );

    let gguf_2511 = parse_gguf(&path_2511).unwrap();
    assert!(gguf_2511.tensor_count > 0);
    assert!(
        gguf_2511.has_tensor("__index_timestep_zero__"),
        "Qwen-Image-Edit-2511 MUST contain __index_timestep_zero__"
    );
}

// ============================================================================
// 3. Full E2E image generation & editing tests (#[ignore])
// ============================================================================

#[test]
#[ignore = "Runs full 20B Qwen-Image-2512 Q6_K + 4-step Lightning E2E generation"]
fn e2e_qwen_image_2512_q6k_lightning_4steps() {
    let shared = Path::new(SHARED_MODEL_DIR);
    let model_dir = Path::new(MODEL_2512_DIR);
    let transformer_path = model_dir.join("qwen-image-2512-Q6_K.gguf");
    let lora_path = model_dir.join("Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors");
    let text_encoder_path = shared
        .join("text_encoder")
        .join("Qwen2.5-VL-7B-Instruct-Q6_K.gguf");
    let vae_path = shared
        .join("vae")
        .join("diffusion_pytorch_model.safetensors");
    let tokenizer_dir = shared.join("processor");

    if !shared.exists()
        || !transformer_path.is_file()
        || !lora_path.is_file()
        || !text_encoder_path.is_file()
        || !vae_path.is_file()
        || !tokenizer_dir.is_dir()
    {
        eprintln!(
            "skipping e2e_qwen_image_2512_q6k_lightning_4steps: required model files missing under {}",
            shared.display()
        );
        return;
    }

    let mut pipeline = QwenImagePipeline::load(QwenImagePipelineConfig {
        transformer_path,
        text_encoder_path,
        mmproj_path: None,
        vae_path,
        tokenizer_dir,
        lora_path: Some(lora_path),
        lora_strength: 1.0,
        lightning: true,
        offload: true,
        transformer_config_path: None,
        vae_config_path: None,
        scheduler_config_path: None,
    })
    .unwrap();

    assert!(!pipeline.is_edit_model());
    assert!(pipeline.has_lora());
    assert!(pipeline.is_lightning());

    let output = pipeline
        .generate(QwenImageGenerateParams {
            prompt: "A red ceramic coffee mug on a wooden table in warm morning sunlight, photorealistic".to_string(),
            negative_prompt: None,
            width: 512,
            height: 512,
            steps: 4,
            true_cfg_scale: 1.0,
            seed: Some(42),
        })
        .unwrap();

    assert_eq!(output.width, 512);
    assert_eq!(output.height, 512);
    assert_eq!(output.seed, 42);
    assert_eq!(output.steps, 4);
    assert!(
        output.png.len() > 8 && output.png[..8] == PNG_MAGIC,
        "output bytes do not start with a valid PNG header"
    );

    let out_dir = workspace_target_output_dir();
    std::fs::create_dir_all(&out_dir).unwrap();
    let out_path = out_dir.join("t2i_2512_4step.png");
    std::fs::write(&out_path, &output.png).unwrap();

    let decoded = image::load_from_memory(&output.png).unwrap();
    assert_eq!(decoded.dimensions(), (512, 512));
    let stddev = pixel_stddev(&decoded.to_rgb8());
    assert!(
        stddev > 1.0,
        "generated T2I image has near-constant pixel variance (stddev={stddev:.3})"
    );

    eprintln!(
        "[e2e_qwen_image_2512_q6k_lightning_4steps] saved {} ({} bytes, stddev={:.2}) | encode={:.1}ms denoise={:.1}ms decode={:.1}ms",
        out_path.display(),
        output.png.len(),
        stddev,
        output.encode_ms,
        output.denoise_ms,
        output.decode_ms,
    );

    drop(pipeline);
    synchronize_and_clear_cache();
}

#[test]
#[ignore = "Runs full 20B Qwen-Image-Edit-2511 Q6_K + 4-step Lightning E2E image editing"]
fn e2e_qwen_image_edit_2511_q6k_lightning_4steps() {
    let shared = Path::new(SHARED_MODEL_DIR);
    let model_dir = Path::new(MODEL_EDIT_2511_DIR);
    let transformer_path = model_dir.join("qwen-image-edit-2511-Q6_K.gguf");
    let lora_path = model_dir.join("Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors");
    let text_encoder_path = shared
        .join("text_encoder")
        .join("Qwen2.5-VL-7B-Instruct-Q6_K.gguf");
    let mmproj_path = shared.join("text_encoder").join("mmproj-BF16.gguf");
    let vae_path = shared
        .join("vae")
        .join("diffusion_pytorch_model.safetensors");
    let tokenizer_dir = shared.join("processor");

    if !shared.exists()
        || !transformer_path.is_file()
        || !lora_path.is_file()
        || !text_encoder_path.is_file()
        || !mmproj_path.is_file()
        || !vae_path.is_file()
        || !tokenizer_dir.is_dir()
    {
        eprintln!(
            "skipping e2e_qwen_image_edit_2511_q6k_lightning_4steps: required model files missing under {}",
            shared.display()
        );
        return;
    }

    let out_dir = workspace_target_output_dir();
    std::fs::create_dir_all(&out_dir).unwrap();
    let ref_path = out_dir.join("t2i_2512_4step.png");
    let ref_png = if ref_path.is_file() {
        std::fs::read(&ref_path).unwrap()
    } else {
        build_synthetic_mug_png(512, 512)
    };

    let mut pipeline = QwenImagePipeline::load(QwenImagePipelineConfig {
        transformer_path,
        text_encoder_path,
        mmproj_path: Some(mmproj_path),
        vae_path,
        tokenizer_dir,
        lora_path: Some(lora_path),
        lora_strength: 1.0,
        lightning: true,
        offload: true,
        transformer_config_path: None,
        vae_config_path: None,
        scheduler_config_path: None,
    })
    .unwrap();

    assert!(pipeline.is_edit_model());
    assert!(pipeline.has_lora());
    assert!(pipeline.is_lightning());

    let output = pipeline
        .edit(QwenImageEditParams {
            images: vec![ref_png],
            prompt: "Change the mug color from red to bright cobalt blue while keeping the wooden table and warm morning sunlight".to_string(),
            negative_prompt: None,
            width: Some(512),
            height: Some(512),
            ref_image_area: None,
            steps: 4,
            true_cfg_scale: 1.0,
            seed: Some(42),
        })
        .unwrap();

    assert_eq!(output.width, 512);
    assert_eq!(output.height, 512);
    assert_eq!(output.seed, 42);
    assert_eq!(output.steps, 4);
    assert!(
        output.png.len() > 8 && output.png[..8] == PNG_MAGIC,
        "edited output bytes do not start with a valid PNG header"
    );

    let out_path = out_dir.join("edit_2511_4step.png");
    std::fs::write(&out_path, &output.png).unwrap();

    let decoded = image::load_from_memory(&output.png).unwrap();
    assert_eq!(decoded.dimensions(), (512, 512));
    let stddev = pixel_stddev(&decoded.to_rgb8());
    assert!(
        stddev > 1.0,
        "edited image has near-constant pixel variance (stddev={stddev:.3})"
    );

    eprintln!(
        "[e2e_qwen_image_edit_2511_q6k_lightning_4steps] saved {} ({} bytes, stddev={:.2}) | encode={:.1}ms denoise={:.1}ms decode={:.1}ms",
        out_path.display(),
        output.png.len(),
        stddev,
        output.encode_ms,
        output.denoise_ms,
        output.decode_ms,
    );

    drop(pipeline);
    synchronize_and_clear_cache();
}
