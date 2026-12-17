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
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use image::{DynamicImage, GenericImageView, ImageFormat, Rgb, RgbImage};
use mlx_core::array::{DType, MxArray, synchronize_and_clear_cache};
use mlx_core::models::qwen_image::{
    AutoencoderKLQwenImage, CANCELLED_MESSAGE, CONDITION_IMAGE_AREA, EDIT_DROP_PREFIX,
    EDIT_PROMPT_TEMPLATE, FlowMatchEulerDiscreteScheduler, FlowMatchSchedulerConfig,
    LoraCollection, LoraLinear, LoraWeights, MAX_DENOISER_IMAGE_TOKENS, MAX_EDIT_IMAGES,
    MAX_IMAGE_DIM, MAX_INFERENCE_STEPS, MAX_PROMPT_BYTES, MAX_REF_IMAGE_AREA, MIN_IMAGE_DIM,
    MIN_REF_IMAGE_AREA, QwenEmbedRope, QwenImageEditParams, QwenImageGenerateParams,
    QwenImagePipeline, QwenImagePipelineConfig, QwenImageRun, QwenImageStepEvent,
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

fn shared_model_dir() -> PathBuf {
    std::env::var_os("MLX_QWEN_IMAGE_SHARED_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(SHARED_MODEL_DIR))
}

fn model_2512_dir() -> PathBuf {
    std::env::var_os("MLX_QWEN_IMAGE_2512_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(MODEL_2512_DIR))
}

fn model_edit_2511_dir() -> PathBuf {
    std::env::var_os("MLX_QWEN_IMAGE_EDIT_2511_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(MODEL_EDIT_2511_DIR))
}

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
    if !shared_model_dir().exists() {
        return;
    }
    let lora_path = model_2512_dir().join("Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors");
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
    let shared = shared_model_dir();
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
    let shared = shared_model_dir();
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
    if !shared_model_dir().exists() {
        return;
    }
    let path_2512 = model_2512_dir().join("qwen-image-2512-Q6_K.gguf");
    let path_2511 = model_edit_2511_dir().join("qwen-image-edit-2511-Q6_K.gguf");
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
    let shared = shared_model_dir();
    let model_dir = model_2512_dir();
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
#[ignore = "Runs full 20B Qwen-Image-2512 Q6_K + 4-step Lightning E2E generation three times"]
fn e2e_qwen_image_2512_reports_steps_and_stops() {
    let shared = shared_model_dir();
    let model_dir = model_2512_dir();
    let transformer_path = model_dir.join("qwen-image-2512-Q6_K.gguf");
    if !shared.exists() || !transformer_path.is_file() {
        eprintln!(
            "skipping e2e_qwen_image_2512_reports_steps_and_stops: required model files missing under {}",
            shared.display()
        );
        return;
    }
    let mut pipeline = QwenImagePipeline::load(QwenImagePipelineConfig {
        transformer_path,
        text_encoder_path: shared
            .join("text_encoder")
            .join("Qwen2.5-VL-7B-Instruct-Q6_K.gguf"),
        mmproj_path: None,
        vae_path: shared
            .join("vae")
            .join("diffusion_pytorch_model.safetensors"),
        tokenizer_dir: shared.join("processor"),
        lora_path: Some(model_dir.join("Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors")),
        lora_strength: 1.0,
        lightning: true,
        offload: false,
        transformer_config_path: None,
        vae_config_path: None,
        scheduler_config_path: None,
    })
    .unwrap();
    let params = || QwenImageGenerateParams {
        prompt: "A red ceramic coffee mug on a wooden table".to_string(),
        negative_prompt: None,
        width: 768,
        height: 512,
        steps: 4,
        true_cfg_scale: 1.0,
        seed: Some(7),
    };
    let plain = pipeline.generate(params()).unwrap();

    let events = Arc::new(Mutex::new(Vec::<QwenImageStepEvent>::new()));
    let heard = Arc::clone(&events);
    let mut run = QwenImageRun::new(
        Arc::default(),
        Some(Box::new(move |event| heard.lock().unwrap().push(event))),
    );
    let watched = pipeline.generate_with(params(), &mut run).unwrap();
    assert_eq!(
        watched.png, plain.png,
        "watching a run must not change its picture"
    );
    let thumbnail = image::load_from_memory(&watched.thumbnail).unwrap();
    assert_eq!(thumbnail.dimensions(), (768, 512));

    let events = events.lock().unwrap();
    let steps: Vec<(u32, u32)> = events.iter().map(|e| (e.step, e.total)).collect();
    assert_eq!(steps, [(0, 4), (1, 4), (2, 4), (3, 4), (4, 4)]);
    assert!(events[0].preview.is_none());
    for event in &events[1..4] {
        let preview = event.preview.as_ref().unwrap();
        assert_eq!((preview.width, preview.height), (384, 256));
        let decoded = image::load_from_memory(&preview.jpeg).unwrap();
        assert_eq!(decoded.dimensions(), (384, 256));
        assert!(pixel_stddev(&decoded.to_rgb8()) > 1.0);
    }

    let flag = Arc::new(AtomicBool::new(false));
    let last = Arc::new(Mutex::new(0));
    let (stop, seen) = (Arc::clone(&flag), Arc::clone(&last));
    let mut run = QwenImageRun::new(
        Arc::clone(&flag),
        Some(Box::new(move |event| {
            *seen.lock().unwrap() = event.step;
            if event.step == 1 {
                stop.store(true, Ordering::Release);
            }
        })),
    );
    let error = pipeline.generate_with(params(), &mut run).err().unwrap();
    assert_eq!(error.reason.as_str(), CANCELLED_MESSAGE);
    assert_eq!(*last.lock().unwrap(), 1);

    let after = pipeline.generate(params()).unwrap();
    assert_eq!(
        after.png, plain.png,
        "a stopped run must not change the next one"
    );

    drop(pipeline);
    synchronize_and_clear_cache();
}

#[test]
#[ignore = "Runs full 20B Qwen-Image-Edit-2511 Q6_K + 4-step Lightning E2E image editing"]
fn e2e_qwen_image_edit_2511_q6k_lightning_4steps() {
    let shared = shared_model_dir();
    let model_dir = model_edit_2511_dir();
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

#[test]
#[ignore = "Benchmarks real Unsloth Q6_K Qwen-Image-2512 and Edit-2511 pipelines on Metal"]
fn bench_qwen_image_metal_profile() {
    use std::time::Instant;

    let shared = shared_model_dir();
    let dir_2512 = model_2512_dir();
    let dir_2511 = model_edit_2511_dir();
    let out_dir = std::env::var_os("MLX_QWEN_IMAGE_BENCH_OUT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(workspace_target_output_dir);
    std::fs::create_dir_all(&out_dir).unwrap();

    let text_encoder_path = shared
        .join("text_encoder")
        .join("Qwen2.5-VL-7B-Instruct-Q6_K.gguf");
    let mmproj_path = shared.join("text_encoder").join("mmproj-BF16.gguf");
    let vae_path = shared
        .join("vae")
        .join("diffusion_pytorch_model.safetensors");
    let tokenizer_dir = shared.join("processor");

    // --- 1. Qwen-Image-2512 Q6_K + Lightning 4-step (resident, offload=false) ---
    {
        let t_load = Instant::now();
        let mut pipe = QwenImagePipeline::load(QwenImagePipelineConfig {
            transformer_path: dir_2512.join("qwen-image-2512-Q6_K.gguf"),
            text_encoder_path: text_encoder_path.clone(),
            mmproj_path: None,
            vae_path: vae_path.clone(),
            tokenizer_dir: tokenizer_dir.clone(),
            lora_path: Some(
                dir_2512.join("Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors"),
            ),
            lora_strength: 1.0,
            lightning: true,
            offload: false,
            transformer_config_path: None,
            vae_config_path: None,
            scheduler_config_path: None,
        })
        .unwrap();
        let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
        eprintln!("[BENCH][2512-Q6_K] load={load_ms:.1}ms");

        let prompt =
            "A red ceramic coffee mug on a wooden table in warm morning sunlight, photorealistic";
        // Warmup 512x512
        let w = pipe
            .generate(QwenImageGenerateParams {
                prompt: prompt.to_string(),
                negative_prompt: None,
                width: 512,
                height: 512,
                steps: 4,
                true_cfg_scale: 1.0,
                seed: Some(42),
            })
            .unwrap();
        eprintln!(
            "[BENCH][2512-Q6_K][512x512 warmup] encode={:.1}ms denoise={:.1}ms ({:.1}ms/step) decode={:.1}ms total={:.1}ms",
            w.encode_ms,
            w.denoise_ms,
            w.denoise_ms / 4.0,
            w.decode_ms,
            w.encode_ms + w.denoise_ms + w.decode_ms,
        );

        let mut img_512_png = Vec::new();
        let mut img_1024_png = Vec::new();
        for (label, width, height) in [
            ("512x512", 512u32, 512u32),
            ("1024x1024", 1024u32, 1024u32),
            ("1328x1328", 1328u32, 1328u32),
        ] {
            let t0 = Instant::now();
            let out = pipe
                .generate(QwenImageGenerateParams {
                    prompt: prompt.to_string(),
                    negative_prompt: None,
                    width,
                    height,
                    steps: 4,
                    true_cfg_scale: 1.0,
                    seed: Some(42),
                })
                .unwrap();
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            let decoded = image::load_from_memory(&out.png).unwrap().to_rgb8();
            let stddev = pixel_stddev(&decoded);
            let out_path = out_dir.join(format!("t2i_2512_{label}.png"));
            std::fs::write(&out_path, &out.png).unwrap();
            if width == 512 {
                img_512_png = out.png.clone();
            } else if width == 1024 {
                img_1024_png = out.png.clone();
            }
            eprintln!(
                "[BENCH][2512-Q6_K][{label}] encode={:.1}ms denoise={:.1}ms ({:.1}ms/step) decode={:.1}ms wall={:.1}ms stddev={:.2}",
                out.encode_ms,
                out.denoise_ms,
                out.denoise_ms / 4.0,
                out.decode_ms,
                wall_ms,
                stddev,
            );
        }

        // Also measure 1 step of CFG=4.0 (2x DiT pass) at 1024x1024? Skip if not needed; drop pipe before Edit.
        drop(pipe);
        synchronize_and_clear_cache();

        // --- 2. Qwen-Image-Edit-2511 Q6_K + Lightning 4-step (resident, offload=false) ---
        let t_load = Instant::now();
        let mut edit_pipe = QwenImagePipeline::load(QwenImagePipelineConfig {
            transformer_path: dir_2511.join("qwen-image-edit-2511-Q6_K.gguf"),
            text_encoder_path,
            mmproj_path: Some(mmproj_path),
            vae_path,
            tokenizer_dir,
            lora_path: Some(
                dir_2511.join("Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"),
            ),
            lora_strength: 1.0,
            lightning: true,
            offload: false,
            transformer_config_path: None,
            vae_config_path: None,
            scheduler_config_path: None,
        })
        .unwrap();
        let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
        eprintln!("[BENCH][Edit-2511-Q6_K] load={load_ms:.1}ms");

        let edit_prompt = "Change the mug color from red to bright cobalt blue while keeping the wooden table and warm morning sunlight";
        // Warmup 512x512
        let w = edit_pipe
            .edit(QwenImageEditParams {
                images: vec![img_512_png.clone()],
                prompt: edit_prompt.to_string(),
                negative_prompt: None,
                width: Some(512),
                height: Some(512),
                ref_image_area: None,
                steps: 4,
                true_cfg_scale: 1.0,
                seed: Some(42),
            })
            .unwrap();
        eprintln!(
            "[BENCH][Edit-2511-Q6_K][512x512 warmup] encode={:.1}ms denoise={:.1}ms ({:.1}ms/step) decode={:.1}ms",
            w.encode_ms,
            w.denoise_ms,
            w.denoise_ms / 4.0,
            w.decode_ms,
        );

        for (label, width, height, ref_png) in [
            ("512x512", 512u32, 512u32, &img_512_png),
            ("1024x1024", 1024u32, 1024u32, &img_1024_png),
        ] {
            let t0 = Instant::now();
            let out = edit_pipe
                .edit(QwenImageEditParams {
                    images: vec![ref_png.clone()],
                    prompt: edit_prompt.to_string(),
                    negative_prompt: None,
                    width: Some(width),
                    height: Some(height),
                    ref_image_area: None,
                    steps: 4,
                    true_cfg_scale: 1.0,
                    seed: Some(42),
                })
                .unwrap();
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            let decoded = image::load_from_memory(&out.png).unwrap().to_rgb8();
            let stddev = pixel_stddev(&decoded);
            let out_path = out_dir.join(format!("edit_2511_{label}.png"));
            std::fs::write(&out_path, &out.png).unwrap();
            eprintln!(
                "[BENCH][Edit-2511-Q6_K][{label}] encode={:.1}ms denoise={:.1}ms ({:.1}ms/step) decode={:.1}ms wall={:.1}ms stddev={:.2}",
                out.encode_ms,
                out.denoise_ms,
                out.denoise_ms / 4.0,
                out.decode_ms,
                wall_ms,
                stddev,
            );
        }

        drop(edit_pipe);
        synchronize_and_clear_cache();
    }
}

#[test]
fn metal_fused_qwen_image_kernels_match_reference() {
    if !unsafe { mlx_sys::mlx_metal_is_available() } {
        return;
    }

    use mlx_core::nn::{Activations, RMSNorm};
    use mlx_core::vision::rope_vision::apply_rotary_pos_emb_vision_precomputed;

    fn max_abs_diff(a: &MxArray, b: &MxArray) -> f32 {
        assert_eq!(a.shape().unwrap().as_ref(), b.shape().unwrap().as_ref());
        assert_eq!(a.dtype().unwrap(), b.dtype().unwrap());
        let va = a.astype(DType::Float32).unwrap().to_float32_vec().unwrap();
        let vb = b.astype(DType::Float32).unwrap().to_float32_vec().unwrap();
        assert_eq!(va.len(), vb.len());
        va.iter()
            .zip(vb.iter())
            .map(|(x, y)| {
                assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
                (x - y).abs()
            })
            .fold(0.0f32, f32::max)
    }

    // 1. mlx_qwen_image_ln_mod (plain + zero_cond_t split)
    {
        let (b, s, c) = (1i64, 64i64, 3072i64);
        let target_len = 37i64;
        let eps = 1e-6_f32;
        let x = MxArray::random_normal_seeded(&[b, s, c], 0.0, 1.0, Some(DType::BFloat16), 101)
            .unwrap();
        let st = MxArray::random_normal_seeded(&[1, 1, c], 1.0, 0.2, Some(DType::BFloat16), 102)
            .unwrap();
        let sht = MxArray::random_normal_seeded(&[1, 1, c], 0.0, 0.2, Some(DType::BFloat16), 103)
            .unwrap();
        let s0 = MxArray::random_normal_seeded(&[1, 1, c], 1.0, 0.2, Some(DType::BFloat16), 104)
            .unwrap();
        let sh0 = MxArray::random_normal_seeded(&[1, 1, c], 0.0, 0.2, Some(DType::BFloat16), 105)
            .unwrap();

        let ref_ln = layer_norm_no_affine(&x, eps).unwrap();

        // Plain (no zero_cond_t)
        let ref_plain = ref_ln.mul(&st).unwrap().add(&sht).unwrap();
        let got_plain = unsafe {
            let ptr = mlx_sys::mlx_qwen_image_ln_mod(
                x.as_raw_ptr(),
                st.as_raw_ptr(),
                sht.as_raw_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                eps,
                false,
            );
            assert!(!ptr.is_null(), "mlx_qwen_image_ln_mod plain returned null");
            MxArray::from_handle(ptr, "ln_mod_plain").unwrap()
        };
        let d_plain = max_abs_diff(&ref_plain, &got_plain);
        assert!(
            d_plain < 0.05,
            "mlx_qwen_image_ln_mod plain mismatch: max_abs_diff={d_plain}"
        );

        // zero_cond_t split
        let ref_a = ref_ln
            .slice_axis(1, 0, target_len)
            .unwrap()
            .mul(&st)
            .unwrap()
            .add(&sht)
            .unwrap();
        let ref_b = ref_ln
            .slice_axis(1, target_len, s)
            .unwrap()
            .mul(&s0)
            .unwrap()
            .add(&sh0)
            .unwrap();
        let ref_zc = MxArray::concatenate(&ref_a, &ref_b, 1).unwrap();
        let got_zc = unsafe {
            let ptr = mlx_sys::mlx_qwen_image_ln_mod(
                x.as_raw_ptr(),
                st.as_raw_ptr(),
                sht.as_raw_ptr(),
                s0.as_raw_ptr(),
                sh0.as_raw_ptr(),
                target_len,
                eps,
                false,
            );
            assert!(
                !ptr.is_null(),
                "mlx_qwen_image_ln_mod zero_cond_t returned null"
            );
            MxArray::from_handle(ptr, "ln_mod_zc").unwrap()
        };
        let d_zc = max_abs_diff(&ref_zc, &got_zc);
        assert!(
            d_zc < 0.05,
            "mlx_qwen_image_ln_mod zero_cond_t mismatch: max_abs_diff={d_zc}"
        );
    }

    // 2. mlx_qwen_image_gated_add_ln_mod (plain + zero_cond_t + emit_norm = false + optional bias)
    {
        let (b, s, c) = (1i64, 64i64, 3072i64);
        let target_len = 37i64;
        let eps = 1e-6_f32;
        let x = MxArray::random_normal_seeded(&[b, s, c], 0.0, 1.0, Some(DType::BFloat16), 201)
            .unwrap();
        let delta = MxArray::random_normal_seeded(&[b, s, c], 0.0, 0.5, Some(DType::BFloat16), 202)
            .unwrap();
        let bias =
            MxArray::random_normal_seeded(&[c], 0.0, 0.25, Some(DType::BFloat16), 203).unwrap();
        let gt = MxArray::random_normal_seeded(&[1, 1, c], 0.5, 0.2, Some(DType::BFloat16), 204)
            .unwrap();
        let g0 = MxArray::random_normal_seeded(&[1, 1, c], 0.5, 0.2, Some(DType::BFloat16), 205)
            .unwrap();
        let st = MxArray::random_normal_seeded(&[1, 1, c], 1.0, 0.2, Some(DType::BFloat16), 206)
            .unwrap();
        let sht = MxArray::random_normal_seeded(&[1, 1, c], 0.0, 0.2, Some(DType::BFloat16), 207)
            .unwrap();
        let s0 = MxArray::random_normal_seeded(&[1, 1, c], 1.0, 0.2, Some(DType::BFloat16), 208)
            .unwrap();
        let sh0 = MxArray::random_normal_seeded(&[1, 1, c], 0.0, 0.2, Some(DType::BFloat16), 209)
            .unwrap();

        // 2a. Plain (no bias, no zero_cond_t, emit_norm = true)
        let ref_h_plain = x.add(&delta.mul(&gt).unwrap()).unwrap();
        let ref_m_plain = layer_norm_no_affine(&ref_h_plain, eps)
            .unwrap()
            .mul(&st)
            .unwrap()
            .add(&sht)
            .unwrap();
        let (got_h_plain, got_m_plain) = unsafe {
            let mut h_ptr = std::ptr::null_mut();
            let mut m_ptr = std::ptr::null_mut();
            assert!(mlx_sys::mlx_qwen_image_gated_add_ln_mod(
                x.as_raw_ptr(),
                delta.as_raw_ptr(),
                std::ptr::null(),
                gt.as_raw_ptr(),
                std::ptr::null(),
                st.as_raw_ptr(),
                sht.as_raw_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                eps,
                false,
                &mut h_ptr,
                &mut m_ptr,
            ));
            (
                MxArray::from_handle(h_ptr, "gated_h_plain").unwrap(),
                MxArray::from_handle(m_ptr, "gated_m_plain").unwrap(),
            )
        };
        let dh_plain = max_abs_diff(&ref_h_plain, &got_h_plain);
        let dm_plain = max_abs_diff(&ref_m_plain, &got_m_plain);
        assert!(
            dh_plain < 0.05 && dm_plain < 0.08,
            "gated_add_ln_mod plain mismatch: h={dh_plain}, m={dm_plain}"
        );

        // 2b. zero_cond_t + optional bias + emit_norm = true
        let dv = delta.add(&bias).unwrap();
        let ga = dv.slice_axis(1, 0, target_len).unwrap().mul(&gt).unwrap();
        let gb = dv.slice_axis(1, target_len, s).unwrap().mul(&g0).unwrap();
        let ref_h_zc = x.add(&MxArray::concatenate(&ga, &gb, 1).unwrap()).unwrap();
        let ref_h_zc_ln = layer_norm_no_affine(&ref_h_zc, eps).unwrap();
        let ref_ma = ref_h_zc_ln
            .slice_axis(1, 0, target_len)
            .unwrap()
            .mul(&st)
            .unwrap()
            .add(&sht)
            .unwrap();
        let ref_mb = ref_h_zc_ln
            .slice_axis(1, target_len, s)
            .unwrap()
            .mul(&s0)
            .unwrap()
            .add(&sh0)
            .unwrap();
        let ref_m_zc = MxArray::concatenate(&ref_ma, &ref_mb, 1).unwrap();
        let (got_h_zc, got_m_zc) = unsafe {
            let mut h_ptr = std::ptr::null_mut();
            let mut m_ptr = std::ptr::null_mut();
            assert!(mlx_sys::mlx_qwen_image_gated_add_ln_mod(
                x.as_raw_ptr(),
                delta.as_raw_ptr(),
                bias.as_raw_ptr(),
                gt.as_raw_ptr(),
                g0.as_raw_ptr(),
                st.as_raw_ptr(),
                sht.as_raw_ptr(),
                s0.as_raw_ptr(),
                sh0.as_raw_ptr(),
                target_len,
                eps,
                false,
                &mut h_ptr,
                &mut m_ptr,
            ));
            (
                MxArray::from_handle(h_ptr, "gated_h_zc").unwrap(),
                MxArray::from_handle(m_ptr, "gated_m_zc").unwrap(),
            )
        };
        let dh_zc = max_abs_diff(&ref_h_zc, &got_h_zc);
        let dm_zc = max_abs_diff(&ref_m_zc, &got_m_zc);
        assert!(
            dh_zc < 0.05 && dm_zc < 0.08,
            "gated_add_ln_mod zero_cond_t+bias mismatch: h={dh_zc}, m={dm_zc}"
        );

        // 2c. emit_norm = false (with zero_cond_t + bias, and plain without bias)
        let got_h_nonorm_zc = unsafe {
            let mut h_ptr = std::ptr::null_mut();
            let mut m_ptr = std::ptr::null_mut();
            assert!(mlx_sys::mlx_qwen_image_gated_add_ln_mod(
                x.as_raw_ptr(),
                delta.as_raw_ptr(),
                bias.as_raw_ptr(),
                gt.as_raw_ptr(),
                g0.as_raw_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                target_len,
                eps,
                false,
                &mut h_ptr,
                &mut m_ptr,
            ));
            assert!(m_ptr.is_null(), "emit_norm=false must leave norm_out null");
            MxArray::from_handle(h_ptr, "gated_h_nonorm_zc").unwrap()
        };
        let dh_nonorm_zc = max_abs_diff(&ref_h_zc, &got_h_nonorm_zc);
        assert!(
            dh_nonorm_zc < 0.05,
            "gated_add_ln_mod emit_norm=false zero_cond_t+bias mismatch: {dh_nonorm_zc}"
        );

        let got_h_nonorm_plain = unsafe {
            let mut h_ptr = std::ptr::null_mut();
            assert!(mlx_sys::mlx_qwen_image_gated_add_ln_mod(
                x.as_raw_ptr(),
                delta.as_raw_ptr(),
                std::ptr::null(),
                gt.as_raw_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                eps,
                false,
                &mut h_ptr,
                std::ptr::null_mut(),
            ));
            MxArray::from_handle(h_ptr, "gated_h_nonorm_plain").unwrap()
        };
        let dh_nonorm_plain = max_abs_diff(&ref_h_plain, &got_h_nonorm_plain);
        assert!(
            dh_nonorm_plain < 0.05,
            "gated_add_ln_mod emit_norm=false plain mismatch: {dh_nonorm_plain}"
        );

        // 2d. scale_plus_one = true + emit_h_out = false (out_h = null, Block 59 fast path)
        let st_plus1_f32 = st.astype(DType::Float32).unwrap().add_scalar(1.0).unwrap();
        let ref_m_plus1 = layer_norm_no_affine(&ref_h_plain.astype(DType::Float32).unwrap(), eps)
            .unwrap()
            .mul(&st_plus1_f32)
            .unwrap()
            .add(&sht.astype(DType::Float32).unwrap())
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let got_m_plus1 = unsafe {
            let mut m_ptr = std::ptr::null_mut();
            assert!(mlx_sys::mlx_qwen_image_gated_add_ln_mod(
                x.as_raw_ptr(),
                delta.as_raw_ptr(),
                std::ptr::null(),
                gt.as_raw_ptr(),
                std::ptr::null(),
                st.as_raw_ptr(),
                sht.as_raw_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                eps,
                true,
                std::ptr::null_mut(),
                &mut m_ptr,
            ));
            MxArray::from_handle(m_ptr, "gated_m_plus1").unwrap()
        };
        let dm_plus1 = max_abs_diff(&ref_m_plus1, &got_m_plus1);
        assert!(
            dm_plus1 < 0.08,
            "gated_add_ln_mod scale_plus_one + out_h=null mismatch: {dm_plus1}"
        );
    }

    // 3. mlx_qwen_image_joint_qkv_norm_rope (BF16 exact match vs 4x RMSNorm + 4x apply_qwen_rope + concat + transpose)
    {
        let (b, s_img, s_txt, h, d, c) = (1i64, 128i64, 24i64, 24i64, 128i64, 3072i64);
        let eps = 1e-6_f32;
        let img_q =
            MxArray::random_normal_seeded(&[b, s_img, c], 0.0, 1.0, Some(DType::BFloat16), 301)
                .unwrap();
        let img_k =
            MxArray::random_normal_seeded(&[b, s_img, c], 0.0, 1.0, Some(DType::BFloat16), 302)
                .unwrap();
        let img_v =
            MxArray::random_normal_seeded(&[b, s_img, c], 0.0, 1.0, Some(DType::BFloat16), 303)
                .unwrap();
        let txt_q =
            MxArray::random_normal_seeded(&[b, s_txt, c], 0.0, 1.0, Some(DType::BFloat16), 304)
                .unwrap();
        let txt_k =
            MxArray::random_normal_seeded(&[b, s_txt, c], 0.0, 1.0, Some(DType::BFloat16), 305)
                .unwrap();
        let txt_v =
            MxArray::random_normal_seeded(&[b, s_txt, c], 0.0, 1.0, Some(DType::BFloat16), 306)
                .unwrap();
        let nqw =
            MxArray::random_normal_seeded(&[d], 1.0, 0.2, Some(DType::BFloat16), 307).unwrap();
        let nkw =
            MxArray::random_normal_seeded(&[d], 1.0, 0.2, Some(DType::BFloat16), 308).unwrap();
        let naqw =
            MxArray::random_normal_seeded(&[d], 1.0, 0.2, Some(DType::BFloat16), 309).unwrap();
        let nakw =
            MxArray::random_normal_seeded(&[d], 1.0, 0.2, Some(DType::BFloat16), 310).unwrap();

        let rope = QwenEmbedRope::new(10000.0, [16, 56, 56], true)
            .forward(&[(1, 8, 8), (1, 8, 8)], s_txt as usize)
            .unwrap();

        let ref_iq = apply_qwen_rope(
            &RMSNorm::from_weight(&nqw, Some(f64::from(eps)))
                .unwrap()
                .forward(&img_q.reshape(&[b, s_img, h, d]).unwrap())
                .unwrap(),
            &rope.img_cos,
            &rope.img_sin,
        )
        .unwrap();
        let ref_ik = apply_qwen_rope(
            &RMSNorm::from_weight(&nkw, Some(f64::from(eps)))
                .unwrap()
                .forward(&img_k.reshape(&[b, s_img, h, d]).unwrap())
                .unwrap(),
            &rope.img_cos,
            &rope.img_sin,
        )
        .unwrap();
        let ref_tq = apply_qwen_rope(
            &RMSNorm::from_weight(&naqw, Some(f64::from(eps)))
                .unwrap()
                .forward(&txt_q.reshape(&[b, s_txt, h, d]).unwrap())
                .unwrap(),
            &rope.txt_cos,
            &rope.txt_sin,
        )
        .unwrap();
        let ref_tk = apply_qwen_rope(
            &RMSNorm::from_weight(&nakw, Some(f64::from(eps)))
                .unwrap()
                .forward(&txt_k.reshape(&[b, s_txt, h, d]).unwrap())
                .unwrap(),
            &rope.txt_cos,
            &rope.txt_sin,
        )
        .unwrap();
        let ref_q = MxArray::concatenate(&ref_tq, &ref_iq, 1)
            .unwrap()
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap();
        let ref_k = MxArray::concatenate(&ref_tk, &ref_ik, 1)
            .unwrap()
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap();
        let ref_v = MxArray::concatenate(
            &txt_v.reshape(&[b, s_txt, h, d]).unwrap(),
            &img_v.reshape(&[b, s_img, h, d]).unwrap(),
            1,
        )
        .unwrap()
        .transpose(Some(&[0, 2, 1, 3]))
        .unwrap();

        let (got_q, got_k, got_v) = unsafe {
            let (mut oq, mut ok, mut ov) = (
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
            assert!(mlx_sys::mlx_qwen_image_joint_qkv_norm_rope(
                img_q.as_raw_ptr(),
                img_k.as_raw_ptr(),
                img_v.as_raw_ptr(),
                txt_q.as_raw_ptr(),
                txt_k.as_raw_ptr(),
                txt_v.as_raw_ptr(),
                nqw.as_raw_ptr(),
                nkw.as_raw_ptr(),
                naqw.as_raw_ptr(),
                nakw.as_raw_ptr(),
                rope.img_cos.as_raw_ptr(),
                rope.img_sin.as_raw_ptr(),
                rope.txt_cos.as_raw_ptr(),
                rope.txt_sin.as_raw_ptr(),
                h as i32,
                eps,
                &mut oq,
                &mut ok,
                &mut ov,
            ));
            (
                MxArray::from_handle(oq, "joint_q").unwrap(),
                MxArray::from_handle(ok, "joint_k").unwrap(),
                MxArray::from_handle(ov, "joint_v").unwrap(),
            )
        };
        let dq = max_abs_diff(&ref_q, &got_q);
        let dk = max_abs_diff(&ref_k, &got_k);
        let dv = max_abs_diff(&ref_v, &got_v);
        assert!(
            dq < 0.05 && dk < 0.05 && dv == 0.0,
            "joint_qkv_norm_rope mismatch: dq={dq}, dk={dk}, dv={dv}"
        );
    }

    // 4. mlx_qwen_image_bias_gelu_approx (with bias and without bias vs add + Activations::gelu)
    for (rows, cols, seed_base) in [(32i64, 3072i64, 400u64), (17i64, 130i64, 410u64)] {
        let x = MxArray::random_normal_seeded(
            &[1, rows, cols],
            0.0,
            1.5,
            Some(DType::BFloat16),
            seed_base + 1,
        )
        .unwrap();
        let bias =
            MxArray::random_normal_seeded(&[cols], 0.0, 0.5, Some(DType::BFloat16), seed_base + 2)
                .unwrap();

        let ref_no_bias = Activations::gelu(&x).unwrap();
        let got_no_bias = unsafe {
            let ptr = mlx_sys::mlx_qwen_image_bias_gelu_approx(x.as_raw_ptr(), std::ptr::null());
            assert!(
                !ptr.is_null(),
                "mlx_qwen_image_bias_gelu_approx (no bias) returned null"
            );
            MxArray::from_handle(ptr, "gelu_no_bias").unwrap()
        };
        let d_nb = max_abs_diff(&ref_no_bias, &got_no_bias);
        assert!(
            d_nb < 0.04,
            "bias_gelu_approx (no bias, cols={cols}) mismatch: {d_nb}"
        );

        let ref_with_bias = Activations::gelu(&x.add(&bias).unwrap()).unwrap();
        let got_with_bias = unsafe {
            let ptr = mlx_sys::mlx_qwen_image_bias_gelu_approx(x.as_raw_ptr(), bias.as_raw_ptr());
            assert!(
                !ptr.is_null(),
                "mlx_qwen_image_bias_gelu_approx (with bias) returned null"
            );
            MxArray::from_handle(ptr, "gelu_with_bias").unwrap()
        };
        let d_wb = max_abs_diff(&ref_with_bias, &got_with_bias);
        assert!(
            d_wb < 0.04,
            "bias_gelu_approx (with bias, cols={cols}) mismatch: {d_wb}"
        );
    }

    // 5. mlx_qwen_image_vision_qkv_rope_split (H=16, D=80, K=3, L=64)
    {
        let (h, d, k, l) = (16i64, 80i64, 3i64, 64i64);
        let s = k * l;
        let hidden = h * d;
        let half_d = d / 2;

        let qkv =
            MxArray::random_normal_seeded(&[s, 3 * hidden], 0.0, 1.0, Some(DType::BFloat16), 501)
                .unwrap();
        let freqs =
            MxArray::random_normal_seeded(&[s, half_d], 0.0, 2.0, Some(DType::Float32), 502)
                .unwrap();
        let cos = freqs.cos().unwrap();
        let sin = freqs.sin().unwrap();

        // Portable split-half RoPE + reshape/transpose reference
        let parts = qkv.split_sections(&[hidden, 2 * hidden], -1).unwrap();
        let q_raw = parts[0].reshape(&[s, h, d]).unwrap();
        let k_raw = parts[1].reshape(&[s, h, d]).unwrap();
        let v_raw = parts[2].reshape(&[s, h, d]).unwrap();
        let cos_full = MxArray::tile(&cos.reshape(&[s, 1, half_d]).unwrap(), &[1, 1, 2]).unwrap();
        let sin_full = MxArray::tile(&sin.reshape(&[s, 1, half_d]).unwrap(), &[1, 1, 2]).unwrap();

        let ref_q = apply_rotary_pos_emb_vision_precomputed(&q_raw, &cos_full, &sin_full)
            .unwrap()
            .reshape(&[k, l, h, d])
            .unwrap()
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap();
        let ref_k = apply_rotary_pos_emb_vision_precomputed(&k_raw, &cos_full, &sin_full)
            .unwrap()
            .reshape(&[k, l, h, d])
            .unwrap()
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap();
        let ref_v = v_raw
            .reshape(&[k, l, h, d])
            .unwrap()
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap();

        let (got_q, got_k, got_v) = unsafe {
            let (mut oq, mut ok, mut ov) = (
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
            assert!(mlx_sys::mlx_qwen_image_vision_qkv_rope_split(
                qkv.as_raw_ptr(),
                cos.as_raw_ptr(),
                sin.as_raw_ptr(),
                h as i32,
                d as i32,
                k as i32,
                &mut oq,
                &mut ok,
                &mut ov,
            ));
            (
                MxArray::from_handle(oq, "vision_q").unwrap(),
                MxArray::from_handle(ok, "vision_k").unwrap(),
                MxArray::from_handle(ov, "vision_v").unwrap(),
            )
        };
        assert_eq!(got_q.shape().unwrap().as_ref(), &[k, h, l, d]);
        let dq = max_abs_diff(&ref_q, &got_q);
        let dk = max_abs_diff(&ref_k, &got_k);
        let dv = max_abs_diff(&ref_v, &got_v);
        assert!(
            dq < 0.05 && dk < 0.05 && dv == 0.0,
            "vision_qkv_rope_split mismatch: dq={dq}, dk={dk}, dv={dv}"
        );
    }

    // 6. mlx_qwen_image_lora_addmm_nax (ep=0 and ep=1, M=17 and M=73, R=64, N=128)
    if unsafe { mlx_sys::mlx_metal_is_nax_available() } {
        let (r, n) = (64i64, 128i64);
        for (idx, m) in [17i64, 73i64].into_iter().enumerate() {
            let seed_base = 600 + (idx as u64) * 10;
            let h = MxArray::random_normal_seeded(
                &[1, m, r],
                0.0,
                0.5,
                Some(DType::BFloat16),
                seed_base + 1,
            )
            .unwrap();
            let up_scaled = MxArray::random_normal_seeded(
                &[n, r],
                0.0,
                0.2,
                Some(DType::BFloat16),
                seed_base + 2,
            )
            .unwrap();
            let base = MxArray::random_normal_seeded(
                &[1, m, n],
                0.0,
                1.0,
                Some(DType::BFloat16),
                seed_base + 3,
            )
            .unwrap();

            let up_t = up_scaled.transpose(None).unwrap();
            let ref_ep0 = h.addmm(&base, &up_t, None, None).unwrap();
            let ref_ep1 = Activations::gelu(&ref_ep0).unwrap();

            let got_ep0 = unsafe {
                let ptr = mlx_sys::mlx_qwen_image_lora_addmm_nax(
                    h.as_raw_ptr(),
                    up_scaled.as_raw_ptr(),
                    base.as_raw_ptr(),
                    0,
                );
                assert!(
                    !ptr.is_null(),
                    "mlx_qwen_image_lora_addmm_nax ep=0 M={m} returned null"
                );
                MxArray::from_handle(ptr, "lora_addmm_ep0").unwrap()
            };
            let got_ep1 = unsafe {
                let ptr = mlx_sys::mlx_qwen_image_lora_addmm_nax(
                    h.as_raw_ptr(),
                    up_scaled.as_raw_ptr(),
                    base.as_raw_ptr(),
                    1,
                );
                assert!(
                    !ptr.is_null(),
                    "mlx_qwen_image_lora_addmm_nax ep=1 M={m} returned null"
                );
                MxArray::from_handle(ptr, "lora_addmm_ep1").unwrap()
            };

            let d0 = max_abs_diff(&ref_ep0, &got_ep0);
            let d1 = max_abs_diff(&ref_ep1, &got_ep1);
            assert!(
                d0 < 0.05 && d1 < 0.05,
                "lora_addmm_nax M={m} mismatch: ep0={d0}, ep1={d1}"
            );
        }

        // 7. mlx_qwen_image_sdpa_nax (D=384 BHSD VAE MidBlock; D=128 returns null cleanly)
        {
            use mlx_core::array::scaled_dot_product_attention;
            let q128 = MxArray::random_normal_seeded(
                &[1, 4, 32, 128],
                0.0,
                0.4,
                Some(DType::BFloat16),
                701,
            )
            .unwrap();
            let k128 = MxArray::random_normal_seeded(
                &[1, 4, 32, 128],
                0.0,
                0.4,
                Some(DType::BFloat16),
                702,
            )
            .unwrap();
            let v128 = MxArray::random_normal_seeded(
                &[1, 4, 32, 128],
                0.0,
                0.4,
                Some(DType::BFloat16),
                703,
            )
            .unwrap();
            let ptr_d128 = unsafe {
                mlx_sys::mlx_qwen_image_sdpa_nax(
                    q128.as_raw_ptr(),
                    k128.as_raw_ptr(),
                    v128.as_raw_ptr(),
                    (1.0 / 128.0f64.sqrt()) as f32,
                    true,
                )
            };
            assert!(
                ptr_d128.is_null(),
                "sdpa_nax D=128 should decline cleanly and return null"
            );

            let (l384, d384) = (97i64, 384i64);
            let q3 = MxArray::random_normal_seeded(
                &[1, 1, l384, d384],
                0.0,
                0.3,
                Some(DType::BFloat16),
                711,
            )
            .unwrap();
            let k3 = MxArray::random_normal_seeded(
                &[1, 1, l384, d384],
                0.0,
                0.3,
                Some(DType::BFloat16),
                712,
            )
            .unwrap();
            let v3 = MxArray::random_normal_seeded(
                &[1, 1, l384, d384],
                0.0,
                0.3,
                Some(DType::BFloat16),
                713,
            )
            .unwrap();
            let sc3 = 1.0f64 / (d384 as f64).sqrt();
            let ref3 = scaled_dot_product_attention(&q3, &k3, &v3, sc3, None).unwrap();
            let got3 = unsafe {
                let ptr = mlx_sys::mlx_qwen_image_sdpa_nax(
                    q3.as_raw_ptr(),
                    k3.as_raw_ptr(),
                    v3.as_raw_ptr(),
                    sc3 as f32,
                    false,
                );
                assert!(!ptr.is_null(), "sdpa_nax D=384 returned null");
                MxArray::from_handle(ptr, "sdpa_d384").unwrap()
            };
            let diff3 = max_abs_diff(&ref3, &got3);
            assert!(diff3 < 0.02, "sdpa_nax D=384 mismatch: {diff3}");

            // Query-tail regression: exercise L_q in [1, 4, 16, 17, 33] (covering partial
            // qm=0 tiles, the qm=0/qm=1 boundary where qm=1 is inactive, and multi-tile
            // query tails) paired with aligned (64) and unaligned (37) KV lengths.
            for (qi, &l_q) in [1i64, 4, 16, 17, 33].iter().enumerate() {
                for (ki, &l_kv) in [64i64, 37].iter().enumerate() {
                    let seed_base = 730 + (qi as u64) * 16 + (ki as u64) * 4;
                    let q_tail = MxArray::random_normal_seeded(
                        &[1, 1, l_q, d384],
                        0.0,
                        0.3,
                        Some(DType::BFloat16),
                        seed_base + 1,
                    )
                    .unwrap();
                    let k_tail = MxArray::random_normal_seeded(
                        &[1, 1, l_kv, d384],
                        0.0,
                        0.3,
                        Some(DType::BFloat16),
                        seed_base + 2,
                    )
                    .unwrap();
                    let v_tail = MxArray::random_normal_seeded(
                        &[1, 1, l_kv, d384],
                        0.0,
                        0.3,
                        Some(DType::BFloat16),
                        seed_base + 3,
                    )
                    .unwrap();
                    let ref_tail =
                        scaled_dot_product_attention(&q_tail, &k_tail, &v_tail, sc3, None).unwrap();
                    let got_tail = unsafe {
                        let ptr = mlx_sys::mlx_qwen_image_sdpa_nax(
                            q_tail.as_raw_ptr(),
                            k_tail.as_raw_ptr(),
                            v_tail.as_raw_ptr(),
                            sc3 as f32,
                            false,
                        );
                        assert!(
                            !ptr.is_null(),
                            "sdpa_nax D=384 returned null for L_q={l_q}, KV_len={l_kv}"
                        );
                        MxArray::from_handle(ptr, "sdpa_d384_tail").unwrap()
                    };
                    assert_eq!(
                        got_tail.shape().unwrap().as_ref(),
                        &[1, 1, l_q, d384],
                        "sdpa_nax D=384 shape mismatch for L_q={l_q}, KV_len={l_kv}"
                    );
                    let diff_tail = max_abs_diff(&ref_tail, &got_tail);
                    assert!(
                        diff_tail < 0.02,
                        "sdpa_nax D=384 tail mismatch (L_q={l_q}, KV_len={l_kv}): {diff_tail}"
                    );
                }
            }
        }

        // 8. mlx_qwen_image_conv2d_3x3_nax (96->96 + bias + residual on non-aligned HxW)
        {
            let x = MxArray::random_normal_seeded(
                &[1, 13, 37, 96],
                0.0,
                0.3,
                Some(DType::BFloat16),
                801,
            )
            .unwrap();
            let w = MxArray::random_normal_seeded(
                &[96, 3, 3, 96],
                0.0,
                0.08,
                Some(DType::BFloat16),
                802,
            )
            .unwrap();
            let b =
                MxArray::random_normal_seeded(&[96], 0.0, 0.2, Some(DType::BFloat16), 803).unwrap();
            let res = MxArray::random_normal_seeded(
                &[1, 13, 37, 96],
                0.0,
                0.3,
                Some(DType::BFloat16),
                804,
            )
            .unwrap();
            let ref_conv = mlx_core::vision::conv2d::conv2d_forward(
                &x,
                &w,
                Some(&b),
                (1, 1),
                (1, 1),
                (1, 1),
                1,
            )
            .unwrap()
            .add(&res)
            .unwrap();
            let got_conv = unsafe {
                let ptr = mlx_sys::mlx_qwen_image_conv2d_3x3_nax(
                    x.as_raw_ptr(),
                    w.as_raw_ptr(),
                    b.as_raw_ptr(),
                    res.as_raw_ptr(),
                );
                assert!(!ptr.is_null(), "conv2d_3x3_nax returned null");
                MxArray::from_handle(ptr, "conv2d_3x3_nax").unwrap()
            };
            let dc = max_abs_diff(&ref_conv, &got_conv);
            assert!(dc < 0.05, "conv2d_3x3_nax mismatch: {dc}");
        }
    }

    // 9. mlx_qwen_image_vae_rmsnorm_silu & mlx_qwen_image_to_rgb_u8 (universal M1-M5)
    {
        let x =
            MxArray::random_normal_seeded(&[1, 7, 11, 96], 0.0, 0.7, Some(DType::BFloat16), 901)
                .unwrap();
        let gamma =
            MxArray::random_normal_seeded(&[96], 1.0, 0.2, Some(DType::BFloat16), 902).unwrap();
        let eps_rms = 1e-24_f32 / 96.0_f32;
        let ref_norm = RMSNorm::from_weight(&gamma, Some(eps_rms as f64))
            .unwrap()
            .forward(&x)
            .unwrap();
        let ref_silu = Activations::silu(&ref_norm).unwrap();
        let got_silu = unsafe {
            let mut out_n = std::ptr::null_mut();
            assert!(mlx_sys::mlx_qwen_image_vae_rmsnorm_silu(
                x.as_raw_ptr(),
                gamma.as_raw_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                eps_rms,
                true,
                std::ptr::null_mut(),
                &mut out_n,
            ));
            MxArray::from_handle(out_n, "vae_rmsnorm_silu").unwrap()
        };
        let dv = max_abs_diff(&ref_silu, &got_silu);
        assert!(dv < 0.05, "vae_rmsnorm_silu mismatch: {dv}");

        let rgb_in = MxArray::from_float32(
            &[
                -2.0,
                -1.0,
                0.0,
                0.5,
                1.0,
                2.0,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
            ],
            &[1, 1, 3, 3],
        )
        .unwrap();
        let got_u8 = unsafe {
            let ptr = mlx_sys::mlx_qwen_image_to_rgb_u8(rgb_in.as_raw_ptr());
            assert!(!ptr.is_null());
            MxArray::from_handle(ptr, "to_rgb_u8").unwrap()
        };
        let vals = got_u8.to_uint8().unwrap();
        assert_eq!(&vals[..], &[0u8, 0, 128, 191, 255, 255, 128, 128, 128]);
    }
}

#[test]
#[cfg(target_os = "macos")]
fn metal_wave3_fused_kernels_match_reference() {
    if !unsafe { mlx_sys::mlx_metal_is_available() } {
        return;
    }

    use mlx_core::models::quantized_linear::{QuantizedLinear, SplashTiled64Q8Linear};
    use mlx_core::nn::{Activations, RMSNorm};

    let has_nax =
        mlx_core::accelerator::metal_ops_available() && mlx_core::accelerator::caps().metal_nax;

    fn max_abs_diff(a: &MxArray, b: &MxArray) -> f32 {
        assert_eq!(a.shape().unwrap().as_ref(), b.shape().unwrap().as_ref());
        assert_eq!(a.dtype().unwrap(), b.dtype().unwrap());
        let va = a.astype(DType::Float32).unwrap().to_float32_vec().unwrap();
        let vb = b.astype(DType::Float32).unwrap().to_float32_vec().unwrap();
        assert_eq!(va.len(), vb.len());
        va.iter()
            .zip(vb.iter())
            .map(|(x, y)| {
                assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
                (x - y).abs()
            })
            .fold(0.0f32, f32::max)
    }

    /// Quantize BF16 `[..., M, K]` via GPU `mlx_qwen4_tiled64_int8_quantize` (for any `M >= 1`
    /// on NAX, padding with zero rows to `65` when `M <= 64` since default `Auto` mode skips
    /// `M <= 64` and every row is quantized independently).
    fn quantize_t64_gpu_ref(y: &MxArray) -> (MxArray, MxArray) {
        let shape = y.shape().unwrap();
        let k = *shape.last().unwrap();
        let m = (y.size().unwrap() as i64) / k;
        let m_pad = ((m + 31) / 32) * 32;
        let y_2d = y.reshape(&[m, k]).unwrap();

        let (src, need_slice) = if m > 64 {
            (y_2d, false)
        } else {
            let pad_rows = MxArray::zeros(&[65 - m, k], Some(DType::BFloat16)).unwrap();
            (MxArray::concatenate(&y_2d, &pad_rows, 0).unwrap(), true)
        };
        let (mut xq_ptr, mut sa_ptr) = (std::ptr::null_mut(), std::ptr::null_mut());
        let ok = unsafe {
            mlx_sys::mlx_qwen4_tiled64_int8_quantize(src.as_raw_ptr(), &mut xq_ptr, &mut sa_ptr)
        };
        assert!(
            ok && !xq_ptr.is_null() && !sa_ptr.is_null(),
            "mlx_qwen4_tiled64_int8_quantize failed for M={m}, K={k}"
        );
        let xq = MxArray::from_handle(xq_ptr, "ref_xq").unwrap();
        let x_sa = MxArray::from_handle(sa_ptr, "ref_x_sa").unwrap();
        if need_slice {
            (
                xq.slice_axis(0, 0, m_pad).unwrap(),
                x_sa.slice_axis(1, 0, m_pad).unwrap(),
            )
        } else {
            (xq, x_sa)
        }
    }

    /// Pure-CPU bit-exact IEEE-754 reference for per-64 symmetric INT8 quantization
    /// (matching `qwen_image_quantize_8lane_bf8` & `qwen4_tiled64_int8_quantize`).
    fn quantize_t64_cpu_ref(y: &MxArray) -> (Vec<i8>, Vec<u32>) {
        let shape = y.shape().unwrap();
        let k = *shape.last().unwrap() as usize;
        let m = (y.size().unwrap() as usize) / k;
        let m_pad = m.div_ceil(32) * 32;
        let groups = k / 64;
        let vals = y.astype(DType::Float32).unwrap().to_float32_vec().unwrap();

        let mut xq = vec![0i8; m_pad * k];
        let mut x_sa_bits = vec![0u32; groups * m_pad];
        let min_amax = f32::from_bits(0x0d80_0000); // 0x1p-100f

        for r in 0..m {
            for g in 0..groups {
                let base = r * k + g * 64;
                let slice = &vals[base..base + 64];
                let mut any_nf = false;
                let mut amax = 0.0f32;
                for &v in slice {
                    if !v.is_finite() {
                        any_nf = true;
                    } else {
                        amax = amax.max(v.abs());
                    }
                }
                if any_nf {
                    x_sa_bits[g * m_pad + r] = 0x7fc0_0000u32;
                } else if amax > min_amax {
                    let inv = 127.0f32 / amax;
                    let scale = amax / 127.0f32;
                    x_sa_bits[g * m_pad + r] = scale.to_bits();
                    for c in 0..64 {
                        let q = (slice[c] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                        xq[base + c] = q;
                    }
                }
            }
        }
        (xq, x_sa_bits)
    }

    fn assert_i8_quant_bit_exact(
        got_xq: &MxArray,
        got_x_sa: &MxArray,
        ref_xq_v: &[i8],
        ref_sa_bits: &[u32],
        orig_m: i64,
        m_pad: i64,
        cols: i64,
        label: &str,
    ) {
        assert_eq!(
            got_xq.shape().unwrap().as_ref(),
            &[m_pad, cols],
            "{label}: xq shape"
        );
        assert_eq!(got_xq.dtype().unwrap(), DType::Int8, "{label}: xq dtype");
        assert_eq!(
            got_x_sa.shape().unwrap().as_ref(),
            &[cols / 64, m_pad],
            "{label}: x_sa shape"
        );
        assert_eq!(
            got_x_sa.dtype().unwrap(),
            DType::Float32,
            "{label}: x_sa dtype"
        );

        let got_xq_v = got_xq.to_int8().unwrap();
        let got_sa_bits: Vec<u32> = got_x_sa
            .to_float32_vec()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(got_xq_v, ref_xq_v, "{label}: xq bit mismatch");
        assert_eq!(got_sa_bits, ref_sa_bits, "{label}: x_sa bit mismatch");

        let cols_u = cols as usize;
        let m_pad_u = m_pad as usize;
        let groups = cols_u / 64;
        for r in (orig_m as usize)..m_pad_u {
            for c in 0..cols_u {
                assert_eq!(
                    got_xq_v[r * cols_u + c],
                    0i8,
                    "{label}: non-zero tail xq at row={r}, col={c}"
                );
            }
            for g in 0..groups {
                assert_eq!(
                    got_sa_bits[g * m_pad_u + r],
                    0u32,
                    "{label}: non-zero tail x_sa at g={g}, row={r}"
                );
            }
        }
    }

    fn dequant_t64_act(xq: &MxArray, x_sa: &MxArray, orig_m: i64, k: i64) -> MxArray {
        let xq_f32 = xq
            .slice_axis(0, 0, orig_m)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .reshape(&[orig_m, k / 64, 64])
            .unwrap();
        let sa_f32 = x_sa
            .slice_axis(1, 0, orig_m)
            .unwrap()
            .transpose(None)
            .unwrap()
            .reshape(&[orig_m, k / 64, 1])
            .unwrap();
        xq_f32
            .mul(&sa_f32)
            .unwrap()
            .reshape(&[1, orig_m, k])
            .unwrap()
    }

    fn fold_upsample2x_phases(w_ohwi: &MxArray) -> MxArray {
        let shape = w_ohwi.shape().unwrap();
        let (c_out, c_in) = (shape[0], shape[3]);
        let wf = w_ohwi.astype(DType::Float32).unwrap();
        let tap = |ky: i64, kx: i64| -> MxArray {
            wf.slice_axis(1, ky, ky + 1)
                .unwrap()
                .slice_axis(2, kx, kx + 1)
                .unwrap()
                .reshape(&[c_out, c_in])
                .unwrap()
        };
        let (w00, w01, w02) = (tap(0, 0), tap(0, 1), tap(0, 2));
        let (w10, w11, w12) = (tap(1, 0), tap(1, 1), tap(1, 2));
        let (w20, w21, w22) = (tap(2, 0), tap(2, 1), tap(2, 2));
        let w0_01 = w00.add(&w01).unwrap();
        let w0_12 = w01.add(&w02).unwrap();
        let w1_01 = w10.add(&w11).unwrap();
        let w1_12 = w11.add(&w12).unwrap();
        let w2_01 = w20.add(&w21).unwrap();
        let w2_12 = w21.add(&w22).unwrap();
        let mk_p = |a: &MxArray, b: &MxArray, c: &MxArray, d: &MxArray| -> MxArray {
            MxArray::stack(vec![a, b, c, d], Some(1))
                .unwrap()
                .reshape(&[c_out, 2, 2, c_in])
                .unwrap()
        };
        let p0 = mk_p(
            &w00,
            &w0_12,
            &w10.add(&w20).unwrap(),
            &w1_12.add(&w2_12).unwrap(),
        );
        let p1 = mk_p(
            &w0_01,
            &w02,
            &w1_01.add(&w2_01).unwrap(),
            &w12.add(&w22).unwrap(),
        );
        let p2 = mk_p(
            &w00.add(&w10).unwrap(),
            &w0_12.add(&w1_12).unwrap(),
            &w20,
            &w2_12,
        );
        let p3 = mk_p(
            &w0_01.add(&w1_01).unwrap(),
            &w02.add(&w12).unwrap(),
            &w2_01,
            &w22,
        );
        MxArray::stack(vec![&p0, &p1, &p2, &p3], Some(0))
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
    }

    fn mk_nonzero_q8(n: usize, k: usize, seed: u32) -> SplashTiled64Q8Linear {
        let w_u32: Vec<u32> = (0..n * (k / 4))
            .map(|i| (i as u32).wrapping_mul(2654435761) ^ (0xA53C_71E9u32 ^ seed))
            .collect();
        let sc_f32: Vec<f32> = (0..n * (k / 32))
            .map(|i| 0.0008 + 0.00015 * (((i + seed as usize) % 7) as f32))
            .collect();
        let w = MxArray::from_uint32(&w_u32, &[n as i64, (k / 4) as i64]).unwrap();
        let sc = MxArray::from_float32(&sc_f32, &[n as i64, (k / 32) as i64])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let mut pending = Vec::new();
        let sq8 = SplashTiled64Q8Linear::try_repack_from_q8_deferred(&w, &sc, None, &mut pending)
            .unwrap()
            .expect("SplashTiled64Q8Linear repack should succeed on NAX");
        let refs: Vec<&MxArray> = pending.iter().collect();
        MxArray::eval_arrays_with_context(&refs, "wave3_q8").unwrap();
        sq8
    }

    fn mk_nonzero_kquant(mode_str: &str, n: usize, k: usize, seed: u32) -> QuantizedLinear {
        let (bits, gs) = match mode_str {
            "q6k" => (6usize, 16usize),
            "q5k" => (5usize, 32usize),
            other => panic!("unexpected mode {other}"),
        };
        let w_cols = k * bits / 32;
        let w_u32: Vec<u32> = (0..n * w_cols)
            .map(|i| (i as u32).wrapping_mul(2654435761) ^ (0x5A3C_91E7u32 ^ seed))
            .collect();
        let weight = MxArray::from_uint32(&w_u32, &[n as i64, w_cols as i64]).unwrap();

        let (scales, q_biases) = if mode_str == "q6k" {
            let sc_i8: Vec<i8> = (0..n * (k / 16))
                .map(|i| ((((i + seed as usize) * 13) % 31) as i32 - 15) as i8)
                .collect();
            let d_f32: Vec<f32> = (0..n * (k / 256))
                .map(|i| 0.0003 + 0.00005 * (((i + seed as usize) % 7) as f32))
                .collect();
            (
                MxArray::from_int8(&sc_i8, &[n as i64, (k / 16) as i64]).unwrap(),
                MxArray::from_float32(&d_f32, &[n as i64, (k / 256) as i64])
                    .unwrap()
                    .astype(DType::Float16)
                    .unwrap(),
            )
        } else {
            let sc_u8: Vec<u8> = (0..n * (k / 16))
                .map(|i| (((i + seed as usize) * 11) % 63 + 1) as u8)
                .collect();
            let dm_f32: Vec<f32> = (0..n * (k / 128))
                .map(|i| {
                    if i % 2 == 0 {
                        0.0002 + 0.00004 * (((i + seed as usize) % 5) as f32)
                    } else {
                        0.003 + 0.0005 * (((i + seed as usize) % 5) as f32)
                    }
                })
                .collect();
            (
                MxArray::from_uint8(&sc_u8, &[n as i64, (k / 16) as i64]).unwrap(),
                MxArray::from_float32(&dm_f32, &[n as i64, (k / 128) as i64])
                    .unwrap()
                    .astype(DType::Float16)
                    .unwrap(),
            )
        };

        let mut ql = QuantizedLinear::new(
            weight,
            scales,
            Some(q_biases),
            None,
            gs as i32,
            bits as i32,
            mode_str.to_string(),
        );
        assert!(
            ql.tile_kquant_layout().unwrap(),
            "tile_kquant_layout failed for {mode_str}"
        );
        ql
    }

    // =========================================================================
    // NAX-only Wave 3 kernels (Apple10+ Metal 4 NAX)
    // =========================================================================
    if has_nax {
        // 1. SplashTiled64Q8 bm64 fused LoRA (mlx_qwen4_tiled64_q8_prefill_int8_lora)
        {
            let (n, k) = (128usize, 256usize);
            let sq8 = mk_nonzero_q8(n, k, 3001);
            let w_deq_t = sq8
                .dequantized_weight()
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .transpose(None)
                .unwrap();
            let bias =
                MxArray::random_normal_seeded(&[n as i64], 0.0, 0.2, Some(DType::BFloat16), 3002)
                    .unwrap();
            let bias_f32 = bias.astype(DType::Float32).unwrap();

            for (case_idx, &(m, r, strided)) in [
                (64i64, 64i64, false),
                (77, 64, true),
                (77, 32, false),
                (77, 48, false),
                (130, 24, false),
                (130, 64, true),
            ]
            .iter()
            .enumerate()
            {
                let sb = 3100 + (case_idx as u64) * 10;
                let x = MxArray::random_normal_seeded(
                    &[1, m, k as i64],
                    0.0,
                    0.5,
                    Some(DType::BFloat16),
                    sb + 1,
                )
                .unwrap();
                let (xq, x_sa) = quantize_t64_gpu_ref(&x);
                let h_all = if strided {
                    Some(
                        MxArray::random_normal_seeded(
                            &[1, m, 3 * r],
                            0.0,
                            0.4,
                            Some(DType::BFloat16),
                            sb + 2,
                        )
                        .unwrap(),
                    )
                } else {
                    None
                };
                let h = match &h_all {
                    Some(all) => all.slice_axis(2, r, 2 * r).unwrap(),
                    None => MxArray::random_normal_seeded(
                        &[1, m, r],
                        0.0,
                        0.4,
                        Some(DType::BFloat16),
                        sb + 2,
                    )
                    .unwrap(),
                };
                let up = MxArray::random_normal_seeded(
                    &[n as i64, r],
                    0.0,
                    0.15,
                    Some(DType::BFloat16),
                    sb + 3,
                )
                .unwrap();

                let base_f32 = if m > 64 {
                    let base_q8 = unsafe {
                        let ptr = mlx_sys::mlx_qwen4_tiled64_q8_prefill_int8(
                            xq.as_raw_ptr(),
                            x_sa.as_raw_ptr(),
                            sq8.plane0().as_raw_ptr(),
                            sq8.meta().as_raw_ptr(),
                            std::ptr::null_mut(),
                            m as i32,
                            0,
                            3,
                        );
                        assert!(!ptr.is_null(), "q8_prefill_int8 ref null at M={m}");
                        MxArray::from_handle(ptr, "q8_prefill_ref").unwrap()
                    };
                    base_q8.astype(DType::Float32).unwrap()
                } else {
                    dequant_t64_act(&xq, &x_sa, m, k as i64)
                        .matmul(&w_deq_t)
                        .unwrap()
                };
                let lora_f32 = h
                    .astype(DType::Float32)
                    .unwrap()
                    .matmul(&up.astype(DType::Float32).unwrap().transpose(None).unwrap())
                    .unwrap();
                let sum_no_bias = base_f32.add(&lora_f32).unwrap();
                let sum_with_bias = sum_no_bias.add(&bias_f32).unwrap();

                for &(ep, with_bias) in
                    &[(0i32, false), (0, true), (4, true), (5, false), (5, true)]
                {
                    let ref_f32 = match (ep, with_bias) {
                        (5, false) => Activations::gelu(&sum_no_bias).unwrap(),
                        (5, true) => Activations::gelu(&sum_with_bias).unwrap(),
                        (_, true) => sum_with_bias.clone(),
                        (_, false) => sum_no_bias.clone(),
                    };
                    let ref_bf16 = ref_f32.astype(DType::BFloat16).unwrap();

                    let bias_ptr = if with_bias {
                        bias.as_raw_ptr().cast_const()
                    } else {
                        std::ptr::null()
                    };
                    let got = unsafe {
                        let ptr = mlx_sys::mlx_qwen4_tiled64_q8_prefill_int8_lora(
                            xq.as_raw_ptr().cast_const(),
                            x_sa.as_raw_ptr().cast_const(),
                            sq8.plane0().as_raw_ptr().cast_const(),
                            sq8.meta().as_raw_ptr().cast_const(),
                            bias_ptr,
                            h.as_raw_ptr().cast_const(),
                            up.as_raw_ptr().cast_const(),
                            m as i32,
                            3,
                            std::ptr::null(),
                            ep,
                        );
                        assert!(
                            !ptr.is_null(),
                            "bm64_lora returned null (M={m}, R={r}, strided={strided}, ep={ep}, bias={with_bias})"
                        );
                        MxArray::from_handle(ptr, "bm64_lora").unwrap()
                    };
                    let diff = max_abs_diff(&ref_bf16, &got);
                    assert!(
                        diff < 0.05,
                        "bm64_lora mismatch (M={m}, R={r}, strided={strided}, ep={ep}, bias={with_bias}): {diff}"
                    );
                }
            }
        }

        // 2. SplashTiled64Q8 bm64 fused gelu_i8out (mlx_qwen4_tiled64_q8_prefill_int8_gelu_i8out)
        {
            let (n, k, m) = (128usize, 256usize, 77i64);
            let m_pad = 96i64;
            let sq8 = mk_nonzero_q8(n, k, 3201);
            let x = MxArray::random_normal_seeded(
                &[1, m, k as i64],
                0.0,
                0.5,
                Some(DType::BFloat16),
                3202,
            )
            .unwrap();
            let (xq, x_sa) = quantize_t64_gpu_ref(&x);
            let bias =
                MxArray::random_normal_seeded(&[n as i64], 0.0, 0.2, Some(DType::BFloat16), 3203)
                    .unwrap();
            let base_q8 = unsafe {
                let ptr = mlx_sys::mlx_qwen4_tiled64_q8_prefill_int8(
                    xq.as_raw_ptr(),
                    x_sa.as_raw_ptr(),
                    sq8.plane0().as_raw_ptr(),
                    sq8.meta().as_raw_ptr(),
                    std::ptr::null_mut(),
                    m as i32,
                    0,
                    3,
                );
                assert!(!ptr.is_null());
                MxArray::from_handle(ptr, "q8_base").unwrap()
            };
            let base_f32 = base_q8.astype(DType::Float32).unwrap();
            let bias_f32 = bias.astype(DType::Float32).unwrap();

            for (case_idx, &(lora_r, strided, with_bias)) in [
                (None, false, false),
                (None, false, true),
                (Some(64i64), true, true),
                (Some(32i64), false, true),
            ]
            .iter()
            .enumerate()
            {
                let sb = 3210 + (case_idx as u64) * 10;
                let h_all = lora_r.and_then(|r| {
                    if strided {
                        Some(
                            MxArray::random_normal_seeded(
                                &[1, m, 3 * r],
                                0.0,
                                0.4,
                                Some(DType::BFloat16),
                                sb + 1,
                            )
                            .unwrap(),
                        )
                    } else {
                        None
                    }
                });
                let lora_pair = lora_r.map(|r| {
                    let h = match &h_all {
                        Some(all) => all.slice_axis(2, r, 2 * r).unwrap(),
                        None => MxArray::random_normal_seeded(
                            &[1, m, r],
                            0.0,
                            0.4,
                            Some(DType::BFloat16),
                            sb + 1,
                        )
                        .unwrap(),
                    };
                    let up = MxArray::random_normal_seeded(
                        &[n as i64, r],
                        0.0,
                        0.15,
                        Some(DType::BFloat16),
                        sb + 2,
                    )
                    .unwrap();
                    (h, up)
                });

                let mut pre_gelu = base_f32.clone();
                if let Some((ref h, ref up)) = lora_pair {
                    let lora = h
                        .astype(DType::Float32)
                        .unwrap()
                        .matmul(&up.astype(DType::Float32).unwrap().transpose(None).unwrap())
                        .unwrap();
                    pre_gelu = pre_gelu.add(&lora).unwrap();
                }
                if with_bias {
                    pre_gelu = pre_gelu.add(&bias_f32).unwrap();
                }
                let ref_y = Activations::gelu(&pre_gelu)
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();

                let bias_ptr = if with_bias {
                    bias.as_raw_ptr().cast_const()
                } else {
                    std::ptr::null()
                };
                let (lh_ptr, lup_ptr) = match &lora_pair {
                    Some((h, up)) => (h.as_raw_ptr().cast_const(), up.as_raw_ptr().cast_const()),
                    None => (std::ptr::null(), std::ptr::null()),
                };

                // emit_bf16 = true
                let (mut y_ptr, mut oxq_ptr, mut osa_ptr) = (
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                );
                let ok = unsafe {
                    mlx_sys::mlx_qwen4_tiled64_q8_prefill_int8_gelu_i8out(
                        xq.as_raw_ptr().cast_const(),
                        x_sa.as_raw_ptr().cast_const(),
                        sq8.plane0().as_raw_ptr().cast_const(),
                        sq8.meta().as_raw_ptr().cast_const(),
                        bias_ptr,
                        lh_ptr,
                        lup_ptr,
                        m as i32,
                        3,
                        std::ptr::null(),
                        true,
                        &mut y_ptr,
                        &mut oxq_ptr,
                        &mut osa_ptr,
                    )
                };
                assert!(
                    ok && !y_ptr.is_null() && !oxq_ptr.is_null() && !osa_ptr.is_null(),
                    "bm64_gelu_i8out(emit_bf16=true) failed (lora={lora_r:?}, bias={with_bias})"
                );
                let out_y = MxArray::from_handle(y_ptr, "bm64_i8out_y").unwrap();
                let out_xq = MxArray::from_handle(oxq_ptr, "bm64_i8out_xq").unwrap();
                let out_x_sa = MxArray::from_handle(osa_ptr, "bm64_i8out_sa").unwrap();

                let dy = max_abs_diff(&ref_y, &out_y);
                assert!(
                    dy < 0.05,
                    "bm64_gelu_i8out y mismatch (lora={lora_r:?}, bias={with_bias}): {dy}"
                );

                // Bit-exact match against standalone mlx_qwen4_tiled64_int8_quantize(&out_y)
                let (ref_xq, ref_x_sa) = quantize_t64_gpu_ref(&out_y);
                let ref_xq_v = ref_xq.to_int8().unwrap();
                let ref_sa_bits: Vec<u32> = ref_x_sa
                    .to_float32_vec()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                let label = format!("bm64_gelu_i8out(lora={lora_r:?},bias={with_bias})");
                assert_i8_quant_bit_exact(
                    &out_xq,
                    &out_x_sa,
                    &ref_xq_v,
                    &ref_sa_bits,
                    m,
                    m_pad,
                    n as i64,
                    &label,
                );

                // emit_bf16 = false (null out_y) must match BIT-FOR-BIT
                let (mut oxq2_ptr, mut osa2_ptr) = (std::ptr::null_mut(), std::ptr::null_mut());
                let ok2 = unsafe {
                    mlx_sys::mlx_qwen4_tiled64_q8_prefill_int8_gelu_i8out(
                        xq.as_raw_ptr().cast_const(),
                        x_sa.as_raw_ptr().cast_const(),
                        sq8.plane0().as_raw_ptr().cast_const(),
                        sq8.meta().as_raw_ptr().cast_const(),
                        bias_ptr,
                        lh_ptr,
                        lup_ptr,
                        m as i32,
                        3,
                        std::ptr::null(),
                        false,
                        std::ptr::null_mut(),
                        &mut oxq2_ptr,
                        &mut osa2_ptr,
                    )
                };
                assert!(
                    ok2 && !oxq2_ptr.is_null() && !osa2_ptr.is_null(),
                    "bm64_gelu_i8out(emit_bf16=false) failed (lora={lora_r:?}, bias={with_bias})"
                );
                let out_xq2 = MxArray::from_handle(oxq2_ptr, "bm64_i8out_xq2").unwrap();
                let out_x_sa2 = MxArray::from_handle(osa2_ptr, "bm64_i8out_sa2").unwrap();
                assert_i8_quant_bit_exact(
                    &out_xq2,
                    &out_x_sa2,
                    &ref_xq_v,
                    &ref_sa_bits,
                    m,
                    m_pad,
                    n as i64,
                    &format!("{label}_no_bf16"),
                );
            }
        }

        // 3. KQuant p128_bf16 (Q6_K and Q5_K) fused LoRA (mlx_kquant_matmul_lora_epilogue)
        {
            let (n, k) = (128usize, 256usize);
            let bias =
                MxArray::random_normal_seeded(&[n as i64], 0.0, 0.2, Some(DType::BFloat16), 3301)
                    .unwrap();
            let bias_f32 = bias.astype(DType::Float32).unwrap();

            for &(mode_str, mode_id, seed) in &[("q6k", 0i32, 3310u32), ("q5k", 2i32, 3320u32)] {
                let ql = mk_nonzero_kquant(mode_str, n, k, seed);
                let q_biases = ql.get_biases().unwrap();

                for (case_idx, &(m, r, strided)) in [
                    (19i64, 64i64, false), // sub-32 underflow guard
                    (32, 32, false),
                    (77, 64, true), // strided h_all.slice_axis(2, 64, 128)
                    (77, 48, false),
                    (130, 24, false), // multi-tile tail + non-mult-16 R
                ]
                .iter()
                .enumerate()
                {
                    let sb = 3350 + (mode_id as u64) * 100 + (case_idx as u64) * 10;
                    let x = MxArray::random_normal_seeded(
                        &[1, m, k as i64],
                        0.0,
                        0.5,
                        Some(DType::BFloat16),
                        sb + 1,
                    )
                    .unwrap();
                    let h_all = if strided {
                        Some(
                            MxArray::random_normal_seeded(
                                &[1, m, 3 * r],
                                0.0,
                                0.4,
                                Some(DType::BFloat16),
                                sb + 2,
                            )
                            .unwrap(),
                        )
                    } else {
                        None
                    };
                    let h = match &h_all {
                        Some(all) => all.slice_axis(2, r, 2 * r).unwrap(),
                        None => MxArray::random_normal_seeded(
                            &[1, m, r],
                            0.0,
                            0.4,
                            Some(DType::BFloat16),
                            sb + 2,
                        )
                        .unwrap(),
                    };
                    let up = MxArray::random_normal_seeded(
                        &[n as i64, r],
                        0.0,
                        0.15,
                        Some(DType::BFloat16),
                        sb + 3,
                    )
                    .unwrap();

                    let base_f32 = ql.forward(&x).unwrap().astype(DType::Float32).unwrap();
                    let lora_f32 = h
                        .astype(DType::Float32)
                        .unwrap()
                        .matmul(&up.astype(DType::Float32).unwrap().transpose(None).unwrap())
                        .unwrap();
                    let sum_nb = base_f32.add(&lora_f32).unwrap();
                    let sum_wb = sum_nb.add(&bias_f32).unwrap();

                    for &(ep, with_bias) in &[(0i32, false), (3, true), (4, false), (4, true)] {
                        let ref_bf16 = match (ep, with_bias) {
                            (4, false) => Activations::gelu(&sum_nb).unwrap(),
                            (4, true) => Activations::gelu(&sum_wb).unwrap(),
                            (_, true) => sum_wb.clone(),
                            (_, false) => sum_nb.clone(),
                        }
                        .astype(DType::BFloat16)
                        .unwrap();

                        let bias_ptr = if with_bias {
                            bias.as_raw_ptr().cast_const()
                        } else {
                            std::ptr::null()
                        };
                        let mut out_ptr = std::ptr::null_mut();
                        let rc = unsafe {
                            mlx_sys::mlx_kquant_matmul_lora_epilogue(
                                x.as_raw_ptr().cast_const(),
                                ql.get_weight().as_raw_ptr().cast_const(),
                                ql.get_scales().as_raw_ptr().cast_const(),
                                q_biases.as_raw_ptr().cast_const(),
                                bias_ptr,
                                h.as_raw_ptr().cast_const(),
                                up.as_raw_ptr().cast_const(),
                                mode_id,
                                ep,
                                &mut out_ptr,
                            )
                        };
                        assert_eq!(
                            rc, 1,
                            "kquant_lora ({mode_str}, M={m}, R={r}, strided={strided}, ep={ep}, bias={with_bias}) rc={rc}"
                        );
                        assert!(!out_ptr.is_null());
                        let got = MxArray::from_handle(out_ptr, "kquant_lora").unwrap();
                        let diff = max_abs_diff(&ref_bf16, &got);
                        assert!(
                            diff < 0.05,
                            "kquant_lora mismatch ({mode_str}, M={m}, R={r}, strided={strided}, ep={ep}, bias={with_bias}): {diff}"
                        );
                    }
                }
            }
        }

        // 4. KQuant p128_bf16 (Q6_K and Q5_K) fused gelu_i8out (mlx_kquant_matmul_gelu_i8out)
        {
            let (n, k) = (128usize, 256usize);
            let bias =
                MxArray::random_normal_seeded(&[n as i64], 0.0, 0.2, Some(DType::BFloat16), 3601)
                    .unwrap();
            let bias_f32 = bias.astype(DType::Float32).unwrap();

            for &(mode_str, mode_id, seed) in &[("q6k", 0i32, 3610u32), ("q5k", 2i32, 3620u32)] {
                let ql = mk_nonzero_kquant(mode_str, n, k, seed);
                let q_biases = ql.get_biases().unwrap();

                for &(m, m_pad) in &[(19i64, 32i64), (77i64, 96i64)] {
                    let sb = 3650 + (mode_id as u64) * 100 + (m as u64);
                    let x = MxArray::random_normal_seeded(
                        &[1, m, k as i64],
                        0.0,
                        0.5,
                        Some(DType::BFloat16),
                        sb + 1,
                    )
                    .unwrap();
                    let base_f32 = ql.forward(&x).unwrap().astype(DType::Float32).unwrap();

                    for &(lora_r, strided) in &[(None, false), (Some(64i64), m == 77)] {
                        let h_all = lora_r.and_then(|r| {
                            if strided {
                                Some(
                                    MxArray::random_normal_seeded(
                                        &[1, m, 3 * r],
                                        0.0,
                                        0.4,
                                        Some(DType::BFloat16),
                                        sb + 2,
                                    )
                                    .unwrap(),
                                )
                            } else {
                                None
                            }
                        });
                        let lora_pair = lora_r.map(|r| {
                            let h = match &h_all {
                                Some(all) => all.slice_axis(2, r, 2 * r).unwrap(),
                                None => MxArray::random_normal_seeded(
                                    &[1, m, r],
                                    0.0,
                                    0.4,
                                    Some(DType::BFloat16),
                                    sb + 2,
                                )
                                .unwrap(),
                            };
                            let up = MxArray::random_normal_seeded(
                                &[n as i64, r],
                                0.0,
                                0.15,
                                Some(DType::BFloat16),
                                sb + 3,
                            )
                            .unwrap();
                            (h, up)
                        });

                        let mut pre_gelu = base_f32.add(&bias_f32).unwrap();
                        if let Some((ref h, ref up)) = lora_pair {
                            let lora = h
                                .astype(DType::Float32)
                                .unwrap()
                                .matmul(
                                    &up.astype(DType::Float32).unwrap().transpose(None).unwrap(),
                                )
                                .unwrap();
                            pre_gelu = pre_gelu.add(&lora).unwrap();
                        }
                        let ref_y = Activations::gelu(&pre_gelu)
                            .unwrap()
                            .astype(DType::BFloat16)
                            .unwrap();

                        let (lh_ptr, lup_ptr) = match &lora_pair {
                            Some((h, up)) => {
                                (h.as_raw_ptr().cast_const(), up.as_raw_ptr().cast_const())
                            }
                            None => (std::ptr::null(), std::ptr::null()),
                        };

                        // emit_bf16 = true
                        let (mut y_ptr, mut oxq_ptr, mut osa_ptr) = (
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                        );
                        let rc = unsafe {
                            mlx_sys::mlx_kquant_matmul_gelu_i8out(
                                x.as_raw_ptr().cast_const(),
                                ql.get_weight().as_raw_ptr().cast_const(),
                                ql.get_scales().as_raw_ptr().cast_const(),
                                q_biases.as_raw_ptr().cast_const(),
                                bias.as_raw_ptr().cast_const(),
                                lh_ptr,
                                lup_ptr,
                                mode_id,
                                true,
                                &mut y_ptr,
                                &mut oxq_ptr,
                                &mut osa_ptr,
                            )
                        };
                        assert_eq!(
                            rc, 1,
                            "kquant_gelu_i8out(emit=true, {mode_str}, M={m}, lora={lora_r:?}) rc={rc}"
                        );
                        assert!(!y_ptr.is_null() && !oxq_ptr.is_null() && !osa_ptr.is_null());
                        let out_y = MxArray::from_handle(y_ptr, "kq_i8_y").unwrap();
                        let out_xq = MxArray::from_handle(oxq_ptr, "kq_i8_xq").unwrap();
                        let out_x_sa = MxArray::from_handle(osa_ptr, "kq_i8_sa").unwrap();

                        let dy = max_abs_diff(&ref_y, &out_y);
                        assert!(
                            dy < 0.05,
                            "kquant_gelu_i8out y mismatch ({mode_str}, M={m}, lora={lora_r:?}): {dy}"
                        );

                        let (ref_xq, ref_x_sa) = quantize_t64_gpu_ref(&out_y);
                        let ref_xq_v = ref_xq.to_int8().unwrap();
                        let ref_sa_bits: Vec<u32> = ref_x_sa
                            .to_float32_vec()
                            .unwrap()
                            .into_iter()
                            .map(f32::to_bits)
                            .collect();
                        let label = format!("kquant_i8out({mode_str},M={m},lora={lora_r:?})");
                        assert_i8_quant_bit_exact(
                            &out_xq,
                            &out_x_sa,
                            &ref_xq_v,
                            &ref_sa_bits,
                            m,
                            m_pad,
                            n as i64,
                            &label,
                        );

                        // emit_bf16 = false
                        let (mut oxq2_ptr, mut osa2_ptr) =
                            (std::ptr::null_mut(), std::ptr::null_mut());
                        let rc2 = unsafe {
                            mlx_sys::mlx_kquant_matmul_gelu_i8out(
                                x.as_raw_ptr().cast_const(),
                                ql.get_weight().as_raw_ptr().cast_const(),
                                ql.get_scales().as_raw_ptr().cast_const(),
                                q_biases.as_raw_ptr().cast_const(),
                                bias.as_raw_ptr().cast_const(),
                                lh_ptr,
                                lup_ptr,
                                mode_id,
                                false,
                                std::ptr::null_mut(),
                                &mut oxq2_ptr,
                                &mut osa2_ptr,
                            )
                        };
                        assert_eq!(rc2, 1);
                        assert!(!oxq2_ptr.is_null() && !osa2_ptr.is_null());
                        let out_xq2 = MxArray::from_handle(oxq2_ptr, "kq_i8_xq2").unwrap();
                        let out_x_sa2 = MxArray::from_handle(osa2_ptr, "kq_i8_sa2").unwrap();
                        assert_i8_quant_bit_exact(
                            &out_xq2,
                            &out_x_sa2,
                            &ref_xq_v,
                            &ref_sa_bits,
                            m,
                            m_pad,
                            n as i64,
                            &format!("{label}_no_bf16"),
                        );
                    }
                }
            }
        }

        // 5. mlx_qwen_image_upsample2x_conv2d_3x3_nax (192->96, 384->192, odd HxW & 1x1 edge case)
        for (idx, &(h, w, c_in, c_out, with_bias)) in [
            (7i64, 9i64, 192i64, 96i64, true),
            (1, 1, 192, 96, true),
            (7, 9, 384, 192, true),
            (1, 1, 384, 192, false),
            (5, 19, 192, 96, true),
        ]
        .iter()
        .enumerate()
        {
            let sb = 3900 + (idx as u64) * 10;
            let x = MxArray::random_normal_seeded(
                &[1, h, w, c_in],
                0.0,
                0.35,
                Some(DType::BFloat16),
                sb + 1,
            )
            .unwrap();
            let w_ohwi = MxArray::random_normal_seeded(
                &[c_out, 3, 3, c_in],
                0.0,
                0.05,
                Some(DType::BFloat16),
                sb + 2,
            )
            .unwrap();
            let bias = if with_bias {
                Some(
                    MxArray::random_normal_seeded(
                        &[c_out],
                        0.0,
                        0.2,
                        Some(DType::BFloat16),
                        sb + 3,
                    )
                    .unwrap(),
                )
            } else {
                None
            };
            let w_phases = fold_upsample2x_phases(&w_ohwi);

            let up = x
                .reshape(&[1, h, 1, w, 1, c_in])
                .unwrap()
                .broadcast_to(&[1, h, 2, w, 2, c_in])
                .unwrap()
                .reshape(&[1, 2 * h, 2 * w, c_in])
                .unwrap();
            let ref_out =
                conv2d_forward(&up, &w_ohwi, bias.as_ref(), (1, 1), (1, 1), (1, 1), 1).unwrap();

            let bias_ptr = bias
                .as_ref()
                .map_or(std::ptr::null(), |b| b.as_raw_ptr().cast_const());
            let got = unsafe {
                let ptr = mlx_sys::mlx_qwen_image_upsample2x_conv2d_3x3_nax(
                    x.as_raw_ptr().cast_const(),
                    w_phases.as_raw_ptr().cast_const(),
                    bias_ptr,
                );
                assert!(
                    !ptr.is_null(),
                    "upsample2x_conv2d_3x3_nax null ({h}x{w}, {c_in}->{c_out})"
                );
                MxArray::from_handle(ptr, "upsample2x_conv").unwrap()
            };
            let diff = max_abs_diff(&ref_out, &got);
            assert!(
                diff < 0.05,
                "upsample2x_conv2d_3x3_nax mismatch ({h}x{w}, {c_in}->{c_out}, bias={with_bias}): {diff}"
            );
        }

        // 6. mlx_qwen_image_conv2d_3x3_small_out_nax (96->3 @ 17x35, clamp false/true, plus C_out=19)
        {
            let (h, w, c_in, c_out) = (17i64, 35i64, 96i64, 3i64);
            let x = MxArray::random_normal_seeded(
                &[1, h, w, c_in],
                0.0,
                0.5,
                Some(DType::BFloat16),
                4001,
            )
            .unwrap();
            let w_ohwi = MxArray::random_normal_seeded(
                &[c_out, 3, 3, c_in],
                0.0,
                0.06,
                Some(DType::BFloat16),
                4002,
            )
            .unwrap();
            let bias = MxArray::from_float32(&[-1.25, 0.2, 1.35], &[c_out])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

            let ref_raw =
                conv2d_forward(&x, &w_ohwi, Some(&bias), (1, 1), (1, 1), (1, 1), 1).unwrap();
            let ref_raw_v = ref_raw
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let min_v = ref_raw_v.iter().copied().fold(f32::INFINITY, f32::min);
            let max_v = ref_raw_v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!(
                min_v < -1.5 && max_v > 1.5,
                "expected unclamped conv_out to exceed [-1, 1], got [{min_v}, {max_v}]"
            );
            let ref_clamped = ref_raw.clip(Some(-1.0), Some(1.0)).unwrap();

            let got_raw = unsafe {
                let ptr = mlx_sys::mlx_qwen_image_conv2d_3x3_small_out_nax(
                    x.as_raw_ptr().cast_const(),
                    w_ohwi.as_raw_ptr().cast_const(),
                    bias.as_raw_ptr().cast_const(),
                    false,
                );
                assert!(!ptr.is_null(), "conv2d_3x3_small_out_nax raw null");
                MxArray::from_handle(ptr, "small_out_raw").unwrap()
            };
            let d_raw = max_abs_diff(&ref_raw, &got_raw);
            assert!(d_raw < 0.05, "small_out_nax raw mismatch: {d_raw}");

            let got_clamped = unsafe {
                let ptr = mlx_sys::mlx_qwen_image_conv2d_3x3_small_out_nax(
                    x.as_raw_ptr().cast_const(),
                    w_ohwi.as_raw_ptr().cast_const(),
                    bias.as_raw_ptr().cast_const(),
                    true,
                );
                assert!(!ptr.is_null(), "conv2d_3x3_small_out_nax clamped null");
                MxArray::from_handle(ptr, "small_out_clamped").unwrap()
            };
            let d_clamped = max_abs_diff(&ref_clamped, &got_clamped);
            assert!(
                d_clamped < 0.05,
                "small_out_nax clamped mismatch: {d_clamped}"
            );
            for v in got_clamped
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap()
            {
                assert!(
                    (-1.0..=1.0).contains(&v),
                    "small_out_nax(clamp_unit=true) emitted out-of-range value {v}"
                );
            }

            // No-bias + C_out = 19 (> 16 second half-tile path)
            let x19 = MxArray::random_normal_seeded(
                &[1, 7, 17, 64],
                0.0,
                0.6,
                Some(DType::BFloat16),
                4011,
            )
            .unwrap();
            let w19 = MxArray::random_normal_seeded(
                &[19, 3, 3, 64],
                0.0,
                0.1,
                Some(DType::BFloat16),
                4012,
            )
            .unwrap();
            let ref19 = conv2d_forward(&x19, &w19, None, (1, 1), (1, 1), (1, 1), 1)
                .unwrap()
                .clip(Some(-1.0), Some(1.0))
                .unwrap();
            let got19 = unsafe {
                let ptr = mlx_sys::mlx_qwen_image_conv2d_3x3_small_out_nax(
                    x19.as_raw_ptr().cast_const(),
                    w19.as_raw_ptr().cast_const(),
                    std::ptr::null(),
                    true,
                );
                assert!(!ptr.is_null(), "small_out_nax C_out=19 null");
                MxArray::from_handle(ptr, "small_out_c19").unwrap()
            };
            let d19 = max_abs_diff(&ref19, &got19);
            assert!(d19 < 0.05, "small_out_nax C_out=19 mismatch: {d19}");
        }

        // 6b. mlx_qwen_image_int8_lora_down_nax: native INT8xBF16->F32 LoRA down-projection
        //     Test M = 19, 64, 77, 130; K = 3072 & 12288; R = 16, 32, 48, 64, 192 (2D & 3D).
        {
            let bf16_ordered = |bits: u16| -> i32 {
                if (bits & 0x8000) != 0 {
                    -((bits & 0x7fff) as i32)
                } else {
                    bits as i32
                }
            };

            for (mk_idx, &(m, k)) in [
                (19i64, 3072i64),
                (64, 3072),
                (77, 3072),
                (130, 3072),
                (19, 12288),
                (64, 12288),
                (77, 12288),
                (130, 12288),
            ]
            .iter()
            .enumerate()
            {
                let sb = 4200 + (mk_idx as u64) * 32;
                let x = MxArray::random_normal_seeded(
                    &[1, m, k],
                    0.0,
                    0.5,
                    Some(DType::BFloat16),
                    sb + 1,
                )
                .unwrap();
                let (xq, x_sa) = quantize_t64_gpu_ref(&x);
                let groups = k / 64;
                // Pre-reshape quantized activations into exact 64-group FP32 tensors so
                // `(xq_g @ down_g) * sa_g` matches the kernel's exact FP32 accumulation order
                // without TF32 truncation of `x_sa`.
                let xq_g = xq
                    .slice_axis(0, 0, m)
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .reshape(&[m, groups, 64])
                    .unwrap()
                    .transpose(Some(&[1, 0, 2]))
                    .unwrap();
                let sa_g = x_sa
                    .slice_axis(1, 0, m)
                    .unwrap()
                    .reshape(&[groups, m, 1])
                    .unwrap();
                let down_std = 0.35 / (k as f64).sqrt();

                for (r_idx, &r) in [16i64, 32, 48, 64, 192].iter().enumerate() {
                    let down_t = MxArray::random_normal_seeded(
                        &[k, r],
                        0.0,
                        down_std,
                        Some(DType::BFloat16),
                        sb + 2 + r_idx as u64,
                    )
                    .unwrap();
                    let dn_g = down_t
                        .astype(DType::Float32)
                        .unwrap()
                        .reshape(&[groups, 64, r])
                        .unwrap();
                    let ref_2d = xq_g
                        .matmul(&dn_g)
                        .unwrap()
                        .mul(&sa_g)
                        .unwrap()
                        .sum(Some(&[0]), Some(false))
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap();

                    let use_2d = (mk_idx + r_idx) % 2 == 1;
                    let (out_shape_i32, expected_shape, ref_bf16) = if use_2d {
                        (vec![m as i32, r as i32], vec![m, r], ref_2d)
                    } else {
                        (
                            vec![1i32, m as i32, r as i32],
                            vec![1, m, r],
                            ref_2d.reshape(&[1, m, r]).unwrap(),
                        )
                    };

                    let got = unsafe {
                        let ptr = mlx_sys::mlx_qwen_image_int8_lora_down_nax(
                            xq.as_raw_ptr().cast_const(),
                            x_sa.as_raw_ptr().cast_const(),
                            down_t.as_raw_ptr().cast_const(),
                            m as i32,
                            out_shape_i32.len() as i32,
                            out_shape_i32.as_ptr(),
                        );
                        assert!(
                            !ptr.is_null(),
                            "int8_lora_down_nax returned null (M={m}, K={k}, R={r}, ndim={})",
                            out_shape_i32.len()
                        );
                        MxArray::from_handle(ptr, "int8_lora_down_nax").unwrap()
                    };
                    assert_eq!(got.shape().unwrap().as_ref(), expected_shape.as_slice());
                    assert_eq!(got.dtype().unwrap(), DType::BFloat16);

                    let diff = max_abs_diff(&ref_bf16, &got);
                    assert!(
                        diff <= 0.01,
                        "int8_lora_down_nax mismatch (M={m}, K={k}, R={r}): max_abs_diff={diff}"
                    );

                    // Verify 0-1 BF16 ULP parity on non-near-zero elements.
                    let ref_bits = ref_bf16.to_uint16_native().unwrap();
                    let got_bits = got.to_uint16_native().unwrap();
                    let ref_vals = ref_bf16
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32_vec()
                        .unwrap();
                    for i in 0..ref_bits.len() {
                        if ref_vals[i].abs() >= 1e-2 {
                            let ulp = (bf16_ordered(ref_bits[i]) - bf16_ordered(got_bits[i])).abs();
                            assert!(
                                ulp <= 1,
                                "int8_lora_down_nax ULP mismatch (M={m}, K={k}, R={r}) at {i}: ref_bits=0x{:04x} got_bits=0x{:04x} ulp={ulp}",
                                ref_bits[i],
                                got_bits[i]
                            );
                        }
                    }
                }
            }

            // Contract miss checks: non-multiple-of-16 rank & orig_m=0 must return null cleanly.
            let x_bad = MxArray::random_normal_seeded(
                &[1, 77, 3072],
                0.0,
                0.5,
                Some(DType::BFloat16),
                4499,
            )
            .unwrap();
            let (xq_bad, sa_bad) = quantize_t64_gpu_ref(&x_bad);
            let dn_r24 = MxArray::zeros(&[3072, 24], Some(DType::BFloat16)).unwrap();
            let dn_r64 = MxArray::zeros(&[3072, 64], Some(DType::BFloat16)).unwrap();
            unsafe {
                assert!(
                    mlx_sys::mlx_qwen_image_int8_lora_down_nax(
                        xq_bad.as_raw_ptr().cast_const(),
                        sa_bad.as_raw_ptr().cast_const(),
                        dn_r24.as_raw_ptr().cast_const(),
                        77,
                        3,
                        [1, 77, 24].as_ptr(),
                    )
                    .is_null(),
                    "R=24 non-mult-16 must decline int8_lora_down_nax"
                );
                assert!(
                    mlx_sys::mlx_qwen_image_int8_lora_down_nax(
                        xq_bad.as_raw_ptr().cast_const(),
                        sa_bad.as_raw_ptr().cast_const(),
                        dn_r64.as_raw_ptr().cast_const(),
                        0,
                        3,
                        [1, 0, 64].as_ptr(),
                    )
                    .is_null(),
                    "orig_m=0 must decline int8_lora_down_nax"
                );
            }
        }

        // 6c. End-to-end zero-BF16 mini-MLP:
        //     fc1 (Q8 or Q6_K + LoRA + gelu_i8out emit_bf16=false) ->
        //     fc2 (Q8 + LoRA via int8_lora_down_nax + bm64_lora) vs explicit BF16 reference.
        {
            let (d, h_dim, r) = (256usize, 512usize, 64usize);
            let fc1_q8 = mk_nonzero_q8(h_dim, d, 4501);
            let fc1_q6 = mk_nonzero_kquant("q6k", h_dim, d, 4502);
            let fc2_q8 = mk_nonzero_q8(d, h_dim, 4503);

            let bias1 = MxArray::random_normal_seeded(
                &[h_dim as i64],
                0.0,
                0.1,
                Some(DType::BFloat16),
                4504,
            )
            .unwrap();
            let bias2 =
                MxArray::random_normal_seeded(&[d as i64], 0.0, 0.1, Some(DType::BFloat16), 4505)
                    .unwrap();
            let down1_t = MxArray::random_normal_seeded(
                &[d as i64, r as i64],
                0.0,
                0.05,
                Some(DType::BFloat16),
                4506,
            )
            .unwrap();
            let up1 = MxArray::random_normal_seeded(
                &[h_dim as i64, r as i64],
                0.0,
                0.05,
                Some(DType::BFloat16),
                4507,
            )
            .unwrap();
            let down2_t = MxArray::random_normal_seeded(
                &[h_dim as i64, r as i64],
                0.0,
                0.04,
                Some(DType::BFloat16),
                4508,
            )
            .unwrap();
            let up2 = MxArray::random_normal_seeded(
                &[d as i64, r as i64],
                0.0,
                0.05,
                Some(DType::BFloat16),
                4509,
            )
            .unwrap();

            let w1_q8_t = fc1_q8
                .dequantized_weight()
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .transpose(None)
                .unwrap();
            let w2_q8_t = fc2_q8
                .dequantized_weight()
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .transpose(None)
                .unwrap();
            let b1_f32 = bias1.astype(DType::Float32).unwrap();
            let b2_f32 = bias2.astype(DType::Float32).unwrap();
            let d1_f32 = down1_t.astype(DType::Float32).unwrap();
            let u1_t_f32 = up1.astype(DType::Float32).unwrap().transpose(None).unwrap();
            let d2_f32 = down2_t.astype(DType::Float32).unwrap();
            let u2_t_f32 = up2.astype(DType::Float32).unwrap().transpose(None).unwrap();

            for &m in &[77i64, 130i64] {
                let x = MxArray::random_normal_seeded(
                    &[1, m, d as i64],
                    0.0,
                    0.5,
                    Some(DType::BFloat16),
                    4520 + m as u64,
                )
                .unwrap();
                let x_f32 = x.astype(DType::Float32).unwrap();
                let (xq_in, sa_in) = quantize_t64_gpu_ref(&x);

                for &fc1_is_q8 in &[true, false] {
                    // Explicit BF16 reference MLP:
                    // y1_ref = gelu(fc1_base(x) + (x @ down1_t) @ up1^T + bias1) [BF16]
                    // y2_ref = fc2_base(y1_ref) + (y1_ref @ down2_t) @ up2^T + bias2 [BF16]
                    let fc1_base_f32 = if fc1_is_q8 {
                        x_f32.matmul(&w1_q8_t).unwrap()
                    } else {
                        fc1_q6.forward(&x).unwrap().astype(DType::Float32).unwrap()
                    };
                    let fc1_lora_f32 = x_f32.matmul(&d1_f32).unwrap().matmul(&u1_t_f32).unwrap();
                    let y1_ref = Activations::gelu(
                        &fc1_base_f32
                            .add(&fc1_lora_f32)
                            .unwrap()
                            .add(&b1_f32)
                            .unwrap(),
                    )
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                    let y1_f32 = y1_ref.astype(DType::Float32).unwrap();
                    let y2_ref = y1_f32
                        .matmul(&w2_q8_t)
                        .unwrap()
                        .add(&y1_f32.matmul(&d2_f32).unwrap().matmul(&u2_t_f32).unwrap())
                        .unwrap()
                        .add(&b2_f32)
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap();

                    // Fused zero-BF16 Wave 3.5 MLP:
                    let (xq_mid, sa_mid) = if fc1_is_q8 {
                        let h1 = unsafe {
                            let ptr = mlx_sys::mlx_qwen_image_int8_lora_down_nax(
                                xq_in.as_raw_ptr().cast_const(),
                                sa_in.as_raw_ptr().cast_const(),
                                down1_t.as_raw_ptr().cast_const(),
                                m as i32,
                                3,
                                [1, m as i32, r as i32].as_ptr(),
                            );
                            assert!(!ptr.is_null(), "mini-MLP fc1 int8_lora_down_nax null");
                            MxArray::from_handle(ptr, "mini_mlp_h1").unwrap()
                        };
                        let (mut oxq, mut osa) = (std::ptr::null_mut(), std::ptr::null_mut());
                        let ok = unsafe {
                            mlx_sys::mlx_qwen4_tiled64_q8_prefill_int8_gelu_i8out(
                                xq_in.as_raw_ptr().cast_const(),
                                sa_in.as_raw_ptr().cast_const(),
                                fc1_q8.plane0().as_raw_ptr().cast_const(),
                                fc1_q8.meta().as_raw_ptr().cast_const(),
                                bias1.as_raw_ptr().cast_const(),
                                h1.as_raw_ptr().cast_const(),
                                up1.as_raw_ptr().cast_const(),
                                m as i32,
                                0,
                                std::ptr::null(),
                                false,
                                std::ptr::null_mut(),
                                &mut oxq,
                                &mut osa,
                            )
                        };
                        assert!(ok && !oxq.is_null() && !osa.is_null());
                        (
                            MxArray::from_handle(oxq, "mini_mlp_xq_mid").unwrap(),
                            MxArray::from_handle(osa, "mini_mlp_sa_mid").unwrap(),
                        )
                    } else {
                        let h1 = x.matmul(&down1_t).unwrap();
                        let (mut oxq, mut osa) = (std::ptr::null_mut(), std::ptr::null_mut());
                        let rc = unsafe {
                            mlx_sys::mlx_kquant_matmul_gelu_i8out(
                                x.as_raw_ptr().cast_const(),
                                fc1_q6.get_weight().as_raw_ptr().cast_const(),
                                fc1_q6.get_scales().as_raw_ptr().cast_const(),
                                fc1_q6.get_biases().unwrap().as_raw_ptr().cast_const(),
                                bias1.as_raw_ptr().cast_const(),
                                h1.as_raw_ptr().cast_const(),
                                up1.as_raw_ptr().cast_const(),
                                0,
                                false,
                                std::ptr::null_mut(),
                                &mut oxq,
                                &mut osa,
                            )
                        };
                        assert_eq!(rc, 1);
                        assert!(!oxq.is_null() && !osa.is_null());
                        (
                            MxArray::from_handle(oxq, "mini_mlp_kq_xq_mid").unwrap(),
                            MxArray::from_handle(osa, "mini_mlp_kq_sa_mid").unwrap(),
                        )
                    };

                    let h2 = unsafe {
                        let ptr = mlx_sys::mlx_qwen_image_int8_lora_down_nax(
                            xq_mid.as_raw_ptr().cast_const(),
                            sa_mid.as_raw_ptr().cast_const(),
                            down2_t.as_raw_ptr().cast_const(),
                            m as i32,
                            3,
                            [1, m as i32, r as i32].as_ptr(),
                        );
                        assert!(!ptr.is_null(), "mini-MLP fc2 int8_lora_down_nax null");
                        MxArray::from_handle(ptr, "mini_mlp_h2").unwrap()
                    };
                    let y2_got = unsafe {
                        let ptr = mlx_sys::mlx_qwen4_tiled64_q8_prefill_int8_lora(
                            xq_mid.as_raw_ptr().cast_const(),
                            sa_mid.as_raw_ptr().cast_const(),
                            fc2_q8.plane0().as_raw_ptr().cast_const(),
                            fc2_q8.meta().as_raw_ptr().cast_const(),
                            bias2.as_raw_ptr().cast_const(),
                            h2.as_raw_ptr().cast_const(),
                            up2.as_raw_ptr().cast_const(),
                            m as i32,
                            3,
                            [1, m as i32, d as i32].as_ptr(),
                            4,
                        );
                        assert!(!ptr.is_null(), "mini-MLP fc2 bm64_lora null");
                        MxArray::from_handle(ptr, "mini_mlp_y2").unwrap()
                    };

                    assert_eq!(y2_got.shape().unwrap().as_ref(), &[1, m, d as i64]);
                    let diff = max_abs_diff(&y2_ref, &y2_got);
                    assert!(
                        diff < 0.15,
                        "mini-MLP zero-BF16 mismatch (fc1_q8={fc1_is_q8}, M={m}): max_abs_diff={diff}"
                    );
                }
            }
        }
    }

    // =========================================================================
    // Universal M1-M5 Wave 3 kernels (always run on Metal)
    // =========================================================================

    // 7. mlx_qwen_image_ln_mod_i8 & mlx_qwen_image_gated_add_ln_mod_i8 (S=77, M_pad=96, target_len=50)
    {
        let (s, m_pad, c, target_len) = (77i64, 96i64, 3072i64, 50i64);
        let eps = 1e-6_f32;
        let x = MxArray::random_normal_seeded(&[1, s, c], 0.0, 1.0, Some(DType::BFloat16), 4101)
            .unwrap();
        let delta =
            MxArray::random_normal_seeded(&[1, s, c], 0.0, 0.7, Some(DType::BFloat16), 4102)
                .unwrap();
        let gt = MxArray::random_normal_seeded(&[1, 1, c], 0.5, 0.3, Some(DType::BFloat16), 4103)
            .unwrap();
        let g0 = MxArray::random_normal_seeded(&[1, 1, c], 0.2, 0.3, Some(DType::BFloat16), 4104)
            .unwrap();
        let st = MxArray::random_normal_seeded(&[1, 1, c], 0.0, 0.25, Some(DType::BFloat16), 4105)
            .unwrap();
        let sht = MxArray::random_normal_seeded(&[1, 1, c], 0.0, 0.25, Some(DType::BFloat16), 4106)
            .unwrap();
        let s0 = MxArray::random_normal_seeded(&[1, 1, c], 0.0, 0.25, Some(DType::BFloat16), 4107)
            .unwrap();
        let sh0 = MxArray::random_normal_seeded(&[1, 1, c], 0.0, 0.25, Some(DType::BFloat16), 4108)
            .unwrap();

        // 7a. mlx_qwen_image_ln_mod_i8 vs mlx_qwen_image_ln_mod + quantize
        let ref_m = unsafe {
            let ptr = mlx_sys::mlx_qwen_image_ln_mod(
                x.as_raw_ptr().cast_const(),
                st.as_raw_ptr().cast_const(),
                sht.as_raw_ptr().cast_const(),
                s0.as_raw_ptr().cast_const(),
                sh0.as_raw_ptr().cast_const(),
                target_len,
                eps,
                true,
            );
            assert!(!ptr.is_null());
            MxArray::from_handle(ptr, "ln_mod_ref").unwrap()
        };
        let ref_m_bits = ref_m.to_uint16_native().unwrap();
        let (ref_xq_v, ref_sa_bits) = if has_nax {
            let (rq, rsa) = quantize_t64_gpu_ref(&ref_m);
            (
                rq.to_int8().unwrap(),
                rsa.to_float32_vec()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect(),
            )
        } else {
            quantize_t64_cpu_ref(&ref_m)
        };

        for &want_m in &[true, false] {
            let (mut om_ptr, mut oxq_ptr, mut osa_ptr) = (
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
            let ok = unsafe {
                mlx_sys::mlx_qwen_image_ln_mod_i8(
                    x.as_raw_ptr().cast_const(),
                    st.as_raw_ptr().cast_const(),
                    sht.as_raw_ptr().cast_const(),
                    s0.as_raw_ptr().cast_const(),
                    sh0.as_raw_ptr().cast_const(),
                    target_len,
                    eps,
                    true,
                    if want_m {
                        std::ptr::addr_of_mut!(om_ptr)
                    } else {
                        std::ptr::null_mut()
                    },
                    &mut oxq_ptr,
                    &mut osa_ptr,
                )
            };
            assert!(
                ok && !oxq_ptr.is_null() && !osa_ptr.is_null(),
                "ln_mod_i8(want_m={want_m}) failed"
            );
            if want_m {
                assert!(!om_ptr.is_null());
                let got_m = MxArray::from_handle(om_ptr, "ln_mod_i8_m").unwrap();
                assert_eq!(
                    got_m.to_uint16_native().unwrap(),
                    ref_m_bits,
                    "ln_mod_i8 out_m must match ln_mod BIT-FOR-BIT"
                );
            }
            let got_xq = MxArray::from_handle(oxq_ptr, "ln_mod_i8_xq").unwrap();
            let got_sa = MxArray::from_handle(osa_ptr, "ln_mod_i8_sa").unwrap();
            assert_i8_quant_bit_exact(
                &got_xq,
                &got_sa,
                &ref_xq_v,
                &ref_sa_bits,
                s,
                m_pad,
                c,
                &format!("ln_mod_i8(want_m={want_m})"),
            );
        }

        // 7b. mlx_qwen_image_gated_add_ln_mod_i8 vs mlx_qwen_image_gated_add_ln_mod + quantize
        let (ref_h, ref_gm) = unsafe {
            let (mut rh, mut rm) = (std::ptr::null_mut(), std::ptr::null_mut());
            assert!(mlx_sys::mlx_qwen_image_gated_add_ln_mod(
                x.as_raw_ptr().cast_const(),
                delta.as_raw_ptr().cast_const(),
                std::ptr::null(),
                gt.as_raw_ptr().cast_const(),
                g0.as_raw_ptr().cast_const(),
                st.as_raw_ptr().cast_const(),
                sht.as_raw_ptr().cast_const(),
                s0.as_raw_ptr().cast_const(),
                sh0.as_raw_ptr().cast_const(),
                target_len,
                eps,
                true,
                &mut rh,
                &mut rm,
            ));
            (
                MxArray::from_handle(rh, "ga_ref_h").unwrap(),
                MxArray::from_handle(rm, "ga_ref_m").unwrap(),
            )
        };
        let ref_h_bits = ref_h.to_uint16_native().unwrap();
        let ref_gm_bits = ref_gm.to_uint16_native().unwrap();
        let (ref_gxq_v, ref_gsa_bits) = if has_nax {
            let (rq, rsa) = quantize_t64_gpu_ref(&ref_gm);
            (
                rq.to_int8().unwrap(),
                rsa.to_float32_vec()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect(),
            )
        } else {
            quantize_t64_cpu_ref(&ref_gm)
        };

        for &(want_h, want_m) in &[(true, true), (true, false), (false, true), (false, false)] {
            let (mut oh_ptr, mut om_ptr, mut oxq_ptr, mut osa_ptr) = (
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
            let ok = unsafe {
                mlx_sys::mlx_qwen_image_gated_add_ln_mod_i8(
                    x.as_raw_ptr().cast_const(),
                    delta.as_raw_ptr().cast_const(),
                    std::ptr::null(),
                    gt.as_raw_ptr().cast_const(),
                    g0.as_raw_ptr().cast_const(),
                    st.as_raw_ptr().cast_const(),
                    sht.as_raw_ptr().cast_const(),
                    s0.as_raw_ptr().cast_const(),
                    sh0.as_raw_ptr().cast_const(),
                    target_len,
                    eps,
                    true,
                    if want_h {
                        std::ptr::addr_of_mut!(oh_ptr)
                    } else {
                        std::ptr::null_mut()
                    },
                    if want_m {
                        std::ptr::addr_of_mut!(om_ptr)
                    } else {
                        std::ptr::null_mut()
                    },
                    &mut oxq_ptr,
                    &mut osa_ptr,
                )
            };
            assert!(
                ok && !oxq_ptr.is_null() && !osa_ptr.is_null(),
                "gated_add_ln_mod_i8(h={want_h}, m={want_m}) failed"
            );
            if want_h {
                assert!(!oh_ptr.is_null());
                let got_h = MxArray::from_handle(oh_ptr, "ga_i8_h").unwrap();
                assert_eq!(
                    got_h.to_uint16_native().unwrap(),
                    ref_h_bits,
                    "gated_add_ln_mod_i8(h={want_h}, m={want_m}) out_h bit mismatch"
                );
            }
            if want_m {
                assert!(!om_ptr.is_null());
                let got_m = MxArray::from_handle(om_ptr, "ga_i8_m").unwrap();
                assert_eq!(
                    got_m.to_uint16_native().unwrap(),
                    ref_gm_bits,
                    "gated_add_ln_mod_i8(h={want_h}, m={want_m}) out_m bit mismatch"
                );
            }
            let got_xq = MxArray::from_handle(oxq_ptr, "ga_i8_xq").unwrap();
            let got_sa = MxArray::from_handle(osa_ptr, "ga_i8_sa").unwrap();
            assert_i8_quant_bit_exact(
                &got_xq,
                &got_sa,
                &ref_gxq_v,
                &ref_gsa_bits,
                s,
                m_pad,
                c,
                &format!("gated_add_ln_mod_i8(h={want_h},m={want_m})"),
            );
        }
    }

    // 8. mlx_qwen_image_vae_rmsnorm_silu (upgraded uint4 + buffer donation safety)
    for (c_idx, &c) in [96i64, 192, 384, 100].iter().enumerate() {
        let sb = 4200 + (c_idx as u64) * 20;
        let shape = [1i64, 7, 11, c];
        let x =
            MxArray::random_normal_seeded(&shape, 0.0, 0.7, Some(DType::BFloat16), sb + 1).unwrap();
        let gamma =
            MxArray::random_normal_seeded(&[c], 1.0, 0.25, Some(DType::BFloat16), sb + 2).unwrap();
        let residual =
            MxArray::random_normal_seeded(&shape, 0.0, 0.5, Some(DType::BFloat16), sb + 3).unwrap();
        let eps_rms = 1e-24_f32 / (c as f32);
        let x_bits_before = x.to_uint16_native().unwrap();

        for &(apply_silu, with_res, emit_h) in &[
            (false, false, false),
            (true, false, false),
            (false, true, false),
            (true, true, false),
            (true, true, true),
        ] {
            let ref_h = if with_res {
                x.add(&residual).unwrap()
            } else {
                x.clone()
            };
            let ref_norm = RMSNorm::from_weight(&gamma, Some(eps_rms as f64))
                .unwrap()
                .forward(&ref_h)
                .unwrap();
            let ref_out = if apply_silu {
                Activations::silu(&ref_norm).unwrap()
            } else {
                ref_norm
            };
            let res_ptr = if with_res {
                residual.as_raw_ptr().cast_const()
            } else {
                std::ptr::null()
            };

            // (a) Shared `x` (kept alive): must NOT mutate `x` in-place
            let (mut oh_s, mut on_s) = (std::ptr::null_mut(), std::ptr::null_mut());
            let ok_s = unsafe {
                mlx_sys::mlx_qwen_image_vae_rmsnorm_silu(
                    x.as_raw_ptr().cast_const(),
                    gamma.as_raw_ptr().cast_const(),
                    std::ptr::null(),
                    res_ptr,
                    eps_rms,
                    apply_silu,
                    if emit_h {
                        std::ptr::addr_of_mut!(oh_s)
                    } else {
                        std::ptr::null_mut()
                    },
                    &mut on_s,
                )
            };
            assert!(
                ok_s && !on_s.is_null(),
                "vae_rmsnorm_silu shared failed (C={c}, silu={apply_silu}, res={with_res}, h={emit_h})"
            );
            let got_n_shared = MxArray::from_handle(on_s, "vae_rms_shared_n").unwrap();
            let got_h_shared = if emit_h {
                assert!(!oh_s.is_null());
                Some(MxArray::from_handle(oh_s, "vae_rms_shared_h").unwrap())
            } else {
                None
            };

            let dn = max_abs_diff(&ref_out, &got_n_shared);
            assert!(
                dn < 0.05,
                "vae_rmsnorm_silu mismatch (C={c}, silu={apply_silu}, res={with_res}, h={emit_h}): {dn}"
            );
            if let Some(ref gh) = got_h_shared {
                let dh = max_abs_diff(&ref_h, gh);
                assert!(
                    dh < 0.05,
                    "vae_rmsnorm_silu out_h mismatch (C={c}, silu={apply_silu}, res={with_res}): {dh}"
                );
            }
            assert_eq!(
                x.to_uint16_native().unwrap(),
                x_bits_before,
                "vae_rmsnorm_silu corrupted shared x (C={c}, silu={apply_silu}, res={with_res}, h={emit_h})"
            );

            // (b) Consumed/donatable `x` (refcount == 1 when evaluated): must match shared BIT-FOR-BIT
            let (got_h_donated, got_n_donated) = {
                let x_owned = MxArray::from_bfloat16(&x_bits_before, &shape).unwrap();
                x_owned.eval();
                let (mut oh_d, mut on_d) = (std::ptr::null_mut(), std::ptr::null_mut());
                let ok_d = unsafe {
                    mlx_sys::mlx_qwen_image_vae_rmsnorm_silu(
                        x_owned.as_raw_ptr().cast_const(),
                        gamma.as_raw_ptr().cast_const(),
                        std::ptr::null(),
                        res_ptr,
                        eps_rms,
                        apply_silu,
                        if emit_h {
                            std::ptr::addr_of_mut!(oh_d)
                        } else {
                            std::ptr::null_mut()
                        },
                        &mut on_d,
                    )
                };
                assert!(ok_d && !on_d.is_null());
                drop(x_owned);
                let gn = MxArray::from_handle(on_d, "vae_rms_donated_n").unwrap();
                let gh = if emit_h {
                    assert!(!oh_d.is_null());
                    Some(MxArray::from_handle(oh_d, "vae_rms_donated_h").unwrap())
                } else {
                    None
                };
                (gh, gn)
            };
            assert_eq!(
                got_n_donated.to_uint16_native().unwrap(),
                got_n_shared.to_uint16_native().unwrap(),
                "vae_rmsnorm_silu donated out_norm mismatch (C={c}, silu={apply_silu}, res={with_res}, h={emit_h})"
            );
            if let (Some(gh_d), Some(gh_s)) = (&got_h_donated, &got_h_shared) {
                assert_eq!(
                    gh_d.to_uint16_native().unwrap(),
                    gh_s.to_uint16_native().unwrap(),
                    "vae_rmsnorm_silu donated out_h mismatch (C={c}, silu={apply_silu}, res={with_res})"
                );
            }
        }
    }
}

#[test]
#[cfg(target_os = "macos")]
fn metal_splash_q8_int8_disabled_precision_plan_fallback() {
    use mlx_core::models::quantized_linear::{
        LinearProj, SplashTiled64Q8Linear, qwen_image_q8_int8_act_enabled,
        splash_q8_int8_prefill_available, try_prepare_splash_q8_int8,
    };
    use mlx_core::models::qwen4_exp::precision::{
        Plan, cpp_int8_prefill_disabled, cpp_nax_disabled, with_plan,
    };
    use mlx_core::nn::Activations;

    if !mlx_core::accelerator::metal_ops_available()
        || !mlx_core::accelerator::caps().metal_nax
        || !unsafe { mlx_sys::mlx_qwen4_tiled64_q8_bias_epilogue_supported() }
    {
        return;
    }

    let make_q8_and_ref = |out_f: usize, in_f: usize, rank: usize, seed: u32| {
        let groups = in_f / 32;
        let mut w_u32 = vec![0u32; out_f * (in_f / 4)];
        let mut sc_f32 = vec![0.0_f32; out_f * groups];
        for row in 0..out_f {
            for g in 0..groups {
                sc_f32[row * groups + g] =
                    0.0006 + 0.0001 * (((row * 7 + g * 13 + seed as usize) % 5) as f32);
                for j in 0..32 {
                    let col = g * 32 + j;
                    let q_i8 = (((row * 31 + col * 17 + seed as usize) % 101) as i32 - 50) as i8;
                    let q_u8 = (q_i8 as u8) ^ 0x80;
                    let word_idx = row * (in_f / 4) + (col / 4);
                    w_u32[word_idx] |= (q_u8 as u32) << ((col % 4) * 8);
                }
            }
        }
        let bias_f32: Vec<f32> = (0..out_f)
            .map(|i| ((i as f32 * 0.13 + seed as f32).sin()) * 0.03)
            .collect();
        let w = MxArray::from_uint32(&w_u32, &[out_f as i64, (in_f / 4) as i64]).unwrap();
        let sc = MxArray::from_float32(&sc_f32, &[out_f as i64, groups as i64])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let b = MxArray::from_float32(&bias_f32, &[out_f as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let mut pending = Vec::new();
        let sq8 = SplashTiled64Q8Linear::try_repack_from_q8_deferred(
            &w,
            &sc,
            Some(b.clone()),
            &mut pending,
        )
        .unwrap()
        .expect("Metal NAX should repack tileable Q8_0");
        let refs: Vec<&MxArray> = pending.iter().collect();
        MxArray::eval_arrays_with_context(&refs, "test_plan_fallback_q8").unwrap();
        let w_dense = sq8
            .dequantized_weight()
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let s_d = 0.15 / (in_f as f32).sqrt();
        let s_u = 0.15 / (rank as f32).sqrt();
        let down = MxArray::from_float32(
            &(0..rank * in_f)
                .map(|i| ((i as f32 * 0.017 + seed as f32).sin()) * s_d)
                .collect::<Vec<_>>(),
            &[rank as i64, in_f as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let up = MxArray::from_float32(
            &(0..out_f * rank)
                .map(|i| ((i as f32 * 0.029 + seed as f32).cos()) * s_u)
                .collect::<Vec<_>>(),
            &[out_f as i64, rank as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let adapter = LoraWeights::new(down, up, 0.25).unwrap();
        let q8_lin = LoraLinear::with_lora(LinearProj::SplashTiled64Q8(sq8), Some(adapter.clone()));
        let ref_lin = LoraLinear::with_lora(
            LinearProj::Standard(Linear::from_weights(&w_dense, Some(&b)).unwrap()),
            Some(adapter),
        );
        (q8_lin, ref_lin)
    };

    let (m, d, h_dim, rank) = (77usize, 128usize, 256usize, 16usize);
    let (fc1_q8, fc1_ref) = make_q8_and_ref(h_dim, d, rank, 17);
    let (fc2_q8, fc2_ref) = make_q8_and_ref(d, h_dim, rank, 31);

    let x = MxArray::from_float32(
        &(0..m * d)
            .map(|i| ((i as f32 * 0.043).sin()) * 0.5)
            .collect::<Vec<_>>(),
        &[1, m as i64, d as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();

    let ref_mid = Activations::gelu(&fc1_ref.forward(&x).unwrap()).unwrap();
    let ref_out_v = fc2_ref
        .forward(&ref_mid)
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();

    // Thread-local precision plan: keep NAX enabled while disabling INT8 prefill activations.
    let nax_no_int8 = Plan::DEFAULT_FAST.without(Plan::INT8_PREFILL_ACT);
    let fallback_out_v = with_plan(nax_no_int8, || {
        assert!(!cpp_nax_disabled(), "NAX must stay enabled");
        assert!(
            cpp_int8_prefill_disabled(),
            "INT8 prefill must be disabled by plan"
        );
        assert!(!splash_q8_int8_prefill_available());
        assert!(!unsafe { mlx_sys::mlx_qwen4_tiled64_q8_prefill_int8_supported(false, false) });
        assert!(!unsafe { mlx_sys::mlx_qwen4_tiled64_q8_prefill_int8_supported(true, false) });
        assert!(!unsafe { mlx_sys::mlx_qwen4_tiled64_q8_prefill_int8_supported(true, true) });
        assert!(try_prepare_splash_q8_int8(&x).unwrap().is_none());

        let mid = Activations::gelu(&fc1_q8.forward(&x).unwrap()).unwrap();
        fc2_q8
            .forward(&mid)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap()
    });

    assert_eq!(ref_out_v.len(), fallback_out_v.len());
    let max_diff = ref_out_v
        .iter()
        .zip(fallback_out_v.iter())
        .map(|(a, b)| {
            assert!(a.is_finite() && b.is_finite(), "non-finite: {a} vs {b}");
            (a - b).abs()
        })
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 5e-2,
        "SplashTiled64Q8 + LoRA INT8-disabled BF16 fallback mismatch: max_diff={max_diff}"
    );

    // Scoped guard must restore cleanly; DEFAULT_FAST re-enables INT8 prefill when env allows.
    with_plan(Plan::DEFAULT_FAST, || {
        if qwen_image_q8_int8_act_enabled()
            && unsafe { mlx_sys::mlx_qwen4_tiled64_q8_prefill_int8_supported(false, false) }
        {
            assert!(splash_q8_int8_prefill_available());
            assert!(try_prepare_splash_q8_int8(&x).unwrap().is_some());
            let mid = Activations::gelu(&fc1_q8.forward(&x).unwrap()).unwrap();
            let fast_out_v = fc2_q8
                .forward(&mid)
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let fast_diff = fast_out_v
                .iter()
                .zip(fallback_out_v.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                fast_diff < 1e-1,
                "DEFAULT_FAST INT8 vs BF16 fallback diverged: fast_diff={fast_diff}"
            );
        }
    });
}

#[test]
fn splash_q8_fresh_process_honors_mlx_qwen4_plan_without_qwen4_init() {
    use mlx_core::models::quantized_linear::{
        SplashTiled64Q8Linear, splash_q8_int8_prefill_available, try_prepare_splash_q8_int8,
    };
    use mlx_core::models::qwen4_exp::precision::{
        Plan, cpp_int8_prefill_disabled, cpp_nax_disabled, with_plan,
    };
    use mlx_core::nn::Activations;

    const CHILD_ENV: &str = "MLX_QWEN_IMAGE_FRESH_PLAN_CHILD";

    let make_q8_inputs = || {
        let (out_f, in_f) = (128usize, 128usize);
        let groups = in_f / 32;
        let mut w_u32 = vec![0u32; out_f * (in_f / 4)];
        let mut sc_f32 = vec![0.0_f32; out_f * groups];
        for row in 0..out_f {
            for g in 0..groups {
                sc_f32[row * groups + g] = 0.0007 + 0.0001 * (((row * 7 + g * 13) % 5) as f32);
                for j in 0..32 {
                    let col = g * 32 + j;
                    let q_i8 = (((row * 31 + col * 17) % 101) as i32 - 50) as i8;
                    let q_u8 = (q_i8 as u8) ^ 0x80;
                    let word_idx = row * (in_f / 4) + (col / 4);
                    w_u32[word_idx] |= (q_u8 as u32) << ((col % 4) * 8);
                }
            }
        }
        let bias_f32: Vec<f32> = (0..out_f)
            .map(|i| ((i as f32 * 0.13).sin()) * 0.03)
            .collect();
        let w = MxArray::from_uint32(&w_u32, &[out_f as i64, (in_f / 4) as i64]).unwrap();
        let sc = MxArray::from_float32(&sc_f32, &[out_f as i64, groups as i64])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let b = MxArray::from_float32(&bias_f32, &[out_f as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let m = 77usize;
        let x = MxArray::from_float32(
            &(0..m * in_f)
                .map(|i| ((i as f32 * 0.043).sin()) * 0.5)
                .collect::<Vec<_>>(),
            &[1, m as i64, in_f as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        (w, sc, b, x)
    };

    let assert_close = |got: &MxArray, expected: &MxArray, tol: f32, label: &str| {
        let gv = got
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let ev = expected
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        assert_eq!(gv.len(), ev.len());
        let max_diff = gv
            .iter()
            .zip(ev.iter())
            .map(|(a, b)| {
                assert!(
                    a.is_finite() && b.is_finite(),
                    "{label}: non-finite {a} vs {b}"
                );
                (a - b).abs()
            })
            .fold(0.0_f32, f32::max);
        assert!(max_diff <= tol, "{label}: max_diff={max_diff} > {tol}");
    };

    if let Ok(mode) = std::env::var(CHILD_ENV) {
        match mode.as_str() {
            "exact" => {
                // Fresh Qwen-Image-only process with `MLX_QWEN4_PLAN=exact` and NO Qwen4 init:
                // `splash_q8_int8_prefill_available()` must resolve `Plan::current()` into C++.
                assert!(
                    !splash_q8_int8_prefill_available(),
                    "MLX_QWEN4_PLAN=exact must disable Splash Q8 INT8 prefill without Qwen4 init"
                );
                assert!(
                    cpp_int8_prefill_disabled(),
                    "splash_q8_int8_prefill_available must sync INT8 disable from MLX_QWEN4_PLAN=exact"
                );
                assert!(
                    cpp_nax_disabled(),
                    "splash_q8_int8_prefill_available must sync NAX disable from MLX_QWEN4_PLAN=exact"
                );

                let (w, sc, b, x) = make_q8_inputs();
                assert!(try_prepare_splash_q8_int8(&x).unwrap().is_none());

                let mut pending = Vec::new();
                assert!(
                    SplashTiled64Q8Linear::try_repack_from_q8_deferred(
                        &w,
                        &sc,
                        Some(b.clone()),
                        &mut pending
                    )
                    .unwrap()
                    .is_none(),
                    "MLX_QWEN4_PLAN=exact disables NAX so try_repack_from_q8_deferred must decline"
                );

                // Even if a `SplashTiled64Q8Linear` instance already exists (e.g. built under
                // DEFAULT_FAST), direct `forward` / `forward_with_gelu_approx` under
                // `MLX_QWEN4_PLAN=exact` must run cleanly via non-NAX SIMD fallback, and
                // `forward_prequantized` must cleanly decline.
                if mlx_core::accelerator::metal_ops_available()
                    && mlx_core::accelerator::caps().metal_nax
                {
                    let prepared_in_fast = with_plan(Plan::DEFAULT_FAST, || {
                        let mut p = Vec::new();
                        let sq8 = SplashTiled64Q8Linear::try_repack_from_q8_deferred(
                            &w,
                            &sc,
                            Some(b.clone()),
                            &mut p,
                        )
                        .unwrap()?;
                        let refs: Vec<&MxArray> = p.iter().collect();
                        MxArray::eval_arrays_with_context(&refs, "test_fresh_plan_exact_q8")
                            .unwrap();
                        let pre = try_prepare_splash_q8_int8(&x).unwrap();
                        Some((sq8, pre))
                    });
                    if let Some((sq8, pre_opt)) = prepared_in_fast {
                        let w_dense = sq8
                            .dequantized_weight()
                            .unwrap()
                            .astype(DType::BFloat16)
                            .unwrap();
                        let ref_lin = Linear::from_weights(&w_dense, Some(&b)).unwrap();
                        let ref_out = ref_lin.forward(&x).unwrap();
                        let ref_gelu = Activations::gelu(&ref_out).unwrap();

                        let got_out = sq8.forward(&x).unwrap();
                        let got_gelu = sq8.forward_with_gelu_approx(&x).unwrap();
                        assert_close(&got_out, &ref_out, 5e-2, "fresh exact sq8.forward");
                        assert_close(
                            &got_gelu,
                            &ref_gelu,
                            5e-2,
                            "fresh exact sq8.forward_with_gelu_approx",
                        );
                        if let Some((xq, x_sa, rows, out_ndim)) = pre_opt {
                            assert!(
                                sq8.forward_prequantized(&xq, &x_sa, rows, out_ndim, false)
                                    .unwrap()
                                    .is_none(),
                                "forward_prequantized must decline under MLX_QWEN4_PLAN=exact"
                            );
                        }
                    }
                }
                return;
            }
            "no_int8_direct_forward" => {
                // Fresh process with `MLX_QWEN4_PLAN=-int8_prefill_act` (NAX enabled, INT8 off)
                // calling `SplashTiled64Q8Linear` directly without calling
                // `splash_q8_int8_prefill_available()` or `Plan::current()` first.
                let (w, sc, b, x) = make_q8_inputs();
                let mut pending = Vec::new();
                let sq8_opt = SplashTiled64Q8Linear::try_repack_from_q8_deferred(
                    &w,
                    &sc,
                    Some(b.clone()),
                    &mut pending,
                )
                .unwrap();
                assert!(
                    cpp_int8_prefill_disabled(),
                    "SplashTiled64Q8Linear must sync INT8 disable from MLX_QWEN4_PLAN=-int8_prefill_act"
                );
                assert!(
                    !cpp_nax_disabled(),
                    "MLX_QWEN4_PLAN=-int8_prefill_act must keep NAX enabled"
                );
                if let Some(sq8) = sq8_opt {
                    let refs: Vec<&MxArray> = pending.iter().collect();
                    MxArray::eval_arrays_with_context(&refs, "test_fresh_plan_no_int8_q8").unwrap();
                    let w_dense = sq8
                        .dequantized_weight()
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap();
                    let ref_lin = Linear::from_weights(&w_dense, Some(&b)).unwrap();
                    let ref_out = ref_lin.forward(&x).unwrap();
                    let got_out = sq8.forward(&x).unwrap();
                    assert_close(
                        &got_out,
                        &ref_out,
                        5e-2,
                        "fresh -int8_prefill_act sq8.forward",
                    );
                }
                assert!(!splash_q8_int8_prefill_available());
                assert!(try_prepare_splash_q8_int8(&x).unwrap().is_none());
                return;
            }
            other => panic!("unexpected {CHILD_ENV} mode: {other}"),
        }
    }

    let exe = std::env::current_exe().expect("current_exe");
    for (mode, plan_val) in [
        ("exact", "exact"),
        ("no_int8_direct_forward", "-int8_prefill_act"),
    ] {
        let output = std::process::Command::new(&exe)
            .args([
                "--exact",
                "models::qwen_image::splash_q8_fresh_process_honors_mlx_qwen4_plan_without_qwen4_init",
                "--nocapture",
            ])
            .env(CHILD_ENV, mode)
            .env("MLX_QWEN4_PLAN", plan_val)
            .env_remove("MLX_QWEN4_INT8_ACT")
            .env_remove("MLX_QWEN4_FORCE_NON_NAX")
            .env_remove("MLX_QWEN_IMAGE_INT8_ACT")
            .output()
            .expect("spawn fresh-plan child test");
        assert!(
            output.status.success(),
            "fresh-plan child ({mode}, MLX_QWEN4_PLAN={plan_val}) failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
#[ignore = "Profiles per-op Metal GPU timings on Apple Silicon"]
fn profile_qwen_image_metal_breakdown() {
    use mlx_core::array::scaled_dot_product_attention;
    use mlx_core::models::quantized_linear::{
        PreparedInt8Prefill, QuantizedLinear, SplashTiled64Q8Linear, try_prepare_splash_q8_int8,
    };
    use mlx_core::stream::WiredResidency;
    use std::io::Cursor;
    use std::time::Instant;

    let _wired = WiredResidency::new(WiredResidency::working_set_minus_pools);
    let _use = _wired.begin();

    let time_op = |warmup: usize, iters: usize, f: &mut dyn FnMut() -> MxArray| -> f64 {
        for _ in 0..warmup {
            let y = f();
            y.eval();
        }
        mlx_core::array::synchronize();
        let t0 = Instant::now();
        let mut outs = Vec::with_capacity(iters);
        for _ in 0..iters {
            let y = f();
            outs.push(y);
        }
        let refs: Vec<&MxArray> = outs.iter().collect();
        MxArray::eval_arrays_with_context(&refs, "bench").unwrap();
        mlx_core::array::synchronize();
        t0.elapsed().as_secs_f64() * 1e3 / (iters as f64)
    };

    eprintln!("\n=== 1. SDPA (B=1, H=24, D=128, BF16, mask=None) ===");
    for &s in &[4120i64, 7000i64, 8250i64] {
        let q = MxArray::random_normal_seeded(&[1, 24, s, 128], 0.0, 0.5, Some(DType::BFloat16), 1)
            .unwrap();
        let k = MxArray::random_normal_seeded(&[1, 24, s, 128], 0.0, 0.5, Some(DType::BFloat16), 2)
            .unwrap();
        let v = MxArray::random_normal_seeded(&[1, 24, s, 128], 0.0, 0.5, Some(DType::BFloat16), 3)
            .unwrap();
        q.eval();
        k.eval();
        v.eval();
        let scale = 1.0f64 / (128.0f64).sqrt();
        let ms = time_op(2, 6, &mut || {
            scaled_dot_product_attention(&q, &k, &v, scale, None).unwrap()
        });
        let flops = 4.0 * 24.0 * (s as f64) * (s as f64) * 128.0;
        eprintln!(
            "  SDPA S={s:4}: stock={ms:6.2}ms ({:5.1}TF, x60={:6.1}ms)",
            flops / (ms * 1e9),
            ms * 60.0,
        );
    }

    eprintln!("\n=== 2. Quantized GEMMs (Q8_0 Splash / Q6_K p128 / Q5_K p128 vs i8) ===");
    let mk_q8 = |n: usize, k: usize| -> SplashTiled64Q8Linear {
        let w = MxArray::zeros(&[n as i64, (k / 4) as i64], Some(DType::Uint32)).unwrap();
        let sc = MxArray::ones(&[n as i64, (k / 32) as i64], Some(DType::Float16)).unwrap();
        let b = MxArray::zeros(&[n as i64], Some(DType::BFloat16)).unwrap();
        let mut p = Vec::new();
        let sq8 = SplashTiled64Q8Linear::try_repack_from_q8_deferred(&w, &sc, Some(b), &mut p)
            .unwrap()
            .unwrap();
        let refs: Vec<&MxArray> = p.iter().collect();
        MxArray::eval_arrays_with_context(&refs, "prof_q8").unwrap();
        sq8
    };
    let mk_q6k_opt = |n: usize, k: usize, with_bias: bool| -> QuantizedLinear {
        let w = MxArray::zeros(&[n as i64, (k * 6 / 32) as i64], Some(DType::Uint32)).unwrap();
        let sc = MxArray::ones(&[n as i64, (k / 16) as i64], Some(DType::Int8)).unwrap();
        let d = MxArray::ones(&[n as i64, (k / 256) as i64], Some(DType::Float16)).unwrap();
        let b = if with_bias {
            Some(MxArray::zeros(&[n as i64], Some(DType::BFloat16)).unwrap())
        } else {
            None
        };
        let mut ql = QuantizedLinear::new(w, sc, Some(d), b, 16, 6, "q6k".to_string());
        assert!(ql.tile_kquant_layout().unwrap());
        ql
    };
    let mk_q5k_opt = |n: usize, k: usize, with_bias: bool| -> QuantizedLinear {
        let w = MxArray::zeros(&[n as i64, (k * 5 / 32) as i64], Some(DType::Uint32)).unwrap();
        let sc = MxArray::zeros(&[n as i64, (k / 256) as i64 * 16], Some(DType::Uint8)).unwrap();
        let d = MxArray::ones(&[n as i64, (k / 256) as i64 * 2], Some(DType::Float16)).unwrap();
        let b = if with_bias {
            Some(MxArray::zeros(&[n as i64], Some(DType::BFloat16)).unwrap())
        } else {
            None
        };
        let mut ql = QuantizedLinear::new(w, sc, Some(d), b, 32, 5, "q5k".to_string());
        assert!(ql.tile_kquant_layout().unwrap());
        ql
    };

    for &(m, n, k, label) in &[
        (4096usize, 3072usize, 3072usize, "img 3k->3k"),
        (4096, 12288, 3072, "img 3k->12k"),
        (4096, 3072, 12288, "img 12k->3k"),
        (8192, 3072, 3072, "edit 3k->3k"),
        (8192, 12288, 3072, "edit 3k->12k"),
        (32, 3072, 3072, "txt32 3k->3k"),
        (32, 12288, 3072, "txt32 3k->12k"),
        (32, 3072, 12288, "txt32 12k->3k"),
        (1, 18432, 3072, "mod M=1 3k->18k"),
    ] {
        let x = MxArray::random_normal_seeded(
            &[1, m as i64, k as i64],
            0.0,
            0.5,
            Some(DType::BFloat16),
            11,
        )
        .unwrap();
        x.eval();
        let q8 = mk_q8(n, k);
        let q6_b = mk_q6k_opt(n, k, true);
        let q6_nb = mk_q6k_opt(n, k, false);
        let q5_b = mk_q5k_opt(n, k, true);
        let q5_nb = mk_q5k_opt(n, k, false);
        let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
        let iters = if m >= 4096 { 8 } else { 30 };
        let ms_q8 = time_op(2, iters, &mut || q8.forward(&x).unwrap());
        let ms_q6_b = time_op(2, iters, &mut || q6_b.forward(&x).unwrap());
        let ms_q6_nb = time_op(2, iters, &mut || q6_nb.forward(&x).unwrap());
        let ms_q5_b = time_op(2, iters, &mut || q5_b.forward(&x).unwrap());
        let ms_q5_nb = time_op(2, iters, &mut || q5_nb.forward(&x).unwrap());
        let ms_q5_i8 = if m >= 65 {
            time_op(2, iters, &mut || {
                let pre = PreparedInt8Prefill::try_new(&x).unwrap().unwrap();
                q5_nb.forward_int8_prefill(&pre).unwrap().unwrap()
            })
        } else {
            0.0
        };
        eprintln!(
            "  {label:16} | Q8={ms_q8:6.3}ms({:4.1}TF) | Q6b={ms_q6_b:6.3}ms({:4.1}TF) Q6nb={ms_q6_nb:6.3}ms({:4.1}TF) | Q5b={ms_q5_b:6.3}ms({:4.1}TF) Q5nb={ms_q5_nb:6.3}ms({:4.1}TF) Q5i8={ms_q5_i8:6.3}ms({:4.1}TF)",
            flops / (ms_q8 * 1e9),
            flops / (ms_q6_b * 1e9),
            flops / (ms_q6_nb * 1e9),
            flops / (ms_q5_b * 1e9),
            flops / (ms_q5_nb * 1e9),
            if ms_q5_i8 > 0.0 {
                flops / (ms_q5_i8 * 1e9)
            } else {
                0.0
            },
        );
    }

    eprintln!("\n=== 3. LoRA down & lora_addmm_nax (incl. strided h_q copy!) ===");
    for &m in &[4096i64, 8192i64, 32i64] {
        let x3k = MxArray::random_normal_seeded(&[1, m, 3072], 0.0, 0.5, Some(DType::BFloat16), 21)
            .unwrap();
        let x12k =
            MxArray::random_normal_seeded(&[1, m, 12288], 0.0, 0.5, Some(DType::BFloat16), 22)
                .unwrap();
        let d_qkv =
            MxArray::random_normal_seeded(&[3072, 192], 0.0, 0.1, Some(DType::BFloat16), 23)
                .unwrap();
        let d_3k = MxArray::random_normal_seeded(&[3072, 64], 0.0, 0.1, Some(DType::BFloat16), 24)
            .unwrap();
        let d_12k =
            MxArray::random_normal_seeded(&[12288, 64], 0.0, 0.1, Some(DType::BFloat16), 25)
                .unwrap();
        let h_all =
            MxArray::random_normal_seeded(&[1, m, 192], 0.0, 0.5, Some(DType::BFloat16), 26)
                .unwrap();
        let h_contig =
            MxArray::random_normal_seeded(&[1, m, 64], 0.0, 0.5, Some(DType::BFloat16), 27)
                .unwrap();
        let up_3k = MxArray::random_normal_seeded(&[3072, 64], 0.0, 0.1, Some(DType::BFloat16), 28)
            .unwrap();
        let up_12k =
            MxArray::random_normal_seeded(&[12288, 64], 0.0, 0.1, Some(DType::BFloat16), 29)
                .unwrap();
        let base_3k =
            MxArray::random_normal_seeded(&[1, m, 3072], 0.0, 0.5, Some(DType::BFloat16), 30)
                .unwrap();
        let base_12k =
            MxArray::random_normal_seeded(&[1, m, 12288], 0.0, 0.5, Some(DType::BFloat16), 31)
                .unwrap();
        for a in [
            &x3k, &x12k, &d_qkv, &d_3k, &d_12k, &h_all, &h_contig, &up_3k, &up_12k, &base_3k,
            &base_12k,
        ] {
            a.eval();
        }
        let iters = if m >= 4096 { 10 } else { 40 };
        let ms_dqkv = time_op(2, iters, &mut || x3k.matmul(&d_qkv).unwrap());
        let ms_d3k = time_op(2, iters, &mut || x3k.matmul(&d_3k).unwrap());
        let ms_d12k = time_op(2, iters, &mut || x12k.matmul(&d_12k).unwrap());
        let ms_up3k_contig = time_op(2, iters, &mut || unsafe {
            MxArray::from_handle(
                mlx_sys::mlx_qwen_image_lora_addmm_nax(
                    h_contig.as_raw_ptr(),
                    up_3k.as_raw_ptr(),
                    base_3k.as_raw_ptr(),
                    0,
                ),
                "u",
            )
            .unwrap()
        });
        let ms_up3k_strided = time_op(2, iters, &mut || {
            let hs = h_all.slice_axis(2, 0, 64).unwrap();
            unsafe {
                MxArray::from_handle(
                    mlx_sys::mlx_qwen_image_lora_addmm_nax(
                        hs.as_raw_ptr(),
                        up_3k.as_raw_ptr(),
                        base_3k.as_raw_ptr(),
                        0,
                    ),
                    "us",
                )
                .unwrap()
            }
        });
        let ms_up12k_gelu = time_op(2, iters, &mut || unsafe {
            MxArray::from_handle(
                mlx_sys::mlx_qwen_image_lora_addmm_nax(
                    h_contig.as_raw_ptr(),
                    up_12k.as_raw_ptr(),
                    base_12k.as_raw_ptr(),
                    1,
                ),
                "ug",
            )
            .unwrap()
        });
        let per_blk = ms_dqkv
            + 2.0 * ms_d3k
            + ms_d12k
            + 3.0 * ms_up3k_strided
            + 2.0 * ms_up3k_contig
            + ms_up12k_gelu;
        eprintln!(
            "  M={m:4} | down(qkv={ms_dqkv:.3} 3k={ms_d3k:.3} 12k={ms_d12k:.3}) | up(3k={ms_up3k_contig:.3} strided={ms_up3k_strided:.3} 12k+gelu={ms_up12k_gelu:.3}) | x60={:.1}ms/step",
            per_blk * 60.0
        );
    }

    eprintln!("\n=== 4. Fused Ops & INT8 Quantize ===");
    for &m in &[4096i64, 8192i64] {
        let x = MxArray::random_normal_seeded(&[1, m, 3072], 0.0, 0.5, Some(DType::BFloat16), 41)
            .unwrap();
        let d = MxArray::random_normal_seeded(&[1, m, 3072], 0.0, 0.5, Some(DType::BFloat16), 42)
            .unwrap();
        let x12k =
            MxArray::random_normal_seeded(&[1, m, 12288], 0.0, 0.5, Some(DType::BFloat16), 43)
                .unwrap();
        let v = MxArray::ones(&[1, 1, 3072], Some(DType::BFloat16)).unwrap();
        for a in [&x, &d, &x12k, &v] {
            a.eval();
        }
        let ms_ga = time_op(2, 15, &mut || unsafe {
            let (mut h, mut m_out) = (std::ptr::null_mut(), std::ptr::null_mut());
            assert!(mlx_sys::mlx_qwen_image_gated_add_ln_mod(
                x.as_raw_ptr(),
                d.as_raw_ptr(),
                std::ptr::null(),
                v.as_raw_ptr(),
                std::ptr::null(),
                v.as_raw_ptr(),
                v.as_raw_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                1e-6,
                true,
                &mut h,
                &mut m_out,
            ));
            let _ = MxArray::from_handle(h, "h").unwrap();
            MxArray::from_handle(m_out, "m").unwrap()
        });
        let ms_q3k = time_op(2, 15, &mut || {
            try_prepare_splash_q8_int8(&x).unwrap().unwrap().0
        });
        let ms_q12k = time_op(2, 15, &mut || {
            try_prepare_splash_q8_int8(&x12k).unwrap().unwrap().0
        });
        eprintln!(
            "  M={m:4} | gated_add_ln_mod={ms_ga:.3}ms (x120={:.1}ms) | q8_quant(3k={ms_q3k:.3}ms, 12k={ms_q12k:.3}ms x60={:.1}ms)",
            ms_ga * 120.0,
            ms_q12k * 60.0
        );
    }

    eprintln!("\n=== 5. Real VAE Decode / Encode + MidBlock D=384 SDPA + Stage3 96->96 + PNG ===");
    let shared_dir = std::env::var("MLX_QWEN_IMAGE_SHARED_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| {
            std::path::PathBuf::from("/Volumes/P4510/.cache/models/qwen-image-shared")
        });
    let vae_path = shared_dir.join("vae/diffusion_pytorch_model.safetensors");
    if vae_path.is_file() {
        let vae = mlx_core::models::qwen_image::AutoencoderKLQwenImage::from_safetensors(
            &vae_path,
            mlx_core::models::qwen_image::QwenImageVaeConfig::default(),
        )
        .unwrap();
        for &(h, w) in &[(1024usize, 1024usize), (1328usize, 1328usize)] {
            let lh = (h / 8) as i64;
            let lw = (w / 8) as i64;
            let lat = MxArray::random_normal_seeded(
                &[1, lh, lw, 16],
                0.0,
                1.0,
                Some(DType::BFloat16),
                51,
            )
            .unwrap();
            lat.eval();
            let ms_dec = time_op(1, 3, &mut || vae.decode(&lat).unwrap());
            let decoded = vae.decode(&lat).unwrap();
            decoded.eval();
            let ms_enc = if h == 1024 {
                time_op(1, 3, &mut || vae.encode(&decoded).unwrap())
            } else {
                0.0
            };

            // Measure MidBlock D=384 unfused SDPA alone
            let l_mid = lh * lw;
            let qm = MxArray::random_normal_seeded(
                &[1, 1, l_mid, 384],
                0.0,
                0.5,
                Some(DType::BFloat16),
                52,
            )
            .unwrap();
            let km = MxArray::random_normal_seeded(
                &[1, 1, l_mid, 384],
                0.0,
                0.5,
                Some(DType::BFloat16),
                53,
            )
            .unwrap();
            let vm = MxArray::random_normal_seeded(
                &[1, 1, l_mid, 384],
                0.0,
                0.5,
                Some(DType::BFloat16),
                54,
            )
            .unwrap();
            qm.eval();
            km.eval();
            vm.eval();
            let ms_mid_sdpa = time_op(1, 3, &mut || {
                scaled_dot_product_attention(&qm, &km, &vm, 1.0 / (384.0f64).sqrt(), None).unwrap()
            });
            let ms_mid_nax = time_op(1, 3, &mut || unsafe {
                MxArray::from_handle(
                    mlx_sys::mlx_qwen_image_sdpa_nax(
                        qm.as_raw_ptr(),
                        km.as_raw_ptr(),
                        vm.as_raw_ptr(),
                        (1.0 / (384.0f64).sqrt()) as f32,
                        false,
                    ),
                    "mid_nax",
                )
                .unwrap()
            });

            // Measure Stage 3 conv2d(96->96, 3x3) x6
            let x96 = MxArray::random_normal_seeded(
                &[1, h as i64, w as i64, 96],
                0.0,
                0.5,
                Some(DType::BFloat16),
                55,
            )
            .unwrap();
            let w96 =
                MxArray::random_normal_seeded(&[96, 3, 3, 96], 0.0, 0.1, Some(DType::BFloat16), 56)
                    .unwrap();
            x96.eval();
            w96.eval();
            let ms_c96 = time_op(1, 3, &mut || {
                let mut cur = x96.clone();
                for _ in 0..6 {
                    cur = mlx_core::vision::conv2d::conv2d_forward(
                        &cur,
                        &w96,
                        None,
                        (1, 1),
                        (1, 1),
                        (1, 1),
                        1,
                    )
                    .unwrap();
                }
                cur
            });
            let ms_c96_nax = time_op(1, 3, &mut || {
                let mut cur = x96.clone();
                for _ in 0..6 {
                    cur = unsafe {
                        MxArray::from_handle(
                            mlx_sys::mlx_qwen_image_conv2d_3x3_nax(
                                cur.as_raw_ptr(),
                                w96.as_raw_ptr(),
                                std::ptr::null(),
                                std::ptr::null(),
                            ),
                            "c96_nax",
                        )
                        .unwrap()
                    };
                }
                cur
            });
            eprintln!(
                "  {h}x{w} A/B | vae.dtype={:?} | mid_D384: stock={ms_mid_sdpa:.1}ms vs nax={ms_mid_nax:.1}ms | 6xConv96: stock={ms_c96:.1}ms vs nax={ms_c96_nax:.1}ms",
                vae.dtype(),
            );

            // Measure CPU PNG encode filters (Adaptive vs Up vs NoFilter)
            let raw_rgb = vec![128u8; h * w * 3];
            let bench_png = |filter: image::codecs::png::FilterType| -> (f64, usize) {
                let t0 = Instant::now();
                let mut out = Vec::with_capacity(h * w * 3);
                for _ in 0..3 {
                    out.clear();
                    let enc = image::codecs::png::PngEncoder::new_with_quality(
                        Cursor::new(&mut out),
                        image::codecs::png::CompressionType::Fast,
                        filter,
                    );
                    image::ImageEncoder::write_image(
                        enc,
                        &raw_rgb,
                        w as u32,
                        h as u32,
                        image::ExtendedColorType::Rgb8,
                    )
                    .unwrap();
                }
                (t0.elapsed().as_secs_f64() * 1e3 / 3.0, out.len())
            };
            // Use realistic noisy image from decoded VAE output for PNG timing!
            let u8_img = decoded
                .astype(DType::Float32)
                .unwrap()
                .clip(Some(-1.0), Some(1.0))
                .unwrap()
                .add_scalar(1.0)
                .unwrap()
                .mul_scalar(127.5)
                .unwrap()
                .round()
                .unwrap()
                .astype(DType::Uint8)
                .unwrap();
            let bytes = u8_img.to_uint8().unwrap();
            let bench_png_real = |filter: image::codecs::png::FilterType| -> (f64, usize) {
                let t0 = Instant::now();
                let mut out = Vec::with_capacity(h * w * 3);
                for _ in 0..3 {
                    out.clear();
                    let enc = image::codecs::png::PngEncoder::new_with_quality(
                        Cursor::new(&mut out),
                        image::codecs::png::CompressionType::Fast,
                        filter,
                    );
                    image::ImageEncoder::write_image(
                        enc,
                        &bytes,
                        w as u32,
                        h as u32,
                        image::ExtendedColorType::Rgb8,
                    )
                    .unwrap();
                }
                (t0.elapsed().as_secs_f64() * 1e3 / 3.0, out.len())
            };
            let _ = bench_png;
            let (ms_png_adapt, sz_adapt) = bench_png_real(image::codecs::png::FilterType::Adaptive);
            let (ms_png_up, sz_up) = bench_png_real(image::codecs::png::FilterType::Up);
            let (ms_png_none, sz_none) = bench_png_real(image::codecs::png::FilterType::NoFilter);
            eprintln!(
                "  {h}x{w} | vae.decode={ms_dec:.1}ms (mid_D384_sdpa={ms_mid_sdpa:.1}ms, stage3_6xConv96={ms_c96:.1}ms) | vae.encode={ms_enc:.1}ms | PNG(Adaptive={ms_png_adapt:.1}ms/{}KB, Up={ms_png_up:.1}ms/{}KB, None={ms_png_none:.1}ms/{}KB)",
                sz_adapt / 1024,
                sz_up / 1024,
                sz_none / 1024,
            );
        }
    }

    eprintln!(
        "\n=== 6. Wave 3 / 3.5 Fused Kernels A/B (LoRA-in-GEMM, GELU+i8out, INT8 LoRA down, VAE) ==="
    );
    if unsafe { mlx_sys::mlx_metal_is_nax_available() } {
        let up3k = MxArray::random_normal_seeded(&[3072, 64], 0.0, 0.1, Some(DType::BFloat16), 603)
            .unwrap();
        let up12k =
            MxArray::random_normal_seeded(&[12288, 64], 0.0, 0.1, Some(DType::BFloat16), 604)
                .unwrap();
        let down_12k_r64 =
            MxArray::random_normal_seeded(&[12288, 64], 0.0, 0.05, Some(DType::BFloat16), 605)
                .unwrap();
        let down_3k_r192 =
            MxArray::random_normal_seeded(&[3072, 192], 0.0, 0.05, Some(DType::BFloat16), 606)
                .unwrap();
        let b3k = MxArray::zeros(&[3072], Some(DType::BFloat16)).unwrap();
        let b12k = MxArray::zeros(&[12288], Some(DType::BFloat16)).unwrap();
        for a in [&up3k, &up12k, &down_12k_r64, &down_3k_r192, &b3k, &b12k] {
            a.eval();
        }
        let q8_3k = mk_q8(3072, 3072);
        let q8_12k = mk_q8(12288, 3072);
        let q6_3k = mk_q6k_opt(3072, 3072, true);
        let q6_12k_3k = mk_q6k_opt(3072, 12288, true);

        for &m in &[4096i64, 6889i64] {
            let x3k =
                MxArray::random_normal_seeded(&[1, m, 3072], 0.0, 0.5, Some(DType::BFloat16), 601)
                    .unwrap();
            let x12k =
                MxArray::random_normal_seeded(&[1, m, 12288], 0.0, 0.5, Some(DType::BFloat16), 607)
                    .unwrap();
            let h64 =
                MxArray::random_normal_seeded(&[1, m, 64], 0.0, 0.5, Some(DType::BFloat16), 602)
                    .unwrap();
            for a in [&x3k, &x12k, &h64] {
                a.eval();
            }
            let (xq3k, xsa3k, _, _) = try_prepare_splash_q8_int8(&x3k).unwrap().unwrap();
            let (xq12k, xsa12k, _, _) = try_prepare_splash_q8_int8(&x12k).unwrap().unwrap();
            for a in [&xq3k, &xsa3k, &xq12k, &xsa12k] {
                a.eval();
            }

            // 6a. bm64_lora vs bm64 + lora_addmm_nax (3k -> 3k)
            let ms_bm64_sep = time_op(2, 8, &mut || unsafe {
                let base = MxArray::from_handle(
                    mlx_sys::mlx_qwen4_tiled64_q8_prefill_int8(
                        xq3k.as_raw_ptr(),
                        xsa3k.as_raw_ptr(),
                        q8_3k.plane0().as_raw_ptr(),
                        q8_3k.meta().as_raw_ptr(),
                        b3k.as_raw_ptr(),
                        m as i32,
                        4,
                        3,
                    ),
                    "bm64_base",
                )
                .unwrap();
                MxArray::from_handle(
                    mlx_sys::mlx_qwen_image_lora_addmm_nax(
                        h64.as_raw_ptr(),
                        up3k.as_raw_ptr(),
                        base.as_raw_ptr(),
                        0,
                    ),
                    "bm64_lora_sep",
                )
                .unwrap()
            });
            let ms_bm64_fused = time_op(2, 8, &mut || unsafe {
                MxArray::from_handle(
                    mlx_sys::mlx_qwen4_tiled64_q8_prefill_int8_lora(
                        xq3k.as_raw_ptr().cast_const(),
                        xsa3k.as_raw_ptr().cast_const(),
                        q8_3k.plane0().as_raw_ptr().cast_const(),
                        q8_3k.meta().as_raw_ptr().cast_const(),
                        b3k.as_raw_ptr().cast_const(),
                        h64.as_raw_ptr().cast_const(),
                        up3k.as_raw_ptr().cast_const(),
                        m as i32,
                        3,
                        std::ptr::null(),
                        4,
                    ),
                    "bm64_lora_fused",
                )
                .unwrap()
            });

            // 6b. p128_lora (Q6_K) vs p128 + lora_addmm_nax (3k -> 3k and 12k -> 3k)
            let ms_p128_3k_sep = time_op(2, 8, &mut || {
                let base = q6_3k.forward(&x3k).unwrap();
                unsafe {
                    MxArray::from_handle(
                        mlx_sys::mlx_qwen_image_lora_addmm_nax(
                            h64.as_raw_ptr(),
                            up3k.as_raw_ptr(),
                            base.as_raw_ptr(),
                            0,
                        ),
                        "p128_3k_lora_sep",
                    )
                    .unwrap()
                }
            });
            let ms_p128_3k_fused = time_op(2, 8, &mut || unsafe {
                let mut out = std::ptr::null_mut();
                assert_eq!(
                    mlx_sys::mlx_kquant_matmul_lora_epilogue(
                        x3k.as_raw_ptr().cast_const(),
                        q6_3k.get_weight().as_raw_ptr().cast_const(),
                        q6_3k.get_scales().as_raw_ptr().cast_const(),
                        q6_3k.get_biases().unwrap().as_raw_ptr().cast_const(),
                        b3k.as_raw_ptr().cast_const(),
                        h64.as_raw_ptr().cast_const(),
                        up3k.as_raw_ptr().cast_const(),
                        0,
                        3,
                        &mut out,
                    ),
                    1
                );
                MxArray::from_handle(out, "p128_3k_lora_fused").unwrap()
            });
            let ms_p128_12k_sep = time_op(2, 8, &mut || {
                let base = q6_12k_3k.forward(&x12k).unwrap();
                unsafe {
                    MxArray::from_handle(
                        mlx_sys::mlx_qwen_image_lora_addmm_nax(
                            h64.as_raw_ptr(),
                            up3k.as_raw_ptr(),
                            base.as_raw_ptr(),
                            0,
                        ),
                        "p128_12k_lora_sep",
                    )
                    .unwrap()
                }
            });
            let ms_p128_12k_fused = time_op(2, 8, &mut || unsafe {
                let mut out = std::ptr::null_mut();
                assert_eq!(
                    mlx_sys::mlx_kquant_matmul_lora_epilogue(
                        x12k.as_raw_ptr().cast_const(),
                        q6_12k_3k.get_weight().as_raw_ptr().cast_const(),
                        q6_12k_3k.get_scales().as_raw_ptr().cast_const(),
                        q6_12k_3k.get_biases().unwrap().as_raw_ptr().cast_const(),
                        b3k.as_raw_ptr().cast_const(),
                        h64.as_raw_ptr().cast_const(),
                        up3k.as_raw_ptr().cast_const(),
                        0,
                        3,
                        &mut out,
                    ),
                    1
                );
                MxArray::from_handle(out, "p128_12k_lora_fused").unwrap()
            });

            // 6c. bm64_lora_gelu_i8out vs bm64 + lora_addmm_nax(gelu) + q8_quant(12k)
            let ms_mlp_sep = time_op(2, 8, &mut || unsafe {
                let base = MxArray::from_handle(
                    mlx_sys::mlx_qwen4_tiled64_q8_prefill_int8(
                        xq3k.as_raw_ptr(),
                        xsa3k.as_raw_ptr(),
                        q8_12k.plane0().as_raw_ptr(),
                        q8_12k.meta().as_raw_ptr(),
                        b12k.as_raw_ptr(),
                        m as i32,
                        4,
                        3,
                    ),
                    "mlp_base",
                )
                .unwrap();
                let act = MxArray::from_handle(
                    mlx_sys::mlx_qwen_image_lora_addmm_nax(
                        h64.as_raw_ptr(),
                        up12k.as_raw_ptr(),
                        base.as_raw_ptr(),
                        1,
                    ),
                    "mlp_gelu",
                )
                .unwrap();
                try_prepare_splash_q8_int8(&act).unwrap().unwrap().0
            });
            let ms_mlp_fused = time_op(2, 8, &mut || unsafe {
                let (mut oxq, mut osa) = (std::ptr::null_mut(), std::ptr::null_mut());
                assert!(mlx_sys::mlx_qwen4_tiled64_q8_prefill_int8_gelu_i8out(
                    xq3k.as_raw_ptr().cast_const(),
                    xsa3k.as_raw_ptr().cast_const(),
                    q8_12k.plane0().as_raw_ptr().cast_const(),
                    q8_12k.meta().as_raw_ptr().cast_const(),
                    b12k.as_raw_ptr().cast_const(),
                    h64.as_raw_ptr().cast_const(),
                    up12k.as_raw_ptr().cast_const(),
                    m as i32,
                    3,
                    std::ptr::null(),
                    false,
                    std::ptr::null_mut(),
                    &mut oxq,
                    &mut osa,
                ));
                let _sa = MxArray::from_handle(osa, "mlp_sa").unwrap();
                MxArray::from_handle(oxq, "mlp_xq").unwrap()
            });

            // 6f. Wave 3.5: int8_lora_down_nax vs BF16 x @ down_t (12k->64 and 3k->192)
            let h12k_shape = [1i32, m as i32, 64];
            let h3k_shape = [1i32, m as i32, 192];
            let ms_down_12k_bf16 = time_op(2, 10, &mut || x12k.matmul(&down_12k_r64).unwrap());
            let ms_down_12k_i8 = time_op(2, 10, &mut || unsafe {
                MxArray::from_handle(
                    mlx_sys::mlx_qwen_image_int8_lora_down_nax(
                        xq12k.as_raw_ptr().cast_const(),
                        xsa12k.as_raw_ptr().cast_const(),
                        down_12k_r64.as_raw_ptr().cast_const(),
                        m as i32,
                        3,
                        h12k_shape.as_ptr(),
                    ),
                    "i8_down_12k",
                )
                .unwrap()
            });
            let ms_down_3k_bf16 = time_op(2, 10, &mut || x3k.matmul(&down_3k_r192).unwrap());
            let ms_down_3k_i8 = time_op(2, 10, &mut || unsafe {
                MxArray::from_handle(
                    mlx_sys::mlx_qwen_image_int8_lora_down_nax(
                        xq3k.as_raw_ptr().cast_const(),
                        xsa3k.as_raw_ptr().cast_const(),
                        down_3k_r192.as_raw_ptr().cast_const(),
                        m as i32,
                        3,
                        h3k_shape.as_ptr(),
                    ),
                    "i8_down_3k",
                )
                .unwrap()
            });

            eprintln!(
                "  M={m:4} bm64_lora       (3k->3k):  sep={ms_bm64_sep:.3}ms vs fused={ms_bm64_fused:.3}ms ({:.2}x)",
                ms_bm64_sep / ms_bm64_fused
            );
            eprintln!(
                "  M={m:4} p128_lora Q6K   (3k->3k):  sep={ms_p128_3k_sep:.3}ms vs fused={ms_p128_3k_fused:.3}ms ({:.2}x)",
                ms_p128_3k_sep / ms_p128_3k_fused
            );
            eprintln!(
                "  M={m:4} p128_lora Q6K  (12k->3k):  sep={ms_p128_12k_sep:.3}ms vs fused={ms_p128_12k_fused:.3}ms ({:.2}x)",
                ms_p128_12k_sep / ms_p128_12k_fused
            );
            eprintln!(
                "  M={m:4} bm64_gelu_i8out (3k->12k): sep={ms_mlp_sep:.3}ms vs fused={ms_mlp_fused:.3}ms ({:.2}x)",
                ms_mlp_sep / ms_mlp_fused
            );
            eprintln!(
                "  M={m:4} int8_lora_down (12k->64):  bf16={ms_down_12k_bf16:.3}ms vs i8={ms_down_12k_i8:.3}ms ({:.2}x)",
                ms_down_12k_bf16 / ms_down_12k_i8
            );
            eprintln!(
                "  M={m:4} int8_lora_down  (3k->192): bf16={ms_down_3k_bf16:.3}ms vs i8={ms_down_3k_i8:.3}ms ({:.2}x)",
                ms_down_3k_bf16 / ms_down_3k_i8
            );
        }

        // 6d. VAE upsample2x_conv2d_3x3_nax vs nearest2x + conv2d (192->96, 512x512 -> 1024x1024)
        let x_up = MxArray::random_normal_seeded(
            &[1, 512, 512, 192],
            0.0,
            0.3,
            Some(DType::BFloat16),
            610,
        )
        .unwrap();
        let w_up =
            MxArray::random_normal_seeded(&[96, 3, 3, 192], 0.0, 0.05, Some(DType::BFloat16), 611)
                .unwrap();
        let wp_up = MxArray::random_normal_seeded(
            &[4, 96, 2, 2, 192],
            0.0,
            0.05,
            Some(DType::BFloat16),
            612,
        )
        .unwrap();
        let b_up = MxArray::zeros(&[96], Some(DType::BFloat16)).unwrap();
        for a in [&x_up, &w_up, &wp_up, &b_up] {
            a.eval();
        }
        let ms_up_sep = time_op(1, 3, &mut || {
            let up = x_up
                .reshape(&[1, 512, 1, 512, 1, 192])
                .unwrap()
                .broadcast_to(&[1, 512, 2, 512, 2, 192])
                .unwrap()
                .reshape(&[1, 1024, 1024, 192])
                .unwrap();
            mlx_core::vision::conv2d::conv2d_forward(
                &up,
                &w_up,
                Some(&b_up),
                (1, 1),
                (1, 1),
                (1, 1),
                1,
            )
            .unwrap()
        });
        let ms_up_fused = time_op(1, 3, &mut || unsafe {
            MxArray::from_handle(
                mlx_sys::mlx_qwen_image_upsample2x_conv2d_3x3_nax(
                    x_up.as_raw_ptr().cast_const(),
                    wp_up.as_raw_ptr().cast_const(),
                    b_up.as_raw_ptr().cast_const(),
                ),
                "up2x_nax",
            )
            .unwrap()
        });

        // 6e. VAE conv2d_3x3_small_out_nax vs conv2d(96->3) + clip(-1, 1) @ 1024x1024
        let x_out = MxArray::random_normal_seeded(
            &[1, 1024, 1024, 96],
            0.0,
            0.5,
            Some(DType::BFloat16),
            620,
        )
        .unwrap();
        let w_out =
            MxArray::random_normal_seeded(&[3, 3, 3, 96], 0.0, 0.1, Some(DType::BFloat16), 621)
                .unwrap();
        let b_out = MxArray::zeros(&[3], Some(DType::BFloat16)).unwrap();
        for a in [&x_out, &w_out, &b_out] {
            a.eval();
        }
        let ms_cout_sep = time_op(1, 3, &mut || {
            mlx_core::vision::conv2d::conv2d_forward(
                &x_out,
                &w_out,
                Some(&b_out),
                (1, 1),
                (1, 1),
                (1, 1),
                1,
            )
            .unwrap()
            .clip(Some(-1.0), Some(1.0))
            .unwrap()
        });
        let ms_cout_fused = time_op(1, 3, &mut || unsafe {
            MxArray::from_handle(
                mlx_sys::mlx_qwen_image_conv2d_3x3_small_out_nax(
                    x_out.as_raw_ptr().cast_const(),
                    w_out.as_raw_ptr().cast_const(),
                    b_out.as_raw_ptr().cast_const(),
                    true,
                ),
                "cout_nax",
            )
            .unwrap()
        });

        eprintln!(
            "  VAE upsample2x (192->96 1024): sep={ms_up_sep:.2}ms vs fused={ms_up_fused:.2}ms ({:.2}x)",
            ms_up_sep / ms_up_fused
        );
        eprintln!(
            "  VAE conv_out   (96->3   1024): sep={ms_cout_sep:.2}ms vs fused={ms_cout_fused:.2}ms ({:.2}x)",
            ms_cout_sep / ms_cout_fused
        );
    }
}
