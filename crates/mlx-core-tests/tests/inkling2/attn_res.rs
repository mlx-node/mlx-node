#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::attn_res::*;
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::Activations;
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::normalization::{rms_norm_scaled, rms_norm_unscaled};
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

mod tests {
    use super::*;

    #[test]
    fn block_attn_res_mix_matches_manual_reference() {
        let d = 4usize;
        let t = 2usize;
        let s0_v = vec![1.0_f32, 2.0, -1.0, 0.5, 0.2, -0.3, 0.4, 0.8];
        let s1_v = vec![-0.5_f32, 0.5, 1.5, -1.0, 1.0, 1.0, -0.5, 0.2];
        let q_raw = [0.3_f32, -0.4, 0.2, 0.5];
        let scale = 1.0_f32 / (d as f32).sqrt();
        let q_scaled: Vec<f32> = q_raw.iter().map(|v| v * scale).collect();

        let s0 = MxArray::from_float32(&s0_v, &[t as i64, d as i64]).unwrap();
        let s1 = MxArray::from_float32(&s1_v, &[t as i64, d as i64]).unwrap();
        let q = MxArray::from_float32(&q_scaled, &[1, d as i64]).unwrap();

        let out = block_attn_res_mix(&[&s0, &s1], &q).unwrap();
        assert_eq!(out.shape().unwrap().as_ref(), &[1, t as i64, d as i64]);
        let got = out.to_float32().unwrap();

        // Manual FP32 reference
        let rms = |row: &[f32]| -> Vec<f32> {
            let mean_sq = row.iter().map(|x| x * x).sum::<f32>() / (row.len() as f32);
            let r = 1.0 / (mean_sq + ATTN_RES_EPS).sqrt();
            row.iter().map(|x| x * r).collect()
        };
        for tok in 0..t {
            let v0 = rms(&s0_v[tok * d..(tok + 1) * d]);
            let v1 = rms(&s1_v[tok * d..(tok + 1) * d]);
            let l0: f32 = v0.iter().zip(&q_scaled).map(|(a, b)| a * b).sum();
            let l1: f32 = v1.iter().zip(&q_scaled).map(|(a, b)| a * b).sum();
            let m = l0.max(l1);
            let e0 = (l0 - m).exp();
            let e1 = (l1 - m).exp();
            let p0 = e0 / (e0 + e1);
            let p1 = e1 / (e0 + e1);
            for j in 0..d {
                let exp_val = p0 * v0[j] + p1 * v1[j];
                assert!(
                    (got[tok * d + j] - exp_val).abs() < 1e-5,
                    "tok={tok} j={j}: got {} expected {exp_val}",
                    got[tok * d + j]
                );
            }
        }
    }

    #[test]
    fn loop_controller_blend_math() {
        let d = 4i64;
        let r = 2i64;
        let dest = MxArray::from_float32(&[1.0, -2.0, 0.5, 1.5], &[1, d]).unwrap();
        let msg = MxArray::from_float32(&[0.5, 1.0, -1.0, 0.25], &[1, d]).unwrap();

        // Zero weights => gain=0, forget=0 => out == dest exactly
        let ctrl_zero = LoopController::new(
            MxArray::zeros(&[r, 2 * d], Some(DType::Float32)).unwrap(),
            MxArray::zeros(&[d, r], Some(DType::Float32)).unwrap(),
            MxArray::zeros(&[d, r], Some(DType::Float32)).unwrap(),
        )
        .unwrap();
        let out = ctrl_zero
            .forward(&dest, &msg)
            .unwrap()
            .to_float32()
            .unwrap();
        let dest_v = dest.to_float32().unwrap();
        for (a, b) in out.iter().zip(dest_v.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn loop_controller_auto_dtype_preserves_native_f32_and_compacts_exact_bf16() {
        let d = 4i64;
        let r = 2i64;
        // Native FP32 value `0.1234567_f32` is NOT exact in BF16 -> must stay FP32.
        let non_bf16 =
            MxArray::from_float32(&vec![0.123_456_7_f32; (r * 2 * d) as usize], &[r, 2 * d])
                .unwrap();
        let exact_g = MxArray::from_float32(&vec![0.5_f32; (d * r) as usize], &[d, r]).unwrap();
        let exact_f = MxArray::from_float32(&vec![-0.25_f32; (d * r) as usize], &[d, r]).unwrap();
        assert!(!is_exact_bf16_roundtrip(&non_bf16).unwrap());
        assert!(is_exact_bf16_roundtrip(&exact_g).unwrap());
        assert!(is_exact_bf16_roundtrip(&exact_f).unwrap());

        let ctrl_f32 = LoopController::new(non_bf16, exact_g.clone(), exact_f.clone()).unwrap();
        if loop_bf16_override_tag() == "auto" {
            assert_eq!(ctrl_f32.down_proj_w.dtype().unwrap(), DType::Float32);
            assert_eq!(ctrl_f32.gain_forget_w.dtype().unwrap(), DType::Float32);
        }

        // Exact BF16-representable all-F32 tensors compact to BF16 on CUDA fast path and Metal.
        let exact_d =
            MxArray::from_float32(&vec![1.25_f32; (r * 2 * d) as usize], &[r, 2 * d]).unwrap();
        let ctrl_exact = LoopController::new(exact_d, exact_g, exact_f).unwrap();
        if loop_bf16_override_tag() == "auto" {
            let expected = if mlx_core::models::inkling2::cuda_forward::cuda_fast_enabled()
                || mlx_core::accelerator::host_has_metal()
            {
                DType::BFloat16
            } else {
                DType::Float32
            };
            assert_eq!(ctrl_exact.down_proj_w.dtype().unwrap(), expected);
            assert_eq!(ctrl_exact.gain_forget_w.dtype().unwrap(), expected);
        }
    }

    #[test]
    fn resolve_loop_controller_weight_dtype_matrix() {
        use DType::{BFloat16 as BF16, Float16 as F16, Float32 as F32};
        // Explicit overrides win regardless of source dtypes
        for dtypes in [
            &[BF16, BF16, BF16][..],
            &[BF16, F32, F32][..],
            &[F32, F32, F32][..],
            &[F16, F16, F16][..],
            &[][..],
        ] {
            assert_eq!(resolve_loop_controller_weight_dtype("bf16", dtypes), BF16);
            assert_eq!(resolve_loop_controller_weight_dtype("f32", dtypes), F32);
        }
        // Under "auto", ONLY non-empty all-BF16 stays BF16; every mixed or non-BF16 combo widens to F32
        assert_eq!(
            resolve_loop_controller_weight_dtype("auto", &[BF16, BF16, BF16]),
            BF16
        );
        assert_eq!(
            resolve_loop_controller_weight_dtype("auto", &[BF16, F32, F32]),
            F32
        );
        assert_eq!(
            resolve_loop_controller_weight_dtype("auto", &[BF16, BF16, F32]),
            F32
        );
        assert_eq!(
            resolve_loop_controller_weight_dtype("auto", &[F32, BF16, BF16]),
            F32
        );
        assert_eq!(
            resolve_loop_controller_weight_dtype("auto", &[BF16, F16, F16]),
            F32
        );
        assert_eq!(
            resolve_loop_controller_weight_dtype("auto", &[F16, F16, F16]),
            F32
        );
        assert_eq!(
            resolve_loop_controller_weight_dtype("auto", &[F32, F32, F32]),
            F32
        );
        assert_eq!(resolve_loop_controller_weight_dtype("auto", &[]), F32);
    }

    #[test]
    fn loop_controller_mixed_bf16_f32_widens_without_truncating_f32_weights() {
        let d = 8i64;
        let r = 4i64;
        // down_proj is BF16; gain_proj & forget_proj carry non-BF16-representable F32 mantissa bits.
        let down_f32: Vec<f32> = (0..(r * 2 * d) as usize)
            .map(|i| ((i as f32) * 0.125 - 2.0) * 0.25)
            .collect();
        let down_bf16 = MxArray::from_float32(&down_f32, &[r, 2 * d])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let down_bf16_as_f32 = down_bf16
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();

        let gain_vals: Vec<f32> = (0..(d * r) as usize)
            .map(|i| 0.1234568 + (i as f32) * 0.0001379)
            .collect();
        let forget_vals: Vec<f32> = (0..(d * r) as usize)
            .map(|i| -0.0987654 + (i as f32) * 0.0002713)
            .collect();
        let gain_f32 = MxArray::from_float32(&gain_vals, &[d, r]).unwrap();
        let forget_f32 = MxArray::from_float32(&forget_vals, &[d, r]).unwrap();

        let mixed =
            LoopController::new(down_bf16.clone(), gain_f32.clone(), forget_f32.clone()).unwrap();
        assert_eq!(mixed.down_proj_w.dtype().unwrap(), DType::Float32);
        assert_eq!(mixed.gain_forget_w.dtype().unwrap(), DType::Float32);

        // Verify BF16->F32 widen is 0-ULP bit-exact and F32 gain/forget are NOT truncated.
        let got_down = mixed.down_proj_w.to_float32().unwrap();
        assert_eq!(
            got_down.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            down_bf16_as_f32
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        let got_gf = mixed.gain_forget_w.to_float32().unwrap();
        let mut expected_gf = gain_vals.clone();
        expected_gf.extend_from_slice(&forget_vals);
        assert_eq!(
            got_gf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected_gf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "F32 gain/forget weights must stay bit-exact without BF16 truncation"
        );

        // All-BF16 checkpoint still preserves BF16 for 2x DRAM savings (under default auto).
        if loop_bf16_override_tag() == "auto" {
            let all_bf16 = LoopController::new(
                down_bf16,
                gain_f32.astype(DType::BFloat16).unwrap(),
                forget_f32.astype(DType::BFloat16).unwrap(),
            )
            .unwrap();
            assert_eq!(all_bf16.down_proj_w.dtype().unwrap(), DType::BFloat16);
            assert_eq!(all_bf16.gain_forget_w.dtype().unwrap(), DType::BFloat16);
        }
    }

    #[test]
    fn loop_layer_controllers_cross_stream_qkv_promotion_isolates_mlp() {
        let d = 8i64;
        let r = 4i64;
        let make_ctrl = |dt: DType, seed: f32| {
            let down = MxArray::from_float32(
                &(0..(r * 2 * d) as usize)
                    .map(|i| seed + i as f32 * 0.0012345)
                    .collect::<Vec<_>>(),
                &[r, 2 * d],
            )
            .unwrap()
            .astype(dt)
            .unwrap();
            let gain = MxArray::from_float32(
                &(0..(d * r) as usize)
                    .map(|i| seed - i as f32 * 0.0023456)
                    .collect::<Vec<_>>(),
                &[d, r],
            )
            .unwrap()
            .astype(dt)
            .unwrap();
            let forget = MxArray::from_float32(
                &(0..(d * r) as usize)
                    .map(|i| seed + i as f32 * 0.0034567)
                    .collect::<Vec<_>>(),
                &[d, r],
            )
            .unwrap()
            .astype(dt)
            .unwrap();
            LoopController::new(down, gain, forget).unwrap()
        };

        let q_ctrl = make_ctrl(DType::Float32, 0.11);
        let k_ctrl = make_ctrl(DType::BFloat16, 0.22);
        let v_ctrl = make_ctrl(DType::BFloat16, 0.33);
        let mlp_ctrl = make_ctrl(DType::BFloat16, 0.44);
        let msg_q = MxArray::zeros(&[4, d], Some(DType::Float32)).unwrap();

        let ctrls = LoopLayerControllers::new(msg_q, q_ctrl, k_ctrl, v_ctrl, mlp_ctrl).unwrap();
        assert_eq!(ctrls.qkv_down_w.dtype().unwrap(), DType::Float32);
        assert_eq!(ctrls.qkv_gain_forget_w.dtype().unwrap(), DType::Float32);
        assert_eq!(ctrls.q_ctrl.down_proj_w.dtype().unwrap(), DType::Float32);
        assert_eq!(ctrls.k_ctrl.down_proj_w.dtype().unwrap(), DType::Float32);
        assert_eq!(ctrls.v_ctrl.down_proj_w.dtype().unwrap(), DType::Float32);
        if loop_bf16_override_tag() == "auto" {
            assert_eq!(ctrls.mlp_ctrl.down_proj_w.dtype().unwrap(), DType::BFloat16);
            assert_eq!(
                ctrls.mlp_ctrl.gain_forget_w.dtype().unwrap(),
                DType::BFloat16
            );
        }
    }

    #[test]
    fn inkling2_loop_ctrl_mixed_bf16_f32_fused_matches_f32_reference() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        let d = 16i64;
        let r = 8i64;
        let t = 4i64;
        let make_mixed_and_ref = |offset: f32| {
            let down_raw: Vec<f32> = (0..(r * 2 * d) as usize)
                .map(|i| ((i as f32 * 0.37 + offset).sin()) * 0.2)
                .collect();
            let gain_raw: Vec<f32> = (0..(d * r) as usize)
                .map(|i| ((i as f32 * 0.53 + offset).cos()) * 0.15 + 0.00123456)
                .collect();
            let forget_raw: Vec<f32> = (0..(d * r) as usize)
                .map(|i| ((i as f32 * 0.71 - offset).sin()) * 0.15 - 0.00234567)
                .collect();
            let down_bf16 = MxArray::from_float32(&down_raw, &[r, 2 * d])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let down_f32 = down_bf16.astype(DType::Float32).unwrap();
            let gain_f32 = MxArray::from_float32(&gain_raw, &[d, r]).unwrap();
            let forget_f32 = MxArray::from_float32(&forget_raw, &[d, r]).unwrap();
            let mixed =
                LoopController::new(down_bf16, gain_f32.clone(), forget_f32.clone()).unwrap();
            let ref_f32 = LoopController::new(down_f32, gain_f32, forget_f32).unwrap();
            (mixed, ref_f32)
        };

        let (q_m, q_r) = make_mixed_and_ref(0.1);
        let (k_m, k_r) = make_mixed_and_ref(0.2);
        let (v_m, v_r) = make_mixed_and_ref(0.3);
        let (mlp_m, mlp_r) = make_mixed_and_ref(0.4);
        let msg_q = MxArray::zeros(&[4, d], Some(DType::Float32)).unwrap();
        let ctrls_m = LoopLayerControllers::new(msg_q.clone(), q_m, k_m, v_m, mlp_m).unwrap();
        let ctrls_r = LoopLayerControllers::new(msg_q, q_r, k_r, v_r, mlp_r).unwrap();

        let dest = MxArray::from_float32(
            &(0..(t * d) as usize)
                .map(|i| ((i as f32) * 0.19).sin())
                .collect::<Vec<_>>(),
            &[t, d],
        )
        .unwrap();
        let msgs_qkv = MxArray::from_float32(
            &(0..(3 * t * d) as usize)
                .map(|i| ((i as f32) * 0.23).cos())
                .collect::<Vec<_>>(),
            &[3, t, d],
        )
        .unwrap();
        let msg_mlp = MxArray::from_float32(
            &(0..(t * d) as usize)
                .map(|i| ((i as f32) * 0.29).sin())
                .collect::<Vec<_>>(),
            &[t, d],
        )
        .unwrap();
        let norm_w = MxArray::ones(&[d], Some(DType::Float32)).unwrap();

        // S=3 QKV fused Metal path parity
        let (mq, mk, mv) = ctrls_m
            .forward_qkv_fused_rms_norm(&dest, &msgs_qkv, &norm_w, 1e-6, DType::Float32)
            .unwrap();
        let (rq, rk, rv) = ctrls_r
            .forward_qkv_fused_rms_norm(&dest, &msgs_qkv, &norm_w, 1e-6, DType::Float32)
            .unwrap();
        for (a, b) in [(&mq, &rq), (&mk, &rk), (&mv, &rv)] {
            let av = a.to_float32().unwrap();
            let bv = b.to_float32().unwrap();
            let max_diff = av
                .iter()
                .zip(bv.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-5, "QKV fused max_diff={max_diff}");
        }

        // S=1 MLP fused Metal path parity: mixed BF16/F32 vs pure F32 fused (exact FP32 kernel)
        let mlp_fused_m = ctrls_m
            .mlp_ctrl
            .forward_fused_rms_norm(&dest, &msg_mlp, &norm_w, 1e-6, DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let mlp_fused_r = ctrls_r
            .mlp_ctrl
            .forward_fused_rms_norm(&dest, &msg_mlp, &norm_w, 1e-6, DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let fused_diff = mlp_fused_m
            .iter()
            .zip(mlp_fused_r.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            fused_diff < 1e-5,
            "MLP fused mixed vs F32 max_diff={fused_diff}"
        );

        // Also cross-check against `forward_fused_rms_norm_with_hats` fallback (MLX FP32 matmul
        // may use TF32 ~1e-3 on Apple Silicon, matching kernels.rs tolerance).
        let mlp_ref = ctrls_r
            .mlp_ctrl
            .forward_fused_rms_norm_with_hats(
                &dest,
                &msg_mlp,
                None,
                None,
                &norm_w,
                1e-6,
                DType::Float32,
            )
            .unwrap()
            .to_float32()
            .unwrap();
        let fallback_diff = mlp_fused_m
            .iter()
            .zip(mlp_ref.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            fallback_diff < 5e-3,
            "MLP fused vs fallback max_diff={fallback_diff}"
        );
    }
}
