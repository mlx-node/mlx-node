use mlx_core::accelerator::{cuda_ops_available, host_has_metal};
use mlx_core::array::{DType, MxArray};
use mlx_core::nn::{GroupedRMSNorm, LayerNorm, RMSNorm};
use mlx_sys as sys;

/// Reference in plain f32 element ops (no fused kernel anywhere) so the
/// test verifies the *grouped* math, not just shape plumbing.
fn reference_grouped_rms(
    x: &[f32],
    shape: &[i64],
    weight: &[f32],
    num_groups: i64,
    eps: f64,
) -> Vec<f32> {
    let hidden = *shape.last().unwrap() as usize;
    let rows = x.len() / hidden;
    let group_size = hidden / num_groups as usize;
    let mut out = vec![0.0f32; x.len()];
    for r in 0..rows {
        let row = &x[r * hidden..(r + 1) * hidden];
        for g in 0..num_groups as usize {
            let grp = &row[g * group_size..(g + 1) * group_size];
            let var = grp.iter().map(|v| v * v).sum::<f32>() / group_size as f32;
            let inv = (var as f64 + eps).sqrt().recip() as f32;
            for (i, v) in grp.iter().enumerate() {
                let idx = g * group_size + i;
                out[r * hidden + idx] = v * inv * weight[idx];
            }
        }
    }
    out
}

#[test]
fn test_grouped_norm_matches_reference() {
    let hidden = 8i64;
    let num_groups = 2i64;
    let eps = 1e-6;
    let mut norm = GroupedRMSNorm::new(hidden, num_groups, eps).unwrap();
    let weight: Vec<f32> = (0..hidden).map(|i| 0.5 + i as f32 * 0.25).collect();
    norm.set_weight(&MxArray::from_float32(&weight, &[hidden]).unwrap())
        .unwrap();

    let x: Vec<f32> = (0..2 * 4 * hidden)
        .map(|i| (i as f32 * 0.37).sin() * 3.0)
        .collect();
    let input = MxArray::from_float32(&x, &[2, 4, hidden]).unwrap();
    let out = norm.forward(&input).unwrap();
    assert_eq!(out.shape().unwrap().as_ref(), &[2, 4, hidden]);

    let got = out.to_float32().unwrap().to_vec();
    let want = reference_grouped_rms(&x, &[2, 4, hidden], &weight, num_groups, eps);
    for (g, w) in got.iter().zip(want.iter()) {
        assert!((g - w).abs() < 1e-5, "got {g}, want {w}");
    }
}

#[test]
fn test_single_group_equals_plain_rmsnorm() {
    // num_groups == 1 degenerates to ordinary RMSNorm.
    let hidden = 16i64;
    let mut grouped = GroupedRMSNorm::new(hidden, 1, 1e-6).unwrap();
    let weight: Vec<f32> = vec![1.0; hidden as usize];
    grouped
        .set_weight(&MxArray::from_float32(&weight, &[hidden]).unwrap())
        .unwrap();
    let plain = RMSNorm::new(hidden as u32, Some(1e-6)).unwrap();

    let x: Vec<f32> = (0..hidden).map(|i| i as f32 * 0.5 - 2.0).collect();
    let input = MxArray::from_float32(&x, &[hidden]).unwrap();
    let a = grouped
        .forward(&input)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();
    let b = plain
        .forward(&input)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();
    for (x, y) in a.iter().zip(b.iter()) {
        assert!((x - y).abs() < 1e-5, "grouped {x} vs plain {y}");
    }
}

#[test]
fn test_dtype_roundtrip_bf16() {
    let mut norm = GroupedRMSNorm::new(8, 4, 1e-6).unwrap();
    norm.set_weight(&MxArray::from_float32(&[1.0; 8], &[8]).unwrap())
        .unwrap();
    let x: Vec<f32> = (0..8).map(|i| i as f32).collect();
    let input = MxArray::from_float32(&x, &[8])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let out = norm.forward(&input).unwrap();
    assert_eq!(out.dtype().unwrap(), DType::BFloat16);
    assert_eq!(out.shape().unwrap().as_ref(), &[8]);
}

/// Fused add_rmsnorm must be bit-identical to `x.add(res)` + `norm.forward`
/// across dtypes and row counts — the kernel mirrors the stock
/// rms_single_row/rms_looped element mapping and reduction order.
#[test]
fn test_fused_add_rmsnorm_bit_exact() {
    if !unsafe { sys::mlx_metal_is_available() } {
        return;
    }
    let eps = 1e-6f64;
    for dtype in [DType::Float32, DType::Float16, DType::BFloat16] {
        for shape in [
            vec![1i64, 256i64],
            vec![7, 2560],
            vec![8, 128],
            vec![1, 4096],
            vec![1, 7, 2560],
            vec![2, 3, 128],
            // Above 4096 the kernel mirrors rms_looped (Qwen3.8 hidden
            // 5120, draft rows 8, verify rows 1..8).
            vec![1, 5120],
            vec![7, 5120],
            vec![8, 5120],
            vec![1, 8, 5120],
            vec![1, 6144],
        ] {
            let hidden = *shape.last().unwrap();
            let mut norm = RMSNorm::new(hidden as u32, Some(eps)).unwrap();
            let weight: Vec<f32> = (0..hidden)
                .map(|i| 0.8 + (i as f32 * 0.01).sin() * 0.4)
                .collect();
            norm.set_weight(
                &MxArray::from_float32(&weight, &[hidden])
                    .unwrap()
                    .astype(dtype)
                    .unwrap(),
            )
            .unwrap();
            let n = shape.iter().product::<i64>() as usize;
            let xv: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin() * 2.0).collect();
            let rv: Vec<f32> = (0..n).map(|i| (i as f32 * 0.53).cos()).collect();
            let x = MxArray::from_float32(&xv, &shape)
                .unwrap()
                .astype(dtype)
                .unwrap();
            let res = MxArray::from_float32(&rv, &shape)
                .unwrap()
                .astype(dtype)
                .unwrap();

            let (h, normed) = norm
                .forward_residual_add(&x, &res)
                .expect("fused path declined a valid contract");
            let h_ref = x.add(&res).unwrap();
            let normed_ref = norm.forward(&h_ref).unwrap();
            assert_eq!(h.shape().unwrap().as_ref(), shape.as_slice());
            assert_eq!(normed.shape().unwrap().as_ref(), shape.as_slice());

            assert_eq!(
                h.to_float32().unwrap().to_vec(),
                h_ref.to_float32().unwrap().to_vec(),
                "h mismatch dtype={dtype:?} shape={shape:?}"
            );
            assert_eq!(
                normed.to_float32().unwrap().to_vec(),
                normed_ref.to_float32().unwrap().to_vec(),
                "normed mismatch dtype={dtype:?} shape={shape:?}"
            );
        }
    }
}

/// Shape/dtype contract violations must return None so callers fall back.
#[test]
fn test_fused_add_rmsnorm_contract_misses() {
    if !unsafe { sys::mlx_metal_is_available() } {
        return;
    }
    let norm = RMSNorm::new(64, Some(1e-6)).unwrap();
    let x = MxArray::from_float32(&vec![0.1; 4 * 64], &[4, 64]).unwrap();
    let res = MxArray::from_float32(&vec![0.1; 4 * 64], &[4, 64]).unwrap();
    // Weight dtype mismatch (weight stays f32, x is bf16) → decline.
    let xb = x.astype(DType::BFloat16).unwrap();
    let rb = res.astype(DType::BFloat16).unwrap();
    assert!(norm.forward_residual_add(&xb, &rb).is_none());
    // Shape mismatch between x and res → decline.
    let res_bad = MxArray::from_float32(&vec![0.1; 4 * 32], &[4, 32]).unwrap();
    assert!(norm.forward_residual_add(&x, &res_bad).is_none());
}

#[test]
fn test_rms_norm_precise_f32_bf16_input_matches_reference() {
    let eps = 1e-6f64;
    let hidden = 16i64;
    let mut norm = RMSNorm::new(hidden as u32, Some(eps)).unwrap();
    // High-precision FP32 weight values that would lose precision if downcast to BF16.
    let w_vals: Vec<f32> = (0..hidden)
        .map(|i| 1.0 + (i as f32 + 1.0) * 0.001_357_9)
        .collect();
    let w_f32 = MxArray::from_float32(&w_vals, &[hidden]).unwrap();
    norm.set_weight(&w_f32).unwrap();
    norm.set_precise_f32();

    assert_eq!(norm.weight().dtype().unwrap(), DType::Float32);

    let x_vals: Vec<f32> = (0..2 * hidden)
        .map(|i| ((i as f32) * 0.37).sin() * 2.5)
        .collect();
    let x_bf16 = MxArray::from_float32(&x_vals, &[2, hidden])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let res_bf16 = MxArray::from_float32(&vec![0.25; (2 * hidden) as usize], &[2, hidden])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

    if cuda_ops_available() {
        let (h_fused, normed_fused) = norm
            .forward_residual_add(&x_bf16, &res_bf16)
            .expect("CUDA PreciseF32 fused residual-add declined a valid contract");
        let h_ref = x_bf16.add(&res_bf16).unwrap();
        let normed_ref = norm.forward(&h_ref).unwrap();
        assert_eq!(h_fused.dtype().unwrap(), DType::BFloat16);
        assert_eq!(normed_fused.dtype().unwrap(), DType::BFloat16);
        assert_eq!(h_fused.shape().unwrap().as_ref(), &[2, hidden]);
        assert_eq!(normed_fused.shape().unwrap().as_ref(), &[2, hidden]);
        assert_eq!(
            h_fused.to_float32().unwrap().to_vec(),
            h_ref.to_float32().unwrap().to_vec(),
            "PreciseF32 fused residual-add h mismatch"
        );
        for (got, want) in normed_fused
            .to_float32()
            .unwrap()
            .iter()
            .zip(normed_ref.to_float32().unwrap().iter())
        {
            assert!(
                (got - want).abs() <= 1e-5,
                "PreciseF32 fused residual-add normed mismatch: got {got}, want {want}"
            );
        }
    } else {
        // Non-CUDA PreciseF32 declines the fused residual-add kernel so callers fall back.
        assert!(norm.forward_residual_add(&x_bf16, &res_bf16).is_none());
    }

    let out = norm.forward(&x_bf16).unwrap();
    assert_eq!(out.dtype().unwrap(), DType::BFloat16);
    assert_eq!(out.shape().unwrap().as_ref(), &[2, hidden]);

    // Explicit FP32 reference: rms_norm(x.astype(f32), w_f32, eps).astype(bf16)
    let x_f32 = x_bf16.astype(DType::Float32).unwrap();
    let ref_handle =
        unsafe { sys::mlx_fast_rms_norm(x_f32.as_raw_ptr(), w_f32.as_raw_ptr(), eps as f32) };
    let expected = MxArray::from_handle(ref_handle, "ref_precise_f32")
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

    assert_eq!(
        out.to_float32().unwrap().to_vec(),
        expected.to_float32().unwrap().to_vec()
    );
}

#[test]
fn test_fused_add_bias_layernorm_matches_eager() {
    if !host_has_metal() && !cuda_ops_available() {
        return;
    }
    let eps = 1e-5f64;
    for (dtype, tol) in [
        (DType::Float32, 1e-5_f32),
        (DType::Float16, 2e-2_f32),
        (DType::BFloat16, 6e-2_f32),
    ] {
        for shape in [
            vec![1i64, 13i64],
            vec![4, 256],
            vec![2, 7, 1280],
            vec![1, 4096],
            // Verify rows > 4096 (audio clip lengths) are NOT artificially capped at 4096.
            vec![5000, 64],
        ] {
            let hidden = *shape.last().unwrap();
            let w_vals: Vec<f32> = (0..hidden)
                .map(|i| 0.7 + (i as f32 * 0.03).sin() * 0.5)
                .collect();
            let lnb_vals: Vec<f32> = (0..hidden)
                .map(|i| (i as f32 * 0.07).cos() * 0.25)
                .collect();
            let b_vals: Vec<f32> = (0..hidden).map(|i| (i as f32 * 0.11).sin() * 0.3).collect();

            let w = MxArray::from_float32(&w_vals, &[hidden])
                .unwrap()
                .astype(dtype)
                .unwrap();
            let ln_b = MxArray::from_float32(&lnb_vals, &[hidden])
                .unwrap()
                .astype(dtype)
                .unwrap();
            let bias = MxArray::from_float32(&b_vals, &[hidden])
                .unwrap()
                .astype(dtype)
                .unwrap();
            let ln = LayerNorm::from_weights(&w, Some(&ln_b), Some(eps)).unwrap();

            let n = shape.iter().product::<i64>() as usize;
            let xv: Vec<f32> = (0..n).map(|i| (i as f32 * 0.17).sin() * 2.0).collect();
            let rv: Vec<f32> = (0..n).map(|i| (i as f32 * 0.29).cos() * 1.5).collect();
            let x = MxArray::from_float32(&xv, &shape)
                .unwrap()
                .astype(dtype)
                .unwrap();
            let res = MxArray::from_float32(&rv, &shape)
                .unwrap()
                .astype(dtype)
                .unwrap();

            for with_bias in [false, true] {
                let b_opt = with_bias.then_some(&bias);
                let (h, normed) = ln
                    .forward_bias_residual_add(&x, b_opt, &res)
                    .expect("fused add_bias_layernorm declined valid contract");
                assert_eq!(h.dtype().unwrap(), dtype);
                assert_eq!(normed.dtype().unwrap(), dtype);
                assert_eq!(h.shape().unwrap().as_ref(), shape.as_slice());
                assert_eq!(normed.shape().unwrap().as_ref(), shape.as_slice());

                // Compare against the actual Rust fallback:
                //   with_bias = bias.map_or(x, |b| x.add(b))
                //   h_ref = with_bias.add(res)
                //   normed_ref = ln.forward(h_ref)
                let with_bias_ref = match b_opt {
                    Some(b) => x.add(b).unwrap(),
                    None => x.clone(),
                };
                let h_ref = with_bias_ref.add(&res).unwrap();
                let normed_ref = ln.forward(&h_ref).unwrap();

                let got_h = h.to_float32_vec().unwrap();
                let want_h = h_ref.to_float32_vec().unwrap();
                let got_n = normed.to_float32_vec().unwrap();
                let want_n = normed_ref.to_float32_vec().unwrap();
                assert_eq!(
                    got_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "h mismatch dtype={dtype:?} shape={shape:?} bias={with_bias}"
                );
                for (i, (gn, wn)) in got_n.iter().zip(&want_n).enumerate() {
                    assert!(
                        (gn - wn).abs() <= tol * (1.0 + wn.abs()),
                        "normed mismatch dtype={dtype:?} shape={shape:?} bias={with_bias} idx={i}: got {gn} want {wn}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_fused_add_bias_layernorm_bf16_cancellation_bit_exact() {
    if !host_has_metal() && !cuda_ops_available() {
        return;
    }
    // In BF16 (7-bit mantissa), 1.0 + 2^-8 rounds to 1.0 (tie-to-even), so
    // (1.0 + 2^-8) + (-1.0) == 0.0 when x + bias rounds to BF16 before adding
    // res, whereas keeping x + bias in F32 before adding res produces 2^-8.
    let hidden = 16i64;
    let eps = 1e-5f64;
    let half_ulp = 2.0_f32.powi(-8);
    let one_ulp = 2.0_f32.powi(-7);

    let w = MxArray::from_float32(
        &(0..hidden)
            .map(|i| 0.8 + (i as f32) * 0.05)
            .collect::<Vec<_>>(),
        &[hidden],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let ln_b = MxArray::from_float32(
        &(0..hidden)
            .map(|i| -0.2 + (i as f32) * 0.03)
            .collect::<Vec<_>>(),
        &[hidden],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let ln = LayerNorm::from_weights(&w, Some(&ln_b), Some(eps)).unwrap();

    // Row 0: pure cancellation (x = 1.0, bias = 2^-8, res = -1.0) -> h == 0.0.
    // Row 1: alternating cancellation (2^-8 -> 0.0) and non-cancellation (2^-7 -> 2^-7)
    //        so LayerNorm mean/variance also depend on exact intermediate rounding.
    let mut x_vals = vec![1.0_f32; (2 * hidden) as usize];
    let mut res_vals = vec![-1.0_f32; (2 * hidden) as usize];
    for c in 0..hidden as usize {
        if c % 2 == 1 {
            // On row 1 odd lanes, set res = -1.0 + 2^-7 so only even lanes cancel to 0.0
            // while bias stays uniform 2^-8 across the hidden axis.
            res_vals[hidden as usize + c] = -1.0 + one_ulp;
            x_vals[hidden as usize + c] = 1.0;
        }
    }
    let bias = MxArray::from_float32(&vec![half_ulp; hidden as usize], &[hidden])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let x = MxArray::from_float32(&x_vals, &[2, hidden])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let res = MxArray::from_float32(&res_vals, &[2, hidden])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

    let (h, normed) = ln
        .forward_bias_residual_add(&x, Some(&bias), &res)
        .expect("fused add_bias_layernorm declined valid BF16 contract");
    let biased = x.add(&bias).unwrap();
    let h_ref = biased.add(&res).unwrap();
    let normed_ref = ln.forward(&h_ref).unwrap();

    let got_h = h.to_float32_vec().unwrap();
    let want_h = h_ref.to_float32_vec().unwrap();
    // Verify row 0 actually cancelled to exact 0.0 (proving BF16 rounding of x + bias).
    assert!(
        got_h[..hidden as usize].iter().all(|&v| v == 0.0),
        "expected BF16 cancellation to 0.0 on row 0, got {:?}",
        &got_h[..hidden as usize]
    );
    assert_eq!(
        got_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "BF16 cancellation h must be bit-identical to Rust fallback"
    );

    let got_n = normed.to_float32_vec().unwrap();
    let want_n = normed_ref.to_float32_vec().unwrap();
    for (i, (gn, wn)) in got_n.iter().zip(&want_n).enumerate() {
        assert!(
            (gn - wn).abs() <= 2e-2 * (1.0 + wn.abs()),
            "BF16 cancellation normed mismatch idx={i}: got {gn} want {wn}"
        );
    }
}

#[test]
fn test_fused_add_bias_layernorm_bf16_affine_cast_bit_exact() {
    if !host_has_metal() && !cuda_ops_available() {
        return;
    }
    // Alternating residual ±0.0625 with x = 0, eps = 1e-5 gives
    // (h - mean) * rsqrt(var + eps) ≈ ±0.998721.
    // Pinned MLX casts that normalized value to BF16 (±1.0) BEFORE multiplying
    // by weight (256.0) and adding ln_bias (-256.0), yielding exact 0.0 on the
    // positive lanes. Computing the affine transform in FP32 before casting to
    // BF16 would yield ~-0.328125 instead.
    let hidden = 16i64;
    let rows = 2i64;
    let eps = 1e-5f64;

    let w = MxArray::from_float32(&vec![256.0_f32; hidden as usize], &[hidden])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let ln_b = MxArray::from_float32(&vec![-256.0_f32; hidden as usize], &[hidden])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let ln = LayerNorm::from_weights(&w, Some(&ln_b), Some(eps)).unwrap();

    let x = MxArray::zeros(&[rows, hidden], Some(DType::BFloat16)).unwrap();
    let bias_zero = MxArray::zeros(&[hidden], Some(DType::BFloat16)).unwrap();
    let res_vals: Vec<f32> = (0..(rows * hidden) as usize)
        .map(|i| if i % 2 == 0 { 0.0625 } else { -0.0625 })
        .collect();
    let res = MxArray::from_float32(&res_vals, &[rows, hidden])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

    for with_bias in [false, true] {
        let b_opt = with_bias.then_some(&bias_zero);
        let (h, normed) = ln
            .forward_bias_residual_add(&x, b_opt, &res)
            .expect("fused add_bias_layernorm declined valid BF16 contract");
        let with_bias_ref = match b_opt {
            Some(b) => x.add(b).unwrap(),
            None => x.clone(),
        };
        let h_ref = with_bias_ref.add(&res).unwrap();
        let normed_ref = ln.forward(&h_ref).unwrap();

        let got_h = h.to_float32_vec().unwrap();
        let want_h = h_ref.to_float32_vec().unwrap();
        let got_n = normed.to_float32_vec().unwrap();
        let want_n = normed_ref.to_float32_vec().unwrap();

        for (i, &val) in got_n.iter().enumerate() {
            if i % 2 == 0 {
                assert_eq!(
                    val, 0.0,
                    "with_bias={with_bias} lane {i}: expected exact 0.0 from pre-affine BF16 cast, got {val}"
                );
            }
        }
        assert_eq!(
            got_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "with_bias={with_bias}: h must match eager bit-for-bit"
        );
        assert_eq!(
            got_n.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want_n.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "with_bias={with_bias}: normed must match eager LayerNorm::forward bit-for-bit"
        );
    }

    // Non-power-of-two weight: [1, -1, 0] with eps=1e-5, w=127.5, ln_bias=-156.0.
    // Verifies fused LayerNorm matches the backend's eager `LayerNorm::forward`
    // bit-for-bit on non-power-of-two affine weights (CUDA accumulates `w * norm_t
    // + ln_bias` in FP32 -> 0.38671875; Metal rounds `w * norm_t` in BF16 -> 0.0).
    let w3 = MxArray::from_float32(&[127.5_f32; 3], &[3])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let lnb3 = MxArray::from_float32(&[-156.0_f32; 3], &[3])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let ln3 = LayerNorm::from_weights(&w3, Some(&lnb3), Some(eps)).unwrap();
    let x3 = MxArray::zeros(&[1, 3], Some(DType::BFloat16)).unwrap();
    let res3 = MxArray::from_float32(&[1.0_f32, -1.0, 0.0], &[1, 3])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let (_, got3) = ln3
        .forward_bias_residual_add(&x3, None, &res3)
        .expect("fused add_bias_layernorm declined valid [1, 3] BF16 contract");
    let want3 = ln3.forward(&res3).unwrap();
    assert_eq!(
        got3.to_float32_vec()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        want3
            .to_float32_vec()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "non-power-of-two BF16 affine product rounding must match eager LayerNorm::forward bit-for-bit"
    );
}

#[test]
fn test_fused_add_bias_layernorm_contract_misses() {
    if !host_has_metal() && !cuda_ops_available() {
        return;
    }
    let ln = LayerNorm::new(64, Some(1e-5)).unwrap();
    let x = MxArray::from_float32(&vec![0.1; 4 * 64], &[4, 64]).unwrap();
    let res = MxArray::from_float32(&vec![0.2; 4 * 64], &[4, 64]).unwrap();
    // Dtype mismatch between weight (f32) and x (bf16) -> None
    let xb = x.astype(DType::BFloat16).unwrap();
    let rb = res.astype(DType::BFloat16).unwrap();
    assert!(ln.forward_bias_residual_add(&xb, None, &rb).is_none());
    // Shape mismatch -> None
    let res_bad = MxArray::from_float32(&vec![0.1; 4 * 32], &[4, 32]).unwrap();
    assert!(ln.forward_bias_residual_add(&x, None, &res_bad).is_none());
    // Non-1D broadcastable bias `[2, 1]` on `[2, 2]` must NOT be reinterpreted as `[2]`
    let ln2 = LayerNorm::new(2, Some(1e-5)).unwrap();
    let x2 = MxArray::zeros(&[2, 2], Some(DType::Float32)).unwrap();
    let res2 = MxArray::zeros(&[2, 2], Some(DType::Float32)).unwrap();
    let bias_col = MxArray::from_float32(&[1.0, 3.0], &[2, 1]).unwrap();
    assert!(
        ln2.forward_bias_residual_add(&x2, Some(&bias_col), &res2)
            .is_none(),
        "broadcast [2, 1] bias must decline fused channel-bias fast path"
    );
    // Axis > 4096 -> None
    let ln_big = LayerNorm::new(4097, Some(1e-5)).unwrap();
    let x_big = MxArray::zeros(&[1, 4097], Some(DType::Float32)).unwrap();
    assert!(
        ln_big
            .forward_bias_residual_add(&x_big, None, &x_big)
            .is_none()
    );
}
