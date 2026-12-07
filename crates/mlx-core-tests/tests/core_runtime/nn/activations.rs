use mlx_core::array::{DType, MxArray};
use mlx_core::nn::Activations;

#[test]
fn compiled_sigmoid_mul_preserves_dtype_and_handles_changing_layouts() {
    for (dtype, tolerance) in [
        (DType::Float32, 2e-6_f64),
        (DType::Float16, 0.002),
        (DType::BFloat16, 0.016),
    ] {
        // Singleton decode, batched verifier, and prefill. Only the gate
        // is transposed, exercising independently strided inputs.
        for (shape, transposed) in [
            ([1, 1, 4096], false),
            ([2, 17, 33], true),
            ([1, 512, 33], false),
        ] {
            let n = shape.iter().product::<i64>() as usize;
            let gates: Vec<f32> = (0..n)
                .map(|i| [-100.0, -20.0, -2.0, -0.1, 0.0, 0.1, 2.0, 20.0, 100.0][i % 9])
                .collect();
            let values: Vec<f32> = (0..n).map(|i| ((i % 31) as f32 - 15.0) / 7.0).collect();
            let gate_shape = if transposed {
                [shape[0], shape[2], shape[1]]
            } else {
                shape
            };
            let mut gate = MxArray::from_float32(&gates, &gate_shape)
                .unwrap()
                .astype(dtype)
                .unwrap();
            if transposed {
                gate = gate.transpose(Some(&[0, 2, 1])).unwrap();
            }
            let value = MxArray::from_float32(&values, &shape)
                .unwrap()
                .astype(dtype)
                .unwrap();
            let result = Activations::sigmoid_mul_compiled(&gate, &value).unwrap();
            assert_eq!(result.dtype().unwrap(), dtype);
            assert_eq!(result.shape().unwrap().to_vec(), shape);
            let actual = result.astype(DType::Float32).unwrap().to_float32().unwrap();
            let g = gate.astype(DType::Float32).unwrap().to_float32().unwrap();
            let v = value.astype(DType::Float32).unwrap().to_float32().unwrap();
            for i in 0..n {
                let expected = f64::from(v[i]) / (1.0 + (-f64::from(g[i])).exp());
                let error = (f64::from(actual[i]) - expected).abs();
                assert!(
                    actual[i].is_finite() && error <= tolerance * (1.0 + expected.abs()),
                    "{dtype:?} shape={shape:?} transposed={transposed} index={i}: actual={} expected={expected}",
                    actual[i]
                );
            }
        }
    }
}

#[test]
fn compiled_swiglu_preserves_dtype_and_handles_changing_shapes() {
    // Decode, verifier, and prefill shapes share the shapeless compiled
    // function. Transposed inputs also exercise non-contiguous layouts.
    for (dtype, tolerance) in [
        (DType::Float32, 2e-6_f64),
        (DType::Float16, 0.002),
        (DType::BFloat16, 0.016),
    ] {
        for (rows, width, transposed) in [(1, 19968, false), (17, 33, true), (512, 33, false)] {
            let n = rows * width;
            let gates: Vec<f32> = (0..n)
                .map(|i| [-100.0, -20.0, -2.0, -0.1, 0.0, 0.1, 2.0, 20.0, 100.0][i % 9])
                .collect();
            let ups: Vec<f32> = (0..n).map(|i| ((i % 31) as f32 - 15.0) / 7.0).collect();
            let shape = [1, rows as i64, width as i64];
            let mut gate = MxArray::from_float32(&gates, &shape)
                .unwrap()
                .astype(dtype)
                .unwrap();
            let mut up = MxArray::from_float32(&ups, &shape)
                .unwrap()
                .astype(dtype)
                .unwrap();
            if transposed {
                gate = gate.transpose(Some(&[0, 2, 1])).unwrap();
                up = up.transpose(Some(&[0, 2, 1])).unwrap();
            }
            let result = Activations::swiglu_compiled(&gate, &up).unwrap();
            assert_eq!(result.dtype().unwrap(), dtype);
            assert_eq!(
                result.shape().unwrap().to_vec(),
                gate.shape().unwrap().to_vec()
            );
            let actual = result.astype(DType::Float32).unwrap().to_float32().unwrap();
            let g = gate.astype(DType::Float32).unwrap().to_float32().unwrap();
            let u = up.astype(DType::Float32).unwrap().to_float32().unwrap();
            for i in 0..n {
                let expected = f64::from(g[i]) / (1.0 + (-f64::from(g[i])).exp()) * f64::from(u[i]);
                let error = (f64::from(actual[i]) - expected).abs();
                assert!(
                    actual[i].is_finite() && error <= tolerance * (1.0 + expected.abs()),
                    "{dtype:?} shape={shape:?} transposed={transposed} index={i}: actual={} expected={expected}",
                    actual[i]
                );
            }
        }
    }
}

#[test]
fn gelu_exact_preserves_dtype_and_matches_erf_formula() {
    // A float32 constant anywhere in this chain used to widen bf16
    // activation streams (the Qwen3-ASR encoder, then its whole decoder)
    // to float32 for every downstream op.
    let inputs = [-6.0f32, -2.0, -0.5, 0.0, 0.5, 1.0, 3.0, 8.0];
    // PyTorch F.gelu(approximate="none") on the same inputs.
    let reference = [
        -5.9e-9_f32,
        -0.045_500_26,
        -0.154_268_77,
        0.0,
        0.345_731_23,
        0.841_344_8,
        2.995_950_4,
        8.0,
    ];
    for (dtype, tolerance) in [
        (DType::Float32, 1e-6_f32),
        (DType::Float16, 0.01),
        (DType::BFloat16, 0.05),
    ] {
        let input = MxArray::from_float32(&inputs, &[inputs.len() as i64])
            .unwrap()
            .astype(dtype)
            .unwrap();
        let result = Activations::gelu_exact(&input).unwrap();
        assert_eq!(result.dtype().unwrap(), dtype);
        let actual = result.astype(DType::Float32).unwrap().to_float32().unwrap();
        for ((x, got), expected) in inputs.iter().zip(actual.iter()).zip(reference) {
            assert!(
                (got - expected).abs() <= tolerance * expected.abs().max(1.0),
                "{dtype:?} gelu({x}) = {got}, expected {expected}"
            );
        }
    }
}

/// The compiled GELU (Qwen3-ASR encoder, Qwen3-TTS codec) and SwiGLU
/// (fused Qwen3 decode step) kernels replaced the separate ops below, and
/// those models' output bytes must not move: every fused value must equal
/// the separate ops bit for bit. All bf16 and f16 values; f32 at every
/// sign and exponent.
#[test]
fn compiled_gelu_exact_and_swiglu_match_separate_ops_bit_for_bit() {
    let bits = |a: &MxArray| -> Vec<u32> {
        if a.dtype().unwrap() == DType::Float32 {
            a.to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        } else {
            a.to_uint16_native()
                .unwrap()
                .into_iter()
                .map(u32::from)
                .collect()
        }
    };
    let check = |what: &str, fused: &MxArray, separate: &MxArray| {
        assert_eq!(fused.dtype().unwrap(), separate.dtype().unwrap());
        let (f, s) = (bits(fused), bits(separate));
        assert_eq!(f.len(), s.len());
        let differ = f.iter().zip(&s).filter(|(a, b)| a != b).count();
        assert_eq!(differ, 0, "{what}: {differ} of {} differ", f.len());
    };
    let array = |values: &[f32], dtype: DType| {
        MxArray::from_float32(values, &[values.len() as i64])
            .unwrap()
            .astype(dtype)
            .unwrap()
    };
    let every_16_bit = |dtype: DType| -> Vec<f32> {
        (0..=u16::MAX)
            .map(|p| match dtype {
                DType::BFloat16 => f32::from_bits(u32::from(p) << 16),
                _ => half::f16::from_bits(p).to_f32(),
            })
            .collect()
    };
    let f32_sample: Vec<f32> = (0..512u32)
        .flat_map(|sign_exp| {
            (0..4096u32)
                .map(move |m| f32::from_bits(sign_exp << 23 | (m.wrapping_mul(0x9E37_79B1) >> 9)))
        })
        .collect();
    let ups: Vec<f32> = [
        -130, -126, -100, -20, -8, -3, -1, 0, 1, 3, 8, 15, 60, 100, 127,
    ]
    .into_iter()
    .flat_map(|e| [1.0f32, 1.3, 1.7, -1.0, -1.3, -1.7].map(|m| m * 2f32.powi(e)))
    .chain([0.0, -0.0])
    .collect();

    for (dtype, gates) in [
        (DType::BFloat16, every_16_bit(DType::BFloat16)),
        (DType::Float16, every_16_bit(DType::Float16)),
        (DType::Float32, f32_sample.clone()),
    ] {
        let x = array(&gates, dtype);
        let erf = x
            .mul_scalar(std::f64::consts::FRAC_1_SQRT_2)
            .unwrap()
            .erf()
            .unwrap();
        let separate = x
            .mul(&erf.add_scalar(1.0).unwrap())
            .unwrap()
            .mul_scalar(0.5)
            .unwrap();
        check(
            &format!("gelu_exact {dtype:?}"),
            &Activations::gelu_exact(&x).unwrap(),
            &separate,
        );

        let (gate, up) = if dtype == DType::Float32 {
            let mut shuffled = gates.clone();
            shuffled.rotate_left(gates.len() / 3);
            (gates, shuffled)
        } else {
            let gate = gates.repeat(ups.len());
            let up = ups
                .iter()
                .flat_map(|&u| std::iter::repeat_n(u, gates.len()))
                .collect();
            (gate, up)
        };
        let (gate, up) = (array(&gate, dtype), array(&up, dtype));
        let separate = Activations::sigmoid(&gate)
            .unwrap()
            .mul(&gate)
            .unwrap()
            .mul(&up)
            .unwrap();
        check(
            &format!("swiglu {dtype:?}"),
            &Activations::swiglu_compiled(&gate, &up).unwrap(),
            &separate,
        );
    }
}

#[test]
fn test_hard_swish() {
    // hardswish(x) = x * clamp(x + 3, 0, 6) / 6
    let input = MxArray::from_float32(&[-4.0, -3.0, -1.0, 0.0, 1.0, 1.5, 3.0, 4.0], &[8]).unwrap();
    let result = Activations::hard_swish(&input).unwrap();
    result.eval();
    let data: Vec<f32> = result.to_float32().unwrap().to_vec();

    // x=-4: -4 * clamp(-1, 0, 6) / 6 = 0
    assert!((data[0] - 0.0).abs() < 1e-6);
    // x=-3: -3 * clamp(0, 0, 6) / 6 = 0
    assert!((data[1] - 0.0).abs() < 1e-6);
    // x=-1: -1 * clamp(2, 0, 6) / 6 = -1 * 2/6 = -0.3333
    assert!((data[2] - (-1.0 / 3.0)).abs() < 1e-5);
    // x=0: 0 * clamp(3, 0, 6) / 6 = 0
    assert!((data[3] - 0.0).abs() < 1e-6);
    // x=1: 1 * clamp(4, 0, 6) / 6 = 4/6 = 0.6667
    assert!((data[4] - (4.0 / 6.0)).abs() < 1e-5);
    // x=1.5: 1.5 * clamp(4.5, 0, 6) / 6 = 1.5 * 4.5/6 = 1.125
    assert!((data[5] - 1.125).abs() < 1e-5);
    // x=3: 3 * clamp(6, 0, 6) / 6 = 3
    assert!((data[6] - 3.0).abs() < 1e-6);
    // x=4: 4 * clamp(7, 0, 6) / 6 = 4
    assert!((data[7] - 4.0).abs() < 1e-6);
}

#[test]
fn test_hard_sigmoid() {
    // hardsigmoid(x) = clamp(x / 6 + 0.5, 0, 1)
    let input = MxArray::from_float32(&[-6.0, -3.0, 0.0, 3.0, 6.0], &[5]).unwrap();
    let result = Activations::hard_sigmoid(&input).unwrap();
    result.eval();
    let data: Vec<f32> = result.to_float32().unwrap().to_vec();

    // x=-6: clamp(-1 + 0.5, 0, 1) = clamp(-0.5, 0, 1) = 0
    assert!((data[0] - 0.0).abs() < 1e-6);
    // x=-3: clamp(-0.5 + 0.5, 0, 1) = clamp(0, 0, 1) = 0
    assert!((data[1] - 0.0).abs() < 1e-6);
    // x=0: clamp(0 + 0.5, 0, 1) = 0.5
    assert!((data[2] - 0.5).abs() < 1e-6);
    // x=3: clamp(0.5 + 0.5, 0, 1) = 1.0
    assert!((data[3] - 1.0).abs() < 1e-6);
    // x=6: clamp(1 + 0.5, 0, 1) = 1.0
    assert!((data[4] - 1.0).abs() < 1e-6);
}

#[test]
fn snake_beta_family_matches_eager_across_dtypes_and_layouts() {
    for (dtype, tol) in [
        (DType::Float32, 1e-5_f32),
        (DType::Float16, 2e-2_f32),
        (DType::BFloat16, 6e-2_f32),
    ] {
        for (shape, transposed) in [
            ([1, 7, 1], false),
            ([1, 7, 16], false),
            ([2, 11, 33], true),
            ([1, 64, 96], false),
            ([1, 16, 384], false),
        ] {
            let c = shape[2] as usize;
            let n = shape.iter().product::<i64>() as usize;
            let xv: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.19).sin()) * 2.5).collect();
            let rv: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.31).cos()) * 1.2).collect();
            let bv: Vec<f32> = (0..c).map(|i| (i as f32 * 0.23).sin() * 0.5).collect();
            let av: Vec<f32> = (0..c).map(|i| 0.5 + (i % 7) as f32 * 0.3).collect();
            let ibv: Vec<f32> = (0..c).map(|i| 0.25 + (i % 5) as f32 * 0.2).collect();

            let mut x = if transposed {
                MxArray::from_float32(&xv, &[shape[0], shape[2], shape[1]])
                    .unwrap()
                    .transpose(Some(&[0, 2, 1]))
                    .unwrap()
            } else {
                MxArray::from_float32(&xv, &shape).unwrap()
            }
            .astype(dtype)
            .unwrap();
            let res = MxArray::from_float32(&rv, &shape)
                .unwrap()
                .astype(dtype)
                .unwrap();
            let bias = MxArray::from_float32(&bv, &[c as i64])
                .unwrap()
                .astype(dtype)
                .unwrap();
            let alpha = MxArray::from_float32(&av, &[c as i64])
                .unwrap()
                .astype(dtype)
                .unwrap();
            let inv_beta = MxArray::from_float32(&ibv, &[c as i64])
                .unwrap()
                .astype(dtype)
                .unwrap();

            let eager_snake = |inp: &MxArray| -> Vec<f32> {
                let xf = inp.astype(DType::Float32).unwrap();
                let af = alpha.astype(DType::Float32).unwrap();
                let ibf = inv_beta.astype(DType::Float32).unwrap();
                let s = xf.mul(&af).unwrap().sin().unwrap().square().unwrap();
                xf.add(&s.mul(&ibf).unwrap())
                    .unwrap()
                    .astype(dtype)
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap()
            };

            // 1. snake_beta
            let y = Activations::snake_beta(&x, &alpha, &inv_beta).unwrap();
            assert_eq!(y.dtype().unwrap(), dtype);
            assert_eq!(y.shape().unwrap().as_ref(), &shape);
            let got = y.astype(DType::Float32).unwrap().to_float32_vec().unwrap();
            let want = eager_snake(&x);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= tol * (1.0 + w.abs()),
                    "snake_beta {dtype:?} shape={shape:?} T={transposed} idx={i}: got {g} want {w}"
                );
            }

            // 2. bias_snake_beta
            let yb = Activations::bias_snake_beta(&x, &bias, &alpha, &inv_beta).unwrap();
            assert_eq!(yb.dtype().unwrap(), dtype);
            assert_eq!(yb.shape().unwrap().as_ref(), &shape);
            let z_ref = x
                .astype(DType::Float32)
                .unwrap()
                .add(&bias.astype(DType::Float32).unwrap())
                .unwrap();
            let want_b = eager_snake(&z_ref);
            let got_b = yb.astype(DType::Float32).unwrap().to_float32_vec().unwrap();
            for (i, (g, w)) in got_b.iter().zip(&want_b).enumerate() {
                assert!(
                    (g - w).abs() <= tol * (1.0 + w.abs()),
                    "bias_snake_beta {dtype:?} shape={shape:?} idx={i}: got {g} want {w}"
                );
            }

            // 3. add_bias_residual_snake_beta (with and without bias)
            for with_bias in [false, true] {
                let b_opt = with_bias.then_some(&bias);
                let (h, yr) =
                    Activations::add_bias_residual_snake_beta(&x, b_opt, &res, &alpha, &inv_beta)
                        .unwrap();
                assert_eq!(h.dtype().unwrap(), dtype);
                assert_eq!(yr.dtype().unwrap(), dtype);
                assert_eq!(h.shape().unwrap().as_ref(), &shape);
                assert_eq!(yr.shape().unwrap().as_ref(), &shape);

                let mut hf_ref = x.astype(DType::Float32).unwrap();
                if with_bias {
                    hf_ref = hf_ref.add(&bias.astype(DType::Float32).unwrap()).unwrap();
                }
                hf_ref = hf_ref
                    .add(&res.astype(DType::Float32).unwrap())
                    .unwrap()
                    .astype(dtype)
                    .unwrap();
                let want_h = hf_ref
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();
                let got_h = h.astype(DType::Float32).unwrap().to_float32_vec().unwrap();
                let want_yr = eager_snake(&hf_ref);
                let got_yr = yr.astype(DType::Float32).unwrap().to_float32_vec().unwrap();
                for (i, ((gh, wh), (gy, wy))) in got_h
                    .iter()
                    .zip(&want_h)
                    .zip(got_yr.iter().zip(&want_yr))
                    .enumerate()
                {
                    assert!(
                        (gh - wh).abs() <= tol * (1.0 + wh.abs()),
                        "add_bias_res_snake h {dtype:?} bias={with_bias} idx={i}: got {gh} want {wh}"
                    );
                    assert!(
                        (gy - wy).abs() <= tol * (1.0 + wy.abs()),
                        "add_bias_res_snake y {dtype:?} bias={with_bias} idx={i}: got {gy} want {wy}"
                    );
                }
            }
            let _ = &mut x;
        }
    }
}

#[test]
fn bias_gelu_exact_preserves_dtype_and_matches_eager() {
    for dtype in [DType::Float32, DType::Float16, DType::BFloat16] {
        let shape = [2i64, 5, 16];
        let n = shape.iter().product::<i64>() as usize;
        let xv: Vec<f32> = (0..n).map(|i| (i as f32 * 0.27).sin() * 4.0).collect();
        let bv: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) * 0.25).collect();
        let x = MxArray::from_float32(&xv, &shape)
            .unwrap()
            .astype(dtype)
            .unwrap();
        let bias = MxArray::from_float32(&bv, &[16])
            .unwrap()
            .astype(dtype)
            .unwrap();

        let fused = Activations::bias_gelu_exact(&x, &bias).unwrap();
        assert_eq!(fused.dtype().unwrap(), dtype, "must not upcast to f32");
        assert_eq!(fused.shape().unwrap().as_ref(), &shape);

        let eager = Activations::gelu_exact(&x.add(&bias).unwrap()).unwrap();
        assert_eq!(eager.dtype().unwrap(), dtype);
        assert_eq!(
            fused.to_float32_vec().unwrap(),
            eager.to_float32_vec().unwrap(),
            "bias_gelu_exact must match gelu_exact(x + bias) for {dtype:?}"
        );
    }
}

#[test]
fn bias_gelu_exact_mixed_precision_promotes_and_matches_eager() {
    // BF16 x = 1.0 plus FP32 bias = -1.0 + 2^-10: downcasting bias to BF16
    // before addition would round bias to -1.0 and cancel z to exact 0.0.
    // Normal MLX promotion must compute z = 2^-10 in FP32 and match eager
    // gelu_exact(x + bias) bit-for-bit.
    let delta_bf16 = 2.0_f32.powi(-10);
    let x_bf16 = MxArray::from_float32(&[1.0, -2.0, 0.5, 3.0, 1.0, 0.0, -0.5, 2.0], &[2, 4])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let bias_f32 =
        MxArray::from_float32(&[-1.0 + delta_bf16, 0.125, -0.5 + delta_bf16, -2.5], &[4]).unwrap();

    let fused = Activations::bias_gelu_exact(&x_bf16, &bias_f32).unwrap();
    let eager = Activations::gelu_exact(&x_bf16.add(&bias_f32).unwrap()).unwrap();
    assert_eq!(fused.dtype().unwrap(), DType::Float32);
    assert_eq!(eager.dtype().unwrap(), DType::Float32);
    assert_eq!(fused.shape().unwrap().as_ref(), &[2, 4]);

    let fused_vals = fused.to_float32_vec().unwrap();
    let eager_vals = eager.to_float32_vec().unwrap();
    assert!(
        fused_vals[0] > 0.0 && fused_vals[4] > 0.0,
        "BF16 + FP32 cancellation lanes must remain nonzero: got {:?}",
        fused_vals
    );
    assert_eq!(
        fused_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        eager_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "BF16 + FP32 bias_gelu_exact must match eager gelu_exact(x + bias) bit-for-bit"
    );

    // Same check for FP16 x + FP32 bias where delta (2^-14) is below FP16 half-ULP at 1.0.
    let delta_f16 = 2.0_f32.powi(-14);
    let x_f16 = MxArray::from_float32(&[1.0, -1.5, 0.25, 2.0], &[1, 4])
        .unwrap()
        .astype(DType::Float16)
        .unwrap();
    let bias_f16_f32 =
        MxArray::from_float32(&[-1.0 + delta_f16, 0.25, -0.25 + delta_f16, -1.0], &[4]).unwrap();

    let fused_f16 = Activations::bias_gelu_exact(&x_f16, &bias_f16_f32).unwrap();
    let eager_f16 = Activations::gelu_exact(&x_f16.add(&bias_f16_f32).unwrap()).unwrap();
    assert_eq!(fused_f16.dtype().unwrap(), DType::Float32);
    let fused_f16_vals = fused_f16.to_float32_vec().unwrap();
    let eager_f16_vals = eager_f16.to_float32_vec().unwrap();
    assert!(
        fused_f16_vals[0] > 0.0,
        "FP16 + FP32 cancellation lane must remain nonzero: got {:?}",
        fused_f16_vals
    );
    assert_eq!(
        fused_f16_vals
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        eager_f16_vals
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "FP16 + FP32 bias_gelu_exact must match eager gelu_exact(x + bias) bit-for-bit"
    );
}

#[test]
fn swiglu_from_stacked_matches_separate_ops_bit_for_bit() {
    let bits = |a: &MxArray| -> Vec<u32> {
        if a.dtype().unwrap() == DType::Float32 {
            a.to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        } else {
            a.to_uint16_native()
                .unwrap()
                .into_iter()
                .map(u32::from)
                .collect()
        }
    };

    for dtype in [DType::BFloat16, DType::Float16, DType::Float32] {
        for (shape, transposed) in [
            (vec![1i64, 1, 2], false),
            (vec![1, 7, 66], false),
            (vec![2, 13, 512], true),
            (vec![1, 4, 6144], false),
            (vec![9, 128], false),
        ] {
            let last = *shape.last().unwrap() as usize;
            let inter = last / 2;
            let n: usize = shape.iter().map(|&d| d as usize).product();
            let vals: Vec<f32> = (0..n)
                .map(|i| {
                    let base = [-100.0, -20.0, -2.5, -0.25, 0.0, 0.25, 2.5, 20.0, 100.0][i % 9];
                    base + ((i % 17) as f32 - 8.0) * 0.13
                })
                .collect();
            let gate_up = if transposed && shape.len() == 3 {
                MxArray::from_float32(&vals, &[shape[0], shape[2], shape[1]])
                    .unwrap()
                    .transpose(Some(&[0, 2, 1]))
                    .unwrap()
            } else {
                MxArray::from_float32(&vals, &shape).unwrap()
            }
            .astype(dtype)
            .unwrap();

            let fused = Activations::swiglu_from_stacked(&gate_up).unwrap();
            let mut expected_shape = shape.clone();
            *expected_shape.last_mut().unwrap() = inter as i64;
            assert_eq!(fused.dtype().unwrap(), dtype);
            assert_eq!(fused.shape().unwrap().as_ref(), expected_shape.as_slice());

            let axis = shape.len() - 1;
            let gate = gate_up.slice_axis(axis, 0, inter as i64).unwrap();
            let up = gate_up.slice_axis(axis, inter as i64, last as i64).unwrap();
            let reference = Activations::swiglu_compiled(&gate, &up).unwrap();
            assert_eq!(
                bits(&fused),
                bits(&reference),
                "swiglu_from_stacked {dtype:?} shape={shape:?} transposed={transposed} must match bit-for-bit"
            );
        }
    }
}
