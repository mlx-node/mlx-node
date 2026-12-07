use mlx_core::array::{DType, MxArray};
use mlx_core::nn::Linear;

#[test]
fn addmm_bias_broadcast_rank() {
    // a [2,3] @ b [3,4] -> [2,4]; add c. Test 1D c[4] vs 2D c[1,4] vs c[2,4].
    let a = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let b = MxArray::from_float32(
        &[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0],
        &[3, 4],
    )
    .unwrap();
    // a@b row0 = [1, 2, 3, 1+2+3=6]; row1 = [4, 5, 6, 15]
    let probe = |c: &MxArray, label: &str| {
        let out = a.addmm(c, &b, None, None).unwrap();
        let got = out.to_float32().unwrap();
        eprintln!("[addmm c={label}] out[0]={:?}", &got[..4]);
        got
    };
    let c1d = MxArray::from_float32(&[10.0, 20.0, 30.0, 40.0], &[4]).unwrap();
    let c2d_row = MxArray::from_float32(&[10.0, 20.0, 30.0, 40.0], &[1, 4]).unwrap();
    let c2d_full =
        MxArray::from_float32(&[10.0, 20.0, 30.0, 40.0, 10.0, 20.0, 30.0, 40.0], &[2, 4]).unwrap();
    let g1 = probe(&c1d, "[4]");
    let g2 = probe(&c2d_row, "[1,4]");
    let g3 = probe(&c2d_full, "[2,4]");
    // matmul + add (candidate fix)
    let add_out = a
        .matmul(&b)
        .unwrap()
        .add(&c1d)
        .unwrap()
        .to_float32()
        .unwrap();
    eprintln!("[matmul+add c=[4]] out[0]={:?}", &add_out[..4]);
    // a@b[0] = [1,2,3,6]; +c = [11,22,33,46]
    eprintln!(
        "applies bias -> 1D-c:{} 2D-row-c:{} 2D-full-c:{} matmul+add:{}",
        (g1[0] - 11.0).abs() < 1e-3,
        (g2[0] - 11.0).abs() < 1e-3,
        (g3[0] - 11.0).abs() < 1e-3,
        (add_out[0] - 11.0).abs() < 1e-3
    );
}

#[test]
fn linear_forward_applies_bias() {
    // weight [out=4, in=3], bias [4], input [2,3].
    // expected = input @ weight.T + bias
    let weight = MxArray::from_float32(
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        &[4, 3],
    )
    .unwrap();
    let bias = MxArray::from_float32(&[10.0, 20.0, 30.0, 40.0], &[4]).unwrap();
    let lin = Linear::from_weights(&weight, Some(&bias)).unwrap();

    let input = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let out = lin.forward(&input).unwrap();
    let got = out.to_float32().unwrap();
    let want = [11.0, 22.0, 33.0, 46.0, 14.0, 25.0, 36.0, 55.0];
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            (g - w).abs() < 1e-3,
            "bias not applied at {i}: got {g}, want {w} (no-bias would be {})",
            w - [10.0, 20.0, 30.0, 40.0][i % 4]
        );
    }
}

#[test]
fn mxfp4_backend_and_clone_match_dequantized_reference() {
    let weight_values: Vec<f32> = (0..8 * 64)
        .map(|index| ((index % 17) as f32 - 8.0) * 0.025)
        .collect();
    let weight = MxArray::from_float32(&weight_values, &[8, 64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let mut packed = std::ptr::null_mut();
    let mut scales = std::ptr::null_mut();
    let mut biases = std::ptr::null_mut();
    let ok = unsafe {
        mlx_sys::mlx_quantize(
            weight.as_raw_ptr(),
            32,
            4,
            c"mxfp4".as_ptr(),
            &mut packed,
            &mut scales,
            &mut biases,
        )
    };
    assert!(ok);
    assert!(biases.is_null());
    let packed = MxArray::from_handle(packed, "mxfp4_linear_weight").unwrap();
    let scales = MxArray::from_handle(scales, "mxfp4_linear_scales").unwrap();

    let mut linear = Linear::new(64, 8, Some(false)).unwrap();
    linear
        .load_quantized_mode(&packed, &scales, None, 32, 4, "mxfp4")
        .unwrap();
    let input_values: Vec<f32> = (0..64)
        .map(|index| ((index % 11) as f32 - 5.0) * 0.05)
        .collect();
    let input = MxArray::from_float32(&input_values, &[1, 64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let got = linear.forward(&input).unwrap().to_float32().unwrap();
    let cloned = linear
        .clone()
        .forward(&input)
        .unwrap()
        .to_float32()
        .unwrap();

    let dense_handle = unsafe {
        mlx_sys::mlx_dequantize(
            packed.as_raw_ptr(),
            scales.as_raw_ptr(),
            std::ptr::null_mut(),
            32,
            4,
            -1,
            c"mxfp4".as_ptr(),
        )
    };
    let dense = MxArray::from_handle(dense_handle, "mxfp4_linear_reference").unwrap();
    let reference = input
        .matmul(&dense.transpose(Some(&[1, 0])).unwrap())
        .unwrap()
        .to_float32()
        .unwrap();
    for (index, ((got, cloned), reference)) in got
        .iter()
        .zip(cloned.iter())
        .zip(reference.iter())
        .enumerate()
    {
        assert!((got - reference).abs() < 5e-3, "output {index}");
        assert!((cloned - reference).abs() < 5e-3, "clone output {index}");
    }
}

#[test]
fn affine_quantized_forward_restores_bfloat16_after_additive_bias() {
    let input =
        MxArray::from_bfloat16(&[half::bf16::from_f32(0.5).to_bits(); 32], &[1, 32]).unwrap();
    let weight = MxArray::from_uint32(&[0x7654_3210; 4], &[1, 4]).unwrap();
    let scales = MxArray::from_float16(&[half::f16::from_f32(0.03125).to_bits()], &[1, 1]).unwrap();
    let biases = MxArray::from_float16(&[half::f16::from_f32(-0.25).to_bits()], &[1, 1]).unwrap();
    let additive_bias = MxArray::from_float32(&[0.00390625], &[1]).unwrap();

    let raw_handle = unsafe {
        mlx_sys::mlx_quantized_matmul(
            input.as_raw_ptr(),
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases.as_raw_ptr(),
            true,
            32,
            4,
            c"affine".as_ptr(),
        )
    };
    let raw = MxArray::from_handle(raw_handle, "test_raw_affine_linear").unwrap();
    assert_eq!(raw.dtype().unwrap(), DType::Float32);
    let expected = raw
        .add(&additive_bias)
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

    let mut linear = Linear::new(32, 1, Some(false)).unwrap();
    linear
        .load_quantized(&weight, &scales, Some(&biases), 32, 4)
        .unwrap();
    linear.set_bias(Some(&additive_bias)).unwrap();
    let actual = linear.forward(&input).unwrap();
    assert_eq!(actual.dtype().unwrap(), DType::BFloat16);
    actual.eval();
    expected.eval();
    assert_eq!(
        actual.to_uint16_native().unwrap(),
        expected.to_uint16_native().unwrap(),
        "the additive bias must be applied before the projection-boundary cast"
    );
}
