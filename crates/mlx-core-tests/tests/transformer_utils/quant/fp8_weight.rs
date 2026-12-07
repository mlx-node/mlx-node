use mlx_core::array::{DType, MxArray};
use mlx_core::quant::fp8_weight::{quantize_per_output_channel, validate_and_dequantize};

#[test]
fn plain_fp8_roundtrip_has_expected_storage_contract() {
    let source = MxArray::from_float32(&[0.0, 1.0, -2.0, 0.5, 3.0, -1.5, 0.25, -0.75], &[2, 4])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let (weight, scales) = quantize_per_output_channel(&source, "test").unwrap();
    assert_eq!(weight.dtype().unwrap(), DType::Uint8);
    assert_eq!(weight.shape().unwrap().to_vec(), vec![2, 4]);
    assert_eq!(scales.dtype().unwrap(), DType::BFloat16);
    assert_eq!(scales.shape().unwrap().to_vec(), vec![2, 1]);

    let dequant = validate_and_dequantize(&weight, &scales, 2, "test").unwrap();
    assert_eq!(dequant.dtype().unwrap(), DType::BFloat16);
    assert_eq!(dequant.shape().unwrap().to_vec(), vec![2, 4]);
    let got = dequant
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    let want = source.astype(DType::Float32).unwrap().to_float32().unwrap();
    for (got, want) in got.iter().zip(want.iter()) {
        assert!((got - want).abs() <= 0.06, "got={got}, want={want}");
    }
}

#[test]
fn plain_fp8_validation_rejects_wrong_scale_shape_and_dtype() {
    let weight = MxArray::from_uint8(&[0; 8], &[2, 4]).unwrap();
    let bad_shape = MxArray::from_float32(&[1.0, 1.0], &[2]).unwrap();
    assert!(validate_and_dequantize(&weight, &bad_shape, 2, "bad-shape").is_err());

    let bad_dtype = MxArray::from_uint8(&[1, 1], &[2, 1]).unwrap();
    assert!(validate_and_dequantize(&weight, &bad_dtype, 2, "bad-dtype").is_err());

    let zero_scale = MxArray::from_float32(&[0.0, 1.0], &[2, 1]).unwrap();
    assert!(validate_and_dequantize(&weight, &zero_scale, 2, "zero-scale").is_err());

    // E4M3 reserves 0x7f/0xff for NaN. Reject such bytes at load rather
    // than allowing a malformed checkpoint to poison every later matmul.
    let invalid_weight = MxArray::from_uint8(&[0x7f, 0, 0, 0, 0, 0, 0, 0], &[2, 4]).unwrap();
    let scales = MxArray::from_float32(&[1.0, 1.0], &[2, 1]).unwrap();
    assert!(validate_and_dequantize(&invalid_weight, &scales, 2, "invalid-byte").is_err());
}

#[test]
fn plain_fp8_quantization_rejects_non_float_or_non_finite_source() {
    let integer_source = MxArray::from_uint8(&[0; 8], &[2, 4]).unwrap();
    assert!(quantize_per_output_channel(&integer_source, "integer").is_err());

    let non_finite = MxArray::from_float32(
        &[0.0, 1.0, f32::INFINITY, 0.5, 3.0, -1.5, 0.25, -0.75],
        &[2, 4],
    )
    .unwrap();
    assert!(quantize_per_output_channel(&non_finite, "non-finite").is_err());
}
