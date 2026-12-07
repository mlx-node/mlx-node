use mlx_core::array::{DType, MxArray};
use mlx_core::disk_tier::binary_codec::{Reader, Writer};

#[test]
fn dtype_i8_roundtrip_and_truncation_rejection() {
    let codes_in: Vec<i8> = (-127..=127i8).cycle().take(128).collect();
    let scales_in: Vec<u16> = vec![0x3f80, 0x4000, 0x7fc0, 0x0000];
    let f32_in: Vec<f32> = vec![1.5, -2.25, 0.0, 3.75];

    let codes = MxArray::from_int8(&codes_in, &[1, 4, 32]).unwrap();
    let scales = MxArray::from_bfloat16(&scales_in, &[1, 4, 1]).unwrap();
    let f32_arr = MxArray::from_float32(&f32_in, &[4]).unwrap();

    let mut writer = Writer(Vec::new());
    assert!(
        writer
            .arrays(&[Some(&codes), Some(&scales), None, Some(&f32_arr)], true)
            .unwrap()
    );
    let bytes = writer.into_inner();

    let mut reader = Reader::new(&bytes);
    let decoded = reader.arrays(4, true).unwrap();
    assert!(reader.at_end());
    assert_eq!(decoded.len(), 4);

    let d_codes = decoded[0].as_ref().unwrap();
    assert_eq!(d_codes.dtype().unwrap(), DType::Int8);
    assert_eq!(d_codes.shape().unwrap().as_ref(), &[1, 4, 32]);
    assert_eq!(d_codes.to_int8().unwrap(), codes_in);

    let d_scales = decoded[1].as_ref().unwrap();
    assert_eq!(d_scales.dtype().unwrap(), DType::BFloat16);
    assert_eq!(d_scales.to_uint16_native().unwrap(), scales_in);

    assert!(decoded[2].is_none());

    let d_f32 = decoded[3].as_ref().unwrap();
    assert_eq!(d_f32.dtype().unwrap(), DType::Float32);
    assert_eq!(d_f32.to_float32_vec().unwrap(), f32_in);

    // Truncated payload must be rejected cleanly.
    let mut truncated = Reader::new(&bytes[..bytes.len() - 1]);
    assert!(truncated.raw_arrays(4, true).is_none());
}
