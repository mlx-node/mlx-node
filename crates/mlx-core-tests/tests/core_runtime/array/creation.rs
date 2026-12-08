use mlx_core::array::{DType, MxArray};

#[test]
fn to_fp8_roundtrips_representable_values() {
    // 1.5, -2.0, and 0.0 are exact E4M3 grid points → lossless roundtrip.
    let x = MxArray::from_float32(&[1.5, -2.0, 0.0], &[3]).unwrap();
    let q = x.to_fp8().unwrap();
    assert_eq!(q.dtype().unwrap(), DType::Uint8);
    let back = q.from_fp8(DType::Float32).unwrap();
    let v = back.to_float32().unwrap().as_ref().to_vec();
    assert_eq!(v, vec![1.5, -2.0, 0.0]);
}
