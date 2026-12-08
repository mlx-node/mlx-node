use mlx_core::array::{DType, MxArray};
use mlx_core::moe::switch::{SwitchLinear, SwitchProj};
use napi::bindgen_prelude::Result;

#[test]
fn dense_switch_linear_outer_scale_and_f16_overflow_guard() -> Result<()> {
    // E=2, N=4, K=16 dense Float16 weights with large values + small outer_scale so raw
    // F16 matmul (500 * 16 * 16 = 128000) would overflow Float16 (> 65504) without F32 promotion.
    let w_e0 = vec![500.0f32; 4 * 16];
    let w_e1 = vec![-250.0f32; 4 * 16];
    let mut w_all = Vec::new();
    w_all.extend_from_slice(&w_e0);
    w_all.extend_from_slice(&w_e1);
    let weight = MxArray::from_float32(&w_all, &[2, 4, 16])?.astype(DType::Float16)?;
    let scale = MxArray::from_float32(&[1.0 / 2560.0, 1.0 / 1280.0], &[2])?;

    let sl = SwitchLinear::from_weight(weight).with_outer_scale(scale);
    let proj = SwitchProj::Standard(sl);
    assert!(proj.outer_scale().is_some());
    assert_eq!(proj.weight_refs().len(), 2);

    let x = MxArray::from_float32(&[16.0f32; 16], &[1, 1, 1, 16])?.astype(DType::Float16)?;
    let idx = MxArray::from_int32(&[0, 1], &[1, 2])?;
    let y = proj.forward(&x, &idx, false)?;
    assert_eq!(y.dtype()?, DType::Float16);
    let vals = y.astype(DType::Float32)?.to_float32()?;
    // Expert 0: 16 * 16 * 500 / 2560 = 50.0 (would be Inf in F16 without guard!)
    // Expert 1: 16 * 16 * (-250) / 1280 = -50.0
    for &v in &vals[0..4] {
        assert!(v.is_finite() && (v - 50.0).abs() < 0.25, "e0 got {v}");
    }
    for &v in &vals[4..8] {
        assert!(v.is_finite() && (v + 50.0).abs() < 0.25, "e1 got {v}");
    }
    Ok(())
}
