use crate::array::{DType, MxArray};
use napi::Result;

/// Per-tensor E4M3 activation fake-quant matching NVIDIA modelopt's static
/// `quantize_dequantize`: `xq = from_fp8(to_fp8(x * 448/amax)) * amax/448`.
///
/// Apple GPUs have no fp8 matmul hardware, so this is numeric parity only, not
/// a speedup. The scale is per-tensor and the E4M3 finite max is 448.
///
/// For bit-exactness with modelopt the input is upcast to f32 BEFORE the
/// pre-scale multiply, run through `to_fp8`/`from_fp8` in f32, scaled back in
/// f32, then cast to the input compute dtype (bf16). `amax <= 0.0` returns `x`
/// unchanged — a no-op guard so uncalibrated tensors keep bf16 activations.
pub fn fp8_fake_quant(x: &MxArray, amax: f32) -> Result<MxArray> {
    if amax <= 0.0 {
        return Ok(x.clone());
    }
    let s_in = 448.0f32 / amax;
    let s_out = amax / 448.0f32;
    // Upcast so the pre-scale multiply is f32-exact (MLX has no f64; the f64
    // scalar is narrowed back to the same f32 s_in used by the oracle).
    let xf = x.astype(DType::Float32)?;
    let scaled = xf.mul_scalar(s_in as f64)?;
    let q = scaled.to_fp8()?; // uint8 E4M3 bytes, no internal scale
    let deq = q.from_fp8(DType::Float32)?;
    let out = deq.mul_scalar(s_out as f64)?;
    out.astype(x.dtype()?) // back to the model compute dtype
}
