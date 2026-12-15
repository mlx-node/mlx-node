pub mod alignment;
pub mod audio;
pub mod config;
pub mod decoder;
pub mod encoder;
pub mod model;
pub mod weights;

pub use model::{
    CohereAsrV2Metadata, CohereAsrV2Model, CohereAsrV2Result, CohereAsrV2Task,
    CohereAsrV2TranscribeOptions, CohereAsrV2WordTimestamp,
};

#[cfg(any(test, feature = "test-hooks", feature = "e2e-tests"))]
pub use model::CohereAsrV2SyncHarness;

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn fused_add_scaled_bias_rmsnorm_for_test(
    x: &crate::array::MxArray,
    delta: &crate::array::MxArray,
    bias: Option<&crate::array::MxArray>,
    w: &crate::array::MxArray,
    eps: f32,
    res_scale: f32,
) -> napi::bindgen_prelude::Result<(crate::array::MxArray, crate::array::MxArray)> {
    let mut out_h: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let mut out_n: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        mlx_sys::mlx_fused_add_scaled_bias_rmsnorm(
            x.handle.0,
            delta.handle.0,
            bias.map(|b| b.handle.0).unwrap_or(std::ptr::null_mut()),
            w.handle.0,
            eps,
            res_scale,
            &mut out_h,
            &mut out_n,
        )
    };
    if !ok {
        return Err(napi::bindgen_prelude::Error::from_reason(
            "mlx_fused_add_scaled_bias_rmsnorm returned false",
        ));
    }
    Ok((
        crate::array::MxArray::from_handle(out_h, "test_fused_h")?,
        crate::array::MxArray::from_handle(out_n, "test_fused_n")?,
    ))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn stacked_gate_bias_for_test(
    stacked: &crate::array::MxArray,
    bias: Option<&crate::array::MxArray>,
    is_swiglu: bool,
) -> napi::bindgen_prelude::Result<crate::array::MxArray> {
    let ptr = unsafe {
        mlx_sys::mlx_stacked_gate_bias(
            stacked.handle.0,
            bias.map(|b| b.handle.0).unwrap_or(std::ptr::null_mut()),
            is_swiglu,
        )
    };
    crate::array::MxArray::from_handle(ptr, "test_stacked_gate_bias")
}
