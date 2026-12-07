//! NA (Neural Accelerator) int8 W8A8 prefill GEMM — isolated, proven primitive.
//!
//! Wraps the checkpoint-native `[N,K]` C++ FFI ops (see
//! `crates/mlx-sys/src/mlx_na_int8.cpp`):
//!   * [`int8_w8a8_matmul_nk`] — per-token int8 activation quant + GEMM + rescale
//!   * [`int8_w8a16_qmv_nk`] — W8A16 sym8 decode on `[N,K]` row-major weights
//!
//! ## Gating (M-threshold / arch)
//! Every op gates internally on **GPU gen >= 17 (M5+)** and **`K % 16 == 0`**,
//! returning `false` on unsupported hardware/shape so the caller can fall back
//! to a bf16 `matmul`.

use crate::array::MxArray;
use mlx_sys as sys;
use napi::bindgen_prelude::*;

/// W8A8 prefill on the checkpoint-native int8 `[N,K]` weight.
///
/// MPP's NT descriptor applies the transpose logically, so the default sym8
/// model keeps no duplicated `[K,N]` allocation. Math and output dtype match
/// `int8_w8a8_matmul` exactly.
pub fn int8_w8a8_matmul_nk(x: &MxArray, w_nk: &MxArray, s_w: &MxArray) -> Result<MxArray> {
    let mut out: *mut sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_w8a8_linear_nk(
            x.as_raw_ptr(),
            w_nk.as_raw_ptr(),
            s_w.as_raw_ptr(),
            &mut out,
        )
    };
    if !ok {
        return Err(Error::from_reason(
            "mlx_w8a8_linear_nk failed (unsupported gen/K or kernel error; see stderr)",
        ));
    }
    MxArray::from_handle(out, "int8_w8a8_matmul_nk")
}

/// W8A16 sym8 decode on the checkpoint-native int8 `[N,K]` weight only.
///
/// Streams `[N,K]` row-major via the simd_sum decode kernel (`na_int8_qmv_w8a16_sg`),
/// reading bf16 activations directly with f32 accumulation and bf16 output.
pub fn int8_w8a16_qmv_nk(x: &MxArray, w_nk: &MxArray, s_w: &MxArray) -> Result<MxArray> {
    let mut out: *mut sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_int8_qmv_w8a16_nk(
            x.as_raw_ptr(),
            w_nk.as_raw_ptr(),
            s_w.as_raw_ptr(),
            &mut out,
        )
    };
    if !ok {
        return Err(Error::from_reason(
            "mlx_int8_qmv_w8a16_nk failed (unsupported gen/K or kernel error; see stderr)",
        ));
    }
    MxArray::from_handle(out, "int8_w8a16_qmv_nk")
}
