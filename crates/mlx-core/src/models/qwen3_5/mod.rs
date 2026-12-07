pub mod arrays_cache;
pub mod attention;
pub mod config;
pub mod decoder_layer;
pub mod dflash2;
pub mod dflash2_decode;
#[doc(hidden)]
pub mod dflash2_state;
pub mod dflash2_turn;
pub mod draft_context;
pub mod gated_delta;
pub mod gated_delta_net;
pub(crate) mod gdn_blob;
pub mod gdn_checkpoint_store;
#[cfg(all(test, target_os = "macos"))]
mod gdn_prefill_scan_tests;
pub(crate) mod gdn_sidecar;
#[cfg(all(test, target_os = "macos"))]
mod ktm_kernel_tests;
pub mod layer_cache;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod load_plan;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod load_plan;
pub mod model;
pub mod mtp;
pub mod paged_forward;
pub mod persistence;
pub(crate) mod persistence_moe;
#[cfg(all(test, target_os = "macos"))]
mod prefill_kernel_timing;
#[cfg(all(test, target_os = "macos"))]
mod prefill_pipeline_tests;
#[cfg(all(test, target_os = "macos"))]
mod prefill_tail_tests;
pub mod quantized_linear;
pub mod rms_norm_gated;
pub(crate) mod scheduled_dflash2;
pub(crate) mod scheduled_mtp;
pub mod sparse_moe;
#[cfg(all(test, target_os = "macos"))]
mod store_epilogue_tests;
pub mod switch_glu;
pub(crate) mod verify_budget;
pub mod verify_tree;
pub use config::Qwen3_5Config;
pub use model::Qwen3_5Model;

/// GGUF checkpoints store the small norm/conv sidecar params in f32 while the
/// safetensors equivalents ship bf16. An f32 sidecar promotes every half-
/// precision activation it touches (`conv_general` casts inputs up,
/// `fast_rms_norm` computes `result_type(x, w)`) — a cast chain per layer per
/// step — so fold sidecars down to the model's REAL compute dtype (detected
/// from the embedding output) once at load. Under an f32-compute checkpoint
/// the params stay f32: downcasting there would change numerics.
pub(crate) fn sidecar_to_compute_dtype(
    w: &crate::array::MxArray,
    compute_dtype: crate::array::DType,
) -> napi::Result<crate::array::MxArray> {
    if w.dtype()? == crate::array::DType::Float32
        && matches!(
            compute_dtype,
            crate::array::DType::BFloat16 | crate::array::DType::Float16
        )
    {
        w.astype(compute_dtype)
    } else {
        Ok(w.clone())
    }
}
