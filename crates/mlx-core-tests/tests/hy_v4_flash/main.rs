//! `mlx_core::models::hy_v4_flash` tests. Module paths mirror the module each
//! test used to live in, minus the `models::hy_v4_flash::` prefix, so relative
//! `super::` paths between test modules still resolve.

#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]
#![cfg_attr(not(target_os = "macos"), allow(dead_code, unused_imports))]

mod attention {
    mod tests;
}
mod bank {
    mod rset_boundary_tests;
    mod tests;
}
mod cache_tests;
mod cuda_tests;
mod dfly2 {
    mod tests;
}
mod finalize {
    mod tests;
}
mod indexer {
    mod tests;
}
mod kq_slot {
    mod tests;
}
mod model_unit_tests;
mod moe {
    mod tests;
}
mod ops {
    mod gguf_tests;
    mod tests;
}
mod rows_unit_tests;
mod sparse_dfly2_tests;
mod stats {
    mod tests;
}
mod store {
    mod tests;
}
pub(crate) mod test_support;
mod tests_async_restore;
mod tests_batch;
mod tests_chat;
mod tests_config;
mod tests_dfly2_integration;
mod tests_llama;
mod tests_model;
mod tests_mtp;
mod tests_owner;
mod tests_paged;
mod tests_persist;
#[cfg(target_os = "macos")]
mod tests_pool;
mod tests_prefill;
mod tests_prefix_state;
mod tests_rows;
mod tests_sched;
mod tests_sched_mtp;
mod tests_vision;
mod tests_weights;

/// True f32 GEMMs on the calling thread, as `Model::new` sets for the model
/// thread. Component tests that never build a `Model` call it: on NAX GPUs a
/// thread that keeps MLX's default runs f32 GEMMs with M > 1 in TF32.
pub(crate) fn exact_f32() {
    mlx_core::array::set_thread_tf32(Some(false));
}
