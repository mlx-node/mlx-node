// Allow architectural patterns that would require significant refactoring
#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]
// Allow doc formatting variations
#![allow(clippy::doc_nested_refdefs)]
// The inference path must not panic: a panic crossing the napi / extern "C"
// boundary aborts the host process. Production code propagates `Result`;
// `#[cfg(test)]` code keeps unwrap/expect.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]
// Many test-hook helpers are exercised only by `#[cfg(target_os = "macos")]`
// Metal tests in `crates/mlx-core-tests`. Keep full dead-code / unused-import
// lints on macOS and on every non-test-hooks build across all platforms while
// keeping non-macOS `--all-features` builds clean.
#![cfg_attr(
    all(any(test, feature = "test-hooks"), not(target_os = "macos")),
    allow(dead_code, unused_imports)
)]

pub mod accelerator;
pub use accelerator::{
    RuntimeCapabilities, get_runtime_capabilities, query_free_device_memory_bytes,
};
pub mod array;
pub mod audio;
pub mod autograd;
pub mod base64;
pub use base64::decode_base64_strict;
pub mod cache_limit;
pub mod calibration;
pub mod cold_tier;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod compiled_graph;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod compiled_graph;
pub mod convert;
pub mod convert_gemma_import;
pub mod dataset;
pub mod decode_profiler;
pub mod disk_tier;
pub mod engine;
pub mod grpo;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod host_form_factor;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod host_form_factor;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod inference_trace;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod inference_trace;
pub mod kernels;
pub mod model_thread;
pub mod models;
pub mod moe;
pub mod moe_stream;
pub mod nn;
#[cfg(windows)]
pub mod nvrtc_headers;
pub mod optimizers;
pub mod output_store;
pub mod param_manager;
pub mod profiling;
pub mod quality;
pub mod quant;
pub mod response_store;
pub mod sampling;
pub mod sft;
pub mod stream;
#[cfg(any(test, feature = "test-hooks"))]
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::unwrap_used)]
pub mod test_support;
pub mod tokenizer;
pub mod tools;
pub mod tracing;
pub mod training_model;
pub mod training_state;
pub mod transformer;
pub mod utils;
pub mod vision;
pub use vision::{validate_image_bytes, validate_image_bytes_async};

#[cfg(not(target_family = "wasm"))]
#[global_allocator]
static GLOBAL: mimalloc_safe::MiMalloc = mimalloc_safe::MiMalloc;

// No module-load hook may touch MLX/Metal during `dlopen` (the one
// `#[napi(module_exports)]` hook, Windows' `nvrtc_headers`, only registers
// runtime DLL search directories with `AddDllDirectory`, installs NVRTC
// header files when requested, and sets `CUDA_HOME`). A module-load hook runs
// inside a non-unwinding boundary, so creating a GPU stream there turns any
// Metal-init failure into a process `abort` (observed as mass `register_init`
// aborts across concurrent test workers). MLX brings up its default
// device/stream lazily on the first real op, so there is nothing that needs to
// be set up at module-load time.
