//! Inkling-2-Mini (`Inkling2LoopForConditionalGeneration`) model backbone + PE-Lang vision encoder.
//!
//! Architecture summary:
//! - 24 physical transformer layers executed over 48 logical visits:
//!   Prelude (`0..6`) -> Looped Core (`6..18`, 3 passes with rank-64 cross-pass controllers
//!   & per-visit KV/ShortConv caches) -> Coda (`18..24`).
//! - Block AttnRes (`block_size = 6`, FP32 normalized values, pre-scaled queries).
//! - No-RoPE hybrid attention (40 SWA-1024 + 8 Global visits) with static/dynamic ShortConv (`k=4`),
//!   Q/K/R L2-clip, V RMSNorm, relative bias `R @ W_rel`, global log-length scaling `tau(p)`,
//!   output gate, and per-token attention sink.
//! - Sparse MoE (top-8 of 128, sigmoid router + bias, NVFP4 L0..19 + Q8_0 L20..23, SiTU activation).
//! - 23-layer PE-Lang ViT (`mmproj-BF16.gguf`) with 2D interleaved axial RoPE + 2×2 spatial merge projector.
//! - Continuous-batching `HybridSchedulerBackend` with unified `MemoryPlan` + `Governor` ledger,
//!   Qwen 3.8-style StateDisk SSD cache (`8 Global KV chains + 1 State Blob`), and NAPI `Inkling2Model`.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

#[cfg(not(feature = "test-hooks"))]
#[path = "attention.rs"]
pub(crate) mod attention_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod attention {
    #[allow(unused_imports)]
    pub(crate) use super::attention_inner::*;
    pub use super::attention_inner::{
        FlatVisitKVCache, Inkling2Attention, global_log_scale_tau,
        global_log_scale_tau_for_positions, l2_clip, l2_clip_fast,
    };
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod attention;

#[cfg(not(feature = "test-hooks"))]
#[path = "attn_res.rs"]
pub(crate) mod attn_res_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod attn_res {
    #[allow(unused_imports)]
    pub(crate) use super::attn_res_inner::*;
    pub use super::attn_res_inner::{
        ATTN_RES_EPS, LoopController, LoopLayerControllers, apply_sublayer_rms_norm,
        block_attn_res_mix, block_attn_res_mix_prenormed, block_attn_res_mix_single_q_prenormed,
        normalize_attn_res_source, stack_normed_sources_tnd,
    };
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod attn_res;

pub mod config;

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod cuda_forward;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod cuda_forward;

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod cuda_kv;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod cuda_kv;

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod cuda_spec;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod cuda_spec;

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod dflash2;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod dflash2;

#[cfg(not(feature = "test-hooks"))]
#[path = "dspark.rs"]
pub(crate) mod dspark_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod dspark {
    #[allow(unused_imports)]
    pub(crate) use super::dspark_inner::*;
    pub use super::dspark_inner::{
        Inkling2DsparkContext, Inkling2DsparkDraftConfig, Inkling2DsparkModel,
    };
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod dspark;

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod dspark_decode;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod dspark_decode;

pub mod kernels;
pub mod kv_cache;

#[cfg(not(feature = "test-hooks"))]
#[path = "memory.rs"]
pub(crate) mod memory_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod memory {
    pub use super::memory_inner::Inkling2ContextLimits;
    #[allow(unused_imports)]
    pub(crate) use super::memory_inner::*;
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod memory;

pub mod model;
pub mod moe;

#[cfg(not(feature = "test-hooks"))]
#[path = "paged_forward.rs"]
pub(crate) mod paged_forward_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod paged_forward {
    #[allow(unused_imports)]
    pub(crate) use super::paged_forward_inner::*;
    pub use super::paged_forward_inner::{
        Inkling2FlatDecode, Inkling2PagedDecode, Inkling2PagedPerf, Inkling2PagedRuntime,
        Inkling2PrefixState,
    };
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod paged_forward;

#[cfg(not(feature = "test-hooks"))]
#[path = "persistence.rs"]
pub(crate) mod persistence_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod persistence {
    #[allow(unused_imports)]
    pub(crate) use super::persistence_inner::*;
    pub use super::persistence_inner::{load_from_dir, load_from_dir_with_paged_config};
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod persistence;

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod sampled_tree;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod sampled_tree;

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod scheduled_dspark;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod scheduled_dspark;

#[cfg(not(feature = "test-hooks"))]
#[path = "scheduler.rs"]
pub(crate) mod scheduler_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod scheduler {
    #[allow(unused_imports)]
    pub(crate) use super::scheduler_inner::*;
    pub use super::scheduler_inner::{Inkling2FamilyCommand, Inkling2OwnerState};
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod scheduler;

pub mod short_conv;

#[cfg(not(feature = "test-hooks"))]
#[path = "state_disk.rs"]
pub(crate) mod state_disk_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod state_disk {
    pub use super::state_disk_inner::Inkling2Restore;
    #[allow(unused_imports)]
    pub(crate) use super::state_disk_inner::*;
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod state_disk;

#[cfg(not(feature = "test-hooks"))]
#[path = "vision.rs"]
pub(crate) mod vision_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod vision {
    #[allow(unused_imports)]
    pub(crate) use super::vision_inner::*;
    pub use super::vision_inner::{
        Inkling2VisionBlock, Inkling2VisionEncoder, PreprocessedImage, VisionLinear,
        expand_image_tokens, expand_image_tokens_with_spans, preprocess_dynamic_image,
        preprocess_image_bytes, probe_image_grid_bytes,
    };
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod vision;

pub use config::{
    Inkling2Config, Inkling2DsparkConfig, Inkling2LoopConfig, Inkling2VisionConfig, LayerVisit,
};
pub use dspark::{Inkling2DsparkContext, Inkling2DsparkDraftConfig, Inkling2DsparkModel};
pub use kv_cache::{Inkling2KVCacheCoordinator, Inkling2PagedConfig};
pub use memory::Inkling2ContextLimits;
pub use model::{Inkling2FlatCache, Inkling2Inner, Inkling2LoadOptions, Inkling2Model};
pub use paged_forward::{Inkling2PagedPerf, Inkling2PagedRuntime};
pub use persistence::{load_from_dir, load_from_dir_with_paged_config};
pub use vision::{
    Inkling2VisionEncoder, PreprocessedImage, expand_image_tokens, preprocess_dynamic_image,
    preprocess_image_bytes,
};
