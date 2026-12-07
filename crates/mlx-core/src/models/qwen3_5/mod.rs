pub mod arrays_cache;
#[cfg(not(feature = "test-hooks"))]
#[path = "attention.rs"]
pub(crate) mod attention_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod attention {
    #[allow(unused_imports)]
    pub(crate) use super::attention_inner::*;
    pub use super::attention_inner::{PagedWaveLane, Qwen3_5Attention, RopeMode};
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod attention;
pub mod config;
pub mod decoder_layer;
pub mod dflash2;
#[cfg(not(feature = "test-hooks"))]
#[path = "dflash2_decode.rs"]
pub(crate) mod dflash2_decode_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod dflash2_decode {
    pub use super::dflash2_decode_inner::runway_pool_extent_blocks;
    #[allow(unused_imports)]
    pub(crate) use super::dflash2_decode_inner::*;
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod dflash2_decode;
#[doc(hidden)]
pub mod dflash2_state;
#[cfg(not(feature = "test-hooks"))]
#[path = "dflash2_turn.rs"]
pub(crate) mod dflash2_turn_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod dflash2_turn {
    pub use super::dflash2_turn_inner::DraftTapSink;
    #[allow(unused_imports)]
    pub(crate) use super::dflash2_turn_inner::*;
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod dflash2_turn;
#[cfg(not(feature = "test-hooks"))]
#[path = "draft_context.rs"]
pub(crate) mod draft_context_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod draft_context {
    pub use super::draft_context_inner::DraftContextWindow;
    #[allow(unused_imports)]
    pub(crate) use super::draft_context_inner::*;
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod draft_context;
#[cfg(not(feature = "test-hooks"))]
#[path = "gated_delta.rs"]
pub(crate) mod gated_delta_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod gated_delta {
    pub use super::gated_delta_inner::gated_delta_update;
    #[allow(unused_imports)]
    pub(crate) use super::gated_delta_inner::*;
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod gated_delta;
#[cfg(not(feature = "test-hooks"))]
#[path = "gated_delta_net.rs"]
pub(crate) mod gated_delta_net_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod gated_delta_net {
    pub use super::gated_delta_net_inner::GatedDeltaNet;
    #[allow(unused_imports)]
    pub(crate) use super::gated_delta_net_inner::*;
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod gated_delta_net;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod gdn_blob;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod gdn_blob;
#[cfg(not(feature = "test-hooks"))]
#[path = "gdn_checkpoint_store.rs"]
pub(crate) mod gdn_checkpoint_store_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod gdn_checkpoint_store {
    pub use super::gdn_checkpoint_store_inner::compute_paged_prefix_block_hashes;
    #[allow(unused_imports)]
    pub(crate) use super::gdn_checkpoint_store_inner::*;
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod gdn_checkpoint_store;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod gdn_sidecar;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod gdn_sidecar;
#[cfg(not(feature = "test-hooks"))]
#[path = "layer_cache.rs"]
pub(crate) mod layer_cache_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod layer_cache {
    pub use super::layer_cache_inner::Qwen3_5LayerCache;
    #[allow(unused_imports)]
    pub(crate) use super::layer_cache_inner::*;
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod layer_cache;
#[cfg(not(feature = "test-hooks"))]
#[cfg_attr(test, allow(dead_code))]
pub(crate) mod load_plan;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod load_plan;
pub mod model;
pub mod mtp;
#[cfg(not(feature = "test-hooks"))]
#[path = "paged_forward.rs"]
pub(crate) mod paged_forward_inner;
#[cfg(not(feature = "test-hooks"))]
pub mod paged_forward {
    pub use super::paged_forward_inner::PrefillTapSink;
    #[allow(unused_imports)]
    pub(crate) use super::paged_forward_inner::*;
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
    pub use super::persistence_inner::{
        create_random_qwen35_checkpoint, create_random_qwen35_moe_checkpoint_sync, load_for_tool,
        load_moe_for_tool, load_moe_with_thread, load_with_thread,
    };
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod persistence;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod persistence_moe;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod persistence_moe;
pub mod quantized_linear;
pub mod rms_norm_gated;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod scheduled_dflash2;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod scheduled_dflash2;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod scheduled_mtp;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod scheduled_mtp;
pub mod sparse_moe;
pub mod switch_glu;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod verify_budget;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod verify_budget;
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
