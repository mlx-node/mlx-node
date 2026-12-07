// Transformer module: Multi-head attention and transformer blocks
//
// This module provides all the components needed for transformer architectures:
// - KVCache: Standard key-value cache for incremental generation
// - RotatingKVCache: Memory-efficient cache with rotation (for long contexts)
// - Attention: Multi-head attention with separate Q/K/V projections
// - MLP: SwiGLU feed-forward network
// - TransformerBlock: Complete transformer block (attention + MLP + norms)

pub mod arrays_cache;
pub mod attention;
pub mod block;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod cold_tier;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod cold_tier;
pub mod hybrid_kv_coordinator;
pub mod hybrid_layer_cache;
pub mod kv_cache;
pub mod kv_cache_spec;
pub mod mlp;
pub mod paged_attention_inputs;
#[cfg(all(any(test, feature = "test-hooks"), target_os = "macos"))]
#[cfg_attr(not(test), allow(dead_code, clippy::unwrap_used, clippy::expect_used))]
#[doc(hidden)]
pub mod paged_int8_tests;
pub mod paged_kv_cache_adapter;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod paged_metadata_cache;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod paged_metadata_cache;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod paged_policy;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod paged_policy;
#[cfg(all(any(test, feature = "test-hooks"), target_os = "macos"))]
#[cfg_attr(not(test), allow(dead_code, clippy::unwrap_used, clippy::expect_used))]
#[doc(hidden)]
pub mod part_page_tests;
pub mod rotating_kv_cache;

// Re-export all public types
pub use arrays_cache::ArraysCache;
pub use attention::{Attention, QKVResult};
pub use block::TransformerBlock;
pub(crate) use hybrid_kv_coordinator::PruneOnlySpecPagedCache;
pub use hybrid_kv_coordinator::{HybridKVCacheCoordinator, HybridKVCacheGroupManager};
pub use hybrid_layer_cache::HybridLayerCache;
pub(crate) use hybrid_layer_cache::{
    HybridVerifyRollback, commit_after_verify, snapshot_before_verify,
};
pub use kv_cache::{Activations, KVCache, KvFormat};
pub use kv_cache_spec::{
    AttentionKind, KVCacheCoordinator, KVCacheCoordinatorError, KVCacheDType, KVCacheGroup,
    KVCachePhysicalLayout, KVCacheSpecError, LayerKVCacheRoute, LayerKVCacheSpec, PagedWindowSlot,
    WindowCarrier, admit_paged_dispatch_plan, derive_layer_kv_cache_routes,
    group_layer_kv_cache_specs, paged_window_for_group, paged_window_for_kind,
    validate_layer_kv_cache_specs,
};
pub use mlp::MLP;
pub use rotating_kv_cache::RotatingKVCache;
