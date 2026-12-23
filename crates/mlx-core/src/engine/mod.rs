//! Model-neutral chat engine.
//!
//! Shared chat-generation machinery used by every model family (Qwen3,
//! Qwen3.5, Qwen3.5 MoE, Gemma4, LFM2): the shared
//! params/penalties/finalize, prefix-cache, decode-loop, backend-trait,
//! and session layers, so each model family only implements its forward
//! pass.

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod adaptive_depth;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod adaptive_depth;
pub mod backend;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod batch_sampling;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod batch_sampling;
pub mod cache;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod checkpoint_source;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod checkpoint_source;
pub mod cmd;
pub(crate) mod compiled_lock;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod decode;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod decode;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod decode_tuning;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod decode_tuning;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod dspark_timeline;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod dspark_timeline;
pub mod dspark_turn;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod finalize;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod finalize;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod gen_prompt;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod gen_prompt;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod governor;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod governor;
pub mod hybrid_scheduler;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod latency;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod latency;
pub mod load_progress;
pub mod memory_plan;
pub mod model_command;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod mtp_decode;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod mtp_decode;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod mtp_turn;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod mtp_turn;
pub mod napi_glue;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod paged_epilogue;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod paged_epilogue;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod paged_stepper;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod paged_stepper;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod paged_turn;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod paged_turn;
pub mod params;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod penalties;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod penalties;
pub mod persistence;
pub mod pipeline_counter;
pub mod plan;
pub mod prerender;
pub mod progress;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod prompt_parts;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod prompt_parts;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod recurrent_state;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod recurrent_state;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod scheduled_verify;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod scheduled_verify;
pub mod scheduler;
pub mod session;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod spec_owner;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod spec_owner;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod spec_paged;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod spec_paged;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod tf_research;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod tf_research;
pub mod types;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod verification_budget;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod verification_budget;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod vision;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod vision;
pub mod warmup;

// Flat re-exports of the focused submodules' items so family code and
// engine-internal callers can import everything through a single
// `crate::engine::<item>` path.
pub(crate) use cache::*;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use cache::{
    IMAGE_KV_PREPROCESSING_SEMANTICS_METAL_BF16_V1, IMAGE_KV_PREPROCESSING_SEMANTICS_V1,
    build_paged_extra_keys, build_paged_extra_keys_with_semantics, compute_image_cache_key,
    compute_image_cache_keys, map_expanded_image_token_positions,
};
pub(crate) use finalize::*;
pub use governor::status::{
    MemoryGovernorStatus, TurnGovernorCounters, memory_governor_counters, memory_governor_status,
};
pub(crate) use params::*;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use params::{ChatParams, ModelGenerationDefaults, ThinkingPolicy, extract_chat_params};
pub(crate) use penalties::*;
pub use scheduler::{DecodeBatchOccupancyBucketJs, SchedulerStatsJs};
