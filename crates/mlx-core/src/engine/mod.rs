//! Model-neutral chat engine.
//!
//! Shared chat-generation machinery used by every model family (Qwen3,
//! Qwen3.5, Qwen3.5 MoE, Gemma4, LFM2): the shared
//! params/penalties/finalize, prefix-cache, decode-loop, backend-trait,
//! and session layers, so each model family only implements its forward
//! pass.

pub(crate) mod adaptive_depth;
pub mod backend;
pub(crate) mod batch_sampling;
pub mod cache;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod checkpoint_source;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod checkpoint_source;
pub mod cmd;
pub(crate) mod compiled_lock;
pub(crate) mod decode;
pub(crate) mod decode_tuning;
#[cfg(test)]
mod dspark_device_sampled_tests;
#[cfg(test)]
mod dspark_sampled_rows_tests;
pub(crate) mod dspark_timeline;
pub mod dspark_turn;
pub(crate) mod finalize;
pub(crate) mod gen_prompt;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod governor;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod governor;
pub mod hybrid_scheduler;
pub(crate) mod latency;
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
pub(crate) mod paged_epilogue;
pub(crate) mod paged_stepper;
pub(crate) mod paged_turn;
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
pub(crate) mod recurrent_state;
#[cfg(test)]
mod sampler_law_tests;
pub(crate) mod scheduled_verify;
pub mod scheduler;
pub mod session;
pub(crate) mod spec_owner;
pub(crate) mod spec_paged;
pub(crate) mod tf_research;
pub mod types;
pub(crate) mod verification_budget;
pub(crate) mod vision;
pub mod warmup;

// Flat re-exports of the focused submodules' items so family code and
// engine-internal callers can import everything through a single
// `crate::engine::<item>` path.
pub(crate) use cache::*;
pub(crate) use finalize::*;
pub use governor::status::{MemoryGovernorStatus, memory_governor_status};
pub(crate) use params::*;
pub(crate) use penalties::*;
pub use scheduler::{DecodeBatchOccupancyBucketJs, SchedulerStatsJs};
