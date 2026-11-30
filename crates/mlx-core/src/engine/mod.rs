//! Model-neutral chat engine.
//!
//! Shared chat-generation machinery used by every model family (Qwen3,
//! Qwen3.5, Qwen3.5 MoE, Gemma4, LFM2): the shared
//! params/penalties/finalize, prefix-cache, decode-loop, backend-trait,
//! and session layers, so each model family only implements its forward
//! pass.

pub(crate) mod adaptive_depth;
pub(crate) mod backend;
pub(crate) mod batch_sampling;
pub(crate) mod cache;
pub(crate) mod checkpoint_source;
pub(crate) mod cmd;
pub(crate) mod compiled_lock;
pub(crate) mod decode;
pub(crate) mod decode_tuning;
#[cfg(test)]
mod dspark_device_sampled_tests;
#[cfg(test)]
mod dspark_sampled_rows_tests;
pub(crate) mod dspark_timeline;
pub(crate) mod dspark_turn;
pub(crate) mod finalize;
pub(crate) mod gen_prompt;
pub(crate) mod governor;
pub(crate) mod hybrid_scheduler;
pub(crate) mod latency;
pub mod load_progress;
pub(crate) mod memory_plan;
pub(crate) mod model_command;
pub(crate) mod mtp_decode;
pub(crate) mod mtp_turn;
pub(crate) mod napi_glue;
pub(crate) mod paged_epilogue;
pub(crate) mod paged_stepper;
pub(crate) mod paged_turn;
pub(crate) mod params;
pub(crate) mod penalties;
pub(crate) mod persistence;
pub mod pipeline_counter;
pub(crate) mod plan;
pub(crate) mod progress;
pub(crate) mod prompt_parts;
pub(crate) mod recurrent_state;
#[cfg(test)]
mod sampler_law_tests;
pub(crate) mod scheduled_verify;
pub(crate) mod scheduler;
pub(crate) mod session;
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
