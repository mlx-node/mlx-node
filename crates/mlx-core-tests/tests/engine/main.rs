//! `mlx_core::engine` tests.
//!
//! Module paths mirror `crates/mlx-core/src/engine/` minus the `engine::`
//! prefix so shard weight prefixes (`engine::dspark_device_sampled_tests::*`,
//! `engine::hybrid_scheduler::*`) and `in_own_process` / `current_exe`
//! subprocess paths (`hybrid_scheduler::tests::*`,
//! `persistence::checkpoint_tests::*`, `pipeline_counter::tests::*`,
//! `warmup::tests::*`) match verbatim.

#![allow(clippy::too_many_arguments, clippy::type_complexity)]
#![cfg_attr(not(target_os = "macos"), allow(dead_code, unused_imports))]

mod adaptive_depth;
mod backend;
mod batch_sampling;
mod cache;
mod checkpoint_source;
mod cmd;
mod decode;
mod decode_tuning;
mod dspark_device_sampled_tests;
mod dspark_sampled_rows_tests;
mod dspark_timeline;
mod dspark_turn;
mod finalize;
mod gen_prompt;
mod governor;
mod hybrid_scheduler;
mod latency;
mod load_progress;
mod memory_plan;
mod mtp_decode;
mod mtp_turn;
mod napi_glue;
mod paged_turn;
mod params;
mod penalties;
mod persistence;
mod pipeline_counter;
mod plan;
mod prerender;
mod progress;
mod prompt_parts;
mod recurrent_state;
mod sampler_law_tests;
mod scheduled_verify;
mod scheduler;
mod session;
mod spec_owner;
mod spec_paged;
mod tf_research;
mod verification_budget;
mod warmup;
