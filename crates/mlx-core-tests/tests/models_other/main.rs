//! Remaining `mlx_core::models::*` and `mlx_core::vision::*` tests.
//!
//! Module paths mirror `crates/mlx-core/src/` (`models::...` and `vision::...`)
//! so shard weight prefixes (`models::deepseek_v41::*`, `models::gemma4::*`),
//! `in_own_process` test paths (`models::muse_glimmer::persistence::tests::*`),
//! and gate test paths (`models::nemotron_h::mtp::mtp_turn_tests::*`) match
//! verbatim.

#![allow(clippy::too_many_arguments, clippy::type_complexity)]
#![cfg_attr(not(target_os = "macos"), allow(dead_code, unused_imports))]

mod models;
mod vision;
