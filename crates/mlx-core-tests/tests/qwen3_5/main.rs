//! `mlx_core::models::qwen3_5` and `mlx_core::models::qwen3_5_moe` tests.
//! Module paths mirror the module each test used to live in, minus the
//! `models::qwen3_5::` prefix, so relative `super::` paths between test
//! modules still resolve. Tests that re-run themselves in a child process
//! name their own path: keep those strings in step with a rename here.

#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]
#![cfg_attr(not(target_os = "macos"), allow(dead_code, unused_imports))]

mod arrays_cache;
mod attention;
mod config;
mod decoder_layer;
mod dflash2;
mod dflash2_decode;
mod dflash2_state;
mod dflash2_turn;
mod draft_context;
mod gated_delta;
mod gated_delta_net;
mod gdn_blob;
mod gdn_checkpoint_store;
#[cfg(target_os = "macos")]
mod gdn_prefill_scan_tests;
mod gdn_sidecar;
#[cfg(target_os = "macos")]
mod ktm_kernel_tests;
mod layer_cache;
mod load_plan;
mod model;
mod mtp;
mod paged_forward;
mod persistence;
mod persistence_moe;
#[cfg(target_os = "macos")]
mod prefill_kernel_timing;
#[cfg(target_os = "macos")]
mod prefill_pipeline_tests;
#[cfg(target_os = "macos")]
mod prefill_tail_tests;
mod scheduled_mtp;
#[cfg(target_os = "macos")]
mod store_epilogue_tests;
mod support;
mod switch_glu;
mod verify_budget;
mod verify_tree;
