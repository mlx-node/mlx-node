//! `mlx_core::models::inkling2` and `mlx_core::kernels::inkling2` tests.
//! Module paths mirror the module each test used to live in, minus the
//! `models::inkling2::` prefix, so relative `super::` paths between test
//! modules still resolve.

#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]
#![cfg_attr(not(target_os = "macos"), allow(dead_code, unused_imports))]

mod attention;
mod attn_res;
mod bench;
mod config;
mod cuda_forward;
mod cuda_kernels;
mod cuda_kv;
mod cuda_spec;
mod dflash2;
mod dspark;
mod kernels;
mod kv_cache;
mod memory;
mod moe;
mod paged_forward;
mod persistence;
mod scheduled_dspark;
mod scheduler;
mod short_conv;
mod state_disk;
mod support;
mod vision;
