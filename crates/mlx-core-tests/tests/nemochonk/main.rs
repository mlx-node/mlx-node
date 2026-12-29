//! `mlx_core::models::nemochonk`, `mlx_core::kernels::nemochonk`,
//! `mlx_core::tokenizer::tekken`, and `mlx_core::tools::mistral` tests.

#![allow(clippy::too_many_arguments)]
#![cfg_attr(not(target_os = "macos"), allow(dead_code, unused_imports))]

mod engine;
mod kernels;
mod model;
mod ssd_kv_tests;
mod tokenizer;
