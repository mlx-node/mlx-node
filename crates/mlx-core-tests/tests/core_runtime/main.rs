//! `mlx_core` core runtime tests. Module paths mirror the module each test
//! used to live in under `crates/mlx-core/src/`.

#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]
#![cfg_attr(not(target_os = "macos"), allow(dead_code, unused_imports))]

mod accelerator;
mod array {
    mod alloc;
    mod attention;
    mod banded_attention;
    mod creation;
    mod data;
    mod kv_int8;
    mod memory;
    mod purgeable;
    mod random;
    mod state_codec;
    mod tests;
}
mod autograd;
mod base64;
mod benchmarks;
mod cache_limit;
mod calibration {
    mod activation_amax;
    mod napi;
}
mod cold_tier;
mod compiled_graph;
mod decode_profiler;
mod disk_tier {
    mod binary_codec;
    mod disk_tier_tests;
    mod plan;
    mod prefix_disk;
    mod source_hold {
        mod inline_tests;
        mod tests;
    }
    mod state_disk;
    mod store;
    #[cfg(unix)]
    mod tests;
}
mod grpo {
    mod advantages;
    mod engine;
    mod loss;
    mod rewards;
}
mod host_form_factor;
mod inference_trace;
mod model_thread;
mod moe {
    mod router;
    mod splash;
    mod switch;
    mod weights;
}
mod moe_stream {
    mod budget {
        mod tests;
        mod tests_profile;
    }
    mod cache {
        mod tests;
    }
    mod io {
        mod tests;
    }
    mod repack;
    mod replay {
        mod tests;
    }
    mod row_io;
}
mod nn {
    mod activations;
    mod causal_conv;
    mod conv1d;
    mod embedding;
    mod layers_test;
    mod linear;
    mod losses_test;
    mod mod_tests;
    mod normalization;
    mod rope;
    mod rope_scaling {
        mod tests;
    }
}
#[cfg(windows)]
mod nvrtc_headers;
mod optimizers {
    mod optimizers_test;
}
mod profiling;
mod quality {
    mod cache;
    mod runner;
    mod scoring;
}
mod response_store;
mod sampling {
    mod dense_draw;
    mod tests;
}
mod sft {
    mod autograd;
}
mod stream;
mod test_support;
mod tokenizer {
    mod hy4_golden;
    mod muse_glimmer_golden;
    mod prefix_breakpoints;
    mod tests;
    mod turn_history;
}
mod tools {
    mod coerce;
    mod inkling;
    mod reasoning;
    mod tests;
}
mod training_state;
