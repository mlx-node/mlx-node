//! `mlx_core` transformer, quant, models/quantized_linear, kernels, utils, and
//! convert tests. Module paths mirror the module each test used to live in
//! under `crates/mlx-core/src/` so self-spawning `current_exe()` /
//! `in_own_process()` libtest paths stay identical.

#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]
#![cfg_attr(not(target_os = "macos"), allow(dead_code, unused_imports))]

mod convert {
    mod tests;
}
mod convert_gemma_import {
    mod tests;
}
mod kernels {
    mod attention {
        mod cuda;
    }
    mod linear {
        mod cuda;
    }
    mod sym8;
}
mod models {
    mod int8_gemm;
    mod quant_dispatch;
    mod quantized_linear;
}
mod quant {
    mod fp8_activation;
    mod fp8_weight;
    mod mx_common;
    mod mxfp4_weight;
    mod mxfp8_weight;
    mod prism_hadamard;
}
mod transformer {
    mod arrays_cache;
    mod attention;
    mod attention_vjp_test;
    mod hybrid_layer_cache;
    mod kv_cache;
    mod kv_cache_spec;
    mod mlp_test;
    #[cfg(target_os = "macos")]
    mod paged_int8_query_tests;
    #[cfg(target_os = "macos")]
    mod paged_int8_tests;
    mod paged_kv_cache_adapter;
    mod paged_metadata_cache;
    mod paged_policy;
    #[cfg(target_os = "macos")]
    mod part_page_tests;
    mod rotating_kv_cache;
}
mod utils {
    mod foreign_weights;
    mod functional;
    mod gemma_quant_repack;
    mod gguf {
        mod tests;
    }
    mod gguf_cpu_repack;
    mod gguf_gpu;
    mod gguf_import {
        mod gate;
        mod gate1;
        mod tests;
    }
    mod gguf_kquant;
    mod gguf_plan {
        mod tests;
    }
    mod gguf_planes;
    mod gguf_planes_real_tests;
    mod gguf_read;
    mod gguf_source;
    mod gguf_test_fixtures;
    mod host;
    mod safetensors;
}
