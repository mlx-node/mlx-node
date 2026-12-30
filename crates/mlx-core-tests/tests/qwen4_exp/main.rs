//! `mlx_core::models::qwen4_exp` tests. Module paths mirror the module each
//! test used to live in, minus the `models::qwen4_exp::` prefix, so relative
//! `super::` paths between test modules still resolve. Tests that re-run
//! themselves in a child process name their own path: keep those strings in
//! step with a rename here.

#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]
#![cfg_attr(not(target_os = "macos"), allow(dead_code, unused_imports))]

mod clef2_prefill_tests;
mod copy_history_tests;
mod decoder {
    mod batch {
        mod stage2b1_prefill_moe_tests;
    }
    mod common {
        mod step6a_tests;
    }
    mod device_routes {
        mod stage1d_device_routes_tests;
    }
    mod draft_cycle {
        mod cost_model {
            pub(super) mod tests;
        }
        mod tests;
        mod tree_metal {
            #[cfg(target_os = "macos")]
            mod deferred_tree_commit_tests;
            mod sparse_merge_tests;
        }
    }
    mod hidden_taps {
        mod next_attn_mix_tests;
    }
    mod hyper {
        mod stage2b1_hyper_tests;
    }
    mod lanes {
        mod verify_lanes_ple_tests;
    }
    mod ple {
        mod stage1d_ple_tests;
    }
}
mod fix1_mtp_speed_tests;
#[cfg(unix)]
mod gguf {
    mod tests;
}
mod index_overlay_tests;
mod kernels {
    mod metal_tests;
    mod metal_varpage_tests;
    mod tests;
}
mod live {
    mod tests;
}
mod load_plan {
    mod step5c_load_plan_tests;
    pub(crate) mod tests;
}
mod longctx_opt_tests;
mod lossy_gate_tests;
mod math {
    mod metal {
        mod step5a_kquant_moe_tests;
    }
    mod tests;
}
mod memory {
    mod preferred_chunk_tests;
    mod tests;
}
mod mtp {
    mod mtp_window_tests;
}
#[cfg(target_os = "macos")]
mod multi_lane_tree_metal_tests;
mod mxfp8_tests;
#[cfg(unix)]
mod packed_cache {
    mod tests;
}
mod paged {
    mod gather_block_cache_tests;
}
#[cfg(target_os = "macos")]
mod paged_indexer_fp8_resident_tests;
#[cfg(target_os = "macos")]
mod paged_int8;
#[cfg(target_os = "macos")]
mod paged_qsa_online_softmax_parity;
mod precision_tests;
mod prefix_disk {
    mod v5_tests;
}
mod prefix_state {
    mod tests;
}
mod regime3_fused_topk_tests;
mod route_plan {
    mod tests;
}
mod route_replay;
mod row_fetch {
    mod tests;
}
mod single_pass_ckpt_tests;
mod ssd_kv_tests;
mod step5c_mtp_auto_tests;
mod support;
mod tests;
mod weights {
    mod expert_slots {
        mod step5c_direct_fill_tests;
        mod tests;
    }
    mod linear {
        mod stage2b1_tiled64_tests;
    }
    mod lookup {
        mod stage1d_lookup_tests;
        mod tests;
    }
    #[cfg(any(unix, windows))]
    mod ple_pool {
        mod tests;
    }
    mod residency {
        mod tests;
    }
    mod tests;
}
