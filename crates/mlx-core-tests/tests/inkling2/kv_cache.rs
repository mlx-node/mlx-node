#[allow(unused_imports)]
pub(crate) use mlx_core::engine::backend::SpecFrontier;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::governor::governor::{Governor, ModelGuard, ModelRegistration};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::spec_paged::SpecPagedCache;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::config::Inkling2Config;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::kernels::Inkling2KvDtype;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::kv_cache::*;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::memory::Inkling2PoolPlan;
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::kv_cache::KvFormat;
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::kv_cache_spec::{
    AttentionKind, KVCacheDType, KVCacheGroup, KVCachePhysicalLayout, LayerKVCacheRoute,
    LayerKVCacheSpec, group_layer_kv_cache_specs,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::paged_kv_cache_adapter::{
    ColdTierContext, PagedKVCacheAdapter,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::{Activations, HybridKVCacheCoordinator};
#[allow(unused_imports)]
pub(crate) use mlx_paged_attn::metal::MetalDtype;
#[allow(unused_imports)]
pub(crate) use mlx_paged_attn::{
    BlockAllocator, CacheRecency, LayerKVPool, PageLayout, PagedAttentionConfig,
};
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};
#[allow(unused_imports)]
pub(crate) use std::sync::{Arc, Mutex};

mod tests {
    use super::*;

    fn mini_config() -> Inkling2Config {
        let raw = serde_json::json!({
            "model_type": "inkling2",
            "hidden_size": 2304,
            "num_hidden_layers": 48,
            "num_physical_layers": 24,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058,
            "sliding_window": 1024,
            "n_layers_per_attn_res_block": 6,
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "gate_rank": 64,
                "is_varloop": false
            }
        })
        .to_string();
        Inkling2Config::from_json_str(&raw, true).unwrap()
    }

    #[test]
    fn inkling2_kv_groups_split_8_global_and_40_swa_visits() {
        let cfg = mini_config();
        let (specs, groups) =
            compute_visit_kv_cache_groups(&cfg, 32, KvFormat::Int8, 32_768, 2048).unwrap();
        assert_eq!(specs.len(), 48);
        assert_eq!(groups.len(), 2);

        // Group 0: 8 Global visits
        assert_eq!(groups[0].group_id, 0);
        assert_eq!(groups[0].attention_kind, AttentionKind::Full);
        assert_eq!(groups[0].physical_layout.block_size, 32);
        assert_eq!(groups[0].physical_layout.num_kv_heads, 8);
        assert_eq!(groups[0].physical_layout.head_size, 128);
        assert_eq!(groups[0].physical_layout.cache_dtype, KVCacheDType::Int8);
        assert_eq!(groups[0].layer_indices, vec![5, 11, 17, 23, 29, 35, 41, 47]);
        assert_eq!(groups[0].physical_layer_indices.len(), 8);

        // Group 1: 40 SWA visits
        assert_eq!(groups[1].group_id, 1);
        assert_eq!(
            groups[1].attention_kind,
            AttentionKind::SlidingWindow {
                sliding_window: 1024
            }
        );
        assert_eq!(groups[1].layer_indices.len(), 40);
        assert_eq!(groups[1].physical_layer_indices.len(), 40);
    }

    #[test]
    fn inkling2_coordinator_swa_pruning_and_spec_paged_rollback() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        let cfg = mini_config();
        for kv_format in [KvFormat::Int8, KvFormat::Bf16] {
            let paged_cfg = Inkling2PagedConfig::default_for_config(&cfg)
                .with_kv_format(kv_format)
                .with_max_model_len(4096)
                .with_max_chunk(512)
                .with_max_concurrent_sequences(2);
            let mut coord = Inkling2KVCacheCoordinator::new_for_config(&cfg, paged_cfg).unwrap();
            assert_eq!(coord.kv_format(), kv_format);
            assert_eq!(coord.block_size(), 32);
            assert_eq!(
                coord.full_adapter().page_layout().keys_token_major,
                kv_format == KvFormat::Int8
            );
            assert_eq!(
                coord
                    .sliding_adapter()
                    .unwrap()
                    .page_layout()
                    .keys_token_major,
                kv_format == KvFormat::Int8
            );

            // Start sequence 7 and record 1500 tokens (crossing sliding_window = 1024)
            let seq_id = 7u32;
            coord.reset_scheduled_request(seq_id).unwrap();
            let prompt: Vec<u32> = (1..=1500).collect();
            coord.record_tokens_all(seq_id, &prompt).unwrap();
            assert_eq!(coord.request_token_count_all(seq_id).unwrap(), 1500);

            // Prune SWA blocks strictly beyond 1024:
            // oldest live token = 1500 - 1024 = 476 -> blocks 0..14 (tokens 0..448) are expired!
            let freed = coord.prune_sliding_all(seq_id).unwrap();
            assert!(
                freed >= 14,
                "{kv_format:?}: expected >= 14 SWA blocks pruned at 1500 tokens, got {freed}"
            );
            // Absolute token count stays 1500 in BOTH groups!
            assert_eq!(coord.request_token_count_all(seq_id).unwrap(), 1500);

            // Exercise SpecPagedCache verify/commit/rollback + committed-basis prune
            assert!(coord.reserve_lookahead(seq_id, 8).unwrap());
            let verify_tokens: Vec<u32> = (1501..=1508).collect();
            let ticket = coord.record_verify(seq_id, &verify_tokens).unwrap();
            assert_eq!(coord.frontier(seq_id).unwrap().attn_tokens, 1508);

            // Committed-basis prune anchored at 1500 must NOT corrupt rollback to 1503
            coord.settle_committed(seq_id, 1500).unwrap();
            coord.commit_cycle(seq_id, ticket, 3).unwrap();
            assert_eq!(coord.frontier(seq_id).unwrap().attn_tokens, 1503);
            assert_eq!(coord.request_token_count_all(seq_id).unwrap(), 1503);
        }
    }

    #[test]
    fn inkling2_short_session_partial_block_can_continue() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        let cfg = mini_config();
        let paged_cfg = Inkling2PagedConfig::default_for_config(&cfg)
            .with_kv_format(KvFormat::Int8)
            .with_max_model_len(2048)
            .with_max_chunk(512)
            .with_max_concurrent_sequences(2);
        let mut coord = Inkling2KVCacheCoordinator::new_for_config(&cfg, paged_cfg).unwrap();

        let seq_id = 1u32;
        coord.reset_scheduled_request(seq_id).unwrap();

        // Turn 1: 15 tokens (< 32 block_size -> zero full blocks to publish).
        let turn1: Vec<u32> = (1..=15).collect();
        coord.record_tokens_all(seq_id, &turn1).unwrap();
        coord.finalize_keep_live_all(seq_id, &[], 0).unwrap();
        assert!(
            coord.is_live_all(seq_id),
            "short <32-token session must still be live after finalize_keep_live_all"
        );

        // Turn 2: extends turn 1 to 24 tokens (still < 32).
        let turn2: Vec<u32> = (1..=24).collect();
        assert!(coord.can_continue_all(seq_id, &turn2));
        let boundary = coord.continue_turn_all(seq_id, &turn2, 24).unwrap();
        assert_eq!(boundary, 15);
        coord.record_tokens_all(seq_id, &turn2[15..]).unwrap();
        coord.finalize_keep_live_all(seq_id, &[], 0).unwrap();
        assert!(coord.is_live_all(seq_id));

        // Turn 3: extends past 32 tokens (crosses into a full block + trailing partial block).
        let turn3: Vec<u32> = (1..=40).collect();
        assert!(coord.can_continue_all(seq_id, &turn3));
        let boundary3 = coord.continue_turn_all(seq_id, &turn3, 40).unwrap();
        assert_eq!(boundary3, 24);
        coord.record_tokens_all(seq_id, &turn3[24..]).unwrap();
        coord.finalize_keep_live_all(seq_id, &[], 0).unwrap();
        assert!(coord.is_live_all(seq_id));
        assert_eq!(coord.request_token_count_all(seq_id).unwrap(), 40);

        // Releasing the failed/finished sequence returns every block in both groups.
        let free_before_full = coord.full_adapter().block_telemetry().unwrap().free_blocks;
        let free_before_swa = coord
            .sliding_adapter()
            .unwrap()
            .block_telemetry()
            .unwrap()
            .free_blocks;
        let released = coord.release_request_all(seq_id).unwrap();
        assert!(
            released >= 4,
            "expected blocks released from both groups, got {released}"
        );
        assert!(!coord.is_live_all(seq_id));
        assert!(
            coord.full_adapter().block_telemetry().unwrap().free_blocks
                + coord
                    .full_adapter()
                    .block_telemetry()
                    .unwrap()
                    .evictable_blocks
                > free_before_full
        );
        assert!(
            coord
                .sliding_adapter()
                .unwrap()
                .block_telemetry()
                .unwrap()
                .free_blocks
                > free_before_swa
        );
    }

    #[test]
    fn inkling2_vmm_growth_max_step_windows_cap_and_zero_on_vmm_grow_disabled() {
        // Exact Inkling-2-Mini Global INT8 KTM bytes per block: 8 layers * 67,584 B = 540,672 B.
        const GLOBAL_BPB: u64 = 8 * 67_584;
        const WINDOWS_CAP_BYTES: u64 = 512u64 << 20;

        // Windows caps geometric VMM growth step to <= 512 MiB (floored at extent_blocks).
        let win_step = effective_vmm_growth_max_step_blocks(256, 32_768, GLOBAL_BPB, true, true);
        assert_eq!(win_step, (WINDOWS_CAP_BYTES / GLOBAL_BPB) as u32);
        assert!(u64::from(win_step) * GLOBAL_BPB <= WINDOWS_CAP_BYTES);
        assert!(win_step >= 256);

        // If a single extent already exceeds 512 MiB, Windows floors at extent_blocks.
        let big_bpb = 4u64 << 20; // 4 MiB/block -> 256 blocks = 1 GiB
        assert_eq!(
            effective_vmm_growth_max_step_blocks(256, 4096, big_bpb, true, true),
            256
        );

        // Non-Windows keeps >= 16 * extent on large zero-copy VMM pools.
        let linux_step = effective_vmm_growth_max_step_blocks(256, 32_768, GLOBAL_BPB, true, false);
        assert!(linux_step >= 256 * 16);

        // Both Group 0 (Global) and Group 1 (SWA) pools must opt out of VMM grow zeroing.
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        let cfg = mini_config();
        let paged_cfg = Inkling2PagedConfig::default_for_config(&cfg)
            .with_kv_format(KvFormat::Int8)
            .with_max_model_len(4096)
            .with_max_chunk(512)
            .with_max_concurrent_sequences(2);
        let coord = Inkling2KVCacheCoordinator::new_for_config(&cfg, paged_cfg).unwrap();
        assert!(
            !coord.full_adapter().layer_kv_pool().zero_on_vmm_grow(),
            "Group 0 (Global) pool must set zero_on_vmm_grow = false"
        );
        assert!(
            !coord
                .sliding_adapter()
                .unwrap()
                .layer_kv_pool()
                .zero_on_vmm_grow(),
            "Group 1 (SWA) pool must set zero_on_vmm_grow = false"
        );
    }
}
